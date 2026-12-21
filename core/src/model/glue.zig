//! Launch wrappers for `model/glue.cu`, and their oracle checks.
//!
//! The model graph needs a handful of operations the block kernels leave to
//! their caller: the dtype cast at every block boundary, the KV row gather the
//! attention kernel consumes, the hyper-connection residual injection, the
//! attention output gate, the routed/shared MoE combine, and the Gated
//! DeltaNet l2-normalise and beta/decay steps. Each is small enough that the
//! f32 CPU expression is its oracle; the test at the bottom runs every kernel
//! against that expression on the same inputs (`.agents/tasks/review-gate.md`
//! section 5).

const std = @import("std");

const cuda_context = @import("../hw/api.zig").cuda_context;
const cuda_driver = @import("../hw/api.zig").cuda_driver;
const generated_cubins = @import("generated_cubins");
const gemv = @import("../kernels/gemv.zig");
const kernel = @import("../hw/kernel.zig");
const placement = @import("../mem/placement.zig");
const quant = @import("../weights/quant.zig");
const ref_ops = @import("../ref/ops.zig");

const assert = std.debug.assert;

/// Cubin compiled from `src/model/glue.cu`.
const cubin_name = "glue";

/// Threads per glue block; mirrors `glue_threads` in the device file.
pub const glue_threads: u32 = 256;

/// Bytes one device allocation rounds up to.
const allocation_granularity: u64 = 4096;

const KernelError = kernel.KernelError || cuda_driver.DriverError ||
    error{GlueCubinMissing};

/// Finds the `glue` cubin in the generated table.
fn cubinImage() ![]const u8 {
    assert(cubin_name.len > 0);
    assert(generated_cubins.cubins.len > 0);

    for (generated_cubins.cubins) |entry| {
        if (std.mem.eql(u8, std.mem.span(entry.name), cubin_name)) {
            const bytes = entry.bytes[0..entry.length];
            assert(bytes.len > 0);
            return bytes;
        } else {
            continue;
        }
    }
    return error.GlueCubinMissing;
}

/// Every entry point of the model glue cubin.
pub const Kernels = struct {
    module: kernel.Module,
    cast_f32_bf16: kernel.Function,
    cast_f32_fp16: kernel.Function,
    gather_bf16: kernel.Function,
    gather_key_value_bf16: kernel.Function,
    inject: kernel.Function,
    inject_bf16: kernel.Function,
    record_finite: kernel.Function,
    sigmoid_mul: kernel.Function,
    sigmoid_mul_bf16: kernel.Function,
    gdn_prepare: kernel.Function,
    gdn_decay: kernel.Function,
    /// The decode prologue: conv, prepare and the gates in one launch.
    gdn_decode_prologue: kernel.Function,
    /// The same three stages over `tokens` rows, the `k + 1`-row verify form.
    gdn_decode_prologue_rows: kernel.Function,
    moe_combine: kernel.Function,
    collective_sum: kernel.Function,
    collective_gather_bands: kernel.Function,

    /// Loads the cubin and resolves every entry point; the context must be
    /// current.
    pub fn load() KernelError!Kernels {
        assert(cubin_name.len > 0);

        const module = try kernel.Module.load(try cubinImage());
        errdefer module.unload();
        return .{
            .module = module,
            .cast_f32_bf16 = try module.function("model_cast_f32_bf16"),
            .cast_f32_fp16 = try module.function("model_cast_f32_fp16"),
            .gather_bf16 = try module.function("model_gather_bf16"),
            .gather_key_value_bf16 = try module.function("model_gather_key_value_bf16"),
            .inject = try module.function("model_inject"),
            .inject_bf16 = try module.function("model_inject_bf16"),
            .record_finite = try module.function("model_record_finite"),
            .sigmoid_mul = try module.function("model_sigmoid_mul"),
            .sigmoid_mul_bf16 = try module.function("model_sigmoid_mul_bf16"),
            .gdn_prepare = try module.function("model_gdn_prepare"),
            .gdn_decay = try module.function("model_gdn_decay"),
            .gdn_decode_prologue = try module.function("model_gdn_decode_prologue"),
            .gdn_decode_prologue_rows = try module.function("model_gdn_decode_prologue_rows"),
            .moe_combine = try module.function("model_moe_combine"),
            .collective_sum = try module.function("model_collective_sum"),
            .collective_gather_bands = try module.function(
                "model_collective_gather_bands",
            ),
        };
    }

    /// Unloads the module; the context must still be current.
    pub fn deinit(kernels: *const Kernels) void {
        assert(kernels.module.handle != null);
        assert(@intFromPtr(kernels.moe_combine.handle) != 0);

        kernels.module.unload();
    }
};

/// Grid for a flat elementwise launch over `count` items.
fn flatGrid(count: u64) u32 {
    assert(count > 0);
    assert(glue_threads > 0);

    const blocks = (count + glue_threads - 1) / glue_threads;
    return @intCast(@min(blocks, 65535));
}

/// Rounds `bytes` up to a whole device allocation.
pub fn allocationBytes(bytes: u64) u64 {
    assert(bytes > 0);
    assert(allocation_granularity > 0);

    return (bytes + allocation_granularity - 1) / allocation_granularity *
        allocation_granularity;
}

/// Launches `model_cast_f32_bf16`.
pub fn launchCastF32Bf16(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    source: cuda_driver.DevicePtr,
    destination: cuda_driver.DevicePtr,
    count: u32,
) KernelError!void {
    assert(source != 0);
    assert(destination != 0);
    assert(count > 0);

    var from = source;
    var to = destination;
    var elements: i32 = @intCast(count);
    const arguments = [_]?*anyopaque{
        @ptrCast(&from), @ptrCast(&to), @ptrCast(&elements),
    };
    try kernels.cast_f32_bf16.launch(
        .{ flatGrid(count), 1, 1 },
        .{ glue_threads, 1, 1 },
        0,
        stream,
        arguments[0..],
    );
}

/// Launches `model_cast_f32_fp16`: the KV staging cast under
/// `INFERNO_KV_FP16`, the arm that stores the KV cache in fp16 instead of bf16.
///
/// Same two bytes an element, so the caller's buffer is unchanged; the value is
/// rounded into ten mantissa bits and a +-65,504 range instead of seven and
/// fp32's, and anything past 65,504 saturates to an infinity rather than
/// wrapping.
pub fn launchCastF32Fp16(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    source: cuda_driver.DevicePtr,
    destination: cuda_driver.DevicePtr,
    count: u32,
) KernelError!void {
    assert(source != 0);
    assert(destination != 0);
    assert(count > 0);

    var from = source;
    var to = destination;
    var elements: i32 = @intCast(count);
    const arguments = [_]?*anyopaque{
        @ptrCast(&from), @ptrCast(&to), @ptrCast(&elements),
    };
    try kernels.cast_f32_fp16.launch(
        .{ flatGrid(count), 1, 1 },
        .{ glue_threads, 1, 1 },
        0,
        stream,
        arguments[0..],
    );
}

/// Launches `model_gather_bf16`: `destination[row] = source[index[row]]`, with
/// a zero row for a negative index.
pub fn launchGatherBf16(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    source: cuda_driver.DevicePtr,
    index: cuda_driver.DevicePtr,
    count: u32,
    width: u32,
    destination: cuda_driver.DevicePtr,
) KernelError!void {
    assert(source != 0);
    assert(index != 0);
    assert(destination != 0);
    assert(count > 0);
    assert(width > 0);

    var from = source;
    var rows = index;
    var to = destination;
    var row_count: i32 = @intCast(count);
    var row_width: i32 = @intCast(width);
    const arguments = [_]?*anyopaque{
        @ptrCast(&from),
        @ptrCast(&rows),
        @ptrCast(&row_count),
        @ptrCast(&row_width),
        @ptrCast(&to),
    };
    try kernels.gather_bf16.launch(
        .{ flatGrid(@as(u64, count) * width), 1, 1 },
        .{ glue_threads, 1, 1 },
        0,
        stream,
        arguments[0..],
    );
}

/// Launches `model_gather_key_value_bf16`: the attention row's key and value
/// gathers, which share one selection list, in one launch.
pub fn launchGatherKeyValueBf16(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    key_source: cuda_driver.DevicePtr,
    value_source: cuda_driver.DevicePtr,
    index: cuda_driver.DevicePtr,
    count: u32,
    width: u32,
    key_destination: cuda_driver.DevicePtr,
    value_destination: cuda_driver.DevicePtr,
) KernelError!void {
    assert(key_source != 0 and value_source != 0);
    assert(index != 0);
    assert(key_destination != 0 and value_destination != 0);
    assert(count > 0);
    assert(width > 0);

    var key_from = key_source;
    var value_from = value_source;
    var rows = index;
    var row_count: i32 = @intCast(count);
    var row_width: i32 = @intCast(width);
    var key_to = key_destination;
    var value_to = value_destination;
    const arguments = [_]?*anyopaque{
        @ptrCast(&key_from),
        @ptrCast(&value_from),
        @ptrCast(&rows),
        @ptrCast(&row_count),
        @ptrCast(&row_width),
        @ptrCast(&key_to),
        @ptrCast(&value_to),
    };
    try kernels.gather_key_value_bf16.launch(
        .{ flatGrid(@as(u64, count) * width), 1, 1 },
        .{ glue_threads, 1, 1 },
        0,
        stream,
        arguments[0..],
    );
}

/// Launches `model_record_finite`: clears `layer`'s bit of `mask` when any of
/// the `count` values is not finite. The launch is asynchronous, like every
/// other kernel here — the mask is read back once, at the end of the walk.
pub fn launchRecordFinite(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    values: cuda_driver.DevicePtr,
    count: u32,
    mask: cuda_driver.DevicePtr,
    layer: u32,
) KernelError!void {
    assert(values != 0);
    assert(mask != 0);
    assert(count > 0);
    assert(layer < 64);

    var source = values;
    var elements: i32 = @intCast(count);
    var target = mask;
    var index: i32 = @intCast(layer);
    const arguments = [_]?*anyopaque{
        @ptrCast(&source),
        @ptrCast(&elements),
        @ptrCast(&target),
        @ptrCast(&index),
    };
    try kernels.record_finite.launch(
        .{ flatGrid(count), 1, 1 },
        .{ glue_threads, 1, 1 },
        0,
        stream,
        arguments[0..],
    );
}

/// The layer finiteness reduction an injection can carry: the device mask its
/// block clears a bit of, and which layer's bit that is. `model_inject` runs
/// the reduction over the values it wrote in the same launch when this is
/// given, so the walk launches no separate scan for that layer.
pub const FinitenessRecord = struct {
    mask: cuda_driver.DevicePtr,
    layer: u32,

    pub fn check(self: FinitenessRecord) void {
        assert(self.mask != 0);
        assert(self.layer < 64);
    }
};

/// Launches `model_inject`: the hyper-connection residual update, and the
/// layer's finiteness reduction when `finite` is given.
pub fn launchInject(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    block: cuda_driver.DevicePtr,
    injection: cuda_driver.DevicePtr,
    hyper: cuda_driver.DevicePtr,
    tokens: u32,
    hidden: u32,
    first_row: u32,
    rows: u32,
    streams: u32,
    finite: ?FinitenessRecord,
) KernelError!void {
    assert(block != 0);
    assert(injection != 0);
    assert(hyper != 0);
    assert(tokens > 0);
    assert(hidden > 0);
    assert(streams > 0);
    assert(rows > 0);
    assert(first_row + rows <= hidden);

    var source = block;
    var weights = injection;
    var target = hyper;
    var token_count: i32 = @intCast(tokens);
    var width: i32 = @intCast(hidden);
    var first_column: i32 = @intCast(first_row);
    var row_count: i32 = @intCast(rows);
    var stream_count: i32 = @intCast(streams);
    var mask: cuda_driver.DevicePtr = 0;
    var layer: i32 = 0;
    if (finite) |record| {
        record.check();
        mask = record.mask;
        layer = @intCast(record.layer);
    } else {
        assert(mask == 0);
    }
    const arguments = [_]?*anyopaque{
        @ptrCast(&source),      @ptrCast(&weights),      @ptrCast(&target),
        @ptrCast(&token_count), @ptrCast(&width),        @ptrCast(&first_column),
        @ptrCast(&row_count),   @ptrCast(&stream_count), @ptrCast(&mask),
        @ptrCast(&layer),
    };
    const per_token = @as(u64, rows) * streams;
    const blocks: u32 = @intCast(@min(
        (per_token + glue_threads - 1) / glue_threads,
        65535,
    ));
    try kernels.inject.launch(
        .{ blocks, tokens, 1 },
        .{ glue_threads, 1, 1 },
        0,
        stream,
        arguments[0..],
    );
}

/// Launches `model_inject_bf16`: the same residual update over a bf16 block
/// row, which is what the Gated DeltaNet's out projection leaves and what the
/// widen (`moe_convert_f32_rows`) used to be launched for. Whole hidden stream
/// only; a rank whose `out_proj` is a column slice is completed in f32 by
/// `gather_dense` and keeps `launchInject`.
///
/// `block_f32` is the block-output row the widen used to write: the probes and
/// the phase measurements read a block's output from `stream_out`, so this
/// launch keeps that buffer current as well as updating the residual.
pub fn launchInjectBf16(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    block: cuda_driver.DevicePtr,
    injection: cuda_driver.DevicePtr,
    hyper: cuda_driver.DevicePtr,
    block_f32: cuda_driver.DevicePtr,
    tokens: u32,
    hidden: u32,
    streams: u32,
    finite: ?FinitenessRecord,
) KernelError!void {
    assert(block != 0);
    assert(injection != 0);
    assert(hyper != 0);
    assert(block_f32 != 0);
    assert(tokens > 0);
    assert(hidden > 0);
    assert(streams > 0);

    var source = block;
    var weights = injection;
    var target = hyper;
    var widened = block_f32;
    var token_count: i32 = @intCast(tokens);
    var width: i32 = @intCast(hidden);
    var stream_count: i32 = @intCast(streams);
    var mask: cuda_driver.DevicePtr = 0;
    var layer: i32 = 0;
    if (finite) |record| {
        record.check();
        mask = record.mask;
        layer = @intCast(record.layer);
    } else {
        assert(mask == 0);
    }
    const arguments = [_]?*anyopaque{
        @ptrCast(&source),       @ptrCast(&weights),     @ptrCast(&target),
        @ptrCast(&widened),      @ptrCast(&token_count), @ptrCast(&width),
        @ptrCast(&stream_count), @ptrCast(&mask),        @ptrCast(&layer),
    };
    const per_token = @as(u64, hidden) * streams;
    const blocks: u32 = @intCast(@min(
        (per_token + glue_threads - 1) / glue_threads,
        65535,
    ));
    try kernels.inject_bf16.launch(
        .{ blocks, tokens, 1 },
        .{ glue_threads, 1, 1 },
        0,
        stream,
        arguments[0..],
    );
}

/// Launches `model_sigmoid_mul_bf16`: the same gate over a bf16 value row.
pub fn launchSigmoidMulBf16(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    values: cuda_driver.DevicePtr,
    gate: cuda_driver.DevicePtr,
    out: cuda_driver.DevicePtr,
    count: u32,
) KernelError!void {
    assert(values != 0);
    assert(gate != 0);
    assert(out != 0);
    assert(count > 0);

    var source = values;
    var gate_arg = gate;
    var target = out;
    var elements: i32 = @intCast(count);
    const arguments = [_]?*anyopaque{
        @ptrCast(&source),   @ptrCast(&gate_arg), @ptrCast(&target),
        @ptrCast(&elements),
    };
    try kernels.sigmoid_mul_bf16.launch(
        .{ flatGrid(count), 1, 1 },
        .{ glue_threads, 1, 1 },
        0,
        stream,
        arguments[0..],
    );
}

/// Launches `model_sigmoid_mul`.
pub fn launchSigmoidMul(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    values: cuda_driver.DevicePtr,
    gate: cuda_driver.DevicePtr,
    out: cuda_driver.DevicePtr,
    count: u32,
) KernelError!void {
    assert(values != 0);
    assert(gate != 0);
    assert(out != 0);
    assert(count > 0);

    var source = values;
    var gate_arg = gate;
    var target = out;
    var elements: i32 = @intCast(count);
    const arguments = [_]?*anyopaque{
        @ptrCast(&source),   @ptrCast(&gate_arg), @ptrCast(&target),
        @ptrCast(&elements),
    };
    try kernels.sigmoid_mul.launch(
        .{ flatGrid(count), 1, 1 },
        .{ glue_threads, 1, 1 },
        0,
        stream,
        arguments[0..],
    );
}

/// Row groups one `model_gdn_prepare` block holds, and the threads a row group
/// has. The row group is the shipped kernel's per-row geometry (`glue.cu`'s
/// `prepare_rows_per_block` / `prepare_threads_per_row`); the width bound is the
/// model's 128, so one value a thread and the per-row reduction tree unchanged.
const gdn_prepare_rows_per_block: u32 = 4;
const gdn_prepare_threads_per_row: u32 = 128;

/// Launches `model_gdn_prepare`.
pub fn launchGdnPrepare(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    conv_out: cuda_driver.DevicePtr,
    query: cuda_driver.DevicePtr,
    key: cuda_driver.DevicePtr,
    value: cuda_driver.DevicePtr,
    tokens: u32,
    k_heads: u32,
    v_heads: u32,
    k_head: u32,
    v_head: u32,
    q_scale: f32,
    eps: f32,
) KernelError!void {
    assert(conv_out != 0);
    assert(query != 0);
    assert(key != 0);
    assert(value != 0);
    assert(tokens > 0);
    assert(k_heads > 0);
    assert(v_heads > 0);
    assert(k_head > 0);
    assert(v_head > 0);
    assert(eps > 0);
    assert(k_head <= gdn_prepare_threads_per_row);
    assert(v_head <= gdn_prepare_threads_per_row);

    var conv = conv_out;
    var q = query;
    var k = key;
    var v = value;
    var token_count: i32 = @intCast(tokens);
    var key_heads: i32 = @intCast(k_heads);
    var value_heads: i32 = @intCast(v_heads);
    var key_dim: i32 = @intCast(k_head);
    var value_dim: i32 = @intCast(v_head);
    var scale: f32 = q_scale;
    var epsilon: f32 = eps;
    const arguments = [_]?*anyopaque{
        @ptrCast(&conv),        @ptrCast(&q),           @ptrCast(&k),
        @ptrCast(&v),           @ptrCast(&token_count), @ptrCast(&key_heads),
        @ptrCast(&value_heads), @ptrCast(&key_dim),     @ptrCast(&value_dim),
        @ptrCast(&scale),       @ptrCast(&epsilon),
    };
    const rows = tokens * (2 * k_heads + v_heads);
    const blocks = (rows + gdn_prepare_rows_per_block - 1) / gdn_prepare_rows_per_block;
    try kernels.gdn_prepare.launch(
        .{ blocks, 1, 1 },
        .{ gdn_prepare_rows_per_block * gdn_prepare_threads_per_row, 1, 1 },
        0,
        stream,
        arguments[0..],
    );
}

/// Launches `model_gdn_decay`.
pub fn launchGdnDecay(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    proj_a: cuda_driver.DevicePtr,
    proj_b: cuda_driver.DevicePtr,
    a_log: cuda_driver.DevicePtr,
    dt_bias: cuda_driver.DevicePtr,
    beta: cuda_driver.DevicePtr,
    decay: cuda_driver.DevicePtr,
    tokens: u32,
    heads: u32,
) KernelError!void {
    assert(proj_a != 0);
    assert(proj_b != 0);
    assert(a_log != 0);
    assert(dt_bias != 0);
    assert(beta != 0);
    assert(decay != 0);
    assert(tokens > 0);
    assert(heads > 0);
    assert(heads <= 1024);

    var a = proj_a;
    var b = proj_b;
    var log = a_log;
    var bias = dt_bias;
    var beta_out = beta;
    var decay_out = decay;
    var token_count: i32 = @intCast(tokens);
    var head_count: i32 = @intCast(heads);
    const arguments = [_]?*anyopaque{
        @ptrCast(&a),           @ptrCast(&b),          @ptrCast(&log),
        @ptrCast(&bias),        @ptrCast(&beta_out),   @ptrCast(&decay_out),
        @ptrCast(&token_count), @ptrCast(&head_count),
    };
    try kernels.gdn_decay.launch(
        .{ tokens, 1, 1 },
        .{ glue_threads, 1, 1 },
        0,
        stream,
        arguments[0..],
    );
}

/// Device pointers of one `model_gdn_decode_prologue` launch: the three stages
/// of a Gated DeltaNet decode step's prologue, the conv history and gate
/// projections included.
pub const GdnDecodePrologue = struct {
    conv_in: cuda_driver.DevicePtr,
    conv_weight: cuda_driver.DevicePtr,
    conv_state: cuda_driver.DevicePtr,
    conv_out: cuda_driver.DevicePtr,
    query: cuda_driver.DevicePtr,
    key: cuda_driver.DevicePtr,
    value: cuda_driver.DevicePtr,
    /// `in_proj_a`'s and `in_proj_b`'s bf16 rows, read where the gates GEMV
    /// wrote them: a bf16 -> f32 widen is exact, so the beta and decay words are
    /// the ones the widened buffers held.
    gate_a: cuda_driver.DevicePtr,
    gate_b: cuda_driver.DevicePtr,
    a_log: cuda_driver.DevicePtr,
    dt_bias: cuda_driver.DevicePtr,
    beta: cuda_driver.DevicePtr,
    decay: cuda_driver.DevicePtr,
};

/// Launches `model_gdn_decode_prologue` for one token: `gdn_conv`,
/// `model_gdn_prepare` and `model_gdn_decay` in one launch.
///
/// One block per 128-channel row of the conv (that is one head of the prepare
/// stage - `conv_dim` is `2 * k_heads + v_heads` rows of them) plus one block
/// for the gates.
pub fn launchGdnDecodePrologue(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: GdnDecodePrologue,
    k_heads: u32,
    v_heads: u32,
    k_head: u32,
    v_head: u32,
    q_scale: f32,
    eps: f32,
) KernelError!void {
    assert(tensors.conv_in != 0);
    assert(tensors.query != 0);
    assert(tensors.beta != 0);
    assert(k_heads > 0);
    assert(v_heads > 0);
    assert(k_heads <= v_heads);
    assert(k_head > 0);
    assert(v_head > 0);
    assert(k_head <= gdn_prepare_threads_per_row);
    assert(v_head <= gdn_prepare_threads_per_row);
    assert(eps > 0.0);

    var conv_in = tensors.conv_in;
    var conv_weight = tensors.conv_weight;
    var conv_state = tensors.conv_state;
    var conv_out = tensors.conv_out;
    var query = tensors.query;
    var key = tensors.key;
    var value = tensors.value;
    var gate_a = tensors.gate_a;
    var gate_b = tensors.gate_b;
    var a_log = tensors.a_log;
    var dt_bias = tensors.dt_bias;
    var beta = tensors.beta;
    var decay = tensors.decay;
    var key_heads: i32 = @intCast(k_heads);
    var value_heads: i32 = @intCast(v_heads);
    var key_dim: i32 = @intCast(k_head);
    var value_dim: i32 = @intCast(v_head);
    var scale: f32 = q_scale;
    var epsilon: f32 = eps;
    const arguments = [_]?*anyopaque{
        @ptrCast(&conv_in),  @ptrCast(&conv_weight), @ptrCast(&conv_state),
        @ptrCast(&conv_out), @ptrCast(&query),       @ptrCast(&key),
        @ptrCast(&value),    @ptrCast(&gate_a),      @ptrCast(&gate_b),
        @ptrCast(&a_log),    @ptrCast(&dt_bias),     @ptrCast(&beta),
        @ptrCast(&decay),    @ptrCast(&key_heads),   @ptrCast(&value_heads),
        @ptrCast(&key_dim),  @ptrCast(&value_dim),   @ptrCast(&scale),
        @ptrCast(&epsilon),
    };
    assert(arguments.len == 19);
    // One row a block for the conv and the prepare stage, and one more block
    // for the beta/decay gates.
    const rows = 2 * k_heads + v_heads;
    try kernels.gdn_decode_prologue.launch(
        .{ rows + 1, 1, 1 },
        .{ gdn_prepare_threads_per_row, 1, 1 },
        0,
        stream,
        arguments[0..],
    );
}

/// Launches `model_gdn_decode_prologue_rows`: the same three stages over
/// `tokens` rows in one launch - the `k + 1`-row verify form of
/// `launchGdnDecodePrologue`, whose grid and row classes it keeps.
///
/// The one-token launch above is the decode step's and stays it: the rows form
/// is taken only at rows > 1, where the five separate launches it replaces
/// (two widens, the conv, the prepare and the decay) would otherwise run.
pub fn launchGdnDecodePrologueRows(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    tensors: GdnDecodePrologue,
    tokens: u32,
    gate_stride: u32,
    k_heads: u32,
    v_heads: u32,
    k_head: u32,
    v_head: u32,
    q_scale: f32,
    eps: f32,
    row_conv_shadow: RowShadow,
) KernelError!void {
    assert(tensors.conv_in != 0);
    assert(tensors.query != 0);
    assert(tensors.beta != 0);
    assert(tokens > 1);
    assert(gate_stride >= 2 * v_heads);
    assert(k_heads > 0);
    assert(v_heads > 0);
    assert(k_heads <= v_heads);
    assert(k_head > 0);
    assert(v_head > 0);
    assert(k_head <= gdn_prepare_threads_per_row);
    assert(v_head <= gdn_prepare_threads_per_row);
    assert(eps > 0.0);

    var conv_in = tensors.conv_in;
    var conv_weight = tensors.conv_weight;
    var conv_state = tensors.conv_state;
    var conv_out = tensors.conv_out;
    var query = tensors.query;
    var key = tensors.key;
    var value = tensors.value;
    var gate_a = tensors.gate_a;
    var gate_b = tensors.gate_b;
    var a_log = tensors.a_log;
    var dt_bias = tensors.dt_bias;
    var beta = tensors.beta;
    var decay = tensors.decay;
    var row_count: i32 = @intCast(tokens);
    var gate_row_stride: i32 = @intCast(gate_stride);
    var key_heads: i32 = @intCast(k_heads);
    var value_heads: i32 = @intCast(v_heads);
    var key_dim: i32 = @intCast(k_head);
    var value_dim: i32 = @intCast(v_head);
    var scale: f32 = q_scale;
    var epsilon: f32 = eps;
    // The verify's per-row conv-ring restore point: `row_conv_shadow.base` is
    // row 0's ring and `stride_bytes` the distance to the next (`0` = no
    // capture).
    row_conv_shadow.check();
    var row_conv_states = row_conv_shadow.base;
    var row_conv_stride: i64 = 0;
    if (row_conv_shadow.active()) {
        assert(row_conv_shadow.stride_bytes % @sizeOf(f32) == 0);
        row_conv_stride = @intCast(row_conv_shadow.stride_bytes / @sizeOf(f32));
    } else {
        assert(row_conv_states == 0);
    }
    const arguments = [_]?*anyopaque{
        @ptrCast(&conv_in),         @ptrCast(&conv_weight),
        @ptrCast(&conv_state),      @ptrCast(&conv_out),
        @ptrCast(&query),           @ptrCast(&key),
        @ptrCast(&value),           @ptrCast(&gate_a),
        @ptrCast(&gate_b),          @ptrCast(&a_log),
        @ptrCast(&dt_bias),         @ptrCast(&beta),
        @ptrCast(&decay),           @ptrCast(&row_count),
        @ptrCast(&gate_row_stride), @ptrCast(&key_heads),
        @ptrCast(&value_heads),     @ptrCast(&key_dim),
        @ptrCast(&value_dim),       @ptrCast(&scale),
        @ptrCast(&epsilon),         @ptrCast(&row_conv_states),
        @ptrCast(&row_conv_stride),
    };
    assert(arguments.len == 23);
    // One row a block for the conv and the prepare stage, and one more block
    // for the beta/decay gates - the one-token launch's own grid.
    const rows = 2 * k_heads + v_heads;
    try kernels.gdn_decode_prologue_rows.launch(
        .{ rows + 1, 1, 1 },
        .{ gdn_prepare_threads_per_row, 1, 1 },
        0,
        stream,
        arguments[0..],
    );
}

/// Column stripes `launchMoeCombine`'s grid asks for on the `y` axis.
///
/// The kernel's `blockIdx.x` is the token and `blockIdx.y` the column stripe, so
/// one block per token is the prefill shape and a decode token - one block of
/// 256 threads for 2,560 columns - measured 11.0 us a launch and 13 GB/s of the
/// 102 KB it reads (audit, rank 0, one 1-token forward). `combine_block_target`
/// is the whole grid's block count the stripes aim at; the ceiling is one
/// column per thread, past which a stripe would own nothing.
pub fn moeCombineStripes(tokens: u32, hidden: u32) u32 {
    assert(tokens > 0);
    assert(hidden > 0);

    const columns_max = (hidden + glue_threads - 1) / glue_threads;
    if (columns_max <= 1) {
        return 1;
    }
    const wanted = combine_block_target / tokens;
    return @max(1, @min(columns_max, wanted));
}

/// Blocks `moeCombineStripes` aims the whole combine grid at. One wave of a
/// 36-SM card, so a decode token's ten column stripes fit in a single pass and a
/// chunk of `combine_block_target` tokens or more takes one stripe and no extra
/// block.
const combine_block_target: u32 = 32;

/// The hyper-connection residual update a block's own product can write itself.
///
/// A block's output row is produced one thread a column (the MoE combine, the
/// attention gate) or one lane a column (the hyper mix's norm), and
/// `model_inject`'s whole body is `hyper[s][column] += out[column] * weight[s]`
/// - per column, per stream, with no reduction across columns. Handing the
/// record to the launch that already holds the column deletes that launch; the
/// expression, the stream order and the finiteness test are `model_inject`'s
/// own, so the residual it leaves is bit-identical.
///
/// `finite` is the layer's finiteness reduction, for a record that is the
/// layer's last write (`model_inject`'s `mask`/`layer`).
pub const InjectionRecord = struct {
    /// The per-stream weights a hyper mix's `down` phase wrote
    /// (`state.injection`).
    weights: cuda_driver.DevicePtr,
    /// The residual streams the update lands in (`state.hyper`).
    hyper: cuda_driver.DevicePtr,
    streams: u32,
    finite: ?FinitenessRecord = null,

    pub fn check(self: InjectionRecord) void {
        assert(self.weights != 0);
        assert(self.hyper != 0);
        assert(self.streams > 0);
        if (self.finite) |record| record.check();
    }
};

/// Where a multi-row launch writes a state buffer after each of its rows: the
/// verify's per-row restore points (`model/snapshot.zig`'s `RowPoints`).
///
/// `base` is row 0's slot and `stride_bytes` the distance to the next; `base ==
/// 0` is no capture. The shape `gdn.RowStateShadow` has for the recurrence, and
/// here for the prologue's conv ring.
pub const RowShadow = struct {
    base: cuda_driver.DevicePtr = 0,
    stride_bytes: u64 = 0,

    pub fn check(self: RowShadow) void {
        assert((self.base == 0) == (self.stride_bytes == 0));
    }

    pub fn active(self: RowShadow) bool {
        self.check();
        return self.base != 0;
    }
};

/// Launches `model_moe_combine`: `tokens` blocks on `x`, and the column
/// stripes `moeCombineStripes` picks on `y`. `inject` makes the launch write
/// the layer's residual injection as its tail (`glue.cu`'s
/// `model_moe_combine`), and null leaves the residual to `model_inject`.
pub fn launchMoeCombine(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    expert_out: cuda_driver.DevicePtr,
    indices: cuda_driver.DevicePtr,
    router_weights: cuda_driver.DevicePtr,
    shared_out: cuda_driver.DevicePtr,
    gate_logit: cuda_driver.DevicePtr,
    x: cuda_driver.DevicePtr,
    out: cuda_driver.DevicePtr,
    tokens: u32,
    hidden: u32,
    top_k: u32,
    inject: ?InjectionRecord,
) KernelError!void {
    assert(tokens > 0);
    assert(hidden > 0);

    try launchMoeCombineStriped(
        kernels,
        stream,
        expert_out,
        indices,
        router_weights,
        shared_out,
        gate_logit,
        x,
        out,
        tokens,
        hidden,
        top_k,
        moeCombineStripes(tokens, hidden),
        inject,
    );
}

/// `model_moe_combine` with an explicit column-stripe count: the engine's
/// `launchMoeCombine` above picks it, and the test that the split changes no
/// word drives both grids through here.
fn launchMoeCombineStriped(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    expert_out: cuda_driver.DevicePtr,
    indices: cuda_driver.DevicePtr,
    router_weights: cuda_driver.DevicePtr,
    shared_out: cuda_driver.DevicePtr,
    gate_logit: cuda_driver.DevicePtr,
    x: cuda_driver.DevicePtr,
    out: cuda_driver.DevicePtr,
    tokens: u32,
    hidden: u32,
    top_k: u32,
    stripes: u32,
    inject: ?InjectionRecord,
) KernelError!void {
    assert(expert_out != 0);
    assert(indices != 0);
    assert(router_weights != 0);
    assert(shared_out != 0);
    assert(gate_logit != 0);
    assert(x != 0);
    assert(out != 0);
    assert(tokens > 0);
    assert(hidden > 0);
    // `top_k = 0` is the routed-absent form: the shared expert is the whole
    // answer and the expert arguments are never dereferenced. The routed lane
    // passes its own top-k through the same body.
    assert(top_k <= 512);
    assert(stripes > 0);

    var experts = expert_out;
    var slots = indices;
    var weights = router_weights;
    var shared = shared_out;
    var logit = gate_logit;
    var input = x;
    var destination = out;
    var token_count: i32 = @intCast(tokens);
    var width: i32 = @intCast(hidden);
    var top: i32 = @intCast(top_k);
    var injection: cuda_driver.DevicePtr = 0;
    var residual: cuda_driver.DevicePtr = 0;
    var stream_count: i32 = 0;
    var mask: cuda_driver.DevicePtr = 0;
    var layer: i32 = 0;
    if (inject) |record| {
        record.check();
        injection = record.weights;
        residual = record.hyper;
        stream_count = @intCast(record.streams);
        if (record.finite) |finite| {
            mask = finite.mask;
            layer = @intCast(finite.layer);
        } else {
            assert(mask == 0);
        }
    } else {
        assert(stream_count == 0);
    }
    const arguments = [_]?*anyopaque{
        @ptrCast(&experts),      @ptrCast(&slots),       @ptrCast(&weights),
        @ptrCast(&shared),       @ptrCast(&logit),       @ptrCast(&input),
        @ptrCast(&destination),  @ptrCast(&token_count), @ptrCast(&width),
        @ptrCast(&top),          @ptrCast(&injection),   @ptrCast(&residual),
        @ptrCast(&stream_count), @ptrCast(&mask),        @ptrCast(&layer),
    };
    try kernels.moe_combine.launch(
        .{ tokens, stripes, 1 },
        .{ glue_threads, 1, 1 },
        0,
        stream,
        arguments[0..],
    );
}

/// Launches `model_collective_sum`: `destination[i] = bands[0][i] + ... +
/// bands[sources-1][i]`, left to right in rank order.
///
/// `bands` is `sources` device pointers **in rank order**; on a joined rank one
/// of them is this rank's own buffer and the rest are read over P2P. The
/// argument list is fixed at four pointers because the deployment's rank count
/// is, and a peer the deployment does not have is passed as the last band so no
/// argument is a null pointer.
pub fn launchCollectiveSum(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    bands: [placement.rank_count]cuda_driver.DevicePtr,
    sources: u32,
    destination: cuda_driver.DevicePtr,
    count: u32,
) KernelError!void {
    assert(destination != 0);
    assert(count > 0);
    assert(sources >= 1);
    assert(sources <= placement.rank_count);

    var s0 = bands[0];
    var s1 = bands[1];
    var s2 = bands[2];
    var s3 = bands[3];
    var present: i32 = @intCast(sources);
    var target = destination;
    var elements: i32 = @intCast(count);
    const arguments = [_]?*anyopaque{
        @ptrCast(&s0),       @ptrCast(&s1),      @ptrCast(&s2),
        @ptrCast(&s3),       @ptrCast(&present), @ptrCast(&target),
        @ptrCast(&elements),
    };
    try kernels.collective_sum.launch(
        .{ flatGrid(count), 1, 1 },
        .{ glue_threads, 1, 1 },
        0,
        stream,
        arguments[0..],
    );
}

/// Launches `model_collective_gather_bands`: completes a row split's column
/// bands **in place**, `target[token][band*slice + column] = bands[band]`'s own
/// value at that offset, for every band but `own_band`.
///
/// The caller's own band is already in `target` (the projection wrote it there),
/// so this moves `rank_count - 1` bands. `bands` is the four ranks' buffers in
/// rank order, each holding its own band at the same offset in its own target.
pub fn launchCollectiveGatherBands(
    kernels: *const Kernels,
    stream: kernel.StreamHandle,
    bands: [placement.rank_count]cuda_driver.DevicePtr,
    own_band: u32,
    tokens: u32,
    columns: u32,
    slice_columns: u32,
    target: cuda_driver.DevicePtr,
) KernelError!void {
    assert(target != 0);
    assert(tokens > 0);
    assert(columns > 0);
    assert(slice_columns > 0);
    assert(placement.rank_count >= 2);
    assert(own_band < placement.rank_count);
    assert(@as(u64, slice_columns) * placement.rank_count == columns);

    var s0 = bands[0];
    var s1 = bands[1];
    var s2 = bands[2];
    var s3 = bands[3];
    var sources: i32 = @intCast(placement.rank_count);
    var own: i32 = @intCast(own_band);
    var token_count: i32 = @intCast(tokens);
    var width: i32 = @intCast(columns);
    var slice: i32 = @intCast(slice_columns);
    var destination = target;
    const arguments = [_]?*anyopaque{
        @ptrCast(&s0),          @ptrCast(&s1),      @ptrCast(&s2),
        @ptrCast(&s3),          @ptrCast(&sources), @ptrCast(&own),
        @ptrCast(&token_count), @ptrCast(&width),   @ptrCast(&slice),
        @ptrCast(&destination),
    };
    const count = @as(u64, tokens) * (placement.rank_count - 1) * slice_columns;
    try kernels.collective_gather_bands.launch(
        .{ flatGrid(count), 1, 1 },
        .{ glue_threads, 1, 1 },
        0,
        stream,
        arguments[0..],
    );
}

// ---------------------------------------------------------------------------
// Oracle checks. The f32 expression each kernel computes is the oracle.
// ---------------------------------------------------------------------------
/// One device, its stream, the glue cubin and every allocation the test makes.
const TestGpu = struct {
    context: cuda_context.Context,
    stream: cuda_context.Stream,
    kernels: Kernels,
    allocations: std.ArrayList(cuda_context.DeviceBuffer),

    fn open() !TestGpu {
        var devices: [cuda_driver.device_count_max]cuda_driver.Device = undefined;
        const count = try cuda_driver.query_devices(devices[0..]);
        assert(count > 0);

        var gpu = TestGpu{
            .context = try cuda_context.Context.retain(&devices[0]),
            .stream = undefined,
            .kernels = undefined,
            .allocations = std.ArrayList(cuda_context.DeviceBuffer).init(
                std.testing.allocator,
            ),
        };
        try gpu.context.set_current();
        gpu.stream = try cuda_context.Stream.create();
        gpu.kernels = try Kernels.load();
        return gpu;
    }

    fn close(self: *TestGpu) void {
        assert(self.allocations.items.len > 0);
        assert(@intFromPtr(self.stream.handle) != 0);

        for (self.allocations.items) |buffer| {
            buffer.free();
        }
        self.allocations.deinit();
        self.kernels.deinit();
        self.stream.destroy();
        self.context.release();
    }

    fn allocate(self: *TestGpu, bytes: u64) !cuda_context.DeviceBuffer {
        assert(bytes > 0);

        const buffer = try cuda_context.DeviceBuffer.allocate(
            allocationBytes(bytes),
        );
        try self.allocations.append(buffer);
        return buffer;
    }

    fn upload(self: *TestGpu, bytes: []const u8) !cuda_context.DeviceBuffer {
        assert(bytes.len > 0);

        const buffer = try self.allocate(bytes.len);
        const staged = try cuda_context.PinnedHostBuffer.allocate(buffer.bytes);
        defer staged.free();
        @memset(staged.slice(), 0);
        @memcpy(staged.slice()[0..bytes.len], bytes);
        try self.stream.copy_h_to_d(&buffer, &staged, buffer.bytes);
        try self.stream.synchronize();
        return buffer;
    }

    fn download(self: *TestGpu, source: *const cuda_context.DeviceBuffer, out: []u8) !void {
        assert(out.len > 0);
        assert(out.len <= source.bytes);

        const staged = try cuda_context.PinnedHostBuffer.allocate(
            allocationBytes(out.len),
        );
        defer staged.free();
        try self.stream.copy_d_to_h(&staged, source, out.len);
        try self.stream.synchronize();
        @memcpy(out, staged.slice()[0..out.len]);
    }
};

/// Uploads f32 values into a fresh device buffer.
fn uploadF32(gpu: *TestGpu, values: []const f32) !cuda_context.DeviceBuffer {
    assert(values.len > 0);
    return gpu.upload(std.mem.sliceAsBytes(values));
}

/// Uploads bf16 bits into a fresh device buffer.
fn uploadBf16(gpu: *TestGpu, values: []const u16) !cuda_context.DeviceBuffer {
    assert(values.len > 0);
    return gpu.upload(std.mem.sliceAsBytes(values));
}

/// Downloads f32 values from `source`.
fn downloadF32(
    gpu: *TestGpu,
    source: *const cuda_context.DeviceBuffer,
    out: []f32,
) !void {
    assert(out.len > 0);
    try gpu.download(source, std.mem.sliceAsBytes(out));
}

/// Downloads bf16 bits from `source`.
fn downloadBf16(
    gpu: *TestGpu,
    source: *const cuda_context.DeviceBuffer,
    out: []u16,
) !void {
    assert(out.len > 0);
    try gpu.download(source, std.mem.sliceAsBytes(out));
}

/// A small deterministic generator, so a failure reproduces.
const Generator = struct {
    state: u32,

    fn next(self: *Generator) u32 {
        assert(self.state != 0);
        self.state = self.state *% 1_664_525 +% 1_013_904_223;
        return self.state;
    }

    fn signed(self: *Generator) f32 {
        const raw: i32 = @bitCast(self.next());
        return @as(f32, @floatFromInt(raw >> 8)) / 8_388_608.0;
    }

    fn bf16(self: *Generator) u16 {
        return quant.f32_to_bf16(self.signed() * 2.0);
    }
};

test "the glue kernels match their f32 expressions" {
    var gpu = try TestGpu.open();
    defer gpu.close();
    var generator = Generator{ .state = 0x51ce_9001 };

    // 1. f32 -> bf16 cast.
    var source: [257]f32 = undefined;
    for (&source) |*value| {
        value.* = generator.signed() * 8.0;
    }
    const cast_source = try uploadF32(&gpu, &source);
    const cast_output = try gpu.allocate(source.len * 2);
    try launchCastF32Bf16(
        &gpu.kernels,
        gpu.stream.handle,
        cast_source.pointer,
        cast_output.pointer,
        source.len,
    );
    var cast_bits: [257]u16 = undefined;
    try downloadBf16(&gpu, &cast_output, &cast_bits);
    for (source, cast_bits) |value, bits| {
        try std.testing.expectEqual(quant.f32_to_bf16(value), bits);
    }

    // 2. bf16 row gather, with one negative padding slot.
    const rows: u32 = 5;
    const width: u32 = 7;
    var matrix: [rows * width]u16 = undefined;
    for (&matrix) |*bits| {
        bits.* = generator.bf16();
    }
    const index = [_]i32{ 4, -1, 0, 3, -1, 2 };
    const matrix_device = try uploadBf16(&gpu, &matrix);
    const index_buffer = try gpu.upload(std.mem.sliceAsBytes(&index));
    const gather_output = try gpu.allocate(index.len * width * 2);
    try launchGatherBf16(
        &gpu.kernels,
        gpu.stream.handle,
        matrix_device.pointer,
        index_buffer.pointer,
        index.len,
        width,
        gather_output.pointer,
    );
    var gathered: [index.len * width]u16 = undefined;
    try downloadBf16(&gpu, &gather_output, &gathered);
    for (index, 0..) |row, slot| {
        for (0..width) |column| {
            const expected: u16 = if (row < 0)
                0
            else
                matrix[@as(usize, @intCast(row)) * width + column];
            try std.testing.expectEqual(expected, gathered[slot * width + column]);
        }
    }

    // 3. residual injection.
    const tokens: u32 = 3;
    const hidden: u32 = 8;
    const streams: u32 = 2;
    const hyper_size: u32 = tokens * hidden * streams;
    const block_values = [_]f32{ 1, -2, 3, -4, 5, -6, 7, -8, 2, 4, -6, 8, -10, 12, -14, 16, 1, 1, 1, 1, 1, 1, 1, 1 };
    const injection_values = [_]f32{ 0.5, 1.5, -0.25, 2.0, 0.75, -1.0 };
    var hyper_values: [hyper_size]f32 = undefined;
    for (&hyper_values) |*value| {
        value.* = generator.signed();
    }
    const block_device = try uploadF32(&gpu, &block_values);
    const injection_device = try uploadF32(&gpu, &injection_values);
    const hyper_device = try uploadF32(&gpu, &hyper_values);
    try launchInject(
        &gpu.kernels,
        gpu.stream.handle,
        block_device.pointer,
        injection_device.pointer,
        hyper_device.pointer,
        tokens,
        hidden,
        0,
        hidden,
        streams,
        null,
    );
    var injected: [hyper_size]f32 = undefined;
    try downloadF32(&gpu, &hyper_device, &injected);
    for (0..tokens) |t| {
        for (0..streams) |c| {
            for (0..hidden) |h| {
                const expected = hyper_values[t * hidden * streams + c * hidden + h] +
                    block_values[t * hidden + h] * injection_values[t * streams + c];
                try std.testing.expectApproxEqAbs(
                    expected,
                    injected[t * hidden * streams + c * hidden + h],
                    1e-6,
                );
            }
        }
    }

    // 4. attention output gate.
    var values: [64]f32 = undefined;
    var gates: [64]f32 = undefined;
    for (&values, &gates) |*value, *gate| {
        value.* = generator.signed() * 4.0;
        gate.* = generator.signed() * 6.0;
    }
    const values_device = try uploadF32(&gpu, &values);
    const gates_device = try uploadF32(&gpu, &gates);
    const gated_device = try gpu.allocate(values.len * 4);
    try launchSigmoidMul(
        &gpu.kernels,
        gpu.stream.handle,
        values_device.pointer,
        gates_device.pointer,
        gated_device.pointer,
        values.len,
    );
    var gated: [64]f32 = undefined;
    try downloadF32(&gpu, &gated_device, &gated);
    for (values, gates, gated) |value, gate, got| {
        try std.testing.expectApproxEqAbs(
            value * ref_ops.sigmoid(gate),
            got,
            1e-6,
        );
    }
}

// The injection when the block's output is split across ranks: `rows` of the
// block's columns start at `first_row`, and both the block's own per-token row
// and the residual it lands in are `hidden` wide. A kernel that reads the block
// as a compact `[token][rows]` row is indistinguishable from a correct one at
// the tiny fixture's shape (`first_row = 0`, `rows = hidden`), which is why the
// real checkpoint's ranks 1..3 need this case.
//
// Every one of the token x stream x `hidden` residual values is compared, so a
// write outside this rank's slice is a failure and not a silent extra. The
// comparison is **bit-exact**, and that is not a stricter-in-spirit choice: the
// block and the residual are small integers, the injection weights are dyadic
// (0.5, -1.5, 2.0, 0.25), so every product and every sum is exactly
// representable in f32 and the output format's rounding is zero here. A f32
// kernel that reaches for bf16 anywhere would move a bit.
test "the injection reads a rank's slice out of the hidden-wide block row" {
    var gpu = try TestGpu.open();
    defer gpu.close();

    const tokens: u32 = 2;
    const hidden: u32 = 8;
    const streams: u32 = 2;
    const first_row: u32 = 4;
    const rows: u32 = 3;
    assert(first_row + rows < hidden);
    assert(rows * streams < hidden);

    // The block's row is `hidden` wide; index i holds i + 1, so a compact read
    // would move every value and a stale offset cannot cancel out.
    var block_values: [tokens * hidden]f32 = undefined;
    for (&block_values, 0..) |*value, index| {
        value.* = @floatFromInt(index + 1);
    }
    const injection_values = [_]f32{ 0.5, -1.5, 2.0, 0.25 };
    var hyper_values: [tokens * hidden * streams]f32 = undefined;
    for (&hyper_values, 0..) |*value, index| {
        value.* = @floatFromInt(@as(i32, @intCast(index)) - 9);
    }

    // Non-vacuity: every compact read must land on a different number, or the
    // case would pass against either layout.
    var differing: u32 = 0;
    for (0..tokens) |token| {
        for (0..rows) |column| {
            const wide = block_values[token * hidden + first_row + column];
            const compact = block_values[token * rows + column];
            differing += @intFromBool(wide != compact);
        }
    }
    try std.testing.expectEqual(tokens * rows, differing);

    const block_device = try uploadF32(&gpu, &block_values);
    const injection_device = try uploadF32(&gpu, &injection_values);
    const hyper_device = try uploadF32(&gpu, &hyper_values);
    try launchInject(
        &gpu.kernels,
        gpu.stream.handle,
        block_device.pointer,
        injection_device.pointer,
        hyper_device.pointer,
        tokens,
        hidden,
        first_row,
        rows,
        streams,
        null,
    );
    var injected: [tokens * hidden * streams]f32 = undefined;
    try downloadF32(&gpu, &hyper_device, &injected);

    for (0..tokens) |token| {
        for (0..streams) |stream| {
            for (0..hidden) |column| {
                const index = token * hidden * streams + stream * hidden + column;
                // Only this rank's columns receive an increment; the other
                // columns are another rank's and must be untouched.
                const expected = if (column >= first_row and column < first_row + rows)
                    hyper_values[index] +
                        block_values[token * hidden + column] *
                            injection_values[token * streams + stream]
                else
                    hyper_values[index];
                try std.testing.expectEqual(
                    @as(u32, @bitCast(expected)),
                    @as(u32, @bitCast(injected[index])),
                );
            }
        }
    }
}

// The bf16 attention gate is the widen and `model_sigmoid_mul` in one launch:
// the same exponential, the same product, over the value a bf16 -> f32 widen
// yields. Compared word for word, since the widen is exact.
test "the bf16 attention gate is the widen and the f32 gate in one launch" {
    var gpu = try TestGpu.open();
    defer gpu.close();
    var generator = Generator{ .state = 0x51ce_9005 };

    const count: usize = 259;
    var value_bits: [count]u16 = undefined;
    var gates: [count]f32 = undefined;
    for (&value_bits) |*bits| bits.* = generator.bf16();
    for (&gates) |*gate| gate.* = generator.signed() * 6.0;
    var widened_values: [count]f32 = undefined;
    for (value_bits, 0..) |bits, index| widened_values[index] = widenBf16(bits);

    const widened_device = try uploadF32(&gpu, &widened_values);
    const gate_device = try uploadF32(&gpu, &gates);
    const expected_device = try gpu.allocate(count * 4);
    try launchSigmoidMul(
        &gpu.kernels,
        gpu.stream.handle,
        widened_device.pointer,
        gate_device.pointer,
        expected_device.pointer,
        @intCast(count),
    );
    var expected: [count]f32 = undefined;
    try downloadF32(&gpu, &expected_device, &expected);

    const values_device = try uploadBf16(&gpu, &value_bits);
    const out_device = try gpu.allocate(count * 4);
    try launchSigmoidMulBf16(
        &gpu.kernels,
        gpu.stream.handle,
        values_device.pointer,
        gate_device.pointer,
        out_device.pointer,
        @intCast(count),
    );
    var got: [count]f32 = undefined;
    try downloadF32(&gpu, &out_device, &got);
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(&expected),
        std.mem.sliceAsBytes(&got),
    );
}

/// One BF16 bit pattern as f32: the widen every kernel in this file does, so a
/// test can spell the two-launch form the fused one replaces.
fn widenBf16(bits: u16) f32 {
    assert(@sizeOf(u16) == 2);

    return @bitCast(@as(u32, bits) << 16);
}

// The bf16 injection is the two-launch form - widen the block's row, then
// `model_inject` - in one launch. Its residual and its f32 block row are both
// compared **word for word**: the product is the same f32 expression over the
// same widened value, and anything that read bf16 twice or rounded the residual
// would move a bit.
test "the bf16 injection is the widen and the f32 injection in one launch" {
    var gpu = try TestGpu.open();
    defer gpu.close();
    var generator = Generator{ .state = 0x51ce_9003 };

    const tokens: u32 = 3;
    const hidden: u32 = 8;
    const streams: u32 = 2;
    const values: usize = @as(usize, tokens) * hidden;
    const hyper_size: usize = @as(usize, tokens) * hidden * streams;
    var block_bits: [values]u16 = undefined;
    for (&block_bits) |*bits| bits.* = generator.bf16();
    var injection_values: [tokens * streams]f32 = undefined;
    for (&injection_values) |*value| value.* = generator.signed();
    var hyper_values: [hyper_size]f32 = undefined;
    for (&hyper_values) |*value| value.* = generator.signed();

    var block_f32: [values]f32 = undefined;
    for (block_bits, 0..) |bits, index| block_f32[index] = widenBf16(bits);

    // The two-launch form: `model_inject` over the widened row.
    const widened = try uploadF32(&gpu, &block_f32);
    const injection_device = try uploadF32(&gpu, &injection_values);
    const reference_hyper = try uploadF32(&gpu, &hyper_values);
    try launchInject(
        &gpu.kernels,
        gpu.stream.handle,
        widened.pointer,
        injection_device.pointer,
        reference_hyper.pointer,
        tokens,
        hidden,
        0,
        hidden,
        streams,
        null,
    );
    var expected_hyper: [hyper_size]f32 = undefined;
    try downloadF32(&gpu, &reference_hyper, &expected_hyper);

    // The one launch: the bf16 block, and the f32 row it leaves behind.
    const block_device = try uploadBf16(&gpu, &block_bits);
    const fused_hyper = try uploadF32(&gpu, &hyper_values);
    const fused_block = try gpu.allocate(values * 4);
    try launchInjectBf16(
        &gpu.kernels,
        gpu.stream.handle,
        block_device.pointer,
        injection_device.pointer,
        fused_hyper.pointer,
        fused_block.pointer,
        tokens,
        hidden,
        streams,
        null,
    );
    var got_hyper: [hyper_size]f32 = undefined;
    try downloadF32(&gpu, &fused_hyper, &got_hyper);
    var got_block: [values]f32 = undefined;
    try downloadF32(&gpu, &fused_block, &got_block);
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(&expected_hyper),
        std.mem.sliceAsBytes(&got_hyper),
    );
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(&block_f32),
        std.mem.sliceAsBytes(&got_block),
    );
}

// The finiteness reduction `model_inject` folds in must clear exactly the bit
// the separate scan clears: the same residual, one launch against two. The
// poisoned case puts the non-finite value in the **injection weight**, so the
// residual only becomes non-finite through the add - a tail that checked the
// block row instead of the value it wrote would pass a residual-poisoned case
// and miss this one.
test "the injection's folded finiteness reduction agrees with the separate scan" {
    var gpu = try TestGpu.open();
    defer gpu.close();
    var generator = Generator{ .state = 0x51ce_9004 };

    const tokens: u32 = 2;
    const hidden: u32 = 8;
    const streams: u32 = 2;
    const hyper_size: usize = @as(usize, tokens) * hidden * streams;
    const scope: u64 = 0b1111;
    const layer: u32 = 2;
    var block_bits: [tokens * hidden]u16 = undefined;
    for (&block_bits) |*bits| bits.* = generator.bf16();
    var injection_values: [tokens * streams]f32 = undefined;
    for (&injection_values) |*value| value.* = generator.signed();
    var clean_hyper: [hyper_size]f32 = undefined;
    for (&clean_hyper) |*value| value.* = generator.signed();

    // Case 0 is finite on both sides; case 1's injection weight is a NaN, so
    // the product and then the residual are non-finite.
    var poisoned_injection = injection_values;
    poisoned_injection[1] = std.math.nan(f32);

    var widened_rows: [tokens * hidden]f32 = undefined;
    for (block_bits, 0..) |bits, index| widened_rows[index] = widenBf16(bits);
    const rows_device = try uploadF32(&gpu, &widened_rows);

    const block_device = try uploadBf16(&gpu, &block_bits);
    for (0..2) |case| {
        const weights = if (case == 0) injection_values else poisoned_injection;
        const weights_device = try uploadF32(&gpu, &weights);

        // The separate scan: inject, then `model_record_finite`.
        const scan_hyper = try uploadF32(&gpu, &clean_hyper);
        try launchInject(
            &gpu.kernels,
            gpu.stream.handle,
            rows_device.pointer,
            weights_device.pointer,
            scan_hyper.pointer,
            tokens,
            hidden,
            0,
            hidden,
            streams,
            null,
        );
        var mask_before: u64 = scope;
        const scan_mask = try gpu.upload(std.mem.asBytes(&mask_before));
        try launchRecordFinite(
            &gpu.kernels,
            gpu.stream.handle,
            scan_hyper.pointer,
            @intCast(hyper_size),
            scan_mask.pointer,
            layer,
        );
        var expected_mask: u64 = 0;
        try gpu.download(&scan_mask, std.mem.asBytes(&expected_mask));

        // The one launch: the bf16 injection with the reduction folded in.
        const fused_hyper = try uploadF32(&gpu, &clean_hyper);
        const fused_block = try gpu.allocate(tokens * hidden * 4);
        var fused_mask_before: u64 = scope;
        const fused_mask = try gpu.upload(std.mem.asBytes(&fused_mask_before));
        try launchInjectBf16(
            &gpu.kernels,
            gpu.stream.handle,
            block_device.pointer,
            weights_device.pointer,
            fused_hyper.pointer,
            fused_block.pointer,
            tokens,
            hidden,
            streams,
            .{ .mask = fused_mask.pointer, .layer = layer },
        );
        var got_mask: u64 = 0;
        try gpu.download(&fused_mask, std.mem.asBytes(&got_mask));
        var expected_hyper: [hyper_size]f32 = undefined;
        var got_hyper: [hyper_size]f32 = undefined;
        try downloadF32(&gpu, &scan_hyper, &expected_hyper);
        try downloadF32(&gpu, &fused_hyper, &got_hyper);
        try std.testing.expectEqual(expected_mask, got_mask);
        try std.testing.expectEqualSlices(
            u8,
            std.mem.sliceAsBytes(&expected_hyper),
            std.mem.sliceAsBytes(&got_hyper),
        );
        // The cases must not be vacuous: the poisoned injection clears the bit
        // and the clean one does not.
        if (case == 0) {
            try std.testing.expectEqual(scope, got_mask);
        } else {
            try std.testing.expectEqual(scope & ~(@as(u64, 1) << layer), got_mask);
        }
    }
}

test "the Gated DeltaNet preprocessing kernels match the reference" {
    var gpu = try TestGpu.open();
    defer gpu.close();
    var generator = Generator{ .state = 0x51ce_9002 };

    const tokens: u32 = 3;
    const k_heads: u32 = 2;
    const v_heads: u32 = 6;
    const k_head: u32 = 16;
    const v_head: u32 = 16;
    const key_dim = k_heads * k_head;
    const value_dim = v_heads * v_head;
    const conv_dim = 2 * key_dim + value_dim;
    var conv: [tokens * conv_dim]u16 = undefined;
    for (&conv) |*bits| {
        bits.* = generator.bf16();
    }
    const conv_device = try uploadBf16(&gpu, &conv);
    const query_device = try gpu.allocate(tokens * key_dim * 4);
    const key_device = try gpu.allocate(tokens * key_dim * 4);
    const value_device = try gpu.allocate(tokens * value_dim * 4);
    const q_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(k_head)));
    const eps: f32 = 1e-6;
    try launchGdnPrepare(
        &gpu.kernels,
        gpu.stream.handle,
        conv_device.pointer,
        query_device.pointer,
        key_device.pointer,
        value_device.pointer,
        tokens,
        k_heads,
        v_heads,
        k_head,
        v_head,
        q_scale,
        eps,
    );
    var query: [tokens * key_dim]f32 = undefined;
    var key: [tokens * key_dim]f32 = undefined;
    var value: [tokens * value_dim]f32 = undefined;
    try downloadF32(&gpu, &query_device, &query);
    try downloadF32(&gpu, &key_device, &key);
    try downloadF32(&gpu, &value_device, &value);
    var row_input: [k_head]f32 = undefined;
    var row_expected: [k_head]f32 = undefined;
    for (0..tokens) |t| {
        for (0..k_heads) |head| {
            const src = t * conv_dim + head * k_head;
            for (0..k_head) |dim| {
                row_input[dim] = quant.bf16_to_f32(conv[src + dim]);
            }
            ref_ops.l2norm(&row_input, &row_expected, eps);
            for (0..k_head) |dim| {
                const want = row_expected[dim] * q_scale;
                const got = query[(t * k_heads + head) * k_head + dim];
                if (@abs(want - got) > 1e-6) {
                    std.debug.print("query t={d} h={d} d={d} want={e} got={e}\n", .{
                        t, head, dim, want, got,
                    });
                }
                try std.testing.expectApproxEqAbs(want, got, 1e-6);
            }
            const key_src = t * conv_dim + key_dim + head * k_head;
            for (0..k_head) |dim| {
                row_input[dim] = quant.bf16_to_f32(conv[key_src + dim]);
            }
            ref_ops.l2norm(&row_input, &row_expected, eps);
            for (0..k_head) |dim| {
                const want = row_expected[dim];
                const got = key[(t * k_heads + head) * k_head + dim];
                if (@abs(want - got) > 1e-6) {
                    var squares: f32 = 0.0;
                    for (row_input) |item| squares += item * item;
                    std.debug.print(
                        "key t={d} h={d} d={d} want={e} got={e} sum={e} x0={e} x1={e}\n",
                        .{
                            t,
                            head,
                            dim,
                            want,
                            got,
                            squares,
                            row_input[0],
                            row_input[1],
                        },
                    );
                }
                try std.testing.expectApproxEqAbs(want, got, 1e-6);
            }
        }
        for (0..v_heads) |head| {
            const src = t * conv_dim + 2 * key_dim + head * v_head;
            for (0..v_head) |dim| {
                try std.testing.expectEqual(
                    quant.bf16_to_f32(conv[src + dim]),
                    value[(t * v_heads + head) * v_head + dim],
                );
            }
        }
    }

    // The gates.
    const heads: u32 = 6;
    var proj_a: [tokens * heads]f32 = undefined;
    var proj_b: [tokens * heads]f32 = undefined;
    var a_log: [heads]f32 = undefined;
    var dt_bias: [heads]f32 = undefined;
    for (&proj_a, &proj_b) |*a, *b| {
        a.* = generator.signed() * 3.0;
        b.* = generator.signed() * 3.0;
    }
    for (&a_log, &dt_bias) |*a, *bias| {
        a.* = generator.signed() * 2.0;
        bias.* = generator.signed() * 0.5;
    }
    const a_device = try uploadF32(&gpu, &proj_a);
    const b_device = try uploadF32(&gpu, &proj_b);
    const log_device = try uploadF32(&gpu, &a_log);
    const bias_device = try uploadF32(&gpu, &dt_bias);
    const beta_device = try gpu.allocate(proj_a.len * 4);
    const decay_device = try gpu.allocate(proj_a.len * 4);
    try launchGdnDecay(
        &gpu.kernels,
        gpu.stream.handle,
        a_device.pointer,
        b_device.pointer,
        log_device.pointer,
        bias_device.pointer,
        beta_device.pointer,
        decay_device.pointer,
        tokens,
        heads,
    );
    var beta: [tokens * heads]f32 = undefined;
    var decay: [tokens * heads]f32 = undefined;
    try downloadF32(&gpu, &beta_device, &beta);
    try downloadF32(&gpu, &decay_device, &decay);
    for (0..tokens) |t| {
        for (0..heads) |head| {
            const index = t * heads + head;
            try std.testing.expectApproxEqAbs(
                ref_ops.sigmoid(proj_b[index]),
                beta[index],
                1e-6,
            );
            const expected = -@exp(a_log[head]) *
                ref_ops.softplus(proj_a[index] + dt_bias[head]);
            if (@abs(expected - decay[index]) > 1e-6) {
                std.debug.print(
                    "decay t={d} head={d} a={e} log={e} bias={e} want={e} got={e}\n",
                    .{
                        t,
                        head,
                        proj_a[index],
                        a_log[head],
                        dt_bias[head],
                        expected,
                        decay[index],
                    },
                );
            }
            try std.testing.expectApproxEqAbs(expected, decay[index], 1e-6);
        }
    }
}

// The Gated DeltaNet decode prologue against the three launches it replaces:
// `gdn_conv` with one token, `model_gdn_prepare` and `model_gdn_decay` with the
// widen of the two gate projections.
//
// **Byte for byte**, at the checkpoint's own geometry: the conv's history is
// the same three values in the same order, the l2 norm's reduction is the same
// four-warp butterfly and the same ascending fold, and the gates read the bf16
// words a widen would have produced exactly. The comparison covers every
// buffer the prologue writes - the conv output, the updated history, q, k, v,
// beta and decay - so a wrong tap order, a shifted history or a different norm
// tree cannot pass.
test "the decode prologue agrees with the three separate launches byte for byte" {
    const gdn = @import("../kernels/gdn.zig");
    var gpu = try TestGpu.open();
    defer gpu.close();
    // `gdn_conv` is the gdn module's kernel and the one the fused form's conv
    // stage replaces, so this case loads both cubins.
    var gdn_kernels = try gdn.Kernels.load();
    defer gdn_kernels.deinit();
    var generator = Generator{ .state = 0x51ce_9011 };

    // The checkpoint's geometry: 16 key heads of 128 and 48 value heads of 128.
    const k_heads: u32 = 16;
    const v_heads: u32 = 48;
    const k_head: u32 = 128;
    const v_head: u32 = 128;
    const heads: u32 = v_heads;
    const key_dim = k_heads * k_head;
    const value_dim = v_heads * v_head;
    const conv_dim = 2 * key_dim + value_dim;
    const q_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(k_head)));
    const eps: f32 = 1e-6;

    const conv_in = try std.testing.allocator.alloc(u16, conv_dim);
    defer std.testing.allocator.free(conv_in);
    for (conv_in) |*bits| {
        bits.* = generator.bf16();
    }
    const conv_weight = try std.testing.allocator.alloc(f32, conv_dim * 4);
    defer std.testing.allocator.free(conv_weight);
    for (conv_weight) |*value| {
        value.* = generator.signed() * 1.5;
    }
    const conv_state = try std.testing.allocator.alloc(f32, conv_dim * 3);
    defer std.testing.allocator.free(conv_state);
    for (conv_state) |*value| {
        value.* = generator.signed() * 2.0;
    }
    const gate_bits = try std.testing.allocator.alloc(u16, 2 * heads);
    defer std.testing.allocator.free(gate_bits);
    for (gate_bits) |*bits| {
        bits.* = generator.bf16();
    }
    const a_log = try std.testing.allocator.alloc(f32, heads);
    defer std.testing.allocator.free(a_log);
    const dt_bias = try std.testing.allocator.alloc(f32, heads);
    defer std.testing.allocator.free(dt_bias);
    for (a_log, dt_bias) |*log, *bias| {
        log.* = generator.signed() * 2.0;
        bias.* = generator.signed() * 0.5;
    }
    // The widen the fused form skips: f32 values read off the bf16 words.
    const proj_a = try std.testing.allocator.alloc(f32, heads);
    defer std.testing.allocator.free(proj_a);
    const proj_b = try std.testing.allocator.alloc(f32, heads);
    defer std.testing.allocator.free(proj_b);
    for (0..heads) |head| {
        proj_a[head] = quant.bf16_to_f32(gate_bits[head]);
        proj_b[head] = quant.bf16_to_f32(gate_bits[heads + head]);
    }

    const conv_in_device = try uploadBf16(&gpu, conv_in);
    const conv_weight_device = try uploadF32(&gpu, conv_weight);
    const conv_state_separate = try uploadF32(&gpu, conv_state);
    const conv_state_fused = try uploadF32(&gpu, conv_state);
    const gate_device = try uploadBf16(&gpu, gate_bits);
    const proj_a_device = try uploadF32(&gpu, proj_a);
    const proj_b_device = try uploadF32(&gpu, proj_b);
    const a_log_device = try uploadF32(&gpu, a_log);
    const dt_bias_device = try uploadF32(&gpu, dt_bias);

    // The three separate launches.
    const conv_out_separate = try gpu.allocate(@as(u64, conv_dim) * 2);
    const query_separate = try gpu.allocate(@as(u64, key_dim) * 4);
    const key_separate = try gpu.allocate(@as(u64, key_dim) * 4);
    const value_separate = try gpu.allocate(@as(u64, value_dim) * 4);
    const beta_separate = try gpu.allocate(@as(u64, heads) * 4);
    const decay_separate = try gpu.allocate(@as(u64, heads) * 4);
    try gdn.launchConv(
        &gdn_kernels,
        gpu.stream.handle,
        .{
            .x = conv_in_device.pointer,
            .weight = conv_weight_device.pointer,
            .state = conv_state_separate.pointer,
            .out = conv_out_separate.pointer,
        },
        1,
        conv_dim,
    );
    try launchGdnPrepare(
        &gpu.kernels,
        gpu.stream.handle,
        conv_out_separate.pointer,
        query_separate.pointer,
        key_separate.pointer,
        value_separate.pointer,
        1,
        k_heads,
        v_heads,
        k_head,
        v_head,
        q_scale,
        eps,
    );
    try launchGdnDecay(
        &gpu.kernels,
        gpu.stream.handle,
        proj_a_device.pointer,
        proj_b_device.pointer,
        a_log_device.pointer,
        dt_bias_device.pointer,
        beta_separate.pointer,
        decay_separate.pointer,
        1,
        heads,
    );

    // The fused launch.
    const conv_out_fused = try gpu.allocate(@as(u64, conv_dim) * 2);
    const query_fused = try gpu.allocate(@as(u64, key_dim) * 4);
    const key_fused = try gpu.allocate(@as(u64, key_dim) * 4);
    const value_fused = try gpu.allocate(@as(u64, value_dim) * 4);
    const beta_fused = try gpu.allocate(@as(u64, heads) * 4);
    const decay_fused = try gpu.allocate(@as(u64, heads) * 4);
    try launchGdnDecodePrologue(
        &gpu.kernels,
        gpu.stream.handle,
        .{
            .conv_in = conv_in_device.pointer,
            .conv_weight = conv_weight_device.pointer,
            .conv_state = conv_state_fused.pointer,
            .conv_out = conv_out_fused.pointer,
            .query = query_fused.pointer,
            .key = key_fused.pointer,
            .value = value_fused.pointer,
            .gate_a = gate_device.pointer,
            .gate_b = gate_device.pointer + heads * 2,
            .a_log = a_log_device.pointer,
            .dt_bias = dt_bias_device.pointer,
            .beta = beta_fused.pointer,
            .decay = decay_fused.pointer,
        },
        k_heads,
        heads,
        k_head,
        v_head,
        q_scale,
        eps,
    );

    // Every buffer either form writes, compared bit for bit.
    const conv_out_kind = [_]struct { separate: *const cuda_context.DeviceBuffer, fused: *const cuda_context.DeviceBuffer, bytes: usize, name: []const u8 }{
        .{ .separate = &conv_state_separate, .fused = &conv_state_fused, .bytes = conv_state.len * 4, .name = "conv history" },
        .{ .separate = &conv_out_separate, .fused = &conv_out_fused, .bytes = conv_dim * 2, .name = "conv output" },
        .{ .separate = &query_separate, .fused = &query_fused, .bytes = key_dim * 4, .name = "query" },
        .{ .separate = &key_separate, .fused = &key_fused, .bytes = key_dim * 4, .name = "key" },
        .{ .separate = &value_separate, .fused = &value_fused, .bytes = value_dim * 4, .name = "value" },
        .{ .separate = &beta_separate, .fused = &beta_fused, .bytes = heads * 4, .name = "beta" },
        .{ .separate = &decay_separate, .fused = &decay_fused, .bytes = heads * 4, .name = "decay" },
    };
    const separate_bytes = try std.testing.allocator.alloc(u8, conv_state.len * 4);
    defer std.testing.allocator.free(separate_bytes);
    const fused_bytes = try std.testing.allocator.alloc(u8, conv_state.len * 4);
    defer std.testing.allocator.free(fused_bytes);
    for (conv_out_kind) |row| {
        try gpu.download(row.separate, separate_bytes[0..row.bytes]);
        try gpu.download(row.fused, fused_bytes[0..row.bytes]);
        var differing: usize = 0;
        for (separate_bytes[0..row.bytes], fused_bytes[0..row.bytes]) |left, right| {
            if (left != right) {
                differing += 1;
            }
        }
        std.debug.print(
            "  decode prologue {s:<12} {d} of {d} bytes differ\n",
            .{ row.name, differing, row.bytes },
        );
        try std.testing.expectEqual(@as(usize, 0), differing);
    }
}

test "the row-batched decode prologue is bit-identical to one launch a row" {
    const gdn = @import("../kernels/gdn.zig");
    var gpu = try TestGpu.open();
    defer gpu.close();
    var generator = Generator{ .state = 0x51ce_9017 };

    // The checkpoint's geometry at the row counts a `k + 1`-row verify runs.
    const k_heads: u32 = 16;
    const v_heads: u32 = 48;
    const k_head: u32 = 128;
    const v_head: u32 = 128;
    const heads: u32 = v_heads;
    const key_dim = k_heads * k_head;
    const value_dim = v_heads * v_head;
    const conv_dim = 2 * key_dim + value_dim;
    const q_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(k_head)));
    const eps: f32 = 1e-6;
    const tokens: u32 = 4;

    const conv_in = try std.testing.allocator.alloc(u16, tokens * conv_dim);
    defer std.testing.allocator.free(conv_in);
    for (conv_in) |*bits| {
        bits.* = generator.bf16();
    }
    const conv_weight = try std.testing.allocator.alloc(f32, conv_dim * 4);
    defer std.testing.allocator.free(conv_weight);
    for (conv_weight) |*value| {
        value.* = generator.signed() * 1.5;
    }
    const conv_state = try std.testing.allocator.alloc(f32, conv_dim * 3);
    defer std.testing.allocator.free(conv_state);
    for (conv_state) |*value| {
        value.* = generator.signed() * 2.0;
    }
    // The gate projections land in the first `2 * heads` columns of a
    // `hidden`-wide accumulator row, which is the stride both forms read.
    const gate_stride: u32 = 2560;
    const gate_bits = try std.testing.allocator.alloc(u16, tokens * gate_stride);
    defer std.testing.allocator.free(gate_bits);
    for (gate_bits) |*bits| {
        bits.* = generator.bf16();
    }
    const a_log = try std.testing.allocator.alloc(f32, heads);
    defer std.testing.allocator.free(a_log);
    const dt_bias = try std.testing.allocator.alloc(f32, heads);
    defer std.testing.allocator.free(dt_bias);
    for (a_log, dt_bias) |*log, *bias| {
        log.* = generator.signed() * 2.0;
        bias.* = generator.signed() * 0.5;
    }

    const conv_in_device = try uploadBf16(&gpu, conv_in);
    const conv_weight_device = try uploadF32(&gpu, conv_weight);
    const conv_state_per_row = try uploadF32(&gpu, conv_state);
    const conv_state_rows = try uploadF32(&gpu, conv_state);
    const gate_device = try uploadBf16(&gpu, gate_bits);
    const a_log_device = try uploadF32(&gpu, a_log);
    const dt_bias_device = try uploadF32(&gpu, dt_bias);

    // One `model_gdn_decode_prologue` launch a row, at the row views a
    // single-token step passes.
    const conv_out_per_row = try gpu.allocate(@as(u64, tokens) * conv_dim * 2);
    const query_per_row = try gpu.allocate(@as(u64, tokens) * key_dim * 4);
    const key_per_row = try gpu.allocate(@as(u64, tokens) * key_dim * 4);
    const value_per_row = try gpu.allocate(@as(u64, tokens) * value_dim * 4);
    const beta_per_row = try gpu.allocate(@as(u64, tokens) * heads * 4);
    const decay_per_row = try gpu.allocate(@as(u64, tokens) * heads * 4);
    var row: u32 = 0;
    while (row < tokens) : (row += 1) {
        const at = @as(u64, row);
        try launchGdnDecodePrologue(
            &gpu.kernels,
            gpu.stream.handle,
            .{
                .conv_in = conv_in_device.pointer + at * conv_dim * 2,
                .conv_weight = conv_weight_device.pointer,
                .conv_state = conv_state_per_row.pointer,
                .conv_out = conv_out_per_row.pointer + at * conv_dim * 2,
                .query = query_per_row.pointer + at * key_dim * 4,
                .key = key_per_row.pointer + at * key_dim * 4,
                .value = value_per_row.pointer + at * value_dim * 4,
                .gate_a = gate_device.pointer + at * gate_stride * 2,
                .gate_b = gate_device.pointer + (at * gate_stride + heads) * 2,
                .a_log = a_log_device.pointer,
                .dt_bias = dt_bias_device.pointer,
                .beta = beta_per_row.pointer + at * heads * 4,
                .decay = decay_per_row.pointer + at * heads * 4,
            },
            k_heads,
            heads,
            k_head,
            v_head,
            q_scale,
            eps,
        );
    }
    assert(row == tokens);

    // The same rows in one launch.
    const conv_out_rows = try gpu.allocate(@as(u64, tokens) * conv_dim * 2);
    const query_rows = try gpu.allocate(@as(u64, tokens) * key_dim * 4);
    const key_rows = try gpu.allocate(@as(u64, tokens) * key_dim * 4);
    const value_rows = try gpu.allocate(@as(u64, tokens) * value_dim * 4);
    const beta_rows = try gpu.allocate(@as(u64, tokens) * heads * 4);
    const decay_rows = try gpu.allocate(@as(u64, tokens) * heads * 4);
    try launchGdnDecodePrologueRows(
        &gpu.kernels,
        gpu.stream.handle,
        .{
            .conv_in = conv_in_device.pointer,
            .conv_weight = conv_weight_device.pointer,
            .conv_state = conv_state_rows.pointer,
            .conv_out = conv_out_rows.pointer,
            .query = query_rows.pointer,
            .key = key_rows.pointer,
            .value = value_rows.pointer,
            .gate_a = gate_device.pointer,
            .gate_b = gate_device.pointer + heads * 2,
            .a_log = a_log_device.pointer,
            .dt_bias = dt_bias_device.pointer,
            .beta = beta_rows.pointer,
            .decay = decay_rows.pointer,
        },
        tokens,
        gate_stride,
        k_heads,
        heads,
        k_head,
        v_head,
        q_scale,
        eps,
        // No per-row conv-ring restore point on this path: the shadow is the
        // verify's own, and an inactive one is the shipped behaviour.
        .{},
    );

    const kinds = [_]struct {
        per_row: *const cuda_context.DeviceBuffer,
        rows: *const cuda_context.DeviceBuffer,
        bytes: usize,
        name: []const u8,
    }{
        .{ .per_row = &conv_state_per_row, .rows = &conv_state_rows, .bytes = conv_state.len * 4, .name = "conv history" },
        .{ .per_row = &conv_out_per_row, .rows = &conv_out_rows, .bytes = tokens * conv_dim * 2, .name = "conv output" },
        .{ .per_row = &query_per_row, .rows = &query_rows, .bytes = tokens * key_dim * 4, .name = "query" },
        .{ .per_row = &key_per_row, .rows = &key_rows, .bytes = tokens * key_dim * 4, .name = "key" },
        .{ .per_row = &value_per_row, .rows = &value_rows, .bytes = tokens * value_dim * 4, .name = "value" },
        .{ .per_row = &beta_per_row, .rows = &beta_rows, .bytes = tokens * heads * 4, .name = "beta" },
        .{ .per_row = &decay_per_row, .rows = &decay_rows, .bytes = tokens * heads * 4, .name = "decay" },
    };
    const per_row_bytes = try std.testing.allocator.alloc(u8, conv_state.len * 4);
    defer std.testing.allocator.free(per_row_bytes);
    const rows_bytes = try std.testing.allocator.alloc(u8, conv_state.len * 4);
    defer std.testing.allocator.free(rows_bytes);
    _ = gdn;
    for (kinds) |entry| {
        try gpu.download(entry.per_row, per_row_bytes[0..entry.bytes]);
        try gpu.download(entry.rows, rows_bytes[0..entry.bytes]);
        var differing: usize = 0;
        for (per_row_bytes[0..entry.bytes], rows_bytes[0..entry.bytes]) |left, right| {
            if (left != right) {
                differing += 1;
            }
        }
        std.debug.print(
            "  decode prologue rows {s:<12} {d} of {d} bytes differ\n",
            .{ entry.name, differing, entry.bytes },
        );
        try std.testing.expectEqual(@as(usize, 0), differing);
    }
}

test "the MoE combine matches the reference expression" {
    var gpu = try TestGpu.open();
    defer gpu.close();
    var generator = Generator{ .state = 0x51ce_9003 };

    const tokens: u32 = 4;
    const hidden: u32 = 8;
    const experts: u32 = 3;
    const top_k: u32 = 2;
    var expert_out: [experts * tokens * hidden]f32 = undefined;
    var shared: [tokens * hidden]f32 = undefined;
    var x: [tokens * hidden]f32 = undefined;
    var gate_logit: [hidden]f32 = undefined;
    for (&expert_out) |*expert| {
        expert.* = generator.signed();
    }
    for (&shared, &x) |*shared_value, *input| {
        shared_value.* = generator.signed();
        input.* = generator.signed();
    }
    for (&gate_logit) |*value| {
        value.* = generator.signed();
    }
    const indices = [_]u32{ 0, 2, 1, 0, 2, 1, 0, 2 };
    const weights = [_]f32{ 0.6, 0.4, 0.3, 0.7, 0.5, 0.5, 0.9, 0.1 };

    const expert_device = try uploadF32(&gpu, &expert_out);
    const shared_device = try uploadF32(&gpu, &shared);
    const x_device = try uploadF32(&gpu, &x);
    const logit_device = try uploadF32(&gpu, &gate_logit);
    const index_device = try gpu.upload(std.mem.sliceAsBytes(&indices));
    const weight_device = try uploadF32(&gpu, &weights);
    const out_device = try gpu.allocate(tokens * hidden * 4);
    try launchMoeCombine(
        &gpu.kernels,
        gpu.stream.handle,
        expert_device.pointer,
        index_device.pointer,
        weight_device.pointer,
        shared_device.pointer,
        logit_device.pointer,
        x_device.pointer,
        out_device.pointer,
        tokens,
        hidden,
        top_k,
        null,
    );
    var combined: [tokens * hidden]f32 = undefined;
    try downloadF32(&gpu, &out_device, &combined);
    for (0..tokens) |t| {
        var dot: f32 = 0;
        for (0..hidden) |column| {
            dot += x[t * hidden + column] * gate_logit[column];
        }
        const gate = ref_ops.sigmoid(dot);
        for (0..hidden) |column| {
            var total: f32 = 0;
            for (0..top_k) |slot| {
                const expert = indices[t * top_k + slot];
                total += expert_out[
                    (@as(usize, expert) * tokens + t) * hidden +
                        column
                ] * weights[t * top_k + slot];
            }
            try std.testing.expectApproxEqAbs(
                total + gate * shared[t * hidden + column],
                combined[t * hidden + column],
                1e-6,
            );
        }
    }

    // The routed-absent form the loaded MoE path uses until the NVFP4 tier is
    // wired: `top_k = 0` makes the expert sum empty and leaves exactly the
    // gated shared expert. Reusing the same kernel is what keeps one spelling
    // of the sigmoid gate, so this case has to be exact against the same
    // oracle rather than a second implementation's output.
    try launchMoeCombine(
        &gpu.kernels,
        gpu.stream.handle,
        expert_device.pointer,
        index_device.pointer,
        weight_device.pointer,
        shared_device.pointer,
        logit_device.pointer,
        x_device.pointer,
        out_device.pointer,
        tokens,
        hidden,
        0,
        null,
    );
    try downloadF32(&gpu, &out_device, &combined);
    for (0..tokens) |t| {
        var dot: f32 = 0;
        for (0..hidden) |column| {
            dot += x[t * hidden + column] * gate_logit[column];
        }
        const gate = ref_ops.sigmoid(dot);
        for (0..hidden) |column| {
            try std.testing.expectApproxEqAbs(
                gate * shared[t * hidden + column],
                combined[t * hidden + column],
                1e-6,
            );
        }
    }
}

test "the striped MoE combine is word-identical to the one-block form" {
    assert(glue_threads == 256);
    // A decode step: one token, the real 2,560 columns, ten routed experts out
    // of the 512 the tier holds. The stripes are what turns that from one block
    // into ten.
    const tokens: u32 = 1;
    const hidden: u32 = 2560;
    const experts: u32 = 12;
    const top_k: u32 = 10;
    try std.testing.expectEqual(@as(u32, 10), moeCombineStripes(tokens, hidden));
    // A chunk that already fills the grid takes one stripe a token, and a row
    // narrower than one block cannot be striped at all.
    try std.testing.expectEqual(@as(u32, 1), moeCombineStripes(32, hidden));
    try std.testing.expectEqual(@as(u32, 2), moeCombineStripes(16, hidden));
    try std.testing.expectEqual(@as(u32, 1), moeCombineStripes(4, 64));
    try std.testing.expectEqual(@as(u32, 5), moeCombineStripes(1, 1280));

    var gpu = try TestGpu.open();
    defer gpu.close();
    var generator = Generator{ .state = 0x51ce_9004 };
    const allocator = std.testing.allocator;
    const expert_out = try allocator.alloc(f32, experts * tokens * hidden);
    defer allocator.free(expert_out);
    const shared = try allocator.alloc(f32, tokens * hidden);
    defer allocator.free(shared);
    const x = try allocator.alloc(f32, tokens * hidden);
    defer allocator.free(x);
    const gate_logit = try allocator.alloc(f32, hidden);
    defer allocator.free(gate_logit);
    const indices = try allocator.alloc(u32, tokens * top_k);
    defer allocator.free(indices);
    const weights = try allocator.alloc(f32, tokens * top_k);
    defer allocator.free(weights);
    for (expert_out, 0..) |*value, index| {
        value.* = generator.signed() * (1.0 + @as(f32, @floatFromInt(index % 7)));
    }
    for (shared, x) |*shared_value, *input| {
        shared_value.* = generator.signed();
        input.* = generator.signed();
    }
    for (gate_logit) |*value| value.* = generator.signed();
    for (indices, 0..) |*value, index| value.* = @intCast((index * 7) % experts);
    for (weights) |*value| value.* = generator.signed() * 0.2;

    const expert_device = try uploadF32(&gpu, expert_out);
    const shared_device = try uploadF32(&gpu, shared);
    const x_device = try uploadF32(&gpu, x);
    const logit_device = try uploadF32(&gpu, gate_logit);
    const index_device = try gpu.upload(std.mem.sliceAsBytes(indices));
    const weight_device = try uploadF32(&gpu, weights);
    const single_device = try gpu.allocate(tokens * hidden * 4);
    const striped_device = try gpu.allocate(tokens * hidden * 4);

    // The one-block grid the launch issued before the stripes, and the striped
    // grid it issues now, on the same operands.
    try launchMoeCombineStriped(
        &gpu.kernels,
        gpu.stream.handle,
        expert_device.pointer,
        index_device.pointer,
        weight_device.pointer,
        shared_device.pointer,
        logit_device.pointer,
        x_device.pointer,
        single_device.pointer,
        tokens,
        hidden,
        top_k,
        1,
        null,
    );
    try launchMoeCombineStriped(
        &gpu.kernels,
        gpu.stream.handle,
        expert_device.pointer,
        index_device.pointer,
        weight_device.pointer,
        shared_device.pointer,
        logit_device.pointer,
        x_device.pointer,
        striped_device.pointer,
        tokens,
        hidden,
        top_k,
        moeCombineStripes(tokens, hidden),
        null,
    );
    const single = try allocator.alloc(f32, tokens * hidden);
    defer allocator.free(single);
    const striped = try allocator.alloc(f32, tokens * hidden);
    defer allocator.free(striped);
    try downloadF32(&gpu, &single_device, single);
    try downloadF32(&gpu, &striped_device, striped);

    // Non-vacuity: the block wrote a routed sum and the gated shared term, not
    // one of them and not zeros.
    var magnitude: f32 = 0.0;
    for (striped) |value| magnitude = @max(magnitude, @abs(value));
    try std.testing.expect(magnitude > 0.0);
    try std.testing.expect(!std.mem.eql(
        u8,
        std.mem.sliceAsBytes(striped),
        std.mem.sliceAsBytes(shared),
    ));
    for (single, striped) |before, after| {
        try std.testing.expectEqual(before, after);
    }
}

test "the combine's injection tail is the model_inject launch in the same kernel" {
    assert(glue_threads == 256);
    var gpu = try TestGpu.open();
    defer gpu.close();
    var generator = Generator{ .state = 0x51ce_9005 };

    // Two tokens of 512 columns over two column stripes, four residual streams:
    // the shape that exercises the stripe loop, the token loop and the stream
    // loop of the fold at once.
    const tokens: u32 = 2;
    const hidden: u32 = 512;
    const experts: u32 = 6;
    const top_k: u32 = 3;
    const streams: u32 = 4;
    const scope: u64 = 0b1111;
    const layer: u32 = 3;
    try std.testing.expectEqual(@as(u32, 2), moeCombineStripes(tokens, hidden));

    var expert_out: [experts * tokens * hidden]f32 = undefined;
    var shared: [tokens * hidden]f32 = undefined;
    var x: [tokens * hidden]f32 = undefined;
    var gate_logit: [hidden]f32 = undefined;
    var weights: [tokens * top_k]f32 = undefined;
    var injection_values: [tokens * streams]f32 = undefined;
    for (&expert_out) |*value| value.* = generator.signed();
    for (&shared, &x) |*shared_value, *input| {
        shared_value.* = generator.signed();
        input.* = generator.signed();
    }
    for (&gate_logit) |*value| value.* = generator.signed();
    for (&weights) |*value| value.* = generator.signed() * 0.2;
    for (&injection_values) |*value| value.* = generator.signed();
    var indices: [tokens * top_k]u32 = undefined;
    for (&indices, 0..) |*value, index| value.* = @intCast((index * 5) % experts);

    const expert_device = try uploadF32(&gpu, &expert_out);
    const x_device = try uploadF32(&gpu, &x);
    const logit_device = try uploadF32(&gpu, &gate_logit);
    const index_device = try gpu.upload(std.mem.sliceAsBytes(&indices));
    const weight_device = try uploadF32(&gpu, &weights);
    const injection_device = try uploadF32(&gpu, &injection_values);

    // Case 0 is finite everywhere; case 1's third shared value is a NaN, so the
    // block output and every residual the injection lands in are non-finite.
    for (0..2) |case| {
        var shared_values = shared;
        if (case == 1) shared_values[3] = std.math.nan(f32);
        const shared_device = try uploadF32(&gpu, &shared_values);
        var hyper_before: [tokens * streams * hidden]f32 = undefined;
        for (&hyper_before) |*value| value.* = generator.signed();

        // The two launches: the combine, then `model_inject` over its output.
        const scan_out = try gpu.allocate(tokens * hidden * 4);
        const scan_hyper = try uploadF32(&gpu, &hyper_before);
        try launchMoeCombine(
            &gpu.kernels,
            gpu.stream.handle,
            expert_device.pointer,
            index_device.pointer,
            weight_device.pointer,
            shared_device.pointer,
            logit_device.pointer,
            x_device.pointer,
            scan_out.pointer,
            tokens,
            hidden,
            top_k,
            null,
        );
        try launchInject(
            &gpu.kernels,
            gpu.stream.handle,
            scan_out.pointer,
            injection_device.pointer,
            scan_hyper.pointer,
            tokens,
            hidden,
            0,
            hidden,
            streams,
            null,
        );
        var scan_mask_before: u64 = scope;
        const scan_mask = try gpu.upload(std.mem.asBytes(&scan_mask_before));
        try launchRecordFinite(
            &gpu.kernels,
            gpu.stream.handle,
            scan_hyper.pointer,
            tokens * streams * hidden,
            scan_mask.pointer,
            layer,
        );

        // The one launch: the combine with the injection and the reduction as
        // its tail.
        const fused_out = try gpu.allocate(tokens * hidden * 4);
        const fused_hyper = try uploadF32(&gpu, &hyper_before);
        var fused_mask_before: u64 = scope;
        const fused_mask = try gpu.upload(std.mem.asBytes(&fused_mask_before));
        try launchMoeCombine(
            &gpu.kernels,
            gpu.stream.handle,
            expert_device.pointer,
            index_device.pointer,
            weight_device.pointer,
            shared_device.pointer,
            logit_device.pointer,
            x_device.pointer,
            fused_out.pointer,
            tokens,
            hidden,
            top_k,
            .{
                .weights = injection_device.pointer,
                .hyper = fused_hyper.pointer,
                .streams = streams,
                .finite = .{ .mask = fused_mask.pointer, .layer = layer },
            },
        );

        const scan_row = try std.testing.allocator.alloc(f32, tokens * hidden);
        defer std.testing.allocator.free(scan_row);
        const fused_row = try std.testing.allocator.alloc(f32, tokens * hidden);
        defer std.testing.allocator.free(fused_row);
        try downloadF32(&gpu, &scan_out, scan_row);
        try downloadF32(&gpu, &fused_out, fused_row);
        try std.testing.expectEqualSlices(
            u8,
            std.mem.sliceAsBytes(scan_row),
            std.mem.sliceAsBytes(fused_row),
        );
        const scan_values = try std.testing.allocator.alloc(f32, hyper_before.len);
        defer std.testing.allocator.free(scan_values);
        const fused_values = try std.testing.allocator.alloc(f32, hyper_before.len);
        defer std.testing.allocator.free(fused_values);
        try downloadF32(&gpu, &scan_hyper, scan_values);
        try downloadF32(&gpu, &fused_hyper, fused_values);
        try std.testing.expectEqualSlices(
            u8,
            std.mem.sliceAsBytes(scan_values),
            std.mem.sliceAsBytes(fused_values),
        );
        var expected_mask: u64 = 0;
        var got_mask: u64 = 0;
        try gpu.download(&scan_mask, std.mem.asBytes(&expected_mask));
        try gpu.download(&fused_mask, std.mem.asBytes(&got_mask));
        try std.testing.expectEqual(expected_mask, got_mask);
        // The cases must not be vacuous: the clean one leaves the residual
        // finite and the poisoned one clears the layer's bit.
        if (case == 0) {
            try std.testing.expectEqual(scope, got_mask);
            for (fused_values) |value| {
                try std.testing.expect(std.math.isFinite(value));
            }
        } else {
            try std.testing.expectEqual(
                scope & ~(@as(u64, 1) << layer),
                got_mask,
            );
        }
        // And the injection must have moved the residual, not been skipped.
        try std.testing.expect(!std.mem.eql(
            u8,
            std.mem.sliceAsBytes(&hyper_before),
            std.mem.sliceAsBytes(scan_values),
        ));
    }
}

/// The mask the host scan would leave: `scope` with `layer` cleared when any of
/// `values` is not finite. The oracle for `model_record_finite`, spelled with
/// the host predicate the guard used before it moved to the device.
fn finiteMaskAfter(values: []const f32, scope: u64, layer: u32) u64 {
    assert(values.len > 0);
    assert(layer < 64);

    var mask: u64 = scope;
    for (values) |value| {
        if (!std.math.isFinite(value)) {
            mask &= ~(@as(u64, 1) << @intCast(layer));
        } else {
            assert(std.math.isFinite(value));
        }
    }
    return mask;
}

test "the key and value gathers are one launch word for word" {
    var gpu = try TestGpu.open();
    defer gpu.close();
    var generator = Generator{ .state = 0x51ce_9008 };

    // 40 rows of a 512-wide bf16 cache gathered by 9 selection slots, one of
    // them a negative padding index, so the zero row is compared too.
    const cache_rows: u32 = 40;
    const width: u32 = 512;
    const count: u32 = 9;
    var key_cache: [cache_rows * width]f32 = undefined;
    var value_cache: [cache_rows * width]f32 = undefined;
    var key_words: [cache_rows * width]u16 = undefined;
    var value_words: [cache_rows * width]u16 = undefined;
    for (&key_cache, &value_cache, &key_words, &value_words) |*key, *value, *key_bits, *value_bits| {
        key.* = generator.signed();
        value.* = generator.signed();
        key_bits.* = quant.f32_to_bf16(key.*);
        value_bits.* = quant.f32_to_bf16(value.*);
    }
    var selection: [count]i32 = undefined;
    for (&selection, 0..) |*row, index| {
        row.* = if (index == 4) -1 else @intCast((index * 5 + 3) % cache_rows);
    }

    const key_source = try uploadBf16(&gpu, &key_words);
    const value_source = try uploadBf16(&gpu, &value_words);
    const index_device = try gpu.upload(std.mem.sliceAsBytes(&selection));

    // The two launches.
    const scan_key = try gpu.allocate(count * width * 2);
    const scan_value = try gpu.allocate(count * width * 2);
    try launchGatherBf16(
        &gpu.kernels,
        gpu.stream.handle,
        key_source.pointer,
        index_device.pointer,
        count,
        width,
        scan_key.pointer,
    );
    try launchGatherBf16(
        &gpu.kernels,
        gpu.stream.handle,
        value_source.pointer,
        index_device.pointer,
        count,
        width,
        scan_value.pointer,
    );

    // The one launch.
    const pair_key = try gpu.allocate(count * width * 2);
    const pair_value = try gpu.allocate(count * width * 2);
    try launchGatherKeyValueBf16(
        &gpu.kernels,
        gpu.stream.handle,
        key_source.pointer,
        value_source.pointer,
        index_device.pointer,
        count,
        width,
        pair_key.pointer,
        pair_value.pointer,
    );
    try gpu.stream.synchronize();

    const scan_key_words = try std.testing.allocator.alloc(u16, count * width);
    defer std.testing.allocator.free(scan_key_words);
    const scan_value_words = try std.testing.allocator.alloc(u16, count * width);
    defer std.testing.allocator.free(scan_value_words);
    const pair_key_words = try std.testing.allocator.alloc(u16, count * width);
    defer std.testing.allocator.free(pair_key_words);
    const pair_value_words = try std.testing.allocator.alloc(u16, count * width);
    defer std.testing.allocator.free(pair_value_words);
    try downloadBf16(&gpu, &scan_key, scan_key_words);
    try downloadBf16(&gpu, &scan_value, scan_value_words);
    try downloadBf16(&gpu, &pair_key, pair_key_words);
    try downloadBf16(&gpu, &pair_value, pair_value_words);

    // Non-vacuity: a gathered row is the cache's row and the padded slot is zero.
    try std.testing.expectEqualSlices(
        u16,
        key_words[@as(usize, @intCast(selection[0])) * width ..][0..width],
        pair_key_words[0..width],
    );
    for (pair_key_words[4 * width ..][0..width]) |word| {
        try std.testing.expectEqual(@as(u16, 0), word);
    }
    try std.testing.expect(!std.mem.eql(
        u8,
        std.mem.sliceAsBytes(pair_key_words),
        std.mem.sliceAsBytes(pair_value_words),
    ));
    try std.testing.expectEqualSlices(u16, scan_key_words, pair_key_words);
    try std.testing.expectEqualSlices(u16, scan_value_words, pair_value_words);
}

test "the decode out_proj gemv carries model_inject in the same launch" {
    assert(glue_threads == 256);
    var gpu = try TestGpu.open();
    defer gpu.close();
    const dense_int8 = @import("../weights/dense_int8.zig");
    var gemv_kernels = try gemv.Kernels.load();
    defer gemv_kernels.unload();
    // The per-32 scale layout this test's f32 scale words are written in: the
    // fold-free arm has no row-batched FFMA form, and the default f16 block
    // scales would read the f32 words as halves. The rows test below covers
    // both layouts.
    dense_int8.setFoldfreeForTest(false);
    dense_int8.setScalesF16ForTest(false);
    defer {
        dense_int8.setFoldfreeForTest(null);
        dense_int8.setScalesF16ForTest(null);
    }
    var generator = Generator{ .state = 0x51ce_9007 };

    // One token of the model's own `out_proj` shape class: a whole hidden row
    // (256 columns) out of a 256-deep contraction, four residual streams.
    const hidden: u32 = 256;
    const k: u32 = 256;
    const streams: u32 = 4;
    const elements: usize = @as(usize, hidden) * k;
    const blocks_per_row: u32 = k / dense_int8.block_elements;

    const codes = try std.testing.allocator.alloc(i8, elements);
    defer std.testing.allocator.free(codes);
    for (codes) |*code| {
        code.* = @intCast(@as(i32, @intFromFloat(generator.signed() * 100.0)));
    }
    const scales = try std.testing.allocator.alloc(f32, @as(usize, hidden) * blocks_per_row);
    defer std.testing.allocator.free(scales);
    for (scales) |*scale| scale.* = 0.001 + @abs(generator.signed()) * 0.01;
    var activation_f32: [k]f32 = undefined;
    var activation_bf16: [k]u16 = undefined;
    for (&activation_f32, &activation_bf16) |*value, *bits| {
        value.* = generator.signed();
        bits.* = quant.f32_to_bf16(value.*);
        value.* = quant.bf16_to_f32(bits.*);
    }
    var injection_values: [streams]f32 = undefined;
    for (&injection_values) |*value| value.* = generator.signed();
    var hyper_before: [streams * hidden]f32 = undefined;
    for (&hyper_before) |*value| value.* = generator.signed();

    const code_device = try gpu.upload(std.mem.sliceAsBytes(codes));
    const scale_device = try uploadF32(&gpu, scales);
    const injection_device = try uploadF32(&gpu, &injection_values);
    const shape = gemv.Shape{ .n = hidden, .k = k };

    // Case 0 is the Gated DeltaNet's form - a bf16 destination row and the f32
    // widen `model_inject_bf16` writes beside it - and case 1 the indexed
    // attention's, whose destination row is already f32.
    const bf16_x = try uploadBf16(&gpu, &activation_bf16);
    const f32_x = try uploadF32(&gpu, &activation_f32);
    for (0..2) |case| {
        const bf16_out = case == 0;
        // The two launches: the GEMV, then `model_inject*` over its output.
        const scan_y = try gpu.allocate(@as(u64, hidden) * 4);
        const scan_hyper = try uploadF32(&gpu, &hyper_before);
        const scan_widen = try gpu.allocate(@as(u64, hidden) * 4);
        if (bf16_out) {
            try gemv.launchGemvQ8Rows(
                &gemv_kernels,
                &gpu.stream,
                &code_device,
                &scale_device,
                &bf16_x,
                null,
                &scan_y,
                null,
                hidden,
                shape,
                1,
                null,
            );
            // The widen row `model_inject_bf16` writes, from the bf16 row the
            // scan launch left in `scan_y`'s low half: the scan form reads the
            // bf16 words, so the comparison uploads them to a bf16 view.
            try gpu.stream.synchronize();
            var widened_words: [hidden]u16 = undefined;
            try downloadBf16(&gpu, &scan_y, &widened_words);
            const scan_bf16 = try uploadBf16(&gpu, &widened_words);
            try launchInjectBf16(
                &gpu.kernels,
                gpu.stream.handle,
                scan_bf16.pointer,
                injection_device.pointer,
                scan_hyper.pointer,
                scan_widen.pointer,
                1,
                hidden,
                streams,
                null,
            );
        } else {
            try gemv.launchGemvQ8RowsF32x(
                &gemv_kernels,
                &gpu.stream,
                &code_device,
                &scale_device,
                &f32_x,
                null,
                &scan_y,
                null,
                hidden,
                0,
                shape,
                1,
                null,
            );
            try launchInject(
                &gpu.kernels,
                gpu.stream.handle,
                scan_y.pointer,
                injection_device.pointer,
                scan_hyper.pointer,
                1,
                hidden,
                0,
                hidden,
                streams,
                null,
            );
        }

        // The one launch: the GEMV with the residual injection as its tail.
        const fused_y = try gpu.allocate(@as(u64, hidden) * 4);
        const fused_hyper = try uploadF32(&gpu, &hyper_before);
        const fused_widen = try gpu.allocate(@as(u64, hidden) * 4);
        const record = gemv.RowInjection{
            .weights = injection_device.pointer,
            .residual = fused_hyper.pointer,
            .block_f32 = if (bf16_out) fused_widen.pointer else 0,
            .streams = streams,
            .hidden = hidden,
        };
        if (bf16_out) {
            try gemv.launchGemvQ8Rows(
                &gemv_kernels,
                &gpu.stream,
                &code_device,
                &scale_device,
                &bf16_x,
                null,
                &fused_y,
                null,
                hidden,
                shape,
                1,
                record,
            );
        } else {
            try gemv.launchGemvQ8RowsF32x(
                &gemv_kernels,
                &gpu.stream,
                &code_device,
                &scale_device,
                &f32_x,
                null,
                &fused_y,
                null,
                hidden,
                0,
                shape,
                1,
                record,
            );
        }
        try gpu.stream.synchronize();

        var scan_words: [hidden * 2]u16 = undefined;
        var fused_words: [hidden * 2]u16 = undefined;
        try downloadBf16(&gpu, &scan_y, &scan_words);
        try downloadBf16(&gpu, &fused_y, &fused_words);
        if (bf16_out) {
            // The bf16 destination row is the low half of the f32 allocation.
            try std.testing.expectEqualSlices(
                u16,
                scan_words[0..hidden],
                fused_words[0..hidden],
            );
        } else {
            var scan_f32: [hidden]f32 = undefined;
            var fused_f32: [hidden]f32 = undefined;
            try downloadF32(&gpu, &scan_y, &scan_f32);
            try downloadF32(&gpu, &fused_y, &fused_f32);
            try std.testing.expectEqualSlices(f32, &scan_f32, &fused_f32);
        }
        var scan_residual: [streams * hidden]f32 = undefined;
        var fused_residual: [streams * hidden]f32 = undefined;
        try downloadF32(&gpu, &scan_hyper, &scan_residual);
        try downloadF32(&gpu, &fused_hyper, &fused_residual);
        try std.testing.expectEqualSlices(f32, &scan_residual, &fused_residual);
        // Non-vacuity: the residual actually moved, so an equality of two
        // untouched buffers cannot pass this.
        var moved: u32 = 0;
        for (scan_residual, hyper_before) |after, before| {
            if (after != before) moved += 1;
        }
        try std.testing.expect(moved == streams * hidden);
        if (bf16_out) {
            var scan_widened: [hidden]f32 = undefined;
            var fused_widened: [hidden]f32 = undefined;
            try downloadF32(&gpu, &scan_widen, &scan_widened);
            try downloadF32(&gpu, &fused_widen, &fused_widened);
            try std.testing.expectEqualSlices(f32, &scan_widened, &fused_widened);
        }
    }
}

/// The rows forms' own comparison: a `k + 1`-row verify's `out_proj` with the
/// residual injection as its GEMV's tail against the two launches it replaces
/// (`gemv_q8_rows_shared` / `gemv_q8_rows_f32x` / `..._split`, then
/// `model_inject_bf16` / `model_inject`), byte for byte over every row.
///
/// The scan side is the engine's present rows sequence, so a word here is the
/// word the verify form writes today; the one-launch side is what it writes
/// with the injection folded in. `case` 0 is the Gated DeltaNet's bf16
/// destination with the f32 widen beside it, 1 the indexed attention's f32 row
/// on the whole-block grid and 2 on the split grid.
fn checkRowsInjectionFolded(
    gpu: *TestGpu,
    gemv_kernels: *const gemv.Kernels,
    code_device: *const cuda_context.DeviceBuffer,
    scale_device: *const cuda_context.DeviceBuffer,
    hidden: u32,
    k: u32,
    streams: u32,
    rows: u32,
    case: u32,
    activation_f32: []const f32,
    activation_bf16: []const u16,
    injection_values: []const f32,
    hyper_before: []const f32,
) !void {
    assert(rows > 0 and rows <= gemv.shared_tokens_max);
    assert(case < 3);
    assert(activation_f32.len == @as(usize, rows) * k);
    assert(activation_bf16.len == activation_f32.len);
    assert(injection_values.len == @as(usize, rows) * streams);
    assert(hyper_before.len == @as(usize, rows) * streams * hidden);

    const bf16_out = case == 0;
    const split = case == 2;
    const shape = gemv.Shape{ .n = hidden, .k = k };
    const injection_device = try uploadF32(gpu, injection_values);
    const bf16_x = try uploadBf16(gpu, activation_bf16);
    const f32_x = try uploadF32(gpu, activation_f32);
    const element_bytes: u64 = if (bf16_out) 2 else 4;
    const y_bytes: u64 = @as(u64, rows) * hidden * element_bytes;
    const widen_bytes: u64 = @as(u64, rows) * hidden * 4;

    // The two launches the engine runs today: the product over every row, then
    // the residual update over the same rows.
    const scan_y = try gpu.allocate(y_bytes);
    const scan_hyper = try uploadF32(gpu, hyper_before);
    const scan_widen = try gpu.allocate(widen_bytes);
    if (bf16_out) {
        try gemv.launchGemvQ8RowsShared(
            gemv_kernels,
            &gpu.stream,
            code_device,
            scale_device,
            &bf16_x,
            &scan_y,
            hidden,
            0,
            shape,
            rows,
            null,
        );
        try launchInjectBf16(
            &gpu.kernels,
            gpu.stream.handle,
            scan_y.pointer,
            injection_device.pointer,
            scan_hyper.pointer,
            scan_widen.pointer,
            rows,
            hidden,
            streams,
            null,
        );
    } else {
        if (split) {
            try gemv.launchGemvQ8RowsF32xSplit(
                gemv_kernels,
                &gpu.stream,
                code_device,
                scale_device,
                &f32_x,
                null,
                &scan_y,
                null,
                hidden,
                0,
                shape,
                rows,
                null,
            );
        } else {
            try gemv.launchGemvQ8RowsF32x(
                gemv_kernels,
                &gpu.stream,
                code_device,
                scale_device,
                &f32_x,
                null,
                &scan_y,
                null,
                hidden,
                0,
                shape,
                rows,
                null,
            );
        }
        try launchInject(
            &gpu.kernels,
            gpu.stream.handle,
            scan_y.pointer,
            injection_device.pointer,
            scan_hyper.pointer,
            rows,
            hidden,
            0,
            hidden,
            streams,
            null,
        );
    }

    // The one launch: the same product with the residual injection as its tail.
    const fused_y = try gpu.allocate(y_bytes);
    const fused_hyper = try uploadF32(gpu, hyper_before);
    const fused_widen = try gpu.allocate(widen_bytes);
    const record = gemv.RowInjection{
        .weights = injection_device.pointer,
        .residual = fused_hyper.pointer,
        .block_f32 = if (bf16_out) fused_widen.pointer else 0,
        .streams = streams,
        .hidden = hidden,
    };
    if (bf16_out) {
        try gemv.launchGemvQ8RowsShared(
            gemv_kernels,
            &gpu.stream,
            code_device,
            scale_device,
            &bf16_x,
            &fused_y,
            hidden,
            0,
            shape,
            rows,
            record,
        );
    } else if (split) {
        try gemv.launchGemvQ8RowsF32xSplit(
            gemv_kernels,
            &gpu.stream,
            code_device,
            scale_device,
            &f32_x,
            null,
            &fused_y,
            null,
            hidden,
            0,
            shape,
            rows,
            record,
        );
    } else {
        try gemv.launchGemvQ8RowsF32x(
            gemv_kernels,
            &gpu.stream,
            code_device,
            scale_device,
            &f32_x,
            null,
            &fused_y,
            null,
            hidden,
            0,
            shape,
            rows,
            record,
        );
    }
    try gpu.stream.synchronize();

    const count: usize = @as(usize, rows) * hidden;
    if (bf16_out) {
        const scan_words = try std.testing.allocator.alloc(u16, count);
        defer std.testing.allocator.free(scan_words);
        const fused_words = try std.testing.allocator.alloc(u16, count);
        defer std.testing.allocator.free(fused_words);
        try downloadBf16(gpu, &scan_y, scan_words);
        try downloadBf16(gpu, &fused_y, fused_words);
        try std.testing.expectEqualSlices(u16, scan_words, fused_words);
    } else {
        const scan_words = try std.testing.allocator.alloc(f32, count);
        defer std.testing.allocator.free(scan_words);
        const fused_words = try std.testing.allocator.alloc(f32, count);
        defer std.testing.allocator.free(fused_words);
        try downloadF32(gpu, &scan_y, scan_words);
        try downloadF32(gpu, &fused_y, fused_words);
        try std.testing.expectEqualSlices(f32, scan_words, fused_words);
    }

    const scan_residual = try std.testing.allocator.alloc(f32, hyper_before.len);
    defer std.testing.allocator.free(scan_residual);
    const fused_residual = try std.testing.allocator.alloc(f32, hyper_before.len);
    defer std.testing.allocator.free(fused_residual);
    try downloadF32(gpu, &scan_hyper, scan_residual);
    try downloadF32(gpu, &fused_hyper, fused_residual);
    try std.testing.expectEqualSlices(f32, scan_residual, fused_residual);
    // Non-vacuity: every row's every stream moved, so a tail that wrote one
    // token's row `rows` times cannot pass.
    var moved: u32 = 0;
    for (fused_residual, hyper_before) |after, before| {
        if (after != before) moved += 1;
    }
    std.debug.print(
        "    rows injection folded rows={d} case={d}: {d} of {d} residual words moved\n",
        .{ rows, case, moved, fused_residual.len },
    );
    try std.testing.expect(moved == fused_residual.len);
    if (bf16_out) {
        const scan_widened = try std.testing.allocator.alloc(f32, count);
        defer std.testing.allocator.free(scan_widened);
        const fused_widened = try std.testing.allocator.alloc(f32, count);
        defer std.testing.allocator.free(fused_widened);
        try downloadF32(gpu, &scan_widen, scan_widened);
        try downloadF32(gpu, &fused_widen, fused_widened);
        try std.testing.expectEqualSlices(f32, scan_widened, fused_widened);
    }
}

test "the rows out_proj gemv carries model_inject in the same launch" {
    assert(glue_threads == 256);
    var gpu = try TestGpu.open();
    defer gpu.close();
    const dense_int8 = @import("../weights/dense_int8.zig");
    var gemv_kernels = try gemv.Kernels.load();
    defer gemv_kernels.unload();
    dense_int8.setFoldfreeForTest(false);
    defer dense_int8.setFoldfreeForTest(null);
    defer dense_int8.setScalesF16ForTest(null);
    var generator = Generator{ .state = 0x51ce_9008 };

    // A block's `out_proj` shape class: a whole hidden row (256 columns) out of
    // a 256-deep contraction, four residual streams.
    const hidden: u32 = 256;
    const k: u32 = 256;
    const streams: u32 = 4;
    const elements: usize = @as(usize, hidden) * k;
    const blocks_per_row: u32 = k / dense_int8.block_elements;

    const codes = try std.testing.allocator.alloc(i8, elements);
    defer std.testing.allocator.free(codes);
    for (codes) |*code| {
        code.* = @intCast(@as(i32, @intFromFloat(generator.signed() * 100.0)));
    }
    const scales = try std.testing.allocator.alloc(f32, @as(usize, hidden) * blocks_per_row);
    defer std.testing.allocator.free(scales);
    for (scales) |*scale| scale.* = 0.001 + @abs(generator.signed()) * 0.01;
    const code_device = try gpu.upload(std.mem.sliceAsBytes(codes));
    const scale_f32_device = try uploadF32(&gpu, scales);
    const half_scales = try std.testing.allocator.alloc(f16, scales.len);
    defer std.testing.allocator.free(half_scales);
    dense_int8.narrowScales(half_scales, scales);
    const scale_f16_device = try gpu.upload(std.mem.sliceAsBytes(half_scales));

    // The verify's row counts: `k + 1` for k = 0, 1, 2, 4, 8.
    const row_counts = [_]u32{ 1, 2, 3, 5, 9 };
    for (row_counts) |rows| {
        const tokens: usize = @intCast(rows);
        const activation_f32 = try std.testing.allocator.alloc(f32, tokens * k);
        defer std.testing.allocator.free(activation_f32);
        const activation_bf16 = try std.testing.allocator.alloc(u16, tokens * k);
        defer std.testing.allocator.free(activation_bf16);
        for (activation_f32, activation_bf16) |*value, *bits| {
            value.* = generator.signed();
            bits.* = quant.f32_to_bf16(value.*);
            value.* = quant.bf16_to_f32(bits.*);
        }
        const injection_values = try std.testing.allocator.alloc(f32, tokens * streams);
        defer std.testing.allocator.free(injection_values);
        for (injection_values) |*value| value.* = generator.signed();
        const hyper_before = try std.testing.allocator.alloc(f32, tokens * streams * hidden);
        defer std.testing.allocator.free(hyper_before);
        for (hyper_before) |*value| value.* = generator.signed();

        for ([_]bool{ false, true }) |scale_f16| {
            dense_int8.setScalesF16ForTest(scale_f16);
            std.debug.print("    rows injection folded: scale layout {s}\n", .{
                if (scale_f16) "f16" else "f32",
            });
            const scale_device = if (scale_f16) &scale_f16_device else &scale_f32_device;
            for (0..3) |case| {
                try checkRowsInjectionFolded(
                    &gpu,
                    &gemv_kernels,
                    &code_device,
                    scale_device,
                    hidden,
                    k,
                    streams,
                    rows,
                    @intCast(case),
                    activation_f32,
                    activation_bf16,
                    injection_values,
                    hyper_before,
                );
            }
        }
    }
}

test "the finiteness reduction clears one layer's bit, and only for what it scans" {
    assert(glue_threads == 256);
    var gpu = try TestGpu.open();
    defer gpu.close();
    var generator = Generator{ .state = 0x51ce_9002 };

    // 4099 values: seventeen blocks, the last one part full, so both the grid's
    // stride and its tail are exercised.
    const count: usize = 4099;
    const values = try std.testing.allocator.alloc(f32, count);
    defer std.testing.allocator.free(values);
    for (values) |*value| {
        value.* = generator.signed() * 8.0;
    }
    // The layers in scope, as the walk uploads them: every bit set, because a
    // reduction can only clear.
    const scope: u64 = 0b1111;

    var mask_before: u64 = scope;
    const mask = try gpu.upload(std.mem.asBytes(&mask_before));

    // 1. A finite residual leaves every bit set.
    const clean = try uploadF32(&gpu, values);
    try launchRecordFinite(
        &gpu.kernels,
        gpu.stream.handle,
        clean.pointer,
        @intCast(count),
        mask.pointer,
        1,
    );
    var after: u64 = 0;
    try gpu.download(&mask, std.mem.asBytes(&after));
    try std.testing.expectEqual(scope, after);
    try std.testing.expectEqual(finiteMaskAfter(values, scope, 1), after);

    // 2. A NaN in the first block of a layer's residual clears that layer's bit
    // and no other. The mask is re-uploaded per case, because a reduction is
    // defined against the seeded scope and never sets a bit.
    values[0] = std.math.nan(f32);
    const poisoned = try uploadF32(&gpu, values);
    mask_before = scope;
    const second = try gpu.upload(std.mem.asBytes(&mask_before));
    try launchRecordFinite(
        &gpu.kernels,
        gpu.stream.handle,
        poisoned.pointer,
        @intCast(count),
        second.pointer,
        2,
    );
    try gpu.download(&second, std.mem.asBytes(&after));
    try std.testing.expectEqual(finiteMaskAfter(values, scope, 2), after);
    try std.testing.expectEqual(scope & ~(@as(u64, 1) << 2), after);

    // 3. The same values scanned for a different layer name a different bit:
    // the answer is a function of (values, layer), not of a constant.
    mask_before = scope;
    const third = try gpu.upload(std.mem.asBytes(&mask_before));
    try launchRecordFinite(
        &gpu.kernels,
        gpu.stream.handle,
        poisoned.pointer,
        @intCast(count),
        third.pointer,
        3,
    );
    try gpu.download(&third, std.mem.asBytes(&after));
    try std.testing.expectEqual(scope & ~(@as(u64, 1) << 3), after);

    // 4. An infinity in the LAST block — the grid's tail — is the other way out
    // of the finite set, and a reduction that only reduced within a block would
    // miss it here.
    values[0] = -1.0;
    values[count / 2] = std.math.inf(f32);
    values[count - 1] = -std.math.inf(f32);
    const infinite = try uploadF32(&gpu, values);
    mask_before = scope;
    const fourth = try gpu.upload(std.mem.asBytes(&mask_before));
    try launchRecordFinite(
        &gpu.kernels,
        gpu.stream.handle,
        infinite.pointer,
        @intCast(count),
        fourth.pointer,
        0,
    );
    try gpu.download(&fourth, std.mem.asBytes(&after));
    try std.testing.expectEqual(finiteMaskAfter(values, scope, 0), after);
    try std.testing.expectEqual(scope & ~@as(u64, 1), after);

    // 5. The vacuity half: a finite buffer scanned while the poisoned one still
    // holds a NaN leaves the bit set. The reduction sees the buffer it is
    // given, so cases 1-4 are statements about the residual the walk hands it.
    mask_before = scope;
    const fifth = try gpu.upload(std.mem.asBytes(&mask_before));
    try launchRecordFinite(
        &gpu.kernels,
        gpu.stream.handle,
        clean.pointer,
        @intCast(count),
        fifth.pointer,
        0,
    );
    try gpu.download(&fifth, std.mem.asBytes(&after));
    try std.testing.expectEqual(scope, after);
    try std.testing.expect(after & 1 != 0);
}
