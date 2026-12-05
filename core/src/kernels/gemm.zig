//! Prefill GEMM harness: every kernel in `gemm.cu` against the f32 oracle.
//!
//! Accuracy is reported as three separate comparisons, never conflated, because
//! they answer three different questions and only two of them are gates
//! (`.agents/tasks/review-gate.md` §5). Every comparison gives both sides the
//! same inputs: the oracle's operands are rounded to the kernel's dtype first.
//! The output is f32 (see the `C` note in `gemm.cu`), so there is no half-bf16
//! floor to sit above; the engine's dtype policy is a model-level question for
//! I-013, never part of a kernel comparison.
//!
//! The three tiers:
//!
//!   tier 1  OPERAND-EXACT, assert <= 1e-6. Both sides get the operands the
//!           kernel actually multiplies (activations quantised with the
//!           kernel's own per-16 recipe, weights dequantised from the repacked
//!           FP4). This pins the kernel machinery: the weight repack, the
//!           A/B/SFA/SFB fragment layouts and the epilogue. Measured 5e-8.
//!   tier 2  W4A16, assert <= 5e-4. The dequantising path against an f32 oracle
//!           on the dequantised weights, with bf16 activations. The
//!           dequantisation is lossless — an e2m1 value times a ue4m3 scale
//!           needs six mantissa bits and bf16 has eight — so the only residual
//!           is f32 accumulation order. Measured 1e-6.
//! Every case also re-runs its kernel and requires bit-identical output, which
//! is what pins the cp.async pipeline and the zero-filled padding.
//!
//!   tier 3  W4A4 against the checkpoint's original f32 weights, REPORTED ONLY:
//!           "labelled W4A4 quality trade - NOT a kernel gate". Measured
//!           1.2e-1 .. 1.8e-1, and that number is a property of FP4, not of this
//!           code: E2M1 rounding of both iid-uniform operands gives ~10 %
//!           per-element RMS, and for iid data the dot-product error scales
//!           with sqrt(K) exactly like the signal, so it never shrinks with K.
//!           W4A4 is a *model-level* quality question, gated at I-020 by
//!           delta-NLL and router top-k agreement; if it proves too lossy the
//!           fallback is `kind::f8f6f4` e2m1 x e4m3 (W4A8), also available here.
//!
//! Two shapes are compared in full; every other shape is compared on a per-tile
//! sample (a row from every 64-row block, two columns from every 64-column
//! block), which catches a tile-, warp- or block-dependent bug without spending
//! minutes in the oracle. Throughput is reported per case against the peak
//! measured in the same run by `hw/gemm_peak.zig`; that peak is also what
//! `inferno-probe` records in `bench/hw-probe.json`.

const std = @import("std");

const cuda_context = @import("../hw/api.zig").cuda_context;
const cuda_driver = @import("../hw/api.zig").cuda_driver;
const gemm = @import("../hw/gemm.zig");
const gemm_peak = @import("../hw/gemm_peak.zig");
const ref_fixtures = @import("../ref/fixtures.zig");
const ref_nvfp4 = @import("../ref/nvfp4.zig");
const ref_ops = @import("../ref/ops.zig");
const pack_nvfp4 = @import("../weights/pack_nvfp4.zig");
const quant = @import("../weights/quant.zig");
const gemv = @import("gemv.zig");
const generated_cubins = @import("generated_cubins");

const assert = std.debug.assert;

/// Activation row counts the harness exercises, from decode-sized to prefill.
pub const case_rows = [_]u32{ 1, 16, 128, 512, 2048 };

/// Weight shapes the harness exercises: the real projections of the checkpoint.
pub const case_columns = [_]struct { n: u32, k: u32 }{
    .{ .n = 10240, .k = 2560 },
    .{ .n = 6144, .k = 2560 },
    .{ .n = 2560, .k = 6144 },
    .{ .n = 12288, .k = 2560 },
    .{ .n = 640, .k = 2560 },
};

/// Tier 1: the kernel machinery, against the operands it really multiplies.
const kernel_machinery_tolerance: f64 = 1e-6;
/// Round-off budget of the bf16 path: the operands are exact, so only the
/// accumulation order differs.
const bf16_tolerance: f64 = 1e-4;
/// Budget of the e4m3 path. The operands are exact, but the e4m3 MMA truncates
/// its internal accumulator: measured 1.3e-3 of max|ref| at K=2560 against an
/// exact f64 dot product, and flat in K from 128 to 2560.
const fp8_tolerance: f64 = 5e-3;
/// Tier 2: the dequantising NVFP4 path.
const nvfp4_dequant_tolerance: f64 = 5e-4;

/// At or below this many rows the whole matrix is compared, not a sample.
const dense_row_limit: u32 = 16;

/// Which distribution the synthetic fixtures draw from.
///
/// `uniform` is the bounded [-1, 1) distribution the error budgets in the header
/// are reasoned about: every 16-value block has the same amax, which is the
/// worst case for FP4. `realistic` is the shape real tensors have - roughly
/// Gaussian, per-row scale variation, a heavy tail - and is what the
/// production-magnitude case uses, because a value distribution that never
/// stresses the dynamic range is as weak a detector as a tiny shape.
const ValueModel = enum {
    uniform,
    realistic,

    /// A bound on |value|, from which the per-tensor scale follows.
    fn bound(model: ValueModel) f32 {
        return switch (model) {
            .uniform => 1.0,
            .realistic => 2.0,
        };
    }
};

/// Weight magnitudes are uniform in `[-1, 1)` for the bounded model.
const weight_bound: f32 = 1.0;

/// Seed of the fixture generator, so a failure reproduces exactly.
const fixture_seed: u32 = 0x5eed_1234;

/// Runs per timed measurement in the shape table.
const timing_samples: u32 = 3;

/// First component of the output matrix, printed with every case.
const report_components: u32 = 4;

/// Finds the `gemm` cubin in the generated table.
pub fn cubinBytes() ![]const u8 {
    assert(generated_cubins.cubins.len > 0);
    assert(@sizeOf(generated_cubins.Cubin) > 0);

    for (generated_cubins.cubins) |entry| {
        if (std.mem.eql(u8, std.mem.span(entry.name), "gemm")) {
            const bytes = entry.bytes[0..entry.length];
            assert(bytes.len > 0);
            return bytes;
        }
    }
    return error.GemmCubinMissing;
}

/// Linear congruential generator: one fixed stream, no library dependency.
fn nextRandom(state: *u32) u32 {
    assert(state.* != 0);
    assert(fixture_seed != 0);

    state.* = state.* *% 1_664_525 +% 1_013_904_223;
    return state.*;
}

/// A value uniform in `[-1, 1)`: from that bound the per-tensor scale follows
/// without a second pass over the weights.
fn uniformSigned(state: *u32) f32 {
    assert(fixture_seed != 0);
    assert(weight_bound == 1.0);
    assert(ValueModel.uniform.bound() == weight_bound);

    const raw: i32 = @bitCast(nextRandom(state));
    const result = @as(f32, @floatFromInt(raw >> 8)) / 8_388_608.0;
    assert(result >= -1.0);
    assert(result < 1.0);
    return result;
}

/// A roughly standard normal sample: the sum of three uniforms, rescaled. It
/// costs three generator steps instead of a transcendental, and the heavy tail
/// the FP4 trade cares about is added explicitly by the caller.
fn standardNormal(state: *u32) f32 {
    assert(fixture_seed != 0);

    var total: f32 = 0;
    for (0..3) |_| {
        total += (uniformSigned(state) + 1.0) * 0.5;
    }
    const result = (total - 1.5) * 2.0;
    assert(@abs(result) < 3.0);
    return result;
}

/// One realistic weight value: a per-tensor magnitude typical of a projection,
/// per-row variation, and a sparse heavy tail.
fn realisticWeight(state: *u32, row_scale: f32) f32 {
    assert(row_scale > 0);
    assert(row_scale <= 0.1);

    var value = standardNormal(state) * row_scale;
    if (nextRandom(state) % 1000 == 0) {
        value *= 15.0;
    }
    assert(@abs(value) <= ValueModel.realistic.bound());
    return value;
}

/// One realistic activation value: unit-ish scale with per-row variation and a
/// sparse heavy tail, which is what makes per-16 dynamic scaling earn its keep.
fn realisticActivation(state: *u32, row_scale: f32) f32 {
    assert(row_scale > 0);
    assert(row_scale <= 8.0);

    var value = standardNormal(state) * row_scale;
    if (nextRandom(state) % 1000 == 0) {
        value *= 10.0;
    }
    return value;
}

/// Rounds to nearest with ties to even, for a non-negative f32 up to 16.
fn roundHalfEven(value: f32) f32 {
    assert(value >= 0);
    assert(value <= 16.0);

    const floored = @floor(value);
    const fraction = value - floored;
    if (fraction > 0.5) {
        return floored + 1.0;
    } else if (fraction < 0.5) {
        return floored;
    } else {
        // A tie rounds to whichever neighbour is even.
        const half = floored / 2.0;
        return if (@floor(half) == half) floored else floored + 1.0;
    }
}

/// Rounds an f32 to e4m3 with ties to even and saturation at 448, matching
/// `__nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3)` in the kernel.
pub fn e4m3Encode(value: f32) u8 {
    assert(value == value);
    assert(@abs(value) <= std.math.floatMax(f32));

    const sign: u8 = if (value < 0) 0x80 else 0x00;
    const magnitude = @abs(value);
    if (magnitude >= quant.fp8_max_magnitude) {
        // 448 = 0b0_1111_110 is the largest finite e4m3 value.
        return sign | 0x7e;
    }
    if (magnitude < 0x1p-10) {
        return sign;
    }
    if (magnitude < 0x1p-6) {
        // Subnormal e4m3: the step is 2^-9, so the mantissa is the count of it.
        const steps = magnitude * 512.0;
        const rounded = roundHalfEven(steps);
        assert(rounded <= 8.0);
        return sign | @as(u8, @intFromFloat(rounded));
    }

    const bits: u32 = @bitCast(magnitude);
    const exponent: i32 = @as(i32, @intCast((bits >> 23) & 0xff)) - 127;
    const dropped = bits & 0xfffff;
    var mantissa: u32 = (bits >> 20) & 0x7;
    if (dropped > 0x80000 or (dropped == 0x80000 and (mantissa & 1) == 1)) {
        mantissa += 1;
    }
    var field: i32 = exponent + 7;
    if (mantissa == 8) {
        mantissa = 0;
        field += 1;
    }
    if (field > 15 or (field == 15 and mantissa > 6)) {
        return sign | 0x7e;
    }
    assert(field >= 1);
    assert(mantissa <= 7);
    return sign | (@as(u8, @intCast(field)) << 3) | @as(u8, @intCast(mantissa));
}

/// Rounds to the nearest e2m1 grid point: the kernel's midpoint rule.
pub fn encodeE2m1(value: f32) u8 {
    assert(value == value);

    const magnitude = @abs(value);
    var code: u8 = 0;
    if (magnitude >= 5.0) {
        code = 7;
    } else if (magnitude >= 3.5) {
        code = 6;
    } else if (magnitude >= 2.5) {
        code = 5;
    } else if (magnitude >= 1.75) {
        code = 4;
    } else if (magnitude >= 1.25) {
        code = 3;
    } else if (magnitude >= 0.75) {
        code = 2;
    } else if (magnitude >= 0.25) {
        code = 1;
    } else {
        code = 0;
    }
    return if (value < 0) code | 8 else code;
}

/// Quantises one f32 weight row into the checkpoint's NVFP4 layout with the same
/// recipe the GPU uses for activations: the block scale is `amax / 6` as ue4m3
/// (here divided by the per-tensor scale that the epilogue re-applies), and the
/// nibbles are formed against the *stored* scale.
pub fn quantizeWeightRow(
    row: []const f32,
    scale2: f32,
    packed_weights: []u8,
    scales: []u8,
) void {
    assert(row.len % quant.nvfp4_block_size == 0);
    assert(packed_weights.len == row.len / 2);
    assert(scales.len == row.len / quant.nvfp4_block_size);
    assert(scale2 > 0);

    const block = quant.nvfp4_block_size;
    for (scales, 0..) |*scale_byte, block_index| {
        const values = row[block_index * block ..][0..block];
        var largest: f32 = 0;
        for (values) |value| {
            largest = @max(largest, @abs(value));
        }
        const requested = if (largest > 0) largest / 6.0 / scale2 else 1.0;
        scale_byte.* = e4m3Encode(requested);
        const stored = quant.f8_e4m3_to_f32(@enumFromInt(scale_byte.*)) * scale2;
        for (values, 0..) |value, offset| {
            const nibble = encodeE2m1(if (stored > 0) value / stored else 0.0);
            const index = block_index * (block / 2) + offset / 2;
            if (offset % 2 == 0) {
                packed_weights[index] = nibble;
            } else {
                packed_weights[index] |= nibble << 4;
            }
        }
    }
    assert(packed_weights.len == row.len / 2);
}

/// One open device, its stream and the five GEMM kernels.
const Harness = struct {
    context: cuda_context.Context,
    stream: cuda_context.Stream,
    kernels: gemm.Kernels,
    device: cuda_driver.Device,

    fn open() !Harness {
        var devices: [cuda_driver.device_count_max]cuda_driver.Device = undefined;
        const count = try cuda_driver.query_devices(devices[0..]);
        assert(count > 0);
        assert(count <= cuda_driver.device_count_max);

        var harness: Harness = undefined;
        harness.device = devices[0];
        harness.context = try cuda_context.Context.retain(&devices[0]);
        try harness.context.set_current();
        harness.stream = try cuda_context.Stream.create();
        harness.kernels = try gemm.Kernels.init(try cubinBytes());
        assert(@intFromPtr(harness.stream.handle) != 0);
        return harness;
    }

    fn close(harness: *Harness) void {
        assert(@intFromPtr(harness.stream.handle) != 0);
        assert(@intFromPtr(harness.kernels.bf16.handle) != 0);

        harness.kernels.deinit();
        harness.stream.destroy();
        harness.context.release();
    }
};

/// A device allocation with a host mirror in 32-bit words.
const Staged = struct {
    device: cuda_context.DeviceBuffer,
    words: []u32,

    fn init(
        allocator: std.mem.Allocator,
        harness: *Harness,
        bytes: u64,
    ) !Staged {
        assert(bytes > 0);
        assert(bytes % 4 == 0);

        const rounded = (bytes + gemm.staging_page_bytes - 1) /
            gemm.staging_page_bytes * gemm.staging_page_bytes;
        const words = try allocator.alloc(u32, @intCast(rounded / 4));
        @memset(words, 0);
        const device = try cuda_context.DeviceBuffer.allocate(rounded);
        try gemm.upload(&harness.stream, &device, std.mem.sliceAsBytes(words));
        assert(words.len == rounded / 4);
        return .{ .device = device, .words = words };
    }

    fn deinit(staged: *Staged, allocator: std.mem.Allocator) void {
        assert(staged.words.len > 0);
        assert(staged.device.pointer != 0);

        staged.device.free();
        allocator.free(staged.words);
    }

    fn floats(staged: *const Staged) []const f32 {
        assert(staged.words.len > 0);
        return @ptrCast(staged.words);
    }
};

/// Host fixtures for one `[N, K]` weight matrix, in every layout under test.
const Weights = struct {
    n: u32,
    k: u32,
    scale2: f32,
    packed_weights: []u8,
    scales: []u8,
    e4m3: []u8,
    bf16: []u16,
    fragment: []u32,
    fragment_scales: []u32,
    /// Columns the oracle checks, and their original f32 values.
    sampled: []u32,
    sampled_f32: []f32,
    model: ValueModel,
    device_packed: cuda_context.DeviceBuffer,
    device_scales: cuda_context.DeviceBuffer,
    device_fragment: cuda_context.DeviceBuffer,
    device_fragment_scales: cuda_context.DeviceBuffer,
    device_e4m3: cuda_context.DeviceBuffer,
    device_bf16: cuda_context.DeviceBuffer,
    /// bf16 mirror the exact FP4 path dequantises into.
    device_dequantised: cuda_context.DeviceBuffer,

    fn init(
        allocator: std.mem.Allocator,
        harness: *Harness,
        n: u32,
        k: u32,
        model: ValueModel,
    ) !Weights {
        assert(n % gemm.tile_n == 0);
        assert(k % gemm.nvfp4_k == 0);

        // ModelOpt's per-tensor scale for a tensor bounded by the model's bound.
        const scale2 = model.bound() / (6.0 * quant.fp8_max_magnitude);
        const buffers = pack_nvfp4.weightBuffers(n, k);
        const columns = try sampleColumns(allocator, n);
        errdefer allocator.free(columns);

        var weights: Weights = .{
            .n = n,
            .k = k,
            .scale2 = scale2,
            .packed_weights = try allocator.alloc(u8, @intCast(buffers.packed_bytes)),
            .scales = try allocator.alloc(u8, @intCast(buffers.scale_bytes)),
            .e4m3 = try allocator.alloc(u8, @as(usize, n) * k),
            .bf16 = try allocator.alloc(u16, @as(usize, n) * k),
            .fragment = try allocator.alloc(
                u32,
                @intCast(pack_nvfp4.weightFragmentWords(n, k)),
            ),
            .fragment_scales = try allocator.alloc(
                u32,
                @intCast(pack_nvfp4.weightScaleWords(n, k)),
            ),
            .sampled = columns,
            .sampled_f32 = try allocator.alloc(f32, columns.len * k),
            .model = model,
            .device_packed = undefined,
            .device_scales = undefined,
            .device_fragment = undefined,
            .device_fragment_scales = undefined,
            .device_e4m3 = undefined,
            .device_bf16 = undefined,
            .device_dequantised = undefined,
        };
        try generateWeights(allocator, &weights);

        weights.device_packed = try allocateAndUpload(&harness.stream, weights.packed_weights);
        weights.device_scales = try allocateAndUpload(&harness.stream, weights.scales);
        weights.device_fragment = try allocateAndUpload(
            &harness.stream,
            std.mem.sliceAsBytes(weights.fragment),
        );
        weights.device_fragment_scales = try allocateAndUpload(
            &harness.stream,
            std.mem.sliceAsBytes(weights.fragment_scales),
        );
        weights.device_e4m3 = try allocateAndUpload(&harness.stream, weights.e4m3);
        weights.device_bf16 = try allocateAndUpload(
            &harness.stream,
            std.mem.sliceAsBytes(weights.bf16),
        );
        const dequantised_bytes = @as(usize, n) * k * 2;
        const placeholder = try allocator.alloc(u8, dequantised_bytes);
        defer allocator.free(placeholder);
        @memset(placeholder, 0);
        weights.device_dequantised = try allocateAndUpload(
            &harness.stream,
            placeholder,
        );
        return weights;
    }

    fn deinit(weights: *Weights, allocator: std.mem.Allocator) void {
        assert(weights.sampled.len > 0);
        assert(weights.n % gemm.tile_n == 0);

        weights.device_dequantised.free();
        weights.device_bf16.free();
        weights.device_e4m3.free();
        weights.device_fragment_scales.free();
        weights.device_fragment.free();
        weights.device_scales.free();
        weights.device_packed.free();
        allocator.free(weights.sampled_f32);
        allocator.free(weights.fragment_scales);
        allocator.free(weights.fragment);
        allocator.free(weights.bf16);
        allocator.free(weights.e4m3);
        allocator.free(weights.scales);
        allocator.free(weights.packed_weights);
        allocator.free(weights.sampled);
    }
};

/// Allocates a device buffer and uploads `contents` into it.
fn allocateAndUpload(
    stream: *const cuda_context.Stream,
    contents: []const u8,
) !cuda_context.DeviceBuffer {
    assert(contents.len > 0);
    assert(contents.len <= std.math.maxInt(u32));

    const device = try cuda_context.DeviceBuffer.allocate(@intCast(
        (@as(u64, contents.len) + gemm.staging_page_bytes - 1) /
            gemm.staging_page_bytes * gemm.staging_page_bytes,
    ));
    try gemm.upload(stream, &device, contents);
    assert(device.bytes >= contents.len);
    return device;
}

/// Columns of the weight matrix the oracle checks: two per 64-column block.
fn sampleColumns(allocator: std.mem.Allocator, n: u32) ![]u32 {
    assert(n % gemm.tile_n == 0);
    assert(n > 0);

    const blocks = n / gemm.tile_n;
    const columns = try allocator.alloc(u32, blocks * 2);
    for (0..blocks) |block| {
        const first: u32 = @intCast(block * gemm.tile_n);
        columns[block * 2] = first;
        columns[block * 2 + 1] = first + gemm.tile_n / 2;
    }
    assert(columns.len == blocks * 2);
    return columns;
}

/// Rows of the activation matrix the oracle checks: one per 64-row block plus
/// the last row, or every row when `M <= dense_row_limit`.
fn sampleRows(allocator: std.mem.Allocator, m: u32) ![]u32 {
    assert(m > 0);
    assert(m <= gemm.m_max);

    if (m <= dense_row_limit) {
        const rows = try allocator.alloc(u32, m);
        for (rows, 0..) |*row, index| {
            row.* = @intCast(index);
        }
        return rows;
    }
    const blocks = (m + gemm.tile_m - 1) / gemm.tile_m;
    const rows = try allocator.alloc(u32, blocks + 1);
    for (0..blocks) |block| {
        const row: u32 = @intCast(block * gemm.tile_m);
        rows[block] = if (row < m) row else m - 1;
    }
    rows[blocks] = m - 1;
    assert(rows.len == blocks + 1);
    return rows;
}

/// Fills every host layout of one weight matrix from the same f32 stream.
fn generateWeights(allocator: std.mem.Allocator, weights: *Weights) !void {
    assert(weights.k % quant.nvfp4_block_size == 0);
    assert(weights.sampled_f32.len == weights.sampled.len * weights.k);

    var state = fixture_seed;
    const row = try allocator.alloc(f32, weights.k);
    defer allocator.free(row);

    var sampled_index: usize = 0;
    for (0..weights.n) |n| {
        // Each output row carries its own magnitude, as a trained projection
        // does; the uniform model keeps every row identical on purpose.
        const row_scale = 0.02 * (1.0 + 0.3 * uniformSigned(&state));
        for (row) |*value| {
            value.* = switch (weights.model) {
                .uniform => uniformSigned(&state) * weight_bound,
                .realistic => realisticWeight(&state, row_scale),
            };
        }
        quantizeWeightRow(
            row,
            weights.scale2,
            weights.packed_weights[n * weights.k / 2 ..][0 .. weights.k / 2],
            weights.scales[n * (weights.k / quant.nvfp4_block_size) ..][0..(weights.k / quant.nvfp4_block_size)],
        );
        for (row, 0..) |value, column| {
            weights.e4m3[n * weights.k + column] = e4m3Encode(value);
            weights.bf16[n * weights.k + column] = quant.f32_to_bf16(value);
        }
        if (sampled_index < weights.sampled.len and
            weights.sampled[sampled_index] == n)
        {
            @memcpy(
                weights.sampled_f32[sampled_index * weights.k ..][0..weights.k],
                row,
            );
            sampled_index += 1;
        }
    }
    assert(sampled_index == weights.sampled.len);

    pack_nvfp4.packWeights(
        weights.packed_weights,
        weights.scales,
        weights.n,
        weights.k,
        weights.fragment,
        weights.fragment_scales,
    );
}

/// Host fixtures for one `[M, K]` activation matrix, plus its FP4 scratch.
const Activations = struct {
    shape: gemm.Shape,
    bf16: []u16,
    sampled: []u32,
    sampled_f32: []f32,
    device: cuda_context.DeviceBuffer,
    device_fragment: cuda_context.DeviceBuffer,
    device_scales: cuda_context.DeviceBuffer,

    fn init(
        allocator: std.mem.Allocator,
        harness: *Harness,
        shape: gemm.Shape,
        model: ValueModel,
    ) !Activations {
        assert(shape.m > 0);
        assert(shape.k % gemm.nvfp4_k == 0);

        const rows: usize = @intCast(shape.paddedRows());
        const columns = try sampleRows(allocator, shape.m);
        errdefer allocator.free(columns);

        var state = fixture_seed ^ 0x9e37_79b9;
        const bf16 = try allocator.alloc(u16, rows * shape.k);
        for (0..@as(usize, shape.m)) |row| {
            const row_scale = 1.0 + 0.5 * uniformSigned(&state);
            const values = bf16[row * shape.k ..][0..shape.k];
            for (values) |*value| {
                const sample = switch (model) {
                    .uniform => uniformSigned(&state) * weight_bound,
                    .realistic => realisticActivation(&state, row_scale),
                };
                value.* = quant.f32_to_bf16(sample);
            }
        }
        // The rows past `M` are never read: the kernels zero-fill them.
        const sampled_f32 = try allocator.alloc(f32, columns.len * shape.k);
        for (columns, 0..) |row, slot| {
            for (0..shape.k) |column| {
                sampled_f32[slot * shape.k + column] =
                    quant.bf16_to_f32(bf16[@as(usize, row) * shape.k + column]);
            }
        }

        const fragment_bytes = pack_nvfp4.activationFragmentWords(
            shape.paddedRows(),
            shape.k,
        ) * 4;
        const scale_bytes = pack_nvfp4.activationScaleWords(
            shape.paddedRows(),
            shape.k,
        ) * 4;
        const zero_fragment = try allocator.alloc(u8, @intCast(fragment_bytes));
        defer allocator.free(zero_fragment);
        @memset(zero_fragment, 0);
        const zero_scales = try allocator.alloc(u8, @intCast(scale_bytes));
        defer allocator.free(zero_scales);
        @memset(zero_scales, 0);

        return .{
            .shape = shape,
            .bf16 = bf16,
            .sampled = columns,
            .sampled_f32 = sampled_f32,
            .device = try allocateAndUpload(&harness.stream, std.mem.sliceAsBytes(bf16)),
            .device_fragment = try allocateAndUpload(&harness.stream, zero_fragment),
            .device_scales = try allocateAndUpload(&harness.stream, zero_scales),
        };
    }

    fn deinit(activations: *Activations, allocator: std.mem.Allocator) void {
        assert(activations.sampled.len > 0);
        assert(activations.bf16.len > 0);

        activations.device_scales.free();
        activations.device_fragment.free();
        activations.device.free();
        allocator.free(activations.sampled_f32);
        allocator.free(activations.sampled);
        allocator.free(activations.bf16);
    }
};

/// The four kernels under test.
const KernelId = enum {
    bf16,
    fp8,
    nvfp4_dequant_bf16,
    nvfp4_mma,

    fn nameOf(id: KernelId) []const u8 {
        return switch (id) {
            .bf16 => "gemm_bf16",
            .fp8 => "gemm_fp8_e4m3",
            .nvfp4_dequant_bf16 => "gemm_nvfp4_bf16",
            .nvfp4_mma => "gemm_nvfp4_mma",
        };
    }

    fn toleranceOf(id: KernelId) f64 {
        return switch (id) {
            .bf16 => bf16_tolerance,
            .fp8 => fp8_tolerance,
            .nvfp4_dequant_bf16 => nvfp4_dequant_tolerance,
            .nvfp4_mma => kernel_machinery_tolerance,
        };
    }

    fn peakOf(id: KernelId, peaks: *const gemm_peak.Peaks) f64 {
        assert(peaks.nvfp4_mma > 0);

        return switch (id) {
            .bf16 => peaks.bf16,
            .fp8 => peaks.fp8,
            .nvfp4_dequant_bf16 => peaks.nvfp4_dequant_bf16,
            .nvfp4_mma => peaks.nvfp4_mma,
        };
    }
};

/// The e4m3 path is unscaled: the weights carry their own magnitude.
const fp8_unit_scale: f32 = 1.0;

/// Everything one case needs, alive for the length of the case.
const Case = struct {
    harness: *Harness,
    weights: *Weights,
    activations: *Activations,
    output: Staged,
    unit_scale: cuda_context.DeviceBuffer,

    fn init(
        allocator: std.mem.Allocator,
        harness: *Harness,
        weights: *Weights,
        activations: *Activations,
    ) !Case {
        assert(weights.n % gemm.tile_n == 0);
        assert(activations.shape.m > 0);

        const shape = activations.shape;
        const unit: [4]u8 = @bitCast(fp8_unit_scale);
        return .{
            .harness = harness,
            .weights = weights,
            .activations = activations,
            .output = try Staged.init(allocator, harness, @as(u64, shape.m) * shape.n * 4),
            .unit_scale = try allocateAndUpload(&harness.stream, unit[0..]),
        };
    }

    fn deinit(case: *Case, allocator: std.mem.Allocator) void {
        assert(case.weights.n > 0);
        assert(case.activations.shape.m > 0);

        case.unit_scale.free();
        case.output.deinit(allocator);
    }

    /// Launches one kernel once.
    fn launch(case: *Case, id: KernelId) !void {
        assert(case.activations.shape.k % gemm.nvfp4_k == 0);
        assert(case.output.device.pointer != 0);

        const kernels = &case.harness.kernels;
        const stream = &case.harness.stream;
        const shape = case.activations.shape;
        switch (id) {
            .bf16 => try gemm.launchBf16(
                kernels,
                stream,
                &case.activations.device,
                &case.weights.device_bf16,
                1.0,
                &case.output.device,
                shape,
            ),
            .fp8 => try gemm.launchFp8E4m3(
                kernels,
                stream,
                &case.activations.device,
                &case.weights.device_e4m3,
                &case.unit_scale,
                &case.output.device,
                shape,
            ),
            .nvfp4_dequant_bf16 => try gemm.launchNvfp4DequantBf16(
                kernels,
                stream,
                &case.activations.device,
                &case.weights.device_packed,
                &case.weights.device_scales,
                &case.weights.device_dequantised,
                case.weights.scale2,
                &case.output.device,
                shape,
            ),
            .nvfp4_mma => try gemm.launchNvfp4Mma(
                kernels,
                stream,
                &case.activations.device_fragment,
                &case.activations.device_scales,
                &case.weights.device_fragment,
                &case.weights.device_fragment_scales,
                case.weights.scale2,
                &case.output.device,
                shape,
            ),
        }
    }

    /// One warm-up, then the median of `timing_samples` timed launches.
    fn time(case: *Case, id: KernelId, flops: f64) !f64 {
        assert(flops > 0);
        assert(timing_samples >= 3);

        const stream = &case.harness.stream;
        try case.launch(id);
        try stream.synchronize();

        const start = try cuda_context.Event.create();
        defer start.destroy();
        const end = try cuda_context.Event.create();
        defer end.destroy();

        var samples: [timing_samples]u64 = undefined;
        for (&samples) |*sample| {
            try start.record(stream);
            try case.launch(id);
            try end.record(stream);
            try end.synchronize();
            const elapsed = try cuda_context.Event.elapsed_nanoseconds(&start, &end);
            if (elapsed == 0) {
                return error.ImpossibleTiming;
            } else {
                sample.* = elapsed;
            }
        }
        const nanoseconds = gemm_peak.median(samples[0..]);
        const seconds = @as(f64, @floatFromInt(nanoseconds)) / 1e9;
        const tflops = flops / seconds / 1e12;
        assert(tflops > 0);
        return tflops;
    }

    /// Downloads the whole output matrix into the host mirror.
    fn download(case: *Case) ![]const f32 {
        assert(case.output.words.len > 0);
        assert(case.output.device.bytes >= case.output.words.len * 4);

        try gemm.download(
            &case.harness.stream,
            std.mem.sliceAsBytes(case.output.words),
            &case.output.device,
        );
        return case.output.floats();
    }
};

/// One kernel/shape result.
const Result = struct {
    max_abs_err: f64,
    max_reference: f64,
    samples: u32,
    distinct: u32,
    tflops: f64,
    peak: f64,

    fn relative(result: *const Result) f64 {
        assert(result.samples > 0);

        if (result.max_reference > 0) {
            return result.max_abs_err / result.max_reference;
        } else {
            // A zero reference means the oracle produced nothing: never a pass.
            return std.math.inf(f64);
        }
    }
};

/// Widens either engine's sample to f64 without a same-type `@floatCast`.
fn widen(value: anytype) f64 {
    if (@TypeOf(value) == f64) {
        return value;
    } else {
        return @floatCast(value);
    }
}

/// Compares the sampled outputs against one oracle engine's values.
fn compare(
    case: *Case,
    output: []const f32,
    reference: anytype,
) !Result {
    assert(reference.len > 0);
    assert(output.len >= @as(usize, case.activations.shape.m) * case.activations.shape.n);

    const shape = case.activations.shape;
    const rows = case.activations.sampled;
    const columns = case.weights.sampled;
    assert(rows.len * columns.len == reference.len);

    var max_abs_err: f64 = 0;
    var max_reference: f64 = 0;
    for (rows, 0..) |row, row_slot| {
        for (columns, 0..) |column, column_slot| {
            const actual = output[@as(usize, row) * shape.n + column];
            const expected: f64 =
                widen(reference[row_slot * columns.len + column_slot]);
            max_abs_err = @max(max_abs_err, @abs(@as(f64, actual) - expected));
            max_reference = @max(max_reference, @abs(expected));
        }
    }

    // Non-vacuity: a kernel that wrote one tile would leave a constant field.
    var distinct: u32 = 0;
    var previous = output[0];
    var index: usize = 0;
    while (index < output.len) : (index += 997) {
        if (output[index] != previous) {
            distinct += 1;
            previous = output[index];
        }
    }
    if (distinct == 0) {
        return error.ConstantOutput;
    }
    return .{
        .max_abs_err = max_abs_err,
        .max_reference = max_reference,
        .samples = @intCast(rows.len * columns.len),
        .distinct = distinct,
        .tflops = 0,
        .peak = 0,
    };
}

/// Which operands the oracle multiplies.
///
/// `as_multiplied` is what the kernel actually multiplies: for the FP4 path
/// that is the quantised (and therefore dequantised) activation and weight, so
/// a mismatch there is a kernel or repack defect. `original` is the f32 matrix
/// before quantization, so a mismatch there is the W4A4 trade itself.
const Basis = enum { as_multiplied, original };

/// Fills `out` with the activation values `id` multiplies, in f32.
fn fillActivationRow(
    id: KernelId,
    basis: Basis,
    activations: *const Activations,
    slot: usize,
    out: []f32,
) void {
    assert(out.len == activations.shape.k);
    assert(slot < activations.sampled.len);

    const k = activations.shape.k;
    const row: usize = activations.sampled[slot];
    const source = activations.bf16[row * k ..][0..k];
    switch (id) {
        .bf16 => for (source, 0..) |value, index| {
            out[index] = quant.bf16_to_f32(value);
        },
        .fp8 => for (source, 0..) |value, index| {
            // The kernel converts the bf16 value to e4m3 in registers.
            const byte = e4m3Encode(quant.bf16_to_f32(value));
            out[index] = quant.f8_e4m3_to_f32(@enumFromInt(byte));
        },
        .nvfp4_dequant_bf16, .nvfp4_mma => @memcpy(
            out,
            activations.sampled_f32[slot * k ..][0..k],
        ),
    }
    if (id == .nvfp4_mma and basis == .as_multiplied) {
        // The fast path quantises the activations itself, per 16 values, with
        // no per-tensor scale; reproduce that grid exactly.
        var packed_weights: [activation_row_bytes_max]u8 = undefined;
        var scales: [activation_scale_bytes_max]u8 = undefined;
        quantizeActivationRow(
            out,
            packed_weights[0 .. out.len / 2],
            scales[0 .. out.len / quant.nvfp4_block_size],
        );
    }
}

/// Room for one activation row quantised at the largest k the harness runs.
const activation_row_bytes_max: u32 = 6144 / 2;
const activation_scale_bytes_max: u32 = 6144 / 16;

/// Quantises then dequantises an activation row in place, with the kernel's
/// per-16 `scale_vec::4X` recipe (`amax / 6` as ue4m3, no per-tensor scale).
fn quantizeActivationRow(
    row: []f32,
    packed_weights: []u8,
    scales: []u8,
) void {
    assert(row.len % quant.nvfp4_block_size == 0);
    assert(packed_weights.len == row.len / 2);
    assert(scales.len == row.len / quant.nvfp4_block_size);

    quantizeWeightRow(row, 1.0, packed_weights, scales);
    quant.dequant_nvfp4_row(
        packed_weights,
        @ptrCast(scales),
        1.0,
        row,
    );
}

/// Fills `out` with the weight values `id` multiplies, in f32.
fn fillWeightRow(
    id: KernelId,
    basis: Basis,
    weights: *const Weights,
    slot: usize,
    out: []f32,
) void {
    assert(out.len == weights.k);
    assert(slot < weights.sampled.len);

    const k = weights.k;
    const column: usize = weights.sampled[slot];
    switch (id) {
        .bf16 => for (weights.bf16[column * k ..][0..k], 0..) |value, index| {
            out[index] = quant.bf16_to_f32(value);
        },
        .fp8 => for (weights.e4m3[column * k ..][0..k], 0..) |byte, index| {
            out[index] = quant.f8_e4m3_to_f32(@enumFromInt(byte)) * fp8_unit_scale;
        },
        .nvfp4_dequant_bf16 => quant.dequant_nvfp4_row(
            weights.packed_weights[column * k / 2 ..][0 .. k / 2],
            @ptrCast(weights.scales[column * (k / quant.nvfp4_block_size) ..][0..(k / quant.nvfp4_block_size)]),
            weights.scale2,
            out,
        ),
        .nvfp4_mma => switch (basis) {
            // The weight the kernel holds: the dequantised FP4 matrix.
            .as_multiplied => quant.dequant_nvfp4_row(
                weights.packed_weights[column * k / 2 ..][0 .. k / 2],
                @ptrCast(weights.scales[column * (k / quant.nvfp4_block_size) ..][0..(k / quant.nvfp4_block_size)]),
                weights.scale2,
                out,
            ),
            // The checkpoint's f32 weights before quantization.
            .original => @memcpy(out, weights.sampled_f32[slot * k ..][0..k]),
        },
    }
}

/// The oracle's two CPU engines, evaluated on the same operands.
///
/// Both are CPU references; neither is a GPU implementation, which is the
/// property plan.md §8.2 requires. `cpu` is `ref/ops.zig`'s `dot` - the
/// sanctioned I-05 reference, f32 accumulated in order, which is the arithmetic
/// the PyTorch reference performs. `precise` accumulates in f64, so it is
/// sharper than *any* f32 summation order and can therefore judge the kernel's
/// own accumulation order; that is what the tightest tier needs. A case fails
/// if the two engines disagree, which is how a broken oracle shows up instead of
/// looking like a kernel defect.
const References = struct {
    precise: []f64,
    cpu: []f32,

    fn deinit(references: *const References, allocator: std.mem.Allocator) void {
        assert(references.precise.len == references.cpu.len);
        assert(references.precise.len > 0);

        allocator.free(references.cpu);
        allocator.free(references.precise);
    }
};

/// The largest disagreement the two CPU engines may have, relative to max|precise|.
/// It is the f32 reference's own accumulation noise, and it bounds how much a
/// comparison against `precise` can differ from a comparison against `cpu`.
const oracle_agreement_tolerance: f64 = 1e-4;

/// The f32 oracle values for every sampled (row, column) pair of one case.
fn referenceValues(
    allocator: std.mem.Allocator,
    id: KernelId,
    basis: Basis,
    case: *Case,
) !References {
    assert(case.activations.sampled.len > 0);
    assert(case.weights.sampled.len > 0);

    const rows = case.activations.sampled.len;
    const columns = case.weights.sampled.len;
    const k = case.activations.shape.k;
    const activation_row = try allocator.alloc(f32, k);
    defer allocator.free(activation_row);
    const weight_row = try allocator.alloc(f32, k);
    defer allocator.free(weight_row);
    const precise = try allocator.alloc(f64, rows * columns);
    errdefer allocator.free(precise);
    const cpu = try allocator.alloc(f32, rows * columns);
    errdefer allocator.free(cpu);

    for (0..rows) |row_slot| {
        fillActivationRow(id, basis, case.activations, row_slot, activation_row);
        for (0..columns) |column_slot| {
            fillWeightRow(id, basis, case.weights, column_slot, weight_row);
            var total: f64 = 0;
            for (activation_row, weight_row) |a, b| {
                total += @as(f64, a) * @as(f64, b);
            }
            precise[row_slot * columns + column_slot] = total;
            cpu[row_slot * columns + column_slot] =
                ref_ops.dot(activation_row, weight_row);
        }
    }
    assert(precise.len == rows * columns);
    return .{ .precise = precise, .cpu = cpu };
}

/// Requires the two CPU engines to agree, so a broken oracle fails loudly.
fn expectOracleAgreement(references: *const References) !void {
    assert(references.precise.len == references.cpu.len);
    assert(references.cpu.len > 0);

    var largest: f64 = 0;
    var disagreement: f64 = 0;
    for (references.precise, references.cpu) |precise, cpu| {
        largest = @max(largest, @abs(precise));
        disagreement = @max(disagreement, @abs(precise - @as(f64, cpu)));
    }
    if (largest <= 0) {
        // An all-zero oracle is a broken oracle, never a pass.
        return error.EmptyOracle;
    }
    if (disagreement / largest > oracle_agreement_tolerance) {
        std.debug.print(
            "  FAIL oracle engines disagree: {e:.3} > {e:.3} of max|ref|\n",
            .{ disagreement / largest, oracle_agreement_tolerance },
        );
        return error.OracleDisagreement;
    }
    assert(disagreement >= 0);
}

/// Runs one kernel on one shape: times it, checks it against the oracle, prints
/// one line and returns the result.
fn checkKernel(
    allocator: std.mem.Allocator,
    case: *Case,
    id: KernelId,
    peaks: *const gemm_peak.Peaks,
) !Result {
    assert(case.activations.shape.k % gemm.nvfp4_k == 0);
    assert(case.activations.sampled.len > 0);

    const shape = case.activations.shape;
    // One launch before the first read: the output buffer starts zeroed.
    try case.launch(id);
    try case.harness.stream.synchronize();
    const output = try case.download();

    const multiplied = try referenceValues(allocator, id, .as_multiplied, case);
    defer multiplied.deinit(allocator);
    try expectOracleAgreement(&multiplied);
    var result = try compare(case, output, multiplied.precise);
    // For every tier whose budget is above the f32 engine's own noise, the
    // sanctioned I-05 reference gates the result as well.
    var sanctioned = try compare(case, output, multiplied.cpu);
    sanctioned.tflops = 0;

    // Acceptance: the same input must produce bit-identical output. The copy
    // is taken before the timed launches, so this also proves the pipeline is
    // deterministic across repeated runs, not just across two.
    const first = try allocator.dupe(f32, output);
    defer allocator.free(first);
    result.tflops = try case.time(id, gemm_peak.flops(shape));
    sanctioned.tflops = result.tflops;
    sanctioned.peak = result.peak;
    for (first, try case.download()) |before, after| {
        if (@as(u32, @bitCast(before)) != @as(u32, @bitCast(after))) {
            std.debug.print(
                "  FAIL {s} at M={d} N={d} K={d}: output is not bit-identical " ++
                    "across launches ({d} vs {d})\n",
                .{ KernelId.nameOf(id), shape.m, shape.n, shape.k, before, after },
            );
            return error.NotRepeatable;
        }
    }
    result.peak = KernelId.peakOf(id, peaks);

    std.debug.print(
        "  M={d:<5} N={d:<6} K={d:<5} {s:<18} err/|ref|={e:.3} (f64) " ++
            "{e:.3} (ref/ops.zig) max_abs={e:.3} max|ref|={e:.3} ({d} refs, " ++
            "{d} distinct, bit-identical) {d:.2} TFLOPS = {d:.1}% of peak",
        .{
            shape.m,
            shape.n,
            shape.k,
            KernelId.nameOf(id),
            result.relative(),
            sanctioned.relative(),
            result.max_abs_err,
            result.max_reference,
            result.samples,
            result.distinct,
            result.tflops,
            if (result.peak > 0) result.tflops / result.peak * 100.0 else 0.0,
        },
    );
    if (id == .nvfp4_mma) {
        // The labelled W4A4 trade: the same output against the checkpoint's
        // f32 weights and f32 activations, i.e. before quantization.
        const original = try referenceValues(allocator, id, .original, case);
        defer original.deinit(allocator);
        try expectOracleAgreement(&original);
        const trade = try compare(case, output, original.precise);
        std.debug.print(
            " vs_original={e:.3} (f64) max_abs={e:.3} max|ref|={e:.3} " ++
                "(labelled W4A4 trade, not a gate)",
            .{ trade.relative(), trade.max_abs_err, trade.max_reference },
        );
    }
    std.debug.print("  C[0][0..{d}] =", .{report_components});
    for (output[0..report_components]) |value| {
        std.debug.print(" {d:.6}", .{value});
    }
    std.debug.print("\n", .{});

    // The f32 engine's noise is the only thing keeping it from gating the
    // tightest tier; everywhere else it must pass the same budget.
    const gauged = if (id.toleranceOf() >= oracle_agreement_tolerance)
        @max(result.relative(), sanctioned.relative())
    else
        result.relative();
    if (gauged > id.toleranceOf()) {
        std.debug.print(
            "  FAIL {s} at M={d} N={d} K={d}: {e:.3} > {e:.3}\n",
            .{
                KernelId.nameOf(id),
                shape.m,
                shape.n,
                shape.k,
                gauged,
                id.toleranceOf(),
            },
        );
        return error.ToleranceExceeded;
    }
    return result;
}

test "e4m3Encode rounds to nearest even and saturates" {
    try std.testing.expectEqual(@as(u8, 0x00), e4m3Encode(0.0));
    try std.testing.expectEqual(@as(u8, 0x38), e4m3Encode(1.0));
    try std.testing.expectEqual(@as(u8, 0xb8), e4m3Encode(-1.0));
    try std.testing.expectEqual(@as(u8, 0x7e), e4m3Encode(448.0));
    try std.testing.expectEqual(@as(u8, 0x7e), e4m3Encode(1000.0));
    try std.testing.expectEqual(@as(u8, 0xfe), e4m3Encode(-1000.0));
    // 1 + 1/16 is the tie between 1.0 and 1.125; even is 1.0.
    try std.testing.expectEqual(@as(u8, 0x38), e4m3Encode(1.0625));
    // 1 + 3/16 is the tie between 1.125 and 1.25; even is 1.25.
    try std.testing.expectEqual(@as(u8, 0x3a), e4m3Encode(1.1875));
    // The subnormal step is 2^-9.
    try std.testing.expectEqual(@as(u8, 0x01), e4m3Encode(0x1p-9));
    try std.testing.expectEqual(@as(u8, 0x02), e4m3Encode(0x1p-8));
}

test "encodeE2m1 uses the kernel's midpoints" {
    try std.testing.expectEqual(@as(u8, 0), encodeE2m1(0.0));
    try std.testing.expectEqual(@as(u8, 1), encodeE2m1(0.3));
    try std.testing.expectEqual(@as(u8, 2), encodeE2m1(0.9));
    try std.testing.expectEqual(@as(u8, 7), encodeE2m1(6.0));
    try std.testing.expectEqual(@as(u8, 0x8 | 7), encodeE2m1(-6.0));
}

test "quantizeWeightRow lands within one e2m1 step of the input" {
    const k: u32 = 32;
    var row: [k]f32 = undefined;
    for (&row, 0..) |*value, index| {
        value.* = @as(f32, @floatFromInt(index)) / 16.0 - 1.0;
    }
    var packed_weights: [k / 2]u8 = undefined;
    var scales: [k / quant.nvfp4_block_size]u8 = undefined;
    const scale2: f32 = weight_bound / (6.0 * quant.fp8_max_magnitude);
    quantizeWeightRow(row[0..], scale2, packed_weights[0..], scales[0..]);

    var out: [k]f32 = undefined;
    quant.dequant_nvfp4_row(packed_weights[0..], @ptrCast(scales[0..]), scale2, out[0..]);
    // Rounding to the e2m1 grid costs at most half a step, and a step is
    // amax/6 for the 16-value block the value belongs to.
    const block = quant.nvfp4_block_size;
    for (0..k / block) |block_index| {
        var largest: f32 = 0;
        for (row[block_index * block ..][0..block]) |value| {
            largest = @max(largest, @abs(value));
        }
        for (row[block_index * block ..][0..block], out[block_index * block ..][0..block]) |expected, actual| {
            // The e2m1 grid is 0, .5, 1, 1.5, 2, 3, 4, 6: near the top a step
            // is 2 units of the block scale, so half a step is amax/6.
            try std.testing.expect(@abs(expected - actual) <= largest / 6.0 + 1e-6);
        }
    }
}

test "sample plans cover every tile of a shape" {
    const allocator = std.testing.allocator;
    const rows = try sampleRows(allocator, 2048);
    defer allocator.free(rows);
    try std.testing.expectEqual(@as(usize, 33), rows.len);
    try std.testing.expectEqual(@as(u32, 2047), rows[rows.len - 1]);

    const dense = try sampleRows(allocator, 16);
    defer allocator.free(dense);
    try std.testing.expectEqual(@as(usize, 16), dense.len);

    const columns = try sampleColumns(allocator, 10240);
    defer allocator.free(columns);
    try std.testing.expectEqual(@as(usize, 320), columns.len);
}

test {
    // The repack is part of this contract: its tests run with the harness.
    _ = @import("../weights/pack_nvfp4.zig");
}

test "the GEMM peaks at 4096 are measured, not assumed" {
    var harness = try Harness.open();
    defer harness.close();

    const peaks = try gemm_peak.measure(
        std.testing.allocator,
        &harness.kernels,
        &harness.stream,
    );
    std.debug.print(
        "peaks at M=N=K={d}: bf16 {d:.2} TFLOPS, fp8 {d:.2}, nvfp4_mma {d:.2}, " ++
            "nvfp4_dequant_bf16 {d:.2}\n",
        .{ gemm_peak.side, peaks.bf16, peaks.fp8, peaks.nvfp4_mma, peaks.nvfp4_dequant_bf16 },
    );
    try std.testing.expect(peaks.bf16 > 0);
    try std.testing.expect(peaks.fp8 > 0);
    try std.testing.expect(peaks.nvfp4_mma > 0);
    try std.testing.expect(peaks.nvfp4_dequant_bf16 > 0);
    // The whole point of the issue: native FP4 must beat the bf16-dequant path.
    try std.testing.expect(peaks.nvfp4_mma > peaks.nvfp4_dequant_bf16);
}

test "every GEMM kernel matches the f32 oracle across the shape table" {
    const allocator = std.testing.allocator;
    var harness = try Harness.open();
    defer harness.close();

    const peaks = try gemm_peak.measure(
        allocator,
        &harness.kernels,
        &harness.stream,
    );
    std.debug.print(
        "peaks at M=N=K={d}: bf16 {d:.2} TFLOPS, fp8 {d:.2}, nvfp4_mma {d:.2}, " ++
            "nvfp4_dequant_bf16 {d:.2}\n",
        .{ gemm_peak.side, peaks.bf16, peaks.fp8, peaks.nvfp4_mma, peaks.nvfp4_dequant_bf16 },
    );

    var mma_total: f64 = 0;
    var dequant_total: f64 = 0;
    for (case_columns) |nk| {
        var weights = try Weights.init(allocator, &harness, nk.n, nk.k, .uniform);
        defer weights.deinit(allocator);
        std.debug.print(
            "-- N={d} K={d} (scale2={e:.4})\n",
            .{ nk.n, nk.k, weights.scale2 },
        );
        for (case_rows) |rows| {
            const shape = gemm.Shape{ .m = rows, .n = nk.n, .k = nk.k };
            try runShape(allocator, &harness, &weights, &peaks, shape);
        }
    }

    // The payoff of native FP4 MMA: the ratio of the two paths at the largest
    // shape, which is the input to the prefill ceiling in THEORY.md §3.
    {
        const shape = gemm.Shape{
            .m = case_rows[case_rows.len - 1],
            .n = case_columns[0].n,
            .k = case_columns[0].k,
        };
        var weights = try Weights.init(allocator, &harness, shape.n, shape.k, .uniform);
        defer weights.deinit(allocator);
        var activations = try Activations.init(allocator, &harness, shape, .uniform);
        defer activations.deinit(allocator);
        var case = try Case.init(allocator, &harness, &weights, &activations);
        defer case.deinit(allocator);
        try gemm.quantizeActivations(
            &harness.kernels,
            &harness.stream,
            &activations.device,
            &activations.device_fragment,
            &activations.device_scales,
            shape,
        );
        const flops = gemm_peak.flops(shape);
        mma_total = try case.time(.nvfp4_mma, flops);
        dequant_total = try case.time(.nvfp4_dequant_bf16, flops);
        std.debug.print(
            "payoff at M={d} N={d} K={d}: nvfp4_mma {d:.2} / nvfp4_dequant_bf16 " ++
                "{d:.2} TFLOPS = {d:.2}x\n",
            .{ shape.m, shape.n, shape.k, mma_total, dequant_total, mma_total / dequant_total },
        );
        try std.testing.expect(mma_total > dequant_total);
    }
}

/// Runs the four kernels on one shape and reports the floors.
fn runShape(
    allocator: std.mem.Allocator,
    harness: *Harness,
    weights: *Weights,
    peaks: *const gemm_peak.Peaks,
    shape: gemm.Shape,
) !void {
    assert(shape.n == weights.n);
    assert(shape.k == weights.k);

    var activations = try Activations.init(allocator, harness, shape, weights.model);
    defer activations.deinit(allocator);
    var case = try Case.init(allocator, harness, weights, &activations);
    defer case.deinit(allocator);

    // The FP4 fast path consumes the quantised activations, produced once here.
    try gemm.quantizeActivations(
        &harness.kernels,
        &harness.stream,
        &activations.device,
        &activations.device_fragment,
        &activations.device_scales,
        shape,
    );
    try harness.stream.synchronize();

    const ids = [_]KernelId{ .bf16, .fp8, .nvfp4_dequant_bf16, .nvfp4_mma };
    for (ids) |id| {
        _ = try checkKernel(allocator, &case, id, peaks);
    }
    assert(shape.m > 0);
}

test "the driver and weight layers size the FP4 buffers identically" {
    // `hw/gemm.zig` sizes buffers for the probe, which compiles `hw/` alone;
    // `weights/pack_nvfp4.zig` owns the layout and sizes the same buffers for
    // the repack. Both spellings must agree for every shape under test.
    for (case_rows) |rows| {
        for (case_columns) |nk| {
            const padded = gemm.Shape{ .m = rows, .n = nk.n, .k = nk.k };
            try std.testing.expectEqual(
                pack_nvfp4.activationFragmentWords(padded.paddedRows(), nk.k),
                gemm.activationFragmentWords(padded.paddedRows(), nk.k),
            );
            try std.testing.expectEqual(
                pack_nvfp4.activationScaleWords(padded.paddedRows(), nk.k),
                gemm.activationScaleWords(padded.paddedRows(), nk.k),
            );
            try std.testing.expectEqual(
                pack_nvfp4.weightFragmentWords(nk.n, nk.k),
                gemm.weightFragmentWords(nk.n, nk.k),
            );
            try std.testing.expectEqual(
                pack_nvfp4.weightScaleWords(nk.n, nk.k),
                gemm.weightScaleWords(nk.n, nk.k),
            );
        }
    }
}

/// The tiny checkpoint's own tensors, in every layout the four kernels take.
///
/// Real values matter here: the synthetic table uses a bounded uniform
/// distribution so its error budgets can be reasoned about, while this case runs
/// the committed golden weights, which have the magnitudes and the outliers of
/// an actual projection.
const Golden = struct {
    shape: gemm.Shape,
    a: cuda_context.DeviceBuffer,
    a_fragment: cuda_context.DeviceBuffer,
    a_scales: cuda_context.DeviceBuffer,
    weights_bf16: cuda_context.DeviceBuffer,
    weights_e4m3: cuda_context.DeviceBuffer,
    weights_packed: cuda_context.DeviceBuffer,
    weights_scales: cuda_context.DeviceBuffer,
    weights_fragment: cuda_context.DeviceBuffer,
    weights_fragment_scales: cuda_context.DeviceBuffer,
    weights_dequantised: cuda_context.DeviceBuffer,
    unit_scale: cuda_context.DeviceBuffer,
    output: Staged,
    /// Host mirrors of what each kernel multiplies, for `ref/ops.zig`. The
    /// activations appear twice because `gemm_fp8_e4m3` converts them to e4m3
    /// in registers, so its oracle must multiply the converted values.
    a_f32: []f32,
    a_e4m3_f32: []f32,
    weights_bf16_f32: []f32,
    weights_e4m3_f32: []f32,
    weights_dequantised_f32: []f32,
    scale2: f32,
};

/// Builds every layout of the golden case from the checkpoint's f32 tensors.
fn buildGolden(
    allocator: std.mem.Allocator,
    harness: *Harness,
    token_rows: []const f32,
    weight_rows: []const f32,
    shape: gemm.Shape,
) !Golden {
    assert(shape.m > 0 and shape.n > 0 and shape.k > 0);
    assert(token_rows.len >= shape.m * shape.k);
    assert(weight_rows.len == shape.n * shape.k);

    const k = shape.k;
    var largest: f32 = 0;
    for (weight_rows) |value| {
        largest = @max(largest, @abs(value));
    }
    try std.testing.expect(largest > 0);
    // ModelOpt's per-tensor scale for the weights' own maximum.
    const scale2 = largest / (6.0 * quant.fp8_max_magnitude);

    const a_f32 = try allocator.alloc(f32, shape.m * k);
    errdefer allocator.free(a_f32);
    const a_e4m3_f32 = try allocator.alloc(f32, shape.m * k);
    errdefer allocator.free(a_e4m3_f32);
    const weights_bf16_f32 = try allocator.alloc(f32, shape.n * k);
    errdefer allocator.free(weights_bf16_f32);
    const weights_e4m3_f32 = try allocator.alloc(f32, shape.n * k);
    errdefer allocator.free(weights_e4m3_f32);
    const weights_dequantised_f32 = try allocator.alloc(f32, shape.n * k);
    errdefer allocator.free(weights_dequantised_f32);

    const a_bf16 = try allocator.alloc(u16, shape.m * k);
    defer allocator.free(a_bf16);
    const weights_bf16 = try allocator.alloc(u16, shape.n * k);
    defer allocator.free(weights_bf16);
    const weights_e4m3 = try allocator.alloc(u8, shape.n * k);
    defer allocator.free(weights_e4m3);
    const weights_packed = try allocator.alloc(u8, shape.n * k / 2);
    defer allocator.free(weights_packed);
    const weights_scales = try allocator.alloc(u8, shape.n * k / quant.nvfp4_block_size);
    defer allocator.free(weights_scales);
    const weights_fragment = try allocator.alloc(
        u32,
        @intCast(pack_nvfp4.weightFragmentWords(shape.n, k)),
    );
    defer allocator.free(weights_fragment);
    const weights_fragment_scales = try allocator.alloc(
        u32,
        @intCast(pack_nvfp4.weightScaleWords(shape.n, k)),
    );
    defer allocator.free(weights_fragment_scales);
    const zero_fragment = try allocator.alloc(
        u8,
        @intCast(pack_nvfp4.activationFragmentWords(shape.paddedRows(), k) * 4),
    );
    defer allocator.free(zero_fragment);
    @memset(zero_fragment, 0);
    const zero_scales = try allocator.alloc(
        u8,
        @intCast(pack_nvfp4.activationScaleWords(shape.paddedRows(), k) * 4),
    );
    defer allocator.free(zero_scales);
    @memset(zero_scales, 0);

    // The activations are the checkpoint's token embeddings, rounded to bf16
    // because that is the type the kernels take.
    for (0..shape.m * k) |index| {
        const rounded = quant.f32_to_bf16(token_rows[index]);
        a_bf16[index] = rounded;
        a_f32[index] = quant.bf16_to_f32(rounded);
        // The e4m3 operand the fp8 kernel forms in registers.
        const byte = e4m3Encode(a_f32[index]);
        a_e4m3_f32[index] = quant.f8_e4m3_to_f32(@enumFromInt(byte));
    }
    for (0..shape.n * k) |index| {
        const rounded = quant.f32_to_bf16(weight_rows[index]);
        weights_bf16[index] = rounded;
        weights_bf16_f32[index] = quant.bf16_to_f32(rounded);
        weights_e4m3[index] = e4m3Encode(weight_rows[index]);
        weights_e4m3_f32[index] = quant.f8_e4m3_to_f32(@enumFromInt(weights_e4m3[index]));
    }
    for (0..shape.n) |row| {
        const block = k / quant.nvfp4_block_size;
        quantizeWeightRow(
            weight_rows[row * k ..][0..k],
            scale2,
            weights_packed[row * k / 2 ..][0 .. k / 2],
            weights_scales[row * block ..][0..block],
        );
        quant.dequant_nvfp4_row(
            weights_packed[row * k / 2 ..][0 .. k / 2],
            @ptrCast(weights_scales[row * block ..][0..block]),
            scale2,
            weights_dequantised_f32[row * k ..][0..k],
        );
    }
    pack_nvfp4.packWeights(
        weights_packed,
        weights_scales,
        shape.n,
        k,
        weights_fragment,
        weights_fragment_scales,
    );

    const unit: [4]u8 = @bitCast(@as(f32, 1.0));
    var golden: Golden = .{
        .shape = shape,
        .a = try allocateAndUpload(&harness.stream, std.mem.sliceAsBytes(a_bf16)),
        .a_fragment = try allocateAndUpload(&harness.stream, zero_fragment),
        .a_scales = try allocateAndUpload(&harness.stream, zero_scales),
        .weights_bf16 = try allocateAndUpload(&harness.stream, std.mem.sliceAsBytes(weights_bf16)),
        .weights_e4m3 = try allocateAndUpload(&harness.stream, weights_e4m3),
        .weights_packed = try allocateAndUpload(&harness.stream, weights_packed),
        .weights_scales = try allocateAndUpload(&harness.stream, weights_scales),
        .weights_fragment = try allocateAndUpload(&harness.stream, std.mem.sliceAsBytes(weights_fragment)),
        .weights_fragment_scales = try allocateAndUpload(&harness.stream, std.mem.sliceAsBytes(weights_fragment_scales)),
        .weights_dequantised = try allocateAndUpload(&harness.stream, std.mem.sliceAsBytes(weights_bf16)),
        .unit_scale = try allocateAndUpload(&harness.stream, unit[0..]),
        .output = try Staged.init(allocator, harness, @as(u64, shape.m) * shape.n * 4),
        .a_f32 = a_f32,
        .a_e4m3_f32 = a_e4m3_f32,
        .weights_bf16_f32 = weights_bf16_f32,
        .weights_e4m3_f32 = weights_e4m3_f32,
        .weights_dequantised_f32 = weights_dequantised_f32,
        .scale2 = scale2,
    };
    try gemm.quantizeActivations(
        &harness.kernels,
        &harness.stream,
        &golden.a,
        &golden.a_fragment,
        &golden.a_scales,
        shape,
    );
    try harness.stream.synchronize();
    assert(golden.shape.n == shape.n);
    return golden;
}

fn deinitGolden(golden: *Golden, allocator: std.mem.Allocator) void {
    assert(golden.shape.m > 0);
    assert(golden.a_f32.len == golden.shape.m * golden.shape.k);

    golden.output.deinit(allocator);
    golden.unit_scale.free();
    golden.weights_dequantised.free();
    golden.weights_fragment_scales.free();
    golden.weights_fragment.free();
    golden.weights_scales.free();
    golden.weights_packed.free();
    golden.weights_e4m3.free();
    golden.weights_bf16.free();
    golden.a_scales.free();
    golden.a_fragment.free();
    golden.a.free();
    allocator.free(golden.a_e4m3_f32);
    allocator.free(golden.weights_dequantised_f32);
    allocator.free(golden.weights_e4m3_f32);
    allocator.free(golden.weights_bf16_f32);
    allocator.free(golden.a_f32);
}

/// How far an output may sit from the sum of its products' magnitudes, i.e.
/// from the size of the numbers the accumulator actually held. This is the
/// scale an MMA's internal accumulator is judged against: rounding inside the
/// instruction is relative to the partial sums, not to the result, and a real
/// weight matrix makes the partial sums much larger than the result.
const accumulator_tolerance: f64 = 2e-3;

/// Compares the whole output matrix against `ref/ops.zig`'s matmul, on both the
/// result scale and the accumulator scale.
fn expectGoldenMatch(
    allocator: std.mem.Allocator,
    harness: *Harness,
    golden: *Golden,
    activations: []const f32,
    weights: []const f32,
    label: []const u8,
    tolerance: f64,
) !void {
    assert(activations.len == golden.shape.m * golden.shape.k);
    assert(weights.len == golden.shape.n * golden.shape.k);

    const expected = try allocator.alloc(f32, golden.shape.m * golden.shape.n);
    defer allocator.free(expected);
    ref_ops.matmul(activations, weights, expected, .{
        .rows = golden.shape.m,
        .in_features = golden.shape.k,
        .out_features = golden.shape.n,
    });

    const output = try gemm.download(
        &harness.stream,
        std.mem.sliceAsBytes(golden.output.words),
        &golden.output.device,
    );
    const actual = golden.output.floats();
    _ = output;
    var largest: f64 = 0;
    var worst: f64 = 0;
    for (expected, actual) |reference, value| {
        largest = @max(largest, @abs(@as(f64, reference)));
        worst = @max(worst, @abs(@as(f64, reference) - @as(f64, value)));
    }
    try std.testing.expect(largest > 0);
    const relative = worst / largest;
    const held = try expectAccumulatorScale(golden, activations, weights, worst);
    std.debug.print(
        "  golden {s:<18} err/|ref|={e:.3} err/|sum||a*w|={e:.3} " ++
            "(max_abs={e:.3} max|ref|={e:.3}) against ref/ops.zig matmul " ++
            "({d}x{d}x{d}, full tensor)\n",
        .{
            label,
            relative,
            held,
            worst,
            largest,
            golden.shape.m,
            golden.shape.n,
            golden.shape.k,
        },
    );
    if (relative > tolerance) {
        std.debug.print(
            "  FAIL golden {s}: err/|ref| {e:.3} > {e:.3}\n",
            .{ label, relative, tolerance },
        );
        return error.GoldenToleranceExceeded;
    }
    if (held > accumulator_tolerance) {
        std.debug.print(
            "  FAIL golden {s}: err/|sum||a*w| {e:.3} > {e:.3}\n",
            .{ label, held, accumulator_tolerance },
        );
        return error.GoldenAccumulatorExceeded;
    }
    assert(relative >= 0);
}

/// The error relative to the largest sum of product magnitudes in the matrix.
fn expectAccumulatorScale(
    golden: *const Golden,
    activations: []const f32,
    weights: []const f32,
    worst: f64,
) !f64 {
    assert(activations.len == golden.shape.m * golden.shape.k);
    assert(weights.len == golden.shape.n * golden.shape.k);
    assert(worst >= 0);

    var largest_sum: f64 = 0;
    for (0..golden.shape.m) |row| {
        const a_row = activations[row * golden.shape.k ..][0..golden.shape.k];
        for (0..golden.shape.n) |column| {
            const w_row = weights[column * golden.shape.k ..][0..golden.shape.k];
            var sum: f64 = 0;
            for (a_row, w_row) |a, w| {
                sum += @abs(@as(f64, a) * @as(f64, w));
            }
            largest_sum = @max(largest_sum, sum);
        }
    }
    try std.testing.expect(largest_sum > 0);
    assert(largest_sum > 0);
    return worst / largest_sum;
}

test "the GEMM family matches ref/ops.zig on the tiny checkpoint's own weights" {
    const allocator = std.testing.allocator;
    var harness = try Harness.open();
    defer harness.close();

    // Real committed checkpoint data, reached through the absolute fixture path
    // the build passes in, so no test depends on the working directory.
    var tensors = try ref_fixtures.open_checkpoint(allocator);
    defer tensors.close(allocator);
    const tokens = try tensors.tensor("model.language_model.embed_tokens.weight");
    const weights = try tensors.tensor("lm_head.weight");
    try std.testing.expectEqual(@as(u32, 2), tokens.rank);
    try std.testing.expectEqual(@as(u32, 2), weights.rank);

    // `lm_head.weight` is [N, K]; the first M embedding rows are the activations.
    const shape = gemm.Shape{
        .m = tokens.shape[0] / 2,
        .n = weights.shape[0],
        .k = weights.shape[1],
    };
    try shape.validate();
    var golden = try buildGolden(allocator, &harness, tokens.values, weights.values, shape);
    defer deinitGolden(&golden, allocator);

    const activations = golden.a_f32;
    try gemm.launchBf16(
        &harness.kernels,
        &harness.stream,
        &golden.a,
        &golden.weights_bf16,
        1.0,
        &golden.output.device,
        shape,
    );
    try harness.stream.synchronize();
    try expectGoldenMatch(
        allocator,
        &harness,
        &golden,
        activations,
        golden.weights_bf16_f32,
        "gemm_bf16",
        bf16_tolerance,
    );

    try gemm.launchFp8E4m3(
        &harness.kernels,
        &harness.stream,
        &golden.a,
        &golden.weights_e4m3,
        &golden.unit_scale,
        &golden.output.device,
        shape,
    );
    try harness.stream.synchronize();
    try expectGoldenMatch(
        allocator,
        &harness,
        &golden,
        golden.a_e4m3_f32,
        golden.weights_e4m3_f32,
        "gemm_fp8_e4m3",
        fp8_tolerance,
    );

    try gemm.launchNvfp4DequantBf16(
        &harness.kernels,
        &harness.stream,
        &golden.a,
        &golden.weights_packed,
        &golden.weights_scales,
        &golden.weights_dequantised,
        golden.scale2,
        &golden.output.device,
        shape,
    );
    try harness.stream.synchronize();
    try expectGoldenMatch(
        allocator,
        &harness,
        &golden,
        activations,
        golden.weights_dequantised_f32,
        "gemm_nvfp4_bf16",
        nvfp4_dequant_tolerance,
    );

    // The fast path multiplies the quantised activation, so the oracle has to
    // see that operand: this is the tier-1 comparison, not the W4A4 trade.
    const quantised_a = try allocator.dupe(f32, activations);
    defer allocator.free(quantised_a);
    const scratch_packed = try allocator.alloc(u8, shape.k / 2);
    defer allocator.free(scratch_packed);
    const scratch_scales = try allocator.alloc(u8, shape.k / quant.nvfp4_block_size);
    defer allocator.free(scratch_scales);
    for (0..shape.m) |row| {
        quantizeActivationRow(
            quantised_a[row * shape.k ..][0..shape.k],
            scratch_packed,
            scratch_scales,
        );
    }
    try gemm.launchNvfp4Mma(
        &harness.kernels,
        &harness.stream,
        &golden.a_fragment,
        &golden.a_scales,
        &golden.weights_fragment,
        &golden.weights_fragment_scales,
        golden.scale2,
        &golden.output.device,
        shape,
    );
    try harness.stream.synchronize();
    try expectGoldenMatch(
        allocator,
        &harness,
        &golden,
        quantised_a,
        golden.weights_dequantised_f32,
        "gemm_nvfp4_mma",
        kernel_machinery_tolerance,
    );
}

test "the GEMM family holds at production magnitude with realistic values" {
    const allocator = std.testing.allocator;
    var harness = try Harness.open();
    defer harness.close();
    const peaks = try gemm_peak.measure(
        allocator,
        &harness.kernels,
        &harness.stream,
    );

    // An expert gate/up projection of the checkpoint - 10240 outputs over 2560
    // inputs - with a full prefill batch of 2048 rows, and values drawn the way
    // a trained tensor is (Gaussian, per-row magnitude, a heavy tail) rather
    // than from the bounded uniform fixture. A shape this size with values that
    // never stress the dynamic range would be as weak a detector of an indexing
    // bug as a tiny fixture is.
    const shape = gemm.Shape{ .m = 2048, .n = 10240, .k = 2560 };
    std.debug.print(
        "-- production magnitude, realistic values: M={d} N={d} K={d}\n",
        .{ shape.m, shape.n, shape.k },
    );
    var weights = try Weights.init(allocator, &harness, shape.n, shape.k, .realistic);
    defer weights.deinit(allocator);
    try runShape(allocator, &harness, &weights, &peaks, shape);
}

// ---------------------------------------------------------------------------
// I-073 stage A: one routed expert's slab on the tensor cores.
//
// The loaded forward multiplies every routed expert with
// `gemv_nvfp4_f32_split_rows` - dequantise the FP4 weights to f32, then FFMA -
// at every row count, prefill included. `gemm_nvfp4_mma` is the native
// block-scaled path and it reads *fragment order*, so a slab has to be
// repacked before it can reach the tensor cores. The two tests below are the
// stage-A proof in the order the acceptance asks for it: the repack's size and
// its cost, then one expert at a prefill chunk's row count through both paths.
//
// What is a gate here, and what is not. `checkKernel` above already validates
// this kernel against `ref/ops.zig` on NVFP4-rounded operands (tier 1, 1e-6,
// measured 5e-8). The comparison below is the **repack round trip**: the
// repacked fragment must reproduce, on the same slab with the same operands,
// the path the engine runs today. That is a permutation claim about a layout,
// which is why the CPU reference - not a second GPU path - remains the
// accuracy gate (plan.md §8.2).
// ---------------------------------------------------------------------------

/// Intermediate width of one routed expert of the checkpoint (`kernels/moe.zig`).
const expert_intermediate: u32 = 640;

/// Hidden width, i.e. what gate and up contract.
const expert_hidden: u32 = 2560;

/// The prefill chunk of I-073: 448 tokens, every one of which may route to one
/// expert, so this is the `M` one expert's launch sees in the demo shape.
const expert_rows: u32 = 448;

/// Bytes one routed expert's slab occupies: three weight matrices, three
/// per-16 scale planes. Identical in the checkpoint's layout and in fragments.
const expert_slab_bytes: u64 = 2_764_800;

/// The tier's slab stride (`model/loaded.zig`): the slab plus one page of
/// per-tensor scales and the driver's allocation granularity.
const expert_slab_stride_bytes: u64 = 2_768_896;

/// Times the host repack is timed, and reported as a median.
const repack_samples: u32 = 5;

/// The repack round trip. Both sides multiply **the same operands** - one
/// quantised activation, handed to each path - so the only residual is the two
/// engines' f32 accumulation order. A random walk over K contraction steps of
/// f32 rounding costs `sqrt(K) * 2^-24`, i.e. 3.0e-6 at K = 2560; the MMA's own
/// tier-1 comparison against an f64 oracle measured 5e-8, so this is a bound
/// derived from the dtype with two decades of headroom rather than a fitted
/// number. It must not be confused with the W4A4 trade below, which is 1e-1.
const repack_round_trip_tolerance: f64 = 3.0e-6;

/// Deterministic bytes, so a failing repack reproduces exactly.
fn fillBytes(bytes: []u8, seed: u32) void {
    assert(bytes.len > 0);
    assert(seed != 0);

    var state = seed;
    for (bytes) |*byte| {
        state = state *% 1_664_525 +% 1_013_904_223;
        byte.* = @truncate(state >> 16);
    }
}

/// One `[N, K]` weight matrix in the checkpoint's layout and in fragments, with
/// the buffers `packWeights` writes.
const RepackFixture = struct {
    n: u32,
    k: u32,
    packed_weights: []u8,
    scales: []u8,
    fragment: []u32,
    fragment_scales: []u32,

    fn init(
        allocator: std.mem.Allocator,
        n: u32,
        k: u32,
        seed: u32,
    ) !RepackFixture {
        assert(n > 0 and k > 0);
        assert(seed != 0);

        const buffers = pack_nvfp4.weightBuffers(n, k);
        const fixture: RepackFixture = .{
            .n = n,
            .k = k,
            .packed_weights = try allocator.alloc(u8, @intCast(buffers.packed_bytes)),
            .scales = try allocator.alloc(u8, @intCast(buffers.scale_bytes)),
            .fragment = try allocator.alloc(
                u32,
                @intCast(buffers.fragment_bytes / 4),
            ),
            .fragment_scales = try allocator.alloc(
                u32,
                @intCast(buffers.fragment_scale_bytes / 4),
            ),
        };
        fillBytes(fixture.packed_weights, seed);
        fillBytes(fixture.scales, seed ^ 0x0001_dea1);
        assert(fixture.packed_weights.len == @as(usize, n) * k / 2);
        return fixture;
    }

    fn deinit(fixture: *RepackFixture, allocator: std.mem.Allocator) void {
        assert(fixture.fragment.len > 0);
        assert(fixture.packed_weights.len > 0);

        allocator.free(fixture.fragment_scales);
        allocator.free(fixture.fragment);
        allocator.free(fixture.scales);
        allocator.free(fixture.packed_weights);
    }

    /// Bytes the slab holds once, and that the repack therefore reads and
    /// writes without growing: the fragment and scale planes are the slab's own
    /// bytes in another order.
    fn slabBytes(fixture: *const RepackFixture) u64 {
        assert(fixture.fragment.len > 0);
        assert(fixture.packed_weights.len == @as(usize, fixture.n) * fixture.k / 2);

        const packed_weights: u64 = @intCast(fixture.packed_weights.len);
        const scales: u64 = @intCast(fixture.scales.len);
        assert(fixture.fragment.len * 4 == packed_weights);
        assert(fixture.fragment_scales.len * 4 == scales);
        return packed_weights + scales;
    }

    fn repack(fixture: *RepackFixture) void {
        assert(fixture.fragment.len ==
            pack_nvfp4.weightFragmentWords(fixture.n, fixture.k));
        assert(fixture.fragment_scales.len ==
            pack_nvfp4.weightScaleWords(fixture.n, fixture.k));

        pack_nvfp4.packWeights(
            fixture.packed_weights,
            fixture.scales,
            fixture.n,
            fixture.k,
            fixture.fragment,
            fixture.fragment_scales,
        );
    }

    /// Proves the repack is a permutation of the slab's own bytes at the
    /// production expert shapes, not only at the layout test's small ones.
    fn expectRoundTrip(
        fixture: *const RepackFixture,
        allocator: std.mem.Allocator,
    ) !void {
        assert(fixture.packed_weights.len > 0);
        assert(fixture.scales.len > 0);

        const rebuilt = try allocator.alloc(u8, fixture.packed_weights.len);
        defer allocator.free(rebuilt);
        const rebuilt_scales = try allocator.alloc(u8, fixture.scales.len);
        defer allocator.free(rebuilt_scales);
        pack_nvfp4.unpackWeights(
            fixture.fragment,
            fixture.fragment_scales,
            fixture.n,
            fixture.k,
            rebuilt,
            rebuilt_scales,
        );
        try std.testing.expectEqualSlices(u8, fixture.packed_weights, rebuilt);
        try std.testing.expectEqualSlices(u8, fixture.scales, rebuilt_scales);
    }
};

/// Median of `repack_samples` host repacks of one matrix.
fn timeRepack(fixture: *RepackFixture) !u64 {
    assert(repack_samples >= 3);
    assert(fixture.n > 0);

    var timer = std.time.Timer.start() catch return error.NoTimer;
    var samples: [repack_samples]u64 = undefined;
    for (&samples) |*sample| {
        timer.reset();
        fixture.repack();
        sample.* = timer.read();
    }
    return gemm_peak.median(samples[0..]);
}

test "an expert's slab repacks into fragment order at its own size" {
    const allocator = std.testing.allocator;
    // gate, up then down, with the checkpoint's own shapes: 640x2560 twice and
    // 2560x640 once.
    const shapes = [_]struct { n: u32, k: u32, name: []const u8 }{
        .{ .n = expert_intermediate, .k = expert_hidden, .name = "gate" },
        .{ .n = expert_intermediate, .k = expert_hidden, .name = "up" },
        .{ .n = expert_hidden, .k = expert_intermediate, .name = "down" },
    };
    var slab_bytes: u64 = 0;
    var touched_bytes: u64 = 0;
    var total_ns: u64 = 0;
    for (shapes, 0..) |shape, index| {
        const seed = 0x5eed_0001 + @as(u32, @intCast(index));
        var fixture = try RepackFixture.init(allocator, shape.n, shape.k, seed);
        defer fixture.deinit(allocator);
        // The permutation first, so the cost below is measured on a proven repack.
        fixture.repack();
        try fixture.expectRoundTrip(allocator);
        const nanoseconds = try timeRepack(&fixture);
        const bytes = fixture.slabBytes();
        slab_bytes += bytes;
        touched_bytes += 2 * bytes;
        total_ns += nanoseconds;
        std.debug.print(
            "-- I-073 repack {s:<5} [{d},{d}] {d} B -> {d} B in fragments " ++
                "(+{d} B scales) {d} us = {d:.2} GB/s\n",
            .{
                shape.name,
                shape.n,
                shape.k,
                fixture.packed_weights.len,
                fixture.fragment.len * 4,
                fixture.fragment_scales.len * 4,
                nanoseconds / std.time.ns_per_us,
                bytesPerSecond(2 * bytes, nanoseconds) / 1e9,
            },
        );
        assert(bytes > 0);
    }
    // No growth: one expert's slab is the same bytes in either layout, and it is
    // the stride the tier already reserves for it.
    try std.testing.expectEqual(expert_slab_bytes, slab_bytes);
    try std.testing.expect(slab_bytes <= expert_slab_stride_bytes);
    std.debug.print(
        "-- I-073 repack total: one expert slab = {d} B in {d} us " ++
            "({d:.2} GB/s over {d} B touched); a 448-token chunk's 4,480 " ++
            "pairs touch ~511 of a layer's 512 experts, so {d:.1} GB per " ++
            "layer if a repack is not cached\n",
        .{
            slab_bytes,
            total_ns / std.time.ns_per_us,
            bytesPerSecond(touched_bytes, total_ns) / 1e9,
            touched_bytes,
            @as(f64, @floatFromInt(slab_bytes)) * 511.0 / 1e9,
        },
    );
}

/// Bytes per second of one timed pass.
fn bytesPerSecond(bytes: u64, nanoseconds: u64) f64 {
    assert(bytes > 0);
    assert(nanoseconds > 0);

    const seconds = @as(f64, @floatFromInt(nanoseconds)) / 1e9;
    assert(seconds > 0);
    return @as(f64, @floatFromInt(bytes)) / seconds;
}

/// Which arithmetic one expert's projections run: the engine's current
/// row-batched GEMV, or the native block-scaled MMA.
const ExpertPath = enum { gemv, mma };

/// One routed expert: three weight matrices in both layouts, the two activation
/// matrices its projections contract, and one output per path per projection.
///
/// The down projection's activation is a fresh matrix rather than the silu-mul
/// of the gate pair: this compares two arithmetics on identical operands, and a
/// random matrix is the stronger detector of a layout fault than a real
/// intermediate is.
const ExpertSlab = struct {
    weights: [3]Weights,
    activations: [2]Activations,
    /// The MMA's operand as f32: every activation row NVFP4-quantised and
    /// dequantised with the kernel's own per-16 recipe, which is what the
    /// device quantiser writes into the fragment buffers.
    x_quantised: [2]cuda_context.DeviceBuffer,
    /// The same rows unquantised: the W4A16 operand the engine runs today, and
    /// therefore the control for the W4A4 trade.
    x_original: [2]cuda_context.DeviceBuffer,
    y_gemv: [3]cuda_context.DeviceBuffer,
    y_mma: [3]cuda_context.DeviceBuffer,
    /// The control's own output: the GEMV on the unquantised activation must
    /// not overwrite the quantised one it is compared against.
    y_w4a16: [3]cuda_context.DeviceBuffer,

    /// Output columns of gate, up and down.
    const columns = [_]u32{ expert_intermediate, expert_intermediate, expert_hidden };
    /// Contracted depth of gate, up and down.
    const contraction = [_]u32{ expert_hidden, expert_hidden, expert_intermediate };
    /// Which activation matrix gate, up and down contract.
    const activation_of = [_]usize{ 0, 0, 1 };
    /// The GEMM shape of one projection over the whole chunk.
    const names = [_][]const u8{ "gate", "up", "down" };

    fn init(allocator: std.mem.Allocator, harness: *Harness) !ExpertSlab {
        assert(expert_rows > 0);
        assert(expert_rows * expert_hidden > 0);

        var slab: ExpertSlab = .{
            .weights = .{
                try Weights.init(allocator, harness, expert_intermediate, expert_hidden, .realistic),
                try Weights.init(allocator, harness, expert_intermediate, expert_hidden, .realistic),
                try Weights.init(allocator, harness, expert_hidden, expert_intermediate, .realistic),
            },
            .activations = .{
                try Activations.init(
                    allocator,
                    harness,
                    .{ .m = expert_rows, .n = expert_intermediate, .k = expert_hidden },
                    .realistic,
                ),
                try Activations.init(
                    allocator,
                    harness,
                    .{ .m = expert_rows, .n = expert_hidden, .k = expert_intermediate },
                    .realistic,
                ),
            },
            .x_quantised = undefined,
            .x_original = undefined,
            .y_gemv = undefined,
            .y_mma = undefined,
            .y_w4a16 = undefined,
        };
        for (&slab.activations, 0..) |*activations, index| {
            const quantised = try quantisedActivations(allocator, activations);
            defer allocator.free(quantised);
            const original = try widenedActivations(allocator, activations);
            defer allocator.free(original);
            slab.x_quantised[index] = try allocateAndUpload(
                &harness.stream,
                std.mem.sliceAsBytes(quantised),
            );
            slab.x_original[index] = try allocateAndUpload(
                &harness.stream,
                std.mem.sliceAsBytes(original),
            );
            // The MMA reads its activation operand in fragment order.
            try gemm.quantizeActivations(
                &harness.kernels,
                &harness.stream,
                &activations.device,
                &activations.device_fragment,
                &activations.device_scales,
                .{
                    .m = expert_rows,
                    .n = if (index == 0) expert_intermediate else expert_hidden,
                    .k = activations.shape.k,
                },
            );
        }
        for (&slab.y_gemv, &slab.y_mma, 0..) |*gemv_output, *mma_output, projection| {
            const bytes = @as(u64, expert_rows) * columns[projection] * 4;
            gemv_output.* = try cuda_context.DeviceBuffer.allocate(bytes);
            mma_output.* = try cuda_context.DeviceBuffer.allocate(bytes);
            slab.y_w4a16[projection] = try cuda_context.DeviceBuffer.allocate(bytes);
        }
        assert(slab.x_quantised[0].bytes >= @as(u64, expert_rows) * expert_hidden * 4);
        return slab;
    }

    fn deinit(slab: *ExpertSlab, allocator: std.mem.Allocator) void {
        assert(slab.weights.len == 3);
        assert(slab.activations.len == 2);

        for (&slab.y_w4a16) |*output| output.free();
        for (&slab.y_mma) |*output| output.free();
        for (&slab.y_gemv) |*output| output.free();
        for (&slab.x_original) |*buffer| buffer.free();
        for (&slab.x_quantised) |*buffer| buffer.free();
        for (&slab.activations) |*activations| activations.deinit(allocator);
        for (&slab.weights) |*weights| weights.deinit(allocator);
    }

    /// The shape one projection's GEMM covers at the chunk's row count.
    fn shapeOf(projection: usize) gemm.Shape {
        assert(projection < 3);
        assert(contraction[projection] % gemm.nvfp4_k == 0);

        return .{
            .m = expert_rows,
            .n = columns[projection],
            .k = contraction[projection],
        };
    }

    /// Runs one projection through one path, on the operands both paths share.
    fn launch(
        slab: *ExpertSlab,
        harness: *Harness,
        gemv_kernels: *const gemv.Kernels,
        path: ExpertPath,
        projection: usize,
    ) !void {
        assert(projection < 3);
        assert(path == .gemv or path == .mma);

        const index = activation_of[projection];
        assert(index < slab.activations.len);
        const shape = shapeOf(projection);
        const weights = &slab.weights[projection];
        switch (path) {
            .gemv => try slab.gemvLaunch(
                harness,
                gemv_kernels,
                projection,
                &slab.x_quantised[index],
                &slab.y_gemv[projection],
            ),
            .mma => try gemm.launchNvfp4Mma(
                &harness.kernels,
                &harness.stream,
                &slab.activations[index].device_fragment,
                &slab.activations[index].device_scales,
                &weights.device_fragment,
                &weights.device_fragment_scales,
                weights.scale2,
                &slab.y_mma[projection],
                shape,
            ),
        }
    }

    /// The engine's current path, `gemv_nvfp4_f32_split_rows`, on one
    /// projection - the same launch `exec.slabGemvRows` issues per expert.
    fn gemvLaunch(
        slab: *ExpertSlab,
        harness: *Harness,
        gemv_kernels: *const gemv.Kernels,
        projection: usize,
        x: *const cuda_context.DeviceBuffer,
        y: *const cuda_context.DeviceBuffer,
    ) !void {
        assert(projection < 3);
        assert(x.bytes > 0);

        const shape = shapeOf(projection);
        const weights = &slab.weights[projection];
        try gemv.launchGemvNvfp4F32SplitRows(
            gemv_kernels,
            &harness.stream,
            &weights.device_packed,
            &weights.device_scales,
            weights.scale2,
            x,
            null,
            y,
            null,
            1,
            shape.n,
            shape.k,
            expert_rows,
        );
    }

    /// The control: the GEMV on the **unquantised** activation, which is the
    /// W4A16 arithmetic the engine ships. The difference between this and
    /// `launch(.gemv, ...)` is the W4A4 trade and nothing else.
    fn launchW4a16(
        slab: *ExpertSlab,
        harness: *Harness,
        gemv_kernels: *const gemv.Kernels,
        projection: usize,
    ) !void {
        assert(projection < 3);
        assert(activation_of[projection] < slab.x_original.len);

        try slab.gemvLaunch(
            harness,
            gemv_kernels,
            projection,
            &slab.x_original[activation_of[projection]],
            &slab.y_w4a16[projection],
        );
    }
};

/// Widens every row of an activation matrix to f32 without quantising it.
fn widenedActivations(
    allocator: std.mem.Allocator,
    activations: *const Activations,
) ![]f32 {
    assert(activations.shape.k > 0);
    assert(activations.bf16.len >= @as(usize, activations.shape.m) * activations.shape.k);

    const k = activations.shape.k;
    const rows: usize = activations.shape.m;
    const values = try allocator.alloc(f32, rows * k);
    for (0..rows) |row| {
        for (values[row * k ..][0..k], 0..) |*value, column| {
            value.* = quant.bf16_to_f32(activations.bf16[row * k + column]);
        }
    }
    assert(values.len == rows * k);
    return values;
}

/// Every row of an activation matrix NVFP4-quantised and dequantised, so an
/// f32 consumer multiplies exactly what the MMA multiplies.
fn quantisedActivations(
    allocator: std.mem.Allocator,
    activations: *const Activations,
) ![]f32 {
    assert(activations.shape.k > 0);
    assert(activations.shape.k % quant.nvfp4_block_size == 0);

    const k = activations.shape.k;
    const values = try widenedActivations(allocator, activations);
    errdefer allocator.free(values);
    const packed_weights = try allocator.alloc(u8, k / 2);
    defer allocator.free(packed_weights);
    const scales = try allocator.alloc(u8, k / quant.nvfp4_block_size);
    defer allocator.free(scales);
    for (0..@as(usize, activations.shape.m)) |row| {
        quantizeActivationRow(values[row * k ..][0..k], packed_weights, scales);
    }
    assert(values.len >= k);
    return values;
}

/// Largest disagreement between two matrices, relative to max|expected|.
fn relativeDisagreement(actual: []const f32, expected: []const f32) f64 {
    assert(actual.len == expected.len);
    assert(actual.len > 0);

    var largest: f64 = 0;
    var error_max: f64 = 0;
    for (actual, expected) |value, reference| {
        largest = @max(largest, @abs(@as(f64, reference)));
        error_max = @max(error_max, @abs(@as(f64, value) - @as(f64, reference)));
    }
    if (largest <= 0) {
        // An all-zero reference is a broken comparison, never a pass.
        return std.math.inf(f64);
    }
    assert(error_max >= 0);
    return error_max / largest;
}

/// Downloads one output matrix into host f32.
fn readOutput(
    allocator: std.mem.Allocator,
    harness: *Harness,
    output: *const cuda_context.DeviceBuffer,
    values: usize,
) ![]f32 {
    assert(output.bytes >= @as(u64, values) * 4);
    assert(values > 0);

    const host = try allocator.alloc(f32, values);
    errdefer allocator.free(host);
    try gemm.download(&harness.stream, std.mem.sliceAsBytes(host), output);
    assert(host.len == values);
    return host;
}

/// Median of `timing_samples` timed launches of one projection.
fn timeProjection(
    slab: *ExpertSlab,
    harness: *Harness,
    gemv_kernels: *const gemv.Kernels,
    path: ExpertPath,
    projection: usize,
) !u64 {
    assert(projection < 3);
    assert(timing_samples >= 3);

    const stream = &harness.stream;
    try slab.launch(harness, gemv_kernels, path, projection);
    try stream.synchronize();
    const start = try cuda_context.Event.create();
    defer start.destroy();
    const end = try cuda_context.Event.create();
    defer end.destroy();

    var samples: [timing_samples]u64 = undefined;
    for (&samples) |*sample| {
        try start.record(stream);
        try slab.launch(harness, gemv_kernels, path, projection);
        try end.record(stream);
        try end.synchronize();
        const elapsed = try cuda_context.Event.elapsed_nanoseconds(&start, &end);
        if (elapsed == 0) {
            return error.ImpossibleTiming;
        } else {
            sample.* = elapsed;
        }
    }
    return gemm_peak.median(samples[0..]);
}

/// The device, both kernel modules and one expert's slab, in teardown order.
const ExpertRig = struct {
    harness: Harness,
    gemv_kernels: gemv.Kernels,
    slab: ExpertSlab,

    /// Opens the device and one expert's slab. A host with no usable driver
    /// skips the calling test instead of failing it.
    fn open(allocator: std.mem.Allocator) !?ExpertRig {
        assert(@sizeOf(ExpertSlab) > 0);
        assert(!std.mem.eql(u8, ExpertSlab.names[0], ExpertSlab.names[1]));

        var harness = Harness.open() catch |err| switch (err) {
            error.driver_library_missing => return null,
            else => return err,
        };
        errdefer harness.close();
        const gemv_kernels = gemv.Kernels.load() catch |err| switch (err) {
            error.driver_library_missing => return null,
            else => return err,
        };
        errdefer gemv_kernels.unload();
        return .{
            .harness = harness,
            .gemv_kernels = gemv_kernels,
            .slab = try ExpertSlab.init(allocator, &harness),
        };
    }

    fn deinit(rig: *ExpertRig, allocator: std.mem.Allocator) void {
        assert(rig.slab.weights.len == 3);
        assert(@intFromPtr(rig.harness.stream.handle) != 0);

        rig.slab.deinit(allocator);
        rig.gemv_kernels.unload();
        rig.harness.close();
    }
};

test "one expert's repacked slab reproduces the GEMV path at a prefill chunk's rows" {
    const allocator = std.testing.allocator;
    var opened = try ExpertRig.open(allocator);
    if (opened == null) return error.SkipZigTest;
    var rig = &opened.?;
    defer rig.deinit(allocator);

    for (0..3) |projection| {
        const columns = rig.slab.weights[projection].n;
        const values: usize = @as(usize, expert_rows) * columns;
        try rig.slab.launch(&rig.harness, &rig.gemv_kernels, .gemv, projection);
        try rig.slab.launch(&rig.harness, &rig.gemv_kernels, .mma, projection);
        try rig.slab.launchW4a16(&rig.harness, &rig.gemv_kernels, projection);
        try rig.harness.stream.synchronize();
        const gemv_output = try readOutput(allocator, &rig.harness, &rig.slab.y_gemv[projection], values);
        defer allocator.free(gemv_output);
        const mma_output = try readOutput(allocator, &rig.harness, &rig.slab.y_mma[projection], values);
        defer allocator.free(mma_output);
        const w4a16_output = try readOutput(allocator, &rig.harness, &rig.slab.y_w4a16[projection], values);
        defer allocator.free(w4a16_output);

        const shape = ExpertSlab.shapeOf(projection);
        const round_trip = relativeDisagreement(mma_output, gemv_output);
        const trade = relativeDisagreement(gemv_output, w4a16_output);
        std.debug.print(
            "  I-073 {s:<5} M={d} N={d} K={d}: repacked fragment vs GEMV " ++
                "path err/|ref|={e:.3} (band {e:.0}), W4A4 activation trade " ++
                "{e:.3} (report only)\n",
            .{
                ExpertSlab.names[projection],
                shape.m,
                shape.n,
                shape.k,
                round_trip,
                repack_round_trip_tolerance,
                trade,
            },
        );
        // The trade is reported, never gated: it is a property of e2m1, and the
        // model-level question is I-031's, not this file's.
        try std.testing.expect(trade > round_trip);
        if (round_trip > repack_round_trip_tolerance) {
            std.debug.print(
                "  FAIL {s}: the repacked fragment does not reproduce the GEMV " ++
                    "path: {e:.3} > {e:.3}\n",
                .{ ExpertSlab.names[projection], round_trip, repack_round_trip_tolerance },
            );
            return error.RepackMismatch;
        }
    }
}

test "one expert at a prefill chunk's rows runs the MMA where the engine runs the GEMV" {
    const allocator = std.testing.allocator;
    var opened = try ExpertRig.open(allocator);
    if (opened == null) return error.SkipZigTest;
    var rig = &opened.?;
    defer rig.deinit(allocator);

    // Against the peak measured in this same run: the box is shared, so a
    // borrowed 178.6 TFLOPS would be a number from another moment.
    const peaks = try gemm_peak.measure(allocator, &rig.harness.kernels, &rig.harness.stream);
    var gemv_ns: u64 = 0;
    var mma_ns: u64 = 0;
    var multiplies: f64 = 0;
    for (0..3) |projection| {
        const shape = ExpertSlab.shapeOf(projection);
        // One MAC per output element per contraction step: `flops` counts both.
        const projection_macs = 0.5 * gemm_peak.flops(shape);
        const gemv_projection = try timeProjection(&rig.slab, &rig.harness, &rig.gemv_kernels, .gemv, projection);
        const mma_projection = try timeProjection(&rig.slab, &rig.harness, &rig.gemv_kernels, .mma, projection);
        gemv_ns += gemv_projection;
        mma_ns += mma_projection;
        multiplies += projection_macs;
        std.debug.print(
            "  I-073 {s:<5} M={d} N={d} K={d}: gemv {d} us = {d:.2} G MAC/s, " ++
                "mma {d} us = {d:.1} G MAC/s = {d:.2} TFLOPS = {d:.1}% of the " ++
                "{d:.1} TFLOPS peak measured here\n",
            .{
                ExpertSlab.names[projection],
                shape.m,
                shape.n,
                shape.k,
                gemv_projection / std.time.ns_per_us,
                macRate(projection_macs, gemv_projection),
                mma_projection / std.time.ns_per_us,
                macRate(projection_macs, mma_projection),
                mmaTflops(projection_macs, mma_projection),
                mmaTflops(projection_macs, mma_projection) / peaks.nvfp4_mma * 100.0,
                peaks.nvfp4_mma,
            },
        );
    }
    std.debug.print(
        "-- I-073 expert family at M={d}: gemv {d} us = {d:.2} G MAC/s, " ++
            "mma {d} us = {d:.1} G MAC/s = {d:.2} TFLOPS = {d:.1}% of the " ++
            "{d:.1} TFLOPS peak; ratio {d:.1}x\n",
        .{
            expert_rows,
            gemv_ns / std.time.ns_per_us,
            macRate(multiplies, gemv_ns),
            mma_ns / std.time.ns_per_us,
            macRate(multiplies, mma_ns),
            mmaTflops(multiplies, mma_ns),
            mmaTflops(multiplies, mma_ns) / peaks.nvfp4_mma * 100.0,
            peaks.nvfp4_mma,
            @as(f64, @floatFromInt(gemv_ns)) / @as(f64, @floatFromInt(mma_ns)),
        },
    );
    // Not a perf gate: a fallback detector. If the MMA path silently ran the
    // GEMV instead, this failure is the only thing that would say so out loud.
    try std.testing.expect(mma_ns * 2 < gemv_ns);
}

/// TFLOP/s of `multiplies` multiply-accumulates in `nanoseconds` (two FLOP each).
fn mmaTflops(multiplies: f64, nanoseconds: u64) f64 {
    assert(multiplies > 0);
    assert(nanoseconds > 0);

    return 2.0 * macRate(multiplies, nanoseconds) / 1e3;
}

/// Multiply-accumulate rate of `multiplies` MACs in `nanoseconds`, in G MAC/s.
fn macRate(multiplies: f64, nanoseconds: u64) f64 {
    assert(multiplies > 0);
    assert(nanoseconds > 0);

    const seconds = @as(f64, @floatFromInt(nanoseconds)) / 1e9;
    assert(seconds > 0);
    return multiplies / seconds / 1e9;
}

// The engine's activation quantiser against `ref/nvfp4.zig`, block for block
// (I-077 step 1).
//
// `quantizeWeightRow` with `scale2 = 1` **is** the recipe the device kernels
// run for activations (`quantize_activations_nvfp4` in `gemm.cu`,
// `moe_quantize_gathered` in `moe.cu`): `amax / 6` written to `e4m3` with
// round-to-nearest-even, then each element to `e2m1` against the scale's
// *stored* value. The host twin is compared here because only it can be
// compared word for word; the device kernels are compared by their outputs in
// `the grouped MMA and the row GEMV agree on identical FP4 activations`
// (`moe.zig`), which no quantiser disagreement could survive.
test "the engine's activation quantiser agrees with the reference block for block" {
    var generator = std.Random.DefaultPrng.init(0x77_2026);
    const random = generator.random();
    var packed_row: [quant.nvfp4_block_size / 2]u8 = undefined;
    var scales: [1]u8 = undefined;
    var values: [quant.nvfp4_block_size]f32 = undefined;

    const blocks: usize = 8192;
    for (0..blocks) |block_index| {
        const shape = block_index % 4;
        const row_scale: f32 = 1.0 + 0.5 * random.float(f32);
        for (&values) |*value| {
            const draw: f32 = switch (shape) {
                0 => gaussianDraw(random),
                1 => gaussianDraw(random) * (0.3 + 2.7 * random.float(f32)),
                2 => 2.0 * random.float(f32) - 1.0,
                else => 0.15 * gaussianDraw(random),
            };
            value.* = draw * row_scale;
        }
        if (shape == 3) {
            values[random.uintLessThan(usize, values.len)] = 6.0 * row_scale;
        }

        quantizeWeightRow(&values, 1.0, &packed_row, &scales);
        const reference = ref_nvfp4.quantize(&values, ref_nvfp4.value_max_magnitude);
        // The scale byte first: a 448-vs-6 or a truncating scale shows up here
        // and nowhere else.
        try std.testing.expectEqual(reference.scale_byte, scales[0]);
        for (reference.codes, 0..) |code, offset| {
            const produced = if (offset % 2 == 0)
                packed_row[offset / 2] & 0x0f
            else
                packed_row[offset / 2] >> 4;
            try std.testing.expectEqual(code, produced);
        }
        // And the scale really is an e4m3 value of `amax / 6`: decode both and
        // compare, so the check is not satisfied by two spellings of the same
        // byte arithmetic.
        const stored = ref_nvfp4.decodeScale(scales[0]);
        var largest: f32 = 0.0;
        for (values) |value| {
            largest = @max(largest, @abs(value));
        }
        try std.testing.expectApproxEqRel(largest / ref_nvfp4.value_max_magnitude, stored, 0.0625);
    }
}

/// One standard normal draw for the block battery, Box-Muller over two
/// uniforms.
fn gaussianDraw(random: std.Random) f32 {
    var first: f32 = random.float(f32);
    if (first <= 0.0) {
        first = 0x1p-24;
    }
    const second = random.float(f32);
    return std.math.sqrt(-2.0 * @log(first)) * @cos(2.0 * std.math.pi * second);
}

// ---------------------------------------------------------------------------
// I-122: the expert projections at a 1,024-token chunk, in TFLOPS.
//
// The routed expert family runs `gemv_nvfp4_f32_split_rows` - one activation row
// per 64-thread block, FFMA accumulation - at **0.35 % of the NVFP4 peak**
// (stage 79), which is 84.4 % of prefill's kernel time and ~12 s of a 13.6 s
// chunk at chunk 1,024. The question this test prices is not "can the tensor
// core do this" (it cannot, W4A4 is refused, stage 85) but *how much faster the
// three admissible arithmetic routes are at the shape one expert actually sees*.
//
// Two row counts, because the answer differs and the difference is the finding:
//
//   * `chunk_rows` = 1,024: the whole chunk against one expert's slab. This is
//     the shape the lane's brief names, and it is the GEMM's best case.
//   * `slab_rows` = 64: what one expert of ONE layer actually receives at a
//     1,024-token chunk - 10,240 assignments over 512 experts is ~20 rows, and
//     `Shape.paddedRows` rounds that up to one 64-row tile. So the 64-row number
//     is the per-expert-launch cost including the padding waste, and it is the
//     one that multiplies by 48 layers x 512 experts x 3 projections.
//
// `gemm_nvfp4_bf16` is priced as its own route rather than as a reference: it
// dequantises the checkpoint's NVFP4 slab to BF16 in a separate kernel and then
// runs `gemm_bf16`, which is exactly "BF16 staging" with the staging buffer
// measured instead of assumed. `gemm_nvfp4_mma` is included as the refused
// route's number only - it is W4A4 and stays off.
// ---------------------------------------------------------------------------

/// Rows in the chunk these prices are for.
const lane_122_chunk_rows: u32 = 1024;

/// Rows one expert of one layer receives at that chunk, rounded up by
/// `gemm.Shape.paddedRows` to a whole block tile.
const lane_122_slab_rows: u32 = 64;

test "I-122 the expert projections at a 1,024-token chunk, priced per route" {
    const allocator = std.testing.allocator;
    var harness = try Harness.open();
    defer harness.close();

    // Measured in this run, on this box: a peak borrowed from another moment is
    // the mistake stage 81 recorded, so the % column below is always against
    // 4096-squared measured here.
    const peaks = try gemm_peak.measure(allocator, &harness.kernels, &harness.stream);
    std.debug.print(
        "-- I-122 peaks measured in this run (M=N=K=4096): bf16 {d:.2}, fp8 {d:.2}, " ++
            "nvfp4 {d:.2}, dequant->bf16 {d:.2} TFLOPS\n",
        .{ peaks.bf16, peaks.fp8, peaks.nvfp4_mma, peaks.nvfp4_dequant_bf16 },
    );

    // N = 640 leaves the 64x64 tiling only ten blocks for a whole expert launch
    // over 36 SMs, so the gate and up projections are also priced **fused** at
    // N = 1,280 - which is how `kernels/moe.zig` already groups them - and at
    // two block rows, the row count one launch would carry if two experts were
    // grouped behind it. Those two are what a grouped expert kernel would fill
    // the grid with, and the difference is the launch geometry, not arithmetic.
    const shapes = [_]struct { m: u32, n: u32, k: u32, name: []const u8 }{
        .{ .m = lane_122_chunk_rows, .n = expert_intermediate, .k = expert_hidden, .name = "gate/up chunk" },
        .{ .m = lane_122_chunk_rows, .n = expert_hidden, .k = expert_intermediate, .name = "down chunk   " },
        .{ .m = lane_122_slab_rows, .n = expert_intermediate, .k = expert_hidden, .name = "gate/up slab " },
        .{ .m = lane_122_slab_rows, .n = expert_hidden, .k = expert_intermediate, .name = "down slab    " },
        .{ .m = lane_122_slab_rows, .n = 2 * expert_intermediate, .k = expert_hidden, .name = "gate+up slab " },
        .{ .m = 2 * lane_122_slab_rows, .n = 2 * expert_intermediate, .k = expert_hidden, .name = "gate+up 2x   " },
    };
    for (shapes) |entry| {
        const shape = gemm.Shape{ .m = entry.m, .n = entry.n, .k = entry.k };
        try shape.validate();
        var weights = try Weights.init(allocator, &harness, shape.n, shape.k, .realistic);
        defer weights.deinit(allocator);
        std.debug.print(
            "-- I-122 {s} M={d} N={d} K={d} ({d:.2} GFLOP)\n",
            .{
                entry.name,
                shape.m,
                shape.n,
                shape.k,
                gemm_peak.flops(shape) / 1e9,
            },
        );
        try runShape(allocator, &harness, &weights, &peaks, shape);
    }
}
