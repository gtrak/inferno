//! Load-time E4M3 quantisation of the dense BF16 weights (I-071 Part 1).
//!
//! The checkpoint ships its dense path at BF16 on purpose. `hf_quant_config.json`
//! is `MIXED_PRECISION` and quantises only `mlp.experts` (NVFP4), the PLE
//! n-gram table (FP8) and the MTP expert scales; `lm_head`, `embed_tokens`,
//! every `self_attn`, every `linear_attn`, the router, the shared expert and the
//! hyper-connections are all under `exclude_modules`. So the dense read is a
//! conversion this project owns, not one the checkpoint did for us.
//!
//! What this file does:
//!
//! * converts a **whitelist** of BF16 matrix weights to E4M3 with one FP32
//!   scale per output row (`scale = row_max / 448`, so the row's largest
//!   magnitude lands on the top of E4M3's grid instead of clipping);
//! * hashes the converted set together with the whitelist that produced it and
//!   the scales, so two runs are comparable and a materialised converted
//!   checkpoint is verifiable and reproducible;
//! * reports the conversion cost and the byte totals on both sides of it.
//!
//! What it deliberately does not do:
//!
//! * **it materialises nothing.** Each tensor is converted, folded into the
//!   hash, measured and released, so the load's peak is one tensor. Part 1 has
//!   no consumer for the bytes; the hash, the cost and the two byte totals are
//!   what a resident set (Part 2) gets sized from.
//! * **it does not touch the forward path's arithmetic.** The consumer exists
//!   as of I-089 Part 2 - `kernels/gemv.cu`'s `gemv_fp8_rows` family, w8a16
//!   with one FP32 scale per output row, validated against `ref/` in
//!   `kernels/gemv.zig` - but **nothing in the forward calls it yet**: the dense
//!   path still binds and reads BF16, so the switch below still gates the
//!   load-time pass only and no number has moved.
//!
//! `INFERNO_DENSE_FP8` is that switch: unset (or `0`) means BF16, exactly as
//! today, and the whole file costs one `getenv` per load. It is the variable the
//! campaign's A/B uses, and Part 2 reads the same name to choose the weight
//! dtype the forward consumes — one name for one decision.
//!
//! The whitelist is a walk of the **typed** manifest, not of tensor names.
//! `manifest.Role` is too coarse to express it: `.linear_attn` covers
//! `in_proj_a`, `conv1d`, `A_log`, `dt_bias` and a norm as well as the three
//! projections that are whitelisted. Naming the slots individually makes every
//! exclusion structural — a tensor this file does not name cannot be converted,
//! which is the property the "do not quantise" list actually needs.

const std = @import("std");

const manifest = @import("manifest.zig");
const quant = @import("quant.zig");
const ref_ops = @import("../ref/ops.zig");
const safetensors = @import("safetensors.zig");

const assert = std.debug.assert;

/// Environment variable that turns the converted set on. See the header: in
/// Part 1 it gates the load-time pass, and it is the name Part 2's weight
/// dtype decision will read.
pub const enable_variable = "INFERNO_DENSE_FP8";

/// Relative bound one E4M3 rounding implies. E4M3 carries 3 mantissa bits, so
/// a normal value's grid step is `2^(e-3)` and nearest rounding moves it by at
/// most half a step: `2^(e-4) <= 2^-4 * |value|`. This is the number every
/// tolerance in this file is derived from; nothing here is compared at 1e-6.
pub const rounding_relative: f32 = 0.0625;

/// Smallest magnitude E4M3 represents in its normal range, `2^-6`. Below it the
/// grid is uniform at `2^-9`, so a value near zero is bounded only absolutely:
/// `2^-4 * 2^-6` covers both regions in one expression.
pub const smallest_normal: f32 = 0.015625;

/// Slack on the bound, and it comes from the arithmetic rather than the grid:
/// `value * (1 / scale)` is formed in f32, so at an exact tie the quotient can
/// sit one ulp past the midpoint and round to the other neighbour. That is at
/// most `16 * 2^-24` of the bound (9.5e-7), and most elements are further from
/// a tie than that, so `1e-5` covers it ten times over. The truncation control
/// reaches 1.37, five orders of magnitude above this: the slack cannot hide a
/// quantiser that is actually wrong, which is the only thing it is allowed to
/// be — the bound is a one-ulp-exact gate, not a rounded one.
pub const bound_slack: f32 = 1.0e-5;

/// Sign bit of an f32.
const f32_sign_bit: u32 = 0x8000_0000;

/// Bytes of one E4M3 code.
const fp8_code_bytes: u32 = 1;

/// Watermark of the provenance stream. Bumping it changes every hash, which is
/// what makes a hash from an older layout of this file recognisably stale.
const hash_tag = "inferno-dense-fp8/v1";

const Hash = std.crypto.hash.sha2.Sha256;

/// The classes the whitelist is made of. One tag per tensor kind rather than
/// per layer, so the report and the round-trip evidence are per class and the
/// hash changes when a class enters or leaves the whitelist.
pub const Class = enum {
    attention_q,
    attention_k,
    attention_v,
    attention_o,
    gdn_qkv,
    gdn_z,
    gdn_out,
    shared_gate,
    shared_up,
    shared_down,
    lm_head,
};

/// Every class, in declaration order.
pub const all_classes = [_]Class{
    .attention_q,
    .attention_k,
    .attention_v,
    .attention_o,
    .gdn_qkv,
    .gdn_z,
    .gdn_out,
    .shared_gate,
    .shared_up,
    .shared_down,
    .lm_head,
};

comptime {
    assert(all_classes.len == std.meta.fields(Class).len);
}

/// Class count, i.e. the length of a per-class tally.
pub const class_count = all_classes.len;

/// The tensor path a class covers, as the checkpoint spells it. Printed with
/// each tally and folded into the provenance stream, so a hash names the
/// whitelist it came from rather than only the bytes.
pub fn className(class: Class) []const u8 {
    assert(all_classes.len == class_count);
    assert(@intFromEnum(class) < class_count);

    const label = switch (class) {
        .attention_q => "self_attn.q_proj",
        .attention_k => "self_attn.k_proj",
        .attention_v => "self_attn.v_proj",
        .attention_o => "self_attn.o_proj",
        .gdn_qkv => "linear_attn.in_proj_qkv",
        .gdn_z => "linear_attn.in_proj_z",
        .gdn_out => "linear_attn.out_proj",
        .shared_gate => "mlp.shared_expert.gate_proj",
        .shared_up => "mlp.shared_expert.up_proj",
        .shared_down => "mlp.shared_expert.down_proj",
        .lm_head => "lm_head",
    };
    assert(label.len > 0);
    return label;
}

/// Test override; `null` means "follow `enable_variable`".
var enabled_override: ?bool = null;

/// Whether the converted set is asked for.
///
/// **ON by default since 2026-12-03 (I-094 measured it), with `INFERNO_DENSE_FP8=0`
/// as the opt-out.** The default changed because the byte model says it is the
/// difference between a reachable and an unreachable target, not because it is
/// 14 % faster: the one-card roofline is 69.6 tok/s with BF16 dense and 114.1 with
/// FP8 against a 107.4 tok/s bar (`.agents/design/headroom-to-target.md`).
///
/// The evidence behind the flip, at one chunk size and short context (I-094):
/// prefix top-1 5/5 either way, prefix mean KL 6.7696e-2 -> 9.0522e-3, natural
/// text 8/10 -> 9/10 with KL 1.3945e-1 -> 1.4686e-1, both sides repeat
/// bit-identically, all gates pass. `lm_head` was measured and exonerated (0.8 %
/// of the prefix KL, none of the scale) and **GDN is the class that moves**.
/// Costs on the record: prefill at a 448-token chunk is **2.0 % slower** because a
/// chunk amortises the dense bytes away, and the load converts the set in ~47 s.
pub fn enabled() bool {
    assert(enable_variable.len > 0);
    assert(rounding_relative > 0.0);

    if (enabled_override) |value| {
        return value;
    } else {
        // Absent means ON; only an explicit `0`/empty turns it off.
        return switchTextDefaultOn(std.posix.getenv(enable_variable));
    }
}

/// The switch's own spelling: absent, empty or `0` is off, anything else is on,
/// which is the reading `INFERNO_GUARD_BANDS` and `INFERNO_HOT_SLABS` already
/// use. A campaign script can therefore pass `0` through without dropping the
/// variable.
fn switchText(text: ?[]const u8) bool {
    assert(enable_variable.len > 0);
    assert(@sizeOf(?[]const u8) == 2 * @sizeOf(usize));

    const value = text orelse return false;
    return value.len > 0 and !std.mem.eql(u8, value, "0");
}

/// The default-ON reading: absent or empty is on, an explicit `0` is off, and any
/// other value is on. The empty string is treated as on because an empty
/// environment value is how a shell passes a switch through without a meaning.
fn switchTextDefaultOn(text: ?[]const u8) bool {
    assert(enable_variable.len > 0);

    const value = text orelse return true;
    if (value.len == 0) return true;
    return !std.mem.eql(u8, value, "0");
}

/// Overrides `enabled` for tests; pass `null` to return to the environment.
pub fn setEnabledForTest(value: ?bool) void {
    assert(enable_variable.len > 0);
    assert(@sizeOf(?bool) == 2);

    enabled_override = value;
}

/// One whitelisted tensor: where its bytes live and what shape they have.
pub const Member = struct {
    class: Class,
    /// Layer the tensor belongs to, or `null` for one outside the stack.
    layer: ?u32,
    ref: manifest.TensorRef,
    /// Output rows. One E4M3 scale each, which is the whole point of the
    /// per-row layout.
    rows: u32,
    cols: u32,

    /// BF16 bytes the mapping already holds.
    pub fn sourceBytes(self: Member) u64 {
        assert(self.rows > 0);
        assert(self.cols > 0);

        const bytes = @as(u64, self.rows) * @as(u64, self.cols) * 2;
        assert(bytes == self.ref.byte_len);
        return bytes;
    }

    /// E4M3 bytes the converted tensor would occupy.
    pub fn fp8Bytes(self: Member) u64 {
        assert(self.rows > 0);
        assert(self.cols > 0);

        return @as(u64, self.rows) * @as(u64, self.cols) * fp8_code_bytes;
    }

    /// FP32 scale bytes, one per output row.
    pub fn scaleBytes(self: Member) u64 {
        assert(self.rows > 0);
        assert(self.ref.dtype == .bf16);

        return @as(u64, self.rows) * @sizeOf(f32);
    }
};

/// The whitelist of the shipped text graph: 12 full-attention layers x 4
/// projections, 36 GDN layers x 3, 48 shared experts x 3, and `lm_head`.
pub const shipped_member_count = 12 * 4 + 36 * 3 + 48 * 3 + 1;

/// Buffer one `collect` call fills; `shipped_member_count` for the shipped
/// config, and the extra room is headroom for a config with more layers.
pub const member_capacity: u32 = 640;

/// A whitelist, filled in manifest walk order.
pub const MemberList = struct {
    entries: [member_capacity]Member = undefined,
    count: u32 = 0,

    /// The filled prefix.
    pub fn items(self: *const MemberList) []const Member {
        assert(self.count <= member_capacity);
        assert(self.count > 0);

        return self.entries[0..self.count];
    }

    fn add(
        self: *MemberList,
        class: Class,
        layer: ?u32,
        ref: manifest.TensorRef,
    ) !void {
        assert(class_count == all_classes.len);
        assert(!ref.isEmpty());

        if (self.count == member_capacity) {
            std.debug.print("dense fp8: whitelist exceeds {d} tensors\n", .{
                member_capacity,
            });
            return error.member_capacity;
        } else {
            assert(self.count < member_capacity);
        }
        if (ref.dtype != .bf16) {
            std.debug.print("dense fp8: {s} is not BF16\n", .{className(class)});
            return error.unexpected_dtype;
        } else {
            assert(ref.dtype == .bf16);
        }
        if (ref.dims.rank != 2) {
            std.debug.print("dense fp8: {s} is not a matrix\n", .{
                className(class),
            });
            return error.unexpected_rank;
        } else {
            assert(ref.dims.rank == 2);
        }
        self.entries[self.count] = .{
            .class = class,
            .layer = layer,
            .ref = ref,
            .rows = ref.dims.values[0],
            .cols = ref.dims.values[1],
        };
        self.count += 1;
        assert(self.entries[self.count - 1].rows > 0);
    }
};

/// Collects the whitelist from the typed checkpoint.
///
/// A slot the config says must exist and is empty is an error, not a skip: a
/// whitelist that silently shrinks is how a conversion ships applied to half
/// the model.
pub fn collect(m: *const manifest.Manifest) !MemberList {
    assert(m.layers.len > 0);
    assert(m.text.config.num_hidden_layers == m.layers.len);

    var list = MemberList{};
    for (m.layers) |*layer| {
        switch (layer.kind) {
            .full_attention => {
                try list.add(.attention_q, layer.index, layer.self_attn.q_proj);
                try list.add(.attention_k, layer.index, layer.self_attn.k_proj);
                try list.add(.attention_v, layer.index, layer.self_attn.v_proj);
                try list.add(.attention_o, layer.index, layer.self_attn.o_proj);
            },
            .linear_attention => {
                try list.add(.gdn_qkv, layer.index, layer.linear_attn.in_proj_qkv);
                try list.add(.gdn_z, layer.index, layer.linear_attn.in_proj_z);
                try list.add(.gdn_out, layer.index, layer.linear_attn.out_proj);
            },
        }
        try list.add(.shared_gate, layer.index, layer.shared_expert.gate_proj);
        try list.add(.shared_up, layer.index, layer.shared_expert.up_proj);
        try list.add(.shared_down, layer.index, layer.shared_expert.down_proj);
    }
    try list.add(.lm_head, null, m.lm_head);
    assert(list.count > 1);
    return list;
}

/// Rounds a non-negative f32 to the nearest integer, ties to even.
fn roundTiesEven(value: f32) u32 {
    assert(value >= 0.0);
    assert(value <= 64.0);

    const whole: u32 = @intFromFloat(@floor(value));
    const fraction = value - @as(f32, @floatFromInt(whole));
    assert(fraction >= 0.0 and fraction < 1.0);
    if (fraction > 0.5) {
        return whole + 1;
    } else if (fraction < 0.5) {
        return whole;
    } else {
        // Exactly halfway: go to the even neighbour, so `14.5 -> 14` and
        // `3.5 -> 4`, which is what the hardware's FP8 conversion does.
        assert(fraction == 0.5);
        return whole + (whole & 1);
    }
}

/// Encodes one non-negative magnitude as the nearest E4M3 code, ties to even,
/// saturating at 448 (E4M3 has no infinity, and `0x7f` is NaN).
fn e4m3Code(magnitude: f32) u8 {
    assert(magnitude >= 0.0);
    assert(!std.math.isNan(magnitude));

    if (!(magnitude >= smallest_normal)) {
        // Subnormal grid: uniform steps of 2^-9. Scaling by 2^9 is exact, and
        // the count lands on 8 exactly when the value reaches 2^-6, which is
        // the first normal code.
        const steps = roundTiesEven(magnitude * 512.0);
        assert(steps <= 8);
        return @intCast(steps);
    } else {
        assert(magnitude >= smallest_normal);
    }
    const bits: u32 = @bitCast(magnitude);
    const exponent: u32 = (bits >> 23) & 0xff;
    assert(exponent >= 121);
    // `magnitude` sits in [2^k, 2^(k+1)) with k = exponent - 127, so its grid
    // step is 2^(k-3) and the value counts 8..16 of them. Dividing by a power
    // of two is exact, so the count is exact and only the rounding is a choice.
    const step: f32 = @bitCast((exponent - 3) << 23);
    const count = roundTiesEven(magnitude / step);
    assert(count >= 8 and count <= 16);
    if (count == 16) {
        // The rounding carried into the next binade, whose mantissa is zero.
        const next: u32 = exponent - 119;
        if (next > 15) {
            return 0x7e;
        } else {
            assert(next <= 15);
        }
        return @intCast(next << 3);
    } else {
        assert(count < 16);
    }
    const field: u32 = exponent - 120;
    const mantissa: u32 = count - 8;
    if (field > 15 or (field == 15 and mantissa == 7)) {
        // Above 448 there is nothing left to round to: saturate on the largest
        // magnitude E4M3 represents instead of overflowing into NaN.
        return 0x7e;
    } else {
        assert(field <= 15);
    }
    const code: u8 = @intCast((field << 3) | mantissa);
    assert((code >> 3) >= 1 and code <= 0x7e);
    return code;
}

/// Rounds an f32 to the nearest E4M3 value, ties to even, saturating at 448.
pub fn f32_to_f8_e4m3(value: f32) quant.F8E4M3 {
    assert(!std.math.isNan(value));
    assert(std.math.isFinite(value));

    const negative = @as(u32, @bitCast(value)) & f32_sign_bit != 0;
    const code = e4m3Code(@abs(value));
    assert(code != 0x7f);
    return @enumFromInt(if (negative) code | 0x80 else code);
}

/// Reads one BF16 weight from the mapping, by element index.
fn bf16At(row_bytes: []const u8, index: usize) f32 {
    assert(row_bytes.len >= 2);
    assert(index * 2 + 2 <= row_bytes.len);

    const raw = std.mem.readInt(u16, row_bytes[index * 2 ..][0..2], .little);
    return quant.bf16_to_f32(raw);
}

/// Largest magnitude in one BF16 row, or an error if any weight is not finite.
///
/// A non-finite weight is a checkpoint defect and is refused rather than
/// clamped: mapping a NaN onto 448 would turn a broken row into a plausible
/// one, which is the failure mode the guard bands exist to avoid.
fn rowMaxMagnitude(row_bytes: []const u8, cols: u32) !f32 {
    assert(row_bytes.len == @as(usize, cols) * 2);
    assert(cols > 0);

    var widest: f32 = 0.0;
    for (0..cols) |index| {
        const value = bf16At(row_bytes, index);
        if (!std.math.isFinite(value)) {
            return error.not_finite;
        } else {
            assert(std.math.isFinite(value));
        }
        widest = @max(widest, @abs(value));
    }
    assert(widest >= 0.0);
    return widest;
}

/// Per-output-row scale: the row's largest magnitude divided by E4M3's largest
/// magnitude, so the row uses the grid's whole range and nothing clips.
pub fn rowScale(widest: f32) f32 {
    assert(widest >= 0.0);
    assert(std.math.isFinite(widest));

    if (!(widest > 0.0)) {
        // An all-zero row: any positive scale represents it exactly, and one
        // keeps the dequantised row at +0 rather than at 0 * 0.
        return 1.0;
    } else {
        assert(widest > 0.0);
    }
    const scale = widest / quant.fp8_max_magnitude;
    assert(scale > 0.0);
    assert(std.math.isFinite(scale));
    return scale;
}

/// A converted matrix: E4M3 codes in row-major order plus one f32 per row.
pub const Converted = struct {
    weights: []quant.F8E4M3 = &.{},
    scales: []f32 = &.{},

    /// Bytes the converted matrix occupies, weights plus scales.
    pub fn bytes(self: Converted) u64 {
        assert(self.scales.len > 0);
        assert(self.weights.len >= self.scales.len);

        return @as(u64, self.weights.len) * fp8_code_bytes +
            @as(u64, self.scales.len) * @sizeOf(f32);
    }

    /// Releases both buffers; `allocator` must be the one that made them.
    pub fn deinit(self: *Converted, allocator: std.mem.Allocator) void {
        assert(self.scales.len > 0);
        assert(self.weights.len >= self.scales.len);

        allocator.free(self.weights);
        allocator.free(self.scales);
        self.weights = &.{};
        self.scales = &.{};
    }
};

/// Quantises one BF16 matrix out of the mapping: E4M3 codes, one scale per row.
pub fn quantise(
    allocator: std.mem.Allocator,
    source: []const u8,
    rows: u32,
    cols: u32,
    out: *Converted,
) !void {
    assert(rows > 0);
    assert(cols > 0);
    assert(source.len == @as(usize, rows) * cols * 2);

    const weights = try allocator.alloc(quant.F8E4M3, @as(usize, rows) * cols);
    errdefer allocator.free(weights);
    const scales = try allocator.alloc(f32, rows);
    errdefer allocator.free(scales);

    try quantiseRowsParallel(
        std.mem.sliceAsBytes(weights),
        scales,
        source,
        cols,
        rows,
    );
    out.* = .{ .weights = weights, .scales = scales };
    assert(out.weights.len == @as(usize, rows) * cols);
}

/// Quantises `rows` BF16 rows of `cols` elements in place: the serial body
/// every other form in this file reduces to.
pub fn quantiseRows(
    codes: []u8,
    scales: []f32,
    source: []const u8,
    cols: u32,
    rows: u32,
) !void {
    assert(rows > 0);
    assert(cols > 0);
    assert(codes.len == @as(usize, rows) * cols);
    assert(scales.len == rows);
    assert(source.len == @as(usize, rows) * cols * 2);

    const row_bytes: usize = @as(usize, cols) * 2;
    for (0..rows) |row| {
        try quantiseRow(
            codes[row * cols ..][0..cols],
            &scales[row],
            source[row * row_bytes ..][0..row_bytes],
            cols,
        );
    }
    assert(scales.len == rows);
}

/// Rows per worker below which a split is not worth a thread: one thread's
/// share is then under a millisecond of work, and the spawn would cost more
/// than it saves.
const rows_per_worker: u64 = 1_024;

/// Largest number of workers one quantisation starts. The copy's DMA is on the
/// calling thread, so the box keeps a core for it.
pub const worker_count_max: u32 = 12;

/// The row-parallel form of `quantiseRows`: same arithmetic, same bytes out.
///
/// Every worker owns a contiguous row range and calls `quantiseRow` on exactly
/// the input bytes it would have had serially, so the output is **bit-identical
/// whatever the thread count** - which is what lets the provenance hash and the
/// device comparison keep meaning the same thing. Rows are independent by
/// construction (one scale per row), so there is nothing to order here.
///
/// Measured on four ranks of the shipped checkpoint (I-091): the converted
/// copy went from 0.21 GB/s to the figure the load report prints, and the
/// quantiser is what bounded it - the DMA is half the bytes it used to move.
pub fn quantiseRowsParallel(
    codes: []u8,
    scales: []f32,
    source: []const u8,
    cols: u32,
    rows: u32,
) !void {
    assert(rows > 0);
    assert(cols > 0);
    assert(codes.len == @as(usize, rows) * cols);
    assert(scales.len == rows);
    assert(source.len == @as(usize, rows) * cols * 2);

    const cores = std.Thread.getCpuCount() catch 1;
    const by_rows: u64 = @max(@as(u64, 1), @as(u64, rows) / rows_per_worker);
    const workers: u32 = @intCast(@min(
        @min(@as(u64, cores), @as(u64, worker_count_max)),
        @min(by_rows, @as(u64, rows)),
    ));
    assert(workers > 0);
    if (workers == 1) {
        return quantiseRows(codes, scales, source, cols, rows);
    }

    const row_bytes: u64 = @as(u64, cols) * 2;
    var threads: [worker_count_max]std.Thread = undefined;
    var spawned: u32 = 0;
    var failure = std.atomic.Value(bool).init(false);
    var index: u32 = 0;
    while (index < workers) : (index += 1) {
        const first: u64 = @as(u64, rows) * index / workers;
        const count: u64 = @as(u64, rows) * (index + 1) / workers - first;
        if (count == 0) {
            continue;
        } else {
            assert(count > 0);
        }
        const work = RowBatch{
            .codes = codes[@intCast(first * cols)..][0..@intCast(count * cols)],
            .scales = scales[@intCast(first)..][0..@intCast(count)],
            .source = source[@intCast(first * row_bytes)..][0..@intCast(count * row_bytes)],
            .cols = cols,
            .failed = &failure,
        };
        threads[spawned] = std.Thread.spawn(.{}, RowBatch.run, .{work}) catch {
            // A machine that will not give a thread still gets the bytes: the
            // range runs here, and the output is the same bytes either way.
            work.run();
            continue;
        };
        spawned += 1;
    }
    for (threads[0..spawned]) |thread| {
        thread.join();
    }
    if (failure.load(.monotonic)) {
        return error.not_finite;
    } else {
        assert(!failure.load(.monotonic));
    }
    assert(scales.len == rows);
}

/// One worker's contiguous row range.
const RowBatch = struct {
    codes: []u8,
    scales: []f32,
    source: []const u8,
    cols: u32,
    failed: *std.atomic.Value(bool),

    fn run(self: RowBatch) void {
        assert(self.cols > 0);
        assert(self.scales.len > 0);

        quantiseRows(
            self.codes,
            self.scales,
            self.source,
            self.cols,
            @intCast(self.scales.len),
        ) catch {
            self.failed.store(true, .monotonic);
        };
        assert(self.codes.len == self.scales.len * self.cols);
    }
};

/// Quantises one BF16 row into `codes` and answers its scale: the streaming
/// form of `quantise`, for a copy that holds one row at a time rather than the
/// whole matrix.
///
/// It is the same arithmetic `quantise` calls, so a resident set built row by
/// row hashes to the same provenance as one built tensor by tensor - which is
/// what lets the load compare its device bytes against Part 1's hash instead
/// of against a second quantiser.
pub fn quantiseRow(
    codes: []u8,
    scale: *f32,
    source_row: []const u8,
    cols: u32,
) !void {
    assert(cols > 0);
    assert(codes.len == cols);
    assert(source_row.len == @as(usize, cols) * 2);

    const row_scale_value = rowScale(try rowMaxMagnitude(source_row, cols));
    // One reciprocal per row instead of a division per element. A tie is half
    // a step away from both neighbours, so the extra ulp this can add at an
    // exact tie cannot break the 2^-4 bound the tests assert.
    const inverse = 1.0 / row_scale_value;
    scale.* = row_scale_value;
    for (0..cols) |column| {
        const value = bf16At(source_row, column);
        codes[column] = @intFromEnum(f32_to_f8_e4m3(value * inverse));
    }
    assert(std.math.isFinite(scale.*));
}

/// Device bytes a converted matrix occupies in the resident set: one E4M3 code
/// per element, then one FP32 scale per output row, adjacent with no padding.
///
/// This is the number the arena is sized from, so it is the one that makes the
/// converted bytes **replace** the BF16 ones rather than accompany them.
pub const Resident = struct {
    /// E4M3 codes, one per element.
    codes: u64,
    /// FP32 scales, one per output row.
    scales: u64,

    /// Both regions, in the order the load writes them.
    pub fn total(self: Resident) u64 {
        assert(self.codes > 0);
        assert(self.scales > 0);

        return self.codes + self.scales;
    }
};

/// The resident bytes of one converted row slice: `rows` rows of `cols`
/// elements, at the slice's own scale count.
pub fn residentSlice(rows: u64, cols: u32) Resident {
    assert(rows > 0);
    assert(cols > 0);

    return .{
        .codes = rows * cols * fp8_code_bytes,
        .scales = rows * @sizeOf(f32),
    };
}

/// Whether `a` and `b` name the same checkpoint tensor. A rank's whitelist and
/// the load walk both take their refs from one manifest, so identity here is
/// the tensor's file range and shape, not the tensor's name.
pub fn sameTensor(a: manifest.TensorRef, b: manifest.TensorRef) bool {
    assert(a.dims.rank <= safetensors.rank_max);
    assert(b.dims.rank <= safetensors.rank_max);

    if (a.byte_len == 0 or b.byte_len == 0) {
        return false;
    } else {
        assert(a.byte_len > 0 and b.byte_len > 0);
    }
    return a.file_index == b.file_index and
        a.file_offset == b.file_offset and
        a.byte_len == b.byte_len and
        a.dtype == b.dtype and
        a.dims.rank == b.dims.rank and
        std.mem.eql(u32, a.dims.values[0..a.dims.rank], b.dims.values[0..b.dims.rank]);
}

/// The resident bytes of the row slice `first_row .. first_row + rows` of
/// `ref`, or null when the tensor is not in the converted set.
///
/// The load path asks this question with the walk's own `Item`, so the arena is
/// sized by the whitelist rather than by a second list of names: a tensor this
/// function does not recognise keeps its BF16 bytes, which is the failure mode
/// that leaves both copies resident.
pub fn residentFor(
    members: []const Member,
    ref: manifest.TensorRef,
    rows: u64,
) ?Resident {
    assert(members.len > 0);
    assert(rows > 0);

    for (members) |member| {
        if (sameTensor(member.ref, ref)) {
            if (rows > member.rows) return null;
            assert(rows <= member.rows);
            return residentSlice(rows, member.cols);
        } else {
            assert(!sameTensor(member.ref, ref));
        }
    }
    return null;
}

/// Dequantises a converted matrix back to f32: `code * scale`, in the order the
/// E4M3 grid implies.
pub fn dequantise(converted: Converted, rows: u32, cols: u32, out: []f32) void {
    assert(rows > 0);
    assert(cols > 0);
    assert(out.len == @as(usize, rows) * cols);
    assert(converted.scales.len == rows);

    for (0..rows) |row| {
        const scale = converted.scales[row];
        for (0..cols) |column| {
            const index = row * cols + column;
            out[index] = quant.f8_e4m3_to_f32(converted.weights[index]) * scale;
        }
    }
    assert(out.len == @as(usize, rows) * cols);
}

/// The absolute error one E4M3 element is allowed, from its own scale.
///
/// In the normal range nearest rounding is at most half a step, `2^-4` relative
/// to the value. Below `2^-6` the grid is uniform at `2^-9`, so the error is at
/// most `2^-10 * scale` — which is exactly `2^-4 * (scale * 2^-6)`. One
/// expression covers both, and it is the bound the tests assert per element.
pub fn elementBound(value: f32, scale: f32) f32 {
    assert(scale > 0.0);
    assert(std.math.isFinite(value));

    const bound = rounding_relative * @max(@abs(value), scale * smallest_normal);
    assert(bound >= 0.0);
    return bound;
}

/// What one class's round trip measured.
pub const ClassError = struct {
    /// Largest `|dequantised - source|` seen.
    worst_absolute: f32 = 0.0,
    /// That element's own bound, so the ratio below is the number to compare.
    worst_bound: f32 = 0.0,
    /// Largest `worst_absolute / worst_bound` over the class' elements.
    worst_ratio: f32 = 0.0,
    /// Root-mean-square of each element's error relative to its own magnitude.
    rms_relative: f64 = 0.0,
    elements: u64 = 0,

    /// Fold one element's measurement in.
    pub fn add(
        self: *ClassError,
        source: f32,
        restored: f32,
        scale: f32,
    ) void {
        assert(std.math.isFinite(source));
        assert(scale > 0.0);

        const deviation = @abs(restored - source);
        const bound = elementBound(source, scale);
        if (deviation > self.worst_absolute) {
            self.worst_absolute = deviation;
            self.worst_bound = bound;
        } else {
            assert(deviation <= self.worst_absolute);
        }
        if (bound > 0.0) {
            self.worst_ratio = @max(self.worst_ratio, deviation / bound);
        } else {
            assert(bound == 0.0);
        }
        if (@abs(source) > 0.0) {
            const relative = @as(f64, deviation) / @as(f64, @abs(source));
            self.rms_relative += relative * relative;
        } else {
            assert(@abs(source) == 0.0);
        }
        self.elements += 1;
    }

    /// Closes the RMS accumulator; call once, after the last `add`.
    pub fn finish(self: *ClassError) void {
        assert(self.elements > 0);
        assert(self.rms_relative >= 0.0);

        self.rms_relative = @sqrt(self.rms_relative / @as(f64, @floatFromInt(
            self.elements,
        )));
        assert(self.worst_ratio <= std.math.floatMax(f32));
    }
};

/// Per-class round-trip evidence over a whole whitelist.
pub const RoundTrip = struct {
    per_class: [class_count]ClassError = [_]ClassError{.{}} ** class_count,

    /// The tally for `class`.
    pub fn at(self: *const RoundTrip, class: Class) *const ClassError {
        assert(class_count == all_classes.len);
        assert(@intFromEnum(class) < class_count);

        return &self.per_class[@intFromEnum(class)];
    }
};

/// Dequantises every whitelisted tensor and measures each element against the
/// bound its own row scale implies. Returns `error.round_trip` naming the first
/// class that exceeded it.
pub fn verifyRoundTrip(
    allocator: std.mem.Allocator,
    loaded: *const manifest.Loaded,
    members: []const Member,
    tally: *RoundTrip,
) !void {
    assert(members.len > 0);
    assert(members.len <= member_capacity);

    for (members) |member| {
        const source = loaded.tensorBytes(member.ref);
        var converted = Converted{};
        try quantise(allocator, source, member.rows, member.cols, &converted);
        const entry = &tally.per_class[@intFromEnum(member.class)];
        tallyMember(member, source, converted, entry);
        converted.deinit(allocator);
        if (entry.worst_ratio > 1.0 + bound_slack) {
            std.debug.print(
                "dense fp8: {s} round trip {d:.8} of its bound\n",
                .{ className(member.class), entry.worst_ratio },
            );
            return error.round_trip;
        } else {
            assert(entry.worst_ratio <= 1.0 + bound_slack);
        }
    }
    for (&tally.per_class) |*entry| {
        if (entry.elements > 0) {
            entry.finish();
        } else {
            assert(entry.elements == 0);
        }
    }
}

/// Folds one converted tensor's per-element errors into `entry`.
fn tallyMember(
    member: Member,
    source: []const u8,
    converted: Converted,
    entry: *ClassError,
) void {
    assert(converted.scales.len == member.rows);
    assert(source.len == @as(usize, member.rows) * member.cols * 2);

    const row_bytes: usize = @as(usize, member.cols) * 2;
    for (0..member.rows) |row| {
        const row_source = source[row * row_bytes ..][0..row_bytes];
        const scale = converted.scales[row];
        for (0..member.cols) |column| {
            const value = bf16At(row_source, column);
            const restored = quant.f8_e4m3_to_f32(
                converted.weights[row * member.cols + column],
            ) * scale;
            entry.add(value, restored, scale);
        }
    }
    assert(entry.elements > 0);
}

/// The provenance stream: the whitelist, the scales and the converted bytes, in
/// one order that two runs can be compared through.
pub const Provenance = struct {
    hasher: Hash = undefined,
    members: u32 = 0,

    /// Starts the stream with the tag and the whitelist's own labels.
    pub fn init() Provenance {
        assert(hash_tag.len > 0);
        assert(class_count > 0);

        var self = Provenance{ .hasher = Hash.init(.{}) };
        self.hasher.update(hash_tag);
        self.addU32(class_count);
        for (all_classes) |class| {
            const label = className(class);
            self.addU32(@intCast(label.len));
            self.hasher.update(label);
        }
        return self;
    }

    /// Folds one converted tensor in: class, layer, shape, scales, codes.
    pub fn addMember(self: *Provenance, member: Member, converted: Converted) void {
        assert(converted.scales.len == member.rows);
        assert(converted.weights.len == @as(usize, member.rows) * member.cols);

        self.beginMember(member);
        self.addScales(converted.scales);
        self.addCodes(std.mem.sliceAsBytes(converted.weights));
        self.members += 1;
    }

    /// The header of one member: class, layer, shape. Split out of
    /// `addMember` so a stream can be built from bytes that were never in one
    /// `Converted` - the device read-back folds the same numbers in the same
    /// order, and therefore hashes to the same value when the bytes agree.
    pub fn beginMember(self: *Provenance, member: Member) void {
        assert(member.rows > 0);
        assert(member.cols > 0);

        self.addU32(@intFromEnum(member.class));
        self.addU32(member.layer orelse std.math.maxInt(u32));
        self.addU32(member.rows);
        self.addU32(member.cols);
    }

    /// One member's FP32 scales, one per output row, in row order.
    pub fn addScales(self: *Provenance, scales: []const f32) void {
        assert(scales.len > 0);
        assert(scales.len <= @as(usize, member_capacity) * 4096);

        for (scales) |scale| {
            self.addU32(@bitCast(scale));
        }
    }

    /// One member's E4M3 codes, row-major, in row order.
    pub fn addCodes(self: *Provenance, codes: []const u8) void {
        assert(codes.len > 0);
        assert(self.members <= member_capacity);

        self.hasher.update(codes);
    }

    fn addU32(self: *Provenance, value: u32) void {
        assert(self.members <= member_capacity);
        assert(@sizeOf(u32) == 4);

        var buffer: [4]u8 = undefined;
        std.mem.writeInt(u32, &buffer, value, .little);
        self.hasher.update(&buffer);
    }

    /// The content hash of everything folded in so far.
    pub fn finish(self: Provenance) [32]u8 {
        assert(@sizeOf([32]u8) == 32);

        var digest: [32]u8 = undefined;
        var copy = self;
        copy.hasher.final(&digest);
        return digest;
    }
};

/// One class's slice of a `Report`.
pub const ClassTotals = struct {
    members: u32 = 0,
    source_bytes: u64 = 0,
    fp8_bytes: u64 = 0,
    scale_bytes: u64 = 0,
};

/// The conversion's cost and its two byte totals, per class and in total.
pub const Report = struct {
    members: u32 = 0,
    /// BF16 bytes in the mapping: unchanged by the conversion, which writes
    /// nothing to disk.
    source_bytes: u64 = 0,
    /// E4M3 bytes the converted set would occupy.
    fp8_bytes: u64 = 0,
    /// FP32 scale bytes, one per output row.
    scale_bytes: u64 = 0,
    /// Largest single conversion's live allocation, which is the load's peak
    /// for Part 1: one tensor in, one tensor out, then released.
    peak_bytes: u64 = 0,
    /// Nanoseconds spent quantising, excluding the hash.
    convert_ns: u64 = 0,
    /// Nanoseconds spent folding the converted set into the hash.
    hash_ns: u64 = 0,
    hash: [32]u8 = [_]u8{0} ** 32,
    per_class: [class_count]ClassTotals = [_]ClassTotals{.{}} ** class_count,

    /// Bytes the converted set adds up to, weights plus scales.
    pub fn convertedBytes(self: Report) u64 {
        assert(self.fp8_bytes > 0);
        assert(self.members > 0);

        return self.fp8_bytes + self.scale_bytes;
    }

    /// Converted bytes as a fraction of the BF16 bytes they replace.
    pub fn fraction(self: Report) f64 {
        assert(self.source_bytes > 0);
        assert(self.convertedBytes() > 0);

        return @as(f64, @floatFromInt(self.convertedBytes())) /
            @as(f64, @floatFromInt(self.source_bytes));
    }
};

/// Converts the whitelist out of the mapping, hashes it, and releases it.
///
/// Called from the load session; nothing is retained, because Part 1 has no
/// consumer for the bytes. The peak is one tensor's E4M3 codes plus its scales,
/// and the report's totals are what a resident set will be sized from.
pub fn convertAtLoad(
    allocator: std.mem.Allocator,
    loaded: *const manifest.Loaded,
) !Report {
    assert(loaded.files.len > 0);
    assert(loaded.manifest.layers.len > 0);

    const list = try collect(&loaded.manifest);
    return try convertMembers(allocator, loaded, list.items());
}

/// The body of `convertAtLoad`, so a caller holding an explicit whitelist (the
/// tests) runs exactly the same conversions and the same hash.
pub fn convertMembers(
    allocator: std.mem.Allocator,
    loaded: *const manifest.Loaded,
    members: []const Member,
) !Report {
    assert(members.len > 0);
    assert(members.len <= member_capacity);

    var report = Report{};
    var provenance = Provenance.init();
    var converted = Converted{};
    defer if (converted.scales.len > 0) converted.deinit(allocator);

    for (members) |member| {
        const source = loaded.tensorBytes(member.ref);
        const started = std.time.Instant.now() catch return error.no_clock;
        try quantise(allocator, source, member.rows, member.cols, &converted);
        const converted_at = std.time.Instant.now() catch return error.no_clock;
        provenance.addMember(member, converted);
        const hashed_at = std.time.Instant.now() catch return error.no_clock;

        report.convert_ns += converted_at.since(started);
        report.hash_ns += hashed_at.since(converted_at);
        report.members += 1;
        report.source_bytes += member.sourceBytes();
        report.fp8_bytes += member.fp8Bytes();
        report.scale_bytes += member.scaleBytes();
        report.peak_bytes = @max(report.peak_bytes, converted.bytes());

        const totals = &report.per_class[@intFromEnum(member.class)];
        totals.members += 1;
        totals.source_bytes += member.sourceBytes();
        totals.fp8_bytes += member.fp8Bytes();
        totals.scale_bytes += member.scaleBytes();

        converted.deinit(allocator);
        converted = .{};
    }
    report.hash = provenance.finish();
    assert(report.members == members.len);
    assert(report.convertedBytes() > 0);
    return report;
}

/// Prints the provenance line the load leaves behind: one line an operator can
/// diff between two runs, plus one line per class.
pub fn printReport(report: Report) void {
    assert(report.members > 0);
    assert(report.source_bytes > 0);

    const convert_ms = @as(f64, @floatFromInt(report.convert_ns)) / 1.0e6;
    const hash_ms = @as(f64, @floatFromInt(report.hash_ns)) / 1.0e6;
    std.debug.print(
        "dense fp8: {d} tensors, {d} B bf16 -> {d} B e4m3 + {d} B scales " ++
            "({d:.4} of the source), peak {d} B, convert {d:.1} ms, hash " ++
            "{d:.1} ms, nothing written\n",
        .{
            report.members,
            report.source_bytes,
            report.fp8_bytes,
            report.scale_bytes,
            report.fraction(),
            report.peak_bytes,
            convert_ms,
            hash_ms,
        },
    );
    for (all_classes) |class| {
        const totals = &report.per_class[@intFromEnum(class)];
        if (totals.members == 0) {
            continue;
        } else {
            assert(totals.members > 0);
        }
        std.debug.print(
            "dense fp8:   {s} x{d}: {d} B bf16 -> {d} B e4m3 + {d} B scales\n",
            .{
                className(class),
                totals.members,
                totals.source_bytes,
                totals.fp8_bytes,
                totals.scale_bytes,
            },
        );
    }
    std.debug.print("dense fp8: hash {s}\n", .{
        std.fmt.fmtSliceHexLower(&report.hash),
    });
}

/// Prints one class's round-trip evidence beside the bound it was held to.
pub fn printRoundTrip(tally: *const RoundTrip) void {
    assert(class_count == all_classes.len);
    assert(all_classes.len > 0);

    for (all_classes) |class| {
        const entry = tally.at(class);
        if (entry.elements == 0) {
            continue;
        } else {
            assert(entry.elements > 0);
        }
        std.debug.print(
            "dense fp8:   {s} x{d}: worst {e:.4} against its bound {e:.4} " ++
                "({d:.8} of the bound), rms {d:.4} relative, bound {d:.4}\n",
            .{
                className(class),
                entry.elements,
                entry.worst_absolute,
                entry.worst_bound,
                entry.worst_ratio,
                entry.rms_relative,
                rounding_relative,
            },
        );
    }
}

// --- tests ------------------------------------------------------------------

/// Rounds an f32 to bf16 and back, so a test's source value is exactly the BF16
/// value the checkpoint would hold.
fn roundBf16(value: f32) f32 {
    assert(std.math.isFinite(value));
    assert(@sizeOf(u16) == 2);

    return quant.bf16_to_f32(quant.f32_to_bf16(value));
}

/// A deterministic BF16 pattern: roughly uniform in [-1, 1) times a per-row
/// power of two, so a per-row scale is doing real work and the row maxima are
/// far enough apart that a per-tensor scale would visibly lose.
const TestWeight = struct {
    rows: u32,
    cols: u32,
    seed: u64,

    fn at(self: TestWeight, row: u32, col: u32) f32 {
        assert(row < self.rows);
        assert(col < self.cols);

        var state = self.seed +% (@as(u64, row) *% 0x9e37_79b9_7f4a_7c15) +%
            @as(u64, col);
        state ^= state >> 33;
        state *%= 0xff51_afd7_ed55_8ccd;
        state ^= state >> 29;
        const unit = @as(f32, @floatFromInt(state % 65536)) / 32768.0 - 1.0;
        const widen = std.math.pow(f32, 2.0, @as(f32, @floatFromInt(row % 9)));
        return roundBf16(unit * widen * 0.02);
    }

    /// The same pattern as the little-endian BF16 bytes a checkpoint holds.
    fn toBytes(self: TestWeight, allocator: std.mem.Allocator) ![]u8 {
        assert(self.rows > 0);
        assert(self.cols > 0);

        const bytes = try allocator.alloc(u8, @as(usize, self.rows) * self.cols * 2);
        for (0..self.rows) |row| {
            for (0..self.cols) |col| {
                const value = self.at(@intCast(row), @intCast(col));
                const index = (row * self.cols + col) * 2;
                const raw = quant.f32_to_bf16(value);
                std.mem.writeInt(u16, bytes[index..][0..2], raw, .little);
            }
        }
        return bytes;
    }
};

/// A whitelist entry with no checkpoint behind it, for the hash tests.
fn testMember(class: Class, layer: ?u32, rows: u32, cols: u32) Member {
    assert(rows > 0);
    assert(cols > 0);

    var dims = safetensors.Dims{};
    dims.values[0] = rows;
    dims.values[1] = cols;
    dims.rank = 2;
    return .{
        .class = class,
        .layer = layer,
        .ref = .{
            .dtype = .bf16,
            .dims = dims,
            .file_index = 0,
            .file_offset = 8,
            .byte_len = @as(u64, rows) * cols * 2,
        },
        .rows = rows,
        .cols = cols,
    };
}

test "the E4M3 encoder is the decoder's inverse over the whole grid" {
    // Every code round-trips, which pins the encoder over the grid rather than
    // at a few probe points.
    for (0..127) |code| {
        const magnitude = quant.f8_e4m3_to_f32(@enumFromInt(@as(u8, @intCast(code))));
        try std.testing.expectEqual(
            @as(u8, @intCast(code)),
            @intFromEnum(f32_to_f8_e4m3(magnitude)),
        );
        try std.testing.expectEqual(
            @as(u8, @intCast(code | 0x80)),
            @intFromEnum(f32_to_f8_e4m3(-magnitude)),
        );
    }
    // Ties go to the even mantissa: 1.0625 and 1.1875 are the midpoints around
    // 1.125, and each must land on an even code.
    try std.testing.expectEqual(@as(u8, 0x38), @intFromEnum(f32_to_f8_e4m3(1.0625)));
    try std.testing.expectEqual(@as(u8, 0x3a), @intFromEnum(f32_to_f8_e4m3(1.1875)));
    // Saturation: above 448 there is nothing to round to, and `0x7f` is NaN.
    try std.testing.expectEqual(@as(u8, 0x7e), @intFromEnum(f32_to_f8_e4m3(480.0)));
    try std.testing.expectEqual(@as(u8, 0x7e), @intFromEnum(f32_to_f8_e4m3(1.0e9)));
    try std.testing.expectEqual(@as(u8, 0x00), @intFromEnum(f32_to_f8_e4m3(0.0)));
    try std.testing.expectEqual(@as(u8, 0x80), @intFromEnum(f32_to_f8_e4m3(-0.0)));
    // The subnormal boundary: just under 2^-6 rounds within the subnormal grid
    // and 2^-6 itself is the first normal code.
    try std.testing.expectEqual(@as(u8, 0x07), @intFromEnum(f32_to_f8_e4m3(
        7.0 * 0.001953125,
    )));
    try std.testing.expectEqual(@as(u8, 0x08), @intFromEnum(f32_to_f8_e4m3(
        smallest_normal,
    )));
}

test "the per-row scale puts the row maximum on the top of the grid" {
    const widest: f32 = 3.5;
    const scale = rowScale(widest);
    try std.testing.expectApproxEqRel(@as(f32, 448.0), widest / scale, 1.0e-6);
    // An all-zero row keeps a positive scale so its code is +0, not 0 * 0.
    try std.testing.expectEqual(@as(f32, 1.0), rowScale(0.0));
    // A row whose maximum is already representable is not scaled away from it.
    try std.testing.expectEqual(@as(f32, 1.0), rowScale(448.0));
}

test "every whitelisted class round trips inside the bound its scale implies" {
    const allocator = std.testing.allocator;

    var tally = RoundTrip{};
    for (all_classes, 0..) |class, index| {
        const rows: u32 = 37;
        const cols: u32 = 65;
        const pattern = TestWeight{
            .rows = rows,
            .cols = cols,
            .seed = 0x51ed_270b +% index,
        };
        const source = try pattern.toBytes(allocator);
        defer allocator.free(source);
        var converted = Converted{};
        try quantise(allocator, source, rows, cols, &converted);
        defer converted.deinit(allocator);
        const expected = @as(u64, rows) * cols + @as(u64, rows) * 4;
        try std.testing.expectEqual(expected, converted.bytes());

        const entry = &tally.per_class[@intFromEnum(class)];
        tallyMember(testMember(class, 0, rows, cols), source, converted, entry);
        entry.finish();
        // The bound is not decoration: an E4M3 grid that is actually being used
        // puts some element close to half a step from its source, and a
        // quantiser that clipped or truncated could not stay under it.
        try std.testing.expect(entry.worst_ratio > 0.9);
        try std.testing.expect(entry.worst_ratio <= 1.0 + bound_slack);
        try std.testing.expect(entry.rms_relative <= rounding_relative);
    }
    printRoundTrip(&tally);
    for (all_classes) |class| {
        try std.testing.expect(tally.at(class).elements == 37 * 65);
    }
}

/// Truncates an already-scaled magnitude onto the E4M3 grid from below.
fn truncatingCode(scaled: f32) quant.F8E4M3 {
    assert(scaled > 0.0);
    assert(std.math.isFinite(scaled));

    const rounded = f32_to_f8_e4m3(scaled);
    if (quant.f8_e4m3_to_f32(rounded) <= scaled) {
        return rounded;
    } else {
        assert(quant.f8_e4m3_to_f32(rounded) > scaled);
    }
    // One grid step down. Below the smallest normal that is a code step too,
    // because the subnormal grid is uniform.
    const code = @intFromEnum(rounded);
    assert(code > 0);
    return @enumFromInt(code - 1);
}

test "truncation breaks the E4M3 bound, which is what makes it a bound" {
    // The control: rounding towards zero has a worst-case error of a whole step
    // (2^-3) instead of half, so the same measurement must report a ratio above
    // one. Without this the 2^-4 figure would pass on any quantiser at all,
    // which is the class of vacuous gate this project has shipped twice.
    var entry = ClassError{};
    const scale: f32 = 0.5;
    var measured: u32 = 0;
    // Codes 8..125: 126 is the largest magnitude and 127 is NaN, so each pair
    // here is two finite neighbours.
    for (8..126) |code| {
        const lower = quant.f8_e4m3_to_f32(@enumFromInt(@as(u8, @intCast(code))));
        const upper = quant.f8_e4m3_to_f32(@enumFromInt(@as(u8, @intCast(code + 1))));
        const step = upper - lower;
        assert(step > 0.0);
        // Three quarters of a step above a grid point: nearest rounding goes up,
        // truncation stays, and the two differ by 0.75 of a step against a
        // 0.5-step bound.
        const scaled = lower + step * 0.75;
        const truncated = quant.f8_e4m3_to_f32(truncatingCode(scaled)) * scale;
        entry.add(scaled * scale, truncated, scale);
        measured += 1;
    }
    try std.testing.expect(measured > 100);
    entry.finish();
    try std.testing.expect(entry.worst_ratio > 1.0);
    std.debug.print(
        "dense fp8 control: truncation reaches {d:.4} of the e4m3 bound\n",
        .{entry.worst_ratio},
    );
}

test "the quantised weights match the reference on e4m3-rounded operands" {
    const allocator = std.testing.allocator;

    const rows: u32 = 64;
    const cols: u32 = 256;
    const tokens: u32 = 3;
    const weight = TestWeight{ .rows = rows, .cols = cols, .seed = 0xfeed_face };
    const source = try weight.toBytes(allocator);
    defer allocator.free(source);
    var converted = Converted{};
    try quantise(allocator, source, rows, cols, &converted);
    defer converted.deinit(allocator);

    const original = try allocator.alloc(f32, @as(usize, rows) * cols);
    defer allocator.free(original);
    const rounded = try allocator.alloc(f32, original.len);
    defer allocator.free(rounded);
    dequantise(converted, rows, cols, rounded);
    for (0..rows) |row| {
        for (0..cols) |column| {
            original[row * cols + column] = weight.at(
                @intCast(row),
                @intCast(column),
            );
        }
    }

    // BF16 activations, as the w8a16 path will feed the kernel.
    const activations = try allocator.alloc(f32, @as(usize, tokens) * cols);
    defer allocator.free(activations);
    for (0..tokens) |token| {
        for (0..cols) |index| {
            const unit = @as(f32, @floatFromInt((token * 7919 + index * 104729) % 1024)) /
                1024.0 - 0.5;
            activations[token * cols + index] = roundBf16(unit);
        }
    }

    const shape = ref_ops.MatmulShape{
        .rows = tokens,
        .in_features = cols,
        .out_features = rows,
    };
    const exact = try allocator.alloc(f32, @as(usize, tokens) * rows);
    defer allocator.free(exact);
    const quantised = try allocator.alloc(f32, exact.len);
    defer allocator.free(quantised);
    ref_ops.matmul(activations, original, exact, shape);
    // The oracle sees the E4M3-rounded operands, which is the contract: the
    // question is what the converted set computes, and the rounding itself is
    // held to its own per-element bound below rather than hidden in one number.
    ref_ops.matmul(activations, rounded, quantised, shape);

    var worst_ratio: f64 = 0.0;
    var observed_rms: f64 = 0.0;
    var reference_rms: f64 = 0.0;
    for (0..tokens) |token| {
        for (0..rows) |row| {
            const index = token * rows + row;
            const difference = @as(f64, quantised[index]) - @as(f64, exact[index]);
            // The tolerance is the rounding's own worst case. Each weight's
            // error is at most `elementBound`, so their weighted sum is at most
            // `sum |x| * bound` by the triangle inequality alone: no assumption
            // about the signs of the errors or about cancellation, which is why
            // the bound holds per output element rather than on average.
            var bound: f64 = 0.0;
            for (0..cols) |column| {
                const element = elementBound(
                    original[row * cols + column],
                    converted.scales[row],
                );
                bound += @as(f64, element) * @as(f64, @abs(
                    activations[token * cols + column],
                ));
            }
            try std.testing.expect(bound > 0.0);
            worst_ratio = @max(worst_ratio, @abs(difference) / bound);
            observed_rms += difference * difference;
            reference_rms += @as(f64, exact[index]) * @as(f64, exact[index]);
        }
    }
    try std.testing.expect(reference_rms > 0.0);
    try std.testing.expect(worst_ratio <= 1.0 + bound_slack);
    const relative_rms = @sqrt(observed_rms / reference_rms);
    // A sum of `cols` terms each at most `2^-4` wrong cannot have an RMS
    // deviation above the per-element worst case either. The observed figure is
    // printed because it is the number that says how much of the bound the
    // rounding actually uses: a tighter observed value is a measurement, not a
    // licence to tighten the tolerance.
    try std.testing.expect(relative_rms <= rounding_relative);
    std.debug.print(
        "dense fp8 matmul: worst {d:.4} of the e4m3 bound, rms {d:.4} of " ++
            "the product, bound {d:.4}\n",
        .{ worst_ratio, relative_rms, rounding_relative },
    );
}

test "the provenance hash is reproducible and sensitive to every part" {
    const allocator = std.testing.allocator;

    const rows: u32 = 33;
    const cols: u32 = 129;
    const weight = TestWeight{ .rows = rows, .cols = cols, .seed = 0x1234_5678 };
    const source = try weight.toBytes(allocator);
    defer allocator.free(source);

    // Two independent passes over the same input: the codes and the scales must
    // be identical byte for byte, which is what lets the hash be.
    var first = Converted{};
    try quantise(allocator, source, rows, cols, &first);
    defer first.deinit(allocator);
    var second = Converted{};
    try quantise(allocator, source, rows, cols, &second);
    defer second.deinit(allocator);
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(first.weights),
        std.mem.sliceAsBytes(second.weights),
    );
    try std.testing.expectEqualSlices(f32, first.scales, second.scales);

    const member = testMember(.attention_q, 3, rows, cols);
    var provenance_a = Provenance.init();
    provenance_a.addMember(member, first);
    const hash_a = provenance_a.finish();
    var provenance_b = Provenance.init();
    provenance_b.addMember(member, second);
    const hash_b = provenance_b.finish();
    try std.testing.expectEqualSlices(u8, &hash_a, &hash_b);

    // Every input the hash claims to cover must move it: a different class, a
    // different layer, a scale that moved by one bit, and a code that moved by
    // one.
    var other = testMember(.attention_k, 3, rows, cols);
    var provenance_c = Provenance.init();
    provenance_c.addMember(other, first);
    try std.testing.expect(!std.mem.eql(u8, &hash_a, &provenance_c.finish()));

    other = testMember(.attention_q, 4, rows, cols);
    var provenance_d = Provenance.init();
    provenance_d.addMember(other, first);
    try std.testing.expect(!std.mem.eql(u8, &hash_a, &provenance_d.finish()));

    second.scales[7] = std.math.nextAfter(f32, second.scales[7], 1.0);
    var provenance_e = Provenance.init();
    provenance_e.addMember(member, second);
    try std.testing.expect(!std.mem.eql(u8, &hash_a, &provenance_e.finish()));

    var only_bf16 = try allocator.dupe(quant.F8E4M3, first.weights);
    defer allocator.free(only_bf16);
    only_bf16[5] = @enumFromInt(@intFromEnum(only_bf16[5]) + 1);
    const changed = Converted{ .weights = only_bf16, .scales = first.scales };
    var provenance_f = Provenance.init();
    provenance_f.addMember(member, changed);
    try std.testing.expect(!std.mem.eql(u8, &hash_a, &provenance_f.finish()));
}

test "the conversion switch is ON unless the variable says 0" {
    // The contract since the 2026-12-03 flip (I-094 measured it): **absent and
    // empty mean ON**, and only an explicit `0` turns it off. The old reading
    // had absent as off, which is why this test changed with the default rather
    // than beside it.
    try std.testing.expect(switchTextDefaultOn(null));
    try std.testing.expect(switchTextDefaultOn(""));
    try std.testing.expect(!switchTextDefaultOn("0"));
    try std.testing.expect(switchTextDefaultOn("1"));
    try std.testing.expect(switchTextDefaultOn("on"));
    // The old reading stays for `switchText`, which the A/B arms still use.
    try std.testing.expect(!switchText(null));
    try std.testing.expect(!switchText("0"));
    try std.testing.expect(switchText("1"));

    // And the environment plumbing: with the variable unset the engine converts,
    // which is the shipped default.
    setEnabledForTest(null);
    defer setEnabledForTest(null);
    if (std.posix.getenv(enable_variable) == null) {
        try std.testing.expect(enabled());
    } else {
        assert(std.posix.getenv(enable_variable) != null);
    }
    setEnabledForTest(true);
    try std.testing.expect(enabled());
    setEnabledForTest(false);
    try std.testing.expect(!enabled());
}

/// The checkpoint's directory, or null when the variable names no checkpoint.
fn checkpointDirectory() ?[]const u8 {
    const directory = std.posix.getenv("INFERNO_MODEL_DIR") orelse return null;
    if (directory.len == 0) {
        return null;
    } else {
        assert(directory.len > 0);
    }
    var path_buffer: [4_096]u8 = undefined;
    const index = std.fmt.bufPrint(&path_buffer, "{s}/model.safetensors.index.json", .{
        directory,
    }) catch return null;
    const handle = std.fs.cwd().openFile(index, .{}) catch return null;
    handle.close();
    return directory;
}

test "the real whitelist converts, verifies and hashes the same twice" {
    const directory = checkpointDirectory() orelse {
        std.debug.print(
            "SKIP: set INFERNO_MODEL_DIR to run the dense FP8 conversion\n",
            .{},
        );
        return error.SkipZigTest;
    };
    setEnabledForTest(true);
    defer setEnabledForTest(null);

    // `page_allocator`, not an arena: the conversion allocates and releases one
    // tensor at a time and an arena would keep every one of them, which is the
    // opposite of the peak this file reports.
    const allocator = std.heap.page_allocator;

    // Two independent typed checkpoints from the same directory: two mappings,
    // two whitelist walks, two conversions. Same input, same hash is what makes
    // a converted checkpoint reproducible rather than merely printed.
    var first = try manifest.build(allocator, directory);
    defer manifest.unload(&first);
    var second = try manifest.build(allocator, directory);
    defer manifest.unload(&second);

    const report_a = try convertAtLoad(allocator, &first);
    printReport(report_a);
    const report_b = try convertAtLoad(allocator, &second);
    try std.testing.expectEqualSlices(u8, &report_a.hash, &report_b.hash);
    try std.testing.expectEqual(report_a.members, report_b.members);
    try std.testing.expectEqual(report_a.fp8_bytes, report_b.fp8_bytes);
    try std.testing.expectEqual(report_a.scale_bytes, report_b.scale_bytes);
    // Half the BF16 bytes plus one FP32 scale per output row, which is the whole
    // reason for the conversion and is measured here rather than assumed.
    try std.testing.expect(report_a.fraction() > 0.5);
    try std.testing.expect(report_a.fraction() < 0.6);
    try std.testing.expectEqual(@as(u32, shipped_member_count), report_a.members);

    var tally = RoundTrip{};
    const list = try collect(&first.manifest);
    try verifyRoundTrip(allocator, &first, list.items(), &tally);
    printRoundTrip(&tally);
    for (all_classes) |class| {
        try std.testing.expect(tally.at(class).elements > 0);
        // The bound is attained on real weights, not merely respected: billions
        // of bf16 values put some element at an exact tie, so a ratio well below
        // one would mean the measurement is not looking at the whole class.
        try std.testing.expect(tally.at(class).worst_ratio > 0.99);
        try std.testing.expect(tally.at(class).worst_ratio <= 1.0 + bound_slack);
    }
}

test "the row-parallel quantiser produces the serial bytes, whatever the thread count" {
    // The claim the whole speedup rests on: a parallel conversion must be
    // bit-identical to the serial one, or the converted set would depend on the
    // box it was built on and every provenance hash would move with the core
    // count. `rows_per_worker` is what decides the split, so the row count here
    // is chosen to bring several workers in on any machine.
    const allocator = std.testing.allocator;

    const rows: u32 = 4_096;
    const cols: u32 = 96;
    const pattern = TestWeight{ .rows = rows, .cols = cols, .seed = 0x0dd1_5eed };
    const source = try pattern.toBytes(allocator);
    defer allocator.free(source);

    const serial_codes = try allocator.alloc(u8, @as(usize, rows) * cols);
    defer allocator.free(serial_codes);
    const serial_scales = try allocator.alloc(f32, rows);
    defer allocator.free(serial_scales);
    try quantiseRows(serial_codes, serial_scales, source, cols, rows);

    const parallel_codes = try allocator.alloc(u8, @as(usize, rows) * cols);
    defer allocator.free(parallel_codes);
    const parallel_scales = try allocator.alloc(f32, rows);
    defer allocator.free(parallel_scales);
    try quantiseRowsParallel(parallel_codes, parallel_scales, source, cols, rows);

    try std.testing.expectEqualSlices(u8, serial_codes, parallel_codes);
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(serial_scales),
        std.mem.sliceAsBytes(parallel_scales),
    );
    // And not vacuous: the codes are not all one value, so the equality above
    // is comparing real output.
    var distinct: [256]bool = [_]bool{false} ** 256;
    var count: u32 = 0;
    for (parallel_codes) |code| {
        if (!distinct[code]) {
            distinct[code] = true;
            count += 1;
        }
    }
    try std.testing.expect(count > 16);
    // `quantise` is the same arithmetic again, through the allocation path the
    // load uses.
    var converted = Converted{};
    try quantise(allocator, source, rows, cols, &converted);
    defer converted.deinit(allocator);
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(converted.weights),
        serial_codes,
    );
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(converted.scales),
        std.mem.sliceAsBytes(serial_scales),
    );
}
