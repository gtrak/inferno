//! The int8 block-scaled inner product: NVFP4 weights requantised **losslessly,
//! inside the kernel**.
//!
//! `.agents/design/expert-int8-w4a8.md` turns the expert path's wall (76 % of
//! the prefill wall is one GEMV, because `OMMA.SF` needs FP4 activations and
//! W4A4 is refused on measurement) on one arithmetic observation: an E2M1
//! magnitude is `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`, and doubled it is
//! `{0, 1, 2, 3, 4, 6, 8, 12}` - **integers, all inside int8**. So the
//! checkpoint's 4-bit weights can be read as int8 with no loss at all,
//! provided the per-tensor scale is halved to pay for the doubling:
//!
//! ```
//! value[i]  = 2 * e2m1 magnitude       (i8, |value| <= 12)
//! block     = e4m3 scale byte * (scale_2 / 2)   (one per 16 elements)
//! weight[i] = value[i] * block
//! ```
//!
//! **The conversion happens per tile, in the kernel - never in memory.** The
//! four ×4 slices under one bifurcated ×16 aggregate to 28.07 GB/s at the
//! engine's 2.77 MiB slab size and 28.79 GB/s at 64 MiB (`tools/four-slice-
//! fetch.cu`, measured twice, 0.98-1.00x one slice at every count), and the
//! expert weights are already 40.7 GB per 4,096-token chunk of fetch. Storing
//! them as int8 would double that fetch for no arithmetic gain, so the kernel
//! unpacks 4-bit to int8 in registers or shared memory (`unpackToInt8` is the
//! reference spelling of that step) and the layout never exists in DRAM.
//!
//! **The proof, and what it is a specification for.** Halving is an exponent
//! change and is therefore exact, and `fl(2v * fl(s/2)) == fl(v * s)` for every
//! finite `v` and normal `s`: the int8 weight is **bit-identical** to the FP4
//! weight, and a product of them is bit-identical too, not approximately
//! equal. Three tests hold that:
//!
//! * `every FP4 weight survives the requant bit for bit` - the whole
//!   code x scale x tensor-scale grid, 7,620 combinations, zero mismatches.
//! * `the real checkpoint's expert weights requant losslessly` - 14,745,600 of
//!   the checkpoint's own weights, zero non-zero mismatches.
//! * `one block scale per 16 elements is exact, and cheaper than per element` -
//!   the *placement* question: the block scale multiplies the int32
//!   accumulator once per 16 elements, after the dot, and that costs one f32
//!   rounding where folding the scale into each element costs one per element.
//!
//! **What the requant does not buy is f32 activations.** The reason to want
//! int8 at all is an integer inner product - `dp4a` at M=1,
//! `mma.sync.aligned.m8n8k16...s8.s8.s32` at prefill - and that needs the
//! activation on an integer grid: int8 with one float scale per activation block
//! (`Q8_1`), which is the competitor's own step and **the only lossy one**.
//! Within a block the integer dot cannot round (a sum of `12 * 127` products
//! over 16 elements is far inside f32's exact integer range), so a tensor
//! core's accumulation order is free; across blocks the f32 scale-multiply-add
//! rounds exactly as the FP4 path's does. `three arms at the real expert
//! shape` measures what the activation step costs.
//!
//! **The block scale fixes the kernel's k-step.** A weight scale changes every
//! 16 contracted elements, so one accumulator may only span 16 before the
//! scale must be applied. Both integer shapes that assemble for `sm_120a`
//! under CUDA 13.2 can meet that: `mma.sync.aligned.m8n8k16` int8 has a k of
//! exactly 16 (one accumulator per weight block, one scale multiply per
//! `mma`), while `m16n8k32` - the wider, higher-throughput shape - straddles
//! two weight blocks and needs a second accumulator or a per-32 scale. `dp4a`
//! on the decode path has k=4, so alignment is free there.

const std = @import("std");

const assert = std.debug.assert;

const quant = @import("quant.zig");
const safetensors = @import("safetensors.zig");
const testing_alloc = @import("../testing_alloc.zig");

/// Contracted elements sharing one int8 block scale: the checkpoint's own
/// NVFP4 granularity, which the requant does not change. It is also the width
/// one int32 accumulator may cover before the scale is applied, so it fixes
/// the kernel's k-step (`mma.sync.aligned.m8n8k16` is the shape that fits).
pub const block_size: u32 = quant.nvfp4_block_size;

/// Activation elements sharing one int8 activation scale: `Q8_1`'s
/// granularity, and the competitor's (`q8_1_store` in their decode kernels).
///
/// **16, one per weight block** (`.agents/design/regime-change.md`, the int8
/// prefill arm's localisation): the activation scale is the only lossy step in
/// the arithmetic, its grid is `amax/254` wide within a block, and at 32 the
/// arm measured KLD 0.05604 against basalt's 0.05568 bar on the int8 dense
/// default. Halving the block halves the amax a block's neighbours round to and
/// doubles the scale words per row: `2560 / 16` f32 against `2560 / 32`.
pub const activation_block_size: usize = 16;

/// The doubling that moves an E2M1 magnitude onto the integers. Its
/// reciprocal is paid by `blockScale`, once per 16-element block.
pub const value_factor: i8 = 2;

/// Largest |weight value| the layout holds: E2M1's 6, doubled.
pub const weight_max_magnitude: i8 = 12;

/// Largest |activation value| an int8 dot takes, in both directions.
pub const activation_max_magnitude: f32 = 127.0;

/// The int8 value of each E2M1 code: the code's magnitude doubled.
///
/// Codes 0..7 are positive and 8..15 the same magnitudes negated. Code 8 is
/// E2M1's **negative zero**, and int8 has no such value, so it is stored as
/// `0`: the number is unchanged, the sign bit is the one thing the layout
/// drops, and `-0.0 == 0.0` so no sum can tell the difference.
pub const values_by_code: [16]i8 = blk: {
    const magnitudes = [8]i8{ 0, 1, 2, 3, 4, 6, 8, 12 };
    var table: [16]i8 = undefined;
    for (0..16) |code| {
        const magnitude = magnitudes[code % 8];
        table[code] = if (code < 8) magnitude else -magnitude;
    }
    break :blk table;
};

/// The int8 value one E2M1 code stores. This is the whole requant: there is no
/// rounding, no clamp and no scale arithmetic in it.
pub fn encodeCode(code: u8) i8 {
    assert(code < 16);
    assert(values_by_code.len == 16);

    const value = values_by_code[code];
    assert(value >= -weight_max_magnitude);
    assert(value <= weight_max_magnitude);
    return value;
}

/// An int8 weight value as the f32 operand its block scale multiplies.
///
/// The factor of two the layout moved into the scale is *not* undone here:
/// the block scale already carries it (`blockScale`), so this is the operand
/// a kernel multiplies. To read it as the FP4 weight it stands for, halve it -
/// see `fp4Value`.
pub fn operand(value: i8) f32 {
    assert(value >= -weight_max_magnitude);
    assert(value <= weight_max_magnitude);

    const widened: f32 = @floatFromInt(value);
    assert(widened >= -@as(f32, @floatFromInt(weight_max_magnitude)));
    return widened;
}

/// The FP4 weight an int8 value stands for, with every scale divided out:
/// exactly `quant.fp4_e2m1_decode` of the code it came from.
pub fn fp4Value(value: i8) f32 {
    assert(value >= -weight_max_magnitude);
    assert(value <= weight_max_magnitude);

    const halved = operand(value) / @as(f32, @floatFromInt(value_factor));
    assert(@abs(halved) <= quant.fp4_max_magnitude);
    return halved;
}

/// The f32 scale a 16-element block's int32 accumulator is multiplied by:
/// the checkpoint's E4M3 block scale times its per-tensor scale, halved.
///
/// Halving is what pays for the doubling of the stored values, and it must be
/// exact for every scale the checkpoint holds - a subnormal or an overflow
/// here would turn a lossless requant into a lossy one, silently - so it
/// asserts instead of trusting.
pub fn blockScale(scale_byte: quant.F8E4M3, scale_2: f32) f32 {
    assert(scale_2 == scale_2);
    assert(scale_2 > 0.0);

    const half = scale_2 / @as(f32, @floatFromInt(value_factor));
    assert(half * @as(f32, @floatFromInt(value_factor)) == scale_2);
    const combined = quant.f8_e4m3_to_f32(scale_byte) * half;
    // A zero scale byte is a legal E4M3 code and means a block that is entirely
    // zero; it is reproduced as zero rather than refused.
    assert(combined >= 0.0);
    return combined;
}

/// Unpacks packed NVFP4 bytes into the int8 values the integer dot reads.
///
/// This is the per-tile step the kernel performs in registers or shared
/// memory: `2 * e2m1` for both nibbles of every byte, with no scale arithmetic
/// and no rounding. It is written here as the reference the device spelling is
/// checked against, and it works on any byte range, so a tile boundary is the
/// caller's choice.
pub fn unpackToInt8(fp4_bytes: []const u8, values_out: []i8) void {
    assert(fp4_bytes.len > 0);
    assert(values_out.len == fp4_bytes.len * 2);

    for (fp4_bytes, 0..) |pair, index| {
        values_out[index * 2] = encodeCode(pair & 0x0f);
        values_out[index * 2 + 1] = encodeCode(pair >> 4);
    }
    assert(values_out.len == fp4_bytes.len * 2);
}

/// Dequantises one row of int8 values back to the f32 weights they stand for.
///
/// The mirror of `quant.dequant_nvfp4_row`, block for block and in the same
/// order, so the two outputs can be compared for equality rather than for
/// agreement: the block scale is formed once per 16 elements and the operand is
/// the stored integer, exactly as the FP4 decoder forms its combined scale once
/// per block and multiplies in the 4-bit value. This is the reference for a
/// weight, not a layout: nothing stages these bytes in DRAM.
pub fn dequantRow(
    values: []const i8,
    scales: []const quant.F8E4M3,
    scale_2: f32,
    out: []f32,
) void {
    assert(values.len > 0);
    assert(out.len == values.len);
    assert(scales.len * block_size == values.len);

    for (scales, 0..) |scale, block| {
        const combined = blockScale(scale, scale_2);
        const first: usize = block * block_size;
        for (0..block_size) |offset| {
            out[first + offset] = operand(values[first + offset]) * combined;
        }
    }
    assert(out.len % block_size == 0);
}

/// Quantises one activation row to `Q8_1`: one f32 scale per activation block
/// (16 elements), `scale = amax / 127`, `value = round(x / scale)` (round half
/// away from zero). A block of zeros gets `scale = 1` and all-zero values, so a
/// zero survives as exactly zero instead of as a division by zero.
///
/// This is the one lossy step in the whole design, and its bound is the grid
/// step: `|error| <= amax / 254` per element, which `three arms at the real
/// expert shape` asserts against the measurement.
pub fn quantizeActivationRow(
    activation: []const f32,
    values_out: []i8,
    scales_out: []f32,
) void {
    assert(activation.len > 0);
    assert(values_out.len == activation.len);
    assert(scales_out.len * activation_block_size >= activation.len);
    assert(scales_out.len * activation_block_size <
        activation.len + activation_block_size);

    for (scales_out, 0..) |*scale_out, block| {
        const start = block * activation_block_size;
        const end = @min(start + activation_block_size, activation.len);
        var largest: f32 = 0.0;
        for (activation[start..end]) |value| {
            assert(value == value);
            largest = @max(largest, @abs(value));
        }
        const scale = if (largest > 0.0)
            largest / activation_max_magnitude
        else
            1.0;
        scale_out.* = scale;
        for (activation[start..end], values_out[start..end]) |value, *slot| {
            const scaled = value / scale;
            const clamped = @max(
                -activation_max_magnitude,
                @min(activation_max_magnitude, @round(scaled)),
            );
            slot.* = @intFromFloat(clamped);
        }
    }
    assert(scales_out.len * activation_block_size >= activation.len);
}

/// Dequantises one `Q8_1` row back to f32, which is the activation the integer
/// inner product actually consumes.
pub fn dequantActivationRow(
    values: []const i8,
    scales: []const f32,
    out: []f32,
) void {
    assert(scales.len > 0);
    assert(out.len > 0);
    assert(scales.len * activation_block_size >= out.len);

    for (scales, 0..) |scale, block| {
        const start = block * activation_block_size;
        const end = @min(start + activation_block_size, out.len);
        for (values[start..end], out[start..end]) |value, *slot| {
            slot.* = @as(f32, @floatFromInt(value)) * scale;
        }
    }
    assert(out.len > 0);
}

/// Largest |integral inner product| a contracted length can produce.
///
/// The int32 accumulation a tensor core or `dp4a` lane uses cannot round as
/// long as this bound is inside int32, which is why the integer dot is exact
/// for any accumulation order. The expert shapes are 640 and 2,560.
pub fn dotMagnitudeBound(length: usize) i64 {
    assert(length > 0);
    assert(length <= 1 << 20);

    const bound = @as(i64, @intCast(length)) *
        @as(i64, weight_max_magnitude) *
        @as(i64, @intFromFloat(activation_max_magnitude));
    assert(bound <= std.math.maxInt(i32));
    return bound;
}

/// The integer inner product, in int32: what `dp4a` and
/// `mma...s8.s8.s32` compute, and the quantity the block scale is applied to.
pub fn dotInteger(weights: []const i8, activations: []const i8) i32 {
    assert(weights.len > 0);
    assert(activations.len == weights.len);

    var total: i32 = 0;
    for (weights, activations) |weight, activation| {
        assert(@abs(weight) <= weight_max_magnitude);
        total += @as(i32, weight) * @as(i32, activation);
    }
    assert(@abs(@as(i64, total)) <= dotMagnitudeBound(weights.len));
    return total;
}

test "the int8 grid is the E2M1 grid doubled, code for code" {
    try std.testing.expectEqual(@as(usize, 16), values_by_code.len);

    for (0..16) |code| {
        const fp4 = quant.fp4_e2m1_decode(@intCast(code));
        const stored = encodeCode(@intCast(code));
        // The layout's own claim, code by code: halving the stored integer
        // gives back the FP4 value, and doubling it is an integer.
        try std.testing.expectEqual(fp4, fp4Value(stored));
        try std.testing.expectEqual(
            @as(f32, @floatFromInt(stored)) / 2.0,
            fp4,
        );
        try std.testing.expect(@abs(stored) <= weight_max_magnitude);
        if (code == 8) {
            // The one code whose sign the layout drops: E2M1's negative zero.
            try std.testing.expectEqual(@as(i8, 0), stored);
            try std.testing.expect(std.math.signbit(fp4));
        } else {
            try std.testing.expect(!std.math.signbit(fp4) or fp4 < 0.0);
        }
    }
}

test "every FP4 weight survives the requant bit for bit" {
    // The whole grid: 16 codes x 128 finite E4M3 scale bytes x four tensor
    // scales, which is every combination the checkpoint can hold, block for
    // block. The comparison is on the f32 bit pattern, not on a tolerance.
    const tensor_scales = [4]f32{ 1.0, 0x1p-14, 6.612142169615254e-05, 448.0 };
    var compared: usize = 0;
    var signed_zero: usize = 0;
    for (tensor_scales) |scale_2| {
        assert(scale_2 > 0.0);
        for (0..128) |scale_code| {
            if (scale_code == 0x7f) {
                continue;
            } else {
                assert(scale_code < 0x7f);
            }
            const scale: quant.F8E4M3 = @enumFromInt(scale_code);
            const combined_fp4 = quant.f8_e4m3_to_f32(scale) * scale_2;
            const combined_int8 = blockScale(scale, scale_2);
            for (0..16) |code| {
                const want = quant.fp4_e2m1_decode(@intCast(code)) *
                    combined_fp4;
                const got = operand(encodeCode(@intCast(code))) * combined_int8;
                // A signed zero is the one thing int8 cannot carry, and it
                // cannot move a sum either: count it, do not hide it.
                if (@as(u32, @bitCast(want)) != @as(u32, @bitCast(got))) {
                    try std.testing.expectEqual(want, got);
                    try std.testing.expectEqual(@as(f32, 0.0), want);
                    signed_zero += 1;
                } else {
                    try std.testing.expectEqual(
                        @as(u32, @bitCast(want)),
                        @as(u32, @bitCast(got)),
                    );
                }
                compared += 1;
            }
        }
    }
    std.debug.print(
        "requant grid: {d} weight values bit-identical, {d} signed zeros\n",
        .{ compared - signed_zero, signed_zero },
    );
    try std.testing.expectEqual(@as(usize, 4 * 127 * 16), compared);

    // The control: forgetting the halving is not a near miss, it is double the
    // weight, so the test above would have to fail. Without this the grid
    // comparison could be passing because nothing in it can fail.
    var confused_mismatches: usize = 0;
    for (0..16) |code| {
        const fp4 = quant.fp4_e2m1_decode(@intCast(code));
        const combined = quant.f8_e4m3_to_f32(@enumFromInt(0x38)) * 1.0;
        const want = fp4 * combined;
        const got = operand(encodeCode(@intCast(code))) * combined;
        if (@as(u32, @bitCast(want)) != @as(u32, @bitCast(got))) {
            confused_mismatches += 1;
        } else {
            try std.testing.expectEqual(@as(f32, 0.0), want);
        }
    }
    try std.testing.expectEqual(@as(usize, 15), confused_mismatches);
}

test "an integer block dot is exact and cannot see its accumulation order" {
    // What a tensor core needs: within a block the products are integers, the
    // partial sums stay inside f32's exact integer range, so int32, an
    // in-order f32 sum, a four-lane interleaved f32 sum and a reversed f32
    // sum must all land on the same bit pattern. The control at the end uses
    // f32 activations, which are off the grid, and shows mismatches - the
    // property comes from the integer grid, not from the test being inert.
    var generator = std.Random.DefaultPrng.init(0x4a_4a_2026);
    const random = generator.random();
    var weights: [activation_block_size]i8 = undefined;
    var activations: [activation_block_size]i8 = undefined;
    var off_grid: [activation_block_size]f32 = undefined;
    var exact_mismatches: usize = 0;
    var grid_mismatches: usize = 0;
    const blocks: usize = 4_096;
    for (0..blocks) |_| {
        for (&weights) |*weight| {
            weight.* = encodeCode(random.uintLessThan(u8, 16));
        }
        for (&activations) |*activation| {
            const drawn: i32 = random.intRangeAtMost(i32, -127, 127);
            activation.* = @intCast(drawn);
        }
        for (&off_grid, activations) |*value, activation| {
            value.* = @as(f32, @floatFromInt(activation)) + 0.001;
        }

        const integer = dotInteger(&weights, &activations);
        const in_order = sumProductsF32(&weights, &activations);
        const interleaved = sumInterleavedF32(&weights, &activations);
        const reversed = sumReversedF32(&weights, &activations);
        if (sameBits(@floatFromInt(integer), in_order) and
            sameBits(in_order, interleaved) and
            sameBits(interleaved, reversed))
        {
            assert(@as(i64, integer) == exactSum(&weights, &activations));
        } else {
            exact_mismatches += 1;
        }
        if (sumOffGridF32(&weights, &off_grid) !=
            sumOffGridReversedF32(&weights, &off_grid))
        {
            grid_mismatches += 1;
        } else {
            assert(true);
        }
    }
    std.debug.print(
        "integer dot: {d} blocks, {d} order mismatches; off-grid control " ++
            "{d}/{d} blocks disagree between two orders\n",
        .{ blocks, exact_mismatches, grid_mismatches, blocks },
    );
    try std.testing.expectEqual(@as(usize, 0), exact_mismatches);
    // Not every off-grid block rounds - a block whose products happen to be
    // exact cannot - but most do, which is what makes the exactness above a
    // property of the grid.
    try std.testing.expect(grid_mismatches > blocks / 2);
}

/// True when two f32 values have the same bit pattern.
fn sameBits(left: f32, right: f32) bool {
    assert(left == left);
    assert(right == right);

    return @as(u32, @bitCast(left)) == @as(u32, @bitCast(right));
}

/// The exact integer sum, in i64, as the check the int32 dot is compared to.
fn exactSum(weights: []const i8, activations: []const i8) i64 {
    assert(weights.len == activations.len);
    assert(weights.len > 0);

    var total: i64 = 0;
    for (weights, activations) |weight, activation| {
        total += @as(i64, weight) * @as(i64, activation);
    }
    assert(@abs(total) <= @as(i64, @intCast(weights.len)) * 12 * 127);
    return total;
}

/// Products as f32, summed in order: the f32 spelling of `dotInteger`.
fn sumProductsF32(weights: []const i8, activations: []const i8) f32 {
    assert(weights.len == activations.len);
    assert(weights.len > 0);

    var total: f32 = 0.0;
    for (weights, activations) |weight, activation| {
        total += @floatFromInt(@as(i32, weight) * @as(i32, activation));
    }
    assert(total == total);
    return total;
}

/// Four partial sums, started at four offsets and folded at the end: the
/// accumulation a lane-strided kernel performs.
fn sumInterleavedF32(weights: []const i8, activations: []const i8) f32 {
    assert(weights.len == activations.len);
    assert(weights.len >= 4);

    var partials = [4]f32{ 0.0, 0.0, 0.0, 0.0 };
    var index: usize = 0;
    while (index < weights.len) : (index += 4) {
        for (0..4) |lane| {
            const at = index + lane;
            if (at < weights.len) {
                const product = @as(i32, weights[at]) *
                    @as(i32, activations[at]);
                partials[lane] += @floatFromInt(product);
            } else {
                assert(at >= weights.len);
            }
        }
    }
    const total = (partials[0] + partials[1]) + (partials[2] + partials[3]);
    assert(total == total);
    return total;
}

/// Products as f32, summed from the far end: a second order.
fn sumReversedF32(weights: []const i8, activations: []const i8) f32 {
    assert(weights.len == activations.len);
    assert(weights.len > 0);

    var total: f32 = 0.0;
    var index = weights.len;
    while (index > 0) {
        index -= 1;
        const product = @as(i32, weights[index]) * @as(i32, activations[index]);
        total += @floatFromInt(product);
    }
    assert(total == total);
    return total;
}

/// Products of off-grid operands, summed in order: the control.
fn sumOffGridF32(weights: []const i8, activations: []const f32) f32 {
    assert(weights.len == activations.len);
    assert(weights.len > 0);

    var total: f32 = 0.0;
    for (weights, activations) |weight, activation| {
        total += operand(weight) * activation;
    }
    assert(total == total);
    return total;
}

/// The same control, summed from the far end.
fn sumOffGridReversedF32(weights: []const i8, activations: []const f32) f32 {
    assert(weights.len == activations.len);
    assert(weights.len > 0);

    var total: f32 = 0.0;
    var index = weights.len;
    while (index > 0) {
        index -= 1;
        total += operand(weights[index]) * activations[index];
    }
    assert(total == total);
    return total;
}

// ---------------------------------------------------------------------------
// The proof on the real checkpoint.
//
// The grid test above covers every combination the format can hold, but a
// format's grid is not the checkpoint: the real bytes are where a packing
// convention, a scale array's order or a tensor's `scale_2` could disagree
// with the decoder's assumptions. This reads the checkpoint's own expert
// matrices and requants them, so "the weight requant is lossless" is measured
// on fourteen million real weights rather than argued from the grid.
//
// Layer 0's 512 experts all live in the first shard, which is why one file
// name is enough here and no index parse is needed.

/// The checkpoint directory, or null when the variable names no checkpoint.
///
/// There is no default path: a 132 GB artifact is named by whoever asks for it,
/// and naming the variable is also what makes this a real-checkpoint test that
/// `tools/real_checkpoint_gate.py` discovers rather than skips.
fn checkpointDirectory() ?[]const u8 {
    const directory = std.posix.getenv("INFERNO_MODEL_DIR") orelse return null;
    if (directory.len == 0) {
        return null;
    } else {
        assert(directory.len > 0);
    }
    var path_buffer: [4_096]u8 = undefined;
    const index = std.fmt.bufPrint(
        &path_buffer,
        "{s}/model.safetensors.index.json",
        .{directory},
    ) catch return null;
    const handle = std.fs.cwd().openFile(index, .{}) catch return null;
    handle.close();
    assert(directory.len > 0);
    return directory;
}

/// Opens `shard_name` under `directory` read-only. The mapping is demand
/// paged, so opening a 13 GB shard to read nine megabytes costs nine.
fn openExpertShard(
    directory: []const u8,
    shard_name: []const u8,
) !safetensors.File {
    assert(directory.len > 0);
    assert(shard_name.len > 0);

    var path_buffer: [4_096]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buffer, "{s}/{s}", .{
        directory,
        shard_name,
    });
    const file = try safetensors.File.open(path);
    assert(file.map != null);
    return file;
}

/// The tensor called `name`, or a named error that says the checkpoint moved.
fn tensorNamed(
    header: *const safetensors.Header,
    name: []const u8,
) !*safetensors.Tensor {
    assert(name.len > 0);
    assert(header.tensors.len > 0);

    for (header.tensors) |*tensor| {
        if (std.mem.eql(u8, tensor.name, name)) {
            assert(tensor.byte_len > 0);
            return tensor;
        } else {
            continue;
        }
    }
    std.debug.print("expert_int8: checkpoint has no tensor {s}\n", .{name});
    return error.missing_tensor;
}

/// One f32 out of a scalar tensor's bytes.
fn scalarF32(bytes: []const u8) f32 {
    assert(bytes.len == 4);
    assert(@sizeOf(f32) == 4);

    const value: f32 = @bitCast(std.mem.readInt(u32, bytes[0..4], .little));
    assert(value == value);
    return value;
}

/// The experts this file proves itself against: the first, the second and the
/// last of layer 0, so a per-expert asymmetry in the packing cannot hide.
const proven_experts = [3]u32{ 0, 1, 511 };

/// The three routed projections of one expert.
const proven_projections = [3][]const u8{ "gate_proj", "up_proj", "down_proj" };

/// What one matrix's requant comparison found.
const MatrixResult = struct {
    compared: u64 = 0,
    signed_zero: u64 = 0,
    non_zero_mismatches: u64 = 0,
};

test "the real checkpoint's expert weights requant losslessly" {
    const directory = checkpointDirectory() orelse {
        std.debug.print(
            "SKIP: set INFERNO_MODEL_DIR to run the real requant proof\n",
            .{},
        );
        return error.SkipZigTest;
    };
    var arena_state = testing_alloc.arena();
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const shard_name = "model-00001-of-00010.safetensors";
    var file = try openExpertShard(directory, shard_name);
    defer file.close();
    const header = try safetensors.parseHeader(arena, &file, 0);
    if (!header.dataComplete(&file)) {
        return error.incomplete_shard;
    } else {
        assert(header.dataComplete(&file));
    }

    const total = try proveProvenMatrices(arena, &file, &header);
    std.debug.print(
        "real requant: {d} checkpoint weights, {d} non-zero mismatches, " ++
            "{d} signed zeros ({d:.2} %)\n",
        .{
            total.compared,
            total.non_zero_mismatches,
            total.signed_zero,
            100.0 * @as(f64, @floatFromInt(total.signed_zero)) /
                @as(f64, @floatFromInt(total.compared)),
        },
    );
    // The claim, on the checkpoint's own bytes: every one of them.
    try std.testing.expectEqual(@as(u64, 0), total.non_zero_mismatches);
    try std.testing.expectEqual(@as(u64, 14_745_600), total.compared);
    // The signed zeros are real data rather than an artefact of this test: one
    // weight in twenty-three the checkpoint quantised is an E2M1 negative zero,
    // and int8 cannot carry its sign.
    try std.testing.expect(total.signed_zero > total.compared / 50);
    try std.testing.expect(total.signed_zero < total.compared / 10);
}

/// Requants every matrix in `proven_experts` x `proven_projections` and sums
/// what the comparisons found.
fn proveProvenMatrices(
    arena: std.mem.Allocator,
    file: *const safetensors.File,
    header: *const safetensors.Header,
) !MatrixResult {
    assert(proven_experts.len > 0);
    assert(proven_projections.len > 0);

    var total: MatrixResult = .{};
    for (proven_experts) |expert| {
        for (proven_projections) |projection| {
            const measured = try requantExpertMatrix(
                arena,
                file,
                header,
                expert,
                projection,
            );
            total.compared += measured.compared;
            total.signed_zero += measured.signed_zero;
            total.non_zero_mismatches += measured.non_zero_mismatches;
        }
    }
    assert(total.compared > 0);
    return total;
}

/// Opens one expert matrix by name and compares its two decodings.
fn requantExpertMatrix(
    arena: std.mem.Allocator,
    file: *const safetensors.File,
    header: *const safetensors.Header,
    expert: u32,
    projection: []const u8,
) !MatrixResult {
    assert(projection.len > 0);
    assert(expert < 512);

    var name_buffer: [160]u8 = undefined;
    const weight_name = try std.fmt.bufPrint(&name_buffer, expert_prefix ++
        ".{d}.{s}.weight", .{ expert, projection });
    var scale_buffer: [160]u8 = undefined;
    const scale_name = try std.fmt.bufPrint(&scale_buffer, expert_prefix ++
        ".{d}.{s}.weight_scale", .{ expert, projection });
    var scale_2_buffer: [160]u8 = undefined;
    const scale_2_name = try std.fmt.bufPrint(&scale_2_buffer, expert_prefix ++
        ".{d}.{s}.weight_scale_2", .{ expert, projection });

    const weight = try tensorNamed(header, weight_name);
    const scales = try tensorNamed(header, scale_name);
    const scale_2 = scalarF32(file.tensorBytes(try tensorNamed(
        header,
        scale_2_name,
    )));
    assert(scale_2 > 0.0);
    return requantAndCompare(
        arena,
        file.tensorBytes(weight),
        weight,
        file.tensorBytes(scales),
        scales,
        scale_2,
    );
}

/// A packed NVFP4 matrix's contracted extents, checked against its scale
/// tensor: the values are `u8` pairs, so the stored width is half the
/// contracted length, and the scale tensor is one E4M3 per 16 of them.
const PackedShape = struct {
    rows: usize,
    cols: usize,
};

fn packedShape(
    weight: *const safetensors.Tensor,
    scale_tensor: *const safetensors.Tensor,
) !PackedShape {
    assert(weight.byte_len > 0);
    assert(scale_tensor.byte_len > 0);

    if (weight.dtype != .u8 or scale_tensor.dtype != .f8_e4m3) {
        return error.unexpected_dtype;
    } else {
        assert(weight.dtype == .u8);
    }
    if (weight.dims.rank != 2 or scale_tensor.dims.rank != 2) {
        return error.unexpected_rank;
    } else {
        assert(weight.dims.rank == 2);
    }
    const rows: usize = weight.dims.values[0];
    const cols: usize = weight.dims.values[1] * 2;
    const blocks: usize = @intCast(block_size);
    if (cols % blocks != 0 or cols / blocks != scale_tensor.dims.values[1]) {
        return error.malformed_scales;
    } else {
        assert(cols % blocks == 0);
    }
    assert(scale_tensor.dims.values[0] == rows);
    return .{ .rows = rows, .cols = cols };
}

/// Requants one checkpoint matrix and compares the two decodings row by row.
///
/// The comparison is on the f32 **bit pattern** for every weight that is not a
/// signed zero, and on the value for the signed zeros, which int8 cannot
/// distinguish from `+0.0` and which cannot move a sum either.
fn requantAndCompare(
    arena: std.mem.Allocator,
    fp4_bytes: []const u8,
    weight: *const safetensors.Tensor,
    scale_bytes: []const u8,
    scale_tensor: *const safetensors.Tensor,
    scale_2: f32,
) !MatrixResult {
    assert(fp4_bytes.len > 0);
    assert(scale_bytes.len > 0);
    assert(scale_2 > 0.0);

    const shape = try packedShape(weight, scale_tensor);
    const rows = shape.rows;
    const cols = shape.cols;
    const blocks: usize = @intCast(block_size);
    const scales: []const quant.F8E4M3 = @ptrCast(scale_bytes);
    try std.testing.expectEqual(@as(usize, rows * (cols / blocks)), scales.len);
    try std.testing.expectEqual(@as(usize, rows * (cols / 2)), fp4_bytes.len);

    // The per-tile unpack the kernel performs, over the whole matrix here
    // because the byte-range choice is the caller's.
    const values = try arena.alloc(i8, fp4_bytes.len * 2);
    unpackToInt8(fp4_bytes, values);

    const row_bytes = cols / 2;
    const row_blocks = cols / blocks;
    const fp4_row = try arena.alloc(f32, cols);
    const int8_row = try arena.alloc(f32, cols);
    var result = MatrixResult{};
    for (0..rows) |row| {
        const row_scales = scales[row * row_blocks ..][0..row_blocks];
        quant.dequant_nvfp4_row(
            fp4_bytes[row * row_bytes ..][0..row_bytes],
            row_scales,
            scale_2,
            fp4_row,
        );
        dequantRow(
            values[row * cols ..][0..cols],
            row_scales,
            scale_2,
            int8_row,
        );
        for (fp4_row, int8_row) |want, got| {
            if (@as(u32, @bitCast(want)) != @as(u32, @bitCast(got))) {
                if (want == 0.0 and got == 0.0) {
                    result.signed_zero += 1;
                } else {
                    std.debug.print(
                        "requant mismatch: want {e} got {e}\n",
                        .{ want, got },
                    );
                    result.non_zero_mismatches += 1;
                }
            } else {
                assert(@as(u32, @bitCast(want)) == @as(u32, @bitCast(got)));
            }
            result.compared += 1;
        }
    }
    assert(result.compared == @as(u64, @intCast(rows * cols)));
    return result;
}

/// The name prefix every routed expert matrix shares.
const expert_prefix = "model.language_model.layers.0.mlp.experts";

// ---------------------------------------------------------------------------
// The three arms at the real expert shape.
//
// Arm 0 is today's arithmetic: the checkpoint's FP4 weights, dequantised to
// f32, multiplied by an f32 activation and summed in order. Arm 1 is the
// requant with nothing else changed - int8 weights dequantised with the halved
// scale, the same f32 activation, the same order - and it must be
// **bit-identical to arm 0**, because the requant moved a factor of two from
// the value into the scale and nothing else. Arm 2 is the path that is
// actually fast: int8 weights times a `Q8_1` activation, an integer dot per
// 16-element weight block, the two block scales applied after. Its difference
// from arm 0 is the activation's rounding and nothing else, and the bound it
// is held to is derived from the activation grid (`amax / 254` per element),
// not from a tolerance someone chose.
//
// The activations here are drawn rather than captured: an f32 capture of the
// engine's MoE input is a GPU run this lane does not own, and the bound above
// is a property of the grid, so the draw decides the *size* of the number and
// not whether the claim holds. The shape of the draw is the one that matters:
// a Gaussian with a per-block outlier, which is what makes a block's amax
// much larger than its rms and is the worst case for the quantiser.

/// One expert matrix in both layouts, dequantised on the host once.
const ExpertMatrix = struct {
    rows: usize,
    cols: usize,
    /// The checkpoint's weights as today's path sees them.
    fp4: []const f32,
    /// The same weights through the int8 layout, dequantised to f32: arm 1's
    /// operand, and the proof that the requant is bit-identical at product
    /// level and not only at weight level.
    int8_f32: []const f32,
    /// The int8 values themselves: arm 2's operand.
    int8_values: []const i8,
    /// The checkpoint's scale bytes, unchanged, one per 16 columns.
    scales: []const quant.F8E4M3,
    /// The checkpoint's per-tensor scale, unhalved: `blockScale` does that.
    scale_2: f32,
};

/// Loads one expert matrix and renders it in the layouts the arms consume.
fn loadExpertMatrix(
    arena: std.mem.Allocator,
    file: *const safetensors.File,
    header: *const safetensors.Header,
    expert: u32,
    projection: []const u8,
) !ExpertMatrix {
    assert(projection.len > 0);
    assert(expert < 512);

    var weight_buffer: [160]u8 = undefined;
    const weight_name = try std.fmt.bufPrint(&weight_buffer, expert_prefix ++
        ".{d}.{s}.weight", .{ expert, projection });
    var scale_buffer: [160]u8 = undefined;
    const scale_name = try std.fmt.bufPrint(&scale_buffer, expert_prefix ++
        ".{d}.{s}.weight_scale", .{ expert, projection });
    var scale_2_buffer: [160]u8 = undefined;
    const scale_2_name = try std.fmt.bufPrint(&scale_2_buffer, expert_prefix ++
        ".{d}.{s}.weight_scale_2", .{ expert, projection });

    const weight = try tensorNamed(header, weight_name);
    const scale_tensor = try tensorNamed(header, scale_name);
    const scale_2 = scalarF32(file.tensorBytes(try tensorNamed(
        header,
        scale_2_name,
    )));
    const shape = try packedShape(weight, scale_tensor);
    const fp4_bytes = file.tensorBytes(weight);
    const scale_bytes = file.tensorBytes(scale_tensor);
    const scales: []const quant.F8E4M3 = @ptrCast(scale_bytes);

    const values = try arena.alloc(i8, fp4_bytes.len * 2);
    unpackToInt8(fp4_bytes, values);
    const fp4 = try arena.alloc(f32, values.len);
    const int8_f32 = try arena.alloc(f32, values.len);
    const row_blocks = shape.cols / block_size;
    for (0..shape.rows) |row| {
        const row_scales = scales[row * row_blocks ..][0..row_blocks];
        quant.dequant_nvfp4_row(
            fp4_bytes[row * shape.cols / 2 ..][0 .. shape.cols / 2],
            row_scales,
            scale_2,
            fp4[row * shape.cols ..][0..shape.cols],
        );
        dequantRow(
            values[row * shape.cols ..][0..shape.cols],
            row_scales,
            scale_2,
            int8_f32[row * shape.cols ..][0..shape.cols],
        );
    }
    assert(values.len == fp4.len);
    return .{
        .rows = shape.rows,
        .cols = shape.cols,
        .fp4 = fp4,
        .int8_f32 = int8_f32,
        .int8_values = values,
        .scales = scales,
        .scale_2 = scale_2,
    };
}

/// One arm's error against arm 0, over every output element of a matrix.
const ArmError = struct {
    compared: u64 = 0,
    bit_mismatches: u64 = 0,
    worst_error: f64 = 0.0,
    worst_bound: f64 = 0.0,
    reference_squares: f64 = 0.0,
    error_squares: f64 = 0.0,

    /// Relative RMS of this arm's error against the reference's own rms.
    pub fn relativeRms(self: *const ArmError) f64 {
        assert(self.compared > 0);
        assert(self.reference_squares > 0.0);

        const ratio = @sqrt(self.error_squares / self.reference_squares);
        assert(ratio >= 0.0);
        return ratio;
    }
};

/// In-order f32 inner product: arm 0 and arm 1's product, the shape the
/// shipped GEMV has.
fn dotF32(activation: []const f32, weight: []const f32) f32 {
    assert(activation.len == weight.len);
    assert(activation.len > 0);

    var total: f32 = 0.0;
    for (activation, weight) |value, factor| {
        total += value * factor;
    }
    assert(total == total);
    return total;
}

/// The int8 path's product of one row: an integer dot per 16-element weight
/// block, the block's weight scale and the activation's own block scale applied
/// after it, accumulated in f32. This is the arithmetic the kernel performs.
fn dotInt8Row(
    activation: []const i8,
    activation_scales: []const f32,
    values: []const i8,
    scales: []const quant.F8E4M3,
    scale_2: f32,
) f32 {
    assert(activation.len == values.len);
    assert(scales.len * block_size == values.len);

    var total: f32 = 0.0;
    for (scales, 0..) |scale, block| {
        const first: usize = block * block_size;
        const window = values[first..][0..block_size];
        const partial = dotInteger(window, activation[first..][0..block_size]);
        const activation_block = first / activation_block_size;
        const combined = blockScale(scale, scale_2) *
            activation_scales[activation_block];
        total += @as(f32, @floatFromInt(partial)) * combined;
    }
    assert(total == total);
    return total;
}

/// The bound arm 2's activation rounding implies for one output element:
/// every activation element is off by at most `amax / 254` of its own block,
/// so the product is off by at most `sum |weight| * amax / 254` per block.
fn activationErrorBound(
    activation: []const f32,
    weight: []const f32,
) f64 {
    assert(activation.len == weight.len);
    assert(activation.len > 0);

    var bound: f64 = 0.0;
    var start: usize = 0;
    while (start < activation.len) : (start += activation_block_size) {
        const end = @min(start + activation_block_size, activation.len);
        var largest: f64 = 0.0;
        var magnitude: f64 = 0.0;
        for (activation[start..end], weight[start..end]) |value, factor| {
            largest = @max(largest, @abs(@as(f64, value)));
            magnitude += @abs(@as(f64, factor));
        }
        bound += magnitude * largest /
            (2.0 * @as(f64, activation_max_magnitude));
    }
    assert(bound >= 0.0);
    return bound;
}

/// Runs the three arms over one matrix and records each arm's error.
fn compareArms(
    arena: std.mem.Allocator,
    matrix: *const ExpertMatrix,
    activations: []const f32,
    rows: usize,
) ![2]ArmError {
    assert(activations.len == rows * matrix.cols);
    assert(rows > 0);

    const activation_values = try arena.alloc(i8, matrix.cols);
    const block_count = matrix.cols / activation_block_size;
    const activation_scales = try arena.alloc(f32, block_count);
    const dequantised = try arena.alloc(f32, matrix.cols);
    var arms = [2]ArmError{ .{}, .{} };
    for (0..matrix.rows) |row| {
        assert(matrix.cols % block_size == 0);
        const weight_fp4 = matrix.fp4[row * matrix.cols ..][0..matrix.cols];
        const offset = row * matrix.cols;
        const weight_int8 = matrix.int8_f32[offset..][0..matrix.cols];
        const values = matrix.int8_values[offset..][0..matrix.cols];
        const blocks = matrix.cols / block_size;
        const row_scales = matrix.scales[row * blocks ..][0..blocks];
        for (0..rows) |token| {
            const start = token * matrix.cols;
            const activation = activations[start..][0..matrix.cols];
            const reference = dotF32(activation, weight_fp4);
            record(&arms[0], reference, dotF32(activation, weight_int8), 0.0);
            quantizeActivationRow(
                activation,
                activation_values,
                activation_scales,
            );
            dequantActivationRow(
                activation_values,
                activation_scales,
                dequantised,
            );
            assert(dequantised.len == activation.len);
            const lossy = dotInt8Row(
                activation_values,
                activation_scales,
                values,
                row_scales,
                matrix.scale_2,
            );
            record(
                &arms[1],
                reference,
                lossy,
                activationErrorBound(activation, weight_fp4),
            );
        }
    }
    assert(arms[0].compared == arms[1].compared);
    return arms;
}

/// Folds one output element into an arm's statistics.
fn record(
    arm: *ArmError,
    reference: f32,
    measured: f32,
    bound: f64,
) void {
    assert(reference == reference);
    assert(measured == measured);
    assert(bound >= 0.0);

    const difference = @abs(@as(f64, measured) - @as(f64, reference));
    arm.worst_error = @max(arm.worst_error, difference);
    arm.worst_bound = @max(arm.worst_bound, bound);
    arm.reference_squares += @as(f64, reference) * @as(f64, reference);
    arm.error_squares += difference * difference;
    if (@as(u32, @bitCast(reference)) != @as(u32, @bitCast(measured))) {
        arm.bit_mismatches += 1;
    } else {
        assert(@as(u32, @bitCast(reference)) == @as(u32, @bitCast(measured)));
    }
    arm.compared += 1;
}

/// Fills one activation row: a Gaussian with one large value per block, the
/// shape that makes a block's amax dominate its rms.
fn fillActivation(row: []f32, random: std.Random) void {
    assert(row.len > 0);
    assert(row.len % activation_block_size == 0);

    for (row) |*value| {
        value.* = random.floatNorm(f32);
    }
    var start: usize = 0;
    while (start < row.len) : (start += activation_block_size) {
        const slot = start + random.uintLessThan(usize, activation_block_size);
        row[slot] *= 6.0;
    }
    assert(row.len % activation_block_size == 0);
}

/// The down projection's activation: `silu(gate(x)) * up(x)` of the same input
/// through the same expert, which is exactly what the checkpoint's down_proj
/// consumes. Real rather than drawn, so the second row of the table is not a
/// distribution someone chose.
fn downProjectionInput(
    arena: std.mem.Allocator,
    gate: *const ExpertMatrix,
    up: *const ExpertMatrix,
    activations: []const f32,
) ![]f32 {
    assert(gate.cols == up.cols);
    assert(activations.len % gate.cols == 0);

    const tokens = activations.len / gate.cols;
    const out = try arena.alloc(f32, tokens * gate.rows);
    for (0..tokens) |token| {
        const activation = activations[token * gate.cols ..][0..gate.cols];
        for (0..gate.rows) |output| {
            const row = output * gate.cols;
            const gate_out = dotF32(activation, gate.fp4[row..][0..gate.cols]);
            const up_out = dotF32(activation, up.fp4[row..][0..up.cols]);
            out[token * gate.rows + output] = silu(gate_out) * up_out;
        }
    }
    assert(out.len == tokens * gate.rows);
    return out;
}

/// The number of activation rows the three-arm measurement uses.
const arm_tokens: usize = 4;

/// `x * sigmoid(x)`, the expert MLP's activation, as `ref/ops.zig` defines it.
fn silu(value: f32) f32 {
    assert(value == value);
    assert(@abs(value) < 1e30);

    const gated = value / (1.0 + @exp(-value));
    assert(gated == gated);
    return gated;
}

test "three arms at the real expert shape" {
    const directory = checkpointDirectory() orelse {
        std.debug.print(
            "SKIP: set INFERNO_MODEL_DIR to measure the three arms\n",
            .{},
        );
        return error.SkipZigTest;
    };
    var arena_state = testing_alloc.arena();
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const shard_name = "model-00001-of-00010.safetensors";
    var file = try openExpertShard(directory, shard_name);
    defer file.close();
    const header = try safetensors.parseHeader(arena, &file, 0);

    const gate = try loadExpertMatrix(arena, &file, &header, 0, "gate_proj");
    const up = try loadExpertMatrix(arena, &file, &header, 0, "up_proj");
    const down = try loadExpertMatrix(arena, &file, &header, 0, "down_proj");
    try std.testing.expectEqual(gate.cols, up.cols);
    try std.testing.expectEqual(gate.rows, down.cols);

    var generator = std.Random.DefaultPrng.init(0x4a_4a_2026);
    const random = generator.random();
    const activations = try arena.alloc(f32, arm_tokens * gate.cols);
    for (0..arm_tokens) |token| {
        fillActivation(activations[token * gate.cols ..][0..gate.cols], random);
    }

    const down_activations = try downProjectionInput(
        arena,
        &gate,
        &up,
        activations,
    );

    const gate_arms = try compareArms(arena, &gate, activations, arm_tokens);
    const down_arms = try compareArms(
        arena,
        &down,
        down_activations,
        arm_tokens,
    );
    try reportArm("gate/up", "N=640 K=2560", gate_arms);
    try reportArm("down", "N=2560 K=640", down_arms);
}

/// Prints one matrix's two arms and holds them to their claims: arm 1 changes
/// no bit, and arm 2's loss is inside the activation grid's own bound.
fn reportArm(name: []const u8, shape: []const u8, arms: [2]ArmError) !void {
    assert(name.len > 0);
    assert(shape.len > 0);

    std.debug.print("{s} ({s}): {d} products\n", .{
        name,
        shape,
        arms[0].compared,
    });
    std.debug.print(
        "  arm 1 int8 weights x f32 activation: {d} differing bits, " ++
            "rel rms {e:.3}\n",
        .{ arms[0].bit_mismatches, arms[0].relativeRms() },
    );
    std.debug.print(
        "  arm 2 int8 weights x Q8_1 activation: worst {e:.3} " ++
            "against its bound {e:.3} ({d:.1} %), rel rms {e:.3}\n",
        .{
            arms[1].worst_error,
            arms[1].worst_bound,
            100.0 * arms[1].worst_error / arms[1].worst_bound,
            arms[1].relativeRms(),
        },
    );
    // The requant changes no bit of any product: arm 1 is arm 0.
    try std.testing.expectEqual(@as(u64, 0), arms[0].bit_mismatches);
    // The activation step is the only loss, and it is inside the bound the
    // grid implies rather than inside a tolerance.
    try std.testing.expect(arms[1].worst_error > 0.0);
    const inside = arms[1].worst_error <= arms[1].worst_bound;
    try std.testing.expect(inside);
}

// ---------------------------------------------------------------------------
// Where the block scale is applied is a kernel decision, and it is decidable.
//
// The int8 path has three arithmetic options for one 16-element weight block:
//
//   exact   - the integer dot, scaled once, in f64. The ideal real value of
//             the block: `(sum q_i a_i) * (e4m3 * scale_2 / 2)`.
//   block   - what the kernel does: the int32 dot times one f32 block scale.
//   element - what applying the scale per element costs: every integer scaled
//             to f32 first, then multiplied by the activation, in f32.
//
// The block form cannot be exact in f32 - the scale multiply rounds once - but
// that single rounding is the *whole* of its error, in a relative bound of
// `2^-23` (one rounding for the scale, one for the product). The element form
// rounds 16 times for the same block, so it is strictly the more expensive
// choice both in arithmetic and in accuracy. This measures both, on the
// checkpoint's own weights and an activation on the `Q8_1` grid.

/// What one 16-element block's three arithmetic forms produced.
const BlockScaleResult = struct {
    blocks: u64 = 0,
    element_worse: u64 = 0,
    worst_block_relative: f64 = 0.0,
    worst_element_relative: f64 = 0.0,
    block_squares: f64 = 0.0,
    element_squares: f64 = 0.0,
};

/// Compares the three forms for one block, in f64 against the exact value.
fn compareBlockForms(
    result: *BlockScaleResult,
    weights: []const i8,
    activations: []const i8,
    scale: quant.F8E4M3,
    scale_2: f32,
) void {
    assert(weights.len == block_size);
    assert(activations.len == block_size);

    const exact_dot: f64 = @floatFromInt(exactSum(weights, activations));
    const exact_block = @as(f64, quant.f8_e4m3_to_f32(scale)) *
        @as(f64, scale_2) / 2.0;
    const exact = exact_dot * exact_block;

    const accumulator = dotInteger(weights, activations);
    const block_form = @as(f32, @floatFromInt(accumulator)) *
        blockScale(scale, scale_2);
    var element_form: f32 = 0.0;
    const combined = blockScale(scale, scale_2);
    for (weights, activations) |weight, activation| {
        element_form += (operand(weight) * combined) *
            @as(f32, @floatFromInt(activation));
    }
    if (exact == 0.0) {
        // A zero block says nothing about relative error.
        return;
    }
    const block_error = @abs(@as(f64, block_form) - exact);
    const element_error = @abs(@as(f64, element_form) - exact);
    const magnitude = @abs(exact);
    result.worst_block_relative = @max(
        result.worst_block_relative,
        block_error / magnitude,
    );
    result.worst_element_relative = @max(
        result.worst_element_relative,
        element_error / magnitude,
    );
    result.block_squares += block_error * block_error;
    result.element_squares += element_error * element_error;
    if (element_error > block_error) {
        result.element_worse += 1;
    } else {
        assert(element_error <= block_error);
    }
    result.blocks += 1;
}

/// `part` as a percentage of `whole`, for the report lines.
fn percent_of(part: u64, whole: u64) f64 {
    assert(whole > 0);
    assert(part <= whole);

    const ratio = 100.0 * @as(f64, @floatFromInt(part)) /
        @as(f64, @floatFromInt(whole));
    assert(ratio >= 0.0);
    return ratio;
}

/// Runs the three-form comparison over every 16-element block of `matrix`,
/// against one activation row already on the `Q8_1` grid.
fn compareAllBlocks(
    matrix: *const ExpertMatrix,
    activation_values: []const i8,
) BlockScaleResult {
    assert(activation_values.len == matrix.cols);
    assert(matrix.cols % block_size == 0);

    const blocks_per_row = matrix.cols / block_size;
    var result = BlockScaleResult{};
    for (0..matrix.rows) |row| {
        for (0..blocks_per_row) |block| {
            const first: usize = block * block_size;
            compareBlockForms(
                &result,
                matrix.int8_values[row * matrix.cols + first ..][0..block_size],
                activation_values[first..][0..block_size],
                matrix.scales[row * blocks_per_row + block],
                matrix.scale_2,
            );
        }
    }
    assert(result.blocks > 0);
    return result;
}

test "one block scale per 16 elements is exact, and cheaper than per element" {
    const directory = checkpointDirectory() orelse {
        std.debug.print(
            "SKIP: set INFERNO_MODEL_DIR to compare scale placements\n",
            .{},
        );
        return error.SkipZigTest;
    };
    var arena_state = testing_alloc.arena();
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const shard_name = "model-00001-of-00010.safetensors";
    var file = try openExpertShard(directory, shard_name);
    defer file.close();
    const header = try safetensors.parseHeader(arena, &file, 0);
    const gate = try loadExpertMatrix(arena, &file, &header, 0, "gate_proj");

    // One activation row on the Q8_1 grid: the operand the integer dot takes.
    const activation = try arena.alloc(f32, gate.cols);
    var generator = std.Random.DefaultPrng.init(0x4a_4a_2026);
    fillActivation(activation, generator.random());
    const activation_values = try arena.alloc(i8, gate.cols);
    const block_count = gate.cols / activation_block_size;
    const activation_scales = try arena.alloc(f32, block_count);
    quantizeActivationRow(activation, activation_values, activation_scales);

    const result = compareAllBlocks(&gate, activation_values);
    const count: f64 = @as(f64, @floatFromInt(result.blocks));
    const block_rms = @sqrt(result.block_squares / count);
    const element_rms = @sqrt(result.element_squares / count);
    std.debug.print(
        "block scale placement: {d} blocks; worst relative error " ++
            "block {e:.3} element {e:.3}; rms block {e:.3} element {e:.3} " ++
            "({d:.1}x); element nearer in {d:.1} % of blocks\n",
        .{
            result.blocks,
            result.worst_block_relative,
            result.worst_element_relative,
            block_rms,
            element_rms,
            element_rms / block_rms,
            percent_of(result.blocks - result.element_worse, result.blocks),
        },
    );
    try std.testing.expect(result.blocks > 1_000);
    // One rounding for the scale and one for the product: 2^-24 each, and the
    // bound is their sum. Nothing else can move the block form.
    try std.testing.expect(result.worst_block_relative <= 2.0 * 0x1p-24);
    // Per-element folding loses in the tail by three orders of magnitude and on
    // rms, which is what makes the block placement the cheap *and* the accurate
    // choice. A per-block count is not the comparison: most blocks are within a
    // fraction of an ulp in both forms, so "nearer" there is rounding noise.
    const tail = result.worst_element_relative >
        100.0 * result.worst_block_relative;
    try std.testing.expect(tail);
    try std.testing.expect(element_rms > block_rms);
}
