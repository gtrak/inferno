//! The NVFP4 block quantiser, as the format defines it (I-077).
//!
//! Three numbers decide an NVFP4 block, and confusing any two of them is the
//! defect class this file exists to catch:
//!
//! * **6** is the largest magnitude the 4-bit code carries (`e2m1`: 0, 0.5, 1,
//!   1.5, 2, 3, 4, 6), so a block's scale is `amax / 6` and its largest element
//!   lands exactly on the top grid point.
//! * **448** is the largest magnitude the *scale* is written into (`e4m3`, no
//!   infinity), so it is where the scale saturates and nothing else.
//! * **16** is how many contracted elements share one scale (`scale_vec::4X`
//!   on a 64-deep k tile reads four of them).
//!
//! The arithmetic here is written to be independent of every other spelling in
//! the tree: the scale code is found by scanning the format's own code table
//! for the nearest magnitude, not by bit surgery, and the value code by a scan
//! of the grid. `kernels/gemm.zig`'s `quantizeWeightRow` - the host twin of the
//! recipe `quantize_activations_nvfp4` and `moe_quantize_gathered` run on the
//! device - is compared against this block for block.
//!
//! The round-trip error a correct block leaves is a property of the format, not
//! of an implementation: see `a correctly scaled block round-trips at the e2m1
//! floor`, which measures it and, as the control, measures the same battery
//! with 448 in place of 6.

const std = @import("std");

const assert = std.debug.assert;

/// Contracted elements sharing one block scale.
pub const block_size: usize = 16;

/// Largest magnitude `e2m1` carries, and the divisor a block scale takes:
/// `scale = amax / 6`. This is the value grid's own maximum, not the scale's.
pub const value_max_magnitude: f32 = 6.0;

/// Largest magnitude `e4m3` carries: the scale's saturation point.
pub const scale_max_magnitude: f32 = 448.0;

/// The `e2m1` magnitude grid, indexed by the low three bits of a code.
pub const value_grid = [8]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };

/// Every finite `e4m3` magnitude, ascending, exactly as the format decodes it.
/// `0x7f`/`0xff` are the only NaN codes and are excluded.
const scale_codes = blk: {
    var table: [128]f32 = undefined;
    for (0..128) |magnitude_code| {
        const exponent: u32 = @as(u32, @intCast(magnitude_code)) >> 3;
        const mantissa: u32 = @as(u32, @intCast(magnitude_code)) & 0x7;
        if (exponent == 0) {
            // Subnormal: mantissa * 2^-9.
            const steps: f32 = @floatFromInt(mantissa);
            table[magnitude_code] = steps * 0x1p-9;
        } else {
            // Normal: (1 + mantissa / 8) * 2^(exponent - 7) is the f32 with
            // that value's own mantissa and an exponent biased the f32 way.
            const biased: u32 = exponent + 127 - 7;
            table[magnitude_code] = @bitCast((biased << 23) | (mantissa << 20));
        }
    }
    break :blk table;
};

/// One quantised block: its `e4m3` scale byte and its 16 `e2m1` codes.
pub const Block = struct {
    scale_byte: u8,
    codes: [block_size]u8,
};

/// The error one quantised block leaves, both relative to the block itself.
pub const BlockError = struct {
    /// `rms(dequantised - original) / rms(original)`.
    rms: f64,
    /// `max|dequantised - original| / max|original|`.
    max: f64,
};

/// Decodes one `e4m3` byte. `0x7f`/`0xff` decode to NaN, as they do on the
/// device (`__NV_E4M3` has no infinity, so its top mantissa is NaN).
pub fn decodeScale(byte: u8) f32 {
    assert(scale_codes.len == 128);

    const magnitude = scale_codes[byte & 0x7f];
    if ((byte & 0x7f) == 0x7f) {
        return std.math.nan(f32);
    } else {
        assert(magnitude <= scale_max_magnitude);
    }
    return if (byte & 0x80 != 0) -magnitude else magnitude;
}

/// Round-to-nearest-even `e4m3` encoding of a non-negative magnitude, by a scan
/// of the format's own code table. Ties go to the code whose mantissa is even,
/// which is what `__NV_SATFINITE` does.
fn encodeScaleMagnitude(magnitude: f32) u8 {
    assert(magnitude >= 0.0);
    assert(scale_codes.len == 128);

    if (magnitude >= scale_max_magnitude) {
        return 0x7e;
    }
    var best: usize = 0;
    var best_gap: f32 = @abs(scale_codes[0] - magnitude);
    for (1..128) |code| {
        const gap = @abs(scale_codes[code] - magnitude);
        if (gap < best_gap or (gap == best_gap and code % 2 == 0)) {
            best = code;
            best_gap = gap;
        }
    }
    assert(best < 0x7f);
    return @intCast(best);
}

/// Encodes one scale as `e4m3`, keeping the sign bit.
pub fn encodeScale(value: f32) u8 {
    assert(value == value);

    const sign: u8 = if (value < 0.0) 0x80 else 0x00;
    return sign | encodeScaleMagnitude(@abs(value));
}

/// Round-to-nearest `e2m1` encoding. A value exactly between two grid points
/// rounds away from zero, which is the midpoint rule `e2m1_encode` in
/// `kernels/moe.cu` writes out as its threshold ladder.
pub fn encodeValue(value: f32) u8 {
    assert(value == value);
    assert(value_grid.len == 8);

    const magnitude = @abs(value);
    var magnitude_code: usize = 0;
    var best_gap: f32 = magnitude - value_grid[0];
    for (1..8) |code| {
        const gap = @abs(magnitude - value_grid[code]);
        // `<=`: an exact midpoint takes the larger magnitude, which is the
        // ladder `e2m1_encode` in `kernels/moe.cu` writes out (`>= 0.25`,
        // `>= 0.75`, ...).
        if (gap <= best_gap) {
            magnitude_code = code;
            best_gap = gap;
        }
    }
    assert(magnitude_code < 8);
    const code: u8 = @intCast(magnitude_code);
    return if (value < 0.0) code | 8 else code;
}

/// Decodes one `e2m1` code: bit 3 is the sign, bits 0..2 the magnitude.
pub fn decodeValue(code: u8) f32 {
    assert(code < 16);

    const magnitude = value_grid[code & 7];
    assert(@abs(magnitude) <= value_max_magnitude);
    return if (code & 8 != 0) -magnitude else magnitude;
}

/// Quantises one 16-element block: `amax / divisor` as an `e4m3` scale, then
/// each element against the scale's **stored** value, so a reader that
/// dequantises with the stored byte gets back what was quantised.
///
/// `divisor` is a parameter so the 448-in-place-of-6 confusion can be measured
/// rather than asserted by omission; every caller passes `value_max_magnitude`.
pub fn quantize(values: []const f32, divisor: f32) Block {
    assert(values.len == block_size);
    assert(divisor > 0.0);

    var largest: f32 = 0.0;
    for (values) |value| {
        assert(value == value);
        largest = @max(largest, @abs(value));
    }
    const requested = if (largest > 0.0) largest / divisor else 1.0;
    const scale_byte = encodeScale(requested);
    const stored = decodeScale(scale_byte);
    assert(stored > 0.0);

    var block: Block = .{ .scale_byte = scale_byte, .codes = undefined };
    for (values, 0..) |value, offset| {
        block.codes[offset] = encodeValue(value / stored);
    }
    return block;
}

/// Dequantises one block back to f32.
pub fn dequantize(block: Block) [block_size]f32 {
    assert(block_size > 0);

    const scale = decodeScale(block.scale_byte);
    var values: [block_size]f32 = undefined;
    for (&values, block.codes) |*value, code| {
        value.* = decodeValue(code) * scale;
    }
    return values;
}

/// The error one block leaves against the values it was made from.
pub fn blockError(values: []const f32, block: Block) BlockError {
    assert(values.len == block_size);

    const restored = dequantize(block);
    var squared: f64 = 0.0;
    var magnitude_original: f64 = 0.0;
    var magnitude_error: f64 = 0.0;
    for (values, restored) |original, quantised| {
        const difference = @abs(@as(f64, quantised) - @as(f64, original));
        squared += difference * difference;
        magnitude_original = @max(magnitude_original, @abs(@as(f64, original)));
        magnitude_error = @max(magnitude_error, difference);
    }
    const row_rms = std.math.sqrt(squared / @as(f64, block_size));
    var signal: f64 = 0.0;
    for (values) |original| {
        const value = @as(f64, original);
        signal += value * value;
    }
    signal = std.math.sqrt(signal / @as(f64, block_size));
    return .{
        .rms = if (signal > 0.0) row_rms / signal else 0.0,
        .max = if (magnitude_original > 0.0) magnitude_error / magnitude_original else 0.0,
    };
}

test "the block is sixteen elements on the e2m1 grid under an e4m3 scale" {
    // The three numbers, each pinned to the one place it belongs.
    try std.testing.expectEqual(@as(usize, 16), block_size);
    try std.testing.expectEqual(@as(f32, 6.0), value_max_magnitude);
    try std.testing.expectEqual(@as(f32, 448.0), scale_max_magnitude);
    try std.testing.expectEqual(@as(f32, 6.0), value_grid[7]);

    // The value grid, mirrored on both signs, and nothing outside it.
    for (value_grid, 0..) |magnitude, code| {
        try std.testing.expectEqual(magnitude, decodeValue(@intCast(code)));
        try std.testing.expectEqual(-magnitude, decodeValue(@intCast(code | 8)));
        try std.testing.expectEqual(@as(u8, @intCast(code)), encodeValue(magnitude));
        if (code != 0) {
            // Every non-zero magnitude keeps its sign bit; -0.0 encodes as +0,
            // which is the one code the grid does not need to distinguish.
            try std.testing.expectEqual(@as(u8, @intCast(code | 8)), encodeValue(-magnitude));
        } else {
            try std.testing.expectEqual(@as(u8, 0), encodeValue(-0.0));
        }
    }
    // The midpoint rule: exactly half a step rounds up in magnitude.
    try std.testing.expectEqual(@as(u8, 1), encodeValue(0.25));
    try std.testing.expectEqual(@as(u8, 2), encodeValue(0.75));
    try std.testing.expectEqual(@as(u8, 3), encodeValue(1.25));
    try std.testing.expectEqual(@as(u8, 4), encodeValue(1.75));
    try std.testing.expectEqual(@as(u8, 5), encodeValue(2.5));
    try std.testing.expectEqual(@as(u8, 6), encodeValue(3.5));
    try std.testing.expectEqual(@as(u8, 7), encodeValue(5.0));
    try std.testing.expectEqual(@as(u8, 0), encodeValue(0.2499));

    // The scale's own ceiling is 448, and the scale saturates rather than
    // producing an infinity: e4m3 has no infinity code.
    try std.testing.expectEqual(@as(f32, 448.0), decodeScale(0x7e));
    try std.testing.expectEqual(@as(u8, 0x7e), encodeScale(448.0));
    try std.testing.expectEqual(@as(u8, 0x7e), encodeScale(9_000.0));
    try std.testing.expect(std.math.isNan(decodeScale(0x7f)));
    try std.testing.expect(std.math.isNan(decodeScale(0xff)));
}

test "the scale is e4m3 written round to nearest even, and every byte survives" {
    // No code is skipped and no magnitude moves: every finite byte decodes and
    // re-encodes to itself, which is the property a quantiser needs to be
    // idempotent on the scale side.
    for (0..128) |code| {
        const byte: u8 = @intCast(code);
        if (code == 0x7f) {
            continue;
        } else {
            assert(code < 0x7f);
        }
        const magnitude = decodeScale(byte);
        try std.testing.expectEqual(byte, encodeScale(magnitude));
        if (byte != 0) {
            try std.testing.expectEqual(byte | 0x80, encodeScale(-magnitude));
        } else {
            try std.testing.expectEqual(@as(u8, 0), encodeScale(-0.0));
        }
    }
    // Round to nearest: below a midpoint the smaller code, above it the larger.
    const one = decodeScale(0x38); // 1.0
    const next = decodeScale(0x39); // 1.125
    try std.testing.expectEqual(@as(u8, 0x38), encodeScale(one + 0.5 * (next - one) - 1e-4));
    // The exact midpoint rounds to the even mantissa: 0x38's mantissa is 0.
    try std.testing.expectEqual(@as(u8, 0x38), encodeScale(one + 0.5 * (next - one)));
    // ... and 0x39 -> 0x3a is a midpoint whose neighbours are both odd mantissas,
    // which cannot be, so 0x39 resolves to whichever of its neighbours is even.
    const two: f32 = decodeScale(0x39);
    const three: f32 = decodeScale(0x3a);
    try std.testing.expectEqual(@as(u8, 0x3a), encodeScale(two + 0.5 * (three - two)));
    // Subnormals are reachable and stay inside the format.
    try std.testing.expectEqual(@as(f32, 0x1p-9), decodeScale(0x01));
    try std.testing.expectEqual(@as(u8, 0x01), encodeScale(0x1p-9));
}

test "a correctly scaled block round-trips at the e2m1 floor" {
    var generator = std.Random.DefaultPrng.init(0x1_077_2026);
    const random = generator.random();

    // Four block shapes, because the floor is a property of the grid and the
    // data only moves it: a plain normal block, a heavy-tailed one (the shape
    // an MLP activation actually has), a uniform one, and one with a single
    // outlier that eats the scale.
    const reports = [_]struct {
        name: []const u8,
        kind: Kind,
        floor: f64,
        ceiling: f64,
    }{
        .{ .name = "normal", .kind = .normal, .floor = 0.05, .ceiling = 0.15 },
        .{ .name = "heavy", .kind = .heavy, .floor = 0.05, .ceiling = 0.15 },
        .{ .name = "uniform", .kind = .uniform, .floor = 0.05, .ceiling = 0.15 },
        // A block whose amax is one outlier. It reads the same band because
        // this metric is normalised by the block's own rms, which the outlier
        // dominates - the fifteen elements it crushes are invisible here and
        // visible in `max`, which is why both numbers are printed.
        .{ .name = "outlier", .kind = .outlier, .floor = 0.05, .ceiling = 0.15 },
    };
    var worst: f64 = 0.0;
    for (reports) |report| {
        var values: [block_size]f32 = undefined;
        var rms_total: f64 = 0.0;
        var max_total: f64 = 0.0;
        const blocks: usize = 4096;
        for (0..blocks) |_| {
            fillBlock(&values, random, report.kind);
            const measured = blockError(&values, quantize(&values, value_max_magnitude));
            rms_total += measured.rms;
            max_total += measured.max;
        }
        const rms = rms_total / @as(f64, blocks);
        const max = max_total / @as(f64, blocks);
        worst = @max(worst, rms);

        // The control: the same battery with 448 where 6 belongs. It is not a
        // near-miss - the block is destroyed - which is what makes the divisor
        // an observable rather than an assumption.
        var confused_rms: f64 = 0.0;
        for (0..blocks) |_| {
            fillBlock(&values, random, report.kind);
            const block = quantize(&values, scale_max_magnitude);
            confused_rms += blockError(&values, block).rms;
        }
        confused_rms /= @as(f64, blocks);
        std.debug.print(
            "  I-077 round trip {s:<7}: rms {e:.3} of the block's rms, " ++
                "max {e:.3} of its max; with 448 in place of 6: rms {e:.3}\n",
            .{ report.name, rms, max, confused_rms },
        );
        // A correct block lands in the format's own band: e2m1 over 16
        // elements with an `amax/6` scale is worth about a tenth of the block,
        // not a hundredth, and a scale wrong by 448/6=74.7x is worth all of it.
        try std.testing.expect(rms > report.floor);
        try std.testing.expect(rms < report.ceiling);
        try std.testing.expect(confused_rms > 0.90);
    }
    assert(worst < 0.20);
}

/// The block shapes the round-trip battery draws from.
const Kind = enum { normal, heavy, uniform, outlier };

/// Fills one block from a distribution.
fn fillBlock(values: *[block_size]f32, random: std.Random, kind: Kind) void {
    assert(values.len == block_size);

    const row_scale: f32 = 1.0 + 0.5 * random.float(f32);
    for (values) |*value| {
        const draw: f32 = switch (kind) {
            .normal => gaussian(random),
            .heavy => gaussian(random) * (0.3 + 2.7 * random.float(f32)),
            .uniform => 2.0 * random.float(f32) - 1.0,
            .outlier => 0.15 * gaussian(random),
        };
        value.* = draw * row_scale;
    }
    if (kind == .outlier) {
        values[random.uintLessThan(usize, block_size)] = 6.0 * row_scale;
    }
}

/// One standard normal draw, Box-Muller over two uniforms.
fn gaussian(random: std.Random) f32 {
    var first: f32 = random.float(f32);
    if (first <= 0.0) {
        first = 0x1p-24;
    }
    const second = random.float(f32);
    const radius = std.math.sqrt(-2.0 * @log(first));
    return radius * @cos(2.0 * std.math.pi * second);
}
