//! Repacking the checkpoint's NVFP4 weights into tensor-core fragment order.
//!
//! The checkpoint stores a matrix as `[N, K/2]` packed nibbles (low nibble
//! first, i.e. ModelOpt's order along the contracted dimension) plus one E4M3
//! scale per 16 weights as `[N, K/16]`. The block-scaled MMA on sm_120a wants
//! something else entirely: every lane holds two 32-bit words of 16 nibbles
//! and one 32-bit word of four scales, and the mapping from (lane, word) to
//! (n, k) is fixed by `SFBLayout` in `.agents/design/mma-sm120-nvfp4.md`.
//!
//! Repacking here, once at load, is what lets the hot loop in `gemm.cu` be pure
//! `ld.shared` + `OMMA.SF`: no shuffles and no nibble surgery per k step. The
//! mapping below is the single definition of that order. `unpackWeights` is its
//! inverse, used by the tests to prove the repack is a permutation and that the
//! dequantised values are unchanged bit for bit; the GPU is checked separately
//! against the f32 oracle in `core/src/kernels/gemm.zig`.

const std = @import("std");

const quant = @import("quant.zig");

const assert = std.debug.assert;

/// Contraction depth of one block-scaled FP4 MMA.
pub const k_tile: u32 = 64;

/// Columns one block-scaled FP4 MMA covers.
pub const n_tile: u32 = 8;

/// Lanes in a warp, i.e. the MMA's thread count.
pub const warp_size: u32 = 32;

/// Words per lane of the B operand: 16 nibbles.
pub const b_words_per_lane: u32 = 2;

/// Words per lane of the A operand: 32 nibbles.
pub const a_words_per_lane: u32 = 4;

/// Weights sharing one E4M3 scale.
pub const block_size: u32 = quant.nvfp4_block_size;

/// Scale words one B tile needs: one per column of the tile.
pub const b_scale_words_per_tile: u32 = n_tile;

/// Scale words one A tile needs: one per lane.
pub const a_scale_words_per_tile: u32 = warp_size;

/// Bytes one E4M3 scale word carries.
const scale_bytes_per_word: u32 = 4;

/// Size of the repacked weight tensor in 32-bit words, for `[N, K]`.
pub fn weightFragmentWords(n: u32, k: u32) u64 {
    assert(k > 0 and k % k_tile == 0);
    assert(n > 0 and n % n_tile == 0);

    const tiles: u64 = @as(u64, k / k_tile) * @as(u64, n / n_tile);
    assert(tiles > 0);
    return tiles * warp_size * b_words_per_lane;
}

/// Size of the repacked weight scales in 32-bit words, for `[N, K]`.
pub fn weightScaleWords(n: u32, k: u32) u64 {
    assert(k > 0 and k % k_tile == 0);
    assert(block_size == 16);

    const tiles: u64 = @as(u64, k / k_tile) * @as(u64, n / n_tile);
    assert(tiles > 0);
    return tiles * b_scale_words_per_tile;
}

/// Size of the quantised activation tensor in 32-bit words, for `[M, K]` with
/// `M` already padded to a whole number of 16-row tiles.
pub fn activationFragmentWords(m: u32, k: u32) u64 {
    assert(m > 0 and m % 16 == 0);
    assert(k > 0 and k % k_tile == 0);

    const tiles: u64 = @as(u64, m / 16) * @as(u64, k / k_tile);
    assert(tiles > 0);
    return tiles * warp_size * a_words_per_lane;
}

/// Size of the activation scales in 32-bit words, for `[M, K]` with padded `M`.
pub fn activationScaleWords(m: u32, k: u32) u64 {
    assert(m > 0 and m % 16 == 0);
    assert(k > 0 and k % k_tile == 0);

    const tiles: u64 = @as(u64, m / 16) * @as(u64, k / k_tile);
    assert(tiles > 0);
    return tiles * a_scale_words_per_tile;
}

/// Reads four consecutive bytes as one word: byte b carries the numbers of
/// k, k+1 packed low nibble first, which is the order the MMA reads.
fn readWord(bytes: []const u8, offset: usize) u32 {
    assert(bytes.len >= offset + 4);
    assert(offset + 4 <= bytes.len);

    return @as(u32, bytes[offset]) |
        (@as(u32, bytes[offset + 1]) << 8) |
        (@as(u32, bytes[offset + 2]) << 16) |
        (@as(u32, bytes[offset + 3]) << 24);
}

/// Writes one word back as four consecutive bytes.
fn writeWord(bytes: []u8, offset: usize, word: u32) void {
    assert(bytes.len >= offset + 4);
    assert(offset + 4 <= bytes.len);

    bytes[offset] = @truncate(word);
    bytes[offset + 1] = @truncate(word >> 8);
    bytes[offset + 2] = @truncate(word >> 16);
    bytes[offset + 3] = @truncate(word >> 24);
}

/// Repacks row-major NVFP4 weights into fragment order.
///
/// `packed` is `[N, K/2]`, `scales` is `[N, K/16]`; `fragment` and
/// `fragment_scales` must be exactly the sizes `weightFragmentWords` and
/// `weightScaleWords` report.
pub fn packWeights(
    packed_weights: []const u8,
    scales: []const u8,
    n: u32,
    k: u32,
    fragment: []u32,
    fragment_scales: []u32,
) void {
    assert(packed_weights.len == @as(usize, n) * k / 2);
    assert(scales.len == @as(usize, n) * k / block_size);
    assert(fragment.len == weightFragmentWords(n, k));
    assert(fragment_scales.len == weightScaleWords(n, k));

    const n_tiles = n / n_tile;
    const k_tiles = k / k_tile;
    for (0..k_tiles) |k_tile_index| {
        for (0..n_tiles) |n_tile_index| {
            const tile: usize = @intCast(k_tile_index * n_tiles + n_tile_index);
            packWeightTile(
                packed_weights,
                scales,
                k,
                n,
                tile,
                n_tile_index,
                k_tile_index,
                fragment,
                fragment_scales,
            );
        }
    }
    assert(fragment.len == weightFragmentWords(n, k));
}

/// Repacks the 8 columns and 64 contraction steps of one B tile.
fn packWeightTile(
    packed_weights: []const u8,
    scales: []const u8,
    k: u32,
    n: u32,
    tile: usize,
    n_tile_index: usize,
    k_tile_index: usize,
    fragment: []u32,
    fragment_scales: []u32,
) void {
    assert(tile < fragment.len / (warp_size * b_words_per_lane));
    assert(n_tile_index < n / n_tile);

    const word_base = tile * warp_size * b_words_per_lane;
    var lane: usize = 0;
    while (lane < warp_size) : (lane += 1) {
        const column = n_tile_index * n_tile + lane / 4;
        const quad = lane % 4;
        var word: usize = 0;
        while (word < b_words_per_lane) : (word += 1) {
            // The lane's word `r` covers k = k_tile * 64 + 8 * quad + 32 * r.
            const k_start = k_tile_index * k_tile + 8 * quad + 32 * word;
            const source = column * (k / 2) + k_start / 2;
            fragment[word_base + lane * b_words_per_lane + word] =
                readWord(packed_weights, source);
        }
    }

    const scale_base = tile * b_scale_words_per_tile;
    var column_local: usize = 0;
    while (column_local < b_scale_words_per_tile) : (column_local += 1) {
        const column = n_tile_index * n_tile + column_local;
        const source = column * (k / block_size) +
            k_tile_index * (k_tile / block_size);
        fragment_scales[scale_base + column_local] = readWord(scales, source);
    }
    assert(scale_base + b_scale_words_per_tile <= fragment_scales.len);
}

/// Inverse of `packWeights`: rebuilds the checkpoint layout from fragments.
pub fn unpackWeights(
    fragment: []const u32,
    fragment_scales: []const u32,
    n: u32,
    k: u32,
    packed_weights: []u8,
    scales: []u8,
) void {
    assert(fragment.len == weightFragmentWords(n, k));
    assert(fragment_scales.len == weightScaleWords(n, k));
    assert(packed_weights.len == @as(usize, n) * k / 2);
    assert(scales.len == @as(usize, n) * k / block_size);

    const n_tiles = n / n_tile;
    const k_tiles = k / k_tile;
    for (0..k_tiles) |k_tile_index| {
        for (0..n_tiles) |n_tile_index| {
            const tile: usize = @intCast(k_tile_index * n_tiles + n_tile_index);
            unpackWeightTile(
                fragment,
                fragment_scales,
                k,
                n,
                tile,
                n_tile_index,
                k_tile_index,
                packed_weights,
                scales,
            );
        }
    }
    assert(packed_weights.len == @as(usize, n) * k / 2);
}

/// Inverse of `packWeightTile`.
fn unpackWeightTile(
    fragment: []const u32,
    fragment_scales: []const u32,
    k: u32,
    n: u32,
    tile: usize,
    n_tile_index: usize,
    k_tile_index: usize,
    packed_weights: []u8,
    scales: []u8,
) void {
    assert(tile * warp_size * b_words_per_lane < fragment.len);
    assert(n_tile_index < n / n_tile);

    const word_base = tile * warp_size * b_words_per_lane;
    var lane: usize = 0;
    while (lane < warp_size) : (lane += 1) {
        const column = n_tile_index * n_tile + lane / 4;
        const quad = lane % 4;
        var word: usize = 0;
        while (word < b_words_per_lane) : (word += 1) {
            const k_start = k_tile_index * k_tile + 8 * quad + 32 * word;
            const destination = column * (k / 2) + k_start / 2;
            const word_index = word_base + lane * b_words_per_lane + word;
            writeWord(packed_weights, destination, fragment[word_index]);
        }
    }

    const scale_base = tile * b_scale_words_per_tile;
    var column_local: usize = 0;
    while (column_local < b_scale_words_per_tile) : (column_local += 1) {
        const column = n_tile_index * n_tile + column_local;
        const destination = column * (k / block_size) +
            k_tile_index * (k_tile / block_size);
        const scale_word = fragment_scales[scale_base + column_local];
        writeWord(scales, destination, scale_word);
    }
    assert(scale_base + b_scale_words_per_tile <= fragment_scales.len);
}

/// Sizes of the four buffers one `[N, K]` weight matrix needs, in bytes.
pub const WeightBuffers = struct {
    packed_bytes: u64,
    scale_bytes: u64,
    fragment_bytes: u64,
    fragment_scale_bytes: u64,
};

/// Buffer sizes for a `[N, K]` weight matrix.
pub fn weightBuffers(n: u32, k: u32) WeightBuffers {
    assert(k % k_tile == 0);
    assert(n % n_tile == 0);

    return .{
        .packed_bytes = @as(u64, n) * k / 2,
        .scale_bytes = @as(u64, n) * k / block_size,
        .fragment_bytes = weightFragmentWords(n, k) * 4,
        .fragment_scale_bytes = weightScaleWords(n, k) * 4,
    };
}

/// Geometry of the in-place B stage: the checkpoint's packed bytes for one
/// 64-column block and one 64-deep k step, which is exactly the fragment image
/// `moe_grouped_gemm` stages for that block.
///
/// `packWeightTile` above is a permutation *inside* this window - eight
/// columns' 32-byte k-segments permuted among the 512 words - so a kernel can
/// copy the packed bytes into shared memory unchanged and pay for the
/// permutation in its two `ld.shared` addresses instead of in a repack.
/// `core/src/kernels/moe.cu`'s `prefetch_b` is the device-side spelling of the
/// two functions below, and the tests at the end of this file are what hold the
/// two spellings together.
pub const InPlaceStage = struct {
    /// MMA n tiles one stage covers: 64 output columns.
    pub const n_tiles: u32 = 8;

    /// Columns one stage covers.
    pub const columns: u32 = n_tiles * n_tile;

    /// Packed bytes one column contributes: one k tile of 64 nibbles.
    pub const column_bytes: u32 = k_tile / 2;

    /// 16 B chunks one stage copies, two per column.
    pub const chunks: u32 = columns * column_bytes / 16;

    /// B words one stage holds.
    pub const words: u32 = columns * column_bytes / 4;

    /// B words one half holds: the low (or the high) 16 B of every column,
    /// laid out column-major so that a lane's word is `half * half_words +
    /// n_tile * warp_size + lane`.
    pub const half_words: u32 = words / 2;

    /// Scale words one stage holds, one per column.
    pub const scale_words: u32 = columns;
};

/// B word of the stage one 16 B chunk of the packed bytes lands in.
///
/// Chunk `2c` is column `c`'s low 16 bytes (the four words `q = 0..3, r = 0`)
/// and chunk `2c + 1` its high 16 (the same q at `r = 1`), so a chunk's four
/// words are contiguous on both sides.
pub fn inPlaceChunkWord(chunk: u32) u32 {
    assert(chunk < InPlaceStage.chunks);
    assert(InPlaceStage.chunks == InPlaceStage.columns * 2);

    const column = chunk / 2;
    const half = chunk % 2;
    assert(column < InPlaceStage.columns);
    assert((half + 1) * InPlaceStage.half_words <= InPlaceStage.words);
    return half * InPlaceStage.half_words + column * b_words_per_lane * 2;
}

/// Packed byte offset of the same 16 B chunk, inside a `[N, K/2]` matrix whose
/// columns start at `n_first` (a multiple of the stage's 64).
pub fn inPlaceChunkSource(k: u32, n_first: u32, k_tile_index: u32, chunk: u32) u32 {
    assert(chunk < InPlaceStage.chunks);
    assert(k > 0 and k % 32 == 0);
    assert(k_tile_index * InPlaceStage.column_bytes < k / 2);
    assert(n_first % InPlaceStage.columns == 0);

    const column = n_first + chunk / 2;
    const half = chunk % 2;
    assert(half * 16 + 16 <= InPlaceStage.column_bytes);
    return column * (k / 2) + k_tile_index * InPlaceStage.column_bytes + half * 16;
}

/// B word the MMA reads for `(n_tile, word)` of the stage, on `lane`: the
/// index expression `packWeightTile` writes the same value to, reached through
/// the stage instead of through the repack.
pub fn inPlaceOperandWord(n_tile_index: u32, word: u32, lane: u32) u32 {
    assert(n_tile_index < InPlaceStage.n_tiles);
    assert(word < b_words_per_lane);
    assert(lane < warp_size);

    return word * InPlaceStage.half_words + n_tile_index * warp_size + lane;
}

/// Scale word of the stage that column `n_first + index` occupies. The stage's
/// scale words are one per column in column order, which is why the kernel's
/// destination index is the source index.
pub fn inPlaceScaleWord(index: u32) u32 {
    assert(index < InPlaceStage.scale_words);
    assert(InPlaceStage.scale_words == InPlaceStage.columns);

    return index;
}

/// Packed scale byte offset of the same column, inside a `[N, K/16]` matrix
/// whose columns start at `n_first`.
pub fn inPlaceScaleSource(k: u32, n_first: u32, k_tile_index: u32, index: u32) u32 {
    assert(index < InPlaceStage.scale_words);
    assert(k > 0 and k % 64 == 0);
    assert(n_first % InPlaceStage.columns == 0);

    const column = n_first + index;
    assert(k_tile_index * (k_tile / block_size) + 4 <= k / block_size);
    return column * (k / block_size) + k_tile_index * (k_tile / block_size);
}

test {
    // The layout helpers are checked by the round-trip tests below; referencing
    // the decoder here keeps the two definitions of the block size linked.
    assert(scale_bytes_per_word * 4 == block_size);
    assert(a_scale_words_per_tile == warp_size);
    // The in-place stage holds the same bytes as the fragment image of one
    // 64-column block: 2048 B of weights and 256 B of scales.
    assert(InPlaceStage.words * 4 == InPlaceStage.columns * InPlaceStage.column_bytes);
    assert(InPlaceStage.scale_words == InPlaceStage.columns);
}

/// Deterministic pseudo-random bytes: a linear congruential generator, so a
/// failure reproduces exactly.
fn fillPseudorandom(bytes: []u8, seed: u32) void {
    assert(bytes.len > 0);
    assert(seed != 0);

    var state = seed;
    for (bytes) |*byte| {
        state = state *% 1_664_525 +% 1_013_904_223;
        byte.* = @truncate(state >> 16);
    }
}

test "the repack round-trips every packed_weights weight and scale byte" {
    const n: u32 = 16;
    const k: u32 = 128;
    const buffers = weightBuffers(n, k);

    const allocator = std.testing.allocator;
    const packed_weights =
        try allocator.alloc(u8, @intCast(buffers.packed_bytes));
    defer allocator.free(packed_weights);
    const scales = try allocator.alloc(u8, @intCast(buffers.scale_bytes));
    defer allocator.free(scales);
    fillPseudorandom(packed_weights, 0x5eed);
    fillPseudorandom(scales, 0x1dea);

    const fragment =
        try allocator.alloc(u32, @intCast(weightFragmentWords(n, k)));
    defer allocator.free(fragment);
    const fragment_scales =
        try allocator.alloc(u32, @intCast(weightScaleWords(n, k)));
    defer allocator.free(fragment_scales);

    packWeights(packed_weights, scales, n, k, fragment, fragment_scales);

    const rebuilt = try allocator.alloc(u8, packed_weights.len);
    defer allocator.free(rebuilt);
    const rebuilt_scales = try allocator.alloc(u8, scales.len);
    defer allocator.free(rebuilt_scales);
    unpackWeights(fragment, fragment_scales, n, k, rebuilt, rebuilt_scales);

    try std.testing.expectEqualSlices(u8, packed_weights, rebuilt);
    try std.testing.expectEqualSlices(u8, scales, rebuilt_scales);
}

test "the repacked weights dequantise to the same f32 values" {
    const n: u32 = 8;
    const k: u32 = 64;
    const allocator = std.testing.allocator;

    const packed_weights = try allocator.alloc(u8, @as(usize, n) * k / 2);
    defer allocator.free(packed_weights);
    const scales = try allocator.alloc(u8, @as(usize, n) * k / block_size);
    defer allocator.free(scales);
    fillPseudorandom(packed_weights, 0xc0ffee);
    fillPseudorandom(scales, 0xbadf00d);

    const fragment =
        try allocator.alloc(u32, @intCast(weightFragmentWords(n, k)));
    defer allocator.free(fragment);
    const fragment_scales =
        try allocator.alloc(u32, @intCast(weightScaleWords(n, k)));
    defer allocator.free(fragment_scales);
    packWeights(packed_weights, scales, n, k, fragment, fragment_scales);

    const rebuilt = try allocator.alloc(u8, packed_weights.len);
    defer allocator.free(rebuilt);
    const rebuilt_scales = try allocator.alloc(u8, scales.len);
    defer allocator.free(rebuilt_scales);
    unpackWeights(fragment, fragment_scales, n, k, rebuilt, rebuilt_scales);

    // The oracle's decoder sees the same bytes, so it must see the same values.
    const scale2: f32 = 0.001953125;
    var original_row: [k]f32 = undefined;
    var rebuilt_row: [k]f32 = undefined;
    for (0..n) |row| {
        const scale_start = row * (k / block_size);
        const packed_row = packed_weights[row * k / 2 ..][0 .. k / 2];
        const scale_row = scales[scale_start..][0 .. k / block_size];
        quant.dequant_nvfp4_row(
            packed_row,
            @ptrCast(scale_row),
            scale2,
            original_row[0..],
        );
        const rebuilt_scale_row = rebuilt_scales[scale_start..];
        quant.dequant_nvfp4_row(
            rebuilt[row * k / 2 ..][0 .. k / 2],
            @ptrCast(rebuilt_scale_row[0 .. k / block_size]),
            scale2,
            rebuilt_row[0..],
        );
        for (original_row, rebuilt_row) |expected, actual| {
            try std.testing.expectEqual(expected, actual);
        }
    }
}

test "fragment and scale sizes match the documented tile arithmetic" {
    // One 64-deep k tile of eight columns: 32 lanes x 2 words, and 8 scales.
    try std.testing.expectEqual(@as(u64, 64), weightFragmentWords(8, 64));
    try std.testing.expectEqual(@as(u64, 8), weightScaleWords(8, 64));
    // 16 rows and 64 columns of activations: four lanes' worth of words per
    // row half, so 128 words and 32 scale words.
    try std.testing.expectEqual(@as(u64, 128), activationFragmentWords(16, 64));
    try std.testing.expectEqual(@as(u64, 32), activationScaleWords(16, 64));
    // A 2048x2560 weight matrix is 2.62 MB packed and 1.31 MB repacked, i.e.
    // the same bytes plus nothing.
    const buffers = weightBuffers(2048, 2560);
    try std.testing.expectEqual(buffers.packed_bytes, buffers.fragment_bytes);
    try std.testing.expectEqual(
        buffers.scale_bytes,
        buffers.fragment_scale_bytes,
    );
}

/// The stage a kernel gets by copying the checkpoint's packed bytes for one
/// 64-column block and one k tile: `words` of B and `scale_words` of scales,
/// both in the destination order `inPlaceChunkWord` / `inPlaceScaleWord` name.
fn buildInPlaceStage(
    packed_weights: []const u8,
    scales: []const u8,
    k: u32,
    n_first: u32,
    k_tile_index: u32,
    words: []u32,
    stage_scales: []u32,
) void {
    assert(words.len == InPlaceStage.words);
    assert(stage_scales.len == InPlaceStage.scale_words);

    for (0..InPlaceStage.chunks) |chunk_index| {
        const chunk: u32 = @intCast(chunk_index);
        const destination = inPlaceChunkWord(chunk);
        const source = inPlaceChunkSource(k, n_first, k_tile_index, chunk);
        // The four words of a chunk are contiguous on both sides: one
        // `cp.async` of 16 B, and no nibble or byte surgery anywhere.
        for (0..b_words_per_lane * 2) |word| {
            words[destination + word] = readWord(packed_weights, source + word * 4);
        }
    }
    for (0..InPlaceStage.scale_words) |index| {
        const source = inPlaceScaleSource(k, n_first, k_tile_index, @intCast(index));
        stage_scales[inPlaceScaleWord(@intCast(index))] = readWord(scales, source);
    }
}

test "the in-place stage reproduces the fragment image byte for byte" {
    // The two real expert shapes, plus a small one so a failure is readable.
    const shapes = [_]struct { n: u32, k: u32 }{
        .{ .n = 2 * 640, .k = 2560 },
        .{ .n = 2560, .k = 640 },
        .{ .n = 64, .k = 128 },
    };
    const allocator = std.testing.allocator;
    for (shapes) |shape| {
        const n = shape.n;
        const k = shape.k;
        assert(n % InPlaceStage.columns == 0);

        const buffers = weightBuffers(n, k);
        const packed_weights = try allocator.alloc(u8, @intCast(buffers.packed_bytes));
        defer allocator.free(packed_weights);
        const scales = try allocator.alloc(u8, @intCast(buffers.scale_bytes));
        defer allocator.free(scales);
        fillPseudorandom(packed_weights, 0x1a2b_3c4d);
        fillPseudorandom(scales, 0x5e6f_7a8b);

        const fragment = try allocator.alloc(u32, @intCast(weightFragmentWords(n, k)));
        defer allocator.free(fragment);
        const fragment_scales = try allocator.alloc(u32, @intCast(weightScaleWords(n, k)));
        defer allocator.free(fragment_scales);
        packWeights(packed_weights, scales, n, k, fragment, fragment_scales);

        // Rebuild the whole fragment image out of the stages a kernel would
        // copy, then compare the two images whole.
        const rebuilt = try allocator.alloc(u32, fragment.len);
        defer allocator.free(rebuilt);
        const rebuilt_scales = try allocator.alloc(u32, fragment_scales.len);
        defer allocator.free(rebuilt_scales);
        var stage: [InPlaceStage.words]u32 = undefined;
        var stage_scales: [InPlaceStage.scale_words]u32 = undefined;
        const n_tiles = n / n_tile;
        for (0..k / k_tile) |k_tile_index| {
            var n_first: u32 = 0;
            while (n_first < n) : (n_first += InPlaceStage.columns) {
                buildInPlaceStage(
                    packed_weights,
                    scales,
                    k,
                    n_first,
                    @intCast(k_tile_index),
                    stage[0..],
                    stage_scales[0..],
                );
                for (0..InPlaceStage.n_tiles) |n_tile_index| {
                    const tile = @as(u32, @intCast(k_tile_index)) * n_tiles +
                        n_first / n_tile + @as(u32, @intCast(n_tile_index));
                    for (0..warp_size) |lane| {
                        for (0..b_words_per_lane) |word| {
                            const word_index = tile * warp_size * b_words_per_lane +
                                @as(u32, @intCast(lane)) * b_words_per_lane +
                                @as(u32, @intCast(word));
                            rebuilt[word_index] = stage[
                                inPlaceOperandWord(
                                    @intCast(n_tile_index),
                                    @intCast(word),
                                    @intCast(lane),
                                )
                            ];
                        }
                    }
                    const scale_base = tile * b_scale_words_per_tile;
                    for (0..b_scale_words_per_tile) |column_local| {
                        rebuilt_scales[scale_base + column_local] = stage_scales[
                            inPlaceScaleWord(
                                @intCast(n_tile_index * n_tile + column_local),
                            )
                        ];
                    }
                }
            }
        }
        try std.testing.expectEqualSlices(u32, fragment, rebuilt);
        try std.testing.expectEqualSlices(u32, fragment_scales, rebuilt_scales);
        std.debug.print(
            "in-place stage {d}x{d}: {d} tiles read in place reproduce the fragment image exactly\n",
            .{ n, k, fragment.len / (warp_size * b_words_per_lane) },
        );
    }
}

/// The packed byte a stage word holds, from the word alone: the closed form
/// `q = (offset % 16) / 4`, `r = offset / 16` of the tile permutation, applied
/// to the stage's destination index instead of to the packed offset.
fn inPlaceWordPosition(stage_word: u32) struct { column: u32, offset: u32 } {
    assert(stage_word < InPlaceStage.words);
    assert(InPlaceStage.half_words == InPlaceStage.columns * 4);

    const half = stage_word / InPlaceStage.half_words;
    const local = stage_word % InPlaceStage.half_words;
    const column = local / 4;
    const quad = local % 4;
    assert(half * 16 < InPlaceStage.column_bytes);
    assert(quad < b_words_per_lane * 2);
    return .{ .column = column, .offset = half * 16 + quad * 4 };
}

test "the in-place map is a bijection inside one 64-k by 8-n tile" {
    const shapes = [_]struct { n: u32, k: u32 }{
        .{ .n = 2 * 640, .k = 2560 },
        .{ .n = 2560, .k = 640 },
    };
    for (shapes) |shape| {
        const n = shape.n;
        const k = shape.k;
        const k_tiles = k / k_tile;
        // The first, the last and one middle k tile, at the first and the last
        // 64-column block: a per-tile property, so four windows per shape at
        // the real geometry is the whole claim.
        const k_tile_indices = [_]u32{ 0, k_tiles / 3, k_tiles - 1 };
        const n_firsts = [_]u32{ 0, n - InPlaceStage.columns };
        for (k_tile_indices) |k_tile_index| {
            for (n_firsts) |n_first| {
                // The window is 512 packed words - 16 B per column half, 8
                // columns, two halves - so the stage's 512 words must cover
                // each of them exactly once.
                var coverage: [InPlaceStage.words]bool =
                    [_]bool{false} ** InPlaceStage.words;
                for (0..InPlaceStage.words) |word_index| {
                    const position = inPlaceWordPosition(@intCast(word_index));
                    const word_position = position.column * (InPlaceStage.column_bytes / 4) +
                        position.offset / 4;
                    try std.testing.expect(!coverage[word_position]);
                    coverage[word_position] = true;
                }
                for (coverage) |covered| {
                    try std.testing.expect(covered);
                }
                // And the inverse agrees with `packWeightTile`'s own source
                // expression for every lane and word of every tile.
                for (0..InPlaceStage.n_tiles) |n_tile_index| {
                    for (0..warp_size) |lane| {
                        for (0..b_words_per_lane) |word| {
                            const stage_word = inPlaceOperandWord(
                                @intCast(n_tile_index),
                                @intCast(word),
                                @intCast(lane),
                            );
                            const position = inPlaceWordPosition(stage_word);
                            const column = n_first + n_tile_index * n_tile + lane / 4;
                            const expected = column * (k / 2) +
                                k_tile_index * InPlaceStage.column_bytes +
                                4 * (lane % 4) + 16 * word;
                            const actual = (n_first + position.column) * (k / 2) +
                                k_tile_index * InPlaceStage.column_bytes +
                                position.offset;
                            try std.testing.expectEqual(expected, actual);
                        }
                    }
                }
            }
        }
        std.debug.print(
            "in-place map {d}x{d}: bijective over {d} tiles per window, inverse exact\n",
            .{ n, k, InPlaceStage.n_tiles },
        );
    }
}
