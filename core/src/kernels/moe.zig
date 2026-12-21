//! MoE launch wrappers, the block executor and the I-010 harness.
//!
//! `src/kernels/moe.cu` holds the device code. This file owns the launch
//! geometry, the buffer contracts, the host-side setup the exact reference path
//! needs, and the tests that check every piece against `src/ref/moe.zig`.
//!
//! The routed path is fully stream-ordered: the router logits GEMM, the top-k
//! selection, the stable expert sort, the tile map, the gathered FP4 activation
//! quantiser, both grouped `OMMA.SF` GEMMs, the sigmoid-gated shared expert and
//! the weighted combine all launch with shapes derived on the host from the
//! request shape alone. The permutation output never leaves the device; the
//! grouped GEMM's grid is the deterministic upper bound below and row tiles
//! past the live count exit immediately, which keeps the block CUDA-graph
//! friendly for decode.
//!
//! The exact reference path (`Exact`) is host-driven by design: it dequantises
//! one expert's weights to bf16 at a time (an e2m1 value times a ue4m3 scale
//! needs six mantissa bits, so bf16 is lossless) and folds the per-tensor f32
//! scale into the FFMA epilogue, so the only residual against the oracle is f32
//! accumulation order. It is the numerical reference and the fallback, not a
//! throughput path.
//!
//! The block's output is f32: the router's renormalised weights, the combine
//! accumulator and the per-token result all stay in the engine's activation
//! dtype, which for this oracle-checked path is f32. Rounding the block to bf16
//! is a model-level dtype decision for I-013, not part of a kernel gate.

const std = @import("std");

const cuda_context = @import("../hw/api.zig").cuda_context;
const cuda_driver = @import("../hw/api.zig").cuda_driver;
const kernel = @import("../hw/kernel.zig");
const generated_cubins = @import("generated_cubins");
const pack_nvfp4 = @import("../weights/pack_nvfp4.zig");
const quant = @import("../weights/quant.zig");
const ref_fixtures = @import("../ref/fixtures.zig");
const ref_moe = @import("../ref/moe.zig");
const ref_ops = @import("../ref/ops.zig");
// The host weight recipe (e2m1/e4m3 rounding and the per-16 quantiser) is the
// one the I-006b harness already proved reproduces the GPU quantiser.
const host_quant = @import("gemm.zig");
const gemv = @import("gemv.zig");
// The dtype-tagged device buffer (I-079): a kernel wrapper that declares
// `Buffer(Bf16)` cannot be handed a `Buffer(f32)`.
const typed = @import("../hw/api.zig").typed_buffer;
const Buffer = typed.Buffer;

const assert = std.debug.assert;

/// Cubin compiled from `src/kernels/moe.cu`.
pub const cubin_name = "moe";

/// The checkpoint's text-path MoE shape (`nvidia/Qwen3.8-Flash-Next-NVFP4`).
pub const hidden_size: u32 = 2560;
pub const expert_intermediate: u32 = 640;
pub const shared_intermediate: u32 = 640;
pub const experts_total: u32 = 512;
pub const top_k_total: u32 = 10;

/// Threads per grouped-GEMM block: one warp owns one 16-row tile.
pub const grouped_threads: u32 = 32;

/// Threads per router logits block and rows that block covers.
pub const router_threads: u32 = 128;
pub const router_rows: u32 = 64;

/// Contraction step the bf16 tensor-core GEMMs copy per pipeline stage.
pub const bf16_k_step: u32 = 32;

/// Threads per router selection block (one token per block).
pub const router_topk_threads: u32 = 128;

/// Threads per permute and tile-map block: one thread per expert.
pub const permute_threads: u32 = 512;

/// Threads per combine block (one token per block).
pub const combine_threads: u32 = 256;

/// Threads and output tile of the exact-path GEMM.
pub const dense_threads: u32 = 256;
pub const dense_rows: u32 = 64;
pub const dense_columns: u32 = 64;

/// Output columns one grouped GEMM block owns: the block-scaled FP4 kernels
/// (`moe_grouped_gemm*`) stage 32 columns a block (`tile_n` in `moe.cu`).
pub const grouped_columns: u32 = 32;

/// Contraction depth of one block-scaled FP4 MMA.
pub const nvfp4_k: u32 = 64;

/// Weights sharing one ue4m3 scale.
pub const nvfp4_block: u32 = 16;

/// Rows one MMA covers: the A-fragment tile, the activation quantiser's grid
/// granularity and `pack_nvfp4`'s fragment layout are all indexed by this.
pub const mma_rows: u32 = 16;

/// Rows one **in-place grouped GEMM block** covers: two MMA row tiles of one
/// expert, against one 64-column strip, sharing one weight stage.
///
/// The weight stage is what a block fetches and the row tile is what it earns
/// against it. At a 448-token chunk an expert serves ~23 gathered rows, so a
/// 16-row block paid for the expert's packed slab and got one MMA row tile out
/// of it; two row tiles per block doubles the arithmetic per byte fetched and
/// puts two warps on the MMA pipe. It stays at 32 rather than 64 because the
/// rows are what the **router** gives an expert: padding 23 rows to 64 spends
/// 2.8x the MMA to save bytes the shared stage already amortises, while 32
/// pads 23 to 32 (1.39x).
pub const tile_rows: u32 = mma_rows * 2;

/// Threads per in-place grouped GEMM block: one warp per MMA row tile.
pub const tile_threads: u32 = grouped_threads * (tile_rows / mma_rows);

/// MMA row tiles one in-place grouped GEMM block covers. The schedule writes
/// **one tile-map entry per block** carrying all of them, so `tiles` in a launch
/// is a block count and a block's map slot is `blockIdx.y`.
pub const tiles_per_block: u32 = tile_rows / mma_rows;

/// One **dequant-in-shared HMMA block** (I-123): the gathered rows it covers,
/// the output columns, its threads, and the contraction depth of one stage.
///
/// The route has no 4-bit MMA available - a block-scaled MMA needs 4-bit
/// operands on both sides, which is the refused W4A4 trade - so the checkpoint's
/// packed weights are expanded to bf16 in shared memory and multiplied by the
/// chunk's bf16-rounded rows with `mma.sync.m16n8k16`. The block's width is what
/// buys the dequantisation: one weight element is expanded once per block and
/// earns `dequant_rows` products for it, and `dequant_columns` is as wide as two
/// shared pipeline stages allow.
pub const dequant_rows: u32 = tile_rows;
pub const dequant_columns: u32 = 128;
pub const dequant_threads: u32 = 128;
pub const dequant_k_stage: u32 = nvfp4_k;
pub const dequant_columns_per_warp: u32 = dequant_columns / 2;
pub const dequant_row_elements: u32 = dequant_k_stage + 8;
pub const dequant_a_row_elements: u32 = dequant_k_stage + 4;

/// Dynamic shared memory one launch of the dequantising grouped GEMM needs: one
/// expanded bf16 weight tile, two pipeline stages of (packed weight bytes + a
/// ue4m3 scale word per column + the f32 activation tile). The same sum is a
/// `static_assert` beside `DqShared` in `moe.cu`, so a layout that grew a member
/// fails the kernel build rather than overrunning this number.
///
/// **The expanded tile is one stage and the block is 45,056 B because that is
/// what two resident blocks per SM cost.** The two stages the tile used to carry
/// are fenced by a barrier on both sides, so they never overlapped; the 18,432 B
/// they took pinned the block to one per SM, which is four warps of the SM's 48
/// and one warp per scheduler with nothing behind it. Two blocks is eight warps
/// and 1.46x the tile.
pub const dequant_shared_bytes: u32 =
    dequant_columns * dequant_row_elements * @sizeOf(u16) +
    2 * (dequant_columns * 2 * 16 +
        dequant_columns * @sizeOf(u32) +
        dequant_rows * dequant_a_row_elements * @sizeOf(f32));

/// The fused gate/up block's column strip: **half** the unfused block's, for
/// **two** projections instead of one (I-153).
///
/// The pair reads the same activation rows, so the fused block keeps the
/// unfused block's shape and shared-memory footprint - two resident blocks per
/// SM, 32 rows, one expanded 128-column bf16 tile - and gives each projection
/// half of it. A thread stages one column of one projection, which keeps the
/// packed staging and the number of blocks exactly as they were; what changes is
/// that the activation tile is copied once per (gate, up) pair instead of twice.
pub const dequant_pair_columns: u32 = dequant_columns / 2;

/// The gather's padding marker (`moe.cu`'s `row_invalid`): a gathered row no
/// pair owns. `moe_quantize_gathered` and `moe_silu_quantize` write zeros for
/// it and `moe_scatter_rows` skips it.
pub const row_invalid: u32 = 0xffff_ffff;

/// Bytes pages round to; `cuMemAlloc` and the pinned staging both need it.
const page_bytes: u64 = 4096;

/// Per-tensor scale of the synthetic NVFP4 weights the harness quantises.
///
/// ModelOpt's recipe for a tensor bounded by 1: `bound / (6 * 448)`. It only
/// has to be a positive constant: the oracle dequantises the same bytes with
/// the same scale, so the value cancels out of the comparison.
pub const weight_scale2: f32 = 1.0 / (6.0 * quant.fp8_max_magnitude);

const KernelError = kernel.KernelError || cuda_driver.DriverError;

/// Finds the `moe` cubin in the generated table.
pub fn cubinBytes() ![]const u8 {
    assert(generated_cubins.cubins.len > 0);
    assert(@sizeOf(generated_cubins.Cubin) > 0);

    for (generated_cubins.cubins) |entry| {
        if (std.mem.eql(u8, std.mem.span(entry.name), cubin_name)) {
            const bytes = entry.bytes[0..entry.length];
            assert(bytes.len > 0);
            return bytes;
        }
    }
    return error.MoeCubinMissing;
}

/// Rounds a byte count up to a whole page.
fn pageRounded(bytes: u64) u64 {
    assert(page_bytes > 0);
    assert(bytes > 0);

    return (bytes + page_bytes - 1) / page_bytes * page_bytes;
}

/// Allocates a page-rounded device buffer.
fn allocate(bytes: u64) KernelError!cuda_context.DeviceBuffer {
    assert(bytes > 0);
    assert(bytes <= std.math.maxInt(u32));

    const buffer = try cuda_context.DeviceBuffer.allocate(pageRounded(bytes));
    assert(buffer.bytes >= bytes);
    return buffer;
}

/// `allocate`, addressed in elements of `T`: the test fixtures state an
/// operand's dtype where its bytes are allocated, exactly as `State.pushTyped`
/// does for the engine's buffers. A fixture that allocates through this cannot
/// hand the wrong dtype to a tagged launch. Refuses a one-byte element type,
/// where an element count and a byte count are the same number; the fragment
/// and scale buffers below go through `allocateTypedBytes`.
fn allocateElements(comptime T: type, elements: u64) KernelError!Buffer(T) {
    typed.requireElementUnits(T);
    assert(elements > 0);

    return allocateTypedBytes(T, elements * @sizeOf(T));
}

/// `allocate`, addressed in **bytes** of `T`: for a buffer whose size comes from
/// a byte-oriented layout helper (`pack_nvfp4.activationFragmentWords ... * 4`).
fn allocateTypedBytes(comptime T: type, bytes: u64) KernelError!Buffer(T) {
    assert(bytes > 0);
    assert(bytes % @sizeOf(T) == 0);

    const buffer = try allocate(bytes);
    assert(buffer.bytes >= bytes);
    return .{ .raw = buffer };
}

/// A sub-range of a device allocation, for per-expert strides.
fn view(
    buffer: *const cuda_context.DeviceBuffer,
    offset: u64,
    bytes: u64,
) cuda_context.DeviceBuffer {
    assert(offset % 4 == 0);
    assert(bytes > 0);
    assert(offset + bytes <= buffer.bytes);

    return .{ .pointer = buffer.pointer + offset, .bytes = bytes };
}

/// Uploads `contents` into `destination` at byte `offset`.
fn uploadAt(
    stream: *const cuda_context.Stream,
    destination: *const cuda_context.DeviceBuffer,
    offset: u64,
    contents: []const u8,
) KernelError!void {
    assert(contents.len > 0);
    assert(offset % page_bytes == 0);
    assert(offset + contents.len <= destination.bytes);

    const staged = try cuda_context.PinnedHostBuffer.allocate(
        pageRounded(contents.len),
    );
    defer staged.free();
    @memcpy(staged.slice()[0..contents.len], contents);
    const target = view(destination, offset, contents.len);
    try stream.copy_h_to_d(&target, &staged, contents.len);
    // Page-locked memory must outlive the copy. `cuMemFreeHost` does not wait
    // for pending work, and the exact path queues one upload per expert, so the
    // staging buffer is drained before it is released.
    try stream.synchronize();
}

/// Downloads `length` bytes from `source` at byte `offset` into `destination`.
fn downloadAt(
    stream: *const cuda_context.Stream,
    destination: []u8,
    source: *const cuda_context.DeviceBuffer,
    offset: u64,
) KernelError!void {
    assert(destination.len > 0);
    assert(offset + destination.len <= source.bytes);

    const staged = try cuda_context.PinnedHostBuffer.allocate(
        pageRounded(destination.len),
    );
    defer staged.free();
    const origin = view(source, offset, destination.len);
    try stream.copy_d_to_h(&staged, &origin, destination.len);
    try stream.synchronize();
    @memcpy(destination, staged.slice()[0..destination.len]);
}

/// Downloads the start of `source` into `destination`.
fn download(
    stream: *const cuda_context.Stream,
    destination: []u8,
    source: *const cuda_context.DeviceBuffer,
) KernelError!void {
    assert(destination.len > 0);
    assert(destination.len <= source.bytes);

    try downloadAt(stream, destination, source, 0);
}

// ---------------------------------------------------------------------------
// I-123: the dequantise-into-shared HMMA.
//
// The route's claim is that expanding a packed NVFP4 row to bf16 in shared
// memory and multiplying it with `mma.sync.m16n8k16` reproduces the FFMA GEMV's
// product **rounded once**: `e2m1 * ue4m3` needs six mantissa bits so bf16 holds
// it exactly, and the only precision given up is the activation's own rounding.
// So the oracle here is built the same way - dequantise the same bytes to bf16,
// round the same activation rows to bf16, accumulate in f32 - and the gap that
// remains is accumulation order, not arithmetic. A wrong index, a missing block
// scale or a stale padding row moves it by orders of magnitude.
// ---------------------------------------------------------------------------

test "the dequantising grouped GEMM matches the dequantised oracle" {
    const allocator = std.testing.allocator;
    var harness = try Harness.open();
    defer harness.close();

    const n: u32 = expert_intermediate;
    const k: u32 = hidden_size;
    const tokens: u32 = dequant_rows;

    // One expert's gate projection, generated and quantised by the recipes the
    // block's own oracle uses.
    const gate_up = try allocator.alloc(f32, @as(usize, 2 * n) * k);
    defer allocator.free(gate_up);
    const down = try allocator.alloc(f32, @as(usize, hidden_size) * n);
    defer allocator.free(down);
    generateExpert(0, gate_up, down);
    const packed_bytes = try allocator.alloc(u8, @as(usize, n) * k / 2);
    defer allocator.free(packed_bytes);
    const scales = try allocator.alloc(u8, @as(usize, n) * k / nvfp4_block);
    defer allocator.free(scales);
    quantizeMatrix(gate_up[0 .. @as(usize, n) * k], n, k, packed_bytes, scales);

    // The activation: `dequant_rows` token rows, read through a gather that
    // visits them in reverse and leaves the last two gathered rows unowned, so
    // the padding path is exercised rather than assumed.
    const live: u32 = tokens - 2;
    const values = try allocator.alloc(f32, @as(usize, tokens) * k);
    defer allocator.free(values);
    var gen = Generator.init(input_seed ^ 0x1234_5678);
    fillMatrix(&gen, values, k, 0.05);
    roundToBf16(values);

    const x = try allocateElements(f32, @as(u64, tokens) * k);
    defer x.raw.free();
    const row_index = try allocate(@as(u64, tokens) * @sizeOf(u32));
    defer row_index.free();
    var index: [dequant_rows]u32 = undefined;
    for (&index, 0..) |*entry, row| {
        entry.* = if (row < live) tokens - 1 - @as(u32, @intCast(row)) else row_invalid;
    }
    try uploadAt(&harness.stream, &row_index, 0, std.mem.sliceAsBytes(index[0..]));
    try uploadF32(&harness.stream, &x.raw, values);

    const tile_expert = try allocate(@sizeOf(u32));
    defer tile_expert.free();
    const tile_row_base = try allocate(@sizeOf(u32));
    defer tile_row_base.free();
    const tile_rows_live = try allocate(@sizeOf(u32));
    defer tile_rows_live.free();
    try uploadAt(&harness.stream, &tile_expert, 0, std.mem.sliceAsBytes(&[_]u32{0}));
    try uploadAt(&harness.stream, &tile_row_base, 0, std.mem.sliceAsBytes(&[_]u32{0}));
    try uploadAt(&harness.stream, &tile_rows_live, 0, std.mem.sliceAsBytes(&[_]u32{live}));

    const packed_device = try allocate(@as(u64, n) * k / 2);
    defer packed_device.free();
    const scales_device = try allocate(@as(u64, n) * k / nvfp4_block);
    defer scales_device.free();
    const weight_table = try allocate(@sizeOf(u64));
    defer weight_table.free();
    const scale_table = try allocate(@sizeOf(u64));
    defer scale_table.free();
    const scalar_table = try allocate(@sizeOf(f32));
    defer scalar_table.free();
    try uploadAt(&harness.stream, &packed_device, 0, packed_bytes);
    try uploadAt(&harness.stream, &scales_device, 0, scales);
    try uploadAt(
        &harness.stream,
        &weight_table,
        0,
        std.mem.sliceAsBytes(&[_]u64{packed_device.pointer}),
    );
    try uploadAt(
        &harness.stream,
        &scale_table,
        0,
        std.mem.sliceAsBytes(&[_]u64{scales_device.pointer}),
    );
    try uploadAt(
        &harness.stream,
        &scalar_table,
        0,
        std.mem.sliceAsBytes(&[_]f32{weight_scale2}),
    );

    const out = try allocateElements(f32, @as(u64, tokens) * n);
    defer out.raw.free();
    try launchGroupedDequantHmma(
        &harness.kernels,
        &harness.stream,
        &x,
        &row_index,
        &weight_table,
        &scale_table,
        &scalar_table,
        &tile_expert,
        &tile_row_base,
        &tile_rows_live,
        null,
        &out,
        tokens,
        1,
        n,
        k,
        n,
        0,
    );
    try harness.stream.synchronize();

    const actual = try allocator.alloc(f32, @as(usize, tokens) * n);
    defer allocator.free(actual);
    try downloadSlice(&harness.stream, actual, &out.raw);

    // The oracle: the same bytes dequantised to bf16, the same activation rows.
    const weights = try allocator.alloc(u16, @as(usize, n) * k);
    defer allocator.free(weights);
    const row = try allocator.alloc(f32, k);
    defer allocator.free(row);
    dequantizeRows(packed_bytes, scales, n, k, row, weights);
    const expected = try allocator.alloc(f32, @as(usize, tokens) * n);
    defer allocator.free(expected);
    @memset(expected, 0);
    var worst: f64 = 0;
    var worst_reference: f64 = 0;
    for (0..tokens) |gathered| {
        if (index[gathered] == row_invalid) {
            // A padding row has no oracle value; the kernel must write none of
            // it, and the buffer started at zero, so the comparison below
            // catches a row it wrote.
            continue;
        }
        const token = index[gathered];
        for (0..n) |column| {
            var total: f64 = 0;
            for (0..k) |depth| {
                const weight = quant.bf16_to_f32(weights[column * k + depth]);
                total += @as(f64, values[@as(usize, token) * k + depth]) *
                    @as(f64, weight);
            }
            expected[gathered * n + column] = @floatCast(total * weight_scale2);
        }
    }
    for (actual, expected) |value, reference| {
        worst = @max(worst, @abs(@as(f64, value) - @as(f64, reference)));
        worst_reference = @max(worst_reference, @abs(@as(f64, reference)));
    }
    const relative = worst / worst_reference;
    std.debug.print(
        "  dequant-in-shared HMMA: max abs err {e:.4} against {e:.4} -> {e:.3} relative\n",
        .{ worst, worst_reference, relative },
    );
    // The residual is the MMA's f32 accumulation order against a sequential
    // f32 sum: 2^-20 of the row's magnitude, not a rounding of either operand.
    try std.testing.expect(worst_reference > 0);
    try std.testing.expect(relative < 1e-4);
}

test "the fused gate/up and down/scatter tiles are bit-identical to the launches they replace" {
    const allocator = std.testing.allocator;
    var harness = try Harness.open();
    defer harness.close();

    const n: u32 = expert_intermediate;
    const k: u32 = hidden_size;
    const tokens: u32 = dequant_rows;
    const live: u32 = tokens - 2;

    // One expert's gate and up, **as the tier presents them**: two packed
    // matrices with their own row spaces, generated from the same stream the
    // single-projection test uses.
    const gate_up = try allocator.alloc(f32, @as(usize, 2 * n) * k);
    defer allocator.free(gate_up);
    const down = try allocator.alloc(f32, @as(usize, hidden_size) * n);
    defer allocator.free(down);
    generateExpert(0, gate_up, down);
    const packed_bytes = try allocator.alloc(u8, @as(usize, n) * k / 2);
    defer allocator.free(packed_bytes);
    const scales = try allocator.alloc(u8, @as(usize, n) * k / nvfp4_block);
    defer allocator.free(scales);
    quantizeMatrix(gate_up[0 .. @as(usize, n) * k], n, k, packed_bytes, scales);

    // The activation: as in the single-projection test, `tokens` rows gathered in
    // reverse with the last two gathered rows unowned.
    const values = try allocator.alloc(f32, @as(usize, tokens) * k);
    defer allocator.free(values);
    var gen = Generator.init(input_seed ^ 0x1234_5678);
    fillMatrix(&gen, values, k, 0.05);
    roundToBf16(values);

    const x = try allocateElements(f32, @as(u64, tokens) * k);
    defer x.raw.free();
    const row_index = try allocate(@as(u64, tokens) * @sizeOf(u32));
    defer row_index.free();
    var index: [dequant_rows]u32 = undefined;
    for (&index, 0..) |*entry, row| {
        entry.* = if (row < live) tokens - 1 - @as(u32, @intCast(row)) else row_invalid;
    }
    try uploadAt(&harness.stream, &row_index, 0, std.mem.sliceAsBytes(index[0..]));
    try uploadF32(&harness.stream, &x.raw, values);

    const tile_expert = try allocate(@sizeOf(u32));
    defer tile_expert.free();
    const tile_row_base = try allocate(@sizeOf(u32));
    defer tile_row_base.free();
    const tile_rows_live = try allocate(@sizeOf(u32));
    defer tile_rows_live.free();
    try uploadAt(&harness.stream, &tile_expert, 0, std.mem.sliceAsBytes(&[_]u32{0}));
    try uploadAt(&harness.stream, &tile_row_base, 0, std.mem.sliceAsBytes(&[_]u32{0}));
    try uploadAt(&harness.stream, &tile_rows_live, 0, std.mem.sliceAsBytes(&[_]u32{live}));

    // The two projections' tables. `quantizeMatrix` is called once, so up reads
    // the same bytes gate does: this test is about the tile's arithmetic, not
    // about the weights.
    const packed_device = try allocate(@as(u64, n) * k / 2);
    defer packed_device.free();
    const scales_device = try allocate(@as(u64, n) * k / nvfp4_block);
    defer scales_device.free();
    const weight_table = try allocate(@sizeOf(u64));
    defer weight_table.free();
    const scale_table = try allocate(@sizeOf(u64));
    defer scale_table.free();
    const scalar_table = try allocate(@sizeOf(f32));
    defer scalar_table.free();
    try uploadAt(&harness.stream, &packed_device, 0, packed_bytes);
    try uploadAt(&harness.stream, &scales_device, 0, scales);
    try uploadAt(
        &harness.stream,
        &weight_table,
        0,
        std.mem.sliceAsBytes(&[_]u64{packed_device.pointer}),
    );
    try uploadAt(
        &harness.stream,
        &scale_table,
        0,
        std.mem.sliceAsBytes(&[_]u64{scales_device.pointer}),
    );
    try uploadAt(
        &harness.stream,
        &scalar_table,
        0,
        std.mem.sliceAsBytes(&[_]f32{weight_scale2}),
    );

    // (a) The five launches the fused form replaces: gate at column 0 and up at
    // `n` of one `[gate | up]` row, `silu * up` in a third launch, then the down
    // projection and the move onto its own rows.
    const gate_up_stage = try allocateElements(f32, @as(u64, tokens) * 2 * n);
    defer gate_up_stage.raw.free();
    const act_unfused = try allocateElements(f32, @as(u64, tokens) * n);
    defer act_unfused.raw.free();
    const halves = [2]u32{ 0, n };
    for (halves) |first| {
        try launchGroupedDequantHmma(
            &harness.kernels,
            &harness.stream,
            &x,
            &row_index,
            &weight_table,
            &scale_table,
            &scalar_table,
            &tile_expert,
            &tile_row_base,
            &tile_rows_live,
            null,
            &gate_up_stage,
            tokens,
            1,
            n,
            k,
            2 * n,
            first,
        );
    }
    try launchSiluMul(
        &harness.kernels,
        &harness.stream,
        &gate_up_stage.raw,
        tokens,
        n,
        &act_unfused.raw,
    );

    // (b) The fused pair.
    const act_fused = try allocateElements(f32, @as(u64, tokens) * n);
    defer act_fused.raw.free();
    try launchGroupedDequantHmmaPair(
        &harness.kernels,
        &harness.stream,
        &x,
        &row_index,
        &weight_table,
        &scale_table,
        &scalar_table,
        &weight_table,
        &scale_table,
        &scalar_table,
        &tile_expert,
        &tile_row_base,
        &tile_rows_live,
        &act_fused,
        tokens,
        1,
        n,
        k,
    );
    try harness.stream.synchronize();

    const pair_unfused = try allocator.alloc(u32, @as(usize, tokens) * n);
    defer allocator.free(pair_unfused);
    try downloadSlice(&harness.stream, std.mem.sliceAsBytes(pair_unfused), &act_unfused.raw);
    const pair_fused = try allocator.alloc(u32, @as(usize, tokens) * n);
    defer allocator.free(pair_fused);
    try downloadSlice(&harness.stream, std.mem.sliceAsBytes(pair_fused), &act_fused.raw);
    var differing: usize = 0;
    for (pair_unfused, pair_fused) |before, after| {
        if (before != after) differing += 1;
    }
    std.debug.print(
        "  fused gate/up: {d} of {d} activation words differ from the two launches\n",
        .{ differing, pair_unfused.len },
    );
    try std.testing.expectEqual(@as(usize, 0), differing);

    // The down stage's two forms: gathered rows plus a move, or the combine rows
    // written in place. The destination is a reversal of the live rows, so a
    // kernel that ignored it could not match, and the two padding rows are
    // `row_invalid` in both arms.
    const down_packed = try allocator.alloc(u8, @as(usize, hidden_size) * n / 2);
    defer allocator.free(down_packed);
    const down_scales = try allocator.alloc(u8, @as(usize, hidden_size) * n / nvfp4_block);
    defer allocator.free(down_scales);
    quantizeMatrix(down, hidden_size, n, down_packed, down_scales);
    const down_packed_device = try allocate(@as(u64, hidden_size) * n / 2);
    defer down_packed_device.free();
    const down_scales_device = try allocate(@as(u64, hidden_size) * n / nvfp4_block);
    defer down_scales_device.free();
    const down_weight_table = try allocate(@sizeOf(u64));
    defer down_weight_table.free();
    const down_scale_table = try allocate(@sizeOf(u64));
    defer down_scale_table.free();
    try uploadAt(&harness.stream, &down_packed_device, 0, down_packed);
    try uploadAt(&harness.stream, &down_scales_device, 0, down_scales);
    try uploadAt(
        &harness.stream,
        &down_weight_table,
        0,
        std.mem.sliceAsBytes(&[_]u64{down_packed_device.pointer}),
    );
    try uploadAt(
        &harness.stream,
        &down_scale_table,
        0,
        std.mem.sliceAsBytes(&[_]u64{down_scales_device.pointer}),
    );

    const destination = try allocate(@as(u64, tokens) * @sizeOf(u32));
    defer destination.free();
    var destination_rows: [dequant_rows]u32 = undefined;
    for (&destination_rows, 0..) |*entry, row| {
        entry.* = if (row < live) live - 1 - @as(u32, @intCast(row)) else row_invalid;
    }
    try uploadAt(
        &harness.stream,
        &destination,
        0,
        std.mem.sliceAsBytes(destination_rows[0..]),
    );

    const down_out = try allocateElements(f32, @as(u64, tokens) * hidden_size);
    defer down_out.raw.free();
    const moved = try allocateElements(f32, @as(u64, tokens) * hidden_size);
    defer moved.raw.free();
    const inplace = try allocateElements(f32, @as(u64, tokens) * hidden_size);
    defer inplace.raw.free();
    // Both buffers start at zero so a row neither form writes reads back equal:
    // the two padding rows are `row_invalid` for the destination, and a kernel
    // that wrote them would show up as a difference.
    const zeros = try allocator.alloc(f32, @as(usize, tokens) * hidden_size);
    defer allocator.free(zeros);
    @memset(zeros, 0);
    try uploadF32(&harness.stream, &moved.raw, zeros);
    try uploadF32(&harness.stream, &inplace.raw, zeros);
    try launchGroupedDequantHmma(
        &harness.kernels,
        &harness.stream,
        &act_unfused,
        null,
        &down_weight_table,
        &down_scale_table,
        &scalar_table,
        &tile_expert,
        &tile_row_base,
        &tile_rows_live,
        null,
        &down_out,
        tokens,
        1,
        hidden_size,
        n,
        hidden_size,
        0,
    );
    try launchScatterRows(
        &harness.kernels,
        &harness.stream,
        &down_out,
        &destination,
        tokens,
        hidden_size,
        &moved,
    );
    try launchGroupedDequantHmma(
        &harness.kernels,
        &harness.stream,
        &act_unfused,
        null,
        &down_weight_table,
        &down_scale_table,
        &scalar_table,
        &tile_expert,
        &tile_row_base,
        &tile_rows_live,
        &destination,
        &inplace,
        tokens,
        1,
        hidden_size,
        n,
        hidden_size,
        0,
    );
    try harness.stream.synchronize();

    const moved_words = try allocator.alloc(u32, @as(usize, tokens) * hidden_size);
    defer allocator.free(moved_words);
    try downloadSlice(&harness.stream, std.mem.sliceAsBytes(moved_words), &moved.raw);
    const inplace_words = try allocator.alloc(u32, @as(usize, tokens) * hidden_size);
    defer allocator.free(inplace_words);
    try downloadSlice(&harness.stream, std.mem.sliceAsBytes(inplace_words), &inplace.raw);
    var moved_away: usize = 0;
    for (moved_words, inplace_words) |before, after| {
        if (before != after) moved_away += 1;
    }
    std.debug.print(
        "  fused scatter: {d} of {d} product words differ from the scatter launch\n",
        .{ moved_away, moved_words.len },
    );
    try std.testing.expectEqual(@as(usize, 0), moved_away);
}

// ---------------------------------------------------------------------------
// The gate/up pair and its `silu * up` epilogue, against the three launches it
// replaces.
//
// The claim is **byte-identity**, so that is what this asserts rather than a
// tolerance: the same two launches of `moe_grouped_gemm_inplace` and then
// `moe_silu_quantize`, against one `moe_grouped_gemm_inplace_pair`, over the
// same operands. Both terms of the activation split are measured, because the
// residual is a second quantiser pass over the same sixteen values and it is the
// half of the epilogue with the most to get wrong.
// ---------------------------------------------------------------------------

test "the in-place pair and its quantised epilogue are bit-identical to the three launches" {
    const allocator = std.testing.allocator;
    var harness = try Harness.open();
    defer harness.close();
    const stream = &harness.stream;

    const n: u32 = expert_intermediate;
    const k: u32 = hidden_size;
    // Four schedule blocks over **three** experts: a full 32-row block, an
    // expert whose only block is half full, and an expert whose two blocks
    // straddle 48 rows. One expert in one block cannot see a swapped expert
    // base, a per-expert scale applied to the wrong projection, or the
    // half-full block where the f32 plane and the fragment's padding rows
    // disagree - and all three of those are what the engine's schedule is made
    // of.
    const blocks: u32 = 4;
    const experts: u32 = 3;
    const tokens: u32 = 96;
    const sub_tiles: u32 = tokens / mma_rows;
    const tile_expert_host = [_]u32{ 0, 1, 2, 2 };
    const tile_base_host = [_]u32{ 0, 32, 48, 80 };
    const tile_live_host = [_]u32{ 32, 16, 32, 16 };

    // Three experts' weights, and gate and up are **different** matrices: a
    // kernel that staged one expert's slab, or one projection's, for both could
    // not match.
    const gate_values = try allocator.alloc(f32, @as(usize, experts) * n * k);
    defer allocator.free(gate_values);
    const up_values = try allocator.alloc(f32, @as(usize, experts) * n * k);
    defer allocator.free(up_values);
    const down_values = try allocator.alloc(f32, @as(usize, experts) * hidden_size * n);
    defer allocator.free(down_values);
    var gen = Generator.init(expertSeed(0));
    fillMatrix(&gen, gate_values, k, 0.05);
    var up_gen = Generator.init(input_seed ^ 0x5b5b_5b5b);
    fillMatrix(&up_gen, up_values, k, 0.05);
    var down_gen = Generator.init(expertSeed(1));
    fillMatrix(&down_gen, down_values, n, 0.05);

    const experts_max = 8;
    const Slab = struct {
        weights: cuda_context.DeviceBuffer,
        scales: cuda_context.DeviceBuffer,
        weight_table: cuda_context.DeviceBuffer,
        scale_table: cuda_context.DeviceBuffer,
        scalar_table: cuda_context.DeviceBuffer,

        /// One packed plane for `experts` matrices and the two `u64` tables and
        /// one f32 table a launch reads them through, each entry the expert's
        /// own base. A **different** per-tensor scale for every expert, so a
        /// kernel reading the wrong slot's scalar shows up in the product.
        fn init(
            device_stream: *const cuda_context.Stream,
            values: []const f32,
            rows: u32,
            cols: u32,
            expert_count: u32,
            scale_step: f32,
        ) !@This() {
            const matrix = @as(usize, rows) * cols;
            assert(values.len == matrix * expert_count);
            const packed_bytes = try std.heap.page_allocator.alloc(u8, matrix / 2 * expert_count);
            defer std.heap.page_allocator.free(packed_bytes);
            const scale_bytes = try std.heap.page_allocator.alloc(
                u8,
                matrix / nvfp4_block * expert_count,
            );
            defer std.heap.page_allocator.free(scale_bytes);
            for (0..expert_count) |expert| {
                quantizeMatrix(
                    values[expert * matrix ..][0..matrix],
                    rows,
                    cols,
                    packed_bytes[expert * matrix / 2 ..][0 .. matrix / 2],
                    scale_bytes[expert * matrix / nvfp4_block ..][0 .. matrix / nvfp4_block],
                );
            }
            const weights = try allocate(@intCast(packed_bytes.len));
            const scales = try allocate(@intCast(scale_bytes.len));
            const weight_table = try allocate(@as(u64, expert_count) * @sizeOf(u64));
            const scale_table = try allocate(@as(u64, expert_count) * @sizeOf(u64));
            const scalar_table = try allocate(@as(u64, expert_count) * @sizeOf(f32));
            try uploadAt(device_stream, &weights, 0, packed_bytes);
            try uploadAt(device_stream, &scales, 0, scale_bytes);
            var weight_bases: [experts_max]u64 = @splat(0);
            var scale_bases: [experts_max]u64 = @splat(0);
            var scalar_values: [experts_max]f32 = @splat(0);
            for (0..expert_count) |expert| {
                weight_bases[expert] = weights.pointer + expert * (matrix / 2);
                scale_bases[expert] = scales.pointer + expert * (matrix / nvfp4_block);
                scalar_values[expert] = weight_scale2 *
                    (1.0 + scale_step * @as(f32, @floatFromInt(expert)));
            }
            try uploadAt(
                device_stream,
                &weight_table,
                0,
                std.mem.sliceAsBytes(weight_bases[0..expert_count]),
            );
            try uploadAt(
                device_stream,
                &scale_table,
                0,
                std.mem.sliceAsBytes(scale_bases[0..expert_count]),
            );
            try uploadAt(
                device_stream,
                &scalar_table,
                0,
                std.mem.sliceAsBytes(scalar_values[0..expert_count]),
            );
            return .{
                .weights = weights,
                .scales = scales,
                .weight_table = weight_table,
                .scale_table = scale_table,
                .scalar_table = scalar_table,
            };
        }

        fn deinit(slab: *const @This()) void {
            slab.scalar_table.free();
            slab.scale_table.free();
            slab.weight_table.free();
            slab.scales.free();
            slab.weights.free();
        }
    };
    const gate = try Slab.init(stream, gate_values, n, k, experts, 0.5);
    defer gate.deinit();
    const up = try Slab.init(stream, up_values, n, k, experts, 0.25);
    defer up.deinit();
    const down = try Slab.init(stream, down_values, hidden_size, n, experts, 0.75);
    defer down.deinit();
    _ = &down;

    // The gathered activation: `tokens` rows read through a reversed row map,
    // whose last two rows are unowned - the padding the MMA multiplies and the
    // down stage drops.
    const values = try allocator.alloc(f32, @as(usize, tokens) * k);
    defer allocator.free(values);
    var input = Generator.init(input_seed ^ 0x1234_5678);
    fillMatrix(&input, values, k, 0.05);
    roundToBf16(values);
    const x = try allocateElements(f32, @as(u64, tokens) * k);
    defer x.raw.free();
    try uploadF32(stream, &x.raw, values);
    const row_index = try allocate(@as(u64, tokens) * @sizeOf(u32));
    defer row_index.free();
    var index: [tokens]u32 = undefined;
    for (&index, 0..) |*entry, row| {
        entry.* = if (row + 2 < tokens) tokens - 1 - @as(u32, @intCast(row)) else row_invalid;
    }
    try uploadAt(stream, &row_index, 0, std.mem.sliceAsBytes(index[0..]));

    const tile_expert = try allocate(@as(u64, blocks) * @sizeOf(u32));
    defer tile_expert.free();
    const tile_row_base = try allocate(@as(u64, blocks) * @sizeOf(u32));
    defer tile_row_base.free();
    const tile_rows_live = try allocate(@as(u64, blocks) * @sizeOf(u32));
    defer tile_rows_live.free();
    try uploadAt(stream, &tile_expert, 0, std.mem.sliceAsBytes(tile_expert_host[0..]));
    try uploadAt(stream, &tile_row_base, 0, std.mem.sliceAsBytes(tile_base_host[0..]));
    try uploadAt(stream, &tile_rows_live, 0, std.mem.sliceAsBytes(tile_live_host[0..]));

    const product_words = pack_nvfp4.activationFragmentWords(tokens, k);
    const product_scales = pack_nvfp4.activationScaleWords(tokens, k);
    const down_words = pack_nvfp4.activationFragmentWords(tokens, n);
    const down_scales = pack_nvfp4.activationScaleWords(tokens, n);

    for ([_]u32{ 1, 2 }) |terms| {
        // Each arm gets its own quantised activation, its own f32 plane and its
        // own fragments: the comparison is then between two launches, not
        // between a launch and itself.
        const Plane = struct {
            a_frag: typed.Buffer(typed.Fp4Pair),
            a_scale: typed.Buffer(typed.Ue4m3),
            gate_up: typed.Buffer(f32),
            down_frag: typed.Buffer(typed.Fp4Pair),
            down_scale: typed.Buffer(typed.Ue4m3),

            fn init(
                rows: u32,
                intermediate: u32,
                term_count: u32,
                product_word_count: u64,
                product_scale_count: u64,
                down_word_count: u64,
                down_scale_count: u64,
            ) !@This() {
                return .{
                    .a_frag = try allocateTypedBytes(
                        typed.Fp4Pair,
                        product_word_count * 4 * term_count,
                    ),
                    .a_scale = try allocateTypedBytes(
                        typed.Ue4m3,
                        product_scale_count * 4 * term_count,
                    ),
                    .gate_up = try allocateElements(
                        f32,
                        @as(u64, rows) * 2 * intermediate,
                    ),
                    .down_frag = try allocateTypedBytes(
                        typed.Fp4Pair,
                        down_word_count * 4 * term_count,
                    ),
                    .down_scale = try allocateTypedBytes(
                        typed.Ue4m3,
                        down_scale_count * 4 * term_count,
                    ),
                };
            }

            fn deinit(plane: *const @This()) void {
                plane.down_scale.raw.free();
                plane.down_frag.raw.free();
                plane.gate_up.raw.free();
                plane.a_scale.raw.free();
                plane.a_frag.raw.free();
            }
        };
        const unfused = try Plane.init(
            tokens,
            n,
            terms,
            product_words,
            product_scales,
            down_words,
            down_scales,
        );
        defer unfused.deinit();
        const fused = try Plane.init(
            tokens,
            n,
            terms,
            product_words,
            product_scales,
            down_words,
            down_scales,
        );
        defer fused.deinit();
        // Both f32 planes start at zero, so a row neither form writes - the
        // packing rows past `tile_rows_live` - reads back equal, and a kernel
        // that wrote one shows up as a difference rather than as whatever the
        // allocation held.
        const zeros = try allocator.alloc(f32, @as(usize, tokens) * 2 * n);
        defer allocator.free(zeros);
        @memset(zeros, 0);
        try uploadF32(stream, &unfused.gate_up.raw, zeros);
        try uploadF32(stream, &fused.gate_up.raw, zeros);

        // (a) The three launches the pair replaces: gate at column 0 of the
        // `[row][gate | up]` plane and up at `n`, then `silu * up` quantised.
        try launchQuantizeGatheredF32(
            &harness.kernels,
            stream,
            &x,
            &row_index,
            sub_tiles,
            k,
            &unfused.a_frag,
            &unfused.a_scale,
            terms,
        );
        const halves = [2]struct { slab: *const Slab, first: u32 }{
            .{ .slab = &gate, .first = 0 },
            .{ .slab = &up, .first = n },
        };
        for (halves) |half| {
            try launchGroupedGemmInPlace(
                &harness.kernels,
                stream,
                &unfused.a_frag,
                &unfused.a_scale,
                &half.slab.weight_table,
                &half.slab.scale_table,
                &half.slab.scalar_table,
                &tile_expert,
                &tile_row_base,
                &tile_rows_live,
                null,
                &unfused.gate_up,
                blocks,
                n,
                k,
                2 * n,
                half.first,
                terms,
            );
        }
        try launchSiluQuantize(
            &harness.kernels,
            stream,
            &unfused.gate_up,
            &row_index,
            sub_tiles,
            n,
            &unfused.down_frag,
            &unfused.down_scale,
            terms,
        );

        // (b) The pair: one launch, the same quantised activation, and the
        // product plane handed over only so it can be compared.
        try launchQuantizeGatheredF32(
            &harness.kernels,
            stream,
            &x,
            &row_index,
            sub_tiles,
            k,
            &fused.a_frag,
            &fused.a_scale,
            terms,
        );
        try launchGroupedGemmInPlacePair(
            &harness.kernels,
            stream,
            &fused.a_frag,
            &fused.a_scale,
            &gate.weight_table,
            &gate.scale_table,
            &gate.scalar_table,
            &up.weight_table,
            &up.scale_table,
            &up.scalar_table,
            &tile_expert,
            &tile_row_base,
            &tile_rows_live,
            &fused.gate_up,
            &fused.down_frag,
            &fused.down_scale,
            blocks,
            n,
            k,
            terms,
        );
        try stream.synchronize();

        const before = try allocator.alloc(u32, @as(usize, tokens) * 2 * n);
        defer allocator.free(before);
        const after = try allocator.alloc(u32, @as(usize, tokens) * 2 * n);
        defer allocator.free(after);
        try downloadSlice(stream, before, &unfused.gate_up.raw);
        try downloadSlice(stream, after, &fused.gate_up.raw);
        const product_differing = countDifferences(before, after);

        const codes = try allocator.alloc(u32, @intCast(down_words * terms));
        defer allocator.free(codes);
        const fused_codes = try allocator.alloc(u32, @intCast(down_words * terms));
        defer allocator.free(fused_codes);
        try downloadSlice(stream, codes, &unfused.down_frag.raw);
        try downloadSlice(stream, fused_codes, &fused.down_frag.raw);
        const code_differing = countDifferences(codes, fused_codes);

        const scale_words = try allocator.alloc(u32, @intCast(down_scales * terms));
        defer allocator.free(scale_words);
        const fused_scale_words = try allocator.alloc(u32, @intCast(down_scales * terms));
        defer allocator.free(fused_scale_words);
        try downloadSlice(stream, scale_words, &unfused.down_scale.raw);
        try downloadSlice(stream, fused_scale_words, &fused.down_scale.raw);
        const scale_differing = countDifferences(scale_words, fused_scale_words);

        std.debug.print(
            "  pair terms {d}, {d} blocks over {d} experts: {d} of {d} product words," ++
                " {d} of {d} code words and {d} of {d} scale words differ" ++
                " from the three launches\n",
            .{
                terms,
                blocks,
                experts,
                product_differing,
                before.len,
                code_differing,
                codes.len,
                scale_differing,
                scale_words.len,
            },
        );
        try std.testing.expectEqual(@as(usize, 0), product_differing);
        try std.testing.expectEqual(@as(usize, 0), code_differing);
        try std.testing.expectEqual(@as(usize, 0), scale_differing);
    }
}

/// Words that differ between two equal-length slices.
fn countDifferences(before: []const u32, after: []const u32) usize {
    assert(before.len == after.len);
    var differing: usize = 0;
    for (before, after) |left, right| {
        if (left != right) differing += 1;
    }
    return differing;
}

/// Every kernel of `moe.cu`, resolved once and launched many times.
pub const Kernels = struct {
    module: kernel.Module,
    router_logits: kernel.Function,
    shared_gemm: kernel.Function,
    shared_gemm_split: kernel.Function,
    router_topk: kernel.Function,
    router_row_topk: kernel.Function,
    /// `moe_router_rows_topk`: the same fusion over the decode form's `rows`.
    router_rows_topk: kernel.Function,
    /// `moe_route_resolve`: one layer's selected experts resolved to the
    /// grouped decode GEMV's records and a residency flag. See
    /// `launchRouteResolve`.
    route_resolve: kernel.Function,
    permute: kernel.Function,
    build_tiles: kernel.Function,
    quantize_gathered: kernel.Function,
    quantize_gathered_f32: kernel.Function,
    gather_frag: kernel.Function,
    grouped_gemm: kernel.Function,
    grouped_gemm_inplace: kernel.Function,
    grouped_gemm_inplace_pair: kernel.Function,
    silu_quantize: kernel.Function,
    scatter_rows: kernel.Function,
    combine: kernel.Function,
    dense_f32: kernel.Function,
    dense_f32_row: kernel.Function,
    dense_f32_row_staged: kernel.Function,
    /// `moe_dense_f32_gemm_row_staged` over `rows` activation rows in one
    /// launch, the `k + 1`-row verify form.
    dense_f32_row_rows: kernel.Function,
    dense_f32_rows: kernel.Function,
    gather_f32: kernel.Function,
    convert_f32: kernel.Function,
    convert_f32_rows: kernel.Function,
    silu_mul: kernel.Function,
    silu_split: kernel.Function,
    grouped_dequant_hmma: kernel.Function,
    grouped_dequant_hmma_pair: kernel.Function,

    pub fn init(image: []const u8) KernelError!Kernels {
        assert(image.len > 0);
        assert(image.len % 4 == 0);

        const module = try kernel.Module.load(image);
        const kernels = Kernels{
            .module = module,
            .router_logits = try module.function("moe_router_logits"),
            .shared_gemm = try module.function("moe_shared_gemm_bf16"),
            .shared_gemm_split = try module.function("moe_shared_gemm_bf16_split"),
            .router_topk = try module.function("moe_router_topk"),
            .router_row_topk = try module.function("moe_router_row_topk"),
            .router_rows_topk = try module.function("moe_router_rows_topk"),
            .route_resolve = try module.function("moe_route_resolve"),
            .permute = try module.function("moe_permute"),
            .build_tiles = try module.function("moe_build_tiles"),
            .quantize_gathered = try module.function("moe_quantize_gathered"),
            .quantize_gathered_f32 = try module.function("moe_quantize_gathered_f32"),
            .gather_frag = try module.function("moe_gather_frag"),
            .grouped_gemm = try module.function("moe_grouped_gemm"),
            .grouped_gemm_inplace = try module.function("moe_grouped_gemm_inplace"),
            .grouped_gemm_inplace_pair = try module.function("moe_grouped_gemm_inplace_pair"),
            .silu_quantize = try module.function("moe_silu_quantize"),
            .scatter_rows = try module.function("moe_scatter_rows"),
            .combine = try module.function("moe_combine"),
            .dense_f32 = try module.function("moe_dense_f32_gemm"),
            .dense_f32_row = try module.function("moe_dense_f32_gemm_row"),
            .dense_f32_row_staged = try module.function(
                "moe_dense_f32_gemm_row_staged",
            ),
            .dense_f32_row_rows = try module.function(
                "moe_dense_f32_gemm_row_rows",
            ),
            .dense_f32_rows = try module.function("moe_dense_f32_gemm_rows"),
            .gather_f32 = try module.function("moe_gather_f32"),
            .convert_f32 = try module.function("moe_convert_f32"),
            .convert_f32_rows = try module.function("moe_convert_f32_rows"),
            .silu_mul = try module.function("moe_silu_mul"),
            .silu_split = try module.function("moe_silu_split_bf16"),
            .grouped_dequant_hmma = try module.function("moe_grouped_dequant_hmma"),
            .grouped_dequant_hmma_pair = try module.function("moe_grouped_dequant_hmma_pair"),
        };
        // The dequantising grouped GEMM stages a bf16 weight tile and an f32
        // activation tile, so it needs more than the 48 KiB a block gets by
        // default. Raised once at load, before any launch.
        try kernels.grouped_dequant_hmma.setDynamicSharedBytes(dequant_shared_bytes);
        // The fused pair is the same block with the same tile, so it asks for
        // the same bytes; a fuse that grew the tile would fail here rather than
        // launch with a carve the kernel overruns.
        try kernels.grouped_dequant_hmma_pair.setDynamicSharedBytes(dequant_shared_bytes);
        return kernels;
    }

    pub fn deinit(kernels: *const Kernels) void {
        assert(@intFromPtr(kernels.module.handle) != 0);
        assert(@intFromPtr(kernels.grouped_gemm.handle) != 0);

        kernels.module.unload();
    }
};

/// Expert count rounded up to the 64-column router/logits tile.
pub fn paddedExperts(n_experts: u32) u32 {
    assert(n_experts > 0);
    assert(n_experts <= experts_total);

    return (n_experts + dense_columns - 1) / dense_columns * dense_columns;
}

/// Row tiles the grouped GEMM may need for `tokens`, padded per hit expert.
///
/// The true count is `sum ceil(count_e / 16)`: an expert's gathered rows are cut
/// into MMA row tiles, and a block takes **two consecutive tiles of the same
/// expert** (one weight stage serves both), so a block is only half full at an
/// expert's last odd tile. Pairing the tiles that already exist is what keeps
/// this bound - and every buffer, chunk and reservation sized from it -
/// unchanged: the block is a bound on concurrency, not a new padding rule.
pub fn tilesUpper(tokens: u32, top_k: u32, n_experts: u32) u32 {
    assert(tokens > 0);
    assert(top_k > 0);
    assert(n_experts > 0);

    const pairs = tokens * top_k;
    const hit_max = @min(n_experts, pairs);
    return (pairs + mma_rows - 1) / mma_rows + hit_max;
}

/// Gathered rows those tiles cover.
pub fn rowsUpper(tokens: u32, top_k: u32, n_experts: u32) u32 {
    const tiles = tilesUpper(tokens, top_k, n_experts);
    assert(tiles > 0);

    return tiles * mma_rows;
}

/// Gathered rows **one batch** of at most `capacity` experts can need.
///
/// The slab tier holds `capacity` experts at a time, so the engine's grouped
/// launch is per batch and its gathered row space is reused: this is the bound
/// the batch's activation, fragment and product buffers are sized by, and it is
/// `capacity` padding rows per expert rather than `n_experts`.
/// `rowsUpper` is the whole layer's bound, which is what the layer's *schedule*
/// (index, destinations and tile maps for every batch) is sized by.
pub fn batchRowsUpper(tokens: u32, top_k: u32, capacity: u32) u32 {
    assert(tokens > 0);
    assert(top_k > 0);
    assert(capacity > 0 and capacity <= top_k);

    const pairs = tokens * top_k;
    const padded = pairs + capacity * (mma_rows - 1);
    return (padded + mma_rows - 1) / mma_rows * mma_rows;
}

/// Launches the router logits GEMM.
pub fn launchRouterLogits(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    x: *const cuda_context.DeviceBuffer,
    gate: *const cuda_context.DeviceBuffer,
    logits: *const cuda_context.DeviceBuffer,
    tokens: u32,
    n_padded: u32,
    k_cols: u32,
) KernelError!void {
    assert(tokens > 0);
    assert(n_padded > 0 and n_padded % dense_columns == 0);
    assert(k_cols % 32 == 0);
    assert(logits.bytes >= @as(u64, tokens) * n_padded * 4);

    var x_pointer = x.pointer;
    var gate_pointer = gate.pointer;
    var logits_pointer = logits.pointer;
    var m_rows: i32 = @intCast(tokens);
    var columns: i32 = @intCast(n_padded);
    var contraction: i32 = @intCast(k_cols);
    var arguments = [_]?*anyopaque{
        &x_pointer,
        &gate_pointer,
        &logits_pointer,
        &m_rows,
        &columns,
        &contraction,
    };
    const grid = [3]u32{
        n_padded / dense_columns,
        (tokens + router_rows - 1) / router_rows,
        1,
    };
    try kernels.router_logits.launch(
        grid,
        .{ router_threads, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Launches a shared-expert GEMM on the bf16 tensor cores: `c = a x b^T`.
///
/// Both operands are bf16 as the checkpoint ships them and the MMA accumulates
/// in f32, so this is the same arithmetic as the FFMA path with a different
/// accumulation order. `n_cols` must be a whole 64-column tile and `k_cols` a
/// whole 32-deep copy step, which 1280x2560 and 2560x640 both are.
pub fn launchSharedGemm(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    a: *const cuda_context.DeviceBuffer,
    b: *const cuda_context.DeviceBuffer,
    c: *const cuda_context.DeviceBuffer,
    rows: u32,
    n_cols: u32,
    k_cols: u32,
) KernelError!void {
    assert(rows > 0);
    assert(n_cols > 0 and n_cols % dense_columns == 0);
    assert(k_cols % bf16_k_step == 0);
    assert(a.bytes >= @as(u64, rows) * k_cols * 2);
    assert(c.bytes >= @as(u64, rows) * n_cols * 4);

    var a_pointer = a.pointer;
    var b_pointer = b.pointer;
    var c_pointer = c.pointer;
    var row_count: i32 = @intCast(rows);
    var columns: i32 = @intCast(n_cols);
    var contraction: i32 = @intCast(k_cols);
    var arguments = [_]?*anyopaque{
        &a_pointer,
        &b_pointer,
        &c_pointer,
        &row_count,
        &columns,
        &contraction,
    };
    try kernels.shared_gemm.launch(
        .{ n_cols / dense_columns, (rows + router_rows - 1) / router_rows, 1 },
        .{ router_threads, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Launches the shared-expert down GEMM with the f32 activation given as a
/// high/low bf16 pair: `c = (a_high + a_low) x b^T`, both products into one f32
/// accumulator. Together the terms carry 2^-18 relative of the f32 value, so
/// the operand keeps sixteen mantissa bits on a kernel whose input dtype has
/// eight.
pub fn launchSharedGemmSplit(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    a_high: *const cuda_context.DeviceBuffer,
    a_low: *const cuda_context.DeviceBuffer,
    b: *const cuda_context.DeviceBuffer,
    c: *const cuda_context.DeviceBuffer,
    rows: u32,
    n_cols: u32,
    k_cols: u32,
) KernelError!void {
    assert(rows > 0);
    assert(n_cols > 0 and n_cols % dense_columns == 0);
    assert(k_cols % bf16_k_step == 0);
    assert(a_high.bytes >= @as(u64, rows) * k_cols * 2);
    assert(a_low.bytes == a_high.bytes);
    assert(c.bytes >= @as(u64, rows) * n_cols * 4);

    var high_pointer = a_high.pointer;
    var low_pointer = a_low.pointer;
    var b_pointer = b.pointer;
    var c_pointer = c.pointer;
    var row_count: i32 = @intCast(rows);
    var columns: i32 = @intCast(n_cols);
    var contraction: i32 = @intCast(k_cols);
    var arguments = [_]?*anyopaque{
        &high_pointer,
        &low_pointer,
        &b_pointer,
        &c_pointer,
        &row_count,
        &columns,
        &contraction,
    };
    try kernels.shared_gemm_split.launch(
        .{ n_cols / dense_columns, (rows + router_rows - 1) / router_rows, 1 },
        .{ router_threads, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Launches the router softmax + top-k selection.
pub fn launchRouterTopk(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    logits: *const cuda_context.DeviceBuffer,
    indices: *const cuda_context.DeviceBuffer,
    weights: *const cuda_context.DeviceBuffer,
    tokens: u32,
    logit_stride: u32,
    n_experts: u32,
    top_k: u32,
) KernelError!void {
    assert(tokens > 0);
    assert(top_k > 0 and top_k <= n_experts);
    assert(n_experts <= experts_total);
    assert(indices.bytes >= @as(u64, tokens) * top_k * 4);

    var logits_pointer = logits.pointer;
    var indices_pointer = indices.pointer;
    var weights_pointer = weights.pointer;
    var stride: i32 = @intCast(logit_stride);
    var experts: i32 = @intCast(n_experts);
    var slots: i32 = @intCast(top_k);
    var arguments = [_]?*anyopaque{
        &logits_pointer,
        &indices_pointer,
        &weights_pointer,
        &stride,
        &experts,
        &slots,
    };
    try kernels.router_topk.launch(
        .{ tokens, 1, 1 },
        .{ router_topk_threads, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Launches the decode router pair - the one-row logits GEMM and the top-k -
/// as **one** launch (`moe_router_row_topk`).
///
/// The grid is `launchDenseF32Row`'s own, so the logits are the staged kernel's
/// bits; the last block to arrive runs the top-k over them. `arrived` is the
/// `u32[1]` counter the blocks count themselves into; the owner clears it
/// before returning, so it reads zero at every launch. Only the decode shape
/// reaches this: `tokens == 1`, and `n_experts <= 512` (`experts_total`),
/// `top_k <= 16` - the one-warp form's register slots - are the kernel's own
/// guards and are asserted here.
pub fn launchRouterRowTopk(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    a: *const cuda_context.DeviceBuffer,
    b: *const cuda_context.DeviceBuffer,
    logits: *const cuda_context.DeviceBuffer,
    indices: *const cuda_context.DeviceBuffer,
    weights: *const cuda_context.DeviceBuffer,
    arrived: *const cuda_context.DeviceBuffer,
    epilogue_scale: f32,
    n_cols: u32,
    k_cols: u32,
    top_k: u32,
) KernelError!void {
    assert(n_cols > 0);
    assert(n_cols <= experts_total);
    assert(top_k > 0 and top_k <= n_cols);
    assert(top_k <= router_row_topk_max);
    assert(k_cols % mma_rows == 0);
    assert(k_cols % 8 == 0);
    assert(a.bytes >= @as(u64, k_cols) * 4);
    assert(b.bytes >= @as(u64, n_cols) * k_cols * 2);
    assert(logits.bytes >= @as(u64, n_cols) * 4);
    assert(indices.bytes >= @as(u64, top_k) * 4);
    assert(weights.bytes >= @as(u64, top_k) * 4);
    assert(arrived.bytes >= 4);

    var a_pointer = a.pointer;
    var b_pointer = b.pointer;
    var scale = epilogue_scale;
    var logits_pointer = logits.pointer;
    var indices_pointer = indices.pointer;
    var weights_pointer = weights.pointer;
    var arrived_pointer = arrived.pointer;
    var columns: i32 = @intCast(n_cols);
    var contraction: i32 = @intCast(k_cols);
    var slots: i32 = @intCast(top_k);
    var arguments = [_]?*anyopaque{
        &a_pointer,
        &b_pointer,
        &scale,
        &logits_pointer,
        &indices_pointer,
        &weights_pointer,
        &arrived_pointer,
        &columns,
        &contraction,
        &slots,
    };
    assert(arguments.len == 10);

    const grid = [3]u32{
        (n_cols + dense_row_staged_columns - 1) / dense_row_staged_columns,
        1,
        1,
    };
    try kernels.router_row_topk.launch(
        grid,
        .{ dense_row_staged_threads, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Launches the **rows** router pair - the row-batched logits GEMM and one
/// warp's top-k a row - as **one** launch (`moe_router_rows_topk`).
///
/// The `k + 1`-row verify form of `launchRouterRowTopk`: the grid is
/// `launchDenseF32RowRows`'s own and the logits are its bits, and the last block
/// to arrive runs `moe_router_topk`'s selection over each row. It replaces the
/// two launches the decode form runs at `tokens > 1` (`launchDenseF32RowRows`
/// then `launchRouterTopk`), saving the second launch's transition and the
/// block-kernel selection's own time.
///
/// `arrived` is the `u32[1]` counter the blocks count themselves into; the owner
/// clears it before returning, so it reads zero at every launch. `c` is
/// `[rows][n_cols]`, `indices`/`weights` are `[rows][top_k]`.
pub fn launchRouterRowsTopk(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    a: *const cuda_context.DeviceBuffer,
    b: *const cuda_context.DeviceBuffer,
    logits: *const cuda_context.DeviceBuffer,
    indices: *const cuda_context.DeviceBuffer,
    weights: *const cuda_context.DeviceBuffer,
    arrived: *const cuda_context.DeviceBuffer,
    epilogue_scale: f32,
    rows: u32,
    n_cols: u32,
    k_cols: u32,
    top_k: u32,
) KernelError!void {
    assert(rows > 1);
    assert(rows <= dense_row_rows_max);
    assert(n_cols > 0);
    assert(n_cols <= experts_total);
    assert(top_k > 0 and top_k <= n_cols);
    assert(top_k <= router_row_topk_max);
    assert(k_cols % mma_rows == 0);
    assert(k_cols % 8 == 0);
    assert(a.bytes >= @as(u64, rows) * k_cols * 4);
    assert(b.bytes >= @as(u64, n_cols) * k_cols * 2);
    assert(logits.bytes >= @as(u64, rows) * n_cols * 4);
    assert(indices.bytes >= @as(u64, rows) * top_k * 4);
    assert(weights.bytes >= @as(u64, rows) * top_k * 4);
    assert(arrived.bytes >= 4);

    var a_pointer = a.pointer;
    var b_pointer = b.pointer;
    var scale = epilogue_scale;
    var logits_pointer = logits.pointer;
    var indices_pointer = indices.pointer;
    var weights_pointer = weights.pointer;
    var arrived_pointer = arrived.pointer;
    var columns: i32 = @intCast(n_cols);
    var contraction: i32 = @intCast(k_cols);
    var slots: i32 = @intCast(top_k);
    var row_count: i32 = @intCast(rows);
    var arguments = [_]?*anyopaque{
        &a_pointer,
        &b_pointer,
        &scale,
        &logits_pointer,
        &indices_pointer,
        &weights_pointer,
        &arrived_pointer,
        &columns,
        &contraction,
        &slots,
        &row_count,
    };
    assert(arguments.len == 11);

    const grid = [3]u32{
        (n_cols + dense_row_staged_columns - 1) / dense_row_staged_columns,
        1,
        1,
    };
    try kernels.router_rows_topk.launch(
        grid,
        .{ dense_row_staged_threads, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Everything `moe_route_resolve` reads and writes for one decode layer - one
/// token (`tokens == 1`) or a verify's rows (`tokens` 2..=`dense_row_rows_max`).
///
/// The five tables and the three pointers are the caller's; the tier's two
/// device regions (`hot_base`, `pool_base`, `slot_stride`, `hot_slots`) are
/// what turns a slot number into an address, exactly as
/// `multi.ExpertTier.deviceSlot` does on the host.
pub const RouteResolve = struct {
    /// u32 `[tokens * top_k]`: the selected expert ids, row-major, written by
    /// the router's top-k.
    indices: *const cuda_context.DeviceBuffer,
    /// u32 `[layers * owners]`: the tier's residency directory, `no_slot` where
    /// this rank holds nothing. `no_slot` is `route_no_slot`.
    dir: *const cuda_context.DeviceBuffer,
    /// f32 `[layers * owners * 2]`: gate/up and down `weight_scale_2`.
    scale2: *const cuda_context.DeviceBuffer,
    /// u64 `[layers * route_extents]`: the twelve intra-slab extents of the
    /// layer's layout.
    extents: *const cuda_context.DeviceBuffer,
    hot_base: u64,
    pool_base: u64,
    slot_stride: u64,
    hot_slots: u32,
    /// The layer's offset inside the tier's own layer range.
    local_layer: u32,
    /// Experts per layer the directory is addressed by.
    owners: u32,
    /// f32 `[tokens, hidden]`: the layer's activation rows (`stream_in`).
    x: *const cuda_context.DeviceBuffer,
    /// f32 `[tokens * top_k, intermediate]`: the fused gate/up products.
    act: *const cuda_context.DeviceBuffer,
    /// f32 `[combine_rows * tokens, hidden]`: the down product, at `dst_row`.
    expert_out: *const cuda_context.DeviceBuffer,
    /// `[top_k]` `F32GroupPair` (one token) or `[tokens * top_k]`
    /// `F32GroupPairRows` (rows) records: the fused gate/up table.
    pairs: *const cuda_context.DeviceBuffer,
    /// `[top_k]` `F32Group` (one token) or `[tokens * top_k]` `F32GroupRows`
    /// (rows) records: the down table.
    groups: *const cuda_context.DeviceBuffer,
    /// One token: u32 `[1 + top_k]` - `miss_flag` then the resolved slot per
    /// router slot. Rows: u32 `[2 + distinct]` - `miss_flag`, distinct expert
    /// count, then the resolved slot per distinct expert ascending (the
    /// widest record is `2 + tokens * top_k` words).
    status: *const cuda_context.DeviceBuffer,
    hidden: u32,
    intermediate: u32,
    top_k: u32,
    /// `.expert` (`true`) addresses the down product by expert id, `.slot`
    /// (`false`) by router slot: `CombineLayout`'s own choice, which the
    /// caller reads off the state rather than deciding here.
    expert_layout: bool,
    /// Rows the route covers: 1 for the decode step, 2..=`dense_row_rows_max`
    /// for a verify. A rows route resolves to the union group table.
    tokens: u32 = 1,
    /// u32 `[2][tokens * top_k]`: the layer's route-pair table the rows group
    /// records point into (sources then destinations) - the region the eager
    /// path uploads from `planRoutedPairs`. Required for `tokens > 1`.
    route_table: ?*const cuda_context.DeviceBuffer = null,
};

/// Threads `moe_route_resolve` may run one row of: one thread per selected
/// expert, which is the router's own top-k bound. A rows route launches
/// `route_rows_threads` instead, one thread per (token, slot) pair.
pub const route_resolve_max_topk: u32 = router_row_topk_max;

/// Threads one rows resolve runs: one per route pair (`dense_row_rows_max *
/// route_resolve_max_topk` = 144, rounded to a whole warp). `moe.cu`'s
/// `route_rows_threads` asserts the same bound.
pub const route_rows_threads: u32 = 160;

/// Records a slot the directory holds nothing for: the same value
/// `multi.no_slot` holds, which is the residency bit the resolver tests.
pub const route_no_slot: u32 = 0xFFFF_FFFF;

/// Twelve extents one layer's slab image carries: `weights/shard.zig`'s
/// `slab_record_max` (`SlabMeta.extents.len`). The resolver reads six of them -
/// gate, up and down, each its packed weights and its block scales - and the
/// table is one row a layer because every expert of a layer has the same
/// in-image layout (`shard.requireSameLayout`).
pub const route_extents: u32 = 12;

/// Launches `moe_route_resolve`: one block that resolves one layer's route to
/// the grouped decode GEMV's two tables and a residency flag - `top_k` threads
/// for one decode token, `route_rows_threads` for a verify's `tokens` rows.
///
/// **What it replaces.** The eager path reads the route back to the host,
/// sorts it there (`planRoutedPairs`), walks the tier's metadata
/// (`provider.slab`), builds these same records in pinned host memory and
/// copies both tables to the device. The resolver writes the records the
/// grouped GEMV would have been handed, so the host neither builds a table nor
/// copies one: what it reads back is the status record (the residency flag and
/// the slot numbers the accounting and the read markers need).
///
/// **Rows.** For `tokens > 1` it writes the union group table the row-batched
/// grouped GEMV reads, one record per distinct expert, plus the route-pair
/// table (`route_table`) the records point into; `status` is `[miss, distinct,
/// slots...]`.
///
/// **Not the router.** The ids are an input (`indices`), so the router, its
/// top-k and the expert set are unchanged; this is a table build, not a second
/// routing.
pub fn launchRouteResolve(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    args: RouteResolve,
) KernelError!void {
    assert(args.tokens >= 1 and args.tokens <= dense_row_rows_max);
    assert(args.top_k > 0 and args.top_k <= route_resolve_max_topk);
    assert(args.tokens * args.top_k <= route_rows_threads);
    assert(args.owners > 0);
    assert(args.hidden > 0 and args.intermediate > 0);
    assert(args.slot_stride > 0);
    const pair_count: u64 = @as(u64, args.tokens) * args.top_k;
    assert(args.indices.bytes >= pair_count * 4);
    assert(args.dir.bytes >=
        @as(u64, args.local_layer + 1) * args.owners * 4);
    assert(args.scale2.bytes >=
        @as(u64, args.local_layer + 1) * args.owners * 2 * 4);
    assert(args.extents.bytes >=
        @as(u64, args.local_layer + 1) * route_extents * 8);
    assert(args.x.bytes >= @as(u64, args.tokens) * args.hidden * 4);
    assert(args.act.bytes >=
        pair_count * args.intermediate * 4);
    const combine_rows: u64 = if (args.expert_layout)
        args.owners
    else
        args.top_k;
    assert(args.expert_out.bytes >= combine_rows * args.tokens * args.hidden * 4);
    if (args.tokens == 1) {
        assert(args.pairs.bytes >= pair_count * gemv.f32_group_pair_bytes);
        assert(args.pairs.pointer % @alignOf(gemv.F32GroupPair) == 0);
        assert(args.groups.bytes >= pair_count * gemv.f32_group_bytes);
        assert(args.groups.pointer % @alignOf(gemv.F32Group) == 0);
        assert(args.status.bytes >= (pair_count + 1) * 4);
    } else {
        assert(args.pairs.bytes >= pair_count * gemv.f32_group_pair_rows_bytes);
        assert(args.pairs.pointer % @alignOf(gemv.F32GroupPairRows) == 0);
        assert(args.groups.bytes >= pair_count * gemv.f32_group_rows_bytes);
        assert(args.groups.pointer % @alignOf(gemv.F32GroupRows) == 0);
        assert(args.status.bytes >= (pair_count + 2) * 4);
        const table = args.route_table orelse unreachable;
        assert(table.bytes >= pair_count * 2 * 4);
    }
    assert(@intFromPtr(stream.handle) != 0);

    var indices = args.indices.pointer;
    var dir = args.dir.pointer;
    var scale2 = args.scale2.pointer;
    var extents = args.extents.pointer;
    var hot_base = args.hot_base;
    var pool_base = args.pool_base;
    var slot_stride = args.slot_stride;
    var hot_slots: c_int = @intCast(args.hot_slots);
    var local_layer: c_int = @intCast(args.local_layer);
    var owners: c_int = @intCast(args.owners);
    var x = args.x.pointer;
    var act = args.act.pointer;
    var expert_out = args.expert_out.pointer;
    var pairs = args.pairs.pointer;
    var groups = args.groups.pointer;
    var status = args.status.pointer;
    var hidden: c_int = @intCast(args.hidden);
    var intermediate: c_int = @intCast(args.intermediate);
    var top_k: c_int = @intCast(args.top_k);
    var expert_layout: c_int = if (args.expert_layout) 1 else 0;
    var tokens: c_int = @intCast(args.tokens);
    var route_table: u64 = if (args.route_table) |table| table.pointer else 0;
    var arguments = [_]?*anyopaque{
        &indices,
        &dir,
        &scale2,
        &extents,
        &hot_base,
        &pool_base,
        &slot_stride,
        &hot_slots,
        &local_layer,
        &owners,
        &x,
        &act,
        &expert_out,
        &pairs,
        &groups,
        &status,
        &hidden,
        &intermediate,
        &top_k,
        &expert_layout,
        &tokens,
        &route_table,
    };
    assert(arguments.len == 22);
    try kernels.route_resolve.launch(
        .{ 1, 1, 1 },
        .{ if (args.tokens == 1) args.top_k else route_rows_threads, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Launches the stable expert sort.
pub fn launchPermute(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    indices: *const cuda_context.DeviceBuffer,
    tokens: u32,
    top_k: u32,
    n_experts: u32,
    row_index: *const cuda_context.DeviceBuffer,
    assign_pos: *const cuda_context.DeviceBuffer,
    expert_offsets: *const cuda_context.DeviceBuffer,
    expert_counts: *const cuda_context.DeviceBuffer,
    capacity_rows: u32,
) KernelError!void {
    assert(tokens > 0);
    assert(top_k > 0);
    assert(n_experts > 0 and n_experts <= experts_total);
    assert(capacity_rows >= rowsUpper(tokens, top_k, n_experts));
    assert(row_index.bytes >= @as(u64, capacity_rows) * 4);
    assert(expert_offsets.bytes >= @as(u64, n_experts + 1) * 4);

    var indices_pointer = indices.pointer;
    var row_pointer = row_index.pointer;
    var pos_pointer = assign_pos.pointer;
    var offset_pointer = expert_offsets.pointer;
    var count_pointer = expert_counts.pointer;
    var m_rows: i32 = @intCast(tokens);
    var slots: i32 = @intCast(top_k);
    var experts: i32 = @intCast(n_experts);
    var capacity: i32 = @intCast(capacity_rows);
    var arguments = [_]?*anyopaque{
        &indices_pointer,
        &m_rows,
        &slots,
        &experts,
        &row_pointer,
        &pos_pointer,
        &offset_pointer,
        &count_pointer,
        &capacity,
    };
    try kernels.permute.launch(
        .{ 1, 1, 1 },
        .{ permute_threads, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Launches the per-row-tile expert map.
pub fn launchBuildTiles(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    expert_offsets: *const cuda_context.DeviceBuffer,
    expert_counts: *const cuda_context.DeviceBuffer,
    n_experts: u32,
    tiles: u32,
    tile_expert: *const cuda_context.DeviceBuffer,
    tile_row_base: *const cuda_context.DeviceBuffer,
    tile_rows_live: *const cuda_context.DeviceBuffer,
) KernelError!void {
    assert(n_experts > 0 and n_experts <= experts_total);
    assert(tiles > 0);
    assert(tile_expert.bytes >= @as(u64, tiles) * 4);

    var offset_pointer = expert_offsets.pointer;
    var count_pointer = expert_counts.pointer;
    var expert_pointer = tile_expert.pointer;
    var base_pointer = tile_row_base.pointer;
    var live_pointer = tile_rows_live.pointer;
    var experts: i32 = @intCast(n_experts);
    var total: i32 = @intCast(tiles);
    var arguments = [_]?*anyopaque{
        &offset_pointer,
        &count_pointer,
        &experts,
        &total,
        &expert_pointer,
        &base_pointer,
        &live_pointer,
    };
    try kernels.build_tiles.launch(
        .{ 1, 1, 1 },
        .{ permute_threads, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Asserts at compile time that `function`'s parameter `index` is
/// `*const Buffer(T)`.
///
/// This is the witness that the dtype check exists. I-052's lesson, learned
/// twice: a guard whose *absence* is undetectable is not a guard. The check
/// below is a type, so nobody can see it fail at run time — which means the type
/// has to be asserted somewhere, or a later lane can widen a parameter back to
/// `*const DeviceBuffer`, delete the whole protection with one line, and leave
/// every test green.
fn expectTaggedParameter(
    comptime function: anytype,
    comptime index: usize,
    comptime T: type,
) void {
    const info = @typeInfo(@TypeOf(function)).@"fn";
    assert(index < info.params.len);
    assert(info.params[index].type != null);
    const actual = info.params[index].type.?;
    if (actual != *const Buffer(T)) {
        @compileError(
            "parameter " ++ std.fmt.comptimePrint("{d}", .{index}) ++
                " of this launch wrapper is " ++ @typeName(actual) ++
                ", not *const Buffer(" ++ @typeName(T) ++ "): the dtype " ++
                "check I-079 added has been removed",
        );
    }
}

test "the routed quantisers and both grouped MMAs keep their dtype tags" {
    // The parameter lists `moe_quantize_gathered`'s defect produced. Each entry
    // names the buffer whose dtype was or could have been wrong; if any of these
    // types is loosened the build fails here, by name, instead of the engine
    // reading an f32 buffer as bf16 forty-eight layers later.
    expectTaggedParameter(launchQuantizeGathered, 2, typed.Bf16);
    expectTaggedParameter(launchQuantizeGathered, 6, typed.Fp4Pair);
    expectTaggedParameter(launchQuantizeGathered, 7, typed.Ue4m3);
    expectTaggedParameter(launchQuantizeGatheredF32, 2, f32);
    expectTaggedParameter(launchQuantizeGatheredF32, 6, typed.Fp4Pair);
    expectTaggedParameter(launchQuantizeGatheredF32, 7, typed.Ue4m3);
    expectTaggedParameter(launchGatherFragment, 2, typed.Fp4Pair);
    expectTaggedParameter(launchGatherFragment, 3, typed.Ue4m3);
    expectTaggedParameter(launchGatherFragment, 8, typed.Fp4Pair);
    expectTaggedParameter(launchGatherFragment, 9, typed.Ue4m3);
    expectTaggedParameter(launchGroupedGemm, 2, typed.Fp4Pair);
    expectTaggedParameter(launchGroupedGemm, 3, typed.Ue4m3);
    expectTaggedParameter(launchGroupedGemm, 10, f32);
    expectTaggedParameter(launchGroupedGemmInPlace, 2, typed.Fp4Pair);
    expectTaggedParameter(launchGroupedGemmInPlace, 3, typed.Ue4m3);
    expectTaggedParameter(launchGroupedGemmInPlace, 11, f32);
    expectTaggedParameter(launchGroupedGemmInPlacePair, 2, typed.Fp4Pair);
    expectTaggedParameter(launchGroupedGemmInPlacePair, 3, typed.Ue4m3);
    expectTaggedParameter(launchGroupedGemmInPlacePair, 14, typed.Fp4Pair);
    expectTaggedParameter(launchGroupedGemmInPlacePair, 15, typed.Ue4m3);
    expectTaggedParameter(launchSiluQuantize, 2, f32);
    expectTaggedParameter(launchSiluQuantize, 6, typed.Fp4Pair);
    expectTaggedParameter(launchSiluQuantize, 7, typed.Ue4m3);
    expectTaggedParameter(launchScatterRows, 2, f32);
    expectTaggedParameter(launchScatterRows, 6, f32);
}

test "the fragment gather leaves the quantiser's own words" {
    // The claim the mechanism rests on: quantising a slice's token rows **once**
    // and gathering a entry's rows out of that plane produces the fragment the
    // gathered quantiser writes - every word, every scale byte, at the same
    // index - so the products that read it are unchanged and the change owes
    // byte-identity rather than a tolerance (`MOE-LAUNCHES.md`).
    const allocator = std.testing.allocator;
    var harness = try Harness.open();
    defer harness.close();

    const tokens: u32 = 64;
    const k_cols: u32 = hidden_size;
    const terms: u32 = 2;
    const tiles: u32 = 4;
    const rows: u32 = tiles * mma_rows;
    assert(tokens % mma_rows == 0);

    const source = try allocator.alloc(f32, @as(usize, tokens) * k_cols);
    defer allocator.free(source);
    var gen = Generator.init(input_seed ^ 0x51ed_2701);
    for (source) |*value| {
        value.* = gen.signed();
    }
    const plane = try allocateElements(f32, source.len);
    defer plane.raw.free();
    try uploadF32(&harness.stream, &plane.raw, source);

    // The slice's token rows in order, and one entry's gather out of them: a
    // gathered index repeats rows and skips others, exactly as a route does.
    const identity = try allocator.alloc(u32, tokens);
    defer allocator.free(identity);
    const gathered = try allocator.alloc(u32, rows);
    defer allocator.free(gathered);
    for (identity, 0..) |*entry, index| {
        entry.* = @intCast(index);
    }
    for (gathered, 0..) |*entry, index| {
        entry.* = @intCast((7 * index + 3) % tokens);
    }
    const identity_index = try allocate(@as(u64, tokens) * @sizeOf(u32));
    defer identity_index.free();
    const gathered_index = try allocate(@as(u64, rows) * @sizeOf(u32));
    defer gathered_index.free();
    try uploadAt(&harness.stream, &identity_index, 0, std.mem.sliceAsBytes(identity));
    try uploadAt(&harness.stream, &gathered_index, 0, std.mem.sliceAsBytes(gathered));

    const token_frag = try allocateTypedBytes(
        typed.Fp4Pair,
        pack_nvfp4.activationFragmentWords(tokens, k_cols) * 4 * terms,
    );
    defer token_frag.raw.free();
    const token_scale = try allocateTypedBytes(
        typed.Ue4m3,
        pack_nvfp4.activationScaleWords(tokens, k_cols) * 4 * terms,
    );
    defer token_scale.raw.free();
    const direct_frag = try allocateTypedBytes(
        typed.Fp4Pair,
        pack_nvfp4.activationFragmentWords(rows, k_cols) * 4 * terms,
    );
    defer direct_frag.raw.free();
    const direct_scale = try allocateTypedBytes(
        typed.Ue4m3,
        pack_nvfp4.activationScaleWords(rows, k_cols) * 4 * terms,
    );
    defer direct_scale.raw.free();
    const moved_frag = try allocateTypedBytes(
        typed.Fp4Pair,
        pack_nvfp4.activationFragmentWords(rows, k_cols) * 4 * terms,
    );
    defer moved_frag.raw.free();
    const moved_scale = try allocateTypedBytes(
        typed.Ue4m3,
        pack_nvfp4.activationScaleWords(rows, k_cols) * 4 * terms,
    );
    defer moved_scale.raw.free();

    // Once a slice, over the slice's own rows ...
    try launchQuantizeGatheredF32(
        &harness.kernels,
        &harness.stream,
        &plane,
        &identity_index,
        tokens / mma_rows,
        k_cols,
        &token_frag,
        &token_scale,
        terms,
    );
    // ... against the gathered quantisation of the same rows, which is what the
    // engine runs today ...
    try launchQuantizeGatheredF32(
        &harness.kernels,
        &harness.stream,
        &plane,
        &gathered_index,
        tiles,
        k_cols,
        &direct_frag,
        &direct_scale,
        terms,
    );
    // ... and the gather that is meant to stand in for it.
    try launchGatherFragment(
        &harness.kernels,
        &harness.stream,
        &token_frag,
        &token_scale,
        tokens,
        &gathered_index,
        tiles,
        k_cols,
        &moved_frag,
        &moved_scale,
        terms,
    );
    try harness.stream.synchronize();

    const frag_words: usize =
        @intCast(pack_nvfp4.activationFragmentWords(rows, k_cols) * terms);
    const scale_words: usize =
        @intCast(pack_nvfp4.activationScaleWords(rows, k_cols) * terms);
    const direct_frag_words = try allocator.alloc(u32, frag_words);
    defer allocator.free(direct_frag_words);
    const moved_frag_words = try allocator.alloc(u32, frag_words);
    defer allocator.free(moved_frag_words);
    try downloadSlice(&harness.stream, direct_frag_words, &direct_frag.raw);
    try downloadSlice(&harness.stream, moved_frag_words, &moved_frag.raw);
    const direct_scale_words = try allocator.alloc(u32, scale_words);
    defer allocator.free(direct_scale_words);
    const moved_scale_words = try allocator.alloc(u32, scale_words);
    defer allocator.free(moved_scale_words);
    try downloadSlice(&harness.stream, direct_scale_words, &direct_scale.raw);
    try downloadSlice(&harness.stream, moved_scale_words, &moved_scale.raw);

    // Bit-identity, word for word: a moved word that differs is a wrong
    // address, not a rounding.
    var differing: usize = 0;
    for (direct_frag_words, moved_frag_words) |expected, actual| {
        if (expected != actual) differing += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), differing);
    differing = 0;
    for (direct_scale_words, moved_scale_words) |expected, actual| {
        if (expected != actual) differing += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), differing);
}

/// Launches the gathered activation quantiser over **bf16** activation rows:
/// the fixture block's dtype (`Stage.x`). The engine's `stream_in` is f32 and
/// takes `launchQuantizeGatheredF32`; the two read the same tile and write the
/// same fragment, so only the row load differs.
pub fn launchQuantizeGathered(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    x: *const Buffer(typed.Bf16),
    row_index: *const cuda_context.DeviceBuffer,
    tiles: u32,
    k_cols: u32,
    frag: *const Buffer(typed.Fp4Pair),
    scales: *const Buffer(typed.Ue4m3),
    terms: u32,
) KernelError!void {
    assert(tiles > 0);
    assert(k_cols % nvfp4_k == 0);
    // The rows are named by `row_index`, so the only bound this can state is
    // one bf16 row of `k_cols` elements. The stride is the buffer's own element
    // size, so this assertion cannot disagree with the dtype the kernel reads —
    // and the f32 row buffer that used to reach this launch does not get this
    // far: `*const Buffer(typed.Bf16)` is not `*const Buffer(f32)`.
    assert(x.raw.bytes >= @as(u64, k_cols) * Buffer(typed.Bf16).element_bytes);

    return launchQuantizeGatheredWith(
        &kernels.quantize_gathered,
        stream,
        &x.raw,
        row_index,
        tiles,
        k_cols,
        &frag.raw,
        &scales.raw,
        terms,
    );
}

/// The same launch over **f32** activation rows: `model/state.zig`'s
/// `stream_in`, which is the dtype every other MoE operand is in.
pub fn launchQuantizeGatheredF32(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    x: *const Buffer(f32),
    row_index: *const cuda_context.DeviceBuffer,
    tiles: u32,
    k_cols: u32,
    frag: *const Buffer(typed.Fp4Pair),
    scales: *const Buffer(typed.Ue4m3),
    terms: u32,
) KernelError!void {
    assert(tiles > 0);
    assert(k_cols % nvfp4_k == 0);
    // Read through `row_index`, so one f32 row is the only static bound, and
    // the stride is the buffer's own element size.
    assert(x.raw.bytes >= @as(u64, k_cols) * Buffer(f32).element_bytes);

    return launchQuantizeGatheredWith(
        &kernels.quantize_gathered_f32,
        stream,
        &x.raw,
        row_index,
        tiles,
        k_cols,
        &frag.raw,
        &scales.raw,
        terms,
    );
}

/// The launch both entry points share: one warp per 16-row tile, one block per
/// `nvfp4_k`-deep k tile.
fn launchQuantizeGatheredWith(
    function: *const kernel.Function,
    stream: *const cuda_context.Stream,
    x: *const cuda_context.DeviceBuffer,
    row_index: *const cuda_context.DeviceBuffer,
    tiles: u32,
    k_cols: u32,
    frag: *const cuda_context.DeviceBuffer,
    scales: *const cuda_context.DeviceBuffer,
    terms: u32,
) KernelError!void {
    assert(tiles > 0);
    assert(k_cols % nvfp4_k == 0);
    assert(terms == 1 or terms == 2);
    const rows = tiles * mma_rows;
    assert(frag.bytes >=
        pack_nvfp4.activationFragmentWords(rows, k_cols) * 4 * terms);
    assert(scales.bytes >=
        pack_nvfp4.activationScaleWords(rows, k_cols) * 4 * terms);

    var x_pointer = x.pointer;
    var row_pointer = row_index.pointer;
    var frag_pointer = frag.pointer;
    var scale_pointer = scales.pointer;
    var contraction: i32 = @intCast(k_cols);
    var term_count: i32 = @intCast(terms);
    var arguments = [_]?*anyopaque{
        &x_pointer,
        &row_pointer,
        &contraction,
        &frag_pointer,
        &scale_pointer,
        &term_count,
    };
    try function.launch(
        .{ k_cols / nvfp4_k, tiles, 1 },
        .{ grouped_threads, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// The **gather** that stands in for `launchQuantizeGatheredF32` when a slice's
/// token rows are quantised once (`MOE-LAUNCHES.md`): it reads a **token-major**
/// fragment and writes the gathered one, moving `write_fragment`'s own words.
///
/// A pure move, so it owes byte-identity and no tolerance: the words, the scale
/// bytes and their positions are the ones the quantiser wrote, which is what the
/// identity test below holds it to. `source_rows` is the token-major plane's
/// depth - the slice's token count - and bounds the rows `row_index` may name.
pub fn launchGatherFragment(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    source_frag: *const Buffer(typed.Fp4Pair),
    source_scale: *const Buffer(typed.Ue4m3),
    source_rows: u32,
    row_index: *const cuda_context.DeviceBuffer,
    tiles: u32,
    k_cols: u32,
    frag: *const Buffer(typed.Fp4Pair),
    scales: *const Buffer(typed.Ue4m3),
    terms: u32,
) KernelError!void {
    assert(tiles > 0);
    assert(k_cols % nvfp4_k == 0);
    assert(terms == 1 or terms == 2);
    assert(source_rows > 0 and source_rows % mma_rows == 0);
    const rows = tiles * mma_rows;
    assert(rows > 0);
    assert(row_index.bytes >= @as(u64, rows) * @sizeOf(u32));
    assert(source_frag.raw.bytes >=
        pack_nvfp4.activationFragmentWords(source_rows, k_cols) * 4 * terms);
    assert(source_scale.raw.bytes >=
        pack_nvfp4.activationScaleWords(source_rows, k_cols) * 4 * terms);
    assert(frag.raw.bytes >=
        pack_nvfp4.activationFragmentWords(rows, k_cols) * 4 * terms);
    assert(scales.raw.bytes >=
        pack_nvfp4.activationScaleWords(rows, k_cols) * 4 * terms);

    var source_pointer = source_frag.raw.pointer;
    var source_scale_pointer = source_scale.raw.pointer;
    var row_pointer = row_index.pointer;
    var frag_pointer = frag.raw.pointer;
    var scale_pointer = scales.raw.pointer;
    var contraction: i32 = @intCast(k_cols);
    var term_count: i32 = @intCast(terms);
    var arguments = [_]?*anyopaque{
        &source_pointer,
        &source_scale_pointer,
        &row_pointer,
        &contraction,
        &term_count,
        &frag_pointer,
        &scale_pointer,
    };
    try kernels.gather_frag.launch(
        .{ k_cols / nvfp4_k, tiles, 1 },
        .{ grouped_threads, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// One expert weight matrix, in both the checkpoint and the fragment layout.
///
/// The device buffers hold `n_experts` slots; only the experts a run routes to
/// have to be filled, because the grouped GEMM never reads a slot the tile map
/// does not name.
pub const ExpertWeights = struct {
    gate_up_frag: cuda_context.DeviceBuffer,
    gate_up_scale: cuda_context.DeviceBuffer,
    down_frag: cuda_context.DeviceBuffer,
    down_scale: cuda_context.DeviceBuffer,

    /// Bytes one expert's gate_up fragment matrix occupies.
    pub fn gateUpFragmentBytes() u64 {
        assert(hidden_size % nvfp4_k == 0);
        assert(2 * expert_intermediate % 8 == 0);
        return pack_nvfp4.weightFragmentWords(2 * expert_intermediate, hidden_size) * 4;
    }

    /// Bytes one expert's gate_up scales occupy.
    pub fn gateUpScaleBytes() u64 {
        return pack_nvfp4.weightScaleWords(2 * expert_intermediate, hidden_size) * 4;
    }

    /// Bytes one expert's down fragment matrix occupies.
    pub fn downFragmentBytes() u64 {
        return pack_nvfp4.weightFragmentWords(hidden_size, expert_intermediate) * 4;
    }

    /// Bytes one expert's down scales occupy.
    pub fn downScaleBytes() u64 {
        return pack_nvfp4.weightScaleWords(hidden_size, expert_intermediate) * 4;
    }

    pub fn init(n_experts: u32) KernelError!ExpertWeights {
        assert(n_experts > 0 and n_experts <= experts_total);
        assert(gateUpFragmentBytes() % page_bytes == 0);

        var weights: ExpertWeights = undefined;
        weights.gate_up_frag = try allocate(gateUpFragmentBytes() * n_experts);
        weights.gate_up_scale = try allocate(gateUpScaleBytes() * n_experts);
        weights.down_frag = try allocate(downFragmentBytes() * n_experts);
        weights.down_scale = try allocate(downScaleBytes() * n_experts);
        return weights;
    }

    pub fn deinit(weights: *ExpertWeights) void {
        assert(weights.gate_up_frag.bytes > 0);
        assert(weights.down_scale.bytes > 0);

        weights.down_scale.free();
        weights.down_frag.free();
        weights.gate_up_scale.free();
        weights.gate_up_frag.free();
    }

    /// True when the four per-expert strides are whole pages, which `uploadAt`
    /// requires and the checkpoint layout guarantees.
    pub fn stridesArePageAligned() bool {
        return gateUpFragmentBytes() % page_bytes == 0 and
            gateUpScaleBytes() % page_bytes == 0 and
            downFragmentBytes() % page_bytes == 0 and
            downScaleBytes() % page_bytes == 0;
    }
};

/// Launches one grouped block-scaled FP4 GEMM over gathered rows.
pub fn launchGroupedGemm(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    a_frag: *const Buffer(typed.Fp4Pair),
    a_scale: *const Buffer(typed.Ue4m3),
    b_frag: *const cuda_context.DeviceBuffer,
    b_scale: *const cuda_context.DeviceBuffer,
    tile_expert: *const cuda_context.DeviceBuffer,
    tile_row_base: *const cuda_context.DeviceBuffer,
    tile_rows_live: *const cuda_context.DeviceBuffer,
    weight_scale: f32,
    output: *const Buffer(f32),
    tiles: u32,
    n_cols: u32,
    k_cols: u32,
) KernelError!void {
    assert(tiles > 0);
    assert(n_cols % grouped_columns == 0);
    assert(k_cols % nvfp4_k == 0);
    assert(weight_scale > 0);
    assert(output.raw.bytes >=
        @as(u64, tiles) * mma_rows * n_cols * Buffer(f32).element_bytes);

    var a_frag_pointer = a_frag.raw.pointer;
    var a_scale_pointer = a_scale.raw.pointer;
    var b_frag_pointer = b_frag.pointer;
    var b_scale_pointer = b_scale.pointer;
    var tile_expert_pointer = tile_expert.pointer;
    var tile_base_pointer = tile_row_base.pointer;
    var tile_live_pointer = tile_rows_live.pointer;
    var scale = weight_scale;
    var output_pointer = output.raw.pointer;
    var columns: i32 = @intCast(n_cols);
    var contraction: i32 = @intCast(k_cols);
    var arguments = [_]?*anyopaque{
        &a_frag_pointer,
        &a_scale_pointer,
        &b_frag_pointer,
        &b_scale_pointer,
        &tile_expert_pointer,
        &tile_base_pointer,
        &tile_live_pointer,
        &scale,
        &output_pointer,
        &columns,
        &contraction,
    };
    try kernels.grouped_gemm.launch(
        .{ n_cols / grouped_columns, tiles, 1 },
        .{ grouped_threads, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Launches one grouped block-scaled FP4 GEMM over gathered rows, reading each
/// expert's **packed checkpoint weights in place**.
///
/// `expert_weight` and `expert_scale` are per-expert base pointers into the
/// packed `[N, K/2]` weights and the `[N, K/16]` scales the tier holds - the
/// same bytes the decode GEMV reads, in the same layout. The kernel copies each
/// 64-column block's packed bytes into the stage the MMA reads and pays for the
/// fragment permutation in its `ld.shared` indices, so no repacked copy of a
/// weight exists anywhere.
///
/// Two alignment constraints come with reading the checkpoint's layout, and
/// both are asserted: `k_cols % 32 == 0` puts every 16 B stage chunk on a
/// 16-byte boundary of a packed row, and `k_cols % 64 == 0` does the same for
/// the 4 B scale words. The checkpoint's two expert shapes (2560 and 640) hold.
///
/// `output_row_stride` and `output_first` place the product in a wider caller
/// buffer - the routed gate/up stage's `[row][gate | up]` layout, which the
/// activation quantiser reads and which takes one launch per half. They are the
/// epilogue's write address and nothing else: with
/// `output_row_stride == n_cols` and `output_first == 0` this is the contiguous
/// form bit for bit, which is what the A/B test launches.
///
/// `expert_scale2` is one `f32` per table index: the checkpoint calibrates its
/// per-tensor scale **per expert**, so a batch that serves ten experts carries
/// ten of them and the launch cannot fold one into a scalar. It multiplies the
/// epilogue only.
///
/// `destination_rows` is the product's row map, or `null` when a gathered row is
/// its own output row (I-153). The down stage passes the schedule's combine rows
/// and the kernel writes each live row's product straight at
/// `destination[row] * output_row_stride`, dropping a row the route marked
/// `row_invalid` - which is exactly what `launchScatterRows` applied as a second
/// launch over the same bytes. `moe_grouped_dequant_hmma` takes the same map by
/// the same convention, so the two down stages place their rows by one rule.
pub fn launchGroupedGemmInPlace(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    a_frag: *const Buffer(typed.Fp4Pair),
    a_scale: *const Buffer(typed.Ue4m3),
    expert_weight: *const cuda_context.DeviceBuffer,
    expert_scale: *const cuda_context.DeviceBuffer,
    expert_scale2: *const cuda_context.DeviceBuffer,
    tile_expert: *const cuda_context.DeviceBuffer,
    tile_row_base: *const cuda_context.DeviceBuffer,
    tile_rows_live: *const cuda_context.DeviceBuffer,
    destination_rows: ?*const cuda_context.DeviceBuffer,
    output: *const Buffer(f32),
    tiles: u32,
    n_cols: u32,
    k_cols: u32,
    output_row_stride: u32,
    output_first: u32,
    terms: u32,
) KernelError!void {
    assert(tiles > 0);
    assert(terms == 1 or terms == 2);
    assert(n_cols % grouped_columns == 0);
    // A packed row must be 16-byte aligned: that is `k % 32 == 0`.
    assert(k_cols % 32 == 0);
    assert(k_cols % nvfp4_k == 0);
    assert(output_row_stride >= output_first + n_cols);
    // One `int64` base pointer per expert, at least one entry.
    assert(expert_weight.bytes % 8 == 0 and expert_weight.bytes >= 8);
    assert(expert_scale.bytes % 8 == 0 and expert_scale.bytes >= 8);
    assert(expert_weight.bytes == expert_scale.bytes);
    assert(expert_scale2.bytes >= expert_weight.bytes / 8 * 4);
    // The last row tile's last column is the furthest write.
    assert(output.raw.bytes >=
        (@as(u64, tiles) * mma_rows - 1) * output_row_stride *
            Buffer(f32).element_bytes +
            @as(u64, output_first + n_cols) * Buffer(f32).element_bytes);
    // `terms` fragment tiles per 64-value K window, so the A planes the caller
    // quantised into must hold that many: the kernel's k loop reads tile
    // `terms * k_tile + t` against weight tile `k_tile`.
    assert(a_frag.raw.bytes >=
        pack_nvfp4.activationFragmentWords(tiles * mma_rows, k_cols) *
            @sizeOf(u32) * terms);
    assert(a_scale.raw.bytes >=
        pack_nvfp4.activationScaleWords(tiles * mma_rows, k_cols) *
            @sizeOf(u32) * terms);

    var a_frag_pointer = a_frag.raw.pointer;
    var a_scale_pointer = a_scale.raw.pointer;
    var weight_pointer = expert_weight.pointer;
    var scale_table_pointer = expert_scale.pointer;
    var scale2_pointer = expert_scale2.pointer;
    var tile_expert_pointer = tile_expert.pointer;
    var tile_base_pointer = tile_row_base.pointer;
    var tile_live_pointer = tile_rows_live.pointer;
    // A null row map means "the gathered row is the output row", which the
    // kernel tests against null: the gate/up stage's rows are already gathered
    // and the down stage's are the schedule's combine rows.
    var destination_pointer = if (destination_rows) |rows| rows.pointer else null;
    var output_pointer = output.raw.pointer;
    var columns: i32 = @intCast(n_cols);
    var contraction: i32 = @intCast(k_cols);
    var row_stride: i32 = @intCast(output_row_stride);
    var column_first: i32 = @intCast(output_first);
    var tile_count: i32 = @intCast(tiles);
    var term_count: i32 = @intCast(terms);
    var arguments = [_]?*anyopaque{
        &a_frag_pointer,
        &a_scale_pointer,
        &weight_pointer,
        &scale_table_pointer,
        &scale2_pointer,
        &tile_expert_pointer,
        &tile_base_pointer,
        &tile_live_pointer,
        &destination_pointer,
        &output_pointer,
        &columns,
        &contraction,
        &row_stride,
        &column_first,
        &tile_count,
        &term_count,
    };
    try kernels.grouped_gemm_inplace.launch(
        .{ n_cols / grouped_columns, tiles, 1 },
        .{ tile_threads, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Launches the gate/up **pair** over the in-place FP4 operands, with the down
/// stage's activation quantised in the same epilogue: one launch where the
/// shipped path spent three (`launchGroupedGemmInPlace` for gate, again for up,
/// then `launchSiluQuantize`).
///
/// Both projections read `a_frag`/`a_scale` - the gathered `stream_in` rows,
/// quantised once by `launchQuantizeGatheredF32` - and their own expert's packed
/// slab through the same per-expert base tables. The block stages both weight
/// strips and multiplies each k tile's A fragment twice, which is double the
/// MACs against the bytes of one A read and one launch instead of two.
///
/// `gate_up` is the f32 `[row][gate | up]` product, or **null** for the quantised
/// path: the down stage reads `down_frag`/`down_scale`, so the only caller that
/// asks for the plane is the activation capture (`INFERNO_MOE_ACT_DUMP`).
/// `down_frag` is the `silu(gate) * up` operand that `launchSiluQuantize` used to
/// write from a second pass over that plane, in the layout the down stage's
/// `launchGroupedGemmInPlace` reads.
pub fn launchGroupedGemmInPlacePair(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    a_frag: *const Buffer(typed.Fp4Pair),
    a_scale: *const Buffer(typed.Ue4m3),
    gate_weight: *const cuda_context.DeviceBuffer,
    gate_scale: *const cuda_context.DeviceBuffer,
    gate_scale2: *const cuda_context.DeviceBuffer,
    up_weight: *const cuda_context.DeviceBuffer,
    up_scale: *const cuda_context.DeviceBuffer,
    up_scale2: *const cuda_context.DeviceBuffer,
    tile_expert: *const cuda_context.DeviceBuffer,
    tile_row_base: *const cuda_context.DeviceBuffer,
    tile_rows_live: *const cuda_context.DeviceBuffer,
    gate_up: ?*const Buffer(f32),
    down_frag: *const Buffer(typed.Fp4Pair),
    down_scale: *const Buffer(typed.Ue4m3),
    tiles: u32,
    intermediate: u32,
    hidden: u32,
    terms: u32,
) KernelError!void {
    assert(tiles > 0);
    assert(terms == 1 or terms == 2);
    assert(intermediate % grouped_columns == 0);
    assert(hidden % 32 == 0);
    assert(hidden % nvfp4_k == 0);
    // One `int64` base pointer and one per-tensor scale per expert, in the two
    // `u64` tables and the f32 one the batch's staging filled.
    assert(gate_weight.bytes % 8 == 0 and gate_weight.bytes >= 8);
    assert(gate_scale.bytes == gate_weight.bytes);
    assert(up_weight.bytes % 8 == 0 and up_weight.bytes >= 8);
    assert(up_scale.bytes == up_weight.bytes);
    assert(gate_scale2.bytes >= gate_weight.bytes / 8 * 4);
    assert(up_scale2.bytes >= up_weight.bytes / 8 * 4);
    const rows = tiles * mma_rows;
    // The A planes the caller quantised into hold `terms` fragments a 64-value K
    // window, as `launchGroupedGemmInPlace` reads them.
    assert(a_frag.raw.bytes >=
        pack_nvfp4.activationFragmentWords(rows, hidden) * @sizeOf(u32) * terms);
    assert(a_scale.raw.bytes >=
        pack_nvfp4.activationScaleWords(rows, hidden) * @sizeOf(u32) * terms);
    // The epilogue writes what `launchSiluQuantize` wrote: one fragment a
    // 16-value window of `intermediate` per term, over the same rows.
    assert(down_frag.raw.bytes >=
        pack_nvfp4.activationFragmentWords(rows, intermediate) *
            @sizeOf(u32) * terms);
    assert(down_scale.raw.bytes >=
        pack_nvfp4.activationScaleWords(rows, intermediate) *
            @sizeOf(u32) * terms);
    if (gate_up) |plane| {
        // The plane is entered at the block's own row, so the last row tile's
        // last column of the `up` half is the furthest write.
        assert(plane.raw.bytes >=
            @as(u64, rows) * intermediate * 2 * Buffer(f32).element_bytes);
    }

    var a_frag_pointer = a_frag.raw.pointer;
    var a_scale_pointer = a_scale.raw.pointer;
    var gate_weight_pointer = gate_weight.pointer;
    var gate_scale_pointer = gate_scale.pointer;
    var gate_scale2_pointer = gate_scale2.pointer;
    var up_weight_pointer = up_weight.pointer;
    var up_scale_pointer = up_scale.pointer;
    var up_scale2_pointer = up_scale2.pointer;
    var tile_expert_pointer = tile_expert.pointer;
    var tile_base_pointer = tile_row_base.pointer;
    var tile_live_pointer = tile_rows_live.pointer;
    var gate_up_pointer = if (gate_up) |plane| plane.raw.pointer else null;
    var down_frag_pointer = down_frag.raw.pointer;
    var down_scale_pointer = down_scale.raw.pointer;
    var columns: i32 = @intCast(intermediate);
    var contraction: i32 = @intCast(hidden);
    var term_count: i32 = @intCast(terms);
    var arguments = [_]?*anyopaque{
        &a_frag_pointer,
        &a_scale_pointer,
        &gate_weight_pointer,
        &gate_scale_pointer,
        &gate_scale2_pointer,
        &up_weight_pointer,
        &up_scale_pointer,
        &up_scale2_pointer,
        &tile_expert_pointer,
        &tile_base_pointer,
        &tile_live_pointer,
        &gate_up_pointer,
        &down_frag_pointer,
        &down_scale_pointer,
        &columns,
        &contraction,
        &term_count,
    };
    try kernels.grouped_gemm_inplace_pair.launch(
        .{ intermediate / grouped_columns, tiles, 1 },
        .{ tile_threads, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Launches the grouped prefill expert GEMM that **dequantises each expert's
/// packed checkpoint slab into shared memory as bf16** and multiplies it with
/// the MMA (I-123).
///
/// The operands are the ones the FFMA GEMV reads and the ones
/// `moe_grouped_gemm_inplace` reads, in the layouts they already have: `x` is
/// the chunk's activation in **f32** - `state.stream_in` for gate and up,
/// `moe_act` for down - `row_index` maps a gathered row to the token whose row
/// it reads (`null` when the caller's rows are already gathered, which is the
/// down stage), and the weight side is the tier's packed bytes through the same
/// per-expert base tables. Nothing is repacked and nothing is allocated.
///
/// The product is the GEMV's, rounded once: a weight element is `e2m1 * ue4m3`
/// (six mantissa bits, exact in bf16) and the activation is rounded to bf16
/// before the product, which is the only precision this route gives up against
/// the f32 FFMA path and is worth ~2^-9 per element against a 4-bit weight.
///
/// `output_row_stride` / `output_first` place the product in the routed
/// gate/up stage's `[row][gate | up]` layout, exactly as the in-place FP4 form
/// does; with `output_row_stride == n_cols` and `output_first == 0` it is the
/// contiguous form.
///
/// `destination_rows` is the product's row map, or `null` when a gathered row is
/// its own output row (I-153). The down stage passes the schedule's combine rows,
/// which is what `launchScatterRows` used to apply as a second launch: the
/// kernel writes each live row's product straight at
/// `destination[row] * output_row_stride` and drops a row the route marked
/// `row_invalid`, exactly as the scatter did.
pub fn launchGroupedDequantHmma(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    x: *const Buffer(f32),
    row_index: ?*const cuda_context.DeviceBuffer,
    expert_weight: *const cuda_context.DeviceBuffer,
    expert_scale: *const cuda_context.DeviceBuffer,
    expert_scale2: *const cuda_context.DeviceBuffer,
    tile_expert: *const cuda_context.DeviceBuffer,
    tile_row_base: *const cuda_context.DeviceBuffer,
    tile_rows_live: *const cuda_context.DeviceBuffer,
    destination_rows: ?*const cuda_context.DeviceBuffer,
    output: *const Buffer(f32),
    rows: u32,
    tiles: u32,
    n_cols: u32,
    k_cols: u32,
    output_row_stride: u32,
    output_first: u32,
) KernelError!void {
    assert(tiles > 0);
    assert(n_cols % dequant_columns == 0);
    if (destination_rows) |destination| {
        assert(destination.bytes >= @as(u64, rows) * @sizeOf(u32));
    }
    // A packed row must be 16-byte aligned (k % 32 == 0), and a stage's scale
    // word 4-byte aligned (k % 64 == 0).
    assert(k_cols % dequant_k_stage == 0);
    assert(output_row_stride >= output_first + n_cols);
    assert(expert_weight.bytes % 8 == 0 and expert_weight.bytes >= 8);
    assert(expert_scale.bytes == expert_weight.bytes);
    assert(expert_scale2.bytes >= expert_weight.bytes / 8 * 4);
    // `tiles` counts **blocks** (an expert's last one may cover a single 16-row
    // tile), so the row count the caller's buffers are sized by is the schedule's
    // gathered rows, not `tiles * dequant_rows`.
    assert(rows > 0 and rows <= tiles * dequant_rows);
    assert(output.raw.bytes >=
        (@as(u64, rows) - 1) * output_row_stride *
            Buffer(f32).element_bytes +
            @as(u64, output_first + n_cols) * Buffer(f32).element_bytes);
    // The gather reads `x` at a token's row and at a stage's column offset, and
    // the packed read covers its own extent: both are the caller's buffers.
    assert(x.raw.bytes >= @as(u64, k_cols) * Buffer(f32).element_bytes);
    if (row_index) |index| {
        assert(index.bytes >= @as(u64, rows) * @sizeOf(u32));
    } else {
        assert(rows > 0);
    }

    var x_pointer = x.raw.pointer;
    var row_address: u64 = if (row_index) |index| index.pointer else 0;
    var weight_pointer = expert_weight.pointer;
    var scale_table_pointer = expert_scale.pointer;
    var scale2_pointer = expert_scale2.pointer;
    var tile_expert_pointer = tile_expert.pointer;
    var tile_base_pointer = tile_row_base.pointer;
    var tile_live_pointer = tile_rows_live.pointer;
    var destination_address: u64 = if (destination_rows) |destination|
        destination.pointer
    else
        0;
    var output_pointer = output.raw.pointer;
    var columns: i32 = @intCast(n_cols);
    var contraction: i32 = @intCast(k_cols);
    var row_stride: i32 = @intCast(output_row_stride);
    var column_first: i32 = @intCast(output_first);
    var arguments = [_]?*anyopaque{
        &x_pointer,
        &row_address,
        &weight_pointer,
        &scale_table_pointer,
        &scale2_pointer,
        &tile_expert_pointer,
        &tile_base_pointer,
        &tile_live_pointer,
        &destination_address,
        &output_pointer,
        &columns,
        &contraction,
        &row_stride,
        &column_first,
    };
    try kernels.grouped_dequant_hmma.launch(
        .{ n_cols / dequant_columns, tiles, 1 },
        .{ dequant_threads, 1, 1 },
        dequant_shared_bytes,
        stream.handle,
        &arguments,
    );
}

/// Launches the routed **gate and up** projections and their `silu(gate) * up`
/// as one kernel per (expert batch, gather tile) (I-153).
///
/// The two projections read the same `x` rows through the same gather, so the
/// fused block halves its column strip and runs both against one staged
/// activation tile: one launch and one activation read where the separate arms
/// issue two of each. Every product element is the same MMA over the same
/// dequantised weight and the same k order as `launchGroupedDequantHmma` would
/// have computed it, and `act` holds `silu(gate) * up` of the same f32 values
/// `launchSiluMul` would have read back, so the fused route is bit-identical to
/// the three launches it replaces.
///
/// `output` is the down stage's activation operand (`moe_act`), gathered row
/// order, `output_row_stride == n_cols`.
pub fn launchGroupedDequantHmmaPair(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    x: *const Buffer(f32),
    row_index: ?*const cuda_context.DeviceBuffer,
    gate_weight: *const cuda_context.DeviceBuffer,
    gate_scale: *const cuda_context.DeviceBuffer,
    gate_scale2: *const cuda_context.DeviceBuffer,
    up_weight: *const cuda_context.DeviceBuffer,
    up_scale: *const cuda_context.DeviceBuffer,
    up_scale2: *const cuda_context.DeviceBuffer,
    tile_expert: *const cuda_context.DeviceBuffer,
    tile_row_base: *const cuda_context.DeviceBuffer,
    tile_rows_live: *const cuda_context.DeviceBuffer,
    output: *const Buffer(f32),
    rows: u32,
    tiles: u32,
    n_cols: u32,
    k_cols: u32,
) KernelError!void {
    assert(tiles > 0);
    assert(n_cols % dequant_pair_columns == 0);
    assert(k_cols % dequant_k_stage == 0);
    assert(up_weight.bytes % 8 == 0 and up_weight.bytes >= 8);
    assert(up_scale.bytes == up_weight.bytes);
    assert(up_scale2.bytes >= up_weight.bytes / 8 * 4);
    assert(gate_weight.bytes == up_weight.bytes);
    assert(gate_scale.bytes == up_scale.bytes);
    assert(gate_scale2.bytes == up_scale2.bytes);
    assert(rows > 0 and rows <= tiles * dequant_rows);
    assert(output.raw.bytes >= @as(u64, rows) * n_cols * Buffer(f32).element_bytes);
    assert(x.raw.bytes >= @as(u64, k_cols) * Buffer(f32).element_bytes);
    if (row_index) |index| {
        assert(index.bytes >= @as(u64, rows) * @sizeOf(u32));
    } else {
        assert(rows > 0);
    }

    var x_pointer = x.raw.pointer;
    var row_address: u64 = if (row_index) |index| index.pointer else 0;
    var gate_weight_pointer = gate_weight.pointer;
    var gate_scale_pointer = gate_scale.pointer;
    var gate_scale2_pointer = gate_scale2.pointer;
    var up_weight_pointer = up_weight.pointer;
    var up_scale_pointer = up_scale.pointer;
    var up_scale2_pointer = up_scale2.pointer;
    var tile_expert_pointer = tile_expert.pointer;
    var tile_base_pointer = tile_row_base.pointer;
    var tile_live_pointer = tile_rows_live.pointer;
    var output_pointer = output.raw.pointer;
    var columns: i32 = @intCast(n_cols);
    var contraction: i32 = @intCast(k_cols);
    var row_stride: i32 = @intCast(n_cols);
    var arguments = [_]?*anyopaque{
        &x_pointer,
        &row_address,
        &gate_weight_pointer,
        &gate_scale_pointer,
        &gate_scale2_pointer,
        &up_weight_pointer,
        &up_scale_pointer,
        &up_scale2_pointer,
        &tile_expert_pointer,
        &tile_base_pointer,
        &tile_live_pointer,
        &output_pointer,
        &columns,
        &contraction,
        &row_stride,
    };
    try kernels.grouped_dequant_hmma_pair.launch(
        .{ n_cols / dequant_pair_columns, tiles, 1 },
        .{ dequant_threads, 1, 1 },
        dequant_shared_bytes,
        stream.handle,
        &arguments,
    );
}

/// Launches silu(gate) * up and its FP4 activation quantisation.
pub fn launchSiluQuantize(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    gate_up: *const Buffer(f32),
    row_index: *const cuda_context.DeviceBuffer,
    tiles: u32,
    intermediate: u32,
    frag: *const Buffer(typed.Fp4Pair),
    scales: *const Buffer(typed.Ue4m3),
    terms: u32,
) KernelError!void {
    assert(tiles > 0);
    assert(intermediate % nvfp4_k == 0);
    assert(terms == 1 or terms == 2);
    const rows = tiles * mma_rows;
    // The layouts are `u32` **words**: `activationFragmentWords` counts them, so
    // the byte count is the word count times the word size, not times the
    // one-byte fragment element the assertion is checking the extent of.
    assert(frag.raw.bytes >=
        pack_nvfp4.activationFragmentWords(rows, intermediate) *
            @sizeOf(u32) * terms);
    assert(scales.raw.bytes >=
        pack_nvfp4.activationScaleWords(rows, intermediate) *
            @sizeOf(u32) * terms);

    var gate_up_pointer = gate_up.raw.pointer;
    var row_pointer = row_index.pointer;
    var frag_pointer = frag.raw.pointer;
    var scale_pointer = scales.raw.pointer;
    var width: i32 = @intCast(intermediate);
    var term_count: i32 = @intCast(terms);
    var arguments = [_]?*anyopaque{
        &gate_up_pointer,
        &row_pointer,
        &width,
        &frag_pointer,
        &scale_pointer,
        &term_count,
    };
    try kernels.silu_quantize.launch(
        .{ intermediate / nvfp4_k, tiles, 1 },
        .{ grouped_threads, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Launches the down projection's move onto the combine rows.
///
/// `destination` is one `u32` per gathered row: the element row of
/// `CombineLayout.productIndex` the row's product belongs at, or
/// `row_invalid` for a padding row. The grouped MMA writes gathered order, so
/// this is the only place the two orders meet.
pub fn launchScatterRows(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    source: *const Buffer(f32),
    destination: *const cuda_context.DeviceBuffer,
    rows: u32,
    k_cols: u32,
    out: *const Buffer(f32),
) KernelError!void {
    assert(rows > 0);
    assert(k_cols > 0);
    assert(source.raw.bytes >=
        @as(u64, rows) * k_cols * Buffer(f32).element_bytes);
    assert(destination.bytes >= @as(u64, rows) * 4);
    assert(out.raw.bytes >= @as(u64, rows) * k_cols * Buffer(f32).element_bytes);

    var source_pointer = source.raw.pointer;
    var destination_pointer = destination.pointer;
    var out_pointer = out.raw.pointer;
    var row_count: i32 = @intCast(rows);
    var columns: i32 = @intCast(k_cols);
    var arguments = [_]?*anyopaque{
        &source_pointer,
        &destination_pointer,
        &row_count,
        &columns,
        &out_pointer,
    };
    try kernels.scatter_rows.launch(
        .{ elementwiseGrid(@as(u64, rows) * k_cols), 1, 1 },
        .{ 256, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Launches the combine: routed scatter-add plus the gated shared expert.
pub fn launchCombine(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    indices: *const cuda_context.DeviceBuffer,
    assign_pos: *const cuda_context.DeviceBuffer,
    router_weights: *const cuda_context.DeviceBuffer,
    expert_offsets: *const cuda_context.DeviceBuffer,
    down_out: *const cuda_context.DeviceBuffer,
    shared_out: *const cuda_context.DeviceBuffer,
    shared_gate_logit: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    output: *const cuda_context.DeviceBuffer,
    tokens: u32,
    top_k: u32,
    k_cols: u32,
) KernelError!void {
    assert(tokens > 0);
    assert(top_k > 0);
    assert(output.bytes >= @as(u64, tokens) * k_cols * 4);

    var indices_pointer = indices.pointer;
    var pos_pointer = assign_pos.pointer;
    var weight_pointer = router_weights.pointer;
    var offset_pointer = expert_offsets.pointer;
    var down_pointer = down_out.pointer;
    var shared_pointer = shared_out.pointer;
    var gate_pointer = shared_gate_logit.pointer;
    var x_pointer = x.pointer;
    var output_pointer = output.pointer;
    var slots: i32 = @intCast(top_k);
    var columns: i32 = @intCast(k_cols);
    var arguments = [_]?*anyopaque{
        &indices_pointer,
        &pos_pointer,
        &weight_pointer,
        &offset_pointer,
        &down_pointer,
        &shared_pointer,
        &gate_pointer,
        &x_pointer,
        &slots,
        &columns,
        &output_pointer,
    };
    try kernels.combine.launch(
        .{ tokens, 1, 1 },
        .{ combine_threads, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Launches the exact path's f32 FFMA GEMM over bf16-dequantised weights.
///
/// `n_cols` is the output width and its stride, and it does not have to be a
/// whole 64-column tile: the last tile's columns past `n_cols` are computed and
/// dropped by the kernel, which is what lets a rank compute its 160-column
/// shared-expert shard (`shared_intermediate / ranks`) and the shared gate's
/// single-column dot. A padded width would be a second output shape to keep in
/// step with the arithmetic; a dropped tail is not an output at all.
pub fn launchDenseF32(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    a: *const cuda_context.DeviceBuffer,
    b: *const cuda_context.DeviceBuffer,
    c: *const cuda_context.DeviceBuffer,
    epilogue_scale: f32,
    rows: u32,
    n_cols: u32,
    k_cols: u32,
) KernelError!void {
    assert(rows > 0);
    assert(n_cols > 0);
    assert(k_cols % mma_rows == 0);
    assert(a.bytes >= @as(u64, rows) * k_cols * 4);
    assert(b.bytes >= @as(u64, n_cols) * k_cols * 2);
    assert(c.bytes >= @as(u64, rows) * n_cols * 4);

    var a_pointer = a.pointer;
    var b_pointer = b.pointer;
    var c_pointer = c.pointer;
    var scale = epilogue_scale;
    var row_count: i32 = @intCast(rows);
    var columns: i32 = @intCast(n_cols);
    var contraction: i32 = @intCast(k_cols);
    var arguments = [_]?*anyopaque{
        &a_pointer,
        &b_pointer,
        &scale,
        &c_pointer,
        &row_count,
        &columns,
        &contraction,
    };
    const grid = [3]u32{
        (n_cols + dense_columns - 1) / dense_columns,
        (rows + dense_rows - 1) / dense_rows,
        1,
    };
    try kernels.dense_f32.launch(
        grid,
        .{ dense_threads, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Geometry of `moe_dense_f32_gemm_row_staged`, mirrored from `moe.cu` (the
/// kernel asserts the same three values against its own compile-time table).
const dense_row_staged_columns: u32 = 8;
const dense_row_staged_threads: u32 = 128;

/// The most experts one warp's router selection holds in registers
/// (`router_row_topk_max` in `moe.cu`: 16 a lane over 32 lanes).
const router_row_topk_max: u32 = 16;

/// Launches the one-row exact GEMM (`scale * a @ b^T`, one activation row): the
/// decode shape of `launchDenseF32`.
///
/// The fused kernel's grid is `n_cols / 64` blocks and it multiplies all 64
/// rows of its tile, so one token costs 64x the arithmetic the step needs on
/// 8-10 blocks. This launch gives each output column one thread, which is the
/// only split that leaves every output's accumulation order untouched: the
/// result is bit-identical to the fused kernel (there is a test that compares
/// the bytes) and only the block count changes. The caller picks it when the
/// forward covers one token, so a prefill chunk never reaches it.
///
/// **The collaborative staged kernel is the launch**: every contraction this
/// path accepts is a whole number of `mma_rows` (16) wide, so its 16-byte octet
/// copies always divide the row. It computes each column the way the plain
/// one-column-a-thread kernel does - one f32 accumulator walked in ascending `k`
/// - so it is bit-identical to the fused tile too; it is 3.37x the plain form at
/// the decode router's shape (`tools/bench/router_row_shape`: 9.41 us against
/// 31.7 us for 2.62 MB) because widening the block buys the loads in flight
/// that 512 single-warp columns cannot. `moe_dense_f32_gemm_row` stays in the
/// cubin as the kernel this one's arithmetic is stated against.
pub fn launchDenseF32Row(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    a: *const cuda_context.DeviceBuffer,
    b: *const cuda_context.DeviceBuffer,
    c: *const cuda_context.DeviceBuffer,
    epilogue_scale: f32,
    n_cols: u32,
    k_cols: u32,
) KernelError!void {
    assert(n_cols > 0);
    assert(k_cols % mma_rows == 0);
    assert(k_cols % 8 == 0);
    assert(a.bytes >= @as(u64, k_cols) * 4);
    assert(b.bytes >= @as(u64, n_cols) * k_cols * 2);
    assert(c.bytes >= @as(u64, n_cols) * 4);

    var a_pointer = a.pointer;
    var b_pointer = b.pointer;
    var c_pointer = c.pointer;
    var scale = epilogue_scale;
    var columns: i32 = @intCast(n_cols);
    var contraction: i32 = @intCast(k_cols);
    var arguments = [_]?*anyopaque{
        &a_pointer,
        &b_pointer,
        &scale,
        &c_pointer,
        &columns,
        &contraction,
    };
    assert(arguments.len == 6);

    const grid = [3]u32{
        (n_cols + dense_row_staged_columns - 1) / dense_row_staged_columns,
        1,
        1,
    };
    try kernels.dense_f32_row_staged.launch(
        grid,
        .{ dense_row_staged_threads, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// The most activation rows `moe_dense_f32_gemm_row_rows` takes: the decode
/// form's row bound, `INFERNO_MTP_K + 1` (`moe.cu`'s `staged_rows_max`,
/// mirrored here so a caller's row count is a checked assertion rather than a
/// shared-memory overrun). **9** since W9-ROWBOUND (2026-12-17); the kernel
/// walks them in shared-memory batches of `staged_row_batch` (5) rows, so the
/// tile stays at 37,280 B and rule 37's `smem x 2 <= 102,400 B` holds.
pub const dense_row_rows_max: u32 = 9;

/// Launches the one-row exact GEMM over `rows` activation rows in one launch
/// (`moe_dense_f32_gemm_row_rows`): the `k + 1`-row verify form of
/// `launchDenseF32Row`.
///
/// The weight is staged once per 5-row batch and `rows` accumulators walk the
/// same chain the one-row kernel's single accumulator walks, so a product is
/// bit-identical to the one-row launch's for that row. `c` is `[rows][n_cols]`;
/// beyond five rows the kernel walks a second batch (a second pass over the
/// weight) rather than enlarging the shared tile.
pub fn launchDenseF32RowRows(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    a: *const cuda_context.DeviceBuffer,
    b: *const cuda_context.DeviceBuffer,
    c: *const cuda_context.DeviceBuffer,
    epilogue_scale: f32,
    rows: u32,
    n_cols: u32,
    k_cols: u32,
) KernelError!void {
    assert(rows > 0);
    assert(rows <= dense_row_rows_max);
    assert(n_cols > 0);
    assert(k_cols % mma_rows == 0);
    assert(k_cols % 8 == 0);
    assert(a.bytes >= @as(u64, rows) * k_cols * 4);
    assert(b.bytes >= @as(u64, n_cols) * k_cols * 2);
    assert(c.bytes >= @as(u64, rows) * n_cols * 4);

    var a_pointer = a.pointer;
    var b_pointer = b.pointer;
    var c_pointer = c.pointer;
    var scale = epilogue_scale;
    var row_count: i32 = @intCast(rows);
    var columns: i32 = @intCast(n_cols);
    var contraction: i32 = @intCast(k_cols);
    var arguments = [_]?*anyopaque{
        &a_pointer,
        &b_pointer,
        &scale,
        &c_pointer,
        &columns,
        &contraction,
        &row_count,
    };
    assert(arguments.len == 7);

    const grid = [3]u32{
        (n_cols + dense_row_staged_columns - 1) / dense_row_staged_columns,
        1,
        1,
    };
    try kernels.dense_f32_row_rows.launch(
        grid,
        .{ dense_row_staged_threads, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Grid for the flat elementwise kernels.
fn elementwiseGrid(count: u64) u32 {
    assert(count > 0);

    const blocks = (count + 255) / 256;
    return @intCast(@min(blocks, 65535));
}

/// Launches the bf16 -> f32 gather of the exact path.
pub fn launchGatherF32(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    x: *const cuda_context.DeviceBuffer,
    row_index: *const cuda_context.DeviceBuffer,
    rows: u32,
    k_cols: u32,
    out: *const cuda_context.DeviceBuffer,
) KernelError!void {
    assert(rows > 0);
    assert(k_cols > 0);
    assert(out.bytes >= @as(u64, rows) * k_cols * 4);

    var x_pointer = x.pointer;
    var row_pointer = row_index.pointer;
    var out_pointer = out.pointer;
    var row_count: i32 = @intCast(rows);
    var columns: i32 = @intCast(k_cols);
    var arguments = [_]?*anyopaque{
        &x_pointer,
        &row_pointer,
        &row_count,
        &columns,
        &out_pointer,
    };
    try kernels.gather_f32.launch(
        .{ elementwiseGrid(@as(u64, rows) * k_cols), 1, 1 },
        .{ 256, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Launches the bf16 -> f32 conversion used by the shared expert.
pub fn launchConvertF32(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    x: *const cuda_context.DeviceBuffer,
    count: u32,
    out: *const cuda_context.DeviceBuffer,
) KernelError!void {
    assert(count > 0);
    assert(out.bytes >= @as(u64, count) * 4);

    var x_pointer = x.pointer;
    var out_pointer = out.pointer;
    var elements: i32 = @intCast(count);
    var arguments = [_]?*anyopaque{ &x_pointer, &elements, &out_pointer };
    try kernels.convert_f32.launch(
        .{ elementwiseGrid(count), 1, 1 },
        .{ 256, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Launches `moe_dense_f32_gemm_rows`: `rows` activation rows through one bf16
/// weight with each product row placed `out_first` elements into an
/// `out_row_stride`-wide caller row. The shared expert's `[token][gate | up]`
/// layout is the caller; one launch replaces a token's worth of the contiguous
/// form, and each output is that form's bit for bit.
pub fn launchDenseF32Rows(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    a: *const cuda_context.DeviceBuffer,
    b: *const cuda_context.DeviceBuffer,
    c: *const cuda_context.DeviceBuffer,
    epilogue_scale: f32,
    rows: u32,
    n_cols: u32,
    k_cols: u32,
    c_row_stride: u32,
    c_first: u32,
) KernelError!void {
    assert(rows > 0);
    assert(n_cols > 0);
    assert(k_cols % mma_rows == 0);
    assert(c_row_stride >= c_first + n_cols);
    assert(a.bytes >= @as(u64, rows) * k_cols * 4);
    assert(b.bytes >= @as(u64, n_cols) * k_cols * 2);
    assert(c.bytes >= @as(u64, rows) * c_row_stride * 4);

    var a_pointer = a.pointer;
    var b_pointer = b.pointer;
    var c_pointer = c.pointer;
    var scale = epilogue_scale;
    var row_count: i32 = @intCast(rows);
    var columns: i32 = @intCast(n_cols);
    var contraction: i32 = @intCast(k_cols);
    var row_stride: i32 = @intCast(c_row_stride);
    var first: i32 = @intCast(c_first);
    var arguments = [_]?*anyopaque{
        &a_pointer,
        &b_pointer,
        &scale,
        &c_pointer,
        &row_count,
        &columns,
        &contraction,
        &row_stride,
        &first,
    };
    const grid = [3]u32{
        (n_cols + dense_columns - 1) / dense_columns,
        (rows + dense_rows - 1) / dense_rows,
        1,
    };
    try kernels.dense_f32_rows.launch(
        grid,
        .{ dense_threads, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Launches `moe_convert_f32_rows`: `rows` bf16 rows of `count` elements,
/// read `x_row_stride` apart and written `out_row_stride` apart from
/// `out_first`. One launch replaces the per-token `moe_convert_f32` at the GDN
/// block's row-sliced buffers; every element is the same single widen.
pub fn launchConvertF32Rows(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    x: *const cuda_context.DeviceBuffer,
    count: u32,
    rows: u32,
    x_row_stride: u32,
    x_first: u32,
    out: *const cuda_context.DeviceBuffer,
    out_row_stride: u32,
    out_first: u32,
) KernelError!void {
    assert(count > 0);
    assert(rows > 0);
    assert(x_row_stride >= x_first + count);
    assert(out_row_stride >= out_first + count);
    assert(x.bytes >= @as(u64, rows) * x_row_stride * 2);
    assert(out.bytes >= @as(u64, rows) * out_row_stride * 4);

    var x_pointer = x.pointer;
    var out_pointer = out.pointer;
    var elements: i32 = @intCast(count);
    var row_count: i32 = @intCast(rows);
    var source_stride: i32 = @intCast(x_row_stride);
    var source_first: i32 = @intCast(x_first);
    var target_stride: i32 = @intCast(out_row_stride);
    var first: i32 = @intCast(out_first);
    var arguments = [_]?*anyopaque{
        &x_pointer,
        &elements,
        &row_count,
        &source_stride,
        &source_first,
        &out_pointer,
        &target_stride,
        &first,
    };
    try kernels.convert_f32_rows.launch(
        .{ elementwiseGrid(@as(u64, rows) * count), 1, 1 },
        .{ 256, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Launches silu(gate) * up in f32 for the exact path.
pub fn launchSiluMul(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    gate_up: *const cuda_context.DeviceBuffer,
    rows: u32,
    intermediate: u32,
    act: *const cuda_context.DeviceBuffer,
) KernelError!void {
    assert(rows > 0);
    assert(intermediate > 0);
    assert(act.bytes >= @as(u64, rows) * intermediate * 4);

    var gate_up_pointer = gate_up.pointer;
    var act_pointer = act.pointer;
    var row_count: i32 = @intCast(rows);
    var width: i32 = @intCast(intermediate);
    var arguments = [_]?*anyopaque{
        &gate_up_pointer,
        &row_count,
        &width,
        &act_pointer,
    };
    try kernels.silu_mul.launch(
        .{ elementwiseGrid(@as(u64, rows) * intermediate), 1, 1 },
        .{ 256, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Launches silu(gate) * up split into a high and a low bf16 term, the
/// tensor-core down stage's activation operand.
pub fn launchSiluSplit(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    gate_up: *const cuda_context.DeviceBuffer,
    rows: u32,
    intermediate: u32,
    high: *const cuda_context.DeviceBuffer,
    low: *const cuda_context.DeviceBuffer,
) KernelError!void {
    assert(rows > 0);
    assert(intermediate > 0);
    assert(gate_up.bytes >= @as(u64, rows) * 2 * intermediate * 4);
    assert(high.bytes >= @as(u64, rows) * intermediate * 2);
    assert(low.bytes == high.bytes);

    var gate_up_pointer = gate_up.pointer;
    var high_pointer = high.pointer;
    var low_pointer = low.pointer;
    var row_count: i32 = @intCast(rows);
    var width: i32 = @intCast(intermediate);
    var arguments = [_]?*anyopaque{
        &gate_up_pointer,
        &row_count,
        &width,
        &high_pointer,
        &low_pointer,
    };
    try kernels.silu_split.launch(
        .{ elementwiseGrid(@as(u64, rows) * intermediate), 1, 1 },
        .{ 256, 1, 1 },
        0,
        stream.handle,
        &arguments,
    );
}

/// Every device buffer one MoE block needs for a given maximum token count.
pub const Stage = struct {
    tokens_max: u32,
    n_experts: u32,
    top_k: u32,
    n_padded: u32,
    tiles_max: u32,
    rows_capacity_max: u32,

    gate: cuda_context.DeviceBuffer,
    logits: cuda_context.DeviceBuffer,
    indices: cuda_context.DeviceBuffer,
    router_weights: cuda_context.DeviceBuffer,
    row_index: cuda_context.DeviceBuffer,
    assign_pos: cuda_context.DeviceBuffer,
    expert_offsets: cuda_context.DeviceBuffer,
    expert_counts: cuda_context.DeviceBuffer,
    tile_expert: cuda_context.DeviceBuffer,
    tile_row_base: cuda_context.DeviceBuffer,
    tile_rows_live: cuda_context.DeviceBuffer,
    a_frag: Buffer(typed.Fp4Pair),
    a_scale: Buffer(typed.Ue4m3),
    gate_up: Buffer(f32),
    act_frag: Buffer(typed.Fp4Pair),
    act_scale: Buffer(typed.Ue4m3),
    down_out: Buffer(f32),
    /// bf16: the dtype `launchQuantizeGathered` declares. The f32 sibling
    /// `x_f32` is what the engine's `stream_in` corresponds to, and handing
    /// this to `launchQuantizeGatheredF32` does not compile.
    x: Buffer(typed.Bf16),
    x_f32: Buffer(f32),
    out: cuda_context.DeviceBuffer,

    shared_gate_up: cuda_context.DeviceBuffer,
    shared_down: cuda_context.DeviceBuffer,
    shared_gate_logit: cuda_context.DeviceBuffer,
    shared_gate_up_out: cuda_context.DeviceBuffer,
    shared_act: cuda_context.DeviceBuffer,
    shared_act_high: cuda_context.DeviceBuffer,
    shared_act_low: cuda_context.DeviceBuffer,
    shared_out: cuda_context.DeviceBuffer,

    pub fn init(tokens_max: u32, n_experts: u32, top_k: u32) KernelError!Stage {
        assert(tokens_max > 0);
        assert(n_experts > 0 and n_experts <= experts_total);
        assert(top_k > 0 and top_k <= n_experts);
        assert(hidden_size % nvfp4_k == 0);
        assert(expert_intermediate % nvfp4_k == 0);

        const n_padded = paddedExperts(n_experts);
        const tiles = tilesUpper(tokens_max, top_k, n_experts);
        const rows = tiles * mma_rows;
        var stage: Stage = undefined;
        stage.tokens_max = tokens_max;
        stage.n_experts = n_experts;
        stage.top_k = top_k;
        stage.n_padded = n_padded;
        stage.tiles_max = tiles;
        stage.rows_capacity_max = rows;

        stage.gate = try allocate(@as(u64, n_padded) * hidden_size * 2);
        stage.logits = try allocate(@as(u64, tokens_max) * n_padded * 4);
        stage.indices = try allocate(@as(u64, tokens_max) * top_k * 4);
        stage.router_weights = try allocate(@as(u64, tokens_max) * top_k * 4);
        stage.row_index = try allocate(@as(u64, rows) * 4);
        stage.assign_pos = try allocate(@as(u64, tokens_max) * top_k * 4);
        stage.expert_offsets = try allocate(@as(u64, n_experts + 1) * 4);
        stage.expert_counts = try allocate(@as(u64, n_experts) * 4);
        stage.tile_expert = try allocate(@as(u64, tiles) * 4);
        stage.tile_row_base = try allocate(@as(u64, tiles) * 4);
        stage.tile_rows_live = try allocate(@as(u64, tiles) * 4);
        // The activation fragments are sized by the layout definition, not by
        // the packed-checkpoint arithmetic: the scale layout is broadcast, so a
        // 16x64 tile needs 32 words (128 B), twice the packed scale bytes.
        const gate_up_frag_words = pack_nvfp4.activationFragmentWords(rows, hidden_size);
        const gate_up_scale_words = pack_nvfp4.activationScaleWords(rows, hidden_size);
        const down_frag_words = pack_nvfp4.activationFragmentWords(rows, expert_intermediate);
        const down_scale_words = pack_nvfp4.activationScaleWords(rows, expert_intermediate);
        stage.a_frag = try allocateTypedBytes(typed.Fp4Pair, gate_up_frag_words * 4);
        stage.a_scale = try allocateTypedBytes(typed.Ue4m3, gate_up_scale_words * 4);
        stage.gate_up = try allocateElements(
            f32,
            @as(u64, rows) * 2 * expert_intermediate,
        );
        stage.act_frag = try allocateTypedBytes(typed.Fp4Pair, down_frag_words * 4);
        stage.act_scale = try allocateTypedBytes(typed.Ue4m3, down_scale_words * 4);
        stage.down_out = try allocateElements(
            f32,
            @as(u64, rows) * hidden_size,
        );
        stage.x = try allocateElements(
            typed.Bf16,
            @as(u64, tokens_max) * hidden_size,
        );
        stage.x_f32 = try allocateElements(
            f32,
            @as(u64, tokens_max) * hidden_size,
        );
        stage.out = try allocate(@as(u64, tokens_max) * hidden_size * 4);

        stage.shared_gate_up = try allocate(
            @as(u64, 2 * shared_intermediate) * hidden_size * 2,
        );
        stage.shared_down = try allocate(
            @as(u64, hidden_size) * shared_intermediate * 2,
        );
        stage.shared_gate_logit = try allocate(@as(u64, hidden_size) * 4);
        stage.shared_gate_up_out = try allocate(
            @as(u64, tokens_max) * 2 * shared_intermediate * 4,
        );
        stage.shared_act = try allocate(
            @as(u64, tokens_max) * shared_intermediate * 4,
        );
        stage.shared_act_high = try allocate(
            @as(u64, tokens_max) * shared_intermediate * 2,
        );
        stage.shared_act_low = try allocate(
            @as(u64, tokens_max) * shared_intermediate * 2,
        );
        stage.shared_out = try allocate(@as(u64, tokens_max) * hidden_size * 4);
        return stage;
    }

    pub fn deinit(stage: *Stage) void {
        assert(stage.gate.bytes > 0);
        assert(stage.out.bytes > 0);

        stage.shared_out.free();
        stage.shared_act_low.free();
        stage.shared_act_high.free();
        stage.shared_act.free();
        stage.shared_gate_up_out.free();
        stage.shared_gate_logit.free();
        stage.shared_down.free();
        stage.shared_gate_up.free();
        stage.out.free();
        stage.x_f32.raw.free();
        stage.x.raw.free();
        stage.down_out.raw.free();
        stage.act_scale.raw.free();
        stage.act_frag.raw.free();
        stage.gate_up.raw.free();
        stage.a_scale.raw.free();
        stage.a_frag.raw.free();
        stage.tile_rows_live.free();
        stage.tile_row_base.free();
        stage.tile_expert.free();
        stage.expert_counts.free();
        stage.expert_offsets.free();
        stage.assign_pos.free();
        stage.row_index.free();
        stage.router_weights.free();
        stage.indices.free();
        stage.logits.free();
        stage.gate.free();
    }

    /// Tiles and gathered rows one run of `tokens` uses.
    pub fn plan(stage: *const Stage, tokens: u32) struct { tiles: u32, rows: u32 } {
        assert(tokens > 0 and tokens <= stage.tokens_max);

        const tiles = tilesUpper(tokens, stage.top_k, stage.n_experts);
        assert(tiles <= stage.tiles_max);
        const rows = tiles * mma_rows;
        assert(rows <= stage.rows_capacity_max);
        return .{ .tiles = tiles, .rows = rows };
    }

    /// Which shared-expert implementation a launch runs. The tensor-core path
    /// is the shipped one; the FFMA path is the exact reference it is compared
    /// against, and stays available so a numerics regression has a witness.
    pub const SharedPath = enum { tensor_core, exact_ffma };

    /// The sigmoid-gated shared expert, plus the bf16 -> f32 conversion of `x`
    /// that `moe_combine` reads for the gate dot.
    pub fn runShared(
        stage: *Stage,
        kernels: *const Kernels,
        stream: *const cuda_context.Stream,
        tokens: u32,
        path: SharedPath,
    ) KernelError!void {
        assert(tokens > 0 and tokens <= stage.tokens_max);

        try launchConvertF32(
            kernels,
            stream,
            &stage.x.raw,
            tokens * hidden_size,
            &stage.x_f32.raw,
        );
        switch (path) {
            .tensor_core => try runSharedTensorCore(stage, kernels, stream, tokens),
            .exact_ffma => try runSharedExactFfma(stage, kernels, stream, tokens),
        }
    }

    /// gate_up on the bf16 tensor cores, silu*up split into two bf16 terms,
    /// then the down projection as two accumulations into one f32 result.
    fn runSharedTensorCore(
        stage: *Stage,
        kernels: *const Kernels,
        stream: *const cuda_context.Stream,
        tokens: u32,
    ) KernelError!void {
        assert(tokens > 0 and tokens <= stage.tokens_max);

        try launchSharedGemm(
            kernels,
            stream,
            &stage.x.raw,
            &stage.shared_gate_up,
            &stage.shared_gate_up_out,
            tokens,
            2 * shared_intermediate,
            hidden_size,
        );
        try launchSiluSplit(
            kernels,
            stream,
            &stage.shared_gate_up_out,
            tokens,
            shared_intermediate,
            &stage.shared_act_high,
            &stage.shared_act_low,
        );
        try launchSharedGemmSplit(
            kernels,
            stream,
            &stage.shared_act_high,
            &stage.shared_act_low,
            &stage.shared_down,
            &stage.shared_out,
            tokens,
            hidden_size,
            shared_intermediate,
        );
    }

    /// The exact path: f32 FFMA over bf16-dequantised weights, unchanged.
    fn runSharedExactFfma(
        stage: *Stage,
        kernels: *const Kernels,
        stream: *const cuda_context.Stream,
        tokens: u32,
    ) KernelError!void {
        assert(tokens > 0 and tokens <= stage.tokens_max);

        try launchDenseF32(
            kernels,
            stream,
            &stage.x_f32.raw,
            &stage.shared_gate_up,
            &stage.shared_gate_up_out,
            1.0,
            tokens,
            2 * shared_intermediate,
            hidden_size,
        );
        try launchSiluMul(
            kernels,
            stream,
            &stage.shared_gate_up_out,
            tokens,
            shared_intermediate,
            &stage.shared_act,
        );
        try launchDenseF32(
            kernels,
            stream,
            &stage.shared_act,
            &stage.shared_down,
            &stage.shared_out,
            1.0,
            tokens,
            hidden_size,
            shared_intermediate,
        );
    }

    /// Router, top-k, stable sort and the tile map.
    pub fn runDispatch(
        stage: *Stage,
        kernels: *const Kernels,
        stream: *const cuda_context.Stream,
        tokens: u32,
    ) KernelError!void {
        assert(tokens > 0 and tokens <= stage.tokens_max);
        const planned = stage.plan(tokens);

        try launchRouterLogits(
            kernels,
            stream,
            &stage.x.raw,
            &stage.gate,
            &stage.logits,
            tokens,
            stage.n_padded,
            hidden_size,
        );
        try launchRouterTopk(
            kernels,
            stream,
            &stage.logits,
            &stage.indices,
            &stage.router_weights,
            tokens,
            stage.n_padded,
            stage.n_experts,
            stage.top_k,
        );
        try launchPermute(
            kernels,
            stream,
            &stage.indices,
            tokens,
            stage.top_k,
            stage.n_experts,
            &stage.row_index,
            &stage.assign_pos,
            &stage.expert_offsets,
            &stage.expert_counts,
            planned.rows,
        );
        try launchBuildTiles(
            kernels,
            stream,
            &stage.expert_offsets,
            &stage.expert_counts,
            stage.n_experts,
            planned.tiles,
            &stage.tile_expert,
            &stage.tile_row_base,
            &stage.tile_rows_live,
        );
    }

    /// The routed FP4 path: quantise, gate_up, silu*up + quantise, down.
    pub fn runRouted(
        stage: *Stage,
        kernels: *const Kernels,
        stream: *const cuda_context.Stream,
        weights: *const ExpertWeights,
        tokens: u32,
    ) KernelError!void {
        assert(tokens > 0 and tokens <= stage.tokens_max);
        const planned = stage.plan(tokens);

        try launchQuantizeGathered(
            kernels,
            stream,
            &stage.x,
            &stage.row_index,
            planned.tiles,
            hidden_size,
            &stage.a_frag,
            &stage.a_scale,
            1,
        );
        try launchGroupedGemm(
            kernels,
            stream,
            &stage.a_frag,
            &stage.a_scale,
            &weights.gate_up_frag,
            &weights.gate_up_scale,
            &stage.tile_expert,
            &stage.tile_row_base,
            &stage.tile_rows_live,
            weight_scale2,
            &stage.gate_up,
            planned.tiles,
            2 * expert_intermediate,
            hidden_size,
        );
        try launchSiluQuantize(
            kernels,
            stream,
            &stage.gate_up,
            &stage.row_index,
            planned.tiles,
            expert_intermediate,
            &stage.act_frag,
            &stage.act_scale,
            1,
        );
        try launchGroupedGemm(
            kernels,
            stream,
            &stage.act_frag,
            &stage.act_scale,
            &weights.down_frag,
            &weights.down_scale,
            &stage.tile_expert,
            &stage.tile_row_base,
            &stage.tile_rows_live,
            weight_scale2,
            &stage.down_out,
            planned.tiles,
            hidden_size,
            expert_intermediate,
        );
    }

    /// The routed scatter-add and the gated shared expert: the block's epilogue.
    /// Reads what `runShared` and `runRouted` left in the stage, so it is the
    /// one term of the block that cannot run first.
    pub fn runCombine(
        stage: *Stage,
        kernels: *const Kernels,
        stream: *const cuda_context.Stream,
        tokens: u32,
    ) KernelError!void {
        assert(tokens > 0 and tokens <= stage.tokens_max);
        assert(stage.out.bytes >= @as(u64, tokens) * hidden_size * 4);

        try launchCombine(
            kernels,
            stream,
            &stage.indices,
            &stage.assign_pos,
            &stage.router_weights,
            &stage.expert_offsets,
            &stage.down_out.raw,
            &stage.shared_out,
            &stage.shared_gate_logit,
            &stage.x_f32.raw,
            &stage.out,
            tokens,
            stage.top_k,
            hidden_size,
        );
    }

    /// The whole block: dispatch, routed FP4 experts, shared expert, combine.
    pub fn run(
        stage: *Stage,
        kernels: *const Kernels,
        stream: *const cuda_context.Stream,
        weights: *const ExpertWeights,
        tokens: u32,
    ) KernelError!void {
        assert(tokens > 0 and tokens <= stage.tokens_max);

        try stage.runDispatch(kernels, stream, tokens);
        try stage.runRouted(kernels, stream, weights, tokens);
        try stage.runShared(kernels, stream, tokens, .tensor_core);
        try stage.runCombine(kernels, stream, tokens);
    }
};

// ---------------------------------------------------------------------------
// Device context.
// ---------------------------------------------------------------------------

/// One open device, its stream and the MoE kernels.
const Harness = struct {
    context: cuda_context.Context,
    stream: cuda_context.Stream,
    kernels: Kernels,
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
        harness.kernels = try Kernels.init(try cubinBytes());
        assert(@intFromPtr(harness.stream.handle) != 0);
        return harness;
    }

    fn close(harness: *Harness) void {
        assert(@intFromPtr(harness.stream.handle) != 0);
        assert(@intFromPtr(harness.kernels.grouped_gemm.handle) != 0);

        harness.kernels.deinit();
        harness.stream.destroy();
        harness.context.release();
    }
};

// ---------------------------------------------------------------------------
// Deterministic host fixtures.
//
// Nothing here is random at test time: one LCG stream, seeded per expert, so a
// failure reproduces exactly and any expert's weights can be regenerated
// without holding the other 511.
// ---------------------------------------------------------------------------

/// Linear congruential generator: one fixed stream, no library dependency.
const Generator = struct {
    state: u32,

    fn init(seed: u32) Generator {
        assert(@sizeOf(u32) == 4);
        return .{ .state = if (seed == 0) 0x9e37_79b9 else seed };
    }

    fn next(self: *Generator) u32 {
        assert(self.state != 0);
        self.state = self.state *% 1_664_525 +% 1_013_904_223;
        return self.state;
    }

    /// A value uniform in `[-1, 1)`.
    fn signed(self: *Generator) f32 {
        assert(@sizeOf(f32) == 4);
        const raw: i32 = @bitCast(self.next());
        const value = @as(f32, @floatFromInt(raw >> 8)) / 8_388_608.0;
        assert(value >= -1.0);
        assert(value < 1.0);
        return value;
    }
};

/// Seed of one expert's weight stream; experts are independent.
fn expertSeed(expert: u32) u32 {
    assert(expert < experts_total);
    return 0x9e37_79b9 ^ (expert *% 0x85eb_ca6b);
}

/// Expert seed of the test input stream and the shared expert's stream.
const input_seed: u32 = 0x77aa_bbcc;
const shared_seed: u32 = 0x5eed_5eed;
const second_input_seed: u32 = 0x1234_abcd;

/// Fills one `[rows, k]` matrix with row-scaled uniform values.
fn fillMatrix(gen: *Generator, values: []f32, k: u32, bound: f32) void {
    assert(values.len % k == 0);
    assert(bound > 0);

    const rows = values.len / k;
    for (0..rows) |row| {
        const scale = bound * (1.0 + 0.3 * gen.signed());
        for (values[row * k ..][0..k]) |*value| {
            value.* = gen.signed() * scale;
        }
    }
}

/// Rounds a buffer to bf16 and back, so the GPU and the oracle see the same
/// inputs and the upload can be a plain cast.
fn roundToBf16(values: []f32) void {
    assert(values.len > 0);

    for (values) |*value| {
        value.* = quant.bf16_to_f32(quant.f32_to_bf16(value.*));
    }
}

/// Generates one expert's checkpoint weights: `gate_up [1280, 2560]` (gate rows
/// first, then up) and `down [2560, 640]`, both f32 before quantization.
fn generateExpert(expert: u32, gate_up: []f32, down: []f32) void {
    assert(expert < experts_total);
    assert(gate_up.len == @as(usize, 2 * expert_intermediate) * hidden_size);
    assert(down.len == @as(usize, hidden_size) * expert_intermediate);

    var gen = Generator.init(expertSeed(expert));
    fillMatrix(&gen, gate_up, hidden_size, 0.02);
    fillMatrix(&gen, down, expert_intermediate, 0.02);
}

/// The NVFP4 checkpoint layout of one expert's two weight matrices.
const ExpertPacked = struct {
    gate_up: []u8,
    scales_gate_up: []u8,
    down: []u8,
    scales_down: []u8,

    const gate_up_bytes = @as(usize, 2 * expert_intermediate) * hidden_size / 2;
    const gate_up_scale_bytes = @as(usize, 2 * expert_intermediate) * hidden_size / nvfp4_block;
    const down_bytes = @as(usize, hidden_size) * expert_intermediate / 2;
    const down_scale_bytes = @as(usize, hidden_size) * expert_intermediate / nvfp4_block;

    fn init(allocator: std.mem.Allocator) !ExpertPacked {
        assert(gate_up_bytes > 0);
        assert(down_bytes > 0);

        return .{
            .gate_up = try allocator.alloc(u8, gate_up_bytes),
            .scales_gate_up = try allocator.alloc(u8, gate_up_scale_bytes),
            .down = try allocator.alloc(u8, down_bytes),
            .scales_down = try allocator.alloc(u8, down_scale_bytes),
        };
    }

    fn deinit(quantized: *ExpertPacked, allocator: std.mem.Allocator) void {
        assert(quantized.gate_up.len > 0);
        assert(quantized.down.len > 0);

        allocator.free(quantized.scales_down);
        allocator.free(quantized.down);
        allocator.free(quantized.scales_gate_up);
        allocator.free(quantized.gate_up);
    }

    /// Quantises both matrices with the checkpoint's per-16 recipe.
    fn fill(quantized: *ExpertPacked, gate_up: []const f32, down: []const f32) void {
        assert(gate_up.len == @as(usize, 2 * expert_intermediate) * hidden_size);
        assert(down.len == @as(usize, hidden_size) * expert_intermediate);

        quantizeMatrix(gate_up, 2 * expert_intermediate, hidden_size, quantized.gate_up, quantized.scales_gate_up);
        quantizeMatrix(down, hidden_size, expert_intermediate, quantized.down, quantized.scales_down);
    }
};

/// Quantises one `[n, k]` f32 matrix into the checkpoint layout.
fn quantizeMatrix(
    values: []const f32,
    n: u32,
    k: u32,
    packed_matrix: []u8,
    scales: []u8,
) void {
    assert(values.len == @as(usize, n) * k);
    assert(packed_matrix.len == values.len / 2);
    assert(scales.len == values.len / nvfp4_block);

    for (0..n) |row| {
        host_quant.quantizeWeightRow(
            values[row * k ..][0..k],
            weight_scale2,
            packed_matrix[row * (k / 2) ..][0 .. k / 2],
            scales[row * (k / nvfp4_block) ..][0 .. k / nvfp4_block],
        );
    }
}

/// Dequantises one `[n, k]` packed matrix into bf16 (lossless for fp4 x ue4m3).
fn dequantizeRows(
    packed_matrix: []const u8,
    scales: []const u8,
    n: u32,
    k: u32,
    row: []f32,
    out: []u16,
) void {
    assert(row.len >= k);
    assert(out.len == @as(usize, n) * k);
    assert(packed_matrix.len == @as(usize, n) * k / 2);

    const blocks = k / nvfp4_block;
    for (0..n) |index| {
        // No per-tensor scale here: fp4 x block-scale is exact in bf16, and
        // the f32 per-tensor scale rides in the GEMM epilogue.
        quant.dequant_nvfp4_row(
            packed_matrix[index * (k / 2) ..][0 .. k / 2],
            @ptrCast(scales[index * blocks ..][0..blocks]),
            1.0,
            row[0..k],
        );
        for (0..k) |column| {
            out[index * k + column] = quant.f32_to_bf16(row[column]);
        }
    }
}

/// One hit expert: its original f32 weights (for the W4A4 report), the packed
/// bytes every oracle and the exact path read, and its place in the sorted list.
const HostExpert = struct {
    expert: u32,
    count: u32,
    row_base: u32,
    original_gate_up: []f32,
    original_down: []f32,
    quantized: ExpertPacked,

    fn init(
        allocator: std.mem.Allocator,
        expert: u32,
        count: u32,
        row_base: u32,
    ) !HostExpert {
        assert(expert < experts_total);
        assert(row_base % mma_rows == 0);

        var host = HostExpert{
            .expert = expert,
            .count = count,
            .row_base = row_base,
            .original_gate_up = try allocator.alloc(
                f32,
                @as(usize, 2 * expert_intermediate) * hidden_size,
            ),
            .original_down = try allocator.alloc(
                f32,
                @as(usize, hidden_size) * expert_intermediate,
            ),
            .quantized = try ExpertPacked.init(allocator),
        };
        generateExpert(expert, host.original_gate_up, host.original_down);
        host.quantized.fill(host.original_gate_up, host.original_down);
        return host;
    }

    fn deinit(host: *HostExpert, allocator: std.mem.Allocator) void {
        assert(host.expert < experts_total);
        assert(host.original_gate_up.len > 0);

        host.quantized.deinit(allocator);
        allocator.free(host.original_down);
        allocator.free(host.original_gate_up);
    }
};

/// Fragment-order scratch reused while uploading one expert at a time.
const FragmentScratch = struct {
    gate_up: []u32,
    scales_gate_up: []u32,
    down: []u32,
    scales_down: []u32,

    fn init(allocator: std.mem.Allocator) !FragmentScratch {
        assert(pack_nvfp4.k_tile == nvfp4_k);
        assert(pack_nvfp4.block_size == nvfp4_block);

        return .{
            .gate_up = try allocator.alloc(u32, @intCast(pack_nvfp4.weightFragmentWords(2 * expert_intermediate, hidden_size))),
            .scales_gate_up = try allocator.alloc(u32, @intCast(pack_nvfp4.weightScaleWords(2 * expert_intermediate, hidden_size))),
            .down = try allocator.alloc(u32, @intCast(pack_nvfp4.weightFragmentWords(hidden_size, expert_intermediate))),
            .scales_down = try allocator.alloc(u32, @intCast(pack_nvfp4.weightScaleWords(hidden_size, expert_intermediate))),
        };
    }

    fn deinit(scratch: *FragmentScratch, allocator: std.mem.Allocator) void {
        assert(scratch.gate_up.len > 0);
        assert(scratch.scales_down.len > 0);

        allocator.free(scratch.scales_down);
        allocator.free(scratch.down);
        allocator.free(scratch.scales_gate_up);
        allocator.free(scratch.gate_up);
    }
};

/// Uploads one expert's weights into its slot of every device buffer.
fn uploadExpert(
    stream: *const cuda_context.Stream,
    weights: *const ExpertWeights,
    scratch: *FragmentScratch,
    host: *const HostExpert,
) KernelError!void {
    assert(host.expert < experts_total);
    assert(weights.gate_up_frag.bytes >= ExpertWeights.gateUpFragmentBytes());

    pack_nvfp4.packWeights(
        host.quantized.gate_up,
        host.quantized.scales_gate_up,
        2 * expert_intermediate,
        hidden_size,
        scratch.gate_up,
        scratch.scales_gate_up,
    );
    pack_nvfp4.packWeights(
        host.quantized.down,
        host.quantized.scales_down,
        hidden_size,
        expert_intermediate,
        scratch.down,
        scratch.scales_down,
    );

    const expert: u64 = host.expert;
    try uploadAt(
        stream,
        &weights.gate_up_frag,
        expert * ExpertWeights.gateUpFragmentBytes(),
        std.mem.sliceAsBytes(scratch.gate_up),
    );
    try uploadAt(
        stream,
        &weights.gate_up_scale,
        expert * ExpertWeights.gateUpScaleBytes(),
        std.mem.sliceAsBytes(scratch.scales_gate_up),
    );
    try uploadAt(
        stream,
        &weights.down_frag,
        expert * ExpertWeights.downFragmentBytes(),
        std.mem.sliceAsBytes(scratch.down),
    );
    try uploadAt(
        stream,
        &weights.down_scale,
        expert * ExpertWeights.downScaleBytes(),
        std.mem.sliceAsBytes(scratch.scales_down),
    );
}

/// Generates, packs and uploads one entry per routed expert.
fn prepareExperts(
    allocator: std.mem.Allocator,
    stream: *const cuda_context.Stream,
    weights: *const ExpertWeights,
    experts: []const u32,
    counts: []const u32,
    offsets: []const u32,
) ![]HostExpert {
    assert(experts.len > 0);
    // One entry per expert the stage holds, which is all 512 for the single-rank
    // block and one rank's 128 for the expert-parallel shard (I-097); the ids in
    // `experts` are that stage's own, so they must index these arrays.
    assert(counts.len > 0 and counts.len <= experts_total);
    assert(offsets.len == counts.len + 1);
    assert(experts.len <= counts.len);

    const hosts = try allocator.alloc(HostExpert, experts.len);
    var scratch = try FragmentScratch.init(allocator);
    defer scratch.deinit(allocator);

    var prepared: usize = 0;
    errdefer {
        for (hosts[0..prepared]) |*host| host.deinit(allocator);
        allocator.free(hosts);
    }
    for (experts, 0..) |expert, index| {
        hosts[index] = try HostExpert.init(
            allocator,
            expert,
            counts[expert],
            offsets[expert],
        );
        prepared += 1;
        try uploadExpert(stream, weights, &scratch, &hosts[index]);
    }
    try stream.synchronize();
    assert(prepared == experts.len);
    return hosts;
}

/// Releases a `prepareExperts` list.
fn releaseExperts(allocator: std.mem.Allocator, hosts: []HostExpert) void {
    assert(hosts.len > 0);

    for (hosts) |*host| host.deinit(allocator);
    allocator.free(hosts);
}

/// The shared expert's host weights (`[gate | up]`, `down`, and the gate row).
const SharedHost = struct {
    gate_up: []f32,
    down: []f32,
    gate_logit: []f32,

    fn init(allocator: std.mem.Allocator) !SharedHost {
        assert(shared_intermediate > 0);

        const shared = SharedHost{
            .gate_up = try allocator.alloc(f32, @as(usize, 2 * shared_intermediate) * hidden_size),
            .down = try allocator.alloc(f32, @as(usize, hidden_size) * shared_intermediate),
            .gate_logit = try allocator.alloc(f32, hidden_size),
        };
        var gen = Generator.init(shared_seed);
        fillMatrix(&gen, shared.gate_up, hidden_size, 0.02);
        fillMatrix(&gen, shared.down, shared_intermediate, 0.02);
        for (shared.gate_logit) |*value| {
            value.* = gen.signed() * 0.02;
        }
        roundToBf16(shared.gate_up);
        roundToBf16(shared.down);
        return shared;
    }

    fn deinit(shared: *SharedHost, allocator: std.mem.Allocator) void {
        assert(shared.gate_up.len > 0);
        assert(shared.gate_logit.len > 0);

        allocator.free(shared.gate_logit);
        allocator.free(shared.down);
        allocator.free(shared.gate_up);
    }
};

/// The router gate: `[experts_total, hidden]`, bf16-rounded.
fn fillGate(values: []f32, variant: GateVariant) void {
    assert(values.len == @as(usize, experts_total) * hidden_size);
    assert(@intFromEnum(variant) <= @intFromEnum(GateVariant.equal));

    for (0..experts_total) |expert| {
        const group: u32 = switch (variant) {
            .random => @intCast(expert),
            .groups => @intCast(expert / 32),
            .pairs => @intCast(expert / 2),
            .equal => 0,
        };
        var gen = Generator.init(expertSeed(group) ^ 0x51ed_270b);
        for (values[expert * hidden_size ..][0..hidden_size]) |*value| {
            value.* = gen.signed() * 0.02;
        }
    }
    roundToBf16(values);
}

/// The gate shapes the router test exercises.
const GateVariant = enum { random, groups, pairs, equal };

/// Entries in {-1, 0, 1}: every router dot product is then an integer below
/// 2^24, which f32 represents exactly in any accumulation order. The GPU's
/// tiled MMA and the oracle's sequential dot therefore produce bit-identical
/// logits, and the only residual in the routing weights is the softmax's
/// `exp` implementation (about one ulp).
fn exactEntry(gen: *Generator) f32 {
    assert(@sizeOf(f32) == 4);

    return @as(f32, @floatFromInt(@as(i32, @intCast(gen.next() % 3)) - 1));
}

/// Integer-valued router gate with the requested tie structure.
fn fillExactGate(values: []f32, variant: GateVariant) void {
    assert(values.len == @as(usize, experts_total) * hidden_size);

    for (0..experts_total) |expert| {
        const group: u32 = switch (variant) {
            .random => @intCast(expert),
            .groups => @intCast(expert / 32),
            .pairs => @intCast(expert / 2),
            .equal => 0,
        };
        var gen = Generator.init(expertSeed(group) ^ 0x51ed_270b);
        for (values[expert * hidden_size ..][0..hidden_size]) |*value| {
            value.* = exactEntry(&gen);
        }
    }
}

/// Integer-valued router input rows.
fn fillExactInput(x_bf16: []u16, x_f32: []f32) void {
    assert(x_bf16.len == x_f32.len);
    assert(x_bf16.len % hidden_size == 0);

    var gen = Generator.init(input_seed ^ 0x2f1e_3d4c);
    for (x_bf16, x_f32) |*half, *value| {
        const sample = exactEntry(&gen);
        half.* = quant.f32_to_bf16(sample);
        value.* = quant.bf16_to_f32(half.*);
        assert(value.* == sample);
    }
}

/// Uploads f32 values that are already bf16-representable as bf16.
fn uploadBf16(
    allocator: std.mem.Allocator,
    stream: *const cuda_context.Stream,
    destination: *const cuda_context.DeviceBuffer,
    values: []const f32,
) !void {
    assert(values.len > 0);
    assert(@as(u64, values.len) * 2 <= destination.bytes);

    const half = try allocator.alloc(u16, values.len);
    defer allocator.free(half);
    for (values, 0..) |value, index| {
        half[index] = quant.f32_to_bf16(value);
        assert(quant.bf16_to_f32(half[index]) == value);
    }
    try uploadAt(stream, destination, 0, std.mem.sliceAsBytes(half));
}

/// Uploads f32 values verbatim.
fn uploadF32(
    stream: *const cuda_context.Stream,
    destination: *const cuda_context.DeviceBuffer,
    values: []const f32,
) !void {
    assert(values.len > 0);
    assert(@as(u64, values.len) * 4 <= destination.bytes);

    try uploadAt(stream, destination, 0, std.mem.sliceAsBytes(values));
}

/// Downloads a device buffer into a host slice.
fn downloadSlice(
    stream: *const cuda_context.Stream,
    destination: anytype,
    source: *const cuda_context.DeviceBuffer,
) !void {
    assert(destination.len > 0);

    try downloadAt(stream, std.mem.sliceAsBytes(destination), source, 0);
}

/// One comparison of a kernel output against the oracle.
const Comparison = struct {
    max_abs_err: f64,
    max_reference: f64,

    fn relative(comparison: *const Comparison) f64 {
        assert(comparison.max_reference >= 0);

        if (comparison.max_reference > 0) {
            return comparison.max_abs_err / comparison.max_reference;
        } else {
            return std.math.inf(f64);
        }
    }
};

/// Compares two f32 buffers elementwise.
fn compareOutput(actual: []const f32, expected: []const f32) Comparison {
    assert(actual.len == expected.len);
    assert(actual.len > 0);

    var max_abs_err: f64 = 0;
    var max_reference: f64 = 0;
    for (actual, expected) |value, reference| {
        max_abs_err = @max(max_abs_err, @abs(@as(f64, value) - @as(f64, reference)));
        max_reference = @max(max_reference, @abs(@as(f64, reference)));
    }
    return .{ .max_abs_err = max_abs_err, .max_reference = max_reference };
}

/// Whether an oracle run gets the original f32 weights or the dequantised ones.
const Basis = enum { as_multiplied, original };

/// The f32 weights the oracle multiplies, one resident buffer per hit expert.
const OracleExperts = struct {
    gate_up: [][]f32,
    down: [][]f32,

    fn init(
        allocator: std.mem.Allocator,
        hosts: []const HostExpert,
        basis: Basis,
    ) !OracleExperts {
        assert(hosts.len > 0);
        assert(@intFromEnum(basis) <= @intFromEnum(Basis.original));

        var experts = OracleExperts{
            .gate_up = try allocator.alloc([]f32, hosts.len),
            .down = try allocator.alloc([]f32, hosts.len),
        };
        var prepared: usize = 0;
        errdefer {
            for (experts.gate_up[0..prepared]) |buffer| allocator.free(buffer);
            for (experts.down[0..prepared]) |buffer| allocator.free(buffer);
            allocator.free(experts.down);
            allocator.free(experts.gate_up);
        }
        for (hosts, 0..) |host, index| {
            experts.gate_up[index] = try allocator.alloc(
                f32,
                @as(usize, 2 * expert_intermediate) * hidden_size,
            );
            experts.down[index] = try allocator.alloc(
                f32,
                @as(usize, hidden_size) * expert_intermediate,
            );
            prepared += 1;
            switch (basis) {
                .original => {
                    @memcpy(experts.gate_up[index], host.original_gate_up);
                    @memcpy(experts.down[index], host.original_down);
                },
                .as_multiplied => {
                    dequantizeMatrix(
                        host.quantized.gate_up,
                        host.quantized.scales_gate_up,
                        2 * expert_intermediate,
                        hidden_size,
                        experts.gate_up[index],
                    );
                    dequantizeMatrix(
                        host.quantized.down,
                        host.quantized.scales_down,
                        hidden_size,
                        expert_intermediate,
                        experts.down[index],
                    );
                },
            }
        }
        assert(prepared == hosts.len);
        return experts;
    }

    fn deinit(experts: *OracleExperts, allocator: std.mem.Allocator) void {
        assert(experts.gate_up.len > 0);
        assert(experts.down.len == experts.gate_up.len);

        for (experts.down) |buffer| allocator.free(buffer);
        for (experts.gate_up) |buffer| allocator.free(buffer);
        allocator.free(experts.down);
        allocator.free(experts.gate_up);
    }
};

/// Dequantises one packed `[n, k]` matrix to f32.
fn dequantizeMatrix(
    packed_matrix: []const u8,
    scales: []const u8,
    n: u32,
    k: u32,
    out: []f32,
) void {
    assert(out.len == @as(usize, n) * k);
    assert(packed_matrix.len == out.len / 2);

    const blocks = k / nvfp4_block;
    for (0..n) |row| {
        quant.dequant_nvfp4_row(
            packed_matrix[row * (k / 2) ..][0 .. k / 2],
            @ptrCast(scales[row * blocks ..][0..blocks]),
            weight_scale2,
            out[row * k ..][0..k],
        );
    }
}

/// Builds the oracle's weight view: every unhit expert points at an empty slice,
/// which `forward_experts` never dereferences.
fn oracleWeights(
    experts: *const OracleExperts,
    hosts: []const HostExpert,
    router: []const f32,
    shared: *const SharedHost,
) ref_moe.Weights {
    assert(hosts.len == experts.gate_up.len);
    assert(router.len == @as(usize, experts_total) * hidden_size);

    var weights = ref_moe.Weights{
        .router = router,
        .gate_proj = undefined,
        .up_proj = undefined,
        .down_proj = undefined,
        .shared_gate = shared.gate_up[0 .. @as(usize, shared_intermediate) * hidden_size],
        .shared_up = shared.gate_up[@as(usize, shared_intermediate) * hidden_size ..],
        .shared_down = shared.down,
        .shared_gate_logit = shared.gate_logit,
    };
    for (&weights.gate_proj) |*slice| {
        slice.* = &[_]f32{};
    }
    for (&weights.up_proj) |*slice| {
        slice.* = &[_]f32{};
    }
    for (&weights.down_proj) |*slice| {
        slice.* = &[_]f32{};
    }
    for (hosts, 0..) |host, index| {
        const expert: usize = host.expert;
        const gate_up = experts.gate_up[index];
        weights.gate_proj[expert] = gate_up[0 .. @as(usize, expert_intermediate) * hidden_size];
        weights.up_proj[expert] = gate_up[@as(usize, expert_intermediate) * hidden_size ..];
        weights.down_proj[expert] = experts.down[index];
    }
    assert(weights.shared_up.len == @as(usize, shared_intermediate) * hidden_size);
    return weights;
}

/// The as-multiplied routed reference: for every (token, slot) assignment it
/// multiplies exactly the operands the GPU multiplies — the quantised activation
/// row, the dequantised gate_up weights, silu(gate)*up quantised per 16, and the
/// dequantised down weights — and accumulates the routing weight in f32. It is
/// the same arithmetic `ref_moe.forward_expert` performs, with the reference's
/// own primitives, plus the intermediate quantisation the FP4 path adds; the
/// monolithic reference cannot express that step.
fn buildRoutedReference(
    allocator: std.mem.Allocator,
    experts: *const OracleExperts,
    hosts: []const HostExpert,
    indices: []const u32,
    router_weights: []const f32,
    x_quantized: []const f32,
    tokens: u32,
    out: []f32,
) !void {
    assert(out.len == @as(usize, tokens) * hidden_size);
    assert(indices.len == @as(usize, tokens) * top_k_total);
    assert(router_weights.len == indices.len);

    var lookup: [experts_total]?usize = [_]?usize{null} ** experts_total;
    for (hosts, 0..) |host, index| {
        lookup[host.expert] = index;
    }
    const gate = try allocator.alloc(f32, expert_intermediate);
    defer allocator.free(gate);
    const up = try allocator.alloc(f32, expert_intermediate);
    defer allocator.free(up);
    const act = try allocator.alloc(f32, expert_intermediate);
    defer allocator.free(act);
    const down = try allocator.alloc(f32, hidden_size);
    defer allocator.free(down);
    var packed_row: [expert_intermediate / 2]u8 = undefined;
    var scale_row: [expert_intermediate / nvfp4_block]u8 = undefined;

    @memset(out, 0);
    for (0..tokens) |token| {
        const input = x_quantized[token * hidden_size ..][0..hidden_size];
        for (0..top_k_total) |slot| {
            const pair = token * top_k_total + slot;
            const expert = indices[pair];
            assert(expert < experts_total);
            const index = lookup[expert] orelse return error.MissingExpert;
            const gate_up = experts.gate_up[index];
            ref_ops.matmul(input, gate_up[0 .. @as(usize, expert_intermediate) * hidden_size], gate, .{
                .rows = 1,
                .in_features = hidden_size,
                .out_features = expert_intermediate,
            });
            ref_ops.matmul(input, gate_up[@as(usize, expert_intermediate) * hidden_size ..], up, .{
                .rows = 1,
                .in_features = hidden_size,
                .out_features = expert_intermediate,
            });
            for (act, gate, up) |*value, gate_value, up_value| {
                value.* = ref_ops.silu(gate_value) * up_value;
            }
            quantizeActivationRow(act, packed_row[0..], scale_row[0..]);
            ref_ops.matmul(act, experts.down[index], down, .{
                .rows = 1,
                .in_features = expert_intermediate,
                .out_features = hidden_size,
            });
            const weight = router_weights[pair];
            for (0..hidden_size) |column| {
                out[token * hidden_size + column] += down[column] * weight;
            }
        }
    }
}

/// The exact BF16-dequantised reference path's device scratch.
const Exact = struct {
    gathered: cuda_context.DeviceBuffer,
    act: cuda_context.DeviceBuffer,
    weights: cuda_context.DeviceBuffer,
    host_gate_up: []u16,
    host_down: []u16,
    row: []f32,

    fn init(allocator: std.mem.Allocator, rows: u32) !Exact {
        assert(rows > 0);
        // The scratch holds one dequantised bf16 matrix: gate_up is the larger.
        const weights_bytes = @as(u64, 2 * expert_intermediate) * hidden_size * 2;

        const exact = Exact{
            .gathered = try allocate(@as(u64, rows) * hidden_size * 4),
            .act = try allocate(@as(u64, rows) * expert_intermediate * 4),
            .weights = try allocate(weights_bytes),
            .host_gate_up = try allocator.alloc(u16, @as(usize, 2 * expert_intermediate) * hidden_size),
            .host_down = try allocator.alloc(u16, @as(usize, hidden_size) * expert_intermediate),
            .row = try allocator.alloc(f32, hidden_size),
        };
        assert(exact.host_gate_up.len > 0);
        return exact;
    }

    fn deinit(exact: *Exact, allocator: std.mem.Allocator) void {
        assert(exact.gathered.bytes > 0);
        assert(exact.row.len > 0);

        allocator.free(exact.row);
        allocator.free(exact.host_down);
        allocator.free(exact.host_gate_up);
        exact.weights.free();
        exact.act.free();
        exact.gathered.free();
    }
};

/// Runs the exact BF16-dequantised reference: gathered f32 activations, an f32
/// FFMA gate_up, silu*up in f32, an f32 FFMA down, then the shared expert and
/// the same combine the FP4 path uses. `shared` picks which shared-expert
/// implementation runs in the same block, so the two can be compared on
/// identical routed output.
fn runExact(
    stage: *Stage,
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    exact: *Exact,
    hosts: []const HostExpert,
    tokens: u32,
    shared: Stage.SharedPath,
) KernelError!void {
    assert(tokens > 0);
    assert(exact.host_gate_up.len > 0);

    const planned = stage.plan(tokens);
    try stage.runDispatch(kernels, stream, tokens);
    try launchGatherF32(
        kernels,
        stream,
        &stage.x.raw,
        &stage.row_index,
        planned.rows,
        hidden_size,
        &exact.gathered,
    );

    for (hosts) |host| {
        if (host.count == 0) {
            continue;
        }
        const count = host.count;
        const offset = host.row_base;
        assert(count <= mma_rows * planned.tiles);
        assert(offset + count <= planned.rows);

        dequantizeRows(
            host.quantized.gate_up,
            host.quantized.scales_gate_up,
            2 * expert_intermediate,
            hidden_size,
            exact.row,
            exact.host_gate_up,
        );
        try uploadAt(stream, &exact.weights, 0, std.mem.sliceAsBytes(exact.host_gate_up));
        const gate_up_in = view(&exact.gathered, @as(u64, offset) * hidden_size * 4, @as(u64, count) * hidden_size * 4);
        const gate_up_out = view(&stage.gate_up.raw, @as(u64, offset) * 2 * expert_intermediate * 4, @as(u64, count) * 2 * expert_intermediate * 4);
        try launchDenseF32(
            kernels,
            stream,
            &gate_up_in,
            &exact.weights,
            &gate_up_out,
            weight_scale2,
            count,
            2 * expert_intermediate,
            hidden_size,
        );
        const act = view(&exact.act, @as(u64, offset) * expert_intermediate * 4, @as(u64, count) * expert_intermediate * 4);
        try launchSiluMul(
            kernels,
            stream,
            &gate_up_out,
            count,
            expert_intermediate,
            &act,
        );

        dequantizeRows(
            host.quantized.down,
            host.quantized.scales_down,
            hidden_size,
            expert_intermediate,
            exact.row,
            exact.host_down,
        );
        try uploadAt(stream, &exact.weights, 0, std.mem.sliceAsBytes(exact.host_down));
        const down_out = view(&stage.down_out.raw, @as(u64, offset) * hidden_size * 4, @as(u64, count) * hidden_size * 4);
        try launchDenseF32(
            kernels,
            stream,
            &act,
            &exact.weights,
            &down_out,
            weight_scale2,
            count,
            hidden_size,
            expert_intermediate,
        );
    }

    try stage.runShared(kernels, stream, tokens, shared);
    try launchCombine(
        kernels,
        stream,
        &stage.indices,
        &stage.assign_pos,
        &stage.router_weights,
        &stage.expert_offsets,
        &stage.down_out.raw,
        &stage.shared_out,
        &stage.shared_gate_logit,
        &stage.x_f32.raw,
        &stage.out,
        tokens,
        stage.top_k,
        hidden_size,
    );
}

/// Fills every expert slot by copying the first slot, so the timed kernel moves
/// the bytes of a 512-expert layer without generating 512 distinct matrices.
fn broadcastExperts(
    stream: *const cuda_context.Stream,
    weights: *const ExpertWeights,
    n_experts: u32,
    source_expert: u32,
) KernelError!void {
    assert(n_experts > 1);
    assert(n_experts <= experts_total);
    assert(source_expert < n_experts);

    const copies = [_]struct { buffer: *const cuda_context.DeviceBuffer, stride: u64 }{
        .{ .buffer = &weights.gate_up_frag, .stride = ExpertWeights.gateUpFragmentBytes() },
        .{ .buffer = &weights.gate_up_scale, .stride = ExpertWeights.gateUpScaleBytes() },
        .{ .buffer = &weights.down_frag, .stride = ExpertWeights.downFragmentBytes() },
        .{ .buffer = &weights.down_scale, .stride = ExpertWeights.downScaleBytes() },
    };
    for (copies) |copy| {
        // Slot 0 is the doubling template.
        if (source_expert != 0) {
            const origin = view(copy.buffer, copy.stride * source_expert, copy.stride);
            const slot_zero = view(copy.buffer, 0, copy.stride);
            try stream.copy_d_to_d(&slot_zero, &origin, copy.stride);
        }
        var filled: u32 = 1;
        while (filled < n_experts) {
            const chunk = @min(filled, n_experts - filled);
            const bytes = copy.stride * chunk;
            const source = view(copy.buffer, 0, bytes);
            const destination = view(copy.buffer, copy.stride * filled, bytes);
            try stream.copy_d_to_d(&destination, &source, bytes);
            filled += chunk;
        }
    }
    try stream.synchronize();
}

// ---------------------------------------------------------------------------
// Host inputs and the reference-config subset the oracle needs.
// ---------------------------------------------------------------------------

/// The `RefConfig` fields `ref/moe.zig` reads; everything else stays default.
fn oracleConfig(tokens: u32) ref_fixtures.RefConfig {
    assert(tokens > 0);
    assert(normTopkProb());

    return .{
        .hidden_size = hidden_size,
        .num_experts = experts_total,
        .num_experts_per_tok = top_k_total,
        .moe_intermediate_size = expert_intermediate,
        .shared_expert_intermediate_size = shared_intermediate,
        .norm_topk_prob = true,
        .output_gate_type = .sigmoid,
        .max_position_embeddings = tokens,
    };
}

/// The checkpoint's router normalises its top-k probabilities.
fn normTopkProb() bool {
    assert(top_k_total < experts_total);
    return true;
}

/// Inputs of one block evaluation, kept in the dtypes the GPU and oracle share.
const Fixture = struct {
    tokens: u32,
    gate: []f32,
    x_bf16: []u16,
    x_f32: []f32,
    x_quantized: []f32,
    shared: SharedHost,

    fn init(
        allocator: std.mem.Allocator,
        tokens: u32,
        seed: u32,
    ) !Fixture {
        assert(tokens > 0);
        assert(seed != 0);

        const fixture: Fixture = .{
            .tokens = tokens,
            .gate = try allocator.alloc(f32, @as(usize, experts_total) * hidden_size),
            .x_bf16 = try allocator.alloc(u16, @as(usize, tokens) * hidden_size),
            .x_f32 = try allocator.alloc(f32, @as(usize, tokens) * hidden_size),
            .x_quantized = try allocator.alloc(f32, @as(usize, tokens) * hidden_size),
            .shared = try SharedHost.init(allocator),
        };
        fillGate(fixture.gate, .random);
        fillInput(fixture.x_bf16, fixture.x_f32, seed);
        quantizeInput(fixture.x_f32, fixture.x_quantized);
        return fixture;
    }

    fn deinit(fixture: *Fixture, allocator: std.mem.Allocator) void {
        assert(fixture.gate.len > 0);
        assert(fixture.x_quantized.len > 0);

        fixture.shared.deinit(allocator);
        allocator.free(fixture.x_quantized);
        allocator.free(fixture.x_f32);
        allocator.free(fixture.x_bf16);
        allocator.free(fixture.gate);
    }

    /// Uploads the router gate and the shared expert into a stage.
    fn uploadWeights(
        fixture: *const Fixture,
        allocator: std.mem.Allocator,
        stream: *const cuda_context.Stream,
        stage: *const Stage,
    ) !void {
        assert(fixture.shared.gate_up.len > 0);
        assert(stage.tokens_max >= fixture.tokens);

        try uploadBf16(allocator, stream, &stage.gate, fixture.gate);
        try uploadBf16(allocator, stream, &stage.shared_gate_up, fixture.shared.gate_up);
        try uploadBf16(allocator, stream, &stage.shared_down, fixture.shared.down);
        try uploadF32(stream, &stage.shared_gate_logit, fixture.shared.gate_logit);
    }

    /// Uploads one input stream (`seed` selects the realisation).
    fn uploadInput(
        fixture: *const Fixture,
        allocator: std.mem.Allocator,
        stream: *const cuda_context.Stream,
        stage: *const Stage,
        seed: u32,
    ) !void {
        assert(fixture.x_bf16.len > 0);
        assert(stage.x.raw.bytes >= @as(u64, fixture.tokens) * hidden_size * 2);

        if (seed == input_seed) {
            try uploadAt(stream, &stage.x.raw, 0, std.mem.sliceAsBytes(fixture.x_bf16));
        } else {
            const other = try allocator.alloc(
                u16,
                @as(usize, fixture.tokens) * hidden_size,
            );
            defer allocator.free(other);
            const other_f32 = try allocator.alloc(
                f32,
                @as(usize, fixture.tokens) * hidden_size,
            );
            defer allocator.free(other_f32);
            fillInput(other, other_f32, seed);
            try uploadAt(stream, &stage.x.raw, 0, std.mem.sliceAsBytes(other));
        }
    }
};

/// Fills `[tokens, hidden]` bf16 input rows and their f32 mirror.
fn fillInput(x_bf16: []u16, x_f32: []f32, seed: u32) void {
    assert(x_bf16.len == x_f32.len);
    assert(x_bf16.len % hidden_size == 0);
    assert(seed != 0);

    var gen = Generator.init(seed);
    const tokens = x_bf16.len / hidden_size;
    for (0..tokens) |token| {
        const scale = 1.0 + 0.5 * gen.signed();
        for (0..hidden_size) |column| {
            const value = gen.signed() * scale;
            const half = quant.f32_to_bf16(value);
            x_bf16[token * hidden_size + column] = half;
            x_f32[token * hidden_size + column] = quant.bf16_to_f32(half);
        }
    }
}

/// Quantises each input row in place with the kernel's per-16 FP4 recipe, so
/// the oracle multiplies exactly the values the MMA multiplies.
fn quantizeInput(x_f32: []const f32, x_quantized: []f32) void {
    assert(x_f32.len == x_quantized.len);
    assert(x_f32.len % hidden_size == 0);

    var packed_row: [hidden_size / 2]u8 = undefined;
    var scales: [hidden_size / nvfp4_block]u8 = undefined;
    const tokens = x_f32.len / hidden_size;
    for (0..tokens) |token| {
        const row = x_quantized[token * hidden_size ..][0..hidden_size];
        @memcpy(row, x_f32[token * hidden_size ..][0..hidden_size]);
        quantizeActivationRow(row, packed_row[0..], scales[0..]);
    }
}

/// Quantises then dequantises one activation row with the kernel's per-16
/// `scale_vec::4X` recipe (`amax / 6` as ue4m3, no per-tensor scale). Mirrors
/// the recipe the I-006b harness established.
fn quantizeActivationRow(row: []f32, packed_row: []u8, scales: []u8) void {
    assert(row.len % nvfp4_block == 0);
    assert(packed_row.len == row.len / 2);
    assert(scales.len == row.len / nvfp4_block);

    host_quant.quantizeWeightRow(row, 1.0, packed_row, scales);
    quant.dequant_nvfp4_row(packed_row, @ptrCast(scales), 1.0, row);
}

/// The oracle's router-only weight view, for tests that exercise routing alone.
fn routeWeights(router: []const f32) ref_moe.Weights {
    assert(router.len > 0);

    var weights = ref_moe.Weights{
        .router = router,
        .gate_proj = undefined,
        .up_proj = undefined,
        .down_proj = undefined,
        .shared_gate = &[_]f32{},
        .shared_up = &[_]f32{},
        .shared_down = &[_]f32{},
        .shared_gate_logit = &[_]f32{},
    };
    for (&weights.gate_proj) |*slice| {
        slice.* = &[_]f32{};
    }
    for (&weights.up_proj) |*slice| {
        slice.* = &[_]f32{};
    }
    for (&weights.down_proj) |*slice| {
        slice.* = &[_]f32{};
    }
    return weights;
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

// The synthetic tie cases below are the router's tie-breaking gate. They
// compare against `ref/moe.zig`'s `topk_descending`, which selects the lowest
// index of an equal group. Inferno fixes that order deliberately; torch does
// not promise one, and says so itself - the `torch.topk` docstring reads "the
// indices of tied elements are not guaranteed to be stable" - and on CPU
// torch 2.15.0+cpu the top 10 of 512 equal probabilities is experts 344 337
// 338 339 340 341 342 343 350 349, not the ten lowest. The repro is in the
// `moe_router_topk` header in moe.cu. The oracle is therefore the only tie
// contract this kernel can be gated against.
test "the router matches the oracle on random and tied logits" {
    const allocator = std.testing.allocator;
    var harness = try Harness.open();
    defer harness.close();

    const tokens: u32 = 16;
    var stage = try Stage.init(tokens, experts_total, top_k_total);
    defer stage.deinit();
    var fixture = try Fixture.init(allocator, tokens, input_seed);
    defer fixture.deinit(allocator);
    fillExactInput(fixture.x_bf16, fixture.x_f32);
    try fixture.uploadWeights(allocator, &harness.stream, &stage);
    try fixture.uploadInput(allocator, &harness.stream, &stage, input_seed);

    const config = oracleConfig(tokens);
    var scratch = try ref_moe.Scratch.init(allocator, &config);
    defer scratch.deinit(allocator);

    const indices = try allocator.alloc(u32, @as(usize, tokens) * top_k_total);
    defer allocator.free(indices);
    const weights = try allocator.alloc(f32, @as(usize, tokens) * top_k_total);
    defer allocator.free(weights);

    const variants = [_]GateVariant{ .random, .groups, .pairs, .equal };
    for (variants) |variant| {
        fillGate(fixture.gate, variant);
        try uploadBf16(allocator, &harness.stream, &stage.gate, fixture.gate);
        try launchRouterLogits(
            &harness.kernels,
            &harness.stream,
            &stage.x.raw,
            &stage.gate,
            &stage.logits,
            tokens,
            stage.n_padded,
            hidden_size,
        );
        try launchRouterTopk(
            &harness.kernels,
            &harness.stream,
            &stage.logits,
            &stage.indices,
            &stage.router_weights,
            tokens,
            stage.n_padded,
            stage.n_experts,
            stage.top_k,
        );
        try downloadSlice(&harness.stream, indices, &stage.indices);
        try downloadSlice(&harness.stream, weights, &stage.router_weights);

        var router = routeWeights(fixture.gate);
        ref_moe.forward_route(fixture.x_f32, tokens, &router, &scratch, &config, .f32);

        var worst_relative: f64 = 0;
        for (0..@as(usize, tokens) * top_k_total) |index| {
            try std.testing.expectEqual(scratch.topk_indices[index], indices[index]);
            const expected = scratch.topk_values[index];
            const actual = weights[index];
            worst_relative = @max(
                worst_relative,
                @abs(@as(f64, actual) - @as(f64, expected)) / @abs(@as(f64, expected)),
            );
        }
        if (worst_relative > 1e-6) {
            std.debug.print(
                "  FAIL router {s}: relative weight error {e:.3}\n",
                .{ @tagName(variant), worst_relative },
            );
            return error.RouterWeightMismatch;
        }
        std.debug.print(
            "router {s:<7} {d} tokens: indices exact, max relative weight error {e:.3}\n",
            .{ @tagName(variant), tokens, worst_relative },
        );

        // Tie structure, asserted directly as well as through the oracle: a
        // group of equal experts must select the lowest indices in ascending
        // order, never a later member of the group.
        switch (variant) {
            .equal => for (0..top_k_total) |slot| {
                try std.testing.expectEqual(@as(u32, @intCast(slot)), indices[slot]);
            },
            .groups => {
                const group = indices[0] / 32;
                for (0..top_k_total) |slot| {
                    try std.testing.expectEqual(
                        group * 32 + @as(u32, @intCast(slot)),
                        indices[slot],
                    );
                }
                std.debug.print(
                    "  group tie: top-10 = experts {d}..{d} (lowest indices of the winning group)\n",
                    .{ indices[0], indices[top_k_total - 1] },
                );
            },
            else => {},
        }
    }

    // Realistic magnitudes: the two engines sum each 2560-term logit in
    // different f32 orders, so their logits agree to ~2e-6 relative. The
    // selection must still be exact; the weight residual is reported because
    // the 1e-6 weight contract is pinned above on identical logits.
    fillGate(fixture.gate, .random);
    fillInput(fixture.x_bf16, fixture.x_f32, input_seed);
    try uploadBf16(allocator, &harness.stream, &stage.gate, fixture.gate);
    try fixture.uploadInput(allocator, &harness.stream, &stage, input_seed);
    try launchRouterLogits(
        &harness.kernels,
        &harness.stream,
        &stage.x.raw,
        &stage.gate,
        &stage.logits,
        tokens,
        stage.n_padded,
        hidden_size,
    );
    try launchRouterTopk(
        &harness.kernels,
        &harness.stream,
        &stage.logits,
        &stage.indices,
        &stage.router_weights,
        tokens,
        stage.n_padded,
        stage.n_experts,
        stage.top_k,
    );
    try downloadSlice(&harness.stream, indices, &stage.indices);
    try downloadSlice(&harness.stream, weights, &stage.router_weights);
    const logits = try allocator.alloc(f32, @as(usize, tokens) * stage.n_padded);
    defer allocator.free(logits);
    try downloadSlice(&harness.stream, logits, &stage.logits);
    var router = routeWeights(fixture.gate);
    ref_moe.forward_route(fixture.x_f32, tokens, &router, &scratch, &config, .f32);
    const logit_comparison = compareOutput(
        logits[0 .. @as(usize, tokens) * stage.n_padded],
        scratch.router_logits[0 .. @as(usize, tokens) * experts_total],
    );
    var realistic_weights: f64 = 0;
    for (0..@as(usize, tokens) * top_k_total) |index| {
        try std.testing.expectEqual(scratch.topk_indices[index], indices[index]);
        realistic_weights = @max(
            realistic_weights,
            @abs(@as(f64, weights[index]) -
                @as(f64, scratch.topk_values[index])) / @abs(@as(f64, scratch.topk_values[index])),
        );
    }
    std.debug.print(
        "router realistic 16 tokens: indices exact, logit relative error {e:.3} (f32 accumulation order), weight residual {e:.3}\n",
        .{ logit_comparison.relative(), realistic_weights },
    );
}

/// The selection the single-block router ran before the threaded one, written
/// out again: scan every candidate in index order, keep the first maximum
/// (`>` keeps the lower expert of an equal pair), mask the pick, repeat `top_k`
/// times, then `norm_topk_prob`'s sum in selection order. The threaded kernel
/// must produce these ids in this order, byte for byte, at the decode shape.
fn serialRouterSelection(
    probs: []const f32,
    indices: []u32,
    weights: []f32,
) void {
    assert(probs.len > 0);
    assert(probs.len <= @as(usize, experts_total));
    assert(indices.len == weights.len);
    assert(indices.len > 0 and indices.len <= probs.len);

    var taken: [experts_total]bool = [_]bool{false} ** experts_total;
    var selected: [experts_total]f32 = undefined;
    for (indices, 0..) |*index, slot| {
        var best: u32 = 0;
        var best_value = -std.math.inf(f32);
        for (probs, 0..) |candidate, candidate_index| {
            if (taken[candidate_index]) {
                continue;
            } else if (candidate > best_value) {
                best_value = candidate;
                best = @intCast(candidate_index);
            }
        }
        taken[best] = true;
        selected[slot] = best_value;
        index.* = best;
    }
    var norm: f32 = 0.0;
    for (selected[0..indices.len]) |value| {
        norm += value;
    }
    const scale = 1.0 / norm;
    for (weights, selected[0..indices.len]) |*weight, value| {
        weight.* = value * scale;
    }
}

/// The logit rows the threaded selection is gated on: each one makes a
/// different kind of tie, and every tie is *exact* (equal f32 logits, not close
/// ones) so the induced selection order is the same on the host and the device
/// whatever either `exp` rounds to.
const RouterTie = enum {
    /// Every expert equal: the ten lowest ids must come out in ascending order.
    all_equal,
    /// Eleven levels over 512 experts, so ties span warps and threads.
    strided,
    /// A unique maximum at the last expert and the runner-up at the first: a
    /// reduction that drops the last thread's or the last warp's candidate
    /// picks the wrong expert here.
    ends,
    /// Twelve equal maxima for ten slots: the tie rule decides the boundary.
    twelve,
};

/// Fills one logit row with the tie structure `tie` names.
fn fillRouterLogits(row: []f32, tie: RouterTie) void {
    assert(row.len == @as(usize, experts_total));

    for (row, 0..) |*value, expert| {
        value.* = switch (tie) {
            .all_equal => 0.0,
            .strided => @floatFromInt((expert * 37) % 11),
            .ends => if (expert + 1 == experts_total)
                2.0
            else if (expert == 0)
                1.0
            else
                0.0,
            .twelve => if (expert < 12) 1.0 else 0.0,
        };
    }
}

/// The softmax the kernel computes, on the host, in the kernel's order: the
/// serial index-order probability sum and the `1 / total` normalisation, then
/// the probabilities the selection runs on.
fn routerProbabilities(logits: []const f32, probs: []f32) void {
    assert(logits.len == probs.len);
    assert(logits.len > 0);

    var largest = -std.math.inf(f32);
    for (logits) |value| {
        largest = @max(largest, value);
    }
    for (logits, probs) |value, *probability| {
        probability.* = @exp(value - largest);
    }
    var total: f32 = 0.0;
    for (probs) |value| {
        total += value;
    }
    const inverse = 1.0 / total;
    for (probs) |*probability| {
        probability.* *= inverse;
    }
}

test "the threaded router selection is the serial selection" {
    const allocator = std.testing.allocator;
    var harness = try Harness.open();
    defer harness.close();

    const tokens: u32 = 1;
    const logits = try allocate(@as(u64, experts_total) * 4);
    defer logits.free();
    const indices = try allocate(@as(u64, top_k_total) * 4);
    defer indices.free();
    const router_weights = try allocate(@as(u64, top_k_total) * 4);
    defer router_weights.free();

    const row = try allocator.alloc(f32, experts_total);
    defer allocator.free(row);
    const probs = try allocator.alloc(f32, experts_total);
    defer allocator.free(probs);
    const expected_indices = try allocator.alloc(u32, top_k_total);
    defer allocator.free(expected_indices);
    const expected_weights = try allocator.alloc(f32, top_k_total);
    defer allocator.free(expected_weights);
    const measured_indices = try allocator.alloc(u32, top_k_total);
    defer allocator.free(measured_indices);
    const measured_weights = try allocator.alloc(f32, top_k_total);
    defer allocator.free(measured_weights);

    for (std.enums.values(RouterTie)) |tie| {
        fillRouterLogits(row, tie);
        try uploadF32(&harness.stream, &logits, row);
        try launchRouterTopk(
            &harness.kernels,
            &harness.stream,
            &logits,
            &indices,
            &router_weights,
            tokens,
            experts_total,
            experts_total,
            top_k_total,
        );
        try downloadSlice(&harness.stream, measured_indices, &indices);
        try downloadSlice(&harness.stream, measured_weights, &router_weights);

        routerProbabilities(row, probs);
        serialRouterSelection(probs, expected_indices, expected_weights);

        // Ids and their order, exactly: this is the contract the serial
        // selection had, and a tie is where a threaded reduction can break it.
        try std.testing.expectEqualSlices(u32, expected_indices, measured_indices);
        var worst: f64 = 0.0;
        for (expected_weights, measured_weights) |expected, measured| {
            try std.testing.expect(expected > 0.0);
            worst = @max(
                worst,
                @abs(@as(f64, measured) - @as(f64, expected)) / @as(f64, expected),
            );
        }
        // The weights carry the same sum in the same order, so the only
        // residual left is the host's `exp` against CUDA's (about one ulp);
        // with every candidate equal that residual is exactly zero because both
        // exponentials are `exp(0) = 1`.
        try std.testing.expect(worst <= 1e-6);
        if (tie == .all_equal) {
            try std.testing.expectEqual(@as(f64, 0.0), worst);
        }
        std.debug.print(
            "router selection {s:<10}: ids {any}, weight residual {e:.3}\n",
            .{ @tagName(tie), measured_indices[0..4], worst },
        );
    }
}

test "the permute builds a stable expert-sorted list" {
    const allocator = std.testing.allocator;
    var harness = try Harness.open();
    defer harness.close();

    const tokens: u32 = 64;
    var stage = try Stage.init(tokens, experts_total, top_k_total);
    defer stage.deinit();
    const pairs: usize = @as(usize, tokens) * top_k_total;
    const planned = stage.plan(tokens);

    // Expert 7 is routed by the first 24 tokens twice; those pairs must come out
    // in token order, which is what makes the sort stable.
    var indices: [pairs]u32 = undefined;
    for (0..tokens) |token| {
        for (0..top_k_total) |slot| {
            indices[token * top_k_total + slot] =
                if (token < 24 and slot < 2)
                    7
                else
                    @intCast((token * 37 + slot * 101 + 11) % experts_total);
        }
    }
    try uploadAt(
        &harness.stream,
        &stage.indices,
        0,
        std.mem.sliceAsBytes(indices[0..]),
    );
    try launchPermute(
        &harness.kernels,
        &harness.stream,
        &stage.indices,
        tokens,
        top_k_total,
        experts_total,
        &stage.row_index,
        &stage.assign_pos,
        &stage.expert_offsets,
        &stage.expert_counts,
        planned.rows,
    );

    const counts = try allocator.alloc(u32, experts_total);
    defer allocator.free(counts);
    const offsets = try allocator.alloc(u32, experts_total + 1);
    defer allocator.free(offsets);
    const positions = try allocator.alloc(u32, pairs);
    defer allocator.free(positions);
    const rows = try allocator.alloc(u32, planned.rows);
    defer allocator.free(rows);
    try downloadSlice(&harness.stream, counts, &stage.expert_counts);
    try downloadSlice(&harness.stream, offsets, &stage.expert_offsets);
    try downloadSlice(&harness.stream, positions, &stage.assign_pos);
    try downloadSlice(&harness.stream, rows, &stage.row_index);

    // CPU reference: the same counting sort, in pair order.
    var expected_counts: [experts_total]u32 = [_]u32{0} ** experts_total;
    for (indices[0..]) |expert| {
        expected_counts[expert] += 1;
    }
    var expected_offsets: [experts_total + 1]u32 = undefined;
    var cursor: u32 = 0;
    for (0..experts_total) |expert| {
        expected_offsets[expert] = cursor;
        try std.testing.expectEqual(@as(u32, 0), cursor % mma_rows);
        cursor += (expected_counts[expert] + mma_rows - 1) / mma_rows * mma_rows;
    }
    expected_offsets[experts_total] = cursor;
    try std.testing.expect(cursor <= planned.rows);
    try std.testing.expectEqual(@as(u32, 0), cursor % mma_rows);

    const expected_rows = try allocator.alloc(u32, planned.rows);
    defer allocator.free(expected_rows);
    @memset(expected_rows, 0xffffffff);
    var expected_positions: [pairs]u32 = undefined;
    for (0..experts_total) |expert| {
        var position = expected_offsets[expert];
        for (indices[0..], 0..) |routed, pair| {
            if (routed == expert) {
                expected_rows[position] = @intCast(pair / top_k_total);
                expected_positions[pair] = position - expected_offsets[expert];
                position += 1;
            }
        }
    }
    var assignments: u32 = 0;
    for (0..experts_total) |expert| {
        try std.testing.expectEqual(expected_counts[expert], counts[expert]);
        try std.testing.expectEqual(expected_offsets[expert], offsets[expert]);
        assignments += counts[expert];
    }
    try std.testing.expectEqual(@as(u32, @intCast(pairs)), assignments);
    try std.testing.expectEqual(expected_offsets[experts_total], offsets[experts_total]);

    // The gathered list: stable expert order, then padding out to the tile.
    for (0..experts_total) |expert| {
        const start = expected_offsets[expert];
        const count = expected_counts[expert];
        var row = start + count;
        while (row < expected_offsets[expert + 1]) : (row += 1) {
            try std.testing.expectEqual(@as(u32, 0xffffffff), rows[row]);
        }
    }
    // Slots past the live tile count are invalid too: the grouped GEMM's grid
    // covers the upper bound, and every such block must exit without work.
    for (cursor..planned.rows) |row| {
        try std.testing.expectEqual(@as(u32, 0xffffffff), rows[row]);
    }
    try std.testing.expectEqualSlices(u32, expected_rows, rows);
    try std.testing.expectEqualSlices(u32, expected_positions[0..], positions);
    try std.testing.expectEqualSlices(u32, expected_offsets[0..], offsets);

    // Stable within the repeated expert: the two slots of a token stay
    // adjacent, in token order (non-decreasing, since both name one token).
    for (1..counts[7]) |index| {
        try std.testing.expect(rows[offsets[7] + index - 1] <= rows[offsets[7] + index]);
    }
    std.debug.print(
        "permute: {d} assignments, {d} padding rows, {d} hit experts, stable expert 7 = {d} rows\n",
        .{
            assignments,
            offsets[experts_total] - assignments,
            experts_total - std.mem.count(u32, counts, &[_]u32{0}),
            counts[7],
        },
    );
}

/// One full-block evaluation: the device stage, the prepared weights, the host
/// fixtures and the oracle scratch all live here.
const Session = struct {
    allocator: std.mem.Allocator,
    harness: *Harness,
    tokens: u32,
    stage: Stage,
    weights: ExpertWeights,
    fixture: Fixture,
    config: ref_fixtures.RefConfig,
    scratch: ref_moe.Scratch,
    indices: []u32,
    router_weights: []f32,
    counts: []u32,
    offsets: []u32,
    hosts: ?[]HostExpert,
    output: []f32,
    reference: []f32,

    fn open(
        allocator: std.mem.Allocator,
        harness: *Harness,
        tokens: u32,
    ) !Session {
        assert(tokens > 0);
        assert(tokens <= 2048);

        const config = oracleConfig(tokens);
        var session: Session = .{
            .allocator = allocator,
            .harness = harness,
            .tokens = tokens,
            .stage = try Stage.init(tokens, experts_total, top_k_total),
            .weights = try ExpertWeights.init(experts_total),
            .fixture = try Fixture.init(allocator, tokens, input_seed),
            .config = config,
            .scratch = try ref_moe.Scratch.init(allocator, &config),
            .indices = try allocator.alloc(u32, @as(usize, tokens) * top_k_total),
            .router_weights = try allocator.alloc(f32, @as(usize, tokens) * top_k_total),
            .counts = try allocator.alloc(u32, experts_total),
            .offsets = try allocator.alloc(u32, experts_total + 1),
            .hosts = null,
            .output = try allocator.alloc(f32, @as(usize, tokens) * hidden_size),
            .reference = try allocator.alloc(f32, @as(usize, tokens) * hidden_size),
        };
        try session.fixture.uploadWeights(allocator, &harness.stream, &session.stage);
        try session.fixture.uploadInput(allocator, &harness.stream, &session.stage, input_seed);
        return session;
    }

    fn close(session: *Session) void {
        assert(session.output.len > 0);
        assert(session.stage.tokens_max == session.tokens);

        if (session.hosts) |hosts| {
            releaseExperts(session.allocator, hosts);
        }
        session.allocator.free(session.reference);
        session.allocator.free(session.output);
        session.allocator.free(session.offsets);
        session.allocator.free(session.counts);
        session.allocator.free(session.router_weights);
        session.allocator.free(session.indices);
        session.scratch.deinit(session.allocator);
        session.fixture.deinit(session.allocator);
        session.weights.deinit();
        session.stage.deinit();
    }

    /// Runs the router on the first input, checks it against the oracle, then on
    /// a second input so the weight preparation covers the union of both.
    fn route(session: *Session) !void {
        const tokens = session.tokens;
        const stream = &session.harness.stream;
        const kernels = &session.harness.kernels;
        try session.stage.runDispatch(kernels, stream, tokens);
        try downloadSlice(stream, session.indices, &session.stage.indices);
        try downloadSlice(stream, session.router_weights, &session.stage.router_weights);
        try downloadSlice(stream, session.counts, &session.stage.expert_counts);
        try downloadSlice(stream, session.offsets, &session.stage.expert_offsets);

        var router = routeWeights(session.fixture.gate);
        ref_moe.forward_route(
            session.fixture.x_f32,
            tokens,
            &router,
            &session.scratch,
            &session.config,
            .f32,
        );
        var worst: f64 = 0;
        for (0..@as(usize, tokens) * top_k_total) |index| {
            try std.testing.expectEqual(
                session.scratch.topk_indices[index],
                session.indices[index],
            );
            const expected = session.scratch.topk_values[index];
            worst = @max(
                worst,
                @abs(@as(f64, session.router_weights[index]) -
                    @as(f64, expected)) / @abs(@as(f64, expected)),
            );
        }
        // The selection is the gate: indices must match exactly. The weights
        // are reported rather than gated at 1e-6 here because the two engines
        // sum each 2560-term logit in different orders, so their f32 logits
        // differ by ~1e-6 relative; the router test pins the 1e-6 weight
        // contract on exact-logit inputs.
        if (worst > 1e-4) {
            return error.RouterWeightMismatch;
        }
        std.debug.print(
            "block router {d} tokens {d} experts: indices exact vs oracle, max relative weight residual {e:.3} (f32 logit accumulation order)\n",
            .{ tokens, experts_total, worst },
        );

        try session.fixture.uploadInput(
            session.allocator,
            stream,
            &session.stage,
            second_input_seed,
        );
        try session.stage.runDispatch(kernels, stream, tokens);
        const second = try session.allocator.alloc(u32, @as(usize, tokens) * top_k_total);
        defer session.allocator.free(second);
        try downloadSlice(stream, second, &session.stage.indices);

        var seen: [experts_total]bool = [_]bool{false} ** experts_total;
        var union_list: [experts_total]u32 = undefined;
        var union_len: usize = 0;
        for ([_][]const u32{ session.indices, second }) |list| {
            for (list) |expert| {
                assert(expert < experts_total);
                if (!seen[expert]) {
                    seen[expert] = true;
                    union_list[union_len] = expert;
                    union_len += 1;
                }
            }
        }
        session.hosts = try prepareExperts(
            session.allocator,
            stream,
            &session.weights,
            union_list[0..union_len],
            session.counts,
            session.offsets,
        );
        try session.fixture.uploadInput(
            session.allocator,
            stream,
            &session.stage,
            input_seed,
        );
        std.debug.print(
            "prepared {d} distinct experts ({d} assignments over {d} experts, {d} padded rows)\n",
            .{ union_len, tokens * top_k_total, session.counts.len, session.offsets[experts_total] },
        );
    }

    /// The native FP4 block against an as-multiplied f32 oracle: the same
    /// quantised activations and dequantised weights at both stages. Then the
    /// labelled W4A4 trade against the model's unquantised reference.
    fn checkFp4(session: *Session) !void {
        const allocator = session.allocator;
        const hosts = session.hosts orelse return error.ExpertsNotPrepared;
        try session.stage.run(
            &session.harness.kernels,
            &session.harness.stream,
            &session.weights,
            session.tokens,
        );
        try downloadSlice(&session.harness.stream, session.output, &session.stage.out);

        var multiplied = try OracleExperts.init(allocator, hosts, .as_multiplied);
        defer multiplied.deinit(allocator);
        try buildRoutedReference(
            allocator,
            &multiplied,
            hosts,
            session.indices,
            session.router_weights,
            session.fixture.x_quantized,
            session.tokens,
            session.reference,
        );
        var weights = oracleWeights(&multiplied, hosts, session.fixture.gate, &session.fixture.shared);
        ref_moe.forward_shared(
            session.fixture.x_f32,
            session.tokens,
            &weights,
            &session.scratch,
            &session.config,
        );
        for (0..session.reference.len) |index| {
            session.reference[index] += session.scratch.shared_out[index];
        }
        const comparison = compareOutput(session.output, session.reference);
        std.debug.print(
            "MoE FP4 block: max_abs={e:.3} max|ref|={e:.3} relative={e:.3} (gate 2e-2, as-multiplied operands)\n",
            .{ comparison.max_abs_err, comparison.max_reference, comparison.relative() },
        );
        if (comparison.relative() > 2e-2) {
            return error.Fp4BlockMismatch;
        }

        // The model reference: the checkpoint's original f32 weights and the
        // unquantised activations. The gap is the W4A4 trade, reported only.
        var original = try OracleExperts.init(allocator, hosts, .original);
        defer original.deinit(allocator);
        var original_weights = oracleWeights(&original, hosts, session.fixture.gate, &session.fixture.shared);
        ref_moe.forward_route(
            session.fixture.x_f32,
            session.tokens,
            &original_weights,
            &session.scratch,
            &session.config,
            .f32,
        );
        ref_moe.forward_experts(
            session.fixture.x_f32,
            session.tokens,
            &original_weights,
            &session.scratch,
            &session.config,
        );
        ref_moe.forward_shared(
            session.fixture.x_f32,
            session.tokens,
            &original_weights,
            &session.scratch,
            &session.config,
        );
        fillReference(session);
        const trade = compareOutput(session.output, session.reference);
        std.debug.print(
            "MoE FP4 block vs f32 model reference: relative={e:.3} max_abs={e:.3} (labelled W4A4 trade, not a gate)\n",
            .{ trade.relative(), trade.max_abs_err },
        );
    }

    /// Prints the hit histogram and proves the block is not vacuous.
    fn checkNonVacuity(session: *Session) !void {
        const allocator = session.allocator;
        const stream = &session.harness.stream;
        var nonzero: u32 = 0;
        var assignments: u32 = 0;
        var max_count: u32 = 0;
        for (session.counts) |count| {
            if (count > 0) {
                nonzero += 1;
            }
            assignments += count;
            max_count = @max(max_count, count);
        }
        std.debug.print("expert hit histogram ({d} non-zero, sum {d}):", .{ nonzero, assignments });
        for (session.counts, 0..) |count, expert| {
            if (count > 0) {
                std.debug.print(" {d}:{d}", .{ expert, count });
            }
        }
        std.debug.print("\n", .{});
        try std.testing.expectEqual(
            session.tokens * top_k_total,
            assignments,
        );
        try std.testing.expect(nonzero > 1);
        try std.testing.expect(max_count >= 1);

        const planned = session.stage.plan(session.tokens);
        const padded = session.offsets[experts_total];
        try std.testing.expect(padded <= planned.rows);
        const rows = try allocator.alloc(u32, planned.rows);
        defer allocator.free(rows);
        try downloadSlice(stream, rows, &session.stage.row_index);
        var invalid: u32 = 0;
        for (rows) |row| {
            if (row == 0xffffffff) {
                invalid += 1;
            }
        }
        // Padding inside the hit experts' last tiles, plus the slots between the
        // live tile count and the grid's upper bound, which must all be invalid.
        try std.testing.expectEqual(
            padded - assignments + (planned.rows - padded),
            invalid,
        );
        std.debug.print(
            "padded rows: {d} of {d} gathered rows ({d} invalid markers: {d} in-expert + {d} past the live tile count, 16-row MMA alignment)\n",
            .{ padded - assignments, planned.rows, invalid, padded - assignments, planned.rows - padded },
        );

        try session.fixture.uploadInput(
            allocator,
            stream,
            &session.stage,
            second_input_seed,
        );
        try session.stage.run(
            &session.harness.kernels,
            stream,
            &session.weights,
            session.tokens,
        );
        const second = try allocator.alloc(f32, @as(usize, session.tokens) * hidden_size);
        defer allocator.free(second);
        try downloadSlice(stream, second, &session.stage.out);
        var differing: usize = 0;
        for (session.output, second) |first, other| {
            if (@as(u32, @bitCast(first)) != @as(u32, @bitCast(other))) {
                differing += 1;
            }
        }
        if (differing == 0) {
            return error.IdenticalOutputs;
        }
        std.debug.print(
            "two different inputs: {d} of {d} outputs differ\n",
            .{ differing, second.len },
        );
        try session.fixture.uploadInput(allocator, stream, &session.stage, input_seed);
    }

    /// The exact BF16-dequantised reference path against the same oracle, with
    /// both shared-expert implementations on the same routed output: the FFMA
    /// path first (the pre-tensor-core number), then the shipped tensor-core
    /// path, which is the one gated at 5e-4.
    fn checkExact(session: *Session) !void {
        const allocator = session.allocator;
        const hosts = session.hosts orelse return error.ExpertsNotPrepared;
        const planned = session.stage.plan(session.tokens);
        var exact = try Exact.init(allocator, planned.rows);
        defer exact.deinit(allocator);

        const ffma_output = try allocator.alloc(f32, @as(usize, session.tokens) * hidden_size);
        defer allocator.free(ffma_output);
        try runExact(
            &session.stage,
            &session.harness.kernels,
            &session.harness.stream,
            &exact,
            hosts,
            session.tokens,
            .exact_ffma,
        );
        try downloadSlice(&session.harness.stream, ffma_output, &session.stage.out);

        var multiplied = try OracleExperts.init(allocator, hosts, .as_multiplied);
        defer multiplied.deinit(allocator);
        var weights = oracleWeights(&multiplied, hosts, session.fixture.gate, &session.fixture.shared);
        ref_moe.forward_route(
            session.fixture.x_f32,
            session.tokens,
            &weights,
            &session.scratch,
            &session.config,
            .f32,
        );
        ref_moe.forward_experts(
            session.fixture.x_f32,
            session.tokens,
            &weights,
            &session.scratch,
            &session.config,
        );
        ref_moe.forward_shared(
            session.fixture.x_f32,
            session.tokens,
            &weights,
            &session.scratch,
            &session.config,
        );
        fillReference(session);
        const ffma = compareOutput(ffma_output, session.reference);
        std.debug.print(
            "MoE exact BF16-dequant block, shared expert on the FFMA path: max_abs={e:.3} max|ref|={e:.3} relative={e:.3} (gate 5e-4)\n",
            .{ ffma.max_abs_err, ffma.max_reference, ffma.relative() },
        );

        try runExact(
            &session.stage,
            &session.harness.kernels,
            &session.harness.stream,
            &exact,
            hosts,
            session.tokens,
            .tensor_core,
        );
        try downloadSlice(&session.harness.stream, session.output, &session.stage.out);
        const comparison = compareOutput(session.output, session.reference);
        std.debug.print(
            "MoE exact BF16-dequant block, shared expert on the BF16 tensor-core path: max_abs={e:.3} max|ref|={e:.3} relative={e:.3} (gate 5e-4)\n",
            .{ comparison.max_abs_err, comparison.max_reference, comparison.relative() },
        );
        const shared_delta = compareOutput(session.output, ffma_output);
        std.debug.print(
            "MoE shared expert tensor-core vs FFMA on the same inputs: max_abs={e:.3} relative={e:.3} (gate 1e-4; operand split 2^-18, accumulation order)\n",
            .{ shared_delta.max_abs_err, shared_delta.relative() },
        );
        // The witness gate. The tensor-core path may move the last digits of the
        // f32 result, not approach the block gate: one part in 1e4 of the FFMA
        // path's own output is the whole budget, and it fires if the shared
        // expert ever stops splitting its down-projection activation.
        if (shared_delta.relative() > 1e-4) {
            return error.SharedPathDivergence;
        }
        if (comparison.relative() > 5e-4) {
            return error.ExactBlockMismatch;
        }
    }
};

/// Sums the oracle's routed and shared outputs into the comparison buffer.
fn fillReference(session: *Session) void {
    assert(session.scratch.expert_out.len >= @as(usize, session.tokens) * hidden_size);
    assert(session.reference.len == @as(usize, session.tokens) * hidden_size);

    for (0..session.reference.len) |index| {
        session.reference[index] =
            session.scratch.expert_out[index] + session.scratch.shared_out[index];
    }
}

/// Which side of the DRAM tier the expert weights are on for a timed phase.
const Cache = enum { warm, cold };

/// Which part of the block a measurement times.
const Phase = enum { block, routed, shared, dispatch, combine };

/// One phase's `samples_per_measurement` launches: median and worst.
const Timing = struct {
    median_ns: u64,
    max_ns: u64,
};

/// One RTX 5060 Ti's block-scaled FP4 tensor-core peak: the denominator
/// `plan.md` §7c quotes routed efficiency against.
const fp4_peak_tflops: f64 = 192.5;

/// The shared expert's cost per token per layer before it moved onto the bf16
/// tensor cores: M-001's measured 20,261.8 us at M=16,384 warm on one GPU,
/// i.e. 1.237 us. This box's own pre-change run of the same sweep measured
/// 1.292 us, so the bound holds the shipped path to the better of the two.
const shared_micros_per_token_before: f64 = 1.237;

/// Text layers that run this block (`mem/placement.zig`'s `layer_count`). The
/// sweep measures one layer; the derived row multiplies by this and nothing
/// else.
const model_moe_layers: u32 = 48;

/// The cold tier's source: every expert byte in pinned host memory, taken from
/// the bytes the device holds so a cold phase differs from a warm one only in
/// the transfer.
///
/// The kernels read device pointers, so an evicted slab cannot be executed at
/// all; the cold cost is the fetch that makes it resident again. That fetch is
/// a real PCIe transfer of the same bytes, timed inside the phase, and the warm
/// run of the same binary in the same process is its control: if the two do not
/// differ by the transfer, the bytes never left the device.
const ExpertHostCopy = struct {
    gate_up_frag: cuda_context.PinnedHostBuffer,
    gate_up_scale: cuda_context.PinnedHostBuffer,
    down_frag: cuda_context.PinnedHostBuffer,
    down_scale: cuda_context.PinnedHostBuffer,

    fn capture(
        stream: *const cuda_context.Stream,
        weights: *const ExpertWeights,
    ) cuda_driver.DriverError!ExpertHostCopy {
        assert(weights.gate_up_frag.bytes > 0);
        assert(weights.down_scale.bytes > 0);

        const gate_up_frag = try cuda_context.PinnedHostBuffer.allocate(weights.gate_up_frag.bytes);
        errdefer gate_up_frag.free();
        const gate_up_scale = try cuda_context.PinnedHostBuffer.allocate(weights.gate_up_scale.bytes);
        errdefer gate_up_scale.free();
        const down_frag = try cuda_context.PinnedHostBuffer.allocate(weights.down_frag.bytes);
        errdefer down_frag.free();
        const down_scale = try cuda_context.PinnedHostBuffer.allocate(weights.down_scale.bytes);
        errdefer down_scale.free();

        try stream.copy_d_to_h(&gate_up_frag, &weights.gate_up_frag, weights.gate_up_frag.bytes);
        try stream.copy_d_to_h(&gate_up_scale, &weights.gate_up_scale, weights.gate_up_scale.bytes);
        try stream.copy_d_to_h(&down_frag, &weights.down_frag, weights.down_frag.bytes);
        try stream.copy_d_to_h(&down_scale, &weights.down_scale, weights.down_scale.bytes);
        try stream.synchronize();
        return .{
            .gate_up_frag = gate_up_frag,
            .gate_up_scale = gate_up_scale,
            .down_frag = down_frag,
            .down_scale = down_scale,
        };
    }

    fn release(copy: *ExpertHostCopy) void {
        assert(copy.gate_up_frag.bytes > 0);
        assert(copy.down_scale.bytes > 0);

        copy.down_scale.free();
        copy.down_frag.free();
        copy.gate_up_scale.free();
        copy.gate_up_frag.free();
    }

    fn bytes(copy: *const ExpertHostCopy) u64 {
        assert(copy.gate_up_frag.bytes > 0);
        assert(copy.down_scale.bytes > 0);

        return copy.gate_up_frag.bytes + copy.gate_up_scale.bytes +
            copy.down_frag.bytes + copy.down_scale.bytes;
    }

    /// Enqueues the tier's H2D fetch on the block's stream.
    fn fetch(
        copy: *const ExpertHostCopy,
        stream: *const cuda_context.Stream,
        weights: *const ExpertWeights,
    ) cuda_driver.DriverError!void {
        assert(copy.bytes() > 0);
        assert(weights.gate_up_frag.bytes == copy.gate_up_frag.bytes);

        try stream.copy_h_to_d(&weights.gate_up_frag, &copy.gate_up_frag, copy.gate_up_frag.bytes);
        try stream.copy_h_to_d(&weights.gate_up_scale, &copy.gate_up_scale, copy.gate_up_scale.bytes);
        try stream.copy_h_to_d(&weights.down_frag, &copy.down_frag, copy.down_frag.bytes);
        try stream.copy_h_to_d(&weights.down_scale, &copy.down_scale, copy.down_scale.bytes);
    }
};

/// Runs what a phase reads but does not time. Only the routed phase needs it:
/// dispatch is a measured term of its own, so it is prepared outside the region.
fn preparePhase(
    phase: Phase,
    harness: *Harness,
    stage: *Stage,
    tokens: u32,
) KernelError!void {
    assert(tokens > 0);
    assert(tokens <= stage.tokens_max);

    switch (phase) {
        .routed => try stage.runDispatch(&harness.kernels, &harness.stream, tokens),
        else => {},
    }
}

/// Runs one timed phase.
fn runPhase(
    phase: Phase,
    harness: *Harness,
    stage: *Stage,
    weights: *const ExpertWeights,
    tokens: u32,
) KernelError!void {
    assert(tokens > 0);
    assert(tokens <= stage.tokens_max);

    switch (phase) {
        .block => try stage.run(&harness.kernels, &harness.stream, weights, tokens),
        .routed => try stage.runRouted(&harness.kernels, &harness.stream, weights, tokens),
        .shared => try stage.runShared(&harness.kernels, &harness.stream, tokens, .tensor_core),
        .dispatch => try stage.runDispatch(&harness.kernels, &harness.stream, tokens),
        .combine => try stage.runCombine(&harness.kernels, &harness.stream, tokens),
    }
}

/// Timed launches per measurement.
const samples_per_measurement: u32 = 7;

/// Runs one phase several times and returns the median and the worst sample.
///
/// A cold phase enqueues the tier fetch inside the timed region, after the
/// untimed prepare, so the sample is what production pays for a miss: the
/// transfer plus the kernels.
fn timePhase(
    harness: *Harness,
    stage: *Stage,
    weights: *const ExpertWeights,
    tokens: u32,
    phase: Phase,
    cache: Cache,
    host_copy: ?*const ExpertHostCopy,
) (KernelError || error{ImpossibleTiming})!Timing {
    assert(tokens > 0);
    assert(tokens <= stage.tokens_max);
    assert(samples_per_measurement >= 3);
    assert(cache == .warm or host_copy != null);

    try preparePhase(phase, harness, stage, tokens);
    if (cache == .cold) try host_copy.?.fetch(&harness.stream, weights);
    try runPhase(phase, harness, stage, weights, tokens);
    try harness.stream.synchronize();

    const start = try cuda_context.Event.create();
    defer start.destroy();
    const end = try cuda_context.Event.create();
    defer end.destroy();

    var measured: [samples_per_measurement]u64 = undefined;
    for (&measured) |*sample| {
        try preparePhase(phase, harness, stage, tokens);
        try start.record(&harness.stream);
        if (cache == .cold) try host_copy.?.fetch(&harness.stream, weights);
        try runPhase(phase, harness, stage, weights, tokens);
        try end.record(&harness.stream);
        try end.synchronize();
        sample.* = try cuda_context.Event.elapsed_nanoseconds(&start, &end);
        if (sample.* == 0) {
            return error.ImpossibleTiming;
        }
    }
    std.mem.sort(u64, measured[0..], {}, std.sort.asc(u64));
    return .{
        .median_ns = measured[samples_per_measurement / 2],
        .max_ns = measured[samples_per_measurement - 1],
    };
}

/// Times the cold fetch on its own: the tier's PCIe transfer with no kernel
/// behind it, which is the number the cold phases are checked against.
fn timeFetch(
    harness: *Harness,
    host_copy: *const ExpertHostCopy,
    weights: *const ExpertWeights,
) (KernelError || error{ImpossibleTiming})!Timing {
    assert(host_copy.bytes() > 0);
    assert(samples_per_measurement >= 3);

    try host_copy.fetch(&harness.stream, weights);
    try harness.stream.synchronize();

    const start = try cuda_context.Event.create();
    defer start.destroy();
    const end = try cuda_context.Event.create();
    defer end.destroy();

    var measured: [samples_per_measurement]u64 = undefined;
    for (&measured) |*sample| {
        try start.record(&harness.stream);
        try host_copy.fetch(&harness.stream, weights);
        try end.record(&harness.stream);
        try end.synchronize();
        sample.* = try cuda_context.Event.elapsed_nanoseconds(&start, &end);
        if (sample.* == 0) {
            return error.ImpossibleTiming;
        }
    }
    std.mem.sort(u64, measured[0..], {}, std.sort.asc(u64));
    return .{
        .median_ns = measured[samples_per_measurement / 2],
        .max_ns = measured[samples_per_measurement - 1],
    };
}

/// One size's warm terms, all medians in nanoseconds.
const WarmTerms = struct {
    block: Timing,
    dispatch: Timing,
    routed: Timing,
    shared: Timing,
    combine: Timing,
};

/// One size's cold terms and the fetch that stands behind them.
const ColdTerms = struct {
    fetch: Timing,
    routed: Timing,
    block: Timing,
};

/// Times the warm block and each term of it. The block runs first so the
/// buffers its epilogue reads are valid for the term measurements.
fn measureWarm(
    harness: *Harness,
    stage: *Stage,
    weights: *const ExpertWeights,
    tokens: u32,
) (KernelError || error{ImpossibleTiming})!WarmTerms {
    assert(tokens > 0);
    assert(tokens <= stage.tokens_max);

    var terms: WarmTerms = undefined;
    terms.block = try timePhase(harness, stage, weights, tokens, .block, .warm, null);
    terms.dispatch = try timePhase(harness, stage, weights, tokens, .dispatch, .warm, null);
    terms.routed = try timePhase(harness, stage, weights, tokens, .routed, .warm, null);
    terms.shared = try timePhase(harness, stage, weights, tokens, .shared, .warm, null);
    terms.combine = try timePhase(harness, stage, weights, tokens, .combine, .warm, null);
    return terms;
}

/// Times the cold tier: the fetch alone, then routed and the whole block with
/// that fetch inside the region.
fn measureCold(
    harness: *Harness,
    stage: *Stage,
    weights: *const ExpertWeights,
    host_copy: *const ExpertHostCopy,
    tokens: u32,
) (KernelError || error{ImpossibleTiming})!ColdTerms {
    assert(tokens > 0);
    assert(host_copy.bytes() > 0);

    var terms: ColdTerms = undefined;
    terms.fetch = try timeFetch(harness, host_copy, weights);
    terms.routed = try timePhase(harness, stage, weights, tokens, .routed, .cold, host_copy);
    terms.block = try timePhase(harness, stage, weights, tokens, .block, .cold, host_copy);
    return terms;
}

/// Routed-expert FLOPs of one block: gate_up plus down for each assignment.
fn routedFlops(tokens: u32) f64 {
    assert(tokens > 0);

    const width: f64 = @floatFromInt(2 * expert_intermediate);
    const height: f64 = @floatFromInt(hidden_size);
    const down_k: f64 = @floatFromInt(expert_intermediate);
    const per_row = 2.0 * (width * height + height * down_k);
    return @as(f64, @floatFromInt(tokens)) *
        @as(f64, @floatFromInt(top_k_total)) * per_row;
}

/// Bytes `Stage.init` allocates for `tokens_max`, page-rounded per buffer: the
/// working set a sweep size needs, reported when it does not fit. The MoE block
/// is KV-free, so this is activations and gathered rows only. Mirrors the
/// terms in `Stage.init`.
fn stageBytes(tokens_max: u32, n_experts: u32, top_k: u32) u64 {
    assert(tokens_max > 0);
    assert(n_experts > 0 and n_experts <= experts_total);

    const n_padded = paddedExperts(n_experts);
    const tiles = tilesUpper(tokens_max, top_k, n_experts);
    const rows = tiles * mma_rows;
    const gate_up_frag_words = pack_nvfp4.activationFragmentWords(rows, hidden_size);
    const gate_up_scale_words = pack_nvfp4.activationScaleWords(rows, hidden_size);
    const down_frag_words = pack_nvfp4.activationFragmentWords(rows, expert_intermediate);
    const down_scale_words = pack_nvfp4.activationScaleWords(rows, expert_intermediate);

    var total: u64 = 0;
    total += pageRounded(@as(u64, n_padded) * hidden_size * 2);
    total += pageRounded(@as(u64, tokens_max) * n_padded * 4);
    total += pageRounded(@as(u64, tokens_max) * top_k * 4);
    total += pageRounded(@as(u64, tokens_max) * top_k * 4);
    total += pageRounded(@as(u64, rows) * 4);
    total += pageRounded(@as(u64, tokens_max) * top_k * 4);
    total += pageRounded(@as(u64, n_experts + 1) * 4);
    total += pageRounded(@as(u64, n_experts) * 4);
    total += pageRounded(@as(u64, tiles) * 4);
    total += pageRounded(@as(u64, tiles) * 4);
    total += pageRounded(@as(u64, tiles) * 4);
    total += pageRounded(gate_up_frag_words * 4);
    total += pageRounded(gate_up_scale_words * 4);
    total += pageRounded(@as(u64, rows) * 2 * expert_intermediate * 4);
    total += pageRounded(down_frag_words * 4);
    total += pageRounded(down_scale_words * 4);
    total += pageRounded(@as(u64, rows) * hidden_size * 4);
    total += pageRounded(@as(u64, tokens_max) * hidden_size * 2);
    total += pageRounded(@as(u64, tokens_max) * hidden_size * 4);
    total += pageRounded(@as(u64, tokens_max) * hidden_size * 4);
    total += pageRounded(@as(u64, 2 * shared_intermediate) * hidden_size * 2);
    total += pageRounded(@as(u64, hidden_size) * shared_intermediate * 2);
    total += pageRounded(@as(u64, hidden_size) * 4);
    total += pageRounded(@as(u64, tokens_max) * 2 * shared_intermediate * 4);
    total += pageRounded(@as(u64, tokens_max) * shared_intermediate * 4);
    total += pageRounded(@as(u64, tokens_max) * shared_intermediate * 2);
    total += pageRounded(@as(u64, tokens_max) * shared_intermediate * 2);
    total += pageRounded(@as(u64, tokens_max) * hidden_size * 4);
    assert(total > 0);
    assert(total >= @as(u64, rows) * hidden_size * 4);
    return total;
}

/// Bytes the resident expert tier occupies: the four per-expert buffers.
fn expertBytes(weights: *const ExpertWeights) u64 {
    assert(weights.gate_up_frag.bytes > 0);
    assert(weights.down_scale.bytes > 0);

    return weights.gate_up_frag.bytes + weights.gate_up_scale.bytes +
        weights.down_frag.bytes + weights.down_scale.bytes;
}

/// Prints one phase row: p50, worst sample, both rates and the per-layer
/// per-token cost. Every row names its cache state and its parallelism.
fn reportPhase(tokens: u32, phase: Phase, cache: Cache, timing: Timing) void {
    assert(tokens > 0);
    assert(timing.median_ns > 0);
    assert(timing.max_ns >= timing.median_ns);

    const median_us = @as(f64, @floatFromInt(timing.median_ns)) / 1e3;
    const max_us = @as(f64, @floatFromInt(timing.max_ns)) / 1e3;
    const seconds = @as(f64, @floatFromInt(timing.median_ns)) / 1e9;
    const rows_per_second = @as(f64, @floatFromInt(tokens)) / seconds;
    const micros_per_token = median_us / @as(f64, @floatFromInt(tokens));
    std.debug.print(
        "MoE M={d:<5} 1gpu {s:<4} {s:<8} p50 {d:>9.1} us max {d:>9.1} us = {d:>7.0} tok/s = {d:>6.3} us/token/layer\n",
        .{ tokens, @tagName(cache), @tagName(phase), median_us, max_us, rows_per_second, micros_per_token },
    );
}

/// Routed-only efficiency against the card's block-scaled FP4 peak. Cold rows
/// are not printed through here: they include a PCIe fetch, not kernel time.
fn reportRoutedEfficiency(tokens: u32, cache: Cache, timing: Timing) void {
    assert(tokens > 0);
    assert(timing.median_ns > 0);
    assert(fp4_peak_tflops > 0.0);

    const seconds = @as(f64, @floatFromInt(timing.median_ns)) / 1e9;
    const tflops = routedFlops(tokens) / seconds / 1e12;
    const percent = tflops / fp4_peak_tflops * 100.0;
    std.debug.print(
        "MoE M={d:<5} 1gpu {s:<4} routed efficiency {d:>6.2} TFLOPS = {d:>5.1}% of the {d:.1} TFLOPS OMMA.SF peak\n",
        .{ tokens, @tagName(cache), tflops, percent, fp4_peak_tflops },
    );
}

/// Prints the cold fetch: every expert byte of one layer, host to device.
fn reportFetch(tokens: u32, timing: Timing, bytes: u64) void {
    assert(tokens > 0);
    assert(bytes > 0);
    assert(timing.median_ns > 0);

    const median_us = @as(f64, @floatFromInt(timing.median_ns)) / 1e3;
    const max_us = @as(f64, @floatFromInt(timing.max_ns)) / 1e3;
    const seconds = @as(f64, @floatFromInt(timing.median_ns)) / 1e9;
    const gigabytes = @as(f64, @floatFromInt(bytes)) / 1e9;
    const rate = gigabytes / seconds;
    const micros_per_token = median_us / @as(f64, @floatFromInt(tokens));
    std.debug.print(
        "MoE M={d:<5} 1gpu cold fetch p50 {d:>9.1} us max {d:>9.1} us for {d:>6.3} GB = {d:>6.1} GB/s from pinned host DRAM = {d:>6.3} us/token/layer\n",
        .{ tokens, median_us, max_us, gigabytes, rate, micros_per_token },
    );
}

/// The one derived row: the measured block times the model's 48 MoE layers.
fn reportDerived(tokens: u32, block: Timing) void {
    assert(tokens > 0);
    assert(block.median_ns > 0);
    assert(model_moe_layers > 0);

    const seconds = @as(f64, @floatFromInt(block.median_ns)) / 1e9;
    const model_seconds = seconds * @as(f64, @floatFromInt(model_moe_layers));
    const model_rate = @as(f64, @floatFromInt(tokens)) / model_seconds;
    const micros_per_token = model_seconds * 1e6 / @as(f64, @floatFromInt(tokens));
    std.debug.print(
        "MoE M={d:<5} 1gpu warm derived {d}-layer MoE only: {d:>7.1} us/token = {d:>7.0} tok/s " ++
            "(measured one-layer block x {d}; excludes attention, PLE, lm_head)\n",
        .{ tokens, model_moe_layers, micros_per_token, model_rate, model_moe_layers },
    );
}

/// Prints every warm row for one size and checks that the term sum closes on
/// the block, so a term measured in the wrong state cannot pass unnoticed.
fn reportWarm(tokens: u32, terms: WarmTerms) !void {
    assert(tokens > 0);
    assert(terms.block.median_ns > 0);
    assert(terms.combine.median_ns > 0);

    reportPhase(tokens, .block, .warm, terms.block);
    reportPhase(tokens, .dispatch, .warm, terms.dispatch);
    reportPhase(tokens, .routed, .warm, terms.routed);
    reportRoutedEfficiency(tokens, .warm, terms.routed);
    reportPhase(tokens, .shared, .warm, terms.shared);
    try checkSharedBound(tokens, terms.shared);
    reportPhase(tokens, .combine, .warm, terms.combine);

    const sum_ns = terms.dispatch.median_ns + terms.routed.median_ns +
        terms.shared.median_ns + terms.combine.median_ns;
    const sum_us = @as(f64, @floatFromInt(sum_ns)) / 1e3;
    const block_us = @as(f64, @floatFromInt(terms.block.median_ns)) / 1e3;
    std.debug.print(
        "MoE M={d:<5} 1gpu warm terms sum {d:>9.1} us vs block {d:>9.1} us ({d:>5.1}%)\n",
        .{ tokens, sum_us, block_us, sum_us / block_us * 100.0 },
    );
    reportDerived(tokens, terms.block);
}

/// Asserts the shared expert's per-token per-layer cost against the measurement
/// taken before it left the scalar FFMA path. This bound is the reason the
/// tensor-core path exists, so it has to be able to fail: a shared expert that
/// fell back, lost its 64-column tile or picked up a per-token launch overhead
/// lands back above it.
fn checkSharedBound(tokens: u32, shared: Timing) !void {
    assert(tokens > 0);
    assert(shared.median_ns > 0);
    assert(shared_micros_per_token_before > 0.0);

    const micros_per_token =
        @as(f64, @floatFromInt(shared.median_ns)) / 1e3 / @as(f64, @floatFromInt(tokens));
    std.debug.print(
        "MoE M={d:<5} 1gpu warm shared bound: {d:>6.3} us/token/layer vs {d:.3} measured before the " ++
            "tensor-core path = {d:>5.2}x better (bound fails above {d:.3})\n",
        .{
            tokens,
            micros_per_token,
            shared_micros_per_token_before,
            shared_micros_per_token_before / micros_per_token,
            shared_micros_per_token_before,
        },
    );
    if (micros_per_token >= shared_micros_per_token_before) {
        return error.SharedExpertRegression;
    }
}

/// Prints the cold rows for one size: the fetch, then routed and block with
/// that fetch inside the measured region.
fn reportCold(tokens: u32, cold: ColdTerms, host_copy: *const ExpertHostCopy) void {
    assert(tokens > 0);
    assert(cold.fetch.median_ns > 0);
    assert(host_copy.bytes() > 0);

    reportFetch(tokens, cold.fetch, host_copy.bytes());
    reportPhase(tokens, .routed, .cold, cold.routed);
    reportPhase(tokens, .block, .cold, cold.block);
}

/// The warm run is the cold run's control: a cold phase has to be slower than
/// the warm one by roughly the transfer, or the "fetch" never reached the bus.
fn checkColdControl(tokens: u32, warm: WarmTerms, cold: ColdTerms) !void {
    assert(tokens > 0);
    assert(warm.block.median_ns > 0);
    assert(cold.fetch.median_ns > 0);

    const block_extra_ns: i128 = @as(i128, cold.block.median_ns) - @as(i128, warm.block.median_ns);
    const routed_extra_ns: i128 = @as(i128, cold.routed.median_ns) - @as(i128, warm.routed.median_ns);
    const fetch_us = @as(f64, @floatFromInt(cold.fetch.median_ns)) / 1e3;
    const block_us = @as(f64, @floatFromInt(block_extra_ns)) / 1e3;
    const routed_us = @as(f64, @floatFromInt(routed_extra_ns)) / 1e3;
    std.debug.print(
        "MoE M={d:<5} 1gpu cold control: block +{d:>8.1} us ({d:>5.0}% of fetch), " ++
            "routed +{d:>8.1} us ({d:>5.0}% of fetch), fetch {d:>8.1} us\n",
        .{
            tokens,
            block_us,
            block_us / fetch_us * 100.0,
            routed_us,
            routed_us / fetch_us * 100.0,
            fetch_us,
        },
    );
    try std.testing.expect(block_extra_ns > 0);
    try std.testing.expect(routed_extra_ns > 0);
    // Paying under half the measured transfer would mean the cold row is
    // really warm, which is the failure this whole pairing exists to catch.
    try std.testing.expect(block_extra_ns * 2 >= @as(i128, cold.fetch.median_ns));
}

/// Proves a size really routes across the full expert count and prints the
/// gathered-row working set that implies.
fn reportRouting(
    allocator: std.mem.Allocator,
    harness: *Harness,
    stage: *Stage,
    tokens: u32,
) !void {
    assert(tokens > 0);
    assert(stage.tokens_max >= tokens);

    try stage.runDispatch(&harness.kernels, &harness.stream, tokens);
    const counts = try allocator.alloc(u32, experts_total);
    defer allocator.free(counts);
    try downloadSlice(&harness.stream, counts, &stage.expert_counts);
    var hit: u32 = 0;
    for (counts) |count| {
        if (count > 0) hit += 1;
    }
    std.debug.print(
        "MoE M={d:<5} 1gpu routing {d} of {d} experts hit, {d} assignments, {d} gathered rows\n",
        .{ tokens, hit, experts_total, tokens * top_k_total, rowsUpper(tokens, top_k_total, experts_total) },
    );
    try std.testing.expect(hit >= experts_total * 3 / 4);
}

/// One chunk size: allocate its stage, prove routing, time the warm terms and
/// then the cold tier. A size that does not fit is reported with its byte
/// count and skipped, never silently dropped.
fn sweepSize(
    allocator: std.mem.Allocator,
    harness: *Harness,
    weights: *const ExpertWeights,
    fixture: *const Fixture,
    host_copy: ?*const ExpertHostCopy,
    x_bf16: []const u16,
    tokens: u32,
) !void {
    assert(tokens > 0);
    assert(x_bf16.len >= @as(usize, tokens) * hidden_size);

    const required = stageBytes(tokens, experts_total, top_k_total);
    var stage = Stage.init(tokens, experts_total, top_k_total) catch |err| {
        std.debug.print(
            "MoE M={d:<5} 1gpu SKIP: stage allocation failed ({s}); {d} B = {d:.2} GB " ++
                "of KV-free activations plus {d:.2} GB of resident experts would be needed\n",
            .{
                tokens,
                @errorName(err),
                required,
                @as(f64, @floatFromInt(required)) / 1e9,
                @as(f64, @floatFromInt(expertBytes(weights))) / 1e9,
            },
        );
        return;
    };
    defer stage.deinit();

    try fixture.uploadWeights(allocator, &harness.stream, &stage);
    try uploadAt(
        &harness.stream,
        &stage.x.raw,
        0,
        std.mem.sliceAsBytes(x_bf16[0 .. @as(usize, tokens) * hidden_size]),
    );

    try reportRouting(allocator, harness, &stage, tokens);
    const warm = try measureWarm(harness, &stage, weights, tokens);
    try reportWarm(tokens, warm);

    const copy = host_copy orelse {
        std.debug.print(
            "MoE M={d:<5} 1gpu cold SKIP: no pinned host capture of the expert tier\n",
            .{tokens},
        );
        return;
    };
    const cold = try measureCold(harness, &stage, weights, copy, tokens);
    reportCold(tokens, cold, copy);
    try checkColdControl(tokens, warm, cold);
}

/// Reports the block at the chunk sizes prefill actually runs, warm and cold.
fn checkThroughput(
    allocator: std.mem.Allocator,
    harness: *Harness,
    weights: *const ExpertWeights,
    fixture: *const Fixture,
    source_expert: u32,
) !void {
    assert(experts_total > 0);
    assert(source_expert < experts_total);

    const max_tokens: u32 = 32768;
    const x_bf16 = try allocator.alloc(u16, @as(usize, max_tokens) * hidden_size);
    defer allocator.free(x_bf16);
    const x_f32 = try allocator.alloc(f32, @as(usize, max_tokens) * hidden_size);
    defer allocator.free(x_f32);
    fillInput(x_bf16, x_f32, input_seed ^ 0x9e37_79b9);
    try broadcastExperts(&harness.stream, weights, experts_total, source_expert);

    var host_copy: ?ExpertHostCopy = ExpertHostCopy.capture(&harness.stream, weights) catch |err| blk: {
        std.debug.print(
            "MoE cold tier unavailable: pinned host capture failed ({s}); warm rows only\n",
            .{@errorName(err)},
        );
        break :blk null;
    };
    defer {
        if (host_copy) |*copy| copy.release();
    }

    std.debug.print(
        "MoE prefill chunk sweep on one GPU: {s} (PCI {s}, {d:.1} GB VRAM). " ++
            "1gpu = single GPU, 1 rank, EP=1 (all {d} experts resident), no TP, no replication.\n",
        .{
            harness.device.name_slice(),
            harness.device.pci_bus_id_slice(),
            @as(f64, @floatFromInt(harness.device.vram_bytes)) / 1e9,
            experts_total,
        },
    );
    std.debug.print(
        "One block = one MoE layer. `cold` fetches the layer's {d:.4} GB expert tier from pinned host DRAM " ++
            "over PCIe inside the timed region, then runs the same kernels; `warm` reads the resident device copy.\n",
        .{@as(f64, @floatFromInt(expertBytes(weights))) / 1e9},
    );

    // One size by default: the sweep is a measurement, not an assertion. 2048 keeps the
    // chunk-size lever visible in the log; INFERNO_BENCH=1 runs the full range.
    const all_shapes = [_]u32{ 2048, 4096, 8192, 16384, 32768 };
    const default_shapes = [_]u32{2048};
    const shapes: []const u32 = if (benchMode()) &all_shapes else &default_shapes;
    for (shapes) |tokens| {
        const copy = if (host_copy) |*copy| copy else null;
        try sweepSize(allocator, harness, weights, fixture, copy, x_bf16, tokens);
    }
}

test "the MoE block matches the fp32 oracle at the real shape" {
    const allocator = std.testing.allocator;
    var harness = try Harness.open();
    defer harness.close();

    const tokens: u32 = 4;
    var session = try Session.open(allocator, &harness, tokens);
    defer session.close();
    try session.route();
    try session.checkFp4();
    try session.checkNonVacuity();
    try session.checkExact();

    const hosts = session.hosts orelse return error.ExpertsNotPrepared;
    try checkThroughput(
        allocator,
        &harness,
        &session.weights,
        &session.fixture,
        hosts[0].expert,
    );
}

// ---------------------------------------------------------------------------
// I-076: the grouped MMA reading the packed slab in place.
//
// The I-075 verdict's decisive measurement. One expert's projection at the real
// grouped tile - 16 rows, 640 columns, 2560 contraction, and its transpose -
// launched twice: once over the fragment image `packWeights` builds, once over
// the checkpoint's own packed bytes read where they lie. Both launches run the
// same `OMMA.SF` over the same operand bytes in the same k order, so the bar is
// **bit-identity**, and the only open question is whether the in-place read's
// 32-byte strided column fetches cost throughput.
// ---------------------------------------------------------------------------

/// Rows one grouped tile covers: the production per-expert M of a prefill
/// chunk rounded to the MMA's row granularity - two MMA row tiles, because one
/// weight stage serves both and the A/B has to cover the shared stage.
const ab_tiles: u32 = tiles_per_block;
const ab_rows: u32 = ab_tiles * mma_rows;

/// Timing samples per path, median reported.
const ab_samples: u32 = 9;

/// Floor under the in-place/fragment throughput ratio: a fallback detector, not
/// a perf gate. The measured values are 1.005 (gate) and 0.912 (down); a future
/// drop below this is a change, not noise.
const minimum_ratio: f64 = 0.85;

/// Launches per sample. One launch is ~10 us at this tile, so a single-launch
/// sample would be quantised by the event timer to ~10%; the repeats make a
/// sample ~1 ms and the comparison worth its 3% band. Re-launching the same
/// shape over the same buffers is the kernel's own steady state: the second
/// launch onwards finds the weights in L2, exactly as a layer's remaining
/// experts do.
const ab_repeats: u32 = 200;

/// Which B layout a launch reads.
const OperandPath = enum { fragment, in_place };

/// One `[n, k]` projection wired for the A/B: the same quantised activations,
/// the same weight bytes in both layouts, one output buffer per path.
const InPlaceAb = struct {
    n: u32,
    k: u32,
    x: Buffer(typed.Bf16),
    row_index: cuda_context.DeviceBuffer,
    tile_expert: cuda_context.DeviceBuffer,
    tile_row_base: cuda_context.DeviceBuffer,
    tile_rows_live: cuda_context.DeviceBuffer,
    a_frag: Buffer(typed.Fp4Pair),
    a_scale: Buffer(typed.Ue4m3),
    fragment_weights: cuda_context.DeviceBuffer,
    fragment_scales: cuda_context.DeviceBuffer,
    packed_weights: cuda_context.DeviceBuffer,
    packed_scales: cuda_context.DeviceBuffer,
    weight_table: cuda_context.DeviceBuffer,
    scale_table: cuda_context.DeviceBuffer,
    scale2_table: cuda_context.DeviceBuffer,
    out_fragment: Buffer(f32),
    out_in_place: Buffer(f32),

    fn init(
        allocator: std.mem.Allocator,
        harness: *Harness,
        n: u32,
        k: u32,
        packed_bytes: []const u8,
        scale_bytes: []const u8,
    ) !InPlaceAb {
        assert(packed_bytes.len == @as(usize, n) * k / 2);
        assert(scale_bytes.len == @as(usize, n) * k / nvfp4_block);
        assert(n % dense_columns == 0 and k % nvfp4_k == 0);

        const stream = &harness.stream;
        const k_tiles = k / nvfp4_k;
        var rig = InPlaceAb{
            .n = n,
            .k = k,
            .x = try allocateElements(typed.Bf16, @as(u64, ab_rows) * k),
            .row_index = try allocate(@as(u64, ab_rows) * 4),
            .tile_expert = try allocate(@as(u64, ab_tiles) * 4),
            .tile_row_base = try allocate(@as(u64, ab_tiles) * 4),
            .tile_rows_live = try allocate(@as(u64, ab_tiles) * 4),
            .a_frag = try allocateTypedBytes(
                typed.Fp4Pair,
                pack_nvfp4.activationFragmentWords(ab_rows, k) * 4,
            ),
            .a_scale = try allocateTypedBytes(
                typed.Ue4m3,
                pack_nvfp4.activationScaleWords(ab_rows, k) * 4,
            ),
            .fragment_weights = try allocate(pack_nvfp4.weightFragmentWords(n, k) * 4),
            .fragment_scales = try allocate(pack_nvfp4.weightScaleWords(n, k) * 4),
            .packed_weights = try allocate(@as(u64, n) * k / 2),
            .packed_scales = try allocate(@as(u64, n) * k / nvfp4_block),
            .weight_table = try allocate(8),
            .scale_table = try allocate(8),
            .scale2_table = try allocate(4),
            .out_fragment = try allocateElements(f32, @as(u64, ab_rows) * n),
            .out_in_place = try allocateElements(f32, @as(u64, ab_rows) * n),
        };
        assert(k_tiles > 0);

        // Activations: 16 rows, quantised by the same kernel the engine's
        // prefill path uses, gathered by an identity row index.
        const values = try allocator.alloc(f32, @as(usize, ab_rows) * k);
        defer allocator.free(values);
        var gen = Generator.init(input_seed ^ 0x5b5b_5b5b);
        fillMatrix(&gen, values, k, 0.02);
        roundToBf16(values);
        try uploadBf16(allocator, stream, &rig.x.raw, values);
        var rows: [ab_rows]u32 = undefined;
        for (&rows, 0..) |*row, index| {
            row.* = @intCast(index);
        }
        try uploadAt(stream, &rig.row_index, 0, std.mem.sliceAsBytes(rows[0..]));
        try rig.uploadMap(stream, .in_place);
        try launchQuantizeGathered(
            &harness.kernels,
            stream,
            &rig.x,
            &rig.row_index,
            ab_rows / mma_rows,
            k,
            &rig.a_frag,
            &rig.a_scale,
            1,
        );

        // The same weight bytes, both ways round.
        try uploadAt(stream, &rig.packed_weights, 0, packed_bytes);
        try uploadAt(stream, &rig.packed_scales, 0, scale_bytes);
        const fragment = try allocator.alloc(u32, @intCast(pack_nvfp4.weightFragmentWords(n, k)));
        defer allocator.free(fragment);
        const fragment_scales = try allocator.alloc(u32, @intCast(pack_nvfp4.weightScaleWords(n, k)));
        defer allocator.free(fragment_scales);
        pack_nvfp4.packWeights(packed_bytes, scale_bytes, n, k, fragment, fragment_scales);
        try uploadAt(stream, &rig.fragment_weights, 0, std.mem.sliceAsBytes(fragment));
        try uploadAt(stream, &rig.fragment_scales, 0, std.mem.sliceAsBytes(fragment_scales));

        // The one indirection in-place reads need: this expert's two bases.
        var weight_base: [1]u64 = .{rig.packed_weights.pointer};
        var scale_base: [1]u64 = .{rig.packed_scales.pointer};
        try uploadAt(stream, &rig.weight_table, 0, std.mem.sliceAsBytes(weight_base[0..]));
        try uploadAt(stream, &rig.scale_table, 0, std.mem.sliceAsBytes(scale_base[0..]));
        var scale2: [1]f32 = .{weight_scale2};
        try uploadAt(stream, &rig.scale2_table, 0, std.mem.sliceAsBytes(scale2[0..]));
        try stream.synchronize();
        return rig;
    }

    fn deinit(rig: *InPlaceAb) void {
        assert(rig.n > 0);
        assert(rig.k > 0);

        rig.out_in_place.raw.free();
        rig.out_fragment.raw.free();
        rig.scale2_table.free();
        rig.scale_table.free();
        rig.weight_table.free();
        rig.packed_scales.free();
        rig.packed_weights.free();
        rig.fragment_scales.free();
        rig.fragment_weights.free();
        rig.a_scale.raw.free();
        rig.a_frag.raw.free();
        rig.tile_rows_live.free();
        rig.tile_row_base.free();
        rig.tile_expert.free();
        rig.row_index.free();
        rig.x.raw.free();
    }

    /// The tile map each path reads.
    ///
    /// The in-place block takes **one entry per block** - 32 rows, the shared
    /// weight stage - while the fragment kernel takes one per 16-row tile, so the
    /// two paths need different maps over the same rows and the same expert.
    fn uploadMap(rig: *InPlaceAb, stream: *const cuda_context.Stream, path: OperandPath) !void {
        assert(rig.n % dense_columns == 0);
        switch (path) {
            .in_place => {
                const expert = [_]u32{0};
                const row_base = [_]u32{0};
                const rows_live = [_]u32{ab_rows};
                try uploadAt(stream, &rig.tile_expert, 0, std.mem.sliceAsBytes(expert[0..]));
                try uploadAt(stream, &rig.tile_row_base, 0, std.mem.sliceAsBytes(row_base[0..]));
                try uploadAt(stream, &rig.tile_rows_live, 0, std.mem.sliceAsBytes(rows_live[0..]));
            },
            .fragment => {
                const expert = [_]u32{ 0, 0 };
                const row_base = [_]u32{ 0, mma_rows };
                const rows_live = [_]u32{ mma_rows, mma_rows };
                try uploadAt(stream, &rig.tile_expert, 0, std.mem.sliceAsBytes(expert[0..]));
                try uploadAt(stream, &rig.tile_row_base, 0, std.mem.sliceAsBytes(row_base[0..]));
                try uploadAt(stream, &rig.tile_rows_live, 0, std.mem.sliceAsBytes(rows_live[0..]));
            },
        }
    }

    /// `path`'s tile map, then its launch: the pair a correctness comparison
    /// needs, because the two paths read different maps over the same rows.
    fn launch(rig: *InPlaceAb, harness: *Harness, path: OperandPath) !void {
        assert(rig.n % dense_columns == 0);
        assert(rig.k % nvfp4_k == 0);

        try rig.uploadMap(&harness.stream, path);
        try rig.dispatch(harness, path);
    }

    /// One launch of the grouped GEMM, reading `path`'s copy of the weights and
    /// the map already on the device.
    fn dispatch(rig: *InPlaceAb, harness: *Harness, path: OperandPath) !void {
        assert(rig.n % dense_columns == 0);
        assert(rig.k % nvfp4_k == 0);

        const stream = &harness.stream;
        switch (path) {
            .fragment => try launchGroupedGemm(
                &harness.kernels,
                stream,
                &rig.a_frag,
                &rig.a_scale,
                &rig.fragment_weights,
                &rig.fragment_scales,
                &rig.tile_expert,
                &rig.tile_row_base,
                &rig.tile_rows_live,
                weight_scale2,
                &rig.out_fragment,
                ab_rows / mma_rows,
                rig.n,
                rig.k,
            ),
            .in_place => try launchGroupedGemmInPlace(
                &harness.kernels,
                stream,
                &rig.a_frag,
                &rig.a_scale,
                &rig.weight_table,
                &rig.scale_table,
                &rig.scale2_table,
                &rig.tile_expert,
                &rig.tile_row_base,
                &rig.tile_rows_live,
                null,
                &rig.out_in_place,
                1,
                rig.n,
                rig.k,
                rig.n,
                0,
                1,
            ),
        }
    }

    /// Median nanoseconds of one `path` launch, over `ab_repeats` launches per
    /// sample.
    fn time(rig: *InPlaceAb, harness: *Harness, path: OperandPath) !u64 {
        assert(ab_samples >= 3);
        assert(ab_repeats >= 2);
        assert(rig.k % nvfp4_k == 0);

        // The map is per path, and it is *not* part of the timed work: a
        // launch must be the kernel and nothing else, or the A/B times a host
        // upload.
        try rig.uploadMap(&harness.stream, path);
        try rig.dispatch(harness, path);
        try harness.stream.synchronize();
        const start = try cuda_context.Event.create();
        defer start.destroy();
        const end = try cuda_context.Event.create();
        defer end.destroy();

        var samples: [ab_samples]u64 = undefined;
        for (&samples) |*sample| {
            try start.record(&harness.stream);
            for (0..ab_repeats) |_| {
                try rig.dispatch(harness, path);
            }
            try end.record(&harness.stream);
            try end.synchronize();
            const elapsed = try cuda_context.Event.elapsed_nanoseconds(&start, &end);
            if (elapsed == 0) {
                return error.ImpossibleTiming;
            }
            sample.* = elapsed / ab_repeats;
            assert(sample.* > 0);
        }
        std.mem.sort(u64, samples[0..], {}, std.sort.asc(u64));
        return samples[ab_samples / 2];
    }
};

test "the grouped MMA reads the packed slab in place, bit-identically" {
    const allocator = std.testing.allocator;
    var harness = try Harness.open();
    defer harness.close();

    // One expert's two projections, at the real shapes, generated and
    // quantised by the same recipes the block's oracle uses.
    const source_expert: u32 = 3;
    const gate_up = try allocator.alloc(
        f32,
        @as(usize, 2 * expert_intermediate) * hidden_size,
    );
    defer allocator.free(gate_up);
    const down = try allocator.alloc(
        f32,
        @as(usize, hidden_size) * expert_intermediate,
    );
    defer allocator.free(down);
    generateExpert(source_expert, gate_up, down);

    const gate_packed = try allocator.alloc(u8, @as(usize, expert_intermediate) * hidden_size / 2);
    defer allocator.free(gate_packed);
    const gate_scales = try allocator.alloc(u8, @as(usize, expert_intermediate) * hidden_size / nvfp4_block);
    defer allocator.free(gate_scales);
    quantizeMatrix(
        gate_up[0 .. @as(usize, expert_intermediate) * hidden_size],
        expert_intermediate,
        hidden_size,
        gate_packed,
        gate_scales,
    );
    const down_packed = try allocator.alloc(u8, @as(usize, hidden_size) * expert_intermediate / 2);
    defer allocator.free(down_packed);
    const down_scales = try allocator.alloc(u8, @as(usize, hidden_size) * expert_intermediate / nvfp4_block);
    defer allocator.free(down_scales);
    quantizeMatrix(down, hidden_size, expert_intermediate, down_packed, down_scales);

    // Scratch bytes for the two diagnostic shapes: random fp4 codes under a
    // unit ue4m3 block scale, no structure required beyond being finite.
    const diag_packed = try allocator.alloc(u8, @as(usize, hidden_size) * hidden_size / 2);
    defer allocator.free(diag_packed);
    const diag_scales = try allocator.alloc(u8, @as(usize, hidden_size) * hidden_size / nvfp4_block);
    defer allocator.free(diag_scales);
    var diag_gen = Generator.init(input_seed ^ 0x1234_5678);
    for (diag_packed) |*byte| byte.* = @truncate(diag_gen.next() >> 24);
    for (diag_scales) |*byte| byte.* = 0x38;

    // The two production projections are gated. The two square shapes are
    // diagnostics and are not gated: with the same 16 rows they separate the
    // contraction depth - 40 k tiles against 10, and the scale row stride that
    // follows it - from the column count. Their bytes are scratch, not an
    // expert's weights: both paths read the same bytes, so bit-identity holds
    // there as well and only the addresses differ.
    const shapes = [_]struct {
        name: []const u8,
        n: u32,
        k: u32,
        packed_bytes: []const u8,
        scale_bytes: []const u8,
        gated: bool,
    }{
        .{
            .name = "gate",
            .n = expert_intermediate,
            .k = hidden_size,
            .packed_bytes = gate_packed,
            .scale_bytes = gate_scales,
            .gated = true,
        },
        .{
            .name = "down",
            .n = hidden_size,
            .k = expert_intermediate,
            .packed_bytes = down_packed,
            .scale_bytes = down_scales,
            .gated = true,
        },
        .{
            .name = "diag-a",
            .n = hidden_size,
            .k = hidden_size,
            .packed_bytes = diag_packed[0 .. @as(usize, hidden_size) * hidden_size / 2],
            .scale_bytes = diag_scales[0 .. @as(usize, hidden_size) * hidden_size / nvfp4_block],
            .gated = false,
        },
        .{
            .name = "diag-b",
            .n = expert_intermediate,
            .k = expert_intermediate,
            .packed_bytes = diag_packed[0 .. @as(usize, expert_intermediate) * expert_intermediate / 2],
            .scale_bytes = diag_scales[0 .. @as(usize, expert_intermediate) * expert_intermediate / nvfp4_block],
            .gated = false,
        },
    };
    var gated_worst: f64 = 1.0;
    var gated_best: f64 = 1.0;
    for (shapes) |shape| {
        var rig = try InPlaceAb.init(
            allocator,
            &harness,
            shape.n,
            shape.k,
            shape.packed_bytes,
            shape.scale_bytes,
        );
        defer rig.deinit();

        try rig.launch(&harness, .fragment);
        try rig.launch(&harness, .in_place);
        try harness.stream.synchronize();
        const words: usize = @as(usize, ab_rows) * shape.n;
        const fragment_out = try allocator.alloc(f32, words);
        defer allocator.free(fragment_out);
        const in_place_out = try allocator.alloc(f32, words);
        defer allocator.free(in_place_out);
        try downloadSlice(&harness.stream, fragment_out, &rig.out_fragment.raw);
        try downloadSlice(&harness.stream, in_place_out, &rig.out_in_place.raw);

        // Bit-identity, not a tolerance: the operands and the summation order
        // are the same, so only the addresses moved.
        try std.testing.expectEqualSlices(
            u8,
            std.mem.sliceAsBytes(fragment_out),
            std.mem.sliceAsBytes(in_place_out),
        );
        // And the comparison is not vacuous.
        var max_abs: f64 = 0;
        var distinct: usize = 0;
        for (fragment_out) |value| {
            max_abs = @max(max_abs, @abs(@as(f64, value)));
            if (value != fragment_out[0]) {
                distinct += 1;
            }
        }
        try std.testing.expect(max_abs > 1e-3);
        try std.testing.expect(distinct > words / 2);

        const fragment_ns = try rig.time(&harness, .fragment);
        const in_place_ns = try rig.time(&harness, .in_place);
        // One MAC per output element per contraction step, on the padded tile.
        const multiplies = 0.5 * 2.0 *
            @as(f64, @floatFromInt(ab_rows)) *
            @as(f64, @floatFromInt(shape.n)) *
            @as(f64, @floatFromInt(shape.k));
        const fragment_tflops = macRate(multiplies, fragment_ns) * 2.0 / 1e3;
        const in_place_tflops = macRate(multiplies, in_place_ns) * 2.0 / 1e3;
        const ratio = in_place_tflops / fragment_tflops;
        std.debug.print(
            "  I-076 {s:<4} M={d} N={d} K={d}: {d} output words bit-identical; " ++
                "fragment {d} us = {d:.1} G MAC/s = {d:.3} TFLOPS, in place {d} us = " ++
                "{d:.1} G MAC/s = {d:.3} TFLOPS, ratio {d:.4}\n",
            .{
                shape.name,
                ab_rows,
                shape.n,
                shape.k,
                words,
                fragment_ns / std.time.ns_per_us,
                macRate(multiplies, fragment_ns),
                fragment_tflops,
                in_place_ns / std.time.ns_per_us,
                macRate(multiplies, in_place_ns),
                in_place_tflops,
                ratio,
            },
        );
        // The one performance risk the analysis named: 64 strided 32 B reads
        // instead of one contiguous 2048 B run per (block, k tile). Gated on
        // the two production projections only.
        if (shape.gated) {
            gated_worst = @min(gated_worst, ratio);
            gated_best = @max(gated_best, ratio);
        }
    }
    // A fallback detector, not a perf gate: bit-identity above is the bar, and
    // this is what says out loud that the in-place read has not collapsed.
    //
    // Measured on this box at M=16: gate **1.005**, down **0.912**,
    // and the two unGated diagnostics 0.917 (2560x2560) and 1.004 (640x640).
    // The 8.5% is the scale stream: a stage's 64 scale words are 4 B each at
    // the packed row stride `K/16`, so one `cp_async4` per lane is 64 sector
    // requests against the fragment path's 8 - 8x the request rate on 1/9 of
    // the bytes - and it only shows once 40 column blocks are in flight rather
    // than 10. Weighted over the family that is ~2.8%. The pre-registered fix is
    // a deeper stage (two or four k tiles, so a column's scales become 8 or 16
    // contiguous bytes), which is a staging redesign, not a layout change.
    std.debug.print(
        "-- I-076 gated projections at M={d}: in-place/fragment TFLOPS in [{d:.4}, {d:.4}] " ++
            "(floor {d:.2}, measured 1.005 gate / 0.912 down)\n",
        .{ ab_rows, gated_worst, gated_best, minimum_ratio },
    );
    // Upper bound moved from 1.03 to 1.30 on 2026-12-16: the tile_n 32 pair
    // (`4ffbf0d`) makes the in-place gate/up path faster than the fragment
    // reference (measured 1.2229 against 1.005 before) — bit-identity above is
    // unchanged and is the bar; this remains a fallback detector for a bogus
    // comparison, not a perf gate.
    try std.testing.expect(gated_worst > minimum_ratio and gated_best < 1.30);
}

/// Multiply-accumulate rate of `multiplies` MACs in `nanoseconds`, in G MAC/s.
fn macRate(multiplies: f64, nanoseconds: u64) f64 {
    assert(multiplies > 0);
    assert(nanoseconds > 0);

    const seconds = @as(f64, @floatFromInt(nanoseconds)) / 1e9;
    assert(seconds > 0);
    return multiplies / seconds / 1e9;
}

/// Measurement sweeps are opt-in. `zig build test` asserts correctness; the throughput and
/// cold-tier sweeps are *measurements*, which plan.md requires to run on a quiet box with their
/// topology labelled. Running them inside every gate made the suite slow and the numbers
/// contaminated. Set INFERNO_BENCH=1 to run the full sweeps.
fn benchMode() bool {
    return std.posix.getenv("INFERNO_BENCH") != null;
}

// ---------------------------------------------------------------------------
// The shared-expert shard's width.
//
// `walkMoe` emits the shared expert's `gate_proj`/`up_proj` sliced: each rank
// holds `shared_intermediate / ranks` intermediate columns, which on this
// checkpoint is 160 - not a whole 64-column tile. The kernel computes the last
// tile's dead columns and drops them, so the shard's width is the caller's
// arithmetic and not a second output shape. The oracle here is
// `ref/ops.zig`'s matmul over the same bf16-rounded bytes, never another GPU
// path.
// ---------------------------------------------------------------------------

/// Relative RMS of `measured` against `oracle`, both f32.
fn relativeRms(measured: []const f32, oracle: []const f32) f64 {
    assert(measured.len == oracle.len);
    assert(measured.len > 0);

    var error_sum: f64 = 0;
    var reference_sum: f64 = 0;
    for (measured, oracle) |value, reference| {
        const difference = @as(f64, value) - @as(f64, reference);
        error_sum += difference * difference;
        reference_sum += @as(f64, reference) * @as(f64, reference);
    }
    assert(reference_sum > 0);
    return @sqrt(error_sum / reference_sum);
}

/// Tolerance of the exact f32 GEMM against `ref/ops.zig`'s matmul, justified by
/// dtype rather than picked: both sides accumulate in f32 and differ only in
/// summation order, so the relative error is bounded by
/// `eps(f32) * sqrt(k_cols)` times the product's dynamic range. The factor 10 is
/// the range term, not slack: a 2,560-deep dot of mixed signs cancels, and the
/// oracle's own two orders of summation move by that much. A wrong row, column
/// or offset is O(0.3-1).
fn denseF32Tolerance(k_cols: u32) f64 {
    assert(k_cols > 0);
    assert(k_cols % mma_rows == 0);

    const depth: f64 = @floatFromInt(k_cols);
    return 10.0 * @as(f64, std.math.floatEps(f32)) * @sqrt(depth);
}

/// Bytes of canary past a GEMM's output that the kernel must not touch.
const canary_bytes: u64 = 256;

/// The four dead-byte patterns one unmasked tail would write: every column of
/// a padded tile is a plausible f32, so the canary is filled with a bit pattern
/// that cannot occur by chance and checked byte for byte.
const canary_fill: u8 = 0xa5;

/// Runs `moe_dense_f32_gemm` at one `n_cols` that is not a whole 64-column tile
/// and checks its output against `ref/ops.zig`'s matmul, then checks that the
/// columns past `n_cols` were not written.
fn checkDenseF32Width(harness: *Harness, rows: u32, n_cols: u32, k_cols: u32) !void {
    assert(rows > 0);
    assert(n_cols > 0 and n_cols % dense_columns != 0);
    assert(k_cols % mma_rows == 0);

    const allocator = std.testing.allocator;
    const x = try allocator.alloc(f32, @as(usize, rows) * k_cols);
    defer allocator.free(x);
    const weight = try allocator.alloc(f32, @as(usize, n_cols) * k_cols);
    defer allocator.free(weight);
    var gen = Generator.init(shared_seed);
    fillMatrix(&gen, x, k_cols, 1.0);
    fillMatrix(&gen, weight, k_cols, 0.02);
    // The kernel reads bf16, so the oracle multiplies the same rounded bytes.
    roundToBf16(weight);
    const bits_of = try allocator.alloc(u16, weight.len);
    defer allocator.free(bits_of);
    for (weight, bits_of) |value, *bits| {
        bits.* = quant.f32_to_bf16(value);
    }

    const output_bytes = @as(u64, rows) * n_cols * 4;
    const device_x = try allocate(@as(u64, rows) * k_cols * 4);
    defer device_x.free();
    const device_b = try allocate(@as(u64, n_cols) * k_cols * 2);
    defer device_b.free();
    const device_c = try allocate(output_bytes + canary_bytes);
    defer device_c.free();
    try uploadF32(&harness.stream, &device_x, x);
    try uploadAt(&harness.stream, &device_b, 0, std.mem.sliceAsBytes(bits_of));
    // The canary is part of the same allocation, so an unmasked tail writes
    // into bytes this test can see. `view` gives the kernel exactly
    // `output_bytes`, which is the contract being tested.
    const canary = try allocator.alloc(u8, canary_bytes);
    defer allocator.free(canary);
    @memset(canary, canary_fill);
    const canary_target = view(&device_c, output_bytes, canary_bytes);
    try uploadAt(&harness.stream, &canary_target, 0, canary);
    const product = view(&device_c, 0, output_bytes);

    try launchDenseF32(
        &harness.kernels,
        &harness.stream,
        &device_x,
        &device_b,
        &product,
        1.0,
        rows,
        n_cols,
        k_cols,
    );
    try harness.stream.synchronize();

    const measured = try allocator.alloc(f32, @as(usize, rows) * n_cols);
    defer allocator.free(measured);
    const expected = try allocator.alloc(f32, measured.len);
    defer allocator.free(expected);
    try downloadSlice(&harness.stream, measured, &product);
    ref_ops.matmul(x, weight, expected, .{
        .rows = rows,
        .in_features = k_cols,
        .out_features = n_cols,
    });
    const difference = relativeRms(measured, expected);
    const tolerance = denseF32Tolerance(k_cols);
    if (!(difference < tolerance)) {
        std.debug.print(
            "  FAIL dense_f32 {d}x{d} by {d}: relative RMS {e:.3}\n",
            .{ rows, n_cols, k_cols, difference },
        );
        return error.DenseF32Mismatch;
    } else {
        assert(difference < tolerance);
    }
    std.debug.print(
        "  dense_f32 {d} rows, {d} columns, {d} deep: relative RMS {e:.3}, " ++
            "bound {e:.3}\n",
        .{ rows, n_cols, k_cols, difference, tolerance },
    );

    try downloadSlice(&harness.stream, canary, &canary_target);
    for (canary) |byte| {
        if (byte != canary_fill) {
            return error.DenseF32WrotePastWidth;
        } else {
            assert(byte == canary_fill);
        }
    }
}

/// Byte-for-byte comparison of the fused exact GEMM against its one-row
/// decode launch at one shape, through the same device pointers.
fn checkDenseF32RowAgrees(
    harness: *Harness,
    n_cols: u32,
    k_cols: u32,
) !void {
    assert(n_cols > 0);
    assert(k_cols % mma_rows == 0);

    const allocator = std.testing.allocator;
    const x = try allocator.alloc(f32, k_cols);
    defer allocator.free(x);
    const weight = try allocator.alloc(f32, @as(usize, n_cols) * k_cols);
    defer allocator.free(weight);
    var gen = Generator.init(shared_seed);
    fillMatrix(&gen, x, k_cols, 1.0);
    fillMatrix(&gen, weight, k_cols, 0.02);
    roundToBf16(weight);
    const bits_of = try allocator.alloc(u16, weight.len);
    defer allocator.free(bits_of);
    for (weight, bits_of) |value, *bits| {
        bits.* = quant.f32_to_bf16(value);
    }

    const device_x = try allocate(@as(u64, k_cols) * 4);
    defer device_x.free();
    const device_b = try allocate(@as(u64, n_cols) * k_cols * 2);
    defer device_b.free();
    const fused_bytes = try allocate(@as(u64, n_cols) * 4);
    defer fused_bytes.free();
    const row_bytes = try allocate(@as(u64, n_cols) * 4);
    defer row_bytes.free();
    try uploadF32(&harness.stream, &device_x, x);
    try uploadAt(&harness.stream, &device_b, 0, std.mem.sliceAsBytes(bits_of));

    try launchDenseF32(
        &harness.kernels,
        &harness.stream,
        &device_x,
        &device_b,
        &fused_bytes,
        1.0,
        1,
        n_cols,
        k_cols,
    );
    try launchDenseF32Row(
        &harness.kernels,
        &harness.stream,
        &device_x,
        &device_b,
        &row_bytes,
        1.0,
        n_cols,
        k_cols,
    );
    try harness.stream.synchronize();

    const fused = try allocator.alloc(f32, n_cols);
    defer allocator.free(fused);
    const row = try allocator.alloc(f32, n_cols);
    defer allocator.free(row);
    try downloadSlice(&harness.stream, fused, &fused_bytes);
    try downloadSlice(&harness.stream, row, &row_bytes);
    if (!std.mem.eql(u8, std.mem.sliceAsBytes(fused), std.mem.sliceAsBytes(row))) {
        var mismatches: usize = 0;
        for (fused, row) |left, right| {
            if (@as(u32, @bitCast(left)) != @as(u32, @bitCast(right))) {
                mismatches += 1;
            }
        }
        std.debug.print(
            "  FAIL dense_f32_row {d} columns {d} deep: {d} of {d} differ\n",
            .{ n_cols, k_cols, mismatches, n_cols },
        );
        return error.DenseF32RowMismatch;
    }
    std.debug.print(
        "  dense_f32_row {d} columns {d} deep: byte-identical to the fused tile\n",
        .{ n_cols, k_cols },
    );
}

/// Byte-for-byte comparison of `moe_dense_f32_gemm_row_rows` against one
/// `launchDenseF32Row` a row: the whole `[rows][n_cols]` product, bit for bit.
fn checkDenseF32RowRowsAgrees(
    harness: *Harness,
    rows: u32,
    n_cols: u32,
    k_cols: u32,
) !void {
    assert(rows > 1 and rows <= dense_row_rows_max);
    assert(n_cols > 0);
    assert(k_cols % mma_rows == 0);

    const allocator = std.testing.allocator;
    const x = try allocator.alloc(f32, @as(usize, rows) * k_cols);
    defer allocator.free(x);
    const weight = try allocator.alloc(f32, @as(usize, n_cols) * k_cols);
    defer allocator.free(weight);
    var gen = Generator.init(shared_seed + rows + n_cols);
    fillMatrix(&gen, x, k_cols, 1.0);
    fillMatrix(&gen, weight, k_cols, 0.02);
    roundToBf16(weight);
    const bits_of = try allocator.alloc(u16, weight.len);
    defer allocator.free(bits_of);
    for (weight, bits_of) |value, *bits| {
        bits.* = quant.f32_to_bf16(value);
    }

    const product_bytes: u64 = @as(u64, rows) * n_cols * 4;
    const device_x = try allocate(@as(u64, rows) * k_cols * 4);
    defer device_x.free();
    const device_b = try allocate(@as(u64, n_cols) * k_cols * 2);
    defer device_b.free();
    const eager_bytes = try allocate(product_bytes);
    defer eager_bytes.free();
    const rows_bytes = try allocate(product_bytes);
    defer rows_bytes.free();
    try uploadF32(&harness.stream, &device_x, x);
    try uploadAt(&harness.stream, &device_b, 0, std.mem.sliceAsBytes(bits_of));

    // One launch a row, at the row views `denseF32RowRows` built for a single
    // row.
    for (0..rows) |row| {
        const at: u64 = @as(u64, row);
        const source = view(&device_x, at * k_cols * 4, @as(u64, k_cols) * 4);
        const target = view(
            &eager_bytes,
            at * n_cols * 4,
            @as(u64, n_cols) * 4,
        );
        try launchDenseF32Row(
            &harness.kernels,
            &harness.stream,
            &source,
            &device_b,
            &target,
            1.0,
            n_cols,
            k_cols,
        );
    }
    try launchDenseF32RowRows(
        &harness.kernels,
        &harness.stream,
        &device_x,
        &device_b,
        &rows_bytes,
        1.0,
        rows,
        n_cols,
        k_cols,
    );
    try harness.stream.synchronize();

    const eager = try allocator.alloc(f32, @intCast(@as(u64, rows) * n_cols));
    defer allocator.free(eager);
    const batched = try allocator.alloc(f32, eager.len);
    defer allocator.free(batched);
    try downloadSlice(&harness.stream, eager, &eager_bytes);
    try downloadSlice(&harness.stream, batched, &rows_bytes);
    if (!std.mem.eql(u8, std.mem.sliceAsBytes(eager), std.mem.sliceAsBytes(batched))) {
        var mismatches: usize = 0;
        for (eager, batched) |left, right| {
            if (@as(u32, @bitCast(left)) != @as(u32, @bitCast(right))) {
                mismatches += 1;
            }
        }
        std.debug.print(
            "  FAIL dense_f32_row_rows {d} columns {d} deep rows={d}: {d} of {d} differ\n",
            .{ n_cols, k_cols, rows, mismatches, eager.len },
        );
        return error.DenseF32RowRowsMismatch;
    }
    std.debug.print(
        "  dense_f32_row_rows {d} columns {d} deep rows={d}: byte-identical to one launch a row\n",
        .{ n_cols, k_cols, rows },
    );
}

test "the row-batched one-row GEMM is bit-identical to one launch a row" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "moe_dense_f32_gemm_row_rows",
        std.mem.span(harness.kernels.dense_f32_row_rows.name),
    );
    // The router's shape at the verify's row counts, the shared expert's down,
    // and a width that is not a whole warp of staged columns. Six and nine rows
    // are the second batch of `staged_row_batch` (5).
    try checkDenseF32RowRowsAgrees(&harness, 2, 512, hidden_size);
    try checkDenseF32RowRowsAgrees(&harness, 4, 512, hidden_size);
    try checkDenseF32RowRowsAgrees(&harness, 5, 512, hidden_size);
    try checkDenseF32RowRowsAgrees(&harness, 6, 512, hidden_size);
    try checkDenseF32RowRowsAgrees(&harness, 9, 512, hidden_size);
    try checkDenseF32RowRowsAgrees(&harness, 3, 160, hidden_size);
    try checkDenseF32RowRowsAgrees(&harness, 9, 160, hidden_size);
    try checkDenseF32RowRowsAgrees(&harness, 2, hidden_size, 640);
    try checkDenseF32RowRowsAgrees(&harness, 9, hidden_size, 640);
}

test "the one-row exact GEMM is bit-identical to the fused tile" {
    var harness = try Harness.open();
    defer harness.close();

    // The three decode shapes of the exact path: the router's 512 experts, the
    // shared expert's 640 gate/up columns, and its 2,560-column down.
    try checkDenseF32RowAgrees(&harness, 512, hidden_size);
    try checkDenseF32RowAgrees(&harness, 640, hidden_size);
    try checkDenseF32RowAgrees(&harness, hidden_size, 640);
    // A width that is not a whole warp, so the tail guard is exercised too.
    try checkDenseF32RowAgrees(&harness, 160, hidden_size);
}

/// Which tie structure one fused-router check feeds. Every tie is exact (equal
/// bf16 weight rows make equal f32 logits), so the induced selection order is
/// the same whatever `exp` rounds to.
const RouterRowTie = enum {
    /// Random bf16 weights: the shape the decode step runs.
    random,
    /// Every weight row the same: all 512 logits equal, ten lowest ids.
    all_equal,
    /// Twelve rows above the rest: the tie rule decides the boundary.
    twelve_equal,
};

/// Byte-for-byte comparison of the fused decode router (`moe_router_row_topk`)
/// against the two launches it replaces - `launchDenseF32Row` then
/// `launchRouterTopk` - over the logits, the selected ids and their weights.
fn checkRouterRowTopkAgrees(
    harness: *Harness,
    n_cols: u32,
    k_cols: u32,
    top_k: u32,
    tie: RouterRowTie,
) !void {
    assert(n_cols > 0 and top_k > 0 and top_k <= n_cols);
    assert(k_cols % mma_rows == 0);

    const allocator = std.testing.allocator;
    const x = try allocator.alloc(f32, k_cols);
    defer allocator.free(x);
    const weight = try allocator.alloc(f32, @as(usize, n_cols) * k_cols);
    defer allocator.free(weight);
    var gen = Generator.init(shared_seed);
    fillMatrix(&gen, x, k_cols, 1.0);
    fillMatrix(&gen, weight, k_cols, 0.02);
    switch (tie) {
        .random => {},
        .all_equal => {
            for (weight, 0..) |*value, index| {
                value.* = weight[index % k_cols];
            }
        },
        .twelve_equal => {
            for (weight, 0..) |*value, index| {
                const row = index / k_cols;
                const high: f32 =
                    if (row < 6 or (row >= 100 and row < 106)) 2.0 else 1.0;
                value.* = weight[index % k_cols] * high;
            }
        },
    }
    roundToBf16(weight);
    const bits_of = try allocator.alloc(u16, weight.len);
    defer allocator.free(bits_of);
    for (weight, bits_of) |value, *bits| {
        bits.* = quant.f32_to_bf16(value);
    }

    const device_x = try allocate(@as(u64, k_cols) * 4);
    defer device_x.free();
    const device_b = try allocate(@as(u64, n_cols) * k_cols * 2);
    defer device_b.free();
    const two_logits = try allocate(@as(u64, n_cols) * 4);
    defer two_logits.free();
    const fused_logits = try allocate(@as(u64, n_cols) * 4);
    defer fused_logits.free();
    const two_indices = try allocate(@as(u64, top_k) * 4);
    defer two_indices.free();
    const fused_indices = try allocate(@as(u64, top_k) * 4);
    defer fused_indices.free();
    const two_weights = try allocate(@as(u64, top_k) * 4);
    defer two_weights.free();
    const fused_weights = try allocate(@as(u64, top_k) * 4);
    defer fused_weights.free();
    const arrived = try allocate(4);
    defer arrived.free();
    try uploadF32(&harness.stream, &device_x, x);
    try uploadAt(&harness.stream, &device_b, 0, std.mem.sliceAsBytes(bits_of));
    // The counter is a launch's precondition: the kernel clears it before it
    // returns, and this fill is what the *first* launch reads.
    const arrived_zero = [_]u8{ 0, 0, 0, 0 };
    try uploadAt(&harness.stream, &arrived, 0, &arrived_zero);

    try launchDenseF32Row(
        &harness.kernels,
        &harness.stream,
        &device_x,
        &device_b,
        &two_logits,
        1.0,
        n_cols,
        k_cols,
    );
    try launchRouterTopk(
        &harness.kernels,
        &harness.stream,
        &two_logits,
        &two_indices,
        &two_weights,
        1,
        n_cols,
        n_cols,
        top_k,
    );
    // Twice: the second launch reads the counter the first one left, which is
    // the property the fused launch's own clear has to hold.
    for (0..2) |_| {
        try launchRouterRowTopk(
            &harness.kernels,
            &harness.stream,
            &device_x,
            &device_b,
            &fused_logits,
            &fused_indices,
            &fused_weights,
            &arrived,
            1.0,
            n_cols,
            k_cols,
            top_k,
        );
    }
    try harness.stream.synchronize();

    const logits_two = try allocator.alloc(f32, n_cols);
    defer allocator.free(logits_two);
    const logits_fused = try allocator.alloc(f32, n_cols);
    defer allocator.free(logits_fused);
    const indices_two = try allocator.alloc(u32, top_k);
    defer allocator.free(indices_two);
    const indices_fused = try allocator.alloc(u32, top_k);
    defer allocator.free(indices_fused);
    const weights_two = try allocator.alloc(f32, top_k);
    defer allocator.free(weights_two);
    const weights_fused = try allocator.alloc(f32, top_k);
    defer allocator.free(weights_fused);
    try downloadSlice(&harness.stream, logits_two, &two_logits);
    try downloadSlice(&harness.stream, logits_fused, &fused_logits);
    try downloadSlice(&harness.stream, indices_two, &two_indices);
    try downloadSlice(&harness.stream, indices_fused, &fused_indices);
    try downloadSlice(&harness.stream, weights_two, &two_weights);
    try downloadSlice(&harness.stream, weights_fused, &fused_weights);

    const words = [_]struct { name: []const u8, two: []const u8, fused: []const u8 }{
        .{
            .name = "logits",
            .two = std.mem.sliceAsBytes(logits_two),
            .fused = std.mem.sliceAsBytes(logits_fused),
        },
        .{
            .name = "indices",
            .two = std.mem.sliceAsBytes(indices_two),
            .fused = std.mem.sliceAsBytes(indices_fused),
        },
        .{
            .name = "weights",
            .two = std.mem.sliceAsBytes(weights_two),
            .fused = std.mem.sliceAsBytes(weights_fused),
        },
    };
    for (words) |entry| {
        if (!std.mem.eql(u8, entry.two, entry.fused)) {
            std.debug.print(
                "  FAIL fused router {d}x{d} top-{d} {s}: {s} differs\n",
                .{ n_cols, k_cols, top_k, @tagName(tie), entry.name },
            );
            return error.RouterRowTopkMismatch;
        } else {
            assert(entry.two.len == entry.fused.len);
        }
    }
    std.debug.print(
        "  router_row_topk {d}x{d} top-{d} {s}: ids {any}, bit-identical\n",
        .{ n_cols, k_cols, top_k, @tagName(tie), indices_fused[0..4] },
    );
}

test "the fused decode router is bit-identical to the two launches" {
    var harness = try Harness.open();
    defer harness.close();

    // The decode step's own shape, then a width that is not a whole block
    // (`160` columns is 20 blocks of 8), each over the three tie structures.
    for ([_]RouterRowTie{ .random, .all_equal, .twelve_equal }) |tie| {
        try checkRouterRowTopkAgrees(&harness, 512, hidden_size, 10, tie);
    }
    try checkRouterRowTopkAgrees(&harness, 160, hidden_size, 10, .random);
    try checkRouterRowTopkAgrees(&harness, 512, 640, 10, .random);
}

/// Byte-for-byte comparison of the fused **rows** router
/// (`moe_router_rows_topk`) against the two launches it replaces -
/// `launchDenseF32RowRows` then `launchRouterTopk` - over every row's logits,
/// selected ids and weights.
fn checkRouterRowsTopkAgrees(
    harness: *Harness,
    rows: u32,
    n_cols: u32,
    k_cols: u32,
    top_k: u32,
    tie: RouterRowTie,
) !void {
    assert(rows > 1 and rows <= dense_row_rows_max);
    assert(n_cols > 0 and top_k > 0 and top_k <= n_cols);
    assert(k_cols % mma_rows == 0);

    const allocator = std.testing.allocator;
    const x = try allocator.alloc(f32, @as(usize, rows) * k_cols);
    defer allocator.free(x);
    const weight = try allocator.alloc(f32, @as(usize, n_cols) * k_cols);
    defer allocator.free(weight);
    var gen = Generator.init(shared_seed + rows);
    fillMatrix(&gen, x, k_cols, 1.0);
    fillMatrix(&gen, weight, k_cols, 0.02);
    switch (tie) {
        .random => {},
        .all_equal => {
            for (weight, 0..) |*value, index| {
                value.* = weight[index % k_cols];
            }
        },
        .twelve_equal => {
            for (weight, 0..) |*value, index| {
                const row = index / k_cols;
                const high: f32 =
                    if (row < 6 or (row >= 100 and row < 106)) 2.0 else 1.0;
                value.* = weight[index % k_cols] * high;
            }
        },
    }
    roundToBf16(weight);
    const bits_of = try allocator.alloc(u16, weight.len);
    defer allocator.free(bits_of);
    for (weight, bits_of) |value, *bits| {
        bits.* = quant.f32_to_bf16(value);
    }

    const row_logits_bytes = @as(u64, rows) * n_cols * 4;
    const row_ids_bytes = @as(u64, rows) * top_k * 4;
    const device_x = try allocate(@as(u64, rows) * k_cols * 4);
    defer device_x.free();
    const device_b = try allocate(@as(u64, n_cols) * k_cols * 2);
    defer device_b.free();
    const two_logits = try allocate(row_logits_bytes);
    defer two_logits.free();
    const fused_logits = try allocate(row_logits_bytes);
    defer fused_logits.free();
    const two_indices = try allocate(row_ids_bytes);
    defer two_indices.free();
    const fused_indices = try allocate(row_ids_bytes);
    defer fused_indices.free();
    const two_weights = try allocate(row_ids_bytes);
    defer two_weights.free();
    const fused_weights = try allocate(row_ids_bytes);
    defer fused_weights.free();
    const arrived = try allocate(4);
    defer arrived.free();
    try uploadF32(&harness.stream, &device_x, x);
    try uploadAt(&harness.stream, &device_b, 0, std.mem.sliceAsBytes(bits_of));
    const arrived_zero = [_]u8{ 0, 0, 0, 0 };
    try uploadAt(&harness.stream, &arrived, 0, &arrived_zero);

    try launchDenseF32RowRows(
        &harness.kernels,
        &harness.stream,
        &device_x,
        &device_b,
        &two_logits,
        1.0,
        rows,
        n_cols,
        k_cols,
    );
    try launchRouterTopk(
        &harness.kernels,
        &harness.stream,
        &two_logits,
        &two_indices,
        &two_weights,
        rows,
        n_cols,
        n_cols,
        top_k,
    );
    // Twice: the second launch reads the counter the first one left, which is
    // the property the fused launch's own clear has to hold.
    for (0..2) |_| {
        try launchRouterRowsTopk(
            &harness.kernels,
            &harness.stream,
            &device_x,
            &device_b,
            &fused_logits,
            &fused_indices,
            &fused_weights,
            &arrived,
            1.0,
            rows,
            n_cols,
            k_cols,
            top_k,
        );
    }
    try harness.stream.synchronize();

    const logits_two = try allocator.alloc(f32, @as(usize, rows) * n_cols);
    defer allocator.free(logits_two);
    const logits_fused = try allocator.alloc(f32, @as(usize, rows) * n_cols);
    defer allocator.free(logits_fused);
    const indices_two = try allocator.alloc(u32, @as(usize, rows) * top_k);
    defer allocator.free(indices_two);
    const indices_fused = try allocator.alloc(u32, @as(usize, rows) * top_k);
    defer allocator.free(indices_fused);
    const weights_two = try allocator.alloc(f32, @as(usize, rows) * top_k);
    defer allocator.free(weights_two);
    const weights_fused = try allocator.alloc(f32, @as(usize, rows) * top_k);
    defer allocator.free(weights_fused);
    try downloadSlice(&harness.stream, logits_two, &two_logits);
    try downloadSlice(&harness.stream, logits_fused, &fused_logits);
    try downloadSlice(&harness.stream, indices_two, &two_indices);
    try downloadSlice(&harness.stream, indices_fused, &fused_indices);
    try downloadSlice(&harness.stream, weights_two, &two_weights);
    try downloadSlice(&harness.stream, weights_fused, &fused_weights);

    const words = [_]struct { name: []const u8, two: []const u8, fused: []const u8 }{
        .{
            .name = "logits",
            .two = std.mem.sliceAsBytes(logits_two),
            .fused = std.mem.sliceAsBytes(logits_fused),
        },
        .{
            .name = "indices",
            .two = std.mem.sliceAsBytes(indices_two),
            .fused = std.mem.sliceAsBytes(indices_fused),
        },
        .{
            .name = "weights",
            .two = std.mem.sliceAsBytes(weights_two),
            .fused = std.mem.sliceAsBytes(weights_fused),
        },
    };
    for (words) |entry| {
        if (!std.mem.eql(u8, entry.two, entry.fused)) {
            std.debug.print(
                "  FAIL fused rows router {d} rows x{d}x{d} top-{d} {s}: {s} differs\n",
                .{ rows, n_cols, k_cols, top_k, @tagName(tie), entry.name },
            );
            return error.RouterRowsTopkMismatch;
        } else {
            assert(entry.two.len == entry.fused.len);
        }
    }
    std.debug.print(
        "  router_rows_topk {d} rows x{d}x{d} top-{d} {s}: ids {any}, bit-identical\n",
        .{ rows, n_cols, k_cols, top_k, @tagName(tie), indices_fused[0..4] },
    );
}

test "the fused rows router is bit-identical to the two launches" {
    var harness = try Harness.open();
    defer harness.close();

    // The verify form's served row counts (2 and 3), the five-row depth and a
    // six-row second batch of `staged_row_batch`; the last is rows past the
    // block's four warps, so a warp selects twice.
    for ([_]RouterRowTie{ .random, .all_equal, .twelve_equal }) |tie| {
        try checkRouterRowsTopkAgrees(&harness, 2, 512, hidden_size, 10, tie);
    }
    try checkRouterRowsTopkAgrees(&harness, 3, 512, hidden_size, 10, .random);
    try checkRouterRowsTopkAgrees(&harness, 5, 512, hidden_size, 10, .random);
    try checkRouterRowsTopkAgrees(&harness, 6, 512, hidden_size, 10, .random);
    // A width that is not a whole block (`160` columns is 20 blocks of 8).
    try checkRouterRowsTopkAgrees(&harness, 3, 160, hidden_size, 10, .random);
    try checkRouterRowsTopkAgrees(&harness, 3, 512, 640, 10, .random);
}

/// Byte-for-byte comparison of `moe_dense_f32_gemm_rows` against one
/// contiguous launch per row, at `rows` activation rows, under a permuted row
/// order: the row order is the kernel's `blockIdx.y`, so a permuted input must
/// land each row's product in that row's slot.
fn checkDenseF32RowsAgree(
    harness: *Harness,
    n_cols: u32,
    k_cols: u32,
    rows: u32,
) !void {
    assert(n_cols > 0);
    assert(k_cols % mma_rows == 0);
    assert(rows > 1);

    const allocator = std.testing.allocator;
    const x = try allocator.alloc(f32, @as(usize, rows) * k_cols);
    defer allocator.free(x);
    const weight = try allocator.alloc(f32, @as(usize, n_cols) * k_cols);
    defer allocator.free(weight);
    var gen = Generator.init(shared_seed + rows);
    fillMatrix(&gen, x, k_cols, 1.0);
    fillMatrix(&gen, weight, k_cols, 0.02);
    roundToBf16(weight);
    const bits_of = try allocator.alloc(u16, weight.len);
    defer allocator.free(bits_of);
    for (weight, bits_of) |value, *bits| {
        bits.* = quant.f32_to_bf16(value);
    }

    // The permuted row order: batch row `i` is activation row `perm[i]`.
    const perm = try allocator.alloc(u32, rows);
    defer allocator.free(perm);
    for (perm, 0..) |*slot, index| slot.* = @intCast(index);
    var shuffle = std.Random.DefaultPrng.init(0x00d3_0000 + rows);
    shuffle.random().shuffle(u32, perm);
    const permuted = try allocator.alloc(f32, x.len);
    defer allocator.free(permuted);
    for (0..rows) |index| {
        const source = @as(usize, perm[index]) * k_cols;
        @memcpy(permuted[index * k_cols ..][0..k_cols], x[source..][0..k_cols]);
    }

    const row_stride: u32 = n_cols + 5;
    const first: u32 = 2;
    const device_x = try allocate(@as(u64, rows) * k_cols * 4);
    defer device_x.free();
    const device_b = try allocate(@as(u64, n_cols) * k_cols * 2);
    defer device_b.free();
    const reference = try allocate(@as(u64, rows) * n_cols * 4);
    defer reference.free();
    const batched = try allocate(@as(u64, rows) * row_stride * 4);
    defer batched.free();
    try uploadF32(&harness.stream, &device_x, permuted);
    try uploadAt(&harness.stream, &device_b, 0, std.mem.sliceAsBytes(bits_of));

    // The reference: one contiguous launch per row, the old per-token call.
    for (0..rows) |index| {
        const row = cuda_context.DeviceBuffer{
            .pointer = device_x.pointer + @as(u64, index) * k_cols * 4,
            .bytes = @as(u64, k_cols) * 4,
        };
        const out = cuda_context.DeviceBuffer{
            .pointer = reference.pointer + @as(u64, index) * n_cols * 4,
            .bytes = @as(u64, n_cols) * 4,
        };
        try launchDenseF32(
            &harness.kernels,
            &harness.stream,
            &row,
            &device_b,
            &out,
            1.0,
            1,
            n_cols,
            k_cols,
        );
    }
    try launchDenseF32Rows(
        &harness.kernels,
        &harness.stream,
        &device_x,
        &device_b,
        &batched,
        1.0,
        rows,
        n_cols,
        k_cols,
        row_stride,
        first,
    );
    try harness.stream.synchronize();

    const want = try allocator.alloc(f32, @as(usize, rows) * n_cols);
    defer allocator.free(want);
    const got = try allocator.alloc(f32, @as(usize, rows) * row_stride);
    defer allocator.free(got);
    try downloadSlice(&harness.stream, want, &reference);
    try downloadSlice(&harness.stream, got, &batched);
    var non_zero: usize = 0;
    for (got) |value| {
        if (value != 0.0) non_zero += 1;
    }
    try std.testing.expect(non_zero > 0);
    for (0..rows) |index| {
        const expected = std.mem.sliceAsBytes(want[index * n_cols ..][0..n_cols]);
        const actual = std.mem.sliceAsBytes(
            got[index * row_stride + first ..][0..n_cols],
        );
        if (!std.mem.eql(u8, expected, actual)) {
            std.debug.print(
                "  FAIL dense_f32_rows {d} columns {d} deep row {d}: differs\n",
                .{ n_cols, k_cols, index },
            );
            return error.DenseF32RowsMismatch;
        }
    }
    std.debug.print(
        "  dense_f32_rows {d} columns {d} deep, {d} rows: byte-identical to " ++
            "one contiguous launch per row, strided by {d}\n",
        .{ n_cols, k_cols, rows, row_stride },
    );
}

/// The row-strided widen against one `moe_convert_f32` per row: every element
/// is a single bf16->f32 widen, so the comparison is bytes.
fn checkConvertF32RowsAgree(harness: *Harness, width: u32, rows: u32) !void {
    assert(width > 0);
    assert(rows > 1);

    const allocator = std.testing.allocator;
    const in_stride: u32 = width + 7;
    const out_stride: u32 = width + 3;
    const first: u32 = 1;
    const values = try allocator.alloc(u16, @as(usize, rows) * in_stride);
    defer allocator.free(values);
    var gen = Generator.init(shared_seed + width);
    for (values) |*bits| {
        bits.* = quant.f32_to_bf16(gen.signed() * 0.5);
    }

    const source = try allocate(@as(u64, rows) * in_stride * 2);
    defer source.free();
    const reference = try allocate(@as(u64, rows) * width * 4);
    defer reference.free();
    const batched = try allocate(@as(u64, rows) * out_stride * 4);
    defer batched.free();
    try uploadAt(&harness.stream, &source, 0, std.mem.sliceAsBytes(values));

    for (0..rows) |index| {
        const row = cuda_context.DeviceBuffer{
            .pointer = source.pointer + @as(u64, index) * in_stride * 2,
            .bytes = @as(u64, width) * 2,
        };
        const out = cuda_context.DeviceBuffer{
            .pointer = reference.pointer + @as(u64, index) * width * 4,
            .bytes = @as(u64, width) * 4,
        };
        try launchConvertF32(&harness.kernels, &harness.stream, &row, width, &out);
    }
    try launchConvertF32Rows(
        &harness.kernels,
        &harness.stream,
        &source,
        width,
        rows,
        in_stride,
        0,
        &batched,
        out_stride,
        first,
    );
    try harness.stream.synchronize();

    const want = try allocator.alloc(f32, @as(usize, rows) * width);
    defer allocator.free(want);
    const got = try allocator.alloc(f32, @as(usize, rows) * out_stride);
    defer allocator.free(got);
    try downloadSlice(&harness.stream, want, &reference);
    try downloadSlice(&harness.stream, got, &batched);
    for (0..rows) |index| {
        const expected = std.mem.sliceAsBytes(want[index * width ..][0..width]);
        const actual = std.mem.sliceAsBytes(
            got[index * out_stride + first ..][0..width],
        );
        if (!std.mem.eql(u8, expected, actual)) {
            std.debug.print(
                "  FAIL convert_f32_rows {d} wide row {d}: differs\n",
                .{ width, index },
            );
            return error.ConvertF32RowsMismatch;
        }
    }
    std.debug.print(
        "  convert_f32_rows {d} wide, {d} rows: byte-identical to one launch " ++
            "per row, strided by {d}\n",
        .{ width, rows, out_stride },
    );
}

test "the row-strided GEMM and widen are bit-identical to one launch per row" {
    var harness = try Harness.open();
    defer harness.close();

    // The shared expert's gate/up at a chunk (640 columns, 2,560 deep), and a
    // width whose rows are narrower than their stride (the GDN block's b/a).
    try checkDenseF32RowsAgree(&harness, 640, hidden_size, 5);
    try checkDenseF32RowsAgree(&harness, 512, hidden_size, 3);
    try checkConvertF32RowsAgree(&harness, 96, 7);
    try checkConvertF32RowsAgree(&harness, hidden_size, 3);
}

test "the exact f32 GEMM returns a partial column tile unwritten" {
    var harness = try Harness.open();
    defer harness.close();

    // 160 is the shared expert's per-rank shard width at 4 ranks (640 / 4);
    // 96 and 1 are the tail cases — half a tile, and the shared-expert gate's
    // single-column dot, which reads the same kernel.
    try checkDenseF32Width(&harness, 5, 160, hidden_size);
    try checkDenseF32Width(&harness, 2, 96, 64);
    try checkDenseF32Width(&harness, 5, 1, hidden_size);
}

// ---------------------------------------------------------------------------
// I-077 step 2: is the grouped prefill's 279 -> 72,905 a wiring fault or the
// activation dtype?
//
// The two paths are given **the same FP4 activations**. The grouped MMA reads
// its operand in fragment order, written by `moe_quantize_gathered` from the
// gathered bf16 rows; the row GEMV is a W4A16 kernel, so it is handed those
// same rows quantised and dequantised on the host (`quantizeActivationRow`, the
// recipe `the engine's activation quantiser agrees with the reference block for
// block` pins to `ref/nvfp4.zig`). Both sides then multiply bit-identical
// operand values with the same weight bytes, so what is left is the wiring: the
// gathered row index, the tile map, the per-expert table, the `[gate | up]`
// half split the epilogue reaches through `c_row_stride`/`c_first`, and the
// epilogue's own addresses.
//
// The engine's geometry is used, not a simplification of it: two experts, one
// 16-row tile each, gate into columns 0..639 and up into 640..1,279 of one
// 1,280-wide row, with a per-expert `weight_scale_2` the two experts do not
// share and a gathered row order that is not the identity.
// ---------------------------------------------------------------------------

/// A defective quantiser or a wiring error multiplies the operand by something
/// of order one; the two paths' f32 accumulation order is all that is left, and
/// a K = 2,560 random walk of f32 rounding is `sqrt(K) * 2^-24` = 3.0e-6. This
/// is the same bound `kernels/gemm.zig` holds the dense MMA/gemv pair to.
const prefill_ab_tolerance: f64 = 3.0e-6;

test "the grouped MMA and the row GEMV agree on identical FP4 activations" {
    const allocator = std.testing.allocator;
    var harness = try Harness.open();
    defer harness.close();
    const stream = &harness.stream;

    // Two experts, one **block** each: `tile_rows` gathered rows per expert, cut
    // into the two MMA row tiles the block shares a weight stage between.
    const rows_per_expert: u32 = ab_rows;
    const tokens: u32 = 2 * rows_per_expert;
    const tiles: u32 = tokens / mma_rows;
    const width: u32 = 2 * expert_intermediate;
    const experts = [_]u32{ 3, 77 };
    const scales_2 = [_]f32{ weight_scale2, weight_scale2 * 3.0 };

    // Two experts' gate and up matrices, quantised by the checkpoint's own
    // recipe; the same bytes serve both paths.
    const gate_bytes = @as(usize, expert_intermediate) * hidden_size / 2;
    const gate_scale_bytes = @as(usize, expert_intermediate) * hidden_size / nvfp4_block;
    const packed_weights = try allocator.alloc(u8, 2 * gate_bytes);
    defer allocator.free(packed_weights);
    const scale_bytes = try allocator.alloc(u8, 2 * gate_scale_bytes);
    defer allocator.free(scale_bytes);
    const matrix = try allocator.alloc(f32, @as(usize, expert_intermediate) * hidden_size);
    defer allocator.free(matrix);
    const scratch_rows = try allocator.alloc(f32, @as(usize, tokens) * hidden_size);
    defer allocator.free(scratch_rows);
    for (experts, 0..) |expert, slot| {
        var gen = Generator.init(expertSeed(expert));
        fillMatrix(&gen, matrix, hidden_size, 0.02);
        quantizeMatrix(
            matrix,
            expert_intermediate,
            hidden_size,
            packed_weights[slot * gate_bytes ..][0..gate_bytes],
            scale_bytes[slot * gate_scale_bytes ..][0..gate_scale_bytes],
        );
    }

    // The activation rows, rounded to bf16 so both sides read the same values,
    // and a gather whose order is not the identity.
    var gen = Generator.init(input_seed ^ 0x1_077);
    fillMatrix(&gen, scratch_rows, hidden_size, 0.02);
    roundToBf16(scratch_rows);
    const gather = blk: {
        var values: [tokens]u32 = undefined;
        for (&values, 0..) |*value, index| {
            value.* = @intCast((index * 37 + 11) % tokens);
        }
        break :blk values;
    };
    try std.testing.expectEqual(tokens, @as(u32, @intCast(gather.len)));

    // The engine's dtype: `state.stream_in` is f32 and the grouped quantiser is
    // its reader. A bf16 buffer here would agree with the kernel's declaration
    // and disagree with the caller it exists to hold to the row GEMV.
    var stream_in = try allocateElements(f32, @as(u64, tokens) * hidden_size);
    defer stream_in.raw.free();
    try uploadF32(stream, &stream_in.raw, scratch_rows);

    // The host's copy of the same quantisation, in f32: the W4A16 kernel's
    // operand.
    const quantised = try allocator.alloc(f32, scratch_rows.len);
    defer allocator.free(quantised);
    @memcpy(quantised, scratch_rows);
    var packed_row: [hidden_size / 2]u8 = undefined;
    var row_scales: [hidden_size / nvfp4_block]u8 = undefined;
    for (0..tokens) |row| {
        quantizeActivationRow(
            quantised[row * hidden_size ..][0..hidden_size],
            packed_row[0..],
            row_scales[0..],
        );
    }
    var x_rows = try allocateElements(f32, @as(u64, tokens) * hidden_size);
    defer x_rows.raw.free();
    try uploadF32(stream, &x_rows.raw, quantised);

    // The grouped path's schedule: the gathered row index, the two tiles and
    // this batch's table of six bases and three per-tensor scales per expert.
    var row_index = try allocate(@as(u64, tokens) * 4);
    defer row_index.free();
    try uploadAt(stream, &row_index, 0, std.mem.sliceAsBytes(gather[0..]));
    const tile_expert = [_]u32{ 0, 0, 1, 1 };
    const tile_row_base = [_]u32{ 0, mma_rows, rows_per_expert, rows_per_expert + mma_rows };
    const tile_live = [_]u32{ mma_rows, mma_rows, mma_rows, mma_rows };
    var tile_expert_buffer = try allocate(tiles * 4);
    defer tile_expert_buffer.free();
    var tile_row_base_buffer = try allocate(tiles * 4);
    defer tile_row_base_buffer.free();
    var tile_live_buffer = try allocate(tiles * 4);
    defer tile_live_buffer.free();
    try uploadAt(stream, &tile_expert_buffer, 0, std.mem.sliceAsBytes(tile_expert[0..]));
    try uploadAt(stream, &tile_row_base_buffer, 0, std.mem.sliceAsBytes(tile_row_base[0..]));
    try uploadAt(stream, &tile_live_buffer, 0, std.mem.sliceAsBytes(tile_live[0..]));

    const capacity: usize = 2;
    var weight_table = try allocate(capacity * 8);
    defer weight_table.free();
    var scale_table = try allocate(capacity * 8);
    defer scale_table.free();
    var scale2_table = try allocate(capacity * 4);
    defer scale2_table.free();
    var gate_device: [capacity]cuda_context.DeviceBuffer = undefined;
    var gate_scale_device: [capacity]cuda_context.DeviceBuffer = undefined;
    defer {
        for (&gate_device) |*buffer| buffer.free();
        for (&gate_scale_device) |*buffer| buffer.free();
    }
    var weight_bases: [capacity]u64 = undefined;
    var scale_bases: [capacity]u64 = undefined;
    for (0..capacity) |slot| {
        gate_device[slot] = try allocate(gate_bytes);
        gate_scale_device[slot] = try allocate(gate_scale_bytes);
        try uploadAt(
            stream,
            &gate_device[slot],
            0,
            packed_weights[slot * gate_bytes ..][0..gate_bytes],
        );
        try uploadAt(
            stream,
            &gate_scale_device[slot],
            0,
            scale_bytes[slot * gate_scale_bytes ..][0..gate_scale_bytes],
        );
        weight_bases[slot] = gate_device[slot].pointer;
        scale_bases[slot] = gate_scale_device[slot].pointer;
    }
    try uploadAt(stream, &weight_table, 0, std.mem.sliceAsBytes(weight_bases[0..]));
    try uploadAt(stream, &scale_table, 0, std.mem.sliceAsBytes(scale_bases[0..]));
    try uploadAt(stream, &scale2_table, 0, std.mem.sliceAsBytes(scales_2[0..]));

    var a_frag = try allocateTypedBytes(
        typed.Fp4Pair,
        pack_nvfp4.activationFragmentWords(tokens, hidden_size) * 4,
    );
    defer a_frag.raw.free();
    var a_scale = try allocateTypedBytes(
        typed.Ue4m3,
        pack_nvfp4.activationScaleWords(tokens, hidden_size) * 4,
    );
    defer a_scale.raw.free();
    var gate_up = try allocateElements(f32, @as(u64, tokens) * width);
    defer gate_up.raw.free();
    try launchQuantizeGatheredF32(
        &harness.kernels,
        stream,
        &stream_in,
        &row_index,
        tiles,
        hidden_size,
        &a_frag,
        &a_scale,
        1,
    );
    // The two halves of the `[row][gate | up]` layout, in the engine's order.
    for (0..2) |half| {
        try launchGroupedGemmInPlace(
            &harness.kernels,
            stream,
            &a_frag,
            &a_scale,
            &weight_table,
            &scale_table,
            &scale2_table,
            &tile_expert_buffer,
            &tile_row_base_buffer,
            &tile_live_buffer,
            null,
            &gate_up,
            tiles,
            expert_intermediate,
            hidden_size,
            width,
            @intCast(half * expert_intermediate),
            1,
        );
    }

    // The GEMV's own outputs: one launch per expert over its gathered rows,
    // writing the same halves of the same rows.
    const gemv_kernels = try gemv.Kernels.load();
    defer gemv_kernels.unload();
    var gemv_out = try allocate(@as(u64, tokens) * width * 4);
    defer gemv_out.free();
    for (0..capacity) |slot| {
        const first = @as(u32, @intCast(slot)) * rows_per_expert;
        const row_view = view(&row_index, first * 4, rows_per_expert * 4);
        for (0..2) |half| {
            const offset = (@as(u64, first) * width + half * expert_intermediate) * 4;
            const y_view = view(&gemv_out, offset, gemv_out.bytes - offset);
            try gemv.launchGemvNvfp4F32SplitRows(
                &gemv_kernels,
                stream,
                &gate_device[slot],
                &gate_scale_device[slot],
                scales_2[slot],
                &x_rows.raw,
                row_view,
                &y_view,
                null,
                // The GEMV's stride is counted in `n`-wide rows, not elements:
                // the `[row][gate | up]` layout is two of them.
                width / expert_intermediate,
                expert_intermediate,
                hidden_size,
                rows_per_expert,
            );
        }
    }
    try stream.synchronize();

    const grouped = try allocator.alloc(f32, @as(usize, tokens) * width);
    defer allocator.free(grouped);
    try downloadSlice(stream, grouped, &gate_up.raw);
    const reference = try allocator.alloc(f32, @as(usize, tokens) * width);
    defer allocator.free(reference);
    try downloadSlice(stream, reference, &gemv_out);

    const comparison = compareOutput(grouped, reference);
    reportPrefillAb(
        "gate and up",
        tokens,
        width,
        grouped,
        reference,
        comparison,
        prefill_ab_tolerance,
    );
}

/// Prints and asserts one prefill A/B: two buffers the same operands and the
/// same addresses should reach, with the band the f32 accumulation order
/// allows at that contraction depth.
fn reportPrefillAb(
    stage: []const u8,
    rows: u32,
    columns: u32,
    actual: []const f32,
    expected: []const f32,
    comparison: Comparison,
    tolerance: f64,
) void {
    assert(stage.len > 0);
    assert(actual.len == expected.len);
    assert(actual.len > 0);
    assert(tolerance > 0);

    var distinct: usize = 0;
    var largest: f64 = 0.0;
    for (expected) |value| {
        largest = @max(largest, @abs(@as(f64, value)));
        if (value != expected[0]) {
            distinct += 1;
        }
    }
    std.debug.print(
        "  I-077 A/B {s:<26} {d} rows x {d} columns, identical FP4 " ++
            "activations: err/|ref| = {e:.3} (band {e:.0}), max |ref| = {e:.3}, " ++
            "{d} of {d} outputs distinct\n",
        .{
            stage,
            rows,
            columns,
            comparison.relative(),
            tolerance,
            largest,
            distinct,
            expected.len,
        },
    );
    // Not vacuous: a buffer of zeros agrees with itself, and so does one value
    // repeated to fill it.
    assert(largest > 1e-3);
    assert(distinct > expected.len / 2);
    assert(comparison.relative() < tolerance);
}

// ---------------------------------------------------------------------------
// I-078: the grouped down stage's row write.
//
// The gate/up A/B above holds the gathered quantiser, the tile map, the
// per-expert table and the `[gate | up]` epilogue split to 9.664e-8 against the
// row GEMV. The down stage is the same launches at the **transposed** geometry
// - N = 2,560, K = 640 rather than N = 640, K = 2,560 - with
// `moe_silu_quantize` in place of `moe_quantize_gathered` in front of it and
// `moe_scatter_rows` behind it. This test runs it at the real shape: 32
// gathered rows in two 16-row tiles, two experts with different per-tensor
// scales, a gather that is not the identity, and the scatter onto the combine
// rows.
// ---------------------------------------------------------------------------

/// Gathered rows this test runs: one 32-row block, i.e. two MMA row tiles, per
/// expert - the block the shared weight stage belongs to.
const down_rows_per_expert: u32 = ab_rows;
const down_tokens: u32 = 2 * down_rows_per_expert;

/// Rows of the buffer the scatter writes into: twice the gathered count, with
/// the destinations occupying the upper half in reverse, so neither the base nor
/// the stride can coincide with a source row.
const down_out_rows: u32 = 2 * down_tokens;

/// The down stage contracts 640 elements, so an f32 random walk of its rounding
/// is `sqrt(640) * 2^-24` = 1.5e-6, the gate/up A/B's 3.0e-6 at K = 2,560
/// derived the same way. Both sides multiply bit-identical operands - the
/// activation the engine's own `moe_silu_mul` wrote, quantised by the recipe
/// `quantizeActivationRow` pins to `ref/nvfp4.zig` - so accumulation order is
/// the only thing that separates them.
const down_ab_tolerance: f64 = 1.5e-6;

/// Asserts every gathered row of a product carries one, and prints how many do.
///
/// A row the grouped MMA never writes reads as zeros: the "1 of 32 rows"
/// symptom stated as an assertion rather than folded into a tolerance, because a
/// band on the whole buffer cannot tell 31 lost rows from a noisy operand.
fn expectEveryRowWritten(stage: []const u8, rows: u32, columns: u32, values: []const f32) !void {
    assert(stage.len > 0);
    assert(rows > 0 and columns > 0);
    assert(values.len == @as(usize, rows) * columns);

    var empty: usize = 0;
    var filled: usize = 0;
    for (0..rows) |row| {
        const elements = values[row * columns ..][0..columns];
        var products: usize = 0;
        for (elements) |value| {
            if (value != 0) {
                products += 1;
            }
        }
        if (products == 0) {
            empty += 1;
        } else {
            filled += 1;
        }
    }
    std.debug.print(
        "  I-078 {s:<24} {d} of {d} gathered rows written, {d} left empty\n",
        .{ stage, filled, rows, empty },
    );
    try std.testing.expectEqual(@as(usize, 0), empty);
}

/// Asserts the scatter copied every gathered row to its destination row and
/// moved nothing else.
///
/// The move is a copy, not arithmetic, so the comparison is bit-identical: a
/// rounding difference here would mean the destination row was computed, not
/// copied. Rows no destination names are zero because the caller zeroed the
/// buffer, which is what makes a write past the named rows visible.
fn expectScatter(
    gathered: []const f32,
    scattered: []const f32,
    destinations: []const u32,
    rows: u32,
    columns: u32,
    total_rows: u32,
) !void {
    assert(gathered.len == @as(usize, rows) * columns);
    assert(scattered.len == @as(usize, total_rows) * columns);
    assert(destinations.len == rows);
    assert(total_rows >= rows);

    var moved: usize = 0;
    for (0..rows) |row| {
        const destination = destinations[row];
        try std.testing.expect(destination < total_rows);
        for (gathered[row * columns ..][0..columns], scattered[destination * columns ..][0..columns]) |expected, actual| {
            try std.testing.expectEqual(expected, actual);
        }
        moved += 1;
    }
    for (0..total_rows) |row| {
        var named = false;
        for (destinations) |destination| {
            named = named or destination == row;
        }
        if (named) {
            continue;
        }
        for (scattered[row * columns ..][0..columns]) |value| {
            try std.testing.expectEqual(@as(f32, 0), value);
        }
    }
    std.debug.print(
        "  I-078 {s:<24} {d} of {d} gathered rows copied to their own destination row\n",
        .{ "scatter", moved, rows },
    );
}

/// Byte-for-byte comparison of `gemv_nvfp4_f32_split_grouped_gate_up` against
/// the three launches the routed decode issued for the same operands: a grouped
/// gate launch, a grouped up launch into the `[gate | up]` rows `moe_silu_mul`
/// reads, and that kernel.
///
/// Every group carries a **different** gate matrix, up matrix, activation row
/// and per-tensor scale, so a record that read the up bytes as the gate bytes,
/// or one group's row from another's, would still produce plausible numbers and
/// is caught by the bytes. The epilogue is compared, not recomputed: `silu` is
/// the CUDA libdevice `expf`, so the only oracle for it is the kernel that
/// already spelled it.
fn checkFusedGateUpAgree(
    harness: *Harness,
    gemv_kernels: *const gemv.Kernels,
    n: u32,
    k: u32,
    group_count: u32,
) !void {
    assert(n > 0);
    assert(n % 32 == 0);
    assert(k % 32 == 0);
    assert(group_count > 0);

    const allocator = std.testing.allocator;
    const stream = &harness.stream;
    const groups: usize = group_count;
    const packed_per = @as(usize, n) * (k / 2);
    const scale_per = @as(usize, n) * (k / nvfp4_block);
    // `[group][gate, up]` in one allocation each: two matrices per group.
    const packed_bytes = try allocator.alloc(u8, 2 * groups * packed_per);
    defer allocator.free(packed_bytes);
    const scale_bytes = try allocator.alloc(u8, 2 * groups * scale_per);
    defer allocator.free(scale_bytes);
    const rows = try allocator.alloc(f32, groups * k);
    defer allocator.free(rows);
    const matrix = try allocator.alloc(f32, @as(usize, n) * k);
    defer allocator.free(matrix);

    var gen = Generator.init(0x00f0_5ed1 + n + group_count);
    for (rows) |*value| value.* = gen.signed() * 0.02;
    const scale_2_of = struct {
        fn get(index: usize) f32 {
            return weight_scale2 * (1.0 + 0.25 * @as(f32, @floatFromInt(index)));
        }
    }.get;
    for (0..2 * groups) |slot| {
        const scale_2 = scale_2_of(slot);
        for (0..n) |row| {
            for (matrix[row * k ..][0..k]) |*value| value.* = gen.signed() * 0.02;
            host_quant.quantizeWeightRow(
                matrix[row * k ..][0..k],
                scale_2,
                packed_bytes[slot * packed_per + row * (k / 2) ..][0 .. k / 2],
                scale_bytes[slot * scale_per + row * (k / nvfp4_block) ..][0 .. k / nvfp4_block],
            );
        }
    }

    const weights_device = try allocate(packed_bytes.len);
    defer weights_device.free();
    try uploadAt(stream, &weights_device, 0, packed_bytes);
    const scales_device = try allocate(scale_bytes.len);
    defer scales_device.free();
    try uploadAt(stream, &scales_device, 0, scale_bytes);
    const x_device = try allocate(rows.len * 4);
    defer x_device.free();
    try uploadF32(stream, &x_device, rows);

    // The reference's operands: the `[gate | up]` pair rows `moe_silu_mul`
    // reads, and the activation its output lands in.
    const gate_up = try allocate(@as(u64, groups) * 2 * n * 4);
    defer gate_up.free();
    const reference = try allocate(@as(u64, groups) * n * 4);
    defer reference.free();
    const fused = try allocate(@as(u64, groups) * n * 4);
    defer fused.free();

    const gate_records = try allocator.alloc(gemv.F32Group, groups);
    defer allocator.free(gate_records);
    const up_records = try allocator.alloc(gemv.F32Group, groups);
    defer allocator.free(up_records);
    const pair_records = try allocator.alloc(gemv.F32GroupPair, groups);
    defer allocator.free(pair_records);
    for (0..groups) |group| {
        const gate_slot = 2 * group;
        const up_slot = 2 * group + 1;
        const source = x_device.pointer + @as(u64, group) * k * 4;
        gate_records[group] = .{
            .w_packed = weights_device.pointer + gate_slot * packed_per,
            .w_scales = scales_device.pointer + gate_slot * scale_per,
            .x = source,
            .y = gate_up.pointer + @as(u64, 2 * group) * n * 4,
            .scale_2 = scale_2_of(gate_slot),
            .pad = 0,
        };
        up_records[group] = .{
            .w_packed = weights_device.pointer + up_slot * packed_per,
            .w_scales = scales_device.pointer + up_slot * scale_per,
            .x = source,
            .y = gate_up.pointer + @as(u64, 2 * group + 1) * n * 4,
            .scale_2 = scale_2_of(up_slot),
            .pad = 0,
        };
        pair_records[group] = .{
            .w_packed_gate = weights_device.pointer + gate_slot * packed_per,
            .w_scales_gate = scales_device.pointer + gate_slot * scale_per,
            .w_packed_up = weights_device.pointer + up_slot * packed_per,
            .w_scales_up = scales_device.pointer + up_slot * scale_per,
            .x = source,
            .y = fused.pointer + @as(u64, group) * n * 4,
            .gate_scale_2 = scale_2_of(gate_slot),
            .up_scale_2 = scale_2_of(up_slot),
        };
    }

    const gate_table = try allocate(groups * gemv.f32_group_bytes);
    defer gate_table.free();
    try uploadAt(stream, &gate_table, 0, std.mem.sliceAsBytes(gate_records));
    const up_table = try allocate(groups * gemv.f32_group_bytes);
    defer up_table.free();
    try uploadAt(stream, &up_table, 0, std.mem.sliceAsBytes(up_records));
    const pair_table = try allocate(groups * gemv.f32_group_pair_bytes);
    defer pair_table.free();
    try uploadAt(stream, &pair_table, 0, std.mem.sliceAsBytes(pair_records));
    try std.testing.expectEqual(
        @as(u64, group_count) * gemv.f32_group_pair_bytes,
        pair_records.len * @sizeOf(gemv.F32GroupPair),
    );

    // The reference: gate, up, `moe_silu_mul` - the routed decode's three
    // launches for this pair of projections.
    try gemv.launchGemvNvfp4F32SplitGrouped(
        gemv_kernels,
        stream,
        &gate_table,
        n,
        k,
        group_count,
    );
    try gemv.launchGemvNvfp4F32SplitGrouped(
        gemv_kernels,
        stream,
        &up_table,
        n,
        k,
        group_count,
    );
    try launchSiluMul(
        &harness.kernels,
        stream,
        &gate_up,
        group_count,
        n,
        &reference,
    );
    // The fused launch: both matrices and the epilogue in one.
    try gemv.launchGemvNvfp4F32SplitGroupedGateUp(
        gemv_kernels,
        stream,
        &pair_table,
        n,
        k,
        group_count,
    );
    try stream.synchronize();

    const reference_host = try allocator.alloc(f32, groups * n);
    defer allocator.free(reference_host);
    const fused_host = try allocator.alloc(f32, groups * n);
    defer allocator.free(fused_host);
    try downloadSlice(stream, reference_host, &reference);
    try downloadSlice(stream, fused_host, &fused);

    var magnitude: f32 = 0.0;
    for (fused_host) |value| magnitude = @max(magnitude, @abs(value));
    try std.testing.expect(magnitude > 0.0);
    if (group_count > 1) {
        try std.testing.expect(!std.mem.eql(
            u8,
            std.mem.sliceAsBytes(fused_host[0..n]),
            std.mem.sliceAsBytes(fused_host[n..][0..n]),
        ));
    }
    for (0..groups) |group| {
        const want = std.mem.sliceAsBytes(reference_host[group * n ..][0..n]);
        const got = std.mem.sliceAsBytes(fused_host[group * n ..][0..n]);
        if (!std.mem.eql(u8, want, got)) {
            std.debug.print(
                "  FAIL fused gate/up {d}x{d}: group {d} of {d} differs\n",
                .{ n, k, group, group_count },
            );
            return error.FusedGateUpMismatch;
        }
    }
    std.debug.print(
        "  fused gate/up {d}x{d}: {d} groups byte-identical to gate + up + " ++
            "silu_mul\n",
        .{ n, k, group_count },
    );
}

test "the fused gate/up nvfp4 gemv is bit-identical to the two launches plus moe_silu_mul" {
    var harness = try Harness.open();
    defer harness.close();
    const gemv_kernels = try gemv.Kernels.load();
    defer gemv_kernels.unload();

    try std.testing.expectEqualStrings(
        "gemv_nvfp4_f32_split_grouped_gate_up",
        std.mem.span(gemv_kernels.nvfp4_f32_split_grouped_gate_up.name),
    );
    try std.testing.expect(gemv_kernels.nvfp4_f32_split_grouped_gate_up.handle !=
        gemv_kernels.nvfp4_f32_split_grouped.handle);

    // A routed expert's gate/up shape with the ten experts a decode token
    // selects, the degenerate single group, and two groups straddling a block
    // boundary of the 56-byte record.
    try checkFusedGateUpAgree(&harness, &gemv_kernels, expert_intermediate, hidden_size, 10);
    try checkFusedGateUpAgree(&harness, &gemv_kernels, expert_intermediate, hidden_size, 1);
    try checkFusedGateUpAgree(&harness, &gemv_kernels, expert_intermediate, hidden_size, 3);
}

test "the grouped down stage writes every gathered row" {
    const allocator = std.testing.allocator;
    var harness = try Harness.open();
    defer harness.close();
    const stream = &harness.stream;

    const tiles: u32 = down_tokens / mma_rows;
    const width: u32 = 2 * expert_intermediate;
    const capacity: usize = 2;
    const experts = [_]u32{ 3, 77 };
    // Two experts, two different per-tensor scales: the epilogue reads the
    // expert's own, so a table indexed wrongly changes the product's scale.
    const scales_2 = [_]f32{ weight_scale2, weight_scale2 * 3.0 };
    const gather = blk: {
        var values: [down_tokens]u32 = undefined;
        for (&values, 0..) |*value, index| {
            value.* = @intCast((index * 37 + 11) % down_tokens);
        }
        break :blk values;
    };
    try std.testing.expectEqual(down_tokens, @as(u32, @intCast(gather.len)));

    // Both experts' weights in the checkpoint layout - the bytes the slab tier
    // hands the launches. One `[1,280, 2,560]` matrix per expert carries the
    // gate in rows 0-639 and up in 640-1,279, which is how this test gives the
    // two halves one matrix without a second generation; the down matrix is the
    // checkpoint's `[2,560, 640]`.
    var checkpoint: [capacity]ExpertPacked = undefined;
    var opened: usize = 0;
    defer for (checkpoint[0..opened]) |*quantised| quantised.deinit(allocator);
    while (opened < capacity) : (opened += 1) {
        checkpoint[opened] = try ExpertPacked.init(allocator);
        const values_gate_up = try allocator.alloc(f32, @as(usize, width) * hidden_size);
        defer allocator.free(values_gate_up);
        const values_down = try allocator.alloc(f32, @as(usize, hidden_size) * expert_intermediate);
        defer allocator.free(values_down);
        generateExpert(experts[opened], values_gate_up, values_down);
        checkpoint[opened].fill(values_gate_up, values_down);
    }
    const packed_row_bytes = @as(usize, hidden_size) / 2;
    const packed_row_scales = @as(usize, hidden_size) / nvfp4_block;
    const half_weight_bytes = @as(usize, expert_intermediate) * packed_row_bytes;
    const half_scale_bytes = @as(usize, expert_intermediate) * packed_row_scales;
    try std.testing.expectEqual(2 * half_weight_bytes, checkpoint[0].gate_up.len);

    // The activation rows in the **engine's** dtype: `state.stream_in` is f32,
    // so the grouped quantiser reads f32 (the fixture path's bf16 buffer is the
    // other caller). Getting this wrong is invisible in every per-block
    // quantiser check: they all feed the dtype the kernel declares.
    const scratch_rows = try allocator.alloc(f32, @as(usize, down_tokens) * hidden_size);
    defer allocator.free(scratch_rows);
    var gen = Generator.init(input_seed ^ 0x1_078);
    fillMatrix(&gen, scratch_rows, hidden_size, 1.0);
    var stream_in = try allocateElements(f32, @as(u64, down_tokens) * hidden_size);
    defer stream_in.raw.free();
    try uploadF32(stream, &stream_in.raw, scratch_rows);

    // Three launches read three tables of this batch's per-expert bases: gate,
    // up (640 rows into the same matrix) and down.
    var weight_tables: [3]cuda_context.DeviceBuffer = undefined;
    var scale_tables: [3]cuda_context.DeviceBuffer = undefined;
    defer for (&weight_tables) |*table| table.free();
    defer for (&scale_tables) |*table| table.free();
    var weight_device: [capacity]cuda_context.DeviceBuffer = undefined;
    var weight_scales_device: [capacity]cuda_context.DeviceBuffer = undefined;
    var down_device: [capacity]cuda_context.DeviceBuffer = undefined;
    var down_scale_device: [capacity]cuda_context.DeviceBuffer = undefined;
    defer for (&weight_device) |*buffer| buffer.free();
    defer for (&weight_scales_device) |*buffer| buffer.free();
    defer for (&down_device) |*buffer| buffer.free();
    defer for (&down_scale_device) |*buffer| buffer.free();
    for (&weight_tables, 0..) |*table, stage| {
        table.* = try allocate(capacity * 8);
        scale_tables[stage] = try allocate(capacity * 8);
    }
    for (0..capacity) |slot| {
        weight_device[slot] = try allocate(@as(u64, width) * hidden_size / 2);
        weight_scales_device[slot] = try allocate(@as(u64, width) * hidden_size / nvfp4_block);
        down_device[slot] = try allocate(@as(u64, hidden_size) * expert_intermediate / 2);
        down_scale_device[slot] = try allocate(@as(u64, hidden_size) * expert_intermediate / nvfp4_block);
        try uploadAt(stream, &weight_device[slot], 0, checkpoint[slot].gate_up);
        try uploadAt(stream, &weight_scales_device[slot], 0, checkpoint[slot].scales_gate_up);
        try uploadAt(stream, &down_device[slot], 0, checkpoint[slot].down);
        try uploadAt(stream, &down_scale_device[slot], 0, checkpoint[slot].scales_down);
    }
    var scale2_table = try allocate(capacity * 4);
    defer scale2_table.free();
    try uploadAt(stream, &scale2_table, 0, std.mem.sliceAsBytes(scales_2[0..]));

    // The schedule: the gathered row index, two row tiles (one per expert, both
    // fully live), and each stage's table of per-expert bases.
    var row_index = try allocate(@as(u64, down_tokens) * 4);
    defer row_index.free();
    try uploadAt(stream, &row_index, 0, std.mem.sliceAsBytes(gather[0..]));
    const tile_expert = [_]u32{ 0, 0, 1, 1 };
    const tile_row_base = [_]u32{ 0, mma_rows, down_rows_per_expert, down_rows_per_expert + mma_rows };
    const tile_live = [_]u32{ mma_rows, mma_rows, mma_rows, mma_rows };
    var tile_expert_buffer = try allocate(tiles * 4);
    defer tile_expert_buffer.free();
    var tile_row_base_buffer = try allocate(tiles * 4);
    defer tile_row_base_buffer.free();
    var tile_live_buffer = try allocate(tiles * 4);
    defer tile_live_buffer.free();
    try uploadAt(stream, &tile_expert_buffer, 0, std.mem.sliceAsBytes(tile_expert[0..]));
    try uploadAt(stream, &tile_row_base_buffer, 0, std.mem.sliceAsBytes(tile_row_base[0..]));
    try uploadAt(stream, &tile_live_buffer, 0, std.mem.sliceAsBytes(tile_live[0..]));
    var weight_bases: [capacity]u64 = undefined;
    var scale_bases: [capacity]u64 = undefined;
    for (0..capacity) |slot| {
        // Gate is rows 0-639 of the matrix, up rows 640-1,279.
        weight_bases[slot] = weight_device[slot].pointer;
        scale_bases[slot] = weight_scales_device[slot].pointer;
    }
    try uploadAt(stream, &weight_tables[0], 0, std.mem.sliceAsBytes(weight_bases[0..]));
    try uploadAt(stream, &scale_tables[0], 0, std.mem.sliceAsBytes(scale_bases[0..]));
    for (0..capacity) |slot| {
        weight_bases[slot] = weight_device[slot].pointer + half_weight_bytes;
        scale_bases[slot] = weight_scales_device[slot].pointer + half_scale_bytes;
    }
    try uploadAt(stream, &weight_tables[1], 0, std.mem.sliceAsBytes(weight_bases[0..]));
    try uploadAt(stream, &scale_tables[1], 0, std.mem.sliceAsBytes(scale_bases[0..]));
    for (0..capacity) |slot| {
        weight_bases[slot] = down_device[slot].pointer;
        scale_bases[slot] = down_scale_device[slot].pointer;
    }
    try uploadAt(stream, &weight_tables[2], 0, std.mem.sliceAsBytes(weight_bases[0..]));
    try uploadAt(stream, &scale_tables[2], 0, std.mem.sliceAsBytes(scale_bases[0..]));

    // The gate/up stage, exactly as the engine runs it: one gathered
    // quantisation, then the two halves of the `[row][gate | up]` layout.
    var a_frag = try allocateTypedBytes(
        typed.Fp4Pair,
        pack_nvfp4.activationFragmentWords(down_tokens, hidden_size) * 4,
    );
    defer a_frag.raw.free();
    var a_scale = try allocateTypedBytes(
        typed.Ue4m3,
        pack_nvfp4.activationScaleWords(down_tokens, hidden_size) * 4,
    );
    defer a_scale.raw.free();
    var gate_up = try allocateElements(f32, @as(u64, down_tokens) * width);
    defer gate_up.raw.free();
    try launchQuantizeGatheredF32(
        &harness.kernels,
        stream,
        &stream_in,
        &row_index,
        tiles,
        hidden_size,
        &a_frag,
        &a_scale,
        1,
    );
    for (0..2) |half| {
        try launchGroupedGemmInPlace(
            &harness.kernels,
            stream,
            &a_frag,
            &a_scale,
            &weight_tables[half],
            &scale_tables[half],
            &scale2_table,
            &tile_expert_buffer,
            &tile_row_base_buffer,
            &tile_live_buffer,
            null,
            &gate_up,
            tiles,
            expert_intermediate,
            hidden_size,
            width,
            @intCast(half * expert_intermediate),
            1,
        );
    }

    // The down stage's operand, computed on the device so the host reads the
    // kernel's own `silu` rather than a second implementation of it: the row
    // GEMV below must be handed the same values `moe_silu_quantize` quantises.
    var act = try allocate(@as(u64, down_tokens) * expert_intermediate * 4);
    defer act.free();
    try launchSiluMul(
        &harness.kernels,
        stream,
        &gate_up.raw,
        down_tokens,
        expert_intermediate,
        &act,
    );
    const act_f32 = try allocator.alloc(f32, @as(usize, down_tokens) * expert_intermediate);
    defer allocator.free(act_f32);
    try downloadSlice(stream, act_f32, &act);
    var packed_row: [expert_intermediate / 2]u8 = undefined;
    var row_scales: [expert_intermediate / nvfp4_block]u8 = undefined;
    for (0..down_tokens) |row| {
        quantizeActivationRow(act_f32[row * expert_intermediate ..][0..expert_intermediate], packed_row[0..], row_scales[0..]);
    }
    var x_rows = try allocateElements(f32, @as(u64, down_tokens) * expert_intermediate);
    defer x_rows.raw.free();
    try uploadF32(stream, &x_rows.raw, act_f32);

    // The down stage: silu(gate) * up quantised into fragments, the grouped MMA
    // over N = 2,560 / K = 640, then the move onto the combine rows.
    var down_frag = try allocateTypedBytes(
        typed.Fp4Pair,
        pack_nvfp4.activationFragmentWords(down_tokens, expert_intermediate) * 4,
    );
    defer down_frag.raw.free();
    var down_frag_scale = try allocateTypedBytes(
        typed.Ue4m3,
        pack_nvfp4.activationScaleWords(down_tokens, expert_intermediate) * 4,
    );
    defer down_frag_scale.raw.free();
    var down_out = try allocateElements(f32, @as(u64, down_tokens) * hidden_size);
    defer down_out.raw.free();
    try launchSiluQuantize(
        &harness.kernels,
        stream,
        &gate_up,
        &row_index,
        tiles,
        expert_intermediate,
        &down_frag,
        &down_frag_scale,
        1,
    );
    try launchGroupedGemmInPlace(
        &harness.kernels,
        stream,
        &down_frag,
        &down_frag_scale,
        &weight_tables[2],
        &scale_tables[2],
        &scale2_table,
        &tile_expert_buffer,
        &tile_row_base_buffer,
        &tile_live_buffer,
        null,
        &down_out,
        tiles,
        hidden_size,
        expert_intermediate,
        hidden_size,
        0,
        1,
    );

    // The scatter's destinations: gathered row `r` belongs at row
    // `down_tokens + (down_tokens - 1 - r)` of a twice-as-tall buffer. The
    // engine's own value is `combine_row * tokens + token`; what matters here is
    // that no destination is its own source row.
    var destinations: [down_tokens]u32 = undefined;
    for (&destinations, 0..) |*destination, row| {
        destination.* = down_tokens + (down_tokens - 1 - @as(u32, @intCast(row)));
    }
    var destination_rows = try allocate(@as(u64, down_tokens) * 4);
    defer destination_rows.free();
    try uploadAt(stream, &destination_rows, 0, std.mem.sliceAsBytes(destinations[0..]));
    var scattered = try allocateElements(f32, @as(u64, down_out_rows) * hidden_size);
    defer scattered.raw.free();
    // The rows no destination names are expected to stay zero, so the buffer is
    // zeroed: that is the assertion's baseline, not a mask for a missing write
    // (every destination row is compared bit for bit against its source).
    const zeros = try allocator.alloc(f32, @as(usize, down_out_rows) * hidden_size);
    defer allocator.free(zeros);
    @memset(zeros, 0);
    try uploadF32(stream, &scattered.raw, zeros);
    try launchScatterRows(
        &harness.kernels,
        stream,
        &down_out,
        &destination_rows,
        down_tokens,
        hidden_size,
        &scattered,
    );

    // The row GEMV over the same weight bytes and the same operand values, one
    // launch per expert over its gathered rows: gathered order, like the MMA.
    const gemv_kernels = try gemv.Kernels.load();
    defer gemv_kernels.unload();
    var reference_down = try allocate(@as(u64, down_tokens) * hidden_size * 4);
    defer reference_down.free();
    // `x_rows` already holds the gathered rows in gathered order, which is the
    // order the MMA's own rows are in: the GEMV's row list is therefore the
    // identity over the 16 rows each launch serves, not the gather the
    // gate/up stage's operand is read through.
    var ordered: [down_tokens]u32 = undefined;
    for (&ordered, 0..) |*value, index| {
        value.* = @intCast(index);
    }
    var sequence = try allocate(@as(u64, down_tokens) * 4);
    defer sequence.free();
    try uploadAt(stream, &sequence, 0, std.mem.sliceAsBytes(ordered[0..]));
    for (0..capacity) |slot| {
        const first = @as(u32, @intCast(slot)) * ab_rows;
        const offset = @as(u64, first) * hidden_size * 4;
        const row_view = view(&sequence, first * 4, ab_rows * 4);
        const y_view = view(&reference_down, offset, reference_down.bytes - offset);
        try gemv.launchGemvNvfp4F32SplitRows(
            &gemv_kernels,
            stream,
            &down_device[slot],
            &down_scale_device[slot],
            scales_2[slot],
            &x_rows.raw,
            row_view,
            &y_view,
            null,
            1,
            hidden_size,
            expert_intermediate,
            ab_rows,
        );
    }
    try stream.synchronize();

    const grouped_down = try allocator.alloc(f32, @as(usize, down_tokens) * hidden_size);
    defer allocator.free(grouped_down);
    try downloadSlice(stream, grouped_down, &down_out.raw);
    const reference = try allocator.alloc(f32, @as(usize, down_tokens) * hidden_size);
    defer allocator.free(reference);
    try downloadSlice(stream, reference, &reference_down);
    const scattered_host = try allocator.alloc(f32, @as(usize, down_out_rows) * hidden_size);
    defer allocator.free(scattered_host);
    try downloadSlice(stream, scattered_host, &scattered.raw);

    try expectEveryRowWritten("grouped down", down_tokens, hidden_size, grouped_down);
    try expectEveryRowWritten("row GEMV", down_tokens, hidden_size, reference);
    reportPrefillAb(
        "down vs row GEMV",
        down_tokens,
        hidden_size,
        grouped_down,
        reference,
        compareOutput(grouped_down, reference),
        down_ab_tolerance,
    );
    try expectScatter(
        grouped_down,
        scattered_host,
        destinations[0..],
        down_tokens,
        hidden_size,
        down_out_rows,
    );

    // The epilogue's row map **is** the scatter, and this is where that claim
    // stops being a comment: the same down product launched again with the
    // schedule's destination rows must land, byte for byte, where the scatter
    // launch moved it. A destination row the map does not name must still be
    // zero, exactly as `expectScatter` requires of the two-launch form, so a
    // row the route dropped cannot be written by the fused path either.
    var routed = try allocateElements(f32, @as(u64, down_out_rows) * hidden_size);
    defer routed.raw.free();
    try uploadF32(stream, &routed.raw, zeros);
    try launchGroupedGemmInPlace(
        &harness.kernels,
        stream,
        &down_frag,
        &down_frag_scale,
        &weight_tables[2],
        &scale_tables[2],
        &scale2_table,
        &tile_expert_buffer,
        &tile_row_base_buffer,
        &tile_live_buffer,
        &destination_rows,
        &routed,
        tiles,
        hidden_size,
        expert_intermediate,
        hidden_size,
        0,
        1,
    );
    const routed_host = try allocator.alloc(f32, @as(usize, down_out_rows) * hidden_size);
    defer allocator.free(routed_host);
    try downloadSlice(stream, routed_host, &routed.raw);
    var differing: usize = 0;
    for (routed_host, scattered_host) |fused, moved| {
        if (!std.mem.eql(u8, std.mem.asBytes(&fused), std.mem.asBytes(&moved))) {
            differing += 1;
        }
    }
    std.debug.print(
        "  I-078 {s:<24} {d} of {d} product words differ from the scatter it replaces\n",
        .{ "down row map", differing, routed_host.len },
    );
    try std.testing.expectEqual(@as(usize, 0), differing);
}

// ---------------------------------------------------------------------------
// I-097 item 2: one layer on one rank, with only its own expert shard.
//
// The expert-parallel deployment's claim is that holding **one rank's 128
// consecutive experts** and multiplying only those reproduces the single-rank
// block. That is a property of the arithmetic, not of the scheduler: a token's
// product depends on its own expert's weights and its own activation, and on
// nothing about which other experts the device happens to hold. So it is
// checked as a comparison between two stages - the shard's 128 experts and all
// 512 - fed the same input, the same gate and the same quantiser.
//
// **The route is constructed into the shard, not hoped for.** With a random
// 512-expert gate a ten-expert route landing entirely inside 128 experts has
// probability (1/4)^10 ~ 1e-6, so `random` routing would make this test vacuous
// in the other direction: it would never exercise an in-shard route at all. The
// gate's rows outside the shard are scaled by 1/100, so both stages select the
// same ten in-shard experts over their own full row counts, and the comparison
// is about the products rather than about the router's luck.
// ---------------------------------------------------------------------------

/// Ranks the design's expert-parallel deployment spans.
const ep_rank_count: u32 = 4;

/// One rank's expert shard: 128 consecutive experts, the design's EP=4 split
/// and the same `experts_total / 4` as `mem/placement.zig`'s
/// `experts_per_rank`. It is spelled here rather than imported because
/// `mem/placement.zig` imports this file for the MMA's shape and the kernel
/// layer must not import it back.
const ep_shard_experts: u32 = experts_total / ep_rank_count;

comptime {
    assert(experts_total % ep_rank_count == 0);
}

/// One stage and everything the comparison needs to read back out of it: the
/// route it selected, the block's output, and the host weights it uploaded.
const EpStage = struct {
    stage: Stage,
    weights: ExpertWeights,
    indices: []u32,
    router_weights: []f32,
    counts: []u32,
    offsets: []u32,
    hosts: ?[]HostExpert = null,
    out: []f32,
    tokens: u32,

    /// Builds one stage over `experts` experts, uploads `gate`'s rows and the
    /// shared expert, and routes `tokens` tokens through it.
    fn open(
        allocator: std.mem.Allocator,
        harness: *Harness,
        tokens: u32,
        experts: u32,
        gate: []const f32,
        fixture: *const Fixture,
    ) !EpStage {
        assert(experts > 0 and experts <= experts_total);
        assert(gate.len == @as(usize, experts) * hidden_size);
        assert(tokens > 0);

        const stream = &harness.stream;
        var result: EpStage = .{
            .stage = try Stage.init(tokens, experts, top_k_total),
            .weights = try ExpertWeights.init(experts),
            .indices = try allocator.alloc(u32, @as(usize, tokens) * top_k_total),
            .router_weights = try allocator.alloc(f32, @as(usize, tokens) * top_k_total),
            .counts = try allocator.alloc(u32, experts),
            .offsets = try allocator.alloc(u32, experts + 1),
            .out = try allocator.alloc(f32, @as(usize, tokens) * hidden_size),
            .tokens = tokens,
        };
        try uploadBf16(allocator, stream, &result.stage.gate, gate);
        try uploadBf16(allocator, stream, &result.stage.shared_gate_up, fixture.shared.gate_up);
        try uploadBf16(allocator, stream, &result.stage.shared_down, fixture.shared.down);
        try uploadF32(stream, &result.stage.shared_gate_logit, fixture.shared.gate_logit);
        try uploadAt(stream, &result.stage.x.raw, 0, std.mem.sliceAsBytes(fixture.x_bf16));

        try result.stage.runDispatch(&harness.kernels, stream, tokens);
        try downloadSlice(stream, result.indices, &result.stage.indices);
        try downloadSlice(stream, result.router_weights, &result.stage.router_weights);
        try downloadSlice(stream, result.counts, &result.stage.expert_counts);
        try downloadSlice(stream, result.offsets, &result.stage.expert_offsets);
        return result;
    }

    fn close(stage: *EpStage, allocator: std.mem.Allocator) void {
        assert(stage.tokens > 0);
        assert(stage.out.len == @as(usize, stage.tokens) * hidden_size);

        if (stage.hosts) |hosts| releaseExperts(allocator, hosts);
        allocator.free(stage.out);
        allocator.free(stage.offsets);
        allocator.free(stage.counts);
        allocator.free(stage.router_weights);
        allocator.free(stage.indices);
        stage.weights.deinit();
        stage.stage.deinit();
    }

    /// Makes the experts this stage's route selected resident, so a later
    /// `block` can multiply them.
    fn prepare(stage: *EpStage, allocator: std.mem.Allocator, harness: *Harness) !void {
        const stream = &harness.stream;
        // Fixed arrays rather than allocations: at most `experts_total` ids can
        // be selected, so the route's distinct set needs no heap at all.
        var seen = [_]bool{false} ** experts_total;
        var selected = [_]u32{undefined} ** experts_total;
        var selected_len: usize = 0;
        for (stage.indices) |expert| {
            assert(expert < stage.counts.len);
            if (!seen[expert]) {
                seen[expert] = true;
                selected[selected_len] = expert;
                selected_len += 1;
            }
        }
        // Non-vacuity: the route the product comparison runs over is non-empty.
        std.debug.assert(selected_len > 0);
        stage.hosts = try prepareExperts(
            allocator,
            stream,
            &stage.weights,
            selected[0..selected_len],
            stage.counts,
            stage.offsets,
        );
    }

    /// Runs the block's products and its epilogue over the route this stage
    /// already selected, leaving its output in `out`.
    ///
    /// `combine_weights`, when given, replaces the router weights the combine
    /// adds with: the expert-parallel deployment runs **one** router over the
    /// whole 512-expert gate on every rank (it is a replicated tensor), so every
    /// rank combines with the same ten weights, bit for bit. Passing the full
    /// stage's weights is that deployment; passing null is this stage's own
    /// 128-row router, which is the comparison that shows what the row count
    /// alone does to the arithmetic.
    fn block(
        stage: *EpStage,
        harness: *Harness,
        combine_weights: ?[]const f32,
    ) !void {
        assert(stage.hosts != null);
        assert(stage.tokens > 0);

        const stream = &harness.stream;
        try stage.stage.runRouted(
            &harness.kernels,
            stream,
            &stage.weights,
            stage.tokens,
        );
        if (combine_weights) |weights| {
            try std.testing.expectEqual(stage.router_weights.len, weights.len);
            try uploadF32(stream, &stage.stage.router_weights, weights);
        }
        try stage.stage.runShared(&harness.kernels, stream, stage.tokens, .tensor_core);
        try stage.stage.runCombine(&harness.kernels, stream, stage.tokens);
        try downloadSlice(stream, stage.out, &stage.stage.out);
    }
};

test "one layer on one rank with only its own 128 experts matches the single-rank block" {
    const allocator = std.testing.allocator;
    var harness = try Harness.open();
    defer harness.close();

    const tokens: u32 = 4;
    var fixture = try Fixture.init(allocator, tokens, input_seed);
    defer fixture.deinit(allocator);
    // The construction described above the test: the shard's 128 gate rows stay
    // as they are and every row outside it is 100x smaller, so both stages
    // select the same ten experts - all of them rank 0's - over their own full
    // row counts.
    for (fixture.gate[@as(usize, ep_shard_experts) * hidden_size ..]) |*value| {
        value.* *= 0.01;
    }
    roundToBf16(fixture.gate);

    // The single rank, holding every expert: the block the shard must match.
    var full = try EpStage.open(
        allocator,
        &harness,
        tokens,
        experts_total,
        fixture.gate[0..],
        &fixture,
    );
    defer full.close(allocator);
    try full.prepare(allocator, &harness);
    try full.block(&harness, null);

    // Rank 0, holding only its own 128: the same gate rows, the same experts
    // (ids 0..127, whose weights are seeded by expert id), the same input.
    var shard = try EpStage.open(
        allocator,
        &harness,
        tokens,
        ep_shard_experts,
        fixture.gate[0 .. @as(usize, ep_shard_experts) * hidden_size],
        &fixture,
    );
    defer shard.close(allocator);
    try shard.prepare(allocator, &harness);

    // (a) The shard combining with **its own** 128-row router's weights. The
    // selection is one decision (below) and only the ten weights move, because
    // the logits' 2,560-term f32 accumulation is tiled by row count and not by
    // k order: the same dot products, summed in a different-numbered tile grid.
    try shard.block(&harness, shard.router_weights);
    const own = compareBlocks(full.out, shard.out);

    // The route is one decision on both sides, or the comparison below is
    // against a different set of experts and proves nothing.
    try std.testing.expectEqualSlices(u32, full.indices, shard.indices);
    std.debug.assert(full.indices.len == shard.indices.len);
    var in_shard: usize = 0;
    for (full.indices) |expert| {
        if (expert < ep_shard_experts) in_shard += 1;
    }
    try std.testing.expectEqual(full.indices.len, in_shard);

    const weight_gap = compareBlocks(full.router_weights, shard.router_weights);

    // (b) The shard combining with the weights the deployment's replicated
    // router gives every rank: one 512-row router, so every rank holds the same
    // ten weights. Here the products must be **bit-identical**, because nothing
    // in a token's product depends on which other experts the rank holds.
    try shard.block(&harness, full.router_weights);
    const replicated = compareBlocks(full.out, shard.out);

    std.debug.print(
        "EP one layer: {d} tokens, {d} experts resident on the rank that owns " ++
            "{d} of {d} - route identical; own 128-row router: {d} of {d} " ++
            "weights differ by <= {e:.3}, {d} of {d} products differ, " ++
            "relative {e:.3}; replicated router: {d} of {d} products differ\n",
        .{
            tokens,
            shard.hosts.?.len,
            ep_shard_experts,
            experts_total,
            weight_gap.differing,
            full.router_weights.len,
            weight_gap.max_abs,
            own.differing,
            full.out.len,
            own.relative(),
            replicated.differing,
            full.out.len,
        },
    );

    // The gate: with the router weights the deployment actually has, the
    // expert-parallel decomposition is bit-identical, and that is what the
    // comparison is stated against. The own-router column is reported, not
    // gated: it is a fact about one kernel's tiling, and it is one f32 ulp of a
    // weight whose magnitude is <= 1 (max|d| 1.5e-8 is 0.25 ulp), so it cannot
    // be a wrong answer.
    try std.testing.expectEqual(@as(usize, 0), replicated.differing);
    try std.testing.expect(replicated.max_reference > 0.0);
    // Non-vacuity for the reported column: the difference that is reported is a
    // real, non-zero f32 quantity and not an artefact of comparing zeros.
    try std.testing.expect(own.differing > 0);
    try std.testing.expect(weight_gap.max_abs <= one_ulp_f32);
    try std.testing.expect(own.relative() <= ep_block_relative);
}

/// One f32 ulp at 1.0: 2^-23. The largest gap a router weight can carry from
/// the same dot product summed in a different tile grid.
const one_ulp_f32: f64 = 1.0 / 8_388_608.0;

/// Band on the reported own-router comparison: the products sum ten terms whose
/// weights differ by at most one ulp, so the output's relative move is bounded
/// by that ulp composed over the sum. 1e-6 is 8.4 ulp, and it is ~2,000x
/// tighter than the W4A4 block's own 2e-2 gate.
const ep_block_relative: f64 = 1e-6;

/// How two blocks differ: the count of differing f32 bit patterns, the largest
/// absolute gap, and the largest magnitude compared against.
const BlockGap = struct {
    differing: usize,
    max_abs: f64,
    max_reference: f64,

    fn relative(gap: BlockGap) f64 {
        assert(gap.max_reference >= 0.0);
        if (gap.max_reference > 0.0) {
            return gap.max_abs / gap.max_reference;
        } else {
            return std.math.inf(f64);
        }
    }
};

fn compareBlocks(expected: []const f32, actual: []const f32) BlockGap {
    assert(expected.len == actual.len);
    assert(expected.len > 0);

    var gap = BlockGap{ .differing = 0, .max_abs = 0.0, .max_reference = 0.0 };
    for (expected, actual) |reference, value| {
        if (@as(u32, @bitCast(reference)) != @as(u32, @bitCast(value))) {
            gap.differing += 1;
        }
        const distance = @abs(@as(f64, reference) - @as(f64, value));
        if (distance > gap.max_abs) gap.max_abs = distance;
        if (@abs(@as(f64, reference)) > gap.max_reference) {
            gap.max_reference = @abs(@as(f64, reference));
        }
    }
    return gap;
}

// ---------------------------------------------------------------------------
// The two-term FP4 activation split (`INFERNO_EXPERT_MMA=fp4x2`).
//
// Byte-identity is unavailable for this arm: it changes the activation
// arithmetic on purpose. Its gate is therefore a **measurement** of that
// arithmetic through the shipped quantisers and the fragment layout the MMA
// reads - one term against two, on the operand bytes a real forward produces.
// A residual written into the wrong tile, or a scale word read against the wrong
// sub-block, shows up as a second term that does not reduce the reconstruction
// error; a second term that merely repeats the first shows up as a ratio of one.
//
// The operand bytes come from the engine itself: `INFERNO_MOE_ACT_DUMP=<dir>` on
// a loaded run writes `<dir>/stream-in.f32` (32 rows x 2,560 f32, the gate/up
// operand) and `<dir>/gate-up.f32` (32 rows x 1,280 f32, the down stage's
// `[gate | up]` pairs). This test reads `INFERNO_MOE_ACT_FIXTURE=<dir>` and skips
// when it is unset - the contract `ref/tests.zig`'s `INFERNO_GEMM_FIXTURE`
// already uses for a checkpoint capture too large to commit.
// ---------------------------------------------------------------------------

/// Rows a capture carries, and the rows this test quantises: two MMA row tiles
/// of gathered activation.
const act_terms_rows: u32 = 32;

/// The 4-bit quantiser's own floor: a 16-value block rounded onto E2M1's grid
/// (`0, 0.5, 1, 1.5, 2, 3, 4, 6`) cannot round-trip better than a few per cent
/// RMS, and I-078 measured ~9-10 % on synthetic blocks. The band below is loose
/// on purpose - it separates "the first term quantised the operand" from "the
/// decode is wrong", and the second term is where the claim is.
const terms_single_floor: f64 = 0.01;

// One lane's scale word carries one byte per 16-value sub-block of a 64-value
// K window and its four fragment words hold the same codes: the packing
// `write_fragment` writes and the MMA's `4X` scale operand reads.
comptime {
    assert(nvfp4_k / nvfp4_block == pack_nvfp4.a_words_per_lane);
    assert(nvfp4_k / nvfp4_block * pack_nvfp4.a_scale_words_per_tile /
        pack_nvfp4.warp_size == pack_nvfp4.a_words_per_lane);
}

/// What one operand's reconstruction error is, in absolute and relative terms.
const TermError = struct {
    max_abs: f64,
    rms: f64,
    relative: f64,
};

fn termError(original: []const f32, decoded: []const f32) TermError {
    assert(original.len == decoded.len);
    assert(original.len > 0);

    var max_abs: f64 = 0.0;
    var squared_error: f64 = 0.0;
    var squared_signal: f64 = 0.0;
    for (original, decoded) |reference, value| {
        const gap = @abs(@as(f64, reference) - @as(f64, value));
        if (gap > max_abs) max_abs = gap;
        squared_error += gap * gap;
        squared_signal += @as(f64, reference) * @as(f64, reference);
    }
    const count: f64 = @floatFromInt(original.len);
    const rms = @sqrt(squared_error / count);
    const signal = @sqrt(squared_signal / count);
    return .{
        .max_abs = max_abs,
        .rms = rms,
        .relative = if (signal > 0.0) rms / signal else std.math.inf(f64),
    };
}

/// One E2M1 code's magnitude, read back from `e2m1_encode`'s grid: codes 0..7
/// are 0, 0.5, 1, 1.5, 2, 3, 4, 6.
fn e2m1Magnitude(code: usize) f32 {
    const magnitude = code & 7;
    if (magnitude < 2) {
        return 0.5 * @as(f32, @floatFromInt(magnitude));
    }
    const base: f32 = if ((magnitude & 1) != 0) 1.5 else 1.0;
    return std.math.ldexp(base, @as(i32, @intCast((magnitude >> 1) - 1)));
}

/// `e4m3_decode`'s rule, host side: one sub-block's scale byte.
fn e4m3Decode(bits: u32) f32 {
    const sign = (bits >> 7) & 1;
    const exponent = (bits >> 3) & 0xf;
    const mantissa = bits & 7;
    const magnitude = if (exponent == 0)
        std.math.ldexp(@as(f32, @floatFromInt(mantissa)), -9)
    else
        std.math.ldexp(
            1.0 + @as(f32, @floatFromInt(mantissa)) / 8.0,
            @as(i32, @intCast(exponent)) - 7,
        );
    return if (sign != 0) -magnitude else magnitude;
}

/// Decodes `terms` fragment planes of a `[tiles * 16][k_cols]` operand back to
/// f32, mirroring `write_fragment` and the k loop's `terms * k_tile + t` read.
/// The terms **add**: two 4-bit planes multiplied by the same weight tile into
/// one accumulator are one operand of ~8 bits, not two operands of 4.
fn decodeActivation(
    out: []f32,
    frag: []const u32,
    scales: []const u32,
    tiles: usize,
    k_cols: usize,
    terms: usize,
) void {
    assert(terms == 1 or terms == 2);
    assert(k_cols % nvfp4_k == 0);
    assert(out.len == tiles * mma_rows * k_cols);

    const k_window: usize = nvfp4_k;
    const sub_block: usize = nvfp4_block;
    const warp: usize = pack_nvfp4.warp_size;
    const a_words: usize = pack_nvfp4.a_words_per_lane;
    const row_tile: usize = mma_rows;
    const blocks = k_window / sub_block;
    const k_tiles = k_cols / k_window;
    @memset(out, 0.0);
    for (0..tiles) |tile| {
        for (0..k_tiles) |k_tile| {
            for (0..row_tile) |row| {
                for (0..blocks) |k_block| {
                    // `write_fragment`'s two indices: one scale byte per
                    // (row, sub-block), and the fragment word pair its 16 codes.
                    const lane_scale = 4 * (row % 8) + (row / 8);
                    const lane_low = 4 * (row % 8) + 2 * (k_block % 2);
                    const reg = (k_block / 2) * 2 + (row / 8);
                    const column = k_tile * k_window + k_block * sub_block;
                    const line = tile * row_tile + row;
                    for (0..terms) |term| {
                        const plane = (tile * k_tiles + k_tile) * terms + term;
                        const scale_word = scales[plane * warp + lane_scale];
                        const stored = e4m3Decode(
                            (scale_word >> @as(u5, @intCast(8 * k_block))) & 0xff,
                        );
                        const base = plane * warp * a_words;
                        const low = frag[base + lane_low * a_words + reg];
                        const high = frag[base + (lane_low + 1) * a_words + reg];
                        for (0..sub_block) |j| {
                            const packed_word = if (j < 8) low else high;
                            const code = (packed_word >>
                                @as(u5, @intCast(4 * (j % 8)))) & 0xf;
                            const rounded = e2m1Magnitude(code) * stored;
                            const value = if ((code & 8) != 0) -rounded else rounded;
                            out[line * k_cols + column + j] += value;
                        }
                    }
                }
            }
        }
    }
}

/// Which of the two routed quantisers an operand goes through.
const TermsOperand = enum {
    /// `moe_quantize_gathered_f32`: the gate and up stages' shared input, read
    /// straight from `stream_in`.
    gate_up_input,
    /// `moe_silu_quantize`: the down stage's input, `silu(gate) * up` of the
    /// `[gate | up]` row.
    down_input,
};

/// `silu` as `moe.cu` computes it, for the down stage's reference operand.
fn siluHost(value: f32) f32 {
    return value / (1.0 + @exp(-value));
}

/// Quantises `source` with `terms` activation terms through the shipped
/// quantiser, decodes the fragment image back to f32 and measures the error
/// against the operand the kernel read.
fn measureActivationTerms(
    allocator: std.mem.Allocator,
    harness: *Harness,
    which: TermsOperand,
    source: []const f32,
    rows: u32,
    k_cols: u32,
    terms: u32,
) !TermError {
    assert(terms == 1 or terms == 2);
    assert(rows > 0 and rows % mma_rows == 0);
    assert(k_cols > 0 and k_cols % nvfp4_k == 0);

    const width: usize = switch (which) {
        .gate_up_input => k_cols,
        .down_input => 2 * @as(usize, k_cols),
    };
    assert(source.len == @as(usize, rows) * width);
    const tiles = rows / mma_rows;
    const stream = &harness.stream;

    var input = try allocateElements(f32, source.len);
    defer input.raw.free();
    try uploadF32(stream, &input.raw, source);
    var row_index = try allocate(@as(u64, rows) * @sizeOf(u32));
    defer row_index.free();
    var identity: [act_terms_rows]u32 = undefined;
    assert(rows <= identity.len);
    for (identity[0..rows], 0..) |*slot, index| slot.* = @intCast(index);
    try uploadAt(
        stream,
        &row_index,
        0,
        std.mem.sliceAsBytes(identity[0..rows]),
    );

    const frag_words = pack_nvfp4.activationFragmentWords(rows, k_cols);
    const scale_words = pack_nvfp4.activationScaleWords(rows, k_cols);
    const planes: u64 = terms;
    var frag = try allocateTypedBytes(
        typed.Fp4Pair,
        frag_words * @sizeOf(u32) * planes,
    );
    defer frag.raw.free();
    var scales = try allocateTypedBytes(
        typed.Ue4m3,
        scale_words * @sizeOf(u32) * planes,
    );
    defer scales.raw.free();

    switch (which) {
        .gate_up_input => try launchQuantizeGatheredF32(
            &harness.kernels,
            stream,
            &input,
            &row_index,
            tiles,
            k_cols,
            &frag,
            &scales,
            terms,
        ),
        .down_input => try launchSiluQuantize(
            &harness.kernels,
            stream,
            &input,
            &row_index,
            tiles,
            k_cols,
            &frag,
            &scales,
            terms,
        ),
    }

    const host_frag = try allocator.alloc(u32, @intCast(frag_words * planes));
    defer allocator.free(host_frag);
    try downloadSlice(stream, host_frag, &frag.raw);
    const host_scales = try allocator.alloc(u32, @intCast(scale_words * planes));
    defer allocator.free(host_scales);
    try downloadSlice(stream, host_scales, &scales.raw);

    const decoded = try allocator.alloc(f32, @as(usize, rows) * k_cols);
    defer allocator.free(decoded);
    decodeActivation(
        decoded,
        host_frag,
        host_scales,
        tiles,
        k_cols,
        terms,
    );

    const reference = try allocator.alloc(f32, decoded.len);
    defer allocator.free(reference);
    switch (which) {
        .gate_up_input => @memcpy(reference, source[0..decoded.len]),
        // The down stage's operand, computed the way `moe_silu_quantize` reads
        // it: element `j` of the product is `silu(gate[j]) * up[j]`.
        .down_input => for (0..rows) |row| {
            for (0..k_cols) |column| {
                const at = @as(usize, row) * width + column;
                reference[@as(usize, row) * k_cols + column] =
                    siluHost(source[at]) * source[at + k_cols];
            }
        },
    }
    return termError(reference, decoded);
}

/// Reads `count` f32 from `<directory>/<name>`.
fn readActFixture(
    allocator: std.mem.Allocator,
    directory: []const u8,
    name: []const u8,
    count: usize,
) ![]f32 {
    assert(name.len > 0);
    assert(count > 0);

    var path_buffer: [1024]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buffer, "{s}/{s}", .{ directory, name });
    const file = try std.fs.cwd().openFile(path, .{});
    defer file.close();
    const values = try allocator.alloc(f32, count);
    errdefer allocator.free(values);
    const raw = std.mem.sliceAsBytes(values);
    const read = try file.readAll(raw);
    if (read != raw.len) return error.ShortFixture;
    return values;
}

test "the second activation term buys back what the first rounding loses" {
    const allocator = std.testing.allocator;
    const directory = std.posix.getenv("INFERNO_MOE_ACT_FIXTURE") orelse
        return error.SkipZigTest;
    const rows: u32 = act_terms_rows;
    const stream_in = try readActFixture(
        allocator,
        directory,
        "stream-in.f32",
        @as(usize, rows) * hidden_size,
    );
    defer allocator.free(stream_in);
    const gate_up = try readActFixture(
        allocator,
        directory,
        "gate-up.f32",
        @as(usize, rows) * 2 * expert_intermediate,
    );
    defer allocator.free(gate_up);

    var harness = try Harness.open();
    defer harness.close();

    const measurements = [_]struct {
        name: []const u8,
        terms: u32,
        measured: TermError,
    }{
        .{
            .name = "stream_in",
            .terms = 1,
            .measured = try measureActivationTerms(
                allocator,
                &harness,
                .gate_up_input,
                stream_in,
                rows,
                hidden_size,
                1,
            ),
        },
        .{
            .name = "stream_in",
            .terms = 2,
            .measured = try measureActivationTerms(
                allocator,
                &harness,
                .gate_up_input,
                stream_in,
                rows,
                hidden_size,
                2,
            ),
        },
        .{
            .name = "silu*up",
            .terms = 1,
            .measured = try measureActivationTerms(
                allocator,
                &harness,
                .down_input,
                gate_up,
                rows,
                expert_intermediate,
                1,
            ),
        },
        .{
            .name = "silu*up",
            .terms = 2,
            .measured = try measureActivationTerms(
                allocator,
                &harness,
                .down_input,
                gate_up,
                rows,
                expert_intermediate,
                2,
            ),
        },
    };

    std.debug.print(
        "FP4 activation terms on {d} real rows ({s}):\n",
        .{ rows, directory },
    );
    for (measurements) |row| {
        std.debug.print(
            "  {s:<10} terms {d}  max|d| {e:.4}  rms {e:.4}  rms/|x| {d:.2}%\n",
            .{
                row.name,
                row.terms,
                row.measured.max_abs,
                row.measured.rms,
                row.measured.relative * 100.0,
            },
        );
    }
    const input_one = measurements[0].measured;
    const input_two = measurements[1].measured;
    const down_one = measurements[2].measured;
    const down_two = measurements[3].measured;
    std.debug.print(
        "  residual buys: stream_in {d:.2}x, silu*up {d:.2}x error reduction\n",
        .{
            input_one.relative / input_two.relative,
            down_one.relative / down_two.relative,
        },
    );

    // Non-vacuity: each first term really quantised the operand to ~4 bits, so
    // the reported error is a property of the format and not of comparing
    // zeros.
    try std.testing.expect(input_one.relative > terms_single_floor);
    try std.testing.expect(down_one.relative > terms_single_floor);
    // The mechanism: a residual plane holding `x - dequant(first term)` and
    // multiplied by the same weight tile cannot leave within a factor of four
    // of the first term's own error unless it is the wrong plane, at the wrong
    // scale, or in the wrong tile.
    try std.testing.expect(input_two.relative * 4.0 < input_one.relative);
    try std.testing.expect(down_two.relative * 4.0 < down_one.relative);
}

// ---------------------------------------------------------------------------
// The device route resolver (W13-DS mechanism (a)): `moe_route_resolve`.
//
// The kernel writes the two tables `exec.routedExpertSlabGrouped` builds on the
// host, from the same extents, the same per-tensor scales and the same
// addresses, and a residency flag the host reads instead of the ids. What is
// checked here is the contract that makes it a drop-in for the eager table: the
// records are the host's words, a missing expert is a flag and not a fault, and
// the flag belongs to the launch that wrote it.
// ---------------------------------------------------------------------------

/// A weight's per-tensor scale, the order the checkpoint ships it at.
const route_scale_base: f32 = 1.0 / (6.0 * 448.0);

/// The checkpoint's NVFP4 expert-slab image, as the twelve byte extents one
/// layer carries (gate, up, down; each weight, block scales, `weight_scale_2`
/// and `input_scale` - `shard.SlabRecord`'s walk order). At the real decode
/// shape that is 819,200 + 102,400 B per 640x2560 matrix, 2,764,824 B a slab:
/// the 2.76 MB the tier note quotes.
const RouteLayout = struct {
    offsets: [route_extents]u64,
    bytes: u64,
};

fn routeLayout(hidden: u32, intermediate: u32) RouteLayout {
    assert(hidden > 0 and intermediate > 0);
    const alignment: u64 = 16;
    const shapes = [_][2]u32{
        .{ intermediate, hidden }, // gate
        .{ intermediate, hidden }, // up
        .{ hidden, intermediate }, // down
    };
    var offsets: [route_extents]u64 = @splat(0);
    var cursor: u64 = 0;
    for (shapes, 0..) |shape, matrix| {
        const rows: u64 = shape[0];
        const cols: u64 = shape[1];
        const at: usize = matrix * 4;
        assert(at + 3 < route_extents);
        offsets[at] = cursor;
        cursor += rows * cols / 2;
        offsets[at + 1] = cursor;
        cursor += rows * (cols / 16);
        offsets[at + 2] = cursor;
        cursor += 4;
        offsets[at + 3] = cursor;
        cursor += 4;
        cursor = std.mem.alignForward(u64, cursor, alignment);
    }
    return .{ .offsets = offsets, .bytes = cursor };
}

/// The experts of each layer this fixture keeps resident, ascending, so the
/// router's order and the host's `plan.experts` order are the same list and the
/// two tables can be compared row for row.
const route_resident = [_]u32{ 3, 12, 40, 77, 100, 200, 300, 400, 500, 511 };

/// The widest route the fixture holds: a verify's `dense_row_rows_max` rows of
/// `top_k` pairs. `moe.cu`'s `route_rows_max` and `route_pairs_max` are the
/// same numbers.
const route_fixture_rows: u32 = dense_row_rows_max;
const route_fixture_pairs: u32 = route_fixture_rows * 10;

/// One synthetic rank's route directory over the real decode shape: two layers
/// of 512 experts, a hot region of two slots and a pool of eight, ten resident
/// experts a layer and a directory entry for every (layer, expert).
const RouteFixture = struct {
    hidden: u32 = 2560,
    intermediate: u32 = 640,
    top_k: u32 = 10,
    owners: u32 = 512,
    layers: u32 = 2,
    hot_slots: u32 = 2,
    pool_slots: u32 = 8,
    layout: RouteLayout = undefined,
    stride: u64 = 0,
    /// The tier's two device regions, one allocation each, addressed exactly as
    /// `multi.ExpertTier.deviceSlot` addresses them.
    hot: cuda_context.DeviceBuffer = undefined,
    pool: cuda_context.DeviceBuffer = undefined,
    dir: cuda_context.DeviceBuffer = undefined,
    scale2: cuda_context.DeviceBuffer = undefined,
    extents: cuda_context.DeviceBuffer = undefined,
    status: cuda_context.DeviceBuffer = undefined,
    indices: cuda_context.DeviceBuffer = undefined,
    x: cuda_context.DeviceBuffer = undefined,
    act: cuda_context.DeviceBuffer = undefined,
    expert_out: cuda_context.DeviceBuffer = undefined,
    pairs: cuda_context.DeviceBuffer = undefined,
    groups: cuda_context.DeviceBuffer = undefined,
    route_table: cuda_context.DeviceBuffer = undefined,
    /// The directory and the scales as the host wrote them, so the expected
    /// table is built from the same numbers the device was given.
    dir_host: []u32 = &.{},
    scale2_host: []f32 = &.{},
    /// The experts this fixture keeps resident, ascending.
    resident: []const u32 = &route_resident,

    fn init(stream: *const cuda_context.Stream) !RouteFixture {
        return initWith(stream, &route_resident, 2);
    }

    /// A fixture over `residents` experts a layer with `hot_slots` of their
    /// slots in the hot region and the rest in the pool.
    fn initWith(
        stream: *const cuda_context.Stream,
        residents: []const u32,
        hot_slots: u32,
    ) !RouteFixture {
        assert(residents.len > hot_slots);
        assert(residents.len <= 64);
        var fixture = RouteFixture{
            .layout = routeLayout(2560, 640),
            .hot_slots = hot_slots,
            .pool_slots = @intCast(residents.len - hot_slots),
            .resident = residents,
        };
        fixture.stride = std.mem.alignForward(u64, fixture.layout.bytes, 16);
        const allocator = std.testing.allocator;
        const entries: usize = @as(usize, fixture.layers) * fixture.owners;
        fixture.dir_host = try allocator.alloc(u32, entries);
        errdefer allocator.free(fixture.dir_host);
        @memset(fixture.dir_host, route_no_slot);
        fixture.scale2_host = try allocator.alloc(f32, entries * 2);
        errdefer allocator.free(fixture.scale2_host);
        @memset(fixture.scale2_host, route_scale_base);
        for (0..fixture.layers) |layer_index| {
            const layer: u32 = @intCast(layer_index);
            for (residents, 0..) |expert, index| {
                // Layer 0 fills the hot region first and layer 1 the pool, so
                // both of the kernel's two address forms are exercised.
                const slot: u32 = @intCast(index);
                const at: usize = @as(usize, layer) * fixture.owners + expert;
                fixture.dir_host[at] = slot;
                // One scale per (layer, expert), distinct, so a record that
                // read another expert's scale is caught by the bytes.
                const rank: f32 = @floatFromInt(at % 97);
                fixture.scale2_host[at * 2] = route_scale_base * (1.0 + 0.25 * rank);
                fixture.scale2_host[at * 2 + 1] =
                    route_scale_base * (2.0 + 0.5 * rank);
            }
        }
        const extent_rows = try allocator.alloc(u64, entries / fixture.owners * route_extents);
        defer allocator.free(extent_rows);
        for (0..fixture.layers) |layer_index| {
            for (fixture.layout.offsets, 0..) |offset, at| {
                extent_rows[layer_index * route_extents + at] = offset;
            }
        }

        const pair_capacity: u64 = @as(u64, route_fixture_pairs);
        fixture.hot = try allocate(@as(u64, fixture.hot_slots) * fixture.stride);
        errdefer fixture.hot.free();
        fixture.pool = try allocate(@as(u64, fixture.pool_slots) * fixture.stride);
        errdefer fixture.pool.free();
        fixture.dir = try allocate(@as(u64, entries) * 4);
        errdefer fixture.dir.free();
        fixture.scale2 = try allocate(@as(u64, entries) * 8);
        errdefer fixture.scale2.free();
        fixture.extents = try allocate(
            @as(u64, fixture.layers) * route_extents * 8,
        );
        errdefer fixture.extents.free();
        fixture.status = try allocate(512);
        errdefer fixture.status.free();
        fixture.indices = try allocate(pair_capacity * 4);
        errdefer fixture.indices.free();
        fixture.x = try allocate(
            @as(u64, route_fixture_rows) * fixture.hidden * 4,
        );
        errdefer fixture.x.free();
        fixture.act = try allocate(
            pair_capacity * fixture.intermediate * 4,
        );
        errdefer fixture.act.free();
        fixture.expert_out = try allocate(
            @as(u64, fixture.owners) * route_fixture_rows * fixture.hidden * 4,
        );
        errdefer fixture.expert_out.free();
        fixture.pairs = try allocate(
            pair_capacity * gemv.f32_group_pair_bytes,
        );
        errdefer fixture.pairs.free();
        fixture.groups = try allocate(
            pair_capacity * gemv.f32_group_bytes,
        );
        errdefer fixture.groups.free();
        fixture.route_table = try allocate(pair_capacity * 2 * 4);
        errdefer fixture.route_table.free();
        try uploadAt(stream, &fixture.dir, 0, std.mem.sliceAsBytes(fixture.dir_host));
        try uploadAt(
            stream,
            &fixture.scale2,
            0,
            std.mem.sliceAsBytes(fixture.scale2_host),
        );
        try uploadAt(stream, &fixture.extents, 0, std.mem.sliceAsBytes(extent_rows));
        return fixture;
    }

    fn deinit(self: *RouteFixture) void {
        std.testing.allocator.free(self.dir_host);
        std.testing.allocator.free(self.scale2_host);
        self.hot.free();
        self.pool.free();
        self.dir.free();
        self.scale2.free();
        self.extents.free();
        self.status.free();
        self.indices.free();
        self.x.free();
        self.act.free();
        self.expert_out.free();
        self.pairs.free();
        self.groups.free();
        self.route_table.free();
    }

    /// The address of one slot's slab image: the hot region for a slot below
    /// `hot_slots`, the fetch pool above it.
    fn slotBase(self: *const RouteFixture, slot: u32) u64 {
        assert(slot < self.hot_slots + self.pool_slots);
        return if (slot < self.hot_slots)
            self.hot.pointer + @as(u64, slot) * self.stride
        else
            self.pool.pointer +
                @as(u64, slot - self.hot_slots) * self.stride;
    }

    /// One layer's route through the resolver: the ids go up, the kernel runs,
    /// and the status record comes back as the host reads it.
    fn resolve(
        self: *RouteFixture,
        harness: *const Harness,
        layer: u32,
        ids: []const u32,
        expert_layout: bool,
    ) ![1 + route_resolve_max_topk]u32 {
        assert(ids.len == self.top_k);
        var words: [route_resolve_max_topk]u32 = @splat(0);
        @memcpy(words[0..ids.len], ids);
        try uploadAt(
            &harness.stream,
            &self.indices,
            0,
            std.mem.sliceAsBytes(words[0..ids.len]),
        );
        try launchRouteResolve(&harness.kernels, &harness.stream, .{
            .indices = &self.indices,
            .dir = &self.dir,
            .scale2 = &self.scale2,
            .extents = &self.extents,
            .hot_base = self.hot.pointer,
            .pool_base = self.pool.pointer,
            .slot_stride = self.stride,
            .hot_slots = self.hot_slots,
            .local_layer = layer,
            .owners = self.owners,
            .x = &self.x,
            .act = &self.act,
            .expert_out = &self.expert_out,
            .pairs = &self.pairs,
            .groups = &self.groups,
            .status = &self.status,
            .hidden = self.hidden,
            .intermediate = self.intermediate,
            .top_k = self.top_k,
            .expert_layout = expert_layout,
        });
        try harness.stream.synchronize();
        var status: [1 + route_resolve_max_topk]u32 = @splat(0);
        try download(
            &harness.stream,
            std.mem.sliceAsBytes(status[0 .. @as(usize, self.top_k) + 1]),
            &self.status,
        );
        return status;
    }

    /// One layer's **rows** route through the resolver: `ids` is row-major
    /// `tokens * top_k`, and `status` comes back `[miss, distinct, slots...]`
    /// (the full `2 + ids.len` words). The table regions are sized for all
    /// `ids.len` pairs, as the exec views are.
    fn resolveRows(
        self: *RouteFixture,
        harness: *const Harness,
        layer: u32,
        ids: []const u32,
        tokens: u32,
        expert_layout: bool,
        status: []u32,
    ) !void {
        assert(ids.len == @as(usize, tokens) * self.top_k);
        assert(status.len >= 2 + ids.len);
        try uploadAt(
            &harness.stream,
            &self.indices,
            0,
            std.mem.sliceAsBytes(ids),
        );
        const pair_count: u64 = ids.len;
        const pairs_view = view(
            &self.pairs,
            0,
            pair_count * gemv.f32_group_pair_rows_bytes,
        );
        const groups_view = view(
            &self.groups,
            0,
            pair_count * gemv.f32_group_rows_bytes,
        );
        try launchRouteResolve(&harness.kernels, &harness.stream, .{
            .indices = &self.indices,
            .dir = &self.dir,
            .scale2 = &self.scale2,
            .extents = &self.extents,
            .hot_base = self.hot.pointer,
            .pool_base = self.pool.pointer,
            .slot_stride = self.stride,
            .hot_slots = self.hot_slots,
            .local_layer = layer,
            .owners = self.owners,
            .x = &self.x,
            .act = &self.act,
            .expert_out = &self.expert_out,
            .pairs = &pairs_view,
            .groups = &groups_view,
            .status = &self.status,
            .hidden = self.hidden,
            .intermediate = self.intermediate,
            .top_k = self.top_k,
            .expert_layout = expert_layout,
            .tokens = tokens,
            .route_table = &self.route_table,
        });
        try harness.stream.synchronize();
        try download(
            &harness.stream,
            std.mem.sliceAsBytes(status[0 .. 2 + ids.len]),
            &self.status,
        );
    }

    /// The two tables the host builds for the same route:
    /// `routedExpertSlabGrouped`'s own arithmetic, from the same extents, slots
    /// and scales. `index` is the batch row the eager path's table carries.
    fn hostTables(
        self: *const RouteFixture,
        layer: u32,
        ids: []const u32,
        expert_layout: bool,
        pairs: []gemv.F32GroupPair,
        groups: []gemv.F32Group,
    ) void {
        assert(ids.len == self.top_k);
        assert(pairs.len == ids.len and groups.len == ids.len);
        for (ids, 0..) |id, index| {
            const at: usize = @as(usize, layer) * self.owners + id;
            const slot = self.dir_host[at];
            if (slot == route_no_slot) {
                // The inert miss record `moe_route_resolve` writes: the
                // destination rows are kept so the grouped kernels can zero
                // them, every pointer and scale is zero, and `x == 0` is the
                // mark the kernels test instead of staging an activation.
                pairs[index] = std.mem.zeroes(gemv.F32GroupPair);
                pairs[index].y = self.act.pointer +
                    @as(u64, index) * self.intermediate * 4;
                groups[index] = std.mem.zeroes(gemv.F32Group);
                groups[index].y = if (expert_layout)
                    self.expert_out.pointer + @as(u64, id) * self.hidden * 4
                else
                    self.expert_out.pointer +
                        @as(u64, index) * self.hidden * 4;
                continue;
            }
            const base = self.slotBase(slot);
            const act_row = self.act.pointer +
                @as(u64, index) * self.intermediate * 4;
            const destination = if (expert_layout)
                self.expert_out.pointer + @as(u64, id) * self.hidden * 4
            else
                self.expert_out.pointer +
                    @as(u64, index) * self.hidden * 4;
            const gate_up_scale = self.scale2_host[at * 2];
            const down_scale = self.scale2_host[at * 2 + 1];
            pairs[index] = .{
                .w_packed_gate = base + self.layout.offsets[0],
                .w_scales_gate = base + self.layout.offsets[1],
                .w_packed_up = base + self.layout.offsets[4],
                .w_scales_up = base + self.layout.offsets[5],
                .x = self.x.pointer,
                .y = act_row,
                .gate_scale_2 = gate_up_scale,
                .up_scale_2 = gate_up_scale,
            };
            groups[index] = .{
                .w_packed = base + self.layout.offsets[8],
                .w_scales = base + self.layout.offsets[9],
                .x = act_row,
                .y = destination,
                .scale_2 = down_scale,
                .pad = 0,
            };
        }
    }

    /// The resolver's two tables as the host reads them back.
    fn downloadTables(
        self: *const RouteFixture,
        harness: *const Harness,
        pairs: []gemv.F32GroupPair,
        groups: []gemv.F32Group,
    ) !void {
        assert(pairs.len == self.top_k and groups.len == self.top_k);
        assert(pairs.len * gemv.f32_group_pair_bytes <= self.pairs.bytes);
        assert(groups.len * gemv.f32_group_bytes <= self.groups.bytes);
        try download(&harness.stream, std.mem.sliceAsBytes(pairs), &self.pairs);
        try download(&harness.stream, std.mem.sliceAsBytes(groups), &self.groups);
    }
};

test "the route resolver's tables are the host's, byte for byte" {
    var harness = try Harness.open();
    defer harness.close();
    var fixture = try RouteFixture.init(&harness.stream);
    defer fixture.deinit();

    const ids = route_resident;
    const status = try fixture.resolve(&harness, 0, &ids, false);
    try std.testing.expectEqual(@as(u32, 0), status[0]);
    for (ids, 0..) |expert, index| {
        const slot = fixture.dir_host[expert];
        try std.testing.expect(slot != route_no_slot);
        try std.testing.expectEqual(slot, status[1 + index]);
    }

    var actual_pairs: [route_resident.len]gemv.F32GroupPair = undefined;
    var actual_groups: [route_resident.len]gemv.F32Group = undefined;
    try fixture.downloadTables(&harness, &actual_pairs, &actual_groups);
    var expected_pairs: [route_resident.len]gemv.F32GroupPair = undefined;
    var expected_groups: [route_resident.len]gemv.F32Group = undefined;
    fixture.hostTables(0, &ids, false, &expected_pairs, &expected_groups);

    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(&expected_pairs),
        std.mem.sliceAsBytes(&actual_pairs),
    );
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(&expected_groups),
        std.mem.sliceAsBytes(&actual_groups),
    );

    // **Non-vacuity.** The ten records are ten different experts in two device
    // regions with ten different scales, so an equal comparison of them is a
    // comparison of values that must move: the first row is the hot region's
    // expert 3, the last is the pool's expert 511, and neither is any other's.
    try std.testing.expect(actual_pairs[0].w_packed_gate != actual_pairs[9].w_packed_gate);
    try std.testing.expect(actual_pairs[0].gate_scale_2 != actual_pairs[9].gate_scale_2);
    try std.testing.expect(actual_groups[2].y != actual_groups[3].y);
    try std.testing.expectEqual(
        fixture.slotBase(fixture.dir_host[3]) + fixture.layout.offsets[0],
        actual_pairs[0].w_packed_gate,
    );
    try std.testing.expectEqual(
        fixture.slotBase(fixture.dir_host[511]) + fixture.layout.offsets[8],
        actual_groups[9].w_packed,
    );
    // A record built from the neighbouring slot is *not* this table: the check
    // above would have passed with a pointer that ignored the directory.
    try std.testing.expect(
        actual_groups[9].w_packed !=
            fixture.slotBase(fixture.dir_host[511] - 1) + fixture.layout.offsets[8],
    );
}

test "the route resolver addresses the combine row the layout names" {
    var harness = try Harness.open();
    defer harness.close();
    var fixture = try RouteFixture.init(&harness.stream);
    defer fixture.deinit();

    // A **permuted** route: the router's slot order is not the experts'
    // ascending order, so the resolver's rows cannot be the host's rows. What
    // must still hold is that each expert's down product lands on the combine
    // row the layout names - its router slot under `.slot`, its expert id under
    // `.expert` - and that every record's operands are its own expert's.
    const ids = [_]u32{ 500, 3, 511, 40, 300, 12, 400, 77, 200, 100 };
    const status = try fixture.resolve(&harness, 0, &ids, false);
    try std.testing.expectEqual(@as(u32, 0), status[0]);
    var pairs: [route_resident.len]gemv.F32GroupPair = undefined;
    var groups: [route_resident.len]gemv.F32Group = undefined;
    try fixture.downloadTables(&harness, &pairs, &groups);
    for (ids, 0..) |expert, slot| {
        const at: usize = expert;
        const base = fixture.slotBase(fixture.dir_host[at]);
        try std.testing.expectEqual(base + fixture.layout.offsets[0], pairs[slot].w_packed_gate);
        try std.testing.expectEqual(base + fixture.layout.offsets[8], groups[slot].w_packed);
        try std.testing.expectEqual(fixture.scale2_host[at * 2], pairs[slot].gate_scale_2);
        try std.testing.expectEqual(fixture.scale2_host[at * 2 + 1], groups[slot].scale_2);
        try std.testing.expectEqual(
            fixture.expert_out.pointer + @as(u64, slot) * fixture.hidden * 4,
            groups[slot].y,
        );
        try std.testing.expectEqual(
            fixture.act.pointer + @as(u64, slot) * fixture.intermediate * 4,
            groups[slot].x,
        );
    }

    // `.expert` addresses the same products by expert id, which is the
    // expert-parallel combine's row: the same records, a different `y`.
    const ep_status = try fixture.resolve(&harness, 0, &ids, true);
    try std.testing.expectEqual(@as(u32, 0), ep_status[0]);
    try fixture.downloadTables(&harness, &pairs, &groups);
    for (ids, 0..) |expert, slot| {
        try std.testing.expectEqual(
            fixture.expert_out.pointer + @as(u64, expert) * fixture.hidden * 4,
            groups[slot].y,
        );
        try std.testing.expect(
            groups[slot].y !=
                fixture.expert_out.pointer + @as(u64, slot) * fixture.hidden * 4,
        );
    }
}

test "a missing expert sets the resolver's flag and leaves no live pointer" {
    var harness = try Harness.open();
    defer harness.close();
    var fixture = try RouteFixture.init(&harness.stream);
    defer fixture.deinit();

    // One selected expert the tier does not hold: evict it from the directory
    // the way `TierProvider.writeRouteMoves` would on an eviction.
    const missing = route_resident[6];
    fixture.dir_host[missing] = route_no_slot;
    try uploadAt(
        &harness.stream,
        &fixture.dir,
        0,
        std.mem.sliceAsBytes(fixture.dir_host),
    );

    const ids = route_resident;
    const status = try fixture.resolve(&harness, 0, &ids, false);
    try std.testing.expectEqual(@as(u32, 1), status[0]);
    var pairs: [route_resident.len]gemv.F32GroupPair = undefined;
    var groups: [route_resident.len]gemv.F32Group = undefined;
    try fixture.downloadTables(&harness, &pairs, &groups);
    var expected_pairs: [route_resident.len]gemv.F32GroupPair = undefined;
    var expected_groups: [route_resident.len]gemv.F32Group = undefined;
    fixture.hostTables(0, &ids, false, &expected_pairs, &expected_groups);
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(&expected_pairs),
        std.mem.sliceAsBytes(&pairs),
    );
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(&expected_groups),
        std.mem.sliceAsBytes(&groups),
    );

    // **The miss's own row is inert.** The host discards the table on a miss
    // when it reads the flag (A1), and the A2 no-readback step lets the
    // grouped kernels read it: every pointer and scale is zero, `x == 0` is
    // the mark the two grouped kernels zero the destination row on, and the
    // destinations are the rows the products would have written - so nothing
    // that did read it follows a pointer to another expert or faults.
    const row: usize = 6;
    try std.testing.expectEqual(@as(u32, route_no_slot), status[1 + row]);
    try std.testing.expectEqual(@as(u64, 0), pairs[row].w_packed_gate);
    try std.testing.expectEqual(@as(u64, 0), pairs[row].x);
    try std.testing.expectEqual(@as(u64, 0), groups[row].w_packed);
    try std.testing.expectEqual(@as(u64, 0), groups[row].x);
    try std.testing.expectEqual(
        fixture.act.pointer + @as(u64, row) * fixture.intermediate * 4,
        pairs[row].y,
    );
    try std.testing.expectEqual(
        fixture.expert_out.pointer + @as(u64, row) * fixture.hidden * 4,
        groups[row].y,
    );
    // Non-vacuity: the nine resident experts' rows are still live, so the
    // inert row is the miss's and not a kernel that wrote nothing.
    try std.testing.expect(pairs[row - 1].w_packed_gate != 0);
    try std.testing.expect(pairs[row - 1].x != 0);
    try std.testing.expect(groups[row + 1].x != 0);
}

test "the route resolver's miss flag is this launch's" {
    var harness = try Harness.open();
    defer harness.close();
    var fixture = try RouteFixture.init(&harness.stream);
    defer fixture.deinit();

    // A miss on the clean directory...
    fixture.dir_host[100] = route_no_slot;
    try uploadAt(
        &harness.stream,
        &fixture.dir,
        0,
        std.mem.sliceAsBytes(fixture.dir_host),
    );
    const ids = route_resident;
    const missed = try fixture.resolve(&harness, 0, &ids, false);
    try std.testing.expectEqual(@as(u32, 1), missed[0]);
    // ... then a hit on the same status word: the flag is the launch's, so a
    // host that only reads it cannot see the previous layer's miss.
    fixture.dir_host[100] = 4;
    try uploadAt(
        &harness.stream,
        &fixture.dir,
        0,
        std.mem.sliceAsBytes(fixture.dir_host),
    );
    const hit = try fixture.resolve(&harness, 0, &ids, false);
    try std.testing.expectEqual(@as(u32, 0), hit[0]);
    try std.testing.expectEqual(@as(u32, 4), hit[1 + 4]);
    // ... and a miss again, so the clearing is not a one-way store.
    fixture.dir_host[100] = route_no_slot;
    try uploadAt(
        &harness.stream,
        &fixture.dir,
        0,
        std.mem.sliceAsBytes(fixture.dir_host),
    );
    const missed_again = try fixture.resolve(&harness, 0, &ids, false);
    try std.testing.expectEqual(@as(u32, 1), missed_again[0]);
    try std.testing.expectEqual(@as(u32, route_no_slot), missed_again[1 + 4]);
}

// ---------------------------------------------------------------------------
// The draft (MTP) module's E4M3-blockwise routed expert path: the route
// resolver and the two row-batched grouped kernels, against the
// one-launch-per-(expert, row) chain the draft pass ran before grouping.
// ---------------------------------------------------------------------------

/// Fills `bytes` with finite E4M3 codes from `gen` (exponent 0..14: no NaN).
fn fillE4m3Codes(gen: *Generator, bytes: []u8) void {
    assert(bytes.len > 0);
    for (bytes) |*byte| {
        const sign: u8 = if (gen.next() & 1 == 0) 0x00 else 0x80;
        const exponent: u8 = @intCast(gen.next() % 15);
        const mantissa: u8 = @intCast(gen.next() & 7);
        byte.* = sign | (exponent << 3) | mantissa;
    }
}

/// Fills `scales` with power-of-two BF16 inverse block scales (2^-13..2^-11).
fn fillBlockScales(gen: *Generator, scales: []u16) void {
    assert(scales.len > 0);
    for (scales) |*scale| {
        const step: i32 = @intCast(gen.next() % 3);
        const exponent: i32 = -13 + step;
        scale.* = @intCast((exponent + 127) << 7);
    }
}

/// Fills an activation row with exact small BF16 values.
fn fillFp8Activation(gen: *Generator, out: []u16) void {
    assert(out.len > 0);
    for (out) |*entry| {
        const raw: i32 = @intCast(gen.next() % 33);
        const value: f32 = @as(f32, @floatFromInt(raw - 16)) * 0.0625;
        entry.* = quant.f32_to_bf16(value);
    }
}

/// One E4M3-blockwise matrix on the device: `rows * cols` codes and one BF16
/// inverse scale per 128x128 block, row-major over the blocks.
const Fp8MatrixFixture = struct {
    codes: cuda_context.DeviceBuffer,
    scales: cuda_context.DeviceBuffer,

    fn deinit(self: *Fp8MatrixFixture) void {
        self.codes.free();
        self.scales.free();
    }
};

fn uploadFp8Matrix(
    gen: *Generator,
    stream: *const cuda_context.Stream,
    rows: u32,
    cols: u32,
) !Fp8MatrixFixture {
    assert(rows > 0 and cols > 0);
    assert(rows % 128 == 0 and cols % 128 == 0);
    const allocator = std.testing.allocator;
    const code_bytes: u64 = @as(u64, rows) * cols;
    const scale_entries: u64 = (@as(u64, rows) / 128) * (@as(u64, cols) / 128);
    const codes_host = try allocator.alloc(u8, @intCast(code_bytes));
    defer allocator.free(codes_host);
    fillE4m3Codes(gen, codes_host);
    const scales_host = try allocator.alloc(u16, @intCast(scale_entries));
    defer allocator.free(scales_host);
    fillBlockScales(gen, scales_host);

    const codes = try allocate(code_bytes);
    errdefer codes.free();
    try uploadAt(stream, &codes, 0, codes_host);
    const scales = try allocate(scale_entries * 2);
    errdefer scales.free();
    try uploadAt(stream, &scales, 0, std.mem.sliceAsBytes(scales_host));
    return .{ .codes = codes, .scales = scales };
}

/// Byte-for-byte check of the two E4M3-blockwise grouped kernels (and, when
/// `use_resolver`, the route resolver that builds their records) against the
/// pre-grouping draft chain: `gemv_fp8_blockwise_bf16` for gate and up, the
/// bf16 widen, `moe_silu_mul`, the bf16 cast, then `gemv_fp8_blockwise_bf16`
/// for down and its widen.
///
/// `use_resolver` builds the tables on device from `indices` (router slot `i`
/// selects `indices[i]`, `m = 1`) and `expert_layout` picks the `.expert`
/// destination row (the expert id) over the `.slot` row (the slot). Otherwise
/// the records are built on the host with `m = 1 + g % rows_max` rows per
/// group, gathered from `x_rows` and scattered to `y_rows`.
fn checkFp8BlockwiseGroupedAgree(
    harness: *Harness,
    gemv_kernels: *const gemv.Kernels,
    gate_up: gemv.Shape,
    down: gemv.Shape,
    experts: u32,
    indices: []const u32,
    rows_max: u32,
    use_resolver: bool,
    expert_layout: bool,
) !void {
    assert(gate_up.n > 0 and gate_up.k > 0);
    assert(down.n == gate_up.k and down.k == gate_up.n);
    assert(gate_up.n % 128 == 0 and gate_up.k % 128 == 0);
    assert(experts > 0 and indices.len > 0 and indices.len <= experts);
    for (indices) |id| assert(id < experts);
    if (use_resolver) {
        assert(rows_max <= 1);
    } else {
        assert(!expert_layout);
        assert(rows_max >= 1);
    }

    const allocator = std.testing.allocator;
    const stream = &harness.stream;
    const groups: usize = indices.len;
    const gu_n: usize = gate_up.n;
    const gu_k: usize = gate_up.k;
    const dn_n: usize = down.n;
    const dn_k: usize = down.k;
    const expert_count: usize = experts;

    var total_rows: usize = 0;
    for (0..groups) |g| total_rows += if (use_resolver) 1 else 1 + (g % rows_max);

    var gen = Generator.init(0x0f8b_1000 ^ (gate_up.n *% 31) ^ (rows_max *% 7));
    const gate = try allocator.alloc(Fp8MatrixFixture, expert_count);
    defer allocator.free(gate);
    const up = try allocator.alloc(Fp8MatrixFixture, expert_count);
    defer allocator.free(up);
    const down_weights = try allocator.alloc(Fp8MatrixFixture, expert_count);
    defer allocator.free(down_weights);
    var uploaded: usize = 0;
    defer for (gate[0..uploaded], up[0..uploaded], down_weights[0..uploaded]) |*g, *u, *d| {
        g.deinit();
        u.deinit();
        d.deinit();
    };
    for (0..expert_count) |e| {
        gate[e] = try uploadFp8Matrix(&gen, stream, gate_up.n, gate_up.k);
        up[e] = try uploadFp8Matrix(&gen, stream, gate_up.n, gate_up.k);
        down_weights[e] = try uploadFp8Matrix(&gen, stream, down.n, down.k);
        uploaded = e + 1;
    }

    const ptr_table_host = try allocator.alloc(gemv.DraftExpertPointers, expert_count);
    defer allocator.free(ptr_table_host);
    for (ptr_table_host, 0..) |*entry, e| {
        entry.* = .{
            .gate_codes = gate[e].codes.pointer,
            .gate_scales = gate[e].scales.pointer,
            .up_codes = up[e].codes.pointer,
            .up_scales = up[e].scales.pointer,
            .down_codes = down_weights[e].codes.pointer,
            .down_scales = down_weights[e].scales.pointer,
        };
    }
    const ptr_table = try allocate(@as(u64, expert_count) * gemv.draft_expert_pointers_bytes);
    defer ptr_table.free();
    try uploadAt(stream, &ptr_table, 0, std.mem.sliceAsBytes(ptr_table_host));

    // The design's x is one row read by every resolver record; the hand-built
    // case gives every pair its own row and gathers them through `input_rows`.
    const x_row_count: usize = if (use_resolver) 1 else total_rows;
    const x_host = try allocator.alloc(u16, x_row_count * gu_k);
    defer allocator.free(x_host);
    fillFp8Activation(&gen, x_host);
    const x = try allocate(@as(u64, x_row_count) * gu_k * 2);
    defer x.free();
    try uploadAt(stream, &x, 0, std.mem.sliceAsBytes(x_host));

    const input_rows = try allocator.alloc(i32, total_rows);
    defer allocator.free(input_rows);
    if (use_resolver) {
        @memset(input_rows, 0);
    } else {
        for (input_rows, 0..) |*row, p| row.* = @intCast(total_rows - 1 - p);
    }

    const act_grouped = try allocate(@as(u64, total_rows) * gu_n * 2);
    defer act_grouped.free();
    const down_output_rows: usize = if (use_resolver and expert_layout) expert_count else total_rows;
    const down_grouped = try allocate(@as(u64, down_output_rows) * dn_n * 4);
    defer down_grouped.free();

    // ---- the pre-grouping chain, one launch per (expert, row) ----
    const gate_ref = try allocate(@as(u64, gu_n) * 2);
    defer gate_ref.free();
    const up_ref = try allocate(@as(u64, gu_n) * 2);
    defer up_ref.free();
    const gate_up_f32_dev = try allocate(@as(u64, 2 * gu_n) * 4);
    defer gate_up_f32_dev.free();
    const act_f32_dev = try allocate(@as(u64, gu_n) * 4);
    defer act_f32_dev.free();
    const down_ref = try allocate(@as(u64, dn_n) * 2);
    defer down_ref.free();

    const expected_act = try allocator.alloc(u16, total_rows * gu_n);
    defer allocator.free(expected_act);
    const gate_host = try allocator.alloc(u16, gu_n);
    defer allocator.free(gate_host);
    const up_host = try allocator.alloc(u16, gu_n);
    defer allocator.free(up_host);
    const gate_up_host = try allocator.alloc(f32, 2 * gu_n);
    defer allocator.free(gate_up_host);
    const act_host = try allocator.alloc(f32, gu_n);
    defer allocator.free(act_host);
    const down_host = try allocator.alloc(u16, dn_n);
    defer allocator.free(down_host);

    const pair_expert = try allocator.alloc(u32, total_rows);
    defer allocator.free(pair_expert);
    {
        var at: usize = 0;
        for (0..groups) |g| {
            const m: usize = if (use_resolver) 1 else 1 + (g % rows_max);
            for (0..m) |b| pair_expert[at + b] = indices[g];
            at += m;
        }
        assert(at == total_rows);
    }

    for (0..total_rows) |p| {
        const expert = pair_expert[p];
        const x_view = view(
            &x,
            @as(u64, @intCast(input_rows[p])) * gu_k * 2,
            @as(u64, gu_k) * 2,
        );
        try gemv.launchGemvFp8Blockwise(
            gemv_kernels,
            stream,
            &gate[expert].codes,
            &gate[expert].scales,
            &x_view,
            &gate_ref,
            gate_up.n,
            gate_up.k,
        );
        try gemv.launchGemvFp8Blockwise(
            gemv_kernels,
            stream,
            &up[expert].codes,
            &up[expert].scales,
            &x_view,
            &up_ref,
            gate_up.n,
            gate_up.k,
        );
        try download(stream, std.mem.sliceAsBytes(gate_host), &gate_ref);
        try download(stream, std.mem.sliceAsBytes(up_host), &up_ref);
        for (0..gu_n) |c| {
            gate_up_host[c] = quant.bf16_to_f32(gate_host[c]);
            gate_up_host[gu_n + c] = quant.bf16_to_f32(up_host[c]);
        }
        try uploadAt(stream, &gate_up_f32_dev, 0, std.mem.sliceAsBytes(gate_up_host));
        try launchSiluMul(
            &harness.kernels,
            stream,
            &gate_up_f32_dev,
            1,
            gate_up.n,
            &act_f32_dev,
        );
        try download(stream, std.mem.sliceAsBytes(act_host), &act_f32_dev);
        for (0..gu_n) |c| {
            expected_act[p * gu_n + c] = quant.f32_to_bf16(act_host[c]);
        }
    }

    const act_ref = try allocate(@as(u64, total_rows) * gu_n * 2);
    defer act_ref.free();
    try uploadAt(stream, &act_ref, 0, std.mem.sliceAsBytes(expected_act));
    const expected_down = try allocator.alloc(f32, total_rows * dn_n);
    defer allocator.free(expected_down);
    for (0..total_rows) |p| {
        const expert = pair_expert[p];
        const act_view = view(&act_ref, @as(u64, p) * dn_k * 2, @as(u64, dn_k) * 2);
        try gemv.launchGemvFp8Blockwise(
            gemv_kernels,
            stream,
            &down_weights[expert].codes,
            &down_weights[expert].scales,
            &act_view,
            &down_ref,
            down.n,
            down.k,
        );
        try download(stream, std.mem.sliceAsBytes(down_host), &down_ref);
        for (0..dn_n) |c| {
            expected_down[p * dn_n + c] = quant.bf16_to_f32(down_host[c]);
        }
    }

    // ---- the grouped launches ----
    const dest_of_pair = try allocator.alloc(i32, total_rows);
    defer allocator.free(dest_of_pair);
    if (use_resolver) {
        const indices_dev = try allocate(@as(u64, groups) * 4);
        defer indices_dev.free();
        try uploadAt(stream, &indices_dev, 0, std.mem.sliceAsBytes(indices));
        const x_rows_dev = try allocate(@as(u64, groups) * 4);
        defer x_rows_dev.free();
        const dest_rows_dev = try allocate(@as(u64, groups) * 4);
        defer dest_rows_dev.free();
        const pairs_dev = try allocate(@as(u64, groups) * gemv.fp8_block_group_pair_rows_bytes);
        defer pairs_dev.free();
        const groups_dev = try allocate(@as(u64, groups) * gemv.fp8_block_group_rows_bytes);
        defer groups_dev.free();

        try gemv.launchGemvFp8BlockwiseRouteResolve(
            gemv_kernels,
            stream,
            &indices_dev,
            &ptr_table,
            &x_rows_dev,
            &dest_rows_dev,
            &pairs_dev,
            &groups_dev,
            @intCast(groups),
            expert_layout,
        );
        for (0..total_rows) |p| {
            dest_of_pair[p] = if (expert_layout) @intCast(indices[p]) else @intCast(p);
        }
        try gemv.launchGemvFp8BlockwiseGroupedGateUpRows(
            gemv_kernels,
            stream,
            &pairs_dev,
            &x,
            &act_grouped,
            gate_up.n,
            gate_up.k,
            @intCast(groups),
        );
        try gemv.launchGemvFp8BlockwiseGroupedRows(
            gemv_kernels,
            stream,
            &groups_dev,
            &act_grouped,
            &down_grouped,
            down.n,
            down.k,
            @intCast(groups),
        );
    } else {
        const x_rows_table = try allocator.alloc(i32, total_rows);
        defer allocator.free(x_rows_table);
        @memcpy(x_rows_table, input_rows);
        const y_rows_table = try allocator.alloc(i32, total_rows);
        defer allocator.free(y_rows_table);
        for (y_rows_table, 0..) |*entry, p| {
            entry.* = @intCast((p + total_rows - 1) % total_rows);
        }
        try std.testing.expect(!std.mem.eql(
            u8,
            std.mem.sliceAsBytes(y_rows_table),
            std.mem.sliceAsBytes(x_rows_table),
        ));
        for (dest_of_pair, y_rows_table) |*dest, row| dest.* = row;

        const x_rows_dev = try allocate(@as(u64, total_rows) * 4);
        defer x_rows_dev.free();
        try uploadAt(stream, &x_rows_dev, 0, std.mem.sliceAsBytes(x_rows_table));
        const y_rows_dev = try allocate(@as(u64, total_rows) * 4);
        defer y_rows_dev.free();
        try uploadAt(stream, &y_rows_dev, 0, std.mem.sliceAsBytes(y_rows_table));

        const pair_records = try allocator.alloc(gemv.Fp8BlockGroupPairRows, groups);
        defer allocator.free(pair_records);
        const group_records = try allocator.alloc(gemv.Fp8BlockGroupRows, groups);
        defer allocator.free(group_records);
        var first: usize = 0;
        for (0..groups) |g| {
            const m: usize = 1 + (g % rows_max);
            const expert = indices[g];
            pair_records[g] = .{
                .w_codes_gate = gate[expert].codes.pointer,
                .w_scales_gate = gate[expert].scales.pointer,
                .w_codes_up = up[expert].codes.pointer,
                .w_scales_up = up[expert].scales.pointer,
                .x_rows = x_rows_dev.pointer + @as(u64, first) * 4,
                .act_first = @intCast(first),
                .m = @intCast(m),
            };
            group_records[g] = .{
                .w_codes = down_weights[expert].codes.pointer,
                .w_scales = down_weights[expert].scales.pointer,
                .y_rows = y_rows_dev.pointer + @as(u64, first) * 4,
                .x_first = @intCast(first),
                .m = @intCast(m),
                .pad = 0,
            };
            first += m;
        }
        assert(first == total_rows);

        const pairs_dev = try allocate(@as(u64, groups) * gemv.fp8_block_group_pair_rows_bytes);
        defer pairs_dev.free();
        try uploadAt(stream, &pairs_dev, 0, std.mem.sliceAsBytes(pair_records));
        const groups_dev = try allocate(@as(u64, groups) * gemv.fp8_block_group_rows_bytes);
        defer groups_dev.free();
        try uploadAt(stream, &groups_dev, 0, std.mem.sliceAsBytes(group_records));

        try gemv.launchGemvFp8BlockwiseGroupedGateUpRows(
            gemv_kernels,
            stream,
            &pairs_dev,
            &x,
            &act_grouped,
            gate_up.n,
            gate_up.k,
            @intCast(groups),
        );
        try gemv.launchGemvFp8BlockwiseGroupedRows(
            gemv_kernels,
            stream,
            &groups_dev,
            &act_grouped,
            &down_grouped,
            down.n,
            down.k,
            @intCast(groups),
        );
    }
    try stream.synchronize();

    // ---- byte-for-byte comparison ----
    const got_act = try allocator.alloc(u16, total_rows * gu_n);
    defer allocator.free(got_act);
    try download(stream, std.mem.sliceAsBytes(got_act), &act_grouped);
    if (!std.mem.eql(
        u8,
        std.mem.sliceAsBytes(expected_act),
        std.mem.sliceAsBytes(got_act),
    )) {
        var at: usize = 0;
        while (at < expected_act.len and
            expected_act[at] == got_act[at]) : (at += 1)
        {}
        std.debug.print(
            "  FAIL fp8 grouped gate_up {d}x{d}: act word {d} (pair {d} col {d}) " ++
                "differs: want 0x{x:0>4} got 0x{x:0>4} ({d} pairs over {d} groups)\n",
            .{
                gu_n,
                gu_k,
                at,
                at / gu_n,
                at % gu_n,
                if (at < expected_act.len) expected_act[at] else 0,
                if (at < got_act.len) got_act[at] else 0,
                total_rows,
                groups,
            },
        );
        return error.Fp8BlockGroupedActMismatch;
    }

    const got_down = try allocator.alloc(f32, down_output_rows * dn_n);
    defer allocator.free(got_down);
    try download(stream, std.mem.sliceAsBytes(got_down), &down_grouped);
    for (0..total_rows) |p| {
        const destination: usize = @intCast(dest_of_pair[p]);
        assert(destination < down_output_rows);
        const want = expected_down[p * dn_n ..][0..dn_n];
        const got = got_down[destination * dn_n ..][0..dn_n];
        for (want, got, 0..) |expected, measured, c| {
            if (@as(u32, @bitCast(expected)) != @as(u32, @bitCast(measured))) {
                std.debug.print(
                    "  FAIL fp8 grouped down {d}x{d}: pair {d} -> row {d} col {d} " ++
                        "differs: want {e} got {e} ({d} pairs over {d} groups)\n",
                    .{
                        dn_n,
                        dn_k,
                        p,
                        destination,
                        c,
                        expected,
                        measured,
                        total_rows,
                        groups,
                    },
                );
                return error.Fp8BlockGroupedDownMismatch;
            }
        }
    }

    std.debug.print(
        "  fp8 blockwise grouped gate_up {d}x{d} down {d}x{d}: {d} rows over " ++
            "{d} groups byte-identical ({s}, {s})\n",
        .{
            gu_n,
            gu_k,
            dn_n,
            dn_k,
            total_rows,
            groups,
            if (use_resolver) "resolver" else "host records",
            if (use_resolver and expert_layout) ".expert rows" else ".slot rows",
        },
    );
}

test "the fp8 blockwise route resolver's grouped gemv is bit-identical to the one-launch-per-expert chain" {
    var harness = try Harness.open();
    defer harness.close();
    const gemv_kernels = try gemv.Kernels.load();
    defer gemv.Kernels.unload(&gemv_kernels);

    // The draft module's real shapes: ten routed experts over the 2,560-wide
    // hidden and 640-wide intermediate, one token: gate/up [640, 2560], down
    // [2560, 640], ten groups. Twelve experts in the table and a permuted
    // ten-expert route, so a lookup by slot instead of by expert id is caught.
    const route = [_]u32{ 7, 0, 11, 3, 9, 5, 1, 10, 4, 2 };
    try checkFp8BlockwiseGroupedAgree(
        &harness,
        &gemv_kernels,
        .{ .n = 640, .k = 2560 },
        .{ .n = 2560, .k = 640 },
        12,
        &route,
        1,
        true,
        false,
    );
    // The `.expert` combine row rule: the destination row is the expert id,
    // not the slot.
    try checkFp8BlockwiseGroupedAgree(
        &harness,
        &gemv_kernels,
        .{ .n = 128, .k = 256 },
        .{ .n = 256, .k = 128 },
        7,
        &[_]u32{ 4, 1, 6, 0, 3 },
        1,
        true,
        true,
    );
    // The row-batched record form: mixed group row counts (1, 2, 3, 1, 2) with
    // gathered activation rows and a scattered destination list.
    try checkFp8BlockwiseGroupedAgree(
        &harness,
        &gemv_kernels,
        .{ .n = 128, .k = 256 },
        .{ .n = 256, .k = 128 },
        7,
        &[_]u32{ 4, 1, 6, 0, 3 },
        3,
        false,
        false,
    );
}

// ---------------------------------------------------------------------------
// The rows form of the device route resolver (W13-D1ROWS): `tokens` 2..=9.
//
// `moe_route_resolve` builds the union group table the row-batched grouped
// decode GEMV reads, in the order `exec.planRoutedPairs` + `routedExpertSlabGroupedRows`
// build it on the host: distinct experts ascending, each expert's rows in token
// order, one `F32GroupPairRows` + `F32GroupRows` record per expert pointing into
// the route-pair table. What is checked here is that the device tables are the
// host plan's words - pair order, spans, activation rows, destinations and the
// status slots - and that a miss is a flag, an inert record and a zeroed
// destination row, as on the one-row path.
// ---------------------------------------------------------------------------

/// The host's `planRoutedPairs` + `routedExpertSlabGroupedRows` for a
/// `tokens * top_k` route: the route-pair table (sources then destinations), the
/// union's records and the distinct experts ascending. Sized for the widest
/// verify route the resolver takes.
const RouteRowsHostPlan = struct {
    distinct: [route_fixture_pairs]u32 = undefined,
    distinct_len: usize = 0,
    sources: [route_fixture_pairs]u32 = undefined,
    destinations: [route_fixture_pairs]u32 = undefined,
    pairs: [route_fixture_pairs]gemv.F32GroupPairRows = undefined,
    groups: [route_fixture_pairs]gemv.F32GroupRows = undefined,
};

/// Builds `RouteRowsHostPlan` from the same fixture directory, scales and
/// extents the device was given. `ids` is row-major `tokens * top_k`.
fn routeRowsHostPlan(
    fixture: *const RouteFixture,
    layer: u32,
    ids: []const u32,
    tokens: u32,
    expert_layout: bool,
) RouteRowsHostPlan {
    assert(ids.len == @as(usize, tokens) * fixture.top_k);
    assert(ids.len <= route_fixture_pairs);
    const experts: usize = fixture.owners;
    assert(experts <= 512);
    var counts: [512]u32 = undefined;
    @memset(counts[0..experts], 0);
    for (ids) |expert| {
        assert(expert < experts);
        counts[expert] += 1;
    }
    var cursor: [512]u32 = undefined;
    var plan = RouteRowsHostPlan{};
    var total: u32 = 0;
    for (0..experts) |expert| {
        cursor[expert] = total;
        total += counts[expert];
        if (counts[expert] > 0) {
            plan.distinct[plan.distinct_len] = @intCast(expert);
            plan.distinct_len += 1;
        }
    }
    assert(total == ids.len);
    const pair_count: u32 = @intCast(ids.len);
    for (0..tokens) |token_index| {
        const token: u32 = @intCast(token_index);
        for (0..fixture.top_k) |slot_index| {
            const slot: u32 = @intCast(slot_index);
            const expert = ids[token_index * fixture.top_k + slot_index];
            const combine_row: u32 = if (expert_layout) expert else slot;
            const place: usize = @intCast(cursor[expert]);
            cursor[expert] += 1;
            plan.sources[place] = token;
            plan.destinations[place] = combine_row * tokens + token;
        }
    }
    for (0..experts) |expert| cursor[expert] -= counts[expert];
    for (plan.distinct[0..plan.distinct_len], 0..) |expert, index| {
        const first: u32 = cursor[expert];
        const m: u32 = counts[expert];
        assert(first + m <= pair_count);
        const at: usize = @as(usize, layer) * fixture.owners + expert;
        const slot = fixture.dir_host[at];
        if (slot == route_no_slot) {
            plan.pairs[index] = std.mem.zeroes(gemv.F32GroupPairRows);
            plan.pairs[index].m = 0;
            plan.groups[index] = std.mem.zeroes(gemv.F32GroupRows);
            plan.groups[index].m = 0;
            continue;
        }
        const base = fixture.slotBase(slot);
        const gate_up = fixture.scale2_host[at * 2];
        const down = fixture.scale2_host[at * 2 + 1];
        plan.pairs[index] = .{
            .w_packed_gate = base + fixture.layout.offsets[0],
            .w_scales_gate = base + fixture.layout.offsets[1],
            .w_packed_up = base + fixture.layout.offsets[4],
            .w_scales_up = base + fixture.layout.offsets[5],
            .x_rows = fixture.route_table.pointer + @as(u64, first) * 4,
            .gate_scale_2 = gate_up,
            .up_scale_2 = gate_up,
            .act_first = @intCast(first),
            .m = @intCast(m),
        };
        plan.groups[index] = .{
            .w_packed = base + fixture.layout.offsets[8],
            .w_scales = base + fixture.layout.offsets[9],
            .y_rows = fixture.route_table.pointer +
                (@as(u64, pair_count) + first) * 4,
            .scale_2 = down,
            .x_first = @intCast(first),
            .m = @intCast(m),
            .pad = 0,
        };
    }
    return plan;
}

/// The five-row route the rows tests share: 24 resident experts, overlapping
/// rows so the union is 24 distinct experts (wider than one row's top_k = 10,
/// narrower than the 50 pairs) with groups of 1, 2 and 3 rows and a router slot
/// order that is not the experts' ascending order.
const route_rows_residents = [_]u32{
    3,  5,   7,   9,   12,  19,  21,  33,  40,  64,  66,  77,
    88, 100, 129, 200, 222, 250, 300, 333, 400, 444, 500, 511,
};

const route_rows_ids = [_]u32{
    500, 3,   511, 40,  300, 12,  400, 77,  200, 100,
    3,   500, 77,  12,  333, 444, 5,   9,   19,  21,
    400, 77,  100, 200, 3,   40,  33,  64,  66,  88,
    100, 12,  500, 300, 511, 129, 222, 250, 444, 333,
    5,   7,   9,   19,  21,  33,  64,  66,  129, 222,
};

test "the rows route resolver's union table is the host plan's, byte for byte" {
    var harness = try Harness.open();
    defer harness.close();
    const residents = route_rows_residents;
    var fixture = try RouteFixture.initWith(&harness.stream, &residents, 4);
    defer fixture.deinit();
    const tokens: u32 = 5;
    const ids = route_rows_ids[0 .. tokens * fixture.top_k];
    const pair_count: usize = ids.len;
    const plan = routeRowsHostPlan(&fixture, 0, ids, tokens, false);

    // The route's shape is what makes the comparison non-vacuous: a union
    // wider than any one row's top_k, groups that serve several rows, and one
    // expert per group that serves a single row.
    try std.testing.expect(plan.distinct_len > fixture.top_k);
    try std.testing.expect(plan.distinct_len < pair_count);
    var m_one: usize = 0;
    var m_many: usize = 0;
    for (plan.groups[0..plan.distinct_len]) |group| {
        if (group.m == 1) m_one += 1;
        if (group.m >= 3) m_many += 1;
        try std.testing.expect(group.m > 0 and group.m <= tokens);
    }
    try std.testing.expect(m_one > 0);
    try std.testing.expect(m_many > 0);
    try std.testing.expectEqual(@as(u32, 3), plan.distinct[0]);
    try std.testing.expect(ids[0] != plan.distinct[0]);

    var status: [2 + route_fixture_pairs]u32 = undefined;
    try fixture.resolveRows(&harness, 0, ids, tokens, false, status[0..]);
    try std.testing.expectEqual(@as(u32, 0), status[0]);
    try std.testing.expectEqual(@as(u32, @intCast(plan.distinct_len)), status[1]);
    for (plan.distinct[0..plan.distinct_len], 0..) |expert, index| {
        const slot = fixture.dir_host[expert];
        try std.testing.expect(slot != route_no_slot);
        try std.testing.expectEqual(slot, status[2 + index]);
    }

    var table: [2 * route_fixture_pairs]u32 = undefined;
    try download(
        &harness.stream,
        std.mem.sliceAsBytes(table[0 .. 2 * pair_count]),
        &fixture.route_table,
    );
    for (0..pair_count) |index| {
        try std.testing.expectEqual(plan.sources[index], table[index]);
        try std.testing.expectEqual(
            plan.destinations[index],
            table[pair_count + index],
        );
    }

    var actual_pairs: [route_fixture_pairs]gemv.F32GroupPairRows = undefined;
    var actual_groups: [route_fixture_pairs]gemv.F32GroupRows = undefined;
    try download(
        &harness.stream,
        std.mem.sliceAsBytes(actual_pairs[0..plan.distinct_len]),
        &fixture.pairs,
    );
    try download(
        &harness.stream,
        std.mem.sliceAsBytes(actual_groups[0..plan.distinct_len]),
        &fixture.groups,
    );
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(plan.pairs[0..plan.distinct_len]),
        std.mem.sliceAsBytes(actual_pairs[0..plan.distinct_len]),
    );
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(plan.groups[0..plan.distinct_len]),
        std.mem.sliceAsBytes(actual_groups[0..plan.distinct_len]),
    );

    // Non-vacuity: the first record is the smallest expert's (3), whose slot
    // is the hot region's, not the first router slot's expert (500, the pool's
    // last slot); and a record built for expert 500 would carry another scale.
    try std.testing.expectEqual(
        fixture.slotBase(fixture.dir_host[3]) + fixture.layout.offsets[0],
        actual_pairs[0].w_packed_gate,
    );
    try std.testing.expect(
        actual_pairs[0].w_packed_gate !=
            fixture.slotBase(fixture.dir_host[500]) + fixture.layout.offsets[0],
    );
    try std.testing.expectEqual(
        fixture.route_table.pointer,
        actual_pairs[0].x_rows,
    );
    try std.testing.expectEqual(@as(i32, 2), actual_groups[plan.distinct_len - 1].m);
}

test "the rows route resolver addresses the down rows the layout names" {
    var harness = try Harness.open();
    defer harness.close();
    const residents = route_rows_residents;
    var fixture = try RouteFixture.initWith(&harness.stream, &residents, 4);
    defer fixture.deinit();
    const tokens: u32 = 5;
    const ids = route_rows_ids[0 .. tokens * fixture.top_k];
    const pair_count: usize = ids.len;

    // `.expert` addresses the down product by expert id: the same records and
    // activation rows, destinations `expert * tokens + token`. The records
    // themselves carry the same route-pair pointers, so only the table half
    // moves - and it must equal the host plan built with the same layout.
    const plan = routeRowsHostPlan(&fixture, 0, ids, tokens, true);
    const slot_plan = routeRowsHostPlan(&fixture, 0, ids, tokens, false);
    try std.testing.expect(plan.destinations[0] != slot_plan.destinations[0]);

    var status: [2 + route_fixture_pairs]u32 = undefined;
    try fixture.resolveRows(&harness, 0, ids, tokens, true, status[0..]);
    try std.testing.expectEqual(@as(u32, 0), status[0]);
    try std.testing.expectEqual(@as(u32, @intCast(plan.distinct_len)), status[1]);

    var table: [2 * route_fixture_pairs]u32 = undefined;
    try download(
        &harness.stream,
        std.mem.sliceAsBytes(table[0 .. 2 * pair_count]),
        &fixture.route_table,
    );
    for (0..pair_count) |index| {
        try std.testing.expectEqual(plan.sources[index], table[index]);
        try std.testing.expectEqual(
            plan.destinations[index],
            table[pair_count + index],
        );
        try std.testing.expect(
            table[pair_count + index] != slot_plan.destinations[index],
        );
    }

    var actual_pairs: [route_fixture_pairs]gemv.F32GroupPairRows = undefined;
    var actual_groups: [route_fixture_pairs]gemv.F32GroupRows = undefined;
    try download(
        &harness.stream,
        std.mem.sliceAsBytes(actual_pairs[0..plan.distinct_len]),
        &fixture.pairs,
    );
    try download(
        &harness.stream,
        std.mem.sliceAsBytes(actual_groups[0..plan.distinct_len]),
        &fixture.groups,
    );
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(plan.pairs[0..plan.distinct_len]),
        std.mem.sliceAsBytes(actual_pairs[0..plan.distinct_len]),
    );
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(plan.groups[0..plan.distinct_len]),
        std.mem.sliceAsBytes(actual_groups[0..plan.distinct_len]),
    );
}

test "the rows route resolver's union table is the host plan's at rows 2, 3, 5 and 9" {
    var harness = try Harness.open();
    defer harness.close();
    const residents = route_rows_residents;
    var fixture = try RouteFixture.initWith(&harness.stream, &residents, 4);
    defer fixture.deinit();

    // The row-count sweep covers both single-warp resolves (rows 2 and 3: 20
    // and 30 pairs) and the multi-warp ones (rows 5 and 9: 50 and 90 pairs),
    // where a rank/leader table written by one warp is read by another. Each
    // row's ten experts are distinct (a real router's top-k), the rows overlap
    // so experts span several tokens, and the row offsets are not ascending.
    const row_counts = [_]u32{ 2, 3, 5, 9 };
    const allocator = std.testing.allocator;
    for (row_counts) |tokens| {
        const pair_count: usize = @as(usize, tokens) * fixture.top_k;
        const ids = try allocator.alloc(u32, pair_count);
        defer allocator.free(ids);
        for (0..tokens) |row| {
            for (0..fixture.top_k) |slot| {
                ids[row * fixture.top_k + slot] =
                    residents[(row * 5 + slot * 2) % residents.len];
            }
        }
        const plan = routeRowsHostPlan(&fixture, 0, ids, tokens, false);
        try std.testing.expect(plan.distinct_len >= fixture.top_k);
        try std.testing.expect(plan.distinct_len < pair_count);

        var status: [2 + route_fixture_pairs]u32 = undefined;
        try fixture.resolveRows(&harness, 0, ids, tokens, false, status[0..]);
        try std.testing.expectEqual(@as(u32, 0), status[0]);
        try std.testing.expectEqual(@as(u32, @intCast(plan.distinct_len)), status[1]);
        for (plan.distinct[0..plan.distinct_len], 0..) |expert, index| {
            try std.testing.expectEqual(fixture.dir_host[expert], status[2 + index]);
        }

        var table: [2 * route_fixture_pairs]u32 = undefined;
        try download(
            &harness.stream,
            std.mem.sliceAsBytes(table[0 .. 2 * pair_count]),
            &fixture.route_table,
        );
        for (0..pair_count) |index| {
            try std.testing.expectEqual(plan.sources[index], table[index]);
            try std.testing.expectEqual(
                plan.destinations[index],
                table[pair_count + index],
            );
        }

        var actual_pairs: [route_fixture_pairs]gemv.F32GroupPairRows = undefined;
        var actual_groups: [route_fixture_pairs]gemv.F32GroupRows = undefined;
        try download(
            &harness.stream,
            std.mem.sliceAsBytes(actual_pairs[0..plan.distinct_len]),
            &fixture.pairs,
        );
        try download(
            &harness.stream,
            std.mem.sliceAsBytes(actual_groups[0..plan.distinct_len]),
            &fixture.groups,
        );
        try std.testing.expectEqualSlices(
            u8,
            std.mem.sliceAsBytes(plan.pairs[0..plan.distinct_len]),
            std.mem.sliceAsBytes(actual_pairs[0..plan.distinct_len]),
        );
        try std.testing.expectEqualSlices(
            u8,
            std.mem.sliceAsBytes(plan.groups[0..plan.distinct_len]),
            std.mem.sliceAsBytes(actual_groups[0..plan.distinct_len]),
        );
    }
}

test "the rows route resolver's miss is a flag and an inert record" {
    var harness = try Harness.open();
    defer harness.close();
    const residents = route_rows_residents;
    var fixture = try RouteFixture.initWith(&harness.stream, &residents, 4);
    defer fixture.deinit();
    const tokens: u32 = 5;
    const ids = route_rows_ids[0 .. tokens * fixture.top_k];

    // Evict expert 129 (rows 3 and 4 select it) from the directory.
    const missing: u32 = 129;
    const missing_slot = fixture.dir_host[missing];
    try std.testing.expect(missing_slot != route_no_slot);
    fixture.dir_host[missing] = route_no_slot;
    try uploadAt(
        &harness.stream,
        &fixture.dir,
        0,
        std.mem.sliceAsBytes(fixture.dir_host),
    );
    const plan = routeRowsHostPlan(&fixture, 0, ids, tokens, false);
    var missing_index: usize = 0;
    for (plan.distinct[0..plan.distinct_len], 0..) |expert, index| {
        if (expert == missing) missing_index = index;
    }
    try std.testing.expectEqual(missing, plan.distinct[missing_index]);

    var status: [2 + route_fixture_pairs]u32 = undefined;
    // A finite sentinel in every destination row: the resolver zeroes a miss's
    // rows, which is what keeps a no-readback step's void token finite.
    try harness.stream.fill_byte(&fixture.expert_out, 0x3f);
    try fixture.resolveRows(&harness, 0, ids, tokens, false, status[0..]);
    try std.testing.expectEqual(@as(u32, 1), status[0]);
    try std.testing.expectEqual(@as(u32, @intCast(plan.distinct_len)), status[1]);
    try std.testing.expectEqual(route_no_slot, status[2 + missing_index]);

    // Every pair of the missing expert (rows 3 and 4 select it) has its
    // destination row zeroed, and a live pair's row is left as it was.
    const allocator = std.testing.allocator;
    const row = try allocator.alloc(f32, @intCast(fixture.hidden));
    defer allocator.free(row);
    var missing_pairs: usize = 0;
    for (ids, 0..) |expert, index| {
        if (expert != missing) continue;
        missing_pairs += 1;
        // The `.slot` combine row the resolver names: router slot times the
        // token count plus the token.
        const destination: u32 = @as(u32, @intCast(index % fixture.top_k)) *
            tokens + @as(u32, @intCast(index / fixture.top_k));
        try downloadAt(
            &harness.stream,
            std.mem.sliceAsBytes(row),
            &fixture.expert_out,
            @as(u64, destination) * @as(u64, fixture.hidden) * @sizeOf(f32),
        );
        for (row) |value| try std.testing.expectEqual(@as(f32, 0), value);
    }
    try std.testing.expectEqual(@as(usize, 2), missing_pairs);
    try std.testing.expect(ids[0] != missing);
    try downloadAt(
        &harness.stream,
        std.mem.sliceAsBytes(row),
        &fixture.expert_out,
        0,
    );
    for (row) |value| try std.testing.expectEqual(
        @as(u32, 0x3f3f3f3f),
        @as(u32, @bitCast(value)),
    );

    // The miss's records are inert (`m == 0`) and its live neighbours are not:
    // the row loops of the two grouped GEMV kernels never touch the miss.
    var actual_pairs: [route_fixture_pairs]gemv.F32GroupPairRows = undefined;
    var actual_groups: [route_fixture_pairs]gemv.F32GroupRows = undefined;
    try download(
        &harness.stream,
        std.mem.sliceAsBytes(actual_pairs[0..plan.distinct_len]),
        &fixture.pairs,
    );
    try download(
        &harness.stream,
        std.mem.sliceAsBytes(actual_groups[0..plan.distinct_len]),
        &fixture.groups,
    );
    try std.testing.expectEqual(@as(i32, 0), actual_pairs[missing_index].m);
    try std.testing.expectEqual(@as(i32, 0), actual_groups[missing_index].m);
    try std.testing.expectEqual(@as(u64, 0), actual_pairs[missing_index].w_packed_gate);
    try std.testing.expectEqual(@as(u64, 0), actual_groups[missing_index].w_packed);
    try std.testing.expect(
        actual_pairs[missing_index - 1].m > 0 and
            actual_pairs[missing_index + 1].m > 0,
    );
    try std.testing.expect(
        actual_groups[missing_index - 1].m > 0 and
            actual_groups[missing_index + 1].m > 0,
    );
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(plan.pairs[0..plan.distinct_len]),
        std.mem.sliceAsBytes(actual_pairs[0..plan.distinct_len]),
    );
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(plan.groups[0..plan.distinct_len]),
        std.mem.sliceAsBytes(actual_groups[0..plan.distinct_len]),
    );

    // A hit on the same status word: the flag and the count are this launch's,
    // and the restored expert is live again.
    fixture.dir_host[missing] = missing_slot;
    try uploadAt(
        &harness.stream,
        &fixture.dir,
        0,
        std.mem.sliceAsBytes(fixture.dir_host),
    );
    const restored = routeRowsHostPlan(&fixture, 0, ids, tokens, false);
    try fixture.resolveRows(&harness, 0, ids, tokens, false, status[0..]);
    try std.testing.expectEqual(@as(u32, 0), status[0]);
    try std.testing.expectEqual(@as(u32, @intCast(restored.distinct_len)), status[1]);
    try std.testing.expectEqual(missing_slot, status[2 + missing_index]);
    try download(
        &harness.stream,
        std.mem.sliceAsBytes(actual_pairs[0..restored.distinct_len]),
        &fixture.pairs,
    );
    try download(
        &harness.stream,
        std.mem.sliceAsBytes(actual_groups[0..restored.distinct_len]),
        &fixture.groups,
    );
    try std.testing.expectEqual(@as(i32, 2), actual_pairs[missing_index].m);
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(restored.pairs[0..restored.distinct_len]),
        std.mem.sliceAsBytes(actual_pairs[0..restored.distinct_len]),
    );
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(restored.groups[0..restored.distinct_len]),
        std.mem.sliceAsBytes(actual_groups[0..restored.distinct_len]),
    );
}
