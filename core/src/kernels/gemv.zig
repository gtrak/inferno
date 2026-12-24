//! Zig side of the decode GEMV family: typed launches and the validation
//! harness.
//!
//! `kernels/gemv.cu` holds the device code; this file owns everything that
//! decides. Dimension, alignment and capacity preconditions are assertions (a
//! wrong shape is a programming error, not a runtime condition); anything the
//! driver can refuse comes back in a closed `KernelError` set.
//!
//! The harness at the bottom is the only part that allocates. It builds random
//! matrices at the real model shapes, quantises them, runs the kernel, and
//! judges it twice: against the fp32 oracle in `ref/ops.zig` (correctness) and
//! against the measured HBM bandwidth in `bench/hw-probe.json` (speed). Decode
//! is bandwidth bound (THEORY.md §2), so the speed half is not optional.
//!
//! Timed iterations cycle over several identical copies of the weight matrix:
//! the smallest test shape is 14.75 MB and this GPU has 32 MiB of L2, so a
//! single copy would be measured out of cache and report a bandwidth the HBM
//! cannot deliver. A control kernel (`gemv_stream_read`) reads exactly the same
//! bytes with no arithmetic, which is the achievable ceiling for that size.

const std = @import("std");

const cuda_context = @import("../hw/api.zig").cuda_context;
const cuda_driver = @import("../hw/api.zig").cuda_driver;
const kernel = @import("../hw/kernel.zig");
const dense_fp8 = @import("../weights/dense_fp8.zig");
const dense_int8 = @import("../weights/dense_int8.zig");
const expert_int8 = @import("../weights/expert_int8.zig");
const ops = @import("../ref/ops.zig");
const quant = @import("../weights/quant.zig");

const generated_cubins = @import("generated_cubins");

const assert = std.debug.assert;

/// Threads per block in `kernels/gemv.cu` (`gemv_block_threads`).
const block_threads: u32 = 256;

/// Lanes in a warp, i.e. `lanes_per_row` times the rows one warp covers.
const warp_threads: u32 = 32;

/// Lanes that share one output row (`gemv_lanes_per_row`).
const lanes_per_row: u32 = 8;

/// Output rows covered by one block (`gemv_rows_per_block`).
const rows_per_block: u32 = 32;

/// Output rows covered by the shared gate/up+silu block: two rows a warp,
/// with gate and up in separate eight-lane groups of that warp.
const pair_silu_rows_per_block: u32 = (block_threads / warp_threads) * 2;

/// Output rows one block of the **wave-aligned** shared-band rows entry covers
/// (`gemv_q8_rows_f32x_shared_rows2_8`): one warp, `warp_threads /
/// lanes_per_row` (four) rows a warp per layer and two layers a lane, so
/// `2 * (warp_threads / lanes_per_row)` = eight rows a block. It is the 64-row
/// block's own body at a grid that fills the card - see the launcher.
pub const shared_rows_span: u32 = 2 * (warp_threads / lanes_per_row);
/// Threads per block of that entry: the one warp the span is sized for.
pub const shared_rows_threads: u32 = warp_threads;

/// Warps per block of the decode split of `gemv_nvfp4_f32`
/// (`gemv_split_warps`), and the output rows that covers. The split's only
/// difference from the full-width kernel is these two numbers: the per-row
/// arithmetic, the lanes that share a row and their reduction are untouched.
const split_warps: u32 = 2;
const split_block_threads: u32 = split_warps * warp_threads;
const split_rows_per_block: u32 = split_warps * (warp_threads / lanes_per_row);

/// Most output rows for which a row-batched BF16 projection takes the split
/// grid (`split_rows_per_block` rows a block). The full-width grid puts 32 rows
/// a block, so the GDN `in_proj_a`+`in_proj_b` pair - one 96-row launch - is
/// three blocks on a 36-SM card; the split grid carries the same 96 rows on
/// twelve. Larger BF16 projections already fill the card at the full width.
pub const bf16_rows_split_max_rows: u32 = 512;

/// One group of the grouped decode GEMV (`GemvF32Group` in `kernels/gemv.cu`):
/// a whole projection of one expert with its activation row and its destination
/// row already resolved, i.e. the five operands one `gemv_nvfp4_f32_split`
/// launch takes. A group cannot carry arithmetic that launch did not have, only
/// addresses - which is what makes the grouped grid bit-identical to it.
///
/// `pad` is part of the ABI: the record is 40 bytes on both sides and neither
/// side may change it alone.
pub const F32Group = extern struct {
    w_packed: u64,
    w_scales: u64,
    x: u64,
    y: u64,
    scale_2: f32,
    pad: u32,
};

/// Bytes one `F32Group` record occupies; `kernels/gemv.cu` static-asserts the
/// same number against its own struct.
pub const f32_group_bytes: u64 = 40;

comptime {
    assert(@sizeOf(F32Group) == f32_group_bytes);
    assert(@alignOf(F32Group) == 8);
}

/// One group of the **fused gate/up** decode GEMV (`GemvF32GroupPair` in
/// `kernels/gemv.cu`): both matrices of one expert against one activation row,
/// writing the exact path's `silu(gate) * up` straight into the destination
/// row. It carries the same operands `F32Group` does, twice, and no arithmetic
/// of its own - which is what makes the fused launch bit-identical to the two
/// grouped launches plus `moe_silu_mul`.
pub const F32GroupPair = extern struct {
    w_packed_gate: u64,
    w_scales_gate: u64,
    w_packed_up: u64,
    w_scales_up: u64,
    x: u64,
    y: u64,
    gate_scale_2: f32,
    up_scale_2: f32,
};

/// Bytes one `F32GroupPair` record occupies; `kernels/gemv.cu` static-asserts
/// the same number against its own struct.
pub const f32_group_pair_bytes: u64 = 56;

comptime {
    assert(@sizeOf(F32GroupPair) == f32_group_pair_bytes);
    assert(@alignOf(F32GroupPair) == 8);
}

/// One group of the **row-batched fused gate/up** grouped decode GEMV
/// (`GemvF32GroupPairRows` in `kernels/gemv.cu`): one expert's two matrices,
/// the m rows of the activation each of its pairs reads, and the first `act`
/// row its `silu(gate) * up` products land in.
///
/// It carries `F32GroupPair`'s operands plus the row list and the two row
/// counts, and no arithmetic of its own: each row's word is the fused single-row
/// kernel's word for that pair.
pub const F32GroupPairRows = extern struct {
    w_packed_gate: u64,
    w_scales_gate: u64,
    w_packed_up: u64,
    w_scales_up: u64,
    x_rows: u64,
    gate_scale_2: f32,
    up_scale_2: f32,
    act_first: i32,
    m: i32,
};

/// Bytes one `F32GroupPairRows` record occupies; `kernels/gemv.cu`
/// static-asserts the same number against its own struct.
pub const f32_group_pair_rows_bytes: u64 = 56;

comptime {
    assert(@sizeOf(F32GroupPairRows) == f32_group_pair_rows_bytes);
    assert(@alignOf(F32GroupPairRows) == 8);
}

/// One group of the **row-batched** grouped decode GEMV (`GemvF32GroupRows` in
/// `kernels/gemv.cu`): one expert's matrix, the m `act` rows of its pairs (a
/// contiguous block from `x_first`) and the m destination rows it scatters to.
///
/// The activation rows are contiguous because the fused gate/up launch wrote
/// them back to back; the destinations are the layer's `moe_expert_out` rows
/// and are a scatter, so they come from the route-pair table.
pub const F32GroupRows = extern struct {
    w_packed: u64,
    w_scales: u64,
    y_rows: u64,
    scale_2: f32,
    x_first: i32,
    m: i32,
    pad: i32,
};

/// Bytes one `F32GroupRows` record occupies; `kernels/gemv.cu` static-asserts
/// the same number against its own struct.
pub const f32_group_rows_bytes: u64 = 40;

comptime {
    assert(@sizeOf(F32GroupRows) == f32_group_rows_bytes);
    assert(@alignOf(F32GroupRows) == 8);
}

/// One group of the row-batched **fused gate/up** E4M3-blockwise grouped GEMV
/// (`GemvFp8BlockGroupPairRows` in `kernels/gemv.cu`): one expert's gate and
/// up matrices (E4M3 codes and per-128 block inverse scales), the `m`
/// activation row indices its pairs read from `x`, and the first `act` row its
/// `silu(gate) * up` epilogue writes (contiguous bf16 rows).
///
/// It carries `F32GroupPairRows`' operands and row lists, with the FP8
/// blockwise layout's code and scale pointers in place of the packed slab and
/// its per-tensor scale.
pub const Fp8BlockGroupPairRows = extern struct {
    w_codes_gate: u64,
    w_scales_gate: u64,
    w_codes_up: u64,
    w_scales_up: u64,
    x_rows: u64,
    act_first: i32,
    m: i32,
};

/// Bytes one `Fp8BlockGroupPairRows` record occupies; `kernels/gemv.cu`
/// static-asserts the same number against its own struct.
pub const fp8_block_group_pair_rows_bytes: u64 = 48;

comptime {
    assert(@sizeOf(Fp8BlockGroupPairRows) == fp8_block_group_pair_rows_bytes);
    assert(@alignOf(Fp8BlockGroupPairRows) == 8);
}

/// One group of the row-batched E4M3-blockwise **down** grouped GEMV
/// (`GemvFp8BlockGroupRows` in `kernels/gemv.cu`): one expert's matrix, the `m`
/// contiguous bf16 activation rows from `x_first`, and the `m` destination rows
/// listed in `y_rows`. The destination is f32: the bf16-rounded product
/// widened, the two words `gemv_fp8_blockwise_bf16` and `moe_convert_f32`
/// write.
pub const Fp8BlockGroupRows = extern struct {
    w_codes: u64,
    w_scales: u64,
    y_rows: u64,
    x_first: i32,
    m: i32,
    pad: i32,
};

/// Bytes one `Fp8BlockGroupRows` record occupies; `kernels/gemv.cu`
/// static-asserts the same number against its own struct.
pub const fp8_block_group_rows_bytes: u64 = 40;

comptime {
    assert(@sizeOf(Fp8BlockGroupRows) == fp8_block_group_rows_bytes);
    assert(@alignOf(Fp8BlockGroupRows) == 8);
}

/// Expert pointer table the draft module's route resolver reads: six device
/// pointers per expert id - gate E4M3 codes, gate block scales, up codes, up
/// scales, down codes, down scales. Built once when the module is bound,
/// because those weights never move.
pub const DraftExpertPointers = extern struct {
    gate_codes: u64,
    gate_scales: u64,
    up_codes: u64,
    up_scales: u64,
    down_codes: u64,
    down_scales: u64,
};

/// Bytes one `DraftExpertPointers` record occupies.
pub const draft_expert_pointers_bytes: u64 = 48;

comptime {
    assert(@sizeOf(DraftExpertPointers) == draft_expert_pointers_bytes);
    assert(@alignOf(DraftExpertPointers) == 8);
}

/// Activation rows a block of the row-batched grouped decode GEMV stages at
/// once (`gemv_group_rows_tile` in `kernels/gemv.cu`): a group past the tile
/// loops over its rows a tile at a time, and a loop is a second read of the
/// weight slab. The two kernels dispatch a group of one or two rows to its own
/// smaller tile, so this is the bound only the three- and four-row groups take.
pub const group_rows_tile: u32 = 4;

/// Activation rows one pass of the token-tiled forms accumulates at once
/// (`gemv_tile_tokens` in `kernels/gemv.cu`). Those kernels put the weight rows
/// on the grid and the token in the inner loop, so each decoded weight is used
/// `tile_tokens` times instead of once; a caller switches to them when its row
/// count fills at least one tile, so the tile can never waste more arithmetic
/// than the reuse saves.
pub const tile_tokens: u32 = 16;

/// Output rows and activation rows one block of the dequantising HMMA covers
/// (`fp8_hmma_rows` / `fp8_hmma_tokens` in `kernels/gemv.cu`), and the
/// contraction depth of its shared-memory stage (`fp8_hmma_stage_k`).
///
/// The activation rows are the tile the tensor core needs before it is worth
/// running: one warp owns 16 of them, four warps fill the 64x64 tile, and the
/// weight tile is staged once for all 64. `hmma_tokens` is therefore the row
/// count at which the dispatcher switches to it; below it the FFMA tile is
/// cheaper because a partially filled HMMA tile still runs every MMA.
pub const hmma_rows: u32 = 64;
pub const hmma_tokens: u32 = 64;
pub const hmma_stage_k: u32 = 32;

/// The **int8** tensor-core tile's own numbers (`q8_mma_rows` /
/// `q8_mma_tokens` / `q8_mma_stage_k` / `q8_mma_threads` in `kernels/gemv.cu`).
/// Same 64x64 output tile and same 128 threads as `fp8_hmma_*`, but the stage is
/// **one `dense_int8.block_elements` block** rather than two, because the int8
/// family's weight scale and its `Q8_1` activation scale are both per 32 and
/// the int32 accumulator is flushed once per block.
pub const q8_mma_rows: u32 = 64;
pub const q8_mma_tokens: u32 = 64;
pub const q8_mma_stage_k: u32 = dense_int8.block_elements;
const q8_mma_threads: u32 = 128;

/// The **small-N** int8 tile's numbers (`q8_small_*` in `kernels/gemv.cu`):
/// the verify's `k + 1` rows. 16 token rows (one `m16` A-tile) x 8 output rows
/// a warp x 2 warps = **16 output rows a block**, so `n` 2,560 is a 160-block
/// grid instead of the 64-row tile's 40. `q8_small_stage_k` is the contraction
/// width one stage of loads covers (four 32-element blocks).
pub const q8_small_rows: u32 = 8;
pub const q8_small_block_rows: u32 = 16;
pub const q8_small_tokens: u32 = 16;
pub const q8_small_stage_k: u32 = 128;
const q8_small_threads: u32 = 64;

/// Warps in `gemv_q8_quantize_rows_bf16`'s block (`q8_quantize_warps` in
/// `kernels/gemv.cu`): one warp per 32-element block, four per thread block.
const q8_quantize_warps: u32 = 4;
const q8_quantize_threads: u32 = q8_quantize_warps * warp_threads;

/// Bytes the **staged** arm's `Q8_1` plane occupies for `rows` activation rows:
/// `rows x k` int8 codes, then `rows x (k / 32)` f32 block scales. The two are
/// separate views of one arena claim, so the caller carves them in that order.
pub fn q8PlaneCodesBytes(shape: Shape, rows: u32) u64 {
    assert(shape.k > 0);
    assert(rows > 0);
    return @as(u64, rows) * shape.k;
}

/// Bytes of the plane's block scales; see `q8PlaneCodesBytes`.
pub fn q8PlaneScaleBytes(shape: Shape, rows: u32) u64 {
    assert(shape.k % dense_int8.block_elements == 0);
    assert(rows > 0);
    return @as(u64, rows) * dense_int8.blocksPerRow(shape.k) * f32_bytes;
}

/// Threads per block of the HMMA tile (`fp8_hmma_threads` in `kernels/gemv.cu`):
/// four warps, one per 16-row strip of the tile.
const hmma_threads: u32 = 128;

/// Largest decode batch the batched kernel specialises for.
const max_decode_batch: u32 = 32;

/// Contracted elements per NVFP4 block scale.
const nvfp4_block_elems: u32 = 16;

/// Elements one lane of the f32 NVFP4 GEMV streams per iteration
/// (`nvfp4_unit_elems` in `kernels/gemv.cu`), and the float stride the grouped
/// decode form stages them at in shared memory (`nvfp4_stage_stride`). The
/// padding is what keeps the eight lanes of a row on eight different banks.
const nvfp4UnitElems: u32 = 32;
const nvfp4StageStride: u32 = 36;

/// Side of the FP8 blockwise inverse-scale tile.
const fp8_scale_tile: u32 = 128;

/// Alignment every weight and activation buffer must satisfy for `uint4` loads.
const vector_alignment: u64 = 16;

/// `cuMemAlloc` granularity, and the size `DeviceBuffer.allocate` demands.
const allocation_granularity: u64 = 4096;

/// Bytes per BF16 element in device memory.
const bf16_bytes: u64 = 2;

/// Bytes per f32 element in device memory: the NVFP4 slab MoE's activation
/// and product dtype.
const f32_bytes: u64 = 4;

/// Timed samples per case; the median is reported.
const timing_samples: usize = 7;

/// Measurement sweeps are opt-in: `zig build test` asserts, INFERNO_BENCH=1 measures. The extra
/// shapes only report throughput, so the default suite does not need their oracle cost.
fn benchMode() bool {
    return std.posix.getenv("INFERNO_BENCH") != null;
}

/// Upper bound on the copies of one weight matrix the harness cycles through
/// while timing, so every timed read misses L2.
const timing_copies: usize = 32;

/// Device budget for those copies; larger shapes already exceed L2 on their own.
const timing_copies_bytes_max: u64 = 1024 * 1024 * 1024;

/// L2 size the timing loop must defeat, used when `bench/hw-probe.json` is
/// absent or does not report one: 32 MiB, this machine's RTX 5060 Ti (GB206).
/// The figure is machine-specific; the probe carries the real value elsewhere.
const l2_bytes_default: u64 = 32 * 1024 * 1024;

/// Tier 2 of the I-06a ladder: accepted error of a dequantising GEMV against
/// the fp32 oracle computed from the *dequantised* weights, at the acceptance
/// shape. What is left is f32 accumulation order plus the BF16 output rounding,
/// which the oracle mirrors.
const dequantised_error_max: f64 = 2e-3;

/// The same comparison for every other shape, bounded by the output format
/// rather than by a constant: one BF16 step of the largest output is at most
/// 2^-7 of it, so a shape whose outputs are small cannot be held to 2e-3 (that
/// is below the format's own resolution there). Non-vacuous: the kernel must be
/// within one step of the oracle on the kernel's own operands.
const dequantised_ratio_max: f64 = 1.0 / 128.0;

/// Outputs are BF16, so the strongest statement the format allows is "within
/// half a BF16 step of the f32 oracle". One step is all that separates two
/// adjacent BF16 values, and the kernel's own arithmetic error is ~2e-7 of that.
const ulp_error_max: f64 = 0.5 + 1e-3;

/// Scale of the random weight matrices: the checkpoint's weights are O(0.02).
const weight_scale: f32 = 0.05;

/// Scale of the random activation vectors.
const activation_scale: f32 = 1.0;

/// Per-tensor NVFP4 second-level scale used by the harness.
const harness_weight_scale_2: f32 = 1.0;

/// Key in `bench/hw-probe.json` holding read-plus-write HBM traffic per GPU.
const measured_hbm_key = "d2d_hbm_gib_s";

/// Key in `bench/hw-probe.json` holding the per-GPU records.
const measured_devices_key = "device_info";

/// Key in a `measured_devices_key` record holding that GPU's L2 size in bytes.
const measured_l2_key = "l2_bytes";

/// Paths `bench/hw-probe.json` may live at, relative to the build root
/// (`core/`) and to the repository root: the gate may run from either.
const hardware_probe_paths = [_][]const u8{
    "../bench/hw-probe.json",
    "bench/hw-probe.json",
};

/// Cap on the bytes read from `bench/hw-probe.json`.
const hardware_probe_bytes_max: usize = 1 << 20;

/// Blocks the control kernel launches: four per SM on a 36 SM device.
const control_blocks: u32 = 4 * 36;

comptime {
    assert(block_threads % 32 == 0);
    assert(block_threads / 32 * (32 / lanes_per_row) == rows_per_block);
    assert(pair_silu_rows_per_block * 2 * lanes_per_row == block_threads);
    assert(rows_per_block % lanes_per_row == 0);
    assert(nvfp4_block_elems == quant.nvfp4_block_size);
    assert(timing_samples > 1);
}

/// A matrix shape as the model uses it: `n` output rows, `k` contracted
/// elements.
pub const Shape = struct {
    n: u32,
    k: u32,

    /// Bytes of packed NVFP4 weights with their block scales.
    pub fn nvfp4Bytes(shape: Shape) u64 {
        assert(shape.n > 0);
        assert(shape.k % nvfp4_block_elems == 0);

        const per_row = shape.k / 2 + shape.k / nvfp4_block_elems;
        const total = @as(u64, shape.n) * per_row;
        assert(total > 0);
        return total;
    }

    /// Bytes of an FP8 blockwise weight matrix with its tile scales.
    pub fn fp8Bytes(shape: Shape) u64 {
        assert(shape.n > 0);
        assert(shape.k > 0);

        const scale_cols = (shape.k + fp8_scale_tile - 1) / fp8_scale_tile;
        const scale_rows = (shape.n + fp8_scale_tile - 1) / fp8_scale_tile;
        const total = @as(u64, shape.n) * shape.k +
            @as(u64, scale_rows) * scale_cols * bf16_bytes;
        assert(total >= @as(u64, shape.n) * shape.k);
        return total;
    }

    /// Bytes of BF16 weights.
    pub fn bf16Bytes(shape: Shape) u64 {
        assert(shape.n > 0);
        assert(shape.k > 0);

        const total = @as(u64, shape.n) * shape.k * bf16_bytes;
        assert(total > 0);
        return total;
    }

    /// Bytes of int8 weights with one scale per **scale group** - one per
    /// 32 contracted elements in the shipped layout, one per output row when
    /// `dense_int8.foldfreeEnabled` - each `dense_int8.scaleBytes` wide. It is
    /// the layout `weights/dense_int8.zig` produces for a whitelisted dense
    /// tensor.
    pub fn q8RowsBytes(shape: Shape) u64 {
        assert(shape.n > 0);
        assert(shape.k > 0);
        assert(shape.k % dense_int8.block_elements == 0);

        const blocks = dense_int8.blocksPerRow(shape.k);
        return @as(u64, shape.n) * shape.k +
            @as(u64, shape.n) * blocks * dense_int8.scaleBytes();
    }

    /// Bytes of E4M3 weights with one FP32 scale per output row: the layout
    /// `weights/dense_fp8.zig` produces for a whitelisted dense tensor.
    pub fn fp8RowsBytes(shape: Shape) u64 {
        assert(shape.n > 0);
        assert(shape.k > 0);

        return @as(u64, shape.n) * shape.k + @as(u64, shape.n) * f32_bytes;
    }
};

/// The cubin image of `kernels/gemv.cu` as `core/build.zig` embedded it.
fn embeddedCubin(name: []const u8) ?[]const u8 {
    assert(name.len > 0);
    assert(generated_cubins.cubins.len > 0);

    for (generated_cubins.cubins) |entry| {
        if (std.mem.eql(u8, std.mem.span(entry.name), name)) {
            assert(entry.length > 0);
            return entry.bytes[0..entry.length];
        } else {
            continue;
        }
    }
    return null;
}

/// Every entry point of `kernels/gemv.cu`, loaded once from the embedded cubin.
pub const Kernels = struct {
    module: kernel.Module,
    nvfp4: kernel.Function,
    nvfp4_batch: kernel.Function,
    nvfp4_f32: kernel.Function,
    nvfp4_f32_split: kernel.Function,
    nvfp4_f32_split_rows: kernel.Function,
    nvfp4_f32_split_rows_tiled: kernel.Function,
    nvfp4_f32_split_grouped: kernel.Function,
    nvfp4_f32_split_grouped_gate_up: kernel.Function,
    /// The row-batched forms of those two: an m-row group per expert, the weight
    /// stream read once per expert.
    nvfp4_f32_split_grouped_rows: kernel.Function,
    nvfp4_f32_split_grouped_gate_up_rows: kernel.Function,
    /// The rows forms that read `distinct` from the resolver's status record
    /// on the device (W14-A2ROWS): fixed one-wave grid, no host count.
    nvfp4_f32_split_grouped_rows_counted: kernel.Function,
    nvfp4_f32_split_grouped_gate_up_rows_counted: kernel.Function,
    fp8_blockwise: kernel.Function,
    fp8_blockwise_grouped_gate_up_rows: kernel.Function,
    fp8_blockwise_grouped_rows: kernel.Function,
    fp8_blockwise_route_resolve: kernel.Function,
    fp8_rows: kernel.Function,
    fp8_rows_f32: kernel.Function,
    fp8_rows_f32x: kernel.Function,
    fp8_rows_tiled: kernel.Function,
    fp8_rows_tiled_f32: kernel.Function,
    fp8_rows_tiled_f32x: kernel.Function,
    fp8_rows_hmma: kernel.Function,
    fp8_rows_hmma_f32x: kernel.Function,
    fp8_qsplit_f32x: kernel.Function,
    fp8_pair_f32x: kernel.Function,
    q8_rows: kernel.Function,
    /// `gemv_q8_rows_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_rows_f16: kernel.Function,
    /// `gemv_q8_pair_rows`: two Q8 matrices over one BF16 activation row in one
    /// launch, the GDN `in_proj_qkv` / `in_proj_z` decode pair.
    q8_pair_rows: kernel.Function,
    /// `gemv_q8_pair_rows_f16`: the same over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry.
    q8_pair_rows_f16: kernel.Function,
    q8_rows_f32: kernel.Function,
    /// `gemv_q8_rows_f32_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_rows_f32_f16: kernel.Function,
    q8_rows_tiled: kernel.Function,
    /// `gemv_q8_rows_tiled_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_rows_tiled_f16: kernel.Function,
    q8_rows_tiled_f32: kernel.Function,
    /// `gemv_q8_rows_tiled_f32_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_rows_tiled_f32_f16: kernel.Function,
    /// `gemv_q8_rows_shared_f32`: the head's band shared across the verify's
    /// rows, an accumulator a row.
    q8_rows_shared_f32: kernel.Function,
    /// `gemv_q8_rows_shared_f32_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_rows_shared_f32_f16: kernel.Function,
    /// `gemv_q8_rows_shared`: the same form into BF16 activation rows - the
    /// GDN projections at a `k + 1`-row verify.
    q8_rows_shared: kernel.Function,
    /// `gemv_q8_rows_shared_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_rows_shared_f16: kernel.Function,
    /// `gemv_q8_rows_shared_m3`: the exact three-row spelling of
    /// `gemv_q8_rows_shared` over a 256-thread block (32 output rows, 62
    /// registers) - the verify's `k = 2` depth, where the generic nine-slot
    /// accumulator array pays a guard per absent row.
    q8_rows_shared_m3: kernel.Function,
    /// `gemv_q8_rows_shared_m3_f16`: the same kernel over f16 block scales.
    q8_rows_shared_m3_f16: kernel.Function,
    /// `gemv_q8_rows_shared_m3_16`: the same body over a 128-thread block (16
    /// output rows, `__launch_bounds__(128, 11)`, 40 registers, 44 warps/SM),
    /// which puts the wide `qkv`/`z` grids on their waves.
    q8_rows_shared_m3_16: kernel.Function,
    /// `gemv_q8_rows_shared_m3_16_f16`: the same kernel over f16 block scales.
    q8_rows_shared_m3_16_f16: kernel.Function,
    /// `gemv_q8_qsplit_f32x_shared`: `q_proj` over the verify's rows with the
    /// band shared and the parity rule of `gemv_q8_qsplit_f32x`.
    q8_qsplit_f32x_shared: kernel.Function,
    /// `gemv_q8_qsplit_f32x_shared_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_qsplit_f32x_shared_f16: kernel.Function,
    /// `gemv_q8_qsplit_f32x_shared_rows2`: the shared band of `q_proj` with two
    /// output rows a lane, which halves the per-output-row f32 activation reads.
    q8_qsplit_f32x_shared_rows2: kernel.Function,
    /// `gemv_q8_qsplit_f32x_shared_rows2_f16`: the same kernel over f16 block
    /// scales.
    q8_qsplit_f32x_shared_rows2_f16: kernel.Function,
    q8_rows_f32x: kernel.Function,
    /// `gemv_q8_rows_f32x_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_rows_f32x_f16: kernel.Function,
    /// `gemv_q8_rows_f32x_shared_rows2`: the weight-once rows form of the
    /// f32-activation int8 GEMV, two output rows a lane, for the wide `n`
    /// shapes at a `k + 1`-row verify (`gemv_q8_rows_f32x_f16`'s sibling).
    q8_rows_f32x_shared_rows2: kernel.Function,
    /// `gemv_q8_rows_f32x_shared_rows2_f16`: the same kernel over f16 block
    /// scales (`dense_int8.scalesF16Enabled`).
    q8_rows_f32x_shared_rows2_f16: kernel.Function,
    /// `gemv_q8_rows_f32x_shared_rows2_8`: the same body at the **wave-aligned**
    /// grid - one warp and eight output rows a block (`rows_per_block` 8), so
    /// `n` 2,560 is 320 blocks over 36 SMs instead of 40. Every word is the
    /// 64-row entry's.
    q8_rows_f32x_shared_rows2_8: kernel.Function,
    /// `gemv_q8_rows_f32x_shared_rows2_8_f16`: the same kernel over f16 block
    /// scales (`dense_int8.scalesF16Enabled`).
    q8_rows_f32x_shared_rows2_8_f16: kernel.Function,
    /// `gemv_q8_rows_f32x_split`: the split grid of the f32-activation rows
    /// form - `split_rows_per_block` (eight) output rows a block on a 64-thread
    /// block, for a small `n` whose full-width grid leaves SMs idle.
    q8_rows_f32x_split: kernel.Function,
    /// `gemv_q8_rows_f32x_split_f16`: the same kernel over f16 block scales.
    q8_rows_f32x_split_f16: kernel.Function,
    q8_qsplit_f32x: kernel.Function,
    /// `gemv_q8_qsplit_f32x_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_qsplit_f32x_f16: kernel.Function,
    /// The row-batched form of `q8_qsplit_f32x`: the interleaved `q_proj` over
    /// `m` f32 activation rows in one launch.
    q8_qsplit_f32x_rows: kernel.Function,
    /// `gemv_q8_qsplit_f32x_rows_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_qsplit_f32x_rows_f16: kernel.Function,
    q8_pair_f32x: kernel.Function,
    /// `gemv_q8_pair_f32x_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_pair_f32x_f16: kernel.Function,
    /// The shared expert's gate/up pair and `moe_silu_mul` in one launch.
    q8_pair_f32x_silu: kernel.Function,
    /// The f16-scale spelling of `gemv_q8_pair_f32x_silu`.
    q8_pair_f32x_silu_f16: kernel.Function,
    /// `gemv_q8_pair_f32x` over `rows` activation rows in one launch, the
    /// `k + 1`-row verify form.
    q8_pair_f32x_rows: kernel.Function,
    /// `gemv_q8_pair_f32x_rows_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_pair_f32x_rows_f16: kernel.Function,
    /// `gemv_q8_pair_f32x_rows_split`: the split grid of the paired rows form -
    /// `split_rows_per_block` (eight) output rows a block on a 64-thread block,
    /// for the shared expert's 640-row `gate`/`up` pair.
    q8_pair_f32x_rows_split: kernel.Function,
    /// `gemv_q8_pair_f32x_rows_split_f16`: the same kernel over f16 block
    /// scales.
    q8_pair_f32x_rows_split_f16: kernel.Function,
    q8_rows_tiled_f32x: kernel.Function,
    /// `gemv_q8_rows_tiled_f32x_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_rows_tiled_f32x_f16: kernel.Function,
    q8_rows_mma: kernel.Function,
    /// `gemv_q8_rows_mma_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_rows_mma_f16: kernel.Function,
    q8_rows_mma_f32x: kernel.Function,
    /// `gemv_q8_rows_mma_f32x_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_rows_mma_f32x_f16: kernel.Function,
    q8_rows_mma_staged_f32x: kernel.Function,
    /// `gemv_q8_rows_mma_staged_f32x_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_rows_mma_staged_f32x_f16: kernel.Function,
    q8_rows_mma_staged: kernel.Function,
    /// `gemv_q8_rows_mma_staged_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_rows_mma_staged_f16: kernel.Function,
    q8_rows_mma32_staged_f32x: kernel.Function,
    /// `gemv_q8_rows_mma32_staged_f32x_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_rows_mma32_staged_f32x_f16: kernel.Function,
    q8_rows_mma32_staged: kernel.Function,
    /// `gemv_q8_rows_mma32_staged_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_rows_mma32_staged_f16: kernel.Function,
    /// The same two tiles with their scales fetched eight contraction blocks at
    /// a time. Byte-identical products; 0.56x the L2 read traffic.
    q8_rows_mma32_batched_f32x: kernel.Function,
    /// `gemv_q8_rows_mma32_batched_f32x_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_rows_mma32_batched_f32x_f16: kernel.Function,
    q8_rows_mma32_batched: kernel.Function,
    /// `gemv_q8_rows_mma32_batched_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_rows_mma32_batched_f16: kernel.Function,
    /// The f32 tile over a **group of heads of one parity** - the interleaved
    /// `q_proj`'s query (or gate) blocks of `n / head_rows` consecutive heads in
    /// one launch, weight rows `head_rows` apart. Byte-identical products; a
    /// 512-block grid instead of a 128-block one.
    q8_rows_mma32_headgroup_batched_f32x: kernel.Function,
    /// `gemv_q8_rows_mma32_headgroup_batched_f32x_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_rows_mma32_headgroup_batched_f32x_f16: kernel.Function,
    /// The **small-N** tile: 16 token rows x 8 output rows a warp, for the
    /// verify's 2..9 rows (`INFERNO_Q8_ROWS_MMA`). Same arithmetic and same
    /// `Q8_1` activation as the prefill tile, re-tiled; its products are
    /// bit-identical to `gemv_q8_rows_mma32_staged(_f32x)` on the same rows.
    q8_rows_mma32_small_f32x: kernel.Function,
    /// `gemv_q8_rows_mma32_small_f32x_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_rows_mma32_small_f32x_f16: kernel.Function,
    q8_rows_mma32_small: kernel.Function,
    /// `gemv_q8_rows_mma32_small_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_rows_mma32_small_f16: kernel.Function,
    /// The **fold-free** arm: one int32 accumulator over the whole `k` and one
    /// scale multiply at the end, over the per-row layout
    /// (`dense_int8.foldfreeEnabled`). It changes the dense weights' arithmetic
    /// and owes a KLD arm; `INFERNO_DENSE_INT8_FOLDFREE` is the switch.
    q8_rows_foldfree_batched_f32x: kernel.Function,
    /// `gemv_q8_rows_foldfree_batched_f32x_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_rows_foldfree_batched_f32x_f16: kernel.Function,
    q8_rows_foldfree_batched: kernel.Function,
    /// `gemv_q8_rows_foldfree_batched_f16`: the same kernel over f16 block scales, the
    /// `INFERNO_Q8_SCALES_F16` arm's entry (`dense_int8.scalesF16Enabled`).
    q8_rows_foldfree_batched_f16: kernel.Function,
    /// The per-row activation quantisers those two tiles' plane comes from: one
    /// FP32 scale a row instead of one a 32-element block.
    q8_quantize_rows_foldfree_bf16: kernel.Function,
    q8_quantize_rows_foldfree_f32: kernel.Function,
    q8_quantize_rows_bf16: kernel.Function,
    q8_quantize_rows_f32: kernel.Function,
    bf16: kernel.Function,
    bf16_rows: kernel.Function,
    bf16_rows_split: kernel.Function,
    bf16_rows_tiled: kernel.Function,
    bf16_rows_tiled_f32: kernel.Function,
    bf16_rows_f32: kernel.Function,
    stream_read: kernel.Function,

    /// Loads the module and resolves every entry point.
    pub fn load() kernel.KernelError!Kernels {
        const image = embeddedCubin("gemv") orelse
            return kernel.KernelError.module_load_failed;
        const module = try kernel.Module.load(image);
        errdefer module.unload();
        assert(module.handle != null);

        const loaded: Kernels = .{
            .module = module,
            .nvfp4 = try module.function("gemv_nvfp4_bf16"),
            .nvfp4_batch = try module.function("gemv_nvfp4_bf16_batch"),
            .nvfp4_f32 = try module.function("gemv_nvfp4_f32"),
            .nvfp4_f32_split = try module.function("gemv_nvfp4_f32_split"),
            .nvfp4_f32_split_rows = try module.function("gemv_nvfp4_f32_split_rows"),
            .nvfp4_f32_split_rows_tiled = try module.function("gemv_nvfp4_f32_split_rows_tiled"),
            .nvfp4_f32_split_grouped = try module.function("gemv_nvfp4_f32_split_grouped"),
            .nvfp4_f32_split_grouped_gate_up = try module.function("gemv_nvfp4_f32_split_grouped_gate_up"),
            .nvfp4_f32_split_grouped_rows = try module.function("gemv_nvfp4_f32_split_grouped_rows"),
            .nvfp4_f32_split_grouped_gate_up_rows = try module.function("gemv_nvfp4_f32_split_grouped_gate_up_rows"),
            .nvfp4_f32_split_grouped_rows_counted = try module.function("gemv_nvfp4_f32_split_grouped_rows_counted"),
            .nvfp4_f32_split_grouped_gate_up_rows_counted = try module.function("gemv_nvfp4_f32_split_grouped_gate_up_rows_counted"),
            .fp8_blockwise = try module.function("gemv_fp8_blockwise_bf16"),
            .fp8_blockwise_grouped_gate_up_rows = try module.function("gemv_fp8_blockwise_grouped_gate_up_rows"),
            .fp8_blockwise_grouped_rows = try module.function("gemv_fp8_blockwise_grouped_rows"),
            .fp8_blockwise_route_resolve = try module.function("gemv_fp8_blockwise_route_resolve"),
            .fp8_rows = try module.function("gemv_fp8_rows"),
            .fp8_rows_f32 = try module.function("gemv_fp8_rows_f32"),
            .fp8_rows_f32x = try module.function("gemv_fp8_rows_f32x"),
            .fp8_rows_tiled = try module.function("gemv_fp8_rows_tiled"),
            .fp8_rows_tiled_f32 = try module.function("gemv_fp8_rows_tiled_f32"),
            .fp8_rows_tiled_f32x = try module.function("gemv_fp8_rows_tiled_f32x"),
            .fp8_rows_hmma = try module.function("gemv_fp8_rows_hmma"),
            .fp8_rows_hmma_f32x = try module.function("gemv_fp8_rows_hmma_f32x"),
            .fp8_qsplit_f32x = try module.function("gemv_fp8_qsplit_f32x"),
            .fp8_pair_f32x = try module.function("gemv_fp8_pair_f32x"),
            .q8_rows = try module.function("gemv_q8_rows"),
            .q8_rows_f16 = try module.function("gemv_q8_rows_f16"),
            .q8_pair_rows = try module.function("gemv_q8_pair_rows"),
            .q8_pair_rows_f16 = try module.function("gemv_q8_pair_rows_f16"),
            .q8_rows_f32 = try module.function("gemv_q8_rows_f32"),
            .q8_rows_f32_f16 = try module.function("gemv_q8_rows_f32_f16"),
            .q8_rows_tiled = try module.function("gemv_q8_rows_tiled"),
            .q8_rows_tiled_f16 = try module.function("gemv_q8_rows_tiled_f16"),
            .q8_rows_tiled_f32 = try module.function("gemv_q8_rows_tiled_f32"),
            .q8_rows_tiled_f32_f16 = try module.function("gemv_q8_rows_tiled_f32_f16"),
            .q8_rows_shared_f32 = try module.function("gemv_q8_rows_shared_f32"),
            .q8_rows_shared_f32_f16 = try module.function("gemv_q8_rows_shared_f32_f16"),
            .q8_rows_shared = try module.function("gemv_q8_rows_shared"),
            .q8_rows_shared_f16 = try module.function("gemv_q8_rows_shared_f16"),
            .q8_rows_shared_m3 = try module.function("gemv_q8_rows_shared_m3"),
            .q8_rows_shared_m3_f16 = try module.function("gemv_q8_rows_shared_m3_f16"),
            .q8_rows_shared_m3_16 = try module.function("gemv_q8_rows_shared_m3_16"),
            .q8_rows_shared_m3_16_f16 = try module.function("gemv_q8_rows_shared_m3_16_f16"),
            .q8_qsplit_f32x_shared = try module.function("gemv_q8_qsplit_f32x_shared"),
            .q8_qsplit_f32x_shared_f16 = try module.function("gemv_q8_qsplit_f32x_shared_f16"),
            .q8_qsplit_f32x_shared_rows2 = try module.function("gemv_q8_qsplit_f32x_shared_rows2"),
            .q8_qsplit_f32x_shared_rows2_f16 = try module.function("gemv_q8_qsplit_f32x_shared_rows2_f16"),
            .q8_rows_f32x = try module.function("gemv_q8_rows_f32x"),
            .q8_rows_f32x_f16 = try module.function("gemv_q8_rows_f32x_f16"),
            .q8_rows_f32x_shared_rows2 = try module.function("gemv_q8_rows_f32x_shared_rows2"),
            .q8_rows_f32x_shared_rows2_f16 = try module.function("gemv_q8_rows_f32x_shared_rows2_f16"),
            .q8_rows_f32x_shared_rows2_8 = try module.function("gemv_q8_rows_f32x_shared_rows2_8"),
            .q8_rows_f32x_shared_rows2_8_f16 = try module.function("gemv_q8_rows_f32x_shared_rows2_8_f16"),
            .q8_rows_f32x_split = try module.function("gemv_q8_rows_f32x_split"),
            .q8_rows_f32x_split_f16 = try module.function("gemv_q8_rows_f32x_split_f16"),
            .q8_qsplit_f32x = try module.function("gemv_q8_qsplit_f32x"),
            .q8_qsplit_f32x_f16 = try module.function("gemv_q8_qsplit_f32x_f16"),
            .q8_qsplit_f32x_rows = try module.function("gemv_q8_qsplit_f32x_rows"),
            .q8_qsplit_f32x_rows_f16 = try module.function("gemv_q8_qsplit_f32x_rows_f16"),
            .q8_pair_f32x = try module.function("gemv_q8_pair_f32x"),
            .q8_pair_f32x_f16 = try module.function("gemv_q8_pair_f32x_f16"),
            .q8_pair_f32x_silu = try module.function("gemv_q8_pair_f32x_silu"),
            .q8_pair_f32x_silu_f16 = try module.function("gemv_q8_pair_f32x_silu_f16"),
            .q8_pair_f32x_rows = try module.function("gemv_q8_pair_f32x_rows"),
            .q8_pair_f32x_rows_f16 = try module.function("gemv_q8_pair_f32x_rows_f16"),
            .q8_pair_f32x_rows_split = try module.function("gemv_q8_pair_f32x_rows_split"),
            .q8_pair_f32x_rows_split_f16 = try module.function("gemv_q8_pair_f32x_rows_split_f16"),
            .q8_rows_tiled_f32x = try module.function("gemv_q8_rows_tiled_f32x"),
            .q8_rows_tiled_f32x_f16 = try module.function("gemv_q8_rows_tiled_f32x_f16"),
            .q8_rows_mma = try module.function("gemv_q8_rows_mma"),
            .q8_rows_mma_f16 = try module.function("gemv_q8_rows_mma_f16"),
            .q8_rows_mma_f32x = try module.function("gemv_q8_rows_mma_f32x"),
            .q8_rows_mma_f32x_f16 = try module.function("gemv_q8_rows_mma_f32x_f16"),
            .q8_rows_mma_staged_f32x = try module.function("gemv_q8_rows_mma_staged_f32x"),
            .q8_rows_mma_staged_f32x_f16 = try module.function("gemv_q8_rows_mma_staged_f32x_f16"),
            .q8_rows_mma_staged = try module.function("gemv_q8_rows_mma_staged"),
            .q8_rows_mma_staged_f16 = try module.function("gemv_q8_rows_mma_staged_f16"),
            .q8_rows_mma32_staged_f32x = try module.function("gemv_q8_rows_mma32_staged_f32x"),
            .q8_rows_mma32_staged_f32x_f16 = try module.function("gemv_q8_rows_mma32_staged_f32x_f16"),
            .q8_rows_mma32_staged = try module.function("gemv_q8_rows_mma32_staged"),
            .q8_rows_mma32_staged_f16 = try module.function("gemv_q8_rows_mma32_staged_f16"),
            .q8_rows_mma32_batched_f32x = try module.function("gemv_q8_rows_mma32_batched_f32x"),
            .q8_rows_mma32_batched_f32x_f16 = try module.function("gemv_q8_rows_mma32_batched_f32x_f16"),
            .q8_rows_mma32_batched = try module.function("gemv_q8_rows_mma32_batched"),
            .q8_rows_mma32_batched_f16 = try module.function("gemv_q8_rows_mma32_batched_f16"),
            .q8_rows_mma32_headgroup_batched_f32x = try module.function("gemv_q8_rows_mma32_headgroup_batched_f32x"),
            .q8_rows_mma32_headgroup_batched_f32x_f16 = try module.function("gemv_q8_rows_mma32_headgroup_batched_f32x_f16"),
            .q8_rows_mma32_small_f32x = try module.function("gemv_q8_rows_mma32_small_f32x"),
            .q8_rows_mma32_small_f32x_f16 = try module.function("gemv_q8_rows_mma32_small_f32x_f16"),
            .q8_rows_mma32_small = try module.function("gemv_q8_rows_mma32_small"),
            .q8_rows_mma32_small_f16 = try module.function("gemv_q8_rows_mma32_small_f16"),
            .q8_rows_foldfree_batched_f32x = try module.function("gemv_q8_rows_foldfree_batched_f32x"),
            .q8_rows_foldfree_batched_f32x_f16 = try module.function("gemv_q8_rows_foldfree_batched_f32x_f16"),
            .q8_rows_foldfree_batched = try module.function("gemv_q8_rows_foldfree_batched"),
            .q8_rows_foldfree_batched_f16 = try module.function("gemv_q8_rows_foldfree_batched_f16"),
            .q8_quantize_rows_foldfree_bf16 = try module.function("gemv_q8_quantize_rows_foldfree_bf16"),
            .q8_quantize_rows_foldfree_f32 = try module.function("gemv_q8_quantize_rows_foldfree_f32"),
            .q8_quantize_rows_bf16 = try module.function("gemv_q8_quantize_rows_bf16"),
            .q8_quantize_rows_f32 = try module.function("gemv_q8_quantize_rows_f32"),
            .bf16 = try module.function("gemv_bf16"),
            .bf16_rows = try module.function("gemv_bf16_rows"),
            .bf16_rows_split = try module.function("gemv_bf16_rows_split"),
            .bf16_rows_tiled = try module.function("gemv_bf16_rows_tiled"),
            .bf16_rows_tiled_f32 = try module.function("gemv_bf16_rows_tiled_f32"),
            .bf16_rows_f32 = try module.function("gemv_bf16_rows_f32"),
            .stream_read = try module.function("gemv_stream_read"),
        };
        assert(loaded.module.handle != null);
        return loaded;
    }

    pub fn unload(kernels: *const Kernels) void {
        assert(kernels.module.handle != null);
        assert(@intFromPtr(kernels.module.handle) != 0);

        kernels.module.unload();
    }
};

/// Rows per launch for `n` output rows at `rows` rows per block; the kernel
/// bounds-checks the last block, which may cover rows the matrix does not have.
fn gridRows(n: u32, rows: u32) u32 {
    assert(n > 0);
    assert(rows > 0);

    const blocks = (n + rows - 1) / rows;
    assert(blocks > 0);
    assert(blocks <= n);
    return blocks;
}

/// Blocks a grouped decode launch aims its grid at: the blocks one multiprocessor
/// holds of a 256-thread, 40-register block (`gemv_nvfp4_f32_split_grouped`,
/// measured 6 blocks/SM) on the 36-SM card this engine runs on - 216 slots, so a
/// grid at this size is one wave and every pass a block runs is paid for by
/// weights streamed rather than by a prologue.
const grouped_target_blocks: u32 = 6 * 36;

/// The same for `gemv_nvfp4_f32_split_grouped_gate_up`, which holds two weight
/// streams and two accumulators: 72 registers a thread, so a multiprocessor
/// holds 3 of its 256-thread blocks - 108 slots, and a 200-block one-pass grid
/// was 1.85 waves whose 92-block tail cost 8 % (48.5 -> 45.0 us on the gate/up
/// shape, `tools/bench/gemv_nvfp4_routed_stream.cu`). Two passes a block lands
/// that launch on 100 blocks, one wave.
const grouped_fused_target_blocks: u32 = 3 * 36;

/// Row-block passes a block of a grouped decode kernel runs: the smallest
/// divisor of `row_blocks` whose grid `(row_blocks / passes) * group_count`
/// still fits the *kernel's own* resident blocks (`target_blocks`), or
/// `row_blocks` when no divisor does.
///
/// A divisor, because the kernel's passes are a grid stride: `row_blocks` not
/// divisible by the pass count leaves some blocks with one more pass than
/// others and the grid waits for the longest - measured on the decode down
/// (80 row blocks, 10 groups) at 300.6 GB/s for a 2.5-pass grid against 349.1
/// for the four-pass one.
fn groupedRowBlockPasses(row_blocks: u32, group_count: u32, target_blocks: u32) u32 {
    assert(row_blocks > 0);
    assert(group_count > 0);
    assert(target_blocks > 0);

    var passes: u32 = 1;
    while (passes < row_blocks) : (passes += 1) {
        if (row_blocks % passes != 0) continue;
        const blocks: u64 = @as(u64, row_blocks / passes) * group_count;
        if (blocks <= target_blocks) return passes;
    }
    assert(passes == row_blocks);
    return passes;
}

/// Row-block passes a **row-batched** grouped launch runs (the verify rows
/// kernels, not the single-row grouped ones `groupedRowBlockPasses` sizes).
///
/// The single-row launchers aim their grid at the kernel's *resident blocks*
/// because each block stages one activation row once and the grid was tuned to
/// one wave. The row-batched kernels measured the opposite way at the verify
/// shapes (the route union: 16 / 21 / 25 groups at rows 2 / 3 / 5): a
/// resident-block grid leaves small tail waves (80 blocks on 72 resident
/// slots, 105 on 72, 200 on 108) and reads 355 / 374 / 318 GB/s nominal on the
/// fused gate/up and 347 / 363 / 244 GB/s on the down; a full grid - one row
/// block a block for gate/up, and four passes a block below 21 groups or two
/// at 21 or more for down - reads 428 / 439 / 394 and 411 / 391 / 331 GB/s
/// nominal (eight cold replicas per launch in the lane's standalone bench, so
/// the weights cannot sit in the 32 MB L2).
///
/// It is a pure scheduling choice: a block computes the same row blocks of the
/// same group in the same order either way, so every output word is unchanged.
fn groupedRowsPasses(gate_up: bool, row_blocks: u32, group_count: u32) u32 {
    assert(row_blocks > 0);
    assert(group_count > 0);

    // Gate/up: one row block a block (`row_blocks` = 20 at the model's shape),
    // so the grid is 20 x group_count blocks and every block stages its rows
    // once for one row block.
    if (gate_up) return 1;
    // Down: 80 row blocks at the model's shape. Four passes (20 blocks a
    // group) is the two-row union's optimum; from 21 groups (three rows and
    // wider) two passes (40 a group) cuts the tail imbalance the m = 3/4
    // groups' longer bodies create. A shape the chosen pass count does not
    // divide keeps the full grid rather than an uneven one.
    const wanted: u32 = if (group_count >= 21) 2 else 4;
    if (row_blocks % wanted == 0) return wanted;
    return 1;
}

/// Token passes a tiled launch runs: the fast axis of its grid.
fn gridTokenPasses(m: u32) u32 {
    assert(m > 0);

    const passes = (m + tile_tokens - 1) / tile_tokens;
    assert(passes > 0);
    assert(passes <= m);
    return passes;
}

/// A sub-view of a device buffer beginning `offset` bytes in.
fn viewAfter(buffer: cuda_context.DeviceBuffer, offset: u64) cuda_context.DeviceBuffer {
    assert(offset < buffer.bytes);
    assert(offset % vector_alignment == 0);

    const view: cuda_context.DeviceBuffer = .{
        .pointer = buffer.pointer + offset,
        .bytes = buffer.bytes - offset,
    };
    assert(view.bytes > 0);
    return view;
}

/// Asserts every precondition of the NVFP4 kernels: shape contract, `uint4`
/// alignment and buffer capacity.
fn checkNvfp4Buffers(
    weight_packed: *const cuda_context.DeviceBuffer,
    weight_scales: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    shape: Shape,
    batch: u32,
) void {
    assert(shape.n > 0);
    assert(shape.n % lanes_per_row == 0);
    assert(shape.k > 0);
    assert(shape.k % nvfp4_block_elems == 0);
    assert(batch > 0);
    assert(batch <= max_decode_batch);

    assert(weight_packed.pointer % vector_alignment == 0);
    assert(x.pointer % vector_alignment == 0);
    assert(y.pointer % vector_alignment == 0);
    assert(weight_packed.bytes >= @as(u64, shape.n) * (shape.k / 2));
    assert(weight_scales.bytes >=
        @as(u64, shape.n) * (shape.k / nvfp4_block_elems));
    assert(x.bytes >= @as(u64, batch) * shape.k * bf16_bytes);
    assert(y.bytes >= @as(u64, batch) * shape.n * bf16_bytes);
}

/// Launches `gemv_nvfp4_bf16`: one NVFP4 weight matrix against one activation
/// row, `y[o] = sum_k x[k] * dequant(w[o, k])`.
pub fn launchGemvNvfp4(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight_packed: *const cuda_context.DeviceBuffer,
    weight_scales: *const cuda_context.DeviceBuffer,
    weight_scale_2: f32,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    n: u32,
    k: u32,
) kernel.KernelError!void {
    assert(n > 0);
    assert(k > 0);
    assert(@intFromPtr(stream.handle) != 0);

    const shape: Shape = .{ .n = n, .k = k };
    checkNvfp4Buffers(weight_packed, weight_scales, x, y, shape, 1);

    var packed_arg = weight_packed.pointer;
    var scales_arg = weight_scales.pointer;
    var scale_2_arg = weight_scale_2;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(n);
    var k_arg: c_int = @intCast(k);
    var parameters = [_]?*anyopaque{
        @ptrCast(&packed_arg),
        @ptrCast(&scales_arg),
        @ptrCast(&scale_2_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
    };
    assert(parameters.len == 7);

    try kernels.nvfp4.launch(
        .{ gridRows(n, rows_per_block), 1, 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_nvfp4_bf16_batch`: one weight matrix against `batch`
/// activation rows, so a batched decode re-reads no weights.
pub fn launchGemvNvfp4Batch(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight_packed: *const cuda_context.DeviceBuffer,
    weight_scales: *const cuda_context.DeviceBuffer,
    weight_scale_2: f32,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    n: u32,
    k: u32,
    batch: u32,
) kernel.KernelError!void {
    assert(n > 0);
    assert(k > 0);
    assert(batch > 0);
    assert(batch <= max_decode_batch);

    const shape: Shape = .{ .n = n, .k = k };
    checkNvfp4Buffers(weight_packed, weight_scales, x, y, shape, batch);

    var packed_arg = weight_packed.pointer;
    var scales_arg = weight_scales.pointer;
    var scale_2_arg = weight_scale_2;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(n);
    var k_arg: c_int = @intCast(k);
    var batch_arg: c_int = @intCast(batch);
    var parameters = [_]?*anyopaque{
        @ptrCast(&packed_arg),
        @ptrCast(&scales_arg),
        @ptrCast(&scale_2_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&batch_arg),
    };
    assert(parameters.len == 8);

    try kernels.nvfp4_batch.launch(
        .{ gridRows(n, rows_per_block), 1, 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_nvfp4_f32`: one NVFP4 weight matrix against one **f32**
/// activation row, into one f32 output row, weights in the checkpoint's own
/// row-major layout (no repack). This is the NVFP4 slab MoE's product: the
/// loaded forward's activations and products are f32, and its weights are the
/// tier's packed slab, so the BF16 entry points above would each add a rounding
/// the reference path does not make.
///
/// This is the full-width grid: `rows_per_block` output rows per block. It is
/// the grid every earlier measurement of this kernel was taken on, and the one
/// `the split f32 nvfp4 gemv is bit-identical to the whole-block grid` compares
/// the split against; the model's slab path launches
/// `launchGemvNvfp4F32Split` instead.
///
/// `k % 32 == 0` is this kernel's contract (the aligned `uint4` weight load);
/// every matrix of this model satisfies it (2560 and 640).
pub fn launchGemvNvfp4F32(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight_packed: *const cuda_context.DeviceBuffer,
    weight_scales: *const cuda_context.DeviceBuffer,
    weight_scale_2: f32,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    n: u32,
    k: u32,
) kernel.KernelError!void {
    try emitGemvNvfp4F32(
        kernels.nvfp4_f32,
        rows_per_block,
        block_threads,
        stream,
        weight_packed,
        weight_scales,
        weight_scale_2,
        x,
        y,
        n,
        k,
    );
}

/// Launches `gemv_nvfp4_f32_split`: the same product, the same arithmetic and
/// the same bytes out, on `split_rows_per_block` output rows per block.
///
/// I-065 audit (device events, one token, 48 layers, 2026-12-02): the class is
/// the second-largest of the decode step — 960 launches of an expert's 640x2560
/// gate and up (921 KB each) plus 480 of its 2560x640 down, 22.2 ms of a 74.3 ms
/// GPU step. This split was made on the theory that the block count was the
/// cost, because `rows_per_block` is 32 rows and 640 rows make 20 blocks on a
/// 36-SM card. **Measured: 16.8 -> 15.4 us (gate/up) and 12.8 -> 12.5 us (down),
/// i.e. the class went 22.25 -> 20.78 ms and the theory was mostly wrong** — a
/// further 4x the blocks bought nothing, and prefetching the weight loads was
/// 2.1 us slower. What the data points at is the activation side (32 scalar
/// loads per unit, `kernels/gemv.cu` has the numbers).
///
/// What survives regardless is the correctness property: a row is computed by
/// eight lanes whose k-strided accumulator never leaves the row, and
/// `row_slot`'s only job is to say which block a row belongs to, so putting
/// fewer rows in a block is a pure grid change — `n / 8` blocks instead of
/// `n / 32`, every output bit-identical (pinned by `the split f32 nvfp4 gemv is
/// bit-identical to the whole-block grid`). The model's slab GEMV is a one-row
/// product at every token count, so it takes this grid at decode *and* prefill:
/// a 448-token prefill chunk measured 22,423 -> 21,608 ms with the gate removed.
pub fn launchGemvNvfp4F32Split(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight_packed: *const cuda_context.DeviceBuffer,
    weight_scales: *const cuda_context.DeviceBuffer,
    weight_scale_2: f32,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    n: u32,
    k: u32,
) kernel.KernelError!void {
    try emitGemvNvfp4F32(
        kernels.nvfp4_f32_split,
        split_rows_per_block,
        split_block_threads,
        stream,
        weight_packed,
        weight_scales,
        weight_scale_2,
        x,
        y,
        n,
        k,
    );
}

/// Launches `gemv_nvfp4_f32_split_rows`: the **row-batched** split GEMV, `m`
/// activation rows through one weight matrix in one launch, each row's product
/// written where `y_rows` says.
///
/// The single-row `launchGemvNvfp4F32Split` is the same arithmetic per row (the
/// kernel calls the same block function), so this is a launch-count lever and
/// nothing else: `m` launch pairs collapse to one. The routed MoE passes the
/// rows that route to an expert as `x_rows` (their row in `stream_in`) and their
/// destinations as `y_rows` (their row in `moe_expert_out`), which is what lets
/// the products land at `(combine_row * tokens + token) * hidden` - the addresses
/// the per-pair path wrote - without a reordering pass.
///
/// `x_rows`/`y_rows` are `u32` row indices; passing null for `y_rows` uses
/// `y_row_stride`, which is the `[gate | up]` interleave (`2 * b` and
/// `2 * b + 1`). `x.bytes` must cover every row `x_rows` names, and with `y_rows`
/// every destination row must be inside `y.bytes`; the caller owns those bounds
/// because only it knows the indices.
pub fn launchGemvNvfp4F32SplitRows(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight_packed: *const cuda_context.DeviceBuffer,
    weight_scales: *const cuda_context.DeviceBuffer,
    weight_scale_2: f32,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    n: u32,
    k: u32,
    m: u32,
) kernel.KernelError!void {
    assert(n > 0);
    assert(k > 0);
    assert(m > 0);
    assert(@intFromPtr(stream.handle) != 0);

    assert(n % lanes_per_row == 0);
    assert(k % 32 == 0);
    assert(weight_scale_2 > 0);
    assert(y_row_stride > 0);
    assert(weight_packed.pointer % vector_alignment == 0);
    assert(weight_scales.pointer % vector_alignment == 0);
    assert(x.pointer % vector_alignment == 0);
    assert(weight_packed.bytes >= @as(u64, n) * (k / 2));
    assert(weight_scales.bytes >= @as(u64, n) * (k / nvfp4_block_elems));
    assert(x.bytes >= @as(u64, k) * f32_bytes);
    if (x_rows) |rows| {
        assert(rows.bytes >= @as(u64, m) * @sizeOf(u32));
    }
    if (y_rows) |rows| {
        // Every destination row is the caller's, so the only bound this can
        // state is the one-row minimum; `exec` asserts the rest against the
        // combine layout when it builds the rows.
        assert(rows.bytes >= @as(u64, m) * @sizeOf(u32));
        assert(y.bytes >= @as(u64, n) * f32_bytes);
    } else {
        assert(y_row_stride >= 1);
        assert(y.bytes >= ((@as(u64, m) - 1) * y_row_stride + 1) * n * f32_bytes);
    }

    var packed_arg = weight_packed.pointer;
    var scales_arg = weight_scales.pointer;
    var scale_2_arg = weight_scale_2;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(n);
    var k_arg: c_int = @intCast(k);
    var m_arg: c_int = @intCast(m);
    var x_rows_arg: u64 = if (x_rows) |rows| rows.pointer else 0;
    var y_rows_arg: u64 = if (y_rows) |rows| rows.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var parameters = [_]?*anyopaque{
        @ptrCast(&packed_arg),
        @ptrCast(&scales_arg),
        @ptrCast(&scale_2_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&m_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
    };
    assert(parameters.len == 11);

    try kernels.nvfp4_f32_split_rows.launch(
        .{ gridRows(n, split_rows_per_block), m, 1 },
        .{ split_block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_nvfp4_f32_split_grouped`: **one launch for `group_count`
/// projections**, each group being a different expert's matrix over its own
/// activation row.
///
/// This is the routed decode's launch-shape lever. The per-expert form issues
/// one launch per (layer, expert, projection) - 1,440 per token, 80 blocks each
/// at the 640x2560 gate and up, i.e. 2.2 blocks per SM - and the same bytes with
/// ten experts' weights in one launch measured **1.91x** (95.7 GB/s for ten
/// launches of n=640 against 182.9 GB/s for one of n=6400, paired in one
/// process on cold copies).
///
/// The arithmetic does not move: the kernel runs `gemv_nvfp4_f32_rows_block` with
/// the same warps and `blockIdx.x`, so each group's output is `gemv_nvfp4_f32_split`'s
/// word for the same operands (`the grouped f32 nvfp4 gemv is bit-identical to
/// one launch per expert`). What the caller owns is every address: `groups` is
/// a host-built `F32Group` table, one record per expert, and the pointers in it
/// must be valid for the whole projection's grid.
///
/// Two launch parameters are the kernel's, not a tuning choice of the caller:
/// the full-width block (32 rows) and the per-group activation stage it needs in
/// dynamic shared memory, `(k / 32) * 36` floats. The kernel reads `k` only, so
/// `nvfp4StageBytes(k)` and the kernel's own index arithmetic cannot disagree;
/// a launch that under-declares it is an out-of-bounds write.
///
/// The grid's `.x` is this launcher's: `groupedRowBlockPasses` row-block passes
/// per block, so the kernel loops over its row blocks off one activation stage
/// and the grid lands on the card's resident blocks. Every row is computed by
/// the same block of eight lanes whichever pass reaches it, so the grid is a
/// pure scheduling choice and the output is bit-identical.
pub fn launchGemvNvfp4F32SplitGrouped(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    groups: *const cuda_context.DeviceBuffer,
    n: u32,
    k: u32,
    group_count: u32,
) kernel.KernelError!void {
    assert(n > 0);
    assert(k > 0);
    assert(group_count > 0);
    assert(@intFromPtr(stream.handle) != 0);

    assert(n % lanes_per_row == 0);
    assert(k % 32 == 0);
    assert(groups.pointer % @alignOf(F32Group) == 0);
    assert(groups.bytes >= @as(u64, group_count) * f32_group_bytes);

    var groups_arg = groups.pointer;
    var n_arg: c_int = @intCast(n);
    var k_arg: c_int = @intCast(k);
    var parameters = [_]?*anyopaque{
        @ptrCast(&groups_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
    };
    assert(parameters.len == 3);

    const row_blocks = gridRows(n, rows_per_block);
    const passes = groupedRowBlockPasses(row_blocks, group_count, grouped_target_blocks);
    try kernels.nvfp4_f32_split_grouped.launch(
        .{ gridRows(row_blocks, passes), group_count, 1 },
        .{ block_threads, 1, 1 },
        nvfp4StageBytes(k),
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_nvfp4_f32_split_grouped_gate_up`: **one launch for
/// `group_count` experts' gate and up projections and the `silu(gate) * up`
/// that follows them**, which the routed decode otherwise runs as a grouped
/// gate launch, a grouped up launch and a `moe_silu_mul`.
///
/// The record is a `F32GroupPair` per expert, so what the caller owns is the
/// same list of addresses twice over; `groups` must stay valid for the whole
/// launch. The block and the dynamic shared-memory stage are
/// `launchGemvNvfp4F32SplitGrouped`'s, over the same `n` (one matrix's output
/// rows) and `k`; the grid is sized by `groupedRowBlockPasses` against *this*
/// kernel's resident blocks (`grouped_fused_target_blocks`), which is 3 blocks
/// a multiprocessor for its 72 registers, so the decode gate/up launch runs
/// two passes a block on 100 blocks - one wave.
///
/// The arithmetic is `gemv_nvfp4_f32_split_grouped`'s twice plus the epilogue
/// `moe_silu_mul` spells, so every destination word is that kernel's and
/// `moe_silu_mul`'s word for the same operands - the test `the fused gate/up
/// nvfp4 gemv is bit-identical to the two launches plus moe_silu_mul` compares
/// them over three shapes.
pub fn launchGemvNvfp4F32SplitGroupedGateUp(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    groups: *const cuda_context.DeviceBuffer,
    n: u32,
    k: u32,
    group_count: u32,
) kernel.KernelError!void {
    assert(n > 0);
    assert(k > 0);
    assert(group_count > 0);
    assert(@intFromPtr(stream.handle) != 0);

    assert(n % lanes_per_row == 0);
    assert(k % 32 == 0);
    assert(groups.pointer % @alignOf(F32GroupPair) == 0);
    assert(groups.bytes >= @as(u64, group_count) * f32_group_pair_bytes);

    var groups_arg = groups.pointer;
    var n_arg: c_int = @intCast(n);
    var k_arg: c_int = @intCast(k);
    var parameters = [_]?*anyopaque{
        @ptrCast(&groups_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
    };
    assert(parameters.len == 3);

    const row_blocks = gridRows(n, rows_per_block);
    const passes =
        groupedRowBlockPasses(row_blocks, group_count, grouped_fused_target_blocks);
    try kernels.nvfp4_f32_split_grouped_gate_up.launch(
        .{ gridRows(row_blocks, passes), group_count, 1 },
        .{ block_threads, 1, 1 },
        nvfp4StageBytes(k),
        stream.handle,
        parameters[0..],
    );
}

/// Dynamic shared bytes `gemv_nvfp4_f32_split_grouped` stages one group's
/// activation row in: `(k / 32)` units at `nvfp4StageStride` floats each.
///
/// The stride is the kernel's (`nvfp4_stage_stride`): 32 plus 4 of padding, so
/// the eight lanes of a row land on eight different banks. It is not free to
/// shrink - a 32-float stride measured 167.2 GB/s against 329.1.
pub fn nvfp4StageBytes(k: u32) u32 {
    assert(k > 0);
    assert(k % nvfp4UnitElems == 0);
    const floats: u32 = (k / nvfp4UnitElems) * nvfp4StageStride;
    const bytes: u64 = @as(u64, floats) * f32_bytes;
    assert(bytes > 0);
    assert(bytes <= std.math.maxInt(u32));
    return @intCast(bytes);
}

/// Dynamic shared bytes the **row-batched** grouped kernels stage a group's
/// rows in: `rows` of `nvfp4StageBytes(k)`. The launch declares the tile's
/// bytes; a group with fewer rows uses a prefix of them, and one with more
/// loops a tile at a time.
///
pub fn nvfp4StageRowsBytes(k: u32, rows: u32) u32 {
    assert(rows > 0);

    const bytes: u64 = @as(u64, rows) * nvfp4StageBytes(k);
    assert(bytes > 0);
    assert(bytes <= std.math.maxInt(u32));
    return @intCast(bytes);
}

/// Launches `gemv_nvfp4_f32_split_grouped_gate_up_rows`: **one launch for
/// `group_count` experts' gate, up and `silu(gate) * up` over every row routed
/// to each**, the row-batched form of `launchGemvNvfp4F32SplitGroupedGateUp`.
///
/// The grid, the block and the shared-memory stage are the one-row kernel's over
/// an `F32GroupPairRows` table: `.y` is the group (one expert), and one group's
/// `m` rows share the weight stream a `gemv_group_rows_tile`-row stage at a
/// time. `x` is the activation matrix the group row indices name, `y` the matrix
/// the `act` rows live in. The grid is one row block a block (`groupedRowsPasses`
/// with `gate_up = true`): the full grid measured faster at every verify row
/// count than the resident-block target the single-row launcher uses.
///
/// Every destination word is the fused single-row kernel's word for the same
/// pair (`the row-batched grouped nvfp4 gemv is bit-identical to one launch per
/// expert and row`), so the launch is a batching lever and nothing else.
pub fn launchGemvNvfp4F32SplitGroupedGateUpRows(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    groups: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    n: u32,
    k: u32,
    group_count: u32,
) kernel.KernelError!void {
    assert(n > 0);
    assert(k > 0);
    assert(group_count > 0);
    assert(@intFromPtr(stream.handle) != 0);

    assert(n % lanes_per_row == 0);
    assert(k % 32 == 0);
    assert(groups.pointer % @alignOf(F32GroupPairRows) == 0);
    assert(groups.bytes >= @as(u64, group_count) * f32_group_pair_rows_bytes);
    assert(x.pointer % vector_alignment == 0);
    assert(y.pointer % vector_alignment == 0);

    var groups_arg = groups.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(n);
    var k_arg: c_int = @intCast(k);
    var parameters = [_]?*anyopaque{
        @ptrCast(&groups_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
    };
    assert(parameters.len == 5);

    const row_blocks = gridRows(n, rows_per_block);
    const passes = groupedRowsPasses(true, row_blocks, group_count);
    try kernels.nvfp4_f32_split_grouped_gate_up_rows.launch(
        .{ gridRows(row_blocks, passes), group_count, 1 },
        .{ block_threads, 1, 1 },
        nvfp4StageRowsBytes(k, group_rows_tile),
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_nvfp4_f32_split_grouped_rows`: **one launch for
/// `group_count` experts' down projections over every row routed to each**, the
/// row-batched form of `launchGemvNvfp4F32SplitGrouped`.
///
/// `x` is the matrix the groups' contiguous `act` rows live in (`x_first`) and
/// `y` the matrix `y_rows` indexes; the weight stream is read once per expert
/// per `gemv_group_rows_tile` rows, as the fused gate/up launch reads it. The
/// grid is four row-block passes a block below 21 groups and two at 21 or more
/// (`groupedRowsPasses`), a pure scheduling choice like the gate/up launch's.
pub fn launchGemvNvfp4F32SplitGroupedRows(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    groups: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    n: u32,
    k: u32,
    group_count: u32,
) kernel.KernelError!void {
    assert(n > 0);
    assert(k > 0);
    assert(group_count > 0);
    assert(@intFromPtr(stream.handle) != 0);

    assert(n % lanes_per_row == 0);
    assert(k % 32 == 0);
    assert(groups.pointer % @alignOf(F32GroupRows) == 0);
    assert(groups.bytes >= @as(u64, group_count) * f32_group_rows_bytes);
    assert(x.pointer % vector_alignment == 0);
    assert(y.pointer % vector_alignment == 0);

    var groups_arg = groups.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(n);
    var k_arg: c_int = @intCast(k);
    var parameters = [_]?*anyopaque{
        @ptrCast(&groups_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
    };
    assert(parameters.len == 5);

    const row_blocks = gridRows(n, rows_per_block);
    const passes = groupedRowsPasses(false, row_blocks, group_count);
    try kernels.nvfp4_f32_split_grouped_rows.launch(
        .{ gridRows(row_blocks, passes), group_count, 1 },
        .{ block_threads, 1, 1 },
        nvfp4StageRowsBytes(k, group_rows_tile),
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_nvfp4_f32_split_grouped_gate_up_rows_counted`: the rows
/// gate/up kernel for a no-readback step (W14-A2ROWS), where the host has not
/// read `distinct` and so cannot shape a `(x, distinct)` grid.
///
/// The grid is the sync rows launch's **full grid** with `gridDim.y` set to
/// `group_capacity` - the route's pair count, an upper bound on `distinct` -
/// and the kernel reads `distinct` from `status[1]` (the resolver's
/// `[miss_flag, distinct, ...]` record) so a block in a group slot past
/// `distinct` returns before reading `groups` (W19-A2WARM: the one-wave
/// static-worker grid this replaces partitioned the row blocks by group
/// rather than by work and left an `m = 3` group's block running three times
/// as long as an `m = 1` group's; the full grid is `groupedRowsPasses`').
/// A missing group's `m == 0` record stages and writes nothing.
pub fn launchGemvNvfp4F32SplitGroupedGateUpRowsCounted(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    groups: *const cuda_context.DeviceBuffer,
    status: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    n: u32,
    k: u32,
    group_capacity: u32,
) kernel.KernelError!void {
    assert(n > 0);
    assert(k > 0);
    assert(group_capacity > 0);
    assert(@intFromPtr(stream.handle) != 0);

    assert(n % lanes_per_row == 0);
    assert(k % 32 == 0);
    assert(groups.pointer % @alignOf(F32GroupPairRows) == 0);
    assert(groups.bytes >= @as(u64, group_capacity) * f32_group_pair_rows_bytes);
    assert(status.pointer != 0 and status.pointer % @sizeOf(u32) == 0);
    assert(status.bytes >= 2 * @sizeOf(u32));
    assert(x.pointer % vector_alignment == 0);
    assert(y.pointer % vector_alignment == 0);

    var groups_arg = groups.pointer;
    var status_arg = status.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(n);
    var k_arg: c_int = @intCast(k);
    var parameters = [_]?*anyopaque{
        @ptrCast(&groups_arg),
        @ptrCast(&status_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
    };
    assert(parameters.len == 6);

    const row_blocks = gridRows(n, rows_per_block);
    const passes = groupedRowsPasses(true, row_blocks, group_capacity);
    assert(group_capacity <= 65535);
    try kernels.nvfp4_f32_split_grouped_gate_up_rows_counted.launch(
        .{ gridRows(row_blocks, passes), group_capacity, 1 },
        .{ block_threads, 1, 1 },
        nvfp4StageRowsBytes(k, group_rows_tile),
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_nvfp4_f32_split_grouped_rows_counted`: the rows down kernel
/// for a no-readback step; the same full grid and device-read `distinct` gate
/// as `launchGemvNvfp4F32SplitGroupedGateUpRowsCounted`, with the down
/// kernel's `groupedRowsPasses` pass count shaped by the pair bound.
pub fn launchGemvNvfp4F32SplitGroupedRowsCounted(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    groups: *const cuda_context.DeviceBuffer,
    status: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    n: u32,
    k: u32,
    group_capacity: u32,
) kernel.KernelError!void {
    assert(n > 0);
    assert(k > 0);
    assert(group_capacity > 0);
    assert(@intFromPtr(stream.handle) != 0);

    assert(n % lanes_per_row == 0);
    assert(k % 32 == 0);
    assert(groups.pointer % @alignOf(F32GroupRows) == 0);
    assert(groups.bytes >= @as(u64, group_capacity) * f32_group_rows_bytes);
    assert(status.pointer != 0 and status.pointer % @sizeOf(u32) == 0);
    assert(status.bytes >= 2 * @sizeOf(u32));
    assert(x.pointer % vector_alignment == 0);
    assert(y.pointer % vector_alignment == 0);

    var groups_arg = groups.pointer;
    var status_arg = status.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(n);
    var k_arg: c_int = @intCast(k);
    var parameters = [_]?*anyopaque{
        @ptrCast(&groups_arg),
        @ptrCast(&status_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
    };
    assert(parameters.len == 6);

    const row_blocks = gridRows(n, rows_per_block);
    const passes = groupedRowsPasses(false, row_blocks, group_capacity);
    assert(group_capacity <= 65535);
    try kernels.nvfp4_f32_split_grouped_rows_counted.launch(
        .{ gridRows(row_blocks, passes), group_capacity, 1 },
        .{ block_threads, 1, 1 },
        nvfp4StageRowsBytes(k, group_rows_tile),
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_nvfp4_f32_split_rows_tiled`: the same product with the weight
/// fetch amortised over `tile_tokens` activation rows.
///
/// The two kernels produce identical words per row - the tiled one keeps the
/// eight-lane split, the ascending unit order and the two-scale `fmaf` pair, and
/// adds only a per-token accumulator (the test `the token-tiled gemv is
/// bit-identical to the row-batched one` compares both forms' bytes). What it
/// removes is the re-read: the row-batched form streams the weight once per
/// activation row, which a 448-token chunk paid 594.5 GB of expert traffic for
/// against 25.9 GB of distinct slabs.
///
/// The grid's fast axis is the token pass, so one row tile's passes are
/// consecutive blocks and the tile is fetched once from DRAM.
pub fn launchGemvNvfp4F32SplitRowsTiled(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight_packed: *const cuda_context.DeviceBuffer,
    weight_scales: *const cuda_context.DeviceBuffer,
    weight_scale_2: f32,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    n: u32,
    k: u32,
    m: u32,
) kernel.KernelError!void {
    assert(n > 0);
    assert(k > 0);
    assert(m > 0);
    assert(@intFromPtr(stream.handle) != 0);

    assert(n % lanes_per_row == 0);
    assert(k % 32 == 0);
    assert(weight_scale_2 > 0);
    assert(y_row_stride > 0);
    assert(weight_packed.pointer % vector_alignment == 0);
    assert(weight_scales.pointer % vector_alignment == 0);
    assert(x.pointer % vector_alignment == 0);
    assert(weight_packed.bytes >= @as(u64, n) * (k / 2));
    assert(weight_scales.bytes >= @as(u64, n) * (k / nvfp4_block_elems));
    assert(x.bytes >= @as(u64, k) * f32_bytes);
    if (x_rows) |rows| {
        assert(rows.bytes >= @as(u64, m) * @sizeOf(u32));
    }
    if (y_rows) |rows| {
        assert(rows.bytes >= @as(u64, m) * @sizeOf(u32));
        assert(y.bytes >= @as(u64, n) * f32_bytes);
    } else {
        assert(y_row_stride >= 1);
        assert(y.bytes >= ((@as(u64, m) - 1) * y_row_stride + 1) * n * f32_bytes);
    }

    var packed_arg = weight_packed.pointer;
    var scales_arg = weight_scales.pointer;
    var scale_2_arg = weight_scale_2;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(n);
    var k_arg: c_int = @intCast(k);
    var m_arg: c_int = @intCast(m);
    var x_rows_arg: u64 = if (x_rows) |rows| rows.pointer else 0;
    var y_rows_arg: u64 = if (y_rows) |rows| rows.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var parameters = [_]?*anyopaque{
        @ptrCast(&packed_arg),
        @ptrCast(&scales_arg),
        @ptrCast(&scale_2_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&m_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
    };
    assert(parameters.len == 11);

    try kernels.nvfp4_f32_split_rows_tiled.launch(
        .{ gridTokenPasses(m), gridRows(n, split_rows_per_block), 1 },
        .{ split_block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches one NVFP4 f32 GEMV: `function` covers `rows` output rows per block
/// on `threads` threads. Both binaries of that pair agree with `kernels/gemv.cu`
/// (`gemv_rows_per_block` and `gemv_split_warps`), and the grid is derived here
/// so a block count and a row coverage cannot drift apart.
fn emitGemvNvfp4F32(
    function: kernel.Function,
    rows: u32,
    threads: u32,
    stream: *const cuda_context.Stream,
    weight_packed: *const cuda_context.DeviceBuffer,
    weight_scales: *const cuda_context.DeviceBuffer,
    weight_scale_2: f32,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    n: u32,
    k: u32,
) kernel.KernelError!void {
    assert(n > 0);
    assert(k > 0);
    assert(rows > 0);
    assert(threads > 0);
    assert(@intFromPtr(stream.handle) != 0);

    assert(n % lanes_per_row == 0);
    assert(k % 32 == 0);
    assert(weight_scale_2 > 0);
    assert(weight_packed.pointer % vector_alignment == 0);
    assert(weight_scales.pointer % vector_alignment == 0);
    assert(x.pointer % vector_alignment == 0);
    assert(y.pointer % vector_alignment == 0);
    assert(weight_packed.bytes >= @as(u64, n) * (k / 2));
    assert(weight_scales.bytes >= @as(u64, n) * (k / nvfp4_block_elems));
    assert(x.bytes >= @as(u64, k) * f32_bytes);
    assert(y.bytes >= @as(u64, n) * f32_bytes);

    var packed_arg = weight_packed.pointer;
    var scales_arg = weight_scales.pointer;
    var scale_2_arg = weight_scale_2;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(n);
    var k_arg: c_int = @intCast(k);
    var parameters = [_]?*anyopaque{
        @ptrCast(&packed_arg),
        @ptrCast(&scales_arg),
        @ptrCast(&scale_2_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
    };
    assert(parameters.len == 7);

    try function.launch(
        .{ gridRows(n, rows), 1, 1 },
        .{ threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_fp8_blockwise_bf16`: E4M3 weights with one BF16 inverse scale
/// per 128x128 tile, the layout of the MTP and requantised dense paths.
pub fn launchGemvFp8Blockwise(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    scale_inverse: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    n: u32,
    k: u32,
) kernel.KernelError!void {
    assert(n > 0);
    assert(k > 0);
    assert(k % nvfp4_block_elems == 0);

    const scale_cols = (k + fp8_scale_tile - 1) / fp8_scale_tile;
    const scale_rows = (n + fp8_scale_tile - 1) / fp8_scale_tile;
    assert(weight.bytes >= @as(u64, n) * k);
    assert(scale_inverse.bytes >= @as(u64, scale_rows) * scale_cols * bf16_bytes);
    assert(x.bytes >= @as(u64, k) * bf16_bytes);
    assert(y.bytes >= @as(u64, n) * bf16_bytes);
    assert(weight.pointer % vector_alignment == 0);
    assert(x.pointer % vector_alignment == 0);

    var weight_arg = weight.pointer;
    var scale_arg = scale_inverse.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(n);
    var k_arg: c_int = @intCast(k);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
    };
    assert(parameters.len == 6);

    try kernels.fp8_blockwise.launch(
        .{ gridRows(n, rows_per_block), 1, 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_fp8_blockwise_grouped_gate_up_rows`: one launch for
/// `group_count` experts' E4M3-blockwise gate, up and `silu(gate) * up` over
/// every row routed to each.
///
/// The grouped form of `launchGemvFp8Blockwise` plus the epilogue the draft
/// path ran as separate launches: each row's gate and up totals are rounded to
/// bf16 and widened, multiplied as `silu(gate) * up` in f32 and rounded to
/// bf16. Every destination word is those launches' word for the same operands.
pub fn launchGemvFp8BlockwiseGroupedGateUpRows(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    groups: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    n: u32,
    k: u32,
    group_count: u32,
) kernel.KernelError!void {
    assert(n > 0);
    assert(k > 0);
    assert(group_count > 0);
    assert(@intFromPtr(stream.handle) != 0);

    assert(k % nvfp4_block_elems == 0);
    assert(groups.pointer % @alignOf(Fp8BlockGroupPairRows) == 0);
    assert(groups.bytes >= @as(u64, group_count) * fp8_block_group_pair_rows_bytes);
    assert(x.pointer % vector_alignment == 0);
    assert(y.pointer % vector_alignment == 0);

    var groups_arg = groups.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(n);
    var k_arg: c_int = @intCast(k);
    var parameters = [_]?*anyopaque{
        @ptrCast(&groups_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
    };
    assert(parameters.len == 5);

    const row_blocks = gridRows(n, rows_per_block);
    const passes = groupedRowBlockPasses(
        row_blocks,
        group_count,
        grouped_fused_target_blocks,
    );
    try kernels.fp8_blockwise_grouped_gate_up_rows.launch(
        .{ gridRows(row_blocks, passes), group_count, 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_fp8_blockwise_grouped_rows`: one launch for `group_count`
/// experts' E4M3-blockwise down products over every row routed to each,
/// writing the bf16-rounded product widened to f32.
///
/// The grouped form of `launchGemvFp8Blockwise` plus `moe_convert_f32`: a
/// destination word is `gemv_fp8_blockwise_bf16`'s bf16 word widened, the
/// value the draft path's down launch and its convert produced.
pub fn launchGemvFp8BlockwiseGroupedRows(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    groups: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    n: u32,
    k: u32,
    group_count: u32,
) kernel.KernelError!void {
    assert(n > 0);
    assert(k > 0);
    assert(group_count > 0);
    assert(@intFromPtr(stream.handle) != 0);

    assert(k % nvfp4_block_elems == 0);
    assert(groups.pointer % @alignOf(Fp8BlockGroupRows) == 0);
    assert(groups.bytes >= @as(u64, group_count) * fp8_block_group_rows_bytes);
    assert(x.pointer % vector_alignment == 0);
    assert(y.pointer % vector_alignment == 0);

    var groups_arg = groups.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(n);
    var k_arg: c_int = @intCast(k);
    var parameters = [_]?*anyopaque{
        @ptrCast(&groups_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
    };
    assert(parameters.len == 5);

    const row_blocks = gridRows(n, rows_per_block);
    const passes = groupedRowBlockPasses(row_blocks, group_count, grouped_target_blocks);
    try kernels.fp8_blockwise_grouped_rows.launch(
        .{ gridRows(row_blocks, passes), group_count, 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Threads `gemv_fp8_blockwise_route_resolve` runs: one lane per router slot.
const route_resolve_threads: u32 = 32;

/// Launches `gemv_fp8_blockwise_route_resolve`: one block of `top_k` threads
/// that reads the router's selected expert ids and writes the two grouped GEMV
/// record tables above.
///
/// `expert_ptrs` is the draft module's table of six device pointers per expert
/// id (`DraftExpertPointers`); `x_rows` and `dest_rows` are the `top_k`-entry
/// device tables the records point into. `expert_layout` selects the `.expert`
/// combine rows (the expert id) instead of the `.slot` rows (the router slot).
pub fn launchGemvFp8BlockwiseRouteResolve(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    indices: *const cuda_context.DeviceBuffer,
    expert_ptrs: *const cuda_context.DeviceBuffer,
    x_rows: *const cuda_context.DeviceBuffer,
    dest_rows: *const cuda_context.DeviceBuffer,
    pairs: *const cuda_context.DeviceBuffer,
    groups: *const cuda_context.DeviceBuffer,
    top_k: u32,
    expert_layout: bool,
) kernel.KernelError!void {
    assert(top_k > 0 and top_k <= route_resolve_threads);
    assert(@intFromPtr(stream.handle) != 0);

    assert(indices.pointer % vector_alignment == 0);
    assert(expert_ptrs.pointer % @alignOf(DraftExpertPointers) == 0);
    assert(expert_ptrs.bytes >= draft_expert_pointers_bytes);
    assert(x_rows.pointer % vector_alignment == 0);
    assert(x_rows.bytes >= @as(u64, top_k) * 4);
    assert(dest_rows.pointer % vector_alignment == 0);
    assert(dest_rows.bytes >= @as(u64, top_k) * 4);
    assert(pairs.pointer % @alignOf(Fp8BlockGroupPairRows) == 0);
    assert(pairs.bytes >= @as(u64, top_k) * fp8_block_group_pair_rows_bytes);
    assert(groups.pointer % @alignOf(Fp8BlockGroupRows) == 0);
    assert(groups.bytes >= @as(u64, top_k) * fp8_block_group_rows_bytes);

    var indices_arg = indices.pointer;
    var expert_ptrs_arg = expert_ptrs.pointer;
    var x_rows_arg = x_rows.pointer;
    var dest_rows_arg = dest_rows.pointer;
    var pairs_arg = pairs.pointer;
    var groups_arg = groups.pointer;
    var top_k_arg: c_int = @intCast(top_k);
    var layout_arg: c_int = if (expert_layout) 1 else 0;
    var parameters = [_]?*anyopaque{
        @ptrCast(&indices_arg),
        @ptrCast(&expert_ptrs_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&dest_rows_arg),
        @ptrCast(&pairs_arg),
        @ptrCast(&groups_arg),
        @ptrCast(&top_k_arg),
        @ptrCast(&layout_arg),
    };
    assert(parameters.len == 8);

    try kernels.fp8_blockwise_route_resolve.launch(
        .{ 1, 1, 1 },
        .{ route_resolve_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// The w8a16 contract, which every launch below shares: 16 E4M3 codes per
/// `uint4` load (`k % 16 == 0`), eight lanes per output row (`n % 8 == 0`), and
/// one FP32 scale per output row in its own buffer.
///
/// `k % 16 == 0` holds for every whitelisted tensor of this model (640, 2560,
/// 6144, 10240) and is what makes one `uint4` exactly one unit, so no code ever
/// straddles two loads.
fn checkFp8RowsBuffers(
    weight: *const cuda_context.DeviceBuffer,
    row_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    shape: Shape,
    rows: u32,
) void {
    assert(shape.n > 0);
    assert(shape.k > 0);
    assert(shape.n % lanes_per_row == 0);
    assert(shape.k % fp8_row_elems == 0);
    assert(rows > 0);

    assert(weight.pointer % vector_alignment == 0);
    assert(x.pointer % vector_alignment == 0);
    assert(weight.bytes >= @as(u64, shape.n) * shape.k);
    assert(row_scale.bytes >= @as(u64, shape.n) * f32_bytes);
    assert(x.bytes >= @as(u64, rows) * shape.k * bf16_bytes);
}

/// Elements one w8a16 unit covers: one `uint4` of E4M3 codes.
const fp8_row_elems: u32 = 16;

/// Launches `gemv_fp8_rows`: `m` BF16 activation rows through one E4M3 weight
/// matrix with a per-row FP32 scale, each product written where `x_rows` /
/// `y_rows` say (or `y_row_stride` **elements** apart). The BF16 sibling is
/// `launchGemvBf16Rows`, argument for argument.
pub fn launchGemvFp8Rows(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    row_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    checkFp8RowsBuffers(weight, row_scale, x, shape, rows);
    assert(y.pointer % vector_alignment == 0);
    assert(y_row_stride > 0);
    if (x_rows) |table| assert(table.bytes >= @as(u64, rows) * 4);
    if (y_rows) |table| {
        assert(table.bytes >= @as(u64, rows) * 4);
        assert(y.bytes >= @as(u64, shape.n) * bf16_bytes);
    } else {
        assert(y.bytes >= (@as(u64, rows - 1) * y_row_stride + shape.n) * bf16_bytes);
    }

    var weight_arg = weight.pointer;
    var scale_arg = row_scale.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = if (x_rows) |table| table.pointer else 0;
    var y_rows_arg: u64 = if (y_rows) |table| table.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
    };
    assert(parameters.len == 10);

    try kernels.fp8_rows.launch(
        .{ gridRows(shape.n, rows_per_block), rows, 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_fp8_rows_f32`: the same product with the head's f32 output,
/// written `y_row_stride` elements apart from `y_first`. The BF16 rounding is
/// the kernel's own, so a quantised `lm_head` writes the words its BF16
/// spelling would (`launchGemvBf16RowsF32`).
pub fn launchGemvFp8RowsF32(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    row_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    checkFp8RowsBuffers(weight, row_scale, x, shape, rows);
    assert(y.pointer % vector_alignment == 0);
    assert(y_row_stride >= y_first + shape.n);
    if (x_rows) |table| assert(table.bytes >= @as(u64, rows) * 4);
    if (y_rows) |table| {
        assert(table.bytes >= @as(u64, rows) * 4);
        assert(y.bytes >= @as(u64, shape.n) * f32_bytes);
    } else {
        assert(y.bytes >= (@as(u64, rows - 1) * y_row_stride + y_first +
            shape.n) * f32_bytes);
    }

    var weight_arg = weight.pointer;
    var scale_arg = row_scale.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = if (x_rows) |table| table.pointer else 0;
    var y_rows_arg: u64 = if (y_rows) |table| table.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var first_arg: c_int = @intCast(y_first);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
        @ptrCast(&first_arg),
    };
    assert(parameters.len == 11);

    try kernels.fp8_rows_f32.launch(
        .{ gridRows(shape.n, rows_per_block), rows, 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_fp8_rows_tiled`: `gemv_fp8_rows`'s product with the weight
/// fetch amortised over `tile_tokens` activation rows, i.e. the prefill form.
/// Same arguments, same output words; chosen when `rows` fills a tile, so a
/// one-row decode launch keeps `gemv_fp8_rows`.
pub fn launchGemvFp8RowsTiled(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    row_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    checkFp8RowsBuffers(weight, row_scale, x, shape, rows);
    assert(y.pointer % vector_alignment == 0);
    assert(y_row_stride > 0);
    if (x_rows) |table| assert(table.bytes >= @as(u64, rows) * 4);
    if (y_rows) |table| {
        assert(table.bytes >= @as(u64, rows) * 4);
        assert(y.bytes >= @as(u64, shape.n) * bf16_bytes);
    } else {
        assert(y.bytes >= (@as(u64, rows - 1) * y_row_stride + shape.n) * bf16_bytes);
    }

    var weight_arg = weight.pointer;
    var scale_arg = row_scale.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = if (x_rows) |table| table.pointer else 0;
    var y_rows_arg: u64 = if (y_rows) |table| table.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
    };
    assert(parameters.len == 10);

    try kernels.fp8_rows_tiled.launch(
        .{ gridTokenPasses(rows), gridRows(shape.n, rows_per_block), 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_fp8_rows_hmma`: `gemv_fp8_rows_tiled`'s product with the FP8
/// weight tile dequantised into shared memory as BF16 and the products issued on
/// the tensor-core pipe (I-133).
///
/// Same arguments, same per-row scale, same output words as the FFMA tile - the
/// operands are identical (E4M3 is a subset of BF16) and only the accumulation
/// order differs. A caller reaches it when `rows` fills an HMMA tile
/// (`hmma_tokens`) and `shape.k` is a whole number of stages; both are asserted
/// here, so a shape the kernel cannot tile has to name the FFMA launch instead.
pub fn launchGemvFp8RowsHmma(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    row_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    checkFp8RowsBuffers(weight, row_scale, x, shape, rows);
    assert(rows >= hmma_tokens);
    assert(shape.k % hmma_stage_k == 0);
    assert(y.pointer % vector_alignment == 0);
    assert(y_row_stride > 0);
    if (x_rows) |table| assert(table.bytes >= @as(u64, rows) * 4);
    if (y_rows) |table| {
        assert(table.bytes >= @as(u64, rows) * 4);
        assert(y.bytes >= @as(u64, shape.n) * bf16_bytes);
    } else {
        assert(y.bytes >= (@as(u64, rows - 1) * y_row_stride + shape.n) * bf16_bytes);
    }

    var weight_arg = weight.pointer;
    var scale_arg = row_scale.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = if (x_rows) |table| table.pointer else 0;
    var y_rows_arg: u64 = if (y_rows) |table| table.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
    };
    assert(parameters.len == 10);

    try kernels.fp8_rows_hmma.launch(
        .{ gridRows(shape.n, hmma_rows), gridRows(rows, hmma_tokens), 1 },
        .{ hmma_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_fp8_rows_hmma_f32x`: the f32-activation product with the FP8
/// weight tile dequantised into shared memory as BF16 and the products issued on
/// the tensor-core pipe, the activation split into two BF16 terms (I-135).
///
/// Same arguments as `launchGemvFp8RowsTiledF32x` - the FFMA tile's own shape,
/// destination stride and offset - and same product up to accumulation order.
/// The activation is staged as `round_bf16(x)` and `round_bf16(x - hi)` and the
/// contraction runs twice, so the operand keeps ~2^-17 of `x` instead of the
/// 1.38e-3 a single BF16 round costs. A caller reaches it when `rows` fills an
/// HMMA tile (`hmma_tokens`), `shape.k` is a whole number of stages and
/// `shape.n` is a whole number of output tiles; each is asserted here, so a shape
/// the kernel cannot tile has to name the FFMA launch instead.
pub fn launchGemvFp8RowsHmmaF32x(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    row_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    checkFp8RowsF32xBuffers(weight, row_scale, x, shape, rows);
    assert(rows >= hmma_tokens);
    assert(shape.n % hmma_rows == 0);
    assert(shape.k % hmma_stage_k == 0);
    assert(y.pointer % vector_alignment == 0);
    assert(y_row_stride >= y_first + shape.n);
    if (x_rows) |table| assert(table.bytes >= @as(u64, rows) * 4);
    if (y_rows) |table| {
        assert(table.bytes >= @as(u64, rows) * 4);
        assert(y.bytes >= @as(u64, shape.n) * f32_bytes);
    } else {
        assert(y.bytes >= (@as(u64, rows - 1) * y_row_stride + y_first +
            shape.n) * f32_bytes);
    }

    var weight_arg = weight.pointer;
    var scale_arg = row_scale.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = if (x_rows) |table| table.pointer else 0;
    var y_rows_arg: u64 = if (y_rows) |table| table.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var first_arg: c_int = @intCast(y_first);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
        @ptrCast(&first_arg),
    };
    assert(parameters.len == 11);

    try kernels.fp8_rows_hmma_f32x.launch(
        .{ gridRows(shape.n, hmma_rows), gridRows(rows, hmma_tokens), 1 },
        .{ hmma_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_fp8_rows_tiled_f32`: the head's f32 product tiled the same
/// way, written `y_row_stride` elements apart from `y_first`.
pub fn launchGemvFp8RowsTiledF32(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    row_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    checkFp8RowsBuffers(weight, row_scale, x, shape, rows);
    assert(y.pointer % vector_alignment == 0);
    assert(y_row_stride >= y_first + shape.n);
    if (x_rows) |table| assert(table.bytes >= @as(u64, rows) * 4);
    if (y_rows) |table| {
        assert(table.bytes >= @as(u64, rows) * 4);
        assert(y.bytes >= @as(u64, shape.n) * f32_bytes);
    } else {
        assert(y.bytes >= (@as(u64, rows - 1) * y_row_stride + y_first +
            shape.n) * f32_bytes);
    }

    var weight_arg = weight.pointer;
    var scale_arg = row_scale.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = if (x_rows) |table| table.pointer else 0;
    var y_rows_arg: u64 = if (y_rows) |table| table.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var first_arg: c_int = @intCast(y_first);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
        @ptrCast(&first_arg),
    };
    assert(parameters.len == 11);

    try kernels.fp8_rows_tiled_f32.launch(
        .{ gridTokenPasses(rows), gridRows(shape.n, rows_per_block), 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// The f32-activation w8a16 contract: `checkFp8RowsBuffers`'s weight side, and
/// 4 bytes per activation element instead of 2.
///
/// `k % 16 == 0` is what makes one `uint4` of E4M3 codes exactly one unit and
/// keeps a 16-float activation read 16-byte aligned; both hold for every
/// whitelisted tensor of this model (640, 2560, 6144, 10240).
fn checkFp8RowsF32xBuffers(
    weight: *const cuda_context.DeviceBuffer,
    row_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    shape: Shape,
    rows: u32,
) void {
    assert(shape.n > 0);
    assert(shape.k > 0);
    assert(shape.n % lanes_per_row == 0);
    assert(shape.k % fp8_row_elems == 0);
    assert(rows > 0);

    assert(weight.pointer % vector_alignment == 0);
    assert(x.pointer % vector_alignment == 0);
    assert(weight.bytes >= @as(u64, shape.n) * shape.k);
    assert(row_scale.bytes >= @as(u64, shape.n) * f32_bytes);
    assert(x.bytes >= @as(u64, rows) * shape.k * f32_bytes);
}

/// Launches `gemv_fp8_rows_f32x`: `m` **f32** activation rows through one E4M3
/// weight matrix with a per-row FP32 scale, into f32 products, each row written
/// where `x_rows` / `y_rows` say (or `y_row_stride` **elements** apart from
/// `y_first`).
///
/// Same arguments as `launchGemvFp8RowsF32`, because the dense dispatcher issues
/// one call shape whatever dtype a whitelisted tensor ended up in: the two
/// differ only in the activation dtype the kernel reads.
pub fn launchGemvFp8RowsF32x(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    row_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    checkFp8RowsF32xBuffers(weight, row_scale, x, shape, rows);
    assert(y.pointer % vector_alignment == 0);
    assert(y_row_stride >= y_first + shape.n);
    if (x_rows) |table| assert(table.bytes >= @as(u64, rows) * 4);
    if (y_rows) |table| {
        assert(table.bytes >= @as(u64, rows) * 4);
        assert(y.bytes >= @as(u64, shape.n) * f32_bytes);
    } else {
        assert(y.bytes >= (@as(u64, rows - 1) * y_row_stride + y_first +
            shape.n) * f32_bytes);
    }

    var weight_arg = weight.pointer;
    var scale_arg = row_scale.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = if (x_rows) |table| table.pointer else 0;
    var y_rows_arg: u64 = if (y_rows) |table| table.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var first_arg: c_int = @intCast(y_first);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
        @ptrCast(&first_arg),
    };
    assert(parameters.len == 11);

    try kernels.fp8_rows_f32x.launch(
        .{ gridRows(shape.n, rows_per_block), rows, 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_fp8_rows_tiled_f32x`: the f32-activation product with the
/// weight fetch amortised over `tile_tokens` activation rows, i.e. its prefill
/// form. Same arguments, same output values; chosen when `rows` fills a tile,
/// so a one-row decode launch keeps the row-batched kernel.
pub fn launchGemvFp8RowsTiledF32x(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    row_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    checkFp8RowsF32xBuffers(weight, row_scale, x, shape, rows);
    assert(y.pointer % vector_alignment == 0);
    assert(y_row_stride >= y_first + shape.n);
    if (x_rows) |table| assert(table.bytes >= @as(u64, rows) * 4);
    if (y_rows) |table| {
        assert(table.bytes >= @as(u64, rows) * 4);
        assert(y.bytes >= @as(u64, shape.n) * f32_bytes);
    } else {
        assert(y.bytes >= (@as(u64, rows - 1) * y_row_stride + y_first +
            shape.n) * f32_bytes);
    }

    var weight_arg = weight.pointer;
    var scale_arg = row_scale.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = if (x_rows) |table| table.pointer else 0;
    var y_rows_arg: u64 = if (y_rows) |table| table.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var first_arg: c_int = @intCast(y_first);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
        @ptrCast(&first_arg),
    };
    assert(parameters.len == 11);

    try kernels.fp8_rows_tiled_f32x.launch(
        .{ gridTokenPasses(rows), gridRows(shape.n, rows_per_block), 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_fp8_qsplit_f32x`: **one launch for every row block of an
/// interleaved `q_proj`**, 48 blocks of 24 heads over a 6144x2560 matrix in the
/// decode step's case, each block going to `query` or `gate` by its parity.
///
/// The arithmetic is the row-batched form's, row for row (`the interleaved-block
/// f32x gemv is bit-identical to one launch per head and half`); what changes is
/// only that one launch carries all 48 blocks instead of one carrying one.
///
/// `head_dim` is the block granularity: row `r` belongs to block `r / head_dim`,
/// and block `b` is head `b / 2`'s `query` half when `b` is even and its `gate`
/// half when it is odd. One token, because the interleave is the checkpoint's
/// per-head layout and the destination row is the head's slice of a
/// `[tokens][width]` accumulator - the multi-token block keeps the per-head loop.
pub fn launchGemvFp8QSplitF32x(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    row_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    query: *const cuda_context.DeviceBuffer,
    gate: *const cuda_context.DeviceBuffer,
    shape: Shape,
    head_dim: u32,
) kernel.KernelError!void {
    checkFp8RowsF32xBuffers(weight, row_scale, x, shape, 1);
    assert(head_dim > 0);
    assert(shape.n % (2 * head_dim) == 0);
    assert(query.pointer % vector_alignment == 0);
    assert(gate.pointer % vector_alignment == 0);
    assert(query.bytes >= @as(u64, shape.n / 2) * f32_bytes);
    assert(gate.bytes >= @as(u64, shape.n / 2) * f32_bytes);

    var weight_arg = weight.pointer;
    var scale_arg = row_scale.pointer;
    var x_arg = x.pointer;
    var query_arg = query.pointer;
    var gate_arg = gate.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var head_arg: c_int = @intCast(head_dim);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&query_arg),
        @ptrCast(&gate_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&head_arg),
    };
    assert(parameters.len == 8);

    try kernels.fp8_qsplit_f32x.launch(
        .{ gridRows(shape.n, rows_per_block), 1, 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_fp8_pair_f32x`: **one launch for two independent projections**
/// over the same one-row activation - the shared expert's `gate` and `up`, or
/// the attention block's `k` and `v`.
///
/// Both matrices must have the same extent, which is what makes `blockIdx.y` two
/// halves of one row space rather than two grids; a pair that does not is a
/// refusal (`SharedExpertNeedsGather`'s class of error, caught here instead).
/// Each half's words are the single-matrix launch's for the same row (`the
/// paired f32x gemv is bit-identical to two single-matrix launches`).
pub fn launchGemvFp8PairF32x(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    first_weight: *const cuda_context.DeviceBuffer,
    first_scale: *const cuda_context.DeviceBuffer,
    first_out: *const cuda_context.DeviceBuffer,
    second_weight: *const cuda_context.DeviceBuffer,
    second_scale: *const cuda_context.DeviceBuffer,
    second_out: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    shape: Shape,
) kernel.KernelError!void {
    checkFp8RowsF32xBuffers(first_weight, first_scale, x, shape, 1);
    checkFp8RowsF32xBuffers(second_weight, second_scale, x, shape, 1);
    assert(first_out.pointer % vector_alignment == 0);
    assert(second_out.pointer % vector_alignment == 0);
    assert(first_out.bytes >= @as(u64, shape.n) * f32_bytes);
    assert(second_out.bytes >= @as(u64, shape.n) * f32_bytes);

    var first_weight_arg = first_weight.pointer;
    var first_scale_arg = first_scale.pointer;
    var first_out_arg = first_out.pointer;
    var second_weight_arg = second_weight.pointer;
    var second_scale_arg = second_scale.pointer;
    var second_out_arg = second_out.pointer;
    var x_arg = x.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var parameters = [_]?*anyopaque{
        @ptrCast(&first_weight_arg),
        @ptrCast(&first_scale_arg),
        @ptrCast(&first_out_arg),
        @ptrCast(&second_weight_arg),
        @ptrCast(&second_scale_arg),
        @ptrCast(&second_out_arg),
        @ptrCast(&x_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
    };
    assert(parameters.len == 9);

    try kernels.fp8_pair_f32x.launch(
        .{ gridRows(shape.n, rows_per_block), 2, 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Bytes one activation value occupies in the kernel family a q8 launch names.
const q8_activation_f32: u32 = 4;
const q8_activation_bf16: u32 = 2;

/// Asserts every precondition the q8 family shares: the shape contract, the
/// block scale's own stride, `uint4` alignment and buffer capacity.
fn checkQ8RowsBuffers(
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    shape: Shape,
    rows: u32,
    activation_bytes: u32,
) void {
    assert(shape.n > 0);
    assert(shape.k > 0);
    assert(shape.n % lanes_per_row == 0);
    // One `uint4` weight load is 16 codes and one block scale covers 32, so a
    // shape whose contraction is not a whole number of blocks has no layout.
    assert(shape.k % dense_int8.block_elements == 0);
    assert(rows > 0);
    assert(activation_bytes == q8_activation_f32 or
        activation_bytes == q8_activation_bf16);

    assert(weight.pointer % vector_alignment == 0);
    assert(block_scale.pointer % vector_alignment == 0);
    assert(x.pointer % vector_alignment == 0);
    assert(weight.bytes >= @as(u64, shape.n) * shape.k);
    assert(block_scale.bytes >=
        @as(u64, shape.n) * dense_int8.blocksPerRow(shape.k) *
            dense_int8.scaleBytes());
    assert(x.bytes >= @as(u64, rows) * shape.k * activation_bytes);
}

/// The output word a q8 kernel writes, as the kernel itself declares it:
/// `gemv_q8_rows` and `gemv_q8_rows_tiled` write **BF16** words, and the `_f32`
/// and `_f32x` forms write f32. One tag rather than a byte count, so a launch
/// cannot ask for a width no kernel of this family has.
const Q8Out = enum {
    bf16,
    f32,

    /// Bytes one output element occupies.
    fn bytes(self: Q8Out) u64 {
        return switch (self) {
            .bf16 => bf16_bytes,
            .f32 => f32_bytes,
        };
    }
};

/// Elements of `y` a q8 launch writes when its rows are addressed by stride:
/// `rows` products of `shape.n`, the last row starting at
/// `(rows - 1) * y_row_stride + y_first`.
fn q8OutElements(rows: u32, y_row_stride: u32, y_first: u32, n: u32) u64 {
    assert(rows > 0);
    assert(n > 0);
    assert(y_row_stride >= y_first + n);

    const last: u64 = @as(u64, rows - 1) * y_row_stride + y_first + n;
    assert(last >= n);
    return last;
}

/// The `y` side of a q8 launch: alignment, the row arithmetic, and the extent
/// **the kernel's own output width** implies.
///
/// The width is the caller's tag and never an assumption, because the six entry
/// points split four-to-two between f32 and BF16 outputs. One body that took f32
/// for both demanded twice the buffer the two BF16 forms write, which refused
/// every forward whose token count reached the arena's — the `INFERNO_DENSE_INT8`
/// arm on `perfbench` at a pinned 4,096-token chunk — while `qualitygate`'s
/// half-full chunk passed it by exactly the factor of two.
fn checkQ8OutExtent(
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    shape: Shape,
    rows: u32,
    out: Q8Out,
) void {
    assert(shape.n > 0);
    assert(rows > 0);
    assert(y.pointer % vector_alignment == 0);
    assert(y_row_stride >= y_first + shape.n);

    if (y_rows) |table| {
        assert(table.bytes >= @as(u64, rows) * 4);
        assert(y.bytes >= @as(u64, shape.n) * out.bytes());
    } else {
        assert(y.bytes >= q8OutElements(rows, y_row_stride, y_first, shape.n) *
            out.bytes());
    }
}

/// The residual-injection tail a one-token `out_proj` GEMV carries in
/// `model_inject`'s place.
///
/// The thread that holds an output row's product word is the column
/// `model_inject` would have read back out of the destination, so the
/// hyper-connection update (`residual += value * weight`, one term a stream) is
/// that launch's tail rather than a kernel after it. `block_f32` is the f32 row
/// a bf16 destination is widened into, which is what the phase probes read a
/// block's output out of; a kernel whose destination row is already f32 names
/// none (`0`).
///
/// The launcher refuses a record whose geometry the tail cannot address: one
/// token, a whole `hidden`-wide row at offset 0, and the row-batched kernel (not
/// a token tile, which covers its rows from a second axis).
pub const RowInjection = struct {
    /// `streams` f32 weights for the token, `state.injection`.
    weights: cuda_driver.DevicePtr,
    /// The residual `[streams][hidden]` f32 the update lands in.
    residual: cuda_driver.DevicePtr,
    /// The f32 row a bf16 destination is widened into, or `0`.
    block_f32: cuda_driver.DevicePtr,
    streams: u32,
    hidden: u32,
};

/// The q8 entry point the running layout needs: the **f16 block-scale** sibling
/// under `dense_int8.scalesF16Enabled`, the shipped f32 one otherwise.
///
/// The two entries take the same argument list - a pointer to the scales, eight
/// bytes either way - so this is the whole of the launcher's cost of the arm:
/// no marshalling changes, no per-launch branch in the kernel, and two cubin
/// functions a kernel whose *arithmetic* is one body instantiated twice. Every
/// launcher in this family picks through here, so a launch cannot read an f16
/// matrix through the f32 entry or the reverse.
fn q8Function(
    f32_function: *const kernel.Function,
    f16_function: *const kernel.Function,
) *const kernel.Function {
    assert(f32_function.handle != null);
    assert(f16_function.handle != null);
    assert(f32_function.handle != f16_function.handle);

    if (dense_int8.scalesF16Enabled()) {
        return f16_function;
    } else {
        return f32_function;
    }
}

/// The launch every q8 entry point shares: the six differ only in which
/// `blockIdx` axis strides the tokens and in the dtypes their arguments name, so
/// one body is what keeps their argument lists from drifting apart. `out` is the
/// kernel's output width and travels with `rows`, because it is what `y`'s extent
/// is measured in.
fn launchQ8(
    function: *const kernel.Function,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    shape: Shape,
    rows: u32,
    out: Q8Out,
    tiled: bool,
) kernel.KernelError!void {
    assert(shape.n > 0);
    assert(shape.k > 0);
    assert(rows > 0);

    if (x_rows) |table| assert(table.bytes >= @as(u64, rows) * 4);
    checkQ8OutExtent(y, y_rows, y_row_stride, y_first, shape, rows, out);

    var weight_arg = weight.pointer;
    var scale_arg = block_scale.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = if (x_rows) |table| table.pointer else 0;
    var y_rows_arg: u64 = if (y_rows) |table| table.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var first_arg: c_int = @intCast(y_first);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
        @ptrCast(&first_arg),
    };
    assert(parameters.len == 11);

    const grid: [3]u32 = if (tiled)
        .{ gridTokenPasses(rows), gridRows(shape.n, rows_per_block), 1 }
    else
        .{ gridRows(shape.n, rows_per_block), rows, 1 };
    try function.launch(
        grid,
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// `launchQ8`'s argument list plus the residual-injection tail of the two
/// row-batched kernels that carry one (`gemv_q8_rows`, `gemv_q8_rows_f32x`),
/// which have the same argument list: `y_first`, then the five tail arguments.
///
/// The five extra arguments are zero when no record is given, so the kernel's
/// own `inject_weight == nullptr` test is the only branch it takes: one argument
/// list for both sides keeps a launch that dropped the record from reading the
/// next argument as a pointer.
fn launchQ8Injected(
    function: *const kernel.Function,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    shape: Shape,
    rows: u32,
    out: Q8Out,
    inject: ?RowInjection,
    split_grid: bool,
) kernel.KernelError!void {
    assert(shape.n > 0);
    assert(shape.k > 0);
    assert(rows > 0);

    if (x_rows) |table| assert(table.bytes >= @as(u64, rows) * 4);
    checkQ8OutExtent(y, y_rows, y_row_stride, y_first, shape, rows, out);
    if (inject) |record| {
        assert(rows == 1);
        assert(shape.n == record.hidden);
        assert(y_row_stride == record.hidden);
        assert(y_first == 0);
        assert(y_rows == null and x_rows == null);
        assert(record.weights != 0 and record.residual != 0);
        assert(record.streams > 0 and record.hidden > 0);
        assert(out == .bf16 or record.block_f32 == 0);
    } else {
        assert(inject == null);
    }

    var weight_arg = weight.pointer;
    var scale_arg = block_scale.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = 0;
    var y_rows_arg: u64 = 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var first_arg: c_int = @intCast(y_first);
    var weights_arg: u64 = if (inject) |record| record.weights else 0;
    var residual_arg: u64 = if (inject) |record| record.residual else 0;
    var block_f32_arg: u64 = if (inject) |record| record.block_f32 else 0;
    var streams_arg: c_int = if (inject) |record| @intCast(record.streams) else 0;
    var hidden_arg: c_int = if (inject) |record| @intCast(record.hidden) else 0;
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
        @ptrCast(&first_arg),
        @ptrCast(&weights_arg),
        @ptrCast(&residual_arg),
        @ptrCast(&block_f32_arg),
        @ptrCast(&streams_arg),
        @ptrCast(&hidden_arg),
    };
    assert(parameters.len == 16);

    try launchQ8InjectedGrid(
        function,
        stream,
        shape,
        rows,
        parameters[0..],
        if (split_grid) split_rows_per_block else rows_per_block,
        if (split_grid) split_block_threads else block_threads,
    );
}

/// The launch `launchQ8Injected` ends in, with the grid's row coverage and block
/// size named: `rows_per_block`/`block_threads` for the full-width grid and
/// `split_rows_per_block`/`split_block_threads` for the split one.
///
/// `row_slot_at` decides only which block an output row lands in, so these two
/// numbers are a grid change and nothing else; the kernel's own `kRowsPerBlock`
/// has to be the `rows_per_block` passed here, which is why each entry point
/// exists for one pair and the constants are named ones.
fn launchQ8InjectedGrid(
    function: *const kernel.Function,
    stream: *const cuda_context.Stream,
    shape: Shape,
    rows: u32,
    parameters: []?*anyopaque,
    rows_per_block_launch: u32,
    block_threads_launch: u32,
) kernel.KernelError!void {
    assert(shape.n > 0 and shape.k > 0);
    assert(rows > 0);
    assert(rows_per_block_launch > 0 and rows_per_block_launch % lanes_per_row == 0);
    assert(block_threads_launch / warp_threads * (warp_threads / lanes_per_row) ==
        rows_per_block_launch);
    assert(parameters.len == 16);

    try function.launch(
        .{ gridRows(shape.n, rows_per_block_launch), rows, 1 },
        .{ block_threads_launch, 1, 1 },
        0,
        stream.handle,
        parameters,
    );
}

/// Launches `gemv_q8_rows`: `m` BF16 activation rows through one int8 weight
/// matrix with one FP32 scale per 32 contracted elements, into BF16 products.
/// The BF16 and E4M3 siblings are `launchGemvBf16Rows` / `launchGemvFp8Rows`,
/// argument for argument.
///
/// A one-token `out_proj` passes its residual injection (`RowInjection`) and the
/// kernel writes the hyper-connection update as its tail, so no `model_inject`
/// follows the launch.
pub fn launchGemvQ8Rows(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    shape: Shape,
    rows: u32,
    inject: ?RowInjection,
) kernel.KernelError!void {
    checkQ8RowsBuffers(weight, block_scale, x, shape, rows, q8_activation_bf16);
    try launchQ8Injected(q8Function(&kernels.q8_rows, &kernels.q8_rows_f16), stream, weight, block_scale, x, x_rows, y, y_rows, y_row_stride, 0, shape, rows, .bf16, inject, false);
}

/// Launches `gemv_q8_pair_rows`: two Q8 weight matrices over **one** BF16
/// activation row in one launch — the GDN `in_proj_qkv` / `in_proj_z` pair at
/// the decode step, which read the same `stream_bf16` row over the same `k`.
///
/// Both matrices are the single-matrix rows launch's own product: the grid is
/// the two grids side by side (`first`'s blocks, then `second`'s) and a block
/// runs the single-matrix row body on the block index of its matrix, so each
/// destination word is the word `launchGemvQ8Rows` writes for that row. Both
/// destinations start at column 0 of their own buffer, which is what the
/// one-token `y_row_stride` the callers pass means.
pub fn launchGemvQ8PairRows(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    first_weight: *const cuda_context.DeviceBuffer,
    first_scale: *const cuda_context.DeviceBuffer,
    first_out: *const cuda_context.DeviceBuffer,
    second_weight: *const cuda_context.DeviceBuffer,
    second_scale: *const cuda_context.DeviceBuffer,
    second_out: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    first_shape: Shape,
    second_shape: Shape,
) kernel.KernelError!void {
    checkQ8RowsBuffers(first_weight, first_scale, x, first_shape, 1, q8_activation_bf16);
    checkQ8RowsBuffers(second_weight, second_scale, x, second_shape, 1, q8_activation_bf16);
    // One activation row serves both, so the contraction is one `k`.
    assert(first_shape.k == second_shape.k);
    assert(first_out.pointer % vector_alignment == 0);
    assert(second_out.pointer % vector_alignment == 0);
    assert(first_out.bytes >= @as(u64, first_shape.n) * bf16_bytes);
    assert(second_out.bytes >= @as(u64, second_shape.n) * bf16_bytes);

    const blocks_first = gridRows(first_shape.n, rows_per_block);
    const blocks_second = gridRows(second_shape.n, rows_per_block);
    var first_weight_arg = first_weight.pointer;
    var first_scale_arg = first_scale.pointer;
    var first_out_arg = first_out.pointer;
    var second_weight_arg = second_weight.pointer;
    var second_scale_arg = second_scale.pointer;
    var second_out_arg = second_out.pointer;
    var x_arg = x.pointer;
    var first_n_arg: c_int = @intCast(first_shape.n);
    var second_n_arg: c_int = @intCast(second_shape.n);
    var k_arg: c_int = @intCast(first_shape.k);
    var blocks_first_arg: c_int = @intCast(blocks_first);
    var parameters = [_]?*anyopaque{
        @ptrCast(&first_weight_arg),
        @ptrCast(&first_scale_arg),
        @ptrCast(&first_out_arg),
        @ptrCast(&second_weight_arg),
        @ptrCast(&second_scale_arg),
        @ptrCast(&second_out_arg),
        @ptrCast(&x_arg),
        @ptrCast(&first_n_arg),
        @ptrCast(&second_n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&blocks_first_arg),
    };
    assert(parameters.len == 11);

    try q8Function(&kernels.q8_pair_rows, &kernels.q8_pair_rows_f16).launch(
        .{ blocks_first + blocks_second, 1, 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_q8_rows_f32`: the same product with the head's f32 output.
pub fn launchGemvQ8RowsF32(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    checkQ8RowsBuffers(weight, block_scale, x, shape, rows, q8_activation_bf16);
    try launchQ8(q8Function(&kernels.q8_rows_f32, &kernels.q8_rows_f32_f16), stream, weight, block_scale, x, x_rows, y, y_rows, y_row_stride, y_first, shape, rows, .f32, false);
}

/// Launches `gemv_q8_rows_tiled`: the BF16-activation product with the weight
/// fetch amortised over `tile_tokens` activation rows, i.e. its prefill form.
pub fn launchGemvQ8RowsTiled(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    checkQ8RowsBuffers(weight, block_scale, x, shape, rows, q8_activation_bf16);
    try launchQ8(q8Function(&kernels.q8_rows_tiled, &kernels.q8_rows_tiled_f16), stream, weight, block_scale, x, x_rows, y, y_rows, y_row_stride, 0, shape, rows, .bf16, true);
}

/// The most activation rows `gemv_q8_rows_shared_f32` accumulates at once: the
/// decode form's row bound, `INFERNO_MTP_K + 1` (`gemv.cu`'s
/// `gemv_shared_tokens_max`, mirrored here so a caller's row count is a checked
/// assertion and not a register array overflow). **9** since W9-ROWBOUND
/// (2026-12-17): `INFERNO_MTP_K` reaches 8, so a round verifies 9 rows. One
/// pass over the weight, 61-62 registers a thread, no shared memory.
pub const shared_tokens_max: u32 = 9;

/// Most output rows for which the f32-activation rows gemv takes the split grid
/// (`split_rows_per_block` rows a block) at the decode form's rows.
///
/// The split grid exists for a **small** `n`: the attention's `out_proj` (640
/// rows) and `k`/`v` (512) are 20 and 16 blocks of 32 rows on a 36-SM card, so
/// 16 SMs idle, and the rows form is latency-bound there. At the shared
/// expert's 2,560-row `down` the whole-block grid is already 80 blocks and the
/// split grid measured **6 % slower** in the engine's family table (0.156 ->
/// 0.166 ms on rank 0 at three rows), so the bound is where the block count
/// stops being the cost.
///
/// The shared expert's `gate`/`up` **pair** rows launch
/// (`launchGemvQ8PairF32xRowsSplit`) takes the same bound: its 640-row half is
/// 20 blocks in x per (half, row), and the splits measured 1.16x/1.20x/1.12x/
/// 1.05x at rows 1/2/3/5 while a pair at n=2,560 measured 1.01-1.02x - the
/// whole-block grid is already 80 blocks there.
pub const rows_split_max_n: u32 = 640;

/// Launches `gemv_q8_rows_shared_f32`: the head's f32 product over `rows`
/// BF16 activation rows with the band shared across them, one accumulator a
/// row - the `k + 1`-row verify form of `launchGemvQ8RowsF32`.
///
/// `rows` is the decode form's 2..9; a single row and a prefill window keep the
/// row-batched and token-tiled launches beside it. A written row is the
/// row-batched kernel's word (`the shared-band head gemv is bit-identical to
/// one launch a row`).
pub fn launchGemvQ8RowsSharedF32(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    assert(rows > 0 and rows <= shared_tokens_max);
    checkQ8RowsBuffers(weight, block_scale, x, shape, rows, q8_activation_bf16);
    assert(y_row_stride >= y_first + shape.n);
    assert(y.bytes >= @as(u64, rows) * y_row_stride * f32_bytes);

    var weight_arg = weight.pointer;
    var scale_arg = block_scale.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var stride_arg: c_int = @intCast(y_row_stride);
    var first_arg: c_int = @intCast(y_first);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&stride_arg),
        @ptrCast(&first_arg),
    };
    assert(parameters.len == 9);

    try q8Function(&kernels.q8_rows_shared_f32, &kernels.q8_rows_shared_f32_f16).launch(
        .{ 1, gridRows(shape.n, rows_per_block), 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_q8_rows_shared`: the BF16-activation product over `rows`
/// BF16 activation rows with the weight read once, one accumulator a row -
/// the `k + 1`-row verify form of `launchGemvQ8Rows`.
///
/// `rows` is the decode form's 2..9; one row (the decode step) and a prefill
/// window keep the row-batched and token-tiled launches beside it. A written
/// row is the row-batched kernel's word (`the shared-band bf16 rows gemv is
/// bit-identical to one launch per row`).
/// `gemv_q8_rows_shared_m3`'s wide-shape switch: the 128-thread, 16-row block
/// (`m3_16`) is taken above this `n`. Measured on eight cold matrices at rows
/// 3 (`bench_q8v`): `qkv` 10240x2560 65.76 -> 63.83 us, `z` 6144x2560 40.50 ->
/// 39.51, while `out_proj` 2560x6144 is 40.00 (256-thread) against 44.06
/// (128-thread).
pub const shared_m3_wide_min_n: u32 = 4096;

pub fn launchGemvQ8RowsShared(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    assert(rows > 0 and rows <= shared_tokens_max);
    checkQ8RowsBuffers(weight, block_scale, x, shape, rows, q8_activation_bf16);
    assert(y_row_stride >= y_first + shape.n);
    assert(y.pointer % vector_alignment == 0);
    assert(y.bytes >= q8OutElements(rows, y_row_stride, y_first, shape.n) * bf16_bytes);

    var weight_arg = weight.pointer;
    var scale_arg = block_scale.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var stride_arg: c_int = @intCast(y_row_stride);
    var first_arg: c_int = @intCast(y_first);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&stride_arg),
        @ptrCast(&first_arg),
    };
    assert(parameters.len == 9);

    // The `k = 2` verify's exact depth: a three-row body with no nine-slot
    // guards. The two block shapes are the 256-thread block for a small `n`
    // and the 128-thread, 16-row block for a wide one (`shared_m3_wide_min_n`).
    if (rows == 3) {
        if (shape.n > shared_m3_wide_min_n) {
            try q8Function(&kernels.q8_rows_shared_m3_16, &kernels.q8_rows_shared_m3_16_f16).launch(
                .{ 1, gridRows(shape.n, 16), 1 },
                .{ 128, 1, 1 },
                0,
                stream.handle,
                parameters[0..],
            );
        } else {
            try q8Function(&kernels.q8_rows_shared_m3, &kernels.q8_rows_shared_m3_f16).launch(
                .{ 1, gridRows(shape.n, rows_per_block), 1 },
                .{ block_threads, 1, 1 },
                0,
                stream.handle,
                parameters[0..],
            );
        }
        return;
    }

    try q8Function(&kernels.q8_rows_shared, &kernels.q8_rows_shared_f16).launch(
        .{ 1, gridRows(shape.n, rows_per_block), 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_q8_qsplit_f32x_shared`: the interleaved `q_proj` over `rows`
/// f32 activation rows with the weight read once - the `k + 1`-row verify form
/// of `launchGemvQ8QSplitF32x`.
///
/// One row lands where `launchGemvQ8QSplitF32x` puts it - batch row `b`'s head
/// block at `b * row_stride + head * head_dim` in `query` or `gate`.
pub fn launchGemvQ8QSplitF32xShared(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    query: *const cuda_context.DeviceBuffer,
    gate: *const cuda_context.DeviceBuffer,
    shape: Shape,
    head_dim: u32,
    rows: u32,
    row_stride: u32,
) kernel.KernelError!void {
    assert(rows > 0 and rows <= shared_tokens_max);
    checkQ8RowsBuffers(weight, block_scale, x, shape, rows, q8_activation_f32);
    assert(head_dim > 0);
    assert(shape.n % (2 * head_dim) == 0);
    assert(row_stride >= shape.n / 2);
    assert(query.pointer % vector_alignment == 0);
    assert(gate.pointer % vector_alignment == 0);
    assert(query.bytes >= @as(u64, rows) * row_stride * f32_bytes);
    assert(gate.bytes >= @as(u64, rows) * row_stride * f32_bytes);

    var weight_arg = weight.pointer;
    var scale_arg = block_scale.pointer;
    var x_arg = x.pointer;
    var query_arg = query.pointer;
    var gate_arg = gate.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var head_arg: c_int = @intCast(head_dim);
    var rows_arg: c_int = @intCast(rows);
    var stride_arg: c_int = @intCast(row_stride);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&query_arg),
        @ptrCast(&gate_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&head_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&stride_arg),
    };
    assert(parameters.len == 10);

    try q8Function(&kernels.q8_qsplit_f32x_shared, &kernels.q8_qsplit_f32x_shared_f16).launch(
        .{ 1, gridRows(shape.n, rows_per_block), 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_q8_qsplit_f32x_shared_rows2`: `launchGemvQ8QSplitF32xShared`
/// with **two output rows a lane**, which halves the per-output-row f32
/// activation reads the shared band pays (`n_rows x k x 4 B x rows` a layer:
/// 377 MB at three rows against 31.5 MB of weights).
///
/// The block covers `2 * rows_per_block` (64) rows, so the grid's row axis is
/// `gridRows(shape.n, 2 * rows_per_block)`. A written word is the shipped shared
/// launch's, pinned by `the two-row-a-lane q_proj gemv is bit-identical to the
/// shared-band launch`; measured at three rows **122.0 -> 83.2 us** (1.47x).
pub fn launchGemvQ8QSplitF32xSharedRows2(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    query: *const cuda_context.DeviceBuffer,
    gate: *const cuda_context.DeviceBuffer,
    shape: Shape,
    head_dim: u32,
    rows: u32,
    row_stride: u32,
) kernel.KernelError!void {
    assert(rows > 0 and rows <= shared_tokens_max);
    checkQ8RowsBuffers(weight, block_scale, x, shape, rows, q8_activation_f32);
    assert(head_dim > 0);
    assert(shape.n % (2 * head_dim) == 0);
    assert(row_stride >= shape.n / 2);
    assert(query.pointer % vector_alignment == 0);
    assert(gate.pointer % vector_alignment == 0);
    assert(query.bytes >= @as(u64, rows) * row_stride * f32_bytes);
    assert(gate.bytes >= @as(u64, rows) * row_stride * f32_bytes);

    var weight_arg = weight.pointer;
    var scale_arg = block_scale.pointer;
    var x_arg = x.pointer;
    var query_arg = query.pointer;
    var gate_arg = gate.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var head_arg: c_int = @intCast(head_dim);
    var rows_arg: c_int = @intCast(rows);
    var stride_arg: c_int = @intCast(row_stride);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&query_arg),
        @ptrCast(&gate_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&head_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&stride_arg),
    };
    assert(parameters.len == 10);

    try q8Function(&kernels.q8_qsplit_f32x_shared_rows2, &kernels.q8_qsplit_f32x_shared_rows2_f16).launch(
        .{ 1, gridRows(shape.n, 2 * rows_per_block), 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_q8_rows_tiled_f32`: the head's f32 product, tiled.
pub fn launchGemvQ8RowsTiledF32(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    checkQ8RowsBuffers(weight, block_scale, x, shape, rows, q8_activation_bf16);
    try launchQ8(q8Function(&kernels.q8_rows_tiled_f32, &kernels.q8_rows_tiled_f32_f16), stream, weight, block_scale, x, x_rows, y, y_rows, y_row_stride, y_first, shape, rows, .f32, true);
}

/// Launches `gemv_q8_rows_f32x`: `m` **f32** activation rows through one int8
/// weight matrix, into f32 products. `RowInjection` is `gemv_q8_rows`'s tail.
pub fn launchGemvQ8RowsF32x(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    shape: Shape,
    rows: u32,
    inject: ?RowInjection,
) kernel.KernelError!void {
    checkQ8RowsBuffers(weight, block_scale, x, shape, rows, q8_activation_f32);
    try launchQ8Injected(q8Function(&kernels.q8_rows_f32x, &kernels.q8_rows_f32x_f16), stream, weight, block_scale, x, x_rows, y, y_rows, y_row_stride, y_first, shape, rows, .f32, inject, false);
}

/// Launches `gemv_q8_rows_f32x_shared_rows2_8`: the weight-once rows form of the
/// f32-activation int8 GEMV over `rows` (2..`shared_tokens_max`) activation
/// rows, two output rows a lane, at the **wave-aligned grid**: one warp (32
/// threads) and `shared_rows_span` (eight) output rows a block, so `n` 2,560 is
/// 320 blocks over a 36-SM card instead of 40.
///
/// The 256-thread entry's 64-row block puts that `n` on 1.1 blocks a SM and
/// lands at 50 % of the 474.3 GB/s ceiling; the same body at the smaller block
/// measures 1.21-1.30x on `o_proj` (2560x6144) and the shared expert's `down`
/// (2560x640) at rows 2/3/5 (`bench_grid`, eight cold matrices), every word the
/// row-batched launch's (`the shared-band rows2 f32x gemv is bit-identical to
/// the row-batched launch` covers both entries). It is a grid change and
/// nothing else: the arithmetic, the eight lanes a row and the accumulator are
/// the 256-thread entry's, body for body.
pub fn launchGemvQ8RowsF32xSharedRows2(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    assert(rows > 1 and rows <= shared_tokens_max);
    checkQ8RowsBuffers(weight, block_scale, x, shape, rows, q8_activation_f32);
    assert(y_row_stride >= y_first + shape.n);
    assert(y.pointer % vector_alignment == 0);
    assert(y.bytes >= q8OutElements(rows, y_row_stride, y_first, shape.n) * f32_bytes);

    var weight_arg = weight.pointer;
    var scale_arg = block_scale.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var stride_arg: c_int = @intCast(y_row_stride);
    var first_arg: c_int = @intCast(y_first);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&stride_arg),
        @ptrCast(&first_arg),
    };
    assert(parameters.len == 9);

    try q8Function(&kernels.q8_rows_f32x_shared_rows2_8, &kernels.q8_rows_f32x_shared_rows2_8_f16).launch(
        .{ 1, gridRows(shape.n, shared_rows_span), 1 },
        .{ shared_rows_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_q8_rows_f32x_split`: the same product on the split grid,
/// `split_rows_per_block` (eight) output rows a block on a 64-thread block.
///
/// The rows form is latency-bound at the decode form's rows: its 640-row
/// `out_proj` is 20 full-width blocks on a 36-SM card, so 16 SMs idle. Every
/// output word is the full-width grid's (`row_slot_at` only picks the block),
/// pinned by `the split int8 f32x rows gemv is bit-identical to the whole-block
/// grid`. Measured at three rows on 24 distinct matrices: `out_proj`
/// 22.5 -> 13.3 us and `k`/`v` 10.0 -> 6.0 us.
pub fn launchGemvQ8RowsF32xSplit(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    shape: Shape,
    rows: u32,
    inject: ?RowInjection,
) kernel.KernelError!void {
    checkQ8RowsBuffers(weight, block_scale, x, shape, rows, q8_activation_f32);
    try launchQ8Injected(q8Function(&kernels.q8_rows_f32x_split, &kernels.q8_rows_f32x_split_f16), stream, weight, block_scale, x, x_rows, y, y_rows, y_row_stride, y_first, shape, rows, .f32, inject, true);
}

/// Launches `gemv_q8_qsplit_f32x`: **one launch for every row block of an
/// interleaved `q_proj`** in the int8 f32-activation family -
/// `launchGemvFp8QSplitF32x`'s grid, parity rule and destination layout, over a
/// Q8 weight's int8 codes and per-block scales.
///
/// Why it exists: `projectQHeads`' `.q8` branch had no grouped arm, so a decode
/// step issued one `gemv_q8_rows_f32x` per (head, half) - 48 launches of an
/// 8-block grid for one 12288x2560 matrix, 697 us a layer at 76 GB/s against
/// 343 GB/s for the GDN sibling's read of a weight of the same kind. All 48 are
/// the same arithmetic over different row blocks of one matrix; the arithmetic
/// is `gemv_q8_rows_f32x`'s row for row, so a word here is the per-head launch's
/// word for the same row (`the interleaved-block int8 gemv is bit-identical to
/// one launch per head and half`). One token, because the destination row is the
/// head's slice of a `[tokens][width]` accumulator and the multi-token block
/// keeps the per-head loop.
pub fn launchGemvQ8QSplitF32x(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    query: *const cuda_context.DeviceBuffer,
    gate: *const cuda_context.DeviceBuffer,
    shape: Shape,
    head_dim: u32,
) kernel.KernelError!void {
    checkQ8RowsBuffers(weight, block_scale, x, shape, 1, q8_activation_f32);
    assert(head_dim > 0);
    assert(shape.n % (2 * head_dim) == 0);
    assert(query.pointer % vector_alignment == 0);
    assert(gate.pointer % vector_alignment == 0);
    assert(query.bytes >= @as(u64, shape.n / 2) * f32_bytes);
    assert(gate.bytes >= @as(u64, shape.n / 2) * f32_bytes);

    var weight_arg = weight.pointer;
    var scale_arg = block_scale.pointer;
    var x_arg = x.pointer;
    var query_arg = query.pointer;
    var gate_arg = gate.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var head_arg: c_int = @intCast(head_dim);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&query_arg),
        @ptrCast(&gate_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&head_arg),
    };
    assert(parameters.len == 8);

    try q8Function(&kernels.q8_qsplit_f32x, &kernels.q8_qsplit_f32x_f16).launch(
        .{ gridRows(shape.n, rows_per_block), 1, 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_q8_qsplit_f32x_rows`: the interleaved `q_proj` over `rows`
/// f32 activation rows in one launch - the `k + 1`-row verify form of
/// `launchGemvQ8QSplitF32x`.
///
/// `query` and `gate` are `[rows][row_stride]` accumulators and `row_stride`
/// is their width (the attention block's `num_heads * head_dim`), so batch row
/// `b`'s head block lands at `b * row_stride + head * head_dim`. Every word is
/// the single-row launch's word for the same row: the kernel runs the same
/// `gemv_q8_row_acc_f32x` and only the store's base differs.
pub fn launchGemvQ8QSplitF32xRows(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    query: *const cuda_context.DeviceBuffer,
    gate: *const cuda_context.DeviceBuffer,
    shape: Shape,
    head_dim: u32,
    rows: u32,
    row_stride: u32,
) kernel.KernelError!void {
    assert(rows > 0);
    checkQ8RowsBuffers(weight, block_scale, x, shape, rows, q8_activation_f32);
    assert(head_dim > 0);
    assert(shape.n % (2 * head_dim) == 0);
    assert(row_stride >= shape.n / 2);
    assert(query.pointer % vector_alignment == 0);
    assert(gate.pointer % vector_alignment == 0);
    assert(query.bytes >= @as(u64, rows) * row_stride * f32_bytes);
    assert(gate.bytes >= @as(u64, rows) * row_stride * f32_bytes);

    var weight_arg = weight.pointer;
    var scale_arg = block_scale.pointer;
    var x_arg = x.pointer;
    var query_arg = query.pointer;
    var gate_arg = gate.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var head_arg: c_int = @intCast(head_dim);
    var rows_arg: c_int = @intCast(rows);
    var stride_arg: c_int = @intCast(row_stride);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&query_arg),
        @ptrCast(&gate_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&head_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&stride_arg),
    };
    assert(parameters.len == 10);

    try q8Function(&kernels.q8_qsplit_f32x_rows, &kernels.q8_qsplit_f32x_rows_f16).launch(
        .{ gridRows(shape.n, rows_per_block), rows, 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_q8_pair_f32x`: **one launch for two independent Q8
/// projections** over the same one-row f32 activation - the decode step's `k`
/// and `v` (or the shared expert's `gate` and `up`) on the shipped int8
/// checkpoint, which `launchGemvFp8PairF32x` serves only for E4M3.
///
/// Both matrices must be equal in extent, which is what makes `blockIdx.y` two
/// halves of one row space rather than two grids. Each half's words are the
/// single-matrix launch's for the same row (`the paired int8 f32x gemv is
/// bit-identical to two single-matrix launches`).
pub fn launchGemvQ8PairF32x(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    first_weight: *const cuda_context.DeviceBuffer,
    first_scale: *const cuda_context.DeviceBuffer,
    first_out: *const cuda_context.DeviceBuffer,
    second_weight: *const cuda_context.DeviceBuffer,
    second_scale: *const cuda_context.DeviceBuffer,
    second_out: *const cuda_context.DeviceBuffer,
    second_bf16: ?*const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    shape: Shape,
) kernel.KernelError!void {
    checkQ8RowsBuffers(first_weight, first_scale, x, shape, 1, q8_activation_f32);
    checkQ8RowsBuffers(second_weight, second_scale, x, shape, 1, q8_activation_f32);
    assert(first_out.pointer % vector_alignment == 0);
    assert(second_out.pointer % vector_alignment == 0);
    assert(first_out.bytes >= @as(u64, shape.n) * f32_bytes);
    assert(second_out.bytes >= @as(u64, shape.n) * f32_bytes);
    // The bf16 copy of the second half is `model_cast_f32_bf16`'s word for the
    // length the second product covers, and nothing else: a short buffer is a
    // state carve that disagrees with this shape, not a partial write.
    if (second_bf16) |narrow| {
        assert(narrow.pointer % vector_alignment == 0);
        assert(narrow.pointer != 0);
        assert(narrow.bytes >= @as(u64, shape.n) * 2);
    } else {
        assert(second_bf16 == null);
    }

    var first_weight_arg = first_weight.pointer;
    var first_scale_arg = first_scale.pointer;
    var first_out_arg = first_out.pointer;
    var second_weight_arg = second_weight.pointer;
    var second_scale_arg = second_scale.pointer;
    var second_out_arg = second_out.pointer;
    var second_bf16_arg: cuda_driver.DevicePtr = if (second_bf16) |narrow|
        narrow.pointer
    else
        0;
    var x_arg = x.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var parameters = [_]?*anyopaque{
        @ptrCast(&first_weight_arg),
        @ptrCast(&first_scale_arg),
        @ptrCast(&first_out_arg),
        @ptrCast(&second_weight_arg),
        @ptrCast(&second_scale_arg),
        @ptrCast(&second_out_arg),
        @ptrCast(&second_bf16_arg),
        @ptrCast(&x_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
    };
    assert(parameters.len == 10);

    try q8Function(&kernels.q8_pair_f32x, &kernels.q8_pair_f32x_f16).launch(
        .{ gridRows(shape.n, rows_per_block), 2, 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_q8_pair_f32x_silu`: the shared expert's two Q8 projections
/// and `moe_silu_mul` in one launch. Gate and up occupy separate eight-lane
/// groups of one warp and exchange their reduced totals by shuffle, so the
/// epilogue sees the same two totals as the paired launch followed by
/// `moe_silu_mul`; only `act` is written.
pub fn launchGemvQ8PairF32xSilu(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    first_weight: *const cuda_context.DeviceBuffer,
    first_scale: *const cuda_context.DeviceBuffer,
    second_weight: *const cuda_context.DeviceBuffer,
    second_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    act: *const cuda_context.DeviceBuffer,
    shape: Shape,
) kernel.KernelError!void {
    checkQ8RowsBuffers(first_weight, first_scale, x, shape, 1, q8_activation_f32);
    checkQ8RowsBuffers(second_weight, second_scale, x, shape, 1, q8_activation_f32);
    assert(act.pointer % vector_alignment == 0);
    assert(act.bytes >= @as(u64, shape.n) * f32_bytes);

    var first_weight_arg = first_weight.pointer;
    var first_scale_arg = first_scale.pointer;
    var second_weight_arg = second_weight.pointer;
    var second_scale_arg = second_scale.pointer;
    var act_arg = act.pointer;
    var x_arg = x.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var parameters = [_]?*anyopaque{
        @ptrCast(&first_weight_arg),
        @ptrCast(&first_scale_arg),
        @ptrCast(&second_weight_arg),
        @ptrCast(&second_scale_arg),
        @ptrCast(&act_arg),
        @ptrCast(&x_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
    };
    assert(parameters.len == 8);

    try q8Function(&kernels.q8_pair_f32x_silu, &kernels.q8_pair_f32x_silu_f16).launch(
        .{ gridRows(shape.n, pair_silu_rows_per_block), 1, 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_q8_pair_f32x_rows`: the paired Q8 projections over `rows`
/// f32 activation rows in one launch - the `k + 1`-row verify form of
/// `launchGemvQ8PairF32x`.
///
/// `first_out` and `second_out` are the two destinations' bases in the
/// caller's row (the shared expert's `[gate | up]` halves are two views of one
/// buffer), and batch row `b` lands at `b * row_stride` from each. Every word
/// is the single-row pair's word for the same row: the kernel runs the same
/// `gemv_q8_row_acc_f32x` and only the store's base differs.
pub fn launchGemvQ8PairF32xRows(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    first_weight: *const cuda_context.DeviceBuffer,
    first_scale: *const cuda_context.DeviceBuffer,
    first_out: *const cuda_context.DeviceBuffer,
    second_weight: *const cuda_context.DeviceBuffer,
    second_scale: *const cuda_context.DeviceBuffer,
    second_out: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    shape: Shape,
    rows: u32,
    row_stride: u32,
) kernel.KernelError!void {
    try launchQ8PairRows(
        q8Function(&kernels.q8_pair_f32x_rows, &kernels.q8_pair_f32x_rows_f16),
        stream,
        first_weight,
        first_scale,
        first_out,
        second_weight,
        second_scale,
        second_out,
        x,
        shape,
        rows,
        row_stride,
        rows_per_block,
        block_threads,
    );
}

/// Launches `gemv_q8_pair_f32x_rows_split`: the same product on the split grid,
/// `split_rows_per_block` (eight) output rows a block on a 64-thread block.
///
/// The shared expert's `gate`/`up` pair is 640 rows a half, so the full-width
/// grid is 20 blocks in x per (half, row) on a 36-SM card. Every output word is
/// the full-width grid's (`row_slot_at` only picks the block), pinned by `the
/// split paired int8 rows gemv is bit-identical to the whole-block grid`.
/// Measured at n=640, k=2560 on 24 distinct matrices: 10.9/14.4/18.4/26.4 us
/// (full width) against 9.4/12.0/16.3/25.3 us at rows 1/2/3/5 - 1.16x/1.20x/
/// 1.12x/1.05x - and 1.01-1.02x at n=2560, which is what `rows_split_max_n`
/// bounds.
pub fn launchGemvQ8PairF32xRowsSplit(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    first_weight: *const cuda_context.DeviceBuffer,
    first_scale: *const cuda_context.DeviceBuffer,
    first_out: *const cuda_context.DeviceBuffer,
    second_weight: *const cuda_context.DeviceBuffer,
    second_scale: *const cuda_context.DeviceBuffer,
    second_out: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    shape: Shape,
    rows: u32,
    row_stride: u32,
) kernel.KernelError!void {
    try launchQ8PairRows(
        q8Function(&kernels.q8_pair_f32x_rows_split, &kernels.q8_pair_f32x_rows_split_f16),
        stream,
        first_weight,
        first_scale,
        first_out,
        second_weight,
        second_scale,
        second_out,
        x,
        shape,
        rows,
        row_stride,
        split_rows_per_block,
        split_block_threads,
    );
}

/// The launch `launchGemvQ8PairF32xRows` and its split grid end in, with the
/// grid's row coverage and block size named: `rows_per_block`/`block_threads`
/// for the full-width grid and `split_rows_per_block`/`split_block_threads` for
/// the split one.
///
/// The two numbers are a grid change and nothing else (`row_slot_at` decides
/// only which block an output row lands in), which is why each entry point
/// exists for one pair of named constants and the kernel's own `kRowsPerBlock`
/// has to be the coverage passed here.
fn launchQ8PairRows(
    function: *const kernel.Function,
    stream: *const cuda_context.Stream,
    first_weight: *const cuda_context.DeviceBuffer,
    first_scale: *const cuda_context.DeviceBuffer,
    first_out: *const cuda_context.DeviceBuffer,
    second_weight: *const cuda_context.DeviceBuffer,
    second_scale: *const cuda_context.DeviceBuffer,
    second_out: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    shape: Shape,
    rows: u32,
    row_stride: u32,
    rows_per_block_launch: u32,
    block_threads_launch: u32,
) kernel.KernelError!void {
    assert(rows > 0);
    assert(row_stride >= shape.n);
    assert(function.handle != null);
    assert(rows_per_block_launch > 0 and rows_per_block_launch % lanes_per_row == 0);
    assert(block_threads_launch / warp_threads * (warp_threads / lanes_per_row) ==
        rows_per_block_launch);
    checkQ8RowsBuffers(first_weight, first_scale, x, shape, rows, q8_activation_f32);
    checkQ8RowsBuffers(second_weight, second_scale, x, shape, rows, q8_activation_f32);
    assert(first_out.pointer % vector_alignment == 0);
    assert(second_out.pointer % vector_alignment == 0);
    // Each half's last write is its last row's `shape.n`-th column, so that is
    // the extent each view must hold - the shared expert's second half starts
    // one `n` into the buffer and reaches exactly the buffer's end.
    const needed: u64 = (@as(u64, rows - 1) * row_stride + shape.n) * f32_bytes;
    assert(first_out.bytes >= needed);
    assert(second_out.bytes >= needed);

    var first_weight_arg = first_weight.pointer;
    var first_scale_arg = first_scale.pointer;
    var first_out_arg = first_out.pointer;
    var second_weight_arg = second_weight.pointer;
    var second_scale_arg = second_scale.pointer;
    var second_out_arg = second_out.pointer;
    var x_arg = x.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var stride_arg: c_int = @intCast(row_stride);
    var parameters = [_]?*anyopaque{
        @ptrCast(&first_weight_arg),
        @ptrCast(&first_scale_arg),
        @ptrCast(&first_out_arg),
        @ptrCast(&second_weight_arg),
        @ptrCast(&second_scale_arg),
        @ptrCast(&second_out_arg),
        @ptrCast(&x_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&stride_arg),
    };
    assert(parameters.len == 11);

    try function.launch(
        .{ gridRows(shape.n, rows_per_block_launch), 2, rows },
        .{ block_threads_launch, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_q8_rows_tiled_f32x`: the f32-activation product with the weight
/// fetch amortised over `tile_tokens` activation rows.
pub fn launchGemvQ8RowsTiledF32x(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    checkQ8RowsBuffers(weight, block_scale, x, shape, rows, q8_activation_f32);
    try launchQ8(q8Function(&kernels.q8_rows_tiled_f32x, &kernels.q8_rows_tiled_f32x_f16), stream, weight, block_scale, x, x_rows, y, y_rows, y_row_stride, y_first, shape, rows, .f32, true);
}

/// Launches `gemv_q8_rows_mma_f32x`: the f32-activation int8 product on the
/// tensor-core pipe (I-147), i.e. `gemv_q8_rows_tiled_f32x`'s shape and
/// destination with the products issued as int8 MMAs against a `Q8_1`
/// activation instead of scalar FMAs against the f32 one.
///
/// **The activation operand is quantised here and is not on the FFMA tile**: the
/// product is exact in the weights and in the integer accumulation, and its only
/// rounding is `|x - Q8_1(x)| <= block_amax / 254` per element. A caller reaches
/// this when `rows` fills an MMA tile (`q8_mma_tokens`), `shape.n` is a whole
/// number of output tiles and `shape.k` is a whole number of blocks; each is
/// asserted here, so a shape the tile cannot cover has to name the FFMA launch.
pub fn launchGemvQ8RowsMmaF32x(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    checkQ8RowsBuffers(weight, block_scale, x, shape, rows, q8_activation_f32);
    assert(rows >= q8_mma_tokens);
    assert(shape.n % q8_mma_rows == 0);
    assert(shape.k % q8_mma_stage_k == 0);
    checkQ8OutExtent(y, y_rows, y_row_stride, y_first, shape, rows, .f32);
    if (x_rows) |table| assert(table.bytes >= @as(u64, rows) * 4);

    var weight_arg = weight.pointer;
    var scale_arg = block_scale.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = if (x_rows) |table| table.pointer else 0;
    var y_rows_arg: u64 = if (y_rows) |table| table.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var first_arg: c_int = @intCast(y_first);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
        @ptrCast(&first_arg),
    };
    assert(parameters.len == 11);

    try q8Function(&kernels.q8_rows_mma_f32x, &kernels.q8_rows_mma_f32x_f16).launch(
        .{ gridRows(shape.n, q8_mma_rows), gridRows(rows, q8_mma_tokens), 1 },
        .{ q8_mma_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// The dense MMA selector's variable: `INFERNO_DENSE_MMA` = `int8x16` |
/// `int8x32`.
///
/// **It lives in this file and not in `model/exec.zig`** because this is where
/// both kernels are in scope: the staged launchers below are the only two sites
/// that can issue either width, so the read sits beside the `launch` calls it
/// chooses between rather than an owner away from them.
///
/// Unset (or empty) runs the **K-16** tile that shipped - `m8n8k16`, 1,024 MAC a
/// instruction - and `int8x32` runs the **K-32** one - `m16n8k32`, 4,096 MAC a
/// instruction at the same issue rate, measured 54.33 against 219.37 TFLOP/s
/// (`tools/bench/mma_family_rate.cu`, medians of 7, one clock, one run).
///
/// **It is not a numerics arm.** Both widths take the same int8 codes and the
/// same per-32 f32 scales, sum a 32-element block into one exact int32
/// accumulator, and fold the block's f32 scale once after it, so the products
/// are bit-identical and the gate asserts that word for word against the CPU
/// reference *and* against the K-16 tile. No quality budget is spent on it.
///
/// A value that is none of the two is **refused, never defaulted**: a flag whose
/// typo silently runs the shipped arm is a gate that cannot fail. The refusal
/// names the member a reader will reach for next, `mxfp8`, with the measurement
/// that closed it - the block-scaled FP8 instruction is 217.12 TFLOP/s against
/// int8's 219.37 on the same 0.248-MMA/clock pipe, and its operands are `e4m3`,
/// i.e. a 3-bit mantissa that measured KLD 0.06815 against a 0.05568 bar the last
/// time the dense path ran at that precision.
pub const dense_mma_variable = "INFERNO_DENSE_MMA";

/// Which int8 MMA the dense tiles issue: the K-32 one that ships, or the K-16 one
/// `dense_mma_variable` restores.
pub const DenseMma = enum { k16, k32 };

/// Reads `dense_mma_variable` once per launch, the way every other dense arm
/// switch in this tree is read.
///
/// The refusal is `kernel.KernelError.invalid_value` rather than a bare error of
/// its own: a launcher's contract is that set, and a variant switch that widened
/// it would be a new failure mode on every caller's error handling. The name it
/// printed is the diagnosis; the code is the family's own.
pub fn denseMmaSetting() kernel.KernelError!DenseMma {
    // **The K-32 tile is the shipped default**, on the strength of two measured
    // arms rather than on the instruction count: -12.6 % on
    // `gemv_q8_rows_mma_staged` and -12.9 % on `_staged_f32x` in one forward at
    // chunk 16,384 (-1.62 % on the four-card wall, `.agents/tasks/dense-m16n8k32.md`),
    // and -13.4 % / -10.3 % of the GDN family on this lane's own arm
    // (`.agents/tasks/compute-gap.md`, Arm 2a). Both digests held for it
    // (`3817c4a7752d9132` / `fcb9ded94cf95932`), because the products are
    // bit-identical: the int32 accumulator is exact at both widths and the block's
    // f32 scale is folded once per 32-element block either way.
    //
    // `int8x16` stays as the way back, and it is the arm a future lane needs if
    // this one ever measures worse on a shape it did not test.
    const value = std.posix.getenv(dense_mma_variable) orelse return .k32;
    if (value.len == 0) return .k32;
    assert(value.len > 0);
    if (std.mem.eql(u8, value, "int8x16")) return .k16;
    if (std.mem.eql(u8, value, "int8x32")) return .k32;
    std.debug.print(
        "dense mma: {s} is not a rung; {s} takes int8x16 | int8x32 " ++
            "(mxfp8 is 217.12 TFLOP/s against int8's 219.37 on the same pipe " ++
            "and needs a 3-bit mantissa: .agents/tasks/dense-m16n8k32.md)\n",
        .{ value, dense_mma_variable },
    );
    return kernel.KernelError.invalid_value;
}

/// Launches `gemv_q8_rows_mma_staged_f32x`: the same tile, arithmetic and
/// destination as `launchGemvQ8RowsMmaF32x`, with its activation operand the
/// `Q8_1` plane a `int8_mma.launchQuantizeRows` call already wrote.
///
/// **Bit-identical to the inline launch, and the gate asserts that** rather than
/// a bound: both read the same quantiser's codes for the same rows and differ
/// only in *when* they are computed. What the staged form buys is that the
/// quantisation happens once per token tile instead of once per output tile,
/// which the ablation priced at 3.3x (10.4 -> 34.9 TFLOP/s).
///
/// **And the instruction is the selector's.** `dense_mma_variable` names the
/// K-32 form, in which case this launches `gemv_q8_rows_mma32_staged_f32x` -
/// the same tile at four times the contracted width per instruction, whose
/// products are bit-identical - and the K-16 launch below otherwise. The
/// contract above is checked for both, so the flag chooses a pipe, never a
/// shape.
pub fn launchGemvQ8RowsMmaStagedF32x(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    plane_codes: *const cuda_context.DeviceBuffer,
    plane_scales: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    // **Any row count, not a whole tile of them.** The tile masks a partial one
    // (`rows_live` stages zeros past `m`, the epilogue writes only `token < m`),
    // and the fold-free head arm calls this with `logits_rows` rows (50) - below
    // the 64-row tile. The shipped selector still only reaches this at 64 or
    // more (`launchQ8F32x`'s predicate), so relaxing the contract moves no
    // shipped launch.
    assert(rows > 0);
    assert(shape.n % q8_mma_rows == 0);
    assert(shape.k % q8_mma_stage_k == 0);
    // The plane is `[rows][k]` int8 and `[rows][k / 32]` f32, which is
    // `int8_mma.launchQuantizeRows`'s layout and the reason it is quantised once.
    assert(plane_codes.bytes >= q8PlaneCodesBytes(shape, rows));
    assert(plane_scales.bytes >= q8PlaneScaleBytes(shape, rows));
    assert(weight.bytes >= @as(u64, shape.n) * shape.k);
    checkQ8OutExtent(y, y_rows, y_row_stride, y_first, shape, rows, .f32);

    var weight_arg = weight.pointer;
    var scale_arg = block_scale.pointer;
    var plane_arg = plane_codes.pointer;
    var plane_scale_arg = plane_scales.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = 0;
    var y_rows_arg: u64 = if (y_rows) |table| table.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var first_arg: c_int = @intCast(y_first);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&plane_arg),
        @ptrCast(&plane_scale_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
        @ptrCast(&first_arg),
    };
    assert(parameters.len == 12);

    // The **fold-free** arm first, and one branch ahead of the instruction-width
    // selector: it is not a width, it is a different scale layout and a
    // different arithmetic (one int32 accumulator over the whole `k`), so a
    // `int8x16` rung must not be able to route around it into a tile that would
    // read the per-row scales as per-block ones.
    if (dense_int8.foldfreeEnabled()) {
        try launchGemvQ8RowsFoldfreeBatchedF32x(
            kernels,
            stream,
            weight,
            block_scale,
            plane_codes,
            plane_scales,
            y,
            y_rows,
            y_row_stride,
            y_first,
            shape,
            rows,
        );
        return;
    }

    // The K-32 selector, one branch ahead of the launch it changes. Both arms
    // have passed the same contract above, so this is a choice of instruction
    // and nothing else.
    if (try denseMmaSetting() == .k32) {
        try launchGemvQ8RowsMma32StagedF32x(
            kernels,
            stream,
            weight,
            block_scale,
            plane_codes,
            plane_scales,
            y,
            y_rows,
            y_row_stride,
            y_first,
            shape,
            rows,
        );
        return;
    }

    try q8Function(&kernels.q8_rows_mma_staged_f32x, &kernels.q8_rows_mma_staged_f32x_f16).launch(
        .{ gridRows(shape.n, q8_mma_rows), gridRows(rows, q8_mma_tokens), 1 },
        .{ q8_mma_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_q8_rows_mma32_batched_f32x`: the **K-32** int8 tile - the same
/// argument list, the same 64x64 grid, the same 128 threads and the same 5,376 B
/// of shared as `launchGemvQ8RowsMmaStagedF32x`, issuing `m16n8k32` int8 MMAs.
///
/// One instruction contracts a whole 32-element block instead of half of one,
/// which is 4x the MAC per instruction on the same tensor pipe: 219.37 TFLOP/s
/// against 54.33 for `m8n8k16`, both at 0.248 MMA/SM/clock
/// (`tools/bench/mma_family_rate.cu`, medians of 7). The products are
/// **bit-identical** to the narrow tile's - int32 accumulation is exact at both
/// widths and the epilogue folds its f32 scale once per block in both - and the
/// gate in this file asserts that word for word rather than to a bound, which is
/// why this is a speed switch and not a quality arm.
pub fn launchGemvQ8RowsMma32StagedF32x(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    plane_codes: *const cuda_context.DeviceBuffer,
    plane_scales: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    assert(rows >= q8_mma_tokens);
    assert(shape.n % q8_mma_rows == 0);
    assert(shape.k % q8_mma_stage_k == 0);
    assert(plane_codes.bytes >= q8PlaneCodesBytes(shape, rows));
    assert(plane_scales.bytes >= q8PlaneScaleBytes(shape, rows));
    assert(weight.bytes >= @as(u64, shape.n) * shape.k);
    checkQ8OutExtent(y, y_rows, y_row_stride, y_first, shape, rows, .f32);

    var weight_arg = weight.pointer;
    var scale_arg = block_scale.pointer;
    var plane_arg = plane_codes.pointer;
    var plane_scale_arg = plane_scales.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = 0;
    var y_rows_arg: u64 = if (y_rows) |table| table.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var first_arg: c_int = @intCast(y_first);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&plane_arg),
        @ptrCast(&plane_scale_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
        @ptrCast(&first_arg),
    };
    assert(parameters.len == 12);

    try q8Function(&kernels.q8_rows_mma32_batched_f32x, &kernels.q8_rows_mma32_batched_f32x_f16).launch(
        .{ gridRows(shape.n, q8_mma_rows), gridRows(rows, q8_mma_tokens), 1 },
        .{ q8_mma_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_q8_rows_mma32_headgroup_batched_f32x`:
/// `launchGemvQ8RowsMma32StagedF32x`'s tile over a **group of heads of one
/// parity** of the interleaved `q_proj`, whose output rows are contiguous in
/// the `[tokens][width]` accumulator while the weight rows are `head_rows`
/// apart (the other parity's block sits between one head and the next).
///
/// `weight` and `block_scale` are the **group's** buffers: row `head_rows` of
/// the launch's `shape.n` output rows is weight row `head_rows` of this view,
/// which is the first head's second block. `head_rows` is `head_dim`.
///
/// The products are `launchGemvQ8RowsMma32StagedF32x`'s word for word - the
/// same tile, the same fold, a different weight row per block - and the test in
/// this file asserts that rather than a bound. It exists because the interleaved
/// `q_proj` is otherwise one launch a head: `n` 256 is a 4 x 32 = 128-block grid
/// over 36 SMs at a 7-block/SM limit, and the launch sequence measures
/// 3.292 -> 2.771 ms (1.188x) at 2,048 tokens with four heads a launch
/// (`tools/bench/gemv_qsa_projections.cu`).
pub fn launchGemvQ8RowsMma32HeadGroupF32x(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    plane_codes: *const cuda_context.DeviceBuffer,
    plane_scales: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    shape: Shape,
    rows: u32,
    head_rows: u32,
) kernel.KernelError!void {
    assert(rows >= q8_mma_tokens);
    assert(shape.n % q8_mma_rows == 0);
    assert(shape.k % q8_mma_stage_k == 0);
    assert(head_rows >= q8_mma_rows and head_rows % q8_mma_rows == 0);
    assert(shape.n % head_rows == 0);
    assert(plane_codes.bytes >= q8PlaneCodesBytes(shape, rows));
    assert(plane_scales.bytes >= q8PlaneScaleBytes(shape, rows));
    assert(weight.bytes >= @as(u64, shape.n) * shape.k);
    checkQ8OutExtent(y, y_rows, y_row_stride, y_first, shape, rows, .f32);

    var weight_arg = weight.pointer;
    var scale_arg = block_scale.pointer;
    var plane_arg = plane_codes.pointer;
    var plane_scale_arg = plane_scales.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = 0;
    var y_rows_arg: u64 = if (y_rows) |table| table.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var first_arg: c_int = @intCast(y_first);
    var head_rows_arg: c_int = @intCast(head_rows);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&plane_arg),
        @ptrCast(&plane_scale_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
        @ptrCast(&first_arg),
        @ptrCast(&head_rows_arg),
    };
    assert(parameters.len == 13);

    try q8Function(&kernels.q8_rows_mma32_headgroup_batched_f32x, &kernels.q8_rows_mma32_headgroup_batched_f32x_f16).launch(
        .{ gridRows(shape.n, q8_mma_rows), gridRows(rows, q8_mma_tokens), 1 },
        .{ q8_mma_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// The switch for the **small-N** int8 tile: `INFERNO_Q8_ROWS_MMA`, the
/// verify's `k + 1`-row dense q8 projections.
pub const q8_rows_mma_variable = "INFERNO_Q8_ROWS_MMA";

/// Whether the verify-rows dense q8 projections take the small-N int8 tile
/// instead of the FFMA rows forms (`gemv_q8_rows_shared*` /
/// `gemv_q8_rows_f32x*`).
///
/// **Default OFF.** The tile is the same arithmetic as the prefill int8 tile but
/// its activation operand is `Q8_1`-quantised where the FFMA rows kernels read
/// the f32/BF16 row itself, so it is an arithmetic change and owes the KLD arm
/// this variable exists for. Unset, empty or `0` keeps the shipped FFMA forms.
pub fn q8RowsMmaEnabled() bool {
    const value = std.posix.getenv(q8_rows_mma_variable) orelse return false;
    return value.len > 0 and !std.mem.eql(u8, value, "0");
}

/// Whether the small-N tile can cover this shape at this row count: `rows` in
/// the verify's range, `n` a whole number of the block's output rows and `k` a
/// whole number of its stages.
pub fn q8SmallTileServes(shape: Shape, rows: u32) bool {
    assert(shape.n > 0 and shape.k > 0);
    assert(rows > 0);
    return q8RowsMmaEnabled() and rows <= q8_small_tokens and
        shape.n % q8_small_block_rows == 0 and shape.k % q8_small_stage_k == 0;
}

/// Launches `gemv_q8_rows_mma32_small_f32x`: the small-N int8 tile over **f32**
/// activation rows, into f32 products.
///
/// The activation operand is `Q8_1`-quantised inside the tile
/// (`q8_small_stage`), so this is **not** the FFMA rows form's product and
/// carries the prefill int8 arm's activation-quantisation error. Its own
/// arithmetic is the shipped prefill tile's and its products are bit-identical
/// to `gemv_q8_rows_mma32_staged_f32x` on the same rows - the gate in this file
/// asserts that word for word.
///
/// `rows` is 2..`q8_small_tokens` (the verify's `k + 1`); one tile covers them
/// all, so the grid's y axis is 1 and there is no row table.
pub fn launchGemvQ8RowsMmaSmallF32x(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    checkQ8RowsBuffers(weight, block_scale, x, shape, rows, q8_activation_f32);
    assert(rows > 0 and rows <= q8_small_tokens);
    assert(shape.n % q8_small_block_rows == 0);
    assert(shape.k % q8_small_stage_k == 0);
    assert(y_row_stride >= y_first + shape.n);
    checkQ8OutExtent(y, null, y_row_stride, y_first, shape, rows, .f32);

    var weight_arg = weight.pointer;
    var scale_arg = block_scale.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var stride_arg: c_int = @intCast(y_row_stride);
    var first_arg: c_int = @intCast(y_first);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&stride_arg),
        @ptrCast(&first_arg),
    };
    assert(parameters.len == 9);

    try q8Function(&kernels.q8_rows_mma32_small_f32x, &kernels.q8_rows_mma32_small_f32x_f16).launch(
        .{ gridRows(shape.n, q8_small_block_rows), 1, 1 },
        .{ q8_small_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_q8_rows_mma32_small`: the same tile over **BF16** activation
/// rows into BF16 products - the GDN `in_proj_qkv`, `in_proj_z` and `out_proj`
/// form that `gemv_q8_rows_shared` serves today.
pub fn launchGemvQ8RowsMmaSmall(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    checkQ8RowsBuffers(weight, block_scale, x, shape, rows, q8_activation_bf16);
    assert(rows > 0 and rows <= q8_small_tokens);
    assert(shape.n % q8_small_block_rows == 0);
    assert(shape.k % q8_small_stage_k == 0);
    assert(y_row_stride >= y_first + shape.n);
    checkQ8OutExtent(y, null, y_row_stride, y_first, shape, rows, .bf16);

    var weight_arg = weight.pointer;
    var scale_arg = block_scale.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var stride_arg: c_int = @intCast(y_row_stride);
    var first_arg: c_int = @intCast(y_first);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&stride_arg),
        @ptrCast(&first_arg),
    };
    assert(parameters.len == 9);

    try q8Function(&kernels.q8_rows_mma32_small, &kernels.q8_rows_mma32_small_f16).launch(
        .{ gridRows(shape.n, q8_small_block_rows), 1, 1 },
        .{ q8_small_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_q8_rows_foldfree_batched_f32x`: `launchGemvQ8RowsMma32StagedF32x`'s
/// argument list over the **per-row** scale layout - one FP32 weight scale an
/// output row and one an activation row - with an int32 accumulator over the
/// whole contraction and one fold at the end.
///
/// It is reached exactly when `dense_int8.foldfreeEnabled`, and the layout, the
/// plane quantiser and this tile are one decision: the tile reads
/// `w_scale[row]` and `plane_scale[token]`, which is only the pointer's meaning
/// when the load wrote one scale a row.
///
/// The int32 accumulator does not saturate: the deepest dense contraction is
/// 6,144 elements, so `|acc| <= 6,144 * 127 * 127 = 9.9e7` against an int32's
/// 2.1e9. Asserted here so a shape that could saturate is refused rather than
/// silently clipped (`satfinite`).
///
/// **`rows` may be any count, not a tile of them.** The `lm_head` band is
/// `forward_arena.logits_rows` (50) rows - below the 64-row tile - and the tile
/// masks a partial one: `rows_live` stages zeros past `m` and the epilogue
/// writes only `token < m`. The shipped FFMA head has no tile at all, which is
/// why that path never needed to say so.
fn launchGemvQ8RowsFoldfreeBatchedF32x(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    row_scale: *const cuda_context.DeviceBuffer,
    plane_codes: *const cuda_context.DeviceBuffer,
    plane_scales: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    assert(rows > 0);
    assert(shape.n % q8_mma_rows == 0);
    assert(shape.k % q8_mma_stage_k == 0);
    assert(@as(u64, shape.k) * 127 * 127 < 2_147_483_648);
    assert(plane_codes.bytes >= q8PlaneCodesBytes(shape, rows));
    assert(plane_scales.bytes >= q8PlaneScaleBytes(shape, rows));
    assert(weight.bytes >= @as(u64, shape.n) * shape.k);
    assert(row_scale.bytes >= @as(u64, shape.n) * dense_int8.scaleBytes());
    checkQ8OutExtent(y, y_rows, y_row_stride, y_first, shape, rows, .f32);

    var weight_arg = weight.pointer;
    var scale_arg = row_scale.pointer;
    var plane_arg = plane_codes.pointer;
    var plane_scale_arg = plane_scales.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = 0;
    var y_rows_arg: u64 = if (y_rows) |table| table.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var first_arg: c_int = @intCast(y_first);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&plane_arg),
        @ptrCast(&plane_scale_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
        @ptrCast(&first_arg),
    };
    assert(parameters.len == 12);

    try q8Function(&kernels.q8_rows_foldfree_batched_f32x, &kernels.q8_rows_foldfree_batched_f32x_f16).launch(
        .{ gridRows(shape.n, q8_mma_rows), gridRows(rows, q8_mma_tokens), 1 },
        .{ q8_mma_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_q8_quantize_rows_bf16`: one `Q8_1` plane from a BF16 activation
/// plane, row by row. The same schedule as `int8_mma.launchQuantizeRows`, over
/// the dtype the GDN projections hold.
///
/// `columns` must be a whole number of 128-element groups (four warps of 32), so
/// a `k` the schedule cannot cover is refused here rather than launched short.
pub fn launchQ8QuantizeRowsBf16(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    source: *const cuda_context.DeviceBuffer,
    values: *const cuda_context.DeviceBuffer,
    scales: *const cuda_context.DeviceBuffer,
    columns: u32,
    rows: u32,
) kernel.KernelError!void {
    assert(rows > 0);
    assert(source.bytes >= @as(u64, rows) * columns * bf16_bytes);
    assert(values.bytes >= @as(u64, rows) * columns);
    assert(scales.bytes >=
        @as(u64, rows) * dense_int8.blocksPerRow(columns) * f32_bytes);

    var source_arg = source.pointer;
    var values_arg = values.pointer;
    var scales_arg = scales.pointer;
    var columns_arg: c_int = @intCast(columns);
    var rows_arg: c_int = @intCast(rows);
    var parameters = [_]?*anyopaque{
        @ptrCast(&source_arg),
        @ptrCast(&values_arg),
        @ptrCast(&scales_arg),
        @ptrCast(&columns_arg),
        @ptrCast(&rows_arg),
    };
    assert(parameters.len == 5);

    if (dense_int8.foldfreeEnabled()) {
        // One block a row, the amax reduced over the whole row by the block's
        // four warps: the plane `gemv_q8_rows_foldfree_batched` reads.
        try kernels.q8_quantize_rows_foldfree_bf16.launch(
            .{ rows, 1, 1 },
            .{ q8_quantize_threads, 1, 1 },
            0,
            stream.handle,
            parameters[0..],
        );
        return;
    }
    assert(columns % (dense_int8.block_elements * q8_quantize_warps) == 0);
    try kernels.q8_quantize_rows_bf16.launch(
        .{ gridRows(rows * (columns / dense_int8.block_elements), q8_quantize_warps), 1, 1 },
        .{ q8_quantize_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_q8_quantize_rows_f32`: the same plane and the same schedule
/// from an **f32** activation plane.
///
/// **This is the dense arm's own quantiser, not `int8_mma.launchQuantizeRows`.**
/// That one belongs to the expert path and its activation grid is 16
/// (`int8_mma.activation_block`, one scale per `m8n8k16` step), so borrowing it
/// asked for twice the scales this plane holds and tripped its own size assert on
/// the first real forward. The dense plane's contract is
/// `dense_int8.block_elements` (32) and it says so in this launcher, so the two
/// arms' block widths can move independently.
pub fn launchQ8QuantizeRowsF32(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    source: *const cuda_context.DeviceBuffer,
    values: *const cuda_context.DeviceBuffer,
    scales: *const cuda_context.DeviceBuffer,
    columns: u32,
    rows: u32,
) kernel.KernelError!void {
    assert(rows > 0);
    assert(source.bytes >= @as(u64, rows) * columns * f32_bytes);
    assert(values.bytes >= @as(u64, rows) * columns);
    // **One f32 scale per scale group**, the projection the tile folds after
    // its int32 accumulator: `dense_int8.block_elements` (32) in the shipped
    // layout, the whole row when fold-free. A view sized for the expert path's
    // 16-wide grid is short by half and trips here, which is the whole point.
    assert(scales.bytes >=
        @as(u64, rows) * dense_int8.blocksPerRow(columns) * f32_bytes);

    var source_arg = source.pointer;
    var values_arg = values.pointer;
    var scales_arg = scales.pointer;
    var columns_arg: c_int = @intCast(columns);
    var rows_arg: c_int = @intCast(rows);
    var parameters = [_]?*anyopaque{
        @ptrCast(&source_arg),
        @ptrCast(&values_arg),
        @ptrCast(&scales_arg),
        @ptrCast(&columns_arg),
        @ptrCast(&rows_arg),
    };
    assert(parameters.len == 5);

    if (dense_int8.foldfreeEnabled()) {
        try kernels.q8_quantize_rows_foldfree_f32.launch(
            .{ rows, 1, 1 },
            .{ q8_quantize_threads, 1, 1 },
            0,
            stream.handle,
            parameters[0..],
        );
        return;
    }
    assert(columns % (dense_int8.block_elements * q8_quantize_warps) == 0);
    try kernels.q8_quantize_rows_f32.launch(
        .{ gridRows(rows * (columns / dense_int8.block_elements), q8_quantize_warps), 1, 1 },
        .{ q8_quantize_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_q8_rows_mma_staged`: the BF16 arm's tile out of a `Q8_1` plane.
/// `launchGemvQ8RowsMmaStagedF32x`'s sibling, argument for argument, and
/// bit-identical to `launchGemvQ8RowsMma` on the same rows - including its
/// `dense_mma_variable` dispatch to `gemv_q8_rows_mma32_staged`.
pub fn launchGemvQ8RowsMmaStaged(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    plane_codes: *const cuda_context.DeviceBuffer,
    plane_scales: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    // The row-count contract is `launchGemvQ8RowsMmaStagedF32x`'s: the tile masks
    // a partial one and the shipped selector only reaches this at 64 or more.
    assert(rows > 0);
    assert(shape.n % q8_mma_rows == 0);
    assert(plane_codes.bytes >= q8PlaneCodesBytes(shape, rows));
    assert(plane_scales.bytes >= q8PlaneScaleBytes(shape, rows));
    checkQ8OutExtent(y, y_rows, y_row_stride, 0, shape, rows, .bf16);

    var weight_arg = weight.pointer;
    var scale_arg = block_scale.pointer;
    var plane_arg = plane_codes.pointer;
    var plane_scale_arg = plane_scales.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = 0;
    var y_rows_arg: u64 = if (y_rows) |table| table.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&plane_arg),
        @ptrCast(&plane_scale_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
    };
    assert(parameters.len == 11);

    // The fold-free arm, one branch ahead of the instruction-width selector for
    // the reason `launchGemvQ8RowsMmaStagedF32x` records: the layout, not the
    // width, is what this flag changes.
    if (dense_int8.foldfreeEnabled()) {
        try launchGemvQ8RowsFoldfreeBatched(
            kernels,
            stream,
            weight,
            block_scale,
            plane_codes,
            plane_scales,
            y,
            y_rows,
            y_row_stride,
            shape,
            rows,
        );
        return;
    }

    if (try denseMmaSetting() == .k32) {
        try launchGemvQ8RowsMma32Staged(
            kernels,
            stream,
            weight,
            block_scale,
            plane_codes,
            plane_scales,
            y,
            y_rows,
            y_row_stride,
            shape,
            rows,
        );
        return;
    }

    try q8Function(&kernels.q8_rows_mma_staged, &kernels.q8_rows_mma_staged_f16).launch(
        .{ gridRows(shape.n, q8_mma_rows), gridRows(rows, q8_mma_tokens), 1 },
        .{ q8_mma_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_q8_rows_foldfree_batched`: `launchGemvQ8RowsFoldfreeBatchedF32x`'s
/// sibling argument for argument, into BF16 products - the GDN projections' form.
fn launchGemvQ8RowsFoldfreeBatched(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    row_scale: *const cuda_context.DeviceBuffer,
    plane_codes: *const cuda_context.DeviceBuffer,
    plane_scales: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    assert(rows > 0);
    assert(shape.n % q8_mma_rows == 0);
    assert(shape.k % q8_mma_stage_k == 0);
    assert(@as(u64, shape.k) * 127 * 127 < 2_147_483_648);
    assert(plane_codes.bytes >= q8PlaneCodesBytes(shape, rows));
    assert(plane_scales.bytes >= q8PlaneScaleBytes(shape, rows));
    assert(weight.bytes >= @as(u64, shape.n) * shape.k);
    assert(row_scale.bytes >= @as(u64, shape.n) * dense_int8.scaleBytes());
    checkQ8OutExtent(y, y_rows, y_row_stride, 0, shape, rows, .bf16);

    var weight_arg = weight.pointer;
    var scale_arg = row_scale.pointer;
    var plane_arg = plane_codes.pointer;
    var plane_scale_arg = plane_scales.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = 0;
    var y_rows_arg: u64 = if (y_rows) |table| table.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&plane_arg),
        @ptrCast(&plane_scale_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
    };
    assert(parameters.len == 11);

    try q8Function(&kernels.q8_rows_foldfree_batched, &kernels.q8_rows_foldfree_batched_f16).launch(
        .{ gridRows(shape.n, q8_mma_rows), gridRows(rows, q8_mma_tokens), 1 },
        .{ q8_mma_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_q8_rows_mma32_batched`: the K-32 tile's BF16-product entry
/// point, `launchGemvQ8RowsMma32StagedF32x`'s sibling argument for argument.
///
/// The two wide launches and the two narrow ones are interchangeable in the
/// destination they write and differ only in the instruction's contracted width,
/// which is why the selector that reaches them (`INFERNO_DENSE_MMA=int8x32`) is a
/// speed switch and not a numerics arm.
pub fn launchGemvQ8RowsMma32Staged(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    plane_codes: *const cuda_context.DeviceBuffer,
    plane_scales: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    assert(rows >= q8_mma_tokens);
    assert(shape.n % q8_mma_rows == 0);
    assert(plane_codes.bytes >= q8PlaneCodesBytes(shape, rows));
    assert(plane_scales.bytes >= q8PlaneScaleBytes(shape, rows));
    checkQ8OutExtent(y, y_rows, y_row_stride, 0, shape, rows, .bf16);

    var weight_arg = weight.pointer;
    var scale_arg = block_scale.pointer;
    var plane_arg = plane_codes.pointer;
    var plane_scale_arg = plane_scales.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = 0;
    var y_rows_arg: u64 = if (y_rows) |table| table.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&plane_arg),
        @ptrCast(&plane_scale_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
    };
    assert(parameters.len == 11);

    try q8Function(&kernels.q8_rows_mma32_batched, &kernels.q8_rows_mma32_batched_f16).launch(
        .{ gridRows(shape.n, q8_mma_rows), gridRows(rows, q8_mma_tokens), 1 },
        .{ q8_mma_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_q8_rows_mma`: the same tile over **BF16** activations and into
/// BF16 products, i.e. `gemv_q8_rows_tiled`'s argument list and output words.
/// The activation is widened to f32, quantised to `Q8_1` and the product
/// written as the one BF16 rounding the FFMA tile writes.
pub fn launchGemvQ8RowsMma(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    block_scale: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    shape: Shape,
    rows: u32,
) kernel.KernelError!void {
    checkQ8RowsBuffers(weight, block_scale, x, shape, rows, q8_activation_bf16);
    assert(rows >= q8_mma_tokens);
    assert(shape.n % q8_mma_rows == 0);
    assert(shape.k % q8_mma_stage_k == 0);
    checkQ8OutExtent(y, y_rows, y_row_stride, 0, shape, rows, .bf16);
    if (x_rows) |table| assert(table.bytes >= @as(u64, rows) * 4);

    var weight_arg = weight.pointer;
    var scale_arg = block_scale.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = if (x_rows) |table| table.pointer else 0;
    var y_rows_arg: u64 = if (y_rows) |table| table.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
    };
    assert(parameters.len == 10);

    try q8Function(&kernels.q8_rows_mma, &kernels.q8_rows_mma_f16).launch(
        .{ gridRows(shape.n, q8_mma_rows), gridRows(rows, q8_mma_tokens), 1 },
        .{ q8_mma_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_bf16`: the router, the lm_head fallback and the tests.
pub fn launchGemvBf16(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    n: u32,
    k: u32,
) kernel.KernelError!void {
    assert(n > 0);
    assert(k > 0);
    assert(k % lanes_per_row == 0);

    assert(weight.bytes >= @as(u64, n) * k * bf16_bytes);
    assert(x.bytes >= @as(u64, k) * bf16_bytes);
    assert(y.bytes >= @as(u64, n) * bf16_bytes);
    assert(weight.pointer % vector_alignment == 0);
    assert(x.pointer % vector_alignment == 0);

    var weight_arg = weight.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(n);
    var k_arg: c_int = @intCast(k);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
    };
    assert(parameters.len == 5);

    try kernels.bf16.launch(
        .{ gridRows(n, rows_per_block), 1, 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_bf16_rows` (or its split grid): `m` bf16 activation rows
/// through one weight, each product written where `x_rows`/`y_rows` say (or
/// `y_row_stride` **elements** apart). One launch replaces the per-token
/// `gemv_bf16` launches the dense path used to issue for the same projection.
fn emitGemvBf16Rows(
    function: *const kernel.Function,
    block_rows: u32,
    threads: u32,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    n: u32,
    k: u32,
    rows: u32,
) kernel.KernelError!void {
    assert(n > 0);
    assert(k > 0);
    assert(k % lanes_per_row == 0);
    assert(rows > 0);
    assert(y_row_stride > 0);
    assert(block_rows > 0);
    assert(block_rows % (warp_threads / lanes_per_row) == 0);
    assert(threads == block_rows / (warp_threads / lanes_per_row) * warp_threads);

    assert(weight.bytes >= @as(u64, n) * k * bf16_bytes);
    assert(x.bytes >= @as(u64, rows) * k * bf16_bytes);
    assert(weight.pointer % vector_alignment == 0);
    assert(x.pointer % vector_alignment == 0);
    assert(y.pointer % vector_alignment == 0);
    if (x_rows) |table| assert(table.bytes >= @as(u64, rows) * 4);
    if (y_rows) |table| {
        assert(table.bytes >= @as(u64, rows) * 4);
        assert(y.bytes >= @as(u64, n) * bf16_bytes);
    } else {
        assert(y.bytes >= (@as(u64, rows - 1) * y_row_stride + n) * bf16_bytes);
    }

    var weight_arg = weight.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(n);
    var k_arg: c_int = @intCast(k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = if (x_rows) |table| table.pointer else 0;
    var y_rows_arg: u64 = if (y_rows) |table| table.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
    };
    assert(parameters.len == 9);

    try function.launch(
        .{ gridRows(n, block_rows), rows, 1 },
        .{ threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

pub fn launchGemvBf16Rows(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    n: u32,
    k: u32,
    rows: u32,
) kernel.KernelError!void {
    try emitGemvBf16Rows(
        &kernels.bf16_rows,
        rows_per_block,
        block_threads,
        stream,
        weight,
        x,
        x_rows,
        y,
        y_rows,
        y_row_stride,
        n,
        k,
        rows,
    );
}

/// Launches `gemv_bf16_rows_split`: the same product on the split grid,
/// `split_rows_per_block` output rows a block. A pure grid change - the
/// eight lanes that share a row and their ascending k order are untouched, so
/// every output word is the full-width launch's (the test `the split bf16 rows
/// grid is bit-identical to the full-width grid`).
pub fn launchGemvBf16RowsSplit(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    n: u32,
    k: u32,
    rows: u32,
) kernel.KernelError!void {
    try emitGemvBf16Rows(
        &kernels.bf16_rows_split,
        split_rows_per_block,
        split_block_threads,
        stream,
        weight,
        x,
        x_rows,
        y,
        y_rows,
        y_row_stride,
        n,
        k,
        rows,
    );
}

/// Launches `gemv_bf16_rows_f32`: the same batched product with the f32 output
/// the head's logits need, written `y_row_stride` elements apart from
/// `y_first`. The bf16 rounding is the single-row kernel's, so a row's bytes
/// match `gemv_bf16` followed by `moe_convert_f32`.
pub fn launchGemvBf16RowsF32(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    n: u32,
    k: u32,
    rows: u32,
) kernel.KernelError!void {
    assert(n > 0);
    assert(k > 0);
    assert(k % lanes_per_row == 0);
    assert(rows > 0);
    assert(y_row_stride >= y_first + n);

    assert(weight.bytes >= @as(u64, n) * k * bf16_bytes);
    assert(x.bytes >= @as(u64, rows) * k * bf16_bytes);
    assert(weight.pointer % vector_alignment == 0);
    assert(x.pointer % vector_alignment == 0);
    assert(y.pointer % vector_alignment == 0);
    if (x_rows) |table| assert(table.bytes >= @as(u64, rows) * 4);
    if (y_rows) |table| {
        assert(table.bytes >= @as(u64, rows) * 4);
        assert(y.bytes >= @as(u64, n) * f32_bytes);
    } else {
        assert(y.bytes >= (@as(u64, rows - 1) * y_row_stride + y_first + n) *
            f32_bytes);
    }

    var weight_arg = weight.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(n);
    var k_arg: c_int = @intCast(k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = if (x_rows) |table| table.pointer else 0;
    var y_rows_arg: u64 = if (y_rows) |table| table.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var first_arg: c_int = @intCast(y_first);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
        @ptrCast(&first_arg),
    };
    assert(parameters.len == 10);

    try kernels.bf16_rows_f32.launch(
        .{ gridRows(n, rows_per_block), rows, 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_bf16_rows_tiled`: `gemv_bf16_rows`'s product with the weight
/// fetch amortised over `tile_tokens` activation rows.
///
/// Same arguments, same output words: the tiled kernel keeps the eight-lane
/// split, the ascending unit order, `dot_bf16_8`'s eight `fmaf` calls and the
/// `reduce_row_group` butterfly, and only interleaves the passes' tokens. It is
/// chosen when `rows` fills a tile (`tile_tokens`), so the tile's padding can
/// never cost more arithmetic than the reuse saves; a one-row decode launch
/// keeps `gemv_bf16_rows`.
pub fn launchGemvBf16RowsTiled(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    n: u32,
    k: u32,
    rows: u32,
) kernel.KernelError!void {
    assert(n > 0);
    assert(k > 0);
    assert(k % lanes_per_row == 0);
    assert(rows > 0);
    assert(y_row_stride > 0);
    assert(weight.bytes >= @as(u64, n) * k * bf16_bytes);
    assert(x.bytes >= @as(u64, rows) * k * bf16_bytes);
    assert(weight.pointer % vector_alignment == 0);
    assert(x.pointer % vector_alignment == 0);
    assert(y.pointer % vector_alignment == 0);
    if (x_rows) |table| assert(table.bytes >= @as(u64, rows) * 4);
    if (y_rows) |table| {
        assert(table.bytes >= @as(u64, rows) * 4);
        assert(y.bytes >= @as(u64, n) * bf16_bytes);
    } else {
        assert(y.bytes >= (@as(u64, rows - 1) * y_row_stride + n) * bf16_bytes);
    }

    var weight_arg = weight.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(n);
    var k_arg: c_int = @intCast(k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = if (x_rows) |table| table.pointer else 0;
    var y_rows_arg: u64 = if (y_rows) |table| table.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
    };
    assert(parameters.len == 9);

    try kernels.bf16_rows_tiled.launch(
        .{ gridTokenPasses(rows), gridRows(n, rows_per_block), 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_bf16_rows_tiled_f32`: the head's f32 product tiled the same
/// way, written `y_row_stride` elements apart from `y_first`.
pub fn launchGemvBf16RowsF32Tiled(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    weight: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    x_rows: ?cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    y_rows: ?cuda_context.DeviceBuffer,
    y_row_stride: u32,
    y_first: u32,
    n: u32,
    k: u32,
    rows: u32,
) kernel.KernelError!void {
    assert(n > 0);
    assert(k > 0);
    assert(k % lanes_per_row == 0);
    assert(rows > 0);
    assert(y_row_stride >= y_first + n);
    assert(weight.bytes >= @as(u64, n) * k * bf16_bytes);
    assert(x.bytes >= @as(u64, rows) * k * bf16_bytes);
    assert(weight.pointer % vector_alignment == 0);
    assert(x.pointer % vector_alignment == 0);
    assert(y.pointer % vector_alignment == 0);
    if (x_rows) |table| assert(table.bytes >= @as(u64, rows) * 4);
    if (y_rows) |table| {
        assert(table.bytes >= @as(u64, rows) * 4);
        assert(y.bytes >= @as(u64, n) * f32_bytes);
    } else {
        assert(y.bytes >= (@as(u64, rows - 1) * y_row_stride + y_first + n) *
            f32_bytes);
    }

    var weight_arg = weight.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(n);
    var k_arg: c_int = @intCast(k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = if (x_rows) |table| table.pointer else 0;
    var y_rows_arg: u64 = if (y_rows) |table| table.pointer else 0;
    var stride_arg: c_int = @intCast(y_row_stride);
    var first_arg: c_int = @intCast(y_first);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
        @ptrCast(&first_arg),
    };
    assert(parameters.len == 10);

    try kernels.bf16_rows_tiled_f32.launch(
        .{ gridTokenPasses(rows), gridRows(n, rows_per_block), 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

/// Launches `gemv_stream_read` over `bytes` of `source`: the control run that
/// reports the read bandwidth this GPU delivers for that buffer.
fn launchStreamRead(
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    source: *const cuda_context.DeviceBuffer,
    sink: *const cuda_context.DeviceBuffer,
    bytes: u64,
) kernel.KernelError!void {
    assert(bytes > 0);
    assert(bytes % vector_alignment == 0);
    assert(source.bytes >= bytes);
    assert(sink.bytes >= @sizeOf(f32));

    var source_arg = source.pointer;
    var sink_arg = sink.pointer;
    var words_arg = bytes / vector_alignment;
    var parameters = [_]?*anyopaque{
        @ptrCast(&source_arg),
        @ptrCast(&sink_arg),
        @ptrCast(&words_arg),
    };
    assert(parameters.len == 3);

    try kernels.stream_read.launch(
        .{ control_blocks, 1, 1 },
        .{ block_threads, 1, 1 },
        0,
        stream.handle,
        parameters[0..],
    );
}

test {
    _ = @import("fp4_mma_probe.zig");
}

// ---------------------------------------------------------------------------
// Validation harness
// ---------------------------------------------------------------------------

/// Which kernel a timed launch runs.
const Family = enum { nvfp4, nvfp4_batch, fp8_blockwise, fp8_rows, bf16, stream_read };

/// Error against the oracle and speed against the measured HBM bandwidth, for
/// one kernel at one shape.
const Case = struct {
    family: Family,
    shape: Shape,
    batch: u32,
    /// Against the oracle rounded to BF16: both sides are BF16, so this is the
    /// like-for-like comparison the numeric rule asks for.
    dequantised: ErrorStats,
    /// Against the unrounded f32 oracle: shows the BF16 output floor, which is
    /// half a BF16 step of the largest output and not a kernel defect.
    unrounded: ErrorStats,
    /// Against the original fp32 weights, i.e. the quantisation error the test
    /// data itself carries. Informational.
    source: ErrorStats,
    ulp_error: f64,
    output_magnitude: f32,
    bandwidth_gbs: f64,
    control_gbs: f64,
    fraction_of_hbm: f64,
};

/// One kernel configuration, ready to launch against any copy of the weights.
const TimedLaunch = struct {
    kernels: *const Kernels,
    stream: *const cuda_context.Stream,
    family: Family,
    copies: []const cuda_context.DeviceBuffer,
    weights_bytes: u64,
    weight_scale_2: f32,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    sink: *const cuda_context.DeviceBuffer,
    shape: Shape,
    batch: u32,
    copy_offset: usize,

    fn launchCopy(timed: TimedLaunch, index: usize) !void {
        assert(timed.weights_bytes > 0);
        assert(timed.copy_offset < timed.copies.len);

        const copy = (timed.copy_offset + index) % timed.copies.len;
        assert(copy < timed.copies.len);
        assert(timed.copies[copy].bytes >= timed.weights_bytes);

        const weights = timed.copies[copy];
        switch (timed.family) {
            .nvfp4 => try launchGemvNvfp4(
                timed.kernels,
                timed.stream,
                &weights,
                &viewAfter(weights, timed.weights_bytes),
                timed.weight_scale_2,
                timed.x,
                timed.y,
                timed.shape.n,
                timed.shape.k,
            ),
            .nvfp4_batch => try launchGemvNvfp4Batch(
                timed.kernels,
                timed.stream,
                &weights,
                &viewAfter(weights, timed.weights_bytes),
                timed.weight_scale_2,
                timed.x,
                timed.y,
                timed.shape.n,
                timed.shape.k,
                timed.batch,
            ),
            .fp8_blockwise => try launchGemvFp8Blockwise(
                timed.kernels,
                timed.stream,
                &weights,
                &viewAfter(weights, timed.weights_bytes),
                timed.x,
                timed.y,
                timed.shape.n,
                timed.shape.k,
            ),
            .fp8_rows => try launchGemvFp8Rows(
                timed.kernels,
                timed.stream,
                &weights,
                &viewAfter(weights, timed.weights_bytes),
                timed.x,
                null,
                timed.y,
                null,
                1,
                timed.shape,
                timed.batch,
            ),
            .bf16 => try launchGemvBf16(
                timed.kernels,
                timed.stream,
                &weights,
                timed.x,
                timed.y,
                timed.shape.n,
                timed.shape.k,
            ),
            .stream_read => try launchStreamRead(
                timed.kernels,
                timed.stream,
                &weights,
                timed.sink,
                weights.bytes,
            ),
        }
    }
};

/// Everything one case needs on the host: the quantised matrix, the activation
/// rows, both references and the read-back buffer.
const HostCase = struct {
    allocator: std.mem.Allocator,
    family: Family,
    shape: Shape,
    batch: u32,
    blob: []u8,
    weights_bytes: u64,
    weight_scale_2: f32,
    activations: []f32,
    x_bf16: []u16,
    dequantised: []f32,
    source: []f32,
    measured: []u16,

    fn deinit(host: *HostCase) void {
        assert(host.blob.len > 0);
        assert(host.measured.len > 0);

        host.allocator.free(host.blob);
        host.allocator.free(host.activations);
        host.allocator.free(host.x_bf16);
        host.allocator.free(host.dequantised);
        host.allocator.free(host.source);
        host.allocator.free(host.measured);
    }
};

/// Driver context, stream and kernels, closed in reverse order.
const Harness = struct {
    context: cuda_context.Context,
    stream: cuda_context.Stream,
    kernels: Kernels,

    /// Skips the calling test when this host has no usable driver.
    fn open() !Harness {
        var devices: [cuda_driver.device_count_max]cuda_driver.Device = undefined;
        const count = cuda_driver.query_devices(devices[0..]) catch |err| switch (err) {
            error.driver_library_missing => return error.SkipZigTest,
            else => return err,
        };
        assert(count > 0);

        const context = try cuda_context.Context.retain(&devices[0]);
        errdefer context.release();
        try context.set_current();
        const stream = try cuda_context.Stream.create();
        const kernels = Kernels.load() catch |err| switch (err) {
            kernel.KernelError.driver_library_missing => return error.SkipZigTest,
            else => return err,
        };
        assert(kernels.module.handle != null);
        return .{ .context = context, .stream = stream, .kernels = kernels };
    }

    fn close(harness: *Harness) void {
        assert(harness.kernels.module.handle != null);
        assert(@intFromPtr(harness.stream.handle) != 0);

        harness.kernels.unload();
        harness.stream.destroy();
        harness.context.release();
    }
};

/// Rounds a byte count up to the allocation granularity.
fn allocBytes(needed: u64) u64 {
    assert(needed > 0);
    assert(allocation_granularity > 0);

    const rounded = std.mem.alignForward(u64, needed, allocation_granularity);
    assert(rounded >= needed);
    return rounded;
}

/// Allocates device memory and fills it from `bytes`.
fn upload(
    stream: *const cuda_context.Stream,
    bytes: []const u8,
) !cuda_context.DeviceBuffer {
    assert(bytes.len > 0);
    assert(bytes.len <= std.math.maxInt(u32));

    const length = allocBytes(bytes.len);
    const buffer = try cuda_context.DeviceBuffer.allocate(length);
    errdefer buffer.free();
    const staged = try cuda_context.PinnedHostBuffer.allocate(length);
    defer staged.free();

    @memcpy(staged.slice()[0..bytes.len], bytes);
    try stream.copy_h_to_d(&buffer, &staged, bytes.len);
    try stream.synchronize();
    assert(buffer.pointer % vector_alignment == 0);
    return buffer;
}

/// Copies `bytes` of `buffer` back into `destination`.
fn download(
    stream: *const cuda_context.Stream,
    buffer: *const cuda_context.DeviceBuffer,
    destination: []u8,
) !void {
    assert(destination.len > 0);
    assert(destination.len <= buffer.bytes);

    const length = allocBytes(destination.len);
    const staged = try cuda_context.PinnedHostBuffer.allocate(length);
    defer staged.free();

    try stream.copy_d_to_h(&staged, buffer, destination.len);
    try stream.synchronize();
    @memcpy(destination, staged.slice()[0..destination.len]);
    assert(destination.len > 0);
}

/// Median of `values`; the slice is sorted in place.
fn median(values: []u64) u64 {
    assert(values.len > 0);
    assert(values.len <= 64);

    std.mem.sort(u64, values, {}, std.sort.asc(u64));
    const middle = values.len / 2;
    assert(middle < values.len);
    return values[middle];
}

/// GB/s from bytes and nanoseconds.
fn gigabytesPerSecond(bytes: u64, nanoseconds: u64) f64 {
    assert(bytes > 0);
    assert(nanoseconds > 0);

    const seconds = @as(f64, @floatFromInt(nanoseconds)) * 1e-9;
    const rate = @as(f64, @floatFromInt(bytes)) / seconds / 1e9;
    assert(rate > 0.0);
    return rate;
}

/// Measured single-GPU HBM traffic, as `bench/hw-probe.json` states it (GiB/s,
/// counted as read plus write) and converted to the decimal GB/s this harness
/// reports. Both numbers are printed, so no result silently mixes the units.
const MeasuredHbm = struct {
    gib_per_second: f64,
    gigabytes_per_second: f64,
};

/// Parses `bench/hw-probe.json`, or null when the probe has not been run here
/// (the file is gitignored, so a clean checkout has none).
fn hardwareProbe() ?std.json.Parsed(std.json.Value) {
    assert(hardware_probe_paths.len > 0);
    assert(hardware_probe_bytes_max > 0);

    for (hardware_probe_paths) |path| {
        const file = std.fs.cwd().openFile(path, .{}) catch continue;
        defer file.close();

        const contents = file.readToEndAlloc(
            std.heap.page_allocator,
            hardware_probe_bytes_max,
        ) catch continue;
        defer std.heap.page_allocator.free(contents);

        const parsed = std.json.parseFromSlice(
            std.json.Value,
            std.heap.page_allocator,
            contents,
            .{},
        ) catch continue;
        assert(parsed.value != .null);
        return parsed;
    }
    return null;
}

/// Reads `bench/hw-probe.json`, or null when the probe has not been run there
/// (the file is gitignored).
fn measuredHbm() ?MeasuredHbm {
    assert(@sizeOf(f64) == 8);
    assert(measured_hbm_key.len > 0);

    const parsed = hardwareProbe() orelse return null;
    defer parsed.deinit();
    if (parsed.value == .object) {
        assert(parsed.value == .object);
    } else {
        return null;
    }

    const rates = parsed.value.object.get(measured_hbm_key) orelse return null;
    if (rates == .array and rates.array.items.len > 0) {
        assert(rates.array.items.len > 0);
    } else {
        return null;
    }
    const gib_per_second = rates.array.items[0].float;
    const gigabytes = gib_per_second * (1024.0 * 1024.0 * 1024.0) / 1e9;
    if (gigabytes > 1.0) {
        return .{
            .gib_per_second = gib_per_second,
            .gigabytes_per_second = gigabytes,
        };
    } else {
        return null;
    }
}

/// The first GPU's `l2_bytes` from `bench/hw-probe.json`, or null when the file
/// is absent or does not report one.
fn measuredL2Bytes() ?u64 {
    assert(measured_devices_key.len > 0);
    assert(measured_l2_key.len > 0);

    const parsed = hardwareProbe() orelse return null;
    defer parsed.deinit();
    if (parsed.value == .object) {
        assert(parsed.value == .object);
    } else {
        return null;
    }

    const devices = parsed.value.object.get(measured_devices_key) orelse
        return null;
    if (devices == .array and devices.array.items.len > 0) {
        assert(devices.array.items.len > 0);
    } else {
        return null;
    }

    const first = devices.array.items[0];
    if (first == .object) {
        assert(first == .object);
    } else {
        return null;
    }
    const reported = first.object.get(measured_l2_key) orelse return null;
    if (reported == .integer and reported.integer > 0) {
        assert(reported.integer > 0);
        return @intCast(reported.integer);
    } else {
        return null;
    }
}

/// L2 size the timing loop has to defeat: the probe's figure when there is one,
/// else `l2_bytes_default`. A timed read must miss L2 or the reported GB/s is
/// not HBM bandwidth.
fn l2Bytes() u64 {
    assert(l2_bytes_default > 0);
    assert(measured_l2_key.len > 0);

    const measured = measuredL2Bytes() orelse l2_bytes_default;
    assert(measured > 0);
    return measured;
}

/// Byte offset of the scale section inside a blob holding weights then scales.
fn weightsBytesFor(shape: Shape, family: Family) u64 {
    assert(shape.n > 0);
    assert(shape.k > 0);

    const bytes = switch (family) {
        .nvfp4, .nvfp4_batch => @as(u64, shape.n) * (shape.k / 2),
        .fp8_blockwise => @as(u64, shape.n) * shape.k,
        .fp8_rows => @as(u64, shape.n) * shape.k,
        .bf16 => shape.bf16Bytes(),
        .stream_read => @as(u64, shape.n) * (shape.k / 2),
    };
    assert(bytes > 0);
    return bytes;
}

/// Deterministic normal samples with `torch.randn` semantics: zero mean, unit
/// variance, scaled.
fn fillNormal(random: std.Random, values: []f32, scale: f32) void {
    assert(values.len > 0);
    assert(scale > 0.0);

    for (values) |*value| {
        const sample = random.floatNorm(f32) * scale;
        value.* = if (std.math.isFinite(sample)) sample else 0.0;
    }
}

/// Nearest E4M3 (FN) code to a non-negative `value`, saturating at the ends of
/// the format. Used only to pick a block scale the checkpoint format can store.
fn nearestE4m3Code(value: f32) u8 {
    assert(value >= 0.0);
    assert(value < 1e9);

    if (value <= 0.0) {
        return 0;
    } else {
        assert(value > 0.0);
    }
    // Below the smallest normal (2^-6) E4M3 steps in units of 2^-9, codes 1..7.
    const subnormal_step = std.math.scalbn(@as(f32, 1.0), -9);
    if (value < std.math.scalbn(@as(f32, 1.0), -6)) {
        const steps = @round(value / subnormal_step);
        const clamped = @min(@max(steps, 1.0), 7.0);
        assert(clamped >= 1.0);
        return @intFromFloat(clamped);
    } else {
        assert(value >= std.math.scalbn(@as(f32, 1.0), -6));
    }
    var exponent: i32 = @intFromFloat(@floor(std.math.log2(value)));
    if (exponent > 8) {
        return 0x7e; // 448, the largest E4M3 value
    } else {
        assert(exponent >= -6);
    }
    const step = std.math.scalbn(@as(f32, 1.0), exponent);
    var mantissa: i32 = @intFromFloat(@round((value / step - 1.0) * 8.0));
    if (mantissa >= 8) {
        exponent += 1;
        mantissa = 0;
    } else {
        assert(mantissa >= 0);
    }
    if (exponent > 8) {
        return 0x7e;
    } else {
        assert(exponent <= 8);
    }
    const code: u8 = @intCast((exponent + 7) << 3 | mantissa);
    return code;
}

/// Nearest E2M1 code (sign in bit 3) to `ratio`, using the magnitude grid of
/// `quant.fp4_values`.
fn nearestE2m1Code(ratio: f32) u8 {
    assert(ratio == ratio);
    assert(quant.fp4_values.len == 16);

    const magnitude = @abs(ratio);
    var best: u8 = 0;
    var best_error = std.math.floatMax(f32);
    for (0..8) |index| {
        const candidate = @abs(quant.fp4_values[index]);
        const error_value = @abs(magnitude - candidate);
        if (error_value < best_error) {
            best_error = error_value;
            best = @intCast(index);
        } else {
            continue;
        }
    }
    const sign: u8 = if (ratio < 0.0) 8 else 0;
    assert(best < 8);
    return best | sign;
}

/// Test-only NVFP4 quantiser: one block scale per 16 weights, taken from the
/// exact-power-of-two E4M3 codes, weights rounded to the nearest E2M1 value.
/// The production requantiser is a separate issue; this exists so the harness
/// has a realistic, non-uniform quantisation error to report.
fn quantiseNvfp4Row(
    weights: []const f32,
    packed_weights: []u8,
    scales: []u8,
    scale_2: f32,
) void {
    assert(weights.len % nvfp4_block_elems == 0);
    assert(packed_weights.len == weights.len / 2);
    assert(scales.len * nvfp4_block_elems == weights.len);

    for (scales, 0..) |*scale_out, block| {
        const block_weights = weights[block * nvfp4_block_elems ..][0..nvfp4_block_elems];
        var largest: f32 = 0.0;
        for (block_weights) |value| {
            largest = @max(largest, @abs(value));
        }
        const wanted = if (largest > 0.0) largest / 6.0 / scale_2 else 1.0;
        const scale_code = nearestE4m3Code(wanted);
        const step = quant.f8_e4m3_to_f32(@enumFromInt(scale_code));
        scale_out.* = scale_code;
        assert(step >= 0.0);

        for (block_weights, 0..) |value, index| {
            const code = nearestE2m1Code(value / (step * scale_2));
            const byte_index = block * (nvfp4_block_elems / 2) + index / 2;
            if (index % 2 == 0) {
                packed_weights[byte_index] = code;
            } else {
                packed_weights[byte_index] |= code << 4;
            }
        }
    }
}

/// Allocates a host case and fills its activation rows; the weights are left
/// zeroed for the family-specific preparation.
fn newHostCase(
    allocator: std.mem.Allocator,
    shape: Shape,
    batch: u32,
    family: Family,
    blob_len: u64,
    activation_random: std.Random,
) !HostCase {
    assert(shape.n > 0);
    assert(shape.k > 0);
    assert(batch > 0);

    const elements: usize = @as(usize, batch) * shape.n;
    var host: HostCase = .{
        .allocator = allocator,
        .family = family,
        .shape = shape,
        .batch = batch,
        .blob = try allocator.alloc(u8, @intCast(blob_len)),
        .weights_bytes = weightsBytesFor(shape, family),
        .weight_scale_2 = harness_weight_scale_2,
        .activations = try allocator.alloc(f32, @as(usize, batch) * shape.k),
        .x_bf16 = try allocator.alloc(u16, @as(usize, batch) * shape.k),
        .dequantised = try allocator.alloc(f32, elements),
        .source = try allocator.alloc(f32, elements),
        .measured = try allocator.alloc(u16, elements),
    };
    errdefer host.deinit();
    @memset(host.blob, 0);

    fillNormal(activation_random, host.activations, activation_scale);
    // The kernels read BF16 activations, so the oracle must see exactly the
    // values the hardware does: round here, once.
    for (host.x_bf16, host.activations) |*bits, *value| {
        bits.* = quant.f32_to_bf16(value.*);
        value.* = quant.bf16_to_f32(bits.*);
    }
    assert(host.blob.len == blob_len);
    return host;
}

/// Runs the fp32 oracle for one output row against both references.
fn oracleRow(
    host: *HostCase,
    row: usize,
    original: []const f32,
    dequantised: []const f32,
) void {
    assert(row < host.shape.n);
    assert(original.len == host.shape.k);
    assert(dequantised.len == host.shape.k);

    for (0..host.batch) |index| {
        const activation = host.activations[index * host.shape.k ..][0..host.shape.k];
        const shape: ops.MatmulShape = .{
            .rows = 1,
            .in_features = host.shape.k,
            .out_features = 1,
        };
        ops.matmul(
            activation,
            original,
            host.source[index * host.shape.n + row ..][0..1],
            shape,
        );
        ops.matmul(
            activation,
            dequantised,
            host.dequantised[index * host.shape.n + row ..][0..1],
            shape,
        );
    }
}

/// Prepares an NVFP4 case: quantise normally distributed weights, then build the
/// oracle from the dequantised row and from the original f32 row.
fn prepareNvfp4(
    allocator: std.mem.Allocator,
    shape: Shape,
    batch: u32,
    weights_random: std.Random,
    activation_random: std.Random,
) !HostCase {
    assert(shape.k % nvfp4_block_elems == 0);
    assert(batch > 0);
    assert(batch <= max_decode_batch);

    const family: Family = if (batch == 1) .nvfp4 else .nvfp4_batch;
    var host = try newHostCase(
        allocator,
        shape,
        batch,
        family,
        shape.nvfp4Bytes(),
        activation_random,
    );
    errdefer host.deinit();

    const original = try allocator.alloc(f32, shape.k);
    defer allocator.free(original);
    const dequantised = try allocator.alloc(f32, shape.k);
    defer allocator.free(dequantised);

    for (0..shape.n) |row| {
        fillNormal(weights_random, original, weight_scale);
        const packed_row = host.blob[row * (shape.k / 2) ..][0 .. shape.k / 2];
        const scale_offset = host.weights_bytes + row * (shape.k / nvfp4_block_elems);
        const scales = host.blob[scale_offset..][0 .. shape.k / nvfp4_block_elems];
        quantiseNvfp4Row(original, packed_row, scales, host.weight_scale_2);
        quant.dequant_nvfp4_row(
            packed_row,
            @ptrCast(scales),
            host.weight_scale_2,
            dequantised,
        );
        oracleRow(&host, row, original, dequantised);
    }
    assert(host.blob.len == shape.nvfp4Bytes());
    return host;
}

/// Prepares an FP8 blockwise case. Random valid E4M3 bytes and exact-power-of-
/// two BF16 tile scales; the reference is the exact dequantised matrix, because
/// the FP8 checkpoint weights *are* the quantised values.
fn prepareFp8(
    allocator: std.mem.Allocator,
    shape: Shape,
    weights_random: std.Random,
    activation_random: std.Random,
) !HostCase {
    assert(shape.n > 0);
    assert(shape.k % nvfp4_block_elems == 0);

    var host = try newHostCase(
        allocator,
        shape,
        single_row_batch,
        .fp8_blockwise,
        shape.fp8Bytes(),
        activation_random,
    );
    errdefer host.deinit();

    const scale_cols = (shape.k + fp8_scale_tile - 1) / fp8_scale_tile;
    const scale_rows = (shape.n + fp8_scale_tile - 1) / fp8_scale_tile;
    const scale_bytes = host.blob[host.weights_bytes..][0 .. scale_rows * scale_cols * 2];
    const scales = std.mem.bytesAsSlice(u16, scale_bytes);
    for (scales) |*scale| {
        const step = weights_random.intRangeAtMost(u8, 0, 2);
        const exponent = fp8_scale_inv_exponent_min + @as(i32, step);
        assert(exponent <= fp8_scale_inv_exponent_max);
        scale.* = @intCast((exponent + 127) << 7);
    }
    for (host.blob[0..host.weights_bytes]) |*byte| {
        const exponent = weights_random.intRangeAtMost(u8, 0, 14);
        const mantissa = weights_random.intRangeAtMost(u8, 0, 7);
        const sign: u8 = if (weights_random.boolean()) 0x80 else 0x00;
        byte.* = sign | (exponent << 3) | mantissa;
    }

    const dequantised = try allocator.alloc(f32, shape.k);
    defer allocator.free(dequantised);
    for (0..shape.n) |row| {
        const row_weights = host.blob[row * shape.k ..][0..shape.k];
        const row_scales = scales[(row / fp8_scale_tile) * scale_cols ..][0..scale_cols];
        for (row_weights, 0..) |byte, column| {
            const scale = quant.bf16_to_f32(row_scales[column / fp8_scale_tile]);
            dequantised[column] = quant.f8_e4m3_to_f32(@enumFromInt(byte)) * scale;
        }
        oracleRow(&host, row, dequantised, dequantised);
    }
    assert(host.blob.len == shape.fp8Bytes());
    return host;
}

/// One packed w8a16 blob's own error against the two bounds that apply to it,
/// measured on every converted element.
const Fp8RowError = struct {
    /// Largest `|code * scale - w|` over the matrix.
    worst_absolute: f32 = 0.0,
    /// That element's own bound, `2^-4 * max(|w|, 2^-6 * scale)`.
    worst_bound: f32 = 0.0,
    /// Largest `worst_absolute / worst_bound`, i.e. the number the gate reads.
    worst_ratio: f64 = 0.0,
    /// Root-mean-square of each element's error relative to its own magnitude.
    rms_relative: f64 = 0.0,
    elements: u64 = 0,

    fn add(self: *Fp8RowError, source: f32, restored: f32, scale: f32) void {
        assert(std.math.isFinite(source));
        assert(scale > 0.0);

        const deviation = @abs(restored - source);
        const bound = dense_fp8.elementBound(source, scale);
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

    fn finish(self: *Fp8RowError) void {
        assert(self.elements > 0);
        assert(self.rms_relative >= 0.0);

        self.rms_relative = @sqrt(self.rms_relative / @as(f64, @floatFromInt(
            self.elements,
        )));
    }
};

/// A prepared w8a16 case and the conversion error its bytes carry.
const PreparedFp8Rows = struct {
    host: HostCase,
    /// What the conversion did to this matrix, per element.
    conversion: Fp8RowError,
};

/// Prepares a w8a16 case the way the load path builds one: BF16 weights out of
/// the checkpoint, quantised by `weights/dense_fp8.zig` itself - the very code
/// Part 1 ships - so the bytes the kernel reads are the bytes the load would
/// have written, and the reference it is judged against is that conversion's own
/// dequantisation rather than a second quantiser.
///
/// Returns the conversion's measured error so the caller can print it beside the
/// bound it is held to: a `Fp8RowError` is not a tolerance anyone chose, it is
/// E4M3's 3 mantissa bits, which is why `dense_fp8.elementBound` is the function
/// that produces it and no literal here is `1e-6`.
fn prepareFp8Rows(
    allocator: std.mem.Allocator,
    shape: Shape,
    weights_random: std.Random,
    activation_random: std.Random,
) !PreparedFp8Rows {
    assert(shape.n > 0);
    assert(shape.k % fp8_row_elems == 0);

    var host = try newHostCase(
        allocator,
        shape,
        single_row_batch,
        .fp8_rows,
        shape.fp8RowsBytes(),
        activation_random,
    );
    errdefer host.deinit();

    const elements: usize = @as(usize, shape.n) * shape.k;
    const original = try allocator.alloc(f32, elements);
    defer allocator.free(original);
    const source_bytes = try allocator.alloc(u8, elements * bf16_bytes);
    defer allocator.free(source_bytes);
    fillNormal(weights_random, original, weight_scale);
    const source_bits = std.mem.bytesAsSlice(u16, source_bytes);
    // The checkpoint's own dtype is the input to the conversion, so the
    // "source" reference is the BF16 matrix, not the f32 samples behind it.
    for (original, source_bits) |*sample, *bits| {
        bits.* = quant.f32_to_bf16(sample.*);
        sample.* = quant.bf16_to_f32(bits.*);
    }

    var converted = dense_fp8.Converted{};
    try dense_fp8.quantise(allocator, source_bytes, shape.n, shape.k, &converted);
    defer converted.deinit(allocator);
    @memcpy(host.blob[0..converted.weights.len], std.mem.sliceAsBytes(converted.weights));
    const scale_bytes = std.mem.sliceAsBytes(converted.scales);
    @memcpy(host.blob[converted.weights.len..][0..scale_bytes.len], scale_bytes);
    assert(host.blob.len == shape.fp8RowsBytes());

    var conversion = Fp8RowError{};
    const dequantised = try allocator.alloc(f32, shape.k);
    defer allocator.free(dequantised);
    for (0..shape.n) |row| {
        const scale = converted.scales[row];
        for (0..shape.k) |column| {
            const index = row * @as(usize, shape.k) + column;
            const restored = quant.f8_e4m3_to_f32(converted.weights[index]) * scale;
            dequantised[column] = restored;
            conversion.add(original[index], restored, scale);
        }
        const row_source = original[row * @as(usize, shape.k) ..][0..shape.k];
        oracleRow(&host, row, row_source, dequantised);
    }
    conversion.finish();
    assert(host.blob.len == shape.fp8RowsBytes());
    return .{ .host = host, .conversion = conversion };
}

/// Batch used by the non-NVFP4 families, which only need the single-row path.
const single_row_batch: u32 = 1;

/// Exponents of the FP8 blockwise inverse scales the harness uses. A 128x128
/// tile of N(0, 0.05) weights peaks near 0.15, and the tile scale is
/// `amax / 448`, i.e. ~3.3e-4: these powers of two put the dequantised test
/// weights at model magnitude instead of across the whole E4M3 range, which
/// keeps the comparison a production-magnitude one.
const fp8_scale_inv_exponent_min: i32 = -13;
const fp8_scale_inv_exponent_max: i32 = -11;

/// Prepares a BF16 case: the weights are BF16 already, so the reference is the
/// exact BF16 matrix and both errors are zero by construction.
fn prepareBf16(
    allocator: std.mem.Allocator,
    shape: Shape,
    weights_random: std.Random,
    activation_random: std.Random,
) !HostCase {
    assert(shape.n > 0);
    assert(shape.k % lanes_per_row == 0);

    var host = try newHostCase(
        allocator,
        shape,
        single_row_batch,
        .bf16,
        shape.bf16Bytes(),
        activation_random,
    );
    errdefer host.deinit();

    const bits = std.mem.bytesAsSlice(u16, host.blob);
    const dequantised = try allocator.alloc(f32, shape.k);
    defer allocator.free(dequantised);
    const original = try allocator.alloc(f32, shape.k);
    defer allocator.free(original);
    for (0..shape.n) |row| {
        const row_bits = bits[row * shape.k ..][0..shape.k];
        fillNormal(weights_random, original, weight_scale);
        for (row_bits, original) |*value, sample| {
            value.* = quant.f32_to_bf16(sample);
        }
        for (row_bits, dequantised) |value, *decoded| {
            decoded.* = quant.bf16_to_f32(value);
        }
        oracleRow(&host, row, dequantised, dequantised);
    }
    assert(host.blob.len == shape.bf16Bytes());
    return host;
}

/// One comparison: the absolute error, the magnitude it is measured against,
/// and their ratio. The absolute pair travels with the ratio because a small
/// reference magnitude inflates the ratio under cancellation, so a scaled figure
/// on its own is not evidence.
const ErrorStats = struct {
    /// Largest |measured - reference| over the compared elements.
    absolute: f32,
    /// Largest |reference|, the divisor of `ratio`.
    magnitude: f32,
    /// `absolute / magnitude`, or 0 when the reference is all zeros.
    ratio: f64,
};

/// Compares the measured BF16 output against `reference`.
fn errorStats(measured: []const u16, reference: []const f32) ErrorStats {
    assert(measured.len == reference.len);
    assert(measured.len > 0);

    var magnitude: f32 = 0.0;
    var absolute: f32 = 0.0;
    for (measured, reference) |bits, expected| {
        const value = quant.bf16_to_f32(bits);
        magnitude = @max(magnitude, @abs(expected));
        absolute = @max(absolute, @abs(value - expected));
    }
    assert(absolute >= 0.0);
    const ratio = if (magnitude > 0.0)
        @as(f64, absolute) / @as(f64, magnitude)
    else
        0.0;
    assert(ratio >= 0.0);
    return .{ .absolute = absolute, .magnitude = magnitude, .ratio = ratio };
}

/// Largest |measured|, i.e. the output magnitude the comparison is judged at.
fn outputMagnitude(measured: []const u16) f32 {
    assert(measured.len > 0);
    assert(measured.len <= 1 << 24);

    var largest: f32 = 0.0;
    for (measured) |bits| {
        largest = @max(largest, @abs(quant.bf16_to_f32(bits)));
    }
    assert(largest >= 0.0);
    return largest;
}

/// One BF16 step at the magnitude of `reference`.
fn bf16Step(reference: f32) f32 {
    assert(reference == reference);
    assert(@abs(reference) < std.math.floatMax(f32));

    const bits = quant.f32_to_bf16(reference);
    const exponent: i32 = @intCast((bits >> 7) & 0xff);
    const step = if (exponent == 0)
        std.math.scalbn(@as(f32, 1.0), bf16_subnormal_exponent)
    else
        std.math.scalbn(@as(f32, 1.0), exponent - 134);
    assert(step > 0.0);
    return step;
}

/// Exponent of one BF16 subnormal step (2^-133).
const bf16_subnormal_exponent: i32 = -133;

/// Largest error between the measured output and the f32 oracle, in BF16 steps
/// of the largest output. This is the tightest check the BF16 output format
/// allows: half a step means every element is the correctly rounded value of the
/// f32 oracle, whatever the cancellation inside the dot product.
fn ulpError(measured: []const u16, reference: []const f32) f64 {
    assert(measured.len == reference.len);
    assert(measured.len > 0);

    var largest: f32 = 0.0;
    for (reference) |expected| {
        largest = @max(largest, @abs(expected));
    }
    if (largest == 0.0) {
        return 0.0;
    } else {
        assert(largest > 0.0);
    }
    const step = bf16Step(largest);
    var worst: f64 = 0.0;
    for (measured, reference) |bits, expected| {
        const value = quant.bf16_to_f32(bits);
        worst = @max(worst, @as(f64, @abs(value - expected)) / @as(f64, step));
    }
    assert(worst >= 0.0);
    return worst;
}

/// Reports one case and enforces the acceptance thresholds.
fn reportCase(case: Case) !void {
    assert(case.shape.n > 0);
    assert(case.batch > 0);

    std.debug.print(
        "  {s:<14} n={d:<6} k={d:<5} m={d:<2} {d:7.1} GB/s " ++
            "({d:5.1}% of HBM, control {d:7.1} GB/s)\n" ++
            "    |y|max={e:.3} |dequantised: abs={e:.3} rel={e:.3}" ++
            " (mag {e:.3}) |f32 oracle: abs={e:.3} rel={e:.3}" ++
            " (mag {e:.3}) |source: abs={e:.3} rel={e:.3}" ++
            " (mag {e:.3}) |bf16 steps={d:.3}\n",
        .{
            @tagName(case.family),
            case.shape.n,
            case.shape.k,
            case.batch,
            case.bandwidth_gbs,
            case.fraction_of_hbm * 100.0,
            case.control_gbs,
            case.output_magnitude,
            case.dequantised.absolute,
            case.dequantised.ratio,
            case.dequantised.magnitude,
            case.unrounded.absolute,
            case.unrounded.ratio,
            case.unrounded.magnitude,
            case.source.absolute,
            case.source.ratio,
            case.source.magnitude,
            case.ulp_error,
        },
    );
    // The I-06a ladder. Tier 1/2: a correct kernel is within half a BF16 step
    // of the f32 oracle on its own operands (`ulp_error`), and within one step
    // of that oracle rounded to the output format. Tier 3 (`case.source`, the
    // error against the original fp32 weights) is printed and never asserted:
    // per-16 E2M1 on Gaussian weights cannot beat ~8-10 %, so a bound there
    // would grade the test quantiser, not the kernel.
    try std.testing.expect(case.ulp_error <= ulp_error_max);
    try std.testing.expect(case.dequantised.ratio <= dequantised_ratio_max);
    try std.testing.expect(case.output_magnitude > 0.0);
    try std.testing.expect(case.bandwidth_gbs > 0.0);
    try std.testing.expect(case.control_gbs > 0.0);
}

/// Copies of one weight matrix: enough to defeat the L2 of `bytes_per_copy`'s
/// shape, within budget.
fn timingCopyCount(bytes_per_copy: u64, l2: u64) usize {
    assert(bytes_per_copy > 0);
    assert(l2 > 0);

    const target = 4 * l2;
    if (bytes_per_copy >= target) {
        return 1;
    } else {
        const wanted = target / bytes_per_copy + 1;
        const count = @min(wanted, timing_copies);
        const copies_bytes = count * bytes_per_copy;
        if (copies_bytes > timing_copies_bytes_max) {
            return 1;
        } else {
            return @intCast(count);
        }
    }
}

/// Median nanoseconds of `timing_samples` launches, cycling the copies.
fn timeMedian(launch: TimedLaunch) !u64 {
    assert(launch.copies.len > 0);
    assert(timing_samples > 1);

    // Warm up: loads the cubin, faults the buffers in and fills L2 once.
    try launch.launchCopy(0);
    try launch.stream.synchronize();

    var samples: [timing_samples]u64 = undefined;
    for (&samples, 0..) |*sample, index| {
        const start = try cuda_context.Event.create();
        defer start.destroy();
        const end = try cuda_context.Event.create();
        defer end.destroy();

        try start.record(launch.stream);
        try launch.launchCopy((index + 1) % launch.copies.len);
        try end.record(launch.stream);
        try end.synchronize();
        sample.* = try cuda_context.Event.elapsed_nanoseconds(&start, &end);
    }
    return median(samples[0..]);
}

/// Uploads the weight blob once, then clones it into the remaining copies so
/// every timed launch reads a cold, identical matrix.
fn uploadCopies(
    stream: *const cuda_context.Stream,
    blob: []const u8,
    copies: []cuda_context.DeviceBuffer,
) !void {
    assert(blob.len > 0);
    assert(copies.len > 0);

    for (copies) |*copy| {
        copy.* = try upload(stream, blob);
    }
    try stream.synchronize();
    assert(copies[0].bytes >= blob.len);
}

/// Runs one case end to end: launch, verify against the oracle, then time the
/// kernel and the control run on the same bytes.
fn runCase(harness: *Harness, host: *HostCase, hbm: ?MeasuredHbm) !Case {
    assert(host.blob.len > 0);
    assert(host.shape.n > 0);

    var copies: [timing_copies]cuda_context.DeviceBuffer = undefined;
    const copy_count = timingCopyCount(allocBytes(host.blob.len), l2Bytes());
    try uploadCopies(&harness.stream, host.blob, copies[0..copy_count]);
    defer for (copies[0..copy_count]) |*copy| copy.free();

    const x = try upload(&harness.stream, std.mem.sliceAsBytes(host.x_bf16));
    defer x.free();
    const y_bytes = @as(u64, host.batch) * host.shape.n * bf16_bytes;
    const y = try cuda_context.DeviceBuffer.allocate(allocBytes(y_bytes));
    defer y.free();
    const sink = try cuda_context.DeviceBuffer.allocate(allocation_granularity);
    defer sink.free();

    var launch: TimedLaunch = .{
        .kernels = &harness.kernels,
        .stream = &harness.stream,
        .family = host.family,
        .copies = copies[0..copy_count],
        .weights_bytes = host.weights_bytes,
        .weight_scale_2 = host.weight_scale_2,
        .x = &x,
        .y = &y,
        .sink = &sink,
        .shape = host.shape,
        .batch = host.batch,
        .copy_offset = 0,
    };
    try launch.launchCopy(0);
    try harness.stream.synchronize();
    try download(&harness.stream, &y, std.mem.sliceAsBytes(host.measured));

    var result = try compareOutputs(host);
    const nanoseconds = try timeMedian(launch);
    // The control reads a disjoint half of the pool, so it cannot be served from
    // the lines the kernel run above just pulled into L2.
    launch.family = .stream_read;
    launch.copy_offset = copy_count / 2;
    const control_nanoseconds = try timeMedian(launch);

    result.bandwidth_gbs = gigabytesPerSecond(host.blob.len, nanoseconds);
    result.control_gbs = gigabytesPerSecond(host.blob.len, control_nanoseconds);
    result.fraction_of_hbm = if (hbm) |measured|
        result.bandwidth_gbs / measured.gigabytes_per_second
    else
        0.0;
    assert(result.bandwidth_gbs > 0.0);
    return result;
}

/// Compares the downloaded output against the oracle and the original weights.
fn compareOutputs(host: *const HostCase) !Case {
    assert(host.measured.len > 0);
    assert(host.dequantised.len == host.measured.len);

    // The output format is BF16, so the reference the kernel can reproduce is
    // the oracle rounded to BF16; the unrounded oracle is reported as well.
    const rounded = try host.allocator.alloc(f32, host.dequantised.len);
    defer host.allocator.free(rounded);
    for (rounded, host.dequantised) |*value, original| {
        value.* = quant.bf16_to_f32(quant.f32_to_bf16(original));
    }

    const result: Case = .{
        .family = host.family,
        .shape = host.shape,
        .batch = host.batch,
        .dequantised = errorStats(host.measured, rounded),
        .unrounded = errorStats(host.measured, host.dequantised),
        .source = errorStats(host.measured, host.source),
        .ulp_error = ulpError(host.measured, host.dequantised),
        .output_magnitude = outputMagnitude(host.measured),
        .bandwidth_gbs = 0.0,
        .control_gbs = 0.0,
        .fraction_of_hbm = 0.0,
    };
    assert(result.ulp_error >= 0.0);
    return result;
}

/// Prints the head of the output and checks it is not degenerate.
fn checkNonVacuity(host: *const HostCase) !void {
    assert(host.measured.len > 0);
    assert(host.measured.len == host.batch * host.shape.n);

    var negatives: usize = 0;
    var positives: usize = 0;
    for (host.measured) |bits| {
        const value = quant.bf16_to_f32(bits);
        if (value < 0.0) {
            negatives += 1;
        } else if (value > 0.0) {
            positives += 1;
        } else {
            continue;
        }
    }
    std.debug.print("    y[0..4] =", .{});
    for (host.measured[0..4]) |bits| {
        std.debug.print(" {d:.5}", .{quant.bf16_to_f32(bits)});
    }
    std.debug.print("   (negative {d}, positive {d})\n", .{ negatives, positives });
    try std.testing.expect(negatives > 0);
    try std.testing.expect(positives > 0);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

// The launch wrappers must reject nothing the model needs: these byte counts
// are the checkpoint layouts the kernels assume.
test "shape byte counts follow the checkpoint layouts" {
    const shape: Shape = .{ .n = 12, .k = 2560 };
    try std.testing.expectEqual(@as(u64, 12 * (1280 + 160)), shape.nvfp4Bytes());
    try std.testing.expectEqual(@as(u64, 12 * 2560 + 20 * 2), shape.fp8Bytes());
    try std.testing.expectEqual(@as(u64, 12 * 2560 * 2), shape.bf16Bytes());
    try std.testing.expectEqual(@as(u32, 1), gridRows(rows_per_block, rows_per_block));
    try std.testing.expectEqual(
        @as(u32, 2),
        gridRows(rows_per_block + 1, rows_per_block),
    );
    // The split covers a quarter of the rows per block (`gemv_split_warps` = 2
    // warps x `gemv_rows_per_warp` = 4), so an expert's 640-row gate is 80
    // blocks instead of 20 - the whole point of the split - and a row count
    // that is not a whole number of blocks still covers every row once.
    try std.testing.expectEqual(@as(u32, 8), split_rows_per_block);
    try std.testing.expectEqual(
        @as(u32, 80),
        gridRows(640, split_rows_per_block),
    );
    try std.testing.expectEqual(
        @as(u32, 2),
        gridRows(10, split_rows_per_block),
    );
}

test "nvfp4 decode gemv matches the fp32 oracle at the real model shapes" {
    var harness = try Harness.open();
    defer harness.close();

    const hbm = measuredHbm();
    if (hbm) |measured| {
        std.debug.print(
            "measured single-GPU HBM, read+write: {d:.2} GiB/s = " ++
                "{d:.1} GB/s (bench/hw-probe.json)\n",
            .{ measured.gib_per_second, measured.gigabytes_per_second },
        );
    } else {
        std.debug.print(
            "bench/hw-probe.json absent: reporting GB/s without grading it\n",
            .{},
        );
    }
    // The timing loop must cycle enough copies of a weight matrix to miss L2;
    // state the figure it used, and where it came from, so the assumption is
    // never silent.
    if (measuredL2Bytes()) |measured| {
        std.debug.print(
            "timing loop defeats the probe's L2: {d} MiB\n",
            .{measured >> 20},
        );
    } else {
        std.debug.print(
            "timing loop defeats {d} MiB of L2 (machine-specific default: " ++
                "no bench/hw-probe.json)\n",
            .{l2_bytes_default >> 20},
        );
    }

    const allocator = std.testing.allocator;
    var weights_random = std.Random.DefaultPrng.init(0x006a_0001);
    var activation_random = std.Random.DefaultPrng.init(0x006a_0002);
    // Only index 0 is GRADED below; every other shape merely reports throughput. So the full
    // list is a measurement, not an assertion: lm_head's 248320x2560 alone costs ~21 s of fp32
    // oracle (2.5 GB of host comparison) for a line nobody gates on.
    // Default: the acceptance shape plus the partial-block case. INFERNO_BENCH=1 sweeps all.
    const all_shapes = [_]Shape{
        .{ .n = 10240, .k = 2560 }, // dense projection, the acceptance shape
        .{ .n = 6144, .k = 2560 }, // gate/up of an expert group
        .{ .n = 12288, .k = 2560 }, // wide gate/up
        .{ .n = 2560, .k = 6144 }, // down projection
        .{ .n = 248320, .k = 2560 }, // lm_head, the largest matrix
        .{ .n = 40, .k = 2560 }, // n % 8 == 0 but not % 32: partial last block
    };
    const default_shapes = [_]Shape{ all_shapes[0], all_shapes[5] };
    const shapes: []const Shape = if (benchMode()) &all_shapes else &default_shapes;

    var acceptance_fraction: f64 = 0.0;
    var acceptance_error: f64 = std.math.floatMax(f64);
    for (shapes, 0..) |shape, index| {
        var host = try prepareNvfp4(
            allocator,
            shape,
            1,
            weights_random.random(),
            activation_random.random(),
        );
        defer host.deinit();
        const result = try runCase(&harness, &host, hbm);
        try reportCase(result);
        try checkNonVacuity(&host);
        if (index == 0) {
            acceptance_fraction = result.fraction_of_hbm;
            acceptance_error = result.dequantised.ratio;
        } else {
            continue;
        }
    }

    // Spec gates at the acceptance shape, [10240, 2560]: the dequantisation
    // must be exact to 2e-3 of the reference, and the hot path must reach 55%
    // of this GPU's measured HBM bandwidth.
    try std.testing.expect(acceptance_error <= dequantised_error_max);
    // Spec gate: an ungraded bandwidth gate must never read as a passed one, so
    // the fall-through is a visible SKIP line.
    if (hbm != null) {
        try std.testing.expect(acceptance_fraction >= 0.55);
    } else {
        std.debug.print(
            "SKIP: bandwidth gate not graded (no bench/hw-probe.json)\n",
            .{},
        );
    }
}

test "batched nvfp4 gemv reads the weights once for the whole batch" {
    var harness = try Harness.open();
    defer harness.close();

    const hbm = measuredHbm();
    const allocator = std.testing.allocator;
    var weights_random = std.Random.DefaultPrng.init(0x006a_0003);
    var activation_random = std.Random.DefaultPrng.init(0x006a_0004);
    const cases = [_]struct { shape: Shape, batch: u32 }{
        .{ .shape = .{ .n = 640, .k = 2560 }, .batch = 3 }, // partial-batch clamp
        .{ .shape = .{ .n = 640, .k = 2560 }, .batch = 16 },
        .{ .shape = .{ .n = 10240, .k = 2560 }, .batch = 8 }, // production size
    };

    for (cases) |case| {
        var host = try prepareNvfp4(
            allocator,
            case.shape,
            case.batch,
            weights_random.random(),
            activation_random.random(),
        );
        defer host.deinit();
        try reportCase(try runCase(&harness, &host, hbm));
    }
}

test "nvfp4 gemv handles k % 32 == 16 through the 8-byte load path" {
    var harness = try Harness.open();
    defer harness.close();

    const allocator = std.testing.allocator;
    var weights_random = std.Random.DefaultPrng.init(0x006a_0005);
    var activation_random = std.Random.DefaultPrng.init(0x006a_0006);
    var host = try prepareNvfp4(
        allocator,
        .{ .n = 64, .k = 272 },
        1,
        weights_random.random(),
        activation_random.random(),
    );
    defer host.deinit();
    try reportCase(try runCase(&harness, &host, measuredHbm()));
}

test "fp8 blockwise decode gemv matches the fp32 oracle" {
    var harness = try Harness.open();
    defer harness.close();

    const hbm = measuredHbm();
    const allocator = std.testing.allocator;
    var weights_random = std.Random.DefaultPrng.init(0x006a_0007);
    var activation_random = std.Random.DefaultPrng.init(0x006a_0008);
    const shapes = [_]Shape{
        .{ .n = 10240, .k = 2560 },
        .{ .n = 2560, .k = 6144 },
    };

    for (shapes) |shape| {
        var host = try prepareFp8(
            allocator,
            shape,
            weights_random.random(),
            activation_random.random(),
        );
        defer host.deinit();
        try reportCase(try runCase(&harness, &host, hbm));
    }
}

/// The bound the converted dense path is held to, and where it comes from.
///
/// E4M3 carries **3 mantissa bits**, so inside one binade the grid has 8 steps
/// and the step at the bottom of a binade is `2^-3` of the value. Nearest
/// rounding moves a value by at most half a step, i.e. `<= 2^-4 |w|` per element
/// (`dense_fp8.rounding_relative`, which `elementBound` applies together with the
/// `2^-6`-of-scale floor below it). Nothing here is a tolerance someone picked:
/// `2^-4` is the grid, and the RMS is the same grid's `step / sqrt(12)`.
///
/// The element-wise RMS of that error, relative to the value, is `2^-3/sqrt(12)`
/// at a binade's bottom (3.61 %) down to `2^-4/sqrt(12)` at its top (1.80 %); a
/// Gaussian weight matrix spreads over both, so the measured number lands in that
/// band. That band is the honest tolerance for "FP8 instead of BF16" and it is
/// five orders of magnitude looser than the f32 arithmetic gate beside it, which
/// is the point: the two answer different questions.
const fp8_relative_rms_max: f64 = 0.0361;

test "fp8 row-scale decode gemv matches the fp32 oracle with e4m3-rounded inputs" {
    var harness = try Harness.open();
    defer harness.close();

    const hbm = measuredHbm();
    const allocator = std.testing.allocator;
    var weights_random = std.Random.DefaultPrng.init(0x0089_0001);
    var activation_random = std.Random.DefaultPrng.init(0x0089_0002);
    // Every shape class the 301-tensor whitelist holds, at its real extents
    // (hidden 2560, GDN value 48 x 128 = 6144, GDN qkv 16 x 128 x 2 + 6144 =
    // 10240, expert/shared intermediate 640).
    const shapes = [_]Shape{
        .{ .n = 10240, .k = 2560 }, // GDN in_proj_qkv
        .{ .n = 6144, .k = 2560 }, // GDN in_proj_z, attention q_proj
        .{ .n = 2560, .k = 6144 }, // attention o_proj, GDN out_proj
        .{ .n = 640, .k = 2560 }, // shared expert gate/up
        .{ .n = 2560, .k = 640 }, // shared expert down
    };

    for (shapes) |shape| {
        const prepared = try prepareFp8Rows(
            allocator,
            shape,
            weights_random.random(),
            activation_random.random(),
        );
        var host = prepared.host;
        defer host.deinit();
        const case = try runCase(&harness, &host, hbm);
        std.debug.print(
            "    w8a16 conversion: {d} elements, worst {e:.3} of the 2^-4 " ++
                "element bound, relative RMS {d:.4}\n",
            .{
                prepared.conversion.elements,
                prepared.conversion.worst_ratio,
                prepared.conversion.rms_relative,
            },
        );
        // The conversion itself, on the bytes this run reads: nearest rounding
        // cannot exceed half a step, and `dense_fp8.bound_slack` covers the one
        // ulp the `value * (1/scale)` quotient can add at an exact tie.
        try std.testing.expect(prepared.conversion.worst_ratio <=
            1.0 + dense_fp8.bound_slack);
        try std.testing.expect(prepared.conversion.rms_relative > 0.0);
        try std.testing.expect(prepared.conversion.rms_relative <=
            fp8_relative_rms_max);
        std.debug.print(
            "    w8a16 product vs the bf16 source: abs={e:.3} rel={e:.3}\n",
            .{ case.source.absolute, case.source.ratio },
        );
        try reportCase(case);
        try checkNonVacuity(&host);
    }
}

/// Bound on the q8 kernel against the f32 oracle over its **own** operands,
/// relative to the largest output. A dot of `k` terms accumulated in f32 carries
/// at most `k * 2^-24` of its largest term: for the 2560-wide projections that is
/// 1.5e-4, and the eight-lane split only shortens each lane's chain. `1e-5` is
/// the same order the w8a16 family's own gate uses (`fp32x_dequantised_ratio_max`)
/// and six orders below the 2.9e-1 a wrong block stride costs.
const q8_dequantised_ratio_max: f64 = 1.0e-5;

/// What one int8 case's conversion measured, element by element.
const Q8RowError = struct {
    /// Largest `|dequantised - source| / elementBound(scale)`.
    worst_ratio: f32 = 0.0,
    /// RMS of each element's error relative to the block's own scale.
    rms_relative: f64 = 0.0,
    elements: u64 = 0,
};

/// Packs one converted int8 matrix into the device blob layout the running
/// process launches: the codes followed by the block scales at
/// `dense_int8.scaleBytes()` width. `quantiseRow` rounded the scale to f16
/// under the f16 layout (`storedBlockScale`), so narrowing them into the blob
/// is lossless and the bytes the kernel reads are the bytes quantised.
fn packQ8Blob(
    allocator: std.mem.Allocator,
    codes: []const i8,
    scales: []const f32,
) ![]u8 {
    assert(codes.len > 0);
    assert(scales.len > 0);

    const narrowed = try allocator.alloc(f16, scales.len);
    defer allocator.free(narrowed);
    const scale_bytes: []const u8 = if (dense_int8.scalesF16Enabled()) blk: {
        dense_int8.narrowScales(narrowed, scales);
        break :blk std.mem.sliceAsBytes(narrowed);
    } else std.mem.sliceAsBytes(scales);
    assert(scale_bytes.len == scales.len * dense_int8.scaleBytes());

    const blob = try allocator.alloc(u8, codes.len + scale_bytes.len);
    @memcpy(blob[0..codes.len], std.mem.sliceAsBytes(codes));
    @memcpy(blob[codes.len..], scale_bytes);
    return blob;
}

/// One int8 case's host-side operands and both f32 references.
const PreparedQ8 = struct {
    allocator: std.mem.Allocator,
    blob: []u8,
    codes_bytes: u64,
    /// The block scales the blob carries, `shape.n * (shape.k / 32)` of them,
    /// copied out for the references that weigh a block rather than a product.
    scales: []f32,
    activation: []f32,
    /// `ops.matmul` over the dequantised int8 matrix, per (token, row).
    dequantised: []f32,
    /// `ops.matmul` over the checkpoint's BF16 matrix, per (token, row).
    source: []f32,
    conversion: Q8RowError,

    fn deinit(prepared: *PreparedQ8) void {
        assert(prepared.blob.len > 0);
        assert(prepared.activation.len > 0);

        prepared.allocator.free(prepared.blob);
        prepared.allocator.free(prepared.scales);
        prepared.allocator.free(prepared.activation);
        prepared.allocator.free(prepared.dequantised);
        prepared.allocator.free(prepared.source);
    }
};

/// Builds one int8 case out of BF16 weights quantised by `weights/dense_int8.zig`
/// itself, so the bytes the kernel reads are the bytes the load path writes, and
/// both references are the fp32 oracle's product over those bytes and over the
/// checkpoint's matrix.
fn prepareQ8(
    allocator: std.mem.Allocator,
    shape: Shape,
    tokens: u32,
    weights_random: std.Random,
    activation_random: std.Random,
) !PreparedQ8 {
    assert(shape.n > 0);
    assert(shape.k % dense_int8.block_elements == 0);
    assert(tokens > 0);

    const elements: usize = @as(usize, shape.n) * shape.k;
    const source_bytes = try allocator.alloc(u8, elements * 2);
    defer allocator.free(source_bytes);
    const original = try allocator.alloc(f32, elements);
    defer allocator.free(original);
    fillNormal(weights_random, original, weight_scale);
    const source_bits = std.mem.bytesAsSlice(u16, source_bytes);
    for (original, source_bits) |*sample, *bits| {
        bits.* = quant.f32_to_bf16(sample.*);
        sample.* = quant.bf16_to_f32(bits.*);
    }

    var converted = dense_int8.Converted{};
    try dense_int8.quantise(allocator, source_bytes, shape.n, shape.k, &converted);
    defer converted.deinit(allocator);
    const blob = try packQ8Blob(allocator, converted.weights, converted.scales);
    errdefer allocator.free(blob);
    assert(blob.len == shape.q8RowsBytes());

    const activation = try allocator.alloc(f32, @as(usize, tokens) * shape.k);
    errdefer allocator.free(activation);
    fillNormal(activation_random, activation, activation_scale);

    const scales = try allocator.alloc(f32, converted.scales.len);
    errdefer allocator.free(scales);
    @memcpy(scales, converted.scales);

    const dequantised = try allocator.alloc(f32, @as(usize, tokens) * shape.n);
    errdefer allocator.free(dequantised);
    const source = try allocator.alloc(f32, @as(usize, tokens) * shape.n);
    errdefer allocator.free(source);

    const row_values = try allocator.alloc(f32, shape.k);
    defer allocator.free(row_values);
    const one: ops.MatmulShape = .{
        .rows = 1,
        .in_features = shape.k,
        .out_features = 1,
    };
    var conversion = Q8RowError{};
    const restore = try allocator.alloc(f32, elements);
    defer allocator.free(restore);
    dense_int8.dequantise(converted, shape.n, shape.k, restore);
    var squares: f64 = 0.0;
    for (0..shape.n) |row| {
        const blocks: usize = converted.blocks;
        // The bound is the scale group's half step: `block_elements` wide in the
        // shipped layout, the whole row when the fold-free layout is on, and
        // `prepareQ8` reads it from the same answer the quantiser wrote.
        const group: usize = dense_int8.groupElements(shape.k);
        for (0..shape.k) |column| {
            const index = row * @as(usize, shape.k) + column;
            row_values[column] = restore[index];
            const scale = converted.scales[row * blocks + column / group];
            const bound = dense_int8.elementBound(scale);
            const error_absolute = @abs(restore[index] - original[index]);
            conversion.worst_ratio = @max(conversion.worst_ratio, error_absolute / bound);
            const relative = @as(f64, error_absolute) / @as(f64, bound);
            squares += relative * relative;
            conversion.elements += 1;
        }
        for (0..tokens) |token| {
            const activation_row = activation[token * shape.k ..][0..shape.k];
            const at = token * @as(usize, shape.n) + row;
            ops.matmul(activation_row, row_values, dequantised[at..][0..1], one);
            const checkpoint = original[row * @as(usize, shape.k) ..][0..shape.k];
            ops.matmul(activation_row, checkpoint, source[at..][0..1], one);
        }
    }
    if (conversion.elements > 0) {
        conversion.rms_relative = @sqrt(
            squares / @as(f64, @floatFromInt(conversion.elements)),
        );
    }
    assert(conversion.elements == elements);
    return .{
        .allocator = allocator,
        .blob = blob,
        .codes_bytes = converted.weights.len,
        .scales = scales,
        .activation = activation,
        .dequantised = dequantised,
        .source = source,
        .conversion = conversion,
    };
}

test "the int8 block-scaled gemv matches the fp32 oracle at the dense shapes" {
    var harness = try Harness.open();
    defer harness.close();

    const allocator = std.testing.allocator;
    var weights_random = std.Random.DefaultPrng.init(0x00d2_0001);
    var activation_random = std.Random.DefaultPrng.init(0x00d2_0002);
    // The two shape classes that bracket the whitelist: the widest contiguous
    // contraction (GDN `in_proj_qkv`) and a narrow one whose row of blocks is
    // only 20 scales (the shared expert's `down`).
    const shapes = [_]Shape{
        .{ .n = 10240, .k = 2560 },
        .{ .n = 2560, .k = 640 },
    };
    const tokens: u32 = tile_tokens;

    for (shapes) |shape| {
        var prepared = try prepareQ8(
            allocator,
            shape,
            tokens,
            weights_random.random(),
            activation_random.random(),
        );
        defer prepared.deinit();
        std.debug.print(
            "    q8 conversion {d}x{d}: worst {e:.3} of the block bound, rms " ++
                "{d:.4} of it, {d} elements\n",
            .{
                shape.n,
                shape.k,
                prepared.conversion.worst_ratio,
                prepared.conversion.rms_relative,
                prepared.conversion.elements,
            },
        );
        // The quantiser on the bytes this run reads: nearest rounding cannot
        // exceed half a block step, and `dense_int8.bound_slack` covers the f32
        // roundings the block scale itself carries.
        try std.testing.expect(prepared.conversion.worst_ratio <=
            1.0 + dense_int8.bound_slack);
        try std.testing.expect(prepared.conversion.rms_relative > 0.0);

        const weights = try upload(&harness.stream, prepared.blob);
        defer weights.free();
        const scales = viewAfter(weights, prepared.codes_bytes);
        const x = try upload(&harness.stream, std.mem.sliceAsBytes(prepared.activation));
        defer x.free();
        const y = try cuda_context.DeviceBuffer.allocate(
            allocBytes(@as(u64, tokens) * shape.n * f32_bytes),
        );
        defer y.free();

        // The row-batched form: one launch, `tokens` activation rows.
        try launchGemvQ8RowsF32x(
            &harness.kernels,
            &harness.stream,
            &weights,
            &scales,
            &x,
            null,
            &y,
            null,
            shape.n,
            0,
            shape,
            tokens,
            null,
        );
        try harness.stream.synchronize();
        const measured = try allocator.alloc(f32, @as(usize, tokens) * shape.n);
        defer allocator.free(measured);
        try download(&harness.stream, &y, std.mem.sliceAsBytes(measured));

        // The tiled form on the same operands: `tokens == tile_tokens`, so one
        // pass of `gridTokenPasses` and the whole tile.
        const tiled = try cuda_context.DeviceBuffer.allocate(
            allocBytes(@as(u64, tokens) * shape.n * f32_bytes),
        );
        defer tiled.free();
        try launchGemvQ8RowsTiledF32x(
            &harness.kernels,
            &harness.stream,
            &weights,
            &scales,
            &x,
            null,
            &tiled,
            null,
            shape.n,
            0,
            shape,
            tokens,
        );
        try harness.stream.synchronize();
        const tiled_measured = try allocator.alloc(f32, @as(usize, tokens) * shape.n);
        defer allocator.free(tiled_measured);
        try download(&harness.stream, &tiled, std.mem.sliceAsBytes(tiled_measured));

        const agreement = fp32xAgreement(measured, prepared.dequantised, prepared.source);
        const tiled_agreement = fp32xAgreement(
            tiled_measured,
            prepared.dequantised,
            prepared.source,
        );
        std.debug.print(
            "    q8 {d}x{d}: rows vs oracle rel={e:.3} (tiled {e:.3}), vs the " ++
                "bf16 source rel={e:.3} rms={e:.3}\n",
            .{
                shape.n,
                shape.k,
                agreement.dequantised_ratio,
                tiled_agreement.dequantised_ratio,
                agreement.source_ratio,
                agreement.source_rms,
            },
        );
        // Against the f32 oracle over the kernel's own operands: accumulation
        // order and nothing else.
        try std.testing.expect(agreement.magnitude > 0.0);
        try std.testing.expect(agreement.dequantised_ratio <= q8_dequantised_ratio_max);
        try std.testing.expect(tiled_agreement.dequantised_ratio <=
            q8_dequantised_ratio_max);
        // The tiled and row-batched forms are one arithmetic in two orders, so
        // they must agree far more tightly than either agrees with the source.
        const between = fp32xAgreement(measured, tiled_measured, prepared.source);
        try std.testing.expect(between.dequantised_ratio <= q8_dequantised_ratio_max);
        // And the conversion's own cost to the product, which is what the KLD arm
        // is measuring: at most one block step per weight, `block_max / 254`.
        try std.testing.expect(agreement.source_rms > 0.0);
        try std.testing.expect(agreement.source_rms <= 0.02);
    }
}

/// FNV-1a over an output row's words (u16 for a BF16 destination, u32 for an
/// f32 one), so a bit-identity pin is one number rather than a fixture file.
fn q8WordDigest(words: anytype) u64 {
    assert(words.len > 0);

    var hash: u64 = 0xcbf2_9ce4_8422_2325;
    for (words) |word| {
        hash = (hash ^ @as(u64, word)) *% 0x0100_0000_01b3;
    }
    return hash;
}

test "the q8 bf16-activation rows kernel is word-identical at the GDN decode shapes" {
    var harness = try Harness.open();
    defer harness.close();
    defer dense_int8.setFoldfreeForTest(null);
    dense_int8.setFoldfreeForTest(false);

    const allocator = std.testing.allocator;
    // The three GDN projections a decode step launches through
    // `gemv_q8_block`: `in_proj_qkv` 10,240x2,560, `in_proj_z` 6,144x2,560 and
    // `out_proj` 2,560x6,144. The body's weight load is evict-first (`__ldcs`,
    // `LDG.E.EF.128`), which moves no arithmetic - this pins the product's own
    // words at the shapes the step reads, one token each, so a later edit to
    // the loop or to the cache policy's operands cannot move them silently.
    const shapes = [_]Shape{
        .{ .n = 10240, .k = 2560 },
        .{ .n = 6144, .k = 2560 },
        .{ .n = 2560, .k = 6144 },
    };
    // The pinned rows are per block-scale layout: the shipped f16 layout
    // (`INFERNO_Q8_SCALES_F16` absent) and the f32 arm (`=0`). Both pin the
    // kernel's own words; the layout is the same switch the launcher and
    // `prepareQ8`'s blob read.
    const expected_digests = if (dense_int8.scalesF16Enabled())
        [_]u64{
            0x48e5_3559_8fd1_3c81,
            0x122a_fef1_55d9_4bc2,
            0xb947_3873_a038_687d,
        }
    else
        [_]u64{
            0x4619_ee56_f988_92bf,
            0x8827_833e_7b13_9509,
            0x3481_d5fd_dc1b_3161,
        };
    const digests = [_]u64{
        0x00d2_0101,
        0x00d2_0102,
        0x00d2_0103,
    };

    var measured_digests = [_]u64{0} ** shapes.len;
    for (shapes, digests, 0..) |shape, seed, shape_index| {
        var weights_random = std.Random.DefaultPrng.init(seed);
        var activation_random = std.Random.DefaultPrng.init(seed ^ 0xffff);
        var prepared = try prepareQ8(
            allocator,
            shape,
            1,
            weights_random.random(),
            activation_random.random(),
        );
        defer prepared.deinit();

        const weights = try upload(&harness.stream, prepared.blob);
        defer weights.free();
        const scales = viewAfter(weights, prepared.codes_bytes);
        const activation_words = try allocator.alloc(u16, shape.k);
        defer allocator.free(activation_words);
        for (activation_words, prepared.activation) |*word, value| {
            word.* = quant.f32_to_bf16(value);
        }
        const x = try upload(
            &harness.stream,
            std.mem.sliceAsBytes(activation_words),
        );
        defer x.free();
        const y = try cuda_context.DeviceBuffer.allocate(
            allocBytes(@as(u64, shape.n) * bf16_bytes),
        );
        defer y.free();

        try launchGemvQ8Rows(
            &harness.kernels,
            &harness.stream,
            &weights,
            &scales,
            &x,
            null,
            &y,
            null,
            shape.n,
            shape,
            1,
            null,
        );
        try harness.stream.synchronize();
        const measured = try allocator.alloc(u16, shape.n);
        defer allocator.free(measured);
        try download(&harness.stream, &y, std.mem.sliceAsBytes(measured));

        const digest = q8WordDigest(measured);
        std.debug.print(
            "    q8 rows {d}x{d} m=1: word digest {x:0>16}\n",
            .{ shape.n, shape.k, digest },
        );
        measured_digests[shape_index] = digest;
        // A digest over the whole row of words is only a pin if the row is
        // not constant: a kernel that wrote zeros would digest identically
        // for every shape.
        var distinct: usize = 0;
        for (measured[1..]) |word| {
            if (word != measured[0]) distinct += 1;
        }
        try std.testing.expect(distinct * 4 > measured.len);
    }
    for (shapes, expected_digests, measured_digests) |shape, expected, measured| {
        std.debug.print(
            "  q8 rows {d}x{d}: digest {x:0>16}\n",
            .{ shape.n, shape.k, measured },
        );
        try std.testing.expectEqual(expected, measured);
    }

    // The f32-activation sibling (`gemv_q8_row_acc_f32x`) carries the same
    // prefetch, and it owns three more decode families: the shared expert's
    // `down` (2,560x640), attention's `o_proj` and the GDN `out_proj`
    // (2,560x6,144), and the interleaved `q_proj` (12,288x2,560). Pinned the
    // same way, on its own f32 activation row.
    const f32x_shapes = [_]Shape{
        .{ .n = 2560, .k = 640 },
        .{ .n = 2560, .k = 6144 },
    };
    const expected_f32x = if (dense_int8.scalesF16Enabled())
        [_]u64{
            0xb4f5_7972_aa26_68ef,
            0xcdef_a541_2903_c969,
        }
    else
        [_]u64{
            0xfdcf_0e8b_f304_94a1,
            0x9764_fb1b_d031_6458,
        };
    const seeds_f32x = [_]u64{ 0x00d2_0201, 0x00d2_0202 };
    var measured_f32x = [_]u64{0} ** f32x_shapes.len;
    for (f32x_shapes, seeds_f32x, 0..) |shape, seed, shape_index| {
        var weights_random = std.Random.DefaultPrng.init(seed);
        var activation_random = std.Random.DefaultPrng.init(seed ^ 0xffff);
        var prepared = try prepareQ8(
            allocator,
            shape,
            1,
            weights_random.random(),
            activation_random.random(),
        );
        defer prepared.deinit();

        const weights = try upload(&harness.stream, prepared.blob);
        defer weights.free();
        const scales = viewAfter(weights, prepared.codes_bytes);
        const x = try upload(
            &harness.stream,
            std.mem.sliceAsBytes(prepared.activation),
        );
        defer x.free();
        const y = try cuda_context.DeviceBuffer.allocate(
            allocBytes(@as(u64, shape.n) * f32_bytes),
        );
        defer y.free();

        try launchGemvQ8RowsF32x(
            &harness.kernels,
            &harness.stream,
            &weights,
            &scales,
            &x,
            null,
            &y,
            null,
            shape.n,
            0,
            shape,
            1,
            null,
        );
        try harness.stream.synchronize();
        const measured = try allocator.alloc(u32, shape.n);
        defer allocator.free(measured);
        try download(&harness.stream, &y, std.mem.sliceAsBytes(measured));

        const digest = q8WordDigest(measured);
        std.debug.print(
            "    q8 rows_f32x {d}x{d} m=1: word digest {x:0>16}\n",
            .{ shape.n, shape.k, digest },
        );
        measured_f32x[shape_index] = digest;
    }
    for (f32x_shapes, expected_f32x, measured_f32x) |shape, expected, measured| {
        std.debug.print(
            "  q8 rows_f32x {d}x{d}: digest {x:0>16}\n",
            .{ shape.n, shape.k, measured },
        );
        try std.testing.expectEqual(expected, measured);
    }
}

test "the paired q8 rows launch is word-identical to two single-matrix launches" {
    var harness = try Harness.open();
    defer harness.close();
    defer dense_int8.setFoldfreeForTest(null);
    dense_int8.setFoldfreeForTest(false);

    const allocator = std.testing.allocator;
    // The GDN decode pair (`in_proj_qkv` 10,240x2,560 with `in_proj_z`
    // 6,144x2,560) and a partial-tile pair, whose two heights are whole
    // numbers of rows but not of blocks. Both contract over one `k`, which is
    // the pair launch's premise: one activation row serves both matrices.
    const Pair = struct { first: Shape, second: Shape };
    const pairs = [_]Pair{
        .{
            .first = .{ .n = 10240, .k = 2560 },
            .second = .{ .n = 6144, .k = 2560 },
        },
        .{
            .first = .{ .n = 72, .k = 2560 },
            .second = .{ .n = 40, .k = 2560 },
        },
    };
    const seeds = [_]u64{ 0x00d2_0301, 0x00d2_0302 };

    for (pairs, seeds) |pair, seed| {
        var weights_random = std.Random.DefaultPrng.init(seed);
        var activation_random = std.Random.DefaultPrng.init(seed ^ 0xffff);
        var first = try prepareQ8(
            allocator,
            pair.first,
            1,
            weights_random.random(),
            activation_random.random(),
        );
        defer first.deinit();
        var second = try prepareQ8(
            allocator,
            pair.second,
            1,
            weights_random.random(),
            activation_random.random(),
        );
        defer second.deinit();

        const first_weights = try upload(&harness.stream, first.blob);
        defer first_weights.free();
        const first_scales = viewAfter(first_weights, first.codes_bytes);
        const second_weights = try upload(&harness.stream, second.blob);
        defer second_weights.free();
        const second_scales = viewAfter(second_weights, second.codes_bytes);
        const activation_words = try allocator.alloc(u16, pair.first.k);
        defer allocator.free(activation_words);
        for (activation_words, first.activation) |*word, value| {
            word.* = quant.f32_to_bf16(value);
        }
        const x = try upload(
            &harness.stream,
            std.mem.sliceAsBytes(activation_words),
        );
        defer x.free();
        const first_single = try cuda_context.DeviceBuffer.allocate(
            allocBytes(@as(u64, pair.first.n) * bf16_bytes),
        );
        defer first_single.free();
        const second_single = try cuda_context.DeviceBuffer.allocate(
            allocBytes(@as(u64, pair.second.n) * bf16_bytes),
        );
        defer second_single.free();
        const first_paired = try cuda_context.DeviceBuffer.allocate(
            allocBytes(@as(u64, pair.first.n) * bf16_bytes),
        );
        defer first_paired.free();
        const second_paired = try cuda_context.DeviceBuffer.allocate(
            allocBytes(@as(u64, pair.second.n) * bf16_bytes),
        );
        defer second_paired.free();

        // The two launches the decode step used to issue, then the pair.
        try launchGemvQ8Rows(
            &harness.kernels,
            &harness.stream,
            &first_weights,
            &first_scales,
            &x,
            null,
            &first_single,
            null,
            pair.first.n,
            pair.first,
            1,
            null,
        );
        try launchGemvQ8Rows(
            &harness.kernels,
            &harness.stream,
            &second_weights,
            &second_scales,
            &x,
            null,
            &second_single,
            null,
            pair.second.n,
            pair.second,
            1,
            null,
        );
        try launchGemvQ8PairRows(
            &harness.kernels,
            &harness.stream,
            &first_weights,
            &first_scales,
            &first_paired,
            &second_weights,
            &second_scales,
            &second_paired,
            &x,
            pair.first,
            pair.second,
        );
        try harness.stream.synchronize();

        const single_first_words = try allocator.alloc(u16, pair.first.n);
        defer allocator.free(single_first_words);
        try download(
            &harness.stream,
            &first_single,
            std.mem.sliceAsBytes(single_first_words),
        );
        const single_second_words = try allocator.alloc(u16, pair.second.n);
        defer allocator.free(single_second_words);
        try download(
            &harness.stream,
            &second_single,
            std.mem.sliceAsBytes(single_second_words),
        );
        const paired_first_words = try allocator.alloc(u16, pair.first.n);
        defer allocator.free(paired_first_words);
        try download(
            &harness.stream,
            &first_paired,
            std.mem.sliceAsBytes(paired_first_words),
        );
        const paired_second_words = try allocator.alloc(u16, pair.second.n);
        defer allocator.free(paired_second_words);
        try download(
            &harness.stream,
            &second_paired,
            std.mem.sliceAsBytes(paired_second_words),
        );

        var differing: usize = 0;
        for (single_first_words, paired_first_words) |single, paired| {
            if (single != paired) differing += 1;
        }
        for (single_second_words, paired_second_words) |single, paired| {
            if (single != paired) differing += 1;
        }
        std.debug.print(
            "    q8 pair {d}x{d} + {d}x{d}: {d} of {d} words differ\n",
            .{
                pair.first.n,
                pair.first.k,
                pair.second.n,
                pair.second.k,
                differing,
                pair.first.n + pair.second.n,
            },
        );
        // A pair that wrote zeros would match two zero writes: the single
        // launches' own rows must be live before the comparison means anything.
        var distinct: usize = 0;
        for (single_first_words[1..]) |word| {
            if (word != single_first_words[0]) distinct += 1;
        }
        try std.testing.expect(distinct * 4 > single_first_words.len);
        try std.testing.expectEqual(@as(usize, 0), differing);
    }
}

// ---------------------------------------------------------------------------
// The int8 tensor-core tile (I-147)
// ---------------------------------------------------------------------------

/// The int8 reference the tensor-core tile's arithmetic is:
/// `expert_int8.dotInt8Row`'s shape at `dense_int8`'s block size - one **exact**
/// integer inner product per 32-element block, that block's weight scale and the
/// activation's `Q8_1` scale multiplied together *after* it, and the f32 block
/// terms added in increasing block order.
///
/// Both operands are integers, so the inner product cannot round in any order
/// (`32 * 127 * 127 = 516,128`, seven orders inside int32) and every rounding
/// left is the epilogue's: `q` widened to f32 (exact, since `|q| < 2^24`), the
/// combined scale, the block term and the running sum. Zig does not fuse a `*`
/// into an `+`, and the kernel spells `__fmul_rn`/`__fadd_rn` for the same
/// reason, so this is the tile's product bit for bit rather than an
/// approximation of it.
fn dotQ8MmaRow(
    activation_codes: []const i8,
    activation_scales: []const f32,
    codes: []const i8,
    scales: []const f32,
) f32 {
    const width: usize = dense_int8.block_elements;
    assert(codes.len == activation_codes.len);
    assert(scales.len * width == codes.len);
    assert(activation_scales.len == scales.len);

    var total: f32 = 0.0;
    for (scales, 0..) |scale, block| {
        var partial: i32 = 0;
        for (codes[block * width ..][0..width], activation_codes[block * width ..][0..width]) |code, activation| {
            partial += @as(i32, code) * @as(i32, activation);
        }
        const combined = scale * activation_scales[block];
        total += @as(f32, @floatFromInt(partial)) * combined;
    }
    assert(total == total);
    return total;
}

/// Largest error the activation's `Q8_1` rounding can cause in one output
/// element: per 32-element block, `sum |w| * amax / 254`, which is
/// `expert_int8.activationErrorBound`'s expression at this weight layout and
/// this block size.
fn fillQ8QuantisationBounds(
    allocator: std.mem.Allocator,
    shape: Shape,
    tokens: u32,
    codes: []const i8,
    scales: []const f32,
    activation: []const f32,
    bounds: []f32,
) !void {
    const width: usize = dense_int8.block_elements;
    const columns: usize = shape.k;
    const rows: usize = shape.n;
    const blocks: usize = columns / width;
    assert(bounds.len == @as(usize, tokens) * rows);
    assert(scales.len == rows * blocks);

    // The weight magnitude of each block, once per row, and the activation's
    // block amax, once per token: the bound's two factors, so the per-element
    // pass below is `blocks` terms and not `blocks * width`.
    const magnitudes = try allocator.alloc(f32, rows * blocks);
    defer allocator.free(magnitudes);
    const amaxes = try allocator.alloc(f32, @as(usize, tokens) * blocks);
    defer allocator.free(amaxes);
    for (0..rows) |row| {
        for (0..blocks) |block| {
            var magnitude: f64 = 0.0;
            for (codes[row * columns + block * width ..][0..width]) |code| {
                magnitude += @abs(@as(f64, @floatFromInt(code)));
            }
            const scale = scales[row * blocks + block];
            magnitudes[row * blocks + block] = scale * @as(f32, @floatCast(magnitude));
        }
    }
    for (0..tokens) |token| {
        for (0..blocks) |block| {
            var largest: f32 = 0.0;
            for (activation[token * columns + block * width ..][0..width]) |value| {
                largest = @max(largest, @abs(value));
            }
            amaxes[token * blocks + block] = largest;
        }
    }

    const step: f64 = 2.0 * @as(f64, expert_int8.activation_max_magnitude);
    for (0..tokens) |token| {
        for (0..rows) |row| {
            var bound: f64 = 0.0;
            for (0..blocks) |block| {
                bound += @as(f64, magnitudes[row * blocks + block]) *
                    @as(f64, amaxes[token * blocks + block]) / step;
            }
            bounds[token * rows + row] = @floatCast(bound);
        }
    }
    assert(bounds.len == @as(usize, tokens) * rows);
}

/// Bound on the tile's deviation from the f32 oracle over **its own operands**,
/// in units of each element's own activation-quantisation bound.
///
/// The quantisation is inside 1 by construction; the `1e-3` of headroom is the
/// f32 accumulation the bound does not charge for - `blocks * 2^-24` of the block
/// terms, i.e. **2.5e-5 of the bound** at the widest contraction here (80 blocks)
/// when the reference arithmetic is run in float64 and compared with its own f32
/// form. The measured worst element sits at **0.06** of its bound (640x2560) and
/// **0.13** (2560x640), because the bound is the all-signs-aligned case - so the
/// gate is 8x inside its own threshold and still orders away from a wrong kernel:
/// a permuted fragment or a mis-folded block scale lands far outside it.
const q8_mma_quantisation_ratio_max: f64 = 1.001;

/// What one int8 tensor-core case's product cost, against the three references
/// that matter: the int8 arithmetic itself, the f32 oracle over the kernel's own
/// operands, and the FFMA tile on identical operands.
const Q8MmaAgreement = struct {
    /// Elements whose f32 bits differ from `dotQ8MmaRow`'s product.
    differing: u64 = 0,
    compared: u64 = 0,
    /// Largest |measured - the int8 reference| over every element.
    worst_deviation: f64 = 0.0,
    /// Largest |measured - the f32 oracle| absolute, and that gap over the
    /// element's own bound.
    worst_oracle_deviation: f64 = 0.0,
    worst_quantisation_ratio: f64 = 0.0,
    /// The same gap for the FFMA tile of the same operands, over the bound.
    ffma_quantisation_ratio: f64 = 0.0,
    /// Elements where the two products differ, and their largest difference: if
    /// this were zero, the bit-identity above would be the FFMA tile's and the
    /// case would prove nothing about the tensor-core arm.
    cross_differing: u64 = 0,
    cross_deviation: f64 = 0.0,
    /// Largest |oracle|: an all-zero product would make every ratio free.
    magnitude: f32 = 0.0,

    /// One output element's three comparisons.
    fn record(
        self: *Q8MmaAgreement,
        expected: f32,
        measured: f32,
        ffma: f32,
        oracle: f32,
        bound: f32,
    ) void {
        assert(bound >= 0.0);
        assert(expected == expected);

        self.compared += 1;
        self.magnitude = @max(self.magnitude, @abs(oracle));
        if (@as(u32, @bitCast(measured)) != @as(u32, @bitCast(expected))) {
            self.differing += 1;
        }
        if (@as(u32, @bitCast(measured)) != @as(u32, @bitCast(ffma))) {
            self.cross_differing += 1;
        }
        self.worst_deviation = @max(self.worst_deviation, q8Gap(measured, expected));
        self.worst_oracle_deviation = @max(
            self.worst_oracle_deviation,
            q8Gap(measured, oracle),
        );
        self.cross_deviation = @max(self.cross_deviation, q8Gap(measured, ffma));
        const step: f64 = @floatCast(@max(bound, 1e-30));
        self.worst_quantisation_ratio = @max(
            self.worst_quantisation_ratio,
            q8Gap(measured, oracle) / step,
        );
        self.ffma_quantisation_ratio = @max(
            self.ffma_quantisation_ratio,
            q8Gap(ffma, oracle) / step,
        );
    }
};

/// |left - right| in f64, so a sum of f32s does not lose the difference.
fn q8Gap(left: f32, right: f32) f64 {
    assert(left == left);
    assert(right == right);

    const gap = @abs(@as(f64, left) - @as(f64, right));
    assert(gap >= 0.0);
    return gap;
}

/// Runs one shape through both int8 dense tiles and holds the tensor-core one to
/// the int8 reference, bit for bit, and to its own activation-quantisation
/// bound against the f32 oracle.
fn checkQ8MmaAgree(harness: *Harness, shape: Shape, tokens: u32) !void {
    const allocator = std.testing.allocator;
    assert(tokens >= q8_mma_tokens);
    assert(shape.n % q8_mma_rows == 0);

    var weights_random = std.Random.DefaultPrng.init(0x0147_0000 + shape.n);
    var activation_random = std.Random.DefaultPrng.init(0x0147_4000 + shape.n);
    var prepared = try prepareQ8(
        allocator,
        shape,
        tokens,
        weights_random.random(),
        activation_random.random(),
    );
    defer prepared.deinit();

    const codes = std.mem.bytesAsSlice(i8, prepared.blob[0..prepared.codes_bytes]);
    const weights = try upload(&harness.stream, prepared.blob);
    defer weights.free();
    const scales = viewAfter(weights, prepared.codes_bytes);
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(prepared.activation));
    defer x.free();
    const out_bytes = allocBytes(@as(u64, tokens) * shape.n * f32_bytes);
    const mma = try cuda_context.DeviceBuffer.allocate(out_bytes);
    defer mma.free();
    const ffma = try cuda_context.DeviceBuffer.allocate(out_bytes);
    defer ffma.free();

    try launchGemvQ8RowsMmaF32x(
        &harness.kernels,
        &harness.stream,
        &weights,
        &scales,
        &x,
        null,
        &mma,
        null,
        shape.n,
        0,
        shape,
        tokens,
    );
    try launchGemvQ8RowsTiledF32x(
        &harness.kernels,
        &harness.stream,
        &weights,
        &scales,
        &x,
        null,
        &ffma,
        null,
        shape.n,
        0,
        shape,
        tokens,
    );
    try harness.stream.synchronize();

    const elements: usize = @as(usize, tokens) * shape.n;
    const measured = try allocator.alloc(f32, elements);
    defer allocator.free(measured);
    try download(&harness.stream, &mma, std.mem.sliceAsBytes(measured));
    const sibling = try allocator.alloc(f32, elements);
    defer allocator.free(sibling);
    try download(&harness.stream, &ffma, std.mem.sliceAsBytes(sibling));

    var agreement = Q8MmaAgreement{};
    try q8MmaCompare(
        allocator,
        shape,
        tokens,
        codes,
        prepared.scales,
        prepared.activation,
        measured,
        sibling,
        prepared.dequantised,
        &agreement,
    );
    std.debug.print(
        "  int8 mma {d}x{d} m={d}: {d}/{d} words differ from the int8 reference " ++
            "(max {e:.3}); vs the f32 oracle {e:.3}, i.e. {d:.3} of that element's " ++
            "activation bound (ffma {d:.3} of it); mma vs ffma {d}/{d} words, " ++
            "{e:.3} apart\n",
        .{
            shape.n,
            shape.k,
            tokens,
            agreement.differing,
            agreement.compared,
            agreement.worst_deviation,
            agreement.worst_oracle_deviation,
            agreement.worst_quantisation_ratio,
            agreement.ffma_quantisation_ratio,
            agreement.cross_differing,
            agreement.compared,
            agreement.cross_deviation,
        },
    );
    // Non-vacuous first: an all-zero product would make every figure above free.
    try std.testing.expect(agreement.magnitude > 0.0);
    try std.testing.expect(agreement.compared == elements);
    // The gate: int8 x int8 into s32 is exact, so every rounding left is the
    // epilogue's and the tile reproduces the reference's f32 word exactly. The
    // precedent is the expert arm's (0 of 161,280 and 0 of 322,560).
    try std.testing.expectEqual(@as(u64, 0), agreement.differing);
    try std.testing.expectEqual(@as(f64, 0.0), agreement.worst_deviation);
    // And the one lossy step the tile has, bounded per element: the activation
    // is `Q8_1` here and the f32 itself on the FFMA tile, so the two differ - by
    // orders inside the bound the quantiser implies and not one element outside.
    try std.testing.expect(agreement.cross_differing > 0);
    try std.testing.expect(agreement.worst_quantisation_ratio > 0.0);
    try std.testing.expect(agreement.worst_quantisation_ratio <=
        q8_mma_quantisation_ratio_max);
    try std.testing.expect(agreement.ffma_quantisation_ratio <=
        q8_mma_quantisation_ratio_max);
}

/// The per-element comparison `checkQ8MmaAgree` prints and asserts: the int8
/// reference for every (token, row), and the two bounds the products are held to.
/// `Q8_1` for one f32 row at the *dense* arm's block width, mirroring
/// `gemv_q8_quantize_rows_f32` in `gemv.cu` instruction for instruction so the
/// host plane and the device plane are the same codes.
fn quantiseRowF32(codes: []i8, scales: []f32, row: []const f32) void {
    assert(codes.len == row.len);
    const block = dense_int8.block_elements;
    assert(scales.len == row.len / block);
    for (scales, 0..) |*scale_out, index| {
        const start = index * block;
        var largest: f32 = 0;
        for (row[start .. start + block]) |value| largest = @max(largest, @abs(value));
        const scale = if (largest > 0) largest / 127.0 else 1.0;
        scale_out.* = scale;
        for (row[start .. start + block], codes[start .. start + block]) |value, *code| {
            const clamped = @min(127.0, @max(-127.0, @round(value / scale)));
            code.* = @intFromFloat(clamped);
        }
    }
}

fn q8MmaCompare(
    allocator: std.mem.Allocator,
    shape: Shape,
    tokens: u32,
    codes: []const i8,
    scales: []const f32,
    activation: []const f32,
    measured: []const f32,
    ffma: []const f32,
    oracle: []const f32,
    agreement: *Q8MmaAgreement,
) !void {
    const width: usize = dense_int8.block_elements;
    const columns: usize = shape.k;
    const rows: usize = shape.n;
    const blocks: usize = columns / width;
    const elements: usize = @as(usize, tokens) * rows;
    assert(measured.len == elements);
    assert(ffma.len == elements and oracle.len == elements);

    const activation_codes = try allocator.alloc(i8, @as(usize, tokens) * columns);
    defer allocator.free(activation_codes);
    const activation_scales = try allocator.alloc(f32, @as(usize, tokens) * blocks);
    defer allocator.free(activation_scales);
    const bounds = try allocator.alloc(f32, elements);
    defer allocator.free(bounds);

    for (0..tokens) |token| {
        // **The dense arm's quantiser, not the expert path's.** The two grids are
        // independent (I-148: the expert path moved to one scale per 16 elements,
        // the dense arm is `dense_int8.block_elements` = 32), and borrowing the
        // expert one here is what broke this test when that grid changed: it
        // asserts `scales.len * activation_block_size ~= activation.len`, so 20
        // scales for 640 columns tripped it. This mirrors
        // `gemv_q8_quantize_rows_f32` exactly - `amax / 127`, one reciprocal-free
        // division per element, `roundf`, clamped to +-127 - because the staged
        // arm's plane is built by that kernel and the inline tile is what this
        // compares against.
        quantiseRowF32(
            activation_codes[token * columns ..][0..columns],
            activation_scales[token * blocks ..][0..blocks],
            activation[token * columns ..][0..columns],
        );
    }
    try fillQ8QuantisationBounds(
        allocator,
        shape,
        tokens,
        codes,
        scales,
        activation,
        bounds,
    );
    for (0..tokens) |token| {
        for (0..rows) |row| {
            const at = token * rows + row;
            const expected = dotQ8MmaRow(
                activation_codes[token * columns ..][0..columns],
                activation_scales[token * blocks ..][0..blocks],
                codes[row * columns ..][0..columns],
                scales[row * blocks ..][0..blocks],
            );
            agreement.record(expected, measured[at], ffma[at], oracle[at], bounds[at]);
        }
    }
    assert(agreement.compared == elements);
}

/// The **BF16** entry point on the same reference: the activation is rounded to
/// BF16 once (that is the word the kernel reads), the product is `dotQ8MmaRow`'s
/// and the destination is the one BF16 rounding `gemv_q8_rows_tiled` writes.
fn checkQ8MmaBf16Agree(harness: *Harness, shape: Shape, tokens: u32) !void {
    const allocator = std.testing.allocator;
    assert(tokens >= q8_mma_tokens);
    assert(shape.k % dense_int8.block_elements == 0);

    var weights_random = std.Random.DefaultPrng.init(0x0147_8000 + shape.n);
    var activation_random = std.Random.DefaultPrng.init(0x0147_c000 + shape.n);
    var prepared = try prepareQ8(
        allocator,
        shape,
        tokens,
        weights_random.random(),
        activation_random.random(),
    );
    defer prepared.deinit();

    // The activation the kernel reads: the f32 row rounded to BF16, which is
    // both its operand and the reference's.
    const elements: usize = @as(usize, tokens) * shape.k;
    const activation_words = try allocator.alloc(u16, elements);
    defer allocator.free(activation_words);
    const widened = try allocator.alloc(f32, elements);
    defer allocator.free(widened);
    for (prepared.activation, activation_words, widened) |value, *word, *restored| {
        word.* = quant.f32_to_bf16(value);
        restored.* = quant.bf16_to_f32(word.*);
    }

    const codes = std.mem.bytesAsSlice(i8, prepared.blob[0..prepared.codes_bytes]);
    const weights = try upload(&harness.stream, prepared.blob);
    defer weights.free();
    const block_scale = viewAfter(weights, prepared.codes_bytes);
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(activation_words));
    defer x.free();
    const out_elements: usize = @as(usize, tokens) * shape.n;
    const y = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, out_elements) * bf16_bytes),
    );
    defer y.free();

    try launchGemvQ8RowsMma(
        &harness.kernels,
        &harness.stream,
        &weights,
        &block_scale,
        &x,
        null,
        &y,
        null,
        shape.n,
        shape,
        tokens,
    );
    try harness.stream.synchronize();
    const measured = try allocator.alloc(u16, out_elements);
    defer allocator.free(measured);
    try download(&harness.stream, &y, std.mem.sliceAsBytes(measured));

    const width: usize = dense_int8.block_elements;
    const columns: usize = shape.k;
    const rows: usize = shape.n;
    const blocks: usize = columns / width;
    const activation_codes = try allocator.alloc(i8, elements);
    defer allocator.free(activation_codes);
    const activation_scales = try allocator.alloc(f32, @as(usize, tokens) * blocks);
    defer allocator.free(activation_scales);
    for (0..tokens) |token| {
        // The dense arm's grid, as above: this is the bf16 entry point of the
        // same tile, so it reads the same per-32 plane the device quantiser
        // builds - not the expert path's per-16 grid.
        quantiseRowF32(
            activation_codes[token * columns ..][0..columns],
            activation_scales[token * blocks ..][0..blocks],
            widened[token * columns ..][0..columns],
        );
    }

    var differing: u64 = 0;
    var magnitude: f32 = 0.0;
    for (0..tokens) |token| {
        for (0..rows) |row| {
            const expected = dotQ8MmaRow(
                activation_codes[token * columns ..][0..columns],
                activation_scales[token * blocks ..][0..blocks],
                codes[row * columns ..][0..columns],
                prepared.scales[row * blocks ..][0..blocks],
            );
            const word = quant.f32_to_bf16(expected);
            magnitude = @max(magnitude, @abs(quant.bf16_to_f32(word)));
            if (measured[token * rows + row] != word) differing += 1;
        }
    }
    std.debug.print(
        "  int8 mma bf16 {d}x{d} m={d}: {d}/{d} words differ from the int8 " ++
            "reference\n",
        .{ shape.n, shape.k, tokens, differing, out_elements },
    );
    try std.testing.expect(magnitude > 0.0);
    try std.testing.expectEqual(@as(u64, 0), differing);

    // The **staged** BF16 tile on the same plane: `activation_codes` and
    // `activation_scales` are already this case's `Q8_1`, so the plane costs
    // nothing to build and the assertion is the same bit-identity - the staged
    // entry point must reproduce the inline tile word for word, which is what
    // makes flipping it to the default quality-neutral.
    const plane_code_bytes = std.mem.sliceAsBytes(activation_codes).len;
    const plane_blob = try allocator.alloc(
        u8,
        plane_code_bytes + std.mem.sliceAsBytes(activation_scales).len,
    );
    defer allocator.free(plane_blob);
    @memcpy(plane_blob[0..plane_code_bytes], std.mem.sliceAsBytes(activation_codes));
    @memcpy(
        plane_blob[plane_code_bytes..],
        std.mem.sliceAsBytes(activation_scales),
    );
    const plane = try upload(&harness.stream, plane_blob);
    defer plane.free();
    const staged_y = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, out_elements) * bf16_bytes),
    );
    defer staged_y.free();
    try launchGemvQ8RowsMmaStaged(
        &harness.kernels,
        &harness.stream,
        &weights,
        &block_scale,
        &viewAfter(plane, 0),
        &viewAfter(plane, plane_code_bytes),
        &staged_y,
        null,
        shape.n,
        shape,
        tokens,
    );
    try harness.stream.synchronize();
    const staged_words = try allocator.alloc(u16, out_elements);
    defer allocator.free(staged_words);
    try download(&harness.stream, &staged_y, std.mem.sliceAsBytes(staged_words));
    var staged_differing: u64 = 0;
    for (measured, staged_words) |inline_word, staged_word| {
        if (inline_word != staged_word) staged_differing += 1;
    }
    std.debug.print(
        "  int8 mma bf16 staged {d}x{d} m={d}: {d}/{d} words differ from the " ++
            "**inline** BF16 tile\n",
        .{ shape.n, shape.k, tokens, staged_differing, out_elements },
    );
    try std.testing.expectEqual(@as(u64, 0), staged_differing);

    // The **K-32** staged BF16 tile on the same plane: the GDN projections' arm
    // of the wide selector, held to the same reference word for word and to the
    // K-16 staged tile beside it. `checkQ8Mma32StagedAgree` carries the f32
    // entry point; this is the one that skips a BF16 destination, so it is
    // checked here where the reference and the narrow sibling already exist.
    const wide_y = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, out_elements) * bf16_bytes),
    );
    defer wide_y.free();
    try launchGemvQ8RowsMma32Staged(
        &harness.kernels,
        &harness.stream,
        &weights,
        &block_scale,
        &viewAfter(plane, 0),
        &viewAfter(plane, plane_code_bytes),
        &wide_y,
        null,
        shape.n,
        shape,
        tokens,
    );
    try harness.stream.synchronize();
    const wide_words = try allocator.alloc(u16, out_elements);
    defer allocator.free(wide_words);
    try download(&harness.stream, &wide_y, std.mem.sliceAsBytes(wide_words));
    var wide_differing: u64 = 0;
    for (wide_words, staged_words) |wide_word, staged_word| {
        if (wide_word != staged_word) wide_differing += 1;
    }
    std.debug.print(
        "  int8 mma32 bf16 staged {d}x{d} m={d}: {d}/{d} words differ from the " ++
            "K-16 staged BF16 tile\n",
        .{ shape.n, shape.k, tokens, wide_differing, out_elements },
    );
    try std.testing.expectEqual(@as(u64, 0), wide_differing);
}

test "the int8 tensor-core tile is bit-identical to the int8 reference" {
    var harness = try Harness.open();
    defer harness.close();

    // Both entry points loaded, and neither is one of the FFMA tiles: a cubin
    // whose exports were missed would otherwise fall through to a name the
    // harness already had.
    try std.testing.expectEqualStrings(
        "gemv_q8_rows_mma_f32x",
        std.mem.span(harness.kernels.q8_rows_mma_f32x.name),
    );
    try std.testing.expectEqualStrings(
        "gemv_q8_rows_mma",
        std.mem.span(harness.kernels.q8_rows_mma.name),
    );
    try std.testing.expect(harness.kernels.q8_rows_mma_f32x.handle !=
        harness.kernels.q8_rows_tiled_f32x.handle);
    try std.testing.expect(harness.kernels.q8_rows_mma.handle !=
        harness.kernels.q8_rows_tiled.handle);

    // The shared expert's three projections: `gate`/`up` (640x2560, ten output
    // tiles and eighty k-blocks) at a whole token tile, and `down` (2560x640) at
    // a partial one, so the last tile's dead rows are covered too.
    try checkQ8MmaAgree(&harness, .{ .n = 640, .k = 2560 }, q8_mma_tokens);
    try checkQ8MmaAgree(&harness, .{ .n = 2560, .k = 640 }, q8_mma_tokens + 7);
    // The BF16 entry point is a word-wide change - a widen in, one rounding out -
    // so it is gated at a shape whose reference is cheap rather than at a second
    // production shape: the f32 case above already carries the tile's arithmetic.
    try checkQ8MmaBf16Agree(&harness, .{ .n = 256, .k = 640 }, q8_mma_tokens + 5);
    // The **widened** plane's depth: the GDN `out_proj`'s 6,144-deep contraction,
    // 192 k-blocks in one tile. One output tile, so the reference is 27M
    // multiply-adds rather than the 1.1G its real 2,560 rows would cost - the
    // depth is what the claim was resized for, and the depth is what this covers.
    try checkQ8MmaBf16Agree(&harness, .{ .n = q8_mma_rows, .k = 6144 }, q8_mma_tokens + 5);
}

/// `Q8_1`-quantises every activation row of one case on the **host**, into the
/// plane layout the staged tile reads: `[rows][k]` int8 then `[rows][k / 32]`
/// f32. `quantiseRowF32` mirrors the dense arm's device quantiser
/// (`gemv_q8_quantize_rows_f32`), which is what the staged plane is built by, so the staged tile read
/// against a hand-built plane and the inline tile quantising on the device are
/// held to the *same* codes by the bit-identity assertion below - one assertion
/// covering the tile and the quantiser both.
fn fillQ8Plane(
    activation: []const f32,
    shape: Shape,
    tokens: u32,
    codes: []i8,
    scales: []f32,
) void {
    const columns: usize = shape.k;
    const blocks: usize = columns / dense_int8.block_elements;
    assert(codes.len == @as(usize, tokens) * columns);
    assert(scales.len == @as(usize, tokens) * blocks);

    for (0..tokens) |token| {
        quantiseRowF32(
            codes[token * columns ..][0..columns],
            scales[token * blocks ..][0..blocks],
            activation[token * columns ..][0..columns],
        );
    }
    assert(scales.len * dense_int8.block_elements == codes.len);
}

/// Runs one shape through the **staged** tile against the plane `fillQ8Plane`
/// built, and holds it to the inline tile word for word and to the same
/// activation-quantisation bound the inline arm is held to.
fn checkQ8MmaStagedAgree(harness: *Harness, shape: Shape, tokens: u32) !void {
    const allocator = std.testing.allocator;
    assert(tokens >= q8_mma_tokens);
    assert(shape.n % q8_mma_rows == 0);

    var weights_random = std.Random.DefaultPrng.init(0x0147_1000 + shape.n);
    var activation_random = std.Random.DefaultPrng.init(0x0147_5000 + shape.n);
    var prepared = try prepareQ8(
        allocator,
        shape,
        tokens,
        weights_random.random(),
        activation_random.random(),
    );
    defer prepared.deinit();

    const columns: usize = shape.k;
    const blocks: usize = columns / dense_int8.block_elements;
    const plane_codes = try allocator.alloc(i8, @as(usize, tokens) * columns);
    defer allocator.free(plane_codes);
    const plane_scales = try allocator.alloc(f32, @as(usize, tokens) * blocks);
    defer allocator.free(plane_scales);
    fillQ8Plane(prepared.activation, shape, tokens, plane_codes, plane_scales);
    const plane_bytes = std.mem.sliceAsBytes(plane_codes).len +
        std.mem.sliceAsBytes(plane_scales).len;
    const plane_host = try allocator.alloc(u8, plane_bytes);
    defer allocator.free(plane_host);
    @memcpy(plane_host[0..std.mem.sliceAsBytes(plane_codes).len], std.mem.sliceAsBytes(plane_codes));
    @memcpy(plane_host[std.mem.sliceAsBytes(plane_codes).len..], std.mem.sliceAsBytes(plane_scales));

    const codes = std.mem.bytesAsSlice(i8, prepared.blob[0..prepared.codes_bytes]);
    const weights = try upload(&harness.stream, prepared.blob);
    defer weights.free();
    const scales = viewAfter(weights, prepared.codes_bytes);
    const plane = try upload(&harness.stream, plane_host);
    defer plane.free();
    const plane_code_view = viewAfter(plane, 0);
    const plane_scale_view = viewAfter(plane, std.mem.sliceAsBytes(plane_codes).len);
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(prepared.activation));
    defer x.free();
    const out_bytes = allocBytes(@as(u64, tokens) * shape.n * f32_bytes);
    const staged = try cuda_context.DeviceBuffer.allocate(out_bytes);
    defer staged.free();
    const onfly = try cuda_context.DeviceBuffer.allocate(out_bytes);
    defer onfly.free();

    try launchGemvQ8RowsMmaStagedF32x(
        &harness.kernels,
        &harness.stream,
        &weights,
        &scales,
        &plane_code_view,
        &plane_scale_view,
        &staged,
        null,
        shape.n,
        0,
        shape,
        tokens,
    );
    try launchGemvQ8RowsMmaF32x(
        &harness.kernels,
        &harness.stream,
        &weights,
        &scales,
        &x,
        null,
        &onfly,
        null,
        shape.n,
        0,
        shape,
        tokens,
    );
    try harness.stream.synchronize();

    const elements: usize = @as(usize, tokens) * shape.n;
    const staged_host = try allocator.alloc(f32, elements);
    defer allocator.free(staged_host);
    try download(&harness.stream, &staged, std.mem.sliceAsBytes(staged_host));
    const inline_host = try allocator.alloc(f32, elements);
    defer allocator.free(inline_host);
    try download(&harness.stream, &onfly, std.mem.sliceAsBytes(inline_host));

    var agreement = Q8MmaAgreement{};
    try q8MmaCompare(
        allocator,
        shape,
        tokens,
        codes,
        prepared.scales,
        prepared.activation,
        staged_host,
        inline_host,
        prepared.dequantised,
        &agreement,
    );
    std.debug.print(
        "  int8 mma staged {d}x{d} m={d}: {d}/{d} words differ from the **inline** " ++
            "tile (max {e:.3}); vs the f32 oracle {e:.3}, i.e. {d:.3} of the bound\n",
        .{
            shape.n,
            shape.k,
            tokens,
            agreement.differing,
            agreement.compared,
            agreement.worst_deviation,
            agreement.worst_oracle_deviation,
            agreement.worst_quantisation_ratio,
        },
    );
    try std.testing.expect(agreement.magnitude > 0.0);
    try std.testing.expect(agreement.compared == elements);
    // The gate: one quantiser, one arithmetic, two places to compute it. A
    // staged tile that disagreed here would be re-deriving the codes, and the
    // KLD this arm carries would no longer be the inline arm's.
    try std.testing.expectEqual(@as(u64, 0), agreement.differing);
    try std.testing.expectEqual(@as(f64, 0.0), agreement.worst_deviation);
    try std.testing.expect(agreement.worst_quantisation_ratio <=
        q8_mma_quantisation_ratio_max);
}

/// Runs one shape through the **K-32** staged tile (`m16n8k32`) and holds it to
/// the int8 reference word for word **and** to the K-16 staged tile word for
/// word. The second comparison is the one that makes the selector a speed
/// switch: the two widths fill the same int32 accumulators over the same block
/// and fold the same f32 scale once per block, so a word that differs means the
/// fragment mapping or the fold order moved and the arm is a numerics change
/// that owes a quality gate.
fn checkQ8Mma32StagedAgree(harness: *Harness, shape: Shape, tokens: u32) !void {
    const allocator = std.testing.allocator;
    assert(tokens >= q8_mma_tokens);
    assert(shape.n % q8_mma_rows == 0);

    var weights_random = std.Random.DefaultPrng.init(0x0148_0000 + shape.n);
    var activation_random = std.Random.DefaultPrng.init(0x0148_4000 + shape.n);
    var prepared = try prepareQ8(
        allocator,
        shape,
        tokens,
        weights_random.random(),
        activation_random.random(),
    );
    defer prepared.deinit();

    const columns: usize = shape.k;
    const blocks: usize = columns / dense_int8.block_elements;
    const plane_codes = try allocator.alloc(i8, @as(usize, tokens) * columns);
    defer allocator.free(plane_codes);
    const plane_scales = try allocator.alloc(f32, @as(usize, tokens) * blocks);
    defer allocator.free(plane_scales);
    fillQ8Plane(prepared.activation, shape, tokens, plane_codes, plane_scales);
    const plane_code_bytes = std.mem.sliceAsBytes(plane_codes).len;
    const plane_host = try allocator.alloc(
        u8,
        plane_code_bytes + std.mem.sliceAsBytes(plane_scales).len,
    );
    defer allocator.free(plane_host);
    @memcpy(plane_host[0..plane_code_bytes], std.mem.sliceAsBytes(plane_codes));
    @memcpy(plane_host[plane_code_bytes..], std.mem.sliceAsBytes(plane_scales));

    const codes = std.mem.bytesAsSlice(i8, prepared.blob[0..prepared.codes_bytes]);
    const weights = try upload(&harness.stream, prepared.blob);
    defer weights.free();
    const scales = viewAfter(weights, prepared.codes_bytes);
    const plane = try upload(&harness.stream, plane_host);
    defer plane.free();
    const plane_code_view = viewAfter(plane, 0);
    const plane_scale_view = viewAfter(plane, plane_code_bytes);
    const out_bytes = allocBytes(@as(u64, tokens) * shape.n * f32_bytes);
    const wide = try cuda_context.DeviceBuffer.allocate(out_bytes);
    defer wide.free();
    const narrow = try cuda_context.DeviceBuffer.allocate(out_bytes);
    defer narrow.free();

    try launchGemvQ8RowsMma32StagedF32x(
        &harness.kernels,
        &harness.stream,
        &weights,
        &scales,
        &plane_code_view,
        &plane_scale_view,
        &wide,
        null,
        shape.n,
        0,
        shape,
        tokens,
    );
    try launchGemvQ8RowsMmaStagedF32x(
        &harness.kernels,
        &harness.stream,
        &weights,
        &scales,
        &plane_code_view,
        &plane_scale_view,
        &narrow,
        null,
        shape.n,
        0,
        shape,
        tokens,
    );
    try harness.stream.synchronize();

    const elements: usize = @as(usize, tokens) * shape.n;
    const wide_host = try allocator.alloc(f32, elements);
    defer allocator.free(wide_host);
    try download(&harness.stream, &wide, std.mem.sliceAsBytes(wide_host));
    const narrow_host = try allocator.alloc(f32, elements);
    defer allocator.free(narrow_host);
    try download(&harness.stream, &narrow, std.mem.sliceAsBytes(narrow_host));

    var agreement = Q8MmaAgreement{};
    try q8MmaCompare(
        allocator,
        shape,
        tokens,
        codes,
        prepared.scales,
        prepared.activation,
        wide_host,
        narrow_host,
        prepared.dequantised,
        &agreement,
    );
    std.debug.print(
        "  int8 mma32 staged {d}x{d} m={d}: {d}/{d} words differ from the int8 " ++
            "reference (max {e:.3}); vs the K-16 tile {d}/{d} words, {e:.3} apart\n",
        .{
            shape.n,
            shape.k,
            tokens,
            agreement.differing,
            agreement.compared,
            agreement.worst_deviation,
            agreement.cross_differing,
            agreement.compared,
            agreement.cross_deviation,
        },
    );
    // Non-vacuous first: an all-zero product would make both equalities free.
    try std.testing.expect(agreement.magnitude > 0.0);
    try std.testing.expect(agreement.compared == elements);
    // The gate, twice: against the CPU reference and against the K-16 tile. The
    // int32 accumulator is exact at both widths and the f32 fold is once per
    // 32-element block in both, so **no word may differ** at either width.
    try std.testing.expectEqual(@as(u64, 0), agreement.differing);
    try std.testing.expectEqual(@as(f64, 0.0), agreement.worst_deviation);
    try std.testing.expectEqual(@as(u64, 0), agreement.cross_differing);
    try std.testing.expectEqual(@as(f64, 0.0), agreement.cross_deviation);
    try std.testing.expect(agreement.worst_quantisation_ratio <=
        q8_mma_quantisation_ratio_max);
}

test "the K-32 int8 tile is bit-identical to the K-16 one" {
    var harness = try Harness.open();
    defer harness.close();

    // Both entry points resolved, and neither is the other: a cubin whose export
    // was missed would otherwise leave the selector running the narrow tile and
    // the arm would measure nothing.
    try std.testing.expectEqualStrings(
        "gemv_q8_rows_mma32_staged_f32x",
        std.mem.span(harness.kernels.q8_rows_mma32_staged_f32x.name),
    );
    try std.testing.expectEqualStrings(
        "gemv_q8_rows_mma32_staged",
        std.mem.span(harness.kernels.q8_rows_mma32_staged.name),
    );
    try std.testing.expect(harness.kernels.q8_rows_mma32_staged_f32x.handle !=
        harness.kernels.q8_rows_mma_staged_f32x.handle);
    try std.testing.expect(harness.kernels.q8_rows_mma32_staged.handle !=
        harness.kernels.q8_rows_mma_staged.handle);

    // The two entry points the family now *launches*: same checks, because a
    // missed export in the batched pair would leave both launchers on a null
    // function and the whole family would fail at the first forward rather than
    // here.
    try std.testing.expectEqualStrings(
        "gemv_q8_rows_mma32_batched_f32x",
        std.mem.span(harness.kernels.q8_rows_mma32_batched_f32x.name),
    );
    try std.testing.expectEqualStrings(
        "gemv_q8_rows_mma32_batched",
        std.mem.span(harness.kernels.q8_rows_mma32_batched.name),
    );
    try std.testing.expect(harness.kernels.q8_rows_mma32_batched_f32x.handle !=
        harness.kernels.q8_rows_mma32_staged_f32x.handle);
    try std.testing.expect(harness.kernels.q8_rows_mma32_batched.handle !=
        harness.kernels.q8_rows_mma32_staged.handle);

    // The shared expert's two production shapes (a whole token tile and a
    // partial one, so the last tile's dead rows are covered), then the GDN
    // `out_proj`'s 6,144-deep contraction, which is the deepest stage the plane
    // was sized for.
    try checkQ8Mma32StagedAgree(&harness, .{ .n = 640, .k = 2560 }, q8_mma_tokens);
    try checkQ8Mma32StagedAgree(&harness, .{ .n = 2560, .k = 640 }, q8_mma_tokens + 7);
    try checkQ8Mma32StagedAgree(&harness, .{ .n = q8_mma_rows, .k = 6144 }, q8_mma_tokens + 5);
}

/// The **head-grouped** `q_proj` launch against the per-head launches it
/// replaces, word for word: `gemv_q8_rows_mma32_headgroup_batched_f32x` reads
/// the same tile at a weight row that skips the other parity's head block, so a
/// word that differs means the row mapping is off and the arm is a numerics
/// change rather than the speed switch it is claimed to be.
fn checkQ8HeadGroupAgree(
    harness: *Harness,
    head_rows: u32,
    group: u32,
    tokens: u32,
) !void {
    const allocator = std.testing.allocator;
    assert(head_rows % q8_mma_rows == 0);
    assert(group >= 2);
    assert(tokens >= q8_mma_tokens);

    // Two grouped launches' worth of heads, so a group boundary is inside the
    // comparison and the second launch's weight offset is exercised.
    const heads: u32 = 2 * group;
    const width: u32 = heads * head_rows;
    const shape: Shape = .{ .n = 2 * width, .k = 1280 };
    const out_rows: u32 = head_rows * group;
    const span: u32 = head_rows * (2 * group - 1);

    var weights_random = std.Random.DefaultPrng.init(0x0149_0000 + head_rows);
    var activation_random = std.Random.DefaultPrng.init(0x0149_4000 + head_rows);
    var prepared = try prepareQ8(
        allocator,
        shape,
        tokens,
        weights_random.random(),
        activation_random.random(),
    );
    defer prepared.deinit();

    const columns: usize = shape.k;
    const blocks: usize = columns / dense_int8.block_elements;
    const plane_codes = try allocator.alloc(i8, @as(usize, tokens) * columns);
    defer allocator.free(plane_codes);
    const plane_scales = try allocator.alloc(f32, @as(usize, tokens) * blocks);
    defer allocator.free(plane_scales);
    fillQ8Plane(prepared.activation, shape, tokens, plane_codes, plane_scales);
    const plane_code_bytes = std.mem.sliceAsBytes(plane_codes).len;
    const plane_host = try allocator.alloc(
        u8,
        plane_code_bytes + std.mem.sliceAsBytes(plane_scales).len,
    );
    defer allocator.free(plane_host);
    @memcpy(plane_host[0..plane_code_bytes], std.mem.sliceAsBytes(plane_codes));
    @memcpy(plane_host[plane_code_bytes..], std.mem.sliceAsBytes(plane_scales));

    const weights = try upload(&harness.stream, prepared.blob);
    defer weights.free();
    const plane = try upload(&harness.stream, plane_host);
    defer plane.free();
    const plane_code_view = viewAfter(plane, 0);
    const plane_scale_view = viewAfter(plane, plane_code_bytes);
    const out_bytes = @as(u64, tokens) * width * f32_bytes;
    const per_head = try cuda_context.DeviceBuffer.allocate(out_bytes);
    defer per_head.free();
    const grouped = try cuda_context.DeviceBuffer.allocate(out_bytes);
    defer grouped.free();

    const blocks_per_row: u64 = dense_int8.blocksPerRow(shape.k);
    for (0..heads) |head| {
        const start: u32 = @as(u32, @intCast(head)) * 2 * head_rows;
        const first: u32 = @intCast(@as(u64, head) * head_rows);
        for (0..2) |half| {
            const row: u32 = start + @as(u32, @intCast(half)) * head_rows;
            const weight = cuda_context.DeviceBuffer{
                .pointer = weights.pointer + @as(u64, row) * columns,
                .bytes = @as(u64, head_rows) * columns,
            };
            const scale_width: u64 = dense_int8.scaleBytes();
            const scales = cuda_context.DeviceBuffer{
                .pointer = weights.pointer + prepared.codes_bytes +
                    @as(u64, row) * blocks_per_row * scale_width,
                .bytes = @as(u64, head_rows) * blocks_per_row * scale_width,
            };
            try launchGemvQ8RowsMma32StagedF32x(
                &harness.kernels,
                &harness.stream,
                &weight,
                &scales,
                &plane_code_view,
                &plane_scale_view,
                &per_head,
                null,
                width,
                first,
                .{ .n = head_rows, .k = shape.k },
                tokens,
            );
        }
    }
    var head: u32 = 0;
    while (head < heads) : (head += group) {
        const start: u32 = head * 2 * head_rows;
        const first: u32 = head * head_rows;
        for (0..2) |half| {
            const row: u32 = start + @as(u32, @intCast(half)) * head_rows;
            const weight = cuda_context.DeviceBuffer{
                .pointer = weights.pointer + @as(u64, row) * columns,
                .bytes = @as(u64, span) * columns,
            };
            const scale_width: u64 = dense_int8.scaleBytes();
            const scales = cuda_context.DeviceBuffer{
                .pointer = weights.pointer + prepared.codes_bytes +
                    @as(u64, row) * blocks_per_row * scale_width,
                .bytes = @as(u64, span) * blocks_per_row * scale_width,
            };
            try launchGemvQ8RowsMma32HeadGroupF32x(
                &harness.kernels,
                &harness.stream,
                &weight,
                &scales,
                &plane_code_view,
                &plane_scale_view,
                &grouped,
                null,
                width,
                first,
                .{ .n = out_rows, .k = shape.k },
                tokens,
                head_rows,
            );
        }
    }
    try harness.stream.synchronize();

    const elements: usize = @as(usize, tokens) * width;
    const reference_host = try allocator.alloc(f32, elements);
    defer allocator.free(reference_host);
    try download(&harness.stream, &per_head, std.mem.sliceAsBytes(reference_host));
    const grouped_host = try allocator.alloc(f32, elements);
    defer allocator.free(grouped_host);
    try download(&harness.stream, &grouped, std.mem.sliceAsBytes(grouped_host));
    var differing: usize = 0;
    for (reference_host, grouped_host) |expected, got| {
        if (@as(u32, @bitCast(expected)) != @as(u32, @bitCast(got))) differing += 1;
    }
    std.debug.print(
        "  int8 head group {d} x {d} rows, m={d}: {d}/{d} words differ from " ++
            "the per-head launches\n",
        .{ group, head_rows, tokens, differing, elements },
    );
    try std.testing.expectEqual(@as(usize, 0), differing);
}

test "the head-grouped int8 tile matches the per-head launches word for word" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "gemv_q8_rows_mma32_headgroup_batched_f32x",
        std.mem.span(harness.kernels.q8_rows_mma32_headgroup_batched_f32x.name),
    );
    try std.testing.expect(harness.kernels.q8_rows_mma32_headgroup_batched_f32x.handle !=
        harness.kernels.q8_rows_mma32_batched_f32x.handle);

    // The q_proj's own geometry (`head_dim` 256 = four 64-row tiles), and a
    // partial token tile so the last tile's dead rows are covered.
    try checkQ8HeadGroupAgree(&harness, 256, 4, q8_mma_tokens + 3);
    try checkQ8HeadGroupAgree(&harness, 128, 2, q8_mma_tokens);
}

/// The **fold-free** tile's reference: one int32 accumulator over the whole row
/// of codes and one fold, `q * (weight_row_scale * activation_row_scale)`,
/// where `dotQ8MmaRow` folds once per 32-element block. The factor order is the
/// kernel's, so the comparison is an identity and not a bound.
fn dotQ8FoldfreeRow(
    activation_codes: []const i8,
    row_activation_scale: f32,
    codes: []const i8,
    row_weight_scale: f32,
) f32 {
    assert(codes.len == activation_codes.len);
    assert(codes.len > 0);

    var partial: i32 = 0;
    for (codes, activation_codes) |code, activation| {
        partial += @as(i32, code) * @as(i32, activation);
    }
    const total = @as(f32, @floatFromInt(partial)) *
        (row_weight_scale * row_activation_scale);
    assert(total == total);
    return total;
}

/// `rows` f32 activation rows quantised to int8 on one scale a row, the way
/// `gemv_q8_quantize_rows_foldfree_f32` does it: `scale = amax / 127` (or 1 for a
/// zero row), `round(x / scale)` half away from zero, saturated at +-127.
fn quantizeRowsFoldfree(
    codes: []i8,
    scales: []f32,
    source: []const f32,
    columns: u32,
    rows: u32,
) void {
    assert(codes.len == @as(usize, rows) * columns);
    assert(scales.len == rows);
    assert(source.len == codes.len);

    for (0..rows) |row| {
        const at = row * columns;
        var widest: f32 = 0.0;
        for (source[at..][0..columns]) |value| {
            widest = @max(widest, @abs(value));
        }
        const scale = dense_int8.blockScale(widest);
        scales[row] = scale;
        for (0..columns) |column| {
            codes[at + column] = dense_int8.encodeQuotient(source[at + column] / scale);
        }
    }
}

test "the fold-free int8 tile matches its own reference word for word" {
    var harness = try Harness.open();
    defer harness.close();
    defer dense_int8.setFoldfreeForTest(null);

    // The four fold-free entry points resolved, and each distinct from the
    // per-block twin it replaces: a missed export would leave the flag's arm
    // running the shipped kernel and measuring nothing.
    try std.testing.expectEqualStrings(
        "gemv_q8_rows_foldfree_batched_f32x",
        std.mem.span(harness.kernels.q8_rows_foldfree_batched_f32x.name),
    );
    try std.testing.expectEqualStrings(
        "gemv_q8_rows_foldfree_batched",
        std.mem.span(harness.kernels.q8_rows_foldfree_batched.name),
    );
    try std.testing.expect(harness.kernels.q8_rows_foldfree_batched_f32x.handle !=
        harness.kernels.q8_rows_mma32_batched_f32x.handle);
    try std.testing.expect(harness.kernels.q8_rows_foldfree_batched.handle !=
        harness.kernels.q8_rows_mma32_batched.handle);
    try std.testing.expectEqualStrings(
        "gemv_q8_quantize_rows_foldfree_f32",
        std.mem.span(harness.kernels.q8_quantize_rows_foldfree_f32.name),
    );
    try std.testing.expectEqualStrings(
        "gemv_q8_quantize_rows_foldfree_bf16",
        std.mem.span(harness.kernels.q8_quantize_rows_foldfree_bf16.name),
    );

    const allocator = std.testing.allocator;
    const shape: Shape = .{ .n = 256, .k = 128 };
    const tokens: u32 = 128;
    var weights_random = std.Random.DefaultPrng.init(0x00d2_00f1);
    var activation_random = std.Random.DefaultPrng.init(0x00d2_00f2);

    // The shipped quantisation first, as the control: the fold-free grid has to
    // be a different set of codes on the same bytes or the flag is not doing
    // anything and every assertion below would pass on the shipped path.
    dense_int8.setFoldfreeForTest(false);
    var shipped = try prepareQ8(
        allocator,
        shape,
        tokens,
        weights_random.random(),
        activation_random.random(),
    );
    defer shipped.deinit();

    dense_int8.setFoldfreeForTest(true);
    var prepared = try prepareQ8(
        allocator,
        shape,
        tokens,
        weights_random.random(),
        activation_random.random(),
    );
    defer prepared.deinit();
    try std.testing.expect(prepared.conversion.worst_ratio <=
        1.0 + dense_int8.bound_slack);
    try std.testing.expectEqual(@as(usize, shape.n), prepared.scales.len);
    try std.testing.expect(!std.mem.eql(
        u8,
        shipped.blob[0 .. @as(usize, shape.n) * shape.k],
        prepared.blob[0 .. @as(usize, shape.n) * shape.k],
    ));

    const weights = try upload(&harness.stream, prepared.blob);
    defer weights.free();
    const row_scale = viewAfter(weights, prepared.codes_bytes);

    // A `Q8_1` plane the fold-free quantiser writes: one scale a token.
    const plane_codes_values = try allocator.alloc(i8, @as(usize, tokens) * shape.k);
    defer allocator.free(plane_codes_values);
    const plane_scale_values = try allocator.alloc(f32, tokens);
    defer allocator.free(plane_scale_values);
    quantizeRowsFoldfree(
        plane_codes_values,
        plane_scale_values,
        prepared.activation,
        shape.k,
        tokens,
    );
    const plane_codes = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, tokens) * shape.k),
    );
    defer plane_codes.free();
    const plane_scales = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, tokens) * f32_bytes),
    );
    defer plane_scales.free();
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(prepared.activation));
    defer x.free();
    try launchQ8QuantizeRowsF32(
        &harness.kernels,
        &harness.stream,
        &x,
        &plane_codes,
        &plane_scales,
        shape.k,
        tokens,
    );
    try harness.stream.synchronize();

    // The quantiser's own bytes against its reference: the tile below must not
    // be judged on codes the CPU model never computed.
    const measured_codes = try allocator.alloc(i8, plane_codes_values.len);
    defer allocator.free(measured_codes);
    try download(&harness.stream, &plane_codes, std.mem.sliceAsBytes(measured_codes));
    const measured_scales = try allocator.alloc(f32, tokens);
    defer allocator.free(measured_scales);
    try download(&harness.stream, &plane_scales, std.mem.sliceAsBytes(measured_scales));
    var code_differences: u64 = 0;
    for (plane_codes_values, measured_codes) |expected, got| {
        if (expected != got) code_differences += 1;
    }
    var scale_differences: u64 = 0;
    for (plane_scale_values, measured_scales) |expected, got| {
        if (expected != got) scale_differences += 1;
    }
    std.debug.print(
        "  foldfree quantise {d}x{d} m={d}: {d} codes, {d} scales differ\n",
        .{ shape.n, shape.k, tokens, code_differences, scale_differences },
    );
    try std.testing.expectEqual(@as(u64, 0), code_differences);
    try std.testing.expectEqual(@as(u64, 0), scale_differences);

    // The **f32** product: one int32 accumulator over the whole `k`, one fold.
    const y = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, tokens) * shape.n * f32_bytes),
    );
    defer y.free();
    try launchGemvQ8RowsMmaStagedF32x(
        &harness.kernels,
        &harness.stream,
        &weights,
        &row_scale,
        &plane_codes,
        &plane_scales,
        &y,
        null,
        shape.n,
        0,
        shape,
        tokens,
    );
    try harness.stream.synchronize();
    const measured = try allocator.alloc(f32, @as(usize, tokens) * shape.n);
    defer allocator.free(measured);
    try download(&harness.stream, &y, std.mem.sliceAsBytes(measured));

    var differing: u64 = 0;
    var magnitude: f32 = 0.0;
    for (0..tokens) |token| {
        for (0..shape.n) |row| {
            const expected = dotQ8FoldfreeRow(
                plane_codes_values[token * shape.k ..][0..shape.k],
                plane_scale_values[token],
                @as([*]const i8, @ptrCast(prepared.blob.ptr))[row * shape.k ..][0..shape.k],
                prepared.scales[row],
            );
            const got = measured[token * shape.n + row];
            magnitude = @max(magnitude, @abs(expected));
            if (got != expected) differing += 1;
        }
    }
    std.debug.print(
        "  foldfree f32 {d}x{d} m={d}: {d}/{d} differ from the fold-free reference\n",
        .{ shape.n, shape.k, tokens, differing, @as(usize, tokens) * shape.n },
    );
    try std.testing.expect(magnitude > 0.0);
    try std.testing.expectEqual(@as(u64, 0), differing);

    // The **BF16** product through the same path - the GDN projections' form,
    // whose plane comes from the BF16 quantiser.
    const activation_bits = try allocator.alloc(u16, prepared.activation.len);
    defer allocator.free(activation_bits);
    for (prepared.activation, activation_bits) |value, *bits| {
        bits.* = quant.f32_to_bf16(value);
    }
    const x_bf16 = try upload(&harness.stream, std.mem.sliceAsBytes(activation_bits));
    defer x_bf16.free();
    try launchQ8QuantizeRowsBf16(
        &harness.kernels,
        &harness.stream,
        &x_bf16,
        &plane_codes,
        &plane_scales,
        shape.k,
        tokens,
    );
    try harness.stream.synchronize();
    const bf16_plane_codes = try allocator.alloc(i8, plane_codes_values.len);
    defer allocator.free(bf16_plane_codes);
    try download(&harness.stream, &plane_codes, std.mem.sliceAsBytes(bf16_plane_codes));
    const bf16_plane_scales = try allocator.alloc(f32, tokens);
    defer allocator.free(bf16_plane_scales);
    try download(&harness.stream, &plane_scales, std.mem.sliceAsBytes(bf16_plane_scales));

    const y_bf16 = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, tokens) * shape.n * bf16_bytes),
    );
    defer y_bf16.free();
    try launchGemvQ8RowsMmaStaged(
        &harness.kernels,
        &harness.stream,
        &weights,
        &row_scale,
        &plane_codes,
        &plane_scales,
        &y_bf16,
        null,
        shape.n,
        shape,
        tokens,
    );
    try harness.stream.synchronize();
    const bf16_words = try allocator.alloc(u16, @as(usize, tokens) * shape.n);
    defer allocator.free(bf16_words);
    try download(&harness.stream, &y_bf16, std.mem.sliceAsBytes(bf16_words));

    var bf16_differing: u64 = 0;
    for (0..tokens) |token| {
        for (0..shape.n) |row| {
            const expected = dotQ8FoldfreeRow(
                bf16_plane_codes[token * shape.k ..][0..shape.k],
                bf16_plane_scales[token],
                @as([*]const i8, @ptrCast(prepared.blob.ptr))[row * shape.k ..][0..shape.k],
                prepared.scales[row],
            );
            if (quant.f32_to_bf16(expected) != bf16_words[token * shape.n + row]) {
                bf16_differing += 1;
            }
        }
    }
    std.debug.print(
        "  foldfree bf16 {d}x{d} m={d}: {d}/{d} differ from the fold-free reference\n",
        .{ shape.n, shape.k, tokens, bf16_differing, @as(usize, tokens) * shape.n },
    );
    try std.testing.expectEqual(@as(u64, 0), bf16_differing);
}

/// The int8 dense tiles a throughput comparison runs on one operand set.
const Int8DenseLaunch = enum { tiled, mma, staged, wide };

/// Median nanoseconds of one launch of one int8 dense tile, one device event
/// pair per launch so the figure is the kernel's own time.
fn medianInt8LaunchNanos(
    harness: *Harness,
    launch: Int8DenseLaunch,
    weights: *const cuda_context.DeviceBuffer,
    scales: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    plane_codes: *const cuda_context.DeviceBuffer,
    plane_scales: *const cuda_context.DeviceBuffer,
    shape: Shape,
    rows: u32,
) !u64 {
    assert(rows >= q8_mma_tokens);
    assert(timing_samples > 1);

    // Warm up: loads the cubin and faults the buffers in before the samples.
    try launchInt8Dense(harness, launch, weights, scales, x, y, plane_codes, plane_scales, shape, rows);
    try harness.stream.synchronize();

    var samples: [timing_samples]u64 = undefined;
    for (&samples) |*sample| {
        const start = try cuda_context.Event.create();
        defer start.destroy();
        const end = try cuda_context.Event.create();
        defer end.destroy();

        try start.record(&harness.stream);
        try launchInt8Dense(harness, launch, weights, scales, x, y, plane_codes, plane_scales, shape, rows);
        try end.record(&harness.stream);
        try end.synchronize();
        sample.* = try cuda_context.Event.elapsed_nanoseconds(&start, &end);
    }
    return median(samples[0..]);
}

/// One int8 dense launch of `launch`'s form on the operands both are timed on.
fn launchInt8Dense(
    harness: *Harness,
    launch: Int8DenseLaunch,
    weights: *const cuda_context.DeviceBuffer,
    scales: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    plane_codes: *const cuda_context.DeviceBuffer,
    plane_scales: *const cuda_context.DeviceBuffer,
    shape: Shape,
    rows: u32,
) !void {
    assert(rows > 0);
    assert(shape.n > 0);

    switch (launch) {
        .tiled => try launchGemvQ8RowsTiledF32x(
            &harness.kernels,
            &harness.stream,
            weights,
            scales,
            x,
            null,
            y,
            null,
            shape.n,
            0,
            shape,
            rows,
        ),
        .mma => try launchGemvQ8RowsMmaF32x(
            &harness.kernels,
            &harness.stream,
            weights,
            scales,
            x,
            null,
            y,
            null,
            shape.n,
            0,
            shape,
            rows,
        ),
        .staged => try launchGemvQ8RowsMmaStagedF32x(
            &harness.kernels,
            &harness.stream,
            weights,
            scales,
            plane_codes,
            plane_scales,
            y,
            null,
            shape.n,
            0,
            shape,
            rows,
        ),
        .wide => try launchGemvQ8RowsMma32StagedF32x(
            &harness.kernels,
            &harness.stream,
            weights,
            scales,
            plane_codes,
            plane_scales,
            y,
            null,
            shape.n,
            0,
            shape,
            rows,
        ),
    }
}

// **The stale plane is the bug this arm can have**, and it is a caller bug: the
// tile reads whatever plane it is handed, so two consecutive launches over
// different planes must give different, correct products - a kernel that cached
// codes across launches, or a call site that quantised once and reused across
// token tiles, would fail here rather than in a KLD arm.
test "the staged int8 tile reads the plane it is given and not the last one" {
    var harness = try Harness.open();
    defer harness.close();

    try checkQ8MmaStagedAgree(&harness, .{ .n = 640, .k = 2560 }, q8_mma_tokens);
    try checkQ8MmaStagedAgree(&harness, .{ .n = 2560, .k = 640 }, q8_mma_tokens + 7);
    try checkQ8StagedPlaneSwap(&harness, .{ .n = 128, .k = 640 }, 2 * q8_mma_tokens);
}

/// Two token tiles in one launch, then the plane replaced and run again: both
/// launches must reproduce the reference for **their own** activations, which is
/// the whole of the invalidation contract `exec.launchQ8F32xStaged` states.
fn checkQ8StagedPlaneSwap(harness: *Harness, shape: Shape, tokens: u32) !void {
    const allocator = std.testing.allocator;
    assert(tokens == 2 * q8_mma_tokens);
    assert(shape.n % q8_mma_rows == 0);

    var weights_random = std.Random.DefaultPrng.init(0x0147_9000 + shape.n);
    var first_random = std.Random.DefaultPrng.init(0x0147_a000 + shape.n);
    var second_random = std.Random.DefaultPrng.init(0x0147_b000 + shape.n);
    var empty = std.Random.DefaultPrng.init(0x0147_c000 + shape.n);
    const columns: usize = shape.k;
    const blocks: usize = columns / dense_int8.block_elements;
    const elements: usize = @as(usize, tokens) * shape.n;

    // One weight matrix; two independent activation planes.
    var prepared = try prepareQ8(allocator, shape, tokens, weights_random.random(), empty.random());
    defer prepared.deinit();
    const weights = try upload(&harness.stream, prepared.blob);
    defer weights.free();
    const scales = viewAfter(weights, prepared.codes_bytes);
    const codes = std.mem.bytesAsSlice(i8, prepared.blob[0..prepared.codes_bytes]);

    var planes: [2][]u8 = undefined;
    var outputs: [2]cuda_context.DeviceBuffer = undefined;
    defer for (planes) |plane| allocator.free(plane);
    defer for (outputs) |output| output.free();
    for (0..2) |round| {
        const activation = try allocator.alloc(f32, @as(usize, tokens) * columns);
        defer allocator.free(activation);
        switch (round) {
            0 => fillNormal(first_random.random(), activation, activation_scale),
            else => fillNormal(second_random.random(), activation, activation_scale),
        }
        const plane_codes = try allocator.alloc(i8, @as(usize, tokens) * columns);
        defer allocator.free(plane_codes);
        const plane_scales = try allocator.alloc(f32, @as(usize, tokens) * blocks);
        defer allocator.free(plane_scales);
        fillQ8Plane(activation, shape, tokens, plane_codes, plane_scales);

        const code_bytes = std.mem.sliceAsBytes(plane_codes).len;
        planes[round] = try allocator.alloc(u8, code_bytes + std.mem.sliceAsBytes(plane_scales).len);
        @memcpy(planes[round][0..code_bytes], std.mem.sliceAsBytes(plane_codes));
        @memcpy(planes[round][code_bytes..], std.mem.sliceAsBytes(plane_scales));

        const plane = try upload(&harness.stream, planes[round]);
        defer plane.free();
        outputs[round] = try cuda_context.DeviceBuffer.allocate(
            allocBytes(@as(u64, tokens) * shape.n * f32_bytes),
        );
        try launchGemvQ8RowsMmaStagedF32x(
            &harness.kernels,
            &harness.stream,
            &weights,
            &scales,
            &plane,
            &viewAfter(plane, code_bytes),
            &outputs[round],
            null,
            shape.n,
            0,
            shape,
            tokens,
        );
        try harness.stream.synchronize();

        // Every row of this plane's own reference, for this plane's codes.
        const measured = try allocator.alloc(f32, elements);
        defer allocator.free(measured);
        try download(&harness.stream, &outputs[round], std.mem.sliceAsBytes(measured));
        var differing: u64 = 0;
        var magnitude: f32 = 0.0;
        for (0..tokens) |token| {
            for (0..shape.n) |row| {
                const expected = dotQ8MmaRow(
                    plane_codes[token * columns ..][0..columns],
                    plane_scales[token * blocks ..][0..blocks],
                    codes[row * columns ..][0..columns],
                    prepared.scales[row * blocks ..][0..blocks],
                );
                magnitude = @max(magnitude, @abs(expected));
                if (@as(u32, @bitCast(measured[token * @as(usize, shape.n) + row])) !=
                    @as(u32, @bitCast(expected))) differing += 1;
            }
        }
        std.debug.print(
            "  int8 mma staged plane {d} ({d} token tiles): {d}/{d} words differ " ++
                "from its own plane's reference\n",
            .{ round, tokens / q8_mma_tokens, differing, elements },
        );
        try std.testing.expect(magnitude > 0.0);
        try std.testing.expectEqual(@as(u64, 0), differing);
    }
    // And the two planes really are different, so the second round is not a
    // repeat of the first passing by luck.
    try std.testing.expect(!std.mem.eql(u8, planes[0], planes[1]));
}

/// Launches the shipped **64-row** K-32 int8 tile directly at `rows`, so the
/// small tile's gate can hold itself to that tile's words at the verify's row
/// counts: the dispatcher's launcher keeps the `rows >= q8_mma_tokens` contract
/// of a whole tile (the fold-free head arm at 50 rows is the one other caller,
/// and it has its own launcher).
fn launchQ8RowsMma64Entry(
    harness: *Harness,
    shape: Shape,
    rows: u32,
    f32_function: *const kernel.Function,
    f16_function: *const kernel.Function,
    weights: *const cuda_context.DeviceBuffer,
    scales: *const cuda_context.DeviceBuffer,
    plane_codes: *const cuda_context.DeviceBuffer,
    plane_scales: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    row_stride: u32,
) !void {
    assert(rows > 0);
    assert(shape.n % q8_mma_rows == 0);
    var weight_arg = weights.pointer;
    var scale_arg = scales.pointer;
    var plane_arg = plane_codes.pointer;
    var plane_scale_arg = plane_scales.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var x_rows_arg: u64 = 0;
    var y_rows_arg: u64 = 0;
    var stride_arg: c_int = @intCast(row_stride);
    var first_arg: c_int = 0;
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&plane_arg),
        @ptrCast(&plane_scale_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&x_rows_arg),
        @ptrCast(&y_rows_arg),
        @ptrCast(&stride_arg),
        @ptrCast(&first_arg),
    };
    assert(parameters.len == 12);
    try q8Function(f32_function, f16_function).launch(
        .{ gridRows(shape.n, q8_mma_rows), 1, 1 },
        .{ q8_mma_threads, 1, 1 },
        0,
        harness.stream.handle,
        parameters[0..],
    );
}

/// One shape and row count through the **small-N** int8 tile and the 64-row
/// staged tile on the same plane: the tiling is a grid and a staging change of
/// one arithmetic, so every word must be the 64-row tile's, not merely close to
/// it.
fn checkQ8SmallTileAgrees(harness: *Harness, shape: Shape, tokens: u32) !void {
    const allocator = std.testing.allocator;
    assert(tokens > 0 and tokens <= q8_small_tokens);
    assert(shape.n % q8_small_block_rows == 0);
    assert(shape.n % q8_mma_rows == 0);
    assert(shape.k % q8_small_stage_k == 0);

    var weights_random = std.Random.DefaultPrng.init(0x0200_1000 + shape.n * 31 + tokens);
    var activation_random = std.Random.DefaultPrng.init(0x0200_5000 + shape.n * 31 + tokens);
    var prepared = try prepareQ8(
        allocator,
        shape,
        tokens,
        weights_random.random(),
        activation_random.random(),
    );
    defer prepared.deinit();

    const columns: usize = shape.k;
    const blocks: usize = columns / dense_int8.block_elements;
    const elements: usize = @as(usize, tokens) * shape.n;
    const plane_codes = try allocator.alloc(i8, @as(usize, tokens) * columns);
    defer allocator.free(plane_codes);
    const plane_scales = try allocator.alloc(f32, @as(usize, tokens) * blocks);
    defer allocator.free(plane_scales);
    fillQ8Plane(prepared.activation, shape, tokens, plane_codes, plane_scales);
    const code_bytes = std.mem.sliceAsBytes(plane_codes).len;
    const plane_host = try allocator.alloc(u8, code_bytes + std.mem.sliceAsBytes(plane_scales).len);
    defer allocator.free(plane_host);
    @memcpy(plane_host[0..code_bytes], std.mem.sliceAsBytes(plane_codes));
    @memcpy(plane_host[code_bytes..], std.mem.sliceAsBytes(plane_scales));

    const weights = try upload(&harness.stream, prepared.blob);
    defer weights.free();
    const scales = viewAfter(weights, prepared.codes_bytes);
    const plane = try upload(&harness.stream, plane_host);
    defer plane.free();
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(prepared.activation));
    defer x.free();
    const out_bytes = allocBytes(@as(u64, elements) * f32_bytes);
    const staged = try cuda_context.DeviceBuffer.allocate(out_bytes);
    defer staged.free();
    const small = try cuda_context.DeviceBuffer.allocate(out_bytes);
    defer small.free();

    try launchQ8RowsMma64Entry(
        harness,
        shape,
        tokens,
        &harness.kernels.q8_rows_mma32_batched_f32x,
        &harness.kernels.q8_rows_mma32_batched_f32x_f16,
        &weights,
        &scales,
        &viewAfter(plane, 0),
        &viewAfter(plane, code_bytes),
        &staged,
        shape.n,
    );
    try launchGemvQ8RowsMmaSmallF32x(
        &harness.kernels,
        &harness.stream,
        &weights,
        &scales,
        &x,
        &small,
        shape.n,
        0,
        shape,
        tokens,
    );
    try harness.stream.synchronize();

    const reference = try allocator.alloc(f32, elements);
    defer allocator.free(reference);
    try download(&harness.stream, &staged, std.mem.sliceAsBytes(reference));
    const measured = try allocator.alloc(f32, elements);
    defer allocator.free(measured);
    try download(&harness.stream, &small, std.mem.sliceAsBytes(measured));

    var differing: u64 = 0;
    var magnitude: f32 = 0.0;
    for (reference, measured) |expected, value| {
        magnitude = @max(magnitude, @abs(expected));
        differing += @intFromBool(@as(u32, @bitCast(expected)) !=
            @as(u32, @bitCast(value)));
    }
    std.debug.print(
        "  small int8 tile {d}x{d} rows {d}: {d}/{d} words differ from the 64-row tile\n",
        .{ shape.n, shape.k, tokens, differing, elements },
    );
    try std.testing.expect(magnitude > 0.0);
    try std.testing.expectEqual(@as(u64, 0), differing);
}

/// The same claim for the **BF16** entry point (`gemv_q8_rows_mma32_small`), the
/// GDN projections' form: BF16 activation rows in, BF16 products out.
fn checkQ8SmallTileBf16Agrees(harness: *Harness, shape: Shape, tokens: u32) !void {
    const allocator = std.testing.allocator;
    assert(tokens > 0 and tokens <= q8_small_tokens);
    assert(shape.n % q8_small_block_rows == 0);
    assert(shape.n % q8_mma_rows == 0);
    assert(shape.k % q8_small_stage_k == 0);

    var weights_random = std.Random.DefaultPrng.init(0x0200_9000 + shape.n * 31 + tokens);
    var activation_random = std.Random.DefaultPrng.init(0x0200_d000 + shape.n * 31 + tokens);
    var prepared = try prepareQ8(
        allocator,
        shape,
        tokens,
        weights_random.random(),
        activation_random.random(),
    );
    defer prepared.deinit();

    // The activation the kernels read is the f32 row rounded to BF16, so the
    // plane is quantised from that same widened value.
    const columns: usize = shape.k;
    const blocks: usize = columns / dense_int8.block_elements;
    const elements: usize = @as(usize, tokens) * shape.k;
    const activation_words = try allocator.alloc(u16, elements);
    defer allocator.free(activation_words);
    const widened = try allocator.alloc(f32, elements);
    defer allocator.free(widened);
    for (prepared.activation, activation_words, widened) |value, *word, *restored| {
        word.* = quant.f32_to_bf16(value);
        restored.* = quant.bf16_to_f32(word.*);
    }
    const plane_codes = try allocator.alloc(i8, @as(usize, tokens) * columns);
    defer allocator.free(plane_codes);
    const plane_scales = try allocator.alloc(f32, @as(usize, tokens) * blocks);
    defer allocator.free(plane_scales);
    fillQ8Plane(widened, shape, tokens, plane_codes, plane_scales);
    const code_bytes = std.mem.sliceAsBytes(plane_codes).len;
    const plane_host = try allocator.alloc(u8, code_bytes + std.mem.sliceAsBytes(plane_scales).len);
    defer allocator.free(plane_host);
    @memcpy(plane_host[0..code_bytes], std.mem.sliceAsBytes(plane_codes));
    @memcpy(plane_host[code_bytes..], std.mem.sliceAsBytes(plane_scales));

    const weights = try upload(&harness.stream, prepared.blob);
    defer weights.free();
    const scales = viewAfter(weights, prepared.codes_bytes);
    const plane = try upload(&harness.stream, plane_host);
    defer plane.free();
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(activation_words));
    defer x.free();
    const out_elements: usize = @as(usize, tokens) * shape.n;
    const out_bytes = allocBytes(@as(u64, out_elements) * bf16_bytes);
    const staged = try cuda_context.DeviceBuffer.allocate(out_bytes);
    defer staged.free();
    const small = try cuda_context.DeviceBuffer.allocate(out_bytes);
    defer small.free();

    try launchQ8RowsMma64Entry(
        harness,
        shape,
        tokens,
        &harness.kernels.q8_rows_mma32_batched,
        &harness.kernels.q8_rows_mma32_batched_f16,
        &weights,
        &scales,
        &viewAfter(plane, 0),
        &viewAfter(plane, code_bytes),
        &staged,
        shape.n,
    );
    try launchGemvQ8RowsMmaSmall(
        &harness.kernels,
        &harness.stream,
        &weights,
        &scales,
        &x,
        &small,
        shape.n,
        0,
        shape,
        tokens,
    );
    try harness.stream.synchronize();

    const reference = try allocator.alloc(u16, out_elements);
    defer allocator.free(reference);
    try download(&harness.stream, &staged, std.mem.sliceAsBytes(reference));
    const measured = try allocator.alloc(u16, out_elements);
    defer allocator.free(measured);
    try download(&harness.stream, &small, std.mem.sliceAsBytes(measured));

    var differing: u64 = 0;
    var magnitude: u16 = 0;
    for (reference, measured) |expected, value| {
        magnitude = @max(magnitude, expected);
        differing += @intFromBool(expected != value);
    }
    std.debug.print(
        "  small int8 bf16 tile {d}x{d} rows {d}: {d}/{d} words differ from the 64-row tile\n",
        .{ shape.n, shape.k, tokens, differing, out_elements },
    );
    try std.testing.expect(magnitude > 0);
    try std.testing.expectEqual(@as(u64, 0), differing);
}

// The small tile is the 64-row staged tile's product word for word over the
// verify's own row counts, and its switch is the one variable it names.
test "the small int8 tile is the staged tile's product word for word" {
    try std.testing.expectEqualStrings("INFERNO_Q8_ROWS_MMA", q8_rows_mma_variable);
    if (std.posix.getenv(q8_rows_mma_variable) == null) {
        try std.testing.expect(!q8RowsMmaEnabled());
    }

    var harness = try Harness.open();
    defer harness.close();

    // The exports are loaded and are not the 64-row tile's: a cubin whose
    // exports were missed would fall through to a name the harness already had.
    try std.testing.expectEqualStrings(
        "gemv_q8_rows_mma32_small_f32x",
        std.mem.span(harness.kernels.q8_rows_mma32_small_f32x.name),
    );
    try std.testing.expectEqualStrings(
        "gemv_q8_rows_mma32_small",
        std.mem.span(harness.kernels.q8_rows_mma32_small.name),
    );
    try std.testing.expect(harness.kernels.q8_rows_mma32_small_f32x.handle !=
        harness.kernels.q8_rows_mma32_staged_f32x.handle);

    // The verify's own row counts - 2, 3, 5 and the 9 a `k = 8` window
    // verifies - at a shape whose 64-row reference is one tile, and at a wider
    // BF16-activation one.
    const rows_cases = [_]u32{ 2, 3, 5, 9 };
    for (rows_cases) |tokens| {
        try checkQ8SmallTileAgrees(&harness, .{ .n = 64, .k = 256 }, tokens);
        try checkQ8SmallTileBf16Agrees(&harness, .{ .n = 128, .k = 256 }, tokens);
    }
    // One row as well: the tile's mask is the same one at a `decodeForm(1)`
    // forward, and the rows forms keep their own launch there.
    try checkQ8SmallTileAgrees(&harness, .{ .n = 256, .k = 640 }, 1);
}

test "the int8 tensor-core tile's throughput against the FFMA tile" {
    if (!benchMode()) return error.SkipZigTest;

    var harness = try Harness.open();
    defer harness.close();

    // The shared expert's three projections at a 4,096-token chunk - the lap the
    // int8 dense arm's whole wall delta is inside - plus the GDN `in_proj_qkv`
    // shape the dense E4M3 HMMA tile is reported at, so the two tensor-core
    // numbers are one measurement apart rather than one document apart.
    const cases = [_]struct { shape: Shape, tokens: u32 }{
        .{ .shape = .{ .n = 640, .k = 2560 }, .tokens = 4096 },
        .{ .shape = .{ .n = 2560, .k = 640 }, .tokens = 4096 },
        .{ .shape = .{ .n = 10240, .k = 2560 }, .tokens = 4096 },
    };
    const allocator = std.testing.allocator;
    for (cases) |point| {
        const shape = point.shape;
        const elements: usize = @as(usize, shape.n) * shape.k;
        const source_bytes = try allocator.alloc(u8, elements * bf16_bytes);
        defer allocator.free(source_bytes);
        {
            const samples = try allocator.alloc(f32, elements);
            defer allocator.free(samples);
            var random_state = std.Random.DefaultPrng.init(0x0147_1000 + shape.n);
            fillNormal(random_state.random(), samples, weight_scale);
            const bits = std.mem.bytesAsSlice(u16, source_bytes);
            for (samples, bits) |value, *word| word.* = quant.f32_to_bf16(value);
        }
        var converted = dense_int8.Converted{};
        try dense_int8.quantise(allocator, source_bytes, shape.n, shape.k, &converted);
        defer converted.deinit(allocator);
        const blob = try packQ8Blob(allocator, converted.weights, converted.scales);
        defer allocator.free(blob);
        assert(blob.len == shape.q8RowsBytes());

        // A real activation, so nothing is timed on a denormal or a NaN plateau.
        const activation_elements: usize = @as(usize, point.tokens) * shape.k;
        const activation = try allocator.alloc(f32, activation_elements);
        defer allocator.free(activation);
        var activation_state = std.Random.DefaultPrng.init(0x0147_2000 + shape.n);
        fillNormal(activation_state.random(), activation, activation_scale);

        const weights = try upload(&harness.stream, blob);
        defer weights.free();
        const scales = viewAfter(weights, converted.weights.len);
        const x = try upload(&harness.stream, std.mem.sliceAsBytes(activation));
        defer x.free();
        const out_bytes = allocBytes(@as(u64, point.tokens) * shape.n * f32_bytes);
        const ffma = try cuda_context.DeviceBuffer.allocate(out_bytes);
        defer ffma.free();
        const mma = try cuda_context.DeviceBuffer.allocate(out_bytes);
        defer mma.free();
        const staged = try cuda_context.DeviceBuffer.allocate(out_bytes);
        defer staged.free();
        const wide = try cuda_context.DeviceBuffer.allocate(out_bytes);
        defer wide.free();

        // The staged arm's plane, quantised on the host once and timing the same
        // activation every sample reads: the win it measures is the quantisation
        // leaving the tile, and the quantiser's own launch is not in it.
        const plane_codes_host = try allocator.alloc(i8, activation_elements);
        defer allocator.free(plane_codes_host);
        const plane_scales_host = try allocator.alloc(f32, @as(usize, point.tokens) * (shape.k / dense_int8.block_elements));
        defer allocator.free(plane_scales_host);
        fillQ8Plane(activation, shape, point.tokens, plane_codes_host, plane_scales_host);
        const plane_code_bytes = std.mem.sliceAsBytes(plane_codes_host).len;
        const plane_host = try allocator.alloc(u8, plane_code_bytes + std.mem.sliceAsBytes(plane_scales_host).len);
        defer allocator.free(plane_host);
        @memcpy(plane_host[0..plane_code_bytes], std.mem.sliceAsBytes(plane_codes_host));
        @memcpy(plane_host[plane_code_bytes..], std.mem.sliceAsBytes(plane_scales_host));
        const plane = try upload(&harness.stream, plane_host);
        defer plane.free();
        const plane_code_view = viewAfter(plane, 0);
        const plane_scale_view = viewAfter(plane, plane_code_bytes);

        const ffma_nanos = try medianInt8LaunchNanos(
            &harness,
            .tiled,
            &weights,
            &scales,
            &x,
            &ffma,
            &plane_code_view,
            &plane_scale_view,
            shape,
            point.tokens,
        );
        const mma_nanos = try medianInt8LaunchNanos(
            &harness,
            .mma,
            &weights,
            &scales,
            &x,
            &mma,
            &plane_code_view,
            &plane_scale_view,
            shape,
            point.tokens,
        );
        const staged_nanos = try medianInt8LaunchNanos(
            &harness,
            .staged,
            &weights,
            &scales,
            &x,
            &staged,
            &plane_code_view,
            &plane_scale_view,
            shape,
            point.tokens,
        );
        const wide_nanos = try medianInt8LaunchNanos(
            &harness,
            .wide,
            &weights,
            &scales,
            &x,
            &wide,
            &plane_code_view,
            &plane_scale_view,
            shape,
            point.tokens,
        );
        const flops = 2.0 * @as(f64, @floatFromInt(point.tokens)) *
            @as(f64, @floatFromInt(shape.n)) * @as(f64, @floatFromInt(shape.k));
        // One flop per nanosecond is one GFLOP/s.
        const ffma_tflops = flops / @as(f64, @floatFromInt(ffma_nanos)) / 1000.0;
        const mma_tflops = flops / @as(f64, @floatFromInt(mma_nanos)) / 1000.0;
        const staged_tflops = flops / @as(f64, @floatFromInt(staged_nanos)) / 1000.0;
        const wide_tflops = flops / @as(f64, @floatFromInt(wide_nanos)) / 1000.0;
        std.debug.print(
            "int8 {d}x{d} m={d}: ffma {d:.3} ms {d:.2} TFLOP/s; inline mma {d:.3} ms " ++
                "{d:.2} TFLOP/s ({d:.1} % of 48.33); staged {d:.3} ms {d:.2} TFLOP/s " ++
                "({d:.1} % of the 48.33 priced s8 MMA, {d:.1} % of the expert path's " ++
                "27.64), {d:.2}x inline, {d:.2}x ffma; staged32 {d:.3} ms {d:.2} " ++
                "TFLOP/s ({d:.1} % of the 54.33 measured m8n8k16 ceiling, {d:.1} % of " ++
                "the 219.37 measured m16n8k32 one), {d:.2}x the K-16 staged tile\n",
            .{
                shape.n,
                shape.k,
                point.tokens,
                @as(f64, @floatFromInt(ffma_nanos)) / 1e6,
                ffma_tflops,
                @as(f64, @floatFromInt(mma_nanos)) / 1e6,
                mma_tflops,
                mma_tflops / 48.33 * 100.0,
                @as(f64, @floatFromInt(staged_nanos)) / 1e6,
                staged_tflops,
                staged_tflops / 48.33 * 100.0,
                staged_tflops / 27.64 * 100.0,
                @as(f64, @floatFromInt(mma_nanos)) / @as(f64, @floatFromInt(staged_nanos)),
                @as(f64, @floatFromInt(ffma_nanos)) / @as(f64, @floatFromInt(staged_nanos)),
                @as(f64, @floatFromInt(wide_nanos)) / 1e6,
                wide_tflops,
                wide_tflops / 54.33 * 100.0,
                wide_tflops / 219.37 * 100.0,
                @as(f64, @floatFromInt(staged_nanos)) / @as(f64, @floatFromInt(wide_nanos)),
            },
        );
        try std.testing.expect(ffma_nanos > 0);
        try std.testing.expect(mma_nanos > 0);
        try std.testing.expect(staged_nanos > 0);
        try std.testing.expect(wide_nanos > 0);
    }
}

test "the q8 launch contract is the int8 block layout's, and its byte price" {
    // One `uint4` weight load is 16 codes and one block scale covers 32 of them,
    // so `k` must be a whole number of blocks and `n` a multiple of the eight
    // lanes that share a row. The kernel's own assert is `checkQ8RowsBuffers`'s;
    // this pins the arithmetic the arena is sized from.
    try std.testing.expectEqual(@as(u32, 32), dense_int8.block_elements);
    const shape: Shape = .{ .n = 10240, .k = 2560 };
    try std.testing.expectEqual(@as(u32, 0), shape.k % dense_int8.block_elements);
    try std.testing.expectEqual(@as(u32, 0), shape.n % lanes_per_row);
    // One byte per weight plus one scale per 32: 1.125 B/element under the f32
    // arm and 1.0625 under the shipped f16 layout, against E4M3's 1 B plus one
    // f32 per row. The 6.25-12.5 % of the dense set is the whole VRAM price of
    // the format, and the arm's residency is reported from it.
    const blocks: u64 = shape.k / dense_int8.block_elements;
    try std.testing.expectEqual(
        @as(u64, 10240) * 2560 +
            @as(u64, 10240) * blocks * dense_int8.scaleBytes(),
        shape.q8RowsBytes(),
    );
    try std.testing.expect(shape.q8RowsBytes() > shape.fp8RowsBytes());
    try std.testing.expect(shape.q8RowsBytes() < shape.fp8RowsBytes() * 13 / 10);
    // And it is still under two thirds of the BF16 read it replaces, which is
    // why the format can be considered at all.
    try std.testing.expect(shape.q8RowsBytes() * 2 < shape.bf16Bytes() * 2);
}

test "a q8 launch's output extent is the width its own kernel writes" {
    // GDN `in_proj_qkv` (`n` 10240) at an arena's token bound: the two BF16 forms
    // of this family write `rows * n` BF16 words and the four f32 forms twice
    // that. One fused body took f32 for all six, so a forward whose token count
    // reached the arena's - `INFERNO_DENSE_INT8` on `perfbench`, chunk pinned at
    // 4,096 - was refused an extent the buffer half already satisfied, while
    // `qualitygate`'s 512-token forward into a 1,024-token arena passed by
    // exactly `tokens_max / tokens`.
    const shape: Shape = .{ .n = 10240, .k = 2560 };
    const tokens: u32 = 4096;
    const bf16_span = q8OutElements(tokens, shape.n, 0, shape.n) * Q8Out.bf16.bytes();
    const f32_span = q8OutElements(tokens, shape.n, 0, shape.n) * Q8Out.f32.bytes();
    try std.testing.expectEqual(
        @as(u64, tokens) * shape.n * bf16_bytes,
        bf16_span,
    );
    try std.testing.expectEqual(bf16_span * 2, f32_span);
    // The four f32 forms are the head's and the f32-activation family's, and
    // their buffers are f32-wide: the tag is the kernel's, so the extent cannot
    // be the other family's.
    try std.testing.expectEqual(f32_bytes, Q8Out.f32.bytes());
    try std.testing.expectEqual(bf16_bytes, Q8Out.bf16.bytes());
    // A row placed `first` into a wider row ends at the last element's offset.
    try std.testing.expectEqual(
        (@as(u64, tokens - 1) * 4096 + 512 + 2560) * bf16_bytes,
        q8OutElements(tokens, 4096, 512, 2560) * Q8Out.bf16.bytes(),
    );
}

test "the w8a16 launch contract is the converted layout's" {
    // The kernels assume one `uint4` of E4M3 codes is one unit, so `k` must be a
    // multiple of 16 and `n` a multiple of the eight lanes that share a row.
    try std.testing.expectEqual(@as(u32, 16), fp8_row_elems);
    const shape: Shape = .{ .n = 10240, .k = 2560 };
    try std.testing.expectEqual(
        @as(u64, 10240) * 2560 + @as(u64, 10240) * f32_bytes,
        shape.fp8RowsBytes(),
    );
    // Half the BF16 read plus one f32 per row, which is the whole point: the
    // codes are exactly half and the scales add 0.078 % of what they saved
    // (0.5008x on the model's 7,090,995,200 B of whitelisted tensors).
    try std.testing.expectEqual(
        shape.bf16Bytes() / 2 + @as(u64, 10240) * f32_bytes,
        shape.fp8RowsBytes(),
    );
    const scale_share = @as(f64, @floatFromInt(@as(u64, 10240) * f32_bytes)) /
        @as(f64, @floatFromInt(shape.bf16Bytes()));
    try std.testing.expect(scale_share < 0.001);
}

test "bf16 decode gemv matches the fp32 oracle" {
    var harness = try Harness.open();
    defer harness.close();

    const hbm = measuredHbm();
    const allocator = std.testing.allocator;
    var weights_random = std.Random.DefaultPrng.init(0x006a_0009);
    var activation_random = std.Random.DefaultPrng.init(0x006a_000a);
    const shapes = [_]Shape{
        .{ .n = 10240, .k = 2560 }, // production dense projection
        .{ .n = 2560, .k = 640 }, // small contracted extent
    };

    for (shapes) |shape| {
        var host = try prepareBf16(
            allocator,
            shape,
            weights_random.random(),
            activation_random.random(),
        );
        defer host.deinit();
        try reportCase(try runCase(&harness, &host, hbm));
        try checkNonVacuity(&host);
    }
}

test "two different activation rows give different output" {
    var harness = try Harness.open();
    defer harness.close();

    const allocator = std.testing.allocator;
    const shape: Shape = .{ .n = 512, .k = 640 };
    // Two instances with the same seed produce the same weights: a `std.Random`
    // value is an interface over shared state, so it must not be copied.
    var first_weights = std.Random.DefaultPrng.init(0x006a_000b);
    var second_weights = std.Random.DefaultPrng.init(0x006a_000b);
    var first_random = std.Random.DefaultPrng.init(0x006a_000c);
    var second_random = std.Random.DefaultPrng.init(0x006a_000d);

    var first = try prepareNvfp4(
        allocator,
        shape,
        1,
        first_weights.random(),
        first_random.random(),
    );
    defer first.deinit();
    var second = try prepareNvfp4(
        allocator,
        shape,
        1,
        second_weights.random(),
        second_random.random(),
    );
    defer second.deinit();

    // Same weights, different activations: the kernels must notice.
    try std.testing.expectEqualSlices(u8, first.blob, second.blob);
    try std.testing.expect(!std.mem.eql(f32, first.activations, second.activations));

    const hbm = measuredHbm();
    _ = try runCase(&harness, &first, hbm);
    _ = try runCase(&harness, &second, hbm);
    try std.testing.expect(!std.mem.eql(u16, first.measured, second.measured));
}

/// Accepted error of `gemv_nvfp4_f32` against the f32 oracle at the slab MoE's
/// shapes: the output is f32, so the only residual is accumulation order. The
/// kernel sums eight products per nibble word into lane accumulators and
/// reduces them with an xor tree; `ops.dot` reassociates independently, so the
/// two differ by a few f32 ulps of the row's own magnitude, not by a byte.
const slab_gemv_ratio_max: f64 = 1e-6;

test "the f32 nvfp4 gemv reproduces the oracle on the slab's own layout" {
    var harness = try Harness.open();
    defer harness.close();

    const allocator = std.testing.allocator;
    // The two matrices one routed expert multiplies: gate and up are
    // `[640, 2560]`, down is `[2560, 640]`. Between them they cover both
    // orientations the slab MoE launches.
    const shapes = [_]Shape{
        .{ .n = 640, .k = 2560 },
        .{ .n = 2560, .k = 640 },
    };
    const weight_scale_2: f32 = 1.0 / (6.0 * 448.0);
    var worst_ratio: f64 = 0.0;
    for (shapes) |shape| {
        var weights_random = std.Random.DefaultPrng.init(0x006a_0100 + shape.n);
        const random = weights_random.random();
        const original = try allocator.alloc(f32, shape.k);
        defer allocator.free(original);
        const dequantised = try allocator.alloc(f32, shape.k);
        defer allocator.free(dequantised);
        const activation = try allocator.alloc(f32, shape.k);
        defer allocator.free(activation);
        fillNormal(random, activation, activation_scale);

        const packed_bytes = @as(usize, shape.n) * (shape.k / 2);
        const scale_bytes = @as(usize, shape.n) * (shape.k / nvfp4_block_elems);
        const packed_weights = try allocator.alloc(u8, packed_bytes);
        defer allocator.free(packed_weights);
        const scales = try allocator.alloc(u8, scale_bytes);
        defer allocator.free(scales);
        const reference = try allocator.alloc(f32, shape.n);
        defer allocator.free(reference);
        const measured = try allocator.alloc(f32, shape.n);
        defer allocator.free(measured);

        // The checkpoint layout, quantised by the harness's own recipe: packed
        // nibbles row-major, one E4M3 scale per 16 weights, and the per-tensor
        // scale folded into the dequantisation exactly as `ref/ops.zig` expects.
        for (0..shape.n) |row| {
            fillNormal(random, original, weight_scale);
            quantiseNvfp4Row(
                original,
                packed_weights[row * (shape.k / 2) ..][0 .. shape.k / 2],
                scales[row * (shape.k / nvfp4_block_elems) ..][0 .. shape.k / nvfp4_block_elems],
                weight_scale_2,
            );
            quant.dequant_nvfp4_row(
                packed_weights[row * (shape.k / 2) ..][0 .. shape.k / 2],
                @ptrCast(scales[row * (shape.k / nvfp4_block_elems) ..][0 .. shape.k / nvfp4_block_elems]),
                weight_scale_2,
                dequantised,
            );
            reference[row] = ops.dot(dequantised, activation);
        }

        const weights_device = try upload(&harness.stream, packed_weights);
        defer weights_device.free();
        const scales_device = try upload(&harness.stream, scales);
        defer scales_device.free();
        const x = try upload(&harness.stream, std.mem.sliceAsBytes(activation));
        defer x.free();
        const y_bytes = @as(u64, shape.n) * f32_bytes;
        const y = try cuda_context.DeviceBuffer.allocate(allocBytes(y_bytes));
        defer y.free();

        try launchGemvNvfp4F32(
            &harness.kernels,
            &harness.stream,
            &weights_device,
            &scales_device,
            weight_scale_2,
            &x,
            &y,
            shape.n,
            shape.k,
        );
        try harness.stream.synchronize();
        try download(&harness.stream, &y, std.mem.sliceAsBytes(measured));

        var absolute: f32 = 0.0;
        var magnitude: f32 = 0.0;
        for (measured, reference) |value, expected| {
            try std.testing.expect(std.math.isFinite(value));
            absolute = @max(absolute, @abs(value - expected));
            magnitude = @max(magnitude, @abs(expected));
        }
        try std.testing.expect(magnitude > 0.0);
        const ratio = @as(f64, absolute) / @as(f64, magnitude);
        worst_ratio = @max(worst_ratio, ratio);
        std.debug.print(
            "f32 nvfp4 gemv {d}x{d}: |y|max={d:.4} abs={e:.3} rel={e:.3}\n",
            .{ shape.n, shape.k, magnitude, absolute, ratio },
        );
        try std.testing.expect(ratio <= slab_gemv_ratio_max);
    }
    std.debug.print(
        "f32 nvfp4 gemv vs the f32 oracle: worst relative error {e:.3} (bound {e:.1})\n",
        .{ worst_ratio, slab_gemv_ratio_max },
    );
}

/// Byte-for-byte comparison of `gemv_nvfp4_f32` against its decode split at one
/// shape, over the same weight bytes and the same activation row: the split
/// changes which block a row lands in and nothing else, so every output word
/// must be identical rather than close.
fn checkNvfp4F32SplitAgrees(harness: *Harness, shape: Shape) !void {
    assert(shape.n > 0);
    assert(shape.n % lanes_per_row == 0);
    assert(shape.k % 32 == 0);

    const allocator = std.testing.allocator;
    const packed_bytes = @as(usize, shape.n) * (shape.k / 2);
    const scale_bytes = @as(usize, shape.n) * (shape.k / nvfp4_block_elems);
    const packed_weights = try allocator.alloc(u8, packed_bytes);
    defer allocator.free(packed_weights);
    const scales = try allocator.alloc(u8, scale_bytes);
    defer allocator.free(scales);
    const activation = try allocator.alloc(f32, shape.k);
    defer allocator.free(activation);
    const original = try allocator.alloc(f32, shape.k);
    defer allocator.free(original);

    var random_state = std.Random.DefaultPrng.init(0x006a_0200 + shape.n);
    const random = random_state.random();
    fillNormal(random, activation, activation_scale);
    // The checkpoint's own layout, quantised by the harness's recipe, and the
    // per-tensor second-level scale exercised at its real magnitude.
    const weight_scale_2: f32 = 1.0 / (6.0 * 448.0);
    for (0..shape.n) |row| {
        fillNormal(random, original, weight_scale);
        quantiseNvfp4Row(
            original,
            packed_weights[row * (shape.k / 2) ..][0 .. shape.k / 2],
            scales[row * (shape.k / nvfp4_block_elems) ..][0 .. shape.k / nvfp4_block_elems],
            weight_scale_2,
        );
    }

    const weights_device = try upload(&harness.stream, packed_weights);
    defer weights_device.free();
    const scales_device = try upload(&harness.stream, scales);
    defer scales_device.free();
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(activation));
    defer x.free();
    const whole_bytes = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * f32_bytes),
    );
    defer whole_bytes.free();
    const split_bytes = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * f32_bytes),
    );
    defer split_bytes.free();

    try launchGemvNvfp4F32(
        &harness.kernels,
        &harness.stream,
        &weights_device,
        &scales_device,
        weight_scale_2,
        &x,
        &whole_bytes,
        shape.n,
        shape.k,
    );
    try launchGemvNvfp4F32Split(
        &harness.kernels,
        &harness.stream,
        &weights_device,
        &scales_device,
        weight_scale_2,
        &x,
        &split_bytes,
        shape.n,
        shape.k,
    );
    try harness.stream.synchronize();

    const whole = try allocator.alloc(f32, shape.n);
    defer allocator.free(whole);
    const split = try allocator.alloc(f32, shape.n);
    defer allocator.free(split);
    try download(&harness.stream, &whole_bytes, std.mem.sliceAsBytes(whole));
    try download(&harness.stream, &split_bytes, std.mem.sliceAsBytes(split));
    // Non-vacuity, two ways: the split kernel wrote its own buffer (an unwritten
    // buffer would be zeros here, and a row's dot product of 640 or 2,560
    // random terms is not), and - in the test below - the two launches resolve
    // two different device entry points, so the comparison is never one kernel
    // against itself.
    var split_magnitude: f32 = 0.0;
    for (split) |value| {
        split_magnitude = @max(split_magnitude, @abs(value));
    }
    try std.testing.expect(split_magnitude > 0.0);
    if (!std.mem.eql(u8, std.mem.sliceAsBytes(whole), std.mem.sliceAsBytes(split))) {
        var mismatches: usize = 0;
        for (whole, split) |left, right| {
            if (@as(u32, @bitCast(left)) != @as(u32, @bitCast(right))) {
                mismatches += 1;
            }
        }
        std.debug.print(
            "  FAIL nvfp4_f32 split {d} rows {d} deep: {d} of {d} differ\n",
            .{ shape.n, shape.k, mismatches, shape.n },
        );
        return error.Nvfp4F32SplitMismatch;
    }
    std.debug.print(
        "  nvfp4_f32 split {d} rows {d} deep: byte-identical to the whole-block grid " ++
            "({d} blocks vs {d})\n",
        .{
            shape.n,
            shape.k,
            gridRows(shape.n, split_rows_per_block),
            gridRows(shape.n, rows_per_block),
        },
    );
}

test "the split f32 nvfp4 gemv is bit-identical to the whole-block grid" {
    var harness = try Harness.open();
    defer harness.close();

    // The two launches must be two different kernels: `gemv_nvfp4_f32` and
    // `gemv_nvfp4_f32_split` cover 32 and 8 rows per block, and if the second
    // resolved to the first the equality below would compare a kernel with
    // itself.
    try std.testing.expectEqualStrings(
        "gemv_nvfp4_f32",
        std.mem.span(harness.kernels.nvfp4_f32.name),
    );
    try std.testing.expectEqualStrings(
        "gemv_nvfp4_f32_split",
        std.mem.span(harness.kernels.nvfp4_f32_split.name),
    );
    try std.testing.expect(harness.kernels.nvfp4_f32_split.handle !=
        harness.kernels.nvfp4_f32.handle);

    // A routed expert's two decode shapes: the 640x2560 gate and up (20 blocks
    // whole, 80 split) and the 2560x640 down (80 whole, 320 split).
    try checkNvfp4F32SplitAgrees(&harness, .{ .n = 640, .k = 2560 });
    try checkNvfp4F32SplitAgrees(&harness, .{ .n = 2560, .k = 640 });
    // 40 rows: the whole-block grid's last block is 8 of 32 rows live, so the
    // tail guard is exercised on the unsplit side of the comparison too.
    try checkNvfp4F32SplitAgrees(&harness, .{ .n = 40, .k = 2560 });
}

/// A sub-view of `buffer` beginning `offset` bytes in and `bytes` long: the
/// row views the batching test hands the single-row launcher.
fn subView(buffer: cuda_context.DeviceBuffer, offset: u64, bytes: u64) cuda_context.DeviceBuffer {
    assert(bytes > 0);
    assert(offset + bytes <= buffer.bytes);

    return .{ .pointer = buffer.pointer + offset, .bytes = bytes };
}

/// Byte-for-byte comparison of `gemv_nvfp4_f32_split` against its row-batched
/// form at one shape and `m` activation rows.
///
/// The batched launch is given a **permuted gather and a permuted scatter**:
/// batch row `i` reads activation row `source[i]` and writes destination row
/// `destination[i]`, both permutations of `0..m`, so every product the
/// single-row launches produced must appear at the row the batched one was told
/// to put it in. That is the whole claim the routed MoE's batching rests on -
/// same arithmetic per row, different launch count, same addresses - and it is
/// checked as bytes rather than a tolerance.
fn checkNvfp4F32RowsAgree(harness: *Harness, shape: Shape, m: u32) !void {
    assert(shape.n > 0);
    assert(shape.n % lanes_per_row == 0);
    assert(shape.k % 32 == 0);
    assert(m > 0);

    const allocator = std.testing.allocator;
    const packed_bytes = @as(usize, shape.n) * (shape.k / 2);
    const scale_bytes = @as(usize, shape.n) * (shape.k / nvfp4_block_elems);
    const packed_weights = try allocator.alloc(u8, packed_bytes);
    defer allocator.free(packed_weights);
    const scales = try allocator.alloc(u8, scale_bytes);
    defer allocator.free(scales);
    const rows_host = try allocator.alloc(f32, @as(usize, m) * shape.k);
    defer allocator.free(rows_host);
    const original = try allocator.alloc(f32, shape.k);
    defer allocator.free(original);

    var random_state = std.Random.DefaultPrng.init(0x006a_0300 + shape.n + m);
    const random = random_state.random();
    fillNormal(random, rows_host, activation_scale);
    const weight_scale_2: f32 = 1.0 / (6.0 * 448.0);
    for (0..shape.n) |row| {
        fillNormal(random, original, weight_scale);
        quantiseNvfp4Row(
            original,
            packed_weights[row * (shape.k / 2) ..][0 .. shape.k / 2],
            scales[row * (shape.k / nvfp4_block_elems) ..][0 .. shape.k / nvfp4_block_elems],
            weight_scale_2,
        );
    }

    // Two permutations of `0..m`, deterministically shuffled: the source one is
    // the gather a routed expert's row set really is, the destination one is
    // the scatter into `[slot][token][hidden]`.
    const source = try allocator.alloc(u32, m);
    defer allocator.free(source);
    const destination = try allocator.alloc(u32, m);
    defer allocator.free(destination);
    for (source, 0..) |*slot, index| slot.* = @intCast(index);
    for (destination, 0..) |*slot, index| slot.* = @intCast(index);
    random.shuffle(u32, source);
    random.shuffle(u32, destination);

    const weights_device = try upload(&harness.stream, packed_weights);
    defer weights_device.free();
    const scales_device = try upload(&harness.stream, scales);
    defer scales_device.free();
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(rows_host));
    defer x.free();
    const source_device = try upload(&harness.stream, std.mem.sliceAsBytes(source));
    defer source_device.free();
    const destination_device = try upload(&harness.stream, std.mem.sliceAsBytes(destination));
    defer destination_device.free();
    const row_stride: u32 = 2;
    const strided_rows = row_stride * (m - 1) + 1;
    const reference = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * m * f32_bytes),
    );
    defer reference.free();
    const batched = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * m * f32_bytes),
    );
    defer batched.free();
    const strided = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * strided_rows * f32_bytes),
    );
    defer strided.free();

    // The reference: one launch per row, exactly what the routed MoE used to
    // issue per (token, expert) pair.
    for (0..m) |index| {
        const row = subView(x, @as(u64, index) * shape.k * f32_bytes, @as(u64, shape.k) * f32_bytes);
        const out = subView(reference, @as(u64, index) * shape.n * f32_bytes, @as(u64, shape.n) * f32_bytes);
        try launchGemvNvfp4F32Split(
            &harness.kernels,
            &harness.stream,
            &weights_device,
            &scales_device,
            weight_scale_2,
            &row,
            &out,
            shape.n,
            shape.k,
        );
    }
    try launchGemvNvfp4F32SplitRows(
        &harness.kernels,
        &harness.stream,
        &weights_device,
        &scales_device,
        weight_scale_2,
        &x,
        source_device,
        &batched,
        destination_device,
        1,
        shape.n,
        shape.k,
        m,
    );
    // The `[gate | up]` interleave: no destination list, a row stride instead.
    try launchGemvNvfp4F32SplitRows(
        &harness.kernels,
        &harness.stream,
        &weights_device,
        &scales_device,
        weight_scale_2,
        &x,
        source_device,
        &strided,
        null,
        row_stride,
        shape.n,
        shape.k,
        m,
    );
    try harness.stream.synchronize();

    const reference_host = try allocator.alloc(f32, @as(usize, m) * shape.n);
    defer allocator.free(reference_host);
    const batched_host = try allocator.alloc(f32, @as(usize, m) * shape.n);
    defer allocator.free(batched_host);
    const strided_host = try allocator.alloc(f32, @as(usize, strided_rows) * shape.n);
    defer allocator.free(strided_host);
    try download(&harness.stream, &reference, std.mem.sliceAsBytes(reference_host));
    try download(&harness.stream, &batched, std.mem.sliceAsBytes(batched_host));
    try download(&harness.stream, &strided, std.mem.sliceAsBytes(strided_host));

    // Non-vacuity: the batched launch wrote its own buffer, and the rows it
    // wrote are not all the same value (a gather that ignored its index would
    // still be non-zero but would repeat one row's product).
    var magnitude: f32 = 0.0;
    for (batched_host) |value| {
        magnitude = @max(magnitude, @abs(value));
    }
    try std.testing.expect(magnitude > 0.0);
    if (m > 1) {
        try std.testing.expect(batched_host[0] != batched_host[shape.n]);
    }

    for (0..m) |index| {
        const from = @as(usize, source[index]) * shape.n;
        const to = @as(usize, destination[index]) * shape.n;
        const want = std.mem.sliceAsBytes(reference_host[from..][0..shape.n]);
        const got = std.mem.sliceAsBytes(batched_host[to..][0..shape.n]);
        if (!std.mem.eql(u8, want, got)) {
            std.debug.print(
                "  FAIL nvfp4_f32 rows {d}x{d} m={d}: row {d} -> {d} differs\n",
                .{ shape.n, shape.k, m, source[index], destination[index] },
            );
            return error.Nvfp4F32RowsMismatch;
        }
        const strided_row = @as(usize, index) * row_stride;
        const strided_want = std.mem.sliceAsBytes(strided_host[strided_row * shape.n ..][0..shape.n]);
        if (!std.mem.eql(u8, want, strided_want)) {
            std.debug.print(
                "  FAIL nvfp4_f32 rows {d}x{d} m={d}: strided row {d} differs\n",
                .{ shape.n, shape.k, m, index },
            );
            return error.Nvfp4F32RowsMismatch;
        }
    }
    std.debug.print(
        "  nvfp4_f32 rows {d}x{d} m={d}: byte-identical to {d} single-row launches " ++
            "(gathered + scattered, and strided by {d})\n",
        .{ shape.n, shape.k, m, m, row_stride },
    );
}

/// Byte-for-byte comparison of `gemv_bf16_rows` (and its f32 head form)
/// against one `gemv_bf16` launch per row, at one shape and `m` rows, under a
/// permuted gather and a permuted scatter.
fn checkBf16RowsAgree(harness: *Harness, shape: Shape, m: u32) !void {
    assert(shape.n > 0);
    assert(shape.k % lanes_per_row == 0);
    assert(m > 0);

    const allocator = std.testing.allocator;
    var random_state = std.Random.DefaultPrng.init(0x00b6_1600 + shape.n + m);
    const random = random_state.random();

    const rows_host = try allocator.alloc(f32, @as(usize, m) * shape.k);
    defer allocator.free(rows_host);
    fillNormal(random, rows_host, activation_scale);
    const x_bits = try allocator.alloc(u16, rows_host.len);
    defer allocator.free(x_bits);
    for (rows_host, x_bits) |value, *bits| {
        bits.* = quant.f32_to_bf16(value);
    }

    const weights_host = try allocator.alloc(f32, @as(usize, shape.n) * shape.k);
    defer allocator.free(weights_host);
    fillNormal(random, weights_host, weight_scale);
    const weight_bits = try allocator.alloc(u16, weights_host.len);
    defer allocator.free(weight_bits);
    for (weights_host, weight_bits) |value, *bits| {
        bits.* = quant.f32_to_bf16(value);
    }

    // Two permutations of `0..m`: the gather a projection's row set is, and
    // the scatter into a `[token][width]` accumulator.
    const source = try allocator.alloc(u32, m);
    defer allocator.free(source);
    const destination = try allocator.alloc(u32, m);
    defer allocator.free(destination);
    for (source, 0..) |*slot, index| slot.* = @intCast(index);
    for (destination, 0..) |*slot, index| slot.* = @intCast(index);
    random.shuffle(u32, source);
    random.shuffle(u32, destination);

    const weights_device = try upload(&harness.stream, std.mem.sliceAsBytes(weight_bits));
    defer weights_device.free();
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(x_bits));
    defer x.free();
    const source_device = try upload(&harness.stream, std.mem.sliceAsBytes(source));
    defer source_device.free();
    const destination_device = try upload(&harness.stream, std.mem.sliceAsBytes(destination));
    defer destination_device.free();

    const row_stride: u32 = shape.n + 5;
    const reference = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * m * bf16_bytes),
    );
    defer reference.free();
    const batched = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * m * bf16_bytes),
    );
    defer batched.free();
    const strided = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, m) * row_stride * bf16_bytes),
    );
    defer strided.free();
    // The split grid: the same gathered + scattered launch on eight rows a
    // block instead of thirty-two. Every word must be the reference's.
    const split = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * m * bf16_bytes),
    );
    defer split.free();

    for (0..m) |index| {
        const row = subView(x, @as(u64, index) * shape.k * bf16_bytes, @as(u64, shape.k) * bf16_bytes);
        const out = subView(reference, @as(u64, index) * shape.n * bf16_bytes, @as(u64, shape.n) * bf16_bytes);
        try launchGemvBf16(
            &harness.kernels,
            &harness.stream,
            &weights_device,
            &row,
            &out,
            shape.n,
            shape.k,
        );
    }
    try launchGemvBf16Rows(
        &harness.kernels,
        &harness.stream,
        &weights_device,
        &x,
        source_device,
        &batched,
        destination_device,
        1,
        shape.n,
        shape.k,
        m,
    );
    try launchGemvBf16Rows(
        &harness.kernels,
        &harness.stream,
        &weights_device,
        &x,
        source_device,
        &strided,
        null,
        row_stride,
        shape.n,
        shape.k,
        m,
    );
    try launchGemvBf16RowsSplit(
        &harness.kernels,
        &harness.stream,
        &weights_device,
        &x,
        source_device,
        &split,
        destination_device,
        1,
        shape.n,
        shape.k,
        m,
    );
    // The head's f32 form: the same product, widened where it is written.
    const head_stride: u32 = shape.n + 3;
    const head_first: u32 = 2;
    const head = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, m) * head_stride * f32_bytes),
    );
    defer head.free();
    try launchGemvBf16RowsF32(
        &harness.kernels,
        &harness.stream,
        &weights_device,
        &x,
        source_device,
        &head,
        null,
        head_stride,
        head_first,
        shape.n,
        shape.k,
        m,
    );
    try harness.stream.synchronize();

    const reference_host = try allocator.alloc(u16, @as(usize, m) * shape.n);
    defer allocator.free(reference_host);
    const batched_host = try allocator.alloc(u16, @as(usize, m) * shape.n);
    defer allocator.free(batched_host);
    const strided_host = try allocator.alloc(u16, @as(usize, m) * row_stride);
    defer allocator.free(strided_host);
    const split_host = try allocator.alloc(u16, @as(usize, m) * shape.n);
    defer allocator.free(split_host);
    const head_host = try allocator.alloc(f32, @as(usize, m) * head_stride);
    defer allocator.free(head_host);
    try download(&harness.stream, &reference, std.mem.sliceAsBytes(reference_host));
    try download(&harness.stream, &batched, std.mem.sliceAsBytes(batched_host));
    try download(&harness.stream, &strided, std.mem.sliceAsBytes(strided_host));
    try download(&harness.stream, &split, std.mem.sliceAsBytes(split_host));
    try download(&harness.stream, &head, std.mem.sliceAsBytes(head_host));

    var magnitude: u16 = 0;
    for (batched_host) |bits| magnitude = @max(magnitude, bits & 0x7fff);
    try std.testing.expect(magnitude > 0);

    for (0..m) |index| {
        const from = @as(usize, source[index]) * shape.n;
        const to = @as(usize, destination[index]) * shape.n;
        const want = std.mem.sliceAsBytes(reference_host[from..][0..shape.n]);
        const got = std.mem.sliceAsBytes(batched_host[to..][0..shape.n]);
        if (!std.mem.eql(u8, want, got)) {
            std.debug.print(
                "  FAIL bf16 rows {d}x{d} m={d}: row {d} -> {d} differs\n",
                .{ shape.n, shape.k, m, source[index], destination[index] },
            );
            return error.Bf16RowsMismatch;
        }
        const strided_row = @as(usize, index) * row_stride;
        const strided_want = std.mem.sliceAsBytes(strided_host[strided_row..][0..shape.n]);
        if (!std.mem.eql(u8, want, strided_want)) {
            std.debug.print(
                "  FAIL bf16 rows strided {d}x{d} m={d}: row {d} differs\n",
                .{ shape.n, shape.k, m, index },
            );
            return error.Bf16RowsMismatch;
        }
        const split_got = std.mem.sliceAsBytes(split_host[to..][0..shape.n]);
        if (!std.mem.eql(u8, want, split_got)) {
            std.debug.print(
                "  FAIL bf16 rows split {d}x{d} m={d}: row {d} -> {d} differs\n",
                .{ shape.n, shape.k, m, source[index], destination[index] },
            );
            return error.Bf16RowsMismatch;
        }
        // The f32 head form is the bf16 word widened exactly, `head_first`
        // elements into its own (unscattered) batch row.
        for (0..shape.n) |column| {
            const widened: f32 = @bitCast(@as(u32, reference_host[from + column]) << 16);
            const written = head_host[index * head_stride + head_first + column];
            if (@as(u32, @bitCast(widened)) != @as(u32, @bitCast(written))) {
                std.debug.print(
                    "  FAIL bf16 rows f32 {d}x{d} m={d}: row {d} column {d} differs\n",
                    .{ shape.n, shape.k, m, index, column },
                );
                return error.Bf16RowsMismatch;
            }
        }
    }
    std.debug.print(
        "  bf16 rows {d}x{d} m={d}: byte-identical to {d} single-row launches " ++
            "(gathered + scattered, strided by {d}, split grid, and f32 head form)\n",
        .{ shape.n, shape.k, m, m, row_stride },
    );
}

/// One w8a16 matrix, `m` activation rows, every form of the family launched
/// against the same operands: `m` single-row launches (the reference), the
/// row-batched form gathered and scattered, the same form written at a stride,
/// the head's f32 form, and - when `m` fills a tile - the token-tiled form.
///
/// Bit-identity is the claim, not a tolerance: the tiled form interleaves *when*
/// a token's term is added and changes nothing inside a token's own sum, and the
/// row-batched form only moves which block a row lands in. A mismatch therefore
/// names a real defect and needs no error budget to interpret.
fn checkFp8RowsAgree(harness: *Harness, shape: Shape, m: u32) !void {
    assert(shape.n > 0);
    assert(shape.k % fp8_row_elems == 0);
    assert(m > 0);

    const allocator = std.testing.allocator;
    var random_state = std.Random.DefaultPrng.init(0x0089_4400 + shape.n + m);
    const random = random_state.random();

    const rows_host = try allocator.alloc(f32, @as(usize, m) * shape.k);
    defer allocator.free(rows_host);
    fillNormal(random, rows_host, activation_scale);
    const x_bits = try allocator.alloc(u16, rows_host.len);
    defer allocator.free(x_bits);
    for (rows_host, x_bits) |value, *bits| bits.* = quant.f32_to_bf16(value);

    const elements: usize = @as(usize, shape.n) * shape.k;
    const weights_host = try allocator.alloc(u8, elements * bf16_bytes);
    defer allocator.free(weights_host);
    {
        const samples = try allocator.alloc(f32, elements);
        defer allocator.free(samples);
        fillNormal(random, samples, weight_scale);
        const bits = std.mem.bytesAsSlice(u16, weights_host);
        for (samples, bits) |value, *word| word.* = quant.f32_to_bf16(value);
    }
    var converted = dense_fp8.Converted{};
    try dense_fp8.quantise(allocator, weights_host, shape.n, shape.k, &converted);
    defer converted.deinit(allocator);
    const scale_bytes = std.mem.sliceAsBytes(converted.scales);
    const blob = try allocator.alloc(u8, converted.weights.len + scale_bytes.len);
    defer allocator.free(blob);
    @memcpy(blob[0..converted.weights.len], std.mem.sliceAsBytes(converted.weights));
    @memcpy(blob[converted.weights.len..], scale_bytes);

    const source = try allocator.alloc(u32, m);
    defer allocator.free(source);
    const destination = try allocator.alloc(u32, m);
    defer allocator.free(destination);
    for (source, 0..) |*slot, index| slot.* = @intCast(index);
    for (destination, 0..) |*slot, index| slot.* = @intCast(index);
    random.shuffle(u32, source);
    random.shuffle(u32, destination);

    const weights_device = try upload(&harness.stream, blob);
    defer weights_device.free();
    const scales_device = viewAfter(weights_device, converted.weights.len);
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(x_bits));
    defer x.free();
    const source_device = try upload(&harness.stream, std.mem.sliceAsBytes(source));
    defer source_device.free();
    const destination_device = try upload(&harness.stream, std.mem.sliceAsBytes(destination));
    defer destination_device.free();

    const row_stride: u32 = shape.n + 5;
    const reference = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * m * bf16_bytes),
    );
    defer reference.free();
    const batched = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * m * bf16_bytes),
    );
    defer batched.free();
    const strided = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, m) * row_stride * bf16_bytes),
    );
    defer strided.free();

    for (0..m) |index| {
        const row = subView(x, @as(u64, index) * shape.k * bf16_bytes, @as(u64, shape.k) * bf16_bytes);
        const out = subView(reference, @as(u64, index) * shape.n * bf16_bytes, @as(u64, shape.n) * bf16_bytes);
        try launchGemvFp8Rows(
            &harness.kernels,
            &harness.stream,
            &weights_device,
            &scales_device,
            &row,
            null,
            &out,
            null,
            1,
            shape,
            1,
        );
    }
    try launchGemvFp8Rows(
        &harness.kernels,
        &harness.stream,
        &weights_device,
        &scales_device,
        &x,
        source_device,
        &batched,
        destination_device,
        1,
        shape,
        m,
    );
    try launchGemvFp8Rows(
        &harness.kernels,
        &harness.stream,
        &weights_device,
        &scales_device,
        &x,
        source_device,
        &strided,
        null,
        row_stride,
        shape,
        m,
    );
    try harness.stream.synchronize();

    // The head's f32 form: the same bf16 word, widened where it is written.
    const head_stride: u32 = shape.n + 3;
    const head_first: u32 = 2;
    const head = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, m) * head_stride * f32_bytes),
    );
    defer head.free();
    try launchGemvFp8RowsF32(
        &harness.kernels,
        &harness.stream,
        &weights_device,
        &scales_device,
        &x,
        source_device,
        &head,
        null,
        head_stride,
        head_first,
        shape,
        m,
    );

    const tiled = if (m >= tile_tokens)
        try cuda_context.DeviceBuffer.allocate(allocBytes(@as(u64, shape.n) * m * bf16_bytes))
    else
        null;
    defer if (tiled) |buffer| buffer.free();
    const tiled_f32 = if (m >= tile_tokens)
        try cuda_context.DeviceBuffer.allocate(allocBytes(@as(u64, m) * head_stride * f32_bytes))
    else
        null;
    defer if (tiled_f32) |buffer| buffer.free();
    if (tiled) |buffer| {
        try launchGemvFp8RowsTiled(
            &harness.kernels,
            &harness.stream,
            &weights_device,
            &scales_device,
            &x,
            source_device,
            &buffer,
            destination_device,
            1,
            shape,
            m,
        );
        try launchGemvFp8RowsTiledF32(
            &harness.kernels,
            &harness.stream,
            &weights_device,
            &scales_device,
            &x,
            source_device,
            &tiled_f32.?,
            null,
            head_stride,
            head_first,
            shape,
            m,
        );
    }
    try harness.stream.synchronize();

    const reference_host = try allocator.alloc(u16, @as(usize, m) * shape.n);
    defer allocator.free(reference_host);
    const batched_host = try allocator.alloc(u16, @as(usize, m) * shape.n);
    defer allocator.free(batched_host);
    const strided_host = try allocator.alloc(u16, @as(usize, m) * row_stride);
    defer allocator.free(strided_host);
    const head_host = try allocator.alloc(f32, @as(usize, m) * head_stride);
    defer allocator.free(head_host);
    try download(&harness.stream, &reference, std.mem.sliceAsBytes(reference_host));
    try download(&harness.stream, &batched, std.mem.sliceAsBytes(batched_host));
    try download(&harness.stream, &strided, std.mem.sliceAsBytes(strided_host));
    try download(&harness.stream, &head, std.mem.sliceAsBytes(head_host));
    const tiled_host = try allocator.alloc(u16, @as(usize, m) * shape.n);
    defer allocator.free(tiled_host);
    const tiled_f32_host = try allocator.alloc(f32, @as(usize, m) * head_stride);
    defer allocator.free(tiled_f32_host);
    if (tiled) |buffer| {
        try download(&harness.stream, &buffer, std.mem.sliceAsBytes(tiled_host));
        try download(&harness.stream, &tiled_f32.?, std.mem.sliceAsBytes(tiled_f32_host));
    }

    var magnitude: u16 = 0;
    for (batched_host) |bits| magnitude = @max(magnitude, bits & 0x7fff);
    try std.testing.expect(magnitude > 0);

    for (0..m) |index| {
        const from = @as(usize, source[index]) * shape.n;
        const to = @as(usize, destination[index]) * shape.n;
        const want = std.mem.sliceAsBytes(reference_host[from..][0..shape.n]);
        if (!std.mem.eql(u8, want, std.mem.sliceAsBytes(batched_host[to..][0..shape.n]))) {
            std.debug.print(
                "  FAIL w8a16 rows {d}x{d} m={d}: row {d} -> {d} differs\n",
                .{ shape.n, shape.k, m, source[index], destination[index] },
            );
            return error.Fp8RowsMismatch;
        }
        const strided_row = @as(usize, index) * row_stride;
        if (!std.mem.eql(u8, want, std.mem.sliceAsBytes(strided_host[strided_row..][0..shape.n]))) {
            std.debug.print(
                "  FAIL w8a16 rows strided {d}x{d} m={d}: row {d} differs\n",
                .{ shape.n, shape.k, m, index },
            );
            return error.Fp8RowsMismatch;
        }
        for (0..shape.n) |column| {
            const widened: f32 = @bitCast(@as(u32, reference_host[from + column]) << 16);
            const written = head_host[index * head_stride + head_first + column];
            if (@as(u32, @bitCast(widened)) != @as(u32, @bitCast(written))) {
                std.debug.print(
                    "  FAIL w8a16 rows f32 {d}x{d} m={d}: row {d} column {d} differs\n",
                    .{ shape.n, shape.k, m, index, column },
                );
                return error.Fp8RowsMismatch;
            }
        }
        if (tiled != null) {
            const tiled_row = @as(usize, to);
            if (!std.mem.eql(u8, want, std.mem.sliceAsBytes(tiled_host[tiled_row..][0..shape.n]))) {
                std.debug.print(
                    "  FAIL w8a16 tiled {d}x{d} m={d}: row {d} -> {d} differs\n",
                    .{ shape.n, shape.k, m, source[index], destination[index] },
                );
                return error.Fp8RowsMismatch;
            }
            const tiled_head = tiled_f32_host[index * head_stride + head_first + 0];
            if (@as(u32, @bitCast(tiled_head)) !=
                @as(u32, @bitCast(head_host[index * head_stride + head_first + 0])))
            {
                std.debug.print(
                    "  FAIL w8a16 tiled f32 {d}x{d} m={d}: row {d} differs\n",
                    .{ shape.n, shape.k, m, index },
                );
                return error.Fp8RowsMismatch;
            }
        }
    }
    std.debug.print(
        "  w8a16 {d}x{d} m={d}: byte-identical to {d} single-row launches " ++
            "(gathered + scattered, strided by {d}, f32 head form{s})\n",
        .{
            shape.n,
            shape.k,
            m,
            m,
            row_stride,
            if (tiled != null) ", token-tiled form" else "",
        },
    );
}

test "the w8a16 row-batched and tiled forms are bit-identical to one launch per row" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "gemv_fp8_rows",
        std.mem.span(harness.kernels.fp8_rows.name),
    );
    try std.testing.expectEqualStrings(
        "gemv_fp8_rows_tiled",
        std.mem.span(harness.kernels.fp8_rows_tiled.name),
    );
    try std.testing.expect(harness.kernels.fp8_rows_tiled.handle !=
        harness.kernels.fp8_rows.handle);

    // One decoded row (decode), a route that half-fills a tile, one tile exactly,
    // and a whole 448-token prefill chunk of the GDN block's qkv projection.
    try checkFp8RowsAgree(&harness, .{ .n = 2560, .k = 640 }, 1);
    try checkFp8RowsAgree(&harness, .{ .n = 2560, .k = 640 }, 13);
    try checkFp8RowsAgree(&harness, .{ .n = 6144, .k = 2560 }, tile_tokens);
    try checkFp8RowsAgree(&harness, .{ .n = 6144, .k = 2560 }, tile_tokens + 7);
    try checkFp8RowsAgree(&harness, .{ .n = 6144, .k = 2560 }, 448);
}

/// Bound on the dequantising HMMA tile against the BF16 word of the f32 oracle
/// over its **own** operands.
///
/// **One BF16 step, not half of one, and the reason is the reordering.** The
/// FFMA family is held to half a step (`ulp_error_max`) because its rounding of
/// the same sum is the same sum: the output word is the nearest BF16 to a value
/// whose f32 error is ~2e-7. This tile sums the same products in a different
/// order - 16-deep MMA trees instead of eight-lane FFMA strides - and applies the
/// per-row scale once to the total instead of once per unit, so its f32 value
/// can land on the other side of a rounding boundary and the output word can move
/// by one step. That is the whole budget: `|ours - oracle_word| <= 1 step`.
const hmma_ulp_error_max: f64 = 1.0 + 1e-3;

/// What one w8a16 prefill kernel's words cost against the oracle and against the
/// other kernel's, over the same operands.
const HmmaAgreement = struct {
    /// Largest |measured - oracle| over the largest |oracle|.
    oracle_ratio: f64,
    /// Largest |measured - oracle| in BF16 steps of the oracle's own word.
    oracle_ulp: f64,
    /// Largest |hmma - ffma| over the largest |oracle|: the reordering
    /// diagnostic, reported rather than gated.
    cross_ratio: f64,
    /// Words the two kernels disagree on at all.
    cross_differing: usize,
    /// Words compared, so `cross_differing` has a denominator.
    compared: usize,
    /// Largest |oracle|, the divisor of both ratios.
    magnitude: f32,
};

/// Distance between two BF16 words in steps of `magnitude` - the largest output
/// magnitude of the shape, not the value's own.
///
/// The divisor is the largest magnitude for the reason `fp32xAgreement` gives: a
/// cancelling output near zero would make a per-element step measure the
/// cancellation instead of the kernel. One BF16 step of the largest output is
/// `2^-8` of it (7 explicit mantissa bits plus the implicit one).
fn bf16UlpDistance(measured: u16, expected: u16, magnitude: f32) f64 {
    const got: f32 = quant.bf16_to_f32(measured);
    const want: f32 = quant.bf16_to_f32(expected);
    const step: f64 = @as(f64, @max(magnitude, 1e-30)) * (1.0 / 128.0);
    return @abs(@as(f64, got) - @as(f64, want)) / step;
}

/// Runs one w8a16 prefill shape through the FFMA tile **and** the dequantising
/// HMMA tile, holds both to the f32 oracle over the dequantised weights, and
/// reports what separates them (I-133).
fn checkFp8RowsHmmaAgree(harness: *Harness, shape: Shape, tokens: u32) !void {
    assert(tokens >= hmma_tokens);
    assert(shape.k % hmma_stage_k == 0);

    const allocator = std.testing.allocator;
    var random_state = std.Random.DefaultPrng.init(0x0133_0000 + shape.n + tokens);
    const random = random_state.random();

    const elements: usize = @as(usize, shape.n) * shape.k;
    const weights_host = try allocator.alloc(u8, elements * bf16_bytes);
    defer allocator.free(weights_host);
    {
        const samples = try allocator.alloc(f32, elements);
        defer allocator.free(samples);
        fillNormal(random, samples, weight_scale);
        const bits = std.mem.bytesAsSlice(u16, weights_host);
        for (samples, bits) |value, *word| word.* = quant.f32_to_bf16(value);
    }
    var converted = dense_fp8.Converted{};
    try dense_fp8.quantise(allocator, weights_host, shape.n, shape.k, &converted);
    defer converted.deinit(allocator);
    const scale_bytes = std.mem.sliceAsBytes(converted.scales);
    const blob = try allocator.alloc(u8, converted.weights.len + scale_bytes.len);
    defer allocator.free(blob);
    @memcpy(blob[0..converted.weights.len], std.mem.sliceAsBytes(converted.weights));
    @memcpy(blob[converted.weights.len..], scale_bytes);

    const activations = try allocator.alloc(f32, @as(usize, tokens) * shape.k);
    defer allocator.free(activations);
    fillNormal(random, activations, activation_scale);
    const x_bits = try allocator.alloc(u16, activations.len);
    defer allocator.free(x_bits);
    for (activations, x_bits) |value, *bits| bits.* = quant.f32_to_bf16(value);

    const weights = try upload(&harness.stream, blob);
    defer weights.free();
    const scales = viewAfter(weights, converted.weights.len);
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(x_bits));
    defer x.free();
    const out_bytes = allocBytes(@as(u64, tokens) * shape.n * bf16_bytes);
    const ffma = try cuda_context.DeviceBuffer.allocate(out_bytes);
    defer ffma.free();
    const hmma = try cuda_context.DeviceBuffer.allocate(out_bytes);
    defer hmma.free();

    try launchGemvFp8RowsTiled(
        &harness.kernels,
        &harness.stream,
        &weights,
        &scales,
        &x,
        null,
        &ffma,
        null,
        shape.n,
        shape,
        tokens,
    );
    try launchGemvFp8RowsHmma(
        &harness.kernels,
        &harness.stream,
        &weights,
        &scales,
        &x,
        null,
        &hmma,
        null,
        shape.n,
        shape,
        tokens,
    );
    try harness.stream.synchronize();

    const ffma_host = try allocator.alloc(u16, @as(usize, tokens) * shape.n);
    defer allocator.free(ffma_host);
    const hmma_host = try allocator.alloc(u16, @as(usize, tokens) * shape.n);
    defer allocator.free(hmma_host);
    try download(&harness.stream, &ffma, std.mem.sliceAsBytes(ffma_host));
    try download(&harness.stream, &hmma, std.mem.sliceAsBytes(hmma_host));

    // The oracle: the f32 product of the dequantised weight row and the BF16
    // activation row, which is what both kernels' operands are. Built in full
    // before any comparison, because the step every figure is measured in is one
    // BF16 step of the largest output and that is not known until the end.
    const row_values = try allocator.alloc(f32, shape.k);
    defer allocator.free(row_values);
    const one: ops.MatmulShape = .{
        .rows = 1,
        .in_features = shape.k,
        .out_features = 1,
    };
    const oracle = try allocator.alloc(u16, @as(usize, tokens) * shape.n);
    defer allocator.free(oracle);
    var oracle_row = [_]f32{0.0};
    var magnitude: f32 = 0.0;
    for (0..tokens) |token| {
        const activation: []const f32 = activations[token * shape.k ..][0..shape.k];
        for (0..shape.n) |row| {
            const scale = converted.scales[row];
            for (0..shape.k) |column| {
                const index = row * @as(usize, shape.k) + column;
                row_values[column] = quant.f8_e4m3_to_f32(converted.weights[index]) * scale;
            }
            ops.matmul(activation, row_values, &oracle_row, one);
            const word = quant.f32_to_bf16(oracle_row[0]);
            oracle[token * shape.n + row] = word;
            magnitude = @max(magnitude, @abs(quant.bf16_to_f32(word)));
        }
    }
    try std.testing.expect(magnitude > 0.0);

    var agreement = HmmaAgreement{
        .oracle_ratio = 0.0,
        .oracle_ulp = 0.0,
        .cross_ratio = 0.0,
        .cross_differing = 0,
        .compared = 0,
        .magnitude = magnitude,
    };
    var ffma_ulp: f64 = 0.0;
    const divisor: f64 = @max(@as(f64, magnitude), 1e-30);
    for (oracle, 0..) |expected, at| {
        const want = quant.bf16_to_f32(expected);
        agreement.oracle_ulp = @max(
            agreement.oracle_ulp,
            bf16UlpDistance(hmma_host[at], expected, magnitude),
        );
        ffma_ulp = @max(ffma_ulp, bf16UlpDistance(ffma_host[at], expected, magnitude));
        agreement.oracle_ratio = @max(
            agreement.oracle_ratio,
            @abs(@as(f64, quant.bf16_to_f32(hmma_host[at])) - @as(f64, want)) / divisor,
        );
        const delta = @abs(
            @as(f64, quant.bf16_to_f32(hmma_host[at])) -
                @as(f64, quant.bf16_to_f32(ffma_host[at])),
        );
        agreement.cross_ratio = @max(agreement.cross_ratio, delta / divisor);
        if (hmma_host[at] != ffma_host[at]) agreement.cross_differing += 1;
        agreement.compared += 1;
    }

    std.debug.print(
        "  hmma w8a16 {d}x{d} m={d}: |y|max={e:.3}; hmma vs oracle {e:.3} ({d:.3} bf16 " ++
            "steps), ffma vs oracle {d:.3} steps; hmma vs ffma {e:.3} on {d}/{d} words\n",
        .{
            shape.n,
            shape.k,
            tokens,
            agreement.magnitude,
            agreement.oracle_ratio,
            agreement.oracle_ulp,
            ffma_ulp,
            agreement.cross_ratio,
            agreement.cross_differing,
            agreement.compared,
        },
    );

    // Non-vacuous: an all-zero product would make every ratio above free.
    try std.testing.expect(agreement.magnitude > 0.0);
    try std.testing.expect(agreement.compared == @as(usize, tokens) * shape.n);
    // The gate: the tensor-core tile reproduces the oracle's BF16 word within one
    // step, which is the strongest statement a reordered accumulation can make.
    try std.testing.expect(agreement.oracle_ulp <= hmma_ulp_error_max);
    try std.testing.expect(agreement.oracle_ratio <= dequantised_ratio_max);
    // The FFMA sibling on the same operands, so a low HMMA number cannot be an
    // artefact of this harness.
    try std.testing.expect(ffma_ulp <= hmma_ulp_error_max);
}

test "the dequantising HMMA tile reproduces the f32 oracle" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "gemv_fp8_rows_hmma",
        std.mem.span(harness.kernels.fp8_rows_hmma.name),
    );
    try std.testing.expect(harness.kernels.fp8_rows_hmma.handle !=
        harness.kernels.fp8_rows_tiled.handle);

    // Attention q's row block, one whole 64-output-row tile (640 = 10 tiles), a
    // last tile that is not full (40 rows of 64), exactly one token tile, a
    // partial one, and the GDN out projection's shape.
    try checkFp8RowsHmmaAgree(&harness, .{ .n = 256, .k = 2560 }, hmma_tokens);
    try checkFp8RowsHmmaAgree(&harness, .{ .n = 640, .k = 2560 }, hmma_tokens);
    try checkFp8RowsHmmaAgree(&harness, .{ .n = 40, .k = 2560 }, hmma_tokens + 7);
    try checkFp8RowsHmmaAgree(&harness, .{ .n = 2560, .k = 6144 }, hmma_tokens);
    if (benchMode()) {
        // The production shape this lane attacks: GDN's `in_proj_qkv`, 10240
        // rows by 2560 deep. Its oracle is 3.4 GFLOP of scalar f32, which is why
        // it is behind the bench switch rather than in the default suite.
        try checkFp8RowsHmmaAgree(&harness, .{ .n = 10240, .k = 2560 }, hmma_tokens);
        try checkFp8RowsHmmaAgree(&harness, .{ .n = 6144, .k = 2560 }, hmma_tokens + 3);
    }
}

/// Median nanoseconds of one launch of one w8a16 prefill kernel, one device
/// event pair per launch so the number is the kernel's own time.
fn medianW8a16LaunchNanos(
    harness: *Harness,
    launch: enum { tiled, hmma },
    weights: *const cuda_context.DeviceBuffer,
    scales: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    shape: Shape,
    rows: u32,
) !u64 {
    assert(rows >= hmma_tokens);
    assert(timing_samples > 1);

    // Warm up: loads the cubin and faults the buffers in before the samples.
    switch (launch) {
        .tiled => try launchGemvFp8RowsTiled(
            &harness.kernels,
            &harness.stream,
            weights,
            scales,
            x,
            null,
            y,
            null,
            shape.n,
            shape,
            rows,
        ),
        .hmma => try launchGemvFp8RowsHmma(
            &harness.kernels,
            &harness.stream,
            weights,
            scales,
            x,
            null,
            y,
            null,
            shape.n,
            shape,
            rows,
        ),
    }
    try harness.stream.synchronize();

    var samples: [timing_samples]u64 = undefined;
    for (&samples) |*sample| {
        const start = try cuda_context.Event.create();
        defer start.destroy();
        const end = try cuda_context.Event.create();
        defer end.destroy();

        try start.record(&harness.stream);
        switch (launch) {
            .tiled => try launchGemvFp8RowsTiled(
                &harness.kernels,
                &harness.stream,
                weights,
                scales,
                x,
                null,
                y,
                null,
                shape.n,
                shape,
                rows,
            ),
            .hmma => try launchGemvFp8RowsHmma(
                &harness.kernels,
                &harness.stream,
                weights,
                scales,
                x,
                null,
                y,
                null,
                shape.n,
                shape,
                rows,
            ),
        }
        try end.record(&harness.stream);
        try end.synchronize();
        sample.* = try cuda_context.Event.elapsed_nanoseconds(&start, &end);
    }
    return median(samples[0..]);
}

/// Flops one w8a16 launch performs: two per product, `rows` tokens by `n` rows by
/// `k` deep. The useful count, i.e. no padding is charged to either kernel.
fn w8a16Flops(shape: Shape, rows: u32) f64 {
    assert(shape.n > 0);
    assert(rows > 0);
    return 2.0 * @as(f64, @floatFromInt(rows)) *
        @as(f64, @floatFromInt(shape.n)) * @as(f64, @floatFromInt(shape.k));
}

test "the dequantising HMMA tile's throughput against the FFMA tile" {
    if (!benchMode()) return error.SkipZigTest;

    var harness = try Harness.open();
    defer harness.close();

    // The three shapes the GDN block launches on the w8a16 family at a 4,096-token
    // chunk, at that chunk: `in_proj_qkv`, `in_proj_z` and `out_proj`.
    const cases = [_]struct { shape: Shape, tokens: u32 }{
        .{ .shape = .{ .n = 10240, .k = 2560 }, .tokens = 4096 },
        .{ .shape = .{ .n = 6144, .k = 2560 }, .tokens = 4096 },
        .{ .shape = .{ .n = 2560, .k = 6144 }, .tokens = 4096 },
    };
    for (cases) |point| {
        const shape = point.shape;
        const elements: usize = @as(usize, shape.n) * shape.k;
        const weights_host = try std.testing.allocator.alloc(u8, elements * bf16_bytes);
        defer std.testing.allocator.free(weights_host);
        {
            const samples = try std.testing.allocator.alloc(f32, elements);
            defer std.testing.allocator.free(samples);
            var random_state = std.Random.DefaultPrng.init(0x0133_1000 + shape.n);
            fillNormal(random_state.random(), samples, weight_scale);
            const bits = std.mem.bytesAsSlice(u16, weights_host);
            for (samples, bits) |value, *word| word.* = quant.f32_to_bf16(value);
        }
        var converted = dense_fp8.Converted{};
        try dense_fp8.quantise(std.testing.allocator, weights_host, shape.n, shape.k, &converted);
        defer converted.deinit(std.testing.allocator);
        const scale_bytes = std.mem.sliceAsBytes(converted.scales);
        const blob = try std.testing.allocator.alloc(u8, converted.weights.len + scale_bytes.len);
        defer std.testing.allocator.free(blob);
        @memcpy(blob[0..converted.weights.len], std.mem.sliceAsBytes(converted.weights));
        @memcpy(blob[converted.weights.len..], scale_bytes);

        const weights = try upload(&harness.stream, blob);
        defer weights.free();
        const scales = viewAfter(weights, converted.weights.len);
        const activation_bytes = allocBytes(@as(u64, point.tokens) * shape.k * bf16_bytes);
        const x = try cuda_context.DeviceBuffer.allocate(activation_bytes);
        defer x.free();
        const out_bytes = allocBytes(@as(u64, point.tokens) * shape.n * bf16_bytes);
        const ffma = try cuda_context.DeviceBuffer.allocate(out_bytes);
        defer ffma.free();
        const hmma = try cuda_context.DeviceBuffer.allocate(out_bytes);
        defer hmma.free();

        const ffma_nanos = try medianW8a16LaunchNanos(
            &harness,
            .tiled,
            &weights,
            &scales,
            &x,
            &ffma,
            shape,
            point.tokens,
        );
        const hmma_nanos = try medianW8a16LaunchNanos(
            &harness,
            .hmma,
            &weights,
            &scales,
            &x,
            &hmma,
            shape,
            point.tokens,
        );
        const flops = w8a16Flops(shape, point.tokens);
        // One flop per nanosecond is one GFLOP/s.
        const ffma_tflops = flops / @as(f64, @floatFromInt(ffma_nanos)) / 1000.0;
        const hmma_tflops = flops / @as(f64, @floatFromInt(hmma_nanos)) / 1000.0;
        std.debug.print(
            "w8a16 {d}x{d} m={d}: ffma {d:.3} ms {d:.3} TFLOP/s ({d:.1} % of 32.9 bf16); " ++
                "hmma {d:.3} ms {d:.3} TFLOP/s ({d:.1} %), {d:.2}x\n",
            .{
                shape.n,
                shape.k,
                point.tokens,
                @as(f64, @floatFromInt(ffma_nanos)) / 1e6,
                ffma_tflops,
                ffma_tflops / 32.9 * 100.0,
                @as(f64, @floatFromInt(hmma_nanos)) / 1e6,
                hmma_tflops,
                hmma_tflops / 32.9 * 100.0,
                @as(f64, @floatFromInt(ffma_nanos)) / @as(f64, @floatFromInt(hmma_nanos)),
            },
        );
        try std.testing.expect(ffma_nanos > 0);
        try std.testing.expect(hmma_nanos > 0);
    }
}

/// One f32-activation w8a16 case: the converted blob the kernel reads, the f32
/// activation row it contracts, and both f32 references - over the dequantised
/// weights and over the checkpoint's BF16 ones.
const PreparedFp8F32x = struct {
    allocator: std.mem.Allocator,
    blob: []u8,
    /// Bytes of E4M3 codes, i.e. where the scale section starts.
    codes_bytes: u64,
    activation: []f32,
    dequantised: []f32,
    source: []f32,
    conversion: Fp8RowError,

    fn deinit(prepared: *PreparedFp8F32x) void {
        assert(prepared.blob.len > 0);
        assert(prepared.activation.len > 0);

        prepared.allocator.free(prepared.blob);
        prepared.allocator.free(prepared.activation);
        prepared.allocator.free(prepared.dequantised);
        prepared.allocator.free(prepared.source);
    }
};

/// Fills both f32 references for every output row - `ops.matmul` over the row
/// the conversion produced, and over the checkpoint's BF16 row - and returns
/// what the conversion cost, element by element.
fn fillFp32xReferences(
    allocator: std.mem.Allocator,
    shape: Shape,
    original: []const f32,
    converted: dense_fp8.Converted,
    activation: []const f32,
    dequantised: []f32,
    source: []f32,
) !Fp8RowError {
    assert(original.len == @as(usize, shape.n) * shape.k);
    assert(dequantised.len == shape.n);
    assert(source.len == shape.n);

    const row_values = try allocator.alloc(f32, shape.k);
    defer allocator.free(row_values);
    const one: ops.MatmulShape = .{
        .rows = 1,
        .in_features = shape.k,
        .out_features = 1,
    };
    var conversion = Fp8RowError{};
    for (0..shape.n) |row| {
        const scale = converted.scales[row];
        for (0..shape.k) |column| {
            const index = row * @as(usize, shape.k) + column;
            const restored = quant.f8_e4m3_to_f32(converted.weights[index]) * scale;
            row_values[column] = restored;
            conversion.add(original[index], restored, scale);
        }
        ops.matmul(activation, row_values, dequantised[row..][0..1], one);
        const checkpoint = original[row * @as(usize, shape.k) ..][0..shape.k];
        ops.matmul(activation, checkpoint, source[row..][0..1], one);
    }
    conversion.finish();
    return conversion;
}

/// Builds one f32-activation case out of BF16 weights quantised by
/// `weights/dense_fp8.zig` itself, so the bytes the kernel reads are the bytes
/// the load path writes and both references are the fp32 oracle's product over
/// those bytes (`core/src/ref/`) and over the checkpoint's matrix.
fn prepareFp8RowsF32x(
    allocator: std.mem.Allocator,
    shape: Shape,
    weights_random: std.Random,
    activation_random: std.Random,
) !PreparedFp8F32x {
    assert(shape.n > 0);
    assert(shape.k % fp8_row_elems == 0);

    const elements: usize = @as(usize, shape.n) * shape.k;
    const source_bytes = try allocator.alloc(u8, elements * bf16_bytes);
    defer allocator.free(source_bytes);
    const original = try allocator.alloc(f32, elements);
    defer allocator.free(original);
    fillNormal(weights_random, original, weight_scale);
    const source_bits = std.mem.bytesAsSlice(u16, source_bytes);
    for (original, source_bits) |*sample, *bits| {
        bits.* = quant.f32_to_bf16(sample.*);
        sample.* = quant.bf16_to_f32(bits.*);
    }

    var converted = dense_fp8.Converted{};
    try dense_fp8.quantise(allocator, source_bytes, shape.n, shape.k, &converted);
    defer converted.deinit(allocator);
    const scale_bytes = std.mem.sliceAsBytes(converted.scales);
    const blob = try allocator.alloc(u8, converted.weights.len + scale_bytes.len);
    errdefer allocator.free(blob);
    @memcpy(blob[0..converted.weights.len], std.mem.sliceAsBytes(converted.weights));
    @memcpy(blob[converted.weights.len..], scale_bytes);

    const activation = try allocator.alloc(f32, shape.k);
    errdefer allocator.free(activation);
    fillNormal(activation_random, activation, activation_scale);
    const dequantised = try allocator.alloc(f32, shape.n);
    errdefer allocator.free(dequantised);
    const source = try allocator.alloc(f32, shape.n);
    errdefer allocator.free(source);
    const conversion = try fillFp32xReferences(
        allocator,
        shape,
        original,
        converted,
        activation,
        dequantised,
        source,
    );
    assert(blob.len == shape.fp8RowsBytes());
    assert(conversion.elements == @as(u64, shape.n) * shape.k);
    return .{
        .allocator = allocator,
        .blob = blob,
        .codes_bytes = @as(u64, shape.n) * shape.k,
        .activation = activation,
        .dequantised = dequantised,
        .source = source,
        .conversion = conversion,
    };
}

/// What one f32-activation product cost against its two references.
const Fp32xAgreement = struct {
    /// Largest |measured - dequantised| over the largest |dequantised|: the
    /// kernel's own arithmetic against `ops.matmul` on identical operands.
    dequantised_ratio: f64,
    /// Largest |measured - source| over the largest |source|.
    source_ratio: f64,
    /// Root-mean-square of (measured - source) over the largest |source|. The
    /// divisor is the largest magnitude rather than each element's own, because
    /// a cancelling output near zero would make a per-element ratio measure the
    /// cancellation instead of the conversion.
    source_rms: f64,
    /// Largest |source|, the divisor of both source figures.
    magnitude: f32,
};

/// Compares a downloaded f32 product against both references.
fn fp32xAgreement(
    measured: []const f32,
    dequantised: []const f32,
    source: []const f32,
) Fp32xAgreement {
    assert(measured.len == dequantised.len);
    assert(measured.len == source.len);
    assert(measured.len > 0);

    var own_magnitude: f32 = 0.0;
    var magnitude: f32 = 0.0;
    var own_absolute: f32 = 0.0;
    var source_absolute: f32 = 0.0;
    var squares: f64 = 0.0;
    for (measured, dequantised, source) |value, restored, expected| {
        own_magnitude = @max(own_magnitude, @abs(restored));
        magnitude = @max(magnitude, @abs(expected));
        own_absolute = @max(own_absolute, @abs(value - restored));
        source_absolute = @max(source_absolute, @abs(value - expected));
        const difference = @as(f64, value) - @as(f64, expected);
        squares += difference * difference;
    }
    // A reference of all zeros would make every ratio vacuous; the callers
    // assert the magnitudes instead, so a zero cannot pass as agreement.
    const divisor: f64 = @as(f64, @max(magnitude, 1e-30));
    const own_divisor: f64 = @as(f64, @max(own_magnitude, 1e-30));
    const count: f64 = @floatFromInt(measured.len);
    const agreement = Fp32xAgreement{
        .dequantised_ratio = @as(f64, own_absolute) / own_divisor,
        .source_ratio = @as(f64, source_absolute) / divisor,
        .source_rms = @sqrt(squares / count) / divisor,
        .magnitude = magnitude,
    };
    assert(agreement.dequantised_ratio >= 0.0);
    assert(agreement.source_rms >= 0.0);
    return agreement;
}

/// Bound on `gemv_fp8_rows_f32x` against the f32 oracle over its **own**
/// operands. A dot of `k` terms accumulated in f32 carries at most `k * 2^-24`
/// of its largest term: for the 2560-wide projections that is 1.5e-4 of a term
/// of order 0.1-0.5, against outputs of order 2.5, i.e. ~1e-5 relative to the
/// largest output. 2^-10 leaves a 64x margin over that and is still three
/// orders of magnitude below what a wrong kernel costs.
const fp32x_dequantised_ratio_max: f64 = 1.0 / 1024.0;

/// Runs one shape through the f32-activation kernel and holds it to both
/// references.
fn checkFp8RowsF32xOracle(
    harness: *Harness,
    shape: Shape,
    weights_random: std.Random,
    activation_random: std.Random,
) !void {
    assert(shape.n > 0);
    assert(shape.k % fp8_row_elems == 0);

    const allocator = std.testing.allocator;
    var prepared = try prepareFp8RowsF32x(
        allocator,
        shape,
        weights_random,
        activation_random,
    );
    defer prepared.deinit();

    const weights = try upload(&harness.stream, prepared.blob);
    defer weights.free();
    const scales = viewAfter(weights, prepared.codes_bytes);
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(prepared.activation));
    defer x.free();
    const y = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * f32_bytes),
    );
    defer y.free();
    try launchGemvFp8RowsF32x(
        &harness.kernels,
        &harness.stream,
        &weights,
        &scales,
        &x,
        null,
        &y,
        null,
        shape.n,
        0,
        shape,
        1,
    );
    try harness.stream.synchronize();
    const measured = try allocator.alloc(f32, shape.n);
    defer allocator.free(measured);
    try download(&harness.stream, &y, std.mem.sliceAsBytes(measured));

    const agreement = fp32xAgreement(measured, prepared.dequantised, prepared.source);
    std.debug.print(
        "    f32x w8a16 {d}x{d}: conversion worst {e:.3} of the 2^-4 element " ++
            "bound, relative RMS {d:.4}; product |y|max={e:.3} vs the f32 " ++
            "oracle rel={e:.3}, vs the BF16 source rel={e:.3} (RMS {e:.3})\n",
        .{
            shape.n,
            shape.k,
            prepared.conversion.worst_ratio,
            prepared.conversion.rms_relative,
            agreement.magnitude,
            agreement.dequantised_ratio,
            agreement.source_ratio,
            agreement.source_rms,
        },
    );
    // The conversion on the bytes this run reads: nearest rounding cannot
    // exceed half an E4M3 step, and `dense_fp8.bound_slack` covers the one ulp
    // the `value * (1/scale)` quotient can add at an exact tie.
    try std.testing.expect(prepared.conversion.worst_ratio <=
        1.0 + dense_fp8.bound_slack);
    try std.testing.expect(prepared.conversion.rms_relative > 0.0);
    try std.testing.expect(prepared.conversion.rms_relative <= fp8_relative_rms_max);
    // The kernel against the oracle on the same operands: f32 accumulation
    // order, and nothing else.
    try std.testing.expect(agreement.magnitude > 0.0);
    try std.testing.expect(agreement.dequantised_ratio <=
        fp32x_dequantised_ratio_max);
    // What the E4M3 conversion cost the product, held to the dtype's own bound:
    // every weight is within 2^-4 of where it was, so the product's RMS error
    // is that bound times a factor the terms' independence only shrinks.
    try std.testing.expect(agreement.source_rms > 0.0);
    try std.testing.expect(agreement.source_rms <=
        @as(f64, dense_fp8.rounding_relative));
}

/// Bound on `gemv_fp8_rows_hmma_f32x` against the FFMA tile's product over the
/// same operands, relative RMS. The two-term split leaves `|x - hi - lo| <=
/// 2^-9 * 2^-9 * |x|` = 2^-18, and the two f32 accumulation orders spend a few
/// more ulp on top of it; 2^-16 is that bound with four bits of headroom, and it
/// is six orders of magnitude below the 9.03e-2 a wrong activation dtype or a
/// mis-staged term costs.
const hmma_f32x_split_rms_max: f64 = 1.0 / 65536.0;

/// `gemv_fp8_rows_hmma_f32x` against the **fp32 oracle** over one full 64-row
/// HMMA tile's operands, and against the FFMA tile's product of the same operands.
fn checkFp8RowsHmmaF32xOracle(
    harness: *Harness,
    shape: Shape,
    weights_random: std.Random,
    activation_random: std.Random,
) !void {
    assert(shape.n > 0);
    assert(shape.n % hmma_rows == 0 or shape.n >= 64);
    assert(shape.k % hmma_stage_k == 0);

    const allocator = std.testing.allocator;
    const rows: u32 = hmma_tokens;
    var prepared = try prepareFp8RowsF32x(
        allocator,
        shape,
        weights_random,
        activation_random,
    );
    defer prepared.deinit();

    // The dequantised matrix the kernel's bytes name, rebuilt from the same blob
    // the upload carries, so the oracle and the kernel read one set of weights.
    const codes = prepared.blob[0..@intCast(prepared.codes_bytes)];
    const scales = std.mem.bytesAsSlice(f32, prepared.blob[prepared.codes_bytes..]);
    const dequantised = try allocator.alloc(f32, @as(usize, shape.n) * shape.k);
    defer allocator.free(dequantised);
    for (0..shape.n) |row| {
        for (0..shape.k) |column| {
            const index = row * @as(usize, shape.k) + column;
            dequantised[index] = quant.f8_e4m3_to_f32(@enumFromInt(codes[index])) * scales[row];
        }
    }

    const activation = try allocator.alloc(f32, @as(usize, rows) * shape.k);
    defer allocator.free(activation);
    fillNormal(activation_random, activation, activation_scale);
    const expected = try allocator.alloc(f32, @as(usize, rows) * shape.n);
    defer allocator.free(expected);
    ops.matmul(activation, dequantised, expected, .{
        .rows = rows,
        .in_features = shape.k,
        .out_features = shape.n,
    });

    const weights = try upload(&harness.stream, prepared.blob);
    defer weights.free();
    const row_scales = viewAfter(weights, prepared.codes_bytes);
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(activation));
    defer x.free();
    const product_bytes = @as(u64, rows) * shape.n * f32_bytes;

    const y_hmma = try cuda_context.DeviceBuffer.allocate(allocBytes(product_bytes));
    defer y_hmma.free();
    try launchGemvFp8RowsHmmaF32x(
        &harness.kernels,
        &harness.stream,
        &weights,
        &row_scales,
        &x,
        null,
        &y_hmma,
        null,
        shape.n,
        0,
        shape,
        rows,
    );
    const y_ffma = try cuda_context.DeviceBuffer.allocate(allocBytes(product_bytes));
    defer y_ffma.free();
    try launchGemvFp8RowsTiledF32x(
        &harness.kernels,
        &harness.stream,
        &weights,
        &row_scales,
        &x,
        null,
        &y_ffma,
        null,
        shape.n,
        0,
        shape,
        rows,
    );
    try harness.stream.synchronize();

    const measured = try allocator.alloc(f32, @as(usize, rows) * shape.n);
    defer allocator.free(measured);
    const ffma = try allocator.alloc(f32, @as(usize, rows) * shape.n);
    defer allocator.free(ffma);
    try download(&harness.stream, &y_hmma, std.mem.sliceAsBytes(measured));
    try download(&harness.stream, &y_ffma, std.mem.sliceAsBytes(ffma));

    const agreement = fp32xAgreement(measured, expected, expected);
    var magnitude: f32 = 0.0;
    var absolute: f32 = 0.0;
    var squares: f64 = 0.0;
    for (measured, ffma) |value, reference| {
        magnitude = @max(magnitude, @abs(reference));
        absolute = @max(absolute, @abs(value - reference));
        const difference = @as(f64, value) - @as(f64, reference);
        squares += difference * difference;
    }
    const divisor: f64 = @as(f64, @max(magnitude, 1e-30));
    const count: f64 = @floatFromInt(measured.len);
    const split_rms: f64 = @sqrt(squares / count) / divisor;
    const split_ratio: f64 = @as(f64, absolute) / divisor;
    std.debug.print(
        "    hmma f32x {d}x{d} x {d} rows: vs the f32 oracle rel={e:.3} " ++ "(max {e:.3}), vs the FFMA tile RMS {e:.3} max {e:.3}\n",
        .{
            shape.n,
            shape.k,
            rows,
            agreement.dequantised_ratio,
            agreement.magnitude,
            split_rms,
            split_ratio,
        },
    );
    try std.testing.expect(agreement.magnitude > 0.0);
    try std.testing.expect(agreement.dequantised_ratio <=
        fp32x_dequantised_ratio_max);
    try std.testing.expect(magnitude > 0.0);
    try std.testing.expect(split_rms > 0.0);
    try std.testing.expect(split_rms <= hmma_f32x_split_rms_max);
}

test "the f32-activation HMMA tile matches the fp32 oracle over a token tile" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "gemv_fp8_rows_hmma_f32x",
        std.mem.span(harness.kernels.fp8_rows_hmma_f32x.name),
    );
    try std.testing.expect(harness.kernels.fp8_rows_hmma_f32x.handle !=
        harness.kernels.fp8_rows_tiled_f32x.handle);

    var weights_random = std.Random.DefaultPrng.init(0x0135_0001);
    var activation_random = std.Random.DefaultPrng.init(0x0135_0002);
    // The family's extents, at the widths the oracle can afford in a test: the
    // attention head half (`q_proj`, 576 of the family's 756 launches), the
    // shared expert's gate/up and down, and `o_proj`'s 2560 x 2560.
    const shapes = [_]Shape{
        .{ .n = 128, .k = 2560 }, // attention q head half
        .{ .n = 640, .k = 2560 }, // shared expert gate/up tile
        .{ .n = 2560, .k = 640 }, // shared expert down
    };
    for (shapes) |shape| {
        try checkFp8RowsHmmaF32xOracle(
            &harness,
            shape,
            weights_random.random(),
            activation_random.random(),
        );
    }
}

test "the f32-activation w8a16 gemv matches the fp32 oracle" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "gemv_fp8_rows_f32x",
        std.mem.span(harness.kernels.fp8_rows_f32x.name),
    );
    try std.testing.expectEqualStrings(
        "gemv_fp8_rows_tiled_f32x",
        std.mem.span(harness.kernels.fp8_rows_tiled_f32x.name),
    );
    try std.testing.expect(harness.kernels.fp8_rows_f32x.handle !=
        harness.kernels.fp8_rows.handle);

    var weights_random = std.Random.DefaultPrng.init(0x0092_0011);
    var activation_random = std.Random.DefaultPrng.init(0x0092_0012);
    // The five shape classes the whitelist's f32-activation tensors hold, at
    // their real extents: attention q/k/v/o, all three shared_* and the GDN
    // block's three projections.
    const shapes = [_]Shape{
        .{ .n = 10240, .k = 2560 }, // GDN in_proj_qkv
        .{ .n = 6144, .k = 2560 }, // GDN in_proj_z, attention q_proj
        .{ .n = 2560, .k = 6144 }, // attention o_proj, GDN out_proj
        .{ .n = 640, .k = 2560 }, // shared expert gate/up
        .{ .n = 2560, .k = 640 }, // shared expert down
    };
    for (shapes) |shape| {
        try checkFp8RowsF32xOracle(
            &harness,
            shape,
            weights_random.random(),
            activation_random.random(),
        );
    }
}

/// Byte-for-byte comparison of the **interleaved-block** form against one launch
/// per head and half, over the model's own `q_proj` extents: the claim is that a
/// row's word does not depend on which launch carried it, so the two paths must
/// agree to the bit and not merely to a tolerance.
fn checkQHeadsF32xSplit(harness: *Harness, heads: u32, head_dim: u32, k: u32) !void {
    assert(heads > 0 and head_dim > 0 and k > 0);

    const allocator = std.testing.allocator;
    const width: u32 = heads * head_dim;
    const shape = Shape{ .n = 2 * width, .k = k };
    var weights_random = std.Random.DefaultPrng.init(0x0092_3100 + shape.n + k);
    var activation_random = std.Random.DefaultPrng.init(0x0092_3101 + shape.n + k);
    var prepared = try prepareFp8RowsF32x(
        allocator,
        shape,
        weights_random.random(),
        activation_random.random(),
    );
    defer prepared.deinit();

    const weights = try upload(&harness.stream, prepared.blob);
    defer weights.free();
    const scales = viewAfter(weights, prepared.codes_bytes);
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(prepared.activation));
    defer x.free();
    const eager_query = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, width) * f32_bytes),
    );
    defer eager_query.free();
    const eager_gate = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, width) * f32_bytes),
    );
    defer eager_gate.free();
    const split_query = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, width) * f32_bytes),
    );
    defer split_query.free();
    const split_gate = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, width) * f32_bytes),
    );
    defer split_gate.free();

    // Eager: the two launches per head the forward used to issue, each a
    // `head_dim`-row block of the same matrix, one where `projectBlock` puts it.
    const block_shape = Shape{ .n = head_dim, .k = k };
    for (0..heads) |head| {
        const start: u64 = @as(u64, head) * 2 * head_dim;
        const query_weight = viewAfter(weights, start * k);
        const gate_weight = viewAfter(weights, (start + head_dim) * k);
        try launchGemvFp8RowsF32x(
            &harness.kernels,
            &harness.stream,
            &query_weight,
            &viewAfter(scales, start * f32_bytes),
            &x,
            null,
            &eager_query,
            null,
            width,
            @intCast(head * head_dim),
            block_shape,
            1,
        );
        try launchGemvFp8RowsF32x(
            &harness.kernels,
            &harness.stream,
            &gate_weight,
            &viewAfter(scales, (start + head_dim) * f32_bytes),
            &x,
            null,
            &eager_gate,
            null,
            width,
            @intCast(head * head_dim),
            block_shape,
            1,
        );
    }
    // Grouped: one launch for all `2 * heads` blocks.
    try launchGemvFp8QSplitF32x(
        &harness.kernels,
        &harness.stream,
        &weights,
        &scales,
        &x,
        &split_query,
        &split_gate,
        shape,
        head_dim,
    );
    try harness.stream.synchronize();

    const expected_query = try allocator.alloc(f32, width);
    defer allocator.free(expected_query);
    const expected_gate = try allocator.alloc(f32, width);
    defer allocator.free(expected_gate);
    const measured_query = try allocator.alloc(f32, width);
    defer allocator.free(measured_query);
    const measured_gate = try allocator.alloc(f32, width);
    defer allocator.free(measured_gate);
    try download(&harness.stream, &eager_query, std.mem.sliceAsBytes(expected_query));
    try download(&harness.stream, &eager_gate, std.mem.sliceAsBytes(expected_gate));
    try download(&harness.stream, &split_query, std.mem.sliceAsBytes(measured_query));
    try download(&harness.stream, &split_gate, std.mem.sliceAsBytes(measured_gate));

    std.debug.print(
        "    qsplit {d} heads x {d} dim, k {d}: query y[0]={e:.3}, gate y[0]={e:.3}\n",
        .{ heads, head_dim, k, expected_query[0], expected_gate[0] },
    );
    // Not all zeros: an all-zero matrix would make every comparison vacuous.
    var magnitude: f32 = 0;
    for (expected_query) |value| magnitude = @max(magnitude, @abs(value));
    try std.testing.expect(magnitude > 0);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected_query), std.mem.sliceAsBytes(measured_query));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected_gate), std.mem.sliceAsBytes(measured_gate));
}

test "the interleaved-block f32x gemv is bit-identical to one launch per head and half" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "gemv_fp8_qsplit_f32x",
        std.mem.span(harness.kernels.fp8_qsplit_f32x.name),
    );
    // The model's own extents: 24 heads of 128 rows over a 2560-wide residual.
    try checkQHeadsF32xSplit(&harness, 24, 128, 2560);
    // A head count that does not fill a block and one whose blocks do not fill
    // the last grid block, so the padding path is compared too.
    try checkQHeadsF32xSplit(&harness, 3, 64, 640);
}

/// The device side of the same batching: 48 launches of a two-block grid against
/// one launch that carries all 96 blocks, on the same buffers, timed with events
/// on the same stream.
///
/// Why this is measured at all: the host audit says the family cost 1,176 us of
/// *host* launch time and the clean wall moved 5.2 ms, so the host term cannot be
/// the whole story. Consecutive kernels on one stream do not overlap, so 576
/// two-block launches a token pay a launch's issue and tail each; the paired
/// timing here is what says whether that is where the rest of the wall went. It
/// is a kernel-level measurement, not a step measurement, and it is quoted as
/// such.
fn timeQHeadsF32x(harness: *Harness, heads: u32, head_dim: u32, k: u32) !void {
    assert(heads > 0 and head_dim > 0 and k > 0);

    const allocator = std.testing.allocator;
    const width: u32 = heads * head_dim;
    const shape = Shape{ .n = 2 * width, .k = k };
    var weights_random = std.Random.DefaultPrng.init(0x0092_3300 + shape.n + k);
    var activation_random = std.Random.DefaultPrng.init(0x0092_3301 + shape.n + k);
    var prepared = try prepareFp8RowsF32x(allocator, shape, weights_random.random(), activation_random.random());
    defer prepared.deinit();

    const weights = try upload(&harness.stream, prepared.blob);
    defer weights.free();
    const scales = viewAfter(weights, prepared.codes_bytes);
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(prepared.activation));
    defer x.free();
    const query = try cuda_context.DeviceBuffer.allocate(allocBytes(@as(u64, width) * f32_bytes));
    defer query.free();
    const gate = try cuda_context.DeviceBuffer.allocate(allocBytes(@as(u64, width) * f32_bytes));
    defer gate.free();

    const block_shape = Shape{ .n = head_dim, .k = k };
    const rounds = 16;
    var eager_ns: u64 = 0;
    var grouped_ns: u64 = 0;
    var round: usize = 0;
    while (round < rounds) : (round += 1) {
        var start = try cuda_context.Event.create();
        defer start.destroy();
        var end = try cuda_context.Event.create();
        defer end.destroy();
        try start.record(&harness.stream);
        for (0..heads) |head| {
            const begin: u64 = @as(u64, head) * 2 * head_dim;
            try launchGemvFp8RowsF32x(
                &harness.kernels,
                &harness.stream,
                &viewAfter(weights, begin * k),
                &viewAfter(scales, begin * f32_bytes),
                &x,
                null,
                &query,
                null,
                width,
                @intCast(head * head_dim),
                block_shape,
                1,
            );
            try launchGemvFp8RowsF32x(
                &harness.kernels,
                &harness.stream,
                &viewAfter(weights, (begin + head_dim) * k),
                &viewAfter(scales, (begin + head_dim) * f32_bytes),
                &x,
                null,
                &gate,
                null,
                width,
                @intCast(head * head_dim),
                block_shape,
                1,
            );
        }
        try end.record(&harness.stream);
        try end.synchronize();
        eager_ns += try cuda_context.Event.elapsed_nanoseconds(&start, &end);

        var grouped_start = try cuda_context.Event.create();
        defer grouped_start.destroy();
        var grouped_end = try cuda_context.Event.create();
        defer grouped_end.destroy();
        try grouped_start.record(&harness.stream);
        try launchGemvFp8QSplitF32x(
            &harness.kernels,
            &harness.stream,
            &weights,
            &scales,
            &x,
            &query,
            &gate,
            shape,
            head_dim,
        );
        try grouped_end.record(&harness.stream);
        try grouped_end.synchronize();
        grouped_ns += try cuda_context.Event.elapsed_nanoseconds(&grouped_start, &grouped_end);
    }

    const eager_us = @as(f64, @floatFromInt(eager_ns)) / (@as(f64, @floatFromInt(rounds)) * 1e3);
    const grouped_us = @as(f64, @floatFromInt(grouped_ns)) / (@as(f64, @floatFromInt(rounds)) * 1e3);
    std.debug.print(
        "    qsplit device time, {d} heads x {d} dim, k {d}: {d} launches {d:.2} us vs 1 launch {d:.2} us = {d:.2}x\n",
        .{ heads, head_dim, k, 2 * heads, eager_us, grouped_us, eager_us / grouped_us },
    );
    try std.testing.expect(grouped_us > 0);
    try std.testing.expect(grouped_us < eager_us);
}

test "the interleaved-block form costs less device time than one launch per head" {
    var harness = try Harness.open();
    defer harness.close();

    // The model's own extents, which is the case the decode step runs.
    try timeQHeadsF32x(&harness, 24, 128, 2560);
}

/// Byte-for-byte comparison of the **interleaved-block** int8 form against one
/// launch per head and half: the claim is that a row's word does not depend on
/// which launch carried it, so the two paths must agree to the bit and not
/// merely to a tolerance. This is the Q8 checkpoint's decode `q_proj`, whose
/// per-head loop issued 48 launches of an 8-block grid for one matrix.
fn checkQHeadsQ8Split(harness: *Harness, heads: u32, head_dim: u32, k: u32) !void {
    assert(heads > 0 and head_dim > 0 and k > 0);

    const allocator = std.testing.allocator;
    const width: u32 = heads * head_dim;
    const shape = Shape{ .n = 2 * width, .k = k };
    var weights_random = std.Random.DefaultPrng.init(0x0092_3400 + shape.n + k);
    var activation_random = std.Random.DefaultPrng.init(0x0092_3401 + shape.n + k);
    var prepared = try prepareQ8(
        allocator,
        shape,
        1,
        weights_random.random(),
        activation_random.random(),
    );
    defer prepared.deinit();

    const weights = try upload(&harness.stream, prepared.blob);
    defer weights.free();
    const scales = viewAfter(weights, prepared.codes_bytes);
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(prepared.activation));
    defer x.free();
    const eager_query = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, width) * f32_bytes),
    );
    defer eager_query.free();
    const eager_gate = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, width) * f32_bytes),
    );
    defer eager_gate.free();
    const split_query = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, width) * f32_bytes),
    );
    defer split_query.free();
    const split_gate = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, width) * f32_bytes),
    );
    defer split_gate.free();

    // Eager: the two launches per head the forward used to issue, each a
    // `head_dim`-row block of the same matrix, one where `projectBlock` puts it.
    const blocks_per_row: u64 = @as(u64, k) / dense_int8.block_elements;
    const block_shape = Shape{ .n = head_dim, .k = k };
    for (0..heads) |head| {
        const start: u64 = @as(u64, head) * 2 * head_dim;
        try launchGemvQ8RowsF32x(
            &harness.kernels,
            &harness.stream,
            &viewAfter(weights, start * @as(u64, k)),
            &viewAfter(scales, start * blocks_per_row * dense_int8.scaleBytes()),
            &x,
            null,
            &eager_query,
            null,
            width,
            @intCast(head * head_dim),
            block_shape,
            1,
            null,
        );
        try launchGemvQ8RowsF32x(
            &harness.kernels,
            &harness.stream,
            &viewAfter(weights, (start + head_dim) * @as(u64, k)),
            &viewAfter(scales, (start + head_dim) * blocks_per_row * dense_int8.scaleBytes()),
            &x,
            null,
            &eager_gate,
            null,
            width,
            @intCast(head * head_dim),
            block_shape,
            1,
            null,
        );
    }
    // Grouped: one launch for all `2 * heads` blocks.
    try launchGemvQ8QSplitF32x(
        &harness.kernels,
        &harness.stream,
        &weights,
        &scales,
        &x,
        &split_query,
        &split_gate,
        shape,
        head_dim,
    );
    try harness.stream.synchronize();

    const expected_query = try allocator.alloc(f32, width);
    defer allocator.free(expected_query);
    const expected_gate = try allocator.alloc(f32, width);
    defer allocator.free(expected_gate);
    const measured_query = try allocator.alloc(f32, width);
    defer allocator.free(measured_query);
    const measured_gate = try allocator.alloc(f32, width);
    defer allocator.free(measured_gate);
    try download(&harness.stream, &eager_query, std.mem.sliceAsBytes(expected_query));
    try download(&harness.stream, &eager_gate, std.mem.sliceAsBytes(expected_gate));
    try download(&harness.stream, &split_query, std.mem.sliceAsBytes(measured_query));
    try download(&harness.stream, &split_gate, std.mem.sliceAsBytes(measured_gate));

    std.debug.print(
        "    q8 qsplit {d} heads x {d} dim, k {d}: query y[0]={e:.3}, gate y[0]={e:.3}\n",
        .{ heads, head_dim, k, expected_query[0], expected_gate[0] },
    );
    // Not all zeros: an all-zero matrix would make every comparison vacuous.
    var magnitude: f32 = 0;
    for (expected_query) |value| magnitude = @max(magnitude, @abs(value));
    for (expected_gate) |value| magnitude = @max(magnitude, @abs(value));
    try std.testing.expect(magnitude > 0);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected_query), std.mem.sliceAsBytes(measured_query));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected_gate), std.mem.sliceAsBytes(measured_gate));
}

test "the interleaved-block int8 gemv is bit-identical to one launch per head and half" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "gemv_q8_qsplit_f32x",
        std.mem.span(harness.kernels.q8_qsplit_f32x.name),
    );
    // The model's own extents: 24 heads of 256 rows over a 2560-wide residual -
    // the decode `q_proj` whose 48 launches this replaces.
    try checkQHeadsQ8Split(&harness, 24, 256, 2560);
    // A head dim that does not fill a grid block of 32 rows and a head count
    // whose blocks do not fill the last one, so the padding path is compared too.
    try checkQHeadsQ8Split(&harness, 3, 24, 640);
    // The row-batched form at the verify's row counts, against the same eager
    // launches the single-row form is compared to.
    try std.testing.expectEqualStrings(
        "gemv_q8_qsplit_f32x_rows",
        std.mem.span(harness.kernels.q8_qsplit_f32x_rows.name),
    );
    try checkQHeadsQ8SplitRows(&harness, 24, 256, 2560, 2);
    try checkQHeadsQ8SplitRows(&harness, 24, 256, 2560, 5);
    try checkQHeadsQ8SplitRows(&harness, 3, 24, 640, 3);
}

/// Byte-for-byte comparison of `gemv_q8_rows_shared_f32` against one
/// `gemv_q8_rows_f32` launch a row, over the head's layout: a padded row
/// stride and a nonzero `y_first`, as `state.logits` is the whole vocabulary
/// wide and this rank's band starts at its own offset.
fn checkQ8RowsSharedAgrees(harness: *Harness, shape: Shape, rows: u32) !void {
    assert(rows > 1 and rows <= shared_tokens_max);
    assert(shape.n > 0 and shape.k > 0);

    const allocator = std.testing.allocator;
    var weights_random = std.Random.DefaultPrng.init(0x0092_3800 + shape.n + shape.k);
    var activation_random = std.Random.DefaultPrng.init(0x0092_3801 +
        shape.n + shape.k + rows);
    var prepared = try prepareQ8(
        allocator,
        shape,
        rows,
        weights_random.random(),
        activation_random.random(),
    );
    defer prepared.deinit();

    const weights = try upload(&harness.stream, prepared.blob);
    defer weights.free();
    const scales = viewAfter(weights, prepared.codes_bytes);
    // The head reads BF16 activation rows: round once on the host so both
    // forms contract the same words.
    const activation_words = try allocator.alloc(u16, @as(usize, rows) * shape.k);
    defer allocator.free(activation_words);
    for (activation_words, prepared.activation) |*word, value| {
        word.* = quant.f32_to_bf16(value);
    }
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(activation_words));
    defer x.free();

    // A padded stride that keeps every row's destination 16-byte aligned (the
    // launch contract's `vector_alignment`) and a nonzero `y_first`.
    const row_stride: u32 = shape.n + 8;
    const y_first: u32 = 4;
    const total: u64 = @as(u64, rows) * row_stride * f32_bytes;
    const eager = try cuda_context.DeviceBuffer.allocate(allocBytes(total));
    defer eager.free();
    const shared = try cuda_context.DeviceBuffer.allocate(allocBytes(total));
    defer shared.free();

    // Eager: the row-batched launch the decode step ships, one row a launch.
    for (0..rows) |row| {
        const at: u64 = @as(u64, row);
        const x_row = subView(
            x,
            at * shape.k * bf16_bytes,
            @as(u64, shape.k) * bf16_bytes,
        );
        const y_row = subView(
            eager,
            at * row_stride * f32_bytes,
            @as(u64, row_stride) * f32_bytes,
        );
        try launchGemvQ8RowsF32(
            &harness.kernels,
            &harness.stream,
            &weights,
            &scales,
            &x_row,
            null,
            &y_row,
            null,
            row_stride,
            y_first,
            shape,
            1,
        );
    }
    try launchGemvQ8RowsSharedF32(
        &harness.kernels,
        &harness.stream,
        &weights,
        &scales,
        &x,
        &shared,
        row_stride,
        y_first,
        shape,
        rows,
    );
    try harness.stream.synchronize();

    const expected = try allocator.alloc(f32, @intCast(@as(u64, rows) * row_stride));
    defer allocator.free(expected);
    const measured = try allocator.alloc(f32, expected.len);
    defer allocator.free(measured);
    try download(&harness.stream, &eager, std.mem.sliceAsBytes(expected));
    try download(&harness.stream, &shared, std.mem.sliceAsBytes(measured));

    // Only the columns either form writes are compared: the pad between the
    // band's last column and the row stride is nobody's.
    var differing: usize = 0;
    var written: usize = 0;
    for (0..rows) |row| {
        const base = row * row_stride + y_first;
        for (0..shape.n) |column| {
            const index = base + column;
            written += 1;
            if (@as(u32, @bitCast(expected[index])) !=
                @as(u32, @bitCast(measured[index])))
            {
                differing += 1;
            }
        }
    }
    std.debug.print(
        "    q8 rows shared {d}x{d} rows={d}: {d} of {d} words differ" ++
            " (row0 first: {e} vs {e})\n",
        .{
            shape.n,
            shape.k,
            rows,
            differing,
            written,
            expected[y_first],
            measured[y_first],
        },
    );
    try std.testing.expectEqual(@as(usize, 0), differing);
}

/// Byte-for-byte comparison of `gemv_q8_rows_shared` against one
/// `launchGemvQ8Rows` a row, at a projection's layout: BF16 activation rows
/// and BF16 products at a padded, 16-byte-aligned row stride and a nonzero
/// `y_first`.
fn checkQ8RowsSharedBf16Agrees(harness: *Harness, shape: Shape, rows: u32) !void {
    assert(rows > 1 and rows <= shared_tokens_max);
    assert(shape.n > 0 and shape.k > 0);

    const allocator = std.testing.allocator;
    var weights_random = std.Random.DefaultPrng.init(0x0092_3900 + shape.n + shape.k);
    var activation_random = std.Random.DefaultPrng.init(0x0092_3901 +
        shape.n + shape.k + rows);
    var prepared = try prepareQ8(
        allocator,
        shape,
        rows,
        weights_random.random(),
        activation_random.random(),
    );
    defer prepared.deinit();

    const weights = try upload(&harness.stream, prepared.blob);
    defer weights.free();
    const scales = viewAfter(weights, prepared.codes_bytes);
    const activation_words = try allocator.alloc(u16, @as(usize, rows) * shape.k);
    defer allocator.free(activation_words);
    for (activation_words, prepared.activation) |*word, value| {
        word.* = quant.f32_to_bf16(value);
    }
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(activation_words));
    defer x.free();

    const row_stride: u32 = shape.n + 16;
    // `launchGemvQ8Rows` has no `y_first` (always column 0 of the destination
    // it is handed), so the eager row view starts at the column the shared
    // form's `y_first` names; a bf16 destination needs it 16-byte aligned.
    const y_first: u32 = 8;
    const total: u64 = @as(u64, rows) * row_stride * bf16_bytes;
    const eager = try cuda_context.DeviceBuffer.allocate(allocBytes(total));
    defer eager.free();
    const shared = try cuda_context.DeviceBuffer.allocate(allocBytes(total));
    defer shared.free();

    // Eager: the row-batched launch a prefill or a decode step ships, one row
    // a launch.
    for (0..rows) |row| {
        const at: u64 = @as(u64, row);
        const x_row = subView(
            x,
            at * shape.k * bf16_bytes,
            @as(u64, shape.k) * bf16_bytes,
        );
        const y_row = subView(
            eager,
            at * row_stride * bf16_bytes + @as(u64, y_first) * bf16_bytes,
            @as(u64, row_stride - y_first) * bf16_bytes,
        );
        try launchGemvQ8Rows(
            &harness.kernels,
            &harness.stream,
            &weights,
            &scales,
            &x_row,
            null,
            &y_row,
            null,
            row_stride,
            shape,
            1,
            null,
        );
    }
    try launchGemvQ8RowsShared(
        &harness.kernels,
        &harness.stream,
        &weights,
        &scales,
        &x,
        &shared,
        row_stride,
        y_first,
        shape,
        rows,
    );
    try harness.stream.synchronize();

    const expected = try allocator.alloc(u16, @intCast(@as(u64, rows) * row_stride));
    defer allocator.free(expected);
    const measured = try allocator.alloc(u16, expected.len);
    defer allocator.free(measured);
    try download(&harness.stream, &eager, std.mem.sliceAsBytes(expected));
    try download(&harness.stream, &shared, std.mem.sliceAsBytes(measured));

    var differing: usize = 0;
    var written: usize = 0;
    for (0..rows) |row| {
        const base = row * row_stride + y_first;
        for (0..shape.n) |column| {
            const index = base + column;
            written += 1;
            if (expected[index] != measured[index]) differing += 1;
        }
    }
    std.debug.print(
        "    q8 rows shared bf16 {d}x{d} rows={d}: {d} of {d} words differ\n",
        .{ shape.n, shape.k, rows, differing, written },
    );
    try std.testing.expectEqual(@as(usize, 0), differing);
}

test "the shared-band bf16 rows gemv is bit-identical to one launch per row" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "gemv_q8_rows_shared",
        std.mem.span(harness.kernels.q8_rows_shared.name),
    );
    // The GDN projections' shapes at the verify's row counts: `in_proj_z`.
    try checkQ8RowsSharedBf16Agrees(&harness, .{ .n = 1536, .k = 640 }, 2);
    try checkQ8RowsSharedBf16Agrees(&harness, .{ .n = 1536, .k = 640 }, 4);
    try checkQ8RowsSharedBf16Agrees(&harness, .{ .n = 1536, .k = 640 }, 5);
    try checkQ8RowsSharedBf16Agrees(&harness, .{ .n = 1536, .k = 640 }, 6);
    try checkQ8RowsSharedBf16Agrees(&harness, .{ .n = 1536, .k = 640 }, 9);
    // A width that does not fill the last grid block, so the padding path is
    // compared as well.
    try checkQ8RowsSharedBf16Agrees(&harness, .{ .n = 200, .k = 128 }, 3);
    try checkQ8RowsSharedBf16Agrees(&harness, .{ .n = 200, .k = 128 }, 9);
    // The wide-shape three-row entry (`shape.n > shared_m3_wide_min_n`), with
    // a last block that is partial.
    try checkQ8RowsSharedBf16Agrees(&harness, .{ .n = shared_m3_wide_min_n + 8, .k = 160 }, 3);
}

/// Byte-for-byte comparison of `gemv_q8_qsplit_f32x_shared` against the
/// row-batched `launchGemvQ8QSplitF32xRows` it replaces at a decode-form row
/// count - which is itself the per-head, per-half launches' word
/// (`the interleaved-block int8 gemv is bit-identical to one launch per head
/// and half`).
fn checkQ8QSplitF32xSharedAgrees(
    harness: *Harness,
    heads: u32,
    head_dim: u32,
    k: u32,
    rows: u32,
) !void {
    try checkQ8QSplitF32xSharedOneForm(harness, heads, head_dim, k, rows, false);
}

/// The same comparison for the two-rows-a-lane shared band
/// (`launchGemvQ8QSplitF32xSharedRows2`) against the row-batched launch.
fn checkQ8QSplitF32xSharedRows2Agrees(
    harness: *Harness,
    heads: u32,
    head_dim: u32,
    k: u32,
    rows: u32,
) !void {
    try checkQ8QSplitF32xSharedOneForm(harness, heads, head_dim, k, rows, true);
}

fn checkQ8QSplitF32xSharedOneForm(
    harness: *Harness,
    heads: u32,
    head_dim: u32,
    k: u32,
    rows: u32,
    two_rows_a_lane: bool,
) !void {
    assert(heads > 0 and head_dim > 0 and k > 0);
    assert(rows > 1 and rows <= shared_tokens_max);

    const allocator = std.testing.allocator;
    const width: u32 = heads * head_dim;
    const shape = Shape{ .n = 2 * width, .k = k };
    var weights_random = std.Random.DefaultPrng.init(0x0092_3b00 + shape.n + k + rows);
    var activation_random = std.Random.DefaultPrng.init(0x0092_3b01 + shape.n + k);
    var prepared = try prepareQ8(
        allocator,
        shape,
        rows,
        weights_random.random(),
        activation_random.random(),
    );
    defer prepared.deinit();

    const weights = try upload(&harness.stream, prepared.blob);
    defer weights.free();
    const scales = viewAfter(weights, prepared.codes_bytes);
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(prepared.activation));
    defer x.free();
    const total: u64 = @as(u64, rows) * width * f32_bytes;
    const row_batched_query = try cuda_context.DeviceBuffer.allocate(allocBytes(total));
    defer row_batched_query.free();
    const row_batched_gate = try cuda_context.DeviceBuffer.allocate(allocBytes(total));
    defer row_batched_gate.free();
    const shared_query = try cuda_context.DeviceBuffer.allocate(allocBytes(total));
    defer shared_query.free();
    const shared_gate = try cuda_context.DeviceBuffer.allocate(allocBytes(total));
    defer shared_gate.free();

    try launchGemvQ8QSplitF32xRows(
        &harness.kernels,
        &harness.stream,
        &weights,
        &scales,
        &x,
        &row_batched_query,
        &row_batched_gate,
        shape,
        head_dim,
        rows,
        width,
    );
    if (two_rows_a_lane) {
        try launchGemvQ8QSplitF32xSharedRows2(
            &harness.kernels,
            &harness.stream,
            &weights,
            &scales,
            &x,
            &shared_query,
            &shared_gate,
            shape,
            head_dim,
            rows,
            width,
        );
    } else {
        try launchGemvQ8QSplitF32xShared(
            &harness.kernels,
            &harness.stream,
            &weights,
            &scales,
            &x,
            &shared_query,
            &shared_gate,
            shape,
            head_dim,
            rows,
            width,
        );
    }
    try harness.stream.synchronize();

    const expected = try allocator.alloc(f32, @intCast(@as(u64, rows) * width));
    defer allocator.free(expected);
    const measured = try allocator.alloc(f32, expected.len);
    defer allocator.free(measured);
    const sides = [_][2]*const cuda_context.DeviceBuffer{
        .{ &row_batched_query, &shared_query },
        .{ &row_batched_gate, &shared_gate },
    };
    for (sides, 0..) |side, side_index| {
        try download(&harness.stream, side[0], std.mem.sliceAsBytes(expected));
        try download(&harness.stream, side[1], std.mem.sliceAsBytes(measured));
        var differing: usize = 0;
        for (expected, measured) |left, right| {
            if (@as(u32, @bitCast(left)) != @as(u32, @bitCast(right))) {
                differing += 1;
            }
        }
        std.debug.print(
            "    q8 qsplit shared{s} {s} heads={d} head_dim={d} k={d} rows={d}: " ++
                "{d} of {d} words differ\n",
            .{
                if (two_rows_a_lane) " rows2" else "",
                if (side_index == 0) "query" else "gate",
                heads,
                head_dim,
                k,
                rows,
                differing,
                expected.len,
            },
        );
        try std.testing.expectEqual(@as(usize, 0), differing);
    }
}

test "the shared-band qsplit gemv is bit-identical to the row-batched launch" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "gemv_q8_qsplit_f32x_shared",
        std.mem.span(harness.kernels.q8_qsplit_f32x_shared.name),
    );
    // The model's own `q_proj`: 24 heads of 256 rows over a 2,560-wide
    // residual, at the verify's row counts; and a small shape whose blocks do
    // not fill the last one.
    try checkQ8QSplitF32xSharedAgrees(&harness, 24, 256, 2560, 2);
    try checkQ8QSplitF32xSharedAgrees(&harness, 24, 256, 2560, 4);
    try checkQ8QSplitF32xSharedAgrees(&harness, 24, 256, 2560, 5);
    try checkQ8QSplitF32xSharedAgrees(&harness, 24, 256, 2560, 6);
    try checkQ8QSplitF32xSharedAgrees(&harness, 24, 256, 2560, 9);
    try checkQ8QSplitF32xSharedAgrees(&harness, 3, 24, 640, 3);
    try checkQ8QSplitF32xSharedAgrees(&harness, 3, 24, 640, 9);
}

test "the two-row-a-lane q_proj gemv is bit-identical to the shared-band launch" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "gemv_q8_qsplit_f32x_shared_rows2",
        std.mem.span(harness.kernels.q8_qsplit_f32x_shared_rows2.name),
    );
    // The model's own `q_proj` at the verify's row counts; and a shape whose
    // rows do not fill the last 64-row block.
    try checkQ8QSplitF32xSharedRows2Agrees(&harness, 24, 256, 2560, 2);
    try checkQ8QSplitF32xSharedRows2Agrees(&harness, 24, 256, 2560, 3);
    try checkQ8QSplitF32xSharedRows2Agrees(&harness, 24, 256, 2560, 5);
    try checkQ8QSplitF32xSharedRows2Agrees(&harness, 24, 256, 2560, 9);
    try checkQ8QSplitF32xSharedRows2Agrees(&harness, 3, 24, 640, 3);
    try checkQ8QSplitF32xSharedRows2Agrees(&harness, 3, 24, 640, 9);
}

/// Byte-for-byte comparison of `gemv_q8_rows_f32x_split` against the
/// whole-block grid of the same product (`launchGemvQ8RowsF32x`).
fn checkQ8RowsF32xSplitAgrees(harness: *Harness, shape: Shape, rows: u32) !void {
    assert(shape.n > 0 and shape.k > 0);
    assert(rows > 0);

    const allocator = std.testing.allocator;
    var weights_random = std.Random.DefaultPrng.init(0x0092_3c00 + shape.n + shape.k + rows);
    var activation_random = std.Random.DefaultPrng.init(0x0092_3c01 + shape.n + shape.k);
    var prepared = try prepareQ8(
        allocator,
        shape,
        rows,
        weights_random.random(),
        activation_random.random(),
    );
    defer prepared.deinit();

    const weights = try upload(&harness.stream, prepared.blob);
    defer weights.free();
    const scales = viewAfter(weights, prepared.codes_bytes);
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(prepared.activation));
    defer x.free();
    // A padded row stride and a nonzero `y_first`, as `state.stream_out` is the
    // whole residual wide and this rank's rows start at its own offset.
    const row_stride: u32 = shape.n + 8;
    const y_first: u32 = 4;
    const total: u64 = @as(u64, rows) * row_stride * f32_bytes;
    const whole = try cuda_context.DeviceBuffer.allocate(allocBytes(total));
    defer whole.free();
    const split = try cuda_context.DeviceBuffer.allocate(allocBytes(total));
    defer split.free();

    try launchGemvQ8RowsF32x(
        &harness.kernels,
        &harness.stream,
        &weights,
        &scales,
        &x,
        null,
        &whole,
        null,
        row_stride,
        y_first,
        shape,
        rows,
        null,
    );
    try launchGemvQ8RowsF32xSplit(
        &harness.kernels,
        &harness.stream,
        &weights,
        &scales,
        &x,
        null,
        &split,
        null,
        row_stride,
        y_first,
        shape,
        rows,
        null,
    );
    try harness.stream.synchronize();

    const expected = try allocator.alloc(f32, @intCast(@as(u64, rows) * row_stride));
    defer allocator.free(expected);
    const measured = try allocator.alloc(f32, expected.len);
    defer allocator.free(measured);
    try download(&harness.stream, &whole, std.mem.sliceAsBytes(expected));
    try download(&harness.stream, &split, std.mem.sliceAsBytes(measured));

    var differing: usize = 0;
    var written: usize = 0;
    for (0..rows) |row| {
        const base = row * row_stride + y_first;
        for (0..shape.n) |column| {
            const index = base + column;
            written += 1;
            if (@as(u32, @bitCast(expected[index])) !=
                @as(u32, @bitCast(measured[index])))
            {
                differing += 1;
            }
        }
    }
    std.debug.print(
        "    q8 rows f32x split {d}x{d} rows={d}: {d} of {d} words differ\n",
        .{ shape.n, shape.k, rows, differing, written },
    );
    try std.testing.expectEqual(@as(usize, 0), differing);
}

/// Launches one **named** shared-band rows entry (`rows2` or `rows2_8`)
/// directly at `rows` - the gate that pins both grids needs a row count the
/// dispatcher never sends them (`rows` 1 keeps the row-batched launch), and the
/// dispatcher's launcher asserts its own `rows > 1` contract.
fn launchQ8RowsF32xSharedEntry(
    harness: *Harness,
    shape: Shape,
    rows: u32,
    span: u32,
    threads: u32,
    f32_function: *const kernel.Function,
    f16_function: *const kernel.Function,
    weights: *const cuda_context.DeviceBuffer,
    scales: *const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
    row_stride: u32,
    y_first: u32,
) !void {
    assert(rows > 0 and rows <= shared_tokens_max);
    assert(span > 0 and threads > 0);
    var weight_arg = weights.pointer;
    var scale_arg = scales.pointer;
    var x_arg = x.pointer;
    var y_arg = y.pointer;
    var n_arg: c_int = @intCast(shape.n);
    var k_arg: c_int = @intCast(shape.k);
    var rows_arg: c_int = @intCast(rows);
    var stride_arg: c_int = @intCast(row_stride);
    var first_arg: c_int = @intCast(y_first);
    var parameters = [_]?*anyopaque{
        @ptrCast(&weight_arg),
        @ptrCast(&scale_arg),
        @ptrCast(&x_arg),
        @ptrCast(&y_arg),
        @ptrCast(&n_arg),
        @ptrCast(&k_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&stride_arg),
        @ptrCast(&first_arg),
    };
    assert(parameters.len == 9);
    try q8Function(f32_function, f16_function).launch(
        .{ 1, gridRows(shape.n, span), 1 },
        .{ threads, 1, 1 },
        0,
        harness.stream.handle,
        parameters[0..],
    );
}

/// Byte-for-byte comparison of a shared-band rows entry against the
/// row-batched `launchGemvQ8RowsF32x` it stands in for, into a padded row stride
/// at a nonzero `y_first`. `span` 0 launches through the dispatcher's own
/// launcher (`gemv_q8_rows_f32x_shared_rows2_8`); anything else launches the
/// named pair directly at that span and thread count.
fn checkQ8RowsF32xSharedRows2Agrees(harness: *Harness, shape: Shape, rows: u32) !void {
    return checkQ8RowsF32xSharedSpanAgrees(harness, shape, rows, 0, 0, null, null);
}

fn checkQ8RowsF32xSharedSpanAgrees(
    harness: *Harness,
    shape: Shape,
    rows: u32,
    span: u32,
    threads: u32,
    f32_function: ?*const kernel.Function,
    f16_function: ?*const kernel.Function,
) !void {
    assert(rows > 0 and rows <= shared_tokens_max);
    assert(shape.n > 0 and shape.k > 0);
    assert(shape.n % 8 == 0);

    const allocator = std.testing.allocator;
    var weights_random = std.Random.DefaultPrng.init(0x0092_3d00 + shape.n + shape.k);
    var activation_random = std.Random.DefaultPrng.init(0x0092_3d01 +
        shape.n + shape.k + rows);
    var prepared = try prepareQ8(
        allocator,
        shape,
        rows,
        weights_random.random(),
        activation_random.random(),
    );
    defer prepared.deinit();

    const weights = try upload(&harness.stream, prepared.blob);
    defer weights.free();
    const scales = viewAfter(weights, prepared.codes_bytes);
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(prepared.activation));
    defer x.free();

    const row_stride: u32 = shape.n + 8;
    const y_first: u32 = 4;
    const total: u64 = @as(u64, rows) * row_stride * f32_bytes;
    const eager = try cuda_context.DeviceBuffer.allocate(allocBytes(total));
    defer eager.free();
    const shared = try cuda_context.DeviceBuffer.allocate(allocBytes(total));
    defer shared.free();

    try launchGemvQ8RowsF32x(
        &harness.kernels,
        &harness.stream,
        &weights,
        &scales,
        &x,
        null,
        &eager,
        null,
        row_stride,
        y_first,
        shape,
        rows,
        null,
    );
    if (f32_function) |function| {
        try launchQ8RowsF32xSharedEntry(
            harness,
            shape,
            rows,
            span,
            threads,
            function,
            f16_function.?,
            &weights,
            &scales,
            &x,
            &shared,
            row_stride,
            y_first,
        );
    } else {
        try launchGemvQ8RowsF32xSharedRows2(
            &harness.kernels,
            &harness.stream,
            &weights,
            &scales,
            &x,
            &shared,
            row_stride,
            y_first,
            shape,
            rows,
        );
    }
    try harness.stream.synchronize();

    const expected = try allocator.alloc(f32, @intCast(@as(u64, rows) * row_stride));
    defer allocator.free(expected);
    const measured = try allocator.alloc(f32, expected.len);
    defer allocator.free(measured);
    try download(&harness.stream, &eager, std.mem.sliceAsBytes(expected));
    try download(&harness.stream, &shared, std.mem.sliceAsBytes(measured));

    var differing: usize = 0;
    var written: usize = 0;
    for (0..rows) |row| {
        const base = row * row_stride + y_first;
        for (0..shape.n) |column| {
            const index = base + column;
            written += 1;
            if (@as(u32, @bitCast(expected[index])) !=
                @as(u32, @bitCast(measured[index])))
            {
                differing += 1;
            }
        }
    }
    std.debug.print(
        "    q8 rows f32x shared rows2 {d}x{d} rows={d}: {d} of {d} words differ\n",
        .{ shape.n, shape.k, rows, differing, written },
    );
    try std.testing.expectEqual(@as(usize, 0), differing);
}

test "the shared-band rows2 f32x gemv is bit-identical to the row-batched launch" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "gemv_q8_rows_f32x_shared_rows2_8",
        std.mem.span(harness.kernels.q8_rows_f32x_shared_rows2_8.name),
    );
    try std.testing.expectEqualStrings(
        "gemv_q8_rows_f32x_shared_rows2",
        std.mem.span(harness.kernels.q8_rows_f32x_shared_rows2.name),
    );
    // The verify's wide shapes (the shared expert's down and the indexed
    // attention's o_proj are both n = 2,560) at every row count the dispatcher
    // sends them, and a band that does not fill the last block.
    for ([_]u32{ 2, 3, 5, 9 }) |rows| {
        try checkQ8RowsF32xSharedRows2Agrees(&harness, .{ .n = 2560, .k = 256 }, rows);
        // The 64-row entry the eight-row grid replaced, word for word, at the
        // same rows: the two grids are pinned to each other and to the
        // row-batched launch.
        try checkQ8RowsF32xSharedSpanAgrees(
            &harness,
            .{ .n = 2560, .k = 256 },
            rows,
            rows_per_block * 2,
            block_threads,
            &harness.kernels.q8_rows_f32x_shared_rows2,
            &harness.kernels.q8_rows_f32x_shared_rows2_f16,
        );
        // One row - the decode step, which keeps the row-batched launch and
        // never reaches either entry - still has to produce the same words.
        try checkQ8RowsF32xSharedSpanAgrees(
            &harness,
            .{ .n = 2560, .k = 256 },
            1,
            shared_rows_span,
            shared_rows_threads,
            &harness.kernels.q8_rows_f32x_shared_rows2_8,
            &harness.kernels.q8_rows_f32x_shared_rows2_8_f16,
        );
    }
    try checkQ8RowsF32xSharedRows2Agrees(&harness, .{ .n = 648, .k = 64 }, 9);
}

test "the split int8 f32x rows gemv is bit-identical to the whole-block grid" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "gemv_q8_rows_f32x_split",
        std.mem.span(harness.kernels.q8_rows_f32x_split.name),
    );
    // The attention's `out_proj` (640 rows over the 6,144-wide gated value),
    // its `k`/`v` (512 over 2,560), and a band that does not fill the last
    // 8-row block.
    try checkQ8RowsF32xSplitAgrees(&harness, .{ .n = 640, .k = 6144 }, 1);
    try checkQ8RowsF32xSplitAgrees(&harness, .{ .n = 640, .k = 6144 }, 2);
    try checkQ8RowsF32xSplitAgrees(&harness, .{ .n = 640, .k = 6144 }, 3);
    try checkQ8RowsF32xSplitAgrees(&harness, .{ .n = 640, .k = 6144 }, 5);
    try checkQ8RowsF32xSplitAgrees(&harness, .{ .n = 512, .k = 2560 }, 3);
    try checkQ8RowsF32xSplitAgrees(&harness, .{ .n = 512, .k = 2560 }, 9);
    try checkQ8RowsF32xSplitAgrees(&harness, .{ .n = 200, .k = 128 }, 3);
}

test "the shared-band head gemv is bit-identical to one launch a row" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "gemv_q8_rows_shared_f32",
        std.mem.span(harness.kernels.q8_rows_shared_f32.name),
    );
    // A band of 512 rows of a 2,560-deep head at the verify's row counts, and
    // a band that does not fill the last grid block.
    try checkQ8RowsSharedAgrees(&harness, .{ .n = 512, .k = 2560 }, 2);
    try checkQ8RowsSharedAgrees(&harness, .{ .n = 512, .k = 2560 }, 3);
    try checkQ8RowsSharedAgrees(&harness, .{ .n = 512, .k = 2560 }, 4);
    try checkQ8RowsSharedAgrees(&harness, .{ .n = 512, .k = 2560 }, 5);
    try checkQ8RowsSharedAgrees(&harness, .{ .n = 512, .k = 2560 }, 6);
    try checkQ8RowsSharedAgrees(&harness, .{ .n = 512, .k = 2560 }, 9);
    try checkQ8RowsSharedAgrees(&harness, .{ .n = 200, .k = 128 }, 3);
    try checkQ8RowsSharedAgrees(&harness, .{ .n = 200, .k = 128 }, 9);
}

/// Byte-for-byte comparison of `gemv_q8_qsplit_f32x_rows` against one
/// `gemv_q8_rows_f32x` launch per (row, head, half), the launches a multi-row
/// `projectQHeads` issues today.
fn checkQHeadsQ8SplitRows(
    harness: *Harness,
    heads: u32,
    head_dim: u32,
    k: u32,
    rows: u32,
) !void {
    assert(heads > 0 and head_dim > 0 and k > 0);
    assert(rows > 1);

    const allocator = std.testing.allocator;
    const width: u32 = heads * head_dim;
    const shape = Shape{ .n = 2 * width, .k = k };
    var weights_random = std.Random.DefaultPrng.init(0x0092_3500 + shape.n + k);
    var activation_random = std.Random.DefaultPrng.init(0x0092_3501 + shape.n + k);
    var prepared = try prepareQ8(
        allocator,
        shape,
        rows,
        weights_random.random(),
        activation_random.random(),
    );
    defer prepared.deinit();

    const weights = try upload(&harness.stream, prepared.blob);
    defer weights.free();
    const scales = viewAfter(weights, prepared.codes_bytes);
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(prepared.activation));
    defer x.free();
    const total: u64 = @as(u64, rows) * width * f32_bytes;
    const eager_query = try cuda_context.DeviceBuffer.allocate(allocBytes(total));
    defer eager_query.free();
    const eager_gate = try cuda_context.DeviceBuffer.allocate(allocBytes(total));
    defer eager_gate.free();
    const split_query = try cuda_context.DeviceBuffer.allocate(allocBytes(total));
    defer split_query.free();
    const split_gate = try cuda_context.DeviceBuffer.allocate(allocBytes(total));
    defer split_gate.free();

    const blocks_per_row: u64 = @as(u64, k) / dense_int8.block_elements;
    const block_shape = Shape{ .n = head_dim, .k = k };
    for (0..rows) |row| {
        const x_row = subView(x, row * k * f32_bytes, k * f32_bytes);
        const query_row = subView(
            eager_query,
            row * width * f32_bytes,
            width * f32_bytes,
        );
        const gate_row = subView(
            eager_gate,
            row * width * f32_bytes,
            width * f32_bytes,
        );
        for (0..heads) |head| {
            const start: u64 = @as(u64, head) * 2 * head_dim;
            try launchGemvQ8RowsF32x(
                &harness.kernels,
                &harness.stream,
                &viewAfter(weights, start * @as(u64, k)),
                &viewAfter(scales, start * blocks_per_row * dense_int8.scaleBytes()),
                &x_row,
                null,
                &query_row,
                null,
                width,
                @intCast(head * head_dim),
                block_shape,
                1,
                null,
            );
            try launchGemvQ8RowsF32x(
                &harness.kernels,
                &harness.stream,
                &viewAfter(weights, (start + head_dim) * @as(u64, k)),
                &viewAfter(scales, (start + head_dim) * blocks_per_row * dense_int8.scaleBytes()),
                &x_row,
                null,
                &gate_row,
                null,
                width,
                @intCast(head * head_dim),
                block_shape,
                1,
                null,
            );
        }
    }
    try launchGemvQ8QSplitF32xRows(
        &harness.kernels,
        &harness.stream,
        &weights,
        &scales,
        &x,
        &split_query,
        &split_gate,
        shape,
        head_dim,
        rows,
        width,
    );
    try harness.stream.synchronize();

    const expected = try allocator.alloc(f32, @intCast(@as(u64, rows) * width));
    defer allocator.free(expected);
    const measured = try allocator.alloc(f32, expected.len);
    defer allocator.free(measured);
    const sides = [_][2]*const cuda_context.DeviceBuffer{
        .{ &eager_query, &split_query },
        .{ &eager_gate, &split_gate },
    };
    for (sides, 0..) |side, side_index| {
        try download(&harness.stream, side[0], std.mem.sliceAsBytes(expected));
        try download(&harness.stream, side[1], std.mem.sliceAsBytes(measured));
        if (!std.mem.eql(
            u8,
            std.mem.sliceAsBytes(expected),
            std.mem.sliceAsBytes(measured),
        )) {
            var first_bad: usize = 0;
            while (first_bad < expected.len and
                @as(u32, @bitCast(expected[first_bad])) ==
                    @as(u32, @bitCast(measured[first_bad]))) : (first_bad += 1)
            {}
            std.debug.print(
                "  FAIL q8 qsplit rows {s} heads={d} head_dim={d} k={d} rows={d}: " ++
                    "word {d} (row {d} col {d}) differs\n",
                .{
                    if (side_index == 0) "query" else "gate",
                    heads,
                    head_dim,
                    k,
                    rows,
                    first_bad,
                    first_bad / width,
                    first_bad % width,
                },
            );
            return error.Q8QSplitRowsMismatch;
        }
    }
    std.debug.print(
        "  q8 qsplit rows heads={d} head_dim={d} k={d} rows={d}: byte-identical " ++
            "to one launch per (row, head, half)\n",
        .{ heads, head_dim, k, rows },
    );
}

/// Byte-for-byte comparison of the **paired** form against two single-matrix
/// launches: both halves must be the same words, from the same accumulation.
fn checkPairF32x(harness: *Harness, shape: Shape) !void {
    assert(shape.n > 0 and shape.k > 0);

    const allocator = std.testing.allocator;
    var first_random = std.Random.DefaultPrng.init(0x0092_3200 + shape.n + shape.k);
    var second_random = std.Random.DefaultPrng.init(0x0092_3201 + shape.n + shape.k);
    var activation_random = std.Random.DefaultPrng.init(0x0092_3202 + shape.n + shape.k);
    var first = try prepareFp8RowsF32x(allocator, shape, first_random.random(), activation_random.random());
    defer first.deinit();
    var second = try prepareFp8RowsF32x(allocator, shape, second_random.random(), activation_random.random());
    defer second.deinit();

    const first_weights = try upload(&harness.stream, first.blob);
    defer first_weights.free();
    const second_weights = try upload(&harness.stream, second.blob);
    defer second_weights.free();
    const first_scales = viewAfter(first_weights, first.codes_bytes);
    const second_scales = viewAfter(second_weights, second.codes_bytes);
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(first.activation));
    defer x.free();
    const outputs = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * f32_bytes),
    );
    defer outputs.free();

    // Eager: the two launches `denseF32RowPair` replaces.
    try launchGemvFp8RowsF32x(&harness.kernels, &harness.stream, &first_weights, &first_scales, &x, null, &outputs, null, shape.n, 0, shape, 1);
    try harness.stream.synchronize();
    const expected_first = try allocator.alloc(f32, shape.n);
    defer allocator.free(expected_first);
    try download(&harness.stream, &outputs, std.mem.sliceAsBytes(expected_first));
    try launchGemvFp8RowsF32x(&harness.kernels, &harness.stream, &second_weights, &second_scales, &x, null, &outputs, null, shape.n, 0, shape, 1);
    try harness.stream.synchronize();
    const expected_second = try allocator.alloc(f32, shape.n);
    defer allocator.free(expected_second);
    try download(&harness.stream, &outputs, std.mem.sliceAsBytes(expected_second));

    // Paired: one launch, two destinations.
    const paired_first = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * f32_bytes),
    );
    defer paired_first.free();
    const paired_second = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * f32_bytes),
    );
    defer paired_second.free();
    try launchGemvFp8PairF32x(
        &harness.kernels,
        &harness.stream,
        &first_weights,
        &first_scales,
        &paired_first,
        &second_weights,
        &second_scales,
        &paired_second,
        &x,
        shape,
    );
    try harness.stream.synchronize();
    const measured_first = try allocator.alloc(f32, shape.n);
    defer allocator.free(measured_first);
    const measured_second = try allocator.alloc(f32, shape.n);
    defer allocator.free(measured_second);
    try download(&harness.stream, &paired_first, std.mem.sliceAsBytes(measured_first));
    try download(&harness.stream, &paired_second, std.mem.sliceAsBytes(measured_second));

    std.debug.print(
        "    pair {d}x{d}: first y[0]={e:.3}, second y[0]={e:.3}\n",
        .{ shape.n, shape.k, expected_first[0], expected_second[0] },
    );
    var magnitude: f32 = 0;
    for (expected_first) |value| magnitude = @max(magnitude, @abs(value));
    for (expected_second) |value| magnitude = @max(magnitude, @abs(value));
    try std.testing.expect(magnitude > 0);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected_first), std.mem.sliceAsBytes(measured_first));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected_second), std.mem.sliceAsBytes(measured_second));
}

test "the paired f32x gemv is bit-identical to two single-matrix launches" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "gemv_fp8_pair_f32x",
        std.mem.span(harness.kernels.fp8_pair_f32x.name),
    );
    // The shared expert's gate/up extent and the attention block's k/v one.
    try checkPairF32x(&harness, .{ .n = 640, .k = 2560 });
    try checkPairF32x(&harness, .{ .n = 512, .k = 2560 });
    // A shape whose rows do not fill the last grid block, so the padding path
    // is compared as well.
    try checkPairF32x(&harness, .{ .n = 200, .k = 128 });
}

/// Byte-for-byte comparison of the **paired** int8 form against two
/// single-matrix launches: both halves must be the same words, from the same
/// accumulation. This is the Q8 checkpoint's decode `k`/`v`, which
/// `denseF32RowPair` issued as two launches because its one-launch arm was
/// E4M3-only.
fn checkPairQ8F32x(harness: *Harness, shape: Shape) !void {
    assert(shape.n > 0 and shape.k > 0);

    const allocator = std.testing.allocator;
    var first_random = std.Random.DefaultPrng.init(0x0092_3600 + shape.n + shape.k);
    var second_random = std.Random.DefaultPrng.init(0x0092_3601 + shape.n + shape.k);
    var activation_random = std.Random.DefaultPrng.init(0x0092_3602 + shape.n + shape.k);
    var first = try prepareQ8(allocator, shape, 1, first_random.random(), activation_random.random());
    defer first.deinit();
    var second = try prepareQ8(allocator, shape, 1, second_random.random(), activation_random.random());
    defer second.deinit();

    const first_weights = try upload(&harness.stream, first.blob);
    defer first_weights.free();
    const second_weights = try upload(&harness.stream, second.blob);
    defer second_weights.free();
    const first_scales = viewAfter(first_weights, first.codes_bytes);
    const second_scales = viewAfter(second_weights, second.codes_bytes);
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(first.activation));
    defer x.free();
    const outputs = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * f32_bytes),
    );
    defer outputs.free();

    // Eager: the two launches `denseF32RowPair` issues for a Q8 pair today.
    try launchGemvQ8RowsF32x(&harness.kernels, &harness.stream, &first_weights, &first_scales, &x, null, &outputs, null, shape.n, 0, shape, 1, null);
    try harness.stream.synchronize();
    const expected_first = try allocator.alloc(f32, shape.n);
    defer allocator.free(expected_first);
    try download(&harness.stream, &outputs, std.mem.sliceAsBytes(expected_first));
    try launchGemvQ8RowsF32x(&harness.kernels, &harness.stream, &second_weights, &second_scales, &x, null, &outputs, null, shape.n, 0, shape, 1, null);
    try harness.stream.synchronize();
    const expected_second = try allocator.alloc(f32, shape.n);
    defer allocator.free(expected_second);
    try download(&harness.stream, &outputs, std.mem.sliceAsBytes(expected_second));

    // Paired: one launch, two destinations.
    const paired_first = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * f32_bytes),
    );
    defer paired_first.free();
    const paired_second = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * f32_bytes),
    );
    defer paired_second.free();
    const paired_second_bf16 = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * 2),
    );
    defer paired_second_bf16.free();
    try launchGemvQ8PairF32x(
        &harness.kernels,
        &harness.stream,
        &first_weights,
        &first_scales,
        &paired_first,
        &second_weights,
        &second_scales,
        &paired_second,
        // The second half's bf16 copy, which `model_cast_f32_bf16` would round
        // out of the f32 row: the same value this launch already holds.
        &paired_second_bf16,
        &x,
        shape,
    );
    try harness.stream.synchronize();
    const measured_first = try allocator.alloc(f32, shape.n);
    defer allocator.free(measured_first);
    const measured_second = try allocator.alloc(f32, shape.n);
    defer allocator.free(measured_second);
    try download(&harness.stream, &paired_first, std.mem.sliceAsBytes(measured_first));
    try download(&harness.stream, &paired_second, std.mem.sliceAsBytes(measured_second));

    std.debug.print(
        "    q8 pair {d}x{d}: first y[0]={e:.3}, second y[0]={e:.3}\n",
        .{ shape.n, shape.k, expected_first[0], expected_second[0] },
    );
    var magnitude: f32 = 0;
    for (expected_first) |value| magnitude = @max(magnitude, @abs(value));
    for (expected_second) |value| magnitude = @max(magnitude, @abs(value));
    try std.testing.expect(magnitude > 0);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected_first), std.mem.sliceAsBytes(measured_first));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected_second), std.mem.sliceAsBytes(measured_second));

    // The bf16 copy is the cast of the f32 word beside it, element for element.
    const measured_bf16 = try allocator.alloc(u16, shape.n);
    defer allocator.free(measured_bf16);
    try download(&harness.stream, &paired_second_bf16, std.mem.sliceAsBytes(measured_bf16));
    for (measured_second, measured_bf16) |value, bits| {
        try std.testing.expectEqual(quant.f32_to_bf16(value), bits);
    }
}

test "the paired int8 f32x gemv is bit-identical to two single-matrix launches" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "gemv_q8_pair_f32x",
        std.mem.span(harness.kernels.q8_pair_f32x.name),
    );
    // The attention block's k/v extent and the shared expert's gate/up one.
    try checkPairQ8F32x(&harness, .{ .n = 512, .k = 2560 });
    try checkPairQ8F32x(&harness, .{ .n = 640, .k = 2560 });
    // A shape whose rows do not fill the last grid block, so the padding path
    // is compared as well.
    try checkPairQ8F32x(&harness, .{ .n = 200, .k = 128 });
}

/// Byte-for-byte comparison of the shared expert's fused Q8 gate/up/silu
/// launch against the old pair plus the real `moe_silu_mul` entry point.
fn checkPairQ8Silu(harness: *Harness, shape: Shape) !void {
    assert(shape.n > 0 and shape.k > 0);

    const allocator = std.testing.allocator;
    var first_random = std.Random.DefaultPrng.init(0x0092_3800 + shape.n + shape.k);
    var second_random = std.Random.DefaultPrng.init(0x0092_3801 + shape.n + shape.k);
    var activation_random = std.Random.DefaultPrng.init(0x0092_3802 + shape.n + shape.k);
    var first = try prepareQ8(allocator, shape, 1, first_random.random(), activation_random.random());
    defer first.deinit();
    var second = try prepareQ8(allocator, shape, 1, second_random.random(), activation_random.random());
    defer second.deinit();

    const first_weights = try upload(&harness.stream, first.blob);
    defer first_weights.free();
    const second_weights = try upload(&harness.stream, second.blob);
    defer second_weights.free();
    const first_scales = viewAfter(first_weights, first.codes_bytes);
    const second_scales = viewAfter(second_weights, second.codes_bytes);
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(first.activation));
    defer x.free();

    const gate_up = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, 2) * shape.n * f32_bytes),
    );
    defer gate_up.free();
    const second_out = viewAfter(gate_up, @as(u64, shape.n) * f32_bytes);
    const reference_act = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * f32_bytes),
    );
    defer reference_act.free();
    const fused_act = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * f32_bytes),
    );
    defer fused_act.free();

    // The reference chain: the existing pair writes [gate | up], then the
    // actual MoE cubin's silu kernel reads that layout.
    try launchGemvQ8PairF32x(
        &harness.kernels,
        &harness.stream,
        &first_weights,
        &first_scales,
        &gate_up,
        &second_weights,
        &second_scales,
        &second_out,
        null,
        &x,
        shape,
    );
    const moe_image = embeddedCubin("moe") orelse return error.TestExpectedCubin;
    const moe_module = try kernel.Module.load(moe_image);
    defer moe_module.unload();
    const silu_function = try moe_module.function("moe_silu_mul");
    var gate_up_arg = gate_up.pointer;
    var rows_arg: c_int = 1;
    var intermediate_arg: c_int = @intCast(shape.n);
    var reference_act_arg = reference_act.pointer;
    var silu_parameters = [_]?*anyopaque{
        @ptrCast(&gate_up_arg),
        @ptrCast(&rows_arg),
        @ptrCast(&intermediate_arg),
        @ptrCast(&reference_act_arg),
    };
    try silu_function.launch(
        .{ (shape.n + block_threads - 1) / block_threads, 1, 1 },
        .{ block_threads, 1, 1 },
        0,
        harness.stream.handle,
        silu_parameters[0..],
    );

    try launchGemvQ8PairF32xSilu(
        &harness.kernels,
        &harness.stream,
        &first_weights,
        &first_scales,
        &second_weights,
        &second_scales,
        &x,
        &fused_act,
        shape,
    );
    try harness.stream.synchronize();

    const expected = try allocator.alloc(f32, shape.n);
    defer allocator.free(expected);
    const measured = try allocator.alloc(f32, shape.n);
    defer allocator.free(measured);
    try download(&harness.stream, &reference_act, std.mem.sliceAsBytes(expected));
    try download(&harness.stream, &fused_act, std.mem.sliceAsBytes(measured));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected), std.mem.sliceAsBytes(measured));
    std.debug.print(
        "    q8 pair+silu {d}x{d}: byte-identical to pair + moe_silu_mul\n",
        .{ shape.n, shape.k },
    );
}

test "the fused q8 gate/up silu is bit-identical to the pair plus moe_silu_mul" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "gemv_q8_pair_f32x_silu",
        std.mem.span(harness.kernels.q8_pair_f32x_silu.name),
    );
    try checkPairQ8Silu(&harness, .{ .n = 640, .k = 2560 });
    // A partial final row block exercises the same padding path as the old
    // pair, while the production shape above covers the decode geometry.
    try checkPairQ8Silu(&harness, .{ .n = 200, .k = 128 });
}

/// Byte-for-byte comparison of `gemv_q8_pair_f32x_rows` against one
/// `gemv_q8_pair_f32x` launch a row, at the shared expert's interleaved
/// `[token][gate | up]` layout (`row_stride` wide, the second half offset by
/// `n`).
fn checkPairQ8F32xRows(harness: *Harness, shape: Shape, rows: u32) !void {
    assert(shape.n > 0 and shape.k > 0);
    assert(rows > 1);

    const allocator = std.testing.allocator;
    var first_random = std.Random.DefaultPrng.init(0x0092_3700 + shape.n + shape.k + rows);
    var second_random = std.Random.DefaultPrng.init(0x0092_3701 + shape.n + shape.k + rows);
    var activation_random = std.Random.DefaultPrng.init(0x0092_3702 + shape.n + shape.k);
    var first = try prepareQ8(allocator, shape, rows, first_random.random(), activation_random.random());
    defer first.deinit();
    var second = try prepareQ8(allocator, shape, rows, second_random.random(), activation_random.random());
    defer second.deinit();

    const first_weights = try upload(&harness.stream, first.blob);
    defer first_weights.free();
    const second_weights = try upload(&harness.stream, second.blob);
    defer second_weights.free();
    const first_scales = viewAfter(first_weights, first.codes_bytes);
    const second_scales = viewAfter(second_weights, second.codes_bytes);
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(first.activation));
    defer x.free();

    // The shared expert's layout: `[token][gate | up]`, with a pad after the
    // pair so a stride read as `n` cannot pass. The pad keeps every row's
    // destination 16-byte aligned, which is the launch contract's
    // `vector_alignment`.
    const row_stride: u32 = 2 * shape.n + 4;
    const total: u64 = @as(u64, rows) * row_stride * f32_bytes;
    const eager = try cuda_context.DeviceBuffer.allocate(allocBytes(total));
    defer eager.free();
    const paired = try cuda_context.DeviceBuffer.allocate(allocBytes(total));
    defer paired.free();

    // Eager: one pair launch a row, at the row views `denseF32RowPairRows`
    // builds for a single row.
    for (0..rows) |row| {
        const at: u64 = @as(u64, row);
        const x_row = subView(x, at * shape.k * f32_bytes, @as(u64, shape.k) * f32_bytes);
        const gate_row = subView(
            eager,
            at * row_stride * f32_bytes,
            @as(u64, shape.n) * f32_bytes,
        );
        const up_row = subView(
            eager,
            at * row_stride * f32_bytes + @as(u64, shape.n) * f32_bytes,
            @as(u64, shape.n) * f32_bytes,
        );
        try launchGemvQ8PairF32x(
            &harness.kernels,
            &harness.stream,
            &first_weights,
            &first_scales,
            &gate_row,
            &second_weights,
            &second_scales,
            &up_row,
            null,
            &x_row,
            shape,
        );
    }

    // Batched: one launch over every row.
    try launchGemvQ8PairF32xRows(
        &harness.kernels,
        &harness.stream,
        &first_weights,
        &first_scales,
        &paired,
        &second_weights,
        &second_scales,
        &subView(paired, @as(u64, shape.n) * f32_bytes, total - @as(u64, shape.n) * f32_bytes),
        &x,
        shape,
        rows,
        row_stride,
    );
    try harness.stream.synchronize();

    const expected = try allocator.alloc(u8, @intCast(total));
    defer allocator.free(expected);
    try download(&harness.stream, &eager, expected);
    const measured = try allocator.alloc(u8, @intCast(total));
    defer allocator.free(measured);
    try download(&harness.stream, &paired, measured);

    if (!std.mem.eql(u8, expected, measured)) {
        var first_bad: usize = 0;
        while (first_bad < expected.len and expected[first_bad] == measured[first_bad]) : (first_bad += 1) {}
        std.debug.print(
            "  FAIL q8 pair rows n={d} k={d} rows={d}: byte {d} differs\n",
            .{ shape.n, shape.k, rows, first_bad },
        );
        return error.TestUnexpectedResult;
    }
    std.debug.print(
        "    q8 pair rows {d}x{d} rows={d}: {d} bytes identical\n",
        .{ shape.n, shape.k, rows, expected.len },
    );
}

test "the row-batched paired int8 gemv is bit-identical to one launch a row" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "gemv_q8_pair_f32x_rows",
        std.mem.span(harness.kernels.q8_pair_f32x_rows.name),
    );
    // The shared expert's gate/up extents at the verify's row counts, and a
    // shape whose rows do not fill the last grid block.
    try checkPairQ8F32xRows(&harness, .{ .n = 512, .k = 2560 }, 2);
    try checkPairQ8F32xRows(&harness, .{ .n = 512, .k = 2560 }, 5);
    try checkPairQ8F32xRows(&harness, .{ .n = 200, .k = 128 }, 3);
}

/// Byte-for-byte comparison of `gemv_q8_pair_f32x_rows_split` against the
/// whole-block grid of the same product (`launchGemvQ8PairF32xRows`), at the
/// shared expert's interleaved `[token][gate | up]` layout.
fn checkPairQ8F32xRowsSplitAgrees(harness: *Harness, shape: Shape, rows: u32) !void {
    assert(shape.n > 0 and shape.k > 0);
    assert(rows > 0);

    const allocator = std.testing.allocator;
    var first_random = std.Random.DefaultPrng.init(0x0092_3900 + shape.n + shape.k + rows);
    var second_random = std.Random.DefaultPrng.init(0x0092_3901 + shape.n + shape.k + rows);
    var activation_random = std.Random.DefaultPrng.init(0x0092_3902 + shape.n + shape.k);
    var first = try prepareQ8(allocator, shape, rows, first_random.random(), activation_random.random());
    defer first.deinit();
    var second = try prepareQ8(allocator, shape, rows, second_random.random(), activation_random.random());
    defer second.deinit();

    const first_weights = try upload(&harness.stream, first.blob);
    defer first_weights.free();
    const second_weights = try upload(&harness.stream, second.blob);
    defer second_weights.free();
    const first_scales = viewAfter(first_weights, first.codes_bytes);
    const second_scales = viewAfter(second_weights, second.codes_bytes);
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(first.activation));
    defer x.free();

    // A padded `[token][gate | up]` stride, as the shared expert's
    // `moe_shared_gate_up` row is, kept 16-byte aligned for the launch contract.
    const row_stride: u32 = 2 * shape.n + 4;
    const total: u64 = @as(u64, rows) * row_stride * f32_bytes;
    const whole = try cuda_context.DeviceBuffer.allocate(allocBytes(total));
    defer whole.free();
    const split = try cuda_context.DeviceBuffer.allocate(allocBytes(total));
    defer split.free();
    const half: u64 = @as(u64, shape.n) * f32_bytes;

    try launchGemvQ8PairF32xRows(
        &harness.kernels,
        &harness.stream,
        &first_weights,
        &first_scales,
        &whole,
        &second_weights,
        &second_scales,
        &subView(whole, half, total - half),
        &x,
        shape,
        rows,
        row_stride,
    );
    try launchGemvQ8PairF32xRowsSplit(
        &harness.kernels,
        &harness.stream,
        &first_weights,
        &first_scales,
        &split,
        &second_weights,
        &second_scales,
        &subView(split, half, total - half),
        &x,
        shape,
        rows,
        row_stride,
    );
    try harness.stream.synchronize();

    const expected = try allocator.alloc(u8, @intCast(total));
    defer allocator.free(expected);
    try download(&harness.stream, &whole, expected);
    const measured = try allocator.alloc(u8, @intCast(total));
    defer allocator.free(measured);
    try download(&harness.stream, &split, measured);

    var differing: usize = 0;
    for (expected, measured) |want, got| {
        if (want != got) differing += 1;
    }
    std.debug.print(
        "    q8 pair rows split {d}x{d} rows={d}: {d} of {d} bytes differ\n",
        .{ shape.n, shape.k, rows, differing, expected.len },
    );
    try std.testing.expectEqual(@as(usize, 0), differing);
}

test "the split paired int8 rows gemv is bit-identical to the whole-block grid" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "gemv_q8_pair_f32x_rows_split",
        std.mem.span(harness.kernels.q8_pair_f32x_rows_split.name),
    );
    // The shared expert's `gate`/`up` pair at the verify's row counts, a pair
    // that is the widest the bound admits, and a band that does not fill the
    // last whole-block grid's 32 rows.
    try checkPairQ8F32xRowsSplitAgrees(&harness, .{ .n = 640, .k = 2560 }, 2);
    try checkPairQ8F32xRowsSplitAgrees(&harness, .{ .n = 640, .k = 2560 }, 3);
    try checkPairQ8F32xRowsSplitAgrees(&harness, .{ .n = 640, .k = 2560 }, 5);
    try checkPairQ8F32xRowsSplitAgrees(&harness, .{ .n = 640, .k = 2560 }, 9);
    try checkPairQ8F32xRowsSplitAgrees(&harness, .{ .n = 512, .k = 2560 }, 3);
    try checkPairQ8F32xRowsSplitAgrees(&harness, .{ .n = 200, .k = 128 }, 3);
}

/// Byte-for-byte comparison of the f32-activation family against the BF16 one
/// it sits beside, at one shape and `m` rows.
///
/// The activations are rounded to BF16 first, so the two kernels contract
/// exactly the same values and the only thing left between them is the output
/// format: the BF16 family stores `__float2bfloat16(total)` and the
/// f32-activation form stores `total`. Every f32 product must therefore round to
/// the BF16 kernel's word and not one ulp away from it - the claim is that the
/// accumulation is identical, which is what makes the two families' numbers
/// comparable at all.
fn checkFp8RowsF32xAgrees(harness: *Harness, shape: Shape, m: u32) !void {
    assert(shape.n > 0);
    assert(shape.k % fp8_row_elems == 0);
    assert(m > 0);

    const allocator = std.testing.allocator;
    var random_state = std.Random.DefaultPrng.init(0x0092_2200 + shape.n + m);
    const random = random_state.random();

    const rows_host = try allocator.alloc(f32, @as(usize, m) * shape.k);
    defer allocator.free(rows_host);
    fillNormal(random, rows_host, activation_scale);
    const x_bits = try allocator.alloc(u16, rows_host.len);
    defer allocator.free(x_bits);
    // The one rounding this comparison allows, made on the host: BF16 is the
    // narrow side, so the values the f32 kernel reads are exactly BF16.
    for (rows_host, x_bits) |*value, *bits| {
        bits.* = quant.f32_to_bf16(value.*);
        value.* = quant.bf16_to_f32(bits.*);
    }

    const elements: usize = @as(usize, shape.n) * shape.k;
    const weights_host = try allocator.alloc(u8, elements * bf16_bytes);
    defer allocator.free(weights_host);
    {
        const samples = try allocator.alloc(f32, elements);
        defer allocator.free(samples);
        fillNormal(random, samples, weight_scale);
        const bits = std.mem.bytesAsSlice(u16, weights_host);
        for (samples, bits) |value, *word| word.* = quant.f32_to_bf16(value);
    }
    var converted = dense_fp8.Converted{};
    try dense_fp8.quantise(allocator, weights_host, shape.n, shape.k, &converted);
    defer converted.deinit(allocator);
    const scale_bytes = std.mem.sliceAsBytes(converted.scales);
    const blob = try allocator.alloc(u8, converted.weights.len + scale_bytes.len);
    defer allocator.free(blob);
    @memcpy(blob[0..converted.weights.len], std.mem.sliceAsBytes(converted.weights));
    @memcpy(blob[converted.weights.len..], scale_bytes);

    const source = try allocator.alloc(u32, m);
    defer allocator.free(source);
    const destination = try allocator.alloc(u32, m);
    defer allocator.free(destination);
    for (source, 0..) |*slot, index| slot.* = @intCast(index);
    for (destination, 0..) |*slot, index| slot.* = @intCast(index);
    random.shuffle(u32, source);
    random.shuffle(u32, destination);

    const weights_device = try upload(&harness.stream, blob);
    defer weights_device.free();
    const scales_device = viewAfter(weights_device, converted.weights.len);
    const x_bf16 = try upload(&harness.stream, std.mem.sliceAsBytes(x_bits));
    defer x_bf16.free();
    const x_f32 = try upload(&harness.stream, std.mem.sliceAsBytes(rows_host));
    defer x_f32.free();
    const source_device = try upload(&harness.stream, std.mem.sliceAsBytes(source));
    defer source_device.free();
    const destination_device = try upload(&harness.stream, std.mem.sliceAsBytes(destination));
    defer destination_device.free();

    const reference = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * m * bf16_bytes),
    );
    defer reference.free();
    for (0..m) |index| {
        const row = subView(
            x_bf16,
            @as(u64, index) * shape.k * bf16_bytes,
            @as(u64, shape.k) * bf16_bytes,
        );
        const out = subView(
            reference,
            @as(u64, index) * shape.n * bf16_bytes,
            @as(u64, shape.n) * bf16_bytes,
        );
        try launchGemvFp8Rows(
            &harness.kernels,
            &harness.stream,
            &weights_device,
            &scales_device,
            &row,
            null,
            &out,
            null,
            1,
            shape,
            1,
        );
    }

    // A nonzero `first` and a padded stride: the shared expert's interleaved
    // `[token][gate | up]` row is where the f32-activation dispatch will put a
    // product, so the offset arithmetic is exercised here rather than trusted.
    const row_stride: u32 = shape.n + 5;
    const first: u32 = 2;
    const batched = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, m) * row_stride * f32_bytes),
    );
    defer batched.free();
    const strided = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, m) * row_stride * f32_bytes),
    );
    defer strided.free();
    try launchGemvFp8RowsF32x(
        &harness.kernels,
        &harness.stream,
        &weights_device,
        &scales_device,
        &x_f32,
        source_device,
        &strided,
        null,
        row_stride,
        first,
        shape,
        m,
    );
    try launchGemvFp8RowsF32x(
        &harness.kernels,
        &harness.stream,
        &weights_device,
        &scales_device,
        &x_f32,
        source_device,
        &batched,
        destination_device,
        row_stride,
        first,
        shape,
        m,
    );
    const tiled = if (m >= tile_tokens)
        try cuda_context.DeviceBuffer.allocate(
            allocBytes(@as(u64, m) * row_stride * f32_bytes),
        )
    else
        null;
    defer if (tiled) |buffer| buffer.free();
    if (tiled) |buffer| {
        try launchGemvFp8RowsTiledF32x(
            &harness.kernels,
            &harness.stream,
            &weights_device,
            &scales_device,
            &x_f32,
            source_device,
            &buffer,
            null,
            row_stride,
            first,
            shape,
            m,
        );
    }
    try harness.stream.synchronize();

    const reference_host = try allocator.alloc(u16, @as(usize, m) * shape.n);
    defer allocator.free(reference_host);
    const batched_host = try allocator.alloc(f32, @as(usize, m) * row_stride);
    defer allocator.free(batched_host);
    const strided_host = try allocator.alloc(f32, @as(usize, m) * row_stride);
    defer allocator.free(strided_host);
    const tiled_host = try allocator.alloc(f32, @as(usize, m) * row_stride);
    defer allocator.free(tiled_host);
    try download(&harness.stream, &reference, std.mem.sliceAsBytes(reference_host));
    try download(&harness.stream, &batched, std.mem.sliceAsBytes(batched_host));
    try download(&harness.stream, &strided, std.mem.sliceAsBytes(strided_host));
    if (tiled) |buffer| {
        try download(&harness.stream, &buffer, std.mem.sliceAsBytes(tiled_host));
    }

    for (0..m) |index| {
        const from = @as(usize, source[index]) * shape.n;
        const to = @as(usize, destination[index]) * shape.n;
        for (0..shape.n) |column| {
            // The BF16 family's word is the value the two kernels share, rounded
            // to its own output format; the f32-activation form writes that value
            // unrounded. So the claim is `f32_to_bf16(f32 product) == the BF16
            // word`, i.e. one rounding away from identical rather than close.
            // Two destination conventions, both of which the dense dispatcher
            // uses: a row table (`y_rows[batch] * n`, the gathered/scattered
            // form) and a padded stride with an offset inside the row (the
            // shared expert's interleaved `[token][gate | up]`). Every value
            // must be the BF16 kernel's word.
            const row_start = @as(usize, index) * row_stride + first;
            if (quant.f32_to_bf16(batched_host[to + column]) !=
                reference_host[from + column])
            {
                std.debug.print(
                    "  FAIL f32x w8a16 rows {d}x{d} m={d}: row {d} -> {d} " ++
                        "column {d} differs\n",
                    .{ shape.n, shape.k, m, source[index], destination[index], column },
                );
                return error.Fp8RowsF32xMismatch;
            }
            if (quant.f32_to_bf16(strided_host[row_start + column]) !=
                reference_host[from + column])
            {
                std.debug.print(
                    "  FAIL f32x w8a16 strided {d}x{d} m={d}: row {d} " ++
                        "column {d} differs\n",
                    .{ shape.n, shape.k, m, index, column },
                );
                return error.Fp8RowsF32xMismatch;
            }
            if (tiled != null) {
                if (quant.f32_to_bf16(tiled_host[row_start + column]) !=
                    reference_host[from + column])
                {
                    std.debug.print(
                        "  FAIL f32x w8a16 tiled {d}x{d} m={d}: row {d} " ++
                            "column {d} differs\n",
                        .{ shape.n, shape.k, m, index, column },
                    );
                    return error.Fp8RowsF32xMismatch;
                }
            }
        }
    }
    std.debug.print(
        "  f32x w8a16 {d}x{d} m={d}: the BF16-x family's word for every output " ++
            "({d} single-row launches; gathered + scattered, strided by {d} " ++
            "from {d}{s})\n",
        .{
            shape.n,
            shape.k,
            m,
            m,
            row_stride,
            first,
            if (tiled != null) ", token-tiled form" else "",
        },
    );
}

test "the f32-activation w8a16 gemv is bit-identical to the BF16-x family" {
    var harness = try Harness.open();
    defer harness.close();

    // One row (decode), a partial tile, one tile exactly, one past it, and a
    // whole 448-token prefill chunk.
    try checkFp8RowsF32xAgrees(&harness, .{ .n = 2560, .k = 640 }, 1);
    try checkFp8RowsF32xAgrees(&harness, .{ .n = 2560, .k = 640 }, 13);
    try checkFp8RowsF32xAgrees(&harness, .{ .n = 6144, .k = 2560 }, tile_tokens);
    try checkFp8RowsF32xAgrees(&harness, .{ .n = 6144, .k = 2560 }, tile_tokens + 7);
    try checkFp8RowsF32xAgrees(&harness, .{ .n = 6144, .k = 2560 }, 448);
}

test "the row-batched bf16 gemv is bit-identical to one launch per row" {
    var harness = try Harness.open();
    defer harness.close();

    // A routed expert's down shape, the GDN block's z projection at a short
    // chunk, and the one-row decode case.
    try checkBf16RowsAgree(&harness, .{ .n = 2560, .k = 640 }, 13);
    try checkBf16RowsAgree(&harness, .{ .n = 6144, .k = 2560 }, 5);
    try checkBf16RowsAgree(&harness, .{ .n = 2560, .k = 640 }, 1);
}

test "the split bf16 rows grid is bit-identical to the full-width grid" {
    var harness = try Harness.open();
    defer harness.close();

    // The GDN `in_proj_a`+`in_proj_b` pair at decode: 96 rows is three
    // full-width blocks and twelve split ones. `checkBf16RowsAgree` compares
    // the split launch's bytes against the reference launch for every shape the
    // row-batched test runs, so this call adds the small shape the split grid
    // is chosen for.
    try checkBf16RowsAgree(&harness, .{ .n = 96, .k = 2560 }, 1);
}

test "the row-batched f32 nvfp4 gemv is bit-identical to one launch per row" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "gemv_nvfp4_f32_split_rows",
        std.mem.span(harness.kernels.nvfp4_f32_split_rows.name),
    );
    try std.testing.expect(harness.kernels.nvfp4_f32_split_rows.handle !=
        harness.kernels.nvfp4_f32_split.handle);

    // A routed expert's gate/up row count at the 448-token chunk (12.8 rows per
    // expert), its down shape at a short route, and the degenerate one-row case
    // that decode still is: a single row must come out of the batched kernel
    // exactly as it came out of the single-row one.
    try checkNvfp4F32RowsAgree(&harness, .{ .n = 640, .k = 2560 }, 13);
    try checkNvfp4F32RowsAgree(&harness, .{ .n = 2560, .k = 640 }, 5);
    try checkNvfp4F32RowsAgree(&harness, .{ .n = 640, .k = 2560 }, 1);
}

test "the row-batched grouped gemv grid spreads the row blocks over the card" {
    // Gate/up: one row block a block at the model's 640-wide intermediate, so
    // the grid is 20 x groups and every block stages its group once.
    try std.testing.expectEqual(@as(u32, 1), groupedRowsPasses(true, 20, 16));
    try std.testing.expectEqual(@as(u32, 1), groupedRowsPasses(true, 20, 25));
    try std.testing.expectEqual(
        @as(u32, 20),
        gridRows(20, groupedRowsPasses(true, 20, 16)),
    );
    // Down: 80 row blocks; four passes (20 blocks a group) below 21 groups,
    // two passes (40 a group) at the three-row-and-wider unions.
    try std.testing.expectEqual(@as(u32, 4), groupedRowsPasses(false, 80, 10));
    try std.testing.expectEqual(@as(u32, 4), groupedRowsPasses(false, 80, 16));
    try std.testing.expectEqual(@as(u32, 2), groupedRowsPasses(false, 80, 21));
    try std.testing.expectEqual(@as(u32, 2), groupedRowsPasses(false, 80, 25));
    try std.testing.expectEqual(
        @as(u32, 40),
        gridRows(80, groupedRowsPasses(false, 80, 25)),
    );
    // A row-block count the chosen pass count does not divide keeps the full
    // grid rather than an uneven load.
    try std.testing.expectEqual(@as(u32, 1), groupedRowsPasses(false, 7, 25));
}

test "the grouped decode gemv grid lands on the resident blocks in even passes" {
    // The decode down: 2,560 rows is 80 row blocks and ten groups is 800 tasks,
    // so four passes a block - 20 blocks a group, 200 in all, one wave.
    try std.testing.expectEqual(@as(u32, 80), gridRows(2560, rows_per_block));
    try std.testing.expectEqual(
        @as(u32, 4),
        groupedRowBlockPasses(80, 10, grouped_target_blocks),
    );
    try std.testing.expectEqual(@as(u32, 20), gridRows(80, 4));
    try std.testing.expectEqual(
        @as(u32, 0),
        80 % groupedRowBlockPasses(80, 10, grouped_target_blocks),
    );
    // 640 rows is 20 row blocks and ten groups is 200 tasks, inside the
    // single-matrix kernel's 216 slots: one pass, the grid it always had.
    try std.testing.expectEqual(
        @as(u32, 1),
        groupedRowBlockPasses(20, 10, grouped_target_blocks),
    );
    try std.testing.expectEqual(@as(u32, 80), gridRows(80, 1));
    // The same launch on the fused gate/up kernel, which holds 3 blocks a
    // multiprocessor (72 registers): 200 blocks do not fit its 108 slots, so
    // it runs two passes a block on 100 blocks - one wave.
    try std.testing.expectEqual(
        @as(u32, 2),
        groupedRowBlockPasses(20, 10, grouped_fused_target_blocks),
    );
    try std.testing.expectEqual(@as(u32, 10), gridRows(20, 2));
    try std.testing.expectEqual(
        @as(u32, 1),
        groupedRowBlockPasses(20, 1, grouped_fused_target_blocks),
    );
    // Seven groups: two passes is 280 blocks (over the card) and three is not a
    // divisor of 80, so the passes stay even at four.
    try std.testing.expectEqual(
        @as(u32, 4),
        groupedRowBlockPasses(80, 7, grouped_target_blocks),
    );
    // More groups than the card has blocks: the loop falls back to one row block
    // a block and the grid's `.x` is the whole row-block count.
    try std.testing.expectEqual(
        @as(u32, 80),
        groupedRowBlockPasses(80, grouped_target_blocks + 1, grouped_target_blocks),
    );
}

test "the grouped f32 nvfp4 gemv is bit-identical to one launch per expert" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "gemv_nvfp4_f32_split_grouped",
        std.mem.span(harness.kernels.nvfp4_f32_split_grouped.name),
    );
    try std.testing.expect(harness.kernels.nvfp4_f32_split_grouped.handle !=
        harness.kernels.nvfp4_f32_split_rows.handle);

    // A routed expert's gate/up shape and its down shape, each with the ten
    // experts a decode token selects - the shape the 1.91x was measured on -
    // plus a single group (the degenerate case the launch must survive) and two
    // groups that straddle a block boundary of the 40-byte record.
    try checkNvfp4F32GroupedAgree(&harness, .{ .n = 640, .k = 2560 }, 10);
    try checkNvfp4F32GroupedAgree(&harness, .{ .n = 2560, .k = 640 }, 10);
    try checkNvfp4F32GroupedAgree(&harness, .{ .n = 640, .k = 2560 }, 1);
    try checkNvfp4F32GroupedAgree(&harness, .{ .n = 640, .k = 2560 }, 3);
    // The multi-pass grid: 80 row blocks x 7 groups is four passes a block, and
    // 80 rows x 10 groups is the decode down's own 200-block grid. Both must
    // write the per-row launches' words, which is what says the row block a
    // pass reaches - not `blockIdx.x` - is only a scheduling choice.
    try checkNvfp4F32GroupedAgree(&harness, .{ .n = 2560, .k = 640 }, 7);
    try checkNvfp4F32GroupedAgree(&harness, .{ .n = 2560, .k = 640 }, 1);
}

/// A miss record (`moe_route_resolve`'s inert row) carries `x == nullptr`: the
/// two one-token grouped kernels must zero that group's destination row and
/// read nothing through the unresolved pointers. The A2 no-sync route path
/// launches these kernels before the host sees the miss, so this is what keeps
/// the void token finite (zero products) instead of faulting.
fn checkNvfp4F32GroupedMissZeroes(
    harness: *Harness,
    shape: Shape,
    comptime gate_up: bool,
) !void {
    assert(shape.n > 0);
    assert(shape.n % lanes_per_row == 0);
    assert(shape.k % 32 == 0);

    const allocator = std.testing.allocator;
    const groups: usize = 2;
    const packed_per = @as(usize, shape.n) * (shape.k / 2);
    const scale_per = @as(usize, shape.n) * (shape.k / nvfp4_block_elems);
    const packed_weights = try allocator.alloc(u8, packed_per);
    defer allocator.free(packed_weights);
    const scales = try allocator.alloc(u8, scale_per);
    defer allocator.free(scales);
    const rows_host = try allocator.alloc(f32, shape.k);
    defer allocator.free(rows_host);
    const original = try allocator.alloc(f32, shape.k);
    defer allocator.free(original);
    var random_state = std.Random.DefaultPrng.init(0x00a2_0100 + shape.n +
        @as(u32, @intFromBool(gate_up)));
    const random = random_state.random();
    fillNormal(random, rows_host, activation_scale);
    const base_scale_2: f32 = 1.0 / (6.0 * 448.0);
    for (0..shape.n) |row| {
        fillNormal(random, original, weight_scale);
        quantiseNvfp4Row(
            original,
            packed_weights[row * (shape.k / 2) ..][0 .. shape.k / 2],
            scales[row * (shape.k / nvfp4_block_elems) ..][0 .. shape.k / nvfp4_block_elems],
            base_scale_2,
        );
    }
    const weights_device = try upload(&harness.stream, packed_weights);
    defer weights_device.free();
    const scales_device = try upload(&harness.stream, scales);
    defer scales_device.free();
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(rows_host));
    defer x.free();
    const destination = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * groups * f32_bytes),
    );
    defer destination.free();
    const single = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * f32_bytes),
    );
    defer single.free();
    // A nonzero sentinel, so a group the kernel never wrote cannot pass as a
    // zeroed row.
    try harness.stream.fill_byte(&destination, 0x3f);
    try harness.stream.fill_byte(&single, 0x3c);

    if (gate_up) {
        const live = F32GroupPair{
            .w_packed_gate = weights_device.pointer,
            .w_scales_gate = scales_device.pointer,
            .w_packed_up = weights_device.pointer,
            .w_scales_up = scales_device.pointer,
            .x = x.pointer,
            .y = destination.pointer,
            .gate_scale_2 = base_scale_2,
            .up_scale_2 = base_scale_2,
        };
        var miss = std.mem.zeroes(F32GroupPair);
        miss.y = destination.pointer + @as(u64, shape.n) * f32_bytes;
        const table_host = [_]F32GroupPair{ live, miss };
        const table = try upload(&harness.stream, std.mem.sliceAsBytes(table_host[0..]));
        defer table.free();
        try launchGemvNvfp4F32SplitGroupedGateUp(
            &harness.kernels,
            &harness.stream,
            &table,
            shape.n,
            shape.k,
            groups,
        );
        var solo = live;
        solo.y = single.pointer;
        const solo_host = [_]F32GroupPair{solo};
        const solo_table = try upload(&harness.stream, std.mem.sliceAsBytes(solo_host[0..]));
        defer solo_table.free();
        try launchGemvNvfp4F32SplitGroupedGateUp(
            &harness.kernels,
            &harness.stream,
            &solo_table,
            shape.n,
            shape.k,
            1,
        );
    } else {
        const live = F32Group{
            .w_packed = weights_device.pointer,
            .w_scales = scales_device.pointer,
            .x = x.pointer,
            .y = destination.pointer,
            .scale_2 = base_scale_2,
            .pad = 0,
        };
        var miss = std.mem.zeroes(F32Group);
        miss.y = destination.pointer + @as(u64, shape.n) * f32_bytes;
        const table_host = [_]F32Group{ live, miss };
        const table = try upload(&harness.stream, std.mem.sliceAsBytes(table_host[0..]));
        defer table.free();
        try launchGemvNvfp4F32SplitGrouped(
            &harness.kernels,
            &harness.stream,
            &table,
            shape.n,
            shape.k,
            groups,
        );
        var solo = live;
        solo.y = single.pointer;
        const solo_host = [_]F32Group{solo};
        const solo_table = try upload(&harness.stream, std.mem.sliceAsBytes(solo_host[0..]));
        defer solo_table.free();
        try launchGemvNvfp4F32SplitGrouped(
            &harness.kernels,
            &harness.stream,
            &solo_table,
            shape.n,
            shape.k,
            1,
        );
    }
    try harness.stream.synchronize();

    const got = try allocator.alloc(f32, shape.n * groups);
    defer allocator.free(got);
    try download(&harness.stream, &destination, std.mem.sliceAsBytes(got));
    const want = try allocator.alloc(f32, shape.n);
    defer allocator.free(want);
    try download(&harness.stream, &single, std.mem.sliceAsBytes(want));
    // The live group still computes what one group alone computes, and it is
    // not the sentinel: the guard did not disturb it.
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(want),
        std.mem.sliceAsBytes(got[0..shape.n]),
    );
    var nonzero = false;
    for (want) |value| nonzero = nonzero or value != 0.0;
    try std.testing.expect(nonzero);
    // The miss group's destination row is zeroed, over every element.
    for (got[shape.n..]) |value| try std.testing.expectEqual(@as(f32, 0.0), value);
    std.debug.print(
        "  nvfp4_f32 grouped {d}x{d} ({s}): null-activation group zeroed, live group unchanged\n",
        .{ shape.n, shape.k, if (gate_up) "gate/up" else "down" },
    );
}

test "a grouped nvfp4 miss record with a null activation writes a zero row" {
    var harness = try Harness.open();
    defer harness.close();

    try checkNvfp4F32GroupedMissZeroes(&harness, .{ .n = 640, .k = 2560 }, true);
    try checkNvfp4F32GroupedMissZeroes(&harness, .{ .n = 2560, .k = 640 }, false);
    // A shape whose rows do not fill the last 32-row block, so the guard's row
    // loop is checked past the last full block too.
    try checkNvfp4F32GroupedMissZeroes(&harness, .{ .n = 200, .k = 128 }, true);
}

test "the row-batched grouped nvfp4 gemv is bit-identical to one launch per expert and row" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "gemv_nvfp4_f32_split_grouped_rows",
        std.mem.span(harness.kernels.nvfp4_f32_split_grouped_rows.name),
    );
    try std.testing.expectEqualStrings(
        "gemv_nvfp4_f32_split_grouped_gate_up_rows",
        std.mem.span(harness.kernels.nvfp4_f32_split_grouped_gate_up_rows.name),
    );
    try std.testing.expect(harness.kernels.nvfp4_f32_split_grouped_gate_up_rows.handle !=
        harness.kernels.nvfp4_f32_split_grouped.handle);

    // The routed expert's gate/up and down shapes at the verify's row counts:
    // a one-row group beside a two-row one (the tile), a group past the tile
    // (three and five rows - a k + 1 verify's worst expert), the ten experts a
    // token selects, and the single group the launch must survive.
    const gate_up: Shape = .{ .n = 640, .k = 2560 };
    const down: Shape = .{ .n = 2560, .k = 640 };
    try checkNvfp4F32GroupedRowsAgree(&harness, gate_up, down, 5, 5);
    try checkNvfp4F32GroupedRowsAgree(&harness, gate_up, down, 10, 2);
    try checkNvfp4F32GroupedRowsAgree(&harness, gate_up, down, 1, 1);
    try checkNvfp4F32GroupedRowsAgree(&harness, gate_up, down, 7, 3);
    try checkNvfp4F32GroupedRowsAgree(&harness, gate_up, down, 10, 5);
}

/// Byte-for-byte comparison of the **row-batched grouped** kernels against the
/// row-batched launch the decode form used per expert (`split_rows`) and the
/// fused single-row grouped launch, one launch per (group, row).
///
/// `gate_up` is the shape of the fused gate/up pair (`n` the intermediate width,
/// `k` the hidden width) and `down` the transposed shape of the projection that
/// consumes the fused kernel's `act` rows - the two are a pair, since the down
/// kernel reads the gate/up kernel's output.
///
/// Group `g` carries `1 + g % rows_max` rows, each reading its own activation
/// row from a permuted gather and landing in its own destination row: a table
/// that ignored `m`, `act_first` or the row list would still produce plausible
/// numbers and must be caught by the bytes.
fn checkNvfp4F32GroupedRowsAgree(
    harness: *Harness,
    gate_up: Shape,
    down: Shape,
    group_count: u32,
    rows_max: u32,
) !void {
    assert(gate_up.n > 0 and gate_up.k > 0);
    assert(down.n == gate_up.k and down.k == gate_up.n);
    assert(gate_up.n % lanes_per_row == 0 and down.n % lanes_per_row == 0);
    assert(gate_up.k % 32 == 0 and down.k % 32 == 0);
    assert(group_count > 0);
    assert(rows_max > 0);

    const allocator = std.testing.allocator;
    const groups: usize = group_count;
    var total_rows: usize = 0;
    for (0..groups) |group| total_rows += 1 + (group % rows_max);
    const gate_packed_per = @as(usize, gate_up.n) * (gate_up.k / 2);
    const gate_scale_per = @as(usize, gate_up.n) * (gate_up.k / nvfp4_block_elems);
    const down_packed_per = @as(usize, down.n) * (down.k / 2);
    const down_scale_per = @as(usize, down.n) * (down.k / nvfp4_block_elems);
    const packed_host = try allocator.alloc(u8, 2 * groups * gate_packed_per +
        groups * down_packed_per);
    defer allocator.free(packed_host);
    const scales = try allocator.alloc(u8, 2 * groups * gate_scale_per +
        groups * down_scale_per);
    defer allocator.free(scales);
    const rows_host = try allocator.alloc(f32, total_rows * gate_up.k);
    defer allocator.free(rows_host);
    const original = try allocator.alloc(f32, @max(gate_up.k, down.k));
    defer allocator.free(original);

    var random_state = std.Random.DefaultPrng.init(0x00a7_0100 + gate_up.n + rows_max);
    const random = random_state.random();
    fillNormal(random, rows_host, activation_scale);
    const base_scale_2: f32 = 1.0 / (6.0 * 448.0);
    const scale_2_of = struct {
        fn get(base: f32, slot: usize) f32 {
            return base * (1.0 + 0.25 * @as(f32, @floatFromInt(slot)));
        }
    }.get;
    const gate_up_base = 0;
    const down_base = 2 * groups * gate_packed_per;
    for (0..2 * groups) |slot| {
        const scale_2 = scale_2_of(base_scale_2, slot);
        for (0..gate_up.n) |row| {
            const at = slot * @as(usize, gate_up.n) + row;
            fillNormal(random, original[0..gate_up.k], weight_scale);
            quantiseNvfp4Row(
                original[0..gate_up.k],
                packed_host[gate_up_base + at * (gate_up.k / 2) ..][0 .. gate_up.k / 2],
                scales[at * (gate_up.k / nvfp4_block_elems) ..][0 .. gate_up.k / nvfp4_block_elems],
                scale_2,
            );
        }
    }
    const down_scales_base = 2 * groups * gate_scale_per;
    for (0..groups) |group| {
        const scale_2 = scale_2_of(base_scale_2, 2 * groups + group);
        for (0..down.n) |row| {
            const at = group * @as(usize, down.n) + row;
            fillNormal(random, original[0..down.k], weight_scale);
            quantiseNvfp4Row(
                original[0..down.k],
                packed_host[down_base + at * (down.k / 2) ..][0 .. down.k / 2],
                scales[down_scales_base + at * (down.k / nvfp4_block_elems) ..][0 .. down.k / nvfp4_block_elems],
                scale_2,
            );
        }
    }

    // The gather and the scatter are both permutations of the pair list, so a
    // kernel that read its row as `row_base + b` in place of the list is caught.
    const x_rows_host = try allocator.alloc(i32, total_rows);
    defer allocator.free(x_rows_host);
    const y_rows_host = try allocator.alloc(i32, total_rows);
    defer allocator.free(y_rows_host);
    for (0..total_rows) |index| {
        x_rows_host[index] = @intCast(total_rows - 1 - index);
        y_rows_host[index] = @intCast((index * 7) % total_rows);
    }

    const weights_device = try upload(&harness.stream, packed_host);
    defer weights_device.free();
    const scales_device = try upload(&harness.stream, scales);
    defer scales_device.free();
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(rows_host));
    defer x.free();
    const x_rows = try upload(&harness.stream, std.mem.sliceAsBytes(x_rows_host));
    defer x_rows.free();
    const y_rows = try upload(&harness.stream, std.mem.sliceAsBytes(y_rows_host));
    defer y_rows.free();
    // Identity row indices over the `act` matrix, for the down reference's
    // gather: a group's `act` rows are the contiguous span from `x_first`.
    const act_index_host = try allocator.alloc(i32, total_rows);
    defer allocator.free(act_index_host);
    for (0..total_rows) |index| act_index_host[index] = @intCast(index);
    const act_index = try upload(&harness.stream, std.mem.sliceAsBytes(act_index_host));
    defer act_index.free();

    // The `act` rows are the fused gate/up kernel's output rows, `gate_up.n`
    // wide; the down projection reads them as `down.k` wide - the same width by
    // construction. Its output rows are `down.n` wide.
    const act_reference = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, total_rows) * gate_up.n * f32_bytes),
    );
    defer act_reference.free();
    const act_fused = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, total_rows) * gate_up.n * f32_bytes),
    );
    defer act_fused.free();
    const down_reference = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, total_rows) * down.n * f32_bytes),
    );
    defer down_reference.free();
    const down_grouped = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, total_rows) * down.n * f32_bytes),
    );
    defer down_grouped.free();
    const act_counted = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, total_rows) * gate_up.n * f32_bytes),
    );
    defer act_counted.free();
    const down_counted = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, total_rows) * down.n * f32_bytes),
    );
    defer down_counted.free();
    // The resolver's `[miss_flag, distinct, ...]`: the device-counted launches
    // read `distinct` from `status[1]`, not from the table's capacity.
    const status_host = [2]u32{ 0, @intCast(groups) };
    const status = try upload(&harness.stream, std.mem.sliceAsBytes(status_host[0..]));
    defer status.free();

    // Two all-zero trailing records stand where the resolver puts the groups
    // past `distinct`; a no-readback step launches over the route's pair count
    // without waiting for `distinct`, and an `m == 0` record must be a no-op.
    const inert_trailing: usize = 2;
    const pair_rows = try allocator.alloc(F32GroupPairRows, groups + inert_trailing);
    defer allocator.free(pair_rows);
    const down_rows = try allocator.alloc(F32GroupRows, groups + inert_trailing);
    defer allocator.free(down_rows);
    @memset(pair_rows[groups..], std.mem.zeroes(F32GroupPairRows));
    @memset(down_rows[groups..], std.mem.zeroes(F32GroupRows));
    {
        var first: u32 = 0;
        for (0..groups) |group| {
            const m: u32 = 1 + @as(u32, @intCast(group)) % rows_max;
            pair_rows[group] = .{
                .w_packed_gate = weights_device.pointer +
                    gate_up_base + 2 * group * gate_packed_per,
                .w_scales_gate = scales_device.pointer +
                    2 * group * gate_scale_per,
                .w_packed_up = weights_device.pointer +
                    gate_up_base + (2 * group + 1) * gate_packed_per,
                .w_scales_up = scales_device.pointer +
                    (2 * group + 1) * gate_scale_per,
                .x_rows = x_rows.pointer + @as(u64, first) * @sizeOf(i32),
                .gate_scale_2 = scale_2_of(base_scale_2, 2 * group),
                .up_scale_2 = scale_2_of(base_scale_2, 2 * group + 1),
                .act_first = @intCast(first),
                .m = @intCast(m),
            };
            down_rows[group] = .{
                .w_packed = weights_device.pointer +
                    down_base + group * down_packed_per,
                .w_scales = scales_device.pointer +
                    down_scales_base + group * down_scale_per,
                .y_rows = y_rows.pointer + @as(u64, first) * @sizeOf(i32),
                .scale_2 = scale_2_of(base_scale_2, 2 * groups + group),
                .x_first = @intCast(first),
                .m = @intCast(m),
                .pad = 0,
            };
            first += m;
        }
        try std.testing.expectEqual(@as(u32, @intCast(total_rows)), first);
    }

    // Reference, per (group, row): the fused single-row grouped launch for that
    // pair, which is the fused kernel the decode form issues per expert and row.
    for (0..groups) |group| {
        const first_rows: u64 = rowOffset(group, rows_max);
        const m: u32 = 1 + @as(u32, @intCast(group)) % rows_max;
        const pair_record = try allocator.alloc(F32GroupPair, 1);
        defer allocator.free(pair_record);
        for (0..m) |b| {
            pair_record[0] = .{
                .w_packed_gate = weights_device.pointer +
                    gate_up_base + 2 * group * gate_packed_per,
                .w_scales_gate = scales_device.pointer +
                    2 * group * gate_scale_per,
                .w_packed_up = weights_device.pointer +
                    gate_up_base + (2 * group + 1) * gate_packed_per,
                .w_scales_up = scales_device.pointer +
                    (2 * group + 1) * gate_scale_per,
                .x = x.pointer +
                    @as(u64, @intCast(x_rows_host[first_rows + b])) *
                        gate_up.k * f32_bytes,
                .y = act_reference.pointer +
                    (first_rows + b) * gate_up.n * f32_bytes,
                .gate_scale_2 = scale_2_of(base_scale_2, 2 * group),
                .up_scale_2 = scale_2_of(base_scale_2, 2 * group + 1),
            };
            const table = try upload(&harness.stream, std.mem.sliceAsBytes(pair_record));
            defer table.free();
            try launchGemvNvfp4F32SplitGroupedGateUp(
                &harness.kernels,
                &harness.stream,
                &table,
                gate_up.n,
                gate_up.k,
                1,
            );
        }
    }

    const pair_table = try upload(&harness.stream, std.mem.sliceAsBytes(pair_rows));
    defer pair_table.free();
    try launchGemvNvfp4F32SplitGroupedGateUpRows(
        &harness.kernels,
        &harness.stream,
        &pair_table,
        &x,
        &act_fused,
        gate_up.n,
        gate_up.k,
        @intCast(groups + inert_trailing),
    );
    const down_table = try upload(&harness.stream, std.mem.sliceAsBytes(down_rows));
    defer down_table.free();
    try launchGemvNvfp4F32SplitGroupedRows(
        &harness.kernels,
        &harness.stream,
        &down_table,
        &act_fused,
        &down_grouped,
        down.n,
        down.k,
        @intCast(groups + inert_trailing),
    );
    // The same tables through the device-counted form: `status[1]` is the live
    // group count and the trailing inert records are never indexed.
    try launchGemvNvfp4F32SplitGroupedGateUpRowsCounted(
        &harness.kernels,
        &harness.stream,
        &pair_table,
        &status,
        &x,
        &act_counted,
        gate_up.n,
        gate_up.k,
        @intCast(groups + inert_trailing),
    );
    try launchGemvNvfp4F32SplitGroupedRowsCounted(
        &harness.kernels,
        &harness.stream,
        &down_table,
        &status,
        &act_counted,
        &down_counted,
        down.n,
        down.k,
        @intCast(groups + inert_trailing),
    );

    // The down reference: the row-batched launch per expert over its contiguous
    // `act` rows, which is the call the decode form made per expert.
    for (0..groups) |group| {
        const first_rows: u64 = rowOffset(group, rows_max);
        const m: u32 = 1 + @as(u32, @intCast(group)) % rows_max;
        const w = subView(
            weights_device,
            down_base + group * down_packed_per,
            down_packed_per,
        );
        const s = subView(
            scales_device,
            down_scales_base + group * down_scale_per,
            down_scale_per,
        );
        try launchGemvNvfp4F32SplitRows(
            &harness.kernels,
            &harness.stream,
            &w,
            &s,
            scale_2_of(base_scale_2, 2 * groups + group),
            &act_reference,
            subView(act_index, first_rows * @sizeOf(i32), @as(u64, m) * @sizeOf(i32)),
            &down_reference,
            subView(y_rows, first_rows * @sizeOf(i32), @as(u64, m) * @sizeOf(i32)),
            1,
            down.n,
            down.k,
            m,
        );
    }
    try harness.stream.synchronize();

    // The two comparisons: the fused outputs at `gate_up.n` a row and the down
    // outputs at `down.n` a row.
    const want_act = try allocator.alloc(f32, total_rows * gate_up.n);
    defer allocator.free(want_act);
    const got_act = try allocator.alloc(f32, total_rows * gate_up.n);
    defer allocator.free(got_act);
    const want_down = try allocator.alloc(f32, total_rows * down.n);
    defer allocator.free(want_down);
    const got_down = try allocator.alloc(f32, total_rows * down.n);
    defer allocator.free(got_down);
    const got_act_counted = try allocator.alloc(f32, total_rows * gate_up.n);
    defer allocator.free(got_act_counted);
    const got_down_counted = try allocator.alloc(f32, total_rows * down.n);
    defer allocator.free(got_down_counted);
    try download(&harness.stream, &act_reference, std.mem.sliceAsBytes(want_act));
    try download(&harness.stream, &act_fused, std.mem.sliceAsBytes(got_act));
    try download(&harness.stream, &down_reference, std.mem.sliceAsBytes(want_down));
    try download(&harness.stream, &down_grouped, std.mem.sliceAsBytes(got_down));
    try download(&harness.stream, &act_counted, std.mem.sliceAsBytes(got_act_counted));
    try download(&harness.stream, &down_counted, std.mem.sliceAsBytes(got_down_counted));
    const sides = [_]struct {
        name: []const u8,
        width: u32,
        want: []const f32,
        got: []const f32,
    }{
        .{ .name = "gate_up", .width = gate_up.n, .want = want_act, .got = got_act },
        .{ .name = "down", .width = down.n, .want = want_down, .got = got_down },
        .{ .name = "gate_up counted", .width = gate_up.n, .want = want_act, .got = got_act_counted },
        .{ .name = "down counted", .width = down.n, .want = want_down, .got = got_down_counted },
    };
    for (sides) |side| {
        var magnitude: f32 = 0.0;
        for (side.got) |value| magnitude = @max(magnitude, @abs(value));
        try std.testing.expect(magnitude > 0.0);
        if (!std.mem.eql(
            u8,
            std.mem.sliceAsBytes(side.want),
            std.mem.sliceAsBytes(side.got),
        )) {
            var first_bad: usize = 0;
            while (first_bad < side.want.len and
                @as(u32, @bitCast(side.want[first_bad])) ==
                    @as(u32, @bitCast(side.got[first_bad]))) : (first_bad += 1)
            {}
            std.debug.print(
                "  FAIL grouped rows {s} {d}x{d}: word {d} (row {d} col {d}) " ++
                    "differs, {d} rows over {d} groups\n",
                .{
                    side.name,
                    side.width,
                    side.want.len / side.width,
                    first_bad,
                    first_bad / side.width,
                    first_bad % side.width,
                    total_rows,
                    group_count,
                },
            );
            return error.Nvfp4F32GroupedRowsMismatch;
        }
    }
    std.debug.print(
        "  nvfp4_f32 grouped rows gate_up {d}x{d} down {d}x{d}: {d} rows over " ++
            "{d} groups (+{d} inert trailing) byte-identical to the row-batched launches\n",
        .{
            gate_up.n,
            gate_up.k,
            down.n,
            down.k,
            total_rows,
            group_count,
            inert_trailing,
        },
    );
}

/// First pair index group `group` owns when the groups own `1 + g % rows_max`
/// rows each - the same running count the records above use.
fn rowOffset(group: usize, rows_max: u32) u64 {
    assert(rows_max > 0);

    var sum: u64 = 0;
    for (0..group) |before| sum += 1 + before % rows_max;
    return sum;
}

/// Byte-for-byte comparison of `gemv_nvfp4_f32_split_grouped` against one
/// single-row launch per group, at one shape and `group_count` groups.
///
/// Each group is a **different** weight matrix, a **different** activation row
/// and a **different** per-tensor scale, into its own destination row: the
/// grouped grid's only change is which block reads which matrix, so a group
/// table that mixed two groups up (or ignored a record's `scale_2`) would
/// still produce plausible numbers and must be caught by the bytes.
fn checkNvfp4F32GroupedAgree(harness: *Harness, shape: Shape, group_count: u32) !void {
    assert(shape.n > 0);
    assert(shape.n % lanes_per_row == 0);
    assert(shape.k % 32 == 0);
    assert(group_count > 0);

    const allocator = std.testing.allocator;
    const groups: usize = group_count;
    const packed_per = @as(usize, shape.n) * (shape.k / 2);
    const scale_per = @as(usize, shape.n) * (shape.k / nvfp4_block_elems);
    const packed_weights = try allocator.alloc(u8, packed_per * groups);
    defer allocator.free(packed_weights);
    const scales = try allocator.alloc(u8, scale_per * groups);
    defer allocator.free(scales);
    const rows_host = try allocator.alloc(f32, groups * shape.k);
    defer allocator.free(rows_host);
    const original = try allocator.alloc(f32, shape.k);
    defer allocator.free(original);

    var random_state = std.Random.DefaultPrng.init(0x0096_0100 + shape.n + group_count);
    const random = random_state.random();
    fillNormal(random, rows_host, activation_scale);
    // One per-tensor scale per group, distinct so that a record's `scale_2` is
    // load-bearing: the weights are quantised against the same value the record
    // carries, which is what the checkpoint's per-tensor scale is.
    const base_scale_2: f32 = 1.0 / (6.0 * 448.0);
    const scale_2_of = struct {
        fn get(base: f32, index: usize) f32 {
            return base * (1.0 + 0.25 * @as(f32, @floatFromInt(index)));
        }
    }.get;
    for (0..groups) |group| {
        const scale_2 = scale_2_of(base_scale_2, group);
        for (0..shape.n) |row| {
            const at = group * @as(usize, shape.n) + row;
            fillNormal(random, original, weight_scale);
            quantiseNvfp4Row(
                original,
                packed_weights[at * (shape.k / 2) ..][0 .. shape.k / 2],
                scales[at * (shape.k / nvfp4_block_elems) ..][0 .. shape.k / nvfp4_block_elems],
                scale_2,
            );
        }
    }

    const weights_device = try upload(&harness.stream, packed_weights);
    defer weights_device.free();
    const scales_device = try upload(&harness.stream, scales);
    defer scales_device.free();
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(rows_host));
    defer x.free();
    const reference = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * group_count * f32_bytes),
    );
    defer reference.free();
    const grouped = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * group_count * f32_bytes),
    );
    defer grouped.free();

    // The reference: one launch per group, which is what the routed decode
    // issued per (layer, expert, projection).
    for (0..groups) |group| {
        const group_weights = subView(
            weights_device,
            @as(u64, group) * packed_per,
            packed_per,
        );
        const group_scales = subView(
            scales_device,
            @as(u64, group) * scale_per,
            scale_per,
        );
        const source = subView(
            x,
            @as(u64, group) * shape.k * f32_bytes,
            @as(u64, shape.k) * f32_bytes,
        );
        const out = subView(
            reference,
            @as(u64, group) * shape.n * f32_bytes,
            @as(u64, shape.n) * f32_bytes,
        );
        try launchGemvNvfp4F32Split(
            &harness.kernels,
            &harness.stream,
            &group_weights,
            &group_scales,
            scale_2_of(base_scale_2, group),
            &source,
            &out,
            shape.n,
            shape.k,
        );
    }

    // The grouped launch: one record per group, built on the host exactly as
    // `exec.routedExpertSlabGrouped` builds it.
    const records = try allocator.alloc(F32Group, groups);
    defer allocator.free(records);
    for (records, 0..) |*record, group| {
        record.* = .{
            .w_packed = weights_device.pointer + @as(u64, group) * packed_per,
            .w_scales = scales_device.pointer + @as(u64, group) * scale_per,
            .x = x.pointer + @as(u64, group) * shape.k * f32_bytes,
            .y = grouped.pointer + @as(u64, group) * shape.n * f32_bytes,
            .scale_2 = scale_2_of(base_scale_2, group),
            .pad = 0,
        };
    }
    try std.testing.expectEqual(
        @as(u64, group_count) * f32_group_bytes,
        records.len * @sizeOf(F32Group),
    );
    const table = try upload(&harness.stream, std.mem.sliceAsBytes(records));
    defer table.free();
    try launchGemvNvfp4F32SplitGrouped(
        &harness.kernels,
        &harness.stream,
        &table,
        shape.n,
        shape.k,
        group_count,
    );
    try harness.stream.synchronize();

    const reference_host = try allocator.alloc(f32, groups * shape.n);
    defer allocator.free(reference_host);
    const grouped_host = try allocator.alloc(f32, groups * shape.n);
    defer allocator.free(grouped_host);
    try download(&harness.stream, &reference, std.mem.sliceAsBytes(reference_host));
    try download(&harness.stream, &grouped, std.mem.sliceAsBytes(grouped_host));

    // Non-vacuity: the grouped launch wrote values, and they are not one group's
    // product repeated (a table that ignored `blockIdx.y` would repeat it).
    var magnitude: f32 = 0.0;
    for (grouped_host) |value| magnitude = @max(magnitude, @abs(value));
    try std.testing.expect(magnitude > 0.0);
    if (group_count > 1) {
        try std.testing.expect(!std.mem.eql(
            u8,
            std.mem.sliceAsBytes(grouped_host[0..shape.n]),
            std.mem.sliceAsBytes(grouped_host[shape.n..][0..shape.n]),
        ));
    }

    for (0..groups) |group| {
        const want = std.mem.sliceAsBytes(reference_host[group * shape.n ..][0..shape.n]);
        const got = std.mem.sliceAsBytes(grouped_host[group * shape.n ..][0..shape.n]);
        if (!std.mem.eql(u8, want, got)) {
            std.debug.print(
                "  FAIL nvfp4_f32 grouped {d}x{d}: group {d} of {d} differs\n",
                .{ shape.n, shape.k, group, group_count },
            );
            return error.Nvfp4F32GroupedMismatch;
        }
    }
    std.debug.print(
        "  nvfp4_f32 grouped {d}x{d}: {d} groups byte-identical to {d} " ++
            "single-row launches\n",
        .{ shape.n, shape.k, group_count, group_count },
    );
}

/// Byte-for-byte comparison of the **token-tiled** bf16 kernel against the
/// row-batched one it replaces, at one shape and `m` rows: gathered and
/// scattered, `y_row_stride` apart, and the head's f32 form. The two kernels
/// change only when a token's term is added inside its own ascending sum, so
/// every output word must be the row-batched kernel's word.
fn checkBf16TiledAgrees(harness: *Harness, shape: Shape, m: u32) !void {
    assert(shape.n > 0);
    assert(shape.k % lanes_per_row == 0);
    assert(m >= tile_tokens);

    const allocator = std.testing.allocator;
    var random_state = std.Random.DefaultPrng.init(0x00b6_7200 + shape.n + m);
    const random = random_state.random();

    const rows_host = try allocator.alloc(f32, @as(usize, m) * shape.k);
    defer allocator.free(rows_host);
    fillNormal(random, rows_host, activation_scale);
    const x_bits = try allocator.alloc(u16, rows_host.len);
    defer allocator.free(x_bits);
    for (rows_host, x_bits) |value, *bits| bits.* = quant.f32_to_bf16(value);

    const weights_host = try allocator.alloc(f32, @as(usize, shape.n) * shape.k);
    defer allocator.free(weights_host);
    fillNormal(random, weights_host, weight_scale);
    const weight_bits = try allocator.alloc(u16, weights_host.len);
    defer allocator.free(weight_bits);
    for (weights_host, weight_bits) |value, *bits| bits.* = quant.f32_to_bf16(value);

    const source = try allocator.alloc(u32, m);
    defer allocator.free(source);
    const destination = try allocator.alloc(u32, m);
    defer allocator.free(destination);
    for (source, 0..) |*slot, index| slot.* = @intCast(index);
    for (destination, 0..) |*slot, index| slot.* = @intCast(index);
    random.shuffle(u32, source);
    random.shuffle(u32, destination);

    const weights_device = try upload(&harness.stream, std.mem.sliceAsBytes(weight_bits));
    defer weights_device.free();
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(x_bits));
    defer x.free();
    const source_device = try upload(&harness.stream, std.mem.sliceAsBytes(source));
    defer source_device.free();
    const destination_device = try upload(&harness.stream, std.mem.sliceAsBytes(destination));
    defer destination_device.free();

    const product_bytes = allocBytes(@as(u64, shape.n) * m * bf16_bytes);
    const batched = try cuda_context.DeviceBuffer.allocate(product_bytes);
    defer batched.free();
    const tiled = try cuda_context.DeviceBuffer.allocate(product_bytes);
    defer tiled.free();
    try launchGemvBf16Rows(
        &harness.kernels,
        &harness.stream,
        &weights_device,
        &x,
        source_device,
        &batched,
        destination_device,
        1,
        shape.n,
        shape.k,
        m,
    );
    try launchGemvBf16RowsTiled(
        &harness.kernels,
        &harness.stream,
        &weights_device,
        &x,
        source_device,
        &tiled,
        destination_device,
        1,
        shape.n,
        shape.k,
        m,
    );

    const row_stride: u32 = shape.n + 5;
    const strided_bytes = allocBytes(@as(u64, m) * row_stride * bf16_bytes);
    const strided_batched = try cuda_context.DeviceBuffer.allocate(strided_bytes);
    defer strided_batched.free();
    const strided_tiled = try cuda_context.DeviceBuffer.allocate(strided_bytes);
    defer strided_tiled.free();
    try launchGemvBf16Rows(
        &harness.kernels,
        &harness.stream,
        &weights_device,
        &x,
        source_device,
        &strided_batched,
        null,
        row_stride,
        shape.n,
        shape.k,
        m,
    );
    try launchGemvBf16RowsTiled(
        &harness.kernels,
        &harness.stream,
        &weights_device,
        &x,
        source_device,
        &strided_tiled,
        null,
        row_stride,
        shape.n,
        shape.k,
        m,
    );

    const head_stride: u32 = shape.n + 3;
    const head_first: u32 = 2;
    const head_bytes = allocBytes(@as(u64, m) * head_stride * f32_bytes);
    const head_batched = try cuda_context.DeviceBuffer.allocate(head_bytes);
    defer head_batched.free();
    const head_tiled = try cuda_context.DeviceBuffer.allocate(head_bytes);
    defer head_tiled.free();
    try launchGemvBf16RowsF32(
        &harness.kernels,
        &harness.stream,
        &weights_device,
        &x,
        source_device,
        &head_batched,
        null,
        head_stride,
        head_first,
        shape.n,
        shape.k,
        m,
    );
    try launchGemvBf16RowsF32Tiled(
        &harness.kernels,
        &harness.stream,
        &weights_device,
        &x,
        source_device,
        &head_tiled,
        null,
        head_stride,
        head_first,
        shape.n,
        shape.k,
        m,
    );
    try harness.stream.synchronize();

    const batched_host = try allocator.alloc(u16, @as(usize, m) * shape.n);
    defer allocator.free(batched_host);
    const tiled_host = try allocator.alloc(u16, @as(usize, m) * shape.n);
    defer allocator.free(tiled_host);
    const strided_batched_host = try allocator.alloc(u16, @as(usize, m) * row_stride);
    defer allocator.free(strided_batched_host);
    const strided_tiled_host = try allocator.alloc(u16, @as(usize, m) * row_stride);
    defer allocator.free(strided_tiled_host);
    const head_batched_host = try allocator.alloc(f32, @as(usize, m) * head_stride);
    defer allocator.free(head_batched_host);
    const head_tiled_host = try allocator.alloc(f32, @as(usize, m) * head_stride);
    defer allocator.free(head_tiled_host);
    try download(&harness.stream, &batched, std.mem.sliceAsBytes(batched_host));
    try download(&harness.stream, &tiled, std.mem.sliceAsBytes(tiled_host));
    try download(&harness.stream, &strided_batched, std.mem.sliceAsBytes(strided_batched_host));
    try download(&harness.stream, &strided_tiled, std.mem.sliceAsBytes(strided_tiled_host));
    try download(&harness.stream, &head_batched, std.mem.sliceAsBytes(head_batched_host));
    try download(&harness.stream, &head_tiled, std.mem.sliceAsBytes(head_tiled_host));

    // Non-vacuity: the tiled launch wrote its own buffer and its rows differ,
    // so a tiled kernel that wrote nothing (or one row repeatedly) cannot pass
    // by agreeing with a matrix of zeros.
    var magnitude: u16 = 0;
    for (tiled_host) |bits| magnitude = @max(magnitude, bits & 0x7fff);
    try std.testing.expect(magnitude > 0);
    var distinct = false;
    for (0..m) |index| {
        if (!std.mem.eql(
            u8,
            std.mem.sliceAsBytes(tiled_host[index * shape.n ..][0..shape.n]),
            std.mem.sliceAsBytes(tiled_host[0..shape.n]),
        )) distinct = true;
    }
    try std.testing.expect(distinct or m == 1);

    if (!std.mem.eql(u8, std.mem.sliceAsBytes(batched_host), std.mem.sliceAsBytes(tiled_host))) {
        std.debug.print(
            "  FAIL bf16 tiled {d}x{d} m={d}: gathered+scattered bytes differ\n",
            .{ shape.n, shape.k, m },
        );
        return error.Bf16TiledMismatch;
    }
    if (!std.mem.eql(u8, std.mem.sliceAsBytes(strided_batched_host), std.mem.sliceAsBytes(strided_tiled_host))) {
        std.debug.print(
            "  FAIL bf16 tiled strided {d}x{d} m={d}: bytes differ\n",
            .{ shape.n, shape.k, m },
        );
        return error.Bf16TiledMismatch;
    }
    if (!std.mem.eql(u8, std.mem.sliceAsBytes(head_batched_host), std.mem.sliceAsBytes(head_tiled_host))) {
        std.debug.print(
            "  FAIL bf16 tiled f32 head {d}x{d} m={d}: bytes differ\n",
            .{ shape.n, shape.k, m },
        );
        return error.Bf16TiledMismatch;
    }
    std.debug.print(
        "  bf16 tiled {d}x{d} m={d}: byte-identical to the row-batched form " ++
            "(gathered + scattered, strided, f32 head)\n",
        .{ shape.n, shape.k, m },
    );
}

/// Byte-for-byte comparison of the **token-tiled** NVFP4 split kernel against
/// the row-batched one, at one shape and `m` rows: gathered and scattered, and
/// the `[gate | up]` interleave the slab MoE writes through.
fn checkNvfp4F32TiledAgrees(harness: *Harness, shape: Shape, m: u32) !void {
    assert(shape.n > 0);
    assert(shape.n % lanes_per_row == 0);
    assert(shape.k % 32 == 0);
    assert(m >= tile_tokens);

    const allocator = std.testing.allocator;
    const packed_bytes = @as(usize, shape.n) * (shape.k / 2);
    const scale_bytes = @as(usize, shape.n) * (shape.k / nvfp4_block_elems);
    const packed_weights = try allocator.alloc(u8, packed_bytes);
    defer allocator.free(packed_weights);
    const scales = try allocator.alloc(u8, scale_bytes);
    defer allocator.free(scales);
    const original = try allocator.alloc(f32, shape.k);
    defer allocator.free(original);
    const rows_host = try allocator.alloc(f32, @as(usize, m) * shape.k);
    defer allocator.free(rows_host);
    const source = try allocator.alloc(u32, m);
    defer allocator.free(source);
    const destination = try allocator.alloc(u32, m);
    defer allocator.free(destination);

    var random_state = std.Random.DefaultPrng.init(0x006a_7200 + shape.n + m);
    const random = random_state.random();
    fillNormal(random, rows_host, activation_scale);
    const weight_scale_2: f32 = 1.0 / (6.0 * 448.0);
    for (0..shape.n) |row| {
        fillNormal(random, original, weight_scale);
        quantiseNvfp4Row(
            original,
            packed_weights[row * (shape.k / 2) ..][0 .. shape.k / 2],
            scales[row * (shape.k / nvfp4_block_elems) ..][0 .. shape.k / nvfp4_block_elems],
            weight_scale_2,
        );
    }
    for (source, 0..) |*slot, index| slot.* = @intCast(index);
    for (destination, 0..) |*slot, index| slot.* = @intCast(index);
    random.shuffle(u32, source);
    random.shuffle(u32, destination);

    const weights_device = try upload(&harness.stream, packed_weights);
    defer weights_device.free();
    const scales_device = try upload(&harness.stream, scales);
    defer scales_device.free();
    const x = try upload(&harness.stream, std.mem.sliceAsBytes(rows_host));
    defer x.free();
    const source_device = try upload(&harness.stream, std.mem.sliceAsBytes(source));
    defer source_device.free();
    const destination_device = try upload(&harness.stream, std.mem.sliceAsBytes(destination));
    defer destination_device.free();

    const product_bytes = allocBytes(@as(u64, shape.n) * m * f32_bytes);
    const batched = try cuda_context.DeviceBuffer.allocate(product_bytes);
    defer batched.free();
    const tiled = try cuda_context.DeviceBuffer.allocate(product_bytes);
    defer tiled.free();
    try launchGemvNvfp4F32SplitRows(
        &harness.kernels,
        &harness.stream,
        &weights_device,
        &scales_device,
        weight_scale_2,
        &x,
        source_device,
        &batched,
        destination_device,
        1,
        shape.n,
        shape.k,
        m,
    );
    try launchGemvNvfp4F32SplitRowsTiled(
        &harness.kernels,
        &harness.stream,
        &weights_device,
        &scales_device,
        weight_scale_2,
        &x,
        source_device,
        &tiled,
        destination_device,
        1,
        shape.n,
        shape.k,
        m,
    );

    // The `[gate | up]` interleave: gate at `2 * b`, up at `2 * b + 1`.
    const interleave_stride: u32 = 2 * shape.n;
    const interleave_bytes = allocBytes(@as(u64, m) * interleave_stride * f32_bytes);
    const interleave_batched = try cuda_context.DeviceBuffer.allocate(interleave_bytes);
    defer interleave_batched.free();
    const interleave_tiled = try cuda_context.DeviceBuffer.allocate(interleave_bytes);
    defer interleave_tiled.free();
    try launchGemvNvfp4F32SplitRows(
        &harness.kernels,
        &harness.stream,
        &weights_device,
        &scales_device,
        weight_scale_2,
        &x,
        source_device,
        &interleave_batched,
        null,
        2,
        shape.n,
        shape.k,
        m,
    );
    try launchGemvNvfp4F32SplitRowsTiled(
        &harness.kernels,
        &harness.stream,
        &weights_device,
        &scales_device,
        weight_scale_2,
        &x,
        source_device,
        &interleave_tiled,
        null,
        2,
        shape.n,
        shape.k,
        m,
    );
    try harness.stream.synchronize();

    const batched_host = try allocator.alloc(f32, @as(usize, m) * shape.n);
    defer allocator.free(batched_host);
    const tiled_host = try allocator.alloc(f32, @as(usize, m) * shape.n);
    defer allocator.free(tiled_host);
    const interleave_batched_host = try allocator.alloc(f32, @as(usize, m) * interleave_stride);
    defer allocator.free(interleave_batched_host);
    const interleave_tiled_host = try allocator.alloc(f32, @as(usize, m) * interleave_stride);
    defer allocator.free(interleave_tiled_host);
    try download(&harness.stream, &batched, std.mem.sliceAsBytes(batched_host));
    try download(&harness.stream, &tiled, std.mem.sliceAsBytes(tiled_host));
    try download(&harness.stream, &interleave_batched, std.mem.sliceAsBytes(interleave_batched_host));
    try download(&harness.stream, &interleave_tiled, std.mem.sliceAsBytes(interleave_tiled_host));

    var magnitude: f32 = 0.0;
    for (tiled_host) |value| magnitude = @max(magnitude, @abs(value));
    try std.testing.expect(magnitude > 0.0);
    var distinct = false;
    for (0..m) |index| {
        if (tiled_host[index * shape.n] != tiled_host[0]) distinct = true;
    }
    try std.testing.expect(distinct or m == 1);

    if (!std.mem.eql(u8, std.mem.sliceAsBytes(batched_host), std.mem.sliceAsBytes(tiled_host))) {
        std.debug.print(
            "  FAIL nvfp4 tiled {d}x{d} m={d}: gathered+scattered bytes differ\n",
            .{ shape.n, shape.k, m },
        );
        return error.Nvfp4TiledMismatch;
    }
    if (!std.mem.eql(
        u8,
        std.mem.sliceAsBytes(interleave_batched_host),
        std.mem.sliceAsBytes(interleave_tiled_host),
    )) {
        std.debug.print(
            "  FAIL nvfp4 tiled {d}x{d} m={d}: [gate | up] interleave differs\n",
            .{ shape.n, shape.k, m },
        );
        return error.Nvfp4TiledMismatch;
    }
    std.debug.print(
        "  nvfp4 tiled {d}x{d} m={d}: byte-identical to the row-batched form " ++
            "(gathered + scattered, and the [gate | up] interleave)\n",
        .{ shape.n, shape.k, m },
    );
}

test "the token-tiled bf16 gemv is bit-identical to the row-batched one" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "gemv_bf16_rows_tiled",
        std.mem.span(harness.kernels.bf16_rows_tiled.name),
    );
    try std.testing.expect(harness.kernels.bf16_rows_tiled.handle !=
        harness.kernels.bf16_rows.handle);

    // One tile exactly (no padding), a route that half-fills the second tile,
    // and a chunk of the GDN block's z projection: the shapes the dense path
    // launches at a 448-token prefill.
    try checkBf16TiledAgrees(&harness, .{ .n = 2560, .k = 640 }, tile_tokens);
    try checkBf16TiledAgrees(&harness, .{ .n = 2560, .k = 640 }, tile_tokens + 7);
    try checkBf16TiledAgrees(&harness, .{ .n = 6144, .k = 2560 }, 37);
    // One whole 448-token chunk of the GDN block's z projection, the shape the
    // dense path actually launches.
    try checkBf16TiledAgrees(&harness, .{ .n = 6144, .k = 2560 }, 448);
}

test "the token-tiled f32 nvfp4 gemv is bit-identical to the row-batched one" {
    var harness = try Harness.open();
    defer harness.close();

    try std.testing.expectEqualStrings(
        "gemv_nvfp4_f32_split_rows_tiled",
        std.mem.span(harness.kernels.nvfp4_f32_split_rows_tiled.name),
    );
    try std.testing.expect(harness.kernels.nvfp4_f32_split_rows_tiled.handle !=
        harness.kernels.nvfp4_f32_split_rows.handle);

    // An expert's gate/up rows at one tile, the 23 rows the 448-token chunk's
    // route averages, and a route long enough for three passes.
    try checkNvfp4F32TiledAgrees(&harness, .{ .n = 640, .k = 2560 }, tile_tokens);
    try checkNvfp4F32TiledAgrees(&harness, .{ .n = 640, .k = 2560 }, 23);
    try checkNvfp4F32TiledAgrees(&harness, .{ .n = 640, .k = 2560 }, 37);
    // A whole 448-token chunk routing to one expert: 28 passes, the longest
    // pass loop the slab MoE can issue.
    try checkNvfp4F32TiledAgrees(&harness, .{ .n = 640, .k = 2560 }, 448);
}

/// Median nanoseconds of one launch of `function` at `shape`, one device event
/// pair per launch - the audit's instrument, so the number is the kernel's own
/// time and not the CPU's launch call. The caller's shape decides the work: a
/// shape with trivial bytes prices the launch itself.
///
/// `packed_weights` and `scales` are parallel copy lists: sample `i` runs
/// against copy `i + 1`, so a caller with enough copies can make every timed
/// launch read a matrix the previous one did not. One copy measures the kernel
/// with the same bytes resident in L2, which is not what a forward does: every
/// launch there is a different expert's slab.
fn medianLaunchNanos(
    harness: *Harness,
    function: kernel.Function,
    rows: u32,
    threads: u32,
    shape: Shape,
    packed_weights: []const cuda_context.DeviceBuffer,
    scales: []const cuda_context.DeviceBuffer,
    x: *const cuda_context.DeviceBuffer,
    y: *const cuda_context.DeviceBuffer,
) !u64 {
    assert(shape.n > 0);
    assert(shape.k > 0);
    assert(timing_samples > 1);
    assert(packed_weights.len > 0);
    assert(scales.len == packed_weights.len);

    // Warm up: load the cubin and fault the buffers in before the samples.
    try emitGemvNvfp4F32(
        function,
        rows,
        threads,
        &harness.stream,
        &packed_weights[0],
        &scales[0],
        harness_weight_scale_2,
        x,
        y,
        shape.n,
        shape.k,
    );
    try harness.stream.synchronize();

    var samples: [timing_samples]u64 = undefined;
    for (&samples, 0..) |*sample, index| {
        const start = try cuda_context.Event.create();
        defer start.destroy();
        const end = try cuda_context.Event.create();
        defer end.destroy();

        const copy = (index + 1) % packed_weights.len;
        try start.record(&harness.stream);
        try emitGemvNvfp4F32(
            function,
            rows,
            threads,
            &harness.stream,
            &packed_weights[copy],
            &scales[copy],
            harness_weight_scale_2,
            x,
            y,
            shape.n,
            shape.k,
        );
        try end.record(&harness.stream);
        try end.synchronize();
        sample.* = try cuda_context.Event.elapsed_nanoseconds(&start, &end);
    }
    return median(samples[0..]);
}

test "the slab gemv's empty launch, both grids" {
    if (!benchMode()) return error.SkipZigTest;

    var harness = try Harness.open();
    defer harness.close();

    // Eight rows, one 32-element unit deep: both grids are a single block, the
    // weight bytes are 144, and the only work left is the block's own setup -
    // the 272-entry decode-table fill and the launch. That is this kernel's
    // floor, and the audit's 15.3 us for a real 640x2560 launch can only be
    // memory behind it.
    const shape: Shape = .{ .n = 8, .k = 32 };
    const packed_weights = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * (shape.k / 2)),
    );
    defer packed_weights.free();
    const scales = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * (shape.k / nvfp4_block_elems)),
    );
    defer scales.free();
    const x = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.k) * f32_bytes),
    );
    defer x.free();
    const y = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, shape.n) * f32_bytes),
    );
    defer y.free();

    const split = try medianLaunchNanos(
        &harness,
        harness.kernels.nvfp4_f32_split,
        split_rows_per_block,
        split_block_threads,
        shape,
        &.{packed_weights},
        &.{scales},
        &x,
        &y,
    );
    const whole = try medianLaunchNanos(
        &harness,
        harness.kernels.nvfp4_f32,
        rows_per_block,
        block_threads,
        shape,
        &.{packed_weights},
        &.{scales},
        &x,
        &y,
    );
    std.debug.print(
        "slab gemv floor (8 rows x 32 deep, one block): split {d} ns, whole-block {d} ns\n",
        .{ split, whole },
    );
    try std.testing.expect(split > 0);
    try std.testing.expect(whole > 0);
}

// The two products one routed expert takes through the slab GEMV, per launch,
// on both grids. Same instrument as the audit (`medianLaunchNanos`: one device
// event pair per launch, so it is the kernel's own time and not the CPU's
// launch call), at the shapes the model actually launches: a 48-layer step runs
// 960 gate/up (640x2560) and 480 down (2560x640) launches on the split grid.
// Any change to `gemv_nvfp4_f32_block` is judged here first, because a per
// launch number cannot hide in a step total.
//
// Each timed launch reads a different weight matrix: 64 copies of the slab are
// 59 MB against this card's 32 MiB L2, so the previous launch's weights are
// evicted, which is the real forward's situation (1440 launches, each a
// different expert's slab). The activation row stays hot, as it does there.
//
// This is the instrument that refuted the activation vector loads (I-065): the
// split kernel's 32 scalar 4-byte activation loads per unit against one 16-byte
// weight load read like an instruction bound, but rewriting them as eight
// `float4` loads left both shapes unchanged here (640x2560 11.68 -> 12.19 us,
// 2560x640 7.74 -> 7.68 us, one run each side) and unchanged in a paired,
// interleaved A/B of the two cubins (400 launches each per shape, cold copies:
// -0.6 % and +0.0 %). The first A/B run showed a 19-22 % win that was entirely
// L2 order: both variants had read the same weight copy back to back.
//
// `INFERNO_BENCH=1 zig build test-gemm-gemv` runs it.
test "the slab gemv's two expert shapes, both grids" {
    if (!benchMode()) return error.SkipZigTest;

    var harness = try Harness.open();
    defer harness.close();

    // One expert's whole slab at the larger orientation: gate and up are
    // [640, 2560] packed nibbles, down is [2560, 640].
    const packed_bytes = allocBytes(@as(u64, 2560) * (2560 / 2));
    const scale_bytes = allocBytes(@as(u64, 2560) * (2560 / nvfp4_block_elems));
    // 32 copies of the slab are 29.5 MB, inside a 32 MiB L2; 64 clear it.
    const slab_copies = 64;
    var weight_copies: [slab_copies]cuda_context.DeviceBuffer = undefined;
    for (&weight_copies) |*copy| {
        copy.* = try cuda_context.DeviceBuffer.allocate(packed_bytes);
    }
    defer for (&weight_copies) |*copy| copy.free();
    var scale_copies: [slab_copies]cuda_context.DeviceBuffer = undefined;
    for (&scale_copies) |*copy| {
        copy.* = try cuda_context.DeviceBuffer.allocate(scale_bytes);
    }
    defer for (&scale_copies) |*copy| copy.free();
    const x = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, 2560) * f32_bytes),
    );
    defer x.free();
    const y = try cuda_context.DeviceBuffer.allocate(
        allocBytes(@as(u64, 2560) * f32_bytes),
    );
    defer y.free();

    const shapes = [_]Shape{
        .{ .n = 640, .k = 2560 },
        .{ .n = 2560, .k = 640 },
    };
    for (shapes) |shape| {
        const split = try medianLaunchNanos(
            &harness,
            harness.kernels.nvfp4_f32_split,
            split_rows_per_block,
            split_block_threads,
            shape,
            &weight_copies,
            &scale_copies,
            &x,
            &y,
        );
        const whole = try medianLaunchNanos(
            &harness,
            harness.kernels.nvfp4_f32,
            rows_per_block,
            block_threads,
            shape,
            &weight_copies,
            &scale_copies,
            &x,
            &y,
        );
        std.debug.print(
            "slab gemv {d}x{d}: split {d} ns ({d} blocks), whole-block {d} ns ({d} blocks)\n",
            .{
                shape.n,
                shape.k,
                split,
                gridRows(shape.n, split_rows_per_block),
                whole,
                gridRows(shape.n, rows_per_block),
            },
        );
        try std.testing.expect(split > 0);
        try std.testing.expect(whole > 0);
    }
}

test "the f16 block-scale gemv agrees with the oracle over the f16 layout" {
    var harness = try Harness.open();
    defer harness.close();
    defer dense_int8.setScalesF16ForTest(null);
    defer dense_int8.setFoldfreeForTest(null);
    dense_int8.setFoldfreeForTest(false);

    const allocator = std.testing.allocator;
    // Two shapes the decode step reads through this family: a GDN projection
    // (`gemv_q8_rows`, BF16 output) and the shared expert's `down`
    // (`gemv_q8_rows_f32x`, f32 output). Small enough to keep the reference
    // cheap; the kernel bodies are the shipped instantiations either way.
    const shapes = [_]Shape{
        .{ .n = 256, .k = 640 },
        .{ .n = 256, .k = 512 },
    };
    const seeds = [_]u64{ 0x0f16_0001, 0x0f16_0002 };

    for (shapes, seeds) |shape, seed| {
        // The f32 layout on the same seeded weights, as the control: its codes
        // and f32 scales are what a kernel reading the f32 grid would produce.
        var f32_weights_random = std.Random.DefaultPrng.init(seed);
        var f32_activation_random = std.Random.DefaultPrng.init(seed ^ 0xffff);
        dense_int8.setScalesF16ForTest(false);
        var f32_case = try prepareQ8(
            allocator,
            shape,
            1,
            f32_weights_random.random(),
            f32_activation_random.random(),
        );
        defer f32_case.deinit();

        var weights_random = std.Random.DefaultPrng.init(seed);
        var activation_random = std.Random.DefaultPrng.init(seed ^ 0xffff);
        dense_int8.setScalesF16ForTest(true);
        var prepared = try prepareQ8(
            allocator,
            shape,
            1,
            weights_random.random(),
            activation_random.random(),
        );
        defer prepared.deinit();
        const scales_per_row: usize = dense_int8.blocksPerRow(shape.k);
        try std.testing.expectEqual(@as(usize, shape.n) * scales_per_row, prepared.scales.len);

        // The device blob the f16 layout holds: the codes the f16 quantiser
        // produced (rounded against the stored f16 scale) and those scales as
        // their 2-byte f16 encoding - the arithmetic the kernels are about to
        // read.
        const narrowed = try allocator.alloc(f16, prepared.scales.len);
        defer allocator.free(narrowed);
        dense_int8.narrowScales(narrowed, prepared.scales);
        const codes_len: usize = @intCast(prepared.codes_bytes);
        const blob = try allocator.alloc(u8, codes_len + narrowed.len * @sizeOf(f16));
        defer allocator.free(blob);
        @memcpy(blob[0..codes_len], prepared.blob[0..codes_len]);
        @memcpy(blob[codes_len..], std.mem.sliceAsBytes(narrowed));

        const weights = try upload(&harness.stream, blob);
        defer weights.free();
        const scales = viewAfter(weights, prepared.codes_bytes);
        const groups: usize = dense_int8.groupElements(shape.k);

        // The reference is the fp32 oracle's product over **this** layout - the
        // codes the blob carries and the widened f16 scales - in f64, so the only
        // terms the bound has to carry are the kernel's own f32 accumulation and
        // its output rounding. The f32 layout's own product over the same
        // seeded weights is built beside it as the control, so a word the kernel
        // wrote has to be closer to the f16 layout's product than to the f32
        // layout's.
        const reference = try allocator.alloc(f64, shape.n);
        defer allocator.free(reference);
        const reference_f32 = try allocator.alloc(f64, shape.n);
        defer allocator.free(reference_f32);
        const magnitude = try allocator.alloc(f64, shape.n);
        defer allocator.free(magnitude);
        for (0..shape.n) |row| {
            var sum: f64 = 0.0;
            var sum_f32: f64 = 0.0;
            var total: f64 = 0.0;
            for (0..shape.k) |column| {
                const code: f64 = @floatFromInt(@as(i8, @bitCast(blob[row * shape.k + column])));
                const code_f32: f64 = @floatFromInt(@as(i8, @bitCast(
                    f32_case.blob[row * shape.k + column],
                )));
                const block = row * scales_per_row + column / groups;
                const wide: f64 = @floatCast(narrowed[block]);
                const scale_f32: f64 = f32_case.scales[block];
                const value = @as(f64, prepared.activation[column]);
                sum += code * wide * value;
                sum_f32 += code_f32 * scale_f32 * value;
                total += @abs(code * wide * value);
            }
            reference[row] = sum;
            reference_f32[row] = sum_f32;
            magnitude[row] = total;
        }

        // ---- the BF16-output form (`gemv_q8_rows`) ----
        const activation_words = try allocator.alloc(u16, shape.k);
        defer allocator.free(activation_words);
        for (activation_words, prepared.activation) |*word, value| {
            word.* = quant.f32_to_bf16(value);
        }
        // This form's input is the **bf16** activation row, so its reference is
        // the product over that row and not over the f32 one.
        const reference_bf16 = try allocator.alloc(f64, shape.n);
        defer allocator.free(reference_bf16);
        const magnitude_bf16 = try allocator.alloc(f64, shape.n);
        defer allocator.free(magnitude_bf16);
        for (0..shape.n) |row| {
            var sum: f64 = 0.0;
            var total: f64 = 0.0;
            for (0..shape.k) |column| {
                const code: f64 = @floatFromInt(@as(i8, @bitCast(blob[row * shape.k + column])));
                const block = row * scales_per_row + column / groups;
                const wide: f64 = @floatCast(narrowed[block]);
                const value: f64 = quant.bf16_to_f32(activation_words[column]);
                sum += code * wide * value;
                total += @abs(code * wide * value);
            }
            reference_bf16[row] = sum;
            magnitude_bf16[row] = total;
        }
        const x_words = try upload(&harness.stream, std.mem.sliceAsBytes(activation_words));
        defer x_words.free();
        const y_bf16 = try cuda_context.DeviceBuffer.allocate(
            allocBytes(@as(u64, shape.n) * bf16_bytes),
        );
        defer y_bf16.free();
        try launchGemvQ8Rows(
            &harness.kernels,
            &harness.stream,
            &weights,
            &scales,
            &x_words,
            null,
            &y_bf16,
            null,
            shape.n,
            shape,
            1,
            null,
        );
        try harness.stream.synchronize();
        const words = try allocator.alloc(u16, shape.n);
        defer allocator.free(words);
        try download(&harness.stream, &y_bf16, std.mem.sliceAsBytes(words));
        var worst_bf16: f64 = 0.0;
        for (words, 0..) |word, row| {
            const measured: f64 = quant.bf16_to_f32(word);
            // The BF16 output rounds to eight mantissa bits, so half an ulp is
            // `|y| * 2^-8`; the f32 accumulation over the contraction is the
            // other term, bounded by the sum of the products' own magnitudes.
            const bound = @abs(reference_bf16[row]) / 256.0 +
                magnitude_bf16[row] * @as(f64, @floatFromInt(shape.k)) * 1.0e-7;
            worst_bf16 = @max(
                worst_bf16,
                @abs(measured - reference_bf16[row]) / @max(bound, 1.0e-30),
            );
        }
        std.debug.print(
            "  f16 scales {d}x{d}: bf16 rows worst {d:.3} of its bound\n",
            .{ shape.n, shape.k, worst_bf16 },
        );
        try std.testing.expect(worst_bf16 <= 1.0);

        // ---- the f32-activation form (`gemv_q8_rows_f32x`) ----
        const x_f32 = try upload(&harness.stream, std.mem.sliceAsBytes(prepared.activation));
        defer x_f32.free();
        const y_f32 = try cuda_context.DeviceBuffer.allocate(
            allocBytes(@as(u64, shape.n) * f32_bytes),
        );
        defer y_f32.free();
        try launchGemvQ8RowsF32x(
            &harness.kernels,
            &harness.stream,
            &weights,
            &scales,
            &x_f32,
            null,
            &y_f32,
            null,
            shape.n,
            0,
            shape,
            1,
            null,
        );
        try harness.stream.synchronize();
        const measured_f32 = try allocator.alloc(f32, shape.n);
        defer allocator.free(measured_f32);
        try download(&harness.stream, &y_f32, std.mem.sliceAsBytes(measured_f32));
        var worst: f64 = 0.0;
        var closer_to_f16: usize = 0;
        for (measured_f32, 0..) |value, row| {
            // No output rounding here: only the f32 accumulation order is left,
            // so the bound is the contraction's own magnitude times f32's eps.
            const bound = magnitude[row] * @as(f64, @floatFromInt(shape.k)) * 1.0e-7;
            const error_absolute = @abs(@as(f64, value) - reference[row]);
            worst = @max(worst, error_absolute / @max(bound, 1.0e-30));
            // The control, and it needs no tolerance to be sensitive: the word
            // this kernel wrote is closer to the **f16** layout's product than
            // to the f32 layout's, which is a claim only a kernel that read the
            // narrowed scales can satisfy.
            if (error_absolute < @abs(@as(f64, value) - reference_f32[row])) {
                closer_to_f16 += 1;
            }
        }
        std.debug.print(
            "  f16 scales {d}x{d}: f32x worst {d:.3} of its bound; {d}/{d} words closer to the f16-layout product\n",
            .{ shape.n, shape.k, worst, closer_to_f16, shape.n },
        );
        try std.testing.expect(worst <= 1.0);
        try std.testing.expect(closer_to_f16 * 4 > shape.n * 3);
    }
}
