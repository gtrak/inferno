// Decode GEMV family: NVFP4 / FP8-blockwise / BF16 weights, BF16 activations
// (and one f32-activation NVFP4 sibling for the loaded forward's MoE slab),
// f32 accumulation.
//
// Decode is bandwidth bound (THEORY.md §2): a token reads every weight byte
// exactly once and no arithmetic is reusable, so the only thing that matters is
// bytes read per second. Every kernel below therefore streams its weight matrix
// with 8 lanes per output row (perfectly coalesced 64 B per row group, 256 B per
// warp instruction), and the activation vector is read through L1/L2 - for the
// real K the whole `x` is 5 KB (K=2560), so re-reading it per row is an L1 hit
// and costs no HBM traffic. That is why there is no shared-memory staging of
// `x`: staging would only move the same bytes from L1 to shared memory.
//
// 16-bit `x` is widened with a shift (`bf16 -> f32` is `word << 16`, exactly),
// and 4-bit / 8-bit weights are decoded through per-block lookup tables built
// once into shared memory (256 E4M3 entries, 16 E2M1 entries).
//
// Shapes: `k % 16 == 0` and `n % 8 == 0` are the contract (asserted host-side in
// `gemv.zig`); the aligned path uses `uint4` (16 B) weight loads when the row
// stride is 16 B aligned (`k % 32 == 0`, which is true for every shape of this
// model) and falls back to `uint2` (8 B) loads for `k % 32 == 16`.

#if !defined(__CUDA_ARCH_SPECIFIC__)
#error "inferno kernels must be compiled with -arch=sm_120a"
#endif

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

// Threads per block: one warp per four output rows, eight warps.
static constexpr int gemv_block_threads = 256;

// Lanes covering one output row; the warp therefore spans four rows.
static constexpr int gemv_lanes_per_row = 8;

static constexpr int gemv_rows_per_warp = 32 / gemv_lanes_per_row;
static constexpr int gemv_warps_per_block = gemv_block_threads / 32;
static constexpr int gemv_rows_per_block = gemv_rows_per_warp * gemv_warps_per_block;

// E4M3 is a byte-wide code, E2M1 a nibble-wide one.
static constexpr int e4m3_table_entries = 256;
static constexpr int e2m1_table_entries = 16;

// A decode batch is a handful of sequences; beyond this the kernel becomes
// shared-memory bound and the prefill GEMM (I-06b) should run instead.
static constexpr int gemv_max_decode_batch = 32;

// Weights sharing one NVFP4 block scale, i.e. the natural 8-byte load unit.
static constexpr int nvfp4_block_elems = 16;
static constexpr int nvfp4_scale_elems = nvfp4_block_elems;

// One BF16 inverse scale per 128x128 tile in the FP8 blockwise layout.
static constexpr int fp8_scale_tile = 128;

// Decode tables shared by every warp of a block.
struct DecodeTables {
    float e4m3[e4m3_table_entries];
    float e2m1[e2m1_table_entries];
};

// The E2M1 value grid: code 0..7 is the magnitude, bit 3 is the sign. This is
// the same table as `weights/quant.zig` `fp4_values`.
__device__ constexpr float e2m1_magnitudes[8] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

__device__ __forceinline__ float e2m1_value(int code) {
    const float magnitude = e2m1_magnitudes[code & 7];
    return ((code & 8) != 0) ? -magnitude : magnitude;
}

// Builds the per-block decode tables. Every E4M3 value is exact in f32, and the
// hardware conversion used here is the FN (finite, no infinity) format the
// checkpoint uses, so the tables match `weights/quant.zig` bit for bit.
// The stride is the launched block width, not the widest block this file uses:
// a narrower block still fills all 256 entries, which is what lets the decode
// split of `gemv_nvfp4_f32` run with fewer warps per block.
__device__ __forceinline__ void fill_decode_tables(DecodeTables *tables) {
    const int thread = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(blockDim.x);
    for (int code = thread; code < e4m3_table_entries; code += stride) {
        const __half decoded = __nv_cvt_fp8_to_halfraw(
            static_cast<__nv_fp8_storage_t>(code), __NV_E4M3);
        tables->e4m3[code] = __half2float(decoded);
    }
    if (thread < e2m1_table_entries) {
        tables->e2m1[thread] = e2m1_value(thread);
    }
}

// BF16 to f32 is a left shift of the bit pattern: exact, one instruction.
__device__ __forceinline__ float bf16_low(uint32_t packed) {
    return __uint_as_float(packed << 16);
}

__device__ __forceinline__ float bf16_high(uint32_t packed) {
    return __uint_as_float(packed & 0xffff0000u);
}

// Eight packed E2M1 weights (one u32, low nibble first) against eight f32
// activations. This is the only spelling of the nibble-to-value product: the
// curves below differ in how they hand it their eight activations, never in
// how a weight is decoded or accumulated.
__device__ __forceinline__ float dot_e2m1_8_values(
    uint32_t packed, const float *x, const float *e2m1) {
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sum = fmaf(e2m1[(packed >> (4 * j)) & 0x0fu], x[j], sum);
    }
    return sum;
}

// The same product with BF16 activations packed two to a word.
__device__ __forceinline__ float dot_e2m1_8(
    uint32_t packed, uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3,
    const float *e2m1) {
    const float x[8] = {
        bf16_low(x0), bf16_high(x0), bf16_low(x1), bf16_high(x1),
        bf16_low(x2), bf16_high(x2), bf16_low(x3), bf16_high(x3)};
    return dot_e2m1_8_values(packed, x, e2m1);
}

// Four E4M3 weights (one u32) against four BF16 activations.
__device__ __forceinline__ float dot_e4m3_4(
    uint32_t packed, uint32_t x0, uint32_t x1, const float *e4m3) {
    float sum = 0.0f;
    sum = fmaf(e4m3[packed & 0xffu], bf16_low(x0), sum);
    sum = fmaf(e4m3[(packed >> 8) & 0xffu], bf16_high(x0), sum);
    sum = fmaf(e4m3[(packed >> 16) & 0xffu], bf16_low(x1), sum);
    sum = fmaf(e4m3[packed >> 24], bf16_high(x1), sum);
    return sum;
}

// Eight BF16 weights (one uint4) against eight BF16 activations (one uint4).
__device__ __forceinline__ float dot_bf16_8(uint4 w, uint4 x) {
    float sum = 0.0f;
    sum = fmaf(bf16_low(w.x), bf16_low(x.x), sum);
    sum = fmaf(bf16_high(w.x), bf16_high(x.x), sum);
    sum = fmaf(bf16_low(w.y), bf16_low(x.y), sum);
    sum = fmaf(bf16_high(w.y), bf16_high(x.y), sum);
    sum = fmaf(bf16_low(w.z), bf16_low(x.z), sum);
    sum = fmaf(bf16_high(w.z), bf16_high(x.z), sum);
    sum = fmaf(bf16_low(w.w), bf16_low(x.w), sum);
    sum = fmaf(bf16_high(w.w), bf16_high(x.w), sum);
    return sum;
}

// Sums one row group's partial products and hands the total to lane 0.
// The shuffle mask covers exactly the eight lanes of this row, so a block whose
// last row group is out of range stays inside the CUDA shuffle contract.
__device__ __forceinline__ float reduce_row_group(float partial, uint32_t group_mask) {
    partial += __shfl_xor_sync(group_mask, partial, 1);
    partial += __shfl_xor_sync(group_mask, partial, 2);
    partial += __shfl_xor_sync(group_mask, partial, 4);
    return partial;
}

// Positions inside the block: each lane owns (row, chunk) where `chunk_lane`
// selects which of the eight strided weight chunks it streams.
//
// `rows_per_block` is the block's row coverage, which is a property of the
// launch: `gemv_rows_per_block` for the full-width blocks, fewer for the decode
// split. It changes only *which block* a row lands in - never the eight lanes
// that share it, nor their order - which is why the split is bit-identical.
struct RowSlot {
    int row;
    int chunk_lane;
    uint32_t group_mask;
};

__device__ __forceinline__ RowSlot row_slot(int rows_per_block) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row_in_warp = lane / gemv_lanes_per_row;
    RowSlot slot;
    slot.row = static_cast<int>(blockIdx.x) * rows_per_block +
               warp * gemv_rows_per_warp + row_in_warp;
    slot.chunk_lane = lane % gemv_lanes_per_row;
    slot.group_mask = static_cast<uint32_t>(0xffu << (row_in_warp * gemv_lanes_per_row));
    return slot;
}

// NVFP4 weight row against `kBatch` activation rows.
//
// `x` is [m, k] and `y` is [m, n]; a sequence index of `m - 1` is used for the
// unused slots of a partial batch, so no load ever leaves the batch while the
// accumulators stay branch free.
template <int kBatch>
__device__ __forceinline__ void gemv_nvfp4_rows(
    const uint8_t *__restrict__ w_packed,
    const uint8_t *__restrict__ w_scales,
    float w_scale_2,
    const __nv_bfloat16 *__restrict__ x,
    __nv_bfloat16 *__restrict__ y,
    int n, int k, int m,
    const DecodeTables &tables) {
    const RowSlot slot = row_slot(gemv_rows_per_block);
    if (slot.row >= n) {
        return;
    }

    const uint8_t *w_row = w_packed + static_cast<size_t>(slot.row) *
                                        static_cast<size_t>(k / 2);
    const uint8_t *s_row = w_scales + static_cast<size_t>(slot.row) *
                                        static_cast<size_t>(k / nvfp4_scale_elems);
    float acc[kBatch];
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
        acc[b] = 0.0f;
    }

    if ((k & 31) == 0) {
        // Aligned path: 16-byte weight loads, two scale blocks per load.
        const int units = k / 32;
        for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
            const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
            const uint16_t scale_pair =
                *reinterpret_cast<const uint16_t *>(s_row + unit * 2);
            const float scale_lo = tables.e4m3[scale_pair & 0xffu] * w_scale_2;
            const float scale_hi = tables.e4m3[scale_pair >> 8] * w_scale_2;
            const int column = unit * 32;
#pragma unroll
            for (int b = 0; b < kBatch; ++b) {
                const int seq = (b < m) ? b : (m - 1);
                // One uint4 is eight BF16 activations: four of them cover the
                // 32 elements of this unit.
                const __nv_bfloat16 *x_unit =
                    x + static_cast<size_t>(seq) * static_cast<size_t>(k) + column;
                const uint4 xa = *reinterpret_cast<const uint4 *>(x_unit);
                const uint4 xb = *reinterpret_cast<const uint4 *>(x_unit + 8);
                const uint4 xc = *reinterpret_cast<const uint4 *>(x_unit + 16);
                const uint4 xd = *reinterpret_cast<const uint4 *>(x_unit + 24);
                const float lo = dot_e2m1_8(packed.x, xa.x, xa.y, xa.z, xa.w,
                                            tables.e2m1) +
                                 dot_e2m1_8(packed.y, xb.x, xb.y, xb.z, xb.w,
                                            tables.e2m1);
                const float hi = dot_e2m1_8(packed.z, xc.x, xc.y, xc.z, xc.w,
                                            tables.e2m1) +
                                 dot_e2m1_8(packed.w, xd.x, xd.y, xd.z, xd.w,
                                            tables.e2m1);
                acc[b] = fmaf(lo, scale_lo, acc[b]);
                acc[b] = fmaf(hi, scale_hi, acc[b]);
            }
        }
    } else {
        // `k % 32 == 16`: the row stride is only 8-byte aligned, so the 16
        // elements of one scale block are loaded as a uint2.
        const int units = k / nvfp4_block_elems;
        for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
            const uint2 packed = *reinterpret_cast<const uint2 *>(w_row + unit * 8);
            const float scale = tables.e4m3[s_row[unit]] * w_scale_2;
            const int column = unit * nvfp4_block_elems;
#pragma unroll
            for (int b = 0; b < kBatch; ++b) {
                const int seq = (b < m) ? b : (m - 1);
                const uint4 xa = *reinterpret_cast<const uint4 *>(
                    x + static_cast<size_t>(seq) * static_cast<size_t>(k) + column);
                const uint4 xb = *reinterpret_cast<const uint4 *>(
                    x + static_cast<size_t>(seq) * static_cast<size_t>(k) + column + 8);
                const float partial = dot_e2m1_8(packed.x, xa.x, xa.y, xa.z, xa.w,
                                                 tables.e2m1) +
                                      dot_e2m1_8(packed.y, xb.x, xb.y, xb.z, xb.w,
                                                 tables.e2m1);
                acc[b] = fmaf(partial, scale, acc[b]);
            }
        }
    }

#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
        const float total = reduce_row_group(acc[b], slot.group_mask);
        if (slot.chunk_lane == 0 && b < m) {
            y[static_cast<size_t>(b) * static_cast<size_t>(n) + slot.row] =
                __float2bfloat16(total);
        }
    }
}

// Decode GEMV: `y[n] = sum_k x[k] * dequant(w[n, k])`, one row per eight lanes.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_nvfp4_bf16(const uint8_t *__restrict__ w_packed,
                const uint8_t *__restrict__ w_scales,
                float w_scale_2,
                const __nv_bfloat16 *__restrict__ x,
                __nv_bfloat16 *__restrict__ y,
                int n, int k) {
    __shared__ DecodeTables tables;
    fill_decode_tables(&tables);
    __syncthreads();
    gemv_nvfp4_rows<1>(w_packed, w_scales, w_scale_2, x, y, n, k, 1, tables);
}

// Batched decode GEMV: the weights are read once for up to 32 sequences.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_nvfp4_bf16_batch(const uint8_t *__restrict__ w_packed,
                      const uint8_t *__restrict__ w_scales,
                      float w_scale_2,
                      const __nv_bfloat16 *__restrict__ x,
                      __nv_bfloat16 *__restrict__ y,
                      int n, int k, int m) {
    __shared__ DecodeTables tables;
    fill_decode_tables(&tables);
    __syncthreads();

    if (m <= 1) {
        gemv_nvfp4_rows<1>(w_packed, w_scales, w_scale_2, x, y, n, k, m, tables);
    } else if (m <= 2) {
        gemv_nvfp4_rows<2>(w_packed, w_scales, w_scale_2, x, y, n, k, m, tables);
    } else if (m <= 4) {
        gemv_nvfp4_rows<4>(w_packed, w_scales, w_scale_2, x, y, n, k, m, tables);
    } else if (m <= 8) {
        gemv_nvfp4_rows<8>(w_packed, w_scales, w_scale_2, x, y, n, k, m, tables);
    } else if (m <= 16) {
        gemv_nvfp4_rows<16>(w_packed, w_scales, w_scale_2, x, y, n, k, m, tables);
    } else {
        gemv_nvfp4_rows<gemv_max_decode_batch>(
            w_packed, w_scales, w_scale_2, x, y, n, k, m, tables);
    }
}

// Decode GEMV in f32: `y[n] = sum_k x[k] * dequant(w[n, k])`, f32 activations
// and f32 output, weights in the checkpoint's own row-major layout.
//
// This is the sibling the NVFP4 slab MoE needs (`model/exec.zig`): the tier
// holds each expert's weights as the checkpoint packed them, and the loaded
// forward's activations and products are f32, so neither a repack nor a BF16
// round trip belongs between them. The arithmetic is `gemv_nvfp4_rows`'s: the
// same E2M1 nibbles, the same E4M3 block scales, the same per-tensor
// `w_scale_2`, the same eight lanes per row and the same reduction.
//
// Contract: `k % 32 == 0` (asserted host-side), which is true for every matrix
// of this model (2560 and 640).
//
// I-065 audit (device events, one token, 48 layers, 2026-12-02): 960 launches of
// an expert's 640x2560 gate and up, 921 KB each, at 60-90 GB/s.
//
// Measured in the next lane, and it refutes the block count as the cause: the
// split grid below (4x the blocks over the same rows) bought 16.8 -> 15.3 us,
// and a further 4x on the down matrix bought nothing. Prefetching 5 units per
// lane so five 16-byte weight loads are in flight was tried and is **2.1 us
// slower** (15.3 -> 17.4 us), so the weight loads are not the limit either.
// What is left is the activation side: `dot_e2m1_8_values` takes a `const float
// *`, so each unit costs 32 separate 4-byte global loads (`LDG.E` in the SASS)
// against one for the weights, and the two decode shapes - 10 dependent weight
// round trips at k=2560, 3 at k=640 - run at the same 68-74 GB/s, which looked
// like the signature of an instruction/wavefront bound and not of latency.
//
// **That was then tried and refuted.** Eight `float4` activation loads per unit
// (the SASS went from 33 scalar `LDG.E` to 9 `LDG.E.128`, same FFMA count, same
// 40 registers, no spill) are bit-identical but buy nothing: in a paired,
// interleaved A/B of the two cubins on cold weight copies, 400 launches each
// per shape, the split kernel measured -0.6 % on 640x2560 and +0.0 % on
// 2560x640; the audit in situ read 15.5/12.6 us scalar against 15.5/12.5 us
// vector (three vector runs, and one scalar run that read 18.1/14.2 us - which
// is what an unpaired two-run comparison would have mistaken for a win).
//
// So the 32 activation loads were not the cost: they are 4-byte L1 hits that
// issue in the shadow of the ten dependent 16-byte DRAM weight loads. What
// bounds this kernel is the weight-load latency at two warps per block, not
// issue slots - which also explains why the five-unit prefetch above lost 2.1
// us while adding blocks bought 8 %. A fix has to raise the number of
// independent weight loads in flight without lengthening the dependent chain
// (more warps per block costs the row-parallel reduction, so it is not free);
// the scalar spelling is what the model ships and what every number above was
// measured on.
template <int kWarps>
__device__ __forceinline__ void gemv_nvfp4_f32_block(
    const uint8_t *__restrict__ w_packed,
    const uint8_t *__restrict__ w_scales,
    float w_scale_2,
    const float *__restrict__ x,
    float *__restrict__ y,
    int n, int k) {
    __shared__ DecodeTables tables;
    fill_decode_tables(&tables);
    __syncthreads();

    const RowSlot slot = row_slot(kWarps * gemv_rows_per_warp);
    if (slot.row >= n) {
        return;
    }

    const uint8_t *w_row = w_packed + static_cast<size_t>(slot.row) *
                                        static_cast<size_t>(k / 2);
    const uint8_t *s_row = w_scales + static_cast<size_t>(slot.row) *
                                        static_cast<size_t>(k / nvfp4_scale_elems);
    const int units = k / 32;
    float acc = 0.0f;
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        const uint16_t scale_pair =
            *reinterpret_cast<const uint16_t *>(s_row + unit * 2);
        const float scale_lo = tables.e4m3[scale_pair & 0xffu] * w_scale_2;
        const float scale_hi = tables.e4m3[scale_pair >> 8] * w_scale_2;
        const float *column = x + unit * 32;
        const float lo = dot_e2m1_8_values(packed.x, column, tables.e2m1) +
                         dot_e2m1_8_values(packed.y, column + 8, tables.e2m1);
        const float hi = dot_e2m1_8_values(packed.z, column + 16, tables.e2m1) +
                         dot_e2m1_8_values(packed.w, column + 24, tables.e2m1);
        acc = fmaf(lo, scale_lo, acc);
        acc = fmaf(hi, scale_hi, acc);
    }

    const float total = reduce_row_group(acc, slot.group_mask);
    if (slot.chunk_lane == 0) {
        y[slot.row] = total;
    }
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_nvfp4_f32(const uint8_t *__restrict__ w_packed,
               const uint8_t *__restrict__ w_scales,
               float w_scale_2,
               const float *__restrict__ x,
               float *__restrict__ y,
               int n, int k) {
    gemv_nvfp4_f32_block<gemv_warps_per_block>(
        w_packed, w_scales, w_scale_2, x, y, n, k);
}

// The decode split of `gemv_nvfp4_f32`: the same product with fewer warps, i.e.
// `gemv_split_warps * gemv_rows_per_warp` output rows, per block.
//
// A row is computed by **eight lanes and a k-strided accumulator that never
// leave the row**, and `row_slot` only decides which block that row belongs to,
// so halving the rows per block is a pure grid change: `n / 8` blocks instead of
// `n / 32`, the same per-row arithmetic in the same order, byte-identical output
// (there is a test that compares the bytes at both decode shapes, and at a row
// count whose last whole block is partial). It measures +8 %; the note above the
// template has the two refuted explanations for the rest.
static constexpr int gemv_split_warps = 2;
static constexpr int gemv_split_threads = gemv_split_warps * 32;

extern "C" __global__ void __launch_bounds__(gemv_split_threads)
gemv_nvfp4_f32_split(const uint8_t *__restrict__ w_packed,
                     const uint8_t *__restrict__ w_scales,
                     float w_scale_2,
                     const float *__restrict__ x,
                     float *__restrict__ y,
                     int n, int k) {
    gemv_nvfp4_f32_block<gemv_split_warps>(
        w_packed, w_scales, w_scale_2, x, y, n, k);
}

// The **row-batched** form of `gemv_nvfp4_f32_split`: `m` activation rows
// through one weight matrix, in one launch, with each row's product written
// where the caller says instead of next to its neighbours.
//
// This is the routed MoE's whole win against a host-paced forward: the slab
// path used to light four launches per (token, expert) pair, and an expert that
// twenty tokens route to paid twenty times for the same weight bytes. One
// launch now covers every row that routes to the expert, so the launch count is
// per (layer, expert) - the number of distinct experts - instead of per pair.
//
// **The arithmetic is `gemv_nvfp4_f32_block`'s, entirely**: batch row `b` is a
// whole block grid over its own output row, x is that row of the activation
// matrix, and the eight lanes, the k-strided accumulator, its order and the
// `reduce_row_group` shuffle are the same code. `blockIdx.y` only says *which*
// row of the matrix the block works on, exactly as `blockIdx.x` only says which
// output rows it covers in the single-row kernel - so every output word is
// bit-identical to the per-row launches it replaces (`the row-batched f32
// nvfp4 gemv is bit-identical to one launch per row`).
//
// Row selection is an index, not an offset, because the routed MoE's rows are a
// gather: batch row `b` reads activation row `x_rows[b]` and writes activation
// row `y_rows[b]`. `y_row_stride` is the interleave the `[gate | up]` slot needs
// (gate at `2 * b`, up at `2 * b + 1` of an `intermediate`-wide row pair) and is
// used only when `y_rows` is null; with `y_rows` the caller owns the
// destination row's bound.
extern "C" __global__ void __launch_bounds__(gemv_split_threads)
gemv_nvfp4_f32_split_rows(const uint8_t *__restrict__ w_packed,
                          const uint8_t *__restrict__ w_scales,
                          float w_scale_2,
                          const float *__restrict__ x,
                          float *__restrict__ y,
                          int n, int k, int m,
                          const int *__restrict__ x_rows,
                          const int *__restrict__ y_rows,
                          int y_row_stride) {
    const int batch = static_cast<int>(blockIdx.y);
    if (batch >= m) {
        return;
    }

    const int source = (x_rows != nullptr) ? x_rows[batch] : batch;
    const int destination =
        (y_rows != nullptr) ? y_rows[batch] : batch * y_row_stride;
    gemv_nvfp4_f32_block<gemv_split_warps>(
        w_packed, w_scales, w_scale_2,
        x + static_cast<size_t>(source) * static_cast<size_t>(k),
        y + static_cast<size_t>(destination) * static_cast<size_t>(n), n, k);
}

// FP8 E4M3 weights with one BF16 inverse scale per 128x128 tile (the MTP and
// requantised dense layout): `y[n] = sum_k x[k] * w[n, k] * scale_inv[...]`.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_fp8_blockwise_bf16(const uint8_t *__restrict__ w,
                        const __nv_bfloat16 *__restrict__ scale_inv,
                        const __nv_bfloat16 *__restrict__ x,
                        __nv_bfloat16 *__restrict__ y,
                        int n, int k) {
    __shared__ DecodeTables tables;
    fill_decode_tables(&tables);
    __syncthreads();

    const RowSlot slot = row_slot(gemv_rows_per_block);
    if (slot.row >= n) {
        return;
    }

    // scale_inv is [ceil(n / 128), ceil(k / 128)], row major.
    const int scale_cols = (k + fp8_scale_tile - 1) / fp8_scale_tile;
    const int scale_row = slot.row / fp8_scale_tile;
    const uint8_t *w_row = w + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
    const __nv_bfloat16 *scale_row_ptr =
        scale_inv + static_cast<size_t>(scale_row) * static_cast<size_t>(scale_cols);

    const int units = k / nvfp4_block_elems;  // one uint4 == 16 E4M3 weights
    float acc = 0.0f;
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        const int column = unit * nvfp4_block_elems;
        const uint32_t scale_bits =
            __bfloat16_as_ushort(scale_row_ptr[column / fp8_scale_tile]);
        const float scale = __uint_as_float(scale_bits << 16);
        const uint4 xa = *reinterpret_cast<const uint4 *>(x + column);
        const uint4 xb = *reinterpret_cast<const uint4 *>(x + column + 8);
        const float partial = dot_e4m3_4(packed.x, xa.x, xa.y, tables.e4m3) +
                              dot_e4m3_4(packed.y, xa.z, xa.w, tables.e4m3) +
                              dot_e4m3_4(packed.z, xb.x, xb.y, tables.e4m3) +
                              dot_e4m3_4(packed.w, xb.z, xb.w, tables.e4m3);
        acc = fmaf(partial, scale, acc);
    }

    const float total = reduce_row_group(acc, slot.group_mask);
    if (slot.chunk_lane == 0) {
        y[slot.row] = __float2bfloat16(total);
    }
}

// The destination half of the BF16 GEMV, one overload per output dtype. The
// bf16 spelling rounds once; the f32 spelling rounds to bf16 and widens that
// same value, which is what the head's separate `moe_convert_f32` launch would
// compute - so a batched head can write logits directly and stay bit-identical
// to the per-row launch plus its widen.
__device__ __forceinline__ void store_bf16_row(
    __nv_bfloat16 *__restrict__ y, int row, float total) {
    y[row] = __float2bfloat16(total);
}

__device__ __forceinline__ void store_bf16_row(
    float *__restrict__ y, int row, float total) {
    y[row] = __bfloat162float(__float2bfloat16(total));
}

// One BF16 weight row set against one activation row: the body every BF16
// spelling below runs, so the batched forms cannot drift from the single-row
// one (the test `the row-batched bf16 gemv is bit-identical to one launch per
// row` compares every word under a permuted gather and scatter).
template <typename Out>
__device__ __forceinline__ void gemv_bf16_block(
    const __nv_bfloat16 *__restrict__ w,
    const __nv_bfloat16 *__restrict__ x,
    Out *__restrict__ y,
    int n, int k) {
    const RowSlot slot = row_slot(gemv_rows_per_block);
    if (slot.row >= n) {
        return;
    }

    const __nv_bfloat16 *w_row =
        w + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
    const int units = k / 8;  // one uint4 == 8 BF16 weights
    float acc = 0.0f;
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 8);
        const uint4 values = *reinterpret_cast<const uint4 *>(x + unit * 8);
        acc += dot_bf16_8(packed, values);
    }

    const float total = reduce_row_group(acc, slot.group_mask);
    if (slot.chunk_lane == 0) {
        store_bf16_row(y, slot.row, total);
    }
}

// BF16 weights: the router, the lm_head fallback and the numerical tests.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_bf16(const __nv_bfloat16 *__restrict__ w,
          const __nv_bfloat16 *__restrict__ x,
          __nv_bfloat16 *__restrict__ y,
          int n, int k) {
    gemv_bf16_block(w, x, y, n, k);
}

// The **row-batched** BF16 form of `gemv_bf16`: `m` activation rows through one
// weight matrix in one launch, each row's product written where the caller says.
//
// Batch row `b` reads activation row `x_rows[b]` (or `b`) and writes its `n`
// output columns at `y_rows[b] * n` (or `b * y_row_stride` **elements**), and
// `blockIdx.y` only says which row of the matrix the block works on. The stride
// is in elements rather than output rows because a caller's row is often wider
// than the product (the GDN block's 48-wide b/a gates live in a 2,560-wide
// staging row). Every output word is `gemv_bf16`'s, and the dense path's
// per-token launches become one launch per projection per chunk.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_bf16_rows(const __nv_bfloat16 *__restrict__ w,
               const __nv_bfloat16 *__restrict__ x,
               __nv_bfloat16 *__restrict__ y,
               int n, int k, int m,
               const int *__restrict__ x_rows,
               const int *__restrict__ y_rows,
               int y_row_stride) {
    const int batch = static_cast<int>(blockIdx.y);
    if (batch >= m) {
        return;
    }

    const int source = (x_rows != nullptr) ? x_rows[batch] : batch;
    const size_t destination = (y_rows != nullptr)
                                   ? static_cast<size_t>(y_rows[batch]) *
                                         static_cast<size_t>(n)
                                   : static_cast<size_t>(batch) *
                                         static_cast<size_t>(y_row_stride);
    gemv_bf16_block(
        w,
        x + static_cast<size_t>(source) * static_cast<size_t>(k),
        y + destination, n, k);
}

// The same batching with an f32 product: the head's logits, written where the
// per-token `gemv_bf16` + `moe_convert_f32` pair put them (`y_row_stride` and
// `y_first` are the logits row's width in elements and this rank's vocabulary
// offset, so the output row stride is not tied to the `n` output columns). The
// bf16 rounding is unchanged, so the bytes match that pair's.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_bf16_rows_f32(const __nv_bfloat16 *__restrict__ w,
                   const __nv_bfloat16 *__restrict__ x,
                   float *__restrict__ y,
                   int n, int k, int m,
                   const int *__restrict__ x_rows,
                   const int *__restrict__ y_rows,
                   int y_row_stride, int y_first) {
    const int batch = static_cast<int>(blockIdx.y);
    if (batch >= m) {
        return;
    }

    const int source = (x_rows != nullptr) ? x_rows[batch] : batch;
    const size_t destination = (y_rows != nullptr)
                                   ? static_cast<size_t>(y_rows[batch]) *
                                         static_cast<size_t>(n)
                                   : static_cast<size_t>(batch) *
                                             static_cast<size_t>(y_row_stride) +
                                         static_cast<size_t>(y_first);
    gemv_bf16_block(
        w,
        x + static_cast<size_t>(source) * static_cast<size_t>(k),
        y + destination, n, k);
}

// Control run for the bandwidth harness: streams `bytes` of `src` with the same
// 16-byte granularity as the GEMV weight loop and no arithmetic or stores, so
// the measured figure is the achievable read bandwidth for that buffer size.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_stream_read(const uint4 *__restrict__ src, float *__restrict__ sink,
                 unsigned long long words) {
    uint32_t sum = 0u;
    for (unsigned long long index = static_cast<unsigned long long>(blockIdx.x) *
                                        static_cast<unsigned long long>(blockDim.x) +
                                    static_cast<unsigned long long>(threadIdx.x);
         index < words;
         index += static_cast<unsigned long long>(gridDim.x) *
                  static_cast<unsigned long long>(blockDim.x)) {
        const uint4 value = src[index];
        sum ^= value.x ^ value.y ^ value.z ^ value.w;
    }
    // The comparison can never hold for these buffers, so nothing is stored and
    // the loop cannot be optimised away.
    if (sum == 0x9e3779b9u) {
        sink[0] = 1.0f;
    }
}
