// Decode GEMV family: NVFP4 / FP8-blockwise / FP8-row-scale / BF16 weights, BF16
// activations (and the f32-activation siblings the loaded forward needs: one
// NVFP4 slab form and the w8a16 `_f32x` pair), f32 accumulation.
//
// The **FP8-row-scale** (w8a16) forms are `weights/dense_fp8.zig`'s consumer:
// E4M3 codes with one FP32 scale per output row, which is what the converted
// dense whitelist is laid out as (I-071 Part 1, `INFERNO_DENSE_FP8`).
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
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>

// Threads per block: one warp per four output rows, eight warps.
static constexpr int gemv_block_threads = 256;

// Lanes covering one output row; the warp therefore spans four rows.
static constexpr int gemv_lanes_per_row = 8;

static constexpr int gemv_rows_per_warp = 32 / gemv_lanes_per_row;
static constexpr int gemv_warps_per_block = gemv_block_threads / 32;
static constexpr int gemv_rows_per_block = gemv_rows_per_warp * gemv_warps_per_block;

// The shared gate/up+silu fusion puts two eight-lane groups in each warp:
// one group computes gate and the other up for the same row. Two rows a warp,
// sixteen rows a block, so the fused grid keeps the old pair's block count
// instead of halving the parallelism. The two groups exchange their reduced
// totals with a warp shuffle; no block barrier or shared staging is needed.
static constexpr int gemv_pair_silu_rows_per_block = gemv_warps_per_block * 2;
static_assert(gemv_pair_silu_rows_per_block * 2 * gemv_lanes_per_row ==
              gemv_block_threads);

// E4M3 is a byte-wide code, E2M1 a nibble-wide one.
static constexpr int e4m3_table_entries = 256;
static constexpr int e2m1_table_entries = 16;

// A decode batch is a handful of sequences; beyond this the kernel becomes
// shared-memory bound and the prefill GEMM (I-06b) should run instead.
static constexpr int gemv_max_decode_batch = 32;

// Weights sharing one NVFP4 block scale, i.e. the natural 8-byte load unit.
static constexpr int nvfp4_block_elems = 16;
static constexpr int nvfp4_scale_elems = nvfp4_block_elems;

// Elements one lane of the f32 NVFP4 GEMV streams per iteration (two 16-element
// scale blocks), and the float stride the grouped form stages them at.
//
// 36 rather than 32 is not a size decision: it is what makes the eight lanes of
// a row, whose units are `gemv_lanes_per_row` apart, land on eight different
// shared-memory banks. At stride 32 a warp instruction reads one bank at eight
// addresses - measured 176.4 -> 167.2 GB/s against the padded layout's 329.1.
static constexpr int nvfp4_unit_elems = 32;
static constexpr int nvfp4_stage_stride = 36;

// One BF16 inverse scale per 128x128 tile in the FP8 blockwise layout.
static constexpr int fp8_scale_tile = 128;

// Activation rows one pass of the **token-tiled** forms accumulates at once.
//
// Those kernels put the weight rows on the grid and the tokens in the inner
// loop, so a decoded weight is reused `gemv_tile_tokens` times instead of once.
// Sixteen is the smallest tile that can never waste more arithmetic than it
// saves: a pass costs `gemv_tile_tokens` token slots against the row-batched
// form's `m` slots, so a caller uses the tiled form only when `m` fills a tile.
static constexpr int gemv_tile_tokens = 16;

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

// Two E2M1 codes of one byte through the hardware block-scaled-FP4 converter
// (`cvt.rn.f16x2.e2m1x2`, `F2FP.F16.E2M1.UNPACK_B` in the SASS of sm_120a):
// the low nibble is the low half of the pair. K1 recorded this instruction as
// unavailable (`ptxas: not supported on .target 'sm_120'`) - it needs the `a`
// suffix, which is the architecture every kernel here is built for.
//
// Every E2M1 grid value is exact in f16 (0, 0.5, 1, 1.5, 2, 3, 4, 6 and their
// negatives), so widening the pair reproduces the 16-entry decode table's f32
// bits exactly: `the grouped f32 nvfp4 gemv is bit-identical to one launch per
// expert` compares the bytes.
__device__ __forceinline__ void decode_e2m1x2(uint32_t byte_in, float *lo,
                                              float *hi) {
    const unsigned short packed = static_cast<unsigned short>(byte_in & 0xffu);
    unsigned int halves;
    asm("{ .reg .b8 low, rest;           \n"
        "  mov.b16 {low, rest}, %1;      \n"
        "  cvt.rn.f16x2.e2m1x2 %0, low; }\n"
        : "=r"(halves)
        : "h"(packed));
    const __half2 pair = *reinterpret_cast<const __half2 *>(&halves);
    const float2 values = __half22float2(pair);
    *lo = values.x;
    *hi = values.y;
}

// The same eight products as `dot_e2m1_8_values` from the hardware decode:
// the same eight `fmaf` calls from zero, in the same order, on the same values.
//
// What it removes is the decode table's shared-memory lookup - 32 of the 44
// L1TEX requests a warp issued per 16-byte weight load. The f32 NVFP4 GEMV was
// bound by that request pipe (`l1tex__lsuin_requests` at 71.4 % of peak against
// DRAM's 71.0 %, with the staged activation read the other term); with the
// table gone the kernel runs at its own weight-stream control.
__device__ __forceinline__ float dot_e2m1_8_hw(uint32_t packed,
                                               const float *x) {
    float sum = 0.0f;
    float lo;
    float hi;
    decode_e2m1x2(packed, &lo, &hi);
    sum = fmaf(lo, x[0], sum);
    sum = fmaf(hi, x[1], sum);
    decode_e2m1x2(packed >> 8, &lo, &hi);
    sum = fmaf(lo, x[2], sum);
    sum = fmaf(hi, x[3], sum);
    decode_e2m1x2(packed >> 16, &lo, &hi);
    sum = fmaf(lo, x[4], sum);
    sum = fmaf(hi, x[5], sum);
    decode_e2m1x2(packed >> 24, &lo, &hi);
    sum = fmaf(lo, x[6], sum);
    sum = fmaf(hi, x[7], sum);
    return sum;
}

// One E4M3 block scale as f32 in the `e4m3` table's own construction
// (`__nv_cvt_fp8_to_halfraw` then `__half2float`), so bit for bit the value the
// table held, without the shared load.
__device__ __forceinline__ float e4m3_value(uint32_t code) {
    const __half decoded = __nv_cvt_fp8_to_halfraw(
        static_cast<__nv_fp8_storage_t>(code), __NV_E4M3);
    return __half2float(decoded);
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

// The 16 E4M3 codes of one `uint4`, decoded through the block's table once. The
// token-tiled w8a16 form holds these across its token loop, so a code is looked
// up once per `gemv_tile_tokens` products instead of once per product.
__device__ __forceinline__ void decode_e4m3_16(uint4 packed,
                                              const float *e4m3,
                                              float weight[16]) {
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
    for (int word = 0; word < 4; ++word) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            weight[word * 4 + j] = e4m3[(words[word] >> (8 * j)) & 0xffu];
        }
    }
}

// `dot_e4m3_4` against four pre-decoded weights: the same four `fmaf` calls from
// zero, in the same order, so the tiled form's accumulator is the row-batched
// form's.
__device__ __forceinline__ float dot_decoded_e4m3_4(const float *weight,
                                                    uint32_t x0, uint32_t x1) {
    float sum = 0.0f;
    sum = fmaf(weight[0], bf16_low(x0), sum);
    sum = fmaf(weight[1], bf16_high(x0), sum);
    sum = fmaf(weight[2], bf16_low(x1), sum);
    sum = fmaf(weight[3], bf16_high(x1), sum);
    return sum;
}

// Four E4M3 weights (one u32) against four **f32** activations: `dot_e4m3_4`
// with the widening already done, i.e. the same four `fmaf` calls from zero in
// the same order. The f32-activation family reads its activations directly, so
// a value an f32 activation holds is not first rounded to BF16.
__device__ __forceinline__ float dot_e4m3_4_f32x(
    uint32_t packed, const float *x, const float *e4m3) {
    float sum = 0.0f;
    sum = fmaf(e4m3[packed & 0xffu], x[0], sum);
    sum = fmaf(e4m3[(packed >> 8) & 0xffu], x[1], sum);
    sum = fmaf(e4m3[(packed >> 16) & 0xffu], x[2], sum);
    sum = fmaf(e4m3[packed >> 24], x[3], sum);
    return sum;
}

// The 16 codes of one `uint4` against 16 f32 activations, in the four-group
// order `gemv_fp8_block` sums: one unit's partial product.
__device__ __forceinline__ float dot_e4m3_16_f32x(
    uint4 packed, const float *x, const float *e4m3) {
    return dot_e4m3_4_f32x(packed.x, x, e4m3) +
           dot_e4m3_4_f32x(packed.y, x + 4, e4m3) +
           dot_e4m3_4_f32x(packed.z, x + 8, e4m3) +
           dot_e4m3_4_f32x(packed.w, x + 12, e4m3);
}

// `dot_e4m3_4_f32x` against four pre-decoded weights: the token-tiled
// f32-activation form's per-token term, the same four `fmaf` calls from zero.
__device__ __forceinline__ float dot_decoded_e4m3_4_f32x(
    const float *weight, const float *x) {
    float sum = 0.0f;
    sum = fmaf(weight[0], x[0], sum);
    sum = fmaf(weight[1], x[1], sum);
    sum = fmaf(weight[2], x[2], sum);
    sum = fmaf(weight[3], x[3], sum);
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

// The eight weights of one `uint4`, widened once. The token-tiled form holds
// these across its token loop, so the two bit operations a BF16 weight needs to
// become an f32 are paid once per `gemv_tile_tokens` products instead of once
// per product. The values are `dot_bf16_8`'s, in its order.
__device__ __forceinline__ void widen_bf16_8(uint4 w, float weight[8]) {
    weight[0] = bf16_low(w.x);
    weight[1] = bf16_high(w.x);
    weight[2] = bf16_low(w.y);
    weight[3] = bf16_high(w.y);
    weight[4] = bf16_low(w.z);
    weight[5] = bf16_high(w.z);
    weight[6] = bf16_low(w.w);
    weight[7] = bf16_high(w.w);
}

// `dot_bf16_8` against pre-widened weights: the same eight `fmaf` calls on the
// same operands in the same order, so the accumulator is bit-identical.
__device__ __forceinline__ float dot_bf16_8_widened(const float weight[8],
                                                    uint4 x) {
    float sum = 0.0f;
    sum = fmaf(weight[0], bf16_low(x.x), sum);
    sum = fmaf(weight[1], bf16_high(x.x), sum);
    sum = fmaf(weight[2], bf16_low(x.y), sum);
    sum = fmaf(weight[3], bf16_high(x.y), sum);
    sum = fmaf(weight[4], bf16_low(x.z), sum);
    sum = fmaf(weight[5], bf16_high(x.z), sum);
    sum = fmaf(weight[6], bf16_low(x.w), sum);
    sum = fmaf(weight[7], bf16_high(x.w), sum);
    return sum;
}

// The 32 e2m1 weights of one NVFP4 `unit` (four words, 32 elements), decoded
// through the block's table once per token pass. `dot_e2m1_8_values` decodes
// them per product; the tiled form cannot pay that per token, so the four words
// are decoded here into the order that dot product reads them.
__device__ __forceinline__ void decode_e2m1_32(uint4 packed, const float *e2m1,
                                              float weight[32]) {
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
    for (int word = 0; word < 4; ++word) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            weight[word * 8 + j] = e2m1[(words[word] >> (4 * j)) & 0x0fu];
        }
    }
}

// One 8-element half of a decoded unit against eight f32 activations, the same
// eight `fmaf` calls from zero that `dot_e2m1_8_values` makes.
__device__ __forceinline__ float dot_decoded_8(const float *weight,
                                               const float *column) {
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sum = fmaf(weight[j], column[j], sum);
    }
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

// The same positions for an explicitly named row block, which the tiled forms
// put on `blockIdx.y` because their fast axis is the token pass.
__device__ __forceinline__ RowSlot row_slot_at(int block, int rows_per_block) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row_in_warp = lane / gemv_lanes_per_row;
    RowSlot slot;
    slot.row = block * rows_per_block +
               warp * gemv_rows_per_warp + row_in_warp;
    slot.chunk_lane = lane % gemv_lanes_per_row;
    slot.group_mask = static_cast<uint32_t>(0xffu << (row_in_warp * gemv_lanes_per_row));
    return slot;
}

__device__ __forceinline__ RowSlot row_slot(int rows_per_block) {
    return row_slot_at(static_cast<int>(blockIdx.x), rows_per_block);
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
//
// `unit_stride` is the distance in floats between the 32-element units of `x`.
// It is 32 for an activation read straight from global memory and
// `nvfp4_stage_stride` for one staged in shared memory (see
// `stage_nvfp4_activation`): the padding changes only the address a unit's
// `column` points at, never a value, a lane or an fmaf order, so the two
// spellings write the same words.
//
// `block` is the row block this pass covers. It is `blockIdx.x` for every
// single-pass launch (`gemv_nvfp4_f32_rows_block` below passes it), and the
// grid-stride grouped kernel loops it over several row blocks off one
// activation stage; `row_slot_at` decides only which block a row lands in, so
// a row's eight lanes, its unit order and its butterfly are the same either
// way.
template <int kWarps>
__device__ __forceinline__ void gemv_nvfp4_f32_rows_block_at(
    const uint8_t *__restrict__ w_packed,
    const uint8_t *__restrict__ w_scales,
    float w_scale_2,
    const float *__restrict__ x,
    int unit_stride,
    float *__restrict__ y,
    int n, int k, int block) {
    const RowSlot slot = row_slot_at(block, kWarps * gemv_rows_per_warp);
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
        const float scale_lo = e4m3_value(scale_pair & 0xffu) * w_scale_2;
        const float scale_hi = e4m3_value(scale_pair >> 8) * w_scale_2;
        const float *column = x + unit * unit_stride;
        const float lo = dot_e2m1_8_hw(packed.x, column) +
                         dot_e2m1_8_hw(packed.y, column + 8);
        const float hi = dot_e2m1_8_hw(packed.z, column + 16) +
                         dot_e2m1_8_hw(packed.w, column + 24);
        acc = fmaf(lo, scale_lo, acc);
        acc = fmaf(hi, scale_hi, acc);
    }

    const float total = reduce_row_group(acc, slot.group_mask);
    if (slot.chunk_lane == 0) {
        y[slot.row] = total;
    }
}

template <int kWarps>
__device__ __forceinline__ void gemv_nvfp4_f32_rows_block(
    const uint8_t *__restrict__ w_packed,
    const uint8_t *__restrict__ w_scales,
    float w_scale_2,
    const float *__restrict__ x,
    int unit_stride,
    float *__restrict__ y,
    int n, int k) {
    gemv_nvfp4_f32_rows_block_at<kWarps>(
        w_packed, w_scales, w_scale_2, x, unit_stride, y, n, k,
        static_cast<int>(blockIdx.x));
}

template <int kWarps>
__device__ __forceinline__ void gemv_nvfp4_f32_block(
    const uint8_t *__restrict__ w_packed,
    const uint8_t *__restrict__ w_scales,
    float w_scale_2,
    const float *__restrict__ x,
    float *__restrict__ y,
    int n, int k) {
    gemv_nvfp4_f32_rows_block<kWarps>(w_packed, w_scales, w_scale_2, x, 32, y,
                                      n, k);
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
// Output rows the split grid covers a block (`gemv_split_warps` warps of
// `gemv_rows_per_warp` rows): eight, a quarter of `gemv_rows_per_block`.
static constexpr int gemv_split_rows_per_block =
    gemv_split_warps * gemv_rows_per_warp;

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

// One group of the grouped decode GEMV: a whole projection of one expert with
// its activation row and its destination row resolved on the host.
//
// The five operands are exactly what one `gemv_nvfp4_f32_split` launch takes,
// so a group cannot carry arithmetic the single launch did not have - only
// addresses. `pad` keeps the record 40 bytes, which is what the host writes and
// what `gemv.zig`'s `f32_group_bytes` asserts; the layout is the ABI between the
// two and is checked on both sides.
struct GemvF32Group {
    const uint8_t *w_packed;
    const uint8_t *w_scales;
    const float *x;
    float *y;
    float scale_2;
    uint32_t pad;
};

static_assert(sizeof(GemvF32Group) == 40, "the grouped GEMV's record is 40 bytes");

// The **grouped** decode form: `blockIdx.y` selects the group, and each group's
// block grid is `gemv_nvfp4_f32_block`'s, unchanged.
//
// Why the launch shape and not the arithmetic: the routed decode issued one
// launch per (layer, expert, projection) - 1,440 per token - at 80 blocks for
// the 640x2560 gate and up, i.e. 2.2 blocks per SM. The same bytes and the same
// arithmetic in one launch carrying ten experts' weights measured **1.91x**
// (10 launches of n=640 at 95.7 GB/s against 1 launch of n=6400 at 182.9
// GB/s), so the concurrency the extra blocks pay for is real traffic and not
// one launch's rows spread thinner (which is what stages 41/43 measured).
//
// The body is `gemv_nvfp4_f32_rows_block_at<gemv_warps_per_block>`, the same
// template the single-row split kernel runs, and the row block the stride loop
// names still selects the output rows while the block's own row arithmetic is
// `row_slot_at`'s - so every output word is bit-identical to the per-expert
// launch it replaces (`the grouped f32 nvfp4 gemv is bit-identical to one
// launch per expert`).
//
// The grid is `.y = group count`; `.x` is the caller's (`gemv.zig`
// `groupedRowBlockPasses`), and `blockIdx.x` is always a live group: there is
// no bounds check to write and none is claimed.
//
// **The activation is staged in shared memory as well**, which is the second
// half of this kernel and the larger one. Read straight from global memory, a
// warp-level load of unit element `j` touches eight different 128-byte lines,
// because the eight lanes of one row hold units 128 B apart: measured on the
// decode shapes (10 groups, 6 cold copies, `kWeightOnly`/`kHotX` controls), the
// 32 scalar activation loads cost **5.6 SM-cycles per warp instruction** where
// the 16-byte weight load beside them costs 1, and deleting them altogether
// took the family 174.1 -> 377.5 GB/s. Caching the row once per block in a
// 36-float-stride stage (16-byte aligned, and the eight lanes of a row land on
// banks `(4 * unit + j) mod 32`, so no conflicts) turns those global reads into
// shared ones: **175.1 -> 346.6 GB/s** on the gate/up shape and 176.4 -> 346.6
// on the down shape, against a 409.7 GB/s weight-stream-only control and the
// 427 GB/s HBM roofline. The block is therefore the full-width 256 threads and
// 32 rows, so one staged row covers four times the rows the 2-warp split did.
//
// Measured (audit, one decode step, paired on the same tree and in the same
// session): the family went **1,440 -> 144 launches** and **18.2022 -> 7.3946
// ms** of device time for the same 1,327.1 MB, i.e. 72.9 -> **179.5 GB/s**
// (17.1 % -> 42.0 % of the 427 GB/s roofline). The **decode wall did not move**
// (77.633 -> 77.500 ms/token, -0.17 %): the step's kernels are 42.27 ms of a
// 77.5 ms step, so the 12.7 ms the family gave back was off the critical path,
// which the 33.4 ms expert fetch and the host's per-layer route readback pace.
//
// **A block covers several row blocks off that one stage**, `blockIdx.x`
// striding over them (`tools/bench/gemv_nvfp4_routed_down.cu`). The stage, the
// table fill and the barrier are serial before a block's first weight load, and
// on the down shape - 32 rows x 640 columns is 11.5 KB of weights per block, an
// eighth of what a gate/up block streams - there are 800 blocks for 9.22 MB.
// The prologue alone measures 2.2 us of the kernel's 4.5 us over the 400.6 GB/s
// weight-stream control (`stage-trivial`), and the whole grid runs as 3.7 waves
// of the card's 216 resident blocks. Looping the row blocks off one prologue at
// the resident block count (`.x = 20, .y = 10` for the decode down: four passes,
// 200 blocks, one wave) measures **322.5 -> 349.1 GB/s**, the same as a
// hand-written contiguous four-row-block block (349.5), against that 400.6
// ceiling. The grid that keeps the passes *even* is what pays: `.x = 27` and
// `.x = 32` leave some blocks with three passes and some with two and read
// 300.6 / 306.4 GB/s. The caller sizes `.x`; the kernel only strides.
//
// Measured and refused on this shape, all bit-identical (the same probe):
// sharing one staged read between two or four output rows per lane group
// (322.5 -> 323.2 / 322.5) - the compiler already vectorises a unit's 32 staged
// floats into eight `LDS.128`, so there are four shared reads an iteration to
// save, not 32; issuing the next unit's weight load before the current unit's
// body (349.1 -> 351.2, inside the run-to-run spread); and every unit reading
// `stage + 0` or a constant decode table (321.8 / 329.1 against the control's
// 325.8) - the address pattern of the shared reads is not a term.

// Copies one group's activation row into the padded shared stage: `k / 32`
// units of 32 floats at `nvfp4_stage_stride` floats each. The caller's `x` must
// be 16-byte aligned (every device buffer is, and the row offsets this model's
// 2,560- and 640-wide rows carry are multiples of 16 bytes).
//
// `float4` on both sides: four consecutive activation floats lie inside one
// unit at a 4-float offset, so the shared store is 16-byte aligned inside the
// 36-float stride and a 2,560-element row is 640 loads over the block's 256
// threads instead of 2,560 scalar ones. Measured on the fused gate/up kernel at
// the decode shape: 46.5 -> 45.3 us (396 -> 406 GB/s), against the 44.5 us
// stage-trivial ceiling (`tools/bench/gemv_nvfp4_routed_stream.cu`).
__device__ __forceinline__ void stage_nvfp4_activation(
    const float *__restrict__ x, float *stage, int k) {
    const int quads = k / 4;
    for (int quad = static_cast<int>(threadIdx.x); quad < quads;
         quad += static_cast<int>(blockDim.x)) {
        const float4 values = *reinterpret_cast<const float4 *>(x + quad * 4);
        const int index = quad * 4;
        *reinterpret_cast<float4 *>(
            stage + (index / nvfp4_unit_elems) * nvfp4_stage_stride +
            (index % nvfp4_unit_elems)) = values;
    }
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_nvfp4_f32_split_grouped(const GemvF32Group *__restrict__ groups,
                             int n, int k) {
    extern __shared__ __align__(16) float stage[];

    const GemvF32Group group = groups[static_cast<int>(blockIdx.y)];
    if (group.x == nullptr) {
        // **A miss record (`moe_route_resolve`'s inert row).** The A2 no-sync
        // route path has already launched this kernel before the host can see
        // the miss, so the row must be written without dereferencing an
        // unresolved address: zero the destination row and return. Idempotent
        // across the grid's blocks.
        for (int row = static_cast<int>(threadIdx.x); row < n;
             row += static_cast<int>(blockDim.x)) {
            group.y[row] = 0.0f;
        }
        return;
    }
    stage_nvfp4_activation(group.x, stage, k);
    __syncthreads();

    const int rows_per_launch_block = gemv_warps_per_block * gemv_rows_per_warp;
    const int row_blocks = (n + rows_per_launch_block - 1) / rows_per_launch_block;
    const int stride = static_cast<int>(gridDim.x);
    for (int block = static_cast<int>(blockIdx.x); block < row_blocks;
         block += stride) {
        gemv_nvfp4_f32_rows_block_at<gemv_warps_per_block>(
            group.w_packed, group.w_scales, group.scale_2, stage,
            nvfp4_stage_stride, group.y, n, k, block);
    }
}

// One group of the **fused gate/up** decode GEMV: both the gate and the up
// matrix of one expert against one activation row, writing the exact path's
// activation `silu(gate) * up` straight into the destination row.
//
// The record carries the same five operands per matrix that `GemvF32Group` does
// and no arithmetic of its own - only addresses and the two per-tensor scales -
// and the `act` row it writes is the row `moe_silu_mul` would have read out of
// a `[gate | up]` pair, so the fused launch cannot compute anything the pair of
// launches plus that kernel did not.
struct GemvF32GroupPair {
    const uint8_t *w_packed_gate;
    const uint8_t *w_scales_gate;
    const uint8_t *w_packed_up;
    const uint8_t *w_scales_up;
    const float *x;
    float *y;
    float gate_scale_2;
    float up_scale_2;
};

static_assert(sizeof(GemvF32GroupPair) == 56,
              "the fused gate/up GEMV's record is 56 bytes");

// `moe_silu_mul`'s `silu` - the reference's `x / (1 + exp(-x))`, in `moe.cu` -
// spelled again here because a cubin is one translation unit, so this kernel
// cannot call the other file's copy. The same expression on the same operand
// compiles to the same instructions; the test `the fused gate/up nvfp4 gemv is
// bit-identical to the two launches plus moe_silu_mul` compares the fused
// launch's words against the two grouped launches followed by that kernel.
__device__ __forceinline__ float silu_gate_up(float value) {
    return value / (1.f + expf(-value));
}

// Both matrices per block: one activation stage, two weight streams, and the
// `silu(gate) * up` epilogue in the row's own lane.
//
// Every product is `gemv_nvfp4_f32_rows_block`'s: the same eight lanes per row,
// the same ascending unit order, the same two `fmaf` per unit against the two
// per-16 scales, the same `reduce_row_group` butterfly. What the fusion removes
// is the second launch, the second activation stage, and the half of the
// shared-memory activation reads the two matrices duplicated - a unit's 32
// staged floats are read once and used by both accumulators. The intermediate
// `[gate | up]` rows never reach global memory: the two totals meet in the
// register of the row group's lane 0 and leave as the one `act` word.
// `block` is the row block this pass covers - `blockIdx.x` for a one-pass
// launch, and the grid-stride loop's index when the launcher sizes `.x` to the
// card's resident blocks. It changes only which block a row lands in.
template <int kWarps>
__device__ __forceinline__ void gemv_nvfp4_f32_rows_block_gate_up(
    const uint8_t *__restrict__ gate_packed,
    const uint8_t *__restrict__ gate_scales, float gate_scale_2,
    const uint8_t *__restrict__ up_packed,
    const uint8_t *__restrict__ up_scales, float up_scale_2,
    const float *__restrict__ x, int unit_stride, float *__restrict__ y,
    int n, int k, int block) {
    const RowSlot slot = row_slot_at(block, kWarps * gemv_rows_per_warp);
    if (slot.row >= n) {
        return;
    }

    const size_t packed_row = static_cast<size_t>(slot.row) *
                              static_cast<size_t>(k / 2);
    const size_t scale_row = static_cast<size_t>(slot.row) *
                             static_cast<size_t>(k / nvfp4_scale_elems);
    const uint8_t *gate_row = gate_packed + packed_row;
    const uint8_t *gate_scale_row = gate_scales + scale_row;
    const uint8_t *up_row = up_packed + packed_row;
    const uint8_t *up_scale_row = up_scales + scale_row;
    const int units = k / 32;
    float gate_acc = 0.0f;
    float up_acc = 0.0f;
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 gate_block = *reinterpret_cast<const uint4 *>(gate_row + unit * 16);
        const uint4 up_block = *reinterpret_cast<const uint4 *>(up_row + unit * 16);
        const uint16_t gate_pair =
            *reinterpret_cast<const uint16_t *>(gate_scale_row + unit * 2);
        const uint16_t up_pair =
            *reinterpret_cast<const uint16_t *>(up_scale_row + unit * 2);
        const float gate_lo = e4m3_value(gate_pair & 0xffu) * gate_scale_2;
        const float gate_hi = e4m3_value(gate_pair >> 8) * gate_scale_2;
        const float up_lo = e4m3_value(up_pair & 0xffu) * up_scale_2;
        const float up_hi = e4m3_value(up_pair >> 8) * up_scale_2;
        const float *column = x + unit * unit_stride;
        const float gate_low_sum = dot_e2m1_8_hw(gate_block.x, column) +
                                   dot_e2m1_8_hw(gate_block.y, column + 8);
        const float gate_high_sum = dot_e2m1_8_hw(gate_block.z, column + 16) +
                                    dot_e2m1_8_hw(gate_block.w, column + 24);
        const float up_low_sum = dot_e2m1_8_hw(up_block.x, column) +
                                 dot_e2m1_8_hw(up_block.y, column + 8);
        const float up_high_sum = dot_e2m1_8_hw(up_block.z, column + 16) +
                                  dot_e2m1_8_hw(up_block.w, column + 24);
        gate_acc = fmaf(gate_low_sum, gate_lo, gate_acc);
        gate_acc = fmaf(gate_high_sum, gate_hi, gate_acc);
        up_acc = fmaf(up_low_sum, up_lo, up_acc);
        up_acc = fmaf(up_high_sum, up_hi, up_acc);
    }

    const float gate_total = reduce_row_group(gate_acc, slot.group_mask);
    const float up_total = reduce_row_group(up_acc, slot.group_mask);
    if (slot.chunk_lane == 0) {
        y[slot.row] = silu_gate_up(gate_total) * up_total;
    }
}

// The **fused gate/up** grouped decode GEMV: the routed expert's gate and up
// projections and the `moe_silu_mul` that follows them in one launch.
//
// The launch shape is `gemv_nvfp4_f32_split_grouped`'s - `.y = group count`,
// 256 threads, the same `(k / 32) * 36`-float activation stage, `.x` sized to
// the card's resident blocks with the block striding over its row blocks - over
// a table of `GemvF32GroupPair` records. One token's routed decode per layer is
// therefore two launches (this one and the down projection) where it was four
// (gate, up, silu-mul, down), and the family's 56 launches per token on rank 0
// fall to 28.
//
// The stride loop is what a 64-register block needs: this kernel holds two
// accumulators and two weight streams, so it is resident 4 blocks a SM where
// the single-matrix grouped kernel is resident 6. Its 200-block one-pass grid
// was 1.39 waves of 144 slots and the 56-block tail cost 2.9 % (47.07 vs
// 48.48 us on the gate/up shape, `tools/bench/gemv_nvfp4_routed_stream.cu`);
// two passes a block lands the grid on 100 blocks, one wave.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_nvfp4_f32_split_grouped_gate_up(
    const GemvF32GroupPair *__restrict__ groups, int n, int k) {
    extern __shared__ __align__(16) float stage[];

    const GemvF32GroupPair group = groups[static_cast<int>(blockIdx.y)];
    if (group.x == nullptr) {
        // A miss record (`moe_route_resolve`'s inert row): write the zero
        // activation row rather than stage an unresolved address. See
        // `gemv_nvfp4_f32_split_grouped`.
        for (int row = static_cast<int>(threadIdx.x); row < n;
             row += static_cast<int>(blockDim.x)) {
            group.y[row] = 0.0f;
        }
        return;
    }
    stage_nvfp4_activation(group.x, stage, k);
    __syncthreads();

    const int rows_per_launch_block = gemv_warps_per_block * gemv_rows_per_warp;
    const int row_blocks = (n + rows_per_launch_block - 1) / rows_per_launch_block;
    const int stride = static_cast<int>(gridDim.x);
    for (int block = static_cast<int>(blockIdx.x); block < row_blocks;
         block += stride) {
        gemv_nvfp4_f32_rows_block_gate_up<gemv_warps_per_block>(
            group.w_packed_gate, group.w_scales_gate, group.gate_scale_2,
            group.w_packed_up, group.w_scales_up, group.up_scale_2,
            stage, nvfp4_stage_stride, group.y, n, k, block);
    }
}

// ---------------------------------------------------------------------------
// The **row-batched grouped** decode GEMV: the `k + 1`-row verify form of the
// two grouped kernels above.
//
// The routed decode path uses the grouped kernels above at one token because a
// per-(layer, expert, projection) launch is a 20-40 block grid that cannot fill
// the card; at `k + 1` rows it used `gemv_nvfp4_f32_split_rows` once per expert
// per projection, which put 16.5 experts x 3 launches x 48 layers back on the
// host (2,409 launches in a two-row forward) and measured 8.04 ms of device
// time against the one-row step's 1.06 ms. These two kernels are the same two
// grids with an **m-row** group: each group is still one expert's matrix, and
// its rows are the pairs routed to it, so the weight stream is read once per
// expert instead of once per row and the whole layer is two launches.
//
// `gemv_group_rows_tile` activation rows are held in shared memory at once, one
// `(k / 32) * 36`-float stage each; a group with more rows than the tile loops
// over its rows a tile at a time. **A loop is a second read of the whole weight
// slab**, so the tile is the widest one a group can need: an expert serving
// three or four of a four-row verify's pairs read its 1.84 MB of gate/up (and
// its 0.92 MB of down) twice at tile 2. The dispatch is by the group's own row
// count, so a group of one, two or three rows stages and accumulates exactly
// the rows it has - a wider tile never spends its arithmetic on a group that
// cannot fill it, which is what the tile-2 bound was protecting. Measured at
// the three-row verify union (G = 21: m = 1 for 67 %, m = 2 for 22 %, m = 3 for
// 11 % of groups): the exact three-row body on the down kernel reads 49.8 us a
// layer against the four-row body's 52.7 us at the same grid (a dummy fourth
// row is 33 % more dots for the 11 % three-row groups).
//
// **The bound is still rule 37's**: the gate/up stage is `k = hidden = 2560`,
// so one row is 80 * 36 floats = 11,520 B and four is 46,080 B; `smem x 2` is
// 92,160 B against the card's 100 KB (`102,400 B`), and the kernel's registers
// stay under the 128 that two 256-thread blocks a multiprocessor need. The down
// projection's stage is a quarter of that (`k = moe_intermediate = 640`).
//
// The arithmetic does not move: `gemv_nvfp4_f32_rows_block_gate_up_rows_at` runs
// `gemv_nvfp4_f32_rows_block_gate_up`'s unit loop, scale pair, four e2m1 dots
// and two `fmaf`s per row in the same ascending order, so every word is the
// per-row launch's word (`the row-batched grouped nvfp4 gemv is bit-identical
// to one launch per expert and row`).
static constexpr int gemv_group_rows_tile = 4;

// One group of the row-batched **fused gate/up** grouped decode GEMV: one
// expert's gate and up matrices, the row list of the pairs routed to it, and
// the first `act` row it writes.
//
// `x_rows` is the group's span of the layer's route-pair table (token rows in
// `stream_in`, in token order); row `b`'s gate/up product, its `silu(gate) * up`
// and its destination `act` row are all that pair's. The record is 56 bytes and
// `gemv.zig`'s `F32GroupPairRows` static-asserts the same layout.
struct GemvF32GroupPairRows {
    const uint8_t *w_packed_gate;
    const uint8_t *w_scales_gate;
    const uint8_t *w_packed_up;
    const uint8_t *w_scales_up;
    const int *x_rows;
    float gate_scale_2;
    float up_scale_2;
    int act_first;
    int m;
};

static_assert(sizeof(GemvF32GroupPairRows) == 56,
              "the row-batched grouped fused GEMV's record is 56 bytes");

// One group of the row-batched grouped decode GEMV: one expert's projection,
// the `m` destination rows of its pairs, and the first `act` row it reads.
//
// The activation rows are **contiguous** (`x_first + b`): the gate/up launch
// wrote this group's `act` rows back to back, so the down launch names the
// block, not a list. The destinations are the layer's `moe_expert_out` rows and
// are a scatter, so they come from the route-pair table's second half.
struct GemvF32GroupRows {
    const uint8_t *w_packed;
    const uint8_t *w_scales;
    const int *y_rows;
    float scale_2;
    int x_first;
    int m;
    int pad;
};

static_assert(sizeof(GemvF32GroupRows) == 40,
              "the row-batched grouped GEMV's record is 40 bytes");

// One row block of the row-batched **fused gate/up** grouped GEMV: `kRows`
// activation rows of one expert share the weight stream.
//
// `stage` is `kRows` stages of `row_stride` floats; `row_base` is the group row
// the first stage holds and `m` the group's row count, so a slot past the last
// valid row is staged with the last valid row and simply not written.
template <int kWarps, int kRows>
__device__ __forceinline__ void gemv_nvfp4_f32_rows_block_gate_up_rows_at(
    const uint8_t *__restrict__ gate_packed,
    const uint8_t *__restrict__ gate_scales, float gate_scale_2,
    const uint8_t *__restrict__ up_packed,
    const uint8_t *__restrict__ up_scales, float up_scale_2,
    const float *__restrict__ stage, int row_stride, int row_base,
    int act_first, int m,
    float *__restrict__ y, int n, int k, int block) {
    const RowSlot slot = row_slot_at(block, kWarps * gemv_rows_per_warp);
    if (slot.row >= n) {
        return;
    }

    const size_t packed_row = static_cast<size_t>(slot.row) *
                              static_cast<size_t>(k / 2);
    const size_t scale_row = static_cast<size_t>(slot.row) *
                             static_cast<size_t>(k / nvfp4_scale_elems);
    const uint8_t *gate_row = gate_packed + packed_row;
    const uint8_t *gate_scale_row = gate_scales + scale_row;
    const uint8_t *up_row = up_packed + packed_row;
    const uint8_t *up_scale_row = up_scales + scale_row;
    const int units = k / 32;
    float gate_acc[kRows];
    float up_acc[kRows];
#pragma unroll
    for (int b = 0; b < kRows; ++b) {
        gate_acc[b] = 0.0f;
        up_acc[b] = 0.0f;
    }
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 gate_block = *reinterpret_cast<const uint4 *>(gate_row + unit * 16);
        const uint4 up_block = *reinterpret_cast<const uint4 *>(up_row + unit * 16);
        const uint16_t gate_pair =
            *reinterpret_cast<const uint16_t *>(gate_scale_row + unit * 2);
        const uint16_t up_pair =
            *reinterpret_cast<const uint16_t *>(up_scale_row + unit * 2);
        const float gate_lo = e4m3_value(gate_pair & 0xffu) * gate_scale_2;
        const float gate_hi = e4m3_value(gate_pair >> 8) * gate_scale_2;
        const float up_lo = e4m3_value(up_pair & 0xffu) * up_scale_2;
        const float up_hi = e4m3_value(up_pair >> 8) * up_scale_2;
#pragma unroll
        for (int b = 0; b < kRows; ++b) {
            const float *column = stage +
                                  static_cast<size_t>(b) *
                                      static_cast<size_t>(row_stride) +
                                  unit * nvfp4_stage_stride;
            const float gate_low_sum = dot_e2m1_8_hw(gate_block.x, column) +
                                       dot_e2m1_8_hw(gate_block.y, column + 8);
            const float gate_high_sum = dot_e2m1_8_hw(gate_block.z, column + 16) +
                                        dot_e2m1_8_hw(gate_block.w, column + 24);
            const float up_low_sum = dot_e2m1_8_hw(up_block.x, column) +
                                     dot_e2m1_8_hw(up_block.y, column + 8);
            const float up_high_sum = dot_e2m1_8_hw(up_block.z, column + 16) +
                                      dot_e2m1_8_hw(up_block.w, column + 24);
            gate_acc[b] = fmaf(gate_low_sum, gate_lo, gate_acc[b]);
            gate_acc[b] = fmaf(gate_high_sum, gate_hi, gate_acc[b]);
            up_acc[b] = fmaf(up_low_sum, up_lo, up_acc[b]);
            up_acc[b] = fmaf(up_high_sum, up_hi, up_acc[b]);
        }
    }

#pragma unroll
    for (int b = 0; b < kRows; ++b) {
        const float gate_total = reduce_row_group(gate_acc[b], slot.group_mask);
        const float up_total = reduce_row_group(up_acc[b], slot.group_mask);
        if (slot.chunk_lane == 0 && row_base + b < m) {
            y[static_cast<size_t>(act_first + row_base + b) *
                  static_cast<size_t>(n) +
              slot.row] = silu_gate_up(gate_total) * up_total;
        }
    }
}

// Stages `kRows` of a group's activation rows and runs the row blocks in
// `[block_start, row_blocks)` with `block_stride` over them. A group past the
// tile loops a tile at a time.
template <int kRows>
__device__ __forceinline__ void gemv_nvfp4_f32_grouped_gate_up_rows_body(
    const GemvF32GroupPairRows &group,
    const float *__restrict__ x,
    float *__restrict__ y,
    float *stage,
    int n, int k, int block_start, int block_stride) {
    assert(block_stride > 0);
    const int units = k / 32;
    const int row_stride = units * nvfp4_stage_stride;
    const int rows_per_launch_block = gemv_warps_per_block * gemv_rows_per_warp;
    const int row_blocks = (n + rows_per_launch_block - 1) / rows_per_launch_block;
    for (int base = 0; base < group.m; base += kRows) {
        const int remaining = group.m - base;
        const int rows_here = (remaining < kRows) ? remaining : kRows;
#pragma unroll
        for (int b = 0; b < kRows; ++b) {
            const int seq = base + ((b < rows_here) ? b : (rows_here - 1));
            const int source = group.x_rows[seq];
            stage_nvfp4_activation(
                x + static_cast<size_t>(source) * static_cast<size_t>(k),
                stage + static_cast<size_t>(b) * static_cast<size_t>(row_stride),
                k);
        }
        __syncthreads();
        for (int block = block_start; block < row_blocks; block += block_stride) {
            gemv_nvfp4_f32_rows_block_gate_up_rows_at<gemv_warps_per_block, kRows>(
                group.w_packed_gate, group.w_scales_gate, group.gate_scale_2,
                group.w_packed_up, group.w_scales_up, group.up_scale_2,
                stage, row_stride, base, group.act_first, group.m, y, n, k,
                block);
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_nvfp4_f32_split_grouped_gate_up_rows(
    const GemvF32GroupPairRows *__restrict__ groups,
    const float *__restrict__ x,
    float *__restrict__ y,
    int n, int k) {
    extern __shared__ __align__(16) float stage[];
    const GemvF32GroupPairRows group = groups[static_cast<int>(blockIdx.y)];
    const int block_start = static_cast<int>(blockIdx.x);
    const int block_stride = static_cast<int>(gridDim.x);
    if (group.m <= 1) {
        gemv_nvfp4_f32_grouped_gate_up_rows_body<1>(
            group, x, y, stage, n, k, block_start, block_stride);
    } else if (group.m <= 2) {
        gemv_nvfp4_f32_grouped_gate_up_rows_body<2>(
            group, x, y, stage, n, k, block_start, block_stride);
    } else if (group.m == 3) {
        // The three-row exact body: the four-row one computes a fourth copy of
        // the last row only to discard its write. Every written word is the
        // same (row order, units, scales, reduce), so this is a pure arith-
        // metic cut for an m = 3 group, not a new arithmetic path.
        gemv_nvfp4_f32_grouped_gate_up_rows_body<3>(
            group, x, y, stage, n, k, block_start, block_stride);
    } else {
        gemv_nvfp4_f32_grouped_gate_up_rows_body<gemv_group_rows_tile>(
            group, x, y, stage, n, k, block_start, block_stride);
    }
}

// **The device-counted form of the rows gate/up launch** (W14-A2ROWS, grid
// corrected W19-A2WARM). A no-readback step launches the grouped kernels
// before the host knows how many distinct experts the resolver found, so the
// grid is shaped by the route's pair bound `group_capacity` (`gridDim.y`)
// instead of `distinct`, and this kernel reads the resolver's
// `[miss_flag, distinct, ...]` status record to gate it: a block whose
// `blockIdx.y >= distinct` returns before it touches `groups`. Within the gate
// the mapping is the sync kernel's exactly - `.y` the group, `.x` the first
// row block, `gridDim.x` the stride - so the armed rows path runs the same
// full grid as the sync one. The one-wave static-worker partition this
// replaces (`group = blockIdx.x % distinct`, four to eight row blocks run
// sequentially a block) gave an m = 3 group's block three times the work of an
// m = 1 group's and cost +0.88 ms at k = 2 and +2.69 ms at k = 4 on the merged
// trunk (`w19-a2warm-2026-12-20.md`). A missing group's `m == 0` record stages
// and writes nothing.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_nvfp4_f32_split_grouped_gate_up_rows_counted(
    const GemvF32GroupPairRows *__restrict__ groups,
    const uint32_t *__restrict__ group_status,
    const float *__restrict__ x,
    float *__restrict__ y,
    int n, int k) {
    extern __shared__ __align__(16) float stage[];
    const int distinct = static_cast<int>(group_status[1]);
    if (distinct <= 0) {
        return;
    }
    const int group_index = static_cast<int>(blockIdx.y);
    if (group_index >= distinct) {
        return;
    }
    const int block_start = static_cast<int>(blockIdx.x);
    const int block_stride = static_cast<int>(gridDim.x);
    const GemvF32GroupPairRows group = groups[group_index];
    if (group.m <= 1) {
        gemv_nvfp4_f32_grouped_gate_up_rows_body<1>(
            group, x, y, stage, n, k, block_start, block_stride);
    } else if (group.m <= 2) {
        gemv_nvfp4_f32_grouped_gate_up_rows_body<2>(
            group, x, y, stage, n, k, block_start, block_stride);
    } else if (group.m == 3) {
        // Same exact three-row body as the sync kernel's.
        gemv_nvfp4_f32_grouped_gate_up_rows_body<3>(
            group, x, y, stage, n, k, block_start, block_stride);
    } else {
        gemv_nvfp4_f32_grouped_gate_up_rows_body<gemv_group_rows_tile>(
            group, x, y, stage, n, k, block_start, block_stride);
    }
}

// One row block of the row-batched grouped decode GEMV: `kRows` activation rows
// of one expert share the weight stream, and each lands in its own destination
// row from `y_rows`.
template <int kWarps, int kRows>
__device__ __forceinline__ void gemv_nvfp4_f32_rows_block_rows_at(
    const uint8_t *__restrict__ w_packed,
    const uint8_t *__restrict__ w_scales,
    float w_scale_2,
    const float *__restrict__ stage, int row_stride, int row_base, int m,
    const int *__restrict__ y_rows,
    float *__restrict__ y, int n, int k, int block) {
    const RowSlot slot = row_slot_at(block, kWarps * gemv_rows_per_warp);
    if (slot.row >= n) {
        return;
    }

    const uint8_t *w_row = w_packed + static_cast<size_t>(slot.row) *
                                        static_cast<size_t>(k / 2);
    const uint8_t *s_row = w_scales + static_cast<size_t>(slot.row) *
                                        static_cast<size_t>(k / nvfp4_scale_elems);
    const int units = k / 32;
    float acc[kRows];
#pragma unroll
    for (int b = 0; b < kRows; ++b) {
        acc[b] = 0.0f;
    }
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        const uint16_t scale_pair =
            *reinterpret_cast<const uint16_t *>(s_row + unit * 2);
        const float scale_lo = e4m3_value(scale_pair & 0xffu) * w_scale_2;
        const float scale_hi = e4m3_value(scale_pair >> 8) * w_scale_2;
#pragma unroll
        for (int b = 0; b < kRows; ++b) {
            const float *column = stage +
                                  static_cast<size_t>(b) *
                                      static_cast<size_t>(row_stride) +
                                  unit * nvfp4_stage_stride;
            const float lo = dot_e2m1_8_hw(packed.x, column) +
                             dot_e2m1_8_hw(packed.y, column + 8);
            const float hi = dot_e2m1_8_hw(packed.z, column + 16) +
                             dot_e2m1_8_hw(packed.w, column + 24);
            acc[b] = fmaf(lo, scale_lo, acc[b]);
            acc[b] = fmaf(hi, scale_hi, acc[b]);
        }
    }

#pragma unroll
    for (int b = 0; b < kRows; ++b) {
        const float total = reduce_row_group(acc[b], slot.group_mask);
        if (slot.chunk_lane == 0 && row_base + b < m) {
            y[static_cast<size_t>(y_rows[row_base + b]) *
                  static_cast<size_t>(n) +
              slot.row] = total;
        }
    }
}

// Stages `kRows` of a group's contiguous `act` rows and runs the row blocks in
// `[block_start, row_blocks)` with `block_stride` over them.
template <int kRows>
__device__ __forceinline__ void gemv_nvfp4_f32_grouped_rows_body(
    const GemvF32GroupRows &group,
    const float *__restrict__ x,
    float *__restrict__ y,
    float *stage,
    int n, int k, int block_start, int block_stride) {
    assert(block_stride > 0);
    const int units = k / 32;
    const int row_stride = units * nvfp4_stage_stride;
    const int rows_per_launch_block = gemv_warps_per_block * gemv_rows_per_warp;
    const int row_blocks = (n + rows_per_launch_block - 1) / rows_per_launch_block;
    for (int base = 0; base < group.m; base += kRows) {
        const int remaining = group.m - base;
        const int rows_here = (remaining < kRows) ? remaining : kRows;
#pragma unroll
        for (int b = 0; b < kRows; ++b) {
            const int seq = base + ((b < rows_here) ? b : (rows_here - 1));
            stage_nvfp4_activation(
                x + static_cast<size_t>(group.x_first + seq) *
                        static_cast<size_t>(k),
                stage + static_cast<size_t>(b) * static_cast<size_t>(row_stride),
                k);
        }
        __syncthreads();
        for (int block = block_start; block < row_blocks; block += block_stride) {
            gemv_nvfp4_f32_rows_block_rows_at<gemv_warps_per_block, kRows>(
                group.w_packed, group.w_scales, group.scale_2,
                stage, row_stride, base, group.m, group.y_rows, y, n, k,
                block);
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_nvfp4_f32_split_grouped_rows(
    const GemvF32GroupRows *__restrict__ groups,
    const float *__restrict__ x,
    float *__restrict__ y,
    int n, int k) {
    extern __shared__ __align__(16) float stage[];
    const GemvF32GroupRows group = groups[static_cast<int>(blockIdx.y)];
    const int block_start = static_cast<int>(blockIdx.x);
    const int block_stride = static_cast<int>(gridDim.x);
    if (group.m <= 1) {
        gemv_nvfp4_f32_grouped_rows_body<1>(
            group, x, y, stage, n, k, block_start, block_stride);
    } else if (group.m <= 2) {
        gemv_nvfp4_f32_grouped_rows_body<2>(
            group, x, y, stage, n, k, block_start, block_stride);
    } else if (group.m == 3) {
        // Same exact three-row body as the fused gate/up kernel's: a written
        // word cannot move because only the discarded fourth row is not run.
        gemv_nvfp4_f32_grouped_rows_body<3>(
            group, x, y, stage, n, k, block_start, block_stride);
    } else {
        gemv_nvfp4_f32_grouped_rows_body<gemv_group_rows_tile>(
            group, x, y, stage, n, k, block_start, block_stride);
    }
}

// The device-counted form of the rows down launch; the grid gate and stride
// are `gemv_nvfp4_f32_split_grouped_gate_up_rows_counted`'s.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_nvfp4_f32_split_grouped_rows_counted(
    const GemvF32GroupRows *__restrict__ groups,
    const uint32_t *__restrict__ group_status,
    const float *__restrict__ x,
    float *__restrict__ y,
    int n, int k) {
    extern __shared__ __align__(16) float stage[];
    const int distinct = static_cast<int>(group_status[1]);
    if (distinct <= 0) {
        return;
    }
    const int group_index = static_cast<int>(blockIdx.y);
    if (group_index >= distinct) {
        return;
    }
    const int block_start = static_cast<int>(blockIdx.x);
    const int block_stride = static_cast<int>(gridDim.x);
    const GemvF32GroupRows group = groups[group_index];
    if (group.m <= 1) {
        gemv_nvfp4_f32_grouped_rows_body<1>(
            group, x, y, stage, n, k, block_start, block_stride);
    } else if (group.m <= 2) {
        gemv_nvfp4_f32_grouped_rows_body<2>(
            group, x, y, stage, n, k, block_start, block_stride);
    } else if (group.m == 3) {
        // Same exact three-row body as the sync kernel's.
        gemv_nvfp4_f32_grouped_rows_body<3>(
            group, x, y, stage, n, k, block_start, block_stride);
    } else {
        gemv_nvfp4_f32_grouped_rows_body<gemv_group_rows_tile>(
            group, x, y, stage, n, k, block_start, block_stride);
    }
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

// One group of the row-batched E4M3-blockwise **fused gate/up** grouped GEMV
// (`Fp8BlockGroupPairRows` in `gemv.zig`): one expert's gate and up matrices
// (E4M3 codes and per-128 block inverse scales), the `m` activation rows its
// pairs read from `x`, and the first `act` row its `silu(gate) * up` epilogue
// writes (contiguous bf16 rows). The record is 48 bytes and `gemv.zig`
// static-asserts the same layout.
struct GemvFp8BlockGroupPairRows {
    const uint8_t *w_codes_gate;
    const __nv_bfloat16 *w_scales_gate;
    const uint8_t *w_codes_up;
    const __nv_bfloat16 *w_scales_up;
    const int *x_rows;
    int act_first;
    int m;
};
static_assert(sizeof(GemvFp8BlockGroupPairRows) == 48,
              "the row-batched grouped FP8 gate/up GEMV record is 48 bytes");

// One group of the row-batched E4M3-blockwise **down** grouped GEMV
// (`Fp8BlockGroupRows` in `gemv.zig`): one expert's matrix, the `m` contiguous
// bf16 activation rows from `x_first`, and the `m` destination rows listed in
// `y_rows`. The destination is f32 holding the bf16-rounded product widened,
// the two words `gemv_fp8_blockwise_bf16` and `moe_convert_f32` write. The
// record is 40 bytes and `gemv.zig` static-asserts the same layout.
struct GemvFp8BlockGroupRows {
    const uint8_t *w_codes;
    const __nv_bfloat16 *w_scales;
    const int *y_rows;
    int x_first;
    int m;
    int pad;
};
static_assert(sizeof(GemvFp8BlockGroupRows) == 40,
              "the row-batched grouped FP8 GEMV record is 40 bytes");

// One row block of the row-batched **fused gate/up** E4M3-blockwise grouped
// GEMV: `kRows` activation rows of one expert share the weight stream.
//
// Every product is `gemv_fp8_blockwise_bf16`'s: the same eight lanes per row,
// the same `uint4` weight word, the same per-128 inverse scale bits and the
// same four `dot_e4m3_4` sums folded with `fmaf` in the same ascending unit
// order. The epilogue is the chain the ungrouped draft path ran after the two
// launches: each total rounded to bf16 and widened (`moe_convert_f32`),
// `silu(gate) * up` in f32 (`moe_silu_mul`), then rounded to bf16
// (`model_cast_f32_bf16`).
template <int kWarps, int kRows>
__device__ __forceinline__ void gemv_fp8_blockwise_rows_block_gate_up_rows_at(
    const uint8_t *__restrict__ gate_codes,
    const __nv_bfloat16 *__restrict__ gate_scales,
    const uint8_t *__restrict__ up_codes,
    const __nv_bfloat16 *__restrict__ up_scales,
    const __nv_bfloat16 *__restrict__ x,
    const int *__restrict__ x_rows,
    int row_base, int act_first, int m,
    const float *__restrict__ e4m3,
    __nv_bfloat16 *__restrict__ y, int n, int k, int block) {
    const RowSlot slot = row_slot_at(block, kWarps * gemv_rows_per_warp);
    if (slot.row >= n) {
        return;
    }

    const int scale_cols = (k + fp8_scale_tile - 1) / fp8_scale_tile;
    const int scale_row = slot.row / fp8_scale_tile;
    const uint8_t *gate_row =
        gate_codes + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
    const uint8_t *up_row =
        up_codes + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
    const __nv_bfloat16 *gate_scale_row =
        gate_scales + static_cast<size_t>(scale_row) *
                          static_cast<size_t>(scale_cols);
    const __nv_bfloat16 *up_scale_row =
        up_scales + static_cast<size_t>(scale_row) *
                        static_cast<size_t>(scale_cols);
    const int units = k / nvfp4_block_elems;  // one uint4 == 16 E4M3 weights

    const int rows_here = ((m - row_base) < kRows) ? (m - row_base) : kRows;
    const __nv_bfloat16 *x_row_ptr[kRows];
#pragma unroll
    for (int b = 0; b < kRows; ++b) {
        const int seq = row_base + ((b < rows_here) ? b : (rows_here - 1));
        x_row_ptr[b] =
            x + static_cast<size_t>(x_rows[seq]) * static_cast<size_t>(k);
    }

    float gate_acc[kRows];
    float up_acc[kRows];
#pragma unroll
    for (int b = 0; b < kRows; ++b) {
        gate_acc[b] = 0.0f;
        up_acc[b] = 0.0f;
    }
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 gate_packed =
            *reinterpret_cast<const uint4 *>(gate_row + unit * 16);
        const uint4 up_packed =
            *reinterpret_cast<const uint4 *>(up_row + unit * 16);
        const int column = unit * nvfp4_block_elems;
        const int block_col = column / fp8_scale_tile;
        const uint32_t gate_bits =
            __bfloat16_as_ushort(gate_scale_row[block_col]);
        const float gate_scale = __uint_as_float(gate_bits << 16);
        const uint32_t up_bits =
            __bfloat16_as_ushort(up_scale_row[block_col]);
        const float up_scale = __uint_as_float(up_bits << 16);
#pragma unroll
        for (int b = 0; b < kRows; ++b) {
            const uint4 xa =
                *reinterpret_cast<const uint4 *>(x_row_ptr[b] + column);
            const uint4 xb =
                *reinterpret_cast<const uint4 *>(x_row_ptr[b] + column + 8);
            const float gate_partial =
                dot_e4m3_4(gate_packed.x, xa.x, xa.y, e4m3) +
                dot_e4m3_4(gate_packed.y, xa.z, xa.w, e4m3) +
                dot_e4m3_4(gate_packed.z, xb.x, xb.y, e4m3) +
                dot_e4m3_4(gate_packed.w, xb.z, xb.w, e4m3);
            const float up_partial =
                dot_e4m3_4(up_packed.x, xa.x, xa.y, e4m3) +
                dot_e4m3_4(up_packed.y, xa.z, xa.w, e4m3) +
                dot_e4m3_4(up_packed.z, xb.x, xb.y, e4m3) +
                dot_e4m3_4(up_packed.w, xb.z, xb.w, e4m3);
            gate_acc[b] = fmaf(gate_partial, gate_scale, gate_acc[b]);
            up_acc[b] = fmaf(up_partial, up_scale, up_acc[b]);
        }
    }

#pragma unroll
    for (int b = 0; b < kRows; ++b) {
        const float gate_total = reduce_row_group(gate_acc[b], slot.group_mask);
        const float up_total = reduce_row_group(up_acc[b], slot.group_mask);
        if (slot.chunk_lane == 0 && row_base + b < m) {
            const float gate_word =
                __bfloat162float(__float2bfloat16(gate_total));
            const float up_word = __bfloat162float(__float2bfloat16(up_total));
            const float act = silu_gate_up(gate_word) * up_word;
            y[static_cast<size_t>(act_first + row_base + b) *
                  static_cast<size_t>(n) +
              slot.row] = __float2bfloat16_rn(act);
        }
    }
}

template <int kRows>
__device__ __forceinline__ void gemv_fp8_blockwise_grouped_gate_up_rows_body(
    const GemvFp8BlockGroupPairRows &group,
    const __nv_bfloat16 *__restrict__ x,
    __nv_bfloat16 *__restrict__ y,
    const float *__restrict__ e4m3,
    int n, int k) {
    const int row_blocks = (n + gemv_rows_per_block - 1) / gemv_rows_per_block;
    const int stride = static_cast<int>(gridDim.x);
    for (int base = 0; base < group.m; base += kRows) {
        for (int block = static_cast<int>(blockIdx.x); block < row_blocks;
             block += stride) {
            gemv_fp8_blockwise_rows_block_gate_up_rows_at<
                gemv_warps_per_block, kRows>(
                group.w_codes_gate, group.w_scales_gate,
                group.w_codes_up, group.w_scales_up, x, group.x_rows,
                base, group.act_first, group.m, e4m3, y, n, k, block);
        }
    }
}

// One launch for `group_count` experts' gate, up and `silu(gate) * up` over
// every row routed to each: the E4M3-blockwise row-batched form of
// `gemv_fp8_blockwise_bf16` plus its epilogue kernels.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_fp8_blockwise_grouped_gate_up_rows(
    const GemvFp8BlockGroupPairRows *__restrict__ groups,
    const __nv_bfloat16 *__restrict__ x,
    __nv_bfloat16 *__restrict__ y,
    int n, int k) {
    __shared__ DecodeTables tables;
    fill_decode_tables(&tables);
    __syncthreads();
    const GemvFp8BlockGroupPairRows group =
        groups[static_cast<int>(blockIdx.y)];
    if (group.m <= 1) {
        gemv_fp8_blockwise_grouped_gate_up_rows_body<1>(
            group, x, y, tables.e4m3, n, k);
    } else if (group.m <= 2) {
        gemv_fp8_blockwise_grouped_gate_up_rows_body<2>(
            group, x, y, tables.e4m3, n, k);
    } else {
        gemv_fp8_blockwise_grouped_gate_up_rows_body<gemv_group_rows_tile>(
            group, x, y, tables.e4m3, n, k);
    }
}

// One row block of the row-batched E4M3-blockwise **down** grouped GEMV:
// `kRows` contiguous activation rows of one expert share the weight stream and
// each lands in its own destination row of `y_rows`. Every product is
// `gemv_fp8_blockwise_bf16`'s and the store is that launch's bf16 word widened
// to f32 exactly as `moe_convert_f32` widens it.
template <int kWarps, int kRows>
__device__ __forceinline__ void gemv_fp8_blockwise_rows_block_rows_at(
    const uint8_t *__restrict__ w_codes,
    const __nv_bfloat16 *__restrict__ w_scales,
    const __nv_bfloat16 *__restrict__ x,
    int x_first,
    const int *__restrict__ y_rows,
    int row_base, int m,
    const float *__restrict__ e4m3,
    float *__restrict__ y, int n, int k, int block) {
    const RowSlot slot = row_slot_at(block, kWarps * gemv_rows_per_warp);
    if (slot.row >= n) {
        return;
    }

    const int scale_cols = (k + fp8_scale_tile - 1) / fp8_scale_tile;
    const int scale_row = slot.row / fp8_scale_tile;
    const uint8_t *w_row =
        w_codes + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
    const __nv_bfloat16 *scale_row_ptr =
        w_scales + static_cast<size_t>(scale_row) *
                       static_cast<size_t>(scale_cols);
    const int units = k / nvfp4_block_elems;  // one uint4 == 16 E4M3 weights

    const int rows_here = ((m - row_base) < kRows) ? (m - row_base) : kRows;
    const __nv_bfloat16 *x_row_ptr[kRows];
#pragma unroll
    for (int b = 0; b < kRows; ++b) {
        const int seq = row_base + ((b < rows_here) ? b : (rows_here - 1));
        x_row_ptr[b] = x + static_cast<size_t>(x_first + seq) *
                               static_cast<size_t>(k);
    }

    float acc[kRows];
#pragma unroll
    for (int b = 0; b < kRows; ++b) {
        acc[b] = 0.0f;
    }
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        const int column = unit * nvfp4_block_elems;
        const uint32_t scale_bits =
            __bfloat16_as_ushort(scale_row_ptr[column / fp8_scale_tile]);
        const float scale = __uint_as_float(scale_bits << 16);
#pragma unroll
        for (int b = 0; b < kRows; ++b) {
            const uint4 xa =
                *reinterpret_cast<const uint4 *>(x_row_ptr[b] + column);
            const uint4 xb =
                *reinterpret_cast<const uint4 *>(x_row_ptr[b] + column + 8);
            const float partial =
                dot_e4m3_4(packed.x, xa.x, xa.y, e4m3) +
                dot_e4m3_4(packed.y, xa.z, xa.w, e4m3) +
                dot_e4m3_4(packed.z, xb.x, xb.y, e4m3) +
                dot_e4m3_4(packed.w, xb.z, xb.w, e4m3);
            acc[b] = fmaf(partial, scale, acc[b]);
        }
    }

#pragma unroll
    for (int b = 0; b < kRows; ++b) {
        const float total = reduce_row_group(acc[b], slot.group_mask);
        if (slot.chunk_lane == 0 && row_base + b < m) {
            const int destination = y_rows[row_base + b];
            y[static_cast<size_t>(destination) * static_cast<size_t>(n) +
              slot.row] = __bfloat162float(__float2bfloat16(total));
        }
    }
}

template <int kRows>
__device__ __forceinline__ void gemv_fp8_blockwise_grouped_rows_body(
    const GemvFp8BlockGroupRows &group,
    const __nv_bfloat16 *__restrict__ x,
    float *__restrict__ y,
    const float *__restrict__ e4m3,
    int n, int k) {
    const int row_blocks = (n + gemv_rows_per_block - 1) / gemv_rows_per_block;
    const int stride = static_cast<int>(gridDim.x);
    for (int base = 0; base < group.m; base += kRows) {
        for (int block = static_cast<int>(blockIdx.x); block < row_blocks;
             block += stride) {
            gemv_fp8_blockwise_rows_block_rows_at<gemv_warps_per_block, kRows>(
                group.w_codes, group.w_scales, x, group.x_first, group.y_rows,
                base, group.m, e4m3, y, n, k, block);
        }
    }
}

// One launch for `group_count` experts' E4M3-blockwise down products over
// every row routed to each, writing the bf16-rounded word widened to f32.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_fp8_blockwise_grouped_rows(
    const GemvFp8BlockGroupRows *__restrict__ groups,
    const __nv_bfloat16 *__restrict__ x,
    float *__restrict__ y,
    int n, int k) {
    __shared__ DecodeTables tables;
    fill_decode_tables(&tables);
    __syncthreads();
    const GemvFp8BlockGroupRows group = groups[static_cast<int>(blockIdx.y)];
    if (group.m <= 1) {
        gemv_fp8_blockwise_grouped_rows_body<1>(
            group, x, y, tables.e4m3, n, k);
    } else if (group.m <= 2) {
        gemv_fp8_blockwise_grouped_rows_body<2>(
            group, x, y, tables.e4m3, n, k);
    } else {
        gemv_fp8_blockwise_grouped_rows_body<gemv_group_rows_tile>(
            group, x, y, tables.e4m3, n, k);
    }
}

// One block, one thread per router slot: resolves the draft MoE module's
// selected E4M3-blockwise experts into the two grouped GEMV record tables
// above.
//
// `indices` is the router's top-k (`moe_indices`); `expert_ptrs` is the
// module's own table of six device pointers per expert id (gate codes, gate
// scales, up codes, up scales, down codes, down scales), built once when the
// module is bound because those weights never move. The module holds every
// expert, so nothing can miss and there is no status word or host readback
// behind this kernel.
//
// Every record carries `m = 1` - one token a router slot. The pair record
// reads activation row 0 of `x` (`x_rows[i] = 0`) and writes act row `i`; the
// down record reads act row `i` (`x_first = i`) and writes destination row `i`
// in the `.slot` combine layout, or the expert id in `.expert`.
extern "C" __global__ void __launch_bounds__(32)
gemv_fp8_blockwise_route_resolve(
    const uint32_t *__restrict__ indices,
    const unsigned long long *__restrict__ expert_ptrs,
    int *__restrict__ x_rows,
    int *__restrict__ dest_rows,
    GemvFp8BlockGroupPairRows *__restrict__ pairs,
    GemvFp8BlockGroupRows *__restrict__ groups,
    int top_k, int expert_layout) {
    const int i = static_cast<int>(threadIdx.x);
    if (i >= top_k) {
        return;
    }
    const uint32_t id = indices[i];
    const unsigned long long *entry =
        expert_ptrs + static_cast<size_t>(id) * 6;
    x_rows[i] = 0;
    dest_rows[i] = (expert_layout != 0) ? static_cast<int>(id) : i;
    pairs[i].w_codes_gate = reinterpret_cast<const uint8_t *>(entry[0]);
    pairs[i].w_scales_gate = reinterpret_cast<const __nv_bfloat16 *>(entry[1]);
    pairs[i].w_codes_up = reinterpret_cast<const uint8_t *>(entry[2]);
    pairs[i].w_scales_up = reinterpret_cast<const __nv_bfloat16 *>(entry[3]);
    pairs[i].x_rows = x_rows + i;
    pairs[i].act_first = i;
    pairs[i].m = 1;
    groups[i].w_codes = reinterpret_cast<const uint8_t *>(entry[4]);
    groups[i].w_scales = reinterpret_cast<const __nv_bfloat16 *>(entry[5]);
    groups[i].y_rows = dest_rows + i;
    groups[i].x_first = i;
    groups[i].m = 1;
    groups[i].pad = 0;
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
//
// `kWarps` is the block's warp count, so it fixes the block's row coverage:
// a row is computed by eight lanes whose k-strided accumulator never leaves
// the row, and `row_slot_at` only decides which block a row belongs to, so a
// narrower block is a pure grid change with byte-identical output.
template <typename Out, int kWarps>
__device__ __forceinline__ void gemv_bf16_block(
    const __nv_bfloat16 *__restrict__ w,
    const __nv_bfloat16 *__restrict__ x,
    Out *__restrict__ y,
    int n, int k) {
    const RowSlot slot = row_slot(kWarps * gemv_rows_per_warp);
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
    gemv_bf16_block<__nv_bfloat16, gemv_warps_per_block>(w, x, y, n, k);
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
    gemv_bf16_block<__nv_bfloat16, gemv_warps_per_block>(
        w,
        x + static_cast<size_t>(source) * static_cast<size_t>(k),
        y + destination, n, k);
}

// The **split** decode grid of `gemv_bf16_rows`: the same product with
// `gemv_split_warps` warps per block, i.e. eight output rows a block instead
// of thirty-two.
//
// The GDN block's `in_proj_a` and `in_proj_b` are one 96-row launch
// (`combineBf16Rows`), which the full-width grid puts on three blocks of a
// 36-SM card; the split puts the same 96 rows on twelve. Every product word
// is the full-width launch's (`the split bf16 rows grid is bit-identical to
// the full-width grid`, gemv.zig): the eight lanes that share a row and their
// ascending k order are untouched, and `row_slot_at` only says which block a
// row lands in.
extern "C" __global__ void __launch_bounds__(gemv_split_threads)
gemv_bf16_rows_split(const __nv_bfloat16 *__restrict__ w,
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
    gemv_bf16_block<__nv_bfloat16, gemv_split_warps>(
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
    gemv_bf16_block<float, gemv_warps_per_block>(
        w,
        x + static_cast<size_t>(source) * static_cast<size_t>(k),
        y + destination, n, k);
}

// ---------------------------------------------------------------------------
// The **token-tiled** forms: one weight fetch per token pass, not per token.
//
// The row-batched kernels above give each activation row its own `blockIdx.y`,
// so the weight row set is streamed again for every token: a 448-token chunk
// read 1,574.9 GB of dense weights for 3.515 GB of distinct ones, and 594.5 GB
// of expert slabs for 25.9 GB (stage 52). The tiled form puts the **weight rows
// on the grid and the token in the inner loop**, with one f32 accumulator per
// token per lane, so a decoded weight is used `gemv_tile_tokens` times.
//
// Bit-identity is structural, not hoped for. Lane `l` of a row's eight-lane
// group still accumulates unit `u` for `u = l, l + 8, l + 16, ...` in ascending
// order into the same f32 accumulator, each unit's eight-term product is still
// the same eight `fmaf` calls from zero ("dot_bf16_8_widened"/
// "dot_decoded_8" are those calls on pre-widened operands), and
// `reduce_row_group` still folds the eight partials in the same butterfly. Only
// *when* a token's term is added changes - it is interleaved with the other
// tokens' - never its position inside its own sum, so every output word is the
// row-batched kernel's word (`the token-tiled gemv is bit-identical to the
// row-batched one`).
//
// Grid: `x` is the token pass and `y` the block of weight rows. That order is
// what makes the pass loop free: consecutive blocks cover one row tile, so the
// tile is fetched once from DRAM and served to the rest of the passes from L2.
// ---------------------------------------------------------------------------

// Element offset of the activation row each token of this pass reads, gathered
// once per block so the inner loop holds no per-token pointer. A pass may
// overhang the caller's row count; the unused slots read the last row and write
// nothing, which is `gemv_nvfp4_rows`'s convention for a partial batch.
__device__ __forceinline__ void fill_token_offsets(
    int *offsets, const int *x_rows, int token_base, int m, int k) {
    if (static_cast<int>(threadIdx.x) < gemv_tile_tokens) {
        int token = token_base + static_cast<int>(threadIdx.x);
        if (token >= m) {
            token = m - 1;
        }
        const int row = (x_rows != nullptr) ? x_rows[token] : token;
        offsets[threadIdx.x] = row * k;
    }
}

// Body of both BF16 tiled entry points: the two differ only in the output dtype
// and in whether a vocabulary offset is added, exactly as `gemv_bf16_rows` and
// `gemv_bf16_rows_f32` do.
template <typename Out>
__device__ __forceinline__ void gemv_bf16_rows_tiled_block(
    const __nv_bfloat16 *__restrict__ w,
    const __nv_bfloat16 *__restrict__ x,
    Out *__restrict__ y,
    int n, int k, int m,
    const int *offsets,
    const int *__restrict__ y_rows,
    int y_row_stride, int y_first) {
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.y),
                                     gemv_rows_per_block);
    if (slot.row >= n) {
        return;
    }

    const __nv_bfloat16 *w_row =
        w + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
    const int units = k / 8;  // one uint4 == 8 BF16 weights
    float acc[gemv_tile_tokens];
#pragma unroll
    for (int t = 0; t < gemv_tile_tokens; ++t) {
        acc[t] = 0.0f;
    }

    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 packed =
            *reinterpret_cast<const uint4 *>(w_row + unit * 8);
        float weight[8];
        widen_bf16_8(packed, weight);
#pragma unroll
        for (int t = 0; t < gemv_tile_tokens; ++t) {
            const uint4 values = *reinterpret_cast<const uint4 *>(
                x + offsets[t] + unit * 8);
            acc[t] += dot_bf16_8_widened(weight, values);
        }
    }

    const int token0 = static_cast<int>(blockIdx.x) * gemv_tile_tokens;
#pragma unroll
    for (int t = 0; t < gemv_tile_tokens; ++t) {
        const float total = reduce_row_group(acc[t], slot.group_mask);
        const int token = token0 + t;
        if (slot.chunk_lane == 0 && token < m) {
            const size_t destination = (y_rows != nullptr)
                                           ? static_cast<size_t>(y_rows[token]) *
                                                 static_cast<size_t>(n)
                                           : static_cast<size_t>(token) *
                                                     static_cast<size_t>(y_row_stride) +
                                                 static_cast<size_t>(y_first);
            store_bf16_row(y + destination, slot.row, total);
        }
    }
}

// The token-tiled BF16 form of `gemv_bf16_rows`: same arguments, same output
// words, `ceil(m / gemv_tile_tokens)` passes of `gemv_tile_tokens` rows.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_bf16_rows_tiled(const __nv_bfloat16 *__restrict__ w,
                     const __nv_bfloat16 *__restrict__ x,
                     __nv_bfloat16 *__restrict__ y,
                     int n, int k, int m,
                     const int *__restrict__ x_rows,
                     const int *__restrict__ y_rows,
                     int y_row_stride) {
    __shared__ int offsets[gemv_tile_tokens];
    fill_token_offsets(offsets, x_rows,
                       static_cast<int>(blockIdx.x) * gemv_tile_tokens, m, k);
    __syncthreads();
    gemv_bf16_rows_tiled_block(w, x, y, n, k, m, offsets, y_rows, y_row_stride,
                               0);
}

// The same tiling for the head's f32 product.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_bf16_rows_tiled_f32(const __nv_bfloat16 *__restrict__ w,
                         const __nv_bfloat16 *__restrict__ x,
                         float *__restrict__ y,
                         int n, int k, int m,
                         const int *__restrict__ x_rows,
                         const int *__restrict__ y_rows,
                         int y_row_stride, int y_first) {
    __shared__ int offsets[gemv_tile_tokens];
    fill_token_offsets(offsets, x_rows,
                       static_cast<int>(blockIdx.x) * gemv_tile_tokens, m, k);
    __syncthreads();
    gemv_bf16_rows_tiled_block(w, x, y, n, k, m, offsets, y_rows, y_row_stride,
                               y_first);
}

// ---------------------------------------------------------------------------
// The **w8a16** forms: E4M3 weights with one FP32 scale per output row.
//
// This is the dense path's dtype, and it is not one the checkpoint chose - the
// checkpoint ships the dense half of the model at BF16 (`hf_quant_config.json`
// excludes it) and `weights/dense_fp8.zig` converts a 301-tensor whitelist to
// E4M3 at load, one tensor at a time, one row scale each. These kernels are the
// consumer those bytes did not have: the read halves (1 byte per weight instead
// of 2) and the scale stays a per-row constant, so the arithmetic is the same
// product in the same eight-lane order as `gemv_bf16_block`.
//
// **Activations stay BF16.** No FP8 activation path exists here and none should:
// W4A4/W8A8 activation quantisation is a quality trade this campaign has not
// approved, and decode is bandwidth bound, so the activation dtype buys nothing
// on the axis that matters.
//
// **Where the scale is applied.** `acc = fmaf(partial, scale, acc)` per unit, as
// `gemv_nvfp4_rows` applies its per-block `w_scale_2`, rather than once on the
// reduced total. Hoisting it past the k-loop would save one FFMA per 16 elements
// and cost nothing numerically (the scale is constant along the row), but then
// the accumulate would no longer be the shape the NVFP4 path uses and the two
// kernels' rounding would differ for no measured gain.
//
// The E4M3 codes are decoded through `DecodeTables`' 256-entry table, i.e. the
// same table and the same four-lookup `dot_e4m3_4` the MTP/blockwise path uses,
// so an E4M3 code means one value everywhere in this file.

// Body of every entry point below: `Out` is BF16 or FP32 (the head's logits),
// and `store_bf16_row` makes the two write the same word.
template <typename Out>
__device__ __forceinline__ void gemv_fp8_block(
    const uint8_t *__restrict__ w,
    const float *__restrict__ w_scale,
    const __nv_bfloat16 *__restrict__ x,
    Out *__restrict__ y,
    int n, int k,
    const DecodeTables &tables) {
    const RowSlot slot = row_slot(gemv_rows_per_block);
    if (slot.row >= n) {
        return;
    }

    const uint8_t *w_row =
        w + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
    const float scale = w_scale[slot.row];
    const int units = k / 16;  // one uint4 == 16 E4M3 weights
    float acc = 0.0f;
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        const __nv_bfloat16 *column = x + unit * 16;
        const uint4 xa = *reinterpret_cast<const uint4 *>(column);
        const uint4 xb = *reinterpret_cast<const uint4 *>(column + 8);
        const float partial = dot_e4m3_4(packed.x, xa.x, xa.y, tables.e4m3) +
                              dot_e4m3_4(packed.y, xa.z, xa.w, tables.e4m3) +
                              dot_e4m3_4(packed.z, xb.x, xb.y, tables.e4m3) +
                              dot_e4m3_4(packed.w, xb.z, xb.w, tables.e4m3);
        acc = fmaf(partial, scale, acc);
    }

    const float total = reduce_row_group(acc, slot.group_mask);
    if (slot.chunk_lane == 0) {
        store_bf16_row(y, slot.row, total);
    }
}

// The **row-batched** w8a16 form: `m` BF16 activation rows through one E4M3
// weight matrix in one launch, each row's product written where the caller says.
//
// Same arguments and same conventions as `gemv_bf16_rows` - `batch` on
// `blockIdx.y`, `x_rows[batch]` for a gathered activation row, `y_rows[batch] *
// n` or `batch * y_row_stride` **elements** for the destination - because the
// dense path issues both from one place and a caller should not have to know
// which dtype a whitelisted tensor ended up in.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_fp8_rows(const uint8_t *__restrict__ w,
              const float *__restrict__ w_scale,
              const __nv_bfloat16 *__restrict__ x,
              __nv_bfloat16 *__restrict__ y,
              int n, int k, int m,
              const int *__restrict__ x_rows,
              const int *__restrict__ y_rows,
              int y_row_stride) {
    __shared__ DecodeTables tables;
    fill_decode_tables(&tables);
    __syncthreads();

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
    gemv_fp8_block(
        w, w_scale,
        x + static_cast<size_t>(source) * static_cast<size_t>(k),
        y + destination, n, k, tables);
}

// The head's f32 form: the same product, rounded to BF16 and widened where it
// is written, exactly as `gemv_bf16_rows_f32` does, so a quantised `lm_head`
// produces the same output words its BF16 spelling would.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_fp8_rows_f32(const uint8_t *__restrict__ w,
                  const float *__restrict__ w_scale,
                  const __nv_bfloat16 *__restrict__ x,
                  float *__restrict__ y,
                  int n, int k, int m,
                  const int *__restrict__ x_rows,
                  const int *__restrict__ y_rows,
                  int y_row_stride, int y_first) {
    __shared__ DecodeTables tables;
    fill_decode_tables(&tables);
    __syncthreads();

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
    gemv_fp8_block(
        w, w_scale,
        x + static_cast<size_t>(source) * static_cast<size_t>(k),
        y + destination, n, k, tables);
}

// Body of both token-tiled w8a16 entry points: the weight row set on the grid
// and the token in the inner loop, so one decoded E4M3 weight serves
// `gemv_tile_tokens` products instead of one.
//
// Every output word is `gemv_fp8_block`'s: the same eight lanes per row, the
// same ascending unit order into the same f32 accumulator, the same four
// `dot_e4m3_4` calls from zero per unit, the same `fmaf(partial, scale, acc)`
// and the same `reduce_row_group` butterfly. Only *when* a token's term is added
// changes.
template <typename Out>
__device__ __forceinline__ void gemv_fp8_rows_tiled_block(
    const uint8_t *__restrict__ w,
    const float *__restrict__ w_scale,
    const __nv_bfloat16 *__restrict__ x,
    Out *__restrict__ y,
    int n, int k, int m,
    const int *offsets,
    const int *__restrict__ y_rows,
    int y_row_stride, int y_first,
    const DecodeTables &tables) {
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.y),
                                     gemv_rows_per_block);
    if (slot.row >= n) {
        return;
    }

    const uint8_t *w_row =
        w + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
    const float scale = w_scale[slot.row];
    const int units = k / 16;  // one uint4 == 16 E4M3 weights
    float acc[gemv_tile_tokens];
#pragma unroll
    for (int t = 0; t < gemv_tile_tokens; ++t) {
        acc[t] = 0.0f;
    }

    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        float weight[16];
        decode_e4m3_16(packed, tables.e4m3, weight);
#pragma unroll
        for (int t = 0; t < gemv_tile_tokens; ++t) {
            const uint4 xa =
                *reinterpret_cast<const uint4 *>(x + offsets[t] + unit * 16);
            const uint4 xb =
                *reinterpret_cast<const uint4 *>(x + offsets[t] + unit * 16 + 8);
            const float partial =
                dot_decoded_e4m3_4(weight, xa.x, xa.y) +
                dot_decoded_e4m3_4(weight + 4, xa.z, xa.w) +
                dot_decoded_e4m3_4(weight + 8, xb.x, xb.y) +
                dot_decoded_e4m3_4(weight + 12, xb.z, xb.w);
            acc[t] = fmaf(partial, scale, acc[t]);
        }
    }

    const int token0 = static_cast<int>(blockIdx.x) * gemv_tile_tokens;
#pragma unroll
    for (int t = 0; t < gemv_tile_tokens; ++t) {
        const float total = reduce_row_group(acc[t], slot.group_mask);
        const int token = token0 + t;
        if (slot.chunk_lane == 0 && token < m) {
            const size_t destination = (y_rows != nullptr)
                                           ? static_cast<size_t>(y_rows[token]) *
                                                 static_cast<size_t>(n)
                                           : static_cast<size_t>(token) *
                                                     static_cast<size_t>(y_row_stride) +
                                                 static_cast<size_t>(y_first);
            store_bf16_row(y + destination, slot.row, total);
        }
    }
}

// The prefill form: `ceil(m / gemv_tile_tokens)` passes over `gemv_tile_tokens`
// activated rows each, the weight fetch amortised over the tile.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_fp8_rows_tiled(const uint8_t *__restrict__ w,
                    const float *__restrict__ w_scale,
                    const __nv_bfloat16 *__restrict__ x,
                    __nv_bfloat16 *__restrict__ y,
                    int n, int k, int m,
                    const int *__restrict__ x_rows,
                    const int *__restrict__ y_rows,
                    int y_row_stride) {
    __shared__ DecodeTables tables;
    __shared__ int offsets[gemv_tile_tokens];

    fill_decode_tables(&tables);
    fill_token_offsets(offsets, x_rows,
                       static_cast<int>(blockIdx.x) * gemv_tile_tokens, m, k);
    __syncthreads();
    gemv_fp8_rows_tiled_block(w, w_scale, x, y, n, k, m, offsets, y_rows,
                              y_row_stride, 0, tables);
}

// The same tiling for the head's f32 product.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_fp8_rows_tiled_f32(const uint8_t *__restrict__ w,
                        const float *__restrict__ w_scale,
                        const __nv_bfloat16 *__restrict__ x,
                        float *__restrict__ y,
                        int n, int k, int m,
                        const int *__restrict__ x_rows,
                        const int *__restrict__ y_rows,
                        int y_row_stride, int y_first) {
    __shared__ DecodeTables tables;
    __shared__ int offsets[gemv_tile_tokens];

    fill_decode_tables(&tables);
    fill_token_offsets(offsets, x_rows,
                       static_cast<int>(blockIdx.x) * gemv_tile_tokens, m, k);
    __syncthreads();
    gemv_fp8_rows_tiled_block(w, w_scale, x, y, n, k, m, offsets, y_rows,
                              y_row_stride, y_first, tables);
}

// ---------------------------------------------------------------------------
// The **dequantising HMMA** form of the w8a16 prefill family (I-133).
//
// The FFMA forms above decode a 16-E4M3 unit and multiply it into one output per
// eight-lane group: at the GDN `in_proj_qkv` shape (n = 10240, k = 2560) that is
// **3.71 TFLOP/s = 8.1 % of the FP8 peak from 3 blocks/SM**, because every
// product is a scalar FMA on the FFMA pipe. `moe_grouped_dequant_hmma` (I-123)
// is the route that already works on this tree: keep the weight bytes exactly as
// the checkpoint ships them and **dequantise them into shared memory**, then run
// the tensor-core MMA against a tile of activation rows instead of doing the
// products one output at a time.
//
// **The conversion is exact, and that is why this is the w8a16 family's route
// rather than a dtype trade.** An E4M3 value carries four significant bits and
// BF16 carries eight, so every E4M3 code *is* a BF16 value to the bit: the
// shared tile holds the checkpoint's own weight, not a rounded copy of it. The
// activation is already BF16 - it is this family's operand - so neither MMA
// operand is rounded and the only residual against the FFMA form is
// accumulation order.
//
// The per-row scale stays on the product: it is applied once to the f32
// accumulator in the epilogue (`acc * w_scale[row]`) instead of once per
// 16-element unit. That is one rounding of the scale product instead of `k/16`
// of them, so it is a tighter rounding of the same sum, not a wider one.
//
// **Tile.** 64 output rows (the weight side) x 64 activation rows (the token
// side), four warps, one warp per 16-row strip of the output tile - the shape
// `gemm.cu` and `moe.cu` measured at 84.5 % of the bf16 peak on this hardware.
// The weight tile is staged as **the FP8 bytes the checkpoint ships** and decoded
// to BF16 through a 256-entry shared table at fragment-build time, so no decoded
// weight tile is ever written to global memory and no staging buffer is needed.
// ---------------------------------------------------------------------------

// MMA shapes. Properties of the ISA, not tuning knobs.
static constexpr int hmma_m = 16;
static constexpr int hmma_n = 8;
static constexpr int hmma_k = 16;

// Block tiling: a 64x64 output tile, 64 activation rows per block.
static constexpr int fp8_hmma_rows = 64;      // output rows (weight rows)
static constexpr int fp8_hmma_tokens = 64;    // activation rows (tokens)
static constexpr int fp8_hmma_warp_threads = 32;
static constexpr int fp8_hmma_warps = fp8_hmma_tokens / hmma_m;
static constexpr int fp8_hmma_threads = fp8_hmma_warps * fp8_hmma_warp_threads;
static constexpr int fp8_hmma_n_tiles = fp8_hmma_rows / hmma_n;

// Contraction depth one stage covers, and the shared row strides: a BF16
// activation row is padded from 32 to 40 elements (80 B) and an E4M3 weight row
// from 32 to 48 bytes, so a 16 B `cp.async` stays aligned and the per-lane
// fragment reads land on distinct banks.
static constexpr int fp8_hmma_stage_k = 32;
static constexpr int fp8_hmma_a_row = fp8_hmma_stage_k + 8;
static constexpr int fp8_hmma_b_row = fp8_hmma_stage_k + 16;

// Pipeline depth: the copy for stage i+2 runs while stage i is consumed.
static constexpr int fp8_hmma_stages = 3;

// 16 B chunks one stage copy moves: two per thread for the activation slab, one
// for the weight slab.
static constexpr int fp8_hmma_a_row_chunks = fp8_hmma_stage_k * 2 / 16;
static constexpr int fp8_hmma_b_row_chunks = fp8_hmma_stage_k / 16;
static constexpr int fp8_hmma_a_chunks =
    fp8_hmma_tokens * fp8_hmma_a_row_chunks;
static constexpr int fp8_hmma_b_chunks = fp8_hmma_rows * fp8_hmma_b_row_chunks;

static_assert(fp8_hmma_tokens % hmma_m == 0, "one warp per 16 activation rows");
static_assert(fp8_hmma_rows % hmma_n == 0, "the output tile is 8-row tiles");
static_assert(fp8_hmma_stage_k % hmma_k == 0, "whole MMA steps per stage");
static_assert(fp8_hmma_a_row % 8 == 0, "16 B alignment of a bf16 row");
static_assert(fp8_hmma_b_row % 16 == 0, "16 B alignment of an e4m3 row");
static_assert(fp8_hmma_a_chunks == 2 * fp8_hmma_threads,
              "two 16 B activation chunks per thread per stage");
static_assert(fp8_hmma_b_chunks == fp8_hmma_threads,
              "one 16 B weight chunk per thread per stage");
static_assert(fp8_hmma_stages >= 3,
              "a two-stage pipeline would not overlap copy and MMA");

// cp.async (the protocol `gemm.cu` and `moe.cu` use).
__device__ __forceinline__ void hmma_cp_async16_pred(void *smem, const void *gmem,
                                                    bool live) {
    const uint32_t address =
        static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const int bytes = live ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(address),
                 "l"(gmem), "r"(bytes));
}

__device__ __forceinline__ void hmma_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}

template <int pending>
__device__ __forceinline__ void hmma_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(pending));
}

// `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`: bf16 x bf16 with an
// f32 accumulator, the same instruction `moe.cu` runs the shared expert on.
__device__ __forceinline__ void hmma_bf16(float d[4], const uint32_t a[4],
                                         uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(d[0]),
          "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

// Two adjacent BF16 activations as one fragment word, low half first.
__device__ __forceinline__ uint32_t hmma_bf16_pair(const __nv_bfloat16 *row,
                                                  int k) {
    const uint32_t low = __bfloat16_as_ushort(row[k]);
    const uint32_t high = __bfloat16_as_ushort(row[k + 1]);
    return low | (high << 16);
}

// Two adjacent E4M3 weights as one BF16 fragment word. The table is the whole
// dequantisation: `e4m3_bf16[code]` is the checkpoint's weight, exactly.
__device__ __forceinline__ uint32_t hmma_e4m3_pair(const uint8_t *row, int k,
                                                   const __nv_bfloat16 *table) {
    const uint32_t low = __bfloat16_as_ushort(table[row[k]]);
    const uint32_t high = __bfloat16_as_ushort(table[row[k + 1]]);
    return low | (high << 16);
}

/// Copies `fp8_hmma_tokens` activation rows' 32-element slice into one stage.
__device__ __forceinline__ void hmma_copy_activation(
    __nv_bfloat16 *tile, const __nv_bfloat16 *x, const int *rows, int rows_live,
    int column_base, int k) {
    for (int index = 0; index < 2; ++index) {
        const int chunk = static_cast<int>(threadIdx.x) + index * fp8_hmma_threads;
        const int row = chunk / fp8_hmma_a_row_chunks;
        const int element = (chunk % fp8_hmma_a_row_chunks) * 8;
        const int64_t offset = static_cast<int64_t>(rows[row]) * k + column_base + element;
        hmma_cp_async16_pred(tile + row * fp8_hmma_a_row + element, x + offset,
                             row < rows_live);
    }
}

/// Copies `fp8_hmma_rows` weight rows' 32-byte slice into one stage, as the FP8
/// bytes the checkpoint ships. A row past `n` is zero-filled rather than read.
__device__ __forceinline__ void hmma_copy_weights(
    uint8_t *tile, const uint8_t *w, int row_base, int n, int column_base,
    int k) {
    const int chunk = static_cast<int>(threadIdx.x);
    const int row = chunk / fp8_hmma_b_row_chunks;
    const int element = (chunk % fp8_hmma_b_row_chunks) * 16;
    const int output_row = row_base + row;
    const int live_row = output_row < n ? output_row : n - 1;
    const int64_t offset = static_cast<int64_t>(live_row) * k + column_base + element;
    hmma_cp_async16_pred(tile + row * fp8_hmma_b_row + element, w + offset,
                         output_row < n);
}

/// One 64x64 tile of the dequantising HMMA: `fp8_hmma_tokens` activation rows
/// against `fp8_hmma_rows` output rows, every output word `gemv_fp8_rows_tiled`'s
/// (f32 accumulation of the same products, rounded to BF16 once) up to the order
/// the accumulation happens in.
__device__ __forceinline__ void gemv_fp8_rows_hmma_tile(
    const uint8_t *__restrict__ w,
    const float *__restrict__ w_scale,
    const __nv_bfloat16 *__restrict__ x,
    __nv_bfloat16 *__restrict__ y,
    int n, int k, int m,
    const int *x_rows,
    const int *__restrict__ y_rows,
    int y_row_stride) {
    __shared__ __nv_bfloat16 a_stage[fp8_hmma_stages][fp8_hmma_tokens * fp8_hmma_a_row];
    __shared__ uint8_t b_stage[fp8_hmma_stages][fp8_hmma_rows * fp8_hmma_b_row];
    __shared__ __nv_bfloat16 e4m3_bf16[e4m3_table_entries];
    __shared__ int a_rows[fp8_hmma_tokens];

    const int lane = static_cast<int>(threadIdx.x) % fp8_hmma_warp_threads;
    const int warp = static_cast<int>(threadIdx.x) / fp8_hmma_warp_threads;
    const int group = lane / 4;
    const int quad = lane % 4;
    const int k_steps = k / fp8_hmma_stage_k;
    const int m0 = static_cast<int>(blockIdx.y) * fp8_hmma_tokens;
    const int n0 = static_cast<int>(blockIdx.x) * fp8_hmma_rows;
    const int rows_live = m - m0 < fp8_hmma_tokens ? m - m0 : fp8_hmma_tokens;

    // The dequantisation table: E4M3 -> float -> BF16 is exact, because every
    // E4M3 value has four significant bits and BF16 has eight.
    const int thread = static_cast<int>(threadIdx.x);
    for (int code = thread; code < e4m3_table_entries;
         code += fp8_hmma_threads) {
        const __half decoded = __nv_cvt_fp8_to_halfraw(
            static_cast<__nv_fp8_storage_t>(code), __NV_E4M3);
        e4m3_bf16[code] = __float2bfloat16(__half2float(decoded));
    }
    if (thread < fp8_hmma_tokens) {
        int token = m0 + thread;
        if (token >= m) {
            token = m - 1;
        }
        a_rows[thread] = (x_rows != nullptr) ? x_rows[token] : token;
    }
    __syncthreads();

    for (int stage = 0; stage < fp8_hmma_stages - 1; ++stage) {
        if (stage < k_steps) {
            hmma_copy_activation(&a_stage[stage][0], x, a_rows, rows_live,
                                 stage * fp8_hmma_stage_k, k);
            hmma_copy_weights(&b_stage[stage][0], w, n0, n,
                              stage * fp8_hmma_stage_k, k);
        }
        hmma_cp_async_commit();
    }

    float acc[fp8_hmma_n_tiles][4];
    for (int n_tile = 0; n_tile < fp8_hmma_n_tiles; ++n_tile) {
        for (int value = 0; value < 4; ++value) {
            acc[n_tile][value] = 0.0f;
        }
    }

    const int row_low = warp * hmma_m + group;
    const int row_high = row_low + 8;
    for (int k_step = 0; k_step < k_steps; ++k_step) {
        hmma_cp_async_wait<fp8_hmma_stages - 2>();
        __syncthreads();
        const int prefetch = k_step + fp8_hmma_stages - 1;
        if (prefetch < k_steps) {
            hmma_copy_activation(&a_stage[prefetch % fp8_hmma_stages][0], x, a_rows,
                                 rows_live, prefetch * fp8_hmma_stage_k, k);
            hmma_copy_weights(&b_stage[prefetch % fp8_hmma_stages][0], w, n0, n,
                              prefetch * fp8_hmma_stage_k, k);
        }
        hmma_cp_async_commit();

        const __nv_bfloat16 *a_tile = &a_stage[k_step % fp8_hmma_stages][0];
        const uint8_t *b_tile = &b_stage[k_step % fp8_hmma_stages][0];
        const __nv_bfloat16 *a_low = a_tile + row_low * fp8_hmma_a_row;
        const __nv_bfloat16 *a_high = a_tile + row_high * fp8_hmma_a_row;
        for (int half = 0; half < fp8_hmma_stage_k / hmma_k; ++half) {
            const int k_low = half * hmma_k + 2 * quad;
            const uint32_t a_words[4] = {
                hmma_bf16_pair(a_low, k_low),
                hmma_bf16_pair(a_high, k_low),
                hmma_bf16_pair(a_low, k_low + 8),
                hmma_bf16_pair(a_high, k_low + 8),
            };
            for (int n_tile = 0; n_tile < fp8_hmma_n_tiles; ++n_tile) {
                const uint8_t *b_row =
                    b_tile + (n_tile * hmma_n + group) * fp8_hmma_b_row;
                hmma_bf16(acc[n_tile], a_words,
                          hmma_e4m3_pair(b_row, k_low, e4m3_bf16),
                          hmma_e4m3_pair(b_row, k_low + 8, e4m3_bf16));
            }
        }
    }

    // The epilogue: `acc * w_scale[row]` in f32, rounded to BF16 once - the same
    // one rounding the FFMA form's `store_bf16_row` makes of its own total.
    const int m_low = m0 + row_low;
    const int m_high = m0 + row_high;
    const int column = n0 + 2 * quad;
    const int token_low = m_low < m ? m_low : m - 1;
    const int token_high = m_high < m ? m_high : m - 1;
    const size_t destination_low =
        (y_rows != nullptr) ? static_cast<size_t>(y_rows[token_low]) * static_cast<size_t>(n)
                            : static_cast<size_t>(token_low) * static_cast<size_t>(y_row_stride);
    const size_t destination_high =
        (y_rows != nullptr) ? static_cast<size_t>(y_rows[token_high]) * static_cast<size_t>(n)
                            : static_cast<size_t>(token_high) * static_cast<size_t>(y_row_stride);
    for (int n_tile = 0; n_tile < fp8_hmma_n_tiles; ++n_tile) {
        const int row = column + n_tile * hmma_n;
        if (row + 1 >= n) {
            // `n` is a multiple of 8, so the tile's last row pair is whole or
            // absent: a pair that does not fit writes neither word.
            continue;
        }
        const float scale_low = w_scale[row];
        const float scale_high = w_scale[row + 1];
        if (m_low < m) {
            __nv_bfloat16 *destination = y + destination_low + row;
            destination[0] = __float2bfloat16(acc[n_tile][0] * scale_low);
            destination[1] = __float2bfloat16(acc[n_tile][1] * scale_high);
        }
        if (m_high < m) {
            __nv_bfloat16 *destination = y + destination_high + row;
            destination[0] = __float2bfloat16(acc[n_tile][2] * scale_low);
            destination[1] = __float2bfloat16(acc[n_tile][3] * scale_high);
        }
    }
}

// The prefill form over a whole matrix: `ceil(m / 64)` token tiles by
// `ceil(n / 64)` output tiles, four warps each.
extern "C" __global__ void __launch_bounds__(fp8_hmma_threads)
gemv_fp8_rows_hmma(const uint8_t *__restrict__ w,
                   const float *__restrict__ w_scale,
                   const __nv_bfloat16 *__restrict__ x,
                   __nv_bfloat16 *__restrict__ y,
                   int n, int k, int m,
                   const int *__restrict__ x_rows,
                   const int *__restrict__ y_rows,
                   int y_row_stride) {
    gemv_fp8_rows_hmma_tile(w, w_scale, x, y, n, k, m, x_rows, y_rows,
                            y_row_stride);
}

// ---------------------------------------------------------------------------
// The **f32-activation** form of that tile.
//
// The obstacle is the operand, not the shape: one BF16 round of an f32
// activation costs 1.38e-3 relative (design 7c), which is the number that failed
// I-123's routed-exactness gate. So the activation is decomposed into two BF16
// terms as it is staged - `hi = round_bf16(x)`, `lo = round_bf16(x - hi)` - and
// the contraction runs twice, accumulating both into the one f32 accumulator.
// What survives the split is `x - hi - lo` at ~2^-17 of `x`, i.e. f32 enough for
// every gate this tree has, at two passes of tensor-core work instead of one.
//
// The weight operand is unchanged and still exact: `e4m3_bf16[code]` is the
// checkpoint's weight, E4M3 being a subset of BF16. The two passes re-read the
// weight tile (the shared stage holds one contraction depth at a time), which is
// 2x the weight bytes for a tile whose reuse is already 64 tokens wide.
static constexpr int fp8_hmma_f32x_terms = 2;

/// Stages one 32-element slice of `fp8_hmma_tokens` activation rows as term
/// `term` of the f32 activation: BF16 high part at 0, BF16 residual at 1.
__device__ __forceinline__ void hmma_copy_activation_f32(
    __nv_bfloat16 *tile, const float *x, const int *rows, int rows_live,
    int column_base, int k, int term) {
    for (int index = 0; index < 2; ++index) {
        const int chunk = static_cast<int>(threadIdx.x) + index * fp8_hmma_threads;
        const int row = chunk / fp8_hmma_a_row_chunks;
        const int element = (chunk % fp8_hmma_a_row_chunks) * 8;
        const int64_t offset = static_cast<int64_t>(rows[row]) * k + column_base + element;
        const bool live = row < rows_live;
        __nv_bfloat16 *destination = tile + row * fp8_hmma_a_row + element;
        for (int value = 0; value < 8; ++value) {
            const float source = live ? x[offset + value] : 0.0f;
            const __nv_bfloat16 high = __float2bfloat16(source);
            destination[value] =
                (term == 0) ? high
                            : __float2bfloat16(source - __bfloat162float(high));
        }
    }
}

/// One 64x64 tile of the f32-activation HMMA: `fp8_hmma_tokens` f32 activation
/// rows against `fp8_hmma_rows` output rows, `fp8_hmma_f32x_terms` passes deep,
/// each output word the FFMA tile's product up to accumulation order, written as
/// the f32 this family's consumer reads.
__device__ __forceinline__ void gemv_fp8_rows_hmma_f32x_tile(
    const uint8_t *__restrict__ w,
    const float *__restrict__ w_scale,
    const float *__restrict__ x,
    float *__restrict__ y,
    int n, int k, int m,
    const int *x_rows,
    const int *__restrict__ y_rows,
    int y_row_stride, int y_first) {
    __shared__ __nv_bfloat16 a_stage[fp8_hmma_stages][fp8_hmma_tokens * fp8_hmma_a_row];
    __shared__ uint8_t b_stage[fp8_hmma_stages][fp8_hmma_rows * fp8_hmma_b_row];
    __shared__ __nv_bfloat16 e4m3_bf16[e4m3_table_entries];
    __shared__ int a_rows[fp8_hmma_tokens];

    const int lane = static_cast<int>(threadIdx.x) % fp8_hmma_warp_threads;
    const int warp = static_cast<int>(threadIdx.x) / fp8_hmma_warp_threads;
    const int group = lane / 4;
    const int quad = lane % 4;
    const int k_steps = k / fp8_hmma_stage_k;
    const int m0 = static_cast<int>(blockIdx.y) * fp8_hmma_tokens;
    const int n0 = static_cast<int>(blockIdx.x) * fp8_hmma_rows;
    const int rows_live = m - m0 < fp8_hmma_tokens ? m - m0 : fp8_hmma_tokens;

    const int thread = static_cast<int>(threadIdx.x);
    for (int code = thread; code < e4m3_table_entries;
         code += fp8_hmma_threads) {
        const __half decoded = __nv_cvt_fp8_to_halfraw(
            static_cast<__nv_fp8_storage_t>(code), __NV_E4M3);
        e4m3_bf16[code] = __float2bfloat16(__half2float(decoded));
    }
    if (thread < fp8_hmma_tokens) {
        int token = m0 + thread;
        if (token >= m) {
            token = m - 1;
        }
        a_rows[thread] = (x_rows != nullptr) ? x_rows[token] : token;
    }
    __syncthreads();

    float acc[fp8_hmma_n_tiles][4];
    for (int n_tile = 0; n_tile < fp8_hmma_n_tiles; ++n_tile) {
        for (int value = 0; value < 4; ++value) {
            acc[n_tile][value] = 0.0f;
        }
    }

    const int row_low = warp * hmma_m + group;
    const int row_high = row_low + 8;
    for (int term = 0; term < fp8_hmma_f32x_terms; ++term) {
        for (int stage = 0; stage < fp8_hmma_stages - 1; ++stage) {
            if (stage < k_steps) {
                hmma_copy_activation_f32(&a_stage[stage][0], x, a_rows, rows_live,
                                         stage * fp8_hmma_stage_k, k, term);
                hmma_copy_weights(&b_stage[stage][0], w, n0, n,
                                  stage * fp8_hmma_stage_k, k);
            }
            hmma_cp_async_commit();
        }

        for (int k_step = 0; k_step < k_steps; ++k_step) {
            hmma_cp_async_wait<fp8_hmma_stages - 2>();
            __syncthreads();
            const int prefetch = k_step + fp8_hmma_stages - 1;
            if (prefetch < k_steps) {
                hmma_copy_activation_f32(&a_stage[prefetch % fp8_hmma_stages][0], x,
                                         a_rows, rows_live,
                                         prefetch * fp8_hmma_stage_k, k, term);
                hmma_copy_weights(&b_stage[prefetch % fp8_hmma_stages][0], w, n0, n,
                                  prefetch * fp8_hmma_stage_k, k);
            }
            hmma_cp_async_commit();

            const __nv_bfloat16 *a_tile = &a_stage[k_step % fp8_hmma_stages][0];
            const uint8_t *b_tile = &b_stage[k_step % fp8_hmma_stages][0];
            const __nv_bfloat16 *a_low = a_tile + row_low * fp8_hmma_a_row;
            const __nv_bfloat16 *a_high = a_tile + row_high * fp8_hmma_a_row;
            for (int half = 0; half < fp8_hmma_stage_k / hmma_k; ++half) {
                const int k_low = half * hmma_k + 2 * quad;
                const uint32_t a_words[4] = {
                    hmma_bf16_pair(a_low, k_low),
                    hmma_bf16_pair(a_high, k_low),
                    hmma_bf16_pair(a_low, k_low + 8),
                    hmma_bf16_pair(a_high, k_low + 8),
                };
                for (int n_tile = 0; n_tile < fp8_hmma_n_tiles; ++n_tile) {
                    const uint8_t *b_row =
                        b_tile + (n_tile * hmma_n + group) * fp8_hmma_b_row;
                    hmma_bf16(acc[n_tile], a_words,
                              hmma_e4m3_pair(b_row, k_low, e4m3_bf16),
                              hmma_e4m3_pair(b_row, k_low + 8, e4m3_bf16));
                }
            }
        }
        // The term's last prefetch may still be in flight and every stage is
        // about to be rewritten: drain the group and the block before it starts.
        hmma_cp_async_wait<0>();
        __syncthreads();
    }

    // The epilogue: `acc * w_scale[row]` in f32, one rounding-free store - the
    // FFMA tile's own word, at this family's destination.
    const int m_low = m0 + row_low;
    const int m_high = m0 + row_high;
    const int column = n0 + 2 * quad;
    const int token_low = m_low < m ? m_low : m - 1;
    const int token_high = m_high < m ? m_high : m - 1;
    const size_t destination_low =
        (y_rows != nullptr)
            ? static_cast<size_t>(y_rows[token_low]) * static_cast<size_t>(n)
            : static_cast<size_t>(token_low) * static_cast<size_t>(y_row_stride) +
                  static_cast<size_t>(y_first);
    const size_t destination_high =
        (y_rows != nullptr)
            ? static_cast<size_t>(y_rows[token_high]) * static_cast<size_t>(n)
            : static_cast<size_t>(token_high) * static_cast<size_t>(y_row_stride) +
                  static_cast<size_t>(y_first);
    for (int n_tile = 0; n_tile < fp8_hmma_n_tiles; ++n_tile) {
        const int row = column + n_tile * hmma_n;
        if (row + 1 >= n) {
            continue;
        }
        const float scale_low = w_scale[row];
        const float scale_high = w_scale[row + 1];
        if (m_low < m) {
            float *destination = y + destination_low + row;
            destination[0] = acc[n_tile][0] * scale_low;
            destination[1] = acc[n_tile][1] * scale_high;
        }
        if (m_high < m) {
            float *destination = y + destination_high + row;
            destination[0] = acc[n_tile][2] * scale_low;
            destination[1] = acc[n_tile][3] * scale_high;
        }
    }
}

// The prefill form of the f32-activation tile: `ceil(m / 64)` token tiles by
// `ceil(n / 64)` output tiles, four warps each.
extern "C" __global__ void __launch_bounds__(fp8_hmma_threads)
gemv_fp8_rows_hmma_f32x(const uint8_t *__restrict__ w,
                        const float *__restrict__ w_scale,
                        const float *__restrict__ x,
                        float *__restrict__ y,
                        int n, int k, int m,
                        const int *__restrict__ x_rows,
                        const int *__restrict__ y_rows,
                        int y_row_stride, int y_first) {
    gemv_fp8_rows_hmma_f32x_tile(w, w_scale, x, y, n, k, m, x_rows, y_rows,
                                 y_row_stride, y_first);
}

// ---------------------------------------------------------------------------
// The **f32-activation** forms of the w8a16 family.
//
// The suffix names the *activation* dtype here, because the family above
// already spent `_f32` on its *output* dtype: `gemv_fp8_rows_f32` is BF16-x /
// f32-y, and `gemv_fp8_rows_f32x` is f32-x / f32-y.
//
// This is the form the loaded forward needs and the one the byte-dominant
// classes were waiting for. `exec.zig`'s dense projections read the f32
// residual stream (`stream_in`) through `moe_dense_f32_*` over BF16 weights, and
// 192 of the 301 whitelisted tensors are exactly those projections - attention
// q/k/v/o and the three shared_expert_*. Without an f32-x kernel the converted
// E4M3 bytes of those tensors have no consumer, so they would have to keep
// their BF16 copy as well.
//
// **The arithmetic is the BF16 family's, operand for operand**: the same unit of
// 16 E4M3 codes, the same four four-term sums added in the same order, and the
// same `acc = fmaf(partial, scale, acc)` with the row scale applied at
// accumulation rather than hoisted onto the reduced total. What changes is only
// that the activation is read as the f32 it already is instead of first being
// rounded to BF16. Two families that round differently are two families whose
// numbers cannot be compared, which is the only reason this exists beside the
// BF16 one. With BF16-representable activations the f32 accumulator here *is*
// the BF16 family's pre-rounding word, so it rounds to that family's output
// word one-for-one, and `gemv.zig` asserts exactly that over the whole shape
// list (decode, partial tile, exact tile, past a tile, and a 448-row chunk).
//
// The output is f32 because the accumulator is: the BF16 family writes a BF16
// word (and `_f32` widens that word), which is a rounding this path does not
// want - it feeds an f32 residual stream whose reference is the f32 matmul.

// One output row's f32 accumulator, and whether the block's row exists at all.
//
// `live` is the single bounds test every f32-activation entry point shares: a
// `row_slot` row past `n` is the last block's padding, and `row_slot` gives every
// lane of one row group the same row, so skipping the group skips its butterfly
// whole.
struct RowAccF32x {
    RowSlot slot;
    float total;
    bool live;
};

// **The body of the f32-activation w8a16 family**, and the reason its entry
// points cannot drift apart: one accumulation, read by the single-row batched
// form, the token-tiled form and the two grouped forms below. Every output word
// is `fmaf(partial, scale, acc)` over the same ascending 16-E4M3 units, reduced
// by the same `reduce_row_group` butterfly - so *where* a row's word is stored
// is the only thing a variant may change.
__device__ __forceinline__ RowAccF32x gemv_fp8_row_acc_f32x(
    const uint8_t *__restrict__ w,
    const float *__restrict__ w_scale,
    const float *__restrict__ x,
    int n, int k,
    const DecodeTables &tables) {
    const RowSlot slot = row_slot(gemv_rows_per_block);
    if (slot.row >= n) {
        return RowAccF32x{slot, 0.0f, false};
    }

    const uint8_t *w_row =
        w + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
    const float scale = w_scale[slot.row];
    const int units = k / 16;  // one uint4 == 16 E4M3 weights
    float acc = 0.0f;
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        const float partial =
            dot_e4m3_16_f32x(packed, x + unit * 16, tables.e4m3);
        acc = fmaf(partial, scale, acc);
    }

    return RowAccF32x{slot, reduce_row_group(acc, slot.group_mask), true};
}

// Body of the single-matrix f32-activation entry points.
__device__ __forceinline__ void gemv_fp8_block_f32x(
    const uint8_t *__restrict__ w,
    const float *__restrict__ w_scale,
    const float *__restrict__ x,
    float *__restrict__ y,
    int n, int k,
    const DecodeTables &tables) {
    const RowAccF32x row = gemv_fp8_row_acc_f32x(w, w_scale, x, n, k, tables);
    if (!row.live) {
        return;
    }
    if (row.slot.chunk_lane == 0) {
        y[row.slot.row] = row.total;
    }
}

// The **row-batched** f32-activation form: `m` f32 activation rows through one
// E4M3 weight matrix in one launch, each row's product written where the caller
// says. Same arguments and conventions as `gemv_fp8_rows_f32` - `batch` on
// `blockIdx.y`, `x_rows[batch]` for a gathered activation row, `y_rows[batch] *
// n` or `batch * y_row_stride + y_first` **elements** for the destination - so
// the dense dispatcher issues one call shape whatever dtype a whitelisted
// tensor ended up in.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_fp8_rows_f32x(const uint8_t *__restrict__ w,
                   const float *__restrict__ w_scale,
                   const float *__restrict__ x,
                   float *__restrict__ y,
                   int n, int k, int m,
                   const int *__restrict__ x_rows,
                   const int *__restrict__ y_rows,
                   int y_row_stride, int y_first) {
    __shared__ DecodeTables tables;
    fill_decode_tables(&tables);
    __syncthreads();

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
    gemv_fp8_block_f32x(
        w, w_scale,
        x + static_cast<size_t>(source) * static_cast<size_t>(k),
        y + destination, n, k, tables);
}

// The **interleaved-block** form: one launch for every row of a weight matrix
// whose rows are `head_dim`-row blocks of two different destinations, in the
// order `(((query, gate) per head))` - the checkpoint's own `q_proj` layout.
//
// Why it exists: `exec.zig`'s head split issued one launch per (head, half),
// 48 per layer over 24 heads, each 128 rows of a 6144x2560 matrix. That is 576
// of a decode step's 756 launches in the f32-activation family - the single
// largest host-launch family - and every one of them is the *same* arithmetic
// over a different row block of one matrix. The rows are contiguous, so no
// descriptor table and no copy is needed: `block` is the row's block index,
// even blocks go to `y_query` and odd ones to `y_gate`, and row `within` of a
// block is row `within` of that head's slice of its destination.
//
// The arithmetic is `gemv_fp8_row_acc_f32x`'s unchanged, so every word is the
// per-head launch's word for the same row (`the interleaved-block f32x gemv is
// bit-identical to one launch per head and half`). Only the store's address is
// the caller's.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_fp8_qsplit_f32x(const uint8_t *__restrict__ w,
                     const float *__restrict__ w_scale,
                     const float *__restrict__ x,
                     float *__restrict__ y_query,
                     float *__restrict__ y_gate,
                     int n, int k, int head_dim) {
    __shared__ DecodeTables tables;
    fill_decode_tables(&tables);
    __syncthreads();

    const RowAccF32x row = gemv_fp8_row_acc_f32x(w, w_scale, x, n, k, tables);
    if (!row.live) {
        return;
    }
    if (row.slot.chunk_lane != 0) {
        return;
    }
    // `n` is exactly `2 * heads * head_dim`, so the block index and the row
    // within it are exact divisions and no row can land in a padding block.
    const int block = row.slot.row / head_dim;
    const int within = row.slot.row % head_dim;
    float *target = ((block & 1) == 0) ? y_query : y_gate;
    target[(block >> 1) * head_dim + within] = row.total;
}

// The **pair** form: two different weight matrices over one activation row in
// one launch, each writing its own destination.
//
// The blocks the dense dispatcher issues in pairs with no ordering between
// them: the shared expert's `gate` and `up` (both read the block's input row,
// and `moe_silu_mul` combines them afterwards) and the attention block's `k`
// and `v` projections. One launch carries both: `blockIdx.y` names the half, so
// each half's grid is the single-matrix launch's own and `row_slot`'s row is
// that matrix's row with no rebasing - which is what keeps the arithmetic
// identical rather than merely equivalent.
//
// Both halves are `gemv_fp8_row_acc_f32x`'s, over the same row index arithmetic,
// so a row's word is the single-matrix launch's word for that row (`the paired
// f32x gemv is bit-identical to two single-matrix launches`).
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_fp8_pair_f32x(const uint8_t *__restrict__ w_first,
                   const float *__restrict__ s_first,
                   float *__restrict__ y_first,
                   const uint8_t *__restrict__ w_second,
                   const float *__restrict__ s_second,
                   float *__restrict__ y_second,
                   const float *__restrict__ x,
                   int n, int k) {
    __shared__ DecodeTables tables;
    fill_decode_tables(&tables);
    __syncthreads();

    const bool second = blockIdx.y != 0;
    const uint8_t *w = second ? w_second : w_first;
    const float *w_scale = second ? s_second : s_first;
    float *y = second ? y_second : y_first;
    const RowAccF32x row = gemv_fp8_row_acc_f32x(w, w_scale, x, n, k, tables);
    if (!row.live) {
        return;
    }
    if (row.slot.chunk_lane == 0) {
        y[row.slot.row] = row.total;
    }
}

//
// Every output value is `gemv_fp8_block_f32x`'s: the same eight lanes per row,
// the same ascending unit order into the same f32 accumulator, the same four
// four-term sums per unit from zero, the same `fmaf(partial, scale, acc)` and
// the same `reduce_row_group` butterfly. Only *when* a token's term is added
// changes.
__device__ __forceinline__ void gemv_fp8_rows_tiled_block_f32x(
    const uint8_t *__restrict__ w,
    const float *__restrict__ w_scale,
    const float *__restrict__ x,
    float *__restrict__ y,
    int n, int k, int m,
    const int *offsets,
    const int *__restrict__ y_rows,
    int y_row_stride, int y_first,
    const DecodeTables &tables) {
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.y),
                                     gemv_rows_per_block);
    if (slot.row >= n) {
        return;
    }

    const uint8_t *w_row =
        w + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
    const float scale = w_scale[slot.row];
    const int units = k / 16;  // one uint4 == 16 E4M3 weights
    float acc[gemv_tile_tokens];
#pragma unroll
    for (int t = 0; t < gemv_tile_tokens; ++t) {
        acc[t] = 0.0f;
    }

    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        float weight[16];
        decode_e4m3_16(packed, tables.e4m3, weight);
#pragma unroll
        for (int t = 0; t < gemv_tile_tokens; ++t) {
            const float *column = x + offsets[t] + unit * 16;
            const float partial =
                dot_decoded_e4m3_4_f32x(weight, column) +
                dot_decoded_e4m3_4_f32x(weight + 4, column + 4) +
                dot_decoded_e4m3_4_f32x(weight + 8, column + 8) +
                dot_decoded_e4m3_4_f32x(weight + 12, column + 12);
            acc[t] = fmaf(partial, scale, acc[t]);
        }
    }

    const int token0 = static_cast<int>(blockIdx.x) * gemv_tile_tokens;
#pragma unroll
    for (int t = 0; t < gemv_tile_tokens; ++t) {
        const float total = reduce_row_group(acc[t], slot.group_mask);
        const int token = token0 + t;
        if (slot.chunk_lane == 0 && token < m) {
            const size_t destination = (y_rows != nullptr)
                                           ? static_cast<size_t>(y_rows[token]) *
                                                 static_cast<size_t>(n)
                                           : static_cast<size_t>(token) *
                                                     static_cast<size_t>(y_row_stride) +
                                                 static_cast<size_t>(y_first);
            y[destination + slot.row] = total;
        }
    }
}

// The prefill form: `ceil(m / gemv_tile_tokens)` passes over
// `gemv_tile_tokens` f32 activation rows each, the weight fetch amortised over
// the tile.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_fp8_rows_tiled_f32x(const uint8_t *__restrict__ w,
                         const float *__restrict__ w_scale,
                         const float *__restrict__ x,
                         float *__restrict__ y,
                         int n, int k, int m,
                         const int *__restrict__ x_rows,
                         const int *__restrict__ y_rows,
                         int y_row_stride, int y_first) {
    __shared__ DecodeTables tables;
    __shared__ int offsets[gemv_tile_tokens];

    fill_decode_tables(&tables);
    fill_token_offsets(offsets, x_rows,
                       static_cast<int>(blockIdx.x) * gemv_tile_tokens, m, k);
    __syncthreads();
    gemv_fp8_rows_tiled_block_f32x(w, w_scale, x, y, n, k, m, offsets, y_rows,
                                   y_row_stride, y_first, tables);
}

// The token-tiled form of `gemv_nvfp4_f32_split_rows`: `m` f32 activation rows
// through one expert's packed projection, the weight fetched once per pass.
//
// Every row is still the split kernel's row: `slot` comes from the same
// `row_slot_at`, the unit is still 32 elements wide with the same two ue4m3
// scales, `lo` and `hi` are still two eight-term sums added together, and the
// two `fmaf`s into the accumulator are in the same order - so the accumulate is
// byte-for-byte the row-batched one.
//
// It keeps the split's eight rows per block: a 32-row block measured 1.5 %
// slower on a 448-token chunk (7,851.6 against 7,735.5 ms), so the activation
// re-read the wider block saves is not what limits this kernel.
extern "C" __global__ void __launch_bounds__(gemv_split_threads)
gemv_nvfp4_f32_split_rows_tiled(const uint8_t *__restrict__ w_packed,
                                const uint8_t *__restrict__ w_scales,
                                float w_scale_2,
                                const float *__restrict__ x,
                                float *__restrict__ y,
                                int n, int k, int m,
                                const int *__restrict__ x_rows,
                                const int *__restrict__ y_rows,
                                int y_row_stride) {
    __shared__ DecodeTables tables;
    __shared__ int offsets[gemv_tile_tokens];

    fill_decode_tables(&tables);
    fill_token_offsets(offsets, x_rows,
                       static_cast<int>(blockIdx.x) * gemv_tile_tokens, m, k);
    __syncthreads();

    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.y),
                                     gemv_split_warps * gemv_rows_per_warp);
    if (slot.row >= n) {
        return;
    }

    const uint8_t *w_row = w_packed + static_cast<size_t>(slot.row) *
                                          static_cast<size_t>(k / 2);
    const uint8_t *s_row = w_scales + static_cast<size_t>(slot.row) *
                                          static_cast<size_t>(k / nvfp4_scale_elems);
    const int units = k / 32;
    float acc[gemv_tile_tokens];
#pragma unroll
    for (int t = 0; t < gemv_tile_tokens; ++t) {
        acc[t] = 0.0f;
    }

    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        const uint16_t scale_pair =
            *reinterpret_cast<const uint16_t *>(s_row + unit * 2);
        const float scale_lo = tables.e4m3[scale_pair & 0xffu] * w_scale_2;
        const float scale_hi = tables.e4m3[scale_pair >> 8] * w_scale_2;
        float weight[32];
        decode_e2m1_32(packed, tables.e2m1, weight);
#pragma unroll
        for (int t = 0; t < gemv_tile_tokens; ++t) {
            const float *column = x + offsets[t] + unit * 32;
            const float lo = dot_decoded_8(weight, column) +
                             dot_decoded_8(weight + 8, column + 8);
            const float hi = dot_decoded_8(weight + 16, column + 16) +
                             dot_decoded_8(weight + 24, column + 24);
            acc[t] = fmaf(lo, scale_lo, acc[t]);
            acc[t] = fmaf(hi, scale_hi, acc[t]);
        }
    }

    const int token0 = static_cast<int>(blockIdx.x) * gemv_tile_tokens;
#pragma unroll
    for (int t = 0; t < gemv_tile_tokens; ++t) {
        const float total = reduce_row_group(acc[t], slot.group_mask);
        const int token = token0 + t;
        if (slot.chunk_lane == 0 && token < m) {
            // `y_row_stride` is in output **rows** here, as in the row-batched
            // kernel (the `[gate | up]` slots are row `2 * b` and `2 * b + 1`).
            const size_t destination = (y_rows != nullptr)
                                           ? static_cast<size_t>(y_rows[token]) *
                                                 static_cast<size_t>(n)
                                           : static_cast<size_t>(token) *
                                                     static_cast<size_t>(y_row_stride) *
                                                 static_cast<size_t>(n);
            y[destination + slot.row] = total;
        }
    }
}

// ---------------------------------------------------------------------------
// The **q8** forms: int8 weights with one FP32 scale per 32 contracted elements
// (`weights/dense_int8.zig`, lane DR, `INFERNO_DENSE_INT8`).
//
// Q8_0 is the format `/home/gary/opt/basalt/models/PACK-COMPARISON.md` prices the
// dense half with (KLD 0.0557 against the same engine's NVFP4-dense 0.0883), and
// its grid is 15.9x finer than E4M3-per-row at the top of a row: an element is
// within `scale / 2 = block_max / 254` instead of within `|value| / 16`.
//
// **The block scale is the only thing that differs from the w8a16 family.** A
// weight is still one byte, still read as a `uint4` of 16, still decoded into 16
// floats and still multiplied by one f32 scale at accumulation - but that scale
// changes every **two** units (32 elements), so it is loaded once per pair
// instead of once per row. 32 elements is two 16-element units, so one
// accumulator still spans exactly one block and the scale still multiplies the
// partial sum **once** per block: `acc = fmaf(partial, block_scale, acc)`, which
// is the placement `expert_int8.zig` argues for on the expert path (worst 8.0e-8
// against 1.762e-4 for folding the scale into each element).
//
// The eight-lane striding means a lane visits every eighth unit, so two lanes of
// one row group can read different block-scale words; each is 4 B and
// L1-resident, and `gemv.zig`'s oracle test holds the products to the f32
// reference rather than to a second kernel, so the order is asserted where it
// matters.
//
// **No tensor-core form here on purpose.** The E4M3 family's token-tiled HMMA
// tile (I-133) has no int8 sibling yet: this lane's deliverable is the quality
// number, and the FFMA tile's wall cost is reported rather than paid down before
// the format is known to be worth it.

// Contracted elements sharing one q8 block scale (`dense_int8.block_elements`),
// and the units of 16 that fit in one.
static constexpr int q8_block_elems = 32;
static constexpr int q8_units_per_block = q8_block_elems / 16;

// **The block-scale element type is a template parameter of every q8 body.**
// The shipped dense Q8_0 layout (llama.cpp's, and basalt's served pack) writes
// one scale per 32 contracted elements as an **f32**, which is 36 B a block and
// 1.125 B a parameter; the `INFERNO_Q8_SCALES_F16` arm writes that same scale
// as an **f16**, which is 34 B and 1.0625 - the width the pack our 0.05568 KLD
// bar was measured on actually uses. The codes and the arithmetic are one body
// instantiated twice: only the scale read changes, and the f32 instantiation is
// the shipped kernel line for line.
//
// Every scale is widened to the f32 the fold multiplies, so the only difference
// between the two kernels is `q8_scale_value`'s widening against the load's own
// (an f16 scale is exact in f32: `__half2float` is a shift, not a rounding).
template <typename Scale>
__device__ __forceinline__ float q8_scale_value(Scale scale);
template <>
__device__ __forceinline__ float q8_scale_value<float>(float scale) {
    return scale;
}
template <>
__device__ __forceinline__ float q8_scale_value<__half>(__half scale) {
    return __half2float(scale);
}

// One signed byte of a packed code word, sign-extended, as the f32 the product
// takes. Exact for every code (`|code| <= 127`), so this is the number
// `dense_int8.decodeValue` forms and not an approximation of it.
__device__ __forceinline__ float q8_code(uint32_t word, int index) {
    const int32_t code = static_cast<int8_t>((word >> (8 * index)) & 0xffu);
    return static_cast<float>(code);
}

// Four int8 codes against four f32 activations, in `dot_e4m3_4_f32x`'s shape.
__device__ __forceinline__ float dot_q8_4_f32x(uint32_t codes, const float *x) {
    float sum = 0.0f;
    sum = fmaf(q8_code(codes, 0), x[0], sum);
    sum = fmaf(q8_code(codes, 1), x[1], sum);
    sum = fmaf(q8_code(codes, 2), x[2], sum);
    sum = fmaf(q8_code(codes, 3), x[3], sum);
    return sum;
}

// Sixteen int8 codes against sixteen f32 activations: four four-term chains added
// left to right, which is `dot_e4m3_16_f32x`'s order operand for operand.
__device__ __forceinline__ float dot_q8_16_f32x(uint4 codes, const float *x) {
    return dot_q8_4_f32x(codes.x, x) + dot_q8_4_f32x(codes.y, x + 4) +
           dot_q8_4_f32x(codes.z, x + 8) + dot_q8_4_f32x(codes.w, x + 12);
}

// Four int8 codes against four BF16 activations, in `dot_e4m3_4`'s shape.
__device__ __forceinline__ float dot_q8_4_bf16(
    uint32_t codes, uint32_t x0, uint32_t x1) {
    float sum = 0.0f;
    sum = fmaf(q8_code(codes, 0), bf16_low(x0), sum);
    sum = fmaf(q8_code(codes, 1), bf16_high(x0), sum);
    sum = fmaf(q8_code(codes, 2), bf16_low(x1), sum);
    sum = fmaf(q8_code(codes, 3), bf16_high(x1), sum);
    return sum;
}

// Sixteen int8 codes against sixteen BF16 activations, read as the two `uint4`s
// the w8a16 family reads.
__device__ __forceinline__ float dot_q8_16_bf16(
    uint4 codes, uint4 xa, uint4 xb) {
    return dot_q8_4_bf16(codes.x, xa.x, xa.y) +
           dot_q8_4_bf16(codes.y, xa.z, xa.w) +
           dot_q8_4_bf16(codes.z, xb.x, xb.y) +
           dot_q8_4_bf16(codes.w, xb.z, xb.w);
}

// The token-tiled forms' counterpart of `decode_e4m3_16`: one `uint4` of codes to
// the sixteen floats the token loop multiplies `gemv_tile_tokens` activations by.
// `dot_decoded_e4m3_4` and `dot_decoded_e4m3_4_f32x` take float weights, so they
// are already the right spelling for a decoded q8 unit and are reused as they are.
__device__ __forceinline__ void decode_q8_16(uint4 packed, float weight[16]) {
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
    for (int word = 0; word < 4; ++word) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            weight[word * 4 + j] = q8_code(words[word], j);
        }
    }
}

// The residual-injection tail a one-token `out_proj` GEMV carries in
// `model_inject`'s place: `value` is the row's product as the injection would
// have read it back out of the destination, `column` the column it names, and
// every stream of the residual receives `value * weight` - `model_inject_bf16`'s
// own expression, in the thread that already holds the value. `block_f32` (the
// f32 row a bf16 destination is widened into) is written when the launcher
// names one; a f32 destination has none.
//
// Nothing here runs when `inject_weight` is null, which is every prefill and
// every projection that is not a block's output.
__device__ __forceinline__ void gemv_inject_tail(
    const float *__restrict__ inject_weight, float *__restrict__ residual,
    float *__restrict__ block_f32, int streams, int hidden, int column,
    float value) {
    if (inject_weight == nullptr) {
        return;
    }
    if (block_f32 != nullptr) {
        block_f32[column] = value;
    }
    for (int stream = 0; stream < streams; ++stream) {
        const long long index = static_cast<long long>(stream) * hidden + column;
        const float weight = inject_weight[stream];
        residual[index] += value * weight;
    }
}

// One q8 weight row set against one BF16 activation row, for the `slot` the
// caller's grid gave it: the body of the row-batched BF16 entry points and of
// the paired rows launch, which picks its matrix's grid before calling.
template <typename Out, typename Scale>
__device__ __forceinline__ void gemv_q8_row_at(
    RowSlot slot,
    const int8_t *__restrict__ w,
    const Scale *__restrict__ w_scale,
    const __nv_bfloat16 *__restrict__ x,
    Out *__restrict__ y,
    int n, int k,
    const float *__restrict__ inject_weight,
    float *__restrict__ residual,
    float *__restrict__ block_f32,
    int streams, int hidden, int y_first) {
    if (slot.row >= n) {
        return;
    }

    const int8_t *w_row =
        w + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
    const Scale *s_row = w_scale + static_cast<size_t>(slot.row) *
                                       static_cast<size_t>(k / q8_block_elems);
    const int units = k / 16;  // one uint4 == 16 int8 weights
    float acc = 0.0f;
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        // **The next iteration's weight line and block-scale line, into L2 two
        // iterations ahead.** A decode GEMV's warp keeps one unit in flight (the
        // loop is not unrolled), so the stream is latency-bound wherever the
        // shape is short of warps: the 8-lane row fixes the warp count at
        // `n / 4`, which leaves `out_proj` (2,560 rows = 80 blocks) at 17.8
        // warps a SM against the head shape's 48. Unrolling the loop and
        // register double-buffering both measured flat in place - ptxas
        // schedules the second load mid-body - while a `prefetch.global.L2`
        // hint is issued where it stands. Measured at the three GDN decode
        // shapes with this card's L2 flushed between launches (the in-situ
        // condition): `in_proj_qkv` 69.6 -> 68.8 us, `in_proj_z` 44.1 -> 43.2,
        // `out_proj` 49.6 -> 44.2 (-10.9 %), the head shape 393.2 -> 391.7.
        //
        // A hint only: the values, their order and every load below are the
        // shipped ones, so every output word is unchanged.
        const int ahead = unit + 2 * gemv_lanes_per_row;
        if (ahead < units) {
            const void *weight_line = w_row + ahead * 16;
            const void *scale_line = s_row + ahead / q8_units_per_block;
            asm volatile("prefetch.global.L2 [%0];\n" ::"l"(weight_line));
            asm volatile("prefetch.global.L2 [%0];\n" ::"l"(scale_line));
        }
        const uint4 codes = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        const uint4 xa = *reinterpret_cast<const uint4 *>(x + unit * 16);
        const uint4 xb = *reinterpret_cast<const uint4 *>(x + unit * 16 + 8);
        const float partial = dot_q8_16_bf16(codes, xa, xb);
        acc = fmaf(partial, q8_scale_value(s_row[unit / q8_units_per_block]), acc);
    }

    const float total = reduce_row_group(acc, slot.group_mask);
    if (slot.chunk_lane == 0) {
        store_bf16_row(y, slot.row, total);
        gemv_inject_tail(
            inject_weight, residual, block_f32, streams, hidden,
            y_first + slot.row, __bfloat162float(__float2bfloat16(total)));
    }
}

// One q8 weight row set against one BF16 activation row: the body of both
// row-batched BF16 entry points, on the grid's own `blockIdx.x`.
template <typename Out, typename Scale>
__device__ __forceinline__ void gemv_q8_block(
    const int8_t *__restrict__ w,
    const Scale *__restrict__ w_scale,
    const __nv_bfloat16 *__restrict__ x,
    Out *__restrict__ y,
    int n, int k,
    const float *__restrict__ inject_weight,
    float *__restrict__ residual,
    float *__restrict__ block_f32,
    int streams, int hidden, int y_first) {
    gemv_q8_row_at(row_slot(gemv_rows_per_block), w, w_scale, x, y, n, k,
                   inject_weight, residual, block_f32, streams, hidden,
                   y_first);
}

// One row-batched launch's body: which activation row a `blockIdx.y` batch is
// and where its product word lands, then the row body above. Both scale widths
// and both output widths are instantiations of this one form.
template <typename Out, typename Scale>
__device__ __forceinline__ void q8_rows_entry(
    const int8_t *__restrict__ w, const Scale *__restrict__ w_scale,
    const __nv_bfloat16 *__restrict__ x, Out *__restrict__ y, int n, int k,
    int m, const int *__restrict__ x_rows, const int *__restrict__ y_rows,
    int y_row_stride, int y_first,
    const float *__restrict__ inject_weight, float *__restrict__ residual,
    float *__restrict__ block_f32, int streams, int hidden) {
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
    gemv_q8_block<Out, Scale>(
        w, w_scale,
        x + static_cast<size_t>(source) * static_cast<size_t>(k),
        y + destination, n, k, inject_weight, residual, block_f32, streams,
        hidden, y_first);
}

// `q8_rows_entry` with no residual-injection tail, i.e. the head's f32 form.
template <typename Scale>
__device__ __forceinline__ void q8_rows_f32_entry(
    const int8_t *__restrict__ w, const Scale *__restrict__ w_scale,
    const __nv_bfloat16 *__restrict__ x, float *__restrict__ y, int n, int k,
    int m, const int *__restrict__ x_rows, const int *__restrict__ y_rows,
    int y_row_stride, int y_first) {
    q8_rows_entry<float, Scale>(w, w_scale, x, y, n, k, m, x_rows, y_rows,
                                y_row_stride, y_first, nullptr, nullptr, nullptr,
                                0, 0);
}

// The **row-batched** BF16-activation form: `m` activation rows through one int8
// weight matrix in one launch, each product written where the caller says.
//
// **A decode step's `out_proj` carries its residual injection here** when
// `inject_weight` is not null: the thread that holds the row's product word is
// the column `model_inject` would have read back out of the destination, so the
// hyper-connection update is this launch's tail (`gemv_inject_tail`). The
// launcher binds the arguments only for a one-token, whole-`hidden` row.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_rows(const int8_t *__restrict__ w,
             const float *__restrict__ w_scale,
             const __nv_bfloat16 *__restrict__ x,
             __nv_bfloat16 *__restrict__ y,
             int n, int k, int m,
             const int *__restrict__ x_rows,
             const int *__restrict__ y_rows,
             int y_row_stride, int y_first,
             const float *__restrict__ inject_weight,
             float *__restrict__ residual,
             float *__restrict__ block_f32,
             int streams, int hidden) {
    q8_rows_entry<__nv_bfloat16, float>(
        w, w_scale, x, y, n, k, m, x_rows, y_rows, y_row_stride, y_first,
        inject_weight, residual, block_f32, streams, hidden);
}

// The same kernel over **f16** block scales: the `INFERNO_Q8_SCALES_F16` arm's
// entry, the identical argument list so `gemv.zig`'s marshalling is one body.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_rows_f16(const int8_t *__restrict__ w,
                 const __half *__restrict__ w_scale,
                 const __nv_bfloat16 *__restrict__ x,
                 __nv_bfloat16 *__restrict__ y,
                 int n, int k, int m,
                 const int *__restrict__ x_rows,
                 const int *__restrict__ y_rows,
                 int y_row_stride, int y_first,
                 const float *__restrict__ inject_weight,
                 float *__restrict__ residual,
                 float *__restrict__ block_f32,
                 int streams, int hidden) {
    q8_rows_entry<__nv_bfloat16, __half>(
        w, w_scale, x, y, n, k, m, x_rows, y_rows, y_row_stride, y_first,
        inject_weight, residual, block_f32, streams, hidden);
}

// The head's f32 form: the same product, rounded to BF16 and widened where it is
// written, exactly as `gemv_fp8_rows_f32` does.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_rows_f32(const int8_t *__restrict__ w,
                 const float *__restrict__ w_scale,
                 const __nv_bfloat16 *__restrict__ x,
                 float *__restrict__ y,
                 int n, int k, int m,
                 const int *__restrict__ x_rows,
                 const int *__restrict__ y_rows,
                 int y_row_stride, int y_first) {
    q8_rows_f32_entry<float>(w, w_scale, x, y, n, k, m, x_rows, y_rows,
                             y_row_stride, y_first);
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_rows_f32_f16(const int8_t *__restrict__ w,
                     const __half *__restrict__ w_scale,
                     const __nv_bfloat16 *__restrict__ x,
                     float *__restrict__ y,
                     int n, int k, int m,
                     const int *__restrict__ x_rows,
                     const int *__restrict__ y_rows,
                     int y_row_stride, int y_first) {
    q8_rows_f32_entry<__half>(w, w_scale, x, y, n, k, m, x_rows, y_rows,
                              y_row_stride, y_first);
}

// The **paired** row-batched BF16-activation form: two Q8 weight matrices over
// one activation row in one launch - the GDN `in_proj_qkv` / `in_proj_z` pair at
// the decode step, which read the same `stream_bf16` row over the same `k`.
//
// The grid is the two single-matrix grids side by side: blocks `0 ..
// blocks_first - 1` are the first matrix's rows, the rest the second's, and a
// block of either half runs `gemv_q8_row_at` on the block index of its own
// matrix. Every row is therefore the single-matrix launch's own body with that
// launch's `RowSlot`, so a product word is word for word the word
// `gemv_q8_rows` / `gemv_q8_rows_f16` writes for the same row.
template <typename Scale>
__device__ __forceinline__ void q8_pair_rows_entry(
    const int8_t *__restrict__ w_first, const Scale *__restrict__ s_first,
    __nv_bfloat16 *__restrict__ y_first, const int8_t *__restrict__ w_second,
    const Scale *__restrict__ s_second, __nv_bfloat16 *__restrict__ y_second,
    const __nv_bfloat16 *__restrict__ x, int n_first, int n_second, int k,
    int blocks_first) {
    const bool second = static_cast<int>(blockIdx.x) >= blocks_first;
    const int block = second
                          ? static_cast<int>(blockIdx.x) - blocks_first
                          : static_cast<int>(blockIdx.x);
    assert(blocks_first > 0);
    assert(n_first > 0);
    assert(n_second > 0);
    gemv_q8_row_at(row_slot_at(block, gemv_rows_per_block),
                   second ? w_second : w_first, second ? s_second : s_first,
                   x, second ? y_second : y_first,
                   second ? n_second : n_first, k, nullptr, nullptr, nullptr,
                   0, 0, 0);
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_pair_rows(const int8_t *__restrict__ w_first,
                  const float *__restrict__ s_first,
                  __nv_bfloat16 *__restrict__ y_first,
                  const int8_t *__restrict__ w_second,
                  const float *__restrict__ s_second,
                  __nv_bfloat16 *__restrict__ y_second,
                  const __nv_bfloat16 *__restrict__ x, int n_first,
                  int n_second, int k, int blocks_first) {
    q8_pair_rows_entry<float>(w_first, s_first, y_first, w_second, s_second,
                              y_second, x, n_first, n_second, k,
                              blocks_first);
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_pair_rows_f16(const int8_t *__restrict__ w_first,
                      const __half *__restrict__ s_first,
                      __nv_bfloat16 *__restrict__ y_first,
                      const int8_t *__restrict__ w_second,
                      const __half *__restrict__ s_second,
                      __nv_bfloat16 *__restrict__ y_second,
                      const __nv_bfloat16 *__restrict__ x, int n_first,
                      int n_second, int k, int blocks_first) {
    q8_pair_rows_entry<__half>(w_first, s_first, y_first, w_second, s_second,
                               y_second, x, n_first, n_second, k,
                               blocks_first);
}

// Body of both token-tiled BF16-activation entry points: the weight row set on the
// grid and the token in the inner loop, so one decoded q8 weight serves
// `gemv_tile_tokens` products instead of one.
template <typename Out, typename Scale>
__device__ __forceinline__ void gemv_q8_rows_tiled_block(
    const int8_t *__restrict__ w,
    const Scale *__restrict__ w_scale,
    const __nv_bfloat16 *__restrict__ x,
    Out *__restrict__ y,
    int n, int k, int m,
    const int *offsets,
    const int *__restrict__ y_rows,
    int y_row_stride, int y_first) {
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.y),
                                     gemv_rows_per_block);
    if (slot.row >= n) {
        return;
    }

    const int8_t *w_row =
        w + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
    const Scale *s_row = w_scale + static_cast<size_t>(slot.row) *
                                       static_cast<size_t>(k / q8_block_elems);
    const int units = k / 16;
    float acc[gemv_tile_tokens];
#pragma unroll
    for (int t = 0; t < gemv_tile_tokens; ++t) {
        acc[t] = 0.0f;
    }

    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        float weight[16];
        decode_q8_16(packed, weight);
        const float block_scale =
            q8_scale_value(s_row[unit / q8_units_per_block]);
#pragma unroll
        for (int t = 0; t < gemv_tile_tokens; ++t) {
            const uint4 xa =
                *reinterpret_cast<const uint4 *>(x + offsets[t] + unit * 16);
            const uint4 xb =
                *reinterpret_cast<const uint4 *>(x + offsets[t] + unit * 16 + 8);
            const float partial =
                dot_decoded_e4m3_4(weight, xa.x, xa.y) +
                dot_decoded_e4m3_4(weight + 4, xa.z, xa.w) +
                dot_decoded_e4m3_4(weight + 8, xb.x, xb.y) +
                dot_decoded_e4m3_4(weight + 12, xb.z, xb.w);
            acc[t] = fmaf(partial, block_scale, acc[t]);
        }
    }

    const int token0 = static_cast<int>(blockIdx.x) * gemv_tile_tokens;
#pragma unroll
    for (int t = 0; t < gemv_tile_tokens; ++t) {
        const float total = reduce_row_group(acc[t], slot.group_mask);
        const int token = token0 + t;
        if (slot.chunk_lane == 0 && token < m) {
            const size_t destination = (y_rows != nullptr)
                                           ? static_cast<size_t>(y_rows[token]) *
                                                 static_cast<size_t>(n)
                                           : static_cast<size_t>(token) *
                                                     static_cast<size_t>(y_row_stride) +
                                                 static_cast<size_t>(y_first);
            store_bf16_row(y + destination, slot.row, total);
        }
    }
}

// The tiled entry's body: the token offsets of one pass, then the tiled row
// body. Shared between the two scale widths.
template <typename Out, typename Scale>
__device__ __forceinline__ void q8_rows_tiled_entry(
    const int8_t *__restrict__ w, const Scale *__restrict__ w_scale,
    const __nv_bfloat16 *__restrict__ x, Out *__restrict__ y, int n, int k,
    int m, const int *__restrict__ x_rows, const int *__restrict__ y_rows,
    int y_row_stride, int y_first) {
    __shared__ int offsets[gemv_tile_tokens];

    fill_token_offsets(offsets, x_rows,
                       static_cast<int>(blockIdx.x) * gemv_tile_tokens, m, k);
    __syncthreads();
    gemv_q8_rows_tiled_block<Out, Scale>(w, w_scale, x, y, n, k, m, offsets,
                                         y_rows, y_row_stride, y_first);
}

// The prefill form: `ceil(m / gemv_tile_tokens)` passes over `gemv_tile_tokens`
// activated rows each, the weight fetch amortised over the tile.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_rows_tiled(const int8_t *__restrict__ w,
                   const float *__restrict__ w_scale,
                   const __nv_bfloat16 *__restrict__ x,
                   __nv_bfloat16 *__restrict__ y,
                   int n, int k, int m,
                   const int *__restrict__ x_rows,
                   const int *__restrict__ y_rows,
                   int y_row_stride) {
    q8_rows_tiled_entry<__nv_bfloat16, float>(
        w, w_scale, x, y, n, k, m, x_rows, y_rows, y_row_stride, 0);
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_rows_tiled_f16(const int8_t *__restrict__ w,
                       const __half *__restrict__ w_scale,
                       const __nv_bfloat16 *__restrict__ x,
                       __nv_bfloat16 *__restrict__ y,
                       int n, int k, int m,
                       const int *__restrict__ x_rows,
                       const int *__restrict__ y_rows,
                       int y_row_stride) {
    q8_rows_tiled_entry<__nv_bfloat16, __half>(
        w, w_scale, x, y, n, k, m, x_rows, y_rows, y_row_stride, 0);
}

// The same tiling for the head's f32 product.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_rows_tiled_f32(const int8_t *__restrict__ w,
                       const float *__restrict__ w_scale,
                       const __nv_bfloat16 *__restrict__ x,
                       float *__restrict__ y,
                       int n, int k, int m,
                       const int *__restrict__ x_rows,
                       const int *__restrict__ y_rows,
                       int y_row_stride, int y_first) {
    q8_rows_tiled_entry<float, float>(w, w_scale, x, y, n, k, m, x_rows,
                                      y_rows, y_row_stride, y_first);
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_rows_tiled_f32_f16(const int8_t *__restrict__ w,
                           const __half *__restrict__ w_scale,
                           const __nv_bfloat16 *__restrict__ x,
                           float *__restrict__ y,
                           int n, int k, int m,
                           const int *__restrict__ x_rows,
                           const int *__restrict__ y_rows,
                           int y_row_stride, int y_first) {
    q8_rows_tiled_entry<float, __half>(w, w_scale, x, y, n, k, m, x_rows,
                                       y_rows, y_row_stride, y_first);
}

// The **band shared across a verify's rows**: one weight row set on the
// grid, an accumulator a row, and only the rows a `k + 1`-row verify actually
// has.
//
// The two row-batched forms either side of this one each pay for the wrong
// thing at the decode form's rows. `gemv_q8_rows` / `gemv_q8_rows_f32` put the
// row on `blockIdx.y`, so each row reads the whole weight again: the head's
// 155 MB band reads 0.43 ms at one row, 0.82 at two, 1.62 at four, and the GDN
// projections' 154 MB a layer the same way. `gemv_q8_rows_tiled` /
// `gemv_q8_rows_tiled_f32` read the weights once but accumulate a
// `gemv_tile_tokens` (16) slot tile whatever the row count, so their floor is
// arithmetic - 16 slots for four rows is four times the work.
//
// This form is the tiled one with the tile sized to the rows the caller has:
// `gemv_shared_tokens_max` (the decode form's row bound) accumulators a lane,
// a guard on each so a slot past `m` costs a branch and not a multiply. The
// arithmetic is the row-batched kernels' unit for unit and in the same order
// (`dot_decoded_e4m3_4`'s four `fmaf` chains from zero, summed in the same
// four-group order `dot_q8_16_bf16` sums them), so a written row is the
// row-batched kernel's word - which is what `gemv.zig`'s
// `the shared-band head gemv is bit-identical to one launch a row` and
// `the shared-band bf16 rows gemv is bit-identical to one launch per row`
// compare at the decode form's row counts.
//
// Layouts are the tiled forms': `x` is `m` contiguous `k`-wide BF16 rows, `y`
// is `[m][y_row_stride]` written at column `y_first`. `Out` is `float` for the
// head's logits (`store_bf16_row`'s f32 spelling: the bf16 word widened) and
// `__nv_bfloat16` for a projection's activation row.
//
// **Nine rows, one pass over the weight (W9-ROWBOUND).** The decode form's row
// bound is `mtp_k_max + 1` = 9 so a `k = 8` draft window verifies in one
// forward, and the accumulator array is sized to it rather than looped in
// batches: a second pass would re-read the 155 MB band and the 154 MB of GDN
// projections at 9 rows, which is the one thing this kernel exists to avoid.
// The price is registers and no shared memory: `acc[9]` instead of `acc[5]`,
// 61-62 registers a thread (`ptxas -v`, 0 spills) against the rule-37
// two-block budget `regs x threads x 2 <= 65,536` (256 threads, so 128 a
// thread) and `smem x 2 <= 102,400 B` met at 0 B of shared memory.
constexpr int gemv_shared_tokens_max = 9;

// One unit of 16 codes against 16 activation values, in `dot_q8_16_bf16`'s
// four-group order for BF16 rows and `dot_e4m3_16_f32x`'s for f32 ones.
template <typename X>
__device__ __forceinline__ float q8_shared_unit(const float *weight,
                                                const X *column);
template <>
__device__ __forceinline__ float q8_shared_unit<__nv_bfloat16>(
    const float *weight, const __nv_bfloat16 *column) {
    const uint4 xa = *reinterpret_cast<const uint4 *>(column);
    const uint4 xb = *reinterpret_cast<const uint4 *>(column + 8);
    return dot_decoded_e4m3_4(weight, xa.x, xa.y) +
           dot_decoded_e4m3_4(weight + 4, xa.z, xa.w) +
           dot_decoded_e4m3_4(weight + 8, xb.x, xb.y) +
           dot_decoded_e4m3_4(weight + 12, xb.z, xb.w);
}
template <>
__device__ __forceinline__ float q8_shared_unit<float>(const float *weight,
                                                       const float *column) {
    return dot_decoded_e4m3_4_f32x(weight, column) +
           dot_decoded_e4m3_4_f32x(weight + 4, column + 4) +
           dot_decoded_e4m3_4_f32x(weight + 8, column + 8) +
           dot_decoded_e4m3_4_f32x(weight + 12, column + 12);
}

// The lane's accumulation: one weight row streamed once, `gemv_shared_tokens_max`
// accumulators, a slot past `m` a branch and not a multiply.
template <typename X, typename Scale>
__device__ __forceinline__ void gemv_q8_shared_accum(
    const int8_t *__restrict__ w,
    const Scale *__restrict__ w_scale,
    const X *__restrict__ x,
    int k, int m,
    const RowSlot &slot,
    float acc[gemv_shared_tokens_max]) {
    const int8_t *w_row =
        w + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
    const Scale *s_row = w_scale + static_cast<size_t>(slot.row) *
                                       static_cast<size_t>(k / q8_block_elems);
    const int units = k / 16;
#pragma unroll
    for (int t = 0; t < gemv_shared_tokens_max; ++t) {
        acc[t] = 0.0f;
    }
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        // `gemv_q8_block`'s L2 prefetch: the next iteration's weight line and
        // block-scale line, two iterations ahead, only where the grid is short
        // of warps. The one-row `gemv_q8_block` streams one unit in flight and
        // every shape benefits; the row-batched shared form already has the
        // rows' arithmetic between two weight loads, so the prefetch only pays
        // where the eight-lane row leaves the grid starved. Measured over 8
        // cold matrices at rows 3 (`bench_q8shared`, old -> new):
        // `in_proj_qkv` (320 blocks) 69.27 -> 71.33 us, `in_proj_z` (192) 43.30
        // -> 45.06, `out_proj` (80) 43.88 -> 41.45 (-5.5 %); the starved shape
        // is the one under 24 warps a SM (blocks * 8 / 36). A hint only.
        const int ahead = unit + 2 * gemv_lanes_per_row;
        if (gridDim.y * 8 <= 36 * 24 && ahead < units) {
            const void *weight_line = w_row + ahead * 16;
            const void *scale_line = s_row + ahead / q8_units_per_block;
            asm volatile("prefetch.global.L2 [%0];\n" ::"l"(weight_line));
            asm volatile("prefetch.global.L2 [%0];\n" ::"l"(scale_line));
        }
        const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        float weight[16];
        decode_q8_16(packed, weight);
        const float block_scale =
            q8_scale_value(s_row[unit / q8_units_per_block]);
#pragma unroll
        for (int t = 0; t < gemv_shared_tokens_max; ++t) {
            if (t < m) {
                const X *column = x + static_cast<size_t>(t) *
                                          static_cast<size_t>(k) +
                                  unit * 16;
                acc[t] = fmaf(q8_shared_unit<X>(weight, column), block_scale,
                              acc[t]);
            }
        }
    }
}

// The row-batched shared-band form's output word. `rounded` is the
// BF16-activation family's rule (`gemv_q8_block`'s tail: the bf16 word, widened
// into an f32 destination); the f32-activation family writes the accumulator
// itself (`gemv_q8_rows_f32x`: `y[destination + row] = row.total`), which is
// the one rounding the two families differ by.
template <typename Out, bool rounded>
__device__ __forceinline__ void gemv_q8_shared_store(Out *__restrict__ y,
                                                     int row, float total) {
    if constexpr (rounded) {
        store_bf16_row(y, row, total);
    } else {
        y[row] = static_cast<Out>(total);
    }
}

template <typename Out, typename X, bool rounded, typename Scale>
__device__ __forceinline__ void gemv_q8_rows_shared_block(
    const int8_t *__restrict__ w,
    const Scale *__restrict__ w_scale,
    const X *__restrict__ x,
    Out *__restrict__ y,
    int n, int k, int m,
    int y_row_stride, int y_first) {
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.y),
                                     gemv_rows_per_block);
    if (slot.row >= n || m <= 0 || m > gemv_shared_tokens_max) {
        return;
    }
    float acc[gemv_shared_tokens_max];
    gemv_q8_shared_accum<X, Scale>(w, w_scale, x, k, m, slot, acc);
#pragma unroll
    for (int t = 0; t < gemv_shared_tokens_max; ++t) {
        if (t < m) {
            const float total = reduce_row_group(acc[t], slot.group_mask);
            if (slot.chunk_lane == 0) {
                gemv_q8_shared_store<Out, rounded>(
                    y + static_cast<size_t>(t) *
                            static_cast<size_t>(y_row_stride) +
                        static_cast<size_t>(y_first),
                    slot.row, total);
            }
        }
    }
}

// The head's f32 product: `store_bf16_row`'s f32 spelling rounds the total to
// bf16 and widens that same word, which is what the row-batched head launch
// and the widen it replaced wrote (`gemv_q8_block`'s tail).
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_rows_shared_f32(const int8_t *__restrict__ w,
                        const float *__restrict__ w_scale,
                        const __nv_bfloat16 *__restrict__ x,
                        float *__restrict__ y,
                        int n, int k, int m,
                        int y_row_stride, int y_first) {
    gemv_q8_rows_shared_block<float, __nv_bfloat16, true, float>(
        w, w_scale, x, y, n, k, m, y_row_stride, y_first);
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_rows_shared_f32_f16(const int8_t *__restrict__ w,
                            const __half *__restrict__ w_scale,
                            const __nv_bfloat16 *__restrict__ x,
                            float *__restrict__ y,
                            int n, int k, int m,
                            int y_row_stride, int y_first) {
    gemv_q8_rows_shared_block<float, __nv_bfloat16, true, __half>(
        w, w_scale, x, y, n, k, m, y_row_stride, y_first);
}

// The same form into BF16 activation rows: the GDN projections' `in_proj_qkv`,
// `in_proj_z` and `out_proj` at a `k + 1`-row verify, where `gemv_q8_rows` is a
// weight re-read a row.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_rows_shared(const int8_t *__restrict__ w,
                    const float *__restrict__ w_scale,
                    const __nv_bfloat16 *__restrict__ x,
                    __nv_bfloat16 *__restrict__ y,
                    int n, int k, int m,
                    int y_row_stride, int y_first) {
    gemv_q8_rows_shared_block<__nv_bfloat16, __nv_bfloat16, true, float>(
        w, w_scale, x, y, n, k, m, y_row_stride, y_first);
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_rows_shared_f16(const int8_t *__restrict__ w,
                        const __half *__restrict__ w_scale,
                        const __nv_bfloat16 *__restrict__ x,
                        __nv_bfloat16 *__restrict__ y,
                        int n, int k, int m,
                        int y_row_stride, int y_first) {
    gemv_q8_rows_shared_block<__nv_bfloat16, __nv_bfloat16, true, __half>(
        w, w_scale, x, y, n, k, m, y_row_stride, y_first);
}

// The hardcoded three-row spelling of `gemv_q8_rows_shared`'s body: the
// verify's dominant depth (`k = 2`, `m = 3`), where the generic nine-slot
// accumulator array pays a guard for every row the verify does not have. The
// arithmetic is `gemv_q8_shared_accum`'s own - `decode_q8_16`,
// `q8_shared_unit<__nv_bfloat16>`'s four-group order, `fmaf(partial, block_scale,
// acc)` in ascending unit order, and `reduce_row_group` over the same eight
// lanes - so every written word is the one-row launch's.
//
// Two entries bind the block shape the GDN matrices want (measured on eight
// cold matrices, `bench_q8v`, rows = 3): the 256-thread block (32 output rows,
// 62 registers, 4 blocks/SM) keeps the small `n` (`out_proj`) grid at its own
// rate, qkv 65.8 / z 40.5 / out 40.0 us against 70.0 / 43.9 / 41.1; the
// 128-thread block (16 rows, `__launch_bounds__(128, 11)`, 40 registers, 11
// blocks/SM - 44 warps) lands the wide `qkv`/`z` grids on their waves, qkv
// 63.8 / z 39.5 us.
template <int RowsPerBlock, typename Scale>
__device__ __forceinline__ void gemv_q8_rows_shared_m3_block(
    const int8_t *__restrict__ w,
    const Scale *__restrict__ w_scale,
    const __nv_bfloat16 *__restrict__ x,
    __nv_bfloat16 *__restrict__ y,
    int n, int k, int y_row_stride, int y_first) {
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.y), RowsPerBlock);
    if (slot.row >= n) {
        return;
    }
    const int8_t *w_row =
        w + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
    const Scale *s_row = w_scale + static_cast<size_t>(slot.row) *
                                       static_cast<size_t>(k / q8_block_elems);
    const int units = k / 16;
    float acc[3] = {0.0f, 0.0f, 0.0f};
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const int ahead = unit + 2 * gemv_lanes_per_row;
        if (gridDim.y * 8 <= 36 * 24 && ahead < units) {
            const void *weight_line = w_row + ahead * 16;
            const void *scale_line = s_row + ahead / q8_units_per_block;
            asm volatile("prefetch.global.L2 [%0];\n" ::"l"(weight_line));
            asm volatile("prefetch.global.L2 [%0];\n" ::"l"(scale_line));
        }
        const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        float weight[16];
        decode_q8_16(packed, weight);
        const float block_scale =
            q8_scale_value(s_row[unit / q8_units_per_block]);
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const __nv_bfloat16 *column =
                x + static_cast<size_t>(t) * static_cast<size_t>(k) +
                unit * 16;
            acc[t] = fmaf(q8_shared_unit<__nv_bfloat16>(weight, column),
                          block_scale, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < 3; ++t) {
        const float total = reduce_row_group(acc[t], slot.group_mask);
        if (slot.chunk_lane == 0) {
            y[static_cast<size_t>(t) * static_cast<size_t>(y_row_stride) +
              static_cast<size_t>(y_first) + slot.row] =
                __float2bfloat16_rn(total);
        }
    }
}

static constexpr int gemv_q8_rows_shared_m3_wide_rows_per_block = 16;

extern "C" __global__ void __launch_bounds__(gemv_block_threads, 4)
gemv_q8_rows_shared_m3(const int8_t *__restrict__ w,
                       const float *__restrict__ w_scale,
                       const __nv_bfloat16 *__restrict__ x,
                       __nv_bfloat16 *__restrict__ y,
                       int n, int k, int m,
                       int y_row_stride, int y_first) {
    (void)m;
    gemv_q8_rows_shared_m3_block<gemv_rows_per_block, float>(
        w, w_scale, x, y, n, k, y_row_stride, y_first);
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads, 4)
gemv_q8_rows_shared_m3_f16(const int8_t *__restrict__ w,
                           const __half *__restrict__ w_scale,
                           const __nv_bfloat16 *__restrict__ x,
                           __nv_bfloat16 *__restrict__ y,
                           int n, int k, int m,
                           int y_row_stride, int y_first) {
    (void)m;
    gemv_q8_rows_shared_m3_block<gemv_rows_per_block, __half>(
        w, w_scale, x, y, n, k, y_row_stride, y_first);
}

extern "C" __global__ void __launch_bounds__(128, 11)
gemv_q8_rows_shared_m3_16(const int8_t *__restrict__ w,
                          const float *__restrict__ w_scale,
                          const __nv_bfloat16 *__restrict__ x,
                          __nv_bfloat16 *__restrict__ y,
                          int n, int k, int m,
                          int y_row_stride, int y_first) {
    (void)m;
    gemv_q8_rows_shared_m3_block<gemv_q8_rows_shared_m3_wide_rows_per_block,
                                 float>(w, w_scale, x, y, n, k, y_row_stride,
                                        y_first);
}

extern "C" __global__ void __launch_bounds__(128, 11)
gemv_q8_rows_shared_m3_16_f16(const int8_t *__restrict__ w,
                              const __half *__restrict__ w_scale,
                              const __nv_bfloat16 *__restrict__ x,
                              __nv_bfloat16 *__restrict__ y,
                              int n, int k, int m,
                              int y_row_stride, int y_first) {
    (void)m;
    gemv_q8_rows_shared_m3_block<gemv_q8_rows_shared_m3_wide_rows_per_block,
                                 __half>(w, w_scale, x, y, n, k, y_row_stride,
                                         y_first);
}

// The interleaved `q_proj` with its band shared across the verify's rows: the
// same accumulation as the shared-band forms above, and `gemv_q8_qsplit_f32x`'s
// parity rule and two destinations (`blockIdx`-independent: this form puts the
// weight rows on `blockIdx.y` and every row in an accumulator).
template <typename Scale>
__device__ __forceinline__ void q8_qsplit_f32x_shared_entry(
    const int8_t *__restrict__ w, const Scale *__restrict__ w_scale,
    const float *__restrict__ x, float *__restrict__ y_query,
    float *__restrict__ y_gate, int n, int k, int head_dim, int m,
    int row_stride) {
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.y),
                                     gemv_rows_per_block);
    if (slot.row >= n || m <= 0 || m > gemv_shared_tokens_max) {
        return;
    }
    float acc[gemv_shared_tokens_max];
    gemv_q8_shared_accum<float, Scale>(w, w_scale, x, k, m, slot, acc);
#pragma unroll
    for (int t = 0; t < gemv_shared_tokens_max; ++t) {
        if (t < m) {
            const float total = reduce_row_group(acc[t], slot.group_mask);
            if (slot.chunk_lane != 0) {
                continue;
            }
            // `n` is exactly `2 * heads * head_dim`, so the row index and the
            // row within it are exact divisions and no row lands in a padding
            // block (`gemv_q8_qsplit_f32x`'s own rule).
            const int block = slot.row / head_dim;
            const int within = slot.row % head_dim;
            float *target = ((block & 1) == 0) ? y_query : y_gate;
            target[static_cast<size_t>(t) * static_cast<size_t>(row_stride) +
                   static_cast<size_t>((block >> 1) * head_dim + within)] =
                total;
        }
    }
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_qsplit_f32x_shared(const int8_t *__restrict__ w,
                           const float *__restrict__ w_scale,
                           const float *__restrict__ x,
                           float *__restrict__ y_query,
                           float *__restrict__ y_gate,
                           int n, int k, int head_dim, int m,
                           int row_stride) {
    q8_qsplit_f32x_shared_entry<float>(w, w_scale, x, y_query, y_gate, n, k,
                                       head_dim, m, row_stride);
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_qsplit_f32x_shared_f16(const int8_t *__restrict__ w,
                               const __half *__restrict__ w_scale,
                               const float *__restrict__ x,
                               float *__restrict__ y_query,
                               float *__restrict__ y_gate,
                               int n, int k, int head_dim, int m,
                               int row_stride) {
    q8_qsplit_f32x_shared_entry<__half>(w, w_scale, x, y_query, y_gate, n, k,
                                        head_dim, m, row_stride);
}

// The shared band of the interleaved `q_proj` with **two output rows a lane**.
//
// `gemv_q8_qsplit_f32x_shared` holds the verify's `m` rows in accumulators and
// streams the weight once, but reads the f32 activation row once per **output**
// row: `n_rows x k x 4 B x m` of L1 traffic a layer - 377 MB at three rows
// against 31.5 MB of weights - which is what caps it at 55 % of the read ceiling
// there (126 us against a 68 us byte floor, 83 % at one row).
//
// Here each lane owns two output rows `gemv_rows_per_block` apart at the same
// `chunk_lane`, so one 16-value activation read serves both and the block covers
// 64 rows instead of 32. Each `(row, unit)` product is still `dot_q8_16_f32x`'s
// four-group order written as `decode_q8_16` + `dot_decoded_e4m3_4_f32x` (the
// same expression the shipped shared band's `q8_shared_unit<float>` uses),
// `fmaf` with the block scale from zero in ascending unit order, then
// `reduce_row_group` over the same eight lanes: every written word is the
// shipped launch's. Measured (24 distinct matrices, DRAM): **122.0 -> 83.2 us**
// at three rows (1.47x), 206.3 -> 121.5 at five (1.70x), and neutral at one.
template <int kRows, typename Scale>
__device__ __forceinline__ void q8_qsplit_f32x_shared_r_entry(
    const int8_t *__restrict__ w, const Scale *__restrict__ w_scale,
    const float *__restrict__ x, float *__restrict__ y_query,
    float *__restrict__ y_gate, int n, int k, int head_dim, int m,
    int row_stride) {
    const int span = gemv_rows_per_block * kRows;
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.y), span);
    if (slot.row >= n || m <= 0 || m > gemv_shared_tokens_max) {
        return;
    }
    const int units = k / 16;
    const int first_row = slot.row;
    float acc[kRows][gemv_shared_tokens_max];
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
#pragma unroll
        for (int t = 0; t < gemv_shared_tokens_max; ++t) {
            acc[j][t] = 0.0f;
        }
    }
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        float decoded[kRows][16];
        float block_scale[kRows];
#pragma unroll
        for (int j = 0; j < kRows; ++j) {
            const int row = first_row + j * gemv_rows_per_block;
            if (row < n) {
                const int8_t *w_row =
                    w + static_cast<size_t>(row) * static_cast<size_t>(k);
                const uint4 codes =
                    *reinterpret_cast<const uint4 *>(w_row + unit * 16);
                const Scale *s_row =
                    w_scale + static_cast<size_t>(row) *
                                  static_cast<size_t>(k / q8_block_elems);
                block_scale[j] =
                    q8_scale_value(s_row[unit / q8_units_per_block]);
                decode_q8_16(codes, decoded[j]);
            } else {
                block_scale[j] = 0.0f;
#pragma unroll
                for (int e = 0; e < 16; ++e) {
                    decoded[j][e] = 0.0f;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < gemv_shared_tokens_max; ++t) {
            if (t < m) {
                const float *column = x + static_cast<size_t>(t) *
                                              static_cast<size_t>(k) +
                                      unit * 16;
                float value[16];
#pragma unroll
                for (int e = 0; e < 16; ++e) {
                    value[e] = column[e];
                }
#pragma unroll
                for (int j = 0; j < kRows; ++j) {
                    const float partial =
                        dot_decoded_e4m3_4_f32x(decoded[j], value) +
                        dot_decoded_e4m3_4_f32x(decoded[j] + 4, value + 4) +
                        dot_decoded_e4m3_4_f32x(decoded[j] + 8, value + 8) +
                        dot_decoded_e4m3_4_f32x(decoded[j] + 12, value + 12);
                    acc[j][t] = fmaf(partial, block_scale[j], acc[j][t]);
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
        const int row = first_row + j * gemv_rows_per_block;
        if (row >= n) {
            continue;
        }
        // `n` is exactly `2 * heads * head_dim`, so the block index and the row
        // within it are exact divisions and no row lands in a padding block.
        const int block = row / head_dim;
        const int within = row % head_dim;
        float *target = ((block & 1) == 0) ? y_query : y_gate;
#pragma unroll
        for (int t = 0; t < gemv_shared_tokens_max; ++t) {
            if (t < m) {
                const float total = reduce_row_group(acc[j][t], slot.group_mask);
                if (slot.chunk_lane != 0) {
                    continue;
                }
                target[static_cast<size_t>(t) *
                           static_cast<size_t>(row_stride) +
                       static_cast<size_t>((block >> 1) * head_dim + within)] =
                    total;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_qsplit_f32x_shared_rows2(const int8_t *__restrict__ w,
                                 const float *__restrict__ w_scale,
                                 const float *__restrict__ x,
                                 float *__restrict__ y_query,
                                 float *__restrict__ y_gate, int n, int k,
                                 int head_dim, int m, int row_stride) {
    q8_qsplit_f32x_shared_r_entry<2, float>(w, w_scale, x, y_query, y_gate,
                                            n, k, head_dim, m, row_stride);
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_qsplit_f32x_shared_rows2_f16(const int8_t *__restrict__ w,
                                     const __half *__restrict__ w_scale,
                                     const float *__restrict__ x,
                                     float *__restrict__ y_query,
                                     float *__restrict__ y_gate, int n, int k,
                                     int head_dim, int m, int row_stride) {
    q8_qsplit_f32x_shared_r_entry<2, __half>(w, w_scale, x, y_query, y_gate,
                                             n, k, head_dim, m, row_stride);
}

// One q8 row against one **f32** activation row: the f32-activation family's
// accumulator, which is the shared expert's and every attention projection's.
// `RowAccF32x` is that family's row state, so this returns the same type the
// w8a16 kernels do and the entry points below cannot drift from it.
//
// `kRowsPerBlock` is the launch's row coverage, the same number
// `row_slot_at` is handed: `gemv_rows_per_block` for the full-width grid and
// `gemv_split_rows_per_block` for the split grid, whose only difference is
// which block an output row lands in.
template <typename Scale, int kRowsPerBlock = gemv_rows_per_block>
__device__ __forceinline__ RowAccF32x gemv_q8_row_acc_f32x(
    const int8_t *__restrict__ w,
    const Scale *__restrict__ w_scale,
    const float *__restrict__ x,
    int n, int k) {
    const RowSlot slot =
        row_slot_at(static_cast<int>(blockIdx.x), kRowsPerBlock);
    if (slot.row >= n) {
        return RowAccF32x{slot, 0.0f, false};
    }

    const int8_t *w_row =
        w + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
    const Scale *s_row = w_scale + static_cast<size_t>(slot.row) *
                                       static_cast<size_t>(k / q8_block_elems);
    const int units = k / 16;
    float acc = 0.0f;
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        // `gemv_q8_block`'s L2 prefetch: the next iteration's weight line and
        // block-scale line, two iterations ahead. This family's shapes are the
        // shortest of the decode GEMVs - `gemv_q8_pair_f32x` runs 20x2 and
        // 16x2 blocks, `gemv_q8_rows_f32x` 80 - so the stream is latency-bound
        // on the watt of warps the eight-lane row leaves it.
        const int ahead = unit + 2 * gemv_lanes_per_row;
        if (ahead < units) {
            const void *weight_line = w_row + ahead * 16;
            const void *scale_line = s_row + ahead / q8_units_per_block;
            asm volatile("prefetch.global.L2 [%0];\n" ::"l"(weight_line));
            asm volatile("prefetch.global.L2 [%0];\n" ::"l"(scale_line));
        }
        const uint4 codes = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        const float partial = dot_q8_16_f32x(codes, x + unit * 16);
        acc = fmaf(partial, q8_scale_value(s_row[unit / q8_units_per_block]),
                   acc);
    }

    return RowAccF32x{slot, reduce_row_group(acc, slot.group_mask), true};
}

// The **row-batched** f32-activation form: `m` f32 activation rows through one
// int8 weight matrix in one launch.
//
// The residual-injection tail is `gemv_q8_rows`'s: a one-token `out_proj` whose
// destination row is already f32 passes the injection and the kernel adds it
// after the store, so no `model_inject` follows the launch.
template <typename Scale>
__device__ __forceinline__ void q8_rows_f32x_entry(
    const int8_t *__restrict__ w, const Scale *__restrict__ w_scale,
    const float *__restrict__ x, float *__restrict__ y, int n, int k, int m,
    const int *__restrict__ x_rows, const int *__restrict__ y_rows,
    int y_row_stride, int y_first,
    const float *__restrict__ inject_weight, float *__restrict__ residual,
    float *__restrict__ block_f32, int streams, int hidden) {
    const int batch = static_cast<int>(blockIdx.y);
    if (batch >= m) {
        return;
    }

    const int source = (x_rows != nullptr) ? x_rows[batch] : batch;
    const RowAccF32x row = gemv_q8_row_acc_f32x<Scale>(
        w, w_scale,
        x + static_cast<size_t>(source) * static_cast<size_t>(k), n, k);
    if (!row.live) {
        return;
    }
    if (row.slot.chunk_lane == 0) {
        const size_t destination = (y_rows != nullptr)
                                       ? static_cast<size_t>(y_rows[batch]) *
                                             static_cast<size_t>(n)
                                       : static_cast<size_t>(batch) *
                                                 static_cast<size_t>(y_row_stride) +
                                             static_cast<size_t>(y_first);
        y[destination + row.slot.row] = row.total;
        gemv_inject_tail(inject_weight, residual, block_f32, streams, hidden,
                         y_first + row.slot.row, row.total);
    }
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_rows_f32x(const int8_t *__restrict__ w,
                  const float *__restrict__ w_scale,
                  const float *__restrict__ x,
                  float *__restrict__ y,
                  int n, int k, int m,
                  const int *__restrict__ x_rows,
                  const int *__restrict__ y_rows,
                  int y_row_stride, int y_first,
                  const float *__restrict__ inject_weight,
                  float *__restrict__ residual,
                  float *__restrict__ block_f32,
                  int streams, int hidden) {
    q8_rows_f32x_entry<float>(w, w_scale, x, y, n, k, m, x_rows, y_rows,
                              y_row_stride, y_first, inject_weight, residual,
                              block_f32, streams, hidden);
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_rows_f32x_f16(const int8_t *__restrict__ w,
                      const __half *__restrict__ w_scale,
                      const float *__restrict__ x,
                      float *__restrict__ y,
                      int n, int k, int m,
                      const int *__restrict__ x_rows,
                      const int *__restrict__ y_rows,
                      int y_row_stride, int y_first,
                      const float *__restrict__ inject_weight,
                      float *__restrict__ residual,
                      float *__restrict__ block_f32,
                      int streams, int hidden) {
    q8_rows_f32x_entry<__half>(w, w_scale, x, y, n, k, m, x_rows, y_rows,
                               y_row_stride, y_first, inject_weight, residual,
                               block_f32, streams, hidden);
}

// The **shared-band rows form** of the f32-activation int8 GEMV: two output
// rows a lane over the verify's `m` rows, the weight stream read once and each
// 16-value activation load reused for both rows. It is the f32-activation
// sibling of `gemv_q8_qsplit_f32x_shared_rows2` (its per-row arithmetic is
// `gemv_q8_row_acc_f32x`'s own: `dot_q8_16_f32x`'s four-group order, `fmaf`
// with the block scale in ascending unit order, `reduce_row_group` over the
// same eight lanes) for the wide `n` shapes of the verify's dense F32 path:
// the shared expert's `down` and the indexed attention's `o_proj` (both
// 2,560 rows), where the row-batched kernel reads its matrix once a row.
//
// The pair of entries is a grid/occupancy sibling of the row-batched
// `gemv_q8_rows_f32x_f16` for `tokens` 2..9 at `n > gemv.rows_split_max_n`:
// measured on eight cold matrices at rows 3 (`bench_f32x`), `o_proj`
// 2560x6144 73.92 -> 62.95 us and the shared `down` 2560x640 9.00 -> 7.87 us
// (rows 2: 51.63 -> 48.12 / 6.33 -> 5.93; rows 5: 119.41 -> 99.37 /
// 13.10 -> 11.93), every word identical to the row-batched launch.
template <typename Scale, int kWarps = gemv_warps_per_block>
__device__ __forceinline__ void q8_rows_f32x_shared_r2_entry(
    const int8_t *__restrict__ w, const Scale *__restrict__ w_scale,
    const float *__restrict__ x, float *__restrict__ y, int n, int k, int m,
    int y_row_stride, int y_first) {
    // `kWarps` warps put `kSpan = kWarps * gemv_rows_per_warp` rows in the
    // block's first layer and `row1` owns the same number again one span up, so
    // the block covers `2 * kSpan` output rows and `row_slot_at`'s second
    // argument - the block **stride** - is that doubled span.
    constexpr int kSpan = kWarps * gemv_rows_per_warp;
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.y), 2 * kSpan);
    if (slot.row >= n || m <= 0 || m > gemv_shared_tokens_max) {
        return;
    }
    const int units = k / 16;
    const int row0 = slot.row;
    const int row1 = slot.row + kSpan;
    const bool live1 = row1 < n;
    const int8_t *w0 = w + static_cast<size_t>(row0) * static_cast<size_t>(k);
    const int8_t *w1 =
        live1 ? w + static_cast<size_t>(row1) * static_cast<size_t>(k) : w0;
    const Scale *s0 = w_scale + static_cast<size_t>(row0) *
                                    static_cast<size_t>(k / q8_block_elems);
    const Scale *s1 =
        live1 ? w_scale + static_cast<size_t>(row1) *
                              static_cast<size_t>(k / q8_block_elems)
              : s0;
    float acc0[gemv_shared_tokens_max];
    float acc1[gemv_shared_tokens_max];
#pragma unroll
    for (int t = 0; t < gemv_shared_tokens_max; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 c0 = *reinterpret_cast<const uint4 *>(w0 + unit * 16);
        const uint4 c1 =
            live1 ? *reinterpret_cast<const uint4 *>(w1 + unit * 16) : c0;
        const float b0 = q8_scale_value(s0[unit / q8_units_per_block]);
        const float b1 =
            live1 ? q8_scale_value(s1[unit / q8_units_per_block]) : b0;
#pragma unroll
        for (int t = 0; t < gemv_shared_tokens_max; ++t) {
            if (t < m) {
                const float *column = x + static_cast<size_t>(t) *
                                              static_cast<size_t>(k) +
                                      unit * 16;
                float value[16];
#pragma unroll
                for (int e = 0; e < 16; ++e) {
                    value[e] = column[e];
                }
                acc0[t] = fmaf(dot_q8_16_f32x(c0, value), b0, acc0[t]);
                if (live1) {
                    acc1[t] = fmaf(dot_q8_16_f32x(c1, value), b1, acc1[t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < gemv_shared_tokens_max; ++t) {
        if (t < m) {
            const size_t base = static_cast<size_t>(t) *
                                    static_cast<size_t>(y_row_stride) +
                                static_cast<size_t>(y_first);
            const float total0 = reduce_row_group(acc0[t], slot.group_mask);
            if (slot.chunk_lane == 0) {
                y[base + row0] = total0;
            }
            if (live1) {
                const float total1 = reduce_row_group(acc1[t], slot.group_mask);
                if (slot.chunk_lane == 0) {
                    y[base + row1] = total1;
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_rows_f32x_shared_rows2(const int8_t *__restrict__ w,
                               const float *__restrict__ w_scale,
                               const float *__restrict__ x,
                               float *__restrict__ y, int n, int k, int m,
                               int y_row_stride, int y_first) {
    q8_rows_f32x_shared_r2_entry<float>(w, w_scale, x, y, n, k, m,
                                        y_row_stride, y_first);
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_rows_f32x_shared_rows2_f16(const int8_t *__restrict__ w,
                                   const __half *__restrict__ w_scale,
                                   const float *__restrict__ x,
                                   float *__restrict__ y, int n, int k, int m,
                                   int y_row_stride, int y_first) {
    q8_rows_f32x_shared_r2_entry<__half>(w, w_scale, x, y, n, k, m,
                                         y_row_stride, y_first);
}

// The **wave-aligned** entries of the same body: one warp (32 threads) and
// eight output rows a block instead of eight warps and sixty-four.
//
// The shipped 256-thread entry puts `n` 2,560 - the shared expert's `down` and
// the indexed attention's `o_proj` - on **40 blocks over 36 SMs**: 32 SMs run
// one block and 4 run two, so the launch takes the two-block SMs' time and
// lands at 50 % of the 474.3 GB/s ceiling (rows 3, `bench_grid`). The warp
// count is the same either way (`n / 8` warps, 8.9 a SM); what changes is the
// **balance**: 8-row blocks are 320 blocks over 36 SMs, 8 or 9 a SM.
//
// Measured on eight cold matrices (`bench_grid`, 100 iters, rows 2/3/5), every
// word identical to the row-batched launch:
//
//   shape          rows   shipped 64-row   wave-aligned 8-row   ratio
//   o_proj  2560   2      55.07 us         42.98 us             1.28x
//                  3      69.86 us         55.19 us             1.27x
//                  5     103.77 us         79.54 us             1.30x
//   shared_down    2       5.87 us          4.84 us             1.21x
//   (2560x640)     3       7.85 us          6.28 us             1.25x
//                  5      11.68 us          9.12 us             1.28x
//
// 94 registers a thread at 32 threads a block is 21 blocks a SM by the register
// file (the 256-thread form is 2), so the smaller block is not an occupancy
// trade: it is the same body, the same arithmetic and the same eight lanes a
// row, at a grid that fills the card.
extern "C" __global__ void __launch_bounds__(gemv_rows_per_warp * gemv_lanes_per_row)
gemv_q8_rows_f32x_shared_rows2_8(const int8_t *__restrict__ w,
                                 const float *__restrict__ w_scale,
                                 const float *__restrict__ x,
                                 float *__restrict__ y, int n, int k, int m,
                                 int y_row_stride, int y_first) {
    q8_rows_f32x_shared_r2_entry<float, 1>(w, w_scale, x, y, n, k, m,
                                           y_row_stride, y_first);
}

extern "C" __global__ void __launch_bounds__(gemv_rows_per_warp * gemv_lanes_per_row)
gemv_q8_rows_f32x_shared_rows2_8_f16(const int8_t *__restrict__ w,
                                     const __half *__restrict__ w_scale,
                                     const float *__restrict__ x,
                                     float *__restrict__ y, int n, int k,
                                     int m, int y_row_stride, int y_first) {
    q8_rows_f32x_shared_r2_entry<__half, 1>(w, w_scale, x, y, n, k, m,
                                            y_row_stride, y_first);
}

// The **split grid** of the f32-activation rows form: `gemv_split_rows_per_block`
// (eight) output rows a block on a 64-thread block, the grid the NVFP4 and BF16
// decode GEMVs already take for a small `n`.
//
// The rows form is latency-bound rather than byte-bound at the decode form's
// rows: its 640x6144 `out_proj` is 20 blocks of 256 threads on a 36-SM card, so
// 16 SMs idle and each block streams its 48 `uint4` units a lane with nothing
// behind them to hide the trip. Every per-row word is the full grid's - eight
// lanes a row, the same strided accumulator and `reduce_row_group`, and
// `row_slot_at` only decides which block a row belongs to - so the split grid is
// a pure grid change. Measured on 24 distinct matrices (no L2 reuse):
// `out_proj` 640x6144 at 3 rows **22.5 -> 13.3 us**, at 1 row 14.8 -> 12.4; `k`/`v`
// 512x2560 at 3 rows 10.0 -> 6.0 us, and the split form is flat in the row
// count where the full grid's is not.
template <typename Scale>
__device__ __forceinline__ void q8_rows_f32x_split_entry(
    const int8_t *__restrict__ w, const Scale *__restrict__ w_scale,
    const float *__restrict__ x, float *__restrict__ y, int n, int k, int m,
    const int *__restrict__ x_rows, const int *__restrict__ y_rows,
    int y_row_stride, int y_first,
    const float *__restrict__ inject_weight, float *__restrict__ residual,
    float *__restrict__ block_f32, int streams, int hidden) {
    const int batch = static_cast<int>(blockIdx.y);
    if (batch >= m) {
        return;
    }

    const int source = (x_rows != nullptr) ? x_rows[batch] : batch;
    const RowAccF32x row = gemv_q8_row_acc_f32x<Scale, gemv_split_rows_per_block>(
        w, w_scale,
        x + static_cast<size_t>(source) * static_cast<size_t>(k), n, k);
    if (!row.live) {
        return;
    }
    if (row.slot.chunk_lane == 0) {
        const size_t destination = (y_rows != nullptr)
                                       ? static_cast<size_t>(y_rows[batch]) *
                                             static_cast<size_t>(n)
                                       : static_cast<size_t>(batch) *
                                                 static_cast<size_t>(y_row_stride) +
                                             static_cast<size_t>(y_first);
        y[destination + row.slot.row] = row.total;
        gemv_inject_tail(inject_weight, residual, block_f32, streams, hidden,
                         y_first + row.slot.row, row.total);
    }
}

extern "C" __global__ void __launch_bounds__(gemv_split_threads)
gemv_q8_rows_f32x_split(const int8_t *__restrict__ w,
                        const float *__restrict__ w_scale,
                        const float *__restrict__ x, float *__restrict__ y,
                        int n, int k, int m,
                        const int *__restrict__ x_rows,
                        const int *__restrict__ y_rows,
                        int y_row_stride, int y_first,
                        const float *__restrict__ inject_weight,
                        float *__restrict__ residual,
                        float *__restrict__ block_f32,
                        int streams, int hidden) {
    q8_rows_f32x_split_entry<float>(w, w_scale, x, y, n, k, m, x_rows,
                                    y_rows, y_row_stride, y_first,
                                    inject_weight, residual, block_f32,
                                    streams, hidden);
}

extern "C" __global__ void __launch_bounds__(gemv_split_threads)
gemv_q8_rows_f32x_split_f16(const int8_t *__restrict__ w,
                            const __half *__restrict__ w_scale,
                            const float *__restrict__ x,
                            float *__restrict__ y, int n, int k, int m,
                            const int *__restrict__ x_rows,
                            const int *__restrict__ y_rows,
                            int y_row_stride, int y_first,
                            const float *__restrict__ inject_weight,
                            float *__restrict__ residual,
                            float *__restrict__ block_f32,
                            int streams, int hidden) {
    q8_rows_f32x_split_entry<__half>(w, w_scale, x, y, n, k, m, x_rows,
                                     y_rows, y_row_stride, y_first,
                                     inject_weight, residual, block_f32,
                                     streams, hidden);
}

// The interleaved-block entry's body: one row's accumulator, then its parity
// rule and destination. `Scale` is the only thing the two widths differ by.
template <typename Scale>
__device__ __forceinline__ void q8_qsplit_f32x_entry(
    const int8_t *__restrict__ w, const Scale *__restrict__ w_scale,
    const float *__restrict__ x, float *__restrict__ y_query,
    float *__restrict__ y_gate, int n, int k, int head_dim) {
    const RowAccF32x row = gemv_q8_row_acc_f32x<Scale>(w, w_scale, x, n, k);
    if (!row.live) {
        return;
    }
    if (row.slot.chunk_lane != 0) {
        return;
    }
    // `n` is exactly `2 * heads * head_dim`, so the block index and the row
    // within it are exact divisions and no row can land in a padding block.
    const int block = row.slot.row / head_dim;
    const int within = row.slot.row % head_dim;
    float *target = ((block & 1) == 0) ? y_query : y_gate;
    target[(block >> 1) * head_dim + within] = row.total;
}

template <typename Scale>
__device__ __forceinline__ void q8_qsplit_f32x_rows_entry(
    const int8_t *__restrict__ w, const Scale *__restrict__ w_scale,
    const float *__restrict__ x, float *__restrict__ y_query,
    float *__restrict__ y_gate, int n, int k, int head_dim, int m,
    int row_stride) {
    const int batch = static_cast<int>(blockIdx.y);
    if (batch >= m) {
        return;
    }
    const RowAccF32x row = gemv_q8_row_acc_f32x<Scale>(
        w, w_scale,
        x + static_cast<size_t>(batch) * static_cast<size_t>(k), n, k);
    if (!row.live) {
        return;
    }
    if (row.slot.chunk_lane != 0) {
        return;
    }
    const int block = row.slot.row / head_dim;
    const int within = row.slot.row % head_dim;
    float *target = ((block & 1) == 0) ? y_query : y_gate;
    target[static_cast<size_t>(batch) * static_cast<size_t>(row_stride) +
           static_cast<size_t>((block >> 1) * head_dim + within)] = row.total;
}

// The **interleaved-block** form of the int8 f32-activation family: one launch
// for every row block of a weight matrix whose rows are `head_dim`-row blocks of
// two different destinations, in the order `(((query, gate) per head))` -
// `gemv_fp8_qsplit_f32x`'s grid, parity rule and store over a **Q8** weight's
// int8 codes and per-block scales.
//
// Why it exists: on a Q8 checkpoint `exec.zig`'s `projectQHeads` has no grouped
// arm - the `.fp8` branch's one-launch split is not reached - so the decode step
// issued one launch per (head, half), 48 a layer for a 12288x2560 `q_proj` and
// an 8-block grid each: 697 us a layer at 76 GB/s against the 343 GB/s the GDN
// sibling reads a weight of the same kind at. Every one of those launches is the
// *same* arithmetic over a different row block of one matrix, and the rows are
// contiguous, so no descriptor table is needed.
//
// The arithmetic is `gemv_q8_row_acc_f32x`'s unchanged, so every word is the
// per-head launch's word for the same row (`the interleaved-block int8 gemv is
// bit-identical to one launch per head and half`). Only the store's address is
// the caller's.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_qsplit_f32x(const int8_t *__restrict__ w,
                    const float *__restrict__ w_scale,
                    const float *__restrict__ x,
                    float *__restrict__ y_query,
                    float *__restrict__ y_gate,
                    int n, int k, int head_dim) {
    q8_qsplit_f32x_entry<float>(w, w_scale, x, y_query, y_gate, n, k,
                                head_dim);
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_qsplit_f32x_f16(const int8_t *__restrict__ w,
                        const __half *__restrict__ w_scale,
                        const float *__restrict__ x,
                        float *__restrict__ y_query,
                        float *__restrict__ y_gate,
                        int n, int k, int head_dim) {
    q8_qsplit_f32x_entry<__half>(w, w_scale, x, y_query, y_gate, n, k,
                                 head_dim);
}

// The **row-batched** form of `gemv_q8_qsplit_f32x`: `m` f32 activation rows
// over the interleaved `q_proj`, each row's blocks into its own `[m][width]`
// destination rows. The block's arithmetic is `gemv_q8_row_acc_f32x`'s
// unchanged - the same row slot, unit order, block scale and butterfly - so a
// word is the single-row launch's word for the same row
// (`the interleaved-block int8 gemv is bit-identical to one launch per head
// and half`), and `blockIdx.y` is only which row of the batch it belongs to.
//
// Why it exists: at a `k + 1`-row verify `projectQHeads` has no grouped arm
// for more than one row, so it issued one `gemv_q8_rows_f32x` per (head, half)
// - 48 launches of an 8-block grid a layer at two rows, 153 launches and
// 2.10 ms of rank 0's device time in the whole two-row verify. One launch
// covers the matrix over every row, and the destination row is
// `batch * row_stride + head * head_dim + within` where `row_stride` is the
// `[m][width]` accumulator's own width.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_qsplit_f32x_rows(const int8_t *__restrict__ w,
                         const float *__restrict__ w_scale,
                         const float *__restrict__ x,
                         float *__restrict__ y_query,
                         float *__restrict__ y_gate,
                         int n, int k, int head_dim, int m, int row_stride) {
    q8_qsplit_f32x_rows_entry<float>(w, w_scale, x, y_query, y_gate, n, k,
                                     head_dim, m, row_stride);
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_qsplit_f32x_rows_f16(const int8_t *__restrict__ w,
                             const __half *__restrict__ w_scale,
                             const float *__restrict__ x,
                             float *__restrict__ y_query,
                             float *__restrict__ y_gate,
                             int n, int k, int head_dim, int m,
                             int row_stride) {
    q8_qsplit_f32x_rows_entry<__half>(w, w_scale, x, y_query, y_gate, n, k,
                                      head_dim, m, row_stride);
}

// The pair entry's body: the half selector, the accumulator and the store, over
// whichever scale width the layout carries.
template <typename Scale>
__device__ __forceinline__ void q8_pair_f32x_entry(
    const int8_t *__restrict__ w_first, const Scale *__restrict__ s_first,
    float *__restrict__ y_first, const int8_t *__restrict__ w_second,
    const Scale *__restrict__ s_second, float *__restrict__ y_second,
    __nv_bfloat16 *__restrict__ y_second_bf16, const float *__restrict__ x,
    int n, int k) {
    const bool second = blockIdx.y != 0;
    const int8_t *w = second ? w_second : w_first;
    const Scale *w_scale = second ? s_second : s_first;
    float *y = second ? y_second : y_first;
    const RowAccF32x row = gemv_q8_row_acc_f32x<Scale>(w, w_scale, x, n, k);
    if (!row.live) {
        return;
    }
    if (row.slot.chunk_lane == 0) {
        y[row.slot.row] = row.total;
        if (second && y_second_bf16 != nullptr) {
            y_second_bf16[row.slot.row] = __float2bfloat16_rn(row.total);
        }
    }
}

template <typename Scale, int kRowsPerBlock = gemv_rows_per_block>
__device__ __forceinline__ void q8_pair_f32x_rows_entry(
    const int8_t *__restrict__ w_first, const Scale *__restrict__ s_first,
    float *__restrict__ y_first, const int8_t *__restrict__ w_second,
    const Scale *__restrict__ s_second, float *__restrict__ y_second,
    const float *__restrict__ x, int n, int k, int m, int row_stride) {
    const bool second = blockIdx.y != 0;
    const int batch = static_cast<int>(blockIdx.z);
    if (batch >= m) {
        return;
    }
    const int8_t *w = second ? w_second : w_first;
    const Scale *w_scale = second ? s_second : s_first;
    float *y = second ? y_second : y_first;
    const RowAccF32x row = gemv_q8_row_acc_f32x<Scale, kRowsPerBlock>(
        w, w_scale, x + static_cast<size_t>(batch) * static_cast<size_t>(k), n, k);
    if (!row.live) {
        return;
    }
    if (row.slot.chunk_lane == 0) {
        y[static_cast<size_t>(batch) * static_cast<size_t>(row_stride) +
          row.slot.row] = row.total;
    }
}

// The **pair** form of the int8 f32-activation family: two different Q8 weight
// matrices over one activation row in one launch - `gemv_fp8_pair_f32x`'s grid,
// half selector and store over a Q8 weight's int8 codes and per-block scales.
//
// Why it exists: `exec.zig`'s `denseF32RowPair` has a one-launch arm for an E4M3
// checkpoint's `k`/`v` (and the shared expert's `gate`/`up`) only, so on the
// shipped Q8 checkpoint the decode step still issued two launches for the two
// 512x2560 attention projections that read the same activation row and nothing
// orders against each other. Both halves are the single-matrix launch's own
// grid, so a row's word is that launch's word for the row: the arithmetic is
// `gemv_q8_row_acc_f32x`'s unchanged
// (`the paired int8 f32x gemv is bit-identical to two single-matrix launches`).
// The second half's bf16 copy, when the caller names one: the attention step's
// value projection is staged bf16 for the cache append, and the word
// `model_cast_f32_bf16` rounds out of `y_second` is `__float2bfloat16_rn` of the
// value the thread already holds, so the cast is this launch's tail instead of a
// kernel after it. Null writes nothing.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_pair_f32x(const int8_t *__restrict__ w_first,
                  const float *__restrict__ s_first,
                  float *__restrict__ y_first,
                  const int8_t *__restrict__ w_second,
                  const float *__restrict__ s_second,
                  float *__restrict__ y_second,
                  __nv_bfloat16 *__restrict__ y_second_bf16,
                  const float *__restrict__ x,
                  int n, int k) {
    q8_pair_f32x_entry<float>(w_first, s_first, y_first, w_second, s_second,
                              y_second, y_second_bf16, x, n, k);
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_pair_f32x_f16(const int8_t *__restrict__ w_first,
                      const __half *__restrict__ s_first,
                      float *__restrict__ y_first,
                      const int8_t *__restrict__ w_second,
                      const __half *__restrict__ s_second,
                      float *__restrict__ y_second,
                      __nv_bfloat16 *__restrict__ y_second_bf16,
                      const float *__restrict__ x,
                      int n, int k) {
    q8_pair_f32x_entry<__half>(w_first, s_first, y_first, w_second, s_second,
                               y_second, y_second_bf16, x, n, k);
}

// The shared expert's gate and up projections and `moe_silu_mul` in one
// launch. Each row has two eight-lane groups in one warp: the first group is
// gate and the second up. Each group runs `gemv_q8_row_acc_f32x`'s unit loop,
// L2 prefetch, block-scale `fmaf` order and reduction butterfly unchanged;
// `lane ^ 8` exchanges the two totals inside that warp. The epilogue is
// `moe_silu_mul`'s `x / (1 + expf(-x))` expression. Only `act` is written;
// the intermediate `[gate | up]` rows never reach global memory. Dead rows
// still join the full-warp shuffle, so a partial row block has no divergent
// shuffle or barrier.
template <typename Scale>
__device__ __forceinline__ void q8_pair_f32x_silu_entry(
    const int8_t *__restrict__ w_first, const Scale *__restrict__ s_first,
    const int8_t *__restrict__ w_second, const Scale *__restrict__ s_second,
    float *__restrict__ act, const float *__restrict__ x, int n, int k) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row_in_warp = lane >> 4;
    const bool second = (lane & 8) != 0;
    const int chunk_lane = lane & 7;
    const int group_base = lane - chunk_lane;
    const uint32_t group_mask = 0xffu << group_base;
    const int row = static_cast<int>(blockIdx.x) *
                        gemv_pair_silu_rows_per_block +
                    warp * 2 + row_in_warp;

    float acc = 0.0f;
    if (row < n) {
        const int8_t *w = second ? w_second : w_first;
        const Scale *s = second ? s_second : s_first;
        const int8_t *w_row =
            w + static_cast<size_t>(row) * static_cast<size_t>(k);
        const Scale *s_row =
            s + static_cast<size_t>(row) *
                    static_cast<size_t>(k / q8_block_elems);
        const int units = k / 16;
        for (int unit = chunk_lane; unit < units;
             unit += gemv_lanes_per_row) {
            const int ahead = unit + 2 * gemv_lanes_per_row;
            if (ahead < units) {
                const void *weight_line = w_row + ahead * 16;
                const void *scale_line = s_row + ahead / q8_units_per_block;
                asm volatile("prefetch.global.L2 [%0];\n" ::"l"(weight_line));
                asm volatile("prefetch.global.L2 [%0];\n" ::"l"(scale_line));
            }
            const uint4 codes =
                *reinterpret_cast<const uint4 *>(w_row + unit * 16);
            const float partial = dot_q8_16_f32x(codes, x + unit * 16);
            acc = fmaf(partial,
                       q8_scale_value(s_row[unit / q8_units_per_block]), acc);
        }
    }

    const float total = reduce_row_group(acc, group_mask);
    const float other_total = __shfl_sync(0xffffffffu, total, lane ^ 8);
    if (row < n && !second && chunk_lane == 0) {
        act[row] = silu_gate_up(total) * other_total;
    }
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_pair_f32x_silu(const int8_t *__restrict__ w_first,
                       const float *__restrict__ s_first,
                       const int8_t *__restrict__ w_second,
                       const float *__restrict__ s_second,
                       float *__restrict__ act, const float *__restrict__ x,
                       int n, int k) {
    q8_pair_f32x_silu_entry<float>(w_first, s_first, w_second, s_second, act,
                                   x, n, k);
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_pair_f32x_silu_f16(const int8_t *__restrict__ w_first,
                           const __half *__restrict__ s_first,
                           const int8_t *__restrict__ w_second,
                           const __half *__restrict__ s_second,
                           float *__restrict__ act, const float *__restrict__ x,
                           int n, int k) {
    q8_pair_f32x_silu_entry<__half>(w_first, s_first, w_second, s_second, act,
                                    x, n, k);
}

// The **row-batched** form of `gemv_q8_pair_f32x`: two equal-shape Q8
// projections over `m` f32 activation rows in one launch - the `k + 1`-row
// verify form of the shared expert's `gate`/`up` pair.
//
// `blockIdx.y` is still the half and `blockIdx.z` is the row, so each half's
// grid is the single-row pair's own and a word is that launch's word for the
// same (row, half) (`the row-batched paired int8 gemv is bit-identical to one
// launch a row`, gemv.zig). A destination is `y_first` / `y_second` (already
// offset into the caller's row, as the shared expert's `[gate | up]` halves
// are) at `batch * row_stride`.
//
// Why it exists: at a `k + 1`-row verify `denseF32RowPair` has the one-launch
// arm for one token only, so the shared expert issued one pair launch a row -
// 56 of them for rank 0's fourteen layers at four rows.
extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_pair_f32x_rows(const int8_t *__restrict__ w_first,
                       const float *__restrict__ s_first,
                       float *__restrict__ y_first,
                       const int8_t *__restrict__ w_second,
                       const float *__restrict__ s_second,
                       float *__restrict__ y_second,
                       const float *__restrict__ x,
                       int n, int k, int m, int row_stride) {
    q8_pair_f32x_rows_entry<float>(w_first, s_first, y_first, w_second,
                                   s_second, y_second, x, n, k, m,
                                   row_stride);
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_pair_f32x_rows_f16(const int8_t *__restrict__ w_first,
                           const __half *__restrict__ s_first,
                           float *__restrict__ y_first,
                           const int8_t *__restrict__ w_second,
                           const __half *__restrict__ s_second,
                           float *__restrict__ y_second,
                           const float *__restrict__ x,
                           int n, int k, int m, int row_stride) {
    q8_pair_f32x_rows_entry<__half>(w_first, s_first, y_first, w_second,
                                    s_second, y_second, x, n, k, m,
                                    row_stride);
}

// The **split grid** of the row-batched pair: `gemv_split_rows_per_block`
// (eight) output rows a block on a 64-thread block, the grid the attention's
// `k`/`v`/`out` rows launches take.
//
// The shared expert's `gate`/`up` pair is the one small-`n` pair: 640 rows a
// half, so the whole-block grid is `gridRows(640, 32) = 20` blocks in x per
// (half, row). The split grid is a pure grid change - `row_slot_at` decides only
// which block an output row lands in - so every word is the whole-block launch's
// (pinned by `the split paired int8 rows gemv is bit-identical to the
// whole-block grid`). Measured on 24 distinct matrices at n=640, k=2560:
// 10.9/14.4/18.4/26.4 us (whole-block) against **9.4/12.0/16.3/25.3 us** at rows
// 1/2/3/5, i.e. 1.16x/1.20x/1.12x/1.05x; at n=2560 the same grid measures
// 1.01-1.02x (the whole-block grid is already 80 blocks in x there), which is
// what `gemv.rows_split_max_n` bounds.
//
// The weight-once shared band of the pair (`gemv_q8_shared_accum`) was benched
// beside it and **loses at this shape** - 25.4 us at three rows against 18.4 for
// the whole-block grid and 16.3 for this one - because the pair's 40 blocks are
// too few for the card; it wins only at n=2560 (1.35x at two rows, 1.20x at
// three). That is W16-ATTNROW's `out_proj` finding again on a pair.
extern "C" __global__ void __launch_bounds__(gemv_split_threads)
gemv_q8_pair_f32x_rows_split(const int8_t *__restrict__ w_first,
                             const float *__restrict__ s_first,
                             float *__restrict__ y_first,
                             const int8_t *__restrict__ w_second,
                             const float *__restrict__ s_second,
                             float *__restrict__ y_second,
                             const float *__restrict__ x,
                             int n, int k, int m, int row_stride) {
    q8_pair_f32x_rows_entry<float, gemv_split_rows_per_block>(
        w_first, s_first, y_first, w_second, s_second, y_second, x, n, k, m,
        row_stride);
}

extern "C" __global__ void __launch_bounds__(gemv_split_threads)
gemv_q8_pair_f32x_rows_split_f16(const int8_t *__restrict__ w_first,
                                 const __half *__restrict__ s_first,
                                 float *__restrict__ y_first,
                                 const int8_t *__restrict__ w_second,
                                 const __half *__restrict__ s_second,
                                 float *__restrict__ y_second,
                                 const float *__restrict__ x,
                                 int n, int k, int m, int row_stride) {
    q8_pair_f32x_rows_entry<__half, gemv_split_rows_per_block>(
        w_first, s_first, y_first, w_second, s_second, y_second, x, n, k, m,
        row_stride);
}

// Body of the token-tiled f32-activation entry point: the weight row set on the
// grid, the token in the inner loop, the block scale applied per unit as the
// row-batched form does.
template <typename Scale>
__device__ __forceinline__ void gemv_q8_rows_tiled_block_f32x(
    const int8_t *__restrict__ w,
    const Scale *__restrict__ w_scale,
    const float *__restrict__ x,
    float *__restrict__ y,
    int n, int k, int m,
    const int *offsets,
    const int *__restrict__ y_rows,
    int y_row_stride, int y_first) {
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.y),
                                     gemv_rows_per_block);
    if (slot.row >= n) {
        return;
    }

    const int8_t *w_row =
        w + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
    const Scale *s_row = w_scale + static_cast<size_t>(slot.row) *
                                       static_cast<size_t>(k / q8_block_elems);
    const int units = k / 16;
    float acc[gemv_tile_tokens];
#pragma unroll
    for (int t = 0; t < gemv_tile_tokens; ++t) {
        acc[t] = 0.0f;
    }

    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        float weight[16];
        decode_q8_16(packed, weight);
        const float block_scale =
            q8_scale_value(s_row[unit / q8_units_per_block]);
#pragma unroll
        for (int t = 0; t < gemv_tile_tokens; ++t) {
            const float *column = x + offsets[t] + unit * 16;
            const float partial =
                dot_decoded_e4m3_4_f32x(weight, column) +
                dot_decoded_e4m3_4_f32x(weight + 4, column + 4) +
                dot_decoded_e4m3_4_f32x(weight + 8, column + 8) +
                dot_decoded_e4m3_4_f32x(weight + 12, column + 12);
            acc[t] = fmaf(partial, block_scale, acc[t]);
        }
    }

    const int token0 = static_cast<int>(blockIdx.x) * gemv_tile_tokens;
#pragma unroll
    for (int t = 0; t < gemv_tile_tokens; ++t) {
        const float total = reduce_row_group(acc[t], slot.group_mask);
        const int token = token0 + t;
        if (slot.chunk_lane == 0 && token < m) {
            const size_t destination = (y_rows != nullptr)
                                           ? static_cast<size_t>(y_rows[token]) *
                                                 static_cast<size_t>(n)
                                           : static_cast<size_t>(token) *
                                                     static_cast<size_t>(y_row_stride) +
                                                 static_cast<size_t>(y_first);
            y[destination + slot.row] = total;
        }
    }
}

// The prefill form of the f32-activation q8 family, and its f16-scale sibling.
template <typename Scale>
__device__ __forceinline__ void q8_rows_tiled_f32x_entry(
    const int8_t *__restrict__ w, const Scale *__restrict__ w_scale,
    const float *__restrict__ x, float *__restrict__ y, int n, int k, int m,
    const int *__restrict__ x_rows, const int *__restrict__ y_rows,
    int y_row_stride, int y_first) {
    __shared__ int offsets[gemv_tile_tokens];

    fill_token_offsets(offsets, x_rows,
                       static_cast<int>(blockIdx.x) * gemv_tile_tokens, m, k);
    __syncthreads();
    gemv_q8_rows_tiled_block_f32x<Scale>(w, w_scale, x, y, n, k, m, offsets,
                                         y_rows, y_row_stride, y_first);
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_rows_tiled_f32x(const int8_t *__restrict__ w,
                        const float *__restrict__ w_scale,
                        const float *__restrict__ x,
                        float *__restrict__ y,
                        int n, int k, int m,
                        const int *__restrict__ x_rows,
                        const int *__restrict__ y_rows,
                        int y_row_stride, int y_first) {
    q8_rows_tiled_f32x_entry<float>(w, w_scale, x, y, n, k, m, x_rows,
                                    y_rows, y_row_stride, y_first);
}

extern "C" __global__ void __launch_bounds__(gemv_block_threads)
gemv_q8_rows_tiled_f32x_f16(const int8_t *__restrict__ w,
                            const __half *__restrict__ w_scale,
                            const float *__restrict__ x,
                            float *__restrict__ y,
                            int n, int k, int m,
                            const int *__restrict__ x_rows,
                            const int *__restrict__ y_rows,
                            int y_row_stride, int y_first) {
    q8_rows_tiled_f32x_entry<__half>(w, w_scale, x, y, n, k, m, x_rows,
                                     y_rows, y_row_stride, y_first);
}

// ---------------------------------------------------------------------------
// The **int8 tensor-core** form of the q8 family (I-147).
//
// The FFMA forms above decode a `uint4` of 16 codes into a `float weight[16]`
// and run four four-term FFMA chains per unit, so every product is a scalar FMA
// on the FFMA pipe. That is what the int8 dense arm's **7.59 % wall** against
// the e4m3 arm costs at the shared expert's three shapes: e4m3 has had a
// tensor-core tile since I-133/I-135 and `.q8` had none, which is the whole of
// the gap (`issue-147-int8-dense-kernel.md`).
//
// The arithmetic below is `kernels/expert_int8_mma.cu`'s, at a dense shape:
//
// * `mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32`, whose k is 16
//   exactly, so one MMA never straddles a weight block. The int32 accumulation
//   is exact - a 32-element block of |code| <= 127 sums to at most 516,128,
//   seven orders inside int32 - so `satfinite` cannot clamp anything.
// * One scale multiply per **32**-element block, *after* the int32
//   accumulator: `dense_int8.block_elements` for the weight and `Q8_1`'s block
//   for the activation, and the two coincide, so one shared stage is one block
//   and the inner loop flushes its int32 accumulators once per stage.
// * The activation quantiser is `expert_int8.quantizeActivationRow`'s:
//   `scale = amax / 127`, `round(x / scale)` half away from zero, and a block
//   of zeros gets `scale = 1` so a zero stays zero.
//
// **It is not bit-identical to `gemv_q8_rows_tiled_f32x`, and it cannot be.**
// That kernel's activation operand is the **f32 itself** (w8a16); this one's is
// the Q8_1 code. int8 x int8 -> int32 is exact, so every rounding here is the
// activation's: `|x - quantise(x)| <= a_scale / 2 = amax / 254`, and the
// product's relative error is `a_scale / (2 * sqrt(3) * rms(x))`, i.e. of order
// 5e-3 for a 32-element block whose amax is ~2.5 rms. The weight operand is
// exact (an int8 code is an int8, and its block scale is folded after the
// accumulator in f32 exactly as the FFMA tile folds it) and the accumulation is
// integer, so nothing else contributes.
//
// Tile: 64 output rows x 64 activation rows, four warps in a 2x2 arrangement,
// each owning 32x32 = 4x4 MMA tiles - the tile the expert kernel measures at
// 26.8 TFLOP/s, minus its 4-bit widening and with one accumulator flush per 32
// instead of two per 16.
// ---------------------------------------------------------------------------

// MMA shapes. Properties of the ISA, not tuning knobs.
static constexpr int q8_mma_m = 8;
static constexpr int q8_mma_n = 8;
static constexpr int q8_mma_k = 16;

/// Output rows and activation rows one block owns.
static constexpr int q8_mma_rows = 64;
static constexpr int q8_mma_tokens = 64;

/// Contracted elements one shared stage holds: **one weight block and one
/// activation block**, which is why the stage can flush once.
static constexpr int q8_mma_stage_k = q8_block_elems;

/// The shared row stride: the stage depth plus sixteen bytes.
///
/// A fragment load reads `row * stride + quad` words, eight rows (`group`) at a
/// time and four words a row, so the 32 lanes of a warp hit disjoint banks only
/// when `stride / 4` is odd: 8 rows x 4 words is the whole bank set, and a
/// stride of 9 words (36 B) or 8 words (32 B) wraps it onto itself. 12 words
/// (48 B) is the smallest such stride, and it keeps every 16 B half-row 16 B
/// aligned.
///
/// Measured on `tools/bench/gemv_gdn_projections.cu ship 20 --tokens 2048`,
/// `ncu` on one `gemv_q8_rows_mma32_batched` launch, this tree:
///
///   stride     ld conflicts    shared wavefronts   l1tex %   tile ms
///   36 B        26,284,474         106.37e6         69.02     4.950
///   48 B           102,791          78.40e6         60.32     4.738
///
/// 1.045x on the layer-slice tile, 72 registers and 7 blocks a SM unchanged,
/// and the 38,797,312 output words are byte-identical to the 36 B stride's.
/// The remaining store conflicts (14.99e6) are structural at this stride: 16
/// rows of a warp can never cover 32 disjoint banks with two 16 B halves.
static constexpr int q8_mma_row = q8_mma_stage_k + 16;

/// Four warps in a 2x2 arrangement, each owning 32x32 of the tile.
static constexpr int q8_mma_warp_threads = 32;
static constexpr int q8_mma_warps = 4;
static constexpr int q8_mma_threads = q8_mma_warps * q8_mma_warp_threads;
static constexpr int q8_mma_rows_per_warp = 32;
static constexpr int q8_mma_columns_per_warp = 32;
static constexpr int q8_mma_tiles = q8_mma_rows_per_warp / q8_mma_m;

/// Row tiles one warp owns when its MMA is the **K-32** int8 form: the same 32
/// rows, split 16 at a time instead of 8, so a warp issues 8 MMA instructions
/// per activation block in place of 32 and every one of them contracts a whole
/// `q8_block_elems` (32) instead of half of it.
static constexpr int q8_mma_wide_rows = 16;
static constexpr int q8_mma_wide_tiles = q8_mma_rows_per_warp / q8_mma_wide_rows;
static_assert(q8_mma_wide_tiles * 2 == q8_mma_tiles,
              "a wide row tile covers two narrow ones");
static_assert(q8_mma_stage_k == 32,
              "the K-32 form reads one whole activation block per instruction");

/// Activation rows one stage copy covers per row: a stage is 32 elements, and
/// 128 threads x 16 elements is 64 rows x 32 exactly.
static constexpr int q8_mma_elements_per_thread = 16;

static_assert(q8_mma_stage_k == 32, "one stage is one activation block");
static_assert(q8_mma_tokens * q8_mma_stage_k ==
                  q8_mma_threads * q8_mma_elements_per_thread,
              "one 16-element slice of every row per thread");
static_assert(q8_mma_rows * q8_mma_stage_k == q8_mma_threads * 16,
              "one 16-byte weight load per thread");
static_assert(q8_mma_stage_k == 2 * q8_mma_k,
              "two whole MMA steps per block");
static_assert(q8_mma_rows_per_warp % q8_mma_m == 0,
              "the warp's rows are whole MMA tiles");
static_assert(q8_mma_columns_per_warp % q8_mma_n == 0,
              "the warp's columns are whole MMA tiles");
static_assert(q8_mma_row % 4 == 0, "4 B alignment of a shared row");

/// The shared state one block needs: the two operand tiles of the stage in
/// flight, and one scale per row of each tile - one per 32-element block, which
/// is the whole stage.
struct Q8MmaTiles {
    int8_t activations[q8_mma_tokens * q8_mma_row];
    int8_t weights[q8_mma_rows * q8_mma_row];
    float activation_scales[q8_mma_tokens];
    float weight_scales[q8_mma_rows];
};

/// One `Q8_1` activation plane, already quantised: `codes` is `[rows][k]` int8
/// and `scales` is `[rows][k / 32]` f32, `int8_mma.launchQuantizeRows`'s layout.
/// The tile reads it instead of quantising on the fly, which is the whole of the
/// difference between the two arms (I-147b).
struct Q8MmaPlane {
    const int8_t *codes;
    const float *scales;
};

/// One `mma.sync.aligned.m8n8k16` int8 step, accumulating in place. Fragment
/// layout, the same one `expert_int8_mma.cu` confirmed against the CPU
/// reference (`tools/bench/mma_price.cu`): with `group = lane >> 2` and
/// `quad = lane & 3`,
///   A: one .b32 = 4 int8 at row `group`, contracted `quad*4 + {0..3}`
///   B: one .b32 = 4 int8 at column `group`, contracted `quad*4 + {0..3}`
///   C: two .s32 at row `group`, columns `quad*2 + {0,1}`
///
/// That is **1,024 MAC a instruction**. `q8_mma32_step` below is the same
/// arithmetic at four times the width on the same tensor pipe, and it is what
/// `q8_mma_tile<..., Wide>` issues when the dense MMA selector asks for it.
__device__ __forceinline__ void q8_mma_step(int32_t (&accumulator)[2],
                                            uint32_t a, uint32_t b) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(accumulator[0]), "+r"(accumulator[1])
        : "r"(a), "r"(b));
}

/// One `mma.sync.aligned.m16n8k32` int8 step, accumulating in place: **4,096
/// MAC a instruction**, the family's full width, at the same issue rate as
/// `q8_mma_step` (measured: 54.33 TF for `m8n8k16` against 219.37 TF for
/// `m16n8k32`, both 0.248 MMA/SM/clock, `tools/bench/mma_family_rate.cu`).
///
/// Fragment layout, with `group = lane >> 2` and `quad = lane & 3`:
///   A: four .b32 = 16 int8 - rows `group` and `group + 8`, each at the
///      contracted columns `quad*4 + {0..3}` (registers 0 and 1) and
///      `16 + quad*4 + {0..3}` (registers 2 and 3)
///   B: two .b32 = 8 int8 at column `group`, contracted `quad*4 + {0..3}` and
///      `16 + quad*4 + {0..3}`
///   C: four .s32 - rows `group` and `group + 8`, columns `quad*2 + {0,1}`
///
/// The accumulator arguments are passed as the caller's own registers in the
/// `block_sums[2*wide][ni]` / `block_sums[2*wide + 1][ni]` slots, so the K-32
/// form fills exactly the two narrow tiles' int32 accumulators and the epilogue
/// below is unchanged - one f32 fold per 32-element block, in the block's k
/// order, which is what makes the two widths bit-identical rather than merely
/// close.
__device__ __forceinline__ void q8_mma32_step(int32_t &low0, int32_t &low1,
                                              int32_t &high0, int32_t &high1,
                                              uint32_t a0, uint32_t a1,
                                              uint32_t a2, uint32_t a3,
                                              uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(low0), "+r"(low1), "+r"(high0), "+r"(high1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/// One activation value as the f32 the quantiser reads: the f32 itself, or a
/// BF16 widened exactly (a left shift of the bit pattern).
__device__ __forceinline__ float q8_mma_source(const float *row, int index) {
    return row[index];
}

__device__ __forceinline__ float q8_mma_source(const __nv_bfloat16 *row,
                                               int index) {
    return __bfloat162float(row[index]);
}

/// One product word at this family's destination: the f32 accumulator, or the
/// one BF16 rounding `gemv_q8_rows` writes.
__device__ __forceinline__ void q8_mma_store(float *destination, int index,
                                             float value) {
    destination[index] = value;
}

__device__ __forceinline__ void q8_mma_store(__nv_bfloat16 *destination,
                                             int index, float value) {
    destination[index] = __float2bfloat16(value);
}

/// Stages one 32-element contraction block: `q8_mma_tokens` activation rows
/// quantised to Q8_1, and `q8_mma_rows` weight rows copied as the int8 codes
/// they already are.
///
/// A thread owns 16 elements of one row - half a block - so the block's amax is
/// a two-lane shuffle and the two lanes that share a row are adjacent inside one
/// warp. A row past `rows_live` is staged as zeros with a zero scale, and its
/// product is never written.
template <typename Source, typename Scale>
__device__ __forceinline__ void q8_mma_stage(Q8MmaTiles &tiles,
                                             const Source *__restrict__ x,
                                             const int *rows, int rows_live,
                                             const int8_t *__restrict__ w,
                                             const Scale *__restrict__ w_scale,
                                             int n, int n0, int k, int block) {
    const int thread = static_cast<int>(threadIdx.x);
    const int tile_row = thread / 2;
    const int half = thread % 2;
    const int column_base = block * q8_mma_stage_k + half * q8_mma_elements_per_thread;

    const bool live = tile_row < rows_live;
    const Source *row = x + static_cast<long>(live ? rows[tile_row] : 0) *
                                static_cast<long>(k) + column_base;
    // The block's amax first, then the codes: the sixteen values are re-read so
    // that no scratch array of them is live across the reduction (that array is
    // 16 registers of a kernel already at the occupancy boundary), and the two
    // passes read the same 64 B of L1.
    float largest = 0.0f;
#pragma unroll
    for (int value = 0; value < q8_mma_elements_per_thread; ++value) {
        largest = fmaxf(largest, fabsf(live ? q8_mma_source(row, value) : 0.0f));
    }
    largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, 1u));
    const float scale = largest > 0.0f ? largest / 127.0f : 1.0f;

    int *codes = reinterpret_cast<int *>(
        &tiles.activations[tile_row * q8_mma_row +
                           half * q8_mma_elements_per_thread]);
#pragma unroll
    for (int word = 0; word < 4; ++word) {
        uint32_t packed = 0u;
#pragma unroll
        for (int byte = 0; byte < 4; ++byte) {
            const float read =
                live ? q8_mma_source(row, word * 4 + byte) : 0.0f;
            const float scaled = read / scale;
            const float clamped = fminf(127.0f, fmaxf(-127.0f, roundf(scaled)));
            packed |= (static_cast<uint32_t>(static_cast<int32_t>(clamped)) &
                       0xffu)
                      << (byte * 8);
        }
        codes[word] = static_cast<int>(packed);
    }
    if (half == 0) {
        tiles.activation_scales[tile_row] = live ? scale : 0.0f;
    }

    const int output_row = n0 + tile_row;
    int *weight_codes = reinterpret_cast<int *>(
        &tiles.weights[tile_row * q8_mma_row +
                       half * q8_mma_elements_per_thread]);
    if (output_row < n) {
        const uint4 loaded = *reinterpret_cast<const uint4 *>(
            w + static_cast<long>(output_row) * static_cast<long>(k) +
            column_base);
        weight_codes[0] = static_cast<int>(loaded.x);
        weight_codes[1] = static_cast<int>(loaded.y);
        weight_codes[2] = static_cast<int>(loaded.z);
        weight_codes[3] = static_cast<int>(loaded.w);
    } else {
        weight_codes[0] = 0;
        weight_codes[1] = 0;
        weight_codes[2] = 0;
        weight_codes[3] = 0;
    }
    if (half == 0) {
        tiles.weight_scales[tile_row] =
            output_row < n
                ? q8_scale_value(
                      w_scale[static_cast<long>(output_row) *
                                  static_cast<long>(k / q8_block_elems) +
                              block])
                : 0.0f;
    }
}

/// Stages one 32-element block out of a **pre-quantised** plane: a 16-byte copy
/// per thread for the codes and one scale read per row, which is what the
/// expert GEMM's own staging costs.
///
/// The quantiser ran once over every row before this launch, so the work the
/// inline form repeats for each output tile is paid once per token tile. The
/// ablated measurement that priced it: with the activation reads removed and
/// this arithmetic untouched, the same tile runs at 34.9 TFLOP/s - 72 % of the
/// 48.33 the instruction is priced at - against 10.2-10.5 with them in.
///
/// The weight side is the inline path's, unchanged and in the same order, so the
/// two arms differ in exactly one operand's provenance and nothing else. A row
/// past `rows_live` is staged as zeros with a zero scale, as there.
template <typename Scale>
__device__ __forceinline__ void q8_mma_plane_stage(
    Q8MmaTiles &tiles, const Q8MmaPlane *__restrict__ plane, const int *rows,
    int rows_live, const int8_t *__restrict__ w, const Scale *__restrict__ w_scale,
    int n, int n0, int k, int block) {
    const int thread = static_cast<int>(threadIdx.x);
    const int tile_row = thread / 2;
    const int half = thread % 2;
    const int column_base = block * q8_mma_stage_k + half * q8_mma_elements_per_thread;

    const bool live = tile_row < rows_live;
    const long source_row = static_cast<long>(live ? rows[tile_row] : 0);
    const uint4 loaded =
        live ? *reinterpret_cast<const uint4 *>(
                   plane->codes + source_row * static_cast<long>(k) + column_base)
             : make_uint4(0u, 0u, 0u, 0u);
    int *codes = reinterpret_cast<int *>(
        &tiles.activations[tile_row * q8_mma_row +
                           half * q8_mma_elements_per_thread]);
    codes[0] = static_cast<int>(loaded.x);
    codes[1] = static_cast<int>(loaded.y);
    codes[2] = static_cast<int>(loaded.z);
    codes[3] = static_cast<int>(loaded.w);
    if (half == 0) {
        tiles.activation_scales[tile_row] =
            live ? plane->scales[source_row *
                                     static_cast<long>(k / q8_block_elems) +
                                 block]
                 : 0.0f;
    }

    const int output_row = n0 + tile_row;
    int *weight_codes = reinterpret_cast<int *>(
        &tiles.weights[tile_row * q8_mma_row +
                       half * q8_mma_elements_per_thread]);
    if (output_row < n) {
        const uint4 packed = *reinterpret_cast<const uint4 *>(
            w + static_cast<long>(output_row) * static_cast<long>(k) +
            column_base);
        weight_codes[0] = static_cast<int>(packed.x);
        weight_codes[1] = static_cast<int>(packed.y);
        weight_codes[2] = static_cast<int>(packed.z);
        weight_codes[3] = static_cast<int>(packed.w);
    } else {
        weight_codes[0] = 0;
        weight_codes[1] = 0;
        weight_codes[2] = 0;
        weight_codes[3] = 0;
    }
    if (half == 0) {
        tiles.weight_scales[tile_row] =
            output_row < n
                ? q8_scale_value(
                      w_scale[static_cast<long>(output_row) *
                                  static_cast<long>(k / q8_block_elems) +
                              block])
                : 0.0f;
    }
}

/// One 64x64 tile of the int8 tensor-core product: `q8_mma_tokens` activation
/// rows against `q8_mma_rows` output rows, every output word the FFMA tile's
/// product of the **quantised** activation up to summation order.
///
/// The accumulation order is the reference's: k-tiles in increasing order, the
/// low 16 contracted elements of a block before the high 16, and the block's
/// scaled term added once after both - `expert_int8.dotInt8Row`'s order.
/// `__fadd_rn`/`__fmul_rn` are used where a contractible `a * b + c` would let
/// nvcc fuse the epilogue into an FFMA and change the bits.
///
/// `Wide` picks the MMA and nothing else: the staging, the row map, the int32
/// accumulator's per-block flush and the epilogue are one body, and the two
/// widths fill the same `block_sums` slots (a K-32 instruction covers two narrow
/// row tiles).
template <typename Source, typename Out, typename Scale, bool Wide = false>
__device__ __forceinline__ void q8_mma_tile(const int8_t *__restrict__ w,
                                            const Scale *__restrict__ w_scale,
                                            const Source *__restrict__ x,
                                            Out *__restrict__ y, int n, int k,
                                            int m, const int *x_rows,
                                            const int *__restrict__ y_rows,
                                            int y_row_stride, int y_first) {
    __shared__ Q8MmaTiles tiles;
    __shared__ int activation_rows[q8_mma_tokens];

    const int lane = static_cast<int>(threadIdx.x) % q8_mma_warp_threads;
    const int warp = static_cast<int>(threadIdx.x) / q8_mma_warp_threads;
    const int group = lane >> 2;
    const int quad = lane & 3;
    const int warp_row = (warp / 2) * q8_mma_rows_per_warp;
    const int warp_column = (warp % 2) * q8_mma_columns_per_warp;
    const int m0 = static_cast<int>(blockIdx.y) * q8_mma_tokens;
    const int n0 = static_cast<int>(blockIdx.x) * q8_mma_rows;
    const int rows_live =
        m - m0 < q8_mma_tokens ? m - m0 : q8_mma_tokens;
    if (rows_live <= 0) {
        return;
    }

    const int thread = static_cast<int>(threadIdx.x);
    if (thread < q8_mma_tokens) {
        int token = m0 + thread;
        if (token >= m) {
            token = m - 1;
        }
        activation_rows[thread] =
            (x_rows != nullptr) ? x_rows[token] : token;
    }
    __syncthreads();

    float sums[q8_mma_tiles][q8_mma_tiles][2];
#pragma unroll
    for (int mi = 0; mi < q8_mma_tiles; ++mi) {
#pragma unroll
        for (int ni = 0; ni < q8_mma_tiles; ++ni) {
            sums[mi][ni][0] = 0.0f;
            sums[mi][ni][1] = 0.0f;
        }
    }

    const int blocks = k / q8_mma_stage_k;
    for (int block = 0; block < blocks; ++block) {
        if constexpr (std::is_same<Source, Q8MmaPlane>::value) {
            q8_mma_plane_stage<Scale>(tiles, x, activation_rows, rows_live, w, w_scale, n,
                               n0, k, block);
        } else {
            q8_mma_stage<Source, Scale>(tiles, x, activation_rows, rows_live, w, w_scale,
                                 n, n0, k, block);
        }
        __syncthreads();

        int32_t block_sums[q8_mma_tiles][q8_mma_tiles][2] = {};
        if constexpr (Wide) {
            // One instruction per (16-row, 8-column) tile per block: the block
            // *is* the contracted width, so there is no k-step loop.
            uint32_t a_fragments[q8_mma_wide_tiles][4];
            uint32_t b_fragments[q8_mma_tiles][2];
#pragma unroll
            for (int wi = 0; wi < q8_mma_wide_tiles; ++wi) {
                const int low = (warp_row + wi * q8_mma_wide_rows + group) *
                                q8_mma_row;
                const int high = low + q8_mma_m * q8_mma_row;
                a_fragments[wi][0] = *reinterpret_cast<const uint32_t *>(
                    &tiles.activations[low + quad * 4]);
                a_fragments[wi][1] = *reinterpret_cast<const uint32_t *>(
                    &tiles.activations[high + quad * 4]);
                a_fragments[wi][2] = *reinterpret_cast<const uint32_t *>(
                    &tiles.activations[low + q8_mma_k + quad * 4]);
                a_fragments[wi][3] = *reinterpret_cast<const uint32_t *>(
                    &tiles.activations[high + q8_mma_k + quad * 4]);
            }
#pragma unroll
            for (int ni = 0; ni < q8_mma_tiles; ++ni) {
                const int row = (warp_column + ni * q8_mma_n + group) *
                                q8_mma_row;
                b_fragments[ni][0] = *reinterpret_cast<const uint32_t *>(
                    &tiles.weights[row + quad * 4]);
                b_fragments[ni][1] = *reinterpret_cast<const uint32_t *>(
                    &tiles.weights[row + q8_mma_k + quad * 4]);
            }
#pragma unroll
            for (int wi = 0; wi < q8_mma_wide_tiles; ++wi) {
#pragma unroll
                for (int ni = 0; ni < q8_mma_tiles; ++ni) {
                    q8_mma32_step(block_sums[2 * wi][ni][0],
                                  block_sums[2 * wi][ni][1],
                                  block_sums[2 * wi + 1][ni][0],
                                  block_sums[2 * wi + 1][ni][1],
                                  a_fragments[wi][0], a_fragments[wi][1],
                                  a_fragments[wi][2], a_fragments[wi][3],
                                  b_fragments[ni][0], b_fragments[ni][1]);
                }
            }
        } else {
#pragma unroll
            for (int step = 0; step < q8_mma_stage_k / q8_mma_k; ++step) {
                const int step_start = step * q8_mma_k;
                uint32_t a_fragments[q8_mma_tiles];
                uint32_t b_fragments[q8_mma_tiles];
#pragma unroll
                for (int mi = 0; mi < q8_mma_tiles; ++mi) {
                    a_fragments[mi] = *reinterpret_cast<const uint32_t *>(
                        &tiles.activations[(warp_row + mi * q8_mma_m + group) *
                                               q8_mma_row +
                                           step_start + quad * 4]);
                }
#pragma unroll
                for (int ni = 0; ni < q8_mma_tiles; ++ni) {
                    b_fragments[ni] = *reinterpret_cast<const uint32_t *>(
                        &tiles.weights[(warp_column + ni * q8_mma_n + group) *
                                           q8_mma_row +
                                       step_start + quad * 4]);
                }
#pragma unroll
                for (int mi = 0; mi < q8_mma_tiles; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < q8_mma_tiles; ++ni) {
                        q8_mma_step(block_sums[mi][ni], a_fragments[mi],
                                    b_fragments[ni]);
                    }
                }
            }
        }

        // The one scale multiply per block, after the int32 accumulator, in the
        // reference's order: `sums += q * (weight_scale * activation_scale)`.
#pragma unroll
        for (int ni = 0; ni < q8_mma_tiles; ++ni) {
            const int column = warp_column + ni * q8_mma_n + quad * 2;
            const float first = tiles.weight_scales[column];
            const float second = tiles.weight_scales[column + 1];
#pragma unroll
            for (int mi = 0; mi < q8_mma_tiles; ++mi) {
                const float activation_scale =
                    tiles.activation_scales[warp_row + mi * q8_mma_m + group];
                sums[mi][ni][0] = __fadd_rn(
                    sums[mi][ni][0],
                    __fmul_rn(__int2float_rn(block_sums[mi][ni][0]),
                              __fmul_rn(first, activation_scale)));
                sums[mi][ni][1] = __fadd_rn(
                    sums[mi][ni][1],
                    __fmul_rn(__int2float_rn(block_sums[mi][ni][1]),
                              __fmul_rn(second, activation_scale)));
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < q8_mma_tiles; ++mi) {
        const int token = m0 + warp_row + mi * q8_mma_m + group;
        if (token < m) {
            // `n0` is the tile's output-column base and `warp_column` the
            // warp's 32 within it: without the first, every block on the grid
            // writes the same 64 columns and the tile degenerates to a single
            // output tile whatever `blockIdx.x` says.
            //
            // The row map is the family's too: a destination row a caller names
            // is `n` wide, so `y_row_stride` and `y_first` belong to the strided
            // form alone - `gemv_q8_rows_f32x` and `gemv_fp8_rows_hmma_f32x`
            // place their rows the same way, and `checkQ8OutExtent` measures
            // `y` in that same `n`.
            Out *destination =
                (y_rows != nullptr)
                    ? y + static_cast<long>(y_rows[token]) * static_cast<long>(n) +
                          n0 + warp_column
                    : y + static_cast<long>(token) *
                              static_cast<long>(y_row_stride) +
                          y_first + n0 + warp_column;
#pragma unroll
            for (int ni = 0; ni < q8_mma_tiles; ++ni) {
                const int column = ni * q8_mma_n + quad * 2;
                q8_mma_store(destination, column, sums[mi][ni][0]);
                q8_mma_store(destination, column + 1, sums[mi][ni][1]);
            }
        }
    }
}

// The f32-activation entry point: the dense projections and the shared expert,
// i.e. `gemv_q8_rows_tiled_f32x`'s product with the tensor-core pipe.
extern "C" __global__ void __launch_bounds__(q8_mma_threads)
gemv_q8_rows_mma_f32x(const int8_t *__restrict__ w,
                      const float *__restrict__ w_scale,
                      const float *__restrict__ x, float *__restrict__ y, int n,
                      int k, int m, const int *__restrict__ x_rows,
                      const int *__restrict__ y_rows, int y_row_stride,
                      int y_first) {
    q8_mma_tile<float, float, float>(w, w_scale, x, y, n, k, m, x_rows, y_rows,
                                     y_row_stride, y_first);
}

extern "C" __global__ void __launch_bounds__(q8_mma_threads)
gemv_q8_rows_mma_f32x_f16(const int8_t *__restrict__ w,
                          const __half *__restrict__ w_scale,
                          const float *__restrict__ x, float *__restrict__ y,
                          int n, int k, int m,
                          const int *__restrict__ x_rows,
                          const int *__restrict__ y_rows, int y_row_stride,
                          int y_first) {
    q8_mma_tile<float, float, __half>(w, w_scale, x, y, n, k, m, x_rows,
                                      y_rows, y_row_stride, y_first);
}

/// Warps in the quantiser's block, and the threads that implies. One warp owns one
/// 32-element block, so the amax is a shuffle and the division is the reference's.
static constexpr int q8_quantize_warps = 4;
static constexpr int q8_quantize_threads = q8_quantize_warps * q8_mma_warp_threads;

/// `Q8_1`-quantises an **f32** activation plane row by row, one scale per
/// `q8_block_elems` (32) - `dense_int8.block_elements`, which is what the tile's
/// epilogue folds once per block.
///
/// **This is deliberately the dense arm's own quantiser and not
/// `int8_mma.launchQuantizeRows`.** That one belongs to the expert path, whose
/// activation grid is 16 (`int8_mma.activation_block`, one scale per
/// `m8n8k16` step); borrowing it wrote twice the scales this plane holds and
/// tripped its own size assert on the first real forward. The two arm's block
/// widths are free to move independently, so the dense plane carries its own -
/// the same arithmetic (`scale = amax / 127`, `round(x / scale)` half away from
/// zero, a zero block getting `scale = 1`), at this family's width.
extern "C" __global__ void __launch_bounds__(q8_quantize_threads)
gemv_q8_quantize_rows_f32(const float *__restrict__ source,
                          int8_t *__restrict__ values_out,
                          float *__restrict__ scales_out, int columns,
                          int rows) {
    const int lane = static_cast<int>(threadIdx.x) % q8_mma_warp_threads;
    const int warp = static_cast<int>(threadIdx.x) / q8_mma_warp_threads;
    const int blocks_per_row = columns / q8_block_elems;
    const int groups_per_row = blocks_per_row / q8_quantize_warps;
    const int row = static_cast<int>(blockIdx.x) / groups_per_row;
    if (row >= rows) {
        return;
    }
    const int block = (static_cast<int>(blockIdx.x) % groups_per_row) *
                          q8_quantize_warps +
                      warp;
    const int start = block * q8_block_elems;
    const float value =
        source[static_cast<long>(row) * static_cast<long>(columns) + start + lane];
    float largest = fabsf(value);
    for (int offset = 16; offset > 0; offset /= 2) {
        largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
    }
    const float scale = largest > 0.0f ? largest / 127.0f : 1.0f;
    const float scaled = value / scale;
    const float clamped = fminf(127.0f, fmaxf(-127.0f, roundf(scaled)));
    values_out[static_cast<long>(row) * static_cast<long>(columns) + start + lane] =
        static_cast<int8_t>(clamped);
    if (lane == 0) {
        scales_out[static_cast<long>(row) * blocks_per_row + block] = scale;
    }
}

/// `Q8_1`-quantises a **BF16** activation plane row by row: `expert_int8_mma.cu`'s
/// `expert_int8_quantize_rows` schedule, over the dtype the GDN projections'
/// activations are already in.
///
/// It is the same arithmetic as the inline tile's `q8_mma_stage`, op for op -
/// `scale = amax / 127`, `round(x / scale)` half away from zero, a zero block
/// getting `scale = 1` - and the gate asserts the staged tile reproduces the
/// inline tile word for word, which is that claim made executable.
extern "C" __global__ void __launch_bounds__(q8_quantize_threads)
gemv_q8_quantize_rows_bf16(const __nv_bfloat16 *__restrict__ source,
                           int8_t *__restrict__ values_out,
                           float *__restrict__ scales_out, int columns,
                           int rows) {
    const int lane = static_cast<int>(threadIdx.x) % q8_mma_warp_threads;
    const int warp = static_cast<int>(threadIdx.x) / q8_mma_warp_threads;
    const int blocks_per_row = columns / q8_block_elems;
    const int groups_per_row = blocks_per_row / q8_quantize_warps;
    const int row = static_cast<int>(blockIdx.x) / groups_per_row;
    if (row >= rows) {
        return;
    }
    const int block = (static_cast<int>(blockIdx.x) % groups_per_row) *
                          q8_quantize_warps +
                      warp;
    const int start = block * q8_block_elems;
    const float value = __bfloat162float(
        source[static_cast<long>(row) * static_cast<long>(columns) + start + lane]);
    float largest = fabsf(value);
    for (int offset = 16; offset > 0; offset /= 2) {
        largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
    }
    const float scale = largest > 0.0f ? largest / 127.0f : 1.0f;
    const float scaled = value / scale;
    const float clamped = fminf(127.0f, fmaxf(-127.0f, roundf(scaled)));
    values_out[static_cast<long>(row) * static_cast<long>(columns) + start + lane] =
        static_cast<int8_t>(clamped);
    if (lane == 0) {
        scales_out[static_cast<long>(row) * blocks_per_row + block] = scale;
    }
}

// The **staged** f32-activation entry point: the same tile, the same arithmetic
// and the same destination, with its activation operand a `Q8_1` plane the
// caller quantised once (`int8_mma.launchQuantizeRows`). It is bit-identical to
// `gemv_q8_rows_mma_f32x` on the same rows - the gate asserts that, not a bound -
// and it exists because the inline form re-quantises every row once per output
// tile, which is 3.3x of the tile's own cost.
extern "C" __global__ void __launch_bounds__(q8_mma_threads)
gemv_q8_rows_mma_staged_f32x(const int8_t *__restrict__ w,
                             const float *__restrict__ w_scale,
                             const int8_t *__restrict__ plane,
                             const float *__restrict__ plane_scale,
                             float *__restrict__ y, int n, int k, int m,
                             const int *__restrict__ x_rows,
                             const int *__restrict__ y_rows, int y_row_stride,
                             int y_first) {
    const Q8MmaPlane source{plane, plane_scale};
    q8_mma_tile<Q8MmaPlane, float, float>(w, w_scale, &source, y, n, k, m,
                                          x_rows, y_rows, y_row_stride,
                                          y_first);
}

extern "C" __global__ void __launch_bounds__(q8_mma_threads)
gemv_q8_rows_mma_staged_f32x_f16(const int8_t *__restrict__ w,
                                 const __half *__restrict__ w_scale,
                                 const int8_t *__restrict__ plane,
                                 const float *__restrict__ plane_scale,
                                 float *__restrict__ y, int n, int k, int m,
                                 const int *__restrict__ x_rows,
                                 const int *__restrict__ y_rows,
                                 int y_row_stride, int y_first) {
    const Q8MmaPlane source{plane, plane_scale};
    q8_mma_tile<Q8MmaPlane, float, __half>(w, w_scale, &source, y, n, k, m,
                                           x_rows, y_rows, y_row_stride,
                                           y_first);
}

// The two **K-32** entry points: `gemv_q8_rows_mma_staged_f32x` and
// `gemv_q8_rows_mma_staged`'s products, issued as `m16n8k32` int8 MMAs.
//
// Same argument lists, same tile geometry, same shared bytes, same destination;
// the only difference is that each instruction contracts a whole 32-element
// block instead of half of one, which is 4x the MAC per instruction on the same
// tensor pipe. The int32 accumulation is exact either way and the epilogue's
// f32 fold is once per block in both, so the products are **bit-identical** -
// `kernels/gemv.zig`'s gate asserts that word for word, not to a bound.
extern "C" __global__ void __launch_bounds__(q8_mma_threads)
gemv_q8_rows_mma32_staged_f32x(const int8_t *__restrict__ w,
                               const float *__restrict__ w_scale,
                               const int8_t *__restrict__ plane,
                               const float *__restrict__ plane_scale,
                               float *__restrict__ y, int n, int k, int m,
                               const int *x_rows,
                               const int *__restrict__ y_rows,
                               int y_row_stride, int y_first) {
    const Q8MmaPlane source{plane, plane_scale};
    q8_mma_tile<Q8MmaPlane, float, float, true>(
        w, w_scale, &source, y, n, k, m, x_rows, y_rows, y_row_stride,
        y_first);
}

extern "C" __global__ void __launch_bounds__(q8_mma_threads)
gemv_q8_rows_mma32_staged_f32x_f16(const int8_t *__restrict__ w,
                                   const __half *__restrict__ w_scale,
                                   const int8_t *__restrict__ plane,
                                   const float *__restrict__ plane_scale,
                                   float *__restrict__ y, int n, int k, int m,
                                   const int *x_rows,
                                   const int *__restrict__ y_rows,
                                   int y_row_stride, int y_first) {
    const Q8MmaPlane source{plane, plane_scale};
    q8_mma_tile<Q8MmaPlane, float, __half, true>(
        w, w_scale, &source, y, n, k, m, x_rows, y_rows, y_row_stride,
        y_first);
}

extern "C" __global__ void __launch_bounds__(q8_mma_threads)
gemv_q8_rows_mma32_staged(const int8_t *__restrict__ w,
                          const float *__restrict__ w_scale,
                          const int8_t *__restrict__ plane,
                          const float *__restrict__ plane_scale,
                          __nv_bfloat16 *__restrict__ y, int n, int k, int m,
                          const int *x_rows, const int *__restrict__ y_rows,
                          int y_row_stride) {
    const Q8MmaPlane source{plane, plane_scale};
    q8_mma_tile<Q8MmaPlane, __nv_bfloat16, float, true>(
        w, w_scale, &source, y, n, k, m, x_rows, y_rows, y_row_stride, 0);
}

extern "C" __global__ void __launch_bounds__(q8_mma_threads)
gemv_q8_rows_mma32_staged_f16(const int8_t *__restrict__ w,
                              const __half *__restrict__ w_scale,
                              const int8_t *__restrict__ plane,
                              const float *__restrict__ plane_scale,
                              __nv_bfloat16 *__restrict__ y, int n, int k,
                              int m, const int *x_rows,
                              const int *__restrict__ y_rows,
                              int y_row_stride) {
    const Q8MmaPlane source{plane, plane_scale};
    q8_mma_tile<Q8MmaPlane, __nv_bfloat16, __half, true>(
        w, w_scale, &source, y, n, k, m, x_rows, y_rows, y_row_stride, 0);
}

// ---------------------------------------------------------------------------
// The same tile with its scales fetched **eight contraction blocks at a time**.
//
// The measured reason, because it is 2x of the kernel's global traffic and it is
// not visible in the source's shape (`tools/bench/gemv_mma32_pipe.cu`,
// `nsight compute` on the shipped entry point at k 2,560 / n 10,240 / 16,384
// tokens, grid 160 x 256, 80 stages):
//
//   l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum    52,428,800  (4 a warp a
//       stage: the 16 B activation word, the 16 B weight word, and **two 4 B
//       scale reads**, one per operand)
//   l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum    838,860,800  (= 16 a
//       request exactly: 16 rows x 32 B, so the *data* loads are perfectly
//       coalesced and move 13.42 GB for the 13.42 GB they must)
//
// The two scale reads are the other half of it. A scale is one f32 at
// `scales[row][block]`, rows are `k / 32` floats apart, so a stage's 64 row
// scales are 64 separate 32 B sectors to deliver 256 B: **13.42 GB of sectors
// for 1.68 GB of scales, 8x waste on the scale stream and 2.00x on the kernel**.
// The effect is not subtle in the counters - `l1tex__t_sector_hit_rate` 4.55 %,
// `lts__t_sector_hit_rate` 98.09 %, `lts__throughput` **89.0 % of peak**, DRAM
// 5.7 % - the kernel is not arithmetic bound, it saturates L2 on its own
// over-fetch.
//
// Eight consecutive blocks of one row's scales are 32 contiguous bytes, i.e. one
// whole sector, so a group of eight stages can fetch all 64 activation and 64
// weight rows' scales with 128 threads x two 16 B loads: **2.05 GB instead of
// 13.42 GB**, the load side going to 0.56x and L2 to 16.4 GB of the 28.2 it
// moves today. The values, the fold order and the products are unchanged, so the
// output is byte-identical and this is not a KLD arm.
// ---------------------------------------------------------------------------

/// Contraction blocks whose scales one fetch covers: eight f32 is one 32 B
/// sector exactly, which is what makes the fetch free of the 8x.
static constexpr int q8_mma_scale_group = 8;

/// The staged operands alone: the per-stage scale planes `Q8MmaTiles` carries
/// are replaced by `Q8MmaScaleGroup`, which is four times smaller per stage.
struct Q8MmaData {
    int8_t activations[q8_mma_tokens * q8_mma_row];
    int8_t weights[q8_mma_rows * q8_mma_row];
};

/// `q8_mma_scale_group` blocks of scale for every row of the tile, indexed
/// `[block within the group][row]`. The row is the fast axis so the fold's read
/// is a broadcast over consecutive banks and the fetch's write is conflict-free.
struct Q8MmaScaleGroup {
    float activation[q8_mma_scale_group][q8_mma_tokens];
    float weight[q8_mma_scale_group][q8_mma_rows];
};

/// Stages one contraction block of the operands - `q8_mma_plane_stage` without
/// its scale reads, which the group fetch below owns.
///
/// `weight_row0` is the weight matrix's row offset for this launch's **first**
/// output tile, before the tile index: zero for every launch whose output rows
/// are one contiguous run of the matrix, and the head-block offset for the
/// head-grouped entry below, whose output rows skip the other parity's block
/// between one head and the next.
__device__ __forceinline__ void q8_mma_data_stage(
    Q8MmaData &tiles, const Q8MmaPlane *__restrict__ plane,
    const int *__restrict__ rows, int rows_live, const int8_t *__restrict__ w,
    int n, int n0, int k, int block, int weight_row0) {
    const int thread = static_cast<int>(threadIdx.x);
    const int tile_row = thread / 2;
    const int half = thread % 2;
    const int column_base =
        block * q8_mma_stage_k + half * q8_mma_elements_per_thread;

    const bool live = tile_row < rows_live;
    const uint4 loaded =
        live ? *reinterpret_cast<const uint4 *>(
                   plane->codes +
                   static_cast<long>(rows[tile_row]) * static_cast<long>(k) +
                   column_base)
             : make_uint4(0u, 0u, 0u, 0u);
    int *codes = reinterpret_cast<int *>(
        &tiles.activations[tile_row * q8_mma_row +
                           half * q8_mma_elements_per_thread]);
    codes[0] = static_cast<int>(loaded.x);
    codes[1] = static_cast<int>(loaded.y);
    codes[2] = static_cast<int>(loaded.z);
    codes[3] = static_cast<int>(loaded.w);

    const int weight_row = weight_row0 + n0 + tile_row;
    const bool weight_live = n0 + tile_row < n;
    const uint4 packed =
        weight_live
            ? *reinterpret_cast<const uint4 *>(
                  w + static_cast<long>(weight_row) * static_cast<long>(k) +
                  column_base)
            : make_uint4(0u, 0u, 0u, 0u);
    int *weight_codes = reinterpret_cast<int *>(
        &tiles.weights[tile_row * q8_mma_row +
                       half * q8_mma_elements_per_thread]);
    weight_codes[0] = static_cast<int>(packed.x);
    weight_codes[1] = static_cast<int>(packed.y);
    weight_codes[2] = static_cast<int>(packed.z);
    weight_codes[3] = static_cast<int>(packed.w);
}

/// One row of `q8_mma_scale_group` scales staged as the eight f32 the epilogue
/// folds, at `destination[index * q8_mma_tokens]`.
///
/// The vector path is a whole number of 16 B words a row: **two** for an f32 row
/// (32 B, the sector the fetch exists to fill) and **one** for an f16 one - the
/// 16 B word then carries all eight scales the group needs, so the f16 layout
/// also halves the fetch's read traffic. A row stride that is not a multiple of
/// that word, a group the contraction does not fill, or a pointer off 16 B falls
/// back to one scalar read a block rather than faulting.
template <typename Scale, int kStride = q8_mma_tokens>
__device__ __forceinline__ void q8_scale_group_row(
    float *destination, const Scale *__restrict__ source, int first, int blocks,
    int scale_columns, bool live) {
    constexpr int word_scales = static_cast<int>(16 / sizeof(Scale));
    if (live && first + q8_mma_scale_group <= blocks &&
        scale_columns % word_scales == 0 &&
        (reinterpret_cast<unsigned long long>(source + first) & 15ull) == 0ull) {
        if constexpr (std::is_same<Scale, float>::value) {
            // Two scopes rather than one array of two words: the fetch sits in a
            // kernel that is at the occupancy boundary, and eight live registers
            // here cost a resident block (the same trade `q8_mma_tile`'s comments
            // record for its own staging).
            {
                const uint4 word =
                    *reinterpret_cast<const uint4 *>(source + first);
                destination[0 * kStride] = __uint_as_float(word.x);
                destination[1 * kStride] = __uint_as_float(word.y);
                destination[2 * kStride] = __uint_as_float(word.z);
                destination[3 * kStride] = __uint_as_float(word.w);
            }
            {
                const uint4 word =
                    *reinterpret_cast<const uint4 *>(source + first + 4);
                destination[4 * kStride] = __uint_as_float(word.x);
                destination[5 * kStride] = __uint_as_float(word.y);
                destination[6 * kStride] = __uint_as_float(word.z);
                destination[7 * kStride] = __uint_as_float(word.w);
            }
        } else {
            const uint4 word = *reinterpret_cast<const uint4 *>(source + first);
            destination[0 * kStride] =
                __half2float(__ushort_as_half(static_cast<unsigned short>(word.x & 0xffffu)));
            destination[1 * kStride] =
                __half2float(__ushort_as_half(static_cast<unsigned short>(word.x >> 16)));
            destination[2 * kStride] =
                __half2float(__ushort_as_half(static_cast<unsigned short>(word.y & 0xffffu)));
            destination[3 * kStride] =
                __half2float(__ushort_as_half(static_cast<unsigned short>(word.y >> 16)));
            destination[4 * kStride] =
                __half2float(__ushort_as_half(static_cast<unsigned short>(word.z & 0xffffu)));
            destination[5 * kStride] =
                __half2float(__ushort_as_half(static_cast<unsigned short>(word.z >> 16)));
            destination[6 * kStride] =
                __half2float(__ushort_as_half(static_cast<unsigned short>(word.w & 0xffffu)));
            destination[7 * kStride] =
                __half2float(__ushort_as_half(static_cast<unsigned short>(word.w >> 16)));
        }
        return;
    }
#pragma unroll
    for (int index = 0; index < q8_mma_scale_group; ++index) {
        const int block = first + index;
        destination[index * kStride] =
            (live && block < blocks) ? q8_scale_value(source[block]) : 0.0f;
    }
}

template <typename Scale>
__device__ __forceinline__ void q8_mma_scale_group_fetch(
    Q8MmaScaleGroup &scales, const Q8MmaPlane *__restrict__ plane,
    const int *__restrict__ rows, int rows_live,
    const Scale *__restrict__ w_scale, int n, int n0, int k, int group,
    int blocks, int weight_row0, int scale_columns) {
    const int thread = static_cast<int>(threadIdx.x);
    const bool activation = thread < q8_mma_tokens;
    const int row = activation ? thread : thread - q8_mma_tokens;
    const int live_rows =
        activation ? rows_live
                   : (n - n0 < q8_mma_rows ? n - n0 : q8_mma_rows);
    const bool live = row < live_rows;
    const long source_row = static_cast<long>(
        live ? (activation ? rows[row] : weight_row0 + n0 + row) : 0);
    const int first = group * q8_mma_scale_group;
    if (activation) {
        q8_scale_group_row(&scales.activation[0][row],
                           plane->scales +
                               source_row * static_cast<long>(scale_columns),
                           first, blocks, scale_columns, live);
    } else {
        q8_scale_group_row(&scales.weight[0][row],
                           w_scale +
                               source_row * static_cast<long>(scale_columns),
                           first, blocks, scale_columns, live);
    }
}

/// `q8_mma_tile<Q8MmaPlane, __nv_bfloat16, true>` with the scales batched. The
/// fragments, the int32 per-block accumulator, the fold's order and the epilogue
/// are that tile's, line for line.
template <typename Out, typename Scale>
__device__ __forceinline__ void q8_mma_batch_tile(
    const int8_t *__restrict__ w, const Scale *__restrict__ w_scale,
    const Q8MmaPlane *__restrict__ plane, Out *__restrict__ y, int n, int k,
    int m, const int *__restrict__ x_rows, const int *__restrict__ y_rows,
    int y_row_stride, int y_first, int weight_row0) {
    __shared__ Q8MmaData tiles;
    __shared__ Q8MmaScaleGroup scales;
    __shared__ int activation_rows[q8_mma_tokens];

    const int lane = static_cast<int>(threadIdx.x) % q8_mma_warp_threads;
    const int warp = static_cast<int>(threadIdx.x) / q8_mma_warp_threads;
    const int group = lane >> 2;
    const int quad = lane & 3;
    const int warp_row = (warp / 2) * q8_mma_rows_per_warp;
    const int warp_column = (warp % 2) * q8_mma_columns_per_warp;
    const int m0 = static_cast<int>(blockIdx.y) * q8_mma_tokens;
    const int n0 = static_cast<int>(blockIdx.x) * q8_mma_rows;
    const int rows_live = m - m0 < q8_mma_tokens ? m - m0 : q8_mma_tokens;
    if (rows_live <= 0) {
        return;
    }

    const int thread = static_cast<int>(threadIdx.x);
    if (thread < q8_mma_tokens) {
        int token = m0 + thread;
        if (token >= m) {
            token = m - 1;
        }
        activation_rows[thread] = (x_rows != nullptr) ? x_rows[token] : token;
    }
    __syncthreads();

    float sums[q8_mma_tiles][q8_mma_tiles][2];
#pragma unroll
    for (int mi = 0; mi < q8_mma_tiles; ++mi) {
#pragma unroll
        for (int ni = 0; ni < q8_mma_tiles; ++ni) {
            sums[mi][ni][0] = 0.0f;
            sums[mi][ni][1] = 0.0f;
        }
    }

    const int blocks = k / q8_mma_stage_k;
    for (int block = 0; block < blocks; ++block) {
        const int slot = block % q8_mma_scale_group;
        if (slot == 0) {
            q8_mma_scale_group_fetch(scales, plane, activation_rows, rows_live,
                                     w_scale, n, n0, k, block / q8_mma_scale_group,
                                     blocks, weight_row0, k / q8_block_elems);
        }
        q8_mma_data_stage(tiles, plane, activation_rows, rows_live, w, n, n0, k,
                          block, weight_row0);
        __syncthreads();

        int32_t block_sums[q8_mma_tiles][q8_mma_tiles][2] = {};
        uint32_t a_fragments[q8_mma_wide_tiles][4];
        uint32_t b_fragments[q8_mma_tiles][2];
#pragma unroll
        for (int wi = 0; wi < q8_mma_wide_tiles; ++wi) {
            const int low = (warp_row + wi * q8_mma_wide_rows + group) *
                            q8_mma_row;
            const int high = low + q8_mma_m * q8_mma_row;
            a_fragments[wi][0] = *reinterpret_cast<const uint32_t *>(
                &tiles.activations[low + quad * 4]);
            a_fragments[wi][1] = *reinterpret_cast<const uint32_t *>(
                &tiles.activations[high + quad * 4]);
            a_fragments[wi][2] = *reinterpret_cast<const uint32_t *>(
                &tiles.activations[low + q8_mma_k + quad * 4]);
            a_fragments[wi][3] = *reinterpret_cast<const uint32_t *>(
                &tiles.activations[high + q8_mma_k + quad * 4]);
        }
#pragma unroll
        for (int ni = 0; ni < q8_mma_tiles; ++ni) {
            const int row = (warp_column + ni * q8_mma_n + group) * q8_mma_row;
            b_fragments[ni][0] = *reinterpret_cast<const uint32_t *>(
                &tiles.weights[row + quad * 4]);
            b_fragments[ni][1] = *reinterpret_cast<const uint32_t *>(
                &tiles.weights[row + q8_mma_k + quad * 4]);
        }
#pragma unroll
        for (int wi = 0; wi < q8_mma_wide_tiles; ++wi) {
#pragma unroll
            for (int ni = 0; ni < q8_mma_tiles; ++ni) {
                q8_mma32_step(block_sums[2 * wi][ni][0],
                              block_sums[2 * wi][ni][1],
                              block_sums[2 * wi + 1][ni][0],
                              block_sums[2 * wi + 1][ni][1], a_fragments[wi][0],
                              a_fragments[wi][1], a_fragments[wi][2],
                              a_fragments[wi][3], b_fragments[ni][0],
                              b_fragments[ni][1]);
            }
        }

        // The one scale multiply per block, after the int32 accumulator, in the
        // reference's order: `sums += q * (weight_scale * activation_scale)`.
#pragma unroll
        for (int ni = 0; ni < q8_mma_tiles; ++ni) {
            const int column = warp_column + ni * q8_mma_n + quad * 2;
            const float first = scales.weight[slot][column];
            const float second = scales.weight[slot][column + 1];
#pragma unroll
            for (int mi = 0; mi < q8_mma_tiles; ++mi) {
                const float activation_scale =
                    scales.activation[slot][warp_row + mi * q8_mma_m + group];
                sums[mi][ni][0] = __fadd_rn(
                    sums[mi][ni][0],
                    __fmul_rn(__int2float_rn(block_sums[mi][ni][0]),
                              __fmul_rn(first, activation_scale)));
                sums[mi][ni][1] = __fadd_rn(
                    sums[mi][ni][1],
                    __fmul_rn(__int2float_rn(block_sums[mi][ni][1]),
                              __fmul_rn(second, activation_scale)));
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < q8_mma_tiles; ++mi) {
        const int token = m0 + warp_row + mi * q8_mma_m + group;
        if (token < m) {
            Out *destination =
                (y_rows != nullptr)
                    ? y + static_cast<long>(y_rows[token]) * static_cast<long>(n) +
                          n0 + warp_column
                    : y + static_cast<long>(token) *
                              static_cast<long>(y_row_stride) +
                          y_first + n0 + warp_column;
#pragma unroll
            for (int ni = 0; ni < q8_mma_tiles; ++ni) {
                const int column = ni * q8_mma_n + quad * 2;
                q8_mma_store(destination, column, sums[mi][ni][0]);
                q8_mma_store(destination, column + 1, sums[mi][ni][1]);
            }
        }
    }
}

// `gemv_q8_rows_mma32_staged`'s product with the batched scale fetch. Byte for
// byte the same output, and `gemv.zig`'s gate asserts that rather than a bound.
//
// The **seven** in the launch bounds is not decoration: without it the group
// fetch's addresses cost 80 registers and the tile loses its seventh resident
// block (24 warps a SM against 28), which is the trade `q8_mma_tile`'s comments
// record for `hoist`. Forcing 73 keeps the block; whatever ptxas gives up to fit
// it is in a path that runs once per eight stages.
extern "C" __global__ void __launch_bounds__(q8_mma_threads, 7)
gemv_q8_rows_mma32_batched(const int8_t *__restrict__ w,
                           const float *__restrict__ w_scale,
                           const int8_t *__restrict__ plane,
                           const float *__restrict__ plane_scale,
                           __nv_bfloat16 *__restrict__ y, int n, int k, int m,
                           const int *x_rows, const int *__restrict__ y_rows,
                           int y_row_stride) {
    const Q8MmaPlane source{plane, plane_scale};
    q8_mma_batch_tile<__nv_bfloat16, float>(w, w_scale, &source, y, n, k, m,
                                            x_rows, y_rows, y_row_stride, 0, 0);
}

extern "C" __global__ void __launch_bounds__(q8_mma_threads, 7)
gemv_q8_rows_mma32_batched_f16(const int8_t *__restrict__ w,
                               const __half *__restrict__ w_scale,
                               const int8_t *__restrict__ plane,
                               const float *__restrict__ plane_scale,
                               __nv_bfloat16 *__restrict__ y, int n, int k,
                               int m, const int *x_rows,
                               const int *__restrict__ y_rows,
                               int y_row_stride) {
    const Q8MmaPlane source{plane, plane_scale};
    q8_mma_batch_tile<__nv_bfloat16, __half>(w, w_scale, &source, y, n, k, m,
                                             x_rows, y_rows, y_row_stride, 0,
                                             0);
}

// The f32 product's form of the same tile: the dense projections and the shared
// expert (`gemv_q8_rows_mma32_staged_f32x`), which carry the same 2.00x on the
// scale stream and get the same fix.
extern "C" __global__ void __launch_bounds__(q8_mma_threads, 7)
gemv_q8_rows_mma32_batched_f32x(const int8_t *__restrict__ w,
                                const float *__restrict__ w_scale,
                                const int8_t *__restrict__ plane,
                                const float *__restrict__ plane_scale,
                                float *__restrict__ y, int n, int k, int m,
                                const int *x_rows, const int *__restrict__ y_rows,
                                int y_row_stride, int y_first) {
    const Q8MmaPlane source{plane, plane_scale};
    q8_mma_batch_tile<float, float>(w, w_scale, &source, y, n, k, m, x_rows,
                                    y_rows, y_row_stride, y_first, 0);
}

extern "C" __global__ void __launch_bounds__(q8_mma_threads, 7)
gemv_q8_rows_mma32_batched_f32x_f16(const int8_t *__restrict__ w,
                                    const __half *__restrict__ w_scale,
                                    const int8_t *__restrict__ plane,
                                    const float *__restrict__ plane_scale,
                                    float *__restrict__ y, int n, int k,
                                    int m, const int *x_rows,
                                    const int *__restrict__ y_rows,
                                    int y_row_stride, int y_first) {
    const Q8MmaPlane source{plane, plane_scale};
    q8_mma_batch_tile<float, __half>(w, w_scale, &source, y, n, k, m, x_rows,
                                     y_rows, y_row_stride, y_first, 0);
}

// `gemv_q8_rows_mma32_batched_f32x` over a **group of heads of one parity**:
// the query blocks of `n / head_rows` consecutive heads in one launch, or their
// `n / head_rows` gate blocks, whose weight rows are one head-block apart
// (`head_rows` apart, the other parity's block between them) while their
// destination rows are contiguous - the `[tokens][width]` accumulator's next
// `n` columns.
//
// The arithmetic is the batched tile's, argument for argument: the same int32
// per-block accumulator, the same fold order, the same fragments. Only the
// weight row a tile starts at moves, by `(n0 / head_rows) * head_rows`.
//
// The measured reason (`tools/bench/gemv_qsa_projections.cu`, k 2,560, n 12,288,
// 2,048-token walk): the interleaved `q_proj` is two launches a head, so one
// launch is `n` 256 - a 4 x 32 = **128-block grid over 36 SMs at a 7-block/SM
// limit**, 3.6 blocks a SM. Grouping four heads raises it to 16 x 32 = 512
// blocks (14 a SM, two full waves) and the launch sequence measures
// **3.292 -> 2.771 ms = 1.188x**. Eight heads is 2.769 ms (no further gain) and
// the whole matrix in one launch is **7.024 ms** (the 31.4 MB weight stops being
// L2-resident and the 32 m-tiles re-read it from DRAM), so the group is four.
extern "C" __global__ void __launch_bounds__(q8_mma_threads, 7)
gemv_q8_rows_mma32_headgroup_batched_f32x(
    const int8_t *__restrict__ w, const float *__restrict__ w_scale,
    const int8_t *__restrict__ plane, const float *__restrict__ plane_scale,
    float *__restrict__ y, int n, int k, int m, const int *x_rows,
    const int *__restrict__ y_rows, int y_row_stride, int y_first,
    int head_rows) {
    const Q8MmaPlane source{plane, plane_scale};
    const int n0 = static_cast<int>(blockIdx.x) * q8_mma_rows;
    const int weight_row0 = (n0 / head_rows) * head_rows;
    q8_mma_batch_tile<float, float>(w, w_scale, &source, y, n, k, m, x_rows,
                                    y_rows, y_row_stride, y_first, weight_row0);
}

extern "C" __global__ void __launch_bounds__(q8_mma_threads, 7)
gemv_q8_rows_mma32_headgroup_batched_f32x_f16(
    const int8_t *__restrict__ w, const __half *__restrict__ w_scale,
    const int8_t *__restrict__ plane, const float *__restrict__ plane_scale,
    float *__restrict__ y, int n, int k, int m, const int *x_rows,
    const int *__restrict__ y_rows, int y_row_stride, int y_first,
    int head_rows) {
    const Q8MmaPlane source{plane, plane_scale};
    const int n0 = static_cast<int>(blockIdx.x) * q8_mma_rows;
    const int weight_row0 = (n0 / head_rows) * head_rows;
    q8_mma_batch_tile<float, __half>(w, w_scale, &source, y, n, k, m, x_rows,
                                     y_rows, y_row_stride, y_first,
                                     weight_row0);
}

// ---------------------------------------------------------------------------
// The **small-N** int8 dense tile: the verify's `k + 1` rows.
//
// The shipped tile is 64 output rows x 64 token rows, which is the right shape
// for a prefill window and the wrong one for a 2..9-row verify: `rows_live`
// masks the staging, not the pipe, so at three rows it still issues every MMA,
// and its 64-row output tile puts `n` 2,560 on 40 blocks - 1.1 blocks a SM on a
// 36-SM card, a 55 % wave. Every dense q8 projection of a verify forward is that
// shape or narrower.
//
// This tile is the shipped arithmetic at the shape the verify has: **16 token
// rows (one `m16` A-tile) x 8 output rows a warp (one `n8` B-tile)**, two warps
// and 16 output rows a block, so `n` 2,560 is 160 blocks. The operands, the
// per-32 int32 accumulator and the fold after it are `q8_mma_tile`'s, and the
// products are **bit-identical** to `gemv_q8_rows_mma32_staged(_f32x)` for the
// same rows - `kernels/gemv.zig`'s gate asserts that word for word, not to a
// bound, which is what makes the tiling a speed change and not a numerics one.
//
// The activation operand is `Q8_1`-quantised, and **inline rather than through a
// plane**. That is the one thing the tile inherits from the prefill arm (and
// the reason the launch owes a KLD arm): `|x - Q8_1(x)| <= amax / 254` per
// 32-element block is the whole difference from `gemv_q8_rows_shared` and
// `gemv_q8_rows_f32x`. A plane would be one extra launch a projection - 192 of
// them across a verify forward at 2.85 us of bracket each, ~0.55 ms - which is
// most of the room this tile exists to take, so the quantiser runs inside the
// tile, on the 2..9 live rows, per output tile.
//
// Stage: `q8_small_stage_blocks` (4) contraction blocks of both operands are
// loaded before the barrier, so a warp keeps four 16-byte weight loads in
// flight. The tile is byte-bound, the verify shapes leave it 2-3 blocks a SM and
// 9 warps, and depth in the stage is the only way that grid feeds the pipe.
// Weight scales are fetched eight blocks at a time for `q8_mma_scale_group`'s
// reason (a per-block scale read is 32 B of sector for 2-4 B of scale).
// ---------------------------------------------------------------------------

/// Token rows the tile covers: one `m16n8k32` A-tile, so a verify's 2..9 rows is
/// one tile and never two.
static constexpr int q8_small_tokens = 16;
/// Output rows one warp owns: one `n8` B-tile, the narrowest the instruction has.
static constexpr int q8_small_rows = 8;
static constexpr int q8_small_warps = 2;
static constexpr int q8_small_threads = q8_small_warps * q8_mma_warp_threads;
/// Output rows one block owns.
static constexpr int q8_small_block_rows = q8_small_rows * q8_small_warps;

/// Contraction blocks one stage of loads covers, and its width in elements.
static constexpr int q8_small_stage_blocks = 4;
static constexpr int q8_small_stage_k = q8_small_stage_blocks * q8_mma_stage_k;

static_assert(q8_small_threads == 64, "two warps");
static_assert(q8_small_stage_k % q8_mma_scale_group == 0,
              "a stage is a whole number of scale groups");
static_assert(q8_mma_scale_group % q8_small_stage_blocks == 0,
              "a scale group is a whole number of stages");
static_assert(q8_small_tokens == 2 * q8_mma_m,
              "one wide A-tile is two narrow row tiles");
static_assert(q8_small_block_rows * 2 == q8_small_threads / 2,
              "one 16-byte half a weight row per lane covers the tile");

/// The block's shared state: the staged operands of one stage in flight and the
/// scale group the fold reads. The row stride is `q8_mma_row` (48 B), the one
/// `q8_mma_tile` measured free of bank conflicts for this fragment pattern.
struct Q8SmallTiles {
    int8_t activations[q8_small_stage_blocks][q8_small_tokens * q8_mma_row];
    int8_t weights[q8_small_stage_blocks][q8_small_block_rows * q8_mma_row];
    float activation_scales[q8_small_stage_blocks][q8_small_tokens];
    float weight_scales[q8_mma_scale_group][q8_small_block_rows];
};

/// Stages one stage of `q8_small_stage_blocks` contraction blocks starting at
/// `first`: the `Q8_1` codes of the live token rows and the int8 codes of the
/// block's weight rows.
///
/// Warp `w` owns the stage's blocks whose offset within it has parity `w`, so
/// both warps stage and neither sits out the quantisation. Within a block a
/// lane owns one 16-value half of one row - adjacent lanes are the two halves of
/// the same row, which is what makes the block's amax a two-lane shuffle; 16
/// weight rows x 2 halves is the warp's 32 lanes exactly.
///
/// A token row past `m` is written as zeros with a zero scale, once, by
/// `q8_small_tile`; it never carries a code and its product is never stored.
template <typename Source>
__device__ __forceinline__ void q8_small_stage(Q8SmallTiles &tiles,
                                               const Source *__restrict__ x,
                                               const int8_t *__restrict__ w,
                                               int n, int n0, int k, int m,
                                               int first) {
    const int thread = static_cast<int>(threadIdx.x);
    const int warp = thread / q8_mma_warp_threads;
    const int lane = thread % q8_mma_warp_threads;
    const int row = lane / 2;
    const int half = lane % 2;
    const bool live_token = row < m;

#pragma unroll
    for (int slot = 0; slot < q8_small_stage_blocks; ++slot) {
        if (slot % q8_small_warps != warp) {
            continue;
        }
        const int block = first + slot;
        const int column =
            block * q8_mma_stage_k + half * q8_mma_elements_per_thread;

        // The weight row: the codes are already int8, one 16-byte copy a lane.
        int *weight_codes = reinterpret_cast<int *>(
            &tiles.weights[slot][row * q8_mma_row +
                                half * q8_mma_elements_per_thread]);
        const int output_row = n0 + row;
        if (output_row < n) {
            const uint4 packed = *reinterpret_cast<const uint4 *>(
                w + static_cast<long>(output_row) * static_cast<long>(k) +
                column);
            weight_codes[0] = static_cast<int>(packed.x);
            weight_codes[1] = static_cast<int>(packed.y);
            weight_codes[2] = static_cast<int>(packed.z);
            weight_codes[3] = static_cast<int>(packed.w);
        } else {
            weight_codes[0] = 0;
            weight_codes[1] = 0;
            weight_codes[2] = 0;
            weight_codes[3] = 0;
        }

        // The token row, quantised: `q8_mma_stage`'s arithmetic, at this tile's
        // two lanes a row. The block's amax is a two-lane shuffle, so every lane
        // of the warp executes it.
        const Source *source =
            x + static_cast<long>(live_token ? row : 0) * static_cast<long>(k) +
            column;
        float largest = 0.0f;
        if (live_token) {
#pragma unroll
            for (int value = 0; value < q8_mma_elements_per_thread; ++value) {
                largest = fmaxf(largest, fabsf(q8_mma_source(source, value)));
            }
        }
        largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, 1u));
        if (live_token) {
            const float scale = largest > 0.0f ? largest / 127.0f : 1.0f;
            int *codes = reinterpret_cast<int *>(
                &tiles.activations[slot][row * q8_mma_row +
                                        half * q8_mma_elements_per_thread]);
#pragma unroll
            for (int word = 0; word < 4; ++word) {
                uint32_t packed = 0u;
#pragma unroll
                for (int byte = 0; byte < 4; ++byte) {
                    const float read = q8_mma_source(source, word * 4 + byte);
                    const float scaled = read / scale;
                    const float clamped =
                        fminf(127.0f, fmaxf(-127.0f, roundf(scaled)));
                    packed |=
                        (static_cast<uint32_t>(static_cast<int32_t>(clamped)) &
                         0xffu)
                        << (byte * 8);
                }
                codes[word] = static_cast<int>(packed);
            }
            if (half == 0) {
                tiles.activation_scales[slot][row] = scale;
            }
        }
    }
}

/// `q8_mma_scale_group_fetch` for the small tile's weight rows: one row a lane,
/// eight blocks' scales a lane, at the row stride this tile's shared scale band
/// uses.
template <typename Scale>
__device__ __forceinline__ void q8_small_scale_fetch(
    Q8SmallTiles &tiles, const Scale *__restrict__ w_scale, int n, int n0,
    int k, int group) {
    const int thread = static_cast<int>(threadIdx.x);
    if (thread >= q8_small_block_rows) {
        return;
    }
    const int scale_columns = k / q8_block_elems;
    const int row = thread;
    const int output_row = n0 + row;
    q8_scale_group_row<Scale, q8_small_block_rows>(
        &tiles.weight_scales[0][row],
        w_scale + static_cast<long>(output_row) *
                      static_cast<long>(scale_columns),
        group * q8_mma_scale_group, k / q8_mma_stage_k, scale_columns,
        output_row < n);
}

/// One `q8_small_block_rows` x `q8_small_tokens` tile of the int8 tensor-core
/// product with `Q8_1` activations quantised inline: every output word is
/// `q8_mma_tile`'s product on the same rows and the same quantised codes, up to
/// the tiling that puts the product there.
template <typename Source, typename Out, typename Scale>
__device__ __forceinline__ void q8_small_tile(
    const int8_t *__restrict__ w, const Scale *__restrict__ w_scale,
    const Source *__restrict__ x, Out *__restrict__ y, int n, int k, int m,
    int y_row_stride, int y_first) {
    __shared__ Q8SmallTiles tiles;

    const int thread = static_cast<int>(threadIdx.x);
    const int warp = thread / q8_mma_warp_threads;
    const int lane = thread % q8_mma_warp_threads;
    const int group = lane >> 2;
    const int quad = lane & 3;
    const int n0 = static_cast<int>(blockIdx.x) * q8_small_block_rows;
    if (m <= 0 || m > q8_small_tokens) {
        return;
    }

    // The rows past `m` never receive a code, so their slots are zeroed once -
    // the MMA runs every column regardless and a dead column's product is
    // discarded by the epilogue's `token < m`. One warp writes them, so no two
    // warps touch the same word.
    const int tile_row = lane / 2;
    const int tile_half = lane % 2;
    if (warp == 0 && tile_row >= m) {
        if (tile_half == 0) {
#pragma unroll
            for (int slot = 0; slot < q8_small_stage_blocks; ++slot) {
                tiles.activation_scales[slot][tile_row] = 0.0f;
            }
        }
#pragma unroll
        for (int slot = 0; slot < q8_small_stage_blocks; ++slot) {
            int *codes = reinterpret_cast<int *>(
                &tiles.activations[slot][tile_row * q8_mma_row +
                                        tile_half *
                                            q8_mma_elements_per_thread]);
            codes[0] = 0;
            codes[1] = 0;
            codes[2] = 0;
            codes[3] = 0;
        }
    }

    float sums[2][2];
#pragma unroll
    for (int token_half = 0; token_half < 2; ++token_half) {
        sums[token_half][0] = 0.0f;
        sums[token_half][1] = 0.0f;
    }

    const int blocks = k / q8_mma_stage_k;
    for (int first = 0; first < blocks; first += q8_small_stage_blocks) {
        if (first % q8_mma_scale_group == 0) {
            q8_small_scale_fetch<Scale>(tiles, w_scale, n, n0, k,
                                        first / q8_mma_scale_group);
        }
        q8_small_stage<Source>(tiles, x, w, n, n0, k, m, first);
        __syncthreads();

#pragma unroll
        for (int slot = 0; slot < q8_small_stage_blocks; ++slot) {
            const int low =
                (group) * q8_mma_row;
            const int high = (group + q8_mma_m) * q8_mma_row;
            const int weight_row = (warp * q8_small_rows + group) * q8_mma_row;
            const uint32_t a0 = *reinterpret_cast<const uint32_t *>(
                &tiles.activations[slot][low + quad * 4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t *>(
                &tiles.activations[slot][high + quad * 4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t *>(
                &tiles.activations[slot][low + q8_mma_k + quad * 4]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t *>(
                &tiles.activations[slot][high + q8_mma_k + quad * 4]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t *>(
                &tiles.weights[slot][weight_row + quad * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t *>(
                &tiles.weights[slot][weight_row + q8_mma_k + quad * 4]);

            int32_t block_sums[4] = {};
            q8_mma32_step(block_sums[0], block_sums[1], block_sums[2],
                          block_sums[3], a0, a1, a2, a3, b0, b1);

            // The one scale multiply per block, after the int32 accumulator, in
            // the shipped tile's order: `sums += q * (w_scale * x_scale)`.
            const int scale_slot = (first + slot) % q8_mma_scale_group;
            const int column = warp * q8_small_rows + quad * 2;
            const float first_scale = tiles.weight_scales[scale_slot][column];
            const float second_scale =
                tiles.weight_scales[scale_slot][column + 1];
#pragma unroll
            for (int token_half = 0; token_half < 2; ++token_half) {
                const float activation_scale = tiles.activation_scales[slot]
                                                             [group +
                                                              token_half *
                                                                  q8_mma_m];
                sums[token_half][0] = __fadd_rn(
                    sums[token_half][0],
                    __fmul_rn(__int2float_rn(block_sums[token_half * 2]),
                              __fmul_rn(first_scale, activation_scale)));
                sums[token_half][1] = __fadd_rn(
                    sums[token_half][1],
                    __fmul_rn(__int2float_rn(block_sums[token_half * 2 + 1]),
                              __fmul_rn(second_scale, activation_scale)));
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int token_half = 0; token_half < 2; ++token_half) {
        const int token = token_half * q8_mma_m + group;
        if (token < m) {
            Out *destination =
                y + static_cast<long>(token) *
                        static_cast<long>(y_row_stride) +
                y_first + n0 + warp * q8_small_rows;
            const int column = quad * 2;
            q8_mma_store(destination, column, sums[token_half][0]);
            q8_mma_store(destination, column + 1, sums[token_half][1]);
        }
    }
}

// The four entry points: f32 and bf16 activation rows into f32 and bf16
// products, each over the f32 and the f16 block-scale layouts the int8 family
// ships (`dense_int8.scalesF16Enabled`).
extern "C" __global__ void __launch_bounds__(q8_small_threads)
gemv_q8_rows_mma32_small_f32x(const int8_t *__restrict__ w,
                              const float *__restrict__ w_scale,
                              const float *__restrict__ x,
                              float *__restrict__ y, int n, int k, int m,
                              int y_row_stride, int y_first) {
    q8_small_tile<float, float, float>(w, w_scale, x, y, n, k, m,
                                       y_row_stride, y_first);
}

extern "C" __global__ void __launch_bounds__(q8_small_threads)
gemv_q8_rows_mma32_small_f32x_f16(const int8_t *__restrict__ w,
                                  const __half *__restrict__ w_scale,
                                  const float *__restrict__ x,
                                  float *__restrict__ y, int n, int k, int m,
                                  int y_row_stride, int y_first) {
    q8_small_tile<float, float, __half>(w, w_scale, x, y, n, k, m,
                                        y_row_stride, y_first);
}

extern "C" __global__ void __launch_bounds__(q8_small_threads)
gemv_q8_rows_mma32_small(const int8_t *__restrict__ w,
                         const float *__restrict__ w_scale,
                         const __nv_bfloat16 *__restrict__ x,
                         __nv_bfloat16 *__restrict__ y, int n, int k, int m,
                         int y_row_stride, int y_first) {
    q8_small_tile<__nv_bfloat16, __nv_bfloat16, float>(w, w_scale, x, y, n, k,
                                                       m, y_row_stride,
                                                       y_first);
}

extern "C" __global__ void __launch_bounds__(q8_small_threads)
gemv_q8_rows_mma32_small_f16(const int8_t *__restrict__ w,
                             const __half *__restrict__ w_scale,
                             const __nv_bfloat16 *__restrict__ x,
                             __nv_bfloat16 *__restrict__ y, int n, int k,
                             int m, int y_row_stride, int y_first) {
    q8_small_tile<__nv_bfloat16, __nv_bfloat16, __half>(w, w_scale, x, y, n,
                                                        k, m, y_row_stride,
                                                        y_first);
}

// ---------------------------------------------------------------------------
// The **fold-free** arm: one int32 accumulator over the whole contraction and
// one scale multiply at the end.
//
// The shipped tile folds every 32-element block (`q8_mma_batch_tile`'s epilogue)
// because its weight scale and its activation scale are both per block. That
// fold is **57.3 % of the instruction stream and owns 64 of the kernel's 72
// registers** - the 32 f32 sums and the 32 int32 block sums - which holds
// occupancy at 7 blocks / 28 warps against a shared-memory cap of 10
// (`.agents/tasks/gdn-family-term-2026-12-16.md` §2, ncu at the engine's walk
// 2,048: MIO throttle 33.8 %, barrier 13.1 %).
//
// Fold-free needs one scale per **output row** and one per **token**, so it is
// not a kernel tweak: it is the per-row layout (`dense_int8.foldfreeEnabled`)
// plus a per-row activation quantiser (below) plus this tile. It changes the
// dense weights' arithmetic and owes a KLD arm; `INFERNO_DENSE_INT8_FOLDFREE`
// is the switch and it is **off by default**.
//
// The accumulator is the same `m16n8k32` `satfinite` int32 one: |acc| <= k * 127
// * 127, which is 9.9e7 at the deepest dense contraction (6,144) against an
// int32's 2.1e9, so nothing saturates. The fold's order is the shipped one's -
// `q * (weight_scale * activation_scale)` - applied once instead of per block.
// ---------------------------------------------------------------------------

/// One activation row quantised to int8 on **one scale for the whole row**:
/// `scale = amax / 127`, `round(x / scale)` half away from zero, a zero row
/// getting `scale = 1` - the per-block quantiser's arithmetic at the width the
/// fold-free layout's scale covers (`.agents/tasks/gdn-family-term-2026-12-16.md`
/// §2). One block a row, four warps reducing the amax and then writing codes.
template <typename Source>
__device__ __forceinline__ void q8_quantize_row_foldfree(
    const Source *__restrict__ source, int8_t *__restrict__ values_out,
    float *__restrict__ scales_out, int columns) {
    const int row = static_cast<int>(blockIdx.x);
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread % q8_mma_warp_threads;
    const int warp = thread / q8_mma_warp_threads;
    const long base = static_cast<long>(row) * static_cast<long>(columns);

    float largest = 0.0f;
    for (int index = thread; index < columns; index += q8_quantize_threads) {
        largest = fmaxf(largest, fabsf(q8_mma_source(source + base, index)));
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
    }
    __shared__ float row_scale[q8_quantize_threads];
    if (lane == 0) {
        row_scale[warp] = largest;
    }
    __syncthreads();
    if (thread == 0) {
        float widest = 0.0f;
#pragma unroll
        for (int w = 0; w < q8_quantize_warps; ++w) {
            widest = fmaxf(widest, row_scale[w]);
        }
        const float scale = widest > 0.0f ? widest / 127.0f : 1.0f;
        // The scale is the one thing written once a row; the second loop reads
        // it back out of shared rather than each thread recomputing the amax.
        row_scale[0] = scale;
        scales_out[row] = scale;
    }
    __syncthreads();
    const float scale = row_scale[0];

    int8_t *values_row = values_out + base;
    for (int index = thread; index < columns; index += q8_quantize_threads) {
        const float value = q8_mma_source(source + base, index);
        const float scaled = value / scale;
        const float clamped = fminf(127.0f, fmaxf(-127.0f, roundf(scaled)));
        values_row[index] = static_cast<int8_t>(clamped);
    }
}

// One FP32 scale per activation row: `gemv_q8_quantize_rows_f32`'s fold-free
// sibling, the plane `gemv_q8_rows_foldfree_batched_f32x` reads.
extern "C" __global__ void __launch_bounds__(q8_quantize_threads)
gemv_q8_quantize_rows_foldfree_f32(const float *__restrict__ source,
                                   int8_t *__restrict__ values_out,
                                   float *__restrict__ scales_out, int columns,
                                   int rows) {
    if (static_cast<int>(blockIdx.x) >= rows) {
        return;
    }
    q8_quantize_row_foldfree<float>(source, values_out, scales_out, columns);
}

// The BF16-activation form: the GDN projections' plane.
extern "C" __global__ void __launch_bounds__(q8_quantize_threads)
gemv_q8_quantize_rows_foldfree_bf16(const __nv_bfloat16 *__restrict__ source,
                                    int8_t *__restrict__ values_out,
                                    float *__restrict__ scales_out, int columns,
                                    int rows) {
    if (static_cast<int>(blockIdx.x) >= rows) {
        return;
    }
    q8_quantize_row_foldfree<__nv_bfloat16>(
        source, values_out, scales_out, columns);
}

/// `q8_mma_batch_tile` with **one int32 accumulator over the whole `k`** and one
/// fold at the end: the tile `gemv_q8_rows_foldfree_batched` launches.
///
/// The operand staging, the fragments, the instruction and the epilogue are the
/// shipped tile's, line for line; what is gone is the per-block `block_sums`
/// array, the 32 f32 `sums` accumulator and the eight-stage scale group, which
/// together are the register wall the fold-free layout removes. The scales are
/// loaded once, into shared, before the loop: one per token and one per output
/// row.
template <typename Out, typename Scale>
__device__ __forceinline__ void q8_foldfree_tile(
    const int8_t *__restrict__ w, const Scale *__restrict__ w_scale,
    const Q8MmaPlane *__restrict__ plane, Out *__restrict__ y, int n, int k,
    int m, const int *__restrict__ x_rows, const int *__restrict__ y_rows,
    int y_row_stride, int y_first) {
    __shared__ Q8MmaData tiles;
    __shared__ float activation_scales[q8_mma_tokens];
    __shared__ float weight_scales[q8_mma_rows];
    __shared__ int activation_rows[q8_mma_tokens];

    const int lane = static_cast<int>(threadIdx.x) % q8_mma_warp_threads;
    const int warp = static_cast<int>(threadIdx.x) / q8_mma_warp_threads;
    const int group = lane >> 2;
    const int quad = lane & 3;
    const int warp_row = (warp / 2) * q8_mma_rows_per_warp;
    const int warp_column = (warp % 2) * q8_mma_columns_per_warp;
    const int m0 = static_cast<int>(blockIdx.y) * q8_mma_tokens;
    const int n0 = static_cast<int>(blockIdx.x) * q8_mma_rows;
    const int rows_live = m - m0 < q8_mma_tokens ? m - m0 : q8_mma_tokens;
    if (rows_live <= 0) {
        return;
    }

    // 128 threads for 64 activation rows and 64 output rows: the row's own scale
    // word, once for the whole contraction, in the same breath as the row map.
    const int thread = static_cast<int>(threadIdx.x);
    if (thread < q8_mma_tokens) {
        int token = m0 + thread;
        if (token >= m) {
            token = m - 1;
        }
        const int source_row = (x_rows != nullptr) ? x_rows[token] : token;
        activation_rows[thread] = source_row;
        activation_scales[thread] = plane->scales[source_row];
    } else {
        const int row = thread - q8_mma_tokens;
        const int output_row = n0 + row;
        weight_scales[row] =
            (output_row < n) ? q8_scale_value(w_scale[output_row]) : 0.0f;
    }
    __syncthreads();

    int32_t accumulator[q8_mma_tiles][q8_mma_tiles][2] = {};

    const int blocks = k / q8_mma_stage_k;
    for (int block = 0; block < blocks; ++block) {
        q8_mma_data_stage(tiles, plane, activation_rows, rows_live, w, n, n0, k,
                          block, 0);
        __syncthreads();

        uint32_t a_fragments[q8_mma_wide_tiles][4];
        uint32_t b_fragments[q8_mma_tiles][2];
#pragma unroll
        for (int wi = 0; wi < q8_mma_wide_tiles; ++wi) {
            const int low = (warp_row + wi * q8_mma_wide_rows + group) *
                            q8_mma_row;
            const int high = low + q8_mma_m * q8_mma_row;
            a_fragments[wi][0] = *reinterpret_cast<const uint32_t *>(
                &tiles.activations[low + quad * 4]);
            a_fragments[wi][1] = *reinterpret_cast<const uint32_t *>(
                &tiles.activations[high + quad * 4]);
            a_fragments[wi][2] = *reinterpret_cast<const uint32_t *>(
                &tiles.activations[low + q8_mma_k + quad * 4]);
            a_fragments[wi][3] = *reinterpret_cast<const uint32_t *>(
                &tiles.activations[high + q8_mma_k + quad * 4]);
        }
#pragma unroll
        for (int ni = 0; ni < q8_mma_tiles; ++ni) {
            const int row = (warp_column + ni * q8_mma_n + group) * q8_mma_row;
            b_fragments[ni][0] = *reinterpret_cast<const uint32_t *>(
                &tiles.weights[row + quad * 4]);
            b_fragments[ni][1] = *reinterpret_cast<const uint32_t *>(
                &tiles.weights[row + q8_mma_k + quad * 4]);
        }
#pragma unroll
        for (int wi = 0; wi < q8_mma_wide_tiles; ++wi) {
#pragma unroll
            for (int ni = 0; ni < q8_mma_tiles; ++ni) {
                q8_mma32_step(accumulator[2 * wi][ni][0],
                              accumulator[2 * wi][ni][1],
                              accumulator[2 * wi + 1][ni][0],
                              accumulator[2 * wi + 1][ni][1], a_fragments[wi][0],
                              a_fragments[wi][1], a_fragments[wi][2],
                              a_fragments[wi][3], b_fragments[ni][0],
                              b_fragments[ni][1]);
            }
        }
        __syncthreads();
    }

    // The one fold a product: `sums = q * (weight_row_scale * activation_scale)`,
    // the factor order the per-block fold multiplies its two scales in.
#pragma unroll
    for (int mi = 0; mi < q8_mma_tiles; ++mi) {
        const int token = m0 + warp_row + mi * q8_mma_m + group;
        if (token < m) {
            const float activation =
                activation_scales[warp_row + mi * q8_mma_m + group];
            Out *destination =
                (y_rows != nullptr)
                    ? y + static_cast<long>(y_rows[token]) * static_cast<long>(n) +
                          n0 + warp_column
                    : y + static_cast<long>(token) *
                              static_cast<long>(y_row_stride) +
                          y_first + n0 + warp_column;
#pragma unroll
            for (int ni = 0; ni < q8_mma_tiles; ++ni) {
                const int scale_column = warp_column + ni * q8_mma_n + quad * 2;
                const int column = ni * q8_mma_n + quad * 2;
                q8_mma_store(destination, column,
                             __fmul_rn(
                                 __int2float_rn(accumulator[mi][ni][0]),
                                 __fmul_rn(weight_scales[scale_column],
                                           activation)));
                q8_mma_store(destination, column + 1,
                             __fmul_rn(
                                 __int2float_rn(accumulator[mi][ni][1]),
                                 __fmul_rn(weight_scales[scale_column + 1],
                                           activation)));
            }
        }
    }
}

// The fold-free BF16-product entry point: the GDN projections' form
// (`gemv_q8_rows_mma32_batched`'s argument list, word for word).
extern "C" __global__ void __launch_bounds__(q8_mma_threads)
gemv_q8_rows_foldfree_batched(const int8_t *__restrict__ w,
                              const float *__restrict__ w_scale,
                              const int8_t *__restrict__ plane,
                              const float *__restrict__ plane_scale,
                              __nv_bfloat16 *__restrict__ y, int n, int k, int m,
                              const int *x_rows,
                              const int *__restrict__ y_rows,
                              int y_row_stride) {
    const Q8MmaPlane source{plane, plane_scale};
    q8_foldfree_tile<__nv_bfloat16, float>(w, w_scale, &source, y, n, k, m,
                                           x_rows, y_rows, y_row_stride, 0);
}

extern "C" __global__ void __launch_bounds__(q8_mma_threads)
gemv_q8_rows_foldfree_batched_f16(const int8_t *__restrict__ w,
                                  const __half *__restrict__ w_scale,
                                  const int8_t *__restrict__ plane,
                                  const float *__restrict__ plane_scale,
                                  __nv_bfloat16 *__restrict__ y, int n, int k,
                                  int m, const int *x_rows,
                                  const int *__restrict__ y_rows,
                                  int y_row_stride) {
    const Q8MmaPlane source{plane, plane_scale};
    q8_foldfree_tile<__nv_bfloat16, __half>(w, w_scale, &source, y, n, k, m,
                                            x_rows, y_rows, y_row_stride, 0);
}

// The fold-free f32 product: the dense projections and the shared expert.
extern "C" __global__ void __launch_bounds__(q8_mma_threads)
gemv_q8_rows_foldfree_batched_f32x(const int8_t *__restrict__ w,
                                   const float *__restrict__ w_scale,
                                   const int8_t *__restrict__ plane,
                                   const float *__restrict__ plane_scale,
                                   float *__restrict__ y, int n, int k, int m,
                                   const int *x_rows,
                                   const int *__restrict__ y_rows,
                                   int y_row_stride, int y_first) {
    const Q8MmaPlane source{plane, plane_scale};
    q8_foldfree_tile<float, float>(w, w_scale, &source, y, n, k, m, x_rows,
                                   y_rows, y_row_stride, y_first);
}

extern "C" __global__ void __launch_bounds__(q8_mma_threads)
gemv_q8_rows_foldfree_batched_f32x_f16(const int8_t *__restrict__ w,
                                       const __half *__restrict__ w_scale,
                                       const int8_t *__restrict__ plane,
                                       const float *__restrict__ plane_scale,
                                       float *__restrict__ y, int n, int k,
                                       int m, const int *x_rows,
                                       const int *__restrict__ y_rows,
                                       int y_row_stride, int y_first) {
    const Q8MmaPlane source{plane, plane_scale};
    q8_foldfree_tile<float, __half>(w, w_scale, &source, y, n, k, m, x_rows,
                                    y_rows, y_row_stride, y_first);
}

// ---------------------------------------------------------------------------
// The **blocked fold**: one scale per `fold_elements` contracted elements on
// both operands, where `fold_elements` is a multiple of the 32-element stage.
//
// The shipped tile folds every 32-element block, because that is the width of
// the Q8_1 scale; the fold-free tile above folds once over the whole `k`, which
// costs +0.00895 KLD because a per-row weight grid is 10-100x coarser in the
// interior of a row with outliers (`.agents/tasks/gdn-foldfree-2026-12-16.md`
// §3). This is the arm between them: the fold count is `k / fold_elements`, so
// 64/128/256 delete half, three quarters and seven eighths of the epilogue while
// a per-block scale still tracks the local magnitude.
//
// It is a trade, not a free cut: the f32 sums and the int32 block sums are both
// live, so the register count is the shipped tile's 72 and the occupancy stays
// at 7 blocks a SM. What it deletes is instructions; the fold-free arm's 1.223x
// needed its 56 registers and 9 blocks a SM as well.
// ---------------------------------------------------------------------------

/// One activation row's block scales and codes: one warp a block of `block`
/// elements, so the amax is a shuffle and the division is the reference's.
///
/// `block` is a multiple of `q8_block_elems` (32); a block of zeros gets
/// `scale = 1`, which is `gemv_q8_quantize_rows_bf16`'s rule at this width.
template <typename Source>
__device__ __forceinline__ void q8_quantize_block(
    const Source *__restrict__ source, int8_t *__restrict__ values_out,
    float *__restrict__ scales_out, int columns, int rows, int block) {
    const int lane = static_cast<int>(threadIdx.x) % q8_mma_warp_threads;
    const int warp = static_cast<int>(threadIdx.x) / q8_mma_warp_threads;
    const int blocks_per_row = columns / block;
    const int global = static_cast<int>(blockIdx.x) * q8_quantize_warps + warp;
    const int row = global / blocks_per_row;
    if (row >= rows) {
        return;
    }
    const int which = global % blocks_per_row;
    const long start =
        static_cast<long>(row) * static_cast<long>(columns) +
        static_cast<long>(which) * static_cast<long>(block);
    float largest = 0.0f;
    for (int index = lane; index < block; index += q8_mma_warp_threads) {
        largest = fmaxf(largest, fabsf(q8_mma_source(source + start, index)));
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
    }
    const float scale = largest > 0.0f ? largest / 127.0f : 1.0f;
    for (int index = lane; index < block; index += q8_mma_warp_threads) {
        const float value = q8_mma_source(source + start, index);
        const float clamped =
            fminf(127.0f, fmaxf(-127.0f, roundf(value / scale)));
        values_out[start + index] = static_cast<int8_t>(clamped);
    }
    if (lane == 0) {
        scales_out[static_cast<long>(row) * blocks_per_row + which] = scale;
    }
}

extern "C" __global__ void __launch_bounds__(q8_quantize_threads)
gemv_q8_quantize_rows_blocked_f32(const float *__restrict__ source,
                                 int8_t *__restrict__ values_out,
                                 float *__restrict__ scales_out, int columns,
                                 int rows, int block) {
    q8_quantize_block<float>(source, values_out, scales_out, columns, rows, block);
}

extern "C" __global__ void __launch_bounds__(q8_quantize_threads)
gemv_q8_quantize_rows_blocked_bf16(const __nv_bfloat16 *__restrict__ source,
                                   int8_t *__restrict__ values_out,
                                   float *__restrict__ scales_out, int columns,
                                   int rows, int block) {
    q8_quantize_block<__nv_bfloat16>(source, values_out, scales_out, columns,
                                     rows, block);
}

/// `q8_foldfree_tile`'s staging and fragments with the **blocked** fold: the
/// int32 accumulator runs `fold_blocks` stages (one block scale's worth) and is
/// folded into the f32 sums once, in the shipped fold's order -
/// `sums += q * (weight_scale * activation_scale)`.
///
/// `fold_blocks = k / fold_elements / q8_mma_stage_k` ... i.e. one scale covers
/// `fold_blocks * 32` contracted elements, and the scale index of group `g` is
/// `g` out of `k / (fold_blocks * 32)` per row.
template <typename Out, int FoldBlocks>
__device__ __forceinline__ void q8_blocked_tile(
    const int8_t *__restrict__ w, const float *__restrict__ w_scale,
    const Q8MmaPlane *__restrict__ plane, Out *__restrict__ y, int n, int k,
    int m, const int *__restrict__ x_rows, const int *__restrict__ y_rows,
    int y_row_stride, int y_first) {
    __shared__ Q8MmaData tiles;
    __shared__ Q8MmaScaleGroup scales;
    __shared__ int activation_rows[q8_mma_tokens];

    const int lane = static_cast<int>(threadIdx.x) % q8_mma_warp_threads;
    const int warp = static_cast<int>(threadIdx.x) / q8_mma_warp_threads;
    const int group = lane >> 2;
    const int quad = lane & 3;
    const int warp_row = (warp / 2) * q8_mma_rows_per_warp;
    const int warp_column = (warp % 2) * q8_mma_columns_per_warp;
    const int m0 = static_cast<int>(blockIdx.y) * q8_mma_tokens;
    const int n0 = static_cast<int>(blockIdx.x) * q8_mma_rows;
    const int rows_live = m - m0 < q8_mma_tokens ? m - m0 : q8_mma_tokens;
    if (rows_live <= 0) {
        return;
    }

    const int thread = static_cast<int>(threadIdx.x);
    if (thread < q8_mma_tokens) {
        int token = m0 + thread;
        if (token >= m) {
            token = m - 1;
        }
        activation_rows[thread] = (x_rows != nullptr) ? x_rows[token] : token;
    }
    __syncthreads();

    float sums[q8_mma_tiles][q8_mma_tiles][2];
#pragma unroll
    for (int mi = 0; mi < q8_mma_tiles; ++mi) {
#pragma unroll
        for (int ni = 0; ni < q8_mma_tiles; ++ni) {
            sums[mi][ni][0] = 0.0f;
            sums[mi][ni][1] = 0.0f;
        }
    }

    const int blocks = k / q8_mma_stage_k;
    const int scale_columns = blocks / FoldBlocks;
    for (int which = 0; which < scale_columns; ++which) {
        // The scale stream is the batched fetch the shipped tile uses: eight
        // fold-blocks of one row's scales are 32 contiguous bytes, i.e. one
        // sector, where one at a time is eight. Unbatched, that over-fetch is
        // 2.00x of the kernel on its own (the shipped tile's comment records
        // the counter: 13.42 GB of sectors for 1.68 GB of scales).
        const int slot = which % q8_mma_scale_group;
        if (slot == 0) {
            q8_mma_scale_group_fetch(scales, plane, activation_rows, rows_live,
                                     w_scale, n, n0, k,
                                     which / q8_mma_scale_group, scale_columns,
                                     0, scale_columns);
        }

        int32_t block_sums[q8_mma_tiles][q8_mma_tiles][2] = {};
#pragma unroll
        for (int sub = 0; sub < FoldBlocks; ++sub) {
            q8_mma_data_stage(tiles, plane, activation_rows, rows_live, w, n, n0,
                              k, which * FoldBlocks + sub, 0);
            __syncthreads();

            uint32_t a_fragments[q8_mma_wide_tiles][4];
            uint32_t b_fragments[q8_mma_tiles][2];
#pragma unroll
            for (int wi = 0; wi < q8_mma_wide_tiles; ++wi) {
                const int low = (warp_row + wi * q8_mma_wide_rows + group) *
                                q8_mma_row;
                const int high = low + q8_mma_m * q8_mma_row;
                a_fragments[wi][0] = *reinterpret_cast<const uint32_t *>(
                    &tiles.activations[low + quad * 4]);
                a_fragments[wi][1] = *reinterpret_cast<const uint32_t *>(
                    &tiles.activations[high + quad * 4]);
                a_fragments[wi][2] = *reinterpret_cast<const uint32_t *>(
                    &tiles.activations[low + q8_mma_k + quad * 4]);
                a_fragments[wi][3] = *reinterpret_cast<const uint32_t *>(
                    &tiles.activations[high + q8_mma_k + quad * 4]);
            }
#pragma unroll
            for (int ni = 0; ni < q8_mma_tiles; ++ni) {
                const int row = (warp_column + ni * q8_mma_n + group) * q8_mma_row;
                b_fragments[ni][0] = *reinterpret_cast<const uint32_t *>(
                    &tiles.weights[row + quad * 4]);
                b_fragments[ni][1] = *reinterpret_cast<const uint32_t *>(
                    &tiles.weights[row + q8_mma_k + quad * 4]);
            }
#pragma unroll
            for (int wi = 0; wi < q8_mma_wide_tiles; ++wi) {
#pragma unroll
                for (int ni = 0; ni < q8_mma_tiles; ++ni) {
                    q8_mma32_step(block_sums[2 * wi][ni][0],
                                  block_sums[2 * wi][ni][1],
                                  block_sums[2 * wi + 1][ni][0],
                                  block_sums[2 * wi + 1][ni][1],
                                  a_fragments[wi][0], a_fragments[wi][1],
                                  a_fragments[wi][2], a_fragments[wi][3],
                                  b_fragments[ni][0], b_fragments[ni][1]);
                }
            }
            __syncthreads();
        }

        // The one fold this block: `sums += q * (weight_scale * activation_scale)`.
#pragma unroll
        for (int ni = 0; ni < q8_mma_tiles; ++ni) {
            const int column = warp_column + ni * q8_mma_n + quad * 2;
            const float first = scales.weight[slot][column];
            const float second = scales.weight[slot][column + 1];
#pragma unroll
            for (int mi = 0; mi < q8_mma_tiles; ++mi) {
                const float activation =
                    scales.activation[slot][warp_row + mi * q8_mma_m + group];
                sums[mi][ni][0] = __fadd_rn(
                    sums[mi][ni][0],
                    __fmul_rn(__int2float_rn(block_sums[mi][ni][0]),
                              __fmul_rn(first, activation)));
                sums[mi][ni][1] = __fadd_rn(
                    sums[mi][ni][1],
                    __fmul_rn(__int2float_rn(block_sums[mi][ni][1]),
                              __fmul_rn(second, activation)));
            }
        }
        // The next group's scale write must not race this fold's reads.
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < q8_mma_tiles; ++mi) {
        const int token = m0 + warp_row + mi * q8_mma_m + group;
        if (token < m) {
            Out *destination =
                (y_rows != nullptr)
                    ? y + static_cast<long>(y_rows[token]) * static_cast<long>(n) +
                          n0 + warp_column
                    : y + static_cast<long>(token) *
                              static_cast<long>(y_row_stride) +
                          y_first + n0 + warp_column;
#pragma unroll
            for (int ni = 0; ni < q8_mma_tiles; ++ni) {
                const int column = ni * q8_mma_n + quad * 2;
                q8_mma_store(destination, column, sums[mi][ni][0]);
                q8_mma_store(destination, column + 1, sums[mi][ni][1]);
            }
        }
    }
}

// The blocked-fold entries, one kernel a fold width: a runtime fold width put
// four inlined copies in one kernel and nvcc gave each its own `__shared__`,
// which is 28,672 B a block against the 7,168 the tile needs (3 blocks a SM
// instead of the register cap's 7). `FoldStages` is stages a fold, so the block
// width the caller's scales cover is `FoldStages * 32`.
#define INFERNO_Q8_BLOCKED_ENTRY(NAME, STAGES)                                 \
    extern "C" __global__ void __launch_bounds__(q8_mma_threads, 7)            \
        NAME(const int8_t *__restrict__ w, const float *__restrict__ w_scale,  \
             const int8_t *__restrict__ plane,                                 \
             const float *__restrict__ plane_scale,                            \
             __nv_bfloat16 *__restrict__ y, int n, int k, int m,               \
             const int *x_rows, const int *__restrict__ y_rows,                \
             int y_row_stride) {                                               \
        const Q8MmaPlane source{plane, plane_scale};                           \
        q8_blocked_tile<__nv_bfloat16, STAGES>(w, w_scale, &source, y, n, k, m, \
                                               x_rows, y_rows, y_row_stride,   \
                                               0);                             \
    }                                                                          \
    extern "C" __global__ void __launch_bounds__(q8_mma_threads, 7)            \
        NAME##_f32x(const int8_t *__restrict__ w,                              \
                    const float *__restrict__ w_scale,                         \
                    const int8_t *__restrict__ plane,                          \
                    const float *__restrict__ plane_scale,                     \
                    float *__restrict__ y, int n, int k, int m,                \
                    const int *x_rows, const int *__restrict__ y_rows,         \
                    int y_row_stride, int y_first) {                           \
        const Q8MmaPlane source{plane, plane_scale};                           \
        q8_blocked_tile<float, STAGES>(w, w_scale, &source, y, n, k, m, x_rows, \
                                       y_rows, y_row_stride, y_first);         \
    }

INFERNO_Q8_BLOCKED_ENTRY(gemv_q8_rows_blocked1_batched, 1)
INFERNO_Q8_BLOCKED_ENTRY(gemv_q8_rows_blocked2_batched, 2)
INFERNO_Q8_BLOCKED_ENTRY(gemv_q8_rows_blocked4_batched, 4)
INFERNO_Q8_BLOCKED_ENTRY(gemv_q8_rows_blocked8_batched, 8)

// The BF16-activation entry point: `gemv_q8_rows_tiled`'s product.
extern "C" __global__ void __launch_bounds__(q8_mma_threads)
gemv_q8_rows_mma(const int8_t *__restrict__ w,
                 const float *__restrict__ w_scale,
                 const __nv_bfloat16 *__restrict__ x, __nv_bfloat16 *__restrict__ y,
                 int n, int k, int m, const int *__restrict__ x_rows,
                 const int *__restrict__ y_rows, int y_row_stride) {
    q8_mma_tile<__nv_bfloat16, __nv_bfloat16, float>(w, w_scale, x, y, n, k, m,
                                                     x_rows, y_rows,
                                                     y_row_stride, 0);
}

extern "C" __global__ void __launch_bounds__(q8_mma_threads)
gemv_q8_rows_mma_f16(const int8_t *__restrict__ w,
                     const __half *__restrict__ w_scale,
                     const __nv_bfloat16 *__restrict__ x,
                     __nv_bfloat16 *__restrict__ y, int n, int k, int m,
                     const int *__restrict__ x_rows,
                     const int *__restrict__ y_rows, int y_row_stride) {
    q8_mma_tile<__nv_bfloat16, __nv_bfloat16, __half>(
        w, w_scale, x, y, n, k, m, x_rows, y_rows, y_row_stride, 0);
}

// The **staged** BF16-activation entry point: `gemv_q8_rows_mma`'s product out of a
// `Q8_1` plane the caller quantised once (`gemv_q8_quantize_rows_bf16`). Bit-identical
// to the inline tile by construction and asserted so by the gate.
extern "C" __global__ void __launch_bounds__(q8_mma_threads)
gemv_q8_rows_mma_staged(const int8_t *__restrict__ w,
                        const float *__restrict__ w_scale,
                        const int8_t *__restrict__ plane,
                        const float *__restrict__ plane_scale,
                        __nv_bfloat16 *__restrict__ y, int n, int k, int m,
                        const int *__restrict__ x_rows,
                        const int *__restrict__ y_rows, int y_row_stride) {
    const Q8MmaPlane source{plane, plane_scale};
    q8_mma_tile<Q8MmaPlane, __nv_bfloat16, float>(w, w_scale, &source, y, n, k,
                                                  m, x_rows, y_rows,
                                                  y_row_stride, 0);
}

extern "C" __global__ void __launch_bounds__(q8_mma_threads)
gemv_q8_rows_mma_staged_f16(const int8_t *__restrict__ w,
                            const __half *__restrict__ w_scale,
                            const int8_t *__restrict__ plane,
                            const float *__restrict__ plane_scale,
                            __nv_bfloat16 *__restrict__ y, int n, int k, int m,
                            const int *__restrict__ x_rows,
                            const int *__restrict__ y_rows,
                            int y_row_stride) {
    const Q8MmaPlane source{plane, plane_scale};
    q8_mma_tile<Q8MmaPlane, __nv_bfloat16, __half>(
        w, w_scale, &source, y, n, k, m, x_rows, y_rows, y_row_stride, 0);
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
