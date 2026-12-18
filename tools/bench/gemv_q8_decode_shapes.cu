// The dense Q8 decode GEMV family at the shapes a **1-token layer-split step**
// launches: per-launch device time, achieved GB/s and grid shape against the
// measured HBM ceilings, for the shipped kernel and the four candidate swings.
//
// Why: the decode kernel audit (rank 0, 14 layers, `INFERNO_KERNEL_AUDIT=1
// INFERNO_KERNEL_AUDIT_TOKENS=1`) puts the four Q8 families at 3.18 ms of rank
// 0's 9.55 ms sampled device time (33.5 %), and the audit's per-shape table
// names the grid each launch runs on. What it does not say is the rate: the
// same table mixes the o_proj and shared-down launches under one grid row, so
// the per-shape bytes have to be carried here to price the family term by term.
//
// **Two ceilings, not one.** `kCopyGbs` is `d2d_hbm_gib_s` (397.5 GiB/s = 427
// GB/s, `THEORY.md` §1) and it is a *copy*: 1 GiB read and 1 GiB written at
// once. A decode GEMV reads a weight and writes a few hundred floats, so the
// figure that bounds it is the **read-only** ceiling `kReadCeilingGbs` = 474.2
// GB/s (`hbm_read_ceiling.cu`, 20 passes over 2 GiB, 1,728 blocks). The
// difference is why `in_proj_qkv` reads at 451 GB/s without being an error.
//
// **What the arms are** (`.agents/tasks/k2-dense-q8-gemv-2026-12-17.md` has the
// matrix and the in-situ A/B):
//
//   shipped   the tree's own entry point, compiled from `gemv.cu` here
//   staged    the activation row copied once per block into shared memory at a
//             bank-conflict-free stride (K1's swing, `nvfp4_stage_stride`'s
//             16-element sibling `kQ8UnitStageStride`)
//   split     the decode split's grid: `split_rows_per_block` (8) rows to a
//             64-thread block, four times the blocks over the same rows
//   unroll2/4 the unit loop loading 2 or 4 weight units before consuming any,
//             with the `fmaf` chain still ascending in unit order
//
// Every arm is compared against the shipped arm word for word before it is
// timed (`OUTPUT WORDS DIFFER` aborts the run).
//
// **The candidate arms predate W7-Q8's prefetch.** `shipped` carries the
// 2-ahead weight+scale `prefetch.global.L2`; the staged/split/unroll arms
// beside it do not, so the bench over-prices every one of them by the
// prefetch's worth (staged reads 48.5 us on o_proj against shipped's 43.1 -
// that is the prefetch, not staging: with the prefetch in both it is 43.3
// against 43.1). Give an arm the prefetch before pricing it
// (`.agents/tasks/w8-q8b-f32x-staging-2026-12-17.md` §4).
//
// **`--flush` is the in-situ condition** and `--bracket` is the audit's own
// instrument: the two are not interchangeable. A per-launch event pair puts the
// host's launch latency inside the interval and quantises to ~2 us, which is
// coarser than every difference this family has; `--flush` times by double
// difference instead (see the arm loop).
//
// The shapes are the model's own (config: hidden 2,560; GDN conv_dim 10,240 and
// value_dim 6,144; attention width 24 x 256 = 6,144; shared expert 640; kv_dim
// 2 x 256 = 512) and each one launches **once per token**:
//
//   gemv_q8_rows      (bf16 x)   10,240 x 2,560   GDN in_proj_qkv
//   gemv_q8_rows      (bf16 x)    6,144 x 2,560   GDN in_proj_z
//   gemv_q8_rows      (bf16 x)    2,560 x 6,144   GDN out_proj
//   gemv_q8_pair_f32x (f32 x)     2 x 640 x 2,560 shared expert gate/up
//   gemv_q8_pair_f32x (f32 x)     2 x 512 x 2,560 attention k/v
//   gemv_q8_rows_f32x (f32 x)     2,560 x 640     shared expert down
//   gemv_q8_rows_f32x (f32 x)     2,560 x 6,144   attention o_proj
//   gemv_q8_qsplit_f32x          12,288 x 2,560   attention q_proj
//   gemv_q8_rows      (bf16 x)   248,320 x 2,560  rank 3's decode head
//
// The head is `gemv_q8_rows_f32` in the step - the same `gemv_q8_block` body
// with the f32 store - and it is the largest shape of the family: 248,320 rows
// (the model's whole vocabulary) x 2,560 is 715 MB a token, which is more than
// the four GDN shapes together. It is the shape an unrolled unit loop could most
// easily hurt, and it is not on rank 0, so nothing in the rank-0 audit covers
// it.
//
// Every timed launch reads a **different weight copy**: the small matrices are
// 1.6-3.7 MB against this card's 32 MiB L2, so a single copy would measure a
// warm hit and not the step, which streams 9.9 GB between reads of the same
// matrix. `copies` is chosen so the total exceeds the L2 by 2x or more.
//
//   nvcc -arch=sm_120a -gencode arch=compute_120a,code=sm_120a \
//        -D__CUDA_ARCH_SPECIFIC__=1 -O3 -o gemv_q8_decode_shapes \
//        gemv_q8_decode_shapes.cu
//   tools/gpu-lock.sh ./gemv_q8_decode_shapes 30
//   tools/gpu-lock.sh ./gemv_q8_decode_shapes 40 --flush   (the in-situ condition:
//         a 256 MB read flush and a double-difference interval per arm)
//   tools/gpu-lock.sh ./gemv_q8_decode_shapes 30 --bracket  (the audit's own
//         per-launch event pair, ~2 us quantisation)

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

// Relative, so the harness reads the kernels of the tree it lives in.
#include "../../core/src/kernels/gemv.cu"

namespace {

constexpr double kCopyGbs = 427.0;  // d2d_hbm_gib_s: copy traffic, THEORY.md §1
constexpr double kReadCeilingGbs = 474.2;  // hbm_read_ceiling.cu, read-only
constexpr int kRowsPerBlock = 32;       // gemv_rows_per_block
constexpr int kThreads = 256;           // gemv_block_threads

enum class Kind { Rows, RowsF32x, PairF32x, QSplitF32x };

struct Case {
    const char *name;
    Kind kind;
    int n;
    int k;
    int head_dim;
};

constexpr Case kCases[] = {
    {"q8_rows in_proj_qkv", Kind::Rows, 10240, 2560, 0},
    {"q8_rows in_proj_z", Kind::Rows, 6144, 2560, 0},
    {"q8_rows out_proj", Kind::Rows, 2560, 6144, 0},
    {"q8_pair shared g/u", Kind::PairF32x, 640, 2560, 0},
    {"q8_pair attn k/v", Kind::PairF32x, 512, 2560, 0},
    {"q8_rows_f32x shared down", Kind::RowsF32x, 2560, 640, 0},
    {"q8_rows_f32x attn o_proj", Kind::RowsF32x, 2560, 6144, 0},
    {"q8_qsplit q_proj", Kind::QSplitF32x, 12288, 2560, 256},
    {"q8_rows head (f32 st)", Kind::Rows, 248320, 2560, 0},
};

/// One weight matrix's copies, a float scale plane per copy and the outputs.
struct Buffers {
    int copies = 0;
    std::vector<int8_t *> codes;
    std::vector<float *> scales;
    std::vector<int8_t *> codes2;
    std::vector<float *> scales2;
    void *x = nullptr;
    void *y = nullptr;
    void *y2 = nullptr;
};

/// Bytes one launch reads: int8 codes plus one f32 scale per 32 contracted
/// elements, `dense_int8.block_elements`.
double launch_bytes(const Case &c) {
    const double codes = static_cast<double>(c.n) * c.k;
    const double scales = static_cast<double>(c.n) * (c.k / q8_block_elems) * 4.0;
    const double matrices = c.kind == Kind::PairF32x ? 2.0 : 1.0;
    return matrices * (codes + scales);
}

const char *grid_text(const Case &c, char *out, size_t out_bytes) {
    const int blocks = (c.n + kRowsPerBlock - 1) / kRowsPerBlock;
    if (c.kind == Kind::PairF32x) {
        std::snprintf(out, out_bytes, "%dx2", blocks);
    } else {
        std::snprintf(out, out_bytes, "%dx1", blocks);
    }
    return out;
}

void launch(const Case &c, Buffers &b, int copy) {
    // The activation is the same row for every launch, as it is in the step;
    // `y` is one output row per element of n.
    if (c.kind == Kind::Rows) {
        gemv_q8_rows<<<dim3((c.n + kRowsPerBlock - 1) / kRowsPerBlock, 1, 1),
                       kThreads>>>(
            b.codes[copy], b.scales[copy],
            static_cast<const __nv_bfloat16 *>(b.x),
            static_cast<__nv_bfloat16 *>(b.y), c.n, c.k, 1, nullptr, nullptr,
            c.n, 0, nullptr, nullptr, nullptr, 0, 0);
    } else if (c.kind == Kind::RowsF32x) {
        gemv_q8_rows_f32x<<<dim3((c.n + kRowsPerBlock - 1) / kRowsPerBlock, 1, 1),
                            kThreads>>>(
            b.codes[copy], b.scales[copy], static_cast<const float *>(b.x),
            static_cast<float *>(b.y), c.n, c.k, 1, nullptr, nullptr, c.n, 0,
            nullptr, nullptr, nullptr, 0, 0);
    } else if (c.kind == Kind::PairF32x) {
        gemv_q8_pair_f32x<<<dim3((c.n + kRowsPerBlock - 1) / kRowsPerBlock, 2, 1),
                            kThreads>>>(
            b.codes[copy], b.scales[copy], static_cast<float *>(b.y),
            b.codes2[copy], b.scales2[copy], static_cast<float *>(b.y2), nullptr,
            static_cast<const float *>(b.x), c.n, c.k);
    } else {
        gemv_q8_qsplit_f32x<<<dim3((c.n + kRowsPerBlock - 1) / kRowsPerBlock, 1, 1),
                              kThreads>>>(
            b.codes[copy], b.scales[copy], static_cast<const float *>(b.x),
            static_cast<float *>(b.y), static_cast<float *>(b.y2), c.n, c.k,
            c.head_dim);
    }
}

// ---------------------------------------------------------------------------
// The two candidate swings, as variants beside the shipped arm.
//
// **What they attack.** The shipped f32-activation body reads `x` straight from
// global memory, and lane `l` of a row owns unit `l + 8i` of 16 floats: a
// warp-level 4-byte load of one element of a unit therefore touches eight
// 128-byte lines, and one unit costs sixteen such loads beside one 16-byte
// weight load. K1 (`gemv_nvfp4_f32_split_grouped`) measured the same term on the
// f32 NVFP4 family - 5.6 SM-cycles per activation warp instruction against the
// weight load's 1 - and fixed it by staging the row once per block in shared
// memory at a stride that puts a row's eight lanes on eight different banks.
//
// `kQ8UnitStageStride` is that stride for a **16**-element unit (K1's 36 was for
// 32): the eight lanes read floats `20*l + j` apart, and `20*l mod 32` is
// 0,20,8,28,16,4,24,12 - eight distinct banks - where the natural 16 would put
// all eight lanes on two banks.
//
// **Bit-identity.** The stage holds the activation's own f32 bits at a different
// address. The lanes, the k-strided unit order, `dot_q8_16_f32x`'s four-term
// chains and the `fmaf(partial, scale, acc)` chain are the shipped ones.
constexpr int kQ8UnitStageStride = 20;

__device__ __forceinline__ float q8_row_acc_staged(
    const int8_t *__restrict__ w,
    const float *__restrict__ w_scale,
    const float *__restrict__ stage, int n, int k) {
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.x),
                                     gemv_rows_per_block);
    if (slot.row >= n) {
        return 0.0f;
    }
    const int8_t *w_row =
        w + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
    const float *s_row = w_scale + static_cast<size_t>(slot.row) *
                                       static_cast<size_t>(k / q8_block_elems);
    const int units = k / 16;
    float acc = 0.0f;
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 codes = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        const float partial =
            dot_q8_16_f32x(codes, stage + static_cast<size_t>(unit) *
                                         kQ8UnitStageStride);
        acc = fmaf(partial, s_row[unit / q8_units_per_block], acc);
    }
    const float total = reduce_row_group(acc, slot.group_mask);
    return (slot.chunk_lane == 0) ? total : 0.0f;
}

__device__ __forceinline__ void stage_f32_row(
    const float *__restrict__ x, int k, float *stage) {
    const int thread_count = static_cast<int>(blockDim.x);
    for (int index = static_cast<int>(threadIdx.x); index < k;
         index += thread_count) {
        stage[(index / 16) * kQ8UnitStageStride + (index % 16)] = x[index];
    }
}

__global__ void __launch_bounds__(256)
bench_q8_rows_f32x_staged(const int8_t *__restrict__ w,
                          const float *__restrict__ w_scale,
                          const float *__restrict__ x, float *__restrict__ y,
                          int n, int k) {
    extern __shared__ float stage[];
    stage_f32_row(x, k, stage);
    __syncthreads();
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.x),
                                     gemv_rows_per_block);
    const float total = q8_row_acc_staged(w, w_scale, stage, n, k);
    if (slot.row < n && slot.chunk_lane == 0) {
        y[slot.row] = total;
    }
}

__global__ void __launch_bounds__(256)
bench_q8_pair_f32x_staged(const int8_t *__restrict__ w_first,
                          const float *__restrict__ s_first,
                          float *__restrict__ y_first,
                          const int8_t *__restrict__ w_second,
                          const float *__restrict__ s_second,
                          float *__restrict__ y_second,
                          const float *__restrict__ x, int n, int k) {
    extern __shared__ float stage[];
    stage_f32_row(x, k, stage);
    __syncthreads();
    const bool second = blockIdx.y != 0;
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.x),
                                     gemv_rows_per_block);
    const float total = q8_row_acc_staged(
        second ? w_second : w_first, second ? s_second : s_first, stage, n, k);
    if (slot.row < n && slot.chunk_lane == 0) {
        (second ? y_second : y_first)[slot.row] = total;
    }
}

// The other candidate: the same rows over four times the blocks, two warps to a
// block (the NVFP4 decode split's grid). `row_slot_at` with 8 rows per block
// changes only which block a row lands in, so it is bit-identical too.
constexpr int kSplitWarps = 2;
constexpr int kSplitThreads = kSplitWarps * 32;
constexpr int kSplitRowsPerBlock = kSplitWarps * (32 / 8);

__device__ __forceinline__ float q8_row_acc_split(
    const int8_t *__restrict__ w, const float *__restrict__ w_scale,
    const float *__restrict__ x, int n, int k) {
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.x),
                                     kSplitRowsPerBlock);
    if (slot.row >= n) {
        return 0.0f;
    }
    const int8_t *w_row =
        w + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
    const float *s_row = w_scale + static_cast<size_t>(slot.row) *
                                       static_cast<size_t>(k / q8_block_elems);
    const int units = k / 16;
    float acc = 0.0f;
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 codes = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        const float partial = dot_q8_16_f32x(codes, x + unit * 16);
        acc = fmaf(partial, s_row[unit / q8_units_per_block], acc);
    }
    const float total = reduce_row_group(acc, slot.group_mask);
    return (slot.chunk_lane == 0) ? total : 0.0f;
}

__global__ void __launch_bounds__(kSplitThreads)
bench_q8_rows_f32x_split(const int8_t *__restrict__ w,
                         const float *__restrict__ w_scale,
                         const float *__restrict__ x, float *__restrict__ y,
                         int n, int k) {
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.x),
                                     kSplitRowsPerBlock);
    const float total = q8_row_acc_split(w, w_scale, x, n, k);
    if (slot.row < n && slot.chunk_lane == 0) {
        y[slot.row] = total;
    }
}

__global__ void __launch_bounds__(kSplitThreads)
bench_q8_pair_f32x_split(const int8_t *__restrict__ w_first,
                         const float *__restrict__ s_first,
                         float *__restrict__ y_first,
                         const int8_t *__restrict__ w_second,
                         const float *__restrict__ s_second,
                         float *__restrict__ y_second,
                         const float *__restrict__ x, int n, int k) {
    const bool second = blockIdx.y != 0;
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.x),
                                     kSplitRowsPerBlock);
    const float total = q8_row_acc_split(
        second ? w_second : w_first, second ? s_second : s_first, x, n, k);
    if (slot.row < n && slot.chunk_lane == 0) {
        (second ? y_second : y_first)[slot.row] = total;
    }
}

// ---------------------------------------------------------------------------
// The third candidate: **unroll the unit loop** so a warp keeps `kUnroll`
// 16-byte weight loads in flight instead of one.
//
// Why this shape of the fix: the family's achieved rate tracks the block count
// and with it the resident warps per SM - 320 blocks 451 GB/s, 192 blocks 434,
// 80 blocks 388 - and the decode split (which balances the blocks but not the
// total warps) does not move the 2,560-row shapes at all (45.6 -> 46.1 us).
// Total warps are fixed at `n * 8 / 32` by the eight lanes a row owns, so the
// only lever that raises what each warp has outstanding is the loop body: it
// now loads `kUnroll` units before consuming any of them.
//
// The fmaf chain stays ascending in unit order (`unit`, `unit + 8`, ...), so
// every output word is the shipped arm's.
template <int kUnroll>
__device__ __forceinline__ float q8_row_acc_f32x_unrolled(
    const int8_t *__restrict__ w, const float *__restrict__ w_scale,
    const float *__restrict__ x, int n, int k) {
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.x),
                                     gemv_rows_per_block);
    if (slot.row >= n) {
        return 0.0f;
    }
    const int8_t *w_row =
        w + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
    const float *s_row = w_scale + static_cast<size_t>(slot.row) *
                                       static_cast<size_t>(k / q8_block_elems);
    const int units = k / 16;
    float acc = 0.0f;
    int unit = slot.chunk_lane;
    const int span = gemv_lanes_per_row * kUnroll;
    for (; unit + gemv_lanes_per_row * (kUnroll - 1) < units; unit += span) {
        uint4 codes[kUnroll];
        float partial[kUnroll];
#pragma unroll
        for (int i = 0; i < kUnroll; ++i) {
            const int at = unit + i * gemv_lanes_per_row;
            codes[i] = *reinterpret_cast<const uint4 *>(w_row + at * 16);
        }
#pragma unroll
        for (int i = 0; i < kUnroll; ++i) {
            const int at = unit + i * gemv_lanes_per_row;
            partial[i] = dot_q8_16_f32x(codes[i], x + at * 16);
        }
#pragma unroll
        for (int i = 0; i < kUnroll; ++i) {
            const int at = unit + i * gemv_lanes_per_row;
            acc = fmaf(partial[i], s_row[at / q8_units_per_block], acc);
        }
    }
    for (; unit < units; unit += gemv_lanes_per_row) {
        const uint4 codes = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        const float partial = dot_q8_16_f32x(codes, x + unit * 16);
        acc = fmaf(partial, s_row[unit / q8_units_per_block], acc);
    }
    const float total = reduce_row_group(acc, slot.group_mask);
    return (slot.chunk_lane == 0) ? total : 0.0f;
}

template <int kUnroll>
__device__ __forceinline__ float q8_row_acc_bf16_unrolled(
    const int8_t *__restrict__ w, const float *__restrict__ w_scale,
    const __nv_bfloat16 *__restrict__ x, int n, int k) {
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.x),
                                     gemv_rows_per_block);
    if (slot.row >= n) {
        return 0.0f;
    }
    const int8_t *w_row =
        w + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
    const float *s_row = w_scale + static_cast<size_t>(slot.row) *
                                       static_cast<size_t>(k / q8_block_elems);
    const int units = k / 16;
    float acc = 0.0f;
    int unit = slot.chunk_lane;
    const int span = gemv_lanes_per_row * kUnroll;
    for (; unit + gemv_lanes_per_row * (kUnroll - 1) < units; unit += span) {
        uint4 codes[kUnroll];
        float partial[kUnroll];
#pragma unroll
        for (int i = 0; i < kUnroll; ++i) {
            const int at = unit + i * gemv_lanes_per_row;
            codes[i] = *reinterpret_cast<const uint4 *>(w_row + at * 16);
        }
#pragma unroll
        for (int i = 0; i < kUnroll; ++i) {
            const int at = unit + i * gemv_lanes_per_row;
            const uint4 xa = *reinterpret_cast<const uint4 *>(x + at * 16);
            const uint4 xb = *reinterpret_cast<const uint4 *>(x + at * 16 + 8);
            partial[i] = dot_q8_16_bf16(codes[i], xa, xb);
        }
#pragma unroll
        for (int i = 0; i < kUnroll; ++i) {
            const int at = unit + i * gemv_lanes_per_row;
            acc = fmaf(partial[i], s_row[at / q8_units_per_block], acc);
        }
    }
    for (; unit < units; unit += gemv_lanes_per_row) {
        const uint4 codes = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        const uint4 xa = *reinterpret_cast<const uint4 *>(x + unit * 16);
        const uint4 xb = *reinterpret_cast<const uint4 *>(x + unit * 16 + 8);
        const float partial = dot_q8_16_bf16(codes, xa, xb);
        acc = fmaf(partial, s_row[unit / q8_units_per_block], acc);
    }
    const float total = reduce_row_group(acc, slot.group_mask);
    return (slot.chunk_lane == 0) ? total : 0.0f;
}

template <int kUnroll>
__global__ void __launch_bounds__(256)
bench_q8_rows_f32x_unrolled(const int8_t *__restrict__ w,
                            const float *__restrict__ w_scale,
                            const float *__restrict__ x,
                            float *__restrict__ y, int n, int k) {
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.x),
                                     gemv_rows_per_block);
    const float total = q8_row_acc_f32x_unrolled<kUnroll>(w, w_scale, x, n, k);
    if (slot.row < n && slot.chunk_lane == 0) {
        y[slot.row] = total;
    }
}

template <int kUnroll>
__global__ void __launch_bounds__(256)
bench_q8_rows_unrolled(const int8_t *__restrict__ w,
                       const float *__restrict__ w_scale,
                       const __nv_bfloat16 *__restrict__ x,
                       __nv_bfloat16 *__restrict__ y, int n, int k) {
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.x),
                                     gemv_rows_per_block);
    const float total = q8_row_acc_bf16_unrolled<kUnroll>(w, w_scale, x, n, k);
    if (slot.row < n && slot.chunk_lane == 0) {
        store_bf16_row(y, slot.row, total);
    }
}

template <int kUnroll>
__global__ void __launch_bounds__(256)
bench_q8_pair_f32x_unrolled(const int8_t *__restrict__ w_first,
                            const float *__restrict__ s_first,
                            float *__restrict__ y_first,
                            const int8_t *__restrict__ w_second,
                            const float *__restrict__ s_second,
                            float *__restrict__ y_second,
                            const float *__restrict__ x, int n, int k) {
    const bool second = blockIdx.y != 0;
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.x),
                                     gemv_rows_per_block);
    const float total = q8_row_acc_f32x_unrolled<kUnroll>(
        second ? w_second : w_first, second ? s_second : s_first, x, n, k);
    if (slot.row < n && slot.chunk_lane == 0) {
        (second ? y_second : y_first)[slot.row] = total;
    }
}

enum class Arm { Shipped, Staged, Split, StagedSplit, Unroll2, Unroll4 };

const char *arm_label(Arm arm) {
    switch (arm) {
        case Arm::Shipped: return "shipped";
        case Arm::Staged: return "staged";
        case Arm::Split: return "split";
        case Arm::StagedSplit: return "stg+split";
        case Arm::Unroll2: return "unroll2";
        case Arm::Unroll4: return "unroll4";
    }
    return "?";
}

/// Which arms apply to a case: the staged body is for the f32-activation
/// family, the split grid for the forms its row count leaves at 32-80 blocks,
/// and the unrolled bodies for every form the shipping row body serves.
bool arm_applies(const Case &c, Arm arm) {
    if (arm == Arm::Shipped) return true;
    if (c.kind == Kind::QSplitF32x) return false;  // its store is head-mapped
    if (arm == Arm::Staged) return c.kind != Kind::Rows;
    if (arm == Arm::StagedSplit) return c.kind == Kind::PairF32x;
    if (arm == Arm::Split) return true;
    return true;
}

// The BF16-activation split: `gemv_q8_block`'s body on the decode split's grid.
__device__ __forceinline__ float q8_row_acc_split_bf16(
    const int8_t *__restrict__ w, const float *__restrict__ w_scale,
    const __nv_bfloat16 *__restrict__ x, int n, int k) {
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.x),
                                     kSplitRowsPerBlock);
    if (slot.row >= n) {
        return 0.0f;
    }
    const int8_t *w_row =
        w + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
    const float *s_row = w_scale + static_cast<size_t>(slot.row) *
                                       static_cast<size_t>(k / q8_block_elems);
    const int units = k / 16;
    float acc = 0.0f;
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 codes = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        const uint4 xa = *reinterpret_cast<const uint4 *>(x + unit * 16);
        const uint4 xb = *reinterpret_cast<const uint4 *>(x + unit * 16 + 8);
        const float partial = dot_q8_16_bf16(codes, xa, xb);
        acc = fmaf(partial, s_row[unit / q8_units_per_block], acc);
    }
    const float total = reduce_row_group(acc, slot.group_mask);
    return (slot.chunk_lane == 0) ? total : 0.0f;
}

__global__ void __launch_bounds__(kSplitThreads)
bench_q8_rows_split(const int8_t *__restrict__ w,
                    const float *__restrict__ w_scale,
                    const __nv_bfloat16 *__restrict__ x,
                    __nv_bfloat16 *__restrict__ y, int n, int k) {
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.x),
                                     kSplitRowsPerBlock);
    const float total = q8_row_acc_split_bf16(w, w_scale, x, n, k);
    if (slot.row < n && slot.chunk_lane == 0) {
        store_bf16_row(y, slot.row, total);
    }
}

// Staged activation on the split grid, for the pair forms.
__global__ void __launch_bounds__(kSplitThreads)
bench_q8_pair_f32x_staged_split(const int8_t *__restrict__ w_first,
                                const float *__restrict__ s_first,
                                float *__restrict__ y_first,
                                const int8_t *__restrict__ w_second,
                                const float *__restrict__ s_second,
                                float *__restrict__ y_second,
                                const float *__restrict__ x, int n, int k) {
    extern __shared__ float stage[];
    stage_f32_row(x, k, stage);
    __syncthreads();
    const bool second = blockIdx.y != 0;
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.x),
                                     kSplitRowsPerBlock);
    const int8_t *w = second ? w_second : w_first;
    const float *s = second ? s_second : s_first;
    float acc = 0.0f;
    if (slot.row < n) {
        const int8_t *w_row =
            w + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
        const float *s_row = s + static_cast<size_t>(slot.row) *
                                    static_cast<size_t>(k / q8_block_elems);
        const int units = k / 16;
        for (int unit = slot.chunk_lane; unit < units;
             unit += gemv_lanes_per_row) {
            const uint4 codes =
                *reinterpret_cast<const uint4 *>(w_row + unit * 16);
            const float partial =
                dot_q8_16_f32x(codes, stage + static_cast<size_t>(unit) *
                                            kQ8UnitStageStride);
            acc = fmaf(partial, s_row[unit / q8_units_per_block], acc);
        }
        acc = reduce_row_group(acc, slot.group_mask);
    }
    if (slot.row < n && slot.chunk_lane == 0) {
        (second ? y_second : y_first)[slot.row] = acc;
    }
}

void launch_arm(const Case &c, Buffers &b, int copy, Arm arm) {
    if (arm == Arm::Shipped) {
        launch(c, b, copy);
        return;
    }
    const size_t stage_bytes =
        static_cast<size_t>(c.k / 16) * kQ8UnitStageStride * sizeof(float);
    if (arm == Arm::Staged) {
        const dim3 grid{static_cast<unsigned>((c.n + kRowsPerBlock - 1) /
                                              kRowsPerBlock), 1, 1};
        if (c.kind == Kind::PairF32x) {
            bench_q8_pair_f32x_staged<<<dim3(grid.x, 2, 1), kThreads, stage_bytes>>>(
                b.codes[copy], b.scales[copy], static_cast<float *>(b.y),
                b.codes2[copy], b.scales2[copy], static_cast<float *>(b.y2),
                static_cast<const float *>(b.x), c.n, c.k);
        } else {
            bench_q8_rows_f32x_staged<<<grid, kThreads, stage_bytes>>>(
                b.codes[copy], b.scales[copy], static_cast<const float *>(b.x),
                static_cast<float *>(b.y), c.n, c.k);
        }
        return;
    }
    const dim3 grid{static_cast<unsigned>((c.n + kSplitRowsPerBlock - 1) /
                                          kSplitRowsPerBlock), 1, 1};
    if (arm == Arm::StagedSplit) {
        bench_q8_pair_f32x_staged_split<<<dim3(grid.x, 2, 1), kSplitThreads,
                                          stage_bytes>>>(
            b.codes[copy], b.scales[copy], static_cast<float *>(b.y),
            b.codes2[copy], b.scales2[copy], static_cast<float *>(b.y2),
            static_cast<const float *>(b.x), c.n, c.k);
        return;
    }
    if (arm == Arm::Unroll2 || arm == Arm::Unroll4) {
        const dim3 full{static_cast<unsigned>((c.n + kRowsPerBlock - 1) /
                                              kRowsPerBlock), 1, 1};
        const bool two = arm == Arm::Unroll2;
        if (c.kind == Kind::PairF32x) {
            if (two) {
                bench_q8_pair_f32x_unrolled<2><<<dim3(full.x, 2, 1), kThreads>>>(
                    b.codes[copy], b.scales[copy], static_cast<float *>(b.y),
                    b.codes2[copy], b.scales2[copy], static_cast<float *>(b.y2),
                    static_cast<const float *>(b.x), c.n, c.k);
            } else {
                bench_q8_pair_f32x_unrolled<4><<<dim3(full.x, 2, 1), kThreads>>>(
                    b.codes[copy], b.scales[copy], static_cast<float *>(b.y),
                    b.codes2[copy], b.scales2[copy], static_cast<float *>(b.y2),
                    static_cast<const float *>(b.x), c.n, c.k);
            }
        } else if (c.kind == Kind::Rows) {
            if (two) {
                bench_q8_rows_unrolled<2><<<full, kThreads>>>(
                    b.codes[copy], b.scales[copy],
                    static_cast<const __nv_bfloat16 *>(b.x),
                    static_cast<__nv_bfloat16 *>(b.y), c.n, c.k);
            } else {
                bench_q8_rows_unrolled<4><<<full, kThreads>>>(
                    b.codes[copy], b.scales[copy],
                    static_cast<const __nv_bfloat16 *>(b.x),
                    static_cast<__nv_bfloat16 *>(b.y), c.n, c.k);
            }
        } else {
            if (two) {
                bench_q8_rows_f32x_unrolled<2><<<full, kThreads>>>(
                    b.codes[copy], b.scales[copy],
                    static_cast<const float *>(b.x),
                    static_cast<float *>(b.y), c.n, c.k);
            } else {
                bench_q8_rows_f32x_unrolled<4><<<full, kThreads>>>(
                    b.codes[copy], b.scales[copy],
                    static_cast<const float *>(b.x),
                    static_cast<float *>(b.y), c.n, c.k);
            }
        }
        return;
    }
    if (c.kind == Kind::PairF32x) {
        bench_q8_pair_f32x_split<<<dim3(grid.x, 2, 1), kSplitThreads>>>(
            b.codes[copy], b.scales[copy], static_cast<float *>(b.y),
            b.codes2[copy], b.scales2[copy], static_cast<float *>(b.y2),
            static_cast<const float *>(b.x), c.n, c.k);
    } else if (c.kind == Kind::Rows) {
        bench_q8_rows_split<<<grid, kSplitThreads>>>(
            b.codes[copy], b.scales[copy],
            static_cast<const __nv_bfloat16 *>(b.x),
            static_cast<__nv_bfloat16 *>(b.y), c.n, c.k);
    } else {
        bench_q8_rows_f32x_split<<<grid, kSplitThreads>>>(
            b.codes[copy], b.scales[copy], static_cast<const float *>(b.x),
            static_cast<float *>(b.y), c.n, c.k);
    }
}

}  // namespace

// The L2 flush `--flush` runs ahead of every timed launch: a read of 256 MB, so
// the lines it leaves in the 32 MiB L2 are **clean** and the timed launch does
// not pay for the writeback a memset would leave behind. The condition is the
// decode step's own (9.9 GB streamed between reads of one matrix), and it is
// what makes the bench reproduce the in-situ per-launch time: without it a
// cache-policy arm reads 10-13 % fast and flat in place (W7-Q8's note).
__global__ void bench_flush_l2(const uint4 *__restrict__ src, size_t units,
                               uint32_t *__restrict__ out) {
    uint32_t acc = 0;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < units; i += stride) {
        const uint4 value = src[i];
        acc ^= value.x ^ value.y ^ value.z ^ value.w;
    }
    if (acc == 0xdeadbeefu) {
        out[0] = acc;
    }
}

int main(int argc, char **argv) {
    int iterations = 30;
    bool bracket = false;
    bool flush = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bracket") == 0) {
            // The engine audit's instrument: an event pair recorded around each
            // launch, created and destroyed per launch. Reproduces whatever the
            // audit's per-launch numbers carry beyond the kernel's own time.
            bracket = true;
        } else if (std::strcmp(argv[i], "--flush") == 0) {
            // The in-situ condition: a 256 MB **read** queued before every timed
            // launch, so the weights and the L2 contents the previous launch
            // left behind are gone - what the decode step runs in, where 9.9 GB
            // is streamed between reads of the same matrix. Without it the
            // bench over-credits cache-policy arms by 10-13 % (`__ldcs`
            // measured -9.6..-12.9 % un-flushed and flat in place: W7-Q8's
            // note). Timing is the double difference (see the arm loop), so
            // neither the flush nor an event pair is inside the interval;
            // `--bracket --flush` keeps the audit's per-launch bracket instead.
            flush = true;
        } else if (argv[i][0] != '-') {
            iterations = std::atoi(argv[i]);
        }
    }

    uint4 *flush_src = nullptr;
    uint32_t *flush_out = nullptr;
    const size_t flush_bytes = 256u * 1024u * 1024u;
    if (flush) {
        if (cudaMalloc(&flush_src, flush_bytes) != cudaSuccess ||
            cudaMalloc(&flush_out, sizeof(uint32_t)) != cudaSuccess) {
            std::printf("flush buffer allocation failed\n");
            return 1;
        }
        cudaMemset(flush_src, 3, flush_bytes);
        cudaDeviceSynchronize();
    }

    uint32_t seed = 0x1234567u;
    auto next = [&seed]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return static_cast<float>(seed >> 8) * (1.0f / 16777216.0f) - 0.5f;
    };

    std::printf("%-26s %-10s %8s %9s %9s %7s %7s  %s\n", "case", "arm", "MB",
                "us", "GB/s", "% copy", "% read", "grid");
    cudaEvent_t start{}, stop{};
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    for (const Case &c : kCases) {
        const double bytes = launch_bytes(c);
        // Copies so the sampled reads exceed the card's 32 MiB L2 by 2x.
        const double one_copy = bytes;
        int copies = static_cast<int>(64.0 * 1024 * 1024 / one_copy);
        if (copies < 4) copies = 4;
        if (copies > 64) copies = 64;

        Buffers b;
        b.copies = copies;
        b.codes.resize(copies);
        b.scales.resize(copies);
        const bool paired = c.kind == Kind::PairF32x;
        if (paired) {
            b.codes2.resize(copies);
            b.scales2.resize(copies);
        }
        std::vector<int8_t> host_codes(static_cast<size_t>(c.n) * c.k);
        std::vector<float> host_scales(
            static_cast<size_t>(c.n) * (c.k / q8_block_elems));
        for (auto &v : host_codes) {
            v = static_cast<int8_t>(static_cast<int>(next() * 200.0f));
        }
        for (auto &v : host_scales) v = 0.01f + 0.001f * next();
        for (int i = 0; i < copies; ++i) {
            cudaMalloc(&b.codes[i], host_codes.size());
            cudaMalloc(&b.scales[i], host_scales.size() * sizeof(float));
            cudaMemcpy(b.codes[i], host_codes.data(), host_codes.size(),
                       cudaMemcpyHostToDevice);
            cudaMemcpy(b.scales[i], host_scales.data(),
                       host_scales.size() * sizeof(float), cudaMemcpyHostToDevice);
            if (paired) {
                // A distinct matrix for the second half: the step's k and v (or
                // gate and up) are different weights, so sharing one copy would
                // let the first half warm the second's bytes in L2.
                for (auto &v : host_codes) {
                    v = static_cast<int8_t>(static_cast<int>(next() * 200.0f));
                }
                for (auto &v : host_scales) v = 0.01f + 0.001f * next();
                cudaMalloc(&b.codes2[i], host_codes.size());
                cudaMalloc(&b.scales2[i], host_scales.size() * sizeof(float));
                cudaMemcpy(b.codes2[i], host_codes.data(), host_codes.size(),
                           cudaMemcpyHostToDevice);
                cudaMemcpy(b.scales2[i], host_scales.data(),
                           host_scales.size() * sizeof(float),
                           cudaMemcpyHostToDevice);
            }
        }
        const size_t x_bytes =
            static_cast<size_t>(c.k) * (c.kind == Kind::Rows ? 2 : 4);
        cudaMalloc(&b.x, x_bytes);
        cudaMemset(b.x, 1, x_bytes);
        cudaMalloc(&b.y, static_cast<size_t>(c.n) * 4);
        cudaMalloc(&b.y2, static_cast<size_t>(c.n) * 4);

        // Warm-up: faults the cubin and the buffers in.
        for (int w = 0; w < 3; ++w) launch(c, b, w % copies);
        cudaDeviceSynchronize();

        // Bit-identity of every arm that applies, before anything is timed: the
        // variant's words against the shipped arm's on the same weight copy.
        std::vector<float> shipped_out(static_cast<size_t>(c.n));
        std::vector<float> shipped_out2(static_cast<size_t>(c.n));
        int words_differ = 0;
        for (Arm arm : {Arm::Shipped, Arm::Staged, Arm::Split, Arm::StagedSplit,
                        Arm::Unroll2, Arm::Unroll4}) {
            if (!arm_applies(c, arm)) continue;
            launch_arm(c, b, 0, arm);
            cudaDeviceSynchronize();
            std::vector<float> got(static_cast<size_t>(c.n));
            std::vector<float> got2(static_cast<size_t>(c.n));
            cudaMemcpy(got.data(), b.y, got.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(got2.data(), b.y2, got2.size() * 4, cudaMemcpyDeviceToHost);
            if (arm == Arm::Shipped) {
                shipped_out = got;
                shipped_out2 = got2;
            } else {
                for (size_t i = 0; i < got.size(); ++i) {
                    if (std::memcmp(&got[i], &shipped_out[i], 4) != 0) ++words_differ;
                    if (c.kind == Kind::PairF32x &&
                        std::memcmp(&got2[i], &shipped_out2[i], 4) != 0) {
                        ++words_differ;
                    }
                }
            }
        }

        // The flush-only baseline the `--flush` double difference subtracts:
        // the same `iterations` flushes with no launch behind them.
        double flush_baseline_us = 0.0;
        if (flush && !bracket) {
            cudaEventRecord(start);
            for (int i = 0; i < iterations; ++i) {
                bench_flush_l2<<<1728, 256>>>(flush_src, flush_bytes / 16,
                                              flush_out);
            }
            cudaEventRecord(stop);
            cudaEventSynchronize(stop);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, start, stop);
            flush_baseline_us = ms * 1000.0 / iterations;
        }

        for (Arm arm : {Arm::Shipped, Arm::Staged, Arm::Split, Arm::StagedSplit,
                        Arm::Unroll2, Arm::Unroll4}) {
            if (!arm_applies(c, arm)) continue;
            // One event pair around the whole run of launches, each launch
            // reading a different copy: the per-launch steady-state device time
            // with the event-record overhead paid once, and every read cold.
            double us = 0.0;
            if (!bracket && !flush) {
                cudaEventRecord(start);
                for (int i = 0; i < iterations; ++i) {
                    launch_arm(c, b, i % copies, arm);
                }
                cudaEventRecord(stop);
                cudaEventSynchronize(stop);
                float total_ms = 0.0f;
                cudaEventElapsedTime(&total_ms, start, stop);
                us = total_ms * 1000.0 / iterations;
            } else if (flush && !bracket) {
                // **The in-situ condition, measured so that neither the flush
                // nor the event pair is inside the interval.** The bracket's
                // own pair quantises to ~2 us - the host's launch latency sits
                // between the two records - which cannot resolve a 1 us
                // difference on a 14 us kernel: every arm reads the same
                // number. Instead, one event pair around `iterations`
                // back-to-back [flush, launch] pairs, minus one around
                // `iterations` flushes alone. The flush is identical traffic in
                // both - a 256 MB read, so the lines it leaves in the 32 MiB L2
                // are clean and the launch pays no writeback a memset would
                // leave - and 40 launches put the resolution at ~0.05 us.
                auto timed_us = [&]() {
                    cudaEventRecord(start);
                    for (int i = 0; i < iterations; ++i) {
                        bench_flush_l2<<<1728, 256>>>(flush_src, flush_bytes / 16,
                                                      flush_out);
                        launch_arm(c, b, i % copies, arm);
                    }
                    cudaEventRecord(stop);
                    cudaEventSynchronize(stop);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, start, stop);
                    return ms * 1000.0 / iterations;
                };
                us = timed_us() - flush_baseline_us;
            } else {
                double sum_us = 0.0;
                for (int i = 0; i < iterations; ++i) {
                    cudaEvent_t a{}, z{};
                    cudaEventCreate(&a);
                    cudaEventCreate(&z);
                    if (flush) {
                        // Queued on the same stream ahead of the event, so it
                        // completes before the launch and is outside the
                        // measured interval.
                        bench_flush_l2<<<1728, 256>>>(flush_src, flush_bytes / 16,
                                                      flush_out);
                    }
                    cudaEventRecord(a);
                    launch_arm(c, b, i % copies, arm);
                    cudaEventRecord(z);
                    cudaEventSynchronize(z);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, a, z);
                    sum_us += ms * 1000.0;
                    cudaEventDestroy(a);
                    cudaEventDestroy(z);
                }
                us = sum_us / iterations;
            }
            const double gbs = bytes / (us * 1e-6) / 1e9;
            char grid[32];
            if (arm == Arm::Split) {
                std::snprintf(grid, sizeof(grid), "%dx%d",
                              (c.n + kSplitRowsPerBlock - 1) / kSplitRowsPerBlock,
                              c.kind == Kind::PairF32x ? 2 : 1);
            } else {
                grid_text(c, grid, sizeof(grid));
            }
            std::printf(
                "%-26s %-10s %8.3f %9.1f %9.1f %6.1f%% %6.1f%%  %s  (copies %d)\n",
                c.name, arm_label(arm), bytes / 1e6, us, gbs,
                100.0 * gbs / kCopyGbs, 100.0 * gbs / kReadCeilingGbs, grid,
                copies);
        }
        if (words_differ != 0) {
            std::printf("%-26s %d OUTPUT WORDS DIFFER FROM THE SHIPPED ARM\n",
                        c.name, words_differ);
            return 1;
        }
        for (int i = 0; i < copies; ++i) {
            cudaFree(b.codes[i]);
            cudaFree(b.scales[i]);
            if (paired) {
                cudaFree(b.codes2[i]);
                cudaFree(b.scales2[i]);
            }
        }
        cudaFree(b.x);
        cudaFree(b.y);
        cudaFree(b.y2);
    }
    if (flush_src != nullptr) {
        cudaFree(flush_src);
        cudaFree(flush_out);
    }
    return 0;
}
