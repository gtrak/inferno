// Sparse mixture-of-experts kernels for sm_120a (GB206).
//
// One contract: `SparseMoeBlock` (reference `modeling_qwen4_exp.py` lines
// 935-1015). The block routes each token to its top-10 experts, runs each hit
// expert's MLP over the gathered rows with the native block-scaled FP4 tensor
// core, scales and scatters the results back in f32, and adds the shared expert
// gated by `sigmoid(shared_expert_gate(x))`.
//
//   moe_router_logits      bf16 [M,2560] x bf16 [E,2560]^T -> f32 logits
//   moe_shared_gemm_bf16    bf16 [M,K] x bf16 [N,K]^T -> f32, shared expert
//   moe_shared_gemm_bf16_split  same, activation given as a high/low bf16 pair
//   moe_router_topk        f32 softmax, top-k on the probabilities, renormalise
//   moe_permute            stable expert-sorted assignment list + padded offsets
//   moe_build_tiles        per-row-tile expert map for the grouped GEMM
//   moe_quantize_gathered  gathered bf16 rows -> FP4 fragments + ue4m3 scales
//   moe_quantize_gathered_f32  the same for the engine's f32 activation rows
//   moe_grouped_gemm       OMMA.SF m16n8k64, one expert per 16-row tile
//   moe_grouped_gemm_inplace  the same, reading each expert's packed slab in
//                           place: the fragment order is the stage's two
//                           `ld.shared` indices, not a repack
//   moe_silu_quantize      silu(gate)*up in f32, fed straight into FP4 fragments
//   moe_scatter_rows       gathered f32 rows -> the rows the combine reads
//   moe_combine            weighted scatter-add + sigmoid-gated shared expert
//   moe_dense_f32_gemm     exact FFMA path over bf16-dequantised weights
//   moe_gather_f32         bf16 -> f32 gathered rows, zeros for padding
//   moe_convert_f32        bf16 -> f32, part of the exact path's setup
//   moe_silu_mul           silu(gate)*up in f32 for the exact path
//   moe_silu_split_bf16    the tensor-core down stage's high/low activation
//
// The FP4 fragment layouts are the ones `core/src/kernels/gemm.cu` verified
// against the hardware and `core/src/weights/pack_nvfp4.zig` defines; this file
// consumes exactly those layouts. The grouped GEMM differs from the dense one
// only in where a row tile's activation and weight fragments start: one warp,
// one expert, one 16-row tile, 64 output columns.

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>

namespace {

// ---------------------------------------------------------------------------
// MMA shapes and block tiling. Properties of the ISA, not tuning knobs.
// ---------------------------------------------------------------------------

constexpr int warp_size = 32;
constexpr int omma_m = 16;
constexpr int omma_n = 8;
constexpr int omma_k = 64;
constexpr int omma_a_words = 4;  // 32 nibbles per lane
constexpr int omma_b_words = 2;  // 16 nibbles per lane
constexpr int nvfp4_block_k = 16;
constexpr int nvfp4_scale_bytes = omma_k / nvfp4_block_k;

// The most activation terms one quantised operand carries (`forward_arena.zig`'s
// `fp4_term_max`): the first term's codes and, for the two-term split, its
// residual. The k loop's bound is this constant and not the kernel's `terms`
// argument, because a runtime-bounded loop over the MMA issue keeps four more
// registers live (92 against 83 at `-Xptxas -v`) and cost the in-place tile
// 1.5x at M=32 - I-076's in-place/fragment ratio fell 0.90-1.00 to 0.55-0.66
// when the split landed - so the split would have paid for its second term
// twice. `terms` narrows it with a `break` the unroller removes.
constexpr int fp4_terms_max = 2;

constexpr int hmma_m = 16;
constexpr int hmma_n = 8;
constexpr int hmma_k = 16;

// One warp owns a 16-row x 32-column output tile of the grouped GEMM, so the
// expert padding granularity is the MMA's 16 rows rather than a block tile.
//
// **32 columns, not 64** (measured 2026-12-16, `tools/bench/moe_pair_copy_stream.cu`):
// halving the strip halves the pair's accumulators (167 -> 96 registers) and
// its weight stage (12,288 -> 8,192 B), so the in-place pair holds **10 blocks
// a SM** instead of 6 and its grid.x doubles (300 -> 600 blocks at rank 1's
// shape). Cold bench at the engine shapes: 0.1553 -> 0.1379 ms at 300 -> 600
// blocks (1.126x) and 0.2209 -> 0.1976 ms at 600 -> 1200 (1.118x), byte-
// identical product (FNV `f7c2de0a19ffa5e5` / `fca7cf6ac7d92885` unchanged).
// The cost is a second activation-fragment read per launch (each block reads
// the same A rows) and no change to weight bytes: the 3-row-tile L2 re-read
// and the 18.4 MB of unique DRAM weights are the same.
constexpr int tile_m = omma_m;
constexpr int tile_n = 32;
constexpr int omma_n_tiles = tile_n / omma_n;
constexpr int threads_per_block = warp_size;
constexpr int stages = 3;

// The **in-place** grouped GEMM's block: two MMA row tiles (32 gathered rows) of
// one expert against one 32-column strip, two warps, and **one** weight stage
// shared by both.
//
// The weight stage is what a block pays for and the row tile is what it earns
// against it: at a 448-token chunk an expert serves ~23 rows, so a 16-row block
// fetches its 32-column strip of the expert's packed slab for 16 rows' worth of
// MMA and the second 16 rows fetch it again. Sharing the stage doubles the
// arithmetic per byte fetched and puts two warps on the MMA pipe instead of one,
// which is the difference between a GEMV's arithmetic intensity and a GEMM's.
// The tile is 32 rather than 64 because the rows are what the *router* gives an
// expert: padding 23 rows to 64 would spend 2.8x the MMA to save bytes the
// stage already amortises.
constexpr int inplace_m_tiles = 2;
constexpr int inplace_threads = inplace_m_tiles * warp_size;

// B fragment words one 32-column block consumes per 64-deep k step.
constexpr int b_stage_words = omma_n_tiles * warp_size * omma_b_words;
constexpr int b_scale_stage_words = omma_n_tiles * omma_n;
constexpr int b_chunks = b_stage_words * 4 / 16;

// The dense router/f32 GEMM tiles.
constexpr int router_threads = 128;
constexpr int router_tile_m = 64;
constexpr int router_tile_n = 64;
constexpr int router_warps = router_tile_m / hmma_m;
constexpr int router_n_tiles = router_tile_n / hmma_n;
constexpr int bf16_tile_k = 32;
constexpr int bf16_row_elements = bf16_tile_k + 8;
constexpr int bf16_row_chunks = bf16_tile_k * 2 / 16;
constexpr int bf16_slab_chunks = router_tile_m * bf16_row_chunks;

constexpr int dense_threads = 256;
constexpr int dense_tile_m = 64;
constexpr int dense_tile_n = 64;
constexpr int dense_tile_k = 16;

// Router selection and permute limits, matching `ref/moe.zig`'s `experts_max`.
constexpr int experts_static_max = 512;
constexpr int router_threads_max = 128;
constexpr int permute_threads = 512;
constexpr int combine_threads = 256;

// An invalid gathered row: `row_index` uses this for MMA padding.
constexpr uint32_t row_invalid = 0xffffffffu;

static_assert(threads_per_block == warp_size, "one warp per grouped tile");
static_assert(b_chunks == threads_per_block * (omma_n_tiles / 2),
              "16 B chunks per thread per stage");
static_assert(b_scale_stage_words == threads_per_block * (omma_n_tiles / 4),
              "scale words per thread per stage");
constexpr int b_chunks_per_thread = b_chunks / inplace_threads;
static_assert(b_chunks == inplace_threads * b_chunks_per_thread,
              "16 B weight chunks per thread per in-place stage");
static_assert(b_scale_stage_words <= inplace_threads,
              "at most one scale word per thread per in-place stage");
static_assert(nvfp4_scale_bytes == 4, "one ue4m3 x4 scale word per lane");
static_assert(router_warps * warp_size == router_threads, "router block size");
static_assert(bf16_slab_chunks == 2 * router_threads,
              "two 16 B chunks per thread per bf16 slab");
static_assert(dense_tile_m % 16 == 0 && dense_tile_n % 16 == 0);
static_assert(stages >= 3, "a two-stage pipeline would not overlap copy and MMA");

// ---------------------------------------------------------------------------
// cp.async helpers (identical protocol to `gemm.cu`).
// ---------------------------------------------------------------------------

__device__ __forceinline__ void cp_async16(void *smem, const void *gmem) {
    const uint32_t address =
        static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(address),
                 "l"(gmem));
}

__device__ __forceinline__ void cp_async16_pred(void *smem, const void *gmem,
                                               bool live) {
    const uint32_t address =
        static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const int bytes = live ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(address),
                 "l"(gmem), "r"(bytes));
}

__device__ __forceinline__ void cp_async8(void *smem, const void *gmem) {
    const uint32_t address =
        static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(address),
                 "l"(gmem));
}

__device__ __forceinline__ void cp_async4(void *smem, const void *gmem) {
    const uint32_t address =
        static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(address),
                 "l"(gmem));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}

template <int pending>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(pending));
}

// ---------------------------------------------------------------------------
// Codecs and MMA instructions (identical to `gemm.cu`, which verified them).
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t e2m1_encode(float value) {
    const float magnitude = fabsf(value);
    uint32_t code;
    if (magnitude >= 5.f) {
        code = 7u;
    } else if (magnitude >= 3.5f) {
        code = 6u;
    } else if (magnitude >= 2.5f) {
        code = 5u;
    } else if (magnitude >= 1.75f) {
        code = 4u;
    } else if (magnitude >= 1.25f) {
        code = 3u;
    } else if (magnitude >= 0.75f) {
        code = 2u;
    } else if (magnitude >= 0.25f) {
        code = 1u;
    } else {
        code = 0u;
    }
    return value < 0.f ? (code | 8u) : code;
}

__device__ __forceinline__ float e4m3_decode(uint32_t bits) {
    const uint32_t sign = (bits >> 7) & 1u;
    const uint32_t exponent = (bits >> 3) & 0xfu;
    const uint32_t mantissa = bits & 7u;
    const float magnitude =
        exponent == 0u
            ? ldexpf(static_cast<float>(mantissa), -9)
            : ldexpf(1.f + static_cast<float>(mantissa) / 8.f,
                     static_cast<int>(exponent) - 7);
    return sign ? -magnitude : magnitude;
}

__device__ __forceinline__ uint32_t e4m3_encode(float value) {
    return static_cast<uint32_t>(
        __nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

__device__ __forceinline__ uint32_t bf16_pair(const __nv_bfloat16 *row, int k) {
    const uint32_t low = __bfloat16_as_ushort(row[k]);
    const uint32_t high = __bfloat16_as_ushort(row[k + 1]);
    return low | (high << 16);
}

__device__ __forceinline__ void omma_nvfp4(float d[4], const uint32_t a[4],
                                           uint32_t b0, uint32_t b1,
                                           uint32_t scale_a, uint32_t scale_b) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,  %1,  %2,  %3},"
        "{%4,  %5,  %6,  %7},"
        "{%8,  %9},"
        "{%10, %11, %12, %13},"
        "{%14},"
        "{%15, %16},"
        "{%17},"
        "{%18, %19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(d[0]),
          "f"(d[1]), "f"(d[2]), "f"(d[3]), "r"(scale_a),
          "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)),
          "r"(scale_b), "h"(static_cast<uint16_t>(0)),
          "h"(static_cast<uint16_t>(0)));
}

__device__ __forceinline__ void hmma_bf16(float d[4], const uint32_t a[4],
                                         uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(d[0]),
          "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

// silu, computed the way the reference does: x / (1 + exp(-x)).
__device__ __forceinline__ float silu(float value) {
    return value / (1.f + expf(-value));
}

__device__ __forceinline__ float sigmoid(float value) {
    return 1.f / (1.f + expf(-value));
}

// ---------------------------------------------------------------------------
// 1. BF16 tensor-core GEMM: bf16 [M,K] x bf16 [N,K]^T -> f32 [M,N].
//
// One body, three entry points: the router logits over the expert gate rows and
// the shared expert's gate_up and down projections. Both operands are bf16 and
// the MMA accumulates in f32, so the only residual against the oracle is f32
// accumulation order - the same term the exact FFMA path carries.
//
// `splits` selects how the activation operand is presented:
//   1 - the activation is exactly bf16 (the router's `x`, and the shared
//       gate_up's `x`, which the checkpoint ships as bf16 already), so one
//       HMMA per k step is the whole product.
//   2 - the activation is f32 (`silu(gate)*up`, the shared down projection's
//       operand). A single bf16 rounding would cost 2^-9 relative on every
//       element, which the 5e-4 block gate cannot afford to absorb, so the
//       caller splits it into a high and a low bf16 term whose sum reproduces
//       the f32 value to 2^-18 relative, and both products accumulate into the
//       same f32 accumulator.
//
// Two terms is where the split stops, and that was measured, not assumed: a
// three-term split (2^-27, indistinguishable from the FFMA path's f32 operand)
// moved the block's observed error from 5.475e-6 to 5.856e-6 - no improvement,
// because the residual is the MMA's own accumulation order, not the operand.
// The second term is not optional: with the activation rounded to a single bf16
// the block's observed error is 1.380e-3, and the 5e-4 gate fails.
//
// `n_cols` is both the output width and its stride: the router's logit row is
// `n_padded` wide (the caller zero-fills the gate rows past `n_experts` and
// ignores those logits), and the shared expert's outputs are exactly as wide as
// they are long.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void copy_bf16_slab(__nv_bfloat16 *tile,
                                              const __nv_bfloat16 *source,
                                              int row_base, int rows_live,
                                              int column_base, int k_cols) {
    for (int index = 0; index < 2; ++index) {
        const int chunk = threadIdx.x + index * router_threads;
        const int row = chunk / bf16_row_chunks;
        const int element = (chunk % bf16_row_chunks) * 8;
        const int64_t offset =
            static_cast<int64_t>(row_base + row) * k_cols + column_base + element;
        cp_async16_pred(tile + row * bf16_row_elements + element,
                        source + offset, row < rows_live);
    }
}

// Where one (term, stage) activation slab starts. `splits` terms are pipelined
// together, so a k step's copies for all terms commit as one group and the MMA
// consumes them as one.
__device__ __forceinline__ __nv_bfloat16 *activation_slab(__nv_bfloat16 *base,
                                                         int part, int stage) {
    return base + (part * stages + stage) * (router_tile_m * bf16_row_elements);
}

template <int splits>
__device__ __forceinline__ void bf16_gemm_tile(
    const __nv_bfloat16 *a, const __nv_bfloat16 *a_low,
    const __nv_bfloat16 *b, float *c, int m_rows, int n_cols, int k_cols) {
    // 64 x 64 output tile, one warp per 16 rows.
    __shared__ __nv_bfloat16 a_stage[splits][stages][router_tile_m * bf16_row_elements];
    __shared__ __nv_bfloat16 b_stage[stages][router_tile_m * bf16_row_elements];

    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const int group = lane / 4;
    const int quad = lane % 4;
    const int k_steps = k_cols / bf16_tile_k;
    const int m0 = blockIdx.y * router_tile_m;
    const int n0 = blockIdx.x * router_tile_n;
    const int rows_live = m_rows - m0 < router_tile_m ? m_rows - m0 : router_tile_m;

    for (int stage = 0; stage < stages - 1; ++stage) {
        if (stage < k_steps) {
            for (int part = 0; part < splits; ++part) {
                copy_bf16_slab(activation_slab(&a_stage[0][0][0], part, stage),
                               part == 0 ? a : a_low, m0, rows_live,
                               stage * bf16_tile_k, k_cols);
            }
            copy_bf16_slab(b_stage[stage], b, n0, router_tile_n,
                           stage * bf16_tile_k, k_cols);
        }
        cp_async_commit();
    }

    float acc[router_n_tiles][4];
    for (int n_tile = 0; n_tile < router_n_tiles; ++n_tile) {
        for (int value = 0; value < 4; ++value) {
            acc[n_tile][value] = 0.f;
        }
    }

    const int row_low = warp * hmma_m + group;
    const int row_high = row_low + 8;
    for (int k_step = 0; k_step < k_steps; ++k_step) {
        cp_async_wait<stages - 2>();
        __syncthreads();
        const int prefetch = k_step + stages - 1;
        if (prefetch < k_steps) {
            for (int part = 0; part < splits; ++part) {
                copy_bf16_slab(activation_slab(&a_stage[0][0][0], part, prefetch % stages),
                               part == 0 ? a : a_low, m0, rows_live,
                               prefetch * bf16_tile_k, k_cols);
            }
            copy_bf16_slab(b_stage[prefetch % stages], b, n0, router_tile_n,
                           prefetch * bf16_tile_k, k_cols);
        }
        cp_async_commit();

        const __nv_bfloat16 *b_tile = &b_stage[k_step % stages][0];
        for (int part = 0; part < splits; ++part) {
            const __nv_bfloat16 *a_tile =
                activation_slab(&a_stage[0][0][0], part, k_step % stages);
            for (int half = 0; half < bf16_tile_k / hmma_k; ++half) {
                const int k_low = half * hmma_k + 2 * quad;
                const uint32_t a_words[4] = {
                    bf16_pair(a_tile + row_low * bf16_row_elements, k_low),
                    bf16_pair(a_tile + row_high * bf16_row_elements, k_low),
                    bf16_pair(a_tile + row_low * bf16_row_elements, k_low + 8),
                    bf16_pair(a_tile + row_high * bf16_row_elements, k_low + 8),
                };
                for (int n_tile = 0; n_tile < router_n_tiles; ++n_tile) {
                    const __nv_bfloat16 *b_row =
                        b_tile + (n_tile * hmma_n + group) * bf16_row_elements;
                    hmma_bf16(acc[n_tile], a_words, bf16_pair(b_row, k_low),
                              bf16_pair(b_row, k_low + 8));
                }
            }
        }
    }

    const int m_low = m0 + row_low;
    const int m_high = m0 + row_high;
    const int column = n0 + 2 * quad;
    for (int n_tile = 0; n_tile < router_n_tiles; ++n_tile) {
        const int n = column + n_tile * hmma_n;
        if (m_low < m_rows) {
            float *destination = c + static_cast<int64_t>(m_low) * n_cols + n;
            destination[0] = acc[n_tile][0];
            destination[1] = acc[n_tile][1];
        }
        if (m_high < m_rows) {
            float *destination = c + static_cast<int64_t>(m_high) * n_cols + n;
            destination[0] = acc[n_tile][2];
            destination[1] = acc[n_tile][3];
        }
    }
}

// Router logits: one 64-column block of the expert gate rows per block.
extern "C" __global__ void __launch_bounds__(router_threads)
moe_router_logits(const __nv_bfloat16 *__restrict__ a,
                  const __nv_bfloat16 *__restrict__ b, float *__restrict__ logits,
                  int m_rows, int n_padded, int k_cols) {
    bf16_gemm_tile<1>(a, nullptr, b, logits, m_rows, n_padded, k_cols);
}

// Shared expert gate_up: the activation is the checkpoint's bf16 `x`.
extern "C" __global__ void __launch_bounds__(router_threads)
moe_shared_gemm_bf16(const __nv_bfloat16 *__restrict__ a,
                     const __nv_bfloat16 *__restrict__ b,
                     float *__restrict__ c, int rows, int n_cols, int k_cols) {
    bf16_gemm_tile<1>(a, nullptr, b, c, rows, n_cols, k_cols);
}

// Shared expert down: the f32 activation arrives as a high/low bf16 pair.
extern "C" __global__ void __launch_bounds__(router_threads)
moe_shared_gemm_bf16_split(const __nv_bfloat16 *__restrict__ a_high,
                           const __nv_bfloat16 *__restrict__ a_low,
                           const __nv_bfloat16 *__restrict__ b,
                           float *__restrict__ c, int rows, int n_cols,
                           int k_cols) {
    bf16_gemm_tile<2>(a_high, a_low, b, c, rows, n_cols, k_cols);
}

// ---------------------------------------------------------------------------
// 2. Router top-k: softmax in f32, top-k on the probabilities, renormalise.
//
// Ties are broken exactly like `ref/moe.zig`'s `topk_descending`: the scan
// keeps the first maximum, so equal probabilities select the lowest expert
// index. Inferno fixes that order deliberately; `torch.topk` does not, and
// its own docstring says so: "the indices of tied elements are not
// guaranteed to be stable". Measured on CPU torch 2.15.0+cpu (the version
// these fixtures were generated with, see tests/golden/README.md); the repro
// below runs from the repo root and three runs agreed:
//
//   cd tools/ref-trace && ./.venv/bin/python - <<'PY'
//   import torch
//   f = lambda n: torch.topk(torch.ones(1, n), 10)[1][0].tolist()
//   print(f(16)); print(f(512))
//   PY
//   # -> [8, 15, 14, 13, 12, 11, 10, 9, 2, 3]
//   #    [344, 337, 338, 339, 340, 341, 342, 343, 350, 349]
//
// That venv is CPU-only (`torch.cuda.is_available()` is False), so nothing
// is claimed here about torch's tie order on a GPU. The oracle, not torch,
// is what this kernel is gated against. One block per token: 128 threads
// reduce the max, thread 0 sums the probabilities in index order (the
// reference's summation order, needed for the 1e-6 weight contract), and the
// top-k selection is threaded over the same candidate set (see below).
// ---------------------------------------------------------------------------

// I-065 audit (device events, one token, 48 layers, audited 2026-12-02): this
// kernel is `blockIdx.x = token`, so the step runs it as ONE block per layer -
// 48 launches, 131 us each, 6.27 ms of a ~85 ms GPU budget, for 512 logits that
// a full card could read in a microsecond. Two of its three serial sections are
// order-fixed by the reference - the probability sum and the `norm_topk_prob`
// normalisation are accumulated in index/selection order, where a tree
// reduction is not the same number - so they stay serial. The third, the
// selection, was 10 x 512 comparisons on thread 0 and is now threaded: each
// thread scans a strided slice and the block reduces `(value, expert)` pairs
// with "greater value, or equal value and lower expert", which is exactly what
// the serial scan's `probs[e] > best_value` over ascending e computes. The
// picks, their order and every selected value are therefore unchanged, which is
// what makes the 1e-6 weight contract and the id sequence survive the split
// (pinned by `the threaded router selection is the serial selection` in
// `moe.zig`, over logits built to tie).
extern "C" __global__ void __launch_bounds__(router_threads_max)
moe_router_topk(const float *__restrict__ logits, uint32_t *__restrict__ indices,
                float *__restrict__ weights, int logit_stride, int n_experts,
                int top_k) {
    __shared__ float probs[experts_static_max];
    __shared__ uint8_t taken[experts_static_max];
    __shared__ float selected[experts_static_max];
    __shared__ float partial[router_threads_max / warp_size];
    __shared__ float chosen[router_threads_max / warp_size];
    __shared__ int chosen_expert[router_threads_max / warp_size];
    __shared__ float largest;
    __shared__ float total;

    const int token = blockIdx.x;
    const int tid = threadIdx.x;
    if (n_experts > experts_static_max || top_k > n_experts) {
        return;
    }
    const float *row = logits + static_cast<int64_t>(token) * logit_stride;

    float local = -INFINITY;
    for (int e = tid; e < n_experts; e += router_threads_max) {
        local = fmaxf(local, row[e]);
    }
    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        local = fmaxf(local, __shfl_down_sync(0xffffffffu, local, offset));
    }
    if (tid % warp_size == 0) {
        partial[tid / warp_size] = local;
    }
    __syncthreads();
    if (tid == 0) {
        float value = partial[0];
        for (int w = 1; w < router_threads_max / warp_size; ++w) {
            value = fmaxf(value, partial[w]);
        }
        largest = value;
    }
    __syncthreads();

    for (int e = tid; e < n_experts; e += router_threads_max) {
        probs[e] = expf(row[e] - largest);
    }
    __syncthreads();
    // Summed sequentially in index order, not as a tree: the reference sums its
    // probability vector in that order, and the router-weight gate is 1e-6
    // relative, which a different summation order can miss.
    if (tid == 0) {
        float value = 0.f;
        for (int e = 0; e < n_experts; ++e) {
            value += probs[e];
        }
        total = value;
    }
    __syncthreads();

    const float inverse = 1.f / total;
    for (int e = tid; e < n_experts; e += router_threads_max) {
        probs[e] *= inverse;
        taken[e] = 0u;
    }
    __syncthreads();

    // Selection in the reference's order, threaded over the candidate set. A
    // thread scans every `router_threads_max`-th expert of `[0, n_experts)` in
    // ascending order and keeps the first maximum it meets, so its own pick
    // already uses the "equal values keep the lower expert" rule; the warp and
    // then the block apply the same rule to those picks. Because an expert id is
    // unique across threads, the block-level reduction is order independent, and
    // the resulting pick is the one the serial scan over the whole row would
    // make. `taken` still makes each pick unique, and thread 0 records it.
    const int warp = tid / warp_size;
    const int lane = tid % warp_size;
    constexpr int router_warps = router_threads_max / warp_size;
    for (int slot = 0; slot < top_k; ++slot) {
        float best_value = -INFINITY;
        int best = 0;
        for (int e = tid; e < n_experts; e += router_threads_max) {
            if (taken[e]) {
                continue;
            }
            if (probs[e] > best_value) {
                best_value = probs[e];
                best = e;
            }
        }
        for (int offset = warp_size / 2; offset > 0; offset /= 2) {
            const float other_value =
                __shfl_down_sync(0xffffffffu, best_value, offset);
            const int other_best = __shfl_down_sync(0xffffffffu, best, offset);
            if (other_value > best_value ||
                (other_value == best_value && other_best < best)) {
                best_value = other_value;
                best = other_best;
            }
        }
        if (lane == 0) {
            chosen[warp] = best_value;
            chosen_expert[warp] = best;
        }
        __syncthreads();
        if (tid == 0) {
            float value = chosen[0];
            int expert = chosen_expert[0];
            for (int w = 1; w < router_warps; ++w) {
                if (chosen[w] > value ||
                    (chosen[w] == value && chosen_expert[w] < expert)) {
                    value = chosen[w];
                    expert = chosen_expert[w];
                }
            }
            taken[expert] = 1u;
            selected[slot] = value;
            indices[static_cast<int64_t>(token) * top_k + slot] =
                static_cast<uint32_t>(expert);
        }
        __syncthreads();
    }

    if (tid == 0) {
        // `norm_topk_prob`: divide by the sum of the selected values, summed in
        // selection order exactly as the reference does, then cast.
        float norm = 0.f;
        for (int slot = 0; slot < top_k; ++slot) {
            norm += selected[slot];
        }
        const float scale = 1.f / norm;
        for (int slot = 0; slot < top_k; ++slot) {
            weights[static_cast<int64_t>(token) * top_k + slot] =
                selected[slot] * scale;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Permute: stable expert-sorted assignment list.
//
// One block, one thread per expert. Thread e counts its pairs, a prefix sum in
// shared memory gives each expert a 16-row-aligned offset, then thread e walks
// the pairs in input order (token-major, slot-minor) and scatters, which is the
// stable order. Rows past an expert's count, and every tile past the live tile
// count, are marked `row_invalid`.
// ---------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(permute_threads)
moe_permute(const uint32_t *__restrict__ indices, int m_rows, int top_k,
            int n_experts, uint32_t *__restrict__ row_index,
            uint32_t *__restrict__ assign_pos,
            uint32_t *__restrict__ expert_offsets,
            uint32_t *__restrict__ expert_counts, int capacity_rows) {
    __shared__ uint32_t counts[experts_static_max];
    __shared__ uint32_t offsets[experts_static_max];

    const int expert = threadIdx.x;
    const int pairs = m_rows * top_k;
    if (expert < n_experts) {
        uint32_t count = 0;
        for (int pair = 0; pair < pairs; ++pair) {
            count += static_cast<uint32_t>(indices[pair] ==
                                           static_cast<uint32_t>(expert));
        }
        counts[expert] = count;
        expert_counts[expert] = count;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t prefix = 0;
        for (int e = 0; e < n_experts; ++e) {
            offsets[e] = prefix;
            expert_offsets[e] = prefix;
            const uint32_t padded = (counts[e] + (tile_m - 1)) / tile_m * tile_m;
            prefix += padded;
        }
        expert_offsets[n_experts] = prefix;
    }
    __syncthreads();

    if (expert < n_experts) {
        uint32_t cursor = offsets[expert];
        for (int pair = 0; pair < pairs; ++pair) {
            if (indices[pair] == static_cast<uint32_t>(expert)) {
                row_index[cursor] = static_cast<uint32_t>(pair / top_k);
                assign_pos[pair] = cursor - offsets[expert];
                cursor += 1;
            }
        }
        const uint32_t end = expert_offsets[expert + 1];
        for (uint32_t row = cursor; row < end; ++row) {
            row_index[row] = row_invalid;
        }
    }
    __syncthreads();

    // Every slot the grouped GEMM may visit must name an expert or be invalid.
    for (int row = threadIdx.x + expert_offsets[n_experts]; row < capacity_rows;
         row += permute_threads) {
        row_index[row] = row_invalid;
    }
}

// ---------------------------------------------------------------------------
// 4. Tile map: per gathered row tile, the expert and the live row count.
// ---------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(permute_threads)
moe_build_tiles(const uint32_t *__restrict__ expert_offsets,
                const uint32_t *__restrict__ expert_counts, int n_experts,
                int total_tiles, int *__restrict__ tile_expert,
                int *__restrict__ tile_row_base,
                int *__restrict__ tile_rows_live) {
    const int expert = threadIdx.x;
    for (int tile = expert; tile < total_tiles; tile += permute_threads) {
        tile_expert[tile] = -1;
    }
    __syncthreads();

    if (expert < n_experts) {
        const uint32_t base = expert_offsets[expert];
        const uint32_t end = expert_offsets[expert + 1];
        const int count = static_cast<int>(expert_counts[expert]);
        for (uint32_t row = base; row < end; row += tile_m) {
            const int tile = static_cast<int>(row / tile_m);
            const int done = static_cast<int>(row - base);
            tile_expert[tile] = expert;
            tile_row_base[tile] = static_cast<int>(row);
            tile_rows_live[tile] = min(tile_m, count - done);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Gathered activation quantisation (gate_up stage).
//
// Same 16-row x 64-column tile and fragment layout as
// `quantize_activations_nvfp4` in `gemm.cu`, but each row is read through
// `row_index`; an invalid row quantises to zeros, which is what the MMA
// padding lanes must multiply.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void quantize_block(uint32_t packed[2],
                                               uint32_t *scale_byte,
                                               const float values[16]) {
    float largest = 0.f;
    for (int j = 0; j < nvfp4_block_k; ++j) {
        largest = fmaxf(largest, fabsf(values[j]));
    }
    const float requested = largest > 0.f ? largest / 6.f : 1.f;
    const uint32_t encoded = e4m3_encode(requested);
    const float stored = e4m3_decode(encoded);
    packed[0] = 0u;
    packed[1] = 0u;
    for (int j = 0; j < nvfp4_block_k; ++j) {
        const uint32_t code = e2m1_encode(values[j] / stored);
        packed[j / 8] |= code << (4 * (j % 8));
    }
    *scale_byte = encoded;
}

// Writes the two words and the scale of one (row, k block) into fragment order.
__device__ __forceinline__ void write_fragment(uint32_t *frag, uint32_t *scales,
                                               int frag_base, int scale_base,
                                               int row, int k_block,
                                               const uint32_t packed[2],
                                               uint32_t scale_byte) {
    const int reg = (k_block / 2) * 2 + (row / 8);
    const int lane_low = 4 * (row % 8) + 2 * (k_block % 2);
    frag[frag_base + lane_low * omma_a_words + reg] = packed[0];
    frag[frag_base + (lane_low + 1) * omma_a_words + reg] = packed[1];
    const int lane_scale = 4 * (row % 8) + (row / 8);
    uint8_t *scale_out =
        reinterpret_cast<uint8_t *>(&scales[scale_base + lane_scale]);
    scale_out[k_block] = static_cast<uint8_t>(scale_byte);
}

// One gathered activation element in f32. The engine's `stream_in` is f32 and
// the fixture block's is bf16, so the row read is the only thing that differs
// between the two entry points: an entry point that declared the wrong dtype
// reads the caller's bytes as something else and quantises noise.
__device__ __forceinline__ float gathered_activation(const __nv_bfloat16 *x,
                                                    int64_t index) {
    return bf16_to_f32(x[index]);
}

__device__ __forceinline__ float gathered_activation(const float *x,
                                                    int64_t index) {
    return x[index];
}

// The magnitude an E2M1 code stands for (`e2m1_encode`'s grid, read back):
// codes 0..7 are 0, 0.5, 1, 1.5, 2, 3, 4, 6.
__device__ __forceinline__ float e2m1_magnitude(uint32_t code) {
    const uint32_t magnitude = code & 7u;
    if (magnitude < 2u) {
        return 0.5f * static_cast<float>(magnitude);
    }
    return ((magnitude & 1u) ? 1.5f : 1.0f) *
           static_cast<float>(1u << ((magnitude >> 1) - 1u));
}

// The **second term** of a two-term activation (basalt's `e2m1_residual`, the
// trick that makes W4A4 usable): the values a block's E2M1 rounding left
// behind, `x - dequant(codes) * stored`. A 4-bit first term carries ~4 bits of
// an activation; rounding the residual to a second 4-bit term and multiplying
// both by the same weight tile (the MMA accumulates them) carries ~8, which is
// the difference between the 0.09125 KLD the single-term rung measured and a
// rung that can pass the bar.
//
// The residual is produced from the same 16 values the first term quantised, so
// the two planes are one pass over the row and never a second kernel.
__device__ __forceinline__ float e2m1_residual(float values[nvfp4_block_k],
                                               const uint32_t packed[2],
                                               float stored) {
    float largest = 0.f;
    for (int j = 0; j < nvfp4_block_k; ++j) {
        const uint32_t code = (packed[j / 8] >> (4 * (j % 8))) & 0xfu;
        const float rounded = e2m1_magnitude(code) * stored;
        values[j] -= (code & 8u) ? -rounded : rounded;
        largest = fmaxf(largest, fabsf(values[j]));
    }
    return largest;
}

template <typename Element>
__device__ __forceinline__ void quantize_gathered_body(
    const Element *__restrict__ x, const uint32_t *__restrict__ row_index,
    int k_cols, uint32_t *__restrict__ frag,
    uint32_t *__restrict__ scale_frag, int terms) {
    const int lane = threadIdx.x;
    const int k_tile = blockIdx.x;
    const int m_tile = blockIdx.y;
    const int k_tiles = k_cols / omma_k;
    const int k_base = k_tile * omma_k;
    // `terms` fragment tiles per 64-value K window: the first term's codes and,
    // for `terms == 2`, the residual's. Adjacent, so the GEMM's k loop reads
    // tile `terms * k_tile + t` with the weight tile `k_tile` for both - the
    // weight is staged once and multiplied twice, which is the whole point of
    // the split (2x the MACs, no extra weight bytes).
    const int tile_index = m_tile * k_tiles + k_tile;

    for (int step = 0; step < 2; ++step) {
        const int block = lane + step * warp_size;
        const int row = block / nvfp4_scale_bytes;
        const int k_block = block % nvfp4_scale_bytes;
        const uint32_t token = row_index[m_tile * omma_m + row];
        const bool live = token != row_invalid;
        const int k0 = k_base + k_block * nvfp4_block_k;

        float values[nvfp4_block_k];
        for (int j = 0; j < nvfp4_block_k; ++j) {
            values[j] = live
                            ? gathered_activation(
                                  x, static_cast<int64_t>(token) * k_cols + k0 + j)
                            : 0.f;
        }
        uint32_t packed[2];
        uint32_t scale_byte;
        quantize_block(packed, &scale_byte, values);
        const int first_scale = (tile_index * terms + 0) * warp_size;
        write_fragment(frag, scale_frag, first_scale * omma_a_words,
                       first_scale, row, k_block, packed, scale_byte);
        if (terms < 2) {
            continue;
        }
        // The residual is quantised by the same `quantize_block`, i.e. its own
        // `e4m3` scale per 16 values and E2M1 codes against it: exactly the
        // first term's rule applied to what the first term could not represent.
        const float stored = e4m3_decode(scale_byte);
        const float largest = live ? e2m1_residual(values, packed, stored) : 0.f;
        uint32_t packed_residual[2];
        uint32_t residual_scale_byte;
        quantize_block(packed_residual, &residual_scale_byte, values);
        if (!live) {
            // A padding lane's residual must multiply as zero, not as the
            // rounding of zero against a scale of 1.
            packed_residual[0] = 0u;
            packed_residual[1] = 0u;
            residual_scale_byte = e4m3_encode(1.f);
        } else {
            assert(largest >= 0.f);
        }
        const int second_scale = (tile_index * terms + 1) * warp_size;
        write_fragment(frag, scale_frag, second_scale * omma_a_words,
                       second_scale, row, k_block, packed_residual,
                       residual_scale_byte);
    }
}

// The fixture block's activation dtype.
extern "C" __global__ void __launch_bounds__(warp_size)
moe_quantize_gathered(const __nv_bfloat16 *__restrict__ x,
                      const uint32_t *__restrict__ row_index, int k_cols,
                      uint32_t *__restrict__ frag,
                      uint32_t *__restrict__ scale_frag, int terms) {
    quantize_gathered_body(x, row_index, k_cols, frag, scale_frag, terms);
}

// The engine's: `model/state.zig`'s `stream_in` is f32, and so is the block's
// `moe_silu_mul` operand. Same tile, same fragment, same quantiser.
//
// `terms` is 1 for the single-term W4A4 rung and 2 for the two-term one; the
// fragment is `terms` times as deep in K either way, and the GEMM's k loop reads
// tile `terms * k_tile + t` against weight tile `k_tile`.
extern "C" __global__ void __launch_bounds__(warp_size)
moe_quantize_gathered_f32(const float *__restrict__ x,
                          const uint32_t *__restrict__ row_index, int k_cols,
                          uint32_t *__restrict__ frag,
                          uint32_t *__restrict__ scale_frag, int terms) {
    quantize_gathered_body(x, row_index, k_cols, frag, scale_frag, terms);
}

// The **gather** that stands in for the gathered quantisation once a slice's
// token rows are quantised **once** (`.agents/tasks/MOE-LAUNCHES.md` §5a).
//
// A route's gathered rows are up to 10x a token's rows - a token is quantised
// once per expert it routes to - and the quantiser's price is strictly
// proportional to gathered rows (measured: 22,672 rows cost 5.31x what 4,096
// distinct rows cost, the row ratio to 4 %). So the same fragment is produced by
// quantising each token row once into a **token-major** plane and moving the
// words a gathered tile needs: one warp a (16-row tile, 64-K window), two steps
// of 32 lanes, an 8 B word pair a (row, k block) at `write_fragment`'s own index
// for the source token row and for the destination gathered row.
//
// Nothing here touches a value - no rounding, no scale, no reassociation - so
// the fragment it leaves is the quantiser's, byte for byte, and the products
// that read it are unchanged. `moe.zig`'s "the fragment gather leaves the
// quantiser's own words" is that claim as a test.
extern "C" __global__ void __launch_bounds__(warp_size)
moe_gather_frag(const uint32_t *__restrict__ source_frag,
                const uint32_t *__restrict__ source_scale,
                const uint32_t *__restrict__ row_index, int k_cols, int terms,
                uint32_t *__restrict__ frag, uint32_t *__restrict__ scale_frag) {
    const int lane = threadIdx.x;
    const int k_tile = blockIdx.x;
    const int m_tile = blockIdx.y;
    const int k_tiles = k_cols / omma_k;
    const int64_t tile_words = warp_size * omma_a_words;
    const int64_t tile_index = static_cast<int64_t>(m_tile) * k_tiles + k_tile;
    for (int step = 0; step < 2; ++step) {
        const int block = lane + step * warp_size;
        const int row = block / nvfp4_scale_bytes;
        const int k_block = block % nvfp4_scale_bytes;
        const uint32_t token = row_index[m_tile * omma_m + row];
        const bool live = token != row_invalid;
        // Where `write_fragment` put this block in the **token's** own tile:
        // lane `4 * (row % 8) + 2 * (k block % 2)` holds the low word and the
        // next lane the high one, at register `(k block / 2) * 2 + row / 8`.
        const int64_t source_tile =
            static_cast<int64_t>(token / omma_m) * k_tiles * terms;
        const int source_lane = 4 * (token % 8) + 2 * (k_block % 2);
        const int source_reg = (k_block / 2) * 2 + (token % 16) / 8;
        const int64_t source_base = source_tile * tile_words +
            source_lane * omma_a_words + source_reg;
        for (int term = 0; term < terms; ++term) {
            uint32_t words[2] = {0u, 0u};
            // A padding lane's fragment must multiply as zero, which is the
            // scale of 1 the quantiser writes for it.
            uint32_t scale_byte = e4m3_encode(1.f);
            if (live) {
                const uint32_t *source = source_frag + source_base +
                    (static_cast<int64_t>(k_tile) * terms + term) * tile_words;
                // The block's two words are one lane apart in `write_fragment`'s
                // layout, at the same register.
                words[0] = source[0];
                words[1] = source[omma_a_words];
                // The token's scale word for this (K window, term): the tile
                // index already carries `terms`, so only the window and the
                // term are added here.
                const int64_t source_scale_tile =
                    source_tile + static_cast<int64_t>(k_tile) * terms + term;
                const uint8_t *scale_bytes =
                    reinterpret_cast<const uint8_t *>(source_scale);
                scale_byte = scale_bytes[
                    (source_scale_tile * warp_size + 4 * (token % 8) +
                     (token % 16) / 8) * 4 + k_block];
            }
            const int destination_scale =
                static_cast<int>((tile_index * terms + term) * warp_size);
            write_fragment(frag, scale_frag, destination_scale * omma_a_words,
                           destination_scale, row, k_block, words, scale_byte);
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Grouped NVFP4 GEMM.
//
// Grid: x = 32-column blocks, y = gathered row tiles. Each block reads its
// expert and row base from the tile map, streams that expert's B fragments
// through shared memory in a three-stage cp.async pipeline, and runs
// `OMMA.SF` m16n8k64 over the whole contraction. The epilogue folds the
// per-tensor weight scale into f32 and drops padding rows.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void prefetch_b(uint32_t *dst, uint32_t *dst_scale,
                                           const uint32_t *src_frag,
                                           const uint32_t *src_scale,
                                           int64_t frag_expert_base,
                                           int64_t scale_expert_base,
                                           int k_tile, int n_tile0, int n_tiles,
                                           int lane) {
    const int64_t frag_base =
        frag_expert_base +
        (static_cast<int64_t>(k_tile) * n_tiles + n_tile0) * 64;
    for (int index = 0; index < b_chunks / warp_size; ++index) {
        const int chunk = lane + index * warp_size;
        cp_async16(&dst[chunk * 4], &src_frag[frag_base + chunk * 4]);
    }
    const int64_t scale_base =
        scale_expert_base +
        (static_cast<int64_t>(k_tile) * n_tiles + n_tile0) * omma_n;
    cp_async4(&dst_scale[lane], &src_scale[scale_base + lane]);
    if (b_scale_stage_words > warp_size) {
        cp_async4(&dst_scale[lane + warp_size], &src_scale[scale_base + lane + warp_size]);
    }
}

// The A fragment's four words are one 16 B run per lane (`write_fragment`'s
// layout: lane `l` owns words `4l .. 4l+3`), so they are one vector load.
//
// This is a *request* count and not an arithmetic change: the four words are the
// same four words. Loading them one at a time is 4 B a lane at a 16 B lane
// stride, which reaches 16 sectors to deliver 128 B - 4x the traffic the stream
// requires, measured on the fp4x2 pair at 10,240 of its 26,258 sectors a block.
__device__ __forceinline__ void load_a_fragment(uint32_t a[omma_a_words],
                                               const uint32_t *frag,
                                               int64_t base, int lane) {
    const uint4 words =
        *reinterpret_cast<const uint4 *>(frag + base + lane * omma_a_words);
    a[0] = words.x;
    a[1] = words.y;
    a[2] = words.z;
    a[3] = words.w;
}

// The in-place B stage: the checkpoint's packed bytes for one 32-column block
// and one k tile, copied verbatim into the word layout the MMA reads.
//
// `pack_nvfp4.zig`'s `packWeightTile` permutes the 512 words of a 64-column
// window among themselves, so the *destination* of each 16 B chunk is where the
// permutation is undone: chunk `2c` of the byte stream is column `c`'s low 16
// bytes (its four `q` at `r = 0`) and chunk `2c + 1` its high 16, and the MMA's
// `ld.shared` indices carry the rest. A 32-column block stages one half of that
// window with the same destination formula the 64-column stage used, with the
// block's own column index: `half * (b_stage_words / 2) + column * 4`, where
// `b_stage_words / 2` is now 128 words (32 columns x 4 words) and the reader
// `n_tile * warp_size + lane` (+ `b_stage_words / 2` for the high half) spans
// four n tiles instead of eight. Nothing is repacked and no byte is split; the
// product is byte-identical to the 64-column stage's (`moe_pair_copy_stream`'s
// FNV), and `pack_nvfp4.zig`'s in-place tests hold the 64-column model to the
// fragment image.
//
// Requires `k_cols % 32 == 0` (16 B-aligned packed rows) and `k_cols % 64 == 0`
// (4 B-aligned scale rows); `moe.zig`'s launcher asserts both.
struct b_inplace_offsets {
    // Packed byte offset of each of the thread's 16 B chunks, and the shared
    // memory word each lands in.
    int64_t weight[b_chunks_per_thread];
    int32_t word[b_chunks_per_thread];
    // The same for the thread's one scale word, whose stage index is the
    // column's offset from the block's first column.
    int64_t scale;
};

// The thread's addresses inside one 32-column block: the block geometry, not
// the k step, so they are computed once per block and the per-stage work is one
// add. Nothing here depends on the k tile.
__device__ __forceinline__ b_inplace_offsets
b_inplace_lane_offsets(int n_tile0, int k_cols, int thread) {
    b_inplace_offsets offsets;
    const int n_first = n_tile0 * omma_n;
    const int64_t packed_row_bytes = k_cols / 2;
    // **The chunk's lane, not its column, is what orders the shared write.**
    // A stage is written by `cp.async`/`STS.128` copies of 16 B, and the stage's
    // word index is `half * (b_stage_words / 2) + column * 4`; a copy that put
    // its neighbour in the *other* half of the stage (a half-stage away) cost
    // the 64-column form **638,400 excess wavefronts on each of the pair's four
    // weight copies** (32 wavefronts against 4 ideal, `ncu --section
    // SourceCounters` at the engine's shape) - 2.55 M of the pair's 4.72 M
    // shared wavefronts. The 64-column form ordered lanes so each 8-lane phase
    // wrote 32 consecutive words = the 32 banks once; the 32-column form keeps
    // that property: 32 columns x two 16 B halves = 64 chunks, one a thread, and
    // lane pairs (t, t+16) of one warp read the two halves of one 32 B sector
    // (coalesced) and write half 0 / half 1 of the same column. The 8-lane
    // phases of warp 0 write words 0..31, 32..63, 128..159, 160..191 and those
    // of warp 1 words 64..95, 96..127, 192..223, 224..255 - the 32 banks once
    // each. The global addresses are the same bytes, the destinations carry the
    // same values, and every reader is untouched, so the product is
    // byte-identical to the 64-column form's.
    const int warp = thread / warp_size;
    const int ghalf = (thread / 16) % 2;
    const int column = (thread % 16) + warp * 16;
    offsets.weight[0] =
        static_cast<int64_t>(n_first + column) * packed_row_bytes + ghalf * 16;
    offsets.word[0] = ghalf * (b_stage_words / 2) + column * 4;
    const int64_t scale_row_bytes = k_cols / nvfp4_block_k;
    offsets.scale = static_cast<int64_t>(n_first + thread) * scale_row_bytes;
    return offsets;
}

// The single projection's **scale** copy, one stage: the k tile moves the
// thread's scale address by four bytes, so a stage is one add and one 4 B
// async copy. The weights have their own copy, chosen by the launch's block
// count (`inplace_register_copy_min_blocks`): `load_b_weight_chunks` /
// `store_b_weight_chunks` (registers, above the threshold) or
// `prefetch_b_weights` (`cp.async`, below it).
//
// The scales stay `cp.async` and stay `stages` deep in both regimes: a column's
// 4 B at a 40 B (`k_cols` 640) row stride is one sector a column whatever the
// copy form, so there is no copy-form term to remove here, and the async group
// is what hides that stream's latency.
__device__ __forceinline__ void prefetch_b_inplace_scale(
    uint32_t *dst_scale, const char *scale_base,
    const b_inplace_offsets &offsets, int k_tile, int thread) {
    // One scale word per column, in column order: the stage's index *is* the
    // column's offset from `n_first`, so no permutation applies here at all.
    if (thread >= tile_n) {
        return;
    }
    const int64_t scale_byte = static_cast<int64_t>(k_tile) * (omma_k / nvfp4_block_k);
    cp_async4(&dst_scale[thread], scale_base + offsets.scale + scale_byte);
}

// The asynchronous weight copy: one k tile of a projection's 32-column block
// into a stage, `cp.async.cg` 16 B a chunk. The pair stages its weights through
// registers instead (`load_b_weight_chunks`), and so does the single projection
// above `inplace_register_copy_min_blocks`; this is the single projection's
// **small-grid** form, kept because a one-block-a-SM launch is bound by neither
// the L2 sector stream nor a hidden copy but by its own issue stream, where the
// asynchronous form measures 0.9664 of the fragment path against the register
// form's 0.7502 (`inplace_register_copy_min_blocks`).
__device__ __forceinline__ void prefetch_b_weights(
    uint32_t *dst, const char *weight_base, const b_inplace_offsets &offsets,
    int k_tile, int thread) {
    const int64_t k_byte = static_cast<int64_t>(k_tile) * (omma_k / 2);
    for (int index = 0; index < b_chunks_per_thread; ++index) {
        cp_async16(&dst[offsets.word[index]],
                   weight_base + offsets.weight[index] + k_byte);
    }
}

// The pair's weights through **registers**: a 16 B `LDG.128` a lane and a
// `STS.128` into the stage, instead of `cp.async`'s 16 B copy.
//
// `prefetch_b_weights` above is `LDGSTS.E.BYPASS.128`, and its 32 lanes read 16
// columns' two 16 B halves - two lanes to a 32 B sector - so the L2 sees a
// sector request per *lane*: **2,995,200 sectors where the bytes need 1,497,600**
// (2.00x, `ncu --section SourceCounters`, `moe-pair-term-2026-12-16.md`). A
// 32 B sector cannot be delivered by one 16 B request, so no lane ordering
// fixes it: the bypass copy does not coalesce two lanes in one sector. A plain
// `LDG` does, in the LSU's own coalescer, and a register is the only place a
// load result can sit before the `STS` that puts it in the stage.
//
// The register cost is one k tile of two projections - two `uint4` a
// projection, and ptxas found room for it in the registers it already used (165
// -> 167) - and it buys the pipeline a *shallower* stage ring: the load for tile
// k+2 is issued at iteration k and stored at k+1, so two shared stages
// (`pair_stages`) hold what `stages` held for `cp.async`, which is 4,096 B of
// static shared back.
constexpr int pair_stages = 2;
// The single projection's weight ring is the same two stages, for the same
// reason: the register holding the next tile is the third pipeline stage.
constexpr int inplace_stages = 2;
// **Which copy form a launch of `moe_grouped_gemm_inplace` gets is a property of
// the launch's block count**, because the two forms lose on opposite regimes and
// both are measured at the engine's own shapes (this lane, 2026-12-16):
//
// | launch | blocks | `cp.async` 3-stage | `LDG.128`+`STS.128` |
// |---|---:|---:|---:|
// | wall shape (30 entries, k 640, n 2,560) | 1,200 | 0.0604 ms | **0.0487 ms** |
// | M=32, 40 k tiles (`I-076` gate) | 20 | **0.7502 -> 0.9664 of the fragment path** | |
//
// The register form removes a **2.00x L2 sector request stream** - a lane's 16 B
// `cp.async.cg` is half a 32 B sector and the bypass copy does not coalesce two
// lanes sharing one - and that term only binds when many blocks share an SM's
// L2 bandwidth. At the M=32 shape one block sits on an SM, nothing hides either
// copy, and the synchronous form's `in place / fragment` ratio fell to 0.7502
// against `I-076`'s 0.85 floor (a deeper register prefetch, two chunk buffers
// and 94 registers, did not move it: 0.7492). Above the threshold the launch is
// the engine's prefill batch (1,200 blocks at the wall, 12 a SM), where the
// register form reads 1.240x.
//
// The threshold is **blocks a SM**, 36 SMs on this part (`peaks` in THEORY.md):
// 72 blocks is two a SM, the point at which a second block starts to hide a
// copy. Everything the tiny-model and decode shapes launch is under it and
// keeps the `cp.async` form they were measured with.
constexpr int inplace_register_copy_min_blocks = 72;

struct b_weight_chunks {
    uint4 chunk[b_chunks_per_thread];
};

__device__ __forceinline__ void load_b_weight_chunks(
    b_weight_chunks &chunks, const char *weight_base,
    const b_inplace_offsets &offsets, int k_tile) {
    const int64_t k_byte = static_cast<int64_t>(k_tile) * (omma_k / 2);
    for (int index = 0; index < b_chunks_per_thread; ++index) {
        chunks.chunk[index] = __ldg(
            reinterpret_cast<const uint4 *>(weight_base + offsets.weight[index] +
                                            k_byte));
    }
}

__device__ __forceinline__ void store_b_weight_chunks(
    uint32_t *dst, const b_weight_chunks &chunks,
    const b_inplace_offsets &offsets) {
    for (int index = 0; index < b_chunks_per_thread; ++index) {
        *reinterpret_cast<uint4 *>(&dst[offsets.word[index]]) = chunks.chunk[index];
    }
}

// Scale staging granularity: **eight** k tiles a fetch, not one.
//
// A column's per-16-block scales are four contiguous bytes a k tile, so eight
// tiles are 32 B - exactly one L2 sector - and one tile's 4 B at a 160 B column
// stride is one sector of which 4 B are used. Fetching a word a stage reaches
// that sector eight times, three pipeline stages apart each time, so the L1 does
// not hold it: measured on the fp4x2 pair, the scale stream requested 163,840 B
// of sectors a block to deliver the 20,480 B it needs.
//
// That matters because the binding resource on this kernel is the **L2 tag
// pipe**, not the tensor pipe: `lts__t_tag_requests` 88.1 % of peak against
// `sm__pipe_tensor_cycles_active` 20.7 % (`ncu` on the shipped fp4x2 pair). The
// scale stream is 5,120 of the pair's 17,900 L2 sectors a block.
//
// **Four, not eight, because the bank's size is the pair's occupancy cap**
// (measured 2026-12-16, `.agents/tasks/moe-pair-term-2026-12-16.md`). The stage
// is `scale_banks(2) x inplace_threads(64) x scale_group x 4 B` a projection, so
// at eight it is 8,192 B of the pair's 20,480 B - and 20,480 + 1,024 driver =
// 21,504 B a block is **four resident blocks a SM** on the 102,400 B part
// (registers limit it to four as well at 169). At four the stage is 4,096 B a
// projection, 16,384 B a block, and the SM holds **five** (ten warps against
// eight): `tools/bench/moe_pair_shape.cu` at the engine's batch shape, 300
// blocks, 2 terms, 0.1408 -> 0.1214 ms a batch = **1.160x**, byte-identical
// (the bench's FNV over the whole down fragment and its scales is unchanged).
// The cost is a scale fetch every four k tiles instead of eight; the bytes and
// the words are the same and the quantised values untouched.
constexpr int scale_group = 4;
// Two groups in flight: a group is fetched a whole group (`scale_group` k
// tiles) before it is read, and the next group's fetch lands while the current
// one is being consumed.
constexpr int scale_banks = 2;

// One group's scale words, copied **asynchronously** into the bank its group
// owns: the global bytes are contiguous per column, so the copy is 8 B a chunk
// straight into that column's eight words.
//
// Asynchronous, and that is load-bearing rather than incidental. A plain load
// whose result is then stored to shared stalls the issuing warp for the memory
// latency, and at the M=32 shape `I-076` gates (ten blocks, one a SM) there is no
// other warp to hide it: 8 us became 12 us. Issued as `cp.async` it joins the
// weight stage's own commit group, and the barrier eight stages later is all the
// visibility it needs.
//
// The 8 B form is alignment: a column's scale row is `k_cols / 16` bytes
// (`hidden` 2,560 -> 160 B, the down stage's 640 -> 40 B), both multiples of 8,
// and an odd tail word is one 4 B copy.
__device__ __forceinline__ void prefetch_scale_group(
    uint32_t (*stage)[inplace_threads * scale_group], int bank,
    const char *scale_base,
    const b_inplace_offsets &offsets, int64_t scale_row_bytes, int first,
    int words_here, int thread) {
    if (thread >= tile_n) {
        return;
    }
    const char *src = scale_base + offsets.scale +
        static_cast<int64_t>(first) * (omma_k / nvfp4_block_k);
    uint32_t *dst = &stage[bank][thread * scale_group];
    if (((reinterpret_cast<uintptr_t>(src) |
          reinterpret_cast<uintptr_t>(dst)) & 15u) == 0) {
        int index = 0;
        for (; 4 * index + 3 < words_here; ++index) {
            cp_async16(&dst[4 * index], src + 16 * index);
        }
        for (; 2 * index + 1 < words_here; ++index) {
            cp_async8(&dst[2 * index], src + 8 * index);
        }
        if ((words_here & 1) != 0) {
            cp_async4(&dst[words_here - 1], src + 4 * (words_here - 1));
        }
        return;
    }
    if ((scale_row_bytes & 7) == 0) {
        for (int index = 0; 2 * index + 1 < words_here; ++index) {
            cp_async8(&dst[2 * index], src + 8 * index);
        }
        if ((words_here & 1) != 0) {
            cp_async4(&dst[words_here - 1], src + 4 * (words_here - 1));
        }
        return;
    }
    for (int index = 0; index < words_here; ++index) {
        cp_async4(&dst[index], src + 4 * index);
    }
}

// Where a column's scale word for `k_tile` lives: inside its group's bank, a
// column owns `scale_group` words, one a k tile.
__device__ __forceinline__ int scale_offset(int column, int k_tile) {
    return column * scale_group + (k_tile % scale_group);
}

// The bank a k tile's group is read from. The next group's fetch writes the
// other bank, so a fetch never overwrites a word a later stage still needs.
__device__ __forceinline__ int scale_bank(int k_tile) {
    return (k_tile / scale_group) % scale_banks;
}

// `terms` is a **template parameter**, not the runtime argument the launch
// passes, because the k loop's MMA issue has to be unrolled at a compile-time
// trip count. With a runtime bound this tile kept 13 more registers than the
// pre-split code (92 against 79 at `-Xptxas -v`) and lost 1.5x at M=32 - I-076's
// in-place/fragment ratio fell 0.90-1.00 to 0.55-0.67 - which would have charged
// the two-term split for its second term twice.
template <int terms, bool register_copy>
__device__ __forceinline__ void grouped_gemm_inplace_body(
    const uint32_t *__restrict__ a_frag,
                         const uint32_t *__restrict__ a_scale_frag,
                         const int64_t *__restrict__ expert_weight,
                         const int64_t *__restrict__ expert_scale,
                         const float *__restrict__ expert_scale2,
                         const int *__restrict__ tile_expert,
                         const int *__restrict__ tile_row_base,
                         const int *__restrict__ tile_rows_live,
                         const uint32_t *__restrict__ destination,
                         float *__restrict__ c, int n_cols, int k_cols,
                         int c_row_stride, int c_first, int tiles,
                         uint32_t (*b_stage)[b_stage_words],
                         uint32_t (*b_scale_stage)[b_scale_stage_words]) {
    const int thread = threadIdx.x;
    const int lane = thread % warp_size;
    const int warp = thread / warp_size;
    // One tile-map entry per MMA row tile. The block's own outline is in the map
    // rather than in an extra argument: an entry is **paired** with the next one
    // exactly when that one names the same expert at the next tile row, which is
    // how the schedule lays out an expert's run of tiles. A paired block serves
    // both warps from one weight stage; an unpaired one is an expert's last odd
    // tile, where the second warp has no rows and only its epilogue is dropped.
    // `paired` is uniform across the block, so the `__syncthreads()` in the
    // pipeline below is reached by every thread that has not returned.
    const int expert = tile_expert[blockIdx.y];
    if (expert < 0) {
        return;
    }
    // **One tile-map entry per block**, carrying the block's whole live row
    // count: this warp's rows are its own 16-row half of it, and a block whose
    // second half is padding still runs the pipeline - the weight stage and the
    // copies are the block's - dropping only that warp's epilogue.
    const int rows_here = tile_rows_live[blockIdx.y] - warp * omma_m;
    const int rows_live = rows_here > 0 ? rows_here : 0;
    const int row_base = tile_row_base[blockIdx.y] + warp * omma_m;
    const int k_tiles = k_cols / omma_k;
    const int n_tile0 = blockIdx.x * omma_n_tiles;

    // The one indirection the packed slab needs: this block's expert base, in
    // place of the fragment image's per-expert stride.
    const char *weight_base =
        reinterpret_cast<const char *>(static_cast<uintptr_t>(expert_weight[expert]));
    const char *scale_base =
        reinterpret_cast<const char *>(static_cast<uintptr_t>(expert_scale[expert]));
    // The per-tensor scale is the **expert's**, not the launch's: the
    // checkpoint calibrates one per matrix per expert, so a batch of ten carries
    // ten of them. The GEMV path could fold it into a scalar launch because it
    // ran one expert at a time; a batched launch reads it from the table beside
    // the two base pointers. It multiplies the epilogue and no product.
    const float scale2 = expert_scale2[expert];
    const b_inplace_offsets offsets =
        b_inplace_lane_offsets(n_tile0, k_cols, thread);
    // This warp's A-fragment row tile: `a_frag` holds `terms` 16-row tiles per
    // `k_tiles` steps, the first term's and (for `terms == 2`) the residual's.
    const int64_t a_tile_index =
        static_cast<int64_t>(row_base / omma_m) * k_tiles * terms;
    const int64_t a_base = a_tile_index * (warp_size * omma_a_words);

    // Tile 0's weights reach their stage before the loop. `register_copy`: the
    // register chunks below (`load_b_weight_chunks`), one tile in flight; else
    // the three-stage `cp.async` copy the prologue issues with the scales. The
    // **scales** are `cp.async` either way and always `stages` deep.
    b_weight_chunks chunks;
    if constexpr (register_copy) {
        load_b_weight_chunks(chunks, weight_base, offsets, 0);
        store_b_weight_chunks(&b_stage[0][0], chunks, offsets);
        if (k_tiles > 1) {
            load_b_weight_chunks(chunks, weight_base, offsets, 1);
        }
    }
    for (int stage = 0; stage < stages - 1; ++stage) {
        if (stage < k_tiles) {
            if constexpr (!register_copy) {
                prefetch_b_weights(b_stage[stage], weight_base, offsets, stage,
                                   thread);
            }
            prefetch_b_inplace_scale(b_scale_stage[stage], scale_base, offsets,
                                     stage, thread);
        }
        cp_async_commit();
    }

    float acc[omma_n_tiles][4];
    for (int n_tile = 0; n_tile < omma_n_tiles; ++n_tile) {
        for (int value = 0; value < 4; ++value) {
            acc[n_tile][value] = 0.f;
        }
    }

    for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
        cp_async_wait<stages - 2>();
        __syncthreads();
        if constexpr (register_copy) {
            const int prefetch = k_tile + 1;
            if (prefetch < k_tiles) {
                store_b_weight_chunks(&b_stage[prefetch % inplace_stages][0],
                                      chunks, offsets);
            }
            const int next = k_tile + inplace_stages;
            if (next < k_tiles) {
                load_b_weight_chunks(chunks, weight_base, offsets, next);
            }
        } else {
            const int prefetch = k_tile + stages - 1;
            if (prefetch < k_tiles) {
                prefetch_b_weights(b_stage[prefetch % stages], weight_base,
                                   offsets, prefetch, thread);
            }
        }
        const int scale_prefetch = k_tile + stages - 1;
        if (scale_prefetch < k_tiles) {
            prefetch_b_inplace_scale(b_scale_stage[scale_prefetch % stages],
                                     scale_base, offsets, scale_prefetch,
                                     thread);
        }
        cp_async_commit();

        const uint32_t *b_words =
            &b_stage[k_tile % (register_copy ? inplace_stages : stages)][0];
        const uint32_t *b_scales = &b_scale_stage[k_tile % stages][0];
        for (int term = 0; term < terms; ++term) {
            // The **same** weight stage multiplies both activation terms: the
            // first term's codes and the residual's are two fragments of the
            // same 64-value K window, so the residual costs 2x the MMA issues
            // and **no** extra weight bytes. The accumulator is shared, which
            // is what makes the two terms add up to the 8-bit product rather
            // than to two 4-bit products.
            const int64_t tile = a_tile_index + k_tile * terms + term;
            const int64_t a_tile_base =
                a_base + static_cast<int64_t>(k_tile * terms + term) *
                            (warp_size * omma_a_words);
            uint32_t a[omma_a_words];
            load_a_fragment(a, a_frag, a_tile_base, lane);
            const uint32_t scale_a = a_scale_frag[tile * warp_size + lane];
            for (int n_tile = 0; n_tile < omma_n_tiles; ++n_tile) {
                const uint32_t b0 = b_words[n_tile * warp_size + lane];
                const uint32_t b1 =
                    b_words[(b_stage_words / 2) + n_tile * warp_size + lane];
                const uint32_t scale_b = b_scales[n_tile * omma_n + lane / 4];
                omma_nvfp4(acc[n_tile], a, b0, b1, scale_a, scale_b);
            }
        }
    }

    if (rows_live <= 0) {
        return;
    }
    const int row_low_gathered = row_base + lane / 4;
    const int row_high_gathered = row_low_gathered + 8;
    // `destination` is the product's row map, or null when a gathered row is its
    // own output row: the down stage's rows go to the combine rows the route
    // gave them, which is what `moe_scatter_rows` used to do in a second launch.
    // The same bytes at the same address - the scatter is a pure move - and a
    // row the route marked `row_invalid` is dropped exactly as the scatter
    // dropped it. The convention is `moe_grouped_dequant_hmma`'s, so the two
    // down stages place their rows by one rule.
    const uint32_t row_low_target =
        lane / 4 < rows_live
            ? (destination == nullptr
                   ? static_cast<uint32_t>(row_low_gathered)
                   : destination[row_low_gathered])
            : row_invalid;
    const uint32_t row_high_target =
        lane / 4 + 8 < rows_live
            ? (destination == nullptr
                   ? static_cast<uint32_t>(row_high_gathered)
                   : destination[row_high_gathered])
            : row_invalid;
    const int column = blockIdx.x * tile_n + 2 * (lane % 4);
    for (int n_tile = 0; n_tile < omma_n_tiles; ++n_tile) {
        const int n = column + n_tile * omma_n;
        // The caller's row stride and column offset are the only epilogue
        // difference from the contiguous form: the routed gate/up stage writes
        // both halves of its `[row][gate | up]` layout from two launches, so
        // each lands `c_first` elements into a `2 * intermediate`-wide row.
        // They address the write, not the product: every accumulator above is
        // reached in the same k order.
        if (row_low_target != row_invalid) {
            float *out =
                c + static_cast<int64_t>(row_low_target) * c_row_stride +
                c_first + n;
            out[0] = acc[n_tile][0] * scale2;
            out[1] = acc[n_tile][1] * scale2;
        }
        if (row_high_target != row_invalid) {
            float *out =
                c + static_cast<int64_t>(row_high_target) * c_row_stride +
                c_first + n;
            out[0] = acc[n_tile][2] * scale2;
            out[1] = acc[n_tile][3] * scale2;
        }
    }
}

extern "C" __global__ void __launch_bounds__(inplace_threads)
moe_grouped_gemm_inplace(const uint32_t *__restrict__ a_frag,
                         const uint32_t *__restrict__ a_scale_frag,
                         const int64_t *__restrict__ expert_weight,
                         const int64_t *__restrict__ expert_scale,
                         const float *__restrict__ expert_scale2,
                         const int *__restrict__ tile_expert,
                         const int *__restrict__ tile_row_base,
                         const int *__restrict__ tile_rows_live,
                         const uint32_t *__restrict__ destination,
                         float *__restrict__ c, int n_cols, int k_cols,
                         int c_row_stride, int c_first, int tiles, int terms) {
    // The weight ring is `stages` deep for the asynchronous form and
    // `inplace_stages` for the register form; both fit the declaration, and the
    // block stays register-limited, so the 2,048 B the register regime does not
    // use costs it no occupancy (`6,912 + 1,024` driver = 12 blocks on the
    // 102,400 B part).
    __shared__ alignas(16) uint32_t b_stage[stages][b_stage_words];
    __shared__ alignas(16) uint32_t b_scale_stage[stages][b_scale_stage_words];

    // `fp4_terms_max` terms at most (`forward_arena.zig`'s `fp4_term_max`), and
    // the one-term instantiation is the pre-split kernel: same tile index, same
    // fragment base, same scale word, no residual.
    const bool register_copy =
        gridDim.x * gridDim.y >= inplace_register_copy_min_blocks;
    if (terms >= fp4_terms_max) {
        if (register_copy) {
            grouped_gemm_inplace_body<fp4_terms_max, true>(
                a_frag, a_scale_frag, expert_weight, expert_scale, expert_scale2,
                tile_expert, tile_row_base, tile_rows_live, destination, c,
                n_cols, k_cols, c_row_stride, c_first, tiles, b_stage,
                b_scale_stage);
        } else {
            grouped_gemm_inplace_body<fp4_terms_max, false>(
                a_frag, a_scale_frag, expert_weight, expert_scale, expert_scale2,
                tile_expert, tile_row_base, tile_rows_live, destination, c,
                n_cols, k_cols, c_row_stride, c_first, tiles, b_stage,
                b_scale_stage);
        }
        return;
    }
    if (register_copy) {
        grouped_gemm_inplace_body<1, true>(
            a_frag, a_scale_frag, expert_weight, expert_scale, expert_scale2,
            tile_expert, tile_row_base, tile_rows_live, destination, c, n_cols,
            k_cols, c_row_stride, c_first, tiles, b_stage, b_scale_stage);
    } else {
        grouped_gemm_inplace_body<1, false>(
            a_frag, a_scale_frag, expert_weight, expert_scale, expert_scale2,
            tile_expert, tile_row_base, tile_rows_live, destination, c, n_cols,
            k_cols, c_row_stride, c_first, tiles, b_stage, b_scale_stage);
    }
}

// ---------------------------------------------------------------------------
// The gate/up pair over the in-place operands, with the down stage's operand
// quantised in its epilogue: one launch where the shipped path spends three
// (`moe_grouped_gemm_inplace` for gate, again for up, then `moe_silu_quantize`).
//
// The two projections read the **same** activation fragments and share nothing
// else, so the block stages both experts' weight strips through one `cp.async`
// group and multiplies each k tile's A fragment twice: 2x the MACs against the
// bytes of one A read, and one launch instead of two. The second saving is the
// epilogue - `silu(gate) * up` is computed where the two products already are,
// so the f32 `[row][gate | up]` plane is never written and never read back. It
// was 2 x `intermediate` f32 a row, written by the two launches and read once
// by `moe_silu_quantize`.
//
// **The arithmetic is the three launches' arithmetic, not an approximation of
// it.** A weight stage is the same bytes at the same addresses
// (`load_b_weight_chunks`), each projection accumulates over the same k order with
// the same MMA, the epilogue applies the same two per-tensor scales and the same
// `silu`, and the quantiser runs the same rule `quantize_block` runs. What
// changes is only *which lanes* run it: the accumulator spreads one 16-value
// window over a quad of four lanes (two 8-column tiles, two columns a lane, rows
// `lane / 4` and `lane / 4 + 8`), so the window's max and its two packed words
// are two `shfl.bfly` steps away instead of one thread's serial loop over the
// same sixteen values.
// ---------------------------------------------------------------------------

// The window's shared maximum across the quad that holds it. A quad is
// `lane % 4` of one warp, so both butterflies stay inside it.
__device__ __forceinline__ float quad_max(float value) {
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 1));
    value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, 2));
    return value;
}

__device__ __forceinline__ uint32_t quad_or(uint32_t value) {
    value |= __shfl_xor_sync(0xffffffffu, value, 1);
    value |= __shfl_xor_sync(0xffffffffu, value, 2);
    return value;
}

// One 16-value window of the down stage's operand, quantised by
// `quantize_block`'s rule from the four values one lane of the window's quad
// holds, and written into the fragment at `(row, window)`.
//
// `values` arrives as the window's `j = 2 * quad`, `2 * quad + 1`,
// `8 + 2 * quad`, `9 + 2 * quad` - the accumulator's own order - and leaves as
// the residual of each, which is the second term's input. The packed words are
// the first eight values in the first and the second eight in the second, so
// this lane's four nibbles are at `4 * (2 * quad)` and `4 * (2 * quad + 1)` of
// each, which is the `quantize_block` layout with the quad filling it.
//
// `store` is false for a row past the block's live count, and it gates the
// **write**, not the arithmetic: the quad's butterflies need all four lanes, so
// the quantisation runs and only its result is dropped. A row past `rows_live`
// belongs to another block's expert - the block serves one expert's 32-row run,
// and the next run starts where this one stopped - so writing it here would put
// one expert's product in another's fragment, which is what the first cut of
// this kernel did (and KLD 0.31191 against 0.05510 is what it measured like).
template <int terms>
__device__ __forceinline__ void quantize_window_quad(
    uint32_t *__restrict__ frag, uint32_t *__restrict__ scales,
    int frag_base, int scale_base, int row, int window, float values[4],
    int quad, bool store) {
    float largest = 0.f;
    for (int index = 0; index < 4; ++index) {
        largest = fmaxf(largest, fabsf(values[index]));
    }
    const float magnitude = quad_max(largest);
    const float requested = magnitude > 0.f ? magnitude / 6.f : 1.f;
    const uint32_t encoded = e4m3_encode(requested);
    const float stored = e4m3_decode(encoded);
    uint32_t codes[4];
    uint32_t words[2] = {0u, 0u};
    for (int index = 0; index < 4; ++index) {
        codes[index] = e2m1_encode(values[index] / stored);
        words[index >> 1] |= codes[index] << (4 * (2 * quad + (index & 1)));
    }
    words[0] = quad_or(words[0]);
    words[1] = quad_or(words[1]);
    if (quad == 0 && store) {
        write_fragment(frag, scales, frag_base, scale_base, row, window, words,
                       encoded);
    }
    if (terms < 2) {
        return;
    }
    // The second term: what the first rounding left, by `e2m1_residual`'s rule
    // and quantised by the same `quantize_block`.
    for (int index = 0; index < 4; ++index) {
        const float rounded = e2m1_magnitude(codes[index]) * stored;
        values[index] -= (codes[index] & 8u) ? -rounded : rounded;
    }
    float second = 0.f;
    for (int index = 0; index < 4; ++index) {
        second = fmaxf(second, fabsf(values[index]));
    }
    const float residual_magnitude = quad_max(second);
    const float residual_requested =
        residual_magnitude > 0.f ? residual_magnitude / 6.f : 1.f;
    const uint32_t residual_encoded = e4m3_encode(residual_requested);
    const float residual_stored = e4m3_decode(residual_encoded);
    uint32_t residual_words[2] = {0u, 0u};
    for (int index = 0; index < 4; ++index) {
        const uint32_t code = e2m1_encode(values[index] / residual_stored);
        residual_words[index >> 1] |= code << (4 * (2 * quad + (index & 1)));
    }
    residual_words[0] = quad_or(residual_words[0]);
    residual_words[1] = quad_or(residual_words[1]);
    if (quad == 0 && store) {
        write_fragment(frag, scales, frag_base + warp_size * omma_a_words,
                       scale_base + warp_size, row, window, residual_words,
                       residual_encoded);
    }
}

// `gate_up` is the f32 `[row][gate | up]` product, or **null** when nothing
// reads it: the engine's down stage reads the fragments this epilogue writes,
// and the only caller that asks for the plane is the activation capture
// (`INFERNO_MOE_ACT_DUMP`). The branch is uniform across the launch and costs
// the quantised path one test a row.
template <int terms>
__device__ __forceinline__ void grouped_gemm_inplace_pair_body(
    const uint32_t *__restrict__ a_frag,
    const uint32_t *__restrict__ a_scale_frag,
    const int64_t *__restrict__ gate_weight,
    const int64_t *__restrict__ gate_scale,
    const float *__restrict__ gate_scale2,
    const int64_t *__restrict__ up_weight,
    const int64_t *__restrict__ up_scale,
    const float *__restrict__ up_scale2,
    const int *__restrict__ tile_expert,
    const int *__restrict__ tile_row_base,
    const int *__restrict__ tile_rows_live, float *__restrict__ gate_up,
    uint32_t *__restrict__ down_frag, uint32_t *__restrict__ down_scale_frag,
    int intermediate, int hidden, uint32_t (*gate_stage)[b_stage_words],
    uint32_t (*gate_scale_stage)[inplace_threads * scale_group],
    uint32_t (*up_stage)[b_stage_words],
    uint32_t (*up_scale_stage)[inplace_threads * scale_group]) {
    const int thread = threadIdx.x;
    const int lane = thread % warp_size;
    const int warp = thread / warp_size;
    // One tile-map entry per block, carrying the block's whole live row count:
    // this warp's rows are its own 16-row half, and a block whose second half is
    // padding still runs the pipeline and drops only the f32 product.
    const int expert = tile_expert[blockIdx.y];
    if (expert < 0) {
        return;
    }
    const int rows_here = tile_rows_live[blockIdx.y] - warp * omma_m;
    const int rows_live = rows_here > 0 ? rows_here : 0;
    const int row_base = tile_row_base[blockIdx.y] + warp * omma_m;
    const int k_tiles = hidden / omma_k;
    const int n_tile0 = blockIdx.x * omma_n_tiles;

    const char *gate_weight_base =
        reinterpret_cast<const char *>(static_cast<uintptr_t>(gate_weight[expert]));
    const char *gate_scale_base =
        reinterpret_cast<const char *>(static_cast<uintptr_t>(gate_scale[expert]));
    const char *up_weight_base =
        reinterpret_cast<const char *>(static_cast<uintptr_t>(up_weight[expert]));
    const char *up_scale_base =
        reinterpret_cast<const char *>(static_cast<uintptr_t>(up_scale[expert]));
    const float gate_scalar = gate_scale2[expert];
    const float up_scalar = up_scale2[expert];
    const b_inplace_offsets offsets =
        b_inplace_lane_offsets(n_tile0, hidden, thread);
    const int64_t a_tile_index =
        static_cast<int64_t>(row_base / omma_m) * k_tiles * terms;
    const int64_t a_base = a_tile_index * (warp_size * omma_a_words);

    // Group 0's scales land before the loop and the later groups are fetched
    // eight stages ahead of their first use, so the barrier at each stage is all
    // the visibility they need (`prefetch_scale_group`).
    const int64_t scale_row_bytes = hidden / nvfp4_block_k;
    const int first_group_words = min(scale_group, k_tiles);
    prefetch_scale_group(gate_scale_stage, 0, gate_scale_base, offsets,
                         scale_row_bytes, 0, first_group_words, thread);
    prefetch_scale_group(up_scale_stage, 0, up_scale_base, offsets,
                         scale_row_bytes, 0, first_group_words, thread);

    // Tile 0's weights go to the stage through registers before the loop; tile
    // 1's are already in flight in the register chunks the loop stores at its
    // first iteration (`load_b_weight_chunks`).
    b_weight_chunks gate_chunks;
    b_weight_chunks up_chunks;
    load_b_weight_chunks(gate_chunks, gate_weight_base, offsets, 0);
    load_b_weight_chunks(up_chunks, up_weight_base, offsets, 0);
    store_b_weight_chunks(&gate_stage[0][0], gate_chunks, offsets);
    store_b_weight_chunks(&up_stage[0][0], up_chunks, offsets);
    if (k_tiles > 1) {
        load_b_weight_chunks(gate_chunks, gate_weight_base, offsets, 1);
        load_b_weight_chunks(up_chunks, up_weight_base, offsets, 1);
    }
    // The **scales** are still `cp.async` and still `scale_group` k tiles deep,
    // so they keep the `stages - 1` commit accounting they had: two commits here
    // put group 0's fetch `stages - 1` groups ahead of its first read, exactly
    // as the weight prologue did when the weights were async too.
    for (int stage = 0; stage < stages - 1; ++stage) {
        cp_async_commit();
    }

    float gate_acc[omma_n_tiles][4];
    float up_acc[omma_n_tiles][4];
    for (int n_tile = 0; n_tile < omma_n_tiles; ++n_tile) {
        for (int value = 0; value < 4; ++value) {
            gate_acc[n_tile][value] = 0.f;
            up_acc[n_tile][value] = 0.f;
        }
    }

    for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
        cp_async_wait<stages - 2>();
        __syncthreads();
        const int prefetch = k_tile + 1;
        if (prefetch < k_tiles) {
            store_b_weight_chunks(&gate_stage[prefetch % pair_stages][0],
                                  gate_chunks, offsets);
            store_b_weight_chunks(&up_stage[prefetch % pair_stages][0],
                                  up_chunks, offsets);
        }
        const int next = k_tile + pair_stages;
        if (next < k_tiles) {
            load_b_weight_chunks(gate_chunks, gate_weight_base, offsets, next);
            load_b_weight_chunks(up_chunks, up_weight_base, offsets, next);
        }
        if (k_tile % scale_group == 0) {
            const int group = k_tile / scale_group + 1;
            const int first = group * scale_group;
            if (first < k_tiles) {
                prefetch_scale_group(gate_scale_stage, group % scale_banks,
                                     gate_scale_base, offsets, scale_row_bytes,
                                     first, min(scale_group, k_tiles - first),
                                     thread);
                prefetch_scale_group(up_scale_stage, group % scale_banks,
                                     up_scale_base, offsets, scale_row_bytes,
                                     first, min(scale_group, k_tiles - first),
                                     thread);
            }
        }
        cp_async_commit();

        const uint32_t *gate_words = &gate_stage[k_tile % pair_stages][0];
        const uint32_t *gate_scales = gate_scale_stage[scale_bank(k_tile)];
        const uint32_t *up_words = &up_stage[k_tile % pair_stages][0];
        const uint32_t *up_scales = up_scale_stage[scale_bank(k_tile)];
        for (int term = 0; term < terms; ++term) {
            const int64_t tile = a_tile_index + k_tile * terms + term;
            const int64_t a_tile_base =
                a_base + static_cast<int64_t>(k_tile * terms + term) *
                            (warp_size * omma_a_words);
            uint32_t a[omma_a_words];
            load_a_fragment(a, a_frag, a_tile_base, lane);
            const uint32_t scale_a = a_scale_frag[tile * warp_size + lane];
            for (int n_tile = 0; n_tile < omma_n_tiles; ++n_tile) {
                const uint32_t gate_b0 = gate_words[n_tile * warp_size + lane];
                const uint32_t gate_b1 = gate_words[(b_stage_words / 2) +
                                                    n_tile * warp_size + lane];
                const uint32_t gate_scale_b = gate_scales[scale_offset(
                    n_tile * omma_n + lane / 4, k_tile)];
                omma_nvfp4(gate_acc[n_tile], a, gate_b0, gate_b1, scale_a,
                           gate_scale_b);
                const uint32_t up_b0 = up_words[n_tile * warp_size + lane];
                const uint32_t up_b1 =
                    up_words[(b_stage_words / 2) + n_tile * warp_size + lane];
                const uint32_t up_scale_b = up_scales[scale_offset(
                    n_tile * omma_n + lane / 4, k_tile)];
                omma_nvfp4(up_acc[n_tile], a, up_b0, up_b1, scale_a, up_scale_b);
            }
        }
    }

    // The f32 `[row][gate | up]` product, for the activation capture only.
    // Indexed directly rather than through a pointer to the accumulators: an
    // address taken of `gate_acc` would put sixty-four registers on the stack,
    // and this branch must cost the quantised path nothing.
    if (gate_up != nullptr) {
        const int columns = blockIdx.x * tile_n + 2 * (lane % 4);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = half * 8 + lane / 4;
            if (row >= rows_live) {
                continue;
            }
            float *destination = gate_up +
                static_cast<int64_t>(row_base + row) * (2 * intermediate) +
                columns;
#pragma unroll
            for (int n_tile = 0; n_tile < omma_n_tiles; ++n_tile) {
                const int value = half * 2;
                destination[n_tile * omma_n] =
                    gate_acc[n_tile][value] * gate_scalar;
                destination[n_tile * omma_n + 1] =
                    gate_acc[n_tile][value + 1] * gate_scalar;
                destination[n_tile * omma_n + intermediate] =
                    up_acc[n_tile][value] * up_scalar;
                destination[n_tile * omma_n + intermediate + 1] =
                    up_acc[n_tile][value + 1] * up_scalar;
            }
        }
    }

    // The down stage's operand: `silu(gate) * up` quantised where it is
    // computed. Each warp writes the rows it has live and no others: a row past
    // `rows_live` is the next block's, so the guard is the f32 plane's guard and
    // it is load-bearing.
    const int quad = lane % 4;
    const int windows = tile_n / nvfp4_block_k;
    const int down_k_tiles = intermediate / omma_k;
    // tile_n = 32: omma_k / tile_n = 2 blocks share a 64-wide k tile's fragment
    // slot; the even block writes windows 0..1 and the odd one 2..3 (disjoint
    // regs and disjoint scale bytes of the same words - write_fragment's own
    // layout).
    const int fragment_tile = blockIdx.x / (omma_k / tile_n);
    const int window_base = (blockIdx.x % (omma_k / tile_n)) * windows;
    const int64_t down_tile =
        static_cast<int64_t>(row_base / omma_m) * down_k_tiles + fragment_tile;
    const int first_scale =
        static_cast<int>(down_tile * terms) * warp_size;
    // Every index into the accumulators here is a loop index, so the loops are
    // unrolled: a dynamic index would put the sixty-four accumulator registers
    // on the stack, which is what the first build of this eplogue did (168
    // registers, a 256 B stack frame, and every product through local memory).
#pragma unroll
    for (int window = 0; window < windows; ++window) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float values[4];
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
                for (int column = 0; column < 2; ++column) {
                    const int n_tile = 2 * window + pair;
                    const int index = pair * 2 + column;
                    const float gate_value =
                        gate_acc[n_tile][half * 2 + column] * gate_scalar;
                    const float up_value =
                        up_acc[n_tile][half * 2 + column] * up_scalar;
                    values[index] = silu(gate_value) * up_value;
                }
            }
            const int row = half * 8 + lane / 4;
            quantize_window_quad<terms>(
                down_frag, down_scale_frag, first_scale * omma_a_words,
                first_scale, row, window_base + window, values, quad,
                row < rows_live);
        }
    }
}

extern "C" __global__ void __launch_bounds__(inplace_threads)
moe_grouped_gemm_inplace_pair(const uint32_t *__restrict__ a_frag,
                              const uint32_t *__restrict__ a_scale_frag,
                              const int64_t *__restrict__ gate_weight,
                              const int64_t *__restrict__ gate_scale,
                              const float *__restrict__ gate_scale2,
                              const int64_t *__restrict__ up_weight,
                              const int64_t *__restrict__ up_scale,
                              const float *__restrict__ up_scale2,
                              const int *__restrict__ tile_expert,
                              const int *__restrict__ tile_row_base,
                              const int *__restrict__ tile_rows_live,
                              float *__restrict__ gate_up,
                              uint32_t *__restrict__ down_frag,
                              uint32_t *__restrict__ down_scale_frag,
                              int intermediate, int hidden, int terms) {
    // Two weight stages, the same 6,144 B each the single-projection block
    // stages, plus two scale banks of 2,048 B a projection: 20,480 B of static
    // shared, so 40,960 B at two blocks a SM against `AGENTS.md` rule 37's
    // 102,400 B and no dynamic carve. Registers bind first: 169 x 64 x 2.6 is six
    // blocks, which is what the driver reports and what it reported before.
    __shared__ alignas(16) uint32_t gate_stage[pair_stages][b_stage_words];
    __shared__ alignas(16) uint32_t
        gate_scale_stage[scale_banks][inplace_threads * scale_group];
    __shared__ alignas(16) uint32_t up_stage[pair_stages][b_stage_words];
    __shared__ alignas(16) uint32_t
        up_scale_stage[scale_banks][inplace_threads * scale_group];

    if (terms >= fp4_terms_max) {
        grouped_gemm_inplace_pair_body<fp4_terms_max>(
            a_frag, a_scale_frag, gate_weight, gate_scale, gate_scale2,
            up_weight, up_scale, up_scale2, tile_expert, tile_row_base,
            tile_rows_live, gate_up, down_frag, down_scale_frag, intermediate,
            hidden, gate_stage, gate_scale_stage, up_stage, up_scale_stage);
        return;
    }
    grouped_gemm_inplace_pair_body<1>(
        a_frag, a_scale_frag, gate_weight, gate_scale, gate_scale2, up_weight,
        up_scale, up_scale2, tile_expert, tile_row_base, tile_rows_live,
        gate_up, down_frag, down_scale_frag, intermediate, hidden, gate_stage,
        gate_scale_stage, up_stage, up_scale_stage);
}

extern "C" __global__ void __launch_bounds__(threads_per_block)
moe_grouped_gemm(const uint32_t *__restrict__ a_frag,
                 const uint32_t *__restrict__ a_scale_frag,
                 const uint32_t *__restrict__ b_frag,
                 const uint32_t *__restrict__ b_scale_frag,
                 const int *__restrict__ tile_expert,
                 const int *__restrict__ tile_row_base,
                 const int *__restrict__ tile_rows_live, float scale2,
                 float *__restrict__ c, int n_cols, int k_cols) {
    __shared__ uint32_t b_stage[stages][b_stage_words];
    __shared__ uint32_t b_scale_stage[stages][b_scale_stage_words];

    const int lane = threadIdx.x;
    const int row_tile = blockIdx.y;
    const int expert = tile_expert[row_tile];
    if (expert < 0) {
        return;
    }
    const int row_base = tile_row_base[row_tile];
    const int rows_live = tile_rows_live[row_tile];
    const int k_tiles = k_cols / omma_k;
    const int n_tiles = n_cols / omma_n;
    const int n_tile0 = blockIdx.x * omma_n_tiles;

    const int64_t frag_expert_base =
        static_cast<int64_t>(expert) * k_tiles * n_tiles * 64;
    const int64_t scale_expert_base =
        static_cast<int64_t>(expert) * k_tiles * n_tiles * omma_n;
    const int64_t a_tile_index = static_cast<int64_t>(row_base / omma_m) * k_tiles;
    const int64_t a_base = a_tile_index * (warp_size * omma_a_words);

    for (int stage = 0; stage < stages - 1; ++stage) {
        if (stage < k_tiles) {
            prefetch_b(b_stage[stage], b_scale_stage[stage], b_frag,
                       b_scale_frag, frag_expert_base, scale_expert_base, stage,
                       n_tile0, n_tiles, lane);
        }
        cp_async_commit();
    }

    float acc[omma_n_tiles][4];
    for (int n_tile = 0; n_tile < omma_n_tiles; ++n_tile) {
        for (int value = 0; value < 4; ++value) {
            acc[n_tile][value] = 0.f;
        }
    }

    for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
        cp_async_wait<stages - 2>();
        __syncthreads();
        const int prefetch = k_tile + stages - 1;
        if (prefetch < k_tiles) {
            prefetch_b(b_stage[prefetch % stages], b_scale_stage[prefetch % stages],
                       b_frag, b_scale_frag, frag_expert_base,
                       scale_expert_base, prefetch, n_tile0, n_tiles, lane);
        }
        cp_async_commit();

        const uint32_t *b_words = &b_stage[k_tile % stages][0];
        const uint32_t *b_scales = &b_scale_stage[k_tile % stages][0];
        const int64_t a_tile_base =
            a_base + static_cast<int64_t>(k_tile) * (warp_size * omma_a_words);
        uint32_t a[omma_a_words];
        load_a_fragment(a, a_frag, a_tile_base, lane);
        const uint32_t scale_a =
            a_scale_frag[(a_tile_index + k_tile) * warp_size + lane];

        for (int n_tile = 0; n_tile < omma_n_tiles; ++n_tile) {
            const uint32_t b0 =
                b_words[(n_tile * warp_size + lane) * omma_b_words];
            const uint32_t b1 =
                b_words[(n_tile * warp_size + lane) * omma_b_words + 1];
            const uint32_t scale_b = b_scales[n_tile * omma_n + lane / 4];
            omma_nvfp4(acc[n_tile], a, b0, b1, scale_a, scale_b);
        }
    }

    const int row_low = row_base + lane / 4;
    const int column = blockIdx.x * tile_n + 2 * (lane % 4);
    for (int n_tile = 0; n_tile < omma_n_tiles; ++n_tile) {
        const int n = column + n_tile * omma_n;
        if (lane / 4 < rows_live) {
            float *destination = c + static_cast<int64_t>(row_low) * n_cols + n;
            destination[0] = acc[n_tile][0] * scale2;
            destination[1] = acc[n_tile][1] * scale2;
        }
        if (lane / 4 + 8 < rows_live) {
            float *destination =
                c + static_cast<int64_t>(row_low + 8) * n_cols + n;
            destination[0] = acc[n_tile][2] * scale2;
            destination[1] = acc[n_tile][3] * scale2;
        }
    }
}

// ---------------------------------------------------------------------------
// 7. silu(gate) * up in f32, quantised straight into the down stage's
// activation fragments. Invalid gathered rows write zeros.
// ---------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(warp_size)
moe_silu_quantize(const float *__restrict__ gate_up,
                  const uint32_t *__restrict__ row_index, int intermediate,
                  uint32_t *__restrict__ frag,
                  uint32_t *__restrict__ scale_frag, int terms) {
    const int lane = threadIdx.x;
    const int k_tile = blockIdx.x;
    const int m_tile = blockIdx.y;
    const int k_tiles = intermediate / omma_k;
    const int k_base = k_tile * omma_k;
    const int width = 2 * intermediate;
    const int tile_index = m_tile * k_tiles + k_tile;

    for (int step = 0; step < 2; ++step) {
        const int block = lane + step * warp_size;
        const int row = block / nvfp4_scale_bytes;
        const int k_block = block % nvfp4_scale_bytes;
        const int gathered = m_tile * omma_m + row;
        const uint32_t token = row_index[gathered];
        const bool live = token != row_invalid;
        const int k0 = k_base + k_block * nvfp4_block_k;

        float values[nvfp4_block_k];
        for (int j = 0; j < nvfp4_block_k; ++j) {
            const int64_t source = static_cast<int64_t>(gathered) * width + k0 + j;
            values[j] = live ? silu(gate_up[source]) * gate_up[source + intermediate]
                             : 0.f;
        }
        uint32_t packed[2];
        uint32_t scale_byte;
        quantize_block(packed, &scale_byte, values);
        const int first_scale = (tile_index * terms + 0) * warp_size;
        write_fragment(frag, scale_frag, first_scale * omma_a_words,
                       first_scale, row, k_block, packed, scale_byte);
        if (terms < 2) {
            continue;
        }
        // The down stage's operand gets the same two-term treatment as the gate
        // and up stages' input: its residual is what a 4-bit rounding of
        // `silu(gate) * up` leaves, quantised by the same rule.
        const float stored = e4m3_decode(scale_byte);
        if (live) {
            const float largest = e2m1_residual(values, packed, stored);
            assert(largest >= 0.f);
        } else {
            for (int j = 0; j < nvfp4_block_k; ++j) {
                values[j] = 0.f;
            }
        }
        uint32_t packed_residual[2];
        uint32_t residual_scale_byte;
        quantize_block(packed_residual, &residual_scale_byte, values);
        const int second_scale = (tile_index * terms + 1) * warp_size;
        write_fragment(frag, scale_frag, second_scale * omma_a_words,
                       second_scale, row, k_block, packed_residual,
                       residual_scale_byte);
    }
}

// ---------------------------------------------------------------------------
// 8. Combine: routing-weighted scatter-add of the per-expert down outputs, plus
// the shared expert scaled by sigmoid(x . shared_expert_gate).
//
// One block per token, 256 threads: the block reduces the shared gate dot once,
// then each thread sums its columns over the token's top-k assignments in slot
// order (deterministic, no atomics) and adds the gated shared output.
// ---------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(combine_threads)
moe_combine(const uint32_t *__restrict__ indices,
            const uint32_t *__restrict__ assign_pos,
            const float *__restrict__ router_weights,
            const uint32_t *__restrict__ expert_offsets,
            const float *__restrict__ down_out,
            const float *__restrict__ shared_out,
            const float *__restrict__ shared_gate_logit,
            const float *__restrict__ x, int top_k, int k_cols,
            float *__restrict__ out) {
    __shared__ float partial[combine_threads / warp_size];
    __shared__ float gate_value;

    const int token = blockIdx.x;
    const int tid = threadIdx.x;
    const float *row = x + static_cast<int64_t>(token) * k_cols;

    float local = 0.f;
    for (int column = tid; column < k_cols; column += combine_threads) {
        local += row[column] * shared_gate_logit[column];
    }
    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        local += __shfl_down_sync(0xffffffffu, local, offset);
    }
    if (tid % warp_size == 0) {
        partial[tid / warp_size] = local;
    }
    __syncthreads();
    if (tid == 0) {
        float dot = 0.f;
        for (int w = 0; w < combine_threads / warp_size; ++w) {
            dot += partial[w];
        }
        gate_value = sigmoid(dot);
    }
    __syncthreads();

    for (int column = tid; column < k_cols; column += combine_threads) {
        float total = 0.f;
        for (int slot = 0; slot < top_k; ++slot) {
            const int pair = token * top_k + slot;
            const uint32_t expert = indices[pair];
            const int64_t gathered =
                static_cast<int64_t>(expert_offsets[expert]) + assign_pos[pair];
            total += down_out[gathered * k_cols + column] * router_weights[pair];
        }
        out[static_cast<int64_t>(token) * k_cols + column] =
            total + gate_value * shared_out[static_cast<int64_t>(token) * k_cols + column];
    }
}

// ---------------------------------------------------------------------------
// 9. Exact reference path: bf16-dequantised weights, f32 arithmetic.
//
// The dequantised weight matrix is uploaded as bf16 without the per-tensor
// scale: an e2m1 value times a ue4m3 block scale needs six mantissa bits, so
// bf16 holds it exactly, and the per-tensor f32 scale is folded into the
// epilogue where it costs no precision. The f32 FFMA product below is then the
// same arithmetic as the CPU oracle. The kernel is not timed as a throughput
// path: it is the numerical reference.
//
// `n_cols` need not be a whole 64-column tile. A partial tile's B slab already
// zero-fills past `n_cols` (the load below masks on `global_column < n_cols`),
// and the epilogue drops the columns the tile computes past `n_cols` instead
// of writing them, so a 160-column shard (or the shared expert's 1-column
// sigmoid gate) is exact rather than rounded up to a padded width: the padded
// columns are computed and discarded, never returned.
// ---------------------------------------------------------------------------

// The fused exact GEMM's body, with the product rows placed in a wider caller
// buffer (`c_row_stride`, `c_first`). Everything but the epilogue address is
// shared by the contiguous form and the row-strided one, so the two cannot
// compute different values.
__device__ __forceinline__ void moe_dense_f32_gemm_body(
    const float *__restrict__ a, const __nv_bfloat16 *__restrict__ b,
    float scale, float *__restrict__ c, int rows, int n_cols, int k_cols,
    int c_row_stride, int c_first) {
    __shared__ float a_tile[dense_tile_m][dense_tile_k + 1];
    __shared__ float b_tile[dense_tile_n][dense_tile_k + 1];

    const int lane = threadIdx.x % 16;
    const int warp = threadIdx.x / 16;
    const int m0 = blockIdx.y * dense_tile_m;
    const int n0 = blockIdx.x * dense_tile_n;

    float acc[4][4];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.f;
        }
    }

    for (int k0 = 0; k0 < k_cols; k0 += dense_tile_k) {
        for (int index = 0; index < 4; ++index) {
            const int position = threadIdx.x + index * dense_threads;
            const int row = position / dense_tile_k;
            const int column = position % dense_tile_k;
            const int global_row = m0 + row;
            a_tile[row][column] =
                global_row < rows
                    ? a[static_cast<int64_t>(global_row) * k_cols + k0 + column]
                    : 0.f;
            const int global_column = n0 + row;
            b_tile[row][column] =
                global_column < n_cols
                    ? bf16_to_f32(b[static_cast<int64_t>(global_column) * k_cols +
                                    k0 + column])
                    : 0.f;
        }
        __syncthreads();
        for (int kk = 0; kk < dense_tile_k; ++kk) {
            for (int i = 0; i < 4; ++i) {
                const float left = a_tile[warp * 4 + i][kk];
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] += left * b_tile[lane * 4 + j][kk];
                }
            }
        }
        __syncthreads();
    }

    for (int i = 0; i < 4; ++i) {
        const int row = m0 + warp * 4 + i;
        for (int j = 0; j < 4; ++j) {
            const int column = n0 + lane * 4 + j;
            // A partial last tile's dead columns are computed and dropped.
            if (row < rows && column < n_cols) {
                c[static_cast<int64_t>(row) * c_row_stride + c_first + column] =
                    acc[i][j] * scale;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(dense_threads)
moe_dense_f32_gemm(const float *__restrict__ a, const __nv_bfloat16 *__restrict__ b,
                   float scale, float *__restrict__ c, int rows, int n_cols,
                   int k_cols) {
    moe_dense_f32_gemm_body(a, b, scale, c, rows, n_cols, k_cols, n_cols, 0);
}

// The row-strided form: one launch over `rows` tokens whose products land
// `c_first` elements into an `c_row_stride`-wide row (the shared expert's
// `[token][gate | up]` layout). The grid and every accumulator are the
// contiguous form's, so each output is bit-identical to it.
extern "C" __global__ void __launch_bounds__(dense_threads)
moe_dense_f32_gemm_rows(const float *__restrict__ a,
                        const __nv_bfloat16 *__restrict__ b, float scale,
                        float *__restrict__ c, int rows, int n_cols,
                        int k_cols, int c_row_stride, int c_first) {
    moe_dense_f32_gemm_body(a, b, scale, c, rows, n_cols, k_cols,
                            c_row_stride, c_first);
}

// The decode shape of `moe_dense_f32_gemm`: the same product with **one** row.
//
// The fused kernel tiles 64 rows, so at one token 63 of its 64 tile rows are
// padding it still multiplies, and its grid is `n_cols / 64` blocks: at the
// production shape (router 512 columns, shared gate/up 640, shared down 2,560)
// that is 8-10 blocks doing 64x the arithmetic the step needs. One thread per
// output column is the only parallelism that is free of the accumulation
// order - the fused kernel gives each output one f32 accumulator walked in
// ascending k, and so does this - so a column is bit-identical and only the
// block count and the wasted rows change. Four 16-byte loads are issued before
// the first of them is used, so one warp per block still has enough loads in
// flight to cover DRAM latency.
//
// Grid: `ceil(n_cols / dense_row_threads)`; block: `dense_row_threads`.
constexpr int dense_row_threads = 32;

// Folds eight consecutive bf16 weights into `acc` in ascending order, the
// order the fused kernel's shared-memory tile walks them in.
__device__ __forceinline__ float dense_row_accumulate(
    float acc, const uint4 chunk, const float *__restrict__ values) {
    const __nv_bfloat162 *pairs =
        reinterpret_cast<const __nv_bfloat162 *>(&chunk);
    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        acc += values[2 * pair] * bf16_to_f32(pairs[pair].x);
        acc += values[2 * pair + 1] * bf16_to_f32(pairs[pair].y);
    }
    return acc;
}

extern "C" __global__ void __launch_bounds__(dense_row_threads)
moe_dense_f32_gemm_row(const float *__restrict__ a,
                       const __nv_bfloat16 *__restrict__ b, float scale,
                       float *__restrict__ c, int n_cols, int k_cols) {
    const int column = static_cast<int>(blockIdx.x) * dense_row_threads +
                       static_cast<int>(threadIdx.x);
    if (column >= n_cols) {
        return;
    }
    const __nv_bfloat16 *row = b + static_cast<int64_t>(column) *
                                       static_cast<int64_t>(k_cols);
    float acc = 0.0f;
    int k = 0;
    // The vector path needs `k_cols * 2` to be a multiple of 16 so that every
    // row starts 16-byte aligned; every matrix of this model does, and the
    // scalar tail is the fallback rather than a rounding-up assumption.
    if (k_cols % 8 == 0) {
        // **Sixteen chunks of loads are issued before the first of them is
        // consumed.** A column's work is 2560 dependent `acc +=` steps and the
        // launch is `n_cols / 32` single-warp blocks - 16 warps for the router
        // on 36 SMs - so the only occupancy this shape can have is loads in
        // flight per lane. One chunk at a time is 64 B per lane, which measured
        // 59 GB/s against a 427 GB/s floor (I-121); sixteen is 256 B per lane
        // and 64 words of registers, which the 32-thread block can afford. Both
        // loops accumulate in the same ascending order over the same operands,
        // so every output column stays bit-identical to the one-chunk form.
        for (; k + 128 <= k_cols; k += 128) {
            uint4 chunks[16];
            #pragma unroll
            for (int index = 0; index < 16; ++index) {
                chunks[index] =
                    *reinterpret_cast<const uint4 *>(row + k + 8 * index);
            }
            #pragma unroll
            for (int index = 0; index < 16; ++index) {
                acc = dense_row_accumulate(acc, chunks[index], a + k + 8 * index);
            }
        }
        for (; k + 32 <= k_cols; k += 32) {
            const uint4 chunk0 = *reinterpret_cast<const uint4 *>(row + k);
            const uint4 chunk1 = *reinterpret_cast<const uint4 *>(row + k + 8);
            const uint4 chunk2 = *reinterpret_cast<const uint4 *>(row + k + 16);
            const uint4 chunk3 = *reinterpret_cast<const uint4 *>(row + k + 24);
            acc = dense_row_accumulate(acc, chunk0, a + k);
            acc = dense_row_accumulate(acc, chunk1, a + k + 8);
            acc = dense_row_accumulate(acc, chunk2, a + k + 16);
            acc = dense_row_accumulate(acc, chunk3, a + k + 24);
        }
        for (; k + 8 <= k_cols; k += 8) {
            const uint4 chunk = *reinterpret_cast<const uint4 *>(row + k);
            acc = dense_row_accumulate(acc, chunk, a + k);
        }
    }
    for (; k < k_cols; ++k) {
        acc += a[k] * bf16_to_f32(row[k]);
    }
    c[column] = acc * scale;
}

// The **cooperative staged form** of the same one-row product.
//
// The per-column kernel above cannot leave the shape 512 columns give it: one
// thread per output column is 16 warps on a 36-SM card, so its weight reads are
// 16 independent dependent-load streams and nothing else is resident to hide a
// DRAM trip. In the regime the engine runs in - the router weight evicted from
// L2 by the layer's own ~118 MB of other reads - `tools/bench/router_row_shape`
// measures that shape at **31.7 us for 2.62 MB = 83 GB/s**, matching the 34.4 us
// the decode kernel audit records, and hoisting 32 chunks a lane instead of 16
// does not move it (32.7 us): the trips are not what is exposed, the whole warp
// is.
//
// So the block is widened without touching a column's accumulation: `staged_columns`
// output columns per block, `staged_threads` threads streaming those columns'
// weight rows for one k chunk into shared with `cp.async`, and **one thread per
// column** accumulating the previous chunk. The accumulate is the kernel above's
// own chain over the same bf16 words and the same f32 activation in the same
// ascending `k`, one `acc += a[k] * w` at a time, so every column is
// bit-identical (the engine's `the one-row exact GEMM is bit-identical to the
// fused tile` compares the bytes at all four decode shapes).
//
// Measured on the same bench, same cold rotation: **9.41 us = 279.7 GB/s = 3.37x**
// against the 31.7 us control. Two stages beat four (9.41 against 10.75) and eight
// columns a block beat sixteen and thirty-two: the chain is 2,560 dependent FFMA
// and the copy wants a chunk that costs about as long as it does.
constexpr int staged_columns = 8;
constexpr int staged_threads = 128;
constexpr int staged_warps = staged_threads / warp_size;
constexpr int staged_chunk = 512;
constexpr int staged_stages = 2;
// A row of `staged_chunk` bf16 is 1,024 B and 16-byte aligned; eight extra bf16 a
// row keeps that alignment (1,040 B) and breaks the 32-way shared-memory bank
// conflict the eight accumulate threads would otherwise take on `tile[c][k]`.
constexpr int staged_pad = 8;
constexpr int staged_row = staged_chunk + staged_pad;
constexpr int staged_stage_octets = staged_columns * (staged_chunk / 8);
constexpr int staged_octets_per_thread = staged_stage_octets / staged_threads;

static_assert(staged_stage_octets % staged_threads == 0,
              "whole 16 B copies per thread per stage");
static_assert((staged_row * 2) % 16 == 0, "16-byte aligned shared rows");
static_assert(staged_columns <= warp_size,
              "the accumulate threads are one warp");

// Issues one chunk's copies into `stage`. `column < n_cols && k < k_cols`
// predicates the copy, so a dead column or a past-the-end octet moves nothing;
// neither is ever read.
//
// **Consecutive threads copy consecutive octets of one weight row** (`index *
// staged_threads + tid`, not `tid * per_thread + index`): one warp instruction
// then covers 512 contiguous bytes of one row instead of every 64th byte of
// eight, which is the difference between 9.19 and 8.87 us on the router at
// `tools/bench/router_pair_shape` (cold rotation, 2.62 MB). Same octets, same
// order, so every column stays bit-identical.
__device__ __forceinline__ void dense_row_issue_stage(
    __nv_bfloat16 tile[staged_stages][staged_columns][staged_row],
    float activation[staged_stages][staged_chunk + 4],
    const float *__restrict__ a, const __nv_bfloat16 *__restrict__ b, int chunk,
    int stage, int first_column, int n_cols, int k_cols, int tid) {
    const int first_k = chunk * staged_chunk;
    for (int index = 0; index < staged_octets_per_thread; ++index) {
        const int linear = index * staged_threads + tid;
        const int column_in_block = linear / (staged_chunk / 8);
        const int octet = linear % (staged_chunk / 8);
        const int column = first_column + column_in_block;
        const int k = first_k + octet * 8;
        cp_async16_pred(&tile[stage][column_in_block][octet * 8],
                        b + static_cast<int64_t>(column) * k_cols + k,
                        column < n_cols && k < k_cols);
    }
    for (int index = tid; index < staged_chunk; index += staged_threads) {
        const int k = first_k + index;
        if (k < k_cols) {
            cp_async4(&activation[stage][index], a + k);
        }
    }
    cp_async_commit();
}

// One block's accumulation: `staged_columns` columns of `a @ b^T`, each walked
// in ascending `k` by one thread. The body both `moe_dense_f32_gemm_row_staged`
// and `moe_router_row_topk` run, so the fused launch's logits are the staged
// kernel's own bits rather than a second spelling of them.
__device__ __forceinline__ float dense_row_staged_body(
    const float *__restrict__ a, const __nv_bfloat16 *__restrict__ b,
    int n_cols, int k_cols,
    __nv_bfloat16 tile[staged_stages][staged_columns][staged_row],
    float activation[staged_stages][staged_chunk + 4]) {
    const int tid = static_cast<int>(threadIdx.x);
    const int first_column = static_cast<int>(blockIdx.x) * staged_columns;
    const int chunks = (k_cols + staged_chunk - 1) / staged_chunk;

    float acc = 0.0f;
    if (chunks > 0) {
        dense_row_issue_stage(tile, activation, a, b, 0, 0, first_column, n_cols,
                              k_cols, tid);
    }
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int stage = chunk % staged_stages;
        if (chunk + 1 < chunks) {
            dense_row_issue_stage(tile, activation, a, b, chunk + 1,
                                  (chunk + 1) % staged_stages, first_column,
                                  n_cols, k_cols, tid);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        if (tid < staged_columns && first_column + tid < n_cols) {
            const __nv_bfloat16 *source = tile[stage][tid];
            const float *values = activation[stage];
            const int remaining = k_cols - chunk * staged_chunk;
            const int last =
                remaining < staged_chunk ? remaining : staged_chunk;
            int j = 0;
            // Unrolled so the shared loads of the next octets are issued while
            // the chain above them runs: eight accumulate threads are the whole
            // of this warp's hide.
            #pragma unroll 8
            for (; j + 8 <= last; j += 8) {
                const uint4 packed =
                    *reinterpret_cast<const uint4 *>(source + j);
                acc = dense_row_accumulate(acc, packed, values + j);
            }
            for (; j < last; ++j) {
                acc += values[j] * bf16_to_f32(source[j]);
            }
        }
        __syncthreads();
    }
    return acc;
}

extern "C" __global__ void __launch_bounds__(staged_threads)
moe_dense_f32_gemm_row_staged(const float *__restrict__ a,
                              const __nv_bfloat16 *__restrict__ b, float scale,
                              float *__restrict__ c, int n_cols, int k_cols) {
    __shared__ __nv_bfloat16 tile[staged_stages][staged_columns][staged_row];
    __shared__ float activation[staged_stages][staged_chunk + 4];

    const float acc = dense_row_staged_body(a, b, n_cols, k_cols, tile,
                                            activation);
    const int column = static_cast<int>(blockIdx.x) * staged_columns +
                       static_cast<int>(threadIdx.x);
    if (threadIdx.x < staged_columns && column < n_cols) {
        c[column] = acc * scale;
    }
}

// The **row-batched** form of `moe_dense_f32_gemm_row_staged`: `rows`
// activation rows against the one BF16 weight in a single launch.
//
// The weight is the whole of this launch's traffic: 2.62 MB at the router's
// 512 columns against the 10 KB of an activation row. `rows` launches of the
// one-row kernel therefore read it `rows` times (`moe_dense_f32_gemm_row_staged`
// is 28 launches at two rows and 56 at four, rank 0's fourteen layers), while
// one m-row launch stages each chunk of it once and accumulates every row's
// column from it.
//
// Every column's chain is the one-row kernel's own: the same
// `dense_row_accumulate` over the same bf16 words and the same f32 activation
// in the same ascending `k`, one row at a time, and the same `acc * scale`
// store. So a product is bit-identical to the one-row launch's for that row
// (`moe.zig`'s `the row-batched one-row GEMM is bit-identical to one launch a
// row`).
//
// **Nine rows in batches of five (W9-ROWBOUND, 2026-12-17).** The decode
// form's row bound is `INFERNO_MTP_K + 1` = 9 now, and the shared activation
// tile cannot grow to nine rows: `tile` is 2 x 8 x 520 bf16 (16,640 B) and
// `activation` 2 x 5 x 516 f32 (20,640 B) = 37,280 B, while a nine-row tile
// would be 53,792 B and break rule 37's `smem x 2 <= 102,400 B` (51,200 B a
// block), i.e. lose the second resident block. So the kernel walks row
// **batches** of `staged_row_batch` (5) rows, each the existing pipeline, and
// a 9-row verify reads the weight twice; the bit-identity argument is per row
// and unchanged.
//
// **One thread a (column, row), not one thread a column (W9-ROW, 2026-12-17).**
// The staged tile's accumulate phase is a 2,560-long dependent FFMA chain:
// with a thread a column walking `rows` chains the launch is chain-bound and
// the wall grows with the rows it was meant to amortise (rank 0's fourteen
// layers: 0.223 ms at two rows against 0.366 at four), while the block's other
// 120 threads wait for it. The block has `staged_columns * staged_row_batch`
// = 40 threads that can each walk one chain instead, which costs nothing: the
// chains are independent, they read the same staged tile and activation rows,
// and each one is the identical chain in the identical order.
constexpr int staged_row_batch = 5;
// The most rows one launch takes: the decode form's row bound (`INFERNO_MTP_K
// + 1`, mirrored by `moe.zig`'s `dense_row_rows_max`).
constexpr int staged_rows_max = 9;
constexpr int staged_smem_bytes =
    staged_stages * staged_columns * staged_row *
        static_cast<int>(sizeof(__nv_bfloat16)) +
    staged_stages * staged_row_batch * (staged_chunk + 4) *
        static_cast<int>(sizeof(float));
static_assert(staged_smem_bytes <= 51200,
              "rule 37: two blocks a SM at 102,400 B of shared memory");
// `moe_router_rows_topk` adds one top-k scratch a warp to the rows GEMM's own
// tile: `staged_warps` buffers of `experts_static_max` floats. The row-batched
// kernel is the one rule 37 has to hold for (its grid is the launch), so the
// fused form's budget is asserted here rather than discovered at a launch.
constexpr int router_rows_topk_smem_bytes =
    staged_smem_bytes +
    staged_warps * experts_static_max * static_cast<int>(sizeof(float));
static_assert(router_rows_topk_smem_bytes <= 51200,
              "rule 37: the fused rows router keeps two blocks a SM");

static_assert(staged_columns * staged_rows_max <= staged_threads,
              "a (column, row) thread each: one thread pulls one chain");

__device__ __forceinline__ void dense_row_issue_stage_rows(
    __nv_bfloat16 tile[staged_stages][staged_columns][staged_row],
    float activation[staged_stages][staged_row_batch][staged_chunk + 4],
    const float *__restrict__ a, const __nv_bfloat16 *__restrict__ b, int rows,
    int chunk, int stage, int first_column, int n_cols, int k_cols, int tid) {
    const int first_k = chunk * staged_chunk;
    for (int index = 0; index < staged_octets_per_thread; ++index) {
        const int linear = index * staged_threads + tid;
        const int column_in_block = linear / (staged_chunk / 8);
        const int octet = linear % (staged_chunk / 8);
        const int column = first_column + column_in_block;
        const int k = first_k + octet * 8;
        cp_async16_pred(&tile[stage][column_in_block][octet * 8],
                        b + static_cast<int64_t>(column) * k_cols + k,
                        column < n_cols && k < k_cols);
    }
    for (int index = tid; index < staged_chunk * rows; index += staged_threads) {
        const int row = index / staged_chunk;
        const int within = index % staged_chunk;
        const int k = first_k + within;
        if (k < k_cols) {
            cp_async4(&activation[stage][row][within],
                      a + static_cast<int64_t>(row) * k_cols + k);
        }
    }
    cp_async_commit();
}

/// One launch's worth of the row-batched exact GEMM over `rows` activation
/// rows: the whole block's work, from the staged weight copies to the
/// `acc * scale` store. Split out of `moe_dense_f32_gemm_row_rows` so the fused
/// rows router (`moe_router_rows_topk`) runs this same body and not a copy of
/// it - the logits a fused launch writes are the two-launch form's bits by
/// construction, the way `dense_row_staged_body` is for one row.
__device__ __forceinline__ void dense_row_rows_staged_body(
    const float *__restrict__ a, const __nv_bfloat16 *__restrict__ b,
    float scale, float *__restrict__ c, int n_cols, int k_cols, int rows,
    __nv_bfloat16 tile[staged_stages][staged_columns][staged_row],
    float activation[staged_stages][staged_row_batch][staged_chunk + 4]) {
    const int tid = static_cast<int>(threadIdx.x);
    const int first_column = static_cast<int>(blockIdx.x) * staged_columns;
    const int chunks = (k_cols + staged_chunk - 1) / staged_chunk;
    // This thread's (column, row-in-batch) pair: `staged_columns` columns a
    // block, one thread each, then the next block of `staged_columns` threads
    // the next row. `active` is the whole of the guard both the accumulate and
    // the store use, so a thread past the batch or past `n_cols` writes nothing.
    const int lane_column = tid % staged_columns;
    const int lane_row = tid / staged_columns;
    const int column = first_column + lane_column;

    // One batch of `staged_row_batch` rows at a time: the shared activation
    // tile holds a batch, so `rows` beyond it is a second pass over the
    // weight rather than a larger tile (see `staged_smem_bytes`).
    for (int row_base = 0; row_base < rows; row_base += staged_row_batch) {
        const int remaining = rows - row_base;
        const int batch_rows =
            remaining < staged_row_batch ? remaining : staged_row_batch;
        const float *batch_a = a + static_cast<int64_t>(row_base) * k_cols;
        float *batch_c = c + static_cast<int64_t>(row_base) * n_cols;
        const bool active = lane_row < batch_rows && column < n_cols;
        float acc = 0.0f;

        if (chunks > 0) {
            dense_row_issue_stage_rows(tile, activation, batch_a, b, batch_rows,
                                       0, 0, first_column, n_cols, k_cols, tid);
        }
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int stage = chunk % staged_stages;
            if (chunk + 1 < chunks) {
                dense_row_issue_stage_rows(tile, activation, batch_a, b,
                                           batch_rows, chunk + 1,
                                           (chunk + 1) % staged_stages,
                                           first_column, n_cols, k_cols, tid);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
            if (active) {
                const __nv_bfloat16 *source = tile[stage][lane_column];
                const float *values = activation[stage][lane_row];
                const int remaining_k = k_cols - chunk * staged_chunk;
                const int last =
                    remaining_k < staged_chunk ? remaining_k : staged_chunk;
                int j = 0;
                #pragma unroll 8
                for (; j + 8 <= last; j += 8) {
                    const uint4 packed =
                        *reinterpret_cast<const uint4 *>(source + j);
                    acc = dense_row_accumulate(acc, packed, values + j);
                }
                for (; j < last; ++j) {
                    acc += values[j] * bf16_to_f32(source[j]);
                }
            }
            __syncthreads();
        }

        if (active) {
            batch_c[static_cast<int64_t>(lane_row) * n_cols + column] =
                acc * scale;
        }
    }
}

extern "C" __global__ void __launch_bounds__(staged_threads)
moe_dense_f32_gemm_row_rows(const float *__restrict__ a,
                            const __nv_bfloat16 *__restrict__ b, float scale,
                            float *__restrict__ c, int n_cols, int k_cols,
                            int rows) {
    assert(rows > 0);
    assert(rows <= staged_rows_max);
    __shared__ __nv_bfloat16 tile[staged_stages][staged_columns][staged_row];
    __shared__ float activation[staged_stages][staged_row_batch]
                                [staged_chunk + 4];

    dense_row_rows_staged_body(a, b, scale, c, n_cols, k_cols, rows, tile,
                               activation);
}

// ---------------------------------------------------------------------------
// 9b. The decode router pair in one launch: logits and top-k.
//
// `moe_router_topk` above is the general form (one block a token, 128 threads,
// the block's reduction in shared). At one token the pair is two launches of a
// few microseconds each, and the audit's rank-0 table charges them 12.7 + 7.7 =
// 20.4 us a layer (the event brackets make up ~4.6 us of that: the pair timed
// as bare back-to-back launches is 15.7 us in `tools/bench/router_pair_shape`).
//
// One launch removes the second. The grid is the staged GEMM's own, so the
// top-k's owner has to know when the last block's columns have landed: every
// block writes its columns, fences, and counts itself into `arrived`, and the
// block whose increment is `gridDim.x - 1` resets the counter and runs the
// selection over the 2 KB of logits (L2-resident, written by this same grid,
// read back with `__ldcg` so the other blocks' writes cannot be missed).
//
// The selection is **one warp**, sixteen candidates a lane in registers: the
// reduction over the warp is the shuffle, so a round needs no shared hand-off
// and no `__syncthreads`. Two sections stay exactly the reference's own order
// and are what keeps the outputs bit-identical to the two-launch form:
// the probability sum is a sequential index-order accumulation in lane 0, and
// the normalisation is applied *before* the selection (so a pair that ties only
// after the scaling is still broken by the lower expert). The comparison is a
// rank key, `prob bits` over `0xFFFF - expert`, because a single unsigned max
// over that is the reference's "greater value, or equal value and lower
// expert" - measured 4.24 us against 4.65 for the shipped form's float-plus-id
// pair, and 6.55 for the 128-thread block kernel.
constexpr int router_row_topk_max = 16;
static_assert(router_row_topk_max * warp_size >= experts_static_max,
              "one register slot an expert a lane");

// One warp's top-k over `row[0..n_experts)`, written to `indices`/`weights`.
// `cache_global` reads the logits with `__ldcg`: the fused launch reads columns
// other blocks of its own grid wrote, which this block's L1 may not hold.
//
// `probs` is the caller's `experts_static_max`-float shared scratch: the
// one-row fused router owns one, and the rows form gives each of its warps its
// own so `rows` top-k selections run in parallel over one launch's logits.
// Which buffer a warp uses cannot change a number - every value in it is
// written by that warp before it is read.
__device__ __forceinline__ void router_topk_warp_body(
    const float *__restrict__ row, uint32_t *__restrict__ indices,
    float *__restrict__ weights, int n_experts, int top_k, int lane,
    float *probs) {
    constexpr int per_lane = experts_static_max / warp_size;
    if (n_experts > experts_static_max || top_k > router_row_topk_max ||
        top_k > n_experts) {
        return;
    }

    float values[per_lane];
    float local_max = -INFINITY;
    #pragma unroll
    for (int j = 0; j < per_lane; ++j) {
        const int e = lane + warp_size * j;
        if (e < n_experts) {
            values[j] = __ldcg(row + e);
            local_max = fmaxf(local_max, values[j]);
        } else {
            values[j] = -INFINITY;
        }
    }
    float largest = local_max;
    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
    }
    #pragma unroll
    for (int j = 0; j < per_lane; ++j) {
        const int e = lane + warp_size * j;
        if (e < n_experts) {
            values[j] = expf(values[j] - largest);
            probs[e] = values[j];
        }
    }
    __syncwarp();
    // Summed sequentially in index order, not as a tree: the reference sums its
    // probability vector in that order, and the router-weight gate is 1e-6
    // relative, which a different summation order can miss.
    if (lane == 0) {
        float value = 0.f;
        for (int e = 0; e < n_experts; ++e) {
            value += probs[e];
        }
        probs[0] = value;
    }
    __syncwarp();
    const float inverse = 1.f / __shfl_sync(0xffffffffu, probs[0], 0);

    // `probs` is dead once the sum is taken; the selected values reuse it.
    float *selected = probs;
    unsigned long long keys[per_lane];
    #pragma unroll
    for (int j = 0; j < per_lane; ++j) {
        const int e = lane + warp_size * j;
        keys[j] = e < n_experts
                      ? (static_cast<unsigned long long>(
                             __float_as_uint(values[j] * inverse))
                         << 32) | static_cast<unsigned int>(0xFFFFu - e)
                      : 0ull;
    }
    for (int slot = 0; slot < top_k; ++slot) {
        unsigned long long best = 0ull;
        #pragma unroll
        for (int j = 0; j < per_lane; ++j) {
            best = keys[j] > best ? keys[j] : best;
        }
        for (int offset = warp_size / 2; offset > 0; offset /= 2) {
            const unsigned long long other =
                __shfl_xor_sync(0xffffffffu, best, offset);
            best = other > best ? other : best;
        }
        const int best_e = static_cast<int>(0xFFFFu - (best & 0xFFFFu));
        if (lane == 0) {
            selected[slot] =
                __uint_as_float(static_cast<unsigned int>(best >> 32));
            indices[slot] = static_cast<uint32_t>(best_e);
        }
        if (best_e % warp_size == lane) {
            keys[best_e / warp_size] = 0ull;
        }
        __syncwarp();
    }
    if (lane == 0) {
        // `norm_topk_prob`: divide by the sum of the selected values, summed in
        // selection order exactly as the reference does.
        float norm = 0.f;
        for (int slot = 0; slot < top_k; ++slot) {
            norm += selected[slot];
        }
        const float scale = 1.f / norm;
        for (int slot = 0; slot < top_k; ++slot) {
            weights[slot] = selected[slot] * scale;
        }
    }
}

// The fused decode router: `moe_dense_f32_gemm_row_staged` plus the one-warp
// top-k of `moe_router_topk`, in one launch. `arrived` is a `u32[1]` counter
// that is zero before every launch: the last block clears it before it returns,
// so one launch's write cannot be seen by the next one.
extern "C" __global__ void __launch_bounds__(staged_threads)
moe_router_row_topk(const float *__restrict__ a,
                    const __nv_bfloat16 *__restrict__ b, float scale,
                    float *__restrict__ c, uint32_t *__restrict__ indices,
                    float *__restrict__ weights,
                    unsigned int *__restrict__ arrived, int n_cols, int k_cols,
                    int top_k) {
    __shared__ __nv_bfloat16 tile[staged_stages][staged_columns][staged_row];
    __shared__ float activation[staged_stages][staged_chunk + 4];
    __shared__ float probs[experts_static_max];
    __shared__ int last_block;

    const int tid = static_cast<int>(threadIdx.x);
    const float acc = dense_row_staged_body(a, b, n_cols, k_cols, tile,
                                            activation);
    const int column = static_cast<int>(blockIdx.x) * staged_columns + tid;
    if (tid < staged_columns && column < n_cols) {
        c[column] = acc * scale;
    }
    // Every byte this block wrote is visible before the counter moves; the
    // owner's read of the counter is the acquire side.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned int done = atomicAdd(arrived, 1u);
        last_block = done == gridDim.x - 1 ? 1 : 0;
        if (last_block != 0) {
            *arrived = 0u;
        }
    }
    __syncthreads();
    if (last_block == 0 || tid >= warp_size) {
        return;
    }
    router_topk_warp_body(c, indices, weights, n_cols, top_k, tid, probs);
}

// The fused **rows** router: `moe_dense_f32_gemm_row_rows` plus one warp's top-k
// a row, in one launch - the `k + 1`-row verify form of `moe_router_row_topk`.
//
// The decode form runs the router as two launches at `tokens > 1`
// (`moe_dense_f32_gemm_row_rows` then `moe_router_topk`, one block a token),
// and the pair is 19.3 us a layer at three rows against 14.1 us for the one-row
// fused launch: the second launch's own transition plus a block-kernel
// selection the warp form already does in 4.2 us. This is that same fusion at
// the rows shape.
//
// **The fusion changes no number.** The logits are the rows kernel's own body
// (`dense_row_rows_staged_body`), the selection is `moe_router_topk`'s
// (`router_topk_warp_body`, the one-row fused router's, already gated
// bit-identical to it), and each row's selection reads only that row's logits.
// The one ordering the cross-block read needs is the one-row fused launch's:
// every block fences its columns before counting itself into `arrived`, and the
// block whose increment is `gridDim.x - 1` clears the counter and selects.
//
// A warp a row while `rows` fits the block's four warps; past that the warps
// loop (the decode form's nine-row bound is two selections a warp).
extern "C" __global__ void __launch_bounds__(staged_threads)
moe_router_rows_topk(const float *__restrict__ a,
                     const __nv_bfloat16 *__restrict__ b, float scale,
                     float *__restrict__ c, uint32_t *__restrict__ indices,
                     float *__restrict__ weights,
                     unsigned int *__restrict__ arrived, int n_cols, int k_cols,
                     int top_k, int rows) {
    assert(rows > 0);
    assert(rows <= staged_rows_max);
    __shared__ __nv_bfloat16 tile[staged_stages][staged_columns][staged_row];
    __shared__ float activation[staged_stages][staged_row_batch]
                                [staged_chunk + 4];
    __shared__ float probs[staged_warps][experts_static_max];
    __shared__ int last_block;

    const int tid = static_cast<int>(threadIdx.x);
    dense_row_rows_staged_body(a, b, scale, c, n_cols, k_cols, rows, tile,
                               activation);
    // Every byte this block wrote is visible before the counter moves; the
    // owner's read of the counter is the acquire side.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned int done = atomicAdd(arrived, 1u);
        last_block = done == gridDim.x - 1 ? 1 : 0;
        if (last_block != 0) {
            *arrived = 0u;
        }
    }
    __syncthreads();
    if (last_block == 0) {
        return;
    }
    const int warp = tid / warp_size;
    const int lane = tid % warp_size;
    for (int row = warp; row < rows; row += staged_warps) {
        router_topk_warp_body(c + static_cast<int64_t>(row) * n_cols,
                              indices + static_cast<int64_t>(row) * top_k,
                              weights + static_cast<int64_t>(row) * top_k, n_cols,
                              top_k, lane, probs[warp]);
        __syncwarp();
    }
}

// ---------------------------------------------------------------------------
// 9b. The device route resolver: one layer's route, resolved to the grouped
// decode GEMV's own tables.
// ---------------------------------------------------------------------------

// The two record shapes the grouped decode GEMV reads, declared again here
// because a cubin is one translation unit: `kernels/gemv.cu` is the definition
// (`GemvF32GroupPair` / `GemvF32Group`), and the static asserts below are what
// keeps the two spellings one layout. A field added there and not here would
// move an offset this kernel writes and the GEMV reads.
struct RouteGroupPair {
    const uint8_t *w_packed_gate;
    const uint8_t *w_scales_gate;
    const uint8_t *w_packed_up;
    const uint8_t *w_scales_up;
    const float *x;
    float *y;
    float gate_scale_2;
    float up_scale_2;
};
static_assert(sizeof(RouteGroupPair) == 56,
              "the fused gate/up GEMV's record is 56 bytes");

struct RouteGroup {
    const uint8_t *w_packed;
    const uint8_t *w_scales;
    const float *x;
    float *y;
    float scale_2;
    uint32_t pad;
};
static_assert(sizeof(RouteGroup) == 40,
              "the grouped GEMV's record is 40 bytes");

// The two record shapes the row-batched grouped decode GEMV reads
// (`GemvF32GroupPairRows` / `GemvF32GroupRows` in `kernels/gemv.cu`), declared
// again here because a cubin is one translation unit; `moe.zig`'s
// `F32GroupPairRows` / `F32GroupRows` static-assert the same layouts.
struct RouteGroupPairRows {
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
static_assert(sizeof(RouteGroupPairRows) == 56,
              "the row-batched grouped gate/up record is 56 bytes");

struct RouteGroupRows {
    const uint8_t *w_packed;
    const uint8_t *w_scales;
    const int *y_rows;
    float scale_2;
    int x_first;
    int m;
    int pad;
};
static_assert(sizeof(RouteGroupRows) == 40,
              "the row-batched grouped down record is 40 bytes");

// Extents one layer's slab image carries: the twelve records `SlabMeta` holds
// (weight, block scales and per-tensor scale for gate, up and down, in the
// walk's order), a row per layer because every expert of a layer has the same
// layout (`shard.requireSameLayout`).
constexpr int route_extents = 12;

// The residency bit is the slot number itself: a slot of `route_no_slot` is an
// expert this rank does not hold, so a stale slot cannot be read as valid.
constexpr uint32_t route_no_slot = 0xFFFFFFFFu;

// Rows a route may cover (`INFERNO_MTP_K + 1`): one decode token or a verify.
// Mirrors `moe.zig`'s `dense_row_rows_max`; the launcher asserts the two agree.
constexpr int route_rows_max = staged_rows_max;
constexpr int route_pairs_max = route_rows_max * router_row_topk_max;
// One block, one thread per route pair (a verify's union is at most 9 x 16 =
// 144 pairs). The one-row form launches only `top_k` threads of it.
constexpr int route_rows_threads = 160;
static_assert(route_pairs_max <= route_rows_threads,
              "a thread per route pair, in one block");

// One block: one thread per selected expert at one token, or one thread per
// (token, slot) pair for a verify's `tokens` rows. No tensor pipe: the resolver
// is a table build, not a product.
//
// **One token (`tokens == 1`) writes what `exec.routedExpertSlabGrouped`
// writes.** That loop took the layer's distinct experts in ascending order,
// addressed each one's resident slot through `provider.slab`, and filled one
// `GemvF32GroupPair` (gate and up, one activation row each, one shared
// `gate/up` per-tensor scale) and one `GemvF32Group` (down) per expert, `index`
// selecting the activation row of `moe_act`. Here thread `i` is the router's
// slot `i`, so the activation row is `i` and the combine row is `i` under the
// `.slot` layout (or the expert id under `.expert`). The grouped GEMV's blocks
// are independent per `blockIdx.y`, so which row of the table carries which
// expert cannot move a product: the same records, in router order instead of
// ascending order, are the same arithmetic.
//
// **A verify (`tokens` 2..=9) writes the union group table**
// `exec.routedExpertSlabGroupedRows` builds on the host: one
// `GemvF32GroupPairRows` and one `GemvF32GroupRows` record per distinct expert
// of the layer, in the **same ascending-expert, token-order** the host's
// `planRoutedPairs` produces, plus the route-pair table (`sources` then
// `destinations`) those records point into. Thread `i` is pair `i` of the
// row-major `indices[tokens * top_k]` (token `i / top_k`, router slot
// `i % top_k`); its rank in (expert, token, slot) order is the pair's place in
// the table, so every expert's span is its routed rows in token order and its
// `act_first` / `x_first` is the span's start. `status` is then
// `[miss_flag, distinct_count, slot per distinct expert ascending]`.
//
// **A miss is written, not refused.** A selected expert whose directory entry
// is `route_no_slot` sets `status[0]`. In the one-row form the record is
// **inert**: the destination row the product would write is set as usual,
// every pointer and scale is zero, and `x == nullptr` is what the two grouped
// GEMV kernels test before staging an activation - they zero the destination
// row and read nothing through a pointer this kernel did not resolve. In the
// rows form the expert's records carry `m = 0` (the row-batched kernel's row
// loop does not run) and the resolver zeroes the miss's destination rows. A
// no-readback step (A2) launches the grouped kernels before the host knows the
// route missed; those kernels read `distinct` from `status[1]` on the device,
// so a slot past `distinct` is never indexed and no pointer the miss left
// unresolved is read (the void rows stay finite, and the end-of-step flag
// reruns the step).
//
// **`status[0]` is cleared here, not by the host.** One launch, one flag: the
// clearing store is thread 0's and comes before the barrier every miss's
// `atomicOr` is ordered after, so a previous layer's miss cannot be read as
// this one's (the test `the route resolver's miss flag is this launch's` is the
// check).
extern "C" __global__ void __launch_bounds__(route_rows_threads)
moe_route_resolve(const uint32_t *__restrict__ indices,
                  const uint32_t *__restrict__ slab_dir,
                  const float *__restrict__ slab_scale2,
                  const unsigned long long *__restrict__ slab_extents,
                  unsigned long long hot_base, unsigned long long pool_base,
                  unsigned long long slot_stride, int hot_slots,
                  int local_layer, int owners, const float *__restrict__ x,
                  float *__restrict__ act, float *__restrict__ expert_out,
                  RouteGroupPair *__restrict__ pairs,
                  RouteGroup *__restrict__ groups,
                  uint32_t *__restrict__ status, int hidden, int intermediate,
                  int top_k, int expert_layout, int tokens,
                  uint32_t *__restrict__ route_table) {
    const int i = static_cast<int>(threadIdx.x);
    if (i == 0) {
        status[0] = 0u;
        if (tokens > 1) {
            status[1] = 0u;
        }
    }
    __syncthreads();
    if (tokens == 1) {
        if (i >= top_k) {
            return;
        }
        const uint32_t id = indices[i];
        const int64_t entry = static_cast<int64_t>(local_layer) * owners + id;
        const uint32_t slot = slab_dir[entry];
        const int64_t act_row = static_cast<int64_t>(i) * intermediate;
        const int64_t destination =
            expert_layout != 0 ? static_cast<int64_t>(id) : static_cast<int64_t>(i);
        if (slot == route_no_slot) {
            atomicOr(&status[0], 1u);
            status[1 + i] = route_no_slot;
            pairs[i] = RouteGroupPair{};
            pairs[i].y = act + act_row;
            groups[i] = RouteGroup{};
            groups[i].y = expert_out + destination * hidden;
            return;
        }
        status[1 + i] = slot;
        // The tier's two device regions: `hot_slots` fixed slots in the load
        // arena's hot region, then the fetch pool, each slot `slot_stride` bytes
        // (`multi.ExpertTier.deviceSlot` is the host's spelling of this sum).
        const unsigned long long base =
            slot < static_cast<uint32_t>(hot_slots)
                ? hot_base + static_cast<unsigned long long>(slot) * slot_stride
                : pool_base + static_cast<unsigned long long>(slot - hot_slots) *
                                  slot_stride;
        const unsigned long long *ext = slab_extents +
            static_cast<int64_t>(local_layer) * route_extents;
        const float gate_up_scale = slab_scale2[entry * 2];
        const float down_scale = slab_scale2[entry * 2 + 1];
        pairs[i].w_packed_gate = reinterpret_cast<const uint8_t *>(base + ext[0]);
        pairs[i].w_scales_gate = reinterpret_cast<const uint8_t *>(base + ext[1]);
        pairs[i].w_packed_up = reinterpret_cast<const uint8_t *>(base + ext[4]);
        pairs[i].w_scales_up = reinterpret_cast<const uint8_t *>(base + ext[5]);
        pairs[i].x = x;
        pairs[i].y = act + act_row;
        // Gate and up share one `weight_scale_2` - `shard.metaOf` refuses a slab
        // whose pair stops sharing it, which is what lets the record carry one.
        pairs[i].gate_scale_2 = gate_up_scale;
        pairs[i].up_scale_2 = gate_up_scale;
        groups[i].w_packed = reinterpret_cast<const uint8_t *>(base + ext[8]);
        groups[i].w_scales = reinterpret_cast<const uint8_t *>(base + ext[9]);
        groups[i].x = act + act_row;
        groups[i].y = expert_out + destination * hidden;
        groups[i].scale_2 = down_scale;
        groups[i].pad = 0u;
        return;
    }

    // The verify form: the union of `tokens` rows' top-k, emitted in the
    // host plan's order (expert ascending, token order inside an expert).
    const int pair_count = tokens * top_k;
    const bool active = i < pair_count;
    __shared__ uint32_t s_expert[route_pairs_max];
    __shared__ uint32_t s_slot[route_pairs_max];
    __shared__ uint32_t s_rank[route_pairs_max];
    __shared__ uint32_t s_start[route_pairs_max];
    __shared__ uint32_t s_count[route_pairs_max];
    __shared__ uint8_t s_leader[route_pairs_max];
    if (active) {
        const uint32_t id = indices[i];
        const int64_t entry = static_cast<int64_t>(local_layer) * owners + id;
        const uint32_t slot = slab_dir[entry];
        s_expert[i] = id;
        s_slot[i] = slot;
        if (slot == route_no_slot) {
            atomicOr(&status[0], 1u);
        }
    }
    __syncthreads();

    // The pair's rank in (expert, token, slot) order - `planRoutedPairs`'
    // expert-major counting sort, computed by comparison: at most 144 pairs, so
    // every active thread scans the shared keys once.
    if (active) {
        const uint32_t id = s_expert[i];
        const int token_i = i / top_k;
        const int slot_i = i % top_k;
        int rank = 0;
        for (int j = 0; j < pair_count; ++j) {
            const uint32_t other = s_expert[j];
            const int token_j = j / top_k;
            const int slot_j = j % top_k;
            const bool before =
                other < id ||
                (other == id &&
                 (token_j < token_i ||
                  (token_j == token_i && slot_j < slot_i)));
            rank += before ? 1 : 0;
        }
        s_rank[i] = static_cast<uint32_t>(rank);
    }
    __syncthreads();

    if (active) {
        const uint32_t id = s_expert[i];
        uint32_t start = s_rank[i];
        uint32_t count = 0;
        for (int j = 0; j < pair_count; ++j) {
            if (s_expert[j] != id) {
                continue;
            }
            start = s_rank[j] < start ? s_rank[j] : start;
            count += 1;
        }
        s_start[i] = start;
        s_count[i] = count;
        s_leader[i] = s_rank[i] == start ? 1u : 0u;
        const uint32_t token_i = static_cast<uint32_t>(i / top_k);
        const uint32_t slot_i = static_cast<uint32_t>(i % top_k);
        const uint32_t combine_row = expert_layout != 0 ? id : slot_i;
        route_table[s_rank[i]] = token_i;
        route_table[pair_count + s_rank[i]] =
            combine_row * static_cast<uint32_t>(tokens) + token_i;
        if (s_slot[i] == route_no_slot) {
            // A miss's destination row stays finite: a no-readback step (A2)
            // launches the products before the host sees `status[0]`, and the
            // walk's finiteness guard reads the combine's residual. Zero this
            // pair's row; the retry recomputes it eagerly. Each pair's row is
            // its own, so no two threads write the same destination.
            float *const row =
                expert_out +
                static_cast<int64_t>(
                    route_table[pair_count + s_rank[i]]) *
                    hidden;
            for (int c = 0; c < hidden; ++c) {
                row[c] = 0.0f;
            }
        }
    }
    __syncthreads();

    if (!active || s_leader[i] == 0u) {
        return;
    }
    const uint32_t id = s_expert[i];
    const int gstart = static_cast<int>(s_start[i]);
    const int group_rows = static_cast<int>(s_count[i]);
    uint32_t group = 0;
    uint32_t distinct = 0;
    for (int j = 0; j < pair_count; ++j) {
        if (s_leader[j] == 0u) {
            continue;
        }
        distinct += 1;
        if (s_expert[j] < id) {
            group += 1;
        }
    }
    status[2 + group] = s_slot[i];
    if (group + 1 == distinct) {
        status[1] = distinct;
    }
    RouteGroupPairRows *row_pairs = reinterpret_cast<RouteGroupPairRows *>(pairs);
    RouteGroupRows *row_groups = reinterpret_cast<RouteGroupRows *>(groups);
    if (s_slot[i] == route_no_slot) {
        // No row loop runs on `m == 0`, so nothing reads a pointer the miss
        // left unresolved; the destination rows were zeroed above.
        RouteGroupPairRows inert_pair{};
        inert_pair.m = 0;
        row_pairs[group] = inert_pair;
        RouteGroupRows inert_rows{};
        inert_rows.m = 0;
        inert_rows.pad = 0;
        row_groups[group] = inert_rows;
        return;
    }
    const int64_t entry = static_cast<int64_t>(local_layer) * owners + id;
    const uint32_t slot = s_slot[i];
    const unsigned long long base =
        slot < static_cast<uint32_t>(hot_slots)
            ? hot_base + static_cast<unsigned long long>(slot) * slot_stride
            : pool_base + static_cast<unsigned long long>(slot - hot_slots) *
                              slot_stride;
    const unsigned long long *ext = slab_extents +
        static_cast<int64_t>(local_layer) * route_extents;
    const float gate_up_scale = slab_scale2[entry * 2];
    const float down_scale = slab_scale2[entry * 2 + 1];
    RouteGroupPairRows pair_rows{};
    pair_rows.w_packed_gate = reinterpret_cast<const uint8_t *>(base + ext[0]);
    pair_rows.w_scales_gate = reinterpret_cast<const uint8_t *>(base + ext[1]);
    pair_rows.w_packed_up = reinterpret_cast<const uint8_t *>(base + ext[4]);
    pair_rows.w_scales_up = reinterpret_cast<const uint8_t *>(base + ext[5]);
    pair_rows.x_rows = reinterpret_cast<const int *>(route_table + gstart);
    pair_rows.gate_scale_2 = gate_up_scale;
    pair_rows.up_scale_2 = gate_up_scale;
    pair_rows.act_first = gstart;
    pair_rows.m = group_rows;
    row_pairs[group] = pair_rows;
    RouteGroupRows down_rows{};
    down_rows.w_packed = reinterpret_cast<const uint8_t *>(base + ext[8]);
    down_rows.w_scales = reinterpret_cast<const uint8_t *>(base + ext[9]);
    down_rows.y_rows = reinterpret_cast<const int *>(
        route_table + pair_count + gstart);
    down_rows.scale_2 = down_scale;
    down_rows.x_first = gstart;
    down_rows.m = group_rows;
    down_rows.pad = 0;
    row_groups[group] = down_rows;
}

// ---------------------------------------------------------------------------
// 10. Setup kernels for the exact path: gather + convert + silu-mul.
// ---------------------------------------------------------------------------

// The down projection's placement onto the combine rows.
//
// `moe_grouped_gemm_inplace` writes its rows in **gathered** order - expert
// major, token order inside an expert - because that is the order the fetch
// pipeline reads and the order `moe_silu_quantize` consumes. The combine reads
// `moe_expert_out` by (row, token) instead, so each live gathered row is copied
// to the element row its pair owns. `destination[row]` is that row's
// `CombineLayout.productIndex` divided out by the width; a padding row is
// `row_invalid` and nothing was computed for it, so it is skipped.
extern "C" __global__ void __launch_bounds__(256)
moe_scatter_rows(const float *__restrict__ src,
                 const uint32_t *__restrict__ destination, int rows, int k_cols,
                 float *__restrict__ out) {
    const int64_t count = static_cast<int64_t>(rows) * k_cols;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int row = static_cast<int>(index / k_cols);
        const uint32_t target = destination[row];
        if (target == row_invalid) {
            continue;
        }
        out[static_cast<int64_t>(target) * k_cols + index % k_cols] = src[index];
    }
}

extern "C" __global__ void __launch_bounds__(256)
moe_gather_f32(const __nv_bfloat16 *__restrict__ x,
               const uint32_t *__restrict__ row_index, int rows_padded,
               int k_cols, float *__restrict__ out) {
    const int64_t count = static_cast<int64_t>(rows_padded) * k_cols;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int row = static_cast<int>(index / k_cols);
        const int column = static_cast<int>(index % k_cols);
        const uint32_t token = row_index[row];
        out[index] = token == row_invalid
                         ? 0.f
                         : bf16_to_f32(x[static_cast<int64_t>(token) * k_cols + column]);
    }
}

extern "C" __global__ void __launch_bounds__(256)
moe_convert_f32(const __nv_bfloat16 *__restrict__ x, int count,
                float *__restrict__ out) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        out[index] = bf16_to_f32(x[index]);
    }
}

// The row-strided widening: `rows` bf16 rows of `count` elements, read from a
// `x_row_stride`-wide source at column `x_first` and written to an
// `out_row_stride`-wide one `out_first` elements in. One launch replaces the
// per-token `moe_convert_f32` at a caller whose rows are slices of a wider
// accumulator (the GDN block's b/a gates and its output projection); each element
// is the same single widen. `x_first` is the second gate of a concatenated pair -
// one `in_proj_a`/`in_proj_b` product whose two halves the block reads back into
// two buffers.
extern "C" __global__ void __launch_bounds__(256)
moe_convert_f32_rows(const __nv_bfloat16 *__restrict__ x, int count, int rows,
                     int x_row_stride, int x_first, float *__restrict__ out,
                     int out_row_stride, int out_first) {
    const int64_t total = static_cast<int64_t>(rows) * count;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int row = static_cast<int>(index / count);
        const int column = static_cast<int>(index % count);
        out[static_cast<int64_t>(row) * out_row_stride + out_first + column] =
            bf16_to_f32(x[static_cast<int64_t>(row) * x_row_stride + x_first + column]);
    }
}

extern "C" __global__ void __launch_bounds__(256)
moe_silu_mul(const float *__restrict__ gate_up, int rows, int intermediate,
             float *__restrict__ act) {
    const int64_t count = static_cast<int64_t>(rows) * intermediate;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int row = static_cast<int>(index / intermediate);
        const int column = static_cast<int>(index % intermediate);
        const int64_t base = static_cast<int64_t>(row) * 2 * intermediate + column;
        act[index] = silu(gate_up[base]) * gate_up[base + intermediate];
    }
}

// The tensor-core path's activation operand: silu(gate)*up split into a high
// and a low bf16 term. `high + low` reproduces the f32 value to 2^-18 relative,
// and `moe_shared_gemm_bf16_split` accumulates both products into one f32
// accumulator, so the down projection's operand carries sixteen mantissa bits
// instead of the eight a single bf16 rounding would leave.
extern "C" __global__ void __launch_bounds__(256)
moe_silu_split_bf16(const float *__restrict__ gate_up, int rows,
                    int intermediate, __nv_bfloat16 *__restrict__ high,
                    __nv_bfloat16 *__restrict__ low) {
    const int64_t count = static_cast<int64_t>(rows) * intermediate;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int row = static_cast<int>(index / intermediate);
        const int column = static_cast<int>(index % intermediate);
        const int64_t base = static_cast<int64_t>(row) * 2 * intermediate + column;
        const float value = silu(gate_up[base]) * gate_up[base + intermediate];
        const __nv_bfloat16 upper = __float2bfloat16(value);
        high[index] = upper;
        low[index] = __float2bfloat16(value - __bfloat162float(upper));
    }
}

// ---------------------------------------------------------------------------
// 11. The grouped prefill expert kernel: dequantise the packed slab into
// shared memory as bf16, then HMMA over the chunk's gathered rows (I-123).
//
// The route this replaces (`moe_grouped_gemm_inplace`) runs `OMMA.SF`, which
// needs 4-bit operands on **both** sides: the activation is quantised to FP4 as
// well as the weight, and that W4A4 trade is refused (I-119: prefix KL 9.0522e-3
// -> 8.8996e-2). A 4-bit weight beside a bf16 activation has no block-scaled MMA
// on this ISA, so the weight is materialised instead: the checkpoint's packed
// bytes are copied **in place** into shared memory and expanded to bf16 there,
// where one e2m1 nibble times one ue4m3 scale needs six mantissa bits and bf16's
// eight hold it exactly. Nothing is rewritten on the device and no staging tensor
// is allocated, so the route costs **zero VRAM** and its product is the same
// numbers the FFMA GEMV forms, rounded once to bf16.
//
// The dequantisation rate is the whole question for this route, so the schedule
// is chosen around it: a weight element dequantised once is amortised by the
// **rows of the block** (32), and the 64-column strip is what one block's shared
// memory can hold at two stages. `dq_n_block` is 128 columns, so a row tile's
// weight strip is fetched 5 times for a 640-column projection rather than once
// per 64-column MMA tile - and the block's `dq_cols_per_warp` strip is what two
// warps share.
//
// **The bound this tile actually ran into is occupancy, not the expansion.**
// The block is 128 threads, so with one resident block an SM has four warps of
// its 48 and every dependency stall inside the expansion, the fragment build and
// the `cp.async` wait is exposed on the warp that issued it; the shipped strip
// was 63,552 B, which is 1.6 blocks, so shared memory pinned it to one. Swapping
// the expansion's four-instruction-per-nibble-pair table for the ISA's
// `F2FP.BF16.E2M1` and dropping the expanded tile to one stage (nothing to
// overlap: barriers fence it twice) takes the block to 45,056 B, two resident
// blocks and 28.0 TFLOP/s - 85 % of this box's measured 32.9 TFLOP/s bf16 peak,
// against 16.0 TFLOP/s before, byte for byte the same products.
// ---------------------------------------------------------------------------

// One block: 32 gathered rows (two MMA row tiles) x 128 output columns.
constexpr int dq_n_block = 128;
constexpr int dq_rows = 2 * omma_m;
constexpr int dq_threads = 128;
constexpr int dq_warps = dq_threads / warp_size;
constexpr int dq_warps_per_row_tile = 2;
constexpr int dq_cols_per_warp = dq_n_block / dq_warps_per_row_tile;
constexpr int dq_n_tiles = dq_cols_per_warp / hmma_n;
// One stage is one 64-deep contraction: four ue4m3 scale bytes per column,
// 16 B-aligned packed rows and 8 B-aligned shared reads.
constexpr int dq_k_stage = omma_k;
constexpr int dq_k_steps = dq_k_stage / hmma_k;
constexpr int dq_row_elements = dq_k_stage + 8;
// 4-float (16 B) apart: a 16 B cp.async into this tile needs the row
// base itself 16-byte aligned, so the stride is a multiple of four floats.
constexpr int dq_a_row_elements = dq_k_stage + 4;
constexpr int dq_stages = 2;
constexpr int dq_scale_blocks = dq_k_stage / nvfp4_block_k;
constexpr int dq_a_chunks = dq_rows * (dq_k_stage * 4 / 16);

static_assert(dq_threads == dq_warps * warp_size, "one warp per (row, column) pair");
static_assert(dq_n_block == dq_warps_per_row_tile * dq_cols_per_warp);
static_assert(dq_cols_per_warp % hmma_n == 0, "a warp's columns are whole MMA tiles");
static_assert(dq_row_elements % 8 == 0, "16 B alignment of a bf16 weight row");
static_assert(dq_k_stage == dq_k_steps * hmma_k);
static_assert(dq_scale_blocks == 4, "one ue4m3 scale word per column per stage");
static_assert(dq_a_chunks == 4 * dq_threads, "four 16 B activation chunks per thread");
static_assert(dq_rows == inplace_m_tiles * omma_m,
              "the block's rows are the in-place grouped GEMM's two MMA row tiles");

// The **fused gate/up block** (I-153): the same 32 rows, the same two row tiles,
// the same 45,056 B of shared and therefore the same two resident blocks, but
// **half the output columns of two projections** instead of one projection's
// whole strip. Gate's 64 columns take the first half of the expanded tile and
// up's take the second, so the activation tile - the operand both projections
// read and the one thing the unfused pair cannot share - is staged **once**.
//
// A thread stages one column of one projection: threads 0..63 the gate's, the
// rest the up's. That keeps the packed staging, the activation staging and the
// number of blocks in flight identical to the unfused kernel's, and it keeps the
// accumulator count at 32 floats a thread (two projections x four n tiles) as
// the unfused warp had for eight.
constexpr int dq_pair_columns = dq_n_block / 2;
constexpr int dq_pair_cols_per_warp = dq_pair_columns / dq_warps_per_row_tile;
constexpr int dq_pair_n_tiles = dq_pair_cols_per_warp / hmma_n;

static_assert(dq_pair_columns * 2 == dq_n_block,
              "the pair's columns fill the unfused block's expanded tile");
static_assert(dq_pair_columns == dq_threads / 2,
              "one thread per (projection, column) of the pair's block");
static_assert(dq_pair_cols_per_warp % hmma_n == 0,
              "a warp's columns are whole MMA tiles");
static_assert(2 * dq_pair_n_tiles * 4 == dq_n_tiles * 4,
              "the fused block holds exactly the unfused block's accumulators");

// Two adjacent bf16 (k, k+1) of an f32 activation row, rounded once.
__device__ __forceinline__ uint32_t dq_f32_pair(const float *row, int k) {
    const float2 pair = *reinterpret_cast<const float2 *>(row + k);
    const __nv_bfloat162 value = __floats2bfloat162_rn(pair.x, pair.y);
    return *reinterpret_cast<const uint32_t *>(&value);
}

// Two nibbles of one byte of the packed stream as one bf16 pair, scaled.
//
// **The e2m1 grid is the ISA's, not a table.** `cvt.rn.bf16x2.e2m1x2`
// (`F2FP.BF16.E2M1`) converts a byte's two nibbles to bf16x2 in one
// instruction and `mul.bf16x2` (`HMUL2.BF16_V2`) applies the scale in one more;
// the 16-entry shared magnitude table this replaces cost four instructions per
// nibble pair (two shared reads, two multiplies, one pack) and 166 instructions
// a stage, which was 29 % of the tile. Both instructions are **exact** here, so
// the tile they produce is byte-identical to the table's: an e2m1 magnitude
// times a ue4m3 scale is four significant bits against bf16's eight, and the
// f32 scale `e4m3_decode` returns is itself exact in bf16 (three mantissa bits
// against eight), so neither rounding moves a bit.
// `tools/bench/moe_dequant_tile.cu` compares the two word for word over a real
// entry's 3,440,640 outputs, which is what licenses this without a quality arm.
__device__ __forceinline__ uint32_t dq_e2m1_pair(uint32_t byte,
                                                 uint32_t scale_pair) {
    uint32_t pair;
    asm("{ .reg .b8 low, spare;\n"
        "  mov.b16 {low, spare}, %1;\n"
        "  cvt.rn.bf16x2.e2m1x2 %0, low;\n"
        "}" : "=r"(pair) : "h"(static_cast<uint16_t>(byte)));
    uint32_t scaled;
    asm("mul.bf16x2 %0, %1, %2;" : "=r"(scaled) : "r"(pair),
        "r"(scale_pair));
    return scaled;
}

// One ue4m3 block scale as a bf16x2 broadcast, for `dq_e2m1_pair`.
__device__ __forceinline__ uint32_t dq_scale_pair(uint32_t scale_byte) {
    const __nv_bfloat16 scale = __float2bfloat16(e4m3_decode(scale_byte & 0xffu));
    const uint32_t bits = __bfloat16_as_ushort(scale);
    return bits | (bits << 16);
}

// Four bf16 pair words straight into shared memory. The explicit store keeps
// the dequantised words in registers: a `uint4` store of a value built here
// otherwise goes through a local-memory staging slot.
__device__ __forceinline__ void dq_store_u32x4(__nv_bfloat16 *destination,
                                               uint32_t w0, uint32_t w1,
                                               uint32_t w2, uint32_t w3) {
    const uint32_t address =
        static_cast<uint32_t>(__cvta_generic_to_shared(destination));
    asm volatile(
        "st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(address), "r"(w0),
        "r"(w1), "r"(w2), "r"(w3));
}

// One column's 64 weights: 32 packed bytes and four ue4m3 scale bytes, expanded
// to 64 bf16 in the shared tile. The nibble at byte `b`, bits 0..3 is k = 2b and
// the high nibble k = 2b + 1, which is `pack_nvfp4.zig`'s packing order. One
// scale block is 16 weights: two packed words, eight bf16 pairs, 32 B - two
// 16 B stores.
__device__ __forceinline__ void dq_expand_column(const uint4 *packed,
                                                uint32_t scale_word,
                                                __nv_bfloat16 *destination) {
    const uint32_t *words = reinterpret_cast<const uint32_t *>(packed);
#pragma unroll
    for (int block = 0; block < dq_scale_blocks; ++block) {
        const uint32_t scale_pair =
            dq_scale_pair((scale_word >> (8 * block)) & 0xffu);
#pragma unroll
        for (int word = 0; word < 2; ++word) {
            const uint32_t nibbles = words[2 * block + word];
            dq_store_u32x4(destination + (2 * block + word) * 8,
                           dq_e2m1_pair(nibbles & 0xffu, scale_pair),
                           dq_e2m1_pair((nibbles >> 8) & 0xffu, scale_pair),
                           dq_e2m1_pair((nibbles >> 16) & 0xffu, scale_pair),
                           dq_e2m1_pair(nibbles >> 24, scale_pair));
        }
    }
}

// The block's shared memory: **one** expanded bf16 weight stage and two of the
// things the `cp.async` pipeline actually overlaps (a stage of packed bytes is
// 16x smaller than the tile it expands to, so copying one and expanding it is
// the whole pipeline).
//
// A second expanded stage buys nothing: the expansion is fenced by a barrier on
// both sides (the MMA of stage `s` must finish before `s + 1` overwrites the
// tile), so the two never overlapped - and the 18,432 B it cost is what pinned
// the block to **one per SM**. At 45,056 B the SM (102,400 B of shared, opt-in)
// holds two blocks, i.e. eight warps of its 48 instead of four, and a block of
// four warps puts exactly one warp on each scheduler with nothing behind it to
// cover a stall. Measured on this box at the checkpoint's shape
// (`tools/bench/moe_dequant_tile.cu`): 0.824 -> 0.566 ms a schedule entry,
// 16.0 -> 23.3 TFLOP/s, byte-identical output.
struct DqShared {
    __nv_bfloat16 b_tile[dq_n_block * dq_row_elements];
    uint4 b_packed[dq_stages][dq_n_block * 2];
    uint32_t b_scale[dq_stages][dq_n_block];
    float a_tile[dq_stages][dq_rows * dq_a_row_elements];
};

// The byte count `moe.zig` passes as dynamic shared memory. The two are written
// out arithmetically on the Zig side, so the sum is spelled here as well and
// checked against the layout: a struct that grew a member must fail the build
// rather than silently overrun the allocation.
constexpr int dq_stage_bytes = dq_n_block * 2 * 16 + dq_n_block * 4 +
                              dq_rows * dq_a_row_elements * 4;
constexpr int dq_shared_bytes =
    dq_n_block * dq_row_elements * 2 + dq_stages * dq_stage_bytes;
static_assert(sizeof(DqShared) == dq_shared_bytes,
              "the shared layout is one expanded stage and two pipeline"
              " stages of the packed bytes and the activation tile");
static_assert(2 * dq_shared_bytes <= 100 * 1024,
              "the block's shared tile must fit twice into the SM's carve, or"
              " the block loses its second resident and half its warps");

extern "C" __global__ void __launch_bounds__(dq_threads)
moe_grouped_dequant_hmma(const float *__restrict__ x,
                         const uint32_t *__restrict__ row_index,
                         const int64_t *__restrict__ expert_weight,
                         const int64_t *__restrict__ expert_scale,
                         const float *__restrict__ expert_scale2,
                         const int *__restrict__ tile_expert,
                         const int *__restrict__ tile_row_base,
                         const int *__restrict__ tile_rows_live,
                         const uint32_t *__restrict__ destination,
                         float *__restrict__ c, int n_cols, int k_cols,
                         int c_row_stride, int c_first) {
    extern __shared__ __align__(16) char dq_smem[];
    DqShared &smem = *reinterpret_cast<DqShared *>(dq_smem);

    const int thread = threadIdx.x;
    const int lane = thread % warp_size;
    const int warp = thread / warp_size;
    const int expert = tile_expert[blockIdx.y];
    if (expert < 0) {
        return;
    }
    const int rows_live = tile_rows_live[blockIdx.y];
    const int row_base = tile_row_base[blockIdx.y];
    const int n_first = blockIdx.x * dq_n_block;
    const int k_stages = k_cols / dq_k_stage;

    const char *weight_base = reinterpret_cast<const char *>(
        static_cast<uintptr_t>(expert_weight[expert]));
    const char *scale_base = reinterpret_cast<const char *>(
        static_cast<uintptr_t>(expert_scale[expert]));
    const float scale2 = expert_scale2[expert];
    const int64_t packed_row_bytes = k_cols / 2;
    const int64_t scale_row_bytes = k_cols / nvfp4_block_k;
    // This thread's column, and the eight 16 B activation chunks the block
    // copies per stage (four per thread over 32 rows).
    const int64_t weight_column = n_first + thread;
    const int a_row_stride = dq_a_row_elements;

    // One stage's copies: this thread's 32 packed bytes and four scale bytes,
    // then its four activation chunks.
    auto prefetch = [&](int stage) {
        const int slot = stage % dq_stages;
        const int64_t k_byte = static_cast<int64_t>(stage) * (dq_k_stage / 2);
        const int64_t source = weight_column * packed_row_bytes + k_byte;
        uint4 *packed = &smem.b_packed[slot][thread * 2];
        cp_async16(packed, weight_base + source);
        cp_async16(packed + 1, weight_base + source + 16);
        cp_async4(&smem.b_scale[slot][thread],
                  scale_base + weight_column * scale_row_bytes +
                      static_cast<int64_t>(stage) * dq_scale_blocks);
        const int64_t column_base = static_cast<int64_t>(stage) * dq_k_stage;
#pragma unroll
        for (int index = 0; index < 4; ++index) {
            const int chunk = thread + index * dq_threads;
            const int row = chunk / 16;
            const int element = (chunk % 16) * 4;
            const uint32_t gathered = static_cast<uint32_t>(row_base + row);
            const uint32_t token =
                row_index == nullptr ? gathered : row_index[gathered];
            const bool live = row < rows_live && token != row_invalid;
            cp_async16_pred(&smem.a_tile[slot][row * a_row_stride + element],
                            x + static_cast<int64_t>(token) * k_cols +
                                column_base + element,
                            live);
        }
    };

    float acc[dq_n_tiles][4];
#pragma unroll
    for (int n_tile = 0; n_tile < dq_n_tiles; ++n_tile) {
#pragma unroll
        for (int value = 0; value < 4; ++value) {
            acc[n_tile][value] = 0.f;
        }
    }

    if (k_stages > 0) {
        prefetch(0);
    }
    cp_async_commit();
    if (k_stages > 1) {
        prefetch(1);
    }
    cp_async_commit();

    const int row_tile = warp / dq_warps_per_row_tile;
    const int column_half = warp % dq_warps_per_row_tile;
    const int row_low = row_tile * hmma_m + lane / 4;
    const int row_high = row_low + hmma_m / 2;
    const int column_quad = 2 * (lane % 4);
    const int warp_column = column_half * dq_cols_per_warp;

    for (int stage = 0; stage < k_stages; ++stage) {
        const int slot = stage % dq_stages;
        // One group in flight is the next stage's copies; this one is complete.
        cp_async_wait<1>();
        __syncthreads();
        // Barrier above: every warp is past the previous stage's MMA, so the one
        // expanded tile is free for this stage's bytes.
        dq_expand_column(&smem.b_packed[slot][thread * 2],
                         smem.b_scale[slot][thread],
                         smem.b_tile + thread * dq_row_elements);
        __syncthreads();

        const __nv_bfloat16 *b_tile = &smem.b_tile[0];
        const float *a_tile = &smem.a_tile[slot][0];
        const float *a_low = a_tile + row_low * a_row_stride;
        const float *a_high = a_tile + row_high * a_row_stride;
#pragma unroll
        for (int step = 0; step < dq_k_steps; ++step) {
            const int k_low = step * hmma_k + column_quad;
            const uint32_t a_words[4] = {
                dq_f32_pair(a_low, k_low),
                dq_f32_pair(a_high, k_low),
                dq_f32_pair(a_low, k_low + 8),
                dq_f32_pair(a_high, k_low + 8),
            };
#pragma unroll
            for (int n_tile = 0; n_tile < dq_n_tiles; ++n_tile) {
                const __nv_bfloat16 *b_row =
                    b_tile + (warp_column + n_tile * hmma_n + lane / 4) *
                                 dq_row_elements;
                hmma_bf16(acc[n_tile], a_words, bf16_pair(b_row, k_low),
                          bf16_pair(b_row, k_low + 8));
            }
        }
        // **After** the MMA, never before: a stage's packed bytes and activation
        // tile are reused by the copy two stages later, and every warp reads the
        // whole activation tile, so issuing that copy earlier overwrote bytes
        // this stage was still multiplying (the first build of this kernel did
        // exactly that and read ~1.0 relative against its own oracle). The copy
        // still has a whole stage - the next dequantisation and MMA - to land.
        __syncthreads();
        if (stage + 2 < k_stages) {
            prefetch(stage + 2);
        }
        // Unconditional, so the wait above always refers to the same offset in
        // the tail where nothing is prefetched.
        cp_async_commit();
    }

    // Epilogue: the per-tensor weight scale, the caller's row stride and column
    // offset (the routed gate/up pair writes both halves of one `[gate | up]`
    // row), and the gathered rows this block's tiles own.
    //
    // `destination` is the product's row map, or null when the gathered row is
    // the output row: the down stage's rows go to the combine rows the route
    // gave them, which is what `moe_scatter_rows` used to do in a second launch.
    // Writing the value straight there is the same bytes at the same address -
    // the scatter is a pure move - and a row the route marked `row_invalid` is
    // dropped exactly as the scatter dropped it.
    const int row_low_gathered = row_base + row_low;
    const int row_high_gathered = row_base + row_high;
    const uint32_t row_low_target =
        row_low < rows_live
            ? (destination == nullptr
                   ? static_cast<uint32_t>(row_low_gathered)
                   : destination[row_low_gathered])
            : row_invalid;
    const uint32_t row_high_target =
        row_high < rows_live
            ? (destination == nullptr
                   ? static_cast<uint32_t>(row_high_gathered)
                   : destination[row_high_gathered])
            : row_invalid;
    const int column = n_first + warp_column + column_quad;
#pragma unroll
    for (int n_tile = 0; n_tile < dq_n_tiles; ++n_tile) {
        const int n = column + n_tile * hmma_n;
        if (row_low_target != row_invalid) {
            float *out = c + static_cast<int64_t>(row_low_target) * c_row_stride +
                         c_first + n;
            out[0] = acc[n_tile][0] * scale2;
            out[1] = acc[n_tile][1] * scale2;
        }
        if (row_high_target != row_invalid) {
            float *out = c + static_cast<int64_t>(row_high_target) * c_row_stride +
                         c_first + n;
            out[0] = acc[n_tile][2] * scale2;
            out[1] = acc[n_tile][3] * scale2;
        }
    }
}

// The routed gate and up projections and their `silu(gate) * up`, in **one**
// launch per (expert batch, gather tile) instead of three (I-153).
//
// The two projections read the same activation rows and nothing else is shared,
// so the fused block halves its column strip and computes both halves against
// one staged activation tile: 64 columns of gate in the first half of the
// expanded bf16 tile, 64 columns of up in the second, one `cp.async` pipeline
// for both. The L2 traffic the pair used to duplicate is the activation tile -
// 32 rows x 2,560 f32 = 327,680 B **per block**, once for gate and again for
// up - and it is now read once.
//
// **The arithmetic is the unfused three launches' arithmetic, not an
// approximation of it.** A weight element is dequantised by the same
// `dq_expand_column`, each product is accumulated by the same `hmma_bf16` over
// the same k order, and the epilogue applies the two per-tensor scales and
// `silu` to the same f32 values `moe_silu_mul` would have read back. The gate's
// and up's accumulator chains are independent, so neither sees a different
// summation order from the launch it replaces.
//
// `act` is the `silu * up` operand of the down stage, `c_row_stride` its row
// stride (`moe_intermediate_size`, gathered row order).
extern "C" __global__ void __launch_bounds__(dq_threads)
moe_grouped_dequant_hmma_pair(const float *__restrict__ x,
                              const uint32_t *__restrict__ row_index,
                              const int64_t *__restrict__ gate_weight,
                              const int64_t *__restrict__ gate_scale,
                              const float *__restrict__ gate_scale2,
                              const int64_t *__restrict__ up_weight,
                              const int64_t *__restrict__ up_scale,
                              const float *__restrict__ up_scale2,
                              const int *__restrict__ tile_expert,
                              const int *__restrict__ tile_row_base,
                              const int *__restrict__ tile_rows_live,
                              float *__restrict__ act, int n_cols, int k_cols,
                              int c_row_stride) {
    extern __shared__ __align__(16) char dq_smem[];
    DqShared &smem = *reinterpret_cast<DqShared *>(dq_smem);

    const int thread = threadIdx.x;
    const int lane = thread % warp_size;
    const int warp = thread / warp_size;
    const int expert = tile_expert[blockIdx.y];
    if (expert < 0) {
        return;
    }
    const int rows_live = tile_rows_live[blockIdx.y];
    const int row_base = tile_row_base[blockIdx.y];
    const int n_first = blockIdx.x * dq_pair_columns;
    const int k_stages = k_cols / dq_k_stage;

    // This thread's (projection, column): threads 0..63 stage the gate's
    // columns, the rest the up's, into the same 128-column staging the unfused
    // kernel uses for one projection. Both `n_first` and the column index are
    // the same for the two projections - they are both `[intermediate][hidden]`
    // matrices over the same expert - so one index serves both.
    const bool is_up = thread >= dq_pair_columns;
    const int64_t weight_column =
        n_first + (is_up ? thread - dq_pair_columns : thread);
    const char *weight_base = reinterpret_cast<const char *>(static_cast<uintptr_t>(
        is_up ? up_weight[expert] : gate_weight[expert]));
    const char *scale_base = reinterpret_cast<const char *>(static_cast<uintptr_t>(
        is_up ? up_scale[expert] : gate_scale[expert]));
    const int64_t packed_row_bytes = k_cols / 2;
    const int64_t scale_row_bytes = k_cols / nvfp4_block_k;
    const int a_row_stride = dq_a_row_elements;

    // One stage's copies, exactly the unfused kernel's: this thread's 32 packed
    // bytes, four scale bytes and four activation chunks.
    auto prefetch = [&](int stage) {
        const int slot = stage % dq_stages;
        const int64_t k_byte = static_cast<int64_t>(stage) * (dq_k_stage / 2);
        const int64_t source = weight_column * packed_row_bytes + k_byte;
        uint4 *packed = &smem.b_packed[slot][thread * 2];
        cp_async16(packed, weight_base + source);
        cp_async16(packed + 1, weight_base + source + 16);
        cp_async4(&smem.b_scale[slot][thread],
                  scale_base + weight_column * scale_row_bytes +
                      static_cast<int64_t>(stage) * dq_scale_blocks);
        const int64_t column_base = static_cast<int64_t>(stage) * dq_k_stage;
#pragma unroll
        for (int index = 0; index < 4; ++index) {
            const int chunk = thread + index * dq_threads;
            const int row = chunk / 16;
            const int element = (chunk % 16) * 4;
            const uint32_t gathered = static_cast<uint32_t>(row_base + row);
            const uint32_t token =
                row_index == nullptr ? gathered : row_index[gathered];
            const bool live = row < rows_live && token != row_invalid;
            cp_async16_pred(&smem.a_tile[slot][row * a_row_stride + element],
                            x + static_cast<int64_t>(token) * k_cols +
                                column_base + element,
                            live);
        }
    };

    float acc_gate[dq_pair_n_tiles][4];
    float acc_up[dq_pair_n_tiles][4];
#pragma unroll
    for (int n_tile = 0; n_tile < dq_pair_n_tiles; ++n_tile) {
#pragma unroll
        for (int value = 0; value < 4; ++value) {
            acc_gate[n_tile][value] = 0.f;
            acc_up[n_tile][value] = 0.f;
        }
    }

    if (k_stages > 0) {
        prefetch(0);
    }
    cp_async_commit();
    if (k_stages > 1) {
        prefetch(1);
    }
    cp_async_commit();

    const int row_tile = warp / dq_warps_per_row_tile;
    const int column_half = warp % dq_warps_per_row_tile;
    const int row_low = row_tile * hmma_m + lane / 4;
    const int row_high = row_low + hmma_m / 2;
    const int column_quad = 2 * (lane % 4);
    const int warp_column = column_half * dq_pair_cols_per_warp;

    for (int stage = 0; stage < k_stages; ++stage) {
        const int slot = stage % dq_stages;
        cp_async_wait<1>();
        __syncthreads();
        // Both projections expand in the same step: thread `t` owns one column of
        // one of them, so the tile is whole - gate in columns 0..63, up in
        // 64..127 - after this one barrier.
        dq_expand_column(&smem.b_packed[slot][thread * 2],
                         smem.b_scale[slot][thread],
                         smem.b_tile + thread * dq_row_elements);
        __syncthreads();

        const __nv_bfloat16 *b_tile = &smem.b_tile[0];
        const float *a_tile = &smem.a_tile[slot][0];
        const float *a_low = a_tile + row_low * a_row_stride;
        const float *a_high = a_tile + row_high * a_row_stride;
#pragma unroll
        for (int step = 0; step < dq_k_steps; ++step) {
            const int k_low = step * hmma_k + column_quad;
            const uint32_t a_words[4] = {
                dq_f32_pair(a_low, k_low),
                dq_f32_pair(a_high, k_low),
                dq_f32_pair(a_low, k_low + 8),
                dq_f32_pair(a_high, k_low + 8),
            };
#pragma unroll
            for (int n_tile = 0; n_tile < dq_pair_n_tiles; ++n_tile) {
                const int column = warp_column + n_tile * hmma_n + lane / 4;
                const __nv_bfloat16 *gate_row =
                    b_tile + column * dq_row_elements;
                const __nv_bfloat16 *up_row =
                    b_tile + (dq_pair_columns + column) * dq_row_elements;
                hmma_bf16(acc_gate[n_tile], a_words, bf16_pair(gate_row, k_low),
                          bf16_pair(gate_row, k_low + 8));
                hmma_bf16(acc_up[n_tile], a_words, bf16_pair(up_row, k_low),
                          bf16_pair(up_row, k_low + 8));
            }
        }
        __syncthreads();
        if (stage + 2 < k_stages) {
            prefetch(stage + 2);
        }
        cp_async_commit();
    }

    // Epilogue: the two per-tensor weight scales, then `silu(gate) * up` on the
    // same f32 values `moe_silu_mul` reads back from the `[gate | up]` row - the
    // product `moe_silu_mul` forms, written straight into `act` instead of a
    // 2x-wide intermediate and a second pass.
    const float gate2 = gate_scale2[expert];
    const float up2 = up_scale2[expert];
    const int row_low_gathered = row_base + row_low;
    const int row_high_gathered = row_base + row_high;
    const int column = n_first + warp_column + column_quad;
#pragma unroll
    for (int n_tile = 0; n_tile < dq_pair_n_tiles; ++n_tile) {
        const int n = column + n_tile * hmma_n;
        if (row_low < rows_live) {
            float *out = act +
                static_cast<int64_t>(row_low_gathered) * c_row_stride + n;
            out[0] = silu(acc_gate[n_tile][0] * gate2) * (acc_up[n_tile][0] * up2);
            out[1] = silu(acc_gate[n_tile][1] * gate2) * (acc_up[n_tile][1] * up2);
        }
        if (row_high < rows_live) {
            float *out = act +
                static_cast<int64_t>(row_high_gathered) * c_row_stride + n;
            out[0] = silu(acc_gate[n_tile][2] * gate2) * (acc_up[n_tile][2] * up2);
            out[1] = silu(acc_gate[n_tile][3] * gate2) * (acc_up[n_tile][3] * up2);
        }
    }
}

} // namespace
