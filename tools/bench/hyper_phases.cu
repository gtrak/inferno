// Where `ew_hyper_mma_bf16`'s 8.673 ms at a 4,096-token launch goes, by
// ablation: each arm compiles one term out of the shipped block and the cost of
// that term is `base - arm`.
//
// Every ablated arm computes a **wrong answer on purpose**. This is an
// instrument, not a candidate kernel: the only arm whose bytes are checked
// against the shipped kernel is `base`, and it is checked because the arithmetic
// of the whole method rests on it being the same block.
//
// Why ablation and not a counter: `ERR_NVGPUCTRPERM` - a lane cannot read GPU
// performance counters on this box (`compute-gap.md`, instrument note). An
// isolated shape bench plus a floor is the substitute, and it is what priced the
// GDN recurrence (`tools/bench/gdn_prefill_shape.cu`).
//
// Build:
//   nvcc -gencode arch=compute_120a,code=sm_120a -O3 -D__CUDA_ARCH_SPECIFIC__ \
//        -Xptxas -v -o hyper_phases hyper_phases.cu
// Run:
//   tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0 hyper_phases [iterations]

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../../core/src/kernels/elementwise.cu"

namespace {

constexpr int kHidden = 2560;
constexpr int kStreams = 4;
constexpr int kLowrank = 320;
#ifndef BENCH_TOKENS
#define BENCH_TOKENS 4096
#endif
constexpr int kTokens = BENCH_TOKENS;
constexpr int kHyper = kStreams * kHidden;
constexpr float kEps = 1e-6f;

// FLOP one launch of the shipped block performs, counting the `hi`/`lo` split the
// tensor-core form needs: two MMAs per product pair on both mix matrices.
constexpr double kMmaFlops =
    2.0 * 2.0 * (static_cast<double>(kLowrank) * kHyper * kTokens +
                 static_cast<double>(kHyper) * kLowrank * kTokens);

float *g_input = nullptr;
__nv_bfloat16 *g_norm = nullptr;
__nv_bfloat16 *g_down = nullptr;
__nv_bfloat16 *g_up = nullptr;
__nv_bfloat16 *g_inject = nullptr;
float *g_mixed_ref = nullptr;
float *g_mixed_out = nullptr;
float *g_inject_ref = nullptr;
float *g_inject_out = nullptr;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "hyper-phases: line %d %s: %s\n", line, what,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}

#define CHECK(call) check((call), #call, __LINE__)

uint32_t next(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

float uniform(uint32_t *state) {
    return static_cast<float>(next(state) & 0x00ffffffu) /
               static_cast<float>(0x00800000u) -
           1.0f;
}

// The ablations. Each is one term of the block; `kNone` is the shipped body.
enum : int {
    kNone = 0,
    kNoMma = 1 << 0,          // no `mma.sync`; operands still consumed
    kNoAStage = 1 << 1,       // the activation staging's global reads
    kNoWeightFetch = 1 << 2,  // the weight slab's global prefetch
    kNoEpilogue = 1 << 3,     // `up`'s mean over streams and its write
    kNoInject = 1 << 4,       // the injection phase, whole
    kNoNorm = 1 << 5,         // the per-(token, stream) scale pass
    kOneSync = 1 << 6,        // the barrier between the slab store and the MMA
    kNoStore = 1 << 7,        // the slab's shared-memory store
    kNoPair = 1 << 8,         // the B fragment's shared-memory reads
    kSmallWeightFetch = 1 << 9,   // the prefetch's addresses, not its count
    kNoEpilogueLoad = 1 << 10,    // the epilogue's global reads
    kNoEpilogueStore = 1 << 11,   // the epilogue's `mixed` writes
    kNoEpilogueSigmoid = 1 << 12, // the epilogue's sigmoid
    kEpilogueF2 = 1 << 13,        // POSITIVE: the epilogue as 8 B accesses
    kNoActPrefetch = 1 << 14,     // the pre-change scalar activation staging
};

// Every arm keeps the shipped `ew_sigmoid`. The three arms below that read
// shared memory no warp wrote to are made **finite** instead of tolerance-
// checked: `b_tile` is zeroed once at block entry and the fake B words of the
// `kNoPair` arm are bf16 `1.0f`, so a racing arm produces a wrong answer rather
// than a NaN. `ew_sigmoid` asserts, and a NaN would abort the harness before it
// printed (§ the run that did).
__host__ __device__ constexpr bool races(int abl) {
    return (abl & (kOneSync | kNoStore | kNoPair)) != 0;
}

constexpr uint32_t kFakePair = 0x3F803F80u;

template <int ABL>
__device__ __forceinline__ float ep_sigmoid(float value) {
    if constexpr ((ABL & kNoEpilogueSigmoid) != 0) {
        return value;
    } else {
        return ew_sigmoid(value);
    }
}

// One `mma.sync.m16n8k16` replaced by an FMUL the compiler cannot fold away: the
// four A words and the two B words are all consumed, so removing the MMA does
// not remove the loads that feed it. Two ALU instructions against an
// instruction worth 4,096 FLOP is not a term of its own.
__device__ __forceinline__ void hm_mma_off(float d[4], const uint32_t a[4],
                                           uint32_t b0, uint32_t b1) {
    const uint32_t mixed = (a[0] ^ a[1]) + (a[2] ^ a[3]) + (b0 ^ b1);
    d[0] += __int_as_float(mixed);
}

// The activation staging as it shipped before this lane's change: one inline
// block, global reads inside the barrier, no prefetch. Kept here so the arm that
// measures the prefetch is a single variable against today's block, and so the
// `kNoAStage` ablation still removes exactly the same reads.
__device__ __forceinline__ void scalar_stage_a(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const float *__restrict__ scales, __nv_bfloat16 *a_hi,
    __nv_bfloat16 *a_lo, int base, int live, int hyper, int hidden, int kc,
    int streams) {
    const int stream = kc / hidden;
    for (int index = static_cast<int>(threadIdx.x);
         index < hm_tokens * hm_tile_k; index += ew_threads) {
        const int token = index / hm_tile_k;
        const int offset = index % hm_tile_k;
        const long column = static_cast<long>(kc) + offset;
        float scaled = 0.0f;
        if (token < live) {
            const float value =
                hyper_input[static_cast<long>(base + token) * hyper + column];
            const float gain = 1.0f + ew_hc_weight(norm_weight[column]);
            scaled = (value * scales[token * streams + stream]) * gain;
        }
        const __nv_bfloat16 high = __float2bfloat16(scaled);
        a_hi[index] = high;
        a_lo[index] = __float2bfloat16(scaled - __bfloat162float(high));
    }
}

template <int ABL>
__device__ __forceinline__ void ab_mma(float d[4], const uint32_t a[4],
                                       uint32_t b0, uint32_t b1) {
    if constexpr ((ABL & kNoMma) != 0) {
        hm_mma_off(d, a, b0, b1);
    } else {
        hm_mma(d, a, b0, b1);
    }
}

// `down`, with the terms of interest compiled out.
template <int ABL>
__device__ __forceinline__ void ab_down(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mix_down, __nv_bfloat16 *a_hi,
    __nv_bfloat16 *a_lo, __nv_bfloat16 *b_tile, __nv_bfloat16 *mixv_hi,
    __nv_bfloat16 *mixv_lo, const float *scales, int base, int live, int hyper,
    int hidden, int streams, int lowrank, int warp, int group, int quad) {
    constexpr int tile_k = hm_tile_k;
    const float divisor = static_cast<float>(streams);
    for (int row0 = 0; row0 < lowrank; row0 += hm_down_rows) {
        float acc[hm_down_tiles][hm_m_tiles][4];
#pragma unroll
        for (int tile = 0; tile < hm_down_tiles; ++tile) {
#pragma unroll
            for (int m = 0; m < hm_m_tiles; ++m) {
#pragma unroll
                for (int value = 0; value < 4; ++value) {
                    acc[tile][m][value] = 0.0f;
                }
            }
        }
        uint4 raw[hm_chunks_down];
        if constexpr ((ABL & kNoWeightFetch) != 0) {
#pragma unroll
            for (int step = 0; step < hm_chunks_down; ++step) {
                raw[step] = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            hm_fetch_down(mix_down, row0, 0, hyper, raw);
        }
        // The same five 16 B loads a k step, from one address: the instruction
        // count and the shared store are unchanged, only where the bytes come
        // from. If that is free, the prefetch's cost is its addresses (a 6.55 MB
        // slab re-read by every block) and not its instructions.
        constexpr int fetch_row = (ABL & kSmallWeightFetch) != 0 ? 0 : -1;
        constexpr int fetch_k = (ABL & kSmallWeightFetch) != 0 ? 0 : -1;
        // The activation prefetch: the two `hyper_input` values and the one
        // `norm_weight` value this thread will stage one k step later, issued
        // before the MMA work so their latency is covered by the tensor cores
        // instead of sitting behind the barrier. A thread's two indices are
        // `tid` and `tid + 256`, which differ by eight tokens and share a
        // column (`256 % hm_tile_k == 0`), so the gain is one load for both.
        constexpr bool act_prefetch = (ABL & (kNoActPrefetch | kNoAStage)) == 0;
        float prefetch_value[2] = {0.0f, 0.0f};
        float prefetch_gain = 0.0f;
        if constexpr (act_prefetch) {
            const int offset = static_cast<int>(threadIdx.x) % tile_k;
            const int token = static_cast<int>(threadIdx.x) / tile_k;
            prefetch_value[0] =
                hyper_input[static_cast<long>(base + token) * hyper + offset];
            prefetch_value[1] =
                hyper_input[static_cast<long>(base + token + ew_warps) * hyper +
                            offset];
            prefetch_gain = 1.0f + ew_hc_weight(norm_weight[offset]);
        }
        for (int kc = 0; kc < hyper; kc += tile_k) {
            __syncthreads();
            if constexpr (act_prefetch) {
                const int stream = kc / hidden;
                const int token = static_cast<int>(threadIdx.x) / tile_k;
                const int offset = static_cast<int>(threadIdx.x) % tile_k;
                const float scale_low = scales[token * streams + stream];
                const float scale_high =
                    scales[(token + ew_warps) * streams + stream];
                const int at = token * tile_k + offset;
                const int at_high = (token + ew_warps) * tile_k + offset;
                const __nv_bfloat16 high_low =
                    __float2bfloat16(prefetch_value[0] * scale_low *
                                     prefetch_gain);
                const __nv_bfloat16 high_high =
                    __float2bfloat16(prefetch_value[1] * scale_high *
                                     prefetch_gain);
                a_hi[at] = high_low;
                a_lo[at] = __float2bfloat16(prefetch_value[0] * scale_low *
                                            prefetch_gain -
                                            __bfloat162float(high_low));
                a_hi[at_high] = high_high;
                a_lo[at_high] = __float2bfloat16(prefetch_value[1] * scale_high *
                                                 prefetch_gain -
                                                 __bfloat162float(high_high));
            } else if constexpr ((ABL & kNoActPrefetch) != 0) {
                scalar_stage_a(hyper_input, norm_weight, scales, a_hi, a_lo,
                               base, live, hyper, hidden, kc, streams);
            } else if constexpr ((ABL & kNoAStage) != 0) {
                // The staging's shared stores stay; only its global reads are
                // gone, which is the latency this arm prices.
                for (int index = static_cast<int>(threadIdx.x);
                     index < hm_tokens * tile_k; index += ew_threads) {
                    a_hi[index] = __float2bfloat16(1.0f);
                    a_lo[index] = __float2bfloat16(0.0f);
                }
            }
            if constexpr ((ABL & kNoStore) == 0) {
                hm_store_slab(b_tile, raw, hm_chunks_down, tile_k / 8);
            }
            if constexpr ((ABL & kOneSync) == 0) {
                __syncthreads();
            }
            if constexpr ((ABL & kSmallWeightFetch) != 0) {
                hm_fetch_down(mix_down, fetch_row, fetch_k, hyper, raw);
            } else if constexpr ((ABL & kNoWeightFetch) == 0) {
                const int next = kc + tile_k;
                if (next < hyper) {
                    hm_fetch_down(mix_down, row0, next, hyper, raw);
                }
            }
            if constexpr (act_prefetch) {
                const int next = kc + tile_k;
                if (next < hyper) {
                    const int offset = static_cast<int>(threadIdx.x) % tile_k;
                    const int token = static_cast<int>(threadIdx.x) / tile_k;
                    prefetch_value[0] = hyper_input
                        [static_cast<long>(base + token) * hyper + next + offset];
                    prefetch_value[1] = hyper_input
                        [static_cast<long>(base + token + ew_warps) * hyper +
                         next + offset];
                    prefetch_gain =
                        1.0f + ew_hc_weight(norm_weight[next + offset]);
                }
            }
#pragma unroll
            for (int half = 0; half < tile_k / 16; ++half) {
                const int k_low = half * 16 + 2 * quad;
                uint32_t high[hm_m_tiles][4];
                uint32_t low[hm_m_tiles][4];
#pragma unroll
                for (int m = 0; m < hm_m_tiles; ++m) {
                    hm_a_words(a_hi, tile_k, m, group, k_low, high[m]);
                    hm_a_words(a_lo, tile_k, m, group, k_low, low[m]);
                }
                const __nv_bfloat16 *rows =
                    b_tile + warp * hm_down_tiles * 8 * hm_slab_stride;
#pragma unroll
                for (int tile = 0; tile < hm_down_tiles; ++tile) {
                    const int n = tile * 8 + group;
                    const __nv_bfloat16 *b_row = rows + n * hm_slab_stride;
                    uint32_t b0 = 0u;
                    uint32_t b1 = 0u;
                    if constexpr ((ABL & kNoPair) != 0) {
                        b0 = kFakePair;
                        b1 = kFakePair;
                    } else {
                        b0 = hm_pair(b_row, k_low);
                        b1 = hm_pair(b_row, k_low + 8);
                    }
#pragma unroll
                    for (int m = 0; m < hm_m_tiles; ++m) {
                        ab_mma<ABL>(acc[tile][m], high[m], b0, b1);
                        ab_mma<ABL>(acc[tile][m], low[m], b0, b1);
                    }
                }
            }
        }
#pragma unroll
        for (int tile = 0; tile < hm_down_tiles; ++tile) {
            const int column = warp * hm_down_tiles * 8 + tile * 8 + 2 * quad;
#pragma unroll
            for (int m = 0; m < hm_m_tiles; ++m) {
                const int low_token = m * 16 + group;
                const int high_token = low_token + 8;
#pragma unroll
                for (int value = 0; value < 2; ++value) {
                    const int at = column + value;
                    const float first =
                        ew_activate(acc[tile][m][value] / divisor,
                                    activation_silu);
                    const float second =
                        ew_activate(acc[tile][m][value + 2] / divisor,
                                    activation_silu);
                    const __nv_bfloat16 first_high = __float2bfloat16(first);
                    const __nv_bfloat16 second_high = __float2bfloat16(second);
                    if (low_token < live) {
                        mixv_hi[low_token * lowrank + at] = first_high;
                        mixv_lo[low_token * lowrank + at] =
                            __float2bfloat16(first -
                                             __bfloat162float(first_high));
                    }
                    if (high_token < live) {
                        mixv_hi[high_token * lowrank + at] = second_high;
                        mixv_lo[high_token * lowrank + at] =
                            __float2bfloat16(second -
                                             __bfloat162float(second_high));
                    }
                }
            }
        }
    }
    __syncthreads();
}

// `up`, with the terms of interest compiled out.
template <int ABL>
__device__ __forceinline__ void ab_up(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mix_up, float *__restrict__ mixed,
    const __nv_bfloat16 *mixv_hi, const __nv_bfloat16 *mixv_lo,
    __nv_bfloat16 *b_tile, const float *scales, int base, int live, int hyper,
    int hidden, int streams, int lowrank, int warp, int group, int quad) {
    constexpr int tile_k = hm_tile_k;
    const int column0 = warp * hm_up_width;
    const float divisor = static_cast<float>(streams);
    for (int h0 = 0; h0 < hidden; h0 += hm_up_columns) {
        float acc[hm_up_tiles][hm_m_tiles][4];
#pragma unroll
        for (int tile = 0; tile < hm_up_tiles; ++tile) {
#pragma unroll
            for (int m = 0; m < hm_m_tiles; ++m) {
#pragma unroll
                for (int value = 0; value < 4; ++value) {
                    acc[tile][m][value] = 0.0f;
                }
            }
        }
        uint4 raw[hm_chunks_up];
        if constexpr ((ABL & kNoWeightFetch) != 0) {
#pragma unroll
            for (int step = 0; step < hm_chunks_up; ++step) {
                raw[step] = make_uint4(0u, 0u, 0u, 0u);
            }
        } else if constexpr ((ABL & kSmallWeightFetch) != 0) {
            hm_fetch_up(mix_up, 0, 0, hidden, lowrank, raw);
        } else {
            hm_fetch_up(mix_up, h0, 0, hidden, lowrank, raw);
        }
        for (int kc = 0; kc < lowrank; kc += tile_k) {
            __syncthreads();
            if constexpr ((ABL & kNoStore) == 0) {
                hm_store_slab(b_tile, raw, hm_chunks_up, tile_k / 8);
            }
            if constexpr ((ABL & kOneSync) == 0) {
                __syncthreads();
            }
            if constexpr ((ABL & kSmallWeightFetch) != 0) {
                hm_fetch_up(mix_up, 0, 0, hidden, lowrank, raw);
            } else if constexpr ((ABL & kNoWeightFetch) == 0) {
                const int next = kc + tile_k;
                if (next < lowrank) {
                    hm_fetch_up(mix_up, h0, next, hidden, lowrank, raw);
                }
            }
#pragma unroll
            for (int half = 0; half < tile_k / 16; ++half) {
                const int k_low = half * 16 + 2 * quad;
                uint32_t high[hm_m_tiles][4];
                uint32_t low[hm_m_tiles][4];
#pragma unroll
                for (int m = 0; m < hm_m_tiles; ++m) {
                    hm_a_words(mixv_hi, lowrank, m, group, kc + k_low, high[m]);
                    hm_a_words(mixv_lo, lowrank, m, group, kc + k_low, low[m]);
                }
#pragma unroll
                for (int tile = 0; tile < hm_up_tiles; ++tile) {
                    const int n = tile * hm_up_columns + column0 + group;
                    const __nv_bfloat16 *b_row = b_tile + n * hm_slab_stride;
                    uint32_t b0 = 0u;
                    uint32_t b1 = 0u;
                    if constexpr ((ABL & kNoPair) != 0) {
                        b0 = kFakePair;
                        b1 = kFakePair;
                    } else {
                        b0 = hm_pair(b_row, k_low);
                        b1 = hm_pair(b_row, k_low + 8);
                    }
#pragma unroll
                    for (int m = 0; m < hm_m_tiles; ++m) {
                        ab_mma<ABL>(acc[tile][m], high[m], b0, b1);
                        ab_mma<ABL>(acc[tile][m], low[m], b0, b1);
                    }
                }
            }
        }
        if constexpr ((ABL & kEpilogueF2) != 0) {
            // The same accumulation in the same order, as 8 B accesses: the two
            // columns a lane owns are `2 * quad` and `2 * quad + 1`, adjacent in
            // every one of the three arrays. Value 0 accumulates over the tiles
            // in ascending order exactly as before and so does value 1 - there
            // is no cross-column reduction - so this is byte-identical, not a
            // tolerance.
#pragma unroll
            for (int m = 0; m < hm_m_tiles; ++m) {
                const int low_token = m * 16 + group;
                const int high_token = low_token + 8;
                float2 low_total = make_float2(0.0f, 0.0f);
                float2 high_total = make_float2(0.0f, 0.0f);
                const int column = h0 + column0 + 2 * quad;
#pragma unroll
                for (int tile = 0; tile < hm_up_tiles; ++tile) {
                    const long g = static_cast<long>(tile) * hidden + column;
                    const __nv_bfloat162 gains = *reinterpret_cast<
                        const __nv_bfloat162 *>(norm_weight + g);
                    const float2 gain = make_float2(1.0f + __bfloat162float(
                                                        __low2bfloat16(gains)),
                                                    1.0f + __bfloat162float(
                                                        __high2bfloat16(gains)));
                    if (low_token < live) {
                        const float2 raw = *reinterpret_cast<const float2 *>(
                            hyper_input + static_cast<long>(base + low_token) *
                                              hyper + g);
                        const float2 scale = make_float2(
                            scales[low_token * streams + tile],
                            scales[low_token * streams + tile]);
                        low_total.x += ep_sigmoid<ABL>(acc[tile][m][0]) *
                                       ((raw.x * scale.x) * gain.x);
                        low_total.y += ep_sigmoid<ABL>(acc[tile][m][1]) *
                                       ((raw.y * scale.y) * gain.y);
                    }
                    if (high_token < live) {
                        const float2 raw = *reinterpret_cast<const float2 *>(
                            hyper_input + static_cast<long>(base + high_token) *
                                              hyper + g);
                        const float2 scale = make_float2(
                            scales[high_token * streams + tile],
                            scales[high_token * streams + tile]);
                        high_total.x += ep_sigmoid<ABL>(acc[tile][m][2]) *
                                        ((raw.x * scale.x) * gain.x);
                        high_total.y += ep_sigmoid<ABL>(acc[tile][m][3]) *
                                        ((raw.y * scale.y) * gain.y);
                    }
                }
                if (low_token < live) {
                    float2 out;
                    out.x = low_total.x / divisor;
                    out.y = low_total.y / divisor;
                    *reinterpret_cast<float2 *>(
                        mixed + static_cast<long>(base + low_token) * hidden +
                        column) = out;
                }
                if (high_token < live) {
                    float2 out;
                    out.x = high_total.x / divisor;
                    out.y = high_total.y / divisor;
                    *reinterpret_cast<float2 *>(
                        mixed + static_cast<long>(base + high_token) * hidden +
                        column) = out;
                }
            }
        } else if constexpr ((ABL & kNoEpilogue) == 0) {
#pragma unroll
            for (int m = 0; m < hm_m_tiles; ++m) {
                const int low_token = m * 16 + group;
                const int high_token = low_token + 8;
#pragma unroll
                for (int value = 0; value < 2; ++value) {
                    const int column = h0 + column0 + 2 * quad + value;
                    float low_total = 0.0f;
                    float high_total = 0.0f;
#pragma unroll
                    for (int tile = 0; tile < hm_up_tiles; ++tile) {
                        const long g = static_cast<long>(tile) * hidden + column;
                        if constexpr ((ABL & kNoEpilogueLoad) != 0) {
                            low_total += ep_sigmoid<ABL>(acc[tile][m][value]);
                            high_total +=
                                ep_sigmoid<ABL>(acc[tile][m][value + 2]);
                        } else {
                            const float gain =
                                1.0f + ew_hc_weight(norm_weight[g]);
                            if (low_token < live) {
                                const float normed =
                                    hyper_input
                                        [static_cast<long>(base + low_token) *
                                         hyper + g] *
                                    scales[low_token * streams + tile] * gain;
                                low_total +=
                                    ep_sigmoid<ABL>(acc[tile][m][value]) *
                                    normed;
                            }
                            if (high_token < live) {
                                const float normed =
                                    hyper_input
                                        [static_cast<long>(base + high_token) *
                                         hyper + g] *
                                    scales[high_token * streams + tile] * gain;
                                high_total +=
                                    ep_sigmoid<ABL>(acc[tile][m][value + 2]) *
                                    normed;
                            }
                        }
                    }
                    if constexpr ((ABL & kNoEpilogueStore) == 0) {
                        if (low_token < live) {
                            mixed[static_cast<long>(base + low_token) * hidden +
                                  column] = low_total / divisor;
                        }
                        if (high_token < live) {
                            mixed[static_cast<long>(base + high_token) * hidden +
                                  column] = high_total / divisor;
                        }
                    } else {
                        // The accumulation is consumed by a shared store, so
                        // ptxas cannot make the whole epilogue dead.
                        if (low_token < live && low_total == 1.0f) {
                            mixed[0] = high_total;
                        }
                    }
                }
            }
        }
    }
}

template <int ABL>
__global__ void __launch_bounds__(ew_threads, 2)
ab_hyper(const float *__restrict__ hyper_input,
         const __nv_bfloat16 *__restrict__ norm_weight,
         const __nv_bfloat16 *__restrict__ mix_down,
         const __nv_bfloat16 *__restrict__ mix_up,
         const __nv_bfloat16 *__restrict__ inject_weight,
         float *__restrict__ mixed, float *__restrict__ injection, int tokens,
         int hidden, int streams, int lowrank, float eps) {
    extern __shared__ float shared[];
    const int hyper = streams * hidden;
    const int base = static_cast<int>(blockIdx.x) * hm_tokens;
    const int live = ew_min_int(hm_tokens, tokens - base);
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const int group = lane / 4;
    const int quad = lane % 4;

    float *const b_tile = shared;
    float *const scales = b_tile + hm_b_rows * hm_slab_stride / 2;
    float *const red = scales + hm_tokens * streams;
    __nv_bfloat16 *const a_hi =
        reinterpret_cast<__nv_bfloat16 *>(red + ew_scratch);
    __nv_bfloat16 *const a_lo = a_hi + hm_tokens * hm_tile_k;
    __nv_bfloat16 *const mixv_hi = a_lo + hm_tokens * hm_tile_k;
    __nv_bfloat16 *const mixv_lo = mixv_hi + hm_tokens * lowrank;

    // The three racing arms read a slab no warp stored to. Zeroing it once at
    // entry makes their wrong answer finite, which keeps `ew_sigmoid`'s own
    // assertions from aborting the harness; it costs 80 B a thread once a block
    // and is compiled out of every other arm.
    if constexpr (races(ABL)) {
        // The whole dynamic region, not just the slab: an unbuffered arm can
        // also read the activation planes and the low-rank vector before their
        // writers are published, and uninitialised shared memory is where a NaN
        // bit pattern comes from.
        constexpr int floats =
            (hm_down_rows * hm_slab_stride * 2 + hm_tokens * kStreams * 4 +
             ew_scratch * 4 + 2 * hm_tokens * hm_tile_k * 2 +
             2 * hm_tokens * kLowrank * 2 + 3) / 4;
        for (int i = static_cast<int>(threadIdx.x); i < floats;
             i += ew_threads) {
            shared[i] = 0.0f;
        }
        __syncthreads();
    }

    if constexpr ((ABL & kNoNorm) != 0) {
        for (int round = 0; round < hm_tokens * streams / ew_warps; ++round) {
            const int pair = round * ew_warps + warp;
            const int token = pair / streams;
            const int stream = pair % streams;
            if (lane == 0) {
                scales[token * streams + stream] = 1.0f;
            }
        }
    } else {
        for (int round = 0; round < hm_tokens * streams / ew_warps; ++round) {
            const int pair = round * ew_warps + warp;
            const int token = pair / streams;
            const int stream = pair % streams;
            float sum_squares = 0.0f;
            if (token < live) {
                const float *row = hyper_input +
                                   static_cast<long>(base + token) * hyper +
                                   static_cast<long>(stream) * hidden;
                for (int i = lane; i < hidden; i += ew_warp) {
                    const float value = row[i];
                    sum_squares += value * value;
                }
            }
            const float total = ew_warp_sum(sum_squares);
            const float mean = total / static_cast<float>(hidden);
            if (lane == 0) {
                scales[token * streams + stream] =
                    1.0f / sqrtf(mean + eps);
            }
        }
    }
    __syncthreads();

    ab_down<ABL>(hyper_input, norm_weight, mix_down, a_hi, a_lo,
                 reinterpret_cast<__nv_bfloat16 *>(b_tile), mixv_hi, mixv_lo,
                 scales, base, live, hyper, hidden, streams, lowrank, warp,
                 group, quad);
    ab_up<ABL>(hyper_input, norm_weight, mix_up, mixed, mixv_hi, mixv_lo,
               reinterpret_cast<__nv_bfloat16 *>(b_tile), scales, base, live,
               hyper, hidden, streams, lowrank, warp, group, quad);
    if constexpr ((ABL & kNoInject) == 0) {
        if (inject_weight != nullptr) {
            hm_inject(hyper_input, norm_weight, inject_weight, injection,
                      b_tile, scales, base, live, hyper, hidden, streams);
        }
    }
}

// ---------------------------------------------------------------------------

double time_launches(void (*launch)(), int iterations) {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    launch();
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) {
        launch();
    }
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return static_cast<double>(ms) / iterations;
}

constexpr size_t kShippedShared =
    static_cast<size_t>(hm_down_rows) * hm_slab_stride * sizeof(uint16_t) +
    hm_tokens * kStreams * sizeof(float) + ew_scratch * sizeof(float) +
    2 * hm_tokens * hm_tile_k * sizeof(uint16_t) +
    2 * hm_tokens * kLowrank * sizeof(uint16_t);

void launch_shipped() {
    constexpr int blocks = (kTokens + hm_tokens - 1) / hm_tokens;
    ew_hyper_mma_bf16<<<blocks, ew_threads, kShippedShared>>>(
        g_input, g_norm, g_down, g_up, g_inject, g_mixed_ref, g_inject_ref,
        kTokens, kHidden, kStreams, kLowrank, kEps);
}

template <int ABL>
void launch_ab() {
    constexpr int blocks = (kTokens + hm_tokens - 1) / hm_tokens;
    ab_hyper<ABL><<<blocks, ew_threads, kShippedShared>>>(
        g_input, g_norm, g_down, g_up, g_inject, g_mixed_out, g_inject_out,
        kTokens, kHidden, kStreams, kLowrank, kEps);
}

struct Report {
    const char *name;
    double ms;
};

template <int ABL>
Report run_ab(const char *name, int iterations, size_t *differ,
              double *worst) {
    CHECK(cudaFuncSetAttribute(ab_hyper<ABL>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(kShippedShared)));
    CHECK(cudaMemset(g_mixed_out, 0, sizeof(float) * kTokens * kHidden));
    CHECK(cudaMemset(g_inject_out, 0, sizeof(float) * kTokens * kStreams));
    launch_ab<ABL>();
    CHECK(cudaDeviceSynchronize());

    std::vector<float> ref(static_cast<size_t>(kTokens) * kHidden);
    std::vector<float> out(ref.size());
    CHECK(cudaMemcpy(ref.data(), g_mixed_ref, ref.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(out.data(), g_mixed_out, out.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    size_t count = 0;
    double max_delta = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (std::memcmp(&ref[i], &out[i], sizeof(float)) != 0) {
            ++count;
            max_delta = std::max(max_delta,
                                 std::fabs(static_cast<double>(ref[i]) -
                                           static_cast<double>(out[i])));
        }
    }
    *differ = count;
    *worst = max_delta;
    const double ms = time_launches(launch_ab<ABL>, iterations);
    std::printf("%-30s %9.3f ms  %6.2f TF (mma)  mixed %zu differ (worst %.3g)\n",
                name, ms, kMmaFlops / (ms * 1e9), count, max_delta);
    return Report{name, ms};
}

} // namespace

int main(int argc, char **argv) {
    const int iterations = argc > 1 ? std::atoi(argv[1]) : 100;
    uint32_t state = 0x12345678u;

    std::vector<float> input(static_cast<size_t>(kTokens) * kHyper);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = uniform(&state);
    }
    std::vector<__nv_bfloat16> norm(kHyper);
    for (size_t i = 0; i < norm.size(); ++i) {
        norm[i] = __float2bfloat16(0.02f * uniform(&state));
    }
    const float down_scale = 1.0f / std::sqrt(static_cast<float>(kHyper));
    std::vector<__nv_bfloat16> down(static_cast<size_t>(kLowrank) * kHyper);
    for (size_t i = 0; i < down.size(); ++i) {
        down[i] = __float2bfloat16(uniform(&state) * down_scale);
    }
    const float up_scale = 1.0f / std::sqrt(static_cast<float>(kLowrank));
    std::vector<__nv_bfloat16> up(static_cast<size_t>(kStreams) * kHidden *
                                  kLowrank);
    for (size_t i = 0; i < up.size(); ++i) {
        up[i] = __float2bfloat16(uniform(&state) * up_scale);
    }
    std::vector<__nv_bfloat16> inject(static_cast<size_t>(kStreams) * kHyper);
    for (size_t i = 0; i < inject.size(); ++i) {
        inject[i] = __float2bfloat16(0.1f * uniform(&state));
    }

    CHECK(cudaMalloc(&g_input, input.size() * sizeof(float)));
    CHECK(cudaMalloc(&g_norm, norm.size() * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&g_down, down.size() * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&g_up, up.size() * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&g_inject, inject.size() * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&g_mixed_ref,
                     static_cast<size_t>(kTokens) * kHidden * sizeof(float)));
    CHECK(cudaMalloc(&g_mixed_out,
                     static_cast<size_t>(kTokens) * kHidden * sizeof(float)));
    CHECK(cudaMalloc(&g_inject_ref,
                     static_cast<size_t>(kTokens) * kStreams * sizeof(float)));
    CHECK(cudaMalloc(&g_inject_out,
                     static_cast<size_t>(kTokens) * kStreams * sizeof(float)));
    CHECK(cudaMemcpy(g_input, input.data(), input.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_norm, norm.data(), norm.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_down, down.data(), down.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_up, up.data(), up.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_inject, inject.data(),
                     inject.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));

    int device = 0;
    cudaDeviceProp properties{};
    CHECK(cudaGetDevice(&device));
    CHECK(cudaGetDeviceProperties(&properties, device));
    std::printf("device %s, %d SMs, %d B shared/SM, %d threads/SM\n",
                properties.name, properties.multiProcessorCount,
                static_cast<int>(properties.sharedMemPerMultiprocessor),
                properties.maxThreadsPerMultiProcessor);
    std::printf("tokens %d, hidden %d, streams %d, lowrank %d, blocks %d\n",
                kTokens, kHidden, kStreams, kLowrank,
                (kTokens + hm_tokens - 1) / hm_tokens);

    CHECK(cudaFuncSetAttribute(ew_hyper_mma_bf16,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(kShippedShared)));
    CHECK(cudaMemset(g_mixed_ref, 0, sizeof(float) * kTokens * kHidden));
    CHECK(cudaMemset(g_inject_ref, 0, sizeof(float) * kTokens * kStreams));
    launch_shipped();
    CHECK(cudaDeviceSynchronize());
    const double shipped_ms = time_launches(launch_shipped, iterations);
    std::printf("%-30s %9.3f ms  %6.2f TF (mma)  shipped, reference\n",
                "shipped", shipped_ms, kMmaFlops / (shipped_ms * 1e9));

    size_t differ = 0;
    double worst = 0.0;
    const Report base = run_ab<kNone>("base (must equal shipped)", iterations,
                                      &differ, &worst);
    if (differ != 0) {
        std::printf("base differs from shipped: the ablation is not the block\n");
    }
    struct Arm {
        const char *name;
        Report report;
    };
    std::vector<Arm> arms;
    arms.push_back({"no mma (operands kept)",
                    run_ab<kNoMma>("no mma (operands kept)", iterations,
                                   &differ, &worst)});
    arms.push_back({"no activation staging reads",
                    run_ab<kNoAStage>("no activation staging reads", iterations,
                                      &differ, &worst)});
    arms.push_back({"no weight prefetch",
                    run_ab<kNoWeightFetch>("no weight prefetch", iterations,
                                           &differ, &worst)});
    arms.push_back({"no up epilogue",
                    run_ab<kNoEpilogue>("no up epilogue", iterations, &differ,
                                        &worst)});
    arms.push_back({"no inject",
                    run_ab<kNoInject>("no inject", iterations, &differ,
                                      &worst)});
    arms.push_back({"no norm pass",
                    run_ab<kNoNorm>("no norm pass", iterations, &differ,
                                    &worst)});
    arms.push_back({"one barrier per k step",
                    run_ab<kOneSync>("one barrier per k step", iterations,
                                     &differ, &worst)});
    arms.push_back({"no slab shared store",
                    run_ab<kNoStore>("no slab shared store", iterations,
                                     &differ, &worst)});
    arms.push_back({"no B fragment reads",
                    run_ab<kNoPair>("no B fragment reads", iterations, &differ,
                                    &worst)});
    arms.push_back({"weight prefetch, hot address",
                    run_ab<kSmallWeightFetch>("weight prefetch, hot address",
                                              iterations, &differ, &worst)});
    arms.push_back({"no epilogue reads",
                    run_ab<kNoEpilogueLoad>("no epilogue reads", iterations,
                                            &differ, &worst)});
    arms.push_back({"no epilogue stores",
                    run_ab<kNoEpilogueStore>("no epilogue stores", iterations,
                                             &differ, &worst)});
    arms.push_back({"no epilogue sigmoid",
                    run_ab<kNoEpilogueSigmoid>("no epilogue sigmoid", iterations,
                                               &differ, &worst)});
    const Report f2 = run_ab<kEpilogueF2>("epilogue as float2", iterations,
                                          &differ, &worst);
    const Report act = run_ab<kNoActPrefetch>("scalar activation staging",
                                              iterations, &differ, &worst);
    std::printf("\nPOSITIVE arms (wrong-answer-free):\n");
    std::printf("%-30s %9.3f ms  %+6.2f%%  %6.2f TF (mma)  mixed %zu differ\n",
                "epilogue as float2", f2.ms, 100.0 * (f2.ms - base.ms) / base.ms,
                kMmaFlops / (f2.ms * 1e9), differ);
    std::printf("%-30s %9.3f ms  %+6.2f%%  %6.2f TF (mma)  (pre-prefetch)\n",
                "scalar activation staging", act.ms,
                100.0 * (act.ms - base.ms) / base.ms,
                kMmaFlops / (act.ms * 1e9));
    const Report both = run_ab<kEpilogueF2 | kNoActPrefetch>(
        "pre-change block", iterations, &differ, &worst);
    std::printf("%-30s %9.3f ms  %+6.2f%%  %6.2f TF (mma)  mixed %zu differ\n",
                "pre-change block (scalar + scalar epilogue)", both.ms,
                100.0 * (both.ms - base.ms) / base.ms,
                kMmaFlops / (both.ms * 1e9), differ);

    std::printf("\n%-30s %9s %8s %10s\n", "term", "cost ms", "share",
                "of 830.8 ms");
    double total = 0.0;
    for (const Arm &arm : arms) {
        const double cost = base.ms - arm.report.ms;
        total += cost;
        std::printf("%-30s %9.3f %7.1f%% %9.1f\n", arm.name, cost,
                    100.0 * cost / base.ms, 830.8 * cost / base.ms);
    }
    std::printf("%-30s %9.3f %8.1f%%\n", "sum of ablations", total,
                100.0 * total / base.ms);
    std::printf("%-30s %9.3f   (residual = stall not attributed)\n",
                "unattributed", base.ms - total);

    // The shipped kernel again, so a first-arm penalty cannot be read as a
    // difference between `shipped` and `base`.
    const double again = time_launches(launch_shipped, iterations);
    std::printf("\n%-30s %9.3f ms  %6.2f TF (mma)\n", "shipped, re-timed", again,
                kMmaFlops / (again * 1e9));

    CHECK(cudaFree(g_input));
    CHECK(cudaFree(g_norm));
    CHECK(cudaFree(g_down));
    CHECK(cudaFree(g_up));
    CHECK(cudaFree(g_inject));
    CHECK(cudaFree(g_mixed_ref));
    CHECK(cudaFree(g_mixed_out));
    CHECK(cudaFree(g_inject_ref));
    CHECK(cudaFree(g_inject_out));
    return 0;
}
