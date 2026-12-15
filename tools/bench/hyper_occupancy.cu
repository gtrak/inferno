// The hyper-connection mix block, parameterised: what does a second (and
// fourth) resident block per SM buy, and what has to leave shared memory to get
// it? (experiment-0 follow-up, Task 2)
//
// The shipped kernel (`ew_hyper_mma_bf16`) is one block per SM: 90,660 B of
// dynamic shared and 178 registers, so eight warps of a 48-warp SM are issuing
// `m16n8k16` and every dependency stall inside the staging, the fragment build
// and the barrier is exposed on the warp that issued it. That is the shape the
// expert tile had before its occupancy fix, and the fix there was to cut the
// shared tile until two blocks fit.
//
// What owns the 90,660 B, and therefore what has to move:
//
//   b_tile            40,960 B   one staged weight slab (320 rows x tile_k)
//   mixv_hi + mixv_lo 40,960 B   `down`'s 32 x 320 low-rank vectors, hi and lo
//   a_hi + a_lo        8,192 B   one staged activation chunk, two bf16 terms
//   scales + scratch     548 B
//
// The weight slab and the activation are a pipeline; the low-rank vector is the
// *output* of one phase and the *input* of the next, which is the term that can
// leave shared memory for a global scratch region without changing the pipeline
// at all. This harness measures both halves of the lever independently:
//
//   tokens   the M of the tile: the axis a block's 13.1 MB of staged mix weights
//            is amortised over, so shrinking it costs staging bandwidth
//   tile_k   the k depth of one staged chunk: it sets `b_tile` *and* the number
//            of 16 B prefetch chunks a thread holds in registers
//   mixv     shared or global
//
// Every variant computes the same per-output dot in the same ascending k order,
// so the comparison against the shipped kernel is an **equality on the bytes**
// and not a tolerance. A variant that is fast because it rounds differently is
// not a result.
//
// Build (the engine's `--cubin` path has no such problem, a full program does):
//   nvcc -gencode arch=compute_120a,code=sm_120a -O3 -D__CUDA_ARCH_SPECIFIC__ \
//        -Xptxas -v -o hyper_occupancy hyper_occupancy.cu
// Run:
//   tools/gpu-lock.sh .../hyper_occupancy [iterations]

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../../core/src/kernels/elementwise.cu"

namespace {

constexpr int kHidden = 2560;
constexpr int kStreams = 4;
constexpr int kLowrank = 320;
// Overridable so the same arms can be screened at the 16,384-token chunk the
// engine runs, where the block count and the wave quantisation differ.
#ifndef BENCH_TOKENS
#define BENCH_TOKENS 4096
#endif
#ifndef CARVEOUT
#define CARVEOUT 0
#endif
constexpr int kTokens = BENCH_TOKENS;
constexpr int kHyper = kStreams * kHidden;
constexpr float kEps = 1e-6f;

// Whether the parameterised arms read the production shape as compile-time
// constants (0, this file's own structure) or through the kernel's runtime
// arguments (1, `ew_hyper_mma_bf16`'s structure). The kernel is otherwise the
// same code, so the difference is what the compiler knows about the loop trip
// counts and the row strides.
#ifndef RUNTIME_SHAPE
#define RUNTIME_SHAPE 0
#endif
#if RUNTIME_SHAPE
// Device globals, deliberately: a `constexpr` here would let the compiler fold
// the shape and the arm would measure nothing.
__device__ int h_runtime = kHyper;
__device__ int d_runtime = kHidden;
__device__ int l_runtime = kLowrank;
#define SHAPE_HYPER h_runtime
#define SHAPE_HIDDEN d_runtime
#define SHAPE_LOWRANK l_runtime
#else
#define SHAPE_HYPER kHyper
#define SHAPE_HIDDEN kHidden
#define SHAPE_LOWRANK kLowrank
#endif

// FLOP one launch of the block performs: `mix_down` + `mix_up` + the injection.
constexpr double kLaunchFlops =
    2.0 * (static_cast<double>(kLowrank) * kHyper * kTokens +
           static_cast<double>(kHyper) * kLowrank * kTokens +
           static_cast<double>(kStreams) * kHyper * kTokens);

float *g_input = nullptr;
__nv_bfloat16 *g_norm = nullptr;
__nv_bfloat16 *g_down = nullptr;
__nv_bfloat16 *g_up = nullptr;
__nv_bfloat16 *g_inject = nullptr;
float *g_mixed_ref = nullptr;
float *g_mixed_out = nullptr;
float *g_inject_ref = nullptr;
float *g_inject_out = nullptr;
__nv_bfloat16 *g_mixv_global = nullptr;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "hyper-occupancy: line %d %s: %s\n", line, what,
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

__nv_bfloat16 to_bf16(float value) { return __float2bfloat16(value); }

// ---------------------------------------------------------------------------
// The parameterised block. Same phases, same expressions, same order as
// `ew_hyper_mma_bf16`; the geometry is the template and the low-rank vector may
// live in global memory instead of shared.
// ---------------------------------------------------------------------------

// `tile_k` is the staged k depth; `slab` is the row stride in bf16, which the
// shipped kernel pads to `tile_k + 8` so eight rows a warp land on eight
// disjoint four-bank windows. The control row must carry the pad, or it
// reproduces the pre-fix kernel and not the one that ships.
//
// `SPLIT` is the two-term (`hi` + residual) activation and low-rank vector.
// `HALVES` is the low-rank walk: 1 is one pass over `lowrank`, 2 stages half of
// it at a time (`mixv` shared halves, and `down` runs twice on half the warps).
template <int TOKENS, int TILE_K, bool MIXV_GLOBAL, int BLOCKS, bool SPLIT = true>
struct Geo {
    static constexpr int tokens = TOKENS;
    static constexpr int tile_k = TILE_K;
    static constexpr int slab = TILE_K + 8;
    static constexpr int terms = SPLIT ? 2 : 1;
    static constexpr int m_tiles = TOKENS / 16;
    static constexpr int down_tiles = 5;
    static constexpr int down_rows = ew_warps * down_tiles * 8; // 320
    static constexpr int up_columns = 64;
    static constexpr int up_width = up_columns / ew_warps; // 8 columns a warp
    static constexpr int up_tiles = kStreams;
    static constexpr int up_rows = kStreams * up_columns;
    static constexpr int b_rows = down_rows;
    static constexpr int inject_k = 320;
    static constexpr int chunks_down = down_rows * (tile_k / 8) / ew_threads;
    static constexpr int chunks_up = up_rows * (tile_k / 8) / ew_threads;
    static constexpr int chunks_max =
        chunks_down > chunks_up ? chunks_down : chunks_up;

    // The shared layout, in bytes, in the order the kernel lays it out.
    static constexpr int weights = b_rows * slab * 2;
    static constexpr int scales = TOKENS * kStreams * 4;
    static constexpr int scratch = ew_scratch * 4;
    static constexpr int activation = terms * TOKENS * tile_k * 2;
    static constexpr int mixv = MIXV_GLOBAL ? 0 : terms * TOKENS * kLowrank * 2;
    static constexpr int shared = weights + scales + scratch + activation + mixv;

    static_assert(TOKENS % 16 == 0, "the M of the tile is whole m16 tiles");
    static_assert(TILE_K % 16 == 0, "two MMA k steps per staged chunk");
    static_assert(ew_threads % TILE_K == 0, "a thread owns whole columns");
    static_assert((TOKENS * TILE_K) % ew_threads == 0);
    static_assert(down_rows * (tile_k / 8) % ew_threads == 0);
    static_assert(up_rows * (tile_k / 8) % ew_threads == 0);
    static_assert(kLowrank % down_rows == 0);
    static_assert(kHidden % up_columns == 0);
    static_assert(kHyper % inject_k == 0);
    // The injection stages sixteen tokens of f32 at a time into `b_tile`.
    static_assert(16 * inject_k * 4 <= weights,
                  "the injection's f32 staging fits the weight slab");
};

// The error a `SPLIT == false` arm prints has no reference row of its own: the
// one-term form rounds the activation once instead of hi + residual, so it is a
// different arithmetic and owes KLD. This harness only prices it.

// One warp's five n8 tiles of one `down` row group, or one stream's slice of an
// `up` window, staged for one k chunk. `row_count * per_row` need not divide the
// block, so the last slot of a prefetch is guarded rather than sized away.
template <class G>
__device__ __forceinline__ void fetch_chunks(const __nv_bfloat16 *__restrict__ src,
                                             int row_stride, int row0, int kc,
                                             int row_count, int h0, int hidden,
                                             uint4 *raw) {
    constexpr int per_row = G::tile_k / 8;
#pragma unroll
    for (int step = 0; step < G::chunks_max; ++step) {
        const int chunk = static_cast<int>(threadIdx.x) + step * ew_threads;
        if (chunk >= row_count * per_row) {
            continue;
        }
        const int row = chunk / per_row;
        const int offset = (chunk % per_row) * 8;
        const long at = h0 < 0
            ? static_cast<long>(row0 + row) * row_stride + kc + offset
            : (static_cast<long>(row / G::up_columns) * hidden +
               h0 + row % G::up_columns) * row_stride + kc + offset;
        raw[step] = *reinterpret_cast<const uint4 *>(src + at);
    }
}

template <class G>
__device__ __forceinline__ void store_chunks(__nv_bfloat16 *__restrict__ b_tile,
                                            const uint4 *raw, int row_count) {
    constexpr int per_row = G::tile_k / 8;
#pragma unroll
    for (int step = 0; step < G::chunks_max; ++step) {
        const int chunk = static_cast<int>(threadIdx.x) + step * ew_threads;
        if (chunk >= row_count * per_row) {
            continue;
        }
        const int row = chunk / per_row;
        const int offset = (chunk % per_row) * 8;
        *reinterpret_cast<uint4 *>(b_tile + row * G::slab + offset) = raw[step];
    }
}

// The A fragment of one k step: two adjacent columns from `k`, two from `k + 8`,
// of rows `group` and `group + 8` (`m_tile * 16` into the matrix).
__device__ __forceinline__ uint32_t pair_at(const __nv_bfloat16 *row, int k) {
    return __bfloat16_as_ushort(row[k]) |
           (__bfloat16_as_ushort(row[k + 1]) << 16);
}

__device__ __forceinline__ void a_words(const __nv_bfloat16 *matrix, int stride,
                                        int m_tile, int group, int k,
                                        uint32_t words[4]) {
    const __nv_bfloat16 *low = matrix + (m_tile * 16 + group) * stride;
    const __nv_bfloat16 *high = low + 8 * stride;
    words[0] = pair_at(low, k);
    words[1] = pair_at(high, k);
    words[2] = pair_at(low, k + 8);
    words[3] = pair_at(high, k + 8);
}

// One thread's share of a staged activation chunk, held across a k step so the
// global reads of chunk i+1 are in flight under chunk i's MMA work. This is the
// shipped kernel's `HmActivation`, at the arm's token width.
static constexpr int kActSlots = 64 * 32 / ew_threads + 1;
template <class G>
__device__ __forceinline__ void act_fetch(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight, int base, int live, int kc,
    float *value, float *gain) {
    constexpr int steps = G::tokens * G::tile_k / ew_threads;
    constexpr int stride = ew_threads / G::tile_k;
    const int offset = static_cast<int>(threadIdx.x) % G::tile_k;
    const int token0 = static_cast<int>(threadIdx.x) / G::tile_k;
    *gain = 1.0f + ew_hc_weight(norm_weight[kc + offset]);
#pragma unroll
    for (int step = 0; step < steps; ++step) {
        const int token = token0 + step * stride;
        value[step] =
            token < live
                ? hyper_input[static_cast<long>(base + token) * SHAPE_HYPER +
                              kc + offset]
                : 0.0f;
    }
}

template <class G>
__device__ __forceinline__ void act_store(const float *value, float gain,
                                          const float *__restrict__ scales,
                                          __nv_bfloat16 *a_hi, __nv_bfloat16 *a_lo,
                                          int kc) {
    constexpr int steps = G::tokens * G::tile_k / ew_threads;
    constexpr int stride = ew_threads / G::tile_k;
    const int stream = kc / SHAPE_HIDDEN;
    const int offset = static_cast<int>(threadIdx.x) % G::tile_k;
    const int token0 = static_cast<int>(threadIdx.x) / G::tile_k;
#pragma unroll
    for (int step = 0; step < steps; ++step) {
        const int token = token0 + step * stride;
        const float scaled = (value[step] * scales[token * kStreams + stream]) * gain;
        const __nv_bfloat16 high = __float2bfloat16(scaled);
        const int at = token * G::tile_k + offset;
        a_hi[at] = high;
        if (G::terms == 2 && a_lo != nullptr) {
            a_lo[at] = __float2bfloat16(scaled - __bfloat162float(high));
        }
    }
}

template <class G>
__device__ __forceinline__ void variant_down(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mix_down, __nv_bfloat16 *a_hi,
    __nv_bfloat16 *a_lo, __nv_bfloat16 *b_tile, __nv_bfloat16 *mixv_hi,
    __nv_bfloat16 *mixv_lo, const float *scales, int base, int live, int warp,
    int group, int quad) {
    const float divisor = static_cast<float>(kStreams);
    for (int row0 = 0; row0 < SHAPE_LOWRANK; row0 += G::down_rows) {
        float acc[G::down_tiles][G::m_tiles][4];
#pragma unroll
        for (int tile = 0; tile < G::down_tiles; ++tile) {
#pragma unroll
            for (int m = 0; m < G::m_tiles; ++m) {
#pragma unroll
                for (int value = 0; value < 4; ++value) {
                    acc[tile][m][value] = 0.0f;
                }
            }
        }
        uint4 raw[G::chunks_max];
        float act_value[kActSlots];
        float act_gain = 1.0f;
        fetch_chunks<G>(mix_down, SHAPE_HYPER, row0, 0, G::down_rows, -1, 0, raw);
        act_fetch<G>(hyper_input, norm_weight, base, live, 0, act_value, &act_gain);
        for (int kc = 0; kc < SHAPE_HYPER; kc += G::tile_k) {
            __syncthreads();
            act_store<G>(act_value, act_gain, scales, a_hi, a_lo, kc);
            store_chunks<G>(b_tile, raw, G::down_rows);
            __syncthreads();
            const int next = kc + G::tile_k;
            if (next < SHAPE_HYPER) {
                fetch_chunks<G>(mix_down, SHAPE_HYPER, row0, next, G::down_rows, -1,
                                0, raw);
                act_fetch<G>(hyper_input, norm_weight, base, live, next, act_value,
                             &act_gain);
            }
#pragma unroll
            for (int half = 0; half < G::tile_k / 16; ++half) {
                const int k_low = half * 16 + 2 * quad;
                uint32_t high[G::m_tiles][4];
                uint32_t low[G::m_tiles][4];
#pragma unroll
                for (int m = 0; m < G::m_tiles; ++m) {
                    a_words(a_hi, G::tile_k, m, group, k_low, high[m]);
                    if (G::terms == 2) {
                        a_words(a_lo, G::tile_k, m, group, k_low, low[m]);
                    }
                }
                const __nv_bfloat16 *rows =
                    b_tile + warp * G::down_tiles * 8 * G::slab;
#pragma unroll
                for (int tile = 0; tile < G::down_tiles; ++tile) {
                    const __nv_bfloat16 *b_row =
                        rows + (tile * 8 + group) * G::slab;
                    const uint32_t b0 = pair_at(b_row, k_low);
                    const uint32_t b1 = pair_at(b_row, k_low + 8);
#pragma unroll
                    for (int m = 0; m < G::m_tiles; ++m) {
                        hm_mma(acc[tile][m], high[m], b0, b1);
                        if (G::terms == 2) {
                            hm_mma(acc[tile][m], low[m], b0, b1);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int tile = 0; tile < G::down_tiles; ++tile) {
            const int column = warp * G::down_tiles * 8 + tile * 8 + 2 * quad;
#pragma unroll
            for (int m = 0; m < G::m_tiles; ++m) {
                const int low_token = m * 16 + group;
                const int high_token = low_token + 8;
#pragma unroll
                for (int value = 0; value < 2; ++value) {
                    const int at = column + value;
                    const float first = ew_activate(acc[tile][m][value] / divisor,
                                                    activation_silu);
                    const float second =
                        ew_activate(acc[tile][m][value + 2] / divisor,
                                    activation_silu);
                    const __nv_bfloat16 first_high = __float2bfloat16(first);
                    const __nv_bfloat16 second_high = __float2bfloat16(second);
                    if (low_token < live) {
                        mixv_hi[low_token * SHAPE_LOWRANK + at] = first_high;
                        if (G::terms == 2) {
                            mixv_lo[low_token * SHAPE_LOWRANK + at] =
                                __float2bfloat16(first -
                                                 __bfloat162float(first_high));
                        }
                    }
                    if (high_token < live) {
                        mixv_hi[high_token * SHAPE_LOWRANK + at] = second_high;
                        if (G::terms == 2) {
                            mixv_lo[high_token * SHAPE_LOWRANK + at] =
                                __float2bfloat16(second -
                                                 __bfloat162float(second_high));
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
}

template <class G>
__device__ __forceinline__ void variant_up(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mix_up, float *__restrict__ mixed,
    const __nv_bfloat16 *mixv_hi, const __nv_bfloat16 *mixv_lo,
    __nv_bfloat16 *b_tile, const float *scales, int base, int live, int warp,
    int group, int quad) {
    const int column0 = warp * G::up_width;
    const float divisor = static_cast<float>(kStreams);
    for (int h0 = 0; h0 < SHAPE_HIDDEN; h0 += G::up_columns) {
        float acc[G::up_tiles][G::m_tiles][4];
#pragma unroll
        for (int tile = 0; tile < G::up_tiles; ++tile) {
#pragma unroll
            for (int m = 0; m < G::m_tiles; ++m) {
#pragma unroll
                for (int value = 0; value < 4; ++value) {
                    acc[tile][m][value] = 0.0f;
                }
            }
        }
        uint4 raw[G::chunks_max];
        fetch_chunks<G>(mix_up, SHAPE_LOWRANK, 0, 0, G::up_rows, h0, SHAPE_HIDDEN, raw);
        for (int kc = 0; kc < SHAPE_LOWRANK; kc += G::tile_k) {
            __syncthreads();
            store_chunks<G>(b_tile, raw, G::up_rows);
            __syncthreads();
            const int next = kc + G::tile_k;
            if (next < SHAPE_LOWRANK) {
                fetch_chunks<G>(mix_up, SHAPE_LOWRANK, 0, next, G::up_rows, h0,
                                SHAPE_HIDDEN, raw);
            }
#pragma unroll
            for (int half = 0; half < G::tile_k / 16; ++half) {
                const int k_low = half * 16 + 2 * quad;
                uint32_t high[G::m_tiles][4];
                uint32_t low[G::m_tiles][4];
#pragma unroll
                for (int m = 0; m < G::m_tiles; ++m) {
                    a_words(mixv_hi, SHAPE_LOWRANK, m, group, kc + k_low, high[m]);
                    if (G::terms == 2) {
                        a_words(mixv_lo, SHAPE_LOWRANK, m, group, kc + k_low,
                                low[m]);
                    }
                }
#pragma unroll
                for (int tile = 0; tile < G::up_tiles; ++tile) {
                    const int n = tile * G::up_columns + column0 + group;
                    const __nv_bfloat16 *b_row = b_tile + n * G::slab;
                    const uint32_t b0 = pair_at(b_row, k_low);
                    const uint32_t b1 = pair_at(b_row, k_low + 8);
#pragma unroll
                    for (int m = 0; m < G::m_tiles; ++m) {
                        hm_mma(acc[tile][m], high[m], b0, b1);
                        if (G::terms == 2) {
                            hm_mma(acc[tile][m], low[m], b0, b1);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < G::m_tiles; ++m) {
            const int low_token = m * 16 + group;
            const int high_token = low_token + 8;
#pragma unroll
            for (int value = 0; value < 2; ++value) {
                const int column = h0 + column0 + 2 * quad + value;
                float low_total = 0.0f;
                float high_total = 0.0f;
#pragma unroll
                for (int tile = 0; tile < G::up_tiles; ++tile) {
                    const long g = static_cast<long>(tile) * SHAPE_HIDDEN + column;
                    const float gain = 1.0f + ew_hc_weight(norm_weight[g]);
                    if (low_token < live) {
                        const float normed =
                            hyper_input[static_cast<long>(base + low_token) *
                                        SHAPE_HYPER + g] *
                            scales[low_token * kStreams + tile] * gain;
                        low_total += ew_sigmoid(acc[tile][m][value]) * normed;
                    }
                    if (high_token < live) {
                        const float normed =
                            hyper_input[static_cast<long>(base + high_token) *
                                        SHAPE_HYPER + g] *
                            scales[high_token * kStreams + tile] * gain;
                        high_total +=
                            ew_sigmoid(acc[tile][m][value + 2]) * normed;
                    }
                }
                if (low_token < live) {
                    mixed[static_cast<long>(base + low_token) * SHAPE_HIDDEN +
                          column] = low_total / divisor;
                }
                if (high_token < live) {
                    mixed[static_cast<long>(base + high_token) * SHAPE_HIDDEN +
                          column] = high_total / divisor;
                }
            }
        }
    }
}

template <class G>
__device__ __forceinline__ void variant_inject(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ inject_weight,
    float *__restrict__ injection, float *a_tile, const float *scales,
    int base, int live) {
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    constexpr int inject_k = G::inject_k;
    for (int m = 0; m < G::tokens; m += 16) {
        float total[16];
#pragma unroll
        for (int token = 0; token < 16; ++token) {
            total[token] = 0.0f;
        }
        for (int kc = 0; kc < SHAPE_HYPER; kc += inject_k) {
            __syncthreads();
            for (int index = static_cast<int>(threadIdx.x); index < 16 * inject_k;
                 index += ew_threads) {
                const int token = m + index / inject_k;
                const int offset = index % inject_k;
                const long column = static_cast<long>(kc) + offset;
                const int stream = static_cast<int>(column / SHAPE_HIDDEN);
                float staged = 0.0f;
                if (token < live) {
                    staged = hyper_input[static_cast<long>(base + token) * SHAPE_HYPER +
                                         column] *
                             scales[token * kStreams + stream] *
                             (1.0f + ew_hc_weight(norm_weight[column]));
                }
                a_tile[index] = staged;
            }
            __syncthreads();
            if (warp < kStreams) {
                const __nv_bfloat16 *weights =
                    inject_weight + static_cast<long>(warp) * SHAPE_HYPER + kc;
#pragma unroll
                for (int step = 0; step < inject_k / ew_warp; ++step) {
                    const int k = step * ew_warp + lane;
                    const float weight = ew_hc_weight(weights[k]);
#pragma unroll
                    for (int token = 0; token < 16; ++token) {
                        total[token] += a_tile[token * inject_k + k] * weight;
                    }
                }
            }
        }
        if (warp < kStreams) {
#pragma unroll
            for (int token = 0; token < 16; ++token) {
                const float reduced = ew_warp_sum(total[token]);
                if (lane == 0 && m + token < live) {
                    injection[static_cast<long>(base + m + token) * kStreams +
                              warp] =
                        2.0f * ew_sigmoid(reduced / static_cast<float>(kStreams));
                }
            }
        }
    }
}

template <int TOKENS, int TILE_K, bool MIXV_GLOBAL, int BLOCKS, bool SPLIT>
__global__ void __launch_bounds__(ew_threads, BLOCKS)
hyper_variant(const float *__restrict__ hyper_input,
              const __nv_bfloat16 *__restrict__ norm_weight,
              const __nv_bfloat16 *__restrict__ mix_down,
              const __nv_bfloat16 *__restrict__ mix_up,
              const __nv_bfloat16 *__restrict__ inject_weight,
              float *__restrict__ mixed, float *__restrict__ injection,
              __nv_bfloat16 *__restrict__ mixv_scratch, int tokens) {
    using G = Geo<TOKENS, TILE_K, MIXV_GLOBAL, BLOCKS, SPLIT>;
    extern __shared__ float shared[];

    const int base = static_cast<int>(blockIdx.x) * G::tokens;
    const int live = ew_min_int(G::tokens, tokens - base);
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const int group = lane / 4;
    const int quad = lane % 4;

    float *const b_tile = shared;
    float *const scales = b_tile + G::b_rows * G::slab / 2;
    float *const red = scales + G::tokens * kStreams;
    __nv_bfloat16 *const a_hi =
        reinterpret_cast<__nv_bfloat16 *>(red + ew_scratch);
    __nv_bfloat16 *const a_lo = a_hi + G::tokens * G::tile_k;
    __nv_bfloat16 *const shared_mixv_hi =
        a_hi + G::terms * G::tokens * G::tile_k;
    __nv_bfloat16 *const shared_mixv_lo =
        shared_mixv_hi + G::tokens * SHAPE_LOWRANK;
    __nv_bfloat16 *const mixv_hi =
        MIXV_GLOBAL ? mixv_scratch +
                          static_cast<long>(blockIdx.x) * G::tokens * SHAPE_LOWRANK
                    : shared_mixv_hi;
    __nv_bfloat16 *const mixv_lo =
        MIXV_GLOBAL
            ? mixv_scratch +
                  (static_cast<long>(gridDim.x) + blockIdx.x) * G::tokens * SHAPE_LOWRANK
            : shared_mixv_lo;

    for (int round = 0; round < G::tokens * kStreams / ew_warps; ++round) {
        const int pair = round * ew_warps + warp;
        const int token = pair / kStreams;
        const int stream = pair % kStreams;
        float sum_squares = 0.0f;
        if (token < live) {
            const float *row = hyper_input +
                               static_cast<long>(base + token) * SHAPE_HYPER +
                               static_cast<long>(stream) * SHAPE_HIDDEN;
            for (int i = lane; i < SHAPE_HIDDEN; i += ew_warp) {
                const float value = row[i];
                sum_squares += value * value;
            }
        }
        const float total = ew_warp_sum(sum_squares);
        const float mean = total / static_cast<float>(SHAPE_HIDDEN);
        if (lane == 0) {
            scales[token * kStreams + stream] = 1.0f / sqrtf(mean + kEps);
        }
    }
    __syncthreads();

    __nv_bfloat16 *const weights =
        reinterpret_cast<__nv_bfloat16 *>(b_tile);
    variant_down<G>(hyper_input, norm_weight, mix_down, a_hi, a_lo, weights,
                    mixv_hi, mixv_lo, scales, base, live, warp, group, quad);
    variant_up<G>(hyper_input, norm_weight, mix_up, mixed, mixv_hi, mixv_lo,
                  weights, scales, base, live, warp, group, quad);
    if (inject_weight != nullptr) {
        variant_inject<G>(hyper_input, norm_weight, inject_weight, injection,
                          b_tile, scales, base, live);
    }
}

// ---------------------------------------------------------------------------
// Host side.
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

// `ew_hyper_mma_single_bf16`'s request, arithmetic identical to
// `hyperMmaSingleSharedBytes` in `kernels/elementwise.zig`.
constexpr size_t kSingleShared =
    static_cast<size_t>(hm_down_rows) * hm_slab_stride * sizeof(uint16_t) +
    hs_tokens * kStreams * sizeof(float) + ew_scratch * sizeof(float) +
    hs_tokens * hm_tile_k * sizeof(uint16_t) +
    hs_tokens * kLowrank * sizeof(uint16_t);

// The same launch with the injection phase switched off, so the phase that
// differs between the two kernels can be found rather than guessed.
void launch_shipped_noinject() {
    constexpr int blocks = (kTokens + hm_tokens - 1) / hm_tokens;
    ew_hyper_mma_bf16<<<blocks, ew_threads, kShippedShared>>>(
        g_input, g_norm, g_down, g_up, nullptr, g_mixed_ref, g_inject_ref,
        kTokens, kHidden, kStreams, kLowrank, kEps);
}

void launch_shipped() {
    constexpr int blocks = (kTokens + hm_tokens - 1) / hm_tokens;
    ew_hyper_mma_bf16<<<blocks, ew_threads, kShippedShared>>>(
        g_input, g_norm, g_down, g_up, g_inject, g_mixed_ref, g_inject_ref,
        kTokens, kHidden, kStreams, kLowrank, kEps);
}

struct Report {
    const char *name;
    int blocks_per_sm;
    double ms;
};

// How a row's output compares with the reference row's: a byte count, and the
// largest |Delta| among the values that differ. A row whose arithmetic is the
// shipped kernel's own must read `0 differ`; a row that rounds differently
// owes a number here (`DEVICE-REGIONS.md` §7 quotes 9.35e-5 for the one-term
// form).
struct Compare {
    size_t differ;
    double worst;
    size_t inject_differ;
};

Compare compare_outputs() {
    std::vector<float> ref(static_cast<size_t>(kTokens) * kHidden);
    std::vector<float> out(ref.size());
    CHECK(cudaMemcpy(ref.data(), g_mixed_ref, ref.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(out.data(), g_mixed_out, out.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    size_t differ = 0;
    double worst = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (std::memcmp(&ref[i], &out[i], sizeof(float)) != 0) {
            ++differ;
            worst = std::max(worst, std::fabs(static_cast<double>(ref[i]) -
                                              static_cast<double>(out[i])));
        }
    }
    std::vector<float> inject_ref(kTokens * kStreams);
    std::vector<float> inject_out(kTokens * kStreams);
    CHECK(cudaMemcpy(inject_ref.data(), g_inject_ref,
                     inject_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(inject_out.data(), g_inject_out,
                     inject_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    size_t inject_differ = 0;
    for (size_t i = 0; i < inject_ref.size(); ++i) {
        if (std::memcmp(&inject_ref[i], &inject_out[i], sizeof(float)) != 0) {
            ++inject_differ;
        }
    }
    return Compare{differ, worst, inject_differ};
}

template <int TOKENS, int TILE_K, bool MIXV_GLOBAL, int BLOCKS, bool SPLIT = true>
Report run_variant(const char *name, int iterations) {
    using G = Geo<TOKENS, TILE_K, MIXV_GLOBAL, BLOCKS, SPLIT>;
    auto launch = [] {
        constexpr int blocks = (kTokens + G::tokens - 1) / G::tokens;
        hyper_variant<TOKENS, TILE_K, MIXV_GLOBAL, BLOCKS, SPLIT>
            <<<blocks, ew_threads, G::shared>>>(
                g_input, g_norm, g_down, g_up, g_inject, g_mixed_out,
                g_inject_out, g_mixv_global, kTokens);
    };
    const bool needs_opt_in = G::shared > 48 * 1024;
    if (needs_opt_in) {
        CHECK(cudaFuncSetAttribute(
            hyper_variant<TOKENS, TILE_K, MIXV_GLOBAL, BLOCKS, SPLIT>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(G::shared)));
    }
    // Correctness first: same products, same order, so this is an equality.
    CHECK(cudaMemset(g_mixed_out, 0, sizeof(float) * kTokens * kHidden));
    CHECK(cudaMemset(g_inject_out, 0, sizeof(float) * kTokens * kStreams));
    launch();
    CHECK(cudaDeviceSynchronize());
    const Compare compared = compare_outputs();

    int blocks_per_sm = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm,
        hyper_variant<TOKENS, TILE_K, MIXV_GLOBAL, BLOCKS, SPLIT>, ew_threads,
        static_cast<int>(G::shared)));
    const double ms = time_launches(launch, iterations);
    std::printf(
        "%-24s T=%-3d K=%-3d %s mixv=%-6s shared %6d B  %d blk/SM  %8.3f ms  "
        "%6.2f TF  mixed %zu differ (worst %.3g)  inject %zu differ\n",
        name, G::tokens, G::tile_k, SPLIT ? "split " : "single",
        MIXV_GLOBAL ? "global" : "shared",
        G::shared, blocks_per_sm, ms, kLaunchFlops / (ms * 1e9), compared.differ,
        compared.worst, compared.inject_differ);
    return Report{name, blocks_per_sm, ms};
}

// An entry point of `elementwise.cu` itself, launched exactly as
// `kernels/elementwise.zig` launches it: `ceil(tokens / tile)` blocks, 256
// threads, its own dynamic shared request. The rows above price a shape through
// a parameterised copy; these rows are the kernels the engine can bind, so
// their `ms` is the number an arm changes and their `worst` is the arithmetic
// difference a KLD arm is reading.
template <typename Entry, typename Launch>
Report run_real(const char *name, Entry entry, int shared, Launch launch,
                 int iterations) {
    if (shared > 48 * 1024) {
        CHECK(cudaFuncSetAttribute(entry,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   shared));
    }
    CHECK(cudaMemset(g_mixed_out, 0, sizeof(float) * kTokens * kHidden));
    CHECK(cudaMemset(g_inject_out, 0, sizeof(float) * kTokens * kStreams));
    launch();
    CHECK(cudaDeviceSynchronize());
    const Compare compared = compare_outputs();

    int blocks_per_sm = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, entry,
                                                       ew_threads, shared));
    const double ms = time_launches(launch, iterations);
    std::printf(
        "%-24s kernel                       shared %6d B  %d blk/SM  %8.3f "
        "ms  %6.2f TF  mixed %zu differ (worst %.3g)  inject %zu differ\n",
        name, shared, blocks_per_sm, ms, kLaunchFlops / (ms * 1e9),
        compared.differ, compared.worst, compared.inject_differ);
    return Report{name, blocks_per_sm, ms};
}

} // namespace

int main(int argc, char **argv) {
    const int iterations = argc > 1 ? std::atoi(argv[1]) : 50;
    // `--dump <path>` writes the shipped kernel's `mixed` and `injection`
    // outputs, so the same harness run before and after a change proves the
    // outputs are byte-identical across the port and across compilations.
    const char *dump = nullptr;
    if (argc > 3 && std::strcmp(argv[2], "--dump") == 0) {
        dump = argv[3];
    }
    uint32_t state = 0x12345678u;

    std::vector<float> input(static_cast<size_t>(kTokens) * kHyper);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = uniform(&state);
    }
    std::vector<__nv_bfloat16> norm(kHyper);
    for (size_t i = 0; i < norm.size(); ++i) {
        norm[i] = to_bf16(0.02f * uniform(&state));
    }
    const float down_scale = 1.0f / std::sqrt(static_cast<float>(kHyper));
    std::vector<__nv_bfloat16> down(static_cast<size_t>(kLowrank) * kHyper);
    for (size_t i = 0; i < down.size(); ++i) {
        down[i] = to_bf16(uniform(&state) * down_scale);
    }
    const float up_scale = 1.0f / std::sqrt(static_cast<float>(kLowrank));
    std::vector<__nv_bfloat16> up(static_cast<size_t>(kStreams) * kHidden *
                                  kLowrank);
    for (size_t i = 0; i < up.size(); ++i) {
        up[i] = to_bf16(uniform(&state) * up_scale);
    }
    std::vector<__nv_bfloat16> inject(static_cast<size_t>(kStreams) * kHyper);
    for (size_t i = 0; i < inject.size(); ++i) {
        inject[i] = to_bf16(uniform(&state) * 0.1f);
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
    // Enough for a global low-rank scratch: one region of `tokens x lowrank`
    // per block for each of the two terms.
    CHECK(cudaMalloc(&g_mixv_global,
                     2 * static_cast<size_t>(kTokens) * kLowrank *
                         sizeof(__nv_bfloat16)));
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

    CHECK(cudaFuncSetAttribute(ew_hyper_mma_bf16,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(kShippedShared)));
#if CARVEOUT
    // The driver picks a shared-memory carveout per function; asking for the
    // whole 100 KiB is what makes two 43,300 B blocks resident rather than
    // whatever the default lands on.
    CHECK(cudaFuncSetAttribute(ew_hyper_mma_bf16,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               100));
#endif

    int device = 0;
    cudaDeviceProp properties{};
    CHECK(cudaGetDevice(&device));
    CHECK(cudaGetDeviceProperties(&properties, device));
    std::printf("device %s, %d SMs, %d B shared/SM, %d B shared/block opt-in, "
                "%d threads/SM, %d regs/SM\n",
                properties.name, properties.multiProcessorCount,
                static_cast<int>(properties.sharedMemPerMultiprocessor),
                static_cast<int>(properties.sharedMemPerBlockOptin),
                properties.maxThreadsPerMultiProcessor,
                properties.regsPerMultiprocessor);

    // The reference: the shipped kernel, whose output every variant must equal.
    CHECK(cudaMemset(g_mixed_ref, 0, sizeof(float) * kTokens * kHidden));
    CHECK(cudaMemset(g_inject_ref, 0, sizeof(float) * kTokens * kStreams));
    launch_shipped();
    CHECK(cudaDeviceSynchronize());
    if (dump != nullptr) {
        std::vector<float> mixed(static_cast<size_t>(kTokens) * kHidden);
        std::vector<float> inject(kTokens * kStreams);
        CHECK(cudaMemcpy(mixed.data(), g_mixed_ref, mixed.size() * sizeof(float),
                         cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(inject.data(), g_inject_ref,
                         inject.size() * sizeof(float), cudaMemcpyDeviceToHost));
        FILE *mixed_file = std::fopen((std::string(dump) + "-mixed.bin").c_str(), "wb");
        FILE *inject_file = std::fopen((std::string(dump) + "-inject.bin").c_str(), "wb");
        if (mixed_file == nullptr || inject_file == nullptr) {
            std::fprintf(stderr, "hyper-occupancy: cannot write %s\n", dump);
            return 1;
        }
        std::fwrite(mixed.data(), sizeof(float), mixed.size(), mixed_file);
        std::fwrite(inject.data(), sizeof(float), inject.size(), inject_file);
        std::fclose(mixed_file);
        std::fclose(inject_file);
        std::printf("dumped %s-{mixed,inject}.bin (%zu + %zu f32)\n", dump,
                    mixed.size(), inject.size());
    }
    {
        int blocks_per_sm = 0;
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, ew_hyper_mma_bf16, ew_threads,
            static_cast<int>(kShippedShared)));
        const double ms = time_launches(launch_shipped, iterations);
        std::printf(
            "%-22s T=%-3d K=%-3d mixv=%-6s shared %6zu B  %d blk/SM  %8.3f ms  "
            "%6.2f TF  (reference)\n",
            "shipped", hm_tokens, hm_tile_k, "shared", kShippedShared,
            blocks_per_sm, ms, kLaunchFlops / (ms * 1e9));
    }

    // The control: the same geometry through the parameterised body. It must
    // reproduce the shipped kernel byte for byte, which is what licenses every
    // other row.
    {
        const double ms = time_launches(launch_shipped_noinject, iterations);
        std::printf("shipped, no inject    %8.3f ms\n", ms);
    }
    // The control: today's shipped shape through the parameterised body. Must be
    // `0 differ` against the reference row above, which is what licenses the
    // rest of the matrix.
    run_variant<16, 32, false, 2>("control (shipped shape)", iterations);
    // Where the 20,480 B of `mixv` goes, at today's token tile.
    run_variant<16, 32, true, 2>("M16 mixv global, 2 blk", iterations);
    run_variant<16, 32, true, 4>("M16 mixv global, 4 blk", iterations);
    // M=32: the `1/M` lever. Shared cannot hold it (71,204 B, one resident
    // block); the global scratch can, at 5.24 MB of VRAM at a 4,096 walk.
    run_variant<32, 32, false, 2>("M32 mixv shared (1 blk)", iterations);
    run_variant<32, 32, true, 2>("M32 mixv global, 2 blk", iterations);
    run_variant<32, 32, true, 4>("M32 mixv global, 4 blk", iterations);
    run_variant<64, 32, true, 2>("M64 mixv global, 2 blk", iterations);
    // The hi/lo split priced: one term halves the issued FLOPs *and* halves
    // `mixv` and the activation staging, which is what makes M=32 fit two
    // resident blocks without a global scratch. It is a different arithmetic
    // and owes KLD; this row only says what it is worth.
    run_variant<16, 32, false, 2, false>("M16 single term", iterations);
    run_variant<32, 32, false, 2, false>("M32 single term", iterations);
    run_variant<32, 32, true, 3, false>("M32 single term + glob", iterations);

    // The one-term arm as a kernel the engine can bind (`INFERNO_HYPER_SINGLE`),
    // priced through its own entry point rather than the copy above. The shipped
    // kernel runs first so the arm's `worst` is against a reference re-timed on
    // this run and not against a number from an earlier one.
    {
        auto launch_mma = [] {
            constexpr int blocks = (kTokens + hm_tokens - 1) / hm_tokens;
            ew_hyper_mma_bf16<<<blocks, ew_threads, kShippedShared>>>(
                g_input, g_norm, g_down, g_up, g_inject, g_mixed_out,
                g_inject_out, kTokens, kHidden, kStreams, kLowrank, kEps);
        };
        run_real("two-term kernel (shipped)", ew_hyper_mma_bf16,
                 static_cast<int>(kShippedShared), launch_mma, iterations);
    }
    {
        auto launch_single = [] {
            constexpr int blocks = (kTokens + hs_tokens - 1) / hs_tokens;
            ew_hyper_mma_single_bf16<<<blocks, ew_threads, kSingleShared>>>(
                g_input, g_norm, g_down, g_up, g_inject, g_mixed_out,
                g_inject_out, kTokens, kHidden, kStreams, kLowrank, kEps);
        };
        run_real("one-term kernel (arm)", ew_hyper_mma_single_bf16,
                 static_cast<int>(kSingleShared), launch_single, iterations);
    }

    // The shipped kernel a second time, at the end, so a first-arm penalty
    // (clock ramp, carveout decision) cannot be mistaken for a code difference.
    {
        int blocks_per_sm = 0;
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, ew_hyper_mma_bf16, ew_threads,
            static_cast<int>(kShippedShared)));
        const double ms = time_launches(launch_shipped, iterations);
        std::printf(
            "%-22s T=%-3d K=%-3d mixv=%-6s shared %6zu B  %d blk/SM  %8.3f ms  "
            "%6.2f TF  (reference, re-timed)\n",
            "shipped again", hm_tokens, hm_tile_k, "shared", kShippedShared,
            blocks_per_sm, ms, kLaunchFlops / (ms * 1e9));
    }

    CHECK(cudaFree(g_input));
    CHECK(cudaFree(g_norm));
    CHECK(cudaFree(g_down));
    CHECK(cudaFree(g_up));
    CHECK(cudaFree(g_inject));
    CHECK(cudaFree(g_mixed_ref));
    CHECK(cudaFree(g_mixed_out));
    CHECK(cudaFree(g_inject_ref));
    CHECK(cudaFree(g_inject_out));
    CHECK(cudaFree(g_mixv_global));
    return 0;
}
