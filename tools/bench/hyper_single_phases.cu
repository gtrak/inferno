// What the shipped one-term hyper block (`ew_hyper_mma_single_bf16`, M = 32)
// spends its 2.19 ms at a 2,048-token launch on, and what two candidate fixes
// are worth. The engine's own entry point is the reference; every arm below is
// the same block with one template switch and is checked **byte for byte**
// against that reference before its time is quoted.
//
// The two arms come from the ncu counters on the shipped kernel at this shape
// (`ncu --section SourceCounters,MemoryWorkloadAnalysis`):
//
//   PAD     the staged activation `a` (32 bf16 = 16 banks) and the low-rank
//           vector `mixv` (320 bf16 = 160 banks, i.e. 0 mod 32) are read as
//           A/B fragments by eight rows a warp, so 37.5 M of the kernel's
//           62.1 M shared wavefronts are bank conflicts, 30.8 M of them on the
//           fragment reads. `b_tile` already carries the +8 bf16 pad that
//           fixed exactly this; these two do not.
//   VEC     the injection phase stages the whole 16 x 320 tile with one 4 B
//           global load per element, 30 instructions and an exposed L2 latency
//           per element; it is 24 % of the kernel's stall samples for 0.6 % of
//           its arithmetic. The same values, staged four columns at a time.
//   NOINJ   an ablation, not a candidate: the injection phase deleted, so its
//           share can be checked against the counter attribution. Wrong answer
//           on purpose.
//
// Build:
//   nvcc -gencode arch=compute_120a,code=sm_120a -O3 -D__CUDA_ARCH_SPECIFIC__ \
//        -Xptxas -v -o hyper_single_phases hyper_single_phases.cu
// Run:
//   tools/gpu-lock.sh .../hyper_single_phases [iterations]

#include <algorithm>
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
#define BENCH_TOKENS 2048
#endif
constexpr int kTokens = BENCH_TOKENS;
constexpr int kHyper = kStreams * kHidden;
constexpr float kEps = 1e-6f;

// `ew_hyper_mma_single_bf16`'s shared request, arithmetic identical to
// `hyperMmaSingleSharedBytes` in `kernels/elementwise.zig`.
constexpr size_t kSingleShared =
    static_cast<size_t>(hm_down_rows) * hm_slab_stride * sizeof(uint16_t) +
    hs_tokens * kStreams * sizeof(float) + ew_scratch * sizeof(float) +
    hs_tokens * hm_tile_k * sizeof(uint16_t) +
    hs_tokens * kLowrank * sizeof(uint16_t);

// `ew_hyper_mma_single_layout_bf16`'s request, arithmetic identical to
// `hyperMmaSingleLayoutSharedBytes` in `kernels/elementwise.zig`: the same
// layout with `hs_pad` bf16 on every row of `a` and of `mixv`.
constexpr size_t kSingleLayoutShared =
    static_cast<size_t>(hm_down_rows) * hm_slab_stride * sizeof(uint16_t) +
    hs_tokens * kStreams * sizeof(float) + ew_scratch * sizeof(float) +
    hs_tokens * (hm_tile_k + hs_pad) * sizeof(uint16_t) +
    hs_tokens * (kLowrank + hs_pad) * sizeof(uint16_t);

// `ew_hyper_mma_single_fused_bf16`'s request is the layout block's: its
// injection running sum lives in the `injection` output, so no shared is added
// (a second buffer would break the 2-block occupancy bound of 50,176 B).
constexpr size_t kSingleFusedShared = kSingleLayoutShared;

// The pad both arms use, and the reason it is eight: a `STS.128` and a 16 B
// shared load need a 16 B boundary, and 4 bf16 is 8 B, so the stride step is
// eight bf16 (16 B). `hm_slab_stride` is `hm_tile_k + 8` for the same reason.
constexpr int kPad = 8;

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
// The fused arm's outputs, kept host-side so the prefetch arm can be checked
// byte against them (the prefetch moves loads only).
std::vector<float> g_fused_mixed_keep;
std::vector<float> g_fused_inject_keep;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "hyper-single-phases: line %d %s: %s\n", line,
                     what, cudaGetErrorString(status));
        std::exit(1);
    }
}

#define CHECK(call) check((call), #call, __LINE__)

void keep_fused_outputs() {
    g_fused_mixed_keep.resize(static_cast<size_t>(kTokens) * kHidden);
    g_fused_inject_keep.resize(static_cast<size_t>(kTokens) * kStreams);
    CHECK(cudaMemcpy(g_fused_mixed_keep.data(), g_mixed_out,
                     g_fused_mixed_keep.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(g_fused_inject_keep.data(), g_inject_out,
                     g_fused_inject_keep.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
}

void compare_against_fused(const char *label) {
    std::vector<float> mixed(g_fused_mixed_keep.size());
    std::vector<float> inject(g_fused_inject_keep.size());
    CHECK(cudaMemcpy(mixed.data(), g_mixed_out, mixed.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(inject.data(), g_inject_out,
                     inject.size() * sizeof(float), cudaMemcpyDeviceToHost));
    size_t mixed_differ = 0;
    size_t inject_differ = 0;
    for (size_t i = 0; i < mixed.size(); ++i) {
        if (std::memcmp(&mixed[i], &g_fused_mixed_keep[i], sizeof(float)) !=
            0) {
            mixed_differ += 1;
        }
    }
    for (size_t i = 0; i < inject.size(); ++i) {
        if (std::memcmp(&inject[i], &g_fused_inject_keep[i], sizeof(float)) !=
            0) {
            inject_differ += 1;
        }
    }
    std::printf("%-26s vs fused: mixed %zu differ, inject %zu differ\n", label,
                mixed_differ, inject_differ);
}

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

__nv_bfloat16 to_bf16(float value) {
    return __float2bfloat16(value);
}

// `a`'s row stride: the shipped one is `hm_tile_k` bf16 = 64 B = 16 banks, so
// the eight rows a warp's A fragments read start at banks 0, 16, 0, 16, ... and
// collide four ways.
template <int PAD>
__device__ __forceinline__ constexpr int bench_a_stride() {
    return PAD ? hm_tile_k + kPad : hm_tile_k;
}

// `mixv`'s row stride: the shipped one is `lowrank` bf16 = 640 B = 160 banks,
// and 160 mod 32 is 0, so all eight rows start at the same bank.
template <int PAD>
__device__ __forceinline__ constexpr int bench_mixv_stride() {
    return PAD ? kLowrank + kPad : kLowrank;
}

template <int PAD>
__device__ __forceinline__ int bench_mixv_stride_rt(int lowrank) {
    return PAD ? lowrank + kPad : lowrank;
}

__device__ __forceinline__ void bench_activation_fetch(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight, int base, int live,
    int hyper, int kc, HsActivation *into) {
    const int offset = static_cast<int>(threadIdx.x) % hm_tile_k;
    const int token0 = static_cast<int>(threadIdx.x) / hm_tile_k;
    into->gain = 1.0f + ew_hc_weight(norm_weight[kc + offset]);
#pragma unroll
    for (int step = 0; step < hs_act_steps; ++step) {
        const int token = token0 + step * hs_act_stride;
        into->value[step] =
            token < live
                ? hyper_input[static_cast<long>(base + token) * hyper + kc +
                              offset]
                : 0.0f;
    }
}

template <int PAD>
__device__ __forceinline__ void bench_activation_store(
    const HsActivation &from, const float *__restrict__ scales,
    __nv_bfloat16 *a, int hidden, int kc, int streams) {
    const int stream = kc / hidden;
    const int offset = static_cast<int>(threadIdx.x) % hm_tile_k;
    const int token0 = static_cast<int>(threadIdx.x) / hm_tile_k;
#pragma unroll
    for (int step = 0; step < hs_act_steps; ++step) {
        const int token = token0 + step * hs_act_stride;
        const float scaled =
            (from.value[step] * scales[token * streams + stream]) * from.gain;
        a[token * bench_a_stride<PAD>() + offset] =
            __float2bfloat16(scaled);
    }
}

template <int PAD>
__device__ __forceinline__ void bench_down(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mix_down, __nv_bfloat16 *a,
    __nv_bfloat16 *b_tile, __nv_bfloat16 *mixv, const float *scales, int base,
    int live, int hyper, int hidden, int streams, int lowrank, int warp,
    int group, int quad) {
    const float divisor = static_cast<float>(streams);
    const int mv_stride = bench_mixv_stride_rt<PAD>(lowrank);
    for (int row0 = 0; row0 < lowrank; row0 += hm_down_rows) {
        float acc[hm_down_tiles][hs_m_tiles][4];
#pragma unroll
        for (int tile = 0; tile < hm_down_tiles; ++tile) {
#pragma unroll
            for (int m = 0; m < hs_m_tiles; ++m) {
#pragma unroll
                for (int value = 0; value < 4; ++value) {
                    acc[tile][m][value] = 0.0f;
                }
            }
        }
        uint4 raw[hm_chunks_down];
        hm_fetch_down(mix_down, row0, 0, hyper, raw);
        HsActivation activation;
        bench_activation_fetch(hyper_input, norm_weight, base, live, hyper, 0,
                              &activation);
        for (int kc = 0; kc < hyper; kc += hm_tile_k) {
            __syncthreads();
            bench_activation_store<PAD>(activation, scales, a, hidden, kc,
                       streams);
            hm_store_slab(b_tile, raw, hm_chunks_down, hm_tile_k / 8);
            __syncthreads();
            const int next = kc + hm_tile_k;
            if (next < hyper) {
                hm_fetch_down(mix_down, row0, next, hyper, raw);
                bench_activation_fetch(hyper_input, norm_weight, base, live,
                                       hyper, next, &activation);
            }
#pragma unroll
            for (int half = 0; half < hm_tile_k / 16; ++half) {
                const int k_low = half * 16 + 2 * quad;
                uint32_t words[hs_m_tiles][4];
#pragma unroll
                for (int m = 0; m < hs_m_tiles; ++m) {
                    hm_a_words(a, bench_a_stride<PAD>(), m, group, k_low,
                               words[m]);
                }
                const __nv_bfloat16 *rows = b_tile + warp * hm_down_tiles * 8 *
                                                         hm_slab_stride;
#pragma unroll
                for (int tile = 0; tile < hm_down_tiles; ++tile) {
                    const int n = tile * 8 + group;
                    const __nv_bfloat16 *b_row = rows + n * hm_slab_stride;
                    const uint32_t b0 = hm_pair(b_row, k_low);
                    const uint32_t b1 = hm_pair(b_row, k_low + 8);
#pragma unroll
                    for (int m = 0; m < hs_m_tiles; ++m) {
                        hm_mma(acc[tile][m], words[m], b0, b1);
                    }
                }
            }
        }
#pragma unroll
        for (int tile = 0; tile < hm_down_tiles; ++tile) {
            const int column = warp * hm_down_tiles * 8 + tile * 8 + 2 * quad;
#pragma unroll
            for (int m = 0; m < hs_m_tiles; ++m) {
                const int low_token = m * 16 + group;
                const int high_token = low_token + 8;
#pragma unroll
                for (int value = 0; value < 2; ++value) {
                    const int at = column + value;
                    const float first = ew_activate(
                        acc[tile][m][value] / divisor, activation_silu);
                    const float second = ew_activate(
                        acc[tile][m][value + 2] / divisor, activation_silu);
                    if (low_token < live) {
                        mixv[low_token * mv_stride + at] =
                            __float2bfloat16(first);
                    }
                    if (high_token < live) {
                        mixv[high_token * mv_stride + at] =
                            __float2bfloat16(second);
                    }
                }
            }
        }
    }
    __syncthreads();
}

template <int PAD>
__device__ __forceinline__ void bench_up(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mix_up, float *__restrict__ mixed,
    const __nv_bfloat16 *mixv, __nv_bfloat16 *b_tile, const float *scales,
    int base, int live, int hyper, int hidden, int streams, int lowrank,
    int warp, int group, int quad) {
    const int column0 = warp * hm_up_width;
    const float divisor = static_cast<float>(streams);
    const int mv_stride = bench_mixv_stride_rt<PAD>(lowrank);
    for (int h0 = 0; h0 < hidden; h0 += hm_up_columns) {
        float acc[hm_up_tiles][hs_m_tiles][4];
#pragma unroll
        for (int tile = 0; tile < hm_up_tiles; ++tile) {
#pragma unroll
            for (int m = 0; m < hs_m_tiles; ++m) {
#pragma unroll
                for (int value = 0; value < 4; ++value) {
                    acc[tile][m][value] = 0.0f;
                }
            }
        }
        uint4 raw[hm_chunks_up];
        hm_fetch_up(mix_up, h0, 0, hidden, lowrank, raw);
        for (int kc = 0; kc < lowrank; kc += hm_tile_k) {
            __syncthreads();
            hm_store_slab(b_tile, raw, hm_chunks_up, hm_tile_k / 8);
            __syncthreads();
            const int next = kc + hm_tile_k;
            if (next < lowrank) {
                hm_fetch_up(mix_up, h0, next, hidden, lowrank, raw);
            }
#pragma unroll
            for (int half = 0; half < hm_tile_k / 16; ++half) {
                const int k_low = half * 16 + 2 * quad;
                uint32_t words[hs_m_tiles][4];
#pragma unroll
                for (int m = 0; m < hs_m_tiles; ++m) {
                    hm_a_words(mixv, mv_stride, m, group, kc + k_low, words[m]);
                }
#pragma unroll
                for (int tile = 0; tile < hm_up_tiles; ++tile) {
                    const int n = tile * hm_up_columns + column0 + group;
                    const __nv_bfloat16 *b_row = b_tile + n * hm_slab_stride;
                    const uint32_t b0 = hm_pair(b_row, k_low);
                    const uint32_t b1 = hm_pair(b_row, k_low + 8);
#pragma unroll
                    for (int m = 0; m < hs_m_tiles; ++m) {
                        hm_mma(acc[tile][m], words[m], b0, b1);
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < hs_m_tiles; ++m) {
            const int low_token = m * 16 + group;
            const int high_token = low_token + 8;
            const int column = h0 + column0 + 2 * quad;
            float2 low_total = make_float2(0.0f, 0.0f);
            float2 high_total = make_float2(0.0f, 0.0f);
#pragma unroll
            for (int tile = 0; tile < hm_up_tiles; ++tile) {
                const long g = static_cast<long>(tile) * hidden + column;
                const __nv_bfloat162 gains =
                    *reinterpret_cast<const __nv_bfloat162 *>(norm_weight + g);
                const float2 gain = make_float2(
                    1.0f + __bfloat162float(__low2bfloat16(gains)),
                    1.0f + __bfloat162float(__high2bfloat16(gains)));
                if (low_token < live) {
                    const float2 raw = *reinterpret_cast<const float2 *>(
                        hyper_input +
                        static_cast<long>(base + low_token) * hyper + g);
                    const float2 scale =
                        make_float2(scales[low_token * streams + tile],
                                    scales[low_token * streams + tile]);
                    low_total.x += ew_sigmoid(acc[tile][m][0]) *
                                   ((raw.x * scale.x) * gain.x);
                    low_total.y += ew_sigmoid(acc[tile][m][1]) *
                                   ((raw.y * scale.y) * gain.y);
                }
                if (high_token < live) {
                    const float2 raw = *reinterpret_cast<const float2 *>(
                        hyper_input +
                        static_cast<long>(base + high_token) * hyper + g);
                    const float2 scale =
                        make_float2(scales[high_token * streams + tile],
                                    scales[high_token * streams + tile]);
                    high_total.x += ew_sigmoid(acc[tile][m][2]) *
                                    ((raw.x * scale.x) * gain.x);
                    high_total.y += ew_sigmoid(acc[tile][m][3]) *
                                    ((raw.y * scale.y) * gain.y);
                }
            }
            if (low_token < live) {
                const long at =
                    static_cast<long>(base + low_token) * hidden + column;
                *reinterpret_cast<float2 *>(mixed + at) =
                    make_float2(low_total.x / divisor, low_total.y / divisor);
            }
            if (high_token < live) {
                const long at =
                    static_cast<long>(base + high_token) * hidden + column;
                *reinterpret_cast<float2 *>(mixed + at) =
                    make_float2(high_total.x / divisor, high_total.y / divisor);
            }
        }
    }
}

// The injection phase. `VEC = 1` stages four columns a thread at a time: the
// staged value of every element is the same expression in the same
// association, and the dot that consumes it is unchanged, so the bytes are the
// block's own.
template <int VEC>
__device__ __forceinline__ void bench_inject(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ inject_weight,
    float *__restrict__ injection, float *a_tile, const float *scales, int base,
    int live, int hyper, int hidden, int streams) {
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    for (int m = 0; m < hs_tokens; m += 16) {
        float total[16];
#pragma unroll
        for (int token = 0; token < 16; ++token) {
            total[token] = 0.0f;
        }
        for (int kc = 0; kc < hyper; kc += hm_inject_k) {
            __syncthreads();
            if constexpr (VEC == 0) {
                for (int index = static_cast<int>(threadIdx.x);
                     index < 16 * hm_inject_k; index += ew_threads) {
                    const int token = m + index / hm_inject_k;
                    const int offset = index % hm_inject_k;
                    const long column = static_cast<long>(kc) + offset;
                    const int stream = static_cast<int>(column / hidden);
                    float staged = 0.0f;
                    if (token < live) {
                        staged = hyper_input[static_cast<long>(base + token) *
                                                 hyper +
                                             column] *
                                 scales[token * streams + stream] *
                                 (1.0f + ew_hc_weight(norm_weight[column]));
                    }
                    a_tile[index] = staged;
                }
            } else {
                for (int quad_index = static_cast<int>(threadIdx.x);
                     quad_index < 16 * hm_inject_k / 4;
                     quad_index += ew_threads) {
                    const int element = quad_index * 4;
                    const int token = m + element / hm_inject_k;
                    const int offset = element % hm_inject_k;
                    const long column = static_cast<long>(kc) + offset;
                    const int stream = static_cast<int>(column / hidden);
                    float4 staged = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (token < live) {
                        const float4 raw = *reinterpret_cast<const float4 *>(
                            hyper_input +
                            static_cast<long>(base + token) * hyper + column);
                        const float gain_scale = scales[token * streams + stream];
                        const __nv_bfloat162 low_gain =
                            *reinterpret_cast<const __nv_bfloat162 *>(
                                norm_weight + column);
                        const __nv_bfloat162 high_gain =
                            *reinterpret_cast<const __nv_bfloat162 *>(
                                norm_weight + column + 2);
                        staged.x = raw.x * gain_scale *
                                   (1.0f + ew_hc_weight(
                                               __low2bfloat16(low_gain)));
                        staged.y = raw.y * gain_scale *
                                   (1.0f + ew_hc_weight(
                                               __high2bfloat16(low_gain)));
                        staged.z = raw.z * gain_scale *
                                   (1.0f + ew_hc_weight(
                                               __low2bfloat16(high_gain)));
                        staged.w = raw.w * gain_scale *
                                   (1.0f + ew_hc_weight(
                                               __high2bfloat16(high_gain)));
                    }
                    *reinterpret_cast<float4 *>(a_tile + element) = staged;
                }
            }
            __syncthreads();
            if (warp < streams) {
                const __nv_bfloat16 *weights =
                    inject_weight + static_cast<long>(warp) * hyper + kc;
#pragma unroll
                for (int step = 0; step < hm_inject_k / ew_warp; ++step) {
                    const int k = step * ew_warp + lane;
                    const float weight = ew_hc_weight(weights[k]);
#pragma unroll
                    for (int token = 0; token < 16; ++token) {
                        total[token] += a_tile[token * hm_inject_k + k] * weight;
                    }
                }
            }
        }
        if (warp < streams) {
#pragma unroll
            for (int token = 0; token < 16; ++token) {
                const float reduced = ew_warp_sum(total[token]);
                if (lane == 0 && m + token < live) {
                    injection[static_cast<long>(base + m + token) * streams +
                              warp] =
                        2.0f *
                        ew_sigmoid(reduced / static_cast<float>(streams));
                }
            }
        }
    }
}

// The per-stream injection: four dots over the same normalised stream, in f32 —
// four output rows against `up`'s 10,240 is not worth a bf16 round, so this
// phase stays exact and is `hm_inject` at this arm's token width. The
// activation is staged into the buffer `up`'s weights used, as f32.
//
// `VEC` stages four columns a thread at a time instead of one. The staged
// value of every element is the same expression in the same association and
// the dot that consumes it is untouched, so the block's bytes do not move:
// what moves is that one 4 B global load no longer stands alone with an L2
// latency on its own consumption. `hidden` must be a whole number of
// `hm_inject_k` chunks, which is the production geometry's own relation and is
// why the runtime-geometry instantiation keeps the scalar form.
//
// Two warps a stream, one per eight-token half. The dot was one warp a stream
// over all sixteen tokens: four of the block's eight warps busy and four idle
// for the whole dot, which is 2/3 of the phase's instructions. A token's dot is
// one lane-strided accumulator (`k = step * warp + lane`, ascending) followed
// by one `ew_warp_sum`, and both are the same for eight tokens as for sixteen,
// so the halves are assigned to the second warp of each stream and every lane's
// partial and every butterfly are unchanged.
template <int VEC>
__device__ __forceinline__ void bench_inject_shipped(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ inject_weight,
    float *__restrict__ injection, float *a_tile, const float *scales,
    int base, int live, int hyper, int hidden, int streams) {
    assert(injection != nullptr);
    assert(live > 0);
    assert(a_tile != nullptr);
    assert(hyper % hm_inject_k == 0);
    assert(streams == hm_streams);
    static_assert(ew_warps == 2 * hm_streams, "two warps a stream");

    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const int stream = warp % streams;
    const int first_token = (warp / streams) * 8;
    for (int m = 0; m < hs_tokens; m += 16) {
        float total[8];
#pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            total[slot] = 0.0f;
        }
        for (int kc = 0; kc < hyper; kc += hm_inject_k) {
            __syncthreads();
            if (VEC != 0) {
                assert(hidden % hm_inject_k == 0);
                static_assert((16 * hm_inject_k / 4) % ew_threads == 0,
                              "a chunk is a whole number of quads a thread");
                constexpr int quads = 16 * hm_inject_k / 4 / ew_threads;
                // Every quad's global read is issued before the first of them
                // is consumed. The five are independent and the staging of each
                // is not, so the shipped interleaving exposed one L2 latency
                // per quad: `raw.x * gain` holds 11,796 of the walk-2,048
                // launch's stall samples, the largest single line in the block.
                // Same factors, same order, same values.
                float4 raw[quads];
#pragma unroll
                for (int step = 0; step < quads; ++step) {
                    const int quad_index =
                        static_cast<int>(threadIdx.x) + step * ew_threads;
                    const int element = quad_index * 4;
                    const int token = m + element / hm_inject_k;
                    const int offset = element % hm_inject_k;
                    const long column = static_cast<long>(kc) + offset;
                    raw[step] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (token < live) {
                        raw[step] = *reinterpret_cast<const float4 *>(
                            hyper_input +
                            static_cast<long>(base + token) * hyper + column);
                    }
                }
#pragma unroll
                for (int step = 0; step < quads; ++step) {
                    const int quad_index =
                        static_cast<int>(threadIdx.x) + step * ew_threads;
                    const int element = quad_index * 4;
                    const int token = m + element / hm_inject_k;
                    const int offset = element % hm_inject_k;
                    const long column = static_cast<long>(kc) + offset;
                    const int column_stream =
                        static_cast<int>(column / hidden);
                    float4 staged = raw[step];
                    if (token < live) {
                        const float gain =
                            scales[token * streams + column_stream];
                        const __nv_bfloat162 low_gain =
                            *reinterpret_cast<const __nv_bfloat162 *>(
                                norm_weight + column);
                        const __nv_bfloat162 high_gain =
                            *reinterpret_cast<const __nv_bfloat162 *>(
                                norm_weight + column + 2);
                        staged.x =
                            raw[step].x * gain *
                            (1.0f + ew_hc_weight(__low2bfloat16(low_gain)));
                        staged.y =
                            raw[step].y * gain *
                            (1.0f + ew_hc_weight(__high2bfloat16(low_gain)));
                        staged.z =
                            raw[step].z * gain *
                            (1.0f + ew_hc_weight(__low2bfloat16(high_gain)));
                        staged.w =
                            raw[step].w * gain *
                            (1.0f + ew_hc_weight(__high2bfloat16(high_gain)));
                    }
                    *reinterpret_cast<float4 *>(a_tile + element) = staged;
                }
            } else {
                for (int index = static_cast<int>(threadIdx.x);
                     index < 16 * hm_inject_k; index += ew_threads) {
                    const int token = m + index / hm_inject_k;
                    const int offset = index % hm_inject_k;
                    const long column = static_cast<long>(kc) + offset;
                    const int stream = static_cast<int>(column / hidden);
                    float staged = 0.0f;
                    if (token < live) {
                        staged =
                            hyper_input[static_cast<long>(base + token) *
                                            hyper +
                                        column] *
                            scales[token * streams + stream] *
                            (1.0f + ew_hc_weight(norm_weight[column]));
                    }
                    a_tile[index] = staged;
                }
            }
            __syncthreads();
            {
                const __nv_bfloat16 *weights =
                    inject_weight + static_cast<long>(stream) * hyper + kc;
#pragma unroll
                for (int step = 0; step < hm_inject_k / ew_warp; ++step) {
                    const int k = step * ew_warp + lane;
                    const float weight = ew_hc_weight(weights[k]);
#pragma unroll
                    for (int slot = 0; slot < 8; ++slot) {
                        total[slot] +=
                            a_tile[(first_token + slot) * hm_inject_k + k] *
                            weight;
                    }
                }
            }
        }
#pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            const float reduced = ew_warp_sum(total[slot]);
            if (lane == 0 && m + first_token + slot < live) {
                injection[static_cast<long>(base + m + first_token + slot) *
                              streams +
                          stream] =
                    2.0f * ew_sigmoid(reduced / static_cast<float>(streams));
            }
        }
    }
}


// The block as it shipped before the injection dot moved into `hs_down`'s
// staging loop: the same `hs_down` with no accumulator, the same `hs_up`, and
// the four-pass `bench_inject_shipped`. This is the arm the fused entry point
// is priced and byte-compared against.
template <int PAD>
__global__ void __launch_bounds__(ew_threads, 2)
bench_kernel_pre(const float *__restrict__ hyper_input,
                 const __nv_bfloat16 *__restrict__ norm_weight,
                 const __nv_bfloat16 *__restrict__ mix_down,
                 const __nv_bfloat16 *__restrict__ mix_up,
                 const __nv_bfloat16 *__restrict__ inject_weight,
                 float *__restrict__ mixed, float *__restrict__ injection,
                 int tokens, float eps) {
    extern __shared__ float shared[];
    constexpr int hidden = kHidden;
    constexpr int streams = kStreams;
    constexpr int lowrank = kLowrank;
    constexpr int hyper = streams * hidden;
    const int base = static_cast<int>(blockIdx.x) * hs_tokens;
    const int live = ew_min_int(hs_tokens, tokens - base);
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const int group = lane / 4;
    const int quad = lane % 4;

    float *const b_tile = shared;
    float *const scales = b_tile + hm_b_rows * hm_slab_stride / 2;
    float *const red = scales + hs_tokens * streams;
    __nv_bfloat16 *const a =
        reinterpret_cast<__nv_bfloat16 *>(red + ew_scratch);
    __nv_bfloat16 *const mixv = a + hs_tokens * bench_a_stride<PAD>();

    for (int round = 0; round < hs_tokens * streams / ew_warps; ++round) {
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
            scales[token * streams + stream] = 1.0f / sqrtf(mean + eps);
        }
    }
    __syncthreads();

    hs_down<(PAD ? hm_tile_k + kPad : hm_tile_k), PAD>(
        hyper_input, norm_weight, mix_down, nullptr, nullptr, a,
        reinterpret_cast<__nv_bfloat16 *>(b_tile), mixv, scales, base, live,
        hyper, hidden, streams, lowrank, warp, group, quad);
    hs_up<PAD>(hyper_input, norm_weight, mix_up, mixed, mixv,
               reinterpret_cast<__nv_bfloat16 *>(b_tile), scales, base, live,
               hyper, hidden, streams, lowrank, warp, group, quad);
    bench_inject_shipped<1>(hyper_input, norm_weight, inject_weight, injection,
                            b_tile, scales, base, live, hyper, hidden, streams);
}

// `PAD` pads `a` and `mixv`; `VEC` vectorises the injection staging; `NOINJ`
// deletes the injection phase (an ablation, wrong on purpose).
template <int PAD, int VEC, int NOINJ>
__device__ __forceinline__ void bench_block(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mix_down,
    const __nv_bfloat16 *__restrict__ mix_up,
    const __nv_bfloat16 *__restrict__ inject_weight, float *__restrict__ mixed,
    float *__restrict__ injection, float *shared, int tokens, float eps) {
    constexpr int hidden = kHidden;
    constexpr int streams = kStreams;
    constexpr int lowrank = kLowrank;
    constexpr int hyper = streams * hidden;
    const int base = static_cast<int>(blockIdx.x) * hs_tokens;
    const int live = ew_min_int(hs_tokens, tokens - base);
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const int group = lane / 4;
    const int quad = lane % 4;

    float *const b_tile = shared;
    float *const scales = b_tile + hm_b_rows * hm_slab_stride / 2;
    float *const red = scales + hs_tokens * streams;
    __nv_bfloat16 *const a =
        reinterpret_cast<__nv_bfloat16 *>(red + ew_scratch);
    __nv_bfloat16 *const mixv = a + hs_tokens * bench_a_stride<PAD>();

    for (int round = 0; round < hs_tokens * streams / ew_warps; ++round) {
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
            scales[token * streams + stream] = 1.0f / sqrtf(mean + eps);
        }
    }
    __syncthreads();

    bench_down<PAD>(hyper_input, norm_weight, mix_down, a,
                    reinterpret_cast<__nv_bfloat16 *>(b_tile), mixv, scales,
                    base, live, hyper, hidden, streams, lowrank, warp, group,
                    quad);
    bench_up<PAD>(hyper_input, norm_weight, mix_up, mixed, mixv,
                  reinterpret_cast<__nv_bfloat16 *>(b_tile), scales, base,
                  live, hyper, hidden, streams, lowrank, warp, group, quad);
    if constexpr (NOINJ == 0) {
        bench_inject<VEC>(hyper_input, norm_weight, inject_weight, injection,
                          b_tile, scales, base, live, hyper, hidden, streams);
    }
}

__device__ __forceinline__ constexpr size_t bench_shared_bytes(int pad) {
    return static_cast<size_t>(hm_b_rows * hm_slab_stride * 2) +
           static_cast<size_t>(hs_tokens * kStreams * 4) +
           static_cast<size_t>(ew_scratch * 4) +
           static_cast<size_t>(hs_tokens * (hm_tile_k + (pad ? kPad : 0)) * 2) +
           static_cast<size_t>(hs_tokens * (kLowrank + (pad ? kPad : 0)) * 2);
}

template <int PAD, int VEC, int NOINJ>
__global__ void __launch_bounds__(ew_threads, 2)
bench_kernel(const float *__restrict__ hyper_input,
             const __nv_bfloat16 *__restrict__ norm_weight,
             const __nv_bfloat16 *__restrict__ mix_down,
             const __nv_bfloat16 *__restrict__ mix_up,
             const __nv_bfloat16 *__restrict__ inject_weight,
             float *__restrict__ mixed, float *__restrict__ injection,
             int tokens, float eps) {
    extern __shared__ float shared[];
    bench_block<PAD, VEC, NOINJ>(hyper_input, norm_weight, mix_down, mix_up,
                                 inject_weight, mixed, injection, shared,
                                 tokens, eps);
}

struct Compare {
    size_t differ = 0;
    double worst = 0.0;
    size_t inject_differ = 0;
};

Compare compare_outputs(const float *reference, const float *out) {
    Compare result;
    std::vector<float> expected(static_cast<size_t>(kTokens) * kHidden);
    std::vector<float> got(expected.size());
    CHECK(cudaMemcpy(expected.data(), reference, expected.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(got.data(), out, got.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < expected.size(); ++i) {
        if (std::memcmp(&expected[i], &got[i], sizeof(float)) == 0) {
            continue;
        }
        result.differ += 1;
        const double delta = std::fabs(static_cast<double>(expected[i]) -
                                       static_cast<double>(got[i]));
        if (delta > result.worst) {
            result.worst = delta;
        }
    }
    std::vector<float> inject_expected(kTokens * kStreams);
    std::vector<float> inject_got(inject_expected.size());
    CHECK(cudaMemcpy(inject_expected.data(), g_inject_ref,
                     inject_expected.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(inject_got.data(), g_inject_out,
                     inject_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < inject_expected.size(); ++i) {
        if (std::memcmp(&inject_expected[i], &inject_got[i], sizeof(float)) !=
            0) {
            result.inject_differ += 1;
        }
    }
    return result;
}

template <typename Fn>
double time_launches(Fn fn, int iterations) {
    for (int i = 0; i < 12; ++i) {
        fn();
    }
    CHECK(cudaDeviceSynchronize());
    cudaEvent_t begin{};
    cudaEvent_t end{};
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    std::vector<float> samples;
    for (int sample = 0; sample < 6; ++sample) {
        CHECK(cudaEventRecord(begin));
        for (int i = 0; i < iterations; ++i) {
            fn();
        }
        CHECK(cudaEventRecord(end));
        CHECK(cudaEventSynchronize(end));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, begin, end));
        samples.push_back(ms / static_cast<float>(iterations));
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
    std::sort(samples.begin(), samples.end());
    return static_cast<double>(samples[samples.size() / 2]);
}

template <int PAD, int VEC, int NOINJ>
void run_arm(const char *name, int iterations) {
    const size_t shared = bench_shared_bytes(PAD);
    CHECK(cudaFuncSetAttribute(bench_kernel<PAD, VEC, NOINJ>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(shared)));
    int blocks_per_sm = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, bench_kernel<PAD, VEC, NOINJ>, ew_threads,
        static_cast<int>(shared)));
    const int blocks = (kTokens + hs_tokens - 1) / hs_tokens;
    auto launch = [&] {
        bench_kernel<PAD, VEC, NOINJ><<<blocks, ew_threads, shared>>>(
            g_input, g_norm, g_down, g_up, g_inject, g_mixed_out,
            g_inject_out, kTokens, kEps);
    };
    CHECK(cudaMemset(g_mixed_out, 0, sizeof(float) * kTokens * kHidden));
    CHECK(cudaMemset(g_inject_out, 0, sizeof(float) * kTokens * kStreams));
    launch();
    CHECK(cudaDeviceSynchronize());
    const Compare compared = compare_outputs(g_mixed_ref, g_mixed_out);
    const double ms = time_launches(launch, iterations);
    std::printf("%-26s shared %6zu B  %d blk/SM  %8.3f ms  %6.2f TF  "
                "mixed %zu differ (worst %.3g)  inject %zu differ\n",
                name, shared, blocks_per_sm, ms, kLaunchFlops / (ms * 1e9),
                compared.differ, compared.worst, compared.inject_differ);
}

} // namespace

int main(int argc, char **argv) {
    const int iterations = argc > 1 ? std::atoi(argv[1]) : 50;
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

    CHECK(cudaMalloc(&g_input, sizeof(float) * input.size()));
    CHECK(cudaMalloc(&g_norm, sizeof(__nv_bfloat16) * norm.size()));
    CHECK(cudaMalloc(&g_down, sizeof(__nv_bfloat16) * down.size()));
    CHECK(cudaMalloc(&g_up, sizeof(__nv_bfloat16) * up.size()));
    CHECK(cudaMalloc(&g_inject, sizeof(__nv_bfloat16) * inject.size()));
    CHECK(cudaMalloc(&g_mixed_ref, sizeof(float) * kTokens * kHidden));
    CHECK(cudaMalloc(&g_mixed_out, sizeof(float) * kTokens * kHidden));
    CHECK(cudaMalloc(&g_inject_ref, sizeof(float) * kTokens * kStreams));
    CHECK(cudaMalloc(&g_inject_out, sizeof(float) * kTokens * kStreams));

    CHECK(cudaMemcpy(g_input, input.data(), sizeof(float) * input.size(),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_norm, norm.data(),
                     sizeof(__nv_bfloat16) * norm.size(),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_down, down.data(),
                     sizeof(__nv_bfloat16) * down.size(),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_up, up.data(), sizeof(__nv_bfloat16) * up.size(),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_inject, inject.data(),
                     sizeof(__nv_bfloat16) * inject.size(),
                     cudaMemcpyHostToDevice));

    int device = 0;
    cudaDeviceProp properties{};
    CHECK(cudaGetDevice(&device));
    CHECK(cudaGetDeviceProperties(&properties, device));
    std::printf("device %s, %d SMs, %d B shared/SM, %d B shared/block opt-in\n",
                properties.name, properties.multiProcessorCount,
                static_cast<int>(properties.sharedMemPerMultiprocessor),
                static_cast<int>(properties.sharedMemPerBlockOptin));

    // The reference: the block **before** the injection dot moved into
    // `hs_down`'s staging loop, at the walk-2,048 shape the forward launches it
    // with (2,048 / 32 = 64 blocks). Every engine entry point below is compared
    // byte for byte against it, so the fusion is an in-tree A/B rather than a
    // remembered number.
    const int blocks = (kTokens + hs_tokens - 1) / hs_tokens;
    {
        CHECK(cudaFuncSetAttribute(bench_kernel_pre<1>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(kSingleLayoutShared)));
        int blocks_per_sm = 0;
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, bench_kernel_pre<1>, ew_threads,
            static_cast<int>(kSingleLayoutShared)));
        auto launch = [&] {
            bench_kernel_pre<1><<<blocks, ew_threads, kSingleLayoutShared>>>(
                g_input, g_norm, g_down, g_up, g_inject, g_mixed_ref,
                g_inject_ref, kTokens, kEps);
        };
        launch();
        CHECK(cudaDeviceSynchronize());
        const double ms = time_launches(launch, iterations);
        std::printf("%-26s shared %6zu B  %d blk/SM  %8.3f ms  %6.2f TF  "
                    "(four-pass injection, reference)\n",
                    "pre-fusion (PAD=1)", kSingleLayoutShared, blocks_per_sm,
                    ms, kLaunchFlops / (ms * 1e9));
    }

    // The shipped entry point that levels 0-11 do not use (two-term there),
    // now with the fused dot.
    {
        CHECK(cudaFuncSetAttribute(ew_hyper_mma_single_bf16,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(kSingleShared)));
        int blocks_per_sm = 0;
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, ew_hyper_mma_single_bf16, ew_threads,
            static_cast<int>(kSingleShared)));
        auto launch = [&] {
            ew_hyper_mma_single_bf16<<<blocks, ew_threads, kSingleShared>>>(
                g_input, g_norm, g_down, g_up, g_inject, g_mixed_out,
                g_inject_out, kTokens, kHidden, kStreams, kLowrank, kEps);
        };
        CHECK(cudaMemset(g_mixed_out, 0, sizeof(float) * kTokens * kHidden));
        CHECK(cudaMemset(g_inject_out, 0, sizeof(float) * kTokens * kStreams));
        launch();
        CHECK(cudaDeviceSynchronize());
        const Compare compared = compare_outputs(g_mixed_ref, g_mixed_out);
        const double ms = time_launches(launch, iterations);
        std::printf("%-26s shared %6zu B  %d blk/SM  %8.3f ms  %6.2f TF  "
                    "mixed %zu differ (worst %.3g)  inject %zu differ\n",
                    "ew_hyper_mma_single_bf16", kSingleShared, blocks_per_sm,
                    ms, kLaunchFlops / (ms * 1e9), compared.differ,
                    compared.worst, compared.inject_differ);
    }

    // The arm as the engine binds it (`INFERNO_HYPER_LAYOUT=1`), through its own
    // entry point rather than the bench's copy of the block.
    {
        CHECK(cudaFuncSetAttribute(ew_hyper_mma_single_layout_bf16,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(kSingleLayoutShared)));
        int blocks_per_sm = 0;
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, ew_hyper_mma_single_layout_bf16, ew_threads,
            static_cast<int>(kSingleLayoutShared)));
        auto launch = [&] {
            ew_hyper_mma_single_layout_bf16<<<blocks, ew_threads,
                                              kSingleLayoutShared>>>(
                g_input, g_norm, g_down, g_up, g_inject, g_mixed_out,
                g_inject_out, kTokens, kHidden, kStreams, kLowrank, kEps);
        };
        CHECK(cudaMemset(g_mixed_out, 0, sizeof(float) * kTokens * kHidden));
        CHECK(cudaMemset(g_inject_out, 0, sizeof(float) * kTokens * kStreams));
        launch();
        CHECK(cudaDeviceSynchronize());
        const Compare compared = compare_outputs(g_mixed_ref, g_mixed_out);
        const double ms = time_launches(launch, iterations);
        std::printf("%-26s shared %6zu B  %d blk/SM  %8.3f ms  %6.2f TF  "
                    "mixed %zu differ (worst %.3g)  inject %zu differ\n",
                    "ew_hyper_mma_single_layout_bf16", kSingleLayoutShared,
                    blocks_per_sm, ms, kLaunchFlops / (ms * 1e9),
                    compared.differ, compared.worst, compared.inject_differ);
    }

    // The fused-read arm (`INFERNO_HYPER_READ_FUSED=1`): the scale pass folded
    // into the `down` staging loop. A reassociation, so it reports its own
    // differing values against the reference rather than claiming identity.
    {
        CHECK(cudaFuncSetAttribute(ew_hyper_mma_single_fused_bf16,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(kSingleFusedShared)));
        int blocks_per_sm = 0;
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, ew_hyper_mma_single_fused_bf16, ew_threads,
            static_cast<int>(kSingleFusedShared)));
        auto launch = [&] {
            ew_hyper_mma_single_fused_bf16<<<blocks, ew_threads,
                                             kSingleFusedShared>>>(
                g_input, g_norm, g_down, g_up, g_inject, g_mixed_out,
                g_inject_out, kTokens, kHidden, kStreams, kLowrank, kEps);
        };
        CHECK(cudaMemset(g_mixed_out, 0, sizeof(float) * kTokens * kHidden));
        CHECK(cudaMemset(g_inject_out, 0, sizeof(float) * kTokens * kStreams));
        launch();
        CHECK(cudaDeviceSynchronize());
        const Compare compared = compare_outputs(g_mixed_ref, g_mixed_out);
        const double ms = time_launches(launch, iterations);
        std::printf("%-26s shared %6zu B  %d blk/SM  %8.3f ms  %6.2f TF  "
                    "mixed %zu differ (worst %.3g)  inject %zu differ\n",
                    "ew_hyper_mma_single_fused_bf16", kSingleFusedShared,
                    blocks_per_sm, ms, kLaunchFlops / (ms * 1e9), compared.differ,
                    compared.worst, compared.inject_differ);
        keep_fused_outputs();
    }

    // The fused-read block with `hs_up`'s epilogue loads prefetched at the top
    // of each window (byte-identical to the fused arm above).
    {
        CHECK(cudaFuncSetAttribute(ew_hyper_mma_single_fused_pf_bf16,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(kSingleFusedShared)));
        int blocks_per_sm = 0;
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, ew_hyper_mma_single_fused_pf_bf16, ew_threads,
            static_cast<int>(kSingleFusedShared)));
        auto launch = [&] {
            ew_hyper_mma_single_fused_pf_bf16<<<blocks, ew_threads,
                                                kSingleFusedShared>>>(
                g_input, g_norm, g_down, g_up, g_inject, g_mixed_out,
                g_inject_out, kTokens, kHidden, kStreams, kLowrank, kEps);
        };
        CHECK(cudaMemset(g_mixed_out, 0, sizeof(float) * kTokens * kHidden));
        CHECK(cudaMemset(g_inject_out, 0, sizeof(float) * kTokens * kStreams));
        launch();
        CHECK(cudaDeviceSynchronize());
        const Compare compared = compare_outputs(g_mixed_ref, g_mixed_out);
        const double ms = time_launches(launch, iterations);
        std::printf("%-26s shared %6zu B  %d blk/SM  %8.3f ms  %6.2f TF  "
                    "mixed %zu differ (worst %.3g)  inject %zu differ\n",
                    "ew_hyper_mma_single_fused_pf_bf16", kSingleFusedShared,
                    blocks_per_sm, ms, kLaunchFlops / (ms * 1e9), compared.differ,
                    compared.worst, compared.inject_differ);
        compare_against_fused("ew_hyper_mma_single_fused_pf_bf16");
    }

    run_arm<0, 0, 0>("base (same block)", iterations);
    run_arm<1, 0, 0>("pad a + mixv", iterations);
    run_arm<0, 1, 0>("vectorised inject stage", iterations);
    run_arm<1, 1, 0>("pad + vectorised inject", iterations);
    run_arm<0, 0, 1>("no injection (ablation)", iterations);
    run_arm<0, 1, 1>("no inject, vectorised", iterations);
    run_arm<1, 0, 1>("no inject, padded", iterations);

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
