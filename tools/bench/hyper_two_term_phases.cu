// What the shipped two-term hyper block (`ew_hyper_mma_bf16`, M = 16) spends
// its walk-2,048 launch on, and what the byte-identical layout and issue cuts
// are worth. The engine's own entry point is the candidate; the control is a
// verbatim copy of the block **before** this lane's changes (`hp_*` below,
// taken from `core/src/kernels/elementwise.cu` at `28b732c`), so the A/B is
// in-tree and every value is compared byte for byte before a time is quoted.
//
// The one-term block (`ew_hyper_mma_single_layout_bf16`) took three cuts that
// the two-term block never had, and all three are layout or issue rather than
// arithmetic:
//
//   PAD    `a_hi`/`a_lo` sit at `hm_tile_k` 32 bf16 = 16 banks a row and
//          `mixv_hi`/`mixv_lo` at `lowrank` 320 bf16 = 160 banks = 0 mod 32, so
//          the eight rows a warp's A fragments read collide four ways on the
//          activation and eight ways on the low-rank vector. `b_tile` already
//          carries the +8 bf16 pad that fixed exactly this.
//   FUSE   the injection dot is the same per-lane partition of k as the `down`
//          activation staging (`hm_tile_k == ew_warp`): the four global reads
//          of one activation become three, `hm_inject`'s 64 barriers and its
//          f32 staging of the same values into shared disappear.
//   BATCH  `hm_up`'s epilogue issues each stream's global read and consumes it
//          before issuing the next; the four reads are independent so they can
//          all be in flight before the first multiply.
//
// Build:
//   nvcc -gencode arch=compute_120a,code=sm_120a -O3 -D__CUDA_ARCH_SPECIFIC__ \
//        -Xptxas -v -o hyper_two_term_phases hyper_two_term_phases.cu
// Run:
//   tools/gpu-lock.sh .../hyper_two_term_phases [iterations]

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

// The control's shared request: `hyperMmaSharedBytes` at `28b732c`.
constexpr size_t kPreShared =
    static_cast<size_t>(hm_down_rows) * hm_slab_stride * sizeof(uint16_t) +
    hm_tokens * kStreams * sizeof(float) + ew_scratch * sizeof(float) +
    2 * hm_tokens * hm_tile_k * sizeof(uint16_t) +
    2 * hm_tokens * kLowrank * sizeof(uint16_t);

// The candidate's: the same layout with `hs_pad` bf16 on every row of both
// activation terms and of both low-rank terms.
constexpr size_t kNowShared =
    static_cast<size_t>(hm_down_rows) * hm_slab_stride * sizeof(uint16_t) +
    hm_tokens * kStreams * sizeof(float) + ew_scratch * sizeof(float) +
    2 * hm_tokens * (hm_tile_k + hs_pad) * sizeof(uint16_t) +
    2 * hm_tokens * (kLowrank + hs_pad) * sizeof(uint16_t);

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

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "hyper-two-term-phases: line %d %s: %s\n", line,
                     what, cudaGetErrorString(status));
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

__nv_bfloat16 to_bf16(float value) {
    return __float2bfloat16(value);
}

// ---------------------------------------------------------------------------
// The control: the shipped block at `28b732c`, verbatim.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void hp_activation_store(
    const HmActivation &from, const float *__restrict__ scales,
    __nv_bfloat16 *a_hi, __nv_bfloat16 *a_lo, int hidden, int kc, int streams) {
    assert(a_hi != nullptr);
    assert(a_lo != nullptr);
    assert(kc >= 0);

    const int stream = kc / hidden;
    assert(stream < streams);
    const int offset = static_cast<int>(threadIdx.x) % hm_tile_k;
    const int token0 = static_cast<int>(threadIdx.x) / hm_tile_k;
#pragma unroll
    for (int step = 0; step < hm_act_steps; ++step) {
        const int token = token0 + step * hm_act_stride;
        const float scaled =
            (from.value[step] * scales[token * streams + stream]) * from.gain;
        const __nv_bfloat16 high = __float2bfloat16(scaled);
        const int at = token * hm_tile_k + offset;
        a_hi[at] = high;
        a_lo[at] = __float2bfloat16(scaled - __bfloat162float(high));
    }
}

// Copies eight bf16 — one 16 B chunk of a weight row. The weights are already
// bf16, so a staged tile is a copy and not a widening, and both mix matrices are
// 16 B aligned at every `hm_tile_k` boundary.
__device__ __forceinline__ void hp_down(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mix_down, __nv_bfloat16 *a_hi,
    __nv_bfloat16 *a_lo, __nv_bfloat16 *b_tile, __nv_bfloat16 *mixv_hi,
    __nv_bfloat16 *mixv_lo, const float *scales, int base, int live, int hyper,
    int hidden, int streams, int lowrank, int warp, int group, int quad) {
    assert(mixv_hi != nullptr);
    assert(lowrank % hm_down_rows == 0);
    assert(live > 0);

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
        hm_fetch_down(mix_down, row0, 0, hyper, raw);
        HmActivation activation;
        hm_activation_fetch(hyper_input, norm_weight, base, live, hyper, 0,
                            &activation);
        for (int kc = 0; kc < hyper; kc += hm_tile_k) {
            __syncthreads();
            hp_activation_store(activation, scales, a_hi, a_lo, hidden, kc,
                                streams);
            hm_store_slab(b_tile, raw, hm_chunks_down, hm_tile_k / 8);
            __syncthreads();
            // The next slab's and the next activation chunk's global reads are
            // in flight under this slab's MMA work, which is what the extra
            // buffer of a two-stage pipeline would buy and cannot fit in shared
            // here.
            const int next = kc + hm_tile_k;
            if (next < hyper) {
                hm_fetch_down(mix_down, row0, next, hyper, raw);
                hm_activation_fetch(hyper_input, norm_weight, base, live, hyper,
                                    next, &activation);
            }
#pragma unroll
            for (int half = 0; half < hm_tile_k / 16; ++half) {
                const int k_low = half * 16 + 2 * quad;
                uint32_t high[hm_m_tiles][4];
                uint32_t low[hm_m_tiles][4];
#pragma unroll
                for (int m = 0; m < hm_m_tiles; ++m) {
                    hm_a_words(a_hi, hm_tile_k, m, group, k_low, high[m]);
                    hm_a_words(a_lo, hm_tile_k, m, group, k_low, low[m]);
                }
                const __nv_bfloat16 *rows = b_tile + warp * hm_down_tiles * 8 *
                                                         hm_slab_stride;
#pragma unroll
                for (int tile = 0; tile < hm_down_tiles; ++tile) {
                    const int n = tile * 8 + group;
                    const __nv_bfloat16 *b_row = rows + n * hm_slab_stride;
                    // One B fragment, `hm_m_tiles` MMAs: that is the reuse the
                    // taller tile buys.
                    const uint32_t b0 = hm_pair(b_row, k_low);
                    const uint32_t b1 = hm_pair(b_row, k_low + 8);
#pragma unroll
                    for (int m = 0; m < hm_m_tiles; ++m) {
                        hm_mma(acc[tile][m], high[m], b0, b1);
                        hm_mma(acc[tile][m], low[m], b0, b1);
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
                    assert(at < lowrank);
                    const float first = ew_activate(
                        acc[tile][m][value] / divisor, activation_silu);
                    const float second = ew_activate(
                        acc[tile][m][value + 2] / divisor, activation_silu);
                    const __nv_bfloat16 first_high = __float2bfloat16(first);
                    const __nv_bfloat16 second_high = __float2bfloat16(second);
                    if (low_token < live) {
                        mixv_hi[low_token * lowrank + at] = first_high;
                        mixv_lo[low_token * lowrank + at] = __float2bfloat16(
                            first - __bfloat162float(first_high));
                    }
                    if (high_token < live) {
                        mixv_hi[high_token * lowrank + at] = second_high;
                        mixv_lo[high_token * lowrank + at] = __float2bfloat16(
                            second - __bfloat162float(second_high));
                    }
                }
            }
        }
    }
    __syncthreads();
}

// `up` and the mean over the streams: one window of `hidden` at a time, each
// warp one stream's half of it, two MMA passes per k step for the split
// `mixv`, and the sigmoid mix weights left in shared memory. `mixed` is the
// weighted mean of the same window of the normalised stream, divided by the
// stream count — the f32 forms' own expression.
__device__ __forceinline__ void hp_up(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mix_up, float *__restrict__ mixed,
    const __nv_bfloat16 *mixv_hi, const __nv_bfloat16 *mixv_lo,
    __nv_bfloat16 *b_tile, const float *scales, int base, int live, int hyper,
    int hidden, int streams, int lowrank, int warp, int group, int quad) {
    assert(mixed != nullptr);
    assert(live > 0);
    assert(live <= hm_tokens);
    assert(hidden % hm_up_columns == 0);
    assert(streams == hm_up_tiles);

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
                uint32_t high[hm_m_tiles][4];
                uint32_t low[hm_m_tiles][4];
#pragma unroll
                for (int m = 0; m < hm_m_tiles; ++m) {
                    hm_a_words(mixv_hi, lowrank, m, group, kc + k_low, high[m]);
                    hm_a_words(mixv_lo, lowrank, m, group, kc + k_low, low[m]);
                }
#pragma unroll
                for (int tile = 0; tile < hm_up_tiles; ++tile) {
                    // `tile` is the stream: its n8 tile of this warp's columns.
                    const int n = tile * hm_up_columns + column0 + group;
                    const __nv_bfloat16 *b_row = b_tile + n * hm_slab_stride;
                    const uint32_t b0 = hm_pair(b_row, k_low);
                    const uint32_t b1 = hm_pair(b_row, k_low + 8);
#pragma unroll
                    for (int m = 0; m < hm_m_tiles; ++m) {
                        hm_mma(acc[tile][m], high[m], b0, b1);
                        hm_mma(acc[tile][m], low[m], b0, b1);
                    }
                }
            }
        }
        // The mean over the streams, in the lane that accumulated all four of
        // them: `acc[tile]` is stream `tile` for this warp's columns, so the
        // weighted sum needs no shared exchange and no barrier. Ascending
        // stream order, the same order and the same expression as the f32 forms.
        //
        // Two columns at a time, as 8 B accesses. A lane owns columns
        // `2 * quad` and `2 * quad + 1`, which are adjacent in `hyper_input`,
        // in `norm_weight` and in `mixed`, at even offsets in all three, so the
        // three arrays' loads and the store are one instruction each instead of
        // two. **The arithmetic is unchanged**: value 0 accumulates over the
        // streams in ascending order and value 1 does too, in exactly the
        // association the scalar form used (`sig(v) * ((x * scale) * gain)`),
        // and there is no cross-column reduction - measured as **0 of
        // 10,485,760 differ** against the scalar form on
        // `tools/bench/hyper_phases.cu`.
#pragma unroll
        for (int m = 0; m < hm_m_tiles; ++m) {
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

// The per-stream injection: four dots over the same normalised stream, one warp
// each, in f32 rather than on the tensor core — four output rows against the
// `up` phase's 10,240 is not worth a bf16 round, so this phase stays exact.
// The activation is staged into the buffer `up`'s weights used, as f32.
__device__ __forceinline__ void hp_inject(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ inject_weight, float *__restrict__ injection,
    float *a_tile, const float *scales, int base, int live, int hyper,
    int hidden, int streams) {
    assert(injection != nullptr);
    assert(live > 0);
    assert(a_tile != nullptr);
    assert(hyper % hm_inject_k == 0);

    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    // One m16 tile of tokens at a time: sixteen accumulators per lane, and the
    // f32 staging of a half is `hm_tokens / 2` rows.
    assert(hm_tokens % 16 == 0);
    for (int m = 0; m < hm_tokens; m += 16) {
    float total[16];
#pragma unroll
    for (int token = 0; token < 16; ++token) {
        total[token] = 0.0f;
    }
    for (int kc = 0; kc < hyper; kc += hm_inject_k) {
        __syncthreads();
        for (int index = static_cast<int>(threadIdx.x);
             index < 16 * hm_inject_k; index += ew_threads) {
            const int token = m + index / hm_inject_k;
            const int offset = index % hm_inject_k;
            const long column = static_cast<long>(kc) + offset;
            const int stream = static_cast<int>(column / hidden);
            float staged = 0.0f;
            if (token < live) {
                staged =
                    hyper_input[static_cast<long>(base + token) * hyper +
                                column] *
                    scales[token * streams + stream] *
                    (1.0f + ew_hc_weight(norm_weight[column]));
            }
            a_tile[index] = staged;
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
                    2.0f * ew_sigmoid(reduced / static_cast<float>(streams));
            }
        }
    }
    }
}

// Two blocks per SM: 43,300 B of shared and 100 registers each, so the SM runs
// sixteen warps of its 48 instead of eight. Telling ptxas the target is what
// caps the register file at 128 a thread; at `1` it spent 238 registers on a
// block that could not have a second resident, and the same source at 176 runs
// 1.32x faster at one block per SM (measured, note above).
// The production geometry, as compile-time constants. `hidden` and `lowrank`
// reach every activation address and the `up` A-fragment stride, and
// `hyper = streams * hidden` is the row stride of the whole activation; as
// kernel parameters they are re-derived per access, as template arguments they
// fold away. Taken from the config (`maxHyperMmaSharedBytes` in
// `kernels/elementwise.zig` carries the same two numbers for the same reason).
static constexpr int hm_prod_hidden = 2560;
static constexpr int hm_prod_streams = hm_streams;
static constexpr int hm_prod_lowrank = 320;

// One block of the mixer, at a geometry that may be compile-time. `-1` means
// "take the runtime argument", so a single body serves both the production
// instantiation and any geometry the assertions accept — the tiny-model
// fixtures keep the general form instead of failing.
//
// **Measured, and this is why the template exists.** `tools/bench/hyper_occupancy.cu`
// carries this same block as a template whose geometry comes from compile-time
// constants, and its control row is byte-identical to this kernel (`0 of
// 10,485,760` mixed values differ, `0` of the injection). At `-DNDEBUG`, per
// 4,096-token launch: shipped 7.357 ms, that copy 6.312 ms — **14.2 %**, with
// no arithmetic change. The difference is the runtime geometry alone.
template <int HIDDEN, int STREAMS, int LOWRANK>
__device__ __forceinline__ void hp_block(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mix_down,
    const __nv_bfloat16 *__restrict__ mix_up,
    const __nv_bfloat16 *__restrict__ inject_weight, float *__restrict__ mixed,
    float *__restrict__ injection, float *shared, int tokens, int hidden_rt,
    int streams_rt, int lowrank_rt, float eps) {
    assert(shared != nullptr);
    assert(hidden_rt > 0);
    assert(streams_rt == hm_streams);
    assert(tokens > 0);
    // A fixed geometry is checked where the instantiation is chosen; the
    // assertions below are the runtime form's contract.
    const int hidden = HIDDEN > 0 ? HIDDEN : hidden_rt;
    const int streams = STREAMS > 0 ? STREAMS : streams_rt;
    const int lowrank = LOWRANK > 0 ? LOWRANK : lowrank_rt;
    assert(hidden % hm_tile_k == 0);
    assert(hidden % hm_up_columns == 0);
    assert(lowrank % hm_tile_k == 0);
    assert(lowrank % hm_down_rows == 0);

    const int hyper = streams * hidden;
    const int base = static_cast<int>(blockIdx.x) * hm_tokens;
    // The last block of a chunk owns fewer than `hm_tokens` tokens. The tile
    // keeps its shape — the MMA has no partial form — dead rows stage zeros and
    // the epilogues drop them, so the block form covers every token count
    // instead of handing the chunk tail back to the tiled kernel.
    const int live = ew_min_int(hm_tokens, tokens - base);
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const int group = lane / 4;
    const int quad = lane % 4;
    assert(live > 0);
    assert(base + live <= tokens);
    assert(hyper % hm_inject_k == 0);
    assert(group < 8);

    // The staging, laid out in bytes because the two phases read different
    // dtypes from the same regions: `a_hi | a_lo` are one f32 staging buffer for
    // the injection, and `b_tile` is `down`'s weight slab or the injection's
    // f32 activation.
    float *const b_tile = shared;
    float *const scales = b_tile + hm_b_rows * hm_slab_stride / 2;
    float *const red = scales + hm_tokens * streams;
    __nv_bfloat16 *const a_hi =
        reinterpret_cast<__nv_bfloat16 *>(red + ew_scratch);
    __nv_bfloat16 *const a_lo = a_hi + hm_tokens * hm_tile_k;
    __nv_bfloat16 *const mixv_hi = a_lo + hm_tokens * hm_tile_k;
    __nv_bfloat16 *const mixv_lo = mixv_hi + hm_tokens * lowrank;

    // One scale per stream of each token, one warp per (token, stream) pair: the
    // warp sums its pair with a lane-strided read and a shuffle reduction, so the
    // phase puts no block barrier on the critical path of a block that is alone
    // on its SM. A dead row reads nothing: the row past `live` is past the end of
    // the activation, and the block-wide tree this replaces read every row of the
    // tile whether it was live or not.
    assert(hm_tokens * streams % ew_warps == 0);
    for (int round = 0; round < hm_tokens * streams / ew_warps; ++round) {
        const int pair = round * ew_warps + warp;
        const int token = pair / streams;
        const int stream = pair % streams;
        assert(token < hm_tokens);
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

    hp_down(hyper_input, norm_weight, mix_down, a_hi, a_lo,
            reinterpret_cast<__nv_bfloat16 *>(b_tile), mixv_hi, mixv_lo, scales,
            base, live, hyper, hidden, streams, lowrank, warp, group, quad);
    hp_up(hyper_input, norm_weight, mix_up, mixed, mixv_hi, mixv_lo,
          reinterpret_cast<__nv_bfloat16 *>(b_tile), scales, base, live, hyper,
          hidden, streams, lowrank, warp, group, quad);
    if (inject_weight != nullptr) {
        assert(injection != nullptr);
        hp_inject(hyper_input, norm_weight, inject_weight, injection, b_tile,
                  scales, base, live, hyper, hidden, streams);
    }
}

// The control's entry point, same geometry dispatch as `ew_hyper_mma_bf16`.
__global__ void __launch_bounds__(ew_threads, 2)
bench_hyper_mma_pre(const float *__restrict__ hyper_input,
                    const __nv_bfloat16 *__restrict__ norm_weight,
                    const __nv_bfloat16 *__restrict__ mix_down,
                    const __nv_bfloat16 *__restrict__ mix_up,
                    const __nv_bfloat16 *__restrict__ inject_weight,
                    float *__restrict__ mixed, float *__restrict__ injection,
                    int tokens, int hidden, int streams, int lowrank,
                    float eps) {
    extern __shared__ float shared[];
    hp_block<hm_prod_hidden, hm_prod_streams, hm_prod_lowrank>(
        hyper_input, norm_weight, mix_down, mix_up, inject_weight, mixed,
        injection, shared, tokens, hidden, streams, lowrank, eps);
}

struct Compare {
    size_t differ = 0;
    float worst = 0.0f;
    size_t inject_differ = 0;
};

Compare compare_outputs(const float *expected_dev, const float *got_dev) {
    std::vector<float> expected(static_cast<size_t>(kTokens) * kHidden);
    std::vector<float> got(static_cast<size_t>(kTokens) * kHidden);
    CHECK(cudaMemcpy(expected.data(), expected_dev,
                     expected.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(got.data(), got_dev, got.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    Compare result;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (std::memcmp(&expected[i], &got[i], sizeof(float)) != 0) {
            result.differ += 1;
            const float delta = std::fabs(expected[i] - got[i]);
            if (delta > result.worst) {
                result.worst = delta;
            }
        }
    }
    std::vector<float> inject_expected(static_cast<size_t>(kTokens) * kStreams);
    std::vector<float> inject_got(static_cast<size_t>(kTokens) * kStreams);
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
    CHECK(cudaMemcpy(g_norm, norm.data(), sizeof(__nv_bfloat16) * norm.size(),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_down, down.data(), sizeof(__nv_bfloat16) * down.size(),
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

    const int blocks = (kTokens + hm_tokens - 1) / hm_tokens;
    // The control: the block at `28b732c`.
    {
        CHECK(cudaFuncSetAttribute(bench_hyper_mma_pre,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(kPreShared)));
        int blocks_per_sm = 0;
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, bench_hyper_mma_pre, ew_threads,
            static_cast<int>(kPreShared)));
        auto launch = [&] {
            bench_hyper_mma_pre<<<blocks, ew_threads, kPreShared>>>(
                g_input, g_norm, g_down, g_up, g_inject, g_mixed_ref,
                g_inject_ref, kTokens, kHidden, kStreams, kLowrank, kEps);
        };
        launch();
        CHECK(cudaDeviceSynchronize());
        const double ms = time_launches(launch, iterations);
        std::printf("%-26s shared %6zu B  %d blk/SM  %8.3f ms  %6.2f TF  "
                    "(control, four-pass injection)\n",
                    "pre (28b732c)", kPreShared, blocks_per_sm, ms,
                    kLaunchFlops / (ms * 1e9));
    }

    // The shipped entry point.
    {
        CHECK(cudaFuncSetAttribute(ew_hyper_mma_bf16,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(kNowShared)));
        int blocks_per_sm = 0;
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, ew_hyper_mma_bf16, ew_threads,
            static_cast<int>(kNowShared)));
        auto launch = [&] {
            ew_hyper_mma_bf16<<<blocks, ew_threads, kNowShared>>>(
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
                    "ew_hyper_mma_bf16", kNowShared, blocks_per_sm, ms,
                    kLaunchFlops / (ms * 1e9), compared.differ, compared.worst,
                    compared.inject_differ);
    }

    // `inject_weight == nullptr` is the final mixer and the tests: check the
    // no-injection form of both blocks too (it is the accumulator-free path).
    {
        CHECK(cudaMemset(g_mixed_ref, 0, sizeof(float) * kTokens * kHidden));
        CHECK(cudaMemset(g_mixed_out, 0, sizeof(float) * kTokens * kHidden));
        bench_hyper_mma_pre<<<blocks, ew_threads, kPreShared>>>(
            g_input, g_norm, g_down, g_up, nullptr, g_mixed_ref, nullptr,
            kTokens, kHidden, kStreams, kLowrank, kEps);
        ew_hyper_mma_bf16<<<blocks, ew_threads, kNowShared>>>(
            g_input, g_norm, g_down, g_up, nullptr, g_mixed_out, nullptr,
            kTokens, kHidden, kStreams, kLowrank, kEps);
        CHECK(cudaDeviceSynchronize());
        const Compare compared = compare_outputs(g_mixed_ref, g_mixed_out);
        std::printf("%-26s mixed %zu differ (worst %.3g)  inject %zu differ\n",
                    "no-injection form", compared.differ, compared.worst,
                    compared.inject_differ);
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
    return 0;
}
