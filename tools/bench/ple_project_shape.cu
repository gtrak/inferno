// What `ple_project_bf16_tiled`'s 559.2 ms is buying, and what a block-tiled
// form of the same arithmetic costs.
//
// The shipped body is one warp per output column and `ple_row_tile` (4) token
// rows, so every weight element is read once per 4-row tile: the PLE layer's two
// projections are 65.5 MB of bf16 and a 16,384-token chunk covers 4,096 row
// tiles, i.e. **268 GB of weight traffic per forward** for 65.5 MB of distinct
// weights. 559.2 ms against 268 GB is 480 GB/s, which is this part's GDDR7 rate:
// the launch is a bandwidth sweep over its own weights, not a GEMM.
//
// Every arm below computes the **same product bit for bit** as the shipped
// kernel - each lane still sums `i = lane, lane + 32, ...` in increasing order
// and the warp still ends with the same `__shfl_down` tree, so the tile only
// changes which rows and columns a warp holds. `check_bits` is what makes that a
// measurement rather than a claim.
//
// The lever is the block's tile, `BM x BN = warps x rows-per-warp x
// cols-per-warp`: weight traffic is `(rows / BM) x W` and activation traffic is
// `(N / BN) x X`, so both terms fall as the tile grows. A lane-strided sum caps
// the warp tile at its own accumulator count (`RT x CT` floats), which is why
// the shipped form's 4-row tile cannot amortise anything: 4 outputs a warp.
//
// Build:
//   nvcc -gencode arch=compute_120a,code=sm_120a -O3 -D__CUDA_ARCH_SPECIFIC__ \
//        -Xptxas -v -o ple_project_shape ple_project_shape.cu
// Run:
//   tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0 ple_project_shape [iterations]

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../../core/src/kernels/ple.cu"

namespace {

// The real checkpoint's PLE geometry: `ple_embed_dim` 2,560 in, `hyperSize`
// 10,240 out for `key_proj`, `hidden_size` 2,560 out for `value_proj`.
constexpr int kIn = 2560;
constexpr int kKeyOut = 10240;
constexpr int kValueOut = 2560;
// One `run_tile_tokens` call, and the tiles a 16,384-token chunk walks.
constexpr int kRows = 1024;
constexpr int kTilesPerChunk = 16;
// Weight bytes the layer reads once if nothing re-reads it.
constexpr double kWeightBytes =
    2.0 * (static_cast<double>(kKeyOut) * kIn + static_cast<double>(kValueOut) * kIn);

float *g_x = nullptr;
__nv_bfloat16 *g_key = nullptr;
__nv_bfloat16 *g_value = nullptr;
float *g_key_out = nullptr;
float *g_value_out = nullptr;
float *g_key_ref = nullptr;
float *g_value_ref = nullptr;
// Where an arm writes: `check_bits` points it at the shipped form's buffer and
// then at the arm's own, so the two launches differ only in the kernel.
float *g_key_target = nullptr;
float *g_value_target = nullptr;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error %s at line %d: %s\n", what, line,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}

#define CHECK(call) check(call, #call, __LINE__)

// --- the block-tiled form -------------------------------------------------

// `RT` rows x `CT` columns a warp owns, `WR x WC` warps a block, `KSLAB` deep a
// stage. `THREADS = 32 * WR * WC`. Same fma order as `ple_project_tiled_body`.
// `MODE` is the ablation axis and every arm above 0 computes a wrong answer on
// purpose: 1 stages and reduces nothing, 2 reduces from a stage loaded once.
// They are how the staging cost and the accumulate cost are separated without a
// performance counter (this box refuses `ERR_NVGPUCTRPERM`).
template <typename Weight, int RT, int CT, int WR, int WC, int KSLAB, int MODE = 0>
__global__ void __launch_bounds__(32 * WR * WC) ple_project_block(
    const float *__restrict__ x, const Weight *__restrict__ weight,
    float *__restrict__ out, int rows, int in_features, int out_features,
    int out_row_stride, int out_first) {
    constexpr int THREADS = 32 * WR * WC;
    constexpr int BM = WR * RT;
    constexpr int BN = WC * CT;
    // One float of slack per shared row: with an odd stride, lane `l` of a warp
    // hits bank `(row_base + l) % 32`, so the strided read is conflict free.
    constexpr int KSTRIDE = KSLAB + 1;
    __shared__ float xs[BM][KSTRIDE];
    __shared__ float ws[BN][KSTRIDE];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int warp_row0 = (warp / WC) * RT;
    const int warp_col0 = (warp % WC) * CT;
    const int row_base = static_cast<int>(blockIdx.y) * BM;
    const int col_base = static_cast<int>(blockIdx.x) * BN;

    float acc[RT][CT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        #pragma unroll
        for (int c = 0; c < CT; ++c) {
            acc[r][c] = 0.0f;
        }
    }

    for (int k0 = 0; k0 < in_features; k0 += KSLAB) {
        if (MODE != 2 || k0 == 0) {
        for (int index = tid; index < BM * KSLAB; index += THREADS) {
            const int r = index / KSLAB;
            const int i = index % KSLAB;
            const int row = row_base + r;
            const bool live = row < rows && k0 + i < in_features;
            xs[r][i] = live
                           ? x[static_cast<size_t>(row) * in_features + k0 + i]
                           : 0.0f;
        }
        for (int index = tid; index < BN * KSLAB; index += THREADS) {
            const int c = index / KSLAB;
            const int i = index % KSLAB;
            const int col = col_base + c;
            const bool live = col < out_features && k0 + i < in_features;
            ws[c][i] =
                live
                    ? ple_proj_weight(
                          weight[static_cast<size_t>(col) * in_features + k0 + i])
                    : 0.0f;
        }
        }
        __syncthreads();

        if (MODE != 1) {
            #pragma unroll
            for (int j = 0; j < KSLAB / 32; ++j) {
                const int i = j * 32 + lane;
                float wv[CT];
                #pragma unroll
                for (int c = 0; c < CT; ++c) {
                    wv[c] = (MODE == 3) ? 1.0001f : ws[warp_col0 + c][i];
                }
                #pragma unroll
                for (int r = 0; r < RT; ++r) {
                    const float xv =
                        (MODE == 4) ? 1.0002f : xs[warp_row0 + r][i];
                    #pragma unroll
                    for (int c = 0; c < CT; ++c) {
                        acc[r][c] = fmaf(xv, wv[c], acc[r][c]);
                    }
                }
            }
        } else {
            acc[0][0] += ws[warp_col0][lane] + xs[warp_row0][lane];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        #pragma unroll
        for (int c = 0; c < CT; ++c) {
            float total = acc[r][c];
            #pragma unroll
            for (int offset = ple_warp / 2; offset > 0; offset /= 2) {
                total += __shfl_down_sync(0xffffffffu, total, offset);
            }
            const int row = row_base + warp_row0 + r;
            const int col = col_base + warp_col0 + c;
            if (lane == 0 && row < rows && col < out_features) {
                out[static_cast<size_t>(row) * out_row_stride + out_first + col] =
                    total;
            }
        }
    }
}

// `ple_project_block` with both shared tiles **transposed**, so a thread's 8 rows
// and 8 columns are each 8 contiguous words and come in as 2 x `lds.128` instead
// of 8 x `lds.32`: 16 loads a step become 4.
//
// The price is on the store side, and it is structural: a 16-byte-aligned shared
// row needs a stride that is a multiple of 4 words, which pins every bank index to
// a multiple of 4, so a store whose lanes differ in the row index is 4-way
// conflicted (lanes i and i+8 land in the same bank group). A stride that would
// make the store conflict-free is odd, and an odd stride cannot hold a `float4`.
// So the staging write gets 4x more expensive per instruction while the accumulate
// read gets 4x fewer instructions - which is why this is measured rather than
// argued.
template <typename Weight, int RT, int CT, int WR, int WC, int STAGE, int MODE = 0>
__global__ void __launch_bounds__(32 * WR * WC) ple_project_block_v4(
    const float *__restrict__ x, const Weight *__restrict__ weight,
    float *__restrict__ out, int rows, int in_features, int out_features,
    int out_row_stride, int out_first) {
    constexpr int THREADS = 32 * WR * WC;
    constexpr int BM = WR * RT;
    constexpr int BN = WC * CT;
    static_assert(RT % 4 == 0 && CT % 4 == 0, "a vectorised tile is 4-wide");
    constexpr int XS = BM + 4;   // words in one xs row, 16-byte aligned
    constexpr int WS = BN + 4;
    __shared__ float xs[STAGE][XS];
    __shared__ float ws[STAGE][WS];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int warp_row0 = (warp / WC) * RT;
    const int warp_col0 = (warp % WC) * CT;
    const int row_base = static_cast<int>(blockIdx.y) * BM;
    const int col_base = static_cast<int>(blockIdx.x) * BN;

    float acc[RT][CT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        #pragma unroll
        for (int c = 0; c < CT; ++c) {
            acc[r][c] = 0.0f;
        }
    }

    for (int k0 = 0; k0 < in_features; k0 += STAGE) {
        if (MODE != 2 || k0 == 0) {
        for (int index = tid; index < BM * STAGE; index += THREADS) {
            const int r = index / STAGE;
            const int i = index % STAGE;
            const int row = row_base + r;
            const bool live = row < rows && k0 + i < in_features;
            xs[i][r] = live ? x[static_cast<size_t>(row) * in_features + k0 + i]
                            : 0.0f;
        }
        for (int index = tid; index < BN * STAGE; index += THREADS) {
            const int c = index / STAGE;
            const int i = index % STAGE;
            const int col = col_base + c;
            const bool live = col < out_features && k0 + i < in_features;
            ws[i][c] = live
                           ? ple_proj_weight(weight[static_cast<size_t>(col) *
                                                        in_features + k0 + i])
                           : 0.0f;
        }
        }
        __syncthreads();

        if (MODE != 1) {
        #pragma unroll
        for (int j = 0; j < STAGE / 32; ++j) {
            const int i = j * 32 + lane;
            const float4 xa = *reinterpret_cast<const float4 *>(&xs[i][warp_row0]);
            const float4 xb =
                *reinterpret_cast<const float4 *>(&xs[i][warp_row0 + 4]);
            const float4 wa = *reinterpret_cast<const float4 *>(&ws[i][warp_col0]);
            const float4 wb =
                *reinterpret_cast<const float4 *>(&ws[i][warp_col0 + 4]);
            const float xv[RT] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            const float wv[CT] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
            #pragma unroll
            for (int r = 0; r < RT; ++r) {
                #pragma unroll
                for (int c = 0; c < CT; ++c) {
                    acc[r][c] = fmaf(xv[r], wv[c], acc[r][c]);
                }
            }
        }
        } else {
            acc[0][0] += xs[0][warp_row0] + ws[0][warp_col0];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        #pragma unroll
        for (int c = 0; c < CT; ++c) {
            float total = acc[r][c];
            for (int offset = ple_warp / 2; offset > 0; offset /= 2) {
                total += __shfl_down_sync(0xffffffffu, total, offset);
            }
            const int row = row_base + warp_row0 + r;
            const int col = col_base + warp_col0 + c;
            if (lane == 0 && row < rows && col < out_features) {
                out[static_cast<size_t>(row) * out_row_stride + out_first + col] =
                    total;
            }
        }
    }
}

// `ple_project_block_v4` with the **store** vectorised too.
//
// The transposed store is what the measure caught: staging went 80.3 -> 139.3 ms
// when the layout was transposed, because a scalar `sts.32` has 32 lanes in one
// phase and needs 32 distinct bank indices, which a 16-byte-aligned row stride
// (a multiple of 4 words, so every index is a multiple of 4) cannot give - lanes
// i and i+8 collide, 4-way. A `sts.128` only has **8 lanes a phase**, so the same
// stride is conflict-free, and one instruction moves four columns' worth of an
// xs row: the four values are four *rows* of the global matrix at the same k, so
// the global side stays coalesced (lanes cover consecutive k).
template <typename Weight, int RT, int CT, int WR, int WC, int STAGE, int MODE = 0>
__global__ void __launch_bounds__(32 * WR * WC) ple_project_block_v4s(
    const float *__restrict__ x, const Weight *__restrict__ weight,
    float *__restrict__ out, int rows, int in_features, int out_features,
    int out_row_stride, int out_first) {
    constexpr int THREADS = 32 * WR * WC;
    constexpr int BM = WR * RT;
    constexpr int BN = WC * CT;
    constexpr int XS = BM + 4;
    constexpr int WS = BN + 4;
    constexpr int XGROUPS = BM / 4;
    constexpr int WGROUPS = BN / 4;
    __shared__ float xs[STAGE][XS];
    __shared__ float ws[STAGE][WS];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int warp_row0 = (warp / WC) * RT;
    const int warp_col0 = (warp % WC) * CT;
    const int row_base = static_cast<int>(blockIdx.y) * BM;
    const int col_base = static_cast<int>(blockIdx.x) * BN;

    float acc[RT][CT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        #pragma unroll
        for (int c = 0; c < CT; ++c) {
            acc[r][c] = 0.0f;
        }
    }

    for (int k0 = 0; k0 < in_features; k0 += STAGE) {
        if (MODE != 2 || k0 == 0) {
        // One `sts.128` per four columns of an xs row; lanes cover consecutive k.
        for (int index = tid; index < XGROUPS * STAGE; index += THREADS) {
            const int g = index / STAGE;
            const int i = index % STAGE;
            const int r0 = g * 4;
            float4 value = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (k0 + i < in_features) {
                const size_t column = static_cast<size_t>(k0 + i);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int row = row_base + r0 + q;
                    const float loaded =
                        row < rows
                            ? x[static_cast<size_t>(row) * in_features + column]
                            : 0.0f;
                    (&value.x)[q] = loaded;
                }
            }
            *reinterpret_cast<float4 *>(&xs[i][r0]) = value;
        }
        for (int index = tid; index < WGROUPS * STAGE; index += THREADS) {
            const int g = index / STAGE;
            const int i = index % STAGE;
            const int c0 = g * 4;
            float4 value = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (k0 + i < in_features) {
                const size_t column = static_cast<size_t>(k0 + i);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int col = col_base + c0 + q;
                    const float loaded =
                        col < out_features
                            ? ple_proj_weight(
                                  weight[static_cast<size_t>(col) * in_features +
                                         column])
                            : 0.0f;
                    (&value.x)[q] = loaded;
                }
            }
            *reinterpret_cast<float4 *>(&ws[i][c0]) = value;
        }
        }
        __syncthreads();

        if (MODE != 1) {
        #pragma unroll
        for (int j = 0; j < STAGE / 32; ++j) {
            const int i = j * 32 + lane;
            const float4 xa = *reinterpret_cast<const float4 *>(&xs[i][warp_row0]);
            const float4 xb =
                *reinterpret_cast<const float4 *>(&xs[i][warp_row0 + 4]);
            const float4 wa = *reinterpret_cast<const float4 *>(&ws[i][warp_col0]);
            const float4 wb =
                *reinterpret_cast<const float4 *>(&ws[i][warp_col0 + 4]);
            const float xv[RT] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            const float wv[CT] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
            #pragma unroll
            for (int r = 0; r < RT; ++r) {
                #pragma unroll
                for (int c = 0; c < CT; ++c) {
                    acc[r][c] = fmaf(xv[r], wv[c], acc[r][c]);
                }
            }
        }
        } else {
            acc[0][0] += xs[0][warp_row0] + ws[0][warp_col0];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        #pragma unroll
        for (int c = 0; c < CT; ++c) {
            float total = acc[r][c];
            for (int offset = ple_warp / 2; offset > 0; offset /= 2) {
                total += __shfl_down_sync(0xffffffffu, total, offset);
            }
            const int row = row_base + warp_row0 + r;
            const int col = col_base + warp_col0 + c;
            if (lane == 0 && row < rows && col < out_features) {
                out[static_cast<size_t>(row) * out_row_stride + out_first + col] =
                    total;
            }
        }
    }
}

// `ple_project_block_v4` with the staging **prefetched one slab ahead**: the
// global loads for slab n+1 are issued into registers before slab n is
// accumulated, and only stored into shared memory after the accumulate's
// `__syncthreads`. The load latency then hides behind arithmetic instead of being
// paid between two barriers, and no second shared buffer is needed - the register
// file pays for the overlap instead, `(BM + BN) * STAGE / threads` floats a
// thread.
//
// `PX` / `PW` choose which tile is prefetched, which is the only knob that matters
// when the register budget is tight: the activation tile is `(N / BN)` passes over
// 168 MB (53.8 GB at a 32-column tile) against the weight tile's 33.5 GB, so it is
// the one worth hiding first.
template <typename Weight, int RT, int CT, int WR, int WC, int STAGE, bool PX,
          bool PW>
__global__ void __launch_bounds__(32 * WR * WC) ple_project_block_pipe(
    const float *__restrict__ x, const Weight *__restrict__ weight,
    float *__restrict__ out, int rows, int in_features, int out_features,
    int out_row_stride, int out_first) {
    constexpr int THREADS = 32 * WR * WC;
    constexpr int BM = WR * RT;
    constexpr int BN = WC * CT;
    constexpr int XS = BM + 4;
    constexpr int WS = BN + 4;
    constexpr int XCOUNT = PX ? (BM * STAGE) / THREADS : 1;
    constexpr int WCOUNT = PW ? (BN * STAGE) / THREADS : 1;
    __shared__ float xs[STAGE][XS];
    __shared__ float ws[STAGE][WS];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int warp_row0 = (warp / WC) * RT;
    const int warp_col0 = (warp % WC) * CT;
    const int row_base = static_cast<int>(blockIdx.y) * BM;
    const int col_base = static_cast<int>(blockIdx.x) * BN;

    float xpre[XCOUNT];
    float wpre[WCOUNT];
    float acc[RT][CT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        #pragma unroll
        for (int c = 0; c < CT; ++c) {
            acc[r][c] = 0.0f;
        }
    }

    // One slab loader, used for the prologue and for whichever tile is not
    // prefetched (zero-filled outside the matrix, as the accumulate is
    // unpredicated).
    auto load_x = [&](int k0) {
        for (int index = tid; index < BM * STAGE; index += THREADS) {
            const int r = index / STAGE;
            const int i = index % STAGE;
            const int row = row_base + r;
            const bool live = row < rows && k0 + i < in_features;
            xs[i][r] = live ? x[static_cast<size_t>(row) * in_features + k0 + i]
                            : 0.0f;
        }
    };
    auto load_w = [&](int k0) {
        for (int index = tid; index < BN * STAGE; index += THREADS) {
            const int c = index / STAGE;
            const int i = index % STAGE;
            const int col = col_base + c;
            const bool live = col < out_features && k0 + i < in_features;
            ws[i][c] = live
                           ? ple_proj_weight(weight[static_cast<size_t>(col) *
                                                        in_features + k0 + i])
                           : 0.0f;
        }
    };
    auto fetch_x = [&](int k0) {
        #pragma unroll
        for (int t = 0; t < XCOUNT; ++t) {
            const int index = tid + t * THREADS;
            const int r = index / STAGE;
            const int i = index % STAGE;
            const int row = row_base + r;
            const bool live = row < rows && k0 + i < in_features;
            xpre[t] = live ? x[static_cast<size_t>(row) * in_features + k0 + i]
                           : 0.0f;
        }
    };
    auto fetch_w = [&](int k0) {
        #pragma unroll
        for (int t = 0; t < WCOUNT; ++t) {
            const int index = tid + t * THREADS;
            const int c = index / STAGE;
            const int i = index % STAGE;
            const int col = col_base + c;
            const bool live = col < out_features && k0 + i < in_features;
            wpre[t] = live ? ple_proj_weight(weight[static_cast<size_t>(col) *
                                                     in_features + k0 + i])
                           : 0.0f;
        }
    };
    auto store_x = [&]() {
        #pragma unroll
        for (int t = 0; t < XCOUNT; ++t) {
            const int index = tid + t * THREADS;
            const int r = index / STAGE;
            const int i = index % STAGE;
            xs[i][r] = xpre[t];
        }
    };
    auto store_w = [&]() {
        #pragma unroll
        for (int t = 0; t < WCOUNT; ++t) {
            const int index = tid + t * THREADS;
            const int c = index / STAGE;
            const int i = index % STAGE;
            ws[i][c] = wpre[t];
        }
    };

    load_x(0);
    load_w(0);
    __syncthreads();

    for (int k0 = 0; k0 < in_features; k0 += STAGE) {
        const bool next = k0 + STAGE < in_features;
        // Issued before the accumulate and consumed after it: the latency of the
        // next slab's global loads is spent doing this slab's fmas.
        if (PX && next) fetch_x(k0 + STAGE);
        if (PW && next) fetch_w(k0 + STAGE);

        #pragma unroll
        for (int j = 0; j < STAGE / 32; ++j) {
            const int i = j * 32 + lane;
            const float4 xa = *reinterpret_cast<const float4 *>(&xs[i][warp_row0]);
            const float4 xb =
                *reinterpret_cast<const float4 *>(&xs[i][warp_row0 + 4]);
            const float4 wa = *reinterpret_cast<const float4 *>(&ws[i][warp_col0]);
            const float4 wb =
                *reinterpret_cast<const float4 *>(&ws[i][warp_col0 + 4]);
            const float xv[RT] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            const float wv[CT] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
            #pragma unroll
            for (int r = 0; r < RT; ++r) {
                #pragma unroll
                for (int c = 0; c < CT; ++c) {
                    acc[r][c] = fmaf(xv[r], wv[c], acc[r][c]);
                }
            }
        }
        __syncthreads();
        // Only now may the buffers be overwritten.
        if (next) {
            if (PX) {
                store_x();
            } else {
                load_x(k0 + STAGE);
            }
            if (PW) {
                store_w();
            } else {
                load_w(k0 + STAGE);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        #pragma unroll
        for (int c = 0; c < CT; ++c) {
            float total = acc[r][c];
            for (int offset = ple_warp / 2; offset > 0; offset /= 2) {
                total += __shfl_down_sync(0xffffffffu, total, offset);
            }
            const int row = row_base + warp_row0 + r;
            const int col = col_base + warp_col0 + c;
            if (lane == 0 && row < rows && col < out_features) {
                out[static_cast<size_t>(row) * out_row_stride + out_first + col] =
                    total;
            }
        }
    }
}

// The shipped dispatch: `columns = ceil(out / 8)` blocks by `ceil(rows / 4)`.
void launch_shipped(bool key, int rows) {
    const int out_features = key ? kKeyOut : kValueOut;
    const int columns = (out_features + 7) / 8;
    const int row_tiles = (rows + 3) / 4;
    ple_project_bf16_tiled<<<dim3(columns, row_tiles),
                            ple_threads>>>(g_x, key ? g_key : g_value,
                                           key ? g_key_target : g_value_target,
                                           rows, kIn, out_features);
}

template <int RT, int CT, int WR, int WC, int KSLAB, int MODE = 0>
void launch_block(bool key, int rows) {
    constexpr int BM = WR * RT;
    constexpr int BN = WC * CT;
    const int out_features = key ? kKeyOut : kValueOut;
    const dim3 grid((out_features + BN - 1) / BN, (rows + BM - 1) / BM);
    ple_project_block<__nv_bfloat16, RT, CT, WR, WC, KSLAB, MODE>
        <<<grid, 32 * WR * WC>>>(g_x, key ? g_key : g_value,
                                 key ? g_key_target : g_value_target, rows, kIn,
                                 out_features, out_features, 0);
}

// --- what the FP32 pipe on this part actually delivers ---------------------
//
// The block arms are priced against the FFMA peak (11.85 T FMA/s), and a
// denominator nobody has measured on this box is what turns a ratio into a
// story. These two arms measure it: 32 independent accumulators in registers,
// fed from registers in the first and from shared memory in the second, which
// separates the pipe's rate from the cost of feeding it.
template <int LDS>
__global__ void __launch_bounds__(512) fma_rate(const float *__restrict__ source,
                                                float *__restrict__ out,
                                                int iterations) {
    __shared__ float tile[1025];
    float acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        acc[i] = static_cast<float>(threadIdx.x + i) * 1e-6f;
    }
    tile[threadIdx.x] = 1.0f + 1e-7f * static_cast<float>(threadIdx.x);
    tile[threadIdx.x + 512] = 1.0f + 2e-7f * static_cast<float>(threadIdx.x);
    __syncthreads();
    const float b = 1.0f + 1e-7f;
    const int at = static_cast<int>(threadIdx.x);
    for (int step = 0; step < iterations; ++step) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float operand =
                LDS ? tile[(at + i * 16 + step) % 512] : b;
            acc[i] = fmaf(acc[i], operand, 1e-9f);
        }
    }
    float total = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        total += acc[i];
    }
    if (threadIdx.x == 0) {
        out[blockIdx.x] = total + source[0];
    }
}

// **Is the accumulate loop bound by shared-memory instructions or by shared-memory
// bytes?** The block kernel's inner step is 16 loads feeding 64 fmas, and the two
// ways to relieve that are opposite: vectorising the loads (4 x 128-bit instead of
// 16 x 32-bit, same bytes) helps only if the limiter is *instruction count*, and it
// buys exactly nothing if the limiter is the bank/byte throughput - which is what a
// `16 LDS -> 4` hoist bought on `gemv_q8_rows_mma32_staged` (0 %), because that
// kernel was bandwidth-bound and its instructions were free.
//
// Same ratio as the kernel (8 words, 32 fmas), same bytes in both arms, and the
// only difference is 8 conflict-free 32-bit loads against 2 conflict-free 128-bit
// loads.
template <int VEC>
__global__ void __launch_bounds__(512) lds_rate(float *__restrict__ out,
                                                int iterations) {
    __shared__ float scal[1024];
    __shared__ float4 vecs[64];
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int warp = static_cast<int>(threadIdx.x) / 32;
    float acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        acc[i] = static_cast<float>(threadIdx.x + i) * 1e-6f;
    }
    for (int i = static_cast<int>(threadIdx.x); i < 1024; i += 512) {
        scal[i] = 1.0f + 1e-7f * static_cast<float>(i);
    }
    if (threadIdx.x < 64) {
        vecs[threadIdx.x] = make_float4(1.0f, 1.0f + 1e-7f, 1.0f + 2e-7f,
                                        1.0f + 3e-7f);
    }
    __syncthreads();
    const int phase = lane + warp * 32;
    for (int step = 0; step < iterations; ++step) {
        float t[8];
        if (VEC) {
            const float4 a = vecs[(lane + step) & 31];
            const float4 b = vecs[(lane + step + 32) & 63];
            t[0] = a.x; t[1] = a.y; t[2] = a.z; t[3] = a.w;
            t[4] = b.x; t[5] = b.y; t[6] = b.z; t[7] = b.w;
        } else {
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                t[q] = scal[(phase + q * 32 + step) & 1023];
            }
        }
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[q * 4 + i] = fmaf(acc[q * 4 + i], t[q], 1e-9f);
            }
        }
    }
    float total = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        total += acc[i];
    }
    if (threadIdx.x == 0) {
        out[blockIdx.x] = total;
    }
}

void report_lds_rate(int iterations) {
    float *out = nullptr;
    CHECK(cudaMalloc(&out, 4 * 72));
    constexpr int blocks = 72;
    const double flops = 2.0 * blocks * 512.0 * 32.0 * iterations;
    for (int vec = 0; vec < 2; ++vec) {
        if (vec == 0) {
            lds_rate<0><<<blocks, 512>>>(out, iterations);
        } else {
            lds_rate<1><<<blocks, 512>>>(out, iterations);
        }
        CHECK(cudaDeviceSynchronize());
        cudaEvent_t start, stop;
        CHECK(cudaEventCreate(&start));
        CHECK(cudaEventCreate(&stop));
        CHECK(cudaEventRecord(start));
        if (vec == 0) {
            lds_rate<0><<<blocks, 512>>>(out, iterations);
        } else {
            lds_rate<1><<<blocks, 512>>>(out, iterations);
        }
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        std::printf("%-22s %9.3f %8.1f TF  %.2f words a cycle a SM\n",
                    vec ? "8 words, 2 x lds.128" : "8 words, 8 x lds.32", ms,
                    flops / (ms * 1e9),
                    blocks * 512.0 * 32.0 * iterations / 32.0 /
                        (ms * 1e-3) / 36.0 / 2.8e9);
        CHECK(cudaEventDestroy(start));
        CHECK(cudaEventDestroy(stop));
    }
    CHECK(cudaFree(out));
}

// 23.7 TFLOP/s is the card's f32-FFMA peak (4,608 lanes at 2.57 GHz), and it
// counts an FMA as two FLOP.
void report_fma_rate(int iterations) {
    float *source = nullptr;
    float *out = nullptr;
    CHECK(cudaMalloc(&source, 4 * 8));
    CHECK(cudaMalloc(&out, 4 * 72));
    constexpr int blocks = 72;   // two per SM
    const double flops = 2.0 * blocks * 512.0 * 32.0 * iterations;
    for (int lds = 0; lds < 2; ++lds) {
        if (lds == 0) {
            fma_rate<0><<<blocks, 512>>>(source, out, iterations);
        } else {
            fma_rate<1><<<blocks, 512>>>(source, out, iterations);
        }
        CHECK(cudaDeviceSynchronize());
        cudaEvent_t start, stop;
        CHECK(cudaEventCreate(&start));
        CHECK(cudaEventCreate(&stop));
        CHECK(cudaEventRecord(start));
        if (lds == 0) {
            fma_rate<0><<<blocks, 512>>>(source, out, iterations);
        } else {
            fma_rate<1><<<blocks, 512>>>(source, out, iterations);
        }
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        std::printf("%-22s %9.3f %8.1f TF (%.0f%% of 23.7)\n",
                    lds ? "fma + 1 lds a step" : "fma, registers only", ms,
                    flops / (ms * 1e9),
                    100.0 * flops / (ms * 1e9) / 23.7);
        CHECK(cudaEventDestroy(start));
        CHECK(cudaEventDestroy(stop));
    }
    CHECK(cudaFree(source));
    CHECK(cudaFree(out));
}

template <int RT, int CT, int WR, int WC, int STAGE, int MODE = 0>
void launch_block_v4(bool key, int rows) {
    constexpr int BM = WR * RT;
    constexpr int BN = WC * CT;
    const int out_features = key ? kKeyOut : kValueOut;
    const dim3 grid((out_features + BN - 1) / BN, (rows + BM - 1) / BM);
    ple_project_block_v4<__nv_bfloat16, RT, CT, WR, WC, STAGE, MODE>
        <<<grid, 32 * WR * WC>>>(g_x, key ? g_key : g_value,
                                 key ? g_key_target : g_value_target, rows, kIn,
                                 out_features, out_features, 0);
}

template <int RT, int CT, int WR, int WC, int STAGE, bool PX, bool PW>
void launch_block_pipe(bool key, int rows) {
    constexpr int BM = WR * RT;
    constexpr int BN = WC * CT;
    const int out_features = key ? kKeyOut : kValueOut;
    const dim3 grid((out_features + BN - 1) / BN, (rows + BM - 1) / BM);
    ple_project_block_pipe<__nv_bfloat16, RT, CT, WR, WC, STAGE, PX, PW>
        <<<grid, 32 * WR * WC>>>(g_x, key ? g_key : g_value,
                                 key ? g_key_target : g_value_target, rows, kIn,
                                 out_features, out_features, 0);
}

template <int RT, int CT, int WR, int WC, int STAGE, int MODE = 0>
void launch_block_v4s(bool key, int rows) {
    constexpr int BM = WR * RT;
    constexpr int BN = WC * CT;
    const int out_features = key ? kKeyOut : kValueOut;
    const dim3 grid((out_features + BN - 1) / BN, (rows + BM - 1) / BM);
    ple_project_block_v4s<__nv_bfloat16, RT, CT, WR, WC, STAGE, MODE>
        <<<grid, 32 * WR * WC>>>(g_x, key ? g_key : g_value,
                                 key ? g_key_target : g_value_target, rows, kIn,
                                 out_features, out_features, 0);
}

// --- timing ---------------------------------------------------------------

struct Report {
    const char *name;
    double ms = 0.0;
    long long checksum = 0;
};

// One arm: `kTilesPerChunk` calls of each projection, the way the forward runs
// them, `iterations` times after `warmups`.
double time_arm(void (*launch)(bool, int), int iterations, int warmups) {
    for (int w = 0; w < warmups; ++w) {
        for (int tile = 0; tile < kTilesPerChunk; ++tile) {
            launch(true, kRows);
            launch(false, kRows);
        }
    }
    CHECK(cudaDeviceSynchronize());
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    CHECK(cudaEventRecord(start));
    for (int it = 0; it < iterations; ++it) {
        for (int tile = 0; tile < kTilesPerChunk; ++tile) {
            launch(true, kRows);
            launch(false, kRows);
        }
    }
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return static_cast<double>(ms) / iterations;
}

// The engine's shipped kernel: `ple_project_bf16_block` itself, from `ple.cu`,
// on a row-tile-fastest grid (`blockIdx.x` walks the rows, so the blocks in
// flight share one weight column tile). Every other arm in this file is a copy
// of that body, kept for the ablations; this one is the thing the engine runs.
void launch_engine_block(bool key, int rows) {
    const int out_features = key ? kKeyOut : kValueOut;
    const dim3 grid(rows / (ple_block_rows * ple_block_warp_rows),
                    out_features / (ple_block_cols * ple_block_warp_cols));
    ple_project_bf16_block<<<grid, ple_block_threads>>>(
        g_x, key ? g_key : g_value, key ? g_key_target : g_value_target, rows, kIn,
        out_features);
}

// Runs the shipped form and `launch` on the same rows and compares every word.
long long check_bits(void (*launch)(bool, int), const char *name) {
    auto run = [](void (*fn)(bool, int), float *key_out, float *value_out) {
        CHECK(cudaMemset(key_out, 0, sizeof(float) * kRows * kKeyOut));
        CHECK(cudaMemset(value_out, 0, sizeof(float) * kRows * kValueOut));
        g_key_target = key_out;
        g_value_target = value_out;
        fn(true, kRows);
        fn(false, kRows);
        CHECK(cudaDeviceSynchronize());
    };
    run(launch_shipped, g_key_ref, g_value_ref);
    run(launch, g_key_out, g_value_out);
    g_key_target = g_key_out;
    g_value_target = g_value_out;
    std::vector<float> key_ref(static_cast<size_t>(kRows) * kKeyOut);
    std::vector<float> key_got(key_ref.size());
    std::vector<float> value_ref(static_cast<size_t>(kRows) * kValueOut);
    std::vector<float> value_got(value_ref.size());
    CHECK(cudaMemcpy(key_ref.data(), g_key_ref, key_ref.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(key_got.data(), g_key_out, key_got.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(value_ref.data(), g_value_ref,
                     value_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(value_got.data(), g_value_out,
                     value_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    long long moved = 0;
    for (size_t i = 0; i < key_ref.size(); ++i) {
        if (std::memcmp(&key_ref[i], &key_got[i], sizeof(float)) != 0) ++moved;
    }
    for (size_t i = 0; i < value_ref.size(); ++i) {
        if (std::memcmp(&value_ref[i], &value_got[i], sizeof(float)) != 0) ++moved;
    }
    double sum = 0.0;
    for (float v : key_ref) sum += v;
    std::printf("%-22s %s, key sum %.6f\n", name,
                moved == 0 ? "bit-identical to the shipped form" : "DIFFERS",
                sum);
    return moved;
}

// Fills a device buffer from a host scratch buffer: the arms read the bytes as
// f32 / bf16 and need only agreement between them, not realistic values.
void fill_device(void *device, size_t bytes) {
    std::vector<unsigned char> host(bytes);
    unsigned int state = 12345u;
    for (size_t i = 0; i < bytes; ++i) {
        state = state * 1664525u + 1013904223u;
        host[i] = static_cast<unsigned char>(state >> 24);
    }
    CHECK(cudaMemcpy(device, host.data(), bytes, cudaMemcpyHostToDevice));
}

}  // namespace

int main(int argc, char **argv) {
    const int iterations = argc > 1 ? std::atoi(argv[1]) : 7;

    CHECK(cudaMalloc(&g_x, sizeof(float) * kRows * kIn));
    CHECK(cudaMalloc(&g_key, sizeof(__nv_bfloat16) * kKeyOut * kIn));
    CHECK(cudaMalloc(&g_value, sizeof(__nv_bfloat16) * kValueOut * kIn));
    CHECK(cudaMalloc(&g_key_out, sizeof(float) * kRows * kKeyOut));
    CHECK(cudaMalloc(&g_value_out, sizeof(float) * kRows * kValueOut));
    CHECK(cudaMalloc(&g_key_ref, sizeof(float) * kRows * kKeyOut));
    CHECK(cudaMalloc(&g_value_ref, sizeof(float) * kRows * kValueOut));

    // Filled with bytes and read as f32 / bf16: the values need not be
    // realistic, only identical between the arms.
    fill_device(g_x, sizeof(float) * kRows * kIn);
    fill_device(g_key, sizeof(__nv_bfloat16) * kKeyOut * kIn);
    fill_device(g_value, sizeof(__nv_bfloat16) * kValueOut * kIn);

    std::printf(
        "PLE projections, rows %d x %d tiles = %d tokens a chunk, K %d, "
        "N %d + %d\n  weight bytes a chunk that re-reads nothing: %.1f MB\n\n",
        kRows, kTilesPerChunk, kRows * kTilesPerChunk, kIn, kKeyOut, kValueOut,
        kWeightBytes / 1e6);

    struct Arm {
        const char *name;
        void (*launch)(bool, int);
        int bm;
        int bn;
    };
    const Arm arms[] = {
        {"shipped (4 rows/warp)", launch_shipped, 4, 8},
        {"engine block 32x32", launch_engine_block, 32, 32},
        {"block 32x8 rt4 ct8", launch_block<4, 8, 8, 1, 128>, 32, 8},
        {"block 32x16 rt8 ct8", launch_block<8, 8, 4, 2, 128>, 32, 16},
        {"block 64x16 rt8 ct8", launch_block<8, 8, 8, 2, 128>, 64, 16},
        {"block 32x32 rt8 ct8", launch_block<8, 8, 4, 4, 128>, 32, 32},
        {"block 64x16 rt16 ct4", launch_block<16, 4, 4, 4, 128>, 64, 16},
        {"block 64x32 rt8 ct8", launch_block<8, 8, 8, 4, 128>, 64, 32},
        {"block 128x16 rt8 ct8", launch_block<8, 8, 16, 2, 128>, 128, 16},
        {"block 64x16 k256", launch_block<8, 8, 8, 2, 256>, 64, 16},
        {"32x32 ablate stage", launch_block<8, 8, 4, 4, 128, 1>, 32, 32},
        {"32x32 ablate acc", launch_block<8, 8, 4, 4, 128, 2>, 32, 32},
        {"64x16 ablate stage", launch_block<8, 8, 8, 2, 256, 1>, 64, 16},
        {"64x16 ablate acc", launch_block<8, 8, 8, 2, 256, 2>, 64, 16},
        {"block 32x32 k256", launch_block<8, 8, 4, 4, 256>, 32, 32},
        {"v4 32x32 k256", launch_block_v4<8, 8, 4, 4, 256>, 32, 32},
        {"v4 32x32 k128", launch_block_v4<8, 8, 4, 4, 128>, 32, 32},
        {"v4 64x16 k256", launch_block_v4<8, 8, 8, 2, 256>, 64, 16},
        {"v4 32x32 k256 ab stage", launch_block_v4<8, 8, 4, 4, 256, 1>, 32, 32},
        {"v4 32x32 k256 ab acc", launch_block_v4<8, 8, 4, 4, 256, 2>, 32, 32},
        {"v4s 32x32 k256", launch_block_v4s<8, 8, 4, 4, 256>, 32, 32},
        {"v4s 32x32 k256 ab stage", launch_block_v4s<8, 8, 4, 4, 256, 1>, 32, 32},
        {"v4s 32x32 k256 ab acc", launch_block_v4s<8, 8, 4, 4, 256, 2>, 32, 32},
        {"v4s 32x32 k128", launch_block_v4s<8, 8, 4, 4, 128>, 32, 32},
        {"v4s 64x16 k256", launch_block_v4s<8, 8, 8, 2, 256>, 64, 16},
        {"pipe 32x32 k128 xw", launch_block_pipe<8, 8, 4, 4, 128, true, true>, 32, 32},
        {"pipe 32x32 k128 x", launch_block_pipe<8, 8, 4, 4, 128, true, false>, 32, 32},
        {"pipe 32x32 k256 x", launch_block_pipe<8, 8, 4, 4, 256, true, false>, 32, 32},
        {"pipe 64x16 k256 x", launch_block_pipe<8, 8, 8, 2, 256, true, false>, 64, 16},
        {"block 64x16 rt16 ct8", launch_block<16, 8, 4, 2, 256>, 64, 16},
        {"block 64x8 rt8 ct8", launch_block<8, 8, 8, 1, 256>, 64, 8},
        {"32x32 ablate no-w-lds", launch_block<8, 8, 4, 4, 128, 3>, 32, 32},
        {"32x32 ablate no-x-lds", launch_block<8, 8, 4, 4, 128, 4>, 32, 32},
    };
    constexpr int kArms = sizeof(arms) / sizeof(arms[0]);

    // Correctness first, and for every arm: a faster wrong answer is not a
    // result. The shipped form is its own reference.
    for (const Arm &arm : arms) {
        if (std::strstr(arm.name, "ablate") != nullptr ||
            std::strstr(arm.name, " ab ") != nullptr) {
            continue;
        }
        const long long moved = check_bits(arm.launch, arm.name);
        if (moved != 0) {
            std::printf("  ABORT: %s moves %lld of %lld words\n", arm.name, moved,
                        static_cast<long long>(kRows) * (kKeyOut + kValueOut));
            return 1;
        }
    }

    std::printf("\n%-22s %9s %8s %9s %9s %9s\n", "arm", "ms", "t/s", "GB/s(w)",
                "TFLOPS", "vs ship");
    double shipped = 0.0;
    for (const Arm &arm : arms) {
        const double ms = time_arm(arm.launch, iterations, 3);
        if (shipped == 0.0) shipped = ms;
        // Weight traffic for this tile: every weight element re-read once per
        // BM-row tile of the chunk.
        const double tiles = static_cast<double>(kRows * kTilesPerChunk) /
                             static_cast<double>(arm.bm);
        const double bytes = tiles * kWeightBytes;
        const double flops = 2.0 * kRows * kTilesPerChunk * kIn *
                             static_cast<double>(kKeyOut + kValueOut);
        std::printf("%-22s %9.3f %8.1f %9.1f %9.3f %8.2fx\n", arm.name, ms,
                    static_cast<double>(kRows * kTilesPerChunk) * 1e3 / ms,
                    bytes / (ms * 1e6), flops / (ms * 1e9), shipped / ms);
    }

    // The byte floor and the arithmetic floor, so a reading has something to be
    // measured against rather than against the previous arm.
    std::printf(
        "\nbytes that must move at the floor: weights %.1f MB + x %.1f MB + out "
        "%.1f MB = %.1f MB -> %.1f ms at 480 GB/s\n",
        kWeightBytes / 1e6,
        4.0 * kRows * kTilesPerChunk * kIn / 1e6,
        4.0 * kRows * kTilesPerChunk * (kKeyOut + kValueOut) / 1e6,
        (kWeightBytes + 4.0 * kRows * kTilesPerChunk * (kIn + kKeyOut + kValueOut)) / 1e6,
        (kWeightBytes + 4.0 * kRows * kTilesPerChunk * (kIn + kKeyOut + kValueOut)) /
            480e6);
    std::printf(
        "arithmetic floor: %.1f GFLOP -> %.1f ms at the FP32 FFMA peak "
        "(11.85 T FMA/s)\n",
        2.0 * kRows * kTilesPerChunk * kIn * (kKeyOut + kValueOut) / 1e9,
        2.0 * kRows * kTilesPerChunk * kIn * (kKeyOut + kValueOut) / 2.0 / 11.85e12 * 1e3);

    report_fma_rate(20000);
    report_lds_rate(20000);
    CHECK(cudaFree(g_x));
    CHECK(cudaFree(g_key));
    CHECK(cudaFree(g_value));
    CHECK(cudaFree(g_key_out));
    CHECK(cudaFree(g_value_out));
    CHECK(cudaFree(g_key_ref));
    CHECK(cudaFree(g_value_ref));
    return 0;
}
