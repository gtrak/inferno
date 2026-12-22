// W20-HYPERTILE screening bench: hyper `up` rows kernels (bf16, production
// shape hidden 2560, streams 4, lowrank 320).  Shipped rows3 entry vs
// parallel-epilogue body vs vectorised shared-staged weights vs the
// basalt-shaped one-warp-per-w_up-row block (8 warps, 16 columns).
//
//   nvcc -arch=sm_120a -O3 -D__CUDA_ARCH_SPECIFIC__ -Xptxas -v \
//        -o /tmp/w20-hypertile/bench_up /tmp/w20-hypertile/bench_up.cu
//
// Every arm is compared word for word against the shipped rows entry.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "/home/gary/dev/inferno/.agents/worktrees/slot-16/core/src/kernels/elementwise.cu"

namespace {

constexpr int kHidden = 2560;
constexpr int kStreams = 4;
constexpr int kLowrank = 320;
constexpr int kHyper = kStreams * kHidden;
constexpr int kMatrices = 16;
constexpr int kUpWarps = 4;
constexpr int kUpBlocks = (kHidden + kUpWarps - 1) / kUpWarps;
constexpr int kMaxRows = 5;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "bench-up: line %d %s: %s\n", line, what,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}
#define CHECK(call) check((call), #call, __LINE__)

uint32_t next(uint32_t *s) { *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; return *s; }
float uniform(uint32_t *s) { return static_cast<float>(next(s) & 0xffffffu) / 16777216.0f - 0.5f; }

// ---------------------------------------------------------------------------
// U1: shipped column-per-warp body + a parallel epilogue.
//
// The shipped epilogue runs on lane 0: kRows x 4 serial sigmoid + divide +
// store chains (the other 31 lanes idle).  Here lane 0 parks the warp_sum
// results in shared memory, lane m = 4*t + s computes its own
// sigmoid(total) * normed word, lane j sums its row's four products in
// ascending stream order through shuffles, divides and stores the row.
// Every expression and every add order is the shipped kernel's.
// ---------------------------------------------------------------------------
template <int kRows, int MinBlocks>
__global__ void __launch_bounds__(ew_hyper_up_threads, MinBlocks)
up_par(const float *__restrict__ lowrank_values,
       const __nv_bfloat16 *__restrict__ mix_up,
       const float *__restrict__ normed, float *__restrict__ mixed,
       __nv_bfloat16 *__restrict__ mixed_bf16, int lowrank, int hidden,
       int rows) {
    static_assert(kRows >= 1 && kRows <= 5, "rows");
    __shared__ float park[kUpWarps][kRows * kStreams];
    assert(rows == kRows);
    assert(kStreams == ew_hyper_up_streams);
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const int warps = static_cast<int>(blockDim.x) / ew_warp;
    const int column = static_cast<int>(blockIdx.x) * warps + warp;
    if (column >= hidden) return;
    const float divisor = static_cast<float>(kStreams);
    const long hyper_stride = static_cast<long>(kStreams) * hidden;
    const __nv_bfloat16 *rows_ptrs[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        rows_ptrs[s] = mix_up + static_cast<long>(s) * hidden * lowrank +
                       static_cast<long>(column) * lowrank;
    }
    float sums[kRows][kStreams];
#pragma unroll
    for (int t = 0; t < kRows; ++t) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) sums[t][s] = 0.0f;
    }
    const int steps = lowrank / ew_warp;
    int step = 0;
    for (; step + ew_hyper_up_steps <= steps; step += ew_hyper_up_steps) {
        __nv_bfloat16 weight[ew_hyper_up_steps][kStreams];
        float value[ew_hyper_up_steps][kRows];
#pragma unroll
        for (int u = 0; u < ew_hyper_up_steps; ++u) {
            const int index = (step + u) * ew_warp + lane;
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                weight[u][s] = rows_ptrs[s][index];
            }
        }
#pragma unroll
        for (int u = 0; u < ew_hyper_up_steps; ++u) {
            const int index = (step + u) * ew_warp + lane;
#pragma unroll
            for (int t = 0; t < kRows; ++t) {
                value[u][t] =
                    lowrank_values[static_cast<long>(t) * lowrank + index];
            }
        }
#pragma unroll
        for (int u = 0; u < ew_hyper_up_steps; ++u) {
#pragma unroll
            for (int t = 0; t < kRows; ++t) {
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    sums[t][s] +=
                        value[u][t] * __bfloat162float(weight[u][s]);
                }
            }
        }
    }
    for (; step < steps; ++step) {
        const int index = step * ew_warp + lane;
        __nv_bfloat16 weight[kStreams];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            weight[s] = rows_ptrs[s][index];
        }
#pragma unroll
        for (int t = 0; t < kRows; ++t) {
            const float value =
                lowrank_values[static_cast<long>(t) * lowrank + index];
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                sums[t][s] += value * __bfloat162float(weight[s]);
            }
        }
    }
    for (int index = steps * ew_warp + lane; index < lowrank;
         index += ew_warp) {
        __nv_bfloat16 weight[kStreams];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            weight[s] = rows_ptrs[s][index];
        }
#pragma unroll
        for (int t = 0; t < kRows; ++t) {
            const float value =
                lowrank_values[static_cast<long>(t) * lowrank + index];
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                sums[t][s] += value * __bfloat162float(weight[s]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < kRows; ++t) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const float total = ew_warp_sum(sums[t][s]);
            if (lane == 0) {
                park[warp][t * kStreams + s] = total;
            }
        }
    }
    __syncwarp();
    float sigma = 0.0f;
    if (lane < kRows * kStreams) {
        sigma = ew_sigmoid(park[warp][lane]);
    }
    const int row_owner = lane % kRows;
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const float sig =
            __shfl_sync(0xffffffffu, sigma, row_owner * kStreams + s);
        const float nv = normed[static_cast<long>(row_owner) * hyper_stride +
                                static_cast<long>(s) * hidden + column];
        acc = fmaf(sig, nv, acc);
    }
    if (lane < kRows) {
        const float value = acc / divisor;
        mixed[static_cast<long>(lane) * hidden + column] = value;
        if (mixed_bf16 != nullptr) {
            mixed_bf16[static_cast<long>(lane) * hidden + column] =
                __float2bfloat16_rn(value);
        }
    }
}

// ---------------------------------------------------------------------------
// U2: U1 + the block's four columns' weights staged in shared as bf16 through
// 16-byte loads (16 LDG.128 per block instead of 160 LDG.U16 per warp).
// ---------------------------------------------------------------------------
template <int kRows, int MinBlocks>
__global__ void __launch_bounds__(ew_hyper_up_threads, MinBlocks)
up_vec(const float *__restrict__ lowrank_values,
       const __nv_bfloat16 *__restrict__ mix_up,
       const float *__restrict__ normed, float *__restrict__ mixed,
       __nv_bfloat16 *__restrict__ mixed_bf16, int lowrank, int hidden,
       int rows) {
    static_assert(kRows >= 1 && kRows <= 5, "rows");
    __shared__ __align__(16) __nv_bfloat16 wbuf[kStreams][kUpWarps * kLowrank];
    __shared__ float park[kUpWarps][kRows * kStreams];
    assert(rows == kRows);
    assert(lowrank == kLowrank);
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t % ew_warp;
    const int warp = t / ew_warp;
    const int warps = static_cast<int>(blockDim.x) / ew_warp;
    assert(warps == kUpWarps);
    const int c0 = static_cast<int>(blockIdx.x) * kUpWarps;
    // 4 streams x (4*320 bf16 / 8) = 640 uint4 over 128 threads: 5 each.
    static_assert((kStreams * kUpWarps * kLowrank / 8) % ew_hyper_up_threads ==
                      0,
                  "whole uint4 per thread");
    constexpr int kPerThread =
        (kStreams * kUpWarps * kLowrank / 8) / ew_hyper_up_threads;
    constexpr int kRegionU4 = kUpWarps * kLowrank / 8;
#pragma unroll
    for (int q = 0; q < kPerThread; ++q) {
        const int idx = t + q * ew_hyper_up_threads;
        const int s = idx / kRegionU4;
        const int u = idx % kRegionU4;
        const uint4 *src = reinterpret_cast<const uint4 *>(
            mix_up + static_cast<long>(s) * hidden * lowrank +
            static_cast<long>(c0) * lowrank);
        reinterpret_cast<uint4 *>(wbuf)[idx] = __ldg(src + u);
    }
    __syncthreads();
    const int column = c0 + warp;
    if (column >= hidden) return;
    const float divisor = static_cast<float>(kStreams);
    const long hyper_stride = static_cast<long>(kStreams) * hidden;
    const int local = warp * lowrank;
    float sums[kRows][kStreams];
#pragma unroll
    for (int t2 = 0; t2 < kRows; ++t2) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) sums[t2][s] = 0.0f;
    }
    const int steps = lowrank / ew_warp;
    int step = 0;
    for (; step + ew_hyper_up_steps <= steps; step += ew_hyper_up_steps) {
        __nv_bfloat16 weight[ew_hyper_up_steps][kStreams];
        float value[ew_hyper_up_steps][kRows];
#pragma unroll
        for (int u = 0; u < ew_hyper_up_steps; ++u) {
            const int index = (step + u) * ew_warp + lane;
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                weight[u][s] = wbuf[s][local + index];
            }
        }
#pragma unroll
        for (int u = 0; u < ew_hyper_up_steps; ++u) {
            const int index = (step + u) * ew_warp + lane;
#pragma unroll
            for (int t2 = 0; t2 < kRows; ++t2) {
                value[u][t2] =
                    lowrank_values[static_cast<long>(t2) * lowrank + index];
            }
        }
#pragma unroll
        for (int u = 0; u < ew_hyper_up_steps; ++u) {
#pragma unroll
            for (int t2 = 0; t2 < kRows; ++t2) {
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    sums[t2][s] +=
                        value[u][t2] * __bfloat162float(weight[u][s]);
                }
            }
        }
    }
    for (; step < steps; ++step) {
        const int index = step * ew_warp + lane;
        __nv_bfloat16 weight[kStreams];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            weight[s] = wbuf[s][local + index];
        }
#pragma unroll
        for (int t2 = 0; t2 < kRows; ++t2) {
            const float value =
                lowrank_values[static_cast<long>(t2) * lowrank + index];
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                sums[t2][s] += value * __bfloat162float(weight[s]);
            }
        }
    }
    for (int index = steps * ew_warp + lane; index < lowrank;
         index += ew_warp) {
        __nv_bfloat16 weight[kStreams];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            weight[s] = wbuf[s][local + index];
        }
#pragma unroll
        for (int t2 = 0; t2 < kRows; ++t2) {
            const float value =
                lowrank_values[static_cast<long>(t2) * lowrank + index];
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                sums[t2][s] += value * __bfloat162float(weight[s]);
            }
        }
    }
#pragma unroll
    for (int t2 = 0; t2 < kRows; ++t2) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const float total = ew_warp_sum(sums[t2][s]);
            if (lane == 0) {
                park[warp][t2 * kStreams + s] = total;
            }
        }
    }
    __syncwarp();
    float sigma = 0.0f;
    if (lane < kRows * kStreams) {
        sigma = ew_sigmoid(park[warp][lane]);
    }
    const int row_owner = lane % kRows;
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const float sig =
            __shfl_sync(0xffffffffu, sigma, row_owner * kStreams + s);
        const float nv = normed[static_cast<long>(row_owner) * hyper_stride +
                                static_cast<long>(s) * hidden + column];
        acc = fmaf(sig, nv, acc);
    }
    if (lane < kRows) {
        const float value = acc / divisor;
        mixed[static_cast<long>(lane) * hidden + column] = value;
        if (mixed_bf16 != nullptr) {
            mixed_bf16[static_cast<long>(lane) * hidden + column] =
                __float2bfloat16_rn(value);
        }
    }
}

// ---------------------------------------------------------------------------
// U3: basalt-shaped up (gr_up_multi): one warp per w_up row, 8 warps a block,
// 16 columns a block (160 blocks for 2560).  Each warp walks 8 rows; the
// weight row (320 bf16) is read by 16-byte loads and transposed through a
// per-warp shared tile so lane l still accumulates indices l + 32m in
// ascending m, then ew_warp_sum.  The epilogue runs one stream's sigmoid on
// lanes 0..2 (one token a lane) and the block combines the four streams once
// after a barrier, in ascending stream order.
// ---------------------------------------------------------------------------
constexpr int kUpmCols = 16;
constexpr int kUpmBlocks = kHidden / kUpmCols;
constexpr int kUpmWarps = 8;
constexpr int kUpmThreads = kUpmWarps * 32;

template <int MinBlocks>
__global__ void __launch_bounds__(kUpmThreads, MinBlocks)
up_u3(const float *__restrict__ lowrank_values,
      const __nv_bfloat16 *__restrict__ mix_up,
      const float *__restrict__ normed, float *__restrict__ mixed,
      __nv_bfloat16 *__restrict__ mixed_bf16, int lowrank, int hidden,
      int rows) {
    __shared__ __align__(16) float lo[3][kLowrank];
    __shared__ __align__(16) float g[3][kStreams][kUpmCols];
    __shared__ __align__(16) __nv_bfloat16 wtile[kUpmWarps][kLowrank];
    assert(rows == 3 && lowrank == kLowrank);
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t % ew_warp;
    const int warp = t / ew_warp;
    const int d0 = static_cast<int>(blockIdx.x) * kUpmCols;
    {
        const float4 *src4 = reinterpret_cast<const float4 *>(lowrank_values);
        float4 *dst4 = reinterpret_cast<float4 *>(lo);
        static_assert((3 * kLowrank / 4) < kUpmThreads, "one float4 a thread");
        if (t < 3 * kLowrank / 4) {
            dst4[t] = src4[t];
        }
    }
    __syncthreads();
    float lv[3][kLowrank / ew_warp];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
#pragma unroll
        for (int m = 0; m < kLowrank / ew_warp; ++m) {
            lv[k][m] = lo[k][lane + ew_warp * m];
        }
    }
    __nv_bfloat16 *tile = wtile[warp];
    constexpr int kChunks = kLowrank / 8;   // 40 uint4 chunks per row
    static_assert(kChunks > ew_warp, "one full warp load plus a tail");
    for (int r = warp; r < kStreams * kUpmCols; r += kUpmWarps) {
        const int s = r / kUpmCols;
        const int dd = r % kUpmCols;
        const int row_index = s * hidden + d0 + dd;
        const uint4 *w4 =
            reinterpret_cast<const uint4 *>(mix_up +
                                            static_cast<long>(row_index) *
                                                lowrank);
        const uint4 wa = __ldg(w4 + lane);
        const uint4 wb = (lane < kChunks - ew_warp)
                             ? __ldg(w4 + ew_warp + lane)
                             : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4 *>(tile)[lane] = wa;
        if (lane < kChunks - ew_warp) {
            reinterpret_cast<uint4 *>(tile)[ew_warp + lane] = wb;
        }
        __syncwarp();
        float w[kLowrank / ew_warp];
#pragma unroll
        for (int m = 0; m < kLowrank / ew_warp; ++m) {
            w[m] = __bfloat162float(tile[lane + ew_warp * m]);
        }
        float acc[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 3; ++k) {
#pragma unroll
            for (int m = 0; m < kLowrank / ew_warp; ++m) {
                acc[k] += lv[k][m] * w[m];
            }
        }
        float totals[3];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            totals[k] = ew_warp_sum(acc[k]);
            totals[k] = __shfl_sync(0xffffffffu, totals[k], 0);
        }
        if (lane < 3) {
            const float mine =
                (lane == 0) ? totals[0] : (lane == 1 ? totals[1] : totals[2]);
            g[lane][s][dd] = ew_sigmoid(mine);
        }
    }
    __syncthreads();
    if (t < 3 * kUpmCols) {
        const int k = t / kUpmCols;
        const int col = t % kUpmCols;
        float total = 0.0f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            total = fmaf(
                g[k][s][col],
                normed[static_cast<long>(k) * kStreams * hidden +
                       static_cast<long>(s) * hidden + d0 + col],
                total);
        }
        const float value = total / static_cast<float>(kStreams);
        mixed[static_cast<long>(k) * hidden + d0 + col] = value;
        if (mixed_bf16 != nullptr) {
            mixed_bf16[static_cast<long>(k) * hidden + d0 + col] =
                __float2bfloat16_rn(value);
        }
    }
}

__nv_bfloat16 *g_up = nullptr;
float *g_normed = nullptr;
float *g_lowrank = nullptr;
float *g_mixed = nullptr;
__nv_bfloat16 *g_mixed_bf16 = nullptr;
float *g_mixed_ref = nullptr;
__nv_bfloat16 *g_mixed_bf16_ref = nullptr;

void shipped(int m, int rows) {
    ew_hyper_up_bf16_rows_streams4<<<kUpBlocks, kUpWarps * 32>>>(
        g_lowrank, g_up + static_cast<long>(m) * kStreams * kHidden * kLowrank,
        g_normed, g_mixed, g_mixed_bf16, kLowrank, kHidden, kStreams, rows);
}
void shipped3(int m, int rows) {
    ew_hyper_up_bf16_rows3_streams4<<<kUpBlocks, kUpWarps * 32>>>(
        g_lowrank, g_up + static_cast<long>(m) * kStreams * kHidden * kLowrank,
        g_normed, g_mixed, g_mixed_bf16, kLowrank, kHidden, kStreams, rows);
}

template <int kRows, int MinBlocks>
void launch_par(int m, int) {
    up_par<kRows, MinBlocks><<<kUpBlocks, kUpWarps * 32>>>(
        g_lowrank, g_up + static_cast<long>(m) * kStreams * kHidden * kLowrank,
        g_normed, g_mixed, g_mixed_bf16, kLowrank, kHidden, kRows);
}
template <int kRows, int MinBlocks>
void launch_vec(int m, int) {
    up_vec<kRows, MinBlocks><<<kUpBlocks, kUpWarps * 32>>>(
        g_lowrank, g_up + static_cast<long>(m) * kStreams * kHidden * kLowrank,
        g_normed, g_mixed, g_mixed_bf16, kLowrank, kHidden, kRows);
}
template <int MinBlocks>
void launch_u3(int m, int) {
    up_u3<MinBlocks><<<kUpmBlocks, kUpmThreads>>>(
        g_lowrank, g_up + static_cast<long>(m) * kStreams * kHidden * kLowrank,
        g_normed, g_mixed, g_mixed_bf16, kLowrank, kHidden, 3);
}

double time_plain(void (*fn)(int, int), int rows, int iters) {
    cudaEvent_t a{}, b{};
    CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    std::vector<double> samples;
    for (int r = 0; r < 6; ++r) {
        for (int i = 0; i < 8; ++i) fn(i % kMatrices, rows);
        CHECK(cudaEventRecord(a));
        for (int i = 0; i < iters; ++i) fn(i % kMatrices, rows);
        CHECK(cudaEventRecord(b));
        CHECK(cudaEventSynchronize(b));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, a, b));
        samples.push_back(ms * 1000.0 / iters);
    }
    CHECK(cudaEventDestroy(a)); CHECK(cudaEventDestroy(b));
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

int compare(const void *ref, const void *out, size_t n) {
    const unsigned char *a = static_cast<const unsigned char *>(ref);
    const unsigned char *b = static_cast<const unsigned char *>(out);
    size_t differ = 0;
    for (size_t i = 0; i < n; ++i) differ += a[i] != b[i];
    return differ != 0;
}
void diff_f32(const char *tag, const float *ref, const float *out, size_t n) {
    size_t first = n;
    size_t count = 0;
    for (size_t i = 0; i < n; ++i) {
        if (memcmp(&ref[i], &out[i], 4) != 0) {
            if (first == n) first = i;
            ++count;
        }
    }
    if (count == 0) { printf("  %s: 0 differ\n", tag); return; }
    printf("  %s: %zu differ, first at %zu (row %zu col %zu): ref %.9g out %.9g bits %08x %08x\n",
           tag, count, first, first / kHidden, first % kHidden, ref[first], out[first],
           *(const unsigned *)&ref[first], *(const unsigned *)&out[first]);
}

}  // namespace

int main(int argc, char **argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 60;
    uint32_t s = 0x9e3779b9u;
    std::vector<float> normed(static_cast<size_t>(kMaxRows) * kHyper);
    for (auto &v : normed) v = uniform(&s);
    std::vector<float> lowrank(static_cast<size_t>(kMaxRows) * kLowrank);
    for (auto &v : lowrank) v = uniform(&s);
    const float us = 1.0f / std::sqrt(static_cast<float>(kLowrank));
    std::vector<__nv_bfloat16> up(static_cast<size_t>(kMatrices) * kStreams * kHidden * kLowrank);
    for (auto &v : up) v = __float2bfloat16(uniform(&s) * us);
    const size_t up_bytes = static_cast<size_t>(kStreams) * kHidden * kLowrank * 2;

    CHECK(cudaMalloc(&g_up, sizeof(__nv_bfloat16) * up.size()));
    CHECK(cudaMalloc(&g_normed, sizeof(float) * normed.size()));
    CHECK(cudaMalloc(&g_lowrank, sizeof(float) * lowrank.size()));
    CHECK(cudaMalloc(&g_mixed, sizeof(float) * kMaxRows * kHidden));
    CHECK(cudaMalloc(&g_mixed_bf16, sizeof(__nv_bfloat16) * kMaxRows * kHidden));
    CHECK(cudaMalloc(&g_mixed_ref, sizeof(float) * kMaxRows * kHidden));
    CHECK(cudaMalloc(&g_mixed_bf16_ref, sizeof(__nv_bfloat16) * kMaxRows * kHidden));
    CHECK(cudaMemcpy(g_up, up.data(), sizeof(__nv_bfloat16) * up.size(), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_normed, normed.data(), sizeof(float) * normed.size(), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_lowrank, lowrank.data(), sizeof(float) * lowrank.size(), cudaMemcpyHostToDevice));

    int device = 0; cudaDeviceProp p{};
    CHECK(cudaGetDevice(&device)); CHECK(cudaGetDeviceProperties(&p, device));
    std::printf("device %s, %d SMs, L2 %zu B, shared/SM %zu B, shared/block %zu B, regs/SM %d; up %zu B\n",
                p.name, p.multiProcessorCount, (size_t)p.l2CacheSize,
                (size_t)p.sharedMemPerMultiprocessor, (size_t)p.sharedMemPerBlock,
                p.regsPerMultiprocessor, up_bytes);

    // Reference: shipped rows=3 on matrix 0.
    CHECK(cudaMemset(g_mixed, 0, sizeof(float) * kMaxRows * kHidden));
    CHECK(cudaMemset(g_mixed_bf16, 0, sizeof(__nv_bfloat16) * kMaxRows * kHidden));
    shipped(0, 3);
    CHECK(cudaDeviceSynchronize());
    std::vector<float> href(kMaxRows * kHidden);
    std::vector<__nv_bfloat16> hbref(kMaxRows * kHidden);
    CHECK(cudaMemcpy(href.data(), g_mixed, sizeof(float) * kMaxRows * kHidden, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(hbref.data(), g_mixed_bf16, sizeof(__nv_bfloat16) * kMaxRows * kHidden, cudaMemcpyDeviceToHost));

    struct Arm { const char *name; void (*fn)(int, int); };
    std::vector<Arm> arms = {
        {"ship_disp", shipped},
        {"ship_r3", shipped3},
        {"par3_8", launch_par<3, 8>},
        {"par3_9", launch_par<3, 9>},
        {"par3_10", launch_par<3, 10>},
        {"vec3_8", launch_vec<3, 8>},
        {"vec3_9", launch_vec<3, 9>},
        {"u3_3", launch_u3<3>},
        {"u3_4", launch_u3<4>},
        {"u3_5", launch_u3<5>},
    };
    std::printf("%-10s %10s %10s %8s\n", "arm", "us", "GB/s", "identity");
    for (auto &arm : arms) {
        CHECK(cudaMemset(g_mixed, 0, sizeof(float) * kMaxRows * kHidden));
        CHECK(cudaMemset(g_mixed_bf16, 0, sizeof(__nv_bfloat16) * kMaxRows * kHidden));
        arm.fn(0, 3);
        CHECK(cudaDeviceSynchronize());
        std::vector<float> hout(kMaxRows * kHidden);
        std::vector<__nv_bfloat16> hbout(kMaxRows * kHidden);
        CHECK(cudaMemcpy(hout.data(), g_mixed, sizeof(float) * kMaxRows * kHidden, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(hbout.data(), g_mixed_bf16, sizeof(__nv_bfloat16) * kMaxRows * kHidden, cudaMemcpyDeviceToHost));
        const bool differ = compare(href.data(), hout.data(), sizeof(float) * 3 * kHidden) ||
                            compare(hbref.data(), hbout.data(), sizeof(__nv_bfloat16) * 3 * kHidden);
        if (differ && strcmp(arm.name, "par3_9") == 0) {
            diff_f32("mixed", href.data(), hout.data(), 3 * kHidden);
        }
        if (differ && strcmp(arm.name, "u3_5") == 0) {
            diff_f32("mixed", href.data(), hout.data(), 3 * kHidden);
        }
        const double us = time_plain(arm.fn, 3, iters);
        std::printf("%-10s %10.2f %10.1f %8s\n", arm.name, us, up_bytes / (us * 1e3), differ ? "DIFFER" : "equal");
    }

    // Rows 2 and 5: shipped dispatcher vs the templated par/vec arms (the
    // shipped rows3 entry is rows-3 only).
    for (int rows : {2, 5}) {
        CHECK(cudaMemset(g_mixed, 0, sizeof(float) * kMaxRows * kHidden));
        CHECK(cudaMemset(g_mixed_bf16, 0, sizeof(__nv_bfloat16) * kMaxRows * kHidden));
        shipped(0, rows);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(href.data(), g_mixed, sizeof(float) * kMaxRows * kHidden, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(hbref.data(), g_mixed_bf16, sizeof(__nv_bfloat16) * kMaxRows * kHidden, cudaMemcpyDeviceToHost));
        struct Arm2 { const char *name; void (*fn)(int, int); };
        std::vector<Arm2> arms2;
        if (rows == 2) {
            arms2 = {{"ship", shipped}, {"par2_9", launch_par<2, 9>}, {"vec2_9", launch_vec<2, 9>}};
        } else {
            arms2 = {{"ship", shipped}, {"par5_9", launch_par<5, 9>}, {"vec5_9", launch_vec<5, 9>}};
        }
        std::printf("rows %d: %-10s %10s %10s %8s\n", rows, "arm", "us", "GB/s", "identity");
        for (auto &arm : arms2) {
            CHECK(cudaMemset(g_mixed, 0, sizeof(float) * kMaxRows * kHidden));
            CHECK(cudaMemset(g_mixed_bf16, 0, sizeof(__nv_bfloat16) * kMaxRows * kHidden));
            arm.fn(0, rows);
            CHECK(cudaDeviceSynchronize());
            std::vector<float> hout(kMaxRows * kHidden);
            std::vector<__nv_bfloat16> hbout(kMaxRows * kHidden);
            CHECK(cudaMemcpy(hout.data(), g_mixed, sizeof(float) * kMaxRows * kHidden, cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(hbout.data(), g_mixed_bf16, sizeof(__nv_bfloat16) * kMaxRows * kHidden, cudaMemcpyDeviceToHost));
            const bool differ = compare(href.data(), hout.data(), sizeof(float) * rows * kHidden) ||
                                compare(hbref.data(), hbout.data(), sizeof(__nv_bfloat16) * rows * kHidden);
            const double us = time_plain(arm.fn, rows, iters);
            std::printf("rows %d: %-10s %10.2f %10.1f %8s\n", rows, arm.name, us, up_bytes / (us * 1e3), differ ? "DIFFER" : "equal");
        }
    }
    return 0;
}
