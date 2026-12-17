// The decode router GEMV at the production shape: why is 2.62 MB taking 34 us?
//
// `moe_dense_f32_gemm_row` runs once per layer at a decode step (tokens == 1):
// `grid 16x1x1 block 32x1x1`, 512 output columns x 2,560 bf16 rows = 2.62 MB of
// weights. The 1-token kernel audit on rank 0 measures **34.4 us a launch**
// (`each=0.0344ms`, 14 launches, 0.485 ms = 5.0 % of the sampled rank-0 device
// time) against a 2.62 MB / 448 GB/s = **5.9 us** byte floor - 76 GB/s, 17 % of
// the floor.
//
// The kernel's parallelism is fixed by its arithmetic: one thread per output
// column walking `k` in ascending order, one f32 accumulator, because that is
// the fused tile's accumulation and the decode router must stay bit-identical
// (`the one-row exact GEMM is bit-identical to the fused tile`). 512 columns is
// 16 warps on a 36-SM card, so the only occupancy this shape can have is loads
// in flight per lane: the shipped body hoists 16 `uint4` (256 B) per trip and
// walks 2,560 / 128 = 20 trips.
//
// **The regime the engine runs in is cold.** The router weight is evicted from
// L2 by the layer's own ~118 MB of other reads, so every trip's first load is a
// DRAM round trip. This bench reproduces that by rotating over 48 weight copies
// (126 MB): each launch reads a copy no launch has touched for 48 iterations.
//
// Arms, all bit-identical (same rows, same ascending `acc +=` chain, same
// operands; only how many loads are in flight and which thread issues them
// changes):
//
//   ship       the shipped `moe_dense_f32_gemm_row`, 16 `uint4` a lane
//   hoist32    32 `uint4` a lane, 10 trips instead of 20
//   staged     a cooperative block: many warps stream the rows into shared
//              (double-buffered) while one thread per column accumulates, so
//              the DRAM trip and the FFMA chain overlap
//
// Build: nvcc -gencode arch=compute_120a,code=sm_120a -O3 -Xptxas -v \
//            -o /tmp/router_row_shape tools/bench/router_row_shape.cu
// Run  : tools/gpu-lock.sh /tmp/router_row_shape [iterations]
//
// # Prediction, written before the arm (rule 14)
//
//   control   34.4 us in the engine (76 GB/s), 16.8 us warm in this bench
//   hoist32   ~20 us cold (1.7x)
//   staged    ~8 us cold (4x): the chain floor is 2,560 dependent FFMA ~ 10,240
//             cycles ~ 5.4 us at 1.9 GHz
//   bar       1.5x = <= 23 us

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../../core/src/kernels/moe.cu"

namespace {

constexpr int kHidden = 2560;
constexpr int kExperts = 512;
constexpr int kCopies = 48;

#define CHECK(condition)                                                        \
    do {                                                                        \
        const cudaError_t status = (condition);                                  \
        if (status != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(status), \
                         __FILE__, __LINE__);                                    \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

// 32 chunks of 8 bf16 (512 B) hoisted per trip, then the same ascending walk.
__global__ void __launch_bounds__(dense_row_threads)
row_hoist32(const float *__restrict__ a, const __nv_bfloat16 *__restrict__ b,
            float scale, float *__restrict__ c, int n_cols, int k_cols) {
    const int column = static_cast<int>(blockIdx.x) * dense_row_threads +
                       static_cast<int>(threadIdx.x);
    if (column >= n_cols) {
        return;
    }
    const __nv_bfloat16 *row =
        b + static_cast<int64_t>(column) * static_cast<int64_t>(k_cols);
    float acc = 0.0f;
    int k = 0;
    for (; k + 256 <= k_cols; k += 256) {
        uint4 chunks[32];
        #pragma unroll
        for (int index = 0; index < 32; ++index) {
            chunks[index] = *reinterpret_cast<const uint4 *>(row + k + 8 * index);
        }
        #pragma unroll
        for (int index = 0; index < 32; ++index) {
            acc = dense_row_accumulate(acc, chunks[index], a + k + 8 * index);
        }
    }
    for (; k + 8 <= k_cols; k += 8) {
        const uint4 chunk = *reinterpret_cast<const uint4 *>(row + k);
        acc = dense_row_accumulate(acc, chunk, a + k);
    }
    for (; k < k_cols; ++k) {
        acc += a[k] * bf16_to_f32(row[k]);
    }
    c[column] = acc * scale;
}

// --- the cooperative staged form -------------------------------------------
//
// One block owns `Columns` output columns. `Threads` threads stream the block's
// weight rows for one k chunk into shared with `cp.async` (so the copy is in
// flight, not blocking), while one thread per column accumulates the previous
// chunk in ascending `k` - the shipped kernel's own chain. Every value is the
// same bf16 word, and every `acc += a[k] * w` is the same f32 FFMA in the same
// order, so each column is bit-identical.
//
// A row of `Chunk` bf16 is 16-byte aligned; eight extra bf16 a row keeps that
// alignment and breaks the 32-way bank conflict the accumulate warp would
// otherwise take on `tile[c][k]`.
template <int Columns, int Threads, int Chunk, int Stages>
struct Staged {
    static constexpr int pad = 8;
    static constexpr int row = Chunk + pad;
    static constexpr int stage_octets = Columns * (Chunk / 8);
    static constexpr int octets_per_thread = stage_octets / Threads;
    static_assert(stage_octets % Threads == 0, "whole copies per thread");
    static_assert((row * 2) % 16 == 0, "16-byte aligned shared rows");

    __device__ __forceinline__ static void issue(
        __nv_bfloat16 tile[Stages][Columns][row],
        float activation[Stages][Chunk + 4], const float *__restrict__ a,
        const __nv_bfloat16 *__restrict__ b, int chunk, int stage,
        int first_column, int n_cols, int k_cols, int tid) {
        const int first_k = chunk * Chunk;
        for (int index = 0; index < octets_per_thread; ++index) {
            const int linear = tid * octets_per_thread + index;
            const int column_in_block = linear / (Chunk / 8);
            const int octet = linear % (Chunk / 8);
            const int column = first_column + column_in_block;
            const int k = first_k + octet * 8;
            cp_async16_pred(&tile[stage][column_in_block][octet * 8],
                            b + static_cast<int64_t>(column) * k_cols + k,
                            column < n_cols && k < k_cols);
        }
        for (int index = tid; index < Chunk; index += Threads) {
            const int k = first_k + index;
            if (k < k_cols) {
                cp_async4(&activation[stage][index], a + k);
            }
        }
        cp_async_commit();
    }

    __device__ __forceinline__ static void run(
        const float *__restrict__ a, const __nv_bfloat16 *__restrict__ b,
        float scale, float *__restrict__ c, int n_cols, int k_cols) {
        __shared__ __nv_bfloat16 tile[Stages][Columns][row];
        __shared__ float activation[Stages][Chunk + 4];

        const int tid = static_cast<int>(threadIdx.x);
        const int first_column = static_cast<int>(blockIdx.x) * Columns;
        const int chunks = (k_cols + Chunk - 1) / Chunk;

        float acc = 0.0f;
        for (int stage = 0; stage < Stages - 1 && stage < chunks; ++stage) {
            issue(tile, activation, a, b, stage, stage, first_column, n_cols,
                  k_cols, tid);
        }
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int ahead = chunk + Stages - 1;
            if (ahead < chunks) {
                issue(tile, activation, a, b, ahead, ahead % Stages,
                      first_column, n_cols, k_cols, tid);
            }
            const int pending = ahead < chunks ? Stages - 1 : chunks - 1 - chunk;
            if (pending <= 0) {
                cp_async_wait<0>();
            } else if (pending == 1) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<2>();
            }
            __syncthreads();
            const int stage = chunk % Stages;
            if (tid < Columns && first_column + tid < n_cols) {
                const __nv_bfloat16 *source = tile[stage][tid];
                const float *values = activation[stage];
                const int remaining = k_cols - chunk * Chunk;
                const int last = remaining < Chunk ? remaining : Chunk;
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
        if (tid < Columns && first_column + tid < n_cols) {
            c[first_column + tid] = acc * scale;
        }
    }
};

using StagedA = Staged<8, 128, 512, 2>;
using StagedB = Staged<8, 128, 512, 4>;
using StagedC = Staged<16, 128, 256, 4>;
using StagedD = Staged<32, 128, 128, 4>;

__global__ void __launch_bounds__(128)
row_staged_a(const float *a, const __nv_bfloat16 *b, float scale, float *c,
             int n_cols, int k_cols) {
    StagedA::run(a, b, scale, c, n_cols, k_cols);
}
__global__ void __launch_bounds__(128)
row_staged_b(const float *a, const __nv_bfloat16 *b, float scale, float *c,
             int n_cols, int k_cols) {
    StagedB::run(a, b, scale, c, n_cols, k_cols);
}
__global__ void __launch_bounds__(128)
row_staged_c(const float *a, const __nv_bfloat16 *b, float scale, float *c,
             int n_cols, int k_cols) {
    StagedC::run(a, b, scale, c, n_cols, k_cols);
}
__global__ void __launch_bounds__(128)
row_staged_d(const float *a, const __nv_bfloat16 *b, float scale, float *c,
             int n_cols, int k_cols) {
    StagedD::run(a, b, scale, c, n_cols, k_cols);
}

using Kernel = void (*)(const float *, const __nv_bfloat16 *, float, float *, int,
                        int);

struct Result {
    const char *name;
    float us;
    float gbs;
    double digest;
};

float time_kernel(Kernel kernel, int grid, int block, const float *a,
                  const __nv_bfloat16 *b, float *c, int iterations,
                  bool rotate) {
    const size_t weight_elems = static_cast<size_t>(kExperts) * kHidden;
    auto weight_at = [&](int i) {
        return rotate ? b + static_cast<size_t>(i % kCopies) * weight_elems : b;
    };
    for (int warm = 0; warm < 3; ++warm) {
        kernel<<<grid, block>>>(a, weight_at(warm), 1.0f, c, kExperts, kHidden);
    }
    CHECK(cudaDeviceSynchronize());
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) {
        kernel<<<grid, block>>>(a, weight_at(i), 1.0f, c, kExperts, kHidden);
    }
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float ms = 0.f;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return ms * 1000.f / static_cast<float>(iterations);
}

double digest_of(const std::vector<float> &values) {
    double total = 0.0;
    for (size_t i = 0; i < values.size(); ++i) {
        total += static_cast<double>(values[i]) * (1.0 + static_cast<double>(i % 17));
    }
    return total;
}

}  // namespace

int main(int argc, char **argv) {
    const int iterations = argc > 1 ? std::atoi(argv[1]) : 200;

    std::vector<float> x(kHidden);
    for (int i = 0; i < kHidden; ++i) {
        x[i] = std::sin(static_cast<float>(i) * 0.013f);
    }
    const size_t weight_elems = static_cast<size_t>(kExperts) * kHidden;
    std::vector<__nv_bfloat16> weight(weight_elems * kCopies);
    for (size_t i = 0; i < weight.size(); ++i) {
        weight[i] = __float2bfloat16(
            std::cos(static_cast<float>(i % 4096) * 0.0071f) * 0.02f);
    }

    float *device_x = nullptr;
    __nv_bfloat16 *device_b = nullptr;
    float *device_c = nullptr;
    CHECK(cudaMalloc(&device_x, sizeof(float) * kHidden));
    CHECK(cudaMalloc(&device_b, sizeof(__nv_bfloat16) * weight.size()));
    CHECK(cudaMalloc(&device_c, sizeof(float) * kExperts));
    CHECK(cudaMemcpy(device_x, x.data(), sizeof(float) * kHidden,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(device_b, weight.data(),
                     sizeof(__nv_bfloat16) * weight.size(),
                     cudaMemcpyHostToDevice));

    const double bytes = static_cast<double>(kExperts) * kHidden * 2.0 +
                         static_cast<double>(kHidden) * 4.0;
    const int grid = (kExperts + dense_row_threads - 1) / dense_row_threads;
    struct Arm {
        const char *name;
        Kernel kernel;
        int grid;
        int block;
    };
    const Arm arms[] = {
        {"ship     warm (16x1)", moe_dense_f32_gemm_row, grid, dense_row_threads},
        {"ship     cold (16x1)", moe_dense_f32_gemm_row, grid, dense_row_threads},
        {"staged  8x512x2  ", row_staged_a, (kExperts + 7) / 8, 128},
        {"staged  8x512x4  ", row_staged_b, (kExperts + 7) / 8, 128},
        {"staged 16x256x4  ", row_staged_c, (kExperts + 15) / 16, 128},
        {"staged 32x128x4  ", row_staged_d, (kExperts + 31) / 32, 128},
    };

    std::vector<float> out(kExperts);
    const double control_cold = 0.0;
    (void)control_cold;
    std::vector<Result> results;
    for (size_t index = 0; index < sizeof(arms) / sizeof(arms[0]); ++index) {
        const Arm &arm = arms[index];
        const bool rotate = index != 0;
        CHECK(cudaMemset(device_c, 0, sizeof(float) * kExperts));
        const float us = time_kernel(arm.kernel, arm.grid, arm.block, device_x,
                                     device_b, device_c, iterations, rotate);
        CHECK(cudaMemcpy(out.data(), device_c, sizeof(float) * kExperts,
                         cudaMemcpyDeviceToHost));
        results.push_back({arm.name, us,
                           static_cast<float>(bytes / (us * 1e-6) / 1e9),
                           digest_of(out)});
    }

    std::printf("decode router GEMV: 512 columns x 2,560 bf16 = %.2f MB, "
                "%d iterations, %d weight copies (cold rotation)\n",
                bytes / 1e6, iterations, kCopies);
    const double control = results[1].us;
    for (const Result &result : results) {
        std::printf("  %-24s %8.2f us  %7.1f GB/s  %5.2fx vs cold ship  "
                    "digest %.6f\n",
                    result.name, result.us, result.gbs, control / result.us,
                    result.digest);
    }
    for (const Result &result : results) {
        if (result.digest != results[0].digest) {
            std::printf("  MISMATCH %s digest %.6f vs control %.6f\n", result.name,
                        result.digest, results[0].digest);
            return 1;
        }
    }
    return 0;
}
