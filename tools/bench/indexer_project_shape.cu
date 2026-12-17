// The decode `indexer_project`: why is 3.28 MB taking 64 us?
//
// `indexer_project` at a decode step (`rows == 1`, `in_features` 2,560,
// `out_features` 640) is launched `grid (1, 5, 1) block (128, 1, 1)`: one
// thread per output column, 20 warps on a 36-SM card. The 1-token kernel audit
// on rank 0 measures **64.2 us a launch** (3 launches, 0.193 ms = 2.0 % of the
// sampled rank-0 device time, and 12 indexed layers across the four ranks =
// 0.77 ms/token on the serial chain) against a 3.28 MB / 474.3 GB/s = **6.9 us**
// byte floor - **51 GB/s, 11 % of the floor**. It is the worst achieved rate in
// the decode step (`k4-decode-residual-2026-12-17.md` §2), the same disease the
// decode router GEMM had before its staged block (`moe_dense_f32_gemm_row_staged`,
// 3.37x).
//
// The regime the engine runs in is cold: the layer's own ~118 MB of other reads
// evicts the 3.3 MB projection weight from L2 every step, and each of the 12
// indexed layers has its own copy. This bench reproduces that by rotating over
// 12 weight copies (39.3 MB): each launch reads a copy no launch has touched
// for 12 iterations.
//
// Arms, all bit-identical by construction: every column's sum is
// `total += a.x * b.x + a.y * b.y` over ascending pairs (`index_dot_octet`'s
// own expression, called on the same bf16 words in the same order). Only how
// many loads are in flight and which thread issues them changes - the shipped
// kernel hoists four 16-byte octets (64 B) a lane in a 20-warp grid, the staged
// form streams the columns' weight rows into shared with `cp.async` while one
// thread per column accumulates the previous chunk.
//
// Build: nvcc -gencode arch=compute_120a,code=sm_120a -O3 -Xptxas -v \
//            -o /tmp/indexer_project_shape tools/bench/indexer_project_shape.cu
// Run  : tools/gpu-lock.sh /tmp/indexer_project_shape [iterations]

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../../core/src/kernels/attention.cu"

namespace {

constexpr int kCols = 640;     // (index_heads 4 + index_kv_heads 1) * index_dim 128
constexpr int kK = 2560;       // hidden_size
constexpr int kCopies = 12;    // the engine's 12 indexed layers, one weight each
constexpr int kShipThreads = 128;

#define CHECK(condition)                                                     \
    do {                                                                     \
        const cudaError_t status = (condition);                              \
        if (status != cudaSuccess) {                                         \
            std::fprintf(stderr, "CUDA %s at %s:%d\n",                       \
                         cudaGetErrorString(status), __FILE__, __LINE__);    \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

__device__ __forceinline__ void ix_cp16(void *smem, const void *gmem) {
    const unsigned int address = shared_address(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(address),
                 "l"(gmem));
}

__device__ __forceinline__ void ix_cp16_pred(void *smem, const void *gmem,
                                             bool live) {
    const unsigned int address = shared_address(smem);
    const int bytes = live ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(address),
                 "l"(gmem), "r"(bytes));
}

__device__ __forceinline__ void ix_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int Pending>
__device__ __forceinline__ void ix_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(Pending));
}

// One thread per output column, the shipped decode shape: grid (1, 5) x 128.
__global__ void __launch_bounds__(kShipThreads)
ix_ship(const __nv_bfloat16 *hidden, const __nv_bfloat16 *weight, float *out,
        int rows, int in_features, int out_features) {
    const int row = blockIdx.x;
    const int column = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= rows || column >= out_features) {
        return;
    }
    const __nv_bfloat16 *source =
        hidden + static_cast<long long>(row) * in_features;
    const __nv_bfloat16 *row_weight =
        weight + static_cast<long long>(column) * in_features;
    float total = 0.0f;
    const int quad_elems = 4 * index_octet_elems;
    int base = 0;
    for (; base + quad_elems <= in_features; base += quad_elems) {
        const uint4 hidden0 = *reinterpret_cast<const uint4 *>(source + base);
        const uint4 weight0 = *reinterpret_cast<const uint4 *>(row_weight + base);
        const uint4 hidden1 =
            *reinterpret_cast<const uint4 *>(source + base + index_octet_elems);
        const uint4 weight1 = *reinterpret_cast<const uint4 *>(
            row_weight + base + index_octet_elems);
        const uint4 hidden2 = *reinterpret_cast<const uint4 *>(
            source + base + 2 * index_octet_elems);
        const uint4 weight2 = *reinterpret_cast<const uint4 *>(
            row_weight + base + 2 * index_octet_elems);
        const uint4 hidden3 = *reinterpret_cast<const uint4 *>(
            source + base + 3 * index_octet_elems);
        const uint4 weight3 = *reinterpret_cast<const uint4 *>(
            row_weight + base + 3 * index_octet_elems);
        total = index_dot_octet(hidden0, weight0, total);
        total = index_dot_octet(hidden1, weight1, total);
        total = index_dot_octet(hidden2, weight2, total);
        total = index_dot_octet(hidden3, weight3, total);
    }
    for (; base < in_features; base += index_octet_elems) {
        const uint4 packed_hidden =
            *reinterpret_cast<const uint4 *>(source + base);
        const uint4 packed_weight =
            *reinterpret_cast<const uint4 *>(row_weight + base);
        total = index_dot_octet(packed_hidden, packed_weight, total);
    }
    out[static_cast<long long>(row) * out_features + column] = total;
}

// --- the cooperative staged form -------------------------------------------
//
// One block owns `Columns` output columns. `Threads` threads stream those
// columns' weight rows for one k chunk, plus the chunk of the activation row,
// into shared with `cp.async`, while one thread per column accumulates the
// previous chunk in ascending `k` with `index_dot_octet`'s own expression -
// `total += a.x * b.x + a.y * b.y` a pair at a time. Every operand is the same
// bf16 word and every term is the same f32 operation in the same order, so each
// column is bit-identical to the shipped kernel.
template <int Columns, int Threads, int Chunk, int Stages>
struct Staged {
    static constexpr int pad = 8;
    static constexpr int row = Chunk + pad;
    static constexpr int stage_octets = Columns * (Chunk / 8);
    static constexpr int octets_per_thread = stage_octets / Threads;
    static_assert(Chunk % 8 == 0, "a whole number of 16 B octets a chunk");
    static_assert(stage_octets % Threads == 0, "whole copies per thread");
    static_assert((row * 2) % 16 == 0, "16-byte aligned shared rows");

    __device__ __forceinline__ static void issue(
        __nv_bfloat16 tile[Stages][Columns][row],
        __nv_bfloat16 activation[Stages][row], const __nv_bfloat16 *hidden,
        const __nv_bfloat16 *weight, int chunk, int stage, int first_column,
        int n_cols, int k_cols, int tid) {
        const int first_k = chunk * Chunk;
        for (int index = 0; index < octets_per_thread; ++index) {
            const int linear = tid * octets_per_thread + index;
            const int column_in_block = linear / (Chunk / 8);
            const int octet = linear % (Chunk / 8);
            const int column = first_column + column_in_block;
            const int k = first_k + octet * 8;
            ix_cp16_pred(&tile[stage][column_in_block][octet * 8],
                         weight + static_cast<long long>(column) * k_cols + k,
                         column < n_cols && k < k_cols);
        }
        for (int octet = tid; octet < Chunk / 8; octet += Threads) {
            const int k = first_k + octet * 8;
            ix_cp16_pred(&activation[stage][octet * 8], hidden + k,
                         k < k_cols);
        }
        ix_cp_commit();
    }

    __device__ __forceinline__ static void run(const __nv_bfloat16 *hidden,
                                               const __nv_bfloat16 *weight,
                                               float *out, int rows,
                                               int k_cols, int n_cols) {
        __shared__ __nv_bfloat16 tile[Stages][Columns][row];
        __shared__ __nv_bfloat16 activation[Stages][row];

        const int tid = static_cast<int>(threadIdx.x);
        const int first_column = static_cast<int>(blockIdx.x) * Columns;
        const int chunks = (k_cols + Chunk - 1) / Chunk;
        // Only `rows == 1` is staged; the caller gates on that.
        (void)rows;

        float total = 0.0f;
        for (int stage = 0; stage < Stages - 1 && stage < chunks; ++stage) {
            issue(tile, activation, hidden, weight, stage, stage, first_column,
                  n_cols, k_cols, tid);
        }
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int ahead = chunk + Stages - 1;
            if (ahead < chunks) {
                issue(tile, activation, hidden, weight, ahead, ahead % Stages,
                      first_column, n_cols, k_cols, tid);
            }
            const int pending = ahead < chunks ? Stages - 1 : chunks - 1 - chunk;
            if (pending <= 0) {
                ix_cp_wait<0>();
            } else if (pending == 1) {
                ix_cp_wait<1>();
            } else {
                ix_cp_wait<2>();
            }
            __syncthreads();
            const int stage = chunk % Stages;
            if (tid < Columns && first_column + tid < n_cols) {
                const __nv_bfloat16 *source = tile[stage][tid];
                const __nv_bfloat16 *values = activation[stage];
                const int remaining = k_cols - chunk * Chunk;
                const int last = remaining < Chunk ? remaining : Chunk;
                int j = 0;
                #pragma unroll 8
                for (; j + 8 <= last; j += 8) {
                    const uint4 packed_weight =
                        *reinterpret_cast<const uint4 *>(source + j);
                    const uint4 packed_hidden =
                        *reinterpret_cast<const uint4 *>(values + j);
                    total = index_dot_octet(packed_hidden, packed_weight, total);
                }
                for (; j < last; ++j) {
                    total += __bfloat162float(values[j]) *
                             __bfloat162float(source[j]);
                }
            }
            __syncthreads();
        }
        if (tid < Columns && first_column + tid < n_cols) {
            out[first_column + tid] = total;
        }
    }
};

using StagedA = Staged<8, 128, 512, 2>;
using StagedB = Staged<8, 128, 512, 4>;
using StagedC = Staged<16, 128, 256, 4>;
using StagedD = Staged<16, 128, 512, 2>;
using StagedE = Staged<32, 128, 128, 4>;
using StagedF = Staged<8, 128, 256, 2>;
using StagedG = Staged<4, 128, 512, 2>;
using StagedH = Staged<8, 64, 512, 2>;
using StagedI = Staged<8, 128, 1024, 2>;
using StagedJ = Staged<4, 64, 512, 2>;
using StagedK = Staged<8, 128, 256, 3>;
using StagedL = Staged<8, 64, 256, 2>;
using StagedM = Staged<8, 128, 128, 2>;
using StagedN = Staged<20, 128, 256, 2>;

__global__ void __launch_bounds__(128)
ix_staged_a(const __nv_bfloat16 *hidden, const __nv_bfloat16 *weight,
            float *out, int rows, int k_cols, int n_cols) {
    StagedA::run(hidden, weight, out, rows, k_cols, n_cols);
}
__global__ void __launch_bounds__(128)
ix_staged_b(const __nv_bfloat16 *hidden, const __nv_bfloat16 *weight,
            float *out, int rows, int k_cols, int n_cols) {
    StagedB::run(hidden, weight, out, rows, k_cols, n_cols);
}
__global__ void __launch_bounds__(128)
ix_staged_c(const __nv_bfloat16 *hidden, const __nv_bfloat16 *weight,
            float *out, int rows, int k_cols, int n_cols) {
    StagedC::run(hidden, weight, out, rows, k_cols, n_cols);
}
__global__ void __launch_bounds__(128)
ix_staged_d(const __nv_bfloat16 *hidden, const __nv_bfloat16 *weight,
            float *out, int rows, int k_cols, int n_cols) {
    StagedD::run(hidden, weight, out, rows, k_cols, n_cols);
}
__global__ void __launch_bounds__(128)
ix_staged_e(const __nv_bfloat16 *hidden, const __nv_bfloat16 *weight,
            float *out, int rows, int k_cols, int n_cols) {
    StagedE::run(hidden, weight, out, rows, k_cols, n_cols);
}
__global__ void __launch_bounds__(128)
ix_staged_f(const __nv_bfloat16 *hidden, const __nv_bfloat16 *weight,
            float *out, int rows, int k_cols, int n_cols) {
    StagedF::run(hidden, weight, out, rows, k_cols, n_cols);
}
__global__ void __launch_bounds__(128)
ix_staged_g(const __nv_bfloat16 *hidden, const __nv_bfloat16 *weight,
            float *out, int rows, int k_cols, int n_cols) {
    StagedG::run(hidden, weight, out, rows, k_cols, n_cols);
}
__global__ void __launch_bounds__(64)
ix_staged_h(const __nv_bfloat16 *hidden, const __nv_bfloat16 *weight,
            float *out, int rows, int k_cols, int n_cols) {
    StagedH::run(hidden, weight, out, rows, k_cols, n_cols);
}
__global__ void __launch_bounds__(128)
ix_staged_i(const __nv_bfloat16 *hidden, const __nv_bfloat16 *weight,
            float *out, int rows, int k_cols, int n_cols) {
    StagedI::run(hidden, weight, out, rows, k_cols, n_cols);
}
__global__ void __launch_bounds__(64)
ix_staged_j(const __nv_bfloat16 *hidden, const __nv_bfloat16 *weight,
            float *out, int rows, int k_cols, int n_cols) {
    StagedJ::run(hidden, weight, out, rows, k_cols, n_cols);
}
__global__ void __launch_bounds__(128)
ix_staged_k(const __nv_bfloat16 *hidden, const __nv_bfloat16 *weight,
            float *out, int rows, int k_cols, int n_cols) {
    StagedK::run(hidden, weight, out, rows, k_cols, n_cols);
}
__global__ void __launch_bounds__(64)
ix_staged_l(const __nv_bfloat16 *hidden, const __nv_bfloat16 *weight,
            float *out, int rows, int k_cols, int n_cols) {
    StagedL::run(hidden, weight, out, rows, k_cols, n_cols);
}
__global__ void __launch_bounds__(128)
ix_staged_m(const __nv_bfloat16 *hidden, const __nv_bfloat16 *weight,
            float *out, int rows, int k_cols, int n_cols) {
    StagedM::run(hidden, weight, out, rows, k_cols, n_cols);
}
__global__ void __launch_bounds__(128)
ix_staged_n(const __nv_bfloat16 *hidden, const __nv_bfloat16 *weight,
            float *out, int rows, int k_cols, int n_cols) {
    StagedN::run(hidden, weight, out, rows, k_cols, n_cols);
}

using ShipKernel = void (*)(const __nv_bfloat16 *, const __nv_bfloat16 *,
                            float *, int, int, int);
using StagedKernel = void (*)(const __nv_bfloat16 *, const __nv_bfloat16 *,
                              float *, int, int, int);

struct Arm {
    const char *name;
    bool staged;
    void *kernel;
    int grid;
    int block;
};

}  // namespace

int main(int argc, char **argv) {
    const int iterations = argc > 1 ? std::atoi(argv[1]) : 200;

    std::vector<__nv_bfloat16> hidden(kK);
    for (int i = 0; i < kK; ++i) {
        hidden[i] = __float2bfloat16(std::sin(static_cast<float>(i) * 0.013f));
    }
    const size_t weight_elems = static_cast<size_t>(kCols) * kK;
    std::vector<__nv_bfloat16> weight(weight_elems * kCopies);
    for (size_t i = 0; i < weight.size(); ++i) {
        weight[i] = __float2bfloat16(
            std::cos(static_cast<float>(i % 4096) * 0.0071f) * 0.02f);
    }

    __nv_bfloat16 *device_hidden = nullptr;
    __nv_bfloat16 *device_weight = nullptr;
    float *device_out = nullptr;
    CHECK(cudaMalloc(&device_hidden, sizeof(__nv_bfloat16) * kK));
    CHECK(cudaMalloc(&device_weight, sizeof(__nv_bfloat16) * weight.size()));
    CHECK(cudaMalloc(&device_out, sizeof(float) * kCols));
    CHECK(cudaMemcpy(device_hidden, hidden.data(), sizeof(__nv_bfloat16) * kK,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(device_weight, weight.data(),
                     sizeof(__nv_bfloat16) * weight.size(),
                     cudaMemcpyHostToDevice));

    const double bytes = static_cast<double>(kCols) * kK * 2.0 +
                         static_cast<double>(kK) * 2.0;
    const Arm arms[] = {
        {"ship   warm  (1x5x128)", false, (void *)ix_ship, 5, kShipThreads},
        {"ship   cold  (1x5x128)", false, (void *)ix_ship, 5, kShipThreads},
        {"staged  8x512x2 ", true, (void *)ix_staged_a, (kCols + 7) / 8, 128},
        {"staged  8x512x4 ", true, (void *)ix_staged_b, (kCols + 7) / 8, 128},
        {"staged 16x256x4 ", true, (void *)ix_staged_c, (kCols + 15) / 16, 128},
        {"staged 16x512x2 ", true, (void *)ix_staged_d, (kCols + 15) / 16, 128},
        {"staged 32x128x4 ", true, (void *)ix_staged_e, (kCols + 31) / 32, 128},
        {"staged  8x256x2 ", true, (void *)ix_staged_f, (kCols + 7) / 8, 128},
        {"staged  4x512x2 ", true, (void *)ix_staged_g, (kCols + 3) / 4, 128},
        {"staged  8x512x2 t64", true, (void *)ix_staged_h, (kCols + 7) / 8, 64},
        {"staged  8x1024x2", true, (void *)ix_staged_i, (kCols + 7) / 8, 128},
        {"staged  4x512x2 t64", true, (void *)ix_staged_j, (kCols + 3) / 4, 64},
        {"staged  8x256x3 ", true, (void *)ix_staged_k, (kCols + 7) / 8, 128},
        {"staged  8x256x2 t64", true, (void *)ix_staged_l, (kCols + 7) / 8, 64},
        {"staged  8x128x2 ", true, (void *)ix_staged_m, (kCols + 7) / 8, 128},
        {"staged 20x256x2 ", true, (void *)ix_staged_n, (kCols + 19) / 20, 128},
    };

    std::vector<float> reference(kCols);
    std::vector<float> out(kCols);
    std::printf("decode indexer_project: %d columns x %d bf16 = %.2f MB, %d "
                "iterations, %d weight copies (cold rotation)\n",
                kCols, kK, bytes / 1e6, iterations, kCopies);
    double control = 0.0;
    for (size_t index = 0; index < sizeof(arms) / sizeof(arms[0]); ++index) {
        const Arm &arm = arms[index];
        const bool rotate = index != 0;
        auto weight_at = [&](int i) {
            return rotate ? device_weight + static_cast<size_t>(i % kCopies) *
                                                weight_elems
                          : device_weight;
        };
        auto launch = [&](int i) {
            if (arm.staged) {
                auto kernel = reinterpret_cast<StagedKernel>(arm.kernel);
                kernel<<<arm.grid, arm.block>>>(device_hidden, weight_at(i),
                                                device_out, 1, kK, kCols);
            } else {
                auto kernel = reinterpret_cast<ShipKernel>(arm.kernel);
                kernel<<<dim3(1, arm.grid, 1), arm.block>>>(
                    device_hidden, weight_at(i), device_out, 1, kK, kCols);
            }
        };
        CHECK(cudaMemset(device_out, 0, sizeof(float) * kCols));
        for (int warm = 0; warm < 3; ++warm) {
            launch(warm);
        }
        CHECK(cudaDeviceSynchronize());
        cudaEvent_t start, stop;
        CHECK(cudaEventCreate(&start));
        CHECK(cudaEventCreate(&stop));
        CHECK(cudaEventRecord(start));
        for (int i = 0; i < iterations; ++i) {
            launch(i);
        }
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms = 0.f;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        CHECK(cudaEventDestroy(start));
        CHECK(cudaEventDestroy(stop));
        CHECK(cudaMemcpy(out.data(), device_out, sizeof(float) * kCols,
                         cudaMemcpyDeviceToHost));
        const float us = ms * 1000.f / static_cast<float>(iterations);
        if (index == 0) {
            reference = out;
        } else if (index == 1) {
            control = us;
        }
        const bool same =
            std::memcmp(out.data(), reference.data(), sizeof(float) * kCols) == 0;
        std::printf("  %-22s %8.2f us  %7.1f GB/s  %5.2fx vs cold ship  %s\n",
                    arm.name, us, bytes / (us * 1e-6) / 1e9,
                    control > 0.0 ? control / us : 1.0,
                    same ? "bits identical" : "MISMATCH");
        if (!same && index > 1) {
            return 1;
        }
    }
    return 0;
}
