// W18-VERIFYROOM screening bench: hyper `up` rows kernel (verify depth rows=3).
// shipped dispatcher vs single-tile rows=3 entries at minBlocks 8/9/10 and a
// lean body (single base pointer + per-use value loads; identical per-sum
// order). 16 cold matrices, plain cadence + bracketed.
//
//   nvcc -gencode arch=compute_120a,code=sm_120a -O3 -D__CUDA_ARCH_SPECIFIC__ \
//        -Xptxas -v -o /tmp/w18-verifyroom/bench_up /tmp/w18-verifyroom/bench_up.cu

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

__nv_bfloat16 *g_up = nullptr;
float *g_normed = nullptr;
float *g_lowrank = nullptr;
float *g_mixed = nullptr;
__nv_bfloat16 *g_mixed_bf16 = nullptr;
float *g_mixed_ref = nullptr;
__nv_bfloat16 *g_mixed_bf16_ref = nullptr;

// Single-tile rows=3 entry, same body as the shipped dispatcher.
template <int MinBlocks>
__global__ void __launch_bounds__(ew_hyper_up_threads, MinBlocks)
up_tile3(const float *__restrict__ lowrank_values,
         const __nv_bfloat16 *__restrict__ mix_up,
         const float *__restrict__ normed, float *__restrict__ mixed,
         __nv_bfloat16 *__restrict__ mixed_bf16, int lowrank, int hidden,
         int rows) {
    assert(rows == 3);
    ew_hyper_up_column_rows<kStreams, 3>(lowrank_values, mix_up, normed,
                                         mixed, mixed_bf16, lowrank, hidden,
                                         rows);
}

// Lean rows=3 body: one base pointer + a stride instead of four row pointers,
// value loads folded into the accumulation (each sum keeps the same ascending
// step / u / lane order), row count and clamp folded to 3.
template <int MinBlocks>
__global__ void __launch_bounds__(ew_hyper_up_threads, MinBlocks)
up_tile3_lean(const float *__restrict__ lowrank_values,
              const __nv_bfloat16 *__restrict__ mix_up,
              const float *__restrict__ normed, float *__restrict__ mixed,
              __nv_bfloat16 *__restrict__ mixed_bf16, int lowrank, int hidden,
              int rows) {
    assert(rows == 3 && kStreams == 4);
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const int warps = static_cast<int>(blockDim.x) / ew_warp;
    const int column = static_cast<int>(blockIdx.x) * warps + warp;
    if (column >= hidden) return;
    const float divisor = static_cast<float>(kStreams);
    const long hyper_stride = static_cast<long>(kStreams) * hidden;
    const __nv_bfloat16 *up_col =
        mix_up + static_cast<long>(column) * lowrank;
    const long stream_stride = static_cast<long>(hidden) * lowrank;
    float sums[3][kStreams];
#pragma unroll
    for (int t = 0; t < 3; ++t) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) sums[t][s] = 0.0f;
    }
    const int steps = lowrank / ew_warp;
    int step = 0;
    for (; step + ew_hyper_up_steps <= steps; step += ew_hyper_up_steps) {
        __nv_bfloat16 weight[ew_hyper_up_steps][kStreams];
#pragma unroll
        for (int u = 0; u < ew_hyper_up_steps; ++u) {
            const int index = (step + u) * ew_warp + lane;
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                weight[u][s] = up_col[s * stream_stride + index];
            }
        }
#pragma unroll
        for (int u = 0; u < ew_hyper_up_steps; ++u) {
            const int index = (step + u) * ew_warp + lane;
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const int seq = t < rows ? t : rows - 1;
                const float value = lowrank_values[seq * lowrank + index];
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    sums[t][s] += value * __bfloat162float(weight[u][s]);
                }
            }
        }
    }
    for (; step < steps; ++step) {
        const int index = step * ew_warp + lane;
        __nv_bfloat16 weight[kStreams];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            weight[s] = up_col[s * stream_stride + index];
        }
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const int seq = t < rows ? t : rows - 1;
            const float value = lowrank_values[seq * lowrank + index];
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                sums[t][s] += value * __bfloat162float(weight[s]);
            }
        }
    }
    for (int index = steps * ew_warp + lane; index < lowrank; index += ew_warp) {
        __nv_bfloat16 weight[kStreams];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            weight[s] = up_col[s * stream_stride + index];
        }
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const int seq = t < rows ? t : rows - 1;
            const float value = lowrank_values[seq * lowrank + index];
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                sums[t][s] += value * __bfloat162float(weight[s]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < 3; ++t) {
        const int seq = t < rows ? t : rows - 1;
        float totals[kStreams];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) totals[s] = ew_warp_sum(sums[t][s]);
        if (lane == 0) {
            float total = 0.0f;
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                total += ew_sigmoid(totals[s]) *
                         normed[static_cast<long>(seq) * hyper_stride +
                                static_cast<long>(s) * hidden + column];
            }
            if (t < rows) {
                const float value = total / divisor;
                mixed[static_cast<long>(t) * hidden + column] = value;
                if (mixed_bf16 != nullptr) {
                    mixed_bf16[static_cast<long>(t) * hidden + column] =
                        __float2bfloat16_rn(value);
                }
            }
        }
    }
}

void shipped(int m, int rows) {
    ew_hyper_up_bf16_rows_streams4<<<kUpBlocks, kUpWarps * 32>>>(
        g_lowrank, g_up + static_cast<long>(m) * kStreams * kHidden * kLowrank,
        g_normed, g_mixed, g_mixed_bf16, kLowrank, kHidden, kStreams, rows);
}
void tile3_8(int m, int rows) {
    up_tile3<8><<<kUpBlocks, kUpWarps * 32>>>(
        g_lowrank, g_up + static_cast<long>(m) * kStreams * kHidden * kLowrank,
        g_normed, g_mixed, g_mixed_bf16, kLowrank, kHidden, rows);
}
void tile3_9(int m, int rows) {
    up_tile3<9><<<kUpBlocks, kUpWarps * 32>>>(
        g_lowrank, g_up + static_cast<long>(m) * kStreams * kHidden * kLowrank,
        g_normed, g_mixed, g_mixed_bf16, kLowrank, kHidden, rows);
}
void tile3_10(int m, int rows) {
    up_tile3<10><<<kUpBlocks, kUpWarps * 32>>>(
        g_lowrank, g_up + static_cast<long>(m) * kStreams * kHidden * kLowrank,
        g_normed, g_mixed, g_mixed_bf16, kLowrank, kHidden, rows);
}
void lean3_8(int m, int rows) {
    up_tile3_lean<8><<<kUpBlocks, kUpWarps * 32>>>(
        g_lowrank, g_up + static_cast<long>(m) * kStreams * kHidden * kLowrank,
        g_normed, g_mixed, g_mixed_bf16, kLowrank, kHidden, rows);
}
void lean3_9(int m, int rows) {
    up_tile3_lean<9><<<kUpBlocks, kUpWarps * 32>>>(
        g_lowrank, g_up + static_cast<long>(m) * kStreams * kHidden * kLowrank,
        g_normed, g_mixed, g_mixed_bf16, kLowrank, kHidden, rows);
}
void lean3_10(int m, int rows) {
    up_tile3_lean<10><<<kUpBlocks, kUpWarps * 32>>>(
        g_lowrank, g_up + static_cast<long>(m) * kStreams * kHidden * kLowrank,
        g_normed, g_mixed, g_mixed_bf16, kLowrank, kHidden, rows);
}
void lean3_12(int m, int rows) {
    up_tile3_lean<12><<<kUpBlocks, kUpWarps * 32>>>(
        g_lowrank, g_up + static_cast<long>(m) * kStreams * kHidden * kLowrank,
        g_normed, g_mixed, g_mixed_bf16, kLowrank, kHidden, rows);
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
    std::printf("device %s, %d SMs, L2 %zu B; up matrix %zu B\n", p.name, p.multiProcessorCount, (size_t)p.l2CacheSize, up_bytes);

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
        {"shipped", shipped}, {"tile3_8", tile3_8}, {"tile3_9", tile3_9},
        {"tile3_10", tile3_10}, {"lean3_8", lean3_8}, {"lean3_9", lean3_9},
        {"lean3_10", lean3_10}, {"lean3_12", lean3_12},
    };
    std::printf("%-10s %10s %10s %8s\n", "arm", "us", "GB/s", "identity");
    std::vector<double> base;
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
        const double us = time_plain(arm.fn, 3, iters);
        std::printf("%-10s %10.2f %10.1f %8s\n", arm.name, us, up_bytes / (us * 1e3), differ ? "DIFFER" : "equal");
    }
    return 0;
}
