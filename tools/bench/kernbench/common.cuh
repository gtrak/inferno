// W21-KERNBENCH common timing helpers: cold-L2, 1 warm-up + 6 samples, median.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(call)                                                            \
    do {                                                                    \
        cudaError_t s_ = (call);                                            \
        if (s_ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA %s at %d: %s\n", #call, __LINE__,     \
                         cudaGetErrorString(s_));                           \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

inline void *alloc_bytes(size_t bytes, int value) {
    void *p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess || cudaMemset(p, value, bytes) != cudaSuccess) {
        std::fprintf(stderr, "allocation/memset failed for %zu bytes\n", bytes);
        std::exit(1);
    }
    return p;
}

inline void flush_l2() {
    static void *buf = nullptr;
    static constexpr size_t bytes = 256ull * 1024u * 1024u;
    if (buf == nullptr) buf = alloc_bytes(bytes, 0x5a);
    CK(cudaMemset(buf, 0xa5, bytes));
    CK(cudaDeviceSynchronize());
}

struct Sample {
    double us;
};

// 1 warm-up, then `samples` (default 6) timed launches, each after an L2 flush.
template <class F>
double bench_us(F &&launch, int samples =6) {
    flush_l2();
    launch();
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<float> ms(static_cast<size_t>(samples));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = 0; i < samples; ++i) {
        flush_l2();
        CK(cudaEventRecord(a, nullptr));
        launch();
        CK(cudaEventRecord(b, nullptr));
        CK(cudaEventSynchronize(b));
        float t = 0.0f;
        CK(cudaEventElapsedTime(&t, a, b));
        ms[static_cast<size_t>(i)] = t * 1000.0f;
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    std::sort(ms.begin(), ms.end());
    return samples % 2 ? ms[samples / 2] : 0.5 * (ms[samples / 2 - 1] + ms[samples / 2]);
}

constexpr double read_ceiling_gbps = 435.0;

inline void report(const char *family, const char *side, double us, double bytes) {
    const double mb = bytes / 1.0e6;
    const double gbps = bytes / (us * 1.0e3);
    std::printf("%-26s %-7s %9.2f us  %8.3f MB  %7.1f GB/s  %5.1f %%435\n", family, side, us, mb,
                gbps, 100.0 * gbps / read_ceiling_gbps);
    std::fflush(stdout);
}

__global__ void kernbench_empty_kernel() {}
