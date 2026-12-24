// W21-KERNBENCH, BASALT side: basalt::kernels::router (f32 gate rows, one block a row) + router_select.
#include <cstring>

#include "common.cuh"

#include "basalt/kernels/router.hpp"

int main() {
    constexpr int NE = 512, EMB = 2560, K = 10;
    float *x = static_cast<float *>(alloc_bytes((size_t)EMB * 4, 0x3f));
    float *gate = static_cast<float *>(alloc_bytes((size_t)NE * EMB * 4, 0x3f));
    float *bias = static_cast<float *>(alloc_bytes((size_t)NE * 4, 0));
    float *logits = static_cast<float *>(alloc_bytes((size_t)NE * 4, 0));
    int32_t *ids = static_cast<int32_t *>(alloc_bytes((size_t)K * 4, 0));
    float *weights = static_cast<float *>(alloc_bytes((size_t)K * 4, 0));

    basalt::kernels::RouterArgs args{};
    args.n_expert = NE;
    args.n_embd = EMB;
    args.k = K;
    args.weight_scale = 1.0f;
    args.gate = basalt::kernels::RouterGate::SqrtSoftplus;
    args.prior = 0.0f;

    const size_t bytes = (size_t)NE * EMB * 4 + (size_t)EMB * 4;

    const double empty = bench_us([]() { kernbench_empty_kernel<<<1, 32>>>(); });
    std::printf("# W21-KERNBENCH basalt router (empty kernel bracket %.2f us)\n", empty);

    // their decode path quantizes nothing here: the router logits kernel plus the select kernel
    const double us = bench_us([&]() {
        basalt::kernels::router(x, gate, bias, 1, args, logits, ids, weights, nullptr);
    });
    report("router", "theirs", us, (double)bytes);
    const double us_select = bench_us([&]() {
        basalt::kernels::router_select(logits, bias, 1, args, ids, weights, nullptr);
    });
    report("router/select-only", "theirs", us_select, (double)NE * 4);
    CK(cudaDeviceSynchronize());
    float hc0 = 0, hw0 = 0; int hi0 = 0;
    CK(cudaMemcpy(&hc0, logits, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&hi0, ids, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&hw0, weights, 4, cudaMemcpyDeviceToHost));
    std::printf("checksum logit0=%.6f id0=%d w0=%.6f\n", hc0, hi0, hw0);
    return 0;
}
