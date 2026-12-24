// W21-KERNBENCH, BASALT side: hc_fused_read, one launch per hyper read (8-bit hc8 copies).
#include <cstring>

#include "common.cuh"

#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"

using basalt::kernels::HcFusedArgs;

int main(int argc, char **argv) {
    const bool with_router = argc > 1 && std::strcmp(argv[1], "router") == 0;
    constexpr int N = 2560, HC = 4, D = N * HC, LR = 320, NE = 512, T = 1;

    float *R = static_cast<float *>(alloc_bytes((size_t)D * 4, 0x3f));
    float *R_out = static_cast<float *>(alloc_bytes((size_t)D * 4, 0));
    float *w_norm = static_cast<float *>(alloc_bytes((size_t)D * 4, 0x3f));
    uint16_t *w_down = static_cast<uint16_t *>(alloc_bytes((size_t)LR * D * 2, 0x3f));
    uint16_t *w_up = static_cast<uint16_t *>(alloc_bytes((size_t)D * LR * 2, 0x3f));
    uint16_t *w_inject = static_cast<uint16_t *>(alloc_bytes((size_t)HC * D * 2, 0x3f));
    float *lo = static_cast<float *>(alloc_bytes((size_t)LR * 4, 0));
    float *rs = static_cast<float *>(alloc_bytes((size_t)HC * 4, 0));
    float *inject_out = static_cast<float *>(alloc_bytes((size_t)HC * 4, 0));
    float *mixed = static_cast<float *>(alloc_bytes((size_t)N * 4, 0));
    float *xn = static_cast<float *>(alloc_bytes((size_t)D * 4, 0));
    // 8-bit copies: int8 codes, one f16 scale per 32 contracted elements
    int8_t *q_down = static_cast<int8_t *>(alloc_bytes((size_t)LR * D, 1));
    uint16_t *s_down = static_cast<uint16_t *>(alloc_bytes((size_t)LR * (D / 32) * 2, 0x3c));
    int8_t *q_up = static_cast<int8_t *>(alloc_bytes((size_t)HC * N * LR, 1));
    uint16_t *s_up = static_cast<uint16_t *>(alloc_bytes((size_t)HC * N * 16 * 2, 0x3c));
    int8_t *q_inject = static_cast<int8_t *>(alloc_bytes((size_t)HC * D, 1));
    uint16_t *s_inject = static_cast<uint16_t *>(alloc_bytes((size_t)HC * (D / 32) * 2, 0x3c));
    uint16_t *w_router = static_cast<uint16_t *>(alloc_bytes((size_t)NE * N * 2, 0x3f));
    float *logits = static_cast<float *>(alloc_bytes((size_t)NE * 4, 0));
    int32_t *ids = static_cast<int32_t *>(alloc_bytes(10 * 4, 0));
    float *weights = static_cast<float *>(alloc_bytes(10 * 4, 0));

    HcFusedArgs a{};
    a.T = T;
    a.R = R;
    a.R_out = R;
    a.apply = false;
    a.w_norm = w_norm;
    a.w_down = w_down;
    a.w_up = w_up;
    a.w_inject = w_inject;
    a.eps = 1.0e-6f;
    a.lo = lo;
    a.rs = rs;
    a.inject_out = inject_out;
    a.mixed = mixed;
    a.xn = xn;
    if (with_router) {
        a.w_router = w_router;
        a.logits = logits;
        a.ids = ids;
        a.weights = weights;
    }
    a.q_down = q_down;
    a.s_down = s_down;
    a.q_up = q_up;
    a.s_up = s_up;
    a.q_inject = q_inject;
    a.s_inject = s_inject;

    basalt::kernels::hc_fused_init();
    CK(cudaDeviceSynchronize());

    const size_t bytes = (size_t)LR * D + (size_t)LR * (D / 32) * 2 + (size_t)HC * N * LR + (size_t)HC * N * 16 * 2 +
                         (size_t)HC * D + (size_t)HC * (D / 32) * 2 + (size_t)D * 4 + (size_t)D * 4 +
                         (with_router ? (size_t)NE * N * 2 : 0);

    const double empty = bench_us([]() { kernbench_empty_kernel<<<1, 32>>>(); });
    std::printf("# W21-KERNBENCH basalt hc_fused_read (empty kernel bracket %.2f us)\n", empty);

    const double us = bench_us([&]() { basalt::kernels::hc_fused_read(a, nullptr); });
    report(with_router ? "hyper/read+router" : "hyper/read", "theirs", us, (double)bytes);
    CK(cudaDeviceSynchronize());
    float host[3] = {0, 0, 0};
    CK(cudaMemcpy(&host[0], mixed, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&host[1], lo, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&host[2], rs, 4, cudaMemcpyDeviceToHost));
    std::printf("checksum mixed=%.6f lo=%.6f rs=%.6f%s\n", host[0], host[1], host[2],
                with_router ? " (router on)" : "");
    return 0;
}
