// W21-KERNBENCH, BASALT side: dec_gdn_rec — one cluster launch for the whole GDN decode block of a window
// (conv, SiLU, q/k L2 norm, alpha/beta gates, delta recurrence, gated RMS norm, output q8_1).
#include <cstring>

#include "common.cuh"

#include "basalt/kernels/gdn_window.hpp"

int main() {
    constexpr int S = 128, N = 2560, HK = 16, HV = 48;
    const int C = (2 * HK + HV) * S;   // 10240
    const int ZV = HV * S;             // 6144
    const size_t state_floats = (size_t)S * HV * S + (size_t)C * 3;   // state then conv history [C][3]

    float *state = static_cast<float *>(alloc_bytes(state_floats * 4, 0x3f));
    float *state_out = static_cast<float *>(alloc_bytes(state_floats * 4, 0));
    float *qkv = static_cast<float *>(alloc_bytes((size_t)C * 4, 0x3f));
    float *conv_w = static_cast<float *>(alloc_bytes((size_t)C * 4 * 4, 0x3f));
    float *x = static_cast<float *>(alloc_bytes((size_t)N * 4, 0x3f));
    uint16_t *w_alpha = static_cast<uint16_t *>(alloc_bytes((size_t)HV * N * 2, 0x3f));
    uint16_t *w_beta = static_cast<uint16_t *>(alloc_bytes((size_t)HV * N * 2, 0x3f));
    float *dt = static_cast<float *>(alloc_bytes((size_t)HV * 4, 0x3f));
    float *ssm_a = static_cast<float *>(alloc_bytes((size_t)HV * 4, 0x3f));
    float *z = static_cast<float *>(alloc_bytes((size_t)ZV * 4, 0x3f));
    float *gamma = static_cast<float *>(alloc_bytes((size_t)S * 4, 0x3f));
    float *h = static_cast<float *>(alloc_bytes((size_t)C * 4, 0));
    float *gate = static_cast<float *>(alloc_bytes((size_t)HV * 4, 0));
    float *beta = static_cast<float *>(alloc_bytes((size_t)HV * 4, 0));
    float *y = static_cast<float *>(alloc_bytes((size_t)ZV * 4, 0));
    uint16_t *y16 = static_cast<uint16_t *>(alloc_bytes((size_t)ZV * 2, 0));
    void *yq = alloc_bytes((size_t)ZV / 32 * 36, 0);

    basalt::kernels::DecRecArgs a{};
    a.state = state;
    a.qkv = qkv;
    a.conv_w = conv_w;
    a.x = x;
    a.w_alpha = w_alpha;
    a.w_beta = w_beta;
    a.dt = dt;
    a.ssm_a = ssm_a;
    a.z = z;
    a.gamma = gamma;
    a.h = h;
    a.gate = gate;
    a.beta = beta;
    a.y = y;
    a.y16 = y16;
    a.yq = yq;
    a.state_out = state_out;
    a.C = C;
    a.n_embd = N;
    a.h_k = HK;
    a.h_v = HV;
    a.eps = 1.0e-6f;
    a.gate_act = basalt::kernels::GdnGate::Silu;

    const size_t bytes = state_floats * 4 + (size_t)C * 4 + (size_t)C * 16 + (size_t)N * 4 +
                         (size_t)HV * N * 2 * 2 + (size_t)ZV * 4;

    const double empty = bench_us([]() { kernbench_empty_kernel<<<1, 32>>>(); });
    std::printf("# W21-KERNBENCH basalt dec_gdn_rec (empty kernel bracket %.2f us)\n", empty);

    const double us = bench_us([&]() { basalt::kernels::dec_gdn_rec(a, 1, nullptr); });
    report("gdn/dec_rec", "theirs", us, (double)bytes);
    CK(cudaDeviceSynchronize());
    float host[3] = {0, 0, 0};
    CK(cudaMemcpy(&host[0], y, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&host[1], gate, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&host[2], beta, 4, cudaMemcpyDeviceToHost));
    std::printf("checksum y=%.6f gate=%.6f beta=%.6f\n", host[0], host[1], host[2]);
    return 0;
}
