// W21-KERNBENCH: the engine's hc8 up: general entry vs the new four-stream entry.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "common.cuh"

#include "core/src/kernels/elementwise.cu"

__global__ void __launch_bounds__(128, 10)
up_s4_lb10(const float *__restrict__ lv, const int8_t *__restrict__ q, const __half *__restrict__ sc,
           const float *__restrict__ nm, float *__restrict__ mx, __nv_bfloat16 *__restrict__ mb, int lr, int hd) {
    ew_hyper_up_column_hc8<4>(lv, q, sc, nm, mx, lr, hd, mb);
}
__global__ void __launch_bounds__(128, 8)
up_s4_lb8(const float *__restrict__ lv, const int8_t *__restrict__ q, const __half *__restrict__ sc,
          const float *__restrict__ nm, float *__restrict__ mx, __nv_bfloat16 *__restrict__ mb, int lr, int hd) {
    ew_hyper_up_column_hc8<4>(lv, q, sc, nm, mx, lr, hd, mb);
}

int main() {
    constexpr int hidden = 2560, streams = 4, lowrank = 320;
    int8_t *q_up = static_cast<int8_t *>(alloc_bytes((size_t)streams * hidden * lowrank, 1));
    __half *s_up = static_cast<__half *>(alloc_bytes((size_t)streams * hidden * (lowrank / 32) * 2, 0x3c));
    float *lowrank_values = static_cast<float *>(alloc_bytes(lowrank * 4, 0x3f));
    float *normed = static_cast<float *>(alloc_bytes(streams * hidden * 4, 0x3f));
    float *mixed_a = static_cast<float *>(alloc_bytes(hidden * 4, 0));
    float *mixed_b = static_cast<float *>(alloc_bytes(hidden * 4, 0));
    __nv_bfloat16 *mixed_bf16 = static_cast<__nv_bfloat16 *>(alloc_bytes(hidden * 2, 0));
    const size_t bytes = (size_t)streams * hidden * lowrank +
                         (size_t)streams * hidden * (lowrank / 32) * 2 + (size_t)streams * hidden * 4;
    const double empty = bench_us([]() { kernbench_empty_kernel<<<1, 32>>>(); });
    std::printf("# W21-KERNBENCH hc8 up: general vs streams4 entry (empty bracket %.2f us)\n", empty);

    ew_hyper_up_hc8<<<dim3(hidden / 4, 1, 1), 128>>>(lowrank_values, q_up, s_up, normed, mixed_a, mixed_bf16,
                                                    lowrank, hidden, streams);
    ew_hyper_up_hc8_streams4<<<dim3(hidden / 4, 1, 1), 128>>>(lowrank_values, q_up, s_up, normed, mixed_b,
                                                              mixed_bf16, lowrank, hidden, streams);
    CK(cudaDeviceSynchronize());
    float *ha = static_cast<float *>(std::malloc(hidden * 4));
    float *hb = static_cast<float *>(std::malloc(hidden * 4));
    CK(cudaMemcpy(ha, mixed_a, hidden * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb, mixed_b, hidden * 4, cudaMemcpyDeviceToHost));
    int diff = 0;
    for (int i = 0; i < hidden; ++i) diff += (ha[i] != hb[i]);
    std::printf("bit-diff words: %d of %d (%.8f vs %.8f)\n", diff, hidden, ha[0], hb[0]);

    report("hyper/up hc8 general", "ours", bench_us([&]() {
        ew_hyper_up_hc8<<<dim3(hidden / 4, 1, 1), 128>>>(lowrank_values, q_up, s_up, normed, mixed_a, mixed_bf16,
                                                         lowrank, hidden, streams);
    }), (double)bytes);
    report("hyper/up hc8 streams4", "ours", bench_us([&]() {
        ew_hyper_up_hc8_streams4<<<dim3(hidden / 4, 1, 1), 128>>>(lowrank_values, q_up, s_up, normed, mixed_b,
                                                                  mixed_bf16, lowrank, hidden, streams);
    }), (double)bytes);
    report("hyper/up hc8 lb(128,10)", "ours", bench_us([&]() {
        up_s4_lb10<<<dim3(hidden / 4, 1, 1), 128>>>(lowrank_values, q_up, s_up, normed, mixed_b, mixed_bf16, lowrank, hidden);
    }), (double)bytes);
    report("hyper/up hc8 lb(128,8)", "ours", bench_us([&]() {
        up_s4_lb8<<<dim3(hidden / 4, 1, 1), 128>>>(lowrank_values, q_up, s_up, normed, mixed_b, mixed_bf16, lowrank, hidden);
    }), (double)bytes);
    return 0;
}
