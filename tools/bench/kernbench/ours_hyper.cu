// W21-KERNBENCH, OUR side: hyper-connection read (norm + down + up) at the audited grid.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstring>

#include "common.cuh"

#include "core/src/kernels/elementwise.cu"

int main(int argc, char **argv) {
    const bool hc8 = argc > 1 && std::strcmp(argv[1], "hc8") == 0;

    constexpr int hidden = 2560;
    constexpr int streams = 4;
    constexpr int hyper = streams * hidden;   // 10240
    constexpr int lowrank = 320;

    float *input = static_cast<float *>(alloc_bytes((size_t)hyper * 4, 0x3f));
    __nv_bfloat16 *norm_weight = static_cast<__nv_bfloat16 *>(alloc_bytes((size_t)hyper * 2, 0x3f));
    float *normed = static_cast<float *>(alloc_bytes((size_t)hyper * 4, 0));
    __nv_bfloat16 *mix_down = static_cast<__nv_bfloat16 *>(alloc_bytes((size_t)lowrank * hyper * 2, 0x3f));
    int8_t *q_down = static_cast<int8_t *>(alloc_bytes((size_t)lowrank * hyper, 1));
    __half *s_down = static_cast<__half *>(alloc_bytes((size_t)lowrank * (hyper / 32) * 2, 0x3c));
    __nv_bfloat16 *inject_weight = static_cast<__nv_bfloat16 *>(alloc_bytes((size_t)streams * hyper * 2, 0x3f));
    float *lowrank_values = static_cast<float *>(alloc_bytes((size_t)lowrank * 4, 0));
    float *injection = static_cast<float *>(alloc_bytes((size_t)streams * 4, 0));
    __nv_bfloat16 *mix_up = static_cast<__nv_bfloat16 *>(alloc_bytes((size_t)streams * hidden * lowrank * 2, 0x3f));
    int8_t *q_up = static_cast<int8_t *>(alloc_bytes((size_t)streams * hidden * lowrank, 1));
    __half *s_up = static_cast<__half *>(alloc_bytes((size_t)streams * hidden * (lowrank / 32) * 2, 0x3c));
    float *mixed = static_cast<float *>(alloc_bytes((size_t)hidden * 4, 0));
    __nv_bfloat16 *mixed_bf16 = static_cast<__nv_bfloat16 *>(alloc_bytes((size_t)hidden * 2, 0));

    const size_t norm_bytes = (size_t)hyper * 4 + (size_t)hyper * 2;
    const size_t down_bytes = (size_t)lowrank * hyper * 2 + (size_t)streams * hyper * 2 + (size_t)hyper * 4;
    const size_t up_bytes = (size_t)streams * hidden * lowrank * 2 + (size_t)hyper * 4;
    const size_t down_hc8_bytes = (size_t)lowrank * hyper + (size_t)lowrank * (hyper / 32) * 2 +
                                  (size_t)streams * hyper * 2 + (size_t)hyper * 4;
    const size_t up_hc8_bytes = (size_t)streams * hidden * lowrank + (size_t)streams * hidden * (lowrank / 32) * 2 +
                                (size_t)hyper * 4;

    const unsigned chain_shared = (unsigned)(ew_chain_tile_floats * sizeof(float));
    const unsigned norm_shared = 9 * sizeof(float);

    auto norm = [&]() {
        ew_hyper_norm_bf16<<<dim3(streams, 1, 1), 256, norm_shared>>>(
            input, norm_weight, normed, hidden, streams, 1.0e-6f);
    };
    auto down_bf16 = [&]() {
        ew_hyper_down_bf16<<<dim3(lowrank + streams, 1, 1), ew_warp, chain_shared>>>(
            normed, mix_down, inject_weight, lowrank_values, injection, hyper, lowrank, streams);
    };
    auto up_bf16 = [&]() {
        ew_hyper_up_bf16_streams4<<<dim3(hidden / 4, 1, 1), 4 * ew_warp>>>(
            lowrank_values, mix_up, normed, mixed, mixed_bf16, lowrank, hidden, streams);
    };
    auto down_hc8 = [&]() {
        ew_hyper_down_hc8<<<dim3(lowrank + streams, 1, 1), ew_warp, chain_shared>>>(
            normed, q_down, s_down, inject_weight, lowrank_values, injection, hyper, lowrank, streams);
    };
    auto up_hc8 = [&]() {
        ew_hyper_up_hc8<<<dim3(hidden / 4, 1, 1), 128>>>(lowrank_values, q_up, s_up, normed, mixed, mixed_bf16,
                                                        lowrank, hidden, streams);
    };

    const double empty = bench_us([]() { kernbench_empty_kernel<<<1, 32>>>(); });
    std::printf("# W21-KERNBENCH ours hyper (empty kernel bracket %.2f us)\n", empty);

    report("hyper/norm", "ours", bench_us(norm), (double)norm_bytes);
    if (!hc8) {
        report("hyper/down", "ours", bench_us(down_bf16), (double)down_bytes);
        report("hyper/up", "ours", bench_us(up_bf16), (double)up_bytes);
        report("hyper/norm+down+up", "ours",
               bench_us([&]() { norm(); down_bf16(); up_bf16(); }),
               (double)(norm_bytes + down_bytes + up_bytes));
    } else {
        report("hyper/down", "ours-hc8", bench_us(down_hc8), (double)down_hc8_bytes);
        report("hyper/up", "ours-hc8", bench_us(up_hc8), (double)up_hc8_bytes);
        report("hyper/norm+down+up", "ours-hc8",
               bench_us([&]() { norm(); down_hc8(); up_hc8(); }),
               (double)(norm_bytes + down_hc8_bytes + up_hc8_bytes));
    }
    CK(cudaDeviceSynchronize());
    float host[3] = {0, 0, 0};
    CK(cudaMemcpy(&host[0], normed, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&host[1], mixed, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&host[2], lowrank_values, 4, cudaMemcpyDeviceToHost));
    std::printf("checksum normed=%.6f mixed=%.6f lowrank=%.6f\n", host[0], host[1], host[2]);
    return 0;
}
