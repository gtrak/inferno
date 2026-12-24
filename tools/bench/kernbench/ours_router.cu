// W21-KERNBENCH, OUR side: moe_router_row_topk (512 experts x 2560 bf16 gate), grid 64x1 block 128x1.
#include <cuda_bf16.h>

#include "common.cuh"

#include "core/src/kernels/moe.cu"

int main() {
    constexpr int n_cols = 512, k_cols = 2560, top_k = 10;
    float *a = static_cast<float *>(alloc_bytes((size_t)k_cols * 4, 0x3f));
    __nv_bfloat16 *b = static_cast<__nv_bfloat16 *>(alloc_bytes((size_t)n_cols * k_cols * 2, 0x3f));
    float *c = static_cast<float *>(alloc_bytes((size_t)n_cols * 4, 0));
    uint32_t *indices = static_cast<uint32_t *>(alloc_bytes((size_t)top_k * 4, 0));
    float *weights = static_cast<float *>(alloc_bytes((size_t)top_k * 4, 0));
    unsigned int *arrived = static_cast<unsigned int *>(alloc_bytes(4, 0));

    const size_t bytes = (size_t)n_cols * k_cols * 2 + (size_t)k_cols * 4 + (size_t)n_cols * 4;
    const unsigned grid = (unsigned)((n_cols + staged_columns - 1) / staged_columns);

    const double empty = bench_us([]() { kernbench_empty_kernel<<<1, 32>>>(); });
    std::printf("# W21-KERNBENCH ours router (empty kernel bracket %.2f us) grid=%u block=%d\n", empty, grid,
                staged_threads);

    const double us = bench_us([&]() {
        moe_router_row_topk<<<dim3(grid, 1, 1), staged_threads>>>(a, b, 1.0f, c, indices, weights, arrived, n_cols,
                                                                  k_cols, top_k);
    });
    report("router", "ours", us, (double)bytes);
    CK(cudaDeviceSynchronize());
    float hc0 = 0, hw0 = 0; unsigned hi0 = 0;
    CK(cudaMemcpy(&hc0, c, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&hi0, indices, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&hw0, weights, 4, cudaMemcpyDeviceToHost));
    std::printf("checksum logit0=%.6f id0=%u w0=%.6f\n", hc0, hi0, hw0);
    return 0;
}
