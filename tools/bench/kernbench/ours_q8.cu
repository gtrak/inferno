// W21-KERNBENCH, OUR side: q8 row GEMV family at the audited grids (m = 1 token).
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "common.cuh"

#include "core/src/kernels/gemv.cu"

static void *weights(int n, int k, __half **scales, size_t *bytes) {
    const size_t scale_bytes = (size_t)n * (k / q8_block_elems) * 2;
    int8_t *w = static_cast<int8_t *>(alloc_bytes((size_t)n * k, 1));
    *scales = static_cast<__half *>(alloc_bytes(scale_bytes, 0x3c));
    *bytes = (size_t)n * k + scale_bytes;
    return w;
}

int main() {
    const unsigned empty_grid = 0;
    const double empty = bench_us([]() { kernbench_empty_kernel<<<1, 32>>>(); });
    std::printf("# W21-KERNBENCH ours q8 gemv (empty kernel bracket %.2f us)\n", empty);
    (void)empty_grid;

    // out_proj: 2560 x 6144 -> grid 80x1
    {
        __half *s = nullptr;
        size_t bytes = 0;
        int8_t *w = static_cast<int8_t *>(weights(2560, 6144, &s, &bytes));
        __nv_bfloat16 *x = static_cast<__nv_bfloat16 *>(alloc_bytes(6144 * 2, 0x3f));
        __nv_bfloat16 *y = static_cast<__nv_bfloat16 *>(alloc_bytes(2560 * 2, 0));
        unsigned grid = (2560 + gemv_rows_per_block - 1) / gemv_rows_per_block;
        report("q8/out_proj", "ours",
               bench_us([&]() {
                   gemv_q8_rows_f16<<<dim3(grid, 1, 1), gemv_block_threads>>>(
                       w, s, x, y, 2560, 6144, 1, nullptr, nullptr, 2560, 0, nullptr, nullptr, nullptr, 0, 0);
               }),
               (double)bytes);
    }
    // GDN qkv+z pair: 10240 + 6144 rows of k 2560 -> grid 512x1
    {
        __half *s0 = nullptr, *s1 = nullptr;
        size_t b0 = 0, b1 = 0;
        int8_t *w0 = static_cast<int8_t *>(weights(10240, 2560, &s0, &b0));
        int8_t *w1 = static_cast<int8_t *>(weights(6144, 2560, &s1, &b1));
        __nv_bfloat16 *x = static_cast<__nv_bfloat16 *>(alloc_bytes(2560 * 2, 0x3f));
        __nv_bfloat16 *y0 = static_cast<__nv_bfloat16 *>(alloc_bytes(10240 * 2, 0));
        __nv_bfloat16 *y1 = static_cast<__nv_bfloat16 *>(alloc_bytes(6144 * 2, 0));
        const int blocks_first = (10240 + gemv_rows_per_block - 1) / gemv_rows_per_block;
        const int blocks_second = (6144 + gemv_rows_per_block - 1) / gemv_rows_per_block;
        report("q8/gdn_qkv_z_pair", "ours",
               bench_us([&]() {
                   gemv_q8_pair_rows_f16<<<dim3(blocks_first + blocks_second, 1, 1), gemv_block_threads>>>(
                       w0, s0, y0, w1, s1, y1, x, 10240, 6144, 2560, blocks_first);
               }),
               (double)(b0 + b1));
    }
    // QSA q/k/v qsplit: 12288 rows of k 2560, head_dim 256 -> grid 384x1
    {
        __half *s = nullptr;
        size_t bytes = 0;
        int8_t *w = static_cast<int8_t *>(weights(12288, 2560, &s, &bytes));
        float *x = static_cast<float *>(alloc_bytes(2560 * 4, 0x3f));
        float *yq = static_cast<float *>(alloc_bytes(12288 * 4, 0));
        float *yg = static_cast<float *>(alloc_bytes(12288 * 4, 0));
        unsigned grid = (12288 + gemv_rows_per_block - 1) / gemv_rows_per_block;
        report("q8/qsa_qsplit", "ours",
               bench_us([&]() {
                   gemv_q8_qsplit_f32x_f16<<<dim3(grid, 1, 1), gemv_block_threads>>>(w, s, x, yq, yg, 12288, 2560,
                                                                                      256);
               }),
               (double)bytes);
    }
    // shared expert gate/up pair: 640 rows of k 2560 with silu -> grid 40x1
    {
        __half *s0 = nullptr, *s1 = nullptr;
        size_t b0 = 0, b1 = 0;
        int8_t *w0 = static_cast<int8_t *>(weights(640, 2560, &s0, &b0));
        int8_t *w1 = static_cast<int8_t *>(weights(640, 2560, &s1, &b1));
        float *x = static_cast<float *>(alloc_bytes(2560 * 4, 0x3f));
        float *act = static_cast<float *>(alloc_bytes(640 * 4, 0));
        // grid rows: 16 output rows a block (40 blocks for 640)
        unsigned grid = (640 + 16 - 1) / 16;
        report("q8/shared_gate_up", "ours",
               bench_us([&]() {
                   gemv_q8_pair_f32x_silu_f16<<<dim3(grid, 1, 1), gemv_block_threads>>>(w0, s0, w1, s1, act, x, 640,
                                                                                        2560);
               }),
               (double)(b0 + b1));
    }
    // GDN alpha/beta gates: 96 rows x 2560 bf16 -> grid 12x1 block 64
    {
        __nv_bfloat16 *wg = static_cast<__nv_bfloat16 *>(alloc_bytes((size_t)96 * 2560 * 2, 0x3f));
        __nv_bfloat16 *xg = static_cast<__nv_bfloat16 *>(alloc_bytes(2560 * 2, 0x3f));
        __nv_bfloat16 *yg = static_cast<__nv_bfloat16 *>(alloc_bytes(96 * 2, 0));
        report("bf16/gdn_gates", "ours",
               bench_us([&]() {
                   gemv_bf16_rows_split<<<dim3(12, 1, 1), 64>>>(wg, xg, yg, 96, 2560, 1, nullptr, nullptr, 96);
               }),
               (double)(96 * 2560 * 2));
    }
    CK(cudaDeviceSynchronize());
    return 0;
}
