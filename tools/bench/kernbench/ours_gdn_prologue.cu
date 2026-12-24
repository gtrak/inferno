// W21-KERNBENCH, OUR side: model_gdn_decode_prologue (conv + prepare + beta/decay gates), grid 81x1 block 128x1.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "common.cuh"

#include "core/src/model/glue.cu"

int main() {
    constexpr int k_heads = 16, v_heads = 48, head = 128;
    constexpr int conv_dim = 2 * k_heads * head + v_heads * head;   // 10240
    constexpr int key_dim = k_heads * head;
    constexpr int value_dim = v_heads * head;
    __nv_bfloat16 *conv_in = static_cast<__nv_bfloat16 *>(alloc_bytes((size_t)conv_dim * 2, 0x3f));
    float *conv_weight = static_cast<float *>(alloc_bytes((size_t)conv_dim * 4 * 4, 0x3f));
    float *conv_state = static_cast<float *>(alloc_bytes((size_t)conv_dim * 3 * 4, 0x3f));
    __nv_bfloat16 *conv_out = static_cast<__nv_bfloat16 *>(alloc_bytes((size_t)conv_dim * 2, 0));
    float *query = static_cast<float *>(alloc_bytes((size_t)key_dim * 4, 0));
    float *key = static_cast<float *>(alloc_bytes((size_t)key_dim * 4, 0));
    float *value = static_cast<float *>(alloc_bytes((size_t)value_dim * 4, 0));
    __nv_bfloat16 *gate_a = static_cast<__nv_bfloat16 *>(alloc_bytes((size_t)v_heads * 2, 0x3f));
    __nv_bfloat16 *gate_b = static_cast<__nv_bfloat16 *>(alloc_bytes((size_t)v_heads * 2, 0x3f));
    float *a_log = static_cast<float *>(alloc_bytes((size_t)v_heads * 4, 0x3f));
    float *dt_bias = static_cast<float *>(alloc_bytes((size_t)v_heads * 4, 0x3f));
    float *beta = static_cast<float *>(alloc_bytes((size_t)v_heads * 4, 0));
    float *decay = static_cast<float *>(alloc_bytes((size_t)v_heads * 4, 0));

    const unsigned rows = 2 * k_heads + v_heads;   // 80 blocks + 1 gate block
    const size_t bytes = (size_t)conv_dim * 2 + (size_t)conv_dim * 4 * 4 + (size_t)conv_dim * 3 * 4;

    const double empty = bench_us([]() { kernbench_empty_kernel<<<1, 32>>>(); });
    std::printf("# W21-KERNBENCH ours gdn decode prologue (empty kernel bracket %.2f us) grid=%u block=%d shared=%zu\n",
                empty, rows + 1, prepare_threads_per_row, (size_t)0);

    report("gdn/prologue", "ours",
           bench_us([&]() {
               model_gdn_decode_prologue<<<dim3(rows + 1, 1, 1), prepare_threads_per_row>>>(
                   conv_in, conv_weight, conv_state, conv_out, query, key, value, gate_a, gate_b, a_log, dt_bias,
                   beta, decay, k_heads, v_heads, head, head, 1.0f, 1.0e-6f);
           }),
           (double)bytes);
    CK(cudaDeviceSynchronize());
    float host[3] = {0, 0, 0};
    CK(cudaMemcpy(&host[0], query, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&host[1], beta, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&host[2], decay, 4, cudaMemcpyDeviceToHost));
    std::printf("checksum q=%.6f beta=%.6f decay=%.6f\n", host[0], host[1], host[2]);
    return 0;
}
