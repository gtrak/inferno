// W21-KERNBENCH, OUR side: GDN decode block = prologue (conv + prepare + gates) + gdn_decode_reg_state.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "common.cuh"

#include "core/src/kernels/gdn.cu"

int main() {
    constexpr int heads = 48, key_heads = 16, head = 128;
    constexpr int key_dim = key_heads * head;      // 2048
    constexpr int value_dim = heads * head;        // 6144
    constexpr int conv_dim = 2 * key_heads * head + heads * head;   // 10240
    float *query = static_cast<float *>(alloc_bytes((size_t)key_dim * 4, 0x3f));
    float *key = static_cast<float *>(alloc_bytes((size_t)key_dim * 4, 0x3f));
    float *value = static_cast<float *>(alloc_bytes((size_t)value_dim * 4, 0x3f));
    float *beta = static_cast<float *>(alloc_bytes((size_t)heads * 4, 0x3f));
    float *decay = static_cast<float *>(alloc_bytes((size_t)heads * 4, 0x3f));
    float *state = static_cast<float *>(alloc_bytes((size_t)heads * head * head * 4, 0x3f));
    __nv_bfloat16 *gate = static_cast<__nv_bfloat16 *>(alloc_bytes((size_t)value_dim * 2, 0x3f));
    float *norm_weight = static_cast<float *>(alloc_bytes((size_t)head * 4, 0x3f));
    __nv_bfloat16 *out = static_cast<__nv_bfloat16 *>(alloc_bytes((size_t)value_dim * 2, 0));
    (void)conv_dim;

    const int shared = (2 * head + head + 32) * 4;
    CK(cudaFuncSetAttribute(gdn_decode_reg_state, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    const double empty = bench_us([]() { kernbench_empty_kernel<<<1, 32>>>(); });
    std::printf("# W21-KERNBENCH ours gdn decode_reg_state (empty kernel bracket %.2f us)\n", empty, 0);

    const size_t state_bytes = (size_t)heads * head * head * 4;   // the state the kernel reads and writes
    report("gdn/reg_state", "ours",
           bench_us([&]() {
               gdn_decode_reg_state<<<dim3(heads, 1, 1), head, shared>>>(
                   query, key, value, beta, decay, state, gate, norm_weight, out, key_heads, head, head, 1.0e-6f, 2);
           }),
           (double)state_bytes);
    CK(cudaDeviceSynchronize());
    float hs = 0; __nv_bfloat16 ho = __float2bfloat16(0.0f);
    CK(cudaMemcpy(&hs, state, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&ho, out, 2, cudaMemcpyDeviceToHost));
    std::printf("checksum outf=%.6f statef=%.6f\n", __bfloat162float(ho), hs);
    return 0;
}
