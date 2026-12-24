// W21-KERNBENCH, OUR side: attn_decode_row at the audited grid (24 heads, kv 2, head_dim 256, 2049 selected cells).
#include <cassert>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "common.cuh"

#include "core/src/kernels/attention.cu"

int main() {
    constexpr int heads = 24, kv_heads = 2, head_dim = 256, count = 2049;
    __nv_bfloat16 *queries = static_cast<__nv_bfloat16 *>(alloc_bytes((size_t)heads * head_dim * 2, 0x3f));
    __nv_bfloat16 *gathered_k = static_cast<__nv_bfloat16 *>(alloc_bytes((size_t)count * kv_heads * head_dim * 2, 0x3f));
    __nv_bfloat16 *gathered_v = static_cast<__nv_bfloat16 *>(alloc_bytes((size_t)count * kv_heads * head_dim * 2, 0x3f));
    int *gather_index = static_cast<int *>(alloc_bytes((size_t)count * sizeof(int), 0));
    int *positions = static_cast<int *>(alloc_bytes(sizeof(int), 0));
    int host_index[count];
    for (int i = 0; i < count; ++i) host_index[i] = i;
    CK(cudaMemcpy(gather_index, host_index, (size_t)count * sizeof(int), cudaMemcpyHostToDevice));
    int query_position = 3800;
    CK(cudaMemcpy(positions, &query_position, sizeof(int), cudaMemcpyHostToDevice));
    __nv_bfloat16 *out = static_cast<__nv_bfloat16 *>(alloc_bytes((size_t)heads * head_dim * 2, 0));
    int *violations = static_cast<int *>(alloc_bytes(sizeof(int), 0));

    const size_t bytes = (size_t)count * kv_heads * head_dim * 2 * 2 + (size_t)heads * head_dim * 2;
    const double empty = bench_us([]() { kernbench_empty_kernel<<<1, 32>>>(); });
    std::printf("# W21-KERNBENCH ours attn_decode_row (empty kernel bracket %.2f us) grid=%d block=%d\n", empty, heads,
                decode_warps * 32);

    report("attn/decode_row", "ours",
           bench_us([&]() {
               attn_decode_row<<<dim3(heads, 1, 1), decode_warps * 32>>>(queries, gathered_k, gathered_v, gather_index,
                                                                        positions, out, heads, kv_heads, count, 0.125f,
                                                                        violations);
           }),
           (double)bytes);
    CK(cudaDeviceSynchronize());
    __nv_bfloat16 ho = __float2bfloat16(0.0f);
    CK(cudaMemcpy(&ho, out, 2, cudaMemcpyDeviceToHost));
    std::printf("checksum out=%.6f\n", __bfloat162float(ho));
    return 0;
}
