// W21-KERNBENCH: standalone experiment on `ew_hyper_up_hc8` — the current body versus a batched-load
// body with the SAME lane->index mapping and the SAME ascending accumulation order (bit-identical).
#include <cassert>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "common.cuh"

#include "core/src/kernels/elementwise.cu"

// The current kernel's mapping, four blocks a step so the loads are independent.
template <int Streams>
__device__ __forceinline__ void up_column_hc8_batched(
    const float *__restrict__ lowrank_values, const int8_t *__restrict__ mix_up,
    const __half *__restrict__ mix_up_scales, const float *__restrict__ normed,
    float *__restrict__ mixed, int lowrank, int hidden) {
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const int warps = static_cast<int>(blockDim.x) / ew_warp;
    const int column = static_cast<int>(blockIdx.x) * warps + warp;
    if (column >= hidden) return;
    const int blocks = lowrank / hyper_hc8_block;
    const int8_t *code_rows[Streams];
    const __half *scale_rows[Streams];
    float sums[Streams];
#pragma unroll
    for (int s = 0; s < Streams; ++s) {
        code_rows[s] = mix_up + static_cast<long>(s) * hidden * lowrank +
                       static_cast<long>(column) * lowrank;
        scale_rows[s] = mix_up_scales + (static_cast<long>(s) * hidden + column) * blocks;
        sums[s] = 0.0f;
    }
    int base = 0;
    for (; base + 4 * ew_warp <= lowrank; base += 4 * ew_warp) {
        int8_t code[Streams][4];
        float scale[Streams][4];
        const float values[4] = {lowrank_values[base + lane], lowrank_values[base + ew_warp + lane],
                                 lowrank_values[base + 2 * ew_warp + lane],
                                 lowrank_values[base + 3 * ew_warp + lane]};
#pragma unroll
        for (int s = 0; s < Streams; ++s) {
            const int block = base / hyper_hc8_block;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                code[s][k] = code_rows[s][base + k * ew_warp + lane];
                scale[s][k] = __half2float(scale_rows[s][block + k]);
            }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#pragma unroll
            for (int s = 0; s < Streams; ++s) {
                sums[s] += values[k] * (static_cast<float>(code[s][k]) * scale[s][k]);
            }
        }
    }
    for (; base + ew_warp <= lowrank; base += ew_warp) {
        const int index = base + lane;
        const float value = lowrank_values[index];
        const int block = base / hyper_hc8_block;
#pragma unroll
        for (int s = 0; s < Streams; ++s) {
            sums[s] += value * (static_cast<float>(code_rows[s][index]) *
                                __half2float(scale_rows[s][block]));
        }
    }
    float totals[Streams];
#pragma unroll
    for (int s = 0; s < Streams; ++s) totals[s] = ew_warp_sum(sums[s]);
    if (lane == 0) {
        float total = 0.0f;
#pragma unroll
        for (int s = 0; s < Streams; ++s) {
            total += ew_sigmoid(totals[s]) * normed[static_cast<long>(s) * hidden + column];
        }
        mixed[column] = total / static_cast<float>(Streams);
    }
}

__global__ void __launch_bounds__(128)
up_hc8_batched(const float *__restrict__ lowrank_values, const int8_t *__restrict__ mix_up,
               const __half *__restrict__ mix_up_scales, const float *__restrict__ normed,
               float *__restrict__ mixed, int lowrank, int hidden) {
    up_column_hc8_batched<4>(lowrank_values, mix_up, mix_up_scales, normed, mixed, lowrank, hidden);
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
    std::printf("# W21-KERNBENCH hc8 up experiment (empty kernel bracket %.2f us)\n", empty);

    // bit-identity: run both once and compare the whole mixed row
    ew_hyper_up_hc8<<<dim3(hidden / 4, 1, 1), 128>>>(lowrank_values, q_up, s_up, normed, mixed_a, mixed_bf16,
                                                     lowrank, hidden, streams);
    up_hc8_batched<<<dim3(hidden / 4, 1, 1), 128>>>(lowrank_values, q_up, s_up, normed, mixed_b, lowrank, hidden);
    CK(cudaDeviceSynchronize());
    float *ha = static_cast<float *>(std::malloc(hidden * 4));
    float *hb = static_cast<float *>(std::malloc(hidden * 4));
    CK(cudaMemcpy(ha, mixed_a, hidden * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb, mixed_b, hidden * 4, cudaMemcpyDeviceToHost));
    int diff = 0;
    for (int i = 0; i < hidden; ++i) diff += (ha[i] != hb[i]);
    std::printf("bit-diff words: %d of %d (mixed[0] %.8f vs %.8f)\n", diff, hidden, ha[0], hb[0]);

    report("hyper/up hc8 current", "ours", bench_us([&]() {
        ew_hyper_up_hc8<<<dim3(hidden / 4, 1, 1), 128>>>(lowrank_values, q_up, s_up, normed, mixed_a, mixed_bf16,
                                                         lowrank, hidden, streams);
    }), (double)bytes);
    report("hyper/up hc8 batched", "ours", bench_us([&]() {
        up_hc8_batched<<<dim3(hidden / 4, 1, 1), 128>>>(lowrank_values, q_up, s_up, normed, mixed_b, lowrank, hidden);
    }), (double)bytes);
    return 0;
}
