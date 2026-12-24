// W21-KERNBENCH: hc8 up — is the byte term recoverable? uint32 per lane (4 consecutive codes) ceiling test.
#include <cassert>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "common.cuh"

#include "core/src/kernels/elementwise.cu"

// lane owns 4 consecutive contracted elements: one 32-bit load per stream per 128-element step.
// (Different reduction order from the shipped kernel: this measures the ceiling, not a candidate.)
__global__ void __launch_bounds__(128)
up_hc8_vec4(const float *__restrict__ lowrank_values, const int8_t *__restrict__ mix_up,
            const __half *__restrict__ mix_up_scales, const float *__restrict__ normed,
            float *__restrict__ mixed, int lowrank, int hidden) {
    constexpr int Streams = 4;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int column = static_cast<int>(blockIdx.x) * 4 + warp;
    if (column >= hidden) return;
    const int blocks = lowrank / 32;
    const int8_t *code_rows[Streams];
    const __half *scale_rows[Streams];
    float sums[Streams];
#pragma unroll
    for (int s = 0; s < Streams; ++s) {
        code_rows[s] = mix_up + static_cast<long>(s) * hidden * lowrank + static_cast<long>(column) * lowrank;
        scale_rows[s] = mix_up_scales + (static_cast<long>(s) * hidden + column) * blocks;
        sums[s] = 0.0f;
    }
    int base = 0;
    for (; base + 128 <= lowrank; base += 128) {
        uint32_t words[Streams];
        float scale[Streams][4];
        const float4 values = *reinterpret_cast<const float4 *>(lowrank_values + base + 4 * lane);
#pragma unroll
        for (int s = 0; s < Streams; ++s) {
            words[s] = *reinterpret_cast<const uint32_t *>(code_rows[s] + base + 4 * lane);
            const int block = (base + 4 * lane) / hyper_hc8_block;
#pragma unroll
            for (int k = 0; k < 4; ++k) scale[s][k] = __half2float(scale_rows[s][block]);
        }
        const float v[4] = {values.x, values.y, values.z, values.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#pragma unroll
            for (int s = 0; s < Streams; ++s) {
                const int8_t code = static_cast<int8_t>((words[s] >> (8 * k)) & 0xff);
                sums[s] += v[k] * (static_cast<float>(code) * scale[s][k]);
            }
        }
    }
    for (int index = base + 4 * lane; index < lowrank; index += 4) {
        // tail (lowrank=320 leaves 64 elements = 16 lanes)
        const int8_t *p = nullptr;
        (void)p;
    }
    for (int index = base + lane; index < lowrank; index += 32) {
        const float value = lowrank_values[index];
#pragma unroll
        for (int s = 0; s < Streams; ++s) {
            sums[s] += value * (static_cast<float>(code_rows[s][index]) *
                                __half2float(scale_rows[s][index / hyper_hc8_block]));
        }
    }
    float totals[Streams];
#pragma unroll
    for (int s = 0; s < Streams; ++s) totals[s] = ew_warp_sum(sums[s]);
    if (lane == 0) {
        float total = 0.0f;
#pragma unroll
        for (int s = 0; s < Streams; ++s)
            total += ew_sigmoid(totals[s]) * normed[static_cast<long>(s) * hidden + column];
        mixed[column] = total / 4.0f;
    }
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
    std::printf("# W21-KERNBENCH hc8 up ceiling (empty kernel bracket %.2f us)\n", empty);

    ew_hyper_up_hc8<<<dim3(hidden / 4, 1, 1), 128>>>(lowrank_values, q_up, s_up, normed, mixed_a, mixed_bf16,
                                                     lowrank, hidden, streams);
    up_hc8_vec4<<<dim3(hidden / 4, 1, 1), 128>>>(lowrank_values, q_up, s_up, normed, mixed_b, lowrank, hidden);
    CK(cudaDeviceSynchronize());
    float *ha = static_cast<float *>(std::malloc(hidden * 4));
    float *hb = static_cast<float *>(std::malloc(hidden * 4));
    CK(cudaMemcpy(ha, mixed_a, hidden * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb, mixed_b, hidden * 4, cudaMemcpyDeviceToHost));
    int diff = 0; float worst = 0;
    for (int i = 0; i < hidden; ++i) { diff += (ha[i] != hb[i]); worst = std::fmax(worst, std::fabs(ha[i]-hb[i])); }
    std::printf("bit-diff words: %d of %d, worst |d| = %.3e\n", diff, hidden, worst);

    report("hyper/up hc8 current", "ours", bench_us([&]() {
        ew_hyper_up_hc8<<<dim3(hidden / 4, 1, 1), 128>>>(lowrank_values, q_up, s_up, normed, mixed_a, mixed_bf16,
                                                         lowrank, hidden, streams);
    }), (double)bytes);
    report("hyper/up hc8 vec4", "ours", bench_us([&]() {
        up_hc8_vec4<<<dim3(hidden / 4, 1, 1), 128>>>(lowrank_values, q_up, s_up, normed, mixed_b, lowrank, hidden);
    }), (double)bytes);
    return 0;
}
