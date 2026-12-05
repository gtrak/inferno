// I-122 offline probe: the *instruction* rate of the three MMA classes on this
// card, with no operand traffic in the loop. Not part of the build - build and
// run it directly:
//
//   nvcc -gencode arch=compute_120a,code=sm_120a -O3 -o mma_peak tools/mma-peak-probe.cu
//   CUDA_VISIBLE_DEVICES=0 ./mma_peak 2048 1024 256
//
// The numbers it produced are recorded in `.agents/design/mma-sm120-nvfp4.md` §6.
// `-gencode arch=compute_120a,code=sm_120a` is required: plain `-arch=sm_120a`
// on a *hosted* program here still emitted compute_120 and ptxas rejected every
// block-scaled instruction with "not supported on .target 'sm_120'".
//
// Hardware probe (I-122): instruction throughput of the three block-scaled /
// mixed-width MMA classes available on sm_120a, issued from registers in a
// dependency-free loop so the number is the tensor-core rate and not a memory
// artefact.
//
//   fp8_e4m3   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32      (QMMA.16832)
//   mixed      ...kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32
//                 .row.col.f32.e4m3.e2m1.f32.ue8m0                        (QMMA.SF.16832)
//   nvfp4      ...kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64
//                 .row.col.f32.e2m1.e2m1.f32.ue4m3                        (OMMA.SF.16864)
//
// Usage: ./mma_peak [iterations] [blocks] [threads]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cuda_runtime.h>

#define CHAINS 8

__device__ __forceinline__ void mma_fp8(float *d, const uint32_t *a, const uint32_t *b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_mixed(float *d, const uint32_t *a, const uint32_t *b, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col"
        ".f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%11, 0}, {%12}, {%13, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sfa), "h"((uint16_t)0), "r"(sfb), "h"((uint16_t)0));
}

__device__ __forceinline__ void mma_nvfp4(float *d, const uint32_t *a, const uint32_t *b, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X"
        ".f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%11, 0}, {%12}, {%13, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(sfa), "h"((uint16_t)0), "r"(sfb), "h"((uint16_t)0));
}

template <int KIND>
__global__ void __launch_bounds__(512) mma_loop(float *out, const uint32_t *in, int iterations) {
    uint32_t a[4] = {in[0], in[1], in[2], in[3]};
    uint32_t b[2] = {in[4], in[5]};
    const uint32_t sfa = in[6] & 0x7f7f7f7f;
    const uint32_t sfb = in[7] & 0x7f7f7f7f;
    float d[CHAINS][4];
    for (int c = 0; c < CHAINS; ++c)
        for (int i = 0; i < 4; ++i) d[c][i] = 0.0f;

    for (int it = 0; it < iterations; ++it) {
        #pragma unroll
        for (int c = 0; c < CHAINS; ++c) {
            if (KIND == 0) mma_fp8(d[c], a, b);
            else if (KIND == 1) mma_mixed(d[c], a, b, sfa, sfb);
            else mma_nvfp4(d[c], a, b, sfa, sfb);
        }
    }
    float sum = 0.0f;
    for (int c = 0; c < CHAINS; ++c) sum += d[c][0] + d[c][1] + d[c][2] + d[c][3];
    if (sum == 12345.0f) out[threadIdx.x] = sum;
}

static float run(int kind, int iterations, int blocks, int threads, int reps, double *tflops) {
    const uint32_t host_in[8] = {0x3c3c3c3cu, 0x3c3c3c3cu, 0x3c3c3c3cu, 0x3c3c3c3cu,
                                 0x22222222u, 0x22222222u, 0x7e7e7e7eu, 0x7e7e7e7eu};
    uint32_t *in = nullptr;
    float *out = nullptr;
    cudaMalloc(&in, sizeof(host_in));
    cudaMemcpy(in, host_in, sizeof(host_in), cudaMemcpyHostToDevice);
    cudaMalloc(&out, threads * sizeof(float));

    const int macs_per_warp_instruction = (kind == 2) ? 16 * 8 * 64 : 16 * 8 * 32;
    const double flops = 2.0 * macs_per_warp_instruction * (double)CHAINS * (double)iterations *
                         (double)blocks * (double)(threads / 32);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    void (*kernel)(float *, const uint32_t *, int) =
        (kind == 0) ? mma_loop<0> : (kind == 1) ? mma_loop<1> : mma_loop<2>;
    kernel<<<blocks, threads>>>(out, in, iterations);  // warm-up
    cudaDeviceSynchronize();
    float best = 1e30f;
    for (int r = 0; r < reps; ++r) {
        cudaEventRecord(start);
        kernel<<<blocks, threads>>>(out, in, iterations);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        if (ms < best) best = ms;
    }
    *tflops = flops / (best * 1e-3) / 1e12;
    cudaFree(in);
    cudaFree(out);
    return best;
}

int main(int argc, char **argv) {
    const int iterations = (argc > 1) ? atoi(argv[1]) : 2048;
    const int blocks = (argc > 2) ? atoi(argv[2]) : 1024;
    const int threads = (argc > 3) ? atoi(argv[3]) : 256;
    const int reps = 12;

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("device: %s sm_%d.%d SMs=%d  blocks=%d threads=%d iterations=%d\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, blocks, threads, iterations);

    const char *names[3] = {"fp8 e4m3xe4m3 m16n8k32      ", "mixed e4m3xe2m1 m16n8k32 SF ", "nvfp4 e2m1xe2m1 m16n8k64 SF "};
    for (int kind = 0; kind < 3; ++kind) {
        double tflops = 0.0;
        const float ms = run(kind, iterations, blocks, threads, reps, &tflops);
        printf("%s  %.3f ms  %8.2f TFLOP/s\n", names[kind], ms, tflops);
    }
    return 0;
}
