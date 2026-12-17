// The **read-only** HBM ceiling of one card, which is the number a
// weight-streaming decode GEMV is actually bounded by.
//
// Why it is not `d2d_hbm_gib_s`: that probe (`THEORY.md` §1, 397.5 GiB/s =
// 427 GB/s) is a **device-local copy** — 1 GiB read plus 1 GiB written at the
// same time. A decode GEMV reads a weight and writes a few hundred floats, so
// the copy figure charges it for a write stream it does not have, and a kernel
// that "exceeds the roofline" (measured: `in_proj_qkv` at 451 GB/s) is not a
// measurement error — it is a kernel bounded by a ceiling the copy probe
// understated.
//
// Measured on 2026-12-17 (whole-box lock, 36 SMs, 20 passes over 2 GiB, median
// of 3 runs, 1,728 blocks of 256 threads = 48 blocks/SM): **474.2 GB/s**. That
// is what bounds the dense-Q8 decode family (`.agents/tasks/k2-dense-q8-gemv-
// 2026-12-17.md`): 3.27 GB of weight bytes a token over 474.2 GB/s is 6.90 ms,
// and the family measures 8.00 ms in isolation.
//
//   nvcc -arch=sm_120a -O3 -o hbm_read_ceiling hbm_read_ceiling.cu
//   tools/gpu-lock.sh ./hbm_read_ceiling

#include <cstdio>
#include <cstdint>

#include <cuda_runtime.h>

__global__ void read_only(const uint4 *__restrict__ src, size_t units,
                          uint32_t *__restrict__ out) {
    uint32_t acc = 0;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < units; i += stride) {
        const uint4 v = src[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    // One store, and only from the (impossible) lane whose reduction is this
    // value, so the kernel is a pure read stream and the write cannot be
    // optimised away.
    if (acc == 0xdeadbeefu) {
        out[0] = acc;
    }
}

int main() {
    const size_t bytes = 2ull * 1024 * 1024 * 1024;
    const size_t units = bytes / 16;
    uint4 *src = nullptr;
    uint32_t *out = nullptr;
    cudaMalloc(&src, bytes);
    cudaMalloc(&out, 4);
    cudaMemset(src, 1, bytes);
    cudaDeviceSynchronize();

    int blocks_per_sm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, read_only, 256, 0);
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    const int grid = blocks_per_sm * sms * 8;
    std::printf("sms %d, blocks/SM %d, grid %d\n", sms, blocks_per_sm, grid);

    cudaEvent_t start{}, stop{};
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    for (int warm = 0; warm < 3; ++warm) {
        read_only<<<grid, 256>>>(src, units, out);
    }
    cudaDeviceSynchronize();

    const int passes = 20;
    cudaEventRecord(start);
    for (int pass = 0; pass < passes; ++pass) {
        read_only<<<grid, 256>>>(src, units, out);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    const double per_pass_ms = ms / passes;
    std::printf("read-only 2 GiB: %.3f ms per pass -> %.1f GB/s\n", per_pass_ms,
                (bytes / 1e9) / (per_pass_ms * 1e-3));
    return 0;
}
