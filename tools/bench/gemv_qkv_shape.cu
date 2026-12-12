// The GDN `in_proj_qkv` shape alone: `k = 2,560`, `n = 10,240`, 16,384 token rows.
//
// The question this file exists to answer is one counter, not a rate: how many
// bytes does `gemv_q8_rows_mma_staged` read from DRAM for this shape? The family
// arm prices the launch at 535.4 ms for 12.44 TFLOP over nine layers, and that
// time is consistent with two worlds 4x apart in what to build next - a 219 GB
// per-chunk DRAM sweep (489 ms floor) or an L2-resident 612 MB with a 229 ms
// compute floor. `dram__bytes_read.sum` separates them; nothing else does.
//
// A standalone driver rather than the engine because the count is one launch and
// the engine's is a 60 s checkpoint load to reach it:
//
//   nvcc -arch=sm_120a -gencode arch=compute_120a,code=sm_120a \
//        -D__CUDA_ARCH_SPECIFIC__=1 -O3 -o gemv_qkv_shape gemv_qkv_shape.cu
//   tools/gpu-lock.sh ./gemv_qkv_shape 20
//
// The `-D__CUDA_ARCH_SPECIFIC__` is not decoration: `gemv.cu` refuses to compile
// without it, and a full `-o` executable does not get it from `-arch=sm_120a` the
// way the cubin builds do.
//
// **`ncu` cannot be used on this box**: `ERR_NVGPUCTRPERM`, the user has no
// permission for GPU performance counters, so `dram__bytes_read` is not
// available without an operator-side driver setting. The timing is the
// discriminator instead, and it is a sharp one: this shape's *whole* operand
// traffic at one block per 64x64 output tile is 15.1 GB, which is **33.7 ms at
// 448 GB/s**. A launch that measures **under** that cannot be reading it from
// DRAM, and this one measures 25.9 ms.
//
// The buffers are zero-filled: a byte count does not care what the bytes are.

#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "/home/gary/dev/inferno/core/src/kernels/gemv.cu"

namespace {

constexpr int kTokens = 16384;
constexpr int kK = 2560;
constexpr int kN = 10240;
// `q8_mma_*` are `gemv.cu`'s own, read back so a drift is a compile error.
constexpr int kTileRows = q8_mma_rows;
constexpr int kTileTokens = q8_mma_tokens;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "qkv: line %d %s: %s\n", line, what,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}

#define CHECK(call) check((call), #call, __LINE__)

int8_t *g_w = nullptr;
float *g_w_scale = nullptr;
int8_t *g_plane = nullptr;
float *g_plane_scale = nullptr;
__nv_bfloat16 *g_y = nullptr;

void launch() {
    gemv_q8_rows_mma_staged<<<dim3(kN / kTileRows, kTokens / kTileTokens, 1),
                              q8_mma_threads>>>(
        g_w, g_w_scale, g_plane, g_plane_scale, g_y, kN, kK, kTokens,
        nullptr, nullptr, 0);
}

}  // namespace

int main(int argc, char **argv) {
    const int iterations = argc > 1 ? std::atoi(argv[1]) : 20;

    // One f32 scale per 32-element block, per row: `int8_mma.launchQuantizeRows`'s
    // layout, which is what the kernel indexes.
    const size_t w_scale_words = static_cast<size_t>(kN) * (kK / q8_block_elems);
    const size_t plane_scale_words =
        static_cast<size_t>(kTokens) * (kK / q8_block_elems);
    CHECK(cudaMalloc(&g_w, static_cast<size_t>(kN) * kK));
    CHECK(cudaMalloc(&g_w_scale, w_scale_words * sizeof(float)));
    CHECK(cudaMalloc(&g_plane, static_cast<size_t>(kTokens) * kK));
    CHECK(cudaMalloc(&g_plane_scale, plane_scale_words * sizeof(float)));
    CHECK(cudaMalloc(&g_y, static_cast<size_t>(kTokens) * kN * sizeof(__nv_bfloat16)));
    CHECK(cudaMemset(g_w, 1, static_cast<size_t>(kN) * kK));
    CHECK(cudaMemset(g_plane, 1, static_cast<size_t>(kTokens) * kK));
    CHECK(cudaMemset(g_w_scale, 0, w_scale_words * sizeof(float)));
    CHECK(cudaMemset(g_plane_scale, 0, plane_scale_words * sizeof(float)));

    const double bytes_per_launch =
        static_cast<double>(kN) * kK + static_cast<double>(kTokens) * kK * 2.0;
    std::printf("shape: k %d, n %d, tokens %d; grid %d x %d, %d threads\n", kK, kN,
                kTokens, kN / kTileRows, kTokens / kTileTokens, q8_mma_threads);
    std::printf("compulsory traffic (weights int8 + plane int8 + out bf16): %.1f MB\n",
                bytes_per_launch / 1e6);

    launch();
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) {
        launch();
    }
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    ms /= static_cast<float>(iterations);
    CHECK(cudaGetLastError());

    // 4,096 blocks x 2,560 MAC x 64 rows... one launch is n x k x tokens MAC.
    const double flops = 2.0 * static_cast<double>(kN) * kK * kTokens;
    std::printf("qkv launch: %.3f ms, %.2f TFLOP/s (%.1f % of 54.33 TF m8n8k16)\n",
                ms, flops / (ms * 1e9), 100.0 * (flops / (ms * 1e9)) / 54.33);
    return 0;
}
