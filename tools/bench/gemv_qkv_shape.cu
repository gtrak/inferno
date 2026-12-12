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
#include <cstdint>
#include <cstring>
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

bool g_wide = false;
// Token rows the launch runs over: the engine walks a 16,384-token chunk in
// 4,096-token slices, so the slice size is a variable this bench can hold fixed
// or move, which is what tells a slice effect from an interference effect.
int g_tokens = kTokens;

void launch() {
    if (g_wide) {
        gemv_q8_rows_mma32_staged<<<dim3(kN / kTileRows, g_tokens / kTileTokens, 1),
                                    q8_mma_threads>>>(
            g_w, g_w_scale, g_plane, g_plane_scale, g_y, kN, kK, g_tokens,
            nullptr, nullptr, 0);
        return;
    }
    gemv_q8_rows_mma_staged<<<dim3(kN / kTileRows, g_tokens / kTileTokens, 1),
                              q8_mma_threads>>>(
        g_w, g_w_scale, g_plane, g_plane_scale, g_y, kN, kK, g_tokens,
        nullptr, nullptr, 0);
}

}  // namespace

int main(int argc, char **argv) {
    int iterations = 20;
    const char *dump = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mma32") == 0) {
            g_wide = true;
        } else if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            g_tokens = std::atoi(argv[++i]);
            if (g_tokens <= 0 or g_tokens > kTokens) {
                std::fprintf(stderr, "qkv: --tokens must be 1..%d\n", kTokens);
                return 1;
            }
        } else if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            dump = argv[++i];
        } else {
            iterations = std::atoi(argv[i]);
        }
    }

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
    // Non-zero scales and non-uniform codes: an all-zero plane makes the byte
    // comparison vacuous, because every product would be zero whatever the tile.
    // The same generator in both binaries means "identical inputs" is a fact.
    std::vector<float> w_scale_host(w_scale_words);
    std::vector<float> plane_scale_host(plane_scale_words);
    uint32_t seed = 0x9e3779b9u;
    auto next = [&seed]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return static_cast<float>(seed >> 8) * (1.0f / 16777216.0f) - 0.5f;
    };
    for (auto &value : w_scale_host) {
        value = 0.01f + 0.001f * next();
    }
    for (auto &value : plane_scale_host) {
        value = 0.02f + 0.001f * next();
    }
    CHECK(cudaMemcpy(g_w_scale, w_scale_host.data(),
                     w_scale_words * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_plane_scale, plane_scale_host.data(),
                     plane_scale_words * sizeof(float), cudaMemcpyHostToDevice));
    {
        std::vector<int8_t> w_host(static_cast<size_t>(kN) * kK);
        std::vector<int8_t> plane_host(static_cast<size_t>(kTokens) * kK);
        for (auto &value : w_host) {
            value = static_cast<int8_t>(static_cast<int>(next() * 200.0f));
        }
        for (auto &value : plane_host) {
            value = static_cast<int8_t>(static_cast<int>(next() * 200.0f));
        }
        CHECK(cudaMemcpy(g_w, w_host.data(), w_host.size(), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(g_plane, plane_host.data(), plane_host.size(),
                         cudaMemcpyHostToDevice));
    }

    const double bytes_per_launch =
        static_cast<double>(kN) * kK + static_cast<double>(kTokens) * kK * 2.0;
    std::printf("shape: k %d, n %d, tokens %d; grid %d x %d, %d threads\n", kK, kN,
                g_tokens, kN / kTileRows, g_tokens / kTileTokens, q8_mma_threads);
    std::printf("compulsory traffic (weights int8 + plane int8 + out bf16): %.1f MB\n",
                bytes_per_launch / 1e6);

    launch();
    CHECK(cudaDeviceSynchronize());

    if (dump != nullptr) {
        // The byte-identity arm: a tile-width change moves no arithmetic, so this
        // buffer must be word for word what the previous kernel wrote.
        const size_t words = static_cast<size_t>(kTokens) * kN;
        std::vector<__nv_bfloat16> got(words);
        CHECK(cudaMemcpy(got.data(), g_y, words * sizeof(__nv_bfloat16),
                         cudaMemcpyDeviceToHost));
        FILE *file = std::fopen(dump, "wb");
        if (file == nullptr) {
            std::fprintf(stderr, "qkv: cannot write %s\n", dump);
            return 1;
        }
        std::fwrite(got.data(), sizeof(__nv_bfloat16), got.size(), file);
        std::fclose(file);
        std::printf("dump: %zu bf16 words written to %s\n", words, dump);
        return 0;
    }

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
    const double flops = 2.0 * static_cast<double>(kN) * kK * g_tokens;
    std::printf("%s launch: %.3f ms, %.2f TFLOP/s (%.1f %% of 54.33 TF m8n8k16)\n",
                g_wide ? "mma32" : "mma16",
                ms, flops / (ms * 1e9), 100.0 * (flops / (ms * 1e9)) / 54.33);
    return 0;
}
