// The MoE router at the production shape: which term owns its 6.37 ms/layer?
//
// The question, in one line: `moe_dense_f32_gemm` is launched 192 times a
// forward (48 layers x 4 slices of a 16,384-token chunk) and costs 1,463 us a
// launch, i.e. 5.85 ms of a 6.37 ms router family per layer, against a peer
// engine's 1.00 ms/layer for the same chunk - the largest per-layer ratio left
// in the ledger after tonight's wins. The shape is M = 4,096 tokens,
// N = 512 experts, K = 2,560 hidden: 10.74 GFLOP a launch, 42.95 GFLOP a layer.
//
// Two things are timed here, and they are the two mechanisms the repo already
// owns:
//
//   FFMA  `moe_dense_f32_gemm`  - the shipped path: an f32 activation and bf16
//                                weights dequantised in the body, scalar FFMA.
//   HMMA  `moe_router_logits`   - `bf16_gemm_tile<1>`, the bf16 x bf16 -> f32
//                                tensor-core tile the shared expert already
//                                ships, plus the f32 -> bf16 cast it needs
//                                because the engine's residual stream is f32.
//   TOPK  `moe_router_topk`     - the same in both paths.
//
// The cast is priced in the HMMA column rather than assumed free: the engine's
// stream is f32 (`stream_in`), so a bf16 activation operand is a real
// `model_cast_f32_bf16` launch of `tokens x hidden` elements.
//
// Build: nvcc -arch=sm_120a -O3 -o router_shape router_shape.cu
// Run  : tools/gpu-lock.sh .../router_shape [samples] [iterations]
//
// # Prediction, written before the arm (rule 14)
//
//   FFMA control   1.463 ms a launch (the recorded engine figure), 7.35 TF =
//                  32 % of the 23.3 TF f32 FFMA peak.
//   HMMA logits    0.40-0.60 ms (18-27 TF, 55-82 % of the 32.9 TF bf16 probe
//                  peak; the shared expert's HMMA path reaches 88 % of it).
//   cast           0.13-0.20 ms (63 MB of traffic at the 448 GB/s floor is
//                  0.14 ms).
//   **Bar: the router family must reach >= 1.5x, i.e. <= 4.25 ms/layer.** The
//   prediction is 1.8-2.8x. If the HMMA column is under 1.5x, this is a
//   stop-and-report and nothing is wired into the engine.
//
// # Result
//
// See the tail of this file's companion report: the measured numbers are in the
// lane's commit message and in `.agents/tasks/router-hmma.md`.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../../core/src/kernels/moe.cu"

namespace {

// The engine's own launch shape, read back from `moe.zig`'s assertions.
constexpr int kTokens = 4096;
constexpr int kHidden = 2560;
constexpr int kExperts = 512;
constexpr int kTopK = 10;

constexpr int kFfmaThreads = dense_threads;
constexpr int kFfmaColumns = dense_tile_n;
constexpr int kFfmaRows = dense_tile_m;
constexpr int kHmmaThreads = router_threads;
constexpr int kHmmaRows = router_tile_m;

// The cast's block, `glue.cu`'s `glue_threads`, repeated so the arm is one
// binary: the kernel below is a transcription of `model_cast_f32_bf16`.
constexpr int kCastThreads = 256;

#define CHECK(condition)                                                        \
    do {                                                                        \
        const cudaError_t status = (condition);                                  \
        if (status != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(status), \
                         __FILE__, __LINE__);                                    \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

__global__ void __launch_bounds__(kCastThreads)
cast_f32_bf16(const float *__restrict__ source,
              __nv_bfloat16 *__restrict__ destination, int count) {
    for (int index = static_cast<int>(blockIdx.x) * kCastThreads +
                         static_cast<int>(threadIdx.x);
         index < count; index += static_cast<int>(gridDim.x) * kCastThreads) {
        destination[index] = __float2bfloat16_rn(source[index]);
    }
}

template <typename Element>
Element *deviceElements(size_t count) {
    Element *pointer = nullptr;
    CHECK(cudaMalloc(reinterpret_cast<void **>(&pointer), count * sizeof(Element)));
    return pointer;
}

uint32_t next(uint32_t *state) {
    uint32_t value = *state;
    value ^= value << 13;
    value ^= value >> 17;
    value ^= value << 5;
    *state = value;
    return value;
}

// Median of `samples` samples of `iterations` launches, after five warm-ups: the
// bench's own copy of the convention every other shape bench uses.
template <typename Body>
double timeBody(Body body, int samples, int iterations) {
    for (int warm = 0; warm < 5; ++warm) {
        body();
    }
    CHECK(cudaDeviceSynchronize());
    std::vector<double> times;
    for (int sample = 0; sample < samples; ++sample) {
        cudaEvent_t start;
        cudaEvent_t stop;
        CHECK(cudaEventCreate(&start));
        CHECK(cudaEventCreate(&stop));
        CHECK(cudaEventRecord(start));
        for (int iteration = 0; iteration < iterations; ++iteration) {
            body();
        }
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float elapsed = 0.f;
        CHECK(cudaEventElapsedTime(&elapsed, start, stop));
        times.push_back(elapsed / iterations);
        CHECK(cudaEventDestroy(start));
        CHECK(cudaEventDestroy(stop));
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

} // namespace

int main(int argc, char **argv) {
    const int samples = argc > 1 ? std::atoi(argv[1]) : 7;
    const int iterations = argc > 2 ? std::atoi(argv[2]) : 20;
    const double flop = 2.0 * kTokens * kExperts * kHidden;
    std::printf(
        "router-shape: M %d, N %d, K %d, top-k %d, %d samples x %d iterations\n"
        "  %.3f GFLOP a launch, %.2f GFLOP a layer (4 slices)\n",
        kTokens, kExperts, kHidden, kTopK, samples, iterations, flop / 1e9,
        4.0 * flop / 1e9);

    uint32_t state = 0x9e3779b9u;
    float *activation = deviceElements<float>(static_cast<size_t>(kTokens) * kHidden);
    __nv_bfloat16 *activation_bf16 =
        deviceElements<__nv_bfloat16>(static_cast<size_t>(kTokens) * kHidden);
    __nv_bfloat16 *gate = deviceElements<__nv_bfloat16>(static_cast<size_t>(kExperts) * kHidden);
    float *logits_ffma = deviceElements<float>(static_cast<size_t>(kTokens) * kExperts);
    float *logits_hmma = deviceElements<float>(static_cast<size_t>(kTokens) * kExperts);
    uint32_t *indices_ffma = deviceElements<uint32_t>(static_cast<size_t>(kTokens) * kTopK);
    uint32_t *indices_hmma = deviceElements<uint32_t>(static_cast<size_t>(kTokens) * kTopK);
    float *weights_ffma = deviceElements<float>(static_cast<size_t>(kTokens) * kTopK);
    float *weights_hmma = deviceElements<float>(static_cast<size_t>(kTokens) * kTopK);

    {
        std::vector<float> host(static_cast<size_t>(kTokens) * kHidden);
        for (size_t index = 0; index < host.size(); ++index) {
            host[index] =
                static_cast<float>(static_cast<int>(next(&state) % 2001) - 1000) / 1000.f;
        }
        CHECK(cudaMemcpy(activation, host.data(), host.size() * sizeof(float),
                         cudaMemcpyHostToDevice));
        std::vector<__nv_bfloat16> host_gate(static_cast<size_t>(kExperts) * kHidden);
        for (size_t index = 0; index < host_gate.size(); ++index) {
            host_gate[index] = __float2bfloat16_rn(
                static_cast<float>(static_cast<int>(next(&state) % 2001) - 1000) / 4000.f);
        }
        CHECK(cudaMemcpy(gate, host_gate.data(), host_gate.size() * sizeof(__nv_bfloat16),
                         cudaMemcpyHostToDevice));
    }

    const dim3 ffma_grid(kExperts / kFfmaColumns, kTokens / kFfmaRows);
    const dim3 hmma_grid(kExperts / router_tile_n, kTokens / kHmmaRows);

    const double cast_ms = timeBody(
        [&]() {
            cast_f32_bf16<<<128, kCastThreads>>>(activation, activation_bf16,
                                                 kTokens * kHidden);
        },
        samples, iterations);

    const double ffma_ms = timeBody(
        [&]() {
            moe_dense_f32_gemm<<<ffma_grid, kFfmaThreads>>>(
                activation, gate, 1.0f, logits_ffma, kTokens, kExperts, kHidden);
        },
        samples, iterations);

    const double hmma_ms = timeBody(
        [&]() {
            moe_router_logits<<<hmma_grid, kHmmaThreads>>>(
                activation_bf16, gate, logits_hmma, kTokens, kExperts, kHidden);
        },
        samples, iterations);

    const double topk_ms = timeBody(
        [&]() {
            moe_router_topk<<<kTokens, router_threads_max>>>(
                logits_ffma, indices_ffma, weights_ffma, kExperts, kExperts, kTopK);
        },
        samples, iterations);

    // Warm the bf16 activation and both logit buffers for the comparison.
    cast_f32_bf16<<<128, kCastThreads>>>(activation, activation_bf16, kTokens * kHidden);
    moe_router_logits<<<hmma_grid, kHmmaThreads>>>(activation_bf16, gate, logits_hmma,
                                                   kTokens, kExperts, kHidden);
    moe_router_topk<<<kTokens, router_threads_max>>>(logits_hmma, indices_hmma,
                                                     weights_hmma, kExperts, kExperts, kTopK);
    CHECK(cudaDeviceSynchronize());

    std::vector<float> host_ffma(static_cast<size_t>(kTokens) * kExperts);
    std::vector<float> host_hmma(static_cast<size_t>(kTokens) * kExperts);
    CHECK(cudaMemcpy(host_ffma.data(), logits_ffma, host_ffma.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(host_hmma.data(), logits_hmma, host_hmma.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    std::vector<uint32_t> ids_ffma(static_cast<size_t>(kTokens) * kTopK);
    std::vector<uint32_t> ids_hmma(static_cast<size_t>(kTokens) * kTopK);
    CHECK(cudaMemcpy(ids_ffma.data(), indices_ffma, ids_ffma.size() * sizeof(uint32_t),
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(ids_hmma.data(), indices_hmma, ids_hmma.size() * sizeof(uint32_t),
                     cudaMemcpyDeviceToHost));

    double worst_relative = 0.0;
    double worst_absolute = 0.0;
    double worst_scaled = 0.0;
    double row_scale = 0.0;
    for (size_t index = 0; index < host_ffma.size(); ++index) {
        row_scale = std::max(row_scale, std::fabs(static_cast<double>(host_ffma[index])));
    }
    // Three error forms, because one of them is not enough here: the logits of
    // an i.i.d. uniform activation have near-zero entries by cancellation, so a
    // relative error alone says nothing. `scaled` divides by the largest logit
    // in the whole tile, which is the number the top-k selection compares
    // against.
    for (size_t index = 0; index < host_ffma.size(); ++index) {
        const double left = host_ffma[index];
        const double right = host_hmma[index];
        const double difference = std::fabs(left - right);
        worst_absolute = std::max(worst_absolute, difference);
        worst_scaled = std::max(worst_scaled, difference / row_scale);
        if (std::fabs(left) > 1e-3 * row_scale) {
            worst_relative = std::max(worst_relative, difference / std::fabs(left));
        }
    }
    size_t agreeing = 0;
    for (size_t row = 0; row < ids_ffma.size() / kTopK; ++row) {
        bool same = true;
        for (int slot = 0; slot < kTopK; ++slot) {
            same = same && ids_ffma[row * kTopK + slot] == ids_hmma[row * kTopK + slot];
        }
        agreeing += same ? 1 : 0;
    }

    const double ffma_path = ffma_ms + topk_ms;
    const double hmma_path = cast_ms + hmma_ms + topk_ms;
    std::printf(
        "\n  %-34s %9s %9s %9s %9s\n", "arm", "ms", "TF", "% FFMA pk", "% bf16 pk");
    std::printf("  %-34s %9.4f %9.3f %8.1f%% %8s\n", "cast f32->bf16",
                cast_ms, 0.0, 0.0, "-");
    std::printf("  %-34s %9.4f %9.3f %8.1f%% %8s\n", "moe_dense_f32_gemm (control)",
                ffma_ms, flop / ffma_ms / 1e9, 100.0 * flop / ffma_ms / 1e9 / 23.3, "-");
    std::printf("  %-34s %9.4f %9.3f %8s %7.1f%%\n", "moe_router_logits (bf16 HMMA)",
                hmma_ms, flop / hmma_ms / 1e9, "-", 100.0 * flop / hmma_ms / 1e9 / 32.9);
    std::printf("  %-34s %9.4f %9s %8s %8s\n", "moe_router_topk", topk_ms, "-", "-", "-");
    std::printf("  %-34s %9.4f\n", "router path, FFMA (gemm + top-k)", ffma_path);
    std::printf("  %-34s %9.4f   (%.2fx)\n", "router path, HMMA (cast + gemm + top-k)",
                hmma_path, ffma_path / hmma_path);
    std::printf("  %-34s %9.4f   (%.2fx)\n", "router per layer x4 slices, FFMA",
                4.0 * ffma_path, 1.0);
    std::printf("  %-34s %9.4f   (%.2fx)\n", "router per layer x4 slices, HMMA",
                4.0 * hmma_path, ffma_path / hmma_path);
    std::printf(
        "\n  numerics: logit error, absolute %.3e, scaled by the tile's largest logit "
        "%.3e, relative (|logit| > 1e-3 of the largest) %.3e\n"
        "  top-%d rows identical to the FFMA path: %zu of %zu\n",
        worst_absolute, worst_scaled, worst_relative, kTopK, agreeing,
        ids_ffma.size() / kTopK);

    CHECK(cudaFree(activation));
    CHECK(cudaFree(activation_bf16));
    CHECK(cudaFree(gate));
    CHECK(cudaFree(logits_ffma));
    CHECK(cudaFree(logits_hmma));
    CHECK(cudaFree(indices_ffma));
    CHECK(cudaFree(indices_hmma));
    CHECK(cudaFree(weights_ffma));
    CHECK(cudaFree(weights_hmma));
    return 0;
}
