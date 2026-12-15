// `model_gdn_prepare` at the engine's shape: is its block geometry the cost?
//
// One block per output row, 256 threads, of which `width / 1` are live - at the
// production heads that is 128 of 256 threads and 327,680 blocks for a
// 4,096-token slice, each moving 768 B and crossing two barriers. The region
// measures 1.91x its byte floor (4.29 ms a layer against 2.25 required), and the
// rest of the family's byte-bound half is the same shape of number
// (`.agents/tasks/gdn-family-priced.md` §2).
//
// This bench is the A/B for the geometry alone: it `#include`s
// `core/src/model/glue.cu`, so one build runs the tree's own kernel, and the
// output digest printed at the end is how two builds are shown to compute the
// same bytes (a geometry change must not touch the l2-norm's reduction tree -
// one value a thread, a butterfly a row-warp, one thread summing the row's
// partials in ascending order).
//
// Build: nvcc -arch=sm_120a -O3 -o gdn_prepare_shape gdn_prepare_shape.cu
// Run  : tools/gpu-lock.sh ./gdn_prepare_shape [iterations]

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../../core/src/model/glue.cu"

namespace {

// The engine's GDN shape at the 4,096-token micro-batch it launches at.
constexpr int kTokens = 4096;
constexpr int kKeyHeads = 16;
constexpr int kValueHeads = 48;
constexpr int kHead = 128;
constexpr int kKeyDim = kKeyHeads * kHead;
constexpr int kValueDim = kValueHeads * kHead;
constexpr int kConvDim = 2 * kKeyDim + kValueDim;
constexpr float kQScale = 0.08838834764831845f; // 1 / sqrt(128)
constexpr float kEps = 1e-6f;

constexpr int kRows = kTokens * (2 * kKeyHeads + kValueHeads);
constexpr size_t kQueryFloats = (size_t)kTokens * kKeyDim;
constexpr size_t kValueFloats = (size_t)kTokens * kValueDim;

void check(cudaError_t status, const char *what) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(status));
        std::exit(1);
    }
}

/// FNV-1a over the bytes of the three outputs: two builds must agree exactly.
uint64_t digest(const void *bytes, size_t count) {
    const unsigned char *p = static_cast<const unsigned char *>(bytes);
    uint64_t hash = 1469598103934665603ull;
    for (size_t index = 0; index < count; ++index) {
        hash ^= p[index];
        hash *= 1099511628211ull;
    }
    return hash;
}

}  // namespace

int main(int argc, char **argv) {
    int iterations = 20;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--iterations") == 0 && i + 1 < argc) {
            iterations = std::atoi(argv[++i]);
        } else if (std::atoi(argv[i]) > 0) {
            iterations = std::atoi(argv[i]);
        }
    }

    __nv_bfloat16 *conv_out = nullptr;
    float *query = nullptr;
    float *key = nullptr;
    float *value = nullptr;
    check(cudaMalloc(&conv_out, (size_t)kTokens * kConvDim * sizeof(__nv_bfloat16)), "conv_out");
    check(cudaMalloc(&query, kQueryFloats * sizeof(float)), "query");
    check(cudaMalloc(&key, kQueryFloats * sizeof(float)), "key");
    check(cudaMalloc(&value, kValueFloats * sizeof(float)), "value");

    // A deterministic activation: a ramp with a sign flip, so the l2 norms are
    // distinct per row and no row is degenerate.
    std::vector<__nv_bfloat16> host_conv((size_t)kTokens * kConvDim);
    for (size_t index = 0; index < host_conv.size(); ++index) {
        const float x = (float)((index * 37) % 251) * 0.03125f - 3.5f;
        host_conv[index] = __float2bfloat16(x);
    }
    check(cudaMemcpy(conv_out, host_conv.data(), host_conv.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice), "upload");

    // `-DGDN_PREPARE_ONE_ROW_A_BLOCK` runs the geometry the packed form replaced
    // (a block a row, 256 threads), so the A/B is one header against another
    // rather than two copies of a kernel.
#ifdef GDN_PREPARE_ONE_ROW_A_BLOCK
    const int blocks = kRows;
    const int threads = glue_threads;
#else
    const int blocks = (kRows + prepare_rows_per_block - 1) / prepare_rows_per_block;
    const int threads = prepare_threads;
#endif
    const dim3 grid(blocks, 1, 1);
    const dim3 block(threads, 1, 1);
    auto launch = [&]() {
        model_gdn_prepare<<<grid, block>>>(conv_out, query, key, value, kTokens, kKeyHeads,
                                           kValueHeads, kHead, kHead, kQScale, kEps);
    };

    launch();
    check(cudaDeviceSynchronize(), "warm-up");
    check(cudaGetLastError(), "warm-up launch");

    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "event");
    check(cudaEventCreate(&stop), "event");
    check(cudaEventRecord(start), "record");
    for (int i = 0; i < iterations; ++i) {
        launch();
    }
    check(cudaEventRecord(stop), "record");
    check(cudaEventSynchronize(stop), "sync");
    float total = 0.0f;
    check(cudaEventElapsedTime(&total, start, stop), "elapsed");

    const double ms = total / iterations;
    const double bytes = (double)kTokens * kConvDim * sizeof(__nv_bfloat16) +
        (double)(2 * kQueryFloats + kValueFloats) * sizeof(float);
    std::printf("model_gdn_prepare  %d blocks x %d threads, %d rows, %d tokens\n", blocks,
                threads, kRows, kTokens);
    std::printf("  %.4f ms a launch  %.1f GB/s of %.2f GB  %.3f us a row\n", ms,
                bytes / (ms * 1e6), bytes / 1e9, ms * 1e3 / kRows);

    std::vector<float> host_query(kQueryFloats), host_key(kQueryFloats), host_value(kValueFloats);
    check(cudaMemcpy(host_query.data(), query, kQueryFloats * sizeof(float), cudaMemcpyDeviceToHost),
          "read query");
    check(cudaMemcpy(host_key.data(), key, kQueryFloats * sizeof(float), cudaMemcpyDeviceToHost),
          "read key");
    check(cudaMemcpy(host_value.data(), value, kValueFloats * sizeof(float), cudaMemcpyDeviceToHost),
          "read value");
    std::printf("  digest q %016llx  k %016llx  v %016llx\n",
                (unsigned long long)digest(host_query.data(), kQueryFloats * sizeof(float)),
                (unsigned long long)digest(host_key.data(), kQueryFloats * sizeof(float)),
                (unsigned long long)digest(host_value.data(), kValueFloats * sizeof(float)));

    cudaFree(conv_out);
    cudaFree(query);
    cudaFree(key);
    cudaFree(value);
    return 0;
}
