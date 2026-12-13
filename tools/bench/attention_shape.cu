// The shipped tensor-core prefill attention (`attn_prefill_mma`) at its
// production shape, in isolation: one kernel, production buffers, one launch of
// `grid(heads, rows / 16)` blocks, timed with events.
//
// Why an isolated shape bench exists beside `ncu`: the engine's attention is
// 128 launches of 48 blocks a layer-slice, too many for a counter pass to
// instrument in the time an arm allows, and a counter pass on the engine would
// also time the gather, the union build and the host round trip. This bench
// times the kernel, and `ncu` on it profiles one launch.
//
// The arms isolate **launch granularity** with no change to the kernel:
//
//   rows 32    the engine's batch: grid(24, 2) = 48 blocks on 36 SMs
//   rows 256   grid(24, 16) = 384 blocks: the same per-row work at a full device
//   count N    the gathered union's width. **8,572** is the measured mean at the
//              shipped shape (chunk 16,384, past 49,152: `selection_index`
//              uploads 34,288 B a batch = 8,572 i32, against a per-row
//              selection of 2,051, i.e. the union costs 4.2x the selected
//              keys' arithmetic, not the 1.47x an older probe of a different
//              tree reported)
//
// One `--bracketed` arm times a launch the way the engine's family instrument
// does - a stream synchronise, a 16 KiB upload and then the events around the
// launch - so the bench can be asked whether a difference between the engine's
// per-launch figure and this one is the kernel or the seam around it. Measured
// at 8,572: 0.834 ms back-to-back against 0.910 ms in the engine (the rest is
// cache state: the engine's K/V was just written by the gather, this bench
// re-reads one buffer).
//
// Per-row cost at rows 32 versus rows 256 is the fraction of the kernel the
// engine gets for the width it launches at; it is a property of the grid, not of
// the arithmetic, so it prices the launch granularity without a digest.
//
// Build:
//   /usr/local/cuda/bin/nvcc -gencode arch=compute_120a,code=sm_120a -O3 \
//       -Xptxas -v -o attention_shape attention_shape.cu
// Run:
//   tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0 attention_shape [iterations] \
//       [--rows N] [--count N] [--heads N]
//
// Every buffer is pseudo-random and the result is not checked against anything:
// this is a shape instrument, not a correctness gate. The kernel under test is
// the shipped one, included from `core/src/kernels/attention.cu`.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../../core/src/kernels/attention.cu"

namespace {

constexpr int kHeads = 24;
constexpr int kKvHeads = 2;
constexpr int kHeadDim = 256;
constexpr int kCount = 8572;
constexpr int kRows = 32;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "attention-shape: line %d %s: %s\n", line, what,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}

#define CHECK(call) check((call), #call, __LINE__)

__nv_bfloat16 host_bf16(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    const float value = static_cast<float>(x >> 8) * (1.0f / 16777216.0f) - 0.5f;
    return __float2bfloat16(value);
}

int g_rows = kRows;
int g_count = kCount;
int g_heads = kHeads;

__nv_bfloat16 *g_queries = nullptr;
__nv_bfloat16 *g_gathered_k = nullptr;
__nv_bfloat16 *g_gathered_v = nullptr;
int *g_index = nullptr;
int *g_positions = nullptr;
unsigned int *g_mask = nullptr;
__nv_bfloat16 *g_out = nullptr;
int *g_violations = nullptr;

void launch_prefill() {
    const int row_blocks = (g_rows + mma_rows - 1) / mma_rows;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    attn_prefill_mma<<<dim3(g_heads, row_blocks, 1), mma_threads>>>(
        g_queries, g_gathered_k, g_gathered_v, g_index, g_positions, g_mask,
        g_out, g_rows, g_heads, kKvHeads, kHeadDim, g_count, scale,
        g_violations);
}

/// Times one launch the way the engine's family instrument does: the events
/// bracket a single launch that follows a stream synchronise and a 16 KiB
/// upload, which is the per-batch pattern `exec.attendUnion` runs (I-083's host
/// round trip). The bracket is what `qsa_attn_ms` charges to the kernel, so this
/// arm asks whether the difference between the engine's per-launch figure and
/// this bench's back-to-back figure is the kernel or the seam around it.
double time_bracketed(int iterations) {
    cudaEvent_t start;
    cudaEvent_t stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    const size_t upload_bytes = 16 * 1024;
    const size_t copy_bytes = upload_bytes < static_cast<size_t>(g_count) * sizeof(int)
        ? upload_bytes
        : static_cast<size_t>(g_count) * sizeof(int);
    // Pinned, because an async copy from pageable memory is refused and the
    // engine's own uploads are staged through pinned memory.
    int *host_upload = nullptr;
    CHECK(cudaMallocHost(reinterpret_cast<void **>(&host_upload), upload_bytes));
    for (size_t index = 0; index < upload_bytes / sizeof(int); ++index) {
        host_upload[index] = static_cast<int>(index);
    }
    double total_ms = 0.0;
    for (int iteration = 0; iteration < iterations; ++iteration) {
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(g_index, host_upload, copy_bytes,
                         cudaMemcpyHostToDevice));
        CHECK(cudaEventRecord(start, nullptr));
        launch_prefill();
        CHECK(cudaEventRecord(stop, nullptr));
        CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        total_ms += ms;
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFreeHost(host_upload));
    return total_ms / iterations;
}

double time_launches(int iterations) {
    cudaEvent_t start;
    cudaEvent_t stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    launch_prefill();
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaEventRecord(start));
    for (int iteration = 0; iteration < iterations; ++iteration) {
        launch_prefill();
    }
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return static_cast<double>(ms) / iterations;
}

}  // namespace

int main(int argc, char **argv) {
    int iterations = 50;
    bool bracketed = false;
    for (int index = 1; index < argc; ++index) {
        if (std::strcmp(argv[index], "--bracketed") == 0) {
            bracketed = true;
        } else if (std::strcmp(argv[index], "--rows") == 0 && index + 1 < argc) {
            g_rows = std::atoi(argv[++index]);
        } else if (std::strcmp(argv[index], "--count") == 0 && index + 1 < argc) {
            g_count = std::atoi(argv[++index]);
        } else if (std::strcmp(argv[index], "--heads") == 0 && index + 1 < argc) {
            g_heads = std::atoi(argv[++index]);
        } else {
            iterations = std::atoi(argv[index]);
        }
    }
    if (g_rows % mma_rows != 0 || g_rows < mma_rows) {
        std::fprintf(stderr, "rows must be a multiple of %d\n", mma_rows);
        return 2;
    }

    const size_t kv_dim = static_cast<size_t>(kKvHeads) * kHeadDim;
    const size_t width = static_cast<size_t>(g_heads) * kHeadDim;
    const size_t mask_words = (static_cast<size_t>(g_count) + 31) / 32;

    std::vector<__nv_bfloat16> queries(static_cast<size_t>(g_rows) * width);
    std::vector<__nv_bfloat16> gathered_k(static_cast<size_t>(g_count) * kv_dim);
    std::vector<__nv_bfloat16> gathered_v(static_cast<size_t>(g_count) * kv_dim);
    std::vector<int> index(static_cast<size_t>(g_count));
    std::vector<int> positions(static_cast<size_t>(g_rows));
    std::vector<unsigned int> mask(static_cast<size_t>(g_rows) * mask_words);
    std::vector<__nv_bfloat16> out(static_cast<size_t>(g_rows) * width);
    std::vector<int> violations(1, 0);

    uint32_t seed = 0x9e3779b9u;
    for (size_t i = 0; i < queries.size(); ++i) queries[i] = host_bf16(&seed);
    for (size_t i = 0; i < gathered_k.size(); ++i) gathered_k[i] = host_bf16(&seed);
    for (size_t i = 0; i < gathered_v.size(); ++i) gathered_v[i] = host_bf16(&seed);
    // Ascending absolute positions inside the query's window, which is what a
    // real gather holds: every gathered row is causally visible.
    const int visible = g_count;
    for (int slot = 0; slot < g_count; ++slot) {
        index[static_cast<size_t>(slot)] = slot;
    }
    for (int row = 0; row < g_rows; ++row) {
        positions[static_cast<size_t>(row)] = visible + row;
    }
    // Every gathered row selected for every query row, so the softmax takes its
    // `selected` branch; a real bitmap clears about a third of the union.
    for (size_t i = 0; i < mask.size(); ++i) mask[i] = 0xffffffffu;

    CHECK(cudaMalloc(&g_queries, queries.size() * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&g_gathered_k, gathered_k.size() * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&g_gathered_v, gathered_v.size() * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&g_index, index.size() * sizeof(int)));
    CHECK(cudaMalloc(&g_positions, positions.size() * sizeof(int)));
    CHECK(cudaMalloc(&g_mask, mask.size() * sizeof(unsigned int)));
    CHECK(cudaMalloc(&g_out, out.size() * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&g_violations, sizeof(int)));
    CHECK(cudaMemcpy(g_queries, queries.data(), queries.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_gathered_k, gathered_k.data(),
                     gathered_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_gathered_v, gathered_v.data(),
                     gathered_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_index, index.data(), index.size() * sizeof(int),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_positions, positions.data(), positions.size() * sizeof(int),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_mask, mask.data(), mask.size() * sizeof(unsigned int),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemset(g_violations, 0, sizeof(int)));

    const double ms = bracketed ? time_bracketed(iterations)
                                : time_launches(iterations);
    // The work a launch performs: QK^T and PV over the whole union for every
    // row and head, which is exactly what the kernel computes (masked slots
    // included).
    const double flops = 2.0 * 2.0 * static_cast<double>(g_rows) * g_heads *
        g_count * kHeadDim;
    // Bytes the kernel reads from global: K and V, once per (head, m-tile).
    const double bytes = 2.0 * static_cast<double>(g_rows / mma_rows) * g_heads *
        g_count * kv_dim * 2.0;
    const int blocks = g_heads * (g_rows / mma_rows);
    std::printf(
        "attn_prefill_mma%s rows=%d count=%d heads=%d blocks=%d: %.4f ms a launch, "
        "%.3f us a row, %.2f TFLOP/s, %.1f GB/s issued, %.1f GFLOP\n",
        bracketed ? " [bracketed]" : "", g_rows, g_count, g_heads, blocks, ms,
        ms * 1000.0 / g_rows,
        flops / (ms * 1.0e-3) / 1.0e12, bytes / (ms * 1.0e-3) / 1.0e9,
        flops / 1.0e9);
    std::printf("  (%.4f ms per 16-row m-tile, %.3f TFLOP/s per m-tile at this grid)\n",
                ms / (g_rows / mma_rows), flops / (ms * 1.0e-3) / 1.0e12);
    return 0;
}
