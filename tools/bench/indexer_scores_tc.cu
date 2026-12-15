// `indexer_block_scores` on the bf16 tensor pipe, at the production shape.
//
// The price this instrument tests (`.agents/tasks/indexer-tensor-core.md`):
// the shipped kernel issues 2.147 G MAC a launch as 70.8 M warp instructions
// (one warp per block, 16 warp reductions a block) and is measured at 2.3 ms a
// launch, 8 % of both its own issue floor and the f32 FFMA pipe. The tensor
// form needs 1.048 M `m16n8k16` instructions for the same dots, i.e. a 77.1 us
// floor at 55.73 TF, and it is allowed to be 30x wrong before the shipped form
// wins.
//
// Two instruments in one binary:
//   * the shipped kernel (`indexer_block_scores`) and the tensor kernel
//     (`indexer_block_scores_tc`) both run on the same inputs;
//   * every scored entry of the two score buffers is compared, and the count
//     and worst absolute difference are printed. These are two different
//     summation orders, so **they must not be equal** - what must hold is that
//     the difference is at the 2^-22 class the reassociation predicts, and that
//     it is zero where both sides are exactly 0.
//
// The block count is a parameter because the arm is quoted at two contexts:
// `--blocks` 4096 is a 16k-token context (16,384 / compress_ratio 4) and 16384
// is the mean over a 262k read.
//
// Build:
//   nvcc -gencode arch=compute_120a,code=sm_120a -O3 -Xptxas -v \
//        -o indexer_scores_tc indexer_scores_tc.cu
// Run:
//   tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0 indexer_scores_tc [blocks] [iters]

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../../core/src/kernels/attention.cu"

namespace {

// The production shape, from `attention.zig`: `scoreBlocks` launches one kernel
// a (layer-slice, 256-row chunk), so 256 rows is the launch and the block count
// is what the context decides.
constexpr int kRows = 256;
constexpr int kCapacity = 32768;
constexpr int kHeads = 4;
constexpr int kDim = 128;
constexpr int kShippedThreads = kHeads * warp_size;  // 128
constexpr int kTcThreads = scores_tc_threads;        // 256

__nv_bfloat16 *g_queries = nullptr;
__nv_bfloat16 *g_pooled = nullptr;
float *g_shipped = nullptr;
float *g_tensor = nullptr;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "indexer-tc: line %d %s: %s\n", line, what,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}

#define CHECK(call) check((call), #call, __LINE__)

uint32_t next(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

float uniform(uint32_t *state) {
    return static_cast<float>(next(state) & 0x00ffffffu) /
               static_cast<float>(0x00800000u) -
           1.0f;
}

int g_blocks = 0;
float g_scale = 1.0f;

void launch_shipped() {
    const int chunks = (g_blocks + scores_per_cta - 1) / scores_per_cta;
    const int row_blocks =
        (kRows + indexer_rows_per_cta - 1) / indexer_rows_per_cta;
    const dim3 grid(chunks, row_blocks, 1);
    indexer_block_scores<<<grid, kShippedThreads>>>(
        g_queries, g_pooled, g_shipped, kRows, g_blocks, 0, kCapacity, kHeads,
        kDim, g_scale);
}

void launch_tensor() {
    const int slices =
        (g_blocks + scores_tc_blocks_per_cta - 1) / scores_tc_blocks_per_cta;
    const int row_ctas = (kRows + scores_tc_rows_per_cta - 1) /
        scores_tc_rows_per_cta;
    const dim3 grid(slices, row_ctas, 1);
    indexer_block_scores_tc<<<grid, kTcThreads>>>(
        g_queries, g_pooled, g_tensor, kRows, g_blocks, 0, kCapacity, kHeads,
        kDim, g_scale);
}

double time_launches(void (*launch)(), int iterations) {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    launch();
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) {
        launch();
    }
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return static_cast<double>(ms) / iterations;
}

// Every scored entry, both buffers: how many differ, the worst absolute and
// relative difference, and how many differ among the entries the two agree are
// exactly zero.
void compare() {
    std::vector<float> shipped(static_cast<size_t>(kRows) * kCapacity);
    std::vector<float> tensor(shipped.size());
    CHECK(cudaMemcpy(shipped.data(), g_shipped, shipped.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(tensor.data(), g_tensor, tensor.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    size_t differ = 0;
    size_t scored = 0;
    size_t zeros = 0;
    size_t zero_moved = 0;
    double worst = 0.0;
    double worst_scale = 0.0;
    double scale_sum = 0.0;
    for (int row = 0; row < kRows; ++row) {
        for (int block = 0; block < g_blocks; ++block) {
            const size_t at = static_cast<size_t>(row) * kCapacity + block;
            const float a = shipped[at];
            const float b = tensor[at];
            ++scored;
            if (a == 0.0f) {
                ++zeros;
            }
            if (std::memcmp(&a, &b, sizeof(float)) != 0) {
                ++differ;
                if (a == 0.0f) {
                    ++zero_moved;
                }
                const double gap = std::fabs(static_cast<double>(a) -
                                             static_cast<double>(b));
                if (gap > worst) {
                    worst = gap;
                    worst_scale = a != 0.0f ? std::fabs(static_cast<double>(a))
                                            : 1.0;
                }
            }
            scale_sum += std::fabs(static_cast<double>(a));
        }
    }
    const double mean = scored > 0 ? scale_sum / static_cast<double>(scored) : 0.0;
    std::printf(
        "scores: %zu of %zu differ (%.3f %%), worst |a-b| %.3e of %.3e "
        "(%.2e relative to its own score, %.2e of the mean %.3e);\n"
        "        %zu of %zu exact zeros moved (%.3f %% of the zeros)\n",
        differ, scored, 100.0 * static_cast<double>(differ) /
            static_cast<double>(scored), worst, worst_scale,
        worst_scale > 0.0 ? worst / worst_scale : 0.0,
        mean > 0.0 ? worst / mean : 0.0, mean, zero_moved, zeros,
        zeros > 0 ? 100.0 * static_cast<double>(zero_moved) /
            static_cast<double>(zeros) : 0.0);
}

}  // namespace

int main(int argc, char **argv) {
    g_blocks = argc > 1 ? std::atoi(argv[1]) : 16384;
    const int iterations = argc > 2 ? std::atoi(argv[2]) : 20;
    if (g_blocks <= 0 || g_blocks > kCapacity) {
        std::fprintf(stderr, "indexer-tc: blocks must be 1..%d\n", kCapacity);
        return 64;
    }
    g_scale = 1.0f / std::sqrt(static_cast<float>(kDim));
    uint32_t state = 0x51ed270bu;

    std::vector<__nv_bfloat16> queries(
        static_cast<size_t>(kRows) * kHeads * kDim);
    for (size_t i = 0; i < queries.size(); ++i) {
        queries[i] = __float2bfloat16(uniform(&state));
    }
    std::vector<__nv_bfloat16> pooled(static_cast<size_t>(g_blocks) * kDim);
    for (size_t i = 0; i < pooled.size(); ++i) {
        pooled[i] = __float2bfloat16(uniform(&state));
    }

    CHECK(cudaMalloc(&g_queries, queries.size() * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&g_pooled, pooled.size() * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&g_shipped,
                     static_cast<size_t>(kRows) * kCapacity * sizeof(float)));
    CHECK(cudaMalloc(&g_tensor,
                     static_cast<size_t>(kRows) * kCapacity * sizeof(float)));
    CHECK(cudaMemcpy(g_queries, queries.data(),
                     queries.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_pooled, pooled.data(),
                     pooled.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));

    cudaDeviceProp properties{};
    int device = 0;
    CHECK(cudaGetDevice(&device));
    CHECK(cudaGetDeviceProperties(&properties, device));
    const double flops = 2.0 * static_cast<double>(kRows) *
        static_cast<double>(g_blocks) * kHeads * kDim;
    std::printf(
        "device %s, %d SMs | rows %d, blocks %d, heads %d, dim %d\n",
        properties.name, properties.multiProcessorCount, kRows, g_blocks,
        kHeads, kDim);
    std::printf(
        "one launch = %.3f GFLOP; MMA floor at 55.73 TF %.1f us; f32 FFMA "
        "floor at 23.3 TF %.1f us\n\n",
        flops / 1e9, flops / 55.73e12 * 1e6, flops / 23.3e12 * 1e6);

    CHECK(cudaMemset(g_shipped, 0,
                     static_cast<size_t>(kRows) * kCapacity * sizeof(float)));
    CHECK(cudaMemset(g_tensor, 0,
                     static_cast<size_t>(kRows) * kCapacity * sizeof(float)));
    launch_shipped();
    CHECK(cudaDeviceSynchronize());
    launch_tensor();
    CHECK(cudaDeviceSynchronize());

    const double shipped = time_launches(launch_shipped, iterations);
    const double shipped_again = time_launches(launch_shipped, iterations);
    const double tensor = time_launches(launch_tensor, iterations);
    const double tensor_again = time_launches(launch_tensor, iterations);
    compare();
    const double best = shipped < shipped_again ? shipped : shipped_again;
    const double arm = tensor < tensor_again ? tensor : tensor_again;
    std::printf("\n%-36s %9.3f ms  %7.3f ms a launch   (twice: %.3f / %.3f)\n",
                "indexer_block_scores (shipped)", shipped * 768.0, shipped,
                shipped, shipped_again);
    std::printf("%-36s %9.3f ms  %7.3f ms a launch   (twice: %.3f / %.3f)\n",
                "indexer_block_scores_tc", tensor * 768.0, tensor, tensor,
                tensor_again);
    std::printf("%-36s %9.2fx   cluster 1,771.8 -> %.1f ms over 768 launches\n",
                "verdict", best / arm, arm * 768.0);

    CHECK(cudaFree(g_queries));
    CHECK(cudaFree(g_pooled));
    CHECK(cudaFree(g_shipped));
    CHECK(cudaFree(g_tensor));
    return 0;
}
