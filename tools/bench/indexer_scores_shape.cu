// Where `indexer_block_scores`' 760.6 ms goes, and whether row tiling buys it.
//
// The family number first, at the shape of record (chunk 16,384, context
// 262,144, walk 4,096, past 49,152, rank 3):
//
//   indexer          861.60 ms   (recorded 863.3, 0.2 % control)
//     indexer_block_scores   760.58   88.3 %   192 launches
//     indexer_project_tiled   68.49    7.9 %
//     indexer_group_topk      27.95    3.2 %
//     everything else          4.87    0.6 %
//
// So the family is ONE mechanism. And the mechanism is arithmetic intensity:
// one warp per (row, block) dot re-reads the block's key once per **row**, so
// each key element is used once for a 128-deep dot. Issued intensity is
// 512 MAC / 256 B = 4 FLOP/B against a ridge of 124 at HBM and 9.9 even at
// L2 rate - **memory-bound, and it is a reuse problem, not a bandwidth one.**
//
// Every arm below keeps each dot's own accumulation order - ascending `dim`,
// `partial += a.x*b.x + a.y*b.y` - and only changes **how many dots share one
// key load**, so every arm is byte-identical to the shipped kernel and the gate
// is the digest pair rather than KLD.
//
// Build:
//   nvcc -gencode arch=compute_120a,code=sm_120a -O3 -D__CUDA_ARCH_SPECIFIC__ \
//        -Xptxas -v -o indexer_scores_shape indexer_scores_shape.cu
// Run:
//   tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0 indexer_scores_shape [iters]

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../../core/src/kernels/attention.cu"

namespace {

// The production shape, from `attention.zig`: `scoreBlocks` launches
// `indexer_block_scores` with grid (ceil(count/16), rows) and
// `index_heads * 32` threads, rows 4,096 a call, one 32,768-block group.
// `indexer_row_chunk` = 256, so this is rows **per launch**, not per layer-slice:
// 192 launches = 3 indexed layers x 4 slices x 16 row chunks x 1 group.
constexpr int kRows = 256;
// The mean over the chunk: `arena_length / compress_ratio` walks 12,288 ->
// 16,384 pooled blocks as the 16,384-token chunk is consumed at past 49,152.
constexpr int kBlocks = 16384;
constexpr int kCapacity = 32768;
constexpr int kHeads = 4;
constexpr int kDim = 128;
constexpr int kThreads = kHeads * warp_size;  // 128
constexpr int kWarps = kThreads / warp_size;   // 4

// FLOP one launch performs: every (row, block) pair is `kHeads` dots of `kDim`.
constexpr double kFlops =
    2.0 * static_cast<double>(kRows) * kBlocks * kHeads * kDim;
// Key bytes the launch re-reads if a key load serves one row: every pair reads
// `kDim` bf16.
constexpr double kKeyBytesIfIssued =
    static_cast<double>(kRows) * kBlocks * kDim * 2;
// The compulsory set: each key read once.
constexpr double kKeyBytesCompulsory =
    static_cast<double>(kBlocks) * kDim * 2;

__nv_bfloat16 *g_queries = nullptr;
__nv_bfloat16 *g_pooled = nullptr;
__nv_bfloat16 *g_queries_hot = nullptr;
float *g_scores_ref = nullptr;
float *g_scores_alt = nullptr;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "indexer-scores: line %d %s: %s\n", line, what,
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

// ---------------------------------------------------------------------------
// The parameterised block. `ROWS` rows a CTA, the key pair loaded **once** per
// `(warp, block, dim pass)` and reused by `ROWS` rows and `kHeads` heads.
//
// `ROWS == 1 && !HOIST` is the shipped shape and must reproduce it byte for
// byte, which is what licenses every other row.
// ---------------------------------------------------------------------------
template <int ROWS, bool HOIST, bool REUSE_KEY>
__global__ void __launch_bounds__(kThreads)
ix_scores(const __nv_bfloat16 *__restrict__ queries,
          const __nv_bfloat16 *__restrict__ pooled, float *__restrict__ scores,
          int rows, int blocks, int first_block, int capacity, int index_heads,
          int index_dim, float scale) {
    const int row0 = blockIdx.y * ROWS;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const int first = blockIdx.x * scores_per_cta;
    const int limit = first + scores_per_cta;
    const int last = limit < blocks ? limit : blocks;
    for (int local = first + warp; local < last; local += kWarps) {
        const int block = first_block + local;
        const __nv_bfloat16 *key = pooled + static_cast<long long>(block) * index_dim;
        // One accumulator set per (row, head) that this thread owns a lane of.
        float partial[ROWS][kHeads];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int h = 0; h < kHeads; ++h) {
                partial[r][h] = 0.0f;
            }
        }
        if constexpr (HOIST) {
            // The key pair for a dim pass is the same for every head and every
            // row, so it is loaded once and held in registers across both loops.
            for (int pass = 0; pass < index_dim / dims_per_warp_pass; ++pass) {
                const int dim = lane_dim(pass, lane);
                float2 b;
                b.x = 0.0f;
                b.y = 0.0f;
                if (REUSE_KEY) {
                    // Every block reads block 0: the same instruction count and
                    // the same store, from one address. If that is free the term
                    // is the addresses, not the instructions.
                    b = load_bf16_pair(pooled, dim);
                } else {
                    b = load_bf16_pair(key, dim);
                }
#pragma unroll
                for (int h = 0; h < kHeads; ++h) {
#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        if (row0 + r < rows) {
                            const __nv_bfloat16 *query =
                                queries +
                                (static_cast<long long>(row0 + r) * index_heads + h) *
                                    index_dim;
                            const float2 a = load_bf16_pair(query, dim);
                            partial[r][h] += a.x * b.x + a.y * b.y;
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                if (row0 + r >= rows) {
                    continue;
                }
#pragma unroll
                for (int h = 0; h < kHeads; ++h) {
                    const __nv_bfloat16 *query =
                        queries +
                        (static_cast<long long>(row0 + r) * index_heads + h) *
                            index_dim;
                    for (int pass = 0; pass < index_dim / dims_per_warp_pass;
                         ++pass) {
                        const int dim = lane_dim(pass, lane);
                        const float2 a = load_bf16_pair(query, dim);
                        const float2 b = load_bf16_pair(key, dim);
                        partial[r][h] += a.x * b.x + a.y * b.y;
                    }
                }
            }
        }
        {
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                if (row0 + r >= rows) {
                    continue;
                }
                float total = 0.0f;
#pragma unroll
                for (int h = 0; h < kHeads; ++h) {
                    const float dot = warp_sum(partial[r][h]);
                    total += dot > 0.0f ? dot : 0.0f;
                }
                const float scaled = total * scale;
                if (lane == 0) {
                    scores[static_cast<long long>(row0 + r) * capacity + local] =
                        scaled > 0.0f ? scaled : 0.0f;
                }
            }
        }
    }
}

// The reduction removed: same loads, same FMAs, no shuffle tree. A wrong-answer
// instrument that prices the 5-step warp reduction inside a 4-MAC-a-lane dot.
template <int ROWS>
__global__ void __launch_bounds__(kThreads)
ix_scores_no_reduce(const __nv_bfloat16 *__restrict__ queries,
                    const __nv_bfloat16 *__restrict__ pooled,
                    float *__restrict__ scores, int rows, int blocks,
                    int first_block, int capacity, int index_heads,
                    int index_dim, float scale) {
    const int row0 = blockIdx.y * ROWS;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const int first = blockIdx.x * scores_per_cta;
    const int limit = first + scores_per_cta;
    const int last = limit < blocks ? limit : blocks;
    for (int local = first + warp; local < last; local += kWarps) {
        const int block = first_block + local;
        const __nv_bfloat16 *key = pooled + static_cast<long long>(block) * index_dim;
        float partial[ROWS][kHeads];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int h = 0; h < kHeads; ++h) {
                partial[r][h] = 0.0f;
            }
        }
        for (int pass = 0; pass < index_dim / dims_per_warp_pass; ++pass) {
            const int dim = lane_dim(pass, lane);
            const float2 b = load_bf16_pair(key, dim);
#pragma unroll
            for (int h = 0; h < kHeads; ++h) {
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    if (row0 + r < rows) {
                        const __nv_bfloat16 *query =
                            queries +
                            (static_cast<long long>(row0 + r) * index_heads + h) *
                                index_dim;
                        const float2 a = load_bf16_pair(query, dim);
                        partial[r][h] += a.x * b.x + a.y * b.y;
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float total = 0.0f;
#pragma unroll
            for (int h = 0; h < kHeads; ++h) {
                total += partial[r][h] > 0.0f ? partial[r][h] : 0.0f;
            }
            if (lane == 0) {
                scores[static_cast<long long>(row0 + r) * capacity + local] =
                    total * scale;
            }
        }
    }
}

// ---------------------------------------------------------------------------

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

void launch_shipped() {
    const dim3 grid((kBlocks + scores_per_cta - 1) / scores_per_cta, kRows, 1);
    indexer_block_scores<<<grid, kThreads>>>(
        g_queries, g_pooled, g_scores_ref, kRows, kBlocks, 0, kCapacity, kHeads,
        kDim, 1.0f / std::sqrt(static_cast<float>(kDim)));
}

template <int ROWS, bool HOIST, bool REUSE_KEY>
void launch_ix() {
    const dim3 grid((kBlocks + scores_per_cta - 1) / scores_per_cta,
                    (kRows + ROWS - 1) / ROWS, 1);
    ix_scores<ROWS, HOIST, REUSE_KEY><<<grid, kThreads>>>(
        g_queries, g_pooled, g_scores_alt, kRows, kBlocks, 0, kCapacity, kHeads,
        kDim, 1.0f / std::sqrt(static_cast<float>(kDim)));
}

template <int ROWS>
void launch_no_reduce() {
    const dim3 grid((kBlocks + scores_per_cta - 1) / scores_per_cta,
                    (kRows + ROWS - 1) / ROWS, 1);
    ix_scores_no_reduce<ROWS><<<grid, kThreads>>>(
        g_queries, g_pooled, g_scores_alt, kRows, kBlocks, 0, kCapacity, kHeads,
        kDim, 1.0f / std::sqrt(static_cast<float>(kDim)));
}

// Counts the `scores` entries two buffers disagree on, bit for bit.
void compare(const char *name, double ms, bool expect_equal) {
    std::vector<float> ref(static_cast<size_t>(kRows) * kCapacity);
    std::vector<float> alt(ref.size());
    CHECK(cudaMemcpy(ref.data(), g_scores_ref, ref.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(alt.data(), g_scores_alt, alt.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    size_t differ = 0;
    size_t scored = 0;
    double worst = 0.0;
    for (int row = 0; row < kRows; ++row) {
        for (int block = 0; block < kBlocks; ++block) {
            const size_t at = static_cast<size_t>(row) * kCapacity + block;
            ++scored;
            if (std::memcmp(&ref[at], &alt[at], sizeof(float)) != 0) {
                ++differ;
                worst = std::max(worst, std::fabs(static_cast<double>(ref[at]) -
                                                  static_cast<double>(alt[at])));
            }
        }
    }
    std::printf("%-28s %8.3f ms  %6.2f TF  %7.1f GB key/launch  "
                "%zu of %zu differ (worst %.3g)%s\n",
                name, ms, kFlops / (ms * 1e9), kKeyBytesIfIssued / 1e9, differ,
                scored, worst,
                (expect_equal && differ != 0) ? "   <-- NOT byte-identical" : "");
}

} // namespace

int main(int argc, char **argv) {
    const int iterations = argc > 1 ? std::atoi(argv[1]) : 20;
    uint32_t state = 0x51ed270bu;

    std::vector<__nv_bfloat16> queries(static_cast<size_t>(kRows) * kHeads * kDim);
    for (size_t i = 0; i < queries.size(); ++i) {
        queries[i] = __float2bfloat16(uniform(&state));
    }
    std::vector<__nv_bfloat16> pooled(static_cast<size_t>(kBlocks) * kDim);
    for (size_t i = 0; i < pooled.size(); ++i) {
        pooled[i] = __float2bfloat16(uniform(&state));
    }

    CHECK(cudaMalloc(&g_queries, queries.size() * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&g_pooled, pooled.size() * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&g_scores_ref,
                     static_cast<size_t>(kRows) * kCapacity * sizeof(float)));
    CHECK(cudaMalloc(&g_scores_alt,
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
    std::printf("device %s, %d SMs | rows %d, blocks %d, heads %d, dim %d, "
                "threads %d\n",
                properties.name, properties.multiProcessorCount, kRows, kBlocks,
                kHeads, kDim, kThreads);
    std::printf("one launch = %.2f GFLOP; issued key %.1f GB; compulsory key "
                "%.1f MB (%.0fx)\n",
                kFlops / 1e9, kKeyBytesIfIssued / 1e9,
                kKeyBytesCompulsory / 1e6, kKeyBytesIfIssued / kKeyBytesCompulsory);
    std::printf("floor: %.2f ms at 55.73 TF, %.2f ms at the 23.3 TF f32 FFMA "
                "peak, %.1f ms if the key bytes went to HBM at 448 GB/s\n\n",
                kFlops / 55.73e12 * 1e3, kFlops / 23.3e12 * 1e3,
                kKeyBytesIfIssued / 448e9 * 1e3);

    CHECK(cudaMemset(g_scores_ref, 0, static_cast<size_t>(kRows) * kCapacity * sizeof(float)));
    launch_shipped();
    CHECK(cudaDeviceSynchronize());
    const double shipped = time_launches(launch_shipped, iterations);
    const double again = time_launches(launch_shipped, iterations);
    std::printf("%-28s %8.3f / %.3f ms  %6.2f TF  (shipped, reference)\n",
                "indexer_block_scores", shipped, again, kFlops / (shipped * 1e9));

    struct Arm {
        const char *name;
        double ms;
    };
    std::vector<Arm> arms;

    // `ROWS=1, HOIST=false` is the shipped shape through this file's own copy:
    // it must agree with the reference bit for bit.
    launch_ix<1, false, false>();
    CHECK(cudaDeviceSynchronize());
    arms.push_back({"base (shipped shape, copy)",
                    time_launches(launch_ix<1, false, false>, iterations)});
    compare(arms.back().name, arms.back().ms, true);

    launch_ix<1, true, false>();
    CHECK(cudaDeviceSynchronize());
    arms.push_back({"key hoisted across heads",
                    time_launches(launch_ix<1, true, false>, iterations)});
    compare(arms.back().name, arms.back().ms, true);

    launch_ix<2, true, false>();
    CHECK(cudaDeviceSynchronize());
    arms.push_back({"2 rows a CTA",
                    time_launches(launch_ix<2, true, false>, iterations)});
    compare(arms.back().name, arms.back().ms, true);

    launch_ix<4, true, false>();
    CHECK(cudaDeviceSynchronize());
    arms.push_back({"4 rows a CTA",
                    time_launches(launch_ix<4, true, false>, iterations)});
    compare(arms.back().name, arms.back().ms, true);

    launch_ix<8, true, false>();
    CHECK(cudaDeviceSynchronize());
    arms.push_back({"8 rows a CTA",
                    time_launches(launch_ix<8, true, false>, iterations)});
    compare(arms.back().name, arms.back().ms, true);

    launch_ix<16, true, false>();
    CHECK(cudaDeviceSynchronize());
    arms.push_back({"16 rows a CTA",
                    time_launches(launch_ix<16, true, false>, iterations)});
    compare(arms.back().name, arms.back().ms, true);

    launch_ix<4, true, true>();
    CHECK(cudaDeviceSynchronize());
    arms.push_back({"4 rows, key from one address",
                    time_launches(launch_ix<4, true, true>, iterations)});
    compare(arms.back().name, arms.back().ms, false);

    launch_no_reduce<4>();
    CHECK(cudaDeviceSynchronize());
    arms.push_back({"4 rows, reduction removed",
                    time_launches(launch_no_reduce<4>, iterations)});
    compare(arms.back().name, arms.back().ms, false);

    std::printf("\n%-28s %8s %7s %10s\n", "term", "cost ms", "share",
                "of 760.6 ms");
    for (const Arm &arm : arms) {
        const double cost = shipped - arm.ms;
        std::printf("%-28s %8.3f %6.1f%% %10.1f\n", arm.name, cost,
                    100.0 * cost / shipped, 760.58 * cost / shipped);
    }

    CHECK(cudaFree(g_queries));
    CHECK(cudaFree(g_pooled));
    CHECK(cudaFree(g_scores_ref));
    CHECK(cudaFree(g_scores_alt));
    return 0;
}
