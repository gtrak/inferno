// The **GDN projections**, priced at the shapes and token count the engine
// actually launches: `gemv_q8_rows_mma32_batched` (BF16 out) and its
// `gemv_q8_quantize_rows_bf16` plane, three times a layer-slice.
//
// The region is 1,611.60 ms of rank-summed device time (`.agents/tasks/
// compute-gap.md` §"The projections, 2026-12-15"), 88 % of it the tile. The one
// defect class the QSA lane found in the sibling (`q8HeadPlane`: an activation
// plane quantised once per output tile instead of once per plane) has a GDN
// analogue, and this harness prices it before anything is built (rule 14):
//
//   per layer-slice the four input projections and the out projection are
//     qkv  n 10,240  k 2,560   <- plane A (`stream_bf16`, k 2,560)
//     z    n  6,144  k 2,560   <- plane A, the *same* rows and the same k
//     out  n  2,560  k 6,144   <- plane B (`gdn_normed`)
//   so qkv and z quantise one plane twice. `share` is that hoist and nothing
//   else: one quantiser launch for the two, byte-identical by construction.
//
//   nvcc -arch=sm_120a -gencode arch=compute_120a,code=sm_120a \
//        -D__CUDA_ARCH_SPECIFIC__=1 -O3 -o gemv_gdn_projections \
//        gemv_gdn_projections.cu
//   tools/gpu-lock.sh ./gemv_gdn_projections ship 20
//   tools/gpu-lock.sh ./gemv_gdn_projections share 20
//   tools/gpu-lock.sh ./gemv_gdn_projections foldfree 20   (-400 ms Sigma:
//       the per-row scale layout, the per-row quantiser and the fold-free
//       tile; it changes arithmetic, so its arm is a KLD number, not a digest)
//   tools/gpu-lock.sh ./gemv_gdn_projections ship 1 --dump /tmp/a.bf16
//   tools/gpu-lock.sh ./gemv_gdn_projections share 1 --dump /tmp/b.bf16
//   cmp /tmp/a.bf16 /tmp/b.bf16
//
// The shapes are the checkpoint's (`config.zig`'s `json_config`: hidden 2,560,
// `linear_num_key_heads` 16 x 128, `linear_num_value_heads` 48 x 128, so
// `conv_dim` 10,240 and `value_dim` 6,144), and the token count is the
// micro-batch the forward runs them at, 4,096.

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

// Relative, so the harness reads the kernels of the tree it lives in and a
// worktree lane measures its own edits rather than the main tree's.
#include "../../core/src/kernels/gemv.cu"

namespace {

/// The checkpoint's projections, in the order the block launches them.
struct Shape {
    const char *name;
    int n;
    int k;
};

constexpr Shape kShapes[3] = {
    {"in_proj_qkv", 10240, 2560},
    {"in_proj_z", 6144, 2560},
    {"out_proj", 2560, 6144},
};
constexpr int kShapeCount = 3;

int g_tokens = 4096;

/// The **fold-free** arm: `dense_int8.foldfreeEnabled()`'s layout, i.e. one
/// FP32 weight scale per output row and one per activation row, accumulated in
/// one int32 and folded once. It changes the dense weights' arithmetic; the
/// bench prices the tile, the KLD arm decides whether it ships.
bool g_foldfree = false;

/// The **blocked-fold** arm: one scale per `g_block` contracted elements on both
/// operands, so the epilogue folds every `g_block / 32` stages. 0 is off (the
/// shipped per-32 grid, or the fold-free arm above when that switch is set).
int g_block = 0;

int8_t *g_w[kShapeCount];
float *g_w_scale[kShapeCount];
__nv_bfloat16 *g_x[2];      // plane A's source rows (k 2,560), plane B's (k 6,144)
int8_t *g_plane[2];         // the quantised codes of each plane
float *g_plane_scale[2];    // and their per-32-block scales
__nv_bfloat16 *g_y[kShapeCount];

// Which activation plane each launch reads: qkv and z share the k = 2,560 one.
constexpr int kPlaneOf[kShapeCount] = {0, 0, 1};

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "gdn: line %d %s: %s\n", line, what,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}

#define CHECK(call) check((call), #call, __LINE__)

void launch_quantize(int plane) {
    const int k = kShapes[plane == 0 ? 0 : 2].k;
    if (g_block > 0) {
        const int units = g_tokens * (k / g_block);
        gemv_q8_quantize_rows_blocked_bf16<<<(units + q8_quantize_warps - 1) /
                                                 q8_quantize_warps,
                                             q8_quantize_threads>>>(
            g_x[plane], g_plane[plane], g_plane_scale[plane], k, g_tokens,
            g_block);
        return;
    }
    if (g_foldfree) {
        gemv_q8_quantize_rows_foldfree_bf16<<<g_tokens, q8_quantize_threads>>>(
            g_x[plane], g_plane[plane], g_plane_scale[plane], k, g_tokens);
        return;
    }
    const int blocks_per_row = k / q8_block_elems;
    const int groups = blocks_per_row / q8_quantize_warps;
    gemv_q8_quantize_rows_bf16<<<g_tokens * groups, q8_quantize_threads>>>(
        g_x[plane], g_plane[plane], g_plane_scale[plane], k, g_tokens);
}

void launch_tile(int shape) {
    const Shape &s = kShapes[shape];
    const int plane = kPlaneOf[shape];
    const dim3 grid(s.n / q8_mma_rows, g_tokens / q8_mma_tokens, 1);
    if (g_block > 0) {
        switch (g_block / 32) {
            case 1:
                gemv_q8_rows_blocked1_batched<<<grid, q8_mma_threads>>>(
                    g_w[shape], g_w_scale[shape], g_plane[plane],
                    g_plane_scale[plane], g_y[shape], s.n, s.k, g_tokens,
                    nullptr, nullptr, s.n);
                break;
            case 2:
                gemv_q8_rows_blocked2_batched<<<grid, q8_mma_threads>>>(
                    g_w[shape], g_w_scale[shape], g_plane[plane],
                    g_plane_scale[plane], g_y[shape], s.n, s.k, g_tokens,
                    nullptr, nullptr, s.n);
                break;
            case 4:
                gemv_q8_rows_blocked4_batched<<<grid, q8_mma_threads>>>(
                    g_w[shape], g_w_scale[shape], g_plane[plane],
                    g_plane_scale[plane], g_y[shape], s.n, s.k, g_tokens,
                    nullptr, nullptr, s.n);
                break;
            default:
                gemv_q8_rows_blocked8_batched<<<grid, q8_mma_threads>>>(
                    g_w[shape], g_w_scale[shape], g_plane[plane],
                    g_plane_scale[plane], g_y[shape], s.n, s.k, g_tokens,
                    nullptr, nullptr, s.n);
                break;
        }
        return;
    }
    if (g_foldfree) {
        gemv_q8_rows_foldfree_batched<<<grid, q8_mma_threads>>>(
            g_w[shape], g_w_scale[shape], g_plane[plane], g_plane_scale[plane],
            g_y[shape], s.n, s.k, g_tokens, nullptr, nullptr, s.n);
        return;
    }
    gemv_q8_rows_mma32_batched<<<grid, q8_mma_threads>>>(
        g_w[shape], g_w_scale[shape], g_plane[plane], g_plane_scale[plane],
        g_y[shape], s.n, s.k, g_tokens, nullptr, nullptr, s.n);
}

/// One layer-slice with the plane quantised **per launch** - the shipped form
/// (`launchQ8Bf16Staged`, once per `projectBf16Rows`).
void launch_staged() {
    for (int shape = 0; shape < kShapeCount; ++shape) {
        launch_quantize(kPlaneOf[shape]);
        launch_tile(shape);
    }
}

/// The same three products with the shared plane quantised once. Byte-identical
/// outputs; one fewer quantiser launch.
void launch_shared() {
    launch_quantize(0);
    launch_tile(0);
    launch_tile(1);
    launch_quantize(1);
    launch_tile(2);
}

/// Milliseconds of one call of `launcher`, warm-up excluded.
template <typename Launcher>
double time_launches(Launcher launcher, int iterations) {
    cudaEvent_t start{}, stop{};
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    for (int warm = 0; warm < 3; ++warm) {
        launcher();
    }
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaEventRecord(start));
    for (int iteration = 0; iteration < iterations; ++iteration) {
        launcher();
    }
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return ms / iterations;
}

}  // namespace

int main(int argc, char **argv) {
    int iterations = 20;
    bool share = false;
    const char *dump = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            dump = argv[++i];
        } else if (std::strcmp(argv[i], "blocked") == 0) {
            share = true;
        } else if (std::strcmp(argv[i], "--block") == 0 && i + 1 < argc) {
            g_block = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "foldfree") == 0) {
            share = true;
            g_foldfree = true;
        } else if (std::strcmp(argv[i], "share") == 0) {
            share = true;
        } else if (std::strcmp(argv[i], "ship") == 0) {
            share = false;
        } else if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            g_tokens = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--iterations") == 0 && i + 1 < argc) {
            iterations = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--help") == 0) {
            std::printf("gdn: [ship|share] [iterations] [--tokens N] [--dump "
                        "FILE] [--iterations N]\n");
            return 0;
        } else {
            const int value = std::atoi(argv[i]);
            if (value <= 0) {
                std::fprintf(stderr, "gdn: unknown argument %s\n", argv[i]);
                return 2;
            }
            iterations = value;
        }
    }
    if (g_tokens % q8_mma_tokens != 0) {
        std::fprintf(stderr, "gdn: %d tokens is not a whole number of %d-row "
                             "tiles\n", g_tokens, q8_mma_tokens);
        return 2;
    }

    uint32_t seed = 0x9e3779b9u;
    auto next = [&seed]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return static_cast<float>(seed >> 8) * (1.0f / 16777216.0f) - 0.5f;
    };
    for (int shape = 0; shape < kShapeCount; ++shape) {
        const Shape &s = kShapes[shape];
        const int scale_columns = g_block > 0 ? s.k / g_block : s.k / q8_block_elems;
        const size_t scale_words = static_cast<size_t>(s.n) * scale_columns;
        CHECK(cudaMalloc(&g_w[shape], static_cast<size_t>(s.n) * s.k));
        CHECK(cudaMalloc(&g_w_scale[shape], scale_words * sizeof(float)));
        CHECK(cudaMalloc(&g_y[shape],
                         static_cast<size_t>(g_tokens) * s.n * sizeof(__nv_bfloat16)));
        std::vector<int8_t> weights(static_cast<size_t>(s.n) * s.k);
        std::vector<float> scales(scale_words);
        for (auto &value : weights) {
            value = static_cast<int8_t>(static_cast<int>(next() * 200.0f));
        }
        for (auto &value : scales) {
            value = 0.01f + 0.001f * next();
        }
        CHECK(cudaMemcpy(g_w[shape], weights.data(), weights.size(),
                         cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(g_w_scale[shape], scales.data(),
                         scale_words * sizeof(float), cudaMemcpyHostToDevice));
    }
    for (int plane = 0; plane < 2; ++plane) {
        const int k = kShapes[plane == 0 ? 0 : 2].k;
        const int scale_columns = g_block > 0 ? k / g_block : k / q8_block_elems;
        const size_t scale_words = static_cast<size_t>(g_tokens) * scale_columns;
        CHECK(cudaMalloc(&g_x[plane],
                         static_cast<size_t>(g_tokens) * k * sizeof(__nv_bfloat16)));
        CHECK(cudaMalloc(&g_plane[plane], static_cast<size_t>(g_tokens) * k));
        CHECK(cudaMalloc(&g_plane_scale[plane], scale_words * sizeof(float)));
        std::vector<__nv_bfloat16> source(static_cast<size_t>(g_tokens) * k);
        for (auto &value : source) {
            value = __float2bfloat16(next() * 6.0f);
        }
        CHECK(cudaMemcpy(g_x[plane], source.data(),
                         source.size() * sizeof(__nv_bfloat16),
                         cudaMemcpyHostToDevice));
    }

    std::printf("GDN projections: %d tokens, %s\n", g_tokens,
                g_block > 0
                    ? "blocked fold (one scale a block, a fold a block)"
                : g_foldfree ? "foldfree (per-row scale, one fold)"
                             : (share ? "share (one quantise for qkv+z)"
                                      : "ship (one quantise a launch)"));
    if (g_block > 0) {
        std::printf("  fold every %d elements (%d stages), %d scales a row\n",
                    g_block, g_block / 32, kShapes[0].k / g_block);
    }

    // Each launch on its own, so the 432-launch sum can be checked against the
    // engine's recorded figure rather than assumed from it.
    double quantize_sum = 0.0;
    double tile_sum = 0.0;
    for (int shape = 0; shape < kShapeCount; ++shape) {
        const int plane = kPlaneOf[shape];
        const double quantize = time_launches([plane]() { launch_quantize(plane); }, iterations);
        const double tile = time_launches([shape]() { launch_tile(shape); }, iterations);
        const double gflop = 2.0 * kShapes[shape].n * kShapes[shape].k * g_tokens / 1e9;
        std::printf("  %-12s n %5d k %d  quantise %7.3f ms   tile %7.3f ms  "
                    "%6.2f TFLOP/s  %5.1f %% of 219.37\n",
                    kShapes[shape].name, kShapes[shape].n, kShapes[shape].k,
                    quantize, tile, gflop / tile,
                    100.0 * (gflop / tile) / 219.37);
        quantize_sum += quantize * (share && shape == 1 ? 0 : 1);
        tile_sum += tile;
    }

    const double layer = time_launches(share ? launch_shared : launch_staged, iterations);
    double region_gflop = 0.0;
    for (int shape = 0; shape < kShapeCount; ++shape) {
        region_gflop += 2.0 * kShapes[shape].n * kShapes[shape].k * g_tokens / 1e9;
    }
    std::printf("layer-slice: %7.3f ms of tile + %7.3f ms of quantiser = %7.3f ms "
                "launched (%6.2f TFLOP/s on the tile)\n",
                tile_sum, quantize_sum, layer, region_gflop / tile_sum);
    // 36 linear layers x 4 micro-batches of a 16,384-token chunk: the 432 tile
    // launches the engine records.
    std::printf("forward: 144 layer-slices, 432 tile launches = %8.1f ms of tile, "
                "%6.1f ms of quantiser, %8.1f ms of region\n",
                tile_sum * 144.0, quantize_sum * 144.0, layer * 144.0);

    if (dump != nullptr) {
        for (int shape = 0; shape < kShapeCount; ++shape) {
            CHECK(cudaMemset(g_y[shape], 0,
                             static_cast<size_t>(g_tokens) * kShapes[shape].n *
                                 sizeof(__nv_bfloat16)));
        }
        (share ? launch_shared : launch_staged)();
        CHECK(cudaDeviceSynchronize());
        FILE *file = std::fopen(dump, "wb");
        if (file == nullptr) {
            std::fprintf(stderr, "gdn: cannot write %s\n", dump);
            return 1;
        }
        size_t words = 0;
        for (int shape = 0; shape < kShapeCount; ++shape) {
            const size_t count = static_cast<size_t>(g_tokens) * kShapes[shape].n;
            std::vector<__nv_bfloat16> got(count);
            CHECK(cudaMemcpy(got.data(), g_y[shape],
                             count * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToHost));
            std::fwrite(got.data(), sizeof(__nv_bfloat16), count, file);
            words += count;
        }
        std::fclose(file);
        std::printf("dumped %zu bf16 words to %s\n", words, dump);
    }
    return 0;
}
