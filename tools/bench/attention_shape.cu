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
//   count N    the gathered union's width.
//   --per-tile every m-tile iterates its **own key list** into the one gather
//              (`attn_prefill_mma_lists`), which is the engine's shipped layout:
//              16 rows select ~6,275 of the 7,846 keys a 32-row batch selects
//              between them, and the block reads only those. `--tile-list N`
//              sets the list length (`--per-tile` alone keeps all `count`), and
//              the entries are strided across the gather so the arm reads the
//              whole working set rather than a prefix of it.
//
//              The alternative - a **gathered segment per m-tile** rather than a
//              list into one - was built and measured first: 0.873 ms per 48-row
//              launch against 0.666 ms for the list at identical per-block work,
//              because three segments of 6,275 keys is 38.6 MB live at once
//              against 12.9 MB, which the L2 that has to hold it for the 12
//              heads a KV head feeds does not. That is why this bench models the
//              list and not the segment. **8,572** is the measured mean at the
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
// Selection model (`--select`, `--hot`): keys each row selects, and how many of
// them every row selects. Zero keeps the all-ones mask the shape bench has
// always used, which is the arithmetic upper bound (no masked-out work at all).
int g_select = 0;
int g_hot = 0;
// Whether every m-tile reads its own `count`-row segment of the gather
// (`attn_prefill_mma`'s `tile_stride`), which is the engine's shipped layout.
// Off: one shared gather, the shape that layout replaced.
bool g_per_tile = false;
int g_tile_list = 0;
int g_tile_stride = 0;
int *g_tile_slots = nullptr;
bool g_compact_check = false;
const char *g_dump_path = nullptr;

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
    if (g_tile_slots != nullptr) {
        attn_prefill_mma_lists<<<dim3(g_heads, row_blocks, 1), mma_threads>>>(
            g_queries, g_gathered_k, g_gathered_v, g_index, g_positions, g_mask,
            g_out, g_rows, g_heads, kKvHeads, kHeadDim, g_count, scale,
            g_violations, g_tile_stride, g_tile_slots);
        return;
    }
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

/// One problem the kernel can be handed: a union of `count` gathered rows, the
/// token position of each, and the per-row bitmap over it. K and V are indexed
/// by **slot**, not by `index`, so a compacted problem carries its own compacted
/// K and V - that is what the engine's gather kernel writes.
struct Problem {
    std::vector<__nv_bfloat16> queries;
    std::vector<__nv_bfloat16> gathered_k;
    std::vector<__nv_bfloat16> gathered_v;
    std::vector<int> index;
    std::vector<int> positions;
    std::vector<unsigned int> mask;
    int rows = 0;
    int count = 0;
};

/// Deterministic hash of a (row, key) pair, used only to decide selection.
bool selected_pair(uint32_t row, uint32_t key, uint32_t threshold) {
    uint32_t x = row * 0x9e3779b9u ^ key * 0x85ebca6bu;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x < threshold;
}

/// The engine's shape as one problem: `rows` query rows over a union of
/// `count` gathered keys, each row selecting `g_hot` keys every row selects plus
/// a scattered share of the rest.
Problem build_problem(int rows, int count, size_t kv_dim, size_t width) {
    Problem problem;
    problem.rows = rows;
    problem.count = count;
    problem.queries.resize(static_cast<size_t>(rows) * width);
    problem.gathered_k.resize(static_cast<size_t>(count) * kv_dim);
    problem.gathered_v.resize(static_cast<size_t>(count) * kv_dim);
    problem.index.resize(static_cast<size_t>(count));
    problem.positions.resize(static_cast<size_t>(rows));
    const size_t mask_words = (static_cast<size_t>(count) + 31) / 32;
    problem.mask.assign(static_cast<size_t>(rows) * mask_words, 0u);
    uint32_t seed = 0x9e3779b9u;
    for (size_t i = 0; i < problem.queries.size(); ++i) problem.queries[i] = host_bf16(&seed);
    for (size_t i = 0; i < problem.gathered_k.size(); ++i) problem.gathered_k[i] = host_bf16(&seed);
    for (size_t i = 0; i < problem.gathered_v.size(); ++i) problem.gathered_v[i] = host_bf16(&seed);
    for (int slot = 0; slot < count; ++slot) {
        problem.index[static_cast<size_t>(slot)] = slot;
    }
    for (int row = 0; row < rows; ++row) {
        problem.positions[static_cast<size_t>(row)] = count + row;
    }
    const uint32_t cold = static_cast<uint32_t>(count) > static_cast<uint32_t>(g_hot)
        ? static_cast<uint32_t>(count - g_hot)
        : 0u;
    const uint32_t wanted = g_select > g_hot
        ? static_cast<uint32_t>(g_select - g_hot)
        : 0u;
    const uint32_t threshold = cold == 0 ? 0u
        : static_cast<uint32_t>((static_cast<double>(wanted) / cold) * 4294967296.0);
    for (int row = 0; row < rows; ++row) {
        unsigned int* row_mask = &problem.mask[static_cast<size_t>(row) * mask_words];
        for (int slot = 0; slot < count; ++slot) {
            const bool keep = g_select == 0 || slot < g_hot ||
                selected_pair(static_cast<uint32_t>(row), static_cast<uint32_t>(slot), threshold);
            if (keep) row_mask[static_cast<size_t>(slot) / 32] |= 1u << (slot % 32);
        }
    }
    return problem;
}

/// Uploads one problem, launches the shipped kernel `iterations` times at
/// `grid(heads, rows / 16)`, and returns the output (rows x heads x 256).
std::vector<__nv_bfloat16> run_problem(
    const Problem& problem, size_t width, size_t kv_dim, int iterations, double* ms_out) {
    __nv_bfloat16 *queries = nullptr, *gathered_k = nullptr, *gathered_v = nullptr;
    __nv_bfloat16* out = nullptr;
    int *index = nullptr, *positions = nullptr, *violations = nullptr;
    unsigned int* mask = nullptr;
    std::vector<__nv_bfloat16> result(problem.queries.size());
    CHECK(cudaMalloc(&queries, problem.queries.size() * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&gathered_k, problem.gathered_k.size() * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&gathered_v, problem.gathered_v.size() * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&out, result.size() * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&index, problem.index.size() * sizeof(int)));
    CHECK(cudaMalloc(&positions, problem.positions.size() * sizeof(int)));
    CHECK(cudaMalloc(&mask, problem.mask.size() * sizeof(unsigned int)));
    CHECK(cudaMalloc(&violations, sizeof(int)));
    CHECK(cudaMemcpy(queries, problem.queries.data(),
                     problem.queries.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(gathered_k, problem.gathered_k.data(),
                     problem.gathered_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(gathered_v, problem.gathered_v.data(),
                     problem.gathered_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(index, problem.index.data(), problem.index.size() * sizeof(int),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(positions, problem.positions.data(), problem.positions.size() * sizeof(int),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(mask, problem.mask.data(), problem.mask.size() * sizeof(unsigned int),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemset(violations, 0, sizeof(int)));
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    const int row_blocks = problem.rows / mma_rows;
    auto launch = [&]() {
        attn_prefill_mma<<<dim3(g_heads, row_blocks, 1), mma_threads>>>(
            queries, gathered_k, gathered_v, index, positions, mask, out,
            problem.rows, g_heads, kKvHeads, kHeadDim, problem.count, scale,
            violations);
    };
    launch();
    CHECK(cudaDeviceSynchronize());
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    CHECK(cudaEventRecord(start));
    for (int iteration = 0; iteration < iterations; ++iteration) launch();
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float total = 0.0f;
    CHECK(cudaEventElapsedTime(&total, start, stop));
    *ms_out = total / iterations;
    CHECK(cudaMemcpy(result.data(), out, result.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyDeviceToHost));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(queries));
    CHECK(cudaFree(gathered_k));
    CHECK(cudaFree(gathered_v));
    CHECK(cudaFree(out));
    CHECK(cudaFree(index));
    CHECK(cudaFree(positions));
    CHECK(cudaFree(mask));
    CHECK(cudaFree(violations));
    return result;
}

/// The per-m-tile union arm: does filtering the union down to the keys **any of
/// the 16 rows of one m-tile** selected change the kernel's output, and what
/// does it save?
///
/// The keys it removes have weight exactly 0 for every row of the tile (`exp(-inf)
/// = 0`), so their PV products are exact zeros and their softmax contribution is
/// exact nothing. What the filter *does* change is which 64-key tile each
/// surviving key lands in, so this compares the two outputs value by value, not
/// by tolerance: if it differs by a bit, the reduction order is load-bearing and
/// the arm is an arithmetic change.
int compact_check(size_t kv_dim, size_t width) {
    const double density_row = static_cast<double>(g_select) / g_count;
    std::printf("selection model: %d rows, union %d, each row selects %d (%.1f %%), "
                "%d of them hot (every row)\n",
                g_rows, g_count, g_select, 100.0 * density_row, g_hot);
    const Problem full = build_problem(g_rows, g_count, kv_dim, width);
    double ms_full = 0.0;
    const std::vector<__nv_bfloat16> out_full = run_problem(full, width, kv_dim, 20, &ms_full);
    const size_t mask_words = (static_cast<size_t>(g_count) + 31) / 32;
    std::printf("full union, %d rows, %d blocks: %.4f ms a launch\n",
                g_rows, g_heads * (g_rows / mma_rows), ms_full);
    for (int tile = 0; tile < g_rows / mma_rows; ++tile) {
        const int first_row = tile * mma_rows;
        std::vector<int> keep;
        keep.reserve(static_cast<size_t>(g_count));
        for (int slot = 0; slot < g_count; ++slot) {
            bool used = false;
            for (int row = first_row; row < first_row + mma_rows && !used; ++row) {
                const unsigned int* row_mask =
                    &full.mask[static_cast<size_t>(row) * mask_words];
                used = ((row_mask[static_cast<size_t>(slot) / 32] >> (slot % 32)) & 1u) != 0u;
            }
            if (used) keep.push_back(slot);
        }
        const int count = static_cast<int>(keep.size());
        const size_t words = (static_cast<size_t>(count) + 31) / 32;
        Problem compact;
        compact.rows = mma_rows;
        compact.count = count;
        compact.queries.assign(
            full.queries.begin() + static_cast<long>(first_row * width),
            full.queries.begin() + static_cast<long>((first_row + mma_rows) * width));
        compact.positions.assign(
            full.positions.begin() + first_row, full.positions.begin() + first_row + mma_rows);
        compact.index.resize(static_cast<size_t>(count));
        compact.gathered_k.resize(static_cast<size_t>(count) * kv_dim);
        compact.gathered_v.resize(static_cast<size_t>(count) * kv_dim);
        compact.mask.assign(static_cast<size_t>(mma_rows) * words, 0u);
        for (int slot = 0; slot < count; ++slot) {
            const int source = keep[static_cast<size_t>(slot)];
            compact.index[static_cast<size_t>(slot)] = full.index[static_cast<size_t>(source)];
            std::memcpy(&compact.gathered_k[static_cast<size_t>(slot) * kv_dim],
                        &full.gathered_k[static_cast<size_t>(source) * kv_dim], kv_dim * 2);
            std::memcpy(&compact.gathered_v[static_cast<size_t>(slot) * kv_dim],
                        &full.gathered_v[static_cast<size_t>(source) * kv_dim], kv_dim * 2);
        }
        for (int row = 0; row < mma_rows; ++row) {
            const unsigned int* source =
                &full.mask[static_cast<size_t>(first_row + row) * mask_words];
            unsigned int* target = &compact.mask[static_cast<size_t>(row) * words];
            for (int slot = 0; slot < count; ++slot) {
                const int at = keep[static_cast<size_t>(slot)];
                if (((source[static_cast<size_t>(at) / 32] >> (at % 32)) & 1u) != 0u) {
                    target[static_cast<size_t>(slot) / 32] |= 1u << (slot % 32);
                }
            }
        }
        double ms_compact = 0.0;
        const std::vector<__nv_bfloat16> out_compact =
            run_problem(compact, width, kv_dim, 20, &ms_compact);
        // The control at the **same grid**: this m-tile's 16 rows over the full
        // union, 24 blocks, so the timing difference is the work and not the
        // launch granularity.
        Problem plain;
        plain.rows = mma_rows;
        plain.count = g_count;
        plain.queries = compact.queries;
        plain.positions = compact.positions;
        plain.index = full.index;
        plain.gathered_k = full.gathered_k;
        plain.gathered_v = full.gathered_v;
        plain.mask.assign(full.mask.begin() + static_cast<long>(first_row * mask_words),
                          full.mask.begin() + static_cast<long>((first_row + mma_rows) * mask_words));
        double ms_plain = 0.0;
        const std::vector<__nv_bfloat16> out_plain =
            run_problem(plain, width, kv_dim, 20, &ms_plain);
        const size_t base = static_cast<size_t>(first_row) * width;
        size_t differing = 0;
        float worst = 0.0f;
        for (size_t index = 0; index < out_compact.size(); ++index) {
            const __nv_bfloat16 a = out_full[base + index];
            const __nv_bfloat16 b = out_compact[index];
            if (std::memcmp(&a, &b, sizeof(a)) != 0) {
                ++differing;
                const float delta =
                    std::fabs(__bfloat162float(a) - __bfloat162float(b));
                if (delta > worst) worst = delta;
            }
        }
        std::printf(
            "m-tile %d: union %d -> %d (%.2fx less issued work), 16 rows at 24 blocks "
            "%.4f -> %.4f ms (%.1f %%), %zu of %zu values differ (worst |d| %.3e)\n",
            tile, g_count, count, static_cast<double>(g_count) / count, ms_plain, ms_compact,
            100.0 * (ms_compact - ms_plain) / ms_plain, differing, out_compact.size(),
            static_cast<double>(worst));
        if (out_plain.size() != out_compact.size()) return 3;
    }
    return 0;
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
        } else if (std::strcmp(argv[index], "--select") == 0 && index + 1 < argc) {
            g_select = std::atoi(argv[++index]);
        } else if (std::strcmp(argv[index], "--hot") == 0 && index + 1 < argc) {
            g_hot = std::atoi(argv[++index]);
        } else if (std::strcmp(argv[index], "--per-tile") == 0) {
            // One key list per m-tile: the engine's shipped layout.
            g_per_tile = true;
        } else if (std::strcmp(argv[index], "--tile-list") == 0 && index + 1 < argc) {
            g_tile_list = std::atoi(argv[++index]);
            g_per_tile = true;
        } else if (std::strcmp(argv[index], "--compact-check") == 0) {
            g_compact_check = true;
        } else if (std::strcmp(argv[index], "--dump") == 0 && index + 1 < argc) {
            g_dump_path = argv[++index];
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
    if (g_compact_check) {
        return compact_check(kv_dim, width);
    }
    // `--dump PATH`: one realistic problem, built from the fixed seed, run once
    // and written out raw. Two builds of the kernel fed the same bytes and
    // compared value by value is the exactness gate for a pure shape change -
    // it is the arm that decided the compaction question, and the control it
    // needs is the *same* build run twice (which must be 0 of N).
    if (g_dump_path != nullptr) {
        const Problem problem = build_problem(g_rows, g_count, kv_dim, width);
        double ms = 0.0;
        const std::vector<__nv_bfloat16> result = run_problem(problem, width, kv_dim, 5, &ms);
        unsigned long long digest = 0xcbf29ce484222325ull;
        for (size_t at = 0; at < result.size(); ++at) {
            const unsigned char *bytes = reinterpret_cast<const unsigned char *>(&result[at]);
            for (int byte = 0; byte < 2; ++byte) {
                digest = (digest ^ bytes[byte]) * 0x100000001b3ull;
            }
        }
        FILE *file = std::fopen(g_dump_path, "wb");
        if (file == nullptr) {
            std::fprintf(stderr, "attention-shape: cannot open %s\n", g_dump_path);
            return 4;
        }
        std::fwrite(result.data(), sizeof(result[0]), result.size(), file);
        std::fclose(file);
        std::printf("dump rows=%d count=%d selected=%d warps=%d: %zu values, %.4f ms, "
                    "digest %016llx -> %s\n",
                    g_rows, g_count, g_select, mma_warps, result.size(), ms, digest,
                    g_dump_path);
        return 0;
    }
    const size_t mask_words = (static_cast<size_t>(g_count) + 31) / 32;
    // One gather, and - with `--per-tile` - one key list per m-tile into it.
    const int tiles = static_cast<int>(g_rows / mma_rows);
    if (g_per_tile) {
        g_tile_stride = g_tile_list > 0 && g_tile_list < g_count ? g_tile_list : g_count;
    }
    std::vector<__nv_bfloat16> queries(static_cast<size_t>(g_rows) * width);
    std::vector<__nv_bfloat16> gathered_k(static_cast<size_t>(g_count) * kv_dim);
    std::vector<__nv_bfloat16> gathered_v(static_cast<size_t>(g_count) * kv_dim);
    std::vector<int> index(static_cast<size_t>(g_count));
    std::vector<int> tile_slots(g_per_tile
        ? static_cast<size_t>(g_tile_stride) * static_cast<size_t>(tiles)
        : 0);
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
    for (size_t slot = 0; slot < index.size(); ++slot) {
        index[slot] = static_cast<int>(slot);
    }
    // Each tile's list is strided across the whole gather, so an arm with a
    // short list reads the same working set the engine's scattered selection
    // does rather than a compacted prefix of it.
    for (int tile = 0; tile < tiles; ++tile) {
        for (int item = 0; item < g_tile_stride; ++item) {
            const long long slot = static_cast<long long>(item) * g_count / g_tile_stride;
            tile_slots[static_cast<size_t>(tile) * g_tile_stride + item] =
                static_cast<int>(slot);
        }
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
    if (g_per_tile) {
        CHECK(cudaMalloc(&g_tile_slots, tile_slots.size() * sizeof(int)));
        CHECK(cudaMemcpy(g_tile_slots, tile_slots.data(),
                         tile_slots.size() * sizeof(int), cudaMemcpyHostToDevice));
    }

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
