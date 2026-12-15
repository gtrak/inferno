// The routed activation quantiser, priced in the three terms that could make it
// worth changing: the per-launch tail, the gathered read, and the 10x redundancy
// of quantising a token's row once per expert it routes to.
//
// The question, in one line. `moe_quantize_gathered_f32` is 5,189 launches and
// 326.7 ms of a 16,384-token forward (63 us a launch, 2.1 % of cluster device),
// and the obvious reading - three launches an entry, so the launches are the
// cost - has never been separated from the work. This bench separates them on
// the shipped kernel at the engine's own shape, and prices the one alternative
// the ledger's bucket inventory named: quantise each token row **once** into a
// token-major fragment and gather rows out of it per entry.
//
//   entry        one launch, `kEntryRows` gathered rows: the engine's entry
//   merged      13 entries' rows in **one** launch -> the same work per entry
//                with no launch boundaries; `entry - merged/13` is the tail
//   merged52    the same over 52 entries, so the tail estimate is not an
//                artefact of the merge factor
//   slice        the whole 4,096-token plane quantised once, 256 tiles: what
//                the redundancy costs if a row is quantised once and not ten
//                times
//   entry-cold   `entry` against a plane 4x the L2, rotated every launch, so
//                every gathered read misses; the bracket on the memory term
//   copy-*      the frag gather that would replace the quantiser's row reads:
//                an 8 B copy per (row, k block) out of the token-major fragment,
//                byte-identical by construction (it moves words, nothing else)
//
// Everything runs the shipped kernels from `kernels/moe.cu` - the copy arm being
// the one new kernel, kept here because it is a proposal and not the engine.
//
// Build: nvcc -gencode arch=compute_120a,code=sm_120a -O3 -std=c++17 \
//            -o /tmp/moe-quantize-shape tools/bench/moe_quantize_shape.cu
//   (`-arch=sm_120a` emits compute_120.ptx, and ptxas then rejects every
//   block-scaled form in `moe.cu`.)
// Run  : tools/gpu-lock.sh /tmp/moe-quantize-shape [samples] [iterations]

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#include "../../core/src/kernels/moe.cu"

namespace {

constexpr int kHidden = 2560;
// A 4,096-token walk slice: the engine's `stream_in` for one layer-slice, and
// 41.9 MB of f32 - just over this part's 32 MB L2, which is why the repeated
// gathered read is not free.
constexpr int kTokens = 4096;
// Gathered rows one schedule entry covers, from the engine's measured 54.4
// blocks an entry (`moe_routed_entry.cu`'s calibration): 54.4 x 32 = 1,741,
// rounded up to a tile boundary.
constexpr int kEntryRows = 1744;
constexpr int kEntryTiles = kEntryRows / omma_m;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "moe-quantize-shape: line %d %s: %s\n", line, what,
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

template <typename T>
T *deviceBytes(size_t bytes) {
    void *pointer = nullptr;
    CHECK(cudaMalloc(&pointer, bytes));
    CHECK(cudaMemset(pointer, 0, bytes));
    return static_cast<T *>(pointer);
}

template <typename T>
T *deviceElements(size_t elements) {
    return deviceBytes<T>(elements * sizeof(T));
}

// Fragment words one (rows, k) plane occupies, per `pack_nvfp4`: one 128-word
// fragment tile per (16 rows, 64 K), `terms` of them per K window.
size_t fragmentWords(int rows, int k_cols, int terms) {
    const size_t tiles = static_cast<size_t>(rows / omma_m) * (k_cols / omma_k);
    return tiles * warp_size * omma_a_words * static_cast<size_t>(terms);
}

size_t scaleWords(int rows, int k_cols, int terms) {
    const size_t tiles = static_cast<size_t>(rows / omma_m) * (k_cols / omma_k);
    return tiles * warp_size * static_cast<size_t>(terms);
}

// Milliseconds one launch takes, as the median of `samples` event pairs over
// `iterations` launches each.
template <typename Launch>
double timeLaunch(Launch launch, int samples, int iterations) {
    for (int warm = 0; warm < 5; ++warm) {
        launch();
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
            launch();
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

// The token-major fragment gather: one warp a (16-row tile, 64-K window), two
// steps of 32 lanes, an 8 B word pair a (row, k block).
//
// This is `write_fragment`'s addressing with the source's (lane, reg) computed
// from the **token** row and the destination's from the **gathered** row, so the
// output fragment is the one `moe_quantize_gathered_f32` writes, byte for byte:
// it moves the quantised words, it does not touch them.
extern "C" __global__ void __launch_bounds__(warp_size)
moe_gather_frag(const uint32_t *__restrict__ source_frag,
                const uint32_t *__restrict__ source_scale,
                const uint32_t *__restrict__ row_index, int k_cols, int terms,
                uint32_t *__restrict__ frag, uint32_t *__restrict__ scale_frag) {
    const int lane = threadIdx.x;
    const int k_tile = blockIdx.x;
    const int m_tile = blockIdx.y;
    const int k_tiles = k_cols / omma_k;
    const int source_tile_words = warp_size * omma_a_words;
    const int tile_index = m_tile * k_tiles + k_tile;
    for (int step = 0; step < 2; ++step) {
        const int block = lane + step * warp_size;
        const int row = block / nvfp4_scale_bytes;
        const int k_block = block % nvfp4_scale_bytes;
        const uint32_t token = row_index[m_tile * omma_m + row];
        const bool live = token != row_invalid;
        for (int term = 0; term < terms; ++term) {
            uint32_t words[2] = {0u, 0u};
            uint32_t scale_byte = e4m3_encode(1.f);
            if (live) {
                // The token's own slot in the token-major fragment: its 16-row
                // tile, its (row % 8, k block % 2) lane and its
                // (row / 8, k block / 2) register.
                const int64_t source_tile =
                    static_cast<int64_t>(token / omma_m) * k_tiles * terms +
                    static_cast<int64_t>(k_tile) * terms + term;
                const int source_lane = 4 * (token % 8) + 2 * (k_block % 2);
                const int source_reg = (k_block / 2) * 2 + ((token % 16) / 8);
                const uint32_t *source = source_frag +
                    source_tile * source_tile_words + source_lane * omma_a_words +
                    source_reg;
                words[0] = source[0];
                words[1] = source[omma_a_words];
                // `write_fragment`'s scale word holds four bytes, one a k
                // block: word `source_tile * warp_size + lane_scale`, byte
                // `k_block`.
                scale_byte = reinterpret_cast<const uint8_t *>(source_scale)
                    [(source_tile * warp_size + 4 * (token % 8) +
                      ((token % 16) / 8)) * 4 + k_block];
            }
            const int destination_scale = (tile_index * terms + term) * warp_size;
            write_fragment(frag, scale_frag,
                           destination_scale * omma_a_words, destination_scale,
                           row, k_block, words, scale_byte);
        }
    }
}

struct Row {
    const char *name;
    double ms;
    int launches;
    int tiles;
};

void report(const Row &row, double per_entry_divisor) {
    const double per_entry = row.ms / per_entry_divisor;
    std::printf("  %-12s %8.4f ms  %8.2f us a launch  %8.2f us an entry"
                "  (%d tiles)\n",
                row.name, row.ms, 1000.0 * row.ms / row.launches,
                1000.0 * per_entry, row.tiles);
}

}  // namespace

int main(int argc, char **argv) {
    const int samples = argc > 1 ? std::atoi(argv[1]) : 7;
    const int iterations = argc > 2 ? std::atoi(argv[2]) : 20;
    std::printf(
        "moe-quantize-shape: %d hidden, %d-token slice, entry %d rows (%d tiles),"
        " %d samples x %d iterations\n",
        kHidden, kTokens, kEntryRows, kEntryTiles, samples, iterations);

    uint32_t state = 0x9e3779b9u;
    // Four slices, so the cold arm can read a different one every launch.
    constexpr int kColdSlices = 4;
    float *activation = deviceElements<float>(
        static_cast<size_t>(kColdSlices) * kTokens * kHidden);
    {
        std::vector<float> host(
            static_cast<size_t>(kColdSlices) * kTokens * kHidden);
        for (size_t index = 0; index < host.size(); ++index) {
            host[index] = static_cast<float>(
                static_cast<int>(next(&state) % 2001) - 1000) / 1000.f;
        }
        CHECK(cudaMemcpy(activation, host.data(),
                         host.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    constexpr int kTerms = 2;
    constexpr int kMergedEntries = 13;
    constexpr int kMergedTiles = kEntryTiles * kMergedEntries;
    constexpr int kMergedRows = kEntryRows * kMergedEntries;
    constexpr int kSliceTiles = kTokens / omma_m;

    // One entry's gathered index: rows drawn from the slice in a scattered
    // order, which is what a route's gather is (an expert's rows are 10 tokens
    // in 512, not contiguous).
    std::vector<uint32_t> entry_index(kMergedRows);
    {
        uint32_t walk = 0x1234567u;
        for (int entry = 0; entry < kMergedEntries; ++entry) {
            uint32_t cursor = 7u * entry;
            for (int row = 0; row < kEntryRows; ++row) {
                cursor = (cursor + 1u + next(&walk) % 37u) % kTokens;
                entry_index[static_cast<size_t>(entry) * kEntryRows + row] =
                    cursor;
            }
        }
    }
    std::vector<uint32_t> slice_index(kTokens);
    for (int row = 0; row < kTokens; ++row) {
        slice_index[row] = static_cast<uint32_t>(row);
    }

    uint32_t *entry_rows = deviceElements<uint32_t>(kMergedRows);
    CHECK(cudaMemcpy(entry_rows, entry_index.data(),
                     sizeof(uint32_t) * kMergedRows, cudaMemcpyHostToDevice));
    uint32_t *identity = deviceElements<uint32_t>(kTokens);
    CHECK(cudaMemcpy(identity, slice_index.data(),
                     sizeof(uint32_t) * kTokens, cudaMemcpyHostToDevice));

    uint32_t *entry_frag = deviceElements<uint32_t>(
        fragmentWords(kMergedRows, kHidden, kTerms));
    uint32_t *entry_scale = deviceElements<uint32_t>(
        scaleWords(kMergedRows, kHidden, kTerms));
    // The token-major fragment a once-per-slice quantisation writes, and the
    // copy destination (one entry's worth, reused).
    uint32_t *token_frag = deviceElements<uint32_t>(
        fragmentWords(kTokens, kHidden, kTerms));
    uint32_t *token_scale = deviceElements<uint32_t>(
        scaleWords(kTokens, kHidden, kTerms));
    uint32_t *gathered_frag = deviceElements<uint32_t>(
        fragmentWords(kEntryRows, kHidden, kTerms));
    uint32_t *gathered_scale = deviceElements<uint32_t>(
        scaleWords(kEntryRows, kHidden, kTerms));

    // The token-major fragment the copy arm reads, built by the shipped
    // quantiser over the slice's own rows (identity index).
    moe_quantize_gathered_f32<<<dim3(kHidden / omma_k, kSliceTiles), warp_size>>>(
        activation, identity, kHidden, token_frag, token_scale, kTerms);
    CHECK(cudaDeviceSynchronize());

    std::printf("\n  arm          median        per launch        per entry\n");

    // --- 1. the engine's entry, one launch, hot plane.
    const double entry_hot = timeLaunch(
        [&]() {
            moe_quantize_gathered_f32<<<dim3(kHidden / omma_k, kEntryTiles),
                                        warp_size>>>(
                activation, entry_rows, kHidden, entry_frag, entry_scale, kTerms);
        },
        samples, iterations);
    // --- 2/3. the same work in one launch, 13 and 52 entries wide.
    const double merged13 = timeLaunch(
        [&]() {
            moe_quantize_gathered_f32<<<dim3(kHidden / omma_k, kMergedTiles),
                                        warp_size>>>(
                activation, entry_rows, kHidden, entry_frag, entry_scale, kTerms);
        },
        samples, iterations);
    const double merged52 = timeLaunch(
        [&]() {
            for (int repeat = 0; repeat < 4; ++repeat) {
                moe_quantize_gathered_f32<<<dim3(kHidden / omma_k, kMergedTiles),
                                            warp_size>>>(
                    activation, entry_rows, kHidden, entry_frag, entry_scale,
                    kTerms);
            }
        },
        samples, iterations);
    // --- 4. the whole slice quantised once: 10x fewer rows than the route's.
    const double slice_once = timeLaunch(
        [&]() {
            moe_quantize_gathered_f32<<<dim3(kHidden / omma_k, kSliceTiles),
                                        warp_size>>>(
                activation, identity, kHidden, token_frag, token_scale, kTerms);
        },
        samples, iterations);
    // --- 5. the entry against a plane 4x the L2, rotated every launch.
    const double entry_cold = timeLaunch(
        [&]() {
            static int rotation = 0;
            rotation = (rotation + 1) % kColdSlices;
            moe_quantize_gathered_f32<<<dim3(kHidden / omma_k, kEntryTiles),
                                        warp_size>>>(
                activation + static_cast<size_t>(rotation) * kTokens * kHidden,
                entry_rows, kHidden, entry_frag, entry_scale, kTerms);
        },
        samples, iterations);
    // --- 6. the gather that would replace it: 13 entries, then one.
    const double copy_merged = timeLaunch(
        [&]() {
            for (int entry = 0; entry < kMergedEntries; ++entry) {
                moe_gather_frag<<<dim3(kHidden / omma_k, kEntryTiles), warp_size>>>(
                    token_frag, token_scale,
                    entry_rows + static_cast<size_t>(entry) * kEntryRows, kHidden,
                    kTerms, gathered_frag, gathered_scale);
            }
        },
        samples, iterations);
    const double copy_entry = timeLaunch(
        [&]() {
            moe_gather_frag<<<dim3(kHidden / omma_k, kEntryTiles), warp_size>>>(
                token_frag, token_scale, entry_rows, kHidden, kTerms,
                gathered_frag, gathered_scale);
        },
        samples, iterations);

    report({"entry", entry_hot, 1, kEntryTiles}, 1.0);
    report({"merged13", merged13, 1, kMergedTiles}, kMergedEntries);
    report({"merged52", merged52, 4, kMergedTiles}, 4 * kMergedEntries);
    report({"slice", slice_once, 1, kSliceTiles}, 1.0);
    report({"entry-cold", entry_cold, 1, kEntryTiles}, 1.0);
    report({"copy13", copy_merged, kMergedEntries, kEntryTiles},
           kMergedEntries);
    report({"copy1", copy_entry, 1, kEntryTiles}, 1.0);

    const double tail = entry_hot - merged13 / kMergedEntries;
    const double tail52 = entry_hot - merged52 / (4.0 * kMergedEntries);
    std::printf(
        "\n  per-launch tail      %6.2f us (13-wide merge), %6.2f us (52-wide)\n",
        1000.0 * tail, 1000.0 * tail52);
    std::printf(
        "  memory term          %6.2f us an entry (entry-cold - entry)\n",
        1000.0 * (entry_cold - entry_hot));
    std::printf(
        "  redundancy, per slice: 13 entries x %.4f = %.4f ms against one pass"
        " of %.4f ms = %.2fx\n",
        entry_hot, 13 * entry_hot, slice_once, 13 * entry_hot / slice_once);
    std::printf(
        "  the copy alternative:  13 x %.4f = %.4f ms of gather against %.4f ms"
        " of quantise = %.2fx on the launch, and %.4f ms a slice of token-row"
        " quantisation is paid once on top\n",
        copy_entry, 13 * copy_entry, 13 * entry_hot, 13 * entry_hot / (13 * copy_entry),
        slice_once);
    std::printf(
        "\n  Read `entry` against the engine's own 63.0 us a launch: a row that\n"
        "  does not reproduce it is this bench's shape (hot plane, no route\n"
        "  readback), not the kernel's cost.\n");
    return 0;
}
