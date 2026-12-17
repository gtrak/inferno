// The gate/up **pair** at the engine's launch shape, cold, **with the engine's
// own sequence interleaved on the stream** — the engine-vs-bench residual probe.
//
// The pair's warm engine launch on rank 1 read 0.1912 ms (tile_n 64) against
// its DRAM-cold bench 0.1551 ms = 1.23x; the concurrent H2D copy stream was
// refuted at +2.4 % (`moe_pair_copy_stream.cu`). The engine never runs the pair
// alone, though: one schedule entry is gather (or a token-plane gather) -> pair
// -> down, and the down stage reads 9.2 MB of cold down weights and writes the
// 8.2 MB f32 product between two pair launches. This bench puts that sequence
// on one stream, with the same 10-slab cold rotation, and reads the pair's own
// duration from an event pair around each launch.
//
// It also takes a **route file**: one line per schedule entry, the per-expert
// gathered row counts of that batch, comma separated (an instrumented forward
// prints them: `INFERNO_MOE_SCHEDULE=1` lines `moe schedule ... counts=[...]`).
// The engine's route is not uniform 71 rows/expert; with the file the bench
// runs the engine's own tile map, launch for launch.
//
// Arms (every launch cold over a 12-window slab rotation, one pass = the whole
// route in order, `samples` x `iters` passes):
//   pair        pair alone
//   down        down alone
//   gather      gather alone
//   pair+down   pair then down (the engine's two compute stages)
//   full        gather, pair, down (the engine's sequence)
// The printed `pair` line of each arm is the median over samples of the mean
// per-launch event-pair duration of the pair kernel in that arm.
//
// Build: nvcc -gencode arch=compute_120a,code=sm_120a -O3 -std=c++17 \
//            -o /tmp/moe-pair-interleave tools/bench/moe_pair_interleave_shape.cu
// Run  : tools/gpu-lock.sh /tmp/moe-pair-interleave [samples] [iters] \
//            [rows|route_file] [terms] [batches]

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "../../core/src/kernels/moe.cu"

namespace {

constexpr int kHidden = 2560;
constexpr int kIntermediate = 640;
constexpr int kShardExperts = 128;
constexpr int kTokens = 2048;
constexpr int kCapacity = 10;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "moe-pair-interleave: line %d %s: %s\n", line, what,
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

size_t fragmentWords(int rows, int k_cols, int terms) {
    const size_t tiles = static_cast<size_t>(rows / omma_m) * (k_cols / omma_k);
    return tiles * warp_size * omma_a_words * static_cast<size_t>(terms);
}

size_t scaleWords(int rows, int k_cols, int terms) {
    const size_t tiles = static_cast<size_t>(rows / omma_m) * (k_cols / omma_k);
    return tiles * warp_size * static_cast<size_t>(terms);
}

// `planGroupedSchedule`'s cut of one expert's rows into blocks of
// `tile_rows` (32) gathered rows, a last block of 16 when 16 or fewer rows are
// left. Returns the block count and the padded rows the expert occupies.
struct Cut {
    int tiles;
    int rows;
};

constexpr int tile_rows = inplace_m_tiles * omma_m;

Cut cutRows(int rows) {
    Cut cut{0, 0};
    int remaining = rows;
    while (remaining > 0) {
        const int live = std::min(remaining, tile_rows);
        cut.rows += live > omma_m ? tile_rows : omma_m;
        remaining -= live;
        cut.tiles += 1;
    }
    return cut;
}

// One schedule entry: one pair launch (and one down launch) over a batch of
// experts, their gathered rows local to row 0. The tile maps and row map
// concatenate across the pass exactly as the engine's `moe_grouped_schedule`
// does (`tile_first`, `row_first`).
struct Entry {
    int first = 0;  // first tile-map slot
    int row_first = 0;
    int rows = 0;
    int tiles = 0;
    int pairs = 0;
    int experts = 0;
};

struct Route {
    std::vector<Entry> entries;
    std::vector<int> tile_expert;
    std::vector<int> tile_base;
    std::vector<int> tile_live;
    std::vector<uint32_t> row_index;
    int max_rows = 0;
};

void appendExpert(Route &route, Entry &entry, int slot, int count,
                  uint32_t *walk) {
    int remaining = count;
    while (remaining > 0) {
        const int live = std::min(remaining, tile_rows);
        const int advance = live > omma_m ? tile_rows : omma_m;
        const int base = entry.rows;
        route.tile_expert.push_back(slot);
        route.tile_base.push_back(base);
        route.tile_live.push_back(live);
        for (int row = 0; row < advance; ++row) {
            route.row_index.push_back(row < live ? next(walk) % kTokens
                                                 : row_invalid);
        }
        entry.rows += advance;
        entry.tiles += 1;
        entry.pairs += live;
        remaining -= live;
    }
}

void finishEntry(Route &route, Entry &entry, int experts) {
    entry.experts = experts;
    route.entries.push_back(entry);
    route.max_rows = std::max(route.max_rows, entry.rows);
}

Route makeUniformRoute(int rows_per_expert, int batches) {
    Route route;
    uint32_t walk = 0x2468aceu;
    for (int batch = 0; batch < batches; ++batch) {
        Entry entry;
        entry.first = static_cast<int>(route.tile_expert.size());
        entry.row_first = static_cast<int>(route.row_index.size());
        for (int expert = 0; expert < kCapacity; ++expert) {
            appendExpert(route, entry, expert, rows_per_expert, &walk);
        }
        finishEntry(route, entry, kCapacity);
    }
    return route;
}

// One route line: comma-separated per-expert row counts of one batch.
Route makeRouteFromFile(const char *path) {
    Route route;
    uint32_t walk = 0x2468aceu;
    std::ifstream file(path);
    if (!file) {
        std::fprintf(stderr, "moe-pair-interleave: cannot open %s\n", path);
        std::exit(2);
    }
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::vector<int> counts;
        std::stringstream stream(line);
        std::string field;
        while (std::getline(stream, field, ',')) {
            if (field.empty()) continue;
            counts.push_back(std::atoi(field.c_str()));
        }
        if (counts.empty()) continue;
        if (static_cast<int>(counts.size()) > kCapacity) {
            std::fprintf(stderr, "moe-pair-interleave: %zu experts in a line\n",
                         counts.size());
            std::exit(2);
        }
        Entry entry;
        entry.first = static_cast<int>(route.tile_expert.size());
        entry.row_first = static_cast<int>(route.row_index.size());
        for (size_t slot = 0; slot < counts.size(); ++slot) {
            if (counts[slot] > 0) {
                appendExpert(route, entry, static_cast<int>(slot), counts[slot],
                             &walk);
            }
        }
        finishEntry(route, entry, static_cast<int>(counts.size()));
    }
    if (route.entries.empty()) {
        std::fprintf(stderr, "moe-pair-interleave: %s has no route\n", path);
        std::exit(2);
    }
    return route;
}

struct Plane {
    char *packed = nullptr;
    char *scales = nullptr;
};

Plane makePlane(int n_cols, int k_cols, uint32_t *state) {
    Plane plane;
    const size_t packed_bytes =
        static_cast<size_t>(kShardExperts) * n_cols * (k_cols / 2);
    const size_t scale_bytes =
        static_cast<size_t>(kShardExperts) * n_cols * (k_cols / nvfp4_block_k);
    plane.packed = deviceBytes<char>(packed_bytes);
    plane.scales = deviceBytes<char>(scale_bytes);
    std::vector<uint8_t> host_packed(packed_bytes);
    std::vector<uint8_t> host_scales(scale_bytes);
    for (size_t index = 0; index < packed_bytes; ++index) {
        host_packed[index] = static_cast<uint8_t>(next(state) & 0xffu);
    }
    for (size_t index = 0; index < scale_bytes; ++index) {
        const uint32_t value = 0x30u | (next(state) & 7u);
        host_scales[index] = static_cast<uint8_t>(value | (next(state) & 0x80u));
    }
    CHECK(cudaMemcpy(plane.packed, host_packed.data(), packed_bytes,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(plane.scales, host_scales.data(), scale_bytes,
                     cudaMemcpyHostToDevice));
    return plane;
}

}  // namespace

int main(int argc, char **argv) {
    const int samples = argc > 1 ? std::atoi(argv[1]) : 5;
    const int iterations = argc > 2 ? std::atoi(argv[2]) : 10;
    const char *route_arg = argc > 3 ? argv[3] : "71";
    const int terms = argc > 4 ? std::atoi(argv[4]) : 2;
    const int batches = argc > 5 ? std::atoi(argv[5]) : 12;
    const bool from_file = std::strchr(route_arg, '/') != nullptr ||
                           std::strchr(route_arg, '.') != nullptr;
    const Route route = from_file
                            ? makeRouteFromFile(route_arg)
                            : makeUniformRoute(std::atoi(route_arg), batches);
    const int entries = static_cast<int>(route.entries.size());
    int tiles_total = 0;
    int tiles_min = 1 << 30;
    int tiles_max = 0;
    int pairs_total = 0;
    for (const Entry &entry : route.entries) {
        tiles_total += entry.tiles;
        tiles_min = std::min(tiles_min, entry.tiles);
        tiles_max = std::max(tiles_max, entry.tiles);
        pairs_total += entry.pairs;
    }
    std::printf(
        "pair-interleave: %d entries, tiles %d (%d..%d), pairs %d, max rows %d,"
        " terms %d, slabs rotated in %d windows\n",
        entries, tiles_total, tiles_min, tiles_max, pairs_total, route.max_rows,
        terms, kShardExperts / kCapacity);

    uint32_t state = 0x9e3779b9u;
    // gate+up for the pair (2 * intermediate rows of hidden packed), down for
    // the down stage (hidden rows of intermediate packed).
    Plane gate_up = makePlane(2 * kIntermediate, kHidden, &state);
    Plane down = makePlane(kHidden, kIntermediate, &state);
    const size_t gate_up_row = static_cast<size_t>(kIntermediate) * (kHidden / 2);
    const size_t gate_up_scale_row =
        static_cast<size_t>(kIntermediate) * (kHidden / nvfp4_block_k);
    const size_t down_row = static_cast<size_t>(kHidden) * (kIntermediate / 2);
    const size_t down_scale_row =
        static_cast<size_t>(kHidden) * (kIntermediate / nvfp4_block_k);
    std::vector<int64_t> gate_weight(kShardExperts), gate_scale(kShardExperts);
    std::vector<int64_t> up_weight(kShardExperts), up_scale(kShardExperts);
    std::vector<int64_t> down_weight(kShardExperts), down_scale_table(kShardExperts);
    for (int slab = 0; slab < kShardExperts; ++slab) {
        gate_weight[slab] = reinterpret_cast<int64_t>(gate_up.packed) +
                            slab * 2 * gate_up_row;
        gate_scale[slab] = reinterpret_cast<int64_t>(gate_up.scales) +
                           slab * 2 * gate_up_scale_row;
        up_weight[slab] = gate_weight[slab] + gate_up_row;
        up_scale[slab] = gate_scale[slab] + gate_up_scale_row;
        down_weight[slab] = reinterpret_cast<int64_t>(down.packed) +
                            slab * down_row;
        down_scale_table[slab] = reinterpret_cast<int64_t>(down.scales) +
                                 slab * down_scale_row;
    }
    auto uploadTables = [&](const std::vector<int64_t> &source) {
        int64_t *device = deviceElements<int64_t>(kShardExperts);
        CHECK(cudaMemcpy(device, source.data(), sizeof(int64_t) * kShardExperts,
                         cudaMemcpyHostToDevice));
        return device;
    };
    int64_t *gw = uploadTables(gate_weight);
    int64_t *gs = uploadTables(gate_scale);
    int64_t *uw = uploadTables(up_weight);
    int64_t *us = uploadTables(up_scale);
    int64_t *dw = uploadTables(down_weight);
    int64_t *ds = uploadTables(down_scale_table);
    std::vector<float> scales(kShardExperts, 1.0f / (6.0f * 448.0f));
    auto uploadScales = [&]() {
        float *device = deviceElements<float>(kShardExperts);
        CHECK(cudaMemcpy(device, scales.data(), sizeof(float) * kShardExperts,
                         cudaMemcpyHostToDevice));
        return device;
    };
    float *gs2 = uploadScales();
    float *us2 = uploadScales();
    float *ds2 = uploadScales();

    float *activation = deviceElements<float>(static_cast<size_t>(kTokens) * kHidden);
    {
        std::vector<float> host(static_cast<size_t>(kTokens) * kHidden);
        for (size_t index = 0; index < host.size(); ++index) {
            host[index] = static_cast<float>(
                static_cast<int>(next(&state) % 2001) - 1000) / 1000.f;
        }
        CHECK(cudaMemcpy(activation, host.data(), host.size() * sizeof(float),
                         cudaMemcpyHostToDevice));
    }
    std::vector<uint32_t> identity_host(kTokens);
    for (int row = 0; row < kTokens; ++row) identity_host[row] = row;
    uint32_t *identity = deviceElements<uint32_t>(kTokens);
    CHECK(cudaMemcpy(identity, identity_host.data(), sizeof(uint32_t) * kTokens,
                     cudaMemcpyHostToDevice));
    uint32_t *token_frag =
        deviceElements<uint32_t>(fragmentWords(kTokens, kHidden, terms));
    uint32_t *token_scale =
        deviceElements<uint32_t>(scaleWords(kTokens, kHidden, terms));
    moe_quantize_gathered_f32<<<dim3(kHidden / omma_k, kTokens / omma_m), warp_size>>>(
        activation, identity, kHidden, token_frag, token_scale, terms);

    const size_t tiles = route.tile_expert.size();
    int *tile_expert = deviceElements<int>(tiles);
    int *tile_base = deviceElements<int>(tiles);
    int *tile_live = deviceElements<int>(tiles);
    uint32_t *row_index = deviceElements<uint32_t>(route.row_index.size());
    CHECK(cudaMemcpy(tile_expert, route.tile_expert.data(), sizeof(int) * tiles,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(tile_base, route.tile_base.data(), sizeof(int) * tiles,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(tile_live, route.tile_live.data(), sizeof(int) * tiles,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(row_index, route.row_index.data(),
                     sizeof(uint32_t) * route.row_index.size(),
                     cudaMemcpyHostToDevice));

    const int max_rows = route.max_rows;
    // A block whose second warp has no live rows still runs the k loop and
    // reads the row tile past its live rows (`row_base / 16 == rows / 16`), so
    // the fragment planes carry one extra 16-row tile, as the engine's
    // `moe_a_frag` plane (sized for the whole walk) does.
    const int alloc_rows = max_rows + omma_m;
    uint32_t *gathered_frag =
        deviceElements<uint32_t>(fragmentWords(alloc_rows, kHidden, terms));
    uint32_t *gathered_scale =
        deviceElements<uint32_t>(scaleWords(alloc_rows, kHidden, terms));
    uint32_t *down_frag =
        deviceElements<uint32_t>(fragmentWords(alloc_rows, kIntermediate, terms));
    uint32_t *down_scale =
        deviceElements<uint32_t>(scaleWords(alloc_rows, kIntermediate, terms));
    float *product = deviceElements<float>(
        static_cast<size_t>(max_rows) * kHidden);
    CHECK(cudaDeviceSynchronize());

    // One pass walks the route once; launch `i` of the pass reads the slab
    // window `i % windows` (each entry's experts are slots 0..k-1 of it).
    const int windows = kShardExperts / kCapacity;
    auto launchGather = [&](int index) {
        const Entry &entry = route.entries[index];
        moe_gather_frag<<<dim3(kHidden / omma_k, entry.rows / omma_m), warp_size>>>(
            token_frag, token_scale, row_index + entry.row_first, kHidden, terms,
            gathered_frag, gathered_scale);
    };
    auto launchPair = [&](int index) {
        const Entry &entry = route.entries[index];
        const int offset = (index % windows) * kCapacity;
        moe_grouped_gemm_inplace_pair<<<dim3(kIntermediate / tile_n, entry.tiles),
                                        inplace_threads>>>(
            gathered_frag, gathered_scale, gw + offset, gs + offset, gs2 + offset,
            uw + offset, us + offset, us2 + offset, tile_expert + entry.first,
            tile_base + entry.first, tile_live + entry.first, nullptr, down_frag,
            down_scale, kIntermediate, kHidden, terms);
    };
    auto launchDown = [&](int index) {
        const Entry &entry = route.entries[index];
        const int offset = (index % windows) * kCapacity;
        moe_grouped_gemm_inplace<<<dim3(kHidden / tile_n, entry.tiles),
                                   inplace_threads>>>(
            down_frag, down_scale, dw + offset, ds + offset, ds2 + offset,
            tile_expert + entry.first, tile_base + entry.first,
            tile_live + entry.first, nullptr, product, kHidden, kIntermediate,
            kHidden, 0, entry.tiles, terms);
    };
    // The same down stage with its weights L2-resident (window 0 every time):
    // it still reads `down_frag` and writes the f32 product, so a pair that
    // slows beside it is losing to the dirty write-back or the clock, not to
    // the cold down weight bytes.
    auto launchHotDown = [&](int index) {
        const Entry &entry = route.entries[index];
        moe_grouped_gemm_inplace<<<dim3(kHidden / tile_n, entry.tiles),
                                   inplace_threads>>>(
            down_frag, down_scale, dw, ds, ds2, tile_expert + entry.first,
            tile_base + entry.first, tile_live + entry.first, nullptr, product,
            kHidden, kIntermediate, kHidden, 0, entry.tiles, terms);
    };

    // The down product's bytes: a store cache hint may change where the write
    // lands, never what it contains. One pass over the route, then FNV-1a over
    // the whole product plane.
    {
        for (int index = 0; index < entries; ++index) {
            launchGather(index);
            launchPair(index);
            launchDown(index);
        }
        CHECK(cudaDeviceSynchronize());
        const size_t product_words = static_cast<size_t>(max_rows) * kHidden;
        std::vector<uint32_t> host_product(product_words);
        CHECK(cudaMemcpy(host_product.data(), product,
                         product_words * sizeof(float),
                         cudaMemcpyDeviceToHost));
        uint64_t hash = 0xcbf29ce484222325ull;
        for (size_t index = 0; index < product_words; ++index) {
            hash = (hash ^ host_product[index]) * 0x100000001b3ull;
        }
        std::printf("  product: %zu words, fnv %016llx\n", product_words,
                    static_cast<unsigned long long>(hash));
    }

    enum Arm { pair_raw, pair_only, down_only, gather_only, pair_hotdown,
               pair_down, full };
    const char *arm_names[] = {"pair_raw", "pair", "down", "gather",
                               "pair+hotdown", "pair+down", "full"};
    const int arm_count = 7;
    std::vector<double> pair_by_arm(arm_count, 0.0);
    std::vector<double> pass_by_arm(arm_count, 0.0);
    std::vector<cudaEvent_t> starts(entries), stops(entries);
    for (int index = 0; index < entries; ++index) {
        CHECK(cudaEventCreate(&starts[index]));
        CHECK(cudaEventCreate(&stops[index]));
    }
    const Arm arms[] = {pair_raw, pair_only, down_only, gather_only,
                        pair_hotdown, pair_down, full};
    for (Arm arm : arms) {
        const bool pair = arm == pair_raw || arm == pair_only ||
                          arm == pair_down || arm == pair_hotdown || arm == full;
        const bool timed_pair = arm == pair_only || arm == pair_down ||
                                arm == pair_hotdown || arm == full;
        const bool down_cold = arm == down_only || arm == pair_down || arm == full;
        const bool down_hot = arm == pair_hotdown;
        // Warm the caches and the kernel's instruction cache once.
        for (int w = 0; w < 2; ++w) {
            for (int index = 0; index < entries; ++index) {
                if (arm == gather_only || arm == full) launchGather(index);
                if (pair) launchPair(index);
                if (down_cold) launchDown(index);
                if (down_hot) launchHotDown(index);
            }
        }
        CHECK(cudaDeviceSynchronize());
        std::vector<double> pair_ms;
        std::vector<double> pass_ms;
        for (int sample = 0; sample < samples; ++sample) {
            cudaEvent_t pass_start, pass_stop;
            CHECK(cudaEventCreate(&pass_start));
            CHECK(cudaEventCreate(&pass_stop));
            CHECK(cudaEventRecord(pass_start));
            for (int iteration = 0; iteration < iterations; ++iteration) {
                for (int index = 0; index < entries; ++index) {
                    if (arm == gather_only || arm == full) launchGather(index);
                    if (timed_pair) {
                        CHECK(cudaEventRecord(starts[index]));
                        launchPair(index);
                        CHECK(cudaEventRecord(stops[index]));
                    } else if (pair) {
                        launchPair(index);
                    }
                    if (down_cold) launchDown(index);
                    if (down_hot) launchHotDown(index);
                }
            }
            CHECK(cudaEventRecord(pass_stop));
            CHECK(cudaEventSynchronize(pass_stop));
            float pass_elapsed = 0.f;
            CHECK(cudaEventElapsedTime(&pass_elapsed, pass_start, pass_stop));
            pass_ms.push_back(pass_elapsed / iterations);
            if (timed_pair) {
                double sum = 0.0;
                for (int index = 0; index < entries; ++index) {
                    float elapsed = 0.f;
                    CHECK(cudaEventElapsedTime(&elapsed, starts[index], stops[index]));
                    sum += elapsed;
                }
                // The reused events hold the last iteration's launches: one
                // pass is one launch per entry, so this is the per-pass sum.
                pair_ms.push_back(sum);
            }
            CHECK(cudaEventDestroy(pass_start));
            CHECK(cudaEventDestroy(pass_stop));
        }
        if (!pair_ms.empty()) {
            std::sort(pair_ms.begin(), pair_ms.end());
            pair_by_arm[arm] = pair_ms[pair_ms.size() / 2];
            std::sort(pass_ms.begin(), pass_ms.end());
            pass_by_arm[arm] = pass_ms[pass_ms.size() / 2];
            std::printf(
                "  %-10s pair %7.4f ms/pass (%6.2f us/launch) pass %7.4f ms"
                " (%6.2f us/launch)\n",
                arm_names[arm], pair_by_arm[arm],
                pair_by_arm[arm] * 1000.0 / entries, pass_by_arm[arm],
                pass_by_arm[arm] * 1000.0 / entries);
        } else {
            std::sort(pass_ms.begin(), pass_ms.end());
            pass_by_arm[arm] = pass_ms[pass_ms.size() / 2];
            std::printf("  %-10s pass %7.4f ms (%6.2f us/launch)\n",
                        arm_names[arm], pass_by_arm[arm],
                        pass_by_arm[arm] * 1000.0 / entries);
        }
    }
    std::printf(
        "  interference on pair: hotdown %+.2f %%, pair+down %+.2f %%, full %+.2f %%\n",
        (pair_by_arm[pair_hotdown] / pair_by_arm[pair_only] - 1.0) * 100.0,
        (pair_by_arm[pair_down] / pair_by_arm[pair_only] - 1.0) * 100.0,
        (pair_by_arm[full] / pair_by_arm[pair_only] - 1.0) * 100.0);
    for (int index = 0; index < entries; ++index) {
        CHECK(cudaEventDestroy(starts[index]));
        CHECK(cudaEventDestroy(stops[index]));
    }
    return 0;
}
