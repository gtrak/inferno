// The gate/up **pair** at the engine's own batch shape, for a timing arm and
// for `ncu` to name the term.
//
// The engine launches `moe_grouped_gemm_inplace_pair` once per batch of
// `provider.capacity` = 10 experts over one 2,048-token walk slice: 20,480
// route pairs over ~270 distinct experts is 27 batches of ~758 gathered rows,
// i.e. ~76 rows an expert, cut into 32-row blocks (`moe.tile_rows`) - two
// 32-row blocks and one 12-row tail block that pads to 16, so **30 tile-map
// entries** and a `(10, 30)` grid of 300 blocks. `moe_pair_a_index.cu` prices
// the 262k calibration (140 rows an expert); this one is the wall shape.
//
// The shape is an argument: `rows an expert` default 76, `terms` default 2.
//
// Build: nvcc -gencode arch=compute_120a,code=sm_120a -O3 -std=c++17 \
//            -o /tmp/moe-pair-shape tools/bench/moe_pair_shape.cu
// Run  : tools/gpu-lock.sh /tmp/moe-pair-shape [samples] [iterations] [rows] [terms]

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../../core/src/kernels/moe.cu"

namespace {

constexpr int kHidden = 2560;
constexpr int kIntermediate = 640;
constexpr int kCapacity = 10;
constexpr int kShardExperts = 128;
constexpr int kTokens = 2048;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "moe-pair-shape: line %d %s: %s\n", line, what,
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

struct Cut {
    int tiles;
    int rows;
};

// `planGroupedSchedule`'s cut: a block of `tile_rows` gathered rows and a last
// block of 16 when 16 or fewer rows are left. `tile_rows` is the kernel's own
// block (one MMA row tile a warp, `inplace_m_tiles` warps), read from its
// constant so a 64-row block would be priced without editing the bench.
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

struct Entry {
    int rows = 0;
    int tiles = 0;
    std::vector<int> tile_expert;
    std::vector<int> tile_base;
    std::vector<int> tile_live;
    std::vector<uint32_t> row_index;
};

Entry makeEntry(int rows_per_expert) {
    Entry entry;
    const Cut cut = cutRows(rows_per_expert);
    entry.row_index.assign(
        static_cast<size_t>(kCapacity) * cut.rows, row_invalid);
    int cursor = 0;
    uint32_t walk = 0x2468aceu;
    for (int expert = 0; expert < kCapacity; ++expert) {
        const int base = cursor;
        int remaining = rows_per_expert;
        for (int block = 0; block < cut.tiles; ++block) {
            const int live = std::min(remaining, tile_rows);
            const int advance = live > omma_m ? tile_rows : omma_m;
            entry.tile_expert.push_back(expert);
            entry.tile_base.push_back(base);
            entry.tile_live.push_back(live);
            for (int row = 0; row < advance; ++row) {
                entry.row_index[static_cast<size_t>(cursor + row)] =
                    row < live ? next(&walk) % kTokens : row_invalid;
            }
            cursor += advance;
            remaining -= live;
        }
    }
    entry.rows = cursor;
    entry.tiles = static_cast<int>(entry.tile_expert.size());
    return entry;
}

struct ExpertPlane {
    char *packed = nullptr;
    char *scales = nullptr;
};

ExpertPlane makePlane(int n_cols, int k_cols, uint32_t *state) {
    ExpertPlane plane;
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

struct Tables {
    int64_t *gate_weight = nullptr;
    int64_t *gate_scale = nullptr;
    int64_t *up_weight = nullptr;
    int64_t *up_scale = nullptr;
    float *gate_scale2 = nullptr;
    float *up_scale2 = nullptr;
};

Tables makeTables(const ExpertPlane &gate_up, int first_expert) {
    Tables tables;
    const size_t gate_up_row = static_cast<size_t>(kIntermediate) * (kHidden / 2);
    const size_t gate_up_scale_row =
        static_cast<size_t>(kIntermediate) * (kHidden / nvfp4_block_k);
    std::vector<int64_t> gate_weight(kCapacity);
    std::vector<int64_t> gate_scale(kCapacity);
    std::vector<int64_t> up_weight(kCapacity);
    std::vector<int64_t> up_scale(kCapacity);
    for (int expert = 0; expert < kCapacity; ++expert) {
        const int slab = first_expert + expert;
        gate_weight[expert] =
            reinterpret_cast<int64_t>(gate_up.packed) + slab * 2 * gate_up_row;
        gate_scale[expert] = reinterpret_cast<int64_t>(gate_up.scales) +
                             slab * 2 * gate_up_scale_row;
        up_weight[expert] = gate_weight[expert] + gate_up_row;
        up_scale[expert] = gate_scale[expert] + gate_up_scale_row;
    }
    tables.gate_weight = deviceElements<int64_t>(kCapacity);
    tables.gate_scale = deviceElements<int64_t>(kCapacity);
    tables.up_weight = deviceElements<int64_t>(kCapacity);
    tables.up_scale = deviceElements<int64_t>(kCapacity);
    CHECK(cudaMemcpy(tables.gate_weight, gate_weight.data(),
                     sizeof(int64_t) * kCapacity, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(tables.gate_scale, gate_scale.data(),
                     sizeof(int64_t) * kCapacity, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(tables.up_weight, up_weight.data(),
                     sizeof(int64_t) * kCapacity, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(tables.up_scale, up_scale.data(),
                     sizeof(int64_t) * kCapacity, cudaMemcpyHostToDevice));
    std::vector<float> scales(kCapacity, 1.0f / (6.0f * 448.0f));
    tables.gate_scale2 = deviceElements<float>(kCapacity);
    tables.up_scale2 = deviceElements<float>(kCapacity);
    CHECK(cudaMemcpy(tables.gate_scale2, scales.data(),
                     sizeof(float) * kCapacity, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(tables.up_scale2, scales.data(),
                     sizeof(float) * kCapacity, cudaMemcpyHostToDevice));
    return tables;
}

}  // namespace

int main(int argc, char **argv) {
    const int samples = argc > 1 ? std::atoi(argv[1]) : 7;
    const int iterations = argc > 2 ? std::atoi(argv[2]) : 50;
    const int rows_per_expert = argc > 3 ? std::atoi(argv[3]) : 76;
    const int terms = argc > 4 ? std::atoi(argv[4]) : 2;
    const Cut cut = cutRows(rows_per_expert);
    std::printf(
        "moe-pair-shape: %d hidden, %d intermediate, %d experts x %d rows = "
        "%d entries (%d blocks), terms %d, %d samples x %d iterations\n",
        kHidden, kIntermediate, kCapacity, rows_per_expert, cut.tiles * kCapacity,
        cut.tiles * kCapacity * (kIntermediate / tile_n), terms, samples,
        iterations);

    uint32_t state = 0x9e3779b9u;
    const Entry entry = makeEntry(rows_per_expert);
    ExpertPlane gate_up = makePlane(2 * kIntermediate, kHidden, &state);
    Tables tables = makeTables(gate_up, 0);

    float *activation =
        deviceElements<float>(static_cast<size_t>(kTokens) * kHidden);
    {
        std::vector<float> host(static_cast<size_t>(kTokens) * kHidden);
        for (size_t index = 0; index < host.size(); ++index) {
            host[index] = static_cast<float>(
                static_cast<int>(next(&state) % 2001) - 1000) / 1000.f;
        }
        CHECK(cudaMemcpy(activation, host.data(),
                         host.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    // The walk slice's token-major fragment, the once-a-slice pass, and the
    // per-entry gather into the gathered plane the pair reads (MOE-LAUNCHES
    // §5a's shipped shape).
    std::vector<uint32_t> identity_host(kTokens);
    for (int row = 0; row < kTokens; ++row) {
        identity_host[row] = static_cast<uint32_t>(row);
    }
    uint32_t *identity = deviceElements<uint32_t>(kTokens);
    CHECK(cudaMemcpy(identity, identity_host.data(), sizeof(uint32_t) * kTokens,
                     cudaMemcpyHostToDevice));

    uint32_t *token_frag =
        deviceElements<uint32_t>(fragmentWords(kTokens, kHidden, terms));
    uint32_t *token_scale =
        deviceElements<uint32_t>(scaleWords(kTokens, kHidden, terms));
    moe_quantize_gathered_f32<<<dim3(kHidden / omma_k, kTokens / omma_m),
                                warp_size>>>(activation, identity, kHidden,
                                             token_frag, token_scale, terms);

    const size_t tiles = static_cast<size_t>(entry.tiles);
    int *tile_expert = deviceElements<int>(tiles);
    int *tile_base = deviceElements<int>(tiles);
    int *tile_live = deviceElements<int>(tiles);
    uint32_t *row_index = deviceElements<uint32_t>(entry.row_index.size());
    CHECK(cudaMemcpy(tile_expert, entry.tile_expert.data(), sizeof(int) * tiles,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(tile_base, entry.tile_base.data(), sizeof(int) * tiles,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(tile_live, entry.tile_live.data(), sizeof(int) * tiles,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(row_index, entry.row_index.data(),
                     sizeof(uint32_t) * entry.row_index.size(),
                     cudaMemcpyHostToDevice));

    uint32_t *gathered_frag =
        deviceElements<uint32_t>(fragmentWords(entry.rows, kHidden, terms));
    uint32_t *gathered_scale =
        deviceElements<uint32_t>(scaleWords(entry.rows, kHidden, terms));
    moe_gather_frag<<<dim3(kHidden / omma_k, entry.rows / omma_m), warp_size>>>(
        token_frag, token_scale, row_index, kHidden, terms, gathered_frag,
        gathered_scale);
    uint32_t *down_frag =
        deviceElements<uint32_t>(fragmentWords(entry.rows, kIntermediate, terms));
    uint32_t *down_scale =
        deviceElements<uint32_t>(scaleWords(entry.rows, kIntermediate, terms));
    CHECK(cudaDeviceSynchronize());

    const dim3 grid(kIntermediate / tile_n, entry.tiles);
    // One launch keeps the products for the byte-identity check: an arm that
    // moves no arithmetic must leave these words and scales where they were.
    {
        const size_t down_words = fragmentWords(entry.rows, kIntermediate, terms);
        const size_t down_scales = scaleWords(entry.rows, kIntermediate, terms);
        std::vector<uint32_t> host_words(down_words);
        std::vector<uint32_t> host_scales(down_scales);
        moe_grouped_gemm_inplace_pair<<<grid, inplace_threads>>>(
            gathered_frag, gathered_scale, tables.gate_weight,
            tables.gate_scale, tables.gate_scale2, tables.up_weight,
            tables.up_scale, tables.up_scale2, tile_expert, tile_base,
            tile_live, nullptr, down_frag, down_scale, kIntermediate, kHidden,
            terms);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(host_words.data(), down_frag,
                         down_words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(host_scales.data(), down_scale,
                         down_scales * sizeof(uint32_t),
                         cudaMemcpyDeviceToHost));
        uint64_t hash = 0xcbf29ce484222325ull;
        for (size_t index = 0; index < down_words; ++index) {
            hash = (hash ^ host_words[index]) * 0x100000001b3ull;
        }
        for (size_t index = 0; index < down_scales; ++index) {
            hash = (hash ^ host_scales[index]) * 0x100000001b3ull;
        }
        std::printf("  product: %zu words, %zu scales, fnv %016llx\n",
                    down_words, down_scales,
                    static_cast<unsigned long long>(hash));
    }
    const double pair_ms = timeLaunch(
        [&]() {
            moe_grouped_gemm_inplace_pair<<<grid, inplace_threads>>>(
                gathered_frag, gathered_scale, tables.gate_weight,
                tables.gate_scale, tables.gate_scale2, tables.up_weight,
                tables.up_scale, tables.up_scale2, tile_expert, tile_base,
                tile_live, nullptr, down_frag, down_scale, kIntermediate,
                kHidden, terms);
        },
        samples, iterations);
    CHECK(cudaDeviceSynchronize());

    std::printf("\n  pair %8.4f ms  (%.3f us a block, %.2f us an entry)\n",
                pair_ms,
                pair_ms * 1000.0 / (grid.x * grid.y),
                pair_ms * 1000.0 / grid.y);

    // The **down stage**: `moe_grouped_gemm_inplace` over the same 30 tile-map
    // entries and the fragment the pair's epilogue just wrote (k = intermediate
    // 640, n = hidden 2,560), so a `(40, 30)` grid of 1,200 blocks. The pair's
    // output is this stage's input in the layout it already reads, which is why
    // the two are one shape; it is the same 174.4 ms of rank 0's compute.
    ExpertPlane down = makePlane(kHidden, kIntermediate, &state);
    const size_t down_row =
        static_cast<size_t>(kHidden) * (kIntermediate / 2);
    const size_t down_scale_row =
        static_cast<size_t>(kHidden) * (kIntermediate / nvfp4_block_k);
    std::vector<int64_t> down_weight(kCapacity);
    std::vector<int64_t> down_scale_table(kCapacity);
    for (int expert = 0; expert < kCapacity; ++expert) {
        down_weight[expert] =
            reinterpret_cast<int64_t>(down.packed) + expert * down_row;
        down_scale_table[expert] =
            reinterpret_cast<int64_t>(down.scales) + expert * down_scale_row;
    }
    int64_t *down_weight_table = deviceElements<int64_t>(kCapacity);
    int64_t *down_scale_tables = deviceElements<int64_t>(kCapacity);
    CHECK(cudaMemcpy(down_weight_table, down_weight.data(),
                     sizeof(int64_t) * kCapacity, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(down_scale_tables, down_scale_table.data(),
                     sizeof(int64_t) * kCapacity, cudaMemcpyHostToDevice));
    float *down_out = deviceElements<float>(
        static_cast<size_t>(entry.rows) * kHidden);
    const dim3 down_grid(kHidden / tile_n, entry.tiles);
    {
        moe_grouped_gemm_inplace<<<down_grid, inplace_threads>>>(
            down_frag, down_scale, down_weight_table, down_scale_tables,
            tables.gate_scale2, tile_expert, tile_base, tile_live, nullptr,
            down_out, kHidden, kIntermediate, kHidden, 0, entry.tiles, terms);
        CHECK(cudaDeviceSynchronize());
        const size_t out_words = static_cast<size_t>(entry.rows) * kHidden;
        std::vector<uint32_t> host_out(out_words);
        CHECK(cudaMemcpy(host_out.data(), down_out,
                         out_words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        uint64_t hash = 0xcbf29ce484222325ull;
        for (size_t index = 0; index < out_words; ++index) {
            hash = (hash ^ host_out[index]) * 0x100000001b3ull;
        }
        std::printf("  down product: %zu words, fnv %016llx\n", out_words,
                    static_cast<unsigned long long>(hash));
    }
    const double down_ms = timeLaunch(
        [&]() {
            moe_grouped_gemm_inplace<<<down_grid, inplace_threads>>>(
                down_frag, down_scale, down_weight_table, down_scale_tables,
                tables.gate_scale2, tile_expert, tile_base, tile_live, nullptr,
                down_out, kHidden, kIntermediate, kHidden, 0, entry.tiles,
                terms);
        },
        samples, iterations);
    CHECK(cudaDeviceSynchronize());
    std::printf("  down %8.4f ms  (%.3f us a block, %.2f us an entry)\n",
                down_ms,
                down_ms * 1000.0 / (down_grid.x * down_grid.y),
                down_ms * 1000.0 / down_grid.y);
    return 0;
}
