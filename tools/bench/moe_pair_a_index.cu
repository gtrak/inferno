// The gate/up pair over a **token-major** activation fragment: what the
// re-indexed A operand costs, measured against the shipped kernel at the
// engine's own entry shape, with the two products compared word for word.
//
// The question, in one line. `moe_quantize_gathered_f32` costs 326.7 ms of a
// 16,384-token forward because it quantises *gathered* rows - a token's row once
// per expert it routes to, 10x - and `.agents/tasks/MOE-LAUNCHES.md` prices that
// redundancy at 2.6x (`a`, gather the fragment) or ~11x (`b`, index the A
// operand by token row). (b) deletes the quantiser's launches *and* the
// redundancy, and its whole risk is here: the MMA's fragment layout spans rows
// `j` and `j + 8` of a tile, so a lane's sixteen bytes become four unrelated
// words when the rows are token rows, and the A stream the ledger measured as
// "one 16 B vector load removes 43.9 % of this kernel's L1 request sectors"
// goes back to scattered loads.
//
// Pass/fail, written before the arm (rule 14): the pair is 1,427.4 ms of a
// 15,756 ms device sum, and (b)'s quantiser saving is 299.8 ms of that sum, so
// (b) beats (a)'s 213 ms only while the pair's rise stays under **87 ms of Σ =
// 6.1 %**. Anything worse than that and (a) is the ship; `ncu`'s
// `lts__t_tag_requests` is reported either way, because it is the number that
// explains the outcome.
//
// Build: nvcc -gencode arch=compute_120a,code=sm_120a -O3 -std=c++17 \
//            -o /tmp/moe-pair-a-index tools/bench/moe_pair_a_index.cu
// Run  : tools/gpu-lock.sh /tmp/moe-pair-a-index [samples] [iterations]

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
constexpr int kTokens = 4096;
// The engine's mean entry: 54.4 blocks of 32 rows (`moe_routed_entry.cu`'s
// calibration from the 262 k arm). 140 rows an expert is 5 blocks, so 10
// experts is 50 blocks and 1,440 rows.
constexpr int kRowsPerExpert = 140;
constexpr int kTerms = 2;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "moe-pair-a-index: line %d %s: %s\n", line, what,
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

Cut cutRows(int rows) {
    Cut cut{0, 0};
    int remaining = rows;
    while (remaining > 0) {
        const int live = std::min(remaining, 2 * omma_m);
        cut.rows += live > omma_m ? 2 * omma_m : omma_m;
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

Entry makeEntry() {
    Entry entry;
    const Cut cut = cutRows(kRowsPerExpert);
    entry.row_index.assign(
        static_cast<size_t>(kCapacity) * cut.rows, row_invalid);
    int cursor = 0;
    uint32_t walk = 0x2468aceu;
    for (int expert = 0; expert < kCapacity; ++expert) {
        const int base = cursor;
        int remaining = kRowsPerExpert;
        for (int block = 0; block < cut.tiles; ++block) {
            const int live = std::min(remaining, 2 * omma_m);
            const int advance = live > omma_m ? 2 * omma_m : omma_m;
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

Tables makeTables(const ExpertPlane &gate_up) {
    Tables tables;
    const size_t gate_up_row = static_cast<size_t>(kIntermediate) * (kHidden / 2);
    const size_t gate_up_scale_row =
        static_cast<size_t>(kIntermediate) * (kHidden / nvfp4_block_k);
    std::vector<int64_t> gate_weight(kCapacity);
    std::vector<int64_t> gate_scale(kCapacity);
    std::vector<int64_t> up_weight(kCapacity);
    std::vector<int64_t> up_scale(kCapacity);
    for (int expert = 0; expert < kCapacity; ++expert) {
        gate_weight[expert] =
            reinterpret_cast<int64_t>(gate_up.packed) + expert * 2 * gate_up_row;
        gate_scale[expert] = reinterpret_cast<int64_t>(gate_up.scales) +
                             expert * 2 * gate_up_scale_row;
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
    std::printf(
        "moe-pair-a-index: %d hidden, %d intermediate, %d experts x %d rows = "
        "%d blocks, terms %d, %d samples x %d iterations\n",
        kHidden, kIntermediate, kCapacity, kRowsPerExpert,
        cutRows(kRowsPerExpert).tiles * kCapacity, kTerms, samples, iterations);

    uint32_t state = 0x9e3779b9u;
    const Entry entry = makeEntry();
    ExpertPlane gate_up = makePlane(2 * kIntermediate, kHidden, &state);
    Tables tables = makeTables(gate_up);

    float *activation = deviceElements<float>(
        static_cast<size_t>(kTokens) * kHidden);
    {
        std::vector<float> host(static_cast<size_t>(kTokens) * kHidden);
        for (size_t index = 0; index < host.size(); ++index) {
            host[index] = static_cast<float>(
                static_cast<int>(next(&state) % 2001) - 1000) / 1000.f;
        }
        CHECK(cudaMemcpy(activation, host.data(),
                         host.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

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
    // The identity map the once-a-slice quantisation uses, and the two
    // fragments: the gathered one the shipped kernel reads and the token-major
    // one the variant reads.
    std::vector<uint32_t> identity_host(kTokens);
    for (int row = 0; row < kTokens; ++row) {
        identity_host[row] = static_cast<uint32_t>(row);
    }
    uint32_t *identity = deviceElements<uint32_t>(kTokens);
    CHECK(cudaMemcpy(identity, identity_host.data(), sizeof(uint32_t) * kTokens,
                     cudaMemcpyHostToDevice));

    uint32_t *gathered_frag =
        deviceElements<uint32_t>(fragmentWords(entry.rows, kHidden, kTerms));
    uint32_t *gathered_scale =
        deviceElements<uint32_t>(scaleWords(entry.rows, kHidden, kTerms));
    uint32_t *token_frag =
        deviceElements<uint32_t>(fragmentWords(kTokens, kHidden, kTerms));
    uint32_t *token_scale =
        deviceElements<uint32_t>(scaleWords(kTokens, kHidden, kTerms));
    uint32_t *down_gathered =
        deviceElements<uint32_t>(fragmentWords(entry.rows, kIntermediate, kTerms));
    uint32_t *down_gathered_scale =
        deviceElements<uint32_t>(scaleWords(entry.rows, kIntermediate, kTerms));
    uint32_t *down_token =
        deviceElements<uint32_t>(fragmentWords(entry.rows, kIntermediate, kTerms));
    uint32_t *down_token_scale =
        deviceElements<uint32_t>(scaleWords(entry.rows, kIntermediate, kTerms));

    // Both activation fragments, by the shipped quantiser: the gathered one over
    // the entry's rows, the token-major one over the slice's own rows. The
    // quantiser's grid y counts **row tiles** (`schedule.rows / mma_rows` in the
    // engine), not the tile map's blocks, which are two tiles each.
    moe_quantize_gathered_f32<<<dim3(kHidden / omma_k, entry.rows / omma_m),
                                warp_size>>>(
        activation, row_index, kHidden, gathered_frag, gathered_scale, kTerms);
    moe_quantize_gathered_f32<<<dim3(kHidden / omma_k, kTokens / omma_m),
                                warp_size>>>(
        activation, identity, kHidden, token_frag, token_scale, kTerms);
    CHECK(cudaDeviceSynchronize());

    const dim3 grid(kIntermediate / tile_n, entry.tiles);
    const double shipped = timeLaunch(
        [&]() {
            moe_grouped_gemm_inplace_pair<<<grid, inplace_threads>>>(
                gathered_frag, gathered_scale, tables.gate_weight,
                tables.gate_scale, tables.gate_scale2, tables.up_weight,
                tables.up_scale, tables.up_scale2, tile_expert, tile_base,
                tile_live, nullptr, down_gathered, down_gathered_scale,
                kIntermediate, kHidden, kTerms);
        },
        samples, iterations);
    const double rows_indexed = timeLaunch(
        [&]() {
            moe_grouped_gemm_inplace_pair_rows<<<grid, inplace_threads>>>(
                token_frag, token_scale, row_index, tables.gate_weight,
                tables.gate_scale, tables.gate_scale2, tables.up_weight,
                tables.up_scale, tables.up_scale2, tile_expert, tile_base,
                tile_live, nullptr, down_token, down_token_scale, kIntermediate,
                kHidden, kTerms);
        },
        samples, iterations);
    CHECK(cudaDeviceSynchronize());

    // **The product, word for word.** Re-indexing a fragment must not move a
    // single quantised value, so anything but 0 here is a defect and not a
    // timing result.
    const size_t down_words = fragmentWords(entry.rows, kIntermediate, kTerms);
    const size_t down_scales = scaleWords(entry.rows, kIntermediate, kTerms);
    std::vector<uint32_t> host_gathered(down_words);
    std::vector<uint32_t> host_token(down_words);
    std::vector<uint32_t> host_gathered_scale(down_scales);
    std::vector<uint32_t> host_token_scale(down_scales);
    CHECK(cudaMemcpy(host_gathered.data(), down_gathered,
                     down_words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(host_token.data(), down_token,
                     down_words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(host_gathered_scale.data(), down_gathered_scale,
                     down_scales * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(host_token_scale.data(), down_token_scale,
                     down_scales * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    size_t words_differ = 0;
    for (size_t index = 0; index < down_words; ++index) {
        words_differ += host_gathered[index] != host_token[index] ? 1 : 0;
    }
    size_t scales_differ = 0;
    for (size_t index = 0; index < down_scales; ++index) {
        scales_differ += host_gathered_scale[index] != host_token_scale[index]
                             ? 1
                             : 0;
    }

    std::printf("\n  shipped pair      %8.4f ms\n", shipped);
    std::printf("  rows-indexed      %8.4f ms   %+7.2f %%\n", rows_indexed,
                100.0 * (rows_indexed - shipped) / shipped);
    std::printf(
        "  the bar: +6.1 %% (87 ms of a 15,756 ms sum)  ->  %s\n",
        rows_indexed <= shipped * 1.061 ? "PASS" : "FAIL");
    std::printf("  product: %zu of %zu words differ, %zu of %zu scales\n",
                words_differ, down_words, scales_differ, down_scales);
    // Where the difference lives: a tile-term of 128 fragment words is
    // `(row tile * k_tiles * terms) + k window`, and `reg`/`lane` inside it are
    // `write_fragment`'s own indices.
    int shown = 0;
    for (size_t index = 0; index < down_words && shown < 12; ++index) {
        if (host_gathered[index] == host_token[index]) {
            continue;
        }
        const size_t tile_index = index / (warp_size * omma_a_words);
        const size_t within = index % (warp_size * omma_a_words);
        const size_t lane = within / omma_a_words;
        const size_t reg = within % omma_a_words;
        const size_t m_tile = tile_index / (kIntermediate / omma_k * kTerms);
        const size_t k_window = tile_index % (kIntermediate / omma_k * kTerms);
        const size_t gathered_row = m_tile * omma_m + lane / 4 + 8 * (reg % 2);
        std::printf(
            "    word %zu: tile %zu (rows %zu..%zu) k_window %zu lane %zu "
            "reg %zu -> gathered row %zu token %u (control 0x%08x, rows 0x%08x)\n",
            index, m_tile, m_tile * omma_m, m_tile * omma_m + omma_m - 1,
            k_window, lane, reg, gathered_row, entry.row_index[gathered_row],
            host_gathered[index], host_token[index]);
        shown += 1;
    }
    return words_differ == 0 && scales_differ == 0 ? 0 : 2;
}
