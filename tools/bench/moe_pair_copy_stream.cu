// The gate/up **pair** at the engine's launch shape, cold, **with a concurrent
// H2D slab copy stream** — the engine-vs-bench residual probe.
//
// `moe_pair_engine_shape.cu` measures the same launch with the card idle:
// DRAM-cold at rank 1's 71 rows/expert it read 0.1551 ms at 300 blocks
// (`tile_n` 64; 600 blocks at the shipped `tile_n` 32 read 0.1379 ms), while
// the engine's warm forward read 0.1912 ms a launch on rank 1 (1.23x), 1.10x
// on rank 0 — the one rank whose warm forward moved **zero** slabs
// (`.agents/tasks/routed-experts-warm-shape-2026-12-16.md` §2). The residual
// therefore looked like the concurrent H2D slab copies the other ranks carry
// during the forward (rank 1: 508 slabs = 1.40 GB over a 1.9 s forward).
// Measured: at the engine's rate (one copy a launch of 2.76 MB per 3 pair
// launches) the copies cost +2.4 % (0.1553 -> 0.1590), so they are ~10 % of
// the residual, not the cause (`.agents/tasks/routed-experts-pair-levers-2026-12-16.md`).
//
// This bench adds that copy stream: a pinned host slab (2,764,800 B, the
// engine's tier slab stride) is DMA'd into a device buffer on a non-blocking
// stream while the pair launches run on stream 0. `copy_every` N issues one
// 2.76 MB copy per N pair launches (N = 1 saturates the link — the upper
// bound; N = 4..16 is the engine's duty cycle, ~0.36 copies a launch).
//
// It also takes the batch `capacity` as a runtime argument, so the
// 10-expert batch (the engine's `provider.capacity`, 18.4 MB unique weights a
// launch at rows 71) can be compared with a 5-expert batch (9.2 MB unique, 2x
// launches) under the same copy pressure — measured 1.14x slower per
// 10-expert equivalent, so a 5-expert batch loses.
//
// Build: nvcc -gencode arch=compute_120a,code=sm_120a -O3 -std=c++17 \
//            -o /tmp/moe-pair-copy tools/bench/moe_pair_copy_stream.cu
// Run  : tools/gpu-lock.sh /tmp/moe-pair-copy [samples] [iters] [rows] [terms]
//                            [batches] [capacity] [copy_every]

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
constexpr int kShardExperts = 128;
constexpr int kTokens = 2048;
// One tier slab: gate+up packed 2 x 640 x 1280, gate+up scales 2 x 640 x 160,
// down packed 2560 x 320, down scales 2560 x 40 — the engine's stride.
constexpr size_t kSlabBytes = 2764800;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "moe-pair-copy: line %d %s: %s\n", line, what,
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
double timeLaunch(Launch launch, int samples, int iterations,
                  cudaStream_t copy_stream, bool drain_copy) {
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
        if (drain_copy) {
            CHECK(cudaStreamSynchronize(copy_stream));
        }
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

struct Cut {
    int tiles;
    int rows;
};

// `planGroupedSchedule`'s cut: a block of `tile_rows` gathered rows and a last
// block of 16 when 16 or fewer rows are left.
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

Entry makeEntry(int rows_per_expert, int capacity) {
    Entry entry;
    const Cut cut = cutRows(rows_per_expert);
    entry.row_index.assign(static_cast<size_t>(capacity) * cut.rows,
                           row_invalid);
    int cursor = 0;
    uint32_t walk = 0x2468aceu;
    for (int expert = 0; expert < capacity; ++expert) {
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

}  // namespace

int main(int argc, char **argv) {
    const int samples = argc > 1 ? std::atoi(argv[1]) : 7;
    const int iterations = argc > 2 ? std::atoi(argv[2]) : 50;
    const int rows_per_expert = argc > 3 ? std::atoi(argv[3]) : 44;
    const int terms = argc > 4 ? std::atoi(argv[4]) : 2;
    int batches = argc > 5 ? std::atoi(argv[5]) : 12;  // slab batches rotated
    const int capacity = argc > 6 ? std::atoi(argv[6]) : 10;
    const int copy_every = argc > 7 ? std::atoi(argv[7]) : 0;
    if (capacity < 1 || capacity > 16 || batches < 1) {
        std::fprintf(stderr, "moe-pair-copy: bad capacity/batches\n");
        return 2;
    }
    if (batches * capacity > kShardExperts) {
        batches = kShardExperts / capacity;
    }
    const Cut cut = cutRows(rows_per_expert);
    const int entries = cut.tiles * capacity;
    std::printf("pair-copy: %d experts x %d rows = %d entries, grid (%d, %d)"
                " = %d blocks, %d batches x %d slabs, terms %d, copy_every %d\n",
                capacity, rows_per_expert, entries, kIntermediate / tile_n,
                entries, entries * (kIntermediate / tile_n), batches,
                capacity, terms, copy_every);

    uint32_t state = 0x9e3779b9u;
    const Entry entry = makeEntry(rows_per_expert, capacity);
    ExpertPlane gate_up = makePlane(2 * kIntermediate, kHidden, &state);
    const size_t gate_up_row = static_cast<size_t>(kIntermediate) * (kHidden / 2);
    const size_t gate_up_scale_row =
        static_cast<size_t>(kIntermediate) * (kHidden / nvfp4_block_k);
    std::vector<int64_t> gate_weight(kShardExperts), gate_scale(kShardExperts);
    std::vector<int64_t> up_weight(kShardExperts), up_scale(kShardExperts);
    for (int slab = 0; slab < kShardExperts; ++slab) {
        gate_weight[slab] = reinterpret_cast<int64_t>(gate_up.packed) +
                            slab * 2 * gate_up_row;
        gate_scale[slab] = reinterpret_cast<int64_t>(gate_up.scales) +
                           slab * 2 * gate_up_scale_row;
        up_weight[slab] = gate_weight[slab] + gate_up_row;
        up_scale[slab] = gate_scale[slab] + gate_up_scale_row;
    }
    int64_t *gw = deviceElements<int64_t>(kShardExperts);
    int64_t *gs = deviceElements<int64_t>(kShardExperts);
    int64_t *uw = deviceElements<int64_t>(kShardExperts);
    int64_t *us = deviceElements<int64_t>(kShardExperts);
    CHECK(cudaMemcpy(gw, gate_weight.data(), sizeof(int64_t) * kShardExperts,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(gs, gate_scale.data(), sizeof(int64_t) * kShardExperts,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(uw, up_weight.data(), sizeof(int64_t) * kShardExperts,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(us, up_scale.data(), sizeof(int64_t) * kShardExperts,
                     cudaMemcpyHostToDevice));
    std::vector<float> scales(kShardExperts, 1.0f / (6.0f * 448.0f));
    float *gs2 = deviceElements<float>(kShardExperts);
    float *us2 = deviceElements<float>(kShardExperts);
    CHECK(cudaMemcpy(gs2, scales.data(), sizeof(float) * kShardExperts,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(us2, scales.data(), sizeof(float) * kShardExperts,
                     cudaMemcpyHostToDevice));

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
    uint32_t *token_frag = deviceElements<uint32_t>(fragmentWords(kTokens, kHidden, terms));
    uint32_t *token_scale = deviceElements<uint32_t>(scaleWords(kTokens, kHidden, terms));
    moe_quantize_gathered_f32<<<dim3(kHidden / omma_k, kTokens / omma_m), warp_size>>>(
        activation, identity, kHidden, token_frag, token_scale, terms);
    const size_t tiles = static_cast<size_t>(entry.tiles);
    int *tile_expert = deviceElements<int>(tiles);
    int *tile_base = deviceElements<int>(tiles);
    int *tile_live = deviceElements<int>(tiles);
    uint32_t *row_index = deviceElements<uint32_t>(entry.row_index.size());
    CHECK(cudaMemcpy(tile_expert, entry.tile_expert.data(), sizeof(int) * tiles, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(tile_base, entry.tile_base.data(), sizeof(int) * tiles, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(tile_live, entry.tile_live.data(), sizeof(int) * tiles, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(row_index, entry.row_index.data(), sizeof(uint32_t) * entry.row_index.size(),
                     cudaMemcpyHostToDevice));
    uint32_t *gathered_frag = deviceElements<uint32_t>(fragmentWords(entry.rows, kHidden, terms));
    uint32_t *gathered_scale = deviceElements<uint32_t>(scaleWords(entry.rows, kHidden, terms));
    moe_gather_frag<<<dim3(kHidden / omma_k, entry.rows / omma_m), warp_size>>>(
        token_frag, token_scale, row_index, kHidden, terms, gathered_frag, gathered_scale);
    uint32_t *down_frag = deviceElements<uint32_t>(fragmentWords(entry.rows, kIntermediate, terms));
    uint32_t *down_scale = deviceElements<uint32_t>(scaleWords(entry.rows, kIntermediate, terms));
    CHECK(cudaDeviceSynchronize());

    // The concurrent copy stream: a pinned host slab DMA'd into VRAM while the
    // pair launches run, the engine's own slab stride.
    char *copy_src = nullptr;
    CHECK(cudaHostAlloc(&copy_src, kSlabBytes, cudaHostAllocDefault));
    std::memset(copy_src, 0x5a, kSlabBytes);
    char *copy_dst = deviceBytes<char>(kSlabBytes);
    cudaStream_t copy_stream = nullptr;
    CHECK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));

    const dim3 grid(kIntermediate / tile_n, entry.tiles);
    {
        const size_t down_words = fragmentWords(entry.rows, kIntermediate, terms);
        const size_t down_scales = scaleWords(entry.rows, kIntermediate, terms);
        std::vector<uint32_t> host_words(down_words), host_scales(down_scales);
        moe_grouped_gemm_inplace_pair<<<grid, inplace_threads>>>(
            gathered_frag, gathered_scale, gw, gs, gs2, uw, us, us2, tile_expert,
            tile_base, tile_live, nullptr, down_frag, down_scale, kIntermediate,
            kHidden, terms);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(host_words.data(), down_frag, down_words * 4, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(host_scales.data(), down_scale, down_scales * 4, cudaMemcpyDeviceToHost));
        uint64_t hash = 0xcbf29ce484222325ull;
        for (size_t i = 0; i < down_words; ++i) hash = (hash ^ host_words[i]) * 0x100000001b3ull;
        for (size_t i = 0; i < down_scales; ++i) hash = (hash ^ host_scales[i]) * 0x100000001b3ull;
        std::printf("  product: fnv %016llx\n", (unsigned long long)hash);
    }
    struct Arm { const char *name; int rotate; int copy; };
    std::vector<Arm> arms;
    arms.push_back({"hot  (one batch, L2-resident)", 0, 0});
    arms.push_back({"cold (rotating batches)", 1, 0});
    if (copy_every > 0) {
        arms.push_back({"cold + H2D copy stream", 1, copy_every});
    }
    for (Arm arm : arms) {
        int call = 0;
        const double ms = timeLaunch(
            [&]() {
                const int offset = arm.rotate ? (call % batches) * capacity : 0;
                if (arm.copy > 0 && (call % arm.copy) == 0) {
                    CHECK(cudaMemcpyAsync(copy_dst, copy_src, kSlabBytes,
                                          cudaMemcpyHostToDevice, copy_stream));
                }
                call += 1;
                moe_grouped_gemm_inplace_pair<<<grid, inplace_threads>>>(
                    gathered_frag, gathered_scale, gw + offset, gs + offset,
                    gs2 + offset, uw + offset, us + offset, us2 + offset,
                    tile_expert, tile_base, tile_live, nullptr, down_frag,
                    down_scale, kIntermediate, kHidden, terms);
            },
            samples, iterations, copy_stream, arm.copy > 0);
        std::printf("  %-30s %8.4f ms a batch (%.3f us a block)\n", arm.name, ms,
                    ms * 1000.0 / (grid.x * grid.y));
    }
    CHECK(cudaStreamDestroy(copy_stream));
    CHECK(cudaFreeHost(copy_src));
    return 0;
}
