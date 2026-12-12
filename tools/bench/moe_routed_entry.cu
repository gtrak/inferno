// One routed-expert schedule entry, priced in both arithmetics the engine can
// run, at the shape the engine actually launches.
//
// The question, in one line. The `routed_experts` family is 1,001.4 ms a
// 12-layer chunk on rank 3, of which `moe_grouped_dequant_hmma_pair` is 642.2
// and `moe_grouped_dequant_hmma` 303.1 - 94.4 % in two bf16 tensor-core GEMMs -
// and the family arm cannot say whether that is the MMA or the operand path,
// because three quarters of the kernel's instructions are staging either way.
// Nor can it compare arithmetics, because the two rungs launch a different
// number of kernels per entry and the launch count, not the kernel, decides the
// wall (this lane's fp4x2 arm: family -17 %, wall +1.7 %).
//
// So this bench times **the shipped kernels themselves** - `<<<>>>` on the real
// entry points from `moe.cu`, no copied body - over one schedule entry, and
// reports milliseconds an entry and issued TFLOP/s for each arithmetic. The
// entry points are the engine's: a body copied into the harness is how the hyper
// lane's M=32 arm measured the instrument instead of the kernel
// (`.agents/tasks/compute-gap.md`, "The instrument lesson").
//
//   bf16   `moe_grouped_dequant_hmma_pair` + `moe_grouped_dequant_hmma`
//   fp4x1  `moe_quantize_gathered_f32` + 3 x `moe_grouped_gemm_inplace` (terms 1)
//   fp4x2  the same with `terms` 2, plus `moe_silu_quantize` for the down operand
//
// The `rows per expert` sweep is the one ablation that needs no second body: the
// in-place FP4 kernel stages an expert's whole packed slab **once per 32-row
// block**, so the weight bytes an entry reads are `tiles x slab` and the
// arithmetic per byte is proportional to the live rows in the block. The
// engine's entry is ~140 rows a capacity-10 expert (5 blocks, 1,440 rows); the
// sweep says what the same kernel would cost at 464 rows an expert - the shape
// `tools/bench/moe_fused_block.cu` measured - and therefore whether the tile the
// engine launches is anywhere near the one the kernel wants.
//
// Calibration, and it is per **block** rather than per entry because the
// engine's batches are not uniform (experts carry different row counts and the
// last batch of a layer is partial): the shipped kernels cost 12.0-12.4 us a
// block for bf16 and 7.5-7.8 for fp4x2's GEMM, flat from 50 to 150 blocks of an
// entry. The engine's own figures at the 262 k arm are bf16 0.6609 ms (pair +
// down, 1,430 entries) and fp4x2 0.4222 ms of GEMM (1,425 entries), so both
// arithmetics put the engine's mean entry at **54.4 blocks** and the two agree
// to 0.4 % - the shape here is the engine's.
//
// **The quantisers do not calibrate and that is reported, not hidden**: the
// engine spends 0.1208 ms an entry on `moe_quantize_gathered_f32` plus
// `moe_silu_quantize` where this bench spends 0.055, i.e. 2.2x. Those reads go
// through `stream_in`, which is hot here and is not in the engine.
//
// Build: nvcc -gencode arch=compute_120a,code=sm_120a -O3 -std=c++17 \
//            -o /tmp/moe-routed-entry tools/bench/moe_routed_entry.cu
//   (`-arch=sm_120a` emits compute_120.ptx, and ptxas then rejects every
//   block-scaled form in `moe.cu`.)
// Run  : tools/gpu-lock.sh /tmp/moe-routed-entry [samples] [iterations]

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

// The checkpoint's text-path MoE shape and the tier's batch.
constexpr int kHidden = 2560;
constexpr int kIntermediate = 640;
constexpr int kCapacity = 10;  // `provider.capacity` = min(pool, top_k)
// Token rows the gather indexes into: a 4,096-token walk slice.
constexpr int kTokens = 4096;
// Experts an EP=4 shard holds; the entry names `kCapacity` of them.
constexpr int kShardExperts = 128;

// This part's measured instruction ceilings (`tools/bench/mma_family_rate.cu`,
// medians of 7): bf16 `m16n8k16`, and `kind::mxf4nvf4` through the smem +
// `ldmatrix` operand path the kernel uses. The two-term rung issues two MMAs per
// 64-value K window for one product, so its ceiling is the single-term rate
// halved.
constexpr double kBf16Ceiling = 55.73;
constexpr double kFp4Ceiling = 400.43;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "moe-routed-entry: line %d %s: %s\n", line, what,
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

// The schedule's cut of an expert's rows: 32-row blocks, and a last block of 16
// when 16 or fewer rows are left (`planGroupedSchedule`'s `advance`). Returns
// the blocks and the padded rows the kernel actually computes.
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

// One entry's schedule: `kCapacity` experts of `rows_per_expert` gathered rows
// each, laid out back to back in one tile map exactly as `planGroupedSchedule`
// writes it (rows local to the entry, one map slot per block).
struct Entry {
    int rows = 0;   // gathered rows, padded
    int tiles = 0;  // blocks, i.e. map slots
    std::vector<int> tile_expert;
    std::vector<int> tile_base;
    std::vector<int> tile_live;
    std::vector<uint32_t> row_index;
};

Entry makeEntry(int rows_per_expert) {
    Entry entry;
    entry.row_index.assign(
        static_cast<size_t>(kCapacity) * cutRows(rows_per_expert).rows, 0);
    int cursor = 0;
    for (int expert = 0; expert < kCapacity; ++expert) {
        const Cut cut = cutRows(rows_per_expert);
        int remaining = rows_per_expert;
        int base = cursor;
        for (int block = 0; block < cut.tiles; ++block) {
            const int live = std::min(remaining, 2 * omma_m);
            const int advance = live > omma_m ? 2 * omma_m : omma_m;
            entry.tile_expert.push_back(expert);
            entry.tile_base.push_back(base);
            entry.tile_live.push_back(live);
            for (int row = 0; row < advance; ++row) {
                entry.row_index[static_cast<size_t>(cursor + row)] =
                    (row < live) ? static_cast<uint32_t>((cursor + row) % kTokens)
                                 : row_invalid;
            }
            cursor += advance;
            base += advance;
            remaining -= live;
        }
    }
    entry.rows = cursor;
    entry.tiles = static_cast<int>(entry.tile_expert.size());
    return entry;
}

// One expert matrix in the checkpoint's own two planes: `[N, K/2]` packed
// e2m1 nibbles and `[N, K/16]` ue4m3 block scales. Both arithmetics read these
// bytes - the in-place FP4 GEMM as the MMA's operand, the dequantising one as
// the source of a bf16 expansion - so one image serves both.
struct ExpertPlane {
    char *packed = nullptr;
    char *scales = nullptr;
};

ExpertPlane makePlane(int n_cols, int k_cols, int experts, uint32_t *state) {
    ExpertPlane plane;
    const size_t packed_bytes = static_cast<size_t>(experts) * n_cols * (k_cols / 2);
    const size_t scale_bytes = static_cast<size_t>(experts) * n_cols * (k_cols / nvfp4_block_k);
    plane.packed = deviceBytes<char>(packed_bytes);
    plane.scales = deviceBytes<char>(scale_bytes);
    std::vector<uint8_t> host_packed(packed_bytes);
    std::vector<uint8_t> host_scales(scale_bytes);
    for (size_t index = 0; index < packed_bytes; ++index) {
        host_packed[index] = static_cast<uint8_t>(next(state) & 0xffu);
    }
    // An e4m3 byte in the exponent range the checkpoint uses; 0x7f/0xff are the
    // two patterns e4m3 has no NaN for and the decode remaps, so they are left
    // out rather than exercised here.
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

// The per-expert base tables and the per-tensor f32 scales the launch reads.
struct Tables {
    int64_t *gate_weight = nullptr;
    int64_t *gate_scale = nullptr;
    int64_t *up_weight = nullptr;
    int64_t *up_scale = nullptr;
    int64_t *down_weight = nullptr;
    int64_t *down_scale = nullptr;
    float *gate_scale2 = nullptr;
    float *up_scale2 = nullptr;
    float *down_scale2 = nullptr;
};

Tables makeTables(const ExpertPlane &gate_up, const ExpertPlane &down) {
    Tables tables;
    std::vector<int64_t> gate_weight(kCapacity);
    std::vector<int64_t> gate_scale(kCapacity);
    std::vector<int64_t> via_packed(kCapacity);
    const size_t gate_up_row = static_cast<size_t>(kIntermediate) * (kHidden / 2);
    const size_t gate_up_scale_row =
        static_cast<size_t>(kIntermediate) * (kHidden / nvfp4_block_k);
    const size_t down_row = static_cast<size_t>(kHidden) * (kIntermediate / 2);
    const size_t down_scale_row =
        static_cast<size_t>(kHidden) * (kIntermediate / nvfp4_block_k);
    for (int expert = 0; expert < kCapacity; ++expert) {
        // gate is rows [0, intermediate) of the gate_up plane, up the rest: the
        // checkpoint's `[2 * intermediate, hidden]` interleave.
        gate_weight[expert] =
            reinterpret_cast<int64_t>(gate_up.packed) + expert * 2 * gate_up_row;
        gate_scale[expert] =
            reinterpret_cast<int64_t>(gate_up.scales) + expert * 2 * gate_up_scale_row;
        via_packed[expert] = 0;
    }
    tables.gate_weight = deviceBytes<int64_t>(sizeof(int64_t) * kCapacity);
    tables.gate_scale = deviceBytes<int64_t>(sizeof(int64_t) * kCapacity);
    tables.up_weight = deviceBytes<int64_t>(sizeof(int64_t) * kCapacity);
    tables.up_scale = deviceBytes<int64_t>(sizeof(int64_t) * kCapacity);
    std::vector<int64_t> up_weight(kCapacity);
    std::vector<int64_t> up_scale(kCapacity);
    std::vector<int64_t> down_weight(kCapacity);
    std::vector<int64_t> down_scale(kCapacity);
    for (int expert = 0; expert < kCapacity; ++expert) {
        up_weight[expert] = gate_weight[expert] + gate_up_row;
        up_scale[expert] = gate_scale[expert] + gate_up_scale_row;
        down_weight[expert] =
            reinterpret_cast<int64_t>(down.packed) + expert * down_row;
        down_scale[expert] =
            reinterpret_cast<int64_t>(down.scales) + expert * down_scale_row;
    }
    CHECK(cudaMemcpy(tables.gate_weight, gate_weight.data(),
                     sizeof(int64_t) * kCapacity, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(tables.gate_scale, gate_scale.data(),
                     sizeof(int64_t) * kCapacity, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(tables.up_weight, up_weight.data(),
                     sizeof(int64_t) * kCapacity, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(tables.up_scale, up_scale.data(),
                     sizeof(int64_t) * kCapacity, cudaMemcpyHostToDevice));
    tables.down_weight = deviceBytes<int64_t>(sizeof(int64_t) * kCapacity);
    tables.down_scale = deviceBytes<int64_t>(sizeof(int64_t) * kCapacity);
    CHECK(cudaMemcpy(tables.down_weight, down_weight.data(),
                     sizeof(int64_t) * kCapacity, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(tables.down_scale, down_scale.data(),
                     sizeof(int64_t) * kCapacity, cudaMemcpyHostToDevice));
    std::vector<float> scales(kCapacity, 1.0f / (6.0f * 448.0f));
    tables.gate_scale2 = deviceElements<float>(kCapacity);
    tables.up_scale2 = deviceElements<float>(kCapacity);
    tables.down_scale2 = deviceElements<float>(kCapacity);
    for (float *table : {tables.gate_scale2, tables.up_scale2, tables.down_scale2}) {
        CHECK(cudaMemcpy(table, scales.data(), sizeof(float) * kCapacity,
                         cudaMemcpyHostToDevice));
    }
    (void)via_packed;
    return tables;
}

// The device-side schedule: three int arrays and the gather map.
struct Schedule {
    int *tile_expert = nullptr;
    int *tile_base = nullptr;
    int *tile_live = nullptr;
    uint32_t *row_index = nullptr;
};

Schedule makeSchedule(const Entry &entry) {
    Schedule schedule;
    const size_t tiles = static_cast<size_t>(entry.tiles);
    schedule.tile_expert = deviceBytes<int>(sizeof(int) * tiles);
    schedule.tile_base = deviceBytes<int>(sizeof(int) * tiles);
    schedule.tile_live = deviceBytes<int>(sizeof(int) * tiles);
    schedule.row_index =
        deviceBytes<uint32_t>(sizeof(uint32_t) * entry.row_index.size());
    CHECK(cudaMemcpy(schedule.tile_expert, entry.tile_expert.data(),
                     sizeof(int) * tiles, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(schedule.tile_base, entry.tile_base.data(),
                     sizeof(int) * tiles, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(schedule.tile_live, entry.tile_live.data(),
                     sizeof(int) * tiles, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(schedule.row_index, entry.row_index.data(),
                     sizeof(uint32_t) * entry.row_index.size(),
                     cudaMemcpyHostToDevice));
    return schedule;
}

// Words one quantised activation plane occupies, per `pack_nvfp4`: one 32-lane
// fragment tile per (16 rows, 64 K) and one scale word per lane per tile.
size_t activationWords(int rows, int k_cols, int terms) {
    const size_t tiles = static_cast<size_t>(rows / omma_m) * (k_cols / omma_k);
    return tiles * warp_size * omma_a_words * static_cast<size_t>(terms) * 4;
}

size_t activationScaleWords(int rows, int k_cols, int terms) {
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

double usefulFlop(int rows_per_expert) {
    return static_cast<double>(kCapacity) * rows_per_expert * 2.0 *
           (2.0 * kIntermediate * kHidden + static_cast<double>(kHidden) * kIntermediate);
}

struct Row {
    const char *name;
    double gemm_ms;
    double quantize_ms;
    double flop;
    double ceiling;
    int blocks;
    // Kernel launches one schedule entry costs under this rung. It is the
    // column the engine's wall turned on: 5 launches an entry at 262 k measured
    // +4,265 launches = 503 ms of wall against a 171 ms family saving.
    int launches;
};

void report(const Row &row) {
    const double useful = row.flop;
    const double entry_ms = row.gemm_ms + row.quantize_ms;
    // The MMA floor: the FLOP the entry issues over the ceiling of the
    // instruction the rung uses. What the kernel spends beyond it is the
    // operand path, and that is the number this bench exists to name.
    const double floor_ms = row.flop / row.ceiling / 1e9;
    std::printf(
        "  %-7s gemm %7.4f  quant %6.4f  entry %7.4f ms  %6.2f us/block  "
        "useful %6.2f TF = %5.1f %% of %6.2f  mma floor %6.4f ms (%4.1f %%)\n",
        row.name, row.gemm_ms, row.quantize_ms, entry_ms,
        1000.0 * entry_ms / static_cast<double>(row.blocks), useful / entry_ms / 1e9,
        100.0 * (useful / entry_ms / 1e9) / row.ceiling, row.ceiling, floor_ms,
        100.0 * floor_ms / row.gemm_ms);
    std::printf("          %d launches an entry\n", row.launches);
}

}  // namespace

int main(int argc, char **argv) {
    const int samples = argc > 1 ? std::atoi(argv[1]) : 7;
    const int iterations = argc > 2 ? std::atoi(argv[2]) : 30;
    std::printf(
        "moe-routed-entry: capacity %d experts, %d hidden, %d intermediate, "
        "%d samples x %d iterations\n",
        kCapacity, kHidden, kIntermediate, samples, iterations);

    uint32_t state = 0x9e3779b9u;
    // 128 experts of each plane is what an EP=4 shard holds; the entry names ten
    // of them, and the layout is per expert so the tables can point anywhere.
    ExpertPlane gate_up = makePlane(2 * kIntermediate, kHidden, kShardExperts, &state);
    ExpertPlane down = makePlane(kHidden, kIntermediate, kShardExperts, &state);

    Tables tables = makeTables(gate_up, down);
    float *activation = deviceElements<float>(static_cast<size_t>(kTokens) * kHidden);
    {
        std::vector<float> host(static_cast<size_t>(kTokens) * kHidden);
        for (size_t index = 0; index < host.size(); ++index) {
            host[index] = static_cast<float>(static_cast<int>(next(&state) % 2001) - 1000) / 1000.f;
        }
        CHECK(cudaMemcpy(activation, host.data(), host.size() * sizeof(float),
                         cudaMemcpyHostToDevice));
    }

    std::printf(
        "\n  rows/expert is the sweep: the engine's entry is ~140 (5 blocks, "
        "1,440 rows).\n"
        "  Calibration: the engine's entry is 54.4 blocks (bf16 0.6609 ms, fp4x2 GEMM\n"
        "  0.4222 ms an entry).\n\n");

    for (int rows_per_expert : {140, 176, 464}) {
        const Entry entry = makeEntry(rows_per_expert);
        const Schedule schedule = makeSchedule(entry);
        const double useful = usefulFlop(rows_per_expert);
        const int tiles = entry.tiles;
        std::printf("entry rows/expert %d: %d experts, %d blocks, %d padded rows\n",
                    rows_per_expert, kCapacity, tiles, entry.rows);

        // --- bf16: the shipped pair and down, over f32 rows through the gather.
        float *gate_up_out =
            deviceElements<float>(static_cast<size_t>(entry.rows) * 2 * kIntermediate);
        float *down_out = deviceElements<float>(static_cast<size_t>(entry.rows) * kHidden);
        CHECK(cudaFuncSetAttribute(reinterpret_cast<const void *>(moe_grouped_dequant_hmma),
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   dq_shared_bytes));
        CHECK(cudaFuncSetAttribute(reinterpret_cast<const void *>(moe_grouped_dequant_hmma_pair),
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   dq_shared_bytes));
        const double pair_ms = timeLaunch(
            [&]() {
                moe_grouped_dequant_hmma_pair<<<dim3(kIntermediate / dq_pair_columns, tiles),
                                               dq_threads, dq_shared_bytes>>>(
                    activation, schedule.row_index, tables.gate_weight, tables.gate_scale,
                    tables.gate_scale2, tables.up_weight, tables.up_scale, tables.up_scale2,
                    schedule.tile_expert, schedule.tile_base, schedule.tile_live,
                    gate_up_out, kIntermediate, kHidden, 2 * kIntermediate);
            },
            samples, iterations);
        const double down_ms = timeLaunch(
            [&]() {
                moe_grouped_dequant_hmma<<<dim3(kHidden / dq_n_block, tiles), dq_threads,
                                          dq_shared_bytes>>>(
                    activation, schedule.row_index, tables.down_weight, tables.down_scale,
                    tables.down_scale2, schedule.tile_expert, schedule.tile_base,
                    schedule.tile_live, nullptr, down_out, kHidden, kIntermediate, kHidden, 0);
            },
            samples, iterations);
        report({"bf16", pair_ms + down_ms, 0.0, useful, kBf16Ceiling, tiles, 2});

        // --- fp4: quantise the gathered rows, then three in-place GEMMs.
        for (int terms : {1, 2}) {
            uint32_t *a_frag = deviceBytes<uint32_t>(
                activationWords(entry.rows, kHidden, terms));
            uint32_t *a_scale = deviceBytes<uint32_t>(
                activationScaleWords(entry.rows, kHidden, terms));
            uint32_t *down_frag = deviceBytes<uint32_t>(
                activationWords(entry.rows, kIntermediate, terms));
            uint32_t *down_scale = deviceBytes<uint32_t>(
                activationScaleWords(entry.rows, kIntermediate, terms));
            const double quantize_ms = timeLaunch(
                [&]() {
                    moe_quantize_gathered_f32<<<dim3(kHidden / omma_k, tiles), warp_size>>>(
                        activation, schedule.row_index, kHidden, a_frag, a_scale, terms);
                },
                samples, iterations);
            const double silu_ms = timeLaunch(
                [&]() {
                    moe_silu_quantize<<<dim3(kIntermediate / omma_k, tiles), warp_size>>>(
                        gate_up_out, schedule.row_index, kIntermediate, down_frag,
                        down_scale, terms);
                },
                samples, iterations);
            float *fp4_gate_up = gate_up_out;
            const double gate_ms = timeLaunch(
                [&]() {
                    moe_grouped_gemm_inplace<<<dim3(kIntermediate / tile_n, tiles),
                                               inplace_threads>>>(
                        a_frag, a_scale, tables.gate_weight, tables.gate_scale,
                        tables.gate_scale2, schedule.tile_expert, schedule.tile_base,
                        schedule.tile_live, nullptr, fp4_gate_up, kIntermediate, kHidden,
                        2 * kIntermediate, 0, tiles, terms);
                },
                samples, iterations);
            const double up_ms = timeLaunch(
                [&]() {
                    moe_grouped_gemm_inplace<<<dim3(kIntermediate / tile_n, tiles),
                                               inplace_threads>>>(
                        a_frag, a_scale, tables.up_weight, tables.up_scale,
                        tables.up_scale2, schedule.tile_expert, schedule.tile_base,
                        schedule.tile_live, nullptr, fp4_gate_up, kIntermediate, kHidden,
                        2 * kIntermediate, kIntermediate, tiles, terms);
                },
                samples, iterations);
            const double inplace_down_ms = timeLaunch(
                [&]() {
                    moe_grouped_gemm_inplace<<<dim3(kHidden / tile_n, tiles),
                                               inplace_threads>>>(
                        down_frag, down_scale, tables.down_weight, tables.down_scale,
                        tables.down_scale2, schedule.tile_expert, schedule.tile_base,
                        schedule.tile_live, nullptr, down_out, kHidden, kIntermediate,
                        kHidden, 0, tiles, terms);
                },
                samples, iterations);
            const double ceiling = terms == 1 ? kFp4Ceiling : kFp4Ceiling / 2.0;
            report({terms == 1 ? "fp4x1" : "fp4x2", gate_ms + up_ms + inplace_down_ms,
                    quantize_ms + silu_ms, useful, ceiling, tiles, 5});
            // The same entry with gate and up in **one** launch and
            // `silu * up` quantised in its epilogue (`moe_grouped_gemm_inplace_pair`):
            // the shipped three launches plus the quantiser, against the pair
            // plus the quantiser. Launched last, so it overwrites the down
            // operand the measurements above have already read.
            const double fused_pair_ms = timeLaunch(
                [&]() {
                    moe_grouped_gemm_inplace_pair<<<dim3(kIntermediate / tile_n, tiles),
                                                    inplace_threads>>>(
                        a_frag, a_scale, tables.gate_weight, tables.gate_scale,
                        tables.gate_scale2, tables.up_weight, tables.up_scale,
                        tables.up_scale2, schedule.tile_expert, schedule.tile_base,
                        schedule.tile_live, nullptr, down_frag, down_scale, kIntermediate,
                        kHidden, terms);
                },
                samples, iterations);
            report({terms == 1 ? "fp4x1pr" : "fp4x2pr",
                    fused_pair_ms + inplace_down_ms, quantize_ms, useful, ceiling,
                    tiles, 3});
            std::printf(
                "          gate %.4f  up %.4f  down %.4f  quantise %.4f  silu %.4f"
                "  pair %.4f ms\n",
                gate_ms, up_ms, inplace_down_ms, quantize_ms, silu_ms, fused_pair_ms);
            CHECK(cudaFree(a_frag));
            CHECK(cudaFree(a_scale));
            CHECK(cudaFree(down_frag));
            CHECK(cudaFree(down_scale));
        }
        CHECK(cudaFree(gate_up_out));
        CHECK(cudaFree(down_out));
        std::printf("\n");
    }

    std::printf(
        "Read the rows against the engine's own per-entry figures: any row that\n"
        "does not reproduce them is the bench's shape, not the kernel's cost.\n");
    return 0;
}
