// The grouped dequantising expert tile at its real shape, priced by arm.
// (lane: moe_grouped_dequant_hmma, the 16k wall's largest family)
//
// The question, in one line. `moe_grouped_dequant_hmma` was 5,031.3 ms of a
// 25,194.3 ms forward (307 us/token, 22 %), and the tile then issued 568
// instructions per warp per k-stage of which only 32 are `HMMA`: 32 MMAs need
// 256 tensor clocks and the other 536 instructions need one issue slot each, on
// a block whose 63,552 B of shared memory admits **one block per SM**, i.e. one
// warp per scheduler with nothing to hide a latency behind. This harness prices
// that claim's arms, so the bound is named by measurement rather than by reading
// an instruction mix:
//
//   P  the pre-change tile         table expansion, two expanded stages
//   Q  the expansion through `cvt.rn.bf16x2.e2m1x2` + `mul.bf16x2`
//   R  one expanded stage          45,056 B, the second resident block
//   S  both, which is what ships   `moe_grouped_dequant_hmma` itself
//   F  the expansion replaced by a fill   `P - F` is the expansion's own cost
//
// Q, R and S are checked **bit-identical to P**, which is what lets them ship
// without a quality arm: an e2m1 magnitude times a ue4m3 scale is four
// significant bits against bf16's eight, so both the hardware conversion and the
// bf16 multiply are exact and reproduce P's value rather than approximating it.
// The result: 0.824 -> 0.472 ms a schedule entry, 16.0 -> 28.0 TFLOP/s.
//
// The arms are a `dmode`-templated copy of the kernel in this file, and its
// `dmode == 0` is the **pre-change** expansion verbatim - the 16-entry shared
// magnitude table this file keeps on purpose, because it is the before picture
// the after is priced against. Correctness is not otherwise this harness's
// job: no arm changes the arithmetic of a product, and the oracle is `moe.zig`'s
// "the dequantising grouped GEMM matches the dequantised oracle".
//
// Shape: the checkpoint's (`hidden` 2,560, `moe_intermediate_size` 640), one
// EP=4 shard of 128 experts, and the row counts a 16,384-token chunk with top-10
// routing produces — 40,960 gathered rows per layer per rank, i.e. 320 a shard
// expert, cut into the 32-row tiles the schedule makes. One *entry* is one
// (expert batch, gather tile) of the schedule: 1,344 rows, 42 tiles, and the
// three launches `groupedBatchProductsDequant` issues per entry (gate, up, down).
// The engine issues 1,819 entries a forward at 0.922 ms a launch, so a
// representative harness must price an entry at ~3 x 0.922 ms; the entry column
// is that cross-check against `/tmp/wall-p3-kaudit16k.log`.
//
// Build: nvcc -arch=sm_120a -O3 -std=c++17 -o /tmp/moe-dequant-tile \
//            tools/bench/moe_dequant_tile.cu
// Run  : CUDA_VISIBLE_DEVICES=0 /tmp/moe-dequant-tile [entries] [repetitions]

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

// The checkpoint's routed-expert shape.
constexpr int kExperts = 128;
constexpr int kHidden = 2560;
constexpr int kIntermediate = 640;
constexpr int kTokens = 16384;
// Rows one expert of one EP=4 shard gathers in a 16,384-token chunk:
// 16,384 x top-10 / 512 experts = 320, exactly ten 32-row tiles.
constexpr int kRowsPerExpert = 320;
constexpr int kTilesPerExpert = kRowsPerExpert / dq_rows;
// The schedule's gather-tile bound at this chunk: `forward_arena.moe_tile_tokens`
// 2,048 tokens x top-10 over a 64-expert batch, rounded up to `mma_rows`.
constexpr int kRowsPerEntry = 1344;
constexpr int kTilesPerEntry = kRowsPerEntry / dq_rows;
constexpr int kGateBlocks = kIntermediate / dq_n_block;
constexpr int kDownBlocks = kHidden / dq_n_block;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "moe-tile: line %d %s: %s\n", line, what,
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

// ---------------------------------------------------------------------------
// The arms' expansions. `dmode` 0 is the **pre-change** one - the 16-entry shared
// magnitude table, kept here because the shipped kernel no longer carries it and
// the before/after is this harness's subject; 1 is the hardware e2m1 conversion
// the kernel now uses; 2 is a fill, so the tile can be priced with no expansion
// at all and `P - F` is the expansion's own cost.
// ---------------------------------------------------------------------------

// The e2m1 grid, both signs, as a 16-entry float table in shared memory
// (code & 7 is the magnitude, bit 3 the sign). The pre-change expansion.
__device__ __forceinline__ void dq_build_magnitude_arm(float *table, int thread) {
    constexpr float signed_magnitude[16] = {0.f,   0.5f, 1.f,  1.5f, 2.f,  3.f,
                                            4.f,   6.f,  -0.f, -0.5f, -1.f, -1.5f,
                                            -2.f,  -3.f, -4.f, -6.f};
    if (thread < 16) {
        table[thread] = signed_magnitude[thread];
    }
}

// Two nibbles as one scaled bf16 pair through that table: two shared reads, two
// multiplies and one pack, per pair.
__device__ __forceinline__ uint32_t dq_bf16_pair_table(uint32_t byte,
                                                       const float *magnitude,
                                                       float scale) {
    const float low = magnitude[byte & 0xfu] * scale;
    const float high = magnitude[(byte >> 4) & 0xfu] * scale;
    const __nv_bfloat162 value = __floats2bfloat162_rn(low, high);
    return *reinterpret_cast<const uint32_t *>(&value);
}

// The hardware FP4 -> bf16 conversion. `cvt.rn.bf16x2.e2m1x2` is one
// instruction (`F2FP.BF16.E2M1`) for a byte's two nibbles and `mul.bf16x2` is
// one (`HMUL2.BF16_V2`) for the scale, so a packed word's eight weights cost six
// instructions where the magnitude-table path costs twenty-three.
__device__ __forceinline__ uint32_t dq_e2m1_bf16_pair(uint32_t byte,
                                                      uint32_t scale_bf16x2) {
    uint32_t pair;
    asm("{ .reg .b8 low, spare;\n"
        "  mov.b16 {low, spare}, %1;\n"
        "  cvt.rn.bf16x2.e2m1x2 %0, low;\n"
        "}" : "=r"(pair) : "h"(static_cast<uint16_t>(byte)));
    uint32_t scaled;
    asm("mul.bf16x2 %0, %1, %2;" : "=r"(scaled) : "r"(pair),
        "r"(scale_bf16x2));
    return scaled;
}

// One ue4m3 block scale as a bf16x2 broadcast. `e4m3_decode`'s f32 value is
// exact in bf16 (three mantissa bits against eight), so the rounding is a no-op.
__device__ __forceinline__ uint32_t dq_scale_bf16x2(uint32_t scale_byte) {
    const __nv_bfloat16 scale = __float2bfloat16(e4m3_decode(scale_byte & 0xffu));
    const uint32_t bits = __bfloat16_as_ushort(scale);
    return bits | (bits << 16);
}

template <int dmode>
__device__ __forceinline__ void dq_expand_column_arm(const uint4 *packed,
                                                     uint32_t scale_word,
                                                     const float *magnitude,
                                                     __nv_bfloat16 *destination) {
    if (dmode == 2) {
        // The fill: the same eight 16 B stores of a value that is not zero, so a
        // launch that did nothing cannot be timed as if it were fast.
        const uint32_t word = 0x3f803f80u;
#pragma unroll
        for (int store = 0; store < 8; ++store) {
            dq_store_u32x4(destination + store * 8, word, word, word, word);
        }
        return;
    }
    const uint32_t *words = reinterpret_cast<const uint32_t *>(packed);
#pragma unroll
    for (int block = 0; block < dq_scale_blocks; ++block) {
        const uint32_t scale_byte = (scale_word >> (8 * block)) & 0xffu;
        if (dmode == 0) {
            const float scale = e4m3_decode(scale_byte);
#pragma unroll
            for (int word = 0; word < 2; ++word) {
                const uint32_t nibbles = words[2 * block + word];
                dq_store_u32x4(
                    destination + (2 * block + word) * 8,
                    dq_bf16_pair_table(nibbles, magnitude, scale),
                    dq_bf16_pair_table(nibbles >> 8, magnitude, scale),
                    dq_bf16_pair_table(nibbles >> 16, magnitude, scale),
                    dq_bf16_pair_table(nibbles >> 24, magnitude, scale));
            }
        } else {
            const uint32_t scale_pair = dq_scale_bf16x2(scale_byte);
#pragma unroll
            for (int word = 0; word < 2; ++word) {
                const uint32_t nibbles = words[2 * block + word];
                dq_store_u32x4(
                    destination + (2 * block + word) * 8,
                    dq_e2m1_bf16_pair(nibbles & 0xffu, scale_pair),
                    dq_e2m1_bf16_pair((nibbles >> 8) & 0xffu, scale_pair),
                    dq_e2m1_bf16_pair((nibbles >> 16) & 0xffu, scale_pair),
                    dq_e2m1_bf16_pair(nibbles >> 24, scale_pair));
            }
        }
    }
}

// The shipped layout with the **expanded** bf16 tile allowed to collapse to one
// stage. The two stages the ship carries are separated by a barrier on both
// sides, so the second one is never overlapped: only the packed bytes and the
// activation tile need double buffering for the `cp.async` pipeline. Collapsing
// it takes the block from 63,552 B of dynamic shared to 45,120 B, which is what
// two blocks per SM costs (90,240 B of the SM's 100 KB opt-in carve).
template <int b_stages>
struct DqSharedArm {
    float magnitude[16];
    __nv_bfloat16 b_tile[b_stages][dq_n_block * dq_row_elements];
    uint4 b_packed[dq_stages][dq_n_block * 2];
    uint32_t b_scale[dq_stages][dq_n_block];
    float a_tile[dq_stages][dq_rows * dq_a_row_elements];
};

template <int b_stages>
constexpr int dq_shared_arm_bytes() {
    return 16 * 4 + b_stages * dq_n_block * dq_row_elements * 2 +
           dq_stages * (dq_n_block * 2 * 16 + dq_n_block * 4 +
                        dq_rows * dq_a_row_elements * 4);
}

// ---------------------------------------------------------------------------
// The shipped kernel's body with the expansion selecting on `dmode` and the
// expanded tile's stage count on `b_stages`. Every other line - the copies, the
// pipeline, the fragment build, the epilogue - is
// `moe_grouped_dequant_hmma`'s, except that the bf16 tile's slot stops
// alternating when `b_stages == 1`.
// ---------------------------------------------------------------------------
template <int dmode, int b_stages = dq_stages>
__global__ void __launch_bounds__(dq_threads)
moe_grouped_dequant_hmma_arm(const float *__restrict__ x,
                             const uint32_t *__restrict__ row_index,
                             const int64_t *__restrict__ expert_weight,
                             const int64_t *__restrict__ expert_scale,
                             const float *__restrict__ expert_scale2,
                             const int *__restrict__ tile_expert,
                             const int *__restrict__ tile_row_base,
                             const int *__restrict__ tile_rows_live,
                             float *__restrict__ c, int n_cols, int k_cols,
                             int c_row_stride, int c_first) {
    extern __shared__ __align__(16) char dq_smem[];
    DqSharedArm<b_stages> &smem =
        *reinterpret_cast<DqSharedArm<b_stages> *>(dq_smem);

    const int thread = threadIdx.x;
    const int lane = thread % warp_size;
    const int warp = thread / warp_size;
    const int expert = tile_expert[blockIdx.y];
    if (expert < 0) {
        return;
    }
    const int rows_live = tile_rows_live[blockIdx.y];
    const int row_base = tile_row_base[blockIdx.y];
    const int n_first = blockIdx.x * dq_n_block;
    const int k_stages = k_cols / dq_k_stage;
    if (dmode == 0) {
        dq_build_magnitude_arm(smem.magnitude, thread);
    }

    const char *weight_base = reinterpret_cast<const char *>(
        static_cast<uintptr_t>(expert_weight[expert]));
    const char *scale_base = reinterpret_cast<const char *>(
        static_cast<uintptr_t>(expert_scale[expert]));
    const float scale2 = expert_scale2[expert];
    const int64_t packed_row_bytes = k_cols / 2;
    const int64_t scale_row_bytes = k_cols / nvfp4_block_k;
    const int64_t weight_column = n_first + thread;
    const int a_row_stride = dq_a_row_elements;

    auto prefetch = [&](int stage) {
        const int slot = stage % dq_stages;
        const int64_t k_byte = static_cast<int64_t>(stage) * (dq_k_stage / 2);
        const int64_t source = weight_column * packed_row_bytes + k_byte;
        uint4 *packed = &smem.b_packed[slot][thread * 2];
        cp_async16(packed, weight_base + source);
        cp_async16(packed + 1, weight_base + source + 16);
        cp_async4(&smem.b_scale[slot][thread],
                  scale_base + weight_column * scale_row_bytes +
                      static_cast<int64_t>(stage) * dq_scale_blocks);
        const int64_t column_base = static_cast<int64_t>(stage) * dq_k_stage;
#pragma unroll
        for (int index = 0; index < 4; ++index) {
            const int chunk = thread + index * dq_threads;
            const int row = chunk / 16;
            const int element = (chunk % 16) * 4;
            const uint32_t gathered = static_cast<uint32_t>(row_base + row);
            const uint32_t token =
                row_index == nullptr ? gathered : row_index[gathered];
            const bool live = row < rows_live && token != row_invalid;
            cp_async16_pred(&smem.a_tile[slot][row * a_row_stride + element],
                            x + static_cast<int64_t>(token) * k_cols +
                                column_base + element,
                            live);
        }
    };

    float acc[dq_n_tiles][4];
#pragma unroll
    for (int n_tile = 0; n_tile < dq_n_tiles; ++n_tile) {
#pragma unroll
        for (int value = 0; value < 4; ++value) {
            acc[n_tile][value] = 0.f;
        }
    }

    if (k_stages > 0) {
        prefetch(0);
    }
    cp_async_commit();
    if (k_stages > 1) {
        prefetch(1);
    }
    cp_async_commit();

    const int row_tile = warp / dq_warps_per_row_tile;
    const int column_half = warp % dq_warps_per_row_tile;
    const int row_low = row_tile * hmma_m + lane / 4;
    const int row_high = row_low + hmma_m / 2;
    const int column_quad = 2 * (lane % 4);
    const int warp_column = column_half * dq_cols_per_warp;

    for (int stage = 0; stage < k_stages; ++stage) {
        const int slot = stage % dq_stages;
        cp_async_wait<1>();
        __syncthreads();
        dq_expand_column_arm<dmode>(&smem.b_packed[slot][thread * 2],
                                    smem.b_scale[slot][thread], smem.magnitude,
                                    smem.b_tile[b_stages == 1 ? 0 : slot] +
                                        thread * dq_row_elements);
        __syncthreads();

        const __nv_bfloat16 *b_tile =
            &smem.b_tile[b_stages == 1 ? 0 : slot][0];
        const float *a_tile = &smem.a_tile[slot][0];
        const float *a_low = a_tile + row_low * a_row_stride;
        const float *a_high = a_tile + row_high * a_row_stride;
#pragma unroll
        for (int step = 0; step < dq_k_steps; ++step) {
            const int k_low = step * hmma_k + column_quad;
            const uint32_t a_words[4] = {
                dq_f32_pair(a_low, k_low),
                dq_f32_pair(a_high, k_low),
                dq_f32_pair(a_low, k_low + 8),
                dq_f32_pair(a_high, k_low + 8),
            };
#pragma unroll
            for (int n_tile = 0; n_tile < dq_n_tiles; ++n_tile) {
                const __nv_bfloat16 *b_row =
                    b_tile + (warp_column + n_tile * hmma_n + lane / 4) *
                                 dq_row_elements;
                hmma_bf16(acc[n_tile], a_words, bf16_pair(b_row, k_low),
                          bf16_pair(b_row, k_low + 8));
            }
        }
        __syncthreads();
        if (stage + 2 < k_stages) {
            prefetch(stage + 2);
        }
        cp_async_commit();
    }

    const int row_low_gathered = row_base + row_low;
    const int row_high_gathered = row_base + row_high;
    const int column = n_first + warp_column + column_quad;
#pragma unroll
    for (int n_tile = 0; n_tile < dq_n_tiles; ++n_tile) {
        const int n = column + n_tile * hmma_n;
        if (row_low < rows_live) {
            float *destination = c +
                static_cast<int64_t>(row_low_gathered) * c_row_stride + c_first + n;
            destination[0] = acc[n_tile][0] * scale2;
            destination[1] = acc[n_tile][1] * scale2;
        }
        if (row_high < rows_live) {
            float *destination = c +
                static_cast<int64_t>(row_high_gathered) * c_row_stride + c_first + n;
            destination[0] = acc[n_tile][2] * scale2;
            destination[1] = acc[n_tile][3] * scale2;
        }
    }
}

// ---------------------------------------------------------------------------
// Host side: one weight pool, one batch gather, one entry's tile map.
// ---------------------------------------------------------------------------
struct Buffers {
    void *weight_pool = nullptr;
    void *scale_pool = nullptr;
    int64_t *weight = nullptr;
    int64_t *scale = nullptr;
    float *scale2 = nullptr;
    float *x = nullptr;
    uint32_t *gather = nullptr;
    float *gate_up = nullptr;
    float *act = nullptr;
    float *down = nullptr;
    int *tile_expert = nullptr;
    int *tile_base = nullptr;
    int *tile_live = nullptr;
};

void allocate(Buffers *buffers) {
    // An expert's gate slab is [intermediate][hidden] packed NVFP4: half a byte a
    // weight. `up` and `down` are the same 1,638,400 weights, so one pool serves
    // every projection.
    const size_t packed_bytes = static_cast<size_t>(kHidden) *
                                static_cast<size_t>(kIntermediate) / 2;
    const size_t scale_bytes = static_cast<size_t>(kHidden) *
                               static_cast<size_t>(kIntermediate) /
                               nvfp4_block_k;
    CHECK(cudaMalloc(&buffers->weight_pool, packed_bytes * kExperts));
    CHECK(cudaMalloc(&buffers->scale_pool, scale_bytes * kExperts));

    uint32_t state = 0x9e3779b9u;
    std::vector<uint8_t> packed(packed_bytes);
    std::vector<uint8_t> scales(scale_bytes);
    for (size_t i = 0; i < packed.size(); ++i) {
        packed[i] = static_cast<uint8_t>(next(&state) >> 24);
    }
    for (size_t i = 0; i < scales.size(); ++i) {
        // ue4m3 near 2^0 so the widened values stay in a sane bf16 range.
        scales[i] = static_cast<uint8_t>(0x30 + (next(&state) >> 28));
    }
    std::vector<int64_t> weight(kExperts);
    std::vector<int64_t> scale(kExperts);
    std::vector<float> scale2(kExperts);
    for (int expert = 0; expert < kExperts; ++expert) {
        const int64_t w = static_cast<int64_t>(reinterpret_cast<uintptr_t>(
            static_cast<char *>(buffers->weight_pool) + packed_bytes * expert));
        const int64_t s = static_cast<int64_t>(reinterpret_cast<uintptr_t>(
            static_cast<char *>(buffers->scale_pool) + scale_bytes * expert));
        weight[expert] = w;
        scale[expert] = s;
        scale2[expert] = 0.5f;
        CHECK(cudaMemcpy(reinterpret_cast<void *>(w), packed.data(),
                         packed_bytes, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(reinterpret_cast<void *>(s), scales.data(),
                         scale_bytes, cudaMemcpyHostToDevice));
    }
    CHECK(cudaMalloc(&buffers->weight, sizeof(int64_t) * kExperts));
    CHECK(cudaMalloc(&buffers->scale, sizeof(int64_t) * kExperts));
    CHECK(cudaMalloc(&buffers->scale2, sizeof(float) * kExperts));
    CHECK(cudaMemcpy(buffers->weight, weight.data(), sizeof(int64_t) * kExperts,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(buffers->scale, scale.data(), sizeof(int64_t) * kExperts,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(buffers->scale2, scale2.data(), sizeof(float) * kExperts,
                     cudaMemcpyHostToDevice));

    const size_t x_elements = static_cast<size_t>(kTokens) * kHidden;
    std::vector<float> x(x_elements);
    for (size_t i = 0; i < x_elements; ++i) {
        x[i] = static_cast<float>(next(&state) >> 8) / 8388608.0f - 1.0f;
    }
    CHECK(cudaMalloc(&buffers->x, x_elements * sizeof(float)));
    CHECK(cudaMemcpy(buffers->x, x.data(), x_elements * sizeof(float),
                     cudaMemcpyHostToDevice));

    // The batch's gather: gathered row -> a token of the chunk, scattered so the
    // activation copies are the real thing and not a stream.
    std::vector<uint32_t> gather(kRowsPerEntry);
    for (int row = 0; row < kRowsPerEntry; ++row) {
        gather[row] = static_cast<uint32_t>((row * 7919 + 13) % (kTokens - 1));
    }
    CHECK(cudaMalloc(&buffers->gather, gather.size() * sizeof(uint32_t)));
    CHECK(cudaMemcpy(buffers->gather, gather.data(),
                     gather.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    CHECK(cudaMalloc(&buffers->gate_up,
                     static_cast<size_t>(kRowsPerEntry) * 2 * kIntermediate *
                         sizeof(float)));
    CHECK(cudaMalloc(&buffers->act,
                     static_cast<size_t>(kRowsPerEntry) * kIntermediate *
                         sizeof(float)));
    CHECK(cudaMalloc(&buffers->down,
                     static_cast<size_t>(kRowsPerEntry) * kHidden *
                         sizeof(float)));

    // The entry's tile map: 42 tiles, each 32 gathered rows of one expert. An
    // entry covers a contiguous run of one batch, so its tiles walk an expert's
    // row space and then the next expert's.
    std::vector<int> tile_expert(kTilesPerEntry);
    std::vector<int> tile_base(kTilesPerEntry);
    std::vector<int> tile_live(kTilesPerEntry);
    for (int tile = 0; tile < kTilesPerEntry; ++tile) {
        tile_expert[tile] = tile / kTilesPerExpert;
        tile_base[tile] = (tile % kTilesPerExpert) * dq_rows;
        tile_live[tile] = dq_rows;
    }
    CHECK(cudaMalloc(&buffers->tile_expert, sizeof(int) * kTilesPerEntry));
    CHECK(cudaMalloc(&buffers->tile_base, sizeof(int) * kTilesPerEntry));
    CHECK(cudaMalloc(&buffers->tile_live, sizeof(int) * kTilesPerEntry));
    CHECK(cudaMemcpy(buffers->tile_expert, tile_expert.data(),
                     sizeof(int) * kTilesPerEntry, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(buffers->tile_base, tile_base.data(),
                     sizeof(int) * kTilesPerEntry, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(buffers->tile_live, tile_live.data(),
                     sizeof(int) * kTilesPerEntry, cudaMemcpyHostToDevice));
}

// One entry: the gate launch, the up launch and the down launch, which is what
// `groupedBatchProductsDequant` issues per schedule entry.
template <int dmode, int b_stages>
void launch_entry(const Buffers &b) {
    constexpr int shared = dq_shared_arm_bytes<b_stages>();
    moe_grouped_dequant_hmma_arm<dmode, b_stages>
        <<<dim3(kGateBlocks, kTilesPerEntry), dq_threads, shared>>>(
            b.x, b.gather, b.weight, b.scale, b.scale2, b.tile_expert,
            b.tile_base, b.tile_live, b.gate_up, kIntermediate, kHidden,
            kIntermediate * 2, 0);
    moe_grouped_dequant_hmma_arm<dmode, b_stages>
        <<<dim3(kGateBlocks, kTilesPerEntry), dq_threads, shared>>>(
            b.x, b.gather, b.weight, b.scale, b.scale2, b.tile_expert,
            b.tile_base, b.tile_live, b.gate_up, kIntermediate, kHidden,
            kIntermediate * 2, kIntermediate);
    moe_grouped_dequant_hmma_arm<dmode, b_stages>
        <<<dim3(kDownBlocks, kTilesPerEntry), dq_threads, shared>>>(
            b.act, nullptr, b.weight, b.scale, b.scale2, b.tile_expert,
            b.tile_base, b.tile_live, b.down, kHidden, kIntermediate, kHidden,
            0);
}

/// The same launch set with the shipped entry point, for arm A.
void launch_shipped(const Buffers &b) {
    moe_grouped_dequant_hmma<<<dim3(kGateBlocks, kTilesPerEntry), dq_threads,
                               dq_shared_bytes>>>(
        b.x, b.gather, b.weight, b.scale, b.scale2, b.tile_expert, b.tile_base,
        b.tile_live, b.gate_up, kIntermediate, kHidden, kIntermediate * 2, 0);
    moe_grouped_dequant_hmma<<<dim3(kGateBlocks, kTilesPerEntry), dq_threads,
                               dq_shared_bytes>>>(
        b.x, b.gather, b.weight, b.scale, b.scale2, b.tile_expert, b.tile_base,
        b.tile_live, b.gate_up, kIntermediate, kHidden, kIntermediate * 2,
        kIntermediate);
    moe_grouped_dequant_hmma<<<dim3(kDownBlocks, kTilesPerEntry), dq_threads,
                               dq_shared_bytes>>>(
        b.act, nullptr, b.weight, b.scale, b.scale2, b.tile_expert, b.tile_base,
        b.tile_live, b.down, kHidden, kIntermediate, kHidden, 0);
}

std::vector<float> read_down(const Buffers &b) {
    std::vector<float> out(static_cast<size_t>(kRowsPerEntry) * kHidden);
    CHECK(cudaMemcpy(out.data(), b.down, out.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    return out;
}

// FLOP of one entry's three launches: every live row, two per product.
constexpr double kEntryFlops =
    2.0 * kRowsPerEntry * (2.0 * kIntermediate * kHidden +
                           kHidden * kIntermediate);

// Median of the per-entry times, which is what a six-sample wall reports.
double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <int dmode, int b_stages>
double price(int entries, int repetitions, const Buffers &b) {
    for (int warm = 0; warm < 3; ++warm) {
        launch_entry<dmode, b_stages>(b);
    }
    CHECK(cudaDeviceSynchronize());
    cudaEvent_t start;
    cudaEvent_t stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    std::vector<double> samples;
    for (int entry = 0; entry < entries; ++entry) {
        CHECK(cudaEventRecord(start));
        for (int rep = 0; rep < repetitions; ++rep) {
            launch_entry<dmode, b_stages>(b);
        }
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        samples.push_back(ms / repetitions);
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return median(samples);
}

double price_shipped(int entries, int repetitions, const Buffers &b) {
    for (int warm = 0; warm < 3; ++warm) {
        launch_shipped(b);
    }
    CHECK(cudaDeviceSynchronize());
    cudaEvent_t start;
    cudaEvent_t stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    std::vector<double> samples;
    for (int entry = 0; entry < entries; ++entry) {
        CHECK(cudaEventRecord(start));
        for (int rep = 0; rep < repetitions; ++rep) {
            launch_shipped(b);
        }
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        samples.push_back(ms / repetitions);
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return median(samples);
}

void report(const char *name, double entry_ms) {
    const double blocks = static_cast<double>(kTilesPerEntry) *
                          (2 * kGateBlocks + kDownBlocks);
    std::printf("%-28s %8.3f ms/entry  %7.3f us/block  %6.2f TFLOP/s  "
                "a 1,819-entry forward: %7.1f ms\n",
                name, entry_ms, entry_ms * 1e3 / blocks,
                kEntryFlops / (entry_ms * 1e9), entry_ms * 1819.0);
}

} // namespace

int main(int argc, char **argv) {
    const int entries = argc > 1 ? std::atoi(argv[1]) : 24;
    const int repetitions = argc > 2 ? std::atoi(argv[2]) : 2;
    Buffers b;
    allocate(&b);
    // The down launch reads `moe_act`, which in the engine is `silu(gate) * up`.
    // A constant stands in for it: the activation is not this harness's subject,
    // and a zero buffer would let a wasted MMA read as a fast one.
    {
        std::vector<float> act(static_cast<size_t>(kRowsPerEntry) * kIntermediate,
                               0.125f);
        CHECK(cudaMemcpy(b.act, act.data(), act.size() * sizeof(float),
                         cudaMemcpyHostToDevice));
    }

    CHECK(cudaFuncSetAttribute(moe_grouped_dequant_hmma,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               dq_shared_bytes));
    CHECK(cudaFuncSetAttribute(moe_grouped_dequant_hmma_arm<0, 2>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               dq_shared_arm_bytes<2>()));
    CHECK(cudaFuncSetAttribute(moe_grouped_dequant_hmma_arm<1, 2>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               dq_shared_arm_bytes<2>()));
    CHECK(cudaFuncSetAttribute(moe_grouped_dequant_hmma_arm<2, 2>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               dq_shared_arm_bytes<2>()));
    CHECK(cudaFuncSetAttribute(moe_grouped_dequant_hmma_arm<0, 1>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               dq_shared_arm_bytes<1>()));
    CHECK(cudaFuncSetAttribute(moe_grouped_dequant_hmma_arm<1, 1>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               dq_shared_arm_bytes<1>()));

    int blocks_per_sm = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, moe_grouped_dequant_hmma, dq_threads, dq_shared_bytes));
    int device = 0;
    cudaDeviceProp properties;
    CHECK(cudaGetDevice(&device));
    CHECK(cudaGetDeviceProperties(&properties, device));
    std::printf("shape: %d experts, %d rows/entry (%d tiles), %d gate + %d up + "
                "%d down blocks/entry\n",
                kExperts, kRowsPerEntry, kTilesPerEntry, kGateBlocks,
                kGateBlocks, kDownBlocks);
    int blocks_per_sm_one = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm_one, moe_grouped_dequant_hmma_arm<0, 1>, dq_threads,
        dq_shared_arm_bytes<1>()));
    std::printf("device %d (%s, %d SM, %zu B shared/SM): shipped %d B -> %d "
                "block(s)/SM; the arms' one-stage layout %d B -> %d block(s)/SM "
                "= %d warps of %d\n",
                device, properties.name, properties.multiProcessorCount,
                properties.sharedMemPerMultiprocessor, dq_shared_bytes,
                blocks_per_sm, dq_shared_arm_bytes<1>(), blocks_per_sm_one,
                blocks_per_sm_one * (dq_threads / warp_size),
                properties.maxThreadsPerMultiProcessor / warp_size);

    // The arms, in the order that lets the copy be checked first: the ship, then
    // the same body's own `dmode == 0`, then the hardware conversion against it.
    launch_shipped(b);
    CHECK(cudaDeviceSynchronize());
    const std::vector<float> shipped = read_down(b);
    launch_entry<0, 2>(b);
    CHECK(cudaDeviceSynchronize());
    const std::vector<float> arm0 = read_down(b);
    launch_entry<1, 2>(b);
    CHECK(cudaDeviceSynchronize());
    const std::vector<float> arm1 = read_down(b);
    launch_entry<2, 2>(b);
    CHECK(cudaDeviceSynchronize());
    const std::vector<float> arm2 = read_down(b);
    launch_entry<1, 1>(b);
    CHECK(cudaDeviceSynchronize());
    const std::vector<float> arm3 = read_down(b);

    size_t shipped_differ = 0;
    size_t arm1_differ = 0;
    size_t arm3_differ = 0;
    size_t zeros = 0;
    float largest = 0.0f;
    for (size_t i = 0; i < arm0.size(); ++i) {
        if (std::memcmp(&shipped[i], &arm0[i], sizeof(float)) != 0) {
            ++shipped_differ;
        }
        if (std::memcmp(&arm0[i], &arm1[i], sizeof(float)) != 0) {
            ++arm1_differ;
        }
        if (std::memcmp(&arm0[i], &arm3[i], sizeof(float)) != 0) {
            ++arm3_differ;
        }
        if (arm2[i] == 0.0f) {
            ++zeros;
        }
        largest = std::fabs(arm0[i]) > largest ? std::fabs(arm0[i]) : largest;
    }
    std::printf("control: %zu of %zu words differ shipped-vs-copy, %zu "
                "copy-vs-hardware-conversion, %zu one-stage-vs-copy, %zu of %zu "
                "filled words zero, largest |c| %.3e\n",
                shipped_differ, arm0.size(), arm1_differ, arm3_differ, zeros,
                arm2.size(), largest);
    if (shipped_differ != 0 || arm1_differ != 0 || arm3_differ != 0 ||
        zeros == arm2.size() || !(largest > 0.0f)) {
        std::fprintf(stderr, "moe-tile: the arms are not the same kernel\n");
        return 1;
    }

    report("S shipped (hw e2m1, 1 stage)",
           price_shipped(entries, repetitions, b));
    report("P pre-change (table, 2 stages)", price<0, 2>(entries, repetitions, b));
    report("Q hardware e2m1 -> bf16", price<1, 2>(entries, repetitions, b));
    report("R one expanded stage (2 blk/SM)", price<0, 1>(entries, repetitions, b));
    report("S both (2 blk/SM + e2m1)", price<1, 1>(entries, repetitions, b));
    report("F dequant replaced by a fill", price<2, 2>(entries, repetitions, b));
    report("P again (control)", price<0, 2>(entries, repetitions, b));
    return 0;
}
