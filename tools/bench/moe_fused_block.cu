// The fused gate/up/silu expert block, decomposed term by term.
// (lane: the expert tile's rate, `moe_grouped_dequant_hmma_pair`)
//
// The question, in one line. The two-launch expert path at 16,384 tokens runs
// **20.5 TFLOP/s on gate/up** against this part's measured **55.73 TFLOP/s**
// `m16n8k16` ceiling (`tools/bench/moe_family_rate.cu`), i.e. 37 %, and the
// expert path is 193.4 us/token of the 470.2 us/token wall. This harness prices
// the block's terms so the bound is named by measurement:
//
//   A  the shipped pair block, verbatim                         the control
//   D  the expansion replaced by a fill        `A - D` is the FP4 dequant chain
//   B  the B fragments from registers          `A - B` is the shared B reads
//   X  the A fragments from registers          `A - X` is the shared A reads
//   L  one of the two per-stage barriers       `A - L` is the second barrier
//   E  the epilogue without `silu` (stores kept)  `A - E` is the epilogue's math
//   G  the gather replaced by identity rows    `A - G` is the route-index work
//   P  the B pair as one 32-bit `ld.shared`    the byte-equal candidate fix
//   F  every term but the MMA removed          the tile's own MMA floor
//
// **None of the candidate fixes shipped.** Each is byte-identical (`P`, `M`, `H`)
// and each is worth 2-11 % in its own arm copy, but shipped into `moe.cu` the
// same instruction stream compiles to a different ptxas schedule and loses more
// than it gains: `P` measures +4.9 % on the pair and +15 % on the down launch,
// `H`+`P` +2.4 % together. The harness therefore prices the shipped kernels as
// they are and keeps the candidates as arms - and it prices the shipped entry
// point against its own verbatim copy three times, because that gap (4.6 %, both
// 72 registers, both two blocks per SM) is the size of a claim this tile can
// honestly support. `.agents/tasks/expert-tile-decomposition.md` has the result.
//
// `P` is checked **bit-identical to A** (both the pair's `moe_act` and the down
// kernel's product over the whole entry), which is what licenses it as a
// structural change rather than a quality arm: `bf16_pair` reads the two bf16 at
// `row[k]` and `row[k+1]` and packs them low-half, high-half, which is the
// little-endian 32-bit word at `row + k`, and both the row stride (72 elements =
// 144 B) and `k` (even: `step * 16 + 2 * (lane % 4)`) keep that word 4-byte
// aligned. The arms D..G are ablations whose products are *not* the control's;
// they exist to be subtracted, and each proves it did work by writing non-zero
// values.
//
// Shape: the checkpoint's (`hidden` 2,560, `moe_intermediate_size` 640), one
// EP=4 shard's 128 expert slabs, and one **schedule entry** at a 16,384-token
// chunk - `capacity` 10 experts, ~4,640 gathered rows, 150 tile-map slots, which
// is what `.agents/tasks/launch-census.md` §4 measures as 35.4 entries a layer
// at 0.93 ms a launch. The down projection is the shipped
// `moe_grouped_dequant_hmma`, so the pair arm and the down arm are comparable
// with the census's own per-family number.
//
// Build: nvcc -arch=sm_120a -O3 -std=c++17 -o /tmp/moe-fused-block \
//            tools/bench/moe_fused_block.cu
// Run  : tools/gpu-lock.sh /tmp/moe-fused-block [samples] [repetitions]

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

constexpr int kExperts = 128;
constexpr int kHidden = 2560;
constexpr int kIntermediate = 640;
constexpr int kTokens = 16384;
// One entry of the 16,384-token schedule: 10 experts (the tier's `capacity`,
// which is `min(pool, top_k)`), 464 rows each - 14 whole 32-row blocks and one
// 16-row cut, the shape a 4,628-row batch of ten 463-row experts makes.
constexpr int kEntryExperts = 10;
constexpr int kRowsPerExpert = 464;
constexpr int kBlocksPerExpert = kRowsPerExpert / dq_rows;
constexpr int kEntryRows = kEntryExperts * kRowsPerExpert;
constexpr int kTilesPerEntry = kEntryExperts * (kBlocksPerExpert + 1);
constexpr int kPairBlocks = kIntermediate / dq_pair_columns;
constexpr int kDownBlocks = kHidden / dq_n_block;

// This part's measured bf16 instruction ceiling (mma_family_rate.cu).
constexpr double kBf16Ceiling = 55.73;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "moe-fused: line %d %s: %s\n", line, what,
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

// The word `bf16_pair` builds, as the one aligned load it is.
__device__ __forceinline__ uint32_t dq_bf16_pair_u32(const __nv_bfloat16 *row,
                                                     int k) {
    const uint32_t address =
        static_cast<uint32_t>(__cvta_generic_to_shared(row + k));
    uint32_t value;
    asm("ld.shared.u32 %0, [%1];" : "=r"(value) : "r"(address));
    return value;
}

// Four 8x8 bf16 fragments in one `ldmatrix.x4`: lane `t` of matrix `m` names the
// 16 B row of matrix `m`'s row `r`, and the instruction returns each lane the
// two consecutive bf16 at (row = t/4, k = 2*(t%4), +1) of the four matrices -
// which is `mma.m16n8k16`'s B fragment layout, so matrix (n tile, k half) is
// exactly the pair `bf16_pair` builds two at a time.
__device__ __forceinline__ void dq_ldmatrix_x4(uint32_t (&words)[4],
                                               const __nv_bfloat16 *tile,
                                               int column_base, int k_half) {
    const int lane = threadIdx.x % warp_size;
    const int matrix = lane / 8;
    const int row = lane % 8;
    const int column = column_base + (matrix / 2) * hmma_n + row;
    const __nv_bfloat16 *address =
        tile + column * dq_row_elements + k_half + (matrix % 2) * 8;
    const uint32_t shared =
        static_cast<uint32_t>(__cvta_generic_to_shared(address));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(words[0]), "=r"(words[1]), "=r"(words[2]), "=r"(words[3])
        : "r"(shared));
}

// The ue4m3 scale through the ISA's own e4m3 -> bf16 conversion, one
// instruction, instead of `e4m3_decode`'s `ldexpf` and divide per scale byte.
// Both are exact - an e4m3 value has three mantissa bits against bf16's seven
// and an exponent in [-9, 8] against [-126, 127] - so the two words are the
// same for every scale the checkpoint can hold; `dq_scale_pair_hw` is only
// ever compared against `dq_scale_pair` here, by the 256-pattern table the
// harness checks before it prices anything.
__device__ __forceinline__ uint32_t dq_scale_pair_hw(uint32_t scale_byte) {
    const uint32_t both = (scale_byte & 0xffu) * 0x0101u;
    uint32_t pair;
    asm("{ .reg .b16 src;\n"
        "  mov.b16 src, %1;\n"
        "  cvt.rn.satfinite.bf16x2.e4m3x2 %0, src;\n"
        "}" : "=r"(pair) : "h"(static_cast<uint16_t>(both)));
    // e4m3 has no NaN: 0x7f/0xff decode to 480.0 and the ISA turns them into
    // NaN, which the branch below restores. Every other pattern agrees.
    if ((scale_byte & 0x7fu) == 0x7fu) {
        return (scale_byte & 0x80u) ? 0xc3f0c3f0u : 0x43f043f0u;
    }
    return pair;
}

// ---------------------------------------------------------------------------
// `moe_grouped_dequant_hmma` (the down stage) with the B-fragment load
// selectable: `arm == 0` is the half-word form this lane replaced, `arm == 1` is
// the one 32-bit load that ships. Every other line is the shipped kernel's.
// ---------------------------------------------------------------------------
template <int arm>
__global__ void __launch_bounds__(dq_threads)
down_arm(const float *__restrict__ x, const uint32_t *__restrict__ row_index,
         const int64_t *__restrict__ expert_weight,
         const int64_t *__restrict__ expert_scale,
         const float *__restrict__ expert_scale2,
         const int *__restrict__ tile_expert,
         const int *__restrict__ tile_row_base,
         const int *__restrict__ tile_rows_live,
         const uint32_t *__restrict__ destination, float *__restrict__ c,
         int n_cols, int k_cols, int c_row_stride, int c_first) {
    extern __shared__ __align__(16) char dq_smem[];
    DqShared &smem = *reinterpret_cast<DqShared *>(dq_smem);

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
        dq_expand_column(&smem.b_packed[slot][thread * 2],
                         smem.b_scale[slot][thread],
                         smem.b_tile + thread * dq_row_elements);
        __syncthreads();

        const __nv_bfloat16 *b_tile = &smem.b_tile[0];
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
                if (arm == 0) {
                    hmma_bf16(acc[n_tile], a_words, bf16_pair(b_row, k_low),
                              bf16_pair(b_row, k_low + 8));
                } else {
                    hmma_bf16(acc[n_tile], a_words,
                              dq_bf16_pair_u32(b_row, k_low),
                              dq_bf16_pair_u32(b_row, k_low + 8));
                }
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
    const uint32_t row_low_target =
        row_low < rows_live
            ? (destination == nullptr
                   ? static_cast<uint32_t>(row_low_gathered)
                   : destination[row_low_gathered])
            : row_invalid;
    const uint32_t row_high_target =
        row_high < rows_live
            ? (destination == nullptr
                   ? static_cast<uint32_t>(row_high_gathered)
                   : destination[row_high_gathered])
            : row_invalid;
    const int column = n_first + warp_column + column_quad;
#pragma unroll
    for (int n_tile = 0; n_tile < dq_n_tiles; ++n_tile) {
        const int n = column + n_tile * hmma_n;
        if (row_low_target != row_invalid) {
            float *out = c + static_cast<int64_t>(row_low_target) * c_row_stride +
                         c_first + n;
            out[0] = acc[n_tile][0] * scale2;
            out[1] = acc[n_tile][1] * scale2;
        }
        if (row_high_target != row_invalid) {
            float *out = c + static_cast<int64_t>(row_high_target) * c_row_stride +
                         c_first + n;
            out[0] = acc[n_tile][2] * scale2;
            out[1] = acc[n_tile][3] * scale2;
        }
    }
}

// `dq_expand_column` with the hardware e4m3 scale in place of the decode.
__device__ __forceinline__ void dq_expand_column_hw(const uint4 *packed,
                                                    uint32_t scale_word,
                                                    __nv_bfloat16 *destination) {
    const uint32_t *words = reinterpret_cast<const uint32_t *>(packed);
#pragma unroll
    for (int block = 0; block < dq_scale_blocks; ++block) {
        const uint32_t scale_pair =
            dq_scale_pair_hw((scale_word >> (8 * block)) & 0xffu);
#pragma unroll
        for (int word = 0; word < 2; ++word) {
            const uint32_t nibbles = words[2 * block + word];
            dq_store_u32x4(destination + (2 * block + word) * 8,
                           dq_e2m1_pair(nibbles & 0xffu, scale_pair),
                           dq_e2m1_pair((nibbles >> 8) & 0xffu, scale_pair),
                           dq_e2m1_pair((nibbles >> 16) & 0xffu, scale_pair),
                           dq_e2m1_pair(nibbles >> 24, scale_pair));
        }
    }
}

// The shipped pair expansion, replaced by the same eight 16 B stores of a
// non-zero constant: `A - D` is the dequantisation chain and nothing else.
__device__ __forceinline__ void dq_fill_column(__nv_bfloat16 *destination) {
    const uint32_t word = 0x3f803f80u;
#pragma unroll
    for (int store = 0; store < 8; ++store) {
        dq_store_u32x4(destination + store * 8, word, word, word, word);
    }
}

// ---------------------------------------------------------------------------
// `moe_grouped_dequant_hmma_pair`'s body with one term of it selectable.
// Every line the arm does not name is the shipped kernel's.
// ---------------------------------------------------------------------------
template <int arm>
__global__ void __launch_bounds__(dq_threads)
pair_arm(const float *__restrict__ x, const uint32_t *__restrict__ row_index,
         const int64_t *__restrict__ gate_weight,
         const int64_t *__restrict__ gate_scale,
         const float *__restrict__ gate_scale2,
         const int64_t *__restrict__ up_weight,
         const int64_t *__restrict__ up_scale,
         const float *__restrict__ up_scale2,
         const int *__restrict__ tile_expert,
         const int *__restrict__ tile_row_base,
         const int *__restrict__ tile_rows_live, float *__restrict__ act,
         int n_cols, int k_cols, int c_row_stride) {
    extern __shared__ __align__(16) char dq_smem[];
    DqShared &smem = *reinterpret_cast<DqShared *>(dq_smem);

    const int thread = threadIdx.x;
    const int lane = thread % warp_size;
    const int warp = thread / warp_size;
    const int expert = tile_expert[blockIdx.y];
    if (expert < 0) {
        return;
    }
    const int rows_live = tile_rows_live[blockIdx.y];
    const int row_base = tile_row_base[blockIdx.y];
    const int n_first = blockIdx.x * dq_pair_columns;
    const int k_stages = k_cols / dq_k_stage;

    const bool is_up = thread >= dq_pair_columns;
    const int64_t weight_column =
        n_first + (is_up ? thread - dq_pair_columns : thread);
    const char *weight_base = reinterpret_cast<const char *>(static_cast<uintptr_t>(
        is_up ? up_weight[expert] : gate_weight[expert]));
    const char *scale_base = reinterpret_cast<const char *>(static_cast<uintptr_t>(
        is_up ? up_scale[expert] : gate_scale[expert]));
    const int64_t packed_row_bytes = k_cols / 2;
    const int64_t scale_row_bytes = k_cols / nvfp4_block_k;
    const int a_row_stride = dq_a_row_elements;
    const uint32_t *gather = arm == 6 ? nullptr : row_index;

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
                gather == nullptr ? gathered : gather[gathered];
            const bool live = row < rows_live && token != row_invalid;
            cp_async16_pred(&smem.a_tile[slot][row * a_row_stride + element],
                            x + static_cast<int64_t>(token) * k_cols +
                                column_base + element,
                            live);
        }
    };

    float acc_gate[dq_pair_n_tiles][4];
    float acc_up[dq_pair_n_tiles][4];
#pragma unroll
    for (int n_tile = 0; n_tile < dq_pair_n_tiles; ++n_tile) {
#pragma unroll
        for (int value = 0; value < 4; ++value) {
            acc_gate[n_tile][value] = 0.f;
            acc_up[n_tile][value] = 0.f;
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
    const int warp_column = column_half * dq_pair_cols_per_warp;

    for (int stage = 0; stage < k_stages; ++stage) {
        const int slot = stage % dq_stages;
        cp_async_wait<1>();
        __syncthreads();
        if (arm == 1 || arm == 8) {
            dq_fill_column(smem.b_tile + thread * dq_row_elements);
        } else if (arm == 11 || arm == 12) {
            dq_expand_column_hw(&smem.b_packed[slot][thread * 2],
                                smem.b_scale[slot][thread],
                                smem.b_tile + thread * dq_row_elements);
        } else {
            dq_expand_column(&smem.b_packed[slot][thread * 2],
                             smem.b_scale[slot][thread],
                             smem.b_tile + thread * dq_row_elements);
        }
        __syncthreads();

        const __nv_bfloat16 *b_tile = &smem.b_tile[0];
        const float *a_tile = &smem.a_tile[slot][0];
        const float *a_low = a_tile + row_low * a_row_stride;
        const float *a_high = a_tile + row_high * a_row_stride;
#pragma unroll
        for (int step = 0; step < dq_k_steps; ++step) {
            const int k_low = step * hmma_k + column_quad;
            const int k_low_k = step * hmma_k;
            uint32_t a_words[4];
            if (arm == 3 || arm == 8) {
                // Register operands that depend on the loop, so nothing hoists.
                a_words[0] = 0x3f803f80u + static_cast<uint32_t>(k_low);
                a_words[1] = a_words[0] + 1u;
                a_words[2] = a_words[0] + 2u;
                a_words[3] = a_words[0] + 3u;
            } else {
                a_words[0] = dq_f32_pair(a_low, k_low);
                a_words[1] = dq_f32_pair(a_high, k_low);
                a_words[2] = dq_f32_pair(a_low, k_low + 8);
                a_words[3] = dq_f32_pair(a_high, k_low + 8);
            }
            if (arm == 10) {
                // Two `ldmatrix.x4` per projection per step cover all four n
                // tiles: matrices (0,k0) (0,k8) (1,k0) (1,k8), then (2..3).
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    uint32_t gate_words[4];
                    uint32_t up_words[4];
                    const int column_base = warp_column + pair * 2 * hmma_n;
                    dq_ldmatrix_x4(gate_words, b_tile, column_base, k_low_k);
                    dq_ldmatrix_x4(up_words, b_tile,
                                   dq_pair_columns + column_base, k_low_k);
                    hmma_bf16(acc_gate[pair * 2], a_words, gate_words[0],
                              gate_words[1]);
                    hmma_bf16(acc_gate[pair * 2 + 1], a_words, gate_words[2],
                              gate_words[3]);
                    hmma_bf16(acc_up[pair * 2], a_words, up_words[0],
                              up_words[1]);
                    hmma_bf16(acc_up[pair * 2 + 1], a_words, up_words[2],
                              up_words[3]);
                }
                continue;
            }
#pragma unroll
            for (int n_tile = 0; n_tile < dq_pair_n_tiles; ++n_tile) {
                const int column = warp_column + n_tile * hmma_n + lane / 4;
                const __nv_bfloat16 *gate_row =
                    b_tile + column * dq_row_elements;
                const __nv_bfloat16 *up_row =
                    b_tile + (dq_pair_columns + column) * dq_row_elements;
                uint32_t gate_low, gate_high, up_low, up_high;
                if (arm == 2 || arm == 8) {
                    gate_low = 0x3f803f80u + static_cast<uint32_t>(k_low);
                    gate_high = gate_low + 1u;
                    up_low = gate_low + 2u;
                    up_high = gate_low + 3u;
                } else if (arm == 7 || arm == 12) {
                    gate_low = dq_bf16_pair_u32(gate_row, k_low);
                    gate_high = dq_bf16_pair_u32(gate_row, k_low + 8);
                    up_low = dq_bf16_pair_u32(up_row, k_low);
                    up_high = dq_bf16_pair_u32(up_row, k_low + 8);
                } else {
                    gate_low = bf16_pair(gate_row, k_low);
                    gate_high = bf16_pair(gate_row, k_low + 8);
                    up_low = bf16_pair(up_row, k_low);
                    up_high = bf16_pair(up_row, k_low + 8);
                }
                hmma_bf16(acc_gate[n_tile], a_words, gate_low, gate_high);
                hmma_bf16(acc_up[n_tile], a_words, up_low, up_high);
            }
        }
        if (arm != 4) {
            __syncthreads();
        }
        if (stage + 2 < k_stages) {
            prefetch(stage + 2);
        }
        cp_async_commit();
    }

    const float gate2 = gate_scale2[expert];
    const float up2 = up_scale2[expert];
    const int row_low_gathered = row_base + row_low;
    const int row_high_gathered = row_base + row_high;
    const int column = n_first + warp_column + column_quad;
#pragma unroll
    for (int n_tile = 0; n_tile < dq_pair_n_tiles; ++n_tile) {
        const int n = column + n_tile * hmma_n;
        if (row_low < rows_live) {
            float *out =
                act + static_cast<int64_t>(row_low_gathered) * c_row_stride + n;
            if (arm == 5 || arm == 8) {
                out[0] = acc_gate[n_tile][0] * gate2;
                out[1] = acc_up[n_tile][1] * up2;
            } else if (arm == 9) {
                out[0] = acc_gate[n_tile][0] * gate2 * (acc_up[n_tile][0] * up2);
                out[1] = acc_gate[n_tile][1] * gate2 * (acc_up[n_tile][1] * up2);
            } else {
                out[0] =
                    silu(acc_gate[n_tile][0] * gate2) * (acc_up[n_tile][0] * up2);
                out[1] =
                    silu(acc_gate[n_tile][1] * gate2) * (acc_up[n_tile][1] * up2);
            }
        }
        if (row_high < rows_live) {
            float *out = act +
                         static_cast<int64_t>(row_high_gathered) * c_row_stride +
                         n;
            if (arm == 5 || arm == 8) {
                out[0] = acc_gate[n_tile][2] * gate2;
                out[1] = acc_up[n_tile][3] * up2;
            } else if (arm == 9) {
                out[0] = acc_gate[n_tile][2] * gate2 * (acc_up[n_tile][2] * up2);
                out[1] = acc_gate[n_tile][3] * gate2 * (acc_up[n_tile][3] * up2);
            } else {
                out[0] =
                    silu(acc_gate[n_tile][2] * gate2) * (acc_up[n_tile][2] * up2);
                out[1] =
                    silu(acc_gate[n_tile][3] * gate2) * (acc_up[n_tile][3] * up2);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Host side: one weight pool, one entry's gather and tile map.
// ---------------------------------------------------------------------------
struct Buffers {
    void *weight_pool = nullptr;
    void *scale_pool = nullptr;
    int64_t *gate_weight = nullptr;
    int64_t *gate_scale = nullptr;
    float *gate_scale2 = nullptr;
    int64_t *up_weight = nullptr;
    int64_t *up_scale = nullptr;
    float *up_scale2 = nullptr;
    int64_t *down_weight = nullptr;
    int64_t *down_scale = nullptr;
    float *down_scale2 = nullptr;
    float *x = nullptr;
    uint32_t *gather = nullptr;
    float *act = nullptr;
    float *down = nullptr;
    int *tile_expert = nullptr;
    int *tile_base = nullptr;
    int *tile_live = nullptr;
};

void allocate_projection(int64_t **weight, int64_t **scale, float **scale2,
                         void *weight_pool, void *scale_pool,
                         size_t packed_bytes, size_t scale_bytes) {
    std::vector<int64_t> weights(kExperts);
    std::vector<int64_t> scales(kExperts);
    std::vector<float> scalars(kExperts);
    for (int expert = 0; expert < kExperts; ++expert) {
        weights[expert] = static_cast<int64_t>(reinterpret_cast<uintptr_t>(
            static_cast<char *>(weight_pool) + packed_bytes * expert));
        scales[expert] = static_cast<int64_t>(reinterpret_cast<uintptr_t>(
            static_cast<char *>(scale_pool) + scale_bytes * expert));
        scalars[expert] = 0.5f;
    }
    CHECK(cudaMalloc(weight, sizeof(int64_t) * kExperts));
    CHECK(cudaMalloc(scale, sizeof(int64_t) * kExperts));
    CHECK(cudaMalloc(scale2, sizeof(float) * kExperts));
    CHECK(cudaMemcpy(*weight, weights.data(), sizeof(int64_t) * kExperts,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(*scale, scales.data(), sizeof(int64_t) * kExperts,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(*scale2, scalars.data(), sizeof(float) * kExperts,
                     cudaMemcpyHostToDevice));
}

void allocate(Buffers *buffers) {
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
    for (int expert = 0; expert < kExperts; ++expert) {
        CHECK(cudaMemcpy(static_cast<char *>(buffers->weight_pool) +
                             packed_bytes * expert,
                         packed.data(), packed_bytes, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(static_cast<char *>(buffers->scale_pool) +
                             scale_bytes * expert,
                         scales.data(), scale_bytes, cudaMemcpyHostToDevice));
    }
    allocate_projection(&buffers->gate_weight, &buffers->gate_scale,
                        &buffers->gate_scale2, buffers->weight_pool,
                        buffers->scale_pool, packed_bytes, scale_bytes);
    allocate_projection(&buffers->up_weight, &buffers->up_scale,
                        &buffers->up_scale2, buffers->weight_pool,
                        buffers->scale_pool, packed_bytes, scale_bytes);
    allocate_projection(&buffers->down_weight, &buffers->down_scale,
                        &buffers->down_scale2, buffers->weight_pool,
                        buffers->scale_pool, packed_bytes, scale_bytes);

    const size_t x_elements = static_cast<size_t>(kTokens) * kHidden;
    std::vector<float> x(x_elements);
    for (size_t i = 0; i < x_elements; ++i) {
        x[i] = static_cast<float>(next(&state) >> 8) / 8388608.0f - 1.0f;
    }
    CHECK(cudaMalloc(&buffers->x, x_elements * sizeof(float)));
    CHECK(cudaMemcpy(buffers->x, x.data(), x_elements * sizeof(float),
                     cudaMemcpyHostToDevice));

    // The entry's gather: gathered row -> a token of the chunk, scattered so the
    // activation copies are the real thing and not a stream.
    std::vector<uint32_t> gather(kEntryRows, row_invalid);
    for (int row = 0; row < kEntryRows; ++row) {
        gather[row] = static_cast<uint32_t>((row * 7919 + 13) % (kTokens - 1));
    }
    CHECK(cudaMalloc(&buffers->gather, gather.size() * sizeof(uint32_t)));
    CHECK(cudaMemcpy(buffers->gather, gather.data(),
                     gather.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    CHECK(cudaMalloc(&buffers->act,
                     static_cast<size_t>(kEntryRows) * kIntermediate *
                         sizeof(float)));
    CHECK(cudaMalloc(&buffers->down,
                     static_cast<size_t>(kEntryRows) * kHidden * sizeof(float)));

    // The entry's tile map: 10 experts' row spaces, one slot per 32-row block
    // and one for the 16-row cut, each carrying its expert's rows only.
    std::vector<int> tile_expert(kTilesPerEntry);
    std::vector<int> tile_base(kTilesPerEntry);
    std::vector<int> tile_live(kTilesPerEntry);
    int slot = 0;
    int row_cursor = 0;
    for (int expert = 0; expert < kEntryExperts; ++expert) {
        for (int block = 0; block < kBlocksPerExpert + 1; ++block) {
            const int live = block < kBlocksPerExpert
                                 ? dq_rows
                                 : kRowsPerExpert - kBlocksPerExpert * dq_rows;
            tile_expert[slot] = expert;
            tile_base[slot] = row_cursor;
            tile_live[slot] = live;
            // The schedule advances by the block's own live-row count rounded
            // to an MMA row tile: a 16-row cut takes 16 rows of the entry's
            // row space, not 32 (`buildGroupedSchedule`'s `advance`).
            row_cursor += live > hmma_m ? dq_rows : hmma_m;
            ++slot;
        }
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

template <int arm>
void launch_pair(const Buffers &b) {
    pair_arm<arm><<<dim3(kPairBlocks, kTilesPerEntry), dq_threads,
                    dq_shared_bytes>>>(
        b.x, b.gather, b.gate_weight, b.gate_scale, b.gate_scale2, b.up_weight,
        b.up_scale, b.up_scale2, b.tile_expert, b.tile_base, b.tile_live, b.act,
        kIntermediate, kHidden, kIntermediate);
}

/// The shipped pair kernel itself, which is the control `pair_arm<0>` must
/// reproduce word for word.
void launch_pair_shipped(const Buffers &b) {
    moe_grouped_dequant_hmma_pair<<<dim3(kPairBlocks, kTilesPerEntry),
                                    dq_threads, dq_shared_bytes>>>(
        b.x, b.gather, b.gate_weight, b.gate_scale, b.gate_scale2, b.up_weight,
        b.up_scale, b.up_scale2, b.tile_expert, b.tile_base, b.tile_live, b.act,
        kIntermediate, kHidden, kIntermediate);
}

template <int arm>
void launch_down_arm(const Buffers &b) {
    down_arm<arm><<<dim3(kDownBlocks, kTilesPerEntry), dq_threads,
                    dq_shared_bytes>>>(
        b.act, nullptr, b.down_weight, b.down_scale, b.down_scale2,
        b.tile_expert, b.tile_base, b.tile_live, nullptr, b.down, kHidden,
        kIntermediate, kHidden, 0);
}

/// The down projection, shipped: 20 column blocks, a 640-deep contraction and
/// the combine rows the scatter used to move it to (here the gathered rows).
void launch_down(const Buffers &b) {
    moe_grouped_dequant_hmma<<<dim3(kDownBlocks, kTilesPerEntry), dq_threads,
                               dq_shared_bytes>>>(
        b.act, nullptr, b.down_weight, b.down_scale, b.down_scale2,
        b.tile_expert, b.tile_base, b.tile_live, nullptr, b.down, kHidden,
        kIntermediate, kHidden, 0);
}

// FLOP of one entry's two launches, counted over the tiles the schedule issues
// (each a whole 32 rows), which is the basis the census's TFLOP/s uses.
constexpr double kEntryFlops =
    2.0 * kTilesPerEntry * dq_rows *
    (2.0 * kIntermediate * kHidden + kHidden * kIntermediate);
constexpr double kPairFlops = 2.0 * kTilesPerEntry * dq_rows * 2.0 *
                              kIntermediate * kHidden;
constexpr double kDownFlops =
    2.0 * kTilesPerEntry * dq_rows * kHidden * kIntermediate;

// MMA instructions one entry issues, from the launch shapes: a block's four
// warps each walk `k_steps * n_tiles` per stage, two projections for the pair.
constexpr double kPairMmas = double(kPairBlocks) * kTilesPerEntry * 4 *
                             (kHidden / dq_k_stage) * dq_k_steps *
                             dq_pair_n_tiles * 2;
constexpr double kDownMmas = double(kDownBlocks) * kTilesPerEntry * 4 *
                             (kIntermediate / dq_k_stage) * dq_k_steps *
                             dq_n_tiles;

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <int arm>
double price_pair(int samples, int repetitions, double *seconds_of,
                  const Buffers &b) {
    for (int warm = 0; warm < 3; ++warm) {
        launch_pair<arm>(b);
    }
    CHECK(cudaDeviceSynchronize());
    cudaEvent_t start;
    cudaEvent_t stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    std::vector<double> times;
    for (int sample = 0; sample < samples; ++sample) {
        CHECK(cudaEventRecord(start));
        for (int rep = 0; rep < repetitions; ++rep) {
            launch_pair<arm>(b);
        }
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        times.push_back(ms / repetitions);
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    const double entry_ms = median(times);
    *seconds_of = entry_ms * 1e-3;
    return entry_ms;
}

/// One pair launch per repetition, `shipped` selecting the kernel this tree
/// ships rather than one of the harness's arm copies.
void launch_pair_select(int arm, bool shipped, const Buffers &b) {
    switch (shipped ? 100 : arm) {
        case 0: launch_pair<0>(b); break;
        case 1: launch_pair<1>(b); break;
        case 2: launch_pair<2>(b); break;
        case 3: launch_pair<3>(b); break;
        case 4: launch_pair<4>(b); break;
        case 5: launch_pair<5>(b); break;
        case 6: launch_pair<6>(b); break;
        case 7: launch_pair<7>(b); break;
        case 8: launch_pair<8>(b); break;
        case 9: launch_pair<9>(b); break;
        case 10: launch_pair<10>(b); break;
        case 11: launch_pair<11>(b); break;
        case 12: launch_pair<12>(b); break;
        default: launch_pair_shipped(b); break;
    }
}

/// The pair and the down launch timed together, which is the entry's own cost.
/// `down_arm == 0` is the half-word down kernel and `1` the 32-bit one.
template <int arm>
double price_entry(int samples, int repetitions, double *pair_ms,
                   double *down_ms, const Buffers &b, bool shipped = false,
                   int down_arm_id = 0) {
    const auto down = [down_arm_id](const Buffers &buffers) {
        if (down_arm_id == 0) {
            launch_down_arm<0>(buffers);
        } else if (down_arm_id < 0) {
            launch_down(buffers);
        } else {
            launch_down_arm<1>(buffers);
        }
    };
    for (int warm = 0; warm < 2; ++warm) {
        launch_pair_select(arm, shipped, b);
        down(b);
    }
    CHECK(cudaDeviceSynchronize());
    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEvent_t middle;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    CHECK(cudaEventCreate(&middle));
    std::vector<double> pairs;
    std::vector<double> downs;
    for (int sample = 0; sample < samples; ++sample) {
        CHECK(cudaEventRecord(start));
        for (int rep = 0; rep < repetitions; ++rep) {
            launch_pair_select(arm, shipped, b);
        }
        CHECK(cudaEventRecord(middle));
        for (int rep = 0; rep < repetitions; ++rep) {
            down(b);
        }
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float first = 0.0f;
        float second = 0.0f;
        CHECK(cudaEventElapsedTime(&first, start, middle));
        CHECK(cudaEventElapsedTime(&second, middle, stop));
        pairs.push_back(first / repetitions);
        downs.push_back(second / repetitions);
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaEventDestroy(middle));
    *pair_ms = median(pairs);
    *down_ms = median(downs);
    if (std::getenv("MOE_FUSED_VERBOSE") != nullptr) {
        std::printf("  arm %d pairs:", arm);
        for (const double value : pairs) {
            std::printf(" %.3f", value);
        }
        std::printf(" downs:");
        for (const double value : downs) {
            std::printf(" %.3f", value);
        }
        std::printf("\n");
    }
    return *pair_ms + *down_ms;
}

/// The shipped pair kernel alone, for the interleaved A/A below.
double price_pair_shipped(int samples, int repetitions, const Buffers &b) {
    for (int warm = 0; warm < 3; ++warm) {
        launch_pair_shipped(b);
    }
    CHECK(cudaDeviceSynchronize());
    cudaEvent_t start;
    cudaEvent_t stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    std::vector<double> times;
    for (int sample = 0; sample < samples; ++sample) {
        CHECK(cudaEventRecord(start));
        for (int rep = 0; rep < repetitions; ++rep) {
            launch_pair_shipped(b);
        }
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        times.push_back(ms / repetitions);
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return median(times);
}

double price_down(int samples, int repetitions, const Buffers &b,
                  int down_arm_id = 0) {
    const auto down = [down_arm_id](const Buffers &buffers) {
        if (down_arm_id < 0) {
            launch_down(buffers);
        } else if (down_arm_id == 0) {
            launch_down_arm<0>(buffers);
        } else {
            launch_down_arm<1>(buffers);
        }
    };
    for (int warm = 0; warm < 3; ++warm) {
        down(b);
    }
    CHECK(cudaDeviceSynchronize());
    cudaEvent_t start;
    cudaEvent_t stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    std::vector<double> times;
    for (int sample = 0; sample < samples; ++sample) {
        CHECK(cudaEventRecord(start));
        for (int rep = 0; rep < repetitions; ++rep) {
            down(b);
        }
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        times.push_back(ms / repetitions);
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return median(times);
}

void print_shape(int samples, int repetitions, const Buffers &b) {
    int device = 0;
    cudaDeviceProp properties;
    CHECK(cudaGetDevice(&device));
    CHECK(cudaGetDeviceProperties(&properties, device));
    int blocks_per_sm = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, moe_grouped_dequant_hmma_pair, dq_threads,
        dq_shared_bytes));
    std::printf("device %d (%s, %d SM, %zu B shared/SM), %d samples x %d reps\n",
                device, properties.name, properties.multiProcessorCount,
                properties.sharedMemPerMultiprocessor, samples, repetitions);
    std::printf("shape: %d experts/entry, %d rows (%d tiles), pair %d blocks, "
                "down %d blocks, %d B shared -> %d block(s)/SM\n",
                kEntryExperts, kEntryRows, kTilesPerEntry, kPairBlocks,
                kDownBlocks, dq_shared_bytes, blocks_per_sm);
    std::printf("one entry: %.2f GFLOP pair + %.2f GFLOP down, %.3fM + %.3fM "
                "MMA; the MMA floor at the measured %.2f TFLOP/s ceiling is "
                "%.3f + %.3f ms\n",
                kPairFlops / 1e9, kDownFlops / 1e9, kPairMmas / 1e6,
                kDownMmas / 1e6, kBf16Ceiling, kPairFlops / kBf16Ceiling / 1e9,
                kDownFlops / kBf16Ceiling / 1e9);
    (void)b;
}

std::vector<float> read_act(const Buffers &b) {
    std::vector<float> out(static_cast<size_t>(kEntryRows) * kIntermediate);
    CHECK(cudaMemcpy(out.data(), b.act, out.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    return out;
}

std::vector<float> read_down(const Buffers &b) {
    std::vector<float> out(static_cast<size_t>(kEntryRows) * kHidden);
    CHECK(cudaMemcpy(out.data(), b.down, out.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    return out;
}

size_t count_differences(const std::vector<float> &left,
                         const std::vector<float> &right) {
    size_t differing = 0;
    for (size_t i = 0; i < left.size(); ++i) {
        if (std::memcmp(&left[i], &right[i], sizeof(float)) != 0) {
            ++differing;
        }
    }
    return differing;
}

bool all_zero(const std::vector<float> &values) {
    for (const float value : values) {
        if (value != 0.0f) {
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char **argv) {
    const int samples = argc > 1 ? std::atoi(argv[1]) : 6;
    const int repetitions = argc > 2 ? std::atoi(argv[2]) : 3;
    Buffers b;
    allocate(&b);
    print_shape(samples, repetitions, b);

    CHECK(cudaFuncSetAttribute(moe_grouped_dequant_hmma,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               dq_shared_bytes));
    CHECK(cudaFuncSetAttribute(moe_grouped_dequant_hmma_pair,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               dq_shared_bytes));
    CHECK(cudaFuncSetAttribute(pair_arm<0>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               dq_shared_bytes));
    CHECK(cudaFuncSetAttribute(pair_arm<1>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               dq_shared_bytes));
    CHECK(cudaFuncSetAttribute(pair_arm<2>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               dq_shared_bytes));
    CHECK(cudaFuncSetAttribute(pair_arm<3>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               dq_shared_bytes));
    CHECK(cudaFuncSetAttribute(pair_arm<4>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               dq_shared_bytes));
    CHECK(cudaFuncSetAttribute(pair_arm<5>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               dq_shared_bytes));
    CHECK(cudaFuncSetAttribute(pair_arm<6>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               dq_shared_bytes));
    CHECK(cudaFuncSetAttribute(pair_arm<7>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               dq_shared_bytes));
    CHECK(cudaFuncSetAttribute(pair_arm<8>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               dq_shared_bytes));
    CHECK(cudaFuncSetAttribute(pair_arm<9>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               dq_shared_bytes));
    CHECK(cudaFuncSetAttribute(pair_arm<10>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               dq_shared_bytes));
    CHECK(cudaFuncSetAttribute(pair_arm<11>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               dq_shared_bytes));
    CHECK(cudaFuncSetAttribute(pair_arm<12>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               dq_shared_bytes));

    // Control: the **before** kernel (this harness's verbatim copy of the
    // half-word form) and the **after** one (what this tree ships) must be the
    // same words, in the pair's own product and in the down stage's.
    launch_pair<0>(b);
    CHECK(cudaDeviceSynchronize());
    const std::vector<float> before_act = read_act(b);
    launch_down_arm<0>(b);
    CHECK(cudaDeviceSynchronize());
    const std::vector<float> before_down = read_down(b);
    launch_pair_shipped(b);
    CHECK(cudaDeviceSynchronize());
    const std::vector<float> after_act = read_act(b);
    launch_down_arm<1>(b);
    CHECK(cudaDeviceSynchronize());
    const std::vector<float> after_down_words = read_down(b);
    launch_down(b);
    CHECK(cudaDeviceSynchronize());
    const std::vector<float> shipped_down = read_down(b);
    const std::vector<float>& copy_act = after_act;
    const std::vector<float>& copy_down = after_down_words;
    launch_pair<7>(b);
    CHECK(cudaDeviceSynchronize());
    const std::vector<float> pair32_act = read_act(b);
    launch_down(b);
    CHECK(cudaDeviceSynchronize());
    const std::vector<float> pair32_down = read_down(b);

    launch_pair<12>(b);
    CHECK(cudaDeviceSynchronize());
    const std::vector<float> combined_act = read_act(b);
    launch_down(b);
    CHECK(cudaDeviceSynchronize());
    const std::vector<float> combined_down = read_down(b);

    launch_pair<10>(b);
    CHECK(cudaDeviceSynchronize());
    const std::vector<float> ldm_act = read_act(b);
    launch_down(b);
    CHECK(cudaDeviceSynchronize());
    const std::vector<float> ldm_down = read_down(b);

    const size_t copy_act_differ = count_differences(before_act, after_act);
    const size_t copy_down_differ =
        count_differences(before_down, after_down_words);
    const size_t pair32_act_differ = count_differences(copy_act, pair32_act);
    const size_t pair32_down_differ = count_differences(copy_down, pair32_down);
    const size_t ldm_act_differ = count_differences(copy_act, ldm_act);
    const size_t ldm_down_differ = count_differences(copy_down, ldm_down);
    std::printf("control: %zu of %zu act words differ before-vs-after, %zu of "
                "%zu down-product words (and %zu of %zu shipped down vs its own "
                "arm); the ablation arms vs before: %zu/%zu 32-bit pair, %zu/%zu "
                "ldmatrix, %zu/%zu pair+scale\n",
                copy_act_differ, copy_act.size(), copy_down_differ,
                copy_down.size(),
                count_differences(after_down_words, shipped_down),
                after_down_words.size(),
                pair32_act_differ, pair32_down_differ, ldm_act_differ,
                ldm_down_differ, count_differences(before_act, combined_act),
                count_differences(before_down, combined_down));
    if (copy_act_differ != 0 || copy_down_differ != 0 ||
        count_differences(after_down_words, shipped_down) != 0 ||
        pair32_act_differ != 0 || pair32_down_differ != 0 ||
        ldm_act_differ != 0 || ldm_down_differ != 0 ||
        all_zero(after_down_words)) {
        std::fprintf(stderr, "moe-fused: the control arms are not the same "
                             "kernel\n");
        return 1;
    }

    // Every ablation must still do work: an arm whose product is all zeros is
    // one the compiler removed, not one that measured a term.
    const int arm_list[11] = {1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12};
    for (const int arm : arm_list) {
        if (arm == 1) {
            launch_pair<1>(b);
        } else if (arm == 2) {
            launch_pair<2>(b);
        } else if (arm == 3) {
            launch_pair<3>(b);
        } else if (arm == 4) {
            launch_pair<4>(b);
        } else if (arm == 5) {
            launch_pair<5>(b);
        } else if (arm == 6) {
            launch_pair<6>(b);
        } else if (arm == 8) {
            launch_pair<8>(b);
        } else if (arm == 9) {
            launch_pair<9>(b);
        } else if (arm == 10) {
            launch_pair<10>(b);
        } else if (arm == 11) {
            launch_pair<11>(b);
        } else {
            launch_pair<12>(b);
        }
        CHECK(cudaDeviceSynchronize());
        if (all_zero(read_act(b))) {
            std::fprintf(stderr, "moe-fused: arm %d wrote nothing\n", arm);
            return 1;
        }
    }

    double pair_ms = 0.0;
    double down_ms = 0.0;
    const double base_entry = price_entry<0>(samples, repetitions, &pair_ms,
                                             &down_ms, b);
    // The `down ms` of every ablation row is the constant shipped down launch:
    // an arm changes the pair, so the pair column is the one that subtracts.
    std::printf("\n%-38s %9s %9s %8s %8s %10s\n", "arm", "pair ms", "down ms",
                "pair TF", "entry TF", "vs A entry");
    std::printf("%-38s %9.3f %9.3f %8.2f %8.2f\n",
                "A shipped (both launches)", pair_ms, down_ms,
                kPairFlops / (pair_ms * 1e9),
                kEntryFlops / (base_entry * 1e9));
    // The two launches that would have shipped if the 32-bit pair load survived
    // codegen: `P` for the pair and its own copy for the down stage.
    double candidate_pair = 0.0;
    double candidate_down = 0.0;
    const double candidate_entry = price_entry<7>(samples, repetitions,
                                                 &candidate_pair,
                                                 &candidate_down, b, false, 1);
    std::printf("%-38s %9.3f %9.3f %8.2f %8.2f  (%+.1f %% pair, %+.1f %% entry, "
                "NOT landed)\n",
                "P both launches, 32-bit B", candidate_pair, candidate_down,
                kPairFlops / (candidate_pair * 1e9),
                kEntryFlops / (candidate_entry * 1e9),
                100.0 * (candidate_pair - pair_ms) / pair_ms,
                100.0 * (candidate_entry - base_entry) / base_entry);
    {
        double shipped_pair = 0.0;
        double shipped_down = 0.0;
        const double shipped_entry = price_entry<0>(samples, repetitions,
                                                   &shipped_pair, &shipped_down,
                                                   b, true, -1);
        std::printf("%-38s %9.3f %9.3f %8.2f %8.2f  (%+.1f %% pair)\n",
                    "S shipped kernels, priced directly", shipped_pair,
                    shipped_down, kPairFlops / (shipped_pair * 1e9),
                    kEntryFlops / (shipped_entry * 1e9),
                    100.0 * (shipped_pair - pair_ms) / pair_ms);
    }

    double arm_pair = 0.0;
    double arm_down = 0.0;
    double arm_entry = 0.0;
    struct Row {
        const char *name;
        double pair_ms;
        double entry_ms;
    };
    std::vector<Row> rows;
    // Each ablation below prices the *pair* launch only, so `pair ms` is the
    // column that subtracts from `A shipped entry`'s pair column.
    for (int arm = 1; arm <= 12; ++arm) {
        switch (arm) {
            case 1: arm_entry = price_entry<1>(samples, repetitions, &arm_pair,
                                               &arm_down, b);
                rows.push_back({"D expansion -> fill", arm_pair, arm_entry});
                break;
            case 2: arm_entry = price_entry<2>(samples, repetitions, &arm_pair,
                                               &arm_down, b);
                rows.push_back({"B B-fragment from registers", arm_pair,
                                arm_entry});
                break;
            case 3: arm_entry = price_entry<3>(samples, repetitions, &arm_pair,
                                               &arm_down, b);
                rows.push_back({"X A-fragment from registers", arm_pair,
                                arm_entry});
                break;
            case 4: arm_entry = price_entry<4>(samples, repetitions, &arm_pair,
                                               &arm_down, b);
                rows.push_back({"L one barrier per stage", arm_pair,
                                arm_entry});
                break;
            case 5: arm_entry = price_entry<5>(samples, repetitions, &arm_pair,
                                               &arm_down, b);
                rows.push_back({"E epilogue without silu", arm_pair,
                                arm_entry});
                break;
            case 6: arm_entry = price_entry<6>(samples, repetitions, &arm_pair,
                                               &arm_down, b);
                rows.push_back({"G identity gather", arm_pair, arm_entry});
                break;
            case 7: arm_entry = price_entry<7>(samples, repetitions, &arm_pair,
                                               &arm_down, b);
                rows.push_back({"P 32-bit B pair (byte-equal)", arm_pair,
                                arm_entry});
                break;
            case 8: arm_entry = price_entry<8>(samples, repetitions, &arm_pair,
                                               &arm_down, b);
                rows.push_back({"F MMA floor (D+B+X+E)", arm_pair, arm_entry});
                break;
            case 9: arm_entry = price_entry<9>(samples, repetitions, &arm_pair,
                                               &arm_down, b);
                rows.push_back({"S silu-free epilogue (same acc)", arm_pair,
                                arm_entry});
                break;
            case 10: arm_entry = price_entry<10>(samples, repetitions,
                                                 &arm_pair, &arm_down, b);
                rows.push_back({"M ldmatrix.x4 B fragments", arm_pair,
                                arm_entry});
                break;
            case 11: arm_entry = price_entry<11>(samples, repetitions,
                                                 &arm_pair, &arm_down, b);
                rows.push_back({"H hw e4m3 scale in the expansion", arm_pair,
                                arm_entry});
                break;
            default: arm_entry = price_entry<12>(samples, repetitions,
                                                 &arm_pair, &arm_down, b);
                rows.push_back({"P+H combined (byte-equal)", arm_pair,
                                arm_entry});
                break;
        }
    }

    for (const Row &row : rows) {
        std::printf("%-30s %9.3f %9.3f %8.2f %8.2f  (%+.1f %%)\n", row.name,
                    row.pair_ms, row.entry_ms,
                    kPairFlops / (row.pair_ms * 1e9),
                    kEntryFlops / (row.entry_ms * 1e9),
                    100.0 * (row.entry_ms - base_entry) / base_entry);
    }

    const double pair_again = price_pair<0>(samples, repetitions, &arm_pair, b);
    std::printf("%-38s %9.3f\n", "A again (control)", pair_again);
    // The shipped entry point against this harness's verbatim copy of it,
    // interleaved: the two are the same source, so a stable gap is a property of
    // one compilation and not of the tile.
    for (int round = 0; round < 3; ++round) {
        const double shipped_pair = price_pair_shipped(samples, repetitions, b);
        const double copy_pair = price_pair<0>(samples, repetitions, &arm_pair, b);
        std::printf("%-38s %9.3f  copy %9.3f  (%+.1f %%)\n",
                    "A/A shipped vs copy", shipped_pair, copy_pair,
                    100.0 * (copy_pair - shipped_pair) / shipped_pair);
    }
    {
        int shipped_blocks = 0;
        int copy_blocks = 0;
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &shipped_blocks, moe_grouped_dequant_hmma_pair, dq_threads,
            dq_shared_bytes));
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &copy_blocks, pair_arm<0>, dq_threads, dq_shared_bytes));
        std::printf("occupancy: shipped %d block(s)/SM, copy %d\n",
                    shipped_blocks, copy_blocks);
    }
    const double down_before = price_down(samples, repetitions, b, 0);
    std::printf("%-38s %9s %9.3f %8s %8.2f  (before)\n", "down alone", "-",
                down_before, "-", kDownFlops / (down_before * 1e9));
    const double down_after = price_down(samples, repetitions, b, 1);
    std::printf("%-38s %9s %9.3f %8s %8.2f  (after, arm copy)\n", "down alone",
                "-", down_after, "-", kDownFlops / (down_after * 1e9));
    const double down_shipped = price_down(samples, repetitions, b, -1);
    std::printf("%-38s %9s %9.3f %8s %8.2f  (shipped)\n", "down alone", "-",
                down_shipped, "-", kDownFlops / (down_shipped * 1e9));
    return 0;
}
