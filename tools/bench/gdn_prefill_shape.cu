// `gdn_prefill` at the production shape: which term owns the 169 us/token?
//
// The question, in one line: the chunked (UT-transform) gated delta rule is flat in
// sequence length — 164.6 / 168.9 / 169.1 / 169.0 us/token at chunk 1,024 / 4,096 /
// 8,192 / 16,384 — so it is 0.93-1.4 TFLOP/s of a box whose bf16 peak is at least
// 32.9 TFLOP/s. That is a kernel question, not an algorithm one, and this file is
// the counter pass: it times the shipped kernel at the real shape and prices each
// ablating variant against it, so the bound is named rather than guessed.
//
// Every variant here is an *instrument and not a candidate*: it computes a different
// number on purpose (a dropped barrier, a dropped exp, a dropped phase) and is
// reported by how much of the launch it accounts for. The control is the shipped
// kernel's own output bytes: the one change worth shipping must reproduce them
// exactly, so `--control` compares `out` and `state` word for word against the
// shipped kernel's.
//
// Build: nvcc -arch=sm_120a -O3 -o gdn_prefill_shape gdn_prefill_shape.cu
// Run  : tools/gpu-lock.sh .../gdn_prefill_shape [iterations] [--control]
//
// # Result: the one-block regime is not what `gdn_prefill` is paying for (2026-12-14)
//
// The shipped kernel is 1 block/SM on **both** of rule 37's counts - 100,608 B of
// dynamic shared (twice is 201,216 B of the SM's 102,400) and 127 regs at 512
// threads (65,024 B of the 65,536-byte file) - and it is 25.8 % of cluster
// device time in its family, so it was the one kernel the occupancy story had a
// subject for. Variant A (`gdn_prefill_l2` below) removes the block's 33,792 B
// staged key tile, halves the value columns and the block, and reaches
// **2 blocks/SM at 128 regs / 42,752 B with 0 spills**: inside both constraints.
//
// | | shipped | variant A |
// |---|---:|---:|
// | threads / value columns | 512 / 64 | 256 / 32 |
// | regs | 127 | 128 (0 spills, `__launch_bounds__(256,2)`) |
// | dynamic shared | 100,608 B | 42,752 B |
// | blocks/SM | 1 | **2** |
// | warps/SM | 16 of 48 | **16 of 48** (2 blocks x 8) |
// | launch, 48 v-heads x 16,384 tokens | **44.61 ms** | **95.15 ms (+113.3 %)** |
// | us/token/layer | 2.72 | 5.81 |
// | out / state words differing | - | **0 of 100,663,296, 0 of 786,432** |
//
// Two resident blocks with the same 16 warps and byte-identical output is
// **2.13x slower**, and the reason is the tile: the dot stage reads 64 rows of
// the chunk's keys per dim step, so the staged tile is 64 shared loads a step
// against 64 L1/L2 loads a step, and shared bandwidth is what the stage was
// buying. So the answer to "is `gdn_prefill` occupancy-bound" is **no**: it is
// trading warps for locality and locality wins, and the 64-entry per-thread dot
// array (`dots[gdn_chunk]`) makes any thread count that keeps the tile
// register-bound at one block anyway (128 regs at 256 threads is the *ceiling*
// for two blocks, and the tile plus 64 dot accumulators does not fit under it).
// The remaining route to two blocks is a smaller chunk - `dots[chunk]`, the key
// tile and the UT matrix all scale with it - which reassociates the solve and is
// a KLD arm, not a structural one.
//
// # Result: the shared-memory bank pads are flat, so conflicts are not the limiter (2026-12-15)
//
// The tensor form's own `ncu` pass counts **642.9e6 redundant shared wavefronts** on
// loads (61.3e6 on stores) against 1,487.9e6 shared wavefronts, i.e. the operand
// reads of the three `m16n8k16` stages take 1.9x the wavefronts they need. The
// fragment pattern is `stride * row + column` with eight rows and four columns two
// floats apart inside a warp, so `vnew_stride = v_cols + 1` (65) puts those 32 lanes
// on 14 of the 32 banks, `ut_stride = 64` puts the `row_out` stores on 4, and
// `state_stride = 65` is the same arithmetic as `vnew`.
//
// Repadding them is **flat**, so the conflicts are costing latency the warps are
// already hiding and not throughput. `tools/bench/gdn_prefill_shape.cu` with
// `prefill_vnew_pad` / `prefill_ut_pad` patched into `gdn.cu`'s body (20 iterations,
// `--tokens 16384`, exclusive lock, one build an arm):
//
// | arm | shared B | `gdn_prefill_mma` | vs ship |
// |---|---:|---:|---:|
// | ship (`vnew +1`, `ut +0`) | 100,608 | **29.842** | - |
// | `vnew +2` (stride 66) | 100,864 | 29.825 | -0.06 % |
// | `vnew +4` (stride 68, conflict-free by hand) | 101,376 | 29.825 | -0.06 % |
// | `ut +2` (stride 66) | 101,120 | 30.110 | **+0.90 %** |
//
// The three strides cannot all be padded anyway: 101,376 B is the per-block
// dynamic limit and the shipped kernel already asks 100,608, so only 768 B (192
// floats) is free - exactly `vnew +4`. A 768 B arm that buys 0.06 % closes the
// "the state update's operand layout is the next arm" reading of the tensor-form
// lane. The counters say why: the tensor form is **instruction-issue bound**, not
// shared-bandwidth bound - 4.875e9 instructions at 0.38 issue per scheduler-cycle,
// with `smsp__average_warps_issue_stalled_short_scoreboard` 2.33 of 9.31 cycles,
// `mio_throttle` 1.33, `math_pipe_throttle` 1.16, and the pipe split ALU 1,646e6 /
// FMA 1,378e6 / LSU 834e6 / XU 388e6 / tensor 94e6.
//
// The launch geometry, the shared-memory formula and the head sizes are
// `core/src/kernels/gdn.zig`'s, repeated here because a bench that asks the engine
// for them would need the engine.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../../core/src/kernels/gdn.cu"

namespace {

constexpr int kTokens = 16384;
constexpr int kKeyHeads = 16;
constexpr int kValueHeads = 48;
constexpr int kHead = 128;
constexpr int kChunk = 64;
// `gdn.cu`'s own prefill geometry, read back here so a drift is a compile error.
constexpr int kThreads = prefill_threads;
constexpr int kSplits = (kHead + prefill_v_cols_max - 1) / prefill_v_cols_max;
constexpr int kBlocks = kValueHeads * kSplits;
constexpr int kVCols = 64;

// MAC the launch performs, from the reference's own steps (I-148's table): the
// contraction work only, i.e. what the kernel would do with no split and no padding.
constexpr double kMacPerChunkValueHead =
    524288.0 + 1048576.0 + 1048576.0 + 266240.0 + 1048576.0;
constexpr double kLaunchFlops =
    2.0 * kMacPerChunkValueHead * (kTokens / kChunk) * kValueHeads;

// `gdn.zig`'s `prefillSharedBytes`, in floats and then in the bytes a launch takes:
// the third `<<<>>>` argument is bytes, and passing the float count is a launch
// with a quarter of the shared memory the kernel indexes (found the hard way).
// The last term is `cum` and `beta`, two `chunk` vectors - it read `4 * kChunk`
// until 2026-12-14, 512 B more than the kernel indexes.
constexpr size_t kSharedFloats =
    static_cast<size_t>(kHead) * (kVCols + 1) +
    kChunk * (kHead + prefill_key_pad) +
    kChunk * (kVCols + 1) +
    kChunk * kVCols +
    2 * kChunk;
constexpr size_t kSharedBytes = kSharedFloats * sizeof(float);

// ---------------------------------------------------------------------------
// Variant A: the same arithmetic at 32 value columns and 256 threads, with the
// chunk's keys read from L2 instead of staged in shared memory.
//
// The question it answers is whether `gdn_prefill`'s one-block-per-SM regime is
// worth buying at the price of the staged key tile. The shipped block is
// 100,608 B of dynamic shared - the key tile is 33,792 B of it - and 127 regs at
// 512 threads (65,024 of the 65,536-byte register file), so it is one block per
// SM on **both** counts. Dropping the tile and halving the value columns leaves
// 42,240 B and 127 regs at 256 threads: 85,632 B and 65,024 regs for two blocks,
// i.e. inside `AGENTS.md` rule 37's two constraints with nothing to spare.
//
// Nothing else moves. The dot stage still sums the same dims in the same
// ascending order per lane and still reduces eight lanes with the same
// butterfly; the chunk's 64 dot columns are covered in two passes of 32 because
// a 256-thread block has 32 columns of threads, and each pass writes different
// entries of the same matrix. The inter-chunk MMA covers the 32 value columns
// with eight warps (two products x four row bands) rather than sixteen. So the
// control is the shipped kernel's own output bytes, compared word for word.
constexpr int vx_threads = 256;
constexpr int vx_v_cols = 32;
constexpr int vx_columns = vx_threads / prefill_lanes;  // 32 dot columns a pass
static_assert(vx_columns == vx_v_cols, "a block's dot columns are its value columns");
constexpr int vx_dot_passes = (gdn_chunk + vx_columns - 1) / vx_columns;  // 2
constexpr int vx_splits = (kHead + vx_v_cols - 1) / vx_v_cols;            // 4
constexpr int vx_blocks = kValueHeads * vx_splits;                        // 192
constexpr int vx_warps = vx_threads / 32;                                 // 8
// Two resident blocks is the whole point of variant A, so the register file has
// to be divided rather than taken: 128 regs at 256 threads is exactly 65,536 B
// for two blocks. A block that cannot fit spills, which is a result, not a knob.

constexpr size_t vxSharedFloats =
    static_cast<size_t>(kHead) * (vx_v_cols + 1) +
    kChunk * (vx_v_cols + 1) +
    kChunk * kChunk +
    4 * kChunk;
constexpr size_t vxSharedBytes = vxSharedFloats * sizeof(float);

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "gdn-shape: line %d %s: %s\n", line, what,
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

float uniform(uint32_t *state) {
    return static_cast<float>(next(state) >> 8) * (1.0f / 16777216.0f) - 0.5f;
}

float *g_query = nullptr;
float *g_key = nullptr;
float *g_value = nullptr;
float *g_beta = nullptr;
float *g_decay = nullptr;
float *g_state = nullptr;
float *g_state_reference = nullptr;
__nv_bfloat16 *g_out = nullptr;
__nv_bfloat16 *g_out_reference = nullptr;

// The chunk's key rows as one strided view, so a row's element is
// `base[row * stride + dim]` - the address arithmetic the staged tile had, with a
// 64-bit base. A row past the sequence reads as zero, which is what the shipped
// kernel stages into `key_shared` for that row, so a padding row contributes
// nothing either way.
struct VxKeys {
    const float *base;
    int stride;

    __device__ __forceinline__ float at(int row, int dim) const {
        return base[(long)row * stride + dim];
    }
};

extern "C" __global__ void __launch_bounds__(vx_threads, 2) gdn_prefill_l2(
    const float *__restrict__ query,
    const float *__restrict__ key,
    const float *__restrict__ value,
    const float *__restrict__ beta,
    const float *__restrict__ decay,
    float *__restrict__ state,
    __nv_bfloat16 *__restrict__ out,
    int tokens,
    int num_k_heads,
    int num_v_heads,
    int k_head,
    int v_head) {
    extern __shared__ float shared[];

    const int splits = (v_head + vx_v_cols - 1) / vx_v_cols;
    const int head = (int)blockIdx.x / splits;
    const int split = (int)blockIdx.x - head * splits;
    const int column_base = split * vx_v_cols;
    const int v_cols = min(vx_v_cols, v_head - column_base);

    const int state_stride = v_cols + 1;
    const int vnew_stride = v_cols + 1;
    const int ut_stride = max(v_cols, gdn_chunk);

    float *state_shared = shared;                             // [k_head][v_cols]
    float *vnew_shared = state_shared + k_head * state_stride;  // [chunk][v_cols]
    float *row_out = vnew_shared + gdn_chunk * vnew_stride;     // [chunk][ut_stride]
    float *cum_shared = row_out + gdn_chunk * ut_stride;        // [chunk]
    float *beta_shared = cum_shared + gdn_chunk;                // [chunk]

    const int group = num_v_heads / num_k_heads;
    const int key_head = head / group;
    const long state_base = (long)head * k_head * v_head + column_base;

    const int column = (int)threadIdx.x / prefill_lanes;
    const int lane = (int)threadIdx.x % prefill_lanes;
    const int part = lane;
    const bool column_valid = column < v_cols;
    const int safe_column = column_valid ? column : v_cols - 1;

    for (int index = (int)threadIdx.x; index < k_head * v_cols; index += vx_threads) {
        const int dim = index / v_cols;
        const int col = index - dim * v_cols;
        state_shared[dim * state_stride + col] = state[state_base + (long)dim * v_head + col];
    }
    __syncthreads();

    const int chunks = (tokens + gdn_chunk - 1) / gdn_chunk;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int start = chunk * gdn_chunk;

        if ((int)threadIdx.x < gdn_chunk) {
            const int token = start + (int)threadIdx.x;
            cum_shared[threadIdx.x] = (token < tokens)
                ? decay[(long)token * num_v_heads + head] : 0.0f;
            beta_shared[threadIdx.x] = (token < tokens)
                ? beta[(long)token * num_v_heads + head] : 0.0f;
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            float running = 0.0f;
            for (int row = 0; row < gdn_chunk; ++row) {
                running += cum_shared[row];
                cum_shared[row] = running;
            }
        }
        __syncthreads();

        const float chunk_decay = expf(cum_shared[gdn_chunk - 1]);

        // This chunk's keys as a row view, and the rows that are real: the
        // staged tile held zeros past the sequence, so every read past
        // `live_rows` is a zero select here rather than a shared load.
        const VxKeys chunk_keys{
            key + ((long)start * num_k_heads + key_head) * k_head,
            num_k_heads * k_head,
        };
        const int live_rows = min(gdn_chunk, tokens - start);

        // The inter-chunk read and the reduced right-hand side of the solve:
        // two products x four row bands of eight warps, 32 value columns each.
        {
            const int warp = (int)threadIdx.x / 32;
            const int lane32 = (int)threadIdx.x % 32;
            const int product = warp >> 2;                 // 0: q . S, 1: k beta e^cum . S
            const int band = warp & 3;                     // which 16-row band
            const int quad = (lane32 & 3) * 2;
            const int group32 = lane32 >> 2;
            const int row_low = band * mma_m + group32;
            const int row_high = row_low + 8;
            const int token_low = start + row_low;
            const int token_high = start + row_high;

            const int read_low = min(token_low, tokens - 1);
            const int read_high = min(token_high, tokens - 1);
            float scale_low = 0.0f;
            float scale_high = 0.0f;
            if (product == 0) {
                scale_low = (token_low < tokens) ? expf(cum_shared[row_low]) : 0.0f;
                scale_high = (token_high < tokens) ? expf(cum_shared[row_high]) : 0.0f;
            } else {
                scale_low = (token_low < tokens)
                    ? beta_shared[row_low] * expf(cum_shared[row_low]) : 0.0f;
                scale_high = (token_high < tokens)
                    ? beta_shared[row_high] * expf(cum_shared[row_high]) : 0.0f;
            }
            // Both products read their A side from global memory, and a padding
            // row reads the last real token: its scale is exactly zero, so the
            // products it contributes are zero the same way the staged zero row's
            // were.
            const int row_low_read = min(row_low, live_rows - 1);
            const int row_high_read = min(row_high, live_rows - 1);
            const float *a_low = (product == 0)
                ? query + ((long)read_low * num_k_heads + key_head) * k_head
                : chunk_keys.base + (long)row_low_read * chunk_keys.stride;
            const float *a_high = (product == 0)
                ? query + ((long)read_high * num_k_heads + key_head) * k_head
                : chunk_keys.base + (long)row_high_read * chunk_keys.stride;

            float acc[vx_v_cols / mma_n][4];
            #pragma unroll
            for (int n = 0; n < vx_v_cols / mma_n; ++n) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    acc[n][v] = 0.0f;
                }
            }

            for (int k = 0; k < k_head; k += mma_k) {
                uint32_t a_hi[4];
                uint32_t a_lo[4];
                gdn_split_pair(a_low[k + quad], a_low[k + quad + 1], &a_hi[0], &a_lo[0]);
                gdn_split_pair(a_high[k + quad], a_high[k + quad + 1], &a_hi[1], &a_lo[1]);
                gdn_split_pair(a_low[k + quad + 8], a_low[k + quad + 9], &a_hi[2], &a_lo[2]);
                gdn_split_pair(a_high[k + quad + 8], a_high[k + quad + 9], &a_hi[3], &a_lo[3]);
                #pragma unroll
                for (int n = 0; n < vx_v_cols / mma_n; ++n) {
                    const int col = n * mma_n + group32;
                    const int safe = min(col, v_cols - 1);
                    uint32_t b_hi0, b_lo0, b_hi1, b_lo1;
                    gdn_split_pair(state_shared[(k + quad) * state_stride + safe],
                                   state_shared[(k + quad + 1) * state_stride + safe],
                                   &b_hi0, &b_lo0);
                    gdn_split_pair(state_shared[(k + quad + 8) * state_stride + safe],
                                   state_shared[(k + quad + 9) * state_stride + safe],
                                   &b_hi1, &b_lo1);
                    gdn_mma(acc[n], a_hi, b_hi0, b_hi1);
                    gdn_mma(acc[n], a_hi, b_lo0, b_lo1);
                    gdn_mma(acc[n], a_lo, b_hi0, b_hi1);
                }
            }

            #pragma unroll
            for (int n = 0; n < vx_v_cols / mma_n; ++n) {
                const int col = n * mma_n + quad;
                if (col < v_cols) {
                    if (product == 0) {
                        row_out[row_low * ut_stride + col] = acc[n][0] * scale_low;
                        row_out[row_low * ut_stride + col + 1] = acc[n][1] * scale_low;
                        row_out[row_high * ut_stride + col] = acc[n][2] * scale_high;
                        row_out[row_high * ut_stride + col + 1] = acc[n][3] * scale_high;
                    } else {
                        const long low_base = ((long)token_low * num_v_heads + head) * v_head +
                            column_base + col;
                        const long high_base = ((long)token_high * num_v_heads + head) * v_head +
                            column_base + col;
                        float scaled_low0 = 0.0f, scaled_low1 = 0.0f;
                        float scaled_high0 = 0.0f, scaled_high1 = 0.0f;
                        if (token_low < tokens) {
                            scaled_low0 = value[low_base] * beta_shared[row_low];
                            scaled_low1 = value[low_base + 1] * beta_shared[row_low];
                        }
                        if (token_high < tokens) {
                            scaled_high0 = value[high_base] * beta_shared[row_high];
                            scaled_high1 = value[high_base + 1] * beta_shared[row_high];
                        }
                        vnew_shared[row_low * vnew_stride + col] =
                            scaled_low0 - acc[n][0] * scale_low;
                        vnew_shared[row_low * vnew_stride + col + 1] =
                            scaled_low1 - acc[n][1] * scale_low;
                        vnew_shared[row_high * vnew_stride + col] =
                            scaled_high0 - acc[n][2] * scale_high;
                        vnew_shared[row_high * vnew_stride + col + 1] =
                            scaled_high1 - acc[n][3] * scale_high;
                    }
                }
            }
        }
        __syncthreads();

        // This thread's slice of the chunk's output, in registers for the whole
        // row loop, loaded before the dot matrix overwrites `row_out`.
        float row_acc[gdn_chunk / prefill_lanes];
        #pragma unroll
        for (int slot = 0; slot < gdn_chunk / prefill_lanes; ++slot) {
            const int ahead = lane + prefill_lanes * slot;
            row_acc[slot] = column_valid ? row_out[ahead * ut_stride + column] : 0.0f;
        }
        __syncthreads();

        // The whole intra-chunk dot matrix, 32 dot columns a pass. Each pass
        // reads the same fused row of `key` for its own `dot`, so the two passes
        // together visit exactly the 64 columns the shipped block's 64 columns of
        // threads do, with the same eight-lane partial sums.
        for (int pass = 0; pass < vx_dot_passes; ++pass) {
            const int dot = column + pass * vx_columns;
            float dots[gdn_chunk];
            #pragma unroll
            for (int row = 0; row < gdn_chunk; ++row) {
                dots[row] = 0.0f;
            }
            const bool live_dot = start + dot < tokens;
            for (int step = 0; step < prefill_register_dims; ++step) {
                const int dim = lane + prefill_lanes * step;
                if (dim >= k_head) {
                    continue;
                }
                const float second_key = (dot < live_rows)
                    ? chunk_keys.at(dot, dim) : 0.0f;
                const float second_query = live_dot
                    ? query[((long)(start + dot) * num_k_heads + key_head) * k_head + dim]
                    : 0.0f;
                #pragma unroll
                for (int row = 0; row < gdn_chunk; ++row) {
                    const float against = (row < live_rows)
                        ? chunk_keys.at(row, dim) : 0.0f;
                    const float other = (dot < row) ? second_key : second_query;
                    dots[row] += against * other;
                }
            }
            #pragma unroll
            for (int row = 0; row < gdn_chunk; ++row) {
                dots[row] = gdn_sum_lanes(dots[row]);
            }
            if (part == 0) {
                #pragma unroll
                for (int row = 0; row < gdn_chunk; ++row) {
                    row_out[row * ut_stride + dot] = (dot < row)
                        ? beta_shared[row] * dots[row] *
                              expf(cum_shared[row] - cum_shared[dot])
                        : dots[row] * expf(cum_shared[dot] - cum_shared[row]);
                }
            }
        }
        __syncthreads();

        for (int row = 0; row < gdn_chunk; ++row) {
            float total = (lane == 0) ? vnew_shared[row * vnew_stride + safe_column] : 0.0f;
            for (int inner = lane; inner < row; inner += prefill_lanes) {
                total -= row_out[row * ut_stride + inner] *
                         vnew_shared[inner * vnew_stride + safe_column];
            }
            total = gdn_sum_lanes(total);
            if (lane == 0 && column_valid) {
                vnew_shared[row * vnew_stride + column] = total;
            }
            __syncwarp(0xffffffffu);

            const float fresh = vnew_shared[row * vnew_stride + safe_column];
            if (column_valid) {
                #pragma unroll
                for (int slot = 0; slot < gdn_chunk / prefill_lanes; ++slot) {
                    const int ahead = lane + prefill_lanes * slot;
                    if (ahead >= row) {
                        row_acc[slot] += row_out[row * ut_stride + ahead] * fresh;
                    }
                }
            }
        }

        #pragma unroll
        for (int slot = 0; slot < gdn_chunk / prefill_lanes; ++slot) {
            const int row = lane + prefill_lanes * slot;
            const int token = start + row;
            if (token < tokens && column_valid) {
                out[((long)token * num_v_heads + head) * v_head + column_base + column] =
                    __float2bfloat16_rn(row_acc[slot]);
            }
        }

        {
            float total[prefill_register_dims];
            #pragma unroll
            for (int slot = 0; slot < prefill_register_dims; ++slot) {
                const int dim = lane + prefill_lanes * slot;
                total[slot] = 0.0f;
                if (dim < k_head) {
                    total[slot] = state_shared[dim * state_stride + safe_column] * chunk_decay;
                }
            }
            const float last_decay = cum_shared[gdn_chunk - 1];
            for (int row = 0; row < gdn_chunk; ++row) {
                const int token = start + row;
                if (token < tokens) {
                    const float fresh = vnew_shared[row * vnew_stride + safe_column];
                    const float decayed = expf(last_decay - cum_shared[row]) * fresh;
                    #pragma unroll
                    for (int slot = 0; slot < prefill_register_dims; ++slot) {
                        const int dim = lane + prefill_lanes * slot;
                        if (dim < k_head) {
                            total[slot] += chunk_keys.at(row, dim) * decayed;
                        }
                    }
                }
            }
            #pragma unroll
            for (int slot = 0; slot < prefill_register_dims; ++slot) {
                const int dim = lane + prefill_lanes * slot;
                if (dim < k_head && column_valid) {
                    state_shared[dim * state_stride + column] = total[slot];
                }
            }
        }
        __syncthreads();
    }

    for (int index = (int)threadIdx.x; index < k_head * v_cols; index += vx_threads) {
        const int dim = index / v_cols;
        const int col = index - dim * v_cols;
        state[state_base + (long)dim * v_head + col] = state_shared[dim * state_stride + col];
    }
}

// Tokens every launch covers; `--tokens` overrides it so a single chunk can be
// run in isolation, which is what separates the state update's own output from
// everything the intra-chunk path produces.
int g_tokens = kTokens;

void launch_prefill() {
    gdn_prefill<<<kBlocks, kThreads, kSharedBytes>>>(
        g_query, g_key, g_value, g_beta, g_decay, g_state, g_out, g_tokens,
        kKeyHeads, kValueHeads, kHead, kHead);
}

void launch_variant() {
    gdn_prefill_l2<<<vx_blocks, vx_threads, vxSharedBytes>>>(
        g_query, g_key, g_value, g_beta, g_decay, g_state, g_out, g_tokens,
        kKeyHeads, kValueHeads, kHead, kHead);
}

// The two tensor-pipe arms: the state update only, and the state update with the
// intra-chunk dot matrix. Same geometry, same shared request as the shipped
// kernel - the difference is the arithmetic unit of two contractions, so their
// control is a relative-error report against the shipped kernel's own output and
// not word identity (`gdn.cu`'s header note says why).
void launch_mma_state() {
    gdn_prefill_mma_state<<<kBlocks, kThreads, kSharedBytes>>>(
        g_query, g_key, g_value, g_beta, g_decay, g_state, g_out, g_tokens,
        kKeyHeads, kValueHeads, kHead, kHead);
}

void launch_mma() {
    gdn_prefill_mma<<<kBlocks, kThreads, kSharedBytes>>>(
        g_query, g_key, g_value, g_beta, g_decay, g_state, g_out, g_tokens,
        kKeyHeads, kValueHeads, kHead, kHead);
}
// The blocked-solve arm: the same dot matrix and state update, with the forward
// substitution in four 16-row blocks and the intra-chunk output on the tensor
// pipe (`.agents/tasks/gdn-blocked-solve-2026-12-16.md`).
void launch_mma_blocked() {
    gdn_prefill_mma_blocked<<<kBlocks, kThreads, kSharedBytes>>>(
        g_query, g_key, g_value, g_beta, g_decay, g_state, g_out, g_tokens,
        kKeyHeads, kValueHeads, kHead, kHead);
}
void launch_mma_blocked_col() {
    gdn_prefill_mma_blocked_col<<<kBlocks, kThreads, kSharedBytes>>>(
        g_query, g_key, g_value, g_beta, g_decay, g_state, g_out, g_tokens,
        kKeyHeads, kValueHeads, kHead, kHead);
}

// Largest absolute difference and its size relative to the reference's own
// largest magnitude, for the two buffers a change to this kernel can move.
void report_difference(const char *name, void (*launch)(),
                       const std::vector<float> &state_start,
                       const std::vector<float> &out_ref,
                       const std::vector<float> &state_ref,
                       size_t out_words, size_t state_words) {
    CHECK(cudaMemcpy(g_state, state_start.data(), state_start.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    launch();
    CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> out_got(out_words);
    std::vector<float> state_got(state_words);
    CHECK(cudaMemcpy(out_got.data(), g_out, out_words * sizeof(__nv_bfloat16),
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(state_got.data(), g_state, state_words * sizeof(float),
                     cudaMemcpyDeviceToHost));
    double out_scale = 1e-30, state_scale = 1e-30;
    for (size_t i = 0; i < out_words; ++i) {
        out_scale = std::max(out_scale, std::fabs((double)__bfloat162float(out_ref[i])));
    }
    for (size_t i = 0; i < state_words; ++i) {
        state_scale = std::max(state_scale, std::fabs((double)state_ref[i]));
    }
    double out_max = 0.0, state_max = 0.0;
    size_t out_diff = 0, state_diff = 0;
    size_t out_nonfinite = 0, state_nonfinite = 0;
    size_t ref_nonfinite = 0;
    for (size_t i = 0; i < out_words; ++i) {
        const double g = (double)__bfloat162float(out_got[i]);
        const double r = (double)__bfloat162float(out_ref[i]);
        if (!std::isfinite(r)) {
            ++ref_nonfinite;
        }
        if (!std::isfinite(g)) {
            ++out_nonfinite;
        }
        const double d = std::fabs(g - r);
        if (d != 0.0) {
            ++out_diff;
        }
        if (std::isfinite(d)) {
            out_max = std::max(out_max, d);
        }
    }
    for (size_t i = 0; i < state_words; ++i) {
        if (!std::isfinite((double)state_got[i])) {
            ++state_nonfinite;
        }
        const double d = std::fabs((double)state_got[i] - (double)state_ref[i]);
        if (d != 0.0) {
            ++state_diff;
        }
        if (std::isfinite(d)) {
            state_max = std::max(state_max, d);
        }
    }
    // Which part of the sequence moved: `out` of a chunk depends on the state the
    // previous chunk left, and on nothing else across chunk boundaries.
    const size_t value_row_words = (size_t)kValueHeads * kHead;
    size_t band_diff[3] = {0, 0, 0};
    const size_t band_start[3] = {0, 64, (size_t)g_tokens - 64};
    for (int band = 0; band < 3; ++band) {
        for (size_t token = band_start[band]; token < band_start[band] + 64; ++token) {
            for (size_t w = 0; w < value_row_words; ++w) {
                const size_t i = token * value_row_words + w;
                if (__bfloat16_as_ushort(out_got[i]) != __bfloat16_as_ushort(out_ref[i])) {
                    ++band_diff[band];
                }
            }
        }
    }
    std::printf(
        "%-28s out %zu/%zu words differ (max |d| %.3e of max|out| %.3e), "
        "non-finite got %zu ref %zu; state %zu/%zu differ (max |d| %.3e, "
        "%.3e of max|state| %.3e), non-finite %zu\n"
        "%-28s   tokens 0-63 %zu, 64-127 %zu, %d-%d %zu\n",
        name, out_diff, out_words, out_max, out_scale, out_nonfinite, ref_nonfinite,
        state_diff, state_words, state_max, state_max / state_scale, state_scale,
        state_nonfinite, "", band_diff[0], band_diff[1], (int)(g_tokens - 64),
        (int)(g_tokens - 1), band_diff[2]);
}

double time_launches(void (*launch)(), int iterations) {
    cudaEvent_t start;
    cudaEvent_t stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    launch();
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) {
        launch();
    }
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return static_cast<double>(ms) / iterations;
}

void print_rate(const char *name, double ms) {
    const double us_per_token = ms * 1000.0 / kTokens;
    std::printf(
        "%-28s %9.3f ms  %7.2f us/token  %6.2f TFLOP/s (contraction only)  "
        "%5.2f %% of 32.9 TF\n",
        name, ms, us_per_token, kLaunchFlops / (ms * 1e9),
        100.0 * (kLaunchFlops / (ms * 1e9)) / 32.9);
}

}  // namespace

int main(int argc, char **argv) {
    int iterations = 20;
    bool control = false;
    const char *dump = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--control") == 0) {
            control = true;
        } else if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            g_tokens = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            dump = argv[++i];
        } else {
            iterations = std::atoi(argv[i]);
        }
    }

    const size_t tokens = kTokens;
    const size_t key_row = static_cast<size_t>(kKeyHeads) * kHead;
    const size_t value_row = static_cast<size_t>(kValueHeads) * kHead;
    const size_t state_words = static_cast<size_t>(kValueHeads) * kHead * kHead;
    const size_t out_words = tokens * value_row;
    std::vector<float> query(tokens * key_row);
    std::vector<float> key(tokens * key_row);
    std::vector<float> value(tokens * value_row);
    std::vector<float> beta(tokens * kValueHeads);
    std::vector<float> decay(tokens * kValueHeads);
    std::vector<float> state(state_words);
    std::vector<float> out_ref(out_words);
    std::vector<float> state_ref(state_words);
    uint32_t seed = 0x9e3779b9u;
    for (size_t i = 0; i < query.size(); ++i) {
        query[i] = uniform(&seed);
    }
    for (size_t i = 0; i < key.size(); ++i) {
        key[i] = uniform(&seed);
    }
    for (size_t i = 0; i < value.size(); ++i) {
        value[i] = uniform(&seed);
    }
    // `decay` is a log-decay per (token, head), so it is negative; `beta` is a
    // sigmoid output. Both are per value head, which is the shape the kernel reads.
    for (size_t i = 0; i < beta.size(); ++i) {
        beta[i] = 0.5f + 0.5f * uniform(&seed);
    }
    for (size_t i = 0; i < decay.size(); ++i) {
        decay[i] = -0.02f + 0.01f * uniform(&seed);
    }
    for (size_t i = 0; i < state.size(); ++i) {
        state[i] = 0.1f * uniform(&seed);
    }

    CHECK(cudaMalloc(&g_query, query.size() * sizeof(float)));
    CHECK(cudaMalloc(&g_key, key.size() * sizeof(float)));
    CHECK(cudaMalloc(&g_value, value.size() * sizeof(float)));
    CHECK(cudaMalloc(&g_beta, beta.size() * sizeof(float)));
    CHECK(cudaMalloc(&g_decay, decay.size() * sizeof(float)));
    CHECK(cudaMalloc(&g_state, state.size() * sizeof(float)));
    CHECK(cudaMalloc(&g_state_reference, state.size() * sizeof(float)));
    CHECK(cudaMalloc(&g_out, out_words * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&g_out_reference, out_words * sizeof(__nv_bfloat16)));
    CHECK(cudaMemcpy(g_query, query.data(), query.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_key, key.data(), key.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_value, value.data(), value.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_beta, beta.data(), beta.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_decay, decay.data(), decay.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_state, state.data(), state.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    CHECK(cudaFuncSetAttribute(gdn_prefill,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(kSharedBytes)));

    int blocks_per_sm = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, gdn_prefill, kThreads,
        static_cast<int>(kSharedBytes)));
    cudaDeviceProp properties{};
    CHECK(cudaGetDeviceProperties(&properties, 0));
    std::printf(
        "shape: tokens %d, %d k-heads x %d, %d v-heads x %d, chunk %d\n"
        "grid %d x %d threads, %zu B shared of %zu B/block and %zu B/SM; "
        "%d blocks/SM, %d SMs => %.2f waves\n",
        kTokens, kKeyHeads, kHead, kValueHeads, kHead, kChunk, kBlocks, kThreads,
        kSharedBytes, properties.sharedMemPerBlockOptin,
        properties.sharedMemPerMultiprocessor, blocks_per_sm,
        properties.multiProcessorCount,
        static_cast<double>(kBlocks) / (properties.multiProcessorCount *
                                        std::max(1, blocks_per_sm)));

    if (control) {
        // The control this bench exists for: the shipped kernel's own output and
        // state are the reference every structural variant must reproduce. This
        // call fills it, so a variant added below compares against it rather than
        // against an assertion about it.
        launch_prefill();
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(out_ref.data(), g_out,
                         out_words * sizeof(__nv_bfloat16),
                         cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(state_ref.data(), g_state, state.size() * sizeof(float),
                         cudaMemcpyDeviceToHost));
        std::printf("control: shipped kernel's %zu out words and %zu state words "
                    "recorded as the reference\n",
                    out_words, state_words);
    }

    if (dump != nullptr) {
        // The byte-identity arm: a structural change must reproduce these two
        // buffers exactly, so one binary writes them and another compares.
        std::vector<__nv_bfloat16> out_got(out_words);
        std::vector<float> state_got(state_words);
        launch_prefill();
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(out_got.data(), g_out,
                         out_words * sizeof(__nv_bfloat16),
                         cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(state_got.data(), g_state, state.size() * sizeof(float),
                         cudaMemcpyDeviceToHost));
        FILE *file = std::fopen(dump, "wb");
        if (file == nullptr) {
            std::fprintf(stderr, "gdn-shape: cannot write %s\n", dump);
            return 1;
        }
        std::fwrite(out_got.data(), sizeof(__nv_bfloat16), out_got.size(), file);
        std::fwrite(state_got.data(), sizeof(float), state_got.size(), file);
        std::fclose(file);
        std::printf("dump: %zu out words and %zu state words written to %s\n",
                    out_words, state_words, dump);
    }

    const double shipped_ms = time_launches(launch_prefill, iterations);
    print_rate("gdn_prefill (shipped)", shipped_ms);
    std::printf("chunk: 36 layers -> %.1f ms per 16,384-token forward\n",
                shipped_ms * 36.0);

    // Variant A: 32 value columns, 256 threads, the key tile read from L2.
    CHECK(cudaFuncSetAttribute(gdn_prefill_l2,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(vxSharedBytes)));
    int vx_blocks_per_sm = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &vx_blocks_per_sm, gdn_prefill_l2, vx_threads,
        static_cast<int>(vxSharedBytes)));
    std::printf(
        "variant A: grid %d x %d threads, %zu B shared (was %zu), "
        "%d blocks/SM => %.2f waves at two blocks; %d blocks/SM for the shipped\n",
        vx_blocks, vx_threads, vxSharedBytes, kSharedBytes, vx_blocks_per_sm,
        static_cast<double>(vx_blocks) /
            (properties.multiProcessorCount * std::max(1, vx_blocks_per_sm)),
        blocks_per_sm);

    // The control: the shipped kernel's own `out` and `state`, word for word.
    // The variant must reproduce them exactly - every change here is structural.
    {
        CHECK(cudaMemcpy(g_state, state.data(), state.size() * sizeof(float),
                         cudaMemcpyHostToDevice));
        launch_variant();
        CHECK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> out_got(out_words);
        std::vector<float> state_got(state_words);
        CHECK(cudaMemcpy(out_got.data(), g_out,
                         out_words * sizeof(__nv_bfloat16),
                         cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(state_got.data(), g_state,
                         state_words * sizeof(float),
                         cudaMemcpyDeviceToHost));
        // The shipped reference has to be the one this call is compared with, so
        // it is recomputed here from the same initial state rather than reused
        // from whatever the timing loop above left in `g_out`.
        CHECK(cudaMemcpy(g_state, state.data(), state.size() * sizeof(float),
                         cudaMemcpyHostToDevice));
        launch_prefill();
        CHECK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> out_ref2(out_words);
        std::vector<float> state_ref2(state_words);
        CHECK(cudaMemcpy(out_ref2.data(), g_out,
                         out_words * sizeof(__nv_bfloat16),
                         cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(state_ref2.data(), g_state,
                         state_words * sizeof(float),
                         cudaMemcpyDeviceToHost));
        size_t out_mismatch = 0;
        for (size_t i = 0; i < out_words; ++i) {
            if (__bfloat16_as_ushort(out_got[i]) != __bfloat16_as_ushort(out_ref2[i])) {
                ++out_mismatch;
            }
        }
        size_t state_mismatch = 0;
        for (size_t i = 0; i < state_words; ++i) {
            if (std::memcmp(&state_got[i], &state_ref2[i], sizeof(float)) != 0) {
                ++state_mismatch;
            }
        }
        std::printf("control: variant vs shipped, %zu of %zu out words differ, "
                    "%zu of %zu state words differ\n",
                    out_mismatch, out_words, state_mismatch, state_words);
    }

    CHECK(cudaMemcpy(g_state, state.data(), state.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    const double variant_ms = time_launches(launch_variant, iterations);
    print_rate("gdn_prefill (variant A)", variant_ms);
    std::printf("chunk: 36 layers -> %.1f ms per 16,384-token forward "
                "(%+.1f %% vs shipped)\n",
                variant_ms * 36.0,
                100.0 * (variant_ms - shipped_ms) / shipped_ms);

    // ---- the tensor-pipe arms --------------------------------------------
    CHECK(cudaFuncSetAttribute(gdn_prefill_mma_state,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(kSharedBytes)));
    CHECK(cudaFuncSetAttribute(gdn_prefill_mma,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(kSharedBytes)));
    CHECK(cudaFuncSetAttribute(gdn_prefill_mma_blocked,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(kSharedBytes)));
    CHECK(cudaFuncSetAttribute(gdn_prefill_mma_blocked_col,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(kSharedBytes)));
    int mma_state_blocks = 0;
    int mma_blocks = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mma_state_blocks,
                                                       gdn_prefill_mma_state, kThreads,
                                                       static_cast<int>(kSharedBytes)));
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mma_blocks, gdn_prefill_mma,
                                                       kThreads,
                                                       static_cast<int>(kSharedBytes)));
    std::printf("tensor-pipe arms: %d blocks/SM (state), %d blocks/SM (state + dot), "
                "both %zu B shared\n",
                mma_state_blocks, mma_blocks, kSharedBytes);

    // The shipped kernel's own output from the same starting state is the
    // reference the two arms are measured against.
    CHECK(cudaMemcpy(g_state, state.data(), state.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    launch_prefill();
    CHECK(cudaDeviceSynchronize());
    {
        std::vector<__nv_bfloat16> out_words_ref(out_words);
        std::vector<float> state_words_ref(state_words);
        CHECK(cudaMemcpy(out_words_ref.data(), g_out,
                         out_words * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(state_words_ref.data(), g_state, state_words * sizeof(float),
                         cudaMemcpyDeviceToHost));
        std::vector<float> out_ref_f(out_words);
        for (size_t i = 0; i < out_words; ++i) {
            out_ref_f[i] = __bfloat162float(out_words_ref[i]);
        }
        report_difference("gdn_prefill_mma_state", launch_mma_state, state, out_ref_f,
                          state_words_ref, out_words, state_words);
        report_difference("gdn_prefill_mma", launch_mma, state, out_ref_f,
                          state_words_ref, out_words, state_words);
        report_difference("gdn_prefill_mma_blocked", launch_mma_blocked, state, out_ref_f,
                          state_words_ref, out_words, state_words);
        report_difference("gdn_prefill_mma_blocked_col", launch_mma_blocked_col, state, out_ref_f,
                          state_words_ref, out_words, state_words);
    }

    CHECK(cudaMemcpy(g_state, state.data(), state.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    const double mma_state_ms = time_launches(launch_mma_state, iterations);
    print_rate("gdn_prefill (tensor state)", mma_state_ms);
    std::printf("  vs shipped %+.1f %%  (per layer: %.2f -> %.2f us/token)\n",
                100.0 * (mma_state_ms - shipped_ms) / shipped_ms,
                shipped_ms * 1000.0 / kTokens, mma_state_ms * 1000.0 / kTokens);

    CHECK(cudaMemcpy(g_state, state.data(), state.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    const double mma_ms = time_launches(launch_mma, iterations);
    print_rate("gdn_prefill (tensor both)", mma_ms);
    std::printf("  vs shipped %+.1f %%  (per layer: %.2f -> %.2f us/token)\n",
                100.0 * (mma_ms - shipped_ms) / shipped_ms,
                shipped_ms * 1000.0 / kTokens, mma_ms * 1000.0 / kTokens);

    CHECK(cudaMemcpy(g_state, state.data(), state.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    const double blocked_ms = time_launches(launch_mma_blocked, iterations);
    print_rate("gdn_prefill (blocked)", blocked_ms);
    std::printf("  vs tensor both %+.1f %%, vs shipped %+.1f %%  (%.2f us/token)\n",
                100.0 * (blocked_ms - mma_ms) / mma_ms,
                100.0 * (blocked_ms - shipped_ms) / shipped_ms,
                blocked_ms * 1000.0 / kTokens);

    CHECK(cudaMemcpy(g_state, state.data(), state.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    const double blocked_col_ms = time_launches(launch_mma_blocked_col, iterations);
    print_rate("gdn_prefill (blocked_col)", blocked_col_ms);
    std::printf("  vs blocked %+.1f %% (%0.3f -> %0.3f ms), vs shipped %+.1f %%\n",
                100.0 * (blocked_col_ms - blocked_ms) / blocked_ms, blocked_ms, blocked_col_ms,
                100.0 * (blocked_col_ms - shipped_ms) / shipped_ms);
    return 0;
}
