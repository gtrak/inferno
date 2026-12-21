// Gated DeltaNet kernels: the four stages of a linear-attention layer that are
// not a GEMM.
//
// Every entry point is `extern "C"` so the cubin exposes unmangled symbols that
// `core/src/kernels/gdn.zig` looks up by name. Arithmetic order follows
// `tools/ref-trace/reference/modeling_qwen4_exp.py` lines 220-641 and is checked
// against the fp32 CPU oracle `core/src/ref/gdn.zig`.
//
//   gdn_conv        causal depthwise conv (kernel 4, SiLU) + history update
//   gdn_prefill     chunked (UT-transform) gated delta rule, chunk 64
//   gdn_decode      recurrent single-token gated delta rule + gated RMSNorm
//   gdn_gate_norm   RMSNormGated(out, z) for the prefill path
//
// Layouts are token-major wherever a token's row is consumed as a whole
// (`[tokens][width]`), because that is what the projection GEMMs produce and
// what the next stage reads. The recurrent state and the conv history are the
// two exceptions: they are the per-sequence state pool buffers, head-major and
// channel-major respectively.
//
// Dtypes follow the reference (`modeling_qwen4_exp.py:309-313` upcasts the
// rule's operands before it runs): `query`, `key`, `value`, `beta`, `decay` and
// the recurrent state are f32; the conv input/output, `out` and the gated-norm
// gate `z` are bf16. `gdn.zig`'s header table is the contract the engine codes
// against.
//
// Launch geometry (checked by the Zig wrappers):
//   gdn_conv       grid (ceil(conv_dim / 32), 1, 1)   block (32, tile, 1)
//                  `tile` is 8 for a prefill and 1 for a decode step
//   gdn_prefill    grid (num_v_heads * v_splits, 1, 1)  block (256, 1, 1)
//   gdn_decode     grid (num_v_heads, 1, 1)           block (1024, 1, 1)
//   gdn_decode_reg_state  grid (num_v_heads, 1, 1)    block (128, 1, 1)
//   gdn_gate_norm  grid (ceil(rows / gate_norm_rows_per_block), 1, 1)
//                                                   block (128, 1, 1)
//
// Shared memory: `gdn_conv` uses a fixed static tile, the other three take a
// dynamic allocation that `gdn.zig` sizes exactly (the formulas are repeated
// there, which is why the layouts are spelled out in the kernels):
//   gdn_prefill     (k_head * (v_cols + 1) + chunk * (k_head + 4) +
//                     chunk * (v_cols + 1) + 4 * chunk) f32, v_cols <= 64
//   gdn_decode      (k_head * v_head + 2 * k_head + v_head + 32) f32
//   gdn_decode_reg_state  (2 * k_head + v_head + 32) f32
//   gdn_gate_norm   (gate_norm_rows_per_block * gate_norm_row_warps) f32

#include <cstdint>

#include <cuda_bf16.h>

namespace {

// Chunk of the UT transform, fixed by the reference implementation.
constexpr int gdn_chunk = 64;

// Production head dimensions (`linear_key_head_dim` / `linear_value_head_dim`).
// The real dimensions travel as arguments; this is only the compile-time bound
// the thread mapping and the register budget are sized for.
constexpr int head_dim_max = 128;

// `gdn_prefill` geometry. One block owns `prefill_v_cols_max` value columns of
// one value head, so the production 48 x 128 value dimension becomes 96 blocks
// instead of 48 and a block's state slice is 128 x 64 fp32 = 32 KiB instead of
// 64 KiB. `prefill_lanes` threads cooperate on one output column's reduction over
// the key dimension.
constexpr int prefill_threads = 512;
constexpr int prefill_v_cols_max = 64;
constexpr int prefill_lanes = 8;

// Output rows and key dimensions one thread holds while a chunk is in flight:
// `chunk / lanes` rows of output, and `head_dim_max / lanes` key dimensions of
// the state update. Both are sized for the compile-time bound, and the state
// update skips the dimensions past the runtime `k_head`.
constexpr int prefill_register_rows = gdn_chunk / prefill_lanes;
constexpr int prefill_register_dims = head_dim_max / prefill_lanes;

// Bank pad on the staged key tile. The dot stage's threads read
// `4 * j + dim` with four `j` a warp, which is conflict-free at this stride.
constexpr int prefill_key_pad = 4;

// `gdn_prefill`'s tensor-pipe stages. `m16n8k16` at row.col is the instruction
// the dense and hyper families already use; one warp owns a 16-row band of a
// 64-row product and `prefill_mma_cols` output columns of it.
constexpr int mma_m = 16;
constexpr int mma_n = 8;
constexpr int mma_k = 16;
constexpr int prefill_mma_cols = 32;              // 4 n-tiles of 8 a warp
// The stage-D decomposition needs exactly sixteen warps: two products x two
// column halves x four row bands.
constexpr int prefill_mma_warps = prefill_threads / 32;
static_assert(prefill_mma_warps == 16, "gdn_prefill's tensor-pipe stage assumes 16 warps");
static_assert(head_dim_max % mma_k == 0, "the k loop steps by mma_k");


// `gdn_conv` geometry: the model's `linear_conv_kernel_dim` is 4, and a block
// owns 32 channels for the whole sequence so the history update is race free.
// `conv_token_tile` is the largest token tile; the caller picks the actual tile
// as `blockDim.y`, so a decode step (one token) does not launch eight slots per
// block and throw seven away.
constexpr int conv_kernel = 4;
constexpr int conv_history = conv_kernel - 1;
constexpr int conv_channels_per_block = 32;
constexpr int conv_token_tile_max = 8;

// `gdn_gate_norm` geometry: one **row group** of
// `gate_norm_threads_per_row` threads holds `gate_norm_rows_per_block` rows in
// registers at once. The row width is a value head, bounded by `head_dim_max`,
// so a group is one value a thread and the reduction is a butterfly inside each
// of the row's four warps - the shipped per-row geometry one group down, and the
// same tree, because a row's operands are paired as the block-wide sum paired
// them (`gdn_row_fold`).
//
// The rows a group holds are what the counters asked for. The one-row geometry
// ran 196,608 blocks of 128 threads for a 4,096-token slice at 250 GB/s of the
// 448 GB/s byte floor, and its stall profile said why: `long_scoreboard` 15.1 of
// the 26 cycles a warp waits, i.e. one global load in flight a thread and
// nothing else. Holding six rows in registers gives six independent loads a
// thread and one barrier for the six reductions; measured on this box at the
// production shape, `tools/bench/gdn_gate_norm_shape.cu`: 0.6052 ms -> 0.3730 ms
// (**-38.4 %, 250 -> 405 GB/s of the floor**), the block's bytes the same and
// the digest of the output unchanged.
constexpr int gate_norm_threads_per_row = 128;
constexpr int gate_norm_rows_per_block = 6;
constexpr int gate_norm_threads = gate_norm_threads_per_row;
// Floats of scratch one row's cross-warp fold needs in that kernel: one per warp
// of a row group.
constexpr int gate_norm_row_warps = gate_norm_threads_per_row / 32;
// The same for `gdn_decode`, whose row group is its whole 1024-thread block (32
// warps); its own scratch is sized by this one.
constexpr int gate_norm_decode_warps = 32;

// Values of `activation`, matching the order of `Activation` in
// `core/src/ref/ops.zig`.
constexpr int activation_silu = 1;
constexpr int activation_sigmoid = 2;

// Sum of `value` across the `prefill_lanes` threads that share one output
// column. Those threads are `threadIdx.x`'s low bits, so they sit in one warp
// and the butterfly needs no shared memory and no barrier. Every one of them
// ends up holding the full sum.
__device__ __forceinline__ float gdn_sum_lanes(float value) {
    #pragma unroll
    for (int offset = 1; offset < prefill_lanes; offset <<= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

// One `mma.sync.m16n8k16` at row.col: A is m16k16 row-major, B is k16n8 with k
// contiguous, the accumulator is f32. Same instruction and operand order as
// `hm_mma` in `elementwise.cu` and `gemm_bf16`.
__device__ __forceinline__ void gdn_mma(float d[4], const uint32_t a[4],
                                        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

__device__ __forceinline__ uint32_t gdn_pack(__nv_bfloat16 low,
                                             __nv_bfloat16 high) {
    return static_cast<uint32_t>(__bfloat16_as_ushort(low)) |
        (static_cast<uint32_t>(__bfloat16_as_ushort(high)) << 16);
}

// Two f32 as one operand word, and the same two as its residual word:
// `hi` is the rounded pair and `lo` the pair of residuals, so `hi + lo`
// reproduces the f32 to 2^-18 per element. This is `ew_hyper_mma_bf16`'s split
// (`hm_stage_a` in `elementwise.cu`), applied to one pair at a time.
//
// Each pair is one `cvt.rn.bf16x2.f32` (`F2FP.BF16.F32.PACK_AB`) per word; the
// residual's operands come off the packed word by a shift and a mask. The scalar
// form (`__float2bfloat16_rn` twice plus `gdn_pack`) compiled to four scalar
// `F2F.BF16.F32`, two `IMAD.U32` shifts, two `FADD` and two `PRMT` = ten
// instructions a pair; this is six, with the same round-to-nearest-even per
// element, so the operand words are bit-identical (`tools/bench` `--control`).
// The scan is instruction-issue bound and the split is ~30 % of its instruction
// stream, so the four saved instructions are the cut.
__device__ __forceinline__ void gdn_split_pair(float x0, float x1,
                                               uint32_t *hi, uint32_t *lo) {
    uint32_t high_word;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(high_word) : "f"(x1), "f"(x0));
    const float h0 = __uint_as_float(high_word << 16);
    const float h1 = __uint_as_float(high_word & 0xffff0000u);
    uint32_t low_word;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;"
        : "=r"(low_word) : "f"(x1 - h1), "f"(x0 - h0));
    *hi = high_word;
    *lo = low_word;
}

// `x * sigmoid(x)`, spelled as the reference does.
__device__ __forceinline__ float gdn_silu(float value) {
    return value / (1.0f + expf(-value));
}

// `x / (1 + exp(-x))` or `1 / (1 + exp(-x))`; `activation_silu` is the model's
// `hidden_act`, the gate of `RMSNormGated` uses `output_gate_type`.
__device__ __forceinline__ float gdn_activate(float value, int activation) {
    if (activation == activation_silu) {
        return gdn_silu(value);
    }
    if (activation == activation_sigmoid) {
        return 1.0f / (1.0f + expf(-value));
    }
    return value;
}

// Round through bf16, the dtype the engine stores every intermediate in.
__device__ __forceinline__ float gdn_round_bf16(float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

// Sum of `value` over every lane of one warp: the shipped block-wide sum's
// first stage, unchanged. Only lane 0 ends with the warp's partial.
__device__ __forceinline__ float gdn_warp_sum(float value) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

// Fold of one row's warp partials, as the shipped block-wide sum folded them:
// lane `i` of the calling warp takes partial `i` for `i < warps` and zero past
// them, then the same `shfl_down` walk (`16, 8, 4, 2, 1`) that the block-wide
// form walked over its warp partials. Every warp of the row group calls this on
// the same partials and broadcasts the result from lane 0, which is why one
// barrier is enough and why the pairing - (p0 + p2) + (p1 + p3) for a row of four
// warps - is bit for bit the shipped one.
__device__ __forceinline__ float gdn_row_fold(const float *partial,
                                              int local_tid,
                                              int local_threads) {
    const unsigned mask = 0xffffffffu;
    const int lane = local_tid & 31;
    const int warps = (local_threads + 31) >> 5;

    float total = 0.0f;
    if (lane < warps) {
        total = partial[lane];
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        total += __shfl_down_sync(mask, total, offset);
    }
    return __shfl_sync(mask, total, 0);
}

// Sum of `value` over one **row group** of `local_threads` threads, delivered to
// every thread of it: the butterfly, one float a warp in `partial`, one barrier,
// the fold. `gdn_decode`'s fused norm is its one caller.
//
// `partial` holds `(local_threads + 31) / 32` floats owned by the group. The
// barrier is block-wide, so every thread of the block reaches it.
__device__ __forceinline__ float gdn_row_sum(float value, float *partial,
                                             int local_tid,
                                             int local_threads) {
    const int lane = local_tid & 31;
    const int warp = local_tid >> 5;

    value = gdn_warp_sum(value);
    if (lane == 0) {
        partial[warp] = value;
    }
    __syncthreads();
    return gdn_row_fold(partial, local_tid, local_threads);
}

// `RMSNormGated(values, gate)` over one head row held in shared memory.
//
// The reference normalises first, then multiplies by the per-head weight and
// the activated gate (`ref/ops.zig`'s `rmsnorm_gated`, which is the oracle this
// kernel is gated against). `values` arrives as fp32 accumulators and is
// rounded through bf16 first, because the engine keeps `core_attn_out` in a
// bf16 activation buffer before the norm; the normalised value itself is *not*
// re-rounded, because the oracle does not and the extra bf16 step would only
// add a rounding that the reference does not model.
//
// `gdn_decode`'s fused norm: the row is the block's own, `local_threads` wide
// from `local_tid` 0, because that kernel has one value head a block and 1024
// threads. `gdn_gate_norm` reads bf16 rows instead and needs neither the
// staging nor the rounding - the round of a bf16 value is that value - so it
// keeps its own body and shares only the reduction.
__device__ __forceinline__ void gdn_gate_norm_row(
    float *values,
    const __nv_bfloat16 *gate,
    const float *weight,
    __nv_bfloat16 *out,
    int width,
    float epsilon,
    int activation,
    float *partial,
    int local_tid,
    int local_threads) {
    for (int index = local_tid; index < width; index += local_threads) {
        values[index] = gdn_round_bf16(values[index]);
    }
    __syncthreads();

    float squares = 0.0f;
    for (int index = local_tid; index < width; index += local_threads) {
        squares += values[index] * values[index];
    }
    const float total = gdn_row_sum(squares, partial, local_tid, local_threads);
    const float scale = rsqrtf(total / (float)width + epsilon);

    for (int index = local_tid; index < width; index += local_threads) {
        const float normed = values[index] * scale;
        const float gated = gdn_activate(__bfloat162float(gate[index]), activation);
        out[index] = __float2bfloat16_rn(weight[index] * normed * gated);
    }
}

}  // namespace

// Causal depthwise conv over `[history | x]`, SiLU, then the history update.
//
// `x` and `out` are `[tokens][conv_dim]`; `weight` is `[conv_dim][4]`;
// `state` is `[conv_dim][3]`, channel-major, holding the last three raw values
// of the sequence, and is updated in place. Output position t reads the window
// starting at t - 3, which is `F.conv1d(padding=k-1)[:, :, :S]`.
//
// One block owns 32 channels for every token of the call, which is what makes
// the in-place history update race free: no other block reads or writes those
// channels. Decode is the same kernel with `tokens == 1`.
extern "C" __global__ void gdn_conv(
    const __nv_bfloat16 *__restrict__ x,
    const float *__restrict__ weight,
    float *__restrict__ state,
    __nv_bfloat16 *__restrict__ out,
    int tokens,
    int conv_dim) {
    // window[channel][history .. history + conv_token_tile) is the current
    // tile; [0, history) is the retained tail of the previous one.
    __shared__ float window[conv_channels_per_block][conv_history + conv_token_tile_max];

    const int channel_in_block = threadIdx.x;
    const int slot = threadIdx.y;
    const int channel = blockIdx.x * conv_channels_per_block + threadIdx.x;
    const bool channel_valid = channel < conv_dim;

    float taps[conv_kernel];
    #pragma unroll
    for (int j = 0; j < conv_kernel; ++j) {
        taps[j] = 0.0f;
        if (channel_valid) {
            taps[j] = weight[channel * conv_kernel + j];
        }
    }

    if (slot == 0) {
        #pragma unroll
        for (int j = 0; j < conv_history; ++j) {
            window[channel_in_block][j] = 0.0f;
            if (channel_valid) {
                window[channel_in_block][j] = state[channel * conv_history + j];
            }
        }
    }
    __syncthreads();

    const int tile = (int)blockDim.y;
    for (int tile_start = 0; tile_start < tokens; tile_start += tile) {
        const int token = tile_start + slot;
        const bool token_valid = token < tokens;

        float loaded = 0.0f;
        if (channel_valid && token_valid) {
            loaded = __bfloat162float(x[token * conv_dim + channel]);
        }
        window[channel_in_block][conv_history + slot] = loaded;
        __syncthreads();

        if (channel_valid && token_valid) {
            float total = 0.0f;
            #pragma unroll
            for (int j = 0; j < conv_kernel; ++j) {
                total += taps[j] * window[channel_in_block][slot + j];
            }
            out[token * conv_dim + channel] = __float2bfloat16_rn(gdn_silu(total));
        }
        __syncthreads();

        // Slide the window by the number of tokens this tile actually held, so
        // a short final tile keeps the tail of the previous window.
        const int advanced = min(tile, tokens - tile_start);
        if (slot == 0) {
            #pragma unroll
            for (int j = 0; j < conv_history; ++j) {
                window[channel_in_block][j] = window[channel_in_block][advanced + j];
            }
        }
        __syncthreads();
    }

    if (slot == 0 && channel_valid) {
        #pragma unroll
        for (int j = 0; j < conv_history; ++j) {
            state[channel * conv_history + j] = window[channel_in_block][j];
        }
    }
}

// `RMSNormGated(out, z)`: one row group of `gate_norm_rows_per_block` rows.
//
// `values`, `gate` and `out` are `[rows][width]` and `weight` is `[width]`. The
// width is a value head and a group is one value a thread, so the whole row is
// in registers: no staged copy, no rounding (the input is bf16, and the round
// of a bf16 value is that value), one barrier for every row's warp partials and
// the fold read by every warp of the block.
//
// A row past the end of the tensor reads the last row and writes nothing: the
// arithmetic it throws away is cheaper than a branch between a thread and the
// barrier.
extern "C" __global__ void __launch_bounds__(gate_norm_threads)
gdn_gate_norm(
    const __nv_bfloat16 *__restrict__ values,
    const __nv_bfloat16 *__restrict__ gate,
    const float *__restrict__ weight,
    __nv_bfloat16 *__restrict__ out,
    int rows,
    int width,
    float epsilon,
    int activation) {
    extern __shared__ float shared[];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool element = tid < width;
    const int first =
        static_cast<int>(blockIdx.x) * gate_norm_rows_per_block;

    float item[gate_norm_rows_per_block];
    float squares[gate_norm_rows_per_block];
    long base[gate_norm_rows_per_block];
    bool live[gate_norm_rows_per_block];
    #pragma unroll
    for (int row = 0; row < gate_norm_rows_per_block; ++row) {
        const int index = first + row;
        live[row] = index < rows;
        base[row] = static_cast<long>(live[row] ? index : rows - 1) * width;
        item[row] = element ? __bfloat162float(values[base[row] + tid]) : 0.0f;
    }
    #pragma unroll
    for (int row = 0; row < gate_norm_rows_per_block; ++row) {
        squares[row] = gdn_warp_sum(item[row] * item[row]);
    }
    if (lane == 0) {
        #pragma unroll
        for (int row = 0; row < gate_norm_rows_per_block; ++row) {
            shared[row * gate_norm_row_warps + warp] = squares[row];
        }
    }
    __syncthreads();

    #pragma unroll
    for (int row = 0; row < gate_norm_rows_per_block; ++row) {
        const float total = gdn_row_fold(shared + row * gate_norm_row_warps, tid,
                                         gate_norm_threads_per_row);
        const float scale = rsqrtf(total / (float)width + epsilon);
        const float normed = item[row] * scale;
        if (live[row] && element) {
            const float gated =
                gdn_activate(__bfloat162float(gate[base[row] + tid]), activation);
            out[base[row] + tid] =
                __float2bfloat16_rn(weight[tid] * normed * gated);
        }
    }
}

// Recurrent gated delta rule for one token, with the gated RMSNorm folded in.
//
// One block per value head. The 128x128 fp32 recurrent state lives in shared
// memory: 64 KiB at the production head size, so the caller raises the dynamic
// shared limit to the 99 KiB one block may opt into (asserted in `gdn.zig`).
// The state is loaded, decayed, updated by the delta rule, read once for the
// output and written back. The gate of the same head is applied by this block as well, so a decode
// step is two launches per layer: `gdn_conv` and this kernel.
//
// `query` and `key` are `[num_k_heads][k_head]`, `value` and `gate` are
// `[num_v_heads][v_head]` for this token, `beta` and `decay` are
// `[num_v_heads]`, `state` is `[num_v_heads][k_head][v_head]`.
//
// The output uses the identity
//   sum_d (s_d + k_d * delta) * q_d = sum_d s_d q_d + delta * (k . q)
// with `s` the decayed state, which halves the passes over the state in shared
// memory against reading the updated state again. It is algebraically the same
// sum as the reference's second reduction.
extern "C" __global__ void gdn_decode(
    const float *__restrict__ query,
    const float *__restrict__ key,
    const float *__restrict__ value,
    const float *__restrict__ beta,
    const float *__restrict__ decay,
    float *__restrict__ state,
    const __nv_bfloat16 *__restrict__ gate,
    const float *__restrict__ norm_weight,
    __nv_bfloat16 *__restrict__ out,
    int num_k_heads,
    int k_head,
    int v_head,
    float epsilon,
    int activation) {
    extern __shared__ float shared[];
    float *state_shared = shared;                       // [k_head][v_head]
    float *query_shared = state_shared + k_head * v_head;  // [k_head]
    float *key_shared = query_shared + k_head;             // [k_head]
    float *core_shared = key_shared + k_head;              // [v_head]
    float *scratch = core_shared + v_head;

    const int head = blockIdx.x;
    const int group = (int)gridDim.x / num_k_heads;
    const int key_head = head / group;
    const long state_base = (long)head * k_head * v_head;
    const long source = (long)key_head * k_head;

    for (int index = threadIdx.x; index < k_head * v_head; index += blockDim.x) {
        state_shared[index] = state[state_base + index];
    }
    if (threadIdx.x < k_head) {
        query_shared[threadIdx.x] = query[source + threadIdx.x];
        key_shared[threadIdx.x] = key[source + threadIdx.x];
    }
    __syncthreads();

    if (threadIdx.x < v_head) {
        const int column = threadIdx.x;
        const float step_decay = expf(decay[head]);
        const float learning_rate = beta[head];

        // Decay the state and reduce both dot products the delta rule needs in
        // one pass over the column: `kv_mem` against the key and the decayed
        // value against the query.
        float memory = 0.0f;
        float decayed_output = 0.0f;
        float key_query = 0.0f;
        for (int dim = 0; dim < k_head; ++dim) {
            const float decayed = state_shared[dim * v_head + column] * step_decay;
            state_shared[dim * v_head + column] = decayed;
            memory += decayed * key_shared[dim];
            decayed_output += decayed * query_shared[dim];
            key_query += key_shared[dim] * query_shared[dim];
        }
        const float expected = value[(long)head * v_head + column];
        const float delta = (expected - memory) * learning_rate;

        for (int dim = 0; dim < k_head; ++dim) {
            state_shared[dim * v_head + column] += key_shared[dim] * delta;
        }
        core_shared[column] = decayed_output + delta * key_query;
    }
    __syncthreads();

    gdn_gate_norm_row(
        core_shared,
        gate + (long)head * v_head,
        norm_weight,
        out + (long)head * v_head,
        v_head,
        epsilon,
        activation,
        scratch,
        static_cast<int>(threadIdx.x),
        static_cast<int>(blockDim.x));
    __syncthreads();

    for (int index = threadIdx.x; index < k_head * v_head; index += blockDim.x) {
        state[state_base + index] = state_shared[index];
    }
}

// The same recurrent rule and the same gated norm with the head's state in the
// **registers** of the thread that owns its value column, instead of in 64 KiB
// of shared memory.
//
// That one change is what makes all 48 heads resident at once. `gdn_decode`
// stages the 128 x 128 fp32 state in shared, against the 100 KiB a
// multiprocessor offers, so a block a multiprocessor is 36 blocks then 12 - a
// 1.5x parallel time by construction, whatever the block does - and the
// measured 28.2 us a launch (223 GB/s of the 448 GB/s byte floor,
// `tools/bench/gdn_decode_shape.cu`) was that wave plus a scalar copy loop. With
// the state in registers a block needs `2 * k_head + v_head + 32` floats of
// shared, so `floor(65536 / (187 * 128)) = 2` blocks are resident per SM and
// the 48 heads are one wave. Measured on this box at the production shape:
// **28.2 us -> 13.6 us in the engine's own cold-state regime, 463 GB/s**, i.e.
// at the read ceiling, with the state and output bytes unchanged.
//
// Bit-identity is by construction, not by tolerance: one thread still owns one
// value column and walks `dim` from 0 to `k_head` in ascending order for the
// same `decayed = state * step_decay` and the same three chains, so every
// partial sum is the same sequence of the same additions; the gated norm's row
// group is this block's 128 threads, four warps, and `gdn_row_fold` pairs those
// four partials exactly as it paired the shipped block's (its warps 4..31 held
// zeros). `gdn.zig`'s `gdn_decode` and `gdn_decode_reg_state agree byte for byte`
// test runs both kernels on the same inputs and compares the state and the
// output byte for byte.
//
// Geometry: one block per value head, `head_dim_max` threads (one per value
// column), and the state tile bounded by the compile-time `head_dim_max` with
// `k_head` a predicate on each step, so a narrower head still computes its own
// dims in its own order.
extern "C" __global__ void __launch_bounds__(head_dim_max)
gdn_decode_reg_state(
    const float *__restrict__ query,
    const float *__restrict__ key,
    const float *__restrict__ value,
    const float *__restrict__ beta,
    const float *__restrict__ decay,
    float *__restrict__ state,
    const __nv_bfloat16 *__restrict__ gate,
    const float *__restrict__ norm_weight,
    __nv_bfloat16 *__restrict__ out,
    int num_k_heads,
    int k_head,
    int v_head,
    float epsilon,
    int activation) {
    extern __shared__ float shared[];
    float *query_shared = shared;                       // [k_head]
    float *key_shared = query_shared + k_head;          // [k_head]
    float *core_shared = key_shared + k_head;           // [v_head]
    float *scratch = core_shared + v_head;

    const int head = blockIdx.x;
    const int group = (int)gridDim.x / num_k_heads;
    const int key_head = head / group;
    const long state_base = (long)head * k_head * v_head;
    const long source = (long)key_head * k_head;

    if (threadIdx.x < k_head) {
        query_shared[threadIdx.x] = query[source + threadIdx.x];
        key_shared[threadIdx.x] = key[source + threadIdx.x];
    }

    const int column = threadIdx.x;
    const bool live = column < v_head;
    float state_reg[head_dim_max];
    #pragma unroll
    for (int dim = 0; dim < head_dim_max; ++dim) {
        state_reg[dim] = 0.0f;
        if (live && dim < k_head) {
            state_reg[dim] = state[state_base + (long)dim * v_head + column];
        }
    }
    __syncthreads();

    if (live) {
        const float step_decay = expf(decay[head]);
        const float learning_rate = beta[head];

        float memory = 0.0f;
        float decayed_output = 0.0f;
        float key_query = 0.0f;
        #pragma unroll
        for (int dim = 0; dim < head_dim_max; ++dim) {
            if (dim < k_head) {
                const float decayed = state_reg[dim] * step_decay;
                state_reg[dim] = decayed;
                memory += decayed * key_shared[dim];
                decayed_output += decayed * query_shared[dim];
                key_query += key_shared[dim] * query_shared[dim];
            }
        }
        const float expected = value[(long)head * v_head + column];
        const float delta = (expected - memory) * learning_rate;

        #pragma unroll
        for (int dim = 0; dim < head_dim_max; ++dim) {
            if (dim < k_head) {
                state_reg[dim] += key_shared[dim] * delta;
            }
        }
        core_shared[column] = decayed_output + delta * key_query;
        #pragma unroll
        for (int dim = 0; dim < head_dim_max; ++dim) {
            if (dim < k_head) {
                state[state_base + (long)dim * v_head + column] = state_reg[dim];
            }
        }
    }
    __syncthreads();

    gdn_gate_norm_row(
        core_shared,
        gate + (long)head * v_head,
        norm_weight,
        out + (long)head * v_head,
        v_head,
        epsilon,
        activation,
        scratch,
        static_cast<int>(threadIdx.x),
        static_cast<int>(blockDim.x));
}

// The **row-batched** form of `gdn_decode_reg_state`: `tokens` activation rows
// of one layer in one launch, `blockIdx.x` still the value head.
//
// The recurrence is sequential in the row - row `r`'s state is row `r - 1`'s
// output - so the rows cannot be blocks of one grid. They are a loop **inside**
// the head's block, which is also why the form is cheaper than the launches it
// replaces: the head's `k_head x v_head` state is loaded into the column
// thread's registers once and written back once, where one launch a row moved
// it through global memory twice.
//
// Bit-identity to `tokens` launches of `gdn_decode_reg_state` is by
// construction: an fp32 store and load is exact, so the register array holds
// the words the next launch would have read back, and each row runs the same
// arithmetic in the same order. `gdn.zig`'s `the row-batched decode is
// bit-identical to one launch a row` compares both state tiles and both output
// rows byte for byte.
//
// Geometry and shared memory are `gdn_decode_reg_state`'s own: one block a
// value head, `head_dim_max` threads (one per value column), shared for the
// query and key rows, the output row and the reduction scratch. Row layouts:
// `query`/`key` are `num_k_heads * k_head` wide, `value`/`gate`/`out` are
// `gridDim.x * v_head` wide and `beta`/`decay` are `gridDim.x` wide.
//
// **The restore-point capture skips the last row.** `row_states`, when it is
// not null, is the verify's per-row edit log: row `r`'s slot holds the state
// the recurrence holds **after** row `r`, which is the state a rejected round
// rewinds to (`model/snapshot.zig`'s `RowPoints`). A round restores to the row
// the last standing draft ended on and only when a draft failed, so the row it
// can never ask for is the last one - whose state is the live state this same
// kernel writes below. Storing it would be one full `k_head x v_head` f32 tile
// per head per layer of traffic nothing reads (`gdn.zig`'s `the row-batched
// decode captures the restore points and not the last row` pins the contract).
extern "C" __global__ void __launch_bounds__(head_dim_max)
gdn_decode_reg_state_rows(
    const float *__restrict__ query,
    const float *__restrict__ key,
    const float *__restrict__ value,
    const float *__restrict__ beta,
    const float *__restrict__ decay,
    float *__restrict__ state,
    const __nv_bfloat16 *__restrict__ gate,
    const float *__restrict__ norm_weight,
    __nv_bfloat16 *__restrict__ out,
    int num_k_heads,
    int k_head,
    int v_head,
    int tokens,
    float epsilon,
    int activation,
    float *__restrict__ row_states,
    long long row_stride) {
    extern __shared__ float shared[];
    float *query_shared = shared;                       // [k_head]
    float *key_shared = query_shared + k_head;          // [k_head]
    float *core_shared = key_shared + k_head;           // [v_head]
    float *scratch = core_shared + v_head;

    const int head = blockIdx.x;
    const int heads = static_cast<int>(gridDim.x);
    const int group = heads / num_k_heads;
    const int key_head = head / group;
    const long state_base = (long)head * k_head * v_head;
    const long source = (long)key_head * k_head;
    const long key_row = (long)num_k_heads * k_head;
    const long value_row = (long)heads * v_head;

    const int column = threadIdx.x;
    const bool live = column < v_head;
    float state_reg[head_dim_max];
    #pragma unroll
    for (int dim = 0; dim < head_dim_max; ++dim) {
        state_reg[dim] = 0.0f;
        if (live && dim < k_head) {
            state_reg[dim] = state[state_base + (long)dim * v_head + column];
        }
    }

    for (int token = 0; token < tokens; ++token) {
        if (threadIdx.x < k_head) {
            query_shared[threadIdx.x] =
                query[(long)token * key_row + source + threadIdx.x];
            key_shared[threadIdx.x] =
                key[(long)token * key_row + source + threadIdx.x];
        }
        __syncthreads();

        if (live) {
            const float step_decay = expf(decay[(long)token * heads + head]);
            const float learning_rate = beta[(long)token * heads + head];

            float memory = 0.0f;
            float decayed_output = 0.0f;
            float key_query = 0.0f;
            #pragma unroll
            for (int dim = 0; dim < head_dim_max; ++dim) {
                if (dim < k_head) {
                    const float decayed = state_reg[dim] * step_decay;
                    state_reg[dim] = decayed;
                    memory += decayed * key_shared[dim];
                    decayed_output += decayed * query_shared[dim];
                    key_query += key_shared[dim] * query_shared[dim];
                }
            }
            const float expected =
                value[(long)token * value_row + (long)head * v_head + column];
            const float delta = (expected - memory) * learning_rate;
            // One predicate for the whole dim loop: every row but the last
            // keeps its restore point (the header's contract).
            const bool capture = row_states != nullptr && token + 1 < tokens;

            #pragma unroll
            for (int dim = 0; dim < head_dim_max; ++dim) {
                if (dim < k_head) {
                    state_reg[dim] += key_shared[dim] * delta;
                    // The verify's per-row restore point: the state after this
                    // row, in the row's own shadow slot (`row_states` null on
                    // every other forward). Folded into the update's own loop,
                    // so a capture costs one store per register.
                    if (capture) {
                        row_states[(long long)token * row_stride + state_base +
                                   (long long)dim * v_head + column] =
                            state_reg[dim];
                    }
                }
            }
            core_shared[column] = decayed_output + delta * key_query;
        }
        __syncthreads();

        gdn_gate_norm_row(
            core_shared,
            gate + (long)token * value_row + (long)head * v_head,
            norm_weight,
            out + (long)token * value_row + (long)head * v_head,
            v_head,
            epsilon,
            activation,
            scratch,
            static_cast<int>(threadIdx.x),
            static_cast<int>(blockDim.x));
        // The next row reloads the query and key rows and rewrites the output
        // row this one's norm is still reading.
        __syncthreads();
    }

    // The final state store walks a pointer rather than repeating the load
    // loop's flat index: ptxas CSEs that index with the load's and hoists all
    // 128 64-bit addresses across the token loop, spilling them to local
    // memory (660 B a thread, ~8 MB a launch). One pointer advanced by
    // `v_head` writes the same words at the same addresses in the same order.
    float *state_dst = state + state_base + column;
    #pragma unroll
    for (int dim = 0; dim < head_dim_max; ++dim) {
        if (dim < k_head) {
            if (live) {
                state_dst[0] = state_reg[dim];
            }
            state_dst += v_head;
        }
    }
}

// Chunked gated delta rule: the UT-transform form of the same recurrence.
//
// One block walks the sequence in chunks of 64 for **one value head and one
// pair of its value-column groups**, keeping that block's slice of the 128x128
// fp32 recurrent state in shared memory. Per chunk, exactly as the reference
// does:
//
//   1. cumulative decay inside the chunk, `cum[i] = sum_{m<=i} g[m]`;
//   2. the inter-chunk read `out[i] = q[i] * exp(cum[i]) . S_prev`, before the
//      state moves;
//   3. for each row j of the chunk, the 64 dot products that row needs: the
//      strictly-lower part of `ut_system[j][m] = beta_j (k_j . k_m) exp(cum_j -
//      cum_m)` and the column of the intra-chunk attention
//      `intra[i][j] = (q_i . k_j) exp(cum_i - cum_j)`, both taken from the same
//      `k_j` so every `(i, j)` pair is dotted exactly once;
//   4. the unit-lower-triangular system solved by forward substitution. This is
//      the only inherently sequential part of the chunk, and it is solved for
//      the *reduced* right-hand side
//
//          v_new = solve(ut, v * beta - (k * beta * exp(cum)) . S_prev)
//
//      rather than the reference's two systems. `solve(ut, .)` is linear and
//      `ut . k_cumdecay = k * beta * exp(cum)` by construction, so
//      `k_cumdecay . S_prev = solve(ut, (k * beta * exp(cum)) . S_prev)` and the
//      two forms are the same number. One solve replaces two, and the 128-wide
//      key-side right-hand side - which is what the second system cost - never
//      has to be stored. The *rounding* differs, because one contraction moves
//      ahead of the solve; `gdn.zig` bounds that difference against the fp32
//      oracle;
//   5. the intra-chunk output `out[i] += intra[i][j] v_new[j]` for `i >= j`, and
//      `S = S * exp(cum[63]) + k_decayed^T v_new` with
//      `k_decayed[j] = k_j exp(cum[63] - cum[j])`.
//
// # Why the launch is shaped this way (I-148)
//
// The kernel this replaces held a whole 128-wide value head per block: 48
// blocks on 36 SMs, 256 threads, and 99.8 KiB of dynamic shared memory (64 KiB
// of state plus 32 KiB of chunk output), i.e. one block per SM at 12.5 % thread
// occupancy. Measured at the production shape it ran 94.00 ms a launch at
// 291 GFLOP/s - 1.2 % of this box's 23.7 TFLOP/s f32 FFMA peak - and `ptxas`
// said why: 87 registers **and a 512-byte stack frame per thread**, from
// `float substitution_rhs[64]` and `float new_value[64]`. Those arrays are
// indexed by the substitution row, so every element lived in local memory and
// every access was an uncoalesced local-memory load: O(chunk^2) of them per
// chunk per thread. The whole launch's input is 33 MB; the spill traffic was
// two orders of magnitude more.
//
// So: the value columns are split across blocks (`prefill_v_cols_max` per
// block, two blocks per head at the production shape), the substitution history
// lives in shared memory, the chunk's keys are staged in shared so 64 `k_j`
// dot products are not re-read from L2, and the chunk's output is held in
// registers instead of a 32 KiB shared tile. Every reduction is four lanes wide
// (`prefill_lanes`); the reference's own order is kept where it is free and the
// four-lane partial sums are the difference the oracle bounds.
//
// Padding: rows past `tokens` inside the final chunk behave as the reference's
// padding - zero query, key, value and beta, and zero decay - so they leave the
// state untouched and their output is discarded. A padding row is written into
// the staged key tile as zeros and is never read from `query` or `value`.
extern "C" __global__ void gdn_prefill(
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

    // Value columns this block owns, and where they start inside the head.
    const int splits = (v_head + prefill_v_cols_max - 1) / prefill_v_cols_max;
    const int head = (int)blockIdx.x / splits;
    const int split = (int)blockIdx.x - head * splits;
    const int column_base = split * prefill_v_cols_max;
    const int v_cols = min(prefill_v_cols_max, v_head - column_base);

    // Shared rows are padded so the four lanes of one column reach four banks:
    // a 64-float stride is 0 mod 32 and would put all four on one.
    const int state_stride = v_cols + 1;
    const int key_stride = k_head + prefill_key_pad;
    const int vnew_stride = v_cols + 1;

    float *state_shared = shared;                                 // [k_head][v_cols]
    float *key_shared = state_shared + k_head * state_stride;     // [chunk][k_head]
    float *vnew_shared = key_shared + gdn_chunk * key_stride;     // [chunk][v_cols]
    // `row_out` holds this chunk's inter-chunk read first and the intra-chunk dot
    // matrix after, so its row is as wide as the wider of the two: the matrix is
    // `chunk x chunk` (every dot index is a thread of the block, not only the
    // valid value columns, because the UT system spans the whole chunk while a
    // block owns `v_cols` of the value columns). At the production shape both are
    // 64 and the buffer is the size it always was.
    const int ut_stride = max(v_cols, gdn_chunk);
    float *row_out = vnew_shared + gdn_chunk * vnew_stride;       // [chunk][ut_stride]
    float *cum_shared = row_out + gdn_chunk * ut_stride;          // [chunk]
    float *beta_shared = cum_shared + gdn_chunk;                  // [chunk]

    const int group = num_v_heads / num_k_heads;
    const int key_head = head / group;
    const long state_base = (long)head * k_head * v_head + column_base;

    // One thread per (value column, lane). The four lanes of a column are
    // `threadIdx.x`'s low two bits, so they sit in one warp and a butterfly
    // shuffle reduces them without a block barrier.
    const int column = (int)threadIdx.x / prefill_lanes;
    const int lane = (int)threadIdx.x % prefill_lanes;
    const int dot = column;
    const int part = lane;
    const bool column_valid = column < v_cols;
    // Threads past the last value column still take part in every warp-wide
    // reduction - a `__shfl_xor_sync` under a divergent branch is undefined - so
    // they read the last real column and their results are simply never stored.
    const int safe_column = column_valid ? column : v_cols - 1;

    for (int index = (int)threadIdx.x; index < k_head * v_cols; index += prefill_threads) {
        const int dim = index / v_cols;
        const int col = index - dim * v_cols;
        state_shared[dim * state_stride + col] = state[state_base + (long)dim * v_head + col];
    }
    __syncthreads();

    const int chunks = (tokens + gdn_chunk - 1) / gdn_chunk;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int start = chunk * gdn_chunk;

        // The chunk's two per-row vectors. The 64 reads are one row a thread and
        // the accumulation below is the same one thread it always was: thread 0
        // walking `cum` in ascending order is the reference's order, and doing
        // the reads this way only moves *when* they are issued.
        //
        // One thread reading them serially was 6.78 ms of a 49.3 ms launch at the
        // production shape (13.8 %, ablation `no_keys` against `gdn_prefill` in
        // `tools/bench/gdn_prefill_shape.cu`): `decay` and `beta` are 192 B apart
        // across tokens, so every row is its own sector and the next row's read
        // could not be issued until the previous one had been consumed - while the
        // other 511 threads waited for it at the barrier below. The parallel form
        // moves 4.88 ms of that 49.3 (9.9 %) with the outputs byte-identical.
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
        // Stage the chunk's keys, one token a row, zeros past the sequence: the
        // 64 dot products of a row each read `k_j[d]` for a different `j`, which
        // is 64 sectors of L2 apiece if they are not served from here.
        for (int index = (int)threadIdx.x; index < gdn_chunk * k_head; index += prefill_threads) {
            const int row = index / k_head;
            const int dim = index - row * k_head;
            const int token = start + row;
            float staged = 0.0f;
            if (token < tokens) {
                staged = key[((long)token * num_k_heads + key_head) * k_head + dim];
            }
            key_shared[row * key_stride + dim] = staged;
        }
        __syncthreads();

        const float chunk_decay = expf(cum_shared[gdn_chunk - 1]);

        // The inter-chunk read and the reduced right-hand side of the solve,
        // both `64 x v_cols <- K = k_head` contractions on the tensor pipe:
        //   row_out[i] = q[i] * exp(cum[i]) . S_prev
        //   vnew[i]    = v[i] * beta[i] - (k[i] * beta[i] * exp(cum[i])) . S_prev
        //
        // Sixteen warps in four quarters - (which product) x (which half of the
        // value columns) - each owning a 16-row band and four `m16n8k16` tiles.
        // Both operands are split into `hi` and `lo` as their fragments are
        // built (the A side out of `query` or the staged key tile, the B side
        // straight out of the f32 state in shared), so the split needs no
        // staging buffer. Three passes accumulate `hi.hi + hi.lo + lo.hi`; the
        // dropped `lo.lo` is 2^-18 of the product, which `frag.cu`'s gate puts
        // at 4.1e-06 relative on a 16x8x16 probe.
        {
            const int warp = (int)threadIdx.x / 32;
            const int lane32 = (int)threadIdx.x % 32;
            const int product = warp >> 3;                 // 0: q . S, 1: k beta e^cum . S
            const int half = (warp >> 2) & 1;              // which 32 value columns
            const int band = warp & 3;                     // which 16-row band
            const int group = lane32 >> 2;
            const int quad = (lane32 & 3) * 2;
            const int row_low = band * mma_m + group;
            const int row_high = row_low + 8;
            const int col_first = half * prefill_mma_cols;
            const int token_low = start + row_low;
            const int token_high = start + row_high;

            // A zero scale is how a padding row contributes nothing; the read it
            // accompanies is clamped to the last real row so nothing is addressed
            // past the tensor.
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
            const float *a_low = (product == 0)
                ? query + ((long)read_low * num_k_heads + key_head) * k_head
                : key_shared + row_low * key_stride;
            const float *a_high = (product == 0)
                ? query + ((long)read_high * num_k_heads + key_head) * k_head
                : key_shared + row_high * key_stride;

            float acc[prefill_mma_cols / mma_n][4];
            #pragma unroll
            for (int n = 0; n < prefill_mma_cols / mma_n; ++n) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    acc[n][v] = 0.0f;
                }
            }

            for (int k = 0; k < k_head; k += mma_k) {
                // The row scale is applied to the accumulator in the epilogue:
                // `scale * (a . S)` is the same number as `(scale * a) . S`, and
                // hoisting it out of the k loop takes eight multiplies a step.
                uint32_t a_hi[4];
                uint32_t a_lo[4];
                gdn_split_pair(a_low[k + quad], a_low[k + quad + 1], &a_hi[0], &a_lo[0]);
                gdn_split_pair(a_high[k + quad], a_high[k + quad + 1], &a_hi[1], &a_lo[1]);
                gdn_split_pair(a_low[k + quad + 8], a_low[k + quad + 9], &a_hi[2], &a_lo[2]);
                gdn_split_pair(a_high[k + quad + 8], a_high[k + quad + 9], &a_hi[3], &a_lo[3]);
                #pragma unroll
                for (int n = 0; n < prefill_mma_cols / mma_n; ++n) {
                    const int col = col_first + n * mma_n + group;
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
            for (int n = 0; n < prefill_mma_cols / mma_n; ++n) {
                const int col = col_first + n * mma_n + quad;
                if (col < v_cols) {
                    if (product == 0) {
                        row_out[row_low * ut_stride + col] = acc[n][0] * scale_low;
                        row_out[row_low * ut_stride + col + 1] = acc[n][1] * scale_low;
                        row_out[row_high * ut_stride + col] = acc[n][2] * scale_high;
                        row_out[row_high * ut_stride + col + 1] = acc[n][3] * scale_high;
                    } else {
                        // v_new's right-hand side: `v * beta` minus the state's
                        // prediction, the asymmetry the reference's delta rule is.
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
        // row loop. Accumulating it in shared instead is a read-modify-write per
        // element: 512 shared round trips a thread a chunk, which measured at
        // 5.48 ms of a 24.3 ms launch - 23 % of the kernel for 6 % of its MACs.
        float row_acc[prefill_register_rows];
        #pragma unroll
        for (int slot = 0; slot < prefill_register_rows; ++slot) {
            const int ahead = lane + prefill_lanes * slot;
            row_acc[slot] = column_valid ? row_out[ahead * ut_stride + column] : 0.0f;
        }
        __syncthreads();

        // The whole intra-chunk dot matrix, into `row_out`'s buffer, which the
        // register load above is what frees. `row_out[row][dot]` is the strictly
        // lower UT entry when `dot < row` and the intra-chunk attention weight
        // otherwise, each scaled by the decays the reference scales it by.
        //
        // It is the same 64 x 64 products the per-row form computed one row at a
        // time, in the same order - `lane` sums the dims `lane, lane + 8, ...` in
        // ascending order and `gdn_sum_lanes` reduces the eight lanes of a column -
        // so every entry is the same f32 sum. What changes is *when*: all of it
        // before the substitution, so the substitution needs no block barrier per
        // row, and each thread holds the dot's second operand (a `query` row, from
        // L2) in a register for all 64 rows instead of re-reading it per row.
        {
            float dots[gdn_chunk];
            #pragma unroll
            for (int row = 0; row < gdn_chunk; ++row) {
                dots[row] = 0.0f;
            }
            const bool live_dot = start + dot < tokens;
            for (int step = 0; step < prefill_register_dims; ++step) {
                const int dim = lane + prefill_lanes * step;
                // `prefill_register_dims` is sized for the widest head; a shorter
                // `k_head` stops where the per-row form's loop stopped, so the two
                // read exactly the same elements.
                if (dim >= k_head) {
                    continue;
                }
                const float second_key = key_shared[dot * key_stride + dim];
                const float second_query = live_dot
                    ? query[((long)(start + dot) * num_k_heads + key_head) * k_head + dim]
                    : 0.0f;
                #pragma unroll
                for (int row = 0; row < gdn_chunk; ++row) {
                    const float against = key_shared[row * key_stride + dim];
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
            const int token = start + row;
            // Forward substitution, one column per `prefill_lanes` lanes: every
            // `inner` row is already final, the lanes of a column sit in one warp,
            // and the UT row is in shared, so advancing a row costs a warp sync
            // and not a block one.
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
                for (int slot = 0; slot < prefill_register_rows; ++slot) {
                    const int ahead = lane + prefill_lanes * slot;
                    if (ahead >= row) {
                        row_acc[slot] += row_out[row * ut_stride + ahead] * fresh;
                    }
                }
            }
        }

        #pragma unroll
        for (int slot = 0; slot < prefill_register_rows; ++slot) {
            const int row = lane + prefill_lanes * slot;
            const int token = start + row;
            if (token < tokens && column_valid) {
                out[((long)token * num_v_heads + head) * v_head + column_base + column] =
                    __float2bfloat16_rn(row_acc[slot]);
            }
        }

        // `S = S * chunk_decay + k_decayed^T v_new`, one column per four lanes and
        // `chunk / lanes` key dimensions each, held in registers across the rows.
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
                            total[slot] += key_shared[row * key_stride + dim] * decayed;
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

    for (int index = (int)threadIdx.x; index < k_head * v_cols; index += prefill_threads) {
        const int dim = index / v_cols;
        const int col = index - dim * v_cols;
        state[state_base + (long)dim * v_head + col] = state_shared[dim * state_stride + col];
    }
}

// ---------------------------------------------------------------------------
// The tensor-pipe form of the same chunked rule.
//
// Measured phase shares of the shipped 44.61 ms launch (the ablation at
// `compute-gap.md:737`, one 16,384-token launch at the production shape):
// state update **17.40 ms** (39.0 %), intra-chunk dot matrix **10.82 ms**
// (24.3 %), substitution + intra output 7.68, cum/beta + staged key tile 6.78,
// stage D (already on the tensor pipe) 5.56, remainder 1.04. The two phases
// converted here are 63.3 % of the launch, and both are contractions the FFMA
// form does with 64 redundant reads of the chunk's key tile - one per value
// column, per row - which is why the kernel sits at 6.1 % of the FFMA pipe and
// 4.2x above its own shared-memory floor rather than at either roofline.
//
// Nothing else moves: chunk 64, the substitution, the intra-chunk output, the
// shared-memory layout and the launch geometry are the shipped ones, so the two
// conversions are separable arms - `gdn_prefill_mma_state` converts the state
// update only, `gdn_prefill_mma` converts the dot matrix as well.
//
// Both are *arithmetic* changes (an `m16n8k16` accumulation over K in steps of
// 16, in place of a per-lane ascending sum and an eight-lane butterfly), so
// their gate is KLD and not byte identity. The operand split is the shipped
// `gdn_split_pair` hi/lo with three passes that stage D already uses, which
// drops only `lo.lo` (2^-18 of the product; `frag.cu`'s gate puts that at
// 4.1e-06 relative on a 16x8x16 probe).
//
// The one structural saving besides the arithmetic unit: `gdn_prefill` recomputes
// the state update's per-row decay `e^(cum[63] - cum[row])` in every thread -
// 512 times a row, 32,768 `expf` a block-chunk, more than the rest of the kernel
// together. It is written once, into the staged key tile's unused bank pad (the
// stage only ever writes `dim < k_head`, and the tile's own barrier publishes
// it), so the table costs no shared memory and no barrier. `expf` is called on
// the same argument either way, so this part alone would be byte-identical.

namespace {

// The per-row decay table lives at column `k_head` of a staged key row, i.e. the
// first of the `prefill_key_pad` floats the staging loop never writes (it stops
// at `dim == k_head`).
static_assert(prefill_key_pad >= 1, "the per-row decay table lives in the tile's pad");

}  // namespace

// The intra-chunk weight `A[ahead][row]`, i.e. `row_out[row][ahead]` below the
// diagonal and zero above it - the same select the shipped epilogue makes, moved
// to the operand of the blocked solve's tensor-pipe output.
__device__ __forceinline__ float gdn_blocked_weight(const float *row_out, int ut_stride,
                                                    int ahead, int row) {
    return (row <= ahead) ? row_out[row * ut_stride + ahead] : 0.0f;
}

// `kTensorDot` selects the dot matrix's form; the state update is always the
// tensor-pipe one. Both instantiations are the same body, so an arm that moves
// one and an arm that moves both differ in one `if constexpr`.
//
// `kBlockedSolve` moves the forward substitution and the intra-chunk output to
// the tensor pipe as well: the substitution in four 16-row blocks (only the
// diagonal 16x16 stays serial) and the intra-chunk output as one m16n8k16
// contraction against the solved `v`. It reassociates both, so it is a KLD arm.
//
// `kColumnSolve` changes only the diagonal 16x16 solve: one thread per value
// column holds the block's 16 solved rows in registers, so the per-row chain is
// a broadcast read of the staged UT row and a multiply-subtract against earlier
// solved registers - no 8-lane shuffle reduction, no per-row shared round trip
// and no `__syncwarp`. The per-thread sum runs in ascending inner order instead
// of the lanes' tree, another reassociation, so it is its own arm
// (`gdn_prefill_mma_blocked_col`) and a KLD gate of its own.
template <bool kTensorDot, bool kBlockedSolve, bool kColumnSolve = false>
__device__ __forceinline__ void gdn_prefill_mma_body(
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

    const int splits = (v_head + prefill_v_cols_max - 1) / prefill_v_cols_max;
    const int head = (int)blockIdx.x / splits;
    const int split = (int)blockIdx.x - head * splits;
    const int column_base = split * prefill_v_cols_max;
    const int v_cols = min(prefill_v_cols_max, v_head - column_base);

    const int state_stride = v_cols + 1;
    const int key_stride = k_head + prefill_key_pad;
    const int vnew_stride = v_cols + 1;

    float *state_shared = shared;
    float *key_shared = state_shared + k_head * state_stride;
    float *vnew_shared = key_shared + gdn_chunk * key_stride;
    const int ut_stride = max(v_cols, gdn_chunk);
    float *row_out = vnew_shared + gdn_chunk * vnew_stride;
    float *cum_shared = row_out + gdn_chunk * ut_stride;
    float *beta_shared = cum_shared + gdn_chunk;

    const int group_heads = num_v_heads / num_k_heads;
    const int key_head = head / group_heads;
    const long state_base = (long)head * k_head * v_head + column_base;

    const int column = (int)threadIdx.x / prefill_lanes;
    const int lane = (int)threadIdx.x % prefill_lanes;
    const int dot = column;
    const int part = lane;
    const bool column_valid = column < v_cols;
    const int safe_column = column_valid ? column : v_cols - 1;

    for (int index = (int)threadIdx.x; index < k_head * v_cols; index += prefill_threads) {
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

        // The per-row decay of the state update, once a chunk instead of once a
        // thread a row. Same `expf` on the same argument as the shipped kernel
        // computes in every thread; the barrier after the key staging publishes
        // it before either converted phase reads it.
        if ((int)threadIdx.x < gdn_chunk) {
            key_shared[threadIdx.x * key_stride + k_head] =
                expf(cum_shared[gdn_chunk - 1] - cum_shared[threadIdx.x]);
        }

        for (int index = (int)threadIdx.x; index < gdn_chunk * k_head; index += prefill_threads) {
            const int row = index / k_head;
            const int dim = index - row * k_head;
            const int token = start + row;
            float staged = 0.0f;
            if (token < tokens) {
                staged = key[((long)token * num_k_heads + key_head) * k_head + dim];
            }
            key_shared[row * key_stride + dim] = staged;
        }
        __syncthreads();

        // Stage D, unchanged from the shipped kernel.
        {
            const int warp = (int)threadIdx.x / 32;
            const int lane32 = (int)threadIdx.x % 32;
            const int product = warp >> 3;
            const int half = (warp >> 2) & 1;
            const int band = warp & 3;
            const int group = lane32 >> 2;
            const int quad = (lane32 & 3) * 2;
            const int row_low = band * mma_m + group;
            const int row_high = row_low + 8;
            const int col_first = half * prefill_mma_cols;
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
            const float *a_low = (product == 0)
                ? query + ((long)read_low * num_k_heads + key_head) * k_head
                : key_shared + row_low * key_stride;
            const float *a_high = (product == 0)
                ? query + ((long)read_high * num_k_heads + key_head) * k_head
                : key_shared + row_high * key_stride;

            float acc[prefill_mma_cols / mma_n][4];
            #pragma unroll
            for (int n = 0; n < prefill_mma_cols / mma_n; ++n) {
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
                for (int n = 0; n < prefill_mma_cols / mma_n; ++n) {
                    const int col = col_first + n * mma_n + group;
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
            for (int n = 0; n < prefill_mma_cols / mma_n; ++n) {
                const int col = col_first + n * mma_n + quad;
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

        float row_acc[prefill_register_rows];
        #pragma unroll
        for (int slot = 0; slot < prefill_register_rows; ++slot) {
            const int ahead = lane + prefill_lanes * slot;
            row_acc[slot] = column_valid ? row_out[ahead * ut_stride + column] : 0.0f;
        }
        __syncthreads();

        // The intra-chunk dot matrix. `row_out[row][dot]` holds the strictly
        // lower UT entry when `dot < row` and the intra-chunk attention weight
        // otherwise, each scaled by the same decays the shipped epilogue uses;
        // what changes is the product that produces it.
        //
        // The shipped form sums the two triangles in one pass with a per-element
        // select between a key row and a query row as the second operand. An
        // `m16n8k16` tile cannot select, so the two products are accumulated
        // separately - `key . key` into one accumulator and `query . key` into
        // the other, over the same B fragments - and the same select is applied
        // in the epilogue. That is 2x the MAC of the shipped pass over the same
        // 64 x 64 output; skipping the eight fully one-sided 16x16 tiles would
        // give 20 of 32 back and is left out so the price is not flattered.
        if constexpr (kTensorDot) {
            const int warp = (int)threadIdx.x / 32;
            const int lane32 = (int)threadIdx.x % 32;
            const int m_tile = warp >> 2;                 // which 16 `dot` rows
            const int n_half = warp & 3;                  // which 16 `row` columns
            const int group = lane32 >> 2;
            const int quad = (lane32 & 3) * 2;
            const int dot_low = m_tile * mma_m + group;
            const int dot_high = dot_low + 8;
            const int row_first = n_half * 2 * mma_n;
            const int token_dot_low = start + dot_low;
            const int token_dot_high = start + dot_high;
            const bool live_low = token_dot_low < tokens;
            const bool live_high = token_dot_high < tokens;
            const long query_low = ((long)min(token_dot_low, tokens - 1) * num_k_heads + key_head) *
                k_head;
            const long query_high = ((long)min(token_dot_high, tokens - 1) * num_k_heads + key_head) *
                k_head;

            float key_acc[2][4];   // key . key   at (dot, row)
            float qry_acc[2][4];   // query . key at (dot, row)
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    key_acc[n][v] = 0.0f;
                    qry_acc[n][v] = 0.0f;
                }
            }

            for (int k = 0; k < k_head; k += mma_k) {
                uint32_t key_hi[4];
                uint32_t key_lo[4];
                uint32_t qry_hi[4];
                uint32_t qry_lo[4];
                gdn_split_pair(key_shared[dot_low * key_stride + k + quad],
                               key_shared[dot_low * key_stride + k + quad + 1],
                               &key_hi[0], &key_lo[0]);
                gdn_split_pair(key_shared[dot_high * key_stride + k + quad],
                               key_shared[dot_high * key_stride + k + quad + 1],
                               &key_hi[1], &key_lo[1]);
                gdn_split_pair(key_shared[dot_low * key_stride + k + quad + 8],
                               key_shared[dot_low * key_stride + k + quad + 9],
                               &key_hi[2], &key_lo[2]);
                gdn_split_pair(key_shared[dot_high * key_stride + k + quad + 8],
                               key_shared[dot_high * key_stride + k + quad + 9],
                               &key_hi[3], &key_lo[3]);

                // A padding row past the sequence contributes nothing: a zero
                // operand is what the shipped `live_dot` mask does.
                const float q_low0 = live_low ? query[query_low + k + quad] : 0.0f;
                const float q_low1 = live_low ? query[query_low + k + quad + 1] : 0.0f;
                const float q_high0 = live_high ? query[query_high + k + quad] : 0.0f;
                const float q_high1 = live_high ? query[query_high + k + quad + 1] : 0.0f;
                const float q_low8 = live_low ? query[query_low + k + quad + 8] : 0.0f;
                const float q_low9 = live_low ? query[query_low + k + quad + 9] : 0.0f;
                const float q_high8 = live_high ? query[query_high + k + quad + 8] : 0.0f;
                const float q_high9 = live_high ? query[query_high + k + quad + 9] : 0.0f;
                gdn_split_pair(q_low0, q_low1, &qry_hi[0], &qry_lo[0]);
                gdn_split_pair(q_high0, q_high1, &qry_hi[1], &qry_lo[1]);
                gdn_split_pair(q_low8, q_low9, &qry_hi[2], &qry_lo[2]);
                gdn_split_pair(q_high8, q_high9, &qry_hi[3], &qry_lo[3]);

                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const int row = row_first + n * mma_n + group;
                    uint32_t b_hi0, b_lo0, b_hi1, b_lo1;
                    gdn_split_pair(key_shared[row * key_stride + k + quad],
                                   key_shared[row * key_stride + k + quad + 1],
                                   &b_hi0, &b_lo0);
                    gdn_split_pair(key_shared[row * key_stride + k + quad + 8],
                                   key_shared[row * key_stride + k + quad + 9],
                                   &b_hi1, &b_lo1);
                    gdn_mma(key_acc[n], key_hi, b_hi0, b_hi1);
                    gdn_mma(key_acc[n], key_hi, b_lo0, b_lo1);
                    gdn_mma(key_acc[n], key_lo, b_hi0, b_hi1);
                    gdn_mma(qry_acc[n], qry_hi, b_hi0, b_hi1);
                    gdn_mma(qry_acc[n], qry_hi, b_lo0, b_lo1);
                    gdn_mma(qry_acc[n], qry_lo, b_hi0, b_hi1);
                }
            }

            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int row = row_first + n * mma_n + quad;
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const int row_of = row + (v & 1);
                    const int dot_of = dot_low + ((v >= 2) ? 8 : 0);
                    row_out[row_of * ut_stride + dot_of] = (dot_of < row_of)
                        ? beta_shared[row_of] * key_acc[n][v] *
                              expf(cum_shared[row_of] - cum_shared[dot_of])
                        : qry_acc[n][v] *
                              expf(cum_shared[dot_of] - cum_shared[row_of]);
                }
            }
        } else {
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
                const float second_key = key_shared[dot * key_stride + dim];
                const float second_query = live_dot
                    ? query[((long)(start + dot) * num_k_heads + key_head) * k_head + dim]
                    : 0.0f;
                #pragma unroll
                for (int row = 0; row < gdn_chunk; ++row) {
                    const float against = key_shared[row * key_stride + dim];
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

        if constexpr (!kBlockedSolve) {
            for (int row = 0; row < gdn_chunk; ++row) {
                const int token = start + row;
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
                    for (int slot = 0; slot < prefill_register_rows; ++slot) {
                        const int ahead = lane + prefill_lanes * slot;
                        if (ahead >= row) {
                            row_acc[slot] += row_out[row * ut_stride + ahead] * fresh;
                        }
                    }
                }
            }
        } else {
            // The substitution in four blocks of `mma_m` = 16 rows. Only the
            // diagonal block is serial; the off-block product
            // `U[row_base..][0..row_base) . v[0..row_base)` is an m16n8k16
            // contraction, so the serial part of a row is at most 15 earlier rows
            // instead of up to 63.
            const int block_warp = (int)threadIdx.x / 32;
            const int block_lane = (int)threadIdx.x % 32;
            const int block_group = block_lane >> 2;
            const int block_quad = (block_lane & 3) * 2;
            const int block_warps = v_cols / mma_n;

            for (int block = 0; block < gdn_chunk / mma_m; ++block) {
                const int row_base = block * mma_m;

                if (block > 0 && block_warp < block_warps) {
                    // Eight warps as the block's eight 8-column n-tiles; k runs over
                    // the `row_base` earlier rows in steps of 16.
                    const int col_base = block_warp * mma_n;
                    float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    const int a_low = row_base + block_group;
                    const int a_high = a_low + 8;
                    for (int k = 0; k < row_base; k += mma_k) {
                        uint32_t a_hi[4];
                        uint32_t a_lo[4];
                        gdn_split_pair(row_out[a_low * ut_stride + k + block_quad],
                                       row_out[a_low * ut_stride + k + block_quad + 1],
                                       &a_hi[0], &a_lo[0]);
                        gdn_split_pair(row_out[a_high * ut_stride + k + block_quad],
                                       row_out[a_high * ut_stride + k + block_quad + 1],
                                       &a_hi[1], &a_lo[1]);
                        gdn_split_pair(row_out[a_low * ut_stride + k + block_quad + 8],
                                       row_out[a_low * ut_stride + k + block_quad + 9],
                                       &a_hi[2], &a_lo[2]);
                        gdn_split_pair(row_out[a_high * ut_stride + k + block_quad + 8],
                                       row_out[a_high * ut_stride + k + block_quad + 9],
                                       &a_hi[3], &a_lo[3]);
                        const int b_col = min(col_base + block_group, v_cols - 1);
                        uint32_t b_hi0, b_lo0, b_hi1, b_lo1;
                        gdn_split_pair(vnew_shared[(k + block_quad) * vnew_stride + b_col],
                                       vnew_shared[(k + block_quad + 1) * vnew_stride + b_col],
                                       &b_hi0, &b_lo0);
                        gdn_split_pair(vnew_shared[(k + block_quad + 8) * vnew_stride + b_col],
                                       vnew_shared[(k + block_quad + 9) * vnew_stride + b_col],
                                       &b_hi1, &b_lo1);
                        gdn_mma(part, a_hi, b_hi0, b_hi1);
                        gdn_mma(part, a_hi, b_lo0, b_lo1);
                        gdn_mma(part, a_lo, b_hi0, b_hi1);
                    }
                    // The right-hand side the diagonal solve starts from: the
                    // staged `v_new` with this block's earlier-row product removed.
                    const int c0 = col_base + block_quad;
                    if (c0 < v_cols) {
                        vnew_shared[a_low * vnew_stride + c0] -= part[0];
                        vnew_shared[a_low * vnew_stride + c0 + 1] -= part[1];
                        vnew_shared[a_high * vnew_stride + c0] -= part[2];
                        vnew_shared[a_high * vnew_stride + c0 + 1] -= part[3];
                    }
                }
                __syncthreads();

                if constexpr (kColumnSolve) {
                    // One thread per value column owns its chain: the 16 staged
                    // right-hand sides are read once, solved in registers and
                    // written back once. `row_out[row][inner]` is the same address
                    // across the warp (a broadcast read) and the only shared
                    // traffic inside the solve.
                    if ((int)threadIdx.x < v_cols) {
                        const int col = (int)threadIdx.x;
                        float solved[mma_m];
                        #pragma unroll
                        for (int step = 0; step < mma_m; ++step) {
                            solved[step] = vnew_shared[(row_base + step) * vnew_stride + col];
                        }
                        #pragma unroll
                        for (int step = 0; step < mma_m; ++step) {
                            float total = solved[step];
                            #pragma unroll
                            for (int inner = 0; inner < step; ++inner) {
                                total -= row_out[(row_base + step) * ut_stride + row_base + inner] *
                                         solved[inner];
                            }
                            solved[step] = total;
                        }
                        #pragma unroll
                        for (int step = 0; step < mma_m; ++step) {
                            vnew_shared[(row_base + step) * vnew_stride + col] = solved[step];
                        }
                    }
                } else {
                    for (int step = 0; step < mma_m; ++step) {
                        const int row = row_base + step;
                        float total = (lane == 0)
                            ? vnew_shared[row * vnew_stride + safe_column] : 0.0f;
                        for (int inner = row_base + lane; inner < row; inner += prefill_lanes) {
                            total -= row_out[row * ut_stride + inner] *
                                     vnew_shared[inner * vnew_stride + safe_column];
                        }
                        total = gdn_sum_lanes(total);
                        if (lane == 0 && column_valid) {
                            vnew_shared[row * vnew_stride + column] = total;
                        }
                        __syncwarp(0xffffffffu);
                    }
                }
                __syncthreads();
            }

            // The intra-chunk output as one contraction: for every `ahead`,
            // `sum_{row <= ahead} A[ahead][row] * v[row][col]`. Sixteen warps as
            // four 16-row bands and four 16-column groups of two n-tiles; every
            // warp reads the whole solved `v` and the upper triangle of
            // `row_out`, so the result is written back through `row_out` under a
            // barrier and folded into the inter-chunk read this thread holds.
            const int out_band = block_warp >> 2;
            const int out_half = block_warp & 3;
            const int ahead_low = out_band * mma_m + block_group;
            const int ahead_high = ahead_low + 8;
            const int out_col_first = out_half * 2 * mma_n;
            float out_acc[2][4];
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    out_acc[n][v] = 0.0f;
                }
            }
            for (int k = 0; k < gdn_chunk; k += mma_k) {
                const int kq = k + block_quad;
                uint32_t a_hi[4];
                uint32_t a_lo[4];
                gdn_split_pair(gdn_blocked_weight(row_out, ut_stride, ahead_low, kq),
                               gdn_blocked_weight(row_out, ut_stride, ahead_low, kq + 1),
                               &a_hi[0], &a_lo[0]);
                gdn_split_pair(gdn_blocked_weight(row_out, ut_stride, ahead_high, kq),
                               gdn_blocked_weight(row_out, ut_stride, ahead_high, kq + 1),
                               &a_hi[1], &a_lo[1]);
                gdn_split_pair(gdn_blocked_weight(row_out, ut_stride, ahead_low, kq + 8),
                               gdn_blocked_weight(row_out, ut_stride, ahead_low, kq + 9),
                               &a_hi[2], &a_lo[2]);
                gdn_split_pair(gdn_blocked_weight(row_out, ut_stride, ahead_high, kq + 8),
                               gdn_blocked_weight(row_out, ut_stride, ahead_high, kq + 9),
                               &a_hi[3], &a_lo[3]);
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const int col = min(out_col_first + n * mma_n + block_group, v_cols - 1);
                    uint32_t b_hi0, b_lo0, b_hi1, b_lo1;
                    gdn_split_pair(vnew_shared[kq * vnew_stride + col],
                                   vnew_shared[(kq + 1) * vnew_stride + col], &b_hi0, &b_lo0);
                    gdn_split_pair(vnew_shared[(kq + 8) * vnew_stride + col],
                                   vnew_shared[(kq + 9) * vnew_stride + col], &b_hi1, &b_lo1);
                    gdn_mma(out_acc[n], a_hi, b_hi0, b_hi1);
                    gdn_mma(out_acc[n], a_hi, b_lo0, b_lo1);
                    gdn_mma(out_acc[n], a_lo, b_hi0, b_hi1);
                }
            }
            __syncthreads();
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int col = out_col_first + n * mma_n + block_quad;
                if (col < v_cols) {
                    row_out[ahead_low * ut_stride + col] = out_acc[n][0];
                    row_out[ahead_low * ut_stride + col + 1] = out_acc[n][1];
                    row_out[ahead_high * ut_stride + col] = out_acc[n][2];
                    row_out[ahead_high * ut_stride + col + 1] = out_acc[n][3];
                }
            }
            __syncthreads();
            if (column_valid) {
                #pragma unroll
                for (int slot = 0; slot < prefill_register_rows; ++slot) {
                    const int ahead = lane + prefill_lanes * slot;
                    row_acc[slot] += row_out[ahead * ut_stride + column];
                }
            }
        }

        #pragma unroll
        for (int slot = 0; slot < prefill_register_rows; ++slot) {
            const int row = lane + prefill_lanes * slot;
            const int token = start + row;
            if (token < tokens && column_valid) {
                out[((long)token * num_v_heads + head) * v_head + column_base + column] =
                    __float2bfloat16_rn(row_acc[slot]);
            }
        }

        // `S = S * chunk_decay + k_decayed^T v_new` on the tensor pipe:
        // M = the 128 key dimensions, N = this block's 64 value columns,
        // K = the chunk's 64 rows. Sixteen warps as eight dimension bands of 16
        // and two column halves of 32; the row scale `e^(cum[63] - cum[row])`
        // multiplies the A side, which is where the shipped form multiplies
        // `v_new`, so the solved `v_new_shared` stays the unscaled number the
        // intra-chunk output above has already consumed.
        {
            const int warp = (int)threadIdx.x / 32;
            const int lane32 = (int)threadIdx.x % 32;
            const int m_tile = warp >> 1;
            const int half = warp & 1;
            const int group = lane32 >> 2;
            const int quad = (lane32 & 3) * 2;
            const int dim_low = m_tile * mma_m + group;
            const int dim_high = dim_low + 8;
            const int col_first = half * prefill_mma_cols;

            float acc[prefill_mma_cols / mma_n][4];
            #pragma unroll
            for (int n = 0; n < prefill_mma_cols / mma_n; ++n) {
                const int col = col_first + n * mma_n + quad;
                const int safe = min(col, v_cols - 1);
                const int safe_next = min(col + 1, v_cols - 1);
                acc[n][0] = state_shared[dim_low * state_stride + safe] * chunk_decay;
                acc[n][1] = state_shared[dim_low * state_stride + safe_next] * chunk_decay;
                acc[n][2] = state_shared[dim_high * state_stride + safe] * chunk_decay;
                acc[n][3] = state_shared[dim_high * state_stride + safe_next] * chunk_decay;
            }

            for (int k = 0; k < gdn_chunk; k += mma_k) {
                // A is `k_decayed^T`: row `dim`, column `k` is the staged key
                // bit `key_shared[row][dim]` times that row's decay.
                const int r0 = k + quad;
                const int r1 = k + quad + 1;
                const int r8 = k + quad + 8;
                const int r9 = k + quad + 9;
                const float s0 = key_shared[r0 * key_stride + k_head];
                const float s1 = key_shared[r1 * key_stride + k_head];
                const float s8 = key_shared[r8 * key_stride + k_head];
                const float s9 = key_shared[r9 * key_stride + k_head];
                uint32_t a_hi[4];
                uint32_t a_lo[4];
                gdn_split_pair(key_shared[r0 * key_stride + dim_low] * s0,
                               key_shared[r1 * key_stride + dim_low] * s1,
                               &a_hi[0], &a_lo[0]);
                gdn_split_pair(key_shared[r0 * key_stride + dim_high] * s0,
                               key_shared[r1 * key_stride + dim_high] * s1,
                               &a_hi[1], &a_lo[1]);
                gdn_split_pair(key_shared[r8 * key_stride + dim_low] * s8,
                               key_shared[r9 * key_stride + dim_low] * s9,
                               &a_hi[2], &a_lo[2]);
                gdn_split_pair(key_shared[r8 * key_stride + dim_high] * s8,
                               key_shared[r9 * key_stride + dim_high] * s9,
                               &a_hi[3], &a_lo[3]);
                #pragma unroll
                for (int n = 0; n < prefill_mma_cols / mma_n; ++n) {
                    const int col = col_first + n * mma_n + group;
                    const int safe = min(col, v_cols - 1);
                    uint32_t b_hi0, b_lo0, b_hi1, b_lo1;
                    gdn_split_pair(vnew_shared[r0 * vnew_stride + safe],
                                   vnew_shared[r1 * vnew_stride + safe],
                                   &b_hi0, &b_lo0);
                    gdn_split_pair(vnew_shared[r8 * vnew_stride + safe],
                                   vnew_shared[r9 * vnew_stride + safe],
                                   &b_hi1, &b_lo1);
                    gdn_mma(acc[n], a_hi, b_hi0, b_hi1);
                    gdn_mma(acc[n], a_hi, b_lo0, b_lo1);
                    gdn_mma(acc[n], a_lo, b_hi0, b_hi1);
                }
            }

            #pragma unroll
            for (int n = 0; n < prefill_mma_cols / mma_n; ++n) {
                const int col = col_first + n * mma_n + quad;
                if (col < v_cols) {
                    state_shared[dim_low * state_stride + col] = acc[n][0];
                    if (col + 1 < v_cols) {
                        state_shared[dim_low * state_stride + col + 1] = acc[n][1];
                    }
                    state_shared[dim_high * state_stride + col] = acc[n][2];
                    if (col + 1 < v_cols) {
                        state_shared[dim_high * state_stride + col + 1] = acc[n][3];
                    }
                }
            }
        }
        __syncthreads();
    }

    for (int index = (int)threadIdx.x; index < k_head * v_cols; index += prefill_threads) {
        const int dim = index / v_cols;
        const int col = index - dim * v_cols;
        state[state_base + (long)dim * v_head + col] = state_shared[dim * state_stride + col];
    }
}

// The two arms. `gdn_prefill_mma_state` moves the state update only (63.3 % of
// the launch's FFMA phases is the dot matrix's 24.3 % plus this 39.0 %), and
// `gdn_prefill_mma` moves both.
extern "C" __global__ void gdn_prefill_mma_state(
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
    gdn_prefill_mma_body<false, false>(query, key, value, beta, decay, state, out, tokens,
                                       num_k_heads, num_v_heads, k_head, v_head);
}

extern "C" __global__ void gdn_prefill_mma(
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
    gdn_prefill_mma_body<true, false>(query, key, value, beta, decay, state, out, tokens,
                                      num_k_heads, num_v_heads, k_head, v_head);
}

// The blocked-solve arm: the same dot matrix and state update, with the forward
// substitution in four 16-row blocks and the intra-chunk output on the tensor
// pipe. Both reassociate arithmetic, so it is a KLD arm
// (`.agents/tasks/gdn-blocked-solve-2026-12-16.md`).
extern "C" __global__ void gdn_prefill_mma_blocked(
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
    gdn_prefill_mma_body<true, true>(query, key, value, beta, decay, state, out, tokens,
                                     num_k_heads, num_v_heads, k_head, v_head);
}

// The blocked solve with the one-thread-per-column diagonal solve: the same four
// 16-row blocks and tensor-pipe off-block products, with the 16x16 diagonal in
// registers of one thread a column instead of an 8-lane shuffle loop. Another
// reassociation, so it is an arm (`INFERNO_GDN_MMA=blocked_col`), not the default.
extern "C" __global__ void gdn_prefill_mma_blocked_col(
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
    gdn_prefill_mma_body<true, true, true>(query, key, value, beta, decay, state, out, tokens,
                                           num_k_heads, num_v_heads, k_head, v_head);
}
