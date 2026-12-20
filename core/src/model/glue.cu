// Model-graph glue kernels.
//
// These are the operations the block kernels take as given: the dtype casts at
// the block boundaries, the KV row gather the attention kernel consumes, the
// residual injection the hyper-connection launches return as weights, the
// attention output gate, the routed/shared MoE combine, the two Gated
// DeltaNet preprocessing steps the I-009 kernels deliberately leave to the
// graph (l2-normalise q/k out of the conv output, and the beta/decay gates),
// and the finiteness reduction the walk runs after every layer.
//
// Every entry point is `extern "C"` so the cubin exposes unmangled symbols.
// The arithmetic is the reference's: `model_gdn_decay` reproduces
// `ref/gdn.zig`'s softplus/sigmoid, `model_moe_combine` sums the routed experts
// in the router's slot order, and the casts round to nearest even, which is
// what `weights/quant.zig` calls `f32_to_bf16`.

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace {

constexpr int glue_threads = 256;
constexpr int glue_warp = 32;

// `model_gdn_prepare`'s block: `prepare_rows_per_block` row groups of
// `prepare_threads_per_row` threads. The row width is `k_head` or `v_head`, both
// of them bounded by the model's 128, so a group is one value a thread and the
// head family's `head_dim_max` is exactly this number
// (`glue.zig`'s `launchGdnPrepare` asserts the widths against it).
constexpr int prepare_threads_per_row = 128;
constexpr int prepare_rows_per_block = 4;
constexpr int prepare_threads = prepare_threads_per_row * prepare_rows_per_block;

// The Gated DeltaNet's causal conv (`gdn.cu`'s `conv_kernel` / `conv_history`):
// the model's `linear_conv_kernel_dim` is 4 and the per-sequence history ring
// keeps the three raw values before the current token.
constexpr int glue_conv_kernel = 4;
constexpr int glue_conv_history = glue_conv_kernel - 1;

__device__ __forceinline__ float glue_sigmoid(float value) {
    return 1.0f / (1.0f + expf(-value));
}

__device__ __forceinline__ float glue_softplus(float value) {
    // Matches `ref/ops.zig`: the linear regime starts above 20.
    return value > 20.0f ? value : log1pf(expf(value));
}

/// `x * sigmoid(x)`, the squash `gdn_conv` applies to each conv output: the
/// same expression as `gdn.cu`'s `gdn_silu`, so the fused prologue below rounds
/// to the same bf16 word.
__device__ __forceinline__ float glue_silu(float value) {
    return value / (1.0f + expf(-value));
}

} // namespace

// f32 -> bf16, round to nearest even.
extern "C" __global__ void __launch_bounds__(glue_threads)
model_cast_f32_bf16(const float *__restrict__ source,
                    __nv_bfloat16 *__restrict__ destination, int count) {
    for (int index = static_cast<int>(blockIdx.x) * glue_threads +
                         static_cast<int>(threadIdx.x);
         index < count; index += static_cast<int>(gridDim.x) * glue_threads) {
        destination[index] = __float2bfloat16_rn(source[index]);
    }
}

// f32 -> fp16, round to nearest even: the KV staging cast of the fp16 KV arm
// (`INFERNO_KV_FP16`), which stores the cache in ten mantissa bits and a
// +-65,504 range instead of bf16's seven and fp32's. Same two bytes an element.
extern "C" __global__ void __launch_bounds__(glue_threads)
model_cast_f32_fp16(const float *__restrict__ source,
                    __half *__restrict__ destination, int count) {
    for (int index = static_cast<int>(blockIdx.x) * glue_threads +
                         static_cast<int>(threadIdx.x);
         index < count; index += static_cast<int>(gridDim.x) * glue_threads) {
        destination[index] = __float2half_rn(source[index]);
    }
}

// One element of a bf16 row gather: the int32 row index names the source row
// and a negative index is a padding slot the attention kernel masks, so its
// row is written as zero.
__device__ __forceinline__ void glue_gather_at(
    const __nv_bfloat16 *__restrict__ source,
    const int *__restrict__ row_index, int width,
    __nv_bfloat16 *__restrict__ destination, long long index) {
    const int row = static_cast<int>(index / width);
    const int column = static_cast<int>(index % width);
    const int source_row = row_index[row];
    destination[index] =
        source_row < 0
            ? __float2bfloat16(0.0f)
            : source[static_cast<long long>(source_row) * width + column];
}

// Gather rows of a bf16 matrix by an int32 row index.
extern "C" __global__ void __launch_bounds__(glue_threads)
model_gather_bf16(const __nv_bfloat16 *__restrict__ source,
                  const int *__restrict__ row_index, int count, int width,
                  __nv_bfloat16 *__restrict__ destination) {
    const long long total = static_cast<long long>(count) * width;
    for (long long index = static_cast<long long>(blockIdx.x) * glue_threads +
                                static_cast<long long>(threadIdx.x);
         index < total; index += static_cast<long long>(gridDim.x) * glue_threads) {
        glue_gather_at(source, row_index, width, destination, index);
    }
}

// The same gather over two matrices that share one row index - the attention
// step's keys and values - in one launch. Each element is `glue_gather_at`'s,
// called for the two sources, so a word here is the word two launches wrote.
extern "C" __global__ void __launch_bounds__(glue_threads)
model_gather_key_value_bf16(const __nv_bfloat16 *__restrict__ key_source,
                            const __nv_bfloat16 *__restrict__ value_source,
                            const int *__restrict__ row_index, int count,
                            int width,
                            __nv_bfloat16 *__restrict__ key_destination,
                            __nv_bfloat16 *__restrict__ value_destination) {
    const long long total = static_cast<long long>(count) * width;
    for (long long index = static_cast<long long>(blockIdx.x) * glue_threads +
                                static_cast<long long>(threadIdx.x);
         index < total; index += static_cast<long long>(gridDim.x) * glue_threads) {
        glue_gather_at(key_source, row_index, width, key_destination, index);
        glue_gather_at(value_source, row_index, width, value_destination, index);
    }
}

// The block's finiteness tail: `bad` is one thread's "I saw a value outside
// the finite set", and a block that any thread found one in clears `layer`'s
// bit of `mask` with a single 64-bit atomic. The common path (everything
// finite) does not touch the mask at all.
//
// This is `model_record_finite`'s reduction, and `model_inject`'s fold calls
// it: the two must agree on what clears a bit, so there is one spelling of it.
__device__ __forceinline__ void glue_clear_finite_bit(
    int bad, int *bad_blocks, unsigned long long *mask, int layer) {
    const int tid = static_cast<int>(threadIdx.x);
    for (int offset = glue_warp / 2; offset > 0; offset /= 2) {
        bad |= __shfl_down_sync(0xffffffffu, bad, offset);
    }
    if (tid % glue_warp == 0) {
        bad_blocks[tid / glue_warp] = bad;
    }
    __syncthreads();
    if (tid == 0) {
        for (int warp = 0; warp < glue_threads / glue_warp; ++warp) {
            bad |= bad_blocks[warp];
        }
        if (bad != 0) {
            atomicAnd(mask, ~(1ull << layer));
        }
    }
}

// The hyper-connection residual update: every stream of a token receives the
// block's single-stream output scaled by that stream's injection weight.
//
// **The layer's finiteness reduction rides in this launch** when `mask` is not
// null: the grid covers exactly the `rows * streams` values of a token's
// residual, so the 40-block scan the walk used to launch over `hyper` after the
// layer's second injection is this kernel's tail. The rest of the walk's shape
// (a rank's slice, `rows < hidden`) keeps the standalone scan, because a
// slice's grid does not touch the columns another rank owns.
//
extern "C" __global__ void __launch_bounds__(glue_threads)
model_inject(const float *__restrict__ block,
             const float *__restrict__ injection, float *__restrict__ hyper,
             int tokens, int hidden, int first_row, int rows, int streams,
             unsigned long long *__restrict__ mask, int layer) {
    const int token = static_cast<int>(blockIdx.y);
    if (token >= tokens) {
        return;
    }
    __shared__ int bad_blocks[glue_threads / glue_warp];
    int bad = 0;
    // `rows` columns of the hidden stream start at `first_row`: a block whose
    // output is split across ranks writes only its own columns. Both the
    // residual it lands in and the block output it comes from are `hidden` wide
    // per token, and the same slice is the one this rank can read.
    const int per_token = rows * streams;
    const int stream_width = hidden * streams;
    for (int local = static_cast<int>(blockIdx.x) * glue_threads +
                         static_cast<int>(threadIdx.x);
         local < per_token;
         local += static_cast<int>(gridDim.x) * glue_threads) {
        const int stream = local / rows;
        const int column = local % rows;
        const long long index = static_cast<long long>(token) * stream_width +
                                static_cast<long long>(stream) * hidden +
                                first_row + column;
        const float weight =
            injection[static_cast<long long>(token) * streams + stream];
        hyper[index] += block[static_cast<long long>(token) * hidden +
                              first_row + column] *
                        weight;
        // The value the standalone scan would read back out of `hyper`.
        bad |= !isfinite(hyper[index]);
    }
    if (mask == nullptr) {
        return;
    }
    glue_clear_finite_bit(bad, bad_blocks, mask, layer);
}

// `model_inject` with the block's output read as **bf16** words: the Gated
// DeltaNet's `out_proj` writes bf16, and the widen into `stream_out` was a
// launch of its own whose only readers were the injection below and the phase
// probes that read a block's output out of `stream_out`. A bf16 -> f32 widen
// is exact, so every value added here is the value that widen wrote.
//
// The widened row is written to `block_f32` as well - `stream_out`, the
// model's block-output buffer - because the probes and the phase measurements
// read a block's output from there (`measureLayerTotal`'s `block_rel_rms`).
// One write per column, not one per stream: the loop is `streams` copies of
// the same `hidden` columns.
//
// The whole hidden stream: the bf16 row is `hidden` wide and starts at column
// 0, which is what the out projection's destination view is when this rank
// owns all of `hidden` (a split `out_proj` is completed by `gather_dense` in
// f32 and keeps the f32 form). `mask`/`layer` are `model_inject`'s tail.
//
extern "C" __global__ void __launch_bounds__(glue_threads)
model_inject_bf16(const __nv_bfloat16 *__restrict__ block,
                  const float *__restrict__ injection, float *__restrict__ hyper,
                  float *__restrict__ block_f32, int tokens, int hidden,
                  int streams,
                  unsigned long long *__restrict__ mask, int layer) {
    const int token = static_cast<int>(blockIdx.y);
    if (token >= tokens) {
        return;
    }
    __shared__ int bad_blocks[glue_threads / glue_warp];
    int bad = 0;
    const int per_token = hidden * streams;
    for (int local = static_cast<int>(blockIdx.x) * glue_threads +
                         static_cast<int>(threadIdx.x);
         local < per_token;
         local += static_cast<int>(gridDim.x) * glue_threads) {
        const int stream = local / hidden;
        const int column = local % hidden;
        const long long index = static_cast<long long>(token) * per_token +
                                static_cast<long long>(stream) * hidden + column;
        const float weight =
            injection[static_cast<long long>(token) * streams + stream];
        const float value = __bfloat162float(
            block[static_cast<long long>(token) * hidden + column]);
        if (stream == 0) {
            block_f32[static_cast<long long>(token) * hidden + column] = value;
        }
        hyper[index] += value * weight;
        bad |= !isfinite(hyper[index]);
    }
    if (mask == nullptr) {
        return;
    }
    glue_clear_finite_bit(bad, bad_blocks, mask, layer);
}

// The layer finiteness reduction: clear `layer`'s bit of the device mask when
// any of the `count` values is not finite.
//
// One launch per decoder layer replaces the device-to-host copy and stream
// synchronise that used to happen after every layer: the mask lives on the
// device, starts with every layer in scope set (the host uploads that once),
// and a launch only ever clears. A block that found a non-finite value clears
// the bit with a single 64-bit atomic, so the common path (everything finite)
// does not touch the mask at all.
//
// The layers whose second injection folded this scan into itself
// (`model_inject`'s `mask`) do not launch it.
//
extern "C" __global__ void __launch_bounds__(glue_threads)
model_record_finite(const float *__restrict__ values, int count,
                    unsigned long long *__restrict__ mask, int layer) {
    __shared__ int bad_blocks[glue_threads / glue_warp];
    const int tid = static_cast<int>(threadIdx.x);
    int bad = 0;
    for (int index = static_cast<int>(blockIdx.x) * glue_threads + tid;
         index < count; index += static_cast<int>(gridDim.x) * glue_threads) {
        // The three ways out of the finite set. This is the host check's
        // `std.math.isFinite` spelled for the device, not a wider or narrower
        // test: a denormal, a zero and a normal all stay finite.
        const float value = values[index];
        bad |= !isfinite(value);
    }
    glue_clear_finite_bit(bad, bad_blocks, mask, layer);
}

// The attention output gate: `values * sigmoid(gate)`.
extern "C" __global__ void __launch_bounds__(glue_threads)
model_sigmoid_mul(const float *__restrict__ values,
                  const float *__restrict__ gate, float *__restrict__ out,
                  int count) {
    for (int index = static_cast<int>(blockIdx.x) * glue_threads +
                         static_cast<int>(threadIdx.x);
         index < count; index += static_cast<int>(gridDim.x) * glue_threads) {
        out[index] = values[index] * glue_sigmoid(gate[index]);
    }
}

// The attention output gate with `values` read as **bf16**: the attention block
// leaves its output in bf16 and the widen into f32 was a launch whose only
// reader was this gate (a bf16 -> f32 widen is exact, so the product is the
// same words).
extern "C" __global__ void __launch_bounds__(glue_threads)
model_sigmoid_mul_bf16(const __nv_bfloat16 *__restrict__ values,
                       const float *__restrict__ gate, float *__restrict__ out,
                       int count) {
    for (int index = static_cast<int>(blockIdx.x) * glue_threads +
                         static_cast<int>(threadIdx.x);
         index < count; index += static_cast<int>(gridDim.x) * glue_threads) {
        out[index] = __bfloat162float(values[index]) * glue_sigmoid(gate[index]);
    }
}

// Gated DeltaNet preprocessing: split the token-major conv output into q/k/v,
// l2-normalise q and k, scale q by `q_scale`, and cast v to f32.
//
// One **row group** of `prepare_threads_per_row` threads per output row and
// `prepare_rows_per_block` row groups per block. Row `t * k_heads + h` is a
// query head, `tokens * k_heads + t * k_heads + h` a key head, and the tail a
// value head, which mirrors `ref/gdn.zig`'s `forward_split`/`load_head` pair.
//
// The per-row geometry is the shipped one and is what keeps the output
// byte-identical: a row of at most `prepare_threads_per_row` values has one
// value a thread, so the sum of squares is the same tree - a butterfly inside
// each of the row's four warps, then one thread adding those four partials in
// ascending order - and the four zero partials the old 8-entry scratch summed
// are no-ops on a non-negative sum. What changes is the block: at the
// production 128-wide head the old launch ran 256 threads a row and half of
// them had no element, so it issued twice the warps it needed and launched
// `tokens * (2 * k_heads + v_heads)` blocks - 327,680 of them at 4,096 tokens,
// each 768 B of traffic and two barriers.
extern "C" __global__ void __launch_bounds__(prepare_threads)
model_gdn_prepare(const __nv_bfloat16 *__restrict__ conv_out,
                  float *__restrict__ query, float *__restrict__ key,
                  float *__restrict__ value, int tokens, int k_heads,
                  int v_heads, int k_head, int v_head, float q_scale,
                  float eps) {
    __shared__ float partial[prepare_rows_per_block][prepare_threads_per_row / glue_warp];
    __shared__ float norm[prepare_rows_per_block];
    const int k_rows = tokens * k_heads;
    const int total_rows = 2 * k_rows + tokens * v_heads;
    const int group = static_cast<int>(threadIdx.x) / prepare_threads_per_row;
    const int tid = static_cast<int>(threadIdx.x) - group * prepare_threads_per_row;
    const int row = static_cast<int>(blockIdx.x) * prepare_rows_per_block + group;
    const bool live = row < total_rows;
    const int key_dim = k_heads * k_head;
    const int value_dim = v_heads * v_head;
    const int conv_dim = 2 * key_dim + value_dim;
    int token = 0;
    int head = 0;
    const __nv_bfloat16 *source = nullptr;
    float *destination = nullptr;
    int width = 0;
    bool normalise = false;
    // Only the query is scaled by `1/sqrt(k_head)`; the reference l2-normalises
    // the key without it (`ref/gdn.zig`'s `load_head`).
    float scale = 1.0f;
    if (!live) {
        // A short final block: the group contributes nothing and must not read
        // its own `norm` slot, which no group wrote.
    } else if (row < k_rows) {
        token = row / k_heads;
        head = row % k_heads;
        source = conv_out + static_cast<long long>(token) * conv_dim +
                 head * k_head;
        destination = query + static_cast<long long>(row) * k_head;
        width = k_head;
        normalise = true;
        scale = q_scale;
    } else if (row < 2 * k_rows) {
        const int local = row - k_rows;
        token = local / k_heads;
        head = local % k_heads;
        source = conv_out + static_cast<long long>(token) * conv_dim +
                 key_dim + head * k_head;
        destination = key + static_cast<long long>(local) * k_head;
        width = k_head;
        normalise = true;
    } else {
        const int local = row - 2 * k_rows;
        token = local / v_heads;
        head = local % v_heads;
        source = conv_out + static_cast<long long>(token) * conv_dim +
                 2 * key_dim + head * v_head;
        destination = value + static_cast<long long>(local) * v_head;
        width = v_head;
        normalise = false;
    }

    float squares = 0.0f;
    if (live && normalise) {
        for (int column = tid; column < width; column += prepare_threads_per_row) {
            const float item = __bfloat162float(source[column]);
            squares += item * item;
        }
        for (int offset = glue_warp / 2; offset > 0; offset /= 2) {
            squares += __shfl_down_sync(0xffffffffu, squares, offset);
        }
        if (tid % glue_warp == 0) {
            partial[group][tid / glue_warp] = squares;
        }
    }
    // Both barriers are outside every predicate: a block can hold a query row
    // and a value row (only the class boundaries' divisibility by
    // `prepare_rows_per_block` decides) and the value rows must not skip them.
    __syncthreads();
    if (live && normalise && tid == 0) {
        float total = 0.0f;
        for (int warp = 0; warp < prepare_threads_per_row / glue_warp; ++warp) {
            total += partial[group][warp];
        }
        norm[group] = rsqrtf(total + eps);
    }
    __syncthreads();

    if (live) {
        const float row_norm = normalise ? norm[group] : 0.0f;
        for (int column = tid; column < width; column += prepare_threads_per_row) {
            const float item = __bfloat162float(source[column]);
            destination[column] = normalise ? item * row_norm * scale : item;
        }
    }
}

// The Gated DeltaNet gates: `beta = sigmoid(b)` and
// `g = -exp(A_log) * softplus(a + dt_bias)`.
extern "C" __global__ void __launch_bounds__(glue_threads)
model_gdn_decay(const float *__restrict__ proj_a,
                const float *__restrict__ proj_b,
                const float *__restrict__ a_log,
                const float *__restrict__ dt_bias, float *__restrict__ beta,
                float *__restrict__ decay, int tokens, int heads) {
    const int token = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(threadIdx.x);
    if (token >= tokens || head >= heads) {
        return;
    }
    const long long index = static_cast<long long>(token) * heads + head;
    beta[index] = glue_sigmoid(proj_b[index]);
    decay[index] =
        -expf(a_log[head]) * glue_softplus(proj_a[index] + dt_bias[head]);
}

// The **decode** prologue of a Gated DeltaNet layer in one launch: the causal
// conv (`gdn_conv` with one token), the q/k/v split and l2 norms
// (`model_gdn_prepare`) and the beta/decay gates (`model_gdn_decay`).
//
// It is the same arithmetic in the same order; what changes is the launch
// count. A decode step ran five launches for this work - two `moe_convert_f32_rows`
// widens of the gate projections, then `gdn_conv`, `model_gdn_prepare` and
// `model_gdn_decay` - against the 3.6 us an event bracket costs the audit and
// the ~1.5 us of kernel in each, i.e. ~14 us of a rank's device timeline per
// layer (36 layers a token). The fused form reads the two gate projections as
// **bf16** out of the row the gates GEMV wrote (a bf16 -> f32 widen is exact,
// so the beta and decay values are the same words) and does the three stages in
// one block per row:
//
//   * one block per 128-channel row of the conv (`2 * k_heads + v_heads` of
//     them) plus one block for the gates. `conv_dim = 2 * k_heads * k_head +
//     v_heads * v_head` is a whole number of rows, so a row is exactly one
//     query head, one key head or one value head of the prepare stage - the
//     conv's history ring is per channel and therefore race free however the
//     channels are blocked;
//   * 128 threads a block, one channel (one output value) a thread, which is
//     `prepare_threads_per_row` and so keeps the l2 norm's tree: a per-warp
//     butterfly, then thread 0 adding the four partials in ascending order.
//
// Tokens: one. A prefill keeps the three separate launches, because its conv
// block covers a token tile and its prepare block holds four row groups.
extern "C" __global__ void __launch_bounds__(prepare_threads_per_row)
model_gdn_decode_prologue(const __nv_bfloat16 *__restrict__ conv_in,
                          const float *__restrict__ conv_weight,
                          float *__restrict__ conv_state,
                          __nv_bfloat16 *__restrict__ conv_out,
                          float *__restrict__ query,
                          float *__restrict__ key,
                          float *__restrict__ value,
                          const __nv_bfloat16 *__restrict__ gate_a,
                          const __nv_bfloat16 *__restrict__ gate_b,
                          const float *__restrict__ a_log,
                          const float *__restrict__ dt_bias,
                          float *__restrict__ beta,
                          float *__restrict__ decay,
                          int k_heads,
                          int v_heads,
                          int k_head,
                          int v_head,
                          float q_scale,
                          float eps) {
    __shared__ float partial[prepare_threads_per_row / glue_warp];
    __shared__ float row_norm;
    const int tid = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.x);
    const int k_rows = k_heads;
    const int total_rows = 2 * k_rows + v_heads;
    const int key_dim = k_heads * k_head;
    const int value_dim = v_heads * v_head;

    if (row == total_rows) {
        // The gates block: `beta = sigmoid(b)` and
        // `g = -exp(A_log) * softplus(a + dt_bias)`, one head a thread.
        if (tid < v_heads) {
            beta[tid] = glue_sigmoid(__bfloat162float(gate_b[tid]));
            decay[tid] =
                -expf(a_log[tid]) *
                glue_softplus(__bfloat162float(gate_a[tid]) + dt_bias[tid]);
        }
        return;
    }

    int first = 0;
    float *destination = nullptr;
    int width = 0;
    bool normalise = false;
    float scale = 1.0f;
    if (row < k_rows) {
        first = row * k_head;
        destination = query + static_cast<long long>(row) * k_head;
        width = k_head;
        normalise = true;
        scale = q_scale;
    } else if (row < 2 * k_rows) {
        const int local = row - k_rows;
        first = key_dim + local * k_head;
        destination = key + static_cast<long long>(local) * k_head;
        width = k_head;
        normalise = true;
    } else {
        const int local = row - 2 * k_rows;
        first = 2 * key_dim + local * v_head;
        destination = value + static_cast<long long>(local) * v_head;
        width = v_head;
    }

    // The conv over this thread's channel, one token: the three retained values
    // and this token's input form the four-tap window, the taps are accumulated
    // in ascending order from zero, and the output is SiLU'd and rounded to
    // bf16 - `gdn_conv`'s own body and the dtype `model_gdn_prepare` reads.
    float item = 0.0f;
    if (tid < width) {
        const int channel = first + tid;
        const float *taps = conv_weight + channel * glue_conv_kernel;
        const long long state_base = static_cast<long long>(channel) * glue_conv_history;
        float window[glue_conv_kernel];
        window[0] = conv_state[state_base + 0];
        window[1] = conv_state[state_base + 1];
        window[2] = conv_state[state_base + 2];
        window[glue_conv_history] = __bfloat162float(conv_in[channel]);
        float total = 0.0f;
        #pragma unroll
        for (int j = 0; j < glue_conv_kernel; ++j) {
            total += taps[j] * window[j];
        }
        const __nv_bfloat16 rounded = __float2bfloat16_rn(glue_silu(total));
        conv_out[channel] = rounded;
        // The history slides by one token: the window's last three values.
        conv_state[state_base + 0] = window[glue_conv_history - 2];
        conv_state[state_base + 1] = window[glue_conv_history - 1];
        conv_state[state_base + 2] = window[glue_conv_history];
        item = __bfloat162float(rounded);
    }

    if (!normalise) {
        if (tid < width) {
            destination[tid] = item;
        }
        return;
    }

    float squares = 0.0f;
    if (tid < width) {
        squares += item * item;
    }
    for (int offset = glue_warp / 2; offset > 0; offset /= 2) {
        squares += __shfl_down_sync(0xffffffffu, squares, offset);
    }
    if (tid % glue_warp == 0) {
        partial[tid / glue_warp] = squares;
    }
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int warp = 0; warp < prepare_threads_per_row / glue_warp; ++warp) {
            total += partial[warp];
        }
        row_norm = rsqrtf(total + eps);
    }
    __syncthreads();
    if (tid < width) {
        destination[tid] = item * row_norm * scale;
    }
}


// The **row-batched** form of `model_gdn_decode_prologue`: the same three
// stages - the causal conv, the q/k/v split with the l2 norms, and the
// beta/decay gates - over `tokens` activation rows in one launch.
//
// Rows are a loop inside each of `model_gdn_decode_prologue`'s blocks, because
// both stages the rows share are sequential in the token: the conv's history
// ring slides one token at a time, and a `k + 1`-row verify must be the
// recurrence of `k + 1` single-token steps rather than anything else. The grid
// is the one-token launch's own (`2 * k_heads + v_heads` conv/prepare blocks and
// one gates block), so the arithmetic per row is that kernel's unchanged: the
// four taps summed in ascending order from zero, the SiLU, the bf16 rounding,
// the same four-warp squares tree, and `item * row_norm * scale`.
//
// Why it exists: at a `k + 1`-row verify the fused one-token launch is
// unreachable (`prologue_fused` asks for `tokens == 1`), so the block issued the
// five launches the fused form replaced - two `moe_convert_f32_rows` widens of
// the gate projections and then `gdn_conv`, `model_gdn_prepare` and
// `model_gdn_decay` - 55 launches for rank 0's eleven GDN layers a forward.
//
// Row layouts are those launches' own: `conv_in` and `conv_out` are
// `[tokens][conv_dim]`, `query` and `key` are `[tokens][k_heads][k_head]`,
// `value` is `[tokens][v_heads][v_head]`, and `gate_a`/`gate_b`, `beta` and
// `decay` are `[tokens][v_heads]`. `glue.cu`'s one-token form is untouched and
// stays the decode step's launch.
//
// **The restore-point capture skips the last row**, for the reason
// `gdn.cu`'s `gdn_decode_reg_state_rows` states: a round never rewinds to the
// last row, whose conv ring is the live ring this kernel writes below.
extern "C" __global__ void __launch_bounds__(prepare_threads_per_row)
model_gdn_decode_prologue_rows(const __nv_bfloat16 *__restrict__ conv_in,
                               const float *__restrict__ conv_weight,
                               float *__restrict__ conv_state,
                               __nv_bfloat16 *__restrict__ conv_out,
                               float *__restrict__ query,
                               float *__restrict__ key,
                               float *__restrict__ value,
                               const __nv_bfloat16 *__restrict__ gate_a,
                               const __nv_bfloat16 *__restrict__ gate_b,
                               const float *__restrict__ a_log,
                               const float *__restrict__ dt_bias,
                               float *__restrict__ beta,
                               float *__restrict__ decay,
                               int tokens,
                               int gate_stride,
                               int k_heads,
                               int v_heads,
                               int k_head,
                               int v_head,
                               float q_scale,
                               float eps,
                               float *__restrict__ row_conv_states,
                               long long row_conv_stride) {
    __shared__ float partial[prepare_threads_per_row / glue_warp];
    __shared__ float row_norm;
    const int tid = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.x);
    const int k_rows = k_heads;
    const int total_rows = 2 * k_rows + v_heads;
    const int key_dim = k_heads * k_head;
    const int value_dim = v_heads * v_head;
    const int conv_dim = 2 * key_dim + value_dim;

    if (row == total_rows) {
        // The gates block: `beta = sigmoid(b)` and
        // `g = -exp(A_log) * softplus(a + dt_bias)`, one head a thread a row.
        // `gate_a`/`gate_b` are rows of the gate projection's own accumulator,
        // `gate_stride` wide (the two gates sit in the first `2 * v_heads`
        // columns of a `hidden`-wide row), while `beta`/`decay` are
        // `v_heads`-wide rows.
        if (tid < v_heads) {
            for (int token = 0; token < tokens; ++token) {
                const long long gate_index =
                    static_cast<long long>(token) * gate_stride + tid;
                const long long index =
                    static_cast<long long>(token) * v_heads + tid;
                beta[index] = glue_sigmoid(__bfloat162float(gate_b[gate_index]));
                decay[index] =
                    -expf(a_log[tid]) *
                    glue_softplus(__bfloat162float(gate_a[gate_index]) + dt_bias[tid]);
            }
        }
        return;
    }

    int first = 0;
    float *destination = nullptr;
    int width = 0;
    bool normalise = false;
    float scale = 1.0f;
    if (row < k_rows) {
        first = row * k_head;
        destination = query + static_cast<long long>(row) * k_head;
        width = k_head;
        normalise = true;
        scale = q_scale;
    } else if (row < 2 * k_rows) {
        const int local = row - k_rows;
        first = key_dim + local * k_head;
        destination = key + static_cast<long long>(local) * k_head;
        width = k_head;
        normalise = true;
    } else {
        const int local = row - 2 * k_rows;
        first = 2 * key_dim + local * v_head;
        destination = value + static_cast<long long>(local) * v_head;
        width = v_head;
    }
    // A query or key row is one `key_dim`-wide token row of the destination;
    // a value row is one `value_dim`-wide one.
    const int destination_stride = row < 2 * k_rows ? key_dim : value_dim;

    const int channel = first + tid;
    const bool live = tid < width;
    float taps[glue_conv_kernel];
    float window[glue_conv_kernel];
    #pragma unroll
    for (int j = 0; j < glue_conv_kernel; ++j) {
        taps[j] = 0.0f;
        window[j] = 0.0f;
    }
    if (live) {
        const float *source = conv_weight + channel * glue_conv_kernel;
        #pragma unroll
        for (int j = 0; j < glue_conv_kernel; ++j) {
            taps[j] = source[j];
        }
        const long long state_base =
            static_cast<long long>(channel) * glue_conv_history;
        #pragma unroll
        for (int j = 0; j < glue_conv_history; ++j) {
            window[j] = conv_state[state_base + j];
        }
    }

    for (int token = 0; token < tokens; ++token) {
        // The conv over this thread's channel: the three retained values and
        // this token's input form the four-tap window, the taps are accumulated
        // in ascending order from zero, and the output is SiLU'd and rounded to
        // bf16 - `model_gdn_decode_prologue`'s own body.
        float item = 0.0f;
        if (live) {
            window[glue_conv_history] =
                __bfloat162float(conv_in[static_cast<long long>(token) * conv_dim +
                                        channel]);
            float total = 0.0f;
            #pragma unroll
            for (int j = 0; j < glue_conv_kernel; ++j) {
                total += taps[j] * window[j];
            }
            const __nv_bfloat16 rounded = __float2bfloat16_rn(glue_silu(total));
            conv_out[static_cast<long long>(token) * conv_dim + channel] = rounded;
            // The history slides by one token: the window's last three values.
            #pragma unroll
            for (int j = 0; j < glue_conv_history; ++j) {
                window[j] = window[j + 1];
            }
            // The verify's per-row restore point for the conv ring: the ring
            // after this row, in the row's own shadow slot (`row_conv_states`
            // null on every other forward). Every row but the last - see the
            // header.
            if (row_conv_states != nullptr && token + 1 < tokens) {
                float *destination_row =
                    row_conv_states + (long long)token * row_conv_stride +
                    (long long)channel * glue_conv_history;
                #pragma unroll
                for (int j = 0; j < glue_conv_history; ++j) {
                    destination_row[j] = window[j];
                }
            }
            item = __bfloat162float(rounded);
        }

        if (!normalise) {
            if (live) {
                destination[static_cast<long long>(token) * destination_stride + tid] = item;
            }
            continue;
        }

        float squares = 0.0f;
        if (live) {
            squares += item * item;
        }
        for (int offset = glue_warp / 2; offset > 0; offset /= 2) {
            squares += __shfl_down_sync(0xffffffffu, squares, offset);
        }
        if (tid % glue_warp == 0) {
            partial[tid / glue_warp] = squares;
        }
        __syncthreads();
        if (tid == 0) {
            float total = 0.0f;
            for (int warp = 0; warp < prepare_threads_per_row / glue_warp; ++warp) {
                total += partial[warp];
            }
            row_norm = rsqrtf(total + eps);
        }
        __syncthreads();
        if (live) {
            destination[static_cast<long long>(token) * destination_stride + tid] =
                item * row_norm * scale;
        }
    }

    if (live) {
        const long long state_base =
            static_cast<long long>(channel) * glue_conv_history;
        #pragma unroll
        for (int j = 0; j < glue_conv_history; ++j) {
            conv_state[state_base + j] = window[j];
        }
    }
}

// Routed experts plus the gated shared expert: the whole MoE combine.
//
// `expert_out` is `[experts][tokens][hidden]`; the routed sum is taken in the
// router's slot order. The shared expert is gated by
// `sigmoid(dot(x, gate_logit))`, as `ref/moe.zig` describes.
//
// **`blockIdx.y` is a column stripe, not a second token.** One block per token
// is what a prefill chunk wants - 512 tokens already fill the card - and it is
// what a decode token must not have: one block of 256 threads for 2,560 columns
// measured 11.0 us a launch and 13 GB/s of the 102 KB it reads (audit, rank 0,
// one 1-token forward), because a single block on one SM has neither the warps
// nor the issue slots to hide ten scattered expert-row reads. The grid's
// columns are therefore `tokens x stripes`, and a block walks every
// `glue_threads * gridDim.y`-th column.
//
// The gate dot is the whole row's on every stripe block: it is 20 KB that hits
// L2, the reduction is the same left-to-right warp-then-block one, and so every
// stripe computes the same bits - which is why the split changes no output
// word.
//
// **The layer's residual injection rides in this launch** when `injection` is
// not null: the column this thread already holds is the column `model_inject`
// would have read back out of `out`, so the hyper-connection update
// (`hyper += out * weight`, one term a stream) is its tail and the walk launches
// no second kernel for the MoE block. `mask`/`layer` are `model_inject`'s
// finiteness tail, with the same per-value test; every stripe block covers a
// disjoint set of columns, so the reduction sees each residual value once.
//
extern "C" __global__ void __launch_bounds__(glue_threads)
model_moe_combine(const float *__restrict__ expert_out,
                  const uint32_t *__restrict__ indices,
                  const float *__restrict__ router_weights,
                  const float *__restrict__ shared_out,
                  const float *__restrict__ gate_logit,
                  const float *__restrict__ x, float *__restrict__ out,
                  int tokens, int hidden, int top_k,
                  const float *__restrict__ injection,
                  float *__restrict__ residual, int streams,
                  unsigned long long *__restrict__ mask, int layer) {
    __shared__ float partial[glue_threads / glue_warp];
    __shared__ int bad_blocks[glue_threads / glue_warp];
    __shared__ float gate;
    const int token = static_cast<int>(blockIdx.x);
    const int stripe = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (token >= tokens) {
        return;
    }
    const float *row = x + static_cast<long long>(token) * hidden;
    float dot = 0.0f;
    for (int column = tid; column < hidden; column += glue_threads) {
        dot += row[column] * gate_logit[column];
    }
    for (int offset = glue_warp / 2; offset > 0; offset /= 2) {
        dot += __shfl_down_sync(0xffffffffu, dot, offset);
    }
    if (tid % glue_warp == 0) {
        partial[tid / glue_warp] = dot;
    }
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int warp = 0; warp < glue_threads / glue_warp; ++warp) {
            total += partial[warp];
        }
        gate = glue_sigmoid(total);
    }
    __syncthreads();

    const int column_stride = glue_threads * static_cast<int>(gridDim.y);
    float *destination = out + static_cast<long long>(token) * hidden;
    int bad = 0;
    for (int column = tid + stripe * glue_threads; column < hidden;
         column += column_stride) {
        float total = 0.0f;
        for (int slot = 0; slot < top_k; ++slot) {
            const int expert = static_cast<int>(
                indices[static_cast<long long>(token) * top_k + slot]);
            const float weight =
                router_weights[static_cast<long long>(token) * top_k + slot];
            total += expert_out[(static_cast<long long>(expert) * tokens +
                                 token) * hidden + column] * weight;
        }
        const float value =
            total + gate * shared_out[static_cast<long long>(token) * hidden +
                                      column];
        destination[column] = value;
        if (injection == nullptr) {
            continue;
        }
        // The hyper-connection residual update of this column: the expression
        // `model_inject` writes, in the thread that owns the column.
        const long long base = static_cast<long long>(token) * streams * hidden +
                               column;
        for (int stream = 0; stream < streams; ++stream) {
            const long long index = base + static_cast<long long>(stream) * hidden;
            const float weight =
                injection[static_cast<long long>(token) * streams + stream];
            residual[index] += value * weight;
            bad |= !isfinite(residual[index]);
        }
    }
    if (injection == nullptr or mask == nullptr) {
        return;
    }
    glue_clear_finite_bit(bad, bad_blocks, mask, layer);
}

// --- the four-rank dense collectives (TP4 dense) -----------------------------
//
// A tensor-parallel layer leaves each rank holding *part* of one activation:
// the GDN `out_proj` is row split, so rank r owns output rows
// `[r*hidden/4, (r+1)*hidden/4)` of every token's row and the residual needs
// all four bands. These two entry points are the one place that part becomes
// the whole, and they are the only kernels in this file that read **another
// card's** memory.
//
// **Read in place, not staged.** The sources are the four ranks' partial
// buffers, in rank order, and every rank reads the three that are not its own
// over P2P (peer access is enabled by `model/collective.zig`'s join before any
// of this runs). Staging them instead would cost
// `tokens * slice_columns * (ranks - 1) * 4` bytes of VRAM per layer: at a
// 16,384-token chunk with a 640-row slice that is 126 MB, against the ~192 MB a
// 16k chunk leaves on the card at all. The bytes on the link are the same
// either way - 3/4 of the activation per rank - so reading costs nothing that
// copying would have saved and saves the arena.

// `destination[i] = s0[i] + s1[i] + s2[i] + s3[i]` over `count` f32 values, with
// `sources` (1..4) naming how many are present.
//
// **The order is rank order on every rank, not the reader's own order first.**
// f32 addition is commutative but not associative, so a sum written
// `own + others` would give rank 1 `(1+0)+2+3` and rank 2 `(2+0)+1+3`, which
// are different f32 values. Summing left to right in rank order makes every
// rank's result bit-identical, which is what lets the collected vector feed a
// compared activation.
extern "C" __global__ void __launch_bounds__(glue_threads)
model_collective_sum(const float *__restrict__ s0, const float *__restrict__ s1,
                     const float *__restrict__ s2, const float *__restrict__ s3,
                     int sources, float *__restrict__ destination, int count) {
    const float *bands[4] = {s0, s1, s2, s3};
    for (int index = static_cast<int>(blockIdx.x) * glue_threads +
                         static_cast<int>(threadIdx.x);
         index < count; index += static_cast<int>(gridDim.x) * glue_threads) {
        float total = bands[0][index];
        for (int band = 1; band < sources; ++band) {
            total += bands[band][index];
        }
        destination[index] = total;
    }
}

// The all-gather inverse of a row split, **in place**: `destination` already
// holds this rank's own band of every token's row (the projection wrote it at
// its own column offset), and the bands that are not this rank's are read out of
// the peers' buffers at the *same* offset and copied in.
//
// This is a concat, not a sum. A row-split projection's parts are *different
// output features*, so each band lands at its own offset of the token's row and
// no arithmetic runs twice - which is why the gathered activation is the
// single-device one's bytes and the TP4 gate needs no all-reduce bound here.
//
// `own_band` is skipped rather than copied: a rank's own band is already where
// it belongs, so this moves `sources - 1` bands and not `sources`.
extern "C" __global__ void __launch_bounds__(glue_threads)
model_collective_gather_bands(const float *__restrict__ s0,
                              const float *__restrict__ s1,
                              const float *__restrict__ s2,
                              const float *__restrict__ s3, int sources,
                              int own_band, int tokens, int columns,
                              int slice_columns, float *__restrict__ target) {
    const float *bands[4] = {s0, s1, s2, s3};
    const long long stride = slice_columns;
    const long long others = sources - 1;
    const long long total = static_cast<long long>(tokens) * others * stride;
    for (long long index = static_cast<long long>(blockIdx.x) * glue_threads +
                                static_cast<long long>(threadIdx.x);
         index < total; index += static_cast<long long>(gridDim.x) * glue_threads) {
        const int column = static_cast<int>(index % stride);
        const int other = static_cast<int>((index / stride) % others);
        const long long token = index / (stride * others);
        const int band = other >= own_band ? other + 1 : other;
        const long long offset =
            token * columns + static_cast<long long>(band) * stride + column;
        target[offset] = bands[band][offset];
    }
}
