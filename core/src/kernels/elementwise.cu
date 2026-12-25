// Elementwise and structural device code: RMSNorm (grouped, gated), partial
// rotary embeddings with mRoPE recomposition, hyper-connection mixing, the
// silu/sigmoid/softmax/argmax helpers and the on-device sampler.
//
// Every buffer is f32 unless a symbol says otherwise. The one reduced-precision
// entry point is `ew_rmsnorm_grouped_bf16`, because the engine keeps the
// residual stream in bf16 across the norm while the norm itself accumulates in
// f32; the reference upcasts the same way (`Qwen4ExpTextRMSNorm._norm`).
//
// The oracle for every kernel here is `core/src/ref/`: `ops.rmsnorm`,
// `ops.rmsnorm_gated`, `ops.silu`, `ops.sigmoid`, `ops.softmax`,
// `rope.cos_sin` + `rope.apply`, and `hc.forward`. The fixtures are handed to
// both sides unchanged, so a difference measured by `elementwise.zig` is a
// kernel difference, never an input-format difference.
//
// Nothing here sorts. The sampler needs a *definition* of "the largest k" and
// "the nucleus" that is exact under ties without an ordering, so both are
// expressed as thresholds on the score, found by bisection over the ordered f32
// bit pattern:
//
//   top-k  keeps every score >= the k-th largest score (ties included, so a
//          tie at the boundary retains more than k candidates);
//   top-p  keeps every score >= the smallest threshold whose retained mass
//          reaches `top_p` (ties included, so the retained mass is >= top_p);
//   min-p  keeps every score whose probability is >= `min_p` of the maximum.
//
// All three are value thresholds, so the retained set is a pure function of the
// logits and no ordering (stable or otherwise) can change it. The draw itself
// is Gumbel-max over the retained set: one uniform per candidate, `argmax` of
// `score + gumbel`, which samples the categorical distribution exactly and
// needs no cumulative array, no scan and no second launch.

#if !defined(__CUDA_ARCH_SPECIFIC__)
#error "inferno kernels must be compiled with -arch=sm_120a"
#endif

#include <cassert>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

// Threads per block of the row and elementwise kernels.
static constexpr int ew_threads = 256;

// Warp width, and the warps one block holds.
static constexpr int ew_warp = 32;
static constexpr int ew_warps = ew_threads / ew_warp;

// Floats a block-wide reduction needs: one partial per warp, plus the total.
static constexpr int ew_scratch = ew_warps + 1;

// `activation` codes, matching the order of `Activation` in `ref/ops.zig`.
static constexpr int activation_none = 0;
static constexpr int activation_silu = 1;
static constexpr int activation_sigmoid = 2;

// Threads per block of the RoPE kernels: one rotation touches `rotated / 2`
// dims, which is 32 at the production head size.
static constexpr int rope_threads = 32;

// Threads per block of the sampler. One block owns the whole vocabulary, so
// every reduction is a block reduction and the draw needs no second launch.
static constexpr int sampler_threads = 256;

// Block reductions the sampler runs: the total mass, the top-k count, the
// nucleus mass and the draw's retained mass. Each gets its own scratch slice.
static constexpr int sampler_scratch_slots = 4;

// Bisection steps over a value range: the ordered-bit space is 32 bits wide, so
// 32 halvings resolve the largest threshold code exactly.
static constexpr int ew_bisect_steps = 32;

// `x / (1 + exp(-x))` or `1 / (1 + exp(-x))`; both in f32, like the reference.
__device__ __forceinline__ float ew_activate(float value, int activation) {
    if (activation == activation_silu) {
        return value / (1.0f + expf(-value));
    }
    if (activation == activation_sigmoid) {
        return 1.0f / (1.0f + expf(-value));
    }
    assert(activation == activation_none);
    return value;
}

__device__ __forceinline__ unsigned int ew_min_code(unsigned int a,
                                                    unsigned int b) {
    return (a < b) ? a : b;
}

__device__ __forceinline__ unsigned int ew_max_code(unsigned int a,
                                                    unsigned int b) {
    return (a > b) ? a : b;
}

__device__ __forceinline__ int ew_min_int(int a, int b) {
    return (a < b) ? a : b;
}

__device__ __forceinline__ float ew_sigmoid(float value) {
    assert(value == value);
    const float result = 1.0f / (1.0f + expf(-value));
    assert(result >= 0.0f);
    assert(result <= 1.0f);
    return result;
}

__device__ __forceinline__ unsigned int ew_rotate_left(unsigned int value,
                                                       int shift) {
    assert(shift > 0);
    assert(shift < 32);
    return (value << shift) | (value >> (32 - shift));
}

// Weights one warp stages per step of `ew_chain_dot_bf16`: thirty-two per
// lane, which is four 16-byte loads issued back to back. A warp therefore holds
// 2 KiB per step in flight instead of the 64 bytes the element-at-a-time form
// leaves a lane waiting on, which is what the mix matrices needed: one warp per
// output row is forced by the accumulation order, so the only way to raise
// memory-level parallelism is per-warp depth.
static constexpr int ew_chain_tile = 32 * ew_warp;

// Vectors one lane reads per staging step: 32 bf16 is four `uint4`.
static constexpr int ew_chain_vectors = 4;

// Floats of the per-warp staging buffer `ew_chain_dot_bf16` needs.
static constexpr int ew_chain_tile_floats = ew_chain_tile;

// The 32 weights lane `lane` stages at step `base`: four 16-byte reads.
__device__ __forceinline__ void ew_chain_load(
    const __nv_bfloat16 *__restrict__ b, int base, int lane,
    uint4 *raw) {
    assert(b != nullptr);
    assert(base >= 0);
    for (int v = 0; v < ew_chain_vectors; ++v) {
        raw[v] = *reinterpret_cast<const uint4 *>(
            b + base + 8 * lane + ew_chain_tile / ew_chain_vectors * v);
    }
}

// Widens one staged step into shared memory, still in the layout the global
// read produced: lane `lane` fills 32 consecutive floats.
__device__ __forceinline__ void ew_chain_stage(const uint4 *raw, int lane,
                                               float *tile) {
    assert(raw != nullptr);
    assert(tile != nullptr);
    for (int v = 0; v < ew_chain_vectors; ++v) {
        const __nv_bfloat162 *pairs =
            reinterpret_cast<const __nv_bfloat162 *>(&raw[v]);
        const int at = 8 * lane + ew_chain_tile / ew_chain_vectors * v;
        for (int j = 0; j < 4; ++j) {
            const float2 pair = __bfloat1622float2(pairs[j]);
            tile[at + 2 * j] = pair.x;
            tile[at + 2 * j + 1] = pair.y;
        }
    }
}

// --- the `hc8` hyper-mix weight format ----------------------------------
//
// One signed byte a weight and one **fp16** scale per `hyper_hc8_block`
// contracted elements (`weights/hyper_hc8.zig`, basalt's served pack): the
// weight is `float(code) * __half2float(scale)`, which is the expression the
// `bf16` kernels spell `__bfloat162float(w)`. The two decode bodies below
// therefore run the same accumulation order over the same offsets with one
// different operand read, and `ew_hyper_hc8_dequant_bf16` widens the same
// expression back to bf16 for the prefill kernels, which keep their own
// bodies.
static constexpr int hyper_hc8_block = 32;

// The 32 codes lane `lane` stages at step `base`, as two 16-byte reads: the
// step is 1,024 elements = 1,024 bytes, so the warp's halves are 512 bytes
// each and every lane's 16 bytes are one half of a 32-element scale block.
__device__ __forceinline__ void ew_chain_load_hc8(
    const int8_t *__restrict__ b, int base, int lane, uint4 *raw) {
    assert(b != nullptr);
    assert(base >= 0);
    assert(ew_chain_vectors == 4);
    raw[0] = *reinterpret_cast<const uint4 *>(b + base + 16 * lane);
    raw[1] = *reinterpret_cast<const uint4 *>(b + base +
                                              ew_chain_tile / 2 + 16 * lane);
}

// Widens one staged step into shared memory as the dequantised floats the
// accumulation loop reads: `code * scale` for each of the lane's 32 elements,
// at the element's own offset in the tile, which is the layout
// `ew_chain_stage` writes for bf16.
__device__ __forceinline__ void ew_chain_stage_hc8(
    const uint4 *raw, const __half *__restrict__ scales, int base, int lane,
    float *tile) {
    assert(raw != nullptr);
    assert(scales != nullptr);
    assert(tile != nullptr);
    for (int v = 0; v < 2; ++v) {
        const int at = (ew_chain_tile / 2) * v + 16 * lane;
        // 1,024 is a whole number of blocks and 16 lane-bytes is half of one,
        // so the block index is the element offset divided by the block.
        const int block = (base + at) / hyper_hc8_block;
        const float scale = __half2float(scales[block]);
        const int8_t *codes = reinterpret_cast<const int8_t *>(&raw[v]);
        for (int j = 0; j < 16; ++j) {
            tile[at + j] = static_cast<float>(codes[j]) * scale;
        }
    }
}

// `ew_chain_dot_bf16` over the hc8 layout: the same tile order, the same
// accumulation order and the same tail, over dequantised codes.
__device__ __forceinline__ float ew_chain_dot_hc8(
    const float *__restrict__ a, const int8_t *__restrict__ b,
    const __half *__restrict__ scales, float *tile, int count) {
    assert(a != nullptr);
    assert(b != nullptr);
    assert(scales != nullptr);
    assert(count > 0);

    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    float sum = 0.0f;
    int base = 0;
    uint4 raw[2];
    uint4 ahead[2];
    const bool staged = base + ew_chain_tile <= count;
    if (staged) {
        ew_chain_load_hc8(b, base, lane, raw);
    }
    while (base + ew_chain_tile <= count) {
        const int next = base + ew_chain_tile;
        const bool more = next + ew_chain_tile <= count;
        if (more) {
            ew_chain_load_hc8(b, next, lane, ahead);
        }
        ew_chain_stage_hc8(raw, scales, base, lane, tile);
        __syncwarp();
        for (int j = 0; j < ew_chain_tile / ew_warp; ++j) {
            const int offset = lane + ew_warp * j;
            sum += a[base + offset] * tile[offset];
        }
        __syncwarp();
        if (more) {
            for (int v = 0; v < 2; ++v) {
                raw[v] = ahead[v];
            }
        }
        base = next;
    }
    for (int index = base + lane; index < count; index += ew_warp) {
        const float weight = static_cast<float>(b[index]) *
                             __half2float(scales[index / hyper_hc8_block]);
        sum += a[index] * weight;
    }
    return sum;
}

// Sum held by the 32 lanes of one warp.
__device__ __forceinline__ float ew_warp_sum(float value) {
    for (int offset = ew_warp / 2; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

// Block-wide sum. Every thread of the block must reach both barriers, so this
// is only valid when the whole block executes it unconditionally.
__device__ __forceinline__ float ew_block_sum(float value, float *scratch) {
    const int lanes = static_cast<int>(blockDim.x);
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const int warps = lanes / ew_warp;
    assert(lanes % ew_warp == 0);
    assert(warps <= ew_warps);

    value = ew_warp_sum(value);
    if (lane == 0) {
        scratch[warp] = value;
    }
    __syncthreads();
    value = (warp == 0 && lane < warps) ? scratch[lane] : 0.0f;
    if (warp == 0) {
        value = ew_warp_sum(value);
        if (lane == 0) {
            scratch[warps] = value;
        }
    }
    __syncthreads();
    return scratch[warps];
}

// True when `(value, index)` outranks `(other_value, other_index)`: the larger
// value wins and an exact tie goes to the lower index, which makes the winner a
// function of the input alone.
__device__ __forceinline__ bool ew_outranks(float value, int index,
                                            float other_value,
                                            int other_index) {
    if (value > other_value) {
        return true;
    } else {
        if (value < other_value) {
            return false;
        } else {
            return index < other_index;
        }
    }
}

// Block-wide argmax over `(value, index)` pairs. `index_shared` and
// `value_shared` hold one slot per thread of the block.
__device__ __forceinline__ void ew_block_argmax(float value, int index,
                                               float *value_shared,
                                               int *index_shared,
                                               float *out_value,
                                               int *out_index) {
    const int lanes = static_cast<int>(blockDim.x);
    // The winner is read from slot 0 after the last barrier, so a second call
    // must not overwrite slot 0 before every thread has read it: the leading
    // barrier orders this call's writes after the previous call's reads.
    __syncthreads();
    value_shared[threadIdx.x] = value;
    index_shared[threadIdx.x] = index;
    __syncthreads();
    for (int stride = lanes / 2; stride >= 1; stride /= 2) {
        if (static_cast<int>(threadIdx.x) < stride) {
            const int other = static_cast<int>(threadIdx.x) + stride;
            const bool wins = ew_outranks(value_shared[other],
                                          index_shared[other],
                                          value_shared[threadIdx.x],
                                          index_shared[threadIdx.x]);
            if (wins) {
                value_shared[threadIdx.x] = value_shared[other];
                index_shared[threadIdx.x] = index_shared[other];
            }
        }
        __syncthreads();
    }
    *out_value = value_shared[0];
    *out_index = index_shared[0];
}

// `x * rsqrt(mean(x^2) + eps) * (1 + w)` over groups of `group` columns.
//
// This is `ops.rmsnorm` with `group_size` set: the HC stream normalises each
// 2560-dim group of the 10240-dim vector, and the weight is full width.
// `out_bf16` is the same value rounded to bf16, when the caller's next kernel
// reads that word instead of launching `model_cast_f32_bf16` over `out`: the
// indexed attention's q and k norms feed `rope_apply_rotary` through a cast of
// their own, and the bf16 word of an f32 value it already holds in a register is
// the word the cast kernel writes (`__float2bfloat16_rn`, round to nearest
// even). Null writes nothing.
// One block's work of `ew_rmsnorm_grouped`: the `group`-wide norm of block
// `block` of the `[rows][columns]` row set. `ew_rmsnorm_grouped` is the launch
// that runs only this; `ew_rmsnorm_grouped_pair` runs it for two tensors from
// one grid, so a word is the word of the two-launch form by construction.
__device__ __forceinline__ void ew_rmsnorm_grouped_block(
    const float *__restrict__ x,
    const float *__restrict__ weight,
    float *__restrict__ out,
    __nv_bfloat16 *__restrict__ out_bf16, int rows, int columns, int group,
    float eps, int block, float *shared) {
    assert(group > 0);
    assert(columns % group == 0);

    const int groups = columns / group;
    const int row = block / groups;
    const int within = block - row * groups;
    assert(row < rows);

    const long start =
        static_cast<long>(row) * columns + static_cast<long>(within) * group;
    const long weight_start = static_cast<long>(within) * group;
    float sum_squares = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < group; i += ew_threads) {
        const float value = x[start + i];
        sum_squares += value * value;
    }
    const float total = ew_block_sum(sum_squares, shared);
    const float mean = total / static_cast<float>(group);
    const float scale = 1.0f / sqrtf(mean + eps);
    for (int i = static_cast<int>(threadIdx.x); i < group; i += ew_threads) {
        const long index = start + i;
        const float value = x[index] * scale * (1.0f + weight[weight_start + i]);
        out[index] = value;
        if (out_bf16 != nullptr) {
            out_bf16[index] = __float2bfloat16_rn(value);
        }
    }
}

extern "C" __global__ void __launch_bounds__(ew_threads)
ew_rmsnorm_grouped(const float *__restrict__ x,
                   const float *__restrict__ weight,
                   float *__restrict__ out,
                   __nv_bfloat16 *__restrict__ out_bf16, int rows, int columns,
                   int group, float eps) {
    extern __shared__ float shared[];
    ew_rmsnorm_grouped_block(x, weight, out, out_bf16, rows, columns, group,
                             eps, static_cast<int>(blockIdx.x), shared);
}

// Two tensors' grouped norms in one launch: the indexed attention's query norm
// and its key norm, which the decode step issued as two launches of a 24-block
// and a 2-block grid. `first_blocks` blocks are the first tensor's, the rest the
// second's, and each block is `ew_rmsnorm_grouped_block`'s own body.
extern "C" __global__ void __launch_bounds__(ew_threads)
ew_rmsnorm_grouped_pair(const float *__restrict__ first_x,
                        const float *__restrict__ first_weight,
                        float *__restrict__ first_out,
                        __nv_bfloat16 *__restrict__ first_out_bf16,
                        int first_rows, int first_columns, int first_group,
                        const float *__restrict__ second_x,
                        const float *__restrict__ second_weight,
                        float *__restrict__ second_out,
                        __nv_bfloat16 *__restrict__ second_out_bf16,
                        int second_rows, int second_columns, int second_group,
                        float eps) {
    extern __shared__ float shared[];
    assert(first_group > 0 and second_group > 0);
    assert(first_columns % first_group == 0);
    assert(second_columns % second_group == 0);
    const int first_blocks = first_rows * (first_columns / first_group);
    const int block = static_cast<int>(blockIdx.x);
    if (block < first_blocks) {
        ew_rmsnorm_grouped_block(first_x, first_weight, first_out,
                                 first_out_bf16, first_rows, first_columns,
                                 first_group, eps, block, shared);
        return;
    }
    ew_rmsnorm_grouped_block(second_x, second_weight, second_out,
                             second_out_bf16, second_rows, second_columns,
                             second_group, eps, block - first_blocks, shared);
}

// The same norm with bf16 operands and a bf16 result.
//
// The reduction is f32 (the reference upcasts before `pow(2).mean()`), the
// weight stays f32 because the loader hands the norm a dequantised vector, and
// the single rounding is the store, which is what
// `elementwise.zig`'s half-ulp gate measures.
extern "C" __global__ void __launch_bounds__(ew_threads)
ew_rmsnorm_grouped_bf16(const __nv_bfloat16 *__restrict__ x,
                        const float *__restrict__ weight,
                        __nv_bfloat16 *__restrict__ out, int rows, int columns,
                        int group, float eps) {
    extern __shared__ float shared[];
    assert(group > 0);
    assert(columns % group == 0);

    const int groups = columns / group;
    const int block = static_cast<int>(blockIdx.x);
    const int row = block / groups;
    const int within = block - row * groups;
    assert(row < rows);

    const long start =
        static_cast<long>(row) * columns + static_cast<long>(within) * group;
    const long weight_start = static_cast<long>(within) * group;
    float sum_squares = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < group; i += ew_threads) {
        const float value = __bfloat162float(x[start + i]);
        sum_squares += value * value;
    }
    const float total = ew_block_sum(sum_squares, shared);
    const float mean = total / static_cast<float>(group);
    const float scale = 1.0f / sqrtf(mean + eps);
    for (int i = static_cast<int>(threadIdx.x); i < group; i += ew_threads) {
        const long index = start + i;
        const float value = __bfloat162float(x[index]);
        const float scaled = value * scale * (1.0f + weight[weight_start + i]);
        out[index] = __float2bfloat16(scaled);
    }
}

// `(w * (x * rsqrt(mean(x^2) + eps))) * act(z)` over one whole row.
//
// The product order is `ops.rmsnorm_gated`'s: the weight multiplies the
// normalised value first, then the gate. The gate activation is the
// checkpoint's `output_gate_type`.
extern "C" __global__ void __launch_bounds__(ew_threads)
ew_rmsnorm_gated(const float *__restrict__ x, const float *__restrict__ z,
                 const float *__restrict__ weight, float *__restrict__ out,
                 int rows, int columns, float eps, int activation) {
    extern __shared__ float shared[];
    assert(activation >= activation_none);
    assert(activation <= activation_sigmoid);

    const int row = static_cast<int>(blockIdx.x);
    assert(row < rows);

    const long start = static_cast<long>(row) * columns;
    float sum_squares = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < columns; i += ew_threads) {
        const float value = x[start + i];
        sum_squares += value * value;
    }
    const float total = ew_block_sum(sum_squares, shared);
    const float mean = total / static_cast<float>(columns);
    const float scale = 1.0f / sqrtf(mean + eps);
    for (int i = static_cast<int>(threadIdx.x); i < columns; i += ew_threads) {
        const long index = start + i;
        const float gated = ew_activate(z[index], activation);
        out[index] = (weight[i] * (x[index] * scale)) * gated;
    }
}

// Which position grid drives frequency `index` of the recomposition.
//
// `ref/rope.zig` `mrope_grid` defines this: lane 1 of every triple reads the
// height grid while the lane is inside `section_h * 3`, lane 2 reads the width
// grid, and every other lane keeps the temporal grid. The width grid is applied
// last, so it wins any overlap.
__device__ __forceinline__ int ew_rope_grid(int index, int section_h,
                                           int section_w) {
    assert(index >= 0);
    assert(section_h >= 0);

    int grid = 0;
    if (index % 3 == 1 && index < section_h * 3) {
        grid = 1;
    }
    if (index % 3 == 2 && index < section_w * 3) {
        grid = 2;
    }
    assert(grid <= 2);
    return grid;
}

// Builds the `[tokens][2 * frequency_count]` cos/sin tables.
//
// The frequency table itself is a host-side constant of the model (computed
// once from `rope_theta` by `rope.inv_freq_init`), so it arrives already built:
// re-deriving it on device would spend a `powf` per lane and could not be made
// bit-identical to the oracle anyway.
extern "C" __global__ void __launch_bounds__(ew_threads)
ew_rope_build_tables(const int *__restrict__ positions_t,
                     const int *__restrict__ positions_h,
                     const int *__restrict__ positions_w, int tokens,
                     const float *__restrict__ frequencies,
                     int frequency_count, int section_h, int section_w,
                     float *__restrict__ cos_out, float *__restrict__ sin_out) {
    assert(frequency_count > 0);
    assert(tokens > 0);

    const int token = static_cast<int>(blockIdx.x);
    assert(token < tokens);
    const long row = static_cast<long>(token) * 2 * frequency_count;
    for (int i = static_cast<int>(threadIdx.x); i < frequency_count;
         i += ew_threads) {
        const int grid = ew_rope_grid(i, section_h, section_w);
        const int *positions = positions_t;
        if (grid == 1) {
            positions = positions_h;
        }
        if (grid == 2) {
            positions = positions_w;
        }
        const float angle =
            static_cast<float>(positions[token]) * frequencies[i];
        const float cosine = cosf(angle);
        const float sine = sinf(angle);
        cos_out[row + i] = cosine;
        cos_out[row + i + frequency_count] = cosine;
        sin_out[row + i] = sine;
        sin_out[row + i + frequency_count] = sine;
    }
}

// Rotates the first `rotated` dims of one head in place.
//
// `rope.apply` is `rotate_half`: the block is split in two halves and the low
// half reads `cos[j]`/`sin[j]` while the high half reads the mirrored lanes.
// The dims past `rotated` are never touched, which is what makes the untouched
// tail bit-identical to the input rather than merely close.
__device__ __forceinline__ void ew_rope_rotate_head(float *head,
                                                    const float *cos_row,
                                                    const float *sin_row,
                                                    int rotated) {
    assert(rotated > 0);
    assert(rotated % 2 == 0);

    const int half = rotated / 2;
    for (int j = static_cast<int>(threadIdx.x); j < half;
         j += static_cast<int>(blockDim.x)) {
        const float low = head[j];
        const float high = head[j + half];
        head[j] = low * cos_row[j] - high * sin_row[j];
        head[j + half] = high * cos_row[j + half] + low * sin_row[j + half];
    }
}

// Rotates every head of a `[tokens][heads][head_dim]` tensor in place.
__device__ __forceinline__ void ew_rope_apply_tensor(
    float *data, const float *cos, const float *sin, int tokens, int heads,
    int head_dim, int rotated) {
    assert(rotated <= head_dim);
    assert(heads > 0);

    // Token on the x axis: `gridDim.y` stops at 65535, and a prefill chunk can
    // be longer than that at this model's 262144-token context.
    const int token = static_cast<int>(blockIdx.x);
    const int head_index = static_cast<int>(blockIdx.y);
    assert(token < tokens);
    assert(head_index < heads);
    const long offset =
        (static_cast<long>(token) * heads + head_index) * head_dim;
    const long table = static_cast<long>(token) * rotated;
    ew_rope_rotate_head(data + offset, cos + table, sin + table, rotated);
}

// Query and key in one launch: the attention layers rotate both.
extern "C" __global__ void __launch_bounds__(rope_threads)
ew_rope_apply_qk(float *__restrict__ q, float *__restrict__ k,
                 const float *__restrict__ cos, const float *__restrict__ sin,
                 int tokens, int heads, int head_dim, int rotated) {
    assert(k != nullptr);
    assert(rotated > 0);
    ew_rope_apply_tensor(q, cos, sin, tokens, heads, head_dim, rotated);
    ew_rope_apply_tensor(k, cos, sin, tokens, heads, head_dim, rotated);
}

// The query-only variant the indexer needs: its keys are pooled and unrotated.
extern "C" __global__ void __launch_bounds__(rope_threads)
ew_rope_apply_q(float *__restrict__ q, const float *__restrict__ cos,
                const float *__restrict__ sin, int tokens, int heads,
                int head_dim, int rotated) {
    assert(q != nullptr);
    assert(rotated > 0);
    ew_rope_apply_tensor(q, cos, sin, tokens, heads, head_dim, rotated);
}

// The dot `a . b` in exactly the order `ew_hyper_mix_body` accumulates it: lane
// `l` adds `a[l] * b[l]`, `a[l + 32] * b[l + 32]`, ... in increasing index, and
// the caller reduces the lanes with `ew_warp_sum`.
//
// Written the obvious way, the loop hands the warp 64 bytes of weights per step
// — one 2-byte load per lane — so a lane has one pair of loads in flight and the
// two mix matrices ran at 76-90 % of the byte roofline. Here a lane loads 32
// consecutive weights as four 16-byte reads, stages the step through shared
// memory and has the next step's reads already in flight, and the accumulation
// order is unchanged: the products are the same products over the same weights
// and `sum` receives them in the same sequence, so the result is bit-identical.
// `tile` is `ew_chain_tile_floats` floats of this warp's own.
//
// `count` below one tile, or a `count` that is not a whole number of tiles,
// falls back to the element-at-a-time form in the same order.
__device__ __forceinline__ float ew_chain_dot_bf16(
    const float *__restrict__ a, const __nv_bfloat16 *__restrict__ b,
    float *tile, int count) {
    assert(a != nullptr);
    assert(b != nullptr);
    assert(count > 0);

    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    float sum = 0.0f;
    int base = 0;
    uint4 raw[ew_chain_vectors];
    uint4 ahead[ew_chain_vectors];
    const bool staged = base + ew_chain_tile <= count;
    if (staged) {
        ew_chain_load(b, base, lane, raw);
    }
    while (base + ew_chain_tile <= count) {
        const int next = base + ew_chain_tile;
        const bool more = next + ew_chain_tile <= count;
        if (more) {
            ew_chain_load(b, next, lane, ahead);
        }
        ew_chain_stage(raw, lane, tile);
        __syncwarp();
        for (int j = 0; j < ew_chain_tile / ew_warp; ++j) {
            const int offset = lane + ew_warp * j;
            sum += a[base + offset] * tile[offset];
        }
        __syncwarp();
        if (more) {
            for (int v = 0; v < ew_chain_vectors; ++v) {
                raw[v] = ahead[v];
            }
        }
        base = next;
    }
    for (int index = base + lane; index < count; index += ew_warp) {
        sum += a[index] * __bfloat162float(b[index]);
    }
    return sum;
}

// Weight element of the hyper-connection kernel: the fixture uploads f32, the
// real checkpoint stores bf16 and the mix reads it where it lies. One body for
// both dtypes, so the arithmetic has one spelling.
__device__ __forceinline__ float ew_hc_weight(float value) { return value; }

__device__ __forceinline__ float ew_hc_weight(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

// One hyper-connection block for every token: the grouped norm of the
// `streams * hidden` stream, the low-rank sigmoid mix, the weighted mean of the
// streams, and — when `inject_weight` is given — the per-stream injection
// weights. `hc.forward` with `use_combine = false` is the same launch with a
// null `inject_weight`, which is why the final mixer needs no second kernel.
//
// Shared memory holds the normalised row, the sigmoid mix weights it produces
// and the low-rank vector between them; at the production shape that is
// 2 * 10240 + 320 floats = 83 KiB, so the launcher opts in to >48 KiB.
template <typename Weight>
__device__ __forceinline__ void ew_hyper_mix_body(
    const float *__restrict__ hyper_input, const Weight *__restrict__ norm_weight,
    const Weight *__restrict__ mix_down, const Weight *__restrict__ mix_up,
    const Weight *__restrict__ inject_weight, float *__restrict__ mixed,
    float *__restrict__ injection, int tokens, int hidden, int streams,
    int lowrank, float eps) {
    extern __shared__ float shared[];
    assert(hidden > 0);
    assert(streams > 0);

    const int hyper = streams * hidden;
    float *normed = shared;
    float *mix_weight = normed + hyper;
    float *lowrank_values = mix_weight + hyper;
    float *scratch = lowrank_values + lowrank;
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const float divisor = static_cast<float>(streams);
    const int token = static_cast<int>(blockIdx.x);
    assert(token < tokens);

    const float *row = hyper_input + static_cast<long>(token) * hyper;
    for (int group_index = 0; group_index < streams; ++group_index) {
        const long start = static_cast<long>(group_index) * hidden;
        float sum_squares = 0.0f;
        for (int i = static_cast<int>(threadIdx.x); i < hidden;
             i += ew_threads) {
            const float value = row[start + i];
            sum_squares += value * value;
        }
        const float total = ew_block_sum(sum_squares, scratch);
        const float mean = total / static_cast<float>(hidden);
        const float scale = 1.0f / sqrtf(mean + eps);
        for (int i = static_cast<int>(threadIdx.x); i < hidden;
             i += ew_threads) {
            const long index = start + i;
            normed[index] = row[index] * scale *
                            (1.0f + ew_hc_weight(norm_weight[index]));
        }
    }
    __syncthreads();

    for (int output = warp; output < lowrank; output += ew_warps) {
        float sum = 0.0f;
        for (int i = lane; i < hyper; i += ew_warp) {
            sum += normed[i] *
                   ew_hc_weight(mix_down[static_cast<long>(output) * hyper + i]);
        }
        sum = ew_warp_sum(sum);
        if (lane == 0) {
            lowrank_values[output] =
                ew_activate(sum / divisor, activation_silu);
        }
    }
    __syncthreads();

    for (int output = warp; output < hyper; output += ew_warps) {
        float sum = 0.0f;
        for (int i = lane; i < lowrank; i += ew_warp) {
            sum += lowrank_values[i] *
                   ew_hc_weight(
                       mix_up[static_cast<long>(output) * lowrank + i]);
        }
        sum = ew_warp_sum(sum);
        if (lane == 0) {
            mix_weight[output] = ew_sigmoid(sum);
        }
    }
    __syncthreads();

    for (int h = static_cast<int>(threadIdx.x); h < hidden; h += ew_threads) {
        float total = 0.0f;
        for (int c = 0; c < streams; ++c) {
            const long index = static_cast<long>(c) * hidden + h;
            total += mix_weight[index] * normed[index];
        }
        mixed[static_cast<long>(token) * hidden + h] = total / divisor;
    }

    if (inject_weight != nullptr) {
        assert(injection != nullptr);
        for (int c = warp; c < streams; c += ew_warps) {
            float sum = 0.0f;
            for (int i = lane; i < hyper; i += ew_warp) {
                sum += normed[i] *
                       ew_hc_weight(
                           inject_weight[static_cast<long>(c) * hyper + i]);
            }
            sum = ew_warp_sum(sum);
            if (lane == 0) {
                injection[static_cast<long>(token) * streams + c] =
                    2.0f * ew_sigmoid(sum / divisor);
            }
        }
    }
}

// The f32 fixture's weights.
extern "C" __global__ void __launch_bounds__(ew_threads)
ew_hyper_mix(const float *__restrict__ hyper_input,
             const float *__restrict__ norm_weight,
             const float *__restrict__ mix_down,
             const float *__restrict__ mix_up,
             const float *__restrict__ inject_weight, float *__restrict__ mixed,
             float *__restrict__ injection, int tokens, int hidden, int streams,
             int lowrank, float eps) {
    ew_hyper_mix_body(hyper_input, norm_weight, mix_down, mix_up, inject_weight,
                      mixed, injection, tokens, hidden, streams, lowrank, eps);
}

// The real checkpoint's bf16 weights, read where they lie: no f32 copy of
// 1.27 GB of hyper-connection weights, and the widening is the kernel's. The
// activation stream stays f32 — it is the forward's residual, not a weight.
extern "C" __global__ void __launch_bounds__(ew_threads)
ew_hyper_mix_bf16(const float *__restrict__ hyper_input,
                  const __nv_bfloat16 *__restrict__ norm_weight,
                  const __nv_bfloat16 *__restrict__ mix_down,
                  const __nv_bfloat16 *__restrict__ mix_up,
                  const __nv_bfloat16 *__restrict__ inject_weight,
                  float *__restrict__ mixed, float *__restrict__ injection,
                  int tokens, int hidden, int streams, int lowrank,
                  float eps) {
    ew_hyper_mix_body(hyper_input, norm_weight, mix_down, mix_up, inject_weight,
                      mixed, injection, tokens, hidden, streams, lowrank, eps);
}

// The prefill shape of the same block: `hc_tile_tokens` tokens per block, so a
// weight tile fetched once is multiplied against eight tokens instead of one.
//
// The fused kernel is one block per token (grid `tokens x 1`), which makes it a
// GEMV: every block re-reads both mix matrices — 13.1 MB of bf16 weights per
// token — and at chunk 4,096 that is 5.2 TB per forward, i.e. 12.2 s of DRAM
// time, which is what it measures. Here a block owns eight tokens and the
// weights are read once per eight, and the dot is a register tile: each warp
// holds `hc_tile_rows` output rows by `hc_tile_tokens` tokens of accumulators
// and streams `hyper` past them.
//
// The arithmetic of one output is the fused kernel's own: lane `l` accumulates
// the elements `l, l + 32, l + 64, ...` of the dot in increasing order and the
// lanes are then reduced by `ew_warp_sum`, exactly as `ew_hyper_mix_body` does.
// Tiling the token dimension only changes *which* block computes an output and
// how many outputs one weight fetch serves, so every output is bit-identical
// and the test beside `launchHyperMixTiled` asserts it rather than assuming it.
// The one structural difference is that the normalised stream is not stored:
// `(x * scale) * (1 + weight)` is recomputed where the dot reads it, from the
// same three factors in the same order, which is the same f32 value.
//
// Every geometry constant below is asserted on the host before the launch.
static constexpr int hc_tile_tokens = 8;
static constexpr int hc_tile_rows = 8;
static constexpr int hc_tile_up_rows = 4;
// Columns of `hidden` one `up` block owns, across every stream: the sigmoid mix
// weights of one `mixed` column are computed in the block that reduces them.
static constexpr int hc_window = 2 * hc_tile_up_rows;
static constexpr int hc_tile_k = 256;

// Stages `hc_tile_k` elements of the block's tokens into shared memory, widened
// and normalised as `ew_hyper_mix_body` writes them: `(x * scale) * (1 + w)`.
// `hidden % hc_tile_k == 0`, so a chunk never straddles two streams and the
// scale of the whole chunk is one entry of `scales`.
__device__ __forceinline__ void ew_hc_stage(
    const float *__restrict__ hyper_input, const float *__restrict__ gain,
    const float *__restrict__ scales, float *__restrict__ a_tile, int base,
    int live, int hyper, int hidden, int kc, int streams) {
    assert(hidden % hc_tile_k == 0);
    assert(hc_tile_k % ew_threads == 0);

    const int stream = kc / hidden;
    assert(stream < streams);
    for (int index = static_cast<int>(threadIdx.x);
         index < hc_tile_tokens * hc_tile_k; index += ew_threads) {
        const int token = index / hc_tile_k;
        const int offset = index % hc_tile_k;
        const long column = static_cast<long>(kc) + offset;
        float value = 0.0f;
        if (token < live) {
            value = hyper_input[static_cast<long>(base + token) * hyper + column];
            value = (value * scales[token * streams + stream]) * gain[column];
        }
        a_tile[index] = value;
    }
}

extern "C" __global__ void __launch_bounds__(ew_threads)
ew_hyper_mix_bf16_tiled(const float *__restrict__ hyper_input,
                        const __nv_bfloat16 *__restrict__ norm_weight,
                        const __nv_bfloat16 *__restrict__ mix_down,
                        const __nv_bfloat16 *__restrict__ mix_up,
                        const __nv_bfloat16 *__restrict__ inject_weight,
                        float *__restrict__ mixed,
                        float *__restrict__ injection, int tokens, int hidden,
                        int streams, int lowrank, float eps) {
    extern __shared__ float shared[];
    assert(hidden > 0);
    assert(streams > 0);
    assert(hidden % hc_tile_k == 0);
    assert(hidden % hc_window == 0);
    assert(lowrank % ew_warp == 0);
    assert(lowrank % (ew_warps * hc_tile_rows) == 0);
    assert(streams * hc_window == ew_warps * hc_tile_up_rows);

    const int hyper = streams * hidden;
    const int window_tile = streams * hc_window;
    float *gain = shared;
    float *scales = gain + hyper;
    float *mixv = scales + hc_tile_tokens * streams;
    float *window = mixv + hc_tile_tokens * lowrank;
    float *a_tile = window + hc_tile_tokens * window_tile;
    float *red = a_tile + hc_tile_tokens * hc_tile_k;

    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const int base = static_cast<int>(blockIdx.x) * hc_tile_tokens;
    const int live = ew_min_int(hc_tile_tokens, tokens - base);
    const float divisor = static_cast<float>(streams);
    assert(live > 0);
    assert(base + live <= tokens);

    // The per-element factor of the norm, which no token changes: one fetch of
    // the hyper block's 20 KB norm weight per block instead of one per token.
    for (int i = static_cast<int>(threadIdx.x); i < hyper; i += ew_threads) {
        gain[i] = 1.0f + ew_hc_weight(norm_weight[i]);
    }

    // One scale per stream of each token, the fused block's own reduction: the
    // same `hidden`-strided sum over the same `ew_threads` threads and the same
    // `ew_block_sum` tree.
    for (int stream = 0; stream < streams; ++stream) {
        for (int token = 0; token < live; ++token) {
            float sum_squares = 0.0f;
            // `ew_block_sum` is reached by every thread either way: only the
            // dead rows' reads are skipped, and their scale is never used.
            if (token < live) {
                const float *row = hyper_input +
                                   static_cast<long>(base + token) * hyper +
                                   static_cast<long>(stream) * hidden;
                for (int i = static_cast<int>(threadIdx.x); i < hidden;
                     i += ew_threads) {
                    const float value = row[i];
                    sum_squares += value * value;
                }
            }
            const float total = ew_block_sum(sum_squares, red);
            const float mean = total / static_cast<float>(hidden);
            if (threadIdx.x == 0) {
                scales[token * streams + stream] =
                    1.0f / sqrtf(mean + eps);
            }
        }
    }
    __syncthreads();

    // `down`: `lowrank` output rows, `hc_tile_rows` per warp, each a dot over
    // the whole normalised stream. The weight rows of a pass are fetched once
    // and multiplied against all `hc_tile_tokens` tokens of the block.
    const int rows_per_pass = ew_warps * hc_tile_rows;
    for (int pass = 0; pass < lowrank / rows_per_pass; ++pass) {
        const int row0 = pass * rows_per_pass + warp * hc_tile_rows;
        float sum[hc_tile_rows][hc_tile_tokens];
#pragma unroll
        for (int r = 0; r < hc_tile_rows; ++r) {
#pragma unroll
            for (int t = 0; t < hc_tile_tokens; ++t) {
                sum[r][t] = 0.0f;
            }
        }
        for (int kc = 0; kc < hyper; kc += hc_tile_k) {
            __syncthreads();
            ew_hc_stage(hyper_input, gain, scales, a_tile, base, live, hyper,
                        hidden, kc, streams);
            __syncthreads();
            assert(hc_tile_k % ew_warp == 0);
            // Unrolled: one iteration is 16 loads and 64 fused multiply-adds,
            // so a rolled loop pays the whole L2 latency of its eight weight
            // rows once per 64 FMAs and no warp can hide it. The unrolled body
            // issues the loads of every step before the first add, and the
            // accumulation order of every output is the rolled one.
#pragma unroll
            for (int j = 0; j < hc_tile_k / ew_warp; ++j) {
                const int i = j * ew_warp + lane;
                float a[hc_tile_tokens];
                float b[hc_tile_rows];
#pragma unroll
                for (int t = 0; t < hc_tile_tokens; ++t) {
                    a[t] = a_tile[t * hc_tile_k + i];
                }
#pragma unroll
                for (int r = 0; r < hc_tile_rows; ++r) {
                    b[r] = ew_hc_weight(
                        mix_down[static_cast<long>(row0 + r) * hyper + kc + i]);
                }
#pragma unroll
                for (int r = 0; r < hc_tile_rows; ++r) {
#pragma unroll
                    for (int t = 0; t < hc_tile_tokens; ++t) {
                        sum[r][t] += a[t] * b[r];
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < hc_tile_rows; ++r) {
#pragma unroll
            for (int t = 0; t < hc_tile_tokens; ++t) {
                const float reduced = ew_warp_sum(sum[r][t]);
                if (lane == 0 && t < live) {
                    mixv[t * lowrank + row0 + r] =
                        ew_activate(reduced / divisor, activation_silu);
                }
            }
        }
    }
    __syncthreads();

    // `up` and the mixed mean, fused by column: this block owns `hc_window`
    // columns of `hidden` in every stream, which is the set of sigmoid mix
    // weights one `mixed` column reduces, so the low-rank output never reaches
    // global memory.
    const int warps_per_stream = ew_warps / streams;
    assert(warps_per_stream * hc_tile_up_rows == hc_window);
    const int column_stream = warp / warps_per_stream;
    const int column_first = (warp % warps_per_stream) * hc_tile_up_rows;
    for (int h0 = 0; h0 < hidden; h0 += hc_window) {
        float sum[hc_tile_up_rows][hc_tile_tokens];
#pragma unroll
        for (int r = 0; r < hc_tile_up_rows; ++r) {
#pragma unroll
            for (int t = 0; t < hc_tile_tokens; ++t) {
                sum[r][t] = 0.0f;
            }
        }
#pragma unroll
        for (int j = 0; j < lowrank / ew_warp; ++j) {
            const int i = j * ew_warp + lane;
            float a[hc_tile_tokens];
            float b[hc_tile_up_rows];
#pragma unroll
            for (int t = 0; t < hc_tile_tokens; ++t) {
                a[t] = mixv[t * lowrank + i];
            }
#pragma unroll
            for (int r = 0; r < hc_tile_up_rows; ++r) {
                const int row = column_stream * hidden + h0 + column_first + r;
                b[r] = ew_hc_weight(mix_up[static_cast<long>(row) * lowrank + i]);
            }
#pragma unroll
            for (int r = 0; r < hc_tile_up_rows; ++r) {
#pragma unroll
                for (int t = 0; t < hc_tile_tokens; ++t) {
                    sum[r][t] += a[t] * b[r];
                }
            }
        }
#pragma unroll
        for (int r = 0; r < hc_tile_up_rows; ++r) {
#pragma unroll
            for (int t = 0; t < hc_tile_tokens; ++t) {
                const float reduced = ew_warp_sum(sum[r][t]);
                if (lane == 0 && t < live) {
                    window[t * window_tile + column_stream * hc_window +
                           column_first + r] = ew_sigmoid(reduced);
                }
            }
        }
        __syncthreads();
        for (int index = static_cast<int>(threadIdx.x);
             index < hc_tile_tokens * hc_window; index += ew_threads) {
            const int token = index / hc_window;
            const int column = index % hc_window;
            if (token < live) {
                float total = 0.0f;
                for (int stream = 0; stream < streams; ++stream) {
                    const long g = static_cast<long>(stream) * hidden + h0 + column;
                    const float normed =
                        hyper_input[static_cast<long>(base + token) * hyper + g] *
                        scales[token * streams + stream] * gain[g];
                    total += window[token * window_tile + stream * hc_window +
                                    column] *
                             normed;
                }
                mixed[static_cast<long>(base + token) * hidden + h0 + column] =
                    total / divisor;
            }
        }
        __syncthreads();
    }

    // The per-stream injection weights: four dots over the same normalised
    // stream, one warp each. Its own pass, because its output rows belong to a
    // different matrix and its epilogue is `2 * sigmoid`, not `silu`.
    if (inject_weight != nullptr) {
        assert(injection != nullptr);
        float sum[hc_tile_tokens];
#pragma unroll
        for (int t = 0; t < hc_tile_tokens; ++t) {
            sum[t] = 0.0f;
        }
        for (int kc = 0; kc < hyper; kc += hc_tile_k) {
            __syncthreads();
            ew_hc_stage(hyper_input, gain, scales, a_tile, base, live, hyper,
                        hidden, kc, streams);
            __syncthreads();
            if (warp < streams) {
#pragma unroll
                for (int j = 0; j < hc_tile_k / ew_warp; ++j) {
                    const int i = j * ew_warp + lane;
                    const float w = ew_hc_weight(
                        inject_weight[static_cast<long>(warp) * hyper + kc + i]);
#pragma unroll
                    for (int t = 0; t < hc_tile_tokens; ++t) {
                        sum[t] += a_tile[t * hc_tile_k + i] * w;
                    }
                }
            }
        }
        if (warp < streams) {
#pragma unroll
            for (int t = 0; t < hc_tile_tokens; ++t) {
                const float reduced = ew_warp_sum(sum[t]);
                if (lane == 0 && t < live) {
                    injection[static_cast<long>(base + t) * streams + warp] =
                        2.0f * ew_sigmoid(reduced / divisor);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The GEMM form of the same block: both mix matrices in shared memory, a
// register tile of `hg_rows_per_warp` x `hg_tokens_per_warp` accumulators per
// warp, and `hg_tokens` tokens per block.
//
// What it fixes, measured: `ew_hyper_mix_bf16_tiled` re-reads its 13.1 MB of
// mix weights once per block (512 blocks at chunk 4,096 = 6.76 GB of logical
// weight traffic for a 13.2 MB working set) and takes those weights **from
// global memory** in the innermost loop, so every one of its 64 fused
// multiply-adds waits on an L2 round trip. It measured 1.00 TFLOP/s of a 23.7
// TFLOP/s f32 FFMA peak, 27.4 % of the prefill's device time.
//
// Here the weight rows the block needs are copied to shared **once per k
// chunk** and read from there, and the warp's rows are shared by the block's
// `hg_token_warps` token groups, so a fetched weight row serves twice as many
// tokens. The activation tile is staged the same way, and the block owns
// `hg_tokens` tokens instead of eight.
//
// The arithmetic does not change. Every output is still one warp's lane-strided
// partial sums over the same products in the same ascending order, reduced by
// the same `ew_warp_sum` — which is exactly how `ew_hyper_mix_bf16_tiled` and
// `ew_hyper_mix_body` compute it. Only *which thread* holds a partial sum and
// *where* a weight is read from change, so the result is bit-identical rather
// than merely within an f32-accumulation bound; the test beside
// `launchHyperMixGemm` asserts that byte for byte.
//
// Geometry. `ew_threads` threads: `hg_row_warps` warps on the output rows and
// `hg_token_warps` on the tokens, so one pass covers `hg_rows_per_pass` output
// rows for `hg_tokens` tokens. Production: 32 rows x 16 tokens, 8x8
// accumulators per thread, 34 KiB of shared, two blocks per SM (the SM has
// 100 KiB, which is why the tiled block's 60 KiB leaves it one).
static constexpr int hg_row_warps = 4;
static constexpr int hg_token_warps = ew_warps / hg_row_warps;
static constexpr int hg_rows_per_warp = hc_tile_rows;
static constexpr int hg_tokens_per_warp = hc_tile_tokens;
static constexpr int hg_rows_per_pass = hg_row_warps * hg_rows_per_warp;
static constexpr int hg_tokens = hg_token_warps * hg_tokens_per_warp;
// Contraction depth of one shared-memory stage, in elements. A multiple of the
// warp width, so a lane's partial sums keep the stride-`ew_warp` order, and it
// divides both `hidden` and `lowrank`, so no stage straddles two residual
// streams and no stage runs off the end of a weight row. The checkpoint's
// `lowrank` is 320: a stage of 128 would leave a 64-column tail that reads a
// mix row's successor and accumulates its products, which is why this is 64
// and the kernel asserts the division.
static constexpr int hg_tile_k = 64;
// Columns of `hidden` one row warp owns in the `up` phase. `up`'s output rows
// are `[stream][hidden]`, so one row group per stream covers `streams *
// hg_up_window == hg_rows_per_pass` rows and the mean over the streams of a
// column is computed where every one of them is already resident.
static constexpr int hg_up_window = hg_rows_per_warp;

static_assert(hg_row_warps * hg_token_warps == ew_warps,
              "one warp per (row group, token group)");
static_assert(hg_rows_per_pass == hg_row_warps * hg_up_window,
              "one row group per stream in the `up` phase");
static_assert(hg_tile_k % ew_warp == 0, "the dot keeps its lane stride");
static_assert(hg_tile_k % 8 == 0, "16 B staging chunks");
static_assert(hg_rows_per_pass * (hg_tile_k / 8) % ew_threads == 0,
              "the weight staging is a whole number of chunks per thread");
static_assert((hg_tokens * hg_tile_k) % ew_threads == 0,
              "the activation staging is a whole number of elements per thread");

// Widens eight bf16 weights into eight f32 shared slots: one 16 B global read,
// four `__nv_bfloat162` conversions.
__device__ __forceinline__ void ew_hg_widen8(float *dst,
                                            const __nv_bfloat16 *src) {
    assert(dst != nullptr);
    assert(src != nullptr);

    uint4 raw = *reinterpret_cast<const uint4 *>(src);
    const __nv_bfloat162 *halves =
        reinterpret_cast<const __nv_bfloat162 *>(&raw);
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const float2 widened = __bfloat1622float2(halves[pair]);
        dst[2 * pair] = widened.x;
        dst[2 * pair + 1] = widened.y;
    }
}

// Stages one k chunk of the normalised activation, `hg_tokens` rows x
// `hg_tile_k` columns, widened and normalised exactly as `ew_hc_stage` writes
// it: `(x * scale) * (1 + w)`, the same three factors in the same order.
__device__ __forceinline__ void ew_hg_stage_a(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const float *__restrict__ scales, float *__restrict__ a_tile, int base,
    int hyper, int hidden, int kc, int streams) {
    assert(hidden % hg_tile_k == 0);
    assert(scales != nullptr);
    assert(kc < hyper);

    const int stream = kc / hidden;
    assert(stream < streams);
    for (int index = static_cast<int>(threadIdx.x); index < hg_tokens * hg_tile_k;
         index += ew_threads) {
        const int token = index / hg_tile_k;
        const int offset = index % hg_tile_k;
        const long column = static_cast<long>(kc) + offset;
        const float value =
            hyper_input[static_cast<long>(base + token) * hyper + column];
        const float gain = 1.0f + ew_hc_weight(norm_weight[column]);
        a_tile[index] = (value * scales[token * streams + stream]) * gain;
    }
}

// Stages `hg_rows_per_pass` consecutive weight rows x `hg_tile_k` columns,
// from row `row0` and column `kc`, widened to f32. `per_row` 16 B chunks per
// row, so the production pass is one chunk per thread.
__device__ __forceinline__ void ew_hg_stage_rows(
    const __nv_bfloat16 *__restrict__ rows, float *__restrict__ b_tile,
    int row0, int kc, int row_stride) {
    assert(rows != nullptr);
    assert(b_tile != nullptr);

    constexpr int per_row = hg_tile_k / 8;
    constexpr int chunks = hg_rows_per_pass * per_row;
    for (int chunk = static_cast<int>(threadIdx.x); chunk < chunks;
         chunk += ew_threads) {
        const int row = chunk / per_row;
        const int offset = (chunk % per_row) * 8;
        const long source =
            static_cast<long>(row0 + row) * row_stride + kc + offset;
        ew_hg_widen8(b_tile + row * hg_tile_k + offset, rows + source);
    }
}

// Stages the `up` phase's weight rows: `hg_up_window` columns of `hidden` in
// every stream, which is `hg_rows_per_pass` rows of `mix_up` spread across
// `streams` blocks of `hidden` rows. Block-uniform, so it is staged once per k
// chunk by every thread rather than once per row group.
__device__ __forceinline__ void ew_hg_stage_up(
    const __nv_bfloat16 *__restrict__ mix_up, float *__restrict__ b_tile,
    int h0, int kc, int hidden, int lowrank) {
    assert(mix_up != nullptr);
    assert(b_tile != nullptr);
    assert(h0 < hidden);

    constexpr int per_row = hg_tile_k / 8;
    constexpr int chunks = hg_rows_per_pass * per_row;
    for (int chunk = static_cast<int>(threadIdx.x); chunk < chunks;
         chunk += ew_threads) {
        const int row = chunk / per_row;
        const int offset = (chunk % per_row) * 8;
        const int stream = row / hg_up_window;
        const int column = h0 + row % hg_up_window;
        const long source =
            (static_cast<long>(stream) * hidden + column) * lowrank + kc + offset;
        ew_hg_widen8(b_tile + row * hg_tile_k + offset, mix_up + source);
    }
}

// The `down` and `injection` phases: `mix_down` and, when it is given, the
// four injection rows, over the whole normalised stream.
__device__ __forceinline__ void ew_hg_down(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mix_down,
    const __nv_bfloat16 *__restrict__ inject_weight, float *__restrict__ mixv,
    float *__restrict__ injection, float *b_tile, float *a_tile,
    const float *scales, int base, int hyper, int hidden, int streams,
    int lowrank, int row_group, int token_group) {
    assert(lowrank % hg_rows_per_pass == 0);
    assert(lowrank % hg_tile_k == 0);
    assert(mixv != nullptr);

    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int token0 = token_group * hg_tokens_per_warp;
    const float divisor = static_cast<float>(streams);
    const int passes = lowrank / hg_rows_per_pass;
    for (int pass = 0; pass < passes; ++pass) {
        const int row0 = pass * hg_rows_per_pass;
        float sum[hg_rows_per_warp][hg_tokens_per_warp];
#pragma unroll
        for (int r = 0; r < hg_rows_per_warp; ++r) {
#pragma unroll
            for (int t = 0; t < hg_tokens_per_warp; ++t) {
                sum[r][t] = 0.0f;
            }
        }
        for (int kc = 0; kc < hyper; kc += hg_tile_k) {
            __syncthreads();
            ew_hg_stage_a(hyper_input, norm_weight, scales, a_tile, base, hyper,
                          hidden, kc, streams);
            ew_hg_stage_rows(mix_down, b_tile, row0, kc, hyper);
            __syncthreads();
#pragma unroll
            for (int j = 0; j < hg_tile_k / ew_warp; ++j) {
                const int i = j * ew_warp + lane;
                float a[hg_tokens_per_warp];
                float b[hg_rows_per_warp];
#pragma unroll
                for (int t = 0; t < hg_tokens_per_warp; ++t) {
                    a[t] = a_tile[(token0 + t) * hg_tile_k + i];
                }
#pragma unroll
                for (int r = 0; r < hg_rows_per_warp; ++r) {
                    b[r] = b_tile[(row_group * hg_rows_per_warp + r) * hg_tile_k + i];
                }
#pragma unroll
                for (int r = 0; r < hg_rows_per_warp; ++r) {
#pragma unroll
                    for (int t = 0; t < hg_tokens_per_warp; ++t) {
                        sum[r][t] += a[t] * b[r];
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < hg_rows_per_warp; ++r) {
#pragma unroll
            for (int t = 0; t < hg_tokens_per_warp; ++t) {
                const float reduced = ew_warp_sum(sum[r][t]);
                if (lane == 0) {
                    mixv[(token0 + t) * lowrank + row0 + row_group *
                                                          hg_rows_per_warp +
                         r] = ew_activate(reduced / divisor, activation_silu);
                }
            }
        }
    }
    __syncthreads();
    if (inject_weight == nullptr) {
        return;
    }
    assert(injection != nullptr);
    assert(row_group < hg_row_warps);

    // The injection is four dots over the same normalised stream, so it takes
    // one more pass of the same staging: one warp per stream, and both token
    // groups cover the block.
    float total[hg_tokens_per_warp];
#pragma unroll
    for (int t = 0; t < hg_tokens_per_warp; ++t) {
        total[t] = 0.0f;
    }
    for (int kc = 0; kc < hyper; kc += hg_tile_k) {
        __syncthreads();
        ew_hg_stage_a(hyper_input, norm_weight, scales, a_tile, base, hyper,
                      hidden, kc, streams);
        ew_hg_stage_rows(inject_weight, b_tile, 0, kc, hyper);
        __syncthreads();
        if (row_group < streams) {
#pragma unroll
            for (int j = 0; j < hg_tile_k / ew_warp; ++j) {
                const int i = j * ew_warp + lane;
                const float w = b_tile[row_group * hg_tile_k + i];
#pragma unroll
                for (int t = 0; t < hg_tokens_per_warp; ++t) {
                    total[t] += a_tile[(token0 + t) * hg_tile_k + i] * w;
                }
            }
        }
    }
    if (row_group < streams) {
#pragma unroll
        for (int t = 0; t < hg_tokens_per_warp; ++t) {
            const float reduced = ew_warp_sum(total[t]);
            if (lane == 0) {
                injection[static_cast<long>(base + token0 + t) * streams +
                          row_group] = 2.0f * ew_sigmoid(reduced / divisor);
            }
        }
    }
}

// The `up` phase fused with the weighted mean over the streams, exactly as
// `ew_hyper_mix_bf16_tiled` does it: one h-window at a time, one row group per
// stream, and the sigmoid mix weights stay in shared memory so the 42 MB of
// `[tokens][hyper]` mix values never reach global memory.
__device__ __forceinline__ void ew_hg_up(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mix_up, float *__restrict__ mixed,
    const float *__restrict__ mixv, const float *scales, float *b_tile,
    float *window, int base, int hyper, int hidden, int streams, int lowrank,
    int row_group, int token_group) {
    assert(mixv != nullptr);
    assert(hidden % hg_up_window == 0);

    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int token0 = token_group * hg_tokens_per_warp;
    const float divisor = static_cast<float>(streams);
    for (int h0 = 0; h0 < hidden; h0 += hg_up_window) {
        float sum[hg_rows_per_warp][hg_tokens_per_warp];
#pragma unroll
        for (int r = 0; r < hg_rows_per_warp; ++r) {
#pragma unroll
            for (int t = 0; t < hg_tokens_per_warp; ++t) {
                sum[r][t] = 0.0f;
            }
        }
        for (int kc = 0; kc < lowrank; kc += hg_tile_k) {
            __syncthreads();
            ew_hg_stage_up(mix_up, b_tile, h0, kc, hidden, lowrank);
            __syncthreads();
#pragma unroll
            for (int j = 0; j < hg_tile_k / ew_warp; ++j) {
                const int i = j * ew_warp + lane;
                float a[hg_tokens_per_warp];
                float b[hg_rows_per_warp];
#pragma unroll
                for (int t = 0; t < hg_tokens_per_warp; ++t) {
                    a[t] = mixv[(token0 + t) * lowrank + kc + i];
                }
#pragma unroll
                for (int r = 0; r < hg_rows_per_warp; ++r) {
                    b[r] = b_tile[(row_group * hg_rows_per_warp + r) * hg_tile_k + i];
                }
#pragma unroll
                for (int r = 0; r < hg_rows_per_warp; ++r) {
#pragma unroll
                    for (int t = 0; t < hg_tokens_per_warp; ++t) {
                        sum[r][t] += a[t] * b[r];
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < hg_rows_per_warp; ++r) {
#pragma unroll
            for (int t = 0; t < hg_tokens_per_warp; ++t) {
                const float reduced = ew_warp_sum(sum[r][t]);
                if (lane == 0) {
                    window[(row_group * hg_tokens + token0 + t) *
                               hg_up_window +
                           r] = ew_sigmoid(reduced);
                }
            }
        }
        __syncthreads();
        for (int index = static_cast<int>(threadIdx.x);
             index < hg_tokens * hg_up_window; index += ew_threads) {
            const int token = index / hg_up_window;
            const int column = index % hg_up_window;
            float total = 0.0f;
            for (int stream = 0; stream < streams; ++stream) {
                const long g =
                    static_cast<long>(stream) * hidden + h0 + column;
                const float normed =
                    hyper_input[static_cast<long>(base + token) * hyper + g] *
                    scales[token * streams + stream] *
                    (1.0f + ew_hc_weight(norm_weight[g]));
                total += window[(stream * hg_tokens + token) * hg_up_window +
                                column] *
                         normed;
            }
            mixed[static_cast<long>(base + token) * hidden + h0 + column] =
                total / divisor;
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(ew_threads, 2)
ew_hyper_gemm_bf16(const float *__restrict__ hyper_input,
                    const __nv_bfloat16 *__restrict__ norm_weight,
                    const __nv_bfloat16 *__restrict__ mix_down,
                    const __nv_bfloat16 *__restrict__ mix_up,
                    const __nv_bfloat16 *__restrict__ inject_weight,
                    float *__restrict__ mixed, float *__restrict__ injection,
                    int tokens, int hidden, int streams, int lowrank,
                    float eps) {
    extern __shared__ float shared[];
    assert(hidden > 0);
    assert(streams > 0);
    assert(tokens % hg_tokens == 0);
    assert(hidden % hg_tile_k == 0);
    assert(lowrank % hg_tile_k == 0);
    assert(lowrank % hg_rows_per_pass == 0);
    assert(streams == hg_row_warps);

    const int hyper = streams * hidden;
    const int base = static_cast<int>(blockIdx.x) * hg_tokens;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const int row_group = warp % hg_row_warps;
    const int token_group = warp / hg_row_warps;
    assert(base + hg_tokens <= tokens);
    assert(warp < ew_warps);

    float *b_tile = shared;
    float *a_tile = b_tile + hg_rows_per_pass * hg_tile_k;
    float *mixv = a_tile + hg_tokens * hg_tile_k;
    float *window = mixv + hg_tokens * lowrank;
    float *scales = window + streams * hg_tokens * hg_up_window;
    float *red = scales + hg_tokens * streams;

    // One scale per stream of each token: the fused block's own reduction, the
    // same `hidden`-strided sum over the same `ew_threads` threads and the same
    // `ew_block_sum` tree.
    for (int stream = 0; stream < streams; ++stream) {
        for (int token = 0; token < hg_tokens; ++token) {
            const float *row = hyper_input +
                               static_cast<long>(base + token) * hyper +
                               static_cast<long>(stream) * hidden;
            float sum_squares = 0.0f;
            for (int i = static_cast<int>(threadIdx.x); i < hidden;
                 i += ew_threads) {
                const float value = row[i];
                sum_squares += value * value;
            }
            const float total = ew_block_sum(sum_squares, red);
            const float mean = total / static_cast<float>(hidden);
            if (threadIdx.x == 0) {
                scales[token * streams + stream] =
                    1.0f / sqrtf(mean + eps);
            }
        }
    }
    __syncthreads();

    ew_hg_down(hyper_input, norm_weight, mix_down, inject_weight, mixv,
               injection, b_tile, a_tile, scales, base, hyper, hidden, streams,
               lowrank, row_group, token_group);
    ew_hg_up(hyper_input, norm_weight, mix_up, mixed, mixv, scales, b_tile,
             window, base, hyper, hidden, streams, lowrank, row_group,
             token_group);
}

// ---------------------------------------------------------------------------
// The same block on bf16 tensor cores.
//
// `ew_hyper_gemm_bf16` is FFMA: it measured 1.55 TFLOP/s of a 23.3 TFLOP/s f32
// FFMA peak, because every product is one FFMA and the inner loop is a
// widen-and-stage pipeline of shared loads, `MOV`s and `SHFL`s. Both mix
// matrices are already bf16, so the same products are available as
// `mma.sync.m16n8k16` — bf16 operands, **f32 accumulation** — which is the
// instruction `gemm_bf16` runs at 18.1 TFLOP/s on this card.
//
// What the tensor core does not give for free is the operand precision. The
// weights are bf16 where they lie, so they need no rounding at all; but both
// activations are f32 — the normalised stream (`hyper_input` is f32) and the
// low-rank vector `mixv` — and one bf16 round of either is 2^-9 per element,
// which measures ~1.4e-3 relative on the dot and blows the block's 1e-5 gate by
// two orders of magnitude. So each f32 operand is split into two bf16 terms,
// `hi = bf16(v)` and `lo = bf16(v - hi)`, which leaves 2^-18 per element, and
// each n-tile is accumulated by two MMAs into the *same* f32 accumulator:
//
//     C = A_hi * B + A_lo * B        (B is exact, so it is not split)
//
// That is 2x the MACs of one pass and still ~5x the FFMA form, and it is the
// one place the arithmetic differs from `ew_hyper_mix_bf16`: the products are
// the same products in a different summation order, so the output agrees with
// the f32 forms to the split's bound (~2e-6 relative) and not bit for bit.
//
// Geometry. One block owns `hm_tokens` tokens — the M of one MMA — and 256
// threads, so the eight warps divide the N side instead of M: `down` gives each
// warp five n8 tiles of the whole `lowrank` 320 slab it stages, and `up` gives
// each warp four n8 tiles of one stream's half of a `hm_up_columns`-wide window
// of `hidden`, which keeps the four streams of a column in one block and the
// sigmoid mix weights in shared memory.
//
// **Occupancy is the bound, and the shape that fixes it is the expert tile's.**
// At 32 tokens and `hm_tile_k` 64 the block asked for 90,660 B of shared and 238
// registers, i.e. one resident block: eight warps of the SM's 48, with nothing
// behind a stall in the staging, the fragment build or the barrier. Shared was
// owned by four terms and only one of them can be cut without cost, so the two
// that set the *pipeline's* shape were cut instead — the token tile (the M of
// the MMA, and the axis the staged weights are amortised over) and `hm_tile_k`
// (the depth of one staged chunk, which sizes the weight slab *and* the number
// of 16 B prefetch chunks a thread holds in registers):
//
//   b_tile            20,480 B   320 rows x `hm_tile_k` 32
//   mixv_hi + mixv_lo 20,480 B   `down`'s 16 x 320 low-rank vectors, hi and lo
//   a_hi + a_lo        2,048 B   one staged activation chunk, two bf16 terms
//   scales + scratch     292 B
//
// 43,300 B, two resident blocks and 100 registers (from 238 — the shipped form
// was leaving the register budget of a second block unused). The three float
// `lowrank` terms sit at `lowrank` 320 in shared either way; moving `mixv` to a
// global scratch would buy a third block (measured below) at the price of a
// per-block global region and a new kernel argument, which is why the shape
// here is the one that changes nothing but the geometry.
//
// Measured on `tools/bench/hyper_occupancy.cu`, one card, medians of 20-40
// launches, `hidden` 2,560, four streams, `lowrank` 320, every arm compared
// against this kernel's own bytes (**0 of 42 M differ** at a 16,384-token
// chunk, mixed and injection both), so these are the same products:
//
//   chunk   shipped (1 blk/SM)  this shape (2 blk/SM)   ratio
//   2,048        5.395 ms            3.579 ms          1.51x
//   4,096       10.700 ms            7.139 ms          1.50x
//   16,384      40.601 ms           25.799 ms          1.57x
//
// and the same harness prices the two arms not taken: the identical source at
// 176 registers instead of 238 is 1.32x on its own, and `mixv` in a global
// scratch with `hm_tile_k` 32 is 23.227 ms at 16,384 tokens (1.75x) but loses
// to this shape at the 2,048-token walk a layer-split micro-batch runs
// (3.729 against 3.579 ms).
//
// Measured at chunk 4,096, four streams, `hc_lowrank` 320 (`tools/bench/`), each
// step separate so the payoff of each is known:
//
//   52.0 ms  the tiled block (`ew_hyper_mix_bf16_tiled`)
//   33.5 ms  `ew_hyper_gemm_bf16`, FFMA with a 32-row register tile  (1.55x)
//   18.5 ms  this kernel, one n-tile per warp in `up`, single-buffered (1.81x)
//   13.8 ms  ... with four n-tiles per warp in `up` (64-column window) (2.43x)
//   11.7 ms  ... with the next slab's global reads in flight under the
//            MMA work (register prefetch, no second shared buffer)     (2.85x)
//
// 11.7 ms is 4.60 TFLOP/s of the block's own work — 9.2 TFLOP/s of `mma`,
// because the split doubles the MACs — or 51 % of the 18.1 TFLOP/s the dense
// bf16 tile reaches. What is left is `up`'s single-buffered staging at the
// `lowrank` 320 contraction (five k chunks per window) and the fact that the
// 320-row `down` slab is staged by 256 threads in ten 16 B copies.
//
// A partial tile is masked, not refused: the last block of a chunk stages zeros
// for its dead rows and its epilogues drop them, so every token count from one
// up runs this form. At 15 tokens that is 1.32 ms against 2.71 ms for the tiled
// block — a single block streams the whole 13.1 MB of mix weights either way, so
// the tail is ~130 ms of a prompt and the mask halves it.
// Tokens one block owns: one m16 tile. The tile is also the axis a block's 13.1
// MB of staged mix weights is amortised over, so a taller tile is cheaper in
// staged bytes — and 32 tokens was built, gated and **measured to lose**, which
// is what sets this constant.
//
// Raising it to 32 halves the blocks a launch (256 -> 128) and therefore halves
// the weight bytes it issues. It also doubles `mixv_hi/lo`, which is
// `M x lowrank x 4 B`: the shared request goes 48,420 -> **71,204 B**, two blocks
// would need 142,408 against 102,400, and the block runs **8 warps of the SM's 48
// instead of 16**.
//
// **What the shared budget conserves is `M x L`**, where L is how much of
// `lowrank` one pass stages. The request is `80L + 4ML + 144M + 36` bytes, so two
// resident blocks (<= 51,200 B) hold `M x L <= 12,800` low-rank elements. Today's
// shape is L = 320 and M = 16 - exactly on that line. M = 32 needs L <= 160
// (37,924 B) and M = 64 needs L <= 80 (36,132 B); neither is reachable at
// L = 320, where 64 tokens is 116,772 B against a 101,376 B block limit. So *no*
// wider tile is reachable without also tiling the contract, which is a second
// variable. The register file caps at two residents independently
// (124 x 256 x 2 = 63,488 of 65,536), so L-tiling alone at M = 16 buys no extra
// occupancy either - it would only make room for a wider tile later.
//
// Measured per 4,096-token launch, two runs each on
// `tools/bench/hyper_phases.cu`, whole box locked, 150 iterations:
//
//   shipped kernel                      7.666 -> 9.404 ms   **+22.7 %**
//   = family 732.1 -> ~898 ms, i.e. back past the 830.8 this family started at
//   the weight-slab term (`no weight prefetch`)  1.865 -> 1.475 ms   -21 %
//   the MMA term (`no mma`)                      0.550 -> 1.528 ms   x2.8
//   everything else (latency-exposed)                      +2.48 ms total
//   ------------------------------------------------------------------
//   the slab saved 0.39 ms; the halved warp pool cost 2.48 ms.
//
// **The `1/M` model of the weight bucket is directionally right and only ~40 %
// of the way right**: halving the bytes recovered 21 % of the term, because at
// half the resident blocks the same loads cost more to hide. And the MMA term
// growing x2.8 is the clearest single symptom — a block that is 6 % MMA at two
// residents is 15 % MMA at one, so the tensor pipe was being kept fed by the
// other block rather than by its own MLP.
//
// **The tile does not participate in the reduction**: both digests held at M=32
// (`fcb9ded94cf95932`, two runs). So a future attempt is digest-gated and its
// problem is the shared budget, not the arithmetic — it needs the `1/M` win
// *without* giving up the second resident block: `mixv` off-chip (50,244 B, but
// 5.24 MB of VRAM at a 4,096 walk) or walking `lowrank` in two 160-wide passes
// (37,924 B, no VRAM). Either is a second variable and owes its own arm.
static constexpr int hm_tokens = 16;
static constexpr int hm_m_tiles = hm_tokens / 16;
// Depth of one staged chunk. It sizes the weight slab and the register-resident
// prefetch, and it is a staging granularity rather than an accumulation order:
// the k steps inside a chunk are walked in the same ascending order either way,
// which is why the output is byte-identical.
static constexpr int hm_tile_k = 32;
// n8 tiles of `mix_down` one warp accumulates: 8 warps x 5 x 8 rows = 320, the
// whole low-rank width, so a `down` pass is one pass over `lowrank`.
static constexpr int hm_down_tiles = 5;
static constexpr int hm_down_rows = ew_warps * hm_down_tiles * 8;
// Streams the `up` layout is built for: one n8 tile per stream in every warp.
static constexpr int hm_streams = 4;
// Columns of `hidden` one `up` iteration covers, across every stream. Eight
// warps own eight columns each, so a warp's four tiles are the four streams of
// its own columns.
static constexpr int hm_up_columns = 64;
// Columns of the `up` window one warp owns. Its eight n8 tiles are one per
// stream for those columns, so a warp holds every stream of a column and the
// mean over the streams is an in-lane reduction: no shared `window` buffer and
// no barrier between the MMA and the mean.
static constexpr int hm_up_width = hm_up_columns / ew_warps;
// n8 tiles of `mix_up` one warp accumulates: one per stream.
static constexpr int hm_up_tiles = hm_streams;
static constexpr int hm_up_rows = hm_streams * hm_up_columns;
// Rows of bf16 weights the block stages per k chunk: the wider of the two
// phases, which is `down`'s whole slab.
static constexpr int hm_b_rows = hm_down_rows;
// Columns of the contraction whose divisibility both entry points assert:
// `hm_block` and `hs_block` are the whole geometry, and the production shape
// carries it. The injection no longer stages as f32 in either block — its dot
// runs in the `down` activation staging — so no buffer is sized from this.
static constexpr int hm_inject_k = 320;
// bf16 per staged slab row: `hm_tile_k` plus eight of padding, and the padding
// is a bank arithmetic rather than a guess.
//
// A warp's B fragments are rows `tile * 8 + group` of its own five n8 tiles, and
// the four lanes of a `quad` read four consecutive words of one row. At a
// `hm_tile_k` stride a row is 64 B = **16 banks**, so rows 0, 2, 4 and 6 start at
// bank 0 and their four words collide: a fixed **4-way conflict on every B
// fragment read**, which is the `no B fragment reads` ablation's 0.905 ms
// (11.3 % of the launch, `tools/bench/hyper_phases.cu`).
//
// At 40 bf16 a row is 80 B = 20 banks, so rows 0, 2, 4, 6 start at banks
// 0, 8, 16, 24 and rows 1, 3, 5, 7 at 20, 28, 4, 12 - eight disjoint four-bank
// windows, i.e. no conflict. Eight rather than four because `hm_store_slab`
// writes with a 16 B `uint4` and a `STS.128` needs a 16 B-aligned address:
// `4` bf16 is 8 B and faults, which is the same wall the GDN dense tile hit
// (`.agents/tasks/compute-gap.md`, the double buffer refuted at build level).
//
// Cost is 5,120 B of shared: 48,420 B a block, still two resident blocks
// (96,840 of 102,400). Nothing about the values moves, so the gate is the
// digest pair rather than KLD.
static constexpr int hm_slab_stride = hm_tile_k + 8;

// bf16 of padding a rows-carried shared matrix carries per row so that the
// eight rows a warp's A fragments read land on eight disjoint four-bank
// windows. `hm_slab_stride` is that step for the weight slab; the staged
// activation and the low-rank vector take the same one, because at
// `hm_tile_k` 32 they are 16 banks a row (four-way conflict) and at `lowrank`
// 320 they are 160 = 0 mod 32 (eight-way). Every value is where it was — only
// the stride of the row moves — so this is layout and not arithmetic.
static constexpr int hm_row_pad = 8;
static constexpr int hm_a_stride = hm_tile_k + hm_row_pad;

static_assert(hm_slab_stride >= hm_tile_k, "the slab row holds a whole k chunk");
static_assert(hm_a_stride >= hm_tile_k, "the activation row holds a k chunk");
static_assert((hm_slab_stride * 2) % 16 == 0,
              "a 16 B staged chunk lands on a 16 B boundary");
static_assert(hm_tokens % 16 == 0, "the tile is a whole number of m16 tiles");
static_assert(hm_up_rows <= hm_b_rows, "one buffer stages both phases");
static_assert((hm_b_rows * (hm_tile_k / 8)) % ew_threads == 0,
              "the weight staging is a whole number of chunks per thread");
static_assert((hm_up_rows * (hm_tile_k / 8)) % ew_threads == 0,
              "the `up` staging is a whole number of chunks per thread");
static_assert((hm_tokens * hm_tile_k) % ew_threads == 0,
              "the activation staging is a whole number of elements per thread");
static_assert(hm_tile_k % 16 == 0, "two MMA k steps per staged chunk");
static_assert(hm_up_width == 8, "one n8 tile per stream per warp");
static_assert(hm_up_tiles * hm_up_columns == hm_up_rows,
              "every stream's whole window is staged");

// 16 B chunks of a staged weight slab one thread copies. A `down` slab is 320
// rows x 64, an `up` slab 256 x 64, over 256 threads.
static constexpr int hm_chunks_down =
    hm_down_rows * (hm_tile_k / 8) / ew_threads;
static constexpr int hm_chunks_up = hm_up_rows * (hm_tile_k / 8) / ew_threads;
static constexpr int hm_chunks_max =
    hm_chunks_down > hm_chunks_up ? hm_chunks_down : hm_chunks_up;

// The slab row a thread's `chunk` lands on: the staged row, with the row order
// inside each eight-row warp group permuted so that a 16 B shared store is
// conflict-free.
//
// `hm_slab_stride` is 20 banks a row, which is what makes the B *fragment* read
// conflict-free, and it is what puts the 16 B store in conflict: an `STS.128`
// wavefront is eight consecutive lanes, i.e. two rows of four 16 B chunks, and
// two rows 20 banks apart cover overlapping banks (0..15 and 20..31, 0..3).
// Measured on the shipped block: 6.70 M of 14.59 M store wavefronts are
// conflicts, 3.9 a store instruction, i.e. 8 wavefronts where 4 are required.
//
// A row 4 further on starts 16 banks on (4 x 20 = 80 = 16 mod 32), so pairing
// rows `g` and `g + 4` in each wavefront covers 0..15 and 16..31 exactly. The
// permutation is a bijection of the eight rows a warp stages, so every thread
// still stages its own chunk of the same set of rows and the swap is order of
// *which thread* copies *which row* — no value moves.
static_assert(hm_tile_k / 8 == 4, "eight rows a warp, four chunks a row");
__device__ __forceinline__ int hm_slab_row(int chunk, int per_row) {
    const int row = chunk / per_row;
    const int group = row & 7;
    return (row & ~7) | ((group >> 1) | ((group & 1) << 2));
}

// The `down` slab's `chunk`-th 16 B chunk for this thread, read into registers.
//
// The prefetch is the pipeline: the global read of the *next* k chunk is issued
// before this chunk's MMA work and stored to shared after it, so the L2 latency
// of a slab is covered by the tensor cores instead of sitting behind a barrier.
// A second shared buffer would do the same and does not fit: two 320-row slabs
// are 81,920 B against the 99 KiB a block may ask for.
__device__ __forceinline__ void hm_fetch_down(
    const __nv_bfloat16 *__restrict__ mix_down, int row0, int kc, int hyper,
    uint4 *raw) {

    constexpr int per_row = hm_tile_k / 8;
#pragma unroll
    for (int step = 0; step < hm_chunks_down; ++step) {
        const int chunk = static_cast<int>(threadIdx.x) + step * ew_threads;
        const int row = hm_slab_row(chunk, per_row);
        const int offset = (chunk % per_row) * 8;
        raw[step] = *reinterpret_cast<const uint4 *>(
            mix_down + static_cast<long>(row0 + row) * hyper + kc + offset);
    }
}

// The `up` slab's chunks, same idea; the source row is `(stream, column)`.
__device__ __forceinline__ void hm_fetch_up(
    const __nv_bfloat16 *__restrict__ mix_up, int h0, int kc, int hidden,
    int lowrank, uint4 *raw) {

    constexpr int per_row = hm_tile_k / 8;
#pragma unroll
    for (int step = 0; step < hm_chunks_up; ++step) {
        const int chunk = static_cast<int>(threadIdx.x) + step * ew_threads;
        const int row = hm_slab_row(chunk, per_row);
        const int offset = (chunk % per_row) * 8;
        const int stream = row / hm_up_columns;
        const int column = h0 + row % hm_up_columns;
        raw[step] = *reinterpret_cast<const uint4 *>(
            mix_up + (static_cast<long>(stream) * hidden + column) * lowrank +
            kc + offset);
    }
}

// Writes a prefetched slab into shared: 16 B per step, so the store is the only
// thing between the barrier and the MMA work.
__device__ __forceinline__ void hm_store_slab(__nv_bfloat16 *__restrict__ b_tile,
                                              const uint4 *raw, int chunks,
                                              int per_row) {

    for (int step = 0; step < chunks; ++step) {
        const int chunk = static_cast<int>(threadIdx.x) + step * ew_threads;
        const int row = hm_slab_row(chunk, per_row);
        const int offset = (chunk % per_row) * 8;
        *reinterpret_cast<uint4 *>(b_tile + row * hm_slab_stride + offset) =
            raw[step];
    }
}

// Shared-memory address of `address`, the form `ldmatrix` takes. Assertion-free
// for the reason `hm_pair` gives: the `hs_ldm_*` helpers below are the k loop's
// innermost loads, and an assertion there (a branch to `__assertfail`) costs
// the block its registers: with entry assertions in these helpers
// `ew_hyper_mma_single_fused_bf16` spilled 104 B of stack / 192 B of stores;
// without them 24 B / 36 B — the shipped block's own 36 B / 20 B loads.
// (A bench arm whose helper copies were written assertion-free measured 1.159 ms
// against the shipped 1.350 ms; the same code with the assertions measured
// 1.490 ms.)
__device__ __forceinline__ unsigned int hs_shared_address(const void *address) {
    return static_cast<unsigned int>(__cvta_generic_to_shared(address));
}

/// Loads four 8x8 bf16 tiles in MMA A/B fragment order (`ldmatrix.x4`).
__device__ __forceinline__ void hs_ldmatrix_x4(uint32_t registers[4],
                                               const void *address) {
    const unsigned int shared = hs_shared_address(address);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
        "{%0, %1, %2, %3}, [%4];\n"
        : "=r"(registers[0]), "=r"(registers[1]), "=r"(registers[2]),
          "=r"(registers[3])
        : "r"(shared));
}

/// Loads two 8x8 bf16 tiles in MMA fragment order (`ldmatrix.x2`).
__device__ __forceinline__ void hs_ldmatrix_x2(uint32_t registers[2],
                                               const void *address) {
    const unsigned int shared = hs_shared_address(address);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(registers[0]), "=r"(registers[1])
        : "r"(shared));
}

// The fragment loads of both k loops through `ldmatrix`: one shared-memory
// instruction a warp in place of four `LDS.32` (`hm_pair`/`hm_a_words`), with
// the same 128 B wavefronts and the same registers, so the MMA operands and
// every value are unchanged — layout and issue, not arithmetic.
//
// `ldmatrix` needs each row address 16 B aligned. The padded row strides are
// 80 B (`a`) and 656 B (`mixv`), both multiples of 16, the k offsets are
// multiples of eight bf16 (16 B), and `hm_block` and `hs_block_fused` start
// every array on a 16 B boundary; the `ew_scratch` gap `hs_block` keeps would
// put them at 4.

// The A fragment of one m16k16 block: rows 0-7, rows 8-15, then the same two
// at k + 8, in the order `mma.sync.m16n8k16` takes it.
__device__ __forceinline__ void hs_ldm_a(const __nv_bfloat16 *matrix, int stride,
                                         int m_tile, int lane, int k,
                                         uint32_t words[4]) {
    const int quadrant = lane / 8;
    const int row = m_tile * 16 + (quadrant & 1) * 8 + lane % 8;
    const int col = k + (quadrant >> 1) * 8;
    hs_ldmatrix_x4(words, matrix + row * stride + col);
}

// The B fragments of two adjacent n8 tiles of `b_tile` at k = half * 16: tile
// `tile` occupies rows `base_row + tile * row_step .. + 7`. The four matrices
// are (tile 0, k), (tile 0, k + 8), (tile 1, k), (tile 1, k + 8), so the
// registers are the two tiles' `b0`/`b1` pairs.
__device__ __forceinline__ void hs_ldm_b(const __nv_bfloat16 *b_tile,
                                         int base_row, int row_step, int lane,
                                         int half, uint32_t b[4]) {
    const int quadrant = lane / 8;
    const int tile = quadrant >> 1;
    const int koff = (quadrant & 1) * 8;
    const int n = base_row + tile * row_step + (lane & 7);
    hs_ldmatrix_x4(b, b_tile + n * hm_slab_stride + half * 16 + koff);
}

// A single n8 tile's two matrices: `b0` at k, `b1` at k + 8. Only lanes 0-15
// supply addresses to `ldmatrix.x2`; the rest carry a duplicate of one of them.
__device__ __forceinline__ void hs_ldm_b_last(const __nv_bfloat16 *rows,
                                              int row0, int lane, int half,
                                              uint32_t b[2]) {
    const int koff = ((lane >> 3) & 1) * 8;
    const int n = row0 + (lane & 7);
    hs_ldmatrix_x2(b, rows + n * hm_slab_stride + half * 16 + koff);
}

// One `mma.sync.m16n8k16` at row.col: A is m16k16 row-major, B is n8k16 with k
// contiguous — which is `mix_down`'s and `mix_up`'s own layout, a weight row per
// output. The accumulator is f32, `d[0..1]` the low token row and `d[2..3]` the
// high one, two adjacent output columns each. Assertion-free for the reason
// `hm_pair` gives: this is the innermost instruction of the block.
__device__ __forceinline__ void hm_mma(float d[4], const uint32_t a[4],
                                       uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

// Two adjacent bf16 of a staged row, as one operand word.
//
// **No assertion here, and that is a measurement rather than a preference.**
// This and `hm_a_words` are called once per MMA tile per k step, so two
// `assert`s apiece are in the innermost loop of the block: with them the kernel
// runs 33.323 ms at a 16,384-token chunk, without them 29.831 ms (1.12x), and
// they cannot fire — every shape they check (a row of the shared tile, a k
// offset inside `hm_tile_k`, `group < 8`) is fixed by the geometry assertions at
// the kernel entry and the `static_assert`s beside the constants. The entry
// assertions are the contract; these were decoration on the hot path.
__device__ __forceinline__ uint32_t hm_pair(const __nv_bfloat16 *row, int k) {
    const uint32_t low = __bfloat16_as_ushort(row[k]);
    const uint32_t high = __bfloat16_as_ushort(row[k + 1]);
    return low | (high << 16);
}

// The A fragment of one k step: rows `group` and `group + 8` of a matrix of
// `stride` bf16 per row, two adjacent columns from `k` and two from `k + 8`.
// Every warp of the block reads the same sixteen rows, because the block's M is
// one MMA. `down` reads its staged tile (stride `hm_tile_k`, k inside the
// chunk); `up` reads the low-rank vector where it lies in shared (stride
// `lowrank`, k across the whole contraction). Assertion-free for the reason
// `hm_pair` gives.
__device__ __forceinline__ void hm_a_words(const __nv_bfloat16 *matrix,
                                           int stride, int m_tile, int group,
                                           int k, uint32_t words[4]) {
    const __nv_bfloat16 *low = matrix + (m_tile * 16 + group) * stride;
    const __nv_bfloat16 *high = low + 8 * stride;
    words[0] = hm_pair(low, k);
    words[1] = hm_pair(high, k);
    words[2] = hm_pair(low, k + 8);
    words[3] = hm_pair(high, k + 8);
}

// Stages one k chunk of the normalised stream as two bf16 terms: `hi` is the
// rounded value and `lo` its residual, so `hi + lo` reproduces
// `(x * scale) * (1 + w)` to 2^-18 per element. Same factors in the same order
// as `ew_hc_stage`.
//
// **Split into a load and a store, and that is a measurement rather than a
// style.** As one inline block this was the `down` loop's only global read with
// nothing behind it: it sat between two `__syncthreads()` and its latency was
// fully exposed, 320 times a block. `hm_activation_fetch` issues the reads one k
// step ahead of the MMA work, so the tensor cores cover them the way they
// already cover the weight slab's prefetch; `hm_activation_store` turns the
// registers into the two bf16 terms behind the barrier. Measured on
// `tools/bench/hyper_phases.cu`, 4,096 tokens, mixed + injection **0 of
// 10,485,760 differ**: `ew_hyper_mma_bf16` 8.661 -> 8.028 ms (-7.3 %).
//
// The shape is exact, not approximate: with `ew_threads % hm_tile_k == 0` a
// thread's `hm_act_steps` indices are `tid % hm_tile_k` of columns in
// consecutively-numbered tokens, so every index shares one column and therefore
// one gain. Two values and one gain per thread is the whole staged chunk.
static constexpr int hm_act_steps = hm_tokens * hm_tile_k / ew_threads;
static constexpr int hm_act_stride = ew_threads / hm_tile_k;

static_assert(ew_threads % hm_tile_k == 0, "a thread owns one column");
static_assert(hm_act_steps * hm_act_stride == hm_tokens,
              "the steps cover the token tile");

/// One thread's share of a staged activation chunk, held across a k step.
struct HmActivation {
    float value[hm_act_steps];
    float gain;
};

__device__ __forceinline__ void hm_activation_fetch(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight, int base, int live,
    int hyper, int kc, HmActivation *into) {
    assert(into != nullptr);
    assert(kc >= 0);
    assert(kc < hyper);

    const int offset = static_cast<int>(threadIdx.x) % hm_tile_k;
    const int token0 = static_cast<int>(threadIdx.x) / hm_tile_k;
    into->gain = 1.0f + ew_hc_weight(norm_weight[kc + offset]);
#pragma unroll
    for (int step = 0; step < hm_act_steps; ++step) {
        const int token = token0 + step * hm_act_stride;
        // A partial block reads zeros for its dead rows: the tile keeps its
        // shape, the MMA runs anyway, and the epilogues drop those rows.
        into->value[step] =
            token < live
                ? hyper_input[static_cast<long>(base + token) * hyper + kc +
                              offset]
                : 0.0f;
    }
}

// **The injection dot is accumulated here, from the value this staging already
// holds**, and that is an identity rather than a reassociation: the shipped dot
// gave each lane the k of one residue class mod 32 in ascending k
// (`k = step * 32 + lane`) and reduced with `ew_warp_sum` over the 32 lanes,
// and this staging's thread holds the column `kc + threadIdx.x % 32` for the
// tokens `token0 + step * 8` with `kc` ascending by 32 — the same terms in the
// same order per lane, and warp `w`'s 32 lanes are the same token set
// (`w, w + 8`). `hm_tile_k == ew_warp` is the whole of it.
//
// What it removes is the block's fourth pass over the activation: `hm_inject`
// staged the same `(value * scale) * (1 + w)` into shared as f32 and dotted it
// there, 1.31 MB a block of global loads plus 64 barriers and 205 KB of shared
// traffic. The same identity is what `hs_activation_store` uses for the
// one-term block.
__device__ __forceinline__ void hm_activation_store(
    const HmActivation &from, const float *__restrict__ scales,
    __nv_bfloat16 *a_hi, __nv_bfloat16 *a_lo, int hidden, int kc, int streams,
    const __nv_bfloat16 *__restrict__ inject_weight, int hyper,
    float (*total)[hm_streams]) {
    assert(a_hi != nullptr);
    assert(a_lo != nullptr);
    assert(kc >= 0);
    assert(hm_tile_k == ew_warp);

    const int stream = kc / hidden;
    assert(stream < streams);
    const int offset = static_cast<int>(threadIdx.x) % hm_tile_k;
    const int token0 = static_cast<int>(threadIdx.x) / hm_tile_k;
    // `nullptr` is the block with no injection (`use_combine = false`) and the
    // second pass of a `row0` walk longer than one slab: the dot is over the
    // whole contraction, so it is accumulated once.
    assert((inject_weight == nullptr) == (total == nullptr));
    const bool inject = inject_weight != nullptr;
    float weight[hm_streams];
    if (inject) {
        assert(hyper > 0);
#pragma unroll
        for (int row = 0; row < hm_streams; ++row) {
            weight[row] = ew_hc_weight(
                inject_weight[static_cast<long>(row) * hyper + kc + offset]);
        }
    }
#pragma unroll
    for (int step = 0; step < hm_act_steps; ++step) {
        const int token = token0 + step * hm_act_stride;
        const float scaled =
            (from.value[step] * scales[token * streams + stream]) * from.gain;
        const __nv_bfloat16 high = __float2bfloat16(scaled);
        const int at = token * hm_a_stride + offset;
        a_hi[at] = high;
        a_lo[at] = __float2bfloat16(scaled - __bfloat162float(high));
        if (inject) {
#pragma unroll
            for (int row = 0; row < hm_streams; ++row) {
                total[step][row] += scaled * weight[row];
            }
        }
    }
}

// Copies eight bf16 — one 16 B chunk of a weight row. The weights are already
// bf16, so a staged tile is a copy and not a widening, and both mix matrices are
// 16 B aligned at every `hm_tile_k` boundary.
__device__ __forceinline__ void hm_copy_chunk(__nv_bfloat16 *__restrict__ dst,
                                             const __nv_bfloat16 *__restrict__ src) {
    assert(dst != nullptr);
    assert(src != nullptr);

    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(src);
}

// Stages `hm_down_rows` consecutive rows of `mix_down` from column `kc`.
__device__ __forceinline__ void hm_stage_down(__nv_bfloat16 *b_tile,
                                              const __nv_bfloat16 *mix_down,
                                              int row0, int kc, int hyper) {
    assert(b_tile != nullptr);
    assert(mix_down != nullptr);
    assert(row0 >= 0);

    constexpr int per_row = hm_tile_k / 8;
    for (int chunk = static_cast<int>(threadIdx.x);
         chunk < hm_down_rows * per_row; chunk += ew_threads) {
        const int row = chunk / per_row;
        const int offset = (chunk % per_row) * 8;
        hm_copy_chunk(b_tile + row * hm_slab_stride + offset,
                      mix_down + static_cast<long>(row0 + row) * hyper + kc +
                          offset);
    }
}

// Stages one window of `mix_up`: `hm_up_columns` columns of `hidden` in every
// stream, which is `streams * hm_up_columns == hm_up_rows` rows.
__device__ __forceinline__ void hm_stage_up(__nv_bfloat16 *b_tile,
                                            const __nv_bfloat16 *mix_up,
                                            int h0, int kc, int hidden,
                                            int lowrank) {
    assert(b_tile != nullptr);
    assert(mix_up != nullptr);
    assert(h0 < hidden);

    constexpr int per_row = hm_tile_k / 8;
    for (int chunk = static_cast<int>(threadIdx.x);
         chunk < hm_up_rows * per_row; chunk += ew_threads) {
        const int row = chunk / per_row;
        const int offset = (chunk % per_row) * 8;
        const int stream = row / hm_up_columns;
        const int column = h0 + row % hm_up_columns;
        hm_copy_chunk(
            b_tile + row * hm_slab_stride + offset,
            mix_up + (static_cast<long>(stream) * hidden + column) * lowrank +
                kc + offset);
    }
}

// `down`: the low-rank vector of the block's tokens, two MMA passes per k step
// (rounded and residual activation — the weights need no split), silu at the
// end, split again into the bf16 pair `up` reads. `mixv` never leaves shared.
// The injection dot is accumulated from the activation staging the contraction
// already walks (`hm_activation_store`), so this phase owns its accumulators
// and its reduction.
__device__ __forceinline__ void hm_down(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mix_down,
    const __nv_bfloat16 *__restrict__ inject_weight,
    float *__restrict__ injection, __nv_bfloat16 *a_hi, __nv_bfloat16 *a_lo,
    __nv_bfloat16 *b_tile, __nv_bfloat16 *mixv_hi, __nv_bfloat16 *mixv_lo,
    const float *scales, int base, int live, int hyper, int hidden,
    int streams, int lowrank, int warp, int group, int quad) {
    assert(mixv_hi != nullptr);
    assert(lowrank % hm_down_rows == 0);
    assert(live > 0);
    assert((inject_weight == nullptr) == (injection == nullptr));

    const float divisor = static_cast<float>(streams);
    const int mv_stride = lowrank + hm_row_pad;
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    float total[hm_act_steps][hm_streams];
#pragma unroll
    for (int step = 0; step < hm_act_steps; ++step) {
#pragma unroll
        for (int row = 0; row < hm_streams; ++row) {
            total[step][row] = 0.0f;
        }
    }
    for (int row0 = 0; row0 < lowrank; row0 += hm_down_rows) {
        float acc[hm_down_tiles][hm_m_tiles][4];
#pragma unroll
        for (int tile = 0; tile < hm_down_tiles; ++tile) {
#pragma unroll
            for (int m = 0; m < hm_m_tiles; ++m) {
#pragma unroll
                for (int value = 0; value < 4; ++value) {
                    acc[tile][m][value] = 0.0f;
                }
            }
        }
        uint4 raw[hm_chunks_down];
        hm_fetch_down(mix_down, row0, 0, hyper, raw);
        HmActivation activation;
        hm_activation_fetch(hyper_input, norm_weight, base, live, hyper, 0,
                            &activation);
        for (int kc = 0; kc < hyper; kc += hm_tile_k) {
            __syncthreads();
            const bool inject = inject_weight != nullptr && row0 == 0;
            hm_activation_store(activation, scales, a_hi, a_lo, hidden, kc,
                                streams, inject ? inject_weight : nullptr, hyper,
                                inject ? total : nullptr);
            hm_store_slab(b_tile, raw, hm_chunks_down, hm_tile_k / 8);
            __syncthreads();
            // The next slab's and the next activation chunk's global reads are
            // in flight under this slab's MMA work, which is what the extra
            // buffer of a two-stage pipeline would buy and cannot fit in shared
            // here.
            const int next = kc + hm_tile_k;
            if (next < hyper) {
                hm_fetch_down(mix_down, row0, next, hyper, raw);
                hm_activation_fetch(hyper_input, norm_weight, base, live, hyper,
                                    next, &activation);
            }
#pragma unroll
            for (int half = 0; half < hm_tile_k / 16; ++half) {
                uint32_t high[hm_m_tiles][4];
                uint32_t low[hm_m_tiles][4];
#pragma unroll
                for (int m = 0; m < hm_m_tiles; ++m) {
                    hs_ldm_a(a_hi, hm_a_stride, m, lane, half * 16, high[m]);
                    hs_ldm_a(a_lo, hm_a_stride, m, lane, half * 16, low[m]);
                }
                // Five n8 tiles a warp, through ldmatrix: two adjacent pairs
                // (x4) and the last single tile (x2), in place of ten
                // `hm_pair` loads. Same operand words, same MMA.
                const int base_row = warp * hm_down_tiles * 8;
                uint32_t b01[4];
                uint32_t b23[4];
                uint32_t b4[2];
                hs_ldm_b(b_tile, base_row, 8, lane, half, b01);
                hs_ldm_b(b_tile, base_row + 16, 8, lane, half, b23);
                const __nv_bfloat16 *rows =
                    b_tile + base_row * hm_slab_stride;
                hs_ldm_b_last(rows, 32, lane, half, b4);
#pragma unroll
                for (int m = 0; m < hm_m_tiles; ++m) {
                    hm_mma(acc[0][m], high[m], b01[0], b01[1]);
                    hm_mma(acc[0][m], low[m], b01[0], b01[1]);
                    hm_mma(acc[1][m], high[m], b01[2], b01[3]);
                    hm_mma(acc[1][m], low[m], b01[2], b01[3]);
                    hm_mma(acc[2][m], high[m], b23[0], b23[1]);
                    hm_mma(acc[2][m], low[m], b23[0], b23[1]);
                    hm_mma(acc[3][m], high[m], b23[2], b23[3]);
                    hm_mma(acc[3][m], low[m], b23[2], b23[3]);
                    hm_mma(acc[4][m], high[m], b4[0], b4[1]);
                    hm_mma(acc[4][m], low[m], b4[0], b4[1]);
                }
            }
        }
#pragma unroll
        for (int tile = 0; tile < hm_down_tiles; ++tile) {
            const int column = warp * hm_down_tiles * 8 + tile * 8 + 2 * quad;
#pragma unroll
            for (int m = 0; m < hm_m_tiles; ++m) {
                const int low_token = m * 16 + group;
                const int high_token = low_token + 8;
#pragma unroll
                for (int value = 0; value < 2; ++value) {
                    const int at = column + value;
                    assert(at < lowrank);
                    const float first = ew_activate(
                        acc[tile][m][value] / divisor, activation_silu);
                    const float second = ew_activate(
                        acc[tile][m][value + 2] / divisor, activation_silu);
                    const __nv_bfloat16 first_high = __float2bfloat16(first);
                    const __nv_bfloat16 second_high = __float2bfloat16(second);
                    if (low_token < live) {
                        mixv_hi[low_token * mv_stride + at] = first_high;
                        mixv_lo[low_token * mv_stride + at] = __float2bfloat16(
                            first - __bfloat162float(first_high));
                    }
                    if (high_token < live) {
                        mixv_hi[high_token * mv_stride + at] = second_high;
                        mixv_lo[high_token * mv_stride + at] = __float2bfloat16(
                            second - __bfloat162float(second_high));
                    }
                }
            }
        }
    }
    __syncthreads();
    if (inject_weight != nullptr) {
        assert(injection != nullptr);
        // One reduction per (token, injection row). Warp `w` holds the two
        // tokens `w, w + 8`, and its 32 lanes the 32 residue classes of k,
        // which is the butterfly the four-pass dot ran.
        const int lane = static_cast<int>(threadIdx.x) % ew_warp;
        const int token0 = static_cast<int>(threadIdx.x) / hm_tile_k;
        assert(hm_tile_k == ew_warp);
#pragma unroll
        for (int step = 0; step < hm_act_steps; ++step) {
            const int token = token0 + step * hm_act_stride;
#pragma unroll
            for (int row = 0; row < hm_streams; ++row) {
                const float reduced = ew_warp_sum(total[step][row]);
                if (lane == 0 && token < live) {
                    injection[static_cast<long>(base + token) * streams + row] =
                        2.0f * ew_sigmoid(reduced / divisor);
                }
            }
        }
    }
}

// `up` and the mean over the streams: one window of `hidden` at a time, each
// warp one stream's half of it, two MMA passes per k step for the split
// `mixv`, and the sigmoid mix weights left in shared memory. `mixed` is the
// weighted mean of the same window of the normalised stream, divided by the
// stream count — the f32 forms' own expression.
__device__ __forceinline__ void hm_up(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mix_up, float *__restrict__ mixed,
    const __nv_bfloat16 *mixv_hi, const __nv_bfloat16 *mixv_lo,
    __nv_bfloat16 *b_tile, const float *scales, int base, int live, int hyper,
    int hidden, int streams, int lowrank, int warp, int group, int quad) {
    assert(mixed != nullptr);
    assert(live > 0);
    assert(live <= hm_tokens);
    assert(hidden % hm_up_columns == 0);
    assert(streams == hm_up_tiles);

    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int column0 = warp * hm_up_width;
    const float divisor = static_cast<float>(streams);
    const int mv_stride = lowrank + hm_row_pad;
    for (int h0 = 0; h0 < hidden; h0 += hm_up_columns) {
        float acc[hm_up_tiles][hm_m_tiles][4];
#pragma unroll
        for (int tile = 0; tile < hm_up_tiles; ++tile) {
#pragma unroll
            for (int m = 0; m < hm_m_tiles; ++m) {
#pragma unroll
                for (int value = 0; value < 4; ++value) {
                    acc[tile][m][value] = 0.0f;
                }
            }
        }
        uint4 raw[hm_chunks_up];
        hm_fetch_up(mix_up, h0, 0, hidden, lowrank, raw);
        // The epilogue reads 16 tokens x 4 streams x 64 columns of the f32
        // activation at the end of this window, and every line is a DRAM miss:
        // 84 MB per launch against a 32 MB L2. One 128 B line a thread covers
        // the whole read (16 tokens x 4 streams x 2 lines = 128 threads, the
        // first half of the block), issued here so the k loop's MMA work covers
        // the fill. A hint only: the epilogue's values and loads are unchanged.
        {
            const int line_token = static_cast<int>(threadIdx.x) / 8;
            const int line_stream =
                (static_cast<int>(threadIdx.x) / 2) % hm_streams;
            const int line_half = static_cast<int>(threadIdx.x) % 2;
            if (line_token < live) {
                const float *line =
                    hyper_input +
                    static_cast<long>(base + line_token) * hyper +
                    static_cast<long>(line_stream) * hidden + h0 +
                    line_half * 32;
                asm volatile("prefetch.global.L2 [%0];\n" ::"l"(line));
            }
        }
        for (int kc = 0; kc < lowrank; kc += hm_tile_k) {
            __syncthreads();
            hm_store_slab(b_tile, raw, hm_chunks_up, hm_tile_k / 8);
            __syncthreads();
            const int next = kc + hm_tile_k;
            if (next < lowrank) {
                hm_fetch_up(mix_up, h0, next, hidden, lowrank, raw);
            }
#pragma unroll
            for (int half = 0; half < hm_tile_k / 16; ++half) {
                uint32_t high[hm_m_tiles][4];
                uint32_t low[hm_m_tiles][4];
#pragma unroll
                for (int m = 0; m < hm_m_tiles; ++m) {
                    hs_ldm_a(mixv_hi, mv_stride, m, lane, kc + half * 16,
                             high[m]);
                    hs_ldm_a(mixv_lo, mv_stride, m, lane, kc + half * 16,
                             low[m]);
                }
                // `tile` is the stream: its n8 tile of this warp's columns.
                // Both adjacent pairs load through one ldmatrix each.
                uint32_t b01[4];
                uint32_t b23[4];
                hs_ldm_b(b_tile, column0, hm_up_columns, lane, half, b01);
                hs_ldm_b(b_tile, 2 * hm_up_columns + column0, hm_up_columns,
                         lane, half, b23);
#pragma unroll
                for (int m = 0; m < hm_m_tiles; ++m) {
                    hm_mma(acc[0][m], high[m], b01[0], b01[1]);
                    hm_mma(acc[0][m], low[m], b01[0], b01[1]);
                    hm_mma(acc[1][m], high[m], b01[2], b01[3]);
                    hm_mma(acc[1][m], low[m], b01[2], b01[3]);
                    hm_mma(acc[2][m], high[m], b23[0], b23[1]);
                    hm_mma(acc[2][m], low[m], b23[0], b23[1]);
                    hm_mma(acc[3][m], high[m], b23[2], b23[3]);
                    hm_mma(acc[3][m], low[m], b23[2], b23[3]);
                }
            }
        }
        // The mean over the streams, in the lane that accumulated all four of
        // them: `acc[tile]` is stream `tile` for this warp's columns, so the
        // weighted sum needs no shared exchange and no barrier. Ascending
        // stream order, the same order and the same expression as the f32 forms.
        //
        // Two columns at a time, as 8 B accesses. A lane owns columns
        // `2 * quad` and `2 * quad + 1`, which are adjacent in `hyper_input`,
        // in `norm_weight` and in `mixed`, at even offsets in all three, so the
        // three arrays' loads and the store are one instruction each instead of
        // two. **The arithmetic is unchanged**: value 0 accumulates over the
        // streams in ascending order and value 1 does too, in exactly the
        // association the scalar form used (`sig(v) * ((x * scale) * gain)`),
        // and there is no cross-column reduction - measured as **0 of
        // 10,485,760 differ** against the scalar form on
        // `tools/bench/hyper_phases.cu`.
        // Every stream's global read is issued before the first of them is
        // consumed. The four reads are independent and the accumulation over
        // them is not, so interleaving them with the arithmetic left one
        // exposed L2 latency per stream: the two `raw * scale` multiplies are
        // the largest exposed-load term in the block (`--section
        // SourceCounters`). Same factors, same order, same accumulation order,
        // so the values are unchanged.
#pragma unroll
        for (int m = 0; m < hm_m_tiles; ++m) {
            const int low_token = m * 16 + group;
            const int high_token = low_token + 8;
            const int column = h0 + column0 + 2 * quad;
            float2 low_total = make_float2(0.0f, 0.0f);
            float2 high_total = make_float2(0.0f, 0.0f);
            float2 raw_low[hm_up_tiles];
            float2 raw_high[hm_up_tiles];
            float2 gain[hm_up_tiles];
#pragma unroll
            for (int tile = 0; tile < hm_up_tiles; ++tile) {
                const long g = static_cast<long>(tile) * hidden + column;
                const __nv_bfloat162 gains =
                    *reinterpret_cast<const __nv_bfloat162 *>(norm_weight + g);
                gain[tile] = make_float2(
                    1.0f + __bfloat162float(__low2bfloat16(gains)),
                    1.0f + __bfloat162float(__high2bfloat16(gains)));
                if (low_token < live) {
                    raw_low[tile] = *reinterpret_cast<const float2 *>(
                        hyper_input +
                        static_cast<long>(base + low_token) * hyper + g);
                }
                if (high_token < live) {
                    raw_high[tile] = *reinterpret_cast<const float2 *>(
                        hyper_input +
                        static_cast<long>(base + high_token) * hyper + g);
                }
            }
#pragma unroll
            for (int tile = 0; tile < hm_up_tiles; ++tile) {
                if (low_token < live) {
                    const float scale = scales[low_token * streams + tile];
                    low_total.x += ew_sigmoid(acc[tile][m][0]) *
                                   ((raw_low[tile].x * scale) * gain[tile].x);
                    low_total.y += ew_sigmoid(acc[tile][m][1]) *
                                   ((raw_low[tile].y * scale) * gain[tile].y);
                }
                if (high_token < live) {
                    const float scale = scales[high_token * streams + tile];
                    high_total.x += ew_sigmoid(acc[tile][m][2]) *
                                    ((raw_high[tile].x * scale) * gain[tile].x);
                    high_total.y += ew_sigmoid(acc[tile][m][3]) *
                                    ((raw_high[tile].y * scale) * gain[tile].y);
                }
            }
            if (low_token < live) {
                const long at =
                    static_cast<long>(base + low_token) * hidden + column;
                *reinterpret_cast<float2 *>(mixed + at) =
                    make_float2(low_total.x / divisor, low_total.y / divisor);
            }
            if (high_token < live) {
                const long at =
                    static_cast<long>(base + high_token) * hidden + column;
                *reinterpret_cast<float2 *>(mixed + at) =
                    make_float2(high_total.x / divisor, high_total.y / divisor);
            }
        }
    }
}

// Two blocks per SM: 43,300 B of shared and 100 registers each, so the SM runs
// sixteen warps of its 48 instead of eight. Telling ptxas the target is what
// caps the register file at 128 a thread; at `1` it spent 238 registers on a
// block that could not have a second resident, and the same source at 176 runs
// 1.32x faster at one block per SM (measured, note above).
// The production geometry, as compile-time constants. `hidden` and `lowrank`
// reach every activation address and the `up` A-fragment stride, and
// `hyper = streams * hidden` is the row stride of the whole activation; as
// kernel parameters they are re-derived per access, as template arguments they
// fold away. Taken from the config (`maxHyperMmaSharedBytes` in
// `kernels/elementwise.zig` carries the same two numbers for the same reason).
static constexpr int hm_prod_hidden = 2560;
static constexpr int hm_prod_streams = hm_streams;
static constexpr int hm_prod_lowrank = 320;

// One block of the mixer, at a geometry that may be compile-time. `-1` means
// "take the runtime argument", so a single body serves both the production
// instantiation and any geometry the assertions accept — the tiny-model
// fixtures keep the general form instead of failing.
//
// **Measured, and this is why the template exists.** `tools/bench/hyper_occupancy.cu`
// carries this same block as a template whose geometry comes from compile-time
// constants, and its control row is byte-identical to this kernel (`0 of
// 10,485,760` mixed values differ, `0` of the injection). At `-DNDEBUG`, per
// 4,096-token launch: shipped 7.357 ms, that copy 6.312 ms — **14.2 %**, with
// no arithmetic change. The difference is the runtime geometry alone.
template <int HIDDEN, int STREAMS, int LOWRANK>
__device__ __forceinline__ void hm_block(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mix_down,
    const __nv_bfloat16 *__restrict__ mix_up,
    const __nv_bfloat16 *__restrict__ inject_weight, float *__restrict__ mixed,
    float *__restrict__ injection, float *shared, int tokens, int hidden_rt,
    int streams_rt, int lowrank_rt, float eps) {
    assert(shared != nullptr);
    assert(hidden_rt > 0);
    assert(streams_rt == hm_streams);
    assert(tokens > 0);
    // A fixed geometry is checked where the instantiation is chosen; the
    // assertions below are the runtime form's contract.
    const int hidden = HIDDEN > 0 ? HIDDEN : hidden_rt;
    const int streams = STREAMS > 0 ? STREAMS : streams_rt;
    const int lowrank = LOWRANK > 0 ? LOWRANK : lowrank_rt;
    assert(hidden % hm_tile_k == 0);
    assert(hidden % hm_up_columns == 0);
    assert(lowrank % hm_tile_k == 0);
    assert(lowrank % hm_down_rows == 0);

    const int hyper = streams * hidden;
    const int base = static_cast<int>(blockIdx.x) * hm_tokens;
    // The last block of a chunk owns fewer than `hm_tokens` tokens. The tile
    // keeps its shape — the MMA has no partial form — dead rows stage zeros and
    // the epilogues drop them, so the block form covers every token count
    // instead of handing the chunk tail back to the tiled kernel.
    const int live = ew_min_int(hm_tokens, tokens - base);
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const int group = lane / 4;
    const int quad = lane % 4;
    assert(live > 0);
    assert(base + live <= tokens);
    assert(hyper % hm_inject_k == 0);
    assert(group < 8);

    // The staging, laid out in bytes because the two phases read different
    // dtypes from the same regions: `b_tile` is `down`'s weight slab or `up`'s,
    // `a_hi | a_lo` is one staged k chunk of the normalised stream as two bf16
    // terms, and `mixv_hi | mixv_lo` the low-rank vector of the tile. The last
    // two carry `hm_row_pad` bf16 a row, which is what spreads the eight rows
    // an A fragment reads over eight bank windows; the injection needs no
    // staging buffer of its own because its dot runs in `hm_down`'s.
    const int mv_stride = lowrank + hm_row_pad;
    float *const b_tile = shared;
    float *const scales = b_tile + hm_b_rows * hm_slab_stride / 2;
    // `a_hi`, `a_lo`, `mixv_hi` and `mixv_lo` start where `scales` ends:
    // 25,856 B into the request, 16 B aligned, which is the alignment
    // `ldmatrix` requires. `ew_scratch` is unused here (the scale pass reduces
    // in-lane) and its 36 B gap would put every array at 4 mod 16. Layout only:
    // no value moves, and 49,408 B is inside the 49,444 B request the launcher
    // makes.
    __nv_bfloat16 *const a_hi =
        reinterpret_cast<__nv_bfloat16 *>(scales + hm_tokens * streams);
    __nv_bfloat16 *const a_lo = a_hi + hm_tokens * hm_a_stride;
    __nv_bfloat16 *const mixv_hi = a_lo + hm_tokens * hm_a_stride;
    __nv_bfloat16 *const mixv_lo = mixv_hi + hm_tokens * mv_stride;

    // One scale per stream of each token, one warp per (token, stream) pair: the
    // warp sums its pair with a lane-strided read and a shuffle reduction, so the
    // phase puts no block barrier on the critical path of a block that is alone
    // on its SM. A dead row reads nothing: the row past `live` is past the end of
    // the activation, and the block-wide tree this replaces read every row of the
    // tile whether it was live or not.
    assert(hm_tokens * streams % ew_warps == 0);
    for (int round = 0; round < hm_tokens * streams / ew_warps; ++round) {
        const int pair = round * ew_warps + warp;
        const int token = pair / streams;
        const int stream = pair % streams;
        assert(token < hm_tokens);
        float sum_squares = 0.0f;
        if (token < live) {
            const float *row = hyper_input +
                               static_cast<long>(base + token) * hyper +
                               static_cast<long>(stream) * hidden;
            for (int i = lane; i < hidden; i += ew_warp) {
                const float value = row[i];
                sum_squares += value * value;
            }
        }
        const float total = ew_warp_sum(sum_squares);
        const float mean = total / static_cast<float>(hidden);
        if (lane == 0) {
            scales[token * streams + stream] = 1.0f / sqrtf(mean + eps);
        }
    }
    __syncthreads();

    hm_down(hyper_input, norm_weight, mix_down, inject_weight, injection, a_hi,
            a_lo, reinterpret_cast<__nv_bfloat16 *>(b_tile), mixv_hi, mixv_lo,
            scales, base, live, hyper, hidden, streams, lowrank, warp, group,
            quad);
    hm_up(hyper_input, norm_weight, mix_up, mixed, mixv_hi, mixv_lo,
          reinterpret_cast<__nv_bfloat16 *>(b_tile), scales, base, live, hyper,
          hidden, streams, lowrank, warp, group, quad);
}

// The two-term block with the same byte-identical cuts the one-term block
// took: `hm_down` and `hm_up` load their MMA fragments through `ldmatrix`, and
// `hm_up` prefetches each window's epilogue activation lines into L2.
// `tools/bench/hyper_two_term_phases.cu` (walk-2,048 shape, 128 blocks):
// 2.541 -> 2.187 ms = **1.162x**, 0 of 5,242,880 `mixed` and 0 of 8,192
// `injection` values differ from the 28b732c control; 126 registers, 0 spills,
// 2 blocks/SM, 49,408 B of the 49,444 B request.
extern "C" __global__ void __launch_bounds__(ew_threads, 2)
 ew_hyper_mma_bf16(const float *__restrict__ hyper_input,
                   const __nv_bfloat16 *__restrict__ norm_weight,
                   const __nv_bfloat16 *__restrict__ mix_down,
                   const __nv_bfloat16 *__restrict__ mix_up,
                   const __nv_bfloat16 *__restrict__ inject_weight,
                   float *__restrict__ mixed, float *__restrict__ injection,
                   int tokens, int hidden, int streams, int lowrank,
                   float eps) {
    extern __shared__ float shared[];
    assert(hidden > 0);
    assert(streams == hm_streams);
    assert(tokens > 0);
    // The production geometry takes the folded instantiation; every other
    // geometry keeps the runtime form, so this is a dispatch and not a
    // restriction. The branch is uniform across the block.
    if (hidden == hm_prod_hidden && streams == hm_prod_streams &&
        lowrank == hm_prod_lowrank) {
        hm_block<hm_prod_hidden, hm_prod_streams, hm_prod_lowrank>(
            hyper_input, norm_weight, mix_down, mix_up, inject_weight, mixed,
            injection, shared, tokens, hidden, streams, lowrank, eps);
    } else {
        hm_block<-1, -1, -1>(hyper_input, norm_weight, mix_down, mix_up,
                             inject_weight, mixed, injection, shared, tokens,
                             hidden, streams, lowrank, eps);
    }
}

// ---------------------------------------------------------------------------
// The one-term arm of the same block: a single bf16 round for both f32
// operands, at M = 32.
//
// `ew_hyper_mma_bf16` splits each f32 operand into `hi = bf16(v)` and
// `lo = bf16(v - hi)` and accumulates two MMAs per n-tile, because one bf16
// round of the normalised activation or of the low-rank vector is 2^-9 per
// element, ~1.4e-3 on the dot, against the block's 1e-5 gate. The split is also
// what puts the block's issued-FLOPs roofline at 192.7 ms a chunk a rank —
// above basalt's measured 166, so parity is arithmetically unreachable with it
// (`DEVICE-REGIONS.md` §7). Without it the floor is 96.4 ms.
//
// It is also the term that blocks M = 32. One term frees 20,480 B of `mixv` and
// 2,048 B of activation, which is exactly what lets `M x lowrank` — the
// quantity the shared budget conserves — fit two resident blocks with the
// low-rank vector still in shared memory:
//
//   b_tile             25,600 B   320 rows x `hm_tile_k` 32, padded to 40
//   mixv               20,480 B   32 tokens x 320, one bf16 term
//   a                   2,048 B   one staged activation chunk, one term
//   scales + scratch      548 B
//
// 48,676 B, against the 51,200 B a second resident block may have. The split
// form at the same M needs 71,204 B and runs one resident block (measured,
// +22.7 %).
//
// **The split is a quality decision, not a kernel one.** The one-term form
// rounds the same products differently: `tools/bench/hyper_occupancy.cu`
// measures its worst |Delta| against `ew_hyper_mma_bf16` at 9.35e-5 over
// 10.5 M of 10.5 M `mixed` values. So this entry point is gated by KLD (bar
// 0.05568 against a recorded control 0.05490); it passed at 0.05564 and has
// been the shipped default since, with `INFERNO_HYPER_SINGLE=0` restoring the
// two-term kernel.
//
// Measured on the same harness, per 4,096-token launch: this shape 4.524 ms
// against 6.412 ms for the split form at M = 16, -29.5 %.
static constexpr int hs_tokens = 32;
static constexpr int hs_m_tiles = hs_tokens / 16;
// One thread's share of a staged activation chunk: `hs_tokens` columns x
// `hm_tile_k`, spread over the block so every index a thread owns shares one
// column and therefore one gain, exactly as `hm_act_steps` does.
static constexpr int hs_act_steps = hs_tokens * hm_tile_k / ew_threads;
static constexpr int hs_act_stride = ew_threads / hm_tile_k;

static_assert(ew_threads % hm_tile_k == 0, "a thread owns one column");
static_assert(hs_act_steps * hs_act_stride == hs_tokens,
              "the steps cover the token tile");
static_assert((hs_tokens * hm_tile_k) % ew_threads == 0,
              "the activation staging is a whole number of elements per thread");
static_assert(hs_tokens % 16 == 0, "the tile is a whole number of m16 tiles");
static_assert(hs_tokens * hm_streams % ew_warps == 0,
              "one warp per (token, stream) pair in the scale phase");

// bf16 of padding one staged row of the conflict-free layout carries, and the
// step is the same eight `hm_slab_stride` uses: a 16 B `STS.U128` and a 16 B
// shared load need a 16 B boundary, and 4 bf16 is 8 B.
//
// The shipped layout puts `a` at `hm_tile_k` = 32 bf16 a row (64 B = **16
// banks**) and `mixv` at `lowrank` = 320 a row (640 B = **160 banks**, which is
// 0 mod 32). `hm_a_words` reads rows `group` and `group + 8` of the matrix, so
// eight rows a warp: at 16 banks the eight land on two bank windows and collide
// four ways, and at 0 mod 32 all eight land on one and collide eight ways. Both
// are the conflict `hm_slab_stride` removed from the weight slab, on the two
// rows-carried arrays that were not given the same pad.
//
// At +8 bf16 a row is 20 banks for `a` (rows 0..7 start at banks 0, 20, 8, 28,
// 16, 4, 24, 12) and 164 for `mixv` (0, 4, 8, 12, 16, 20, 24, 28): eight
// disjoint four-bank windows, no conflict. Cost is 1,024 B of shared:
// 49,700 B a block, still two resident blocks (99,400 of 102,400).
static constexpr int hs_pad = hm_row_pad;
static_assert((hs_pad * 2) % 16 == 0,
              "a padded row keeps the 16 B boundary a staged chunk needs");

/// One thread's share of a staged activation chunk, held across a k step.
struct HsActivation {
    float value[hs_act_steps];
    float gain;
};

__device__ __forceinline__ void hs_activation_fetch(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight, int base, int live,
    int hyper, int kc, HsActivation *into) {
    assert(into != nullptr);
    assert(kc >= 0);
    assert(kc < hyper);

    const int offset = static_cast<int>(threadIdx.x) % hm_tile_k;
    const int token0 = static_cast<int>(threadIdx.x) / hm_tile_k;
    into->gain = 1.0f + ew_hc_weight(norm_weight[kc + offset]);
#pragma unroll
    for (int step = 0; step < hs_act_steps; ++step) {
        const int token = token0 + step * hs_act_stride;
        // A partial block reads zeros for its dead rows: the tile keeps its
        // shape, the MMA runs anyway, and the epilogues drop those rows.
        into->value[step] =
            token < live
                ? hyper_input[static_cast<long>(base + token) * hyper + kc +
                              offset]
                : 0.0f;
    }
}

// Stages one k chunk of the normalised stream as a single bf16 term: the same
// three factors in the same order as `ew_hc_stage`, rounded once. `A_STRIDE` is
// `hm_tile_k`, or `hm_tile_k + hs_pad` for the conflict-free layout.
//
// **The one-term block's injection dot is accumulated here, from the value this
// staging already holds**, and that is an identity rather than a reassociation:
// the shipped dot gave each lane the k of one residue class mod 32 in ascending
// k (`k = step * 32 + lane`) and reduced with `ew_warp_sum` over the 32 lanes,
// and this staging's thread holds the column `kc + threadIdx.x % 32` for the
// tokens `token0 + step * 8` with `kc` ascending by 32 — the same terms in the
// same order per lane, and warp `w`'s 32 lanes are the same token set
// (`w, w + 8, w + 16, w + 24`). `hm_tile_k == ew_warp` is the whole of it.
//
// What it removes is the block's fourth pass over the activation: the injection
// staged the same `(value * scale) * (1 + w)` into shared as f32 and dotted it
// there, 1.31 MB a block of global loads (11,796 stall samples on the consume
// line, `--section SourceCounters`) plus 64 barriers and 205 KB of shared
// traffic. `tools/bench/hyper_single_phases.cu` prices it: 0 of 5,242,880
// `mixed` values and 0 of 8,192 `injection` values differ from the four-pass
// block, and the launch goes 1.607 -> 1.565 ms (1.027x).
template <int A_STRIDE>
__device__ __forceinline__ void hs_activation_store(
    const HsActivation &from, const float *__restrict__ scales,
    __nv_bfloat16 *a, int hidden, int kc, int streams,
    const __nv_bfloat16 *__restrict__ inject_weight, int hyper,
    float (*total)[hm_streams]) {
    assert(a != nullptr);
    assert(kc >= 0);
    assert(A_STRIDE >= hm_tile_k);
    assert(hm_tile_k == ew_warp);

    const int stream = kc / hidden;
    assert(stream < streams);
    const int offset = static_cast<int>(threadIdx.x) % hm_tile_k;
    const int token0 = static_cast<int>(threadIdx.x) / hm_tile_k;
    // `nullptr` is the block with no injection (`use_combine = false`) and the
    // second pass of a `row0` walk longer than one chunk: the dot is over the
    // whole contraction, so it is accumulated once.
    assert((inject_weight == nullptr) == (total == nullptr));
    const bool inject = inject_weight != nullptr;
    float weight[hm_streams];
    if (inject) {
        assert(hyper > 0);
#pragma unroll
        for (int row = 0; row < hm_streams; ++row) {
            weight[row] = ew_hc_weight(
                inject_weight[static_cast<long>(row) * hyper + kc + offset]);
        }
    }
#pragma unroll
    for (int step = 0; step < hs_act_steps; ++step) {
        const int token = token0 + step * hs_act_stride;
        const float scaled =
            (from.value[step] * scales[token * streams + stream]) * from.gain;
        a[token * A_STRIDE + offset] = __float2bfloat16(scaled);
        if (inject) {
#pragma unroll
            for (int row = 0; row < hm_streams; ++row) {
                total[step][row] += scaled * weight[row];
            }
        }
    }
}

// `down`: the low-rank vector of the block's 32 tokens, one MMA per n-tile and
// k step (the activation is one bf16 term and the weights need no round at
// all), silu at the end, and the result rounded once into the bf16 vector `up`
// reads. `mixv` never leaves shared. `A_STRIDE` and `PAD` are the layout's:
// `hm_tile_k` / `lowrank` shipped, `+ hs_pad` for the conflict-free rows.
template <int A_STRIDE, int PAD>
__device__ __forceinline__ void hs_down(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mix_down,
    const __nv_bfloat16 *__restrict__ inject_weight,
    float *__restrict__ injection, __nv_bfloat16 *a, __nv_bfloat16 *b_tile,
    __nv_bfloat16 *mixv, const float *scales, int base, int live, int hyper,
    int hidden, int streams, int lowrank, int warp, int group, int quad) {
    assert(mixv != nullptr);
    assert(lowrank % hm_down_rows == 0);
    assert(live > 0);
    assert((inject_weight == nullptr) == (injection == nullptr));

    const float divisor = static_cast<float>(streams);
    const int mv_stride = PAD != 0 ? lowrank + hs_pad : lowrank;
    float total[hs_act_steps][hm_streams];
#pragma unroll
    for (int step = 0; step < hs_act_steps; ++step) {
#pragma unroll
        for (int row = 0; row < hm_streams; ++row) {
            total[step][row] = 0.0f;
        }
    }
    for (int row0 = 0; row0 < lowrank; row0 += hm_down_rows) {
        float acc[hm_down_tiles][hs_m_tiles][4];
#pragma unroll
        for (int tile = 0; tile < hm_down_tiles; ++tile) {
#pragma unroll
            for (int m = 0; m < hs_m_tiles; ++m) {
#pragma unroll
                for (int value = 0; value < 4; ++value) {
                    acc[tile][m][value] = 0.0f;
                }
            }
        }
        uint4 raw[hm_chunks_down];
        hm_fetch_down(mix_down, row0, 0, hyper, raw);
        HsActivation activation;
        hs_activation_fetch(hyper_input, norm_weight, base, live, hyper, 0,
                            &activation);
        for (int kc = 0; kc < hyper; kc += hm_tile_k) {
            __syncthreads();
            const bool inject = inject_weight != nullptr && row0 == 0;
            hs_activation_store<A_STRIDE>(
                activation, scales, a, hidden, kc, streams,
                inject ? inject_weight : nullptr, hyper,
                inject ? total : nullptr);
            hm_store_slab(b_tile, raw, hm_chunks_down, hm_tile_k / 8);
            __syncthreads();
            // The next slab's and the next activation chunk's global reads are
            // in flight under this slab's MMA work.
            const int next = kc + hm_tile_k;
            if (next < hyper) {
                hm_fetch_down(mix_down, row0, next, hyper, raw);
                hs_activation_fetch(hyper_input, norm_weight, base, live, hyper,
                                    next, &activation);
            }
#pragma unroll
            for (int half = 0; half < hm_tile_k / 16; ++half) {
                const int k_low = half * 16 + 2 * quad;
                uint32_t words[hs_m_tiles][4];
#pragma unroll
                for (int m = 0; m < hs_m_tiles; ++m) {
                    hm_a_words(a, A_STRIDE, m, group, k_low, words[m]);
                }
                const __nv_bfloat16 *rows = b_tile + warp * hm_down_tiles * 8 *
                                                         hm_slab_stride;
#pragma unroll
                for (int tile = 0; tile < hm_down_tiles; ++tile) {
                    const int n = tile * 8 + group;
                    const __nv_bfloat16 *b_row = rows + n * hm_slab_stride;
                    const uint32_t b0 = hm_pair(b_row, k_low);
                    const uint32_t b1 = hm_pair(b_row, k_low + 8);
#pragma unroll
                    for (int m = 0; m < hs_m_tiles; ++m) {
                        hm_mma(acc[tile][m], words[m], b0, b1);
                    }
                }
            }
        }
#pragma unroll
        for (int tile = 0; tile < hm_down_tiles; ++tile) {
            const int column = warp * hm_down_tiles * 8 + tile * 8 + 2 * quad;
#pragma unroll
            for (int m = 0; m < hs_m_tiles; ++m) {
                const int low_token = m * 16 + group;
                const int high_token = low_token + 8;
#pragma unroll
                for (int value = 0; value < 2; ++value) {
                    const int at = column + value;
                    assert(at < lowrank);
                    const float first = ew_activate(
                        acc[tile][m][value] / divisor, activation_silu);
                    const float second = ew_activate(
                        acc[tile][m][value + 2] / divisor, activation_silu);
                    if (low_token < live) {
                        mixv[low_token * mv_stride + at] =
                            __float2bfloat16(first);
                    }
                    if (high_token < live) {
                        mixv[high_token * mv_stride + at] =
                            __float2bfloat16(second);
                    }
                }
            }
        }
    }
    __syncthreads();
    if (inject_weight != nullptr) {
        assert(injection != nullptr);
        // One reduction per (token, injection row). Warp `w` holds the four
        // tokens `w, w + 8, w + 16, w + 24`, and its 32 lanes the 32 residue
        // classes of k, which is the butterfly the four-pass dot ran.
        const int lane = static_cast<int>(threadIdx.x) % ew_warp;
        const int token0 = static_cast<int>(threadIdx.x) / hm_tile_k;
        assert(hm_tile_k == ew_warp);
#pragma unroll
        for (int step = 0; step < hs_act_steps; ++step) {
            const int token = token0 + step * hs_act_stride;
#pragma unroll
            for (int row = 0; row < hm_streams; ++row) {
                const float reduced = ew_warp_sum(total[step][row]);
                if (lane == 0 && token < live) {
                    injection[static_cast<long>(base + token) * streams + row] =
                        2.0f * ew_sigmoid(reduced / divisor);
                }
            }
        }
    }
}

// `up` and the mean over the streams: one window of `hidden` at a time, each
// warp one stream's slice of it, one MMA per n-tile and k step, and the sigmoid
// mix weights left in shared memory. `mixed` is the weighted mean of the same
// window of the normalised stream divided by the stream count — the f32 forms'
// own expression. `PAD` is `mixv`'s row stride, as in `hs_down`. `LDM` loads
// the MMA fragments through `ldmatrix` (16 B aligned layout only); `PF2`
// prefetches the window's epilogue activation lines into L2 while the k loop
// runs — a cache hint and a different load instruction, no value moves.
template <int PAD, int PF = 0, int LDM = 0, int PF2 = 0>
__device__ __forceinline__ void hs_up(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mix_up, float *__restrict__ mixed,
    const __nv_bfloat16 *mixv, __nv_bfloat16 *b_tile, const float *scales,
    int base, int live, int hyper, int hidden, int streams, int lowrank,
    int warp, int group, int quad) {
    assert(mixed != nullptr);
    assert(live > 0);
    assert(live <= hs_tokens);
    assert(hidden % hm_up_columns == 0);
    assert(streams == hm_up_tiles);

    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int column0 = warp * hm_up_width;
    const float divisor = static_cast<float>(streams);
    const int mv_stride = PAD != 0 ? lowrank + hs_pad : lowrank;
    for (int h0 = 0; h0 < hidden; h0 += hm_up_columns) {
        float acc[hm_up_tiles][hs_m_tiles][4];
#pragma unroll
        for (int tile = 0; tile < hm_up_tiles; ++tile) {
#pragma unroll
            for (int m = 0; m < hs_m_tiles; ++m) {
#pragma unroll
                for (int value = 0; value < 4; ++value) {
                    acc[tile][m][value] = 0.0f;
                }
            }
        }
        // `PF` issues every activation and gain load of the epilogue here, at
        // the window's start, so the k loop's MMA work covers their latency.
        // The values and the order the epilogue consumes them are unchanged.
        float2 pre_low[hs_m_tiles][hm_up_tiles];
        float2 pre_high[hs_m_tiles][hm_up_tiles];
        float2 pre_gain[hm_up_tiles];
        if constexpr (PF != 0) {
            const int column = h0 + column0 + 2 * quad;
#pragma unroll
            for (int tile = 0; tile < hm_up_tiles; ++tile) {
                const long g = static_cast<long>(tile) * hidden + column;
                const __nv_bfloat162 gains =
                    *reinterpret_cast<const __nv_bfloat162 *>(norm_weight + g);
                pre_gain[tile] = make_float2(
                    1.0f + __bfloat162float(__low2bfloat16(gains)),
                    1.0f + __bfloat162float(__high2bfloat16(gains)));
            }
#pragma unroll
            for (int m = 0; m < hs_m_tiles; ++m) {
                const int low_token = m * 16 + group;
                const int high_token = low_token + 8;
#pragma unroll
                for (int tile = 0; tile < hm_up_tiles; ++tile) {
                    const long g = static_cast<long>(tile) * hidden + column;
                    pre_low[m][tile] =
                        low_token < live
                            ? *reinterpret_cast<const float2 *>(
                                  hyper_input +
                                  static_cast<long>(base + low_token) * hyper +
                                      g)
                            : make_float2(0.0f, 0.0f);
                    pre_high[m][tile] =
                        high_token < live
                            ? *reinterpret_cast<const float2 *>(
                                  hyper_input +
                                  static_cast<long>(base + high_token) * hyper +
                                      g)
                            : make_float2(0.0f, 0.0f);
                }
            }
        }
        uint4 raw[hm_chunks_up];
        hm_fetch_up(mix_up, h0, 0, hidden, lowrank, raw);
        if constexpr (PF2 != 0) {
            // The epilogue reads 32 tokens x 4 streams x 64 columns of the f32
            // activation at the end of this window, and every line is a DRAM
            // miss: 84 MB per launch against a 32 MB L2. One 128 B line a
            // thread covers the whole read (32 tokens x 4 streams x 2 lines =
            // 256 threads), issued here so the k loop's MMA work covers the
            // fill. A hint only: the epilogue's values and loads are unchanged.
            const int line_token = static_cast<int>(threadIdx.x) / 8;
            const int line_stream =
                (static_cast<int>(threadIdx.x) / 2) % hm_streams;
            const int line_half = static_cast<int>(threadIdx.x) % 2;
            if (line_token < live) {
                const float *line =
                    hyper_input +
                    static_cast<long>(base + line_token) * hyper +
                    static_cast<long>(line_stream) * hidden + h0 +
                    line_half * 32;
                asm volatile("prefetch.global.L2 [%0];\n" ::"l"(line));
            }
        }
        for (int kc = 0; kc < lowrank; kc += hm_tile_k) {
            __syncthreads();
            hm_store_slab(b_tile, raw, hm_chunks_up, hm_tile_k / 8);
            __syncthreads();
            const int next = kc + hm_tile_k;
            if (next < lowrank) {
                hm_fetch_up(mix_up, h0, next, hidden, lowrank, raw);
            }
#pragma unroll
            for (int half = 0; half < hm_tile_k / 16; ++half) {
                if constexpr (LDM != 0) {
                    uint32_t words[hs_m_tiles][4];
#pragma unroll
                    for (int m = 0; m < hs_m_tiles; ++m) {
                        hs_ldm_a(mixv, mv_stride, m, lane, kc + half * 16,
                                 words[m]);
                    }
                    uint32_t b01[4];
                    uint32_t b23[4];
                    hs_ldm_b(b_tile, column0, hm_up_columns, lane, half, b01);
                    hs_ldm_b(b_tile, 2 * hm_up_columns + column0,
                             hm_up_columns, lane, half, b23);
#pragma unroll
                    for (int m = 0; m < hs_m_tiles; ++m) {
                        hm_mma(acc[0][m], words[m], b01[0], b01[1]);
                        hm_mma(acc[1][m], words[m], b01[2], b01[3]);
                        hm_mma(acc[2][m], words[m], b23[0], b23[1]);
                        hm_mma(acc[3][m], words[m], b23[2], b23[3]);
                    }
                } else {
                    const int k_low = half * 16 + 2 * quad;
                    uint32_t words[hs_m_tiles][4];
#pragma unroll
                    for (int m = 0; m < hs_m_tiles; ++m) {
                        hm_a_words(mixv, mv_stride, m, group, kc + k_low,
                                   words[m]);
                    }
#pragma unroll
                    for (int tile = 0; tile < hm_up_tiles; ++tile) {
                        // `tile` is the stream: its n8 tile of this warp's
                        // columns.
                        const int n = tile * hm_up_columns + column0 + group;
                        const __nv_bfloat16 *b_row =
                            b_tile + n * hm_slab_stride;
                        const uint32_t b0 = hm_pair(b_row, k_low);
                        const uint32_t b1 = hm_pair(b_row, k_low + 8);
#pragma unroll
                        for (int m = 0; m < hs_m_tiles; ++m) {
                            hm_mma(acc[tile][m], words[m], b0, b1);
                        }
                    }
                }
            }
        }
        // The mean over the streams, in the lane that accumulated all four of
        // them: `acc[tile]` is stream `tile` for this warp's columns. Ascending
        // stream order and the scalar form's own association, two adjacent
        // columns at a time as 8 B accesses.
#pragma unroll
        for (int m = 0; m < hs_m_tiles; ++m) {
            const int low_token = m * 16 + group;
            const int high_token = low_token + 8;
            const int column = h0 + column0 + 2 * quad;
            float2 low_total = make_float2(0.0f, 0.0f);
            float2 high_total = make_float2(0.0f, 0.0f);
            // Every stream's global read is issued before the first of them is
            // consumed. The four reads are independent and the accumulation
            // over them is not, so interleaving them with the arithmetic left
            // one exposed L2 latency per stream: the two `raw * scale`
            // multiplies hold 18,230 of the walk-2,048 launch's stall samples
            // (`--section SourceCounters`), the largest exposed-load term in
            // the block. Same factors, same order, same accumulation order, so
            // the values are unchanged.
            float2 raw_low[hm_up_tiles];
            float2 raw_high[hm_up_tiles];
            float2 gain[hm_up_tiles];
            if constexpr (PF != 0) {
#pragma unroll
                for (int tile = 0; tile < hm_up_tiles; ++tile) {
                    raw_low[tile] = pre_low[m][tile];
                    raw_high[tile] = pre_high[m][tile];
                    gain[tile] = pre_gain[tile];
                }
            } else {
#pragma unroll
                for (int tile = 0; tile < hm_up_tiles; ++tile) {
                    const long g = static_cast<long>(tile) * hidden + column;
                    const __nv_bfloat162 gains =
                        *reinterpret_cast<const __nv_bfloat162 *>(norm_weight +
                                                                    g);
                    gain[tile] = make_float2(
                        1.0f + __bfloat162float(__low2bfloat16(gains)),
                        1.0f + __bfloat162float(__high2bfloat16(gains)));
                    if (low_token < live) {
                        raw_low[tile] = *reinterpret_cast<const float2 *>(
                            hyper_input +
                            static_cast<long>(base + low_token) * hyper + g);
                    }
                    if (high_token < live) {
                        raw_high[tile] = *reinterpret_cast<const float2 *>(
                            hyper_input +
                            static_cast<long>(base + high_token) * hyper + g);
                    }
                }
            }
#pragma unroll
            for (int tile = 0; tile < hm_up_tiles; ++tile) {
                if (low_token < live) {
                    const float scale = scales[low_token * streams + tile];
                    low_total.x += ew_sigmoid(acc[tile][m][0]) *
                                   ((raw_low[tile].x * scale) * gain[tile].x);
                    low_total.y += ew_sigmoid(acc[tile][m][1]) *
                                   ((raw_low[tile].y * scale) * gain[tile].y);
                }
                if (high_token < live) {
                    const float scale = scales[high_token * streams + tile];
                    high_total.x += ew_sigmoid(acc[tile][m][2]) *
                                    ((raw_high[tile].x * scale) * gain[tile].x);
                    high_total.y += ew_sigmoid(acc[tile][m][3]) *
                                    ((raw_high[tile].y * scale) * gain[tile].y);
                }
            }
            if (low_token < live) {
                const long at =
                    static_cast<long>(base + low_token) * hidden + column;
                *reinterpret_cast<float2 *>(mixed + at) =
                    make_float2(low_total.x / divisor, low_total.y / divisor);
            }
            if (high_token < live) {
                const long at =
                    static_cast<long>(base + high_token) * hidden + column;
                *reinterpret_cast<float2 *>(mixed + at) =
                    make_float2(high_total.x / divisor, high_total.y / divisor);
            }
        }
    }
}

// One block of the one-term mixer at M = 32. `-1` means "take the runtime
// argument", exactly as `hm_block` does, so the production geometry folds and
// every other geometry the assertions accept still runs. `PAD` selects the
// conflict-free row strides for `a` and `mixv`, which is layout rather than
// arithmetic and moves no value. The injection needs no phase of its own: its
// dot is accumulated inside `hs_down`'s activation staging, from the values
// that loop already holds (see `hs_activation_store`).
template <int HIDDEN, int STREAMS, int LOWRANK, int PAD>
__device__ __forceinline__ void hs_block(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mix_down,
    const __nv_bfloat16 *__restrict__ mix_up,
    const __nv_bfloat16 *__restrict__ inject_weight, float *__restrict__ mixed,
    float *__restrict__ injection, float *shared, int tokens, int hidden_rt,
    int streams_rt, int lowrank_rt, float eps) {
    assert(shared != nullptr);
    assert(hidden_rt > 0);
    assert(streams_rt == hm_streams);
    assert(tokens > 0);
    const int hidden = HIDDEN > 0 ? HIDDEN : hidden_rt;
    const int streams = STREAMS > 0 ? STREAMS : streams_rt;
    const int lowrank = LOWRANK > 0 ? LOWRANK : lowrank_rt;
    assert(hidden % hm_tile_k == 0);
    assert(hidden % hm_up_columns == 0);
    assert(lowrank % hm_tile_k == 0);
    assert(lowrank % hm_down_rows == 0);

    const int hyper = streams * hidden;
    const int base = static_cast<int>(blockIdx.x) * hs_tokens;
    const int live = ew_min_int(hs_tokens, tokens - base);
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const int group = lane / 4;
    const int quad = lane % 4;
    assert(live > 0);
    assert(base + live <= tokens);
    assert(hyper % hm_inject_k == 0);
    assert(group < 8);

    // The same layout as `hm_block`'s, one term shorter: `b_tile` is `down`'s
    // weight slab or the injection's f32 activation, `a` is one staged chunk of
    // the normalised stream, `mixv` is the low-rank vector of the 32 tokens.
    // `PAD` widens the last two rows by `hs_pad`, which is the whole of the
    // layout difference: 49,700 B a block against 48,676.
    constexpr int a_stride = PAD != 0 ? hm_tile_k + hs_pad : hm_tile_k;
    float *const b_tile = shared;
    float *const scales = b_tile + hm_b_rows * hm_slab_stride / 2;
    float *const red = scales + hs_tokens * streams;
    __nv_bfloat16 *const a =
        reinterpret_cast<__nv_bfloat16 *>(red + ew_scratch);
    __nv_bfloat16 *const mixv = a + hs_tokens * a_stride;

    // One scale per stream of each token, one warp per (token, stream) pair.
    for (int round = 0; round < hs_tokens * streams / ew_warps; ++round) {
        const int pair = round * ew_warps + warp;
        const int token = pair / streams;
        const int stream = pair % streams;
        assert(token < hs_tokens);
        float sum_squares = 0.0f;
        if (token < live) {
            const float *row = hyper_input +
                               static_cast<long>(base + token) * hyper +
                               static_cast<long>(stream) * hidden;
            for (int i = lane; i < hidden; i += ew_warp) {
                const float value = row[i];
                sum_squares += value * value;
            }
        }
        const float total = ew_warp_sum(sum_squares);
        const float mean = total / static_cast<float>(hidden);
        if (lane == 0) {
            scales[token * streams + stream] = 1.0f / sqrtf(mean + eps);
        }
    }
    __syncthreads();

    hs_down<a_stride, PAD>(hyper_input, norm_weight, mix_down, inject_weight,
                           injection, a,
                           reinterpret_cast<__nv_bfloat16 *>(b_tile), mixv,
                           scales, base, live, hyper, hidden, streams, lowrank,
                           warp, group, quad);
    hs_up<PAD>(hyper_input, norm_weight, mix_up, mixed, mixv,
               reinterpret_cast<__nv_bfloat16 *>(b_tile), scales, base, live,
               hyper, hidden, streams, lowrank, warp, group, quad);
}

// The one-term form of `ew_hyper_mma_bf16`: same arguments, same block size,
// 32 tokens a block instead of 16, one bf16 term instead of two. It is the
// shipped default since the one-term arm passed the KLD gate; see the note
// above.
extern "C" __global__ void __launch_bounds__(ew_threads, 2)
ew_hyper_mma_single_bf16(const float *__restrict__ hyper_input,
                         const __nv_bfloat16 *__restrict__ norm_weight,
                         const __nv_bfloat16 *__restrict__ mix_down,
                         const __nv_bfloat16 *__restrict__ mix_up,
                         const __nv_bfloat16 *__restrict__ inject_weight,
                         float *__restrict__ mixed,
                         float *__restrict__ injection, int tokens, int hidden,
                         int streams, int lowrank, float eps) {
    extern __shared__ float shared[];
    assert(hidden > 0);
    assert(streams == hm_streams);
    assert(tokens > 0);
    if (hidden == hm_prod_hidden && streams == hm_prod_streams &&
        lowrank == hm_prod_lowrank) {
        hs_block<hm_prod_hidden, hm_prod_streams, hm_prod_lowrank, 0>(
            hyper_input, norm_weight, mix_down, mix_up, inject_weight, mixed,
            injection, shared, tokens, hidden, streams, lowrank, eps);
    } else {
        hs_block<-1, -1, -1, 0>(hyper_input, norm_weight, mix_down, mix_up,
                                inject_weight, mixed, injection, shared, tokens,
                                hidden, streams, lowrank, eps);
    }
}

// The same block with the conflict-free row strides for `a` and `mixv`
// (`INFERNO_HYPER_LAYOUT=1`). It computes the same values in the same order —
// every one of `mixed` and `injection` is byte-identical to
// `ew_hyper_mma_single_bf16` — so the gate is the digest pair and no KL is
// spent. Both entry points accumulate the injection dot in `hs_down`'s staging
// loop, so the form is the same at every geometry.
//
// Priced at the walk-2,048 launch (64 blocks, `tools/bench/hyper_single_phases.cu`):
// 2.205 ms -> 2.046 ms for the strides alone, 1.905 ms for the staging alone,
// 1.786 ms for both, against the shipped entry point's 2.191 ms.
extern "C" __global__ void __launch_bounds__(ew_threads, 2)
ew_hyper_mma_single_layout_bf16(const float *__restrict__ hyper_input,
                                const __nv_bfloat16 *__restrict__ norm_weight,
                                const __nv_bfloat16 *__restrict__ mix_down,
                                const __nv_bfloat16 *__restrict__ mix_up,
                                const __nv_bfloat16 *__restrict__ inject_weight,
                                float *__restrict__ mixed,
                                float *__restrict__ injection, int tokens,
                                int hidden, int streams, int lowrank, float eps) {
    extern __shared__ float shared[];
    assert(hidden > 0);
    assert(streams == hm_streams);
    assert(tokens > 0);
    if (hidden == hm_prod_hidden && streams == hm_prod_streams &&
        lowrank == hm_prod_lowrank) {
        hs_block<hm_prod_hidden, hm_prod_streams, hm_prod_lowrank, 1>(
            hyper_input, norm_weight, mix_down, mix_up, inject_weight, mixed,
            injection, shared, tokens, hidden, streams, lowrank, eps);
    } else {
        hs_block<-1, -1, -1, 1>(hyper_input, norm_weight, mix_down, mix_up,
                                inject_weight, mixed, injection, shared, tokens,
                                hidden, streams, lowrank, eps);
    }
}

// The one-term block with its scale pass and `down` staging fused onto one
// global read of the activation (`INFERNO_HYPER_READ_FUSED=1`).
//
// The shipped block reads the 84 MB activation three times: a scale pass
// (`sum_squares` per token and stream), the `down` staging loop, and the `up`
// epilogue. This form deletes the first: the `down` loop walks the streams in
// order, accumulates the sum of squares from the values the staging already
// holds (`ss`, the same per-lane order and the same warp reduction, so the
// scales are the shipped ones bit for bit), stages the *unnormalised* value
// `bf16(v * gain)`, and rescales the stream's MMA accumulator by the stream's
// scale once the stream's columns are done.
//
// The running `down` accumulator is kept in the `mixv` buffer, which is unused
// until the last stream completes, as f16 (`running`): f16's 10-bit mantissa is
// 2^-11 = 4.9e-4 relative, below the 2^-9 = 2e-3 rounding the `mixv` output
// already takes, and the buffer is sized exactly for `32 x lowrank` 2 B values.
// The last stream writes the finished `bf16(silu(total / streams))` into the
// same slots, so no extra bytes are staged.
//
// This is a reassociation, not a layout change: `bf16(v * gain) * scale` and
// `bf16((v * scale) * gain)` round the same product in different places, so
// the entry point is a KLD arm and not a digest gate.
template <int A_STRIDE>
__device__ __forceinline__ void hs_activation_store_fused(
    const HsActivation &from, __nv_bfloat16 *a, int kc,
    const __nv_bfloat16 *__restrict__ inject_weight, int hyper, float *ss,
    float (*total)[hm_streams]) {
    assert(a != nullptr);
    assert(A_STRIDE >= hm_tile_k);
    assert(hm_tile_k == ew_warp);
    assert((inject_weight == nullptr) == (total == nullptr));

    const int offset = static_cast<int>(threadIdx.x) % hm_tile_k;
    const int token0 = static_cast<int>(threadIdx.x) / hm_tile_k;
    const bool inject = inject_weight != nullptr;
    float weight[hm_streams];
    if (inject) {
        assert(hyper > 0);
#pragma unroll
        for (int row = 0; row < hm_streams; ++row) {
            weight[row] = ew_hc_weight(
                inject_weight[static_cast<long>(row) * hyper + kc + offset]);
        }
    }
#pragma unroll
    for (int step = 0; step < hs_act_steps; ++step) {
        const int token = token0 + step * hs_act_stride;
        const float value = from.value[step];
        ss[step] += value * value;
        const float unnorm = value * from.gain;
        a[token * A_STRIDE + offset] = __float2bfloat16(unnorm);
        if (inject) {
#pragma unroll
            for (int row = 0; row < hm_streams; ++row) {
                total[step][row] += unnorm * weight[row];
            }
        }
    }
}

template <int A_STRIDE, int PAD>
__device__ __forceinline__ void hs_down_fused(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mix_down,
    const __nv_bfloat16 *__restrict__ inject_weight,
    float *__restrict__ injection, __nv_bfloat16 *a, __nv_bfloat16 *b_tile,
    __nv_bfloat16 *mixv, float *scales, int base, int live, int hyper,
    int hidden, int streams, int lowrank, float eps, int warp, int group,
    int quad) {
    assert(mixv != nullptr);
    assert(live > 0);
    assert(lowrank == hm_down_rows);
    assert(hidden % hm_tile_k == 0);
    assert((inject_weight == nullptr) == (injection == nullptr));

    const float divisor = static_cast<float>(streams);
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int token0 = static_cast<int>(threadIdx.x) / hm_tile_k;
    assert(hm_tile_k == ew_warp);
    const int mv_stride = PAD != 0 ? lowrank + hs_pad : lowrank;
    __half *const running = reinterpret_cast<__half *>(mixv);

    float acc[hm_down_tiles][hs_m_tiles][4];
    float ss[hs_act_steps];
    float total[hs_act_steps][hm_streams];
#pragma unroll
    for (int tile = 0; tile < hm_down_tiles; ++tile) {
#pragma unroll
        for (int m = 0; m < hs_m_tiles; ++m) {
#pragma unroll
            for (int value = 0; value < 4; ++value) {
                acc[tile][m][value] = 0.0f;
            }
        }
    }
#pragma unroll
    for (int step = 0; step < hs_act_steps; ++step) {
        ss[step] = 0.0f;
#pragma unroll
        for (int row = 0; row < hm_streams; ++row) {
            total[step][row] = 0.0f;
        }
    }
    uint4 raw[hm_chunks_down];
    hm_fetch_down(mix_down, 0, 0, hyper, raw);
    HsActivation activation;
    hs_activation_fetch(hyper_input, norm_weight, base, live, hyper, 0,
                        &activation);
    for (int kc = 0; kc < hyper; kc += hm_tile_k) {
        __syncthreads();
        const bool inject = inject_weight != nullptr;
        hs_activation_store_fused<A_STRIDE>(
            activation, a, kc, inject ? inject_weight : nullptr, hyper, ss,
            inject ? total : nullptr);
        hm_store_slab(b_tile, raw, hm_chunks_down, hm_tile_k / 8);
        __syncthreads();
        const int next = kc + hm_tile_k;
        if (next < hyper) {
            hm_fetch_down(mix_down, 0, next, hyper, raw);
            hs_activation_fetch(hyper_input, norm_weight, base, live, hyper,
                                next, &activation);
        }
        const __nv_bfloat16 *rows =
            b_tile + warp * hm_down_tiles * 8 * hm_slab_stride;
#pragma unroll
        for (int half = 0; half < hm_tile_k / 16; ++half) {
            uint32_t words[hs_m_tiles][4];
#pragma unroll
            for (int m = 0; m < hs_m_tiles; ++m) {
                hs_ldm_a(a, A_STRIDE, m, lane, half * 16, words[m]);
            }
            uint32_t b01[4];
            uint32_t b23[4];
            uint32_t b4[2];
            hs_ldm_b(b_tile, warp * hm_down_tiles * 8, 8, lane, half, b01);
            hs_ldm_b(b_tile, warp * hm_down_tiles * 8 + 16, 8, lane, half, b23);
            hs_ldm_b_last(rows, 32, lane, half, b4);
#pragma unroll
            for (int m = 0; m < hs_m_tiles; ++m) {
                hm_mma(acc[0][m], words[m], b01[0], b01[1]);
                hm_mma(acc[1][m], words[m], b01[2], b01[3]);
                hm_mma(acc[2][m], words[m], b23[0], b23[1]);
                hm_mma(acc[3][m], words[m], b23[2], b23[3]);
                hm_mma(acc[4][m], words[m], b4[0], b4[1]);
            }
        }
        if (kc % hidden == hidden - hm_tile_k) {
            const int stream = kc / hidden;
            // Publish this stream's scales; `ss` is overwritten with them so
            // the lane-0 injection reduction can use them without a live copy.
#pragma unroll
            for (int step = 0; step < hs_act_steps; ++step) {
                const int token = token0 + step * hs_act_stride;
                const float sum = ew_warp_sum(ss[step]);
                const float mean = sum / static_cast<float>(hidden);
                ss[step] = 1.0f / sqrtf(mean + eps);
                if (lane == 0) {
                    scales[token * streams + stream] = ss[step];
                }
            }
            const bool last = stream == streams - 1;
            // The injection dot's running sum across streams is kept in the
            // kernel's own `injection` output (f32, one slot per token and row,
            // written and read only by this warp's lane 0): a second shared
            // buffer would push the block past the 50,176 B a second resident
            // block may hold. The last stream writes the final `2 sigmoid`.
            if (inject_weight != nullptr) {
#pragma unroll
                for (int step = 0; step < hs_act_steps; ++step) {
                    const int token = token0 + step * hs_act_stride;
#pragma unroll
                    for (int row = 0; row < hm_streams; ++row) {
                        const float reduced = ew_warp_sum(total[step][row]);
                        if (lane == 0 && token < live) {
                            const long at =
                                static_cast<long>(base + token) * streams + row;
                            const float term = reduced * ss[step];
                            const float sum =
                                stream == 0 ? term : injection[at] + term;
                            injection[at] =
                                last ? 2.0f * ew_sigmoid(sum / divisor) : sum;
                        }
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (int tile = 0; tile < hm_down_tiles; ++tile) {
                const int column =
                    warp * hm_down_tiles * 8 + tile * 8 + 2 * quad;
#pragma unroll
                for (int m = 0; m < hs_m_tiles; ++m) {
                    const int low_token = m * 16 + group;
                    const int high_token = low_token + 8;
                    const float scale_low =
                        scales[low_token * streams + stream];
                    const float scale_high =
                        scales[high_token * streams + stream];
#pragma unroll
                    for (int value = 0; value < 2; ++value) {
                        const int at = column + value;
                        if (low_token < live) {
                            const int slot = low_token * mv_stride + at;
                            const float prev = stream == 0
                                                   ? 0.0f
                                                   : __half2float(running[slot]);
                            const float sum =
                                prev + scale_low * acc[tile][m][value];
                            if (last) {
                                mixv[slot] = __float2bfloat16(ew_activate(
                                    sum / divisor, activation_silu));
                            } else {
                                running[slot] = __float2half_rn(sum);
                            }
                        }
                        if (high_token < live) {
                            const int slot = high_token * mv_stride + at;
                            const float prev = stream == 0
                                                   ? 0.0f
                                                   : __half2float(running[slot]);
                            const float sum =
                                prev + scale_high * acc[tile][m][value + 2];
                            if (last) {
                                mixv[slot] = __float2bfloat16(ew_activate(
                                    sum / divisor, activation_silu));
                            } else {
                                running[slot] = __float2half_rn(sum);
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int tile = 0; tile < hm_down_tiles; ++tile) {
#pragma unroll
                for (int m = 0; m < hs_m_tiles; ++m) {
#pragma unroll
                    for (int value = 0; value < 4; ++value) {
                        acc[tile][m][value] = 0.0f;
                    }
                }
            }
#pragma unroll
            for (int step = 0; step < hs_act_steps; ++step) {
                ss[step] = 0.0f;
#pragma unroll
                for (int row = 0; row < hm_streams; ++row) {
                    total[step][row] = 0.0f;
                }
            }
        }
    }
    __syncthreads();
}

template <int HIDDEN, int STREAMS, int LOWRANK, int PF>
__device__ __forceinline__ void hs_block_fused(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mix_down,
    const __nv_bfloat16 *__restrict__ mix_up,
    const __nv_bfloat16 *__restrict__ inject_weight, float *__restrict__ mixed,
    float *__restrict__ injection, float *shared, int tokens, float eps) {
    assert(shared != nullptr);
    assert(tokens > 0);
    constexpr int hidden = HIDDEN;
    constexpr int streams = STREAMS;
    constexpr int lowrank = LOWRANK;
    constexpr int hyper = streams * hidden;
    static_assert(hidden % hm_tile_k == 0, "whole k chunks");
    static_assert(lowrank == hm_down_rows, "the fused down owns one row walk");
    assert(streams == hm_streams);
    const int base = static_cast<int>(blockIdx.x) * hs_tokens;
    const int live = ew_min_int(hs_tokens, tokens - base);
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const int group = lane / 4;
    const int quad = lane % 4;
    assert(live > 0);
    assert(base + live <= tokens);
    assert(group < 8);

    constexpr int a_stride = hm_tile_k + hs_pad;
    float *const b_tile = shared;
    float *const scales = b_tile + hm_b_rows * hm_slab_stride / 2;
    // `a` and `mixv` start where `scales` ends: 26,112 B and 28,672 B into the
    // request, both 16 B aligned, which is the alignment `ldmatrix` requires
    // and what the `ew_scratch` gap `hs_block` keeps (36 B, putting both at 4)
    // would break. Neither array uses the scratch, and 49,664 B is inside the
    // 49,700 B request the launcher makes. Layout only: no value moves.
    __nv_bfloat16 *const a =
        reinterpret_cast<__nv_bfloat16 *>(scales + hs_tokens * streams);
    __nv_bfloat16 *const mixv = a + hs_tokens * a_stride;

    hs_down_fused<a_stride, 1>(hyper_input, norm_weight, mix_down,
                               inject_weight, injection, a,
                               reinterpret_cast<__nv_bfloat16 *>(b_tile), mixv,
                               scales, base, live, hyper, hidden, streams,
                               lowrank, eps, warp, group, quad);
    hs_up<1, PF, 1, 1>(hyper_input, norm_weight, mix_up, mixed, mixv,
                       reinterpret_cast<__nv_bfloat16 *>(b_tile), scales, base,
                       live, hyper, hidden, streams, lowrank, warp, group,
                       quad);
}

// The fused-read one-term block (`INFERNO_HYPER_READ_FUSED=1`): the layout
// entry point with the scale pass folded into the `down` staging loop. See
// `hs_down_fused` for the identity it keeps and the reassociation it spends.
//
// Two byte-identical cuts sit on top, both in `hs_block_fused`'s own block: the
// MMA fragments load through `ldmatrix` (one shared instruction a warp in
// place of four `LDS.32`, four times fewer per k chunk) and the `up` epilogue's
// activation read is L2-prefetched at the top of each window (`hs_up`'s `PF2`),
// one 128 B line a thread covering the block's whole window read while the k
// loop's MMA work runs. `tools/bench/hyper_single_phases.cu` (walk-2,048 shape,
// card-3 screening session): 1.350 -> 1.159 ms = **1.165x**, 0 of 5,242,880
// `mixed` and 0 of 8,192 `injection` values differ from the shipped fused
// block. The digest pair is the gate.
//
// The current entry binds the folded block only: the generic `hs_block` branch
// that served non-production geometry is gone from the kernel and the launcher
// routes those shapes to `ew_hyper_mma_single_layout_bf16`, the block that
// branch ran. That is 1.046x on the launch in the in-tree bench (1.264 ->
// 1.208 ms, 2 repeats) and byte-identical (digest 0fbd2d6b82aea526 x2 at
// 16,384); `ptxas` 128 registers, 24 B stack / 40 B stores / 24 B loads, 2
// blocks/SM, 49,664 B shared (inside the 49,700 B request the launcher makes).
extern "C" __global__ void __launch_bounds__(ew_threads, 2)
ew_hyper_mma_single_fused_bf16(const float *__restrict__ hyper_input,
                               const __nv_bfloat16 *__restrict__ norm_weight,
                               const __nv_bfloat16 *__restrict__ mix_down,
                               const __nv_bfloat16 *__restrict__ mix_up,
                               const __nv_bfloat16 *__restrict__ inject_weight,
                               float *__restrict__ mixed,
                               float *__restrict__ injection, int tokens,
                               int hidden, int streams, int lowrank, float eps) {
    extern __shared__ float shared[];
    assert(hidden > 0);
    assert(streams == hm_streams);
    assert(tokens > 0);
    // The folded production geometry only: the launcher binds the layout block
    // for any other geometry, which is what the generic branch here ran. That
    // branch's code alone cost the launch 1.046x (bench 1.264 -> 1.208 ms); the
    // entry still spills 24 B stack / 40 B stores / 24 B loads against the
    // standalone folded block's 0.
    assert(hidden == hm_prod_hidden && streams == hm_prod_streams &&
           lowrank == hm_prod_lowrank);
    hs_block_fused<hm_prod_hidden, hm_prod_streams, hm_prod_lowrank, 0>(
        hyper_input, norm_weight, mix_down, mix_up, inject_weight, mixed,
        injection, shared, tokens, eps);
}

// The same fused-read block with `hs_up`'s epilogue loads issued at the start
// of each window (`hs_up`'s `PF`): byte-identical arithmetic to
// `ew_hyper_mma_single_fused_bf16`, the loads overlap the k loop's MMA work.
extern "C" __global__ void __launch_bounds__(ew_threads, 2)
ew_hyper_mma_single_fused_pf_bf16(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mix_down,
    const __nv_bfloat16 *__restrict__ mix_up,
    const __nv_bfloat16 *__restrict__ inject_weight, float *__restrict__ mixed,
    float *__restrict__ injection, int tokens, int hidden, int streams,
    int lowrank, float eps) {
    extern __shared__ float shared[];
    assert(hidden > 0);
    assert(streams == hm_streams);
    assert(tokens > 0);
    assert(hidden == hm_prod_hidden && streams == hm_prod_streams &&
           lowrank == hm_prod_lowrank);
    hs_block_fused<hm_prod_hidden, hm_prod_streams, hm_prod_lowrank, 1>(
        hyper_input, norm_weight, mix_down, mix_up, inject_weight, mixed,
        injection, shared, tokens, eps);
}

// The decode split of `ew_hyper_mix_bf16`, one kernel per phase. The fused
// kernel is one block per token, so a single-token step streams the mix
// weights (two 6.55 MB matrices) through one SM; at the production shape that
// is 2.3 ms of the decode step. These three kernels run the phases over the
// same expressions and the same per-output dot order, so every output is
// bit-identical to the fused kernel; only the block that computes an output
// changes. `normed` is `[hyper]` f32 and `lowrank_values` `[lowrank]` f32,
// both caller-owned; the token count is one.
//
// The dot phases read their weights through `ew_chain_dot_bf16`, so each warp
// stages `ew_chain_tile_floats` floats of weight a step instead of holding one
// pair per lane.
//
// Measured against the box's read floor at the production shape
// (`tools/bench/hyper_decode_phases.cu`, 16 distinct weight matrices so every
// read is a cold DRAM read; the floor for 6.55 MB is 15.1 us = 435 GB/s):
//
//   phase                        before              after
//   down   40 blocks x 8 warps   19.1 us  343 GB/s   16.2 us  410 GB/s  (324 blocks x 1 warp)
//   up     1284 blocks x 8 warps 28.9 us  230 GB/s   16.2 us  404 GB/s  (640 blocks x 4 warps)
//   norm   4 blocks               2.1 us              unchanged
//   chain  (4 launches)          51.0 us             36.1 us
//
// Every arm is byte-identical to the one it replaces: what changed is the
// bytes a warp holds in flight and the number of blocks the grid lands on.
//
// One block per stream for the norm: the fused block runs the four stream
// reductions one after another, and they are independent. A block still owns
// the same 256 threads over the same strided indices and the same `ew_block_sum`
// tree for its stream, so its sum is the fused sum bit for bit.
extern "C" __global__ void __launch_bounds__(ew_threads)
ew_hyper_norm_bf16(const float *__restrict__ hyper_input,
                   const __nv_bfloat16 *__restrict__ norm_weight,
                   float *__restrict__ normed, int hidden, int streams,
                   float eps) {
    extern __shared__ float scratch[];
    const int group_index = static_cast<int>(blockIdx.x);
    assert(group_index < streams);
    const long start = static_cast<long>(group_index) * hidden;
    float sum_squares = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < hidden;
         i += ew_threads) {
        const float value = hyper_input[start + i];
        sum_squares += value * value;
    }
    const float total = ew_block_sum(sum_squares, scratch);
    const float mean = total / static_cast<float>(hidden);
    const float scale = 1.0f / sqrtf(mean + eps);
    for (int i = static_cast<int>(threadIdx.x); i < hidden;
         i += ew_threads) {
        const long index = start + i;
        normed[index] = hyper_input[index] * scale *
                        (1.0f + ew_hc_weight(norm_weight[index]));
    }
}

// One warp per block, one output row a warp: the `lowrank` silu rows of
// `mix_down`, then one `2 * sigmoid` row of `inject_weight` per stream. The
// injection reads `normed` and `inject_weight` and nothing `up` produces, so
// the four tail warps `up` used to spend on it are rows in this grid instead.
//
// One warp a block is what balances the grid: `lowrank + streams` = 324 blocks
// over 36 SMs is nine a SM, where 40 blocks of eight warps put two blocks on
// four SMs and took double their time for it.
extern "C" __global__ void __launch_bounds__(ew_warp)
ew_hyper_down_bf16(const float *__restrict__ normed,
                   const __nv_bfloat16 *__restrict__ mix_down,
                   const __nv_bfloat16 *__restrict__ inject_weight,
                   float *__restrict__ lowrank_values,
                   float *__restrict__ injection, int hyper, int lowrank,
                   int streams) {
    extern __shared__ float shared[];
    // One warp's staging tile, which is all `hyperDownSharedBytes` asks for.
    static_assert(ew_chain_tile_floats == ew_chain_tile, "one warp tile");
    assert(hyper > 0);
    assert(lowrank > 0);
    assert(streams > 0);
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const float divisor = static_cast<float>(streams);
    const int row = static_cast<int>(blockIdx.x);
    assert(row < lowrank + streams);
    if (row < lowrank) {
        float sum = ew_chain_dot_bf16(
            normed, mix_down + static_cast<long>(row) * hyper, shared, hyper);
        sum = ew_warp_sum(sum);
        if (lane == 0) {
            lowrank_values[row] = ew_activate(sum / divisor, activation_silu);
        }
        return;
    }
    assert(inject_weight != nullptr);
    assert(injection != nullptr);
    const int stream = row - lowrank;
    float sum = ew_chain_dot_bf16(
        normed, inject_weight + static_cast<long>(stream) * hyper, shared,
        hyper);
    sum = ew_warp_sum(sum);
    if (lane == 0) {
        injection[stream] = 2.0f * ew_sigmoid(sum / divisor);
    }
}

// One column of `mixed`: every stream's sigmoid weight for that column, and
// the weighted mean of the streams, in one warp. The `Streams` dots are
// independent chains over the same `lowrank` activation, so a lane keeps four
// times the loads in flight that the one-warp-per-(column, stream) layout did,
// and the mean is a register combine rather than a second pass behind a block
// barrier. `Streams` is a template because the accumulators must stay in
// registers.
//
// The arithmetic is the fused block's own: lane `l` adds the products at
// `l + 32 * m` for ascending `m`, the lanes reduce with `ew_warp_sum`, and the
// streams are summed in ascending order before the `/ divisor`.
template <int Streams>
__device__ __forceinline__ void ew_hyper_up_column(
    const float *__restrict__ lowrank_values,
    const __nv_bfloat16 *__restrict__ mix_up,
    const float *__restrict__ normed, float *__restrict__ mixed, int lowrank,
    int hidden, __nv_bfloat16 *__restrict__ mixed_bf16) {
    assert(lowrank > 0);
    assert(hidden > 0);
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const int warps = static_cast<int>(blockDim.x) / ew_warp;
    const int column = static_cast<int>(blockIdx.x) * warps + warp;
    if (column >= hidden) {
        return;
    }
    const float divisor = static_cast<float>(Streams);
    const __nv_bfloat16 *rows[Streams];
    float sums[Streams];
#pragma unroll
    for (int s = 0; s < Streams; ++s) {
        rows[s] = mix_up + static_cast<long>(s) * hidden * lowrank +
                  static_cast<long>(column) * lowrank;
        sums[s] = 0.0f;
    }
    int base = 0;
    for (; base + ew_warp <= lowrank; base += ew_warp) {
        const int index = base + lane;
        const float value = lowrank_values[index];
        __nv_bfloat16 weight[Streams];
#pragma unroll
        for (int s = 0; s < Streams; ++s) {
            weight[s] = rows[s][index];
        }
#pragma unroll
        for (int s = 0; s < Streams; ++s) {
            sums[s] += value * __bfloat162float(weight[s]);
        }
    }
    for (int index = base + lane; index < lowrank; index += ew_warp) {
        const float value = lowrank_values[index];
#pragma unroll
        for (int s = 0; s < Streams; ++s) {
            sums[s] += value * __bfloat162float(rows[s][index]);
        }
    }
    float totals[Streams];
#pragma unroll
    for (int s = 0; s < Streams; ++s) {
        totals[s] = ew_warp_sum(sums[s]);
    }
    if (lane == 0) {
        float total = 0.0f;
#pragma unroll
        for (int s = 0; s < Streams; ++s) {
            total += ew_sigmoid(totals[s]) *
                     normed[static_cast<long>(s) * hidden + column];
        }
        const float value = total / divisor;
        mixed[column] = value;
        // The mixer block's activation cast, folded in: `lane 0` already holds
        // the f32 word, and `__float2bfloat16_rn` of it is the very word
        // `model_cast_f32_bf16` wrote. Null for a call whose consumer reads f32
        // (the MoE block's input, the final mixer).
        if (mixed_bf16 != nullptr) {
            mixed_bf16[column] = __float2bfloat16_rn(value);
        }
    }
}

// The decode split's `up` phase: `hidden` columns of the mixed mean, a warp a
// column, `mix_up`'s `hyper` sigmoid rows read where they lie. Four warps a
// block is what the launch uses (`hyper_up_warps` in `kernels/elementwise.zig`).
//
// `mixed_bf16` is the same mean rounded to bf16 when the caller's next kernel
// reads bf16 (`model_cast_f32_bf16`'s work for the mixer block's activation,
// which is what the Gated DeltaNet's and the indexer's projections consumed);
// a null pointer writes nothing.
extern "C" __global__ void __launch_bounds__(ew_threads)
ew_hyper_up_bf16(const float *__restrict__ lowrank_values,
                 const __nv_bfloat16 *__restrict__ mix_up,
                 const float *__restrict__ normed, float *__restrict__ mixed,
                 __nv_bfloat16 *__restrict__ mixed_bf16, int lowrank,
                 int hidden, int streams) {
    assert(lowrank > 0);
    assert(hidden > 0);
    assert(streams > 0);
    // `HyperShape.check` in `kernels/elementwise.zig` allows only a stream
    // count that divides the block's eight warps, so the four cases are all of
    // them.
    assert(ew_warps % streams == 0);
    if (streams == 1) {
        ew_hyper_up_column<1>(lowrank_values, mix_up, normed, mixed, lowrank,
                              hidden, mixed_bf16);
    } else if (streams == 2) {
        ew_hyper_up_column<2>(lowrank_values, mix_up, normed, mixed, lowrank,
                              hidden, mixed_bf16);
    } else if (streams == 4) {
        ew_hyper_up_column<4>(lowrank_values, mix_up, normed, mixed, lowrank,
                              hidden, mixed_bf16);
    } else {
        assert(streams == ew_warps);
        ew_hyper_up_column<ew_warps>(lowrank_values, mix_up, normed, mixed,
                                     lowrank, hidden, mixed_bf16);
    }
}

// The production shape's own one-token `up` entry: `streams == 4` is the
// checkpoint's `hc_count`.
//
// The general entry above carries every stream count the shape check allows
// (1, 2, 4, 8) as one function, so its register count is the eight-stream
// instantiation's: 80 registers on a 128-thread launch is six blocks a SM (24
// warps), where this entry is 54 registers and nine blocks a SM (36 warps).
// The kernel reads 6.55 MB of cold bf16 weights through 2-byte lane loads, so
// the warps resident are the bytes in flight. Measured over 16 cold matrices
// (`bench_up`): 16.96 -> 16.35 us plain, 18.97 -> 18.05 us under the audit's
// event bracket, 0 of 10,240 f32 and 0 of 5,120 bf16 words different.
static constexpr int ew_hyper_up_streams = 4;
static constexpr int ew_hyper_up_threads = 4 * ew_warp;

extern "C" __global__ void __launch_bounds__(ew_hyper_up_threads)
ew_hyper_up_bf16_streams4(const float *__restrict__ lowrank_values,
                           const __nv_bfloat16 *__restrict__ mix_up,
                           const float *__restrict__ normed,
                           float *__restrict__ mixed,
                           __nv_bfloat16 *__restrict__ mixed_bf16, int lowrank,
                           int hidden, int streams) {
    assert(lowrank > 0);
    assert(hidden > 0);
    assert(streams == ew_hyper_up_streams);
    ew_hyper_up_column<ew_hyper_up_streams>(lowrank_values, mix_up, normed,
                                            mixed, lowrank, hidden,
                                            mixed_bf16);
}

// The same three decode phases over the **hc8** layout: `mix_down` and `mix_up`
// are int8 codes with one fp16 scale per 32 contracted elements, the format the
// load converts the two hyper mix matrices into when `INFERNO_HYPER_HC8` is on.
//
// Every expression is the bf16 kernels' own - the same offsets, the same
// per-output dot order, the same `ew_warp_sum` and the same `sigmoid * normed`
// combine - with one operand read changed: the weight is
// `float(code) * __half2float(scale)` instead of `__bfloat162float(word)`, and
// the weight stream is half the bytes. The operands therefore differ from the
// bf16 path's by the quantisation grid (`weights/hyper_hc8.zig` bounds it by
// `scale / 2`), which is why these are a KLD arm and not a byte-identity arm.
//
// The injection weight is **not** converted - it is 20 KB a block and the norm
// and injection read is not the family - so the tail rows of `down` still read
// bf16 words.
extern "C" __global__ void __launch_bounds__(ew_warp)
ew_hyper_down_hc8(const float *__restrict__ normed,
                  const int8_t *__restrict__ mix_down,
                  const __half *__restrict__ mix_down_scales,
                  const __nv_bfloat16 *__restrict__ inject_weight,
                  float *__restrict__ lowrank_values,
                  float *__restrict__ injection, int hyper, int lowrank,
                  int streams) {
    extern __shared__ float shared[];
    // One warp's staging tile, which is all `hyperDownSharedBytes` asks for.
    static_assert(ew_chain_tile_floats == ew_chain_tile, "one warp tile");
    assert(hyper > 0);
    assert(lowrank > 0);
    assert(streams > 0);
    assert(hyper % hyper_hc8_block == 0);
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const float divisor = static_cast<float>(streams);
    const int row = static_cast<int>(blockIdx.x);
    assert(row < lowrank + streams);
    if (row < lowrank) {
        assert(mix_down_scales != nullptr);
        const int blocks = hyper / hyper_hc8_block;
        float sum = ew_chain_dot_hc8(
            normed, mix_down + static_cast<long>(row) * hyper,
            mix_down_scales + static_cast<long>(row) * blocks, shared, hyper);
        sum = ew_warp_sum(sum);
        if (lane == 0) {
            lowrank_values[row] = ew_activate(sum / divisor, activation_silu);
        }
        return;
    }
    assert(inject_weight != nullptr);
    assert(injection != nullptr);
    const int stream = row - lowrank;
    float sum = ew_chain_dot_bf16(
        normed, inject_weight + static_cast<long>(stream) * hyper, shared,
        hyper);
    sum = ew_warp_sum(sum);
    if (lane == 0) {
        injection[stream] = 2.0f * ew_sigmoid(sum / divisor);
    }
}

// `ew_hyper_up_column` over the hc8 layout: one warp per column of `mixed`,
// every stream's dot in that warp. The row's fp16 scale is uniform across the
// warp at each step because a step is one 32-element block (`base` is a
// multiple of the warp width), so it is one load a stream a step.
//
// **Four blocks a step, not one.** The whole kernel is ten dependent steps a
// warp: one 1-byte code and one fp16 scale a stream, then the fused multiply.
// Unrolled four blocks at a time the four loads of a stream issue together and
// the warp's ten steps become three batches, which is what its occupancy was
// waiting on: ncu on the one-block body reads 6 blocks/SM (registers) at
// 47.1 % achieved occupancy and 42.3 % DRAM throughput, the batched body 10
// blocks/SM at 72.2 % and 52.3 % (17.41 -> 13.89 us). The lane->index mapping
// and the ascending accumulation order are the one-block body's own, so the
// words are identical (0 of 2,560 `mixed` words different); standalone cold-L2
// (W21-KERNBENCH): 23.47 -> 20.82 us a launch, 150.1 -> 169.2 GB/s.
template <int Streams>
__device__ __forceinline__ void ew_hyper_up_column_hc8(
    const float *__restrict__ lowrank_values,
    const int8_t *__restrict__ mix_up,
    const __half *__restrict__ mix_up_scales,
    const float *__restrict__ normed, float *__restrict__ mixed, int lowrank,
    int hidden, __nv_bfloat16 *__restrict__ mixed_bf16) {
    assert(lowrank > 0);
    assert(hidden > 0);
    assert(lowrank % hyper_hc8_block == 0);
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const int warps = static_cast<int>(blockDim.x) / ew_warp;
    const int column = static_cast<int>(blockIdx.x) * warps + warp;
    if (column >= hidden) {
        return;
    }
    const float divisor = static_cast<float>(Streams);
    const int blocks = lowrank / hyper_hc8_block;
    const int8_t *code_rows[Streams];
    const __half *scale_rows[Streams];
    float sums[Streams];
#pragma unroll
    for (int s = 0; s < Streams; ++s) {
        code_rows[s] = mix_up + static_cast<long>(s) * hidden * lowrank +
                       static_cast<long>(column) * lowrank;
        scale_rows[s] = mix_up_scales +
                        (static_cast<long>(s) * hidden + column) * blocks;
        sums[s] = 0.0f;
    }
    int base = 0;
    for (; base + 4 * ew_warp <= lowrank; base += 4 * ew_warp) {
        const int block = base / hyper_hc8_block;
        float values[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            values[k] = lowrank_values[base + k * ew_warp + lane];
        }
        int8_t code[Streams][4];
        float scale[Streams][4];
#pragma unroll
        for (int s = 0; s < Streams; ++s) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                code[s][k] = code_rows[s][base + k * ew_warp + lane];
                scale[s][k] = __half2float(scale_rows[s][block + k]);
            }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#pragma unroll
            for (int s = 0; s < Streams; ++s) {
                sums[s] += values[k] *
                           (static_cast<float>(code[s][k]) * scale[s][k]);
            }
        }
    }
    for (; base + ew_warp <= lowrank; base += ew_warp) {
        const int index = base + lane;
        const float value = lowrank_values[index];
        const int block = base / hyper_hc8_block;
        float weight[Streams];
#pragma unroll
        for (int s = 0; s < Streams; ++s) {
            weight[s] = static_cast<float>(code_rows[s][index]) *
                        __half2float(scale_rows[s][block]);
        }
#pragma unroll
        for (int s = 0; s < Streams; ++s) {
            sums[s] += value * weight[s];
        }
    }
    for (int index = base + lane; index < lowrank; index += ew_warp) {
        const float value = lowrank_values[index];
#pragma unroll
        for (int s = 0; s < Streams; ++s) {
            const float weight = static_cast<float>(code_rows[s][index]) *
                                 __half2float(
                                     scale_rows[s][index / hyper_hc8_block]);
            sums[s] += value * weight;
        }
    }
    float totals[Streams];
#pragma unroll
    for (int s = 0; s < Streams; ++s) {
        totals[s] = ew_warp_sum(sums[s]);
    }
    if (lane == 0) {
        float total = 0.0f;
#pragma unroll
        for (int s = 0; s < Streams; ++s) {
            total += ew_sigmoid(totals[s]) *
                     normed[static_cast<long>(s) * hidden + column];
        }
        const float value = total / divisor;
        mixed[column] = value;
        if (mixed_bf16 != nullptr) {
            mixed_bf16[column] = __float2bfloat16_rn(value);
        }
    }
}

// The four-stream shape - the checkpoint's `hc_count` - bound to its own entry,
// as `ew_hyper_up_bf16_streams4` is for the bf16 decode split: the general entry
// carries every stream count in one function and pays the eight-stream
// instantiation's register count for it, which is the occupancy the batched
// hc8 body above needs (ncu: 6 blocks/SM at 47 % against 10 at 72 %).
extern "C" __global__ void __launch_bounds__(ew_hyper_up_threads, 10)
ew_hyper_up_hc8_streams4(const float *__restrict__ lowrank_values,
                         const int8_t *__restrict__ mix_up,
                         const __half *__restrict__ mix_up_scales,
                         const float *__restrict__ normed,
                         float *__restrict__ mixed,
                         __nv_bfloat16 *__restrict__ mixed_bf16, int lowrank,
                         int hidden, int streams) {
    assert(lowrank > 0);
    assert(hidden > 0);
    assert(streams == ew_hyper_up_streams);
    ew_hyper_up_column_hc8<ew_hyper_up_streams>(
        lowrank_values, mix_up, mix_up_scales, normed, mixed, lowrank, hidden,
        mixed_bf16);
}

extern "C" __global__ void __launch_bounds__(ew_threads)
ew_hyper_up_hc8(const float *__restrict__ lowrank_values,
                const int8_t *__restrict__ mix_up,
                const __half *__restrict__ mix_up_scales,
                const float *__restrict__ normed, float *__restrict__ mixed,
                __nv_bfloat16 *__restrict__ mixed_bf16, int lowrank,
                int hidden, int streams) {
    assert(lowrank > 0);
    assert(hidden > 0);
    assert(streams > 0);
    assert(ew_warps % streams == 0);
    if (streams == 1) {
        ew_hyper_up_column_hc8<1>(lowrank_values, mix_up, mix_up_scales, normed,
                                  mixed, lowrank, hidden, mixed_bf16);
    } else if (streams == 2) {
        ew_hyper_up_column_hc8<2>(lowrank_values, mix_up, mix_up_scales, normed,
                                  mixed, lowrank, hidden, mixed_bf16);
    } else if (streams == 4) {
        ew_hyper_up_column_hc8<4>(lowrank_values, mix_up, mix_up_scales, normed,
                                  mixed, lowrank, hidden, mixed_bf16);
    } else {
        assert(streams == ew_warps);
        ew_hyper_up_column_hc8<ew_warps>(lowrank_values, mix_up,
                                         mix_up_scales, normed, mixed, lowrank,
                                         hidden, mixed_bf16);
    }
}

// ---------------------------------------------------------------------------
// The `norm` and `down` phases of the one-token decode split in **one launch**
// (W21-RAWHYPER).
//
// What the three-phase split costs at the production shape, measured cold
// (W21-KERNBENCH, `tools/bench/kernbench/ours_hyper.cu`): `norm` 5.42 us for a
// 40 KB read — a launch's own cost, since the work is one 256-thread reduction
// a stream — and `down` 24.14 us over 6.68 MB, where each of the 324 warps
// re-reads the 40 KB `normed` vector through L2 (13 MB of L2 traffic beside the
// 6.6 MB weight stream). The norm's output is consumed only by `down` (and by
// `up`'s combine), so the two phases are one launch here:
//
// * the grid is `ceil((lowrank + streams) / 9)` blocks of nine warps — 36
//   blocks of 288 threads at the production shape, the same 324 warps and the
//   same nine warps a SM `ew_hyper_down_bf16` lands;
// * each block runs the four stream reductions itself, over the first 256
//   threads and through `ew_block_sum`'s tree (`ew_hyper_norm_sum_256`), so
//   the scale is the separate `norm` launch's scale word for word;
// * it then writes the normalised stream into its **own shared copy** (40 KB)
//   — and block 0 writes the caller's `normed` buffer, which is the copy `up`
//   reads — so the `down` rows of this block read the activation from shared
//   instead of through L2;
// * each warp computes one `down` output row with `ew_chain_dot_bf16` /
//   `ew_chain_dot_hc8` over that shared copy: the same lane mapping, the same
//   tile order and the same tail, so every word is the split's own.
//
// Nine blocks a SM is what `down` was tuned to and the per-block norm is 60 KB
// of L2 reads a block (2.2 MB over the grid against the 13 MB the split reads).
static constexpr int ew_hyper_down_norm_warps = 9;
static constexpr int ew_hyper_down_norm_threads =
    ew_hyper_down_norm_warps * ew_warp;
/// Floats a stream's reduction scratch occupies: `ew_block_sum`'s eight warp
/// sums and its total, plus the scale the block derives from it.
static constexpr int ew_hyper_down_norm_scratch = 10;
/// Streams the fused entry is bound to: the checkpoint's `hc_count`, which is
/// the shape its per-stream scale register array is unrolled for.
static constexpr int ew_hyper_down_norm_streams = 4;

// `ew_block_sum`'s tree over the fused block's first `ew_threads` threads: the
// same warp sums, the same eight slots and the same second-level tree, so a
// stream's total is `ew_hyper_norm_bf16`'s total for that stream exactly. Warps
// past the eighth hold no partial and still reach both barriers (every thread
// of the block must).
__device__ __forceinline__ float ew_hyper_norm_sum_256(float value,
                                                       float *scratch) {
    const int lanes_reducing = ew_threads / ew_warp;
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    if (warp < lanes_reducing) {
        value = ew_warp_sum(value);
        if (lane == 0) {
            scratch[warp] = value;
        }
    }
    __syncthreads();
    if (warp == 0) {
        value = (lane < lanes_reducing) ? scratch[lane] : 0.0f;
        value = ew_warp_sum(value);
        if (lane == 0) {
            scratch[lanes_reducing] = value;
        }
    }
    __syncthreads();
    return scratch[lanes_reducing];
}

// One block's work of the fused norm+down launch: the shared layout is
// `normed` (`hyper` f32), one `ew_chain_tile_floats` staging tile a warp, then
// `ew_hyper_down_norm_streams` reduction scratch slots.
template <bool Hc8>
__device__ __forceinline__ void ew_hyper_down_norm_body(
    const float *__restrict__ hyper_input,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const void *__restrict__ mix_down,
    const __half *__restrict__ mix_down_scales,
    const __nv_bfloat16 *__restrict__ inject_weight,
    float *__restrict__ normed_out, float *__restrict__ lowrank_values,
    float *__restrict__ injection, int hidden, int streams, int lowrank,
    float eps, float *shared) {
    assert(hidden > 0);
    assert(lowrank > 0);
    assert(streams == ew_hyper_down_norm_streams);
    assert(eps > 0.0f);
    const int hyper = streams * hidden;
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const int warps = static_cast<int>(blockDim.x) / ew_warp;
    assert(warps == ew_hyper_down_norm_warps);
    float *normed = shared;
    float *tiles = shared + hyper;
    float *scratch = tiles + warps * ew_chain_tile_floats;
    // The four stream scales, each through the norm launch's own partial loop
    // (`i = tid` stride `ew_threads`) and its own tree.
    float scale[ew_hyper_down_norm_streams];
#pragma unroll
    for (int s = 0; s < ew_hyper_down_norm_streams; ++s) {
        const long start = static_cast<long>(s) * hidden;
        float sum_squares = 0.0f;
        if (static_cast<int>(threadIdx.x) < ew_threads) {
            for (int i = static_cast<int>(threadIdx.x); i < hidden;
                 i += ew_threads) {
                const float value = hyper_input[start + i];
                sum_squares += value * value;
            }
        }
        const float total = ew_hyper_norm_sum_256(
            sum_squares, scratch + s * ew_hyper_down_norm_scratch);
        const float mean = total / static_cast<float>(hidden);
        scale[s] = 1.0f / sqrtf(mean + eps);
    }
    // The normalised stream: every block builds its own shared copy, and block
    // 0 also fills the caller's buffer for the `up` phase that follows.
    const int stride = static_cast<int>(blockDim.x);
#pragma unroll
    for (int s = 0; s < ew_hyper_down_norm_streams; ++s) {
        const long start = static_cast<long>(s) * hidden;
        for (int i = static_cast<int>(threadIdx.x); i < hidden;
             i += stride) {
            const long index = start + i;
            const float value = hyper_input[index] * scale[s] *
                                (1.0f + ew_hc_weight(norm_weight[index]));
            normed[index] = value;
            if (blockIdx.x == 0) {
                normed_out[index] = value;
            }
        }
    }
    __syncthreads();
    // One `down` output row a warp, the split's own grid order: the `lowrank`
    // silu rows first, then one injection row per stream.
    const float divisor = static_cast<float>(streams);
    const int row = static_cast<int>(blockIdx.x) * warps + warp;
    float *tile = tiles + warp * ew_chain_tile_floats;
    if (row < lowrank) {
        float sum;
        if constexpr (Hc8) {
            assert(mix_down_scales != nullptr);
            assert(hyper % hyper_hc8_block == 0);
            const int8_t *codes = static_cast<const int8_t *>(mix_down);
            const int blocks = hyper / hyper_hc8_block;
            sum = ew_chain_dot_hc8(
                normed, codes + static_cast<long>(row) * hyper,
                mix_down_scales + static_cast<long>(row) * blocks, tile, hyper);
        } else {
            assert(mix_down_scales == nullptr);
            const __nv_bfloat16 *weights =
                static_cast<const __nv_bfloat16 *>(mix_down);
            sum = ew_chain_dot_bf16(
                normed, weights + static_cast<long>(row) * hyper, tile, hyper);
        }
        sum = ew_warp_sum(sum);
        if (lane == 0) {
            lowrank_values[row] = ew_activate(sum / divisor, activation_silu);
        }
        return;
    }
    const int stream = row - lowrank;
    if (stream < streams && inject_weight != nullptr) {
        assert(injection != nullptr);
        float sum = ew_chain_dot_bf16(
            normed, inject_weight + static_cast<long>(stream) * hyper, tile,
            hyper);
        sum = ew_warp_sum(sum);
        if (lane == 0) {
            injection[stream] = 2.0f * ew_sigmoid(sum / divisor);
        }
    }
}

extern "C" __global__ void __launch_bounds__(ew_hyper_down_norm_threads, 1)
ew_hyper_down_norm_bf16(const float *__restrict__ hyper_input,
                         const __nv_bfloat16 *__restrict__ norm_weight,
                         const __nv_bfloat16 *__restrict__ mix_down,
                         const __nv_bfloat16 *__restrict__ inject_weight,
                         float *__restrict__ normed_out,
                         float *__restrict__ lowrank_values,
                         float *__restrict__ injection, int hidden, int streams,
                         int lowrank, float eps) {
    extern __shared__ float shared[];
    assert(mix_down != nullptr);
    assert(normed_out != nullptr);
    ew_hyper_down_norm_body<false>(
        hyper_input, norm_weight, mix_down, nullptr, inject_weight, normed_out,
        lowrank_values, injection, hidden, streams, lowrank, eps, shared);
}

extern "C" __global__ void __launch_bounds__(ew_hyper_down_norm_threads, 1)
ew_hyper_down_norm_hc8(const float *__restrict__ hyper_input,
                        const __nv_bfloat16 *__restrict__ norm_weight,
                        const int8_t *__restrict__ mix_down,
                        const __half *__restrict__ mix_down_scales,
                        const __nv_bfloat16 *__restrict__ inject_weight,
                        float *__restrict__ normed_out,
                        float *__restrict__ lowrank_values,
                        float *__restrict__ injection, int hidden, int streams,
                        int lowrank, float eps) {
    extern __shared__ float shared[];
    assert(mix_down != nullptr);
    assert(mix_down_scales != nullptr);
    assert(normed_out != nullptr);
    ew_hyper_down_norm_body<true>(
        hyper_input, norm_weight, mix_down, mix_down_scales, inject_weight,
        normed_out, lowrank_values, injection, hidden, streams, lowrank, eps,
        shared);
}

// ---------------------------------------------------------------------------
// The **row-batched** decode split of the hyper-connection mix: the three
// phases above over `rows` token rows of the decode form (a speculative
// verify's `k + 1` rows, 2..5) in one launch each.
//
// `launchHyperMixDecodeRows` ran the one-token split once per row until these
// kernels existed: at two rows that read each 6.55 MB mix matrix twice and
// issued 168 launches of the three phases in a fourteen-layer stage (measured:
// 1.92 ms of rank 0's device time against the one-row step's 1.24 ms, and the
// same 5.4 ms of the step's read repeated a row at a time). Here a `down` or
// `up` block streams its weight once per tile of rows and carries the tile's
// accumulators in registers; the `down` kernel also groups
// `ew_hyper_down_rows_weight` output rows into one warp so the activation
// rows are read once for the group instead of once per output row; `norm` is
// per (stream, row), which is its own grid axis and reads no weight.
//
// The arithmetic is the one-token kernels' own - the same `ew_chain_dot_bf16`
// tile order and tail, the same per-stream `ew_warp_sum` and the same
// `sigmoid * normed` combine in ascending stream order - so every word is the
// one-token launch's word for that row (`the row-batched hyper mix is
// bit-identical to the one-token split, row for row`).
static constexpr int ew_hyper_rows_tile = 2;
// The five-row tile: one tile of that many rows, so a five-row verify does not
// spill into a second pass over the 6.55 MB mix matrix. `rows <=
// ew_hyper_rows_tile` takes the two-row tile, `rows <= 3` an exact three-row
// one and `rows <= 2 * ew_hyper_rows_tile` the four-row one, so 2..5 each take
// one pass of exactly their own rows, and **rows beyond five - the decode form
// now reaches 9 (`INFERNO_MTP_K` = 8, W9-ROWBOUND) - keep the four-row tile's
// row-batch loop**: ceil(rows / 4) passes, each the same per-row arithmetic.
// The exact three-row tile is not a rounding detail: the four-row body on an
// `m = 3` batch computes a fourth copy of the last row (clamped) and skips its
// store, which at the production shape is a quarter of the `up` phase's
// per-row work (measured 29.9 -> 22.3 us a launch, `bench_hyper_rows`).
static constexpr int ew_hyper_rows_tile_max = 2 * ew_hyper_rows_tile + 1;

// Weight steps the `up` phase's row loop issues together. A lane's weight is
// one 2-byte read per stream per step, so the element-at-a-time loop leaves one
// step in flight; the row batch lengthens the work between two steps without
// lengthening the reads, which is what made the phase grow with rows over a
// constant 6.55 MB. Two steps of loads are issued before the first add, and the
// per-lane accumulation order (`lane + 32 * m`, `m` ascending) is unchanged, so
// every word is still the one-token split's.
static constexpr int ew_hyper_up_steps = 2;

// Output rows one warp of the grouped `down` rows kernels accumulate together
// (`ew_hyper_down_bf16_rows3`, `ew_hyper_down_bf16_rows5`). The `lowrank +
// streams` output rows (324 at the production shape) divide into groups of
// three - 108 warps, three blocks on each of the 36 SMs - so every warp reads
// the activation rows once for three weight rows. On the rows form the phase's
// growth is the activation re-read: 324 warps each read `rows` x 40 KiB of
// `normed` f32 out of L1/L2 while the 6.64 MB weight read stays flat, and with
// every row reading activation row 0 the one-weight-row kernel is flat at
// ~17 us. Grouping the rows cuts the activation reads threefold and the three
// weight tiles a warp keeps in flight replace the per-warp depth the smaller
// grid gives up (16 cycling matrices, each kernel its own entry: rows 3
// 23.48 -> 19.04 us, rows 5 24.84 -> 21.88 us; rows 2 is at the read floor and
// unchanged). Staging the activation rows once per block in shared memory was
// slower (24.69 us at three warps a block), streaming weight loads (`__ldcs`)
// bought nothing, and rolling the inner j loop cost 2.5x (the unrolled loop is
// where the shared/global load overlap lives).
static constexpr int ew_hyper_down_rows_weight = 3;

extern "C" __global__ void __launch_bounds__(ew_threads)
ew_hyper_norm_bf16_rows(const float *__restrict__ hyper_input,
                        const __nv_bfloat16 *__restrict__ norm_weight,
                        float *__restrict__ normed, int hidden, int streams,
                        int rows, float eps) {
    extern __shared__ float scratch[];
    const int group_index = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (row >= rows) {
        return;
    }
    assert(group_index < streams);
    const long start =
        (static_cast<long>(row) * static_cast<long>(streams) + group_index) *
        hidden;
    float sum_squares = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < hidden;
         i += ew_threads) {
        const float value = hyper_input[start + i];
        sum_squares += value * value;
    }
    const float total = ew_block_sum(sum_squares, scratch);
    const float mean = total / static_cast<float>(hidden);
    const float scale = 1.0f / sqrtf(mean + eps);
    // The norm weight is per **stream**, not per row: row `r`'s stream `s`
    // reads the `hidden` weights stream `s` of the one-token kernel.
    const long weight_start = static_cast<long>(group_index) * hidden;
    for (int i = static_cast<int>(threadIdx.x); i < hidden;
         i += ew_threads) {
        const long index = start + i;
        normed[index] = hyper_input[index] * scale *
                        (1.0f + ew_hc_weight(norm_weight[weight_start + i]));
    }
}

// `ew_chain_dot_bf16` over `kRows` activation rows that share one weight row:
// `a` is `[rows][row_stride]`, the tile is staged once and row `t` accumulates
// in `ew_chain_dot_bf16`'s own order. A slot past the last row reads the last
// row and is simply not stored by the caller.
template <int kRows>
__device__ __forceinline__ void ew_chain_dot_bf16_rows(
    const float *__restrict__ a, int row_stride, int row_base, int rows,
    const __nv_bfloat16 *__restrict__ b, float *tile, int count,
    float *sums) {
    assert(a != nullptr);
    assert(b != nullptr);
    assert(count > 0);
    assert(rows > 0);

    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
#pragma unroll
    for (int t = 0; t < kRows; ++t) {
        sums[t] = 0.0f;
    }
    int base = 0;
    uint4 raw[ew_chain_vectors];
    uint4 ahead[ew_chain_vectors];
    const bool staged = base + ew_chain_tile <= count;
    if (staged) {
        ew_chain_load(b, base, lane, raw);
    }
    while (base + ew_chain_tile <= count) {
        const int next = base + ew_chain_tile;
        const bool more = next + ew_chain_tile <= count;
        if (more) {
            ew_chain_load(b, next, lane, ahead);
        }
        ew_chain_stage(raw, lane, tile);
        __syncwarp();
        for (int j = 0; j < ew_chain_tile / ew_warp; ++j) {
            const int offset = lane + ew_warp * j;
            const float weight = tile[offset];
#pragma unroll
            for (int t = 0; t < kRows; ++t) {
                const int seq = row_base + t;
                const int clamped = (seq < rows) ? seq : (rows - 1);
                sums[t] += a[static_cast<long>(clamped) *
                                 static_cast<long>(row_stride) +
                             base + offset] *
                           weight;
            }
        }
        __syncwarp();
        if (more) {
            for (int v = 0; v < ew_chain_vectors; ++v) {
                raw[v] = ahead[v];
            }
        }
        base = next;
    }
    for (int index = base + lane; index < count; index += ew_warp) {
        const float weight = __bfloat162float(b[index]);
#pragma unroll
        for (int t = 0; t < kRows; ++t) {
            const int seq = row_base + t;
            const int clamped = (seq < rows) ? seq : (rows - 1);
            sums[t] += a[static_cast<long>(clamped) *
                             static_cast<long>(row_stride) +
                         index] *
                       weight;
        }
    }
}

// The one-weight-row `down` rows body: `lowrank + streams` warps, one output
// row each. It serves the row counts that do not take a grouped entry below
// (2, 4 and beyond 5) with the form the decode rows wall was measured on for
// those depths.
template <int kRows>
__device__ __forceinline__ void ew_hyper_down_rows_body(
    const float *__restrict__ normed,
    const __nv_bfloat16 *__restrict__ mix_down,
    const __nv_bfloat16 *__restrict__ inject_weight,
    float *__restrict__ lowrank_values,
    float *__restrict__ injection, int hyper, int lowrank, int streams,
    int rows, float *shared) {
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const float divisor = static_cast<float>(streams);
    const int which = static_cast<int>(blockIdx.x);
    assert(which < lowrank + streams);
    const bool is_down = which < lowrank;
    if (!is_down) {
        assert(inject_weight != nullptr);
        assert(injection != nullptr);
    }
    const __nv_bfloat16 *weight_row =
        is_down ? mix_down + static_cast<long>(which) * hyper
                : inject_weight + static_cast<long>(which - lowrank) * hyper;
    for (int base = 0; base < rows; base += kRows) {
        float sums[kRows];
        ew_chain_dot_bf16_rows<kRows>(normed, hyper, base, rows, weight_row,
                                      shared, hyper, sums);
#pragma unroll
        for (int b = 0; b < kRows; ++b) {
            const int seq = base + b;
            const float total = ew_warp_sum(sums[b]);
            if (lane == 0 && seq < rows) {
                if (is_down) {
                    lowrank_values[static_cast<long>(seq) * lowrank + which] =
                        ew_activate(total / divisor, activation_silu);
                } else {
                    injection[static_cast<long>(seq) * streams +
                              (which - lowrank)] =
                        2.0f * ew_sigmoid(total / divisor);
                }
            }
        }
    }
}

// The grouped `down` rows body: `ew_hyper_down_rows_weight` output rows a
// warp over a grid of `ceil((lowrank + streams) / 3)` warps (108 at the
// production shape, three blocks on each of the 36 SMs). All three weight
// rows stage their own tile and keep it in flight together, the activation
// rows are read once for the group, and the accumulation order is
// `ew_chain_dot_bf16`'s own (`lane + 32 * j` ascending, then `ew_warp_sum`,
// then the stream divide and activation) so every word is the one-token
// split's.
//
// W20-HYPERTILE: the inner `j` loop carries an explicit full `#pragma unroll`
// and the epilogue is spread over `3 * kRows` lanes. Both were needed: the
// unpinned loop's unroll factor was ptxas's choice (the previous entry at
// three rows left it rolled) and the lane-0 epilogue ran nine serial
// sigmoid/divide chains. Measured over 16 cold mix matrices at the production
// shape (`bench_down3`): rows 2 18.19 -> 17.15 us, rows 3 19.25 -> 17.49 us,
// rows 5 21.93 -> 18.94 us, every output word equal to the shipped entry's.
// The entry stays a single-tile kernel per depth (`rows3`, `rows5`, `rows2`):
// a multi-branch entry carries every instantiation in one function and
// measured 2.8 us a launch slower at three rows (W17-HYPERDOWN).
template <int kRows>
__device__ __forceinline__ void ew_hyper_down_rows_grouped(
    const float *__restrict__ normed,
    const __nv_bfloat16 *__restrict__ mix_down,
    const __nv_bfloat16 *__restrict__ inject_weight,
    float *__restrict__ lowrank_values,
    float *__restrict__ injection, int hyper, int lowrank, int streams,
    int rows, float *shared) {
    assert(normed != nullptr);
    assert(mix_down != nullptr);
    assert(hyper > 0);
    assert(lowrank > 0);
    assert(streams > 0);
    assert(rows == kRows);

    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const float divisor = static_cast<float>(streams);
    // The injection rows are in the grid only when the block has an injection
    // weight (the final mixer has none and asks for no rows).
    const int total = inject_weight != nullptr ? lowrank + streams : lowrank;
    const int groups =
        (total + ew_hyper_down_rows_weight - 1) / ew_hyper_down_rows_weight;
    const int group = static_cast<int>(blockIdx.x);
    assert(group < groups);
    const __nv_bfloat16 *weight_row[ew_hyper_down_rows_weight];
#pragma unroll
    for (int i = 0; i < ew_hyper_down_rows_weight; ++i) {
        const int which = group + i * groups;
        if (which >= total) {
            // A tail group's inactive slot: read a valid row, store nothing.
            weight_row[i] = mix_down;
        } else if (which < lowrank) {
            weight_row[i] = mix_down + static_cast<long>(which) * hyper;
        } else {
            assert(inject_weight != nullptr);
            weight_row[i] =
                inject_weight + static_cast<long>(which - lowrank) * hyper;
        }
    }
    float sums[ew_hyper_down_rows_weight][kRows];
#pragma unroll
    for (int i = 0; i < ew_hyper_down_rows_weight; ++i) {
#pragma unroll
        for (int t = 0; t < kRows; ++t) {
            sums[i][t] = 0.0f;
        }
    }
    int at = 0;
    uint4 raw[ew_hyper_down_rows_weight][ew_chain_vectors];
    uint4 ahead[ew_hyper_down_rows_weight][ew_chain_vectors];
    if (at + ew_chain_tile <= hyper) {
#pragma unroll
        for (int i = 0; i < ew_hyper_down_rows_weight; ++i) {
            ew_chain_load(weight_row[i], at, lane, raw[i]);
        }
    }
    while (at + ew_chain_tile <= hyper) {
        const int next = at + ew_chain_tile;
        const bool more = next + ew_chain_tile <= hyper;
        if (more) {
#pragma unroll
            for (int i = 0; i < ew_hyper_down_rows_weight; ++i) {
                ew_chain_load(weight_row[i], next, lane, ahead[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < ew_hyper_down_rows_weight; ++i) {
            ew_chain_stage(raw[i], lane,
                           shared + i * ew_chain_tile_floats);
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < ew_chain_tile / ew_warp; ++j) {
            const int offset = lane + ew_warp * j;
            float weight[ew_hyper_down_rows_weight];
#pragma unroll
            for (int i = 0; i < ew_hyper_down_rows_weight; ++i) {
                weight[i] = shared[i * ew_chain_tile_floats + offset];
            }
            float value[kRows];
#pragma unroll
            for (int t = 0; t < kRows; ++t) {
                value[t] =
                    normed[static_cast<long>(t) * hyper + at + offset];
            }
#pragma unroll
            for (int t = 0; t < kRows; ++t) {
#pragma unroll
                for (int i = 0; i < ew_hyper_down_rows_weight; ++i) {
                    sums[i][t] += value[t] * weight[i];
                }
            }
        }
        __syncwarp();
        if (more) {
#pragma unroll
            for (int i = 0; i < ew_hyper_down_rows_weight; ++i) {
#pragma unroll
                for (int v = 0; v < ew_chain_vectors; ++v) {
                    raw[i][v] = ahead[i][v];
                }
            }
        }
        at = next;
    }
    for (int index = at + lane; index < hyper; index += ew_warp) {
#pragma unroll
        for (int i = 0; i < ew_hyper_down_rows_weight; ++i) {
            const float weight = __bfloat162float(weight_row[i][index]);
#pragma unroll
            for (int t = 0; t < kRows; ++t) {
                sums[i][t] +=
                    normed[static_cast<long>(t) * hyper + index] * weight;
            }
        }
    }
    // Parallel epilogue: one warp_sum per (weight row, token row), parked in
    // the (now free) tile buffer, then lanes 0..3*kRows-1 evaluate their own
    // activation in one instruction stream.
    __syncwarp();
#pragma unroll
    for (int i = 0; i < ew_hyper_down_rows_weight; ++i) {
#pragma unroll
        for (int t = 0; t < kRows; ++t) {
            const float total_sum = ew_warp_sum(sums[i][t]);
            if (lane == 0) {
                shared[i * kRows + t] = total_sum;
            }
        }
    }
    __syncwarp();
    if (lane < ew_hyper_down_rows_weight * kRows) {
        const int i = lane / kRows;
        const int t = lane % kRows;
        const int which = group + i * groups;
        if (which < total) {
            const float total_sum = shared[lane];
            if (which < lowrank) {
                lowrank_values[static_cast<long>(t) * lowrank + which] =
                    ew_activate(total_sum / divisor, activation_silu);
            } else {
                injection[static_cast<long>(t) * streams + (which - lowrank)] =
                    2.0f * ew_sigmoid(total_sum / divisor);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(ew_warp)
ew_hyper_down_bf16_rows(const float *__restrict__ normed,
                        const __nv_bfloat16 *__restrict__ mix_down,
                        const __nv_bfloat16 *__restrict__ inject_weight,
                        float *__restrict__ lowrank_values,
                        float *__restrict__ injection, int hyper, int lowrank,
                        int streams, int rows) {
    extern __shared__ float shared[];
    assert(hyper > 0);
    assert(lowrank > 0);
    assert(streams > 0);
    assert(rows > 0);
    if (rows <= ew_hyper_rows_tile) {
        ew_hyper_down_rows_body<ew_hyper_rows_tile>(
            normed, mix_down, inject_weight, lowrank_values, injection, hyper,
            lowrank, streams, rows, shared);
    } else if (rows <= 2 * ew_hyper_rows_tile) {
        ew_hyper_down_rows_body<2 * ew_hyper_rows_tile>(
            normed, mix_down, inject_weight, lowrank_values, injection, hyper,
            lowrank, streams, rows, shared);
    } else if (rows <= ew_hyper_rows_tile_max) {
        ew_hyper_down_rows_body<ew_hyper_rows_tile_max>(
            normed, mix_down, inject_weight, lowrank_values, injection, hyper,
            lowrank, streams, rows, shared);
    } else {
        ew_hyper_down_rows_body<2 * ew_hyper_rows_tile>(
            normed, mix_down, inject_weight, lowrank_values, injection, hyper,
            lowrank, streams, rows, shared);
    }
}

// The exact two-row grouped kernel: the depth of a k = 1 verify.
extern "C" __global__ void __launch_bounds__(ew_warp)
ew_hyper_down_bf16_rows2(const float *__restrict__ normed,
                         const __nv_bfloat16 *__restrict__ mix_down,
                         const __nv_bfloat16 *__restrict__ inject_weight,
                         float *__restrict__ lowrank_values,
                         float *__restrict__ injection, int hyper, int lowrank,
                         int streams, int rows) {
    extern __shared__ float shared[];
    ew_hyper_down_rows_grouped<2>(normed, mix_down, inject_weight,
                                  lowrank_values, injection, hyper, lowrank,
                                  streams, rows, shared);
}

// The exact three-row grouped kernel: the depth of a k = 2 verify, the bulk
// of an adaptive serve round.
extern "C" __global__ void __launch_bounds__(ew_warp)
ew_hyper_down_bf16_rows3(const float *__restrict__ normed,
                         const __nv_bfloat16 *__restrict__ mix_down,
                         const __nv_bfloat16 *__restrict__ inject_weight,
                         float *__restrict__ lowrank_values,
                         float *__restrict__ injection, int hyper, int lowrank,
                         int streams, int rows) {
    extern __shared__ float shared[];
    ew_hyper_down_rows_grouped<3>(normed, mix_down, inject_weight,
                                  lowrank_values, injection, hyper, lowrank,
                                  streams, rows, shared);
}

// The exact five-row grouped kernel: the depth of a k = 4 verify.
extern "C" __global__ void __launch_bounds__(ew_warp)
ew_hyper_down_bf16_rows5(const float *__restrict__ normed,
                         const __nv_bfloat16 *__restrict__ mix_down,
                         const __nv_bfloat16 *__restrict__ inject_weight,
                         float *__restrict__ lowrank_values,
                         float *__restrict__ injection, int hyper, int lowrank,
                         int streams, int rows) {
    extern __shared__ float shared[];
    ew_hyper_down_rows_grouped<5>(normed, mix_down, inject_weight,
                                  lowrank_values, injection, hyper, lowrank,
                                  streams, rows, shared);
}

template <int Streams, int kRows>
__device__ __forceinline__ void ew_hyper_up_column_rows(
    const float *__restrict__ lowrank_values,
    const __nv_bfloat16 *__restrict__ mix_up,
    const float *__restrict__ normed, float *__restrict__ mixed,
    __nv_bfloat16 *__restrict__ mixed_bf16, int lowrank, int hidden,
    int rows) {
    assert(lowrank > 0);
    assert(hidden > 0);
    assert(rows > 0);
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const int warps = static_cast<int>(blockDim.x) / ew_warp;
    const int column = static_cast<int>(blockIdx.x) * warps + warp;
    if (column >= hidden) {
        return;
    }
    const float divisor = static_cast<float>(Streams);
    const long hyper_stride = static_cast<long>(Streams) * hidden;
    const __nv_bfloat16 *rows_ptrs[Streams];
#pragma unroll
    for (int s = 0; s < Streams; ++s) {
        rows_ptrs[s] = mix_up + static_cast<long>(s) * hidden * lowrank +
                       static_cast<long>(column) * lowrank;
    }
    for (int row_base = 0; row_base < rows; row_base += kRows) {
        float sums[kRows][Streams];
#pragma unroll
        for (int t = 0; t < kRows; ++t) {
#pragma unroll
            for (int s = 0; s < Streams; ++s) {
                sums[t][s] = 0.0f;
            }
        }
        const int steps = lowrank / ew_warp;
        int step = 0;
        for (; step + ew_hyper_up_steps <= steps;
             step += ew_hyper_up_steps) {
            __nv_bfloat16 weight[ew_hyper_up_steps][Streams];
            float value[ew_hyper_up_steps][kRows];
#pragma unroll
            for (int u = 0; u < ew_hyper_up_steps; ++u) {
                const int index = (step + u) * ew_warp + lane;
#pragma unroll
                for (int s = 0; s < Streams; ++s) {
                    weight[u][s] = rows_ptrs[s][index];
                }
            }
#pragma unroll
            for (int u = 0; u < ew_hyper_up_steps; ++u) {
                const int index = (step + u) * ew_warp + lane;
#pragma unroll
                for (int t = 0; t < kRows; ++t) {
                    const int seq = row_base + t;
                    const int clamped = (seq < rows) ? seq : (rows - 1);
                    value[u][t] =
                        lowrank_values[static_cast<long>(clamped) * lowrank +
                                       index];
                }
            }
#pragma unroll
            for (int u = 0; u < ew_hyper_up_steps; ++u) {
#pragma unroll
                for (int t = 0; t < kRows; ++t) {
#pragma unroll
                    for (int s = 0; s < Streams; ++s) {
                        sums[t][s] +=
                            value[u][t] * __bfloat162float(weight[u][s]);
                    }
                }
            }
        }
        for (; step < steps; ++step) {
            const int index = step * ew_warp + lane;
            __nv_bfloat16 weight[Streams];
#pragma unroll
            for (int s = 0; s < Streams; ++s) {
                weight[s] = rows_ptrs[s][index];
            }
#pragma unroll
            for (int t = 0; t < kRows; ++t) {
                const int seq = row_base + t;
                const int clamped = (seq < rows) ? seq : (rows - 1);
                const float value =
                    lowrank_values[static_cast<long>(clamped) * lowrank +
                                   index];
#pragma unroll
                for (int s = 0; s < Streams; ++s) {
                    sums[t][s] += value * __bfloat162float(weight[s]);
                }
            }
        }
        for (int index = steps * ew_warp + lane; index < lowrank;
             index += ew_warp) {
            __nv_bfloat16 weight[Streams];
#pragma unroll
            for (int s = 0; s < Streams; ++s) {
                weight[s] = rows_ptrs[s][index];
            }
#pragma unroll
            for (int t = 0; t < kRows; ++t) {
                const int seq = row_base + t;
                const int clamped = (seq < rows) ? seq : (rows - 1);
                const float value =
                    lowrank_values[static_cast<long>(clamped) * lowrank +
                                   index];
#pragma unroll
                for (int s = 0; s < Streams; ++s) {
                    sums[t][s] += value * __bfloat162float(weight[s]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < kRows; ++t) {
            const int seq = row_base + t;
            float totals[Streams];
#pragma unroll
            for (int s = 0; s < Streams; ++s) {
                totals[s] = ew_warp_sum(sums[t][s]);
            }
            if (lane == 0 && seq < rows) {
                float total = 0.0f;
#pragma unroll
                for (int s = 0; s < Streams; ++s) {
                    total += ew_sigmoid(totals[s]) *
                             normed[static_cast<long>(seq) * hyper_stride +
                                    static_cast<long>(s) * hidden + column];
                }
                const float value = total / divisor;
                mixed[static_cast<long>(seq) * hidden + column] = value;
                if (mixed_bf16 != nullptr) {
                    mixed_bf16[static_cast<long>(seq) * hidden + column] =
                        __float2bfloat16_rn(value);
                }
            }
        }
    }
}

template <int Streams>
__device__ __forceinline__ void ew_hyper_up_bf16_rows_dispatch(
    const float *__restrict__ lowrank_values,
    const __nv_bfloat16 *__restrict__ mix_up,
    const float *__restrict__ normed, float *__restrict__ mixed,
    __nv_bfloat16 *__restrict__ mixed_bf16, int lowrank, int hidden,
    int rows) {
    if (rows <= ew_hyper_rows_tile) {
        ew_hyper_up_column_rows<Streams, ew_hyper_rows_tile>(
            lowrank_values, mix_up, normed, mixed, mixed_bf16, lowrank, hidden,
            rows);
    } else if (rows <= 3) {
        ew_hyper_up_column_rows<Streams, 3>(lowrank_values, mix_up, normed,
                                           mixed, mixed_bf16, lowrank, hidden,
                                           rows);
    } else if (rows <= 2 * ew_hyper_rows_tile) {
        ew_hyper_up_column_rows<Streams, 2 * ew_hyper_rows_tile>(
            lowrank_values, mix_up, normed, mixed, mixed_bf16, lowrank, hidden,
            rows);
    } else if (rows <= ew_hyper_rows_tile_max) {
        ew_hyper_up_column_rows<Streams, ew_hyper_rows_tile_max>(
            lowrank_values, mix_up, normed, mixed, mixed_bf16, lowrank, hidden,
            rows);
    } else {
        ew_hyper_up_column_rows<Streams, 2 * ew_hyper_rows_tile>(
            lowrank_values, mix_up, normed, mixed, mixed_bf16, lowrank, hidden,
            rows);
    }
}

extern "C" __global__ void __launch_bounds__(ew_threads)
ew_hyper_up_bf16_rows(const float *__restrict__ lowrank_values,
                      const __nv_bfloat16 *__restrict__ mix_up,
                      const float *__restrict__ normed,
                      float *__restrict__ mixed,
                      __nv_bfloat16 *__restrict__ mixed_bf16, int lowrank,
                      int hidden, int streams, int rows) {
    assert(lowrank > 0);
    assert(hidden > 0);
    assert(streams > 0);
    assert(rows > 0);
    assert(ew_warps % streams == 0);
    if (streams == 1) {
        ew_hyper_up_bf16_rows_dispatch<1>(lowrank_values, mix_up, normed,
                                          mixed, mixed_bf16, lowrank, hidden,
                                          rows);
    } else if (streams == 2) {
        ew_hyper_up_bf16_rows_dispatch<2>(lowrank_values, mix_up, normed,
                                          mixed, mixed_bf16, lowrank, hidden,
                                          rows);
    } else if (streams == 4) {
        ew_hyper_up_bf16_rows_dispatch<4>(lowrank_values, mix_up, normed,
                                          mixed, mixed_bf16, lowrank, hidden,
                                          rows);
    } else {
        assert(streams == ew_warps);
        ew_hyper_up_bf16_rows_dispatch<ew_warps>(lowrank_values, mix_up, normed,
                                                 mixed, mixed_bf16, lowrank,
                                                 hidden, rows);
    }
}

// The production shape's own `up` rows entry: `streams == 4` is the
// checkpoint's `hc_count`.
//
// The general entry above carries every stream count the shape check allows
// (1, 2, 4, 8) as one function, so its register count is the eight-stream
// five-row instantiation's - 128 of them, four blocks a SM. Binding the
// four-stream case on its own is 56-72 registers and seven to nine blocks a
// SM, i.e. twice the warps of 2-byte weight reads in flight, which is what the
// row batch had taken away: `rows` lengthened the work between two weight steps
// without lengthening the reads. Measured at the production shape over 16
// distinct weight matrices (`bench_hyper_rows`): rows 2 23.6 -> 18.9 us, rows 3
// 29.9 -> 22.6 us, rows 5 38.8 -> 29.1 us a launch, and 0 of 12,800 words
// different from the one-token split. Every word is the general entry's: the
// same `ew_hyper_up_column_rows` body at Streams = 4.
//
// W18-BASEROOM screened the row-count dispatcher as its own single-tile
// entries (rows 2 and rows 3, 64 registers, 0 spills against this entry's
// 12/16 B of spills) and measured them flat over 16 cold matrices
// (`bench_rows`): rows 2 19.64 / 19.64 us, rows 3 22.65 / 22.60 us, rows 5
// 30.91 / 31.49 us (dispatcher / single tile), so the dispatcher stays.

extern "C" __global__ void __launch_bounds__(ew_hyper_up_threads, 8)
ew_hyper_up_bf16_rows_streams4(const float *__restrict__ lowrank_values,
                                const __nv_bfloat16 *__restrict__ mix_up,
                                const float *__restrict__ normed,
                                float *__restrict__ mixed,
                                __nv_bfloat16 *__restrict__ mixed_bf16,
                                int lowrank, int hidden, int streams,
                                int rows) {
    assert(lowrank > 0);
    assert(hidden > 0);
    assert(rows > 0);
    assert(streams == ew_hyper_up_streams);
    ew_hyper_up_bf16_rows_dispatch<ew_hyper_up_streams>(
        lowrank_values, mix_up, normed, mixed, mixed_bf16, lowrank, hidden,
        rows);
}

// The exact-row `up` entries for the verify depths (rows 2, 3 and 5) at the
// production shape: `streams == 4`, `lowrank == 320`, `hidden` a whole number
// of four-column blocks.
//
// W20-HYPERTILE: two changes over `ew_hyper_up_column_rows`, both
// bit-identical (the same per-lane `lane + 32 * m` ascending accumulation
// order, the same `ew_warp_sum`, the same ascending stream combine through
// `fmaf`, which is the contraction `total += ew_sigmoid(total) * normed`
// compiles to):
//
//  1. The block's four columns' weights are loaded with sixteen-byte reads
//     into a shared bf16 tile (five `LDG.128` a thread for all four streams
//     instead of forty `LDG.U16` a warp), then read per step from shared.
//  2. The epilogue runs on twelve lanes at once: lane `4 * t + s` evaluates
//     its own `ew_sigmoid` (one expf/div instruction stream), lanes 0..kRows-1
//     gather their row's four sigmoids through shuffles and fold them into
//     `fmaf(sig, normed, acc)` in ascending stream order, then divide and
//     store one row each.
//
// Measured over 16 cold mix matrices at the production shape (`bench_up`,
// 60 reps): rows 2 19.73 -> 16.59 us, rows 3 21.74 -> 17.20 us, rows 5
// 30.96 -> 18.91 us; every f32 and bf16 output word equal to the previous
// single-tile entry's. `__launch_bounds__(128, 9)` is 56 registers, 0 spills
// and 10,240 B of shared, nine blocks a SM (the same 36 warps the shipped
// three-row entry lands).
static constexpr int ew_hyper_up_vec_lowrank = 320;
static constexpr int ew_hyper_up_vec_warps = ew_hyper_up_threads / ew_warp;

template <int kRows>
__device__ __forceinline__ void ew_hyper_up_column_rows_vec_body(
    const float *__restrict__ lowrank_values,
    const __nv_bfloat16 *__restrict__ mix_up,
    const float *__restrict__ normed, float *__restrict__ mixed,
    __nv_bfloat16 *__restrict__ mixed_bf16, int lowrank, int hidden,
    __nv_bfloat16 *wbuf, float *park, int t) {
    constexpr int kStreams = ew_hyper_up_streams;
    constexpr int kWarps = ew_hyper_up_vec_warps;
    constexpr int kLr = ew_hyper_up_vec_lowrank;
    constexpr int kRegionU4 = kWarps * kLr / 8;
    constexpr int kTotalU4 = kStreams * kRegionU4;
    static_assert(kTotalU4 % ew_hyper_up_threads == 0, "whole uint4");
    constexpr int kPerThread = kTotalU4 / ew_hyper_up_threads;
    assert(lowrank == kLr);
    assert(hidden > 0);
    assert(hidden % kWarps == 0);
    const int lane = t % ew_warp;
    const int warp = t / ew_warp;
    const int c0 = static_cast<int>(blockIdx.x) * kWarps;
#pragma unroll
    for (int q = 0; q < kPerThread; ++q) {
        const int idx = t + q * ew_hyper_up_threads;
        const int s = idx / kRegionU4;
        const int u = idx % kRegionU4;
        const uint4 *src = reinterpret_cast<const uint4 *>(
            mix_up + static_cast<long>(s) * hidden * lowrank +
            static_cast<long>(c0) * lowrank);
        reinterpret_cast<uint4 *>(wbuf)[idx] = __ldg(src + u);
    }
    __syncthreads();
    const int column = c0 + warp;
    const float divisor = static_cast<float>(kStreams);
    const long hyper_stride = static_cast<long>(kStreams) * hidden;
    const int local = warp * lowrank;
    float sums[kRows][kStreams];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            sums[r][s] = 0.0f;
        }
    }
    const int steps = lowrank / ew_warp;
    int step = 0;
    for (; step + ew_hyper_up_steps <= steps; step += ew_hyper_up_steps) {
        __nv_bfloat16 weight[ew_hyper_up_steps][kStreams];
        float value[ew_hyper_up_steps][kRows];
#pragma unroll
        for (int u = 0; u < ew_hyper_up_steps; ++u) {
            const int index = (step + u) * ew_warp + lane;
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                weight[u][s] =
                    wbuf[s * (kWarps * kLr) + local + index];
            }
        }
#pragma unroll
        for (int u = 0; u < ew_hyper_up_steps; ++u) {
            const int index = (step + u) * ew_warp + lane;
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                value[u][r] =
                    lowrank_values[static_cast<long>(r) * lowrank + index];
            }
        }
#pragma unroll
        for (int u = 0; u < ew_hyper_up_steps; ++u) {
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    sums[r][s] +=
                        value[u][r] * __bfloat162float(weight[u][s]);
                }
            }
        }
    }
    for (; step < steps; ++step) {
        const int index = step * ew_warp + lane;
        __nv_bfloat16 weight[kStreams];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            weight[s] = wbuf[s * (kWarps * kLr) + local + index];
        }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const float value =
                lowrank_values[static_cast<long>(r) * lowrank + index];
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                sums[r][s] += value * __bfloat162float(weight[s]);
            }
        }
    }
    for (int index = steps * ew_warp + lane; index < lowrank;
         index += ew_warp) {
        __nv_bfloat16 weight[kStreams];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            weight[s] = wbuf[s * (kWarps * kLr) + local + index];
        }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const float value =
                lowrank_values[static_cast<long>(r) * lowrank + index];
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                sums[r][s] += value * __bfloat162float(weight[s]);
            }
        }
    }
    float *my_park = park + warp * (kRows * kStreams);
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const float total = ew_warp_sum(sums[r][s]);
            if (lane == 0) {
                my_park[r * kStreams + s] = total;
            }
        }
    }
    __syncwarp();
    float sigma = 0.0f;
    if (lane < kRows * kStreams) {
        sigma = ew_sigmoid(my_park[lane]);
    }
    const int row_owner = lane % kRows;
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const float sig =
            __shfl_sync(0xffffffffu, sigma, row_owner * kStreams + s);
        const float nv = normed[static_cast<long>(row_owner) * hyper_stride +
                                static_cast<long>(s) * hidden + column];
        acc = fmaf(sig, nv, acc);
    }
    if (lane < kRows) {
        const float value = acc / divisor;
        mixed[static_cast<long>(lane) * hidden + column] = value;
        if (mixed_bf16 != nullptr) {
            mixed_bf16[static_cast<long>(lane) * hidden + column] =
                __float2bfloat16_rn(value);
        }
    }
}

extern "C" __global__ void __launch_bounds__(ew_hyper_up_threads, 9)
ew_hyper_up_bf16_rows2_streams4(const float *__restrict__ lowrank_values,
                                const __nv_bfloat16 *__restrict__ mix_up,
                                const float *__restrict__ normed,
                                float *__restrict__ mixed,
                                __nv_bfloat16 *__restrict__ mixed_bf16,
                                int lowrank, int hidden, int streams,
                                int rows) {
    __shared__ __align__(16) __nv_bfloat16 wbuf[ew_hyper_up_streams]
                                                 [ew_hyper_up_vec_warps *
                                                  ew_hyper_up_vec_lowrank];
    __shared__ float park[ew_hyper_up_vec_warps][2 * ew_hyper_up_streams];
    assert(rows == 2);
    assert(streams == ew_hyper_up_streams);
    ew_hyper_up_column_rows_vec_body<2>(
        lowrank_values, mix_up, normed, mixed, mixed_bf16, lowrank, hidden,
        wbuf[0], &park[0][0], static_cast<int>(threadIdx.x));
}

extern "C" __global__ void __launch_bounds__(ew_hyper_up_threads, 9)
ew_hyper_up_bf16_rows3_streams4(const float *__restrict__ lowrank_values,
                                const __nv_bfloat16 *__restrict__ mix_up,
                                const float *__restrict__ normed,
                                float *__restrict__ mixed,
                                __nv_bfloat16 *__restrict__ mixed_bf16,
                                int lowrank, int hidden, int streams,
                                int rows) {
    __shared__ __align__(16) __nv_bfloat16 wbuf[ew_hyper_up_streams]
                                                 [ew_hyper_up_vec_warps *
                                                  ew_hyper_up_vec_lowrank];
    __shared__ float park[ew_hyper_up_vec_warps][3 * ew_hyper_up_streams];
    assert(rows == 3);
    assert(streams == ew_hyper_up_streams);
    ew_hyper_up_column_rows_vec_body<3>(
        lowrank_values, mix_up, normed, mixed, mixed_bf16, lowrank, hidden,
        wbuf[0], &park[0][0], static_cast<int>(threadIdx.x));
}

extern "C" __global__ void __launch_bounds__(ew_hyper_up_threads, 9)
ew_hyper_up_bf16_rows5_streams4(const float *__restrict__ lowrank_values,
                                const __nv_bfloat16 *__restrict__ mix_up,
                                const float *__restrict__ normed,
                                float *__restrict__ mixed,
                                __nv_bfloat16 *__restrict__ mixed_bf16,
                                int lowrank, int hidden, int streams,
                                int rows) {
    __shared__ __align__(16) __nv_bfloat16 wbuf[ew_hyper_up_streams]
                                                 [ew_hyper_up_vec_warps *
                                                  ew_hyper_up_vec_lowrank];
    __shared__ float park[ew_hyper_up_vec_warps][5 * ew_hyper_up_streams];
    assert(rows == 5);
    assert(streams == ew_hyper_up_streams);
    ew_hyper_up_column_rows_vec_body<5>(
        lowrank_values, mix_up, normed, mixed, mixed_bf16, lowrank, hidden,
        wbuf[0], &park[0][0], static_cast<int>(threadIdx.x));
}

// ---------------------------------------------------------------------------
// The row-batched decode split over the **hc8** layout: `ew_hyper_down_hc8_rows`
// and `ew_hyper_up_hc8_rows`, the `k + 1`-row verify's form of the two phases
// above. Same tiles, same per-row arithmetic, same word for a row as the
// one-token kernel's (`the row-batched hyper mix is bit-identical to the
// one-token split, row for row`) — over int8 codes and fp16 scales.
template <int kRows>
__device__ __forceinline__ void ew_chain_dot_hc8_rows(
    const float *__restrict__ a, int row_stride, int row_base, int rows,
    const int8_t *__restrict__ b, const __half *__restrict__ scales,
    float *tile, int count, float *sums) {
    assert(a != nullptr);
    assert(b != nullptr);
    assert(scales != nullptr);
    assert(count > 0);
    assert(rows > 0);

    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
#pragma unroll
    for (int t = 0; t < kRows; ++t) {
        sums[t] = 0.0f;
    }
    int base = 0;
    uint4 raw[2];
    uint4 ahead[2];
    const bool staged = base + ew_chain_tile <= count;
    if (staged) {
        ew_chain_load_hc8(b, base, lane, raw);
    }
    while (base + ew_chain_tile <= count) {
        const int next = base + ew_chain_tile;
        const bool more = next + ew_chain_tile <= count;
        if (more) {
            ew_chain_load_hc8(b, next, lane, ahead);
        }
        ew_chain_stage_hc8(raw, scales, base, lane, tile);
        __syncwarp();
        for (int j = 0; j < ew_chain_tile / ew_warp; ++j) {
            const int offset = lane + ew_warp * j;
            const float weight = tile[offset];
#pragma unroll
            for (int t = 0; t < kRows; ++t) {
                const int seq = row_base + t;
                const int clamped = (seq < rows) ? seq : (rows - 1);
                sums[t] += a[static_cast<long>(clamped) *
                                 static_cast<long>(row_stride) +
                             base + offset] *
                           weight;
            }
        }
        __syncwarp();
        if (more) {
            for (int v = 0; v < 2; ++v) {
                raw[v] = ahead[v];
            }
        }
        base = next;
    }
    for (int index = base + lane; index < count; index += ew_warp) {
        const float weight = static_cast<float>(b[index]) *
                             __half2float(scales[index / hyper_hc8_block]);
#pragma unroll
        for (int t = 0; t < kRows; ++t) {
            const int seq = row_base + t;
            const int clamped = (seq < rows) ? seq : (rows - 1);
            sums[t] += a[static_cast<long>(clamped) *
                             static_cast<long>(row_stride) +
                         index] *
                       weight;
        }
    }
}

template <int kRows>
__device__ __forceinline__ void ew_hyper_down_rows_body_hc8(
    const float *__restrict__ normed, const int8_t *__restrict__ mix_down,
    const __half *__restrict__ mix_down_scales,
    const __nv_bfloat16 *__restrict__ inject_weight,
    float *__restrict__ lowrank_values, float *__restrict__ injection,
    int hyper, int lowrank, int streams, int rows, float *shared) {
    assert(hyper > 0);
    assert(hyper % hyper_hc8_block == 0);
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const float divisor = static_cast<float>(streams);
    const int which = static_cast<int>(blockIdx.x);
    assert(which < lowrank + streams);
    const bool is_down = which < lowrank;
    if (!is_down) {
        assert(inject_weight != nullptr);
        assert(injection != nullptr);
    }
    const int blocks = hyper / hyper_hc8_block;
    for (int base = 0; base < rows; base += kRows) {
        float sums[kRows];
        if (is_down) {
            assert(mix_down_scales != nullptr);
            ew_chain_dot_hc8_rows<kRows>(
                normed, hyper, base, rows,
                mix_down + static_cast<long>(which) * hyper,
                mix_down_scales + static_cast<long>(which) * blocks, shared,
                hyper, sums);
        } else {
            const __nv_bfloat16 *weight_row =
                inject_weight + static_cast<long>(which - lowrank) * hyper;
            ew_chain_dot_bf16_rows<kRows>(normed, hyper, base, rows,
                                          weight_row, shared, hyper, sums);
        }
#pragma unroll
        for (int b = 0; b < kRows; ++b) {
            const int seq = base + b;
            const float total = ew_warp_sum(sums[b]);
            if (lane == 0 && seq < rows) {
                if (is_down) {
                    lowrank_values[static_cast<long>(seq) * lowrank + which] =
                        ew_activate(total / divisor, activation_silu);
                } else {
                    injection[static_cast<long>(seq) * streams +
                              (which - lowrank)] =
                        2.0f * ew_sigmoid(total / divisor);
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(ew_warp)
ew_hyper_down_hc8_rows(const float *__restrict__ normed,
                       const int8_t *__restrict__ mix_down,
                       const __half *__restrict__ mix_down_scales,
                       const __nv_bfloat16 *__restrict__ inject_weight,
                       float *__restrict__ lowrank_values,
                       float *__restrict__ injection, int hyper, int lowrank,
                       int streams, int rows) {
    extern __shared__ float shared[];
    assert(hyper > 0);
    assert(lowrank > 0);
    assert(streams > 0);
    assert(rows > 0);
    if (rows <= ew_hyper_rows_tile) {
        ew_hyper_down_rows_body_hc8<ew_hyper_rows_tile>(
            normed, mix_down, mix_down_scales, inject_weight, lowrank_values,
            injection, hyper, lowrank, streams, rows, shared);
    } else if (rows <= 2 * ew_hyper_rows_tile) {
        ew_hyper_down_rows_body_hc8<2 * ew_hyper_rows_tile>(
            normed, mix_down, mix_down_scales, inject_weight, lowrank_values,
            injection, hyper, lowrank, streams, rows, shared);
    } else if (rows <= ew_hyper_rows_tile_max) {
        ew_hyper_down_rows_body_hc8<ew_hyper_rows_tile_max>(
            normed, mix_down, mix_down_scales, inject_weight, lowrank_values,
            injection, hyper, lowrank, streams, rows, shared);
    } else {
        ew_hyper_down_rows_body_hc8<2 * ew_hyper_rows_tile>(
            normed, mix_down, mix_down_scales, inject_weight, lowrank_values,
            injection, hyper, lowrank, streams, rows, shared);
    }
}

// ---------------------------------------------------------------------------
// W20-HYPERTILE: the row-batched **hc8** `down` kernel at the verify depths
// (rows 2, 3, 5) and the production shape (hidden 2560, streams 4, lowrank
// 320, injection rows in bf16).
//
// `ew_hyper_down_hc8_rows` above is the generic fallback. Its ungrouped body
// reads `rows` x 40 KiB of f32 activation per warp out of L2 (one weight row
// a warp; at rows 3 it takes the four-row tile) and stages dequantised f32
// weights through a 16-way shared bank conflict (`ew_chain_stage_hc8` writes
// `tile[16 * lane + j]`): over 16 cold matrices (`bench_down3`, 320 code rows)
// rows 2 14.66 us, rows 3 19.95 us, rows 5 26.57 us.
//
// This kernel is the mechanism that replaces it on the default
// `INFERNO_HYPER_HC8=down` path:
//  * 36 blocks x 3 warps (108 warps, one block per SM): three code rows a
//    warp over 108 groups = 324 output rows (320 code rows of `mix_down` plus
//    the 4 bf16 injection rows).
//  * the activation tiles are staged once per block through cp.async into a
//    double-buffered shared tile and read from shared in the `lane + 32 * j`
//    order, so each block reads its rows' 40 KiB once instead of every warp.
//  * code rows keep raw int8 codes and per-32 fp16 scales in shared (two
//    16-byte code loads a lane per row a tile, stored raw) and dequantise in
//    the j loop; the f32 tile transpose is gone.
//  * weight tiles are pipelined two tiles ahead (unroll-by-2, alternating
//    register slots) so a tile's DRAM latency is covered by two tiles of
//    compute.
//  * the four bf16 injection rows are slot 2 of four warps placed one per
//    block (group 8, 44, 80, 107), staged through the same two-tile pipeline
//    into the same shared row slot the code rows use (four 16-byte chunks a
//    lane), so the code path never branches per element, the mixed warps sit
//    in four different blocks, and every warp has the same memory access
//    pattern behind the block's per-tile barriers.  A mixed path that read
//    the inject row straight from global in the j loop measured 24.0 us a
//    launch in situ (block-35 tail) against 16.0 us inject-free.
// Every per-row accumulation order is the one-token kernel's own (`lane +
// 32 * j` ascending per 1024-element tile, tiles ascending, `ew_warp_sum`,
// then the stream divide and activation), so every output word is
// `ew_hyper_down_hc8_rows`' word. Measured over 16 cold matrices
// (`bench_down5`, inject-free 320 rows): rows 2 14.39 us, rows 3 15.99 us,
// rows 5 16.03 us against 14.73 / 19.95 / 26.57 us.
static constexpr int ew_hyper_hc8_rows_warps = 3;
static constexpr int ew_hyper_hc8_rows_threads = ew_hyper_hc8_rows_warps * ew_warp;
static constexpr int ew_hyper_hc8_rows_groups = 108;
static constexpr int ew_hyper_hc8_rows_lowrank = 320;
static constexpr int ew_hyper_hc8_rows_streams = 4;
static constexpr int ew_hyper_hc8_rows_hidden = 2560;
static constexpr int ew_hyper_hc8_rows_hyper =
    ew_hyper_hc8_rows_streams * ew_hyper_hc8_rows_hidden;
static constexpr int ew_hyper_hc8_rows_tile = 1024;
static constexpr int ew_hyper_hc8_rows_slot = 2048;
static constexpr int ew_hyper_hc8_rows_tiles =
    ew_hyper_hc8_rows_hyper / ew_hyper_hc8_rows_tile;

__device__ __forceinline__ void ew_cp_async16(void *smem, const void *gmem) {
    const unsigned int shared_addr =
        static_cast<unsigned int>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(
                     shared_addr),
                 "l"(gmem)
                 : "memory");
}

__device__ __forceinline__ void ew_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void ew_cp_wait1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ void ew_cp_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

// Index of the inject row a mixed warp carries, or -1 for a code-only warp.
__device__ __forceinline__ int ew_hc8_rows_mixed_index(int group) {
    if (group == 8) return 0;
    if (group == 44) return 1;
    if (group == 80) return 2;
    if (group == 107) return 3;
    return -1;
}

// Number of mixed warps before `group` (each consumed two code rows rather
// than three, so a group's first code row is `3 * group - before`).
__device__ __forceinline__ int ew_hc8_rows_mixed_before(int group) {
    int count = 0;
    if (group > 8) count += 1;
    if (group > 44) count += 1;
    if (group > 80) count += 1;
    if (group > 107) count += 1;
    return count;
}

template <int kRows>
__device__ __forceinline__ void ew_hc8_rows_stage_act(
    const float *__restrict__ normed, float *buf, int at, int hyper) {
    const int t = static_cast<int>(threadIdx.x);
    constexpr int kVec = kRows * ew_hyper_hc8_rows_tile / 4;
    for (int i = t; i < kVec; i += ew_hyper_hc8_rows_threads) {
        const int row = i >> 8;
        const int s4 = i & 255;
        ew_cp_async16(buf + row * ew_hyper_hc8_rows_tile + s4 * 4,
                      normed + static_cast<long>(row) * hyper + at + s4 * 4);
    }
}

template <int kRows>
__device__ __forceinline__ void ew_hc8_rows_tile_code(
    const float *__restrict__ cur, const int8_t *code_row[3],
    const __half *scale_row[3], float (&sums)[3][kRows],
    int8_t *__restrict__ wcbuf, __half *__restrict__ wsbuf,
    uint4 (&slot)[3][4], int h, int lane) {
    const int at = h * ew_hyper_hc8_rows_tile;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        uint4 *dst =
            reinterpret_cast<uint4 *>(wcbuf + i * ew_hyper_hc8_rows_slot);
        dst[lane] = slot[i][0];
        dst[ew_warp + lane] = slot[i][1];
        wsbuf[i * 32 + lane] = scale_row[i][(at >> 5) + lane];
    }
    __syncwarp();
    if (h + 2 < ew_hyper_hc8_rows_tiles) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            ew_chain_load_hc8(code_row[i],
                              at + 2 * ew_hyper_hc8_rows_tile, lane,
                              slot[i]);
        }
    }
#pragma unroll
    for (int j = 0; j < ew_hyper_hc8_rows_tile / ew_warp; ++j) {
        const int offset = lane + ew_warp * j;
        float weight[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            weight[i] = static_cast<float>(
                            wcbuf[i * ew_hyper_hc8_rows_slot + offset]) *
                        __half2float(wsbuf[i * 32 + j]);
        }
        float value[kRows];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            value[r] = cur[r * ew_hyper_hc8_rows_tile + offset];
        }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                sums[i][r] += value[r] * weight[i];
            }
        }
    }
    __syncwarp();
}

template <int kRows>
__device__ __forceinline__ void ew_hc8_rows_tile_mixed(
    const float *__restrict__ cur, const int8_t *code_row[3],
    const __half *scale_row[3], const __nv_bfloat16 *__restrict__ inject_row,
    float (&sums)[3][kRows], int8_t *__restrict__ wcbuf,
    __half *__restrict__ wsbuf, uint4 (&slot)[3][4], int h, int lane) {
    const int at = h * ew_hyper_hc8_rows_tile;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint4 *dst =
            reinterpret_cast<uint4 *>(wcbuf + i * ew_hyper_hc8_rows_slot);
        dst[lane] = slot[i][0];
        dst[ew_warp + lane] = slot[i][1];
        wsbuf[i * 32 + lane] = scale_row[i][(at >> 5) + lane];
    }
    {
        // Slot 2 carries the bf16 injection row: four 16-byte chunks a lane
        // staged into the same shared row slot the code rows use, so the
        // mixed warp has a code row's memory access pattern rather than a
        // single-warp global stream behind the block's tile barriers.
        __nv_bfloat16 *tile2 =
            reinterpret_cast<__nv_bfloat16 *>(wcbuf +
                                              2 * ew_hyper_hc8_rows_slot);
#pragma unroll
        for (int v = 0; v < ew_chain_vectors; ++v) {
            reinterpret_cast<uint4 *>(tile2)[lane + 32 * v] = slot[2][v];
        }
    }
    __syncwarp();
    if (h + 2 < ew_hyper_hc8_rows_tiles) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            ew_chain_load_hc8(code_row[i],
                              at + 2 * ew_hyper_hc8_rows_tile, lane,
                              slot[i]);
        }
        ew_chain_load(inject_row, at + 2 * ew_hyper_hc8_rows_tile, lane,
                      slot[2]);
    }
#pragma unroll
    for (int j = 0; j < ew_hyper_hc8_rows_tile / ew_warp; ++j) {
        const int offset = lane + ew_warp * j;
        float weight[3];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            weight[i] = static_cast<float>(
                            wcbuf[i * ew_hyper_hc8_rows_slot + offset]) *
                        __half2float(wsbuf[i * 32 + j]);
        }
        weight[2] = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16 *>(
                wcbuf + 2 * ew_hyper_hc8_rows_slot)[offset]);
        float value[kRows];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            value[r] = cur[r * ew_hyper_hc8_rows_tile + offset];
        }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                sums[i][r] += value[r] * weight[i];
            }
        }
    }
    __syncwarp();
}

template <int kRows>
__device__ __forceinline__ void ew_hyper_down_hc8_rows_pipeline(
    const float *__restrict__ normed, const int8_t *__restrict__ mix_down,
    const __half *__restrict__ mix_down_scales,
    const __nv_bfloat16 *__restrict__ inject_weight,
    float *__restrict__ lowrank_values, float *__restrict__ injection,
    int hyper, int lowrank, int streams, int rows, float *park) {
    extern __shared__ __align__(16) char smem[];
    assert(rows == kRows);
    assert(hyper == ew_hyper_hc8_rows_hyper);
    assert(lowrank == ew_hyper_hc8_rows_lowrank);
    assert(streams == ew_hyper_hc8_rows_streams);
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t % ew_warp;
    const int warp = t / ew_warp;
    const float divisor = static_cast<float>(ew_hyper_hc8_rows_streams);
    const int group =
        static_cast<int>(blockIdx.x) * ew_hyper_hc8_rows_warps + warp;
    assert(group < ew_hyper_hc8_rows_groups);
    const bool has_inject = inject_weight != nullptr;
    const int mixed_index = has_inject ? ew_hc8_rows_mixed_index(group) : -1;
    const bool mixed = mixed_index >= 0;
    const int base =
        3 * group - (has_inject ? ew_hc8_rows_mixed_before(group) : 0);
    const int blocks_per_row = hyper / hyper_hc8_block;
    const int8_t *code_row[3];
    const __half *scale_row[3];
    const __nv_bfloat16 *inject_row = inject_weight;
    if (mixed) {
        code_row[0] = mix_down + static_cast<long>(base) * hyper;
        code_row[1] = mix_down + static_cast<long>(base + 1) * hyper;
        code_row[2] = mix_down;
        scale_row[0] =
            mix_down_scales + static_cast<long>(base) * blocks_per_row;
        scale_row[1] =
            mix_down_scales + static_cast<long>(base + 1) * blocks_per_row;
        scale_row[2] = mix_down_scales;
        inject_row = inject_weight + static_cast<long>(mixed_index) * hyper;
    } else {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            int which = base + i;
            if (which >= lowrank) which = lowrank - 1;
            code_row[i] = mix_down + static_cast<long>(which) * hyper;
            scale_row[i] =
                mix_down_scales + static_cast<long>(which) * blocks_per_row;
        }
    }
    float sums[3][kRows];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            sums[i][r] = 0.0f;
        }
    }
    float *act = reinterpret_cast<float *>(smem);
    int8_t *cbuf = reinterpret_cast<int8_t *>(
        act + 2 * kRows * ew_hyper_hc8_rows_tile);
    __half *sbuf = reinterpret_cast<__half *>(
        cbuf + ew_hyper_hc8_rows_warps * 3 * ew_hyper_hc8_rows_slot);
    ew_hc8_rows_stage_act<kRows>(normed, act, 0, hyper);
    ew_cp_commit();
    ew_hc8_rows_stage_act<kRows>(normed, act + kRows * ew_hyper_hc8_rows_tile,
                                 ew_hyper_hc8_rows_tile, hyper);
    ew_cp_commit();
    uint4 slot_a[3][4];
    uint4 slot_b[3][4];
    if (mixed) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            ew_chain_load_hc8(code_row[i], 0, lane, slot_a[i]);
            ew_chain_load_hc8(code_row[i], ew_hyper_hc8_rows_tile, lane,
                              slot_b[i]);
        }
        ew_chain_load(inject_row, 0, lane, slot_a[2]);
        ew_chain_load(inject_row, ew_hyper_hc8_rows_tile, lane, slot_b[2]);
    } else {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            ew_chain_load_hc8(code_row[i], 0, lane, slot_a[i]);
            ew_chain_load_hc8(code_row[i], ew_hyper_hc8_rows_tile, lane,
                              slot_b[i]);
        }
    }
    int8_t *wcbuf = cbuf + warp * 3 * ew_hyper_hc8_rows_slot;
    __half *wsbuf = sbuf + warp * 3 * 32;
#pragma unroll 1
    for (int pair = 0; pair < ew_hyper_hc8_rows_tiles / 2; ++pair) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int h = pair * 2 + half;
            const int at = h * ew_hyper_hc8_rows_tile;
            if (h + 1 < ew_hyper_hc8_rows_tiles) {
                ew_cp_wait1();
            } else {
                ew_cp_wait0();
            }
            __syncthreads();
            const float *cur = act + (h & 1) * kRows * ew_hyper_hc8_rows_tile;
            if (mixed) {
                if (half == 0) {
                    ew_hc8_rows_tile_mixed<kRows>(
                        cur, code_row, scale_row, inject_row, sums, wcbuf,
                        wsbuf, slot_a, h, lane);
                } else {
                    ew_hc8_rows_tile_mixed<kRows>(
                        cur, code_row, scale_row, inject_row, sums, wcbuf,
                        wsbuf, slot_b, h, lane);
                }
            } else if (has_inject || group < ew_hyper_hc8_rows_groups - 1) {
                if (half == 0) {
                    ew_hc8_rows_tile_code<kRows>(cur, code_row, scale_row, sums,
                                                 wcbuf, wsbuf, slot_a, h,
                                                 lane);
                } else {
                    ew_hc8_rows_tile_code<kRows>(cur, code_row, scale_row, sums,
                                                 wcbuf, wsbuf, slot_b, h,
                                                 lane);
                }
            }
            __syncthreads();
            if (h + 2 < ew_hyper_hc8_rows_tiles) {
                ew_hc8_rows_stage_act<kRows>(
                    normed, act + (h & 1) * kRows * ew_hyper_hc8_rows_tile,
                    at + 2 * ew_hyper_hc8_rows_tile, hyper);
                ew_cp_commit();
            }
        }
    }
    if (!has_inject && group == ew_hyper_hc8_rows_groups - 1) return;
    float *my_park = park + warp * (3 * kRows);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const float total_sum = ew_warp_sum(sums[i][r]);
            if (lane == 0) {
                my_park[i * kRows + r] = total_sum;
            }
        }
    }
    __syncwarp();
    if (lane < 3 * kRows) {
        const int i = lane / kRows;
        const int r = lane % kRows;
        const float total_sum = my_park[lane];
        if (mixed && i == 2) {
            injection[static_cast<long>(r) * ew_hyper_hc8_rows_streams +
                      mixed_index] = 2.0f * ew_sigmoid(total_sum / divisor);
        } else {
            const int which = base + i;
            if (which < lowrank) {
                lowrank_values[static_cast<long>(r) * lowrank + which] =
                    ew_activate(total_sum / divisor, activation_silu);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(ew_hyper_hc8_rows_threads)
ew_hyper_down_hc8_rows2(const float *__restrict__ normed,
                        const int8_t *__restrict__ mix_down,
                        const __half *__restrict__ mix_down_scales,
                        const __nv_bfloat16 *__restrict__ inject_weight,
                        float *__restrict__ lowrank_values,
                        float *__restrict__ injection, int hyper, int lowrank,
                        int streams, int rows) {
    __shared__ float park[ew_hyper_hc8_rows_warps * 3 * 2];
    ew_hyper_down_hc8_rows_pipeline<2>(
        normed, mix_down, mix_down_scales, inject_weight, lowrank_values,
        injection, hyper, lowrank, streams, rows, park);
}

extern "C" __global__ void __launch_bounds__(ew_hyper_hc8_rows_threads)
ew_hyper_down_hc8_rows3(const float *__restrict__ normed,
                        const int8_t *__restrict__ mix_down,
                        const __half *__restrict__ mix_down_scales,
                        const __nv_bfloat16 *__restrict__ inject_weight,
                        float *__restrict__ lowrank_values,
                        float *__restrict__ injection, int hyper, int lowrank,
                        int streams, int rows) {
    __shared__ float park[ew_hyper_hc8_rows_warps * 3 * 3];
    ew_hyper_down_hc8_rows_pipeline<3>(
        normed, mix_down, mix_down_scales, inject_weight, lowrank_values,
        injection, hyper, lowrank, streams, rows, park);
}

extern "C" __global__ void __launch_bounds__(ew_hyper_hc8_rows_threads)
ew_hyper_down_hc8_rows5(const float *__restrict__ normed,
                        const int8_t *__restrict__ mix_down,
                        const __half *__restrict__ mix_down_scales,
                        const __nv_bfloat16 *__restrict__ inject_weight,
                        float *__restrict__ lowrank_values,
                        float *__restrict__ injection, int hyper, int lowrank,
                        int streams, int rows) {
    __shared__ float park[ew_hyper_hc8_rows_warps * 3 * 5];
    ew_hyper_down_hc8_rows_pipeline<5>(
        normed, mix_down, mix_down_scales, inject_weight, lowrank_values,
        injection, hyper, lowrank, streams, rows, park);
}

template <int Streams, int kRows>
__device__ __forceinline__ void ew_hyper_up_column_rows_hc8(
    const float *__restrict__ lowrank_values,
    const int8_t *__restrict__ mix_up,
    const __half *__restrict__ mix_up_scales,
    const float *__restrict__ normed, float *__restrict__ mixed,
    __nv_bfloat16 *__restrict__ mixed_bf16, int lowrank, int hidden,
    int rows) {
    assert(lowrank > 0);
    assert(hidden > 0);
    assert(rows > 0);
    assert(lowrank % hyper_hc8_block == 0);
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const int warps = static_cast<int>(blockDim.x) / ew_warp;
    const int column = static_cast<int>(blockIdx.x) * warps + warp;
    if (column >= hidden) {
        return;
    }
    const float divisor = static_cast<float>(Streams);
    const long hyper_stride = static_cast<long>(Streams) * hidden;
    const int blocks = lowrank / hyper_hc8_block;
    const int8_t *code_rows[Streams];
    const __half *scale_rows[Streams];
#pragma unroll
    for (int s = 0; s < Streams; ++s) {
        code_rows[s] = mix_up + static_cast<long>(s) * hidden * lowrank +
                       static_cast<long>(column) * lowrank;
        scale_rows[s] = mix_up_scales +
                        (static_cast<long>(s) * hidden + column) * blocks;
    }
    for (int row_base = 0; row_base < rows; row_base += kRows) {
        float sums[kRows][Streams];
#pragma unroll
        for (int t = 0; t < kRows; ++t) {
#pragma unroll
            for (int s = 0; s < Streams; ++s) {
                sums[t][s] = 0.0f;
            }
        }
        int base = 0;
        for (; base + ew_warp <= lowrank; base += ew_warp) {
            const int index = base + lane;
            const int block = base / hyper_hc8_block;
            float weight[Streams];
#pragma unroll
            for (int s = 0; s < Streams; ++s) {
                weight[s] = static_cast<float>(code_rows[s][index]) *
                            __half2float(scale_rows[s][block]);
            }
#pragma unroll
            for (int t = 0; t < kRows; ++t) {
                const int seq = row_base + t;
                const int clamped = (seq < rows) ? seq : (rows - 1);
                const float value =
                    lowrank_values[static_cast<long>(clamped) * lowrank +
                                   index];
#pragma unroll
                for (int s = 0; s < Streams; ++s) {
                    sums[t][s] += value * weight[s];
                }
            }
        }
        for (int index = base + lane; index < lowrank; index += ew_warp) {
#pragma unroll
            for (int t = 0; t < kRows; ++t) {
                const int seq = row_base + t;
                const int clamped = (seq < rows) ? seq : (rows - 1);
                const float value =
                    lowrank_values[static_cast<long>(clamped) * lowrank +
                                   index];
#pragma unroll
                for (int s = 0; s < Streams; ++s) {
                    const float weight = static_cast<float>(
                                             code_rows[s][index]) *
                                         __half2float(scale_rows[s]
                                                                [index /
                                                                 hyper_hc8_block]);
                    sums[t][s] += value * weight;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < kRows; ++t) {
            const int seq = row_base + t;
            float totals[Streams];
#pragma unroll
            for (int s = 0; s < Streams; ++s) {
                totals[s] = ew_warp_sum(sums[t][s]);
            }
            if (lane == 0 && seq < rows) {
                float total = 0.0f;
#pragma unroll
                for (int s = 0; s < Streams; ++s) {
                    total += ew_sigmoid(totals[s]) *
                             normed[static_cast<long>(seq) * hyper_stride +
                                    static_cast<long>(s) * hidden + column];
                }
                const float value = total / divisor;
                mixed[static_cast<long>(seq) * hidden + column] = value;
                if (mixed_bf16 != nullptr) {
                    mixed_bf16[static_cast<long>(seq) * hidden + column] =
                        __float2bfloat16_rn(value);
                }
            }
        }
    }
}

template <int Streams>
__device__ __forceinline__ void ew_hyper_up_hc8_rows_dispatch(
    const float *__restrict__ lowrank_values,
    const int8_t *__restrict__ mix_up,
    const __half *__restrict__ mix_up_scales,
    const float *__restrict__ normed, float *__restrict__ mixed,
    __nv_bfloat16 *__restrict__ mixed_bf16, int lowrank, int hidden,
    int rows) {
    if (rows <= ew_hyper_rows_tile) {
        ew_hyper_up_column_rows_hc8<Streams, ew_hyper_rows_tile>(
            lowrank_values, mix_up, mix_up_scales, normed, mixed, mixed_bf16,
            lowrank, hidden, rows);
    } else if (rows <= 2 * ew_hyper_rows_tile) {
        ew_hyper_up_column_rows_hc8<Streams, 2 * ew_hyper_rows_tile>(
            lowrank_values, mix_up, mix_up_scales, normed, mixed, mixed_bf16,
            lowrank, hidden, rows);
    } else if (rows <= ew_hyper_rows_tile_max) {
        ew_hyper_up_column_rows_hc8<Streams, ew_hyper_rows_tile_max>(
            lowrank_values, mix_up, mix_up_scales, normed, mixed, mixed_bf16,
            lowrank, hidden, rows);
    } else {
        ew_hyper_up_column_rows_hc8<Streams, 2 * ew_hyper_rows_tile>(
            lowrank_values, mix_up, mix_up_scales, normed, mixed, mixed_bf16,
            lowrank, hidden, rows);
    }
}

extern "C" __global__ void __launch_bounds__(ew_threads)
ew_hyper_up_hc8_rows(const float *__restrict__ lowrank_values,
                     const int8_t *__restrict__ mix_up,
                     const __half *__restrict__ mix_up_scales,
                     const float *__restrict__ normed,
                     float *__restrict__ mixed,
                     __nv_bfloat16 *__restrict__ mixed_bf16, int lowrank,
                     int hidden, int streams, int rows) {
    assert(lowrank > 0);
    assert(hidden > 0);
    assert(streams > 0);
    assert(rows > 0);
    assert(ew_warps % streams == 0);
    if (streams == 1) {
        ew_hyper_up_hc8_rows_dispatch<1>(lowrank_values, mix_up,
                                         mix_up_scales, normed, mixed,
                                         mixed_bf16, lowrank, hidden, rows);
    } else if (streams == 2) {
        ew_hyper_up_hc8_rows_dispatch<2>(lowrank_values, mix_up,
                                         mix_up_scales, normed, mixed,
                                         mixed_bf16, lowrank, hidden, rows);
    } else if (streams == 4) {
        ew_hyper_up_hc8_rows_dispatch<4>(lowrank_values, mix_up,
                                         mix_up_scales, normed, mixed,
                                         mixed_bf16, lowrank, hidden, rows);
    } else {
        assert(streams == ew_warps);
        ew_hyper_up_hc8_rows_dispatch<ew_warps>(lowrank_values, mix_up,
                                                mix_up_scales, normed, mixed,
                                                mixed_bf16, lowrank, hidden,
                                                rows);
    }
}

// `out = float(code) * __half2float(scale)` over one hc8 weight matrix, written
// as BF16: the prefill forms read bf16 weights where they lie and keep their own
// kernels, so the exec widens a converted mix matrix into a per-rank mirror
// once before a prefill launch and the prefill arithmetic is the shipped one
// over the hc8 values (rounded once more to bf16, which is the format's only
// double rounding).
//
// `count` is one matrix's element count, and `scales` is one fp16 scale per
// `hyper_hc8_block` elements, row-major - the same block order the decode
// kernels read.
extern "C" __global__ void __launch_bounds__(ew_threads)
ew_hyper_hc8_dequant_bf16(const int8_t *__restrict__ codes,
                          const __half *__restrict__ scales,
                          __nv_bfloat16 *__restrict__ out, int count) {
    assert(codes != nullptr);
    assert(scales != nullptr);
    assert(out != nullptr);
    assert(count > 0);
    for (int index = static_cast<int>(blockIdx.x) * ew_threads +
                     static_cast<int>(threadIdx.x);
         index < count; index += static_cast<int>(gridDim.x) * ew_threads) {
        const float weight =
            static_cast<float>(codes[index]) *
            __half2float(scales[index / hyper_hc8_block]);
        out[index] = __float2bfloat16_rn(weight);
    }
}

// The mixed mean used to be a fourth launch — the sigmoid mix weights `up`
// produces on `hyper` output rows, reduced four streams at a time on the
// `hidden` columns they share. `ew_hyper_up_bf16` owns the weights and the mean
// of one column in one warp, so no fourth launch exists; the injection, which
// used to ride in `up`'s tail warps, is a row of `ew_hyper_down_bf16`'s grid.
// Nothing else changed hands, and the expressions are the fused kernel's own,
// so the results are bit-identical.
//
// `out = silu(a) * b`, the MLP's elementwise product.
extern "C" __global__ void __launch_bounds__(ew_threads)
ew_silu_mul(const float *__restrict__ a, const float *__restrict__ b,
            float *__restrict__ out, int count) {
    assert(count > 0);
    for (int index = static_cast<int>(blockIdx.x) * ew_threads +
                     static_cast<int>(threadIdx.x);
         index < count; index += static_cast<int>(gridDim.x) * ew_threads) {
        out[index] = ew_activate(a[index], activation_silu) * b[index];
    }
}

// `out = sigmoid(a)`: the shared-expert gate and the attention output gate.
extern "C" __global__ void __launch_bounds__(ew_threads)
ew_sigmoid_gate(const float *__restrict__ a, float *__restrict__ out,
                int count) {
    assert(count > 0);
    for (int index = static_cast<int>(blockIdx.x) * ew_threads +
                     static_cast<int>(threadIdx.x);
         index < count; index += static_cast<int>(gridDim.x) * ew_threads) {
        out[index] = ew_sigmoid(a[index]);
    }
}

// In-place softmax over every row of `[rows][columns]`, matching `ops.softmax`
// including the all-`-inf` row, which becomes zeros rather than NaN.
extern "C" __global__ void __launch_bounds__(ew_threads)
ew_softmax_rows(float *__restrict__ values, int rows, int columns) {
    extern __shared__ float shared[];
    assert(columns > 0);
    assert(rows > 0);

    const int row = static_cast<int>(blockIdx.x);
    assert(row < rows);
    float *data = values + static_cast<long>(row) * columns;

    float largest = -INFINITY;
    for (int i = static_cast<int>(threadIdx.x); i < columns; i += ew_threads) {
        largest = fmaxf(largest, data[i]);
    }
    // A mask leaves the diagonal visible, so the maximum is finite; the
    // reference's zero-row path is reproduced anyway because a NaN row would
    // otherwise pass every downstream comparison by never comparing greater.
    float value_shared = largest;
    int index_shared = 0;
    float selected = 0.0f;
    int selected_index = 0;
    __shared__ float largest_shared[ew_threads];
    __shared__ int largest_index[ew_threads];
    ew_block_argmax(value_shared, index_shared, largest_shared, largest_index,
                    &selected, &selected_index);
    if (selected == -INFINITY) {
        for (int i = static_cast<int>(threadIdx.x); i < columns;
             i += ew_threads) {
            data[i] = 0.0f;
        }
        return;
    }

    float total = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < columns; i += ew_threads) {
        const float exponential = expf(data[i] - selected);
        data[i] = exponential;
        total += exponential;
    }
    const float sum = ew_block_sum(total, shared);
    assert(sum > 0.0f);
    const float inverse = 1.0f / sum;
    for (int i = static_cast<int>(threadIdx.x); i < columns; i += ew_threads) {
        data[i] *= inverse;
    }
}

// Index of the largest value of `[count]`, lowest index on an exact tie.
extern "C" __global__ void __launch_bounds__(ew_threads)
ew_argmax(const float *__restrict__ values, int count,
          int *__restrict__ out_index, float *__restrict__ out_value) {
    __shared__ float value_shared[ew_threads];
    __shared__ int index_shared[ew_threads];
    assert(count > 0);

    float best = -INFINITY;
    int best_index = -1;
    for (int index = static_cast<int>(threadIdx.x); index < count;
         index += ew_threads) {
        const float value = values[index];
        if (ew_outranks(value, index, best, best_index)) {
            best = value;
            best_index = index;
        }
    }
    float selected_value = 0.0f;
    int selected_index = 0;
    ew_block_argmax(best, best_index, value_shared, index_shared,
                    &selected_value, &selected_index);
    if (threadIdx.x == 0) {
        out_index[0] = selected_index;
        out_value[0] = selected_value;
    }
}

// The **staged** argmax of a vocabulary-sized row: `gridDim.x` blocks over one
// launch, each writing the best `(value, index)` pair of its own subset, then
// `ew_argmax_pairs` reducing the pairs in a second launch.
//
// **Why.** `ew_argmax` is one block, so the head's logit row - 248,320 f32 =
// 993 KB, every byte of which that one SM reads in a data-dependent loop - is
// the tail rank's largest term after the head GEMV itself: **0.133 ms** isolated
// on a cold row and **0.303 ms** in the step (kernel audit, one token). It is the
// last thing the `argmax_index` D2H waits for, i.e. it is on the serial chain of
// every decode step. Split over 128 blocks the same scan is 0.004 ms including
// its second launch.
//
// **Same value, same index.** Every partial is the maximum of its block's subset
// under `ew_outranks` - the larger value wins, an exact tie goes to the lower
// index - which is a strict total order over the row's indices, and a maximum
// over a partition of a set under a total order is the maximum over the set.
// The subsets here are a stride union rather than contiguous ranges: that changes
// which block holds an index and never the ordering, so no tie rule moves.
extern "C" __global__ void __launch_bounds__(ew_threads)
ew_argmax_partials(const float *__restrict__ values, int count,
                   float *__restrict__ out_value, int *__restrict__ out_index) {
    __shared__ float value_shared[ew_threads];
    __shared__ int index_shared[ew_threads];
    assert(count > 0);

    float best = -INFINITY;
    int best_index = -1;
    const int stride = static_cast<int>(gridDim.x) * ew_threads;
    for (int index = static_cast<int>(blockIdx.x) * ew_threads +
                     static_cast<int>(threadIdx.x);
         index < count; index += stride) {
        const float value = values[index];
        if (ew_outranks(value, index, best, best_index)) {
            best = value;
            best_index = index;
        }
    }
    float selected_value = 0.0f;
    int selected_index = 0;
    ew_block_argmax(best, best_index, value_shared, index_shared,
                    &selected_value, &selected_index);
    if (threadIdx.x == 0) {
        out_value[blockIdx.x] = selected_value;
        out_index[blockIdx.x] = selected_index;
    }
}

// Reduces `ew_argmax_partials`' pairs under the same `ew_outranks` order. One
// block: the pair count is the first launch's grid, a few hundred at most.
extern "C" __global__ void __launch_bounds__(ew_threads)
ew_argmax_pairs(const float *__restrict__ values,
                const int *__restrict__ indices, int count,
                int *__restrict__ out_index, float *__restrict__ out_value) {
    __shared__ float value_shared[ew_threads];
    __shared__ int index_shared[ew_threads];
    assert(count > 0);

    float best = -INFINITY;
    int best_index = -1;
    for (int index = static_cast<int>(threadIdx.x); index < count;
         index += ew_threads) {
        if (ew_outranks(values[index], indices[index], best, best_index)) {
            best = values[index];
            best_index = indices[index];
        }
    }
    float selected_value = 0.0f;
    int selected_index = 0;
    ew_block_argmax(best, best_index, value_shared, index_shared,
                    &selected_value, &selected_index);
    if (threadIdx.x == 0) {
        out_index[0] = selected_index;
        out_value[0] = selected_value;
    }
}

// Ordered f32 code: monotone in the value, which is what lets a bisection over
// integers stand in for a bisection over floats.
__device__ __forceinline__ unsigned int ew_ordered(float value) {
    const unsigned int bits = __float_as_uint(value);
    if ((bits & 0x80000000u) != 0u) {
        return ~bits;
    } else {
        return bits | 0x80000000u;
    }
}

__device__ __forceinline__ float ew_unordered(unsigned int code) {
    if ((code & 0x80000000u) != 0u) {
        return __uint_as_float(code & 0x7fffffffu);
    } else {
        return __uint_as_float(~code);
    }
}

// splitmix32, the mixer xoshiro's authors recommend for turning a seed into a
// xoshiro state.
__device__ __forceinline__ unsigned int ew_splitmix32(unsigned int *state) {
    *state += 0x9e3779b9u;
    unsigned int value = *state;
    value ^= value >> 16;
    value *= 0x21f0aaadu;
    value ^= value >> 15;
    value *= 0x735a2d97u;
    return value ^ (value >> 15);
}

// One xoshiro128** output, advancing `state`.
__device__ __forceinline__ unsigned int ew_xoshiro128ss_next(
    unsigned int *state) {
    const unsigned int result = ew_rotate_left(state[1] * 5u, 7) * 9u;
    const unsigned int shifted = state[1] << 9;
    state[2] ^= state[0];
    state[3] ^= state[1];
    state[1] ^= state[2];
    state[0] ^= state[3];
    state[2] ^= shifted;
    state[3] = ew_rotate_left(state[3], 11);
    return result;
}

// One uniform in the open interval (0, 1) for `element` of `draw` under `seed`.
//
// A sequential xoshiro stream cannot serve a parallel Gumbel-max draw, so the
// stream is xoshiro128** seeded per (seed, draw, element) by splitmix32. The
// draw therefore stays a pure function of (seed, draw): the same seed replays
// the same token id, and different elements get independent variates.
__device__ __forceinline__ float ew_uniform(unsigned int seed,
                                            unsigned int draw,
                                            unsigned int element) {
    unsigned int source = seed ^ (draw * 0x9e3779b9u) ^ (element * 0x85ebca6bu);
    unsigned int state[4];
    for (int index = 0; index < 4; ++index) {
        state[index] = ew_splitmix32(&source);
    }
    const unsigned int raw = ew_xoshiro128ss_next(state);
    return (static_cast<float>(raw >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

// Repetition penalty of `torch`/`transformers`: positive logits are divided by
// `penalty`, the rest multiplied, once per distinct id in the history.
__device__ __forceinline__ void ew_apply_repetition(float *scaled,
                                                    const int *history,
                                                    int history_len, int vocab,
                                                    float penalty) {
    assert(penalty >= 1.0f);
    for (int j = static_cast<int>(threadIdx.x); j < history_len;
         j += static_cast<int>(blockDim.x)) {
        const int id = history[j];
        if (id >= 0 && id < vocab) {
            // Only the first occurrence applies the penalty, which is what the
            // reference's `logits[unique_ids]` gather does; a repeated id must
            // not compound the division.
            bool first = true;
            for (int k = 0; k < j; ++k) {
                if (history[k] == id) {
                    first = false;
                }
            }
            if (first) {
                const float value = scaled[id];
                if (value > 0.0f) {
                    scaled[id] = value / penalty;
                } else {
                    scaled[id] = value * penalty;
                }
            }
        }
    }
}

// Count of `values` at or above `threshold`, summed over the block.
__device__ __forceinline__ float ew_count_ge(const float *values, int count,
                                             float threshold,
                                             float *scratch) {
    float total = 0.0f;
    for (int index = static_cast<int>(threadIdx.x); index < count;
         index += static_cast<int>(blockDim.x)) {
        if (values[index] >= threshold) {
            total += 1.0f;
        }
    }
    return ew_block_sum(total, scratch);
}

// Probability mass of `values` at or above `threshold`, relative to `maximum`.
__device__ __forceinline__ float ew_mass_ge(const float *values, int count,
                                            float threshold, float maximum,
                                            float *scratch) {
    float total = 0.0f;
    for (int index = static_cast<int>(threadIdx.x); index < count;
         index += static_cast<int>(blockDim.x)) {
        const float value = values[index];
        if (value >= threshold) {
            total += expf(value - maximum);
        }
    }
    return ew_block_sum(total, scratch);
}

// Total probability mass of the softened scores, relative to the maximum: the
// denominator the nucleus predicate compares against.
__device__ __forceinline__ float ew_total_mass(const float *values, int count,
                                               float maximum,
                                               float *scratch) {
    float total = 0.0f;
    for (int index = static_cast<int>(threadIdx.x); index < count;
         index += static_cast<int>(blockDim.x)) {
        total += expf(values[index] - maximum);
    }
    return ew_block_sum(total, scratch);
}

// The two nucleus thresholds, as ordered codes.
struct ew_cutoffs {
    unsigned int count_code;
    unsigned int mass_code;
};

// Largest threshold code whose predicate holds, for the count and the mass
// predicate at once: 32 steps each, one pass over the vocabulary per step.
//
// Both predicates are monotone decreasing in the threshold, so the bisection is
// exact even though the value axis is dense: the answer is the largest
// representable threshold that still keeps `top_k` candidates / reaches
// `top_p`, and every value tied at that threshold is kept. The search range is
// the observed score range, whose low end always satisfies `count >= 1`, so
// neither predicate is ever evaluated on a NaN.
//
// `total` is the mass of the whole vocabulary: the nucleus condition is
// `mass >= top_p * total`, not `mass >= top_p`, because the masses here are
// unnormalised (`exp(score - maximum)` puts the maximum at 1, so the first
// candidate alone already reaches any `top_p` below 1).
__device__ __forceinline__ struct ew_cutoffs ew_find_cutoffs(
    const float *scaled, int vocab, float lowest, float maximum, int top_k,
    float top_p, float total, float *count_scratch, float *mass_scratch) {
    assert(vocab > 0);
    assert(top_k >= 1);
    assert(maximum >= lowest);

    const unsigned int lowest_code = ew_ordered(lowest);
    const unsigned int highest_code = ew_ordered(maximum);
    unsigned int low_count = lowest_code;
    unsigned int high_count = highest_code;
    unsigned int low_mass = lowest_code;
    unsigned int high_mass = highest_code;
    const float wanted = static_cast<float>(top_k);
    const float wanted_mass = top_p * total;
    for (int step = 0; step < ew_bisect_steps; ++step) {
        const unsigned int mid_count = static_cast<unsigned int>(
            (static_cast<uint64_t>(low_count) + high_count + 1u) / 2u);
        const unsigned int mid_mass = static_cast<unsigned int>(
            (static_cast<uint64_t>(low_mass) + high_mass + 1u) / 2u);
        const float count =
            ew_count_ge(scaled, vocab, ew_unordered(mid_count), count_scratch);
        const float mass = ew_mass_ge(scaled, vocab, ew_unordered(mid_mass),
                                      maximum, mass_scratch);
        if (low_count < high_count) {
            if (count >= wanted) {
                low_count = mid_count;
            } else {
                high_count = mid_count - 1u;
            }
        } else {
            assert(low_count == high_count);
        }
        if (low_mass < high_mass) {
            if (mass >= wanted_mass) {
                low_mass = mid_mass;
            } else {
                high_mass = mid_mass - 1u;
            }
        } else {
            assert(low_mass == high_mass);
        }
    }
    struct ew_cutoffs cutoffs;
    cutoffs.count_code = low_count;
    cutoffs.mass_code = low_mass;
    return cutoffs;
}

// Result of a draw: the token id and the retained probability mass.
struct ew_draw {
    int id;
    float mass;
};

// Gumbel-max over the retained set, plus the retained probability mass.
//
// One uniform per candidate, `argmax(score + gumbel)`: that samples the
// categorical distribution exactly and needs no cumulative array, so the draw
// is a single pass and no host buffer of the vocabulary is involved.
__device__ __forceinline__ struct ew_draw ew_gumbel_draw(
    const float *scaled, int vocab, float threshold, float maximum,
    unsigned int seed, unsigned int draw, float *value_shared,
    int *index_shared, float *scratch) {
    assert(vocab > 0);
    assert(threshold > -INFINITY);

    float mass = 0.0f;
    float best = -INFINITY;
    int best_index = -1;
    for (int index = static_cast<int>(threadIdx.x); index < vocab;
         index += static_cast<int>(blockDim.x)) {
        const float value = scaled[index];
        if (value >= threshold) {
            mass += expf(value - maximum);
            const float uniform =
                ew_uniform(seed, draw, static_cast<unsigned int>(index));
            const float key = value - logf(-logf(uniform));
            if (ew_outranks(key, index, best, best_index)) {
                best = key;
                best_index = index;
            }
        }
    }
    const float retained_mass = ew_block_sum(mass, scratch);
    float selected = 0.0f;
    int selected_index = -1;
    ew_block_argmax(best, best_index, value_shared, index_shared, &selected,
                    &selected_index);
    struct ew_draw result;
    result.id = selected_index;
    result.mass = retained_mass;
    return result;
}

// Temperature/top-k/top-p/min-p/repetition sampling of one token, on device.
//
// `scaled` is caller-provided scratch of `vocab` floats: the penalised,
// temperature-scaled scores are written once and every pass reads them, so no
// host buffer of the vocabulary is ever touched. `out_id` receives the token
// and `out_logprob` the natural log of its probability under the retained
// set.
//
// `temperature <= 0` is greedy: the winner is the lowest index among the tied
// maxima (the same rule `ew_argmax` follows) and the reported logprob is the
// argmax's log-softmax over the whole vocabulary, because a filtered set is
// meaningless once the distribution is a point mass.
extern "C" __global__ void __launch_bounds__(sampler_threads)
ew_sampler(const float *__restrict__ logits, const int *__restrict__ history,
           int history_len, int vocab, float penalty, float temperature,
           int top_k, float top_p, float min_p, unsigned int seed,
           unsigned int draw, float *__restrict__ scaled,
           int *__restrict__ out_id, float *__restrict__ out_logprob) {
    __shared__ float value_shared[sampler_threads];
    __shared__ int index_shared[sampler_threads];
    // One scratch slice per reduction: the block sums are inlined into this
    // kernel, and a shared slot used by two of them is a read/write hazard the
    // compiler is free to reorder across the inlined barriers.
    __shared__ float scratch[sampler_scratch_slots * ew_scratch];
    float *const mass_scratch = scratch + 0 * ew_scratch;
    float *const count_scratch = scratch + 1 * ew_scratch;
    float *const nucleus_scratch = scratch + 2 * ew_scratch;
    float *const draw_scratch = scratch + 3 * ew_scratch;
    assert(vocab > 0);
    assert(top_k >= 1);

    for (int index = static_cast<int>(threadIdx.x); index < vocab;
         index += sampler_threads) {
        scaled[index] = logits[index];
    }
    __syncthreads();
    if (penalty != 1.0f) {
        ew_apply_repetition(scaled, history, history_len, vocab, penalty);
    }
    __syncthreads();
    if (temperature > 0.0f) {
        for (int index = static_cast<int>(threadIdx.x); index < vocab;
             index += sampler_threads) {
            scaled[index] /= temperature;
        }
    }
    __syncthreads();

    float largest = -INFINITY;
    float smallest = INFINITY;
    for (int index = static_cast<int>(threadIdx.x); index < vocab;
         index += sampler_threads) {
        largest = fmaxf(largest, scaled[index]);
        smallest = fminf(smallest, scaled[index]);
    }
    float selected_value = 0.0f;
    int selected_index = 0;
    ew_block_argmax(largest, 0, value_shared, index_shared, &selected_value,
                    &selected_index);
    const float maximum = selected_value;
    ew_block_argmax(-smallest, 0, value_shared, index_shared, &selected_value,
                    &selected_index);
    const float minimum = -selected_value;
    assert(maximum >= minimum);
    assert(minimum > -INFINITY);

    const float total = ew_total_mass(scaled, vocab, maximum, mass_scratch);
    assert(total >= 1.0f);

    if (temperature <= 0.0f) {
        float greedy_value = -INFINITY;
        int greedy_index = -1;
        for (int index = static_cast<int>(threadIdx.x); index < vocab;
             index += sampler_threads) {
            if (ew_outranks(scaled[index], index, greedy_value, greedy_index)) {
                greedy_value = scaled[index];
                greedy_index = index;
            }
        }
        ew_block_argmax(greedy_value, greedy_index, value_shared, index_shared,
                        &selected_value, &selected_index);
        if (threadIdx.x == 0) {
            // The log probability of the argmax under the unfiltered
            // distribution: `(score - maximum) - log(total)` with the score at
            // the maximum, so it is `-log(total)`.
            out_id[0] = selected_index;
            out_logprob[0] = (scaled[selected_index] - maximum) - logf(total);
        }
        return;
    }

    // `top_p >= 1` filters nothing; without this guard the mass predicate is
    // satisfied by the maximum alone and the "nucleus" would collapse onto it.
    const int wanted_k = ew_min_int(top_k, vocab);
    const float wanted_p = (top_p >= 1.0f) ? 0.0f : top_p;
    const struct ew_cutoffs cutoffs =
        ew_find_cutoffs(scaled, vocab, minimum, maximum, wanted_k, wanted_p,
                        total, count_scratch, nucleus_scratch);
    unsigned int threshold_code = cutoffs.count_code;
    if (wanted_p > 0.0f) {
        threshold_code = ew_max_code(threshold_code, cutoffs.mass_code);
    }
    if (min_p > 0.0f) {
        const unsigned int min_code = ew_ordered(maximum + logf(min_p));
        threshold_code = ew_max_code(threshold_code, min_code);
    }
    const float threshold = ew_unordered(threshold_code);

    const struct ew_draw result =
        ew_gumbel_draw(scaled, vocab, threshold, maximum, seed, draw,
                       value_shared, index_shared, draw_scratch);
    if (threadIdx.x == 0) {
        // The retained set is the distribution the caller asked for, so the
        // log probability is its log-softmax: `(score - maximum) - log(mass)`.
        out_id[0] = result.id;
        out_logprob[0] = (scaled[result.id] - maximum) - logf(result.mass);
    }
}
