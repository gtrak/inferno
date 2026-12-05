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
extern "C" __global__ void __launch_bounds__(ew_threads)
ew_rmsnorm_grouped(const float *__restrict__ x,
                   const float *__restrict__ weight,
                   float *__restrict__ out, int rows, int columns, int group,
                   float eps) {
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
        const float value = x[start + i];
        sum_squares += value * value;
    }
    const float total = ew_block_sum(sum_squares, shared);
    const float mean = total / static_cast<float>(group);
    const float scale = 1.0f / sqrtf(mean + eps);
    for (int i = static_cast<int>(threadIdx.x); i < group; i += ew_threads) {
        const long index = start + i;
        out[index] = x[index] * scale * (1.0f + weight[weight_start + i]);
    }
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
// `count` below one tile falls back to the element-at-a-time form in the same
// order, which is what `up`'s 320-wide low rank uses.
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

// The decode split of `ew_hyper_mix_bf16`, one kernel per phase. The fused
// kernel is one block per token, so a single-token step streams the mix
// weights (two 6.55 MB matrices) through one SM; at the production shape that
// is 2.3 ms of the decode step. These four kernels run the phases over the
// same expressions and the same per-output dot order, so every output is
// bit-identical to the fused kernel; only the block that computes an output
// changes. `normed` is `[hyper]` f32, `lowrank_values` `[lowrank]` f32 and
// `mix_weight` `[hyper]` f32, caller-owned; `tokens` is one.
//
// The three dot phases read their weights through `ew_chain_dot_bf16`, so each
// warp holds eight weight elements per lane in flight instead of one pair and
// stages them in `ew_chain_tile_floats` floats of dynamic shared memory per
// warp.
//
// One block per stream: the fused block runs the four stream reductions one
// after another, and they are independent. A block still owns the same 256
// threads over the same strided indices and the same `ew_block_sum` tree for
// its stream, so its sum is the fused sum bit for bit.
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

extern "C" __global__ void __launch_bounds__(ew_threads)
ew_hyper_down_bf16(const float *__restrict__ normed,
                   const __nv_bfloat16 *__restrict__ mix_down,
                   float *__restrict__ lowrank_values, int hyper, int lowrank,
                   int streams) {
    extern __shared__ float shared[];
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    float *tile = shared + warp * ew_chain_tile_floats;
    const float divisor = static_cast<float>(streams);
    for (int output = static_cast<int>(blockIdx.x) * ew_warps + warp;
         output < lowrank; output += static_cast<int>(gridDim.x) * ew_warps) {
        float sum = ew_chain_dot_bf16(normed,
                                      mix_down + static_cast<long>(output) * hyper,
                                      tile, hyper);
        sum = ew_warp_sum(sum);
        if (lane == 0) {
            lowrank_values[output] =
                ew_activate(sum / divisor, activation_silu);
        }
    }
}

extern "C" __global__ void __launch_bounds__(ew_threads)
ew_hyper_up_bf16(const float *__restrict__ lowrank_values,
                 const __nv_bfloat16 *__restrict__ mix_up,
                 const float *__restrict__ normed,
                 const __nv_bfloat16 *__restrict__ inject_weight,
                 float *__restrict__ mixed, float *__restrict__ injection,
                 int hyper, int lowrank, int hidden, int streams) {
    extern __shared__ float shared[];
    assert(hidden > 0);
    assert(streams > 0);
    assert(streams <= ew_warps);
    assert(ew_warps % streams == 0);

    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    // This kernel's rows are 320 wide, so its own dots take the staged form's
    // tail path and need no tile; only the injection stages, one warp on one
    // block. `up` therefore asks for one tile where `down` asks for eight, and
    // the eight tiles `down` needs would cost it two thirds of its occupancy.
    float *mix_row = shared;
    float *inject_tile = shared + ew_warps;
    const int per_block = ew_warps / streams;
    const int block = static_cast<int>(blockIdx.x);
    const float divisor = static_cast<float>(streams);

    // The injection rides in the first blocks, one stream per block. Its two
    // operands — the normalised stream and one row of the inject weight — are
    // readable as soon as `up` runs, so the fourth launch bought a launch and
    // nothing else; one stream per block was already one warp of real work.
    // First, not last: a one-warp chain of ten staged steps is pure latency, and
    // behind 1280 blocks it would be the launch's tail rather than its body.
    const int inject_blocks = inject_weight != nullptr ? streams : 0;
    if (block < inject_blocks) {
        assert(injection != nullptr);
        if (warp == 0) {
            float sum = ew_chain_dot_bf16(
                normed, inject_weight + static_cast<long>(block) * hyper,
                inject_tile, hyper);
            sum = ew_warp_sum(sum);
            if (lane == 0) {
                injection[block] = 2.0f * ew_sigmoid(sum / divisor);
            }
        }
        return;
    }

    // One warp per output row, and a block covers `per_block` columns of
    // `hidden` across every stream — which is what lets it compute the mixed
    // mean without a second launch.
    const int row_block = block - inject_blocks;
    const int local = warp / streams;
    const int c = warp % streams;
    const int column = row_block * per_block + local;
    if (column < hidden) {
        const float sum = ew_chain_dot_bf16(
            lowrank_values,
            mix_up + static_cast<long>(c) * hidden * lowrank +
                static_cast<long>(column) * lowrank,
            inject_tile, lowrank);
        const float reduced = ew_warp_sum(sum);
        if (lane == 0) {
            mix_row[warp] = ew_sigmoid(reduced);
        }
    } else {
        if (lane == 0) {
            mix_row[warp] = 0.0f;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < per_block) {
        const int target = row_block * per_block + lane;
        if (target < hidden) {
            float total = 0.0f;
            for (int s = 0; s < streams; ++s) {
                const long index = static_cast<long>(s) * hidden + target;
                total += mix_row[lane * streams + s] * normed[index];
            }
            mixed[target] = total / divisor;
        }
    }
}

// The mixed mean used to be a fourth launch — the sigmoid mix weights `up`
// produces on `hyper` output rows, reduced four streams at a time on the
// `hidden` columns they share. `ew_hyper_up_bf16` now owns both halves: its
// blocks are laid out by column across streams, so the four sigmoid weights one
// `mixed` column needs are in one block's shared memory. The injection's
// per-stream dot moved there for the same reason. Nothing else changed hands,
// and the two expressions are the fused kernel's own, so the results are
// bit-identical.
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
