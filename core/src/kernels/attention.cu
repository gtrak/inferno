// Indexed (QSA) attention: tensor-core sparse prefill attention, single-token
// decode, the indexer's streaming block selection, and the partial mRoPE tables
// that feed them.
//
// Reference: tools/ref-trace/reference/modeling_qwen4_exp.py lines 643-916
// (`apply_rotary_pos_emb`, `Qwen4ExpTextQSAIndexer`, `Qwen4ExpTextAttention`).
// The fp32 CPU oracle this file is checked against is core/src/ref/attention.zig.
//
// Buffer contracts. Every shape is a launch argument; the constants below are
// the bounds the kernels check before touching memory.
//
//   gathered_k  bf16 [count, kv_heads, head_dim]  selected keys, dense
//   gathered_v  bf16 [count, kv_heads, head_dim]  their values, dense
//   gather_index int32 [count]  absolute token position of each gathered row
//   positions    int32 [rows]   absolute position of each query
//   selection_mask uint32 [rows, ceil(count / 32)]  per-row QSA bitmap, optional
//   index keys  bf16 [arena_length, index_dim]  raw (un-normalised) token keys
//   pooled      bf16 [blocks, index_dim]         one pooled key per complete block
//   scores      f32  [rows, 32768]               one streaming group's scores
//   partial     u64  [rows, block_topk]          running packed top-k
//   selected    int32 [rows, slots], -1 padded, slots = budget + ratio - 1
//
// Prefill runs on the tensor cores (`attn_prefill_mma`): m16n8k16 bf16 QK^T and
// fp16 PV over a 16-query-row m-tile, with four warps splitting the 64-key tile
// and the output dims. The warp-scalar `attn_prefill` remains the fallback for
// head dims the tiling cannot take and for one-row launches, which would pad
// fifteen rows of tensor-core work. Both honour the per-row selection bitmap,
// which is what makes a shared union gather exactly QSA at rows > 1.
//
// Attention never sees the master KV cache. The design keeps a hot window in
// VRAM and a DRAM tail that is gathered on demand (`.agents/design/
// full-context-single-stream.md` section 7), so the kernels take an explicit
// dense working set of at most `budget` rows and do plain dense attention over
// it. `gather_index` is read for one purpose only: the causal check. A row
// whose position is past the query's own is skipped and counted, so a
// corrupted gather cannot read the future.
//
// The optional `violations` counter is a tripwire for a corrupted selection:
// it tallies every gathered row that is past the launch's causal horizon, once
// each, by the first head of the row, so its value does not depend on the head
// count. Prefill's horizon is the position of its *last* query row, because a
// prefill chunk may share one union working set across its rows: rows are
// masked per query, so only an index past the chunk itself is corrupt. A
// legitimate launch therefore always reports zero, and the host asserts it.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {

/// Lanes per warp; every reduction below is warp-wide.
constexpr int warp_size = 32;

/// One `__nv_bfloat162` per lane per pass.
constexpr int pair_width = 2;

/// Head dims covered by one warp pass.
constexpr int dims_per_warp_pass = warp_size * pair_width;

/// Passes unrolled per head; head_dim <= 512 keeps the accumulators in
/// registers (the loops below are constant-bound so they never spill).
constexpr int lane_passes_max = 8;

/// bf16 dims one lane of a decode warp holds per pass, and the dims that makes
/// one pass: one 16-byte load per lane covers 256 dims of a key row.
constexpr int decode_dims_per_lane = 8;
constexpr int decode_dims_per_pass = warp_size * decode_dims_per_lane;

/// Passes the decode kernel unrolls; the widest head it takes is
/// `lane_passes_max * dims_per_warp_pass` = 512.
constexpr int decode_passes_max =
    lane_passes_max * dims_per_warp_pass / decode_dims_per_pass;

static_assert(decode_passes_max * decode_dims_per_pass ==
    lane_passes_max * dims_per_warp_pass, "decode passes must cover 512 dims");

/// `budget + compress_ratio - 1` for the real model: 2048 + 4 - 1.
constexpr int selected_slots_max = 2064;

/// Query heads one prefill block attends to (one warp each).
constexpr int prefill_warps = 4;

/// Warps one fold block spreads the decode row's **scores** over, and the
/// warps that fold them back: `row_fold_warps` warps score residue classes of
/// the selection (`row_fold_warps * 32` lanes a key, one key a warp), then
/// warps `0 .. decode_row_passes - 1` fold the score list in slot order, one
/// warp a `lane_dim` pass, exactly as `attend_head_decode_row`'s single warp
/// folds it. The fold is the arithmetic and keeps the streaming kernel's slot
/// order, online max/rescale sequence and per-lane dims; what the fan-out
/// removes is the *score* round trip - `warp_sum` over a key's 256 dims - from
/// the fold's serial chain, which at 2,049 keys is what one warp cannot hide
/// (`attn_prefill_row`, 809 us a launch).
constexpr int row_fold_warps = 32;

/// Warps one decode block spreads the selection over.
constexpr int decode_warps = 32;

/// Radix-select histogram bins and passes: 8 passes of 8 bits over a u64 key,
/// of which the first four are the score and the last four the block index.
constexpr int radix_bins = 256;
constexpr int radix_digits = 8;
constexpr int score_digits = 4;

/// Largest block count `indexer_select` can keep; `block_topk` is 512.
constexpr int select_topk_max = 512;

/// Keys one streaming merge keeps in shared memory: the running partial top-k
/// plus one group's top-k.
constexpr int merge_keys_max = 2 * select_topk_max;

/// Bits of the packed key the compact selection resolves at a time, the bins one
/// digit spans, and the shift of the first digit.
///
/// 11 bits is not a tuning knob: the boundary group - the keys sharing the digit
/// the `take`-th largest falls in - has to fit the candidate buffer below, and on
/// the recorded 262k score rows that count is 470 on average and 983 at worst at
/// 11 bits against 1,412 / 1,647 at 10 (`.agents/tasks/indexer-topk.md`).
constexpr int compact_digit_bits = 11;
constexpr int compact_digit_bins = 1 << compact_digit_bits;
constexpr int compact_digit_top = 64 - compact_digit_bits;  // 53

/// Keys the boundary group may hold: one shared candidate buffer's worth, and
/// the point past which a row hands itself to the eight-digit radix.
constexpr int compact_capacity = 1024;

/// Threads the compact selection runs with. 512 puts two blocks a SM at 28 KB of
/// shared memory, i.e. the same 32 warps the shipped radix gets, while leaving
/// the survivor sort to one warp's register network.
constexpr int compact_threads = 512;

/// Blocks one CTA scores: the per-block work is 128 multiply-adds, so a CTA per
/// block leaves the GPU scheduling 65 536 near-empty CTAs at the context limit.
constexpr int scores_per_cta = 16;

// ---------------------------------------------------------------------------
// Prefill attention MMA tiling.
// ---------------------------------------------------------------------------

/// Query rows one prefill CTA attends to, and the bf16 MMA's m extent.
constexpr int mma_rows = 16;

/// Warps per prefill CTA: one 16-row m-tile shared by all of them, which split
/// the key tile for QK^T and the output dims for PV.
///
/// Four warps leave the CTA at 5.33 warps a SM at the engine's 48-block launch,
/// which `ncu` measures as 71 % `long_scoreboard`: the block is short of warps,
/// not of bandwidth (DRAM 2.2 %) or of tensor pipe (7.96 %). Eight warps double
/// the warps a resident block contributes without touching shared memory
/// (46,912 B) or the register budget a two-block SM allows
/// (128 regs x 256 threads x 2 = 65,536), so rule 37's two-block threshold is
/// unchanged. Every accumulation keeps its element and its k-order: warp `w`
/// owns eight keys of the tile instead of sixteen (one n-tile instead of two)
/// and 32 output dims instead of 64, and the softmax keeps its eight
/// lanes a row, whose reduction tree is what the row sums depend on.
#ifndef ATTN_MMA_WARPS
#define ATTN_MMA_WARPS 8
#endif
constexpr int mma_warps = ATTN_MMA_WARPS;
constexpr int mma_threads = mma_warps * warp_size;

/// Keys one CTA iteration covers, and the keys one warp scores in it.
constexpr int mma_keys_per_tile = 64;
constexpr int mma_keys_per_warp = mma_keys_per_tile / mma_warps;  // 16 or 8
/// 8-key n-tiles one warp's slice of the key tile is. Each is one `mma.m16n8k16`.
constexpr int mma_key_tiles_per_warp = mma_keys_per_warp / 8;  // 2 or 1

/// bf16 MMA contraction depth, and the key steps one PV tile takes.
constexpr int mma_k = 16;
constexpr int mma_key_steps_pv = mma_keys_per_tile / mma_k;  // 4

/// The widest head the kernel takes, the output dims one warp accumulates, and
/// the 8-dim tiles they are made of.
constexpr int mma_head_dim_max = 256;
constexpr int mma_dims_per_warp = mma_head_dim_max / mma_warps;  // 64 or 32
constexpr int mma_dim_tiles = mma_dims_per_warp / 8;  // 8 or 4

/// Shared row strides, padded so the 16 B tile reads spread over the banks.
constexpr int mma_p_row_elements = mma_keys_per_tile + 8;   // 72
constexpr int mma_v_row_elements = mma_head_dim_max + 8;    // 264

/// Query rows one prefill CTA's softmax loop assigns to one thread group, and
/// the threads that phase uses: 16 rows x 8 threads is 128, so at eight warps
/// the second half of the CTA idles through it rather than re-splitting the
/// row, which would change the reduction tree the row sums are summed in.
constexpr int mma_softmax_threads = 8;
constexpr int mma_softmax_keys = mma_keys_per_tile / mma_softmax_threads;
constexpr int mma_softmax_threads_used = mma_rows * mma_softmax_threads;

/// Added to every radix key so that padding (0) sorts below every real key.
constexpr unsigned long long key_offset = 1;

/// Values below this are never read; a fade guard, not a numerical bound.
constexpr float negative_infinity = -__builtin_huge_valf();

/// Rounds a float pair into the packed bf16 storage layout.
__device__ __forceinline__ void store_bf16_pair(
    __nv_bfloat16* base,
    int dim,
    float2 value) {
    *reinterpret_cast<__nv_bfloat162*>(base + dim) =
        __floats2bfloat162_rn(value.x, value.y);
}

/// Reads two adjacent bf16 values as floats.
__device__ __forceinline__ float2 load_bf16_pair(
    const __nv_bfloat16* base,
    int dim) {
    return __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162*>(base + dim));
}

// ---------------------------------------------------------------------------
// The KV cache's element type.
//
// bf16 shipped; **fp16 under `INFERNO_KV_FP16`** (`.agents/tasks/` KV dtype
// arm). Both are 2 B an element, so the cache, the gathers and every buffer
// size are unchanged - the arm moves the rounding, from 7 mantissa bits and an
// fp32 range to 10 bits and +-65,504. The query stays bf16 and the output stays
// bf16: every kernel below that reads the cache or a gather of it is compiled
// at both, and the two arms differ nowhere else.
// ---------------------------------------------------------------------------

template <bool kFp16>
struct KvElement {
    using type = __nv_bfloat16;
};
template <>
struct KvElement<true> {
    using type = __half;
};
template <bool kFp16>
using kv_element = typename KvElement<kFp16>::type;

/// Two adjacent KV elements as floats.
template <bool kFp16>
__device__ __forceinline__ float2 load_kv_pair(
    const kv_element<kFp16>* base,
    int dim) {
    if constexpr (kFp16) {
        return __half22float2(
            *reinterpret_cast<const __half2*>(base + dim));
    } else {
        return __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(base + dim));
    }
}

/// Reads up to eight adjacent bf16 values as floats into `dims`, one 16-byte
/// load when `vector_ok` and the eight dims fit, the rest zero-filled.
///
/// `vector_ok` is the caller's `head_dim % decode_dims_per_lane == 0`, which is
/// what makes a 16-byte load at `base + dim` naturally aligned for every row
/// and lane. Past the last full octet both sides of the dot are zero, so a
/// padded lane contributes exactly nothing and never reads out of bounds.
__device__ __forceinline__ void load_bf16_octet(
    const __nv_bfloat16* base,
    int dim,
    int width,
    bool vector_ok,
    float* dims) {
    if (vector_ok && dim + decode_dims_per_lane <= width) {
        const uint4 packed = *reinterpret_cast<const uint4*>(base + dim);
        const __nv_bfloat162 low =
            *reinterpret_cast<const __nv_bfloat162*>(&packed.x);
        const __nv_bfloat162 next =
            *reinterpret_cast<const __nv_bfloat162*>(&packed.y);
        const __nv_bfloat162 third =
            *reinterpret_cast<const __nv_bfloat162*>(&packed.z);
        const __nv_bfloat162 high =
            *reinterpret_cast<const __nv_bfloat162*>(&packed.w);
        const float2 a = __bfloat1622float2(low);
        const float2 b = __bfloat1622float2(next);
        const float2 c = __bfloat1622float2(third);
        const float2 d = __bfloat1622float2(high);
        dims[0] = a.x;
        dims[1] = a.y;
        dims[2] = b.x;
        dims[3] = b.y;
        dims[4] = c.x;
        dims[5] = c.y;
        dims[6] = d.x;
        dims[7] = d.y;
    } else {
#pragma unroll
        for (int index = 0; index < decode_dims_per_lane; ++index) {
            const int at = dim + index;
            dims[index] = at < width ? __bfloat162float(base[at]) : 0.0f;
        }
    }
}

/// Reads up to eight adjacent KV elements as floats into `dims`, one 16-byte
/// load when `vector_ok` and the eight dims fit, the rest zero-filled: the
/// decode kernel's octet load, at the cache's dtype.
template <bool kFp16>
__device__ __forceinline__ void load_kv_octet(
    const kv_element<kFp16>* base,
    int dim,
    int width,
    bool vector_ok,
    float* dims) {
    if (vector_ok && dim + decode_dims_per_lane <= width) {
        const uint4 packed = *reinterpret_cast<const uint4*>(base + dim);
        const unsigned int words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
        for (int word = 0; word < 4; ++word) {
            if constexpr (kFp16) {
                const float2 pair = __half22float2(
                    *reinterpret_cast<const __half2*>(&words[word]));
                dims[2 * word] = pair.x;
                dims[2 * word + 1] = pair.y;
            } else {
                const float2 pair = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&words[word]));
                dims[2 * word] = pair.x;
                dims[2 * word + 1] = pair.y;
            }
        }
    } else {
#pragma unroll
        for (int index = 0; index < decode_dims_per_lane; ++index) {
            const int at = dim + index;
            if (at < width) {
                if constexpr (kFp16) {
                    dims[index] = __half2float(base[at]);
                } else {
                    dims[index] = __bfloat162float(base[at]);
                }
            } else {
                dims[index] = 0.0f;
            }
        }
    }
}

/// Shared-memory address of `pointer`, the form `ldmatrix` takes.
__device__ __forceinline__ unsigned int shared_address(const void* pointer) {
    return static_cast<unsigned int>(__cvta_generic_to_shared(pointer));
}

/// Copies 16 B from global memory to shared memory without passing the value
/// through a register, so the copy is in flight while the tensor pipe works.
/// `cp.async.cg` is the 16-byte form; the destination must be a shared-space
/// address, which is what `shared_address` returns.
__device__ __forceinline__ void copy_async_16(
    void* destination,
    const void* source) {
    const unsigned int address = shared_address(destination);
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(address),
        "l"(source));
}

/// Closes the current group of async copies. A group with no copies in it is
/// legal and is how the tail keeps the group count uniform.
__device__ __forceinline__ void copy_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

/// The predicated 16-byte copy: `live` false moves nothing and writes nothing.
/// `cp.async.cg` takes a source aligned to 16 B, which is why the staged
/// projection is only dispatched for a contraction a whole number of octets
/// long: every weight row then starts 16-byte aligned.
__device__ __forceinline__ void copy_async_16_pred(
    void* destination,
    const void* source,
    bool live) {
    const unsigned int address = shared_address(destination);
    const int bytes = live ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(address),
        "l"(source), "r"(bytes));
}

/// Waits until at most `Pending` groups of async copies are outstanding.
template <int Pending>
__device__ __forceinline__ void copy_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(Pending));
}

/// Loads four 8x8 bf16 tiles in MMA A-fragment order.
__device__ __forceinline__ void ldmatrix_x4(
    unsigned int* registers,
    const void* address) {
    const unsigned int shared = shared_address(address);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
        "{%0, %1, %2, %3}, [%4];\n"
        : "=r"(registers[0]), "=r"(registers[1]),
          "=r"(registers[2]), "=r"(registers[3])
        : "r"(shared));
}

/// Loads two 8x8 bf16 tiles transposed, in m16n8k16 B-fragment order.
__device__ __forceinline__ void ldmatrix_x2_trans(
    unsigned int* registers,
    const void* address) {
    const unsigned int shared = shared_address(address);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 "
        "{%0, %1}, [%2];\n"
        : "=r"(registers[0]), "=r"(registers[1])
        : "r"(shared));
}

/// m16n8k16 bf16 x bf16 -> f32, folded into the accumulator.
__device__ __forceinline__ void mma_bf16(
    float* accumulator,
    const unsigned int* a,
    const unsigned int* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(accumulator[0]), "+f"(accumulator[1]),
          "+f"(accumulator[2]), "+f"(accumulator[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
}

/// m16n8k16 fp16 x fp16 -> f32, folded into the accumulator. The PV product
/// uses this: the softmax weights live in [0, 1], where fp16 keeps ten mantissa
/// bits against bf16's eight, and the gathered V is a bf16 value that fp16
/// represents exactly for every normal magnitude. That keeps the tensor-core
/// numerator within the bf16-output tolerance of the f32 reference.
__device__ __forceinline__ void mma_f16(
    float* accumulator,
    const unsigned int* a,
    const unsigned int* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(accumulator[0]), "+f"(accumulator[1]),
          "+f"(accumulator[2]), "+f"(accumulator[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
}

/// One packed bf16 pair as a packed fp16 pair, round to nearest.
///
/// bf16's seven mantissa bits are a subset of fp16's ten, so this is exact for
/// every normal value inside fp16's +-65,504 range: what it changes is the
/// exponent it can hold, not the significand.
__device__ __forceinline__ unsigned int bf16_pair_as_half_pair(
    unsigned int packed) {
    const __nv_bfloat162 pair =
        *reinterpret_cast<const __nv_bfloat162*>(&packed);
    const __half2 converted =
        __floats2half2_rn(__low2float(pair), __high2float(pair));
    return *reinterpret_cast<const unsigned int*>(&converted);
}

/// `Q K^T` on the tensor pipe: `a` is a bf16 fragment and `b` is the staged key
/// fragment in the cache's dtype.
///
/// Under the fp16 arm the B operand is fp16, so the instruction is the fp16
/// form and the bf16 A fragment is converted first - `bf16_pair_as_half_pair`
/// is exact for a normal in-range value, so the Q operand is the number the
/// bf16 arm uses and the arm's difference is the keys' rounding alone.
template <bool kFp16>
__device__ __forceinline__ void mma_score(
    float* accumulator,
    const unsigned int* a,
    const unsigned int* b) {
    if constexpr (kFp16) {
        const unsigned int converted[4] = {
            bf16_pair_as_half_pair(a[0]),
            bf16_pair_as_half_pair(a[1]),
            bf16_pair_as_half_pair(a[2]),
            bf16_pair_as_half_pair(a[3]),
        };
        mma_f16(accumulator, converted, b);
    } else {
        mma_bf16(accumulator, a, b);
    }
}

/// The dims one lane owns in warp pass `pass`.
__device__ __forceinline__ int lane_dim(int pass, int lane) {
    return pass * dims_per_warp_pass + lane * pair_width;
}

/// Sum across the warp; every lane returns the total.
__device__ __forceinline__ float warp_sum(float value) {
    float total = value;
#pragma unroll
    for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
        total += __shfl_down_sync(0xffffffffu, total, offset);
    }
    total = __shfl_sync(0xffffffffu, total, 0);
    return total;
}

/// Largest value across the warp; every lane returns the maximum.
__device__ __forceinline__ float warp_max(float value) {
    float largest = value;
#pragma unroll
    for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
        largest = fmaxf(largest, __shfl_down_sync(0xffffffffu, largest, offset));
    }
    largest = __shfl_sync(0xffffffffu, largest, 0);
    return largest;
}

/// Sum across the warp, authoritative on lane 0 only.
///
/// The decode kernel's score is consumed by lane 0 alone, so the broadcast the
/// general `warp_sum` needs is one shuffle per key saved here.
__device__ __forceinline__ float warp_sum_to_lane0(float value) {
    float total = value;
#pragma unroll
    for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
        total += __shfl_down_sync(0xffffffffu, total, offset);
    }
    return total;
}

/// Largest value across the warp, then across the warps of one block.
__device__ __forceinline__ float block_max(float value, float* scratch) {
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float per_warp = warp_max(value);
    if (lane == 0) {
        scratch[warp] = per_warp;
    }
    __syncthreads();
    const int warps = (blockDim.x + warp_size - 1) / warp_size;
    float largest = negative_infinity;
    for (int index = 0; index < warps; ++index) {
        largest = fmaxf(largest, scratch[index]);
    }
    return largest;
}

/// Sum across the warp, then across the warps of one block.
__device__ __forceinline__ float block_sum(float value, float* scratch) {
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float per_warp = warp_sum(value);
    if (lane == 0) {
        scratch[warp] = per_warp;
    }
    __syncthreads();
    const int warps = (blockDim.x + warp_size - 1) / warp_size;
    float total = 0.0f;
    for (int index = 0; index < warps; ++index) {
        total += scratch[index];
    }
    return total;
}

/// `x * rsqrt(mean(x^2) + eps) * (1 + weight)`, in fp32, as the reference does.
__device__ __forceinline__ float rmsnorm_scale(
    const float* row,
    int width,
    float eps,
    float* scratch) {
    float squares = 0.0f;
    for (int index = threadIdx.x; index < width; index += blockDim.x) {
        squares += row[index] * row[index];
    }
    const float total = block_sum(squares, scratch);
    const float mean = total / static_cast<float>(width);
    return rsqrtf(mean + eps);
}

/// Which of the three position grids drives frequency `index`.
///
/// The height lanes are overwritten first and the width lanes last, so width
/// wins any overlap; this mirrors `rope.mrope_grid` in the fp32 reference.
__device__ __forceinline__ int mrope_grid(int index, const int* section) {
    int grid = 0;
    if (index % 3 == 1 && index < section[1] * 3) {
        grid = 1;
    }
    if (index % 3 == 2 && index < section[2] * 3) {
        grid = 2;
    }
    return grid;
}

/// `1 / theta^(2i/rotary_dim)`, the frequency of lane `index`.
__device__ __forceinline__ float inv_frequency(
    int index,
    int rotary_dim,
    float theta) {
    const float exponent =
        2.0f * static_cast<float>(index) / static_cast<float>(rotary_dim);
    return 1.0f / powf(theta, exponent);
}

/// `low * cos - high * sin`, rounded at each step.
///
/// The explicit round-to-nearest multiplies stop `nvcc` contracting the pair
/// into an FMA, which would round differently from the fp32 reference and land
/// a different bf16 value on the rounding boundary.
__device__ __forceinline__ float rotate_low(float low, float high, float cos, float sin) {
    return __fsub_rn(__fmul_rn(low, cos), __fmul_rn(high, sin));
}

/// `high * cos + low * sin`, rounded at each step.
__device__ __forceinline__ float rotate_high(float low, float high, float cos, float sin) {
    return __fadd_rn(__fmul_rn(high, cos), __fmul_rn(low, sin));
}

/// One dim of a pooled block key after the mean, the cast back and the norm.
///
/// The mean is taken in fp32 and cast back to the cache dtype before the norm,
/// exactly as `key_groups.float().mean(dim=1).to(raw_keys.dtype)` does.
__device__ __forceinline__ float pooled_normed(
    const __nv_bfloat16* first,
    const float* k_layernorm,
    float scale,
    int dim,
    int index_dim,
    int ratio) {
    float total = 0.0f;
    for (int row = 0; row < ratio; ++row) {
        total += __bfloat162float(first[static_cast<long long>(row) * index_dim + dim]);
    }
    const float mean =
        __bfloat162float(__float2bfloat16(total / static_cast<float>(ratio)));
    return mean * scale * (1.0f + k_layernorm[dim]);
}

}  // namespace

/// Builds the `[positions, rotary_dim]` cos/sin tables (kernel 2 of the spec).
///
/// `positions` holds the three position grids; the text path passes the same
/// grid three times, which makes the recomposition a no-op.
extern "C" __global__ void rope_table_build(
    float* cos_table,
    float* sin_table,
    const int* temporal,
    const int* height,
    const int* width,
    const int* section,
    int positions,
    int rotary_dim,
    float theta) {
    const int row = blockIdx.x;
    const int half = rotary_dim / 2;
    if (row >= positions) {
        return;
    }
    for (int index = threadIdx.x; index < half; index += blockDim.x) {
        int grid = mrope_grid(index, section);
        int position = temporal[row];
        if (grid == 1) {
            position = height[row];
        } else if (grid == 2) {
            position = width[row];
        }
        const float angle =
            static_cast<float>(position) * inv_frequency(index, rotary_dim, theta);
        const float cosine = cosf(angle);
        const float sine = sinf(angle);
        cos_table[row * rotary_dim + index] = cosine;
        cos_table[row * rotary_dim + index + half] = cosine;
        sin_table[row * rotary_dim + index] = sine;
        sin_table[row * rotary_dim + index + half] = sine;
    }
}

/// Rotates the first `rotary_dim` dims of every head in place, at the KV
/// cache's dtype: the rotation runs in fp32 and the result is rounded once into
/// the buffer, which is the cache's own rounding under either arm.
///
/// One thread per rotated pair: `rows * heads * rotary_dim / 2` threads. `index`
/// is the pair's flat index in `values`'s own `[rows][heads][half]` space, so a
/// launch that rotates two buffers (the decode step's query and key) calls this
/// once for each without changing a word.
template <bool kFp16>
__device__ __forceinline__ void rope_apply_rotary_pair_at(
    kv_element<kFp16>* values,
    const float* cos_table,
    const float* sin_table,
    const int* positions,
    int rows,
    int heads,
    int head_dim,
    int rotary_dim,
    long long index) {
    const int half = rotary_dim / 2;
    const int slot = static_cast<int>(index % half);
    const long long above = index / half;
    const int head = static_cast<int>(above % heads);
    const int row = static_cast<int>(above / heads);
    const int position = positions[row];
    const float* cos = cos_table + static_cast<long long>(position) * rotary_dim;
    const float* sin = sin_table + static_cast<long long>(position) * rotary_dim;
    kv_element<kFp16>* head_values =
        values + (static_cast<long long>(row) * heads + head) * head_dim;
    float low = 0.0f;
    float high = 0.0f;
    if constexpr (kFp16) {
        low = __half2float(head_values[slot]);
        high = __half2float(head_values[slot + half]);
    } else {
        low = __bfloat162float(head_values[slot]);
        high = __bfloat162float(head_values[slot + half]);
    }
    const float rotated_low = rotate_low(low, high, cos[slot], sin[slot]);
    const float rotated_high =
        rotate_high(low, high, cos[slot + half], sin[slot + half]);
    if constexpr (kFp16) {
        head_values[slot] = __float2half_rn(rotated_low);
        head_values[slot + half] = __float2half_rn(rotated_high);
    } else {
        head_values[slot] = __float2bfloat16(rotated_low);
        head_values[slot + half] = __float2bfloat16(rotated_high);
    }
}

extern "C" __global__ void rope_apply_rotary(
    __nv_bfloat16* values,
    const float* cos_table,
    const float* sin_table,
    const int* positions,
    int rows,
    int heads,
    int head_dim,
    int rotary_dim) {
    const int half = rotary_dim / 2;
    const long long total =
        static_cast<long long>(rows) * heads * static_cast<long long>(half);
    const long long index =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) {
        return;
    }
    rope_apply_rotary_pair_at<false>(
        values, cos_table, sin_table, positions, rows, heads, head_dim,
        rotary_dim, index);
}

extern "C" __global__ void rope_apply_rotary_f16(
    __half* values,
    const float* cos_table,
    const float* sin_table,
    const int* positions,
    int rows,
    int heads,
    int head_dim,
    int rotary_dim) {
    const int half = rotary_dim / 2;
    const long long total =
        static_cast<long long>(rows) * heads * static_cast<long long>(half);
    const long long index =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) {
        return;
    }
    rope_apply_rotary_pair_at<true>(
        values, cos_table, sin_table, positions, rows, heads, head_dim,
        rotary_dim, index);
}

// Both bf16 rotations of a decode step in one launch: the query's `heads` and
// the key's, over the same positions and tables. The launch is
// `rope_apply_rotary`'s per-element body, called with each buffer's own flat
// index, so a word here is the word two launches wrote. Only the bf16 arm: the
// fp16 KV cache rounds the key to ten mantissa bits through
// `rope_apply_rotary_f16`, which keeps its own launch.
extern "C" __global__ void rope_apply_rotary_pair(
    __nv_bfloat16* first_values,
    int first_heads,
    __nv_bfloat16* second_values,
    int second_heads,
    const float* cos_table,
    const float* sin_table,
    const int* positions,
    int rows,
    int head_dim,
    int rotary_dim) {
    const int half = rotary_dim / 2;
    const long long per_head =
        static_cast<long long>(rows) * static_cast<long long>(half);
    const long long first_total = per_head * static_cast<long long>(first_heads);
    const long long total =
        first_total + per_head * static_cast<long long>(second_heads);
    const long long index =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) {
        return;
    }
    if (index < first_total) {
        rope_apply_rotary_pair_at<false>(
            first_values, cos_table, sin_table, positions, rows, first_heads,
            head_dim, rotary_dim, index);
        return;
    }
    rope_apply_rotary_pair_at<false>(
        second_values, cos_table, sin_table, positions, rows, second_heads,
        head_dim, rotary_dim, index - first_total);
}

/// `out = hidden @ weight^T`, bf16 operands with fp32 accumulation.
///
/// `weight` is `[out_features, in_features]`. One block per (row, 128 output
/// columns): the decode shape, where `rows` is one and a row tile would only be
/// predicated off. `indexer_project_tiled` is the same product with the token
/// dimension tiled inside the thread, and `attention.zig` dispatches on
/// whether `rows` fills that tile; the two are bit-identical.
///
/// **The decode step's dependent-load chain.** At `rows == 1` the grid is one
/// row of `ceil(640 / 128) = 5` blocks, 640 threads, and each thread walked the
/// 2,560 contraction with one 4-byte load pair per trip: 94 us per indexed layer
/// (3.3 MB at 35 GB/s). The projection weight is evicted from L2 every step by
/// the layer's own 118 MB of other reads, so those loads are DRAM-latency
/// bound and 640 threads cannot hide 1,280 serial trips of it. Four hoisted
/// octets per trip (eight 16-byte loads in flight per thread) shorten nothing
/// about the arithmetic: every term is still `total += a.x * b.x + a.y * b.y`
/// over ascending pairs, so a word is the pair loop's word for the same row
/// (`the wide decode indexer project is bit-identical to the pair form`).
constexpr int index_octet_elems = 8;

/// `total` plus one `uint4` octet's four pair terms, in ascending order.
///
/// The unpacking is `load_bf16_pair`'s own conversion on the same bits, and the
/// accumulation is the pair loop's expression one pair at a time, so a caller
/// that walks octets in order leaves the same words a pair-by-pair walk would.
__device__ __forceinline__ float index_dot_octet(
    const uint4 packed_hidden,
    const uint4 packed_weight,
    float total) {
    const __nv_bfloat162* hidden_pairs =
        reinterpret_cast<const __nv_bfloat162*>(&packed_hidden);
    const __nv_bfloat162* weight_pairs =
        reinterpret_cast<const __nv_bfloat162*>(&packed_weight);
    float sum = total;
    #pragma unroll
    for (int pair = 0; pair < index_octet_elems / 2; ++pair) {
        const float2 a = __bfloat1622float2(hidden_pairs[pair]);
        const float2 b = __bfloat1622float2(weight_pairs[pair]);
        sum += a.x * b.x + a.y * b.y;
    }
    return sum;
}

extern "C" __global__ void indexer_project(
    const __nv_bfloat16* hidden,
    const __nv_bfloat16* weight,
    float* out,
    int rows,
    int in_features,
    int out_features) {
    const int row = blockIdx.x;
    const int column = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= rows || column >= out_features) {
        return;
    }
    const __nv_bfloat16* source = hidden + static_cast<long long>(row) * in_features;
    const __nv_bfloat16* row_weight =
        weight + static_cast<long long>(column) * in_features;
    float total = 0.0f;
    // A contraction that is a whole number of octets reads 16 bytes at a time,
    // four octets' loads hoisted per trip; anything else keeps the pair loop
    // that rounds an odd dim with a scalar tail.
    if (in_features % index_octet_elems == 0) {
        const int quad_elems = 4 * index_octet_elems;
        int base = 0;
        for (; base + quad_elems <= in_features; base += quad_elems) {
            const uint4 hidden0 =
                *reinterpret_cast<const uint4*>(source + base);
            const uint4 weight0 =
                *reinterpret_cast<const uint4*>(row_weight + base);
            const uint4 hidden1 =
                *reinterpret_cast<const uint4*>(source + base + index_octet_elems);
            const uint4 weight1 =
                *reinterpret_cast<const uint4*>(row_weight + base + index_octet_elems);
            const uint4 hidden2 = *reinterpret_cast<const uint4*>(
                source + base + 2 * index_octet_elems);
            const uint4 weight2 = *reinterpret_cast<const uint4*>(
                row_weight + base + 2 * index_octet_elems);
            const uint4 hidden3 = *reinterpret_cast<const uint4*>(
                source + base + 3 * index_octet_elems);
            const uint4 weight3 = *reinterpret_cast<const uint4*>(
                row_weight + base + 3 * index_octet_elems);
            total = index_dot_octet(hidden0, weight0, total);
            total = index_dot_octet(hidden1, weight1, total);
            total = index_dot_octet(hidden2, weight2, total);
            total = index_dot_octet(hidden3, weight3, total);
        }
        for (; base < in_features; base += index_octet_elems) {
            const uint4 packed_hidden =
                *reinterpret_cast<const uint4*>(source + base);
            const uint4 packed_weight =
                *reinterpret_cast<const uint4*>(row_weight + base);
            total = index_dot_octet(packed_hidden, packed_weight, total);
        }
    } else {
        int base = 0;
        for (; base + 1 < in_features; base += pair_width) {
            const float2 a = load_bf16_pair(source, base);
            const float2 b = load_bf16_pair(row_weight, base);
            total += a.x * b.x + a.y * b.y;
        }
        if (base < in_features) {
            total += __bfloat162float(source[base]) *
                __bfloat162float(row_weight[base]);
        }
    }
    out[static_cast<long long>(row) * out_features + column] = total;
}

/// The **cooperative staged form** of the decode projection: one block owns
/// `index_staged_columns` output columns, and its threads stream those
/// columns' weight rows and the activation chunk into shared with `cp.async`
/// while one thread per column accumulates the previous chunk.
///
/// **Why.** At `rows == 1` the kernel above is `grid (1, 5)` of 128 threads -
/// 20 warps on a 36-SM card, one thread per column - so its weight reads are 20
/// independent dependent-load streams and nothing else is resident to hide a
/// DRAM trip. The layer's own ~118 MB of other reads evicts the 3.3 MB weight
/// every step, and the 1-token kernel audit (rank 0) measures that shape at
/// **64.2 us a launch = 51 GB/s**, the worst achieved rate in the decode step
/// (`.agents/tasks/k4-decode-residual-2026-12-17.md` §2), against a 6.9 us byte
/// floor at the 474.3 GB/s read ceiling.
///
/// `tools/bench/indexer_project_shape.cu` reproduces the cold regime (12 weight
/// copies rotated, one per indexed layer) at 63.9 us for the shipped shape and
/// measures this form at **10.83 us = 302.9 GB/s = 5.90x**. Two stages beat
/// three and four, a 256-element chunk beat 128/512/1024, and eight columns a
/// block beat 4/16/20/32 - the copy wants a chunk that costs about as long as
/// the accumulate chain it overlaps, and 80 blocks over 36 SMs wants the block
/// small enough to fill the last wave.
///
/// **Bit-identical by construction.** Every column's sum is the kernel above's
/// own `index_dot_octet`: the same bf16 words, `total += a.x * b.x + a.y * b.y`
/// over ascending pairs, plus the same scalar tail. Only which thread issues
/// which load changes. `the decode indexer project is bit-identical to the
/// tiled prefill form` runs this form against `indexer_project_tiled` through
/// the engine's own dispatch.
constexpr int index_staged_columns = 8;
constexpr int index_staged_threads = 128;
constexpr int index_staged_chunk = 256;
constexpr int index_staged_stages = 2;
/// Rows the staged projection serves at once: one decode row or a verify's
/// `INFERNO_MTP_K + 1` rows (mirrors `moe.zig`'s `dense_row_rows_max` and
/// `attention.zig`'s `index_staged_rows_max`).
constexpr int index_staged_rows_max = 9;
/// Eight extra bf16 a row keeps the 16-byte alignment of the shared row
/// (`256 + 8` bf16 = 528 B) and breaks the bank conflict the eight accumulate
/// threads would otherwise take reading `tile[stage][tid][j]` at one `j`.
constexpr int index_staged_pad = 8;
constexpr int index_staged_row = index_staged_chunk + index_staged_pad;
constexpr int index_staged_octets =
    index_staged_columns * (index_staged_chunk / index_octet_elems);
constexpr int index_staged_octets_per_thread =
    index_staged_octets / index_staged_threads;

static_assert(index_staged_octets % index_staged_threads == 0,
              "whole 16 B copies per thread per stage");
static_assert((index_staged_row * 2) % 16 == 0,
              "16-byte aligned shared rows");
static_assert(index_staged_columns <= warp_size,
              "the accumulate threads are one warp");

/// Issues one chunk's copies into `stage`: the block's `index_staged_columns`
/// weight rows and the `kRows` activation rows' chunk, each once, which every
/// column of the block then reads from shared instead of re-reading it from L2.
template <int kRows>
__device__ __forceinline__ void index_project_issue_stage(
    __nv_bfloat16 tile[index_staged_stages][index_staged_columns][index_staged_row],
    __nv_bfloat16 activation[index_staged_stages][index_staged_rows_max][index_staged_row],
    const __nv_bfloat16* hidden,
    const __nv_bfloat16* weight,
    int chunk,
    int stage,
    int first_column,
    int out_features,
    int in_features,
    int tid) {
    const int first = chunk * index_staged_chunk;
    for (int index = 0; index < index_staged_octets_per_thread; ++index) {
        const int linear = tid * index_staged_octets_per_thread + index;
        const int column_in_block = linear / (index_staged_chunk / index_octet_elems);
        const int octet = linear % (index_staged_chunk / index_octet_elems);
        const int column = first_column + column_in_block;
        const int base = first + octet * index_octet_elems;
        copy_async_16_pred(
            &tile[stage][column_in_block][octet * index_octet_elems],
            weight + static_cast<long long>(column) * in_features + base,
            column < out_features && base < in_features);
    }
    for (int row = 0; row < kRows; ++row) {
        for (int octet = tid; octet < index_staged_chunk / index_octet_elems;
             octet += index_staged_threads) {
            const int base = first + octet * index_octet_elems;
            copy_async_16_pred(
                &activation[stage][row][octet * index_octet_elems],
                hidden + static_cast<long long>(row) * in_features + base,
                base < in_features);
        }
    }
    copy_async_commit();
}

/// One instantiation of the staged projection for `kRows` activation rows:
/// each row's sum is `indexer_project`'s own `index_dot_octet` over ascending
/// `base` - the same bf16 terms in the same order - so every word is the
/// pair-form kernel's word for that row (`the decode indexer project is
/// bit-identical to the tiled prefill form`, and the rows case is compared to
/// the untiled form in `the rows indexer project is bit-identical to the pair
/// form`).
template <int kRows>
__device__ __forceinline__ void index_project_staged_body(
    const __nv_bfloat16* hidden,
    const __nv_bfloat16* weight,
    float* out,
    int in_features,
    int out_features,
    int tid,
    int first_column,
    __nv_bfloat16 (*tile)[index_staged_columns][index_staged_row],
    __nv_bfloat16 (*activation)[index_staged_rows_max][index_staged_row]) {
    const int chunks = (in_features + index_staged_chunk - 1) / index_staged_chunk;

    float total[kRows];
#pragma unroll
    for (int row = 0; row < kRows; ++row) {
        total[row] = 0.0f;
    }
    for (int stage = 0; stage < index_staged_stages - 1 && stage < chunks;
         ++stage) {
        index_project_issue_stage<kRows>(tile, activation, hidden, weight,
                                         stage, stage, first_column,
                                         out_features, in_features, tid);
    }
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int ahead = chunk + index_staged_stages - 1;
        if (ahead < chunks) {
            index_project_issue_stage<kRows>(tile, activation, hidden, weight,
                                             ahead, ahead % index_staged_stages,
                                             first_column, out_features,
                                             in_features, tid);
            copy_async_wait<index_staged_stages - 1>();
        } else {
            copy_async_wait<0>();
        }
        __syncthreads();
        const int stage = chunk % index_staged_stages;
        if (tid < index_staged_columns && first_column + tid < out_features) {
            const __nv_bfloat16* source = tile[stage][tid];
            const int remaining = in_features - chunk * index_staged_chunk;
            const int last = remaining < index_staged_chunk
                                 ? remaining
                                 : index_staged_chunk;
            int base = 0;
            // Unrolled so the shared loads of the next octets are issued while
            // the chain above them runs: eight accumulate threads are the whole
            // of this warp's hide.
            #pragma unroll 8
            for (; base + index_octet_elems <= last;
                 base += index_octet_elems) {
                const uint4 packed_weight =
                    *reinterpret_cast<const uint4*>(source + base);
#pragma unroll
                for (int row = 0; row < kRows; ++row) {
                    const uint4 packed_hidden = *reinterpret_cast<const uint4*>(
                        activation[stage][row] + base);
                    total[row] =
                        index_dot_octet(packed_hidden, packed_weight, total[row]);
                }
            }
            for (; base < last; ++base) {
#pragma unroll
                for (int row = 0; row < kRows; ++row) {
                    total[row] += __bfloat162float(activation[stage][row][base]) *
                        __bfloat162float(source[base]);
                }
            }
        }
        __syncthreads();
    }
    if (tid < index_staged_columns && first_column + tid < out_features) {
#pragma unroll
        for (int row = 0; row < kRows; ++row) {
            out[static_cast<long long>(row) * out_features +
                first_column + tid] = total[row];
        }
    }
}

/// The staged projection: `rows` activation rows against the weight tile,
/// staged once. The dispatcher serves `rows` 1..=`index_staged_rows_max` and a
/// contraction that is a whole number of octets; the one-row instantiation is
/// the decode kernel's own instruction sequence.
extern "C" __global__ void __launch_bounds__(index_staged_threads)
indexer_project_staged(
    const __nv_bfloat16* hidden,
    const __nv_bfloat16* weight,
    float* out,
    int rows,
    int in_features,
    int out_features) {
    __shared__ __nv_bfloat16 tile[index_staged_stages][index_staged_columns]
                                              [index_staged_row];
    __shared__ __nv_bfloat16 activation[index_staged_stages]
                                             [index_staged_rows_max]
                                             [index_staged_row];

    const int tid = static_cast<int>(threadIdx.x);
    const int first_column = static_cast<int>(blockIdx.x) * index_staged_columns;
    // The dispatcher serves `rows` 1..=index_staged_rows_max and a contraction
    // that is a whole number of octets: every weight row is 16-byte aligned
    // for `cp.async.cg`.
    assert(rows >= 1 && rows <= index_staged_rows_max);
    assert(in_features % index_octet_elems == 0);
    switch (rows) {
        case 1:
            index_project_staged_body<1>(hidden, weight, out, in_features,
                                         out_features, tid, first_column, tile,
                                         activation);
            break;
        case 2:
            index_project_staged_body<2>(hidden, weight, out, in_features,
                                         out_features, tid, first_column, tile,
                                         activation);
            break;
        case 3:
            index_project_staged_body<3>(hidden, weight, out, in_features,
                                         out_features, tid, first_column, tile,
                                         activation);
            break;
        case 4:
            index_project_staged_body<4>(hidden, weight, out, in_features,
                                         out_features, tid, first_column, tile,
                                         activation);
            break;
        case 5:
            index_project_staged_body<5>(hidden, weight, out, in_features,
                                         out_features, tid, first_column, tile,
                                         activation);
            break;
        case 6:
            index_project_staged_body<6>(hidden, weight, out, in_features,
                                         out_features, tid, first_column, tile,
                                         activation);
            break;
        case 7:
            index_project_staged_body<7>(hidden, weight, out, in_features,
                                         out_features, tid, first_column, tile,
                                         activation);
            break;
        case 8:
            index_project_staged_body<8>(hidden, weight, out, in_features,
                                         out_features, tid, first_column, tile,
                                         activation);
            break;
        case 9:
            index_project_staged_body<9>(hidden, weight, out, in_features,
                                         out_features, tid, first_column, tile,
                                         activation);
            break;
        default:
            break;
    }
}

/// Token rows one `indexer_project` thread owns.
///
/// **Why a tile.** The kernel used to hold one output element per thread, so a
/// thread walked all `in_features` (2,560) with a single dependent accumulator
/// and two bf16 loads per step: 1.68 GFLOP in 4.2 ms = 399 GFLOP/s = 1.7 % of
/// the FFMA peak, and 12 launches a chunk at 50.3 ms (I-149). The weight matrix
/// is 3.3 MB, so it fits in L2 and the cost was never DRAM - it was 2,560
/// serially dependent steps per thread with no second operand to overlap and
/// nothing to amortise the loads against.
///
/// A thread now owns `index_row_tile` token rows of one output column, so each
/// weight value is loaded once and reused across the tile and the tile's
/// accumulators are independent (the ILP the single accumulator lacked). Every
/// output's sum is still `total += a.x * b.x + a.y * b.y` over `base` in
/// increasing order followed by the same tail, so the product is
/// **bit-identical** to the untiled form.
constexpr int index_row_tile = 16;

/// `out = hidden @ weight^T`, bf16 operands with fp32 accumulation.
///
/// `weight` is `[out_features, in_features]`. One block per
/// (`index_row_tile` rows, `blockDim.x` output columns).
extern "C" __global__ void indexer_project_tiled(
    const __nv_bfloat16* hidden,
    const __nv_bfloat16* weight,
    float* out,
    int rows,
    int in_features,
    int out_features) {
    const int row_first = blockIdx.x * index_row_tile;
    const int column = blockIdx.y * blockDim.x + threadIdx.x;
    if (column >= out_features) {
        return;
    }
    const __nv_bfloat16* row_weight =
        weight + static_cast<long long>(column) * in_features;
    float total[index_row_tile];
    #pragma unroll
    for (int slot = 0; slot < index_row_tile; ++slot) {
        total[slot] = 0.0f;
    }
    int base = 0;
    for (; base + 1 < in_features; base += pair_width) {
        // One weight pair, `index_row_tile` rows.
        const float2 b = load_bf16_pair(row_weight, base);
        #pragma unroll
        for (int slot = 0; slot < index_row_tile; ++slot) {
            const int row = row_first + slot;
            if (row < rows) {
                const float2 a = load_bf16_pair(
                    hidden + static_cast<long long>(row) * in_features, base);
                total[slot] += a.x * b.x + a.y * b.y;
            }
        }
    }
    if (base < in_features) {
        #pragma unroll
        for (int slot = 0; slot < index_row_tile; ++slot) {
            const int row = row_first + slot;
            if (row < rows) {
                const __nv_bfloat16* source =
                    hidden + static_cast<long long>(row) * in_features;
                total[slot] += __bfloat162float(source[base]) *
                    __bfloat162float(row_weight[base]);
            }
        }
    }
    #pragma unroll
    for (int slot = 0; slot < index_row_tile; ++slot) {
        const int row = row_first + slot;
        if (row < rows) {
            out[static_cast<long long>(row) * out_features + column] = total[slot];
        }
    }
}

/// Per-head RMSNorm plus partial RoPE on the indexer queries.
///
/// One block per (row, index head). The raw token keys stay untouched: the
/// reference caches them un-normalised and normalises the pooled reads.
/// One `(row, head)` of `indexer_norm_rope_q`: the per-head RMSNorm of the
/// index query and its partial rotation, written bf16. Extracted so that the
/// launch which also appends the step's raw index keys runs this exact body per
/// `(row, head)` block - a word is the word the single-stage launch wrote.
__device__ __forceinline__ void indexer_norm_rope_q_at(
    const float* projected,
    const float* q_layernorm,
    __nv_bfloat16* queries,
    const float* cos_table,
    const float* sin_table,
    const int* positions,
    int rows,
    int index_heads,
    int index_kv_heads,
    int index_dim,
    int rotary_dim,
    float eps,
    int row,
    int head) {
    __shared__ float scratch[warp_size];
    __shared__ float scale;

    if (row >= rows || head >= index_heads) {
        return;
    }
    const int projected_width = (index_heads + index_kv_heads) * index_dim;
    const float* source =
        projected + static_cast<long long>(row) * projected_width +
        static_cast<long long>(head) * index_dim;

    // The normed row is recomputed from the same source twice (scale, then
    // apply) so it never needs a shared staging buffer.
    scale = rmsnorm_scale(source, index_dim, eps, scratch);
    __syncthreads();

    const int position = positions[row];
    const float* cos = cos_table + static_cast<long long>(position) * rotary_dim;
    const float* sin = sin_table + static_cast<long long>(position) * rotary_dim;
    __nv_bfloat16* target =
        queries + (static_cast<long long>(row) * index_heads + head) * index_dim;
    const int half = rotary_dim / 2;
    for (int slot = threadIdx.x; slot < half; slot += blockDim.x) {
        const float low = source[slot] * scale * (1.0f + q_layernorm[slot]);
        const float high =
            source[slot + half] * scale * (1.0f + q_layernorm[slot + half]);
        target[slot] = __float2bfloat16(
            rotate_low(low, high, cos[slot], sin[slot]));
        target[slot + half] = __float2bfloat16(
            rotate_high(low, high, cos[slot + half], sin[slot + half]));
    }
    for (int dim = rotary_dim + threadIdx.x; dim < index_dim;
         dim += blockDim.x) {
        target[dim] = __float2bfloat16(
            source[dim] * scale * (1.0f + q_layernorm[dim]));
    }
}

extern "C" __global__ void indexer_norm_rope_q(
    const float* projected,
    const float* q_layernorm,
    __nv_bfloat16* queries,
    const float* cos_table,
    const float* sin_table,
    const int* positions,
    int rows,
    int index_heads,
    int index_kv_heads,
    int index_dim,
    int rotary_dim,
    float eps) {
    indexer_norm_rope_q_at(
        projected, q_layernorm, queries, cos_table, sin_table, positions, rows,
        index_heads, index_kv_heads, index_dim, rotary_dim, eps,
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y));
}

/// One `row` of `indexer_append_key`: the step's raw index key row cast to the
/// cache dtype at its position, or nothing for a position outside the arena.
__device__ __forceinline__ void indexer_append_key_at(
    const float* projected,
    __nv_bfloat16* index_keys,
    const int* positions,
    int rows,
    int index_heads,
    int index_kv_heads,
    int index_dim,
    int arena_length,
    int row) {
    if (row >= rows) {
        return;
    }
    const int projected_width = (index_heads + index_kv_heads) * index_dim;
    const float* source =
        projected + static_cast<long long>(row) * projected_width +
        static_cast<long long>(index_heads) * index_dim;
    const int position = positions[row];
    if (position < 0 || position >= arena_length) {
        return;
    }
    __nv_bfloat16* target =
        index_keys + static_cast<long long>(position) * index_dim;
    for (int dim = threadIdx.x; dim < index_dim; dim += blockDim.x) {
        target[dim] = __float2bfloat16(source[dim]);
    }
}

/// Appends this step's raw index keys to the per-sequence index key cache.
extern "C" __global__ void indexer_append_key(
    const float* projected,
    __nv_bfloat16* index_keys,
    const int* positions,
    int rows,
    int index_heads,
    int index_kv_heads,
    int index_dim,
    int arena_length) {
    indexer_append_key_at(
        projected, index_keys, positions, rows, index_heads, index_kv_heads,
        index_dim, arena_length, static_cast<int>(blockIdx.x));
}

/// The two stages in one launch: the per-head query norm+rotation for
/// `blockIdx.y < index_heads` and the raw key append on the last column of the
/// grid. Both read the same `projected` row of this step's projection, and each
/// block runs the single-stage kernel's own body, so a word here is the word two
/// launches wrote.
extern "C" __global__ void indexer_norm_rope_q_append_key(
    const float* projected,
    const float* q_layernorm,
    __nv_bfloat16* queries,
    __nv_bfloat16* index_keys,
    const float* cos_table,
    const float* sin_table,
    const int* positions,
    int rows,
    int index_heads,
    int index_kv_heads,
    int index_dim,
    int rotary_dim,
    int arena_length,
    float eps) {
    const int row = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    if (head < index_heads) {
        indexer_norm_rope_q_at(
            projected, q_layernorm, queries, cos_table, sin_table, positions,
            rows, index_heads, index_kv_heads, index_dim, rotary_dim, eps, row,
            head);
        return;
    }
    indexer_append_key_at(
        projected, index_keys, positions, rows, index_heads, index_kv_heads,
        index_dim, arena_length, row);
}

/// Pools, normalises and rotates `blocks` completed blocks of index keys,
/// starting at `first_block`.
///
/// The mean is taken in fp32 and cast back to the cache dtype before the norm,
/// exactly as `key_groups.float().mean(dim=1).to(raw_keys.dtype)` does. The
/// result lands in the resident pooled array at its absolute block index, so a
/// block is pooled exactly once and its raw keys can then be dropped.
extern "C" __global__ void indexer_pool_blocks(
    const __nv_bfloat16* index_keys,
    const float* k_layernorm,
    __nv_bfloat16* pooled,
    const float* cos_table,
    const float* sin_table,
    int first_block,
    int blocks,
    int index_dim,
    int ratio,
    int rotary_dim,
    float eps) {
    __shared__ float scratch[warp_size];
    __shared__ float scale;

    // `blocks` is how many blocks this launch pools, starting at `first_block`:
    // the design pools a block once, when it completes, so the raw keys of
    // older tokens are never read again (and need not be kept).
    if (blockIdx.x >= blocks) {
        return;
    }
    const int block = first_block + blockIdx.x;
    const __nv_bfloat16* first =
        index_keys + static_cast<long long>(block) * ratio * index_dim;
    float squares = 0.0f;
    for (int dim = threadIdx.x; dim < index_dim; dim += blockDim.x) {
        float total = 0.0f;
        for (int row = 0; row < ratio; ++row) {
            total += __bfloat162float(first[static_cast<long long>(row) * index_dim + dim]);
        }
        const float mean = __bfloat162float(__float2bfloat16(total / ratio));
        squares += mean * mean;
    }
    const float sum_squares = block_sum(squares, scratch);
    const float mean_square = sum_squares / static_cast<float>(index_dim);
    scale = rsqrtf(mean_square + eps);
    __syncthreads();

    // The block key rotates at the position of its first token, in fp32, and is
    // stored once: the reference normes and rotates in fp32 as well.
    const int position = block * ratio;
    const float* cos = cos_table + static_cast<long long>(position) * rotary_dim;
    const float* sin = sin_table + static_cast<long long>(position) * rotary_dim;
    __nv_bfloat16* target = pooled + static_cast<long long>(block) * index_dim;
    const int half = rotary_dim / 2;
    for (int slot = threadIdx.x; slot < half; slot += blockDim.x) {
        const float low = pooled_normed(first, k_layernorm, scale, slot, index_dim, ratio);
        const float high =
            pooled_normed(first, k_layernorm, scale, slot + half, index_dim, ratio);
        target[slot] = __float2bfloat16(
            rotate_low(low, high, cos[slot], sin[slot]));
        target[slot + half] = __float2bfloat16(
            rotate_high(low, high, cos[slot + half], sin[slot + half]));
    }
    for (int dim = rotary_dim + threadIdx.x; dim < index_dim;
         dim += blockDim.x) {
        target[dim] = __float2bfloat16(
            pooled_normed(first, k_layernorm, scale, dim, index_dim, ratio));
    }
}

/// `score[row][block] = sum_heads relu(q_h . pooled_block) / sqrt(index_dim)`.
///
/// One CTA per (`scores_per_cta` blocks, row) and one warp per block: the warp
/// loads the block's key once, dots it against every index head (each query is
/// 1 KB and stays in L1), and lane 0 writes the score. Keeping the whole score
/// in one warp is what lets the loop run without a barrier; a shared-memory
/// reduction per block cost a barrier pair per 128 multiply-adds.
/// Rows one `indexer_block_scores` CTA scores at once, at one key load.
///
/// **The key pair was being re-read once per index head and once per row, and
/// the reuse is what this constant buys.** Measured on
/// `tools/bench/indexer_scores_shape.cu` at the production shape (256 rows a
/// launch, 16,384 pooled blocks, 4 heads, `index_dim` 128, 128 threads), whole
/// box locked, 40 iterations, every arm **0 of 4,194,304 `scores` differ**:
///
///   shipped shape                                   3.623 ms   (this file's copy)
///   key hoisted across the 4 heads                  2.966   -18.1 %
///   ... and 2 rows a CTA                            2.777   -23.3 %
///   ... and 4 rows                                  2.719   -24.9 %
///   ... and 8 rows                                  2.665   -26.4 %
///   ... and 16 rows                                 2.810   -22.4 %  (registers)
///
/// The copy is the instrument; the real kernel measured **4.572 -> 2.846 ms,
/// -37.8 %**, because the shipped form was also carrying a register handicap
/// (48 registers, no `__launch_bounds__`) that the restructure removed.
///
/// Four rows and ten CTAs a SM is where it landed, and the sweep says the trade
/// is flat: 2 rows at 12 CTAs (40 regs, full 48 warps) 2.868, 4 rows at 10 CTAs
/// (48 regs) **2.846**, 4 rows at 8 CTAs (64 regs) 2.836, 8 rows at 6 CTAs
/// (80 regs) 2.893 - all within 2 %. **Occupancy is not the binding constraint
/// here**, unlike the attention and hyper tiles: this kernel has no tensor pipe
/// to keep fed and is shuffle-latency-bound, so the shuffle pipe saturates per
/// warp rather than per SM. Ten CTAs is chosen for the register margin over the
/// 8-CTA arm it ties with.
///
/// Each dot still accumulates ascending in `dim` with the same
/// `partial += a.x * b.x + a.y * b.y`, so this is byte-identical and the gate is
/// the digest pair, not KLD.
///
/// What this does **not** fix, and it is the larger half: the family's bucket
/// table puts **45.9 %** of `indexer_block_scores` in the per-dot warp reduction
/// (removing it takes the 4-row arm 2.719 -> 1.526 ms). One warp per 128-deep
/// dot spends ten shuffle-and-add instructions to combine four multiply-adds a
/// lane, which is why the kernel runs at 5.1 % of the f32 FFMA peak. Moving a
/// dot onto one lane would change the summation order, so that half owes KLD.
///
/// And the bytes are not the problem: pointing every block at one key address
/// changes nothing measurable (-0.7 %), so the 1.1 GB of issued key reads is
/// served without cost and an arithmetic-intensity roofline would have been the
/// wrong reading - which is what the hot-address arm is for.
constexpr int indexer_rows_per_cta = 4;

/// Index heads the kernel unrolls for. The checkpoint runs four
/// (`indexer_n_heads` in the config); the reference fixture model runs fewer,
/// which is why the loop bound is the runtime `index_heads` and not this
/// constant. Hardcoding `head < 4` was a real bug: it summed heads that do not
/// exist and moved 2 of 70 selections against the HF golden, **and the digest
/// pair could not see it** because the checkpoint always has four. The fixture
/// shape is the only test that covers it.
constexpr int indexer_heads_max = 4;

static_assert(indexer_rows_per_cta > 0, "a CTA scores at least one row");
static_assert(indexer_heads_max > 0, "a query has at least one index head");

// `index_heads * 32` = 128 threads, eight CTAs a SM. Without the second bound
// ptxas spent 138 registers, which is three CTAs and twelve warps of the SM's
// 48 - occupancy bought back here for exactly the reason rule 37 gives, and the
// first thing this edit did was show it (138 registers before the bound).
extern "C" __global__ void __launch_bounds__(128, 10) indexer_block_scores(
    const __nv_bfloat16* queries,
    const __nv_bfloat16* pooled,
    float* scores,
    int rows,
    int blocks,
    int first_block,
    int capacity,
    int index_heads,
    int index_dim,
    float scale) {
    const int row0 = blockIdx.y * indexer_rows_per_cta;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const int warps = blockDim.x / warp_size;
    if (row0 >= rows || warps == 0) {
        return;
    }
    // The score rows are the streaming group buffer: `blocks` blocks starting at
    // `first_block`, stored at their offset inside the group so the next group
    // can reuse the same `[rows, capacity]` allocation.
    const int first = blockIdx.x * scores_per_cta;
    const int limit = first + scores_per_cta;
    const int last = limit < blocks ? limit : blocks;
    for (int local = first + warp; local < last; local += warps) {
        const int block = first_block + local;
        const __nv_bfloat16* key = pooled + static_cast<long long>(block) * index_dim;
        // `index_heads` is a **runtime** bound and it is not always 4: the
        // reference fixture model runs fewer heads than the checkpoint. The
        // unrolled passes are therefore gated on loop-invariant predicates,
        // which ptxas hoists out of the dim loop, so the four-head production
        // shape pays nothing for the generality. Hardcoding `head < 4` here was
        // a real bug - it summed heads that do not exist and moved 2 of 70
        // selections against the HF golden, which the digest pair could not see
        // because the checkpoint always has four.
        const bool head_live[indexer_heads_max] = {
            index_heads > 0, index_heads > 1, index_heads > 2, index_heads > 3};
        float partial[indexer_rows_per_cta][indexer_heads_max];
#pragma unroll
        for (int row = 0; row < indexer_rows_per_cta; ++row) {
#pragma unroll
            for (int head = 0; head < indexer_heads_max; ++head) {
                partial[row][head] = 0.0f;
            }
        }
        // The key pair of a dim pass is the same for every head and every row, so
        // it is loaded once and both loops run inside it. `index_heads` is
        // `indexer_index_heads` at every shape this kernel accepts.
        for (int dim = lane_dim(0, lane); dim < index_dim;
             dim += dims_per_warp_pass) {
            const float2 b = load_bf16_pair(key, dim);
            if (dim + 1 < index_dim) {
#pragma unroll
                for (int head = 0; head < indexer_heads_max; ++head) {
                    if (head_live[head]) {
#pragma unroll
                        for (int row = 0; row < indexer_rows_per_cta; ++row) {
                            if (row0 + row < rows) {
                                const __nv_bfloat16* query = queries +
                                    (static_cast<long long>(row0 + row) *
                                     index_heads + head) * index_dim;
                                const float2 a = load_bf16_pair(query, dim);
                                partial[row][head] += a.x * b.x + a.y * b.y;
                            }
                        }
                    }
                }
            } else {
                const float key_value = __bfloat162float(key[dim]);
#pragma unroll
                for (int head = 0; head < indexer_heads_max; ++head) {
                    if (head_live[head]) {
#pragma unroll
                        for (int row = 0; row < indexer_rows_per_cta; ++row) {
                            if (row0 + row < rows) {
                                const __nv_bfloat16* query = queries +
                                    (static_cast<long long>(row0 + row) *
                                     index_heads + head) * index_dim;
                                partial[row][head] +=
                                    __bfloat162float(query[dim]) * key_value;
                            }
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int row = 0; row < indexer_rows_per_cta; ++row) {
            if (row0 + row >= rows) {
                continue;
            }
            // Ascending head order, `relu` per head, then the same clamp on the
            // scaled total: the shipped expression, one row at a time.
            // `warp_sum_to_lane0`, not `warp_sum`: the score is consumed by
            // lane 0 alone, so the broadcast back to all 32 lanes is a dead
            // shuffle. It is a **layout** change and not an arithmetic one -
            // lane 0's value after the five `SHFL.DOWN` stages is the total,
            // and the broadcast only copies it - so the gate is the digest pair.
            //
            // Counted in the SASS before the edit: six `<SHFL>` a reduction,
            // `DOWN` at 0x10/0x8/0x4/0x2/0x1 followed by one `IDX`, and **all
            // five DOWN stages are live** because `lane_dim` spreads the 128
            // dims over every lane (lane L owns `2L, 2L+1, 64+2L, 64+2L+1`).
            // Five stages is therefore the floor for a 32-lane float sum, and a
            // form that reduced inside a quad - the obvious 2-shuffle idea -
            // would change which dims each lane sums, i.e. the rounding. That
            // one owes KLD and this one does not.
            float total = 0.0f;
#pragma unroll
            for (int head = 0; head < indexer_heads_max; ++head) {
                if (!head_live[head]) {
                    continue;
                }
                const float dot = warp_sum_to_lane0(partial[row][head]);
                total += dot > 0.0f ? dot : 0.0f;
            }
            const float scaled = total * scale;
            if (lane == 0) {
                scores[static_cast<long long>(row0 + row) * capacity + local] =
                    scaled > 0.0f ? scaled : 0.0f;
            }
        }
    }
}

/// Query rows one `indexer_block_scores_tc` warp holds resident, and the
/// `index_dim` it is specialised for.
///
/// The resident operand is the **query**: a warp keeps 8 rows x 4 heads = 32
/// vectors, 128 dims each, spread four k-values a lane per k-step, which is 64
/// registers. That is only possible because the block index is the MMA's `m`
/// extent and the query its `n`: a C fragment's lane then holds
/// `(block = lane / 4, column = 2 * (lane % 4))`, so the four heads are four
/// fragments over the *same* `(block, column)` and `sum_heads relu(.)` is a
/// register add in one lane - **no shuffle and no barrier**, which is the term
/// the FFMA kernel spends 45.9 % of its time in.
constexpr int scores_tc_rows = 8;
constexpr int scores_tc_warps = 8;
constexpr int scores_tc_rows_per_cta = scores_tc_rows * scores_tc_warps;
/// Blocks one staged key tile scores, and the m extent of `mma_bf16`.
constexpr int scores_tc_blocks = 16;
constexpr int scores_tc_heads = indexer_heads_max;
constexpr int scores_tc_dim = 128;
constexpr int scores_tc_steps = scores_tc_dim / mma_k;
constexpr int scores_tc_threads = scores_tc_warps * warp_size;
/// bf16 per staged key row: `index_dim` padded so one lane's 16 B `ldmatrix`
/// read per row walks the banks (`136` elements = 68 words, `68 % 32 == 4`).
constexpr int scores_tc_row_elements = scores_tc_dim + 8;
/// Threads that stage one key row of the tile: 128 dims / 8 a thread.
constexpr int scores_tc_stage_threads = scores_tc_dim / 8;
/// Blocks one `indexer_block_scores_tc` CTA walks, so the grid is
/// `count / this` block slices x `rows / 64` row groups: 128 x 4 = 512 CTAs at
/// a 262,144-token context's 16,384-block group (72 resident on 36 SMs) and 128
/// at the 4,096 a 16k context has, so neither arm runs a fractional wave.
constexpr int scores_tc_blocks_per_cta = 128;

static_assert(warp_size / 4 == scores_tc_rows,
    "one query vector a quad: the n extent of m16n8k16 is the rows a warp holds");
static_assert(2 * scores_tc_heads * scores_tc_steps * 2 ==
        scores_tc_rows * scores_tc_heads * scores_tc_dim / warp_size,
    "the resident fragment is one vector's every dim, four values a lane a step");
static_assert(scores_tc_blocks * scores_tc_stage_threads == scores_tc_threads,
    "one thread stages eight dims of one block row");
static_assert(scores_tc_dim % mma_k == 0, "the k steps must cover index_dim");

/// `sum_heads relu(q . pooled) / sqrt(index_dim)` on the bf16 tensor pipe.
///
/// **Same formula, same output buffer, same clamp, different summation order**,
/// and that is the whole point: both operands are already bf16, so an
/// `m16n8k16.bf16.bf16.f32` product is the same exact product set the FFMA path
/// computes and the accumulator is the same f32 - only the tree the 128 terms
/// are added in moves. Arithmetic changed, so the gate is KLD (0.05568) and not
/// the digest pair; `.agents/tasks/indexer-tensor-core.md` carries the price
/// (a 77.1 us floor against the FFMA kernel's 2.307 ms a launch) and the
/// prediction (0.20-0.40 ms).
///
/// One CTA is `scores_tc_rows_per_cta` query rows x one staged tile of
/// `scores_tc_blocks` blocks, so its eight warps share one key tile and each
/// reads the same A fragment; the key traffic that arrangement buys is
/// `count * 256 B * rows / 64`, i.e. 16.8 MB at the production shape against
/// the FFMA kernel's 1.07 GB.
///
/// Serves `index_heads == 4 && index_dim == 128` only; `attention.zig` keeps the
/// shipped kernel for every other shape, so the golden fixture is untouched.
extern "C" __global__ void __launch_bounds__(scores_tc_threads, 2)
indexer_block_scores_tc(
    const __nv_bfloat16* queries,
    const __nv_bfloat16* pooled,
    float* scores,
    int rows,
    int blocks,
    int first_block,
    int capacity,
    int index_heads,
    int index_dim,
    float scale) {
    // The padded key tile: rows are the m extent (blocks), columns the k extent.
    __shared__ __nv_bfloat16 key_tile[scores_tc_blocks][scores_tc_row_elements];
    if (index_dim != scores_tc_dim || index_heads != scores_tc_heads) {
        return;
    }
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const int row0 = blockIdx.y * scores_tc_rows_per_cta + warp * scores_tc_rows;
    // Every thread reaches every barrier, so a warp past the last row zeroes its
    // operand and skips its stores instead of returning.
    const bool live = row0 < rows;
    // This lane's B fragment is column `lane / 4` - one query vector - and the
    // four k values `2 * (lane % 4)`, `+1`, `+8`, `+9` of each k step. Read once
    // for the whole block range: it is loop-invariant.
    const int slot_rows = lane / 4;
    const int slot_dim = 2 * (lane % 4);
    unsigned int held[scores_tc_heads][scores_tc_steps][2];
#pragma unroll
    for (int head = 0; head < scores_tc_heads; ++head) {
#pragma unroll
        for (int step = 0; step < scores_tc_steps; ++step) {
            const bool use = live && row0 + slot_rows < rows;
            const long long at =
                (static_cast<long long>(row0 + slot_rows) * index_heads + head) *
                    scores_tc_dim +
                step * mma_k + slot_dim;
            held[head][step][0] = use
                ? *reinterpret_cast<const unsigned int*>(queries + at)
                : 0u;
            held[head][step][1] = use
                ? *reinterpret_cast<const unsigned int*>(queries + at + 8)
                : 0u;
        }
    }
    // The CTA's slice of this streaming group. Every CTA takes a contiguous run
    // so a tile read is one coalesced 4 KB block of `pooled`.
    const int per_cta = (blocks + gridDim.x - 1) / gridDim.x;
    const int first = blockIdx.x * per_cta;
    const int last = first + per_cta < blocks ? first + per_cta : blocks;
    const int stage_row = threadIdx.x / scores_tc_stage_threads;
    const int stage_dim = (threadIdx.x % scores_tc_stage_threads) * 8;
    for (int tile = first; tile < last; tile += scores_tc_blocks) {
        const int held_blocks = last - tile < scores_tc_blocks
            ? last - tile
            : scores_tc_blocks;
        // A block past the group's last is zeroed rather than left stale: it
        // lands in a column this launch never stores, and a reader should not
        // have to know that.
        uint4 staged;
        staged.x = 0u;
        staged.y = 0u;
        staged.z = 0u;
        staged.w = 0u;
        if (stage_row < held_blocks) {
            const __nv_bfloat16* source =
                pooled +
                static_cast<long long>(first_block + tile + stage_row) *
                    scores_tc_dim +
                stage_dim;
            staged = *reinterpret_cast<const uint4*>(source);
        }
        *reinterpret_cast<uint4*>(&key_tile[stage_row][stage_dim]) = staged;
        __syncthreads();
        float dot[scores_tc_heads][4];
#pragma unroll
        for (int head = 0; head < scores_tc_heads; ++head) {
#pragma unroll
            for (int slot = 0; slot < 4; ++slot) {
                dot[head][slot] = 0.0f;
            }
        }
#pragma unroll
        for (int step = 0; step < scores_tc_steps; ++step) {
            // One key tile serves every head: A is the pooled block, which does
            // not depend on the head. Four 8x8 tiles in m16n8k16 A order -
            // rows 0-7, rows 8-15, then the same two at k + 8.
            const int quadrant = lane / 8;
            const int tile_row = (quadrant & 1) * 8 + lane % 8;
            const int tile_dim = (quadrant >> 1) * 8 + step * mma_k;
            unsigned int key[4];
            ldmatrix_x4(key, &key_tile[tile_row][tile_dim]);
#pragma unroll
            for (int head = 0; head < scores_tc_heads; ++head) {
                mma_bf16(dot[head], key, held[head][step]);
            }
        }
        // Column `2 * (lane % 4)` and `+1` are two query rows; rows `lane / 4`
        // and `lane / 4 + 8` are two blocks. The head sum is here, in one lane.
        const int out_row = row0 + 2 * (lane % 4);
        const int local = tile + lane / 4;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int block = local + half * 8;
            if (block >= last || out_row >= rows) {
                continue;
            }
            const long long at =
                static_cast<long long>(out_row) * capacity + block;
            float total = 0.0f;
            float total_next = 0.0f;
#pragma unroll
            for (int head = 0; head < scores_tc_heads; ++head) {
                const float first = dot[head][half * 2];
                const float second = dot[head][half * 2 + 1];
                total += first > 0.0f ? first : 0.0f;
                total_next += second > 0.0f ? second : 0.0f;
            }
            const float scaled = total * scale;
            scores[at] = scaled > 0.0f ? scaled : 0.0f;
            if (out_row + 1 < rows) {
                const float next_scaled = total_next * scale;
                scores[at + capacity] =
                    next_scaled > 0.0f ? next_scaled : 0.0f;
            }
        }
        __syncthreads();
    }
}

/// Key ordering used by the selection: (score bits, block index), descending.
///
/// Every score is non-negative, so its bit pattern is monotone as an unsigned
/// integer and a radix select over the packed key orders exactly as
/// `torch.topk` does with ties broken by the higher block index.
__device__ __forceinline__ unsigned long long select_key(float score, int index) {
    const unsigned int bits = __float_as_uint(score);
    return (static_cast<unsigned long long>(bits) << 32) |
        static_cast<unsigned int>(index);
}

/// The bin where the descending suffix count first reaches `rank`, and how many
/// entries sit strictly above that bin.
///
/// Warp 0 does the whole search: `radix_bins / warp_size` bins per lane, a
/// warp-shuffle prefix over the lane sums, then at most that many comparisons
/// per lane. That replaces a 256-bin serial walk, which is what lets one query
/// scan 65 536 pooled blocks without the search cost growing with the bin
/// count. Exactly one lane matches, so the two stores cannot race.
__device__ __forceinline__ void select_bin(
    const int* histogram,
    int rank,
    int* chosen,
    int* above) {
    constexpr int bins_per_lane = radix_bins / warp_size;
    const int lane = threadIdx.x % warp_size;
    // Lane 0 owns the highest bins, so a lane-ascending prefix sum is a
    // descending suffix sum over the bins.
    const int first = (warp_size - 1 - lane) * bins_per_lane;
    int local = 0;
    for (int index = 0; index < bins_per_lane; ++index) {
        local += histogram[first + index];
    }
    int gathered = local;
    for (int offset = 1; offset < warp_size; offset <<= 1) {
        const int other = __shfl_up_sync(0xffffffffu, gathered, offset);
        if (lane >= offset) {
            gathered += other;
        }
    }
    gathered -= local;
    // Only the lane whose own bins straddle the crossing may claim it: a lane
    // further down already has `gathered >= rank`, and a lane further up never
    // reaches `rank`. Exactly one lane qualifies, so the stores cannot race.
    int found = -1;
    if (gathered < rank) {
        for (int index = bins_per_lane - 1; index >= 0; --index) {
            const int bin = first + index;
            if (gathered + histogram[bin] >= rank) {
                found = bin;
                break;
            }
            gathered += histogram[bin];
        }
    }
    if (found >= 0) {
        *chosen = found;
        *above = gathered;
    }
}

/// One bitonic compare-exchange stage over a power-of-two key array.
///
/// `width` is the merge width of this stage (it also picks the direction of
/// each segment); `count` is the array length the stage sweeps.
__device__ __forceinline__ void bitonic_stage(
    unsigned long long* keys,
    int count,
    int width,
    int stride) {
    for (int index = threadIdx.x; index < count; index += blockDim.x) {
        const int partner = index ^ stride;
        if (partner <= index) {
            continue;
        }
        const bool descending = (index & width) == 0;
        const bool swap = descending ? keys[index] < keys[partner]
                                     : keys[index] > keys[partner];
        if (swap) {
            const unsigned long long held = keys[index];
            keys[index] = keys[partner];
            keys[partner] = held;
        }
    }
    __syncthreads();
}

/// Sorts `count` keys descending; `count` must be a power of two.
__device__ __forceinline__ void bitonic_sort_descending(
    unsigned long long* keys,
    int count) {
    for (int width = 2; width <= count; width <<= 1) {
        for (int stride = width >> 1; stride > 0; stride >>= 1) {
            bitonic_stage(keys, count, width, stride);
        }
    }
}

/// Merges a bitonic sequence into descending order; `count` must be a power of
/// two. A bitonic input only needs the log2(count) merge stages, not the whole
/// sort: `indexer_group_topk` keeps both halves sorted, so the running partial
/// top-k costs ten stages instead of fifty-five.
__device__ __forceinline__ void bitonic_merge_descending(
    unsigned long long* keys,
    int count) {
    for (int stride = count >> 1; stride > 0; stride >>= 1) {
        bitonic_stage(keys, count, count, stride);
    }
}

/// Exact top-k of one score row, as sorted packed keys.
///
/// A radix select finds the exact `take`-th largest key, the survivors are
/// bitonic-sorted and returned in `candidates[0..take]` (score descending, ties
/// to the higher block index, as `torch.topk` orders them). `first_block` is the
/// absolute index of `row_scores[0]`, so a streaming group keeps the global
/// tie-break order. `histogram` is `radix_bins` ints, `candidates` holds
/// `select_topk_max` keys, and `cursor` is two ints; all three are caller
/// shared memory. Every thread of the block calls this, and it barriers.
__device__ __forceinline__ void select_topk_keys(
    const float* row_scores,
    int complete,
    int take,
    int first_block,
    int* histogram,
    unsigned long long* candidates,
    int* cursor) {
    const int tid = threadIdx.x;
    unsigned long long threshold = 0;
    int rank = take;
    int digit = 0;
    while (digit < radix_digits) {
        const int shift = (radix_digits - 1 - digit) * 8;
        const unsigned long long high_mask =
            (shift + 8 >= 64) ? 0ull : (~0ull << (shift + 8));
        if (tid < radix_bins) {
            histogram[tid] = 0;
        }
        __syncthreads();
        for (int block = tid; block < complete; block += blockDim.x) {
            const unsigned long long key =
                select_key(row_scores[block], first_block + block);
            if ((key & high_mask) == (threshold & high_mask)) {
                atomicAdd(&histogram[static_cast<int>((key >> shift) & 0xff)], 1);
            }
        }
        __syncthreads();
        if (tid < warp_size) {
            select_bin(histogram, rank, &cursor[0], &cursor[1]);
        }
        __syncthreads();
        threshold |= static_cast<unsigned long long>(cursor[0]) << shift;
        rank -= cursor[1];
        // Once the score digits are known, the index digits only matter when
        // the boundary score ties. Every tie being taken means the remaining
        // four passes cannot change the set, so they are skipped.
        const bool resolved =
            digit == score_digits - 1 && histogram[cursor[0]] == rank;
        digit += 1;
        if (resolved) {
            break;
        }
        __syncthreads();
    }

    if (tid == 0) {
        cursor[0] = 0;
    }
    __syncthreads();
    for (int block = tid; block < complete; block += blockDim.x) {
        const unsigned long long key =
            select_key(row_scores[block], first_block + block);
        if (key >= threshold) {
            const int slot = atomicAdd(&cursor[0], 1);
            if (slot < select_topk_max) {
                candidates[slot] = key + key_offset;
            }
        }
    }
    __syncthreads();

    int sort_size = 1;
    while (sort_size < take) {
        sort_size <<= 1;
    }
    for (int slot = take + tid; slot < sort_size; slot += blockDim.x) {
        candidates[slot] = 0;
    }
    __syncthreads();
    bitonic_sort_descending(candidates, sort_size);
}

/// Turns the block selection into the token list the attention kernels consume
/// (kernel 3 of the spec, steps 6 of the indexer).
///
/// One block per row over a full `[rows, blocks]` score buffer: the radix select
/// finds the exact `take`-th largest block key, the survivors are sorted,
/// expanded to their tokens, and the trailing incomplete block's raw indices are
/// appended. The streaming path uses `indexer_group_topk` instead, one bounded
/// score group at a time; this entry point is the whole-buffer reference both
/// paths are checked against.
///
/// Every stage is cooperative: the histogram scan is a warp search, the token
/// expansion is a strided write, and the four index digits are skipped when the
/// boundary score does not tie. A 65 536-block query therefore costs eight
/// strided passes over the score row (four in the common case) and no serial
/// walk whose length grows with the block count.
extern "C" __global__ void indexer_select(
    const float* scores,
    const int* positions,
    int* selected,
    int rows,
    int blocks,
    int slots,
    int ratio,
    int block_topk) {
    __shared__ int histogram[radix_bins];
    __shared__ unsigned long long candidates[select_topk_max];
    __shared__ int cursor[2];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= rows) {
        return;
    }
    const int visible = positions[row] + 1;
    const int complete = visible / ratio;
    const int tail = visible - complete * ratio;
    int* out = selected + static_cast<long long>(row) * slots;
    for (int slot = tid; slot < slots; slot += blockDim.x) {
        out[slot] = -1;
    }
    __syncthreads();

    const int take = complete < block_topk ? complete : block_topk;
    if (take > 0) {
        const float* row_scores = scores + static_cast<long long>(row) * blocks;
        select_topk_keys(row_scores, complete, take, 0, histogram, candidates, cursor);

        const int block_slots = take * ratio;
        for (int slot = tid; slot < block_slots; slot += blockDim.x) {
            const int item = slot / ratio;
            const unsigned long long key = candidates[item] - key_offset;
            const int block = static_cast<int>(key & 0xffffffffull);
            out[slot] = block * ratio + (slot % ratio);
        }
        for (int item = tid; item < tail; item += blockDim.x) {
            out[block_slots + item] = complete * ratio + item;
        }
    } else {
        for (int item = tid; item < tail; item += blockDim.x) {
            out[item] = item;
        }
    }
}

/// The bin where a descending suffix count first reaches `rank` in a
/// `compact_digit_bins`-wide histogram, and how many entries sit strictly above
/// it: `select_bin` for the compact digits, warp 0 again, one lane per 64 bins.
__device__ __forceinline__ void select_wide_bin(
    const int* histogram,
    int rank,
    int* chosen,
    int* above) {
    constexpr int bins_per_lane = compact_digit_bins / warp_size;
    const int lane = threadIdx.x % warp_size;
    const int first = (warp_size - 1 - lane) * bins_per_lane;
    int local = 0;
    for (int index = 0; index < bins_per_lane; ++index) {
        local += histogram[first + index];
    }
    int gathered = local;
    for (int offset = 1; offset < warp_size; offset <<= 1) {
        const int other = __shfl_up_sync(0xffffffffu, gathered, offset);
        if (lane >= offset) {
            gathered += other;
        }
    }
    gathered -= local;
    int found = -1;
    if (gathered < rank) {
        for (int index = bins_per_lane - 1; index >= 0; --index) {
            const int bin = first + index;
            if (gathered + histogram[bin] >= rank) {
                found = bin;
                break;
            }
            gathered += histogram[bin];
        }
    }
    if (found >= 0) {
        *chosen = found;
        *above = gathered;
    }
}

/// One digit of the compact selection: the histogram of the keys whose resolved
/// bits equal `prefix`, taken from the score row or from a packed key buffer.
///
/// `candidates` non-null reads the packed keys already in shared memory, which is
/// how the boundary group is finished without touching the score row again.
__device__ __forceinline__ void compact_histogram(
    const float* row_scores,
    const unsigned long long* candidates,
    int count,
    int first_block,
    int shift,
    unsigned long long prefix,
    int* histogram) {
    const unsigned long long high_mask = (shift + compact_digit_bits >= 64)
        ? 0ull
        : (~0ull << (shift + compact_digit_bits));
    const int tid = threadIdx.x;
    const int digit_mask = compact_digit_bins - 1;
    for (int bin = tid; bin < compact_digit_bins; bin += blockDim.x) {
        histogram[bin] = 0;
    }
    __syncthreads();
    for (int at = tid; at < count; at += blockDim.x) {
        const unsigned long long key = candidates != nullptr
            ? candidates[at]
            : select_key(row_scores[at], first_block + at);
        if ((key & high_mask) == prefix) {
            atomicAdd(&histogram[static_cast<int>((key >> shift) & digit_mask)], 1);
        }
    }
    __syncthreads();
}

/// Resolves the digits of the boundary group the `take`-th largest key falls in.
///
/// Returns the rank still owed from inside that group; `*prefix` is left holding
/// the group's resolved bits, `*cut` the shift below which the group is not
/// resolved (0 = fully), and `*all_taken` says every key in the group is needed,
/// which is the one case where no further digit can change the set.
///
/// `stop_when_small` is the whole point of the kernel: the row is scanned once
/// per digit, so the loop stops as soon as the group fits the candidate buffer
/// and the remaining digits are resolved in shared memory instead of over the
/// score row.
__device__ __forceinline__ int compact_resolve(
    const float* row_scores,
    const unsigned long long* candidates,
    int count,
    int first_block,
    int take,
    int shift_start,
    unsigned long long* prefix_in,
    int stop_when_small,
    int* cut,
    int* all_taken,
    int* histogram,
    int* cursor) {
    const int tid = threadIdx.x;
    unsigned long long prefix = *prefix_in;
    int rank = take;
    int shift = shift_start;
    *all_taken = 0;
    while (shift >= 0) {
        compact_histogram(
            row_scores, candidates, count, first_block, shift, prefix, histogram);
        if (tid < warp_size) {
            select_wide_bin(histogram, rank, &cursor[0], &cursor[1]);
        }
        __syncthreads();
        prefix |= static_cast<unsigned long long>(cursor[0]) << shift;
        rank -= cursor[1];
        const int held = histogram[cursor[0]];
        *cut = shift;
        shift = shift <= 0 ? -1 : shift - compact_digit_bits;
        if (shift < 0 && *cut > 0) {
            shift = 0;
        }
        *all_taken = held == rank;
        const int small = stop_when_small && held <= compact_capacity;
        if (*all_taken || small) {
            break;
        }
        if (shift < 0) {
            break;
        }
        __syncthreads();
    }
    *prefix_in = prefix;
    return rank;
}

/// Sorts the `select_topk_max` packed keys in shared memory descending.
///
/// The network is the same 45-stage bitonic `bitonic_sort_descending` runs - the
/// order is identical key for key - but no stage is a barrier: lane `l` holds
/// keys `r * warp_size + l` in sixteen registers, so a stage of stride 32 or more
/// is a register pair and a stage of stride under 32 is one `__shfl_xor_sync`.
/// Measured on 256 rows: 7.6 us a launch against 59.2 for the barrier form, and
/// 0 of 131,072 keys differ from it.
__device__ __forceinline__ void sort_survivors(unsigned long long* keys) {
    if (threadIdx.x >= warp_size) {
        return;
    }
    const int lane = threadIdx.x;
    unsigned long long held[16];
#pragma unroll
    for (int at = 0; at < 16; ++at) {
        held[at] = keys[at * warp_size + lane];
    }
#pragma unroll
    for (int width = 2; width <= select_topk_max; width <<= 1) {
#pragma unroll
        for (int stride = width >> 1; stride > 0; stride >>= 1) {
            if (stride >= warp_size) {
#pragma unroll
                for (int at = 0; at < 16; ++at) {
                    const int partner = at ^ (stride / warp_size);
                    const bool descending =
                        (((at * warp_size + lane) & width) == 0);
                    if (partner > at) {
                        const unsigned long long mine = held[at];
                        const unsigned long long other = held[partner];
                        const unsigned long long high = mine > other ? mine : other;
                        const unsigned long long low = mine > other ? other : mine;
                        held[at] = descending ? high : low;
                        held[partner] = descending ? low : high;
                    }
                }
            } else {
                const bool mine_lower = (lane & stride) == 0;
#pragma unroll
                for (int at = 0; at < 16; ++at) {
                    const bool descending =
                        (((at * warp_size + lane) & width) == 0);
                    const unsigned long long mine = held[at];
                    const unsigned long long other =
                        __shfl_xor_sync(0xffffffffu, mine, stride);
                    const unsigned long long high = mine > other ? mine : other;
                    const unsigned long long low = mine > other ? other : mine;
                    held[at] = (descending == mine_lower) ? high : low;
                }
            }
        }
    }
#pragma unroll
    for (int at = 0; at < 16; ++at) {
        keys[at * warp_size + lane] = held[at];
    }
}

/// Merges one bounded score group into the running per-row partial top-k.
///
/// The streaming indexer holds at most `capacity` score columns per row; this
/// kernel selects the group's top `block_topk` blocks from those columns and
/// merges them with the partial keys the previous groups left behind. Both
/// sides are packed keys with the *absolute* block index in their low word, so
/// the merged order is score descending with ties to the higher block index —
/// the order `torch.topk` produces over the whole context.
///
/// The merge is exact: the global top-k of a union of groups is contained in
/// the union of each group's top-k, so merging one group at a time loses
/// nothing and the score buffer never grows with the context.
///
/// **The last group also expands** when `selected` is not null: the token list
/// `indexer_expand` writes from the same merged keys, in this block, out of the
/// shared tile the merge just wrote to `partial`. One launch for the last
/// group's merge and the expansion, and the same words either way.
extern "C" __global__ void indexer_group_topk(
    const float* scores,
    const int* positions,
    unsigned long long* partial,
    int rows,
    int capacity,
    int first_block,
    int group_blocks,
    int ratio,
    int block_topk,
    int* selected,
    int slots) {
    __shared__ int histogram[radix_bins];
    __shared__ unsigned long long group_keys[select_topk_max];
    __shared__ unsigned long long merged[merge_keys_max];
    __shared__ int cursor[2];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= rows) {
        return;
    }
    const int visible = positions[row] + 1;
    const int complete = visible / ratio;
    int visible_in_group = complete - first_block;
    if (visible_in_group < 0) {
        visible_in_group = 0;
    }
    if (visible_in_group > group_blocks) {
        visible_in_group = group_blocks;
    }
    const int take = visible_in_group < block_topk
        ? visible_in_group
        : block_topk;
    if (take > 0) {
        select_topk_keys(
            scores + static_cast<long long>(row) * capacity,
            visible_in_group,
            take,
            first_block,
            histogram,
            group_keys,
            cursor);
    }

    for (int slot = tid; slot < block_topk; slot += blockDim.x) {
        // The first group has no running partial yet; zeros are the padding key
        // that sorts below every real one, so no separate clear is needed.
        merged[slot] = first_block == 0
            ? 0ull
            : partial[static_cast<long long>(row) * block_topk + slot];
    }
    // The group's keys are already sorted descending, so lay them out
    // ascending at the tail and leave the padding zeros between the two runs.
    // The result decreases to the padding floor and then rises: a bitonic
    // sequence, which the log2 merge sorts for a tenth of the stages a full
    // sort would need.
    for (int slot = tid; slot < take; slot += blockDim.x) {
        merged[merge_keys_max - take + slot] = group_keys[take - 1 - slot];
    }
    for (int slot = block_topk + tid; slot < merge_keys_max - take;
         slot += blockDim.x) {
        merged[slot] = 0;
    }
    __syncthreads();
    bitonic_merge_descending(merged, merge_keys_max);

    for (int slot = tid; slot < block_topk; slot += blockDim.x) {
        partial[static_cast<long long>(row) * block_topk + slot] = merged[slot];
    }
    if (selected == nullptr) {
        return;
    }
    // `indexer_expand`'s body over the keys this launch merged: the same
    // `merged[item] - key_offset` word it reads back out of `partial`, the
    // same `-1` fill, the same block slots and the same incomplete tail.
    __syncthreads();
    const int tail = visible - complete * ratio;
    const int keep = complete < block_topk ? complete : block_topk;
    int* out = selected + static_cast<long long>(row) * slots;
    for (int slot = tid; slot < slots; slot += blockDim.x) {
        out[slot] = -1;
    }
    __syncthreads();
    const int block_slots = keep * ratio;
    for (int slot = tid; slot < block_slots; slot += blockDim.x) {
        const int item = slot / ratio;
        const unsigned long long key = merged[item] - key_offset;
        const int block = static_cast<int>(key & 0xffffffffull);
        out[slot] = block * ratio + (slot % ratio);
    }
    for (int item = tid; item < tail; item += blockDim.x) {
        out[block_slots + item] = complete * ratio + item;
    }
}

/// Merges one bounded score group into the running per-row partial top-k, one
/// histogram pass over the score row instead of one a digit.
///
/// Same selection, same order, same merge as `indexer_group_topk`; the difference
/// is how the group's top-k is found. The shipped radix re-scans the whole row
/// for every 8-bit digit (four digits plus one collect, 65 us a launch at the
/// recorded 13,312 blocks) and sorts its survivors with 45 barriers (59 us). Here
/// one 11-bit digit over the score resolves the boundary group, a second pass
/// compacts that group - 470 keys on average, 983 at worst - into shared memory,
/// the remaining digits run over that buffer, and the sort is one warp's register
/// network. The eight-digit radix is kept as the fallback for a boundary group
/// that does not fit (`compact_capacity`), which on the recorded rows is none.
extern "C" __global__ void __launch_bounds__(compact_threads, 1)
indexer_group_topk_compact(
    const float* scores,
    const int* positions,
    unsigned long long* partial,
    int rows,
    int capacity,
    int first_block,
    int group_blocks,
    int ratio,
    int block_topk) {
    __shared__ int histogram[compact_digit_bins];
    __shared__ unsigned long long candidates[compact_capacity];
    __shared__ unsigned long long group_keys[select_topk_max];
    __shared__ unsigned long long merged[merge_keys_max];
    __shared__ int cursor[2];
    __shared__ int counts[2];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= rows) {
        return;
    }
    const int visible = positions[row] + 1;
    const int complete = visible / ratio;
    int visible_in_group = complete - first_block;
    if (visible_in_group < 0) {
        visible_in_group = 0;
    }
    if (visible_in_group > group_blocks) {
        visible_in_group = group_blocks;
    }
    const int take = visible_in_group < block_topk
        ? visible_in_group
        : block_topk;
    const float* row_scores = scores + static_cast<long long>(row) * capacity;
    int compacted = 0;
    if (take > 0) {
        unsigned long long prefix = 0;
        int cut = 0;
        int all_taken = 0;
        const int rank = compact_resolve(
            row_scores,
            nullptr,
            visible_in_group,
            first_block,
            take,
            compact_digit_top,
            &prefix,
            1,
            &cut,
            &all_taken,
            histogram,
            cursor);

        // One pass writes the survivors the group has already settled into
        // `group_keys` and the boundary group into the candidate buffer, which
        // is what makes the remaining digits free of the score row.
        if (tid == 0) {
            counts[0] = 0;
            counts[1] = 0;
        }
        __syncthreads();
        const unsigned long long boundary = prefix >> cut;
        for (int at = tid; at < visible_in_group; at += blockDim.x) {
            const unsigned long long key =
                select_key(row_scores[at], first_block + at);
            const unsigned long long seen = key >> cut;
            if (seen > boundary) {
                const int slot = atomicAdd(&counts[0], 1);
                if (slot < select_topk_max) {
                    group_keys[slot] = key + key_offset;
                }
            } else if (seen == boundary) {
                const int slot = atomicAdd(&counts[1], 1);
                if (slot < compact_capacity) {
                    candidates[slot] = key;
                }
            }
        }
        __syncthreads();
        const int held = counts[1];
        compacted = held <= compact_capacity;
        if (!compacted) {
            // A boundary group larger than the candidate buffer is the one shape
            // this form cannot finish in shared memory; the eight-digit radix
            // selects the row into `group_keys` already sorted instead.
            select_topk_keys(
                row_scores,
                visible_in_group,
                take,
                first_block,
                histogram,
                group_keys,
                cursor);
        } else if (rank > 0) {
            unsigned long long inner = prefix;
            int inner_cut = cut;
            if (!all_taken) {
                compact_resolve(
                    nullptr,
                    candidates,
                    held,
                    0,
                    rank,
                    cut,
                    &inner,
                    0,
                    &inner_cut,
                    &all_taken,
                    histogram,
                    cursor);
            }
            if (tid == 0) {
                cursor[0] = counts[0];
            }
            __syncthreads();
            for (int at = tid; at < held; at += blockDim.x) {
                if (candidates[at] >= inner) {
                    const int slot = atomicAdd(&cursor[0], 1);
                    if (slot < select_topk_max) {
                        group_keys[slot] = candidates[at] + key_offset;
                    }
                }
            }
            __syncthreads();
        }
    }

    for (int slot = tid; slot < block_topk; slot += blockDim.x) {
        merged[slot] = first_block == 0
            ? 0ull
            : partial[static_cast<long long>(row) * block_topk + slot];
    }
    if (take > 0 && compacted != 0) {
        for (int slot = take + tid; slot < select_topk_max; slot += blockDim.x) {
            group_keys[slot] = 0ull;
        }
        __syncthreads();
        sort_survivors(group_keys);
        __syncthreads();
    }
    for (int slot = tid; slot < take; slot += blockDim.x) {
        merged[merge_keys_max - take + slot] = group_keys[take - 1 - slot];
    }
    for (int slot = block_topk + tid; slot < merge_keys_max - take;
         slot += blockDim.x) {
        merged[slot] = 0;
    }
    __syncthreads();
    bitonic_merge_descending(merged, merge_keys_max);

    for (int slot = tid; slot < block_topk; slot += blockDim.x) {
        partial[static_cast<long long>(row) * block_topk + slot] = merged[slot];
    }
}

/// Expands the merged partial top-k into the token list the attention kernels
/// consume: `ratio` tokens per selected block, then the incomplete tail.
extern "C" __global__ void indexer_expand(
    const unsigned long long* partial,
    const int* positions,
    int* selected,
    int rows,
    int slots,
    int ratio,
    int block_topk) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= rows) {
        return;
    }
    const int visible = positions[row] + 1;
    const int complete = visible / ratio;
    const int tail = visible - complete * ratio;
    const int take = complete < block_topk ? complete : block_topk;
    int* out = selected + static_cast<long long>(row) * slots;
    for (int slot = tid; slot < slots; slot += blockDim.x) {
        out[slot] = -1;
    }
    __syncthreads();

    const int block_slots = take * ratio;
    for (int slot = tid; slot < block_slots; slot += blockDim.x) {
        const int item = slot / ratio;
        const unsigned long long key =
            partial[static_cast<long long>(row) * block_topk + item] - key_offset;
        const int block = static_cast<int>(key & 0xffffffffull);
        out[slot] = block * ratio + (slot % ratio);
    }
    for (int item = tid; item < tail; item += blockDim.x) {
        out[block_slots + item] = complete * ratio + item;
    }
}

/// Streaming-softmax attention for one query head of one prefill row.
///
/// One warp per head: lane `lane` owns `pair_width` dims of every 64-dim pass,
/// keeps the query and the accumulator in registers, and folds each gathered
/// row in with the online softmax update. Rows are dense; the only per-row tests
/// are the causal one against the query's own position, a row past `horizon`
/// (the chunk's last query) counted as a violation, and the optional per-row
/// selection bitmap, which is what keeps a shared union gather exactly QSA.
///
/// The query is bf16 and the output is bf16 under both KV arms; only the two
/// gathered operands are read at the cache's dtype.
template <bool kFp16>
__device__ __forceinline__ void attend_head_streaming(
    const __nv_bfloat16* query,
    const kv_element<kFp16>* gathered_k,
    const kv_element<kFp16>* gathered_v,
    const int* gather_index,
    __nv_bfloat16* out,
    int count,
    int position,
    int horizon,
    int kv_head,
    int kv_heads,
    int passes,
    int head_dim,
    int lane,
    float scale,
    const unsigned int* row_mask,
    int mask_words,
    int* violations) {
    float2 query_registers[lane_passes_max];
    float2 accumulator[lane_passes_max];
#pragma unroll
    for (int pass = 0; pass < lane_passes_max; ++pass) {
        query_registers[pass] = make_float2(0.0f, 0.0f);
        accumulator[pass] = make_float2(0.0f, 0.0f);
    }
#pragma unroll
    for (int pass = 0; pass < lane_passes_max; ++pass) {
        if (pass < passes) {
            const int dim = lane_dim(pass, lane);
            if (dim + 1 < head_dim) {
                query_registers[pass] = load_bf16_pair(query, dim);
            }
        }
    }

    const int row_stride = kv_heads * head_dim;
    const int head_offset = kv_head * head_dim;
    float running_max = negative_infinity;
    float running_sum = 0.0f;
    for (int slot = 0; slot < count; ++slot) {
        const int key_index = gather_index[slot];
        if (key_index < 0) {
            continue;
        }
        if (key_index > position) {
            if (key_index > horizon && violations != nullptr && lane == 0) {
                atomicAdd(violations, 1);
            }
            continue;
        }
        if (row_mask != nullptr &&
            ((row_mask[slot / 32] >> (slot % 32)) & 1u) == 0u) {
            continue;
        }
        const long long row = static_cast<long long>(slot) * row_stride + head_offset;
        float partial = 0.0f;
#pragma unroll
        for (int pass = 0; pass < lane_passes_max; ++pass) {
            if (pass < passes) {
                const int dim = lane_dim(pass, lane);
                if (dim + 1 < head_dim) {
                    const float2 key = load_kv_pair<kFp16>(gathered_k + row, dim);
                    partial += query_registers[pass].x * key.x +
                        query_registers[pass].y * key.y;
                }
            }
        }
        const float score = warp_sum(partial) * scale;
        if (score > running_max) {
            const float correction = expf(running_max - score);
            running_sum *= correction;
#pragma unroll
            for (int pass = 0; pass < lane_passes_max; ++pass) {
                accumulator[pass].x *= correction;
                accumulator[pass].y *= correction;
            }
            running_max = score;
        }
        const float weight = expf(score - running_max);
        running_sum += weight;
#pragma unroll
        for (int pass = 0; pass < lane_passes_max; ++pass) {
            if (pass < passes) {
                const int dim = lane_dim(pass, lane);
                if (dim + 1 < head_dim) {
                    const float2 value = load_kv_pair<kFp16>(gathered_v + row, dim);
                    accumulator[pass].x += weight * value.x;
                    accumulator[pass].y += weight * value.y;
                }
            }
        }
    }

    const float inverse = running_sum > 0.0f ? 1.0f / running_sum : 0.0f;
#pragma unroll
    for (int pass = 0; pass < lane_passes_max; ++pass) {
        if (pass < passes) {
            const int dim = lane_dim(pass, lane);
            if (dim + 1 < head_dim) {
                store_bf16_pair(
                    out,
                    dim,
                    make_float2(
                        accumulator[pass].x * inverse,
                        accumulator[pass].y * inverse));
            }
        }
    }
}

/// Dense prefill attention: `rows` queries over one gathered working set.
///
/// Grid: (ceil(heads / prefill_warps), rows); block: one warp per q head.
/// The working set is shared by the whole block, which is what the design's
/// union gather produces; each query is masked causally from its own position.
template <bool kFp16>
__device__ __forceinline__ void attn_prefill_entry(
    const __nv_bfloat16* queries,
    const kv_element<kFp16>* gathered_k,
    const kv_element<kFp16>* gathered_v,
    const int* gather_index,
    const int* positions,
    __nv_bfloat16* out,
    int rows,
    int heads,
    int kv_heads,
    int head_dim,
    int count,
    int passes,
    float scale,
    const unsigned int* selection_mask,
    int* violations) {
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const int row = blockIdx.y;
    const int head = blockIdx.x * prefill_warps + warp;
    if (row >= rows || head >= heads || warp >= prefill_warps) {
        return;
    }
    const int group = heads / kv_heads;
    const long long query_offset =
        (static_cast<long long>(row) * heads + head) * head_dim;
    // Rows are ascending, so the last one is the chunk's causal horizon: a
    // selection may legitimately reach past an earlier row of the same chunk
    // (the union gather), never past the chunk.
    const int horizon = positions[rows - 1];
    const int mask_words = (count + 31) / 32;
    const unsigned int* row_mask = selection_mask != nullptr
        ? selection_mask + static_cast<long long>(row) * mask_words
        : nullptr;
    // Only the first head of a row tallies a violation: the counter then counts
    // gathered rows, not head instances of them.
    attend_head_streaming<kFp16>(
        queries + query_offset,
        gathered_k,
        gathered_v,
        gather_index,
        out + query_offset,
        count,
        positions[row],
        horizon,
        head / group,
        kv_heads,
        passes,
        head_dim,
        lane,
        scale,
        row_mask,
        mask_words,
        head == 0 ? violations : nullptr);
}

/// The head dim the single-row decode kernel is compiled for.
///
/// `head_dim == 256` is the production geometry: four warp passes of 64 dims,
/// sixteen dims a lane. It is a template parameter rather than a launch
/// argument because the runtime form is what made the decode row slow: the
/// per-pass `pass < passes` and `dim + 1 < head_dim` guards stop nvcc from
/// hoisting the loads of a slot above the previous slot's softmax, and the
/// bench prices that at 1,449.8 us against 809.1 us at rows == 1, count 2,049
/// (`tools/bench/attention_decode_row.cu`).
constexpr int decode_row_head_dim = 256;
constexpr int decode_row_passes = decode_row_head_dim / dims_per_warp_pass;
static_assert(decode_row_passes * dims_per_warp_pass == decode_row_head_dim,
              "the decode row's passes must cover its head dim");

/// The single query row's streaming softmax, specialised for one head dim: the
/// arithmetic of `attend_head_streaming` in the same slot order with the same
/// `warp_sum` tree and the same online max/rescale sequence, so its output is
/// byte-identical to the shipped kernel (asserted in `attention.zig`).
///
/// Two things differ, and neither reorders a value:
///
/// * the pass count and the dims per lane are compile-time, so the four K and
///   four V loads of a slot are one block of independent loads instead of four
///   guarded steps;
/// * a slot's V loads and the **next** slot's index, K loads and dot product
///   are issued before the current slot's softmax update. Neither depends on
///   `running_max`, so the in-order warp has 800-cycle memory latency to hide
///   behind the `expf` and the accumulator FMAs it would otherwise stall on.
///
/// The one warp per head is still the limit: at 809 us a launch for 2,049 keys
/// the chain is a memory round trip a key, and only splitting the key list
/// across warps (`attn_decode`, 49.4 us) shortens it - at the cost of a
/// different reduction, which is why that one is not the shipped decode path.
template <bool kFp16>
__device__ __forceinline__ void attend_head_decode_row(
    const __nv_bfloat16* query,
    const kv_element<kFp16>* gathered_k,
    const kv_element<kFp16>* gathered_v,
    const int* gather_index,
    __nv_bfloat16* out,
    int count,
    int position,
    int horizon,
    int kv_head,
    int kv_heads,
    int lane,
    float scale,
    int* violations) {
    float2 query_registers[decode_row_passes];
    float2 accumulator[decode_row_passes];
#pragma unroll
    for (int pass = 0; pass < decode_row_passes; ++pass) {
        query_registers[pass] = make_float2(0.0f, 0.0f);
        accumulator[pass] = make_float2(0.0f, 0.0f);
        query_registers[pass] = load_bf16_pair(query, lane_dim(pass, lane));
    }

    const int row_stride = kv_heads * decode_row_head_dim;
    const int head_offset = kv_head * decode_row_head_dim;
    float running_max = negative_infinity;
    float running_sum = 0.0f;

    // A slot's index, K row and dot product: everything that does not read the
    // online softmax state. A slot the query may not see scores -inf, which the
    // update below skips exactly as the shipped `continue`s do.
    auto score_slot = [&](int slot) -> float {
        const int key_index = gather_index[slot];
        if (key_index < 0 || key_index > position) {
            if (key_index > position && key_index > horizon && violations != nullptr &&
                lane == 0) {
                atomicAdd(violations, 1);
            }
            return negative_infinity;
        }
        const long long row =
            static_cast<long long>(slot) * row_stride + head_offset;
        float partial = 0.0f;
#pragma unroll
        for (int pass = 0; pass < decode_row_passes; ++pass) {
            const int dim = lane_dim(pass, lane);
            const float2 key = load_kv_pair<kFp16>(gathered_k + row, dim);
            partial += query_registers[pass].x * key.x +
                query_registers[pass].y * key.y;
        }
        return warp_sum(partial) * scale;
    };

    // One scored slot folded in: the shipped V read, the rescale, the weight and
    // the accumulation, in that order.
    auto fold_slot = [&](int slot, float score) -> void {
        if (score == negative_infinity) {
            return;
        }
        const long long row =
            static_cast<long long>(slot) * row_stride + head_offset;
        float2 value[decode_row_passes];
#pragma unroll
        for (int pass = 0; pass < decode_row_passes; ++pass) {
            value[pass] = load_kv_pair<kFp16>(
                gathered_v + row, lane_dim(pass, lane));
        }
        if (score > running_max) {
            const float correction = expf(running_max - score);
            running_sum *= correction;
#pragma unroll
            for (int pass = 0; pass < decode_row_passes; ++pass) {
                accumulator[pass].x *= correction;
                accumulator[pass].y *= correction;
            }
            running_max = score;
        }
        const float weight = expf(score - running_max);
        running_sum += weight;
#pragma unroll
        for (int pass = 0; pass < decode_row_passes; ++pass) {
            accumulator[pass].x += weight * value[pass].x;
            accumulator[pass].y += weight * value[pass].y;
        }
    };

    float score = count > 0 ? score_slot(0) : negative_infinity;
    for (int slot = 0; slot < count; ++slot) {
        const float next_score =
            slot + 1 < count ? score_slot(slot + 1) : negative_infinity;
        fold_slot(slot, score);
        score = next_score;
    }

    const float inverse = running_sum > 0.0f ? 1.0f / running_sum : 0.0f;
#pragma unroll
    for (int pass = 0; pass < decode_row_passes; ++pass) {
        store_bf16_pair(
            out,
            lane_dim(pass, lane),
            make_float2(
                accumulator[pass].x * inverse,
                accumulator[pass].y * inverse));
    }
}

/// Grid: (ceil(heads / prefill_warps), 1); block: `prefill_warps` warps. One
/// warp per query head, one query row over its own gathered key list.
template <bool kFp16>
__device__ __forceinline__ void attn_prefill_row_entry(
    const __nv_bfloat16* queries,
    const kv_element<kFp16>* gathered_k,
    const kv_element<kFp16>* gathered_v,
    const int* gather_index,
    const int* positions,
    __nv_bfloat16* out,
    int heads,
    int kv_heads,
    int count,
    float scale,
    int* violations) {
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const int head = blockIdx.x * prefill_warps + warp;
    if (head >= heads || warp >= prefill_warps) {
        return;
    }
    const int group = heads / kv_heads;
    const int horizon = positions[0];
    const long long query_offset =
        static_cast<long long>(head) * decode_row_head_dim;
    attend_head_decode_row<kFp16>(
        queries + query_offset,
        gathered_k,
        gathered_v,
        gather_index,
        out + query_offset,
        count,
        positions[0],
        horizon,
        head / group,
        kv_heads,
        lane,
        scale,
        head == 0 ? violations : nullptr);
}

/// The single-row decode's **scored** form: the block scores residue classes of
/// the selection into shared memory with the streaming kernel's dot product,
/// then `decode_row_passes` warps fold that list in slot order with the
/// streaming kernel's online softmax, one warp per `lane_dim` pass.
///
/// Every value is the streaming kernel's: the dot product is the same per-pass
/// `float2` pairs in the same pass order summed by the same `warp_sum` tree and
/// scaled once, and each folded dim sees the same `correction` / `weight` /
/// accumulate sequence in the same slot order (`accumulator = accumulator *
/// correction; accumulator += weight * value`). Only the *warp* that executes a
/// score differs, so the output is byte-identical to `attn_prefill_row`'s and a
/// test in `attention.zig` asserts it rather than this comment.
///
/// The pass constants are `attend_head_decode_row`'s (`decode_row_head_dim`,
/// four passes), so the lane a warp folds is the lane it scored.
template <bool kFp16>
__device__ __forceinline__ void attn_prefill_row_fold_entry(
    const __nv_bfloat16* queries,
    const kv_element<kFp16>* gathered_k,
    const kv_element<kFp16>* gathered_v,
    const int* gather_index,
    const int* positions,
    __nv_bfloat16* out,
    int heads,
    int kv_heads,
    int count,
    float scale,
    int* violations) {
    static_assert(decode_row_passes <= row_fold_warps,
                  "the fold warps must be inside the block");
    __shared__ float scores[selected_slots_max];
    __shared__ int dropped_by_class[row_fold_warps];

    const int head = blockIdx.x;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    if (head >= heads || warp >= row_fold_warps || count > selected_slots_max ||
        count <= 0) {
        return;
    }
    const int group = heads / kv_heads;
    const int row_stride = kv_heads * decode_row_head_dim;
    const int head_offset = (head / group) * decode_row_head_dim;
    // One query row, so the launch's causal horizon is its own position
    // (`position == horizon` in `attend_head_decode_row`): a slot past it is the
    // only violation a row can report, and the slot is skipped by both kernels.
    const int position = positions[0];

    float2 query_registers[decode_row_passes];
#pragma unroll
    for (int pass = 0; pass < decode_row_passes; ++pass) {
        query_registers[pass] =
            load_bf16_pair(queries + head * decode_row_head_dim, lane_dim(pass, lane));
    }

    // Phase one: residue classes of the selection, one warp a class.
    int dropped = 0;
    for (int slot = warp; slot < count; slot += row_fold_warps) {
        const int key_index = gather_index[slot];
        const bool masked = key_index < 0 || key_index > position;
        if (key_index > position && lane == 0) dropped += 1;
        const long long row =
            static_cast<long long>(slot) * row_stride + head_offset;
        float partial = 0.0f;
#pragma unroll
        for (int pass = 0; pass < decode_row_passes; ++pass) {
            const int dim = lane_dim(pass, lane);
            const float2 key = load_kv_pair<kFp16>(gathered_k + row, dim);
            partial += query_registers[pass].x * key.x +
                query_registers[pass].y * key.y;
        }
        const float score = warp_sum(partial) * scale;
        if (lane == 0) scores[slot] = masked ? negative_infinity : score;
    }
    // The streaming kernel counts a gathered row past the query once per head
    // instance, and head 0 is the instance that reports it. The same rule here,
    // with each residue class's count published once and summed by one thread,
    // so the counter does not depend on the warp a slot landed in.
    if (lane == 0) dropped_by_class[warp] = dropped;
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0 && violations != nullptr) {
        int total = 0;
        for (int residue = 0; residue < row_fold_warps; ++residue) {
            total += dropped_by_class[residue];
        }
        if (total > 0) atomicAdd(violations, total);
    }

    // Phase two: warps `0 .. decode_row_passes - 1` fold their pass's dims in
    // slot order - the streaming kernel's own sequence, one dim pair a lane.
    if (warp < decode_row_passes) {
        const int pass = warp;
        float2 accumulator = make_float2(0.0f, 0.0f);
        float running_max = negative_infinity;
        float running_sum = 0.0f;
        // Unrolling lets the compiler hoist a slot's score read and its V load
        // above the previous slot's update, which is what hides the latency;
        // the accumulator's dependence keeps the fold in slot order.
#pragma unroll 4
        for (int slot = 0; slot < count; ++slot) {
            const float score = scores[slot];
            if (score == negative_infinity) continue;
            const long long row =
                static_cast<long long>(slot) * row_stride + head_offset;
            const float2 value =
                load_kv_pair<kFp16>(gathered_v + row, lane_dim(pass, lane));
            if (score > running_max) {
                const float correction = expf(running_max - score);
                running_sum *= correction;
                accumulator.x *= correction;
                accumulator.y *= correction;
                running_max = score;
            }
            const float weight = expf(score - running_max);
            running_sum += weight;
            accumulator.x += weight * value.x;
            accumulator.y += weight * value.y;
        }
        const float inverse = running_sum > 0.0f ? 1.0f / running_sum : 0.0f;
        store_bf16_pair(
            out + head * decode_row_head_dim,
            lane_dim(pass, lane),
            make_float2(accumulator.x * inverse, accumulator.y * inverse));
    }
}

/// The single-row decode launch (see `attend_head_decode_row`).
extern "C" __global__ void attn_prefill_row(
    const __nv_bfloat16* queries,
    const __nv_bfloat16* gathered_k,
    const __nv_bfloat16* gathered_v,
    const int* gather_index,
    const int* positions,
    __nv_bfloat16* out,
    int heads,
    int kv_heads,
    int count,
    float scale,
    int* violations) {
    attn_prefill_row_entry<false>(
        queries, gathered_k, gathered_v, gather_index, positions, out, heads,
        kv_heads, count, scale, violations);
}

/// The same launch with the gathered K/V in the fp16 KV cache's dtype.
extern "C" __global__ void attn_prefill_row_f16(
    const __nv_bfloat16* queries,
    const __half* gathered_k,
    const __half* gathered_v,
    const int* gather_index,
    const int* positions,
    __nv_bfloat16* out,
    int heads,
    int kv_heads,
    int count,
    float scale,
    int* violations) {
    attn_prefill_row_entry<true>(
        queries, gathered_k, gathered_v, gather_index, positions, out, heads,
        kv_heads, count, scale, violations);
}

/// The scored form of the single-row decode launch (see
/// `attn_prefill_row_fold_entry`). Grid: (heads, 1); block: `row_fold_warps`
/// warps, one query head a block.
extern "C" __global__ void attn_prefill_row_fold(
    const __nv_bfloat16* queries,
    const __nv_bfloat16* gathered_k,
    const __nv_bfloat16* gathered_v,
    const int* gather_index,
    const int* positions,
    __nv_bfloat16* out,
    int heads,
    int kv_heads,
    int count,
    float scale,
    int* violations) {
    attn_prefill_row_fold_entry<false>(
        queries, gathered_k, gathered_v, gather_index, positions, out, heads,
        kv_heads, count, scale, violations);
}

/// The same launch with the gathered K/V in the fp16 KV cache's dtype.
extern "C" __global__ void attn_prefill_row_fold_f16(
    const __nv_bfloat16* queries,
    const __half* gathered_k,
    const __half* gathered_v,
    const int* gather_index,
    const int* positions,
    __nv_bfloat16* out,
    int heads,
    int kv_heads,
    int count,
    float scale,
    int* violations) {
    attn_prefill_row_fold_entry<true>(
        queries, gathered_k, gathered_v, gather_index, positions, out, heads,
        kv_heads, count, scale, violations);
}

extern "C" __global__ void attn_prefill(
    const __nv_bfloat16* queries,
    const __nv_bfloat16* gathered_k,
    const __nv_bfloat16* gathered_v,
    const int* gather_index,
    const int* positions,
    __nv_bfloat16* out,
    int rows,
    int heads,
    int kv_heads,
    int head_dim,
    int count,
    int passes,
    float scale,
    const unsigned int* selection_mask,
    int* violations) {
    attn_prefill_entry<false>(
        queries, gathered_k, gathered_v, gather_index, positions, out, rows,
        heads, kv_heads, head_dim, count, passes, scale, selection_mask,
        violations);
}

/// The same launch with the gathered K/V in the fp16 KV cache's dtype.
extern "C" __global__ void attn_prefill_f16(
    const __nv_bfloat16* queries,
    const __half* gathered_k,
    const __half* gathered_v,
    const int* gather_index,
    const int* positions,
    __nv_bfloat16* out,
    int rows,
    int heads,
    int kv_heads,
    int head_dim,
    int count,
    int passes,
    float scale,
    const unsigned int* selection_mask,
    int* violations) {
    attn_prefill_entry<true>(
        queries, gathered_k, gathered_v, gather_index, positions, out, rows,
        heads, kv_heads, head_dim, count, passes, scale, selection_mask,
        violations);
}

/// Tensor-core prefill attention: one CTA per (head, 16 query rows).
///
/// The arithmetic is `Q K^T` and `P V` for a 16-row m-tile; four warps split the
/// 64-key tile for the first and the output dims for the second, so both
/// products use every warp. Q and K are read straight from the gathered
/// working set in MMA fragment order (K's row-major layout *is* the col-major B
/// fragment), V is staged into shared memory and read with `ldmatrix.trans`,
/// and P is written to shared memory as bf16 between the two products.
///
/// Exact QSA needs a per-row mask over a union gather: `selection_mask` is
/// `[rows, ceil(count / 32)]` u32 bits, bit `slot` set when the row selected the
/// gathered row. A row past the query, a `-1` gather slot, a slot past `count`
/// and a cleared bit all score `-inf`; the union gather itself is untouched.
/// `selection_mask == nullptr` keeps the causal-only mask.
///
/// **`tile_slots` gives a block its own key list, in one shared gather.** A block
/// scores the keys *its* sixteen rows selected — about **6,275** of the **7,846**
/// keys a thirty-two-row batch selects together — and the other 1,571 are exact
/// zeros in its softmax (`exp(-inf)`). `tile_slots[blockIdx.y * tile_stride ..]`
/// is that tile's list of slots into the same gather, ascending and padded with
/// `-1`; `tile_stride == 0` iterates the gather's own slots in order, which is
/// the older shape the nesting batch still uses and the one a shape change is
/// measured against.
///
/// **The list, not a copy of it.** Giving every m-tile its own gathered segment
/// instead measured 0.873 ms per 48-row launch against 0.666 ms for the list at
/// the same per-block work: three segments is 38.6 MB of keys live at once
/// against 12.9 MB, and the L2 that hides the 12 heads a KV head feeds stops
/// holding it (`tools/bench/attention_shape.cu --per-tile` against the same arm
/// without it). The gather stays one buffer, one launch and `count` rows.
///
/// The head dim must be a multiple of 32 and at most 256; `prefill` falls back
/// to `attn_prefill` otherwise. `head_dim <= 256` keeps the V tile in the 48 KB
/// static shared-memory budget.
/// Stages one warp's 16 keys of one k-step of K into its ring buffer: 16 keys
/// x 16 dims x 2 B = 512 B, one 16-byte async copy per lane, so two lanes serve
/// one key (8 halfs each).
/// The shared gather's slot of one compacted key position, or `position` itself
/// when the launch iterates the gather's own order. A negative entry is a key
/// list's padding: it names no key.
/// The shared gather's slot of one compacted key position, or `position` itself
/// when the launch iterates the gather's own order. A negative entry is a key
/// list's padding: it names no key.
template <bool kLists>
__device__ __forceinline__ int listed_slot(
    const int* tile_slots,
    long long list_base,
    int position) {
    if constexpr (kLists) {
        return tile_slots[list_base + position];
    } else {
        return position;
    }
}

/// `slot` is this lane's key, already resolved through the tile's key list: it is
/// the same key for all `k_steps` of the tile, so resolving it once outside the
/// step loop is what keeps the list out of the ring's address chain. Left inside,
/// the list's load sits between the ring's issue and its `cp.async` sixteen times
/// a tile and measured 57 % of the kernel.
template <bool kFp16>
__device__ __forceinline__ void stage_k_slice(
    kv_element<kFp16>* plane,
    const kv_element<kFp16>* gathered_k,
    long long key_stride,
    int head_offset,
    int slot,
    int step,
    int lane) {
    // Two lanes stage each key, 16 B apiece: the widest copy `cp.async.cg` has.
    // At eight warps a warp owns eight keys, so lanes 16-31 own none and stage
    // nothing. That half-idle warp was measured against the alternative that
    // keeps every lane busy - an 8 B `cp.async.ca` per lane, four lanes a key -
    // and the narrow copy is 7 % slower (0.896 against 0.815 ms a launch at the
    // engine's shape), so the idle half-warp is the cheaper trade.
    //
    // The copy moves bytes and nothing else, so it is the same instruction under
    // either KV arm; the destination is read back by `ldmatrix`, also as bytes,
    // and it is the `mma` that has to know the dtype.
    const int local_key = lane / 2;
    if (local_key >= mma_keys_per_warp) {
        return;
    }
    const int dim = step * mma_k + (lane % 2) * 8;
    const kv_element<kFp16>* source =
        gathered_k + slot * key_stride + head_offset + dim;
    kv_element<kFp16>* target = plane + local_key * (mma_k + 8) + (lane % 2) * 8;
    copy_async_16(target, source);
}

/// The prefill body, compiled once per shape: `kLists` false iterates the
/// gather's own order and is the launch `attendBatch` makes inside the nesting
/// window, true iterates the block's key list and is every launch past it.
///
/// **Two entry points, not one runtime flag.** The flag costs the other shape
/// 18.6 %: at 256 rows over 2,048 keys the shared launch is 1.1837 ms alone and
/// 1.4038 ms with the list branch compiled in, at identical `ptxas` counts (114
/// against 104 registers, no spills, 46,912 B of shared memory either way) - so
/// it is not occupancy but the code ptxas emits for the tile prologue, which is
/// where a key tile is staged. `kernels.attention`'s prefill ceiling (5.0
/// us/token at 256 rows) is measured on the shared shape, so the two are kept
/// apart rather than measured as one.
///
/// `kFp16` is the KV cache's dtype: the gathered K/V operands are read at it,
/// the query and the output stay bf16 either way.
template <bool kLists, bool kFp16>
__device__ __forceinline__ void attn_prefill_body(
    const __nv_bfloat16* queries,
    const kv_element<kFp16>* gathered_k,
    const kv_element<kFp16>* gathered_v,
    const int* gather_index,
    const int* positions,
    const unsigned int* selection_mask,
    __nv_bfloat16* out,
    int rows,
    int heads,
    int kv_heads,
    int head_dim,
    int count,
    float scale,
    int* violations,
    int tile_stride,
    const int* tile_slots) {
    __shared__ float tile_scores[mma_rows][mma_keys_per_tile];
    __shared__ __half tile_p[mma_rows][mma_p_row_elements];
    __shared__ __half v_tile[mma_keys_per_tile][mma_v_row_elements];
    // **The K ring: one warp's 16 keys of one k-step, two deep.** The QK loop
    // used to load 16 B of K from global and issue its `mma.sync` on the result,
    // sixteen times per key tile, so each step waited a full memory latency
    // before the tensor pipe could start: static counts put the MMA at 10.9 ms
    // of a 157 ms layer and the traffic at 15-84 ms, leaving latency as the bulk
    // of the time, and eight warps per SM cannot hide it. Software prefetch in
    // registers does not work - one step deep measured 5.9 % worse and four
    // spilled to a 128-byte stack frame at 173 registers - so the depth lives
    // here, where it cannot spill.
    //
    // **Per warp, not per CTA.** `cp.async.wait_group` is per thread, but a lane
    // consumes bytes another thread staged, so a CTA-wide ring would need a
    // `__syncthreads()` per k-step - and per-step CTA barriers are exactly what
    // cost the 16-key V slice 31 % of `qsa_attn`. Each warp stages only the 16
    // keys it scores, so `__syncwarp()` is the whole synchronisation.
    //
    // 4 warps x 2 buffers x 16 keys x (mma_k + 8) halfs x 2 B = 6,144 B, taking
    // the CTA from 40,768 to 46,912 B: still two CTAs per 100 KB SM.
    __shared__ kv_element<kFp16> k_ring[mma_warps][2][mma_keys_per_warp][mma_k + 8];
    __shared__ int tile_key[mma_keys_per_tile];
    __shared__ unsigned int tile_mask[mma_rows][2];
    __shared__ float row_position[mma_rows];
    __shared__ float running_sum[mma_rows];
    __shared__ float row_correction[mma_rows];

    const int tid = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    const int head = blockIdx.x;
    const int row_base = blockIdx.y * mma_rows;
    if (head >= heads || row_base >= rows) {
        return;
    }
    const int group = heads / kv_heads;
    const int kv_head = head / group;
    const int key_stride = kv_heads * head_dim;
    const int head_offset = kv_head * head_dim;
    // This block's own key list: its m-tile's slots into the shared gather, or
    // the gather's own order when the launch has no list.
    const long long list_base = kLists
        ? static_cast<long long>(blockIdx.y) * tile_stride
        : 0;
    const int held = kLists ? tile_stride : count;
    const int dim_tiles = (head_dim / mma_warps) / 8;
    const int dim_base = warp * (head_dim / mma_warps);
    const int k_steps = head_dim / mma_k;
    const int mask_words = (count + 31) / 32;

    for (int row = tid; row < mma_rows; row += blockDim.x) {
        const int global = row_base + row < rows ? row_base + row : rows - 1;
        row_position[row] = static_cast<float>(positions[global]);
        running_sum[row] = 0.0f;
        row_correction[row] = 0.0f;
    }
    // One CTA tallies the gathered rows past the chunk horizon, so the counter
    // counts every gathered row exactly once per launch, not once per head. It
    // reads the shared gather, which is the same rows whether or not the blocks
    // iterate it through their own lists.
    if (head == 0 && row_base == 0 && violations != nullptr) {
        const int horizon = positions[rows - 1];
        for (int slot = tid; slot < count; slot += blockDim.x) {
            if (gather_index[slot] > horizon) {
                atomicAdd(violations, 1);
            }
        }
    }
    __syncthreads();

    float accumulator[mma_dim_tiles][4];
#pragma unroll
    for (int tile = 0; tile < mma_dim_tiles; ++tile) {
        accumulator[tile][0] = 0.0f;
        accumulator[tile][1] = 0.0f;
        accumulator[tile][2] = 0.0f;
        accumulator[tile][3] = 0.0f;
    }

    // The online softmax state of this thread's query row. It lives in a
    // register across key tiles, so no other thread ever reads a stale copy and
    // no barrier is needed between the tile maximum and the weight.
    float row_max = negative_infinity;
    float row_total = 0.0f;

    const int tiles = (held + mma_keys_per_tile - 1) / mma_keys_per_tile;
    for (int tile = 0; tile < tiles; ++tile) {
        const int tile_first = tile * mma_keys_per_tile;
        for (int index = tid; index < mma_keys_per_tile; index += blockDim.x) {
            const int at = tile_first + index;
            const int listed = at < held
                ? listed_slot<kLists>(tile_slots, list_base, at)
                : -1;
            tile_key[index] = listed < 0 ? -1 : gather_index[listed];
        }
        if constexpr (kLists) {
            // The mask is the **shared** gather's, one bit per gathered row, so
            // this tile's compacted window has to be gathered out of it: bit
            // `item` of a row's 32-bit word is the bit of the slot this tile's
            // list names at that position. One `__ballot_sync` a (row, word)
            // pair lays the word in a single instruction - lane `item` reads its
            // own slot - where a per-thread loop over the 32 positions measured
            // **40 % of the kernel** (0.714 against 1.046 ms per 48-row launch at
            // the same per-block work).
            for (int pair = warp; pair < mma_rows * 2; pair += mma_warps) {
                const int local_row = pair / 2;
                const int word = pair % 2;
                const int global_row = row_base + local_row < rows
                    ? row_base + local_row
                    : rows - 1;
                unsigned int bit = 0u;
                if (selection_mask != nullptr) {
                    const int at = tile_first + word * 32 + lane;
                    if (at < held) {
                        const int listed = tile_slots[list_base + at];
                        if (listed >= 0) {
                            const unsigned int* row_mask = selection_mask +
                                static_cast<long long>(global_row) * mask_words;
                            bit = (row_mask[listed / 32] >> (listed % 32)) & 1u;
                        }
                    }
                }
                const unsigned int bits = __ballot_sync(0xffffffffu, bit != 0u);
                if (lane == 0) {
                    tile_mask[local_row][word] =
                        selection_mask != nullptr ? bits : 0xffffffffu;
                }
            }
        } else {
            for (int index = tid; index < mma_rows * 2; index += blockDim.x) {
                const int local_row = index / 2;
                const int word = index % 2;
                const int global_row = row_base + local_row < rows
                    ? row_base + local_row
                    : rows - 1;
                const int slot_word = tile * 2 + word;
                unsigned int bits = 0xffffffffu;
                if (selection_mask != nullptr) {
                    bits = slot_word < mask_words
                        ? selection_mask[static_cast<long long>(global_row) * mask_words + slot_word]
                        : 0u;
                }
                tile_mask[local_row][word] = bits;
            }
        }
        const int chunks = head_dim / 8;
        for (int index = tid; index < mma_keys_per_tile * chunks;
             index += blockDim.x) {
            const int key_index = index / chunks;
            const int dim = (index % chunks) * 8;
            const int at = tile_first + key_index;
            int slot = at < held ? listed_slot<kLists>(tile_slots, list_base, at) : -1;
            if (slot < 0) {
                slot = count - 1;
            }
            if (slot < 0) {
                slot = 0;
            }
            const kv_element<kFp16>* source = gathered_v +
                static_cast<long long>(slot) * key_stride + head_offset + dim;
            // fp16 for the PV tensor core; a bf16 value is exact in fp16 for
            // every normal magnitude, so this is a width change, not a
            // rounding of the operand. Under the fp16 KV arm the operand is
            // already fp16 and the copy is the same 16 bytes.
            __half* target = &v_tile[key_index][dim];
            if constexpr (kFp16) {
                *reinterpret_cast<uint4*>(target) =
                    *reinterpret_cast<const uint4*>(source);
            } else {
                const __nv_bfloat162 low =
                    *reinterpret_cast<const __nv_bfloat162*>(source);
                const __nv_bfloat162 high =
                    *reinterpret_cast<const __nv_bfloat162*>(source + 2);
                const __nv_bfloat162 low2 =
                    *reinterpret_cast<const __nv_bfloat162*>(source + 4);
                const __nv_bfloat162 high2 =
                    *reinterpret_cast<const __nv_bfloat162*>(source + 6);
                *reinterpret_cast<__half2*>(target) = __floats2half2_rn(
                    __low2float(low), __high2float(low));
                *reinterpret_cast<__half2*>(target + 2) = __floats2half2_rn(
                    __low2float(high), __high2float(high));
                *reinterpret_cast<__half2*>(target + 4) = __floats2half2_rn(
                    __low2float(low2), __high2float(low2));
                *reinterpret_cast<__half2*>(target + 6) = __floats2half2_rn(
                    __low2float(high2), __high2float(high2));
            }
        }

        // QK^T: warp `w` owns keys [w*mpw, w*mpw+mpw), `mma_key_tiles_per_warp`
        // 8-key n-tiles of the same 16 query rows. A fragments come from
        // registers holding the query rows; B fragments are K's row-major pairs,
        // which is exactly the col-major layout the instruction wants.
        float scores[mma_key_tiles_per_warp][4];
        scores[0][0] = 0.0f;
        scores[0][1] = 0.0f;
        scores[0][2] = 0.0f;
        scores[0][3] = 0.0f;
        if (mma_key_tiles_per_warp > 1) {
            scores[1][0] = 0.0f;
            scores[1][1] = 0.0f;
            scores[1][2] = 0.0f;
            scores[1][3] = 0.0f;
        }
        const int query_row0 = row_base + lane / 4 < rows ? row_base + lane / 4 : rows - 1;
        const int query_row1 = row_base + lane / 4 + 8 < rows ? row_base + lane / 4 + 8 : rows - 1;
        const __nv_bfloat16* query0 =
            queries + (static_cast<long long>(query_row0) * heads + head) * head_dim;
        const __nv_bfloat16* query1 =
            queries + (static_cast<long long>(query_row1) * heads + head) * head_dim;
        // This lane's key, resolved once for the tile: `stage_k_slice` stages it
        // on every k-step, and a key list would otherwise be re-read sixteen
        // times in the ring's address chain.
        const int stage_at = tile_first + warp * mma_keys_per_warp + lane / 2;
        int stage_slot = stage_at < held
            ? listed_slot<kLists>(tile_slots, list_base, stage_at)
            : -1;
        if (stage_slot < 0) {
            stage_slot = count - 1;
        }
        if (stage_slot < 0) {
            stage_slot = 0;
        }
        // The ring's prologue: this warp's 16 keys of k-step 0.
        stage_k_slice<kFp16>(
            &k_ring[warp][0][0][0], gathered_k, key_stride, head_offset,
            stage_slot, 0, lane);
        copy_async_commit();
        for (int step = 0; step < k_steps; ++step) {
            const int buffer = step & 1;
            // The previous iteration's lanes have finished reading this
            // buffer before it is written again.
            __syncwarp();
            if (step + 1 < k_steps) {
                stage_k_slice<kFp16>(
                    &k_ring[warp][buffer ^ 1][0][0], gathered_k, key_stride,
                    head_offset, stage_slot, step + 1, lane);
            }
            // Always a group, empty in the tail, so the count below is the
            // number of slices rather than the number of steps left.
            copy_async_commit();
            // At most one group outstanding: step's slice is complete and
            // step + 1's is still in flight.
            copy_async_wait<1>();
            __syncwarp();

            const int offset = 2 * (lane % 4);
            unsigned int a[4];
            a[0] = *reinterpret_cast<const unsigned int*>(
                query0 + step * mma_k + offset);
            a[1] = *reinterpret_cast<const unsigned int*>(
                query1 + step * mma_k + offset);
            a[2] = *reinterpret_cast<const unsigned int*>(
                query0 + step * mma_k + offset + 8);
            a[3] = *reinterpret_cast<const unsigned int*>(
                query1 + step * mma_k + offset + 8);
#pragma unroll
            for (int n_tile = 0; n_tile < mma_key_tiles_per_warp; ++n_tile) {
                // B's fragment puts key `n = lane / 4` in this lane, so the key
                // row differs per lane and only the contraction offset is
                // uniform across the quad. The row is this warp's own staged
                // slice, so the step's dim window is already folded into the
                // buffer the ring selected - the same indexing as the global
                // read it replaces, minus the step term.
                const kv_element<kFp16>* ring_row =
                    &k_ring[warp][buffer][n_tile * 8 + lane / 4][0];
                unsigned int b[2];
                b[0] = *reinterpret_cast<const unsigned int*>(ring_row + offset);
                b[1] = *reinterpret_cast<const unsigned int*>(
                    ring_row + offset + 8);
                mma_score<kFp16>(scores[n_tile], a, b);
            }
        }
#pragma unroll
        for (int n_tile = 0; n_tile < mma_key_tiles_per_warp; ++n_tile) {
            const int column = warp * mma_keys_per_warp + n_tile * 8 + 2 * (lane % 4);
            tile_scores[lane / 4][column] = scores[n_tile][0] * scale;
            tile_scores[lane / 4][column + 1] = scores[n_tile][1] * scale;
            tile_scores[lane / 4 + 8][column] = scores[n_tile][2] * scale;
            tile_scores[lane / 4 + 8][column + 1] = scores[n_tile][3] * scale;
        }
        __syncthreads();

        // Softmax over the 64-key tile: eight threads per query row, eight keys
        // each, a half-warp reduction over the eight lanes of the row. At eight
        // warps that is half the CTA; the rest of it idles through this phase
        // because splitting a row wider would change the tree its sum is
        // reduced in, and that is arithmetic the PV product would see.
        const bool soft_active = tid < mma_softmax_threads_used;
        const int soft_row = soft_active ? tid / mma_softmax_threads : 0;
        const int soft_part = soft_active ? tid % mma_softmax_threads : 0;
        float local_max = negative_infinity;
        if (soft_active) {
#pragma unroll
            for (int item = 0; item < mma_softmax_keys; ++item) {
                const int index = soft_part * mma_softmax_keys + item;
                const int slot = tile_first + index;
                const int key = tile_key[index];
                const bool selected = slot < count && key >= 0 &&
                    static_cast<float>(key) <= row_position[soft_row] &&
                    ((tile_mask[soft_row][index / 32] >> (index % 32)) & 1u) != 0u;
                const float score = selected
                    ? tile_scores[soft_row][index]
                    : negative_infinity;
                tile_scores[soft_row][index] = score;
                local_max = fmaxf(local_max, score);
            }
            for (int offset = 1; offset < mma_softmax_threads; offset <<= 1) {
                local_max = fmaxf(
                    local_max,
                    __shfl_xor_sync(0xffffffffu, local_max, offset));
            }
        }
        // Every lane of the row now holds the tile maximum. The online update
        // is per-thread state (`row_max`), and one lane publishes the
        // correction the PV lanes rescale by and the running sum the final
        // normalisation divides by; the single barrier below covers both
        // stores and the P tile.
        const float combined = fmaxf(row_max, local_max);
        const float correction = row_max > negative_infinity
            ? expf(row_max - combined)
            : 0.0f;
        row_max = combined;

        float local_sum = 0.0f;
        if (soft_active) {
#pragma unroll
            for (int item = 0; item < mma_softmax_keys; ++item) {
                const int index = soft_part * mma_softmax_keys + item;
                const float score = tile_scores[soft_row][index];
                const float weight = score > negative_infinity
                    ? expf(score - combined)
                    : 0.0f;
                tile_p[soft_row][index] = __float2half(weight);
                local_sum += weight;
            }
            for (int offset = 1; offset < mma_softmax_threads; offset <<= 1) {
                local_sum += __shfl_xor_sync(0xffffffffu, local_sum, offset);
            }
            row_total = row_total * correction + local_sum;
            if (soft_part == 0) {
                row_correction[soft_row] = correction;
                running_sum[soft_row] = row_total;
            }
        }
        __syncthreads();

        const float correction0 = row_correction[lane / 4];
        const float correction1 = row_correction[lane / 4 + 8];
#pragma unroll
        for (int tile_index = 0; tile_index < mma_dim_tiles; ++tile_index) {
            if (tile_index < dim_tiles) {
                accumulator[tile_index][0] *= correction0;
                accumulator[tile_index][1] *= correction0;
                accumulator[tile_index][2] *= correction1;
                accumulator[tile_index][3] *= correction1;
            }
        }

        // P V: warp `w` accumulates output dims [w*64, w*64+64) over the same
        // 16 rows, four 16-key contraction steps. P is the shared bf16 tile; V
        // is the shared row-major tile read transposed.
        for (int step = 0; step < mma_key_steps_pv; ++step) {
            const int p_row = lane & 15;
            const int p_column = step * mma_k + (lane >= 16 ? 8 : 0);
            unsigned int a[4];
            ldmatrix_x4(a, &tile_p[p_row][p_column]);
#pragma unroll
            for (int tile_index = 0; tile_index < mma_dim_tiles; ++tile_index) {
                if (tile_index < dim_tiles) {
                    // Only lanes 0-15 supply addresses to `ldmatrix.x2`; they
                    // are the sixteen keys of this contraction step. Clamping
                    // the rest to 0 keeps every address valid.
                    const int v_key = step * mma_k + (lane & 15);
                    const int v_dim = dim_base + tile_index * 8;
                    unsigned int b[2];
                    ldmatrix_x2_trans(b, &v_tile[v_key][v_dim]);
                    mma_f16(accumulator[tile_index], a, b);
                }
            }
        }
        __syncthreads();
    }

    const float sum0 = running_sum[lane / 4];
    const float sum1 = running_sum[lane / 4 + 8];
    const float inverse0 = sum0 > 0.0f ? 1.0f / sum0 : 0.0f;
    const float inverse1 = sum1 > 0.0f ? 1.0f / sum1 : 0.0f;
    const int row0 = row_base + lane / 4;
    const int row1 = row0 + 8;
#pragma unroll
    for (int tile_index = 0; tile_index < mma_dim_tiles; ++tile_index) {
        if (tile_index < dim_tiles) {
            const int dim = dim_base + tile_index * 8 + 2 * (lane % 4);
            if (row0 < rows) {
                __nv_bfloat16* target =
                    out + (static_cast<long long>(row0) * heads + head) * head_dim;
                store_bf16_pair(
                    target,
                    dim,
                    make_float2(
                        accumulator[tile_index][0] * inverse0,
                        accumulator[tile_index][1] * inverse0));
            }
            if (row1 < rows) {
                __nv_bfloat16* target =
                    out + (static_cast<long long>(row1) * heads + head) * head_dim;
                store_bf16_pair(
                    target,
                    dim,
                    make_float2(
                        accumulator[tile_index][2] * inverse1,
                        accumulator[tile_index][3] * inverse1));
            }
        }
    }
}

/// The launch inside the nesting window: one gather every block reads, in the
/// gather's own order, with the causal mask doing the selection.
template <bool kFp16>
__device__ __forceinline__ void attn_prefill_mma_entry(
    const __nv_bfloat16* queries,
    const kv_element<kFp16>* gathered_k,
    const kv_element<kFp16>* gathered_v,
    const int* gather_index,
    const int* positions,
    const unsigned int* selection_mask,
    __nv_bfloat16* out,
    int rows,
    int heads,
    int kv_heads,
    int head_dim,
    int count,
    float scale,
    int* violations) {
    attn_prefill_body<false, kFp16>(
        queries, gathered_k, gathered_v, gather_index, positions,
        selection_mask, out, rows, heads, kv_heads, head_dim, count, scale,
        violations, 0, nullptr);
}

extern "C" __global__ void __launch_bounds__(mma_threads) attn_prefill_mma(
    const __nv_bfloat16* queries,
    const __nv_bfloat16* gathered_k,
    const __nv_bfloat16* gathered_v,
    const int* gather_index,
    const int* positions,
    const unsigned int* selection_mask,
    __nv_bfloat16* out,
    int rows,
    int heads,
    int kv_heads,
    int head_dim,
    int count,
    float scale,
    int* violations) {
    attn_prefill_mma_entry<false>(
        queries, gathered_k, gathered_v, gather_index, positions,
        selection_mask, out, rows, heads, kv_heads, head_dim, count, scale,
        violations);
}

extern "C" __global__ void __launch_bounds__(mma_threads) attn_prefill_mma_f16(
    const __nv_bfloat16* queries,
    const __half* gathered_k,
    const __half* gathered_v,
    const int* gather_index,
    const int* positions,
    const unsigned int* selection_mask,
    __nv_bfloat16* out,
    int rows,
    int heads,
    int kv_heads,
    int head_dim,
    int count,
    float scale,
    int* violations) {
    attn_prefill_mma_entry<true>(
        queries, gathered_k, gathered_v, gather_index, positions,
        selection_mask, out, rows, heads, kv_heads, head_dim, count, scale,
        violations);
}

/// The launch past the nesting window: a per-row bitmap over one gather, and one
/// key list per m-tile.
template <bool kFp16>
__device__ __forceinline__ void attn_prefill_mma_lists_entry(
    const __nv_bfloat16* queries,
    const kv_element<kFp16>* gathered_k,
    const kv_element<kFp16>* gathered_v,
    const int* gather_index,
    const int* positions,
    const unsigned int* selection_mask,
    __nv_bfloat16* out,
    int rows,
    int heads,
    int kv_heads,
    int head_dim,
    int count,
    float scale,
    int* violations,
    int tile_stride,
    const int* tile_slots) {
    attn_prefill_body<true, kFp16>(
        queries, gathered_k, gathered_v, gather_index, positions,
        selection_mask, out, rows, heads, kv_heads, head_dim, count, scale,
        violations, tile_stride, tile_slots);
}

extern "C" __global__ void __launch_bounds__(mma_threads) attn_prefill_mma_lists(
    const __nv_bfloat16* queries,
    const __nv_bfloat16* gathered_k,
    const __nv_bfloat16* gathered_v,
    const int* gather_index,
    const int* positions,
    const unsigned int* selection_mask,
    __nv_bfloat16* out,
    int rows,
    int heads,
    int kv_heads,
    int head_dim,
    int count,
    float scale,
    int* violations,
    int tile_stride,
    const int* tile_slots) {
    attn_prefill_mma_lists_entry<false>(
        queries, gathered_k, gathered_v, gather_index, positions,
        selection_mask, out, rows, heads, kv_heads, head_dim, count, scale,
        violations, tile_stride, tile_slots);
}

extern "C" __global__ void __launch_bounds__(mma_threads)
attn_prefill_mma_lists_f16(
    const __nv_bfloat16* queries,
    const __half* gathered_k,
    const __half* gathered_v,
    const int* gather_index,
    const int* positions,
    const unsigned int* selection_mask,
    __nv_bfloat16* out,
    int rows,
    int heads,
    int kv_heads,
    int head_dim,
    int count,
    float scale,
    int* violations,
    int tile_stride,
    const int* tile_slots) {
    attn_prefill_mma_lists_entry<true>(
        queries, gathered_k, gathered_v, gather_index, positions,
        selection_mask, out, rows, heads, kv_heads, head_dim, count, scale,
        violations, tile_stride, tile_slots);
}

// ---------------------------------------------------------------------------
// Per-row prefill attention: the m extent is the heads a KV head feeds.
// ---------------------------------------------------------------------------

/// One CTA per (query row, kv head), so every row of the MMA's m extent is a
/// **head of the same query** and the key set is one selection rather than the
/// union of sixteen.
///
/// This is the peer engine's prefill structure, read off its source:
/// `qsa_prompt_attn.cu` takes `qi = blockIdx.x`, `kvh = blockIdx.y`, both `q` and
/// `attn` at `qi * n_head * head_dim + kvh * G * head_dim`, and
/// `n = steps[qi].width` - twelve query heads in a sixteen-row tile, one query's
/// cells, gathered from its pool straight into shared memory, and no mask
/// anywhere in the kernel.
///
/// Ours batched sixteen **query rows** instead, and that is what needs the
/// union: past the nesting window two rows select different block sets, a 16-row
/// tile unions them to 6,736 keys where one row selects 2,049, and the 71 % of
/// the score and PV arithmetic that lands on keys a row never selected is the
/// price of that choice - not of the model, which selects per row in both
/// engines. It also costs a host round trip per batch (`attendUnion`: one
/// download of the layer's lists, one union build on the CPU, two uploads and a
/// fence, 1,024 batches a 16 K chunk).
///
/// Reading the KV cache directly is what removes the gather too: our cache is
/// one linear `[slots][kv_dim]` buffer, so a selected cell is an address. The
/// peer engine needs `kv_gather_kernel` in front of its attend only because its
/// pool is paged.
///
/// One launch covers the whole chunk: the grid is `(rows, kv_heads)` and each
/// block derives its own selection length from its position, which is the rule
/// `indexer_expand` wrote the list with. Below the block budget that length is
/// the whole prefix, so this same shape is also the nesting window `attendBatch`
/// served and the union tail `attendUnion` served.
///
/// `kFp16` is the KV cache's dtype: `keys` and `values` are read at it and the
/// score MMA becomes the fp16 form, while the query stays bf16 (its fragment is
/// converted where the MMA consumes it) and the output stays bf16.
template <bool kFp16>
__device__ __forceinline__ void attn_prefill_rows_body(
    const __nv_bfloat16* queries,
    const kv_element<kFp16>* keys,
    const kv_element<kFp16>* values,
    const int* selected,
    __nv_bfloat16* out,
    int heads,
    int kv_heads,
    int group,
    int head_dim,
    int ratio,
    int block_topk,
    int slots,
    int past,
    float scale) {
    __shared__ float tile_scores[mma_rows][mma_keys_per_tile];
    // 16 B aligned because the softmax writes its eight weights a lane as one
    // `uint4`: the row stride, 72 halves, and the eight-key column are both
    // multiples of 16 B, so the base is the only alignment the store needs.
    __shared__ __align__(16) __half tile_p[mma_rows][mma_p_row_elements];
    // Holds the query rows during the score phase (`ldmatrix` reads bytes, so
    // the bf16 bits sit here before `mma_score` converts them) and the values
    // during the PV phase, at the cache's dtype.
    __shared__ __align__(16) kv_element<kFp16>
        v_tile[mma_keys_per_tile][mma_v_row_elements];
    // **Three deep.** The two-deep ring left every k-step waiting on the copy
    // issued one step (about fifteen instructions) earlier: a third buffer and
    // `wait_group 2` measure 79.494 -> 78.217 ms (1.016x) at the same digest
    // for 3,072 B, taking the CTA to 49,792 B and 106 registers - still two
    // CTAs in the 100 KB SM (rule 37: `smem x 2 <= 102,400`,
    // `regs x threads x 2 <= 65,536`). A `direct` arm that deleted the ring
    // altogether and read the B fragment straight from the cache measured
    // 82.159 ms, so the ring is not the term; the wait inside it is.
    __shared__ kv_element<kFp16> k_ring[mma_warps][3][mma_keys_per_warp][mma_k + 8];
    __shared__ int tile_key[mma_keys_per_tile];
    __shared__ float running_sum[mma_rows];
    __shared__ float row_correction[mma_rows];

    const int tid = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    const int row = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int kv_dim = kv_heads * head_dim;
    const int head_offset = kv_head * head_dim;
    const __nv_bfloat16* query_base = queries +
        (static_cast<long long>(row) * heads + kv_head * group) * head_dim;

    // This row's own selection: `min(complete blocks, block_topk)` complete
    // blocks of `ratio` tokens, then the incomplete tail - the count
    // `indexer_expand` filled the list to, derived here so one launch covers
    // rows of different widths and no host value has to be per row.
    const int visible = past + row + 1;
    const int complete = visible / ratio;
    const int tail = visible - complete * ratio;
    const int take = complete < block_topk ? complete : block_topk;
    const int held = take * ratio + tail;
    const int position = visible - 1;
    const int* list = selected + static_cast<long long>(row) * slots;

    const int dim_tiles = (head_dim / mma_warps) / 8;
    const int dim_base = warp * (head_dim / mma_warps);
    const int k_steps = head_dim / mma_k;

    for (int index = tid; index < mma_rows; index += blockDim.x) {
        running_sum[index] = 0.0f;
        row_correction[index] = 0.0f;
    }
    __syncthreads();

    float accumulator[mma_dim_tiles][4];
#pragma unroll
    for (int tile = 0; tile < mma_dim_tiles; ++tile) {
        accumulator[tile][0] = 0.0f;
        accumulator[tile][1] = 0.0f;
        accumulator[tile][2] = 0.0f;
        accumulator[tile][3] = 0.0f;
    }

    float row_max = negative_infinity;
    float row_total = 0.0f;

    const int tiles = (held + mma_keys_per_tile - 1) / mma_keys_per_tile;
    for (int tile = 0; tile < tiles; ++tile) {
        const int tile_first = tile * mma_keys_per_tile;
        for (int index = tid; index < mma_keys_per_tile; index += blockDim.x) {
            const int at = tile_first + index;
            const int slot = at < held ? list[at] : -1;
            // A selected cell is inside the row's own prefix by construction;
            // the bound stays because it is one compare and it is the check the
            // per-row bitmap used to carry.
            tile_key[index] = slot >= 0 && slot <= position ? slot : -1;
        }
        // **Q is staged into the value tile, which is free until V is staged
        // below**, so the score phase's A fragment is one `ldmatrix.x4` a
        // k-step instead of four 4-byte global loads a lane: the launch drops
        // 160 static instructions (1,568 -> 1,408) and measures 79.494 ->
        // 78.647 ms alone, 1.011x, at the same digest. A's rows are the group's
        // query heads; rows past the group repeat the last head so no address
        // leaves the tile, and their outputs are discarded at the store, which
        // is where the peer engine's four zero rows go too.
        {
            const int chunks = head_dim / 8;
            for (int index = tid; index < mma_rows * chunks;
                 index += blockDim.x) {
                const int q_row = index / chunks;
                const int dim = (index % chunks) * 8;
                const int head = q_row < group ? q_row : group - 1;
                const __nv_bfloat16* source =
                    query_base + head * head_dim + dim;
                copy_async_16(&v_tile[q_row][dim], source);
            }
            copy_async_commit();
            copy_async_wait<0>();
        }
        __syncthreads();

        float scores[mma_key_tiles_per_warp][4];
        scores[0][0] = 0.0f;
        scores[0][1] = 0.0f;
        scores[0][2] = 0.0f;
        scores[0][3] = 0.0f;
        if (mma_key_tiles_per_warp > 1) {
            scores[1][0] = 0.0f;
            scores[1][1] = 0.0f;
            scores[1][2] = 0.0f;
            scores[1][3] = 0.0f;
        }
        const int staged_key = tile_key[warp * mma_keys_per_warp + lane / 2];
        const int staged_slot = staged_key < 0 ? 0 : staged_key;
        // The ring's prologue: this warp's 16 keys of k-steps 0 and 1, in the
        // two buffers the loop below consumes first. The empty group a 1-step
        // head_dim leaves behind is legal and keeps the group count uniform.
        stage_k_slice<kFp16>(
            &k_ring[warp][0][0][0], keys, kv_dim, head_offset, staged_slot, 0,
            lane);
        copy_async_commit();
        if (k_steps > 1) {
            stage_k_slice<kFp16>(
                &k_ring[warp][1][0][0], keys, kv_dim, head_offset, staged_slot,
                1, lane);
        }
        copy_async_commit();
        for (int step = 0; step < k_steps; ++step) {
            const int buffer = step % 3;
            __syncwarp();
            if (step + 2 < k_steps) {
                stage_k_slice<kFp16>(
                    &k_ring[warp][(step + 2) % 3][0][0], keys, kv_dim,
                    head_offset, staged_slot, step + 2, lane);
            }
            copy_async_commit();
            copy_async_wait<2>();
            __syncwarp();

            const int offset = 2 * (lane % 4);
            unsigned int a[4];
            ldmatrix_x4(
                a, &v_tile[lane & 15][step * mma_k + (lane >= 16 ? 8 : 0)]);
#pragma unroll
            for (int n_tile = 0; n_tile < mma_key_tiles_per_warp; ++n_tile) {
                const kv_element<kFp16>* ring_row =
                    &k_ring[warp][buffer][n_tile * 8 + lane / 4][0];
                unsigned int b[2];
                b[0] = *reinterpret_cast<const unsigned int*>(ring_row + offset);
                b[1] = *reinterpret_cast<const unsigned int*>(
                    ring_row + offset + 8);
                mma_score<kFp16>(scores[n_tile], a, b);
            }
        }
        // Every warp is done reading Q out of the value tile before it is
        // overwritten with V. The barrier above covers the tile's own writes;
        // this one covers the reads of it.
        __syncthreads();
        // The value tile is staged here, after the score phase and not before
        // it: a synchronous load-convert-store of this size is 17.5 ms of a
        // 92.5 ms launch at the production shape, 14.5 of them the warp waiting
        // on its own load (two CTAs a SM are resident to hide it), and a
        // `cp.async` issued here is in flight across the score stores, the
        // barrier and the softmax. One 16 B copy a lane is also the only form
        // that reads the cache without sector waste: four 4 B loads a lane took
        // 16 sectors for 128 B.
        {
            const int chunks = head_dim / 8;
            for (int index = tid; index < mma_keys_per_tile * chunks;
                 index += blockDim.x) {
                const int key_index = index / chunks;
                const int dim = (index % chunks) * 8;
                const int key = tile_key[key_index];
                const int slot = key < 0 ? 0 : key;
                const kv_element<kFp16>* source = values +
                    static_cast<long long>(slot) * kv_dim + head_offset + dim;
                copy_async_16(&v_tile[key_index][dim], source);
            }
            copy_async_commit();
        }
#pragma unroll
        for (int n_tile = 0; n_tile < mma_key_tiles_per_warp; ++n_tile) {
            const int column =
                warp * mma_keys_per_warp + n_tile * 8 + 2 * (lane % 4);
            tile_scores[lane / 4][column] = scores[n_tile][0] * scale;
            tile_scores[lane / 4][column + 1] = scores[n_tile][1] * scale;
            tile_scores[lane / 4 + 8][column] = scores[n_tile][2] * scale;
            tile_scores[lane / 4 + 8][column + 1] = scores[n_tile][3] * scale;
        }
        __syncthreads();

        const bool soft_active = tid < mma_softmax_threads_used;
        const int soft_row = soft_active ? tid / mma_softmax_threads : 0;
        const int soft_part = soft_active ? tid % mma_softmax_threads : 0;
        float local_max = negative_infinity;
        if (soft_active) {
#pragma unroll
            for (int item = 0; item < mma_softmax_keys; ++item) {
                const int index = soft_part * mma_softmax_keys + item;
                // No bitmap and no position test: the tile's key list already
                // holds padding as `-1`, so one compare is the whole mask.
                const float score = tile_key[index] >= 0
                    ? tile_scores[soft_row][index]
                    : negative_infinity;
                tile_scores[soft_row][index] = score;
                local_max = fmaxf(local_max, score);
            }
            for (int offset = 1; offset < mma_softmax_threads; offset <<= 1) {
                local_max = fmaxf(
                    local_max,
                    __shfl_xor_sync(0xffffffffu, local_max, offset));
            }
        }
        const float combined = fmaxf(row_max, local_max);
        const float correction = row_max > negative_infinity
            ? expf(row_max - combined)
            : 0.0f;
        row_max = combined;

        float local_sum = 0.0f;
        if (soft_active) {
            float weights[mma_softmax_keys];
#pragma unroll
            for (int item = 0; item < mma_softmax_keys; ++item) {
                const int index = soft_part * mma_softmax_keys + item;
                const float score = tile_scores[soft_row][index];
                const float weight = score > negative_infinity
                    ? expf(score - combined)
                    : 0.0f;
                weights[item] = weight;
                local_sum += weight;
            }
            // Eight 2-byte stores from one thread landed eight ways on the
            // same banks of the P tile; the eight weights a thread owns are 16
            // contiguous bytes, so one vector store writes the same values with
            // a quarter of the shared wavefronts.
            __half2 pairs[mma_softmax_keys / 2];
            pairs[0] = __floats2half2_rn(weights[0], weights[1]);
            pairs[1] = __floats2half2_rn(weights[2], weights[3]);
            pairs[2] = __floats2half2_rn(weights[4], weights[5]);
            pairs[3] = __floats2half2_rn(weights[6], weights[7]);
            uint4 packed;
            packed.x = *reinterpret_cast<const unsigned int*>(&pairs[0]);
            packed.y = *reinterpret_cast<const unsigned int*>(&pairs[1]);
            packed.z = *reinterpret_cast<const unsigned int*>(&pairs[2]);
            packed.w = *reinterpret_cast<const unsigned int*>(&pairs[3]);
            *reinterpret_cast<uint4*>(
                &tile_p[soft_row][soft_part * mma_softmax_keys]) = packed;
            for (int offset = 1; offset < mma_softmax_threads; offset <<= 1) {
                local_sum += __shfl_xor_sync(0xffffffffu, local_sum, offset);
            }
            row_total = row_total * correction + local_sum;
            if (soft_part == 0) {
                row_correction[soft_row] = correction;
                running_sum[soft_row] = row_total;
            }
        }
        // This lane's own copies of the value tile have to have landed before
        // the barrier publishes them to the warps that read them transposed.
        copy_async_wait<0>();
        __syncthreads();

        const float correction0 = row_correction[lane / 4];
        const float correction1 = row_correction[lane / 4 + 8];
#pragma unroll
        for (int tile_index = 0; tile_index < mma_dim_tiles; ++tile_index) {
            if (tile_index < dim_tiles) {
                accumulator[tile_index][0] *= correction0;
                accumulator[tile_index][1] *= correction0;
                accumulator[tile_index][2] *= correction1;
                accumulator[tile_index][3] *= correction1;
            }
        }

        for (int step = 0; step < mma_key_steps_pv; ++step) {
            const int p_row = lane & 15;
            const int p_column = step * mma_k + (lane >= 16 ? 8 : 0);
            unsigned int a[4];
            ldmatrix_x4(a, &tile_p[p_row][p_column]);
#pragma unroll
            for (int tile_index = 0; tile_index < mma_dim_tiles; ++tile_index) {
                if (tile_index < dim_tiles) {
                    const int v_key = step * mma_k + (lane & 15);
                    const int v_dim = dim_base + tile_index * 8;
                    unsigned int b[2];
                    ldmatrix_x2_trans(b, &v_tile[v_key][v_dim]);
                    if constexpr (!kFp16) {
                        b[0] = bf16_pair_as_half_pair(b[0]);
                        b[1] = bf16_pair_as_half_pair(b[1]);
                    }
                    mma_f16(accumulator[tile_index], a, b);
                }
            }
        }
        __syncthreads();
    }

    const int head_index0 = lane / 4;
    const int head_index1 = lane / 4 + 8;
    const float inverse0 =
        running_sum[head_index0] > 0.0f ? 1.0f / running_sum[head_index0] : 0.0f;
    const float inverse1 =
        running_sum[head_index1] > 0.0f ? 1.0f / running_sum[head_index1] : 0.0f;
#pragma unroll
    for (int tile_index = 0; tile_index < mma_dim_tiles; ++tile_index) {
        if (tile_index < dim_tiles) {
            const int dim = dim_base + tile_index * 8 + 2 * (lane % 4);
            if (head_index0 < group) {
                __nv_bfloat16* target = out +
                    (static_cast<long long>(row) * heads + kv_head * group +
                     head_index0) * head_dim;
                store_bf16_pair(
                    target,
                    dim,
                    make_float2(
                        accumulator[tile_index][0] * inverse0,
                        accumulator[tile_index][1] * inverse0));
            }
            if (head_index1 < group) {
                __nv_bfloat16* target = out +
                    (static_cast<long long>(row) * heads + kv_head * group +
                     head_index1) * head_dim;
                store_bf16_pair(
                    target,
                    dim,
                    make_float2(
                        accumulator[tile_index][2] * inverse1,
                        accumulator[tile_index][3] * inverse1));
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(mma_threads, 2) attn_prefill_rows(
    const __nv_bfloat16* queries,
    const __nv_bfloat16* keys,
    const __nv_bfloat16* values,
    const int* selected,
    __nv_bfloat16* out,
    int heads,
    int kv_heads,
    int group,
    int head_dim,
    int ratio,
    int block_topk,
    int slots,
    int past,
    float scale) {
    attn_prefill_rows_body<false>(
        queries, keys, values, selected, out, heads, kv_heads, group, head_dim,
        ratio, block_topk, slots, past, scale);
}

extern "C" __global__ void __launch_bounds__(mma_threads, 2) attn_prefill_rows_f16(
    const __nv_bfloat16* queries,
    const __half* keys,
    const __half* values,
    const int* selected,
    __nv_bfloat16* out,
    int heads,
    int kv_heads,
    int group,
    int head_dim,
    int ratio,
    int block_topk,
    int slots,
    int past,
    float scale) {
    attn_prefill_rows_body<true>(
        queries, keys, values, selected, out, heads, kv_heads, group, head_dim,
        ratio, block_topk, slots, past, scale);
}

/// Dense single-token decode: one query head per block, `decode_warps` wide.
///
/// Three phases over the dense working set: the query/key dot of every selected
/// row into shared memory (warps split the rows), a block-wide softmax, and the
/// value accumulation, also split by row, held in per-lane registers and reduced
/// across the warps once. At M=1 the block has to supply the parallelism a
/// tensor-core m-tile would have, so the launch is 32 warps wide and each lane
/// covers eight dims of a row with a single 16-byte load (I-026 item 1: the
/// previous 8-warp version paid 4 loads, a shared-memory round trip per value
/// and the same serial shuffle chain per row, and measured 195 us/launch at the
/// 2051-row working set).
///
/// The reduction is per pass, so the shared staging buffer covers one pass worth
/// of dims (256) whatever the head dim is, and stays inside the 48 KB static
/// budget. Summation order is fixed (warp ascending), so the result is
/// reproducible run to run.
///
/// `kFp16` is the KV cache's dtype for the two gathered operands; the query and
/// the output are bf16 either way.
template <bool kFp16>
__device__ __forceinline__ void attn_decode_body(
    const __nv_bfloat16* query,
    const kv_element<kFp16>* gathered_k,
    const kv_element<kFp16>* gathered_v,
    const int* gather_index,
    int count,
    int position,
    __nv_bfloat16* out,
    int heads,
    int kv_heads,
    int head_dim,
    int passes,
    float scale,
    int* violations) {
    __shared__ float probabilities[selected_slots_max];
    __shared__ float staged[decode_warps * decode_dims_per_pass];
    // `block_sum` and `block_max` publish one partial per warp, so the scratch
    // is sized by the warp count and not by the warp width.
    __shared__ float scratch[decode_warps];

    const int head = blockIdx.x;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const int warps = blockDim.x / warp_size;
    if (head >= heads || count > selected_slots_max || warps == 0) {
        return;
    }

    const int group = heads / kv_heads;
    const int row_stride = kv_heads * head_dim;
    const int head_offset = (head / group) * head_dim;
    const bool vector_ok = head_dim % decode_dims_per_lane == 0;
    const int lane_dim_base = lane * decode_dims_per_lane;
    const __nv_bfloat16* query_row =
        query + static_cast<long long>(head) * head_dim;

    // The query octets live in registers for the whole launch.
    float query_dims[decode_passes_max][decode_dims_per_lane];
#pragma unroll
    for (int pass = 0; pass < decode_passes_max; ++pass) {
        if (pass < passes) {
            load_bf16_octet(
                query_row,
                pass * decode_dims_per_pass + lane_dim_base,
                head_dim,
                vector_ok,
                query_dims[pass]);
        } else {
#pragma unroll
            for (int index = 0; index < decode_dims_per_lane; ++index) {
                query_dims[pass][index] = 0.0f;
            }
        }
    }

    // Phase one: one warp per residue class of the dense working set. A row past
    // the query is scored as masked instead of skipped, so the softmax below
    // stays a single dense pass. The row pointers advance by a constant stride,
    // so a key costs two adds and not a 64-bit multiply of the slot index.
    const int row_step = warps * row_stride;
    int dropped = 0;
    int slot = warp;
    const int* index_pointer = gather_index + warp;
    const kv_element<kFp16>* key_row =
        gathered_k + static_cast<long long>(warp) * row_stride + head_offset;
    for (; slot < count; slot += warps) {
        const int key_index = *index_pointer;
        index_pointer += warps;
        const bool masked = key_index < 0 || key_index > position;
        if (key_index > position && lane == 0) {
            dropped += 1;
        }
        float partial = 0.0f;
#pragma unroll
        for (int pass = 0; pass < decode_passes_max; ++pass) {
            if (pass < passes) {
                float key_dims[decode_dims_per_lane];
                load_kv_octet<kFp16>(
                    key_row,
                    pass * decode_dims_per_pass + lane_dim_base,
                    head_dim,
                    vector_ok,
                    key_dims);
#pragma unroll
                for (int index = 0; index < decode_dims_per_lane; ++index) {
                    partial += query_dims[pass][index] * key_dims[index];
                }
            }
        }
        const float score = warp_sum_to_lane0(partial) * scale;
        if (lane == 0) {
            probabilities[slot] = masked ? negative_infinity : score;
        }
        key_row += row_step;
    }
    // Every warp counts its own residue class, so the block total is the number
    // of gathered rows past the query position; one block (head 0) reports it,
    // which keeps the counter independent of the head count.
    const float dropped_total = block_sum(static_cast<float>(dropped), scratch);
    if (blockIdx.x == 0 && threadIdx.x == 0 && violations != nullptr &&
        dropped_total > 0.0f) {
        atomicAdd(violations, static_cast<int>(dropped_total));
    }
    __syncthreads();

    // Block-wide softmax over the dense scores.
    float largest = negative_infinity;
    for (int slot = threadIdx.x; slot < count; slot += blockDim.x) {
        largest = fmaxf(largest, probabilities[slot]);
    }
    largest = block_max(largest, scratch);
    float total = 0.0f;
    if (count > 0) {
        for (int slot = threadIdx.x; slot < count; slot += blockDim.x) {
            const float weight = expf(probabilities[slot] - largest);
            probabilities[slot] = weight;
            total += weight;
        }
    }
    total = block_sum(total, scratch);
    __syncthreads();

    // Phase two: warp `w` accumulates every `warps`-th row into its own register
    // accumulators, so no value touches shared memory until the final reduce.
    float value_dims[decode_passes_max][decode_dims_per_lane];
#pragma unroll
    for (int pass = 0; pass < decode_passes_max; ++pass) {
#pragma unroll
        for (int index = 0; index < decode_dims_per_lane; ++index) {
            value_dims[pass][index] = 0.0f;
        }
    }
    if (count > 0 && total > 0.0f) {
        const kv_element<kFp16>* value_row =
            gathered_v + static_cast<long long>(warp) * row_stride + head_offset;
        for (int other = warp; other < count; other += warps) {
            const float weight = probabilities[other] / total;
            if (weight == 0.0f) {
                value_row += row_step;
                continue;
            }
#pragma unroll
            for (int pass = 0; pass < decode_passes_max; ++pass) {
                if (pass < passes) {
                    float dims[decode_dims_per_lane];
                    load_kv_octet<kFp16>(
                        value_row,
                        pass * decode_dims_per_pass + lane_dim_base,
                        head_dim,
                        vector_ok,
                        dims);
#pragma unroll
                    for (int index = 0; index < decode_dims_per_lane; ++index) {
                        value_dims[pass][index] += weight * dims[index];
                    }
                }
            }
            value_row += row_step;
        }
    }
    __syncthreads();

    // Phase three: sum the per-warp accumulators, one pass of dims at a time.
    __nv_bfloat16* out_row = out + static_cast<long long>(head) * head_dim;
#pragma unroll
    for (int pass = 0; pass < decode_passes_max; ++pass) {
        // An unused pass stages zeros rather than skipping the barrier, which
        // keeps `pass` a constant index into the register accumulators and the
        // barrier unconditional (the dims past `head_dim` are never written).
#pragma unroll
        for (int index = 0; index < decode_dims_per_lane; ++index) {
            staged[warp * decode_dims_per_pass + lane_dim_base + index] =
                pass < passes ? value_dims[pass][index] : 0.0f;
        }
        __syncthreads();
        for (int index = threadIdx.x; index < decode_dims_per_pass;
             index += blockDim.x) {
            const int dim = pass * decode_dims_per_pass + index;
            if (dim < head_dim) {
                float sum = 0.0f;
                for (int other = 0; other < warps; ++other) {
                    sum += staged[other * decode_dims_per_pass + index];
                }
                out_row[dim] = __float2bfloat16(sum);
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void attn_decode(
    const __nv_bfloat16* query,
    const __nv_bfloat16* gathered_k,
    const __nv_bfloat16* gathered_v,
    const int* gather_index,
    int count,
    int position,
    __nv_bfloat16* out,
    int heads,
    int kv_heads,
    int head_dim,
    int passes,
    float scale,
    int* violations) {
    attn_decode_body<false>(
        query, gathered_k, gathered_v, gather_index, count, position, out,
        heads, kv_heads, head_dim, passes, scale, violations);
}

extern "C" __global__ void attn_decode_f16(
    const __nv_bfloat16* query,
    const __half* gathered_k,
    const __half* gathered_v,
    const int* gather_index,
    int count,
    int position,
    __nv_bfloat16* out,
    int heads,
    int kv_heads,
    int head_dim,
    int passes,
    float scale,
    int* violations) {
    attn_decode_body<true>(
        query, gathered_k, gathered_v, gather_index, count, position, out,
        heads, kv_heads, head_dim, passes, scale, violations);
}

/// The decode step's single query row over its QSA selection, split-K: the
/// `attn_decode` reduction at the row geometry `attn_prefill_row` is compiled
/// for (`decode_row_head_dim`, one pass of lane octets), with the query's
/// absolute position read from the launch's `positions` buffer the way
/// `attn_prefill_row` reads it - one query row, so `positions[0]` is the row's
/// position and the launch's causal horizon at once.
///
/// The reduction is `attn_decode`'s and not the streaming softmax's: 32 warps
/// per head score their residue classes of the selection into one dense
/// softmax over it, then accumulate their residue classes of the values and
/// sum the 32 partial results. Summing in a different order is a different
/// rounding, so the output is **not** byte-identical to `attn_prefill_row`'s
/// (10 of 6,144 bf16 outputs at a 2,049-key selection, worst 3.8e-6 = 1 ulp,
/// `tools/bench/attention_decode_row.cu`). What it buys is the warp count: one
/// warp per head is a memory round trip per key with nothing to hide it behind,
/// which the bench prices at 809.1 us a launch against this form's 49.4 us.
template <bool kFp16>
__device__ __forceinline__ void attn_decode_row_body(
    const __nv_bfloat16* queries,
    const kv_element<kFp16>* gathered_k,
    const kv_element<kFp16>* gathered_v,
    const int* gather_index,
    const int* positions,
    __nv_bfloat16* out,
    int heads,
    int kv_heads,
    int count,
    float scale,
    int* violations) {
    attn_decode_body<kFp16>(
        queries, gathered_k, gathered_v, gather_index, count, positions[0], out,
        heads, kv_heads, decode_row_head_dim,
        decode_row_head_dim / decode_dims_per_pass, scale, violations);
}

extern "C" __global__ void attn_decode_row(
    const __nv_bfloat16* queries,
    const __nv_bfloat16* gathered_k,
    const __nv_bfloat16* gathered_v,
    const int* gather_index,
    const int* positions,
    __nv_bfloat16* out,
    int heads,
    int kv_heads,
    int count,
    float scale,
    int* violations) {
    attn_decode_row_body<false>(
        queries, gathered_k, gathered_v, gather_index, positions, out, heads,
        kv_heads, count, scale, violations);
}

extern "C" __global__ void attn_decode_row_f16(
    const __nv_bfloat16* queries,
    const __half* gathered_k,
    const __half* gathered_v,
    const int* gather_index,
    const int* positions,
    __nv_bfloat16* out,
    int heads,
    int kv_heads,
    int count,
    float scale,
    int* violations) {
    attn_decode_row_body<true>(
        queries, gathered_k, gathered_v, gather_index, positions, out, heads,
        kv_heads, count, scale, violations);
}
