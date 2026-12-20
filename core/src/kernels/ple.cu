// Per-Layer Embedding device code: the cast of the gathered n-gram rows, the
// key/value projections, the signed-sqrt gate, and the dilated depthwise conv.
//
// Everything here is f32 in and f32 out, because the CPU reference
// (`src/ref/ple.zig`) and the HF golden trace both keep this block in f32; the
// engine stores the block output in bf16 only on the way into the residual, and
// that rounding is the caller's (`src/kernels/ple.zig` documents the tolerance
// per stage). The one packed format is the n-gram table itself, which the
// checkpoint stores as F8_E4M3 rows of `head_dim` bytes with one per-tensor
// scale; the oracle fixture stores the same rows as f32, so `ple_cast_rows`
// takes the element format as an argument instead of hard-coding one.
//
// The gather is host I/O (16 scattered rows per token out of a 51 GB table), so
// no kernel here touches the table: `ple_cast_rows` reads the rows the host
// staged into one contiguous pinned buffer, which is exactly one H2D copy per
// token batch.
//
// Shape contract, asserted host-side in `ple.zig`: `head_dim > 0`, `tokens > 0`,
// `hidden_size % ple_threads` need not be 0 (every loop is bounds-checked), and
// the conv state length is at most `ple_state_max`.

#if !defined(__CUDA_ARCH_SPECIFIC__)
#error "inferno kernels must be compiled with -arch=sm_120a"
#endif

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

// Threads per block for every kernel in this file.
static constexpr int ple_threads = 256;

// Warp width, and the warps one block holds.
static constexpr int ple_warp = 32;
static constexpr int ple_warps = ple_threads / ple_warp;

// Largest conv state length the ring update keeps in registers:
// `(ple_conv_kernel_size - 1) * ngram_size` is 9 for both the tiny fixture and
// the real checkpoint.
static constexpr int ple_state_max = 64;

// `ple_cast_rows` element formats: the checkpoint's F8_E4M3 rows and the f32
// rows of the golden fixture.
static constexpr int ple_format_f32 = 0;
static constexpr int ple_format_e4m3 = 1;

// One E4M3 (FN) code as f32. The value is exact in f32, and the hardware
// conversion is the finite format the checkpoint uses, so this agrees with
// `weights/quant.zig` `f8_e4m3_to_f32` bit for bit.
__device__ __forceinline__ float ple_e4m3_value(unsigned char code) {
    const __half decoded = __nv_cvt_fp8_to_halfraw(
        static_cast<__nv_fp8_storage_t>(code), __NV_E4M3);
    return __half2float(decoded);
}

// Block-wide sum. Every thread of the block must reach both barriers, so this is
// only valid when the whole block executes it unconditionally.
__device__ __forceinline__ float ple_block_sum(float value, float *scratch) {
    const int lane = static_cast<int>(threadIdx.x) % ple_warp;
    const int warp = static_cast<int>(threadIdx.x) / ple_warp;
    for (int offset = ple_warp / 2; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    if (lane == 0) {
        scratch[warp] = value;
    }
    __syncthreads();
    value = (warp == 0 && lane < ple_warps) ? scratch[lane] : 0.0f;
    if (warp == 0) {
        for (int offset = ple_warp / 2; offset > 0; offset /= 2) {
            value += __shfl_down_sync(0xffffffffu, value, offset);
        }
        if (lane == 0) {
            scratch[ple_warps] = value;
        }
    }
    __syncthreads();
    return scratch[ple_warps];
}

// `rows[i] * scale` for every staged row element: the gather hands over raw
// table bytes, and this is the one place that decodes them.
extern "C" __global__ void __launch_bounds__(ple_threads)
ple_cast_rows(const unsigned char *__restrict__ rows, float *__restrict__ out,
              int count, int head_dim, int format, float scale) {
    const int total = count * head_dim;
    const float *widen = reinterpret_cast<const float *>(rows);
    for (int index = static_cast<int>(blockIdx.x) * ple_threads +
                         static_cast<int>(threadIdx.x);
         index < total; index += static_cast<int>(gridDim.x) * ple_threads) {
        // `format` is one of the two codes below; a third would read the f32
        // path, so it is rejected here rather than silently decoded.
        assert(format == ple_format_f32 || format == ple_format_e4m3);
        const float value =
            (format == ple_format_e4m3) ? ple_e4m3_value(rows[index]) : widen[index];
        out[index] = value * scale;
    }
}

// Weight element of `ple_project`: the golden fixture uploads f32, the real
// checkpoint stores bf16 and the projection reads it where it lies. One body
// for both dtypes, so the arithmetic has one spelling.
__device__ __forceinline__ float ple_proj_weight(float value) { return value; }

__device__ __forceinline__ float ple_proj_weight(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

// Rows one warp owns in `ple_project_body`.
//
// **Why this is a tile and not one row.** The body used to be one warp per
// (token row, output column), which reads the whole weight matrix once per
// token: at the shipping chunk of 512 tokens and the PLE layer's two
// projections (`[10240][2560]` and `[2560][2560]`, 65.5 MB of bf16) that is
// **33.6 GB of DRAM traffic per call**, 78.6 ms at the measured 427 GB/s, for
// 33.55 GFLOP whose roofline is 1.42 ms. Measured 61.3 ms in two launches =
// 547 GFLOP/s = 2.3 % of the FFMA peak: the launch was re-reading its own
// weights, not doing arithmetic (I-149).
//
// A warp now reads each weight element once and applies it to `ple_row_tile`
// token rows, so the weight traffic falls by that factor and the arithmetic
// becomes a register-blocked FFMA loop. Every output's sum is still
// `i = lane, lane + 32, ...` in increasing order followed by the same
// `__shfl_down` tree, so the product is **bit-identical** to the untiled form -
// the tile changes which rows a warp holds, never the order of a sum.
constexpr int ple_row_tile = 4;

// `out[row][col] = sum_i x[row][i] * weight[col][i]`, the `nn.Linear` layout
// (weight is `[out_features, in_features]`).
//
// One warp per output column and `ple_row_tile` token rows
// (`blockIdx.y` selects the tile). The weight row is read 32 lanes at a time so
// it is fully coalesced, and each weight element is reused across the tile's
// rows; the activation tile is re-read by every warp of the block but stays in
// L1 for the whole block (2560 f32 = 10 KB).
//
// `out_row_stride`/`out_first` describe the product row's place in a wider
// caller buffer: every real destination here is a slice of a `[tokens][width]`
// accumulator (a head's query or gate block, the attention output), and those
// are not `out_features` wide. The arithmetic is untouched by the addressing.
template <typename Weight>
__device__ __forceinline__ void ple_project_body(
    const float *__restrict__ x, const Weight *__restrict__ weight,
    float *__restrict__ out, int rows, int in_features, int out_features,
    int out_row_stride, int out_first) {
    const int lane = static_cast<int>(threadIdx.x) % ple_warp;
    const int warp = static_cast<int>(threadIdx.x) / ple_warp;
    const int row = static_cast<int>(blockIdx.y);
    const int column = static_cast<int>(blockIdx.x) * ple_warps + warp;
    if (row >= rows || column >= out_features) {
        return;
    }
    const float *x_row = x + static_cast<size_t>(row) * in_features;
    const Weight *w_row = weight + static_cast<size_t>(column) * in_features;
    float sum = 0.0f;
    for (int i = lane; i < in_features; i += ple_warp) {
        sum = fmaf(x_row[i], ple_proj_weight(w_row[i]), sum);
    }
    for (int offset = ple_warp / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
        out[static_cast<size_t>(row) * out_row_stride + out_first + column] =
            sum;
    }
}

// The row-tiled body: one warp per output column and `ple_row_tile` token rows.
//
// **Why the tile exists.** The untiled body reads the whole weight matrix once
// per token row. At the shipping chunk of 512 tokens the PLE layer's two
// projections (`[10240][2560]` and `[2560][2560]`, 65.5 MB of bf16) therefore
// pull **33.6 GB of DRAM traffic per call** - 78.6 ms at the measured 427 GB/s -
// for 33.55 GFLOP whose roofline is 1.42 ms. Measured 61.3 ms in two launches =
// 547 GFLOP/s = 2.3 % of the FFMA peak: the launch was re-reading its own
// weights, not doing arithmetic (I-149).
//
// Here a warp reads each weight element once and applies it to `ple_row_tile`
// rows, so the weight traffic falls by that factor and the arithmetic becomes a
// register-blocked FFMA loop. Every output's sum is still `i = lane,
// lane + 32, ...` in increasing order followed by the same `__shfl_down` tree,
// so the product is **bit-identical** to the untiled form - the tile changes
// which rows a warp holds, never the order of a sum.
//
// `ple_row_tile` is 4 because that is where the activation tile fits L1: 4 rows
// x 2560 f32 = 40 KB. Measured at the shipping shapes, the layer's two
// projections go 57.24 -> 14.82 ms and 3.88 -> 2.46 ms at 4; at 8 rows the
// activation tile is 80 KB, L1 thrashes, and the pair lands at 16.72 / 3.76 ms;
// at 16 rows it is 30.15 / 6.42 ms, the second one *slower* than the form it
// replaces.
//
// **A caller must not use it for a single row**: the slot loop is unrolled and
// predicated, so a one-row launch pays `ple_row_tile` times the instructions for
// one row's arithmetic. From two rows up the tile reads the weight matrix once
// where the untiled form reads it once per row, and at the real checkpoint's
// 65.5 MB of weights the launch is a DRAM pass. `ple.zig` dispatches on exactly
// that boundary (`rows >= 2`), and both arms are bit-identical so the choice is
// purely cost.
template <typename Weight>
__device__ __forceinline__ void ple_project_tiled_body(
    const float *__restrict__ x, const Weight *__restrict__ weight,
    float *__restrict__ out, int rows, int in_features, int out_features,
    int out_row_stride, int out_first) {
    const int lane = static_cast<int>(threadIdx.x) % ple_warp;
    const int warp = static_cast<int>(threadIdx.x) / ple_warp;
    const int column = static_cast<int>(blockIdx.x) * ple_warps + warp;
    const int row_first = static_cast<int>(blockIdx.y) * ple_row_tile;
    if (column >= out_features) {
        return;
    }
    const Weight *w_row = weight + static_cast<size_t>(column) * in_features;
    float sum[ple_row_tile];
    #pragma unroll
    for (int slot = 0; slot < ple_row_tile; ++slot) {
        sum[slot] = 0.0f;
    }
    for (int i = lane; i < in_features; i += ple_warp) {
        // One weight element, `ple_row_tile` rows: this reuse is the whole
        // point of the tile.
        const float w = ple_proj_weight(w_row[i]);
        #pragma unroll
        for (int slot = 0; slot < ple_row_tile; ++slot) {
            const int row = row_first + slot;
            if (row < rows) {
                sum[slot] = fmaf(x[static_cast<size_t>(row) * in_features + i],
                                 w, sum[slot]);
            }
        }
    }
    #pragma unroll
    for (int slot = 0; slot < ple_row_tile; ++slot) {
        float total = sum[slot];
        for (int offset = ple_warp / 2; offset > 0; offset /= 2) {
            total += __shfl_down_sync(0xffffffffu, total, offset);
        }
        const int row = row_first + slot;
        if (lane == 0 && row < rows) {
            out[static_cast<size_t>(row) * out_row_stride + out_first + column] =
                total;
        }
    }
}

extern "C" __global__ void __launch_bounds__(ple_threads)
ple_project(const float *__restrict__ x, const float *__restrict__ weight,
            float *__restrict__ out, int rows, int in_features,
            int out_features) {
    ple_project_body(x, weight, out, rows, in_features, out_features,
                     out_features, 0);
}

// The real checkpoint's bf16 projection weights, read where they lie: no f32
// copy of 2 x 13 MB per PLE layer, and the widening is the kernel's. The
// activation and the output stay f32.
extern "C" __global__ void __launch_bounds__(ple_threads)
ple_project_bf16(const float *__restrict__ x,
                 const __nv_bfloat16 *__restrict__ weight,
                 float *__restrict__ out, int rows, int in_features,
                 int out_features) {
    ple_project_body(x, weight, out, rows, in_features, out_features,
                     out_features, 0);
}

extern "C" __global__ void __launch_bounds__(ple_threads)
ple_project_tiled(const float *__restrict__ x, const float *__restrict__ weight,
                  float *__restrict__ out, int rows, int in_features,
                  int out_features) {
    ple_project_tiled_body(x, weight, out, rows, in_features, out_features,
                           out_features, 0);
}

extern "C" __global__ void __launch_bounds__(ple_threads)
ple_project_bf16_tiled(const float *__restrict__ x,
                       const __nv_bfloat16 *__restrict__ weight,
                       float *__restrict__ out, int rows, int in_features,
                       int out_features) {
    ple_project_tiled_body(x, weight, out, rows, in_features, out_features,
                           out_features, 0);
}

// The row-batched BF16 projection with the product rows placed in a wider
// caller buffer: `rows` is a chunk of activation rows and one launch covers
// them all. `blockIdx.y` is the row, exactly as in the contiguous form, so a
// row's sum is `ple_project_bf16`'s bit for bit; only where the row lands
// changes. The dense path reads one `[tokens][width]` accumulator per
// projection (a head block, the attention output), which is why the stride is
// a parameter and not `out_features`.
extern "C" __global__ void __launch_bounds__(ple_threads)
ple_project_bf16_rows(const float *__restrict__ x,
                      const __nv_bfloat16 *__restrict__ weight,
                      float *__restrict__ out, int rows, int in_features,
                      int out_features, int out_row_stride, int out_first) {
    ple_project_body(x, weight, out, rows, in_features, out_features,
                     out_row_stride, out_first);
}

extern "C" __global__ void __launch_bounds__(ple_threads)
ple_project_bf16_rows_tiled(const float *__restrict__ x,
                            const __nv_bfloat16 *__restrict__ weight,
                            float *__restrict__ out, int rows, int in_features,
                            int out_features, int out_row_stride, int out_first) {
    ple_project_tiled_body(x, weight, out, rows, in_features, out_features,
                           out_row_stride, out_first);
}

// The interleaved `q_proj` of a BF16 attention layer in **one launch**:
// `weight` is `[heads * 2 * head_dim, in_features]`, the checkpoint's
// `(query head, gate head)` rows, and a single token's product is written to
// `y_query[head * head_dim ..]` and `y_gate[head * head_dim ..]`.
//
// **Why one launch.** `projectQHeads`'s BF16 path issued one launch per
// (head, half) - 48 launches of `ple_project_bf16_rows` for the draft module's
// 24 heads - each covering only 256 output columns (32 blocks) of a 62.9 MB
// matrix. The host spent ~0.24 ms of the draft pass issuing them and each
// launch read a small slice at low occupancy. The converted families already
// fuse q_proj the same way (`gemv_fp8_qsplit_f32x`, `gemv_q8_qsplit_f32x`);
// this is the BF16 family's form.
//
// **The arithmetic is `ple_project_body`'s, column for column.** Each warp
// owns one output column and sums `i = lane, lane + 32, ...` in increasing
// order with the same `fmaf` and the same `ple_warp`-wide shfl_down tree, so
// every output word is bit-identical to the per-head launches it replaces.
// Only the column-to-destination mapping changes: column `c` is head
// `c / (2 * head_dim)`, half `(c % (2 * head_dim)) < head_dim` (query, the
// first `head_dim` rows of the head's block), and row `head * head_dim +
// within` of its destination buffer.
extern "C" __global__ void __launch_bounds__(ple_threads)
ple_project_bf16_qsplit(const float *__restrict__ x,
                        const __nv_bfloat16 *__restrict__ weight,
                        float *__restrict__ y_query,
                        float *__restrict__ y_gate, int heads, int head_dim,
                        int in_features) {
    const int lane = static_cast<int>(threadIdx.x) % ple_warp;
    const int warp = static_cast<int>(threadIdx.x) / ple_warp;
    const int column = static_cast<int>(blockIdx.x) * ple_warps + warp;
    const int half_block = 2 * head_dim;
    if (column >= heads * half_block) {
        return;
    }
    const __nv_bfloat16 *w_row =
        weight + static_cast<size_t>(column) * in_features;
    float sum = 0.0f;
    for (int i = lane; i < in_features; i += ple_warp) {
        sum = fmaf(x[i], ple_proj_weight(w_row[i]), sum);
    }
    for (int offset = ple_warp / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
        const int head = column / half_block;
        const int within = column - head * half_block;
        const bool query = within < head_dim;
        const int row = head * head_dim + (query ? within : within - head_dim);
        float *destination = query ? y_query : y_gate;
        destination[row] = sum;
    }
}

// Per-stream RMSNorm of the projected key and of the hidden state, the
// signed-sqrt gate, and the gated value.
//
// One block per token. The reference normalises both operands over
// `hidden_size`-sized groups (`group_size=hidden_size`), so each stream is its
// own group and is handled in turn; `1 + weight` is the reference's RMSNorm
// spelling.
// --- the block-tiled projection -------------------------------------------
//
// **Why a second projection body exists.** `ple_project_tiled_body` reads each
// weight element once per `ple_row_tile` (4) token rows, so the PLE layer's two
// projections - 65.5 MB of bf16 - are read `rows / 4` times per launch. At the
// shipping chunk that is 268 GB of weight traffic for 65.5 MB of distinct
// weights, and the device region was measured at **559.2 ms**, i.e. 480 GB/s:
// the launch was sweeping its own weights out of GDDR7, not computing (a
// 1.07 TFLOP product whose FFMA roofline is 45 ms).
//
// The traffic is `(rows / tile_rows) * weight_bytes`, so the fix is the tile and
// only the tile: a block of `ple_block_warp_rows x ple_block_warp_cols` warps
// stages a `tile_rows x stage` activation tile and a `tile_cols x stage` weight
// tile in shared memory, and every warp reuses both. `tile_rows` is 8x the old
// row tile and the block covers `ple_block_tile_rows` of them, which is what
// takes the weight traffic from 4,096 passes to `rows / tile_rows`.
//
// **The tile is measured, not chosen** (`tools/bench/ple_project_shape.cu`, the
// layer's two projections at rows 1,024 x 16 tiles = the 16,384-token chunk,
// 5 iterations after 3 warm-ups, every arm bit-identical to the shipped form):
//
// | arm | tile | device ms | vs shipped | weight traffic |
// |---|---|---:|---:|---:|
// | shipped | 4 rows a warp | 558.4 | 1.00x | 268 GB |
// | 32x16, stage 128 | 32 x 16 | 281.3 | 1.99x | 33.5 GB |
// | 64x16, stage 256 | 64 x 16 | 260.4 | 2.14x | 16.8 GB |
// | **32x32, stage 256** | **32 x 32** | **253.5** | **2.20x** | **33.5 GB** |
// | 64x32, stage 128 | 64 x 32 | 1,113.2 | 0.50x | 16.8 GB |
// | 128x16, stage 128 | 128 x 16 | 1,217.2 | 0.46x | 8.4 GB |
//
// The last two spill their accumulators, which is why the tile stops at 32 rows
// a warp block: `tile_rows x tile_cols` is bounded by the accumulator registers
// (a lane-strided sum costs `RT x CT` floats a thread, so a block of 16 warps
// holds at most 64 x 16 x 32 outputs before it spills). What was left was not
// bandwidth but **shared-memory instructions**, and the second table is that
// term's three arms - every one twice-checked, all bit-identical to the shipped
// form, and the same bench:
//
// | arm | device ms | accumulate only | staging only |
// |---|---:|---:|---:|
// | 32x32, stage 256, row-major shared | 253.5 | 131.8 | 80.3 |
// | **+ transposed tiles, 2 x `lds.128` a step** | **222.7** | **98.2** | 139.3 |
// | + the staging prefetched one stage ahead, **shipped** | **215.7** | - | - |
//
// Transposing the tiles cuts the loads a step from 16 to 4 and the accumulate from
// 131.8 to 98.2 ms, but the transposed *store* costs the staging 80.3 -> 139.3 ms,
// and that cost is not the store instructions: vectorising them too (`sts.128`,
// conflict free inside each 8-lane phase) measures **145.7 ms**, no better. What
// is left is the staging's own global traffic being issued between two barriers,
// which is why the prefetch above is worth 7 ms and not the 60 the split suggests:
// it hides latency, not traffic. The accumulate at 98.2 ms is 10.9 TF against a
// measured 26.1 TF register-only ceiling, which is the shared-memory/fma balance
// point of this tile (4 loads a step, 16 phases of shared traffic, 16 fma cycles a
// warp).
//
// **The arithmetic is unchanged, and that is a constraint, not a claim.** Each
// lane still accumulates `i = lane, lane + 32, ...` in increasing order and each
// output still ends with the same `ple_warp`-wide `__shfl_down` tree, so every
// product is bit-identical to `ple_project_tiled_body`'s - the tile changes
// which rows and columns a warp holds, never the order of a sum. Both properties
// are checked host-side (`ple.zig`, "the block-tiled projection is bit-identical
// to the lane-strided order") and in `tools/bench/ple_project_shape.cu`.
static constexpr int ple_block_rows = 8;       // rows one warp owns
static constexpr int ple_block_cols = 8;       // columns one warp owns
static constexpr int ple_block_warp_rows = 4;  // warps stacked over rows
static constexpr int ple_block_warp_cols = 4;  // warps side by side over columns
static constexpr int ple_block_stage = 128;    // k elements one stage holds
static constexpr int ple_block_threads =
    ple_warp * ple_block_warp_rows * ple_block_warp_cols;

// `out[row][col] = sum_i x[row][i] * weight[col][i]` over a block tile.
//
// `RT x CT` is the warp's tile (its accumulator count), `WR x WC` the warps in
// the block, `STAGE` the k-depth of one shared-memory stage.
//
// **Both tiles are stored transposed**, `xs[i][r]` and `ws[i][c]`, so the eight
// values a thread needs for its rows (and for its columns) are eight *contiguous*
// words: the inner step is 2 x `lds.128` a tile, four loads for 64 fmas, where the
// row-major layout needs sixteen `lds.32`. That is worth 131.8 -> 98.2 ms of
// accumulate on its own (see the table above), because this kernel is bound by
// **shared-memory instruction count**, not by shared-memory bytes: measured on
// this part, eight conflict-free `lds.32` feed 32 fmas at 13.4 TF and two
// conflict-free `lds.128` feed the same 32 fmas at **21.0 TF**, same bytes. (The
// contrast that makes it a measurement rather than a preference: the same
// 16-loads-to-4 hoist bought 0 % on `gemv_q8_rows_mma32_staged`, because that
// kernel is bandwidth-bound and its instructions are free.)
//
// **The staging is prefetched one stage ahead.** The next stage's global loads are
// issued into `xpre`/`wpre` *before* this stage is accumulated and stored into
// shared memory only after the accumulate's `__syncthreads`, so the load latency
// is spent doing arithmetic instead of parked between two barriers. It costs
// `(tile_rows + tile_cols) * STAGE / threads` floats a thread and no second shared
// buffer, and it is worth 222.7 -> 215.7 ms.
//
// **The grid is row-tile-fastest** (`blockIdx.x` walks the token rows), and that
// is a locality decision, not a convention. A block reads `tile_cols` rows of the
// weight matrix and `tile_rows` rows of the activation; the weight matrix is
// 52.4 MB at the layer's key projection and the cache is 32 MB, so a column-first
// grid (the natural `(columns, row_tiles)` launch) sweeps the whole weight once
// per row tile - 32 times a chunk, 1.69 GB of DRAM reads per 1,024-token tile
// against 52.4 MB of distinct bytes. Measured with ncu on the key projection at
// rows 1,024: L2 hit rate 68.1 %, 52.76 M read-miss sectors = 1,688 MB, and
// `long_scoreboard` 27.3 % of warp cycles. Row-fastest puts the 32 row tiles of
// one column tile in flight together, so the 164 KB weight slab they share is
// read once.
template <typename Weight, int RT, int CT, int WR, int WC, int STAGE>
__device__ __forceinline__ void ple_project_block_body(
    const float *__restrict__ x, const Weight *__restrict__ weight,
    float *__restrict__ out, int rows, int in_features, int out_features,
    int out_row_stride, int out_first) {
    constexpr int threads = ple_warp * WR * WC;
    constexpr int tile_rows = WR * RT;
    constexpr int tile_cols = WC * CT;
    // Four words of slack a row: a row start stays 16-byte aligned (the stride is
    // a multiple of 4), and the 8-lane phases a `lds.128` is split into each hit
    // eight distinct bank groups because lane `l` reads row `base + l`, i.e. bank
    // `(4 * l) % 32`.
    constexpr int stride_rows = tile_rows + 4;
    constexpr int stride_cols = tile_cols + 4;
    constexpr int prefetch_rows = (tile_rows * STAGE) / threads;
    constexpr int prefetch_cols = (tile_cols * STAGE) / threads;
    static_assert(RT % 4 == 0 && CT % 4 == 0, "a vectorised tile is 4-wide");
    static_assert(tile_rows * STAGE % threads == 0, "the stage splits the block");
    static_assert(tile_cols * STAGE % threads == 0, "the stage splits the block");
    __shared__ float xs[STAGE][stride_rows];
    __shared__ float ws[STAGE][stride_cols];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid % ple_warp;
    const int warp = tid / ple_warp;
    const int warp_row0 = (warp / WC) * RT;
    const int warp_col0 = (warp % WC) * CT;
    const int row_base = static_cast<int>(blockIdx.x) * tile_rows;
    const int col_base = static_cast<int>(blockIdx.y) * tile_cols;

    float xpre[prefetch_rows];
    float wpre[prefetch_cols];
    float acc[RT][CT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        #pragma unroll
        for (int c = 0; c < CT; ++c) {
            acc[r][c] = 0.0f;
        }
    }

    // Both stages are read by every warp of the block, so they are filled once.
    // Out-of-range rows and columns are zeroed instead of skipped: the accumulate
    // loop is unrolled and unpredicated, and a zero times any weight is the
    // identity, so a partial tile costs work and not a branch.
    //
    // **A tile wholly inside both matrices skips the predicates**, and that is
    // the whole hot path: `rows` is a multiple of `tile_rows` and the two
    // projections' `out_features` are multiples of `tile_cols`, so every block of
    // an engine chunk takes this branch. The predicate is three of the ~seven
    // instructions an element's staging costs, and staging's address/ALU work is
    // 565 M of this kernel's 1,853 M executed instructions at the key projection
    // (`ncu`, rows 1,024). Measured on the two projections at rows 1,024 x 16
    // tiles, bit-identical: 189.8 -> 175.5 ms (the row-fastest grid above is the
    // other half, 215.1 -> 189.8). The general form stays for a partial tile and
    // for the fixture's shapes.
    const bool full_tile = row_base + tile_rows <= rows &&
                           col_base + tile_cols <= out_features &&
                           in_features % STAGE == 0;
    if (full_tile) {
        #pragma unroll
        for (int index = tid; index < tile_rows * STAGE; index += threads) {
            const int r = index / STAGE;
            const int i = index % STAGE;
            xs[i][r] =
                x[static_cast<size_t>(row_base + r) * in_features + i];
        }
        #pragma unroll
        for (int index = tid; index < tile_cols * STAGE; index += threads) {
            const int c = index / STAGE;
            const int i = index % STAGE;
            ws[i][c] = ple_proj_weight(
                weight[static_cast<size_t>(col_base + c) * in_features + i]);
        }
    } else {
        for (int index = tid; index < tile_rows * STAGE; index += threads) {
            const int r = index / STAGE;
            const int i = index % STAGE;
            const int row = row_base + r;
            const bool live = row < rows && i < in_features;
            xs[i][r] = live ? x[static_cast<size_t>(row) * in_features + i] : 0.0f;
        }
        for (int index = tid; index < tile_cols * STAGE; index += threads) {
            const int c = index / STAGE;
            const int i = index % STAGE;
            const int col = col_base + c;
            const bool live = col < out_features && i < in_features;
            ws[i][c] = live ? ple_proj_weight(weight[static_cast<size_t>(col) *
                                                      in_features + i])
                            : 0.0f;
        }
    }
    __syncthreads();

    for (int k0 = 0; k0 < in_features; k0 += STAGE) {
        const int next = k0 + STAGE;
        const bool more = next < in_features;
        if (more && full_tile) {
            #pragma unroll
            for (int t = 0; t < prefetch_rows; ++t) {
                const int index = tid + t * threads;
                xpre[t] = x[static_cast<size_t>(row_base + index / STAGE) *
                                in_features + next + index % STAGE];
            }
            #pragma unroll
            for (int t = 0; t < prefetch_cols; ++t) {
                const int index = tid + t * threads;
                wpre[t] = ple_proj_weight(
                    weight[static_cast<size_t>(col_base + index / STAGE) *
                               in_features + next + index % STAGE]);
            }
        } else if (more) {
            #pragma unroll
            for (int t = 0; t < prefetch_rows; ++t) {
                const int index = tid + t * threads;
                const int r = index / STAGE;
                const int i = index % STAGE;
                const int row = row_base + r;
                const int column = next + i;
                xpre[t] = (row < rows && column < in_features)
                              ? x[static_cast<size_t>(row) * in_features + column]
                              : 0.0f;
            }
            #pragma unroll
            for (int t = 0; t < prefetch_cols; ++t) {
                const int index = tid + t * threads;
                const int c = index / STAGE;
                const int i = index % STAGE;
                const int col = col_base + c;
                const int column = next + i;
                wpre[t] = (col < out_features && column < in_features)
                              ? ple_proj_weight(
                                    weight[static_cast<size_t>(col) * in_features +
                                           column])
                              : 0.0f;
            }
        }

        #pragma unroll
        for (int j = 0; j < STAGE / ple_warp; ++j) {
            const int i = j * ple_warp + lane;
            const float4 xa = *reinterpret_cast<const float4 *>(&xs[i][warp_row0]);
            const float4 xb =
                *reinterpret_cast<const float4 *>(&xs[i][warp_row0 + 4]);
            const float4 wa = *reinterpret_cast<const float4 *>(&ws[i][warp_col0]);
            const float4 wb =
                *reinterpret_cast<const float4 *>(&ws[i][warp_col0 + 4]);
            const float xv[RT] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            const float wv[CT] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
            #pragma unroll
            for (int r = 0; r < RT; ++r) {
                #pragma unroll
                for (int c = 0; c < CT; ++c) {
                    acc[r][c] = fmaf(xv[r], wv[c], acc[r][c]);
                }
            }
        }
        __syncthreads();
        // Only now may the buffers be overwritten by the prefetched stage.
        if (more) {
            #pragma unroll
            for (int t = 0; t < prefetch_rows; ++t) {
                const int index = tid + t * threads;
                const int r = index / STAGE;
                const int i = index % STAGE;
                xs[i][r] = xpre[t];
            }
            #pragma unroll
            for (int t = 0; t < prefetch_cols; ++t) {
                const int index = tid + t * threads;
                const int c = index / STAGE;
                const int i = index % STAGE;
                ws[i][c] = wpre[t];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        #pragma unroll
        for (int c = 0; c < CT; ++c) {
            float total = acc[r][c];
            for (int offset = ple_warp / 2; offset > 0; offset /= 2) {
                total += __shfl_down_sync(0xffffffffu, total, offset);
            }
            const int row = row_base + warp_row0 + r;
            const int col = col_base + warp_col0 + c;
            if (lane == 0 && row < rows && col < out_features) {
                out[static_cast<size_t>(row) * out_row_stride + out_first + col] =
                    total;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(ple_block_threads)
ple_project_block(const float *__restrict__ x, const float *__restrict__ weight,
                  float *__restrict__ out, int rows, int in_features,
                  int out_features) {
    ple_project_block_body<float, ple_block_rows, ple_block_cols,
                           ple_block_warp_rows, ple_block_warp_cols,
                           ple_block_stage>(x, weight, out, rows, in_features,
                                            out_features, out_features, 0);
}

extern "C" __global__ void __launch_bounds__(ple_block_threads)
ple_project_bf16_block(const float *__restrict__ x,
                       const __nv_bfloat16 *__restrict__ weight,
                       float *__restrict__ out, int rows, int in_features,
                       int out_features) {
    ple_project_block_body<__nv_bfloat16, ple_block_rows, ple_block_cols,
                           ple_block_warp_rows, ple_block_warp_cols,
                           ple_block_stage>(x, weight, out, rows, in_features,
                                            out_features, out_features, 0);
}

extern "C" __global__ void __launch_bounds__(ple_threads)
ple_gate(const float *__restrict__ key, const float *__restrict__ hidden,
         const float *__restrict__ norm_key,
         const float *__restrict__ norm_query, float *__restrict__ key_normed,
         float *__restrict__ query_normed, float *__restrict__ gate_out,
         const float *__restrict__ value, float *__restrict__ gated_value,
         int hidden_size, int streams, float eps) {
    __shared__ float reduction[ple_warps + 1];
    const int token = static_cast<int>(blockIdx.x);
    const size_t hyper = static_cast<size_t>(hidden_size) * streams;
    const size_t base = static_cast<size_t>(token) * hyper;
    const float divisor = sqrtf(static_cast<float>(hidden_size));
    for (int stream = 0; stream < streams; ++stream) {
        // `offset` is the row of this (token, stream) in the [tokens, hyper]
        // buffers; the norm weights are one row per token, so they are indexed
        // by the stream only.
        const size_t offset = base + static_cast<size_t>(stream) * hidden_size;
        const size_t weight_offset = static_cast<size_t>(stream) * hidden_size;
        float key_squares = 0.0f;
        float query_squares = 0.0f;
        for (int i = static_cast<int>(threadIdx.x); i < hidden_size;
             i += ple_threads) {
            const float k = key[offset + i];
            const float q = hidden[offset + i];
            key_squares = fmaf(k, k, key_squares);
            query_squares = fmaf(q, q, query_squares);
        }
        const float key_scale =
            rsqrtf(ple_block_sum(key_squares, reduction) / hidden_size + eps);
        const float query_scale =
            rsqrtf(ple_block_sum(query_squares, reduction) / hidden_size + eps);
        float dot = 0.0f;
        for (int i = static_cast<int>(threadIdx.x); i < hidden_size;
             i += ple_threads) {
            const float k = key[offset + i] * key_scale *
                            (1.0f + norm_key[weight_offset + i]);
            const float q = hidden[offset + i] * query_scale *
                            (1.0f + norm_query[weight_offset + i]);
            key_normed[offset + i] = k;
            query_normed[offset + i] = q;
            dot = fmaf(k, q, dot);
        }
        const float scaled = ple_block_sum(dot, reduction) / divisor;
        const float magnitude = fmaxf(fabsf(scaled), 1e-6f);
        const float gate = (scaled < 0.0f ? -1.0f : 1.0f) * sqrtf(magnitude);
        const float weight = 1.0f / (1.0f + expf(-gate));
        if (threadIdx.x == 0u) {
            gate_out[static_cast<size_t>(token) * streams + stream] = gate;
        }
        for (int i = static_cast<int>(threadIdx.x); i < hidden_size;
             i += ple_threads) {
            gated_value[offset + i] =
                weight * value[static_cast<size_t>(token) * hidden_size + i];
        }
        // The next stream reuses the reduction buffer.
        __syncthreads();
    }
}

// `norm_conv` over the flattened gated value: one group per stream, per token.
extern "C" __global__ void __launch_bounds__(ple_threads)
ple_norm_conv(const float *__restrict__ gated_value,
              const float *__restrict__ weight, float *__restrict__ out,
              int hidden_size, int streams, float eps) {
    __shared__ float reduction[ple_warps + 1];
    const int token = static_cast<int>(blockIdx.x);
    const size_t hyper = static_cast<size_t>(hidden_size) * streams;
    const size_t base = static_cast<size_t>(token) * hyper;
    for (int stream = 0; stream < streams; ++stream) {
        // As in `ple_gate`: the norm weight has one row per token, not one per
        // token and stream.
        const size_t offset = base + static_cast<size_t>(stream) * hidden_size;
        const size_t weight_offset = static_cast<size_t>(stream) * hidden_size;
        float squares = 0.0f;
        for (int i = static_cast<int>(threadIdx.x); i < hidden_size;
             i += ple_threads) {
            const float x = gated_value[offset + i];
            squares = fmaf(x, x, squares);
        }
        const float scale =
            rsqrtf(ple_block_sum(squares, reduction) / hidden_size + eps);
        for (int i = static_cast<int>(threadIdx.x); i < hidden_size;
             i += ple_threads) {
            out[offset + i] = gated_value[offset + i] * scale *
                              (1.0f + weight[weight_offset + i]);
        }
        __syncthreads();
    }
}

// The dilated depthwise conv, `silu`, and the injection into the residual.
//
// The window is `[conv_state | normed]`, so the conv of a fresh prefill reads
// the zeroed state (the reference pads with zeros) and a decode step reads the
// ring buffer the previous step left. One thread per channel, so every tap load
// is coalesced across the block.
extern "C" __global__ void __launch_bounds__(ple_threads)
ple_conv_apply(const float *__restrict__ gated_value,
               const float *__restrict__ normed, const float *__restrict__ taps,
               const float *__restrict__ state, float *__restrict__ out,
               float *__restrict__ hyper, int tokens, int channels, int kernel,
               int dilation, int state_len) {
    const int channel =
        static_cast<int>(blockIdx.x) * ple_threads + static_cast<int>(threadIdx.x);
    const int token = static_cast<int>(blockIdx.y);
    if (channel >= channels) {
        return;
    }
    const float *channel_taps = taps + static_cast<size_t>(channel) * kernel;
    const float *channel_state = state + static_cast<size_t>(channel) * state_len;
    float total = 0.0f;
    for (int j = 0; j < kernel; ++j) {
        const int position = token + j * dilation;
        const float value =
            (position < state_len)
                ? channel_state[position]
                : normed[static_cast<size_t>(position - state_len) * channels + channel];
        total = fmaf(channel_taps[j], value, total);
    }
    const size_t index = static_cast<size_t>(token) * channels + channel;
    const float conv = total / (1.0f + expf(-total));
    const float value = gated_value[index] + conv;
    out[index] = value;
    // Each (token, channel) is written by exactly one thread, so the residual
    // update needs no atomic.
    hyper[index] = hyper[index] + value;
}

// Keeps the last `state_len` columns of `[state | normed]` as the next state.
// One thread per channel reads its whole ring before writing any of it, so the
// left shift never overwrites a value it still needs.
extern "C" __global__ void __launch_bounds__(ple_threads)
ple_conv_state(const float *__restrict__ normed, float *__restrict__ state,
               int tokens, int channels, int state_len) {
    const int channel =
        static_cast<int>(blockIdx.x) * ple_threads + static_cast<int>(threadIdx.x);
    if (channel >= channels) {
        return;
    }
    float *channel_state = state + static_cast<size_t>(channel) * state_len;
    float keep[ple_state_max];
    for (int k = 0; k < state_len; ++k) {
        const int position = tokens + k;
        keep[k] = (position < state_len)
                      ? channel_state[position]
                      : normed[static_cast<size_t>(position - state_len) * channels + channel];
    }
    for (int k = 0; k < state_len; ++k) {
        channel_state[k] = keep[k];
    }
}

// The conv ring after each row but the last: the verify's per-row restore points
// (`model/snapshot.zig`'s `RowPoints`). One thread per channel writes
// `tokens - 1` rings, `shadow_stride_bytes` apart from `shadow_base`; row `r` is
// the ring after the batch's rows `0..r` have been consumed, which is the state
// `ple_conv_state` leaves at `tokens = r + 1`.
//
// **The live ring has not moved yet.** This reads `state` as the batch started
// from it and `normed` as the batch's `[tokens, channels]` buffer, so it runs
// before `ple_conv_state` overwrites the ring. Every value written is a byte the
// per-row loop's `copy_d_to_d` copied after row `r`, so the shadows are
// bit-identical to the sequential states.
extern "C" __global__ void __launch_bounds__(ple_threads)
ple_conv_shadows(const float *__restrict__ normed,
                 const float *__restrict__ state,
                 float *__restrict__ shadow_base, int tokens, int channels,
                 int state_len, unsigned long long shadow_stride_bytes,
                 unsigned long long ring_bytes) {
    const int channel =
        static_cast<int>(blockIdx.x) * ple_threads + static_cast<int>(threadIdx.x);
    if (channel >= channels) {
        return;
    }
    // The live ring is a driver allocation rounded up to 4 KiB, and
    // `ple_conv_state` never writes that padding: the per-row copy this launch
    // replaces carried zeros there, so the shadows write them too.
    const int ring_words = static_cast<int>(ring_bytes / sizeof(float));
    const int logical_words = channels * state_len;
    assert(logical_words <= ring_words and ring_bytes % sizeof(float) == 0);
    const float *channel_state = state + static_cast<size_t>(channel) * state_len;
    for (int row = 0; row + 1 < tokens; ++row) {
        const int consumed = row + 1;
        float *destination =
            reinterpret_cast<float *>(reinterpret_cast<char *>(shadow_base) +
                                      static_cast<size_t>(row) * shadow_stride_bytes);
        float *channel_destination =
            destination + static_cast<size_t>(channel) * state_len;
        for (int k = 0; k < state_len; ++k) {
            const int position = consumed + k;
            channel_destination[k] =
                (position < state_len)
                    ? channel_state[position]
                    : normed[static_cast<size_t>(position - state_len) * channels +
                             channel];
        }
        for (int word = logical_words + channel; word < ring_words;
             word += channels) {
            destination[word] = 0.0f;
        }
    }
}
