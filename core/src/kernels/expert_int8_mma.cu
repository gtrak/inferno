// The prefill expert GEMM: NVFP4 weights widened to int8 **inside the kernel**,
// int8 by `Q8_1` activations, an int32 accumulator per 16-element weight block,
// and the block scale applied once after it. The activation's scale is also one
// per 16 elements, so the activation grid is as fine as the weight grid.
//
// The contract this implements is measured, not invented, and every part of it
// has a source:
//
// * `core/src/weights/expert_int8.zig` is the arithmetic. A weight value is
//   `2 * e2m1` (`|v| <= 12`, exact in i8) and its block scale is
//   `e4m3 * (scale_2 / 2)`, one per 16 contracted elements - so the requant is
//   bit-identical to the FP4 weight and the block scale multiplies the int32
//   accumulator once per block, never per element (worst 8.0e-8, against
//   1.762e-4 for per-element folding).
// * `.agents/design/regime-change.md` Decision 2 is why the widening is here
//   and not in memory: int8 weights are 45.67 GB/s of fetch for the 2,298 t/s
//   bar against a 28.07 GB/s four-slice ceiling. Materialised int8 does not
//   fit, so the 4-bit bytes are read and widened per tile, in shared.
// * Decision 3 / "The price" is the shape. `mma.m8n8k16...s8.s8.s32` has k=16
//   exactly, so one MMA is one weight block and never straddles two;
//   `m16n8k32` straddles two and needs a second accumulator or a per-32 scale.
//   `tools/bench/mma_price.cu` prices that instruction at 48.33 TFLOP/s on a
//   plain 64x64x32 tile - which is the tile below, carrying the widening and
//   the per-block epilogue the priced kernel did not.
//
// One launch covers all 1,280 gate|up columns of one expert (both projections
// read the same activation rows), and one covers the 2,560 down columns. The
// weights and their scales arrive as **pointers the caller resolved** - the
// engine's expert slabs are pool slots, not a uniform stride - and the two row
// maps are optional: `activation_rows` gathers from a token-order `Q8_1` plane,
// `destination_rows` scatters the down product straight into `moe_expert_out`'s
// combine layout. With both maps the caller needs no gather, no scatter and no
// per-expert copy; without them the kernel is the contiguous form the
// microbenchmark times (`tools/bench/expert_int8_grouped.cu`).
//
// What it measures, so the next lane starts from the number rather than the
// price: at the grouped shape of a 4,096-token chunk (512 experts, ~64 rows
// each, 68 % tile fill) this kernel runs at **26.8 TFLOP/s** on the padded FLOP
// and 0.207 ms/token for the family, against the priced 48.33 TFLOP/s and
// 0.078 ms/token. The gap decomposes, measured arm by arm in
// `tools/bench/expert_int8_grouped.cu`: **1.54x** for the widening and the int8
// staging (48.33 -> 31.40 TFLOP/s, `tools/bench/expert_int8_mma_control.cu`),
// **1.14x** for the per-block epilogue (31.40 -> 27.64), and **1.23x** for the
// grouping's tile fill. The widening is therefore the largest single cost, and
// its shape says why: one table lookup per packed byte is a data-dependent
// 16-bit shared read, so the lookups conflict on banks.
//
// The accumulation order is the reference's, deliberately: k-tiles are walked
// in increasing order and inside a tile the low 16 contracted elements come
// before the high 16, so for one output element the f32 adds happen in the same
// order `expert_int8.dotInt8Row` performs them. `__fadd_rn`/`__fmul_rn` are
// used where a contractible `a * b + c` would let nvcc fuse the epilogue into an
// FFMA and change the bits - the reference does not fuse, so neither does this.

#include <cstdint>

namespace {

// Output tile: the priced tile, unchanged - 64x64 of the output per block, four
// warps in a 2x2 arrangement, each owning 32x32 = 4x4 MMA tiles.
constexpr int kRowsPerTile = 64;
constexpr int kColsPerTile = 64;
constexpr int kMmaRowsPerWarp = 32;
constexpr int kMmaColsPerWarp = 32;
constexpr int kMmaTiles = kMmaRowsPerWarp / 8;

// Contracted elements staged per shared tile, and the padding that keeps the
// eight rows a warp reads a fragment from on disjoint banks. 32 contracted
// elements is two weight blocks, so the inner loop flushes the int32
// accumulator twice per shared tile.
constexpr int kContractedTile = 32;
constexpr int kSharedStride = kContractedTile + 4;

constexpr int kThreadsPerBlock = 128;

// Contracted elements per weight block (`expert_int8.block_size`).
constexpr int kWeightBlock = 16;

// Activation elements per activation scale
// (`expert_int8.activation_block_size`): **16, one per weight block**, so the
// activation grid is as fine as the weight grid it multiplies. At 32 the arm
// measured 0.05604 KLD against basalt's 0.05568 bar (lane DR) and the scale was
// the one lossy step left; one scale per 32 activated elements is a grid
// `amax/254` coarse, which an outlier in a block widens for its 31 neighbours.
constexpr int kActivationBlock = 16;

// Activation elements one quantiser warp covers: two activation blocks, so the
// block a lane's value belongs to is `lane / kActivationBlock` and the amax
// reduction is a half-warp shuffle.
constexpr int kActivationCluster = 2 * kActivationBlock;

// The shared state one block needs: two operand tiles, the block scales for the
// current shared tile, and the two decode tables.
struct BlockTiles {
  int8_t activations[kRowsPerTile * kSharedStride];
  int8_t weights[kColsPerTile * kSharedStride];
  // `weight_scales[half][column]`: the E4M3 byte times `scale_2 / 2`, formed
  // once per shared tile - two weight blocks per tile, so two rows.
  float weight_scales[2][kColsPerTile];
  // `activation_scales[step][row]`: one per activation block, and a shared tile
  // is two weight blocks deep - the same two steps the weight scales use.
  float activation_scales[2][kRowsPerTile];
  // One packed byte to its two int8 values, low nibble first.
  uint16_t pair_by_byte[256];
  float scale_by_byte[256];
};

/// Decodes one E4M3 byte exactly as `quant.f8_e4m3_to_f32` does.
///
/// The reference forms `(1 + mantissa/8) * 2^(exponent-7)` in f32, which is
/// exact, and `mantissa * 2^-9` for the subnormal range, also exact - so the
/// bit construction below is the same number and not an approximation of it.
/// `0x7f`/`0xff` are the format's only NaN codes and the reference returns
/// `nan(f32)` for them regardless of sign.
__device__ __forceinline__ float e4m3ToF32(uint32_t bits) {
  const uint32_t sign = (bits & 0x80u) << 24;
  const uint32_t exponent = (bits >> 3) & 0x0fu;
  const uint32_t mantissa = bits & 0x07u;
  if (exponent == 0x0fu && mantissa == 0x07u) {
    return __uint_as_float(0x7fc00000u);
  }
  if (exponent == 0) {
    const uint32_t pattern = mantissa == 0 ? 0u : (118u << 23) | (mantissa << 20);
    return __uint_as_float(pattern | sign);
  }
  return __uint_as_float(((127u - 7u + exponent) << 23) | (mantissa << 20) | sign);
}

/// Fills the block's two decode tables. Called before the first tile; every
/// thread takes a strided share, so 256 entries cost two stores each.
///
/// The value table is `expert_int8.values_by_code`: the E2M1 magnitude doubled,
/// which is what makes the requant exact, with code 8 (E2M1's negative zero)
/// stored as `0` because int8 has no signed zero and no sum can tell.
__device__ __forceinline__ void buildTables(BlockTiles& tiles) {
  const int8_t magnitudes[8] = {0, 1, 2, 3, 4, 6, 8, 12};
  for (int packed = threadIdx.x; packed < 256; packed += kThreadsPerBlock) {
    const int low_nibble = packed & 0x0f;
    const int high_nibble = (packed >> 4) & 0x0f;
    const int8_t low =
        low_nibble < 8 ? magnitudes[low_nibble] : -magnitudes[low_nibble & 0x07];
    const int8_t high =
        high_nibble < 8 ? magnitudes[high_nibble] : -magnitudes[high_nibble & 0x07];
    tiles.pair_by_byte[packed] =
        static_cast<uint16_t>((static_cast<uint32_t>(low) & 0xffu) |
                              ((static_cast<uint32_t>(high) & 0xffu) << 8));
    tiles.scale_by_byte[packed] = e4m3ToF32(static_cast<uint32_t>(packed));
  }
}

/// One `mma.sync.aligned.m8n8k16` int8 step, accumulating in place.
///
/// Fragment layout, confirmed against the CPU reference in
/// `tools/bench/mma_price.cu`: with `group = lane>>2` and `quad = lane&3`,
///   A: one .b32 = 4 int8 at row `group`, contracted `quad*4 + {0..3}`
///   B: one .b32 = 4 int8 at column `group`, contracted `quad*4 + {0..3}`
///   C: two .s32 at row `group`, columns `quad*2 + {0,1}`
__device__ __forceinline__ void mmaM8N8K16(int32_t (&accumulator)[2], uint32_t a,
                                          uint32_t b) {
  asm volatile(
      "mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 "
      "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
      : "+r"(accumulator[0]), "+r"(accumulator[1])
      : "r"(a), "r"(b));
}

/// Computes one 64x64 output tile: `out += activations @ weights^T`, with the
/// 4-bit weights widened to int8 as they are staged.
///
/// `activation_rows` maps the tile's row index to the `Q8_1` plane's row and is
/// null when the caller's rows are already contiguous; `destination_rows` does
/// the same for the output and is null for a contiguous product. `row_count`
/// is how many of the tile's 64 rows are real: the rest are zero in shared and
/// their output is not written, so a row count that is not a multiple of 64
/// pays the padding in MMA work and nothing else.
__device__ __forceinline__ void multiplyTile(
    BlockTiles& tiles,
    const int8_t* __restrict__ activations,
    const float* __restrict__ activation_scales,
    const int32_t* __restrict__ activation_rows,
    const uint8_t* __restrict__ packed_weights,
    const uint8_t* __restrict__ weight_scales,
    float tensor_scale,
    float* __restrict__ out,
    const int32_t* __restrict__ destination_rows,
    int contracted,
    int out_ld,
    int row_count,
    int out_column,
    long row_origin) {
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int group = lane >> 2;
  const int quad = lane & 3;
  const int warp_row = (warp / 2) * kMmaRowsPerWarp;
  const int warp_col = (warp % 2) * kMmaColsPerWarp;

  // The two global loads per thread per shared tile: 16 activation bytes and 8
  // packed weight bytes. Both are vector aligned because the row strides are
  // (2,560 / 1,280 and 640 / 320 bytes) and the tile offset is a multiple of
  // the vector width.
  const int load_row = threadIdx.x / 2;
  const int load_half = threadIdx.x % 2;

  const float half_scale = tensor_scale * 0.5f;
  const int activation_scale_ld = contracted / kActivationBlock;
  const int weight_scale_ld = contracted / kWeightBlock;

  float sums[kMmaTiles][kMmaTiles][2];
#pragma unroll
  for (int mi = 0; mi < kMmaTiles; ++mi) {
#pragma unroll
    for (int ni = 0; ni < kMmaTiles; ++ni) {
      sums[mi][ni][0] = 0.0f;
      sums[mi][ni][1] = 0.0f;
    }
  }

  for (int tile_start = 0; tile_start < contracted; tile_start += kContractedTile) {
    // 64 rows of 32 int8 activations: one 16-byte load per thread, through the
    // row map when the caller's plane is in token order.
    {
      const int tile_row = load_row;
      uint4 loaded = make_uint4(0u, 0u, 0u, 0u);
      if (tile_row < row_count) {
        // The row map when the caller has one, and `row_origin + tile_row` when
        // it does not: the contiguous form passes an unoffset plane, so a
        // tile-local index would read the first tile's activations for every
        // tile - the load half of the same origin defect the store had (I-148).
        const long row =
            activation_rows == nullptr
                ? row_origin + static_cast<long>(tile_row)
                : static_cast<long>(activation_rows[tile_row]);
        loaded = *reinterpret_cast<const uint4*>(
            activations + row * contracted + tile_start + load_half * 16);
      }
      int* destination = reinterpret_cast<int*>(
          &tiles.activations[tile_row * kSharedStride + load_half * 16]);
      destination[0] = static_cast<int>(loaded.x);
      destination[1] = static_cast<int>(loaded.y);
      destination[2] = static_cast<int>(loaded.z);
      destination[3] = static_cast<int>(loaded.w);
    }
    // 64 columns of 16 packed weight bytes: one 8-byte load per thread, widened
    // through the pair table into 16 int8 values.
    {
      const int tile_column = load_row;
      const uint2 loaded = *reinterpret_cast<const uint2*>(
          packed_weights + static_cast<long>(tile_column) * (contracted / 2) +
          tile_start / 2 + load_half * 8);
      const uint32_t bytes[2] = {loaded.x, loaded.y};
      int* destination = reinterpret_cast<int*>(
          &tiles.weights[tile_column * kSharedStride + load_half * 16]);
#pragma unroll
      for (int word = 0; word < 4; ++word) {
        const uint32_t packed = bytes[word / 2] >> ((word % 2) * 16);
        const uint32_t first = tiles.pair_by_byte[packed & 0xffu];
        const uint32_t second = tiles.pair_by_byte[(packed >> 8) & 0xffu];
        destination[word] = static_cast<int>(first | (second << 16));
      }
    }
    // The two weight blocks of this shared tile, decoded once per column: the
    // halved tensor scale is what pays for the doubled weight values, so the
    // product below is the checkpoint's own block scale.
    {
      const int tile_column = threadIdx.x / 2;
      const int block = threadIdx.x % 2;
      const uint8_t byte =
          weight_scales[static_cast<long>(tile_column) * weight_scale_ld +
                        tile_start / kWeightBlock + block];
      tiles.weight_scales[block][tile_column] =
          __fmul_rn(tiles.scale_by_byte[byte], half_scale);
    }
    // One activation scale per row per activation block: the shared tile spans
    // two of them, so 128 threads carry the 2 x 64 words the tile needs.
    if (threadIdx.x < 2 * kRowsPerTile) {
      const int tile_row = threadIdx.x / 2;
      const int step = threadIdx.x % 2;
      const int block = (tile_start / kContractedTile) * 2 + step;
      tiles.activation_scales[step][tile_row] =
          tile_row < row_count
              ? activation_scales[static_cast<long>(activation_rows == nullptr
                                                        ? row_origin + tile_row
                                                        : activation_rows[tile_row]) *
                                      activation_scale_ld + block]
              : 0.0f;
    }
    __syncthreads();

    // Two weight blocks per shared tile, one accumulator flush each.
#pragma unroll
    for (int step = 0; step < kContractedTile / kWeightBlock; ++step) {
      const int step_start = step * kWeightBlock;
      uint32_t a_fragments[kMmaTiles];
      uint32_t b_fragments[kMmaTiles];
#pragma unroll
      for (int mi = 0; mi < kMmaTiles; ++mi) {
        a_fragments[mi] = *reinterpret_cast<const uint32_t*>(
            &tiles.activations[(warp_row + mi * 8 + group) * kSharedStride +
                               step_start + quad * 4]);
      }
#pragma unroll
      for (int ni = 0; ni < kMmaTiles; ++ni) {
        b_fragments[ni] = *reinterpret_cast<const uint32_t*>(
            &tiles.weights[(warp_col + ni * 8 + group) * kSharedStride +
                           step_start + quad * 4]);
      }
      int32_t block_sums[kMmaTiles][kMmaTiles][2] = {};
#pragma unroll
      for (int mi = 0; mi < kMmaTiles; ++mi) {
#pragma unroll
        for (int ni = 0; ni < kMmaTiles; ++ni) {
          mmaM8N8K16(block_sums[mi][ni], a_fragments[mi], b_fragments[ni]);
        }
      }
      // The one scale multiply per block, after the int32 accumulator, in the
      // reference's order: `sums += q * (block_scale * activation_scale)`.
#pragma unroll
      for (int ni = 0; ni < kMmaTiles; ++ni) {
        const int column = warp_col + ni * 8 + quad * 2;
        const float first = tiles.weight_scales[step][column];
        const float second = tiles.weight_scales[step][column + 1];
        // The step's own activation block: block `step` of the shared tile is
        // activation block `2 * tile + step`, which is what was staged above.
#pragma unroll
        for (int mi = 0; mi < kMmaTiles; ++mi) {
          const float activation_scale =
              tiles.activation_scales[step][warp_row + mi * 8 + group];
          sums[mi][ni][0] = __fadd_rn(
              sums[mi][ni][0],
              __fmul_rn(__int2float_rn(block_sums[mi][ni][0]),
                        __fmul_rn(first, activation_scale)));
          sums[mi][ni][1] = __fadd_rn(
              sums[mi][ni][1],
              __fmul_rn(__int2float_rn(block_sums[mi][ni][1]),
                        __fmul_rn(second, activation_scale)));
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < kMmaTiles; ++mi) {
    const int row = warp_row + mi * 8 + group;
    if (row < row_count) {
      const long destination_row =
          destination_rows == nullptr ? row_origin + static_cast<long>(row)
                                      : static_cast<long>(destination_rows[row]);
      float* destination =
          out + destination_row * out_ld + out_column;
#pragma unroll
      for (int ni = 0; ni < kMmaTiles; ++ni) {
        const int column = warp_col + ni * 8 + quad * 2;
        destination[column] = sums[mi][ni][0];
        destination[column + 1] = sums[mi][ni][1];
      }
    }
  }
}

/// `Q8_1`-quantises one warp's 32 elements of one row - **two** activation
/// blocks - and writes both.
///
/// The quantiser is `expert_int8.quantizeActivationRow`: `scale = amax / 127`,
/// `round(x / scale)` half away from zero, and a block of zeros gets `scale = 1`
/// so a zero survives as zero. The amax reduction is a shuffle over offsets
/// 8..1, which never crosses the half-warp boundary, so lanes 0-15 reduce their
/// own block and lanes 16-31 theirs: one warp, two scales, and the division is
/// the reference's own (correctly rounded).
__device__ __forceinline__ void quantizeCluster(float value, int lane,
                                               int8_t* values, float* scales,
                                               long row, int start,
                                               int quantized_columns,
                                               int blocks_per_row,
                                               int block) {
  float largest = fabsf(value);
  for (int offset = kActivationBlock / 2; offset > 0; offset /= 2) {
    largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
  }
  const float scale = largest > 0.0f ? largest / 127.0f : 1.0f;
  const float scaled = value / scale;
  const float clamped = fminf(127.0f, fmaxf(-127.0f, roundf(scaled)));
  values[row * quantized_columns + start + lane] = static_cast<int8_t>(clamped);
  if (lane % kActivationBlock == 0) {
    scales[row * blocks_per_row + block + lane / kActivationBlock] = scale;
  }
}

}  // namespace

/// `Q8_1`-quantises a whole f32 activation plane, row by row, in place of a
/// gather: the GEMM above reads it through `activation_rows`.
///
/// One launch per layer over `rows` token rows, so a chunk quantises 4,096 rows
/// once instead of 40,960 gathered ones ten times over. `columns` is a multiple
/// of 128 for the expert shape (2,560 = 80 blocks = twenty blocks of four
/// warps), which is what makes the flat block index a division by twenty.
extern "C" __global__ void __launch_bounds__(kThreadsPerBlock)
expert_int8_quantize_rows(const float* __restrict__ source,
                          int8_t* __restrict__ values_out,
                          float* __restrict__ scales_out, int columns,
                          int rows) {
  const int clusters_per_row = columns / kActivationCluster;
  const int groups_per_row = clusters_per_row / 4;
  const int row = static_cast<int>(blockIdx.x) / groups_per_row;
  if (row >= rows) {
    return;
  }
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int cluster =
      (static_cast<int>(blockIdx.x) % groups_per_row) * 4 + warp;
  const int start = cluster * kActivationCluster;
  const float value = source[static_cast<long>(row) * columns + start + lane];
  quantizeCluster(value, lane, values_out, scales_out, row, start, columns,
                  columns / kActivationBlock, cluster * 2);
}

/// Gate and up for one expert, in one launch: both projections read the same
/// activation rows, so fusing them halves the activation traffic and the block
/// count. `grid = (row_tiles, 2 * columns / 64)`, and `out` is the interleaved
/// `[row][gate | up]` layout `moe_silu_mul` reads.
extern "C" __global__ void __launch_bounds__(kThreadsPerBlock)
expert_int8_mma_gate_up(const int8_t* __restrict__ activations,
                       const float* __restrict__ activation_scales,
                       const int32_t* __restrict__ activation_rows,
                       const uint8_t* __restrict__ gate_packed,
                       const uint8_t* __restrict__ gate_scales,
                       float gate_scale_2,
                       const uint8_t* __restrict__ up_packed,
                       const uint8_t* __restrict__ up_scales,
                       float up_scale_2, float* __restrict__ out,
                       int contracted, int columns_per_projection, int rows) {
  const int row_base = static_cast<int>(blockIdx.x) * kRowsPerTile;
  if (row_base >= rows) {
    return;
  }
  const int row_count = min(kRowsPerTile, rows - row_base);
  const int tiles_per_projection = columns_per_projection / kColsPerTile;
  const int projection = blockIdx.y / tiles_per_projection;
  const int column_tile =
      static_cast<int>(blockIdx.y % tiles_per_projection) * kColsPerTile;
  // The column tile inside the projection: the weight and scale rows it covers.
  const uint8_t* packed = projection == 0 ? gate_packed : up_packed;
  const uint8_t* scales = projection == 0 ? gate_scales : up_scales;

  __shared__ BlockTiles tiles;
  buildTables(tiles);
  __syncthreads();

  multiplyTile(tiles, activations, activation_scales,
               activation_rows == nullptr ? nullptr : activation_rows + row_base,
               packed + static_cast<long>(column_tile) * (contracted / 2),
               scales + static_cast<long>(column_tile) * (contracted / kWeightBlock),
               projection == 0 ? gate_scale_2 : up_scale_2, out, nullptr,
               contracted, columns_per_projection * 2, row_count,
               projection * columns_per_projection + column_tile,
               static_cast<long>(row_base));
}

/// The down projection for one expert.
///
/// `destination_rows` scatters the product straight into the combine layout the
/// shared expert and the GEMV path both wrote, so no second pass touches it.
extern "C" __global__ void __launch_bounds__(kThreadsPerBlock)
expert_int8_mma_down(const int8_t* __restrict__ activations,
                     const float* __restrict__ activation_scales,
                     const int32_t* __restrict__ activation_rows,
                     const uint8_t* __restrict__ packed_weights,
                     const uint8_t* __restrict__ weight_scales,
                     float tensor_scale, float* __restrict__ out,
                     const int32_t* __restrict__ destination_rows,
                     int contracted, int columns, int rows) {
  const int row_base = static_cast<int>(blockIdx.x) * kRowsPerTile;
  if (row_base >= rows) {
    return;
  }
  const int column_tile = static_cast<int>(blockIdx.y) * kColsPerTile;

  __shared__ BlockTiles tiles;
  buildTables(tiles);
  __syncthreads();

  multiplyTile(tiles, activations, activation_scales,
               activation_rows == nullptr ? nullptr : activation_rows + row_base,
               packed_weights +
                   static_cast<long>(column_tile) * (contracted / 2),
               weight_scales +
                   static_cast<long>(column_tile) * (contracted / kWeightBlock),
               tensor_scale, out,
               destination_rows == nullptr ? nullptr : destination_rows + row_base,
               contracted, columns, min(kRowsPerTile, rows - row_base),
               column_tile, static_cast<long>(row_base));
}

/// `silu(gate) * up` quantised to `Q8_1`: the down projection's activation.
///
/// `gate_up` is the interleaved `[row][gate | up]` product the launch above
/// wrote, so the row stride is `2 * columns`. One block of 128 threads serves
/// four activation blocks of one gathered row, which makes `quantized_columns`
/// a multiple of 128 at the expert shape (640 = 20 blocks = five groups).
extern "C" __global__ void __launch_bounds__(kThreadsPerBlock)
expert_int8_silu_mul_quantize(const float* __restrict__ gate_up,
                              int8_t* __restrict__ values_out,
                              float* __restrict__ scales_out,
                              int columns,
                              int quantized_columns,
                              int row_count) {
  const int clusters_per_row = quantized_columns / kActivationCluster;
  const int groups_per_row = clusters_per_row / 4;
  const int row = static_cast<int>(blockIdx.x) / groups_per_row;
  if (row >= row_count) {
    return;
  }
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int cluster =
      (static_cast<int>(blockIdx.x) % groups_per_row) * 4 + warp;
  const int start = cluster * kActivationCluster;

  const float* gate = gate_up + static_cast<long>(row) * columns * 2 + start;
  const float gated = gate[lane] / (1.0f + expf(-gate[lane]));
  const float value = gated * gate[columns + lane];
  quantizeCluster(value, lane, values_out, scales_out, row, start,
                  quantized_columns, quantized_columns / kActivationBlock,
                  cluster * 2);
}

// ---------------------------------------------------------------------------
// The **grouped** forms: one launch per batch of experts instead of one per
// expert, which is the launch granularity the forward pays for.
//
// The obstacle is that a slab is a tier pool slot resolved by pointer, so a
// grouped launch cannot name its weights in the parameter list. It reads them
// from a device table instead, in the layout `forward_arena.groupedTableBytes`
// already sizes: per batch, `capacity` slot-major six-word base groups
// (`gate_packed, gate_scales, up_packed, up_scales, down_packed, down_scales`),
// then `capacity` three-float tensor scales (`gate_2, up_2, down_2`).
//
// The grid is **flat over the batch's 64-row tiles**, so a batch covers exactly
// `sum(ceil(rows_e / 64))` tiles and no block is launched for a row that does
// not exist. `tile_slot`, `tile_first` and `tile_live` are that map: which table
// slot a tile belongs to, the gathered row it starts at, and how many of its 64
// rows are live. The arithmetic is `multiplyTile`'s unchanged, so a grouped
// product is the per-expert product bit for bit.

/// One batch's gate and up: `grid = (tile_count, 2 * columns / 64)`.
extern "C" __global__ void __launch_bounds__(kThreadsPerBlock)
expert_int8_mma_gate_up_batch(const int8_t* __restrict__ activations,
                              const float* __restrict__ activation_scales,
                              const int32_t* __restrict__ activation_rows,
                              const uint64_t* __restrict__ bases,
                              const float* __restrict__ tensor_scales,
                              const int32_t* __restrict__ tile_slot,
                              const int32_t* __restrict__ tile_first,
                              const int32_t* __restrict__ tile_live,
                              float* __restrict__ out, int contracted,
                              int columns_per_projection, int capacity,
                              int tile_count) {
  const int index = static_cast<int>(blockIdx.x);
  if (index >= tile_count) {
    return;
  }
  const int slot = tile_slot[index];
  const int row_base = tile_first[index];
  const int row_count = tile_live[index];
  const int tiles_per_projection = columns_per_projection / kColsPerTile;
  const int projection = blockIdx.y / tiles_per_projection;
  const int column_tile =
      static_cast<int>(blockIdx.y % tiles_per_projection) * kColsPerTile;
  // `groupedBatchProducts`' layout: six `capacity`-wide base planes, then three
  // `capacity`-wide scale planes, so the plane index is the base's ordinal.
  const uint8_t* packed = reinterpret_cast<const uint8_t*>(
      bases[(projection == 0 ? 0 : 2) * capacity + slot]);
  const uint8_t* scales = reinterpret_cast<const uint8_t*>(
      bases[(projection == 0 ? 1 : 3) * capacity + slot]);

  __shared__ BlockTiles tiles;
  buildTables(tiles);
  __syncthreads();

  multiplyTile(tiles, activations, activation_scales,
               activation_rows == nullptr ? nullptr : activation_rows + row_base,
               packed + static_cast<long>(column_tile) * (contracted / 2),
               scales + static_cast<long>(column_tile) * (contracted / kWeightBlock),
               tensor_scales[projection * capacity + slot], out, nullptr,
               contracted,
               columns_per_projection * 2, row_count,
               projection * columns_per_projection + column_tile,
               static_cast<long>(row_base));
}

/// One batch's down projection: `grid = (tile_count, columns / 64)`. The
/// product scatters through `destination_rows`, which is already absolute, so
/// this form needs no row origin.
extern "C" __global__ void __launch_bounds__(kThreadsPerBlock)
expert_int8_mma_down_batch(const int8_t* __restrict__ activations,
                           const float* __restrict__ activation_scales,
                           const uint64_t* __restrict__ bases,
                           const float* __restrict__ tensor_scales,
                           const int32_t* __restrict__ tile_slot,
                           const int32_t* __restrict__ tile_first,
                           const int32_t* __restrict__ tile_live,
                           float* __restrict__ out,
                           const int32_t* __restrict__ destination_rows,
                           int contracted, int columns, int capacity,
                           int tile_count) {
  const int index = static_cast<int>(blockIdx.x);
  if (index >= tile_count) {
    return;
  }
  const int slot = tile_slot[index];
  const int row_base = tile_first[index];
  const int row_count = tile_live[index];
  const int column_tile = static_cast<int>(blockIdx.y) * kColsPerTile;
  // The down activation is the batch's flat `[row][intermediate]` plane, so the
  // slot's rows are a row offset and not a map.
  const long row_offset = static_cast<long>(row_base);

  __shared__ BlockTiles tiles;
  buildTables(tiles);
  __syncthreads();

  multiplyTile(tiles, activations + row_offset * contracted,
               activation_scales +
                   row_offset * (contracted / kActivationBlock),
               nullptr,
               reinterpret_cast<const uint8_t*>(bases[4 * capacity + slot]) +
                   static_cast<long>(column_tile) * (contracted / 2),
               reinterpret_cast<const uint8_t*>(bases[5 * capacity + slot]) +
                   static_cast<long>(column_tile) * (contracted / kWeightBlock),
               tensor_scales[2 * capacity + slot], out,
               destination_rows == nullptr ? nullptr
                                           : destination_rows + row_base,
               contracted, columns, row_count, column_tile,
               static_cast<long>(row_base));
}
