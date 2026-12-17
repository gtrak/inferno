// The routed-expert decode DOWN GEMV (`gemv_nvfp4_f32_split_grouped`,
// `n=2560 k=640`, 10 experts) against the fused gate/up's 398 GB/s.
//
// The question, in one line: `gemv_nvfp4_f32_split_grouped` streams the down
// shape at 336 GB/s where the fused gate/up kernel reaches 398 GB/s on the same
// per-byte arithmetic - which term is the difference, and what bit-identical
// swing removes it?
//
// Arms (6 cold copies, median of rounds launches). `down` is n=2560 k=640,
// `gate/up` is n=640 k=2560, both 10 groups:
//
//   ship (control)        the shipped grouped kernel on the down shape
//   weight-only           the same 16 B weight and 2 B scale loads on the same
//                         grid, trivial body: the access pattern's own ceiling
//   stage-trivial         the shipped stage load, table fill and sync, but a
//                         trivial body: what the prologue alone costs
//   stage-hot-x           shipped body, every unit reading `stage + 0`
//   stage-no-table        shipped body against a constant-1 decode table
//   rows x2 / rows x4     two / four output rows per row group (64 / 128 rows
//                         per block): one stage read feeds several accumulators
//   persistent x2/x4/x8   one block per (group, row-run), looping over two /
//                         four / eight row blocks: the prologue is paid once
//   gate/up fused         the shipped fused kernel at its own shape, the
//                         398 GB/s calibration
//   fused at down shape   the shipped fused kernel at n=2560 k=640 over two
//                         distinct matrices: the fusion's 2-stream structure
//                         at the down's contraction depth
//
// Every arm but the `trivial`/`no-table`/`hot-x` diagnostics computes the
// shipped arithmetic per row (the same eight lanes, ascending unit order, two
// `fmaf` per unit, the shipped `reduce_row_group` butterfly); this file checks
// that by comparing the arms' output words against `ship`'s.
//
// Build (in the worktree root):
//   nvcc -arch=sm_120a -D__CUDA_ARCH_SPECIFIC__=1 -O3 \
//        -I core/src/kernels -o /tmp/w3a/gemv_nvfp4_routed_down \
//        tools/bench/gemv_nvfp4_routed_down.cu
// Run:
//   tools/gpu-lock.sh /tmp/w3a/gemv_nvfp4_routed_down [rounds]

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "gemv.cu"

#define CK(x)                                                                  \
    do {                                                                       \
        cudaError_t e = (x);                                                   \
        if (e != cudaSuccess) {                                                \
            printf("CUDA %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e)); \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

// The shipped `gemv_nvfp4_f32_rows_block` with the row block named explicitly
// instead of read from `blockIdx.x`, so a persistent kernel can loop over row
// blocks off one prologue. The body is the shipped one word for word.
template <int kWarps>
__device__ __forceinline__ void rows_block_at(
    const DecodeTables &tables,
    const uint8_t *__restrict__ w_packed,
    const uint8_t *__restrict__ w_scales,
    float w_scale_2,
    const float *__restrict__ x,
    int unit_stride,
    float *__restrict__ y,
    int n, int k, int block) {
    const RowSlot slot = row_slot_at(block, kWarps * gemv_rows_per_warp);
    if (slot.row >= n) {
        return;
    }
    const uint8_t *w_row = w_packed + static_cast<size_t>(slot.row) *
                                        static_cast<size_t>(k / 2);
    const uint8_t *s_row = w_scales + static_cast<size_t>(slot.row) *
                                        static_cast<size_t>(k / nvfp4_scale_elems);
    const int units = k / 32;
    float acc = 0.0f;
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        const uint16_t scale_pair =
            *reinterpret_cast<const uint16_t *>(s_row + unit * 2);
        const float scale_lo = tables.e4m3[scale_pair & 0xffu] * w_scale_2;
        const float scale_hi = tables.e4m3[scale_pair >> 8] * w_scale_2;
        const float *column = x + unit * unit_stride;
        const float lo = dot_e2m1_8_values(packed.x, column, tables.e2m1) +
                         dot_e2m1_8_values(packed.y, column + 8, tables.e2m1);
        const float hi = dot_e2m1_8_values(packed.z, column + 16, tables.e2m1) +
                         dot_e2m1_8_values(packed.w, column + 24, tables.e2m1);
        acc = fmaf(lo, scale_lo, acc);
        acc = fmaf(hi, scale_hi, acc);
    }
    const float total = reduce_row_group(acc, slot.group_mask);
    if (slot.chunk_lane == 0) {
        y[slot.row] = total;
    }
}

// One block covers `kRowBlocks` consecutive row blocks of one group off a
// single stage: the table fill, the stage load and the barrier are paid once
// per `kRowBlocks * 32` rows instead of once per 32.
template <int kWarps, int kRowBlocks>
__global__ void __launch_bounds__(kWarps * 32)
k_persistent(const GemvF32Group *__restrict__ groups, int n, int k) {
    __shared__ DecodeTables tables;
    extern __shared__ float stage[];
    fill_decode_tables(&tables);
    const GemvF32Group group = groups[static_cast<int>(blockIdx.y)];
    const int thread_count = static_cast<int>(blockDim.x);
    for (int index = static_cast<int>(threadIdx.x); index < k;
         index += thread_count) {
        stage[(index / nvfp4_unit_elems) * nvfp4_stage_stride +
              (index % nvfp4_unit_elems)] = group.x[index];
    }
    __syncthreads();
    const int first = static_cast<int>(blockIdx.x) * kRowBlocks;
#pragma unroll
    for (int j = 0; j < kRowBlocks; ++j) {
        rows_block_at<kWarps>(tables, group.w_packed, group.w_scales,
                              group.scale_2, stage, nvfp4_stage_stride, group.y,
                              n, k, first + j);
    }
}


// The same loop written as a grid-stride loop over row blocks, which needs no
// extra kernel parameter and handles a partial last pass: `grid.x = 20` over
// 80 row blocks gives four passes per block with `block += gridDim.x`.
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
k_persistent_stride(const GemvF32Group *__restrict__ groups, int n, int k) {
    __shared__ DecodeTables tables;
    extern __shared__ float stage[];
    fill_decode_tables(&tables);
    const GemvF32Group group = groups[static_cast<int>(blockIdx.y)];
    const int thread_count = static_cast<int>(blockDim.x);
    for (int index = static_cast<int>(threadIdx.x); index < k;
         index += thread_count) {
        stage[(index / nvfp4_unit_elems) * nvfp4_stage_stride +
              (index % nvfp4_unit_elems)] = group.x[index];
    }
    __syncthreads();
    const int rows_per_launch_block = kWarps * gemv_rows_per_warp;
    const int row_blocks = (n + rows_per_launch_block - 1) / rows_per_launch_block;
    const int stride = static_cast<int>(gridDim.x);
    for (int block = static_cast<int>(blockIdx.x); block < row_blocks;
         block += stride) {
        rows_block_at<kWarps>(tables, group.w_packed, group.w_scales,
                              group.scale_2, stage, nvfp4_stage_stride, group.y,
                              n, k, block);
    }
}


// The grid-stride persistent form with the next unit's weight and scale loads
// issued before the current unit's body: two units in flight per lane instead
// of one.
template <int kWarps>
__device__ __forceinline__ void rows_block_at_pipelined(
    const DecodeTables &tables,
    const uint8_t *__restrict__ w_packed,
    const uint8_t *__restrict__ w_scales,
    float w_scale_2,
    const float *__restrict__ x,
    int unit_stride,
    float *__restrict__ y,
    int n, int k, int block) {
    const RowSlot slot = row_slot_at(block, kWarps * gemv_rows_per_warp);
    if (slot.row >= n) {
        return;
    }
    const uint8_t *w_row = w_packed + static_cast<size_t>(slot.row) *
                                        static_cast<size_t>(k / 2);
    const uint8_t *s_row = w_scales + static_cast<size_t>(slot.row) *
                                        static_cast<size_t>(k / nvfp4_scale_elems);
    const int units = k / 32;
    float acc = 0.0f;
    int unit = slot.chunk_lane;
    if (unit >= units) {
        return;
    }
    uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
    uint16_t scale_pair = *reinterpret_cast<const uint16_t *>(s_row + unit * 2);
    for (;;) {
        const int next = unit + gemv_lanes_per_row;
        uint4 next_packed;
        uint16_t next_pair = 0;
        if (next < units) {
            next_packed = *reinterpret_cast<const uint4 *>(w_row + next * 16);
            next_pair = *reinterpret_cast<const uint16_t *>(s_row + next * 2);
        }
        const float scale_lo = tables.e4m3[scale_pair & 0xffu] * w_scale_2;
        const float scale_hi = tables.e4m3[scale_pair >> 8] * w_scale_2;
        const float *column = x + unit * unit_stride;
        const float lo = dot_e2m1_8_values(packed.x, column, tables.e2m1) +
                         dot_e2m1_8_values(packed.y, column + 8, tables.e2m1);
        const float hi = dot_e2m1_8_values(packed.z, column + 16, tables.e2m1) +
                         dot_e2m1_8_values(packed.w, column + 24, tables.e2m1);
        acc = fmaf(lo, scale_lo, acc);
        acc = fmaf(hi, scale_hi, acc);
        if (next >= units) {
            break;
        }
        unit = next;
        packed = next_packed;
        scale_pair = next_pair;
    }
    const float total = reduce_row_group(acc, slot.group_mask);
    if (slot.chunk_lane == 0) {
        y[slot.row] = total;
    }
}

template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
k_persistent_pipelined(const GemvF32Group *__restrict__ groups, int n, int k) {
    __shared__ DecodeTables tables;
    extern __shared__ float stage[];
    fill_decode_tables(&tables);
    const GemvF32Group group = groups[static_cast<int>(blockIdx.y)];
    const int thread_count = static_cast<int>(blockDim.x);
    for (int index = static_cast<int>(threadIdx.x); index < k;
         index += thread_count) {
        stage[(index / nvfp4_unit_elems) * nvfp4_stage_stride +
              (index % nvfp4_unit_elems)] = group.x[index];
    }
    __syncthreads();
    const int rows_per_launch_block = kWarps * gemv_rows_per_warp;
    const int row_blocks = (n + rows_per_launch_block - 1) / rows_per_launch_block;
    const int stride = static_cast<int>(gridDim.x);
    for (int block = static_cast<int>(blockIdx.x); block < row_blocks;
         block += stride) {
        rows_block_at_pipelined<kWarps>(tables, group.w_packed, group.w_scales,
                                        group.scale_2, stage,
                                        nvfp4_stage_stride, group.y, n, k,
                                        block);
    }
}

// The weight-only ceiling in the persistent grid shape: does a leaner kernel
// gain from the same 200-block grid?
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
k_weight_only_stride(const GemvF32Group *__restrict__ groups, int n, int k) {
    __shared__ DecodeTables tables;
    fill_decode_tables(&tables);
    __syncthreads();
    const GemvF32Group group = groups[static_cast<int>(blockIdx.y)];
    const int rows_per_launch_block = kWarps * gemv_rows_per_warp;
    const int row_blocks = (n + rows_per_launch_block - 1) / rows_per_launch_block;
    for (int block = static_cast<int>(blockIdx.x); block < row_blocks;
         block += static_cast<int>(gridDim.x)) {
        const RowSlot slot = row_slot_at(block, rows_per_launch_block);
        if (slot.row >= n) {
            continue;
        }
        const uint8_t *w_row = group.w_packed + (size_t)slot.row * (size_t)(k / 2);
        const uint8_t *s_row = group.w_scales + (size_t)slot.row * (size_t)(k / 16);
        uint32_t acc = 0;
        for (int unit = slot.chunk_lane; unit < k / 32;
             unit += gemv_lanes_per_row) {
            const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
            const uint16_t sp = *reinterpret_cast<const uint16_t *>(s_row + unit * 2);
            acc += packed.x ^ packed.y ^ packed.z ^ packed.w ^ sp;
        }
        if (acc == 0xdeadbeefu) {
            group.y[slot.row] = 1.0f;
        }
    }
}

// `kRows` output rows per row group: one stage read feeds `kRows`
// accumulators, the fused gate/up kernel's sharing taken across rows instead
// of across matrices. Each row keeps the shipped eight lanes, unit order and
// butterfly.
template <int kWarps, int kRows>
__device__ __forceinline__ void rows_block_shared_x(
    const DecodeTables &tables,
    const uint8_t *__restrict__ w_packed,
    const uint8_t *__restrict__ w_scales,
    float w_scale_2,
    const float *__restrict__ x,
    int unit_stride,
    float *__restrict__ y,
    int n, int k) {
    const int lane_rows = kWarps * gemv_rows_per_warp;
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.x),
                                     kRows * lane_rows);
    if (slot.row >= n) {
        return;
    }
    const size_t packed_row = static_cast<size_t>(k / 2);
    const size_t scale_row = static_cast<size_t>(k / nvfp4_scale_elems);
    const uint8_t *w_row = w_packed + static_cast<size_t>(slot.row) * packed_row;
    const uint8_t *s_row = w_scales + static_cast<size_t>(slot.row) * scale_row;
    const size_t packed_jump = static_cast<size_t>(lane_rows) * packed_row;
    const size_t scale_jump = static_cast<size_t>(lane_rows) * scale_row;
    const int units = k / 32;
    float acc[kRows];
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
        acc[j] = 0.0f;
    }
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        uint4 packed[kRows];
        uint16_t scale_pair[kRows];
#pragma unroll
        for (int j = 0; j < kRows; ++j) {
            packed[j] = *reinterpret_cast<const uint4 *>(
                w_row + j * packed_jump + unit * 16);
            scale_pair[j] = *reinterpret_cast<const uint16_t *>(
                s_row + j * scale_jump + unit * 2);
        }
        const float *column = x + unit * unit_stride;
        float lo[kRows];
        float hi[kRows];
        float xv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            xv[i] = column[i];
        }
#pragma unroll
        for (int j = 0; j < kRows; ++j) {
            lo[j] = dot_e2m1_8_values(packed[j].x, xv, tables.e2m1);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            xv[i] = column[8 + i];
        }
#pragma unroll
        for (int j = 0; j < kRows; ++j) {
            lo[j] += dot_e2m1_8_values(packed[j].y, xv, tables.e2m1);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            xv[i] = column[16 + i];
        }
#pragma unroll
        for (int j = 0; j < kRows; ++j) {
            hi[j] = dot_e2m1_8_values(packed[j].z, xv, tables.e2m1);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            xv[i] = column[24 + i];
        }
#pragma unroll
        for (int j = 0; j < kRows; ++j) {
            hi[j] += dot_e2m1_8_values(packed[j].w, xv, tables.e2m1);
        }
#pragma unroll
        for (int j = 0; j < kRows; ++j) {
            const float scale_lo = tables.e4m3[scale_pair[j] & 0xffu] * w_scale_2;
            const float scale_hi = tables.e4m3[scale_pair[j] >> 8] * w_scale_2;
            acc[j] = fmaf(lo[j], scale_lo, acc[j]);
            acc[j] = fmaf(hi[j], scale_hi, acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
        const float total = reduce_row_group(acc[j], slot.group_mask);
        const int row = slot.row + j * lane_rows;
        if (slot.chunk_lane == 0 && row < n) {
            y[row] = total;
        }
    }
}

template <int kWarps, int kRows>
__global__ void __launch_bounds__(kWarps * 32)
k_rows_shared_x(const GemvF32Group *__restrict__ groups, int n, int k) {
    __shared__ DecodeTables tables;
    extern __shared__ float stage[];
    fill_decode_tables(&tables);
    const GemvF32Group group = groups[static_cast<int>(blockIdx.y)];
    const int thread_count = static_cast<int>(blockDim.x);
    for (int index = static_cast<int>(threadIdx.x); index < k;
         index += thread_count) {
        stage[(index / nvfp4_unit_elems) * nvfp4_stage_stride +
              (index % nvfp4_unit_elems)] = group.x[index];
    }
    __syncthreads();
    rows_block_shared_x<kWarps, kRows>(tables, group.w_packed, group.w_scales,
                                       group.scale_2, stage, nvfp4_stage_stride,
                                       group.y, n, k);
}


// `kRows` rows per lane group, looping grid-stride over the `kRows`-wide row
// groups: two accumulators and two weight streams per stage read, off one
// prologue.
template <int kWarps, int kRows>
__global__ void __launch_bounds__(kWarps * 32)
k_rows_stride(const GemvF32Group *__restrict__ groups, int n, int k) {
    __shared__ DecodeTables tables;
    extern __shared__ float stage[];
    fill_decode_tables(&tables);
    const GemvF32Group group = groups[static_cast<int>(blockIdx.y)];
    const int thread_count = static_cast<int>(blockDim.x);
    for (int index = static_cast<int>(threadIdx.x); index < k;
         index += thread_count) {
        stage[(index / nvfp4_unit_elems) * nvfp4_stage_stride +
              (index % nvfp4_unit_elems)] = group.x[index];
    }
    __syncthreads();
    const int rows_per_group = kRows * kWarps * gemv_rows_per_warp;
    const int row_groups = (n + rows_per_group - 1) / rows_per_group;
    for (int rg = static_cast<int>(blockIdx.x); rg < row_groups;
         rg += static_cast<int>(gridDim.x)) {
        const int lane_rows = kWarps * gemv_rows_per_warp;
        const RowSlot slot = row_slot_at(rg, rows_per_group);
        if (slot.row >= n) {
            continue;
        }
        const size_t packed_row = static_cast<size_t>(k / 2);
        const size_t scale_row = static_cast<size_t>(k / nvfp4_scale_elems);
        const uint8_t *w_row = group.w_packed + (size_t)slot.row * packed_row;
        const uint8_t *s_row = group.w_scales + (size_t)slot.row * scale_row;
        const size_t packed_jump = (size_t)lane_rows * packed_row;
        const size_t scale_jump = (size_t)lane_rows * scale_row;
        const int units = k / 32;
        float acc[kRows];
#pragma unroll
        for (int j = 0; j < kRows; ++j) {
            acc[j] = 0.0f;
        }
        for (int unit = slot.chunk_lane; unit < units;
             unit += gemv_lanes_per_row) {
            uint4 packed[kRows];
            uint16_t scale_pair[kRows];
#pragma unroll
            for (int j = 0; j < kRows; ++j) {
                packed[j] = *reinterpret_cast<const uint4 *>(
                    w_row + j * packed_jump + unit * 16);
                scale_pair[j] = *reinterpret_cast<const uint16_t *>(
                    s_row + j * scale_jump + unit * 2);
            }
            const float *column = stage + unit * nvfp4_stage_stride;
            float lo[kRows];
            float hi[kRows];
            float xv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                xv[i] = column[i];
            }
#pragma unroll
            for (int j = 0; j < kRows; ++j) {
                lo[j] = dot_e2m1_8_values(packed[j].x, xv, tables.e2m1);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                xv[i] = column[8 + i];
            }
#pragma unroll
            for (int j = 0; j < kRows; ++j) {
                lo[j] += dot_e2m1_8_values(packed[j].y, xv, tables.e2m1);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                xv[i] = column[16 + i];
            }
#pragma unroll
            for (int j = 0; j < kRows; ++j) {
                hi[j] = dot_e2m1_8_values(packed[j].z, xv, tables.e2m1);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                xv[i] = column[24 + i];
            }
#pragma unroll
            for (int j = 0; j < kRows; ++j) {
                hi[j] += dot_e2m1_8_values(packed[j].w, xv, tables.e2m1);
            }
#pragma unroll
            for (int j = 0; j < kRows; ++j) {
                const float scale_lo =
                    tables.e4m3[scale_pair[j] & 0xffu] * group.scale_2;
                const float scale_hi =
                    tables.e4m3[scale_pair[j] >> 8] * group.scale_2;
                acc[j] = fmaf(lo[j], scale_lo, acc[j]);
                acc[j] = fmaf(hi[j], scale_hi, acc[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < kRows; ++j) {
            const float total = reduce_row_group(acc[j], slot.group_mask);
            const int row = slot.row + j * lane_rows;
            if (slot.chunk_lane == 0 && row < n) {
                group.y[row] = total;
            }
        }
    }
}

// The weight stream only: the same 16 B packed load and 2 B scale load on the
// same grid, with a body that cannot be anything but memory bound.
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
k_weight_only(const GemvF32Group *__restrict__ groups, int n, int k) {
    __shared__ DecodeTables tables;
    fill_decode_tables(&tables);
    __syncthreads();
    const GemvF32Group group = groups[static_cast<int>(blockIdx.y)];
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.x),
                                     kWarps * gemv_rows_per_warp);
    if (slot.row >= n) {
        return;
    }
    const uint8_t *w_row = group.w_packed + (size_t)slot.row * (size_t)(k / 2);
    const uint8_t *s_row = group.w_scales + (size_t)slot.row * (size_t)(k / 16);
    uint32_t acc = 0;
    for (int unit = slot.chunk_lane; unit < k / 32; unit += gemv_lanes_per_row) {
        const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        const uint16_t sp = *reinterpret_cast<const uint16_t *>(s_row + unit * 2);
        acc += packed.x ^ packed.y ^ packed.z ^ packed.w ^ sp;
    }
    if (acc == 0xdeadbeefu) {
        group.y[slot.row] = 1.0f;
    }
}

// The shipped stage load, table fill and barrier with the same weight stream
// and a trivial body: what the prologue and the stage cost on their own.
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
k_stage_trivial(const GemvF32Group *__restrict__ groups, int n, int k) {
    __shared__ DecodeTables tables;
    extern __shared__ float stage[];
    fill_decode_tables(&tables);
    const GemvF32Group group = groups[static_cast<int>(blockIdx.y)];
    const int thread_count = static_cast<int>(blockDim.x);
    for (int index = static_cast<int>(threadIdx.x); index < k;
         index += thread_count) {
        stage[(index / nvfp4_unit_elems) * nvfp4_stage_stride +
              (index % nvfp4_unit_elems)] = group.x[index];
    }
    __syncthreads();
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.x),
                                     kWarps * gemv_rows_per_warp);
    if (slot.row >= n) {
        return;
    }
    const uint8_t *w_row = group.w_packed + (size_t)slot.row * (size_t)(k / 2);
    const uint8_t *s_row = group.w_scales + (size_t)slot.row * (size_t)(k / 16);
    uint32_t acc = 0;
    for (int unit = slot.chunk_lane; unit < k / 32; unit += gemv_lanes_per_row) {
        const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        const uint16_t sp = *reinterpret_cast<const uint16_t *>(s_row + unit * 2);
        acc += packed.x ^ packed.y ^ packed.z ^ packed.w ^ sp;
        acc += __float_as_uint(stage[unit * nvfp4_stage_stride]);
    }
    if (acc == 0xdeadbeefu) {
        group.y[slot.row] = 1.0f;
    }
}

// The shipped body with every unit reading `stage + 0`: what the staged x read
// costs once the stage is in shared memory.
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
k_stage_hot_x(const GemvF32Group *__restrict__ groups, int n, int k) {
    __shared__ DecodeTables tables;
    extern __shared__ float stage[];
    fill_decode_tables(&tables);
    const GemvF32Group group = groups[static_cast<int>(blockIdx.y)];
    const int thread_count = static_cast<int>(blockDim.x);
    for (int index = static_cast<int>(threadIdx.x); index < k;
         index += thread_count) {
        stage[(index / nvfp4_unit_elems) * nvfp4_stage_stride +
              (index % nvfp4_unit_elems)] = group.x[index];
    }
    __syncthreads();
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.x),
                                     kWarps * gemv_rows_per_warp);
    if (slot.row >= n) {
        return;
    }
    const uint8_t *w_row = group.w_packed + (size_t)slot.row * (size_t)(k / 2);
    const uint8_t *s_row = group.w_scales + (size_t)slot.row * (size_t)(k / 16);
    float acc = 0.0f;
    for (int unit = slot.chunk_lane; unit < k / 32; unit += gemv_lanes_per_row) {
        const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        const uint16_t scale_pair =
            *reinterpret_cast<const uint16_t *>(s_row + unit * 2);
        const float scale_lo = tables.e4m3[scale_pair & 0xffu] * group.scale_2;
        const float scale_hi = tables.e4m3[scale_pair >> 8] * group.scale_2;
        const float lo = dot_e2m1_8_values(packed.x, stage, tables.e2m1) +
                         dot_e2m1_8_values(packed.y, stage, tables.e2m1);
        const float hi = dot_e2m1_8_values(packed.z, stage, tables.e2m1) +
                         dot_e2m1_8_values(packed.w, stage, tables.e2m1);
        acc = fmaf(lo, scale_lo, acc);
        acc = fmaf(hi, scale_hi, acc);
    }
    const float total = reduce_row_group(acc, slot.group_mask);
    if (slot.chunk_lane == 0) {
        group.y[slot.row] = total;
    }
}

// The shipped body against a decode table that is a constant: what the e2m1 /
// e4m3 lookups cost.
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
k_stage_no_table(const GemvF32Group *__restrict__ groups, int n, int k) {
    __shared__ DecodeTables tables;
    extern __shared__ float stage[];
    const int thread = static_cast<int>(threadIdx.x);
    for (int code = thread; code < e4m3_table_entries; code += (int)blockDim.x) {
        tables.e4m3[code] = 1.0f;
    }
    if (thread < e2m1_table_entries) {
        tables.e2m1[thread] = 1.0f;
    }
    const GemvF32Group group = groups[static_cast<int>(blockIdx.y)];
    const int thread_count = static_cast<int>(blockDim.x);
    for (int index = thread; index < k; index += thread_count) {
        stage[(index / nvfp4_unit_elems) * nvfp4_stage_stride +
              (index % nvfp4_unit_elems)] = group.x[index];
    }
    __syncthreads();
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.x),
                                     kWarps * gemv_rows_per_warp);
    if (slot.row >= n) {
        return;
    }
    const uint8_t *w_row = group.w_packed + (size_t)slot.row * (size_t)(k / 2);
    const uint8_t *s_row = group.w_scales + (size_t)slot.row * (size_t)(k / 16);
    float acc = 0.0f;
    for (int unit = slot.chunk_lane; unit < k / 32; unit += gemv_lanes_per_row) {
        const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        const uint16_t scale_pair =
            *reinterpret_cast<const uint16_t *>(s_row + unit * 2);
        const float scale_lo = tables.e4m3[scale_pair & 0xffu] * group.scale_2;
        const float scale_hi = tables.e4m3[scale_pair >> 8] * group.scale_2;
        const float *column = stage + unit * nvfp4_stage_stride;
        const float lo = dot_e2m1_8_values(packed.x, column, tables.e2m1) +
                         dot_e2m1_8_values(packed.y, column + 8, tables.e2m1);
        const float hi = dot_e2m1_8_values(packed.z, column + 16, tables.e2m1) +
                         dot_e2m1_8_values(packed.w, column + 24, tables.e2m1);
        acc = fmaf(lo, scale_lo, acc);
        acc = fmaf(hi, scale_hi, acc);
    }
    const float total = reduce_row_group(acc, slot.group_mask);
    if (slot.chunk_lane == 0) {
        group.y[slot.row] = total;
    }
}

struct Buffers {
    uint8_t *packed;
    uint8_t *packed_b;
    uint8_t *scales;
    uint8_t *scales_b;
    float *x;
    float *y;
};

static Buffers alloc(int groups, int n, int k) {
    Buffers b;
    const size_t packed_bytes = (size_t)groups * n * (k / 2);
    const size_t scale_bytes = (size_t)groups * n * (k / 16);
    CK(cudaMalloc(&b.packed, packed_bytes));
    CK(cudaMalloc(&b.packed_b, packed_bytes));
    CK(cudaMalloc(&b.scales, scale_bytes));
    CK(cudaMalloc(&b.scales_b, scale_bytes));
    CK(cudaMalloc(&b.x, (size_t)groups * k * 4));
    CK(cudaMalloc(&b.y, (size_t)groups * n * 4));
    std::vector<uint8_t> host(std::max(packed_bytes, scale_bytes));
    for (size_t i = 0; i < host.size(); ++i) {
        host[i] = (uint8_t)((i * 37 + 11) & 0xff);
    }
    CK(cudaMemcpy(b.packed, host.data(), packed_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.scales, host.data(), scale_bytes, cudaMemcpyHostToDevice));
    // The second matrix is a different allocation, so the fused arms stream two
    // distinct weight sets rather than reading one matrix twice out of L1.
    for (size_t i = 0; i < host.size(); ++i) {
        host[i] = (uint8_t)((i * 91 + 7) & 0xff);
    }
    CK(cudaMemcpy(b.packed_b, host.data(), packed_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.scales_b, host.data(), scale_bytes, cudaMemcpyHostToDevice));
    std::vector<float> xf((size_t)groups * k);
    for (size_t i = 0; i < xf.size(); ++i) {
        xf[i] = 0.01f * (float)((i % 97) - 48);
    }
    CK(cudaMemcpy(b.x, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice));
    return b;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

enum Arm {
    SHIPPED,
    WEIGHT_ONLY,
    STAGE_TRIVIAL,
    STAGE_HOT_X,
    STAGE_NO_TABLE,
    ROWS2,
    ROWS4,
    PERSIST2,
    PERSIST4,
    PERSIST8,
    STRIDE16,
    STRIDE20,
    STRIDE27,
    STRIDE32,
    STRIDE40,
    STRIDE20_PIPE,
    WEIGHT_ONLY_STRIDE,
    ROWS2_STRIDE20,
};

static void launch_arm(Arm kind, const GemvF32Group *groups, int n, int k,
                       int group_count) {
    const size_t stage_bytes = (size_t)(k / 32) * 36 * sizeof(float);
    const int row_blocks = (n + 31) / 32;
    switch (kind) {
        case SHIPPED:
            gemv_nvfp4_f32_split_grouped<<<dim3(row_blocks, group_count), 256,
                                           stage_bytes>>>(groups, n, k);
            break;
        case WEIGHT_ONLY:
            k_weight_only<8><<<dim3(row_blocks, group_count), 256>>>(groups, n, k);
            break;
        case STAGE_TRIVIAL:
            k_stage_trivial<8><<<dim3(row_blocks, group_count), 256, stage_bytes>>>(
                groups, n, k);
            break;
        case STAGE_HOT_X:
            k_stage_hot_x<8><<<dim3(row_blocks, group_count), 256, stage_bytes>>>(
                groups, n, k);
            break;
        case STAGE_NO_TABLE:
            k_stage_no_table<8><<<dim3(row_blocks, group_count), 256, stage_bytes>>>(
                groups, n, k);
            break;
        case ROWS2:
            k_rows_shared_x<8, 2><<<dim3((row_blocks + 1) / 2, group_count), 256,
                                     stage_bytes>>>(groups, n, k);
            break;
        case ROWS4:
            k_rows_shared_x<8, 4><<<dim3((row_blocks + 3) / 4, group_count), 256,
                                     stage_bytes>>>(groups, n, k);
            break;
        case PERSIST2:
            k_persistent<8, 2><<<dim3((row_blocks + 1) / 2, group_count), 256,
                                  stage_bytes>>>(groups, n, k);
            break;
        case PERSIST4:
            k_persistent<8, 4><<<dim3((row_blocks + 3) / 4, group_count), 256,
                                  stage_bytes>>>(groups, n, k);
            break;
        case PERSIST8:
            k_persistent<8, 8><<<dim3((row_blocks + 7) / 8, group_count), 256,
                                  stage_bytes>>>(groups, n, k);
            break;
        case STRIDE16:
            k_persistent_stride<8><<<dim3(16, group_count), 256, stage_bytes>>>(
                groups, n, k);
            break;
        case STRIDE20:
            k_persistent_stride<8><<<dim3(20, group_count), 256, stage_bytes>>>(
                groups, n, k);
            break;
        case STRIDE27:
            k_persistent_stride<8><<<dim3(27, group_count), 256, stage_bytes>>>(
                groups, n, k);
            break;
        case STRIDE32:
            k_persistent_stride<8><<<dim3(32, group_count), 256, stage_bytes>>>(
                groups, n, k);
            break;
        case STRIDE40:
            k_persistent_stride<8><<<dim3(40, group_count), 256, stage_bytes>>>(
                groups, n, k);
            break;
        case STRIDE20_PIPE:
            k_persistent_pipelined<8><<<dim3(20, group_count), 256, stage_bytes>>>(
                groups, n, k);
            break;
        case WEIGHT_ONLY_STRIDE:
            k_weight_only_stride<8><<<dim3(20, group_count), 256>>>(groups, n, k);
            break;
        case ROWS2_STRIDE20: {
            // Two rows per lane group (64 rows a pass): 40 row groups, 20
            // blocks, two passes each.
            k_rows_stride<8, 2><<<dim3(20, group_count), 256, stage_bytes>>>(
                groups, n, k);
            break;
        }
    }
}

static const char *arm_name(Arm kind) {
    switch (kind) {
        case SHIPPED: return "ship (control)";
        case WEIGHT_ONLY: return "weight-only ceiling";
        case STAGE_TRIVIAL: return "stage-trivial";
        case STAGE_HOT_X: return "stage-hot-x";
        case STAGE_NO_TABLE: return "stage-no-table";
        case ROWS2: return "rows x2";
        case ROWS4: return "rows x4";
        case PERSIST2: return "persistent x2";
        case PERSIST4: return "persistent x4";
        case PERSIST8: return "persistent x8";
        case STRIDE16: return "stride grid.x=16";
        case STRIDE20: return "stride grid.x=20";
        case STRIDE27: return "stride grid.x=27";
        case STRIDE32: return "stride grid.x=32";
        case STRIDE40: return "stride grid.x=40";
        case STRIDE20_PIPE: return "stride20 + load pipeline";
        case WEIGHT_ONLY_STRIDE: return "weight-only, grid.x=20";
        case ROWS2_STRIDE20: return "rows x2, stride grid.x=20";
    }
    return "?";
}

/// Runs one arm over `copies` cold weight copies (each `groups` groups),
/// rotating through them so no copy is L2-hot.
static void arm(Arm kind, int n, int k, int groups, int copies, int rounds) {
    std::vector<Buffers> bufs(copies);
    for (int c = 0; c < copies; ++c) {
        bufs[c] = alloc(groups, n, k);
    }
    std::vector<GemvF32Group> recs((size_t)copies * groups);
    for (int c = 0; c < copies; ++c) {
        for (int g = 0; g < groups; ++g) {
            GemvF32Group r;
            r.w_packed = bufs[c].packed + (size_t)g * n * (k / 2);
            r.w_scales = bufs[c].scales + (size_t)g * n * (k / 16);
            r.x = bufs[c].x + (size_t)g * k;
            r.y = bufs[c].y + (size_t)g * n;
            r.scale_2 = 0.5f;
            r.pad = 0;
            recs[(size_t)c * groups + g] = r;
        }
    }
    std::vector<GemvF32Group *> dev(copies);
    for (int c = 0; c < copies; ++c) {
        CK(cudaMalloc(&dev[c], (size_t)groups * sizeof(GemvF32Group)));
        CK(cudaMemcpy(dev[c], &recs[(size_t)c * groups],
                      (size_t)groups * sizeof(GemvF32Group),
                      cudaMemcpyHostToDevice));
    }
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (int c = 0; c < copies; ++c) {
        launch_arm(kind, dev[c], n, k, groups);
    }
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<double> ms;
    for (int r = 0; r < rounds; ++r) {
        const int c = r % copies;
        CK(cudaEventRecord(e0));
        launch_arm(kind, dev[c], n, k, groups);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float t = 0;
        CK(cudaEventElapsedTime(&t, e0, e1));
        ms.push_back(t);
    }
    const double med = median(ms);
    const double bytes = (double)groups * n * (k / 2 + k / 16);
    printf("%-24s med %7.2f us  %6.1f GB/s\n", arm_name(kind), med * 1e3,
           bytes / (med * 1e-3) / 1e9);
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    for (int c = 0; c < copies; ++c) {
        CK(cudaFree(dev[c]));
        CK(cudaFree(bufs[c].packed));
        CK(cudaFree(bufs[c].packed_b));
        CK(cudaFree(bufs[c].scales));
        CK(cudaFree(bufs[c].scales_b));
        CK(cudaFree(bufs[c].x));
        CK(cudaFree(bufs[c].y));
    }
}

/// The shipped fused gate/up kernel over **two distinct** matrices at `n`/`k`,
/// `groups` groups: at its own shape that is the 398 GB/s calibration, at the
/// down's shape it is the fusion's 2-stream structure at k=640.
static void arm_fused(int n, int k, int groups, int copies, int rounds) {
    std::vector<Buffers> bufs(copies);
    for (int c = 0; c < copies; ++c) {
        bufs[c] = alloc(groups, n, k);
    }
    std::vector<GemvF32GroupPair> recs((size_t)copies * groups);
    for (int c = 0; c < copies; ++c) {
        for (int g = 0; g < groups; ++g) {
            GemvF32GroupPair r;
            r.w_packed_gate = bufs[c].packed + (size_t)g * n * (k / 2);
            r.w_scales_gate = bufs[c].scales + (size_t)g * n * (k / 16);
            r.w_packed_up = bufs[c].packed_b + (size_t)g * n * (k / 2);
            r.w_scales_up = bufs[c].scales_b + (size_t)g * n * (k / 16);
            r.x = bufs[c].x + (size_t)g * k;
            r.y = bufs[c].y + (size_t)g * n;
            r.gate_scale_2 = 0.5f;
            r.up_scale_2 = 0.75f;
            recs[(size_t)c * groups + g] = r;
        }
    }
    std::vector<GemvF32GroupPair *> dev(copies);
    for (int c = 0; c < copies; ++c) {
        CK(cudaMalloc(&dev[c], (size_t)groups * sizeof(GemvF32GroupPair)));
        CK(cudaMemcpy(dev[c], &recs[(size_t)c * groups],
                      (size_t)groups * sizeof(GemvF32GroupPair),
                      cudaMemcpyHostToDevice));
    }
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    const size_t stage_bytes = (size_t)(k / 32) * 36 * sizeof(float);
    const dim3 grid((n + 31) / 32, groups, 1);
    for (int c = 0; c < copies; ++c) {
        gemv_nvfp4_f32_split_grouped_gate_up<<<grid, 256, stage_bytes>>>(
            dev[c], n, k);
    }
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<double> ms;
    for (int r = 0; r < rounds; ++r) {
        const int c = r % copies;
        CK(cudaEventRecord(e0));
        gemv_nvfp4_f32_split_grouped_gate_up<<<grid, 256, stage_bytes>>>(
            dev[c], n, k);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float t = 0;
        CK(cudaEventElapsedTime(&t, e0, e1));
        ms.push_back(t);
    }
    const double med = median(ms);
    const double bytes = 2.0 * (double)groups * n * (k / 2 + k / 16);
    printf("%-24s med %7.2f us  %6.1f GB/s  (grid %u x %u)\n",
           n == 640 ? "gate/up fused" : "fused at down shape", med * 1e3,
           bytes / (med * 1e-3) / 1e9, grid.x, grid.y);
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    for (int c = 0; c < copies; ++c) {
        CK(cudaFree(dev[c]));
        CK(cudaFree(bufs[c].packed));
        CK(cudaFree(bufs[c].packed_b));
        CK(cudaFree(bufs[c].scales));
        CK(cudaFree(bufs[c].scales_b));
        CK(cudaFree(bufs[c].x));
        CK(cudaFree(bufs[c].y));
    }
}

/// The arms that claim the shipped arithmetic must write the shipped kernel's
/// words: run `ship` and each arm on one copy and compare byte for byte.
static void check_bit_identity(int n, int k, int groups) {
    Buffers b = alloc(groups, n, k);
    std::vector<GemvF32Group> recs(groups);
    for (int g = 0; g < groups; ++g) {
        recs[g].w_packed = b.packed + (size_t)g * n * (k / 2);
        recs[g].w_scales = b.scales + (size_t)g * n * (k / 16);
        recs[g].x = b.x + (size_t)g * k;
        recs[g].y = b.y + (size_t)g * n;
        recs[g].scale_2 = 0.5f;
        recs[g].pad = 0;
    }
    GemvF32Group *dev = nullptr;
    CK(cudaMalloc(&dev, (size_t)groups * sizeof(GemvF32Group)));
    CK(cudaMemcpy(dev, recs.data(), (size_t)groups * sizeof(GemvF32Group),
                  cudaMemcpyHostToDevice));
    const size_t words = (size_t)groups * n;
    std::vector<float> reference(words);
    CK(cudaMemset(b.y, 0, words * 4));
    launch_arm(SHIPPED, dev, n, k, groups);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(reference.data(), b.y, words * 4, cudaMemcpyDeviceToHost));

    const Arm kinds[] = {PERSIST4, STRIDE20, STRIDE20_PIPE, ROWS2_STRIDE20};
    for (Arm kind : kinds) {
        std::vector<float> got(words);
        CK(cudaMemset(b.y, 0, words * 4));
        launch_arm(kind, dev, n, k, groups);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(got.data(), b.y, words * 4, cudaMemcpyDeviceToHost));
        size_t differ = 0;
        for (size_t i = 0; i < words; ++i) {
            if (memcmp(&got[i], &reference[i], 4) != 0) {
                ++differ;
            }
        }
        printf("bit-identity %-20s %zu of %zu words differ\n", arm_name(kind),
               differ, words);
    }
    CK(cudaFree(dev));
    CK(cudaFree(b.packed));
    CK(cudaFree(b.packed_b));
    CK(cudaFree(b.scales));
    CK(cudaFree(b.scales_b));
    CK(cudaFree(b.x));
    CK(cudaFree(b.y));
}

int main(int argc, char **argv) {
    const int rounds = (argc > 1) ? atoi(argv[1]) : 31;
    const int hidden = 2560, inter = 640, experts = 10;
    check_bit_identity(hidden, inter, experts);
    printf("== down n=%d k=%d, %d groups, 6 cold copies ==\n", hidden, inter,
           experts);
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("device %s: %d SMs, %d threads/SM, %d regs/SM, %d B smem/SM\n",
           prop.name, prop.multiProcessorCount, prop.maxThreadsPerMultiProcessor,
           prop.regsPerMultiprocessor, (int)prop.sharedMemPerMultiprocessor);
    int resident = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &resident, gemv_nvfp4_f32_split_grouped, 256,
        (size_t)(inter / 32) * 36 * sizeof(float)));
    printf("shipped grouped kernel: %d blocks/SM x %d SMs = %d slots\n",
           resident, prop.multiProcessorCount,
           resident * prop.multiProcessorCount);
    const Arm order[] = {SHIPPED,          WEIGHT_ONLY, STRIDE20, PERSIST4,
                         STRIDE20_PIPE,    WEIGHT_ONLY_STRIDE, ROWS2_STRIDE20};
    for (Arm kind : order) {
        arm(kind, hidden, inter, experts, 6, rounds);
    }
    printf("== fused calibration ==\n");
    arm_fused(inter, hidden, experts, 6, rounds);
    arm_fused(hidden, inter, experts, 6, rounds);
    return 0;
}
