// W6-EXP: what stands between the routed-expert decode GEMV and its own
// weight-stream ceiling, and the bit-identical swing that closes it.
//
// The pair under test is the routed decode's two launches, both ten groups:
// the fused gate/up (`gemv_nvfp4_f32_split_grouped_gate_up`, n=640 k=2560, two
// matrices) and the down projection (`gemv_nvfp4_f32_split_grouped`, n=2560
// k=640). In the post-W5 steady audit they ran at 398 and 354 GB/s against a
// 409.7 GB/s nvfp4 weight-stream control.
//
// Arms (6 cold copies, median of `rounds` launches):
//
//   control          the pre-W6 body: the 16-entry e2m1 and 256-entry e4m3
//                    decode tables in shared memory, one `LDS` per nibble
//   new (tree)       the shipped kernel as of this lane: hardware E2M1 decode
//                    (`cvt.rn.f16x2.e2m1x2`) and hardware E4M3 scales, no table
//   weight-only      the same 16 B weight and 2 B scale loads on the same grid,
//                    trivial body: the access pattern's own ceiling
//   gate/up control+stride   the table body with the launcher's grid-stride
//                    loop, so the grid change can be priced apart from the
//                    decode change
//
// Every arm but `weight-only` computes shipped arithmetic and is compared word
// for word against `control` by this file. The first arm is preceded by a
// warm-up launch: the card boots at 405 MHz and the first measured arm read 7 %
// slow until the clocks ramped.
//
// Build (in the worktree root; `a` suffix mandatory - the hardware E2M1 convert
// is not in the sm_120 instruction set):
//   nvcc -gencode=arch=compute_120a,code=sm_120a -D__CUDA_ARCH_SPECIFIC__=1 \
//        -O3 -I core/src/kernels -o /tmp/w6/gemv_nvfp4_routed_stream \
//        tools/bench/gemv_nvfp4_routed_stream.cu
// Run:
//   tools/gpu-lock.sh /tmp/w6/gemv_nvfp4_routed_stream [rounds]

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "gemv.cu"

#define CK(x)                                                                   \
    do {                                                                        \
        cudaError_t e = (x);                                                    \
        if (e != cudaSuccess) {                                                 \
            printf("CUDA %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e));  \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

// ------------------------------------------------------ the control body ----
// The pre-W6 grouped down body, word for word: the decode tables in shared
// memory and one table `LDS` per nibble.
__device__ __forceinline__ void rows_block_table(const DecodeTables &tables,
                                                 const uint8_t *__restrict__ w_packed,
                                                 const uint8_t *__restrict__ w_scales,
                                                 float w_scale_2,
                                                 const float *__restrict__ x,
                                                 float *__restrict__ y, int n,
                                                 int k, int block) {
    const RowSlot slot = row_slot_at(block, gemv_warps_per_block * gemv_rows_per_warp);
    if (slot.row >= n) {
        return;
    }
    const uint8_t *w_row = w_packed + static_cast<size_t>(slot.row) * static_cast<size_t>(k / 2);
    const uint8_t *s_row = w_scales + static_cast<size_t>(slot.row) * static_cast<size_t>(k / nvfp4_scale_elems);
    const int units = k / 32;
    float acc = 0.0f;
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        const uint16_t scale_pair = *reinterpret_cast<const uint16_t *>(s_row + unit * 2);
        const float scale_lo = tables.e4m3[scale_pair & 0xffu] * w_scale_2;
        const float scale_hi = tables.e4m3[scale_pair >> 8] * w_scale_2;
        const float *column = x + unit * nvfp4_stage_stride;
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

__global__ void __launch_bounds__(gemv_block_threads)
k_control_down(const GemvF32Group *__restrict__ groups, int n, int k) {
    __shared__ DecodeTables tables;
    extern __shared__ float stage[];
    fill_decode_tables(&tables);
    const GemvF32Group group = groups[static_cast<int>(blockIdx.y)];
    const int thread_count = static_cast<int>(blockDim.x);
    for (int index = static_cast<int>(threadIdx.x); index < k; index += thread_count) {
        stage[(index / nvfp4_unit_elems) * nvfp4_stage_stride +
              (index % nvfp4_unit_elems)] = group.x[index];
    }
    __syncthreads();
    const int row_blocks = (n + gemv_rows_per_block - 1) / gemv_rows_per_block;
    for (int block = static_cast<int>(blockIdx.x); block < row_blocks;
         block += static_cast<int>(gridDim.x)) {
        rows_block_table(tables, group.w_packed, group.w_scales, group.scale_2,
                         stage, group.y, n, k, block);
    }
}

// The pre-W6 fused gate/up body: two matrices, decode tables, one pass a block
// (the `.x = rows / 32`, `.y = groups` grid it shipped with).
__global__ void __launch_bounds__(gemv_block_threads)
k_control_gate_up(const GemvF32GroupPair *__restrict__ groups, int n, int k) {
    __shared__ DecodeTables tables;
    extern __shared__ float stage[];
    fill_decode_tables(&tables);
    const GemvF32GroupPair group = groups[static_cast<int>(blockIdx.y)];
    const int thread_count = static_cast<int>(blockDim.x);
    for (int index = static_cast<int>(threadIdx.x); index < k; index += thread_count) {
        stage[(index / nvfp4_unit_elems) * nvfp4_stage_stride +
              (index % nvfp4_unit_elems)] = group.x[index];
    }
    __syncthreads();

    const RowSlot slot = row_slot(gemv_rows_per_block);
    if (slot.row >= n) {
        return;
    }
    const size_t packed_row = static_cast<size_t>(slot.row) * static_cast<size_t>(k / 2);
    const size_t scale_row = static_cast<size_t>(slot.row) * static_cast<size_t>(k / nvfp4_scale_elems);
    const uint8_t *gate_row = group.w_packed_gate + packed_row;
    const uint8_t *gate_scale_row = group.w_scales_gate + scale_row;
    const uint8_t *up_row = group.w_packed_up + packed_row;
    const uint8_t *up_scale_row = group.w_scales_up + scale_row;
    const int units = k / 32;
    float gate_acc = 0.0f;
    float up_acc = 0.0f;
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 gate_block = *reinterpret_cast<const uint4 *>(gate_row + unit * 16);
        const uint4 up_block = *reinterpret_cast<const uint4 *>(up_row + unit * 16);
        const uint16_t gate_pair = *reinterpret_cast<const uint16_t *>(gate_scale_row + unit * 2);
        const uint16_t up_pair = *reinterpret_cast<const uint16_t *>(up_scale_row + unit * 2);
        const float gate_lo = tables.e4m3[gate_pair & 0xffu] * group.gate_scale_2;
        const float gate_hi = tables.e4m3[gate_pair >> 8] * group.gate_scale_2;
        const float up_lo = tables.e4m3[up_pair & 0xffu] * group.up_scale_2;
        const float up_hi = tables.e4m3[up_pair >> 8] * group.up_scale_2;
        const float *column = stage + unit * nvfp4_stage_stride;
        const float gate_low = dot_e2m1_8_values(gate_block.x, column, tables.e2m1) +
                               dot_e2m1_8_values(gate_block.y, column + 8, tables.e2m1);
        const float gate_high = dot_e2m1_8_values(gate_block.z, column + 16, tables.e2m1) +
                                dot_e2m1_8_values(gate_block.w, column + 24, tables.e2m1);
        const float up_low = dot_e2m1_8_values(up_block.x, column, tables.e2m1) +
                             dot_e2m1_8_values(up_block.y, column + 8, tables.e2m1);
        const float up_high = dot_e2m1_8_values(up_block.z, column + 16, tables.e2m1) +
                              dot_e2m1_8_values(up_block.w, column + 24, tables.e2m1);
        gate_acc = fmaf(gate_low, gate_lo, gate_acc);
        gate_acc = fmaf(gate_high, gate_hi, gate_acc);
        up_acc = fmaf(up_low, up_lo, up_acc);
        up_acc = fmaf(up_high, up_hi, up_acc);
    }
    const float gate_total = reduce_row_group(gate_acc, slot.group_mask);
    const float up_total = reduce_row_group(up_acc, slot.group_mask);
    if (slot.chunk_lane == 0) {
        group.y[slot.row] = silu_gate_up(gate_total) * up_total;
    }
}

// The pre-W6 fused gate/up body with the launcher's grid-stride loop, so the
// grid change can be priced apart from the decode change.
__global__ void __launch_bounds__(gemv_block_threads)
k_control_gate_up_stride(const GemvF32GroupPair *__restrict__ groups, int n, int k) {
    __shared__ DecodeTables tables;
    extern __shared__ float stage[];
    fill_decode_tables(&tables);
    const GemvF32GroupPair group = groups[static_cast<int>(blockIdx.y)];
    const int thread_count = static_cast<int>(blockDim.x);
    for (int index = static_cast<int>(threadIdx.x); index < k; index += thread_count) {
        stage[(index / nvfp4_unit_elems) * nvfp4_stage_stride +
              (index % nvfp4_unit_elems)] = group.x[index];
    }
    __syncthreads();
    const int row_blocks = (n + gemv_rows_per_block - 1) / gemv_rows_per_block;
    for (int block = static_cast<int>(blockIdx.x); block < row_blocks;
         block += static_cast<int>(gridDim.x)) {
        const RowSlot slot = row_slot_at(block, gemv_rows_per_block);
        if (slot.row >= n) {
            continue;
        }
        const size_t packed_row = static_cast<size_t>(slot.row) * static_cast<size_t>(k / 2);
        const size_t scale_row = static_cast<size_t>(slot.row) * static_cast<size_t>(k / nvfp4_scale_elems);
        const uint8_t *gate_row = group.w_packed_gate + packed_row;
        const uint8_t *gate_scale_row = group.w_scales_gate + scale_row;
        const uint8_t *up_row = group.w_packed_up + packed_row;
        const uint8_t *up_scale_row = group.w_scales_up + scale_row;
        const int units = k / 32;
        float gate_acc = 0.0f;
        float up_acc = 0.0f;
        for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
            const uint4 gate_block = *reinterpret_cast<const uint4 *>(gate_row + unit * 16);
            const uint4 up_block = *reinterpret_cast<const uint4 *>(up_row + unit * 16);
            const uint16_t gate_pair = *reinterpret_cast<const uint16_t *>(gate_scale_row + unit * 2);
            const uint16_t up_pair = *reinterpret_cast<const uint16_t *>(up_scale_row + unit * 2);
            const float gate_lo = tables.e4m3[gate_pair & 0xffu] * group.gate_scale_2;
            const float gate_hi = tables.e4m3[gate_pair >> 8] * group.gate_scale_2;
            const float up_lo = tables.e4m3[up_pair & 0xffu] * group.up_scale_2;
            const float up_hi = tables.e4m3[up_pair >> 8] * group.up_scale_2;
            const float *column = stage + unit * nvfp4_stage_stride;
            const float gate_low = dot_e2m1_8_values(gate_block.x, column, tables.e2m1) +
                                   dot_e2m1_8_values(gate_block.y, column + 8, tables.e2m1);
            const float gate_high = dot_e2m1_8_values(gate_block.z, column + 16, tables.e2m1) +
                                    dot_e2m1_8_values(gate_block.w, column + 24, tables.e2m1);
            const float up_low = dot_e2m1_8_values(up_block.x, column, tables.e2m1) +
                                 dot_e2m1_8_values(up_block.y, column + 8, tables.e2m1);
            const float up_high = dot_e2m1_8_values(up_block.z, column + 16, tables.e2m1) +
                                  dot_e2m1_8_values(up_block.w, column + 24, tables.e2m1);
            gate_acc = fmaf(gate_low, gate_lo, gate_acc);
            gate_acc = fmaf(gate_high, gate_hi, gate_acc);
            up_acc = fmaf(up_low, up_lo, up_acc);
            up_acc = fmaf(up_high, up_hi, up_acc);
        }
        const float gate_total = reduce_row_group(gate_acc, slot.group_mask);
        const float up_total = reduce_row_group(up_acc, slot.group_mask);
        if (slot.chunk_lane == 0) {
            group.y[slot.row] = silu_gate_up(gate_total) * up_total;
        }
    }
}

// ------------------------------------------------------------ diagnostics ---
__global__ void __launch_bounds__(gemv_block_threads)
k_weight_only(const GemvF32Group *__restrict__ groups, int n, int k) {
    const GemvF32Group group = groups[static_cast<int>(blockIdx.y)];
    const int row_blocks = (n + gemv_rows_per_block - 1) / gemv_rows_per_block;
    for (int block = static_cast<int>(blockIdx.x); block < row_blocks;
         block += static_cast<int>(gridDim.x)) {
        const RowSlot slot = row_slot_at(block, gemv_rows_per_block);
        if (slot.row >= n) continue;
        const uint8_t *w_row = group.w_packed + (size_t)slot.row * (size_t)(k / 2);
        const uint8_t *s_row = group.w_scales + (size_t)slot.row * (size_t)(k / 16);
        uint32_t acc = 0;
        for (int unit = slot.chunk_lane; unit < k / 32; unit += gemv_lanes_per_row) {
            const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
            const uint16_t sp = *reinterpret_cast<const uint16_t *>(s_row + unit * 2);
            acc += packed.x ^ packed.y ^ packed.z ^ packed.w ^ sp;
        }
        if (acc == 0xdeadbeefu) group.y[slot.row] = 1.0f;
    }
}

__global__ void __launch_bounds__(gemv_block_threads)
k_weight_only_gate_up(const GemvF32GroupPair *__restrict__ groups, int n, int k) {
    const GemvF32GroupPair group = groups[static_cast<int>(blockIdx.y)];
    const int row_blocks = (n + gemv_rows_per_block - 1) / gemv_rows_per_block;
    for (int block = static_cast<int>(blockIdx.x); block < row_blocks;
         block += static_cast<int>(gridDim.x)) {
        const RowSlot slot = row_slot_at(block, gemv_rows_per_block);
        if (slot.row >= n) continue;
        const size_t packed_row = (size_t)slot.row * (size_t)(k / 2);
        const size_t scale_row = (size_t)slot.row * (size_t)(k / 16);
        const uint8_t *g_row = group.w_packed_gate + packed_row;
        const uint8_t *u_row = group.w_packed_up + packed_row;
        const uint8_t *g_s = group.w_scales_gate + scale_row;
        const uint8_t *u_s = group.w_scales_up + scale_row;
        uint32_t acc = 0;
        for (int unit = slot.chunk_lane; unit < k / 32; unit += gemv_lanes_per_row) {
            const uint4 g = *reinterpret_cast<const uint4 *>(g_row + unit * 16);
            const uint4 u = *reinterpret_cast<const uint4 *>(u_row + unit * 16);
            const uint16_t gs = *reinterpret_cast<const uint16_t *>(g_s + unit * 2);
            const uint16_t us = *reinterpret_cast<const uint16_t *>(u_s + unit * 2);
            acc += g.x ^ g.y ^ g.z ^ g.w ^ u.x ^ u.y ^ u.z ^ u.w ^ gs ^ us;
        }
        if (acc == 0xdeadbeefu) group.y[slot.row] = 1.0f;
    }
}

// ---------------------------------------------------------------- buffers ---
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
    for (size_t i = 0; i < host.size(); ++i) host[i] = (uint8_t)((i * 37 + 11) & 0xff);
    CK(cudaMemcpy(b.packed, host.data(), packed_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.scales, host.data(), scale_bytes, cudaMemcpyHostToDevice));
    for (size_t i = 0; i < host.size(); ++i) host[i] = (uint8_t)((i * 91 + 7) & 0xff);
    CK(cudaMemcpy(b.packed_b, host.data(), packed_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.scales_b, host.data(), scale_bytes, cudaMemcpyHostToDevice));
    std::vector<float> xf((size_t)groups * k);
    for (size_t i = 0; i < xf.size(); ++i) xf[i] = 0.01f * (float)((i % 97) - 48);
    CK(cudaMemcpy(b.x, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice));
    return b;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// `kShape` is 0 for the down shape (one matrix, `GemvF32Group`) and 1 for the
// gate/up shape (two matrices, `GemvF32GroupPair`).
enum Arm {
    DOWN_CONTROL,
    DOWN_NEW,
    DOWN_WEIGHT_ONLY,
    UP_CONTROL,
    UP_NEW,
    UP_CONTROL_STRIDE,
    UP_WEIGHT_ONLY,
    WARM_UP,
};

static const char *arm_name(Arm a) {
    switch (a) {
        case DOWN_CONTROL: return "down: control (tables)";
        case DOWN_NEW: return "down: new (hw decode)";
        case DOWN_WEIGHT_ONLY: return "down: weight-only";
        case UP_CONTROL: return "gate/up: control (tables)";
        case UP_NEW: return "gate/up: new (hw decode)";
        case UP_CONTROL_STRIDE: return "gate/up: control + stride";
        case UP_WEIGHT_ONLY: return "gate/up: weight-only";
        case WARM_UP: return "warm-up";
    }
    return "?";
}

static void launch(Arm a, GemvF32Group *recs, GemvF32GroupPair *pairs, dim3 grid,
                   int n, int k, size_t stage) {
    switch (a) {
        case DOWN_CONTROL:
            k_control_down<<<grid, 256, stage>>>(recs, n, k);
            break;
        case DOWN_NEW:
            gemv_nvfp4_f32_split_grouped<<<grid, 256, stage>>>(recs, n, k);
            break;
        case DOWN_WEIGHT_ONLY:
            k_weight_only<<<grid, 256>>>(recs, n, k);
            break;
        case UP_CONTROL:
            k_control_gate_up<<<grid, 256, stage>>>(pairs, n, k);
            break;
        case UP_NEW:
            gemv_nvfp4_f32_split_grouped_gate_up<<<grid, 256, stage>>>(pairs, n, k);
            break;
        case UP_CONTROL_STRIDE:
            k_control_gate_up_stride<<<grid, 256, stage>>>(pairs, n, k);
            break;
        case UP_WEIGHT_ONLY:
            k_weight_only_gate_up<<<grid, 256>>>(pairs, n, k);
            break;
        case WARM_UP:
            k_weight_only<<<grid, 256>>>(recs, n, k);
            break;
    }
}

static void arm_run(Arm a, int n, int k, int groups, int copies, int rounds,
                    int grid_x, double byte_scale) {
    std::vector<Buffers> bufs(copies);
    for (int c = 0; c < copies; ++c) bufs[c] = alloc(groups, n, k);
    std::vector<GemvF32Group> recs((size_t)copies * groups);
    std::vector<GemvF32GroupPair> prs((size_t)copies * groups);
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
            GemvF32GroupPair p;
            p.w_packed_gate = bufs[c].packed + (size_t)g * n * (k / 2);
            p.w_scales_gate = bufs[c].scales + (size_t)g * n * (k / 16);
            p.w_packed_up = bufs[c].packed_b + (size_t)g * n * (k / 2);
            p.w_scales_up = bufs[c].scales_b + (size_t)g * n * (k / 16);
            p.x = bufs[c].x + (size_t)g * k;
            p.y = bufs[c].y + (size_t)g * n;
            p.gate_scale_2 = 0.5f;
            p.up_scale_2 = 0.75f;
            prs[(size_t)c * groups + g] = p;
        }
    }
    std::vector<GemvF32Group *> dev(copies);
    std::vector<GemvF32GroupPair *> devp(copies);
    for (int c = 0; c < copies; ++c) {
        CK(cudaMalloc(&dev[c], (size_t)groups * sizeof(GemvF32Group)));
        CK(cudaMemcpy(dev[c], &recs[(size_t)c * groups], (size_t)groups * sizeof(GemvF32Group), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&devp[c], (size_t)groups * sizeof(GemvF32GroupPair)));
        CK(cudaMemcpy(devp[c], &prs[(size_t)c * groups], (size_t)groups * sizeof(GemvF32GroupPair), cudaMemcpyHostToDevice));
    }
    const size_t stage = (size_t)(k / 32) * 36 * sizeof(float);
    const dim3 grid(grid_x, groups, 1);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (int c = 0; c < copies; ++c) launch(a, dev[c], devp[c], grid, n, k, stage);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<double> ms;
    for (int r = 0; r < rounds; ++r) {
        const int c = r % copies;
        CK(cudaEventRecord(e0));
        launch(a, dev[c], devp[c], grid, n, k, stage);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float t = 0;
        CK(cudaEventElapsedTime(&t, e0, e1));
        ms.push_back(t);
    }
    const double med = median(ms);
    const double bytes = byte_scale * (double)groups * n * (k / 2 + k / 16);
    printf("%-28s grid %2d x %d  med %7.2f us  %6.1f GB/s\n", arm_name(a), grid_x,
           groups, med * 1e3, bytes / (med * 1e-3) / 1e9);
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    for (int c = 0; c < copies; ++c) {
        CK(cudaFree(dev[c]));
        CK(cudaFree(devp[c]));
        CK(cudaFree(bufs[c].packed));
        CK(cudaFree(bufs[c].packed_b));
        CK(cudaFree(bufs[c].scales));
        CK(cudaFree(bufs[c].scales_b));
        CK(cudaFree(bufs[c].x));
        CK(cudaFree(bufs[c].y));
    }
}

// Word-for-word check of the new kernels against the control body, at the
// grid each one is launched with.
static int check(Arm control, Arm swing, int n, int k, int groups, int grid_x,
                 bool is_pair) {
    Buffers b = alloc(groups, n, k);
    std::vector<GemvF32Group> recs(groups);
    std::vector<GemvF32GroupPair> prs(groups);
    for (int g = 0; g < groups; ++g) {
        GemvF32Group r;
        r.w_packed = b.packed + (size_t)g * n * (k / 2);
        r.w_scales = b.scales + (size_t)g * n * (k / 16);
        r.x = b.x + (size_t)g * k;
        r.y = b.y + (size_t)g * n;
        r.scale_2 = 0.5f;
        r.pad = 0;
        recs[g] = r;
        GemvF32GroupPair p;
        p.w_packed_gate = b.packed + (size_t)g * n * (k / 2);
        p.w_scales_gate = b.scales + (size_t)g * n * (k / 16);
        p.w_packed_up = b.packed_b + (size_t)g * n * (k / 2);
        p.w_scales_up = b.scales_b + (size_t)g * n * (k / 16);
        p.x = b.x + (size_t)g * k;
        p.y = b.y + (size_t)g * n;
        p.gate_scale_2 = 0.5f;
        p.up_scale_2 = 0.75f;
        prs[g] = p;
    }
    GemvF32Group *dev;
    GemvF32GroupPair *devp;
    CK(cudaMalloc(&dev, (size_t)groups * sizeof(GemvF32Group)));
    CK(cudaMemcpy(dev, recs.data(), (size_t)groups * sizeof(GemvF32Group), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&devp, (size_t)groups * sizeof(GemvF32GroupPair)));
    CK(cudaMemcpy(devp, prs.data(), (size_t)groups * sizeof(GemvF32GroupPair), cudaMemcpyHostToDevice));
    const size_t words = (size_t)groups * n;
    const size_t stage = (size_t)(k / 32) * 36 * sizeof(float);
    std::vector<float> ref(words);
    CK(cudaMemset(b.y, 0, words * 4));
    launch(control, dev, devp, dim3((n + 31) / 32, groups, 1), n, k, stage);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(ref.data(), b.y, words * 4, cudaMemcpyDeviceToHost));
    std::vector<float> got(words);
    CK(cudaMemset(b.y, 0, words * 4));
    launch(swing, dev, devp, dim3(grid_x, groups, 1), n, k, stage);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(got.data(), b.y, words * 4, cudaMemcpyDeviceToHost));
    size_t differ = 0;
    for (size_t i = 0; i < words; ++i) {
        if (memcmp(&got[i], &ref[i], 4) != 0) ++differ;
    }
    printf("bit-identity %-16s %-24s %zu of %zu words differ\n",
           is_pair ? "gate/up" : "down", arm_name(swing), differ, words);
    CK(cudaFree(dev));
    CK(cudaFree(devp));
    CK(cudaFree(b.packed));
    CK(cudaFree(b.packed_b));
    CK(cudaFree(b.scales));
    CK(cudaFree(b.scales_b));
    CK(cudaFree(b.x));
    CK(cudaFree(b.y));
    return differ != 0;
}

int main(int argc, char **argv) {
    const int rounds = (argc > 1) ? atoi(argv[1]) : 31;
    const int hidden = 2560, inter = 640, groups = 10;
    int bad = 0;
    printf("== bit identity: new (hw decode) against the table body ==\n");
    for (int g : {10, 3, 1}) {
        bad |= check(DOWN_CONTROL, DOWN_NEW, hidden, inter, g, 20, false);
        bad |= check(UP_CONTROL, UP_NEW, inter, hidden, g, 10, true);
    }
    printf("== warm-up ==\n");
    arm_run(WARM_UP, hidden, inter, groups, 2, 101, 20, 1.0);
    printf("== down n=%d k=%d, %d groups, 6 cold copies ==\n", hidden, inter, groups);
    for (int repeat = 0; repeat < 2; ++repeat) {
        arm_run(DOWN_CONTROL, hidden, inter, groups, 6, rounds, 20, 1.0);
        arm_run(DOWN_NEW, hidden, inter, groups, 6, rounds, 20, 1.0);
        arm_run(DOWN_WEIGHT_ONLY, hidden, inter, groups, 6, rounds, 20, 1.0);
    }
    printf("== gate/up fused n=%d k=%d, %d groups, 6 cold copies ==\n", inter, hidden, groups);
    for (int repeat = 0; repeat < 2; ++repeat) {
        arm_run(UP_CONTROL, inter, hidden, groups, 6, rounds, 20, 2.0);
        arm_run(UP_CONTROL_STRIDE, inter, hidden, groups, 6, rounds, 10, 2.0);
        arm_run(UP_NEW, inter, hidden, groups, 6, rounds, 10, 2.0);
        arm_run(UP_WEIGHT_ONLY, inter, hidden, groups, 6, rounds, 10, 2.0);
    }
    return bad;
}
