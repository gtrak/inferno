// W20-HYPERTILE screening bench: hyper `down` rows kernels (bf16 and hc8).
// Production shape: hidden 2560, streams 4, lowrank 320, hyper 10240, 324
// output rows (320 lowrank + 4 injection), 16 cold mix matrices.
//
//   bf16: shipped grouped rows3/rows5 vs parallel epilogue vs cp.async staged
//         activation (3 warps/block = 36 blocks) with raw bf16 weight tiles.
//   hc8:  shipped ungrouped dispatcher vs grouped (3 rows a warp) vs staged.
//
//   nvcc -arch=sm_120a -O3 -D__CUDA_ARCH_SPECIFIC__ -Xptxas -v \
//        -o /tmp/w20-hypertile/bench_down /tmp/w20-hypertile/bench_down.cu

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "/home/gary/dev/inferno/.agents/worktrees/slot-16/core/src/kernels/elementwise.cu"

namespace {

constexpr int kHidden = 2560;
constexpr int kStreams = 4;
constexpr int kLowrank = 320;
constexpr int kHyper = kStreams * kHidden;
constexpr int kMatrices = 16;
constexpr int kMaxRows = 5;
constexpr int kGroups = (kLowrank + kStreams + 2) / 3;   // 108
constexpr int kWeightRows = 3;
constexpr int kTile = 1024;
constexpr int kTiles = kHyper / kTile;                   // 10

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "bench-down: line %d %s: %s\n", line, what,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}
#define CHECK(call) check((call), #call, __LINE__)

uint32_t next(uint32_t *s) { *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; return *s; }
float uniform(uint32_t *s) { return static_cast<float>(next(s) & 0xffffffu) / 16777216.0f - 0.5f; }

// ---------------------------------------------------------------------------
// The shipped grouped body, with the epilogue spread over 3*kRows lanes.
// ---------------------------------------------------------------------------
template <int kRows>
__global__ void __launch_bounds__(ew_warp)
down_par(const float *__restrict__ normed,
         const __nv_bfloat16 *__restrict__ mix_down,
         const __nv_bfloat16 *__restrict__ inject_weight,
         float *__restrict__ lowrank_values, float *__restrict__ injection,
         int hyper, int lowrank, int streams, int rows) {
    extern __shared__ float shared[];
    assert(rows == kRows);
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const float divisor = static_cast<float>(streams);
    const int total = inject_weight != nullptr ? lowrank + streams : lowrank;
    const int groups = (total + kWeightRows - 1) / kWeightRows;
    const int group = static_cast<int>(blockIdx.x);
    assert(group < groups);
    const __nv_bfloat16 *weight_row[kWeightRows];
#pragma unroll
    for (int i = 0; i < kWeightRows; ++i) {
        const int which = group + i * groups;
        if (which >= total) {
            weight_row[i] = mix_down;
        } else if (which < lowrank) {
            weight_row[i] = mix_down + static_cast<long>(which) * hyper;
        } else {
            assert(inject_weight != nullptr);
            weight_row[i] =
                inject_weight + static_cast<long>(which - lowrank) * hyper;
        }
    }
    float sums[kWeightRows][kRows];
#pragma unroll
    for (int i = 0; i < kWeightRows; ++i) {
#pragma unroll
        for (int t = 0; t < kRows; ++t) sums[i][t] = 0.0f;
    }
    int at = 0;
    uint4 raw[kWeightRows][ew_chain_vectors];
    uint4 ahead[kWeightRows][ew_chain_vectors];
    if (at + ew_chain_tile <= hyper) {
#pragma unroll
        for (int i = 0; i < kWeightRows; ++i) {
            ew_chain_load(weight_row[i], at, lane, raw[i]);
        }
    }
    while (at + ew_chain_tile <= hyper) {
        const int nxt = at + ew_chain_tile;
        const bool more = nxt + ew_chain_tile <= hyper;
        if (more) {
#pragma unroll
            for (int i = 0; i < kWeightRows; ++i) {
                ew_chain_load(weight_row[i], nxt, lane, ahead[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < kWeightRows; ++i) {
            ew_chain_stage(raw[i], lane, shared + i * ew_chain_tile_floats);
        }
        __syncwarp();
        for (int j = 0; j < ew_chain_tile / ew_warp; ++j) {
            const int offset = lane + ew_warp * j;
            float weight[kWeightRows];
#pragma unroll
            for (int i = 0; i < kWeightRows; ++i) {
                weight[i] = shared[i * ew_chain_tile_floats + offset];
            }
            float value[kRows];
#pragma unroll
            for (int t = 0; t < kRows; ++t) {
                value[t] = normed[static_cast<long>(t) * hyper + at + offset];
            }
#pragma unroll
            for (int t = 0; t < kRows; ++t) {
#pragma unroll
                for (int i = 0; i < kWeightRows; ++i) {
                    sums[i][t] += value[t] * weight[i];
                }
            }
        }
        __syncwarp();
        if (more) {
#pragma unroll
            for (int i = 0; i < kWeightRows; ++i) {
#pragma unroll
                for (int v = 0; v < ew_chain_vectors; ++v) {
                    raw[i][v] = ahead[i][v];
                }
            }
        }
        at = nxt;
    }
    for (int index = at + lane; index < hyper; index += ew_warp) {
#pragma unroll
        for (int i = 0; i < kWeightRows; ++i) {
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
    for (int i = 0; i < kWeightRows; ++i) {
#pragma unroll
        for (int t = 0; t < kRows; ++t) {
            const float total_sum = ew_warp_sum(sums[i][t]);
            if (lane == 0) {
                shared[i * kRows + t] = total_sum;
            }
        }
    }
    __syncwarp();
    if (lane < kWeightRows * kRows) {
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

// ---------------------------------------------------------------------------
// Staged activation (cp.async double buffer) + 3 warps a block (36 blocks)
// + bf16 weights staged raw in shared (transpose to the lane+32j order).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void bench_cp_async16(void *smem, const void *gmem) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa),
                 "l"(gmem)
                 : "memory");
}
__device__ __forceinline__ void bench_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void bench_cp_wait1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}
__device__ __forceinline__ void bench_cp_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

template <int kRows>
__device__ __forceinline__ void stage_act(const float *__restrict__ normed,
                                          float *buf, int at, int hyper,
                                          int threads) {
    const int t = static_cast<int>(threadIdx.x);
    constexpr int kVec = kRows * kTile / 4;
    for (int i = t; i < kVec; i += threads) {
        const int row = i >> 8;               // / (kTile/4 = 256)
        const int s4 = i & 255;
        bench_cp_async16(buf + row * kTile + s4 * 4,
                         normed + static_cast<long>(row) * hyper + at + s4 * 4);
    }
}

template <int kRows>
__global__ void __launch_bounds__(96)
down_staged(const float *__restrict__ normed,
            const __nv_bfloat16 *__restrict__ mix_down,
            const __nv_bfloat16 *__restrict__ inject_weight,
            float *__restrict__ lowrank_values, float *__restrict__ injection,
            int hyper, int lowrank, int streams, int rows) {
    static_assert(kRows >= 1 && kRows <= 5, "rows");
    extern __shared__ __align__(16) char smem[];
    assert(rows == kRows);
    assert(hyper == kHyper && lowrank == kLowrank && streams == kStreams);
    float *act = reinterpret_cast<float *>(smem);
    __nv_bfloat16 *wbuf = reinterpret_cast<__nv_bfloat16 *>(
        act + 2 * kRows * kTile);
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t % ew_warp;
    const int warp = t / ew_warp;
    const float divisor = static_cast<float>(streams);
    const int total = inject_weight != nullptr ? lowrank + streams : lowrank;
    const int groups = (total + kWeightRows - 1) / kWeightRows;
    const int group = static_cast<int>(blockIdx.x) * 3 + warp;
    const bool active = group < groups;
    const __nv_bfloat16 *weight_row[kWeightRows];
#pragma unroll
    for (int i = 0; i < kWeightRows; ++i) {
        const int which = group + i * groups;
        if (!active || which >= total) {
            weight_row[i] = mix_down;
        } else if (which < lowrank) {
            weight_row[i] = mix_down + static_cast<long>(which) * hyper;
        } else {
            weight_row[i] =
                inject_weight + static_cast<long>(which - lowrank) * hyper;
        }
    }
    float sums[kWeightRows][kRows];
#pragma unroll
    for (int i = 0; i < kWeightRows; ++i) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) sums[i][r] = 0.0f;
    }
    // Stage activation tiles 0 and 1.
    stage_act<kRows>(normed, act, 0, hyper, 96);
    bench_cp_commit();
    stage_act<kRows>(normed, act + kRows * kTile, kTile, hyper, 96);
    bench_cp_commit();
    uint4 raw[kWeightRows][ew_chain_vectors];
    uint4 ahead[kWeightRows][ew_chain_vectors];
    if (active) {
#pragma unroll
        for (int i = 0; i < kWeightRows; ++i) {
            ew_chain_load(weight_row[i], 0, lane, raw[i]);
        }
    }
    __nv_bfloat16 *wrow_base = wbuf + warp * kWeightRows * kTile;
    for (int h = 0; h < kTiles; ++h) {
        const int at = h * kTile;
        const bool more = at + 2 * kTile <= hyper;
        if (active && more) {
#pragma unroll
            for (int i = 0; i < kWeightRows; ++i) {
                ew_chain_load(weight_row[i], at + kTile, lane, ahead[i]);
            }
        }
        if (h + 1 < kTiles) {
            bench_cp_wait1();
        } else {
            bench_cp_wait0();
        }
        __syncthreads();
        const float *cur = act + (h & 1) * kRows * kTile;
        if (active) {
#pragma unroll
            for (int i = 0; i < kWeightRows; ++i) {
                uint4 *dst =
                    reinterpret_cast<uint4 *>(wrow_base + i * kTile);
#pragma unroll
                for (int v = 0; v < ew_chain_vectors; ++v) {
                    dst[lane + 32 * v] = raw[i][v];
                }
            }
            __syncwarp();
            for (int j = 0; j < kTile / ew_warp; ++j) {
                const int offset = lane + ew_warp * j;
                float value[kRows];
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    value[r] = cur[r * kTile + offset];
                }
                float weight[kWeightRows];
#pragma unroll
                for (int i = 0; i < kWeightRows; ++i) {
                    weight[i] =
                        __bfloat162float(wrow_base[i * kTile + offset]);
                }
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
#pragma unroll
                    for (int i = 0; i < kWeightRows; ++i) {
                        sums[i][r] += value[r] * weight[i];
                    }
                }
            }
            __syncwarp();
            if (more) {
#pragma unroll
                for (int i = 0; i < kWeightRows; ++i) {
#pragma unroll
                    for (int v = 0; v < ew_chain_vectors; ++v) {
                        raw[i][v] = ahead[i][v];
                    }
                }
            }
        }
        __syncthreads();
        if (h + 2 < kTiles) {
            stage_act<kRows>(normed, act + (h & 1) * kRows * kTile,
                             at + 2 * kTile, hyper, 96);
            bench_cp_commit();
        }
    }
    if (!active) return;
    float *park = reinterpret_cast<float *>(wrow_base);
#pragma unroll
    for (int i = 0; i < kWeightRows; ++i) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const float total_sum = ew_warp_sum(sums[i][r]);
            if (lane == 0) {
                park[i * kRows + r] = total_sum;
            }
        }
    }
    __syncwarp();
    if (lane < kWeightRows * kRows) {
        const int i = lane / kRows;
        const int r = lane % kRows;
        const int which = group + i * groups;
        if (which < total) {
            const float total_sum = park[lane];
            if (which < lowrank) {
                lowrank_values[static_cast<long>(r) * lowrank + which] =
                    ew_activate(total_sum / divisor, activation_silu);
            } else {
                injection[static_cast<long>(r) * streams + (which - lowrank)] =
                    2.0f * ew_sigmoid(total_sum / divisor);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// hc8: grouped 3 weight rows a warp, f32 dequant staged in shared (the
// ungrouped shipped kernel's operand read), global activation reads.
// ---------------------------------------------------------------------------
template <int kRows>
__global__ void __launch_bounds__(ew_warp)
hc8_down_grouped(const float *__restrict__ normed,
                 const int8_t *__restrict__ mix_down,
                 const __half *__restrict__ mix_down_scales,
                 const __nv_bfloat16 *__restrict__ inject_weight,
                 float *__restrict__ lowrank_values,
                 float *__restrict__ injection, int hyper, int lowrank,
                 int streams, int rows) {
    extern __shared__ float shared[];
    assert(rows == kRows);
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const float divisor = static_cast<float>(streams);
    const int total = inject_weight != nullptr ? lowrank + streams : lowrank;
    const int groups = (total + kWeightRows - 1) / kWeightRows;
    const int group = static_cast<int>(blockIdx.x);
    assert(group < groups);
    const int blocks_per_row = hyper / hyper_hc8_block;
    const int8_t *code_row[kWeightRows];
    const __half *scale_row[kWeightRows];
    bool is_code[kWeightRows];
#pragma unroll
    for (int i = 0; i < kWeightRows; ++i) {
        const int which = group + i * groups;
        if (which >= total) {
            // inactive slot: read a valid code row, store nothing
            is_code[i] = true;
            code_row[i] = mix_down;
            scale_row[i] = mix_down_scales;
        } else if (which < lowrank) {
            is_code[i] = true;
            code_row[i] = mix_down + static_cast<long>(which) * hyper;
            scale_row[i] =
                mix_down_scales + static_cast<long>(which) * blocks_per_row;
        } else {
            is_code[i] = false;
            code_row[i] = nullptr;
            scale_row[i] = nullptr;
        }
    }
    float sums[kWeightRows][kRows];
#pragma unroll
    for (int i = 0; i < kWeightRows; ++i) {
#pragma unroll
        for (int t = 0; t < kRows; ++t) sums[i][t] = 0.0f;
    }
    const __nv_bfloat16 *inject_row[kWeightRows];
#pragma unroll
    for (int i = 0; i < kWeightRows; ++i) {
        const int which = group + i * groups;
        if (!is_code[i] && which < total) {
            inject_row[i] =
                inject_weight + static_cast<long>(which - lowrank) * hyper;
        } else {
            inject_row[i] = inject_weight;
        }
    }
    int at = 0;
    uint4 raw[kWeightRows][ew_chain_vectors];
    uint4 ahead[kWeightRows][ew_chain_vectors];
    if (at + ew_chain_tile <= hyper) {
#pragma unroll
        for (int i = 0; i < kWeightRows; ++i) {
            if (is_code[i]) {
                ew_chain_load_hc8(code_row[i], at, lane, raw[i]);
            } else {
                ew_chain_load(inject_row[i], at, lane, raw[i]);
            }
        }
    }
    while (at + ew_chain_tile <= hyper) {
        const int nxt = at + ew_chain_tile;
        const bool more = nxt + ew_chain_tile <= hyper;
        if (more) {
#pragma unroll
            for (int i = 0; i < kWeightRows; ++i) {
                if (is_code[i]) {
                    ew_chain_load_hc8(code_row[i], nxt, lane, ahead[i]);
                } else {
                    ew_chain_load(inject_row[i], nxt, lane, ahead[i]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < kWeightRows; ++i) {
            if (is_code[i]) {
                ew_chain_stage_hc8(raw[i], scale_row[i], at, lane,
                                   shared + i * ew_chain_tile_floats);
            } else {
                ew_chain_stage(raw[i], lane,
                               shared + i * ew_chain_tile_floats);
            }
        }
        __syncwarp();
        for (int j = 0; j < ew_chain_tile / ew_warp; ++j) {
            const int offset = lane + ew_warp * j;
            float weight[kWeightRows];
#pragma unroll
            for (int i = 0; i < kWeightRows; ++i) {
                weight[i] = shared[i * ew_chain_tile_floats + offset];
            }
            float value[kRows];
#pragma unroll
            for (int t = 0; t < kRows; ++t) {
                value[t] = normed[static_cast<long>(t) * hyper + at + offset];
            }
#pragma unroll
            for (int t = 0; t < kRows; ++t) {
#pragma unroll
                for (int i = 0; i < kWeightRows; ++i) {
                    sums[i][t] += value[t] * weight[i];
                }
            }
        }
        __syncwarp();
        if (more) {
#pragma unroll
            for (int i = 0; i < kWeightRows; ++i) {
#pragma unroll
                for (int v = 0; v < ew_chain_vectors; ++v) {
                    raw[i][v] = ahead[i][v];
                }
            }
        }
        at = nxt;
    }
    for (int index = at + lane; index < hyper; index += ew_warp) {
#pragma unroll
        for (int i = 0; i < kWeightRows; ++i) {
            const float weight =
                is_code[i]
                    ? static_cast<float>(code_row[i][index]) *
                          __half2float(scale_row[i][index / hyper_hc8_block])
                    : __bfloat162float(inject_row[i][index]);
#pragma unroll
            for (int t = 0; t < kRows; ++t) {
                sums[i][t] +=
                    normed[static_cast<long>(t) * hyper + index] * weight;
            }
        }
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < kWeightRows; ++i) {
#pragma unroll
        for (int t = 0; t < kRows; ++t) {
            const float total_sum = ew_warp_sum(sums[i][t]);
            if (lane == 0) {
                shared[i * kRows + t] = total_sum;
            }
        }
    }
    __syncwarp();
    if (lane < kWeightRows * kRows) {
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

// ---------------------------------------------------------------------------
// hc8 staged: cp.async activation + raw code tile + per-tile scales in shared,
// 3 warps a block (36 blocks).
// ---------------------------------------------------------------------------
template <int kRows>
__global__ void __launch_bounds__(96)
hc8_down_staged(const float *__restrict__ normed,
                const int8_t *__restrict__ mix_down,
                const __half *__restrict__ mix_down_scales,
                const __nv_bfloat16 *__restrict__ inject_weight,
                float *__restrict__ lowrank_values,
                float *__restrict__ injection, int hyper, int lowrank,
                int streams, int rows) {
    static_assert(kRows >= 1 && kRows <= 5, "rows");
    extern __shared__ __align__(16) char smem[];
    assert(rows == kRows);
    assert(hyper == kHyper && lowrank == kLowrank && streams == kStreams);
    float *act = reinterpret_cast<float *>(smem);
    int8_t *cbuf = reinterpret_cast<int8_t *>(act + 2 * kRows * kTile);
    __half *sbuf = reinterpret_cast<__half *>(cbuf + 3 * kWeightRows * 2048);
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t % ew_warp;
    const int warp = t / ew_warp;
    const float divisor = static_cast<float>(streams);
    const int total = inject_weight != nullptr ? lowrank + streams : lowrank;
    const int groups = (total + kWeightRows - 1) / kWeightRows;
    const int group = static_cast<int>(blockIdx.x) * 3 + warp;
    const bool active = group < groups;
    const int blocks_per_row = hyper / hyper_hc8_block;
    const int8_t *code_row[kWeightRows];
    const __half *scale_row[kWeightRows];
    const __nv_bfloat16 *inject_row[kWeightRows];
    bool is_code[kWeightRows];
#pragma unroll
    for (int i = 0; i < kWeightRows; ++i) {
        const int which = group + i * groups;
        if (!active || which >= total) {
            is_code[i] = true;
            code_row[i] = mix_down;
            scale_row[i] = mix_down_scales;
            inject_row[i] = inject_weight;
        } else if (which < lowrank) {
            is_code[i] = true;
            code_row[i] = mix_down + static_cast<long>(which) * hyper;
            scale_row[i] =
                mix_down_scales + static_cast<long>(which) * blocks_per_row;
            inject_row[i] = inject_weight;
        } else {
            is_code[i] = false;
            code_row[i] = mix_down;
            scale_row[i] = mix_down_scales;
            inject_row[i] =
                inject_weight + static_cast<long>(which - lowrank) * hyper;
        }
    }
    float sums[kWeightRows][kRows];
#pragma unroll
    for (int i = 0; i < kWeightRows; ++i) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) sums[i][r] = 0.0f;
    }
    stage_act<kRows>(normed, act, 0, hyper, 96);
    bench_cp_commit();
    stage_act<kRows>(normed, act + kRows * kTile, kTile, hyper, 96);
    bench_cp_commit();
    uint4 raw[kWeightRows][ew_chain_vectors];
    uint4 ahead[kWeightRows][ew_chain_vectors];
    if (active) {
#pragma unroll
        for (int i = 0; i < kWeightRows; ++i) {
            if (is_code[i]) {
                ew_chain_load_hc8(code_row[i], 0, lane, raw[i]);
            } else {
                ew_chain_load(inject_row[i], 0, lane, raw[i]);
            }
        }
    }
    int8_t *wbase = cbuf + warp * kWeightRows * 2048;
    __half *wsb = sbuf + warp * kWeightRows * 32;
    for (int h = 0; h < kTiles; ++h) {
        const int at = h * kTile;
        const bool more = at + 2 * kTile <= hyper;
        if (active && more) {
#pragma unroll
            for (int i = 0; i < kWeightRows; ++i) {
                if (is_code[i]) {
                    ew_chain_load_hc8(code_row[i], at + kTile, lane, ahead[i]);
                } else {
                    ew_chain_load(inject_row[i], at + kTile, lane, ahead[i]);
                }
            }
        }
        if (h + 1 < kTiles) {
            bench_cp_wait1();
        } else {
            bench_cp_wait0();
        }
        __syncthreads();
        const float *cur = act + (h & 1) * kRows * kTile;
        if (active) {
#pragma unroll
            for (int i = 0; i < kWeightRows; ++i) {
                if (is_code[i]) {
                    uint4 *dst =
                        reinterpret_cast<uint4 *>(wbase + i * 2048);
                    dst[lane] = raw[i][0];
                    dst[32 + lane] = raw[i][1];
                    wsb[i * 32 + lane] = scale_row[i][(at >> 5) + lane];
                } else {
                    uint4 *dst =
                        reinterpret_cast<uint4 *>(wbase + i * 2048);
#pragma unroll
                    for (int v = 0; v < ew_chain_vectors; ++v) {
                        dst[lane + 32 * v] = raw[i][v];
                    }
                }
            }
            __syncwarp();
            for (int j = 0; j < kTile / ew_warp; ++j) {
                const int offset = lane + ew_warp * j;
                float value[kRows];
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    value[r] = cur[r * kTile + offset];
                }
                float weight[kWeightRows];
#pragma unroll
                for (int i = 0; i < kWeightRows; ++i) {
                    if (is_code[i]) {
                        weight[i] = static_cast<float>(
                                        wbase[i * 2048 + offset]) *
                                    __half2float(wsb[i * 32 + j]);
                    } else {
                        weight[i] = __bfloat162float(
                            reinterpret_cast<__nv_bfloat16 *>(
                                wbase + i * 2048)[offset]);
                    }
                }
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
#pragma unroll
                    for (int i = 0; i < kWeightRows; ++i) {
                        sums[i][r] += value[r] * weight[i];
                    }
                }
            }
            __syncwarp();
            if (more) {
#pragma unroll
                for (int i = 0; i < kWeightRows; ++i) {
#pragma unroll
                    for (int v = 0; v < ew_chain_vectors; ++v) {
                        raw[i][v] = ahead[i][v];
                    }
                }
            }
        }
        __syncthreads();
        if (h + 2 < kTiles) {
            stage_act<kRows>(normed, act + (h & 1) * kRows * kTile,
                             at + 2 * kTile, hyper, 96);
            bench_cp_commit();
        }
    }
    if (!active) return;
    float *park = reinterpret_cast<float *>(wbase);
#pragma unroll
    for (int i = 0; i < kWeightRows; ++i) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const float total_sum = ew_warp_sum(sums[i][r]);
            if (lane == 0) {
                park[i * kRows + r] = total_sum;
            }
        }
    }
    __syncwarp();
    if (lane < kWeightRows * kRows) {
        const int i = lane / kRows;
        const int r = lane % kRows;
        const int which = group + i * groups;
        if (which < total) {
            const float total_sum = park[lane];
            if (which < lowrank) {
                lowrank_values[static_cast<long>(r) * lowrank + which] =
                    ew_activate(total_sum / divisor, activation_silu);
            } else {
                injection[static_cast<long>(r) * streams + (which - lowrank)] =
                    2.0f * ew_sigmoid(total_sum / divisor);
            }
        }
    }
}

__nv_bfloat16 *g_down = nullptr;
__nv_bfloat16 *g_inject = nullptr;
int8_t *g_codes = nullptr;
__half *g_scales = nullptr;
float *g_normed = nullptr;
float *g_lowrank = nullptr;
float *g_inject_out = nullptr;
float *g_lowrank_ref = nullptr;
float *g_inject_ref = nullptr;

const size_t kDownElems = static_cast<size_t>(kMatrices) * kLowrank * kHyper;
const size_t kInjectElems = static_cast<size_t>(kMatrices) * kStreams * kHyper;
const size_t kScaleElems =
    static_cast<size_t>(kMatrices) * kLowrank * (kHyper / hyper_hc8_block);

void ship_bf16(int m, int rows) {
    const __nv_bfloat16 *down =
        g_down + static_cast<long>(m) * kLowrank * kHyper;
    const __nv_bfloat16 *inj =
        g_inject + static_cast<long>(m) * kStreams * kHyper;
    const int down_blocks = kLowrank + kStreams;
    const int groups = (down_blocks + 2) / 3;
    if (rows == 3) {
        ew_hyper_down_bf16_rows3<<<groups, ew_warp, 3 * 4096>>>(
            g_normed, down, inj, g_lowrank, g_inject_out, kHyper, kLowrank,
            kStreams, rows);
    } else if (rows == 5) {
        ew_hyper_down_bf16_rows5<<<groups, ew_warp, 3 * 4096>>>(
            g_normed, down, inj, g_lowrank, g_inject_out, kHyper, kLowrank,
            kStreams, rows);
    } else {
        ew_hyper_down_bf16_rows<<<down_blocks, ew_warp, 4096>>>(
            g_normed, down, inj, g_lowrank, g_inject_out, kHyper, kLowrank,
            kStreams, rows);
    }
}

template <int kRows>
void launch_par(int m, int) {
    const __nv_bfloat16 *down =
        g_down + static_cast<long>(m) * kLowrank * kHyper;
    const __nv_bfloat16 *inj =
        g_inject + static_cast<long>(m) * kStreams * kHyper;
    down_par<kRows><<<kGroups, ew_warp, 3 * 4096>>>(
        g_normed, down, inj, g_lowrank, g_inject_out, kHyper, kLowrank,
        kStreams, kRows);
}

template <int kRows>
void launch_staged(int m, int) {
    const __nv_bfloat16 *down =
        g_down + static_cast<long>(m) * kLowrank * kHyper;
    const __nv_bfloat16 *inj =
        g_inject + static_cast<long>(m) * kStreams * kHyper;
    const int blocks = (kGroups + 2) / 3;   // 36
    const size_t smem = 2 * kRows * kTile * sizeof(float) +
                        3 * kWeightRows * kTile * sizeof(__nv_bfloat16);
    down_staged<kRows><<<blocks, 96, smem>>>(
        g_normed, down, inj, g_lowrank, g_inject_out, kHyper, kLowrank,
        kStreams, kRows);
}

void ship_hc8(int m, int rows) {
    const int8_t *codes =
        g_codes + static_cast<long>(m) * kLowrank * kHyper;
    const __half *scales =
        g_scales + static_cast<long>(m) * kLowrank * (kHyper / hyper_hc8_block);
    const __nv_bfloat16 *inj =
        g_inject + static_cast<long>(m) * kStreams * kHyper;
    const int down_blocks = kLowrank + kStreams;
    ew_hyper_down_hc8_rows<<<down_blocks, ew_warp, 4096>>>(
        g_normed, codes, scales, inj, g_lowrank, g_inject_out, kHyper,
        kLowrank, kStreams, rows);
}

template <int kRows>
void launch_hc8_grouped(int m, int) {
    const int8_t *codes =
        g_codes + static_cast<long>(m) * kLowrank * kHyper;
    const __half *scales =
        g_scales + static_cast<long>(m) * kLowrank * (kHyper / hyper_hc8_block);
    const __nv_bfloat16 *inj =
        g_inject + static_cast<long>(m) * kStreams * kHyper;
    hc8_down_grouped<kRows><<<kGroups, ew_warp, 3 * 4096>>>(
        g_normed, codes, scales, inj, g_lowrank, g_inject_out, kHyper,
        kLowrank, kStreams, kRows);
}

template <int kRows>
void launch_hc8_staged(int m, int) {
    const int8_t *codes =
        g_codes + static_cast<long>(m) * kLowrank * kHyper;
    const __half *scales =
        g_scales + static_cast<long>(m) * kLowrank * (kHyper / hyper_hc8_block);
    const __nv_bfloat16 *inj =
        g_inject + static_cast<long>(m) * kStreams * kHyper;
    const int blocks = (kGroups + 2) / 3;
    const size_t smem = 2 * kRows * kTile * sizeof(float) +
                        3 * kWeightRows * 2048 +
                        3 * kWeightRows * 32 * sizeof(__half);
    hc8_down_staged<kRows><<<blocks, 96, smem>>>(
        g_normed, codes, scales, inj, g_lowrank, g_inject_out, kHyper,
        kLowrank, kStreams, kRows);
}

double time_plain(void (*fn)(int, int), int rows, int iters) {
    cudaEvent_t a{}, b{};
    CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    std::vector<double> samples;
    for (int r = 0; r < 6; ++r) {
        for (int i = 0; i < 8; ++i) fn(i % kMatrices, rows);
        CHECK(cudaEventRecord(a));
        for (int i = 0; i < iters; ++i) fn(i % kMatrices, rows);
        CHECK(cudaEventRecord(b));
        CHECK(cudaEventSynchronize(b));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, a, b));
        samples.push_back(ms * 1000.0 / iters);
    }
    CHECK(cudaEventDestroy(a)); CHECK(cudaEventDestroy(b));
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

int compare(const void *ref, const void *out, size_t n) {
    const unsigned char *a = static_cast<const unsigned char *>(ref);
    const unsigned char *b = static_cast<const unsigned char *>(out);
    size_t differ = 0;
    for (size_t i = 0; i < n; ++i) differ += a[i] != b[i];
    return differ != 0;
}

}  // namespace

int main(int argc, char **argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 60;
    uint32_t s = 0x9e3779b9u;
    CHECK(cudaMalloc(&g_down, sizeof(__nv_bfloat16) * kDownElems));
    CHECK(cudaMalloc(&g_inject, sizeof(__nv_bfloat16) * kInjectElems));
    CHECK(cudaMalloc(&g_codes, sizeof(int8_t) * kDownElems));
    CHECK(cudaMalloc(&g_scales, sizeof(__half) * kScaleElems));
    CHECK(cudaMalloc(&g_normed, sizeof(float) * kMaxRows * kHyper));
    CHECK(cudaMalloc(&g_lowrank, sizeof(float) * kMaxRows * kLowrank));
    CHECK(cudaMalloc(&g_inject_out, sizeof(float) * kMaxRows * kStreams));
    CHECK(cudaMalloc(&g_lowrank_ref, sizeof(float) * kMaxRows * kLowrank));
    CHECK(cudaMalloc(&g_inject_ref, sizeof(float) * kMaxRows * kStreams));

    std::vector<__nv_bfloat16> down(kDownElems);
    for (auto &v : down) v = __float2bfloat16(uniform(&s) * 0.01f);
    std::vector<__nv_bfloat16> inject(kInjectElems);
    for (auto &v : inject) v = __float2bfloat16(uniform(&s) * 0.01f);
    std::vector<int8_t> codes(kDownElems);
    for (auto &v : codes) v = static_cast<int8_t>(next(&s) % 255 - 127);
    std::vector<__half> scales(kScaleElems);
    for (auto &v : scales) v = __float2half(0.0005f + 0.0004f * uniform(&s));
    std::vector<float> normed(static_cast<size_t>(kMaxRows) * kHyper);
    for (auto &v : normed) v = uniform(&s);
    CHECK(cudaMemcpy(g_down, down.data(), sizeof(__nv_bfloat16) * kDownElems, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_inject, inject.data(), sizeof(__nv_bfloat16) * kInjectElems, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_codes, codes.data(), sizeof(int8_t) * kDownElems, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_scales, scales.data(), sizeof(__half) * kScaleElems, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_normed, normed.data(), sizeof(float) * kMaxRows * kHyper, cudaMemcpyHostToDevice));

    // Opt in to the staged kernels' >48 KiB dynamic shared (rows 5).
    CHECK(cudaFuncSetAttribute(down_staged<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CHECK(cudaFuncSetAttribute(hc8_down_staged<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));

    int device = 0; cudaDeviceProp p{};
    CHECK(cudaGetDevice(&device)); CHECK(cudaGetDeviceProperties(&p, device));
    const size_t down_bytes = static_cast<size_t>(kLowrank) * kHyper * 2;
    const size_t hc8_bytes = static_cast<size_t>(kLowrank) * (kHyper + (kHyper / hyper_hc8_block) * 2);
    std::printf("device %s, %d SMs, shared/SM %zu B, shared/block %zu B, regs/SM %d; bf16 %.2f MB, hc8 %.2f MB\n",
                p.name, p.multiProcessorCount, (size_t)p.sharedMemPerMultiprocessor,
                (size_t)p.sharedMemPerBlock, p.regsPerMultiprocessor,
                down_bytes / 1e6, hc8_bytes / 1e6);

    struct Arm { const char *name; void (*fn)(int, int); };
    std::vector<Arm> bf16_arms = {
        {"ship", ship_bf16},
        {"par3", launch_par<3>},
        {"staged3", launch_staged<3>},
    };
    std::vector<Arm> hc8_arms = {
        {"h_ship", ship_hc8},
        {"h_grp3", launch_hc8_grouped<3>},
        {"h_stg3", launch_hc8_staged<3>},
    };
    // Reference outputs at rows 3.
    CHECK(cudaMemset(g_lowrank, 0, sizeof(float) * kMaxRows * kLowrank));
    CHECK(cudaMemset(g_inject_out, 0, sizeof(float) * kMaxRows * kStreams));
    ship_bf16(0, 3);
    CHECK(cudaDeviceSynchronize());
    std::vector<float> lref(kMaxRows * kLowrank);
    std::vector<float> iref(kMaxRows * kStreams);
    CHECK(cudaMemcpy(lref.data(), g_lowrank, sizeof(float) * kMaxRows * kLowrank, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(iref.data(), g_inject_out, sizeof(float) * kMaxRows * kStreams, cudaMemcpyDeviceToHost));

    std::printf("%-10s %10s %10s %8s\n", "bf16 arm", "us", "GB/s", "identity");
    for (auto &arm : bf16_arms) {
        CHECK(cudaMemset(g_lowrank, 0, sizeof(float) * kMaxRows * kLowrank));
        CHECK(cudaMemset(g_inject_out, 0, sizeof(float) * kMaxRows * kStreams));
        arm.fn(0, 3);
        CHECK(cudaDeviceSynchronize());
        std::vector<float> lo(kMaxRows * kLowrank);
        std::vector<float> io(kMaxRows * kStreams);
        CHECK(cudaMemcpy(lo.data(), g_lowrank, sizeof(float) * kMaxRows * kLowrank, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(io.data(), g_inject_out, sizeof(float) * kMaxRows * kStreams, cudaMemcpyDeviceToHost));
        const bool differ = compare(lref.data(), lo.data(), sizeof(float) * 3 * kLowrank) ||
                            compare(iref.data(), io.data(), sizeof(float) * 3 * kStreams);
        const double us = time_plain(arm.fn, 3, iters);
        std::printf("%-10s %10.2f %10.1f %8s\n", arm.name, us, down_bytes / (us * 1e3), differ ? "DIFFER" : "equal");
    }
    std::printf("%-10s %10s %10s %8s\n", "hc8 arm", "us", "GB/s", "identity");
    CHECK(cudaMemset(g_lowrank, 0, sizeof(float) * kMaxRows * kLowrank));
    CHECK(cudaMemset(g_inject_out, 0, sizeof(float) * kMaxRows * kStreams));
    ship_hc8(0, 3);
    CHECK(cudaDeviceSynchronize());
    std::vector<float> hlref(kMaxRows * kLowrank);
    std::vector<float> hiref(kMaxRows * kStreams);
    CHECK(cudaMemcpy(hlref.data(), g_lowrank, sizeof(float) * kMaxRows * kLowrank, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(hiref.data(), g_inject_out, sizeof(float) * kMaxRows * kStreams, cudaMemcpyDeviceToHost));
    for (auto &arm : hc8_arms) {
        CHECK(cudaMemset(g_lowrank, 0, sizeof(float) * kMaxRows * kLowrank));
        CHECK(cudaMemset(g_inject_out, 0, sizeof(float) * kMaxRows * kStreams));
        arm.fn(0, 3);
        CHECK(cudaDeviceSynchronize());
        std::vector<float> lo(kMaxRows * kLowrank);
        std::vector<float> io(kMaxRows * kStreams);
        CHECK(cudaMemcpy(lo.data(), g_lowrank, sizeof(float) * kMaxRows * kLowrank, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(io.data(), g_inject_out, sizeof(float) * kMaxRows * kStreams, cudaMemcpyDeviceToHost));
        const bool differ = compare(hlref.data(), lo.data(), sizeof(float) * 3 * kLowrank) ||
                            compare(hiref.data(), io.data(), sizeof(float) * 3 * kStreams);
        const double us = time_plain(arm.fn, 3, iters);
        std::printf("%-10s %10.2f %10.1f %8s\n", arm.name, us, hc8_bytes / (us * 1e3), differ ? "DIFFER" : "equal");
    }

    // rows 2 and 5 (bf16 and hc8).
    for (int rows : {2, 5}) {
        std::vector<Arm> arms;
        std::vector<float> ref_l(kMaxRows * kLowrank), ref_i(kMaxRows * kStreams);
        CHECK(cudaMemset(g_lowrank, 0, sizeof(float) * kMaxRows * kLowrank));
        CHECK(cudaMemset(g_inject_out, 0, sizeof(float) * kMaxRows * kStreams));
        ship_bf16(0, rows);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(ref_l.data(), g_lowrank, sizeof(float) * kMaxRows * kLowrank, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(ref_i.data(), g_inject_out, sizeof(float) * kMaxRows * kStreams, cudaMemcpyDeviceToHost));
        if (rows == 2) {
            arms = {{"ship", ship_bf16}, {"par2", launch_par<2>}, {"staged2", launch_staged<2>}};
        } else {
            arms = {{"ship", ship_bf16}, {"par5", launch_par<5>}, {"staged5", launch_staged<5>}};
        }
        std::printf("bf16 rows %d: %-10s %10s %10s %8s\n", rows, "arm", "us", "GB/s", "identity");
        for (auto &arm : arms) {
            CHECK(cudaMemset(g_lowrank, 0, sizeof(float) * kMaxRows * kLowrank));
            CHECK(cudaMemset(g_inject_out, 0, sizeof(float) * kMaxRows * kStreams));
            arm.fn(0, rows);
            CHECK(cudaDeviceSynchronize());
            std::vector<float> lo(kMaxRows * kLowrank), io(kMaxRows * kStreams);
            CHECK(cudaMemcpy(lo.data(), g_lowrank, sizeof(float) * kMaxRows * kLowrank, cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(io.data(), g_inject_out, sizeof(float) * kMaxRows * kStreams, cudaMemcpyDeviceToHost));
            const bool differ = compare(ref_l.data(), lo.data(), sizeof(float) * rows * kLowrank) ||
                                compare(ref_i.data(), io.data(), sizeof(float) * rows * kStreams);
            const double us = time_plain(arm.fn, rows, iters);
            std::printf("bf16 rows %d: %-10s %10.2f %10.1f %8s\n", rows, arm.name, us, down_bytes / (us * 1e3), differ ? "DIFFER" : "equal");
        }
        CHECK(cudaMemset(g_lowrank, 0, sizeof(float) * kMaxRows * kLowrank));
        CHECK(cudaMemset(g_inject_out, 0, sizeof(float) * kMaxRows * kStreams));
        ship_hc8(0, rows);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(ref_l.data(), g_lowrank, sizeof(float) * kMaxRows * kLowrank, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(ref_i.data(), g_inject_out, sizeof(float) * kMaxRows * kStreams, cudaMemcpyDeviceToHost));
        if (rows == 2) {
            arms = {{"h_ship", ship_hc8}, {"h_grp2", launch_hc8_grouped<2>}, {"h_stg2", launch_hc8_staged<2>}};
        } else {
            arms = {{"h_ship", ship_hc8}, {"h_grp5", launch_hc8_grouped<5>}, {"h_stg5", launch_hc8_staged<5>}};
        }
        std::printf("hc8 rows %d: %-10s %10s %10s %8s\n", rows, "arm", "us", "GB/s", "identity");
        for (auto &arm : arms) {
            CHECK(cudaMemset(g_lowrank, 0, sizeof(float) * kMaxRows * kLowrank));
            CHECK(cudaMemset(g_inject_out, 0, sizeof(float) * kMaxRows * kStreams));
            arm.fn(0, rows);
            CHECK(cudaDeviceSynchronize());
            std::vector<float> lo(kMaxRows * kLowrank), io(kMaxRows * kStreams);
            CHECK(cudaMemcpy(lo.data(), g_lowrank, sizeof(float) * kMaxRows * kLowrank, cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(io.data(), g_inject_out, sizeof(float) * kMaxRows * kStreams, cudaMemcpyDeviceToHost));
            const bool differ = compare(ref_l.data(), lo.data(), sizeof(float) * rows * kLowrank) ||
                                compare(ref_i.data(), io.data(), sizeof(float) * rows * kStreams);
            const double us = time_plain(arm.fn, rows, iters);
            std::printf("hc8 rows %d: %-10s %10.2f %10.1f %8s\n", rows, arm.name, us, hc8_bytes / (us * 1e3), differ ? "DIFFER" : "equal");
        }
    }
    return 0;
}
