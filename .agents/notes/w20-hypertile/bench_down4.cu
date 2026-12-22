// W20-HYPERTILE screening bench 4: hyper `down` rows kernels.
//   - w9: 36 blocks x 9 warps (288 threads), one output row a warp (324 rows =
//     9 x 36 exactly), cp.async activation double buffer staged once per block
//     (so every warp reads activation from shared), direct weight loads.
//   - hc8 grouped with a 3-tile weight ring (2 tiles ahead).
// Production shape, 16 cold mix matrices; hc8 arms inject-free (320 rows,
// clamped to 324 warps for the w9 form to keep the grid 36).
//
//   nvcc -arch=sm_120a -O3 -D__CUDA_ARCH_SPECIFIC__ -Xptxas -v \
//        -o /tmp/w20-hypertile/bench_down4 /tmp/w20-hypertile/bench_down4.cu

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
constexpr int kWeightRows = 3;
constexpr int kTile = 1024;
constexpr int kTiles = kHyper / kTile;
constexpr int kGroupsCode = (kLowrank + kWeightRows - 1) / kWeightRows;  // 107
constexpr int kGroupsBoth = (kLowrank + kStreams + kWeightRows - 1) / kWeightRows;  // 108
constexpr int kW9Threads = 9 * 32;
constexpr int kW9Warps = 9;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "bench-down4: line %d %s: %s\n", line, what,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}
#define CHECK(call) check((call), #call, __LINE__)

uint32_t next(uint32_t *s) { *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; return *s; }
float uniform(uint32_t *s) { return static_cast<float>(next(s) & 0xffffffu) / 16777216.0f - 0.5f; }

__device__ __forceinline__ void cp16(void *smem, const void *gmem) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa),
                 "l"(gmem)
                 : "memory");
}
__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void cp_wait1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}
__device__ __forceinline__ void cp_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

template <int kRows, int kThreads>
__device__ __forceinline__ void stage_act4(const float *__restrict__ normed,
                                           float *buf, int at, int hyper) {
    const int t = static_cast<int>(threadIdx.x);
    constexpr int kVec = kRows * kTile / 4;
    for (int i = t; i < kVec; i += kThreads) {
        const int row = i >> 8;
        const int s4 = i & 255;
        cp16(buf + row * kTile + s4 * 4,
             normed + static_cast<long>(row) * hyper + at + s4 * 4);
    }
}

// ---------------------------------------------------------------------------
// w9 bf16 down: 36 blocks x 9 warps, 1 output row a warp, activation staged
// through cp.async once per block, raw bf16 weight tile a warp in shared.
// ---------------------------------------------------------------------------
template <int kRows>
__global__ void __launch_bounds__(kW9Threads)
down_w9_bf16(const float *__restrict__ normed,
             const __nv_bfloat16 *__restrict__ mix_down,
             const __nv_bfloat16 *__restrict__ inject_weight,
             float *__restrict__ lowrank_values, float *__restrict__ injection,
             int hyper, int lowrank, int streams, int rows) {
    __shared__ float park[kW9Warps * kRows];
    extern __shared__ __align__(16) char smem[];
    assert(rows == kRows);
    float *act = reinterpret_cast<float *>(smem);
    __nv_bfloat16 *wbuf = reinterpret_cast<__nv_bfloat16 *>(
        act + 2 * kRows * kTile);
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t % ew_warp;
    const int warp = t / ew_warp;
    const float divisor = static_cast<float>(streams);
    const int total = inject_weight != nullptr ? lowrank + streams : lowrank;
    const int row = static_cast<int>(blockIdx.x) * kW9Warps + warp;
    const bool active = row < total;
    const int clamped = active ? row : 0;
    const __nv_bfloat16 *weight_row =
        clamped < lowrank
            ? mix_down + static_cast<long>(clamped) * hyper
            : inject_weight + static_cast<long>(clamped - lowrank) * hyper;
    float sums[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) sums[r] = 0.0f;
    stage_act4<kRows, kW9Threads>(normed, act, 0, hyper);
    cp_commit();
    stage_act4<kRows, kW9Threads>(normed, act + kRows * kTile, kTile, hyper);
    cp_commit();
    __nv_bfloat16 *wtile = wbuf + warp * kTile;
    uint4 raw[ew_chain_vectors];
    uint4 ahead[ew_chain_vectors];
    ew_chain_load(weight_row, 0, lane, raw);
    for (int h = 0; h < kTiles; ++h) {
        const int at = h * kTile;
        const bool more = at + 2 * kTile <= hyper;
        if (more) {
            ew_chain_load(weight_row, at + kTile, lane, ahead);
        }
        if (h + 1 < kTiles) {
            cp_wait1();
        } else {
            cp_wait0();
        }
        __syncthreads();
        const float *cur = act + (h & 1) * kRows * kTile;
        if (active) {
            uint4 *dst = reinterpret_cast<uint4 *>(wtile);
#pragma unroll
            for (int v = 0; v < ew_chain_vectors; ++v) {
                dst[lane + 32 * v] = raw[v];
            }
            __syncwarp();
#pragma unroll
            for (int j = 0; j < kTile / ew_warp; ++j) {
                const int offset = lane + ew_warp * j;
                const float weight = __bfloat162float(wtile[offset]);
                float value[kRows];
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    value[r] = cur[r * kTile + offset];
                }
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    sums[r] += value[r] * weight;
                }
            }
            __syncwarp();
            if (more) {
#pragma unroll
                for (int v = 0; v < ew_chain_vectors; ++v) {
                    raw[v] = ahead[v];
                }
            }
        }
        __syncthreads();
        if (h + 2 < kTiles) {
            stage_act4<kRows, kW9Threads>(normed,
                                          act + (h & 1) * kRows * kTile,
                                          at + 2 * kTile, hyper);
            cp_commit();
        }
    }
    if (!active) return;
    float *my_park = park + warp * kRows;
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        const float total_sum = ew_warp_sum(sums[r]);
        if (lane == 0) my_park[r] = total_sum;
    }
    __syncwarp();
    if (lane < kRows) {
        const float total_sum = my_park[lane];
        if (row < lowrank) {
            lowrank_values[static_cast<long>(lane) * lowrank + row] =
                ew_activate(total_sum / divisor, activation_silu);
        } else {
            injection[static_cast<long>(lane) * streams + (row - lowrank)] =
                2.0f * ew_sigmoid(total_sum / divisor);
        }
    }
}

// ---------------------------------------------------------------------------
// w9 hc8 down (code rows only in this screening arm): direct int8 code loads
// and shared per-tile scales; activation staged once per block.
// ---------------------------------------------------------------------------
template <int kRows>
__global__ void __launch_bounds__(kW9Threads)
hc8_w9(const float *__restrict__ normed, const int8_t *__restrict__ codes,
       const __half *__restrict__ scales, float *__restrict__ lowrank_values,
       int hyper, int lowrank) {
    __shared__ float park[kW9Warps * kRows];
    __shared__ __half scs[kW9Warps * 32];
    extern __shared__ __align__(16) char smem[];
    float *act = reinterpret_cast<float *>(smem);
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t % ew_warp;
    const int warp = t / ew_warp;
    const float divisor = static_cast<float>(kStreams);
    const int blocks_per_row = hyper / hyper_hc8_block;
    const int row_raw = static_cast<int>(blockIdx.x) * kW9Warps + warp;
    const int row = row_raw < lowrank ? row_raw : lowrank - 1;
    const int8_t *code_row = codes + static_cast<long>(row) * hyper;
    const __half *scale_row = scales + static_cast<long>(row) * blocks_per_row;
    float sums[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) sums[r] = 0.0f;
    stage_act4<kRows, kW9Threads>(normed, act, 0, hyper);
    cp_commit();
    stage_act4<kRows, kW9Threads>(normed, act + kRows * kTile, kTile, hyper);
    cp_commit();
    __half *wsc = scs + warp * 32;
    for (int h = 0; h < kTiles; ++h) {
        const int at = h * kTile;
        if (h + 1 < kTiles) {
            cp_wait1();
        } else {
            cp_wait0();
        }
        __syncthreads();
        const float *cur = act + (h & 1) * kRows * kTile;
        wsc[lane] = scale_row[(at >> 5) + lane];
        __syncwarp();
#pragma unroll
        for (int j = 0; j < kTile / ew_warp; ++j) {
            const int offset = lane + ew_warp * j;
            const float weight = static_cast<float>(code_row[at + offset]) *
                                 __half2float(wsc[j]);
            float value[kRows];
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                value[r] = cur[r * kTile + offset];
            }
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                sums[r] += value[r] * weight;
            }
        }
        __syncwarp();
        __syncthreads();
        if (h + 2 < kTiles) {
            stage_act4<kRows, kW9Threads>(normed,
                                          act + (h & 1) * kRows * kTile,
                                          at + 2 * kTile, hyper);
            cp_commit();
        }
    }
    if (row_raw >= lowrank) return;
    float *my_park = park + warp * kRows;
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        const float total_sum = ew_warp_sum(sums[r]);
        if (lane == 0) my_park[r] = total_sum;
    }
    __syncwarp();
    if (lane < kRows) {
        const float total_sum = my_park[lane];
        lowrank_values[static_cast<long>(lane) * lowrank + row] =
            ew_activate(total_sum / divisor, activation_silu);
    }
}

// ---------------------------------------------------------------------------
// hc8 grouped (3 rows a warp, 1 warp a block) with a 3-tile weight ring
// (2 tiles ahead) and raw code+scale tiles in shared.
// ---------------------------------------------------------------------------
template <int kRows>
__global__ void __launch_bounds__(ew_warp)
hc8_group_ring(const float *__restrict__ normed,
               const int8_t *__restrict__ codes,
               const __half *__restrict__ scales,
               float *__restrict__ lowrank_values, int hyper, int lowrank) {
    extern __shared__ __align__(16) char smem[];
    int8_t *cbuf = reinterpret_cast<int8_t *>(smem);
    __half *sbuf = reinterpret_cast<__half *>(cbuf + kWeightRows * kTile);
    assert(hyper == kHyper && lowrank == kLowrank);
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const float divisor = static_cast<float>(kStreams);
    const int groups = (lowrank + kWeightRows - 1) / kWeightRows;
    const int group = static_cast<int>(blockIdx.x);
    const int blocks_per_row = hyper / hyper_hc8_block;
    const int8_t *code_row[kWeightRows];
    const __half *scale_row[kWeightRows];
#pragma unroll
    for (int i = 0; i < kWeightRows; ++i) {
        const int raw_which = group + i * groups;
        const int which = raw_which < lowrank ? raw_which : lowrank - 1;
        code_row[i] = codes + static_cast<long>(which) * hyper;
        scale_row[i] = scales + static_cast<long>(which) * blocks_per_row;
    }
    float sums[kWeightRows][kRows];
#pragma unroll
    for (int i = 0; i < kWeightRows; ++i) {
#pragma unroll
        for (int t = 0; t < kRows; ++t) sums[i][t] = 0.0f;
    }
    uint4 r0[kWeightRows][2];
    uint4 r1[kWeightRows][2];
    uint4 r2[kWeightRows][2];
#pragma unroll
    for (int i = 0; i < kWeightRows; ++i) {
        ew_chain_load_hc8(code_row[i], 0, lane, r0[i]);
        ew_chain_load_hc8(code_row[i], kTile, lane, r1[i]);
    }
    for (int h = 0; h < kTiles; ++h) {
        const int at = h * kTile;
        if (h + 2 < kTiles) {
#pragma unroll
            for (int i = 0; i < kWeightRows; ++i) {
                ew_chain_load_hc8(code_row[i], at + 2 * kTile, lane, r2[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < kWeightRows; ++i) {
            uint4 *dst = reinterpret_cast<uint4 *>(cbuf + i * kTile);
            dst[lane] = r0[i][0];
            dst[32 + lane] = r0[i][1];
            sbuf[i * 32 + lane] = scale_row[i][(at >> 5) + lane];
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < kTile / ew_warp; ++j) {
            const int offset = lane + ew_warp * j;
            float weight[kWeightRows];
#pragma unroll
            for (int i = 0; i < kWeightRows; ++i) {
                weight[i] = static_cast<float>(cbuf[i * kTile + offset]) *
                            __half2float(sbuf[i * 32 + j]);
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
#pragma unroll
        for (int i = 0; i < kWeightRows; ++i) {
            r0[i][0] = r1[i][0];
            r0[i][1] = r1[i][1];
            r1[i][0] = r2[i][0];
            r1[i][1] = r2[i][1];
        }
    }
    float *park = reinterpret_cast<float *>(cbuf);
    __syncwarp();
#pragma unroll
    for (int i = 0; i < kWeightRows; ++i) {
#pragma unroll
        for (int t = 0; t < kRows; ++t) {
            const float total_sum = ew_warp_sum(sums[i][t]);
            if (lane == 0) park[i * kRows + t] = total_sum;
        }
    }
    __syncwarp();
    if (lane < kWeightRows * kRows) {
        const int i = lane / kRows;
        const int t = lane % kRows;
        const int which = group + i * groups;
        if (which < lowrank) {
            lowrank_values[static_cast<long>(t) * lowrank + which] =
                ew_activate(park[lane] / divisor, activation_silu);
        }
    }
}

// ---------------------------------------------------------------------------
// hc8 grouped staged activation + raw code tile + 3-tile weight ring.
// ---------------------------------------------------------------------------
template <int kRows>
__global__ void __launch_bounds__(96)
hc8_staged_ring(const float *__restrict__ normed,
                const int8_t *__restrict__ codes,
                const __half *__restrict__ scales,
                float *__restrict__ lowrank_values, int hyper, int lowrank) {
    __shared__ float park[3 * kWeightRows * kRows];
    extern __shared__ __align__(16) char smem[];
    float *act = reinterpret_cast<float *>(smem);
    int8_t *cbuf = reinterpret_cast<int8_t *>(act + 2 * kRows * kTile);
    __half *sbuf = reinterpret_cast<__half *>(cbuf + 3 * kWeightRows * kTile);
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t % ew_warp;
    const int warp = t / ew_warp;
    const float divisor = static_cast<float>(kStreams);
    const int groups = (lowrank + kWeightRows - 1) / kWeightRows;
    const int group = static_cast<int>(blockIdx.x) * 3 + warp;
    const int blocks_per_row = hyper / hyper_hc8_block;
    const int8_t *code_row[kWeightRows];
    const __half *scale_row[kWeightRows];
#pragma unroll
    for (int i = 0; i < kWeightRows; ++i) {
        const int raw_which = group + i * groups;
        const int which = raw_which < lowrank ? raw_which : lowrank - 1;
        code_row[i] = codes + static_cast<long>(which) * hyper;
        scale_row[i] = scales + static_cast<long>(which) * blocks_per_row;
    }
    float sums[kWeightRows][kRows];
#pragma unroll
    for (int i = 0; i < kWeightRows; ++i) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) sums[i][r] = 0.0f;
    }
    stage_act4<kRows, 96>(normed, act, 0, hyper);
    cp_commit();
    stage_act4<kRows, 96>(normed, act + kRows * kTile, kTile, hyper);
    cp_commit();
    uint4 r0[kWeightRows][2];
    uint4 r1[kWeightRows][2];
    uint4 r2[kWeightRows][2];
#pragma unroll
    for (int i = 0; i < kWeightRows; ++i) {
        ew_chain_load_hc8(code_row[i], 0, lane, r0[i]);
        ew_chain_load_hc8(code_row[i], kTile, lane, r1[i]);
    }
    int8_t *wcbuf = cbuf + warp * kWeightRows * kTile;
    __half *wsbuf = sbuf + warp * kWeightRows * 32;
    for (int h = 0; h < kTiles; ++h) {
        const int at = h * kTile;
        if (h + 2 < kTiles) {
#pragma unroll
            for (int i = 0; i < kWeightRows; ++i) {
                ew_chain_load_hc8(code_row[i], at + 2 * kTile, lane, r2[i]);
            }
        }
        if (h + 1 < kTiles) {
            cp_wait1();
        } else {
            cp_wait0();
        }
        __syncthreads();
        const float *cur = act + (h & 1) * kRows * kTile;
#pragma unroll
        for (int i = 0; i < kWeightRows; ++i) {
            uint4 *dst = reinterpret_cast<uint4 *>(wcbuf + i * kTile);
            dst[lane] = r0[i][0];
            dst[32 + lane] = r0[i][1];
            wsbuf[i * 32 + lane] = scale_row[i][(at >> 5) + lane];
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < kTile / ew_warp; ++j) {
            const int offset = lane + ew_warp * j;
            float weight[kWeightRows];
#pragma unroll
            for (int i = 0; i < kWeightRows; ++i) {
                weight[i] = static_cast<float>(wcbuf[i * kTile + offset]) *
                            __half2float(wsbuf[i * 32 + j]);
            }
            float value[kRows];
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                value[r] = cur[r * kTile + offset];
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
#pragma unroll
        for (int i = 0; i < kWeightRows; ++i) {
            r0[i][0] = r1[i][0];
            r0[i][1] = r1[i][1];
            r1[i][0] = r2[i][0];
            r1[i][1] = r2[i][1];
        }
        __syncthreads();
        if (h + 2 < kTiles) {
            stage_act4<kRows, 96>(normed, act + (h & 1) * kRows * kTile,
                                  at + 2 * kTile, hyper);
            cp_commit();
        }
    }
    float *my_park = park + warp * kWeightRows * kRows;
#pragma unroll
    for (int i = 0; i < kWeightRows; ++i) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const float total_sum = ew_warp_sum(sums[i][r]);
            if (lane == 0) my_park[i * kRows + r] = total_sum;
        }
    }
    __syncwarp();
    if (lane < kWeightRows * kRows) {
        const int i = lane / kRows;
        const int r = lane % kRows;
        const int which = group + i * groups;
        if (which < lowrank) {
            lowrank_values[static_cast<long>(r) * lowrank + which] =
                ew_activate(my_park[lane] / divisor, activation_silu);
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

const size_t kDownElems = static_cast<size_t>(kMatrices) * kLowrank * kHyper;
const size_t kInjectElems = static_cast<size_t>(kMatrices) * kStreams * kHyper;
const size_t kScaleElems =
    static_cast<size_t>(kMatrices) * kLowrank * (kHyper / hyper_hc8_block);

void ship_bf16(int m, int rows) {
    const __nv_bfloat16 *down =
        g_down + static_cast<long>(m) * kLowrank * kHyper;
    const __nv_bfloat16 *inj =
        g_inject + static_cast<long>(m) * kStreams * kHyper;
    const int groups = kGroupsBoth;
    if (rows == 3) {
        ew_hyper_down_bf16_rows3<<<groups, ew_warp, 3 * 4096>>>(
            g_normed, down, inj, g_lowrank, g_inject_out, kHyper, kLowrank,
            kStreams, rows);
    } else if (rows == 5) {
        ew_hyper_down_bf16_rows5<<<groups, ew_warp, 3 * 4096>>>(
            g_normed, down, inj, g_lowrank, g_inject_out, kHyper, kLowrank,
            kStreams, rows);
    } else {
        ew_hyper_down_bf16_rows<<<kLowrank + kStreams, ew_warp, 4096>>>(
            g_normed, down, inj, g_lowrank, g_inject_out, kHyper, kLowrank,
            kStreams, rows);
    }
}

template <int kRows>
void launch_w9_bf16(int m, int) {
    const __nv_bfloat16 *down =
        g_down + static_cast<long>(m) * kLowrank * kHyper;
    const __nv_bfloat16 *inj =
        g_inject + static_cast<long>(m) * kStreams * kHyper;
    const size_t smem = 2 * kRows * kTile * sizeof(float) +
                        kW9Warps * kTile * sizeof(__nv_bfloat16);
    down_w9_bf16<kRows><<<36, kW9Threads, smem>>>(
        g_normed, down, inj, g_lowrank, g_inject_out, kHyper, kLowrank,
        kStreams, kRows);
}

void ship_hc8_noinj(int m, int rows) {
    const int8_t *codes =
        g_codes + static_cast<long>(m) * kLowrank * kHyper;
    const __half *scales =
        g_scales + static_cast<long>(m) * kLowrank * (kHyper / hyper_hc8_block);
    ew_hyper_down_hc8_rows<<<kLowrank, ew_warp, 4096>>>(
        g_normed, codes, scales, nullptr, g_lowrank, g_inject_out, kHyper,
        kLowrank, kStreams, rows);
}

template <int kRows>
void launch_w9_hc8(int m, int) {
    const int8_t *codes =
        g_codes + static_cast<long>(m) * kLowrank * kHyper;
    const __half *scales =
        g_scales + static_cast<long>(m) * kLowrank * (kHyper / hyper_hc8_block);
    const size_t smem = 2 * kRows * kTile * sizeof(float);
    hc8_w9<kRows><<<36, kW9Threads, smem>>>(
        g_normed, codes, scales, g_lowrank, kHyper, kLowrank);
}

template <int kRows>
void launch_hc8_ring(int m, int) {
    const int8_t *codes =
        g_codes + static_cast<long>(m) * kLowrank * kHyper;
    const __half *scales =
        g_scales + static_cast<long>(m) * kLowrank * (kHyper / hyper_hc8_block);
    hc8_group_ring<kRows><<<kGroupsCode, ew_warp,
                            kWeightRows * kTile + kWeightRows * 64>>>(
        g_normed, codes, scales, g_lowrank, kHyper, kLowrank);
}

template <int kRows>
void launch_hc8_staged_ring(int m, int) {
    const int8_t *codes =
        g_codes + static_cast<long>(m) * kLowrank * kHyper;
    const __half *scales =
        g_scales + static_cast<long>(m) * kLowrank * (kHyper / hyper_hc8_block);
    const size_t smem = 2 * kRows * kTile * sizeof(float) +
                        3 * kWeightRows * kTile + 3 * kWeightRows * 64;
    hc8_staged_ring<kRows><<<36, 96, smem>>>(
        g_normed, codes, scales, g_lowrank, kHyper, kLowrank);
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

    CHECK(cudaFuncSetAttribute(down_w9_bf16<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, 70000));
    CHECK(cudaFuncSetAttribute(hc8_w9<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, 70000));
    CHECK(cudaFuncSetAttribute(hc8_staged_ring<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, 70000));

    int device = 0; cudaDeviceProp p{};
    CHECK(cudaGetDevice(&device)); CHECK(cudaGetDeviceProperties(&p, device));
    const size_t down_bytes = static_cast<size_t>(kLowrank) * kHyper * 2;
    const size_t hc8_bytes = static_cast<size_t>(kLowrank) * (kHyper + (kHyper / hyper_hc8_block) * 2);
    std::printf("device %s, %d SMs; bf16 %.2f MB, hc8 %.2f MB\n", p.name,
                p.multiProcessorCount, down_bytes / 1e6, hc8_bytes / 1e6);

    struct Arm { const char *name; void (*fn)(int, int); };
    for (int rows : {2, 3, 5}) {
        CHECK(cudaMemset(g_lowrank, 0, sizeof(float) * kMaxRows * kLowrank));
        CHECK(cudaMemset(g_inject_out, 0, sizeof(float) * kMaxRows * kStreams));
        ship_bf16(0, rows);
        CHECK(cudaDeviceSynchronize());
        std::vector<float> ref_l(kMaxRows * kLowrank), ref_i(kMaxRows * kStreams);
        CHECK(cudaMemcpy(ref_l.data(), g_lowrank, sizeof(float) * kMaxRows * kLowrank, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(ref_i.data(), g_inject_out, sizeof(float) * kMaxRows * kStreams, cudaMemcpyDeviceToHost));
        std::printf("bf16 rows %d:\n", rows);
        std::vector<Arm> arms;
        if (rows == 2) arms = {{"ship", ship_bf16}, {"w9_2", launch_w9_bf16<2>}};
        else if (rows == 3) arms = {{"ship", ship_bf16}, {"w9_3", launch_w9_bf16<3>}};
        else arms = {{"ship", ship_bf16}, {"w9_5", launch_w9_bf16<5>}};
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
            std::printf("  %-9s %8.2f us %8.1f GB/s %s\n", arm.name, us, down_bytes / (us * 1e3), differ ? "DIFFER" : "equal");
        }

        CHECK(cudaMemset(g_lowrank, 0, sizeof(float) * kMaxRows * kLowrank));
        ship_hc8_noinj(0, rows);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(ref_l.data(), g_lowrank, sizeof(float) * kMaxRows * kLowrank, cudaMemcpyDeviceToHost));
        std::printf("hc8 rows %d (inject-free 320 rows):\n", rows);
        std::vector<Arm> harms;
        if (rows == 2) harms = {{"h_ship", ship_hc8_noinj}, {"h_w9_2", launch_w9_hc8<2>}, {"h_ring2", launch_hc8_ring<2>}, {"h_sring2", launch_hc8_staged_ring<2>}};
        else if (rows == 3) harms = {{"h_ship", ship_hc8_noinj}, {"h_w9_3", launch_w9_hc8<3>}, {"h_ring3", launch_hc8_ring<3>}, {"h_sring3", launch_hc8_staged_ring<3>}};
        else harms = {{"h_ship", ship_hc8_noinj}, {"h_w9_5", launch_w9_hc8<5>}, {"h_ring5", launch_hc8_ring<5>}, {"h_sring5", launch_hc8_staged_ring<5>}};
        for (auto &arm : harms) {
            CHECK(cudaMemset(g_lowrank, 0, sizeof(float) * kMaxRows * kLowrank));
            arm.fn(0, rows);
            CHECK(cudaDeviceSynchronize());
            std::vector<float> lo(kMaxRows * kLowrank);
            CHECK(cudaMemcpy(lo.data(), g_lowrank, sizeof(float) * kMaxRows * kLowrank, cudaMemcpyDeviceToHost));
            const bool differ = compare(ref_l.data(), lo.data(), sizeof(float) * rows * kLowrank);
            const double us = time_plain(arm.fn, rows, iters);
            std::printf("  %-9s %8.2f us %8.1f GB/s %s\n", arm.name, us, hc8_bytes / (us * 1e3), differ ? "DIFFER" : "equal");
        }
    }
    return 0;
}
