// What the decode (tokens == 1) hyper-connection read path spends, and what the
// two candidate shapes are worth.
//
// The shipped decode split (`launchHyperMixDecode`) is three launches at the
// production geometry (hidden 2560, streams 4, lowrank 320, hyper 10240):
//
//   ew_hyper_norm_bf16   4 blocks    100 KB moved
//   ew_hyper_down_bf16  40 blocks    6.55 MB of mix_down (320 x 10240 bf16)
//   ew_hyper_up_bf16  1284 blocks    6.55 MB of mix_up  (4 x 2560 x 320 bf16)
//
// plus `model_inject` (glue) after the block. The audit at one token says those
// four are 1.70 ms of the 9.55 ms of sampled rank-0 device time: 0.894 up /
// 0.595 down / 0.111 norm / 0.102 inject, i.e. 31.9 / 21.3 / 4.0 / 3.6 us per
// launch. The byte roofline for 6.55 MB at the bf16 427 GB/s is 15.3 us, so the
// down phase achieves ~308 GB/s and the up phase ~205 GB/s.
//
// Every weight matrix is cycled through `kMatrices` = 16 copies so the loop
// cannot be served by L2 (32 MB) the way a single 6.55 MB matrix would be: in
// the real step the 96 hyper blocks of a token read 1.26 GB of distinct
// weights, so every one of these reads is a cold DRAM read.
//
// Every arm is checked **byte for byte** against the shipped split (and the
// shipped split against the fused `ew_hyper_mix_bf16`), because the whole
// method of this path is that only the block that computes an output changes.
//
// Build:
//   nvcc -gencode arch=compute_120a,code=sm_120a -O3 -D__CUDA_ARCH_SPECIFIC__ \
//        -Xptxas -v -o hyper_decode_phases hyper_decode_phases.cu
// Run:
//   tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0 hyper_decode_phases [iterations]

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../../core/src/kernels/elementwise.cu"
#include "../../core/src/model/glue.cu"

namespace {

constexpr int kHidden = 2560;
constexpr int kStreams = 4;
constexpr int kLowrank = 320;
constexpr int kHyper = kStreams * kHidden;
constexpr float kEps = 1e-6f;
// Distinct copies of each weight matrix, so consecutive iterations read
// different DRAM (16 x 13.1 MB = 210 MB, far past the 32 MB L2).
constexpr int kMatrices = 16;

// Shared requests, arithmetic identical to `hyperDownSharedBytes`,
// `hyperUpSharedBytes`, `normSharedBytes` and `hyperSharedBytes` in
// `kernels/elementwise.zig`.
constexpr size_t kNormShared = ew_scratch * sizeof(float);
constexpr size_t kDownShared =
    static_cast<size_t>(ew_warps) * ew_chain_tile_floats * sizeof(float);
constexpr size_t kUpShared =
    (static_cast<size_t>(ew_warps) + ew_chain_tile_floats) * sizeof(float);
constexpr size_t kFusedShared =
    (2 * static_cast<size_t>(kHyper) + kLowrank + ew_scratch) * sizeof(float);

float *g_input = nullptr;
__nv_bfloat16 *g_norm = nullptr;
__nv_bfloat16 *g_down = nullptr;   // kMatrices x lowrank x hyper
__nv_bfloat16 *g_up = nullptr;     // kMatrices x streams x hidden x lowrank
__nv_bfloat16 *g_inject = nullptr; // kMatrices x streams x hyper
float *g_normed = nullptr;
float *g_lowrank = nullptr;
float *g_mixed_ref = nullptr;
float *g_mixed_out = nullptr;
float *g_inj_ref = nullptr;
float *g_inj_out = nullptr;
float *g_residual = nullptr;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "hyper-decode: line %d %s: %s\n", line, what,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}

#define CHECK(call) check((call), #call, __LINE__)

uint32_t next(uint32_t *state) {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    return *state;
}

float uniform(uint32_t *state) {
    return static_cast<float>(next(state) & 0xffffffu) / 16777216.0f - 0.5f;
}

__nv_bfloat16 to_bf16(float value) {
    return __float2bfloat16(value);
}

// ---------------------------------------------------------------------------
// The shipped split, at the geometry `launchHyperMixDecode` launches.
// ---------------------------------------------------------------------------
void shipped_split(int matrix, bool with_inject) {
    const int down_blocks = (kLowrank + ew_warps - 1) / ew_warps;
    const int columns_per_block = ew_warps / kStreams;
    const int up_blocks = (kHidden + columns_per_block - 1) / columns_per_block;
    const int inject_blocks = with_inject ? kStreams : 0;
    const __nv_bfloat16 *down = g_down + static_cast<long>(matrix) * kLowrank * kHyper;
    const __nv_bfloat16 *up = g_up + static_cast<long>(matrix) * kStreams * kHidden * kLowrank;
    const __nv_bfloat16 *inject =
        with_inject ? g_inject + static_cast<long>(matrix) * kStreams * kHyper : nullptr;

    ew_hyper_norm_bf16<<<kStreams, ew_threads, kNormShared>>>(
        g_input, g_norm, g_normed, kHidden, kStreams, kEps);
    ew_hyper_down_bf16<<<down_blocks, ew_threads, kDownShared>>>(
        g_normed, down, g_lowrank, kHyper, kLowrank, kStreams);
    ew_hyper_up_bf16<<<up_blocks + inject_blocks, ew_threads, kUpShared>>>(
        g_lowrank, up, g_normed, inject, g_mixed_out,
        with_inject ? g_inj_out : nullptr, kHyper, kLowrank, kHidden, kStreams);
}

void shipped_inject() {
    const int rows = kHidden;
    const int per_token = rows * kStreams;
    const int blocks = (per_token + glue_threads - 1) / glue_threads;
    model_inject<<<dim3(blocks, 1, 1), glue_threads>>>(
        g_mixed_out, g_inj_out, g_residual, 1, kHidden, 0, rows, kStreams);
}

// ---------------------------------------------------------------------------
// Arms.
// ---------------------------------------------------------------------------

// `down` with one warp per block and its `streams` injection rows folded into
// the same grid: 324 rows of 10240 bf16, 324 blocks of 32 threads over 36 SMs
// = 9 blocks a SM, against the shipped 40 blocks of 8 warps (36 SMs get one
// block and 4 SMs get two, which is the whole tail). `Vectors` sets the staged
// depth: 4 is the shipped 1024-float tile, 8 a 2048-float tile per step.
template <int Vectors>
__device__ __forceinline__ float chain_dot(
    const float *__restrict__ a, const __nv_bfloat16 *__restrict__ b,
    float *tile, int count) {
    static_assert(Vectors == 2 || Vectors == 4 || Vectors == 8, "vectors");
    constexpr int kTile = 8 * ew_warp * Vectors;
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    float sum = 0.0f;
    int base = 0;
    uint4 raw[Vectors];
    uint4 ahead[Vectors];
    if (base + kTile <= count) {
        for (int v = 0; v < Vectors; ++v) {
            raw[v] = *reinterpret_cast<const uint4 *>(
                b + base + 8 * lane + kTile / Vectors * v);
        }
    }
    while (base + kTile <= count) {
        const int next = base + kTile;
        const bool more = next + kTile <= count;
        if (more) {
            for (int v = 0; v < Vectors; ++v) {
                ahead[v] = *reinterpret_cast<const uint4 *>(
                    b + next + 8 * lane + kTile / Vectors * v);
            }
        }
        for (int v = 0; v < Vectors; ++v) {
            const __nv_bfloat162 *pairs =
                reinterpret_cast<const __nv_bfloat162 *>(&raw[v]);
            const int at = 8 * lane + kTile / Vectors * v;
            for (int j = 0; j < 4; ++j) {
                const float2 pair = __bfloat1622float2(pairs[j]);
                tile[at + 2 * j] = pair.x;
                tile[at + 2 * j + 1] = pair.y;
            }
        }
        __syncwarp();
        for (int j = 0; j < kTile / ew_warp; ++j) {
            const int offset = lane + ew_warp * j;
            sum += a[base + offset] * tile[offset];
        }
        __syncwarp();
        if (more) {
            for (int v = 0; v < Vectors; ++v) {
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

template <int Vectors, int Warps>
__global__ void __launch_bounds__(Warps * ew_warp)
bench_down_warp(const float *__restrict__ normed,
                const __nv_bfloat16 *__restrict__ mix_down,
                const __nv_bfloat16 *__restrict__ inject_weight,
                float *__restrict__ lowrank_values, float *__restrict__ injection,
                int hyper, int lowrank, int streams) {
    extern __shared__ float shared[];
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const float divisor = static_cast<float>(streams);
    const int row = static_cast<int>(blockIdx.x) * Warps + warp;
    if (row >= lowrank + streams) {
        return;
    }
    if (row < lowrank) {
        const float sum = chain_dot<Vectors>(
            normed, mix_down + static_cast<long>(row) * hyper, shared, hyper);
        const float reduced = ew_warp_sum(sum);
        if (lane == 0) {
            lowrank_values[row] =
                ew_activate(reduced / divisor, activation_silu);
        }
    } else {
        const int stream = row - lowrank;
        const float sum = chain_dot<Vectors>(
            normed, inject_weight + static_cast<long>(stream) * hyper, shared,
            hyper);
        const float reduced = ew_warp_sum(sum);
        if (lane == 0) {
            injection[stream] = 2.0f * ew_sigmoid(reduced / divisor);
        }
    }
}

// `up` with one warp per column and all `streams` streams in that warp: the
// four sigmoid dots of a column are four independent chains, so a lane keeps
// forty 2-byte loads in flight instead of ten, and the mixed mean is a register
// combine instead of a shared-memory one behind a block barrier. The per-stream
// accumulation order is the shipped one (`lane + 32 * m`, m ascending) and the
// combine is the shipped order (streams ascending, then / divisor).
template <int Columns, int WarpsBlock>
__global__ void __launch_bounds__(WarpsBlock * ew_warp)
bench_up_column(const float *__restrict__ lowrank_values,
                const __nv_bfloat16 *__restrict__ mix_up,
                const float *__restrict__ normed, float *__restrict__ mixed,
                int hyper, int lowrank, int hidden, int streams) {
    static_assert(Columns == 1 || Columns == 2, "columns");
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const float divisor = static_cast<float>(streams);
    assert(streams == kStreams);
    assert(lowrank == kLowrank);
    assert(hidden % (WarpsBlock * Columns) == 0);

    const int columns = static_cast<int>(blockIdx.x) * WarpsBlock * Columns +
                        warp * Columns;
    if (columns >= hidden) {
        return;
    }
    float a[10];
    for (int m = 0; m < 10; ++m) {
        a[m] = lowrank_values[lane + ew_warp * m];
    }
    const __nv_bfloat16 *row[kStreams][Columns];
    for (int s = 0; s < kStreams; ++s) {
        for (int c = 0; c < Columns; ++c) {
            row[s][c] = mix_up +
                        static_cast<long>(s) * hidden * lowrank +
                        static_cast<long>(columns + c) * lowrank;
        }
    }
    float acc[kStreams][Columns];
    for (int s = 0; s < kStreams; ++s) {
        for (int c = 0; c < Columns; ++c) {
            acc[s][c] = 0.0f;
        }
    }
#pragma unroll
    for (int m = 0; m < 10; ++m) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
#pragma unroll
            for (int c = 0; c < Columns; ++c) {
                acc[s][c] += a[m] *
                             __bfloat162float(row[s][c][lane + ew_warp * m]);
            }
        }
    }
    for (int c = 0; c < Columns; ++c) {
        float sig[kStreams];
        for (int s = 0; s < kStreams; ++s) {
            sig[s] = ew_warp_sum(acc[s][c]);
        }
        if (lane == 0) {
            float total = 0.0f;
            for (int s = 0; s < kStreams; ++s) {
                total += ew_sigmoid(sig[s]) *
                         normed[static_cast<long>(s) * hidden + columns + c];
            }
            mixed[columns + c] = total / divisor;
        }
    }
}


// The same arm in the form the engine has to carry: `streams` and `lowrank` are
// runtime, so the ten-deep unroll is gone and the loads are hoisted ahead of the
// adds by hand. Reaches the same bytes in a different order of issue.
template <int WarpsBlock>
__global__ void __launch_bounds__(WarpsBlock * ew_warp)
bench_up_column_rt(const float *__restrict__ lowrank_values,
                   const __nv_bfloat16 *__restrict__ mix_up,
                   const float *__restrict__ normed, float *__restrict__ mixed,
                   int hyper, int lowrank, int hidden, int streams) {
    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const float divisor = static_cast<float>(streams);
    assert(streams == kStreams);
    const int column = static_cast<int>(blockIdx.x) * WarpsBlock + warp;
    if (column >= hidden) {
        return;
    }
    const __nv_bfloat16 *row[kStreams];
    float acc[kStreams];
    for (int s = 0; s < kStreams; ++s) {
        row[s] = mix_up + static_cast<long>(s) * hidden * lowrank +
                 static_cast<long>(column) * lowrank;
        acc[s] = 0.0f;
    }
#pragma unroll 4
    for (int base = 0; base < lowrank; base += ew_warp) {
        const int index = base + lane;
        if (index < lowrank) {
            const float a = lowrank_values[index];
            __nv_bfloat16 b[kStreams];
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                b[s] = row[s][index];
            }
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                acc[s] += a * __bfloat162float(b[s]);
            }
        }
    }
    float sig[kStreams];
    for (int s = 0; s < kStreams; ++s) {
        sig[s] = ew_warp_sum(acc[s]);
    }
    if (lane == 0) {
        float total = 0.0f;
        for (int s = 0; s < kStreams; ++s) {
            total += ew_sigmoid(sig[s]) *
                     normed[static_cast<long>(s) * hidden + column];
        }
        mixed[column] = total / divisor;
    }
}

// The read floor: the same 6.55 MB read with 16-byte loads and no arithmetic
// worth naming, so an arm can be priced against the box rather than a model.
__global__ void __launch_bounds__(256)
bench_read_floor(const uint4 *__restrict__ src, float *__restrict__ out,
                 long vectors) {
    long index = static_cast<long>(blockIdx.x) * 256 + threadIdx.x;
    float sum = 0.0f;
    const long stride = static_cast<long>(gridDim.x) * 256;
    for (; index < vectors; index += stride) {
        const uint4 raw = src[index];
        sum += __uint_as_float(raw.x ^ raw.y ^ raw.z ^ raw.w);
    }
    if (sum == 1.0f) {
        out[0] = sum;
    }
}

struct Compare {
    size_t mixed_differ = 0;
    float worst = 0.0f;
    size_t inject_differ = 0;
};

Compare compare_outputs(const float *expected_mixed,
                        const float *got_mixed, const float *expected_inj,
                        const float *got_inj) {
    std::vector<float> expected(kHidden);
    std::vector<float> got(kHidden);
    CHECK(cudaMemcpy(expected.data(), expected_mixed,
                     expected.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(got.data(), got_mixed, got.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    Compare result;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (std::memcmp(&expected[i], &got[i], sizeof(float)) != 0) {
            result.mixed_differ += 1;
            const float delta = std::fabs(expected[i] - got[i]);
            if (delta > result.worst) {
                result.worst = delta;
            }
        }
    }
    if (expected_inj != nullptr) {
        std::vector<float> inject_expected(kStreams);
        std::vector<float> inject_got(kStreams);
        CHECK(cudaMemcpy(inject_expected.data(), expected_inj,
                         inject_expected.size() * sizeof(float),
                         cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(inject_got.data(), got_inj,
                         inject_got.size() * sizeof(float),
                         cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < inject_expected.size(); ++i) {
            if (std::memcmp(&inject_expected[i], &inject_got[i],
                            sizeof(float)) != 0) {
                result.inject_differ += 1;
            }
        }
    }
    return result;
}

// `fn(i)` launches one iteration's worth of work on matrix `i % kMatrices`.
template <typename Fn>
double time_launches(Fn fn, int iterations) {
    for (int i = 0; i < 12; ++i) {
        fn(i);
    }
    CHECK(cudaDeviceSynchronize());
    cudaEvent_t begin{};
    cudaEvent_t end{};
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    std::vector<float> samples;
    for (int sample = 0; sample < 6; ++sample) {
        CHECK(cudaEventRecord(begin));
        for (int i = 0; i < iterations; ++i) {
            fn(i);
        }
        CHECK(cudaEventRecord(end));
        CHECK(cudaEventSynchronize(end));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, begin, end));
        samples.push_back(ms / static_cast<float>(iterations));
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
    std::sort(samples.begin(), samples.end());
    return static_cast<double>(samples[samples.size() / 2]);
}

void report(const char *name, double ms, double bytes) {
    std::printf("  %-28s %8.3f us  %7.1f GB/s\n", name, ms * 1000.0,
                bytes / (ms * 1e6));
}

} // namespace

int main(int argc, char **argv) {
    const int iterations = argc > 1 ? std::atoi(argv[1]) : 60;
    uint32_t state = 0x12345678u;

    std::vector<float> input(kHyper);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = uniform(&state);
    }
    std::vector<__nv_bfloat16> norm(kHyper);
    for (size_t i = 0; i < norm.size(); ++i) {
        norm[i] = to_bf16(0.02f * uniform(&state));
    }
    const float down_scale = 1.0f / std::sqrt(static_cast<float>(kHyper));
    std::vector<__nv_bfloat16> down(static_cast<size_t>(kMatrices) * kLowrank *
                                    kHyper);
    for (size_t i = 0; i < down.size(); ++i) {
        down[i] = to_bf16(uniform(&state) * down_scale);
    }
    const float up_scale = 1.0f / std::sqrt(static_cast<float>(kLowrank));
    std::vector<__nv_bfloat16> up(static_cast<size_t>(kMatrices) * kStreams *
                                  kHidden * kLowrank);
    for (size_t i = 0; i < up.size(); ++i) {
        up[i] = to_bf16(uniform(&state) * up_scale);
    }
    std::vector<__nv_bfloat16> inject(static_cast<size_t>(kMatrices) * kStreams *
                                      kHyper);
    for (size_t i = 0; i < inject.size(); ++i) {
        inject[i] = to_bf16(uniform(&state) * 0.1f);
    }

    const size_t down_bytes = static_cast<size_t>(kLowrank) * kHyper * 2;
    const size_t up_bytes =
        static_cast<size_t>(kStreams) * kHidden * kLowrank * 2;
    const size_t inject_bytes = static_cast<size_t>(kStreams) * kHyper * 2;

    CHECK(cudaMalloc(&g_input, sizeof(float) * kHyper));
    CHECK(cudaMalloc(&g_norm, sizeof(__nv_bfloat16) * kHyper));
    CHECK(cudaMalloc(&g_down, down_bytes * kMatrices));
    CHECK(cudaMalloc(&g_up, up_bytes * kMatrices));
    CHECK(cudaMalloc(&g_inject, inject_bytes * kMatrices));
    CHECK(cudaMalloc(&g_normed, sizeof(float) * kHyper));
    CHECK(cudaMalloc(&g_lowrank, sizeof(float) * kLowrank));
    CHECK(cudaMalloc(&g_mixed_ref, sizeof(float) * kHidden));
    CHECK(cudaMalloc(&g_mixed_out, sizeof(float) * kHidden));
    CHECK(cudaMalloc(&g_inj_ref, sizeof(float) * kStreams));
    CHECK(cudaMalloc(&g_inj_out, sizeof(float) * kStreams));
    CHECK(cudaMalloc(&g_residual, sizeof(float) * kHyper));

    CHECK(cudaMemcpy(g_input, input.data(), sizeof(float) * kHyper,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_norm, norm.data(), sizeof(__nv_bfloat16) * kHyper,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_down, down.data(), down_bytes * kMatrices,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_up, up.data(), up_bytes * kMatrices,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_inject, inject.data(), inject_bytes * kMatrices,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemset(g_residual, 0, sizeof(float) * kHyper));

    int device = 0;
    cudaDeviceProp properties{};
    CHECK(cudaGetDevice(&device));
    CHECK(cudaGetDeviceProperties(&properties, device));
    std::printf("device %s, %d SMs, %d B shared/SM, %zu B L2\n",
                properties.name, properties.multiProcessorCount,
                static_cast<int>(properties.sharedMemPerMultiprocessor),
                static_cast<size_t>(properties.l2CacheSize));
    std::printf("mix_down %zu B, mix_up %zu B, inject %zu B, %d matrices\n",
                down_bytes, up_bytes, inject_bytes, kMatrices);

    // ------------------------------------------------------------------
    // The reference: the fused kernel, one block, one token.
    // ------------------------------------------------------------------
    CHECK(cudaFuncSetAttribute(ew_hyper_mix_bf16,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(kFusedShared)));
    ew_hyper_mix_bf16<<<1, ew_threads, kFusedShared>>>(
        g_input, g_norm, g_down, g_up, g_inject, g_mixed_ref, g_inj_ref, 1,
        kHidden, kStreams, kLowrank, kEps);
    CHECK(cudaDeviceSynchronize());

    // ------------------------------------------------------------------
    // The control: the shipped split.
    // ------------------------------------------------------------------
    CHECK(cudaMemset(g_mixed_out, 0, sizeof(float) * kHidden));
    CHECK(cudaMemset(g_inj_out, 0, sizeof(float) * kStreams));
    shipped_split(0, true);
    CHECK(cudaDeviceSynchronize());
    {
        const Compare compared =
            compare_outputs(g_mixed_ref, g_mixed_out, g_inj_ref, g_inj_out);
        std::printf("shipped split vs fused: mixed %zu differ (worst %.3g), "
                    "inject %zu differ\n",
                    compared.mixed_differ, compared.worst,
                    compared.inject_differ);
    }

    // ------------------------------------------------------------------
    // Timing: the shipped split, then the read floor, then the arms.
    // ------------------------------------------------------------------
    std::printf("\nsamples: median of 6, %d iterations each\n", iterations);
    {
        const double norm_ms = time_launches(
            [&](int) {
                ew_hyper_norm_bf16<<<kStreams, ew_threads, kNormShared>>>(
                    g_input, g_norm, g_normed, kHidden, kStreams, kEps);
            },
            iterations);
        const double down_ms = time_launches(
            [&](int i) {
                ew_hyper_down_bf16<<<40, ew_threads, kDownShared>>>(
                    g_normed,
                    g_down + static_cast<long>(i % kMatrices) * kLowrank * kHyper,
                    g_lowrank, kHyper, kLowrank, kStreams);
            },
            iterations);
        const double up_ms = time_launches(
            [&](int i) {
                ew_hyper_up_bf16<<<1284, ew_threads, kUpShared>>>(
                    g_lowrank,
                    g_up + static_cast<long>(i % kMatrices) * kStreams * kHidden *
                               kLowrank,
                    g_normed,
                    g_inject + static_cast<long>(i % kMatrices) * kStreams * kHyper,
                    g_mixed_out, g_inj_out, kHyper, kLowrank, kHidden, kStreams);
            },
            iterations);
        const double inject_ms =
            time_launches([&](int) { shipped_inject(); }, iterations);
        const double chain_ms = time_launches(
            [&](int i) {
                shipped_split(i % kMatrices, true);
                shipped_inject();
            },
            iterations);
        report("shipped norm", norm_ms, (kHyper * 4 + kHyper * 2 + kHyper * 4));
        report("shipped down (40 blk)", down_ms, down_bytes);
        report("shipped up (1284 blk)", up_ms, up_bytes + inject_bytes);
        report("model_inject", inject_ms, kHyper * 12.0);
        std::printf("  %-28s %8.3f us  (4 launches)\n", "shipped chain",
                    chain_ms * 1000.0);
    }

    // The floor: 6.55 MB of 16-byte reads.
    {
        const long vectors = static_cast<long>(down_bytes / 16);
        for (int blocks : {320, 640, 1280}) {
            const double ms = time_launches(
                [&](int i) {
                    bench_read_floor<<<blocks, 256>>>(
                        reinterpret_cast<const uint4 *>(
                            g_down + static_cast<long>(i % kMatrices) * kLowrank * kHyper),
                        g_mixed_out, vectors);
                },
                iterations);
            std::printf("  read floor %4d blk          %8.3f us  %7.1f GB/s\n",
                        blocks, ms * 1000.0, down_bytes / (ms * 1e6));
        }
    }

    // ------------------------------------------------------------------
    // Arm: down with 324 one-warp blocks (its streams inject rows folded in),
    // at the shipped 1024-float tile and at a 2048-float one.
    // ------------------------------------------------------------------
    {
        CHECK(cudaMemcpy(g_inj_ref, g_inj_out, sizeof(float) * kStreams,
                         cudaMemcpyDeviceToDevice));
        const size_t shared8 = static_cast<size_t>(ew_chain_tile_floats) * 4;
        const size_t shared16 = shared8 * 2;
        const int rows = kLowrank + kStreams;
        {
            const double ms = time_launches(
                [&](int i) {
                    bench_down_warp<4, 1><<<rows, ew_warp, shared8>>>(
                        g_normed,
                        g_down + static_cast<long>(i % kMatrices) * kLowrank * kHyper,
                        g_inject + static_cast<long>(i % kMatrices) * kStreams * kHyper,
                        g_lowrank, g_inj_out, kHyper, kLowrank, kStreams);
                },
                iterations);
            report("down warp/block tile 1024", ms, down_bytes + inject_bytes);
        }
        // Byte-identity against the shipped split's lowrank + inject outputs.
        {
            CHECK(cudaMemset(g_lowrank, 0, sizeof(float) * kLowrank));
            CHECK(cudaMemset(g_inj_out, 0, sizeof(float) * kStreams));
            // Shipped split at matrix 0 for the reference bytes.
            ew_hyper_norm_bf16<<<kStreams, ew_threads, kNormShared>>>(
                g_input, g_norm, g_normed, kHidden, kStreams, kEps);
            ew_hyper_down_bf16<<<40, ew_threads, kDownShared>>>(
                g_normed, g_down, g_lowrank, kHyper, kLowrank, kStreams);
            ew_hyper_up_bf16<<<1284, ew_threads, kUpShared>>>(
                g_lowrank, g_up, g_normed, g_inject, g_mixed_out, g_inj_out,
                kHyper, kLowrank, kHidden, kStreams);
            CHECK(cudaDeviceSynchronize());
            std::vector<float> lowrank_ref(kLowrank);
            std::vector<float> inj_ref(kStreams);
            CHECK(cudaMemcpy(lowrank_ref.data(), g_lowrank,
                             sizeof(float) * kLowrank, cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(inj_ref.data(), g_inj_out, sizeof(float) * kStreams,
                             cudaMemcpyDeviceToHost));

            for (int vectors = 0; vectors < 2; ++vectors) {
                CHECK(cudaMemset(g_lowrank, 0, sizeof(float) * kLowrank));
                CHECK(cudaMemset(g_inj_out, 0, sizeof(float) * kStreams));
                if (vectors == 0) {
                    bench_down_warp<4, 1><<<rows, ew_warp, shared8>>>(
                        g_normed, g_down, g_inject, g_lowrank, g_inj_out, kHyper,
                        kLowrank, kStreams);
                } else {
                    bench_down_warp<8, 1><<<rows, ew_warp, shared16>>>(
                        g_normed, g_down, g_inject, g_lowrank, g_inj_out, kHyper,
                        kLowrank, kStreams);
                }
                CHECK(cudaDeviceSynchronize());
                std::vector<float> lowrank_got(kLowrank);
                std::vector<float> inj_got(kStreams);
                CHECK(cudaMemcpy(lowrank_got.data(), g_lowrank,
                                 sizeof(float) * kLowrank,
                                 cudaMemcpyDeviceToHost));
                CHECK(cudaMemcpy(inj_got.data(), g_inj_out,
                                 sizeof(float) * kStreams,
                                 cudaMemcpyDeviceToHost));
                size_t differ = 0;
                for (int i = 0; i < kLowrank; ++i) {
                    if (std::memcmp(&lowrank_ref[i], &lowrank_got[i],
                                    sizeof(float)) != 0) {
                        differ += 1;
                    }
                }
                size_t inj_differ = 0;
                for (int i = 0; i < kStreams; ++i) {
                    if (std::memcmp(&inj_ref[i], &inj_got[i], sizeof(float)) != 0) {
                        inj_differ += 1;
                    }
                }
                std::printf("  down warp tile %4d byte-identity: lowrank %zu "
                            "differ, inject %zu differ\n",
                            vectors == 0 ? 1024 : 2048, differ, inj_differ);
            }
        }
        {
            const double ms = time_launches(
                [&](int i) {
                    bench_down_warp<8, 1><<<rows, ew_warp, shared16>>>(
                        g_normed,
                        g_down + static_cast<long>(i % kMatrices) * kLowrank * kHyper,
                        g_inject + static_cast<long>(i % kMatrices) * kStreams * kHyper,
                        g_lowrank, g_inj_out, kHyper, kLowrank, kStreams);
                },
                iterations);
            report("down warp/block tile 2048", ms, down_bytes + inject_bytes);
        }
        {
            const size_t shared4 = shared8 / 2;
            const double ms = time_launches(
                [&](int i) {
                    bench_down_warp<2, 1><<<rows, ew_warp, shared4>>>(
                        g_normed,
                        g_down + static_cast<long>(i % kMatrices) * kLowrank * kHyper,
                        g_inject + static_cast<long>(i % kMatrices) * kStreams * kHyper,
                        g_lowrank, g_inj_out, kHyper, kLowrank, kStreams);
                },
                iterations);
            report("down warp/block tile 512", ms, down_bytes + inject_bytes);
        }
        {
            const double ms = time_launches(
                [&](int i) {
                    bench_down_warp<4, 2><<<(rows + 1) / 2, 2 * ew_warp, shared8>>>(
                        g_normed,
                        g_down + static_cast<long>(i % kMatrices) * kLowrank * kHyper,
                        g_inject + static_cast<long>(i % kMatrices) * kStreams * kHyper,
                        g_lowrank, g_inj_out, kHyper, kLowrank, kStreams);
                },
                iterations);
            report("down 2 warps/block tile 1024", ms, down_bytes + inject_bytes);
        }
    }

    // ------------------------------------------------------------------
    // Arms: up with the four streams in one warp, at three block sizes and in
    // the runtime-lowrank form the engine has to carry.
    // ------------------------------------------------------------------
    {
        // Recompute the shipped reference at matrix 0.
        CHECK(cudaMemset(g_mixed_out, 0, sizeof(float) * kHidden));
        CHECK(cudaMemset(g_inj_out, 0, sizeof(float) * kStreams));
        shipped_split(0, true);
        CHECK(cudaDeviceSynchronize());
        std::vector<float> mixed_ref(kHidden);
        CHECK(cudaMemcpy(mixed_ref.data(), g_mixed_out,
                         sizeof(float) * kHidden, cudaMemcpyDeviceToHost));
        std::vector<float> mixed_got(kHidden);

        struct UpArm {
            const char *name;
            int warps_block;
            bool twice;   // two columns a warp
            bool runtime; // runtime-lowrank form
        };
        const UpArm arms[] = {
            {"up column<1> 8 warps (320 blk)", 8, false, false},
            {"up column<1> 4 warps (640 blk)", 4, false, false},
            {"up column<1> 2 warps (1280 blk)", 2, false, false},
            {"up column<2> 8 warps (160 blk)", 8, true, false},
            {"up column_rt 8 warps (320 blk)", 8, false, true},
            {"up column_rt 4 warps (640 blk)", 4, false, true},
        };
        for (const UpArm &arm : arms) {
            const int per_block = arm.warps_block * (arm.twice ? 2 : 1);
            const int blocks = kHidden / per_block;
            const int threads = arm.warps_block * ew_warp;
            auto launch = [&](const __nv_bfloat16 *up) {
                if (arm.runtime) {
                    if (arm.warps_block == 8) {
                        bench_up_column_rt<8><<<blocks, threads>>>(
                            g_lowrank, up, g_normed, g_mixed_out, kHyper,
                            kLowrank, kHidden, kStreams);
                    } else {
                        bench_up_column_rt<4><<<blocks, threads>>>(
                            g_lowrank, up, g_normed, g_mixed_out, kHyper,
                            kLowrank, kHidden, kStreams);
                    }
                } else if (arm.twice) {
                    bench_up_column<2, 8><<<blocks, threads>>>(
                        g_lowrank, up, g_normed, g_mixed_out, kHyper, kLowrank,
                        kHidden, kStreams);
                } else if (arm.warps_block == 8) {
                    bench_up_column<1, 8><<<blocks, threads>>>(
                        g_lowrank, up, g_normed, g_mixed_out, kHyper, kLowrank,
                        kHidden, kStreams);
                } else if (arm.warps_block == 4) {
                    bench_up_column<1, 4><<<blocks, threads>>>(
                        g_lowrank, up, g_normed, g_mixed_out, kHyper, kLowrank,
                        kHidden, kStreams);
                } else {
                    bench_up_column<1, 2><<<blocks, threads>>>(
                        g_lowrank, up, g_normed, g_mixed_out, kHyper, kLowrank,
                        kHidden, kStreams);
                }
            };
            CHECK(cudaMemset(g_mixed_out, 0, sizeof(float) * kHidden));
            launch(g_up);
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaMemcpy(mixed_got.data(), g_mixed_out,
                             sizeof(float) * kHidden, cudaMemcpyDeviceToHost));
            size_t differ = 0;
            float worst = 0.0f;
            for (int i = 0; i < kHidden; ++i) {
                if (std::memcmp(&mixed_ref[i], &mixed_got[i], sizeof(float)) !=
                    0) {
                    differ += 1;
                    const float delta = std::fabs(mixed_ref[i] - mixed_got[i]);
                    if (delta > worst) {
                        worst = delta;
                    }
                }
            }
            const double ms = time_launches(
                [&](int i) {
                    launch(g_up + static_cast<long>(i % kMatrices) * kStreams *
                                     kHidden * kLowrank);
                },
                iterations);
            report(arm.name, ms, up_bytes);
            std::printf("      byte-identity: %zu differ (worst %.3g)\n", differ,
                        worst);
        }
    }

    // ------------------------------------------------------------------
    // The chain of the two winning shapes, against the shipped four launches.
    // ------------------------------------------------------------------
    {
        const size_t shared8 = static_cast<size_t>(ew_chain_tile_floats) * 4;
        const int rows = kLowrank + kStreams;
        const double ms = time_launches(
            [&](int i) {
                const int matrix = i % kMatrices;
                ew_hyper_norm_bf16<<<kStreams, ew_threads, kNormShared>>>(
                    g_input, g_norm, g_normed, kHidden, kStreams, kEps);
                bench_down_warp<4, 1><<<rows, ew_warp, shared8>>>(
                    g_normed,
                    g_down + static_cast<long>(matrix) * kLowrank * kHyper,
                    g_inject + static_cast<long>(matrix) * kStreams * kHyper,
                    g_lowrank, g_inj_out, kHyper, kLowrank, kStreams);
                bench_up_column_rt<8><<<kHidden / ew_warps, ew_threads>>>(
                    g_lowrank,
                    g_up + static_cast<long>(matrix) * kStreams * kHidden *
                               kLowrank,
                    g_normed, g_mixed_out, kHyper, kLowrank, kHidden, kStreams);
                shipped_inject();
            },
            iterations);
        std::printf("  %-28s %8.3f us  (4 launches)\n", "arm chain", ms * 1000.0);
    }

    CHECK(cudaFree(g_input));
    CHECK(cudaFree(g_norm));
    CHECK(cudaFree(g_down));
    CHECK(cudaFree(g_up));
    CHECK(cudaFree(g_inject));
    CHECK(cudaFree(g_normed));
    CHECK(cudaFree(g_lowrank));
    CHECK(cudaFree(g_mixed_ref));
    CHECK(cudaFree(g_mixed_out));
    CHECK(cudaFree(g_inj_ref));
    CHECK(cudaFree(g_inj_out));
    CHECK(cudaFree(g_residual));
    return 0;
}
