// The hyper-connection mix at the real shape: is it a GEMM yet? (lane DU)
//
// The question, in one line: `ew_hyper_mix_bf16_tiled` is 27.4 % of prefill's
// device time at 1.00 TFLOP/s of a 23.7 TFLOP/s f32 FFMA peak, so what does the
// same block cost when the two mix matrices are staged in shared memory and the
// block owns sixteen tokens instead of eight?
//
// All three kernels are the repo's own, compiled from the same translation unit
// the engine embeds, at the checkpoint's shape: `hidden` 2,560, four streams,
// `hc_lowrank` 320, and chunk 4,096 tokens. The f32 forms are compared byte for
// byte before anything is timed, because a faster kernel that computes
// something else is not a result — they are the *same* arithmetic, so that is an
// equality and not a tolerance. The tensor-core form is a different arithmetic
// on purpose (two bf16 terms per f32 operand, `m16n8k16` with f32 accumulate),
// so it is compared against the tiled form with a bound and prints the
// distribution of its deviation.
//
// Build: nvcc -arch=sm_120a -D__CUDA_ARCH_SPECIFIC__ -O3 -o hyper_mix_shape
//        hyper_mix_shape.cu
// Run  : tools/gpu-lock.sh .../hyper_mix_shape [iterations]
//
// `-D__CUDA_ARCH_SPECIFIC__` is for `elementwise.cu`'s host pass: `nvcc` defines
// it only for the device pass, and the kernel file refuses to compile without
// it, so a full program needs it spelled out (the engine compiles cubins only).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../../core/src/kernels/elementwise.cu"

namespace {

constexpr int kHidden = 2560;
constexpr int kStreams = 4;
constexpr int kLowrank = 320;
constexpr int kTokens = 4096;
constexpr int kHyper = kStreams * kHidden;
constexpr float kEps = 1e-6f;

// FLOP one launch of the block performs: `mix_down` + `mix_up` + the injection,
// two multiplies and an add each (the elementwise mean and sigmoid are noise).
constexpr double kLaunchFlops =
    2.0 * (static_cast<double>(kLowrank) * kHyper * kTokens +
           static_cast<double>(kHyper) * kLowrank * kTokens +
           static_cast<double>(kStreams) * kHyper * kTokens);

// The device buffers every launch reads and writes.
float *g_input = nullptr;
__nv_bfloat16 *g_norm = nullptr;
__nv_bfloat16 *g_down = nullptr;
__nv_bfloat16 *g_up = nullptr;
__nv_bfloat16 *g_inject = nullptr;
float *g_mixed_tiled = nullptr;
float *g_mixed_gemm = nullptr;
float *g_mixed_mma = nullptr;
float *g_inject_out = nullptr;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "hyper-shape: line %d %s: %s\n", line, what,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}

#define CHECK(call) check((call), #call, __LINE__)

// A splitmix-ish fill, so the weights and the activation are both dense and
// nothing is accidentally zero.
uint32_t next(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

float uniform(uint32_t *state) {
    return (static_cast<float>(next(state) >> 8) / 16777216.0f) * 2.0f - 1.0f;
}

__nv_bfloat16 to_bf16(float value) {
    return __float2bfloat16(value);
}

double time_launches(void (*launch)(), int iterations) {
    cudaEvent_t start;
    cudaEvent_t stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    launch();
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) {
        launch();
    }
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return static_cast<double>(ms) / iterations;
}

// The engine's launch of one form: grid and shared memory for the production
// shape, which is what `elementwise.zig` computes.
void launch_tiled() {
    const size_t shared = [] {
        const int window_tile = kStreams * 2 * hc_tile_up_rows;
        const size_t floats = static_cast<size_t>(kHyper) +
                              hc_tile_tokens * kStreams +
                              hc_tile_tokens * kLowrank +
                              hc_tile_tokens * window_tile +
                              hc_tile_tokens * hc_tile_k + ew_scratch;
        return floats * sizeof(float);
    }();
    constexpr int tiled_blocks = (kTokens + hc_tile_tokens - 1) / hc_tile_tokens;
    ew_hyper_mix_bf16_tiled<<<tiled_blocks, ew_threads, shared>>>(
        g_input, g_norm, g_down, g_up, g_inject, g_mixed_tiled, g_inject_out,
        kTokens, kHidden, kStreams, kLowrank, kEps);
}

constexpr bool kGemmRuns = (kTokens % hg_tokens) == 0;

void launch_gemm() {
    if (!kGemmRuns) {
        return;
    }
    const size_t shared = [] {
        const size_t floats = static_cast<size_t>(hg_rows_per_pass) * hg_tile_k +
                              hg_tokens * hg_tile_k +
                              static_cast<size_t>(hg_tokens) * kLowrank +
                              kStreams * hg_tokens * hg_up_window +
                              hg_tokens * kStreams + ew_scratch;
        return floats * sizeof(float);
    }();
    ew_hyper_gemm_bf16<<<kTokens / hg_tokens, ew_threads, shared>>>(
        g_input, g_norm, g_down, g_up, g_inject, g_mixed_gemm, g_inject_out,
        kTokens, kHidden, kStreams, kLowrank, kEps);
}

// The tensor-core form: sixteen tokens per block, `m16n8k16` with f32
// accumulate, both f32 activations split into hi + lo. Shared bytes follow
// `elementwise.zig`'s `hyperMmaSharedBytes` term for term.
constexpr size_t kMmaShared =
    static_cast<size_t>(hm_down_rows) * hm_tile_k * sizeof(uint16_t) +
    hm_tokens * kStreams * sizeof(float) +
    ew_scratch * sizeof(float) +
    2 * hm_tokens * hm_tile_k * sizeof(uint16_t) +
    2 * hm_tokens * kLowrank * sizeof(uint16_t);

void launch_mma() {
    constexpr int mma_blocks = (kTokens + hm_tokens - 1) / hm_tokens;
    ew_hyper_mma_bf16<<<mma_blocks, ew_threads, kMmaShared>>>(
        g_input, g_norm, g_down, g_up, g_inject, g_mixed_mma, g_inject_out,
        kTokens, kHidden, kStreams, kLowrank, kEps);
}

// A diagnostic, not a result: the inner loop only, with no staging and no
// barriers, at the same instruction count as the `down` phase. If this is fast
// then the GEMM's cost is in its memory pipeline (staging, barriers, latency);
// if it is slow then the register tile or the shared reads are wrong.
__global__ void __launch_bounds__(ew_threads, 2)
probe_inner(const float *__restrict__ src, float *__restrict__ out) {
    extern __shared__ float shared[];
    float *b_tile = shared;
    float *a_tile = b_tile + hg_rows_per_pass * hg_tile_k;
    constexpr int total = hg_rows_per_pass * hg_tile_k + hg_tokens * hg_tile_k;
    for (int i = static_cast<int>(threadIdx.x); i < total; i += ew_threads) {
        shared[i] = src[i];
    }
    __syncthreads();

    const int lane = static_cast<int>(threadIdx.x) % ew_warp;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const int row_group = warp % hg_row_warps;
    const int token_group = warp / hg_row_warps;
    const int token0 = token_group * hg_tokens_per_warp;
    float sum[hg_rows_per_warp][hg_tokens_per_warp];
#pragma unroll
    for (int r = 0; r < hg_rows_per_warp; ++r) {
#pragma unroll
        for (int t = 0; t < hg_tokens_per_warp; ++t) {
            sum[r][t] = 0.0f;
        }
    }
    // The empty asm is a compiler barrier with no instruction behind it: it
    // stops the compiler hoisting the shared loads out of the k loop, which it
    // otherwise proves it may do (and then folds the whole loop away — the
    // first version of this probe measured a kernel with zero FFMAs in it).
    for (int kc = 0; kc < kHyper; kc += hg_tile_k) {
        asm volatile("" ::: "memory");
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
    float sink = 0.0f;
#pragma unroll
    for (int r = 0; r < hg_rows_per_warp; ++r) {
#pragma unroll
        for (int t = 0; t < hg_tokens_per_warp; ++t) {
            sink += sum[r][t];
        }
    }
    if (sink == 1234.5678f) {
        out[threadIdx.x] = sink;
    }
}

// The calibration every number in this file needs: the SM's own f32 FFMA rate
// with no memory traffic at all. `DO`'s roofline table quotes 23.7 TFLOP/s from
// the datasheet; this measures what the card actually issues, at the occupancy
// and clock a real kernel runs at.
__global__ void __launch_bounds__(ew_threads, 2)
probe_peak(float *__restrict__ out, int rounds) {
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc[i] = static_cast<float>(threadIdx.x) * 1e-6f + static_cast<float>(i);
    }
    const float mul = 1.000001f;
    const float add = 1e-7f;
    for (int round = 0; round < rounds; ++round) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc[i] = fmaf(acc[i], mul, add);
        }
    }
    float sink = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        sink += acc[i];
    }
    if (sink == 1234.5678f) {
        out[threadIdx.x] = sink;
    }
}

// The real kernel with one phase at a time, so the split between them is
// measured rather than inferred. Same body, same shared layout, same staging.
template <bool kDown, bool kUp, bool kScales>
__global__ void __launch_bounds__(ew_threads, 2)
probe_phase(const float *__restrict__ hyper_input,
            const __nv_bfloat16 *__restrict__ norm_weight,
            const __nv_bfloat16 *__restrict__ mix_down,
            const __nv_bfloat16 *__restrict__ mix_up,
            const __nv_bfloat16 *__restrict__ inject_weight,
            float *__restrict__ mixed, float *__restrict__ injection,
            int tokens, int hidden, int streams, int lowrank, float eps) {
    extern __shared__ float shared[];
    const int hyper = streams * hidden;
    const int base = static_cast<int>(blockIdx.x) * hg_tokens;
    const int warp = static_cast<int>(threadIdx.x) / ew_warp;
    const int row_group = warp % hg_row_warps;
    const int token_group = warp / hg_row_warps;
    float *b_tile = shared;
    float *a_tile = b_tile + hg_rows_per_pass * hg_tile_k;
    float *mixv = a_tile + hg_tokens * hg_tile_k;
    float *window = mixv + hg_tokens * lowrank;
    float *scales = window + streams * hg_tokens * hg_up_window;
    float *red = scales + hg_tokens * streams;
    if (kScales) {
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
                    scales[token * streams + stream] = 1.0f / sqrtf(mean + eps);
                }
            }
        }
        __syncthreads();
    }
    if (kDown) {
        ew_hg_down(hyper_input, norm_weight, mix_down, inject_weight, mixv,
                   injection, b_tile, a_tile, scales, base, hyper, hidden,
                   streams, lowrank, row_group, token_group);
    }
    if (kUp) {
        ew_hg_up(hyper_input, norm_weight, mix_up, mixed, mixv, scales, b_tile,
                 window, base, hyper, hidden, streams, lowrank, row_group,
                 token_group);
    }
}

const size_t kGemmShared = [] {
    const size_t floats = static_cast<size_t>(hg_rows_per_pass) * hg_tile_k +
                          hg_tokens * hg_tile_k +
                          static_cast<size_t>(hg_tokens) * kLowrank +
                          kStreams * hg_tokens * hg_up_window +
                          hg_tokens * kStreams + ew_scratch;
    return floats * sizeof(float);
}();

template <bool kDown, bool kUp, bool kScales>
void launch_phase() {
    probe_phase<kDown, kUp, kScales>
        <<<kTokens / hg_tokens, ew_threads, kGemmShared>>>(
            g_input, g_norm, g_down, g_up, g_inject, g_mixed_gemm, g_inject_out,
            kTokens, kHidden, kStreams, kLowrank, kEps);
}

void launch_peak() {
    probe_peak<<<kTokens / hg_tokens, ew_threads>>>(g_inject_out, 512);
}

void launch_probe() {
    const size_t shared =
        (static_cast<size_t>(hg_rows_per_pass) * hg_tile_k + hg_tokens * hg_tile_k) *
        sizeof(float);
    probe_inner<<<kTokens / hg_tokens, ew_threads, shared>>>(g_input, g_inject_out);
}

} // namespace

int main(int argc, char **argv) {
    const int iterations = argc > 1 ? std::atoi(argv[1]) : 20;
    const size_t input_floats = static_cast<size_t>(kTokens) * kHyper;
    const size_t weight_floats = static_cast<size_t>(kLowrank) * kHyper;

    // Host side: the activation and every weight, then one upload each.
    std::vector<float> input(input_floats);
    std::vector<__nv_bfloat16> norm(kHyper);
    std::vector<__nv_bfloat16> down(weight_floats);
    std::vector<__nv_bfloat16> up(static_cast<size_t>(kHyper) * kLowrank);
    std::vector<__nv_bfloat16> inject(static_cast<size_t>(kStreams) * kHyper);
    uint32_t state = 0x9e3779b9u;
    for (size_t i = 0; i < input_floats; ++i) {
        input[i] = uniform(&state);
    }
    for (size_t i = 0; i < norm.size(); ++i) {
        norm[i] = to_bf16(uniform(&state) * 0.1f);
    }
    // The checkpoint's mix matrices carry ~1/sqrt(k) per element, which is the
    // scale the block's gate is written at: at +-1 the dots are 1/sqrt(k) times
    // larger and every absolute deviation grows with them.
    const float hyper_scale = 1.0f / std::sqrt(static_cast<float>(kHyper));
    const float lowrank_scale = 1.0f / std::sqrt(static_cast<float>(kLowrank));
    for (size_t i = 0; i < down.size(); ++i) {
        down[i] = to_bf16(uniform(&state) * hyper_scale);
    }
    for (size_t i = 0; i < up.size(); ++i) {
        up[i] = to_bf16(uniform(&state) * lowrank_scale);
    }
    for (size_t i = 0; i < inject.size(); ++i) {
        inject[i] = to_bf16(uniform(&state) * 0.1f);
    }

    CHECK(cudaMalloc(&g_input, input_floats * sizeof(float)));
    CHECK(cudaMalloc(&g_norm, norm.size() * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&g_down, down.size() * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&g_up, up.size() * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&g_inject, inject.size() * sizeof(__nv_bfloat16)));
    const size_t mixed_count = static_cast<size_t>(kTokens) * kHidden;
    const size_t inject_count = static_cast<size_t>(kTokens) * kStreams;
    CHECK(cudaMalloc(&g_mixed_tiled, mixed_count * sizeof(float)));
    CHECK(cudaMalloc(&g_mixed_gemm, mixed_count * sizeof(float)));
    CHECK(cudaMalloc(&g_mixed_mma, mixed_count * sizeof(float)));
    CHECK(cudaMalloc(&g_inject_out, inject_count * sizeof(float)));
    CHECK(cudaMemcpy(g_input, input.data(), input_floats * sizeof(float),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_norm, norm.data(), norm.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_down, down.data(), down.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_up, up.data(), up.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_inject, inject.data(),
                     inject.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));

    // The two forms need more than the 48 KiB of static shared memory.
    const size_t tiled_shared = [] {
        const int window_tile = kStreams * 2 * hc_tile_up_rows;
        const size_t floats = static_cast<size_t>(kHyper) +
                              hc_tile_tokens * kStreams +
                              hc_tile_tokens * kLowrank +
                              hc_tile_tokens * window_tile +
                              hc_tile_tokens * hc_tile_k + ew_scratch;
        return floats * sizeof(float);
    }();
    const size_t gemm_shared = [] {
        const size_t floats = static_cast<size_t>(hg_rows_per_pass) * hg_tile_k +
                              hg_tokens * hg_tile_k +
                              static_cast<size_t>(hg_tokens) * kLowrank +
                              kStreams * hg_tokens * hg_up_window +
                              hg_tokens * kStreams + ew_scratch;
        return floats * sizeof(float);
    }();
    CHECK(cudaFuncSetAttribute(ew_hyper_mix_bf16_tiled,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(tiled_shared)));
    CHECK(cudaFuncSetAttribute(ew_hyper_gemm_bf16,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(gemm_shared)));
    CHECK(cudaFuncSetAttribute(ew_hyper_mma_bf16,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(kMmaShared)));

    // Correctness first: the two forms are the same arithmetic, so this is an
    // equality on the bytes and not a tolerance. `inject` is the same buffer
    // for both, so it is compared once — the two runs must write the same
    // values there too.
    std::vector<float> mixed_tiled(mixed_count);
    std::vector<float> mixed_gemm(mixed_count);
    std::vector<float> inject_tiled(inject_count);
    std::vector<float> inject_gemm(inject_count);
    launch_tiled();
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(mixed_tiled.data(), g_mixed_tiled,
                     mixed_count * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(inject_tiled.data(), g_inject_out,
                     inject_count * sizeof(float), cudaMemcpyDeviceToHost));
    launch_gemm();
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(mixed_gemm.data(), g_mixed_gemm, mixed_count * sizeof(float),
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(inject_gemm.data(), g_inject_out, inject_count * sizeof(float),
                     cudaMemcpyDeviceToHost));

    size_t mixed_differs = 0;
    float worst = 0.0f;
    float widest = 0.0f;
    for (size_t i = 0; i < mixed_count; ++i) {
        if (std::memcmp(&mixed_tiled[i], &mixed_gemm[i], sizeof(float)) != 0) {
            ++mixed_differs;
            const float delta = std::fabs(mixed_tiled[i] - mixed_gemm[i]);
            const float scale = std::fabs(mixed_tiled[i]) > 1e-30f
                                    ? std::fabs(mixed_tiled[i])
                                    : 1e-30f;
            if (delta / scale > worst) {
                worst = delta / scale;
                widest = delta;
            }
        }
    }
    size_t inject_differs = 0;
    for (size_t i = 0; i < inject_count; ++i) {
        if (std::memcmp(&inject_tiled[i], &inject_gemm[i], sizeof(float)) != 0) {
            ++inject_differs;
        }
    }
    // Where the zeros and the differences sit, so a wrong tile shows its shape
    // rather than its total.
    size_t zeros_per_column[kHidden] = {0};
    size_t differs_per_column[kHidden] = {0};
    size_t first_differs = mixed_count;
    for (size_t i = 0; i < mixed_count; ++i) {
        const size_t column = i % kHidden;
        if (mixed_gemm[i] == 0.0f) {
            ++zeros_per_column[column];
        }
        if (std::memcmp(&mixed_tiled[i], &mixed_gemm[i], sizeof(float)) != 0) {
            ++differs_per_column[column];
            if (first_differs == mixed_count) {
                first_differs = i;
            }
        }
    }
    if (first_differs != mixed_count) {
        std::printf("first difference: token %zu column %zu tiled %.9e gemm %.9e\n",
                    first_differs / kHidden, first_differs % kHidden,
                    mixed_tiled[first_differs], mixed_gemm[first_differs]);
    }
    for (int column = 0; column < kHidden; column += 8) {
        if (zeros_per_column[column] == 0 && differs_per_column[column] == 0) {
            continue;
        }
        std::printf("  columns %4d..%4d: %zu zeros, %zu differ\n", column,
                    column + 7, zeros_per_column[column],
                    differs_per_column[column]);
    }
    // A control: the outputs are dense, not the untouched contents of a fresh
    // `cudaMalloc`. The exact zeros are the sigmoid saturating (`1/inf`), and
    // both forms produce them in the same places — the count is printed, not
    // asserted, because it is a property of the drawn data.
    // The tiled form always runs, so it is the control: the outputs are dense,
    // not the untouched contents of a fresh allocation.
    size_t zeros = 0;
    for (size_t i = 0; i < mixed_count; ++i) {
        if (mixed_tiled[i] == 0.0f) {
            ++zeros;
        }
    }
    std::printf("mixed: %zu of %zu f32 differ (worst relative %.3e, absolute %.3e)\n",
                mixed_differs, mixed_count, worst, widest);
    std::printf("injection: %zu of %zu f32 differ; %zu of %zu mixed are zero\n",
                inject_differs, inject_count, zeros, mixed_count);

    // The tensor-core form is a *different* arithmetic on purpose: the operand
    // split reorders each output's sum, so this is a bound and not an equality.
    // It is compared against the tiled form, whose deviation from the fp32
    // oracle is zero by construction, so everything here is the split.
    std::vector<float> mixed_mma(mixed_count);
    std::vector<float> inject_mma(inject_count);
    launch_mma();
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(mixed_mma.data(), g_mixed_mma, mixed_count * sizeof(float),
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(inject_mma.data(), g_inject_out, inject_count * sizeof(float),
                     cudaMemcpyDeviceToHost));
    double mma_worst = 0.0;
    double mma_widest = 0.0;
    size_t mma_outside = 0;
    for (size_t i = 0; i < mixed_count; ++i) {
        const double reference = std::fabs(static_cast<double>(mixed_tiled[i]));
        const double delta = std::fabs(static_cast<double>(mixed_tiled[i]) -
                                       static_cast<double>(mixed_mma[i]));
        if (delta > mma_widest) {
            mma_widest = delta;
        }
        mma_worst = std::max(mma_worst, delta);
    }
    (void)mma_worst;
    // `compare` in `elementwise.zig` divides by the tensor's largest magnitude,
    // so scale by the same reference to read the number the gate sees.
    double scale = 0.0;
    for (size_t i = 0; i < mixed_count; ++i) {
        scale = std::max(scale, std::fabs(static_cast<double>(mixed_tiled[i])));
    }
    scale = std::max(scale, 1e-6);
    for (size_t i = 0; i < mixed_count; ++i) {
        const double delta = std::fabs(static_cast<double>(mixed_tiled[i]) -
                                       static_cast<double>(mixed_mma[i]));
        if (delta / scale > 1.0e-4) {
            ++mma_outside;
        }
    }
    // The injection is compared with the same bound as `mixed`, not byte for
    // byte: the tensor-core form reduces each (token, stream) norm with one warp
    // where the f32 forms use the block-wide tree, so the two agree to the
    // scale's last bits and not beyond. A structural fault is still 1e-1.
    double inject_scale = 0.0;
    for (size_t i = 0; i < inject_count; ++i) {
        inject_scale = std::max(inject_scale,
                                std::fabs(static_cast<double>(inject_tiled[i])));
    }
    inject_scale = std::max(inject_scale, 1e-6);
    size_t inject_outside = 0;
    for (size_t i = 0; i < inject_count; ++i) {
        const double delta = std::fabs(static_cast<double>(inject_tiled[i]) -
                                       static_cast<double>(inject_mma[i]));
        if (delta / inject_scale > 1.0e-4) {
            ++inject_outside;
        }
    }
    std::printf(
        "mma: worst |diff| %.3e, scaled %.3e (gate 1e-4); %zu of %zu outside, "
        "%zu of %zu injection values outside 1e-4\n",
        mma_widest, mma_widest / scale, mma_outside, mixed_count, inject_outside,
        inject_count);
    // Where the worst differences sit, so a wrong tile shows its shape.
    // How the deviation is distributed: a smooth noise tail and a handful of
    // structurally wrong elements have different shapes.
    const double thresholds[] = {1e-7, 1e-6, 1e-5, 3e-5, 1e-4, 3e-4};
    for (double threshold : thresholds) {
        size_t count = 0;
        for (size_t i = 0; i < mixed_count; ++i) {
            const double delta = std::fabs(static_cast<double>(mixed_tiled[i]) -
                                           static_cast<double>(mixed_mma[i]));
            if (delta / scale > threshold) {
                ++count;
            }
        }
        std::printf("  scaled > %.0e: %zu of %zu\n", threshold, count,
                    mixed_count);
    }
    // The five worst elements, with their values, so "a wrong number" and "a
    // cancellation-sensitive one" tell themselves apart. The run ends here, so
    // masking them as they are printed is harmless.
    std::vector<float> mma_copy(mixed_mma);
    for (int worst_index = 0; worst_index < 5; ++worst_index) {
        double largest = -1.0;
        size_t at = 0;
        for (size_t i = 0; i < mixed_count; ++i) {
            const double delta = std::fabs(static_cast<double>(mixed_tiled[i]) -
                                           static_cast<double>(mma_copy[i]));
            if (delta > largest) {
                largest = delta;
                at = i;
            }
        }
        if (largest <= 0.0) {
            break;
        }
        std::printf(
            "  worst %d: token %zu column %zu tiled %.6e mma %.6e diff %.3e\n",
            worst_index, at / kHidden, at % kHidden, mixed_tiled[at],
            mma_copy[at], largest);
        mma_copy[at] = mixed_tiled[at];
    }
    size_t by_token[64] = {0};
    size_t by_column[64] = {0};
    for (size_t token = 0; token < 64 && token < static_cast<size_t>(kTokens); ++token) {
        for (size_t column = 0; column < static_cast<size_t>(kHidden); ++column) {
            const size_t at = token * kHidden + column;
            const double delta = std::fabs(static_cast<double>(mixed_tiled[at]) -
                                           static_cast<double>(mixed_mma[at]));
            if (delta / scale > 1.0e-4) {
                ++by_token[token];
                by_column[(column * 64) / kHidden] += 1;
            }
        }
    }
    for (size_t token = 0; token < 4; ++token) {
        std::printf("  token %zu: %zu outside of %d\n", token, by_token[token],
                    kHidden);
    }

    const double tiled_ms = time_launches(launch_tiled, iterations);
    const double gemm_ms = time_launches(launch_gemm, iterations);
    int tiled_blocks = 0;
    int gemm_blocks = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &tiled_blocks, ew_hyper_mix_bf16_tiled, ew_threads,
        static_cast<int>(tiled_shared)));
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &gemm_blocks, ew_hyper_gemm_bf16, ew_threads,
        static_cast<int>(gemm_shared)));
    std::printf("blocks per SM: tiled %d, gemm %d (of %d warps)\n", tiled_blocks,
                gemm_blocks, (tiled_blocks + gemm_blocks) * ew_warps);
    const double tiled_tflops = kLaunchFlops / (tiled_ms * 1e9);
    const double gemm_tflops = kLaunchFlops / (gemm_ms * 1e9);
    std::printf(
        "tiled  %8.3f ms  %6.2f TFLOP/s   grid %d x %d threads, %zu B shared\n",
        tiled_ms, tiled_tflops,
        (kTokens + hc_tile_tokens - 1) / hc_tile_tokens, ew_threads,
        tiled_shared);
    std::printf(
        "gemm   %8.3f ms  %6.2f TFLOP/s   grid %d x %d threads, %zu B shared\n",
        gemm_ms, gemm_tflops, kTokens / hg_tokens, ew_threads, gemm_shared);
    std::printf("ratio  %8.2fx%s\n", tiled_ms / gemm_ms,
                kGemmRuns ? "" : " (gemm skipped: token count is not a whole tile)");
    const double mma_ms = time_launches(launch_mma, iterations);
    int mma_blocks = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &mma_blocks, ew_hyper_mma_bf16, ew_threads,
        static_cast<int>(kMmaShared)));
    std::printf(
        "mma    %8.3f ms  %6.2f TFLOP/s   grid %d x %d threads, %zu B shared, "
        "%d blocks/SM\n",
        mma_ms, kLaunchFlops / (mma_ms * 1e9), (kTokens + hm_tokens - 1) / hm_tokens,
        ew_threads, kMmaShared, mma_blocks);
    std::printf("ratio (tiled/mma) %8.2fx   (gemm/mma) %8.2fx\n",
                tiled_ms / mma_ms, gemm_ms / mma_ms);
    const double probe_ms = time_launches(launch_probe, iterations);
    // The probe runs one `down` pass over the whole activation, for one launch
    // of the block, so its rate is directly comparable to the down half.
    const double probe_flops = 2.0 * hg_rows_per_pass * kHyper * kTokens;
    std::printf("probe  %8.3f ms  %6.2f TFLOP/s   inner loop only\n", probe_ms,
                probe_flops / (probe_ms * 1e9));
    const double peak_ms = time_launches(launch_peak, iterations);
    const double peak_flops =
        2.0 * 16.0 * 512.0 * ew_threads * (kTokens / hg_tokens);
    std::printf("peak   %8.3f ms  %6.2f TFLOP/s   f32 FFMA, no memory\n", peak_ms,
                peak_flops / (peak_ms * 1e9));
    const double phase_flops = 2.0 * kHyper * kLowrank * kTokens;
    const double scales_ms = time_launches(launch_phase<false, false, true>, iterations);
    const double down_ms = time_launches(launch_phase<true, false, true>, iterations);
    const double up_ms = time_launches(launch_phase<false, true, true>, iterations);
    const double both_ms = time_launches(launch_phase<true, true, true>, iterations);
    std::printf("scales %8.3f ms\n", scales_ms);
    std::printf("down   %8.3f ms (+scales %8.3f ms)  %6.2f TFLOP/s\n", down_ms,
                down_ms - scales_ms, phase_flops / ((down_ms - scales_ms) * 1e9));
    std::printf("up     %8.3f ms (+scales %8.3f ms)  %6.2f TFLOP/s\n", up_ms,
                up_ms - scales_ms, phase_flops / ((up_ms - scales_ms) * 1e9));
    std::printf("both   %8.3f ms  (real kernel %8.3f ms)\n", both_ms, gemm_ms);
    std::printf(
        "chunk: %d launches of each form -> tiled %.0f ms, gemm %.0f ms "
        "(97 launches per prefill chunk)\n",
        97, tiled_ms * 97.0, gemm_ms * 97.0);
    const bool forms_identical = mixed_differs == 0 && inject_differs == 0;
    const bool mma_sane = mma_outside == 0;
    return (forms_identical && mma_sane) ? 0 : 1;
}
