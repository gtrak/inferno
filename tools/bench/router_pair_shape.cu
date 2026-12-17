// The decode router pair - `moe_dense_f32_gemm_row_staged` then
// `moe_router_topk` - at the production shape, and the fused form of it.
//
// The 1-token decode audit on rank 0 (14 layers) measures the pair at
// **12.7 us + 7.7 us = 20.4 us a layer**: the logits GEMV is 2.62 MB of bf16
// weights (512 x 2,560) at 204 GB/s against a 474.3 GB/s read ceiling (5.5 us),
// and the top-k is 512 logits for 7.7 us against a ~3.5 us launch floor.
// Timed as bare back-to-back launches the same pair is 15.8 us, of which the
// GEMV is 9.2 and the top-k 6.5 - the audit's event pair adds ~2.3 us a launch.
//
// Every arm here is bit-identical to the shipped pair by construction (same
// `acc += a[k] * w` chain in ascending k, same reference-ordered probability
// sum, same "greater value, or equal value and lower expert" selection) and the
// bench enforces that: it compares the raw words of the logits, the indices and
// the weights against the shipped pair's own output.
//
// The regime is the engine's: 48 rotated weight copies (126 MB) so each launch
// reads a copy no launch has touched for 48 iterations - the layer's own
// ~118 MB of other reads evicts the router from L2.
//
//   nvcc -gencode arch=compute_120a,code=sm_120a -O3 -o /tmp/router_pair_shape \
//        tools/bench/router_pair_shape.cu
//   tools/gpu-lock.sh /tmp/router_pair_shape [iterations]

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../../core/src/kernels/moe.cu"

namespace {

constexpr int kHidden = 2560;
constexpr int kExperts = 512;
constexpr int kTop = 10;
constexpr int kCopies = 48;

#define CHECK(condition)                                                        \
    do {                                                                        \
        const cudaError_t status = (condition);                                  \
        if (status != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(status), \
                         __FILE__, __LINE__);                                    \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

// --- the staged logits GEMV, with `Lead` chunks issued ahead -----------------
//
// The shipped body keeps **one** chunk in flight whatever its stage count, so
// its copy drains while the accumulate chain runs and the two barely overlap:
// measured copy-only 6.98 us, chain-only 4.31 us, both together 9.15 us. This
// form issues `Stages - 1` chunks ahead, which is what the pipeline needs to
// stay fed while the accumulate warp walks its chain.
template <int Columns, int Threads, int Chunk, int Stages, bool Coalesced,
          bool Copy, bool Chain>
__device__ __forceinline__ float staged_body(const float *__restrict__ a,
                                             const __nv_bfloat16 *__restrict__ b,
                                             int n_cols, int k_cols,
                                             __nv_bfloat16 tile[Stages][Columns][Chunk + 8],
                                             float activation[Stages][Chunk + 4]) {
    static_assert(Columns * (Chunk / 8) % Threads == 0, "whole copies a thread");
    static_assert(((Chunk + 8) * 2) % 16 == 0, "16-byte aligned shared rows");
    constexpr int octets_per_thread = Columns * (Chunk / 8) / Threads;
    const int tid = static_cast<int>(threadIdx.x);
    const int first_column = static_cast<int>(blockIdx.x) * Columns;
    const int chunks = (k_cols + Chunk - 1) / Chunk;

    auto issue = [&](int chunk) {
        const int stage = chunk % Stages;
        const int first_k = chunk * Chunk;
        for (int index = 0; index < octets_per_thread; ++index) {
            const int linear = Coalesced ? index * Threads + tid
                                         : tid * octets_per_thread + index;
            const int column_in_block = linear / (Chunk / 8);
            const int octet = linear % (Chunk / 8);
            const int column = first_column + column_in_block;
            const int k = first_k + octet * 8;
            cp_async16_pred(&tile[stage][column_in_block][octet * 8],
                            b + static_cast<int64_t>(column) * k_cols + k,
                            column < n_cols && k < k_cols);
        }
        for (int index = tid; index < Chunk; index += Threads) {
            const int k = first_k + index;
            if (k < k_cols) {
                cp_async4(&activation[stage][index], a + k);
            }
        }
        cp_async_commit();
    };

    float acc = 0.0f;
    constexpr int lead = Stages - 1;
    if (Copy) {
        for (int ahead = 0; ahead < lead && ahead < chunks; ++ahead) {
            issue(ahead);
        }
    }
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int next = chunk + lead;
        if (Copy && next < chunks) {
            issue(next);
        }
        if (Copy) {
            const int pending = next < chunks ? lead : chunks - 1 - chunk;
            switch (pending) {
                case 0: cp_async_wait<0>(); break;
                case 1: cp_async_wait<1>(); break;
                case 2: cp_async_wait<2>(); break;
                default: cp_async_wait<3>(); break;
            }
        }
        __syncthreads();
        if (Chain && tid < Columns && first_column + tid < n_cols) {
            const int stage = chunk % Stages;
            const __nv_bfloat16 *source = tile[stage][tid];
            const float *values = activation[stage];
            const int remaining = k_cols - chunk * Chunk;
            const int last = remaining < Chunk ? remaining : Chunk;
            int j = 0;
            #pragma unroll 8
            for (; j + 8 <= last; j += 8) {
                const uint4 packed = *reinterpret_cast<const uint4 *>(source + j);
                acc = dense_row_accumulate(acc, packed, values + j);
            }
            for (; j < last; ++j) {
                acc += values[j] * bf16_to_f32(source[j]);
            }
        }
        __syncthreads();
    }
    return acc;
}

template <int Columns, int Threads, int Chunk, int Stages, bool Coalesced,
          bool Copy, bool Chain>
__global__ void __launch_bounds__(Threads)
row_diag(const float *__restrict__ a, const __nv_bfloat16 *__restrict__ b,
         float *__restrict__ c, int n_cols, int k_cols) {
    __shared__ __nv_bfloat16 tile[Stages][Columns][Chunk + 8];
    __shared__ float activation[Stages][Chunk + 4];
    const float acc = staged_body<Columns, Threads, Chunk, Stages, Coalesced,
                                  Copy, Chain>(a, b, n_cols, k_cols, tile,
                                               activation);
    const int column = static_cast<int>(blockIdx.x) * Columns +
                       static_cast<int>(threadIdx.x);
    if (threadIdx.x < Columns && column < n_cols) {
        c[column] = acc;
    }
}

template <int Columns, int Threads, int Chunk, int Stages, bool Coalesced>
__global__ void __launch_bounds__(Threads)
row_staged(const float *__restrict__ a, const __nv_bfloat16 *__restrict__ b,
           float *__restrict__ c, int n_cols, int k_cols) {
    __shared__ __nv_bfloat16 tile[Stages][Columns][Chunk + 8];
    __shared__ float activation[Stages][Chunk + 4];
    const float acc = staged_body<Columns, Threads, Chunk, Stages, Coalesced,
                                  true, true>(a, b, n_cols, k_cols, tile,
                                              activation);
    const int column = static_cast<int>(blockIdx.x) * Columns +
                       static_cast<int>(threadIdx.x);
    if (threadIdx.x < Columns && column < n_cols) {
        c[column] = acc;
    }
}

// --- one-warp top-k ---------------------------------------------------------
//
// One warp owns the whole row of `n_experts` logits: 16 candidates a lane in
// registers (`e = lane + 32 * j`), so the 10 selection rounds need no shared
// hand-off and no `__syncthreads` - a warp shuffle is the whole reduction.
// The two order-fixed sections stay as they are: the probability sum is lane
// 0's sequential index-order accumulation over shared `probs`, and the
// selection compares `probs[e] * inverse` with the shipped tie rule.
//
// `Cached` keeps each lane's own best between rounds so a round is five
// shuffles plus one lane's rescan instead of a 512-element rescan on all 32.
template <bool CacheGlobal, bool Cached>
__device__ __forceinline__ void router_topk_warp_body(
    const float *__restrict__ row, uint32_t *__restrict__ indices,
    float *__restrict__ weights, int n_experts, int top_k, int lane) {
    constexpr int per_lane = experts_static_max / warp_size;
    constexpr int top_k_register_max = 16;
    __shared__ float probs[experts_static_max];
    if (n_experts > experts_static_max || top_k > top_k_register_max ||
        top_k > n_experts) {
        return;
    }

    float values[per_lane];
    float local_max = -INFINITY;
    #pragma unroll
    for (int j = 0; j < per_lane; ++j) {
        const int e = lane + warp_size * j;
        if (e < n_experts) {
            values[j] = CacheGlobal ? __ldcg(row + e) : row[e];
            local_max = fmaxf(local_max, values[j]);
        } else {
            values[j] = -INFINITY;
        }
    }
    float largest = local_max;
    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
    }
    #pragma unroll
    for (int j = 0; j < per_lane; ++j) {
        const int e = lane + warp_size * j;
        if (e < n_experts) {
            values[j] = expf(values[j] - largest);
            probs[e] = values[j];
        }
    }
    __syncwarp();
    // The reference's summation order over the probability vector, unchanged.
    if (lane == 0) {
        float value = 0.f;
        for (int e = 0; e < n_experts; ++e) {
            value += probs[e];
        }
        probs[0] = value;  // total, broadcast below
    }
    __syncwarp();
    const float inverse = 1.f / __shfl_sync(0xffffffffu, probs[0], 0);
    #pragma unroll
    for (int j = 0; j < per_lane; ++j) {
        values[j] *= inverse;
    }

    unsigned int taken = 0u;
    // `probs` is dead once the sum is taken, so the selected values reuse it.
    float *selected = probs;
    if (Cached) {
        // Rank key: the positive probability's own bits over `0xFFFF - expert`,
        // so a single unsigned max over 64-bit keys *is* the reference's
        // "greater value, or equal value and lower expert".
        unsigned long long keys[per_lane];
        #pragma unroll
        for (int j = 0; j < per_lane; ++j) {
            const int e = lane + warp_size * j;
            keys[j] = e < n_experts
                          ? (static_cast<unsigned long long>(
                                 __float_as_uint(values[j]))
                             << 32) |
                                static_cast<unsigned int>(0xFFFFu - e)
                          : 0ull;
        }
        for (int slot = 0; slot < top_k; ++slot) {
            unsigned long long best = 0ull;
            #pragma unroll
            for (int j = 0; j < per_lane; ++j) {
                best = keys[j] > best ? keys[j] : best;
            }
            for (int offset = warp_size / 2; offset > 0; offset /= 2) {
                const unsigned long long other =
                    __shfl_xor_sync(0xffffffffu, best, offset);
                best = other > best ? other : best;
            }
            const int best_e = static_cast<int>(0xFFFFu - (best & 0xFFFFu));
            if (lane == 0) {
                selected[slot] =
                    __uint_as_float(static_cast<unsigned int>(best >> 32));
                indices[slot] = static_cast<uint32_t>(best_e);
            }
            if ((best_e % warp_size) == lane) {
                keys[best_e / warp_size] = 0ull;
            }
            __syncwarp();
        }
    }
    if (!Cached) {
        for (int slot = 0; slot < top_k; ++slot) {
            float best_value = -INFINITY;
            int best = 0;
            #pragma unroll
            for (int j = 0; j < per_lane; ++j) {
                const int e = lane + warp_size * j;
                if (e < n_experts && !(taken & (1u << j)) &&
                    values[j] > best_value) {
                    best_value = values[j];
                    best = e;
                }
            }
            for (int offset = warp_size / 2; offset > 0; offset /= 2) {
                const float other_value =
                    __shfl_xor_sync(0xffffffffu, best_value, offset);
                const int other_best =
                    __shfl_xor_sync(0xffffffffu, best, offset);
                if (other_value > best_value ||
                    (other_value == best_value && other_best < best)) {
                    best_value = other_value;
                    best = other_best;
                }
            }
            if (best >= 0 && (best % warp_size) == lane) {
                taken |= 1u << (best / warp_size);
            }
            __syncwarp();
            if (lane == 0) {
                selected[slot] = best_value;
                indices[slot] = static_cast<uint32_t>(best);
            }
        }
    }
    __syncwarp();
    if (lane == 0) {
        float norm = 0.f;
        for (int slot = 0; slot < top_k; ++slot) {
            norm += selected[slot];
        }
        const float scale = 1.f / norm;
        for (int slot = 0; slot < top_k; ++slot) {
            weights[slot] = selected[slot] * scale;
        }
    }
}

template <bool Cached>
__global__ void __launch_bounds__(warp_size)
router_topk_warp(const float *__restrict__ logits, uint32_t *__restrict__ indices,
                 float *__restrict__ weights, int logit_stride, int n_experts,
                 int top_k) {
    const int token = static_cast<int>(blockIdx.x);
    router_topk_warp_body<false, Cached>(
        logits + static_cast<int64_t>(token) * logit_stride,
        indices + static_cast<int64_t>(token) * top_k,
        weights + static_cast<int64_t>(token) * top_k, n_experts, top_k,
        static_cast<int>(threadIdx.x));
}

// --- the fused launch -------------------------------------------------------
//
// One kernel for the pair: the staged GEMV writes its columns, every block
// counts itself into `arrived` after a `__threadfence()`, and the last block
// resets the counter and runs the one-warp top-k over the 2 KB of logits -
// which are L2-resident, having just been written by this same grid.
template <int Columns, int Threads, int Chunk, int Stages, bool Coalesced>
__global__ void __launch_bounds__(Threads)
row_staged_topk(const float *__restrict__ a, const __nv_bfloat16 *__restrict__ b,
                float *__restrict__ c, uint32_t *__restrict__ indices,
                float *__restrict__ weights, unsigned int *__restrict__ arrived,
                int n_cols, int k_cols, int top_k) {
    __shared__ __nv_bfloat16 tile[Stages][Columns][Chunk + 8];
    __shared__ float activation[Stages][Chunk + 4];
    const float acc = staged_body<Columns, Threads, Chunk, Stages, Coalesced,
                                  true, true>(a, b, n_cols, k_cols, tile,
                                              activation);
    const int tid = static_cast<int>(threadIdx.x);
    const int column = static_cast<int>(blockIdx.x) * Columns + tid;
    if (tid < Columns && column < n_cols) {
        c[column] = acc;
    }
    __threadfence();
    __syncthreads();
    __shared__ int last_block;
    if (tid == 0) {
        const unsigned int done = atomicAdd(arrived, 1u);
        last_block = done == gridDim.x - 1 ? 1 : 0;
        if (last_block != 0) {
            *arrived = 0u;
        }
    }
    __syncthreads();
    if (last_block == 0 || tid >= warp_size) {
        return;
    }
    // The other blocks' columns were written before their fence; `CacheGlobal`
    // reads them from L2 rather than this block's L1.
    router_topk_warp_body<true, true>(c, indices, weights, n_cols, top_k, tid);
}

struct Outputs {
    std::vector<uint32_t> logits;
    std::vector<uint32_t> indices;
    std::vector<uint32_t> weights;
    bool operator==(const Outputs &other) const {
        return logits == other.logits && indices == other.indices &&
               weights == other.weights;
    }
};

}  // namespace

int main(int argc, char **argv) {
    const int iterations = argc > 1 ? std::atoi(argv[1]) : 100;

    const size_t weight_elems = static_cast<size_t>(kExperts) * kHidden;
    std::vector<float> x(kHidden);
    for (int i = 0; i < kHidden; ++i) {
        x[i] = std::sin(static_cast<float>(i) * 0.013f);
    }
    std::vector<__nv_bfloat16> weight(weight_elems * kCopies);
    for (size_t i = 0; i < weight.size(); ++i) {
        weight[i] = __float2bfloat16(
            std::cos(static_cast<float>(i % 4096) * 0.0071f) * 0.02f);
    }

    float *device_x = nullptr;
    __nv_bfloat16 *device_b = nullptr;
    float *device_c = nullptr;
    uint32_t *device_indices = nullptr;
    float *device_weights = nullptr;
    unsigned int *device_arrived = nullptr;
    CHECK(cudaMalloc(&device_x, sizeof(float) * kHidden));
    CHECK(cudaMalloc(&device_b, sizeof(__nv_bfloat16) * weight.size()));
    CHECK(cudaMalloc(&device_c, sizeof(float) * kExperts));
    CHECK(cudaMalloc(&device_indices, sizeof(uint32_t) * kTop));
    CHECK(cudaMalloc(&device_weights, sizeof(float) * kTop));
    CHECK(cudaMalloc(&device_arrived, sizeof(unsigned int)));
    CHECK(cudaMemcpy(device_x, x.data(), sizeof(float) * kHidden,
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(device_b, weight.data(),
                     sizeof(__nv_bfloat16) * weight.size(),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemset(device_arrived, 0, sizeof(unsigned int)));

    const double bytes = static_cast<double>(kExperts) * kHidden * 2.0;
    auto weight_at = [&](int i) {
        return device_b + static_cast<size_t>(i % kCopies) * weight_elems;
    };

    auto run_ship_pair = [&](int rotation) {
        moe_dense_f32_gemm_row_staged<<<(kExperts + 7) / 8, staged_threads>>>(
            device_x, weight_at(rotation), 1.0f, device_c, kExperts, kHidden);
        moe_router_topk<<<1, router_threads_max>>>(device_c, device_indices,
                                                   device_weights, kExperts,
                                                   kExperts, kTop);
    };
    for (int warm = 0; warm < 3; ++warm) {
        run_ship_pair(warm);
    }
    CHECK(cudaDeviceSynchronize());
    Outputs control;
    control.logits.resize(kExperts);
    control.indices.resize(kTop);
    control.weights.resize(kTop);
    CHECK(cudaMemcpy(control.logits.data(), device_c, sizeof(float) * kExperts,
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(control.indices.data(), device_indices,
                     sizeof(uint32_t) * kTop, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(control.weights.data(), device_weights, sizeof(float) * kTop,
                     cudaMemcpyDeviceToHost));

    cudaEvent_t start{}, stop{};
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    auto time_launches = [&](auto &&launch) {
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaEventRecord(start));
        for (int i = 0; i < iterations; ++i) {
            launch(i);
        }
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms = 0.f;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        return ms * 1000.f / static_cast<float>(iterations);
    };

    const float pair_us = time_launches(run_ship_pair);

    auto check = [&](const char *name, float us) {
        Outputs got;
        got.logits.resize(kExperts);
        got.indices.resize(kTop);
        got.weights.resize(kTop);
        CHECK(cudaMemcpy(got.logits.data(), device_c, sizeof(float) * kExperts,
                         cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(got.indices.data(), device_indices,
                         sizeof(uint32_t) * kTop, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(got.weights.data(), device_weights,
                         sizeof(float) * kTop, cudaMemcpyDeviceToHost));
        const bool same = got == control;
        std::printf("  %-34s %8.2f us %8.1f GB/s  %s\n", name, us,
                    bytes / (us * 1e-6) / 1e9,
                    same ? "bit-identical" : "MISMATCH");
        if (!same) {
            for (int i = 0; i < kExperts; ++i) {
                if (got.logits[i] != control.logits[i]) {
                    std::printf("    first logit diff at %d: %08x vs %08x\n", i,
                                got.logits[i], control.logits[i]);
                    break;
                }
            }
            for (int i = 0; i < kTop; ++i) {
                if (got.indices[i] != control.indices[i]) {
                    std::printf("    index %d: %u vs %u\n", i, got.indices[i],
                                control.indices[i]);
                }
                if (got.weights[i] != control.weights[i]) {
                    std::printf("    weight %d: %08x vs %08x\n", i,
                                got.weights[i], control.weights[i]);
                }
            }
        }
        return same;
    };

    std::printf("decode router pair: 512 x 2,560 bf16 = %.2f MB, %d iterations "
                "(cold rotation)\n",
                bytes / 1e6, iterations);
    std::printf("  %-34s %8.2f us\n", "CONTROL pair (gemm + topk)", pair_us);

    bool all_same = true;
    {
        const float us = time_launches([&](int i) {
            moe_dense_f32_gemm_row_staged<<<(kExperts + 7) / 8, staged_threads>>>(
                device_x, weight_at(i), 1.0f, device_c, kExperts, kHidden);
        });
        all_same &= check("gemm ship  8/128/512/2 mapped", us);
    }
    {
        const float us = time_launches([&](int i) {
            moe_router_topk<<<1, router_threads_max>>>(device_c, device_indices,
                                                       device_weights, kExperts,
                                                       kExperts, kTop);
        });
        all_same &= check("topk ship 128 threads", us);
    }
    {
        const float us = time_launches([&](int i) {
            router_topk_warp<false><<<1, warp_size>>>(device_c, device_indices,
                                                      device_weights, kExperts,
                                                      kExperts, kTop);
        });
        all_same &= check("topk warp 32 threads", us);
    }
    {
        const float us = time_launches([&](int i) {
            router_topk_warp<true><<<1, warp_size>>>(device_c, device_indices,
                                                     device_weights, kExperts,
                                                     kExperts, kTop);
        });
        all_same &= check("topk warp 32 cached-best", us);
    }

#define STAGED_ARM(label, C, T, K, S, COAL)                                    \
    {                                                                          \
        const float us = time_launches([&](int i) {                            \
            row_staged<C, T, K, S, COAL>                                       \
                <<<(kExperts + (C) - 1) / (C), T>>>(device_x, weight_at(i),    \
                                                    device_c, kExperts,        \
                                                    kHidden);                  \
        });                                                                    \
        all_same &= check(label " gemm", us);                                  \
    }
#define STAGED_PAIR_ARM(label, C, T, K, S, COAL)                               \
    {                                                                          \
        const float us = time_launches([&](int i) {                            \
            row_staged_topk<C, T, K, S, COAL>                                  \
                <<<(kExperts + (C) - 1) / (C), T>>>(                           \
                    device_x, weight_at(i), device_c, device_indices,          \
                    device_weights, device_arrived, kExperts, kHidden, kTop);  \
        });                                                                    \
        all_same &= check(label " fused", us);                                 \
    }

    STAGED_ARM("staged 8/128/512/2 mapped", 8, 128, 512, 2, false);
    STAGED_ARM("staged 8/128/512/2 coal", 8, 128, 512, 2, true);
    STAGED_ARM("staged 8/128/512/3 mapped", 8, 128, 512, 3, false);
    STAGED_ARM("staged 8/128/512/3 coal", 8, 128, 512, 3, true);
    STAGED_ARM("staged 8/128/512/4 coal", 8, 128, 512, 4, true);
    STAGED_ARM("staged 8/128/256/4 coal", 8, 128, 256, 4, true);
    STAGED_ARM("staged 8/128/256/3 coal", 8, 128, 256, 3, true);
    STAGED_ARM("staged 16/128/512/3 coal", 16, 128, 512, 3, true);
    STAGED_ARM("staged 8/256/512/3 coal", 8, 256, 512, 3, true);
    STAGED_ARM("staged 16/256/512/3 coal", 16, 256, 512, 3, true);
    STAGED_ARM("staged 4/128/512/3 coal", 4, 128, 512, 3, true);
    // Diagnostics: the copy path alone, pipelined, at the shipped geometry.
    {
        const float us = time_launches([&](int i) {
            row_staged<8, 128, 512, 3, true><<<kExperts / 8, 128>>>(
                device_x, weight_at(i), device_c, kExperts, kHidden);
        });
        std::printf("  %-34s %8.2f us %8.1f GB/s\n", "check 8/128/512/3 coal",
                    us, bytes / (us * 1e-6) / 1e9);
    }
    // Diagnostics: the copy path alone, pipelined (lead 2), same geometry.
    {
        const float us = time_launches([&](int i) {
            row_diag<8, 128, 512, 3, true, true, false><<<kExperts / 8, 128>>>(
                device_x, weight_at(i), device_c, kExperts, kHidden);
        });
        std::printf("  %-34s %8.2f us %8.1f GB/s (copy only, lead 2)\n",
                    "diag 8/128/512/3 coal", us, bytes / (us * 1e-6) / 1e9);
    }
    {
        const float us = time_launches([&](int i) {
            row_diag<8, 128, 512, 3, true, false, true><<<kExperts / 8, 128>>>(
                device_x, weight_at(i), device_c, kExperts, kHidden);
        });
        std::printf("  %-34s %8.2f us (chain only)\n",
                    "diag 8/128/512/3 coal", us);
    }
    STAGED_PAIR_ARM("fused 8/128/512/3 coal", 8, 128, 512, 3, true);
    STAGED_PAIR_ARM("fused 16/128/512/3 coal", 16, 128, 512, 3, true);
    STAGED_PAIR_ARM("fused 8/128/256/4 coal", 8, 128, 256, 4, true);
    {
        const float us = time_launches([&](int i) {
            moe_dense_f32_gemm_row_staged<<<(kExperts + 7) / 8, staged_threads>>>(
                device_x, weight_at(i), 1.0f, device_c, kExperts, kHidden);
            router_topk_warp<true><<<1, warp_size>>>(device_c, device_indices,
                                                     device_weights, kExperts,
                                                     kExperts, kTop);
        });
        all_same &= check("ship gemm + warp cached topk", us);
    }

    if (!all_same) {
        std::printf("FAILED: an arm is not bit-identical to the shipped pair\n");
        return 1;
    }
    std::printf("all arms bit-identical to the shipped pair\n");
    return 0;
}
