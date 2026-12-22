// The decode-row attention over the QSA-selected key list, at the production
// shape: 24 query heads, 2 KV heads, head_dim 256, one query row, a gathered
// working set of `--count` keys (2,049 at a 4,000-token history) and the
// indexer's selection as `gather_index`.
//
// Why it exists: the engine's decode step runs `attn_prefill` at `rows == 1`
// (grid (heads / prefill_warps, 1), block 4 warps) — the warp-scalar streaming
// softmax — and the kernel audit at `past` 4,000 reads **1.89 ms a launch**,
// 3 launches a rank, 5.67 ms/token a rank where the whole past-16 step is
// 6.27 ms. This bench times that launch and the candidate single-row bodies
// against it on identical buffers, and compares their output bytes so an arm
// that is faster but not bit-identical is visible as a difference rather than
// assumed equivalent.
//
// Build:
//   /usr/local/cuda/bin/nvcc -gencode arch=compute_120a,code=sm_120a -O3 \
//       -Xptxas -v -o attention_decode_row attention_decode_row.cu
// Run:
//   tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0 attention_decode_row \
//       [iterations] [--count N] [--position N]

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../../core/src/kernels/attention.cu"

#define CHECK(call) check((call), #call, __LINE__)

static void check(cudaError_t status, const char* what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "attention_decode_row: %s failed at line %d: %s\n",
                     what, line, cudaGetErrorString(status));
        std::exit(2);
    }
}

static const int kHeads = 24;
static const int kKvHeads = 2;
static const int kHeadDim = 256;
static const int kKvDim = kKvHeads * kHeadDim;

static __nv_bfloat16 host_bf16(uint32_t* seed) {
    *seed = *seed * 1664525u + 1013904223u;
    const float value = (static_cast<float>((*seed >> 8) & 0xffff) / 32768.0f) - 1.0f;
    return __float2bfloat16(value * 0.5f);
}

static uint64_t fnv1a64(const void* data, size_t bytes) {
    const unsigned char* bytes_in = static_cast<const unsigned char*>(data);
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t index = 0; index < bytes; ++index) {
        hash ^= bytes_in[index];
        hash *= 0x100000001b3ull;
    }
    return hash;
}

/// The shipped warp-scalar streaming softmax for one head, with the V load
/// hoisted above the score arithmetic and the next slot's index, K and V loads
/// issued before the current slot's softmax update. The arithmetic order is the
/// shipped one — same `warp_sum` tree, same online max/rescale sequence, same
/// accumulations in the same slot order — so the output bytes must match.
///
/// `kFixed` specialises the production geometry (head_dim 256, four passes) and
/// drops the runtime pass and dim guards; `kTwoSlot` computes two slots' scores
/// before applying their two updates in order, which doubles the loads in flight
/// without touching the order the softmax folds them in.
template <bool kFp16, bool kFixed, bool kTwoSlot>
__device__ __forceinline__ void attend_head_pipelined(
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
    int* violations) {
    const int passes_used = kFixed ? 4 : passes;
    float2 query_registers[lane_passes_max];
    float2 accumulator[lane_passes_max];
#pragma unroll
    for (int pass = 0; pass < lane_passes_max; ++pass) {
        query_registers[pass] = make_float2(0.0f, 0.0f);
        accumulator[pass] = make_float2(0.0f, 0.0f);
    }
#pragma unroll
    for (int pass = 0; pass < lane_passes_max; ++pass) {
        if (pass < passes_used) {
            const int dim = lane_dim(pass, lane);
            if (kFixed || dim + 1 < head_dim) {
                query_registers[pass] = load_bf16_pair(query, dim);
            }
        }
    }

    const int row_stride = kv_heads * head_dim;
    const int head_offset = kv_head * head_dim;
    float running_max = negative_infinity;
    float running_sum = 0.0f;

    // Stage A of a slot: its index, its K row and its dot product. Independent
    // of the online softmax, so it can run ahead of the previous slot's update.
    // Returns -inf for a slot the query may not see, exactly as the shipped
    // `continue`s skip it.
    auto score_slot = [&](int slot) -> float {
        const int key_index = gather_index[slot];
        if (key_index < 0 || key_index > position) {
            if (key_index > position && key_index > horizon && violations != nullptr &&
                lane == 0) {
                atomicAdd(violations, 1);
            }
            return negative_infinity;
        }
        const long long row = static_cast<long long>(slot) * row_stride + head_offset;
        float partial = 0.0f;
#pragma unroll
        for (int pass = 0; pass < lane_passes_max; ++pass) {
            if (pass < passes_used) {
                const int dim = lane_dim(pass, lane);
                if (kFixed || dim + 1 < head_dim) {
                    const float2 key = load_kv_pair<kFp16>(gathered_k + row, dim);
                    partial += query_registers[pass].x * key.x +
                        query_registers[pass].y * key.y;
                }
            }
        }
        return warp_sum(partial) * scale;
    };

    // The online softmax update of one scored slot, in the shipped order.
    auto fold_slot = [&](int slot, float score) -> void {
        if (score == negative_infinity) {
            return;
        }
        const long long row = static_cast<long long>(slot) * row_stride + head_offset;
        float value[lane_passes_max][2];
#pragma unroll
        for (int pass = 0; pass < lane_passes_max; ++pass) {
            value[pass][0] = 0.0f;
            value[pass][1] = 0.0f;
        }
#pragma unroll
        for (int pass = 0; pass < lane_passes_max; ++pass) {
            if (pass < passes_used) {
                const int dim = lane_dim(pass, lane);
                if (kFixed || dim + 1 < head_dim) {
                    const float2 element = load_kv_pair<kFp16>(gathered_v + row, dim);
                    value[pass][0] = element.x;
                    value[pass][1] = element.y;
                }
            }
        }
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
            if (pass < passes_used) {
                const int dim = lane_dim(pass, lane);
                if (kFixed || dim + 1 < head_dim) {
                    accumulator[pass].x += weight * value[pass][0];
                    accumulator[pass].y += weight * value[pass][1];
                }
            }
        }
    };

    if (kTwoSlot) {
        int slot = 0;
        for (; slot + 1 < count; slot += 2) {
            const float first = score_slot(slot);
            const float second = score_slot(slot + 1);
            fold_slot(slot, first);
            fold_slot(slot + 1, second);
        }
        if (slot < count) {
            fold_slot(slot, score_slot(slot));
        }
    } else {
        float score = count > 0 ? score_slot(0) : negative_infinity;
        for (int slot = 0; slot < count; ++slot) {
            const float next_score =
                slot + 1 < count ? score_slot(slot + 1) : negative_infinity;
            fold_slot(slot, score);
            score = next_score;
        }
    }

    const float inverse = running_sum > 0.0f ? 1.0f / running_sum : 0.0f;
#pragma unroll
    for (int pass = 0; pass < lane_passes_max; ++pass) {
        if (pass < passes_used) {
            const int dim = lane_dim(pass, lane);
            if (kFixed || dim + 1 < head_dim) {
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

/// One query row, one warp per query head: the shipped grid shape.
template <bool kFixed, bool kTwoSlot>
__device__ __forceinline__ void attn_prefill_row_body(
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
    int* violations) {
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const int head = blockIdx.x * (blockDim.x / warp_size) + warp;
    if (head >= heads) {
        return;
    }
    const int group = heads / kv_heads;
    const int horizon = positions[rows - 1];
    attend_head_pipelined<false, kFixed, kTwoSlot>(
        queries + static_cast<long long>(head) * head_dim,
        gathered_k,
        gathered_v,
        gather_index,
        out + static_cast<long long>(head) * head_dim,
        count,
        positions[0],
        horizon,
        head / group,
        kv_heads,
        passes,
        head_dim,
        lane,
        scale,
        head == 0 ? violations : nullptr);
}

extern "C" __global__ void attn_prefill_row_pipelined(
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
    int* violations) {
    attn_prefill_row_body<false, false>(
        queries, gathered_k, gathered_v, gather_index, positions, out, rows, heads,
        kv_heads, head_dim, count, passes, scale, violations);
}

extern "C" __global__ void attn_prefill_row_fixed(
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
    int* violations) {
    attn_prefill_row_body<true, false>(
        queries, gathered_k, gathered_v, gather_index, positions, out, rows, heads,
        kv_heads, head_dim, count, passes, scale, violations);
}

extern "C" __global__ void attn_prefill_row_fixed_two(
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
    int* violations) {
    attn_prefill_row_body<true, true>(
        queries, gathered_k, gathered_v, gather_index, positions, out, rows, heads,
        kv_heads, head_dim, count, passes, scale, violations);
}

struct Arm {
    const char* name;
    int which;
    dim3 grid;
    int threads;
};

#define LAUNCH_ROW(kernel, grid, threads)                                            \
    kernel<<<grid, threads>>>(queries_d, k_d, v_d, index_d, positions_d, out_d, 1,    \
                              kHeads, kKvHeads, kHeadDim, count, passes, scale,      \
                              violations_d)

int main(int argc, char** argv) {
    int iterations = 20;
    int count = 2049;
    int position = 4000;
    int positional = 0;
    for (int index = 1; index < argc; ++index) {
        if (std::strcmp(argv[index], "--count") == 0 && index + 1 < argc) {
            count = std::atoi(argv[++index]);
        } else if (std::strcmp(argv[index], "--position") == 0 && index + 1 < argc) {
            position = std::atoi(argv[++index]);
        } else if (positional == 0) {
            iterations = std::atoi(argv[index]);
            positional = 1;
        }
    }
    if (count <= 0 || iterations <= 0 || count > selected_slots_max) {
        std::fprintf(stderr, "attention_decode_row: bad count or iterations\n");
        return 2;
    }

    const size_t query_elems = static_cast<size_t>(kHeads) * kHeadDim;
    const size_t kv_elems = static_cast<size_t>(count) * kKvDim;
    uint32_t seed = 0x5eed1234u;
    std::vector<__nv_bfloat16> queries(query_elems);
    std::vector<__nv_bfloat16> gathered_k(kv_elems);
    std::vector<__nv_bfloat16> gathered_v(kv_elems);
    for (auto& value : queries) value = host_bf16(&seed);
    for (auto& value : gathered_k) value = host_bf16(&seed);
    for (auto& value : gathered_v) value = host_bf16(&seed);
    std::vector<int> gather_index(static_cast<size_t>(count));
    for (int slot = 0; slot < count; ++slot) gather_index[static_cast<size_t>(slot)] = slot;
    std::vector<int> positions(1);
    positions[0] = position;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    const int passes = kHeadDim / 64;

    __nv_bfloat16 *queries_d = nullptr, *k_d = nullptr, *v_d = nullptr, *out_d = nullptr;
    int *index_d = nullptr, *positions_d = nullptr, *violations_d = nullptr;
    CHECK(cudaMalloc(&queries_d, query_elems * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&k_d, kv_elems * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&v_d, kv_elems * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&out_d, query_elems * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&index_d, gather_index.size() * sizeof(int)));
    CHECK(cudaMalloc(&positions_d, sizeof(int)));
    CHECK(cudaMalloc(&violations_d, sizeof(int)));
    CHECK(cudaMemcpy(queries_d, queries.data(), query_elems * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(k_d, gathered_k.data(), kv_elems * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(v_d, gathered_v.data(), kv_elems * sizeof(__nv_bfloat16),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(index_d, gather_index.data(), gather_index.size() * sizeof(int),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(positions_d, positions.data(), sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(violations_d, 0, sizeof(int)));

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    // The shipped decode launch: `attn_prefill` at rows == 1.
    std::vector<__nv_bfloat16> out_shipped(query_elems);
    const dim3 shipped_grid((kHeads + prefill_warps - 1) / prefill_warps, 1, 1);
    CHECK(cudaMemset(out_d, 0, query_elems * sizeof(__nv_bfloat16)));
    attn_prefill<<<shipped_grid, prefill_warps * 32>>>(
        queries_d, k_d, v_d, index_d, positions_d, out_d, 1, kHeads, kKvHeads, kHeadDim,
        count, passes, scale, nullptr, violations_d);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(out_shipped.data(), out_d, query_elems * sizeof(__nv_bfloat16),
                     cudaMemcpyDeviceToHost));
    CHECK(cudaEventRecord(start, nullptr));
    for (int iteration = 0; iteration < iterations; ++iteration) {
        attn_prefill<<<shipped_grid, prefill_warps * 32>>>(
            queries_d, k_d, v_d, index_d, positions_d, out_d, 1, kHeads, kKvHeads, kHeadDim,
            count, passes, scale, nullptr, violations_d);
    }
    CHECK(cudaEventRecord(stop, nullptr));
    CHECK(cudaEventSynchronize(stop));
    float shipped_ms = 0.0f;
    CHECK(cudaEventElapsedTime(&shipped_ms, start, stop));
    std::printf("arm shipped (grid %u x %d threads): %.1f us (%016llx)\n", shipped_grid.x,
                prefill_warps * 32, shipped_ms * 1000.0 / iterations,
                static_cast<unsigned long long>(fnv1a64(out_shipped.data(), query_elems * 2)));

    const Arm arms[] = {
        {"pipelined 4-warp blocks", 0, shipped_grid, prefill_warps * 32},
        {"pipelined 8-warp blocks", 0, dim3((kHeads + 7) / 8, 1, 1), 256},
        {"fixed 4-warp blocks", 1, shipped_grid, prefill_warps * 32},
        {"fixed 1-warp blocks", 1, dim3(kHeads, 1, 1), 32},
        {"fixed 2-warp blocks", 1, dim3(kHeads / 2, 1, 1), 64},
        {"fixed two-slot 4-warp", 2, shipped_grid, prefill_warps * 32},
        {"fixed two-slot 1-warp", 2, dim3(kHeads, 1, 1), 32},
    };
    std::vector<__nv_bfloat16> out_arm(query_elems);
    for (const Arm& arm : arms) {
        CHECK(cudaMemset(out_d, 0, query_elems * sizeof(__nv_bfloat16)));
        if (arm.which == 0) {
            LAUNCH_ROW(attn_prefill_row_pipelined, arm.grid, arm.threads);
        } else if (arm.which == 1) {
            LAUNCH_ROW(attn_prefill_row_fixed, arm.grid, arm.threads);
        } else {
            LAUNCH_ROW(attn_prefill_row_fixed_two, arm.grid, arm.threads);
        }
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(out_arm.data(), out_d, query_elems * sizeof(__nv_bfloat16),
                         cudaMemcpyDeviceToHost));
        size_t differing = 0;
        double worst = 0.0;
        for (size_t index = 0; index < query_elems; ++index) {
            if (std::memcmp(&out_shipped[index], &out_arm[index],
                            sizeof(__nv_bfloat16)) != 0) {
                ++differing;
                const double delta = std::fabs(
                    __bfloat162float(out_shipped[index]) - __bfloat162float(out_arm[index]));
                if (delta > worst) worst = delta;
            }
        }
        CHECK(cudaEventRecord(start, nullptr));
        for (int iteration = 0; iteration < iterations; ++iteration) {
            if (arm.which == 0) {
                LAUNCH_ROW(attn_prefill_row_pipelined, arm.grid, arm.threads);
            } else if (arm.which == 1) {
                LAUNCH_ROW(attn_prefill_row_fixed, arm.grid, arm.threads);
            } else {
                LAUNCH_ROW(attn_prefill_row_fixed_two, arm.grid, arm.threads);
            }
        }
        CHECK(cudaEventRecord(stop, nullptr));
        CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        std::printf(
            "arm %s (grid %u x %d threads): %.1f us (%016llx) differ %zu/%zu worst %.3e\n",
            arm.name, arm.grid.x, arm.threads, ms * 1000.0 / iterations,
            static_cast<unsigned long long>(fnv1a64(out_arm.data(), query_elems * 2)),
            differing, query_elems, worst);
    }

    // The split-K decode kernel, for the price of the other formulation. It is
    // a different reduction (32 warps per head, one dense softmax over the
    // selection), so its bytes differ from the streaming reference - the worst
    // difference is printed, not hidden.
    const int decode_passes = kHeadDim / decode_dims_per_pass;
    attn_decode<<<dim3(kHeads, 1, 1), decode_warps * 32>>>(
        queries_d, k_d, v_d, index_d, count, position, out_d, kHeads, kKvHeads, kHeadDim,
        decode_passes, scale, violations_d);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(out_arm.data(), out_d, query_elems * sizeof(__nv_bfloat16),
                     cudaMemcpyDeviceToHost));
    size_t split_differing = 0;
    double split_worst = 0.0;
    for (size_t index = 0; index < query_elems; ++index) {
        if (std::memcmp(&out_shipped[index], &out_arm[index], sizeof(__nv_bfloat16)) != 0) {
            ++split_differing;
            const double delta = std::fabs(
                __bfloat162float(out_shipped[index]) - __bfloat162float(out_arm[index]));
            if (delta > split_worst) split_worst = delta;
        }
    }
    CHECK(cudaEventRecord(start, nullptr));
    for (int iteration = 0; iteration < iterations; ++iteration) {
        attn_decode<<<dim3(kHeads, 1, 1), decode_warps * 32>>>(
            queries_d, k_d, v_d, index_d, count, position, out_d, kHeads, kKvHeads, kHeadDim,
            decode_passes, scale, violations_d);
    }
    CHECK(cudaEventRecord(stop, nullptr));
    CHECK(cudaEventSynchronize(stop));
    float split_ms = 0.0f;
    CHECK(cudaEventElapsedTime(&split_ms, start, stop));
    std::printf(
        "arm split-K attn_decode (grid %d x %d threads): %.1f us (%016llx) differ %zu/%zu "
        "worst %.3e\n",
        kHeads, decode_warps * 32, split_ms * 1000.0 / iterations,
        static_cast<unsigned long long>(fnv1a64(out_arm.data(), query_elems * 2)),
        split_differing, query_elems, split_worst);

    // The kernel the engine actually launches under `INFERNO_ATTN_DECODE_SPLIT=on`:
    // the same reduction with the head dim a compile-time constant and the
    // query's position read from the launch's `positions` buffer (one row, so
    // `positions[0]` is the position and the horizon at once). It is timed on
    // the plain list above and then diffed against the streaming reference on a
    // list with two `-1` slots and two slots past the position, because the two
    // reductions express that masking differently (a skipped slot against a
    // `-inf` probability) and the bytes are the only check on it.
    attn_decode_row<<<dim3(kHeads, 1, 1), decode_warps * 32>>>(
        queries_d, k_d, v_d, index_d, positions_d, out_d, kHeads, kKvHeads, count, scale,
        violations_d);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(out_arm.data(), out_d, query_elems * sizeof(__nv_bfloat16),
                     cudaMemcpyDeviceToHost));
    size_t production_differing = 0;
    double production_worst = 0.0;
    for (size_t index = 0; index < query_elems; ++index) {
        if (std::memcmp(&out_shipped[index], &out_arm[index], sizeof(__nv_bfloat16)) != 0) {
            ++production_differing;
            const double delta = std::fabs(
                __bfloat162float(out_shipped[index]) - __bfloat162float(out_arm[index]));
            if (delta > production_worst) production_worst = delta;
        }
    }
    CHECK(cudaEventRecord(start, nullptr));
    for (int iteration = 0; iteration < iterations; ++iteration) {
        attn_decode_row<<<dim3(kHeads, 1, 1), decode_warps * 32>>>(
            queries_d, k_d, v_d, index_d, positions_d, out_d, kHeads, kKvHeads, count, scale,
            violations_d);
    }
    CHECK(cudaEventRecord(stop, nullptr));
    CHECK(cudaEventSynchronize(stop));
    float production_ms = 0.0f;
    CHECK(cudaEventElapsedTime(&production_ms, start, stop));
    std::printf(
        "arm production attn_decode_row (grid %d x %d threads): %.1f us differ %zu/%zu "
        "worst %.3e\n",
        kHeads, decode_warps * 32, production_ms * 1000.0 / iterations, production_differing,
        query_elems, production_worst);

    // The scored-and-folded row the engine ships at this geometry: the block
    // scores residue classes of the selection with the streaming kernel's dot
    // product, then `decode_row_passes` warps fold the list in slot order with
    // the streaming kernel's online softmax. Same arithmetic, so the bytes must
    // match; what it removes is the score's warp reduction from the fold's
    // serial chain.
    attn_prefill_row_fold<<<dim3(kHeads, 1, 1), row_fold_warps * 32>>>(
        queries_d, k_d, v_d, index_d, positions_d, out_d, kHeads, kKvHeads, count,
        scale, violations_d);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(out_arm.data(), out_d, query_elems * sizeof(__nv_bfloat16),
                     cudaMemcpyDeviceToHost));
    size_t fold_differing = 0;
    double fold_worst = 0.0;
    for (size_t index = 0; index < query_elems; ++index) {
        if (std::memcmp(&out_shipped[index], &out_arm[index], sizeof(__nv_bfloat16)) !=
            0) {
            ++fold_differing;
            const double delta = std::fabs(
                __bfloat162float(out_shipped[index]) - __bfloat162float(out_arm[index]));
            if (delta > fold_worst) fold_worst = delta;
        }
    }
    CHECK(cudaEventRecord(start, nullptr));
    for (int iteration = 0; iteration < iterations; ++iteration) {
        attn_prefill_row_fold<<<dim3(kHeads, 1, 1), row_fold_warps * 32>>>(
            queries_d, k_d, v_d, index_d, positions_d, out_d, kHeads, kKvHeads,
            count, scale, violations_d);
    }
    CHECK(cudaEventRecord(stop, nullptr));
    CHECK(cudaEventSynchronize(stop));
    float fold_ms = 0.0f;
    CHECK(cudaEventElapsedTime(&fold_ms, start, stop));
    std::printf(
        "arm fold attn_prefill_row_fold (grid %d x %d threads): %.1f us (%016llx) "
        "differ %zu/%zu worst %.3e\n",
        kHeads, row_fold_warps * 32, fold_ms * 1000.0 / iterations,
        static_cast<unsigned long long>(fnv1a64(out_arm.data(), query_elems * 2)),
        fold_differing, query_elems, fold_worst);

    // The same pair on a selection with two `-1` slots and two slots past the
    // position: the streaming reference is re-run on the masked list because its
    // output is the comparison, not the plain list's.
    std::vector<int> masked_index(gather_index.size());
    for (size_t slot = 0; slot < masked_index.size(); ++slot) {
        masked_index[slot] = static_cast<int>(slot);
    }
    if (count > 1510) {
        masked_index[3] = -1;
        masked_index[900] = -1;
        masked_index[7] = position + 3;
        masked_index[1500] = position + 9;
    }
    CHECK(cudaMemcpy(index_d, masked_index.data(), masked_index.size() * sizeof(int),
                     cudaMemcpyHostToDevice));
    std::vector<__nv_bfloat16> out_masked_shipped(query_elems);
    CHECK(cudaMemset(out_d, 0, query_elems * sizeof(__nv_bfloat16)));
    attn_prefill_row<<<shipped_grid, prefill_warps * 32>>>(
        queries_d, k_d, v_d, index_d, positions_d, out_d, kHeads, kKvHeads, count, scale,
        violations_d);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(out_masked_shipped.data(), out_d, query_elems * sizeof(__nv_bfloat16),
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemset(out_d, 0, query_elems * sizeof(__nv_bfloat16)));
    CHECK(cudaMemset(violations_d, 0, sizeof(int)));
    attn_decode_row<<<dim3(kHeads, 1, 1), decode_warps * 32>>>(
        queries_d, k_d, v_d, index_d, positions_d, out_d, kHeads, kKvHeads, count, scale,
        violations_d);
    CHECK(cudaDeviceSynchronize());
    int masked_violations = 0;
    CHECK(cudaMemcpy(&masked_violations, violations_d, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(out_arm.data(), out_d, query_elems * sizeof(__nv_bfloat16),
                     cudaMemcpyDeviceToHost));
    size_t masked_differing = 0;
    double masked_worst = 0.0;
    for (size_t index = 0; index < query_elems; ++index) {
        if (std::memcmp(&out_masked_shipped[index], &out_arm[index], sizeof(__nv_bfloat16)) !=
            0) {
            ++masked_differing;
            const double delta = std::fabs(
                __bfloat162float(out_masked_shipped[index]) - __bfloat162float(out_arm[index]));
            if (delta > masked_worst) masked_worst = delta;
        }
    }
    std::printf(
        "arm production attn_decode_row masked list: differ %zu/%zu worst %.3e "
        "violations %d (expected 2)\n",
        masked_differing, query_elems, masked_worst, masked_violations);

    // The fold on the same masked list, against the streaming reference on it.
    CHECK(cudaMemset(out_d, 0, query_elems * sizeof(__nv_bfloat16)));
    CHECK(cudaMemset(violations_d, 0, sizeof(int)));
    attn_prefill_row_fold<<<dim3(kHeads, 1, 1), row_fold_warps * 32>>>(
        queries_d, k_d, v_d, index_d, positions_d, out_d, kHeads, kKvHeads, count,
        scale, violations_d);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    int fold_violations = 0;
    CHECK(cudaMemcpy(&fold_violations, violations_d, sizeof(int),
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(out_arm.data(), out_d, query_elems * sizeof(__nv_bfloat16),
                     cudaMemcpyDeviceToHost));
    size_t fold_masked_differing = 0;
    double fold_masked_worst = 0.0;
    for (size_t index = 0; index < query_elems; ++index) {
        if (std::memcmp(&out_masked_shipped[index], &out_arm[index],
                        sizeof(__nv_bfloat16)) != 0) {
            ++fold_masked_differing;
            const double delta = std::fabs(
                __bfloat162float(out_masked_shipped[index]) -
                __bfloat162float(out_arm[index]));
            if (delta > fold_masked_worst) fold_masked_worst = delta;
        }
    }
    std::printf(
        "arm fold attn_prefill_row_fold masked list: differ %zu/%zu worst %.3e "
        "violations %d (expected 2)\n",
        fold_masked_differing, query_elems, fold_masked_worst, fold_violations);

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(queries_d));
    CHECK(cudaFree(k_d));
    CHECK(cudaFree(v_d));
    CHECK(cudaFree(out_d));
    CHECK(cudaFree(index_d));
    CHECK(cudaFree(positions_d));
    CHECK(cudaFree(violations_d));
    return 0;
}
