// `gdn_gate_norm` at the engine's shape: the A/B for its block geometry, and the
// digest that shows the repack is byte-identical.
//
// The shipped-before form is a block a row: 128 threads for a 128-wide row,
// 196,608 blocks for a 4,096-token slice, four block-wide barriers and two shared
// memory passes a block. It measures 0.605 ms at the production shape, 250 GB/s
// of the 448 GB/s byte floor, and its counters name the limiter - `long_scoreboard`
// 15.1 of the 26 cycles a warp waits, i.e. one global load in flight a thread.
//
// The repack is one **row group** of four warps holding `gate_norm_rows_per_block`
// (6) rows in registers, with the row's sum folded in the tree the block-wide sum
// used (`gdn_row_fold`), one barrier for the whole block. That is 0.373 ms
// (-38.4 %, 405 GB/s): the six rows give six independent loads a thread, which is
// what the stall profile asked for.
//
// This bench `#include`s `core/src/kernels/gdn.cu` so it runs the tree's own
// kernel; the replaced form is carried here as `gdn_gate_norm_one_row_a_block`
// (the body this replaced, verbatim) so one build measures both and their output
// digests are compared. `-DGDN_GATE_NORM_ONE_ROW_A_BLOCK` runs only the old form.
//
//   nvcc -arch=sm_120a -D__CUDA_ARCH_SPECIFIC__=1 -O3 \
//        -o gdn_gate_norm_shape tools/bench/gdn_gate_norm_shape.cu
//   tools/gpu-lock.sh ./gdn_gate_norm_shape [iterations] [rows] [width]

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../../core/src/kernels/gdn.cu"

namespace {

// The engine's shape at the 4,096-token micro-batch: `rows` is
// `tokens * linear_num_value_heads`, `width` is `linear_value_head_dim`.
constexpr int kTokens = 4096;
constexpr int kValueHeads = 48;
constexpr int kWidth = 128;
constexpr int kRows = kTokens * kValueHeads;
constexpr float kEps = 1e-6f;
constexpr int kActivation = 1;

void check(cudaError_t status, const char *what) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "gdn_gate_norm: %s: %s\n", what, cudaGetErrorString(status));
        std::exit(1);
    }
}

/// FNV-1a over the output bytes: the two builds must agree exactly.
uint64_t digest(const void *bytes, size_t count) {
    const unsigned char *p = static_cast<const unsigned char *>(bytes);
    uint64_t hash = 1469598103934665603ull;
    for (size_t index = 0; index < count; ++index) {
        hash ^= p[index];
        hash *= 1099511628211ull;
    }
    return hash;
}

// --- the form this replaced: a block a row, the block-wide sum ----------------

__device__ __forceinline__ float gdn_block_sum_replaced(float value, float *scratch) {
    const unsigned mask = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = (blockDim.x + 31) >> 5;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(mask, value, offset);
    }
    if (lane == 0) {
        scratch[warp] = value;
    }
    __syncthreads();

    float total = 0.0f;
    if (threadIdx.x < warps) {
        total = scratch[threadIdx.x];
    }
    if (warp == 0) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(mask, total, offset);
        }
        if (lane == 0) {
            scratch[0] = total;
        }
    }
    __syncthreads();
    return scratch[0];
}

}  // namespace

extern "C" __global__ void __launch_bounds__(128)
gdn_gate_norm_one_row_a_block(
    const __nv_bfloat16 *__restrict__ values,
    const __nv_bfloat16 *__restrict__ gate,
    const float *__restrict__ weight,
    __nv_bfloat16 *__restrict__ out,
    int width,
    float epsilon,
    int activation) {
    extern __shared__ float shared[];
    float *row = shared;
    float *scratch = shared + width;

    const long base = (long)blockIdx.x * width;
    for (int index = threadIdx.x; index < width; index += blockDim.x) {
        row[index] = __bfloat162float(values[base + index]);
    }
    __syncthreads();

    for (int index = threadIdx.x; index < width; index += blockDim.x) {
        row[index] = gdn_round_bf16(row[index]);
    }
    __syncthreads();

    float squares = 0.0f;
    for (int index = threadIdx.x; index < width; index += blockDim.x) {
        squares += row[index] * row[index];
    }
    const float total = gdn_block_sum_replaced(squares, scratch);
    const float scale = rsqrtf(total / (float)width + epsilon);

    for (int index = threadIdx.x; index < width; index += blockDim.x) {
        const float normed = row[index] * scale;
        const float gated = gdn_activate(__bfloat162float(gate[base + index]), activation);
        out[base + index] = __float2bfloat16_rn(weight[index] * normed * gated);
    }
}

int main(int argc, char **argv) {
    const int iterations = argc > 1 ? std::atoi(argv[1]) : 20;
    const int rows = argc > 2 ? std::atoi(argv[2]) : kRows;
    const int width = argc > 3 ? std::atoi(argv[3]) : kWidth;
    const size_t elements = (size_t)rows * width;

    std::vector<__nv_bfloat16> host_values(elements), host_gate(elements);
    std::vector<float> host_weight(width);
    for (size_t index = 0; index < elements; ++index) {
        host_values[index] = __float2bfloat16((float)((index * 37) % 251) * 0.03125f - 3.5f);
        host_gate[index] = __float2bfloat16((float)((index * 53) % 199) * 0.0293f - 2.9f);
    }
    for (int index = 0; index < width; ++index) {
        host_weight[index] = 0.5f + 0.01f * (float)index;
    }

    __nv_bfloat16 *values, *gate, *out, *out_old;
    float *weight;
    check(cudaMalloc(&values, elements * 2), "values");
    check(cudaMalloc(&gate, elements * 2), "gate");
    check(cudaMalloc(&out, elements * 2), "out");
    check(cudaMalloc(&out_old, elements * 2), "out_old");
    check(cudaMalloc(&weight, width * 4), "weight");
    check(cudaMemcpy(values, host_values.data(), elements * 2, cudaMemcpyHostToDevice), "values");
    check(cudaMemcpy(gate, host_gate.data(), elements * 2, cudaMemcpyHostToDevice), "gate");
    check(cudaMemcpy(weight, host_weight.data(), width * 4, cudaMemcpyHostToDevice), "weight");

    const double bytes = (double)elements * 6.0 + (double)width * 4.0;
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "event");
    check(cudaEventCreate(&stop), "event");

    std::vector<__nv_bfloat16> host_out(elements);

    const int old_blocks = rows;
    const size_t old_shared = (size_t)(width + gate_norm_decode_warps) * sizeof(float);
#ifndef GDN_GATE_NORM_ONE_ROW_A_BLOCK
    const int new_blocks = (rows + gate_norm_rows_per_block - 1) / gate_norm_rows_per_block;
    const size_t new_shared =
        (size_t)gate_norm_rows_per_block * gate_norm_row_warps * sizeof(float);
#endif

    auto launch_old = [&]() {
        gdn_gate_norm_one_row_a_block<<<dim3(old_blocks, 1, 1), dim3(128, 1, 1), old_shared>>>(
            values, gate, weight, out_old, width, kEps, kActivation);
    };
#ifndef GDN_GATE_NORM_ONE_ROW_A_BLOCK
    auto launch_new = [&]() {
        gdn_gate_norm<<<dim3(new_blocks, 1, 1), dim3(gate_norm_threads, 1, 1), new_shared>>>(
            values, gate, weight, out, rows, width, kEps, kActivation);
    };
#endif

    for (int i = 0; i < 3; ++i) {
        launch_old();
#ifndef GDN_GATE_NORM_ONE_ROW_A_BLOCK
        launch_new();
#endif
    }
    check(cudaDeviceSynchronize(), "warm-up");
    check(cudaGetLastError(), "warm-up launch");

    check(cudaMemcpy(host_out.data(), out_old, elements * 2, cudaMemcpyDeviceToHost), "read");
    const uint64_t old_digest = digest(host_out.data(), elements * 2);
    std::printf("replaced (a block a row) %d blocks x 128 threads, %d rows, %d wide\n", old_blocks,
                rows, width);
    check(cudaEventRecord(start), "record");
    for (int i = 0; i < iterations; ++i) {
        launch_old();
    }
    check(cudaEventRecord(stop), "record");
    check(cudaEventSynchronize(stop), "sync");
    float total = 0.0f;
    check(cudaEventElapsedTime(&total, start, stop), "elapsed");
    const double old_ms = total / iterations;
    std::printf("  %.4f ms  %.1f GB/s of %.3f GB  digest %016llx\n", old_ms, bytes / (old_ms * 1e6),
                bytes / 1e9, (unsigned long long)old_digest);

#ifndef GDN_GATE_NORM_ONE_ROW_A_BLOCK
    check(cudaMemcpy(host_out.data(), out, elements * 2, cudaMemcpyDeviceToHost), "read");
    const uint64_t new_digest = digest(host_out.data(), elements * 2);
    std::printf("shipped (%d rows a group) %d blocks x %d threads\n", gate_norm_rows_per_block,
                new_blocks, gate_norm_threads);
    check(cudaEventRecord(start), "record");
    for (int i = 0; i < iterations; ++i) {
        launch_new();
    }
    check(cudaEventRecord(stop), "record");
    check(cudaEventSynchronize(stop), "sync");
    check(cudaEventElapsedTime(&total, start, stop), "elapsed");
    const double new_ms = total / iterations;
    std::printf("  %.4f ms  %.1f GB/s of %.3f GB  digest %016llx  %s\n", new_ms,
                bytes / (new_ms * 1e6), bytes / 1e9, (unsigned long long)new_digest,
                new_digest == old_digest
                    ? "identical"
                    : "DIFFERS: the repack moved a byte");
    std::printf("  delta %.4f ms (%.1f %%), %.1f -> %.1f GB/s\n", new_ms - old_ms,
                100.0 * (new_ms - old_ms) / old_ms, bytes / (old_ms * 1e6),
                bytes / (new_ms * 1e6));
#endif

    cudaFree(values);
    cudaFree(gate);
    cudaFree(out);
    cudaFree(out_old);
    cudaFree(weight);
    return 0;
}
