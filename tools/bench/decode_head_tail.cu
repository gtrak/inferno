// The **decode head tail** at the shape a 1-token layer-split step launches on
// rank 3: the `lm_head` w8a16 GEMV (`gemv_fp8_rows_f32`, 248,320 x 2,560 = 636.7
// MB of E4M3 codes plus 1.0 MB of row scales), the final mixer's three split
// kernels, the f32->bf16 cast that feeds the head, and the argmax over the
// 248,320 logits. Measured per kernel, against the card's 474.3 GB/s read-only
// ceiling (`hbm_read_ceiling.cu`), and as the back-to-back tail the step's
// `argmax_index` D2H waits on.
//
// Why: the decode step exceeds rank 3's own stage report by 1.96 ms/token, and
// that gap is the stream drain the argmax readback waits for. R1 priced the
// whole 1.888 ms as the head's 636.7 MB at 337 GB/s; this instrument splits the
// drain into its four terms so the swing is aimed at the one that is short of
// the ceiling.
//
// Arms, all checked word-for-word against the shipped kernel on the same weight
// copy before being timed (`OUTPUT WORDS DIFFER` aborts the run):
//
//   head:
//     shipped     `gemv_fp8_rows_f32`, grid 7,760 x 1, block 256
//     split       the decode split's grid: 8 rows a block, 64 threads, 4x blocks
//     unroll2     two 16-byte weight units loaded before either is consumed
//                 (the fmaf chain still ascending in unit order)
//     staged      the head's 5 KB bf16 activation row staged in shared memory
//                 once per block (24-element stride: the eight lanes of a row
//                 read 4 banks each, all 32 banks once)
//     staged_unroll2  both
//   argmax:
//     shipped     `ew_argmax`, grid 1 x 1, block 256 (one SM reads 993 KB)
//     threads1024 the same block at 1,024 threads
//     staged      two launches: `ceil(count / (threads * items))` blocks write
//                 one (value, index) pair each, a final block reduces the pairs
//   cast: `model_cast_f32_bf16` over 2,560 elements on the forward's grid
//
//   nvcc -arch=sm_120a -gencode arch=compute_120a,code=sm_120a \
//        -D__CUDA_ARCH_SPECIFIC__=1 -O3 -o decode_head_tail \
//        decode_head_tail.cu
//   tools/gpu-lock.sh ./decode_head_tail 10

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../../core/src/kernels/gemv.cu"
#include "../../core/src/kernels/elementwise.cu"
#include "../../core/src/model/glue.cu"

namespace {

void check(const char *what) {
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::printf("CUDA %s: %s\n", what, cudaGetErrorString(e));
        std::fflush(stdout);
        std::exit(1);
    }
}

constexpr double kReadCeilingGbs = 474.2;  // hbm_read_ceiling.cu, read-only

constexpr int kHeadRows = 248320;  // vocab_size
constexpr int kHeadK = 2560;       // hidden_size
constexpr int kRowsPerBlock = 32;  // gemv_rows_per_block
constexpr int kThreads = 256;      // gemv_block_threads
constexpr int kSplitWarps = 2;
constexpr int kSplitThreads = kSplitWarps * 32;
constexpr int kSplitRowsPerBlock = kSplitWarps * (32 / 8);

enum class Arm {
    Shipped,
    Split,
    Unroll2,
    Staged,
    StagedUnroll2,
    Threads1024,
};

const char *arm_label(Arm arm) {
    switch (arm) {
        case Arm::Shipped: return "shipped";
        case Arm::Split: return "split";
        case Arm::Unroll2: return "unroll2";
        case Arm::Staged: return "staged";
        case Arm::StagedUnroll2: return "staged_u2";
        case Arm::Threads1024: return "threads1024";
    }
    return "?";
}

// ---------------------------------------------------------------------------
// Head arms.

// The shipped body, with the two swings as template flags so the arithmetic is
// one spelling: `dot_e4m3_4`'s four fmaf from zero per 16-element unit, four
// units added left to right, `fmaf(partial, scale, acc)` ascending in unit
// order, `reduce_row_group`'s xor-shuffle.
//
// `kUnroll` loads that many weight units before consuming any (the nibble/table
// decode of each is independent of the other), `kStaged` reads the activation
// from the block's shared stage instead of global.
template <int kUnroll, bool kStaged>
__device__ __forceinline__ void head_row_body(
    const uint8_t *__restrict__ w, const float *__restrict__ w_scale,
    const __nv_bfloat16 *__restrict__ x, float *__restrict__ y, int n, int k,
    const DecodeTables &tables, const __nv_bfloat16 *stage, int rows_per_block) {
    const RowSlot slot = row_slot(rows_per_block);
    if (slot.row >= n) {
        return;
    }
    const uint8_t *w_row =
        w + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
    const float scale = w_scale[slot.row];
    const int units = k / 16;
    float acc = 0.0f;
    int unit = slot.chunk_lane;
    for (; unit + (kUnroll - 1) * gemv_lanes_per_row < units;
         unit += kUnroll * gemv_lanes_per_row) {
        uint4 packed[kUnroll];
        const __nv_bfloat16 *column[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            packed[u] = *reinterpret_cast<const uint4 *>(
                w_row + (unit + u * gemv_lanes_per_row) * 16);
            column[u] = kStaged
                            ? stage + static_cast<size_t>(unit +
                                                          u * gemv_lanes_per_row) *
                                          (16 + 8)
                            : x + (unit + u * gemv_lanes_per_row) * 16;
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const uint4 xa = *reinterpret_cast<const uint4 *>(column[u]);
            const uint4 xb = *reinterpret_cast<const uint4 *>(column[u] + 8);
            const float partial = dot_e4m3_4(packed[u].x, xa.x, xa.y,
                                             tables.e4m3) +
                                  dot_e4m3_4(packed[u].y, xa.z, xa.w,
                                             tables.e4m3) +
                                  dot_e4m3_4(packed[u].z, xb.x, xb.y,
                                             tables.e4m3) +
                                  dot_e4m3_4(packed[u].w, xb.z, xb.w,
                                             tables.e4m3);
            acc = fmaf(partial, scale, acc);
        }
    }
    for (; unit < units; unit += gemv_lanes_per_row) {
        const uint4 packed =
            *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        const __nv_bfloat16 *column =
            kStaged ? stage + static_cast<size_t>(unit) * (16 + 8)
                    : x + unit * 16;
        const uint4 xa = *reinterpret_cast<const uint4 *>(column);
        const uint4 xb = *reinterpret_cast<const uint4 *>(column + 8);
        const float partial = dot_e4m3_4(packed.x, xa.x, xa.y, tables.e4m3) +
                              dot_e4m3_4(packed.y, xa.z, xa.w, tables.e4m3) +
                              dot_e4m3_4(packed.z, xb.x, xb.y, tables.e4m3) +
                              dot_e4m3_4(packed.w, xb.z, xb.w, tables.e4m3);
        acc = fmaf(partial, scale, acc);
    }
    const float total = reduce_row_group(acc, slot.group_mask);
    if (slot.chunk_lane == 0) {
        store_bf16_row(y, slot.row, total);
    }
}

// One block stages the whole activation row: 16 bf16 a unit at a 24-element
// (48 B) stride, so the eight lanes of a row start on banks 12*l mod 32 =
// 0,12,24,4,16,28,8,20 and each 16-byte read covers four of them - all 32 banks
// once. The values are the activation's own bits at another address.
constexpr int kHeadStageStride = 16 + 8;

__device__ __forceinline__ void stage_head_row(
    const __nv_bfloat16 *__restrict__ x, int k, __nv_bfloat16 *stage) {
    const int thread_count = static_cast<int>(blockDim.x);
    for (int index = static_cast<int>(threadIdx.x); index < k;
         index += thread_count) {
        stage[(index / 16) * kHeadStageStride + (index % 16)] = x[index];
    }
}

template <int kUnroll, bool kStaged>
__global__ void __launch_bounds__(kThreads)
arm_fp8_head(const uint8_t *__restrict__ w, const float *__restrict__ w_scale,
             const __nv_bfloat16 *__restrict__ x, float *__restrict__ y, int n,
             int k) {
    __shared__ DecodeTables tables;
    extern __shared__ __nv_bfloat16 stage[];
    fill_decode_tables(&tables);
    if (kStaged) {
        stage_head_row(x, k, stage);
    }
    __syncthreads();
    head_row_body<kUnroll, kStaged>(w, w_scale, x, y, n, k, tables,
                                    kStaged ? stage : nullptr,
                                    gemv_rows_per_block);
}

template <int kUnroll, bool kStaged>
__global__ void __launch_bounds__(kSplitThreads)
arm_fp8_head_split(const uint8_t *__restrict__ w,
                   const float *__restrict__ w_scale,
                   const __nv_bfloat16 *__restrict__ x,
                   float *__restrict__ y, int n, int k) {
    __shared__ DecodeTables tables;
    extern __shared__ __nv_bfloat16 stage[];
    fill_decode_tables(&tables);
    if (kStaged) {
        stage_head_row(x, k, stage);
    }
    __syncthreads();
    head_row_body<kUnroll, kStaged>(w, w_scale, x, y, n, k, tables,
                                    kStaged ? stage : nullptr,
                                    kSplitRowsPerBlock);
}

void launch_head(const uint8_t *w, const float *w_scale,
                 const __nv_bfloat16 *x, float *y, Arm arm) {
    const size_t stage_bytes =
        static_cast<size_t>(kHeadK / 16) * kHeadStageStride *
        sizeof(__nv_bfloat16);
    const dim3 full(static_cast<unsigned>((kHeadRows + kRowsPerBlock - 1) /
                                          kRowsPerBlock),
                    1, 1);
    const dim3 split(static_cast<unsigned>((kHeadRows + kSplitRowsPerBlock - 1) /
                                           kSplitRowsPerBlock),
                     1, 1);
    switch (arm) {
        case Arm::Shipped:
            gemv_fp8_rows_f32<<<full, kThreads>>>(
                w, w_scale, x, y, kHeadRows, kHeadK, 1, nullptr, nullptr,
                kHeadRows, 0);
            return;
        case Arm::Split:
            arm_fp8_head_split<1, false><<<split, kSplitThreads>>>(
                w, w_scale, x, y, kHeadRows, kHeadK);
            return;
        case Arm::Unroll2:
            arm_fp8_head<2, false><<<full, kThreads>>>(w, w_scale, x, y,
                                                       kHeadRows, kHeadK);
            return;
        case Arm::Staged:
            arm_fp8_head<1, true><<<full, kThreads, stage_bytes>>>(
                w, w_scale, x, y, kHeadRows, kHeadK);
            return;
        case Arm::StagedUnroll2:
            arm_fp8_head<2, true><<<full, kThreads, stage_bytes>>>(
                w, w_scale, x, y, kHeadRows, kHeadK);
            return;
        default:
            return;
    }
}

// ---------------------------------------------------------------------------
// Argmax arms: the shipped one block over 248,320 values, and a two-pass form
// that keeps the same `ew_outranks` ordering and tie rule.

// `ceil(count / kItemsPerThread)` blocks, each scanning a contiguous chunk of
// the vocabulary in `ew_argmax`'s stride pattern and writing one pair.
constexpr int kArgBlocks = 128;

__global__ void __launch_bounds__(ew_threads)
arm_argmax_partials(const float *__restrict__ values, int count,
                    float *__restrict__ out_values, int *__restrict__ out_index,
                    int blocks) {
    __shared__ float value_shared[ew_threads];
    __shared__ int index_shared[ew_threads];
    const int block = static_cast<int>(blockIdx.x);
    const int threads = static_cast<int>(gridDim.x) * ew_threads;
    float best = -INFINITY;
    int best_index = -1;
    for (int index = block * ew_threads + static_cast<int>(threadIdx.x);
         index < count; index += threads) {
        const float value = values[index];
        if (ew_outranks(value, index, best, best_index)) {
            best = value;
            best_index = index;
        }
    }
    float selected_value = 0.0f;
    int selected_index = 0;
    ew_block_argmax(best, best_index, value_shared, index_shared,
                    &selected_value, &selected_index);
    if (threadIdx.x == 0) {
        out_values[block] = selected_value;
        out_index[block] = selected_index;
    }
}

__global__ void __launch_bounds__(ew_threads)
arm_argmax_reduce(const float *__restrict__ in_values,
                  const int *__restrict__ in_index, int blocks,
                  int *__restrict__ out_index, float *__restrict__ out_value) {
    __shared__ float value_shared[ew_threads];
    __shared__ int index_shared[ew_threads];
    float best = -INFINITY;
    int best_index = -1;
    for (int index = static_cast<int>(threadIdx.x); index < blocks;
         index += ew_threads) {
        if (ew_outranks(in_values[index], in_index[index], best, best_index)) {
            best = in_values[index];
            best_index = in_index[index];
        }
    }
    float selected_value = 0.0f;
    int selected_index = 0;
    ew_block_argmax(best, best_index, value_shared, index_shared,
                    &selected_value, &selected_index);
    if (threadIdx.x == 0) {
        out_index[0] = selected_index;
        out_value[0] = selected_value;
    }
}

void launch_argmax(const float *values, int *out_index, float *out_value,
                   float *partial_values, int *partial_index, Arm arm) {
    switch (arm) {
        case Arm::Shipped:
            ew_argmax<<<1, ew_threads>>>(values, kHeadRows, out_index,
                                         out_value);
            return;
        case Arm::Threads1024:
            ew_argmax<<<1, 1024>>>(values, kHeadRows, out_index, out_value);
            return;
        case Arm::Split:
            arm_argmax_partials<<<kArgBlocks, ew_threads>>>(
                values, kHeadRows, partial_values, partial_index, kArgBlocks);
            arm_argmax_reduce<<<1, ew_threads>>>(partial_values, partial_index,
                                                 kArgBlocks, out_index,
                                                 out_value);
            return;
        default:
            return;
    }
}

float elapsed_us(cudaEvent_t start, cudaEvent_t stop) {
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    return ms * 1000.0f;
}

}  // namespace

int main(int argc, char **argv) {
    int iterations = 10;
    for (int i = 1; i < argc; ++i) {
        if (argv[i][0] != '-') iterations = std::atoi(argv[i]);
    }

    uint32_t seed = 0x9e3779b9u;
    auto next = [&seed]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return static_cast<float>(seed >> 8) * (1.0f / 16777216.0f) - 0.5f;
    };

    // The head's one weight copy is 637 MB: the row-batched half of the L2 is
    // irrelevant at this size, so a single cold copy is a cold read.
    uint8_t *codes = nullptr;
    float *scales = nullptr;
    __nv_bfloat16 *x = nullptr;
    float *logits = nullptr;
    int *out_index = nullptr;
    float *out_value = nullptr;
    float *partial_values = nullptr;
    int *partial_index = nullptr;
    __nv_bfloat16 *cast_out = nullptr;
    const size_t codes_bytes = static_cast<size_t>(kHeadRows) * kHeadK;
    cudaMalloc(&codes, codes_bytes);
    cudaMalloc(&scales, static_cast<size_t>(kHeadRows) * sizeof(float));
    cudaMalloc(&x, static_cast<size_t>(kHeadK) * sizeof(__nv_bfloat16));
    cudaMalloc(&logits, static_cast<size_t>(kHeadRows) * sizeof(float));
    cudaMalloc(&out_index, sizeof(int));
    cudaMalloc(&out_value, sizeof(float));
    cudaMalloc(&partial_values, kArgBlocks * sizeof(float));
    cudaMalloc(&partial_index, kArgBlocks * sizeof(int));
    cudaMalloc(&cast_out, static_cast<size_t>(kHeadK) * sizeof(__nv_bfloat16));

    {
        std::vector<uint8_t> host_codes(codes_bytes);
        for (auto &v : host_codes) {
            v = static_cast<uint8_t>(next() * 120.0f);
        }
        cudaMemcpy(codes, host_codes.data(), codes_bytes,
                   cudaMemcpyHostToDevice);
        std::vector<float> host_scales(kHeadRows);
        for (auto &v : host_scales) v = 0.01f + 0.001f * next();
        cudaMemcpy(scales, host_scales.data(), host_scales.size() * 4,
                   cudaMemcpyHostToDevice);
        std::vector<__nv_bfloat16> host_x(kHeadK);
        for (auto &v : host_x) v = __float2bfloat16(next());
        cudaMemcpy(x, host_x.data(), host_x.size() * 2, cudaMemcpyHostToDevice);
    }

    cudaEvent_t start{}, stop{};
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // ---- the head ----
    const double head_bytes =
        static_cast<double>(kHeadRows) * kHeadK + kHeadRows * 4.0;
    std::printf("== lm_head w8a16 GEMV %dx%d, %.1f MB (codes %.1f + scales %.1f)\n",
                kHeadRows, kHeadK, head_bytes / 1e6,
                static_cast<double>(kHeadRows) * kHeadK / 1e6,
                kHeadRows * 4.0 / 1e6);
    for (int w = 0; w < 2; ++w) launch_head(codes, scales, x, logits, Arm::Shipped);
    check("head warmup");
    // The shipped arm's own output is the reference for every other arm.
    std::vector<float> reference(kHeadRows);
    launch_head(codes, scales, x, logits, Arm::Shipped);
    check("head reference");
    cudaMemcpy(reference.data(), logits, reference.size() * 4,
               cudaMemcpyDeviceToHost);
    check("head memcpy");
    for (Arm arm : {Arm::Shipped, Arm::Split, Arm::Unroll2, Arm::Staged,
                    Arm::StagedUnroll2}) {
        cudaMemset(logits, 0, static_cast<size_t>(kHeadRows) * sizeof(float));
        launch_head(codes, scales, x, logits, arm);
        cudaDeviceSynchronize();
        std::vector<float> got(kHeadRows);
        cudaMemcpy(got.data(), logits, got.size() * 4, cudaMemcpyDeviceToHost);
        int differ = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            if (std::memcmp(&got[i], &reference[i], 4) != 0) ++differ;
        }
        if (differ != 0) {
            std::printf("head %-10s %d OUTPUT WORDS DIFFER FROM THE SHIPPED ARM\n",
                        arm_label(arm), differ);
            return 1;
        }
        cudaEventRecord(start);
        for (int i = 0; i < iterations; ++i) {
            launch_head(codes, scales, x, logits, arm);
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        const double us = elapsed_us(start, stop) / iterations;
        const double gbs = head_bytes / (us * 1e-6) / 1e9;
        std::printf("  %-10s %9.1f us  %7.1f GB/s  %5.1f %% read\n",
                    arm_label(arm), us, gbs, 100.0 * gbs / kReadCeilingGbs);
    }

    // ---- the cast the head's input comes through ----
    const int cast_count = kHeadK;
    const int cast_blocks = (cast_count + 255) / 256;
    std::printf("== model_cast_f32_bf16 over %d elements (grid %d)\n", cast_count,
                cast_blocks);
    {
        cudaEventRecord(start);
        for (int i = 0; i < iterations * 20; ++i) {
            model_cast_f32_bf16<<<cast_blocks, 256>>>(logits, cast_out,
                                                      cast_count);
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        std::printf("  cast       %9.2f us  (20 per iteration)\n",
                    elapsed_us(start, stop) / (iterations * 20));
    }

    // ---- the argmax over the logit row ----
    // A real logit row: the head's own output on the fixture weights.
    launch_head(codes, scales, x, logits, Arm::Shipped);
    cudaDeviceSynchronize();
    std::printf("== ew_argmax over %d logits (%.0f KB)\n", kHeadRows,
                kHeadRows * 4.0 / 1024.0);
    for (Arm arm : {Arm::Shipped, Arm::Threads1024, Arm::Split}) {
        int ref_index = 0;
        float ref_value = 0.0f;
        launch_argmax(logits, out_index, out_value, partial_values,
                      partial_index, Arm::Shipped);
        cudaMemcpy(&ref_index, out_index, 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&ref_value, out_value, 4, cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();
        launch_argmax(logits, out_index, out_value, partial_values,
                      partial_index, arm);
        cudaDeviceSynchronize();
        int got_index = 0;
        float got_value = 0.0f;
        cudaMemcpy(&got_index, out_index, 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&got_value, out_value, 4, cudaMemcpyDeviceToHost);
        if (got_index != ref_index || std::memcmp(&got_value, &ref_value, 4) != 0) {
            std::printf("argmax %-11s %d/%g != shipped %d/%g\n", arm_label(arm),
                        got_index, got_value, ref_index, ref_value);
            return 1;
        }
        cudaEventRecord(start);
        for (int i = 0; i < iterations * 20; ++i) {
            launch_argmax(logits, out_index, out_value, partial_values,
                          partial_index, arm);
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        const double us = elapsed_us(start, stop) / (iterations * 20);
        std::printf("  %-11s %9.2f us  (winning id %d)\n", arm_label(arm), us,
                    ref_index);
    }

    // ---- the tail as the step issues it: mixer (3), cast, head, argmax ----
    // The production geometry of the final mixer: hyper 10,240, hidden 2,560,
    // streams 4, low-rank 320, no injection weight. Its own weight copies and
    // scratch, so the sequence measures the drain as one stream would see it.
    {
        constexpr int kHyper = 10240;
        constexpr int kHidden = 2560;
        constexpr int kStreams = 4;
        constexpr int kLowrank = 320;
        float *hyper_input = nullptr;
        __nv_bfloat16 *norm_weight = nullptr, *mix_down = nullptr,
                      *mix_up = nullptr;
        float *mixed = nullptr, *scratch = nullptr;
        cudaMalloc(&hyper_input, kHyper * sizeof(float));
        cudaMalloc(&norm_weight, kHyper * sizeof(__nv_bfloat16));
        cudaMalloc(&mix_down, static_cast<size_t>(kLowrank) * kHyper * 2);
        cudaMalloc(&mix_up, static_cast<size_t>(kHyper) * kLowrank * 2);
        cudaMalloc(&mixed, kHidden * sizeof(float));
        cudaMalloc(&scratch, (kHyper + kLowrank) * sizeof(float));
        cudaMemset(hyper_input, 0, kHyper * sizeof(float));
        cudaMemset(norm_weight, 0, kHyper * sizeof(__nv_bfloat16));
        cudaMemset(mix_down, 0, static_cast<size_t>(kLowrank) * kHyper * 2);
        cudaMemset(mix_up, 0, static_cast<size_t>(kHyper) * kLowrank * 2);

        const int down_blocks = kLowrank;  // final mixer: no injection rows
        const int up_blocks = (kHidden + 3) / 4;
        auto mixer = [&]() {
            ew_hyper_norm_bf16<<<kStreams, ew_threads, 32 * sizeof(float)>>>(
                hyper_input, norm_weight, scratch, kHidden, kStreams, 1e-6f);
            ew_hyper_down_bf16<<<down_blocks, 32, 1024 * sizeof(float)>>>(
                scratch, mix_down, nullptr, scratch + kHyper, nullptr, kHyper,
                kLowrank, kStreams);
            ew_hyper_up_bf16<<<up_blocks, 4 * 32>>>(
                scratch + kHyper, mix_up, scratch, mixed, kLowrank, kHidden,
                kStreams);
        };
        for (int w = 0; w < 2; ++w) mixer();
        cudaDeviceSynchronize();

        // The sum of the four launch groups timed back to back, and each row
        // timed separately for the attribution.
        auto timed = [&](const char *name, auto &&body) {
            body();
            cudaDeviceSynchronize();
            cudaEventRecord(start);
            for (int i = 0; i < iterations; ++i) body();
            cudaEventRecord(stop);
            cudaEventSynchronize(stop);
            std::printf("  %-24s %8.1f us\n", name,
                        elapsed_us(start, stop) / iterations);
        };
        std::printf("== the decode tail, back to back (mixer 3 + cast + head + argmax)\n");
        timed("mixer norm (4 blocks)", [&]() {
            ew_hyper_norm_bf16<<<kStreams, ew_threads, 32 * sizeof(float)>>>(
                hyper_input, norm_weight, scratch, kHidden, kStreams, 1e-6f);
        });
        timed("mixer down (320 blocks)", [&]() {
            ew_hyper_down_bf16<<<down_blocks, 32, 1024 * sizeof(float)>>>(
                scratch, mix_down, nullptr, scratch + kHyper, nullptr, kHyper,
                kLowrank, kStreams);
        });
        timed("mixer up (640 blocks)", [&]() {
            ew_hyper_up_bf16<<<up_blocks, 4 * 32>>>(
                scratch + kHyper, mix_up, scratch, mixed, kLowrank, kHidden,
                kStreams);
        });
        timed("mixer all three", mixer);
        timed("cast + head + argmax", [&]() {
            model_cast_f32_bf16<<<cast_blocks, 256>>>(logits, cast_out,
                                                      cast_count);
            launch_head(codes, scales, cast_out, logits, Arm::Shipped);
            launch_argmax(logits, out_index, out_value, partial_values,
                          partial_index, Arm::Shipped);
        });
        timed("the whole tail", [&]() {
            mixer();
            model_cast_f32_bf16<<<cast_blocks, 256>>>(logits, cast_out,
                                                      cast_count);
            launch_head(codes, scales, cast_out, logits, Arm::Shipped);
            launch_argmax(logits, out_index, out_value, partial_values,
                          partial_index, Arm::Shipped);
        });
        timed("whole tail, split args", [&]() {
            mixer();
            model_cast_f32_bf16<<<cast_blocks, 256>>>(logits, cast_out,
                                                      cast_count);
            launch_head(codes, scales, cast_out, logits, Arm::Staged);
            launch_argmax(logits, out_index, out_value, partial_values,
                          partial_index, Arm::Split);
        });
        cudaFree(hyper_input);
        cudaFree(norm_weight);
        cudaFree(mix_down);
        cudaFree(mix_up);
        cudaFree(mixed);
        cudaFree(scratch);
    }

    cudaFree(codes);
    cudaFree(scales);
    cudaFree(x);
    cudaFree(logits);
    cudaFree(out_index);
    cudaFree(out_value);
    cudaFree(partial_values);
    cudaFree(partial_index);
    cudaFree(cast_out);
    return 0;
}
