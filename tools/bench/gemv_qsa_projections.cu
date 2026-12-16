// The QSA `q_proj` at the shape the engine launches it: is **48 narrow launches**
// the term, or is the tile's own rate?
//
// `projectQHeads` splits the checkpoint's interleaved `[(query, gate) per head]`
// `q_proj` into 24 heads x 2 halves and issues one
// `gemv_q8_rows_mma32_batched_f32x` launch each - `n` 256, `k` 2,560, one
// forward slice of tokens. At the engine's walk 2,048 that is a grid of
// **4 x 32 = 128 blocks**, over 36 SMs at a 7-block/SM limit: 3.6 blocks a SM
// against a floor of 7, so a little over half the SM's block slots are empty
// and every one of the 48 launches pays it. The family is 51 launches at 197 us
// = 150.8 ms of rank 0's 16,384-token forward.
//
// This harness holds the arithmetic fixed and moves **only the launch
// granularity**:
//
//   ship   the engine's form: 24 heads x 2 launches, weight block interleaved,
//          destination the `[tokens][width]` accumulator's head block
//          (`y_row_stride` 6,144, `y_first` head x 256)
//   wide   one launch over the whole 12,288-row matrix into one contiguous
//          `[tokens][12,288]` destination: the same blocks, the same traffic,
//          the same MMA order, but **192 x 32 = 6,144 blocks** in one grid
//
// `wide` is a *pricing* arm, not a candidate: its destination layout is not the
// engine's (that is what `qsplit` below is for). Every arm computes the same
// set of products, so a per-head comparison of `ship` against `wide` is a
// comparison of one kernel's answer with itself at two grid shapes.
//
//   nvcc -arch=sm_120a -gencode arch=compute_120a,code=sm_120a \
//        -D__CUDA_ARCH_SPECIFIC__=1 -O3 -o gemv_qsa_projections \
//        gemv_qsa_projections.cu
//   tools/gpu-lock.sh ./gemv_qsa_projections 20
//   tools/gpu-lock.sh ./gemv_qsa_projections 1 --dump /tmp/qsa-ship.bin

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "/home/gary/dev/inferno/core/src/kernels/gemv.cu"

namespace {

constexpr int kK = 2560;          // hidden_size
constexpr int kHeads = 24;        // num_attention_heads
constexpr int kHeadDim = 256;     // head_dim
constexpr int kWidth = kHeads * kHeadDim;   // 6,144: the accumulator's row
constexpr int kN = 2 * kWidth;    // 12,288: q_proj rows
int kTokens = 2048;               // the engine's walk (argv)

int8_t *g_w = nullptr;
float *g_w_scale = nullptr;
int8_t *g_plane = nullptr;
float *g_plane_scale = nullptr;
float *g_query = nullptr;
float *g_gate = nullptr;
float *g_wide = nullptr;
int8_t *g_w_packed = nullptr;
float *g_w_scale_packed = nullptr;

void launch_ship() {
    for (int head = 0; head < kHeads; ++head) {
        for (int half = 0; half < 2; ++half) {
            const int row0 = head * 2 * kHeadDim + half * kHeadDim;
            float *destination = half == 0 ? g_query : g_gate;
            gemv_q8_rows_mma32_batched_f32x<<<
                dim3(kHeadDim / q8_mma_rows, kTokens / q8_mma_tokens, 1),
                q8_mma_threads>>>(
                g_w + static_cast<long>(row0) * kK,
                g_w_scale + static_cast<long>(row0) * (kK / q8_block_elems),
                g_plane, g_plane_scale, destination, kHeadDim, kK, kTokens,
                nullptr, nullptr, kWidth, head * kHeadDim);
        }
    }
}

// The engine's 24 head-halves in one launch: `n` 512 = two heads' same-half
// rows, contiguous in the **packed** weight order (all queries, then all gates),
// destination one launch's slice of a `[tokens][12288]` accumulator. The same
// blocks, the same traffic, the same MMA order as `ship`; only the grid moves.
template <int kBlocks>
void launch_grouped() {
    constexpr int kRows = kBlocks * q8_mma_rows;   // packed output rows a launch
    for (int start = 0; start < kN; start += kRows) {
        gemv_q8_rows_mma32_batched_f32x<<<
            dim3(kRows / q8_mma_rows, kTokens / q8_mma_tokens, 1),
            q8_mma_threads>>>(
            g_w_packed + static_cast<long>(start) * kK,
            g_w_scale_packed + static_cast<long>(start) * (kK / q8_block_elems),
            g_plane, g_plane_scale, g_wide + start, kRows, kK, kTokens, nullptr,
            nullptr, kN, 0);
    }
}

void launch_pair() { launch_grouped<8>(); }
void launch_quad() { launch_grouped<16>(); }
void launch_oct() { launch_grouped<32>(); }

void launch_wide() {
    gemv_q8_rows_mma32_batched_f32x<<<
        dim3(kN / q8_mma_rows, kTokens / q8_mma_tokens, 1), q8_mma_threads>>>(
        g_w, g_w_scale, g_plane, g_plane_scale, g_wide, kN, kK, kTokens,
        nullptr, nullptr, kN, 0);
}

}  // namespace

int main(int argc, char **argv) {
    int iterations = 20;
    const char *dump = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            dump = argv[++i];
        } else if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            kTokens = std::atoi(argv[++i]);
        } else if (argv[i][0] != '-') {
            iterations = std::atoi(argv[i]);
        }
    }

    const size_t w_scale_words = static_cast<size_t>(kN) * (kK / q8_block_elems);
    const size_t plane_scale_words =
        static_cast<size_t>(kTokens) * (kK / q8_block_elems);
    cudaMalloc(&g_w, static_cast<size_t>(kN) * kK);
    cudaMalloc(&g_w_scale, w_scale_words * sizeof(float));
    cudaMalloc(&g_plane, static_cast<size_t>(kTokens) * kK);
    cudaMalloc(&g_plane_scale, plane_scale_words * sizeof(float));
    cudaMalloc(&g_query, static_cast<size_t>(kTokens) * kWidth * sizeof(float));
    cudaMalloc(&g_gate, static_cast<size_t>(kTokens) * kWidth * sizeof(float));
    cudaMalloc(&g_wide, static_cast<size_t>(kTokens) * kN * sizeof(float));
    cudaMalloc(&g_w_packed, static_cast<size_t>(kN) * kK);
    cudaMalloc(&g_w_scale_packed, w_scale_words * sizeof(float));

    uint32_t seed = 0x9e3779b9u;
    auto next = [&seed]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return static_cast<float>(seed >> 8) * (1.0f / 16777216.0f) - 0.5f;
    };
    {
        std::vector<float> w_scale_host(w_scale_words);
        std::vector<float> plane_scale_host(plane_scale_words);
        for (auto &value : w_scale_host) value = 0.01f + 0.001f * next();
        for (auto &value : plane_scale_host) value = 0.02f + 0.001f * next();
        std::vector<int8_t> w_host(static_cast<size_t>(kN) * kK);
        std::vector<int8_t> plane_host(static_cast<size_t>(kTokens) * kK);
        for (auto &value : w_host)
            value = static_cast<int8_t>(static_cast<int>(next() * 200.0f));
        for (auto &value : plane_host)
            value = static_cast<int8_t>(static_cast<int>(next() *200.0f));
        cudaMemcpy(g_w_scale, w_scale_host.data(),
                   w_scale_words * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(g_plane_scale, plane_scale_host.data(),
                   plane_scale_words * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(g_w, w_host.data(), w_host.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(g_plane, plane_host.data(), plane_host.size(),
                   cudaMemcpyHostToDevice);
        // Packed order: all 24 heads' query blocks, then all 24 gates'.
        std::vector<int8_t> packed(static_cast<size_t>(kN) * kK);
        std::vector<float> packed_scale(w_scale_words);
        for (int row = 0; row < kN; ++row) {
            const int half = row / kWidth;
            const int head = (row % kWidth) / kHeadDim;
            const int within = row % kHeadDim;
            const int source = head * 2 * kHeadDim + half * kHeadDim + within;
            std::memcpy(&packed[static_cast<size_t>(row) * kK],
                        &w_host[static_cast<size_t>(source) * kK], kK);
            std::memcpy(&packed_scale[static_cast<size_t>(row) * (kK / q8_block_elems)],
                        &w_scale_host[static_cast<size_t>(source) * (kK / q8_block_elems)],
                        (kK / q8_block_elems) * sizeof(float));
        }
        cudaMemcpy(g_w_packed, packed.data(), packed.size(),
                   cudaMemcpyHostToDevice);
        cudaMemcpy(g_w_scale_packed, packed_scale.data(),
                   packed_scale.size() * sizeof(float), cudaMemcpyHostToDevice);
    }

    cudaFuncAttributes attributes{};
    cudaFuncGetAttributes(&attributes, gemv_q8_rows_mma32_batched_f32x);
    int blocks = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, gemv_q8_rows_mma32_batched_f32x, q8_mma_threads, 0);
    std::printf(
        "shape: k %d, n %d (48 blocks of %d), tokens %d; regs %d, smem %zu B, "
        "%d blocks/SM\n",
        kK, kN, kHeadDim, kTokens, attributes.numRegs,
        attributes.sharedSizeBytes, blocks);
    std::printf("grid: ship %d x %d = %d blocks a launch; wide %d x %d = %d\n",
                kHeadDim / q8_mma_rows, kTokens / q8_mma_tokens,
                (kHeadDim / q8_mma_rows) * (kTokens / q8_mma_tokens),
                kN / q8_mma_rows, kTokens / q8_mma_tokens,
                (kN / q8_mma_rows) * (kTokens / q8_mma_tokens));

    const double gflop = 2.0 * static_cast<double>(kN) * kK * kTokens / 1e9;
    cudaEvent_t start{}, stop{};
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    void (*launchers[5])() = {launch_ship, launch_pair, launch_quad, launch_oct,
                              launch_wide};
    const char *names[5] = {"ship", "pair", "quad", "oct", "wide"};
    for (int arm = 0; arm < 5; ++arm) {
        for (int warm = 0; warm < 3; ++warm) launchers[arm]();
        cudaDeviceSynchronize();
        cudaEventRecord(start);
        for (int iteration = 0; iteration < iterations; ++iteration) {
            launchers[arm]();
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        const double each = ms / iterations;
        std::printf("%-6s %8.3f ms  %7.2f TFLOP/s  %5.1f %% of 219.37  grid %d\n",
                    names[arm], each, gflop / each,
                    100.0 * (gflop / each) / 219.37,
                    arm == 0 ? (kHeadDim / q8_mma_rows) * (kTokens / q8_mma_tokens)
                             : (1 << arm) * (kTokens / q8_mma_tokens));
    }

    if (dump != nullptr) {
        cudaMemset(g_query, 0, static_cast<size_t>(kTokens) * kWidth * sizeof(float));
        cudaMemset(g_gate, 0, static_cast<size_t>(kTokens) * kWidth * sizeof(float));
        cudaMemset(g_wide, 0, static_cast<size_t>(kTokens) * kN * sizeof(float));
        launch_ship();
        launch_wide();
        cudaDeviceSynchronize();
        const size_t words = static_cast<size_t>(kTokens) * kWidth;
        std::vector<float> query(words), gate(words), wide(words * 2);
        cudaMemcpy(query.data(), g_query, words * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(gate.data(), g_gate, words * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(wide.data(), g_wide, words * 2 * sizeof(float),
                   cudaMemcpyDeviceToHost);
        size_t differ = 0;
        for (int token = 0; token < kTokens; ++token) {
            for (int column = 0; column < kWidth; ++column) {
                const int head = column / kHeadDim;
                const int within = column % kHeadDim;
                const size_t at = static_cast<size_t>(token) * kWidth + column;
                const size_t wide_at = static_cast<size_t>(token) * kN +
                                       head * 2 * kHeadDim + within;
                if (std::memcmp(&query[at], &wide[wide_at], sizeof(float)) != 0)
                    ++differ;
                if (std::memcmp(&gate[at], &wide[wide_at + kHeadDim],
                                sizeof(float)) != 0)
                    ++differ;
            }
        }
        std::printf("%s: %zu of %zu words differ between ship and wide\n",
                    differ == 0 ? "identical" : "DIFFER", differ, words * 2);
    }
    return 0;
}
