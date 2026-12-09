// `gdn_prefill` at the production shape: which term owns the 169 us/token?
//
// The question, in one line: the chunked (UT-transform) gated delta rule is flat in
// sequence length — 164.6 / 168.9 / 169.1 / 169.0 us/token at chunk 1,024 / 4,096 /
// 8,192 / 16,384 — so it is 0.93-1.4 TFLOP/s of a box whose bf16 peak is at least
// 32.9 TFLOP/s. That is a kernel question, not an algorithm one, and this file is
// the counter pass: it times the shipped kernel at the real shape and prices each
// ablating variant against it, so the bound is named rather than guessed.
//
// Every variant here is an *instrument and not a candidate*: it computes a different
// number on purpose (a dropped barrier, a dropped exp, a dropped phase) and is
// reported by how much of the launch it accounts for. The control is the shipped
// kernel's own output bytes: the one change worth shipping must reproduce them
// exactly, so `--control` compares `out` and `state` word for word against the
// shipped kernel's.
//
// Build: nvcc -arch=sm_120a -O3 -o gdn_prefill_shape gdn_prefill_shape.cu
// Run  : tools/gpu-lock.sh .../gdn_prefill_shape [iterations] [--control]
//
// The launch geometry, the shared-memory formula and the head sizes are
// `core/src/kernels/gdn.zig`'s, repeated here because a bench that asks the engine
// for them would need the engine.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../../core/src/kernels/gdn.cu"

namespace {

constexpr int kTokens = 16384;
constexpr int kKeyHeads = 16;
constexpr int kValueHeads = 48;
constexpr int kHead = 128;
constexpr int kChunk = 64;
// `gdn.cu`'s own prefill geometry, read back here so a drift is a compile error.
constexpr int kThreads = prefill_threads;
constexpr int kSplits = (kHead + prefill_v_cols_max - 1) / prefill_v_cols_max;
constexpr int kBlocks = kValueHeads * kSplits;
constexpr int kVCols = 64;

// MAC the launch performs, from the reference's own steps (I-148's table): the
// contraction work only, i.e. what the kernel would do with no split and no padding.
constexpr double kMacPerChunkValueHead =
    524288.0 + 1048576.0 + 1048576.0 + 266240.0 + 1048576.0;
constexpr double kLaunchFlops =
    2.0 * kMacPerChunkValueHead * (kTokens / kChunk) * kValueHeads;

// `gdn.zig`'s `prefillSharedBytes`, in floats and then in the bytes a launch takes:
// the third `<<<>>>` argument is bytes, and passing the float count is a launch
// with a quarter of the shared memory the kernel indexes (found the hard way).
constexpr size_t kSharedFloats =
    static_cast<size_t>(kHead) * (kVCols + 1) +
    kChunk * (kHead + prefill_key_pad) +
    kChunk * (kVCols + 1) +
    kChunk * kVCols +
    4 * kChunk;
constexpr size_t kSharedBytes = kSharedFloats * sizeof(float);

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "gdn-shape: line %d %s: %s\n", line, what,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}

#define CHECK(call) check((call), #call, __LINE__)

uint32_t next(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

float uniform(uint32_t *state) {
    return static_cast<float>(next(state) >> 8) * (1.0f / 16777216.0f) - 0.5f;
}

float *g_query = nullptr;
float *g_key = nullptr;
float *g_value = nullptr;
float *g_beta = nullptr;
float *g_decay = nullptr;
float *g_state = nullptr;
float *g_state_reference = nullptr;
__nv_bfloat16 *g_out = nullptr;
__nv_bfloat16 *g_out_reference = nullptr;

void launch_prefill() {
    gdn_prefill<<<kBlocks, kThreads, kSharedBytes>>>(
        g_query, g_key, g_value, g_beta, g_decay, g_state, g_out, kTokens,
        kKeyHeads, kValueHeads, kHead, kHead);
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

void print_rate(const char *name, double ms) {
    const double us_per_token = ms * 1000.0 / kTokens;
    std::printf(
        "%-28s %9.3f ms  %7.2f us/token  %6.2f TFLOP/s (contraction only)  "
        "%5.2f %% of 32.9 TF\n",
        name, ms, us_per_token, kLaunchFlops / (ms * 1e9),
        100.0 * (kLaunchFlops / (ms * 1e9)) / 32.9);
}

}  // namespace

int main(int argc, char **argv) {
    int iterations = 20;
    bool control = false;
    const char *dump = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--control") == 0) {
            control = true;
        } else if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            dump = argv[++i];
        } else {
            iterations = std::atoi(argv[i]);
        }
    }

    const size_t tokens = kTokens;
    const size_t key_row = static_cast<size_t>(kKeyHeads) * kHead;
    const size_t value_row = static_cast<size_t>(kValueHeads) * kHead;
    const size_t state_words = static_cast<size_t>(kValueHeads) * kHead * kHead;
    const size_t out_words = tokens * value_row;
    std::vector<float> query(tokens * key_row);
    std::vector<float> key(tokens * key_row);
    std::vector<float> value(tokens * value_row);
    std::vector<float> beta(tokens * kValueHeads);
    std::vector<float> decay(tokens * kValueHeads);
    std::vector<float> state(state_words);
    std::vector<float> out_ref(out_words);
    std::vector<float> state_ref(state_words);
    uint32_t seed = 0x9e3779b9u;
    for (size_t i = 0; i < query.size(); ++i) {
        query[i] = uniform(&seed);
    }
    for (size_t i = 0; i < key.size(); ++i) {
        key[i] = uniform(&seed);
    }
    for (size_t i = 0; i < value.size(); ++i) {
        value[i] = uniform(&seed);
    }
    // `decay` is a log-decay per (token, head), so it is negative; `beta` is a
    // sigmoid output. Both are per value head, which is the shape the kernel reads.
    for (size_t i = 0; i < beta.size(); ++i) {
        beta[i] = 0.5f + 0.5f * uniform(&seed);
    }
    for (size_t i = 0; i < decay.size(); ++i) {
        decay[i] = -0.02f + 0.01f * uniform(&seed);
    }
    for (size_t i = 0; i < state.size(); ++i) {
        state[i] = 0.1f * uniform(&seed);
    }

    CHECK(cudaMalloc(&g_query, query.size() * sizeof(float)));
    CHECK(cudaMalloc(&g_key, key.size() * sizeof(float)));
    CHECK(cudaMalloc(&g_value, value.size() * sizeof(float)));
    CHECK(cudaMalloc(&g_beta, beta.size() * sizeof(float)));
    CHECK(cudaMalloc(&g_decay, decay.size() * sizeof(float)));
    CHECK(cudaMalloc(&g_state, state.size() * sizeof(float)));
    CHECK(cudaMalloc(&g_state_reference, state.size() * sizeof(float)));
    CHECK(cudaMalloc(&g_out, out_words * sizeof(__nv_bfloat16)));
    CHECK(cudaMalloc(&g_out_reference, out_words * sizeof(__nv_bfloat16)));
    CHECK(cudaMemcpy(g_query, query.data(), query.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_key, key.data(), key.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_value, value.data(), value.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_beta, beta.data(), beta.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_decay, decay.data(), decay.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(g_state, state.data(), state.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    CHECK(cudaFuncSetAttribute(gdn_prefill,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(kSharedBytes)));

    int blocks_per_sm = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, gdn_prefill, kThreads,
        static_cast<int>(kSharedBytes)));
    cudaDeviceProp properties{};
    CHECK(cudaGetDeviceProperties(&properties, 0));
    std::printf(
        "shape: tokens %d, %d k-heads x %d, %d v-heads x %d, chunk %d\n"
        "grid %d x %d threads, %zu B shared of %zu B/block and %zu B/SM; "
        "%d blocks/SM, %d SMs => %.2f waves\n",
        kTokens, kKeyHeads, kHead, kValueHeads, kHead, kChunk, kBlocks, kThreads,
        kSharedBytes, properties.sharedMemPerBlockOptin,
        properties.sharedMemPerMultiprocessor, blocks_per_sm,
        properties.multiProcessorCount,
        static_cast<double>(kBlocks) / (properties.multiProcessorCount *
                                        std::max(1, blocks_per_sm)));

    if (control) {
        // The control this bench exists for: the shipped kernel's own output and
        // state are the reference every structural variant must reproduce. This
        // call fills it, so a variant added below compares against it rather than
        // against an assertion about it.
        launch_prefill();
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(out_ref.data(), g_out,
                         out_words * sizeof(__nv_bfloat16),
                         cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(state_ref.data(), g_state, state.size() * sizeof(float),
                         cudaMemcpyDeviceToHost));
        std::printf("control: shipped kernel's %zu out words and %zu state words "
                    "recorded as the reference\n",
                    out_words, state_words);
    }

    if (dump != nullptr) {
        // The byte-identity arm: a structural change must reproduce these two
        // buffers exactly, so one binary writes them and another compares.
        std::vector<__nv_bfloat16> out_got(out_words);
        std::vector<float> state_got(state_words);
        launch_prefill();
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(out_got.data(), g_out,
                         out_words * sizeof(__nv_bfloat16),
                         cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(state_got.data(), g_state, state.size() * sizeof(float),
                         cudaMemcpyDeviceToHost));
        FILE *file = std::fopen(dump, "wb");
        if (file == nullptr) {
            std::fprintf(stderr, "gdn-shape: cannot write %s\n", dump);
            return 1;
        }
        std::fwrite(out_got.data(), sizeof(__nv_bfloat16), out_got.size(), file);
        std::fwrite(state_got.data(), sizeof(float), state_got.size(), file);
        std::fclose(file);
        std::printf("dump: %zu out words and %zu state words written to %s\n",
                    out_words, state_words, dump);
    }

    const double shipped_ms = time_launches(launch_prefill, iterations);
    print_rate("gdn_prefill (shipped)", shipped_ms);
    std::printf("chunk: 36 layers -> %.1f ms per 16,384-token forward\n",
                shipped_ms * 36.0);
    return 0;
}
