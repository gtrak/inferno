// Where `moe_gather_frag` and `moe_quantize_gathered_f32` disagree, decoded.
//
// The gather must leave the quantiser's fragment byte for byte (it moves words
// and touches no value), and `moe.zig`'s identity test asserts exactly that. When
// it fails, the index is the only thing that can be wrong, so this prints the
// first differences as `(row tile, k window, term, lane, reg)` -> `(row, k block)`
// beside the source coordinate the gather would have read.
//
// Build: nvcc -gencode arch=compute_120a,code=sm_120a -O3 -std=c++17 \
//            -o /tmp/moe-gather-check tools/bench/moe_gather_check.cu
// Run  : tools/gpu-lock.sh /tmp/moe-gather-check

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#include "../../core/src/kernels/moe.cu"

namespace {

constexpr int kHidden = 2560;
constexpr int kTokens = 64;
constexpr int kTerms = 2;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "moe-gather-check: line %d %s: %s\n", line, what,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}

#define CHECK(call) check((call), #call, __LINE__)

template <typename T>
T *deviceElements(size_t elements) {
    void *pointer = nullptr;
    CHECK(cudaMalloc(&pointer, elements * sizeof(T)));
    CHECK(cudaMemset(pointer, 0, elements * sizeof(T)));
    return static_cast<T *>(pointer);
}

uint32_t next(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

}  // namespace

int main() {
    const int tiles = kTokens / omma_m;
    const int k_tiles = kHidden / omma_k;
    const size_t frag_words =
        static_cast<size_t>(tiles) * k_tiles * warp_size * omma_a_words * kTerms;
    const size_t scale_words =
        static_cast<size_t>(tiles) * k_tiles * warp_size * kTerms;

    uint32_t state = 0x9e3779b9u;
    std::vector<float> host(static_cast<size_t>(kTokens) * kHidden);
    for (float &value : host) {
        value = static_cast<float>(static_cast<int>(next(&state) % 2001) - 1000) /
                1000.f;
    }
    float *activation = deviceElements<float>(host.size());
    CHECK(cudaMemcpy(activation, host.data(), host.size() * sizeof(float),
                     cudaMemcpyHostToDevice));

    std::vector<uint32_t> identity(kTokens);
    std::vector<uint32_t> gathered(kTokens);
    for (int row = 0; row < kTokens; ++row) {
        identity[row] = static_cast<uint32_t>(row);
        gathered[row] = static_cast<uint32_t>((7 * row + 3) % kTokens);
    }
    uint32_t *identity_index = deviceElements<uint32_t>(kTokens);
    uint32_t *gathered_index = deviceElements<uint32_t>(kTokens);
    CHECK(cudaMemcpy(identity_index, identity.data(),
                     kTokens * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(gathered_index, gathered.data(),
                     kTokens * sizeof(uint32_t), cudaMemcpyHostToDevice));

    uint32_t *token_frag = deviceElements<uint32_t>(frag_words);
    uint32_t *token_scale = deviceElements<uint32_t>(scale_words);
    uint32_t *direct_frag = deviceElements<uint32_t>(frag_words);
    uint32_t *direct_scale = deviceElements<uint32_t>(scale_words);
    uint32_t *moved_frag = deviceElements<uint32_t>(frag_words);
    uint32_t *moved_scale = deviceElements<uint32_t>(scale_words);

    moe_quantize_gathered_f32<<<dim3(k_tiles, tiles), warp_size>>>(
        activation, identity_index, kHidden, token_frag, token_scale, kTerms);
    moe_quantize_gathered_f32<<<dim3(k_tiles, tiles), warp_size>>>(
        activation, gathered_index, kHidden, direct_frag, direct_scale, kTerms);
    moe_gather_frag<<<dim3(k_tiles, tiles), warp_size>>>(
        token_frag, token_scale, gathered_index, kHidden, kTerms, moved_frag,
        moved_scale);
    CHECK(cudaDeviceSynchronize());

    std::vector<uint32_t> direct(frag_words), moved(frag_words);
    std::vector<uint32_t> direct_scales(scale_words), moved_scales(scale_words);
    CHECK(cudaMemcpy(direct.data(), direct_frag, frag_words * 4,
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(moved.data(), moved_frag, frag_words * 4,
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(direct_scales.data(), direct_scale, scale_words * 4,
                     cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(moved_scales.data(), moved_scale, scale_words * 4,
                     cudaMemcpyDeviceToHost));

    size_t words_differ = 0;
    size_t scales_differ = 0;
    int shown = 0;
    for (size_t index = 0; index < frag_words; ++index) {
        if (direct[index] == moved[index]) {
            continue;
        }
        words_differ += 1;
        if (shown < 8) {
            const size_t tile_term = index / (warp_size * omma_a_words);
            const size_t within = index % (warp_size * omma_a_words);
            const size_t lane = within / omma_a_words;
            const size_t reg = within % omma_a_words;
            const size_t m_tile = tile_term / (k_tiles * kTerms);
            const size_t window = tile_term % (k_tiles * kTerms);
            const size_t row = m_tile * omma_m + lane / 4 + 8 * (reg % 2);
            const int k_block_pair = static_cast<int>((lane % 4) / 2);
            const size_t k_block =
                static_cast<size_t>(((reg / 2) * 2 + k_block_pair) % 4);
            std::printf(
                "    word %zu: tile %zu k_window %zu lane %zu reg %zu -> row %zu"
                " token %u k_block %zu (direct 0x%08x, moved 0x%08x)\n",
                index, m_tile, window, lane, reg, row, gathered[row], k_block,
                direct[index], moved[index]);
            shown += 1;
        }
    }
    for (size_t index = 0; index < scale_words; ++index) {
        if (direct_scales[index] == moved_scales[index]) {
            continue;
        }
        scales_differ += 1;
        if (shown < 12) {
            std::printf("    scale %zu: (direct 0x%08x, moved 0x%08x)\n", index,
                        direct_scales[index], moved_scales[index]);
            shown += 1;
        }
    }
    std::printf("  %zu of %zu words, %zu of %zu scales differ\n", words_differ,
                frag_words, scales_differ, scale_words);
    return words_differ == 0 && scales_differ == 0 ? 0 : 1;
}
