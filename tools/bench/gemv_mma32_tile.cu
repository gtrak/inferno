// The int8 dense tile's **shape**, priced: what does raising the token/output
// tile buy on `gemv_q8_rows_mma32_batched`, the kernel behind both projection
// regions?
//
// The question this harness answers, stated before it was run: the shipped tile
// is 64 output rows x 64 token rows, i.e. **57 FLOP per byte that has to cross
// L2** (859 GFLOP against 15.10 GB of tile traffic at the qkv shape). Its own
// ledger entry retires it at *1.003x its byte floor*, so the only lever left in
// its traffic is the floor itself, and the floor is a property of the tile:
//
//   weight bytes a launch   = n * k * (m / tile_tokens)
//   plane  bytes a launch   = m * k * (n / tile_rows)
//
// so doubling the token tile halves the weight stream and doubling the row tile
// halves the plane stream. This harness holds the arithmetic, the staging, the
// per-32-block fold and the epilogue fixed and moves only those two numbers -
// which is possible because every output word's summation order (k ascending,
// low half before high, one scaled term per block) is unchanged by the tiling,
// so every arm must be **byte-identical** to the shipped kernel. That identity
// is the gate, not a bound.
//
//   nvcc -arch=sm_120a -gencode arch=compute_120a,code=sm_120a \
//        -D__CUDA_ARCH_SPECIFIC__=1 -O3 -o gemv_mma32_tile gemv_mma32_tile.cu
//   tools/gpu-lock.sh ./gemv_mma32_tile 16384 20
//   tools/gpu-lock.sh ./gemv_mma32_tile 16384 1 --dump /tmp/tile.bf16
//   tools/gpu-lock.sh ./gemv_mma32_pipe base --dump /tmp/ship.bf16
//   cmp /tmp/tile.bf16 /tmp/ship.bf16
//
// Arms (all at k = 2,560, n = 10,240 - the GDN `in_proj_qkv` shape, the one the
// engine launches 432 times a forward):
//   ship     the shipped `gemv_q8_rows_mma32_batched`, out of `gemv.cu`
//   t64r64   this file's copy at the shipped shape; must be byte-identical to
//            `ship`, which is what licenses the other three
//   t128r64  token tile 128 (4 row groups x 2 column groups, 256 threads)
//   t64r128  row tile 128 (2 x 4, 256 threads)
//   t128r128 128 x 128 (4 x 4, 512 threads)
//   t256r64  token tile 256 (8 x 2, 512 threads): the traffic extreme, and the
//            arm that tests whether occupancy or bytes is the binding term

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "/home/gary/dev/inferno/core/src/kernels/gemv.cu"

namespace {

constexpr int kK = 2560;
constexpr int kN = 10240;
constexpr int kMaxTokens = 16384;

constexpr int kRowStride = q8_mma_row;      // 36 B, the shipped stride

/// How the fold converts the int32 block sum: the shipped `__int2float_rn`, an
/// FFMA-folded form (three ops instead of four, and *not* the reference's bits -
/// a KLD arm if it ever ships), or no conversion at all (a term price, wrong by
/// construction).
enum class Fold { Shipped, Fma, NoConvert };
constexpr int kScaleGroup = q8_mma_scale_group;

/// The staged operands and the batched scale plane, sized by the tile.
template <int kMTokens, int kNRows>
struct Tile {
    int8_t activations[kMTokens * kRowStride];
    int8_t weights[kNRows * kRowStride];
    float activation_scales[kScaleGroup][kMTokens];
    float weight_scales[kScaleGroup][kNRows];
    int activation_rows[kMTokens];
};

/// One contraction block of both operands, exactly `q8_mma_data_stage`'s body
/// with the tile's row counts in place of the constants.
template <int kMTokens, int kNRows, int kThreads, int kStride, bool kVector>
__device__ __forceinline__ void tile_stage(
    Tile<kMTokens, kNRows> &tiles, const Q8MmaPlane *__restrict__ plane,
    const int8_t *__restrict__ w, int n, int n0, int k, int block,
    int rows_live) {
    const int thread = static_cast<int>(threadIdx.x);
    const int tile_row = thread / 2;
    const int half = thread % 2;
    const int column_base =
        block * q8_mma_stage_k + half * q8_mma_elements_per_thread;

    if (kMTokens * 2 >= kThreads || thread < kMTokens * 2) {
        const bool live = tile_row < rows_live;
        const uint4 loaded =
            live ? *reinterpret_cast<const uint4 *>(
                       plane->codes +
                       static_cast<long>(tiles.activation_rows[tile_row]) *
                           static_cast<long>(k) +
                       column_base)
                 : make_uint4(0u, 0u, 0u, 0u);
        int *codes = reinterpret_cast<int *>(
            &tiles.activations[tile_row * kStride +
                               half * q8_mma_elements_per_thread]);
        if constexpr (kVector) {
            *reinterpret_cast<int4 *>(codes) =
                make_int4(static_cast<int>(loaded.x), static_cast<int>(loaded.y),
                          static_cast<int>(loaded.z), static_cast<int>(loaded.w));
        } else {
            codes[0] = static_cast<int>(loaded.x);
            codes[1] = static_cast<int>(loaded.y);
            codes[2] = static_cast<int>(loaded.z);
            codes[3] = static_cast<int>(loaded.w);
        }
    }
    if (kNRows * 2 >= kThreads || thread < kNRows * 2) {
        const int output_row = n0 + tile_row;
        const bool live = output_row < n;
        const uint4 packed =
            live ? *reinterpret_cast<const uint4 *>(
                       w + static_cast<long>(output_row) * static_cast<long>(k) +
                       column_base)
                 : make_uint4(0u, 0u, 0u, 0u);
        int *codes = reinterpret_cast<int *>(
            &tiles.weights[tile_row * kStride +
                           half * q8_mma_elements_per_thread]);
        if constexpr (kVector) {
            *reinterpret_cast<int4 *>(codes) =
                make_int4(static_cast<int>(packed.x), static_cast<int>(packed.y),
                          static_cast<int>(packed.z), static_cast<int>(packed.w));
        } else {
            codes[0] = static_cast<int>(packed.x);
            codes[1] = static_cast<int>(packed.y);
            codes[2] = static_cast<int>(packed.z);
            codes[3] = static_cast<int>(packed.w);
        }
    }
}

/// `q8_mma_scale_group_fetch` with the tile's row counts: one row a thread, two
/// 16 B reads a row, so eight blocks of one row's scales are one 32 B sector.
template <int kMTokens, int kNRows>
__device__ __forceinline__ void tile_scale_fetch(
    Tile<kMTokens, kNRows> &tiles, const Q8MmaPlane *__restrict__ plane,
    const float *__restrict__ w_scale, int n, int n0, int k, int group,
    int blocks, int rows_live) {
    const int thread = static_cast<int>(threadIdx.x);
    if (kMTokens + kNRows < static_cast<int>(blockDim.x) &&
        thread >= kMTokens + kNRows) {
        return;
    }
    const bool activation = thread < kMTokens;
    const int row = activation ? thread : thread - kMTokens;
    const int live_rows = activation ? rows_live : (n - n0 < kNRows ? n - n0 : kNRows);
    const bool live = row < live_rows;
    const long source_row =
        static_cast<long>(live ? (activation ? tiles.activation_rows[row] : n0 + row)
                               : 0);
    const float *source =
        (activation ? plane->scales : w_scale) +
        source_row * static_cast<long>(k / q8_block_elems);
    const int stride = activation ? kMTokens : kNRows;
    float *destination = activation ? &tiles.activation_scales[0][row]
                                    : &tiles.weight_scales[0][row];
    const int first = group * kScaleGroup;
    if (live && first + kScaleGroup <= blocks) {
        {
            const uint4 word = *reinterpret_cast<const uint4 *>(source + first);
            destination[0 * stride] = __uint_as_float(word.x);
            destination[1 * stride] = __uint_as_float(word.y);
            destination[2 * stride] = __uint_as_float(word.z);
            destination[3 * stride] = __uint_as_float(word.w);
        }
        {
            const uint4 word =
                *reinterpret_cast<const uint4 *>(source + first + 4);
            destination[4 * stride] = __uint_as_float(word.x);
            destination[5 * stride] = __uint_as_float(word.y);
            destination[6 * stride] = __uint_as_float(word.z);
            destination[7 * stride] = __uint_as_float(word.w);
        }
        return;
    }
#pragma unroll
    for (int index = 0; index < kScaleGroup; ++index) {
        const int block = first + index;
        destination[index * stride] =
            (live && block < blocks) ? source[block] : 0.0f;
    }
}

/// `q8_mma_batch_tile` with the tile's geometry: `q8_mma_tiles` x `q8_mma_tiles`
/// MMA tiles a warp, one instruction a 16-row/8-column tile per 32-element block,
/// the int32 per-block accumulator and the f32 fold in the reference's order.
template <int kMTokens, int kNRows, int kWarps, int kStride = kRowStride,
          bool kVector = false, Fold kFold = Fold::Shipped>
__device__ __forceinline__ void tile_rows(
    const int8_t *__restrict__ w, const float *__restrict__ w_scale,
    const Q8MmaPlane *__restrict__ plane, __nv_bfloat16 *__restrict__ y, int n,
    int k, int m, int y_row_stride) {
    constexpr int kThreads = kWarps * q8_mma_warp_threads;
    static_assert(kStride % 4 == 0, "4 B alignment of a shared row");
    static_assert(!kVector || (kStride % 16 == 0),
                  "a 16 B store needs a 16 B aligned shared row");
    constexpr int kColumnGroups = kNRows / q8_mma_columns_per_warp;
    constexpr int kRowGroups = kMTokens / q8_mma_rows_per_warp;
    static_assert(kRowGroups * kColumnGroups == kWarps,
                  "one warp a 32-row x 32-column tile");
    static_assert(kThreads >= 2 * (kMTokens > kNRows ? kMTokens : kNRows),
                  "one pass stages both operands");
    static_assert(kThreads >= kMTokens + kNRows, "one thread a scale row");

    __shared__ Tile<kMTokens, kNRows> tiles;

    const int lane = static_cast<int>(threadIdx.x) % q8_mma_warp_threads;
    const int warp = static_cast<int>(threadIdx.x) / q8_mma_warp_threads;
    const int group = lane >> 2;
    const int quad = lane & 3;
    const int warp_row = (warp / kColumnGroups) * q8_mma_rows_per_warp;
    const int warp_column = (warp % kColumnGroups) * q8_mma_columns_per_warp;
    const int m0 = static_cast<int>(blockIdx.y) * kMTokens;
    const int n0 = static_cast<int>(blockIdx.x) * kNRows;
    const int rows_live = m - m0 < kMTokens ? m - m0 : kMTokens;
    if (rows_live <= 0) {
        return;
    }

    const int thread = static_cast<int>(threadIdx.x);
    if (thread < kMTokens) {
        int token = m0 + thread;
        if (token >= m) {
            token = m - 1;
        }
        tiles.activation_rows[thread] = token;
    }
    __syncthreads();

    float sums[q8_mma_tiles][q8_mma_tiles][2];
#pragma unroll
    for (int mi = 0; mi < q8_mma_tiles; ++mi) {
#pragma unroll
        for (int ni = 0; ni < q8_mma_tiles; ++ni) {
            sums[mi][ni][0] = 0.0f;
            sums[mi][ni][1] = 0.0f;
        }
    }

    const int blocks = k / q8_mma_stage_k;
    for (int block = 0; block < blocks; ++block) {
        const int slot = block % kScaleGroup;
        if (slot == 0) {
            tile_scale_fetch<kMTokens, kNRows>(tiles, plane, w_scale, n, n0, k,
                                               block / kScaleGroup, blocks,
                                               rows_live);
        }
        tile_stage<kMTokens, kNRows, kThreads, kStride, kVector>(
            tiles, plane, w, n, n0, k, block, rows_live);
        __syncthreads();

        int32_t block_sums[q8_mma_tiles][q8_mma_tiles][2] = {};
        uint32_t a_fragments[q8_mma_wide_tiles][4];
        uint32_t b_fragments[q8_mma_tiles][2];
#pragma unroll
        for (int wi = 0; wi < q8_mma_wide_tiles; ++wi) {
            const int low = (warp_row + wi * q8_mma_wide_rows + group) * kStride;
            const int high = low + q8_mma_m * kStride;
            a_fragments[wi][0] = *reinterpret_cast<const uint32_t *>(
                &tiles.activations[low + quad * 4]);
            a_fragments[wi][1] = *reinterpret_cast<const uint32_t *>(
                &tiles.activations[high + quad * 4]);
            a_fragments[wi][2] = *reinterpret_cast<const uint32_t *>(
                &tiles.activations[low + q8_mma_k + quad * 4]);
            a_fragments[wi][3] = *reinterpret_cast<const uint32_t *>(
                &tiles.activations[high + q8_mma_k + quad * 4]);
        }
#pragma unroll
        for (int ni = 0; ni < q8_mma_tiles; ++ni) {
            const int row = (warp_column + ni * q8_mma_n + group) * kStride;
            b_fragments[ni][0] = *reinterpret_cast<const uint32_t *>(
                &tiles.weights[row + quad * 4]);
            b_fragments[ni][1] = *reinterpret_cast<const uint32_t *>(
                &tiles.weights[row + q8_mma_k + quad * 4]);
        }
#pragma unroll
        for (int wi = 0; wi < q8_mma_wide_tiles; ++wi) {
#pragma unroll
            for (int ni = 0; ni < q8_mma_tiles; ++ni) {
                q8_mma32_step(block_sums[2 * wi][ni][0],
                              block_sums[2 * wi][ni][1],
                              block_sums[2 * wi + 1][ni][0],
                              block_sums[2 * wi + 1][ni][1],
                              a_fragments[wi][0], a_fragments[wi][1],
                              a_fragments[wi][2], a_fragments[wi][3],
                              b_fragments[ni][0], b_fragments[ni][1]);
            }
        }
#pragma unroll
        for (int ni = 0; ni < q8_mma_tiles; ++ni) {
            const int column = warp_column + ni * q8_mma_n + quad * 2;
            const float first = tiles.weight_scales[slot][column];
            const float second = tiles.weight_scales[slot][column + 1];
#pragma unroll
            for (int mi = 0; mi < q8_mma_tiles; ++mi) {
                const float activation_scale =
                    tiles.activation_scales[slot][warp_row + mi * q8_mma_m + group];
                if constexpr (kFold == Fold::Fma) {
                    sums[mi][ni][0] = __fmaf_rn(
                        __int2float_rn(block_sums[mi][ni][0]),
                        __fmul_rn(first, activation_scale), sums[mi][ni][0]);
                    sums[mi][ni][1] = __fmaf_rn(
                        __int2float_rn(block_sums[mi][ni][1]),
                        __fmul_rn(second, activation_scale), sums[mi][ni][1]);
                } else if constexpr (kFold == Fold::NoConvert) {
                    sums[mi][ni][0] = __fadd_rn(
                        sums[mi][ni][0],
                        __fmul_rn(__int_as_float(block_sums[mi][ni][0]),
                                  __fmul_rn(first, activation_scale)));
                    sums[mi][ni][1] = __fadd_rn(
                        sums[mi][ni][1],
                        __fmul_rn(__int_as_float(block_sums[mi][ni][1]),
                                  __fmul_rn(second, activation_scale)));
                } else {
                    sums[mi][ni][0] = __fadd_rn(
                        sums[mi][ni][0],
                        __fmul_rn(__int2float_rn(block_sums[mi][ni][0]),
                                  __fmul_rn(first, activation_scale)));
                    sums[mi][ni][1] = __fadd_rn(
                        sums[mi][ni][1],
                        __fmul_rn(__int2float_rn(block_sums[mi][ni][1]),
                                  __fmul_rn(second, activation_scale)));
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < q8_mma_tiles; ++mi) {
        const int token = m0 + warp_row + mi * q8_mma_m + group;
        if (token < m) {
            __nv_bfloat16 *destination =
                y + static_cast<long>(token) * static_cast<long>(y_row_stride) +
                n0 + warp_column;
#pragma unroll
            for (int ni = 0; ni < q8_mma_tiles; ++ni) {
                const int column = ni * q8_mma_n + quad * 2;
                destination[column] = __float2bfloat16(sums[mi][ni][0]);
                destination[column + 1] = __float2bfloat16(sums[mi][ni][1]);
            }
        }
    }
}

template <int kMTokens, int kNRows, int kWarps, int kMinBlocks,
          int kStride = kRowStride, bool kVector = false,
          Fold kFold = Fold::Shipped>
__global__ void __launch_bounds__(kWarps * q8_mma_warp_threads, kMinBlocks)
tile_kernel(const int8_t *__restrict__ w, const float *__restrict__ w_scale,
            const int8_t *__restrict__ plane, const float *__restrict__ plane_scale,
            __nv_bfloat16 *__restrict__ y, int n, int k, int m) {
    const Q8MmaPlane source{plane, plane_scale};
    tile_rows<kMTokens, kNRows, kWarps, kStride, kVector, kFold>(
        w, w_scale, &source, y, n, k, m, n);
}

int8_t *g_w = nullptr;
float *g_w_scale = nullptr;
int8_t *g_plane = nullptr;
float *g_plane_scale = nullptr;
__nv_bfloat16 *g_y = nullptr;
int g_tokens = kMaxTokens;

struct Arm {
    const char *name;
    int tokens;
    int rows;
    int warps;
};

constexpr Arm kArms[] = {
    {"t64r64", 64, 64, 4},
    {"t128r64", 128, 64, 8},
    {"t64r128", 64, 128, 8},
    {"t128r128", 128, 128, 16},
    {"t256r64", 256, 64, 16},
    {"sts128", 64, 64, 4},
    {"foldfma", 64, 64, 4},
    {"noi2f", 64, 64, 4},
};
constexpr int kArmCount = static_cast<int>(sizeof(kArms) / sizeof(kArms[0]));

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "tile: line %d %s: %s\n", line, what,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}

#define CHECK(call) check((call), #call, __LINE__)

using Launcher = void (*)(int n, int k, int m);

template <int kMTokens, int kNRows, int kWarps, int kMinBlocks,
          int kStride = kRowStride, bool kVector = false,
          Fold kFold = Fold::Shipped>
void launch_tile(int n, int k, int m) {
    const dim3 grid(n / kNRows, (m + kMTokens - 1) / kMTokens, 1);
    tile_kernel<kMTokens, kNRows, kWarps, kMinBlocks, kStride, kVector, kFold>
        <<<grid, kWarps * q8_mma_warp_threads>>>(
        g_w, g_w_scale, g_plane, g_plane_scale, g_y, n, k, m);
}

void launch_ship(int n, int k, int m) {
    const dim3 grid(n / q8_mma_rows, m / q8_mma_tokens, 1);
    gemv_q8_rows_mma32_batched<<<grid, q8_mma_threads>>>(
        g_w, g_w_scale, g_plane, g_plane_scale, g_y, n, k, m, nullptr, nullptr, n);
}

Launcher launcher_for(int arm) {
    switch (arm) {
        case 0: return launch_tile<64, 64, 4, 6>;
        case 1: return launch_tile<128, 64, 8, 3>;
        case 2: return launch_tile<64, 128, 8, 3>;
        case 3: return launch_tile<128, 128, 16, 1>;
        case 4: return launch_tile<256, 64, 16, 1>;
        case 5: return launch_tile<64, 64, 4, 7, 48, true>;
        case 6: return launch_tile<64, 64, 4, 7, kRowStride, false, Fold::Fma>;
        case 7: return launch_tile<64, 64, 4, 7, kRowStride, false, Fold::NoConvert>;
        default: return launch_ship;
    }
}

template <typename Kernel>
void report(const char *name, Kernel kernel, int threads, int tokens, int rows) {
    cudaFuncAttributes attributes{};
    CHECK(cudaFuncGetAttributes(&attributes, kernel));
    int blocks = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, 0));
    const double weight_gb =
        static_cast<double>(kN) * kK * (g_tokens / static_cast<double>(tokens));
    const double plane_gb =
        static_cast<double>(g_tokens) * kK * (kN / static_cast<double>(rows));
    const double scale_gb =
        static_cast<double>(kN / rows) * (g_tokens / static_cast<double>(tokens)) *
        (tokens + rows) * (kK / q8_block_elems) * 4.0;
    std::printf(
        "%-9s tile %dx%d, %d threads, regs %d, smem %zu B, %d blocks/SM "
        "(%d warps of 48), traffic %.2f GB (w %.2f + plane %.2f + scale %.2f), %s\n",
        name, tokens, rows, threads, attributes.numRegs,
        attributes.sharedSizeBytes, blocks, blocks * (threads / 32), 
        (weight_gb + plane_gb + scale_gb) / 1e9, weight_gb / 1e9, plane_gb / 1e9,
        scale_gb / 1e9, attributes.localSizeBytes ? "SPILLS" : "no local");
}

}  // namespace

int main(int argc, char **argv) {
    int iterations = 20;
    int arms = -1;
    const char *dump = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            dump = argv[++i];
        } else if (std::strcmp(argv[i], "ship") == 0) {
            arms = -1;
        } else if (std::strcmp(argv[i], "all") == 0) {
            arms = -1;
        } else if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            g_tokens = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--iterations") == 0 && i + 1 < argc) {
            iterations = std::atoi(argv[++i]);
        } else {
            bool matched = false;
            for (int arm = 0; arm < kArmCount; ++arm) {
                if (std::strcmp(argv[i], kArms[arm].name) == 0) {
                    arms = arm;
                    matched = true;
                }
            }
            if (!matched) {
                std::fprintf(stderr, "tile: unknown argument %s\n", argv[i]);
                return 2;
            }
        }
    }

    const size_t w_scale_words = static_cast<size_t>(kN) * (kK / q8_block_elems);
    const size_t plane_scale_words =
        static_cast<size_t>(kMaxTokens) * (kK / q8_block_elems);
    CHECK(cudaMalloc(&g_w, static_cast<size_t>(kN) * kK));
    CHECK(cudaMalloc(&g_w_scale, w_scale_words * sizeof(float)));
    CHECK(cudaMalloc(&g_plane, static_cast<size_t>(kMaxTokens) * kK));
    CHECK(cudaMalloc(&g_plane_scale, plane_scale_words * sizeof(float)));
    CHECK(cudaMalloc(&g_y, static_cast<size_t>(kMaxTokens) * kN * sizeof(__nv_bfloat16)));

    // The generator `gemv_mma32_pipe.cu` and `gemv_qkv_shape.cu` use, so every
    // arm sees the same non-uniform codes and scales.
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
        for (auto &value : w_scale_host) {
            value = 0.01f + 0.001f * next();
        }
        for (auto &value : plane_scale_host) {
            value = 0.02f + 0.001f * next();
        }
        std::vector<int8_t> w_host(static_cast<size_t>(kN) * kK);
        std::vector<int8_t> plane_host(static_cast<size_t>(kMaxTokens) * kK);
        for (auto &value : w_host) {
            value = static_cast<int8_t>(static_cast<int>(next() * 200.0f));
        }
        for (auto &value : plane_host) {
            value = static_cast<int8_t>(static_cast<int>(next() * 200.0f));
        }
        CHECK(cudaMemcpy(g_w_scale, w_scale_host.data(),
                         w_scale_words * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(g_plane_scale, plane_scale_host.data(),
                         plane_scale_words * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(g_w, w_host.data(), w_host.size(), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(g_plane, plane_host.data(), plane_host.size(),
                         cudaMemcpyHostToDevice));
    }

    std::printf("shape: k %d, n %d, tokens %d\n", kK, kN, g_tokens);
    report("ship", gemv_q8_rows_mma32_batched, q8_mma_threads, 64, 64);
    for (int arm = 0; arm < kArmCount; ++arm) {
        const Arm &entry = kArms[arm];
        const int threads = entry.warps * 32;
        switch (arm) {
            case 0: report(entry.name, tile_kernel<64, 64, 4, 6>, threads, 64, 64); break;
            case 1: report(entry.name, tile_kernel<128, 64, 8, 3>, threads, 128, 64); break;
            case 2: report(entry.name, tile_kernel<64, 128, 8, 3>, threads, 64, 128); break;
            case 3: report(entry.name, tile_kernel<128, 128, 16, 1>, threads, 128, 128); break;
            case 4: report(entry.name, tile_kernel<256, 64, 16, 1>, threads, 256, 64); break;
            case 5: report(entry.name, tile_kernel<64, 64, 4, 7, 48, true>, threads, 64, 64); break;
            case 6: report(entry.name, tile_kernel<64, 64, 4, 7, kRowStride, false, Fold::Fma>, threads, 64, 64); break;
            case 7: report(entry.name, tile_kernel<64, 64, 4, 7, kRowStride, false, Fold::NoConvert>, threads, 64, 64); break;
            default: break;
        }
    }

    cudaEvent_t start{}, stop{};
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    const double gflop = 2.0 * static_cast<double>(kN) * kK * g_tokens / 1e9;
    for (int arm = -1; arm < kArmCount; ++arm) {
        Launcher launcher = launcher_for(arm);
        const char *name = arm < 0 ? "ship" : kArms[arm].name;
        for (int warm = 0; warm < 3; ++warm) {
            launcher(kN, kK, g_tokens);
        }
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaEventRecord(start));
        for (int iteration = 0; iteration < iterations; ++iteration) {
            launcher(kN, kK, g_tokens);
        }
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        const double each = ms / iterations;
        std::printf("%-9s %8.3f ms  %7.2f TFLOP/s  %5.1f %%%% of 219.37  (%d "
                    "iterations)\n",
                    name, each, gflop / each, 100.0 * (gflop / each) / 219.37,
                    iterations);
    }

    if (dump != nullptr) {
        CHECK(cudaMemset(g_y, 0, static_cast<size_t>(kMaxTokens) * kN * sizeof(__nv_bfloat16)));
        launcher_for(arms)(kN, kK, g_tokens);
        CHECK(cudaDeviceSynchronize());
        const size_t words = static_cast<size_t>(g_tokens) * kN;
        std::vector<__nv_bfloat16> got(words);
        CHECK(cudaMemcpy(got.data(), g_y, words * sizeof(__nv_bfloat16),
                         cudaMemcpyDeviceToHost));
        FILE *file = std::fopen(dump, "wb");
        if (file == nullptr) {
            std::fprintf(stderr, "tile: cannot write %s\n", dump);
            return 1;
        }
        std::fwrite(got.data(), sizeof(__nv_bfloat16), words, file);
        std::fclose(file);
        std::printf("dumped %zu bf16 words to %s\n", words, dump);
    }
    return 0;
}
