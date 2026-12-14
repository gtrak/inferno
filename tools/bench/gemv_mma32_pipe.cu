// `gemv_q8_rows_mma32_staged` at the GDN `in_proj_qkv` shape (k 2,560, n 10,240,
// 16,384 token rows): what owns the **83 %** of its instruction's throughput it
// does not use?
//
// The launch measures **22.99 ms = 37.4 TF = 16.9 % of the 220.72 TF** that
// `mma.sync.m16n8k32.s8.s8.s32` is priced at
// (`.agents/tasks/experiment-0-mma-family-rate.md`), so the pipe is idle and no
// datatype change is the lever (ledger `f494ffd`). This harness is the
// decomposition, and it runs the **shipped** structure - plain staging, one
// barrier a stage, the `q8_mma_row` 36-byte stride - so every arm below differs
// from `ship` in exactly one term (rule 17).
//
//   base     the shipped `gemv_q8_rows_mma32_staged`, called out of `gemv.cu`
//   ship     this file's copy of the shipped body; must be **byte-identical** to
//            `base`, which is what licenses every other arm
//   hoist    `ship` with the four activation scales a lane needs held in
//            registers instead of re-read from shared inside the `ni` loop
//            (16 `LDS` a stage a warp -> 4). Not an ablation: candidates.
//   nostage  `ship` with the stage copy done once instead of 80 times - prices
//            the global -> shared path whole
//   nomma    `ship` with the MMA issue replaced by an XOR that still consumes
//            both fragments - prices the tensor pipe
//   nofold   `ship` with the scale fold cut to `cvt + add` (the two `fmul`s
//            gone) - prices the per-32-block rescale
//
// `nostage`/`nomma`/`nofold` compute a wrong answer on purpose: they price a
// term and are not candidates. `--dump` plus `cmp` is the byte gate.
//
// Two arms already run and refuted, kept here because they cost a night to
// re-derive otherwise:
//   * a two-buffer `cp.async` prefetch of the next stage, which is the standard
//     answer to "the loop is synchronous", is **+22 % SLOWER** (28.09 against
//     22.99 ms) and the prefetch itself is worth **+1 %** over the same tile with
//     one buffer (28.36 -> 28.09). The stage's round trip is **not** the exposed
//     term, so the loop being synchronous is a red herring on this kernel.
//   * `mul.rn.f32x2` / `add.rn.f32x2` assemble but ptxas lowers them to two
//     scalar `FMUL`/`FADD`, so the epilogue cannot be halved by packed f32.
//
//   nvcc -arch=sm_120a -gencode arch=compute_120a,code=sm_120a \
//        -D__CUDA_ARCH_SPECIFIC__=1 -O3 -o gemv_mma32_pipe gemv_mma32_pipe.cu
//   tools/gpu-lock.sh ./gemv_mma32_pipe ship 20
//   tools/gpu-lock.sh ./gemv_mma32_pipe base --dump /tmp/a.bf16
//   tools/gpu-lock.sh ./gemv_mma32_pipe ship --dump /tmp/b.bf16 && cmp /tmp/a.bf16 /tmp/b.bf16
//
// `ncu` is unavailable on this box (`ERR_NVGPUCTRPERM`), which is why this is an
// ablation harness and not a counter run.

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "/home/gary/dev/inferno/core/src/kernels/gemv.cu"

namespace {

constexpr int kTokens = 16384;
constexpr int kK = 2560;
constexpr int kN = 10240;

// The term this arm compiles out.
enum class Term { None, Hoist, NoStage, NoMma, NoFold, NoLoad, NoStore };

// `q8_mma_plane_stage` with two of its three parts switchable, so the 15.4 ms
// the stage costs decomposes: `NoLoad` keeps the addresses and the eight shared
// stores and drops the two global reads, `NoStore` keeps the reads (folded into
// `keep`, so they are not dead) and drops the stores.
template <Term term>
__device__ __forceinline__ void q8_abl_stage(
    Q8MmaTiles &tiles, const Q8MmaPlane *__restrict__ plane,
    const int *__restrict__ rows, int rows_live, const int8_t *__restrict__ w,
    const float *__restrict__ w_scale, int n, int n0, int k, int block,
    unsigned &keep) {
    const int thread = static_cast<int>(threadIdx.x);
    const int tile_row = thread / 2;
    const int half = thread % 2;
    const int column_base =
        block * q8_mma_stage_k + half * q8_mma_elements_per_thread;

    const bool live = tile_row < rows_live;
    const long source_row = static_cast<long>(live ? rows[tile_row] : 0);
    uint4 loaded = make_uint4(0u, 0u, 0u, 0u);
    float activation_scale = 0.0f;
    if (term == Term::NoLoad) {
        loaded = make_uint4(static_cast<unsigned>(thread),
                            static_cast<unsigned>(block),
                            static_cast<unsigned>(tile_row),
                            static_cast<unsigned>(half));
        activation_scale = static_cast<float>(block) * 1e-3f;
    } else {
        if (live) {
            loaded = *reinterpret_cast<const uint4 *>(
                plane->codes + source_row * static_cast<long>(k) + column_base);
            activation_scale =
                plane->scales[source_row *
                                  static_cast<long>(k / q8_block_elems) +
                              block];
        }
    }
    int *codes = reinterpret_cast<int *>(
        &tiles.activations[tile_row * q8_mma_row +
                           half * q8_mma_elements_per_thread]);
    if (term == Term::NoStore) {
        keep ^= loaded.x ^ loaded.y ^ loaded.z ^ loaded.w;
        keep ^= __float_as_uint(activation_scale);
    } else {
        codes[0] = static_cast<int>(loaded.x);
        codes[1] = static_cast<int>(loaded.y);
        codes[2] = static_cast<int>(loaded.z);
        codes[3] = static_cast<int>(loaded.w);
        if (half == 0) {
            tiles.activation_scales[tile_row] = activation_scale;
        }
    }

    const int output_row = n0 + tile_row;
    const bool weight_live = output_row < n;
    uint4 packed = make_uint4(0u, 0u, 0u, 0u);
    float weight_scale = 0.0f;
    if (term == Term::NoLoad) {
        packed = make_uint4(static_cast<unsigned>(n0),
                            static_cast<unsigned>(thread),
                            static_cast<unsigned>(block),
                            static_cast<unsigned>(k));
        weight_scale = static_cast<float>(tile_row) * 1e-3f;
    } else {
        if (weight_live) {
            packed = *reinterpret_cast<const uint4 *>(
                w + static_cast<long>(output_row) * static_cast<long>(k) +
                column_base);
            weight_scale =
                w_scale[static_cast<long>(output_row) *
                            static_cast<long>(k / q8_block_elems) +
                        block];
        }
    }
    int *weight_codes = reinterpret_cast<int *>(
        &tiles.weights[tile_row * q8_mma_row +
                       half * q8_mma_elements_per_thread]);
    if (term == Term::NoStore) {
        keep ^= packed.x ^ packed.y ^ packed.z ^ packed.w;
        keep ^= __float_as_uint(weight_scale);
    } else {
        weight_codes[0] = static_cast<int>(packed.x);
        weight_codes[1] = static_cast<int>(packed.y);
        weight_codes[2] = static_cast<int>(packed.z);
        weight_codes[3] = static_cast<int>(packed.w);
        if (half == 0) {
            tiles.weight_scales[tile_row] = weight_scale;
        }
    }
}

// One 16x8 tile of the int8 product, `q8_mma_tile<Q8MmaPlane, __nv_bfloat16,
// true>`'s body with the terms above switchable. `ship` (Term::None) is the
// shipped kernel line for line.
template <Term term>
__device__ __forceinline__ void q8_abl_tile(
    const int8_t *__restrict__ w, const float *__restrict__ w_scale,
    const Q8MmaPlane *__restrict__ plane, __nv_bfloat16 *__restrict__ y, int n,
    int k, int m, const int *__restrict__ x_rows,
    const int *__restrict__ y_rows, int y_row_stride) {
    __shared__ Q8MmaTiles tiles;
    __shared__ int activation_rows[q8_mma_tokens];

    const int lane = static_cast<int>(threadIdx.x) % q8_mma_warp_threads;
    const int warp = static_cast<int>(threadIdx.x) / q8_mma_warp_threads;
    const int group = lane >> 2;
    const int quad = lane & 3;
    const int warp_row = (warp / 2) * q8_mma_rows_per_warp;
    const int warp_column = (warp % 2) * q8_mma_columns_per_warp;
    const int m0 = static_cast<int>(blockIdx.y) * q8_mma_tokens;
    const int n0 = static_cast<int>(blockIdx.x) * q8_mma_rows;
    const int rows_live = m - m0 < q8_mma_tokens ? m - m0 : q8_mma_tokens;
    if (rows_live <= 0) {
        return;
    }

    const int thread = static_cast<int>(threadIdx.x);
    if (thread < q8_mma_tokens) {
        int token = m0 + thread;
        if (token >= m) {
            token = m - 1;
        }
        activation_rows[thread] =
            (x_rows != nullptr) ? x_rows[token] : token;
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
    unsigned keep = 0u;
    for (int block = 0; block < blocks; ++block) {
        if (term == Term::NoStage) {
            if (block == 0) {
                q8_mma_plane_stage(tiles, plane, activation_rows, rows_live, w,
                                   w_scale, n, n0, k, block);
            }
        } else {
            q8_abl_stage<term>(tiles, plane, activation_rows, rows_live, w,
                               w_scale, n, n0, k, block, keep);
        }
        __syncthreads();

        int32_t block_sums[q8_mma_tiles][q8_mma_tiles][2] = {};
        uint32_t a_fragments[q8_mma_wide_tiles][4];
        uint32_t b_fragments[q8_mma_tiles][2];
#pragma unroll
        for (int wi = 0; wi < q8_mma_wide_tiles; ++wi) {
            const int low = (warp_row + wi * q8_mma_wide_rows + group) *
                            q8_mma_row;
            const int high = low + q8_mma_m * q8_mma_row;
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
            const int row = (warp_column + ni * q8_mma_n + group) * q8_mma_row;
            b_fragments[ni][0] = *reinterpret_cast<const uint32_t *>(
                &tiles.weights[row + quad * 4]);
            b_fragments[ni][1] = *reinterpret_cast<const uint32_t *>(
                &tiles.weights[row + q8_mma_k + quad * 4]);
        }
        if (term == Term::NoMma) {
            // The fragments are read and consumed, the products are not formed:
            // this prices the four shared loads and the issue slots an MMA
            // occupies, and the answer is wrong on purpose.
#pragma unroll
            for (int wi = 0; wi < q8_mma_wide_tiles; ++wi) {
#pragma unroll
                for (int ni = 0; ni < q8_mma_tiles; ++ni) {
                    block_sums[2 * wi][ni][0] +=
                        static_cast<int32_t>(a_fragments[wi][0] ^
                                             b_fragments[ni][0]);
                    block_sums[2 * wi][ni][1] +=
                        static_cast<int32_t>(a_fragments[wi][1] ^
                                             b_fragments[ni][1]);
                }
            }
        } else {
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
        }

        // The one scale multiply per block, after the int32 accumulator, in the
        // reference's order: `sums += q * (weight_scale * activation_scale)`.
        if (term == Term::Hoist) {
            // The four activation scales a lane needs depend on `mi` and the
            // lane only, so `ni`'s loop re-reads each of them four times in the
            // shipped body: 16 `LDS` a stage where 4 will do.
            float activation_scales[q8_mma_tiles];
#pragma unroll
            for (int mi = 0; mi < q8_mma_tiles; ++mi) {
                activation_scales[mi] =
                    tiles.activation_scales[warp_row + mi * q8_mma_m + group];
            }
#pragma unroll
            for (int ni = 0; ni < q8_mma_tiles; ++ni) {
                const int column = warp_column + ni * q8_mma_n + quad * 2;
                const float first = tiles.weight_scales[column];
                const float second = tiles.weight_scales[column + 1];
#pragma unroll
                for (int mi = 0; mi < q8_mma_tiles; ++mi) {
                    const float activation_scale = activation_scales[mi];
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
        } else if (term == Term::NoFold) {
#pragma unroll
            for (int ni = 0; ni < q8_mma_tiles; ++ni) {
#pragma unroll
                for (int mi = 0; mi < q8_mma_tiles; ++mi) {
                    sums[mi][ni][0] = __fadd_rn(
                        sums[mi][ni][0],
                        __int2float_rn(block_sums[mi][ni][0]));
                    sums[mi][ni][1] = __fadd_rn(
                        sums[mi][ni][1],
                        __int2float_rn(block_sums[mi][ni][1]));
                }
            }
        } else {
#pragma unroll
            for (int ni = 0; ni < q8_mma_tiles; ++ni) {
                const int column = warp_column + ni * q8_mma_n + quad * 2;
                const float first = tiles.weight_scales[column];
                const float second = tiles.weight_scales[column + 1];
#pragma unroll
                for (int mi = 0; mi < q8_mma_tiles; ++mi) {
                    const float activation_scale =
                        tiles.activation_scales[warp_row + mi * q8_mma_m +
                                                group];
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

    if (term == Term::NoStore && thread == 0 && keep == 0x1u) {
        // Never taken: it keeps the folded-in loads alive without touching the
        // product any arm produces.
        y[0] = __float2bfloat16(static_cast<float>(keep));
    }

#pragma unroll
    for (int mi = 0; mi < q8_mma_tiles; ++mi) {
        const int token = m0 + warp_row + mi * q8_mma_m + group;
        if (token < m) {
            __nv_bfloat16 *destination =
                (y_rows != nullptr)
                    ? y + static_cast<long>(y_rows[token]) * static_cast<long>(n) +
                          n0 + warp_column
                    : y + static_cast<long>(token) *
                              static_cast<long>(y_row_stride) +
                          n0 + warp_column;
#pragma unroll
            for (int ni = 0; ni < q8_mma_tiles; ++ni) {
                const int column = ni * q8_mma_n + quad * 2;
                q8_mma_store(destination, column, sums[mi][ni][0]);
                q8_mma_store(destination, column + 1, sums[mi][ni][1]);
            }
        }
    }
}

template <Term term>
__global__ void __launch_bounds__(q8_mma_threads) q8_abl_rows(
    const int8_t *__restrict__ w, const float *__restrict__ w_scale,
    const int8_t *__restrict__ plane, const float *__restrict__ plane_scale,
    __nv_bfloat16 *__restrict__ y, int n, int k, int m,
    const int *__restrict__ x_rows, const int *__restrict__ y_rows,
    int y_row_stride) {
    const Q8MmaPlane source{plane, plane_scale};
    q8_abl_tile<term>(w, w_scale, &source, y, n, k, m, x_rows, y_rows,
                      y_row_stride);
}

int8_t *g_w = nullptr;
float *g_w_scale = nullptr;
int8_t *g_plane = nullptr;
float *g_plane_scale = nullptr;
__nv_bfloat16 *g_y = nullptr;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "abl: line %d %s: %s\n", line, what,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}

#define CHECK(call) check((call), #call, __LINE__)

void launch(int arm) {
    const dim3 grid(kN / q8_mma_rows, kTokens / q8_mma_tokens, 1);
    switch (arm) {
        case 0:
            gemv_q8_rows_mma32_staged<<<grid, q8_mma_threads>>>(
                g_w, g_w_scale, g_plane, g_plane_scale, g_y, kN, kK, kTokens,
                nullptr, nullptr, kN);
            return;
        case 1:
            q8_abl_rows<Term::None><<<grid, q8_mma_threads>>>(
                g_w, g_w_scale, g_plane, g_plane_scale, g_y, kN, kK, kTokens,
                nullptr, nullptr, kN);
            return;
        case 2:
            q8_abl_rows<Term::Hoist><<<grid, q8_mma_threads>>>(
                g_w, g_w_scale, g_plane, g_plane_scale, g_y, kN, kK, kTokens,
                nullptr, nullptr, kN);
            return;
        case 3:
            q8_abl_rows<Term::NoStage><<<grid, q8_mma_threads>>>(
                g_w, g_w_scale, g_plane, g_plane_scale, g_y, kN, kK, kTokens,
                nullptr, nullptr, kN);
            return;
        case 4:
            q8_abl_rows<Term::NoMma><<<grid, q8_mma_threads>>>(
                g_w, g_w_scale, g_plane, g_plane_scale, g_y, kN, kK, kTokens,
                nullptr, nullptr, kN);
            return;
        case 5:
            q8_abl_rows<Term::NoFold><<<grid, q8_mma_threads>>>(
                g_w, g_w_scale, g_plane, g_plane_scale, g_y, kN, kK, kTokens,
                nullptr, nullptr, kN);
            return;
        case 6:
            q8_abl_rows<Term::NoLoad><<<grid, q8_mma_threads>>>(
                g_w, g_w_scale, g_plane, g_plane_scale, g_y, kN, kK, kTokens,
                nullptr, nullptr, kN);
            return;
        case 7:
            q8_abl_rows<Term::NoStore><<<grid, q8_mma_threads>>>(
                g_w, g_w_scale, g_plane, g_plane_scale, g_y, kN, kK, kTokens,
                nullptr, nullptr, kN);
            return;
        default:
            gemv_q8_rows_mma32_batched<<<grid, q8_mma_threads>>>(
                g_w, g_w_scale, g_plane, g_plane_scale, g_y, kN, kK, kTokens,
                nullptr, nullptr, kN);
            return;
    }
}

// What the driver says about a kernel rather than what the tile implies.
template <typename Kernel>
void report(const char *name, Kernel kernel) {
    cudaFuncAttributes attributes{};
    CHECK(cudaFuncGetAttributes(&attributes, kernel));
    int blocks = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel,
                                                       q8_mma_threads, 0));
    std::printf(
        "%-7s regs %d, static smem %zu B, %d threads, %d blocks/SM (%d warps "
        "of 48), %s\n",
        name, attributes.numRegs, attributes.sharedSizeBytes, q8_mma_threads,
        blocks, blocks * (q8_mma_threads / q8_mma_warp_threads),
        attributes.localSizeBytes ? "spills" : "no local");
}

}  // namespace

int main(int argc, char **argv) {
    const char *names[9] = {"base",  "ship",  "hoist", "nostage", "nomma",
                            "nofold", "noload", "nostore", "batch"};
    int arm = 0;
    int iterations = 20;
    const char *dump = nullptr;
    for (int i = 1; i < argc; ++i) {
        bool matched = false;
        for (int candidate = 0; candidate < 9; ++candidate) {
            if (std::strcmp(argv[i], names[candidate]) == 0) {
                arm = candidate;
                matched = true;
            }
        }
        if (matched) {
            continue;
        }
        if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            dump = argv[++i];
        } else {
            iterations = std::atoi(argv[i]);
        }
    }

    const size_t w_scale_words =
        static_cast<size_t>(kN) * (kK / q8_block_elems);
    const size_t plane_scale_words =
        static_cast<size_t>(kTokens) * (kK / q8_block_elems);
    CHECK(cudaMalloc(&g_w, static_cast<size_t>(kN) * kK));
    CHECK(cudaMalloc(&g_w_scale, w_scale_words * sizeof(float)));
    CHECK(cudaMalloc(&g_plane, static_cast<size_t>(kTokens) * kK));
    CHECK(cudaMalloc(&g_plane_scale, plane_scale_words * sizeof(float)));
    CHECK(cudaMalloc(&g_y,
                     static_cast<size_t>(kTokens) * kN * sizeof(__nv_bfloat16)));

    // The same generator `gemv_qkv_shape.cu` uses, so "identical inputs" is a
    // fact rather than a claim, and every arm sees the same non-uniform codes
    // and scales (an all-zero plane would make the byte comparison vacuous).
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
        std::vector<int8_t> plane_host(static_cast<size_t>(kTokens) * kK);
        for (auto &value : w_host) {
            value = static_cast<int8_t>(static_cast<int>(next() * 200.0f));
        }
        for (auto &value : plane_host) {
            value = static_cast<int8_t>(static_cast<int>(next() * 200.0f));
        }
        CHECK(cudaMemcpy(g_w_scale, w_scale_host.data(),
                         w_scale_words * sizeof(float),
                         cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(g_plane_scale, plane_scale_host.data(),
                         plane_scale_words * sizeof(float),
                         cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(g_w, w_host.data(), w_host.size(),
                         cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(g_plane, plane_host.data(), plane_host.size(),
                         cudaMemcpyHostToDevice));
    }

    std::printf("shape: k %d, n %d, tokens %d; grid %d x %d, %d threads\n", kK,
                kN, kTokens, kN / q8_mma_rows, kTokens / q8_mma_tokens,
                q8_mma_threads);
    report("base", gemv_q8_rows_mma32_staged);
    report("ship", q8_abl_rows<Term::None>);
    report("hoist", q8_abl_rows<Term::Hoist>);
    report("batch", gemv_q8_rows_mma32_batched);

    launch(arm);
    CHECK(cudaDeviceSynchronize());

    if (dump != nullptr) {
        const size_t words = static_cast<size_t>(kTokens) * kN;
        std::vector<__nv_bfloat16> got(words);
        CHECK(cudaMemcpy(got.data(), g_y, words * sizeof(__nv_bfloat16),
                         cudaMemcpyDeviceToHost));
        FILE *file = std::fopen(dump, "wb");
        if (file == nullptr) {
            std::fprintf(stderr, "abl: cannot write %s\n", dump);
            return 1;
        }
        std::fwrite(got.data(), sizeof(__nv_bfloat16), got.size(), file);
        std::fclose(file);
        std::printf("dump: %zu bf16 words written to %s\n", words, dump);
        return 0;
    }

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) {
        launch(arm);
    }
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    ms /= static_cast<float>(iterations);
    CHECK(cudaGetLastError());

    const double flops = 2.0 * static_cast<double>(kN) * kK * kTokens;
    std::printf(
        "%-7s launch: %.3f ms, %.2f TFLOP/s (%.1f %% of 220.72 TF m16n8k32), "
        "%.3f us/token\n",
        names[arm], ms, flops / (ms * 1e9), 100.0 * (flops / (ms * 1e9)) / 220.72,
        ms * 1000.0 / static_cast<double>(kTokens));
    return 0;
}
