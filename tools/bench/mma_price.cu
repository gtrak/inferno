// The int8 MMA price at the real expert shapes. (lane DP)
//
// The question this answers, in one line: the four-slice bandwidth arithmetic
// gives the expert family 1.43 s of fetch per 4,096-token chunk (28.44 GB/s of
// FP4 weights across four slices), so how much of that budget does the int8
// tensor-core matmul itself eat?
//
// Instruction: mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 - k=16
// exactly, which is the weight-scale block, so one MMA is one block scale and
// never straddles two. m16n8k32 is deliberately NOT used: its k=32 straddles two
// weight blocks and would need the accumulator split anyway.
//
// Shape: the real expert linears, measured from the checkpoint's weight budget
// (48 x 512 x {gate, up, down} = 4.92e6 parameters per expert => d_model 2,560,
// expert intermediate 640). Gate/up are [640 x 2560], down is [2560 x 640]; both
// are 2*640*2560 FLOP per token, so the tuple below prices either projection.
// The GEMM is C[M x 640] = A[M x 2560] int8 @ W[640 x 2560]^T int8, W row-major
// over k - the natural expert weight layout, and exactly the `row.col` operand
// order the instruction wants.
//
// Correctness is checked in this same binary, against a CPU reference dot over
// one full 64x64 block: a wrong fragment layout must not be able to masquerade
// as a fast number.
//
// Build: nvcc -arch=sm_120a -O3 -o mma_price mma_price.cu
// Run  : /tmp/laneDP/gpu-lock.sh /tmp/laneDP/mma_price [--iters N]

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

namespace {

// The expert linear's dimensions, from the checkpoint (see header).
constexpr int kK = 2560;  // d_model: the k of gate/up, the n of down
constexpr int kN = 640;   // expert intermediate: the n of gate/up

// Block tile: 64 rows x 64 cols of the output, 32 elements of k per shared tile.
// Four warps in a 2x2 arrangement, each owning a 32x32 output tile = 4x4 MMAs.
constexpr int kBM = 64;
constexpr int kBN = 64;
constexpr int kBK = 32;
constexpr int kThreads = 128;
constexpr int kMTiles = 32 / 8;  // MMA tiles per warp along m
constexpr int kNTiles = 32 / 8;  // MMA tiles per warp along n
// +4 padding so the 8 rows a warp reads a fragment from land on disjoint banks.
constexpr int kStride = kBK + 4;

// The expert family's matmul work for one token, in FLOP: 48 layers x 8 experts
// x 3 projections (gate, up, down), each 2*640*2560.
constexpr double kTokenFlops = 48.0 * 8.0 * 3.0 * 2.0 * 640.0 * 2560.0;

void check(cudaError_t status, const char* what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "mma-price: line %d %s: %s\n", line, what,
                     cudaGetErrorString(status));
        std::exit(2);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

/// One m8n8k16 int8 MMA, accumulating in place.
///
/// Fragment layout (PTX `mma.m8n8k16` for .s8, confirmed against the ISA's
/// 4-way decomposition of m16n8k32): with `group = lane>>2` and `quad = lane&3`,
///   A: one .b32 = 4 int8 at row group,            k = quad*4 + {0,1,2,3}
///   B: one .b32 = 4 int8 at n = group,            k = quad*4 + {0,1,2,3}
///   C/D: two .s32 at row group, col = quad*2 + {0,1}
/// so A and B are read with identical addressing, and a thread's four k values
/// are one 32-bit shared-memory word.
__device__ __forceinline__ void mmaM8N8K16(int32_t (&acc)[2], uint32_t a,
                                           uint32_t b) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(acc[0]), "+r"(acc[1])
        : "r"(a), "r"(b));
}

/// C[m,n] = sum_k A[m,k] * W[n,k], both operands int8 and k-contiguous.
__global__ void gemmInt8(const int8_t* __restrict__ a,
                         const int8_t* __restrict__ w,
                         int32_t* __restrict__ c, int m, int n, int k,
                         int lda, int ldw) {
    __shared__ int8_t sA[kBM * kStride];
    __shared__ int8_t sB[kBN * kStride];

    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int group = lane >> 2;  // row of A / column of W inside an MMA tile
    const int quad = lane & 3;    // which four k values of the tile

    const int warpRow = (warp / 2) * 32;
    const int warpCol = (warp % 2) * 32;

    int mBase = blockIdx.x * kBM;
    const int nBase = blockIdx.y * kBN;

    int32_t acc[kMTiles][kNTiles][2] = {};

    // One 16-byte global load per thread per tile: 64 rows x 32 bytes of k is
    // 128 vectors, i.e. exactly one per thread.
    const int loadRow = tid / 2;
    const int loadChunk = (tid % 2) * 16;

    for (int k0 = 0; k0 < k; k0 += kBK) {
        // Tail tiles (K not a multiple of kBK) are not exercised here: K=2560 is.
        const int4 va = *reinterpret_cast<const int4*>(
            a + static_cast<long>(mBase + loadRow) * lda + k0 + loadChunk);
        const int4 vw = *reinterpret_cast<const int4*>(
            w + static_cast<long>(nBase + loadRow) * ldw + k0 + loadChunk);
        int* dstA = reinterpret_cast<int*>(&sA[loadRow * kStride + loadChunk]);
        int* dstB = reinterpret_cast<int*>(&sB[loadRow * kStride + loadChunk]);
        dstA[0] = va.x; dstA[1] = va.y; dstA[2] = va.z; dstA[3] = va.w;
        dstB[0] = vw.x; dstB[1] = vw.y; dstB[2] = vw.z; dstB[3] = vw.w;
        __syncthreads();

        // Two k-steps of 16 per shared tile; each is exactly one weight block.
        for (int ks = 0; ks < kBK; ks += 16) {
            uint32_t af[kMTiles];
            uint32_t bf[kNTiles];
#pragma unroll
            for (int mi = 0; mi < kMTiles; ++mi) {
                af[mi] = *reinterpret_cast<const uint32_t*>(
                    &sA[(warpRow + mi * 8 + group) * kStride + ks + quad * 4]);
            }
#pragma unroll
            for (int ni = 0; ni < kNTiles; ++ni) {
                bf[ni] = *reinterpret_cast<const uint32_t*>(
                    &sB[(warpCol + ni * 8 + group) * kStride + ks + quad * 4]);
            }
#pragma unroll
            for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
                for (int ni = 0; ni < kNTiles; ++ni) {
                    mmaM8N8K16(acc[mi][ni], af[mi], bf[ni]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
#pragma unroll
        for (int ni = 0; ni < kNTiles; ++ni) {
            const int row = mBase + warpRow + mi * 8 + group;
            const int col = nBase + warpCol + ni * 8 + quad * 2;
            int32_t* out = c + static_cast<long>(row) * n + col;
            out[0] = acc[mi][ni][0];
            out[1] = acc[mi][ni][1];
        }
    }
}

/// xorshift32: the operands must be identical on host and device, so the same
/// bytes are generated once and uploaded.
struct Rng {
    uint32_t state;
    uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
    int8_t int8() { return static_cast<int8_t>(next() % 255u) - 127; }
};

/// Milliseconds for `iters` full launches of the GEMM. Warm-ups are excluded and
/// are not timed; nothing else runs on the device.
double timeGemm(const int8_t* a, const int8_t* w, int32_t* c, int m, int n,
                int k, int iters, int warmups) {
    const dim3 grid(m / kBM, n / kBN);
    for (int it = 0; it < warmups; ++it) {
        gemmInt8<<<grid, kThreads>>>(a, w, c, m, n, k, k, k);
    }
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    CHECK(cudaEventRecord(start));
    for (int it = 0; it < iters; ++it) {
        gemmInt8<<<grid, kThreads>>>(a, w, c, m, n, k, k, k);
    }
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float milliseconds = 0.0f;
    CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return static_cast<double>(milliseconds) / iters;
}

/// Runs the GEMM once at 64x64 (a single block, every warp and every MMA tile
/// exercised) over the full K and compares every int32 output against a CPU dot
/// over the same bytes. Integer accumulation is exact, so the only acceptable
/// difference is zero.
bool checkAgainstCpu(const int8_t* device_a, const int8_t* device_w,
                     int32_t* device_c, const std::vector<int8_t>& host_a,
                     const std::vector<int8_t>& host_w, int k) {
    const int m = kBM;
    const int n = kBN;
    gemmInt8<<<dim3(1, 1), kThreads>>>(device_a, device_w, device_c, m, n, k, k,
                                     k);
    CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> got(static_cast<size_t>(m) * n);
    std::vector<int32_t> want(static_cast<size_t>(m) * n, 0);
    CHECK(cudaMemcpy(got.data(), device_c, got.size() * sizeof(int32_t),
                     cudaMemcpyDeviceToHost));

    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            int32_t sum = 0;
            for (int kk = 0; kk < k; ++kk) {
                sum += static_cast<int32_t>(
                           host_a[static_cast<size_t>(row) * k + kk]) *
                       static_cast<int32_t>(
                           host_w[static_cast<size_t>(col) * k + kk]);
            }
            want[static_cast<size_t>(row) * n + col] = sum;
        }
    }

    int mismatches = 0;
    int64_t worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const int64_t diff = static_cast<int64_t>(got[i]) - want[i];
        const int64_t magnitude = diff < 0 ? -diff : diff;
        if (magnitude != 0) {
            ++mismatches;
            if (magnitude > worst) {
                worst = magnitude;
            }
            if (mismatches <= 4) {
                std::printf("    mismatch at row %zu col %zu: got %d want %d\n",
                            i / n, i % n, got[i], want[i]);
            }
        }
    }
    std::printf(
        "correctness: 64x64x%d against the CPU reference: %d/%zu wrong, "
        "worst |diff| %lld\n",
        k, mismatches, got.size(), static_cast<long long>(worst));
    return mismatches == 0;
}

}  // namespace

int main(int argc, char** argv) {
    int iters = 30;
    int warmups = 5;
    for (int arg = 1; arg < argc; ++arg) {
        if (std::strcmp(argv[arg], "--iters") == 0 && arg + 1 < argc) {
            iters = std::atoi(argv[++arg]);
        } else if (std::strcmp(argv[arg], "--warmups") == 0 && arg + 1 < argc) {
            warmups = std::atoi(argv[++arg]);
        } else {
            std::fprintf(stderr, "usage: mma-price [--iters N] [--warmups N]\n");
            return 1;
        }
    }
    if (iters < 20 || warmups < 1) {
        std::fprintf(stderr,
                     "mma-price: --iters must be >= 20 and --warmups >= 1\n");
        return 1;
    }

    int devices = 0;
    CHECK(cudaGetDeviceCount(&devices));
    CHECK(cudaSetDevice(0));
    cudaDeviceProp props{};
    CHECK(cudaGetDeviceProperties(&props, 0));
    std::printf("mma-price: device 0 of %d: %s, %d SMs\n", devices,
                props.name, props.multiProcessorCount);

    const int shapes[] = {1024, 2048, 4096};
    const int k = kK;
    const int n = kN;
    const int maxM = shapes[2];

    // The largest operand set is allocated once, so no arm pays for an
    // allocation and every arm reads the same bytes.
    Rng rng{0x9e3779b9u};
    std::vector<int8_t> hostA(static_cast<size_t>(maxM) * k);
    std::vector<int8_t> hostW(static_cast<size_t>(n) * k);
    for (auto& value : hostA) value = rng.int8();
    for (auto& value : hostW) value = rng.int8();

    int8_t* deviceA = nullptr;
    int8_t* deviceW = nullptr;
    int32_t* deviceC = nullptr;
    CHECK(cudaMalloc(&deviceA, hostA.size()));
    CHECK(cudaMalloc(&deviceW, hostW.size()));
    CHECK(cudaMalloc(&deviceC, static_cast<size_t>(maxM) * n * sizeof(int32_t)));
    CHECK(cudaMemcpy(deviceA, hostA.data(), hostA.size(),
                     cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(deviceW, hostW.data(), hostW.size(),
                     cudaMemcpyHostToDevice));

    if (!checkAgainstCpu(deviceA, deviceW, deviceC, hostA, hostW, k)) {
        std::fprintf(stderr,
                     "mma-price: the fragment layout does not reproduce the "
                     "CPU dot; no timing is worth reporting\n");
        return 3;
    }

    std::printf(
        "\nscaling: one token's expert matmul is 48 layers x 8 experts x 3 "
        "projections x 2*640*2560 = %.3f GFLOP.\n"
        "  ms/token = that FLOP count / measured TFLOP/s (one card, whole "
        "family).\n"
        "  Four slices, EP=4: each card carries one quarter of the experts, so "
        "the wall is a quarter of it.\n\n",
        kTokenFlops / 1e9);
    std::printf(
        "%-6s %10s %10s %12s %14s %12s\n", "M", "ms", "TFLOP/s", "ms/token",
        "ms/token (4-way)", "s/chunk 4096");

    for (int index = 0; index < 3; ++index) {
        const int m = shapes[index];
        const double ms = timeGemm(deviceA, deviceW, deviceC, m, n, k, iters,
                                  warmups);
        const double flops =
            2.0 * static_cast<double>(m) * n * k;  // one GEMM's FLOP
        const double tflops = flops / (ms * 1e9);
        const double msPerToken = kTokenFlops / (tflops * 1e9);
        std::printf("%-6d %10.4f %10.2f %12.5f %14.5f %12.4f\n", m, ms, tflops,
                    msPerToken, msPerToken / 4.0,
                    msPerToken * 4096.0 / 1000.0);
        std::fflush(stdout);
    }

    std::printf(
        "\nprovenance: synthetic operands (ids N/A, chunk N/A), %d timing "
        "iterations\n  per point, %d warm-up launches before each point, CUDA "
        "events, nothing else on the device.\n",
        iters, warmups);
    std::printf(
        "  The GEMM is a plain 64x64x32 tile: no TMA, no warp specialisation, "
        "no persistent\n  scheduling. It is an upper bound on the MMA price, "
        "not a hand-tuned SOTA GEMM.\n");

    CHECK(cudaFree(deviceA));
    CHECK(cudaFree(deviceW));
    CHECK(cudaFree(deviceC));
    return 0;
}
