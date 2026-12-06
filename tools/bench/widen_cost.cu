// The widening price: 4-bit NVFP4 weights -> int8 in shared, per expert per
// projection. (lane DP, item 4)
//
// The int8 engine keeps weights 4-bit in memory and widens inside the kernel,
// per tile, in shared memory (materialised int8 weights double the fetch and put
// the prefill target out of reach arithmetically). So the widening must hide
// under the fetch it rides on: fetching one expert projection's packed bytes
// over a single 7.11 GB/s PCIe slice costs 0.819 MB / 7.11 GB/s = 115 us by
// arithmetic. This measures the widening it has to fit inside.
//
// Layout, per the contract: values are 2 x e2m1 packed per byte (high nibble
// first), and the magnitude x2 of an e2m1 value is an integer in {0,1,2,3,4,6,
// 8,12}, so a nibble maps to one int8 through a 16-entry table and the per-16
// block scale stays a float applied after the int32 accumulator.
//
// Two arms, because only their difference is a widening cost:
//   read   : 16 packed bytes per thread, consumed, no unpack and no shared data
//   widen  : the same read, then the nibbles -> int8 in shared, then consumed
// The widened tile is consumed from shared in both arms' stead, so the widening
// cannot be optimised away.
//
// Build: nvcc -arch=sm_120a -O3 -o widen_cost widen_cost.cu
// Run  : /tmp/laneDP/gpu-lock.sh /tmp/laneDP/widen_cost [--blobs N] [--iters N]

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

namespace {

constexpr int kRows = 640;   // expert intermediate: n of gate/up
constexpr int kCols = 2560;  // d_model: k of gate/up
constexpr int kPackedBytes = kRows * kCols / 2;  // 819,200 = one projection

constexpr int kThreads = 256;
constexpr int kBytesPerThread = 16;                      // 16 packed -> 32 int8
constexpr int kBlockPacked = kThreads * kBytesPerThread;  // 4,096 bytes
constexpr int kBlocksPerProjection = kPackedBytes / kBlockPacked;  // 200

void check(cudaError_t status, const char* what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "widen-cost: line %d %s: %s\n", line, what,
                     cudaGetErrorString(status));
        std::exit(2);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

/// e2m1 nibble -> int8 at 2x scale: {0,1,2,3,4,6,8,12} for (e,m), negated by the
/// sign bit. Built once per block into shared and indexed by nibble.
__host__ __device__ inline int widenNibble(int nibble) {
    const int exponent = (nibble >> 1) & 3;
    const int mantissa = nibble & 1;
    int magnitude = 0;
    if (exponent == 0) {
        magnitude = mantissa;  // 0 or 0.5 -> 0 or 1
    } else {
        magnitude = (2 + mantissa) << (exponent - 1);  // 2,3 -> 4,6 -> 8,12
    }
    return (nibble & 8) != 0 ? -magnitude : magnitude;
}

/// One packed byte -> the two int8 values it holds, high nibble first.
__host__ __device__ inline uint16_t widenPair(int packed_byte) {
    const int8_t low = static_cast<int8_t>(widenNibble(packed_byte & 0xF));
    const int8_t high = static_cast<int8_t>(widenNibble(packed_byte >> 4));
    return static_cast<uint16_t>(static_cast<uint8_t>(high)) |
           (static_cast<uint16_t>(static_cast<uint8_t>(low)) << 8);
}

/// kWiden=false reads and consumes the packed bytes; kWiden=true additionally
/// unpacks them to int8 in shared. Both write one byte per thread per
/// projection-slice so neither arm can be dead-code eliminated.
template <bool kWiden, int kPasses = 1>
__global__ void unpackKernel(const uint8_t* __restrict__ packed,
                             int8_t* __restrict__ sink, int projections) {
    __shared__ uint16_t lut[256];
    __shared__ int8_t widened[kThreads * 2 * kBytesPerThread];

    if (kWiden) {
        for (int byte = threadIdx.x; byte < 256; byte += blockDim.x) {
            lut[byte] = widenPair(byte);
        }
        __syncthreads();
    }

    for (int projection = 0; projection < projections; ++projection) {
        const uint8_t* src = packed +
            static_cast<size_t>(projection) * kPackedBytes +
            blockIdx.x * kBlockPacked + threadIdx.x * kBytesPerThread;
        const uint4 v = *reinterpret_cast<const uint4*>(src);

        int consumed = 0;
        if (kWiden) {
            // kPasses identical widening passes over the one read: the delta
            // between one pass and two is the per-pass widening cost, with the
            // global read charged once and therefore cancelled.
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};
            int8_t* dst = &widened[threadIdx.x * 2 * kBytesPerThread];
            for (int pass = 0; pass < kPasses; ++pass) {
#pragma unroll
                for (int word = 0; word < 4; ++word) {
                    const uint32_t w = words[word];
                    uint16_t pair[4];
                    pair[0] = lut[w & 0xFFu];
                    pair[1] = lut[(w >> 8) & 0xFFu];
                    pair[2] = lut[(w >> 16) & 0xFFu];
                    pair[3] = lut[(w >> 24) & 0xFFu];
                    // 8 int8 per word, written as two 8-byte stores.
                    *reinterpret_cast<uint2*>(dst + word * 8) =
                        *reinterpret_cast<const uint2*>(&pair[0]);
                }
                __syncthreads();
#pragma unroll
                for (int i = 0; i < 2 * kBytesPerThread; ++i) {
                    consumed += dst[i];
                }
                __syncthreads();
            }
        } else {
            consumed = static_cast<int>(v.x & 0xFFu) + static_cast<int>(v.w >> 24);
        }

        sink[(static_cast<size_t>(projection) * kBlocksPerProjection +
              blockIdx.x) * kThreads + threadIdx.x] =
            static_cast<int8_t>(consumed);
    }
}

/// Milliseconds for one full sweep over `projections` expert-projections.
template <bool kWiden, int kPasses = 1>
double timeArm(const uint8_t* packed, int8_t* sink, int projections,
               int iters, int warmups) {
    const dim3 grid(kBlocksPerProjection);
    for (int it = 0; it < warmups; ++it) {
        unpackKernel<kWiden, kPasses><<<grid, kThreads>>>(packed, sink,
                                                         projections);
    }
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    CHECK(cudaEventRecord(start));
    for (int it = 0; it < iters; ++it) {
        unpackKernel<kWiden, kPasses><<<grid, kThreads>>>(packed, sink,
                                                         projections);
    }
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float milliseconds = 0.0f;
    CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return static_cast<double>(milliseconds) / iters;
}

/// The 16-entry table the kernel builds, checked on the host against the eight
/// e2m1 magnitudes at 2x scale, both signs.
bool checkTable() {
    const int expected[16] = {0, 1, 2, 3, 4, 6, 8, 12,
                              0, -1, -2, -3, -4, -6, -8, -12};
    int wrong = 0;
    for (int nibble = 0; nibble < 16; ++nibble) {
        if (widenNibble(nibble) != expected[nibble]) {
            ++wrong;
            std::printf("    nibble %d -> %d, expected %d\n", nibble,
                        widenNibble(nibble), expected[nibble]);
        }
    }
    std::printf("correctness: 16-entry e2m1 x2 table, %d/16 wrong\n", wrong);
    return wrong == 0;
}

}  // namespace

int main(int argc, char** argv) {
    int iters = 30;
    int warmups = 5;
    int projections = 128;
    for (int arg = 1; arg < argc; ++arg) {
        if (std::strcmp(argv[arg], "--iters") == 0 && arg + 1 < argc) {
            iters = std::atoi(argv[++arg]);
        } else if (std::strcmp(argv[arg], "--warmups") == 0 && arg + 1 < argc) {
            warmups = std::atoi(argv[++arg]);
        } else if (std::strcmp(argv[arg], "--blobs") == 0 && arg + 1 < argc) {
            projections = std::atoi(argv[++arg]);
        } else {
            std::fprintf(stderr,
                         "usage: widen-cost [--blobs N] [--iters N] "
                         "[--warmups N]\n");
            return 1;
        }
    }
    if (iters < 20 || warmups < 1 || projections < 1) {
        std::fprintf(stderr,
                     "widen-cost: --iters >= 20, --warmups >= 1, --blobs >= 1\n");
        return 1;
    }

    CHECK(cudaSetDevice(0));
    cudaDeviceProp props{};
    CHECK(cudaGetDeviceProperties(&props, 0));
    std::printf("widen-cost: %s, %d SMs; %d projections of %d x %d weights\n",
                props.name, props.multiProcessorCount, projections, kRows,
                kCols);
    if (!checkTable()) {
        return 3;
    }

    const size_t packed_bytes = static_cast<size_t>(projections) * kPackedBytes;
    const size_t sink_bytes =
        static_cast<size_t>(projections) * kBlocksPerProjection * kThreads;

    std::vector<uint8_t> host(packed_bytes);
    uint32_t state = 0x1234567u;
    for (auto& byte : host) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        byte = static_cast<uint8_t>(state);
    }

    uint8_t* devicePacked = nullptr;
    int8_t* deviceSink = nullptr;
    CHECK(cudaMalloc(&devicePacked, packed_bytes));
    CHECK(cudaMalloc(&deviceSink, sink_bytes));
    CHECK(cudaMemcpy(devicePacked, host.data(), packed_bytes,
                     cudaMemcpyHostToDevice));

    const double read_ms =
        timeArm<false>(devicePacked, deviceSink, projections, iters, warmups);
    const double widen_ms =
        timeArm<true>(devicePacked, deviceSink, projections, iters, warmups);

    // Two widening passes over one read: (two - one) is the widening alone.
    const double widen_twice_ms =
        timeArm<true, 2>(devicePacked, deviceSink, projections, iters, warmups);

    const double read_us = read_ms * 1000.0 / projections;
    const double widen_us = widen_ms * 1000.0 / projections;
    const double twice_us = widen_twice_ms * 1000.0 / projections;
    const double packed_mb = static_cast<double>(kPackedBytes) / (1 << 20);

    std::printf(
        "\nper expert per projection (%d x %d weights = %.3f MiB packed -> "
        "1.563 MiB int8):\n",
        kRows, kCols, packed_mb);
    std::printf("  read only   %8.3f us  (%.1f GB/s of packed bytes)\n",
                read_us, static_cast<double>(kPackedBytes) * projections /
                             (read_ms * 1e-3) / 1e9);
    std::printf("  widen       %8.3f us  (%.1f GB/s of packed bytes)\n",
                widen_us, static_cast<double>(kPackedBytes) * projections /
                              (widen_ms * 1e-3) / 1e9);
    std::printf("  widen x2    %8.3f us  (two passes over the same read)\n",
                twice_us);
    std::printf(
        "  => widening costs %.3f us per expert per projection "
        "(one pass: table lookup +\n     shared int8 store + shared consume), "
        "against %.3f us from the\n     read-cancelled arms\n",
        twice_us - widen_us, widen_us - read_us);
    std::printf(
        "  fetch of the same bytes at one slice's measured 7.11 GB/s: %.1f us\n",
        packed_mb * 1.048576 / 7.11 * 1000.0);
    std::printf(
        "\nprovenance: synthetic anti-dead-code sink (ids N/A, chunk N/A), %d "
        "iterations per arm,\n  %d warm-up launches per arm, CUDA events, "
        "packed weights resident in VRAM\n  (L2/HBM reads, not PCIe). The table "
        "is a 256-entry byte -> int16 shared LUT:\n  one lookup per two values, "
        "not a prmt form, so this widens no faster than a\n  shipping kernel "
        "would.\n",
        iters, warmups);

    CHECK(cudaFree(devicePacked));
    CHECK(cudaFree(deviceSink));
    return 0;
}
