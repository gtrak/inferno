// Does one card's x4 link become four links when four run at once?
// (answers M1 of `.agents/tasks/DESIGN-layer-split.md`; decides whether a
// four-rank layer-split's wire claim is real)
//
// The design's wire claim, in one line: today ONE rank reads 3.01 MB/token of
// experts over ONE link at 6.31 GB/s; a layer-split gives each of four ranks
// 1.04 MB/token over its OWN link simultaneously. That is only a win if four
// disjoint flows deliver ~4 x 6.3 GB/s in aggregate. The TP4 wall measured
// 9.4 GB/s aggregate for a mixed local+remote pattern, which would cap the
// layer-split at 4.15 MB/token / 9.4 GB/s = 441 us/token = ~2,200 t/s, i.e.
// below the operator's target - so the number has to be taken on its own,
// four ways, before any of the layer-split is built.
//
// Four patterns, each four ranks concurrently except where it says otherwise:
//
//   own-kernel   rank r's kernel reads rank r's own mapped-pinned host buffer
//                IN PLACE (the tier's zero-copy read, Phase 0.1's pattern)
//   own-kernel-1 the same, one rank only: the per-link rate to divide into
//   own-copy     rank r's copy engine copies its own pinned host buffer to its
//                own device buffer (the tier's DMA path, `copy_h_to_d`)
//   peer-kernel  rank r's kernel reads rank (r+1) % 4's DEVICE buffer over P2P
//                (the product-exchange path TP4/EP ride on)
//
// Every row is the median of `reps` samples of `bytes` per rank, and the
// aggregate is `4 * bytes / slowest_rank_elapsed`: the four flows share a wall
// clock, so dividing by one rank's time and multiplying by four is what
// "aggregate" means here. `per-rank` is that same number divided by four, i.e.
// what one rank actually saw.
//
// Build and run (1.7 s of box time, ~64 MiB of host + device memory per rank):
//
//   nvcc -O3 -arch=sm_120a -Xcompiler -pthread tools/bench/link_aggregate.cu \
//        -o /tmp/link_aggregate && /tmp/link_aggregate

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#define CHECK(expression)                                                      \
    do {                                                                       \
        const cudaError_t status = (expression);                                \
        if (status != cudaSuccess) {                                           \
            std::fprintf(stderr, "%s:%d: %s -> %s\n", __FILE__, __LINE__,      \
                         #expression, cudaGetErrorString(status));             \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

namespace {

constexpr int rank_count = 4;
constexpr int reps = 20;
constexpr int threads_per_block = 256;

// Four f32 per thread per step: enough to keep one thread's loads outstanding,
// small enough that the strided pattern does not need shared memory.
constexpr int values_per_thread = 4;

// Read `count` f32 in place and accumulate, so the compiler cannot drop the
// loads. The sum is written to `sink`, which is one word.
__global__ void read_sum(const float* __restrict__ source, long long count,
                         float* __restrict__ sink) {
    const long long stride =
        static_cast<long long>(blockDim.x) * gridDim.x * values_per_thread;
    float total = 0.0f;
    for (long long base = (static_cast<long long>(blockIdx.x) * blockDim.x +
                           threadIdx.x) *
                          values_per_thread;
         base < count; base += stride) {
        const long long end =
            base + values_per_thread < count ? base + values_per_thread : count;
        for (long long index = base; index < end; ++index) {
            total += source[index];
        }
    }
    if (total == -1.0f) {
        *sink = total;
    }
}

/// One rank's device state: its context (the runtime's primary one), a stream,
/// its own mapped-pinned host buffer, its own device buffer and a peer's.
struct Rank {
    int index = 0;
    cudaStream_t stream = nullptr;
    float* host_pinned = nullptr;   // host side of the mapped-pinned allocation
    float* host_device = nullptr;   // the address a kernel dereferences
    float* own = nullptr;           // this rank's device buffer
    float* peer = nullptr;          // the next rank's device buffer
    float* sink = nullptr;
    std::vector<double> samples_us;
};

/// Rounds up to a 256-byte multiple so every size stays vector friendly.
long long aligned(long long bytes) {
    return (bytes + 255) / 256 * 256;
}

/// Allocates one rank's buffers and creates its stream; the caller has already
/// made `rank.index` current on this thread.
void open_rank(Rank& rank, long long bytes) {
    CHECK(cudaStreamCreateWithFlags(&rank.stream, cudaStreamNonBlocking));
    // The tier's read path: pinned host memory the device can address, so a
    // kernel reads it in place (Phase 0.1 measured 6.68 GB/s at a 2.77 MB slab,
    // 0.91-0.93x of the copy engine, i.e. the same link).
    CHECK(cudaHostAlloc(reinterpret_cast<void**>(&rank.host_pinned), bytes,
                        cudaHostAllocMapped | cudaHostAllocPortable));
    CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&rank.host_device),
                                   rank.host_pinned, 0));
    for (long long index = 0; index < bytes / 4; ++index) {
        rank.host_pinned[index] = static_cast<float>(index % 97) * 0.5f;
    }
    CHECK(cudaMalloc(reinterpret_cast<void**>(&rank.own), bytes));
    CHECK(cudaMalloc(reinterpret_cast<void**>(&rank.sink), 256));
    CHECK(cudaMemsetAsync(rank.own, 0, bytes, rank.stream));
    rank.samples_us.reserve(reps);
}

void close_rank(Rank& rank) {
    CHECK(cudaStreamSynchronize(rank.stream));
    CHECK(cudaFree(rank.own));
    CHECK(cudaFree(rank.sink));
    CHECK(cudaFreeHost(rank.host_pinned));
    CHECK(cudaStreamDestroy(rank.stream));
    rank = Rank{};
}

/// Launches `read_sum` over `count` f32 on `source`.
void launch_read(cudaStream_t stream, float* source, long long count,
                 float* sink) {
    const int blocks = 1024;
    read_sum<<<blocks, threads_per_block, 0, stream>>>(source, count, sink);
    CHECK(cudaGetLastError());
}

/// The median of `samples`, sorted in place.
double median(std::vector<double>& samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

/// What one pattern measured: the slowest rank's median, microseconds.
struct Pattern {
    double slowest_us = 0.0;
    double fastest_us = 0.0;
    long long bytes_per_rank = 0;

    /// Aggregate GB/s: four flows in flight, so the whole fabric moved
    /// `rank_count * bytes_per_rank` in the slowest flow's time.
    double aggregate_gb_s() const {
        return static_cast<double>(rank_count) * static_cast<double>(bytes_per_rank) /
               (slowest_us * 1e3);
    }

    /// One rank's own observed rate.
    double per_rank_gb_s() const {
        return static_cast<double>(bytes_per_rank) / (slowest_us * 1e3);
    }
};

/// Runs `body` on every rank's thread at once and keeps each thread's samples.
template <typename Body>
Pattern run_on_ranks(std::vector<Rank>& ranks, long long bytes, Body body) {
    std::vector<std::thread> threads;
    threads.reserve(ranks.size());
    for (Rank& rank : ranks) {
        threads.emplace_back([&rank, bytes, &body]() {
            CHECK(cudaSetDevice(rank.index));
            body(rank, bytes);
        });
    }
    for (std::thread& thread : threads) {
        thread.join();
    }
    Pattern pattern;
    pattern.bytes_per_rank = bytes;
    pattern.slowest_us = 0.0;
    pattern.fastest_us = 1e30;
    for (Rank& rank : ranks) {
        const double value = median(rank.samples_us);
        pattern.slowest_us = std::max(pattern.slowest_us, value);
        pattern.fastest_us = std::min(pattern.fastest_us, value);
        rank.samples_us.clear();
    }
    return pattern;
}

void print_row(const char* label, const Pattern& pattern) {
    std::printf("%-12s | %8.2f MB/rank | %9.1f us | %6.2f GB/s/rank | "
                "%6.2f GB/s aggregate\n",
                label, static_cast<double>(pattern.bytes_per_rank) / 1e6,
                pattern.slowest_us, pattern.per_rank_gb_s(),
                pattern.aggregate_gb_s());
}

}  // namespace

int main() {
    int device_count = 0;
    CHECK(cudaGetDeviceCount(&device_count));
    if (device_count < rank_count) {
        std::fprintf(stderr, "this harness needs %d devices, the driver reports %d\n",
                     rank_count, device_count);
        return 1;
    }

    // The payloads. 2,768,896 B is one expert slab, the unit the tier moves;
    // 64 MiB is the size at which a flow is unambiguously bandwidth-bound
    // rather than latency-bound, so the *rate* is the link's and not a
    // round-trip's.
    const std::vector<long long> payloads = {aligned(2768896), aligned(64LL << 20)};

    // Peer access first, on every ordered pair: the peer-kernel pattern reads
    // the next rank's device memory in place, exactly as the product exchange
    // does.
    for (int from = 0; from < rank_count; ++from) {
        CHECK(cudaSetDevice(from));
        for (int to = 0; to < rank_count; ++to) {
            if (from == to) continue;
            const cudaError_t status = cudaDeviceEnablePeerAccess(to, 0);
            if (status != cudaSuccess && status != cudaErrorPeerAccessAlreadyEnabled) {
                std::fprintf(stderr, "peer access %d -> %d: %s\n", from, to,
                             cudaGetErrorString(status));
                return 1;
            }
            if (status == cudaErrorPeerAccessAlreadyEnabled) {
                CHECK(cudaGetLastError());
            }
        }
    }

    for (long long bytes : payloads) {
        std::vector<Rank> ranks(rank_count);
        for (int index = 0; index < rank_count; ++index) {
            CHECK(cudaSetDevice(index));
            ranks[index].index = index;
            open_rank(ranks[index], bytes);
        }
        // Each rank's peer buffer is the next rank's own, so the four peer
        // flows are a ring over the same fabric the combine would use.
        for (int index = 0; index < rank_count; ++index) {
            ranks[index].peer = ranks[(index + 1) % rank_count].own;
        }

        std::printf("\n=== %lld B/rank (%lld B aggregate) ===\n", bytes,
                    bytes * rank_count);

        // (ii) one rank, own DRAM in place: the per-link rate the aggregate
        // is compared against.
        {
            std::vector<Rank> one{ranks[0]};
            const Pattern pattern = run_on_ranks(one, bytes, [](Rank& rank, long long size) {
                CHECK(cudaSetDevice(rank.index));
                const long long count = size / 4;
                launch_read(rank.stream, rank.host_device, count, rank.sink);
                CHECK(cudaStreamSynchronize(rank.stream));
                for (int rep = 0; rep < reps; ++rep) {
                    cudaEvent_t start, stop;
                    CHECK(cudaEventCreate(&start));
                    CHECK(cudaEventCreate(&stop));
                    CHECK(cudaEventRecord(start, rank.stream));
                    launch_read(rank.stream, rank.host_device, count, rank.sink);
                    CHECK(cudaEventRecord(stop, rank.stream));
                    CHECK(cudaEventSynchronize(stop));
                    float millis = 0.0f;
                    CHECK(cudaEventElapsedTime(&millis, start, stop));
                    rank.samples_us.push_back(static_cast<double>(millis) * 1e3);
                    CHECK(cudaEventDestroy(start));
                    CHECK(cudaEventDestroy(stop));
                }
            });
            std::printf("%-12s | %8.2f MB/rank | %9.1f us | %6.2f GB/s/rank | "
                        "    1 flow (the number the aggregate is compared to)\n",
                        "own-1", static_cast<double>(bytes) / 1e6,
                        pattern.slowest_us, pattern.per_rank_gb_s());
        }

        // (i) four ranks, each reading its own DRAM in place, at once.
        {
            const Pattern pattern = run_on_ranks(ranks, bytes, [](Rank& rank, long long size) {
                const long long count = size / 4;
                launch_read(rank.stream, rank.host_device, count, rank.sink);
                CHECK(cudaStreamSynchronize(rank.stream));
                for (int rep = 0; rep < reps; ++rep) {
                    cudaEvent_t start, stop;
                    CHECK(cudaEventCreate(&start));
                    CHECK(cudaEventCreate(&stop));
                    CHECK(cudaEventRecord(start, rank.stream));
                    launch_read(rank.stream, rank.host_device, count, rank.sink);
                    CHECK(cudaEventRecord(stop, rank.stream));
                    CHECK(cudaEventSynchronize(stop));
                    float millis = 0.0f;
                    CHECK(cudaEventElapsedTime(&millis, start, stop));
                    rank.samples_us.push_back(static_cast<double>(millis) * 1e3);
                    CHECK(cudaEventDestroy(start));
                    CHECK(cudaEventDestroy(stop));
                }
            });
            print_row("own-kernel", pattern);
        }

        // (iv) four ranks, each copy engine moving its own pinned host buffer
        // to its own device buffer (the tier's DMA path).
        {
            const Pattern pattern = run_on_ranks(ranks, bytes, [](Rank& rank, long long size) {
                CHECK(cudaMemcpyAsync(rank.own, rank.host_pinned, size,
                                      cudaMemcpyHostToDevice, rank.stream));
                CHECK(cudaStreamSynchronize(rank.stream));
                for (int rep = 0; rep < reps; ++rep) {
                    cudaEvent_t start, stop;
                    CHECK(cudaEventCreate(&start));
                    CHECK(cudaEventCreate(&stop));
                    CHECK(cudaEventRecord(start, rank.stream));
                    CHECK(cudaMemcpyAsync(rank.own, rank.host_pinned, size,
                                          cudaMemcpyHostToDevice, rank.stream));
                    CHECK(cudaEventRecord(stop, rank.stream));
                    CHECK(cudaEventSynchronize(stop));
                    float millis = 0.0f;
                    CHECK(cudaEventElapsedTime(&millis, start, stop));
                    rank.samples_us.push_back(static_cast<double>(millis) * 1e3);
                    CHECK(cudaEventDestroy(start));
                    CHECK(cudaEventDestroy(stop));
                }
            });
            print_row("own-copy", pattern);
        }

        // (iii) four ranks, each kernel reading the NEXT rank's device buffer
        // over P2P: the product-exchange path, four flows at once.
        {
            const Pattern pattern = run_on_ranks(ranks, bytes, [](Rank& rank, long long size) {
                const long long count = size / 4;
                launch_read(rank.stream, rank.peer, count, rank.sink);
                CHECK(cudaStreamSynchronize(rank.stream));
                for (int rep = 0; rep < reps; ++rep) {
                    cudaEvent_t start, stop;
                    CHECK(cudaEventCreate(&start));
                    CHECK(cudaEventCreate(&stop));
                    CHECK(cudaEventRecord(start, rank.stream));
                    launch_read(rank.stream, rank.peer, count, rank.sink);
                    CHECK(cudaEventRecord(stop, rank.stream));
                    CHECK(cudaEventSynchronize(stop));
                    float millis = 0.0f;
                    CHECK(cudaEventElapsedTime(&millis, start, stop));
                    rank.samples_us.push_back(static_cast<double>(millis) * 1e3);
                    CHECK(cudaEventDestroy(start));
                    CHECK(cudaEventDestroy(stop));
                }
            });
            print_row("peer-kernel", pattern);
        }

        for (Rank& rank : ranks) {
            CHECK(cudaSetDevice(rank.index));
            close_rank(rank);
        }
    }
    return 0;
}
