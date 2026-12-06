// Four-slice host->device fetch: does the box aggregate or contend? (lane DM)
//
// The question this answers, in one line: the expert path streams weights from
// host DRAM over PCIe, one card per ×4 slice under a single bifurcated ×16. A
// single card's slice measures ~7.11 GB/s, and the prefill target needs the
// four slices to reach ~28.4 GB/s **together** - so the number that decides
// the design is not any one slice's rate but whether four concurrent fetches
// add up or fight each other.
//
// Shape: one pinned host slab, shared by every active device, copied to a
// device buffer on that device's own stream. Every copy is launched before any
// is waited on, so the transfers overlap; the timed loop is
// launch-all-then-synchronise-all, exactly what a fetch ring does.
//
// Reported per arm as GB/s per slice and GB/s aggregate, over the engine's own
// slab size (2.77 MiB, run-log stage 73) and a large one (64 MiB) so a
// size-dependent number cannot be mistaken for a link number.
//
// Build: nvcc -arch=sm_120a -O2 -o four-slice-fetch four-slice-fetch.cu
// Run  : tools/gpu-lock.sh ./four-slice-fetch [--iters N]

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstddef>

#include <cuda_runtime.h>

namespace {

constexpr int kMaxDevices = 4;
constexpr int kWarmup = 3;

void check(cudaError_t status, const char* what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "four-slice-fetch: line %d %s: %s\n", line, what,
                     cudaGetErrorString(status));
        std::exit(2);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

/// One device's fetch lane: its stream and its destination buffer.
struct Lane {
    cudaStream_t stream = nullptr;
    void* device = nullptr;
};

/// Launches one slab copy on every lane 0..active-1. Nothing is waited on.
void launchAll(Lane* lanes, int active, void* host, std::size_t slab_bytes) {
    for (int lane = 0; lane < active; ++lane) {
        CHECK(cudaSetDevice(lane));
        CHECK(cudaMemcpyAsync(lanes[lane].device, host, slab_bytes,
                              cudaMemcpyHostToDevice, lanes[lane].stream));
    }
}

/// Waits for every lane 0..active-1. Called only after `launchAll`.
void syncAll(Lane* lanes, int active) {
    for (int lane = 0; lane < active; ++lane) {
        CHECK(cudaSetDevice(lane));
        CHECK(cudaStreamSynchronize(lanes[lane].stream));
    }
}

/// Seconds for the same transfer volume with the lanes taken one at a time:
/// launch and wait for lane 0, then lane 1, and so on. This is the control
/// that makes "concurrent" mean something - if the concurrent arm is not
/// faster than this one, the four streams are not actually overlapping.
double timeSerial(Lane* lanes, int active, void* host, std::size_t slab_bytes,
                  int count) {
    for (int it = 0; it < kWarmup; ++it) {
        for (int lane = 0; lane < active; ++lane) {
            launchAll(lanes + lane, 1, host, slab_bytes);
            syncAll(lanes + lane, 1);
        }
    }
    CHECK(cudaSetDevice(0));
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    CHECK(cudaEventRecord(start));
    for (int it = 0; it < count; ++it) {
        for (int lane = 0; lane < active; ++lane) {
            launchAll(lanes + lane, 1, host, slab_bytes);
            syncAll(lanes + lane, 1);
        }
    }
    CHECK(cudaSetDevice(0));
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float milliseconds = 0.0f;
    CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return static_cast<double>(milliseconds) / 1000.0;
}

/// Seconds for `count` slab copies per lane with `active` lanes in flight.
double timeArm(Lane* lanes, int active, void* host, std::size_t slab_bytes,
               int count) {
    for (int it = 0; it < kWarmup; ++it) {
        launchAll(lanes, active, host, slab_bytes);
        syncAll(lanes, active);
    }

    // The events belong to device 0's context, so they are created while it
    // is current and never recorded on another device.
    CHECK(cudaSetDevice(0));
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    CHECK(cudaEventRecord(start));
    for (int it = 0; it < count; ++it) {
        launchAll(lanes, active, host, slab_bytes);
        syncAll(lanes, active);
    }
    CHECK(cudaSetDevice(0));
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float milliseconds = 0.0f;
    CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    CHECK(cudaSetDevice(0));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return static_cast<double>(milliseconds) / 1000.0;
}

}  // namespace

int main(int argc, char** argv) {
    int iters = 40;
    for (int arg = 1; arg < argc; ++arg) {
        if (std::strcmp(argv[arg], "--iters") == 0 && arg + 1 < argc) {
            iters = std::atoi(argv[++arg]);
        } else {
            std::fprintf(stderr, "usage: four-slice-fetch [--iters N]\n");
            return 1;
        }
    }
    if (iters < 1) {
        std::fprintf(stderr, "four-slice-fetch: --iters must be positive\n");
        return 1;
    }

    int devices = 0;
    CHECK(cudaGetDeviceCount(&devices));
    if (devices < 2) {
        std::fprintf(stderr,
                     "four-slice-fetch: %d device(s); nothing to add up\n",
                     devices);
        return 1;
    }
    if (devices > kMaxDevices) {
        devices = kMaxDevices;
    }
    std::printf("four-slice-fetch: %d devices\n", devices);

    const std::size_t slabs[] = {2770 * 1024, 64 * 1024 * 1024};
    const int counts[] = {iters * 8, iters};

    for (std::size_t size_index = 0; size_index < 2; ++size_index) {
        const std::size_t slab_bytes = slabs[size_index];
        const int count = counts[size_index];

        // One pinned slab, shared by every lane: the same bytes each time, so
        // four host buffers fighting for DRAM cannot masquerade as contention.
        void* host = nullptr;
        CHECK(cudaHostAlloc(&host, slab_bytes, cudaHostAllocPortable));
        std::memset(host, 0x5a, slab_bytes);

        Lane lanes[kMaxDevices];
        for (int lane = 0; lane < devices; ++lane) {
            CHECK(cudaSetDevice(lane));
            CHECK(cudaStreamCreate(&lanes[lane].stream));
            CHECK(cudaMalloc(&lanes[lane].device, slab_bytes));
            // Touch every destination once so the first timed copy is not a
            // first-touch page mapping.
            CHECK(cudaMemcpy(lanes[lane].device, host, slab_bytes,
                             cudaMemcpyHostToDevice));
        }
        for (int lane = 0; lane < devices; ++lane) {
            CHECK(cudaSetDevice(lane));
            CHECK(cudaStreamSynchronize(lanes[lane].stream));
        }

        std::printf("slab %zu KiB, %d iterations per lane\n", slab_bytes / 1024,
                    count);
        double single_rate = 0.0;
        for (int active = 1; active <= devices; ++active) {
            const double seconds =
                timeArm(lanes, active, host, slab_bytes, count);
            const double per_lane =
                static_cast<double>(slab_bytes) * count / seconds / 1e9;
            if (active == 1) {
                single_rate = per_lane;
            }
            std::printf(
                "  %d slice(s): per slice %7.3f GB/s, aggregate %7.3f GB/s "
                "(%.2fx one slice)\n",
                active, per_lane, per_lane * active, per_lane / single_rate);
            std::fflush(stdout);
        }

        const double serial_seconds =
            timeSerial(lanes, devices, host, slab_bytes, count);
        const double serial_rate = static_cast<double>(slab_bytes) * count *
            devices / serial_seconds / 1e9;
        const double concurrent_seconds =
            timeArm(lanes, devices, host, slab_bytes, count);
        const double concurrent_rate = static_cast<double>(slab_bytes) *
            count * devices / concurrent_seconds / 1e9;
        std::printf(
            "  overlap check: %d lanes serialised %.3f GB/s, concurrent "
            "%.3f GB/s (%.2fx), wall %.3f s against %.3f s\n",
            devices, serial_rate, concurrent_rate,
            concurrent_rate / serial_rate, serial_seconds,
            concurrent_seconds);
        std::fflush(stdout);

        for (int lane = 0; lane < devices; ++lane) {
            CHECK(cudaSetDevice(lane));
            CHECK(cudaStreamDestroy(lanes[lane].stream));
            CHECK(cudaFree(lanes[lane].device));
        }
        CHECK(cudaFreeHost(host));
    }
    return 0;
}
