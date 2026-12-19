// The device cost of one event pair around a launch, and where inside the pair
// it lands.
//
// The decode step's inter-launch gap census (`INFERNO_LAYER_GAPS`,
// `core/src/hw/kernel_family.zig`) reads every gap from the same event pair the
// family table brackets each launch with, so a gap it reports is **kernel-free
// stream time plus the bracket's own device work**. W10-BASE's wall difference
// (audited 22.444 ms against the clean 20.098 over 1,027 launches = 2.29 us a
// launch) is that bracket's total price; this probe splits it, because a gap
// census read as idle time is wrong by the share that lands in the gap.
//
// The sequence on the stream is `record(start_i); kernel_i; record(end_i)`, so
//   span_i = elapsed(start_i, end_i) = kernel + the bracket work in the span
//   gap_i  = elapsed(end_i, start_{i+1}) = idle + the bracket work in the gap
// and the clean cadence (`A`, no events) is the kernel's own time. Everything
// the device is charged for the pair is `(span + gap) - cadence_A`.
//
// The kernel spins for a fixed number of cycles so the **device** is always
// behind the host (a trivial kernel would be paced by the ~1.7 us launch call
// and the arm would measure the host, not the stream), and a short spin repeats
// the measurement at the duration a decode step's own kernels have.
//
//   nvcc -arch=sm_120a -O3 -o /tmp/event_bracket tools/bench/event_bracket.cu
//   tools/gpu-lock.sh /tmp/event_bracket

#include <cstdio>
#include <cstdint>
#include <vector>
#include <algorithm>

#include <cuda_runtime.h>

__global__ void spin(unsigned long long cycles, unsigned long long *out) {
    const unsigned long long begin = clock64();
    while (clock64() - begin < cycles) {
    }
    // Never taken by a block of at most 1024 threads, and the compiler cannot
    // prove it: keeps the loop and the clock read alive.
    if (threadIdx.x == 1234567) {
        *out = begin;
    }
}

namespace {

constexpr int launches = 256;
constexpr int repeats = 3;

struct Arm {
    double cadence_us = 0.0;
    double span_us = 0.0;
    double gap_us = 0.0;
};

/// One repetition with no events at all: the kernel's own cadence on the stream.
double cadencePlain(cudaStream_t stream, unsigned long long *out,
                    unsigned long long cycles) {
    // A warm-up launch so the first one's module load is not in the timing.
    spin<<<1, 1, 0, stream>>>(cycles, out);
    cudaStreamSynchronize(stream);
    cudaEvent_t start;
    cudaEvent_t end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);
    cudaEventRecord(start, stream);
    for (int i = 0; i < launches; i += 1) {
        spin<<<1, 1, 0, stream>>>(cycles, out);
    }
    cudaEventRecord(end, stream);
    cudaEventSynchronize(end);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, end);
    cudaEventDestroy(start);
    cudaEventDestroy(end);
    return static_cast<double>(ms) * 1000.0 / launches;
}

/// One repetition with an event pair around every launch: the cadence, the mean
/// span and the mean gap, all from the events the census would read.
Arm bracketPair(cudaStream_t stream, unsigned long long *out,
                unsigned long long cycles) {
    std::vector<cudaEvent_t> starts(launches);
    std::vector<cudaEvent_t> ends(launches);
    for (int i = 0; i < launches; i += 1) {
        cudaEventCreate(&starts[i]);
        cudaEventCreate(&ends[i]);
    }
    for (int i = 0; i < launches; i += 1) {
        cudaEventRecord(starts[i], stream);
        spin<<<1, 1, 0, stream>>>(cycles, out);
        cudaEventRecord(ends[i], stream);
    }
    cudaStreamSynchronize(stream);
    double span_sum = 0.0;
    double gap_sum = 0.0;
    for (int i = 0; i < launches; i += 1) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, starts[i], ends[i]);
        span_sum += static_cast<double>(ms) * 1000.0;
        if (i + 1 < launches) {
            cudaEventElapsedTime(&ms, ends[i], starts[i + 1]);
            gap_sum += static_cast<double>(ms) * 1000.0;
        }
    }
    Arm arm;
    arm.span_us = span_sum / launches;
    arm.gap_us = gap_sum / (launches - 1);
    arm.cadence_us = (span_sum + gap_sum) / launches;
    for (int i = 0; i < launches; i += 1) {
        cudaEventDestroy(starts[i]);
        cudaEventDestroy(ends[i]);
    }
    return arm;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

void report(const char *label, unsigned long long cycles) {
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    unsigned long long *out = nullptr;
    cudaMalloc(&out, sizeof(*out));

    std::vector<double> plain;
    std::vector<double> span;
    std::vector<double> gap;
    std::vector<double> cadence;
    for (int r = 0; r < repeats; r += 1) {
        plain.push_back(cadencePlain(stream, out, cycles));
        const Arm arm = bracketPair(stream, out, cycles);
        span.push_back(arm.span_us);
        gap.push_back(arm.gap_us);
        cadence.push_back(arm.cadence_us);
    }
    const double a = median(plain);
    const double b = median(cadence);
    const double s = median(span);
    const double g = median(gap);
    std::printf(
        "event bracket %s: spin %llu cycles, %d launches, median of %d\n"
        "  plain cadence   %.3f us/launch\n"
        "  bracketed       %.3f us/launch  (span %.3f + gap %.3f)\n"
        "  bracket cost    %.3f us/launch  (%.3f in the span, %.3f in the gap)\n",
        label, cycles, launches, repeats, a, b, s, g, b - a, s - a, g);
    cudaFree(out);
    cudaStreamDestroy(stream);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("event bracket: no device\n");
        return 1;
    }
    cudaSetDevice(0);
    // ~77 us a launch at a 2.6 GHz SM clock: the device is always behind the
    // host, so the cadence is the kernel's own.
    report("long", 200000);
    // ~5 us: the duration a decode step's own GEMVs have, where the host's
    // submission rate is closer to the device's.
    report("short", 12000);
    return 0;
}
