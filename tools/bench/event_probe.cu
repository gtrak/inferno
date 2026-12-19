// W13-OMEAS follow-up probe: where does the event-bracket's device time sit,
// and what does a run of consecutive event records cost on the stream?
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

__global__ void spin(unsigned long long cycles, unsigned long long *out) {
    const unsigned long long begin = clock64();
    while (clock64() - begin < cycles) {}
    if (threadIdx.x == 1234567) *out = begin;
}

namespace {
constexpr int launches = 256;
constexpr int repeats = 3;

enum class Mode { plain, pair, before, after, nine_after, nine_before };

double run(cudaStream_t stream, unsigned long long *out, unsigned long long cycles,
           Mode mode) {
    cudaEvent_t ev[12];
    for (int i = 0; i < 12; i += 1) cudaEventCreate(&ev[i]);
    // warm-up one launch
    spin<<<1, 1, 0, stream>>>(cycles, out);
    cudaStreamSynchronize(stream);
    cudaEventRecord(ev[11], stream);
    for (int i = 0; i < launches; i += 1) {
        switch (mode) {
            case Mode::plain:
                spin<<<1, 1, 0, stream>>>(cycles, out);
                break;
            case Mode::pair:
                cudaEventRecord(ev[0], stream);
                spin<<<1, 1, 0, stream>>>(cycles, out);
                cudaEventRecord(ev[1], stream);
                break;
            case Mode::before:
                cudaEventRecord(ev[0], stream);
                spin<<<1, 1, 0, stream>>>(cycles, out);
                break;
            case Mode::after:
                spin<<<1, 1, 0, stream>>>(cycles, out);
                cudaEventRecord(ev[1], stream);
                break;
            case Mode::nine_after:
                spin<<<1, 1, 0, stream>>>(cycles, out);
                for (int k = 0; k < 9; k += 1) cudaEventRecord(ev[k], stream);
                break;
            case Mode::nine_before:
                for (int k = 0; k < 9; k += 1) cudaEventRecord(ev[k], stream);
                spin<<<1, 1, 0, stream>>>(cycles, out);
                break;
        }
    }
    cudaEventRecord(ev[10], stream);
    cudaEventSynchronize(ev[10]);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev[11], ev[10]);
    for (int i = 0; i < 12; i += 1) cudaEventDestroy(ev[i]);
    return static_cast<double>(ms) * 1000.0 / launches;
}

void report(const char *label, unsigned long long cycles) {
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    unsigned long long *out = nullptr;
    cudaMalloc(&out, sizeof(*out));
    const Mode modes[] = {Mode::plain, Mode::pair, Mode::before, Mode::after,
                          Mode::nine_after, Mode::nine_before};
    const char *names[] = {"plain", "pair(start+kernel+end)", "before(ev+kernel)",
                           "after(kernel+ev)", "nine_after(kernel+9ev)",
                           "nine_before(9ev+kernel)"};
    double base = 0.0;
    for (int m = 0; m < 6; m += 1) {
        std::vector<double> vals;
        for (int r = 0; r < repeats; r += 1) {
            vals.push_back(run(stream, out, cycles, modes[m]));
        }
        std::sort(vals.begin(), vals.end());
        const double med = vals[vals.size() / 2];
        if (m == 0) base = med;
        std::printf("event probe %s %-22s: %.3f us/iter (delta %+.3f)\n",
                    label, names[m], med, med - base);
    }
    cudaFree(out);
    cudaStreamDestroy(stream);
}
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("event probe: no device\n");
        return 1;
    }
    cudaSetDevice(0);
    report("long", 200000);
    report("short", 12000);
    return 0;
}
