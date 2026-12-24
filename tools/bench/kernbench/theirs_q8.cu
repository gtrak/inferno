// W21-KERNBENCH, BASALT side: dense projections on int8 tensor cores (dense_tc / dense_tc_pair),
// plus the llama.cpp generic MMVQ for reference. GGUF Q8_0 blocks are the same 8 bits/weight as our
// q8 family; Q6_K rows are the 21 % byte lever on their side and are labelled as such.
#include <cstring>

#include "common.cuh"

#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/native_mmvq.hpp"

namespace {

constexpr int Q8_0 = 8;
constexpr int Q6_K = 14;

struct Weight {
    void *ptr = nullptr;
    size_t bytes = 0;
};

Weight ggml_weights(int type, int n_in, int n_out) {
    const size_t per_block = type == Q8_0 ? 34 : 210;
    const size_t block_elems = type == Q8_0 ? 32 : 256;
    Weight w;
    w.bytes = (size_t)n_out * (n_in / block_elems) * per_block;
    w.ptr = alloc_bytes(w.bytes, 0x11);
    return w;
}

}  // namespace

int main() {
    constexpr int EMB = 2560;
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    void *stream = (void *) st;
    const double empty = bench_us([]() { kernbench_empty_kernel<<<1, 32>>>(); });
    std::printf("# W21-KERNBENCH basalt dense TC (empty kernel bracket %.2f us)\n", empty);

    // out_proj: n_out 2560, n_in 6144
    for (int type : {Q8_0, Q6_K}) {
        Weight w = ggml_weights(type, 6144, 2560);
        float *x = static_cast<float *>(alloc_bytes(6144 * 4, 0x3f));
        float *y = static_cast<float *>(alloc_bytes(2560 * 4, 0));
        void *xq = alloc_bytes(basalt::kernels::native_q8_1_bytes(6144, 1), 0);
        const char *tag = type == Q8_0 ? "q8/out_proj" : "q6k/out_proj";
        if (!basalt::kernels::dense_tc_supported(type, 6144)) {
            std::printf("%-26s theirs  unsupported(type=%d)\n", tag, type);
            continue;
        }
        const double us = bench_us([&]() {
            basalt::kernels::native_quantize_q8_1(x, xq, 6144, 1, stream);
            basalt::kernels::dense_tc(type, w.ptr, xq, y, 6144, 2560, 1, stream);
        });
        report(tag, "theirs", us, (double)w.bytes);
        const double usq = bench_us([&]() { basalt::kernels::native_quantize_q8_1(x, xq, 6144, 1, stream); });
        report("q8/quantize_q8_1(6144)", "theirs", usq, 0.0);
    }

    // GDN qkv+z pair: n_in 2560, n_out 10240 and 6144, one activation quantization
    for (int type : {Q8_0, Q6_K}) {
        Weight w0 = ggml_weights(type, 2560, 10240);
        Weight w1 = ggml_weights(type, 2560, 6144);
        float *x = static_cast<float *>(alloc_bytes(2560 * 4, 0x3f));
        float *y0 = static_cast<float *>(alloc_bytes(10240 * 4, 0));
        float *y1 = static_cast<float *>(alloc_bytes(6144 * 4, 0));
        void *xq = alloc_bytes(basalt::kernels::native_q8_1_bytes(2560, 1), 0);
        const char *tag = type == Q8_0 ? "q8/gdn_qkv_z_pair" : "q6k/gdn_qkv_z_pair";
        if (!basalt::kernels::dense_tc_pair_supported(type, type, 2560)) {
            std::printf("%-26s theirs  unsupported pair(type=%d)\n", tag, type);
            continue;
        }
        const double us = bench_us([&]() {
            basalt::kernels::native_quantize_q8_1(x, xq, 2560, 1, stream);
            basalt::kernels::dense_tc_pair(type, w0.ptr, y0, 10240, type, w1.ptr, y1, 6144, xq, 2560, 1, stream);
        });
        report(tag, "theirs", us, (double)(w0.bytes + w1.bytes));
    }

    // QSA q/k/v: n_in 2560, n_out 12288
    {
        Weight w = ggml_weights(Q8_0, 2560, 12288);
        float *x = static_cast<float *>(alloc_bytes(2560 * 4, 0x3f));
        float *y = static_cast<float *>(alloc_bytes(12288 * 4, 0));
        void *xq = alloc_bytes(basalt::kernels::native_q8_1_bytes(2560, 1), 0);
        const double us = bench_us([&]() {
            basalt::kernels::native_quantize_q8_1(x, xq, 2560, 1, stream);
            basalt::kernels::dense_tc(Q8_0, w.ptr, xq, y, 2560, 12288, 1, stream);
        });
        report("q8/qsa_qkv", "theirs", us, (double)w.bytes);
    }

    // shared expert gate/up pair: n_in 2560, n_out 640 each
    {
        Weight w0 = ggml_weights(Q8_0, 2560, 640);
        Weight w1 = ggml_weights(Q8_0, 2560, 640);
        float *x = static_cast<float *>(alloc_bytes(2560 * 4, 0x3f));
        float *y0 = static_cast<float *>(alloc_bytes(640 * 4, 0));
        float *y1 = static_cast<float *>(alloc_bytes(640 * 4, 0));
        void *xq = alloc_bytes(basalt::kernels::native_q8_1_bytes(2560, 1), 0);
        const double us = bench_us([&]() {
            basalt::kernels::native_quantize_q8_1(x, xq, 2560, 1, stream);
            basalt::kernels::dense_tc_pair(Q8_0, w0.ptr, y0, 640, Q8_0, w1.ptr, y1, 640, xq, 2560, 1, stream);
        });
        report("q8/shared_gate_up", "theirs", us, (double)(w0.bytes + w1.bytes));
    }

    // llama.cpp generic MMVQ, same Q8_0 out_proj
    {
        Weight w = ggml_weights(Q8_0, 6144, 2560);
        float *x = static_cast<float *>(alloc_bytes(6144 * 4, 0x3f));
        float *y = static_cast<float *>(alloc_bytes(2560 * 4, 0));
        void *xq = alloc_bytes(basalt::kernels::native_q8_1_bytes(6144, 1), 0);
        const double us = bench_us([&]() {
            basalt::kernels::native_quantize_q8_1(x, xq, 6144, 1, stream);
            basalt::kernels::native_mmvq(Q8_0, w.ptr, xq, y, 6144, 2560, 1, stream);
        });
        report("q8/out_proj_mmvq", "theirs", us, (double)w.bytes);
    }
    CK(cudaDeviceSynchronize());
    return 0;
}
