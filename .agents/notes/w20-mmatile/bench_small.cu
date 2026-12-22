// W20-MMATILE screening bench: the small-N int8 dense tile
// (`gemv_q8_rows_mma32_small*`) against the shipped verify-rows FFMA kernels at
// the verify shapes and rows 2/3/5, with the word-identity check that licenses
// the tiling: the small tile's product must be bit-identical to the shipped
// 64x64 `gemv_q8_rows_mma32_staged_f32x_f16` on the same rows and the same
// `Q8_1` codes.
//
//   nvcc -gencode arch=compute_120a,code=sm_120a -O3 -D__CUDA_ARCH_SPECIFIC__ \
//        -Xptxas -v -o /tmp/w20-mmatile/bench_small /tmp/w20-mmatile/bench_small.cu
//   tools/gpu-lock.sh /tmp/w20-mmatile/bench_small 100

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "/home/gary/dev/inferno/.agents/worktrees/slot-20/core/src/kernels/gemv.cu"

namespace {

constexpr int kMatrices = 8;

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "bench-small: line %d %s: %s\n", line, what,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}
#define CHECK(call) check((call), #call, __LINE__)

uint32_t next(uint32_t *s) { *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; return *s; }

struct Shape {
    const char *name;
    int n;
    int k;
    bool bf16;      // activation dtype
    int family;     // 0 f32x shared rows2, 1 f32x split, 2 q8 rows shared (bf16)
};
const Shape kShapes[] = {
    {"o_proj", 2560, 6144, false, 0},
    {"shared_down", 2560, 640, false, 0},
    {"qkv", 10240, 2560, true, 2},
    {"z", 6144, 2560, true, 2},
    {"kv", 512, 2560, false, 1},
};

int8_t *g_w[kMatrices];
__half *g_s[kMatrices];
void *g_x = nullptr;
void *g_y = nullptr;
int8_t *g_plane = nullptr;
float *g_plane_scale = nullptr;
int g_n = 0, g_k = 0, g_rows = 3;
bool g_bf16 = false;
int g_family = 0;

void shipped(int i) {
    if (g_family == 0) {
        gemv_q8_rows_f32x_shared_rows2_f16<<<dim3(1, (g_n + 63) / 64, 1), gemv_block_threads>>>(
            g_w[i], g_s[i], reinterpret_cast<const float *>(g_x),
            reinterpret_cast<float *>(g_y), g_n, g_k, g_rows, g_n, 0);
    } else if (g_family == 1) {
        gemv_q8_rows_f32x_split_f16<<<dim3((g_n + 7) / 8, g_rows, 1), 64>>>(
            g_w[i], g_s[i], reinterpret_cast<const float *>(g_x),
            reinterpret_cast<float *>(g_y), g_n, g_k, g_rows, nullptr, nullptr,
            g_n, 0, nullptr, nullptr, nullptr, 0, 0);
    } else {
        if (g_rows == 3 && g_n > 4096) {
            gemv_q8_rows_shared_m3_16_f16<<<dim3(1, (g_n + 15) / 16, 1), 128>>>(
                g_w[i], g_s[i], reinterpret_cast<const __nv_bfloat16 *>(g_x),
                reinterpret_cast<__nv_bfloat16 *>(g_y), g_n, g_k, g_rows, g_n, 0);
        } else {
            gemv_q8_rows_shared_f16<<<dim3(1, (g_n + 31) / 32, 1), gemv_block_threads>>>(
                g_w[i], g_s[i], reinterpret_cast<const __nv_bfloat16 *>(g_x),
                reinterpret_cast<__nv_bfloat16 *>(g_y), g_n, g_k, g_rows, g_n, 0);
        }
    }
}

void small(int i) {
    const dim3 grid((g_n + q8_small_block_rows - 1) / q8_small_block_rows, 1, 1);
    if (g_bf16) {
        gemv_q8_rows_mma32_small_f16<<<grid, q8_small_threads>>>(
            g_w[i], g_s[i], reinterpret_cast<const __nv_bfloat16 *>(g_x),
            reinterpret_cast<__nv_bfloat16 *>(g_y), g_n, g_k, g_rows, g_n, 0);
    } else {
        gemv_q8_rows_mma32_small_f32x_f16<<<grid, q8_small_threads>>>(
            g_w[i], g_s[i], reinterpret_cast<const float *>(g_x),
            reinterpret_cast<float *>(g_y), g_n, g_k, g_rows, g_n, 0);
    }
}

// The shipped 64x64 tile over the same codes: the identity oracle for the
// tiling (its own arithmetic is gated against the CPU reference already).
void staged_reference(int i) {
    const int groups = (g_k / q8_block_elems) / q8_quantize_warps;
    gemv_q8_quantize_rows_f32<<<g_rows * groups, q8_quantize_threads>>>(
        reinterpret_cast<const float *>(g_x), g_plane, g_plane_scale, g_k,
        g_rows);
    gemv_q8_rows_mma32_staged_f32x_f16<<<dim3((g_n + 63) / 64, 1, 1), q8_mma_threads>>>(
        g_w[i], g_s[i], g_plane, g_plane_scale,
        reinterpret_cast<float *>(g_y), g_n, g_k, g_rows, nullptr, nullptr,
        g_n, 0);
}

double time_plain(void (*fn)(int), int iters) {
    cudaEvent_t a{}, b{};
    CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    std::vector<double> samples;
    for (int r = 0; r < 6; ++r) {
        for (int i = 0; i < 8; ++i) fn(i % kMatrices);
        CHECK(cudaEventRecord(a));
        for (int i = 0; i < iters; ++i) fn(i % kMatrices);
        CHECK(cudaEventRecord(b));
        CHECK(cudaEventSynchronize(b));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, a, b));
        samples.push_back(ms * 1000.0 / iters);
    }
    CHECK(cudaEventDestroy(a)); CHECK(cudaEventDestroy(b));
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

}  // namespace

int main(int argc, char **argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 100;
    const char *only = argc > 2 ? argv[2] : nullptr;
    uint32_t s = 0x1234567u;
    for (const auto &sh : kShapes) {
        if (only && std::strcmp(only, sh.name) != 0) continue;
        g_n = sh.n; g_k = sh.k; g_bf16 = sh.bf16; g_family = sh.family;
        const size_t welems = static_cast<size_t>(sh.n) * sh.k;
        std::vector<int8_t> hw(welems);
        std::vector<__half> hs(welems / q8_block_elems);
        for (auto &v : hw) v = static_cast<int8_t>((next(&s) % 255) - 127);
        for (auto &v : hs) v = __float2half(0.01f * (1.0f + (next(&s) & 0xff) / 256.0f));
        const size_t xelems = 5 * sh.k;
        const size_t yelems = 5 * sh.n;
        std::vector<float> hxf(xelems);
        std::vector<__nv_bfloat16> hxb(xelems);
        for (size_t i = 0; i < xelems; ++i) {
            const float v = (static_cast<float>(next(&s) & 0xffff) / 65536.0f) - 0.5f;
            hxf[i] = v;
            hxb[i] = __float2bfloat16(v);
        }
        for (int i = 0; i < kMatrices; ++i) {
            CHECK(cudaMalloc(&g_w[i], welems));
            CHECK(cudaMalloc(&g_s[i], sizeof(__half) * hs.size()));
            CHECK(cudaMemcpy(g_w[i], hw.data(), welems, cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(g_s[i], hs.data(), sizeof(__half) * hs.size(), cudaMemcpyHostToDevice));
        }
        const size_t xbytes = (sh.bf16 ? sizeof(__nv_bfloat16) : sizeof(float)) * xelems;
        const size_t ybytes = (sh.bf16 ? sizeof(__nv_bfloat16) : sizeof(float)) * yelems;
        CHECK(cudaMalloc(&g_x, xbytes));
        CHECK(cudaMalloc(&g_y, ybytes));
        CHECK(cudaMalloc(&g_plane, static_cast<size_t>(sh.k) * 5));
        CHECK(cudaMalloc(&g_plane_scale, static_cast<size_t>(sh.k / 32) * 5 * sizeof(float)));
        if (sh.bf16) {
            CHECK(cudaMemcpy(g_x, hxb.data(), xbytes, cudaMemcpyHostToDevice));
        } else {
            CHECK(cudaMemcpy(g_x, hxf.data(), xbytes, cudaMemcpyHostToDevice));
        }

        for (int rows : {2, 3, 5}) {
            g_rows = rows;
            // Identity oracle: the 64x64 staged tile (f32 activations only).
            std::vector<float> href(ybytes / sizeof(float));
            size_t differ = 0;
            if (!sh.bf16) {
                CHECK(cudaMemset(g_y, 0, ybytes));
                staged_reference(0);
                CHECK(cudaDeviceSynchronize());
                CHECK(cudaMemcpy(href.data(), g_y, ybytes, cudaMemcpyDeviceToHost));
                CHECK(cudaMemset(g_y, 0, ybytes));
                small(0);
                CHECK(cudaDeviceSynchronize());
                std::vector<float> hout(ybytes / sizeof(float));
                CHECK(cudaMemcpy(hout.data(), g_y, ybytes, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < static_cast<size_t>(rows) * sh.n; ++i) {
                    differ += std::memcmp(&href[i], &hout[i], 4) != 0;
                }
            }
            const double us_ship = time_plain(shipped, iters);
            const double us_small = time_plain(small, iters);
            const double mb = static_cast<double>(welems) * 1.0625 / 1e6;
            std::printf("%-12s n=%-6d k=%-5d rows=%d  weight %6.2f MB | shipped %8.2f us (%6.1f GB/s %5.1f%%) | small %8.2f us (%6.1f GB/s %5.1f%%) | %5.2fx | identity %s (%zu)\n",
                        sh.name, sh.n, sh.k, rows, mb, us_ship, mb / us_ship * 1e3,
                        (mb / us_ship * 1e3) / 474.3 * 100.0, us_small,
                        mb / us_small * 1e3, (mb / us_small * 1e3) / 474.3 * 100.0,
                        us_ship / us_small,
                        sh.bf16 ? "n/a" : (differ ? "DIFFER" : "equal"), differ);
        }
        for (int i = 0; i < kMatrices; ++i) { cudaFree(g_w[i]); cudaFree(g_s[i]); }
        cudaFree(g_x); cudaFree(g_y); cudaFree(g_plane); cudaFree(g_plane_scale);
    }
    return 0;
}
