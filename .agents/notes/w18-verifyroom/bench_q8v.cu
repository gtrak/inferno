// W18-VERIFYROOM screening bench: `gemv_q8_rows_shared_f16` at the GDN shapes,
// shipped generic 9-row body vs exact m=3 single-tile bodies at 256/128/64
// thread blocks (32/16/8 output rows a block).
//
//   nvcc -gencode arch=compute_120a,code=sm_120a -O3 -D__CUDA_ARCH_SPECIFIC__ \
//        -Xptxas -v -o /tmp/w18-verifyroom/bench_q8v /tmp/w18-verifyroom/bench_q8v.cu

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "/home/gary/dev/inferno/.agents/worktrees/slot-16/core/src/kernels/gemv.cu"

namespace {

constexpr int kMatrices = 8;
void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "bench-q8v: line %d %s: %s\n", line, what, cudaGetErrorString(status));
        std::exit(1);
    }
}
#define CHECK(call) check((call), #call, __LINE__)
uint32_t next(uint32_t *s) { *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 17; return *s ^= *s >> 5; }
float uf(uint32_t *s) { return static_cast<float>(next(s) & 0xffffffu) / 16777216.0f - 0.5f; }

// Exact m=3 body, RowsPerBlock output rows a block (warps * 4).
template <int RowsPerBlock>
__device__ __forceinline__ void shared_m3_body(
    const int8_t *__restrict__ w, const __half *__restrict__ w_scale,
    const __nv_bfloat16 *__restrict__ x, __nv_bfloat16 *__restrict__ y,
    int n, int k, int y_row_stride, int y_first) {
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.y), RowsPerBlock);
    if (slot.row >= n) return;
    const int8_t *w_row = w + static_cast<size_t>(slot.row) * static_cast<size_t>(k);
    const __half *s_row = w_scale + static_cast<size_t>(slot.row) *
                                      static_cast<size_t>(k / q8_block_elems);
    const int units = k / 16;
    float acc[3] = {0.0f, 0.0f, 0.0f};
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const int ahead = unit + 2 * gemv_lanes_per_row;
        if (gridDim.y * 8 <= 36 * 24 && ahead < units) {
            const void *weight_line = w_row + ahead * 16;
            const void *scale_line = s_row + ahead / q8_units_per_block;
            asm volatile("prefetch.global.L2 [%0];\n" ::"l"(weight_line));
            asm volatile("prefetch.global.L2 [%0];\n" ::"l"(scale_line));
        }
        const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        float weight[16];
        decode_q8_16(packed, weight);
        const float block_scale = q8_scale_value(s_row[unit / q8_units_per_block]);
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const __nv_bfloat16 *column = x + static_cast<size_t>(t) *
                                              static_cast<size_t>(k) +
                                          unit * 16;
            acc[t] = fmaf(q8_shared_unit<__nv_bfloat16>(weight, column),
                          block_scale, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < 3; ++t) {
        const float total = reduce_row_group(acc[t], slot.group_mask);
        if (slot.chunk_lane == 0) {
            y[static_cast<size_t>(t) * static_cast<size_t>(y_row_stride) +
              static_cast<size_t>(y_first) + slot.row] =
                __float2bfloat16_rn(total);
        }
    }
}

template <int RowsPerBlock, int Threads, int MinBlocks>
__global__ void __launch_bounds__(Threads, MinBlocks)
cand_m3(const int8_t *__restrict__ w, const __half *__restrict__ w_scale,
        const __nv_bfloat16 *__restrict__ x, __nv_bfloat16 *__restrict__ y,
        int n, int k, int y_row_stride, int y_first) {
    shared_m3_body<RowsPerBlock>(w, w_scale, x, y, n, k, y_row_stride, y_first);
}

struct Shape { const char *name; int n; int k; };
int g_n = 0, g_k = 0;
int8_t *g_w[kMatrices]; __half *g_s[kMatrices];
__nv_bfloat16 *g_x = nullptr; __nv_bfloat16 *g_y = nullptr; __nv_bfloat16 *g_yref = nullptr;

void shipped(int i) {
    const int blocks = (g_n + gemv_rows_per_block - 1) / gemv_rows_per_block;
    gemv_q8_rows_shared_f16<<<dim3(1, blocks, 1), gemv_block_threads>>>(
        g_w[i], g_s[i], g_x, g_y, g_n, g_k, 3, g_n, 0);
}
void m3_256(int i) {
    const int blocks = (g_n + 32 - 1) / 32;
    cand_m3<32, 256, 4><<<dim3(1, blocks, 1), 256>>>(g_w[i], g_s[i], g_x, g_y, g_n, g_k, g_n, 0);
}
void m3_256_5(int i) {
    const int blocks = (g_n + 32 - 1) / 32;
    cand_m3<32, 256, 5><<<dim3(1, blocks, 1), 256>>>(g_w[i], g_s[i], g_x, g_y, g_n, g_k, g_n, 0);
}
void m3_128(int i) {
    const int blocks = (g_n + 16 - 1) / 16;
    cand_m3<16, 128, 8><<<dim3(1, blocks, 1), 128>>>(g_w[i], g_s[i], g_x, g_y, g_n, g_k, g_n, 0);
}
void m3_128_11(int i) {
    const int blocks = (g_n + 16 - 1) / 16;
    cand_m3<16, 128, 11><<<dim3(1, blocks, 1), 128>>>(g_w[i], g_s[i], g_x, g_y, g_n, g_k, g_n, 0);
}
void m3_64(int i) {
    const int blocks = (g_n + 8 - 1) / 8;
    cand_m3<8, 64, 16><<<dim3(1, blocks, 1), 64>>>(g_w[i], g_s[i], g_x, g_y, g_n, g_k, g_n, 0);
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
        float ms = 0.0f; CHECK(cudaEventElapsedTime(&ms, a, b));
        samples.push_back(ms * 1000.0 / iters);
    }
    CHECK(cudaEventDestroy(a)); CHECK(cudaEventDestroy(b));
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}
size_t compare(const void *a, const void *b, size_t bytes) {
    const unsigned char *x = static_cast<const unsigned char *>(a);
    const unsigned char *y = static_cast<const unsigned char *>(b);
    size_t d = 0; for (size_t i = 0; i < bytes; ++i) d += x[i] != y[i]; return d;
}
}  // namespace

int main(int argc, char **argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 100;
    const Shape shapes[] = {{"qkv", 10240, 2560}, {"z", 6144, 2560}, {"out", 2560, 6144}};
    uint32_t s = 0xabc123u;
    for (auto &sh : shapes) {
        g_n = sh.n; g_k = sh.k;
        const size_t welems = static_cast<size_t>(sh.n) * sh.k;
        std::vector<int8_t> hw(welems);
        std::vector<__half> hs(welems / q8_block_elems);
        for (auto &v : hw) v = static_cast<int8_t>((next(&s) % 255) - 127);
        for (auto &v : hs) v = __float2half(0.01f * (1.0f + (next(&s) & 0xff) / 256.0f));
        std::vector<__nv_bfloat16> hx(3 * sh.k), hy(3 * sh.n);
        for (auto &v : hx) v = __float2bfloat16(uf(&s));
        for (int i = 0; i < kMatrices; ++i) {
            CHECK(cudaMalloc(&g_w[i], welems));
            CHECK(cudaMalloc(&g_s[i], sizeof(__half) * hs.size()));
            CHECK(cudaMemcpy(g_w[i], hw.data(), welems, cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(g_s[i], hs.data(), sizeof(__half) * hs.size(), cudaMemcpyHostToDevice));
        }
        CHECK(cudaMalloc(&g_x, sizeof(__nv_bfloat16) * hx.size()));
        CHECK(cudaMalloc(&g_y, sizeof(__nv_bfloat16) * hy.size()));
        CHECK(cudaMalloc(&g_yref, sizeof(__nv_bfloat16) * hy.size()));
        CHECK(cudaMemcpy(g_x, hx.data(), sizeof(__nv_bfloat16) * hx.size(), cudaMemcpyHostToDevice));
        CHECK(cudaMemset(g_yref, 0, sizeof(__nv_bfloat16) * hy.size()));
        shipped(0);
        CHECK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> href(hy.size());
        CHECK(cudaMemcpy(href.data(), g_y, sizeof(__nv_bfloat16) * hy.size(), cudaMemcpyDeviceToHost));
        std::printf("\n== %s n=%d k=%d rows=3 weight %.2f MB\n", sh.name, sh.n, sh.k, welems * 1.0625 / 1e6);
        std::printf("%-12s %10s %10s %9s %10s\n", "arm", "us", "GB/s", "%ceil", "words differ");
        struct Arm { const char *name; void (*fn)(int); };
        Arm arms[] = {{"shipped", shipped}, {"m3_256", m3_256}, {"m3_256_5", m3_256_5},
                      {"m3_128", m3_128}, {"m3_128_11", m3_128_11}, {"m3_64", m3_64}};
        for (auto &arm : arms) {
            CHECK(cudaMemset(g_y, 0, sizeof(__nv_bfloat16) * hy.size()));
            arm.fn(0); CHECK(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> hout(hy.size());
            CHECK(cudaMemcpy(hout.data(), g_y, sizeof(__nv_bfloat16) * hy.size(), cudaMemcpyDeviceToHost));
            size_t d = compare(href.data(), hout.data(), sizeof(__nv_bfloat16) * 3 * sh.n);
            const double us = time_plain(arm.fn, iters);
            const double gbps = welems * 1.0625 / 1e3 / us;
            std::printf("%-12s %10.2f %10.1f %8.1f%% %10zu\n", arm.name, us, gbps, gbps / 474.3 * 100, d);
        }
        for (int i = 0; i < kMatrices; ++i) { cudaFree(g_w[i]); cudaFree(g_s[i]); }
        cudaFree(g_x); cudaFree(g_y); cudaFree(g_yref);
    }
    return 0;
}
