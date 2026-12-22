// W20-MMATILE companion screen: is the verify rows' room a **tiling** problem
// (the int8 MMA tile) or a **grid** problem (wave quantisation of the FFMA
// shared-band rows kernel)?
//
// `gemv_q8_rows_f32x_shared_rows2_f16` covers `gemv_rows_per_block * 2` = 64
// output rows a block on 256 threads, so `n` 2,560 - the shared expert's `down`
// and the indexed attention's `o_proj` - is **40 blocks on a 36-SM card**: one
// block on 32 SMs and two on 4, i.e. a 55 % wave, which is exactly the 53 % of
// the 474.3 GB/s ceiling the verify table measures it at (250 GB/s, 62.95 us).
//
// This screen runs the same arithmetic (the shipped `q8_rows_f32x_shared_r2_entry`
// body, `dot_q8_16_f32x`'s order, `reduce_row_group`) at three grid shapes:
//
//   ship     the shipped kernel (64 rows a block, 256 threads)
//   b32      32 rows a block, 256 threads
//   b16      16 rows a block, 128 threads
//
// Every arm must be **bit-identical** to `ship`: the arithmetic is not touched,
// only which block an output row lands in. If `b16` wins here, the dense q8
// verify room is a grid fix and not an arithmetic one.
//
//   nvcc -gencode arch=compute_120a,code=sm_120a -O3 -D__CUDA_ARCH_SPECIFIC__ \
//        -Xptxas -v -o /tmp/w20-mmatile/bench_grid /tmp/w20-mmatile/bench_grid.cu
//   tools/gpu-lock.sh /tmp/w20-mmatile/bench_grid 100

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
        std::fprintf(stderr, "bench-grid: line %d %s: %s\n", line, what,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}
#define CHECK(call) check((call), #call, __LINE__)

uint32_t next(uint32_t *s) { *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; return *s; }

// `q8_rows_f32x_shared_r2_entry`'s body with the warp count and the rows a lane
// carries as parameters. `row_slot_at` puts `kWarps * gemv_rows_per_warp` rows
// in a block's first layer (`kSpan`), and each lane carries `kRowsPerLane` of
// them `kSpan` apart, so a block owns `kSpan * kRowsPerLane` output rows.
template <int kWarps, int kRowsPerLane>
__device__ __forceinline__ void shared_r2_grid(
    const int8_t *__restrict__ w, const __half *__restrict__ w_scale,
    const float *__restrict__ x, float *__restrict__ y, int n, int k, int m,
    int y_row_stride, int y_first) {
    constexpr int kSpan = kWarps * gemv_rows_per_warp;
    // `row_slot_at`'s second argument is the **block stride**, and a block covers
    // two layers of `kSpan` rows (`row0` and `row0 + kSpan`), so the stride is
    // twice the layer - the shipped kernel passes `gemv_rows_per_block * 2` for
    // the same reason.
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.y), 2 * kSpan);
    if (slot.row >= n || m <= 0 || m > gemv_shared_tokens_max) return;
    const int units = k / 16;
    const int row0 = slot.row;
    const int row1 = slot.row + kSpan;
    static_assert(kRowsPerLane == 2, "the shipped body carries two rows a lane");
    const bool live1 = row1 < n;
    const int8_t *w0 = w + static_cast<size_t>(row0) * static_cast<size_t>(k);
    const int8_t *w1 = live1 ? w + static_cast<size_t>(row1) * static_cast<size_t>(k) : w0;
    const __half *s0 = w_scale + static_cast<size_t>(row0) * static_cast<size_t>(k / q8_block_elems);
    const __half *s1 = live1 ? w_scale + static_cast<size_t>(row1) * static_cast<size_t>(k / q8_block_elems) : s0;
    float acc0[gemv_shared_tokens_max];
    float acc1[gemv_shared_tokens_max];
#pragma unroll
    for (int t = 0; t < gemv_shared_tokens_max; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 c0 = *reinterpret_cast<const uint4 *>(w0 + unit * 16);
        const uint4 c1 = live1 ? *reinterpret_cast<const uint4 *>(w1 + unit * 16) : c0;
        const float b0 = q8_scale_value(s0[unit / q8_units_per_block]);
        const float b1 = live1 ? q8_scale_value(s1[unit / q8_units_per_block]) : b0;
#pragma unroll
        for (int t = 0; t < gemv_shared_tokens_max; ++t) {
            if (t < m) {
                const float *column = x + static_cast<size_t>(t) * static_cast<size_t>(k) + unit * 16;
                float value[16];
#pragma unroll
                for (int e = 0; e < 16; ++e) value[e] = column[e];
                acc0[t] = fmaf(dot_q8_16_f32x(c0, value), b0, acc0[t]);
                if (live1) acc1[t] = fmaf(dot_q8_16_f32x(c1, value), b1, acc1[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < gemv_shared_tokens_max; ++t) {
        if (t < m) {
            const size_t base = static_cast<size_t>(t) * static_cast<size_t>(y_row_stride) + static_cast<size_t>(y_first);
            const float total0 = reduce_row_group(acc0[t], slot.group_mask);
            if (slot.chunk_lane == 0) y[base + row0] = total0;
            if (live1) {
                const float total1 = reduce_row_group(acc1[t], slot.group_mask);
                if (slot.chunk_lane == 0) y[base + row1] = total1;
            }
        }
    }
}

template <int kWarps, int kRowsPerLane>
__global__ void __launch_bounds__(kWarps * 32)
cand(const int8_t *__restrict__ w, const __half *__restrict__ w_scale,
     const float *__restrict__ x, float *__restrict__ y, int n, int k, int m,
     int y_row_stride, int y_first) {
    shared_r2_grid<kWarps, kRowsPerLane>(w, w_scale, x, y, n, k, m, y_row_stride,
                                         y_first);
}

struct Shape { const char *name; int n; int k; };
const Shape kShapes[] = {{"o_proj", 2560, 6144},
                         {"shared_down", 2560, 640},
                         // not a verify shape today (n > rows_split_max_n 640
                         // is 2,560 only) - measured so the eight-row grid is
                         // not adopted blind for a wider `n`
                         {"z_like", 6144, 2560},
                         {"qkv_like", 10240, 2560}};

int8_t *g_w[kMatrices];
__half *g_s[kMatrices];
float *g_x = nullptr;
float *g_y = nullptr;
int g_n = 0, g_k = 0, g_rows = 3;

void shipped(int i) {
    gemv_q8_rows_f32x_shared_rows2_f16<<<dim3(1, (g_n + 63) / 64, 1), 256>>>(
        g_w[i], g_s[i], g_x, g_y, g_n, g_k, g_rows, g_n, 0);
}
// 4 warps (128 threads): 16 rows a layer, 32 rows a block -> 80 blocks at 2560.
void b32(int i) {
    cand<4, 2><<<dim3(1, (g_n + 31) / 32, 1), 128>>>(
        g_w[i], g_s[i], g_x, g_y, g_n, g_k, g_rows, g_n, 0);
}
// 2 warps (64 threads): 8 rows a layer, 16 rows a block -> 160 blocks at 2560.
void b16(int i) {
    cand<2, 2><<<dim3(1, (g_n + 15) / 16, 1), 64>>>(
        g_w[i], g_s[i], g_x, g_y, g_n, g_k, g_rows, g_n, 0);
}
// 1 warp (32 threads): 4 rows a layer, 8 rows a block -> 320 blocks at 2560.
void b8(int i) {
    cand<1, 2><<<dim3(1, (g_n + 7) / 8, 1), 32>>>(
        g_w[i], g_s[i], g_x, g_y, g_n, g_k, g_rows, g_n, 0);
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
    uint32_t s = 0x1234567u;
    for (const auto &sh : kShapes) {
        g_n = sh.n; g_k = sh.k;
        const size_t welems = static_cast<size_t>(sh.n) * sh.k;
        std::vector<int8_t> hw(welems);
        std::vector<__half> hs(welems / q8_block_elems);
        for (auto &v : hw) v = static_cast<int8_t>((next(&s) % 255) - 127);
        for (auto &v : hs) v = __float2half(0.01f * (1.0f + (next(&s) & 0xff) / 256.0f));
        std::vector<float> hx(5 * sh.k), hy(5 * sh.n);
        for (auto &v : hx) v = (static_cast<float>(next(&s) & 0xffff) / 65536.0f) - 0.5f;
        for (int i = 0; i < kMatrices; ++i) {
            CHECK(cudaMalloc(&g_w[i], welems));
            CHECK(cudaMalloc(&g_s[i], sizeof(__half) * hs.size()));
            CHECK(cudaMemcpy(g_w[i], hw.data(), welems, cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(g_s[i], hs.data(), sizeof(__half) * hs.size(), cudaMemcpyHostToDevice));
        }
        CHECK(cudaMalloc(&g_x, sizeof(float) * hx.size()));
        CHECK(cudaMalloc(&g_y, sizeof(float) * hy.size()));
        CHECK(cudaMemcpy(g_x, hx.data(), sizeof(float) * hx.size(), cudaMemcpyHostToDevice));

        for (int rows : {2, 3, 5}) {
            g_rows = rows;
            std::vector<float> href(static_cast<size_t>(rows) * sh.n);
            CHECK(cudaMemset(g_y, 0, sizeof(float) * hy.size()));
            shipped(0);
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaMemcpy(href.data(), g_y, sizeof(float) * href.size(), cudaMemcpyDeviceToHost));
            std::printf("\n== %s n=%d k=%d rows=%d\n", sh.name, sh.n, sh.k, rows);
            std::printf("%-8s %10s %10s %10s %10s\n", "arm", "us", "GB/s", "%ceil", "identity");
            struct Arm { const char *name; void (*fn)(int); };
            Arm arms[] = {{"ship", shipped}, {"b32", b32}, {"b16", b16}, {"b8", b8}};
            for (auto &arm : arms) {
                CHECK(cudaMemset(g_y, 0, sizeof(float) * hy.size()));
                arm.fn(0);
                CHECK(cudaDeviceSynchronize());
                std::vector<float> hout(static_cast<size_t>(rows) * sh.n);
                CHECK(cudaMemcpy(hout.data(), g_y, sizeof(float) * hout.size(), cudaMemcpyDeviceToHost));
                size_t differ = 0;
                for (size_t i = 0; i < hout.size(); ++i)
                    differ += std::memcmp(&href[i], &hout[i], 4) != 0;
                const double us = time_plain(arm.fn, iters);
                const double mb = static_cast<double>(welems) * 1.0625 / 1e6;
                const double gbps = mb / us * 1e3;
                std::printf("%-8s %10.2f %10.1f %9.1f%% %10s (%zu)\n", arm.name, us, gbps,
                            gbps / 474.3 * 100, differ ? "DIFFER" : "equal", differ);
            }
        }
        for (int i = 0; i < kMatrices; ++i) { cudaFree(g_w[i]); cudaFree(g_s[i]); }
        cudaFree(g_x); cudaFree(g_y);
    }
    return 0;
}
