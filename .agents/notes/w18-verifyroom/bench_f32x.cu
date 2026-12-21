// W18-VERIFYROOM screening bench: a weight-once shared-band f32-activation rows
// kernel with two output rows a lane (`gemv_q8_rows_shared_f32x_f16` candidate)
// against the shipped row-batched `gemv_q8_rows_f32x_f16` at the verify shapes
// (n=2560 k=6144 out_proj; n=2560 k=640 shared down), rows 2/3/5.
//
//   nvcc -gencode arch=compute_120a,code=sm_120a -O3 -D__CUDA_ARCH_SPECIFIC__ \
//        -Xptxas -v -o /tmp/w18-verifyroom/bench_f32x /tmp/w18-verifyroom/bench_f32x.cu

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
        std::fprintf(stderr, "bench-f32x: line %d %s: %s\n", line, what,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}
#define CHECK(call) check((call), #call, __LINE__)

uint32_t next(uint32_t *s) { *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; return *s; }

// Candidate: two output rows a lane, three activation rows shared in registers,
// weight read once. Identical per-row accumulation to `gemv_q8_row_acc_f32x`
// (`q8_shared_unit<float>`'s four-group order, fmaf with the block scale in
// ascending unit order, reduce_row_group over the same eight lanes).
template <int kRows, typename Scale, bool kPrefetch>
__device__ __forceinline__ void shared_f32x_r_entry(
    const int8_t *__restrict__ w, const Scale *__restrict__ w_scale,
    const float *__restrict__ x, float *__restrict__ y,
    int n, int k, int m, int y_row_stride, int y_first) {
    const int span = gemv_rows_per_block * kRows;
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.y), span);
    if (slot.row >= n || m <= 0 || m > gemv_shared_tokens_max) return;
    const int units = k / 16;
    const int first_row = slot.row;
    float acc[kRows][gemv_shared_tokens_max];
#pragma unroll
    for (int j = 0; j < kRows; ++j)
#pragma unroll
        for (int t = 0; t < gemv_shared_tokens_max; ++t) acc[j][t] = 0.0f;
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        if (kPrefetch) {
            const int ahead = unit + 2 * gemv_lanes_per_row;
            if (ahead < units) {
#pragma unroll
                for (int j = 0; j < kRows; ++j) {
                    const int row = first_row + j * gemv_rows_per_block;
                    if (row < n) {
                        const int8_t *w_row = w + static_cast<size_t>(row) * static_cast<size_t>(k);
                        const Scale *s_row = w_scale + static_cast<size_t>(row) *
                                            static_cast<size_t>(k / q8_block_elems);
                        const void *wl = w_row + ahead * 16;
                        const void *sl = s_row + ahead / q8_units_per_block;
                        asm volatile("prefetch.global.L2 [%0];\n" ::"l"(wl));
                        asm volatile("prefetch.global.L2 [%0];\n" ::"l"(sl));
                    }
                }
            }
        }
        float decoded[kRows][16];
        float block_scale[kRows];
#pragma unroll
        for (int j = 0; j < kRows; ++j) {
            const int row = first_row + j * gemv_rows_per_block;
            if (row < n) {
                const int8_t *w_row = w + static_cast<size_t>(row) * static_cast<size_t>(k);
                const uint4 codes = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
                const Scale *s_row = w_scale + static_cast<size_t>(row) *
                                    static_cast<size_t>(k / q8_block_elems);
                block_scale[j] = q8_scale_value(s_row[unit / q8_units_per_block]);
                decode_q8_16(codes, decoded[j]);
            } else {
                block_scale[j] = 0.0f;
#pragma unroll
                for (int e = 0; e < 16; ++e) decoded[j][e] = 0.0f;
            }
        }
#pragma unroll
        for (int t = 0; t < gemv_shared_tokens_max; ++t) {
            if (t < m) {
                const float *column = x + static_cast<size_t>(t) *
                                              static_cast<size_t>(k) +
                                      unit * 16;
                float value[16];
#pragma unroll
                for (int e = 0; e < 16; ++e) value[e] = column[e];
#pragma unroll
                for (int j = 0; j < kRows; ++j) {
                    const float partial =
                        dot_decoded_e4m3_4_f32x(decoded[j], value) +
                        dot_decoded_e4m3_4_f32x(decoded[j] + 4, value + 4) +
                        dot_decoded_e4m3_4_f32x(decoded[j] + 8, value + 8) +
                        dot_decoded_e4m3_4_f32x(decoded[j] + 12, value + 12);
                    acc[j][t] = fmaf(partial, block_scale[j], acc[j][t]);
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
        const int row = first_row + j * gemv_rows_per_block;
        if (row >= n) continue;
#pragma unroll
        for (int t = 0; t < gemv_shared_tokens_max; ++t) {
            if (t < m) {
                const float total = reduce_row_group(acc[j][t], slot.group_mask);
                if (slot.chunk_lane == 0) {
                    y[static_cast<size_t>(t) * static_cast<size_t>(y_row_stride) +
                      static_cast<size_t>(y_first) + row] = total;
                }
            }
        }
    }
}


// Lean rows2: uses `dot_q8_16_f32x` directly on the codes (no 32-float decoded
// weight array), generic m -- numerically identical to `gemv_q8_row_acc_f32x`.
template <typename Scale>
__device__ __forceinline__ void shared_f32x_r2_lean(
    const int8_t *__restrict__ w, const Scale *__restrict__ w_scale,
    const float *__restrict__ x, float *__restrict__ y,
    int n, int k, int m, int y_row_stride, int y_first) {
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.y),
                                     gemv_rows_per_block * 2);
    if (slot.row >= n || m <= 0 || m > gemv_shared_tokens_max) return;
    const int units = k / 16;
    const int row0 = slot.row;
    const int row1 = slot.row + gemv_rows_per_block;
    const int8_t *w0 = w + static_cast<size_t>(row0) * static_cast<size_t>(k);
    const int8_t *w1 = (row1 < n) ? w + static_cast<size_t>(row1) * static_cast<size_t>(k) : w0;
    const Scale *s0 = w_scale + static_cast<size_t>(row0) * static_cast<size_t>(k / q8_block_elems);
    const Scale *s1 = (row1 < n) ? w_scale + static_cast<size_t>(row1) * static_cast<size_t>(k / q8_block_elems) : s0;
    float acc0[gemv_shared_tokens_max];
    float acc1[gemv_shared_tokens_max];
#pragma unroll
    for (int t = 0; t < gemv_shared_tokens_max; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    for (int unit = slot.chunk_lane; unit < units; unit += gemv_lanes_per_row) {
        const uint4 c0 = *reinterpret_cast<const uint4 *>(w0 + unit * 16);
        const uint4 c1 = *reinterpret_cast<const uint4 *>(w1 + unit * 16);
        const float b0 = q8_scale_value(s0[unit / q8_units_per_block]);
        const float b1 = q8_scale_value(s1[unit / q8_units_per_block]);
#pragma unroll
        for (int t = 0; t < gemv_shared_tokens_max; ++t) {
            if (t < m) {
                const float *column = x + static_cast<size_t>(t) * static_cast<size_t>(k) + unit * 16;
                float value[16];
#pragma unroll
                for (int e = 0; e < 16; ++e) value[e] = column[e];
                acc0[t] = fmaf(dot_q8_16_f32x(c0, value), b0, acc0[t]);
                if (row1 < n) acc1[t] = fmaf(dot_q8_16_f32x(c1, value), b1, acc1[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < gemv_shared_tokens_max; ++t) {
        if (t < m) {
            const size_t base = static_cast<size_t>(t) * static_cast<size_t>(y_row_stride) + static_cast<size_t>(y_first);
            const float total0 = reduce_row_group(acc0[t], slot.group_mask);
            if (slot.chunk_lane == 0) y[base + row0] = total0;
            if (row1 < n) {
                const float total1 = reduce_row_group(acc1[t], slot.group_mask);
                if (slot.chunk_lane == 0) y[base + row1] = total1;
            }
        }
    }
}

// Exact m=3, two rows a lane, and a two-unit unroll to double loads in flight.
template <bool kUnroll2>
__device__ __forceinline__ void shared_f32x_r2_m3(
    const int8_t *__restrict__ w, const __half *__restrict__ w_scale,
    const float *__restrict__ x, float *__restrict__ y,
    int n, int k, int m, int y_row_stride, int y_first) {
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.y),
                                     gemv_rows_per_block * 2);
    if (slot.row >= n || m != 3) return;
    const int units = k / 16;
    const int row0 = slot.row;
    const int row1 = slot.row + gemv_rows_per_block;
    const bool live1 = row1 < n;
    const int8_t *w0 = w + static_cast<size_t>(row0) * static_cast<size_t>(k);
    const int8_t *w1 = live1 ? w + static_cast<size_t>(row1) * static_cast<size_t>(k) : w0;
    const __half *s0 = w_scale + static_cast<size_t>(row0) * static_cast<size_t>(k / q8_block_elems);
    const __half *s1 = live1 ? w_scale + static_cast<size_t>(row1) * static_cast<size_t>(k / q8_block_elems) : s0;
    float acc0[3] = {0.0f, 0.0f, 0.0f};
    float acc1[3] = {0.0f, 0.0f, 0.0f};
    int unit = slot.chunk_lane;
    if (kUnroll2) {
        for (; unit + gemv_lanes_per_row < units; unit += 2 * gemv_lanes_per_row) {
            const uint4 c0 = *reinterpret_cast<const uint4 *>(w0 + unit * 16);
            const uint4 c1 = live1 ? *reinterpret_cast<const uint4 *>(w1 + unit * 16) : c0;
            const uint4 d0 = *reinterpret_cast<const uint4 *>(w0 + (unit + gemv_lanes_per_row) * 16);
            const uint4 d1 = live1 ? *reinterpret_cast<const uint4 *>(w1 + (unit + gemv_lanes_per_row) * 16) : d0;
            const float b0 = q8_scale_value(s0[unit / q8_units_per_block]);
            const float b1 = live1 ? q8_scale_value(s1[unit / q8_units_per_block]) : b0;
            const float e0 = q8_scale_value(s0[(unit + gemv_lanes_per_row) / q8_units_per_block]);
            const float e1 = live1 ? q8_scale_value(s1[(unit + gemv_lanes_per_row) / q8_units_per_block]) : e0;
#pragma unroll
            for (int t = 0; t < 3; ++t) {
                const float *col = x + static_cast<size_t>(t) * static_cast<size_t>(k) + unit * 16;
                float va[16];
#pragma unroll
                for (int e = 0; e < 16; ++e) va[e] = col[e];
                acc0[t] = fmaf(dot_q8_16_f32x(c0, va), b0, acc0[t]);
                if (live1) acc1[t] = fmaf(dot_q8_16_f32x(c1, va), b1, acc1[t]);
                const float *col2 = col + gemv_lanes_per_row * 16;
                float vb[16];
#pragma unroll
                for (int e = 0; e < 16; ++e) vb[e] = col2[e];
                acc0[t] = fmaf(dot_q8_16_f32x(d0, vb), e0, acc0[t]);
                if (live1) acc1[t] = fmaf(dot_q8_16_f32x(d1, vb), e1, acc1[t]);
            }
        }
    }
    for (; unit < units; unit += gemv_lanes_per_row) {
        const uint4 c0 = *reinterpret_cast<const uint4 *>(w0 + unit * 16);
        const uint4 c1 = live1 ? *reinterpret_cast<const uint4 *>(w1 + unit * 16) : c0;
        const float b0 = q8_scale_value(s0[unit / q8_units_per_block]);
        const float b1 = live1 ? q8_scale_value(s1[unit / q8_units_per_block]) : b0;
#pragma unroll
        for (int t = 0; t < 3; ++t) {
            const float *col = x + static_cast<size_t>(t) * static_cast<size_t>(k) + unit * 16;
            float va[16];
#pragma unroll
            for (int e = 0; e < 16; ++e) va[e] = col[e];
            acc0[t] = fmaf(dot_q8_16_f32x(c0, va), b0, acc0[t]);
            if (live1) acc1[t] = fmaf(dot_q8_16_f32x(c1, va), b1, acc1[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < 3; ++t) {
        const size_t base = static_cast<size_t>(t) * static_cast<size_t>(y_row_stride) + static_cast<size_t>(y_first);
        const float total0 = reduce_row_group(acc0[t], slot.group_mask);
        if (slot.chunk_lane == 0) y[base + row0] = total0;
        if (live1) {
            const float total1 = reduce_row_group(acc1[t], slot.group_mask);
            if (slot.chunk_lane == 0) y[base + row1] = total1;
        }
    }
}

template <int kRows, bool kPrefetch>
__global__ void __launch_bounds__(gemv_block_threads)
cand_f32x_rows2(const int8_t *__restrict__ w, const __half *__restrict__ w_scale,
                const float *__restrict__ x, float *__restrict__ y,
                int n, int k, int m, int y_row_stride, int y_first) {
    shared_f32x_r_entry<kRows, __half, kPrefetch>(w, w_scale, x, y, n, k, m,
                                                  y_row_stride, y_first);
}


template <int Which>
__global__ void __launch_bounds__(gemv_block_threads)
cand_f32x_r2lean(const int8_t *__restrict__ w, const __half *__restrict__ w_scale,
                 const float *__restrict__ x, float *__restrict__ y,
                 int n, int k, int m, int y_row_stride, int y_first) {
    if (Which == 0) shared_f32x_r2_lean<__half>(w, w_scale, x, y, n, k, m, y_row_stride, y_first);
    else if (Which == 1) shared_f32x_r2_m3<false>(w, w_scale, x, y, n, k, m, y_row_stride, y_first);
    else shared_f32x_r2_m3<true>(w, w_scale, x, y, n, k, m, y_row_stride, y_first);
}

struct Shape { const char *name; int n; int k; };

__nv_bfloat16 *g_unused = nullptr;
int g_n = 0, g_k = 0, g_rows = 3;
int8_t *g_w[kMatrices];
__half *g_s[kMatrices];
float *g_x = nullptr;
float *g_y = nullptr;
float *g_yref = nullptr;

void shipped(void) {
    gemv_q8_rows_f32x_f16<<<dim3((g_n + gemv_rows_per_block - 1) / gemv_rows_per_block, g_rows, 1),
                            gemv_block_threads>>>(
        g_w[0], g_s[0], g_x, g_y, g_n, g_k, g_rows, nullptr, nullptr, g_n, 0,
        nullptr, nullptr, nullptr, 0, 0);
}
void shipped_m(int i) {
    gemv_q8_rows_f32x_f16<<<dim3((g_n + gemv_rows_per_block - 1) / gemv_rows_per_block, g_rows, 1),
                            gemv_block_threads>>>(
        g_w[i], g_s[i], g_x, g_y, g_n, g_k, g_rows, nullptr, nullptr, g_n, 0,
        nullptr, nullptr, nullptr, 0, 0);
}
void cand2(int i) {
    const int span = gemv_rows_per_block * 2;
    cand_f32x_rows2<2, false><<<dim3(1, (g_n + span - 1) / span, 1), gemv_block_threads>>>(
        g_w[i], g_s[i], g_x, g_y, g_n, g_k, g_rows, g_n, 0);
}
void cand2p(int i) {
    const int span = gemv_rows_per_block * 2;
    cand_f32x_rows2<2, true><<<dim3(1, (g_n + span - 1) / span, 1), gemv_block_threads>>>(
        g_w[i], g_s[i], g_x, g_y, g_n, g_k, g_rows, g_n, 0);
}

void candlean(int i) {
    const int span = gemv_rows_per_block * 2;
    cand_f32x_r2lean<0><<<dim3(1, (g_n + span - 1) / span, 1), gemv_block_threads>>>(
        g_w[i], g_s[i], g_x, g_y, g_n, g_k, g_rows, g_n, 0);
}
void candm3(int i) {
    const int span = gemv_rows_per_block * 2;
    cand_f32x_r2lean<1><<<dim3(1, (g_n + span - 1) / span, 1), gemv_block_threads>>>(
        g_w[i], g_s[i], g_x, g_y, g_n, g_k, g_rows, g_n, 0);
}
void candm3u(int i) {
    const int span = gemv_rows_per_block * 2;
    cand_f32x_r2lean<2><<<dim3(1, (g_n + span - 1) / span, 1), gemv_block_threads>>>(
        g_w[i], g_s[i], g_x, g_y, g_n, g_k, g_rows, g_n, 0);
}

void cand1(int i) {
    gemv_q8_rows_shared_f32_f16<<<dim3(1, (g_n + gemv_rows_per_block - 1) / gemv_rows_per_block, 1), gemv_block_threads>>>(
        g_w[i], g_s[i], reinterpret_cast<const __nv_bfloat16 *>(g_x), g_y, g_n, g_k, g_rows, g_n, 0);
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
    const Shape shapes[] = {{"out_proj", 2560, 6144}, {"shared_down", 2560, 640}};
    uint32_t s = 0x1234567u;
    for (auto &sh : shapes) {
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
        CHECK(cudaMalloc(&g_yref, sizeof(float) * hy.size()));
        CHECK(cudaMemcpy(g_x, hx.data(), sizeof(float) * hx.size(), cudaMemcpyHostToDevice));

        for (int rows : {2, 3, 5}) {
            g_rows = rows;
            // Reference: shipped row-batched kernel on matrix 0.
            CHECK(cudaMemset(g_yref, 0, sizeof(float) * hy.size()));
            CHECK(cudaMemcpy(g_y, g_yref, sizeof(float) * hy.size(), cudaMemcpyDeviceToDevice));
            g_n = sh.n; g_k = sh.k;
            shipped_m(0);
            CHECK(cudaDeviceSynchronize());
            std::vector<float> href(hy.size());
            CHECK(cudaMemcpy(href.data(), g_y, sizeof(float) * hy.size(), cudaMemcpyDeviceToHost));

            std::printf("\n== %s n=%d k=%d rows=%d (weight %.2f MB)\n", sh.name, sh.n, sh.k, rows,
                        static_cast<double>(welems) * 1.0625 / 1e6);
            std::printf("%-10s %10s %10s %10s %10s\n", "arm", "us", "GB/s", "%ceil", "identity");
            struct Arm { const char *name; void (*fn)(int); };
            Arm arms[] = {{"shipped", shipped_m}, {"candlean", candlean}, {"candm3", candm3}, {"candm3u", candm3u}};
            if (rows == 3) { /* m3 specialisations only valid at rows=3 */ }
            for (auto &arm : arms) {
                if ((arm.fn == candm3 || arm.fn == candm3u) && rows != 3) continue;
                CHECK(cudaMemset(g_y, 0, sizeof(float) * hy.size()));
                arm.fn(0);
                CHECK(cudaDeviceSynchronize());
                std::vector<float> hout(hy.size());
                CHECK(cudaMemcpy(hout.data(), g_y, sizeof(float) * hy.size(), cudaMemcpyDeviceToHost));
                size_t differ = 0;
                for (size_t i = 0; i < static_cast<size_t>(rows) * sh.n; ++i)
                    differ += std::memcmp(&href[i], &hout[i], 4) != 0;
                const double us = time_plain(arm.fn, iters);
                const double gbps = static_cast<double>(welems) * 1.0625 / 1e3 / us;
                std::printf("%-10s %10.2f %10.1f %9.1f%% %10s (%zu)\n", arm.name, us, gbps,
                            gbps / 474.3 * 100, differ ? "DIFFER" : "equal", differ);
            }
        }
        for (int i = 0; i < kMatrices; ++i) { cudaFree(g_w[i]); cudaFree(g_s[i]); }
        cudaFree(g_x); cudaFree(g_y); cudaFree(g_yref);
    }
    return 0;
}
