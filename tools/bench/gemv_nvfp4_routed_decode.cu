// The routed-expert decode GEMV (`gemv_nvfp4_f32_split_grouped`) at the real
// decode shapes: what bounds it, and what the shipped kernel now reaches.
//
// The question, in one line: the family is 22.5 % of rank 0's decode device time
// (`decode-route-audit-2026-12-17.md`) at 175-180 GB/s against a 427 GB/s HBM
// roofline, so *which term* is the 2.4x?
//
// Three arms, same bytes, same grid, six cold 9.2 MB copies (> 32 MiB L2),
// median of 31 launches, `n=640 k=2560` groups=10 (gate/up) and `n=2560 k=640`
// groups=10 (down):
//
//   ship            the shipped kernel, `gemv_nvfp4_f32_split_grouped`
//   weight-only     the same 16 B weight and 2 B scale loads on the same grid,
//                   trivial body: the access pattern's own ceiling
//   hot-x           the shipped body with every unit reading `x + 0`: the same
//                   instruction count on a working set that is one cache line
//   x-stage w4/w8   the shipped arithmetic with the activation row copied once
//                   per block into shared memory at a 36-float unit stride
//
// Measured (2026-12-17, card 0, screening tier), GB/s of the 9.22 MB per launch:
//
//   arm                                   gate/up    down
//   ship (control)                          175.1    176.4
//   weight-only (no x, no decode)           409.7    400.6
//   hot-x (one cache line, full body)       354.2    354.2
//   x-stage, 2 warps, 8 rows/block          250.4    325.4
//   x-stage, 4 warps, 16 rows/block         306.7    332.9
//   x-stage, 8 warps, 32 rows/block         346.6    346.6
//   x-stage, 4 warps x 2 row passes         351.6    350.4
//   x-stage at a 32-float stride (refuted)  156.9    167.2
//
// The first two and the 8-warp x-stage are the arms this file runs; `hot-x`,
// the stride-32 control, the `float4` activation read, the unrolled unit loop
// and the one-term-at-a-time deletions (table / shift / fmaf) were probe
// kernels of the same session, kept here as the numbers that name the term.
//
// so the term is **the activation read**, not the decode, not the arithmetic and
// not the load width:
//
//   * deleting the 32 scalar `x` loads gives 377.5/356.0 GB/s (+2.17x/+2.02x);
//   * deleting the shared-memory decode table instead gives +12 %; deleting the
//     nibble shifts +18 %; deleting the fmaf 0 %; eight `float4` x loads and a
//     2x unrolled unit loop 0 % (the fd4 experiment's refutation reproduced);
//   * the reason is the access pattern: lane `l` of a row owns unit `l + 8i`, so
//     a warp-level 4-byte load of element `j` touches eight 128-byte lines
//     128 B apart (32 lanes, 8 lines, 4 rows broadcast) - 5.6 SM-cycles per warp
//     instruction against the weight load's 1, and none of it is DRAM traffic
//     (x is 10 KB and L1-resident) but the L1's own line turnaround.
//
// The staging stage is 36 floats per 32-element unit, not 32: at stride 32 the
// eight lanes of a row land on one bank (measured 156.9 GB/s against 329.1 at
// the decode shape of probe4, 176.4 -> 167.2 here); at 36 they land on
// `(4 * unit + j) mod 32`, eight distinct banks, and 36 floats is 16-byte
// aligned so the stage can be written with `float4` stores.
//
// Build (in the worktree root):
//   nvcc -arch=sm_120a -D__CUDA_ARCH_SPECIFIC__=1 -O3 \
//        -I core/src/kernels -o /tmp/k1/gemv_nvfp4_routed_decode \
//        tools/bench/gemv_nvfp4_routed_decode.cu
// Run:
//   tools/gpu-lock.sh /tmp/k1/gemv_nvfp4_routed_decode [rounds]
//
// The kernel under test is the shipped source, not a copy of it: the
// `#include` is the tree's `gemv.cu`, and the arms that reimplement a body say
// so by naming the deviation. `-D__CUDA_ARCH_SPECIFIC__` is not decoration -
// `gemv.cu` refuses to compile without it.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "gemv.cu"

#define CK(x)                                                                  \
    do {                                                                       \
        cudaError_t e = (x);                                                   \
        if (e != cudaSuccess) {                                                \
            printf("CUDA %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e)); \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

/// The activation staged in dynamic shared memory, at the stride the shipped
/// kernel uses (`nvfp4_stage_stride`).
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
k_staged(const GemvF32Group *__restrict__ groups, int n, int k) {
    __shared__ DecodeTables tables;
    extern __shared__ float stage[];
    fill_decode_tables(&tables);
    const GemvF32Group group = groups[static_cast<int>(blockIdx.y)];
    const int thread_count = static_cast<int>(blockDim.x);
    for (int index = static_cast<int>(threadIdx.x); index < k;
         index += thread_count) {
        stage[(index / nvfp4_unit_elems) * nvfp4_stage_stride +
              (index % nvfp4_unit_elems)] = group.x[index];
    }
    __syncthreads();
    gemv_nvfp4_f32_rows_block<kWarps>(tables, group.w_packed, group.w_scales,
                                      group.scale_2, stage, nvfp4_stage_stride,
                                      group.y, n, k);
}

/// The weight stream only: the same 16 B packed load and 2 B scale load on the
/// same grid, with a body that cannot be anything but memory bound.
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32)
k_weight_only(const GemvF32Group *__restrict__ groups, int n, int k) {
    __shared__ DecodeTables tables;
    fill_decode_tables(&tables);
    __syncthreads();
    const GemvF32Group group = groups[static_cast<int>(blockIdx.y)];
    const RowSlot slot = row_slot_at(static_cast<int>(blockIdx.x),
                                     kWarps * gemv_rows_per_warp);
    if (slot.row >= n) {
        return;
    }
    const uint8_t *w_row = group.w_packed + (size_t)slot.row * (size_t)(k / 2);
    const uint8_t *s_row = group.w_scales + (size_t)slot.row * (size_t)(k / 16);
    uint32_t acc = 0;
    for (int unit = slot.chunk_lane; unit < k / 32; unit += gemv_lanes_per_row) {
        const uint4 packed = *reinterpret_cast<const uint4 *>(w_row + unit * 16);
        const uint16_t sp = *reinterpret_cast<const uint16_t *>(s_row + unit * 2);
        acc += packed.x ^ packed.y ^ packed.z ^ packed.w ^ sp;
    }
    if (acc == 0xdeadbeefu) {
        group.y[slot.row] = 1.0f;
    }
}

struct Buffers {
    uint8_t *packed;
    uint8_t *scales;
    float *x;
    float *y;
};

static Buffers alloc(int groups, int n, int k) {
    Buffers b;
    const size_t packed_bytes = (size_t)groups * n * (k / 2);
    const size_t scale_bytes = (size_t)groups * n * (k / 16);
    CK(cudaMalloc(&b.packed, packed_bytes));
    CK(cudaMalloc(&b.scales, scale_bytes));
    CK(cudaMalloc(&b.x, (size_t)groups * k * 4));
    CK(cudaMalloc(&b.y, (size_t)groups * n * 4));
    std::vector<uint8_t> host(std::max(packed_bytes, scale_bytes));
    for (size_t i = 0; i < host.size(); ++i) {
        host[i] = (uint8_t)((i * 37 + 11) & 0xff);
    }
    CK(cudaMemcpy(b.packed, host.data(), packed_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.scales, host.data(), scale_bytes, cudaMemcpyHostToDevice));
    std::vector<float> xf((size_t)groups * k);
    for (size_t i = 0; i < xf.size(); ++i) {
        xf[i] = 0.01f * (float)((i % 97) - 48);
    }
    CK(cudaMemcpy(b.x, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice));
    return b;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

enum Arm { SHIPPED, WEIGHT_ONLY, STAGED };

/// Runs one arm over `copies` cold weight copies (each `groups` groups),
/// rotating through them so no copy is L2-hot.
static void arm(const char *name, Arm kind, int n, int k, int groups, int copies,
                int rounds) {
    std::vector<Buffers> bufs(copies);
    for (int c = 0; c < copies; ++c) {
        bufs[c] = alloc(groups, n, k);
    }
    std::vector<GemvF32Group> recs((size_t)copies * groups);
    for (int c = 0; c < copies; ++c) {
        for (int g = 0; g < groups; ++g) {
            GemvF32Group r;
            r.w_packed = bufs[c].packed + (size_t)g * n * (k / 2);
            r.w_scales = bufs[c].scales + (size_t)g * n * (k / 16);
            r.x = bufs[c].x + (size_t)g * k;
            r.y = bufs[c].y + (size_t)g * n;
            r.scale_2 = 0.5f;
            r.pad = 0;
            recs[(size_t)c * groups + g] = r;
        }
    }
    std::vector<GemvF32Group *> dev(copies);
    for (int c = 0; c < copies; ++c) {
        CK(cudaMalloc(&dev[c], (size_t)groups * sizeof(GemvF32Group)));
        CK(cudaMemcpy(dev[c], &recs[(size_t)c * groups],
                      (size_t)groups * sizeof(GemvF32Group),
                      cudaMemcpyHostToDevice));
    }
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    const int warps = 8;
    const int rows = warps * gemv_rows_per_warp;
    dim3 grid((n + rows - 1) / rows, groups, 1);
    dim3 block(warps * 32, 1, 1);
    const size_t stage_bytes =
        (kind == STAGED) ? (size_t)(k / 32) * 36 * sizeof(float) : 0;
    auto launch = [&](int c) {
        switch (kind) {
            case SHIPPED:
                gemv_nvfp4_f32_split_grouped<<<grid, block>>>(dev[c], n, k);
                break;
            case WEIGHT_ONLY:
                k_weight_only<8><<<grid, block>>>(dev[c], n, k);
                break;
            case STAGED:
                k_staged<8><<<grid, block, stage_bytes>>>(dev[c], n, k);
                break;
        }
    };
    for (int c = 0; c < copies; ++c) {
        launch(c);
    }
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<double> ms;
    for (int r = 0; r < rounds; ++r) {
        const int c = r % copies;
        CK(cudaEventRecord(e0));
        launch(c);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float t = 0;
        CK(cudaEventElapsedTime(&t, e0, e1));
        ms.push_back(t);
    }
    const double med = median(ms);
    const double bytes = (double)groups * n * (k / 2 + k / 16);
    printf("%-28s grid=(%3u,%2u) blk=%3u  med %7.2f us  %6.1f GB/s\n", name,
           grid.x, grid.y, block.x, med * 1e3, bytes / (med * 1e-3) / 1e9);
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    for (int c = 0; c < copies; ++c) {
        CK(cudaFree(dev[c]));
        CK(cudaFree(bufs[c].packed));
        CK(cudaFree(bufs[c].scales));
        CK(cudaFree(bufs[c].x));
        CK(cudaFree(bufs[c].y));
    }
}

int main(int argc, char **argv) {
    const int rounds = (argc > 1) ? atoi(argv[1]) : 31;
    const int hidden = 2560, inter = 640, experts = 10;
    for (int shape = 0; shape < 2; ++shape) {
        const int n = (shape == 0) ? inter : hidden;
        const int k = (shape == 0) ? hidden : inter;
        printf("== %s n=%d k=%d, %d groups, 6 cold copies ==\n",
               (shape == 0) ? "gate/up" : "down", n, k, experts);
        arm("ship (control)", SHIPPED, n, k, experts, 6, rounds);
        arm("weight-only ceiling", WEIGHT_ONLY, n, k, experts, 6, rounds);
        arm("x staged, 8 warps", STAGED, n, k, experts, 6, rounds);
    }
    return 0;
}
