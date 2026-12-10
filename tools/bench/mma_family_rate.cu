// Which tensor-core family does this part actually issue, and how fast? (Experiment 0)
//
// The question, in one line: basalt runs `m16n8k32.s8.s8.s32` on a Q8 model, we
// run `m16n8k16.bf16.bf16.f32` and reach 88 % of the bf16 probe peak, so the gap
// to their kernel is *precision* — and the only way to answer "is our own NVFP4
// checkpoint natively 2x int8 on this part, or is block scaling emulated" is to
// issue all five families and count.
//
// Each kernel here is the same shape of loop: `kChains` independent accumulators,
// `kRounds` rounds, one `mma.sync` per chain per round, operands loop-invariant
// in registers. That is a *throughput* probe — the chains are what cover the
// instruction's latency — and it isolates the one number the decision needs: how
// many MMA instructions per clock a warp issues for each family (and therefore
// MAC/s, since each family moves a different amount of work per instruction).
//
// Work per instruction, which is what turns a rate into a rate of MACs:
//
//   m16n8k16 bf16        16 x 8 x 16 = 2,048 MAC
//   m16n8k32 s8            16 x 8 x 32 = 4,096 MAC   (2x bf16 per instruction)
//   m16n8k32 e4m3          16 x 8 x 32 = 4,096 MAC
//   m16n8k64 e2m1 mx4      16 x 8 x 64 = 8,192 MAC   (4x bf16 per instruction)
//   m16n8k32 e4m3 x e2m1   16 x 8 x 32 = 4,096 MAC   (mixed widths)
//   m8n8k16 s8              8 x  8 x 16 = 1,024 MAC   (the dense path's own)
//   m16n8k32 e4m3 mx1      16 x 8 x 32 = 4,096 MAC   (block-scaled FP8 x FP8)
//   m16n8k64 e2m1 mx4       16 x 8 x 64 = 8,192 MAC   (the same instruction with
//                                                     its ldmatrix/ld.shared
//                                                     operand path, last row)
//
// The mixed family is issued twice: **block-scaled** (`kind::mxf8f6f4`, one
// `ue8m0` per 32) and **unscaled** (`kind::f8f6f4`, no scale operands). The
// unscaled form is the only one that can read the checkpoint's per-16 `e4m3`
// weight scales in place, so its rate is the in-place ceiling for a
// FP4-weight x FP8-activation rung: `.agents/tasks/w4a8-format-closure.md`.
//
// So a family earns 2x or 4x bf16 by *moving more K per instruction* — if the
// instruction rate is the same. That is exactly the question, and it is why the
// rates are reported beside the rates per instruction.
//
// The instruction spellings (operand registers, and the `byte_id`/`thread_id`
// u16 immediates of the block-scaled forms) are `core/src/kernels/fp4_mma_probe.cu`'s,
// which the engine's own build already compiles for sm_120a.
//
// Build: nvcc -arch=sm_120a -O3 -o mma_family_rate mma_family_rate.cu
// Run  : tools/gpu-lock.sh .../mma_family_rate [rounds]
//
// Report: TFLOP/s per family, MMA per SM per clock, and the ratio to bf16 and to
// int8 — the decision is "does FP4 reach >= 2x int8".

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

namespace {

// Independent accumulator chains per warp: enough in flight to cover one MMA's
// latency without needing more registers than a real kernel has.
constexpr int kChains = 8;
constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;
// Blocks per SM the probe wants (register-resident, so this is only about
// filling the four warp schedulers).
constexpr int kBlocksPerSm = 1;

__device__ __forceinline__ uint32_t pattern(int lane, int index) {
    return 0x3f800000u | static_cast<uint32_t>((lane * 8 + index) & 0xffffu);
}

#define PROBE_HEAD()                                                     \
    const int lane = static_cast<int>(threadIdx.x) % 32;                 \
    const uint32_t a0 = pattern(lane, 0);                                \
    const uint32_t a1 = pattern(lane, 1);                                \
    const uint32_t a2 = pattern(lane, 2);                                \
    const uint32_t a3 = pattern(lane, 3);                                \
    const uint32_t b0 = pattern(lane, 4);                                \
    const uint32_t b1 = pattern(lane, 5);                                \
    const uint16_t byte_id = 0;                                          \
    const uint16_t thread_id = 0;                                        \
    float d[kChains][4];                                                 \
    _Pragma("unroll") for (int c = 0; c < kChains; ++c) {                 \
        d[c][0] = 0.0f;                                                   \
        d[c][1] = 0.0f;                                                   \
        d[c][2] = 0.0f;                                                   \
        d[c][3] = 0.0f;                                                   \
    }

#define PROBE_TAIL()                                                     \
    float sink = 0.0f;                                                   \
    _Pragma("unroll") for (int c = 0; c < kChains; ++c) {                 \
        sink += d[c][0] + d[c][1] + d[c][2] + d[c][3];                     \
    }                                                                     \
    if (sink == 1234.5678f) {                                             \
        out[threadIdx.x] = sink;                                          \
    }

// m16n8k16 bf16 x bf16 -> f32.
extern "C" __global__ void __launch_bounds__(kThreads)
rate_bf16(float *out, uint32_t *clocks, int rounds) {
    PROBE_HEAD()
    const long start = clock64();
    for (int round = 0; round < rounds; ++round) {
#pragma unroll
        for (int c = 0; c < kChains; ++c) {
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                "{%0, %1, %2, %3};\n"
                : "+f"(d[c][0]), "+f"(d[c][1]), "+f"(d[c][2]), "+f"(d[c][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    const long stop = clock64();
    if (threadIdx.x == 0) {
        clocks[0] = static_cast<uint32_t>(stop - start);
    }
    PROBE_TAIL()
}

// m16n8k32 s8 x s8 -> s32.
extern "C" __global__ void __launch_bounds__(kThreads)
rate_int8(float *out, uint32_t *clocks, int rounds) {
    PROBE_HEAD()
    int e[kChains][4];
#pragma unroll
    for (int c = 0; c < kChains; ++c) {
        e[c][0] = 0;
        e[c][1] = 0;
        e[c][2] = 0;
        e[c][3] = 0;
    }
    const long start = clock64();
    for (int round = 0; round < rounds; ++round) {
#pragma unroll
        for (int c = 0; c < kChains; ++c) {
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                "{%0, %1, %2, %3};\n"
                : "+r"(e[c][0]), "+r"(e[c][1]), "+r"(e[c][2]), "+r"(e[c][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    const long stop = clock64();
    if (threadIdx.x == 0) {
        clocks[0] = static_cast<uint32_t>(stop - start);
    }
    float sink = 0.0f;
#pragma unroll
    for (int c = 0; c < kChains; ++c) {
        sink += static_cast<float>(e[c][0] + e[c][1] + e[c][2] + e[c][3]);
    }
    if (sink == 1234.5678f) {
        out[threadIdx.x] = sink;
    }
}

// m16n8k32 e4m3 x e4m3 -> f32.
extern "C" __global__ void __launch_bounds__(kThreads)
rate_fp8(float *out, uint32_t *clocks, int rounds) {
    PROBE_HEAD()
    const long start = clock64();
    for (int round = 0; round < rounds; ++round) {
#pragma unroll
        for (int c = 0; c < kChains; ++c) {
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                "{%0, %1, %2, %3};\n"
                : "+f"(d[c][0]), "+f"(d[c][1]), "+f"(d[c][2]), "+f"(d[c][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    const long stop = clock64();
    if (threadIdx.x == 0) {
        clocks[0] = static_cast<uint32_t>(stop - start);
    }
    PROBE_TAIL()
}

// `kind::mxf4nvf4` with `scale_vec::4X` and `f32.ue4m3` scales at `m16n8k64`:
// the ModelOpt NVFP4 checkpoint's own format (e2m1 data, one e4m3 scale per 16
// values), and the **exact** spelling the shipped expert kernels issue - ours in
// `core/src/kernels/moe.cu` and basalt's in `src/prefill/moe_fp4.cu:53`. Named
// once here so every arm below prices the same string.
__device__ __forceinline__ void mma_fp4_4x_ue4m3(float *c, const uint32_t a[4],
                                                uint32_t b0, uint32_t b1,
                                                uint32_t sfa, uint32_t sfb) {
    const uint16_t id = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "h"(id), "h"(id), "r"(sfb), "h"(id), "h"(id));
}

extern "C" __global__ void __launch_bounds__(kThreads)
rate_mxf4nvf4(float *out, uint32_t *clocks, int rounds) {
    PROBE_HEAD()
    const uint32_t scale_a = 0x3c003c00u;
    const uint32_t scale_b = 0x3c003c00u;
    const uint32_t a[4] = {a0, a1, a2, a3};
    const long start = clock64();
    for (int round = 0; round < rounds; ++round) {
#pragma unroll
        for (int c = 0; c < kChains; ++c) {
            mma_fp4_4x_ue4m3(d[c], a, b0, b1, scale_a, scale_b);
        }
    }
    const long stop = clock64();
    if (threadIdx.x == 0) {
        clocks[0] = static_cast<uint32_t>(stop - start);
    }
    PROBE_TAIL()
}

// ---------------------------------------------------------------------------
// The same instruction with its **operand path**: A through `ldmatrix.x4` and B
// and the scale words through `ld.shared`, in the tile shape the shipped expert
// kernels use (basalt's `gemm_kernel`: 256 threads, 8 warps, each owning 64
// tokens x 32 weight rows, 4 m-tiles x 4 n-tiles riding one weight fragment).
//
// Why this is a separate row. The arm above is register-resident and
// loop-invariant: it prices what the tensor pipe issues when nothing else is
// asked of it, which is a ceiling no kernel reaches. A real tile spends
// instructions on the operand path, and the ratio of this row to the one above
// is the operand path's cost at a realistic amortisation (one `ldmatrix.x4` per
// 4 MMAs, three `ld.shared` per 16).
//
// The smem images are basalt's weight blob layout - 32 code bytes + 4 ue4m3
// scale bytes per 64 values, in 16B chunks rotated by `swz` so the eight rows an
// `ldmatrix` reads land on different banks - and the two stages alternate by
// round parity so no load is loop-invariant and ptxas cannot hoist the loop
// into a pure MMA sequence.
// ---------------------------------------------------------------------------

constexpr int kTokens = 64;                        // tokens one warp owns
constexpr int kACodeRow = 64;                      // 128 nibbles = 2 k-groups
constexpr int kACodes = kTokens * kACodeRow;       // 4096
constexpr int kAScaleRow = 8;                      // one ue4m3 per 16 values
constexpr int kAScales = kTokens * kAScaleRow;     // 512
constexpr int kAStage = kACodes + kAScales;        // 4608
constexpr int kBRowBytes = 72;                     // 2 x (32 codes + 4 scales)
constexpr int kBRowStride = 80;                    // 16B-aligned smem row
constexpr int kBRows = 128;
constexpr int kBStage = kBRows * kBRowStride;      // 10240
constexpr int kSmemThreads = 256;
constexpr int kSmemWarps = kSmemThreads / 32;
// MMA one warp issues per round in this shape: 2 k groups x 4 m-tiles x 4 n.
constexpr int kSmemMmaPerRound = 2 * 4 * 4;

__device__ __forceinline__ uint32_t smem_address(const void *p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

// Logical byte `lb` of a 64-byte tile row lives at this byte of the row: the four
// 16-byte chunks rotate with the row so eight rows read eight different banks.
__device__ __forceinline__ int swz(int rr, int lb) {
    return (((lb >> 4) ^ ((rr >> 1) & 3)) << 4) + (lb & 15);
}

extern "C" __global__ void __launch_bounds__(kSmemThreads, 1)
rate_mxf4nvf4_smem(float *out, uint32_t *clocks, int rounds) {
    // Two stages of each, alternating by round parity (see above).
    __shared__ __align__(16) uint8_t smem[2 * (kAStage + kBStage)];

    for (int index = threadIdx.x; index < 2 * (kACodes + kBStage) / 4;
         index += kSmemThreads) {
        reinterpret_cast<uint32_t *>(smem)[index] =
            static_cast<uint32_t>(index * 2654435761u);
    }
    __syncthreads();

    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int warp_n = warp & 3;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);

    float acc[4][4][4] = {};
    const long start = clock64();
    for (int round = 0; round < rounds; ++round) {
        const uint8_t *as = smem + (round & 1) * (kAStage + kBStage);
        const uint8_t *bs = as + kAStage;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            uint32_t b0[4];
            uint32_t b1[4];
            uint32_t sb[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sr = warp_n * 32 + r * 8 + group;
                const uint8_t *p = bs + sr * kBRowStride + k * 36;
                b0[r] = *reinterpret_cast<const uint32_t *>(p + 4 + 4 * tig);
                b1[r] = *reinterpret_cast<const uint32_t *>(p + 20 + 4 * tig);
                const uint32_t v =
                    *reinterpret_cast<const uint32_t *>(p) & 0x7f7f7f7fu;
                sb[r] = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
            }
            uint32_t af[4][4];
            uint32_t asc[4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int row = mt * 16 + a_row;
                ldmatrix_x4(af[mt],
                            smem_address(as + row * kACodeRow +
                                         swz(row, k * 32 + a_col)));
                asc[mt] = *reinterpret_cast<const uint32_t *>(
                    as + kACodes + (mt * 16 + sfa_row) * kAScaleRow + 4 * k);
            }
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    mma_fp4_4x_ue4m3(acc[mt][r], af[mt], b0[r], b1[r], asc[mt],
                                     sb[r]);
                }
            }
        }
    }
    const long stop = clock64();
    if (threadIdx.x == 0) {
        clocks[0] = static_cast<uint32_t>(stop - start);
    }
    float sink = 0.0f;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            sink += acc[mt][r][0] + acc[mt][r][1] + acc[mt][r][2] + acc[mt][r][3];
        }
    }
    if (sink == 1234.5678f) {
        out[threadIdx.x] = sink;
    }
}

// m16n8k32 e4m3 x e2m1 with ue8m0 scales, `scale_vec::1X`: the mixed-width
// (W4A8) family.
extern "C" __global__ void __launch_bounds__(kThreads)
rate_mxf8f6f4(float *out, uint32_t *clocks, int rounds) {
    PROBE_HEAD()
    const uint32_t scale_a = 0x7f007f00u;
    const uint32_t scale_b = 0x7f007f00u;
    const long start = clock64();
    for (int round = 0; round < rounds; ++round) {
#pragma unroll
        for (int c = 0; c < kChains; ++c) {
            asm volatile(
                "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
                "m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                "{%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                : "+f"(d[c][0]), "+f"(d[c][1]), "+f"(d[c][2]), "+f"(d[c][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                  "r"(scale_a), "h"(byte_id), "h"(thread_id), "r"(scale_b),
                  "h"(byte_id), "h"(thread_id));
        }
    }
    const long stop = clock64();
    if (threadIdx.x == 0) {
        clocks[0] = static_cast<uint32_t>(stop - start);
    }
    PROBE_TAIL()
}

// m16n8k32 e4m3 x e2m1, UNSCALED: the mixed-width instruction with no block
// scales. It is the only form that can take the checkpoint's per-16 `e4m3`
// weight scales in place (a per-32 `ue8m0` is the block-scaled form's only
// spelling), so this is the ceiling an in-place W4A8 would run at.
extern "C" __global__ void __launch_bounds__(kThreads)
rate_f8f6f4_unscaled(float *out, uint32_t *clocks, int rounds) {
    PROBE_HEAD()
    const long start = clock64();
    for (int round = 0; round < rounds; ++round) {
#pragma unroll
        for (int c = 0; c < kChains; ++c) {
            asm volatile(
                "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e2m1.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                "{%0, %1, %2, %3};\n"
                : "+f"(d[c][0]), "+f"(d[c][1]), "+f"(d[c][2]), "+f"(d[c][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    const long stop = clock64();
    if (threadIdx.x == 0) {
        clocks[0] = static_cast<uint32_t>(stop - start);
    }
    PROBE_TAIL()
}

// m16n8k32 e4m3 x e4m3 with ue8m0 scales, `scale_vec::1X`: the block-scaled
// form of the SAME 8-bit operands the unscaled FP8 arm above issues, i.e. the
// instruction a block-scaled (mxfp8) dense rung would run on.
//
// The engine's dense path does not issue `rate_fp8` today: it issues the
// **m8n8k16** int8 MMA below, which contracts a quarter of the K at the same
// fragment width. Both rows are here so the dense path's own ceiling and the
// candidate rung's ceiling are measured by one probe, on one clock, in one run.
extern "C" __global__ void __launch_bounds__(kThreads)
rate_mxf8f6f4_fp8(float *out, uint32_t *clocks, int rounds) {
    PROBE_HEAD()
    const uint32_t scale_a = 0x7f007f00u;
    const uint32_t scale_b = 0x7f007f00u;
    const long start = clock64();
    for (int round = 0; round < rounds; ++round) {
#pragma unroll
        for (int c = 0; c < kChains; ++c) {
            asm volatile(
                "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
                "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                "{%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                : "+f"(d[c][0]), "+f"(d[c][1]), "+f"(d[c][2]), "+f"(d[c][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                  "r"(scale_a), "h"(byte_id), "h"(thread_id), "r"(scale_b),
                  "h"(byte_id), "h"(thread_id));
        }
    }
    const long stop = clock64();
    if (threadIdx.x == 0) {
        clocks[0] = static_cast<uint32_t>(stop - start);
    }
    PROBE_TAIL()
}

// m8n8k16 s8 x s8 -> s32, the instruction the dense path issues today
// (`gemv_q8_rows_mma_staged`, `gemv_q8_rows_mma_staged_f32x`,
// `gemv_q8_rows_mma_f32x` in `core/src/kernels/gemv.cu`): A and B are one .b32
// each, C is two .s32, i.e. **1,024 MAC per instruction** against m16n8k32's
// 4,096. This row is the dense term's real ceiling, and it is the one the
// campaign quoted 220.72 TF against until now.
extern "C" __global__ void __launch_bounds__(kThreads)
rate_int8_small(float *out, uint32_t *clocks, int rounds) {
    PROBE_HEAD()
    int e[kChains][2];
#pragma unroll
    for (int c = 0; c < kChains; ++c) {
        e[c][0] = 0;
        e[c][1] = 0;
    }
    const long start = clock64();
    for (int round = 0; round < rounds; ++round) {
#pragma unroll
        for (int c = 0; c < kChains; ++c) {
            asm volatile(
                "mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 "
                "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
                : "+r"(e[c][0]), "+r"(e[c][1])
                : "r"(a0), "r"(b0));
        }
    }
    const long stop = clock64();
    if (threadIdx.x == 0) {
        clocks[0] = static_cast<uint32_t>(stop - start);
    }
    float sink = 0.0f;
#pragma unroll
    for (int c = 0; c < kChains; ++c) {
        sink += static_cast<float>(e[c][0] + e[c][1]);
    }
    if (sink == 1234.5678f) {
        out[threadIdx.x] = sink;
    }
}

// Families the probe issues and prices.
constexpr int kFamilies = 9;

struct Family {
    const char *name;
    void (*kernel)(float *, uint32_t *, int);
    // MAC one instruction performs.
    double mac;
    // Block size, and how many MMA one warp issues per round. Only the
    // operand-path arm differs: it issues a whole 64-token x 32-row tile step
    // (32 MMA) per round, because its operand loads are amortised over exactly
    // that many.
    int threads;
    int mma_per_round;
};

void check(cudaError_t status, const char *what, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "mma-family: line %d %s: %s\n", line, what,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}

#define CHECK(call) check((call), #call, __LINE__)

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    if (values.size() % 2 == 0) {
        return 0.5 * (values[middle - 1] + values[middle]);
    }
    return values[middle];
}

}  // namespace

int main(int argc, char **argv) {
    const int rounds = argc > 1 ? std::atoi(argv[1]) : 4096;
    const int samples = 7;

    cudaDeviceProp properties{};
    CHECK(cudaGetDeviceProperties(&properties, 0));
    const int sms = properties.multiProcessorCount;
    int clock_khz = 0;
    CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));
    const int clock_mhz = clock_khz / 1000;
    std::printf("device %s, %d SMs, clock %d MHz (as reported), %d warps/block, "
                "%d chains, %d rounds\n",
                properties.name, sms, clock_mhz, kWarps, kChains, rounds);

    float *out = nullptr;
    uint32_t *clocks = nullptr;
    CHECK(cudaMalloc(&out, kSmemThreads * sizeof(float)));
    CHECK(cudaMalloc(&clocks, sizeof(uint32_t)));

    const Family families[] = {
        {"m16n8k16 bf16", rate_bf16, 2048.0, kThreads, kChains},
        {"m16n8k32 s8", rate_int8, 4096.0, kThreads, kChains},
        {"m16n8k32 e4m3", rate_fp8, 4096.0, kThreads, kChains},
        {"m16n8k64 mxf4nvf4", rate_mxf4nvf4, 8192.0, kThreads, kChains},
        {"m16n8k32 mxf8f6f4", rate_mxf8f6f4, 4096.0, kThreads, kChains},
        {"m16n8k32 f8f6f4 unscaled", rate_f8f6f4_unscaled, 4096.0, kThreads,
         kChains},
        {"m16n8k32 mxf8f6f4 e4m3", rate_mxf8f6f4_fp8, 4096.0, kThreads,
         kChains},
        {"m8n8k16 s8", rate_int8_small, 1024.0, kThreads, kChains},
        {"mxf4nvf4 4X smem", rate_mxf4nvf4_smem, 8192.0, kSmemThreads,
         kSmemMmaPerRound},
    };
    static_assert(sizeof(families) / sizeof(families[0]) == kFamilies,
                  "one rate row per family");

    // The launch geometry: one block per SM, so every SM issues the loop and the
    // rate is the device's rather than one SM's.
    const dim3 grid(sms * kBlocksPerSm);
    double tf[kFamilies] = {};
    double mma_per_sm_clock[kFamilies] = {};
    for (int f = 0; f < kFamilies; ++f) {
        std::vector<double> rates;
        std::vector<double> per_clock;
        for (int sample = 0; sample < samples; ++sample) {
            // Warm one launch, then time the loop with events.
            families[f].kernel<<<grid, families[f].threads>>>(out, clocks,
                                                             rounds);
            CHECK(cudaDeviceSynchronize());
            cudaEvent_t start;
            cudaEvent_t stop;
            CHECK(cudaEventCreate(&start));
            CHECK(cudaEventCreate(&stop));
            CHECK(cudaEventRecord(start));
            families[f].kernel<<<grid, families[f].threads>>>(out, clocks,
                                                             rounds);
            CHECK(cudaEventRecord(stop));
            CHECK(cudaEventSynchronize(stop));
            float ms = 0.0f;
            CHECK(cudaEventElapsedTime(&ms, start, stop));
            CHECK(cudaEventDestroy(start));
            CHECK(cudaEventDestroy(stop));
            uint32_t block_clocks = 0;
            CHECK(cudaMemcpy(&block_clocks, clocks, sizeof(uint32_t),
                             cudaMemcpyDeviceToHost));
            const double instructions =
                static_cast<double>(rounds) * families[f].mma_per_round *
                (families[f].threads / 32) * kBlocksPerSm;
            const double mac = instructions * families[f].mac * sms;
            rates.push_back(mac * 2.0 / (ms * 1e9));
            // Instructions one SM issues per clock, from the block's own clock64
            // bracket: this is the number the families differ by, if they do.
            if (block_clocks > 0) {
                per_clock.push_back(instructions / block_clocks);
            }
        }
        tf[f] = median(rates);
        mma_per_sm_clock[f] = median(per_clock);
    }

    std::printf("\n%-20s %10s %12s %12s %12s\n", "family", "TFLOP/s",
                "MMA/SM/clock", "vs bf16", "vs int8");
    for (int f = 0; f < kFamilies; ++f) {
        std::printf("%-20s %10.2f %12.3f %11.2fx %11.2fx\n", families[f].name,
                    tf[f], mma_per_sm_clock[f], tf[f] / tf[0], tf[f] / tf[1]);
    }
    std::printf(
        "\nthe decision: FP4 reaches %.2fx int8 (>= 2 means block scaling is "
        "hardware, ~1 means it is emulated)\n",
        tf[3] / tf[1]);
    return 0;
}
