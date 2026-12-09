# SM120 (consumer Blackwell, GB206 = RTX 5060 Ti) tensor-core MMA — verified facts

Verified on this machine: CUDA 13.2 `nvcc`/`ptxas` V13.2.86, `-arch=sm_120a`,
inspected with `cuobjdump -sass`. Read-only CUTLASS reference vendored in
`.agents/reference/cutlass/`.

## 1. The `a` suffix is mandatory

```
-arch=sm_120a   -> accepted, SASS emitted
-arch=sm_120    -> ptxas: "Feature '.kind::mxf4nvf4' not supported on .target 'sm_120'"
```

Block-scaled FP4 MMA is an **architecture-specific** feature. Our build must
therefore use `-arch=sm_120a` everywhere (and `tools/gate.sh` must fail if the
cubin target is not `sm_120a`).

## 2. What compiles, and what SASS it becomes

| PTX (abridged) | SASS | verdict |
|---|---|---|
| `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` | `HMMA` | OK |
| `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` | FP8 MMA | OK |
| `mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e2m1.e2m1.f32` | `QMMA.16832.F32.E2M1.E2M1` | OK |
| `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3` | `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` | **OK — this is native NVFP4** |
| `...kind::mxf4nvf4.block_scale.scale_vec::4X....ue8m0` | `OMMA.SF.16864.F32.E2M1.E2M1.E8.4X` | OK (MXFP4, per-16 ue8m0) |
| `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64....ue8m0` | `OMMA.SF.16864.F32.E2M1.E2M1.E8` | OK (per-32 ue8m0 scales) |
| `tcgen05.mma` (5th-gen, `kind::mxf4nvf4`) | — | SM100/103 only, **not** SM120 |

**Conclusion: NVFP4 (per-16 E4M3 block scales, exactly the ModelOpt checkpoint
format) has native tensor-core support on this GPU at m16n8k64.** No
dequantise-to-BF16 is needed for throughput. The checkpoint's `weight_scale`
(E4M3, one per 16 weights) is the format the hardware wants.

## 3. Exact operand structure of the block-scaled MMA

From `mma_sm120.hpp` `SM120_16x8x64_TN_VS` (CUTLASS): `D float[4]`,
`A uint32_t[4]`, `B uint32_t[2]`, `C float[4]`, `SFA uint32_t[1]`,
`SFB uint32_t[1]`, plus two **u16 immediates per operand** (`byte_id`, `thread_id`),
which CUTLASS always passes as `0`:

```c++
asm volatile(
 "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X"
 ".f32.e2m1.e2m1.f32.ue4m3 "
 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13},"
 "{%14}, {%15,%16}, {%17}, {%18,%19};" ... );
```

**The trap that produced a wrong first answer here:** `%15/%16/%18/%19` are
`byte_id`/`thread_id` **immediates of type u16** (`"h"((uint16_t)0)`), not
registers. Passing a `uint32_t` register there makes `ptxas` report the
misleading `error: Unexpected instruction types specified for 'mma'`, which looks
exactly like "unsupported instruction". If a probe fails, re-check the operand
kinds before concluding the hardware lacks the feature.

## 4. Thread-fragment layouts (`mma_traits_sm120.hpp`)

For `SM120_16x8x64_TN_VS`, `Shape_MNK = 16x8x64`, `ThrID = 32`:

```
ALayout   = Layout<Shape<Shape<_4,_8>, Shape<_8,_2,_2>>, Stride<Stride<_128,_1>, Stride<_16,_8,_512>>>  // (T32,V32) -> (M16,K64)
BLayout   = Layout<Shape<Shape<_4,_8>, Shape<_8,_2>>,    Stride<Stride<_64,_1>,  Stride<_8,_256>>>      // (T32,V16) -> (M16,K64)
SFALayout = Layout<Shape<Shape<_2,_2,_8>,_64>,           Stride<Stride<_8,_0,_1>,_16>>                  // (T32,V64) -> (M16,K64)
SFBLayout = Layout<Shape<Shape<_4,_8>,_64>,              Stride<Stride<_0,_1>, _8>>                     // (T32,V64) -> (N8,K64)
CLayout   = SM80_16x8_Row                                                                                // (T32,V4)  -> (M16,N8)
```

Notes that follow directly from these:
- A is **32 four-bit values per thread** (4 × u32 = 32 nibbles), covering
  `m ∈ {t1, t1+8}` and `k ∈ {8·t0 … }`; B is 16 values (2 × u32).
- The SF layouts are *broadcast*: `SFALayout` has a `_0` stride on one mode
  ("effectively 16 threads") and `SFBLayout` likewise ("effectively 8 threads"),
  so a 32-bit SFA register carries 4 ue4m3 scales that several lanes share.
  Do not "fix" this by giving each lane its own scale — it changes the meaning.
- **`ldmatrix` nibble placement:** for FP4, `ld.matrix.b4x16_p64` puts the nibble
  in the **low** 4 bits of each 8-bit container, but MMA expects it **shifted
  left by 2**. CUTLASS provides `fp4_shift_A`/`fp4_shift_B` for this. If we
  repack weights offline into the fragment order we avoid `ldmatrix` for FP4
  entirely — which is the recommended path (see below).

## 5. Consequences for the engine

1. **Expert prefill GEMM:** native block-scaled NVFP4 `OMMA.SF` (m16n8k64) with
   the checkpoint's own E4M3 per-16 scales, activations quantised to FP4 with
   per-16 scales (W4A4, the deployment mode NVFP4 models are calibrated for;
   this is a *labelled* quality trade, gated by greedy-continuation equality on
   fixed prompts). Expected ≈4× BF16 tensor throughput.
2. **Weight repacking at load:** convert the checkpoint's row-major
   `[N, K/2]` + `[N, K/16]` layout into the MMA fragment order for `A` and `SF`
   offline (once, at load), so the hot loop is pure `ld.global`/`ld.shared` +
   `OMMA.SF` with no shuffles. Verify the repack **numerically** against the f32
   oracle — never by inspecting the layout by eye.
3. **Fallback / numerical reference:** the dequantise-to-BF16 + `HMMA`
   (m16n8k16) path stays in the tree as the exact reference kernel and as the
   fallback for any architecture without `*a` features.
4. **Decode GEMV:** still FFMA-based (bandwidth bound); `OMMA.SF` at M=1 wastes
   the tensor core. A `QMMA`/`OMMA` path becomes interesting only for batched
   decode (M ≥ 16).
5. **Prefill throughput ceiling** (THEORY.md §3) must be restated in terms of FP4
   tensor throughput, not BF16; measure it (I-02 extension) rather than guessing.

## 6. Mixed-width MMA (`mxf8f6f4`): it exists, and it cannot read our slab in place

The one MMA on this part whose two operand widths differ is
`mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.
f32.e4m3.e2m1.f32.ue8m0` — A 8-bit, B 4-bit. It is the only native W4A8 route on
the card, so it is the only alternative to the refused W4A4 on the 4-bit expert
weights.

**It exists (measured, not read).** `kernels/fp4_mma_probe.cu` now issues it and
`bench/fp4-mma-probe.txt` records `QMMA.SF.16832.F32.E4M3.E2M1.E8` ACCEPTED, so
the build fails if a toolchain update drops it. The CUTLASS reference spells the
same instruction at `.agents/reference/cutlass/mma_sm120.hpp:2604`
(`SM120_16x8x32_TN_VS<float_e4m3_t, float_e2m1_t, float, float_ue8m0_t, VS>`),
with A `uint32_t[4]` (16 e4m3), B `uint32_t[2]` (16 e2m1 nibbles), and
`CUTE_STATIC_ASSERT(VS == 32, "Scaling factor vector size has to be 32 for
MXF8F6F4 MMA.")` — **one scale per 32 elements, type `ue8m0`.**

**The checkpoint's slab is per-16 E4M3.** So its B operand cannot be the
NVFP4 slab *in place*: the scale-vector length (16 vs 32) and the scale dtype
(arbitrary e4m3 vs power-of-two `ue8m0`) both differ, and neither is a
permutation. Reaching this instruction means a **load-time requantisation to
MXFP4** (lever L3 / I-020) plus FP8 activations carrying per-32 `ue8m0` scales.
Load-time is allowed (I-116); the hot path is not, so this route is a weight
format change with its own quality gate, not a repack.

**Closed 2026-12-10, and the closure is the format matrix itself.** `ptxas`
V13.2.86 was asked for every scale-vector length and dtype the mixed family
could plausibly take, at `-gencode arch=compute_120a,code=sm_120a`:
`scale_vec::1X` + `ue8m0` is the **only** accepted spelling
(`QMMA.SF.16832.F32.E4M3.E2M1.E8`); `scale_vec::2X` is rejected as an illegal
modifier, and both `scale_vec::1X` + `ue4m3` and `scale_vec::4X` + `ue4m3` as an
instruction-type mismatch. The mixed family's scale factor is therefore one
power of two per 32 on each operand, and the checkpoint's `e4m3` mantissa has
nowhere to go. The one form that *can* read the slab in place, unscaled
`kind::f8f6f4` (`QMMA.16832.F32.E4M3.E2M1`), issues at **110.65 TFLOP/s** — half
the block-scaled rate — and a per-16 scale then needs K split at 16 (two MMA
issues per 32-K), i.e. **55.3 TF = 1.00x bf16** before its extra epilogue. So
there is no in-place W4A8 on this part. Full record and reproduction:
`.agents/tasks/w4a8-format-closure.md`.

**The positive half of the same finding: the format-native path is
`kind::mxf4nvf4`, not `mxf8f6f4`.** `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`
accepts exactly the checkpoint's `e4m3` / `scale_vec::4X` scales, reads the slab
in place with zero requantisation loss, and issues at **436.17 TFLOP/s** (7.86x
bf16). Any future work on expert MMA rate belongs there.

**Measured instruction rate** (register-resident: no operand loads, 1,024 blocks
x 256 threads over 36 SMs, 8 independent accumulator chains, best of 12
launches, source `tools/mma-peak-probe.cu`):

| MMA | FLOP per warp-instruction | TFLOP/s |
|---|---:|---:|
| `mma...f32.e4m3.e4m3.f32` (m16n8k32) | 8,192 | **109.50** |
| `kind::mxf8f6f4...e4m3.e2m1...ue8m0` (m16n8k32) | 8,192 | **218.48** |
| `kind::mxf4nvf4...scale_vec::4X...e2m1.e2m1...ue4m3` (m16n8k64) | 16,384 | **435.90** |

The mixed-width instruction issues **twice the FP8 rate for the same FLOP per
instruction**, and the NVFP4 path is twice that again. These are instruction
ceilings, not GEMM rates — they are 2.3x the GEMM-measured 192.5 TFLOPS figure
in THEORY.md §3 — and must only be used to rank routes, never as a peak.
