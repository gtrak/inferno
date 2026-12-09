# Experiment 0 — the five MMA families, priced on this part

**Verdict: FP4 block scaling is in hardware. `kind::mxf4nvf4` reaches 439.5 TFLOP/s,
which is 1.99× int8 and 7.89× bf16 — so FP4-native is the path, not int8.**

The brief's decision rule was "≥ 2× int8 → build FP4-native; ≈ 1× → it is emulated, stop and
fall back to Q8_1". The answer is 1.99× in every run, i.e. 2× inside the probe's own spread
(1.99 four times across three loop lengths: 8,192 / 32,768 / 1,024 rounds). There is nothing
borderline about the mechanism even though the last digit sits under 2.0: the FP4 instruction
issues at **twice the bf16 instruction rate** *and* contracts **four times the K per
instruction**, and 2 × 4 / (2 × ... ) is exactly the 7.89× the table shows. Emulation cannot
produce that shape.

## The table

`tools/bench/mma_family_rate.cu`, one RTX 5060 Ti, 36 SMs, 4 warps/block, 8 independent
accumulator chains, **medians of 7 samples**, SM clock 2,647 MHz (reported). Every kernel is the
same loop with one `mma.sync` per chain per round and loop-invariant operands, so the number is
the tensor pipe's *instruction* throughput — a ceiling, not a GEMM.

| family | instruction | TFLOP/s | MMA/SM/clock | MAC/instr | vs bf16 | vs int8 |
|---|---|---:|---:|---:|---:|---:|
| bf16 | `m16n8k16.bf16.bf16.f32` | **55.73** | 0.125 | 2,048 | 1.00× | 0.25× |
| int8 | `m16n8k32.s8.s8.s32` | **220.72** | 0.249 | 4,096 | 3.96× | 1.00× |
| fp8 | `m16n8k32.e4m3.e4m3.f32` | 111.01 | 0.125 | 4,096 | 1.99× | 0.50× |
| **fp4 block-scaled** | `kind::mxf4nvf4…scale_vec::4X …ue4m3` `m16n8k64` | **439.53** | **0.248** | 8,192 | **7.89×** | **1.99×** |
| mixed W4A8 | `kind::mxf8f6f4…scale_vec::1X …ue8m0` `m16n8k32` | 219.78 | 0.248 | 4,096 | 3.94× | 1.00× |

Second and third runs (32,768 and 1,024 rounds): bf16 55.73 / 54.20, int8 220.72 / 208.56,
fp4 **439.53 / 414.25**, ratio to int8 **1.99 / 1.99**. The 1,024-round arm runs 4.6 % cooler and
the ratio does not move, so this is not a clock artifact.

## What the table says, in the order it changes the plan

1. **The bf16 ceiling on this box is 55.7 TFLOP/s, not 32.9.** The probe reaches 55.53–55.73 TF
   on `m16n8k16`, which reproduces cuBLASLt's measured 54.1–56.5 TF
   (`peak-rebase-2026-12-05.md`) from the other side. So stage 89's 32.9 TF *was* a floor, as
   that note said: our expert tile at **28.98 TF is 52 % of the bf16 ceiling**, not 88 % of it.
   Every "% of peak" in the campaign that used 32.9 is 1.7× too kind.
2. **Block-scaled forms run on a faster pipe.** `mxf4nvf4` and `mxf8f6f4` issue at 0.248
   MMA/SM/clock against 0.125 for bf16 and for plain `e4m3`. The scale factors are not a tax at
   all: the block-scaled instruction is *cheaper per instruction* than the unscaled FP8 one, and
   4× cheaper per MAC than bf16.
3. **A native W4A8 exists at int8 rate** (`mxf8f6f4`, 219.78 TF). If FP4 activations turn out to
   be the quality problem, 8-bit activations × 4-bit weights is not a fallback in throughput —
   it is the same rate as int8 and still 3.9× bf16.
4. **The size of the prize.** The expert tile is 195 µs/token at 28.98 TF; a native FP4 expert
   GEMM that reached the *same fraction* of its own ceiling (52 %) would run at ~228 TF, i.e.
   **~25 µs/token**. The dense path (322 µs/token) is the second candidate and the tree already
   has an NVFP4 MMA GEMM — the core's own reported numbers are 36.82 TF at M=64 and 67.04 TF at
   M=128, i.e. 8–15 % of the 439 ceiling — so the dense term is a tiling problem on an
   instruction that already works, not a new instruction.
5. **Bytes, stated exactly.** Our weights are *already* 4-bit: FP4-native does not halve them, it
   **avoids doubling them** (Q8_1 is 1 B/param against the NVFP4 checkpoint's 0.5 B). So the
   residency the campaign has at 2,748 cold fetches at m=8 is what int8 would have cost 2× of.

## What this does not say

- It is not a GEMM. It is what the tensor pipe issues when fed from registers, and the honest
  translation to a kernel is the fraction of the ceiling a real tile reaches — 52 % today for
  bf16 experts, 15 % for the existing NVFP4 dense GEMM.
- It does not price the *dequant* that disappears. The bf16 expert tile spends
  `cvt.rn.bf16x2.e2m1x2` + `mul.bf16x2` per weight; a native FP4 MMA removes that chain
  entirely, so the achieved fraction should beat 52 %, not merely match it.
- It says nothing about quality. FP4-native needs the 100-chunk KLD arm at `--kld-t 512`
  (810 s, bar 0.05568) like any accumulation change — and the expectation is *KLD ≈ baseline*
  (0.05493), because the weights are the model's own and only the summation order moves.

## Reproduction

```
nvcc -gencode arch=compute_120a,code=sm_120a -O3 -D__CUDA_ARCH_SPECIFIC__ \
     -o mma_family_rate tools/bench/mma_family_rate.cu
tools/gpu-lock.sh mma_family_rate 8192
```

`-gencode arch=compute_120a,code=sm_120a` is required: plain `-arch=sm_120a` makes this
toolchain emit `compute_120.ptx`, and ptxas then rejects every block-scaled form with
"Feature '.kind::mxf4nvf4' not supported on .target 'sm_120'" — the engine's `--cubin` path
does not have the problem, but a full program does.
