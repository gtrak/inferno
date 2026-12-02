# I-073 — the forward path runs f32 FFMA where we own a 178.6 TFLOPS tensor-core GEMM

## The finding (stage 53/54)
`core/src/hw/gemm.zig:242` `launchNvfp4Mma` — native block-scaled FP4 W4A4 (`OMMA.SF`) — is measured at **178.6 TFLOPS = 92.8 % of
peak**. Its only callers are `hw/gemm_peak.zig` (benchmark) and two kernel tests. **Nothing in `exec.zig` calls it.** The forward routes
every expert through `gemv_nvfp4_f32_split_rows` (dequantise to f32, then FFMA) at *every* row count, prefill included:

| path | throughput |
|---|---:|
| prefill expert family as built | 234 G MAC/s = **0.47 TFLOP/s** (2 % of fp32 FFMA peak) |
| the kernel already in this repo | **178.6 TFLOP/s** |

That ratio - **~380x** - is the orders-of-magnitude gap to the competitor, not chunk size or cache residency. Chunk size is only the
multiplier that makes a tensor-core GEMM's M dimension worth tiling: M is **8.75 rows per expert launch** at a 448-token chunk (~9 rows
against 16-row tiles is mostly padding waste) versus ~320 at 16,384.

## Stage A (this lane): prove one expert at prefill M
1. **Fragment repack at load.** `launchNvfp4Mma` consumes `weightFragmentWords(n,k)` / activation fragments, not the slab layout's
   `packed_weights` + `scales`. Build the repack once at load for the resident slabs (see I-055 for the intended grouped/repacked shape),
   assert its size equals `gemm.weightFragmentWords`, and prove a round-trip: repacked fragment -> MMA output equals the GEMV path on the
   same slab within a **dtype-derived** tolerance.
2. **Wire one expert through the MMA at prefill M** (all rows that route to it in a chunk), on the `ple.stream`, gated behind a flag.
3. **Activations must be quantised** (`quantize_activations` already exists; the kernel test does it per row on the host). This is **W4A4**,
   so it is a *quality* change, not just a speed one - see below.

## State the quality cost, do not discover it later
W4A4 quantises **activations** to 4 bits as well as weights. That is a real numerical change on top of the existing W4A16 path, and the
NVFP4 router is discontinuous (stage 24: a 1-ulp residual move flips expert routes). So:
- kernel correctness is scored against `core/src/ref/` with **NVFP4-quantised inputs** at a tolerance derived from group-16 4-bit rounding,
  stated with its reason - never 1e-6;
- engine quality is scored by the existing gate: top-1 **5/5**, scale in **[0.5, 2.0]**, mean **KL <= 1.0**, natural text **>= 8/10 at the
  same chunk size**, with the bf16/W4A16 numbers recorded beside it;
- **ids will probably move. Report the movement.** If quality fails, say so and stop - do not narrow the whitelist until it passes.

## Acceptance for stage A
1. Fragment repack: bytes, load cost, and the round-trip equality above.
2. Throughput for one expert at M = 448 through the MMA versus the GEMV path, as **MAC/s and % of the 178.6 TFLOPS peak** - not seconds.
3. Kernel-vs-`ref/` correctness with NVFP4-rounded inputs and a stated tolerance.
4. The quality table above, with the W4A16 numbers beside it.
5. Your file's own tests pass; **do not run `tools/gate.sh`** (its rust step claims every card); `zig fmt --check` clean.
6. If fragment repack alone exceeds the lane, **stop after the repack with its cost and correctness proven** and say so - that is a
   complete stage A and stage B (grouped dispatch across a layer's experts) can follow.

## Do not
Do not change the decode path: at M = 1 a GEMV is correct and decode is bandwidth-bound, not compute-bound. Do not merge with another
change. Do not report a wall time from a box with other lanes on it.
