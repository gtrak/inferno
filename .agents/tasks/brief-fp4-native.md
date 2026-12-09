# BRIEF—FP4-NATIVE MMA: run the model's own weights through Blackwell's block-scaled FP4 path

**Thesis, from the competitor's source.** Basalt (`/home/gary/opt/basalt/git`) ships
`src/prefill/moe_fp4.cu` and `fp4_dense.cu` using `kind::mxf4nvf4` and `kind::mxf8f6f4` (`e2m1` ×17,
`e8m0`, `e4m3`), and separately `q8_gemm.cu` for its production `DQ8` model. Its **production** config
requantizes our NVFP4 weights to **Q8_1 int8** — a second, lossy quantization of already-4-bit weights —
which is why our own Q8_1 arm measured 0.05577 against a 0.05568 bar.

**We do not have to pay that.** Our weights *are* NVFP4 with exactly the block scales the block-scaled
FP4 MMA expects. Running them through `kind::mxf4nvf4` (weights FP4 × activations FP8, FP32 accumulate)
gives, in principle: **4× the bf16 MMA rate** (2× int8), **no requantization loss**, **no dequant
instructions** (the `cvt.rn.bf16x2.e2m1x2` + `mul.bf16x2` chain that caps us at 28.98 TF disappears), and
**half the weight bytes**, which doubles expert residency in the same VRAM.

## Experiment 0 — the microbench that decides (do this first, ~30 min)

Standalone, `tools/bench/`, real shapes (a 512-expert MoE tile and a 16,384×5,120 dense GEMM), one
allocation, ≥6 medians:

| variant | instruction |
|---|---|
| bf16 baseline | `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` |
| int8 | `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` |
| fp8 | `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` |
| **fp4 block-scaled** | `mma.sync.aligned.kind::mxf4nvf4` (+ `e8m0`/`e4m3` block scales) |
| **mixed** | `mma.sync.aligned.kind::mxf8f6f4` (activations FP8 × weights FP4) |

Report **achieved TF for each**, on sm_120, with the SM clock. The decisive question: **does the FP4 kind
reach ≥2× int8, i.e. is block scaling in hardware or software-emulated?**
- **≥2× int8** → FP4-native is the path; build it (below).
- **≈1× int8** → it is emulated; **stop**, report, and fall back to int8 with finer blocks and dynamic
  activation quantization (the Q8_1 search), because then Q8_1 really is the frontier.

Do not build the path before this table exists. It costs minutes and it decides whether the next four
hours go into FP4 or int8.

## Then (only if Experiment 0 says FP4-native wins)

1. **Replace the expert tile's dequant+bf16 chain with the FP4 MMA**, largest term first
   (`moe_grouped_dequant_hmma`, currently 195 µs/token at 28.98 TF = 88 % of bf16 peak).
2. **Then the dense path** (322 µs/token — the second suspicion: at a 16 k chunk these are GEMMs, and
   that number is too large for a healthy GEMM, so check whether it is tiling-inefficient while you are in
   there).
3. **Report the residency consequence**: FP4 halves weight bytes, so the same VRAM holds 2× the experts.
   Re-measure the hot/pool split and **cold fetches** (2,748 at m=8 today) — residency was worth 6.5 s of
   a 15.8 s wall at m=4, so a halving is a first-class result, not a footnote.

## Gates

- **Bit-identity is NOT expected** here: FP4 MMA accumulates differently from dequant-then-bf16. So the
  gate is the **100-chunk KLD at `--kld-t 512`** (810 s, bar **0.05568**, our baseline **0.05493**), plus
  top-1 and PPL lines. **Expect KLD ≈ baseline** (the weights are the model's own; only accumulation
  order changes) — if it degrades materially, the likely cause is **activation** precision, and the fix is
  FP8 activations with per-block scales rather than bf16.
- `tools/gate.sh` → `tier FULL` on every committed tree; `tools/lane-gate.sh` per step.
- Keep the bf16 path intact and selectable — this is a flag-guarded component, and the default does not
  move until the KLD arm and a quotable wall both pass.
- One engine process at a time, `tools/gpu-lock.sh` for every GPU run, never build during a measurement,
  quote `buff/cache` with any number that goes in a commit message.

## Why this is the lever

The single-card kernel budget is 1,529 µs/token; experts are 195 and dense 322 — **34 % of it in two terms
that FP4-native could halve or quarter**. A 4× on both would take 517 → ~130 µs/token, i.e. the whole
1,529 to ~1,140, which at the four-card split's overlap is ~2,570 t/s, and it compounds with every
residency gain because the weights are half the bytes. Nothing else on the list touches 34 % of the wall
at 4×.
