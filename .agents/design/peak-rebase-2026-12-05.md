# The peak yardstick was wrong by 3–4×, and it flatters everything in the run-log

## What was assumed
Stage 89 "measured peaks": **FP8 45.9 TFLOP/s, BF16 32.9 TFLOP/s** — register-resident probes of a single MMA shape. Every "% of peak" in
`.agents/run-log.md` and every design note derives from them.

## What a real library achieves on this box (lane DG, 2026-12-05)
cuBLASLt, in-place `[N,K]` weight (TN, no repack), 50 timed iterations, best of 8 heuristics, quiet card verified:

| family | rate | vs the assumed peak |
|---|---:|---|
| FP8 `e4m3 × e4m3` | **194.8 – 205.8 TFLOP/s** | **375 – 448 %** |
| BF16 `bf16 × bf16` | **54.1 – 56.5 TFLOP/s** | **147 – 171 %** |

So the practical ceiling is **≥205.8 TF FP8** and **≥56.5 TF BF16**. Stage 89's probes were not ceilings; they were one MMA shape's throughput.

## What that does to our numbers
| our kernel | measured | stated then | **true** |
|---|---:|---:|---:|
| FFMA FP8/BF16 tile | 5.13 TF | ~11 % of 45.9 | **2.6 % (38× behind the library)** |
| I-133 HMMA tile | 21.11 TF | ~46 % of 45.9 | **39 % of the BF16 library rate (2.66×)** |
| `_f32x` two-term HMMA | 5.607 TF | 20.2 % of 27.7 | **35× behind the library's FP8 rate** |

**Every "% of peak" figure in `run-log.md` is 3–4× too generous.** Where we said "3–20 % of peak", read **"2.6–10 %"**. The deficit I described as
16.5× is closer to **38×** on the dense family.

## The trap in the good news, which is the real finding
Those library rates need **matched dtype pairs**: `e4m3 × e4m3` for the 196 TF figure, `bf16 × bf16` for the 56 TF figure. Our workload is
**FP8 weights × BF16 activations**, and cuBLASLt returns **`CUBLAS_STATUS_NOT_SUPPORTED` (15) for `MIXED_AB=1` at all seven shapes**.

**So the fast path requires a dtype pair this project has refused.** The two ways to get one:
1. **Quantise activations to E4M3** — the W8A8 arm, **refused** on measured quality grounds.
2. **Widen dense weights to bf16** — +3.55 GB resident, and a repack that **I-075 forbids**.

**The hammer exists and our own quantisation policy is what blocks it.** That is a policy decision for the user, not a kernel decision for a lane.

## And it is moot tonight anyway
Kernel time is **not the wall**. Copies are: **host-blocked 26.9 s of a 32.16 s chunk** at 4,096 (84 %), linear in tokens. A library that makes kernels
free moves the wall by ~28 % of kernel time at best. **Deleting the copies needs no policy decision**, which is why that lane is the right one to have
running overnight.
