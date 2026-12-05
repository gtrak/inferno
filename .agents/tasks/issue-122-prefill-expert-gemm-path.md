# I-122 — prefill's expert path is 85× off its byte floor at 0.35 % of peak: price the three GEMM routes

## The measurement that frames it (stages 81/84/85, all ours)
```
chunk 1,024:  13.294 ms/token = 75.22 tok/s   → 13.6 s per chunk
expert set read once per chunk (a chunk touches all 512 experts/layer): 68 GB / 427 GB/s = 159 ms floor  → 85× off
expert path:  0.35 % of NVFP4 peak (FFMA GEMV, one token row per 64-thread block)
fetch:        0.1 ms exposed of a 5.8 ms span — fully hidden, not the problem
host:         ~2.5 s of a 6.4 s chunk (at 448) — the *next* target, not this one
```
**Prefill is compute-bound on the expert path because the block-scaled 4-bit MMA needs 4-bit activations on both sides**, and **W4A4 is refused** — stage 85 measured it at 9.8× worse prefix KL with a failed chunk-equivalence gate.

## Why the weight dtype is nearly free for prefill
Every expert is read **once per chunk**, so the expert-bytes term barely moves with dtype while the compute term moves enormously:

| route | expert bytes/chunk | byte time @427 GB/s | compute (est.) | quality |
|---|---:|---:|---|---|
| NVFP4 + FFMA GEMV (today) | 68 GB | 159 ms | **~12 s (measured)** | baseline |
| NVFP4 + 4-bit MMA (W4A4) | 68 GB | 159 ms | ~25 ms | **refused** (measured) |
| **BF16 staging + BF16 GEMM** | 272 GB | 637 ms | ~250 ms | **none** — more precise than the source |
| FP8 staging + FP8 GEMM (W4A8) | 136 GB | 318 ms | ~120 ms | needs a KL check |
| **mixed-width MMA (`mxf8f6f4`): FP8 A × FP4 B, slab in place** | 68 GB + A | 159 ms | ~120 ms | W4A8, no repack |

## Scope — price all three, implement the cheapest that works
1. **Verify the hardware/toolchain claims first**, because the whole lane rests on them: does sm_120 expose a block-scaled MMA whose A and B widths differ (`mxf8f6f4`-class) and can its B operand be the checkpoint's per-16 E4M3-scaled NVFP4 slab **in place**? Cite PTX/CUTLASS or measure it. **If not, say so and drop that row.**
2. **BF16 staging**: per-group staging so it fits 16 GB (a whole layer's 512 experts is 5.7 GB dequantised — too big; a group of ~64 is 0.7 GB). Measure the staging cost per chunk, amortised over the chunk's tokens.
3. **W4A8 (FP8 activation) via staging or mixed MMA**: needs a KL run at 2,048 against **9.0522e-3** and the **chunk-equivalence** check that killed W4A4.
4. **Report the three routes' arithmetic** — bytes, staging, compute, quality — and implement the one the numbers pick, at the **same ids and chunk**.

## Acceptance
- The three routes priced with **measured** numbers where they exist and clearly-labelled estimates where they do not.
- If any route is implemented: **prefill ms/token and tok/s at 1,024** against **13.294 / 75.22**, ids exact (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`), **KL at 2,048 with chunk stated**, and the chunk-equivalence check.
- If none can be implemented in the window, **the priced table plus the hardware verdict is the deliverable** — that alone decides the next three lanes.

## Rules
One lane; two measurement runs then report; `--warmup 12`; **state the burst/chunk length on every number**. Do not change the chunk policy, the fetch, placement, the arena, or the decode path. **No W4A4** — it is refused and measured; do not re-open it. If BF16 staging is the answer, its memory cost must be stated against the 15.4 GiB card, because "it fits" is a claim that has been wrong before.
