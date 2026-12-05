# I-131 — prefill's four biggest kernels are GEMV-shaped with the token dimension in the **grid**. Tile M inside the block.

## The map (100 % coverage, chunk 4,096, 32,063 ms forward = 87.8 % kernels + 12.2 % residual)
| family | ms | % device | % wall | launches | ms each | grid |
|---|---:|---:|---:|---:|---:|---|
| **`ew_hyper_mix_bf16`** | **12,466.6** | **44.28** | **38.88** | 97 | 128.52 | **4096×1** |
| `gemv_fp8_rows_tiled_f32x` | 4,517.2 | 16.05 | 14.09 | 756 | 5.98 | 256×8…80 |
| `gemv_fp8_rows_tiled` | 3,953.9 | 14.05 | 12.33 | 108 | 36.61 | 256×80…320 |
| **`gdn_prefill`** | 3,384.1 | 12.02 | 10.55 | 36 | **94.00** | **48×1** |
| `moe_grouped_dequant_hmma` | 1,506.2 | 5.35 | 4.70 | 4,488 | 0.336 | — |
| `ple_project_bf16` | 491.2 | 1.74 | 1.53 | 2 | 245.59 | **4096×5** |
| `indexer_project` | 398.8 | 1.42 | 1.24 | 12 | 33.23 | **4096×5** |
| Σ kernels | 28,151.1 | 100 | 87.80 | 35,527 | | |
| residual | 3,912.2 | | 12.20 | | | |

**The top four are 86.4 % of device time, and three of them put the token dimension in the GRID** — one block per token, so every block re-reads its weight tile and
there is no reuse across tokens. That is stage 52's `grid.y = 448` pathology, still present in prefill for every family except the expert one.

**Hyper alone: ~5.4 TFLOP of bf16 work per chunk → ~164 ms at 32.9 TFLOP/s roofline, against 12,467 ms measured — 76× off.**

## Scope — one kernel first, in this order, each measured alone
1. **`ew_hyper_mix_bf16`.** Tile the token dimension **inside the block** (weight-stationary: fetch a weight tile once, multiply M tokens against it), targeting ≥ 1,024 tokens per
   block. This is 39 % of the wall on its own. Bit-exactness is **achievable here** because the arithmetic per output is unchanged — assert it.
2. **`gemv_fp8_rows_tiled` / `_f32x`** (30 % combined). Same treatment; FP8 so the accumulation order per output row must be preserved — assert bit-identity or state precisely why not.
3. **`gdn_prefill`** at **48×1** (36 launches × 94 ms) is almost certainly one block per *something* tiny — the grid alone explains it. Fix or name it.
4. `ple_project_bf16` / `indexer_project` at **4096×5** — the same shape, 3 % combined, lower priority.

## Acceptance
- Per family: **ms, grid before/after, tokens per block, % of its roofline**. The roofline for a bf16/FP8 GEMM at these shapes is the one stage 89 measured: **bf16 84.5 %, fp8 81.2 %** of peak at M=1024 — those are the bars.
- **Bit-identity** where the arithmetic allows; otherwise the measured tolerance with its reason, and **no change to ids or KL** (`9.0522e-3` at 2,048 with chunk stated).
- Prefill at chunk 4,096 against **7.847 ms/token = 127.4 t/s**, and the **same id list** (`fnv1a64 925e9008f57ca325`) — CX found the id list changes the fetch by 50 % across runs, so it is part of the arm.
- Both gates.

## Rules
Two measurement runs then report; `--warmup 12`; chunk and burst stated. Pin `INFERNO_DEQUANT_PREFILL=1` and `INFERNO_CHUNK_TOKENS=4096`. **One kernel per run** so each number is attributable. Do not touch the expert kernel, the fetch, placement or
the chunk policy. If a family cannot be tiled without changing its arithmetic, say so and stop on that family rather than shipping a numerically different prefill.
