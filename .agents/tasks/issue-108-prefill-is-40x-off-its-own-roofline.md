# I-108 — prefill runs at 0.09 % of peak; find the structural defect, not the tuning

## The numbers that say something is wrong
| | ours | basalt (`pp4.md` §5, reproducible) |
|---|---:|---:|
| prefill | **56.6 tok/s** (17.668 ms/token, 448-token chunk, FP8) | **1755 / 2400 / 3085 tok/s** at 16384 / 32768 / 65536 |
| FLOPs/token (top-10 of 512, ~6 G active params) | ~12 GFLOP | ~12 GFLOP |
| achieved | **0.68 TFLOP/s** total, 0.17/card | ~21 TFLOP/s total, ~5.3/card |
| **% of NVFP4 peak (192.5 TFLOPS/card)** | **0.09 %** | **~2.7 %** |
| cost to read all 132.6 GB of weights **once**, at 427 GB/s | **160 ms** | ~155 ms |
| our actual chunk time | **7,915 ms** | 9,330 ms for 16,384 tokens |

So we are **~50× worse than "read the whole model once and multiply it"**, while their engine is at the same order as that floor. And the fetch is
**not** the cause: our own prefill fetch audit reports **56.6 MB/token, 8.5 ms span, 0.9 ms exposed** — hidden behind compute.

## The hypothesis to test (from stage 52, never fixed for this path)
**Prefill re-reads every weight per token-row.** Stage 52 measured `grid.y = 448` on the prefill GEMM: the token dimension tiles the *grid*, not the *block*,
so each block re-reads the weight tile from HBM. At 448 tokens that is **448 × 3.74 GB ≈ 1.7 TB per chunk ⇒ ~3.9 s**, the right order for the 7.9 s we measure.
Their equivalent tiles tokens *inside* the block: `mma kind::mxf4nvf4`, `kTileTokens = 64`, `kMaxExperts = 16` per launch
(`~/opt/basalt/git/include/basalt/prefill/moe_fp4.hpp:1-13`) — one weight fetch, 64+ tokens multiplied against it.

## Measurement first — three numbers, in this order
1. **HBM read bytes per prefill chunk**, measured (device counters or the existing audit), against the floor: weights-once (≈132.6 GB, since a 448-token chunk
   activates essentially all 512 experts per layer) + KV. If it comes back near **1.7 TB**, the re-read hypothesis is confirmed with a number.
2. **Achieved TFLOPs and % of peak** per family: dense projections, expert gate/up/down, attention, GDN, and the head. Name which family carries the 0.09 %.
3. **Kernel shape at prefill**: for the 5 largest kernels, the grid and block shape, tokens per block, and the implied weight bytes re-read per block. A block with 1
   token per weight tile is the defect; 64 is theirs.

## Then fix, in the order the numbers say
- If it is weight re-read per token-row: **tile the token dimension inside the block** (weight-stationary), the way the dense family was already fixed in stage 53
  (14.2× on its family, bit-identical). Expect the expert path to dominate, since it is 512 experts × 48 layers per chunk.
- If it is the expert path's launch shape (small M per expert, one launch per expert): batch the chunk's union of experts into one grouped launch with M ≥ 64 per
  expert, which is exactly `kMaxExperts = 16`-style grouping.
- If it is a scarce resource (registers/shared memory) preventing larger tiles, say so with occupancy numbers, and give the tile that would fit.

## Acceptance
1. **The three measurements above**, as numbers, with the floor stated for each.
2. Prefill improvement measured against **17.668 ms/token @448** on the same 448-id list, with p10/p90 and the id hash; **and** the same run at whatever chunk the
   fix allows, since chunk and tiling interact.
3. **Bit-identical prefill logits** where the arithmetic allows (the existing chunked-vs-recurrent and last-row checks), otherwise a dtype-derived tolerance with
   its reason.
4. Ids exact; `real_quality` unchanged; both gates.
5. If the fix is not achievable in the window, **the three measurements alone are the deliverable** — a named structural defect with numbers is worth more than a
   half-tiled kernel.

## Rules
One lane; nothing else on the box; runs start under load < 1.5; a wall delta under 10 ms is labelled, not claimed. Do not change the 448-token chunk ceiling in this
lane — that is a separate memory question, and the fix must be shown to work at the *current* chunk first.
