# I-112 — the expert prefill kernel is a GEMV doing a GEMM's job: 84.4 % of kernel time at 0.35 % of peak

## Measured (I-108 Stage 1, 448-token chunk, 48 layers, 4,096 context)
| | value |
|---|---:|
| `gemv_nvfp4_f32_split_rows` (routed experts), prefill | **3,165.2 ms of 3,752.5 ms kernel time = 84.4 %** |
| its share of the whole 6,995 ms forward | **45 %** |
| achieved | **668 GFLOP/s = 0.35 % of NVFP4 peak**, 2.8 % of fp32 FFMA |
| launch shape | grid `{n/8 × m}`, **64 threads**, **one token row per block**, 115 KB weights/block |
| weight reads | **594.5 GB/chunk** vs a **25.9 GB** floor — each touched expert read **23.1×** (194 experts/layer) |
| where those reads land | mem util **4.5 % mean / 14.5 % max** vs SM util **100 %** → ~19 GB/s DRAM, the rest **L2** |
| dense comparison | `gemv_fp8_rows_tiled_f32x` = `{28 × 8}`, 256 threads, **16 token rows/block**, ~10 % of FP8 peak |

**A tensor-core GEMM at 30 % of the FP4 peak would cost 36.6 ms instead of 3,165 — 86× on that family, and it is the 56 tok/s.**

## The constraint that shapes the fix
**Token-tiling alone does not work**, and we have already measured why: stage 53's token-tiled variant made this family **2.3 % slower**, because the weights were
**already L2-resident** — 0.92 MB of slice hits L2 across its ~23 rows. The win is not "re-read less from HBM"; it is **"accumulate in the block-scaled tensor core
instead of FFMA"**. So the token tile must arrive **together with** the MMA in the block, not before it.

## Scope
1. **A prefill expert GEMM on the native NVFP4 slab**: `M` = token rows in the tile (16–64), `N` = expert intermediate, `K` = hidden, with the **block-scaled MMA**
   reading the slab **in place** (I-075: no repack, ever) and the per-token routing accumulated across the union of routed experts as the current path already does.
   This is the shape the dense path already uses; it is the expert path that lacks it.
2. **Keep the decode path untouched** — decode is M=1 and the GEMV is right for it. This is a prefill-only kernel, selected by chunk size, and the selection must be
   asserted rather than assumed.
3. **Bit-identity is not available across a different accumulation order**, so state the comparison honestly: validate against `core/src/ref/` with identical
   dtype-rounded inputs and a **dtype-derived tolerance with its reason**, and require the **end-to-end** evidence: same ids, and `real_quality` KL at 2,048 positions
   (`9.0522e-3` baseline) reported with its chunk size.
4. **Measure**: family ms and % of peak before/after, and the chunk time and tok/s — against **17.668 ms/token = 56.6 tok/s at the 448-id list**.

## Acceptance
1. The family's ms and % of peak, measured, with the launch shape stated.
2. Chunk time and tok/s against 17.668 ms/token, same 448 ids, with p10/p90.
3. Ids exact (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`), KL gate stated with chunk, `real_quality` unchanged or the movement reported.
4. Both gates. **This is the largest single win on the board — if it stalls at 5 % of peak, report the number and the stall point rather than tuning indefinitely.**

## Rules
One lane; runs start under load < 1.5; voided runs reported not quoted; a wall delta under 10 ms is labelled. Do not change the chunk ceiling, the tier, or the decode path.
Do not repack. If the MMA cannot read the slab in place for this shape, **that is a hard structural finding** — report it and stop rather than staging a repack.
