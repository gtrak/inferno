# I-136 — hyper-connections at prefill are FFMA at 3.5 % of peak: 5,414 ms, ~27× available

## The measurement (stage 94 tiling + stage 93 phase map)
| | value |
|---|---|
| family, chunk 4,096 | **5,414.3 ms** — 25.7 % of audited device time, 21.7 % of the 24,961 ms wall |
| grid | **512×1**, 8 tokens/block, 256 threads |
| work | **5.256 TFLOP of f32 FFMA** per chunk |
| achieved | **0.971 TFLOP/s = 3.50 % of the 27.71 TFLOP/s f32 peak** |
| at bf16 tensor-core rates (32.9 TFLOP/s × 84.5 %) | **~190 ms — 27×** |

**Its operands are already BF16** (the weights are bf16 and the activation stream is bf16), so this is the *same* conversion that gave 4.9× on the dense family in stage 96 — dequantise-into-shared
→ HMMA — except there is nothing to dequantise: it is a bf16×bf16 GEMM that is being done with FFMA.

## Scope
1. **Rewrite `ew_hyper_mix_bf16_tiled` as a bf16 HMMA GEMM**: tile M (tokens) 64–128, N by the hyper width, K = 2,560, `mma` bf16→f32 accumulate, shared-memory staging of the weight tile.
   Keep the **bit-identity property if it survives** (stage 94 got 0 ulp by preserving each output's FMA order — an MMA changes that, so expect KL-gate evidence instead; that is fine, KL is the gate).
2. **Watch the 8-tokens-per-block limit and the register/shared budget** — stage 96 went 84 regs/3 blocks → 106 regs/4 blocks and won on tensor cores, not occupancy.
3. **Report**: ms, grid, tokens/block, TFLOP/s, % of the bf16 roofline, blocks/SM, registers — before/after.

## Acceptance
- Family ms and % of roofline before/after.
- **KL on BOTH gated arms** (66-id and 2,103-id, chunk stated) — the 2,103-id arm is gated and on by default since stage 97.
- Wall at chunk 4,096 against **6.094 ms/token = 164.07 t/s**, ids `925e9008f57ca325`, `--warmup 12`, chunk and burst stated.
- Both gates; register any new env var.

## Rules
**Do not pin `INFERNO_DEQUANT_PREFILL` on a KL arm** (stage 97: it moves the FFMA baseline itself, 1.7180e-1 vs 1.4686e-1). Pin it for wall arms only and say so. Two runs then report. Do not touch the expert kernel, GDN, `_f32x`, the fetch, placement or the chunk policy.
**Check the box is clear before measuring** — another lane may be gating; a measurement taken beside a gate voids.
