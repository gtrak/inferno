# Plan to 2,000 t/s single-card (from 394), 2026-12-07

Baseline: `c013f0d`, **2.541 ms/token = 394 t/s**, KLD 0.05462 (inside basalt's 0.05568),
chunk 4,096, empty environment. Card 0 runs at **63.5 % SM utilisation**; cards 1–3 idle
(recorded in `night-round2-summary.md`).

Neither aim needs FP4. Every number below is a saving in the *device* board measured by
`INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=4096` at chunk 4,096 — 6,392 ms of
sampled device time in a 12,935 ms instrumented forward, **36,421 launches per chunk**.

## The board at 4,096 tokens, per token (corrected — the 512-token board over-stated expert headroom ~2x)

Audit measured on `c013f0d`; device ms scaled from the instrumented forward (12,935 ms) to the clean
wall (10,406.027 ms), so these are device time, not wall.

| family | µs/token | ceiling already measured on this card |
|---|---:|---|
| `moe_grouped_dequant_hmma` | **294** | 10.4 TF/s = **57 %** of the 18.1 bf16 tile (only ~1.7x left) |
| `ew_hyper_mma_bf16` | **241** | 5.8 TF/s of `mma` = 32 % of 18.1 (2-3x left) |
| `gdn_prefill` | **214** | 0.93 TF/s = **3.9 %** of the 23.7 FFMA peak; 88 % contraction (3-4x left) |
| `attn_prefill_mma` | 115 | 3,072 launches at 0.19 ms |
| `gemv_q8_rows_mma_staged` | 110 | 5.2 ms/launch, 10.4 TF at the pure shape |
| `gemv_q8_rows_mma_staged_f32x` | 50 | — |
| `ple_project_bf16_tiled` | 27 | 10x off its 1.42 ms roofline |
| scatter / quantize / gather / inject / indexer / dense-f32 / silu / convert / combine / scores | ~143 | mostly launch-shaped |
| **device total** | **1,210** | |
| **non-device (wall − device)** | **1,331** | of which **`route_ids` = 814 µs/token** |

**So the wall is 48 % non-device, and one copy site is 61 % of that.** That is the plan's real
shape: R1 and R2 are scheduling, R3 and R4 are kernels, and only R5 is amortisation.

## Ladder (revised against the corrected board)

| rung | target | from | what lands | judge |
|---|---|---|---|---|
| **R1** | 394 → **579** | 2,541 | route readback off the critical path (−814) | wall `< 1.73 ms/token` |
| **R2** | 579 → **800** | 1,727 | the rest of the non-device term (−517: fetch exposure, launch gaps) + `moe_convert_f32` folding (16,396 launches) | wall `< 1.25 ms/token` |
| **R3** | 800 → **~980** | 1,250 | hyper to 12+ TF (−124), gdn FFMA → HMMA (−106) | wall `< 1.02 ms/token` |
| **R4** | 980 → **~1,330** | 1,020 | expert to 80 % of ceiling (−84), attention grouped (−60), dense to price (−40), small families (−80) | wall `< 0.75 ms/token` |
| **R5** | 1,330 → **2,000** | 750 | occupancy (card 0 63.5 % → 90 %), chunk 16,384 amortisation, fill floor | wall `< 0.50 ms/token` |

Each rung: one work item, one card, patch → gate → **foreground wall against the rung's number** →
commit or reject. Quality gate unchanged: **KLD ≤ 0.05568**, we sit at 0.05462.

## What would falsify this plan

- If hyper cannot exceed ~8 TF because the hi/lo split doubles the MACs, R1 lands lower and
  R2 has to carry it.
- If card 0's 63.5 % is a **serial-dependency** limit (route readback per layer) rather than
  occupancy, then launch folding is not enough and the per-layer round-trip has to go —
  that is the one structural change with no measured pilot yet.
- If chunk 16,384 is refused by the state carve and KV rather than the MoE buffers, R4's
  amortisation is smaller than expected.
