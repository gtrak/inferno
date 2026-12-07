# Plan to 2,000 t/s single-card (from 394), 2026-12-07

Baseline: `c013f0d`, **2.541 ms/token = 394 t/s**, KLD 0.05462 (inside basalt's 0.05568),
chunk 4,096, empty environment. Card 0 runs at **63.5 % SM utilisation**; cards 1–3 idle
(recorded in `night-round2-summary.md`).

Neither aim needs FP4. Every number below is a saving in the *device* board measured by
`INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=4096` at chunk 4,096 — 6,392 ms of
sampled device time in a 12,935 ms instrumented forward, **36,421 launches per chunk**.

## The board (audit, shares are what the recording is for)

| family | launches | ms | % device | µs each |
|---|---:|---:|---:|---:|
| `moe_grouped_dequant_hmma` | 4,506 | 1,496 | 23.4 | 332 |
| `ew_hyper_mma_bf16` | 97 | 1,229 | 19.2 | 12,669 |
| `gdn_prefill` | 36 | 1,091 | 17.1 | 30,315 |
| `attn_prefill_mma` | 3,072 | 584 | 9.1 | 190 |
| `gemv_q8_rows_mma_staged` | 108 | 562 | 8.8 | 5,202 |
| `gemv_q8_rows_mma_staged_f32x` | 756 | 256 | 4.0 | 339 |
| `ple_project_bf16_tiled` | 2 | 139 | 2.2 | 69,464 |
| `moe_scatter_rows` | 1,502 | 132 | 2.1 | 88 |
| `gemv_q8_quantize_rows_f32` | 756 | 119 | 1.9 | 157 |
| `model_gather_bf16` | 6,144 | 99 | 1.5 | 16 |
| `model_inject` | 96 | 82 | 1.3 | 851 |
| `indexer_project_tiled` | 12 | 72 | 1.1 | 6,006 |
| `moe_dense_f32_gemm` | 48 | 71 | 1.1 | 1,470 |
| `moe_silu_mul` | 1,550 | 60 | 0.9 | 39 |
| **`moe_convert_f32`** | **16,396** | 57 | 0.9 | 3.5 |
| `model_moe_combine` | 48 | 57 | 0.9 | 1,177 |
| `indexer_block_scores` | 192 | 56 | 0.9 | 290 |

Two facts dominate: **the three biggest families are 60 % of device** (expert, hyper,
gdn), and **the launch count is absurd** (36,421 per chunk, of which 16,396 are
`moe_convert_f32` alone).

## Aim 1 — the three big families to their measured ceilings

| # | task | now | target | why it is reachable | owner gate |
|---|---|---|---|---|---|
| 1.1 | **expert block 32 → 64 rows** | 1,496 ms | ~800 | a block expands its whole 128-col strip whatever its live rows; at 4,096 tokens an expert owns 4.1 tiles, so 4.1x redundant expansion. Shared: 63,552 → **80,960 B** (128 rows is impossible at 115,776 B) | per-row bit-identity + wall |
| 1.2 | **expert fill: 610 MB pool** | (with 1.1) | ~600 | `capacity = min(pool_slots, top_k)` makes 22 batches/layer of 10 experts; ~220 resident slabs collapses that | assert the claim, wall |
| 1.3 | **hyper: 5.8 → ≥12 TFLOP/s of `mma`** | 1,229 ms | ~600 | it is 5.8 TF of `mma` against **18.1 measured on the dense tile**; the gap is one n-tile per warp in `up` and single-buffered staging | oracle ≤1e-5 + wall |
| 1.4 | **gdn: FFMA → HMMA on the contraction stages** | 1,091 ms | ~400 | 933 GFLOP/s = **3.9 % of the FFMA peak**, and 88.4 % of its work is contraction | oracle 4e-3 + wall |
| 1.5 | **dense staged tile to price** | 562 ms | ~350 | 10.15–10.49 TFLOP/s was measured at the pure shape; the forward runs 5.2 ms/launch at 108 launches | KLD arm (plane arithmetic unchanged) + wall |

## Aim 2 — kill the launch count

36,421 launches a chunk. At ~3–5 µs of issue each that is 110–180 ms of pure issue,
and it is also why card 0 sits at 63.5 %: every launch is a serialisation point.

| # | task | launches | now | target |
|---|---|---:|---:|---|
| 2.1 | **`moe_convert_f32` folded into its producer** | 16,396 | 57 ms | 0 (epilogue work) |
| 2.2 | **`model_gather_bf16` batched** | 6,144 | 99 ms | ~96 |
| 2.3 | **`attn_prefill_mma` grouped** | 3,072 | 584 ms | ~384 (and 8x fewer launches) |
| 2.4 | **`moe_scatter_rows` / `moe_silu_mul`** | 3,052 | 192 ms | as few as the batch count allows — **scatter is per-batch by construction** (per-batch reused buffer), silu feeds down in-batch; so this one is bounded, not zero |

## Aim 3 — occupancy and amortisation (the last rung)

- **36,421 → ≤4,000 launches** and the SM util from 63.5 % to >90 %: the same wall on a
  busier card is ~1.4x before any kernel changes.
- **chunk 16,384** via MoE-phase tiling at 4,096 rows (frees 2.4 GB of the 7.65 GB arena).
  512 → 4,096 was worth **3.2x** on its own; a further 1.2–1.5x is the expectation.
- **expert tile fill to the bf16 floor** (209 µs/token): the remaining term after 1.1/1.2.

## Ladder, with the gate that judges each rung

| rung | from | what lands | judged by |
|---|---|---|---|
| **R1** | 394 → **574** | 1.1, 1.3, 1.4 (in that order) | wall, empty env, `< 1.78 ms/token` |
| **R2** | 574 → **1,000** | 1.2, 1.5, 2.1, 2.2 | wall `< 1.00 ms/token` |
| **R3** | 1,000 → **1,500** | 2.3, 2.4, occupancy | wall `< 0.67 ms/token` |
| **R4** | 1,500 → **2,000** | chunk 16,384 + fill floor | wall `< 0.50 ms/token` |

Each rung: one work item at a time, one card, patch → gate → **foreground wall against the
rung's number** → commit or reject. Quality gate unchanged: **KLD ≤ 0.05568**, we sit at
0.05462, and anything that changes an activation operand owes its own 100-chunk arm.

## What would falsify this plan

- If hyper cannot exceed ~8 TF because the hi/lo split doubles the MACs, R1 lands lower and
  R2 has to carry it.
- If card 0's 63.5 % is a **serial-dependency** limit (route readback per layer) rather than
  occupancy, then launch folding is not enough and the per-layer round-trip has to go —
  that is the one structural change with no measured pilot yet.
- If chunk 16,384 is refused by the state carve and KV rather than the MoE buffers, R4's
  amortisation is smaller than expected.
