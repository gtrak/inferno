# W18-VERIFYROOM — fresh tokens=3 verify room table on trunk `68010cd`, three bit-identical rows-form items: `gemv_q8_rows_shared_f16` exact rows-3 entries (−0.394 ms family), `gemv_q8_rows_f32x_f16` shared-band rows-2 (−0.132), `ew_hyper_up_bf16_rows_streams4` exact rows-3 (−0.170); whole verify forward device **−0.714 ms**, paired `mtp_verify` wall k=2 **−0.732 ms**, k=4 −0.206, k=1 +0.016; **B projected 100.76 → 103.07 t/s (R 27.893), clears basalt's 101.8–102.7**

Lane W18-VERIFYROOM (slot-16), branch `lane/w18-verifyroom` off trunk
`68010cd` (W17-SERVED4 + W18-FIXED2 + W18-BASEROOM merged). 2026-12-21.
Code commits **`64ea7ca`** (q8 rows-shared exact m=3 entries + tests),
**`04adc17`** (wide test shape aligned to the 8-lane row group), **`abb331d`**
(f32x shared rows-2 kernel + exec dispatch + test; hyper `up` rows3 entry);
pushed to `origin/lane/w18-verifyroom`. This note, the evidence copy under
`.agents/notes/w18-verifyroom/` and the `REFUTED.md` rows are committed
separately (rule 7). Six lock sessions, each one whole-box `gpu-lock.sh` hold:
s1 `13:31:34–13:33:32 UTC` (fresh trunk room table, 1.97 min), s2a
`13:55:14–14:00:18` (ctl vs arm1 device pair + shards, 5.1 min), a ~1 min gemv
shard hold after the test-shape fix, s2b1 `14:04:37–14:19:14` (item-1 paired
walls, 14.6 min), s3a `14:28:29–14:33:29` (arm2 shards + arm1→arm2 device
pair, 5.0 min), s3b `14:34:10–14:51:56` (final paired walls, 17.8 min), s3c
`14:52:59–15:09:53` (identity, determinism, decode burst, 16.9 min), plus
short bench screens (each < 30 s, one card under the box lock). No build ran
inside any lock; tree was `abb331d 0 dirty` at every session's open and close.

## 0. Verdict

* **Fresh tokens=3 verify forward room table on trunk `68010cd`** (recorded
  forward #99 of `mtp_verify` k=2 STEPS=96 SKIP=98; 48 layers, device route,
  0 cold fetches, **1,208 launches**; 4-rank event sum recorded **28.375 ms**,
  bracket **3.443 ms**, net **24.932 ms**; session-1 replicate 28.358 /
  24.915). Recorded 4-rank device sum over-counts the wall by **3 × 0.377 =
  1.131 ms** for the four parallel banded head launches (`gemv_q8_rows_
  shared_f32_f16`), so the wall-serial device plane is **23.80 ms**.
  Full table in §2; top rooms: `gemv_q8_rows_shared_f16` **0.987 ms**
  (82.5 % of its 4.651 ms floor), `ew_hyper_up_bf16_rows_streams4` **0.852**
  (61.1 %), `gemv_q8_rows_f32x_f16` **0.792** at ideal weight-once bytes
  (43.1 %; 188.7 MB/layer activation L1 traffic + weight re-read a row),
  `gdn_decode_reg_state_rows` 0.737 (39.3 %, serial recurrence),
  `ew_hyper_down_bf16_rows3` 0.479 (73.9 %), `gemv_q8_pair_f32x_rows_split_f16`
  0.385 (47.8 %), `moe_router_rows_topk` 0.358 (42.6 %),
  `gemv_nvfp4_f32_split_grouped_gate_up_rows` 0.335 (92.6 %), `..._rows` 0.273
  (88.4 %).
* **Largest addressable items taken (all bit-identical; arithmetic untouched,
  so no KLD arm is owed — rule 20 triggers on arithmetic):**

  | item | kernel (launches) | mechanism (registers / occupancy; rule 37 class: no tensor pipe) | bench | family net ms (ctl → arm2) |
  |---|---|---|---|---:|
  | 1 `64ea7ca` | `gemv_q8_rows_shared_f16` (108) | exact m=3 body in two wave-aligned entries: 256-thread/32-row (`__launch_bounds__(256,4)`, **62 regs 0 spills**) for `n ≤ 4096`; 128-thread/16-row (`__launch_bounds__(128,11)`, **40 regs 0 spills**, 44 warps/SM) for `n > 4096` (qkv/z); generic 9-slot body had 58 regs 4 blocks/SM and 9 guarded accumulators | qkv 70.02→63.83 µs, z 43.85→39.51, out 41.12→40.00 (8 cold matrices, `bench_q8v`) | **5.638 → 5.240 (−0.398; arm1 −0.395)** |
  | 2 `abb331d` | `gemv_q8_rows_f32x_f16` → `gemv_q8_rows_f32x_shared_rows2_f16` (60 = 48 shared down + 12 o_proj) | weight-once shared band, two output rows a lane over `m` rows (same 8-lane unit order/`reduce_row_group`); **94 regs 0 spills**; wired for verify rows 2..9, `decode_form`, no injection, `n > rows_split_max_n` (640) | o_proj 73.92→62.95 µs, shared down 9.00→7.87; rows 2 51.63→48.12 / 6.33→5.93; rows 5 119.41→99.37 / 13.10→11.93 (`bench_f32x`) | **1.391 → 1.235 (−0.156; arm1→arm2 −0.132)** |
  | 3 `abb331d` | `ew_hyper_up_bf16_rows_streams4` → `ew_hyper_up_bf16_rows3_streams4` (97) | exact rows-3 single-tile entry `__launch_bounds__(128,9)`; **56 regs 0 spills** (9 blocks/SM = 36 warps → 640-block grid 1.98 waves vs dispatcher's 64 regs / 8 blocks / 2.22 waves; W18-BASEROOM's flat screen was at 64 regs / 8 blocks) | rows 3 22.57→21.59 µs, 0 words differ (`bench_up`) | **2.193 → 2.036 (−0.157; arm1→arm2 −0.170)** |

* **Whole verify forward device delta (trunk `68010cd` ctl → final arm2,
  same launch count 1,208):** recorded 28.375 → 27.661 ms (**−0.714**, bracket
  unchanged 3.443) — net **24.932 → 24.218**. Mechanism sum −0.697 ms
  (item 1 −0.395 in session 2a, items 2+3 −0.132/−0.170 in session 3a); the
  remaining −0.017 is net cross-session co-resident drift (routed gate_up
  +0.025, arm1→arm2 co-residents +0.048, etc.).
* **Paired `mtp_verify` walls (trunk ctl vs final arm, medians of 4 ranks):**

  | k (rows) | STEPS | pairs (arm − ctl) | mean / median | per-rank | read |
  |---:|---:|---|---:|---|---|
  | **2 (3 rows)** | 96 | −0.682 / −0.717 / −0.798 | **−0.732 / −0.717** | all 12 rank deltas negative, −0.65…−0.85 | **lands 1:1 with device −0.714** |
  | 1 (2 rows) | 48 | +0.016 (one pair) | +0.016 | +0.002…+0.030 | unchanged within noise (item 2 only; its rows-2 bench win did not show) |
  | 4 (5 rows) | 24 | −0.206 (one pair) | −0.206 | −0.160…−0.268 | item 2 rows-5 (all ranks negative) |

  Item 1 alone (ctl vs arm1 `04adc17`, session 2b1) measured k=2 pairs
  −0.155 / −0.570 mean **−0.363**; k=1 +0.058; k=4 −0.135. The device win
  **does show in the wall** on every plane measured: verify whole-forward
  device −0.714 vs k=2 wall −0.732 (0.018 apart); item 1 family −0.394 vs
  wall −0.363. No W17-HYPERDOWN-style absorption.
* **Projection to served** (W17-SERVED4 measured table + W18-BASEROOM's
  projected baseline on trunk, T from the measured depth mix):

  | prompt/arm | T | baseline R (t/s) | Δverify used | ΔR | R′ | **projected t/s** |
  |---|---:|---|---:|---:|---:|---:|
  | **B adaptive** (k1 6 / k2 42) | 2.875 | 28.532 (100.76) | k1 +0.016, k2 −0.732 | **−0.639** | **27.893** | **103.07** |
  | **B auto** | 2.875 | 28.572 (100.62) | same | −0.639 | 27.933 | **102.92** |
  | A adaptive (30/30) | 2.300 | 26.649 (86.31) | k1 +0.016, k2 −0.732 | −0.358 | 26.291 | **87.48** |
  | structured auto (18/30/24) | 2.583 | 34.100 (75.75) | k1 +0.016, k2 −0.732, k4 −0.206 | −0.370 | 33.730 | **76.58** |
  | fixed k=2 B | 2.875 | 29.101 (98.79) | k2 −0.732 | −0.732 | 28.369 | **101.34** |
  | off | 1.000 | 18.664 (53.58) | — (decode burst neutral) | 0 | 18.664 | 53.58 |

  Sensitivity on the three k=2 pairs: weakest −0.682 → B adaptive **102.91**;
  median −0.717 → **103.02**; strongest −0.798 → **103.28**; B auto weakest
  102.76. **Yes: the branch clears basalt's 101.8–102.7 band, at the top
  (projected 103.0–103.1; worst measured pair still 102.9).** This is a
  projection from paired `mtp_verify` walls and the trunk room table; the
  next measurement is one served window on the merged trunk.
* **Gates all green, bit-identical:** `real_determinism` 16,384 ×2 `ROW-DIGEST
  dc85c99fe0092e4d` ×2, 0 of 248,320 logits differ; `mtp_verify` k=3 guard
  bands on PASS (25 control positions, 13 rounds, ids equal on all four
  ranks); 64-step decode ids one 65-id chain across all 6 decode-burst logs;
  gemv shard 46 passed / 4 skipped / 9 failed = the recorded pre-existing
  int8/q8 digest failures, every shared-band test including the two new ones
  0 words differ (rows 2/3/5/9); elementwise shard All 30 passed (rows 3
  hyper mix bit-identical to three one-token splits); gdn shard All 17 passed
  (rows 2/3/5/9); moe shard 35 passed / 1 skipped / 0 failed; `zig build
  test-cpu` exit 0; host lib 215 passed.

## 1. Prediction (written before the first lock, rule 14)

`/tmp/w18-verifyroom/prediction.md` (committed copy
`.agents/notes/w18-verifyroom/prediction.md`): 1,208 launches; recorded
~28.30–28.45, net ~24.9–25.0; table reproduces W18-FIXED2's session-2 arm
within ±0.10 ms a family; lists the room ordering and predicts a 0.4–0.7 ms
verify device saving reaches 101.8–102.9. Measured: launches 1,208; recorded
28.375/net 24.932; table matched (each family ≤ ±0.03 ms across the two ctl
runs); the three taken items gave **−0.714 ms** device and B projected
**103.07** — larger than the prediction's central −0.5 ms because item 3's
in-situ gain (−0.170) exceeded its bench prediction (−0.095) and item 1
exact-row entries landed at 436/423/418 GB/s (qkv/z/out phase means 92/89/88 %
of the 474.3 ceiling).

## 2. Fresh tokens=3 verify room table (trunk `68010cd`, control)

Command: `INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=… INFERNO_GUARD_BANDS=0
INFERNO_MTP_K=2 INFERNO_MTP_VERIFY_STEPS=96 INFERNO_MTP_VERIFY_DIGEST=0
INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_GAPS=1
INFERNO_LAYER_COST_SKIP=98` on `ctl/mtp_verify` (`logs/diag_ctl_k2.log` s1 and
`logs/diag_ctl_s2.log` s2a). Recorded forward #99 on all four ranks =
first teacher-forced verify forward, tokens=3, 48 layers, device route,
48 layers `fetches=0`, experts per layer 17–30 (sum **1,074**), 1,208 launches
(352/298/256/302 by rank). Wall device net = recorded − 2.85 µs/launch.

| kernel (family) | launches | net ms | MB | floor ms | room ms | GB/s | %ceil |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gemv_q8_rows_shared_f16` (gdn) | 108 | 5.638 | 2,205.9 | 4.651 | **+0.987** | 391.2 | 82.5 |
| `gemv_nvfp4_f32_split_grouped_gate_up_rows` (routed) | 48 | 4.509 | 1,979.6 | 4.174 | +0.335 | 439.0 | 92.6 |
| `gemv_nvfp4_f32_split_grouped_rows` (routed) | 48 | 2.360 | 989.8 | 2.087 | +0.273 | 419.4 | 88.4 |
| `ew_hyper_up_bf16_rows_streams4` (hyper_read) | 97 | 2.193 | 635.7 | 1.340 | **+0.852** | 289.9 | 61.1 |
| `ew_hyper_down_bf16_rows3` (hyper_read) | 97 | 1.836 | 643.6 | 1.357 | +0.479 | 350.7 | 73.9 |
| `gemv_q8_rows_f32x_f16` (shared down + o_proj) | 60 | 1.391 | 284.1 | 0.599 | **+0.792** | 204.2 | 43.1 |
| `gemv_q8_rows_shared_f32_f16` (head band ×4 parallel) | 4 | 1.508 | 675.6 | 1.425 | — | 448.0 | 94.5 |
| `gdn_decode_reg_state_rows` (gdn) | 36 | 1.214 | 226.5 | 0.478 | **+0.737** | 186.5 | 39.3 |
| `gemv_q8_qsplit_f32x_shared_rows2_f16` (qsa_proj) | 12 | 1.017 | 401.1 | 0.846 | +0.171 | 394.5 | 83.2 |
| `gemv_q8_pair_f32x_rows_split_f16` (shared expert) | 48 | 0.737 | 167.1 | 0.352 | +0.385 | 226.7 | 47.8 |
| `moe_router_rows_topk` (router) | 48 | 0.623 | 125.8 | 0.265 | +0.358 | 201.9 | 42.6 |
| `gemv_bf16_rows_split` (gdn) | 36 | 0.255 | 17.7 | 0.037 | +0.218 | 69.3 | 14.6 |
| `attn_prefill_row` (qsa_attention)* | 36 | 0.249 | 50.3* | 0.106* | +0.143 | 201.8 | 42.5 |
| `indexer_project_staged` (indexer) | 12 | 0.230 | 39.3 | 0.083 | +0.147 | 171.1 | 36.1 |
| `ew_hyper_norm_bf16_rows` (hyper_read) | 97 | 0.186 | 11.9 | 0.025 | +0.160 | 64.2 | 13.5 |
| `model_moe_combine` (routed) | 48 | 0.183 | 14.7 | 0.031 | +0.152 | 80.5 | 17.0 |
| `gemv_q8_rows_f32x_split_f16` (qsa k/v) | 24 | 0.173 | 33.4 | 0.070 | +0.102 | 193.6 | 40.8 |
| `ple_project_bf16_tiled` (ple) | 2 | 0.158 | 65.5 | 0.138 | +0.020 | 414.6 | 87.4 |
| `model_gdn_decode_prologue_rows` (gdn) | 36 | 0.084 | — | — | — | — | — |
| `moe_route_resolve` (router) | 48 | 0.038 | 2.6/48 | 0.006 | +0.038 | 68.8 | 14.5 |
| remaining 22 entries | ≤0.058 each | 0.40 | — | — | — | — | — |
| **TOTAL** | **1,208** | **24.932** | **7,995.6** | **16.858** | **+8.075** | **320.7** | **67.6** |

* **Head band:** the four ranks run four **disjoint 62,080-row bands in
  parallel** (168.9 MB each; per-rank recorded 0.379 ms, net 0.377 vs band
  floor 0.356 → **94.5 %**). The table's 4-rank sum (1.508 net / 675.6 MB)
  over-counts the wall by 3 bands = **1.131 ms**; serial-equivalent totals are
  net **23.80 ms**, bytes **7,488.9 MB**, floors **15.79 ms**, room **8.01 ms**
  (335 GB/s serial-equivalent = 70.6 % of ceiling). Note the 1-row decode's
  same family was already at floor (95 %); the verify keeps it there.
* *`attn_prefill_row` bytes are context-dependent: the table's floor uses the
  1-row audit's 2,048-key bytes; the recorded forward is at STEPS=96 (~100
  token context), so its floor here is an upper bound and its room is launch
  + short-context attention, not a 4096-context served number.
* **Reproducibility:** session-1 ctl table (diag_ctl_k2) vs session-2a ctl
  table (diag_ctl_s2): totals 28.358 vs 28.375 recorded; every family within
  ±0.03 ms (`gemv_q8_rows_shared_f16` 5.625 vs 5.638; `ew_hyper_up` 2.195 vs
  2.193; `f32x` 1.377 vs 1.391; routed gate_up 4.516 vs 4.509). Byte floors
  use config dims and the recorded forward's experts sum 1,074
  (`gate_up` 1074 × 2×640×2560×0.5625 = 1,979.6 MB; `down` 989.8 MB).
* **Room decomposition of the two big rooms:** `gemv_q8_rows_shared_f16`:
  kind 1-row kernel is 5.066 net vs 4.651 floor (91.8 %); the rows-3 shared
  kernel at 5.638 is 82.5 %. Its room splits into the generic body's
  nine-accumulator guards / block-shape waves (taken: −0.394 ms) and the
  remaining per-launch tail + activation reads (≈0.59 ms, at 90 % of the
  474.3 ceiling after the take — hill-climb territory per rule 44).
  `gemv_q8_rows_f32x_f16`: the row-batched kernel reads the weight once a row
  and each output row re-reads the f32 activation row (o_proj: 188.7 MB
  activation L1 traffic vs 16.7 MB weight per layer); rows-2-per-lane halves
  activation reads and reads the weight once, but its 64-row blocks at
  n=2,560 give only 320 warps (8.9/SM) so it lands at 63 µs not the 40 µs
  bf16 sibling — the remaining room is latency, taken only to 47.8→? (60
  launches at 1.235 net = 230 GB/s at ideal bytes, ~1.9× weight traffic
  effective). Bench screened the alternative f32x shared kernel at 320 warps
  too (84 `bench_f32x` 62.95/7.87) vs the 2-unit-unrolled rows-2 m=3 body
  (63.37/7.24; only −0.03 ms combined, not taken).
* **Not taken (named so the pool is visible):** `gdn_decode_reg_state_rows`
  0.737 — serial 3-token recurrence; W17-VERIFYFIXED removed the 660 B/thread
  spills and W15-GDNROW established ~0.27 ms/row is the recurrence floor (3
  barriers + gate norm per row), not an addressable kernel knob;
  `ew_hyper_down_bf16_rows3` 0.479 at 73.9 % — W17-HYPERDOWN's grouped
  3-rows-a-warp kernel is already 216 regs 1 warp/block, 108 warps on 36 SMs
  (3/SM); its grid is fixed by 324 output rows / 3; `gemv_q8_pair_f32x_rows_
  split_f16` 0.385 — W16-PAIRSPLIT refuted the weight-once band at this
  n=640 pair shape (40 blocks too few); `moe_router_rows_topk` 0.358 — a
  2560-deep dependent FFMA chain per (column,row), W9-ROW already split rows a
  thread; `gemv_nvfp4_f32_split_grouped_*_rows` at 92.6/88.4 % are at the
  ceiling; `gdn_decode_reg_state_rows` and `moe_router_rows_topk` and `attn_*`
  are reduction/latency-bound (rule 37 class: no tensor pipe).

## 3. What landed

### 3.1 `gemv_q8_rows_shared_m3` / `_m3_f16` and `_m3_16` / `_m3_16_f16` (`64ea7ca`, `04adc17`)

* `core/src/kernels/gemv.cu`: `gemv_q8_rows_shared_m3_block<RowsPerBlock,
  Scale>` — the exact three-row spelling of `gemv_q8_shared_accum`'s body
  (`decode_q8_16` → `q8_shared_unit<__nv_bfloat16>`'s four-group order →
  `fmaf(partial, block_scale, acc)` ascending units → `reduce_row_group` over
  the same eight lanes; same gated L2 prefetch at `gridDim.y * 8 <= 36 * 24`)
  for the `k = 2` verify depth. Two pairs of entries:
  * 256-thread, 32-row block, `__launch_bounds__(gemv_block_threads, 4)`:
    **62 regs, 0 spills** (f16 and f32 scales) — used for `shape.n ≤ 4096`
    (`out_proj` n=2,560 and small test shapes).
  * 128-thread, 16-row block, `__launch_bounds__(128, 11)`:
    **40 regs, 0 spills** for `_f16` (production; the f32-scale sibling has an
    8 B stack / 4 B spill, unused on this checkpoint and pinned by the
    bit-identity test) — used for `shape.n > 4096` (`qkv` n=10,240, `z`
    n=6,144).
* `core/src/kernels/gemv.zig`: four `Kernels` fields + loads;
  `shared_m3_wide_min_n = 4096`; `launchGemvQ8RowsShared` dispatches rows==3
  to the wide (n>4096) or small entry with grid `(1, gridRows(n, 16|32), 1)`;
  rows 2/4/5/6/9 keep the generic shared entry. The existing bit-identity
  test now exercises both entries: 200×128 rows=3 → 0 of 600 words differ
  (m3 path), and a new **4104×160 rows=3** (4096+8, partial last 16-row
  block) → 0 of 12,312 words differ; rows 2/4/5/6/9 at 1536×640 and 200×128
  rows=9 unchanged 0 diffs. ptxas: entries 62/40 regs, 0 spills (production
  f16).
* Bench (`bench_q8v`, 8 cold matrices, rows 3, 0 words differ from shipped):
  qkv 70.02→65.76 (m3_256) / 63.83 (m3_128_11); z 43.85→40.50 / 39.51;
  out 41.12→40.00 (m3_256) / 44.06 (m3_128, why the n threshold) — chosen
  per-shape above.

### 3.2 `gemv_q8_rows_f32x_shared_rows2` / `_f16` (`abb331d`)

* `core/src/kernels/gemv.cu`: `q8_rows_f32x_shared_r2_entry<Scale>` — two
  output rows a lane (`row0 = slot.row`, `row1 = slot.row + 32`, grid
  `gridRows(n, 64)`), one weight read, each 16-value f32 activation load
  shared by both rows; per row the accumulation is `gemv_q8_row_acc_f32x`'s
  own (`dot_q8_16_f32x`'s four-group order, `fmaf` with `q8_scale_value` in
  ascending unit order, `reduce_row_group` over the same eight lanes).
  **94 regs, 0 spills** (both scale widths).
* `core/src/kernels/gemv.zig`: `q8_rows_f32x_shared_rows2` fields + load;
  `launchGemvQ8RowsF32xSharedRows2` (grid `(1, gridRows(n,
  2×rows_per_block), 1)`, same 9-argument order as the shared forms); new
  test `the shared-band rows2 f32x gemv is bit-identical to the row-batched
  launch`: rows 2/3/5 at 2560×256 and rows 9 at 648×64 (`n > 640`, partial
  lock) all **0 words differ**.
* `core/src/model/exec.zig` (`launchQ8F32x`): for `tokens 2..9`,
  `decode_form`, `inject_record == null`, `shape.n > rows_split_max_n (640)`
  → shared rows-2; k/v n=512 keeps the split grid; one row (decode) and
  injected out_proj keep the row-batched form. Verify forward: 60 launches
  of `gemv_q8_rows_f32x_shared_rows2_f16` replace 60
  `gemv_q8_rows_f32x_f16`; family net 1.367→1.235 (−0.132).
* Bench (`bench_f32x`, 8 cold matrices, 0 words differ): o_proj 2560×6144
  73.92→62.95; shared down 2560×640 9.00→7.87; rows 2 51.63→48.12 /
  6.33→5.93; rows 5 119.41→99.37 / 13.10→11.93.

### 3.3 `ew_hyper_up_bf16_rows3_streams4` (`abb331d`)

* `core/src/kernels/elementwise.cu`: the exact rows-3, streams-4 single-tile
  entry calling the existing `ew_hyper_up_column_rows<4, 3>` body (same
  `ew_chain_dot_bf16`-free per-column sums, `ew_warp_sum`, ascending-stream
  `sigmoid * normed` combine, optional `mixed_bf16` store), bound
  `__launch_bounds__(ew_hyper_up_threads, 9)` → **56 regs, 0 spills**
  (dispatcher `ew_hyper_up_bf16_rows_streams4` is 64 regs, 12/16 B spills,
  8 blocks/SM; a 9-block budget puts the 640-block grid at 1.98 waves against
  2.22). One `int streams` param kept so the launcher's 9-arg parameter array
  is reused; `assert(streams == 4); assert(rows == 3);`.
* `core/src/kernels/elementwise.zig`: name/entry/kernels load; in
  `launchHyperMixDecodeRows` `shape.streams == hyper_up_streams &&
  shape.tokens == 3` selects the new entry, else the dispatcher. The existing
  elementwise shard test (rows 1/2/3/5/9) prints `hyper mix rows=3:
  bit-identical to 3 one-token splits`, All 30 tests passed.
* Bench (`bench_up`, 16 cold matrices, 0 words differ): 22.57→21.59 µs
  (single-tile at minBlocks 9); notes: a lean body variant was 20.94 µs but
  carried 56 B stack / 52/64 B spills — rejected for engine risk; the 0-spill
  tile-9 entry was chosen and delivered −0.170 ms in situ (bigger than its
  bench −0.095; the 1-row kernel's net in-situ is 15.71 µs, so this closes
  part of the gap without spills).

## 4. Measurements

### 4.1 Family delta (clean verify recorded forward, 4-rank net ms)

| kernel | arm1 (item 1) | arm2 | Δ (arm1→arm2) | ctl → arm2 |
|---|---:|---:|---:|---:|
| `gemv_q8_rows_shared_f16` / `_m3*_f16` (108) | 5.243 | 5.240 | −0.003 | **−0.398** |
| `gemv_q8_rows_f32x_f16` → `_shared_rows2_f16` (60) | 1.367 | 1.235 | **−0.132** | −0.156 |
| `ew_hyper_up_bf16_rows_streams4` → `_rows3_streams4` (97) | 2.206 | 2.036 | **−0.170** | −0.157 |
| `ew_hyper_down_bf16_rows3` (97) | 1.821 | 1.824 | +0.003 | −0.012 |
| routed gate_up (48) | 4.514 | 4.539 | +0.025 | +0.030 |
| routed down (48) | 2.355 | 2.364 | +0.009 | +0.004 |
| `gdn_decode_reg_state_rows` (36) | 1.217 | 1.214 | −0.003 | −0.003 |
| total recorded (bracket 3.443 both) | 27.915 | 27.661 | **−0.254** | **−0.714** |
| total net | 24.472 | 24.218 | −0.254 | **−0.714** |

Mechanism total = −0.395 (item 1, ctl→arm1 same session) + −0.302
(items 2+3, arm1→arm2 same session) = −0.697; co-resident noise ±0.05 gives
the −0.714 cross-session whole-forward delta. Launches identical (1,208) on
every run; experts sum 1,074; `moe_route_resolve` net 0.038–0.043 ms (W18-
FIXED2 fixed it in trunk).

### 4.2 Paired `mtp_verify` walls (ms, medians of 4 ranks)

Final (ctl `f12be7f5…` vs arm `be953f99…`), session 3b, load 0.69–1.61:

| k | order | ctl | arm | arm − ctl | per-rank Δ |
|---:|---|---:|---:|---:|---|
| 2 | C→A | 26.710 | 26.028 | **−0.682** | −0.698 / −0.651 / −0.734 / −0.676 |
| 2 | A→C | 26.848 | 26.131 | **−0.717** | −0.700 / −0.730 / −0.754 / −0.738 |
| 2 | C→A | 26.917 | 26.119 | **−0.798** | −0.823 / −0.760 / −0.854 / −0.773 |
| **2** | **mean / median** | | | **−0.732 / −0.717** | |
| 1 | C→A | 22.433 | 22.448 | +0.016 | +0.011 / +0.002 / +0.030 / +0.025 |
| 4 | C→A | 35.187 | 34.980 | −0.206 | −0.160 / −0.191 / −0.268 / −0.221 |

Item 1 only (ctl vs arm1 `96d02198…`), session 2b1: k=2 C→A −0.155
(ctl 26.782 / arm 26.627), A→C −0.570 (ctl 26.973 / arm 26.403) mean
**−0.363**; k=1 +0.058; k=4 −0.135. Session 2a/3a diagnostic rank-0 verify
line: ctl 26.958 → arm1 26.590 → arm2 26.297 (matches the wall deltas).

### 4.3 Decode burst (paired, `perfbench` decode layer-split ctx 4096, 64
steps, 6 samples + warm-up, 1-row path untouched)

| pair | ctl median ms/64 | arm median ms/64 | Δ ms/64 | Δ ms/token |
|---|---:|---:|---:|---:|
| 1 (C→A) | 1194.722 (p10 1193.40 / p90 1201.16) | 1193.575 (1192.54 / 1195.43) | −1.147 | −0.0179 |
| 2 (C→A) | 1194.583 (1193.71 / 1197.70) | 1193.632 (1193.42 / 1194.05) | −0.951 | −0.0149 |
| median | | | **−1.049** | **−0.0164** (+0.09 % t/s; noise) |

53.57 → 53.62 t/s (the 1-row kernels are untouched by construction; session
1-row ctl reproduces W18-BASEROOM's 18.6677 ms/token within 0.001). All six
decode logs carry one 65-id chain.

### 4.4 Gates

| gate | result |
|---|---|
| `real_determinism` 16,384 ×2 (arm2) | **PASS** — both forwards `ROW-DIGEST dc85c99fe0092e4d` (59.856 s / 45.590 s), **0 of 248,320 logits differ**, max \|d\| 0.0 |
| `mtp_verify` k=3 guard bands on (arm2) | **PASS** exit 0, 102.57 s — 25 control positions, 13 rounds checked, ids `[279,2614,10895,11,321,3019,25522,1518,4237]` on all four ranks; verify 4 rows 29.775 ms |
| 64-step decode ids | **PASS** — one 65-id chain across all 6 decode-burst logs (and the 17 historical prefixes) |
| paired decode burst | **PASS** — −1.049 ms/64 median (−0.0164 ms/token; unchanged/noise) |
| kernel shard `test_gemv_shard` (device 2, arm2) | **PASS** 46 passed, 4 skipped, **9 failed = the recorded pre-existing int8/q8 digest failures** (baseline 45 passed/4/9; the +1 is the new test); every shared-band test 0 words differ: `q8 rows shared bf16` rows 2/4/5/6/9 at 1536×640, rows 3 at 200×128 (m3 small), rows 3 at **4104×160** (m3_16 wide), rows 9 at 200×128; **new shared-band rows2 f32x rows 2/3/5 at 2560×256 and rows 9 at 648×64: 0 of 5120/7680/12800/5832 words differ** |
| kernel shard `test_elementwise_shard` (device 1, arm2) | **PASS** — All 30 tests passed; `hyper mix rows=3: bit-identical to 3 one-token splits` |
| kernel shard `test_gdn_shard` (device 3, arm1 — gdn untouched) | **PASS** — All 17 tests passed; rows 2/3/5/9 0 of output bits and 0 of 786,432 state bits differ |
| kernel shard `test_moe_shard` (device 0, arm1 — moe untouched) | **PASS** — 35 passed, 1 skipped, 0 failed; rows 2/3/5/9 union table OK |
| `cd core && zig build test-cpu` | **PASS** exit 0 |
| `cargo test --release -p inferno-host --lib` | **PASS** — 215 passed, 0 failed, 1 ignored (must run without stray `INFERNO_*` env; an `INFERNO_GPU_WAIT` export makes 7 config tests refuse by design) |
| ptxas arm2 | new entries 62/40/94/56 regs, 0 spills (production f16 variants); generic forms untouched |
| `mtp_verify` walls ctl vs arm | §4.2 (k=1/2/4) |
| family ctl vs arm | §4.1 (device −0.714 ms) |

No arithmetic changed (same byte words, pinned by tests) → no KLD arm owed
(rule 20). `zig fmt --check` on edited Zig files passes.

## 5. Projection to served (W17-SERVED4 measured + W18-BASEROOM baseline)

Δverify measured on the final trunk diff: **k=2 −0.732** (mean of 3 pairs,
median −0.717, range −0.682…−0.798), **k=1 +0.016** (1 pair), **k=4 −0.206**
(1 pair). ΔR for each arm's recorded depth mix (B adaptive/auto 6 k1 + 42 k2;
A adaptive 30+30; structured auto 18 k1 + 30 k2 + 24 k4):

| prompt/arm | baseline R ms (t/s) | ΔR | R′ | projected t/s |
|---|---:|---:|---:|---:|
| B adaptive | 28.532 (100.76) | −0.639 | 27.893 | **103.07** |
| B auto | 28.572 (100.62) | −0.639 | 27.933 | **102.92** |
| A adaptive | 26.649 (86.31) | −0.358 | 26.291 | **87.48** |
| structured auto | 34.100 (75.75) | −0.370 | 33.730 | **76.58** |
| fixed k=2 B | 29.101 (98.79) | −0.732 | 28.369 | **101.34** |
| off | 18.664 (53.58) | 0 | 18.664 | 53.58 |

Sensitivity: weakest k=2 pair −0.682 → B adaptive **102.91** (B auto 102.76);
median −0.717 → **103.02**; strongest −0.798 → **103.28**. At k=1 +0.016
contribution is +0.002 ms on B; dropping it entirely leaves 103.09.
**Projected B adaptive 103.07 t/s clears the basalt served band 101.8–102.7
by 0.3–0.4 t/s (worst measured pair still 102.9).** Device-plane check from
the ctl→arm2 recorded forward (−0.714 ms): B = 2.875/(28.532−0.875×0.714) =
**103.01 t/s**, agreeing with the wall plane.

## 6. Limits / risks

1. **Projection, not served.** The baseline R 28.532 / 100.76 is W17-SERVED4's
   measured served table plus W18-BASEROOM's projected delta; the new delta is
   paired `mtp_verify` k=2 STEPS=96 walls (3 pairs) and paired
   `mtp_measure`/`mtp_verify` recorded forward device. The next measurement is
   one served window on the merged trunk (rule 14). Margin over the 102.7 top
   is ~0.3–0.4 t/s; over 101.8 ~1.1–1.3 t/s.
2. **k=1 is one pair (+0.016 ms).** Item 2's rows-2 bench gain (−0.061 ms
   predicted) did not show in the engine wall; k=1 is unchanged within noise.
   B's k=1 share is 6/48 so this affects the projection by <0.03 t/s.
3. **k=4 is one pair (−0.206 ms, all four ranks −0.16…−0.27).** It prices
   item 2 at rows 5; it does not affect B adaptive/auto (no k=4 rounds) or A.
4. **Head-band parallel over-count in the 4-rank table.** `gemv_q8_rows_
   shared_f32_f16` runs four disjoint bands in parallel; the recorded forward
   sum of 28.375 includes 4 × 0.377 where the wall contains one. The wall-vs-
   device agreement (k=2 wall −0.732 vs recorded sum delta −0.714) is on
   deltas, where the unchanged head cancels; absolute serial device is
   23.80 ms, not 24.93.
5. **Attention bytes are short-context.** The recorded forward is STEPS=96
   (~100-token context); `attn_prefill_row` bytes/floors do not transfer to
   the 4,096-context served prompt. None of the three changed items touches
   attention, indexer or PLE.
6. **f32-scale sibling of `gemv_q8_rows_shared_m3_16` has 8 B stack / 4 B
   spills** (f16 production entry is 0 spills). This checkpoint runs the f16
   scales layout by default; the f32 path is bit-identical and tested at
   rows 3 but not the shipped served configuration.
7. **Pre-existing gemv shard failures** remain 9 (recorded int8/q8 digest
   list, same as trunk baseline); no new failure. `test_gdn_shard` /
   `test_moe_shard` ran on arm1 binaries (their kernels/sources untouched by
   arm2's gemv/elementwise/exec edits; only cubin table embedding differs).
8. **Decode burst arm runs ~0.016 ms/token faster** (noise; all 1-row
   kernels untouched, same launch counts and one 65-id chain); the off arm's
   served projection is held at the W18 baseline 53.58 t/s.
9. **Benches are standalone 8/16 cold-matrix screens** on one card; the
   in-situ family tables and paired walls are the quoted numbers. The lean
   hyper-up body (20.94 µs, 56 B stack spills) was rejected in favour of the
   0-spill tile-9 entry (21.59 µs bench, −0.170 ms in situ).

## 7. Provenance

| item | value |
|---|---|
| tree | `lane/w18-verifyroom`; trunk `68010cd`; code commits `64ea7ca`, `04adc17`, `abb331d` (pushed to `origin/lane/w18-verifyroom`); note + evidence + `REFUTED.md` separate commit |
| ctl binaries | built at clean trunk `68010cd` before arm edits: `perfbench 1d51ff9ace0c1313…`, `mtp_verify f12be7f544334be0…`, `mtp_measure b3c2aa11a2f11bf8…`, `real_determinism f523118e356fc920…` |
| arm1 binaries | `04adc17`: `perfbench f4cc8e021909c94d…`, `mtp_verify 96d021985b98a94a…`, `mtp_measure f9b963e2ade70ed3…`, `real_determinism 61e997d7cd148782…` |
| arm2 binaries | `abb331d`: `perfbench 8722b02f1850b784…`, `mtp_verify be953f999217f166…`, `mtp_measure ab20d53a17e22443…`, `real_determinism b2f5e356e27ceecc…` |
| shards | `test_gemv_shard f0bee2281af97c87…` (arm2), `test_elementwise_shard beb4b8d661ebb446…` (arm2), `test_gdn_shard b0cac1282f2acf37…` (arm1), `test_moe_shard 56a6e0ab264b5101…` (arm1) |
| tables | `logs/diag_ctl_k2.log` (s1), `logs/diag_ctl_s2.log` (s2a), `logs/diag_arm_s2.log` (arm1), `logs/diag_arm1_s3.log` (s3a), `logs/diag_arm2_s3.log` (arm2); parser `parse_all.py`, output `parse_out.txt`, `room_table_ctl.txt` |
| walls | final: `logs/wall_{ctl,arm}_f{1,2,3}_k2.log`, `wall_{ctl,arm}_f1_k{1,4}.log`; item1: `logs/wall_{ctl,arm}_{a,b}_k2.log`, `_k{1,4}.log` |
| gates | `logs/det_arm2.log`, `logs/verify_arm_k3_identity2.log`, `logs/decode_{ctl,arm}_f{1,2}.log`, `logs/test_gemv_shard3.log`, `logs/test_elementwise_shard3.log`, `logs/test_gdn_shard.log`, `logs/test_moe_shard.log`, `logs/test_cpu2.log`, `logs/host_lib2.log` |
| benches | `bench_up.cu` → `bench_up.log`; `bench_f32x.cu` → `bench_f32x.log`; `bench_q8v.cu` → `bench_q8v.log`; ptxas `ptxas_new.txt` |
| resources | `df` ~113 GB free at start; `MemTotal 64 GB`; sessions load 0.7–1.6, buff/cache 52–57 GB; slot caches cleared after commit |
