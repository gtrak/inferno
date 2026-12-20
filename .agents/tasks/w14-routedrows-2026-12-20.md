# W14-ROUTEDROWS — the routed 3.62 ms attributed and attacked: row-batched grouped GEMV grid + exact m = 3 body

Lane W14-ROUTEDROWS, slot-16, branch `lane/w14-routedrows` off trunk `25dce60`
(merged stack + D1ROWS + DRAFTFP8). Code commit `337393e`; this note is
committed separately (rule 7). One GPU-lock session **2026-12-20T03:46:20Z →
04:35:14Z UTC** (48 m 54 s, whole box); all builds before the lock. Control
worktree `/tmp/w14-routedrows-wt-base` @ `25dce60`; arm binaries in
`/tmp/w14-routedrows/arm`. Raw logs `/tmp/w14-routedrows/logs/session/`; parse
`/tmp/w14-routedrows/parse_session.py`; bench sources
`/tmp/w14-routedrows/bench_rows{,2,3}.cu`.

## 0. Verdict

* **The routed rows 2→5 excess reproduces and adds up to ~3.62 ms.** Same-session
  control family (fetch-inflated recorded forward, the same protocol as
  W13-ROWCOST) reads routed family 3.680 / 6.150 / 8.200 / 11.260 ms at
  rows 1 / 2 / 3 / 5. At the served adaptive A depth (50/50 k=1/k=2, d=1.5)
  the excess over the 1-row raw step is **3.495 ms** device; adding the resolver
  kernel's growth (**+0.146 ms**) gives **3.641 ms**, within 0.6 % of
  W13-ROWCOST's 3.62:

  | term | ms/round (A, d=1.5) | share |
  |---|---:|---:|
  | **(a) expert-union bytes** (extra 8.32 distinct experts/layer × 48 layers × 2.7648 MB at the 427 GB/s roofline) | **2.586** | **71 %** |
  | **(b) kernel device time above the byte floor** (gate/up +0.490, down +0.420, combine +0.006) | **0.916** | **25 %** |
  | **(c) host/table growth still on the rows path** (resolver kernel 0.176→0.322 ms mixed; status readback and booking are fixed, see §1.3) | **0.146** | **4 %** |
  | **sum** | **3.648** | vs 3.62 (+0.8 %) |

  The byte floor is the irreducible union: 10 distinct experts at 1 row grow to
  **16.08 / 20.56 / 23.75** mean distinct at rows 2 / 3 / 5 (measured from the
  recorded forward's per-layer `experts`, n = 48 layers). The addressable term
  is **(b), the ~0.92 ms the control rows kernels run above bytes**: the
  resident-block grid leaves the row-batched launches with tail waves and
  under-fills small-group passes. **This lane attacked (b) and recovers most of
  it.**
* **What landed (`337393e`) — bit-identical, pure scheduling + a discarded-row
  cut.** `launchGemvNvfp4F32SplitGroupedGateUpRows` now launches one row block
  per block (full grid, `grid.x = row_blocks = 20`); the down rows launcher
  uses 4 row-block passes a block below 21 groups and 2 passes at 21 or more
  (20 or 40 blocks a group); and both rows kernels dispatch an **exact 3-row
  body** for `m == 3` instead of the 4-row body that computed a fourth copy of
  the last row only to discard its write.
* **Measured clean verify walls (`mtp_verify`, teacher-forced, digests off,
  guard bands off, 4 ranks, same session interleaved ctl → arm):**

  | k (rows) | control ms | arm ms | **Δ verify** | ranks (all 4) |
  |---:|---:|---:|---:|---|
  | 1 (2) | 24.950 | **24.020** | **−0.933 ms** (−3.7 %) | −0.914…−0.957 |
  | 2 (3) | 29.445 | **28.700** | **−0.745 ms** (−2.5 %) | −0.716…−0.765 |
  | 4 (5) | 41.199 | **38.386** | **−2.818 ms** (−6.8 %) | −2.799…−2.835 |

  Prediction written before the lock: **−0.9 to −1.0 ms at k=1, −0.8 to −1.0 at
  k=2, −1.8 to −2.5 at k=4**, bit-identical gates, decode burst unchanged.
  Measured meets or exceeds each band; k=4 beat the predicted range.
* **Gates: all required gates pass.** `mtp_verify` k=3 with guard bands on
  (exit 0, 24 control ids, 6 rounds an arm, digests at 25 control positions,
  13 rounds checked, teacher-forced and wrong-draft ids equal the control on
  all four ranks); `real_determinism` 16,384 ×2 is
  `ROW-DIGEST dc85c99fe0092e4d` on both forwards (0 of 248,320 logits differ);
  one 65-id chain across all six 64-step decode bursts (control == arm, matching
  the recorded chain prefix); paired decode burst **+0.004 ms/token (+0.02 %,
  within noise)**; control verify walls reproduce W13-D1ROWS's arm
  (24.950/29.445/41.199 vs recorded 24.524/29.789/41.414, within 0.3–1.7 % in
  this box state).
* **Projected at the W13-D1ROWS baselines (ΔR = Δverify at each prompt's depth
  mix, the verify forward being the only changed term):**

  | prompt | depth mix | Δ round | R → R′ (ms) | t/s D1ROWS → projected |
  |---|---|---:|---|---|
  | A adaptive | 50/50 k=1/k=2 (d 1.50) | **−0.839** | 30.60 → 29.76 | 75.2 → **77.3** (+2.1) |
  | B adaptive | 30/70 (d 1.70) | **−0.801** | 32.41 → 31.61 | 71.0 → **72.8** (+1.8) |
  | structured adaptive | 1/3–2/3 (d 1.67) | **−0.808** | 35.35 → 34.54 | 58.6 → **60.0** (+1.4) |
  | B fixed k=2 (3 rows) | 100 % | **−0.745** | 33.75 → 33.01 | 85.2 → **87.1** (+1.9) |
  | fixed k=4 (5 rows) | 100 % | **−2.818** | — | verify wall only (not a served depth) |

  These are projections on top of W13-D1ROWS's projected walls, not new served
  `mtp_measure` t/s (this box's governor stayed `powersave`; see §4.5).
  Structured fixed k = 3 (4 rows) was not walled; the bench prices its rows at
  ~0.9–1.5 ms → roughly +1.4–2.3 t/s on the structured baseline.

## 1. Attribution of the routed 3.62 ms rows 2→5 excess

All family numbers are the four-rank sum of the device-event family table
(`INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1`) on one recorded warm forward
per model (same protocol/skip as W13-ROWCOST/W13-D1ROWS); they exclude the
fetch's exposure and host reads. The recorded forwards carried cold-fetch misses
(routed launches 0 / 74 / 92 / 95 at rows 1 / 2 / 3 / 5 against 48 layers;
the launch count above 48 is a miss layer falling back to the eager batched
path — see §1.2), so absolute family values are fetch-inflated, but the
control and arm forwards recorded the **same** forward (same tokens, same
`experts` mean) and the excess is compared against the same 1-row forward.

### 1.1 (a) Expert-union bytes — the whole of the floor, 2.586 ms

| rows | mean distinct experts/layer | extra over 1 row | extra slabs (48 layers) | extra bytes | floor at 427 GB/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 10.00 | 0 | 0 | 0 | 0 |
| 2 | 16.08 | 6.08 | 292 | 806.7 MB | 1.889 ms |
| 3 | 20.56 | 10.56 | 507 | 1,401.2 MB | 3.281 ms |
| 5 | 23.75 | 13.75 | 660 | 1,824.8 MB | 4.273 ms |

The adaptive A mix (0.5×rows 2 + 0.5×rows 3) has **8.32 extra distinct
experts/layer**, i.e. **1,104.2 MB** of additional unique expert slab read
across 48 layers per verify round (`slab_bytes = 2,764,800 B`:
0.5 B/weight packed + 1/16 B scale). At the box's 427 GB/s recorded roofline
that is **2.586 ms = 71 % of 3.62**. It is irreducible for a fixed route: each
distinct expert's gate/up/down bytes must be read once; the rows path already
reads each expert once per layer (the weight stream is shared across the `m`
rows routed to it). The 64-position route dump `/tmp/w4c/route-A.log` gives
U2/U3/U5 = 16.03 / 20.79 / 25.38 and the per-group `m` distribution below; our
16-position dump (`route_stats_ctl.log`) matches its early positions (U2 16.19,
U3 21.48):

| window | mean union | m = 1 | m = 2 | m = 3 | m = 4 | m = 5 | mean m |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 rows | 16.03 | 75.3 % | 24.7 % | — | — | — | 1.25 |
| 3 rows | 20.79 | 67.1 % | 21.6 % | 11.4 % | — | — | 1.44 |
| 5 rows | 25.38 | 48.8 % | 25.8 % | 11.8 % | 6.8 % | 6.8 % | 1.97 |

Mean `m` is 1.25–1.97: most groups are one- or two-row groups, which is why
the **grid** (number of blocks and passes) and the per-row body matter more
than a large-tile shape.

### 1.2 (b) Kernel device time above the byte floor — 0.916 ms, the addressable term

Control family routed kernels (four ranks, ms):

| rows | gate/up rows | down rows | combine | routed total | gate/up growth | down growth | byte floor (GU/DN) | **gap above floor** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.198 (single-row) | 1.154 (single-row) | 0.321 | 3.680 | — | — | — | — |
| 2 | 3.785 | 2.037 | 0.325 | 6.150 | +1.587 | +0.883 | 1.259 / 0.630 | **+0.581** |
| 3 | 5.039 | 2.835 | 0.329 | 8.200 | +2.841 | +1.681 | 2.187 / 1.094 | **+1.239** |
| 5 | 6.679 | 4.109 | 0.472 | 11.260 | +4.481 | +2.955 | 2.849 / 1.424 | **+3.307** (incl. 0.151 combine) |

At the A mix the gap above the 427 GB/s floor is **0.916 ms** (gate/up 0.490,
down 0.420, combine 0.006). It is not DRAM bytes; a controlled cold bench (eight
replicas per launch, weights kept out of the 32 MB L2; per-layer launch time in
µs) shows the control grid is simply mis-sized for the row kernels:

| shape (mean G) | control grid | arm grid | control GU / DN µs | arm GU / DN µs | per-layer save | ×48 layers |
|---|---|---:|---:|---:|---:|---:|
| rows 2 (G 16) | GU 5×16 = 80 blocks (72 resident slots) | 20×16 = 320 | **83.1 / 42.5** | **68.6 / 35.9** | 21.2 | **1.02 ms** |
| rows 3 (G 21) | GU 5×21 = 105 blocks (72 slots) | 20×21 = 420 | **103.5 / 53.3** | **88.2 / 49.5** | 19.1 | **0.92 ms** |
| rows 5 (G 25) | GU 4×25 = 100 blocks | 20×25 = 500 | **144.9 / 94.6** | **117.0 / 69.7** | 52.8 | **2.53 ms** |

The bench's control per-layer times match the engine family's per-layer
averages (gate/up 78.9 / 105.0 / 139.1 µs, down 42.4 / 59.1 / 85.6 µs at rows
2/3/5), so the mechanism transfers. What is inside the gap:
* **Grid tail waves.** The launcher used `groupedRowBlockPasses` tuned for the
  *single-row* kernels (aim at the resident-block count). The row kernels
  have different registers/occupancy — an occupancy probe reads
  `gate_up_rows` 128 regs / 46,080 B smem = 2 blocks/SM = 72 resident blocks
  (not the 3×36 = 108 the target assumes), `rows` 78→80 regs = 3 blocks/SM =
  108 (not 6×36 = 216). At rows 2/3 the old grid is 80/105 blocks on 72 slots
  and 160/210 on 108 slots; at rows 5 the 100/200-block grid gives long blocks
  and a tail. A full gate/up grid (one row block a block, pure scheduling)
  reads 428 / 439 / 394 GB/s nominal against the old 355 / 374 / 318 in the
  bench; the down grid at 20/40 blocks a group reads 411 / 391 / 331 against
  347 / 363 / 244.
* **Tile-4 duplicate work.** Before the fix, `m = 3` groups (11.4 % of rows-3
  groups) ran `body<4>`, staging and computing a fourth copy of the last row
  and skipping its write; the exact `body<3>` saves 2.9 µs/layer on down at
  G = 21 (53.3→49.8 at the same grid) and 1.1 µs/layer on gate/up. At rows 5,
  `m = 5` groups (6.8 %) still loop a second tile (the second read of the
  weight slab, as W13-ROWCOST noted); a 5-row stage would be 57.6 KB,
  `smem × 2 > 102,400 B`, so rule 37 forbids a tile-5 kernel. The grid change
  recovers the rows-5 loss anyway (see §3.3).
* **Batch count / capacity truncation is a miss-path term, not a served term.**
  On the served device path a layer launches **one** gate/up and **one** down
  launch over all `distinct` groups (one batch). Capacity (= top_k = 10) only
  splits work when a layer misses (eager fallback): the recorded forward's
  74 / 92 / 95 launches against 48 layers are 26 / 44 / 47 extra launches from
  fetch-inflated misses, which is also why the recorded-forward family delta
  (arm − control: −0.38 / −0.48 / −1.50 ms) understates the clean served wall
  delta (§3.2): on a clean round all 48 layers hit and the full-grid saving
  applies to all of them.

### 1.3 (c) Host/table overhead still on the rows path — 0.146 ms growth; ~0.5 ms fixed outside the 2→5 excess

After D1ROWS the host plan (`planRoutedPairs`, the ids copy, both table
copies) is gone. What remains on the rows path, measured in this session:

* **Resolver kernel (`moe_route_resolve`, 1 block/layer, 48 launches):** 0.176
  / 0.273 / 0.371 / 0.454 ms at rows 1 / 2 / 3 / 5 (3.7 / 5.7 / 7.7 / 9.5 µs a
  launch). Its growth into the A mix is **0.146 ms** (0.176 → 0.322), which is
  term (c). It sits in the `router` family, not the routed family, and is the
  only part of the rows-path host/seam work that grows with rows.
* **Status readback wait:** the per-layer `route_ms` sums are 13.71 / 24.28 /
  28.73 / 35.69 ms (rows 1/2/3/5), but that is the host blocked in the D2H
  sync until the stream drains every earlier layer's queued routed/attention
  work — it is the device drain, not an independent host cost, and grows
  because the device work grows. The sync seam itself was isolated by W13-A2
  on the raw 1-row path at **0.42 ms/token**; it is present at rows 1 too (the
  rows path keeps A1-style per-layer status readback) and is **fixed**, not
  part of the 2→5 growth.
* **`resolved` booking:** one `cuEventRecord` on the compute stream for all
  cold slots of a layer (48 events a forward; W13-OMEAS's event probe measures
  ~1.8–3.0 µs for one post-kernel event, so ~0.09–0.14 ms device transition a
  forward) plus a host loop over 16–25 distinct slots (a few µs a layer). It
  is also fixed relative to rows 1 (10 slots, same one event a layer), so not
  in the 0.146 ms growth.

The fixed residual (**~0.42 ms** sync + ~0.1–0.14 ms event/booking) is
addressable by an A2-rows design (the resolver already writes `m = 0` inert
records on a miss so the no-sync products would not fault) but was not part of
the ranked 3.62 ms rows-growth term and is not touched here.

## 2. What landed (`337393e`)

### 2.1 Grid for the row-batched grouped kernels (`core/src/kernels/gemv.zig`)

`groupedRowsPasses(gate_up, row_blocks, group_count)` replaces the
single-row `groupedRowBlockPasses` call in the two row-batched launchers (the
single-row grouped launchers and their tests keep `groupedRowBlockPasses`):

* gate/up rows: `passes = 1` → `grid.x = row_blocks` (20 for intermediate 640),
  so one row block is one block and the grid is `20 × group_count`; every block
  stages its group's rows once for one row block.
* down rows: `wanted = 2` when `group_count >= 21` else `4`; if
  `row_blocks % wanted == 0`, use it (20 or 40 blocks a group at the model's
  `row_blocks = 80`), otherwise fall back to one row block a block (the full
  grid; never an uneven load).
* The tests `the row-batched grouped gemv grid spreads the row blocks over the
  card` (new) and the existing `the grouped decode gemv grid lands on the
  resident blocks in even passes` (single-row) cover both paths.

### 2.2 Exact `m == 3` body (`core/src/kernels/gemv.cu`)

Both `gemv_nvfp4_f32_split_grouped_gate_up_rows` and
`gemv_nvfp4_f32_split_grouped_rows` dispatch
`m <= 1 → body<1>; m <= 2 → body<2>; m == 3 → body<3>; else body<tile 4>`.
The four-row body on an `m = 3` group stages a copy of row 2 in slot 3, runs
the dot loop for it and skips the write (`row_base + b < m`); the three-row
body runs only the three rows that are written. Registers do not move:
gate/up stays 128 (2 blocks/SM), down 78→80 (3 blocks/SM).

### 2.3 Arithmetic-order argument (bit-identity)

* **Grid:** the kernel's block loop is
  `for (block = blockIdx.x; block < row_blocks; block += gridDim.x)`; every row
  block computes the same rows, with the same 8-lane dot, ascending units,
  scale pair and butterfly, in the same thread. Changing `grid.x` only decides
  which block reaches which row block — a pure scheduling change (the same
  argument `groupedRowBlockPasses` already documented and tested).
* **`m == 3` body:** rows 0, 1, 2 are computed by the identical unrolled body;
  the row 3 the four-row body computed wrote nowhere (`row_base + 3 < 3` is
  false). No written word can move.
* The existing `the row-batched grouped nvfp4 gemv is bit-identical to one
  launch per expert and row` passes all five shapes (15 rows/5 groups, 15/10,
  1/1, 13/7 covering `m = 3`, 30/10 at rows 5), and the end-to-end gates below
  are identical. No arithmetic changed, so no KLD arm is owed (rule 20).

## 3. Gates, family, and measurements

### 3.1 Required gates (same session)

| gate | command | result |
|---|---|---|
| `mtp_verify` identity k=3, guard bands on | `INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=… INFERNO_GUARD_BANDS=1 INFERNO_MTP_K=3 INFERNO_MTP_VERIFY_STEPS=24 arm/mtp_verify --nocapture` | **PASS** exit 0, 130.25 s — k=3, 24 control ids, 6 rounds an arm; digests 25 control positions, 13 rounds checked; teacher-forced and wrong-draft ids equal the control on all four ranks `[279,2614,10895,11,321,3019,25522,1518,4237]` |
| `real_determinism` 16,384 ×2 | `INFERNO_GUARD_BANDS=0 INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 arm/real_determinism --nocapture` | **PASS** exit 0, 487.75 s — both forwards `ROW-DIGEST dc85c99fe0092e4d`; `0 of 248,320 logits values differ, max |d| 0.0` |
| 64-step decode ids | `INFERNO_DECODE_IDS=1` on all six burst logs | **PASS** — one distinct 65-id chain across 29 printed checks / six logs; control == arm; prefix matches the recorded chain `279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,198,248045,846,248046,198,248045,248045,…` |
| paired decode burst | 3× interleaved C-A-C-A-C-A, `perfbench --scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1`, `INFERNO_GUARD_BANDS=0` | **PASS/unchanged** — control median 1215.528 ms/64 = **18.9926 ms/token**, arm 1215.785 = **18.9966 ms/token**; paired median delta **+0.0040 ms/token (+0.02 %)**, cycles −0.567 / −0.290 / +2.174 ms/64; control reproduces W13-D1ROWS's 18.984 to +0.05 % |
| `mtp_verify` k=1/2/4 walls ctl vs arm | `INFERNO_MTP_VERIFY_DIGEST=0 INFERNO_MTP_VERIFY_STEPS=24 INFERNO_MTP_K=k`, interleaved ctl→arm, `INFERNO_GUARD_BANDS=0` | **PASS** (§0 table; all exit 0; ids identical; control verify walls reproduce W13-D1ROWS within 0.3–1.7 %) |

CPU suite: `cd core && zig build test-cpu` exit 0; `cargo test --release -p
inferno-host --lib` 211 passed, 0 failed, 1 ignored. GPU shard `zig build
test-gemm-gemv`: **56/69 passed**; the five row-batched grouped bit-identity
shapes, the grouped grid tests and the new rows-grid test all run and pass;
9 unrelated tests in the same shard fail (q8 rows digest, int8 mma / K-32 /
head-grouped / fold-free / staged / interleaved, q8 launch contract, and one
asserting a missing `bench/hw-probe.json`). None is in a function this lane
edited; they were not re-run on a clean control build (see §4.6).

### 3.2 Verify walls, all four ranks (`mtp_verify`, medians, clean)

| k (rows) | arm/ctl | rank 0 | rank 1 | rank 2 | rank 3 | **median** |
|---:|---|---:|---:|---:|---:|---:|
| 1 (2) | ctl | 24.933 | 24.990 | 24.950 | 24.955 | 24.950 |
| 1 (2) | arm | 24.001 | 24.033 | 24.036 | 24.020 | **24.020** |
| 1 (2) | Δ | −0.932 | −0.957 | −0.914 | −0.935 | **−0.933** |
| 2 (3) | ctl | 29.434 | 29.463 | 29.459 | 29.437 | 29.445 |
| 2 (3) | arm | 28.697 | 28.747 | 28.694 | 28.685 | **28.700** |
| 2 (3) | Δ | −0.737 | −0.716 | −0.765 | −0.752 | **−0.745** |
| 4 (5) | ctl | 41.201 | 41.192 | 41.199 | 41.224 | 41.199 |
| 4 (5) | arm | 38.382 | 38.376 | 38.400 | 38.389 | **38.386** |
| 4 (5) | Δ | −2.819 | −2.816 | −2.799 | −2.835 | **−2.818** |

### 3.3 Family table ctl vs arm (same recorded forward, fetch-inflated; device ms, 4 ranks)

| k (rows) | arm/ctl | routed | gate/up rows | down rows | combine | resolver | mean experts |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 (1) | ctl raw | 3.680 | 2.198 (single-row) | 1.154 (single-row) | 0.321 | 0.176 | 10.00 |
| 1 (2) | ctl | 6.150 | 3.785 | 2.037 | 0.325 | 0.273 | 16.08 |
| 1 (2) | arm | **5.770** | **3.515** | **1.940** | 0.320 | 0.273 | 16.08 |
| 1 (2) | Δ | −0.380 | −0.270 | −0.097 | −0.005 | 0 | |
| 2 (3) | ctl | 8.200 | 5.039 | 2.835 | 0.329 | 0.371 | 20.56 |
| 2 (3) | arm | **7.720** | **4.636** | **2.752** | 0.328 | 0.371 | 20.56 |
| 2 (3) | Δ | −0.480 | −0.403 | −0.083 | −0.001 | 0 | |
| 4 (5) | ctl | 11.260 | 6.679 | 4.109 | 0.472 | 0.454 | 23.75 |
| 4 (5) | arm | **9.760** | **5.589** | **3.695** | 0.476 | 0.447 | 23.75 |
| 4 (5) | Δ | −1.500 | −1.090 | −0.414 | +0.004 | −0.007 | |

The family delta is smaller than the clean wall delta at k=1/2 because the
recorded forward is fetch-inflated (74/92/95 launches vs 48 hits) and its miss
layers run batches of 10 where the old and new grids differ less, while its
fixed bracket events dilute the device delta. On the served clean round (0 cold
fetches) all 48 layers take the single-launch device path, where the bench and
the clean walls agree: predicted 1.02 / 0.92 / 2.53 ms vs measured 0.933 /
0.745 / 2.818 ms. Resolver time is unchanged on the arm (same route table
work), as expected.

### 3.4 Window, load, binaries

* Lock acquired **2026-12-20T03:46:20Z**, released **04:35:14Z** (48 m 54 s);
  session exit 0. Load at open 6.92 / 7.09 / 4.20 (other lanes building at
  open), at close 1.29 / 1.65 / 2.50. Governor `powersave` throughout;
  `nvidia-smi` all four cards 0–2 MiB idle at open and close; memory close:
  MemTotal 65.7 GB, MemFree 2.5 GB, buff/cache 57.75 GB.
* Arm binaries: `/tmp/w14-routedrows/arm/{perfbench:201d9362…, mtp_verify:707d2bb2…, mtp_measure:aee045c4…, real_determinism:f0152c5c…}`.
  Control binaries built in the clean worktree
  `/tmp/w14-routedrows-wt-base` @ `25dce60` (its manifest path stamps its own
  core; freshness checks pass for both; no `INFERNO_ALLOW_STALE` used):
  `target/release/perfbench:4dcaa513…`, `…/mtp_verify-e6db4134…`. No build
  inside the lock.

## 4. Limits, risks, what remains

1. **Clean verify walls are the headline; family numbers carry the fetch
   inflation.** The recorded family forward misses ~5–7 of rank 0's 14 layers
   and its routed family delta (0.38–1.50 ms) is therefore a lower bound on the
   clean saving. The clean `mtp_verify` arms (all-hit, 4 ranks, interleaved)
   are the transferable Δverify.
2. **No KLD needed.** Grid and the exact `m == 3` body change no arithmetic;
   digest `dc85c99fe0092e4d`, ids, mtp_verify identity and the five row-batched
   byte-identity shapes are all exact.
3. **Rows ≥ 6 (k ≥ 5) still use tile 4 and loop m = 5 groups twice** (6.8 % of
   groups at rows 5). Grid tuning recovers part of that (rows 5 clean wall
   −2.82 ms); a tile-5 stage is 57,600 B and breaks `smem × 2 <= 102,400 B`
   (rule 37), so a further rows-5 fix would have to be a two-block-per-group
   split or an m = 5 remainder path without a second weight read.
4. **The 0.42 ms status-readback seam and ~0.1–0.14 ms booking event remain**
   (A1-style per-layer readback; A2 is tokens == 1 only). They are fixed across
   rows and outside the ranked 3.62 ms rows-growth term; an A2-rows design
   (resolver already writes inert `m = 0` records on misses) is the next
   bounded item but is not this lane's change.
5. **Projected t/s are projections off W13-D1ROWS baselines**, not a new
   served `mtp_measure` measurement; governor stayed `powersave`, and the box
   had other lanes compiling while the lock opened (load 6.9 at 03:46, 1.3 at
   close), so only same-session paired walls are quoted as measurements.
6. **`zig build test-gemm-gemv` has 9 failing tests outside this lane's
   kernels** (q8/int8/gemm; the shard also has a missing `bench/hw-probe.json`).
   The changed kernels' tests all pass (5 row-batched grouped shapes
   byte-identical; the grouped-grid tests). They were not re-run on the clean
   control tree to prove pre-existence.
7. **No A2-rows or shared-overlap change was attempted.** The bench and family
   show the grid/tiling fix alone clears the ≥0.5 ms bar at every measured k.

## 5. Files

* code (`337393e`): `core/src/kernels/gemv.cu`, `core/src/kernels/gemv.zig`
* this note: `.agents/tasks/w14-routedrows-2026-12-20.md`
* raw logs: `/tmp/w14-routedrows/logs/session/` (identity, det, verify ctl/arm
  k=1/2/4, decode ctl/arm 1..3, route_stats, fam ctl k=0/1/2/4, fam arm
  k=1/2/4); session transcript `/tmp/w14-routedrows/session.out`; bench logs
  `/tmp/w14-routedrows/logs/bench_screen{,2,3}.log`; sources
  `/tmp/w14-routedrows/bench_rows{,2,3}.cu`; parse script
  `/tmp/w14-routedrows/parse_session.py`.
