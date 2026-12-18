# W7-ROW — the marginal verify row: audited, cut 10.9 -> 2.4 ms of rank-0 device time, and repriced

Lane W7-ROW (slot-15), 2026-12-17/18, base `69bc7b1` (W6-MTP1: verify decode-form +
rollback gate green, 20.607 ms/token at k = 0). **No default is flipped**: every new
branch requires `decodeForm(tokens)` with `tokens > 1`, impossible when
`mtp_rows_max == 1`. `ROW-DIGEST 0fbd2d6b82aea526` x2 and the 64-step ids are unchanged
re-measured on the final tree (§5).

---

## 0. Verdict, in one paragraph

The 12.7 ms marginal verify row was **8.04 ms of routed-expert launches** (2,409
`gemv_nvfp4_f32_split_rows` launches in a two-row forward, `rank 0`; the grouped one-token
grid was gated to `tokens == 1`) plus **1.64 ms of per-head q_proj launches** (48 a
layer) plus **0.68 ms of the hyper split run once per row**. All three now run the
decode **form at rows**: one grouped row-batched NVFP4 launch a projection a layer, one
`qsplit` launch for the whole `q_proj` over every row, one three-phase hyper launch over
every row. Rank 0's device time for a two-row verify went **17.25 -> 9.2 ms** and the
marginal row **10.9 -> 2.4-2.8 ms** (the design projection was 2.4 ms), launches
**1,561 -> 468**, and the gate's verify wall **50.2 -> 28.9 ms** at two rows and
**76.9 -> 43.2 ms** at four. The wall's marginal row is **~8.0 ms, not 2.5 ms**, and §4 is
where the difference is: a layer split's single forward runs the four ranks' layers one
after another, so a verify's wall carries **the sum of the four ranks'** device deltas
(9-10 ms), and the design's 2.4 ms priced the 0.93 GB of extra expert slabs at
1.55 TB/s - the **aggregate** four-card rate - when one forward can only draw 427 GB/s.

---

## 1. The audit, in situ

`INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=N` records **one
forward per model** (the `N`-th) with an event pair per launch, per rank and per phase -
the instrument the earlier audit should have used: unlike `INFERNO_KERNEL_AUDIT` it is
per-model (no four-thread race on process globals) and its switch is
`INFERNO_LAYER_FAMILY`, not the master `INFERNO_KERNEL_AUDIT`. Recorded forwards (rank 0,
its fourteen layers: 11 GDN + 3 indexed):

* the 1-row step: `perfbench --scenario decode --dense-mode layer-split --context 4096`,
  `SKIP=25` (forward #26);
* the 2-row verify (k = 1) and the 4-row verify (k = 3): `mtp_verify`, `SKIP=10`
  (forward #11 = the first teacher-forced verify).

**One caveat about the wall in that table.** `INFERNO_LAYER_COST=1` also prints 14+ lines
per forward, and `wall_ms` in its footer includes that printing: a 2-row verify reads
49.4 ms there against the clean gate's 28.9. **Read the family device ms; never the
`wall_ms`.**

### Rank 0, device ms per family (`tokens=1 / 2 / 4`, launches in brackets)

| family | 1-row step | 2-row verify before | 2-row verify after | 4-row verify after | marginal row after |
|---|---:|---:|---:|---:|---:|
| inputs (head band) | 0.43 [7] | 0.83 | **0.82** [9] | 1.10 [13] | 0.28 |
| ple | 0.20 [7] | 0.33 | 0.31 [7] | 0.22 [7] | -0.05 |
| hyper_read | 1.23 [84] | 1.92 [168] | **1.52** [84] | 1.99 [84] | 0.24 |
| gdn | 2.19 [66] | 2.60 [121] | 2.61 [121] | 3.54 [143] | 0.47 |
| qsa_projections | 0.50 [18] | 2.14 [165] | **0.67** [24] | 1.07 [24] | 0.20 |
| indexer | 0.11 [18] | 0.25 [15] | 0.25 [15] | 0.27 [18] | 0.01 |
| qsa_attention | 0.05 [6] | 0.08 [12] | 0.08 [12] | 0.16 [24] | 0.04 |
| router | 0.20 [14] | 0.39 [42] | 0.39 [42] | 0.66 [70] | 0.14 |
| shared_expert | 0.39 [42] | 0.63 [70] | 0.61 [70] | 1.10 [126] | 0.25 |
| routed_experts | 1.07 [42] | 8.04 [938] | **1.87** [70] | 3.48 [104] | 0.81 |
| hyper_write | 0.00 [11] | 0.05 [14] | 0.05 [14] | 0.05 [14] | 0.00 |
| **total device** | **6.39 [304]** | **17.25 [1561]** | **9.18 [468]** | **13.67 [627]** | **2.5-2.8** |

"marginal row after" is `(4-row - 2-row)/2` per family (so it is the steady per-row cost at
the verify's shapes; `1 -> 2` rows reads 2.81 ms total). The chip's HBM roofline is
**427 GB/s** (the routed kernel's weight-stream control is 400-406 GB/s in `gemv.cu`'s own
comments), so the routed family's 1.87 ms at 2 rows for 17 experts x 14 layers x 2.76 MB =
657 MB is **350 GB/s, 82 % of the roofline** - there is no launch waste left in it.

### Where the 2,409 launches came from, and the other two terms

* **`routed_experts` 8.04 -> 1.87 ms.** `moeRoutedSlab` took `routedExpertSlabGrouped`
  (one launch for the layer's experts' fused gate/up + `silu*mul`, one for the down) only
  at `tokens == 1`; at rows 2..5 it took `routedExpertSlabRows` - `gemv_nvfp4_f32_split_rows`
  once per (expert, projection): 3 launches x 16.5 distinct experts (U(2) = 17 of 20) x 14
  layers = 693 launches on rank 0 and 2,409 on the whole model, 10.4 us each, at 80-block
  64-thread grids that fill 16 of 36 SMs. That is "per expert per projection", and it is
  also per row's weight read: 10,4 us for a 0.92 MB gate is 88 GB/s, against 363 GB/s for
  the grouped kernel.
* **`qsa_projections` 2.14 -> 0.67 ms.** `projectQHeads` has a one-launch grouped arm
  (`gemv_q8_qsplit_f32x`) only at `tokens == 1`; at rows > 1 it loops
  `for (0..heads) projectBlock` x2, so 48 launches of a 256x2560 block (8 row blocks
  x 2 rows = 16 blocks) a layer plus k, v, out.
* **`hyper_read` 1.92 -> 1.52 ms.** `launchHyperMixDecodeRows` ran the three-phase
  one-token split once per row: 28 mixes x 2 rows x 3 phases = 168 launches, each
  re-reading the two 6.55 MB mix matrices.

## 2. What was built

| commit | what |
|---|---|
| `11d21d0` | **routed grouped rows.** `GemvF32GroupPairRows` (56 B) and `GemvF32GroupRows` (40 B), `gemv_nvfp4_f32_split_grouped_gate_up_rows` and `gemv_nvfp4_f32_split_grouped_rows`: one launch a projection a **batch** (capacity <= top_k = 10 experts), `blockIdx.y` the group, the group's `m` routed rows sharing the weight stream a 2-row shared-memory activation tile at a time (2 x 11.5 KB keeps two blocks resident, rule 37's `smem x 2 <= 102,400 B`). `exec.routedExpertSlabGroupedRows` builds the records out of the layer's route-pair span (`moe_route`'s two halves, no new upload), `act` rows one per (expert, row) pair, wired only for `decodeForm(tokens)` with `tokens > 1`. The group table fits the `3 * top_k * 40` bytes `moe_gemv_groups` already has (`capacity * (56 + 40) <= capacity * 120`), so **no arena term moved**. |
| `8899bc0` | **qsplit rows + hyper rows.** `gemv_q8_qsplit_f32x_rows` (`blockIdx.y` the row, store at `batch * row_stride`, one launch a layer for the whole `q_proj`); `ew_hyper_norm_bf16_rows` (grid `(streams, rows)`), `ew_hyper_down_bf16_rows` and `ew_hyper_up_bf16_rows` (one weight stream per two/four-row register tile, `blockIdx.x` still the row/column) and `launchHyperMixDecodeRows` rewritten to three launches whatever the row count. `hc_scratch` is now `mtp_rows_max` rows of `hyperScratchBytes` (up to 5 x 46 KB, paid only when `INFERNO_MTP_K` is set). The one-row split is untouched (`shape.tokens == 1` takes `launchHyperMixDecode`). |
| `e4c99e1` | **head band tiled at 3+ rows.** The row-batched `gemv_q8_rows_f32` head reads this rank's 159 MB band once per row (0.43 / 0.82 / 1.62 ms at 1 / 2 / 4 rows); the token-tiled form reads it once and pays 16 slots of arithmetic whatever the row count (1.06 / 1.10 ms at 2 / 4 rows). **Break-even is three rows**, so `band > 2 and decodeForm(band)` takes the tiled launch, band 2 stays row-batched. |

### Bit-identity, per row

* `gemv.zig` `the row-batched grouped nvfp4 gemv is bit-identical to one launch per expert
  and row`: the two new kernels against `launchGemvNvfp4F32SplitRows` per expert and
  `launchGemvNvfp4F32SplitGroupedGateUp` per (expert, row), 5 cases (1..30 rows over 1..10
  groups, m up to 5, permuted gather **and** permuted scatter), word for word.
* `gemv.zig` `the interleaved-block int8 gemv is bit-identical to one launch per head and
  half` extended: `launchGemvQ8QSplitF32xRows` against `launchGemvQ8RowsF32x` per (row,
  head, half) at 24x256x2560 (2 and 5 rows) and 3x24x640 (3 rows).
* `elementwise.zig` `the row-batched hyper mix is bit-identical to the one-token split,
  row for row`: 2, 3 and 5 rows at the production shape, `mixed`, `injection`,
  `mixed_bf16` and the `normed`/`lowrank` scratch all compared after row 1 was found wrong
  by this test (the norm weight is per **stream**, not per row - the first draft indexed it
  by the row's flattened offset and read 10 KB past it).
* `host/tests/mtp_verify.rs`, **guard bands on (default), digests on**: k = 3, 16 control
  ids -> ids and state digests equal at every position on all four ranks, both arms
  (teacher-forced and one-wrong-draft), `rc = 0`. This is the check that says a verify's
  products are the unassisted steps' products through the new kernels.
* `real_determinism` at k = 0: `ROW-DIGEST 0fbd2d6b82aea526` x2, device top-1 279.
* `perfbench --scenario decode ... --steps 64` at k = 0, `INFERNO_DECODE_IDS=1`: the
  recorded chain `279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,198,248045,846,...`
  in every pass; whole forward 20.5 ms/token.
* `zig build test-gemm-gemv`, `zig build test-attn-ew`, `tools/lane-gate.sh` fast: green.

## 3. Δ_row after

`mtp_verify`, digests off, guard bands 0, 24 control steps, median over rounds, rank 0,
load 3.5-6.2 (other lanes were building: the control steps read 63-66 ms here against the
45-65 ms of the W6 cold-pool arms, so **the absolute walls are not the W6 box**; the
device times are the comparable numbers, and the decode step's own family read 6.39 ms
against 6.33 measured before this lane):

| k | rows | verify before | verify after | refill after (k rows) | `(k+1)` unassisted before |
|---|---|---:|---:|---:|---:|
| 1 | 2 | 50.2 | **28.89** | 20.82 (1) | 63.9 |
| 2 | 3 | 64.1 | **36.91** | 29.21 (2) | 64.7 |
| 3 | 4 | 76.9 | **43.16** | 37.13 (3) | 48.9 |
| 4 | 5 | 89.2 | **54.12** | 44.79 (4) | 45.8 |

* **Device marginal row, rank 0: 10.9 -> 2.5-2.8 ms** (design projection 2.4 ms).
* **Wall marginal row: 12.7 -> ~8.0 ms** (verify deltas 8.0 / 6.3 / 11.0; the refill
  sequence 1 -> 4 rows gives 8.4 / 7.9 / 7.7, i.e. ~8.0 ms with less noise).
* A wrong-draft round (verify + re-append): 0.49x / 0.59x / 0.53x / 0.53x of the
  `k + 1` unassisted steps of the same arm (was 0.61-0.75x).

## 4. Why the wall's marginal row is ~8 ms and not 2.5

**A layer split's single forward serialises the four ranks.** The residual hops make rank
1's layers wait for rank 0's, so one verify forward's wall is the **sum** of the four
ranks' device times (plus host pacing): at 1 row `6.39 + 5.31 + 4.54 + 5.42 = 21.7 ms`
against a 20.6 ms step wall; at 2 rows `9.19 + 7.7 + 6.7 + 7.7 = 31.3 ms` against 28.9 ms
measured; at 4 rows `13.67 + 11.51 + 10.15 + 11.69 = 47.0 ms` against 43.2 ms measured
(the wall is a little under the sum because the hop ring overlaps the last layers of one
stage with the first of the next). The four ranks' marginal-row device deltas are
**2.8 + 2.6 + 2.4 + 2.6 = 10.4 ms** at 1 -> 2 rows and **~7.5 ms/row** at 2 -> 4 rows.

**So the design projection's 2.4 ms was priced at the aggregate four-card bandwidth.**
Its own terms: `0.05 attention + 1.7 for 7 extra experts' gemvs + 0.6 for 0.93 GB extra
slab reads at the VRAM rate`. 0.93 GB in 0.6 ms is **1.55 TB/s**, which is 4 x 427 GB/s -
the four cards reading in parallel. One verify forward cannot: the ranks are sequential.
At one card's 427 GB/s the **0.93 GB of extra expert slabs is 2.2 ms on its own**, before
the 0.06 ms/extra-expert launch cost. Measured after the grouped rows fix: routed
3.2 ms whole-model (0.81/rank x 4) = **290 GB/s effective, 68 % of the roofline**.

The remaining ~4.5 ms of the wall's marginal row is the dense half re-reading its weights
once per row, served partly from L2 (`_rows` kernels put the row on `blockIdx.y`, so two
row blocks of the same weight row co-run): gdn ~1.6 ms whole-model, shared ~0.9, hyper
~0.9, qsa_proj ~0.7, router ~0.5, head ~0.3 (after the tiled threshold), indexer / attn /
ple ~0.15.

**Where the next 4 ms is, priced (not done here):**

1. **GDN decode-form small launches (~1.3-1.6 ms of the wall).** At 2 rows the gdn family
   issues 121 launches against 66 at one row: `gdn_decode_reg_state` 11 -> 22,
   `moe_convert_f32_rows` 0 -> 22, `gdn_conv` 0 -> 11, `model_gdn_prepare` 0 -> 11,
   `model_gdn_decay` 0 -> 11 (11 layers on rank 0). A rows form of the GDN decode step -
   the one `launchDecodeRows` shape extended to fold those five launches - is the fix.
2. **Shared expert per-row pair/rows launches (~0.8 ms).** 70 launches at 2 rows (28
   `gemv_q8_pair_f32x` + 28 `gemv_q8_rows_f32x`) against 42; a rows pair launch.
3. **Router per-row dense GEMV (~0.6 ms).** `moe_dense_f32_gemm_row_staged` 28 -> 56
   launches at 2 -> 4 rows; the 10-row `moe_router_row_topk` fused form already exists at
   one token.
4. **A head kernel that shares the band across rows without the tiled form's 16 slots**
   (~0.3 ms/row; the tiled head's 1.05 ms floor is compute, not bytes).

Past those, the floor for a marginal row is the 0.93 GB of extra expert slabs at one
card's 427 GB/s: **2.2 ms**.

## 5. Open risks

1. **The wall arms were taken under load 3.5-6.2** (other lanes building). The control
   steps (63-66 ms) agree across the four arms, and the decode step's family device time
   (6.39 ms) reproduces the pre-lane 6.33, but the absolute walls are not the quiet box's
   W6 numbers; the device deltas are the robust quantity.
2. **`gemv_nvfp4_f32_split_grouped_*_rows` tile is 2 rows**: a group with 3-5 rows reads
   its weights `ceil(m/2)` times (m = 5 -> 3 passes). At the verify's shapes only a few
   groups exceed 2 rows, and the routed family still reads at 82 % of the roofline; a
   route that piles onto one expert pays it.
3. **The group ring (`gemv_group_ring = 8`) is shared with the one-row grouped form** and
   now takes 2-3 slots a layer (distinct experts > capacity 10 at rows > 1), so an event
   wait may `stream.synchronize()` once per forward; not measured separately.
4. **`ew_hyper_up_bf16_rows` at 4 rows carries `4 x Streams` accumulators**: the up phase
   read 1.18 ms at 4 rows against 0.83 at 2 (a 0.35 ms step that is not all bytes); a
   tile of 2 with a loop may beat the 4-row instantiation, which was not measured.
5. **The tiled head's break-even is 3 rows** and the threshold is a measured constant
   (`band > 2`): at k = 1 (the vendor's shipped speculative depth) the head keeps the
   row-batched launch on purpose.
6. **`hc_scratch` grew to `mtp_rows_max` rows** (up to 5 x 46 KB); paid only when
   `INFERNO_MTP_K` is set.
7. **I-043 fired twice** while measuring (`plan: cannot open the devices: FreeBytesGrew`
   when a co-tenant lane released VRAM between the load's two free-VRAM reads). Those runs
   are void and were re-run; no number above comes from one.

## 6. Commands

```
# the family audit (recorded forward = #11 of each model)
INFERNO_SHARD_LOAD=1 INFERNO_MTP_K=3 INFERNO_MTP_VERIFY_DIGEST=0 INFERNO_MTP_VERIFY_STEPS=8 \
 INFERNO_GUARD_BANDS=0 INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=10 \
 tools/gpu-lock.sh cargo test --release --test mtp_verify -- --nocapture

# the identity gate, guard bands on (default) and digests on
INFERNO_SHARD_LOAD=1 INFERNO_MTP_K=3 INFERNO_MTP_VERIFY_STEPS=16 \
 tools/gpu-lock.sh cargo test --release --test mtp_verify -- --nocapture

# the wall arms
INFERNO_MTP_K=1..4 INFERNO_MTP_VERIFY_STEPS=24 INFERNO_MTP_VERIFY_DIGEST=0 INFERNO_GUARD_BANDS=0 \
 tools/gpu-lock.sh cargo test --release --test mtp_verify -- --nocapture

# k = 0 identity
INFERNO_DET_CONTEXT=16384 INFERNO_DET_RUNS=2 INFERNO_GUARD_BANDS=0 INFERNO_SHARD_LOAD=1 \
 tools/gpu-lock.sh cargo test --release --test real_determinism -- --nocapture
INFERNO_DECODE_IDS=1 INFERNO_SHARD_LOAD=1 tools/gpu-lock.sh ./target/release/perfbench \
 --scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1

# shards
tools/gpu-lock.sh bash -c 'cd core && zig build test-gemm-gemv'
tools/gpu-lock.sh bash -c 'cd core && zig build test-attn-ew'
tools/gpu-lock.sh tools/lane-gate.sh
```
