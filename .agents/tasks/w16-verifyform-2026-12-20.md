# W16-VERIFYFORM — the verify-form intercept attributed on trunk `48aa10e`, and the biggest fixed item attacked: the fused rows router

Lane W16-VERIFYFORM (slot-16), branch `lane/w16-verifyform` off trunk `48aa10e`
(`lane/w4a8-4x`: … + W15-SERVED + W15-HYPERROW + W15-GDNROW + W15-CHOOSER),
2026-12-20. Code commit `f14e1d6`; this note is committed separately (rule 7).
Two whole-box lock sessions: the trunk attribution (11:05:43 → 11:17:46 UTC)
and the gate/wall pair (11:45:16 → 12:18:26 UTC), plus one two-minute lock for
the MoE kernel shard. All binaries built before their lock. Logs
`/tmp/w16-verifyform/logs/{s1,s2,test_moe_shard.log}`, script
`/tmp/w16-verifyform/session{1,2}.sh`, parser `parse.py`; control binaries
`/tmp/w16-verifyform/ctl` (trunk `48aa10e`, sha256 in `session2.out`), arm
`/tmp/w16-verifyform/arm` (HEAD `f14e1d6`).

## 0. Verdict

* **The 1.82 ms verify-form intercept W13-ROWCOST named is spent.** On trunk
  `48aa10e` the clean verify walls are **23.223 / 27.414 / 37.472 ms** at rows
  2 / 3 / 5 (medians of the four ranks, `mtp_verify` teacher-forced, digests
  off, guard bands off, STEPS=24); the least-squares fit is
  `V(rows) = 13.406 + 4.789·rows`, so the extrapolated one-row verify is
  **18.195 ms against a 18.85–18.86 ms one-row decode step → intercept
  −0.66 ms** (W13-ROWCOST measured **+1.82** on `d7faef9`). The five lanes
  merged between them account for it: D1ROWS −1.77/−1.89/−0.76 (the eager
  route seam and the indexer row switch it was made of), ROUTEDROWS
  −0.93/−0.75/−2.82, HYPERROW −0.83/−1.25/−1.32, GDNROW −0.24/−0.43/+0.02.
* **The host gap is spent too**: the served counters read B adaptive
  `31.31 = 2.80 draft + 28.37 verify + 0.14 host` (W15-CHOOSER §2.2), so the
  0.47–1.0 ms/round residual is **0.14 ms** today.
* **What is left at rows ≥ 2 is ~0.46 ms net of a +0.77 ms bracketed fixed
  pool**, and it is now itemised kernel by kernel (§2). The two largest items
  are **decode-form fast paths refused at `tokens > 1`**: the router's second
  launch (`moe_router_topk`, +0.247 ms bracketed and +48 launches) and the
  `.attn` residual injection `model_inject{_bf16}` (+0.172 ms, +48 launches).
  Same class as the eager route D1ROWS fixed — and like it, much smaller than
  the bracketed number suggests, because ~2.85 µs of every launch's bracket is
  instrument (trap in §5).
* **What landed (`f14e1d6`) — the bigger one: `moe_router_rows_topk`**, the
  rows form of the fused decode router. One launch writes the verify's router
  logits and one warp's top-k a row instead of `moe_dense_f32_gemm_row_rows` +
  `moe_router_topk`. Bit-identical (gate below), **48 launches removed per
  verify forward**, family pair in one window: router 1.362 → 1.170 ms at rows
  2 and 1.449 → 1.279 at rows 3.
* **Measured Δverify (ctl → arm, interleaved, same window): k=1 +0.054,
  k=2 −0.062, k=4 −0.342 ms.** The kernel-level pair says −0.19 ms bracketed
  and −48 launches at both served row counts; the wall pair resolves only at
  k=4, the k=1 and k=2 pairs sitting inside the box's ±0.2–0.3 ms wall noise.
  **Projected served: A 79.24 → 79.24 (flat), B 91.81 → 91.96 (+0.15),
  structured auto 69.91 → 70.14 (+0.23).** By rule 44 this is **below the bar**
  (10 % of B's gap is 0.26 ms/round) — it is landed because it is bit-identical
  and removes a launch, not because it is a lever to 100 t/s.
* **The brief's gap to 100 t/s is stale — and this is the number that matters.**
  W15-CHOOSER's served windows (10:20–10:37) ran a tree branched off `3598aa2`,
  i.e. **before HYPERROW (merged 08:45) and GDNROW (merged 09:45)**; nobody has
  served the merged `48aa10e` yet. Applying those two lanes' own paired Δverify
  at the chooser's depth mixes: **B adaptive ≈ 96.9 t/s (R 29.66 ms), A ≈ 83.2
  (R 27.64), structured auto ≈ 72.9 (R 35.42)**. **B needs −0.91 ms/round, not
  −2.56.** These are projections (§6), and one served sweep on `48aa10e` is the
  measurement that settles them.

## 1. The attribution: what a rows forward pays that a one-row step does not

Session 1 (trunk `48aa10e`, control binaries, load 1.5–4.0, `powersave`, six
engine starts in 12 minutes).

### 1.1 Clean verify walls (`mtp_verify`, teacher-forced, 4 ranks, ms)

| k (rows) | rank 0 | rank 1 | rank 2 | rank 3 | **median** |
|---:|---:|---:|---:|---:|---:|
| 1 (2) | 23.253 | 23.187 | 23.225 | 23.222 | **23.2235** |
| 2 (3) | 27.419 | 27.397 | 27.438 | 27.409 | **27.4140** |
| 4 (5) | 37.471 | 37.518 | 37.472 | 37.546 | **37.4715** |

Marginal 2→3 **4.190 ms**; marginal 3→5 **5.029 ms a row**; LS fit over the
three points `V(rows) = 13.406 + 4.789·rows` → `V(1) = 18.195 ms`. The
one-row decode step in the same box state is 18.85–18.86 ms (arm burst
`18.8541 / 18.8590 / 18.8591`, §4; the recorded trunk level is 18.865–18.993).
**Intercept = −0.66 ms.** The rows form is now *cheaper* per row than the
decode form's extrapolation because it amortises ~900 launches per two rows
(the rows forward is 1,360 launches against 1,131 for one decode step; two
decode steps would be 2,262).

### 1.2 Where the 1.82 went

| lane | what it removed from the rows forward | Δverify k=1/2/4 (its own window) |
|---|---|---|
| W13-D1ROWS | `moe_route_resolve` rows form (the eager route seam, 1.06 ms/token at 1 row) + `indexer_project_staged` rows 1..=9 (the 0.55 ms row switch) | −1.773 / −1.894 / −0.761 |
| W14-ROUTEDROWS | routed rows grid (one row block a block) + exact `m=3` body | −0.933 / −0.745 / −2.818 |
| W15-HYPERROW | hyper `up` rows: two weight steps in flight, exact 3-row tile, 4-stream bound entry | −0.832 / −1.247 / −1.320 |
| W15-GDNROW | last verify row's restore-point capture cut | −0.244 / −0.434 / +0.017 |
| **this lane** | router's second launch (below) | +0.054 / −0.062 / −0.342 |

W13-ROWCOST's own decomposition of the 1.82 was the eager route path plus the
indexer row switch plus "gaps/host/fetch inside the forward"; D1ROWS took the
first two and its `moe_route_resolve` kernel is now in the `router` family at
0.175 ms (one row).

## 2. The fixed pool at rows ≥ 2 on `48aa10e`, kernel by kernel

One recorded forward per row count (`INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1
INFERNO_LAYER_GAPS=1`, `mtp_measure` prompt A, the W13-ROWCOST / ROUTEDROWS /
HYPERROW skip protocol: 40 / 22 / 18), four ranks summed, **bracketed** device
ms. The rows-2 and rows-3 columns are the two served depths. `fixed` is
`Δ(1→2) − slope(2→3)`: the part of the first added row's cost that is *not*
per-row.

| kernel (launches) | family | 1 row | 2 rows | 3 rows | fixed |
|---|---|---:|---:|---:|---:|
| `moe_router_row_topk` (48, the 1-row fused pair) | router | 0.679 | — | — | — |
| `moe_dense_f32_gemm_row_rows` (48) + `moe_router_topk` (48) | router | — | 0.554 + 0.372 | 0.568 + 0.371 | **+0.247**, **+48 launches** |
| `moe_route_resolve` (48) | router | 0.175 | 0.433 | 0.511 | **+0.180** |
| `model_inject_bf16` (36) + `model_inject` (12) | hyper_write | 0 | 0.172 | 0.176 | **+0.172**, **+48 launches** |
| `gdn_decode_reg_state_rows` (36) vs `gdn_decode_reg_state` | gdn | 0.561 | 1.158 | 1.512 | **+0.243** |
| `gemv_q8_rows_shared_f16` (108) vs `gemv_q8_rows_f16` | gdn | 5.373 | 5.763 | 6.024 | **+0.129** |
| `gemv_q8_rows_f32x_f16` (36 vs 12) + `gemv_q8_qsplit_f32x_shared_f16` vs `_f16` | qsa_projections | 0.651 | 0.894 + 1.025 | 1.279 + 1.489 | ≈ **+0.10**, **+24 launches** |
| `indexer_pool_blocks` (12 → 0, folded) | indexer | 0.068 | 0 | 0 | **−0.068**, −12 launches |
| `ew_hyper_up_bf16_rows_streams4` (97) vs `ew_hyper_up_bf16` | hyper_read | 2.006 | 2.196 | 2.466 | −0.080 |
| `ew_hyper_down_bf16_rows` (97) vs `ew_hyper_down_bf16` | hyper_read | 1.782 | 1.996 | 2.356 | −0.146 |
| `ew_hyper_norm_bf16_rows` (97) | hyper_read | 0.440 | 0.483 | 0.466 | +0.043 |
| `attn_prefill_row` (12 → 24 → 36) | qsa_attention | 0.302 | 0.550 | 0.870 | −0.072 |
| `indexer_project_staged` (12) | indexer | 0.150 | 0.196 | 0.264 | −0.022 |
| `model_cast_f32_bf16` (12, new at rows ≥ 2) | qsa_projections | 0 | 0.042 | 0.038 | +0.042 |
| **fixed total** | | | | | **+0.768**, **+108 launches** |

Everything else grows per row: routed union 3.68 → 5.85 → 7.77 (fetch-inflated
launches 48 → 74 → 92), `ple` 0.20/row (per-row capture), `attn_prefill_row`
+0.32/row, `qsa` qsplit +0.46/row, `gemv_q8_rows_shared_f16` +0.26/row,
`ew_hyper_up/down_rows` +0.27/+0.36 a row, `gdn_decode_reg_state_rows`
+0.354/row, launches +81 a row.

**Reading it.** The bracketed fixed total is +0.768 ms; **108 launches × 2.85
µs = 0.31 ms of that is the event-pair bracket itself** (W13-OMEAS), so the net
device fixed cost is **~0.46 ms**, and the transitions those 108 launches also
cost in the wall are ~0.2–0.3 ms. That ~0.7 ms fixed pool is what W13-ROWCOST's
1.82 ms was before D1ROWS; it cannot be the pool the brief hoped for, and even
removing all of it is +0.7 t/s on B, not +8.

The two items that are *decode-form fast paths refused at `tokens > 1`* are the
router's second launch and the `.attn` injection. The others are kernel-shape
differences (`gdn_decode_reg_state_rows`' fixed ~0.24 ms is the register state
load/write plus the row loop's first `__syncthreads`; the `_shared` q8 variant
0.13 ms is its own band staging), or not addressable at all.

## 3. What landed (`f14e1d6`): `moe_router_rows_topk`

**Why.** `routerIsPlainBf16` + `tokens == 1` is the only shape that takes the
fused one-row router (`moe_router_row_topk`, 0.679 ms / 48 launches). A verify
forward ran the pair: `moe_dense_f32_gemm_row_rows` (0.554/0.568) *and*
`moe_router_topk` (0.372/0.371, one block a token, 128 threads) — 19.3 µs a
layer at three rows against 14.1 µs for the fused one-row launch.

**Mechanism (bit-identical, pure fusion).**
* `moe.cu`: the row-batched exact GEMM body is split out
  (`dense_row_rows_staged_body`) so `moe_dense_f32_gemm_row_rows` and the fused
  rows router run the *same* body; `router_topk_warp_body` takes its
  `experts_static_max`-float shared scratch as a parameter (the one-row fused
  router owns one buffer, the rows form gives each of its four warps its own);
  `moe_router_rows_topk` = that body + the one-row fused launch's
  `arrived`/`__ldcg` protocol, then a warp a row (`row = warp; row < rows;
  row += staged_warps`).
* `moe.zig`: `router_rows_topk` handle, `launchRouterRowsTopk`, and the test
  `the fused rows router is bit-identical to the two launches` — rows 2 / 3 /
  5 / 6 × three tie structures, a 160-column width (20 blocks of 8) and a
  640-deep contraction, twice-launched so the counter clear is exercised;
  logits, ids and weights compared byte for byte against
  `launchDenseF32RowRows` + `launchRouterTopk`.
* `exec.zig`: `loadedRouterRowsTopk` and the dispatch in `moeBlockRouted`
  (`tokens > 1 and tokens <= dense_row_rows_max and decodeForm(tokens) and
  routerIsPlainBf16(layer)`), so `launchRouterTopk` is skipped on that shape.

**Arithmetic.** The logits are the rows kernel's own body; the selection is
`router_topk_warp_body`, which `moe_router_row_topk` already runs bit-identical
to `moe_router_topk` (same `expf(row[e] − largest)`, same index-order sum in one
lane, same `1/sum` scaling, same rank key with the lower-expert tie break, same
selection-order renormalisation); each row's selection reads only that row's
logits. Nothing else in the family changes.

**Shape budget (rule 37).** ptxas: 122 registers, 45,488 B smem → 45,488 × 2 =
90,976 ≤ 102,400 and 122 × 128 × 2 = 31,232 ≤ 65,536, so two blocks a SM hold
(the kernel's own static_assert states the smem budget);
`moe_dense_f32_gemm_row_rows` is unchanged in registers and smem (96 / 37,280)
by the refactor.

## 4. Gates (session 2, arm `f14e1d6`, one window, no build inside)

| gate | result |
|---|---|
| `zig build test-moe` (own two-minute lock, device 0) | **PASS** — `router_rows_topk` bit-identical on all eight shapes (2/3/5/6 rows × random/all_equal/twelve_equal, 160-wide, 640-deep), the existing `router_row_topk` shapes still bit-identical, MoE suite green |
| `cd core && zig build test-cpu` | **PASS** exit 0 |
| `cargo test --release -p inferno-host --lib` | **PASS** — 215 passed, 0 failed, 1 ignored |
| `mtp_verify` identity, `k=3`, `INFERNO_GUARD_BANDS=1`, digests on | **PASS** exit 0, 101.92 s — 25 control positions, 13 rounds, teacher-forced and wrong-draft ids equal on all four ranks `[279,2614,10895,11,321,3019,25522,1518,4237]` |
| `real_determinism` 16,384 ×2 | **PASS** — both forwards `ROW-DIGEST dc85c99fe0092e4d` (60.973 s / 45.802 s), **0 of 248,320 logits differ**, `max |d| 0.0` |
| 64-step decode ids | **PASS** — one 65-id chain across the three burst logs, matching the recorded chain prefix; the 1-row path is not reached by the dispatch (`tokens > 1`) |
| paired decode burst | **arm only** — 1206.665 / 1206.975 / 1206.980 ms/64 = **18.8541 / 18.8590 / 18.8591 ms/token** against the recorded trunk control 18.865–18.993 (W15-HYPERROW 18.8647, W14-RAWBASE 18.8976). The *control* burst refused (`stale-binary`: the tree moved), so this is quoted unpaired; the ids gate is what measures the path |
| `mtp_verify` wall ctl vs arm, k=1/2/4 | **PASS** (§5.1) |
| family pair ctl vs arm at rows 2 / 3 | **PASS** (§5.2) |

No arithmetic changed, so no KLD arm is owed (rule 20 triggers on arithmetic).

## 5. The measurement, and the calibration trap it repeats

### 5.1 Δverify, control vs arm, interleaved, one window (ms, medians of 4 ranks)

| k (rows) | ctl | arm | **Δ** |
|---:|---:|---:|---:|
| 1 (2) | 23.236 | 23.289 | **+0.054** |
| 2 (3) | 27.482 | 27.420 | **−0.062** |
| 4 (5) | 38.083 | 37.742 | **−0.342** |

Arms ran ctl→arm→ctl→arm→ctl→arm between 11:54 and 12:03 UTC; load 1.17–1.76,
`powersave`, buffer/cache 54–56 GB. The k=1 and k=2 pairs lie inside the box's
±0.2–0.3 ms wall spread (GDNROW recorded the same spread at the same scale).

### 5.2 The kernel-level pair (the change's own claim)

Same-window family runs, 4 ranks summed, bracketed ms:

| rows | arm | router family | of which | launches (whole forward) |
|---:|---|---:|---|---:|
| 2 | ctl | 1.362 | `gemm_row_rows` 0.558 + `router_topk` 0.371 + resolver 0.433 | 1360 |
| 2 | **arm** | **1.170** | `router_rows_topk` **0.738** + resolver 0.432 | **1312** |
| 3 | ctl | 1.449 | `gemm_row_rows` 0.568 + `router_topk` 0.372 + resolver 0.509 | 1441 |
| 3 | **arm** | **1.279** | `router_rows_topk` **0.760** + resolver 0.519 | **1393** |

The fused launch is **0.738 vs 0.929** (rows 2) and **0.760 vs 0.940** (rows 3)
bracketed, and the verify forward launches **48 fewer kernels**. Whole-forward
device total 27.90 → 27.72 (rows 2) and 33.22 → 33.02 (rows 3).

**The trap (why the projection missed by 3×).** The bracketed −0.19 ms is not
−0.19 ms of wall: 48 of the removed launches were 48 × 2.85 µs = 0.137 ms of
*bracket*, and the fused kernel's own selection still costs ~3.9 µs a launch
(two warps in parallel at rows 2–3, ~4.2 µs measured for the warp body). The
net device saving is ~0.05 ms and the launch-transition saving ~0.10–0.14 ms →
~0.17 ms expected, measured −0.06 at k=2 and −0.34 at k=4. **A family-table
fixed-kernel delta must be discounted by 2.85 µs a launch before it is priced
against a wall.** That is the same correction W14-RAWBASE applied to its room
table and W13-ROWCOST to the 1.82; it was not applied to this lane's own price
in the brief, and it is the reason the whole "1.82 ms fixed pool" is really
~0.46 ms of device.

### 5.3 Projected served

ΔR at each prompt's depth mix (the W15-CHOOSER confirm window's counters):
adaptive B is 1 k=1 + 7 k=2, A is 5 + 5, auto structured is 3 k=1 + 5 k=2 +
4 k=4 (12 rounds).

| prompt (arm) | mix | ΔR from this lane | t/s before → after |
|---|---|---:|---|
| A adaptive | 5/5 | −0.004 ms | 79.24 → 79.24 (flat) |
| **B adaptive** | 1/7 | **−0.047 ms** | 91.81 → **91.96** (+0.15) |
| structured auto | 3/5/4 | −0.126 ms | 69.91 → **70.14** (+0.23) |

## 6. The gap to 100 t/s, restated (the stale brief)

The chooser's served windows ran `lane/w15-chooser`, branched off `3598aa2`
(08:00) — **before HYPERROW (merged 08:45) and GDNROW (merged 09:45)**. Its arm
binary and its control binary both predate them. Applying each lane's own
paired Δverify at the chooser's mixes (per-depth sums: k=1 −1.022, k=2 −1.743,
k=4 −1.645 ms — HYPERROW + GDNROW + this lane):

| prompt | chooser R (ms) | ΔR (three lanes) | R′ (ms) | t/s | 100 t/s needs R ≤ | ΔR still owed |
|---|---:|---:|---:|---:|---:|---:|
| **B adaptive** | 31.31 | −1.653 | **29.66** | **96.9** | 28.75 | **−0.91 ms** |
| A adaptive | 29.02 | −1.382 | 27.64 | 83.2 | 23.00 | −4.64 ms |
| structured auto | 36.95 | −1.530 | 35.42 | 72.9 | 25.83 | −9.59 ms |

**B is ~0.9 ms from 100 t/s, not 2.56.** The three projected rows are Δverify
projections, not a served measurement: the next measurement is one served sweep
on `48aa10e` (W15-SERVED's protocol), which would replace all three rows.

What is left to find for that −0.91 ms on B, from §2 and the other lanes'
ledgers: the `.attn` injection launch (+0.172 bracketed, +48 launches, ~0.17
ms of wall by the §5.2 discount — the only remaining `tokens > 1` refused fast
path), the routed union's above-floor device time, and the draft wall (2.80
ms/round at 1.875 drafts, 1.49 a step: 0.87 advance + module + 0.6 ms band).

## 7. What was priced and NOT taken: the `.attn` residual injection at rows ≥ 2

`attnInjectionRidesInOutProj` (`exec.zig`) returns `null` for `tokens != 1`, so
the attention block's hyper residual write is `model_inject_bf16` (36 GDN
layers) + `model_inject` (12 indexed) = **48 launches, 0.172 ms bracketed** per
verify forward. The `.mlp` injection already rides `model_moe_combine` at every
row count (`moeInjectionRidesInCombine` is unconditional) — only the attention
half is refused.

The work, for whoever takes it: `gemv_q8_rows_shared_block` (the GDN `out_proj`
rows form) has no tail and `launchQ8` (the f32 rows form the indexed `o_proj`
uses) does not pass its `inject` record, while `gemv_inject_tail` addresses one
token (`inject_weight[stream]`, `residual[stream*hidden + column]`,
`block_f32[column]`) where a rows forward needs `injection[token*streams +
stream]`, `hyper[token*streams*hidden + stream*hidden + column]` and
`block_f32[token*hidden + column]`, and the bf16 case must inject
`__bfloat162float(__float2bfloat16(total))` (`model_inject_bf16`'s own
expression). Three kernels, two launchers, both predicates, per-row tests. By
§5.2 it prices at ~0.17 ms of wall → +0.5 t/s on B, i.e. it is also below the
rule-44 bar on its own; it is listed for completeness, not recommended.

## 8. Limits, risks, what this does not measure

1. **Δverify resolves only at k=4.** The k=1 and k=2 pairs (+0.054 / −0.062 ms)
   are inside the box's ±0.2–0.3 ms wall spread; the change's claim rests on the
   same-window kernel pair (0.738 vs 0.929, 0.760 vs 0.940) and the 48 launches
   removed, both of which are unambiguous. A 3× interleaved wall pair would
   narrow the k=1/k=2 Δ by ~2× but cannot go below the drift.
2. **The recorded family forwards are fetch-contaminated** (rows 2/3 show 74/92
   routed launches against 48 layers = 26/44 eager-fallback misses, and
   `shared_expert` brackets the fetch wait). The *structure* used here (which
   kernels appear only at rows ≥ 2, and with what launch counts) is exact; the
   absolute deltas are ±0.3 ms, and the fixed sum carries that.
3. **The two sessions ran in different box states** (session 1 load 1.5–4.0,
   session 2 0.85–1.9). The clean walls reproduce the merged lanes' records
   (rows 3: 27.41 against HYPERROW 27.60 − GDNROW 0.43 = 27.17 expected, +0.24
   drift), so the cross-session comparison in §2 is quoted with that caveat.
4. **No served sweep on `48aa10e`** — §6's table is Δverify arithmetic. The
   96.9 t/s on B is a projection until a served window runs.
5. **The paired decode burst is unpaired** (control refused `stale-binary`
   because the tree moved); the ids chain and the 1-row dispatch guard are the
   evidence that the decode path is untouched.
6. **Not attempted**: the `.attn` injection fold (§7), the GDN rows kernel's
   fixed 0.24 ms, the rows resolver's fixed 0.18 ms.

## 9. Files

* code (`f14e1d6`): `core/src/kernels/moe.cu`, `core/src/kernels/moe.zig`,
  `core/src/model/exec.zig`
* this note: `.agents/tasks/w16-verifyform-2026-12-20.md`
* logs: `/tmp/w16-verifyform/logs/s1/` (session 1: `verify_k{1,2,4}.log`,
  `fam_r{1,2,3}_k{0,1,2}.log`), `/tmp/w16-verifyform/logs/s2/` (session 2:
  `verify_arm_k3_identity.log`, `det_arm.log`, `verify_{ctl,arm}_k{1,2,4}.log`,
  `decode_arm_{1,2,3}.log`, `decode_ctl_{1,2,3}.log` = the refusal,
  `fam_{ctl,arm}_r{2,3}_k{1,2}.log`), `/tmp/w16-verifyform/logs/test_moe_shard.log`,
  `test_cpu_arm.log`, `host_lib_arm.log`, `build_*.log`
* scripts: `/tmp/w16-verifyform/session{1,2}.sh`, `/tmp/w16-verifyform/parse.py`,
  transcripts `session{1,2}.out`
* binaries: control `/tmp/w16-verifyform/ctl` (trunk `48aa10e`, stamps
  `mtp_verify e53fba9e…`, `mtp_measure 2b41f465…`), arm
  `/tmp/w16-verifyform/arm` (`mtp_verify d05dab92…`, `mtp_measure cee4d09a…`,
  `perfbench 1880e6b7…`, `real_determinism c512945c…`)
