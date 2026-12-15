# The split at walk 2,048: re-priced, then measured

Lane (one arm each), 2026-12-15. Question from the brief: the residency cliff was measured at
**walk 4,096**, where `12/12/12/12` ran cold on rank 2 (18,204 fetches, 50.3 GB, 3,058 ms exposed)
and `14/12/10/12` too (12,728 fetches, 35.2 GB, 2,328 ms) — so both were rejected. At **walk 2,048**
the arena is half (919,597,056 B against 1,738,166,272 B) and every rank's pool grew ~296 slabs.
Is an even split warm there now?

## 0. Shape, spelling, binary

Every arm: `tools/longwall.sh` under `tools/gpu-lock.sh` (whole box, blocking), chunk 16,384 pinned,
context 262,144, past 49,152, `INFERNO_SHARD_LOAD=1`, `INFERNO_LAYER_COST=1`,
`INFERNO_MICRO_BATCH=2048` (N = 8 slices of a 16,384-token chunk), 6 samples + warm-up 12.

The arm's spelling is `INFERNO_SPLIT_RANGES=14,26,36` (`parseSplitBoundaries`, three boundaries:
14/12/10/12) and `12,24,36` (12/12/12/12). The default is still `balanced_ranges` = 17/11/9/11 and
nothing here flips it.

## 1. Re-price, written before the arms (rule 14)

Basis: the per-layer table from the walk-2,048 control (`/tmp/longwall-walk2048.log`, last 8-slice
forward: 48 rows of `total_ms`, `moe_ms`, `route_ms`, `attn_ms`, `experts=N/512`). Layer cost does
not depend on which card a layer sits on, and neither does its routing, so a candidate split is a
re-summation of the same 48 rows.

1. **Σ is placement-invariant at 10,946.2 ms** (Σ of the four ranks' `compute` at walk 2,048); the
   first-layer-of-a-rank discount cancels exactly on both candidates (each boundary that wins a
   first also drops one).
2. **A slice's distinct selections do NOT halve when the walk halves — they fall 9 %.** Measured
   from the same split at the two walks: rank 0 2,222 → 2,013, rank 1 3,623 → 3,285, rank 2 3,741 →
   3,420, rank 3 3,209 → 2,890 (`selections ÷ slices` on the `tier rank=` line). The pool is what
   moved most of the ratio, not the working set: **+296 slabs a rank is +7 %, the slice's set is
   −9 %.** The brief's "+300 slabs *and* a slice's selections roughly halve" is right about the pool
   and wrong about the set — the fall is a tenth, not a half.
3. Per-rank work at walk 2,048, from those 48 rows: `Shipped 17/11/9/11` W = 3,674.2 / 2,431.8 /
   2,084.9 / 2,481.7, **max 3,779.4** (rank 0 + its 105.2 of embed/head), wall model
   `Σ/8 + 7/8·max + 145` = **4,820.2 ms against the measured 4,805.8** (+0.3 %, so the model is a
   control and not a guess).
4. `14/26/36` (14/12/10/12): W' = 2,993.4 / 2,596.8 / 2,376.1 / 2,706.3, **max 3,098.6 = −18.0 %**;
   predicted wall **4,224.6 ms = 3,878 t/s (−12.1 %)**, fill (wall − Σ/8) 2,856.3 ms = 67.6 %.
5. `12/24/36` (12/12/12/12): W' = 2,622.4 / 2,575.6 / 2,768.2 / 2,706.3, **max 2,873.4 = −24.0 %**;
   predicted wall **4,027.5 ms = 4,068 t/s (−16.2 %)**, fill 2,659.2 ms = 66.0 %. Note the max is
   **rank 2**, not rank 0 — the even split re-balances until the widest band (`[24,36)`, Σ distinct
   5,167 of 12,819 routed across the chunk) sits on one card.
6. **Residency, the term that killed both at walk 4,096.** Pool model calibrated on today's four
   ranks (pool = (free − staging − PLE block)/2,770,282 B with resident = 1,382.6 MB + 96.9 MB/layer,
   KV = 512 MiB per indexed layer; it reproduces the measured 3,473 / 4,011 / 4,307 / 3,748 to 3 %):
   at walk 2,048 the control's own ratios are **0.52 / 0.76 / 0.70 / 0.75**.
7. `14/26/36` pools ≈ 3,719 / 3,944 / 4,077 / 3,678, working sets ≈ 1,256 / 3,443 / 3,722 / 3,496,
   ratios **0.30 / 0.78 / 0.82 / 0.84** — every rank 8-13 points below the measured 0.92-warm point
   and 14+ below the 0.98-cold one. **Prediction: warm, wall 4,150-4,300 ms.**
8. `12/24/36` pools ≈ 3,851 / 3,944 / 3,944 / 3,678, working sets ≈ 923 / 3,169 / **4,330** / 3,496,
   ratios 0.21 / 0.72 / **0.98** / 0.84. Rank 2 lands **exactly on the measured cold point** (the
   4,096 even arm ran 1.15 there with 18,204 fetches; 0.98 is the `14,26,36` rank-2 point that fetched
   12,728). **Prediction: rank 2 thrashes again, 5,000-12,000 fetches, 15-35 GB, ≥ 1 s exposed, wall
   ≥ 5,000 ms — i.e. the −16% compute re-balance is eaten by the same cliff.**
9. Success criterion for this lane, stated first: the control must reproduce 4,805.787 ms within 1 %
   (rule 16) after the tree's move; an arm is **warm** if no rank's cold fetches exceed ~600 and no
   rank's exposed time exceeds ~100 ms (the 0.92-warm point at 4,096 measured 778 and 5.6 ms); it is
   **cold** if any rank reads in the thousands of fetches or ≥ 1 s exposed. A cold split's branch
   **stops there** — no re-tuning.
10. Not re-priced and not run: `16,27,37` and any other contiguous variant, because the direction is
    settled — a split that lowers the max rank must add a layer to a rank whose ratio is already the
    highest, and the two candidates span that trade (14/26/36 gives rank 3 the ratio, 12/24/36 gives
    it to rank 2).

## 2. Arms

All three rows `outcome=reported`, one binary (relinked 15:34:01 after the 15:02 `glue.zig`/`glue.cu`
change, `cargo build` 4.5 s on a warm zig cache), core stamp `6afb4abbaba8b78a`, fingerprint stable
across every run. `tools/gpu-lock.sh` whole-box blocking around each; nothing else sampled the cards
in any of the three measurement windows (the route-readback lane's single run started 15:42:29 and
ended at 15:47, i.e. between my control's last sample and my first arm's start).

**`buff/cache` is not quoted: `longwall.sh`'s `/^Mem:/` awk prints the field empty** (`/proc/meminfo`
has no `Mem:` line) and I did not capture it by hand — the same defect the 07:30 note recorded, mine
to fix and not fixed. Load average at each start is quoted in its place, and `free` at 16:16 reads
58,389 MB buff/cache against 3,739 MB used.

| arm | wall median | p10 / p90 | t/s | vs control | Σ compute | max (rank) | fill (wall − Σ/8) | reload + model residual |
|---|---:|---|---:|---:|---:|---:|---|---|
| **control** `balanced` 17/11/9/11 | **4,787.655** | 4,786.414 / 4,788.499 | 3,422 | — | 10,904.8 | **3,748.8** (r0) | 3,424.6 = 71.5 % | +144.4 |
| **`14,26,36`** 14/12/10/12 | **4,197.752** | 4,193.859 / 4,203.455 | **3,903** | **−589.903 = −12.32 %** | 11,056.6 | **3,053.9** (r0) | 2,815.7 = 67.1 % | +143.5 |
| **`12,24,36`** 12/12/12/12 | **16,381.633** | 16,359.631 / 16,425.860 | 1,000 | **+11,593.978 = +242.2 %** | 23,245.0 | **15,130.5** (r2) | — (cold) | — |

Load at start: control `1.25 0.68 0.89`, `14,26,36` `2.14 2.21 1.69`, `12,24,36` `1.87 2.42 2.03`.
**The control reproduces: 4,787.655 against the record's 4,805.787 = −0.38 %** (rule 16), and the
same binary on the same tree read **5,441.539** at walk 4,096 (ledger 15:13), so the walk itself is
−12.0 % and the split is −12.3 % on top of it (**−22.9 % against the shipped 4,096 shape**).

### Per rank

| rank | arm | layers | forward | compute | hop wait | cold fetches | fetch GB | exposed | pool + 480 | sel/slice | **ratio** |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 0 | control | 17 | 3,831.4 | 3,748.8 | 82.6 | 37 | 0.102 | 0.0 | 3,473 + 480 | 2,013 | 0.51 |
| 1 | control | 11 | 4,153.9 | 2,502.1 | 1,651.8 | 96 | 0.265 | 0.1 | 4,011 + 480 | 3,285 | 0.73 |
| 2 | control | 9 | 4,434.5 | 2,136.6 | 2,297.9 | 0 | — | 0.0 | 4,307 + 480 | 3,420 | 0.71 |
| 3 | control | 11 | 4,764.9 | 2,517.3 | 2,247.6 | 89 | 0.246 | 0.1 | 3,748 + 480 | 2,890 | 0.68 |
| 0 | **14/26/36** | 14 | 3,136.5 | **3,053.9** | 82.6 | **0** | — | 0.0 | 3,806 + 480 | 1,309 | 0.31 |
| 1 | **14/26/36** | 12 | 3,484.0 | 2,698.9 | 785.1 (wait 691.0) | 260 | 0.719 | 0.2 | 3,974 + 480 | 3,237 | 0.73 |
| 2 | **14/26/36** | 10 | 3,807.2 | 2,498.6 | 1,308.6 (wait 1,214.5) | 135 | 0.373 | 0.2 | 4,049 + 480 | 3,870 | **0.85** |
| 3 | **14/26/36** | 12 | 4,174.9 | 2,805.2 | 1,369.8 (wait 1,275.7) | 392 | 1.084 | **1.0** | 3,711 + 480 | 3,191 | 0.76 |
| 0 | 12/12/12/12 | 12 | 10,557.6 | 2,693.9 | 7,863.6 | 0 | — | 0.0 | 3,881 + 480 | 993 | 0.22 |
| 1 | 12/12/12/12 | 12 | 12,484.5 | 2,619.7 | 9,864.9 | 121 | 0.335 | 0.4 | 3,974 + 480 | 2,975 | 0.67 |
| 2 | 12/12/12/12 | 12 | 15,980.3 | **15,130.5** | 849.8 | **33,845** | **93.577** | **6,409.5** | 3,974 + 480 | **4,449** | **0.999** |
| 3 | 12/12/12/12 | 12 | 16,346.5 | 2,800.9 | 13,545.6 | 392 | 1.084 | 2.6 | 3,711 + 480 | 2,890 | 0.68 |

`sel/slice` is the `tier rank=` counter's selections ÷ 8 slices, the same coordinate the 07:30 and
04:xx notes used; `ratio` is that over the pool the rank measured. Pools came out within 2.3 % of the
re-price (3,719 / 3,944 / 4,077 / 3,678 predicted against 3,806 / 3,974 / 4,049 / 3,711 measured).

## 3. What the three arms establish

1. **The split that was fatal at walk 4,096 is worth −12.3 % at walk 2,048, and it is warm.**
   `14/26/36`: 4,197.752 ms = 3,903 t/s, 950 cold fetches across four ranks (2.18 GB), **no rank
   exposes more than 1.0 ms**, every ratio 0.31-0.85. Predicted 4,150-4,300 ms; measured inside it.
2. **The model still closes.** `Σ/8 + 7/8·max` is 4,643.3 (control) and 4,054.3 (arm) against 4,787.7
   and 4,197.8 measured — residual **+144.4 and +143.5 ms**, i.e. the same constant, so both walls are
   attributed rather than fitted. The arm's whole gain is the max rank: 3,748.8 → 3,053.9 (−18.5 %),
   and Σ moved +1.4 % (10,904.8 → 11,056.6, the route readback following the layers).
3. **The pool, not the slice, is what changed.** The brief's premise was half right: at walk 2,048 the
   arena is half and each pool is +296 slabs (+7-9 %), but **a slice's distinct selections do not
   halve — they fall 9-15 %** (same split, same layers, same tree: rank 3 3,209 → 2,890 through the
   walk depth note, and this arm's rank 3 3,191). So the ratio to the pool moves ~17 % while the
   compute re-balance is a separate, larger effect.
4. **The cliff is tighter and it is a cliff.** Bracket now: **0.85 warm** (135 fetches, 0.2 ms exposed
   at rank 2's 4,529) and **0.999 cold** (33,845 fetches, 93.6 GB, 13.85 s of span, 6.41 s exposed,
   4.05 s host assembly at rank 2's 4,454). Folded with the walk-4,096 points (0.92 warm at 778
   fetches, 0.98 cold at 12,728) the threshold is **~0.95 of pool + hot set**: 15 % of headroom is
   enough, 0.1 % is a total re-walk. Nothing in between has been seen and nothing about this arm is a
   tolerance — the failure is the set not fitting, not a proportional cost.
5. **`12/24/36` still is not warm, and its margin is 5 slabs.** Rank 2's one-slice set is **4,449
   against 4,454** — 0.1 % of room. It pays **two to three times the even arm's 4,096 bill** (93.6 GB
   against 50.3 GB) because at eight slices the same non-fitting set is re-walked eight times instead
   of four, and its compute reads 15,130.5 ms of which **13,044.5 is moe work bought by the fetch**.
   The −16 % compute re-balance it promised never appears: the wall is +242 %.
6. **56 t/s short of the bar: 3,903 against basalt's 3,934 average (0.8 %).** An even split at this
   walk would have been ~4,068 (4,030 t/s) and it is not warm, so the split alone does not cross it.

## 4. Priced, NOT run — the next arm, if decision authority wants it

`INFERNO_SPLIT_RANGES=13,26,36` (13/13/10/12): answer to this arm's only loose end, which is that
rank 0 is still the max at 3,053.9 with 14 layers. From the same 48 rows: W' = 2,806.7 / 2,783.5 /
2,376.1 / 2,706.3, **max 2,911.9 → wall 4,061 ms = 4,034 t/s (+3.4 % over `14/26/36`, +15.2 % over
the control)**. Residency: rank 1's set rises to 3,631 against 4,454 = **ratio 0.82**, rank 2 keeps the
0.85 this arm just ran warm, rank 0 falls to 0.25 — i.e. **inside the envelope that just measured
950 fetches and 1.0 ms exposed**. Falsified at ≥ 4,198 ms. Not run: the brief named two arms and this
is a third, and a split default is decision authority's.

Also priced and dominated, so avoid: `16,27,37` (16/11/10/11) — same residency class (~0.82) but max
ranks at 3,579, predicting 4,750 ms, i.e. worse than `14/26/36` and barely better than the control.

## 5. Nothing was flipped

`default_split_ranges` is still `.balanced` (`core/src/mem/placement.zig:1510`), the walk default is
still "unset = the whole chunk" (`microBatchRequest`, `core/src/weights/shard.zig:2301`), and no file
outside this note was edited. Both arms are environment overrides.

## Provenance

| arm | log | ledger | env beyond the shape |
|---|---|---|---|
| control | `/tmp/longwall-split2048-ctl.log`, 4,787.655 ms | 15:40:02, `reported` | `INFERNO_MICRO_BATCH=2048 INFERNO_LAYER_COST=1 INFERNO_SPLIT_RANGES=balanced` |
| 14/26/36 | `/tmp/longwall-split2048-14-26-36.log`, 4,197.752 ms | 15:52:23, `reported` | same with `INFERNO_SPLIT_RANGES=14,26,36` |
| 12/24/36 | `/tmp/longwall-split2048-12-24-36.log`, 16,381.633 ms | 16:08:40, `reported` | same with `INFERNO_SPLIT_RANGES=12,24,36` |
| build | `cargo build --release --bin perfbench`, 4.5 s, relinked 15:34:01 | — | core stamp `6afb4abbaba8b78a` |

A fourth ledger row in this window (15:44:45, `void`, `load_average.one 2.840 -> 2.240`, 6 samples
~4,787 ms) is **not mine** — it is the route-readback lane's run (`/tmp/longwall-route2048fam.log`,
started 15:42:29, `EXIT 2`), on the same shape. Its samples and mine are within 1 ms of each other,
which is a useful cross-check rather than a conflict: two independent processes on the same binary
produced the same walk-2,048 balanced wall. Its void is its own lane's to interpret.
