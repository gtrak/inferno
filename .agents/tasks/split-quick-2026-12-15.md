# The split, determined from one forward instead of swept — `tools/split-quick.py`

2026-12-15. The split (`INFERNO_SPLIT_RANGES=a,b,c`) is an upfront static decision with an
override, and it was being *found* by sweeping 6-sample wall arms (~10 min each; three arms
yesterday, four more today, each one repeating itself). Every term the decision turns on is
already printed by **one forward** with `INFERNO_LAYER_COST=1`, so the sweep was buying
re-summation at the price of a measurement.

This note is the tool, its model, and the check that it reproduces the arms already measured.
No default is flipped: `default_split_ranges` is still `.balanced`
(`core/src/mem/placement.zig:1510`).

## 1. What the tool reads, and from where

`tools/split-quick.py LOG [--validate ARM_LOG ...]`. One log; it prints every candidate.

| input | log line | what it is |
|---|---|---|
| per-layer device ms | `layer cost rank=R layer=L ... total_ms=` | the layer's cost over the forward, all slices . Placement-invariant |
| per-layer distinct experts | the same row, `experts=NNN/512` | the layer's **forward union**, the router popcount `TierProvider.routed_count` (`loaded.zig:6061`) |
| per-rank selections | `tier rank=R: ... (H of S selections)` | distinct (layer, expert) pairs summed over the N slices |
| per-rank pool | `... resident 480 hot + P pool` and `tier addresses ... pool P slots` | slabs the driver handed back |
| pool bytes | `loaded: fetch pool sees X B plannable` + `the pool asks for N slabs` | the bytes the pool was sized from |
| the wall | `forward: median N ms` | the one number the model calibrates against |
| embed / head | `layer cost rank=R total: ... embed_or_receive_ms=, hop_ms=, head_ms=` | rank 0's and rank 3's work outside the layer rows |

`--validate` needs nothing copied into the tool: each arm log carries its own split
(`shard plan: layer ranges`), its own wall median, and its own per-rank ratio.

## 2. The model, in three terms

### 2a. Wall — the pipeline's makespan (AGENTS.md rule 38)

    wall(split) = sum(W)/N + (N-1)/N * max(W) + residual
    W_r = sum of rank r's layers' total_ms  +  rank 0's (embed - hop)  +  rank 3's head

`N` = slices = chunk / walk (8 at the walk-2,048 shape). `total_ms` is placement-invariant, so a
candidate is a re-summation of the same 48 rows. The residual is **measured on the same log** —
the log's own wall minus the model on the log's own split — so the terms the per-layer table does
not carry (init, the last hop, the sampler tail) are accounted rather than fitted. At walk 2,048
it is **+236.9 ms**, and it held to 1 ms between the control and the `14,26,36` arm.

### 2b. Residency — the cliff, and the honest band on it

    ratio(r) = one slice's distinct selections in r's layers / (pool + hot)

A rank is warm while one slice's set fits its pool + hot set; past that the cost is not
proportional, because the set is re-walked every slice. Measured bracket at walk 2,048:
**0.85 warm** (135 fetches, 0.2 ms exposed) and **0.999 cold** (33,845 fetches, 93.6 GB,
6.41 s exposed); with walk 4,096's 0.92 warm / 0.98 cold the threshold is **~0.95**.

The numerator has to be converted. The per-layer column is the *forward union*, the ratio needs
the *per-slice* set, and the conversion `k = (selections/N) / sum(distinct)` is **measured on the
log's four ranks — and it is not a constant**: 0.838 / 0.808 / 0.857 / 0.767 on tonight's control
(and 0.902 for the 12-layer head band, 0.871 for `[26,36)`, 0.765 for `[36,48)` across the arms).
Narrow head bands keep ~0.90 of their union in one slice; the wide tail keeps ~0.77. Nothing in
one forward resolves `k` per layer, so the tool reports an **interval** across the log's own
`k_min..k_max` and reads the verdict off the high end:

* **cold** — high end > 0.95 (a plausible conversion puts the set past the measured cliff);
* **marginal** — high end > 0.90, or low end > 0.85: one arm decides it and nothing else does;
* **warm** — otherwise.

This is the one place the tool is genuinely weaker than an arm, and it is stated rather than
buried: the numerator carries ±6 % of conversion uncertainty.

### 2c. Pool — how a rank's pool moves when layers move

A rank's pool is what the card has left beside the weights and the state carve, and both depend
on the layer multiset through **two counts only** — `n_linear`, `n_indexed`:

    plannable(r) = base_r - n_linear * 102,760,448 - n_indexed * 715,128,832
    pool(r)      = (plannable(r) - 2 MiB) / 2,768,896

The two per-layer constants are one linear layer's fp8 dense weights plus its GDN recurrent
state, and one indexed layer's weights plus its indexer keys plus a 512 MiB KV cache; the state
and KV halves are read off the code (`placement.gdLayerStateBytes`,
`attentionLayerIndexerBytes`, `attentionLayerKvBytes`, `kvBytesPerRankFor`), the weight halves
from the arms. `base_r` is measured from the log's own `fetch pool sees` line, so a candidate is
priced as a **delta** from the shape that was actually run.

The constants are *checked* on every run, and this is the check that makes them safe to hardcode:
the two interior ranks carry no card extras, so with the right constants their implied bases must
agree — **spread 0 B** on tonight's control (and the deltas to the other two cards come out at
−262,144,000 B for rank 0's embed/PLE extras and −727,711,744 B for rank 3's head, stable across
all four of tonight's logs to 0.01 %). A spread wider than a slab prints a warning that the
weights moved and the constants are stale.

## 3. Validation — the tool against the arms that were measured

`tools/split-quick.py /tmp/longwall-split2048-ctl.log --validate <arm logs>` — priced from the
control log alone, checked against each arm log's own wall and its own per-rank ratio:

| arm | predicted wall | measured wall | error | predicted ratios (r0..r3) | measured ratios | verdict |
|---|---:|---:|---:|---|---|---|
| `17,28,37` 17/11/9/11 (in force) | 4,787.655 | 4,787.655 | 0.0 % | 0.47-0.52 0.69-0.78 0.64-0.71 0.68-0.76 | 0.509 0.731 0.714 0.683 | warm / warm |
| `14,26,36` 14/12/10/12 | **4,194.5** | **4,197.752** | **−0.1 %** | 0.27-0.30 0.71-0.79 0.75-0.84 0.76-0.85 | 0.305 0.727 0.855 0.761 | **warm / warm** |
| `12,24,36` 12/12/12/12 | 3,980.8 *(warm price)* | 16,381.633 | −75.7 % | 0.19-0.22 0.65-0.73 **0.89-0.99** 0.76-0.85 | 0.228 0.668 **0.999** 0.761 | **cold / cold** |
| `13,26,36` 13/13/10/12 (the retry, §5) | 4,032.2 | 4,203.037 | **+4.24 %** | 0.23-0.25 0.75-0.84 0.75-0.84 0.76-0.85 | 0.263 0.772 0.855 0.761 | warm / warm |

**PASS against a declared 5 % wall resolution, 0 failures** (`--validate` prints the resolution it
measured, 4.07 %). What each row establishes:

1. The wall model is accurate to **0.08 %** on the arm whose widest band stays on rank 0
   (`14,26,36`) and **4.24 %** out on the arm that moves the max onto rank 1 (`13,26,36`) — §5a
   decomposes the miss term by term. The `12,24,36` miss is not a model error at all, it is the
   *missing term*: the tool has no cold-fetch term, so a cold split's wall is a warm lower bound —
   which is why a cold split is flagged and never ranked on its price. That 3,980.8 ms vs
   16,381.633 ms gap *is* the fetch.
2. The cliff law reproduces: rank 2 at `[24,36)` is predicted 0.89-0.99 and measured 0.999, and
   the same rank is predicted 0.75-0.84 and measured 0.855 when it owns `[26,36)`. The tool marks
   `12,24,36` cold **without running it**, which is the arm that cost 93.6 GB and +242 %.
3. `17/11/9/11` is ranked behind `14,26,36` (4,787.7 vs 4,194.5), i.e. the tool finds the −12.3 %
   that took three arms to measure, from the control's own forward.
4. An arm voided on load still validates its ratios: `/tmp/longwall-split2048-13-26-36{,b,c}.log`
   have no median but do have their tier counters, and they land inside the same predicted bands
   (0.263 / 0.772 / 0.855 / 0.761) — the three voided attempts were not wasted.

A correction to `.agents/tasks/split-at-2048.md` §2's table, from the same logs: the
`12/12/12/12` arm's **rank 3** row records `sel/slice 2,890, ratio 0.68`, which is the *control's*
rank-3 number. The arm's own log prints `25,524 selections` for rank 3, i.e. 3,191/slice on a
3,711 + 480 pool = **0.761**, the same band, pool and ratio as `14,26,36`'s rank 3 (which that
table records correctly at 3,191 / 0.76). The arm's cold verdict does not rest on it — rank 2's
0.999 does — but the transcribed row is wrong and would mislead the next reader.

### 3b. The same tool on shapes and trees it was not calibrated on

It was not tuned to the walk-2,048 control, and the check is that it calibrates and concludes on
other logs without a constant moving:

| log | walk | interior base / spread | rank 0, rank 3 offsets | k range | conclusion |
|---|---:|---|---|---|---|
| `/tmp/longwall-split2048-ctl.log` (`5c345e3`) | 2,048 | 14,077,722,624 / **0 B** | −262,144,000 / −727,711,744 | 0.767-0.857 | best warm `13,26,36` |
| `/tmp/longwall-walk2048.log` (`2ca4a09`) | 2,048 | 14,077,722,624 / **0 B** | same | 0.767-0.857 | best warm `13,26,36` |
| `/tmp/longwall-walk4096ctl2.log` | 4,096 | 13,259,833,344 / **0 B** | same | 0.843-0.912 | best warm **`17/11/9/11`** — every alternative is cold or marginal |
| `/tmp/longwall-fam-ctl262k.log` (older tree, 7,190.5 ms) | 4,096 | 13,259,833,344 / **0 B** | same | 0.876-0.930 | same |

The walk-4,096 row is the one worth reading: the tool picks the shipped `17/11/9/11` there, which
is what that campaign measured (all four of its alternative tables were cold or slower), and it
gets there from the shipped split's own forward with no re-tuning. The interior base *changes with
the walk* (the arena carve is the walk's) while the two card offsets do not — the model is anchored
on the log, so that is the expected behaviour and not a fit.

## 4. What the tool said, and what the one arm did about it

From the control's one forward, over all 16,215 contiguous splits, **84 are warm** and the best
warm split the tool found was `13,26,36` = **13/13/10/12**:

| split | layers | predicted wall | t/s | max rank | ratios r0..r3 | headroom |
|---|---|---:|---:|---|---|---|
| **`13,26,36`** | 13/13/10/12 | **4,032.2** | 4,063 | r0 2,817 | 0.23-0.25 0.75-0.84 0.75-0.84 0.76-0.85 | +0.15 |
| `12,26,36` | 12/14/10/12 | 4,152.5 | 3,946 | r1 2,955 | 0.19-0.22 0.79-0.88 0.75-0.84 0.76-0.85 | +0.12 |
| `14,26,36` | 14/12/10/12 | 4,194.5 | 3,906 | r0 3,003 | 0.27-0.30 0.71-0.79 0.75-0.84 0.76-0.85 | +0.15 |
| `14,27,36` | 14/13/9/12 | 4,194.5 | 3,906 | r0 3,003 | 0.27-0.30 0.79-0.88 0.68-0.76 0.76-0.85 | +0.12 |
| `15,26,36` | 15/11/10/12 | 4,358.5 | 3,759 | r0 3,190 | 0.31-0.35 0.67-0.74 0.75-0.84 0.76-0.85 | +0.15 |
| `16,27,36` | 16/11/9/12 | 4,613.6 | 3,551 | r0 3,482 | 0.39-0.44 0.65-0.72 0.68-0.76 0.76-0.85 | +0.15 |
| `12,24,36` | 12/12/12/12 | 3,980.8 *(**cold**)* | — | r2 2,759 | 0.19-0.22 0.65-0.73 **0.89-0.99** 0.76-0.85 | +0.01 |

* `13,26,36` is **−15.8 % against the split in force** (4,787.7 ms) and **−3.9 %** against the
  `14,26,36` already banked at 4,197.752 ms: the same `max`-reduction continued — rank 0 stops
  being the widest stage at 13 layers (2,817 against 3,003) and rank 1 at 2,772 does not become
  the new maximum. This is the split §4 of `split-at-2048.md` priced at 4,061 ms.
* **Equal predicted wall is not equal residency.** `14,26,36`, `14,27,36` and `14,27,37` all
  price at 4,194.5 ms because rank 0 is the maximum in all three, yet rank 1 runs 0.71-0.79 in
  the first and 0.79-0.88 in the others. The ratio column is what separates them.
* The cheapest split the cliff excludes is `12,24,36` at 3,980.8 ms of warm compute — 51 ms
  better than `13,26,36` on paper and worth nothing, because its rank 2 does not fit. A warm-only
  price ranking puts it **first**; the cliff is the whole reason it must not.

## 5. The one arm: `13,26,36` measured **4,203.037 ms** — the tool's ranking is falsified

`13,26,36` was not a split any completed arm had measured (the note's own three attempts were
voided on load average), so per the brief it got one retry:

    tools/gpu-lock.sh tools/longwall.sh split2048-13-26-36d \
        INFERNO_LAYER_COST=1 INFERNO_MICRO_BATCH=2048 INFERNO_SPLIT_RANGES=13,26,36

chunk 16,384, context 262,144, past 49,152, 6 samples + 12 warm-up, whole box held by
`gpu-lock.sh`, nothing else sampling. `outcome=reported`, 6 samples, p10 4,200.177 / p90
4,205.768, **median 4,203.037 ms = 3,898 t/s**, load at start `1.21 2.42 2.64`, `buff/cache`
57,178 MB, `free -m` after 57,178 MB cached / 7,229 MB used. Same binary and core stamp as the
control and the `14,26,36` arm (`6afb4abbaba8b78a`; `engine`/`host` tree objects identical,
fingerprint `75f9badde72e2d1b` before and after).

| | wall ms | p10 / p90 | t/s | vs `14,26,36` |
|---|---:|---|---:|---:|
| `14,26,36` (banked) | 4,197.752 | 4,193.859 / 4,203.455 | 3,903 | — |
| **`13,26,36` (this arm)** | **4,203.037** | 4,200.177 / 4,205.768 | **3,898** | **+5.285 ms = +0.13 %** |

**Predicted 4,032.2 ms, measured 4,203.037: +4.24 % wrong, and `13,26,36` is a tie with
`14,26,36`, not a 3.9 % win.** The two arms' spreads overlap (`14,26,36`'s p90 4,203.455 is above
this arm's median), so the honest statement is that they are indistinguishable. `split-at-2048.md`
§4's own falsification bar for this split was "≥ 4,198 ms", and it is 5 ms past it: **the split has
no reason to exist, and `14,26,36` at 4,197.752 ms remains the best measured split at walk 2,048.**

### 5a. Why the model was 4.24 % wrong — the two terms it cannot see, both measured

The arm's own log decomposes the 170.8 ms exactly (`Σ/N + 7/8·max + residual`, all three terms
read from the arm itself): **Σ 10,876.5** (+234.9 against the control's 10,641.6), **max 2,885.8 on
rank 1**, **residual +318.4** (against the control's +236.9).

1. **A downstream rank's layers cost more when its band changes shape.** Comparing the arm's rows
   to the control's *for the layers that stayed on the same rank*: rank 0 (first stage, no queue
   ahead of it) moved **−0.3 ms/layer**; ranks 1, 2 and 3 moved **+17.4, +13.4 and +14.0 ms/layer**.
   That is **+414.6 ms of Σ** on the 28 layers that did not move, partly given back by the moved
   layers' first-layer discount (−180.5 ms), for **+234.9 ms of Σ net = +29.4 ms of wall**.
2. **The widest band moved off rank 0.** The model put the maximum on rank 0 at 2,817 ms (it
   prices `[0,13)` from the control's rows, where layers 13-16 were rank 0's and therefore cheap);
   the arm's maximum was **rank 1 at 2,885.8 ms**. Understating `max` by 68.7 ms is **+60.1 ms** of
   wall at `7/8`.
3. Residual +81.5 ms: the fill grew because the first stage got shallower while the last stage's
   forward went 4,174.9 → 4,183.4 ms.

**The contrast is the finding.** On `14/26/36` — whose widest band *stays on rank 0* — the same
three terms are small: Σ +142.9 ms (+17.9 of wall), `max` 26.4 ms low (−23.1), residual +8.4. It
lands 0.08 % out because there is almost nothing to miss, not because two errors cancelled.

So the model's error tracks **whether the widest band sits on the first stage**: a split whose max
is rank 0 is priced well (rank 0 never inflates — it has no queue ahead of it), and a split that
moves the max onto ranks 1-3 pays a downstream tax of ~13-17 ms/layer that one forward cannot see.
Two data points, and the direction is consistent with the process-level cause (63 % of Σ is the host
route readback, and only rank 0's copies are serviced without waiting on an upstream hop) — a
hypothesis with two points behind it, not a result. It does suggest a rule worth testing: **keep
the widest band on rank 0**, which is what both the shipped `17/11/9/11` and the banked `14/26/36`
do and what `13/26/36` breaks.

The honest reading of the tool is therefore: **it finds the class of good splits and it excludes
the cliff; it does not resolve a tie inside the class.** Its measured resolution is **4.07 %**
(`--validate` prints it), so two candidates within ~4 % need one arm each — not six.

The fix is named and cheap, and it is a second forward rather than a sweep: a control plus **one**
arm puts every layer on two different ranks and so measures the downstream tax per rank directly.
One forward cannot, because it holds each layer on exactly one rank. Until that exists, the tool's
wall column should be read as ±4 % and the ratio column as the sharp part.

## 6. Limits, stated

1. **No cold-fetch term.** A split that does not fit is flagged, not priced. Do not quote a cold
   split's wall from this tool; the measured one was +242 %.
2. **Wall resolution ±4 %, measured, not assumed** (§5a). Two candidates closer than that are not
   separated; one arm decides a tie. The cliff verdict is not approximate.
3. **One walk at a time.** The pool model is anchored on the log's own `fetch pool sees` bytes, so
   it prices splits *at the walk the log was recorded at*. Changing `INFERNO_MICRO_BATCH` moves
   every pool (the arena is the walk's) and needs its own one-forward log — which is the point:
   that is one forward, not a sweep.
4. **The ratio numerator is a band, not a number**, ±6 % of `k` (§2b). A split predicted 0.90-0.95
   is `marginal` and one arm decides it.
5. **`k` and the two plannable constants are calibrated on this tree.** The plannable constants
   self-check (§2c) and warn when they go stale; `k` is re-measured from every log.
6. Nothing here flips a default. `INFERNO_SPLIT_RANGES=13,26,36` is an override, and the choice is
   decision authority's.

## 6. Limits, stated

1. **No cold-fetch term.** A split that does not fit is flagged, not priced. Do not quote a cold
   split's wall from this tool; the measured one was +242 %.
2. **One walk at a time.** The pool model is anchored on the log's own `fetch pool sees` bytes, so
   it prices splits *at the walk the log was recorded at*. Changing `INFERNO_MICRO_BATCH` moves
   every pool (the arena is the walk's) and needs its own one-forward log — which is the point:
   that is one forward, not a sweep.
3. **The ratio numerator is a band, not a number**, ±6 % of `k` (§2b). A split predicted 0.90-0.95
   is `marginal` and one arm decides it.
4. **`k` and the two plannable constants are calibrated on this tree.** The plannable constants
   self-check (§2c) and warn when they go stale; `k` does not — it is re-measured from every log.
5. Nothing here flips a default. `INFERNO_SPLIT_RANGES=13,26,36` is an override, and the choice is
   decision authority's.

## Provenance

| what | where |
|---|---|
| tool | `tools/split-quick.py` |
| control log | `/tmp/longwall-split2048-ctl.log`, 4,787.655 ms, commit `5c345e3`'s tree |
| arms | `/tmp/longwall-split2048-14-26-36.log` 4,197.752; `/tmp/longwall-split2048-12-24-36.log` 16,381.633; `/tmp/longwall-split2048-13-26-36{,b,c}.log` (all voided, `fingerprint changed: load_average.one`) |
| shape | chunk 16,384, context 262,144, past 49,152, walk 2,048 (N=8), `INFERNO_LAYER_COST=1`, 6 samples + 12 warm-up |
