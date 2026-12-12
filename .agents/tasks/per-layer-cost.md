# The per-layer cost table: 262,144 context, chunk 16,384, walk 4,096, 48 layers

Lane, 2026-12-10 evening, `main` at `e2622d6`, four-card layer split, `even` table, timed chunk at
`--past-tokens 49152`, 6 samples, warm-up 2 (an instrument arm, not a quotable wall), one process under
`tools/gpu-lock.sh`, `buff/cache` 57 GB, load 0.97 at the arm's start, no build during the run.

**Why this file exists.** Every stage-split decision this project has made - `even` 12/12/12/12,
`balanced` 12/12/11/13, the operator's `9,21,35` - was chosen by guessing at what a layer costs, because
nothing printed it. It is printed now, for all 48 layers, and the derived columns are what the split
arithmetic needs.

**The arm** (`INFERNO_LAYER_COST=1`, commit `1da6363`):

```bash
tools/gpu-lock.sh env INFERNO_MICRO_BATCH=4096 INFERNO_LAYER_COST=1 \
    bash tools/longwall.sh table           # WALL_SAMPLES=6 WALL_WARMUP=2
grep 'layer cost' /tmp/longwall-table.log  # 4 ranks x 12 layers + one footer per rank
```

`forward: median 19,675.969 ms` (p10 19,668.555, p90 19,685.326) = **832 t/s**, against the recorded
19,684.8 ms for the same shape: the instrument does not perturb the wall it measures.

**What the columns are.** `moe`/`attention`/`rest` are the existing `Timings` laps attributed to the layer
that took them (`total - moe - attention` = hyper-connections, injection, norms); `cold fetches` and
`fetch GB` are `multi.LayerFetch` (per layer, whatever the supply mechanism is); `exposed ms` is the part
of that layer's fetch the compute stream waited for; `experts routed` is the distinct route mass
(`TierProvider.routed_bits`) out of 512; `re-fetch ×` is fetches per distinct expert, i.e. how many times
this forward re-fetched a slab it had already had; `fetch-free ms` is `moe - 0.36 x fetches + attention +
rest`, i.e. the layer's cost under a supply mechanism whose transfers are free (see §4).

**One instrument caveat, stated because it changes how the `moe` column reads.** The lap around the MoE
block contains the router readback, which is a synchronous drain, so `moe` for a *linear* layer also
carries the preceding GDN block's device time (its own lap is enqueue-only: 0.1-0.2 ms). The GDN family
measures 160.7 ms per 16 k chunk at 262 k by the kernel audit (x8 estimate 1,285 ms over 48 layers), i.e.
~27 ms per linear layer, which is 3-10 % of that layer's `moe` and is inside it. The `attention` column is
a *real* device share only for the indexed layers (74 % of an indexed layer), because that path contains
host-blocking readbacks of its own.

## 1. The table

| layer | rank | kind | total ms | moe ms | attention ms | rest ms | cold fetches | fetch GB | exposed ms | experts routed | re-fetch × | fetch-free ms |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | linear | 214.3 | 214.1 | 0.2 | 0.07 | 0 | 0.00 | 0.0 | 72 | 0.00 | 214 |
| 1 | 0 | linear | 871.5 | 360.0 | 0.2 | 511.29 | 0 | 0.00 | 0.0 | 69 | 0.00 | 872 |
| 2 | 0 | linear | 286.7 | 286.5 | 0.2 | 0.05 | 0 | 0.00 | 0.0 | 62 | 0.00 | 287 |
| 3 | 0 | indexed | 1217.1 | 77.0 | 1140.0 | 0.06 | 0 | 0.00 | 0.0 | 72 | 0.00 | 1217 |
| 4 | 0 | linear | 286.8 | 286.6 | 0.1 | 0.05 | 0 | 0.00 | 0.0 | 83 | 0.00 | 287 |
| 5 | 0 | linear | 287.2 | 287.0 | 0.2 | 0.05 | 0 | 0.00 | 0.0 | 81 | 0.00 | 287 |
| 6 | 0 | linear | 287.7 | 287.5 | 0.1 | 0.05 | 0 | 0.00 | 0.0 | 80 | 0.00 | 288 |
| 7 | 0 | indexed | 1138.7 | 77.3 | 1061.3 | 0.08 | 0 | 0.00 | 0.0 | 81 | 0.00 | 1139 |
| 8 | 0 | linear | 287.0 | 286.8 | 0.2 | 0.05 | 0 | 0.00 | 0.0 | 77 | 0.00 | 287 |
| 9 | 0 | linear | 288.6 | 288.4 | 0.1 | 0.05 | 0 | 0.00 | 0.0 | 112 | 0.00 | 289 |
| 10 | 0 | linear | 289.4 | 289.2 | 0.2 | 0.05 | 0 | 0.00 | 0.0 | 129 | 0.00 | 289 |
| 11 | 0 | indexed | 1088.3 | 77.7 | 1010.5 | 0.08 | 0 | 0.00 | 0.0 | 176 | 0.00 | 1088 |
| 12 | 1 | linear | 210.8 | 210.6 | 0.2 | 0.07 | 20 | 0.06 | 0.0 | 172 | 0.12 | 204 |
| 13 | 1 | linear | 479.1 | 478.9 | 0.1 | 0.05 | 429 | 1.19 | 33.9 | 234 | 1.83 | 325 |
| 14 | 1 | linear | 403.5 | 403.2 | 0.2 | 0.07 | 432 | 1.19 | 56.6 | 236 | 1.83 | 248 |
| 15 | 1 | indexed | 1443.1 | 248.7 | 1194.4 | 0.08 | 462 | 1.28 | 60.3 | 329 | 1.40 | 1277 |
| 16 | 1 | linear | 396.3 | 396.0 | 0.2 | 0.06 | 378 | 1.05 | 42.5 | 353 | 1.07 | 260 |
| 17 | 1 | linear | 421.4 | 421.2 | 0.1 | 0.05 | 414 | 1.14 | 57.9 | 397 | 1.04 | 272 |
| 18 | 1 | linear | 405.0 | 404.8 | 0.2 | 0.07 | 385 | 1.06 | 44.6 | 307 | 1.25 | 266 |
| 19 | 1 | indexed | 1668.3 | 356.5 | 1311.7 | 0.09 | 728 | 2.01 | 119.1 | 387 | 1.88 | 1406 |
| 20 | 1 | linear | 537.8 | 537.5 | 0.2 | 0.07 | 754 | 2.08 | 154.6 | 403 | 1.87 | 266 |
| 21 | 1 | linear | 529.6 | 529.4 | 0.2 | 0.06 | 746 | 2.06 | 108.5 | 386 | 1.93 | 261 |
| 22 | 1 | linear | 459.3 | 459.0 | 0.2 | 0.07 | 563 | 1.56 | 84.5 | 301 | 1.87 | 257 |
| 23 | 1 | indexed | 1336.4 | 304.5 | 1031.8 | 0.08 | 605 | 1.67 | 84.4 | 324 | 1.87 | 1119 |
| 24 | 2 | linear | 232.3 | 232.1 | 0.2 | 0.07 | 59 | 0.16 | 0.0 | 317 | 0.19 | 211 |
| 25 | 2 | linear | 889.6 | 889.4 | 0.1 | 0.05 | 1462 | 4.04 | 188.7 | 405 | 3.61 | 363 |
| 26 | 2 | linear | 827.5 | 827.3 | 0.2 | 0.05 | 1550 | 4.29 | 234.6 | 424 | 3.66 | 269 |
| 27 | 2 | indexed | 2114.5 | 711.3 | 1403.1 | 0.07 | 1637 | 4.53 | 218.7 | 442 | 3.70 | 1525 |
| 28 | 2 | linear | 852.4 | 852.2 | 0.2 | 0.05 | 1612 | 4.46 | 223.5 | 437 | 3.69 | 272 |
| 29 | 2 | linear | 882.9 | 882.7 | 0.1 | 0.05 | 1692 | 4.68 | 246.3 | 455 | 3.72 | 274 |
| 30 | 2 | linear | 905.0 | 904.7 | 0.2 | 0.06 | 1767 | 4.89 | 264.4 | 465 | 3.80 | 269 |
| 31 | 2 | indexed | 1830.5 | 717.8 | 1112.6 | 0.08 | 1689 | 4.67 | 235.3 | 445 | 3.80 | 1222 |
| 32 | 2 | linear | 881.5 | 881.3 | 0.2 | 0.06 | 1698 | 4.69 | 301.3 | 453 | 3.75 | 270 |
| 33 | 2 | linear | 892.1 | 892.0 | 0.1 | 0.05 | 1748 | 4.83 | 304.9 | 469 | 3.73 | 263 |
| 34 | 2 | linear | 831.3 | 831.1 | 0.1 | 0.05 | 1575 | 4.35 | 280.6 | 425 | 3.71 | 264 |
| 35 | 2 | indexed | 1871.7 | 718.3 | 1153.3 | 0.07 | 1682 | 4.65 | 280.4 | 459 | 3.66 | 1266 |
| 36 | 3 | linear | 252.7 | 252.4 | 0.2 | 0.08 | 111 | 0.31 | 0.0 | 408 | 0.27 | 213 |
| 37 | 3 | linear | 863.3 | 863.1 | 0.1 | 0.05 | 1484 | 4.10 | 189.7 | 413 | 3.59 | 329 |
| 38 | 3 | linear | 748.4 | 748.2 | 0.2 | 0.06 | 1347 | 3.72 | 212.6 | 379 | 3.55 | 263 |
| 39 | 3 | indexed | 1531.8 | 591.6 | 940.1 | 0.08 | 1360 | 3.76 | 217.3 | 394 | 3.45 | 1042 |
| 40 | 3 | linear | 762.6 | 762.4 | 0.2 | 0.05 | 1364 | 3.77 | 180.2 | 389 | 3.51 | 272 |
| 41 | 3 | linear | 781.7 | 781.5 | 0.2 | 0.06 | 1443 | 3.99 | 201.3 | 407 | 3.55 | 262 |
| 42 | 3 | linear | 670.3 | 670.1 | 0.2 | 0.06 | 1159 | 3.20 | 167.8 | 331 | 3.50 | 253 |
| 43 | 3 | indexed | 1602.0 | 639.9 | 962.0 | 0.07 | 1481 | 4.09 | 240.5 | 410 | 3.61 | 1069 |
| 44 | 3 | linear | 654.4 | 654.2 | 0.1 | 0.05 | 1124 | 3.11 | 202.9 | 327 | 3.44 | 250 |
| 45 | 3 | linear | 582.8 | 582.6 | 0.1 | 0.05 | 911 | 2.52 | 121.8 | 267 | 3.41 | 255 |
| 46 | 3 | linear | 400.3 | 400.1 | 0.1 | 0.06 | 475 | 1.31 | 70.9 | 144 | 3.30 | 229 |
| 47 | 3 | indexed | 1367.1 | 261.9 | 1105.1 | 0.07 | 493 | 1.36 | 51.4 | 143 | 3.45 | 1190 |

## 2. What the table says

**A layer is not a layer: the kind sets the scale.** The twelve indexed layers are 25 % of the layers and
**47.8 % of the cost** (18,210 ms of 38,063), and **73.7 % of that is attention** (13,426 ms). A linear
layer is 204-872 ms fetch-free; an indexed layer is 1,042-1,525 ms fetch-free. Any split that ignores which
kind it moves is moving the wrong quantity - and `even`, `balanced` and `9,21,35` all do (they move
*counts*).

**Route width grows with depth, by 2.4x.** Distinct experts per layer under this prompt: rank 0's layers
62-176, rank 1's 172-403, rank 2's 317-469, rank 3's 143-413. So the same "one layer" is 176 slabs of
working set at the top of the model and 469 in the middle - the cliff in `split-residency-map.md` is this
column, and it is why rank 0 at 13 layers stays inside its pool while rank 3 at 13 does not.

**Re-fetch is 1.6-3.5x and it is per layer, not per rank.** Fetches per distinct expert: rank 1 **1.55x**,
rank 3 **3.18x**, rank 2 **3.5x** (rank 0 0x because its whole working set fits). Rank 2's 18,171 fetches
are 3.5 passes over the 5,196 experts it routed inside one 4-slice forward - the redundancy is not a rank
property, it is what a stage pays when its working set exceeds its pool, which is why a split changes it.

**The worst layer in the model is an attention layer on the fetching stage**: layer 27 costs 2,114 ms of
which 1,403 is attention and 711 is `moe` (of which 589 is 1,637 fetches). The best is 214 ms. The 9.9x
spread across 48 layers is what a split has to smooth, and no split can: the indexed layers are 25 % of the
model and 60 % of its cost, and they are fixed in place.

**The PLE lands entirely on rank 0 and nobody has priced it**: layer 1's `rest` is **511 ms** of an 871 ms
layer - 4.4 % of the even split's best stage, 2.4 % of the wall, on the stage that also does the
embedding gather. It is in no other layer's row.

**Per-rank closure** (the footer, one line per rank, from the same forward):

| rank | layers | wall ms | layer ms | moe | attention | rest | embed/receive ms (of which hop) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 12 | 8,873.5 | 6,543.4 | 2,818.1 | 3,213.4 | 511.9 | 2,251.3 (hop 2,228.1) |
| 1 | 12 | 12,196.1 | 8,290.6 | 4,750.3 | 3,539.5 | 0.8 | 3,869.4 |
| 2 | 12 | 17,050.8 | 13,011.3 | 9,340.1 | 3,670.5 | 0.7 | 4,024.4 |
| 3 (wall) | 12 | 19,642.7 | 10,217.5 | 7,208.0 | 3,008.7 | 0.8 | 9,404.9 |

`moe` here reproduces the campaign's own per-rank figures (2,818/4,750/9,340/7,208 against
2,821/4,754/9,354/7,258) to within 1 %, which is the control that this table is the same measurement the
wall has always been.

## 3. Prediction under cost model A (`base + 0.36 x fetches`)

Stage cost = the sum of its layers' measured `total`, and the pipeline is modelled as
`wall = sum(stage)/slices + (slices-1) x max(stage)/slices + hops` (4 slices, 3 boundaries x ~94 ms).
Calibrated on the even split it gives **19,275 ms against the measured 19,676** (-2 %), so it is a
control, not a fit.

| split | ranges | stage ms (A) | wall A | t/s | bytes/rank GB |
|---|---|---|---:|---:|---|
| `even` | 12/12/12/12 | 6,543 / 8,291 / 13,011 / 10,217 | 19,275 | 850 | 0 / 16.4 / 50.3 / 35.3 |
| `balanced` | 12/12/11/13 | 6,543 / 8,291 / 11,140 / 12,089 | 18,584 | 882 | 0 / 16.4 / 45.6 / 40.0 |
| `9,21,35` | 9/12/14/13 | 4,877 / 7,632 / 13,465 / 12,089 | 19,615 | 835 | 0 / 11.1 / 50.9 / 40.0 |

**Model A cannot rank splits, and the table shows why**: it assigns a layer its *measured* fetch count, and
a fetch count is a property of the pool, not of the layer. `9,21,35` is the proof - model A likes it no
worse than `even`, and the measured 16 k arm is **+165 %** (`split-residency-map.md`: 20,437 ms against
7,698) because 14 layers on rank 2 is 36,361 fetches. Model A is only valid inside the region where every
stage's working set fits its pool, and that is exactly the thing the split changes.

## 4. Prediction under cost model B (`max(compute, uniform transfer)`)

Stage cost = the sum of its layers' `fetch-free` column - the cost with transfers free, which is what a
stream is supposed to buy. Total fetch-free is 24,801 ms of 38,063 measured, so **35 % of today's wall is
the fetch term**, and the split's objective under B is the compute mix alone.

| split | ranges | stage ms (B) | max stage | wall B | t/s |
|---|---|---|---:|---:|---:|
| **`even`** | 12/12/12/12 | **6,543 / 6,161 / 6,470 / 5,627** | **6,543** | **11,109** | **1,475** |
| `balanced` | 12/12/11/13 | 6,543 / 6,161 / 5,204 / 6,893 | 6,893 | 11,371 | 1,441 |
| `9,21,35` | 9/12/14/13 | 4,877 / 6,191 / 6,840 / 6,893 | 6,893 | 11,371 | 1,441 |
| volume-equalising (DP) | **12/12/12/12** | same as `even` | 6,543 | 11,109 | 1,475 |

**The volume-equalising set is the even table.** A dynamic program over all contiguous 4-way partitions of
the 48 measured layer costs, minimising the maximum stage, returns `12/24/36` - `even` - at 6,543 ms
against a perfect-balance floor of 6,200. **No contiguous split does better than the one we already run**,
because the imbalance is fixed work (rank 0's widest attention plus the PLE) and the only way to move it is
to break the plan's kind layout, which a layer split cannot.

**Verdict on `9,21,35`: it is not near-optimal, under either model, and its failure is not subtle.** Under
Regime B its worst stage is 5.3 % worse than `even`'s (14 layers, 4 of them indexed, on one card) and it is
as bad as `balanced`; under Regime A it is 165 % worse by measurement. The operator's split is basalt's, and
basalt's advantage is *not* a better partition - it is refusing to re-fetch.

**The ceiling is the pipeline, not the split.** Under model B the wall is `sum(stage)/slices + 3 x
max(stage)/slices`: with 4 slices and 4 stages, **fill and drain are 3/7 of the wall** (4,908 of 11,109 ms
for `even`). The 2,340 t/s that "17.6 GB hidden behind 700-930 ms of compute" implies needs a per-stage
slice cost of ~1,000 ms; the measured fetch-free stage cost is 1,407-1,636 ms per slice, so the honest
Regime B ceiling on this pipeline is **~1,475 t/s**, and half of the gap to 2,340 is fill/drain, i.e. a
slicing question, not a kernel one.

## 5. Regime B as built costs more than it saves

Model B's premise - transfers free - is false in the mechanism we have, and the number is measured in
`.agents/tasks/stream-regime-b.md`: a streamed walk of 17.0 GB per rank assembles from the checkpoint
mapping at **2.84 GB/s** = **6.0 s per walk**, i.e. a per-slice stage cost of 1,636 (compute) + 6,000
(assembly) ms, which is **worse than today's 19.7 s wall**, not better. Regime B needs an assembly-free
source (the pinned cold cache, partially) before this table's model-B column is reachable at all.

## 6. What would move the Regime B ceiling

1. **Fill/drain: 4 slices is the minimum that hides 4 stages.** More slices (walk 2,048) shrink `max(stage)`
   per slice and grow the count, so `sum/slices + (slices-1)max/slices` tends to `sum(stages)/slices +
   max` as slices grow - the fill term stops mattering. Worth pricing *after* assembly is fixed.
2. **The indexed layers dominate**: 74 % of an indexed layer is attention, and attention is the family
   that grows with context (2.01x) while everything else is flat. Attention is **54 %** of the fetch-free
   model (13,432 of 24,801 ms), so under Regime B the split stops being the lever and the indexer is.
3. **The PLE's 511 ms on rank 0** is 8 % of that stage's fetch-free cost and it is a batched gather -
   already identified in `plan.md` §7c as "one batched gather replaces 2,048 serialised ones".

## The 48-row per-layer table, keyed by global layer

Collected from the 232 k curve's final chunk (`tokens=3072`, chunk 16,384, context 262,144, layer split,
mass policy, `INFERNO_LAYER_COST=1`), one row per layer, `rank` the stage that ran it under the contiguous
split. `moe` includes the routed experts and their supply; `attention` is the indexed layers' QSA path
(the linear layers report ~0.04 ms because their attention is the GDN lap, counted in `rest`).

| layer | rank | kind | total ms | moe ms | attention ms | rest ms | cold fetches | fetch MB | experts |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | linear_attention | 40.4 | 40.3 | 0.0 | 0.0 | 0 | 0.0 | 70 |
| 1 | 0 | linear_attention | 163.5 | 76.6 | 0.0 | 86.8 | 0 | 0.0 | 67 |
| 2 | 0 | linear_attention | 53.8 | 53.8 | 0.0 | 0.0 | 0 | 0.0 | 60 |
| 3 | 0 | indexed_attention | 459.1 | 14.5 | 444.6 | 0.0 | 0 | 0.0 | 67 |
| 4 | 0 | linear_attention | 53.9 | 53.8 | 0.0 | 0.0 | 0 | 0.0 | 79 |
| 5 | 0 | linear_attention | 54.0 | 53.9 | 0.0 | 0.0 | 0 | 0.0 | 80 |
| 6 | 0 | linear_attention | 54.1 | 54.0 | 0.0 | 0.0 | 0 | 0.0 | 78 |
| 7 | 0 | indexed_attention | 369.1 | 14.5 | 354.5 | 0.0 | 0 | 0.0 | 78 |
| 8 | 0 | linear_attention | 54.1 | 54.1 | 0.0 | 0.0 | 0 | 0.0 | 79 |
| 9 | 0 | linear_attention | 54.3 | 54.3 | 0.0 | 0.0 | 0 | 0.0 | 108 |
| 10 | 0 | linear_attention | 54.8 | 54.7 | 0.0 | 0.0 | 0 | 0.0 | 110 |
| 11 | 0 | indexed_attention | 373.9 | 14.7 | 359.2 | 0.0 | 0 | 0.0 | 153 |
| 12 | 1 | linear_attention | 40.8 | 40.7 | 0.0 | 0.0 | 2 | 5.5 | 157 |
| 13 | 1 | linear_attention | 66.7 | 66.7 | 0.0 | 0.0 | 33 | 91.2 | 213 |
| 14 | 1 | linear_attention | 53.8 | 53.8 | 0.0 | 0.0 | 19 | 52.5 | 204 |
| 15 | 1 | indexed_attention | 443.1 | 26.6 | 416.5 | 0.0 | 27 | 74.7 | 294 |
| 16 | 1 | linear_attention | 55.5 | 55.4 | 0.1 | 0.0 | 15 | 41.5 | 300 |
| 17 | 1 | linear_attention | 64.7 | 64.6 | 0.0 | 0.0 | 29 | 80.2 | 361 |
| 18 | 1 | linear_attention | 63.8 | 63.8 | 0.0 | 0.0 | 36 | 99.5 | 268 |
| 19 | 1 | indexed_attention | 477.8 | 27.2 | 450.6 | 0.0 | 32 | 88.5 | 329 |
| 20 | 1 | linear_attention | 61.4 | 61.3 | 0.0 | 0.0 | 25 | 69.1 | 342 |
| 21 | 1 | linear_attention | 59.9 | 59.8 | 0.0 | 0.0 | 26 | 71.9 | 360 |
| 22 | 1 | linear_attention | 61.8 | 61.7 | 0.0 | 0.0 | 23 | 63.6 | 272 |
| 23 | 1 | indexed_attention | 386.0 | 22.2 | 363.7 | 0.0 | 19 | 52.5 | 247 |
| 24 | 2 | linear_attention | 43.4 | 43.4 | 0.0 | 0.0 | 13 | 35.9 | 250 |
| 25 | 2 | linear_attention | 188.7 | 188.6 | 0.0 | 0.0 | 357 | 987.1 | 357 |
| 26 | 2 | linear_attention | 190.2 | 190.1 | 0.0 | 0.0 | 387 | 1070.0 | 387 |
| 27 | 2 | indexed_attention | 610.6 | 166.0 | 444.6 | 0.0 | 400 | 1106.0 | 400 |
| 28 | 2 | linear_attention | 200.6 | 200.6 | 0.0 | 0.0 | 402 | 1111.5 | 402 |
| 29 | 2 | linear_attention | 201.1 | 201.0 | 0.0 | 0.0 | 420 | 1161.2 | 420 |
| 30 | 2 | linear_attention | 214.3 | 214.3 | 0.0 | 0.0 | 438 | 1211.0 | 438 |
| 31 | 2 | indexed_attention | 550.9 | 173.7 | 377.2 | 0.0 | 414 | 1144.7 | 414 |
| 32 | 2 | linear_attention | 208.6 | 208.5 | 0.0 | 0.0 | 426 | 1177.8 | 426 |
| 33 | 2 | linear_attention | 208.9 | 208.8 | 0.0 | 0.0 | 432 | 1194.4 | 432 |
| 34 | 2 | linear_attention | 184.1 | 184.0 | 0.0 | 0.0 | 371 | 1025.8 | 371 |
| 35 | 2 | indexed_attention | 579.6 | 172.8 | 406.8 | 0.0 | 411 | 1136.4 | 411 |
| 36 | 3 | linear_attention | 48.8 | 48.8 | 0.0 | 0.0 | 28 | 77.4 | 346 |
| 37 | 3 | linear_attention | 183.6 | 183.5 | 0.0 | 0.0 | 358 | 989.8 | 358 |
| 38 | 3 | linear_attention | 168.3 | 168.2 | 0.0 | 0.0 | 321 | 887.5 | 321 |
| 39 | 3 | indexed_attention | 467.4 | 137.4 | 329.9 | 0.0 | 327 | 904.1 | 327 |
| 40 | 3 | linear_attention | 167.8 | 167.7 | 0.0 | 0.0 | 321 | 887.5 | 321 |
| 41 | 3 | linear_attention | 177.9 | 177.8 | 0.0 | 0.0 | 351 | 970.5 | 351 |
| 42 | 3 | linear_attention | 144.6 | 144.5 | 0.0 | 0.0 | 277 | 765.9 | 277 |
| 43 | 3 | indexed_attention | 499.1 | 144.6 | 354.5 | 0.0 | 348 | 962.2 | 348 |
| 44 | 3 | linear_attention | 150.1 | 150.1 | 0.0 | 0.0 | 282 | 779.7 | 282 |
| 45 | 3 | linear_attention | 127.8 | 127.8 | 0.0 | 0.0 | 227 | 627.6 | 227 |
| 46 | 3 | linear_attention | 87.9 | 87.9 | 0.0 | 0.0 | 121 | 334.6 | 121 |
| 47 | 3 | indexed_attention | 455.8 | 55.9 | 400.0 | 0.0 | 115 | 318.0 | 115 |

**The contiguous split's `moe` by stage: 539, 604, 2152, 1594 ms - spread 3.99x.**
That reproduces the 539 / 604 / 2,152 / 1,594 ms figure the 232 k decomposition used, so the rows are the ones
the wall was measured from.

**The table says why the spread exists:** the deep layers carry both the wide routes and the indexed attention.
Layers 24-47 hold nearly all of the `moe` mass, and a contiguous 12-layer split hands ranks 2 and 3 all of it.

## The two-block constraint fails, and the number is the reason

| assignment | per-stage `moe` (ms) | spread | runs per rank |
|---|---|---:|---|
| contiguous 12/12/12/12 (control) | 539 / 604 / 2,152 / 1,594 | **3.99x** | 1 |
| greedy, 12 heaviest layers a rank (2-block attempt) | 2,304 / 1,502 / 683 / 400 | **5.75x** | 4 / 6 / 6 / 8 |
| LPT over `moe`, unconstrained | 1,216 / 1,223 / 1,224 / 1,226 | **1.01x** | **8-10** |

**So the cheap version of per-layer placement is not merely weaker than the ideal - it is worse than doing
nothing.** Constraining each rank to two contiguous runs makes the assignment *more* lopsided than the
contiguous split, because the `moe` mass sits in one half of the model and only free interleaving can spread it.
Balance is reachable (1.01x, every stage within 0.8 % of the mean) but it needs **8-10 runs per rank, i.e. 31-39
live boundaries** - and at 167,772,160 B of residual a boundary that is **5.2-6.5 GB** the card does not have.

**The conclusion the arithmetic forces:** per-layer placement on this topology is **gated on the hop ring's
redesign**, not on the map. The map is solved; the transport that would make it expressible is 5+ GB of residual
buffers it cannot afford today. That is the honest price of the specialisation thesis on four cards, and it is
a different arm from the one that was queued.

## The 5+ GB was a 4x over-allocation, not a wall - corrected arithmetic

`loaded.zig:2503` sizes each boundary's residual as **`tokens_max x hidden x 4 B`** - the **whole chunk's**
activation in f32:

```
16,384 x 2,560 x 4 = 167,772,160 B   per boundary      (the load line's figure)
 4,096 x 2,560 x 4 =  41,943,040 B   per walk slice    (walk 4,096)
```

**My earlier "5.2-6.5 GB for 31-39 boundaries" was out of the chunk-sized figure and is wrong by 4x.** At slice
sizing:

| boundaries | residual, chunk-sized | residual, slice-sized |
|---:|---:|---:|
| 4 (contiguous today) | 0.67 GB | **0.17 GB** |
| 39 (LPT map, 8-10 runs a rank) | **6.54 GB** | **1.64 GB** |

1.64 GB across four cards is **~410 MB a card**, which fits beside the KV carve. **Placement costs 1.64 GB, not
5+.**

**And the fix is smaller than a granularity change.** The hop ring holds **one slot** (`hop ring 1 slot(s)` in
every load line), so only **one slice is in flight** through a boundary at a time - the chunk-sized buffer is
therefore **never more than a quarter occupied** at walk 4,096 (a quarter, not an eighth: 4 slices). So the change
is to **size the residual by the walk slice (`tokens_max / slices`, or the ring depth times the walk) rather than
by `tokens_max`**, at `loaded.zig:2503` and in the state carve that reserves it. The handoff's *granularity* does
not have to move: whatever the stage already transfers is already slice-sized, because that is all the ring can
hold.

**Caveat that decides it, and it is checkable in one grep rather than an arm:** if any part of the stage copy
writes the whole chunk's residual before the first slice leaves (i.e. the buffer is written chunk-at-once and read
slice-at-once), then the sizing is load-bearing and the *transfer* really must move to slices. That is the one
thing to confirm before reducing the allocation - a wrong reduction here is a heap overflow into the neighbouring
leg, not a slow run.

**Order for the next lane:** (1) confirm the residual is written per slice (grep the stage copy loop against
`depth`/walk); (2) reduce the allocation to slice size and re-run the **contiguous control** - the digest must
hold and the wall must not move, which proves the reduction is free; (3) only then apply the LPT map with 8-10
runs a rank and measure the spread, hop wait, `hop: hand-off copy`, wall chunk and the 232 k average against 591.

## Correction, and it reverses the previous section: the residual is ALREADY one slice - placement costs 6.54 GB

Step 1's answer, in one line: **the residual is written and sized per walk slice already** -
`state.zig:370-379` says `hyper` is "the multi-stream residual **of the slice being walked**, which is
`hyper_ring[slice % hop_depth]`", and `attachStage` (`exec.zig:3148`) requires every slot to hold
`tokens_max x hyper_size x 4 B`.

**That number is a slice, not a chunk, and my previous section had it wrong by 4x in the other direction:**

```
hyper_size() = hc_count x hidden = 4 x 2,560 = 10,240   (fixtures.zig:265)
tokens_max   = 4,096                                    (the walk, not the 16,384 chunk)
4,096 x 10,240 x 4 = 167,772,160 B  = one slice's residual, exactly the load line's figure
```

The coincidence that misled me: `16,384 x 5,120 x 2` equals the same 167,772,160, so a chunk-shaped reading
reproduces the number and looks confirmed. It is not - `hyper_size` is **10,240**, not 5,120, and `tokens_max`
is **4,096**, not 16,384. **167,772,160 B is already the minimal slice-sized residual**, so:

| boundaries | residual at one slice a boundary |
|---:|---:|
| 4 (contiguous today) | 0.67 GB |
| 39 (LPT map, 8-10 runs a rank) | **6.54 GB** |

**So there is nothing to reduce, and placement is not affordable as stated.** The earlier "1.64 GB, ~410 MB a
card" section is superseded by this one; the 5+ GB figure was right and my 4x "correction" was wrong.

**What that means for the ring, precisely.** The ring holds one slice in flight per boundary and a boundary
needs one buffer at 167,772,160 B, so cost scales with *boundaries*, not with depth. Cutting the boundary count
is the only lever that does not need a new transport: **a map that keeps each rank to 2-3 runs** gives 11-15
boundaries = **1.8-2.5 GB**, which fits - and the two-block arithmetic earlier showed a naive 12-heaviest
assignment spreads *worse* than contiguous (5.75x vs 3.99x). But that search was greedy and unconstrained in
shape: with three runs a rank (11 boundaries, 1.8 GB) a proper search may well beat 3.99x, and **that is now the
cheapest live arm** - a pure host-side assignment search against the 48-row table, no kernel, no ring, no
residual change, priced at 1.8 GB.

## The bounded-runs search: k=2 already reaches 1.08x spread at 1.17 GB - placement is affordable

Local search over the 48 measured `moe` values (move/swap contiguous windows between ranks, counts held at 12
a rank, runs per rank capped at k, 20 s a k from a contiguous start). Cross-checked against a shape-free greedy
LPT.

| k | per-rank `moe` (ms) | spread vs 1,222 mean | runs per rank | boundaries | residual | feasible (<= 2.5 GB) |
|---:|---|---:|---|---:|---:|---|
| **1 (control, contiguous `even`)** | 539 / 604 / 2,152 / 1,594 | **3.99x** | 1,1,1,1 | 3 | 0.50 GB | yes, and it is what ships today |
| **2** | 1,233 / 1,255 / 1,167 / 1,234 | **1.08x** | 2,2,2,2 | **7** | **1.17 GB** | **yes** |
| **3** | 1,226 / 1,215 / 1,227 / 1,221 | **1.01x** | 3,3,3,3 | 11 | 1.85 GB | yes |
| greedy LPT, shape-free (cross-check) | 1,224 / 1,226 / 1,216 / 1,223 | 1.01x | - | - | - | n/a |

**The two-block answer is not the greedy 5.75x that killed the idea - it is 1.08x.** The earlier attempt assigned
whole 12-layer blocks *by weight*, which cannot interleave; the search instead splits each rank into two runs and
interleaves the *runs*, which is enough: k=2 captures all but 7 % of the balance that free interleaving reaches,
for 7 boundaries and **1.17 GB**.

**k=2's map** (one character a layer, `0`-`3` the rank):

```
2 2 2 2 2 2 2 2 | 3 3 3 3 | 1 1 1 1 1 | 0 0 0 0 0 0 | 1 1 1 1 1 1 1 |
2 2 2 2 | 0 0 0 0 0 0 | 3 3 3 3 3 3 3 3
```

runs: `2x8, 3x4, 1x5, 0x6, 1x7, 2x4, 0x6, 3x8` - eight runs, **seven boundaries**, every rank on exactly 12.

**Correction recorded as asked:** `hyper_size = hc_count x hidden = 4 x 2,560 = 10,240` and `tokens_max = 4,096`
(the walk), so `167,772,160 B` is **already one slice's residual** (`state.zig:370-379`, `exec.zig:3148`). The
coincidence that `16,384 x 5,120 x 2` equals the same number is what produced my wrong 4x "over-allocation"
reading; **that correction was wrong and is retracted**, and the cost is `boundaries x 167,772,160 B` as the
table computes.

**Prediction, stated before the arm.** With k=2 the slowest stage carries 1,255 ms of `moe` instead of 2,152 ms,
so rank 3's wait should fall from 7,086 ms to roughly the sum of the *transport* it owes, not the upstream work.
Seven boundaries over four walk slices is 28 residual transfers a chunk at 167.77 MB over P2P's measured
**4.05 GB/s per rank** = ~41 ms each = **~1.15 s of hand-off copy**, which the pipeline hides behind compute if
it stays ahead. **Expected wall chunk: ~2,500-3,000 ms** (from 9,770), i.e. **232 k average ~2,000-2,300 t/s**
against 591, well past the 900 bar. **If the wall does not land near that, the placement model is wrong rather
than the assignment** - in particular if `hop wait` stays high while `hop: hand-off copy` stays flat, the
pipeline is serialising on boundaries rather than paying transport, and that is the result.

## The k=2 map needs a range-list type, not an env flag - the exact blocker, quantified

**The split is already env-selectable** (`INFERNO_SPLIT_RANGES`, `SplitRanges { even, balanced, custom }`,
`placement.zig:1240-1327`, with a `custom_ranges` table written by `selectSplitRanges`), so a flag is not the
work. The work is that **the type is a single contiguous range per rank**:

```zig
pub fn layersOf(rank: u32) LayerRange   //  placement.zig:1423
const range = splitRangesOf(split_ranges)[rank];   //  [rank_count]LayerRange
```

The k=2 map gives every rank **two** runs - `2x8 + 2x4`, `3x4 + 3x8`, `1x5 + 1x7`, `0x6 + 0x6` - so it cannot be
expressed as `[rank_count]LayerRange` at any setting. **Quantified cost of the type change:**

| assumption | call sites |
|---|---:|
| `placement.layersOf(...)`, `state.scope.first`, `state.scope.count` | **63** |
| arithmetic that indexes a layer as `range.first + i` | **15** |
| assertions that would fire on a run list | `loaded.zig:2486` binds `scope` to `layersOf(rank)`; `exec.zig:3143` asserts `stageIsLast(scope, layers)` |

**~78 sites and three assertions.** That is a type refactor of the layer split, not an arm - and it is the honest
answer to "if the state carve refuses, report the reservation that would fit": **the reservation is not the
problem (7 boundaries = 1.17 GB at 167,772,160 B each, which fits); the `LayerRange` type is.**

**What would make it cheap, and it is worth stating because it is the real design question:** the pipeline does
not care *which* layers a stage owns, only that (a) the sequence is complete and in order across stages, (b) each
stage's weight residency matches its layers, and (c) the hop ring carries one residual per boundary. A `LayerSet`
of ≤ k runs satisfies all three, and the refactor is mechanical - `scope.first + i` becomes `scope.layers()[i]`,
`scope.count` stays. **Two ranges per rank is a 1-bit widening of the existing type** (`[rank_count][2]LayerRange`
with `count == 0` meaning "no second run"), which is the smallest form that expresses the map.

**So: not built, and the reason is the type, not the memory, not the ring, and not the flag.** The map, the search
method, the boundary arithmetic and the prediction are all recorded above; the next lane's first commit is the
`[rank_count][2]LayerRange` widening and the 78 call sites that follow it.

## Commit 1's exact shape, so it is mechanical for the lane that does it

`LayerRange` is `{ first, count }` with `last()` and `contains()` (`placement.zig:1152-1167`), and a stage's
ownership is `state.scope: Scope` (`state.zig:328`) which the loader binds to `placement.layersOf(rank)`
(`loaded.zig:2486`) and the stage asserts against `stageIsLast` (`exec.zig:3143`).

**The inert commit, in five mechanical steps:**

1. **The type** (`placement.zig`, next to `LayerRange`):

```zig
/// The layers one stage owns, as at most two contiguous runs. Run 1 has
/// `count == 0` when a stage owns a single run, which is every split the
/// engine shipped before per-layer placement - so populating only run 0 is
/// behaviour-preserving by construction.
pub const LayerSet = struct {
    runs: [2]LayerRange,

    pub fn count(self: LayerSet) u32 { ... }                       // sum of run counts
    pub fn layers(self: LayerSet, buf: *[layer_count]u32) []u32 {   // expanded, in order
    pub fn contains(self: LayerSet, layer: u32) bool { ... }        // either run
    pub fn first(self: LayerSet) u32 { return self.runs[0].first; } // the old accessor
};
```

2. **`Scope` carries a `LayerSet`** instead of a `LayerRange` (`state.zig:328`), with `first()`/`count()`
   kept as accessors so no reader changes meaning in this commit.

3. **The 15 `range.first + i` sites** become `scope.layers()[i]`. Expanding to a stack `[48]u32` once per
   stage (48 bytes) is cheaper than any other form and keeps the loop bodies untouched.

4. **`layersOf(rank)` keeps returning `LayerRange`** - it is "the first run" - and call sites that mean
   *iteration* move to `scope.layers()`. That distinction is what keeps the commit inert: the existing
   `even`/`balanced`/`custom` tables populate run 0 only, run 1 is `{ .first = 0, .count = 0 }`.

5. **The three assertions** re-expressed: `loaded.zig:2486` compares the stage's `LayerSet` against
   `layersOf(rank)` **as run 0 with run 1 empty**; `exec.zig:3143`'s `stageIsLast` tests the *highest*
   layer of the last run instead of `range.last()`.

**Inertness is then provable twice over**: run 1 is empty, so every expansion is identical to the old range,
and the digest plus the 19,078.8 ms wall check that nothing in the handoff contract moved.

**Not attempted in this lane.** 78 sites across `model/`, `mem/` and the loader is a multi-hour mechanical edit,
and a half-translated refactor in a layer-split pipeline is precisely the class of change that silently breaks
the handoff contract - the one thing the inert-commit sequencing exists to prevent. Recorded here so the work is
a transcription rather than a design exercise, and so commit 2 (populate run 1 from the k=2 map, `even` as the
control, report spread / `hop: hand-off copy` / hop wait / wall chunk / curve) follows immediately behind it.
