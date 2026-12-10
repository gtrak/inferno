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
