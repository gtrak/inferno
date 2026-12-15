# The route readback is backpressure, not overhead: the host is blocked 63 % of the wall while the device is busy 98.8 % of the compute

Measured 2026-12-15 15:42-15:52 on `f2976ea` (hyper single-term, router bf16, MoE token
fragment, the shipped shape). One engine at a time through `tools/gpu-lock.sh`, layer-split
`17/11/9/11`, chunk 16,384, context 262,144, past 49,152, walk 2,048 (N=8, the day's optimum),
`INFERNO_EVICT_POLICY=mass INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=6`,
6 samples + 3 warm-up, `buff/cache` 58,655 MB (Cached), load 1.91 1.80 1.38 at start.

**The run is VOID** (`outcome=void code=fingerprint-changed: load_average.one 2.840 -> 2.240`),
so **no wall is quoted from it**. Everything below is a ratio *inside one forward* — copy against
wait, and device time against the same rank's own wall — which the void does not touch. The control
wall for the shape remains the walk-depth lane's reported **4,805.787 ms** on `2ca4a09`. For what
it is worth as a voided cross-check, the arm's own six samples were 4,785.67-4,789.04 (median
4,786.68), which is `f2976ea`'s −0.45 % GDN change applied to that control (predicted 4,784.2) to
+0.05 %; it is recorded, not quoted.

## 1. The split: 2 µs of copy and 17,598 µs of wait

Rank 0, the forward the instrument recorded (16,384 tokens, 8 slices, 136 route readbacks):

| copy site | copies | KiB | a copy | copy | wait |
|---|---:|---:|---:|---:|---:|
| `route_ids` | 136 | 10,880 | **17,600 µs** | **2 µs** | **17,598 µs** |
| `route_pairs` (one launch later) | 136 | 21,760 | 29 µs | 2 µs | 26 µs |
| `grouped_schedule` | 136 | 33,320 | 41 µs | 2 µs | 38 µs |
| `finite_mask_read` | 8 | 0 | 7,992 µs | 2 µs | 7,989 µs |

`route readback 2,394,122 us per forward over 136 copies (17,603 us each, 140,830 us/layer over
this rank's 17 layers x 8 slices: 2 copy + 17,598 wait), moe lap 2,560,148 us, 440 host copy
barriers`. All host copies blocked **2,481.3 ms of a 3,828.5 ms rank-0 forward (64.8 %)**;
`route_ids` is 2,394.1 of that 2,481.3 (96.5 %).

## 2. What the wait waits on: the device's own queue, not the transfer and not the peer hop

Three measurements, one forward, one run:

1. **The transfer is 0.01 % of the wait.** 2 µs to submit an 80 KiB D2H.
2. **The queue is empty when the wait returns.** `route_pairs` and `grouped_schedule` are the same
   size class, issued one launch later *on the same stream*, and land in 26-38 µs. If the wait were
   host-side cost they would pay it too; they cannot, because the stream has nothing left queued.
3. **The device is executing during the wait.** `INFERNO_LAYER_FAMILY=1` sums each launch's event
   pair = that kernel's device time, and "excludes everything the host waits for: the tier's exposed
   fetch, the route readback, the hop" (`hw/kernel_family.zig`). Same forward:

| rank | host wall | hop | compute (wall − hop) | device | device/compute | host + copies | route readback | `moe work` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3,828.54 | 82.55 | 3,745.99 | **3,702.56** | **98.8 %** | **43.43** | 2,394.12 | 166.03 |
| 1 | 4,151.67 | 1,643.09 | 2,508.58 | 2,469.98 | 98.5 % | 38.60 | 1,532.50 | 164.90 |
| 2 | 4,432.37 | 2,286.47 | 2,145.90 | 2,129.47 | 99.2 % | 16.43 | 1,412.00 | 133.64 |
| 3 | 4,762.92 | 2,245.71 | 2,517.21 | 2,526.32 | 100.4 % | −9.11 | 1,570.08 | 158.07 |

**The binding rank runs its device 98.8 % of its own compute while the host is blocked 62.5 % of its
wall.** The 63 % is the host's turn in a queue it cannot outrun: it blocks for 65 % of each
layer-slice's device time (wait 17.6 ms against 27.2 ms a layer-slice). Rank 3's negative gap is the
instrument's own ±1 % (`moeRoutedSlab`'s host laps and the 3653-launch event pairs are not free). **Σ device = 10,828.33 against Σ compute = 10,917.68: the entire host + copy + guard
cost of a chunk, across four ranks, is 89.4 ms = 0.8 % of Σ**, and 43.4 ms of it is on the binding
rank (1.1 % of its compute). `moe work` (166 ms) is host *lap*, most of which overlaps kernels it
has already launched; only the 43 ms shows up as device idle.

**The walk-depth doc's "1.7 ms fixed + 7.8 µs a row" per copy is not host overhead either.** The
per-copy wait tracks the per-layer-slice *device* time at every depth — 33.7 of 52.8 ms at walk
4,096 (64 %), 17.6 of 27.2 at 2,048 (65 %) — so its "fixed" 1.7 ms is the part of a layer-slice's
device work that does not scale with rows (launches, the per-slice kernels). Its prediction
("pipelining the readback leaves walls of 5,134 / 4,523 / 4,478 ms") is therefore unsupported:
nothing of that size exists to take.

## 3. What is left, priced

The only host work the readback exposes is what the host does *after* the sync returns, before the
device has anything queued — and it is bounded by **`compute - device` = 43.43 ms on the binding
rank** (1.1 % of its compute, `7/8 × 43.43 = 38 ms = 0.8 %` of the wall), because most of the
166.03 ms of `moe work` overlaps kernels the host has already launched. That is the whole prize, and
43.43 ms is an *upper* bound on host time: unbracketed DMA (the two plan uploads, the fetch copies)
lives inside it too.

| candidate | price | verdict |
|---|---|---|
| read fewer bytes (u16/u8 ids) | the copy is 2 µs of 17,600 | dead: 0.14 ms a chunk |
| read fewer times (per layer, not per slice) | slices are sequential global passes | impossible |
| double-buffer the readback on a second stream | the wait is not the transfer; the only device work to hide under is the shared expert, **89.82 ms a chunk = 0.66 ms a layer-slice** | ≤ 0.8 % of the wall (the ceiling above), and it inverts the I-060 fetch ordering |
| device-side dispatch (build the pair table + grouped schedule on the device) | the pair plan is **27 µs a layer-slice** in isolation (2,048×10 pairs, ReleaseSafe, `planRoutedPairs`'s loops verbatim, `/tmp/planbench.zig`) = 3.7 ms of the 166 ms of `moe work` | dead on price: what it removes is the rendezvous, worth ≤ 0.8 % |
| micro-optimise the plan (hoist the per-pair `combineRow`, which does an `indexOfScalar` over a one-element slice) | the same bench measures the hoisted form at **43 µs against 27** | dead: the compiler already folds it. Do not spend an arm on it |
| overlap across slices | needs slice-outer -> layer-outer | same ≤ 0.8 % ceiling, large restructure |

So the whole arm is worth **≤ 0.8 % of the wall** (≈ 4,806 -> 4,768 ms), not 13 %. It is not a
term; it is the measure of a device that is already saturated.

## 4. The wall is already within 4.4 % of its device bound

With device time as the term the staircase is
`Σ_dev/N + (N−1)/N·max_dev = 10,828.33/8 + 7/8 × 3,702.56 = 1,353.5 + 3,239.7 = 4,593.2 ms`
(4,642.5 on the compute terms) against the reported **4,805.787 ms** at N=8: **4.4 % above the
floor**, and the ~200 ms residual is the pipeline's own non-overlap — the hop waits of ranks 1-3 not
fully hidden — not the host path, which is 89.4 ms in total.

**The walk's own Σ growth is device growth, and it is the same 6.6 %.** At walk 4,096 the same
instrument (14:20 arm, `longwall-gdn-fam2.log`) reads Σ device = 5,077.44 for an 8,192-token
forward -> 10,154.9 a chunk, doubled because rank 0's wall there is linear in slices to -1.5 %,
against 10,828.33 at walk 2,048: **+6.6 %, matching the walk-depth
doc's Σ 10,271.5 -> 10,946.3 (+6.6 %) term for term.** Σ route readback moved +8.4 % over the same
pair, i.e. *with* the device and not instead of it. So "67 % of the Σ growth is route readback" is
reading the mirror: the deeper walk costs 673 ms of extra device work a chunk (smaller-M arithmetic
and more per-slice launches), and the readback is how that work is observed from the host.

Consequence, stated as a number because the campaign's target is one: at the N=8 shape **beating
3,934 t/s (4,164 ms) needs `max` down 13 % (3,702.6 -> 3,211.7 ms) with Σ device held, or Σ device
down 32 % (10,828 -> 7,394) with `max` held** — and no arrangement of the host/readback path reaches
either, because the whole host path is 89.4 ms of Σ. Also, per rule 38, this term is a knob: the
readback wait grows *with* the walk because the device's per-layer-slice work shrinks, so it cannot
lower `max` — the term that sets the wall.

## 5. What would have to be measured next, if this line is kept

`moe work` is 166.03 ms on the binding rank and is **not** decomposed. The pair plan is 27 µs of it;
the two uploads' syncs are ~9 ms; the rest is the launch chains of the fetch batches, the shared
expert and the combine. Any remaining host term lives there and is at most 43 ms of the binding
rank's compute (1.1 %), and it is found by bracketing `moeRoutedSlab` with host laps — not by
touching the readback.
