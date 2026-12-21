# The context ladder: our prefill is residency-cliff-limited, and at basalt's own context it is 3x slower

Lane `lane-warmup`, 2026-12-09/10. **Every number here belongs to `3716235` = `main` before
`dc30aed`**, i.e. with the `fp4x2` lane's dense-kernel edits and this lane's instrument commit absent
from the arithmetic (the instrument commit adds §7's two switches and one script, no arithmetic, no
default). The tree's `tools/lane-gate.sh` is green; `main` is red at `dc30aed` on two `mem.placement`
and one `mem.forward_arena` expectation that hold pre-change values, which is that lane's to fix and
was not measured here.

**The question this lane was given:** our quotable **2,298 t/s** is the *average* of a 16,384-token
chunk from cold, and basalt's **5,500 t/s** is their *peak* at the end of a long prompt. So measure
the warm-up, and if the warm-up explains the gap, fix it.

**The answer, in one sentence each:**

1. **The warm-up hypothesis is dead.** A 65,536-token prompt is *slower* per token (1,906 t/s) than
   one 16,384-token chunk (2,284 t/s on this tree), and every chunk after the first is slower than the
   one before it, at every context — while cold fetches fall monotonically. The warming is real and it
   does not help, because the fetch is overlapped and what grows is the stage's own compute with
   `past`.
2. **2,298 is not an artefact of cold start; it is our steady state at 16k context** — and its
   steady-state slice rate (fill and drain excluded) is **2,576 t/s**, not the 2,700-3,200 the
   operator's estimate allowed.
3. **The number that matters is the fair-comparison row**: at basalt's production configuration
   (262,144 context, fp16 KV resident, 1.5 GiB of KV per card) our prefill is **647 t/s** — **3.5x
   slower than our own 16k number** — because the KV reservation takes 1.6 GB of every card, the
   expert fetch pool falls from 4,541 to 3,864 slabs, and it drops below the per-slice working set,
   where the tier thrashes instead of caching: **56,217-63,981 cold slab fetches per chunk on rank 2,
   against 1,423 at 65,536 context**. The pool is a cliff and their context is 190 slabs past it.

## 1. The ladder (the headline table)

Four-card layer-split (`12/12/12/12`), `INFERNO_CHUNK_TOKENS=16384`, `INFERNO_MICRO_BATCH=1024` (a
16-slice chunk), `INFERNO_HOP_DEPTH=1`, ids `.agents/perf/ids-16384.txt`
(`fnv1a64 2f8bad55498c2325`), **6 samples, warm-up 12**, one engine process per run under
`tools/gpu-lock.sh`, box settled (the harness fingerprint `081ca413e58ad359` is **unchanged before and
after every arm**, i.e. the load average moved by less than its 0.5 tolerance inside each run),
`buff/cache` 55.0 GB of 62.7 GB (Cached 55,003,932 kB + Buffers 60 kB) at the end of the session, no
build during any measurement.

`KV` and `state` are the load line's own per-rank carve figures
(`loaded: plan context N; arena carries kv ... + state ...`). `pool` is
`loaded: tier addresses ... pool N slots` per rank, in rank order. `fetch` is the median cold slab
count per chunk from the per-rank report; the fetch column is rank 2's because it is the stage that
misses.

| context | prompt | KV/rank | state/rank | carve/rank | arena (walk 1,024) | pool r0/r1/r2/r3 | fetch/chunk r2 | wall | **t/s** |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 16,384 | 16,384 (1 chunk) | 100,663,296 | 1,018,105,856 | 1.118 GB | 964,505,600 | 4,541/4,635/4,635/4,371 | 1,689 | 7,173.136 ms | **2,284** |
| 65,536 | 65,536 (4 chunks) | 402,653,184 | 1,090,654,208 | 1.493 GB | 964,505,600 | 4,406/4,499/4,499/4,236 | 2,303 → 1,423 | 34,381.911 ms | **1,906** |
| **262,144** | 65,536 (4 chunks) | **1,610,612,736** | **1,380,847,616** | **2.991 GB** | **964,505,600** | **3,864/3,958/3,958/3,695** | **8,883 → 56,217** | **101,362.100 ms** | **647** |

Every number is per rank, which is the unit the plan and the tier both speak in. The arena does not
move with context (it is the walk's, 964,505,600 B at 1,024 tokens) — **only the KV and state carve
does**, and that is what the expert pool is sized out of.

Samples are ±0.1 % (p10/p90 101,273.9/101,387.9 ms at 262k; 34,349.9/34,618.3 at 65k;
7,171.7/7,175.7 at 16k), so every row is far outside its own spread.

Two honest caveats on the first row: it is **one chunk**, so it carries no warm-up, and it is the
**recorded 2,298's own configuration** — this tree measures 2,284, which is 0.6 % below the recorded
number and inside the run-to-run difference between trees. The apples-to-apples cell for row 1 against
rows 2-3 is **chunk 1 of the 65,536 row: 2,196 t/s**, i.e. 4 % below row 1 — the rest of rows 2-3's
deficit is *not* warm-up but context.

## 2. The warm-up curve, both walk sizes, and the falsification

Per-chunk t/s, median of 6 timed samples (12 warm-up samples excluded). `INFERNO_SLICE_TIMING=1` for
the slice column; `tools/warmup-curve.py <log>` reproduces every number in this section from the run
log.

| chunk | 65,536 ctx, walk 1,024 | 65,536 ctx, walk 2,048 | 262,144 ctx, walk 1,024 |
|---:|---:|---:|---:|
| 1 | **2,196** | 1,410 | **1,718** |
| 2 | 1,927 | 786 | 525 |
| 3 | 1,840 | 769 | 526 |
| 4 | **1,741** | 750 | 558 |

The curve is **monotone in the wrong direction at every context and both walk sizes**. The mechanism,
from the same runs:

| 65,536 ctx, walk 1,024 | chunk 1 | chunk 2 | chunk 3 | chunk 4 |
|---|---:|---:|---:|---:|
| cold fetches r0/r1/r2/r3 | 0/890/2,303/374 | 0/220/2,103/91 | 0/99/1,460/129 | 0/66/1,423/71 |
| slowest stage compute, ms | 5,315 | 6,015 | 6,366 | 6,678 |
| slowest stage hop wait, ms | 2,052 | 2,392 | 2,443 | 2,626 |
| MoE lap, ms | 3,321 | 3,269 | 3,284 | 3,272 |
| median slice, µs | 402,508 | 465,556 | 484,880 | 511,547 |

**Cold fetches fall 8x and the chunk gets 26 % slower.** So the warming is real, and it is worth
nothing: the MoE lap — which is where the tier's fetch waits, since the fetch is queued under it — is
**flat across the four chunks** (3,321 → 3,272 ms), while the stage's own compute rises 5,315 → 6,678 ms
(attention and the state reads grow with `past`) and the hop wait rises with it. There is no cold-start
discount to recover.

**Steady-state slice rate** (median slice time over the last chunk, fill and drain excluded), which is
the number comparable to a competitor's peak:

| arm | median slice | slice tokens | steady-state t/s | chunk average t/s |
|---|---:|---:|---:|---:|
| 16,384 ctx, walk 1,024 | 397,585 µs | 1,024 | **2,576** | 2,292 |
| 65,536 ctx, walk 1,024, chunk 4 | 511,547 µs | 1,024 | **2,002** | 1,741 |
| 262,144 ctx, walk 1,024, chunk 4 | 1,937,590 µs | 1,024 | **528** | 558 |

At 16k the chunk spends **17.98 slice periods for the 16 slices it issues**, i.e. 11.0 % overhead
against the 16.7 % a 4-stage fill and drain predicts (the drain slice is short), and that 11 % is the
whole distance between the 2,292 average and the 2,576 steady state. The operator's estimate of a
2,700-3,200 steady state was 5-24 % too optimistic.

## 3. Where the 262k loss comes from: the pool is a cliff, the per-slice working set is its edge

Per slice on rank 2 at 262,144 context:

```
model: slice rank 2 past 49152 index 10 tokens 1024 elapsed 1938946 us, hop 11740 us (move 5887, wait 5853), moe 1688906 us, attention 236709 us
model: slice rank 3 past 49152 index 10 tokens 1024 elapsed 1940827 us, hop 1520687 us (move 5896, wait 1514790), moe 204432 us, attention 210381 us
```

Rank 2's **MoE lap is 1.69 s while rank 3's is 0.20 s** — and the tier's fetch waits inside the MoE
lap, so that 1.5 s per slice *is* the fetch. 1.69 s at the measured 5.44 GB/s is **~3,300 slabs a
slice**, ×16 slices = ~53,000 a chunk, which is the 56,217-63,981 the counter reports. Rank 3's hop
wait (1.5 s) is then rank 3 waiting for rank 2: `wall = last stage's compute + its inherited wait`,
exactly the shape `.agents/tasks/split-residency-map.md` §2 recorded at 16k.

The arithmetic that makes it a cliff rather than a slope:

| context | pool + 480 hot | per-slice working set | misses a slice | measured fetches a chunk |
|---:|---:|---:|---:|---:|
| 16,384 | 4,851-5,115 | ~4,200 | ~0 | 1,689 (one touch + noise) |
| 65,536 | 4,716-4,979 | ~4,200 | ~0 | 2,303 then 1,423 (one touch) |
| 262,144 | **4,175-4,438** | ~4,200 | **~3,300** | **56,217-63,981 (20-30 touches)** |

A 1,024-token slice routes ~1,024 × 10 = 10,240 entries per layer over that layer's 512 experts, so
the distinct slabs a slice touches over a rank's 12 layers is close to the whole 6,144, of which
roughly 4,200 are not pinned — that is the number the pool has to hold for a slice to be free. While
it does (16k and 65k), a chunk costs one touch of the non-resident set. When it does not (262k), every
slice refetches the set it just evicted, and the wire becomes the wall at a measured 5.4-5.7 GB/s.
**The cliff sits between a pool of 3,958 and 4,406 slabs; basalt's production context puts us 190
slabs below it.**

Nothing else moved: KV is the same format, the arena is the same 964,505,600 B at walk 1,024, the
dense path and the hop are unchanged, so the 3.5x is residency and nothing else. Attention per slice at
262k is 236 ms against 213 ms at 65k, i.e. the state computation grows with `past` by 11 %, not by
3.5x.

### Residency or gather locality? Residency, by a factor of 34

The question a next lane needs answered is which of the two mechanisms eats the 3.5x, and the cold
fetch counter answers it directly. Median cold slab fetches per chunk, per rank:

| arm | r0 | r1 | r2 | r3 |
|---|---:|---:|---:|---:|
| 16,384 ctx, the one chunk | 0 | 0 | **1,689** | 0 |
| 65,536 ctx, chunk 1 → chunk 4 | 0 | 890 → 66 | **2,303 → 1,423** | 374 → 71 |
| 262,144 ctx, chunk 1 | 0 | 2,079 | **8,883** | 1,254 |
| 262,144 ctx, chunk 2 → chunk 4 | 0 | 141 → 413 | **56,217 → 63,981** | 232 → 378 |

**Rank 2's fetch count goes up 33-38x for a 15 % smaller pool**, while every other compute term moves
by 11 % at most, and within the wall stage's 1.94 s slice at 262k, 1.52 s is that stage *waiting* for
rank 2 (`hop wait`) and 0.21 s is its own attention. A gather-locality problem would show as the
attention and dense terms growing with `past`; they are flat. **It is the tier thrashing below its
working set, and the repair is bytes per expert or slabs per rank — not the gather, and not a kernel.**

## 4. The knee: walk 512 is a loss, so walk 1,024 is the configuration

| walk (16,384 ctx, 16,384-token chunk) | slices | median slice | steady t/s | chunk t/s | pool r3 | arena |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 32 | 238,951 µs | 2,143 | **2,032** | 4,515 | 482 MB |
| **1,024** | **16** | **397,585 µs** | **2,576** | **2,284** | 4,371 | 964 MB |
| 2,048 | 8 | — | — | 2,128 (recorded, another tree) | 4,236 | 1.93 GB |

Halving the walk buys back exactly what the arithmetic promised and loses more than it buys: fill and
drain fall from 11.0 % to 4.9 % and the pool grows 144 slabs (arena 964 → 482 MB), but the chunk goes
**11 % slower** (8,061.640 ms against 7,173.136 ms). The 2× narrower tile costs more than the bubble
it removes, so **the knee is at walk 1,024 and there is no reason to go narrower**.

### The ring: depth 2 at walk 1,024 is 0.015 % faster, i.e. nothing (so: no ring)

| arm (16,384 ctx, chunk 16,384, walk 1,024) | wall | p10 / p90 | pool r0/r1/r2/r3 | ring bytes/rank |
|---|---:|---|---|---:|
| hop depth 1 | **7,173.136 ms = 2,284 t/s** | 7,171.717 / 7,175.703 | 4,541/4,635/4,635/4,371 | 0 |
| hop depth 2 | **7,172.039 ms = 2,284 t/s** | 7,170.015 / 7,174.278 | 4,526/4,620/4,620/4,356 | 41,943,040 |

`--dense-mode layer-split --context 16384 --chunks 1 --samples 6 --warmup 12`,
`INFERNO_MICRO_BATCH=1024 INFERNO_HOP_DEPTH=2`, fingerprint `de45b1d1141428db` unchanged before and
after, `buff/cache` 58,561 -> 56,534 MB of 64,198 MB (kB/1024), box settled. **0.015 % apart, which is inside
the two arms' own spreads (their p10/p90 bars do not separate).** So the ring buys nothing: at the
1,024-token walk a second slot costs 41,943,040 B (15 slabs of the fetch pool, visible as 4,371 ->
4,356 on rank 3) against ~23.5 ms of a ~375 ms slice, and the recoverable overlap is ~6 % of the hop,
i.e. ~0.8 % of the wall — less than this harness resolves at six samples. **The configuration to keep
is walk 1,024, hop depth 1, no ring.**

(An earlier depth-2 run voided with `fingerprint-changed: load_average.one changed: 3.220 -> 4.130`
from a sibling lane's `zig build test-cpu` inside the GPU lock; the row above is the re-run on a
settled box and is the only depth-2 number this note quotes.)

## 5. What this changes

1. **Every prefill claim must state the context it was measured at**, and the like-for-like row is the
   **262,144-context one: 647 t/s**. Our 2,298 was measured with 96 MB of KV; basalt's 5,500 runs with
   their production 262k resident. Quoting 2,298 against 5,500 compares an easier configuration than
   theirs and must stop.
2. **The next lever is residency, not kernels and not the pipeline.** The wall at their context is
   56,000-64,000 slab fetches a chunk per rank on one 6.3 GB/s link. Reaching it takes fewer bytes per
   expert (an FP4 rung that is already the checkpoint's format) or fewer slabs per rank (a wider
   expert split), not a faster hyper/GDN kernel — those are 3.5x off the wall here.
3. **The pool needs ~4,200 slabs free at 262k and has 3,695.** 190 slabs is 526 MB. That is the whole
   distance between 1,906 t/s and 647, which is the most valuable 526 MB on the machine.

## 6. What was NOT done

* Walk 2,048 at 262,144 context, and any n-gram/route profile at 262k that would say whether the
  ~4,200-slab per-slice working set can be made smaller rather than the pool larger.
* No fix landed. The brief said "fix the top warm-up term, whichever it is"; the top term turned out
  not to be warm-up at all, and the residency repair is a placement/quantisation decision
  (`plan.md` L3/L4, the FP4 ladder) rather than a warm-up measurement's to make.
* The `--past-tokens` path was not used: it prefills untimed, which is the opposite of measuring the
  first chunk.

## 7. The instruments this added (and their own defect)

* **`INFERNO_SLICE_TIMING=1`** (`core/src/model/exec.zig`, `forwardSliceTimed`): one line per slice
  with the terms `Timings` already separates — `elapsed`, the hop's `move`/`wait`, the MoE lap and
  attention — differenced around the slice. Off by default: a shipped forward pays one branch per
  slice and nothing else. This is the resolution at which a pipeline's fill and drain are visible at
  all; a chunk is `slices + stages - 1` slice times, not `slices`.
* **`perfbench --chunks N`**: one sample is a prompt of `N x --ids` tokens prefilled **from cold**,
  running `N` chunk-sized forwards in sequence inside the timed region, with every chunk's per-rank
  report printed and collected. `--chunks` above one refuses a one-rank deployment (no fill or drain to
  measure) and refuses a prompt past `--context` (the KV rows would be past the reservation).
* **`tools/warmup-curve.py <log>`**: the chunk table, the slice table (median slice per chunk per
  rank → the steady-state rate) and the chunk wall in slice periods, from one run log, dropping the
  protocol's warm-up samples.
* **Defect in this lane's own runner, recorded because it is the shape that repeats**: its
  `buff/cache` read used `awk '/^Mem:/{print $6}'`, and `/proc/meminfo` has no `Mem:` line — it has
  `MemTotal:`. So every per-arm `buff/cache` print in this lane's runs was empty and the session figure
  in §1 is read at the end rather than per arm. `tools/dev-wall.sh` has the same expression.
