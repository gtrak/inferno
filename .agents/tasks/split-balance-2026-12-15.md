# The balance term, re-derived on today's tree: the even split is dead, and the capacity law is a per-slice inequality

Lane `413041dd` (split re-derivation), 2026-12-15. Answers the brief's question — **is an even (or near-even)
split warm in today's regime, and if not, what exactly does it fetch?** — with one control arm and one arm that
is **void and quoted as attribution only**.

## 0. The shape, the binary, and what is comparable

Every arm: `tools/longwall.sh`, chunk 16,384 pinned, `INFERNO_MICRO_BATCH=4096` (N = 4 slices), context
262,144, past 49,152, `INFERNO_SHARD_LOAD=1`, `INFERNO_LAYER_COST=1`, 6 samples + warm-up 12, eviction `mass`.
Binary built 01:43, sha256 `1c15740bc584bd88…`, run with **`INFERNO_ALLOW_STALE=1`**: `core/src` was dirty with
another lane's in-progress `kernels/attention.{cu,zig}` (indexer tensor-core work), and a fresh build would have
put a half-built indexer — 13.9 % of device time — into the engine under test. The stamp therefore describes the
shipped core, not `core/src` as found. Load average at the control's start 1.54 1.91 1.86; `free` at 01:59
62 GB total / 57 GB buff+cache (not re-read at arm time — `longwall.sh`'s awk printed the field empty, my fault,
so **no buff/cache figure is quoted for the control**).

**Not comparable to the GDN-flip arm (7,190.918 ms).** This control ran the binary from before the GDN
tensor-pipe default flip; it is the right control for a *split* comparison (both arms on one binary) and the
wrong number to set against anything measured after that flip.

## 1. Control arm — `INFERNO_SPLIT_RANGES=balanced` (17/11/9/11)

| | value |
|---|---|
| **wall median** | **7,464.528 ms**, p10 7,456.595 / p90 7,469.571, 6 samples, 0 dropped, EXIT 0 |
| **2,195 t/s** at chunk 16,384 | against the recorded 7,458.987 (+0.07 %, inside the 1 % control bar) |

Per rank (last measured sample, 4 slices), today's tree:

| rank | layers | forward | compute | hop (move / **wait**) | cold fetches | fetch span | **exposed** | pool slabs |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 0 | 17 | 5,049.5 | **4,978.5** | 71.0 (0.0 / 71.0) | 36 | 19.3 ms | **0.0** | 3,177 |
| 1 | 11 | 5,896.2 | 3,250.4 | 2,645.8 (94.1 / 2,551.6) | 223 | 109.0 ms | 1.4 | 3,716 |
| 2 | 9 | 6,582.7 | 2,621.1 | 3,961.5 (94.0 / 3,867.5) | 0 | 0.0 ms | 0.0 | 4,011 |
| 3 | 11 | 7,433.6 | 3,264.7 | 4,168.8 (94.0 / 4,074.9) | 96 | 46.5 ms | 0.2 | 3,453 |

**The brief's 47 % is 52.7 % on today's control, and the max rank is not 5,841.** Device Σ is **14,114.7 ms**
(the control's `compute` column, not the 15,756.3 of the 8,534 ms arm in `DEVICE-REGIONS.md` §1), max is
**rank 0 at 4,978.5 ms**, Σ/4 = 3,528.7, so fill = 7,464.5 − 3,528.7 = **3,935.8 ms = 52.7 % of the wall**.
Rank 3's forward is 56 % hop wait (4,074.9 of 7,433.6) — mostly parked.

### What a layer costs today, from this arm's own 48 rows

`INFERNO_LAYER_COST=1` printed all 48 layers × 4 ranks, so the split arithmetic no longer needs the Dec-10 table:

```
linear layer   = 212 ms + 0.0375 * experts_routed        (211.0 at 63 experts .. 226.1 at 354)
indexed layer  = 478 ms (+-15)                           (471.9 .. 508.3, attn 406-434 of it)
first layer of a rank = ~52 ms cheaper than the same kind anywhere else (166.5 / 161.9 / 166.9 / 167.2)
PLE 224.2 ms sits in layer 1's row, i.e. it travels with layer 1's placement, not with rank 0
```

The width coefficient has **fallen from 0.0523 to 0.0375 ms/expert** since the tree `DEVICE-REGIONS.md` measured
(fp4x2 grouped GEMM, no fetch on a warm rank), and per-layer cost is now nearly flat: a linear layer varies 7 %
across a 7× range of routed width. A min-max DP over all contiguous 4-way splits of *these* 48 costs still returns
**12/24/36** with max 3,474.6 against the shipped 4,842.2 (−28 % of the max rank) — the same answer as the brief's
arithmetic, now on today's numbers.

## 2. Even arm — `INFERNO_SPLIT_RANGES=12,24,36`: **VOID**, attribution only

```
forward: outcome=Void code=fingerprint-changed: fingerprint changed: load_average.one changed: 1.740 -> 2.910
```

**A void is not a result (rule 12), so none of the numbers below is a wall.** They are the per-rank attribution
the arm printed, and they are the decisive evidence for the residency question, which is a *counter* question the
load average does not touch: the load fingerprint moves a timing, and 18,204 cold fetches and 50.3 GB per chunk
are not a timing artefact.

```
rank 0 (12 layers)  forward  5,235.8   compute 3,602.5   hop wait 1,633.2   fetches      0   exposed 0.0
rank 1 (12)         forward  7,716.0   compute 3,426.1   hop wait 4,195.7   fetches    294   exposed 0.3
rank 2 (12, widest) forward 11,864.1   compute 9,942.5   hop wait 1,827.6   fetches 18,204   exposed 3,058.2
                    moe 8,764.0, fetch 50.332 GB at 6.70 GB/s over a 7,511.9 ms span, assemble 2,429.3 ms
rank 3 (12)         forward 12,786.1   compute 3,569.8   hop wait 9,122.3   fetches    574   exposed 4.2
```

Measured pools under `12/12/12/12`: **3,587 / 3,680 / 3,680 / 3,417** slabs (capacity 4,067 / 4,160 / 4,160 /
3,897 with the 480-slab hot set). Rank 2 reports **19,196 distinct selections per 4-slice forward** — 4,799 a
slice — against 3,680 pool + 480 hot = 4,160, and a **5.4 % hit rate**: every slice re-walks a set the pool cannot
hold, so the excess is paid 3.8× over, not once.

**So the answer to the brief's question:** an even split is **not warm in today's regime**, and what it fetches is
**rank 2's whole routing set, every slice**: 18,204 slabs = 50.3 GB a chunk, 3,058 ms of it exposed, 2,429 ms of
host assembly. The even split's last stage would be rank 2 at ~11.9 s against a control wall of 7.46 s — a
**+59 to +71 % regression**, not the −12 to −17 % the model predicted.

**The model's error, named.** I priced a cold rank as `(working set − capacity)` one-pass fetches: 5,160 − 4,160 =
1,000 slabs ≈ 2.8 GB ≈ 430 ms of span, and predicted it would hide behind ~3,900 ms of compute. The deciding
inequality is not the chunk's working set against the pool; it is **one slice's distinct selections against the
pool**, and the price of exceeding it is not the excess but the excess × slices × re-walks. At the shipped split
the same inequality reads 4,070 (rank 1, per chunk) against 4,196 — 0.97, which is why rank 1 fetches 223 and
exposes 1.4 ms while rank 2 at 1.24 fetches 18,204 and exposes 3,058.

**The capacity law reproduces, and its mechanism is invariant.** Rank 2 at twelve wide layers measured **18,204**
fetches today against **18,171** recorded for the same split on the Dec-14 tree (`NIGHT-LEDGER.md`, the `even`
row at 18,235.6 ms), on a tree that is now 2.4× faster with `exposed 0.0` on every other rank. Whatever the fetch
path's speed, twelve layers of the 317-469-expert band do not fit one rank's pool. `width_sum + 222·L ≤ ~6,500`
was right for the wrong reason in its original write-up (it was fitted when a miss cost 3-4× per layer) and right
for the right reason today: it is a *capacity* inequality, and the cheapness of a few hundred misses says nothing
about a permanent thrash.

## 3. Is `17,28,37` worth an arm? No — it is the control, and no layer-count reshuffle fixes rank 2

**`INFERNO_SPLIT_RANGES=17,28,37` is `17/11/9/11`**, which is `balanced_ranges` byte for byte
(`parseSplitBoundaries`: boundaries [17, 28, 37] → ranks own [0,17) [17,28) [28,37) [37,48)). An arm with it is a
re-run of the control in a longer spelling, so it answers nothing that section 1 does not already answer.

The ledger's genuinely different near-even candidates are `16,27,37` (16/11/10/11) and `14,26,36` (14/12/10/12).
On today's measured per-layer costs and pool model:

| split | model max device | ranks' ws / capacity | predicted fetch | predicted wall |
|---|---:|---|---:|---|
| balanced 17/11/9/11 (control) | 4,842 | 0.58 / **0.97** / 0.96 / 0.93 | 36 / 223 / 0 / 96 (measured) | 7,464.5 measured |
| 16/11/10/11 | 4,616 | 0.53 / 0.95 / **1.05** / 0.87 | ~1,000-2,000 at rank 2 | −5 % of max |
| 14/12/10/12 | 3,911 | 0.39 / **1.00** / **1.05** / 0.97 | ~1,500-3,000 at rank 1/2 | −19 % of max |

**Both put a rank over its pool, and the even arm just priced what that means.** A 5 % excess is 1/6 of the even
arm's 30 % excess, so it is not automatically fatal — but the shipped split's one tight rank already runs at 0.97
with 223 fetches and 1.4 ms exposed, which is where the knee is; 1.05 is past it, and the ledger's own
`16,27,37` arm measured **15,001** fetches at rank 2 on exactly this arithmetic. **Not run**, on the supervisor's
steer and because the case is the same case. If it is ever run it should be `14,26,36`, with this prediction
written first: max rank 4,842 → ~3,911, rank 1 and rank 2 both ~1.05 over capacity, fetches ~1,500-3,000, wall
6,400-6,900 ms (**−8 to −14 %**) if the 5 % excess hides, ≥ 8,000 ms if it thrashes like the even arm did.
**Falsified at ≥ 7,400 ms.**

## 4. The fill term: one walk re-measure is not warranted

`Σ/8 + (7/8)·max` on the control's numbers is 1,764 + 4,356 = **6,120 ms against the measured 7,464.5** (the
model is 831 ms high at N = 4, so the honest form is "−6 to −9 % of the wall, if nothing else moves"); a walk of
2,048 also halves the arena and hands each rank ~330 more pool slabs, which is worth almost nothing where the
pools are *not* the constraint — rank 0 keeps 1,900 spare slabs, and the wide ranks' constraint is how many wide
layers they own, which a walk does not change. Against that, every kernel's M halves, and the M-001 sweep prices
that regime: 169.1 µs/token of MoE block at 16 K against 218.5 at 2 K (+29 % on 48 % of device), while the launch
remainder doubles (+343 ms, 11.3 µs × 30,297 launches). **Prediction: a wash to +5 %; not run.**

## 5. Co-tenant activity during the voided arm, with what I saw

I held the whole-box lock continuously from 02:27:39 to ~02:47. Activity written inside that window:
`/tmp/l4.txt`, `/tmp/w3.txt`, `/tmp/pi-bash-246acbb45ac2666e.log` at **02:36**; `/tmp/b2.txt`,
`/tmp/bench1.txt`, `/tmp/l5.txt`, `/tmp/l6.txt` at **02:46** — a `tools/bench` arm. I did not snapshot pids at the
time, so these are the processes live at 02:50, not proof of what ran at 02:36:

```
916867  bash tools/gpu-lock.sh /bin/bash tools/hyper-single-kld.sh k...      (hyper lane's KLD arm, waiting)
922150  INFERNO_GPU_WAIT=1500 timeout 1500 tools/gpu-lock.sh bash -c cd tools/bench && CUDA_VISIBLE_DEVICES=0 ...
922151  timeout 1500 tools/gpu-lock.sh bash -c cd tools/bench && CUDA_VISIBLE_DEVICES=0 ...
918042  git stash push -q core/src/kernels/gdn.zi...                          (mutates core/src under a live arm)
```

Two hazards worth naming to the orchestrator: a **per-card `tools/gpu-lock.sh --card 0` bench does not respect a
whole-box lock** (it takes `/tmp/inferno-gpu-card0.lock`), so "one engine at a time" is only enforced between lanes
that both ask for the whole box; and a **`git stash push` on `core/src`** moves the core stamp, which makes every
running binary refuse as `stale-binary` at its next load — it can end another lane's arm mid-flight.

## Provenance

| arm | log | env beyond the shape |
|---|---|---|
| control (quoted) | `/tmp/longwall-split-ctl.log`, median 7,464.528 ms, `outcome=reported` | `INFERNO_ALLOW_STALE=1 INFERNO_SPLIT_RANGES=balanced INFERNO_MICRO_BATCH=4096 INFERNO_LAYER_COST=1` |
| even (**void**) | `/tmp/longwall-split-even.log`, `outcome=Void code=fingerprint-changed: load_average.one 1.740 -> 2.910` | same with `INFERNO_SPLIT_RANGES=12,24,36` |
| recorded control it reproduces | `/tmp/longwall-gdn-tensor-control.log`, 7,458.987 ms | — |

Not run, by decision: `14,26,36`, `16,27,37`, and the N = 8 walk — predictions in §3 and §4.
