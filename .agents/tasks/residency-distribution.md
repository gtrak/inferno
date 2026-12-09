# Residency distribution: what the route mass says, and which lever moves the wall

Lane, 2026-12-09, on `main` at `ad6173b`. Chunk 16,384, four-card layer split
(`--dense-mode layer-split`, `12/12/12/12`), hop depth 1, one engine process per
run under `tools/gpu-lock.sh`, 6 samples and warm-up 12 for every quoted row,
`buff/cache` 49–59 GB of 62.6 GB.

## 1. The measurement (the thing the brief asked for first)

`INFERNO_ROUTE_PROFILE=<prefix>` counts one route entry per `(layer, expert)` in
every `TierProvider.prepare` batch — the same site that plans the fetch — and
writes `<prefix>.rank<r>` at the end of every forward. One run, 7 forwards:

| rank | layers | entries | distinct slabs touched (working set) | residency (480 hot + pool) | pool | cold fetches/forward | slabs for 50 % / 90 % of the mass |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0–11 | 63,868 | 2,141 | 4,734 | 4,254 | **0** | 571 / 1,235 |
| 1 | 12–23 | 175,028 | 4,760 | 4,828 | 4,348 | **1,037** | 1,563 / 3,179 |
| 2 | 24–35 | 245,861 | **5,447** | 4,828 | 4,348 | **2,748** | 2,196 / 4,126 |
| 3 | 36–47 | 170,471 | 4,338 | 4,565 | 4,085 | **0** | 1,523 / 3,034 |

Per-layer entries put the depth gradient on record: rank 0's twelve layers route
4,088–9,128 entries each, rank 2's 13,461–22,974, rank 3's last three 8,134 /
5,747 / 5,866. The asymmetry the brief names is real and it is *route entropy by
depth*, not budget.

Two numbers decide what any policy can buy:

* **rank 1's working set (4,760) fits its residency (4,828) and it still pays
  1,037 fetches a forward.** That is 100 % replacement loss — a cyclic scan whose
  period is one forward, longer than the pool, so LRU evicts exactly what it will
  need next.
* **rank 2's floor is 5,447 − 4,828 = 619 fetches** (each non-resident slab once);
  it pays 2,748, so 2,129 of its fetches are the same thrash.

## 2. What does not work, measured

* **Moving capacity between ranks is impossible**: VRAM is per card, and the
  spare capacity on ranks 0 and 3 sits on *other* GPUs. Recorded so the idea is
  not attempted again.
* **Growing the pinned hot set starves the pool.** `INFERNO_HOT_SLABS=1235`
  (identity set) → rank 2 25,940 fetches/forward, rank 3 forward 18,308 ms with
  11,602 ms of hop wait; `600` and `1,235` both also abort at teardown in
  `exec.Model.release`. `INFERNO_HOT_SLABS` has only ever been swept *downward*;
  above the policy ceiling (480) it is a trap.
* **The mass-weighted victim alone is small**: at walk 2,048 it takes rank 2 from
  2,748 to 2,481 fetches (−9.7 %) and the wall does not move (7,719.2 vs
  7,713.9 ms dev).

## 3. What does work: pool bytes from inside the card

| arm (walk) | wall ms | t/s | vs control | cold fetches r0/r1/r2/r3 | pools r0/r1/r2/r3 |
|---|---:|---:|---:|---|---|
| control, 2,048, recency | **7,715.086** | 2,124 | — | 0 / 1,037 / 2,748 / 0 | 4,254 / 4,348 / 4,348 / 4,085 |
| **1,024, recency** | **7,170.374** | **2,285** | **−7.06 %** | 0 / 0 / 1,689 / 0 | 4,541 / 4,635 / 4,635 / 4,371 |
| **1,024, mass victim** | **7,128.507** | **2,298** | **−7.60 %** | 0 / 0 / 1,514 / 0 | same |
| 512, recency (dev) | 8,047.579 | 2,036 | +4.3 % | 0 / 0 / 1,141 / 0 | 4,515 / 4,715 / 4,779 / … |

The walk is the lever: halving the arena's per-token term (897,024 B/token) gives
each rank ~290 more pool slabs, which takes rank 1 to **zero** fetches and rank 2
from 2,748 to 1,689. Past that the per-walk overhead eats it: at 512 rank 2
fetches 1,141 but every stage's compute grows ~1.2 s.

## 4. The new slowest stage

**Rank 3's forward is still the wall (7,103.9 ms at 1,024 + mass), but it is now
5,225 ms of its own compute plus 1,879 ms of hop; the largest compute on the card
set is rank 2's (5,996 ms), so the wall is bounded by rank 2's *compute* and only
weakly by its fetch** — removing 45 % of rank 2's fetches (3.5 GB a forward) was
worth 88 ms (1.2 %) of wall. The next lane belongs to the expert tile, not to
residency.

## 5. What landed

* `mem/route_profile.zig` — the counter, its file format, its reader, and a
  round-trip test. `INFERNO_ROUTE_PROFILE=<prefix>`; rank `r` writes
  `<prefix>.rank<r>` once per forward.
* `mem/placement.zig` — `HotSet` (the residency map: arena slot ⇄ slab, one
  statement), `HotPolicy` (`even` | `demand`), `demandHotCount` (the slabs that
  cover 90 % of a rank's measured route mass), `demandHotSet` (that set, by
  mass), and the one `slabOfExpert` / `expertOfSlab` bijection the walk, the
  loader and the profile all agree on.
* `weights/shard.zig` — `ExtentSink`/`collectExtents`/`RankShard` carry the map;
  `INFERNO_HOT_POLICY=demand` reads a profile and pins the measured set, refusing
  a profile from another deployment or beside `INFERNO_HOT_SLABS`.
* `model/loaded.zig` — the tier admits the map's slab per arena slot; the binder
  skips cold slabs by membership, not by index; `INFERNO_EVICT_POLICY=mass`
  builds a per-slab weight array from a profile.
* `model/multi.zig` — `SwapSet.setWeights` + `victimSlot(incoming)`: capacity
  unchanged, and the victim is the least recently used resident slab whose
  measured mass is below the fetched slab's, bounded to 512 probes with the LRU
  tail as the fallback. `INFERNO_POOL_WINDOW` and the pure-LRU path are byte for
  byte what they were.

Defaults did not move: no profile, no policy → the even map, the LRU pool.
`ROW-DIGEST 3817c4a7752d9132` at 16,384 and `fcb9ded94cf95932` at 4,096 (0 of
248,320 values differ, three runs each), and `real_layer_split` green over
16,389,120 f32.

## 6. Open hazards

1. **`INFERNO_HOT_SLABS` above 480 aborts at teardown** in `exec.Model.release`
   (600 and 1,235 both reproduce). All forwards complete; the abort costs the
   report. Pre-existing, not introduced here, and it is why the demand policy's
   count is clamped by `policyHotSlabs` rather than shipped open.
2. **The mass policy needs a profile from the same deployment.** A replica-shaped
   run reading a split profile refuses by name (`RouteProfileMismatch`), which is
   what stopped `real_layer_split`'s replica stage under `INFERNO_EVICT_POLICY=mass`
   — deliberate, but it means the mass arm's byte identity is argued (no
   arithmetic) and only the default path's is measured.
3. `tools/kld-t-sweep.sh` was already modified in the working tree when this lane
   started and is left untouched and uncommitted.
