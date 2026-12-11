# The covering DRAM tier: allocation fixed, mmap remainder 2.4 %, exposed 1,912 → 82 ms — and the persistence that is still missing

Lane, 2026-12-11. `main` at `29274da` + this lane's `66d5221`. Layer split, rank→device `0,2,3,1`,
chunk 16,384, context 262,144, walk 4,096, `INFERNO_RESIDENT_GIB=38 INFERNO_ARENA_RELEASE=on`.

## 1. The allocation fix, proven

`PinnedColdCache.buffer` was `MappedHostBuffer` (UVA device-mapped pinned). At 10.2 GB a rank it
exhausted the card's mapping aperture and the first forward refused a device call (`EXIT 134`, 0 timed
forwards). It is now `PinnedHostBuffer`, which is what the copy engine already consumes through
`pinned()` — the *host* pointer — so nothing on the fetch path changed and the device mapping bought
nothing this structure used.

Byte-identity at 4,096, three forwards of one chunk (`real_determinism`, arena covering, release on):

```
determinism: forward 24.284 s / 18.648 s / 17.824 s (4096 tokens), ROW-DIGEST fcb9ded94cf95932 x3
```

`fcb9ded94cf95932` is the recorded digest. The 16,384 digest was not re-taken.

## 2. What the covering set actually holds

| | coverage arm (38 GiB, release on) | baseline (no arena) |
|---|---:|---:|
| arena slots per rank | 3,683 (+480 hot +2,973 pool = 7,136 vs 6,144) | 0 |
| **arena hit rate** | **97.6 %** (6,436 of 6,593) | — |
| **mmap remainder** | **2.4 %** (157 fills) | 100 % |
| assembly in the forward | 1,858 ms (first-touch fills only) | 6.9 s/forward |
| **cold fetches / forward / rank** | **12,752** | 12,752 |
| **expert bytes / forward / rank** | **35.258 GB** | 35.258 GB |
| fetch rate | **67.34 GB/s** (pinned DRAM) | 6.7 GB/s (page cache + assembly) |
| fetch span | **523.6 ms** | 5,224 ms |
| **exposed** | **81.7 ms** | 1,912 ms |
| wall, rank 3 | 21,456.9 ms | 19,636.7 ms |

**The acceptance test fails on its first line and passes on its second, and the reason is the one the
brief names.** Cold fetches and bytes are *unchanged* at 12,752 and 35.258 GB, because the device pool
still re-copies every routed slab (2,973 slots against 12,752 distinct slabs per forward is LRU thrash
under a fixed route, so residency is per-forward). Persistence is not landed. What the covering set did
buy is the *source*: the same 35.3 GB now comes out of pinned DRAM at 67 GB/s instead of being
assembled from the page cache at 6.7 GB/s, so the span fell 10x and **exposed fell 23x**.

**And the wall went up 9 % anyway**: rank 3's hop wait rose 9,551 → 11,161 ms while its exposed fell to
82 ms. The wall rank is downstream of rank 2, so a win on *its own* supply is absorbed by waiting for its
upstream stage. This is the third time the same thing has been measured (arena at 8 GiB, at 16 GiB, now
at 38): **the exposed-fetch win lands on the interior stages and the wall rank's hop wait eats it.**

## 3. What is queued, in order

1. **Persistent device slots.** A resident slab keeps its device slot across forwards (`SwapSet` already
   carries `device_slot_of_slab` / `slab_of_device_slot` and a mass-based victim rule); the acceptance
   test is cold fetches → the mmap remainder and bytes/forward → ~0.
2. **Then** the 16,384 digest, the 232 k curve against 577 t/s (761 → 483), and the 262 k chunk against
   832.

## 4. The +1,820 ms attributed: it is rank 2's arena, not the dense set

One arm with `INFERNO_LAYER_FAMILY=1` on the covering config (38 GiB, release on, the instrument's
recorded forward), against the recorded 48-layer table. **The dense hypothesis is refuted**: `hyper_read`,
`gdn` and `qsa_proj` are unchanged per token, to within 1 % —

| family | baseline (µs/token/rank) | covering (µs/token/rank) |
|---|---:|---:|
| hyper read | 202.7 | **202** |
| GDN | 274.0 | **276** |
| QSA projections | 76.2 | **76.7** |
| routed experts | 235.9 | 248 |

so the 7.09 GB dense set is not being re-read from SSD and shrinking the tier for it would buy nothing.

**The regression is the arena on the pacing stage.** Per rank, same forward:

| | arena hits | fills (evictions) | assembly | fetch rate | fetch span | exposed |
|---|---:|---:|---:|---:|---:|---:|
| rank 3 | 96.2 % (6,327/6,579) | 252 | 1,579 ms | 66.5 GB/s | 531 ms | **84 ms** |
| **rank 2** | **50.0 % (9,216/18,432)** | **9,216** | **4,867 ms** | **23.5 GB/s** | **2,135 ms** | **1,682 ms** |

Rank 2 routes **18,432 slab accesses** — 3x its arena's 3,683 slots and 3x its tier's 6,144 slabs
(re-fetches inside one forward) — so half of them miss, every miss is a fill and an eviction, and with
the 38 GiB pin having taken 39 GB out of the page cache **each fill now reads NVMe instead of DRAM**.
Rank 2 is the pipeline's pacing stage, and its 1,682 ms of exposed fetch plus 4.9 s of assembly is what
added the 1,820 ms to the wall.

**The three arms now bracket the mechanism, and they are monotone the wrong way:**

| arena | wall (rank 3) | `Cached` | exposed (rank 3) |
|---|---:|---:|---:|
| **0 GiB** | **19,636.7 ms** | 58.9 GB | 1,912 ms |
| 8 GiB | 20,270.2 ms | 49.6 GB | 353.9 ms |
| 38 GiB | 21,456.9 ms | 17.9 GB | 81.7 ms |

**A pinned arena on this box is not a supply win at any size**, and the reason is arithmetic rather than
tuning: the tier is 68 GB against 62 GB of RAM, so the page cache's ~58 GB is *the best level available*
and any pin trades it for a smaller, faster-read one. The exposed-fetch win is real (23x) and lands on
the interior stages; the wall is paced by the stage that the pin hurts.

**Consequence for the persistence work** (the parent's item 2): stable slots would cut rank 2's 3x
re-fetch toward 1x and so cut assembly and NVMe reads, which is worth doing — but it cannot reach the
expected `bytes/forward ≈ 11 GB`, because that expectation assumes the misses left over are cheap. They
are not: once the page cache is gone, every miss is an NVMe read. Persistence should be priced against
**arena = 0** (page cache, 58 GB, free) and not against arena = 38 GiB.

## 5. VERDICT: pinned-DRAM residency is closed on this hardware

**The bracket is the evidence, and it is monotone:**

| pinned arena | wall (rank 3) | `Cached` | exposed (rank 3) | arena hit (rank 2) |
|---|---:|---:|---:|---:|
| **0 GiB (default)** | **19,636.7 ms** | 58.9 GB | 1,912 ms | — |
| 8 GiB | 20,270.2 ms | 49.6 GB | 353.9 ms | — |
| 38 GiB | 21,456.9 ms | 17.9 GB | 81.7 ms | 50.0 % |

The tier is 68 GB against 62 GB of RAM, so the page cache's ~58 GB **is the largest level this box
has**, and any pin trades it for a smaller one whose misses then read NVMe. `INFERNO_TIER_RESIDENT`
stays **off**, `INFERNO_RESIDENT_GIB` stays 0, and nobody should rebuild this: the arithmetic is a
property of the hardware, not of the implementation. Huge pages stay on the mapping (they cost nothing
and cut NVMe 54 -> 30 GB).

**What the arena line did produce, and it is a real asset:** with a covering set, **exposed fetch fell
1,912 -> 81.7 ms (23x)** and the fetch rate went 6.7 -> 67.3 GB/s. Any future supply design that keeps a
slab's bytes resident and readable by the copy engine gets that number for free; what it cannot do is
pay for it with page cache on a 62 GB box.

## 6. The churn: what is reachable and what is not

The target "fills ≈ distinct slabs" is **not reachable at this shape**, and the arithmetic says why:
6,144 distinct slabs a rank, 3,683 device slots, four slices per forward. Each distinct slab is
requested once per slice, so the forward's 18,432 accesses are 6,144 x 3 (rank 2's own line). A slab can
only be a hit on all four slices if it *stays*, and only 3,683 of 6,144 can stay - so at best
3,683 x 4 = 14,732 hits and **3,700 fills**, never 6,144. Reaching one fill per distinct slab needs
6,144 resident slots (17.0 GB of VRAM; 7.4 GB is free after KV and state) or a walk that puts a
layer's four slices together, which is a change to the pipeline's slice order rather than to supply.

**What is reachable today, and the bound is 1.7x, not 3.4x - my first arithmetic was wrong.** The
static set holds 3,683 of the 6,144 distinct slabs a rank, and the forward's 18,432 accesses are
6,144 x **3** (rank 2's own line: 9,216 hits of 18,432), not x 4. So a static, never-evicted set of
3,683 slabs caps the hits at 3,683 x 3 = **11,049**, which puts the fills at **>= 7,383** - a 1.7x cut
from 12,752 (bytes 35.258 -> ~20 GB, span 5.2 s -> ~3.0 s). Today's 5,680 hits are what the LRU gets
instead of 11,049, so the mechanism is still the right one and still the largest supply win available;
the number it buys is 1.7x and not 3.4x.

Reaching one fill per distinct slab needs either 6,144 resident slots (17.0 GB of VRAM against 7.4
free - impossible) **or** a **layer-major** walk that keeps a layer's slices adjacent: a layer's
working set is 512 x 2.77 MB = **1.4 GB**, which fits VRAM easily, so layer-major would give one load
per slab *and* larger grouped GEMMs. It interacts with the pipeline's fill term (9,271 ms, 47 % of the
262 k wall), so it is a separate arm to be priced against that term before anyone changes the order.

**Why the admission pass is not in this commit, stated precisely.** The weight the mass-victim rule
consumes had to be a **frequency** per slab, and the live counter the provider keeps
(`TierProvider.routed_bits`) is a **bitmap of distinct experts**, not a mass; the only frequency source
in the tree is `INFERNO_ROUTE_PROFILE`, a profile file, which the operator's constraint forbids. So the
change needs a new live per-slab counter plus a re-weight at every chunk boundary plus a default-policy
flip - three coupled edits on the supply path, none of which I can verify inside this turn's budget,
and an unverified replacement policy on the shipped path is exactly the kind of change that should not
be left behind. The mechanism (`SwapSet`'s fixed slots, `setWeights`, the mass victim walk) is in place
and the remaining work is the counter and the re-weight call.
