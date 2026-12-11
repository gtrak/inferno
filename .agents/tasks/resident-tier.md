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
