# Night ledger — 2026-12-11/12

Objective: the 232 k prefill average. Baseline 591 t/s (measured, 29 chunks, 6 samples) against
the peer engine's 3,882. Every entry carries the number it was accepted on.

## Landed tonight, with numbers

| commit | change | number | gate |
|---|---|---|---|
| `7c3074b` | gdn_prefill: cum/beta read one row a thread | 49.292 → **44.545 ms/launch (−9.6 %)** | md5 on out+state, both identical |
| `e0ca604` | GDN priced: family is 421.6 ms recurrence **+ 535.4 ms projections** | 23.2 TF = **42.7 % of m8n8k16 s8 (54.33 TF)**, floor 229 ms | counting |
| `8367340` | Arm 2 counted: 83 % of projections is staging/traffic | 219 GB/chunk → 489 ms, or L2-swept → 229 ms floor | counting |
| `889a138` | attention K ring, per-warp cp.async double buffer | qsa_attn **308.09 → 287.66 ms (−6.7 %)** | digest pair, KLD 0.05493 |
| `8947259` | live per-slab `mass` residency counter (no profile file) | wall **19,669.5 → 19,078.8 ms (−3.0 %)** | digest pair |
| `75d5beb` | 48-row per-layer `moe` table from the 232 k curve | contiguous spread **3.99×** | self-validating |
| — | k=2 placement search | **1.08×** spread, **7 boundaries, 1.17 GB** | search + greedy cross-check |
| `3c2ad89` | LayerSet refactor (WIP) — enables two runs/rank | 237 insertions, **inertness unproven** | pending |

## Refuted, with numbers (do not revisit)

- **Attention M=32**: digest-clean, 287.66 → **336.39 ms (+17 %)** despite QK chains 2→4. Chain starvation is not the stall.
- **Attention 32-key tile**: 3 remaining 64-key assumptions (tile_p span, mma_softmax_keys, partial-tile clamp) **and** 47→94 tiles doubles barriers — loses even if finished.
- **The ~100 ms of attention stall is not**: barriers (28 ns, measured from the V-slice differential), softmax (1 ms), smem round trip (0.6 ms), occupancy (V-slice +31 %), or ILP (M=32 +17 %).
- **Pinned-DRAM residency**: monotone worse at every size (0/8/38 GiB → 19,636 / 20,270 / 21,456 ms); tier 68 GB vs 62 GB RAM means the page cache is the best level.
- **GDN Arm 3's two routes**: 76,032 B either way; halving value columns doubles the 22 % dot matrix.
- **Whole-chunk residual over-allocation**: does not exist — `hyper_size` 10,240 × `tokens_max` 4,096 = 167,772,160 B is one slice already.

## Standing numbers

- 262 k chunk: **19,078.8 ms**, rank 3 hop wait 9,271 ms (**72.5 %** of the wall), moe spread **4.0×**.
- 232 k average: **591 t/s**, per full chunk **822 → 507** (decays with context).
- Device: **5,918 vs 1,951** ms per chunk (3.0×). QSA attention 1,888 (theirs 260), GDN 1,086 (417), hyper read 830 (166), indexer 863 (297), routed 994 (651).
- Gates: digests `3817c4a7752d9132` / `fcb9ded94cf95932`; KLD control reproduces **0.05493 / 92.20 % / 0.00679**.


## GDN closed (03:30)

| item | number | gate |
|---|---|---|
| shipped K-32 dense tile (`7cedb3a`), family | **1,087.75 -> 971.57 ms (-10.7 %)** | digests x2 each |
| four projections | 535.35 -> 462.13 (-13.7 %), 23.2 -> 26.9 TF | md5 / digests |
| K-32 isolated at qkv shape | **37.44 TF = 68.9 %** of its 54.33 TF `m8n8k16` ceiling (K-16 60.6 %) | isolated bench |
| context penalty | 37.44 TF isolated vs 26.9 TF in forward (72 %) | isolated bench |
| context penalty is NOT slice size | 4,096/8,192/16,384 = 37.36/37.41/37.46 TF; four 4,096 = +0.3 % over one 16,384 | bench |
| double buffer | **refuted at build**: `cp.async.cg` needs 16 B alignment, `q8_mma_row = 36` is 4 B -> misaligned address | runtime fault |

The 72 % isolation ratio is **eviction** (26 MB weight sweep vs 32 MB L2, 2.4 GB recurrence traffic
between projections) — a placement/scheduling lever, not a kernel one.

## Phase 2 queue (after placement)

1. hyper read 830 vs 166 (5.0×) · 2. indexer 863 vs 297 · 3. fp4 routed 994 vs 651 (400 TF, KLD-gated).
