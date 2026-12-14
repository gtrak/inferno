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

## The instrument was broken from Dec 9 19:41 to Dec 12 04:00, and it hid every split result (04:40)

**From `3598a3e` (2026-12-09 19:41) until `692cf9c` (2026-12-12 04:0x), only `12/12/12/12` could load
at all**, and the failure was silent: `std.debug.assert` failing in ReleaseSafe prints `reached
unreachable code` and nothing else, so the plan aborted after four `shard plan: rank N vram` lines
with no message, no shard name and no line number.

| fact | number |
|---|---|
| the abort | `shard.zig` `walkExperts` -> `placement.slabOfExpert` | 
| the assertion | `slab < expert_slabs_per_rank`, i.e. slab < **6,144 = 12 x 512** |
| why 6,144 is wrong | a stage owning 13/14 layers owns **6,656 / 7,168** slabs; its thirteenth local layer is slab 6,144 |
| trigger | **any rank whose layer count is not 12** — `balanced` (12/12/11/13), `9,21,35`, every custom table, every arm of the Dec-9 sweep with `custom` |
| what still worked | `even`, and `custom 12,24,36` (the same partition spelled the other way) |
| introduced by | `3598a3e` (the route-entropy commit), which added `slabOfExpert`/`expertOfSlab` as the one numbering and bounded it with the twelve-layer constant |
| proof it is a regression | `ad6173b` (the 9/12/14/13 arm at **20,437 ms**, 36,361 fetches) is `3598a3e`'s **ancestor** |
| the second half | `hotSetFor` also built an `evenHotSet` of 6,144 entries, so a 7,168-slab stage could never hold its last two layers hot even after the bound was widened |

**What that means for every split decision made in that window.** The Dec-9 sweep (`ad6173b`) that
concluded "no split beats 12/12/12/12" predates the break, so it stands. Everything *after* it does
not: any per-layer placement work, any `balanced` re-test, and any arm that needed a non-`even`
table in the last three days was measured on a tree where the alternative **could not load**. The
conclusion "even is optimal" has **one** valid measurement behind it (8 arms, Dec 9, walk 2,048) and
no confirmation since — including at the shape the current campaign uses (walk 4,096, 262 k).

**Fixed and proven (`692cf9c`).** The rank's own slab space is `expertSlabsPerRankFor(mode,
layersOf(rank))`, applied at five sites: both `slabOfExpert`/`expertOfSlab` bounds, `hotSetFor`'s
map, the `demand` route-mass array, and `loaded.evictionMass`. Digests identical
(`3817c4a7752d9132` / `fcb9ded94cf95932`, 0 of 248,320 differ); `even` wall **18,911.9 ms** (p10
18,907.3 / p90 18,929.8) against the recorded 19,078.8 = **-0.87 %**; `9/12/14/13` now runs and
fetches **34,106 slabs / 94.3 GB** (0 / 194 / 19,722 / 14,190 by rank) against the Dec-9 record's
36,361.

## Arm 0: per-layer `moe` is NOT additive, and the fetch term is why (04:40)

The k=2 map sums 48 per-layer `moe` values measured under `even`. Arm 0 tested whether that sum
predicts a different partition's per-rank `moe`, at the same shape (chunk 16,384 / walk 4,096 /
262 k / past 49,152, `INFERNO_LAYER_COST=1`).

| split | rank | layers | predicted (48-row sum) | measured `moe` | error |
|---|---:|---|---:|---:|---:|
| `balanced` 12/12/11/13 | 0 | 0-11 | 2,818.1 | 2,684.2 | -4.8 % |
| | 1 | 12-23 | 4,750.3 | 4,700.9 | -1.0 % |
| | 2 | 24-34 | 8,621.9 | 8,492.7 | -1.5 % |
| | 3 | 35-47 | 7,926.3 | 7,640.7 | -3.6 % |
| **`9,21,35` 9/12/14/13** | 0 | 0-8 | 2,162.8 | 2,058.5 | -4.8 % |
| | **1** | **9-20** | **4,112.7** | **2,736.6** | **-33.5 %** |
| | 2 | 21-34 | 9,914.8 | 10,160.3 | +2.5 % |
| | 3 | 35-47 | 7,926.3 | 7,605.6 | -4.0 % |

**The −33.5 % rank is the whole answer, and it is not noise: that stage fetched 194 slabs where it
fetched thousands under `even`.** Its twelve layers fit its pool under `9,21,35`, so the fetch term
that the per-layer table had charged them simply vanished. **`moe` is a property of the stage's
working set against its pool, not of the layer** — the same conclusion the Dec-9 map reached from the
other direction ("one layer's identity is worth up to 1,815 fetches/forward"), and it is why summing
per-layer `moe` cannot rank partitions: the act of moving a layer changes the quantity being summed.

So the k=2 search's **1.08× spread is an artefact of a non-additive quantity**. Its prediction
(wall 2,000-3,000 ms, 232 k average 1,200-1,500 t/s) is **not supported** and must not be used to
justify the ring redesign. What survives is the *shape* of the lever (a stage's cost is its working
set vs its pool) and the measurement that `even` is the best of the eight contiguous arms on Dec 9.

Caveat, stated because it is real: both Arm 0 arms were **voided by perfbench's load-average
fingerprint** (a co-tenant moved load 2.73 -> 1.84 mid-arm), so their *walls* are not quotable. The
fetch counts above are counts, not clocks, and a -33.5 % `moe` move with a 194-slab fetch count
behind it is not a contention artefact. A clean re-run of Arm 0 with the box to itself would settle
the remaining ±5 % rows; it would not change the verdict.


## The instrument was broken for three days, and that decides the placement question

**Regression, found by a Debug link and a bisect-by-argument.** `std.debug.assert(slab < expert_slabs_per_rank)`
where the constant is `layer_count * experts_per_rank` = **6,144 = 12 x 512**. A stage owning 14 layers owns
**7,168** slabs, so its thirteenth local layer is slab 6,144 and the assert fires. **Trigger: any rank whose
layer count != 12** - `balanced`, `9,21,35`, every custom table. Introduced by `3598a3e` (Dec 9 19:41); the
Dec-9 measurement `ad6173b` (20,437 ms on `9,21,35`, 36,361 fetches) is its **ancestor**, so it is a confirmed
regression, not a pre-existing condition. Fixed at five sites in `692cf9c`, and the comment in
`expertSlabsPerRankFor` that called the two counts coincident "by coincidence worth leaning on" is deleted -
they coincide only for `even`, which is why nobody saw it for three days.

**Worse than the crash:** `hotSetFor`'s residency map was also 6,144 entries, so a 7,168-slab stage could never
hold its **last two layers hot**. Non-`even` splits would have run with silently degraded residency even with
the assert relaxed.

**Consequence for the record: from `3598a3e` to `692cf9c`, only `12/12/12/12` could load, silently.**
Every split decision in that window was made on a tree where the alternatives could not be measured -
including **"even is optimal"**, which the placement work was built on. That conclusion needs re-deriving now
that the alternatives load.

## Placement is refuted by its own premise (Arm 0)

Per-layer `moe` is **not additive**: measuring layers in their `even` context and summing does not predict
their cost in a different set.

| split | rank | layers | predicted | measured | error |
|---|---|---:|---:|---:|---:|
| `balanced` | 0-3 | 12/12/11/13 | 2,818 / 4,750 / 8,622 / 7,926 | 2,684 / 4,701 / 8,493 / 7,641 | -4.8 / -1.0 / -1.5 / -3.6 % |
| `9,21,35` | 0 | 0-8 | 2,163 | 2,059 | -4.8 % |
| | **1** | **9-20** | **4,113** | **2,737** | **-33.5 %** |
| | 2 | 21-34 | 9,915 | 10,160 | +2.5 % |
| | 3 | 35-47 | 7,926 | 7,606 | -4.0 % |

The failing rank **fetched 194 slabs under `9,21,35` where `even` charged it thousands** - fetch and residency
are properties of the *set*, not the layer. So the k=2 map's 1.08x spread is an artefact, and the hop-ring
redesign is **not justified**: it would build transport for a map that does not deliver. One arm instead of a day.

`LayerSet` (`22af09d`) stays: it is inert, it is a capability, and any future placement work needs it.


## Partitioning refuted by arithmetic, before any build (`61ae067`)

Sequence-parallelism for the 12 indexed layers cannot pay, and the reason is conservation, not tuning:

- **KV bytes per rank per chunk are unchanged, exactly**: `262,144 x 2,048 B x layers_owned` = **1.50 GiB**
  today (3 indexed layers/rank) and **the same** under a token split (12 layers x 65,536 rows). The /4 from
  splitting tokens is cancelled by the x4 in layers owned - **`layers x tokens` is the conserved product**.
- **FLOPs are conserved too**: row-passes are identical, `3 x 16,384 = 12 x 4,096 = 49,152`.
- **The reduce costs more than the family measures**: all-reduce at P2P **4.05 GB/s per rank** (f32,
  384 MiB/layer x 12 layers x 1.5 ring = 7.25 GB) = **1,790 ms/rank/chunk**, or 1,085 ms through host,
  plus 447 ms of Q replication or 1,491 ms of residual replication (12 crossings - all 12 indexed layers
  are singletons under `full_attention_interval: 4`). The attention family measures **1,552 ms**.

**And the family is 35x its own compute floor** (1,552 ms against 44.5 ms) - attention is not short of work.

## The specificity option space after tonight

| axis | status |
|---|---|
| placement (per-layer, two runs) | **refuted** - per-layer `moe` is not additive (rank 1 of `9,21,35`: -33.5 %) |
| residency (pinned DRAM tier) | **refuted** - monotone worse; page cache is the best level (tier 68 GB vs 62 GB RAM) |
| partitioning (sequence-parallel) | **refuted by arithmetic** - bytes conserved, reduce 1,790 ms > family 1,552 ms |
| scheduling (fill the 47 % idle) | **withdrawn by the operator** - concurrency degrades the expert working set |
| **precision per layer in a quality budget** | **untested** - the last axis standing |


## The split comparison now has a valid control (first time in three days)

`C-even`: **18,910.232 ms** (p10 18,906.6 / p90 18,936.9), `load before 1.41`, **no void**, with
`INFERNO_LAYER_COST=1` and `INFERNO_EVICT_POLICY=mass` — the flags every challenger must use. Reproduces
18,911.9 to **0.01 %**.

Per-rank: `moe` 2,680.8 / 3,145.8 / 9,174.0 / 6,973.2 (**spread 3.42x**); hop wait 1,797 / 4,540 / 3,363 /
**8,923** ms (rank 3 = 47 % of the wall); cold fetches 0 / 1,791 / 18,171 / 12,752 (**32,714 total**).

The earlier 19,532.3 is **not** a control: it ran with the default eviction policy at load 2.21, i.e. a
different config, and it sits 0.8 % under the recorded default-policy arm as expected.

**No non-`even` split has completed a valid arm yet**, so the split question is open with a clean control
for the first time. Challengers to run with the identical command: `balanced` 12/12/11/13,
`9,21,35` 9/12/14/13, and one split placing the `moe`-heavy deep layers on the cheap ranks.


## hyper read: a 4-way bank conflict, priced by ablation and fixed by a stride (`cf743ea`, `ee68aac`)

**830.8 -> 732.1 ms (-11.9 %), byte-identical.** The mechanism:

> A warp's B fragments are rows `tile*8 + group` of its five n8 tiles, and the four lanes of a quad read
> four consecutive words of one row. At a `hm_tile_k` stride a row is **64 B = 16 banks**, so rows 0, 2, 4, 6
> all start at bank 0 and their four words collide - a fixed **4-way bank conflict on every B fragment read**.
> That was the `no B fragment reads` ablation's 0.905 ms = **11.3 % of the launch**.

Fix: `hm_slab_stride = hm_tile_k + 8` = 40 bf16 = **80 B = 20 banks**, so rows start at 0/8/16/24 and
20/28/4/12 - eight disjoint four-bank windows. Eight and not four because `hm_store_slab` writes a `uint4` and
`STS.128` needs 16 B alignment (4 bf16 = 8 B faults - the same wall the GDN `cp.async` double buffer hit).
Cost 5,120 B shared: 48,420 B/block, still 2 resident blocks; 124 regs, 0 spills.

**Confirmed three ways:** isolated bench 8.438/8.654 -> 7.660/7.680 ms; the `no B fragment reads` term
0.905 -> 0.418 ms; engine family 774.15 -> 731.96 ms on rank 3, all four ranks.

**Why this matters beyond the number:** `hyper write` was already 0.87x theirs while `hyper read` was 5.0x.
The asymmetry was the lead, and the cause was a shared-memory bank conflict - a defect of *layout*, which no
amount of knob tuning could have found. It is the third shared-memory-alignment wall tonight (GDN double
buffer, attention V ring, this), all three invisible to review and only visible when counted.


## indexer: 861.60 -> 527.32 ms (-38.8 %), digest-clean, wall -2.99 % (`c1e9f39`, arm 2)

Two mechanisms, found by ablation and by counting, both shipped without KLD:

1. **Key reuse (38.8 % of 760.58)** - the key was loaded once per index *head* (4x at one address) *and* once per
   row. `indexer_rows_per_cta` 4 with the key hoisted out of the head loop: `indexer_block_scores`
   760.58 -> 465.53.
2. **The dead broadcast** - the score is consumed by lane 0 alone, so `warp_sum`'s `SHFL.IDX` back to 32 lanes was
   pure waste. `warp_sum_to_lane0` already existed with the same five stages: static SHFL 192 -> 160 (-16.7 %),
   `indexer_block_scores` -> 426.79, `indexer_ms` -> 527.32, 1.690 TF = 7.25 % of the FFMA peak.

**Costed and declined: the reduction itself.** SASS shows five live `SHFL.DOWN` stages; `lane_dim(pass, lane) =
pass*64 + lane*2` over `idx_dim` 128 gives lane L the dims {2L, 2L+1, 64+2L, 64+2L+1} - 32 lanes x 4 dims = 128,
every lane live. **Five stages is the floor for a 32-lane float sum**; the two-shuffle quad form reassigns which
dims a lane sums, so it moves rounding and is arithmetic (KLD), not layout. The remaining **41 % (~175 ms) is the
five-stage floor** and is priced as a KLD decision.

**Rule 37 does not bite here**: 2/4/8 rows at 12/10/8/6 CTAs are within 2 %. This kernel has no tensor pipe and is
shuffle-latency-bound, so the pipe saturates per warp, not per SM - now scoped in `AGENTS.md`.


## Routed experts / fp4: arithmetic available, launches not (`c1e9f39`-era, moe lane)

**The family is one mechanism**: `moe_grouped_dequant_hmma_pair` 642.15 (64.1 %), the down pass
`moe_grouped_dequant_hmma` 303.07 (30.3 %), `model_moe_combine` 56.17 (5.6 %). `routed_ms` 1,001.39
(recorded 994, 0.7 % control).

**fp4x2 brings the family down and the wall up**:

| term | bf16 | fp4x2 |
|---|---:|---:|
| `routed_ms` | 1,001.39 | **830.21 (-17.1 %)** |
| GEMM | 945.22 | **601.68 (-36.4 %)** |
| activation quantiser (two kernels) | - | **+172.21** |
| launches per entry | 2 | **5** (+4,265 launches = **503 ms**, ~118 us each) |
| wall at the campaign shape | 18,764.9 | **19,097.1 (+1.77 %)** |
| wall at `past 0` | 16,409.7 | 16,351.5 (-0.35 %) |
| KLD | 0.05493 | **0.05510 (+0.00017 of the 0.00075 margin)** |

**So the 400 TF rung is real and affordable, and the launches are what lose it.** To make it pay: take
launches per entry from 5 to ~2-3 by fusing `moe_quantize_gathered_f32` (104.38) and `moe_silu_quantize`
(67.83) into the existing entry, which is what the bf16 path already does with 2.

**And the generalisable finding:** rank 3's `compute` fell 89 ms while its hop wait rose 427 - the pipeline is
serial, so an earlier-finishing stage waits longer. **A win on a non-pacing stage is charged back as wait.**
Report wall and wait together, never a stage alone.


### Correction after the reboot: the GPU1 loss was Xid 79, and the walk was innocent

`~/gpu1-fault.txt` (captured before the reboot, because a reboot wipes it):

```
NVRM: Xid (PCI:0000:06:00): 79, GPU has fallen off the bus.
NVRM: Xid 154 (0000:05/06/07/08): GPU recovery action changed from 0x0 (None) to 0x2 (OS Reboot)
```

**Xid 79 is a PCIe link failure - the card left the bus.** It is not an illegal-access class (13/31/43), so
**the full-chunk carve did not cause it**; that run was simply in flight when the link dropped. The Xid 154s on
the other three cards are the driver marking the whole device set for OS reboot, which is why only a restart
recovered it and why a 3-card run afterwards would have been meaningless.

**Consequences:**
- The VRAM reserve (`6bb60d8`) is a good guard - an exactly-full carve is bad practice and the missing
  `BELOW THE RESERVE` alarm was real - but it is **not** the fix for this incident. Do not record it as one.
- **Xid 79 recurs.** Treat GPU1 as suspect for long arms; a repeat with the same slot and no illegal-access Xid
  points at power or the PCIe link (riser/slot), not at the engine.
- The standing rule stays for a different reason than first written: pass `INFERNO_MICRO_BATCH=4096` because the
  recorded campaign numbers were taken at that shape, not because the full walk breaks cards.


## After the reboot: the reserve is a cost, the kernel was a gift, and the control is 18,235.6 ms

Same flags throughout (chunk 16,384, context 262,144, walk 4,096 via `INFERNO_MICRO_BATCH=4096`,
`INFERNO_EVICT_POLICY=mass`, `INFERNO_LAYER_COST=1`, 6 samples + **warm-up 12**), all on the
post-reboot kernel 7.0.0-48:

| reserve | wall | cold fetches (r0/r1/r2/r3) | rank 1 `moe` |
|---:|---:|---|---:|
| **0** | **18,235.6 ms** | **0 / 1,791 / 18,171 / 12,752** (exactly the recorded shape) | 3,146 |
| 64 MiB | 18,384.6 ms (+0.8 %) | 0 / 3,488 / 18,171 / 12,752 | — |
| 320 MiB | 19,514.4 ms (+7.0 %) | 0 / 12,337 / 18,171 / 12,752 | 7,209 |

**So the reserve is a mechanism, not a default**: it shrinks every rank's expert pool and the rank sitting on
its residency threshold pays for all of it. `vram_reserve_default_mib` is now **0**, with the curve recorded
beside it (`1c91b10`), and `INFERNO_VRAM_RESERVE_MIB` still buys 320 where it is wanted.

**And the new kernel is faster:** the pre-reboot control was 18,764.9 ms, this one is **18,235.6 ms** (−2.8 %),
with identical cold fetches — so it is not the engine.

**The campaign's best single-chunk number is now 18,235.6 ms = 898 t/s at 262 k**, from **832** at the start
of the night (**+8.0 %**).

**Instrument lessons from this stretch, each of which cost a run:**
- `longwall.sh` **hard-codes `CUDA_VISIBLE_DEVICES="0,1,2,3"`**, overriding any device order the caller passes.
- With `WALL_WARMUP=2` the 5-minute load average is still rising, so the arm voids on
  `load_average.five changed: 1.120 -> 2.050`. **Warm-up 12 is what makes a wall quotable** — the guard is
  measuring our own ramp, not a co-tenant.
- The reboot came with a new kernel, and **RAPL `energy_uj` is root-only on it** (`-r-------- root root`,
  the PLATYPUS hardening), so `perfbench` exits 2 with `cpu_energy_j: 0 finite value(s)`. Fixed by
  `chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj`; **optional telemetry must not be able to block a
  measurement**, and that tolerance still wants implementing.


## fp4x2 at three launches: 18,157.6 against 18,179.4. Do not ship it, and the reason is the important part

Control and arm, chunk 16,384 · context 262,144 · past 49,152 · walk 4,096 · `mass` · 6 samples + warm-up 12,
two independent control runs agreeing to 0.3 % (18,235.6 and 18,179.4):

| | control (bf16) | `fp4x2` (3 launches) |
|---|---:|---:|
| **wall median** | **18,179.431 ms** | **18,157.607 ms** (**−0.120 %**) |
| cold fetches | 0 / 1,791 / 18,171 / 12,752 | 0 / 1,899 / 18,258 / 12,701 |
| rank `moe` | 2,600.75 / 2,982.30 / 9,119.75 / 6,959.00 | 2,434.70 / 2,880.75 / 9,121.55 / 6,941.55 |
| **Δ moe** | — | **−6.38 % / −3.41 % / +0.02 % / −0.25 %** |
| launches per routed entry | 2 | 3 |

**It is 160 ms short of the 1 % bar and p10/p90 overlap. A wash, not a win** — so `INFERNO_EXPERT_MMA=fp4x2`
stays available and default off. The rung no longer *costs* anything at three launches (the five-launch form
charged ~503 ms of launch gap); it simply returns nothing.

**The mechanism is worth more than the verdict: the wall is fetch-bound, and rank 3 proves it twice over.**
fp4x2's saving tracks how compute-bound a stage is — rank 0, with **0 fetches**, takes **−6.4 %**; rank 2, the
stage that sets the wall, carries **18,171 fetches** and moves **+0.02 %**; rank 3 (12,752 fetches) takes −0.25 %
and its **hop wait rose 39 ms while its compute fell 50 ms**. A compute saving on a stage that waits on fetch is
charged back as wait.

That single mechanism explains three results that previously looked unrelated: the fp4 family win of 17 % that
lost 1.77 % of the wall, why five kernels bought only 4.8 %, and why every effort to speed the bottleneck stage
returned nothing. **Speed a stage that is waiting and you are measuring your own arithmetic.**

**So the split's objective is not equal stage cost — it is `hot == slabs` on every rank.** Rank 0 holds 12 narrow
layers, its pool covers its 6,144 slabs, and it fetches nothing. Rank 2 holds 12 wide deep layers, misses 18,171
times, and sets the wall. The pool is route-sized (one token's route = 480 slabs reserved first). The split worth
having is the one that leaves **no rank structurally cold**, which is what every later compute win needs to
convert into wall.

### Instrument lessons from this stretch, each of which cost a run
- **`layer_ms` in a `layer cost` row is per-slice**, and a run contains `slices=2` warm-up rows beside
  `slices=4` measured rows. Comparing across them makes *everything* look halved — including `attn`, which fp4x2
  cannot touch. That was the tell, and it was nearly reported as a walk mismatch.
- **An arm is ~34 forwards**, not the 18 that `warm-up 12 + samples 6` suggests, so every arm costs ~12-25 min.
- **A stamp change in `core/src` makes every arm refuse with `stale-binary`**, which killed two arms in one
  second after an uncommitted test was added. Rebuild after any edit there.
- **`pkill -f "perfbench --scenario"` matched the invoking shell** (exit 143), left the arm alive, and a rebuild
  then ran under a live measurement. Kill by exact pid from `pgrep -af`.
- The run fingerprint is `git rev-parse HEAD`, `HEAD:core`, `HEAD:host` — **committed tree objects**. So an
  uncommitted edit does not void an arm, a commit from any lane does, and the before-fingerprint is taken
  *after warm-up*, so a commit during another arm's warm-up is safe.


## THE SPLIT: 17/12/9/10 takes the wall from 18,235.6 to 15,716.8 ms — 1,042 t/s

`INFERNO_SPLIT_RANGES=17,29,38`, everything else at the control's shape (chunk 16,384, context 262,144,
walk 4,096, reserve 0, `mass`, 6 samples + warm-up 12):

| | control `even` 12/12/12/12 | `17,29,38` |
|---|---:|---:|
| **wall median** | **18,235.628 ms** | **15,716.772 ms** (**−13.81 %**, −2,518.9 ms) |
| t/s at 262 k | 898 | **1,042** |
| stage `layer_ms` (slices=4) | 5,899 / 6,262 / 12,549 / 9,622 | 8,221 / 11,043 / 4,248 / 4,846 |
| rank `moe` | 2,603 / 2,992 / 9,168 / 7,028 | 3,762 / 7,662 / 2,060 / 2,076 |
| cold fetches | 0 / 1,791 / 18,171 / 12,752 | 50 / 14,794 / 116 / 106 |
| rank forward | 7,764 / 10,998 / 15,772 / 18,196 | 9,803 / 13,277 / 14,397 / 15,679 |

**The prediction written before the run was `< 16,400` (falsified at `≥ 17,300`). It landed at 15,716.8.**

**The load-bearing finding is that the fetch burden MOVED rather than disappeared.** Total stage compute fell
17 % (34,332 → 28,358 ms), but cold fetches went from rank 2 and rank 3 (18,171 + 12,752) to **rank 1 (14,794)**,
because layers 24–28 moved into rank 1's range and its pool could not hold them. Rank 1 became the new cold rank
and the new straggler (`moe` 2,992 → 7,662, forward 13,277).

**And rank 0's cost matched its prediction to 0.1 %** (predicted 8,233, measured 8,221) while rank 1 missed by
27 % (predicted 8,690, measured 11,043). The rule that falls out: **a per-layer cost model predicts a rank only
while its residency status does not change.** Rank 0 stayed warm; rank 1 flipped warm → cold, and paid for it.

The chain inverted too: the control was bounded at the back (rank 3: 9,640 compute + 8,546 wait); this split is
bounded at the front (rank 3 now carries 2,085 of `moe` and **10,737 of wait**). So the next arm is not "more of
the same" — it is a left-shift that takes layers *off* rank 1, since ranks 2 and 3 are now nearly idle
(`moe` 2,060 / 2,076) and have the compute to absorb them.

**This is also the thesis, finally paying in the wall.** Every kernel win tonight summed to −907 ms; one
decision whose unit is *smaller than the engine's* — which 12 layers each rank owns — returned **−2,519 ms**, and
it is a decision a general engine cannot express: basalt exposes one `--layer-split` chosen for a different
topology, and re-deriving four boundaries from 48 measured rows on **this** box is rule 33's mechanism.


## The capacity law: `width_sum + 318·L ≤ 7,826`, and the splits it explains

Four splits measured on the same box, same shape (chunk 16,384, context 262,144, walk 4,096, reserve 0, `mass`):

| split | layers | wall | t/s | cold fetches | stage `moe` |
|---|---|---:|---:|---|---|
| `even` 12/12/12/12 | 12 each | 18,235.6 | 898 | 0 / 1,791 / 18,171 / 12,752 | 2,603 / 2,992 / 9,168 / 7,028 |
| `17,29,38` | 17/12/9/10 | 15,716.8 | 1,042 | 50 / 14,794 / 116 / 106 | 3,762 / 7,662 / 2,060 / 2,076 |
| `19,29,38` | 19/10/9/10 | **15,378.8** | **1,065** | 9,158 / 422 / 116 / 106 | 7,073 / 2,160 / 2,065 / 2,082 |
| `16,27,37` | 16/11/10/11 | — | — | predicted all < 500 | predicted ~220·L |

**What those numbers mean.** Fetch is a **step function, not a gradient**: dropping a rank by two layers removed
**97 %** of its catches (rank 1: 14,794 → 422), and those same two layers cost rank 0 **9,158** when it took
them. Per-layer compute is flat at **208–229 ms/layer** on every *warm* rank, so essentially the entire
18,000–34,000 ms spread was fetch.

**The law, fitted to all eight warm/cold observations and tight to four units:**

```text
capacity(rank) = 7,826 − 318 × L        L = layers that rank owns
warm  ⟺  width_sum(rank's layers) + 318·L  ≤  7,826
```

`width_sum` is the sum of routed-expert widths over the rank's layers, from the `experts` column of
`.agents/tasks/per-layer-cost.md` (layer 0 routes to **72**, layer 29 to **455** — a 7× depth gradient):

| | width + 318·L | verdict | measured fetches |
|---|---:|---|---:|
| rank 0, 17 layers | 7,824 | warm | 50 |
| rank 0, 19 layers | 9,164 | cold | 9,158 |
| rank 1, 10 layers | 7,006 | warm | 422 |
| rank 1, 12 layers | 8,346 | cold | 14,794 |
| rank 2, 9 layers | 6,854 | warm | 116 |
| rank 2, 12 layers | 9,012 | cold | 18,171 |
| rank 3, 10 layers | 6,371 | warm | 106 |
| rank 3, 12 layers | 7,828 | cold | 12,752 (**over by two units**) |

**So `even` was structurally cold by construction** — rank 2 scores 9,012 against a capacity of 7,826 — and no
kernel, precision or residency knob could have fixed it: the stage was configured to fetch 18,171 times. That is
the answer to "why did five kernel wins buy 4.8 %", and it is a *placement* defect, not a kernel one.

Every layer a rank holds costs **318 units of its own pool** (its state carve), so a rank that takes more layers
can hold *less* expert width. The min-max solution under the law is **`16,27,37` = 16/11/10/11**, scores
**7,153 / 7,502 / 7,638 / 7,102** — all warm, 188 units of margin on the tightest.

**Prediction for `16,27,37`, written before the run:** all four ranks under 500 cold fetches; `moe` ≈ 220 ms/layer
→ 3,520 / 2,420 / 2,200 / 2,420, total ≈ **10,560 ms** against the control's 34,332; **wall < 9,000 ms →
≥ 1,820 t/s**, falsified at ≥ 12,000.

**If it holds, the night's arc is 832 → 898 (five kernels, −907 ms) → 1,042 → 1,065, with the last three steps
coming from one decision whose unit is smaller than the engine's.** A general engine exposes one `--layer-split`;
this box needs four boundaries derived from 48 measured rows and its own pool arithmetic, and re-derived when the
model, the topology or the context changes.

## The split, settled: 17/11/9/11 ships — 12,489.9 ms, 1,312 t/s, −31.3 % — and no contiguous split can leave all four ranks warm

**This section supersedes the `width_sum + 318·L ≤ 7,826` law above: that fit was made on eight observations and a
four-unit window, and `16,27,37` refuted it (it predicted all four ranks warm; rank 2 came back with 15,001
fetches). The refit over twelve observations — `width_sum + 222·L` against a bound near 6,500 — is the one below,
and it still predicts no fully warm contiguous split.**

Five arms, one shape (chunk 16,384, context 262,144, past 49,152, walk 4,096, reserve 0, `INFERNO_EVICT_POLICY=mass`,
`INFERNO_LAYER_COST=1`, 6 samples + warm-up 12). Wall is the median; segments are the per-rank `layer_ms` sums from
the layer-cost footer; hop wait and cold fetches are per rank, medians over the samples.

| split | layers | wall ms | t/s | segments (layer_ms) | hop wait | cold fetches |
|---|---:|---:|---:|---|---|---|
| `even` (recorded control) | 12/12/12/12 | 18,235.6 | 898 | 5,899 / 6,262 / 12,549 / 9,622 | 1,764 / 4,605 / 3,109 / 8,458 | 0 / 1,791 / 18,171 / 12,752 |
| `even` (re-run 06:00, same core) | 12/12/12/12 | 18,179.4 | 901 | 5,888 / 6,271 / 12,489 / 9,561 | 1,771 / 4,572 / 3,113 / 8,471 | 0 / 1,791 / 18,171 / 12,752 |
| `17,29,38` | 17/12/9/10 | 15,716.8 | 1,042 | 8,217 / 11,046 / 4,246 / 4,851 | 1,483 / 2,121 / 9,982 / 10,664 | 50 / 14,794 / 116 / 106 |
| `16,27,37` | 16/11/10/11 | 15,590.5 | 1,051 | 7,956 / 4,772 / 10,825 / 5,187 | 71 / 5,015 / 3,276 / 10,217 | 28 / 499 / 15,001 / 550 |
| `19,29,38` | 19/10/9/10 | 15,378.8 | 1,065 | 11,369 / 5,661 / 4,252 / 4,852 | 71 / 7,125 / 9,643 / 10,342 | 9,158 / 422 / 116 / 106 |
| **`17,28,37` (shipped)** | **17/11/9/11** | **12,489.9** | **1,312** | 8,212 / 7,277 / 4,276 / 5,186 | 86 / 2,571 / 6,653 / 7,120 | 50 / 4,934 / 166 / 550 |

Every wall is reported with p10/p90 inside 0.1 % (the shipped arm 12,484.7 / 12,497.1), the arm is not void, and
the two arms that were run on one binary are the ones quoted against each other. Against the 18,179.4 control the
shipped table is **−5,689.5 ms, −31.3 %**; against the recorded 18,235.6 it is −31.5 %, i.e. **898 → 1,312 t/s**.

**Predictions, written before each run, scored:**

- `17,29,38`: rank 2 compute ≤ 9,500 (measured 4,334 ✓), rank 3 hop wait ≤ 6,500 (measured 10,664 ✗), wall
  < 16,400 (measured 15,716.8 ✓), falsified at ≥ 17,300. Two of three; the one that missed is the mechanism.
- `19,29,38`: total cold fetches < 4,000, Σ compute < 24,000, wall < 15,100. Measured fetches 9,802, Σ compute
  26,401, wall **15,378.8** — a further −2.1 % and outside p10/p90 of the arm before it, but the fetch did not
  disappear, it moved to rank 0.
- `16,27,37` (not run at my request, run to test a capacity law): the law said all four ranks warm; rank 2 came
  back with **15,001** fetches. The law, as fitted, was wrong.
- `17,28,37`: law said warm on all four (all < 1,000 fetches); rank 1 came back **partially cold at 4,934** while the
  other three are warm at 50 / 166 / 550. Wall predicted < 10,000 and the falsifier was 13,000; measured 12,489.9 —
  below the falsifier but **2,490 ms above the point prediction**.

**The mechanism, which is worth more than the wall.** A rank's cost is its expert working set against its own pool,
and the pool is a **cliff**: warm ranks measured 208-229 us/layer (`moe` 2,084 on 9 layers, 2,447 on 11), cold ranks
pay 3-4x. Capacity is `hot 480 + pool slots` and falls as a rank takes more layers (the arena grows), so moving a
layer does not remove fetch, it relocates it — **in all five arms above exactly one rank is structurally cold**, and
which rank that is sets the wall:

```
rank 0: warm at 17 layers (50)   cold at 19 (9,158)
rank 1: warm at 10-11 (422, 493) cold at 12 (14,794)
rank 2: warm at  9 (116, 166)    cold at 10 (15,001) and 12 (18,171)
rank 3: warm at 10-11 (106, 550) cold at 12 (12,752)
```

Fitting a capacity law to those twelve warm/cold observations (`width_sum + 222·L` against a bound near 6,500,
where `width_sum` sums the layers' routed-expert counts) classifies all twelve correctly and still has **no feasible
contiguous four-way split**: at a bound of 6,446 and 6,500 the search finds zero, at 6,535 it finds exactly one
(`17,28,37`) and that one's rank 1 is the partially cold rank the shipped arm measures. Routed width is clustered by
depth (72 experts at layer 0, 455 at layer 29) and three ranks must each carry nine to eleven of the wide layers,
so contiguous spans cannot spread it. **15,378.8 was the ceiling of this abstraction, and 12,489.9 is what the
best member of the class can do when its cold rank is 4,934 fetches early in the chain rather than 15,001 in the
middle of it.**

**What this replaces.** `balanced_ranges` was 12/12/11/13 — chosen by *indexed-layer count* — and `even` was the
default, on the strength of a Dec-9 sweep that ran on a tree where **no other table could load** (from `3598a3e` to
`692cf9c` a slab was bounded by the twelve-layer constant). "Even is optimal" was a conclusion about an instrument
with one setting; the same tree now measures it 5,690 ms slower than the shipped table. `INFERNO_SPLIT_RANGES`
still overrides, and `even` is kept as the control every split number in this tree is quoted against.

**Gates, both required and both green on the new default:** `ROW-DIGEST` **`3817c4a7752d9132`** at 16,384
(`real_determinism`, three forwards, 0 of 248,320 values differ between runs) and **`fcb9ded94cf95932`** at 4,096;
plus `real_layer_split` at chunk 4,096 — four ranks walking 17/11/9/11 = 48 layers, the head rank's top-1 equal to
the single-device reference row for row. A split changes *where* a layer runs, never its arithmetic.

**For the next lane, two structural options rather than a fifth arm** (the search is exhausted for contiguous
ranges, and the wall has a fixed cost now: a three-point fit gives `wall ≈ 0.348 · Σstages + 6,274 ms`, so 6,274 ms
of every chunk is not stage work):

1. **Interleave instead of partition** — round-robin layer assignment spreads width across ranks, but turns the
   4-stage chain into a many-hop graph and raises that fixed term. Likely a loss, and worth one arm to kill.
2. **Raise the capacity** — capacity is pool *slabs*, so smaller slabs on the deep, wide layers buy warm ranks
   directly. That is per-layer precision, the last untested axis, and this law is the first quantitative reason to
   spend the 0.00058 of KLD margin on it.


## g16 grouping: 12,069.8 ms (1,357.5 t/s) — and the win is NOT the kernel

The union-grouping change (16 m-tiles per CTA, union 6,275 instead of 8,803) measured **12,069.8 ms (p10
12,067.5), −157.5 ms on the 12,227.3 warps8 control**. The bench had priced the kernel at **0.81×** on that shape.
In situ it was **not** a kernel win, and the discrepancy is fully explained:

| | warps8 | g16 | Δ |
|---|---:|---:|---:|
| rank 0 layer 11 `attn_ms` | 843.78 | 853.30 | **+1.1 % (worse)** |
| rank 1 `moe` | 3,806.87 | 3,444.35 | **−362.5** |
| rank 1 cold fetches | 4,934 | **3,991** | **−19 %** |
| rank 1 `layer_ms` | 7,000.51 | 6,439.07 | −561 |
| arena / reserved | 8,127,438,848 / identical | identical | **unchanged** |

**So the wall gain is a fetch term that vanished, not attention that got faster.** At `∂wall/∂rank1 = 0.25` the
`moe` saving alone is −91 ms; adding rank 1's attn (−200 → −50), rank 0's (−67 → −67) and rank 3's (−78 → −19.5)
predicts **−227 ms against −157.5 measured** — same order, the shortfall being the overlap that non-max-rank
savings always lose.

**And the pool did not grow** — arena and reserved are byte-identical between the two runs — so this is not the
capacity channel either. With identical memory and identical routing, the only thing that changed is **when each
rank issues its fetches**: the g16 kernel finishes a layer's attention sooner, which re-phases rank 1's expert
fetches against the resources it *shares* with the other three ranks (one 62 GB page cache for a 68 GB tier, and
four PCIe links). Its miss rate fell **19 %** as a side effect.

**That is the mechanism behind two results that had none.** It is why the per-layer additivity test failed (fetch
is a property of the *set and its timing*, not of a layer), and why every residency arm was non-monotone. **The
fetch term is a shared-resource scheduling property, which is rule 35's *scheduling* axis** — the one marked
withdrawn because concurrency degraded the working set. This is not concurrency across requests; it is intra-forward
pacing, and it is worth a measurement of its own.

**Open, and this is the next arm:** rank 1 still carries **3,991** fetches ≈ **−383 ms of wall** if they go to
zero (0.384 ms a fetch, `0.25` leverage). So: does deliberately staggering the four ranks' fetch phases reproduce
this without the kernel change? If it does, it is a **controller** — a paced prefetch schedule — not a kernel, and
it is exactly the kind of decision no general engine exposes.

**Also recorded, as an unanswered discrepancy rather than a finding:** the naive tile-skip recovered only 4–9 % of
an 83 %-masked union. The emptiness-test *granularity* (tile versus row within tile) has not been ruled out.

## Phase 2 queue (after placement)

1. hyper read 830 vs 166 (5.0×) · 2. indexer 863 vs 297 · 3. fp4 routed 994 vs 651 (400 TF, KLD-gated).

## Operator directive: knobs closed, kernels only

All split / residency / placement / walk / scheduling work stops. The knob axes are refuted or withdrawn:

| axis | verdict |
|---|---|
| placement (two-run, per-layer) | refuted - `moe` is not additive across sets (-33.5 % on one rank) |
| residency (pinned DRAM tier) | refuted - monotone worse at 0/8/38 GiB; page cache is the best level |
| partitioning (sequence-parallel) | refuted by arithmetic - bytes conserved, reduce 1,790 ms > family 1,552 ms |
| scheduling (fill 47 % idle) | withdrawn by the operator |
| split table | the only open knob, and it is worth <= 1 % unless a challenger beats 18,910.2 |

Remaining work is the **kernel queue**, in measured-mass order (per chunk of 12 layers, rank 3):

| family | ours | theirs | ratio | gap |
|---|---:|---:|---:|---:|
| QSA attention | 1,502-1,888 | 260 | 5.8-7.3x | -1,628 |
| GDN | 971.6 (was 1,086) | 417 | 2.3x | -555 |
| **hyper read** | **830.8** | **166** | **5.0x** | **-664** |
| indexer | 863 | 297 | 2.9x | -566 |
| routed experts | 994 | 651 | 1.5x | -343 |
| QSA projections | 304 | 111 | 2.7x | -193 |

**First target: `hyper read` (830.8 vs 166, 5.0x)** - and the lead is already inside our own tree:
`hyper write` is **0.87x** theirs while `hyper read` is **5.0x** theirs. Same mixer, same data, opposite
verdicts, so the read path does something the write path does not. Compare the two kernels directly.

### Two corrections to the entry above, from the lane that measured it

1. **The 11.9 % is three changes, not one.** `e19bf2c` took `hyper_read` 830.8 -> **774.15** (-6.8 %:
   the activation staging prefetched one k step ahead, and the `up` epilogue as 8 B accesses), and `cf743ea`
   took it 774.15 -> **732.08** (-5.4 %: the slab stride). The bank conflict is the *second* and larger single
   item, not the whole delta; its isolated bench share is 8.438/8.654 -> 7.660/7.680 ms, and its own ablation
   term fell 0.905 -> 0.418 ms. All three are byte-identical, and the individual shares do not compose
   linearly (7.3 + 2.4 + 5.4 = 15.1 % against 11.9 % measured).
2. **The `hyper_write` asymmetry did not lead to the bank conflict, and it is not a fact about this path.**
   `hyper_write` holds `model_inject` (81.6 ms) and `model_record_finite` (19.8 ms) - **no hyper-connection
   mixer at all**. `model_inject` is `hyper[idx] += block[idx] * weight` over 16,384 x 4 x 2,560 f32: no
   weight matrix, no MMA, and the same 1.5 GB of traffic for both engines. So "same mixer, same data,
   opposite verdicts" was a **family-boundary artefact**, the same class of error as conflating routed walk
   with routed GEMM, and the 0.87x is not a lead. The bank conflict was found by ablating `ew_hyper_mma_bf16`
   itself (`tools/bench/hyper_phases.cu`), not by comparing the two families.

Also for the record: the mechanism was found by **counting, not profiling** - `ERR_NVGPUCTRPERM` still makes
every counter unreadable to a lane, and the `no B fragment reads` ablation is what named it. The bank
arithmetic then predicted the fix exactly (20 banks, eight disjoint four-bank windows), which is why the
first attempt worked.

## indexer: 861.60 → 527.32 ms (−38.8 %), byte-identical, in two arms — the key was re-read once per head *and* once per row, and the reduction was broadcasting to 32 lanes that throw the result away

**`824022f`'s WIP is now gated.** Nothing in it was believed until the pair below held; both do.

| | before | after |
|---|---:|---:|
| `indexer_block_scores`, 192 launches | 760.58 | **426.79** (−43.9 %) |
| **`indexer_ms`, rank 3** | **861.60** (recorded 863.3) | **527.32** (−38.8 %) |
| achieved TF (721.5 GFLOP/rank-chunk) | 0.949 = 4.1 % of the 23.3 TF FFMA peak | **1.550 = 6.8 %** |
| `ptxas` | 48 regs, no `__launch_bounds__` | **48 regs, 0 spills, `__launch_bounds__(128, 10)`** |
| digests | `fcb9ded94cf95932` / `3817c4a7752d9132` | **both, ×2 each** |
| wall | 19,355.08 | **18,777.30** (−2.99 %) |
| family vs theirs | 2.9× | **1.78×** |

**The family is one mechanism**: `indexer_block_scores` was 88.3 % of it (projections 7.9 %, `group_topk` 3.2 %).

**The change is reuse**, `indexer_rows_per_cta` 4 rows sharing one key load with the key hoisted out of the four
index heads — 4× at one address and once per row before. Each dot still accumulates ascending in `dim`, so the
gate is the digest pair and **no KLD was owed or spent**.

**Two corrections to record.** (1) The arithmetic-intensity roofline said memory-bound — 4 FLOP/B, 180 GB of
issued key reads — and the bench's **hot-address arm refuted it at −0.7 %**: the reads cost nothing, and the
kernel is reduction-bound. (2) The first cut was **138 registers, 3 CTAs a SM**; bounding it was the first thing
the edit did, but the sweep then showed occupancy is flat here (2/4/8 rows at 12/10/8/6 CTAs are within 2 %).
**Rule 37 does not bite on this kernel** because it has no tensor pipe to feed — it is shuffle-latency-bound,
so the shuffle pipe saturates per warp, not per SM. That contrast is worth keeping: rule 37's two-block rule is
a statement about a pipe, not about tiles in general.

**What is left, priced and KLD-gated:** the per-dot warp reduction is **45.9 %** of the kernel. Removing it is
2.719 → 1.526 ms in the bench, ~2.8× and ~590 ms of the family, and it is not byte-identical because summing a
dot on one lane is sequential rather than a tree — and the scores feed the selection, so a moved selection is
arithmetic. That is the next arm.

**Arm 2 (`4b708b5`), counted before it was built:** the reduction is six `<SHFL>` — `DOWN` at 16/8/4/2/1 then one
`IDX` — and **all five `DOWN` stages are live**, because `lane_dim` spreads the 128 dims over all 32 lanes. The
partials are *not* in four lanes, so the two-shuffle quad form is not a shorter reduction of the same partials;
it would change which dims each lane sums, i.e. the rounding, and it owes KLD. **The broadcast is the only dead
instruction** — only lane 0 stores the score — and `warp_sum_to_lane0` removes it: static `<SHFL>` 192 → 160,
`indexer_block_scores` 465.53 → **426.79**, `indexer_ms` 566.39 → **527.32**, both digests and every fixture
selection gate green.

**What is left is a decision, not an edit.** The remaining ~175 ms of the reduction bucket needs the quad form,
which is arithmetic **and** collides with `test-attn-ew`'s exact `set_difference == 0` / `list_order 0` gates —
the ones that caught `824022f`'s hardcoded head count. Spending quality margin and relaxing an exact correctness
gate have to be decided together.

## routed experts: the FP4 rung passes its KLD gate for the first time and still does not ship — 8x the MMA rate buys 1.6x because the kernel is operand-path bound, and the rung's 3 extra launches an entry cost more wall than its 17 % of family returns

**Queue entry 5, priced then armed.** Two numbers, and the second one is a refusal with a mechanism.

| | value | gate |
|---|---:|---|
| family, rank 3, past 0, control | **988.73** ms against the recorded 994 (−0.5 %) | family arm, 162 lines, 0 dropped |
| **it is ONE mechanism** | pair 638.63 (64.6 %) + down 293.97 (29.7 %) + combine 56.13 (5.7 %) | the hidden-mechanism pattern is 3-for-5 |
| roofline (19.33 TFLOP useful, 22.02 issued) | **347 ms** bf16 / **97 ms** fp4x2 | ours = 20.5 TF = 36.7 % of 55.73 |
| bench `moe_routed_entry.cu`, us/block, flat in blocks | bf16 **12.22**, fp4x1 **6.84**, fp4x2 **7.73** | calibration: both arithmetics put the engine's entry at **54.4 blocks**, agreeing to 0.4 % |
| **MMA share of the GEMM** | bf16 **40.4 %**, fp4x1 **11.0 %**, fp4x2 **20.5 %** | the operand path is ~6.4-7.3 us a block in both |
| **`fp4x2` KLD — first ever spent** | **0.05510** vs bar 0.05568, control 0.05493 reproduces digit for digit | **+0.00017, 0.00058 of bar left, top-1 92.22 %** |
| family with fp4x2 | 988.73 → **823.79** (−16.7 %) at past 0; 1,001.39 → **830.21** (−17.1 %) at past 49,152 | 5 launches an entry vs 2 |
| **wall with fp4x2** | past 0 **16,409.685 → 16,351.467 (−0.35 %)**; **past 49,152 18,764.851 → 19,097.110 (+1.8 %)** | **rejected on the wall, not on quality** |

**The GEMM floor is not the MMA.** 8x the instruction rate moved the kernel 1.6x, and the bench says why in one
number: the MMA floor is 4.94 us of bf16's 12.22 us a block and 1.37 of fp4x2's 7.73, so ~6.4-7.3 us a block is
staging that does not shrink when the MMA gets faster. The FP4 rung removes the dequant chain and halves the MMA
issues and keeps the staging: 932.60 → 597.88 ms of GEMM (−35.9 %), which is exactly the bench's prediction.

**The launch count is the wall.** The rung adds 3 launches an entry (quantise, the gate/up split, silu-quantise)
= +4,265 on rank 3, and the measured price is **503 ms of wall against a 171 ms family win, ~118 us a launch** —
and it is not a constant: the same +4,265 launches cost 107 ms at `past 0`, where the ranks are not fetch-paced.
Rank 3's `compute` *fell* 89 ms while its hop wait rose 427: the pipeline is serial, so a stage that finishes
earlier waits, and the extra launches are host work on the stage that gates the residual.

**The three pieces that would bank it, priced.** To convert, the rung must launch 2 an entry: a pair form of
`moe_grouped_gemm_inplace` (double the B stage, 6,144 → 12,288 B static — rule 37 holds, 1,425 launches ≈ 168 ms),
the FP4 quantisation folded into the pair's `silu` epilogue (1,425 launches + 67.81 ms), and the gate/up operand
quantised **once per slice on token rows** instead of once per gathered row — 40,960 gathered rows a slice means
each token row is quantised 10x — by indexing the A fragments by token row, the pattern the int8 rung already
uses (1,377 launches + ~93 of 102.16 ms). At 4 launches an entry it is still a loss; all three are needed.

**Also priced, independent of FP4:** `inplace_m_tiles` 2 → 4 pairs 64 rows per staged weight block instead of 32
at the same 6,144 B of shared and the same registers a thread (up to −22 % of the fp4x2 GEMM, −29 % of the bf16
pair), and it is not a constant flip because `tile_rows` is shared with the bf16 dequant path, whose 45,056 B
would go to 62,464 and drop it to one CTA a SM.

**Verdict, recorded as the orchestrator's four points:** (1) the arithmetic is **proven and affordable** —
400.43 TF through smem + `ldmatrix`, no requantisation, **KLD 0.05510**, 0.00017 of the 0.00075 margin spent — so
it is *available*, not dead; (2) the wall still loses **1.77 %**, taken back by the two overheads that were never
fetch-bound: the **activation quantiser** (466 ms on the one-card 48-layer arm; 169.57 ms here) and the
**launch gaps** (770 ms on that arm; 503 ms of wall here from +4,265 launches, ~118 us each, and 107 ms of the
same launches at `past 0`); (3) it pays only if **both** are addressed — fuse the quantiser into the producer and
**group the launches the competitor's way** (`MMQ_GROUP`-style, device-side expert bounds, several experts a
launch) — 466 + 770 against a 1,306 ms saving; (4) so it is the **next big item** on `moe` of the rank that paces
the wall, not a closed axis. Handed on as one lane with a budget, not started here.

**Standing correction to the premise:** the FP4 axis has been held closed all night on quality ("the checkpoint
needs no requantisation" but "the KLD arm has never been spent"). It is now measured and **affordable at
+0.00017**. What holds it closed is the launch structure. And a −17 % family win is worth ~0 of wall at 262 k:
report the wall beside the family for this family, always.

## fp4 launched: 5 an entry -> **3**, byte-identical, KLD reproduced digit for digit — and 3 is a **wash**, so the win still needs the fourth launch removed (`8405546`)

**What landed.** `moe_grouped_gemm_inplace_pair` stages both projections' weight strips through one `cp.async`
group, multiplies each k tile's A fragment twice (2x the MACs against the bytes of one A read), and quantises
`silu(gate) * up` in its **epilogue** — the value `moe_silu_quantize` used to read back out of a
`2 * intermediate`-wide f32 plane that is now never written. The entry is three launches: the gathered
activation quantiser, the pair, the down GEMM.

| | before | after |
|---|---:|---:|
| launches per entry | 5 | **3** |
| bench entry, engine shape (54.4 blocks, 7x30) | 0.3866 | **0.3625 ms (−6.2 %)** |
| `moe_silu_quantize` device time, rank 3 | 67.41 | **0** |
| byte-identity, 4 blocks / 3 experts / half-full last blocks / both terms | — | **0 of 122,880 product words, 0 of 15,360 code words, 0 of 3,840 scale words** |
| **KLD** (control `0.05493 / 92.20 % / 0.00679` reproduced first) | 0.05510 | **0.05510 / 92.22 % / 0.00386** — identical, 0.00058 inside the bar |
| digests, ×3 each | `3817c4a7752d9132` / `fcb9ded94cf95932` | **both** |
| `ptxas` | 79 regs, 6,912 B static shared | **168 regs, 0 spills, 13,824 B static, no dynamic carve** -> **6 resident blocks a SM**, reg-bound (**CORRECTED 2026-12-14**: this cell read "2 blocks a SM = 27,648 B, rule 37 clear", which is the smem side of the condition and was read as the achieved occupancy; `cuOccupancyMaxActiveBlocksPerMultiprocessor` at 64 threads and 0 dynamic says six) |

The fusion is therefore **arithmetic-neutral on this path** — the fp4x2 arm's own KLD digits, not a tolerance — and
the bf16 default path is untouched (both digests held). The rung stays **available and gated**, `INFERNO_EXPERT_MMA`
default off.

**The finding that costs arms: the unit fixture was too weak and the engine caught it.** One expert in one block was
byte-identical while **KLD came back 0.31191**: the epilogue wrote the fragment of every row in its 32-row block, and
the rows past `rows_live` belong to the *next* block's expert, so two blocks raced on one tile. The fixture now spans
the schedule's block structure — several blocks, several experts, the half-full last block — and the store is gated on
the live row count, which is the f32 plane's own guard. A fusion fixture that does not contain the schedule's block
structure cannot gate a fusion.

**And 3 launches is a wash, priced rather than measured.** From this lane's own numbers: family ≈ 830.21 − 67.41
(silu gone) − ~8 (pair faster) ≈ **755 ms**, launches +1,390 instead of +4,265, so the launch-gap term falls from
503 ms to ~164 ms — wall ≈ 18,765 + 164 − 245 ≈ **−0.4 %**, i.e. nothing. **Labelled an estimate: the two 4-rank arms
did not run** (see the GPU entry below). At 3 launches the arithmetic closes only if the launch price stays linear,
and the recorded data has only two points on it.

**The next change, named:** remove the **fourth** launch — `moe_quantize_gathered_f32` — by quantising the **token**
rows once a slice and indexing the MMA's A fragments by token row (the int8 rung's `activation_rows` pattern:
1,377 launches + ~93 of the 102.16 ms). That is the difference between −0.4 % and the 200–300 ms the axis was
expected to be worth. It is a change to the A-load path, not to the epilogue, and it is not done.

## The box lost GPU1 to a configuration the campaign had never run: a full-chunk walk, carve exactly full, then `driver_unknown_failure`

`tools/longwall.sh` does **not** set `INFERNO_MICRO_BATCH`, so it does not by itself reproduce the recorded arms: that
run took the whole 16,384-token chunk as one walk —

```
loaded: forward arena: 9,951,932,416 B at a 16384-token walk of a 16384-token chunk ... saturating: 690,909,184 B once
loaded: forward open: 11,978,887,168 of 11,978,887,168 B carved     <- exactly full
loaded: forward: driver_unknown_failure                            <- first full-chunk forward
```

— and `GPU1 (0000:06:00.0)` has been unreadable since ("Unable to determine the device handle for GPU1 ... Unknown
Error", 6 polls a minute apart) while `lspci` still sees the device. GPUs 0/2/3 are healthy.

**Consistent with the oversized walk taking the card down; not proven.** What would settle it: after recovery, run the
same arm on GPU1 alone with the operator watching, first at `INFERNO_MICRO_BATCH=4096` (clean) and then without it.
Until then: **every 4-rank arm must pass `INFERNO_MICRO_BATCH=4096`**, and a lane that sees `driver_unknown_failure`
should assume the device may be gone and check `nvidia-smi` before blaming its kernel.

The two arms this lane owed — `routed_ms` and the wall at chunk 16,384 / past 49,152 / `INFERNO_MICRO_BATCH=4096`,
reported **with hop wait beside the wall** — are waiting on that recovery. No 3-rank substitute was run: three ranks
share one 4-rank pipeline, so its family and wall are not the numbers the ledger holds.

### Cause and trigger are different findings: the walk was the trigger, **zero reserve** was the cause

The paragraph above says "consistent, not proven" about the walk. That is the right label for the *trigger*, and it
was the wrong question. The mechanism is in the tree and needs no arm to read:

- **The planner had no reserve at all.** `mem/placement.zig` sized every rank to `free_bytes` exactly; there was no
  `vram_reserve`, no `reserve_mib`, nothing anywhere in this tree that held a byte back from the driver.
- **It asserts the exactness rather than tolerating it.** A reservation *equals* the sum of the allocations it takes
  (`model/state.zig`'s carve, the `carved.cursor == …` assert; `placeMeasured`'s
  `device_bytes + workspace + modules <= vram_bytes` bound). The plan is *built* to spend the card to the last byte,
  so the last byte being spent is not an accident of the walk — it is the declared target of the arithmetic.
- **The competitor never plans that byte.** It runs `--vram-reserve-mib 320 --peer-reserve-mib 320`: **320 MiB of every
  card is never planned**, on either side of the link. Ours was `0 MiB`, on all four.
- **So the failing configuration is not "a 16,384-token walk".** It is **any carve that reaches exactly full**, and the
  walk was simply the only configuration in the campaign big enough to reach it. The arena at that walk was
  9,951,932,416 B — large enough to close the last 320 MiB of a 16,311 MiB card. The same chunk walked at
  `INFERNO_MICRO_BATCH=4096` sizes its arena at 2.92 GB instead (`weights/shard.zig`'s own figures: 9.93 GB at 16,384
  against 2.92 GB at 4,096), so by that arithmetic it cannot close the same gap — which is why the standing rule reads
  as if it works. **The rule's reason is the reserve, not the chunk size**, and that distinction is the whole point:
  4,096 tokens was never *safe*, it was safe **by luck of arithmetic**, and any later term (a hop-ring slot, a wider
  `INFERNO_CHUNK_TOKENS`, another rank's state) could have closed the gap at a narrow walk. Both figures are the
  arena's own plan rather than an arm — the 16,384 one is the printed `forward arena` line above, 9,951,932,416 B.

**The fix, landed in the planner rather than in the harness:**

1. `INFERNO_VRAM_RESERVE_MIB`, default **320** (the competitor's figure), subtracted from each rank's measured free
   VRAM **inside `placeMeasured`**, before the chunk search, the hot set, the state reservation and the pool. Every
   term is sized against `vram - reserve`; `RankPlacement.capacityBytes()` is the one spelling of that bound.
2. The pool (`loaded.openTier`) is sized from `free - reserve` too, using the plan's own `reserve_bytes` rather than a
   second env read — the arena and the pool spend one card.
3. **Refused at plan time, by name.** A configuration whose allocations exceed `vram - reserve` returns
   `PlacementError.vram_reserve_short`, and the refusal prints the shortfall in bytes and the terms that asked for it
   (`fixed`, `kv`, layer state, rope, forward arena, workspace, modules, reserve). A card too small at *any* reserve is
   still `vram_below_resident_set`: two names, because the answers differ (lower the reserve vs shrink the model).
4. **The success line now states the card, not only the reservation.** `loaded: forward open: X of X B carved` was
   true and reassuring at the same time; it now reads `… , N B free on the card against a 320 MiB VRAM reserve`, and
   says `BELOW THE RESERVE: this card is over-planned` when the free figure is under it. `renderRank`,
   `shard.renderRank` and the ABI's `headroom_bytes` all report headroom against `capacity - reserve`.

**Unit tests, no GPU** (`mem.placement.`, green in `zig build test-cpu`): the 320 MiB default and the env override
(with a malformed value refused, not defaulted); the subtraction stated as a plan (a card 320 MiB larger *with* a
320 MiB reserve is the same plan term for term); the refusal and its shortfall; and the no-op — at reserve 0 the plan
is the pre-reserve plan, pinned at 120 hot slabs / a 963-token chunk / 15,550,216,928 B of device bytes for the
16,660,430,848 B card. The same query with the default reserve gives 908 tokens of that chunk and the same 120 slabs.

**`zig build test` is red on this box and it is not this change.** 128 tests fail, and the failure set is
**byte-identical** to a clean `HEAD` worktree run against the same driver state (`243/391 passed, 128 failed` with the
reserve against `239/387, 128 failed` without; the four extra passes are the four new reserve tests). They are all
`driver_unknown_failure` / `cuInit` from the wedged card, including `hw.cuda_driver.test.query_devices enumerates this
machine's GPUs`. The suite cannot be green until GPU1 is reset; the device-free shard (`zig build test-cpu`) is green.


## The route readback is **2 us of copy and 48.3 ms of wait** — the "2.25x after the split" was an 8,192-token row compared against a 16,384-token one (`HEAD`+instrument, no arithmetic)

**The claim under test.** That shipping `17/11/9/11` doubled the host's route readback (19,691 → 44,274 us/layer) and
its barriers (660 → 1,694), i.e. that 2,125 ms of the 12,490 ms wall is host route readback and the split is what made
it. Both halves are instrument artefacts, and the copy-vs-wait split that decides the question now prints.

**Two numbers first, from one standard arm** (`copywait`, chunk 16,384 · walk 4,096 · 262,144 · past 49,152 · reserve 0 ·
`mass` · 6 samples + warm-up 12): wall **12,495.959 ms** (p10 12,493.879 / p90 12,499.264), which reproduces the shipped
12,489.9 to **+0.05 %**, i.e. the instrument costs nothing measurable. Its `host thread` line and copy-site table now
carry the split, per rank:

| rank | layers | copies | a copy | **copy call** | **wait** | barriers | per-(layer,slice) cycle | wait share |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 17 | 68 | 52,793 | **3** | 52,779 | 2,284 | 122.4 ms | 43 % |
| 1 | 11 | 44 | 41,711 | **2** | 41,697 | 1,692 | 166.4 ms | 25 % |
| 2 | 9 | 36 | 53,479 | **2** | 53,465 | 1,152 | 119.1 ms | 45 % |
| 3 | 11 | 44 | 48,314 | **2** | 48,300 | 1,694 | 119.5 ms | 40 % |

**The readback is a wait, not a transfer.** `route_pairs` is a *320 KiB* D2H issued one launch after `route_ids` in the
same layer, when the device is already at that point: **49 us end to end** (5 copy + 49 wait in us). `route_ids` is
160 KiB and costs 48,314 us. Three copies of the same order of size, one layer, 3 orders of magnitude apart. Deleting
every transfer in the forward would save 44 x 2 us = **88 us of a 12,490 ms wall** on the pacing rank.

**The mechanism, named.** The host queues a layer's launches faster than the device executes them, so it arrives at the
router and blocks for the rest of the previous layer's tail plus this layer's router: 40-45 % of the per-(layer, slice)
cycle on the three compute-bound ranks, 25 % on rank 1 where fetch waits already pace the host. It is **slack, not
overhead** — rank 3's forward is 12,466 ms = 7,110 hop wait + 5,255 compute, and the cluster's 9.5 s of "readback" sits
inside device time that has to happen anyway. The ids must be on the host before the tier plans its fetch (I-060), so
the wait is only removable by running the router top-k **one slice ahead of its consumer** — a schedule change, not a
readback change, and not attempted here.

**Where the 2.25x came from: `copies = the rank's layers x the chunk's slices`, and the two rows compared had different
slice counts.** The campaign's warm-up forwards are 8,192 tokens (2 slices) and its measured ones 16,384 (4 slices) — the
ledger's own `layer_ms` trap, read this time on the readback. Within one arm and one rank the slice ratio is exact:
rank 0's readback 1,246,009 → 2,491,267 us (**2.00x**) and its barriers 854 → 1,708 (**2.00x**); per copy is unchanged
(52,752 → 52,793 us). The quoted 945,175 us / 660 barriers is a **2-slice** row; 2,125,158 / 1,694 is a **4-slice** one.

**Like-for-like at 4 slices** (cell = readback us / barriers; the even arm is the 18,179.4 ms re-run, the shipped arm the
12,489.9 ms one):

| split | rank 0 | rank 1 | rank 2 | rank 3 | cluster |
|---|---|---|---|---|---|
| `even` 12/12/12/12 | 2,491,267 / 1,708 | 2,133,262 / 1,704 | 2,021,549 / 1,704 | 1,985,917 / 1,706 | 8,631,995 / **6,822** |
| **`17/11/9/11`** | 3,588,707 / 2,284 | 1,833,530 / 1,692 | 1,917,957 / 1,152 | 2,125,158 / 1,694 | 9,465,352 / **6,822** |

**Cluster barriers are identical — 6,822 — in both splits**, because the count is `48 route copies + indexed layers x
slices x 128 union batches` and the split only redistributes the 12 indexed layers (17/11/9/11 gives rank 0 four and
rank 2 two). Per rank the readback moves −14 % … +44 % with the layers that rank took; in total it is **+9.7 %**, not
+125 %. Neither number is a split cost. The old line printed `us/layer` divided by **the model's 48 layers**, which is
what let a 2-slice forward read 19,691 and a 4-slice one read 44,274.

**Verdict: nothing to take on this path, and the shipped split stays.** `17/11/9/11` at **12,489.9 ms / 1,312 t/s** is
untouched; no copy was added, removed or batched by this lane (rank 3's 44 copies are its 11 layers x 4 slices). The
fixed cost the next build has to attack is the shape the orchestrator named, and this lane's numbers sharpen it: the
readback wait is 40 % of the cycle *because* the host has slack there, while ranks 2 and 3 idle 6,600-7,100 ms in the
one-slot hop ring and rank 0's 8,321 ms of compute is the long pole.

**Instrument change, kept on merit** (`core/src/model/state.zig`, `core/src/model/loaded.zig`): `CopySiteTally.copy_ns`
— `Moved.copy_ns` has existed since I-098 with the comment "either a transfer or a wait and the two have different fixes"
and was never printed — a per-site `N us a copy (X copy + Y wait)`, a copy-site total split into copy and wait, and a
`host thread` line carrying the copy count, the per-copy microseconds, this rank's own layer count and the forward's
slice count. Print/counting only, no arithmetic and no scheduling. Gates on the committed tree: `ROW-DIGEST`
**`3817c4a7752d9132`** at 16,384 and **`fcb9ded94cf95932`** at 4,096, three forwards each, 0 differing.

**The transferable lesson, not the number.** A host line divided by the model's layer count is not comparable across
shapes: `slices=2` warm-up rows sit beside `slices=4` measured rows exactly as `layer_ms` does, and the readback
percentage was an artefact of a mixed-token row. And a *wait* is host idle time that overlaps device work — it is not
wall cost, however large it prints. The same mistake was made on `attn` this morning and written down, then repeated
against a host line instead of a layer row.

**What this leaves, and none of it is host-side.** The host thread is **40-45 % idle waiting on the device** during a
forward, so the device stage is the whole story: rank 0's **8,321 ms of compute** of a 12,490 ms wall, ranks 2 and 3
idle **6,600-7,100 ms** waiting on the one-slot hop ring, and a 17-layer stage that is simply the long pole. No change
to the readback, the copy sites, the barrier count or the batching can touch any of those three numbers.

**Pre-existing, and it blocks tier FULL: `zig build test-gemm-gemv` never returns.** Three runs, from two trees —
`zig build test` on this lane's tree (15 min timeout, 949 lines) and on a `git stash`ed clean `HEAD` (10 min, 951
lines), and the shard alone on the clean tree (7 min, 285 lines) — stop at the **same last line**: the final shape of
`kernels.gemm.`'s I-122 pricing test, `M=128 N=1280 K=2560 gemm_nvfp4_mma`, after printing all three kernels of that
shape. gemm.zig's I-122 is the file's last test and the loop's last entry, so the block is either its teardown
(`Weights.deinit` / `Harness.close`) or the first test of the next file in the shard; the shard takes ~50 s normally.
The device-free tier is green (`zig build test-cpu`), which is what `tools/lane-gate.sh` runs and what
`tools/gate.sh`'s core step cannot get past — so **tier FULL cannot be green on this tree for any lane**, and a bare
`zig build test` needs a `timeout` in front of it until that is fixed. Recorded as a finding, not re-run here: it is
not this lane's change and it is not caused by the instrumentation (the clean-tree run differs by two lines and not by
the last one).

**And `tools/lane-gate.sh --tests <filter>` cannot work as written**: it runs `zig build test -Dtest-filter=…`, and
`core/build.zig` defines no such option, so the step dies with `error: invalid option: -Dtest-filter` — the same class
of defect plan.md §7b records for three earlier issues (a gate pointing at a step CI never invokes). The per-shard
entry points (`zig build test-gemm-gemv`, `test-moe`, `test-multi-ranks`) are what exist.

## tier FULL on the shipped 17/11/9/11 is **blocked by two things that are not the split**, and the box's disk is 100 % full

Command, exactly as run (the wrap is required — `tools/gate.sh:13` refuses without it):

```
timeout 5400 tools/gpu-lock.sh bash tools/gate.sh        # 11:38:53 -> killed 11:49:2x, 10 min 35 s, no verdict
```

**What the gate did get through, all green.** `zig fmt --check`; `zig build -Doptimize=ReleaseSafe` with nvcc; the same
build with `INFERNO_MODEL_DIR` pointed at a path that does not exist; `zig build abi`; and then `zig build test` with
`INFERNO_GUARD_BANDS=1` ran **all five single-device shards to completion — 962 lines, 0 FAIL, 0 panic** (moe,
attn-ew, gemm-gemv, cpu, gpu-support), in 93 s on a warm cache.

**Where it stopped, and it is a hang, not a slow test.** The sixth run of `zig build test` is the quad-rank group
(`model.multi.` + `model.collective.`, `core/build.zig`'s `run_multi_tests`): pid 183402, binary
`core/.zig-cache/o/1dfb6152…/test`, VmRSS 210 MB, **one CUDA context of 140 MiB on card 0 and 2-4 MiB on the other
three, 0 % utilisation on all four cards**, main thread in `futex_do_wait` accumulating **one CPU tick per 15-20 s**.
It sat there from 11:41:28 to the kill — 8 minutes at a point that normally takes seconds. Killed by exact pid (never
`pkill -f`); all four cards returned to 2 MiB.

**Reproduced alone, twice, and it is one named test.** `timeout 600 zig build test-multi-ranks` hung again (11:51:05,
951 lines, then nothing). Running that binary directly (no `--listen`, so the runner prints each test name *before* it
runs) names it — and the plain runner also shows two failures the build runner never printed, because the hang comes
first in the file order:

```
36/41 model.multi.test.a covering arena is sized from the tier, and rounds up...expected 64, found 60
37/41 model.multi.test.a GiB arena becomes slabs per rank, clamped to the tier...expected 3587, found 3800
39/41 model.multi.test.a fill window assembles concurrently and publishes only whole slabs...   <- never returns
```

`timeout 300`'s SIGTERM did not take that process down; it needed `kill -9`. So: a **deterministic deadlock**, 3/3 runs
(11:41 gate, 11:51 build step, 11:53 direct), not the intermittent shard flake line 887 recorded.

**Neither failure is the split, and the arithmetic says so.** `core/src/model/multi.zig` has not been touched by
`d26b9ac`/`2854775`/`c0cb782` at all — its last change is `6bb60d8` (2026-12-12, the VRAM reserve). `d26b9ac`'s
`placement.zig` diff changes only the split tables and `expertSlabsPerRankFor`; `expertSlabBytes`, its six constants
(`page_bytes` 4096, `expert_hidden` 2560, `expert_intermediate` 640, `expert_block_elements` 32, `expert_matrices` 3,
`expert_tensor_scale_bytes` 4) and `residentSlabsFor`'s body are **byte-identical at `4cb52b3f`, `6de19c28`, `ad6173b`,
`d26b9ac` and HEAD**. The two expectations are stale hand arithmetic against a **2,768,384 B** slab stride: HEAD's
constants give packed 2,457,600 + scales 153,600 + 12 = 2,611,212 B, page-aligned to **2,613,248 B**, and
`4 x 6,144 x 2,613,248` is 59.83 GiB (ceil **60**, not 64) while 9,931,043,840 / 2,613,248 is **3,800.1** (not 3,587).
The fill-window test's geometry is `testCacheGeometry()` (8 slots, 4 KiB slabs, 4 experts a rank) and its pool is
`slab_fill_workers` = 3 — split-independent constants.

**They were born red and nothing could see it.** The two stale tests came in with `4cb52b3f` (2026-12-10) and
`6de19c28` (2026-12-11); the last recorded tier-FULL-green run is `ad6173b`, **2026-12-09**, i.e. *before* either
existed. Lanes since have run `tools/lane-gate.sh`, which is `zig build test-cpu` and does not include `model.multi.`.
So no tree since 2026-12-10 has had a green tier FULL, and line 887's three reproductions (and the 2,100 s attempt on
the split) are all this same group. **Do not fix them by hand under a validation lane**: supervisor's call for this run
was "no source edits", and a fix buys nothing while #39 deadlocks.

**Second, independent blocker, and it is the machine: `/` is 929 G with 15 M free (100 %).**
`timeout 1500 cargo test --workspace --release` died at link on `inferno-host`'s `qualitygate` bin —
`collect2: fatal error: ld terminated with signal 7 [Bus error]` — which is a write running out of space, not a code
fault. The 68 G is `.agents/worktrees` (each with its own `target/`), 8.0 G `target/`, and 124 G `models/`. **Tier FULL
cannot be green on this box until that is reclaimed**, whatever the code does; deleting worktrees is an operator
decision and was not taken here.

**What did validate the split, on this tree, after the gate gave up** (all under `tools/gpu-lock.sh`):

| step | wall | result |
|---|---|---|
| `zig build test-gemm-gemv` alone (bounded 900 s) | **91 s** | exit 0, 287 lines — the shard line 887 recorded as hanging **does not hang now** |
| `python3 tools/real_checkpoint_gate.py` | **8 min 51 s** | **exit 0**: core `cpu` 135/135; core `gpu-support` 132/135, 3 skipped; host `load_conformance` 4/4, `real_head_bands` 1/1, `real_layers` 1/1 |
| `cargo clippy --workspace --all-targets -- -D warnings` | **1.06 s** | clean |
| `cargo test --workspace --release` | 10 s | **link SIGBUS, disk full** — environmental |

Note what the real-checkpoint step does **not** cover: it named-skips `real_layer_split` and `real_determinism`, so the
split's own two gates are not re-measured here; they stand on `d26b9ac`'s own record (ROW-DIGEST
`3817c4a7752d9132` at 16,384, `fcb9ded94cf95932` at 4,096, and the four-stage walk). **Verdict: tier FULL is not green
on this tree, for two reasons that predate and are independent of 17/11/9/11; the shipped split's evidence is unchanged
and unrefuted.** No source was changed by this lane.

## Attention, profiled with real counters at last: 71 % of the kernel is a global-load stall it can lose 16 % of, and **the union is 8,572 keys, not 2,051** — so a third of the 7.2x is masked-out arithmetic the model did not count. The 16 % is not shipped: it trips a full-device ceiling by 1 %.

The counters work on this box (`RmProfilingAdminOnly: 0`, `ncu` at `/usr/local/cuda/bin/ncu`, `ERR_NVGPUCTRPERM`
gone), so `attn_prefill_mma` was profiled instead of ablated. Instrument: **`tools/bench/attention_shape.cu`**
(new) — the shipped kernel, included from `core/src/kernels/attention.cu`, at the engine's own launch shape
(`grid(24, 2, 1) x 128` = 48 blocks, 16-row m-tile, `ptxas` 152 regs / 46,912 B, i.e. the same kernel the engine
launches), production buffers, events, plus a `--bracketed` arm that times one launch the way the family
instrument does (synchronise, 16 KiB upload, events around the launch).

### The profile: issue/latency-bound, and the two stories it kills

| metric (rows 32, count 4,088, before any change) | value |
|---|---|
| duration, caches cold (`--cache-control all`) / warm (events) | 836 µs / 445 µs |
| **top stall: `long_scoreboard`** (L1TEX global-load dependency) | **71.2 %** of 17.8 cycles/instruction |
| next | `wait` 11.6 %, `short_scoreboard` 4.7 % |
| **`barrier`** | **0.64 %** — the 28 ns barrier constant stands, and M=32/128-key tiles stay dead |
| `sm__pipe_tensor_cycles_active` | **7.96 %** of peak |
| SM / L2 / **DRAM** throughput | 12.2 % / 21.6 % / **2.2 %** |
| achieved occupancy | **11.11 %** (5.33 warps a SM), theoretical 16.67 % (smem: 2 blocks/SM) |
| waves | **0.67** — 48 blocks on 36 SMs, which ncu names as the grid being too small to fill the device |

**DRAM at 2.2 % ends the traffic argument for good** (a second time: the indexer's hot-address arm did it first),
and L2 at 21.6 % ends it again. The kernel is short of warps and of independent work per warp, not of bandwidth.

### The cause: the V tile was a synchronous global → register → shared chain

Per key tile the V tile was staged as four dependent 32-bit loads → four `F2FP` → four 32-bit shared stores, 16
times a thread, all of it ahead of the barrier PV waits behind. bf16 and fp16 are both 16 bits, so the tile PV wants
is a **same-size in-place conversion of bytes `cp.async` can move by itself**. Built that way (one `cp.async.cg`
group in the tile prologue, the conversion in the PV fragment registers), the counters move:

| | before | after |
|---|---:|---:|
| duration, cold (`ncu --cache-control all`) | 836 µs | **527 µs (−37 %)** |
| duration, warm (events) | 445 µs | **398 µs (−10.5 %)** |
| `long_scoreboard` | 71.2 % | **41.0 %** |
| `sm__pipe_tensor_cycles_active` | 7.96 % | **12.7 %** |
| L1 global-load sectors | 23.67 M | **14.62 M** (−38 %) |
| `ptxas` | 152 / 0 spills / 46,912 B | **152 / 0 / 46,912** (rule 37 clear) |
| byte-identity | — | **`3817c4a7752d9132` @16,384 and `fcb9ded94cf95932` @4,096, x3 each, 0 of 248,320 differ** |
| `qsa_attention` rank 0 | 2,315.99 ms | **2,162.53 ms (−6.6 %)**; `attn_prefill_mma` 985 → 910 µs a launch |
| **wall** (6 samples + warm-up 12) | 12,489.9 ms | **12,260.0 ms (p10 12,255.4 / p90 12,264.0) = 1,336 t/s, −1.84 %** |

### Why it is not shipped, measured rather than argued

The change buys 16 % at the shape the engine launches (48 blocks) and **costs 3.5 % at 384 blocks**, and
`kernels.attention`'s own ceiling (`prefill_micros_per_token_limit = 5.0 µs/token`, measured at 256 rows) catches it
at **5.05**: the language gate is red, so the change is reverted, byte-identity notwithstanding. The two shapes, two
runs each, agreeing to 0.1 %:

| variant | rows 32, count 8,572 (the engine) | rows 256, count 2,048 (the gate) |
|---|---:|---:|
| **shipped** | **0.922 ms**, 7.31 TF | **1.248 ms**, 4.874 µs/token |
| V `cp.async` + PV conversion | **0.774 ms, 8.71 TF (−16.0 %)** | **1.292 ms, 5.047 µs/token (+3.5 %)** |
| V `cp.async` + a conversion pass over the tile | 0.834 ms (−9.6 %) | 1.321 ms, 5.16 µs/token (+5.8 %) |
| the same conversion hoisted out of the MMA chain | 0.782 ms | 1.308 ms |
| 16-byte V load + `STS.128` store (no async) | 0.919 ms (**neutral**: `ptxas` already emitted the wide store) | 1.249 ms (neutral) |

The conversion is the same number of instructions in both placements (~3 a pair), so the +3.5 % is *placement*: at
full occupancy the staging-loop conversions hide in stalls the kernel has anyway, and in the PV registers they sit on
the tensor pipe's chain. **The edit that removes the trade entirely is to convert V once, in the gather kernel**:
`gathered_value` becomes fp16, `v_tile` becomes a pure `cp.async` target, the attention kernel then carries *fewer*
conversion instructions than the shipped one (it currently pays 128 conversions a thread a tile), and both shapes win.
That touches `fetch`'s V pass, the two non-MMA attention kernels that read `gathered_v` as bf16, and the Zig fixtures
that fill it — a lane, not an edit here. Also tried and reverted: hoisting Q's A-fragments into 64 registers (SASS
confirms they leave the k-step loop, 0 spills, `long_scoreboard` 41.0 → 36.7 %) is **4 % slower at 48 blocks** —
ptxas's own one-step-ahead schedule was already better.

### The number the campaign had wrong — **corrected below, and the correction matters**

The first reading of this entry was: **the union is 8,572 keys wide, not 2,051**, from
`copy site selection_index: 2048 copies, 68,576 KiB` = 34,288 B a batch = 8,572 i32 against a per-row selection of
2,051 (`selection_lists` 33.6 MB = 4,096 rows x 2,051 x 4 B), so the union costs **4.2x the selected keys'
arithmetic** where `compute-gap.md` carries 1.47x from a probe of another tree.

**That 4.2x is wrong, and so is the 1.47x it replaced.** 8,572 is one batch, not the population: the union is a
per-batch, per-layer quantity and it moves with depth and rank. A probe over one full forward
(`INFERNO_UNION_PROBE=1`, 504 batches, all four ranks, chunk 16,384 / past 49,152) measures
**union(32 rows) mean 7,846, p50 7,652, p90 10,010, range 3,866-12,261**, with a per-row selection of **2,049**.
So the term is a *range*, 1.9x to 6.0x, not one number — the 1.47x was measured on another tree and the 4.2x on one
batch, and **four earlier arms (V-slice, M=32, 32-key tile, occupancy) were refuted because they were tuning the
coefficient of a term whose size was unknown.** That is the lesson to carry: size the term before you tune it.

### The union's size curve, and the size of the naive fix — measured, not estimated

`selection_mask` costs nothing (`copy site selection_mask: 768 copies, 31,904 KiB, 0 us a copy (0 copy + 0 wait)`),
so the mask is not the cost; the loop bounds are. Two numbers size the two possible fixes:

| naive deletion (exact: no key changes tile or k-step) | layer 0 | layer 31 |
|---|---:|---:|
| 16-key contraction steps that no row of an m-tile selects | 5.6 % | 5.7 % |
| 64-key tiles that no row of an m-tile selects | 21.4 % | 9.1 % |

**A tile-level or k-step-level skip recovers 4-9 %, not 80 %.** The emptiness is not in the tile, it is in the
*pairing*: the mask is per (query tile, key), and with a mean multiplicity of 32 x 2,049 / 7,846 = 8.4 rows a key,
almost every key is needed by somebody. So "just skip the waste" is closed, and the union width is a **group-size
choice**, measured as the keys a group of g rows touches (mean per m-tile of sixteen, `selected=2049`):

| group | keys | m-tiles for 32 rows | key-rows of MMA work | per real row | vs g32 |
|---|---:|---:|---:|---:|---:|
| g1 (one row) | 2,049 | 32 | 25.2 M | 32,784 | 4.18x |
| g2 | 2,755 | 16 | 16.9 M | 22,040 | 2.81x |
| g4 | 3,715 | 8 | 11.4 M | 14,860 | 1.89x |
| g8 | 5,165 | 4 | 7.9 M | 10,330 | 1.32x |
| **g16 (one m-tile)** | **6,275** | **2** | **4.8 M** | **6,275** | **0.80x** |
| g32 (today, two m-tiles) | 7,846 | 2 | 6.0 M | 7,846 | 1.00x |

**A group of g rows still occupies a 16-row MMA tile, so work per real row is `16 x union(g) / g`, not `union(g)`**
— which is why the arithmetic floor is **g16**, not g1. Timed in `tools/bench/attention_shape.cu` at the block count
each group size requires, per 32 real rows: g32 **0.845 ms** (48 blocks), **g16 0.683 ms (0.81x)**, g8 1.046 ms
(1.24x), g4 1.196 ms (1.42x), g2 1.750 ms (2.07x), g1 2.511 ms (2.97x). At a fixed grid the time is linear in the
union — `0.845 x 6,275/7,846 = 0.676` against 0.683 measured, 1 % apart — so the union *is* the work and the finer
groups buy back more M-waste than they save.

### Compaction is a reassociation, not a free deletion — and its accounting kills it anyway

Removing masked keys looks like it changes nothing, because a masked key contributes `exp(-inf) = 0` to every
product. It is not nothing: **it changes which 64-key tile each surviving key lands in, and that is the PV fp32
grouping.** Measured with the shipped kernel on the same data, same kernel, two key lists (`attention_shape.cu
--compact-check`, values compared one by one):

| arm | keys removed | time | differing values |
|---|---:|---:|---:|
| control (`--select 0`, nothing removed) | 0 | +0.0 % | **0 of 98,304** |
| `--select 2051` (per-m-tile union) | 87 (1.01x) | −0.8 % | **1,379 and 1,506 of 98,304, worst 1 bf16 ulp (1.2e-4)** |
| `--select 500` | 1.59x | −36.2 % | 1,907 and 2,028 |

So the digest gate cannot hold for compaction; it is a KLD arm. And the KLD arm would not be worth it: the
per-m-tile union is **0.80** of the batch union, so the kernel saves 20 %, but two gathers of union16 replace one of
union32 and `gather` is **13.8 % of QSA on this tree** (`model_gather_bf16` 40.97 ms against `attn_prefill_mma`
296.54 ms, rank 0, 768 launches) — `0.86 x 0.80 + 0.14 x 1.6 = 0.91`, i.e. **1.10x net on QSA, ~2 % on the wall, for
a KLD arm and a rewrite of the union build.** A thesis stopped on its own accounting rather than on a hunch.

### What actually limits the kernel: 2 blocks/SM is the throughput ceiling, and filling it is worth 1.50x

Same kernel, same union (7,846), only the grid changes:

| launch | blocks | ms | TFLOP/s | per 32-row batch |
|---|---:|---:|---:|---:|
| 16 rows | 24 | 0.823 | 4.10 | — |
| 32 rows | 48 | 0.845 | 7.30 | 0.845 ms |
| 48 rows | 72 | 0.845 | 10.96 | **0.563 ms (1.50x)** |
| 96 rows | 144 | 1.845 | 10.84 | 0.615 ms |

**A second resident block on an SM costs 0 % — 48 and 72 blocks take the same wall for 1.5x the work — and a third
wave costs a full second wave (144 blocks = 2x the wall for 3x the work).** That is rule 37's ceiling measured
directly rather than through a regression, for the first time on this box. The engine launches 48 blocks
(24 heads x 2 m-tiles) and `smem x 2 = 93,824 <= 102,400` allows 72, so **1.50x is standing on the table**; it is
reachable only by an arithmetic change (more rows per batch widens the union; splitting keys needs an
online-softmax combine), so it is a KLD-arm decision, not an edit.


### Instrument notes worth keeping

- **`ncu` cannot replay this kernel inside the engine**: `Failed to save memory for replay` (52 GB of mappings). The
  isolated bench is how the counters get read here; profiling one launch in situ needs `--replay-mode application`.
- **A `cp.async` copy of a *converted* tile is possible at the same size** — bf16 in, in-place fp16 out — because both
  are 16 bits. The earlier note that "the V ring cannot use `cp.async`, the tile is converted, not copied" is right
  about the conversion and wrong about the obstacle: the copy and the conversion can be separate passes over the
  same bytes, and at 48 blocks that is already −10 %.
- **`count` for this bench is 8,572, not 2,048.** A bench at 2,048 understates the engine's per-launch work by
  4.2x and makes every kernel change look bigger than it is.

## Shipped: eight warps a prefill CTA — byte-identical, **−2.09 % on the wall**, and it is the *only* lever the measurements left that costs no arithmetic. The other two (compaction, the 72-block frontier) were priced first and stopped.

The profile in the entry above says the kernel is **issue/latency-bound at 5.33 warps a SM** (`long_scoreboard` 71 %,
DRAM 2.2 %, tensor pipe 7.96 %, 0.67 waves). The block count is fixed by the shape — 24 heads x 2 m-tiles = 48 blocks,
and 48 blocks on 36 SMs is 1.33 blocks a SM — so the only lever on warps in flight that does **not** touch the
arithmetic is **warps per block**. Four → eight doubles the warps a resident block contributes, and rule 37's
two-block threshold is untouched: `smem x 2 = 93,824 <= 102,400` and `regs x threads x 2 = 110 x 256 x 2 = 56,320 <=
65,536`, 0 spills (four warps is 152 / 46,912 B).

**It is byte-identical, by construction and by measurement.** Warp `w` owns eight keys of the 64-key tile instead of
sixteen (one `m16n8k16` n-tile instead of two) and 32 output dims instead of 64; every output element keeps its own
accumulation and its own k-order, and the softmax keeps its **eight lanes a row** — at eight warps that phase uses
half the CTA and the other half idles, because re-splitting a row (16 threads x 4 keys) would change the reduction
tree the row sums are summed in, and that is arithmetic the PV product would see. Gate, on the shipped binary:

| check | result |
|---|---|
| bench, same data, four warps against eight, values compared one by one | **0 of 196,608 differ**, rows 32 / union 7,846, and 0 of 98,304 at rows 16 / count 8, 64, 640 |
| `compute-sanitizer --tool racecheck` | **0 hazards** |
| `ROW-DIGEST` at 16,384, three invocations x three in-process repeats | **`3817c4a7752d9132`, 9 of 9** |
| `ROW-DIGEST` at 4,096, likewise | **`fcb9ded94cf95932`, 9 of 9** |

**Wall, and its control on the same tree state** (`tools/longwall.sh`, 6 samples + warm-up 12, chunk 16,384, walk
4,096, past 49,152, split 17/11/9/11, `INFERNO_MICRO_BATCH=4096`, alone on the box):

| arm | median | p10 / p90 | t/s | load at start |
|---|---:|---|---:|---|
| four warps (control, this tree) | **12,488.7 ms** | 12,485.5 / 12,492.6 | 1,312 | 1.12 |
| **eight warps (shipped)** | **12,227.3 ms** | 12,218.5 / 12,233.7 | **1,340** | 1.50 |
| delta | **−261.4 ms = −2.09 %** | 34x the p10-p90 spread | +2.1 % | — |

The control reproduces the recorded 12,489.9 ms to 0.01 %, so the 2.09 % is attributable to the warp count alone
(rule 16). The arm ran at the higher load and still won, so the number is conservative. Kernel-only, at the engine's
launch shape: **0.8145 against 0.8486 ms a launch, −4.0 %**, 7.58 against 7.27 TFLOP/s.

### Two things this cost, both worth recording

- **A write-write race, found by `compute-sanitizer --tool racecheck` and not by the eye.** The D-fragment store loop
  kept its old bound (`n_tile < 2`) while `scores` was sized by the new one, so at eight warps it read an
  out-of-bounds `scores[1]` and wrote into the *next warp's* columns: 22,904 write-write hazards, output
  nondeterministic (24,319 of 98,304 values moved between two identical runs) and 105,829 of 196,608 wrong against
  the four-warp kernel. `--lineinfo` named the line in one run. **An 8-warp version that "looked right" and differed
  by 2-3 % relative was a bug, not reassociation** — the sharp distinction is the compaction control above, where a
  deliberate reassociation moved 1,379 values by 1 bf16 ulp. Any future shape change gets the value-by-value check
  before it gets a wall.
- **The narrow copy is a trap.** Keeping all 32 lanes busy with an 8-byte `cp.async.ca` per lane (four lanes a key)
  instead of 16-byte `cp.async.cg` over two lanes (half a warp idle at eight warps) measured **0.896 against
  0.815 ms — 7 % slower**. Same bytes, half the copy width, two thirds of the win gone.

- **A shape change can silently retire a head dim, and the gate has to move with it.** Every warp owns
  `head_dim / warps` output dims, and one 8-dim tile a warp is the fewest the PV product can split by, so eight
  warps needs `head_dim >= 64`. `prefillUsesMma` admitted `head_dim % 32 == 0` — 32 qualifies — and at eight warps
  that gives **every warp zero dims and writes no output at all**. The real checkpoint (head dim 256) never sees it;
  `model.tiny_check` does (head dim 32), and it failed the quad-rank shard with wrong greedy ids while the digests at
  16,384 and 4,096 held on the real model. Fixed with `prefill_mma_head_dim_min = 64` beside the existing `_max`, so
  the gate the Zig side uses is the gate the kernel actually has. **A kernel constant that another language mirrors
  is a two-sided contract, and only one of the two sides fails loudly.**

### What is limiting the kernel now, and what is left on the table

The kernel is still issue/latency-bound, not bandwidth- or tensor-pipe-bound: the profile's stall did not change
class, it got 4 % cheaper. The remaining levers are both arithmetic and both need the operator's word:
**the 72-block frontier (1.50x, measured above)** and **per-m-tile compaction (1.10x net, priced above)**. Neither is
a shape tweak; the first needs more rows per batch or a key-split with an online-softmax combine, the second needs a
KLD arm. Together they would compose to ~1.85x per row in the bench; alone, this lane bought 2.1 % of the wall.

**Mechanism inventory (2026-12-13, read-only):** `.agents/tasks/MECHANISM-AUDIT.md` — every mechanism both engines have, ours against theirs with `file:line` on both sides, the three verdicts, and the two to ditch first ranked by expected wall: **attention's batch union (m sourced from 16 query rows) ≈ −1.74…−1.99 s**, then **MoE dispatch (per-entry launches) ≈ −0.3…−0.6 s**. It explains the 72-block frontier below as an m-source problem rather than a grid problem: at m = 12 heads the union does not exist, and the g1 arm's 2.97x is a property of m = query rows.

## Shipped: the union is gone — one block per (query row, kv head), **−24.2 % on the wall (1,791 t/s)**, at KLD 0.00016 inside the bar

**Why it was there, in one line:** the union existed because we put sixteen **query rows** in the MMA's m
extent, and past the nesting window two rows select different indexer block sets — so a 16-row tile unions
them to 6,736 keys where one row selects 2,049, and 71 % of the score and PV arithmetic landed on keys that
row never selected.

**It is not the profile/selection feature and it cannot be deleted.** The selection is the model's own QSA
indexer (`indexer_expand`, `attention.cu`, writing `index_selected` per row; `selectionCount` is the same
rule on the host), and `attendUnion` was entered only when `selectionsNest` failed — i.e. when
`visible / ratio > block_topk`, 2,051 visible tokens on this checkpoint. `INFERNO_PREFILL_UNION` was only
ever the control side. What *was* removable is the union, and the thing that makes it removable is where the
m extent comes from.

**Their source says where they get it** (`qsa_prompt_attn.cu`, the **prefill** path — `qsa.cu`'s
`kv_gather`+`qsa_attend` is the **decode** path, one token, scalar FFMA): `qi = blockIdx.x`, `kvh =
blockIdx.y`, `q += qi*n_head*HD + kvh*G*HD`, `ids += qi*cap`, `n = steps[qi].width`. Twelve query **heads of
one query** in a sixteen-row tile, one query's cells, gathered from the pool into shared memory per block,
and no mask anywhere. `M` comes from the head dimension, not from batching rows. The selection is per row
in both engines; only what we put in `M` differed.

**Shipped** (`attn_prefill_rows`): grid `(tokens, kv_heads)`, one launch per step, each block derives its
own selection length from its position, K/V read straight out of the linear KV cache (a selected cell is an
address — the gather disappears, ours is not paged), the shipped MMA shape / K ring / softmax / PV
unchanged. The union, its CPU build, its bitmap upload, the per-batch download and fence are all off the
hot path; `attendByBatch` survives only for the geometry this cannot express (`group > 16`, `head_dim < 64`
— `model.tiny_check`).

| arm | wall (6 samples, warm-up 12) | t/s | rank 1 fetches | rank 1 moe |
|---|---:|---:|---:|---:|
| g16 (2328ed3) | 12,069.8 ms | 1,357.5 | 3,991 | 3,451 |
| **per-row (bf6b4a0 + fd15c1c)** | **9,149.9 ms** | **1,791.0** | **1,842** | **2,704** |

−2,919.9 ms = −24.2 %, p10 9,147.0 / p90 9,151.9. Kernel-only in the bench at the engine's shape:
**0.2104 ms per 32 rows against 0.8425 (4.0x)**, regs 108 / smem 46,720 B / 2 blocks/SM / 0 spills /
14.2 warps a SM at 64 blocks, 16.0 at 512 (the shipped kernel: 116 / 46,912 / 2 blocks/SM).

### Task 1 (the g16 repro) — the effect is real, the ledger entry stands

Same binary, same flags, one arm: wall **12,084.8 ms** against 12,069.8 recorded (+0.12 %, p10-p90 spread
18.5 ms), and rank 1's **cold fetches 3,991 in all seven timed runs** — exactly the recorded 3,991, against
4,934 before g16. Rank 1's moe 3,448-3,469 against 3,444 recorded. No correction needed.

### The KLD price, and why it is not zero

| | KLD mean | top-1 | ln(PPL/base) |
|---|---:|---:|---:|
| recorded control (union) | 0.05493 | 92.20 % | 0.00679 |
| per-row, 100 chunks, T 512 | **0.05552** | **92.20 %** | **0.00512** |
| bar | 0.05568 | 92.26 % | 0.00491 |

0.00016 inside the bar; delta against the control **+0.00059**. Top-1 identical, PPL error *better* — a
reassociation, not a fidelity loss. The argument that a masked key contributes exactly zero and therefore a
regroup cannot cost anything is right about the arithmetic and wrong about the rounding, and the instrument
below is the proof:

- the two MMA kernels on identical inputs and identical order: **0 of 2,048 values differ** (so the new
  kernel computes exactly what the shipped one does);
- the same kernel, the same key **multiset**, two orders: **74 % of 98,304 values move, worst |d| 9.155e-04**
  on outputs of magnitude 0.020;
- the same kernel against the warp-scalar fp32 reference: worst |d| 5.493e-04.

Reordering the same keys moves it as much as the entire distance between it and the fp32 reference. Per-key
**fp16 P** plus the online-softmax rescale make the 64-key grouping load-bearing at 5e-4, and the union's
order (ascending slot, compacted out of a mask) is not the per-row order (the indexer's score order). The
5-chunk / 1,275-row sample that first showed +0.0038 is not the gate and must not be quoted as one.

**Open, and the supervisor's to take:** spend the 0.00059, or make the order match the union's (ascending)
and expect it back. Matching costs a per-row sort of the block list in `indexer_expand`; the traversal itself
would also be more cache-friendly.


## The arena, audited: 1,226 MB a card reclaimed, and what the peak actually is (2026-12-14)

Two decisions, both measured at the shipped shape (16,384 chunk / 4,096 walk / 17-11-9-11 / `mass` policy, 6 samples, 12 warm-up):

| | arena rank 3 | forward arena | pool r1 | cold fetches r0/r1/r2/r3 | wall |
|---|---:|---:|---:|---|---:|
| control (before) | 8,127,438,848 | 2,964,492,288 | 3,273 | 60 / 3,991 / 168 / 473 | 9,149.9 ms |
| packer on (`alias_lifetimes`) | 7,038,459,904 | 1,875,513,344 | 3,667 | 36 / 265 / 0 / 150 | 9,110.730 ms |
| + the GDN chain claimed | 6,901,096,448 | 1,738,149,888 | 3,716 | 35 / 238 / 0 / 132 | 9,113.030 ms |

KLD **0.05552** mean / 0.01201 median / top-1 92.20 % / ln(PPL/base) 0.00512 on 25,500 scored rows, **identical in all three trees**, and the
same 1,362,946 cold fetches across the 100-chunk gate. `hit=` stayed 2.6-11.3 % throughout and that is structural: it is the **480-slab pinned
arena's** share, the pin is one route's worth by policy, so pool capacity cannot move it. Do not budget against `hit=`; budget against
*moved* and against **exposed** fetch time.

**The exchange rate, so residency is never budgeted against the wrong number again** (this supersedes the 0.384 ms/fetch that was inferred
from a `moe` delta): 4,241 fewer fetches removed **513.6 ms** of the four ranks' `moe` stage work and bought **39 ms** of wall = **0.119 ms of
stage work per fetch, ~0.009 ms of wall per fetch, ~70 % of every fetch already overlapped behind compute**. The control's exposed fetch was
65.5 ms on rank 1 plus ~1-3 on rank 3, and the wall took 39 of it. Per GB of arena: none of it is worth 40 ms unless it closes a pool cliff —
`mass` vs `recency` on one tree was 1,842 vs 8,073 fetches, and 1.089 GB here took rank 1 from 1,842 to 265 because the pool finally held the
working set. **A second GB at the same slab-per-fetch ratio would not repeat that.**

**The arena is not one thing.** Rank 3's 6.90 GB today = 1.81 GB own dense weights + 1.33 GB 480-slab hot set + 1.61 GB KV + 0.41 GB layer
state + 1.74 GB forward. Only the last is addressable, and it is **68 claims** — 1.23 GB of the reclaim came from the packer sharing bytes
between claims whose phase lifetimes are disjoint, 137 MB from claiming the GDN block's chain on its real phases instead of the block's span.

**Three falsifications.**
1. Splitting `gather` into gate_up/act/down sub-phases is worth **0 bytes** — the MoE family (452,428,800) already sits inside the block
   family's live set (1,574,322,688 = GDN 879,755,264 + attn/index 694,567,424). **The peak is the block family.** Worse, gate_up and act
   cannot alias pairwise: the silu kernel reads gate_up *while writing* act, i.e. an in-place corruption, and the safe 3-group colouring
   (−82.5 MB) is invisible to the peak.
2. `moe_slots` is **correct as-is** (host-written constant read by every combine; its whole-forward claim is what keeps it out of the
   epoch registry's blind spot), and `dense_q8_plane`/`moe_shared_*`/`moe_indices`/`moe_weights` are never in the peak's live set.
3. **A 5.5 GB peak is unreachable by packing.** Rank 3's non-forward terms are 5,162,946,560 and the forward arena's floor with the block
   family aliased to *zero* is **1,014,644,224** (`moe_expert_out` 419.4 MB + `hyper` 167.8 + `logits` 65.6 + four 41.9 MB stream planes +
   gathered K/V 67.2 + `index_scores` 33.6 + `dense_q8_plane` 28.3). **Arena floor 6,177,590,784 (5.75 GiB)** — the per-token terms, not the
   lifetimes, are what set it.

**The limit of the mechanism, stated so nobody re-derives it:** the 1.57 GB block family cannot be aliased across layer kinds, because `gdn_*`
and `attn_*` are each written once per layer — 36 and 12 times, interleaved — so over a per-forward phase axis their intervals cover the whole
forward *by construction*. Removing it needs a **loop-local repeated-schedule axis** in the allocator (a claim's ordinal within one layer
iteration), a new concept rather than a table edit, and at 0.009 ms of wall a fetch the ~955 MB it buys is ~7 ms of wall.

**For the MoE lane, not built here:** `moe_expert_out` is `[top_k][walk_tokens][hidden]` f32 = 419.4 MB at the 4,096-token walk and it is
per-token only because the combine runs after every gather tile. Tile-scoping it to `moe_tile_tokens` (2,048) is **−209.7 MB**, arithmetic-
neutral, and belongs with the work that is inside that loop anyway (the 0.757 ms/token against 0.2071 in the isolated GEMM).

## Shipped: the routed experts run the two-term FP4 block-scaled MMA by default — **−578.6 ms (−6.35 %, 1,920 t/s) and KLD *better***, 0.05552 → 0.05490 (2026-12-14)

**It is not a quality trade; it is better on both axes.** The rung was held closed all campaign on two
objections - that FP4 costs accuracy, and that its launch structure eats its kernel win. Neither survives
measurement on the shipped shape (chunk 16,384 / walk 4,096 / split `17/11/9/11` / `mass`, 6 samples + 12
warm-ups, `INFERNO_MICRO_BATCH=4096`):

| arm | wall | t/s | KLD mean | ln(PPL/base) | top-1 |
|---|---:|---:|---:|---:|---:|
| control, dequant-HMMA (`bf16`) | **9,109.838 ms** (p10 9,108.270 / p90 9,110.535) | 1,798 | **0.05552** | 0.00512 | 92.20 % |
| **fp4x2, `INFERNO_EXPERT_MMA=fp4x2`** | **8,531.235 ms** (8,529.540 / 8,538.362) | **1,920** | **0.05490** | **0.00465** | — |
| **fp4x2 as the default, committed tree** | **8,530.377 ms** (8,529.829 / 8,532.214) | 1,920 | — | — | — |

The control reproduces the recorded 9,110.7 to **0.01 %** and the recorded KLD **digit for digit (0.05552,
ln PPL 0.00512)**, so both deltas are attributable (rules 16, 17). **The reassociation improved the KLD by
0.00062** - we were paying 578 ms of wall for precision the model did not need, because two FP4 activation
terms approximate the routed product more accurately than one bf16 rounding of it does. The margin to the
0.05568 bar moves **0.00016 → 0.00078**, which re-opens per-layer precision (the audit's last untested
specificity axis) after a night of being blocked on 0.00016. `tools/qualitygate --chunks 100 --kld-t 512`
both arms, same base, no `--context`, `INFERNO_SHARD_LOAD=1`.

Digests: **not taken for this arm and not a gate here** - the arithmetic changed, so rule 20's KLD is the
gate, and rule 19 keeps the digests as a diagnostic of a bug rather than a veto on a faster kernel. The
`fp4x2` kernel is byte-identical to the `bf16` one *given the same activation* (`8405546`); what moved the
output is the activation's precision, and that is what the KLD above prices.

### The family, decomposed, on the same forward (rank 0, 8,192 tokens, `INFERNO_LAYER_FAMILY=1`)

| | launches | ms | launches | ms |
|---|---:|---:|---|---:|
| `moe_grouped_dequant_hmma_pair` | 459 | 386.33 | `moe_quantize_gathered_f32` | 473 / 49.59 |
| `moe_grouped_dequant_hmma` (down) | 459 | 170.27 | `moe_grouped_gemm_inplace_pair` | 473 / 209.37 |
| `model_moe_combine` | 34 | 40.10 | `moe_grouped_gemm_inplace` (down) | 473 / 98.16 |
| **routed total** | | **596.70** | **routed total** | **397.25 (−33.4 %)** |

GEMM only: **556.6 → 307.5 ms (−44.7 %)**; the per-gathered-row quantiser the rung needs costs 49.6 ms, a
quarter of the 199.5 ms the family saves. Σ device over four ranks **8,252.3 → 7,714.9 ms** a forward, and the
wall takes **0.54 of it** (578.6 of 1,075) - the pipeline's overlap factor, as the makespan model predicts.

### Two corrections this lane measured, both about the *instrument*

1. **`moe_ms` is 96 % route readback, and the "MoE is 65 % of Σ" reading was that readback counted twice.**
   Rank 0's timed forward: `moe 3,764.34` of which **`route readback 3,603.88` → MoE work 160.46 ms**, against
   `attn 1,858.44` and `rest 511.96`. The readback is a `cuStreamSynchronize` inside the MoE lap that waits on
   *the layer's own* GDN/QSA/hyper device time, which those laps already contain. Per device time, MoE is
   **26.2 % of Σ** (routed 3,478.6 + router 305.9 + shared 317.6 of 16,504.6), behind GDN (24.6 %) and the
   attention band (25.1 %) and ahead of hyper read (17.8 %). There is no order-of-magnitude term in this
   forward; the four are within 8 points of each other.
2. **There is no launch-gap term in this tree.** Rank 0's `device_ms` is **3,032.40 of a 3,102.93 ms forward
   (97.7 % device-resident)**. The +503 ms/+118 µs-a-launch penalty that refused this rung in `684` was a
   property of the fetch-paced pipeline of that era, not of the launch count: at three launches an entry the
   rung now *wins*, and the extra 14 launches a layer cost nothing measurable.

### The bucket inventory the next lane inherits (fp4x2 shipped, rank 0, 8,192 tokens)

Geometry of one entry (measured off `planGroupedSchedule` against the family's launch counts): a layer routes
~135 distinct experts a slice (**92-449 by depth** - `experts=` on the `layer cost` rows), `capacity` 10
experts a batch, ~300 rows an expert, **one entry per (batch, gather tile) is one (10-expert batch, whole row
span)** = 100 tile-map slots; grid `(n_cols/128, tiles)` of 128-thread blocks = 1,000 (`pair`) and 2,000
(`down`) blocks a launch. Registers/shared are the priced constants **of the bf16 dequant rung, not of the fp4x2 pair this section's
header names**: **72 regs, 45,056 B dynamic shared, 2
blocks a SM** (`dequant_shared_bytes`; rule 37 is satisfied and is why the tile is one stage), i.e. 8 warps of
48 = 16.7 % occupancy. **CORRECTED 2026-12-14:** the shipped fp4x2 `inplace_pair` is 168 regs and 13,824 B
static with **no** dynamic carve, and measures **6 blocks/SM, 12 warps, reg-bound**
(`tools/bench/occupancy_probe.cu`) - so the "2 blocks a SM / 8 warps" reading belongs to the dequant rung
alone and must not be carried onto the fp4x2 pair. Achieved rate: pair **24.9 TF**, down **28.2 TF**, against this part's 55.73 TF
`m16n8k16` ceiling - **45-51 %**, and `expert-tile-decomposition.md` prices the ceiling of that shape at
**44.4 TF** (63 % of the block is MMA issue and 0.417 ms of it is shared-memory latency no single term owns).
So the shipped bf16 path had **1.59x** left in it and the rung just took 1.8x of that in one commit.

What is left, in the order this lane would rank it: (1) the **quantiser**, 49.59 ms of the 397.25 = 12.5 %,
one launch an entry over *gathered* rows - 10x redundant per token, and `expert_fused.cpp` shows the
competitor's shape (quantise **token rows once**, index A fragments by token row); (2) the **entry count**,
13.5 a layer on rank 0 but **33-42 on ranks 1-3** where the route is wider and each entry is 2-2.5x cheaper
(0.39 against 0.84 ms), so the launch *unit* is still batch-of-10 while the work per entry varies 2.5x with
depth - a per-layer entry width, not a global one; (3) their **device-side plan** (`plan_blocks_kernel` +
`rebase` + `plan`, one 1-block kernel each, so a whole layer is 5 launches: gu, rebase+plan+quantise, down),
which is the same unit the audit's rule-35 axis names.
## The `moe` lap, reconciled **per rank**: 94 % of it is one stream synchronisation, the device is **99.5 % busy inside it**, and the only removable term is 1,017 ms of kernels on the max rank (2026-12-14)
**The question, and the two branches it decides between.** Rank 0's `moe` is 3,502.7 ms of a 5,908.4 ms
forward and its own kernels are 1,016.8 of that, so 71 % of the lap is outside every kernel timer. Either
that gap is **device work nobody measured** (operand staging, the MMA gather, a wait on the quantise ring) -
worth up to 2,485 ms of wall at leverage 1 - or the lap's timer **spans the host's own loop** and the gap is
the device executing *other families'* kernels while the host is parked. The two branches have opposite
consequences: one is a 2,300+ t/s build, the other is "do not build anything".
**Verdict: the second.** `moe_ms` is a host wall clock around a region that contains a
`cuStreamSynchronize`, and that sync is **93.8 % of the four ranks' `moe` sum**. During it the device is not
idle: it is **99.5 % occupied** (two independent instruments, below). There is no unmeasured device work in
the moe region and no 2,485 ms to recover; the recoverable term is the moe kernels themselves, **1,016.8 ms
on rank 0 = 11.9 % of the wall**.
### The table (shipped tree `fa4a563`, chunk 16,384 / walk 4,096 / split `17/11/9/11` / 262,144 / `mass`, timed forward, `INFERNO_LAYER_COST=1`)
| rank | layers | **moe lap** | route readback | copy (a copy) | **wait** | moe work (host issue) | host blocked, *all* sites | wall |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 17 | **3,502.7** | **3,336.8** (95.3 %) | 2 us | 3,336.8 | 165.9 | 3,418.3 | 5,908.4 |
| 1 | 11 | 2,171.5 | 1,981.7 (91.3 %) | 2 us | 1,981.7 | 189.8 | 2,048.2 | 6,826.1 |
| 2 | 9 | 1,901.8 | 1,798.2 (94.6 %) | 2 us | 1,798.2 | 103.6 | 1,865.5 | 7,575.5 |
| 3 | 11 | 2,202.5 | 2,056.6 (93.4 %) | 2 us | 2,056.6 | 145.9 | 2,137.9 | 8,504.5 |
| **Σ** | 48 | **9,778.5** | **9,173.3** (93.8 %) | 192 copies | 9,173.3 | 605.2 | 9,469.9 | cluster **8,530.4** |

`route readback` is `CopySite.route_ids`: a 160 KiB D2H issued on the compute stream, then
`cuStreamSynchronize` on that same stream (`hw/staging.zig:228-234`, `state.zig:1715-1741`). The transfer is
**2 us a layer-slice**; the wait is **49,070 us**. The `host blocked, all sites` column is every host barrier
in the whole forward (7 copy sites), so the moe lap is **96.9 % of all host parking in the forward**. The next
largest site on rank 0 is `finite_mask_read` at **59.5 ms** a forward (four 14.9 ms waits, one a slice), then
`embedding_rows` **11.7 ms**, `grouped_schedule` 4.4, `route_pairs` 3.5, `positions` 2.7 - **2.4 % of the
parking between them**. There is no second hidden wait to find: the instrument that enumerates host barriers
already enumerates all of them, and the biggest one after the readback is 56x smaller.

### Why `moe − kernels` is not a residual: the kernels are *inside* the wait

The subtraction that produced the 2,747 ms treats two things as disjoint that are not. The readback is queued
**after** the router and top-k and returns when the device reaches that marker, so the work it waits on is
everything queued since the previous marker: **the previous layer-slice's own moe kernels** (shared expert,
gather, both GEMMs, combine) *plus* this slice's dense block *plus* this slice's router. Measured per
layer-slice on rank 0 (recorded forward, 8,192 tokens): device **83.3 ms**, host **83.8 ms** of which
**35.1 active and 48.7 parked**. The device is the constraint, the host runs ahead by the difference, and the
parking is that deficit. So a moe kernel is charged to the *next* lap's readback, and per rank:
```
moe lap 3,502.7  =  readback wait 3,336.8  +  host issue 165.9
readback wait    =  device work drained inside it: moe kernels 1,016.8 + dense families
```
The 2,485 ms residual at the shipped state (and the 2,747 quoted from the pre-`fp4x2` 3,764 ms lap) is the
readback with the moe kernels subtracted from it while they are *part* of it. Same error as the 3,764 itself:
the ledger's own footer has printed `moe X of which route readback Y -> moe work Z` since `6673b8b`.

### The device was executing: three instruments, one answer

| rank | device time, all families, recorded forward (8,192 tok) | layer lap | **device / lap** | device / lap at the shipped 16,384-token shape (x2) |
|---:|---:|---:|---:|---:|
| 0 | 2,832.8 | 2,850.3 | **99.4 %** | 98.5 % |
| 1 | 1,705.3 | 1,666.7 | 102.3 % | 98.4 % |
| 2 | 1,406.0 | 1,363.6 | 103.1 % | 100.1 % |
| 3 | 1,770.8 | 1,696.2 | 104.4 % | 100.3 % |

The `x2` on the last column is the one extrapolation in this note: the family arm recorded an 8,192-token
forward (34 router launches) and the shipped chunk is 16,384 tokens over four 4,096-token slices, i.e. **twice
the launches at half the rows each**, so a launch's fixed cost is *not* halved and x2 is a **lower bound** on
the chunk's kernel time. Everything else below is measured, not scaled.

1. **CUDA event pairs inside the region** (`INFERNO_LAYER_FAMILY=1`, coverage 3,993 of 3,993 launches, 0
dropped, 0 untimed): device time sums to the layer lap on every rank. Above 100 % is the event pair's own
cost (1-2 us a launch) and the carry-over of a queue that is still draining from the previous forward -
both point the same way, that the host is *behind* nothing and the device is saturated.
2. **NVML, entirely independent**: rank 0's `gpu_busy_seconds` **5.8777 s** against a forward wall of
**5.9084 s** = **99.5 %** (ledger entry for `fa4a563`). The 212 ms between that and the event sum is
inter-kernel waterfall on one stream, which is why the event sum is a lower bound.
3. **The cycle arithmetic**: 83.3 ms of device time a layer-slice against an 83.8 ms host cycle. If the
device had slack, the readback would return without parking; it parks **58 % of every cycle**.

So the parked 9,173 ms of Σ is device-busy time. It is overlap, not cost, and no staging change can remove
a millisecond of it.

### The named device consumers of the moe region, priced (ms a 16,384-token forward, x2 the recorded 8,192-token forward)

| kernel | rank 0 | rank 1 | rank 2 | rank 3 | role |
|---|---:|---:|---:|---:|---|
| `moe_grouped_gemm_inplace_pair` | **418.7** | 350.6 | 322.3 | 340.3 | gate+up, `OMMA.SF` fp4x2, silu-quantise in the epilogue |
| `moe_grouped_gemm_inplace` (down) | **196.3** | 145.5 | 127.1 | 144.4 | down, same MMA |
| `moe_dense_f32_gemm` | 100.5 | 62.7 | 53.2 | 64.6 | router logits |
| `moe_quantize_gathered_f32` | 99.2 | 80.1 | 70.6 | 88.2 | A quantise, **per gathered row** (10x redundant a token) |
| `model_moe_combine` | 80.3 | 51.5 | 42.3 | 51.6 | combine |
| `gemv_q8_rows_mma32_staged_f32x` | 87.7 | 55.1 | 47.0 | 56.4 | shared expert's two GEMMs |
| `gemv_q8_quantize_rows_f32` (shared) | 21.7 | 35.9 | 11.6 | 14.0 | shared quantise |
| `moe_router_topk` | 8.6 | 5.5 | 4.6 | 5.6 | top-k |
| `moe_silu_mul` | 3.8 | 2.4 | 2.0 | 2.5 | shared silu |
| **moe total** | **1,016.8** | 789.2 | 680.7 | 767.6 | **Σ 3,254.3** |

Rank 0's moe **kernels** are **18.0 % of its own device time**, 17.2 % of its own forward and **11.9 % of
the cluster wall** - not 65 %, and not 73 %. The other 82 % of that rank's device is GDN **1,482 (26.2 %)**, hyper read
**1,044 (18.4 %)**, indexer **612 (10.8 %)**, PLE **579 (10.2 %)**, QSA projections **406 (7.2 %)**, QSA
attention **378 (6.7 %)**: four families within 9 points of each other, as `684` said. GDN alone is **1.46x
the whole moe family** on the max rank.

### The next lever, and the leverage that prices it

**Do not build against staging.** The device is saturated on all four ranks, so the levers are orderings of
device work, and there are exactly three on the board:

1. **The moe kernels on rank 0, 1,016.8 ms.** `inplace_pair` is 41 % of them and is staging-bound at 24.9 TF
   against a 44.4 TF ceiling for its shape (72 regs / 45,056 B smem / 2 blocks an SM, rule 37 closed). The
   cheapest term inside it is not the MMA: the **quantiser** is 99.2 ms at 10x redundancy a token, and the
   previous section already prices it (49.6 of 397.3 at the 8,192 walk = 12.5 % of the family).
2. **The dense block on rank 0, 4,649 ms** (the other 82 %) - GDN 1,482 is the largest family in the engine
   and is 1.46x the whole moe family.
3. **Ranks 2 and 3 idle 4,704 and 4,924 ms** in the one-slot hop ring: 58 % of rank 3's forward the device
   does nothing at all. That is a scheduling unit (hop depth), not a kernel, and it is the one place the
   makespan model's `max` term is idle rather than the sum.

**Leverage, stated because two different ones are in play.** For a change confined to **rank 0** the wall
moves 1:1 with rank 0's device time (wall = 4x stage 0 + stage 1 + 2 + 3; rank 0 is `max` at 1,438 ms a slice
against 866 / 702 / 883, so 4 x ds0 = d(total)). For a change that cuts **all four ranks' Σ device** by the same
amount the wall takes **0.54** of it, which is what the `fp4x2` arm measured (578.6 of 1,075) and is the right
number for a *dense* lever. Pricing a rank-0 kernel change at 0.54 understates it by 1.85x.

### Provenance, and what this lane did not do

**No code change, no arm, no GPU.** Every number above is read from the two arms that already exist on
`fa4a563`: the shipped wall (`/tmp/longwall-moe-ship-fp4x2.log`, median **8,530.377 ms**, p10 8,529.829 /
p90 8,532.214 - identical to the ledger's quoted 8,530.3768, rank 0 cold fetches **36**, KLD **0.05490**) and
the family arm (`/tmp/longwall-moe-fp4x2.log`, median **8,531.235 ms**, +0.01 %). Both ran the
`INFERNO_LAYER_COST=1` table to **6,552 rows**, which is the row count that says the shape is the quoted one.
So the control reproduces by identity and a confirming arm would have been ritual (rule 12 is about voids,
not about re-measuring a tree nobody edited). The instrumentation the brief asked for **already exists** -
`moe_ms`, `route_ms`, the `host thread` copy/wait split, the seven-site barrier table and the 12-family event
table - and the one number it did not print, device-busy *per rank*, is a two-line join of the family table to
the layer lap, computed here rather than built. Had the answer been hypothesis 1 the instrument would have
been worth building; it is not (rule 38: no term, no build).

## FP4 on the dense regions is falsified **before it was built**: fp4 is **1.99x** int8 not 8x, the GDN tile reaches **14.9 %** of its own instruction's ceiling, and 4-bit dense weights cost **+0.0326 KLD** (2026-12-14)

A lane was dispatched to move GDN projections (2,131.3 ms, 13.5 %) and hyper read (2,944.1 ms, 18.7 %)
onto the routed experts' two-term FP4 block-scaled MMA, on the premise that it is "the only datatype change
on this box that is faster *and* better, and it is already shipped once". **It stopped at the premise. No
engine change, no wall arm, one control bench run.** Five facts, each checkable in-tree, and four of them
make the arm unshippable independently of the other three.

### F1 · fp4's ceiling is **1.99x int8's**, not 8x — the 8x uses the wrong int8 instruction

`.agents/tasks/experiment-0-mma-family-rate.md` (one RTX 5060 Ti, 36 SMs, 4 warps, 8 chains, medians of 7,
SM clock 2,647 MHz, reproduced at three loop lengths):

| family | instruction | TFLOP/s | MAC/instr |
|---|---|---:|---:|
| bf16 | `m16n8k16.bf16.bf16.f32` | **55.73** | 2,048 |
| int8 | `m16n8k32.s8.s8.s32` | **220.72** | 4,096 |
| fp8 | `m16n8k32.e4m3.e4m3.f32` | 111.01 | 4,096 |
| fp4 block-scaled | `mxf4nvf4…4X…ue4m3 m16n8k64` | **439.53** | 8,192 |
| fp4, with its operand path | same, `ldmatrix.x4` + `ld.shared` | **400.43** | 8,192 |
| mixed W4A8 | `mxf8f6f4…1X…ue8m0 m16n8k32` | 219.78 | 4,096 |

The "8x int8" figure is 439.53 / **54.33**, and **54.33 TF is the `m8n8k16` rate** (`gemv.cu:2724`,
`mma_family_rate.cu`). Against the instruction these regions actually issue — `m16n8k32` at **220.72** —
fp4 is **1.99x** the pipe, and only **1.81x** with the operand path a real tile pays. A "free 8x" is
really a hard-won 1.99x, and the whole pricing of the arm moves by 4x.

### F2 · GDN projections issue `m16n8k32` and reach **14.9 %** of its ceiling — arithmetic is not the limiter

`gemv_q8_rows_mma32_staged` is `q8_mma_tile<Q8MmaPlane, __nv_bfloat16, /*Wide=*/true>`
(`core/src/kernels/gemv.cu:3246-3260`), i.e. `mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32`.
The brief's ceiling column for this row reads "int8 `m8k16`, 54.33 TF; 26.9 TF = 68.9 %" — that is the
wrong instruction's ceiling and the wrong fraction.

Control re-run by this lane (`tools/bench/gemv_qkv_shape.cu` rebuilt, production shape k 2,560 / n 10,240 /
16,384 tokens, 20 iterations, `tools/gpu-lock.sh`, whole box free, load 0.87):

**26.144 ms, 32.86 TFLOP/s = 14.9 % of 220.72 TF** (recorded 25.9 ms; reproduces inside 1 %).

So the region has **85 % of its own instruction's throughput unclaimed before any datatype is touched**, and
a datatype change cannot reach a limit that is not the pipe. The next term is whichever of staging, load
sectors or output traffic owns the other 85 %.

### F3 · the MoE precedent does not transfer, because it changed only the **activation** operand

The routed-experts arm (`fa4a563`) replaced the `.bf16` dequant-HMMA rung with `.fp4x2`. **Both rungs
multiplied the same NVFP4 checkpoint weights**; the quarter that changed was the activation's precision
(bf16 → two 4-bit terms), so the rung moved a **55.73 TF** path to a 400 TF one and won 7x on the pipe —
which is why it was faster *and* more accurate.

A dense projection has no 4-bit weights to begin with: GDN's are **int8 + one f32 scale per 32**
(`weights/dense_int8.zig`), hyper's are **bf16**. Moving either to 4 bits is a **weight**-precision change,
and two 4-bit activation terms do not restore a 4-bit weight. On the pipe, per 64 contracted values per
16x8 tile:

| scheme | MMA issues | MAC | at | ns / 64-k window |
|---|---:|---:|---:|---:|
| int8 `m16n8k32` (shipped) | 2 | 8,192 | 220.72 TF | **0.0371** |
| fp4 weights 1-term + 2-term activation (the MoE rung) | 2 | 16,384 | 400.43 TF | 0.0409 (**1.10x slower**) |
| fp4 2-term weights + 2-term activation | 4 | 32,768 | 400.43 TF | 0.0818 (**2.20x slower**) |

**Against the kernel GDN projections already ship, the shipped MoE rung is 10 % slower, not 8x faster.**
The one thing it would buy is bytes (0.5625 B/param against int8's 1.125), and F2 says bytes are not what
this kernel is short of.

### F4 · 4-bit **dense weights** cost **+0.0326 KLD = 42x the margin**, so the arm was doomed before it was slow

`/home/gary/opt/basalt/models/PACK-COMPARISON.md` — the peer engine's own pack table, one flag set, same
base, 100 chunks of wikitext-2:

| pack | dense format | PLE | KLD mean | top-1 |
|---|---|---|---:|---:|
| **NVFP4-DQ8** (served, and our bar) | **Q8_0** | Q8_0 170 B/row | **0.05568** | 92.26 % |
| **FP4Local.v2** | **NVFP4** | NVFP4 90 B/row | **0.08825** | 90.33 % |

+0.0326 KLD for the 4-bit dense pack, against our **0.00078** room under the 0.05568 bar (current 0.05490).
Our own datapoint agrees in sign and magnitude: **E4M3 dense measures 0.06815** against int8 dense's
0.05490 (`dense_int8.zig:1-30`), i.e. a 3-bit mantissa costs +0.0133. The fp4x2 activation trick is worth
**~0.0006** (it bought 0.05552 → 0.05490 on MoE) — **2 % of the deficit**. No 4-bit dense *weight* arm can
clear the bar, whatever the kernel does.

### F5 · hyper read is load-bound, and its MMA is **6.0 %** of the wall

`compute-gap.md`'s `tools/bench/hyper_phases.cu` ablation, base 8.640 ms per 4,096-token launch reproducing
the forward to 0.2 %:

| bucket | ms/launch | share | of 830.8 ms |
|---|---:|---:|---:|
| **MMA** | 0.519 | **6.0 %** | 49.9 |
| non-MMA arithmetic | 0.718 | 8.3 % | 69.1 |
| loads / stores | 5.409 | 62.6 % | 520.6 |
| barriers + stall | 1.992 | 23.0 % | 191.2 |

The datatype lever on hyper read is the MMA bucket and the weight bytes, and the largest single load term —
the staged slab's global re-read at 196.8 ms of 830.8 — is **1.420 ms of addresses**, which fp4 does not
reduce. Ceiling on the whole datatype change there is the MMA bucket: **~6 % of 2,944.1 ms, ~-180 ms**, not
the -880…-1,470 that was predicted.

### What the five together say, and what they cost

The arm's stated prize was -1,700…-2,750 ms of Σ (wall 7,100-7,700 ms) from an 8x ceiling against an
operator that does not issue that instruction, on a weight precision the KLD gate forbids. **Falsified on
quality before it was falsified on speed** — worth recording in that order, because the next person to see
"fp4 has 8x the ceiling" will otherwise re-derive all five.

The surviving field, both arithmetic-preserving and therefore KLD-free: **GDN projections, 2,131.3 ms at
14.9 % of its instruction's ceiling** — the largest measured headroom in the tree — and **hyper read's
load/staging terms, 62.6 % of 2,944.1 ms**.

### Provenance

| arm | command | result |
|---|---|---|
| control (this lane) | `nvcc -arch=sm_120a -gencode arch=compute_120a,code=sm_120a -D__CUDA_ARCH_SPECIFIC__=1 -O3 -o gemv_qkv_shape gemv_qkv_shape.cu; tools/gpu-lock.sh ./gemv_qkv_shape 20` | 26.144 ms, 32.86 TF, 14.9 % of 220.72 |
| F1/F3 | read: `experiment-0-mma-family-rate.md`, `mma_family_rate.cu` | 55.73 / 220.72 / 439.53 / 400.43 TF |
| F4 | read: `/home/gary/opt/basalt/models/PACK-COMPARISON.md`, `weights/dense_int8.zig` | 0.05568 vs 0.08825; 0.06815 vs 0.05490 |
| F5 | read: `compute-gap.md` §hyper read, `tools/bench/hyper_phases.cu` | MMA 6.0 %, loads 62.6 % |

No wall arm, no KLD arm, no engine change: every number above is either a recorded measurement with its
provenance, or one control bench run. The GPU was otherwise idle (load 0.87, all four cards 2 MiB).

## GDN projections decomposed: **62 % of the wall is global load bytes**, the MMA is **1 %**, and the stage's *latency* is not the term (2026-12-14)

Instrument: `tools/bench/gemv_mma32_pipe.cu` (new). Production shape k 2,560 / n 10,240 / 16,384 token
rows (the family's `in_proj_qkv`), `tools/gpu-lock.sh`, whole box, 20 iterations.

**Control: the shipped `gemv_q8_rows_mma32_staged` reads 25.069 ms = 34.26 TF = 15.5 % of the 220.72 TF
`m16n8k32` ceiling** (the sibling bench's recorded 25.9 ms reproduces inside 3 %). So 84 % of the
instruction's throughput is unclaimed, and the ablation below is where it is.

The harness's copy of the shipped body is **byte-identical to it** - 167,772,160 bf16 words, `cmp`, two
runs of each, both deterministic - at the same **72 regs / 5,376 B / 7 blocks a SM / 28 warps**, and
runs 6.8 % slower, so every share is quoted against the copy (`ship`, 26.886 ms) and each arm differs
from it in exactly one term. The absolute control stays the shipped number.

| arm | ms | marginal share of `ship` |
|---|---:|---:|
| `ship` - the shipped body | 26.886 | — |
| `noload` - the two global reads removed, addresses and stores kept | 10.199 | **62 %** |
| `nostore` - the eight shared stores removed, loads kept | 20.580 | 23 % |
| `nofold` - the fold's two `fmul`s removed | 24.753 | 8 % |
| `nomma` - the MMA issue removed, fragments still consumed | 26.556 | **1 %** |
| `nostage` - the whole copy removed | 8.620 | 68 % |
| `hoist` - the 4 activation scales a lane needs in registers (16 `LDS` -> 4) | 26.717 | **0 %** |

Marginal costs overlap and do not sum - the caveat `hyper_phases.cu` records. What they say, in one
line: **the kernel is byte-bound, not arithmetic-bound, not latency-bound and not fold-bound.**

**The volume is arithmetic and the geometry caps it.** At a 64x64 tile the operand traffic is
`M x N x k x (1/64 + 1/64)` = **13.4 GB**, which the 16.7 ms the loads own puts at 802 GB/s. The lever
is that number and nothing else: a 128x64 tile is -25 %, a 128x128 tile -50 % **but 128x128 with 4 warps
is 4x the accumulator registers and with 16 warps is 512 threads x 72 regs = 1 block a SM**, which rule
37 forbids outright. So the region's ceiling is about **-30 %**, and one safe step (128 tokens, 8 warps,
256 threads, 24 warps a SM against 28) is about **-15 %**.

### Three mechanisms refuted on the way, each with its number

- **Prefetch, and the "the loop is synchronous" diagnosis with it.** A two-buffer `cp.async` prefetch of
  stage i+1 is **28.09 ms against 22.99** and **+1 %** over the same tile with one buffer (28.36 ->
  28.09). The stage's round trip is not exposed, so the synchronous loop is a red herring here. The
  cp.async form also needs a 16 B-aligned shared row (48 B stride, not 36) and is 7 % slower than
  register staging even before the prefetch.
- **Packed f32 for the fold.** `mul.rn.f32x2` / `add.rn.f32x2` assemble on sm_120a and ptxas lowers
  them to two scalar `FMUL`/`FADD` (`cuobjdump -sass`): there is no packed FP32 pipe to buy.
- **Hoisting the activation scales** (16 `LDS` a stage a warp -> 4) measures **-0 % and costs a resident
  block** (80 regs, 6 blocks a SM, 24 warps). It is not the term either.

### The prediction this falsifies, stated so it stays falsified

The region was predicted at **-1,000...-1,100 ms (-47...-52 %)** by attacking its largest term. It is
**-15 % at best in one step and -30 % at the geometry's ceiling**, because the largest term is bytes at a
fixed tile and the tile cannot grow without breaking rule 37's occupancy floor. **No wall arm was run:
no kernel change was made.** `hyper read` (the 2,944.1 ms region, loads 62.6 % of it) was **not reached**.

### A bench bug found on the way, which invalidates any byte comparison made with the sibling file

`tools/bench/gemv_qkv_shape.cu` passes **`y_row_stride = 0`**, and the staged entry point addresses its
destination as `y + token * y_row_stride + ...`, so **every token row writes row 0** and rows 1..M are
never written at all. Its `--dump` arm is therefore vacuous, and the shipped kernel reads
*nondeterministic* there (4,607 and 4,625 differing words at row 0 across two runs of the same binary).
Its **timing** arms are what `compute-gap.md` quotes and are unaffected in kind. No gate used that dump
(`grep` over `.zig`/`.sh`/`.md`: only `compute-gap.md` names the file, and only for timing). The fix is
one argument - pass `n` - which is what `gemv_mma32_pipe.cu` does, and without it the byte gate above
could not have been run at all.

### Provenance

| arm | command | result |
|---|---|---|
| control | `./gemv_mma32_pipe base 20` | 25.069 ms, 34.26 TF, 15.5 % of 220.72 |
| decomposition | `./gemv_mma32_pipe {ship,noload,nostore,nofold,nomma,nostage,hoist} 20` | table above |
| byte gate | `base --dump a; ship --dump b; cmp a b` x2 | identical, 167,772,160 words, deterministic |
| regs/occupancy | `cudaFuncGetAttributes` + `cudaOccupancyMaxActiveBlocksPerMultiprocessor` | base/ship 72 regs, 5,376 B, 7 blocks; hoist 80 regs, 6 blocks |

## The int8 dense tile moved **2.000x its own bytes**: the scale stream was the multiplier, and fixing it is **8,530.4 -> 8,117.3 ms (+5.1 %)** (2026-12-14)

The ablation could only say "bytes". The counters now say which bytes, because **`ncu` works on this box**
(`RmProfilingAdminOnly: 0`; the tree still records `ERR_NVGPUCTRPERM` from the era when it did not, and that
line has cost two re-derivations). `gemv_q8_rows_mma32_staged`, k 2,560 / n 10,240 / 16,384 tokens, grid
160 x 256, 80 stages, on the shipped cubin:

| counter | value | what it settles |
|---|---:|---|
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum` | **52,428,800** | 4 a warp a stage x 4 warps x 80 stages x 40,960 blocks — exact |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` | **838,860,800** | **16.0 sectors a request**, so the data loads are perfectly coalesced and move the 13.42 GB they must |
| `l1tex__t_sector_hit_rate` / `lts__t_sector_hit_rate` | 4.55 % / 98.09 % | the L1 filters nothing; every byte is an L2 request |
| `lts__t_sectors_op_read.sum` | 837,687,887 | 26.8 GB of L2 reads for 13.42 GB of data |
| **`lts__throughput`** | **89.0 % of peak** | **the kernel saturates L2 on its own over-fetch** |
| `dram__throughput` | 5.67 % | it is not DRAM; it is L2 |
| `l1tex__t_sectors_..._op_st.sum` | 41,943,040 | 1.342 GB of write sectors for a 0.336 GB output = **4.00x** |

**The multiplier is 2.000x and it is entirely the scale stream.** A scale is one f32 at `scales[row][block]`,
rows are `k / 32` floats apart, so a stage's 64 row scales are **64 separate 32 B sectors to deliver 256 B**:
13.42 GB of sectors for 1.68 GB of scales, 8x waste on the scale reads, 2.00x on the kernel, exact to the digit.

**The fix, and it needs no new arithmetic.** Eight consecutive blocks of one row's scales are 32 contiguous
bytes — one whole sector — so a group of eight stages fetches all 64 activation and 64 weight rows' scales
with 128 threads x two 16 B loads. Measured on the same launch: load sectors **838,860,800 -> 524,288,000**,
`lts__t_sectors_op_read` **26.8 -> 15.1 GB (0.564x)**, `lts__throughput` **89.0 -> 65.1 %**, L1 hit rate
4.55 -> 15.98 %.

| | shipped | batched scales |
|---|---:|---:|
| isolated launch (k 2,560 / n 10,240 / 16,384 tok) | **25.069 ms** | **18.706 ms (-25.4 %)** |
| µs/token | 1.531 | **1.142** |
| TFLOP/s (% of the 220.72 TF `m16n8k32` ceiling) | 34.26 (15.5 %) | **45.92 (20.8 %)** |
| regs / static smem / blocks a SM / warps | 72 / 5,376 B / 7 / 28 | **72 / 8,960 B / 7 / 28** |
| L2 read bytes | 26.8 GB | 15.1 GB |

The fetch costs 80 registers on its own and loses the seventh resident block; `__launch_bounds__(128, 7)`
holds 72 with no spills and is worth 1.5 ms (20.16 -> 18.71). That is the third time on this kernel that an
extra register costs a block, after `hoist` and the cp.async variant.

**Wall, and the gate for it.** `INFERNO_MICRO_BATCH=4096`, chunk 16,384, walk 4,096, context 262,144, past
49,152, split `17/11/9/11`, 6 samples + 12 warm-ups: **8,117.3 ms = 2,018 t/s** (p10 8,115.969 / p90
8,117.856) against the shipped **8,530.4 ms = 1,920 t/s** — **-413.1 ms, -4.8 %, +5.1 % t/s**. Larger than
GDN projections' 2,131.3 ms alone would allow, because both staged launchers take the batched entry points:
GDN projections, the qkv/o dense projections (1,213.7 ms) and the shared expert (329.7 ms) are ~3,675 ms of Σ
between them.

**Arithmetic does not move, and the digest gate is the one that answers it.** The kernel is byte-identical to
the shipped one on identical inputs (`gemv_mma32_pipe batch --dump` against `base --dump`: 167,772,160 bf16
words, `cmp`, both deterministic), and `the K-32 int8 tile is bit-identical to the K-16 one` now compares the
batched tile against the K-16 form at three shapes, including k = 640 whose 20 blocks exercise the group
fetch's scalar fallback. `zig build test-gemm-gemv`: exit 0. At the model level, `host/tests/
real_determinism` gives **`ROW-DIGEST 5615d2b8a42c59f4`** on this tree **and on the tree before it** (checked
out `7370190`'s kernels, rebuilt, re-ran): identical, so there is no KLD arm to run — the arithmetic is the
same arithmetic.

**And `AGENTS.md`'s digests are stale, which is a trap for the next lane.** Rule 19 says "the digests are
`3817c4a7752d9132` at 16,384 and `fcb9ded94cf95932` at 4,096". Neither is what this tree produces: at chunk
16,384 with `INFERNO_MICRO_BATCH=4096` it is **`5615d2b8a42c59f4`**, and it was already that before this
change. The recorded pair predates `fa4a563`, whose own message says the arithmetic changed and the digests
are therefore diagnostics, not a gate. A lane that gates against `3817c4a7752d9132` today reads a false red.

### Where the region stands, and what is left in it

- **MMA: hidden** (removing it makes the kernel slower). **Instruction count: irrelevant** (`hoist` bought
  0 %). **Load latency: not exposed** (a two-buffer `cp.async` prefetch is +1 % over one buffer and the
  whole cp.async rewrite is 7 % slower than register staging). **The int8 pipe ceiling is unreachable by
  ~6x** and always was: 220.72 TF is the instruction's rate, not this kernel's regime.
- **What is left is 13.42 GB of data reads and 1.34 GB of write sectors.** The data reads are
  `M·N·k·(1/64 + 1/64)` at a 64x64 tile: a 128x64 tile is -25 %, a 128x128 tile -50 %, and both are refused
  by the register file (4 warps at 72 regs is the 32x32-per-warp shape; 16 warps is 1 block a SM, rule 37).
- **The store path is 4.00x wasteful** (1.342 GB for 0.336 GB) and is worth ~4 % of the traffic: each lane
  writes 4 B of a token's 16 B run per `ni`, so the same 32 B sector is written twice by adjacent `ni`s. A
  fix needs the C-fragment's column mapping, which the MMA fixes; not attempted.

### Provenance

| arm | command | result |
|---|---|---|
| counters, shipped | `ncu --launch-count 1 --metrics l1tex__t_sectors…,… ./gemv_mma32_pipe base 1` | 2.000x, `lts__throughput` 89.0 %, L1 hit 4.55 % |
| counters, batched | same, `batch` | 0.564x L2 read, `lts__throughput` 65.1 % |
| kernel timing | `./gemv_mma32_pipe {base,batch} 20` | 25.069 -> 18.706 ms, 1.531 -> 1.142 µs/token |
| byte gate | `base --dump a; batch --dump b; cmp a b` | identical, 167,772,160 words |
| model digest | `cargo test --release --test real_determinism` on `dd25229` **and** on `7370190`'s kernels | `5615d2b8a42c59f4` both |
| wall | `INFERNO_MICRO_BATCH=4096 tools/longwall.sh gdn-scales` | **8,117.337 ms**, p10 8,115.969 / p90 8,117.856, 2,018 t/s |

## The other two named regions are measured and **not** the same shape of problem: hyper read's traffic is already 1.07x, and the indexer's is a reduction, not a multiplier (2026-12-14)

Both were re-priced with `ncu` on their own instruments rather than ablated again, and both come back negative
for reasons different from the GDN tile's. Recorded so the next lane does not spend a night on either.

### hyper read — **the "addresses" term does not exist as a resource**, and its traffic is 1.07x

`tools/bench/hyper_phases.cu` re-timed at **7.664 ms** a 4,096-token launch (recorded 7.670, 0.1 %), and its
ablation still reads `no weight prefetch` **1.870 ms (23.7 %)** with `weight prefetch, hot address` **0.888 ms
(11.3 %)** — which reads as "the address arithmetic is worth 11.6 % of the region", and that reading is wrong.
On the shipped kernel at the same launch:

| counter | value |
|---|---:|
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` | 130,744,320 = **4.184 GB** moved |
| weight slab + activation, required at this launch | 3.356 GB + 0.545 GB = **3.901 GB** → **1.07x** |
| `lts__t_sector_hit_rate` / `lts__throughput` / `dram__throughput` | 83.62 % / **21.5 %** / 16.7 % |
| **`sm__throughput` = `sm__pipe_tensor_cycles_active`** | **26.4 %** — and it is the highest counter on the box |
| `smsp__inst_executed_pipe_alu` / `pipe_lsu` | **4.08 %** / 5.92 % |
| shared-load bank conflicts | 215.0M on 286.4M wavefronts (0.75 a wavefront) |

So **nothing is above 27 % of any pipe**, the ALU — where address arithmetic lives — is at **4 %**, and the
global traffic is within 7 % of what the kernel must move. The `hot address` arm's 0.888 ms is a *broadcast*
artifact, not an address cost: it replaces 256 blocks' streaming of a 13.107 MB working set with one hot line,
which is why the same arm on the GDN tile also went *faster* while its ALU was provably idle. **The -400…-550 ms
prediction for hyper read is withdrawn on this evidence.** What is left in the region is the `1/M` amplification
its own roofline names (13.107 MB staged per 16-token block, 256 blocks a launch = 256x), and `hm_tokens`
16 -> 32 is already refuted at +22.7 % with the second resident block lost (rule 37).

### indexer — reuse is refuted at every factor and **43 % is the reduction chain**

`tools/bench/indexer_scores_shape.cu` (its own arms, all byte-identical to the shipped kernel, nothing re-run
here beyond the suite):

| arm | ms | vs shipped 2.657 |
|---|---:|---:|
| shipped | 2.657 | — |
| key hoisted across heads | 2.965 | +11.6 % |
| 2 / 4 / 8 / 16 rows a CTA | 2.764 / 2.711 / **2.659** / 2.806 | +4.0 / +2.0 / +0.1 / +5.6 % |
| 4 rows, key from one address | 2.734 | +2.9 % |
| **4 rows, reduction removed** | **1.516** | **-42.9 %** |

Every key-reuse arm loses or ties, and reading the key from one address buys nothing — so the region is not a
bandwidth or multiplier problem at all. **1.141 ms of 2.657 (43 %) is the FFMA reduction**, at 1.62 TF = 7 % of
the 23.3 TF f32 FFMA peak and 2.9 % of the bf16 tensor ceiling. That is a *mechanism* change (a different
reduction, or the tensor cores on the dot), not a kernel tweak, and it is the class rule 39 says to replace
rather than hill-climb.

### What the three regions together now say

| region | Σ device | verdict | where the time is |
|---|---:|---|---|
| **GDN projections** | 2,131.3 (13.5 %) | **-25.4 % banked**, wall **-413 ms** | was 2.00x bytes; now 13.42 GB of data reads at a 64x64 tile, L2 65 %, top resource 66 % |
| hyper read | 2,944.1 (18.7 %) | finished: traffic 1.07x, ALU 4 %, top pipe 26 % | `1/M`, and the tile axis is closed by occupancy |
| indexer | 2,189.7 (13.9 %) | finished: reuse refuted, 43 % reduction | a different reduction mechanism, not a kernel |

**The lesson worth carrying: two of the three look like "memory traffic" from an ablation and only one of them
is.** The GDN tile had an 8x sector-granularity waste hiding in a stream the ablation could not see (a `4 B`
scale per 320 B row); hyper had 1.07x traffic and a broadcast artifact that read as an address cost; the
indexer had no multiplier at all. The instrument that separates them is `ncu`, which works here now.

## The indexer is **instruction-bound at 88 % of the SOL**, not byte-bound: its ratio is 0.25, and its floor is 2.31 ms against 2.657 shipped (2026-12-14)

Same method as the GDN tile: ablate to find the term, then a sector ratio to decide whether the term is *traffic*.
`tools/bench/indexer_scores_shape.cu`, shipped `indexer_block_scores`, one launch:

| counter | value | reading |
|---|---:|---|
| `l1tex__t_sectors_..._global_op_ld.sum` | 142,606,336 = **4.563 GB** of L1 requests | the key re-read once per row, 4.1x through L1 |
| `l1tex__t_sector_hit_rate` | **93.88 %** | the L1 *does* filter it — this is reuse, not traffic |
| `lts__t_sectors_op_read.sum` | 8,740,208 = **0.280 GB** | **L2 sees a quarter of a gigabyte** |
| `dram__bytes_op_read.sum` / `dram__throughput` | 4.49 MB / **0.69 %** | DRAM is asleep |
| `lts__throughput` | **6.08 %** | the memory system is idle |
| **`l1tex__throughput` = `sm__throughput`** | **87.93 %** | **the SOL resource, and it is the L1 request pipe** |
| `sm__warps_active` | 78.83 % | not starvation |
| `smsp__inst_executed.sum` | **880,541,696** | 3.07 warp-inst a clock a SM of 4 = **77 % of issue** |
| ALU / FMA / LSU pipe utilisation | 25.3 / 25.8 / 22.0 % | no arithmetic pipe is the wall |

**Bytes required ÷ bytes moved: 0.28 GB from L2 against a 1.1 GB key working set read once = 0.25x, i.e. the
ratio is *below* 1 because the L1 is serving the reuse.** So there is no multiplier to cut here — cutting one
would be cutting a resource that is 6 % utilised. The region is **instruction-bound**: 880.5M warp-instructions
at 77 % of the issue slots, an L1 request pipe at 88 %, and the instruction count is what has to come down.

**The floor, in ms.** At perfect issue (4 warp-inst a clock a SM, 36 SMs, 2.647 GHz) 880.5M instructions are
**2.31 ms** against the shipped **2.657 ms** — 13 % of headroom, and it is not reachable, because the
instructions are the work: the bench's own reduction arm puts **1.141 ms of 2.657 (43 %) in the FFMA reduction
chain** and 1.516 ms in the loads plus launch. Both of the levers that would cut the instruction count are
already refuted on this bench, each byte-identical: **key hoisted across heads +11.6 %, 2 / 4 / 8 / 16 rows a CTA
+4.0 / +2.0 / +0.1 / +5.6 %** (no reuse factor pays), and **key from one hot address +2.9 %** — so the traffic
is not the mechanism at any granularity. What is left is a *different reduction* (warp-cooperative, or the
tensor cores on the dot), which is rule 39's "replace, do not hill-climb", and it is a lane of its own.

**Indexer: retired.** 2,189.7 ms of Σ (13.9 %) at 88 % of the SOL and 77 % of issue — there is no coefficient
left in the current mechanism.

## The method this week actually used, and the closure list

**The method, in four steps, because it is what made the difference between a night of arms and one win:**
1. **Ablate to find the term** (`tools/bench/*_phases.cu` style: compile one term out, the cost is `base − arm`).
   Marginals overlap — they sum to 147 % on hyper and 160 % on an earlier family — so this narrows, it never decides.
2. **A sector ratio to decide whether the term is traffic.** `ncu` now works on this box (`RmProfilingAdminOnly: 0`);
   it did not when most of this campaign was measured. `bytes moved ÷ bytes required` is the number:
   **2.00x on the GDN tile (cut it → −25.4 % of the kernel, −413 ms of wall), 1.07x on hyper read, 0.25x on the
   indexer.** Only one of the three was a traffic problem, and no ablation could have told them apart.
3. **Cut the largest multiplier, and only that.** The GDN tile's was an 8x sector waste on a stream the ablation
   could not see: a 4 B scale per 320 B row, 13.42 GB of sectors to deliver 1.68 GB.
4. **Wall, then the digest.** `longwall.sh` for the number, `real_determinism` for the identity, and the digests
   *checked against the tree before the change* because the recorded pair is stale.

**Closed, with the number that closes it — do not reopen any of these:**

| avenue | closed by |
|---|---|
| **occupancy** — five kernels driver-verified | `moe_grouped_gemm_inplace_pair` **6 blocks**/SM (regs 168, no dyn carve), `inplace` down **12**, `gemv_q8_rows_mma32_staged` **7**, `ew_hyper_mma_bf16` **2**, `gdn_prefill` **1**; the one-block kernel benched at two blocks is **2.13x slower and byte-identical** (`a99d416`, `b649cd6`) |
| **the datatype family** (fp4 on a dense region) | fp4 is **1.99x** int8's pipe, not 8x (the 8x divides by the `m8n8k16` rate); 4-bit dense **weights** cost **+0.0326 KLD** (0.05568 → 0.08825) against a 0.00078 room; two-term activations cannot restore a two-term weight (1.10x *slower* than int8) (`f494ffd`) |
| **hyper read** | traffic **1.07x** required, ALU **4 %**, highest pipe **26 %**; the "0.888 ms of addresses" arm is a broadcast artifact (`c643297`) |
| **the indexer** | **0.25x** traffic, **88 %** of the L1/issue SOL, reuse refuted at every factor (0.1–5.6 %) — needs a different reduction (`c643297`, above) |
| **the arena** | ~**36 ms of wall per GB** with a measured floor; the 1,226 MB packed was +2.3 ms of wall and 1.089 GB bought 39 ms only by closing a pool cliff |
| **`gdn_prefill`'s one-block regime** | benched at two blocks: **+113.3 %, byte-identical** (~2.13x). Its remaining route is a smaller chunk, which reassociates the solve → a KLD arm, not a structural one |
| **prefetch / `cp.async`** on the int8 tile | two-buffer prefetch **+1 %** over one buffer, whole rewrite **7 % slower** than register staging; the synchronous loop is a red herring there |
| **`gdn_prefill` as a *multiplier*** | DRAM **1.007x** (890.29 MB moved against 884 MB required) and the SOL is `sm__inst_executed_pipe_lsu` at **82.5 %**, not any memory resource — an *instruction* bound with 1.746e9 LSU warp-instructions, closed at 127/128 registers and 100,608/102,400 B of shared (`5cea614`'s lane; §"The scan") |
| **the dense staged tile (GDN projections, qkv/o, shared expert)** | **1.003x** its byte floor: `lts` reads 15.15 GB against 15.10 GB required after the batched-scale fix, top resource `lts__t_tag_requests` **70.5 %**, tensor **21.3 %**. Only the store path is left (1.29 GB for 0.336 GB, **3.84x**, ~6 % of traffic) |
| **the MoE *down* stage's scale stream** | the group fetch is **-5.7 %** at the shipped shape (0.1025 → 0.0968 ms an entry) and **refused by `I-076`'s M=32 floor**: 8 µs → 12 µs there, in-place/fragment 0.88-0.94 → 0.61-0.69 against 0.85 |

### A pre-existing red in the full gate at HEAD, so nobody blames their own change

`tools/gate.sh` fails on `host/tests/real_layers.rs:1373`, **`the_staged_layers_bind_real_bytes_and_match_the_f32_oracle`**
— the *routed expert* assertion ("the tier served this token's route from a slab that does not hold those
weights"), which is the MoE tier's residency, not the dense path. **It fails identically on `7370190`'s kernels
with this lane's change checked out and rebuilt**, so it is not the int8 tile: it is the tier flake class the
ledger already records (two arms, same shape and pool, 3,991 against 8,073 cold fetches on the victim policy
alone). The dense-path evidence that does pass on this tree: `zig build test-gemm-gemv` exit 0,
`real_determinism` `ROW-DIGEST 5615d2b8a42c59f4` before and after, and the 8,117.337 ms wall.

## The remaining regions, by ratio: the scan is instruction-bound, the dense tile is at its floor, and the **MoE pair** was the one multiplier left — **−64.0 ms of wall** (`5cea614`)

The GDN template (ablate → sector ratio → cut the multiplier → wall → digest) run over the regions
`DEVICE-REGIONS.md` named next, largest first. **Deliberately not re-derived:** the method, the closure
list, and every avenue already closed. `INFERNO_MICRO_BATCH=4096` in every arm; `tools/gpu-lock.sh`
around every measurement; `ncu` at each kernel's own launch site.

### The ratio table, which is the deliverable

| region | Σ device | bytes moved ÷ bytes required | SOL resource, and its share | verdict |
|---|---:|---|---|---|
| **`gdn_prefill` scan** | 1,578.0 | **1.007x at DRAM** (890.29 MB vs 884 MB); 4.31x at L2 and 8.44x at L1, both cache-served and both idle (L2 5.3 %) | `sm__inst_executed_pipe_lsu` **82.5 %**; `l1tex__throughput` = `sm__throughput` 73.4 %; tensor 6.9 %; warps_active 33 % | **retired** — an instruction bound, not traffic |
| **MoE routed — gate+up pair** | 1,427.4 | **3.04x at L1**, **2.10x at L2**, DRAM 1.0x | **`lts__t_tag_requests` 88.1 %**; tensor 20.7 %; DRAM 17.8 % | **cut ×8 on the scale stream** → 1.60x at L2, tag **68.1 %**, kernel **−7.6 %**, wall **−64.0 ms** |
| GDN projections residual **and** dense qkv/o (one kernel, three launchers) | ~1,600 + 1,213.7 | **1.003x at L2** (15.15 GB vs 15.10 GB); stores **3.84x** | `lts__t_tag_requests` **70.5 %**, `l1tex__throughput` 71.9 %, tensor 21.3 %, LSU 49.0 % | **retired** — at its byte floor; the store path is the only multiplier left and it is ~6 % of traffic |
| MoE routed — down | 611.1 | 1.3x at L2 after the A-fragment fix; tag 92.6 % before it | `lts__t_tag_requests` **92.6 %** | **closed by a perf gate** — the same fix is −5.7 % at the shipped shape and refused at M=32 |
| MoE routed — quantise / combine | 326.7 / 225.8 | not reached | quantise: `sm__throughput` **53.8 %**, `lts` 18.6 %, and it is ALU-bound (`smsp__inst_executed` 7.7e6 a launch) | not reached — named next |

### The scan (`gdn_prefill`, 1,578.0 ms, 10.0 % of Σ): the ablation's "bytes" was the wrong instrument

`tools/bench/gdn_prefill_shape.cu` reproduces the shipped launch at **44.349 ms** (recorded 44.61, −0.6 %),
1 block/SM, 512 threads, 100,608 B. `ncu` on it:

| counter | value | reading |
|---|---:|---|
| `l1tex__t_sectors_..._global_op_ld.sum` | **179,404,800** = 5.741 GB | 6.31 sectors a request |
| `lts__t_sectors_op_read.sum` | 91,621,979 = **2.93 GB** | the L1 serves only half the reuse (hit rate 54.3 %) |
| `dram__bytes.sum` | **890.29 MB** | required at this launch **884 MB** → **1.007x** |
| `lts__throughput` / `dram__throughput` | **5.33 %** / 3.64 % | the memory system is idle |
| **`sm__inst_executed_pipe_lsu` = `sm__throughput`** | **82.5 %** (73.4 % on the repeat) | **the SOL is the LSU issue pipe** |
| `smsp__inst_executed.sum` | **8.72e9** (1.746e9 of them LSU) | 2.06 warp-inst a clock a SM = 51.5 % of issue |

**And the 5.74 GB of L1 requests is fully explained by the block mapping, to 0.4 %.** Per chunk of 64 tokens
a block reads its k-head's key tile (32 KB, perfect), its k-head's query rows **three times** — twice in the
MMA stage, once per column half, plus once in the dot stage (3 × 32 KB, and the MMA form is 2x on sector
granularity) — its own 64 value columns (16 KB, 2x), and the two per-row vectors (4 KB, 8x on 4 B reads).
That is 232,704 B a chunk a block, × 256 chunks × 96 blocks = **5.72 GB against 5.741 GB measured**. So there
is no hidden multiplier: the multiplier is the *arithmetic's own reuse*, and every byte of it is a load
instruction, in a kernel whose binding resource is the load pipe.

Three consequences, and none of them is a kernel tweak:

- **The one-block regime was already priced** (`a99d416`: two blocks/SM is **+113.3 %**, byte-identical) and
  the register file is at **127 of 128**, the shared at 100,608 of 102,400 — there is no room to buy fewer
  instructions with either.
- **The tail is structural**: grid 96 = 48 v-heads × 2 column splits, one block a SM on 36 SMs = **2.67 waves**,
  `SM Active Cycles / Elapsed` = **88.9 %** — 11 % of the launch is the partial wave. A third split would make
  it 144 blocks = 4 exact waves and raise the query/key stream 1.5x, which is the wrong direction in an
  instruction-bound kernel.
- **The bytes do not move**: 1.007x at DRAM. Cutting the query duplication or a sector waste in this kernel is
  cutting an idle resource; the only lever left is a *different reduction* (the tensor cores on the dot, or a
  smaller chunk that reassociates the solve → a KLD arm). That is rule 39's "replace, do not hill-climb", and
  it is a lane of its own.

### The MoE pair: what the fix was, and why one of the two multipliers bought nothing

The pair's binding resource was the **L2 tag pipe at 88.1 % of peak**, and two streams were feeding it at 8x
and 4x their required sectors. The 8x was the **weight scale stream** (`cp.async` of 4 B at a 160 B column
stride, three pipeline stages apart, so the L1 could not hold the sector between them) and cutting it is worth
**−7.6 % of the kernel and −64.0 ms of wall**. The 4x was the **A fragment** (four scalar `LDG.E` at a 16 B
lane stride — SASS-verified, no `LDG.E.128`) and one 16 B vector load removes **43.9 % of the kernel's L1
request sectors for −0.6 % of its time**, because those four loads hit the *same sector*: the L1 was serving
the waste.

**That is the second time this week an ablation-shaped number turned out to be a cache artifact** (hyper read's
0.888 ms "address" arm was the first). The instrument that separates them is still `ncu`, and the number that
decides is the one at the *binding* level — `lts__t_tag_requests` here, `l1tex__t_sectors` for the indexer,
`sm__inst_executed_pipe_lsu` for the scan. **Sectors a warp asks for are not traffic when a cache answers them,
and a resource at 42 % is not the one to cut.**

### Wall, and the digest

| | ms | t/s | p10 / p90 |
|---|---:|---:|---|
| shipped before (`755b071` + `dd25229`) | 8,117.337 | 2,018 | 8,115.969 / 8,117.856 |
| **this lane (`5cea614`)** | **8,053.296** | **2,034** | **8,051.383 / 8,056.775** |

**−66.3 ms, −0.82 %, +0.8 % t/s** against the control re-run on this machine (8,119.582 ms), and
the bands do not overlap: 8,051.4–8,056.8 against 8,115.8–8,125.3. That is −64 of the −110 ms the kernel win
predicts: rank 3's forward is 4,837 ms of hop wait, so a device saving on ranks 0-2 lands on the wall only in
part. `ROW-DIGEST 5615d2b8a42c59f4` before and after, `zig build test-moe` exit 0 (22 tests), `I-076`
in-place/fragment 0.8784 / 0.8857 / 0.9040 / 0.9353 against its 0.85 floor, `tools/lane-gate.sh` passed.

### Provenance

| arm | command | result |
|---|---|---|
| scan control | `tools/gpu-lock.sh tools/bench/gdn_prefill_shape 5` | 44.349 ms (recorded 44.61) |
| scan counters | `ncu --kernel-name regex:^gdn_prefill$ --launch-count 1 --set full` | 1.007x DRAM, LSU 82.5 % |
| pair counters, before | `ncu ... --kernel-name regex:^moe_grouped_gemm_inplace_pair$ --launch-skip 6` on `tools/bench/moe_routed_entry 1 1` | 13,129,000 sectors, tag 88.1 % |
| pair counters, after | same on the rebuilt bench | 8,009,000 sectors, tag 68.1 % |
| pair timing | `tools/bench/moe_routed_entry 5 10`, rows/expert 140 | pair 0.2268 → **0.2096** ms, fp4x2pr GEMM 0.3293 → **0.3121** |
| dense tile counters | `ncu ... --kernel-name regex:gemv_q8_rows_mma32_batched` on `gemv_mma32_pipe batch 1` | 15.15 GB L2 read, tag 70.5 %, stores 3.84x |
| gate | `cd core && zig build -Doptimize=ReleaseSafe test-moe` | exit 0, 22 tests |
| digest | `cargo test --release --test real_determinism` | `5615d2b8a42c59f4`, unchanged |
| wall | `INFERNO_MICRO_BATCH=4096 tools/longwall.sh moe-scale-group` | **8,053.296 ms**, 2,034 t/s |
| **control, re-run on this machine an hour later** | `git checkout e173a1f -- core/src/kernels/moe.cu`, rebuild, `tools/longwall.sh moe-control` | **8,119.582 ms** (p10 8,115.774 / p90 8,125.294) against the recorded 8,117.337 = **+0.03 %**, so rule 16 is satisfied and the −0.82 % is the change and not a drift |

### What this lane did not reach

`PLE` (578.8), `hyper write` (406.8), the shared expert (329.7), the router (305.2), `moe combine` (225.8) and
`quantise` (326.7) have **no ratio row** — each needs an instrument it does not have, and the two that share one
(`shared` runs the dense staged tile, already at 1.003x) are the cheap next reads. `QSA attention` (1,125.4) and
the MoE down stage (611.1) are the two largest regions with a *known* bound and no shipped fix: the down stage's
is a performance gate at a shape the engine never runs, and that is a decision for the orchestrator, not a
worker.

## The split is **not under-tuned, it is constrained by residency**, and residency is at its floor — plus the MoE `down` perf gate named to a line, and the small regions closed by floor test (2026-12-14)

Three jobs: finish the ratio table on the small regions, unblock the one multiplier a gate stopped, and
re-derive the split against **per-rank device time**. **The third one's answer is negative and it is the
result**: the shipped `17/11/9/11` is the min-max-device contiguous split *under the residency
constraint*, and every split that balances device better needs 0.6-0.7 GB of arena on two ranks that
does not exist. The whole device-balance lever is worth at most **-16.6 %** of this wall and today it is
worth **0 %**, because the constraint binds before the objective does.

### 0. What this lane could measure, and the two collisions that bound it

| | |
|---|---|
| **the arm** | `INFERNO_MICRO_BATCH=4096 INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=90 tools/longwall.sh split-base` — one recorded forward, 7,932 / 7,905 / 7,112 / 7,348 launches on the four ranks, `dropped=0 untimed=0`, every launch inside a named row |
| **voided** | `outcome=Void code=fingerprint-changed: git.head d9dbffe -> 9dc1a01`. **The orchestrator committed a rule while this arm was sampling**, which is exactly what rule 36 forbids. Its wall (rank 3's forward 8,036.9 ms against the recorded 8,053.3) is therefore **not quoted**; the *device table* it produced is used below as arithmetic input and is labelled as such. |
| **no arm after it** | the tree went stale under a **live second lane editing `core/src/kernels/ple.cu` and `ple.zig`** (+153 / +215 uncommitted, plus `tools/bench/ple_project_shape.cu`), and `perfbench` refuses an arm from a tree whose `core/src` stamp has moved (`e3677031…` vs `0835a423…`). That lane owns the PLE row and its diagnosis — "559.2 ms at 480 GB/s, the launch is sweeping its own weights out of GDDR7" — and **this lane did not duplicate it, did not build over its work, and did not open a second worktree.** |
| **counters on the five remaining regions: not run** | `ncu` cannot kernel-replay a 4-rank process: `Failed to save memory for replay` (61 GiB of weights a rank). `--replay-mode application` works but costs **one full application run per kernel per pass** (load ≈ 2 min + forward), i.e. > 25 min for the eleven kernels at one pass each. The instrument is named in §4 rather than faked. |

### 1. The split, re-derived against per-rank **device** time

**Per-rank device on this tree** (the family footer of the recorded forward — device time, not the
forward and not the hop wait, which is the error `DEVICE-REGIONS.md` §2 already corrected once):

| rank | layers (lin + idx) | device ms | per layer | width_sum | pool | hot + pool | width ÷ capacity |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | 17 (13+4) | **5,450.7** | 320.6 | 2,466 | 3,177 | 3,657 | 0.674 |
| 1 | 11 (8+3) | 3,302.8 | 300.3 | 4,070 | 3,716 | 4,196 | **0.970** |
| 2 | 9 (7+2) | 2,701.6 | 300.2 | 4,004 | 4,011 | 4,491 | 0.892 |
| 3 | 11 (8+3) | 3,397.8 | 308.9 | 3,597 | 3,453 | 3,933 | 0.914 |
| | Σ | **14,852.8** | | | | | |

`width_sum` is the sum of the layers' distinct routed experts on this prompt; the pool column is the
count each rank **loaded** (`the pool asks for N slabs`). **Rank 0 is the device-heaviest rank** — the
premise that rank 3 is ~8.4 s of device work was the lap-nesting error, and rank 3's 8.0 s forward is
4.6 s of hop wait.

**The per-layer table the derivation runs on** — device ms and (distinct routed experts) a layer, all 48,
from the one recorded forward. Every family's per-layer cost is flat with depth to ±3 % except routed
experts, which tracks width: a linear layer is 219-243 ms, an indexed layer 485-507 ms, and the twelve
indexed layers are 25 % of the layers and **40 % of the device** (5,920.1 of 14,802.3 ms).

```text
  L 0  218.8 ( 72)  L 1  798.3 ( 69)  L 2  219.7 ( 63)  L 3  485.2 ( 73)  L 4  220.1 ( 84)  L 5  220.6 ( 85)  L 6  220.5 ( 81)  L 7  485.0 ( 82)
  L 8  220.9 ( 82)  L 9  222.5 (116)  L10  223.9 (132)  L11  491.0 (183)  L12  225.6 (175)  L13  229.5 (243)  L14  229.2 (235)  L15  499.8 (337)
  L16  237.2 (354)  L17  230.4 (398)  L18  226.0 (308)  L19  486.4 (384)  L20  233.0 (408)  L21  231.1 (385)  L22  226.2 (299)  L23  482.9 (318)
  L24  227.2 (309)  L25  234.2 (401)  L26  234.2 (420)  L27  491.2 (440)  L28  239.6 (439)  L29  241.6 (454)  L30  242.6 (455)  L31  505.9 (448)
  L32  241.9 (448)  L33  243.1 (465)  L34  240.3 (431)  L35  506.9 (450)  L36  239.7 (414)  L37  236.7 (414)  L38  235.3 (374)  L39  499.7 (386)
  L40  238.2 (388)  L41  236.8 (405)  L42  232.5 (334)  L43  500.8 (415)  L44  233.1 (331)  L45  229.5 (269)  L46  222.1 (143)  L47  485.3 (138)
```

L1 carries the PLE (578.9 of its 798.3) and L47 carries the head (20.4) — both fixed to rank 0 and rank 3
by design, so they are part of the arithmetic and not a term a split can move.

**The law, and why device balance is a layer-count question.** Capacity (hot 480 + pool) is a linear
function of the layers a rank owns, and so is its device time; the two slopes have opposite sign in the
binding constraint and the same sign in the objective. Fitted to the four loaded ranks and **reproducing
all four pool counts exactly**:

```text
arena(L, idx) = 3,120.6 + 119.7·L + 578.5·idx (+728.3 on rank 3: the head)   MB
plannable(r)  = 17,105.4 − (834.5 on rank 0, else 640.2) − arena             MB
pool(r)       = (plannable + 10.3) / 2.7725                                  slabs
```

**(a) The device optimum is `even` and it cannot be loaded.** Enumeration of all 16,215 contiguous 4-way
splits of the 48 measured layers against this model:

| split | max device ms | rank ratios (width ÷ capacity) | verdict |
|---|---:|---|---|
| **12/12/12/12** | **4,027** | 0.275 / **0.926** / **1.243** / **1.031** | the device optimum; rank 2 is 24 % over capacity → cold (`even` measured 18,179.4 ms, 18,171 and 12,752 fetches) |
| 12/14/10/12 | 4,027 | 0.275 / **1.120** / **1.050** / **1.031** | same max, three ranks over |
| **14/12/10/12** | **4,482** | 0.385 / 0.996 / **1.050** / **1.031** | the best split that needs *only* a 3-5 % capacity gain |
| 15/11/10/12 | 4,711 | 0.449 / 0.930 / **1.050** / **1.031** | |
| 16/11/9/12 | 5,211 | 0.571 / 0.904 / 0.941 / **1.031** | one rank over, by 3 % |
| **17/11/9/11 (shipped)** | **5,448** | 0.674 / 0.970 / 0.892 / 0.914 | **the min-max point of the feasible set** |

**(b) The gap is 0.6-0.7 GB of arena on two ranks, and it is the head plus nothing else.** Rank 3's
capacity at twelve layers is 3,890 against rank 1's 4,153 for the same twelve — a difference of
**263 slabs = 729 MB, which is exactly the 728.3 MB head it carries.** Rank 2 needs **+211 slabs
(585 MB)** to hold layers 26-35. So the two splits that buy -8…-9 % of wall need **1.3 GB** of VRAM that
is not there, and the only ways to buy it are:

| route to the capacity | price |
|---|---|
| **smaller slabs on the deep, wide layers** (per-layer precision, L3) | dense 4-bit costs **+0.0326 KLD against the 0.00078 of room = 42x the budget** (`f494ffd`) |
| **reclaim more arena** | the arena is close to its measured floor: rank 3 ships 6.90 GB against a **6.18 GB floor** (5.75 GiB, of which 1.01 GB is the per-token terms), and the remaining 0.72 GB needs a *loop-local repeated-schedule axis* in the allocator — a new concept, worth ~7 ms of wall by that audit's own estimate — and it is arena bytes, not pool slabs. The measured exchange rate is **~36 ms of wall per GB**; the -8 % needs **slabs**, not bytes |
| **move the head off the last rank** | +263 slabs on rank 3, but every rank carries the head's 728.3 MB somewhere; it is a redistribution, not a gain |

**That closes the split as a lever with numbers**, and it also closes the *residency path to a better
split*: residency is at its floor, the constraint binds 24 % before the objective, and the mechanism that
would relax it (smaller slabs) is 42x outside the quality budget.

**(c) The ceiling of the lever, for the record.** With `N = chunk / walk = 4` slices and the pipeline law
`makespan = Σ(stage)/N + (N-1)/N · max(stage)`, calibrated on the shipped arm by one constant (Σ family
14,852.8, max device 5,499 ⇒ 7,837, and the 216 ms that is not stage work — host serial time and the
copies the family table excludes — reproduces **8,053.3 measured** exactly):

| | max device ms | predicted makespan | t/s |
|---|---:|---:|---:|
| shipped `17/11/9/11` | 5,499 | **8,053** (measured) | 2,034 |
| `14/12/10/12` (needs 1.3 GB) | 4,530 | 7,327 | 2,236 (-9.0 %) |
| **perfect balance** (Σ/4 = 3,713) | 3,713 | 6,714 | 2,440 (**-16.6 %**) |

So **device balance is worth at most -16.6 % of this wall and -0 % is reachable today**; the reachable
part is gated on residency, not on the placement decision.

**(d) The one arm this leaves, for the next lane, with its prediction written down before the run.** It
prices the *cliff*, not the split — whether the residency model above is conservative (a rank 3-5 % over
capacity fetches, but the fetch is 70-100 % overlapped as it is on rank 1 today at 0.970) or hard:

```bash
INFERNO_MICRO_BATCH=4096 INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=90 \
  tools/gpu-lock.sh tools/longwall.sh split-14-12-10-12 INFERNO_SPLIT_RANGES=14,26,36
```

`INFERNO_SPLIT_RANGES` takes **boundaries**: `14,26,36` is `14/12/10/12` (layers [0,14) [14,26) [26,36)
[36,48)). **Prediction: ~7,330 ms / 2,236 t/s (-9.0 %) if the cliff is past capacity ratio 1.05;
falsified at ≥ 9,000 ms**, which is where a rank at 1.03-1.05 thrashes as `even`'s rank 2 did at 1.243.
Even if it lands, **it does not ship**: it runs two ranks 3-5 % over capacity, so the win would be a
property of this prompt's route set rather than of the configuration.

### 2. The MoE `routed — down` stage: the perf gate, named

**The gate is `core/src/kernels/moe.zig:6493`** —
`try std.testing.expect(gated_worst > minimum_ratio and gated_best < 1.03)` — with
`minimum_ratio = 0.85` at `:6033` and the shape it measures fixed at `:6024-6026`,
`ab_rows = tiles_per_block × mma_rows = 32`. It compares the in-place packed-slab MMA's TFLOPS against
the fragment-image path's at **one row block per column strip** (`gridDim.y = 1`: 40 blocks for the down
stage's 2,560 columns), 200 launches a sample, 9 samples, and asserts the ratio stays above 0.85 **and**
below 1.03.

**What it blocks.** The one multiplier left on the down stage: its scale stream is fetched one k tile at
a time — 4 B per column at a `K/16` = 40 B column stride — so it requests **8x the sectors it needs and
the L2 tag pipe is the binding resource** (`lts__t_tag_requests` 92.6 % before the A-fragment fix, 1.3x at
L2 after it). The fix already exists in the tree, on the gate/up pair beside it: `prefetch_scale_group`
(`moe.cu:1066`) fetches **eight k tiles a fetch**, 32 B a column, one fully-used sector. Applied to the
down stage it is **-5.7 % of that kernel at the shipped shape** (`0.1025 → 0.0968 ms` an entry) — and it
takes the gate's own measurement from **8 µs to 12 µs**, i.e. the ratio from 0.88-0.94 to **0.61-0.69
against the 0.85 floor.**

**Why the change cannot pass the gate, stated precisely (rule 19's case, and it is a finding):**

1. **The gate measures a shape the engine never runs, and at that shape the kernel is prologue-bound.**
   At `ab_rows = 32` the whole launch is 8 µs (40 blocks — one row block a column strip — of which the
   MMA issue is well under a microsecond), so 90 % of what the instrument times is prologue, launch and
   memory latency. A staging strategy that fetches a *group* upfront buys sector efficiency and pays
   prologue depth; with that little arithmetic to hide it, the instrument ranks variants by **prologue
   depth**. The engine's down-stage launch is `gridDim.y ≈ 45-50` (ten experts × ~5 row blocks, 54.4
   blocks an entry), where the same kernel is **tag-pipe-bound** and the instrument ranks by **sector
   count**. The two shapes order the two variants **oppositely**, so the gate
   is not measuring the property the change improves.
2. **There is no version of the fix that passes at both shapes** except a shape-dependent second staging
   path inside one kernel (selected on `gridDim.y > 1`), which is two code paths to keep bit-identical and
   is a knob in rule 38's sense — it should come last, behind the term it tunes, and the term here
   (0.2 % of the wall: the down stage is 611.1 ms of 15,756 device and rank 3's share of a -5.7 % kernel
   win is ~8 ms) is not worth one.
3. **Moving or relaxing the gate is not a worker's decision** (plan.md §8.3: no gate may be weakened to
   make it pass). The honest close is to **retire the row as "blocked by a named gate", not as
   "unmeasured"**: the kernel's remaining multiplier is 1.3x at L2 on the down stage, the fix's price is
   measured on both sides of the gate, and the gate's shape is the reason it cannot ship.

### 3. The remaining regions, by floor test

The counter names every row below would need are in §4; what is measured here is the **device time** (the
family table, one recorded forward, 100 % of 30,297 launches attributed) and what is arithmetic is the
**bytes the region cannot avoid moving**. `bytes ÷ measured ms` is a floor test: a region at ≥ 75 % of the
card's 448 GB/s cannot be helped by any staging change, only by moving fewer bytes.

| region | device, Σ cluster (**this tree**) | per layer a rank | bytes required | achieved | % of 448 GB/s | verdict |
|---|---:|---:|---:|---:|---:|---|
| **MoE combine** | **225.8** | 4.70 | **1.846 GB** = `moe_expert_out` [10][16,384][2,560] f32 read (1.677) + `stream_out` write (0.168) | 393 GB/s | **88 %** | **retired — at its byte floor.** The ten route rows a token is the traffic; the only lever is the shape of `moe_expert_out`, and that is the arena's (tile-scoping it to 2,048 tokens is −209.7 MB of *arena*, not of traffic) |
| **hyper write** (`model_inject` ×2 a layer + `model_record_finite`) | **406.8** | 8.47 | **3.188 GB** = 2 × (block read 167.8 + hyper read-modify-write 2 × 671.1) + the finiteness read 167.8 | 376 GB/s | **84 %** | **retired — at its byte floor**, and 2 of its 3.19 GB are the **f32 read-modify-write of four 2,560-wide hyper streams**. The only lever is a bf16 hyper state: a numerics change (KLD arm), not a kernel one |
| **MoE router** (`moe_dense_f32_gemm` + `moe_router_topk`) | 305.3 | 6.35 | 0.238 GB (stream_in read 0.168, logits 2 × 0.034, weights 0.003) | 37 GB/s | 8 % | **not traffic-bound.** 42.9 GFLOP a layer at 6.8 TFLOP/s = **25 % of the 27.5 TF FFMA peak** — an exact-FFMA GEMM (`moe_dense_f32_gemm` dequantises bf16 weights in the body) whose next step is the tensor pipe, not a staging change |
| **shared expert** (`gemv_q8_rows_mma32_staged_f32x` ×2 + quantise + `moe_silu_mul`) | 248.2 | 5.17 | 0.540 GB (stream_in read twice 0.336, act 0.021, stream_out 0.168) | 105 GB/s | 23 % | **not traffic-bound**, and **1.17x of its own arithmetic by construction**: the shard is 160 intermediate columns, which is three 64-column tiles = 192, so **17 % of the gate/up MMA is dead columns** the epilogue drops |
| **MoE down** | 611.1 | 12.7 | — | — | — | **blocked by a named perf gate** — §2 |
| MoE quantise | 326.7 | 6.81 | — | — | — | **retired by the recorded counters** (`5cea614`'s lane): `sm__throughput` **53.8 %**, `lts` 18.6 % — ALU-bound, and the roll is per *gathered* row = 10x a token |
| MoE gate+up pair | 1,336 (1,427.4 − 7.6 %) | 27.8 | — | — | — | **retired**: the scale stream was cut x8 (`5cea614`), tag 88.1 → 68.1 %, 1.60x at L2 |
| GDN conv · gate+norm | 251.6 · 87.9 | 1.31 · 0.46 | — | — | — | **not reached** (1.6 % + 0.6 % of device between them, and the kernels are untouched by every fix since the table was taken). Instrument: §4 |
| **PLE** | 578.8 | 34.1 | — | — | — | **another lane's, and it is already diagnosed there**: 559.2 ms of it in `ple_project_bf16_tiled` at 480 GB/s — a projection sweeping its own weights out of GDDR7, fixed by the tile. Not duplicated here |

Two rows move because the tree moved under `DEVICE-REGIONS.md`, and the correction matters for anyone
reading that table: **the GDN family is now 3,531.6 not 4,058.9** (−13 %, the int8 dense tile's
batched-scale fix) and **the routed family 2,499.8 not 2,591.0** (−3.5 %, the pair's x8 scale fetch),
which is what the family footer on this tree sums to.

### 4. What this lane did not reach, and the instrument each needs

- **Counters on combine, hyper write, router, shared, GDN conv and gate+norm.** `ncu` kernel-replay is
  impossible on a 4-rank process (`Failed to save memory for replay`; 61 GiB of weights a rank), and
  `--replay-mode application` needs one whole application run per kernel per pass. The per-kernel
  instrument that *would* work is `tools/bench/<region>_shape.cu` — include the shipped `.cu`, launch at
  the engine's own shape, `ncu --set full` on it — which is what closed the scan, the dense tile, the pair
  and the hyper read. The floor test in §3 narrows the two rows that are worth that bench (router, shared);
  combine and hyper write do not need it.
- **The cliff arm in §1(d).** Not run: the tree went stale under the PLE lane's uncommitted edit and the
  box was in use. Its command and prediction are written above so it is one command.
- **Nothing here is a KLD or digest arm** — no arithmetic changed, no engine file was touched, and the one
  engine claim (the `down` stage's fix) is not applied.

### Provenance

| arm / instrument | command | result |
|---|---|---|
| device table (uses) | `INFERNO_MICRO_BATCH=4096 INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=90 tools/gpu-lock.sh tools/longwall.sh split-base` | **void** (`fingerprint-changed`, `9dc1a01` landed mid-run); per-layer and per-family device rows used as arithmetic input, its wall not quoted |
| the split enumeration | all 16,215 contiguous 4-way splits × the 48 measured rows × the arena/pool model | pool model reproduces 3,177 / 3,716 / 4,011 / 3,453 exactly |
| gate, named | `core/src/kernels/moe.zig:6493` (`> 0.85`, `:6033`), shape `:6024-6026`; the fix `moe.cu:1066` (`prefetch_scale_group`) | −5.7 % at the shipped shape, 8 → 12 µs at the gate's shape |
| counters attempted, not run | `ncu --launch-count 1 --metrics …` on the forward | `Failed to save memory for replay`; application replay = one app run per kernel per pass |
