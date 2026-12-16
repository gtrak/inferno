# routed_experts (3,155.3 ms Σ4, 1.21× vs basalt's 651/stage): the per-kernel accounting

Lane, 2026-12-16 (slot-17), 50-minute box. **No kernel edit landed** - this is the accounting branch
of the brief, with the pair's remaining term priced and the bench's shape corrected.

Instrument: the parent's 14:14 layer-cost run (`/tmp/parent-night/layercost2.log`,
`INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1`, wall 3,990.22 ms, split 13/13/10/12). Its per-kernel
`device_ms` and `launches` are for **8,192 tokens / 4 slices**; both are doubled here to the
16,384-token / 8-slice wall shape, which reproduces the parent's family total exactly (3,155.3 Σ4).

## 1. The family, per sub-kernel

| sub-kernel | Σ4 (ms) | share | /stage | r0 | r1 | r2 | r3 | launches r1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `moe_grouped_gemm_inplace_pair` (gate+up) | **1,971.8** | **62.5 %** | 492.9 | 309.6 | **634.2** | 540.2 | 487.8 | 2,988 |
| `moe_grouped_gemm_inplace` (down) | 705.4 | 22.4 % | 176.4 | 144.9 | 201.7 | 177.9 | 180.9 | 2,988 |
| `model_moe_combine` | 221.3 | 7.0 % | 55.3 | 60.7 | 59.7 | 45.8 | 55.1 | 104 |
| `moe_gather_frag` | 174.1 | 5.5 % | 43.5 | 30.6 | 65.6 | 38.9 | 38.9 | 2,988 |
| `moe_quantize_gathered_f32` | 82.7 | 2.6 % | 20.7 | 8.3 | **60.3** | 6.4 | 7.6 | 104 |
| **total** | **3,155.3** | | **788.8** | 553.9 | 1,021.5 | 809.2 | 770.3 | |

To reach basalt's 651/stage the family must lose **551 Σ4** (17.5 %); the pair alone is 62.5 % of it,
so a **1.28× pair cut clears the whole gap** - nothing else in the family can.

## 2. The engine's launch shape (this is the correction the bench needed)

`provider.capacity = 10` experts a batch (`pool_slots` 3,844 ≥ `top_k`), so launches a layer-slice =
`ceil(distinct experts / 10)`. From the run's launch counts (2,988 / 13 layers / 8 slices =
**28.7 launches a layer-slice** on rank 1) the route widths per layer-slice are **117 (r0) / 287 (r1)
/ 383 (r2) / 253 (r3)** experts - the known depth gradient (62-176 early, 317-469 late), and it says
the routed MoE is **computed by the owning rank over the whole route** (a layer-split, not EP-4: rank 2
batches 383 > its 128-expert shard).

That fixes the per-launch shape the bench must price (rows an expert = 20,480 pairs / distinct):

| rank | rows/expert | entries/expert (`ceil(rows/32)`) | blocks a launch (10 n-blocks) | engine ms a launch | bench, DRAM-cold |
|---|---:|---:|---:|---:|---:|
| 0 | 175 | 6 | 600 | 0.253 | 0.222 |
| 1 | 71 | 3 | 300 | 0.212 | 0.158 |
| 2 | 53 | 2 | 200 | 0.088 | 0.106 |
| 3 | 81 | 3 | 300 | 0.100 | 0.158 |

Bench = `tools/bench/moe_pair_shape.cu` hot at that block count, × 1.38 = the cold/hot ratio measured
with the new `tools/bench/moe_pair_engine_shape.cu` (80 blocks: hot 0.0477 ms, cold 0.0659 ms; the
cold arm rotates 4-expert batches over 128 slabs, which is the engine's 444 cold fetches a layer).

**So the copy-form work of `4ac754e`/`c5f8270` is done and the pair is now within 0.6-1.35× of its own
DRAM-cold bench at the engine's shape.** The pair is not bound by the L2 sector stream any more, nor by
the tensor pipe: per launch at rank 1 it moves ~52 MB in 0.212 ms = 245 GB/s.

## 3. What the pair's remaining time actually is

1. **The weight stream is re-read `ceil(rows/32)` times an expert.** Every 32-row tile-map entry
   streams that expert's whole gate+up weights: rank 1 streams 10 experts x 3 entries x 1.64 MB =
   **49.2 MB a launch for 16.4 MB of unique bytes (3.00x)**; rank 0 (175 rows, 6 entries) is **6.00x**.
   The A fragment adds ~1.35x from the same padding (96 padded rows for 71 live).
2. **And the launch is 300 blocks on a 216-slot part** (6 blocks a SM x 36 SMs) = 1.39 waves -> 2 waves,
   i.e. 69 % of the machine, with 4 warps a SM available to hide a warm-to-cold LDG latency chain.

The one change that removes term 1: **a 64-row block tile (4 warps sharing one weight stage)**. Entries
an expert become `ceil(rows/64)`: rank 1 3 -> 2, rank 2 2 -> 1, rank 0 6 -> 3, halving the staged
weight stream; the A stream is unchanged (the padding is the same rows), and occupancy is unchanged at
12 warps a SM (3 blocks x 4 warps vs 6 blocks x 2). Registers 167 x 128 = 21,376 -> 3 blocks; shared
stays 12,288 B. **Priced: 1.3-1.5x on the pair = -500 to -650 Σ4 = -125 to -160 ms/stage**, which is
the whole gap to 651 by itself. Not built here: it needs `moe.tile_rows` 32 -> 64 in the Zig schedule
planner (`planGroupedSchedule`, `batchRowsUpper`, `moe_tile_tokens` bounds and the arena sizing), plus
`b_inplace_lane_offsets` and the scale copy re-cut for 128 threads - a lane of its own, and a schedule
change the parent should approve before it is attempted.

## 4. The rest of the family

- **down** (705.4 Σ4, 176.4/stage): grid 800-1,200 blocks (40 n-blocks x 20-30 entries) - well
  filled, register copy landed (1.240x), per-launch 0.0338 ms against the bench's 0.0327 ms at 200
  blocks. **At 1.0x of its own bench; excluded.** Its one remaining term is the *scale* copy:
  `prefetch_b_inplace_scale` fetches 4 B a lane a k tile against a **40 B** column stride
  (`k_cols` 640 / 16), so 64 columns of 4 B cost 64 sectors = 2,048 B to deliver 256 B (**8x**), which
  is ~20 kB of the block's ~50 kB of L2 sectors while the k loop is only 10 tiles. The pair's
  `scale_group` fix does not transfer directly: at a 40 B row stride only even columns are 16 B
  aligned, so the group fetch would run the 8 B form and may not merge its two sector requests.
  Priced, not built.
- **combine** (221.3 Σ4, 7.0 %): one launch a layer-slice, 0.57 ms for 2,048 x 10 rows x 2,560 f32
  reductions. Smallest lever per ms of effort, and 7 % of the family is 4.4 % of the gap.
- **gather_frag** (174.1 Σ4): 0.022 ms a launch, a pure fragment copy at ~300 GB/s. **At 1.0x.**
- **`moe_quantize_gathered_f32`: an anomaly on the max rank.** Identical work and identical launch
  count on rank 0 and rank 1 (104 launches each) yet **60.3 ms on rank 1 against 8.3 ms on rank 0**
  (0.58 vs 0.08 ms a launch). Rank 1 is the max rank, so this is **52 ms of rank 1's compute**
  (~1.3 % of the wall) that the other ranks do not pay for the same work. Not investigated - it is
  not a kernel-efficiency term (the kernel is 2.6 % of the family) and the likely cause is the
  slice's token-fragment path or a stream/ordering interaction on that rank. **Cheapest next probe in
  the family.**

## Provenance

| arm | command | result |
|---|---|---|
| per-kernel accounting | `/tmp/parent-night/layercost2.log` (parent, 14:14) | table above; family sum 3,155.3 Σ4 exactly |
| bench at the engine's 300-block shape, hot | `pair_scan 7 50 40 2` | 0.1145 ms a launch, 0.382 us a block |
| same, shape scan | `pair_scan` entries 4..30 | 40 blk 0.0393 / 80 0.0476 / 160 0.0672 / 200 0.0766 / 300 0.1145 ms |
| engine shape, hot vs DRAM-cold | `/tmp/sl17/pair_engine 7 50 44 2` (4 experts, 8 entries, 80 blocks, 32 slabs rotating) | hot 0.0477, **cold 0.0659** ms a launch (1.38x) |
| 160-row shape | `pair_base 7 50 160 2` | 0.1610 ms a launch, 0.322 us a block |
| A-fragment register prefetch | not built cleanly (the patch landed in the single-projection body; abandoned on the clock) | - (the earlier lane measured 1.020x at 4 blocks) |
