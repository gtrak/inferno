# routed_experts at the warm wall: **2,919 Σ4 = 1.12× basalt's 651/stage** (not 3,155 / 1.21×), and the pair's cold term is DRAM bytes

Lane, 2026-12-16 (slot-17), 55-minute box. Brief: find the next swing in `routed_experts` —
(a) why the pair runs 0.212 vs its cold bench 0.158 at rank 1's shape, (b) the
combine/gather/quantize crumbs, (c) the down stage. **No kernel edit landed.** Two results that
change the accounting, and one bench arm refuted.

## 1. The 3,155.3 Σ4 family table was taken on the **cold first forward**

`/tmp/parent-night/layercost2.log`'s `layer cost kernel` block and the routed family total are
printed for `recorded_forward=1` — the first forward, whose tier is cold (`tier rank=1: pcie=5397
slabs moved, 14.92 GB this forward`, `layer_ms=8129.58` at 4 slices; warm `layer_ms=2734.69` at
8 slices). The `routed_experts` family is the one that depends on the route, and the cold
forward both routes wider (287 vs 270 experts a layer-slice on rank 1) and runs every memory
kernel against 14.92 GB of concurrent slab assembly/copies.

**Re-measured warm** (`INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1
INFERNO_LAYER_COST_SKIP=1`, recorded forward 2: 8,192 tokens / 4 slices, ×2 for the 16,384 /
8-slice shape; same tree `c37261d`; wall of the run **3,858.088 ms**, p10 3,856.049 / p90
3,862.123, load 2.40; log `/tmp/slot17w/warmlayercost.log`):

| sub-kernel | cold-forward Σ4 (ledger) | **warm Σ4** | warm /stage | per launch r0 / r1 / r2 / r3 (ms) |
|---|---:|---:|---:|---|
| `moe_grouped_gemm_inplace_pair` | 1,971.8 | **1,846.8** | 461.7 | 0.2740 / **0.1912** / 0.1732 / 0.1929 |
| `moe_grouped_gemm_inplace` (down) | 705.4 | **682.2** | 170.6 | 0.1351 / 0.0698 / 0.0557 / 0.0693 |
| `model_moe_combine` | 221.3 | **221.3** | 55.3 | 0.5838 / 0.5748 / 0.5718 / 0.5733 |
| `moe_gather_frag` | 174.1 | **138.6** | 34.6 | 0.0248 / 0.0148 / 0.0116 / 0.0140 |
| `moe_quantize_gathered_f32` | 82.7 | **30.4** | 7.6 | 0.0792 / 0.0787 / 0.0795 / 0.0793 |
| **routed_experts** | **3,155.3** | **2,919.2** | **729.8** | |
| ratio vs basalt 651/stage | 1.21× | **1.12×** | gap 78.8/stage = 315 Σ4 | |

The family must lose **315 Σ4 (10.8 %)** to reach basalt's 651/stage; the pair alone needs
**1.21×** (not 1.28×). Two ledger numbers were cold-forward artifacts:

- `moe_quantize_gathered_f32` rank 1's 0.580 ms a launch (60.3 Σ4) is **0.0787 ms** warm
  (identical to ranks 0/2/3) — 52 ms of the old rank-1 total was the cold forward's slab copies
  beside the kernel, not a kernel property.
- the pair's per-launch warm time is **0.1912 ms** (cold table: 0.2122) on rank 1, i.e.
  **1.23× the DRAM-cold bench**, not 1.37×.

The same warm run's other families, ×2 (for the parent's table): gdn 2,699.5 (was 2,941.8),
hyper_read 1,250.9 + hyper_write 415.8 = 1,666.7 (was 1,786.0), qsa 1,464.2 (was 1,370.8),
router 121.3, shared 212.0 (was 258.6), ple 193.9, indexer 409.7, inputs 2.5, other 40.6;
**device total 9,729.5** (was ~10,229) against rank compute Σ4 10,093 in the same run.

## 2. The pair's engine-vs-bench gap: 1.23× on ranks 1–3, 1.10× on rank 0, and it tracks the fetches

Warm per-launch against `tools/bench/moe_pair_engine_shape.cu` at each rank's own rows/expert
(DRAM-cold arm, `12` rotating batches of 10 slabs):

| rank | rows/expert | blocks | warm engine | cold bench | ratio | warm forward cold fetches |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 218 | ~730 | 0.2740 | ~0.249 (extrap.) | **1.10×** | 0 slabs / 0.0 GB |
| 1 (max) | 76 | ~300 | 0.1912 | 0.1551 | **1.23×** | 508 slabs / 1.40 GB |
| 2 | 52 | ~200 | 0.1732 | 0.1385 | **1.25×** | 144 slabs / 0.40 GB |
| 3 | 76 | ~300 | 0.1929 | 0.1553 | **1.24×** | 294 slabs / 0.81 GB |

Rank 0, the one rank with **zero** cold slab fetches in the warm forward, is the one rank
within 1.10× of its bench. The ranks carrying concurrent H2D slab copies (copy engine writing
1.4–0.8 GB into the same VRAM over ~70–290 ms spans, plus the host assembly) read 1.23–1.25×.
The residual +36 µs a launch at rank 1 is therefore a **fetch/L2-interference term**, not a
kernel-schedule term — a testable next probe is the pair bench with a concurrent copy stream
(or an engine arm with the fetch ring paused on a resident route), not another tile edit.

## 3. Refuted: the "cold arm is latency-bound, a deeper weight pipeline hides it" prediction

The 64-row note ended "under cold, the run is **latency-bound**, not byte-bound ... a third
pipeline stage is the term that hides it." Both halves are wrong for the shipped 32-row tile:

**The cold bench is DRAM-byte-bound on the unique bytes.** At rank 1's shape (300 blocks):
hot 0.1145 ms, cold 0.1551 ms. The cold–hot delta is 0.0406 ms for 18.4 MB of unique cold
weights → **453 GB/s marginal, i.e. peak DRAM**; the 114.5 µs hot part is L2 + compute. The
"125 GB/s of a ~400 GB/s part" figure divided the unique bytes by the whole launch time.

**ncu on the cold arm** (300 blocks, terms 2, `/tmp/slot17w/ncu_base.txt`): duration 171 µs at
ncu's clocks, `lts__throughput` **43.3 %**, `dram__throughput` **23.4 %**,
`sm__throughput` 20.6 %, `sm__pipe_tensor_cycles_active` **19.2 %**,
`long_scoreboard` **11.35 %** (was 44 % before `c5f8270`'s register copy),
`warps_active` 21.3 %, 167 regs, `lts__t_sectors` 3.33 M = 106.7 MB a launch. **No unit is
near saturation** — the kernel is a ~10-warp mix, so neither a deeper pipeline nor the 64-row
tile has a saturated unit to relieve.

**A 2-iteration weight lookahead buys 1 %.** Built as a bench arm (`.agents/patches/
moe-pair-deep-pipeline.patch`: two register chunk buffers ping-ponging on `prefetch & 1`, load
of tile k+3 issued at iteration k and stored at k+2, same 2-stage shared ring; **168 regs /
12,288 B / 6 blocks a SM**, one reg over shipped, 0 spills, 0 stack), every shape's
`down_frag`/`down_scale` FNV unchanged:

| rows (blocks) | shipped hot | v1 hot | shipped cold | v1 cold | cold ratio |
|---|---:|---:|---:|---:|---:|
| 71 (300, rank 1) | 0.1145 | 0.1109 | 0.1551 | 0.1537 | **1.009×** |
| 53 (200, rank 2) | 0.0768 | 0.0739 | 0.1385 | 0.1384 | 1.001× |
| 81 (300, rank 3) | 0.1145 | 0.1108 | 0.1553 | 0.1539 | 1.009× |
| 175 (600, rank 0) | 0.1939 | 0.1882 | 0.2206 | 0.2162 | 1.020× |

FNVs: `f7c2de0a19ffa5e5` (71), `f4277bbd5f5d4105` (53), `198a8865265e9485` (81),
`fca7cf6ac7d92885` (175), identical on both arms. ncu on v1: 168 regs, `long_scoreboard`
11.35 → 9.42 %, duration 171 → 166 µs. **Not landed** (rule 44).

## 4. The crumbs, priced (warm table)

- **combine** 221.3 Σ4 (exactly unchanged cold vs warm — it is route-independent): 0.574 ms a
  launch reads `moe_expert_out` 10×2048×2560×4 = 209.7 MB + `x` 21 + `shared_out` 21 + writes
  `out` 21 = **273 MB in 0.574 ms = 476 GB/s**, at the card's measured ceiling. A 2× cut needs
  the 2×210 MB f32 product handoff deleted (fuse the weighted sum into the down epilogue — an
  arithmetic/layout change). **At the roofline; excluded.**
- **gather_frag** 138.6 Σ4, 0.0148 ms a launch rank 1: 40 × (rows/16) blocks moving ~2.3 MB
  R+W ≈ 310 GB/s. A 2× cut is −21 ms on rank 1 — below the ~50 ms bar.
- **quantize** 30.4 Σ4, 0.079 ms a launch: the warm number equals the old non-rank-1 figure;
  nothing left (it is the token-major plane's one pass).
- **down** 682.2 Σ4, 0.0698 ms at rank 1 (30 entries, 1,200 blocks) against the *hot* bench's
  0.0481 (register-copy form); adding its cold unique-DRAM term (10 experts × 0.82 MB = 8.2 MB
  at 453 GB/s = 18 µs) gives ~0.066 → **1.05× of a cold-down bench**, calibrated. Its only
  distinct remaining term is the scale copy (4 B a lane against a 40 B column stride = 8×
  sectors) — worth ~6 % of its L2 sectors, not a swing.

## 5. What remains for a routed_experts swing (priced, not built)

The pair is 1,847 Σ4 = 63 % of the family and needs 1.21× to clear the whole 315 Σ4 gap; the
down is 682 Σ4 and is at 1.05× its bench; combine is at the DRAM roofline; gather/quantize are
~6 % of the family together. So **the pair is still the only candidate**, and its two terms are:

1. **The fetch/L2 interference (the 1.23× engine-vs-bench residual, ~+36 µs a launch at rank
   1).** If the concurrent H2D slab copies evict the 3-way L2 re-read of an expert's weights,
   the fix is scheduling (fetch ahead further so copies do not overlap the pair, or prefetch
   the next batch before the current pair) rather than the kernel: at 1.23× → 1.0× the pair
   loses ~345 Σ4 = **more than the whole family gap**. Probe first: ncu the engine's pair or
   add a copy stream to the engine-shape bench.
2. **Within the kernel, the remaining term is the 32-row tile's 3× L2 weight re-read** (30
   entries × 1.64 MB = 49.2 MB requested for 16.4 MB unique) — but the 64-row tile measured
   1.055× at rank 1 cold (L2 re-reads are the 114.5 µs hot part, and no unit is saturated at
   19 % tensor / 43 % L2 / 21 % warps). The untested lever there is **grid size: `tile_n` 32**
   (grid.x 10 → 20, accumulators halved again → ~8 blocks/SM, 2× the A stream) or **smaller
   per-batch weight footprint** (5 experts = 8.2 MB unique, fits L2 beside the layer's traffic,
   at 2× launches). Neither is attempted here.

## Provenance

| arm | command | result |
|---|---|---|
| warm layer table | `INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=1 perfbench --scenario forward --dense-mode layer-split --context 262144 --past-tokens 49152 --samples 6 --warmup 2 --ids ids-16384` | wall 3,858.088 ms (p10 3,856.049 / p90 3,862.123), load 2.40; routed 2,919.2 Σ4; tables above; log `/tmp/slot17w/warmlayercost.log` |
| shipped bench, engine shapes | `/tmp/slot17w/base 7 50 {53,71,81,175} 2 12` | hot 0.0768 / 0.1145 / 0.1145 / 0.1939, cold 0.1385 / 0.1551 / 0.1553 / 0.2206 |
| deep-pipeline bench arm | `/tmp/slot17w/v1 7 50 {53,71,81,175} 2 12` | hot 0.0739 / 0.1109 / 0.1108 / 0.1882, cold 0.1384 / 0.1537 / 0.1539 / 0.2162; FNV identical |
| registers / shared | `nvcc -arch=sm_120a -Xptxas -v -cubin moe_v1.cu` | pair 168 regs / 12,288 B (shipped 167 / 12,288); 0 spills, 0 stack |
| ncu cold arm | `ncu --metrics … --launch-skip 20 --launch-count 1 base 1 10 71 2 12` | 171 µs, L2 43.3 %, DRAM 23.4 %, SM 20.6 %, tensor 19.2 %, long_scoreboard 11.35 %, warps 21.3 %, sectors 3.33 M |
| cold-forward tier | `/tmp/parent-night/layercost2.log:150` | `recorded_forward=1`, rank 1 pcie 5397 slabs = 14.92 GB |
| patch | `.agents/patches/moe-pair-deep-pipeline.patch` | 72 lines, kernel only, not landed |
