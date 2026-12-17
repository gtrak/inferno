# routed_experts pair: the down-product store hint is refuted (<=1.007x); engine trace + real route tile histogram

Lane, 2026-12-17 (slot-17, 04:24–05:00). Brief: (A) test a streaming / non-temporal store hint
(`st.global.cs` / `__stcs` / `.wt`) on the down epilogue f32 product so the write does not pollute
L2, benched in the interleaved-sequence bench at rank 1's (71 rows, 600 pair blocks) and rank 0's
(175 rows, 1200 pair blocks) shapes, 2 paired repeats, SASS/PTX verified, output hash identical;
(B) the engine trace §5 of `routed-experts-pair-residual-2026-12-16.md` owed: per-launch
pair/down totals over a real 16,384-token longwall forward + the real route tile histogram.

**Result: the store hint does nothing — full-sequence pair 1.0001x at rank 1's shape and 1.0065x
at rank 0's (`cs`), `.wt` 1.0014x / 0.9981x, cold pair-alone 1.0006x / 0.9987x. The 1.03x bar is
not met, so no kernel change lands.** The engine trace is below: pair is 1,703.07 Σ4 ms = 60.3 %
of the routed_experts family (2,824.80 Σ4) and ~11.5 % of the wall; the real route's launches are
much wider than the uniform bench shape (rank 1: min 1 / p10 14 / median 26 / p90 46 / max 97
tiles).

## 1. Task A — the hint arm

Code under test: `grouped_gemm_inplace_body`'s epilogue in `core/src/kernels/moe.cu`, the two f32
product stores per row half (`out[0]`, `out[1]`), which the down stage runs with `c` =
`moe_expert_out` (the `[rows][2560]` f32 product `model_moe_combine` reads next). Two hint forms,
same store width (two 32-bit stores, as the baseline):

| build | PTX | SASS in `moe_grouped_gemm_inplace` |
|---|---|---|
| base | `st.global.f32` | 64 x `STG.E desc[UR10][...]` (0 with `.EF`) |
| `__stcs` | 64 x `st.global.cs.f32` | 64 x `STG.E.EF desc[UR10][...]`; a diff of the disassembly over the whole kernel shows only those 64 stores' modifiers changed |
| `__stwt` | `st.global.wt.f32` | 64 x `STG.E.STRONG.SYS desc[UR10][...]` |

`tools/bench/moe_pair_interleave_shape.cu` gained one FNV-1a line over the whole product plane
(one `gather -> pair -> down` pass then a device-to-host copy), so the result check is the same
build-vs-build and repeat-vs-repeat. Product bytes are **identical** in all three builds and both
repeats:

| shape | product words | FNV-1a (base = cs = wt, rep 1 = rep 2) |
|---|---:|---|
| rows 71 (rank 1, 600 pair blocks) | 2,048,000 (800 x 2560) | `8485e2b59d732325` |
| rows 175 (rank 0, 1200 pair blocks) | 4,505,600 (1760 x 2560) | `4208e42588a12325` |
| real route r1 (layer 14) | 7,659,520 (2992 x 2560) | `7b20d2e43893a325` |
| real route r0 (layer 0) | 7,864,320 (3072 x 2560) | `60c85ee441822325` |

Bench command: `pair_{base,cs,wt} 5 10 <rows> 2 12` (5 samples x 10 iters, terms 2, 12-window
slab rotation = the engine's cold sequence); two paired repeats, run sequentially in one lock
acquisition (`/tmp/slot17z/run_bench.sh`, load 1.12, 04:27:38–04:28:07).

**Rank 1's shape (rows = 71, 30 entries, pair grid 20 x 30 = 600 blocks; us/launch):**

| arm | full pair rep1 | full pair rep2 | mean | cold `pair` mean | full pass mean |
|---|---:|---:|---:|---:|---:|
| base | 161.34 | 161.34 | **161.34** | 143.42 | 239.48 |
| `__stcs` | 161.09 | 161.56 | **161.32** | 143.34 | 239.18 |
| `__stwt` | 161.05 | 161.18 | **161.12** | 143.34 | 239.43 |

Base / arm ratios (mean of 2): `cs` full pair **1.0001x**, cold pair 1.0006x, full pass 1.0013x;
`wt` full pair 1.0014x, cold pair 1.0006x, full pass 1.0002x.

**Rank 0's shape (rows = 175, 60 entries, pair grid 20 x 60 = 1200 blocks; us/launch):**

| arm | full pair rep1 | full pair rep2 | mean | cold `pair` mean | full pass mean |
|---|---:|---:|---:|---:|---:|
| base | 219.69 | 220.46 | **220.07** | 203.24 | 369.32 |
| `__stcs` | 218.43 | 218.89 | **218.66** | 203.50 | 366.79 |
| `__stwt` | 220.13 | 220.85 | **220.49** | 203.67 | 369.74 |

Base / arm ratios: `cs` full pair **1.0065x**, cold pair 0.9987x, full pass 1.0069x; `wt` full pair
0.9981x, cold pair 0.9979x, full pass 0.9989x. (Best ratio in the whole matrix: 1.0069x.)

**Verdict: negative, < 1.03x -> no kernel edit.** The down product's L2 occupancy is not a term
that a store cache-policy hint can remove: evict-first (`STG.E.EF`) and write-through
(`STG.E.STRONG.SYS`) leave the pair's interleaved duration where it was (max 0.7 %, rank 0's
`cs`, within noise across repeats). The interleaved-sequence term itself is still present and
unchanged (full pair 161.3 vs pair alone 143.4 at rank 1 = +12.5 %; `pair+down` +8.2 %); the
hint did not pay for it.

### 1b. Real-route bench (engine's own tile map, one layer x 8 slices)

`pair_base` / `pair_cs` on the recorded forward's route for rank 1 layer 14 (153 entries, 6013
tiles, 8..97, 163,840 pairs, max rows 2992) and rank 0 layer 0 (61 entries, 5126 tiles, 8..96,
163,840 pairs, max rows 3072); `run_bench_route.sh` 04:50:48–04:51:07, load 1.91, 5x5 samples.

| route | arm | pair_raw | pair | down | gather | pair+down | full pair | full pass | full interference | FNV |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| r1 (layer 14) | base | 167.82 | 170.16 | 83.92 | 12.89 | 183.55 | **188.53** | 291.52 | +10.79 % | `7b20d2e43893a325` |
| r1 (layer 14) | `cs` | 167.97 | 170.15 | 83.13 | 12.88 | 183.28 | **187.69** | 290.05 | +10.31 % | `7b20d2e43893a325` |
| r0 (layer 0) | base | 269.59 | 275.00 | 179.62 | 29.62 | 286.03 | **279.19** | 490.97 | +1.52 % | `60c85ee441822325` |
| r0 (layer 0) | `cs` | 268.86 | 274.61 | 173.06 | 29.59 | 285.32 | **278.51** | 487.83 | +1.42 % | `60c85ee441822325` |

`cs` moves the route bench by 0.2–0.5 % (down 83.92 -> 83.13, 179.62 -> 173.06) — same negative.
The route bench's `full` pair (188.5 us r1) is **slower** than the engine's actual per-launch
pair (169.4 us): the bench rotates every launch over 12 windows = 221 MB > L2, so every launch
is cold, while the engine's tier pool keeps most selections resident (recorded forward's tier
line: rank 1 hit 5.1 %, 1,387 of 26,962 selections, **302 slabs moved = 0.83 GB**, pool miss
7.7 %; similar 0.5–0.75 GB moved on ranks 0/2/3). The cold-uniform 71-row bench (161.3 us) is the
closer calibration, the always-cold rotating route bench is an upper bound.

## 2. Task B — the engine trace (real 16,384-token longwall forward)

Command (note §5's, with `INFERNO_LAYER_COST_SKIP=6` so the recorded forward is a 16,384-token
forward, not a 8,192-token prefix forward):

```bash
ids=$(tr -s ' \n' ',' < .agents/perf/ids-16384.txt | sed 's/,$//')
env CUDA_VISIBLE_DEVICES=0,1,2,3 INFERNO_CHUNK_TOKENS=16384 \
    INFERNO_MODEL_DIR=$HOME/models/qwen38-flash-next-nvfp4 INFERNO_SHARD_LOAD=1 \
    INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=6 \
    INFERNO_MOE_SCHEDULE=1 \
    timeout 600 target/release/perfbench --scenario forward --dense-mode layer-split \
    --context 262144 --past-tokens 49152 --samples 6 --warmup 1 --ids "$ids"
```

Shape: default split 14/12/10/12, chunk 16,384 = 8 slices of the 2,048-token walk, past 49,152,
context plan 262,144. `perfbench` runs 1 warm-up sample + 6 timed samples; a sample is 6
8,192-token prefix forwards (`prefix_chunk = chunk_max / 2`) + 1 16,384-token forward. The
recorded forward (`recorded_forward=7`, `tokens=16384 slices=8`) is the warm-up sample's timed
forward — a real longwall forward; its `launches=8059/12219/13118/12048` on ranks 0..3.

Six timed-sample wall (`trace16k.log`, exit 0): **3,694.998 ms median, p10 3,691.126, p90
3,704.325** = 4,434 t/s at 16,384 tokens.

### 2a. Per-kernel device time, recorded forward (`trace16k.log`; ranks 0/1/2/3)

| kernel | Σ4 ms | share of family | r0 ms (launches) | r1 ms (launches) | r2 ms (launches) | r3 ms (launches) | r1 us/launch |
|---|---:|---:|---:|---:|---:|---:|---:|
| `moe_grouped_gemm_inplace_pair` | **1,703.07** | **60.3 %** | 275.033 (1,137) | 463.673 (2,737) | 502.523 (3,202) | 461.837 (2,674) | **169.41** |
| `moe_grouped_gemm_inplace` (down) | 734.21 | 26.0 % | 162.644 (1,137) | 190.632 (2,737) | 187.346 (3,202) | 193.588 (2,674) | 69.65 |
| `model_moe_combine` | 221.01 | 7.8 % | 65.006 (112) | 55.259 (96) | 45.776 (80) | 54.969 (96) | 575.6 |
| `moe_gather_frag` | 135.18 | 4.8 % | 27.023 (1,137) | 36.337 (2,737) | 36.586 (3,202) | 35.229 (2,674) | 13.28 |
| `moe_quantize_gathered_f32` | 31.34 | 1.1 % | 9.806 (112) | 7.545 (96) | 6.398 (80) | 7.586 (96) | 78.6 |
| **routed_experts family** | **2,824.80** | 100 % | 539.51 | 753.45 | 778.63 | 753.21 | |

Per-rank per-launch pair: r0 241.89 us, r1 169.41 us, r2 156.94 us, r3 172.72 us. Every launch
count equals the recorded schedule's entry count exactly (below). Second run `trace16k22.log`
(the atomic-line instrument, §3) reproduces the launch counts **identically** and every
`device_ms` within 0.3 % (pair 274.970 / 463.644 / 501.063 / 462.032).

Context for the small share: the recorded forward's per-rank `layer cost` wall_ms are 2,929.46 /
3,281.33 / 3,608.03 / 3,964.89 (the warm-up timed forward); the pair is 9.4 / 14.1 / 13.9 /
11.6 % of each rank's wall. Against the six-sample median wall x4 (14,780 ms), pair is **11.5 %**
and routed_experts **19.1 %**; against the recorded forward's summed device_ms (9,505 ms), pair
is 17.9 % and routed_experts 29.7 %. The pair term is large in the routed family (60 %) but the
family is 19 % of the longwall wall — the rest is GDN 2,662, hyper 1,080, QSA 1,350, router 122,
shared 211, PLE 195, etc.

Engine-vs-bench: rank 1's engine pair per-launch is 169.41 us against the cold-interleaved
uniform bench 161.34 us = **1.050x** (matches the residual note's 1.053x); rank 0's 241.89 us
against the interseq bench 220.07 = 1.10x (rank 0's real mean launch is 1,329 pair blocks vs
the bench's 1,200-block shape). The store hint does not close it (§1).

## 3. Real route tile histogram (384 clean schedule lines)

`INFERNO_MOE_SCHEDULE=1` prints one line per layer-slice on the recorded forward: 48 layers x 8
slices = 384 lines (112 / 96 / 80 / 96 on ranks 0..3). **Instrument fix in this commit:**
`traceMoeSchedule` previously made eight `std.debug.print` calls per line; with four rank
threads printing concurrently, 14 of 384 lines were spliced mid-field and unreadable. It now
formats the whole line into a 16 KB stack buffer and issues one `std.debug.print` (one stdErr
lock), so the trace is atomic; no arithmetic or default touched. With that fix all 384 lines
parse cleanly and every line's `entries`, `tiles`, `pairs` and per-expert `counts` agree
(`sum(ceil(count/32)) == tiles`, `len(counts) == experts`, etc.).

| rank | layers | layer-slices | entries (= launches) | tiles | pairs | experts/layer-slice mean (range) | entries/layer-slice mean (range) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 14 | 112 | 1,137 | 75,548 | 2,293,760 | 97.3 (61..201) | 10.15 (7..21) |
| 1 | 12 | 96 | 2,737 | 78,756 | 1,966,080 | 280.9 (180..350) | 28.51 (18..35) |
| 2 | 10 | 80 | 3,202 | 71,104 | 1,638,400 | 395.8 (354..430) | 40.02 (36..43) |
| 3 | 12 | 96 | 2,674 | 78,646 | 1,966,080 | 273.6 (111..358) | 27.85 (12..36) |

**Per-launch tiles** (one schedule entry = one pair launch with grid `(640/32, tiles)` = 20
blocks x tiles; the down grid is `(2560/32, tiles)` = 80 blocks x tiles):

| rank | min | p10 | median | mean | p90 | max | pair blocks: median / mean / p90 / max | down blocks: median / mean |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 0 | 1 | 31 | **68** | 66.45 | 100 | 138 | 1,360 / 1,329 / 2,000 / 2,760 | 5,440 / 5,316 |
| 1 | 1 | 14 | **26** | 28.77 | 46 | 97 | 520 / 576 / 920 / 1,940 | 2,080 / 2,302 |
| 2 | 1 | 13 | **20** | 22.21 | 33 | 68 | 400 / 444 / 660 / 1,360 | 1,600 / 1,777 |
| 3 | 1 | 13 | **25** | 29.41 | 52 | 171 | 500 / 588 / 1,040 / 3,420 | 2,000 / 2,353 |

Reading:

- The real route is **not** the uniform 30-tile (600-block) shape: rank 1's median launch is 26
  tiles (520 blocks), p10 14 (280), p90 46 (920), and the full range is 1..97 (20..1,940
  blocks). Rank 2 is narrower and smaller (median 20 tiles / 400 blocks); rank 0 is much larger
  (median 68 / 1,360 blocks, mean 1,329 — bigger than the 1,200-block uniform shape).
- The narrow tail is the last batch of a layer-slice (`ceil(experts/10)` batches; the last row
  has 1..9 experts) plus layers with few experts early on; entries with 1 tile occur 2/4/5/9
  times on ranks 0/1/2/3. Those pay the cold fixed term (~120–135 us) for one tile.
- Entry counts per rank match the recorded forward's kernel launch counts exactly:
  1,137 / 2,737 / 3,202 / 2,674 — the histogram is the route the pair and down kernels
  actually ran, not a sample.

## 4. Provenance

| arm | command | result |
|---|---|---|
| build base/cs/wt | `nvcc -gencode arch=compute_120a,code=sm_120a -O3 -std=c++17 -o /tmp/slot17z/pair_{base,cs,wt} tools/bench/moe_pair_interleave_shape.cu` (`moe.cu` epilogue base / `__stcs` / `__stwt`) | SASS: `STG.E` / `STG.E.EF` / `STG.E.STRONG.SYS`; PTX 64 x `st.global.cs.f32` |
| hint bench | `/tmp/slot17z/run_bench.sh` under `tools/gpu-lock.sh` (04:27:38–04:28:07, load 1.12) | §1 tables; FNV identical across builds and repeats |
| route bench | `/tmp/slot17z/run_bench_route.sh` (04:50:48–04:51:07, load 1.91) | §1b; FNV identical base vs cs |
| trace, clean wall | `/tmp/slot17z/run_trace16k.sh` under lock (04:35:55–04:39:18) -> `/tmp/slot17z/trace16k.log` | exit 0; 6-sample median 3,694.998 ms; recorded forward #7 kernel table |
| trace, atomic lines | `/tmp/slot17z/run_trace16k2.sh` under lock (04:43:02–04:46:25) -> `/tmp/slot17z/trace16k22.log` | 384/384 clean schedule lines; same launch counts; device_ms within 0.3 %; perfbench voided its 6-sample wall on `load_average.one changed: 4.620 -> 3.600` (another lane on the box), not used for a wall |
| lane gate | `tools/lane-gate.sh` under `tools/gpu-lock.sh` (2026-12-17 ~04:56) | passed (fast) |
| digest | not run: no kernel change landed (only the env-gated trace print and the bench hash changed; no arithmetic or default touched) | — |
