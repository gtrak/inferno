# hyper read (2026-12-17): two-term block ldmatrix + L2-prefetched epilogue — bench 2.541 -> 2.187 ms = 1.162x, byte-identical

2026-12-17 05:00, worktree `slot-18` at `c74b7a2` + code commit `0920680`. Shipped defaults:
`ew_hyper_mma_single_fused_bf16` (one-term, layers 6-47) and `ew_hyper_mma_bf16` (two-term,
layers 0-5), split 14/12/10/12 (rank 0 = layers 0..13 = max rank, compute 2,743.7 ms of wall
3,690.037 ms). Benches `tools/bench/hyper_single_phases.cu` and
`tools/bench/hyper_two_term_phases.cu` at the walk-2,048 shape (2,048 tokens: 64 blocks for the
M=32 one-term block, 128 blocks for the M=16 two-term block), 2 blk/SM, 12 warm-up + 6 x 50
launches, 2 locked sessions each.

## 1. Re-profile of the shipped tree (`c74b7a2`)

`ncu --section SpeedOfLight,MemoryWorkloadAnalysis,WarpStateStats,InstructionStats,Occupancy,
LaunchStats,SourceCounters` on the shipped entries (`-lineinfo` build), samples mapped to source
lines with `nvdisasm -g`.

### 1.1 Counters

| metric | one-term fused `ew_hyper_mma_single_fused_bf16` | two-term `ew_hyper_mma_bf16` |
|---|---:|---:|
| bench ms (in-tree, pre-change) | **1.264** | **2.541** |
| ncu duration / SM clock | 1.372 ms / 2.64 GHz | 2.748 ms / 2.64 GHz |
| grid x block, blk/SM | 64 x 256, 2 | 128 x 256, 2 |
| registers / spills / stack | 128 / 36 B st, 20 B ld / 24 B | 126 / 0 / 0 |
| dynamic shared (request) | 49,664 B used (49,700) | 49,408 B used (49,444) |
| achieved occupancy | 29.26 % (14.04 warps/SM) | 29.42 % (14.12 warps/SM) |
| executed warp-instructions | 89,512,448 | 125,198,336 |
| shared wavefronts vs ideal | 20,148,224 / 20,148,224 (0 excessive) | 40,353,792 / 40,353,792 (0 excessive) |
| local spill requests | 1.64 MB (1,638,400) | 0 |
| DRAM throughput | 143.2 GB/s = 29.27 % | 99.2 GB/s = 20.28 % |
| L2 throughput / hit rate | 43.04 % / 85.86 % | 32.18 % / 86.82 % |
| SM (compute) throughput | 41.57 % | 40.87 % |

### 1.2 Stall reasons (warp-stall samples, `smsp__pcsamp_warps_issue_stalled_*`)

One-term fused, 121,257 samples:

| reason | samples | share |
|---|---:|---:|
| long_scoreboard | 31,298 | 25.8 % |
| math_pipe_throttle | 19,582 | 16.1 % |
| wait | 17,193 | 14.2 % |
| mio_throttle | 15,485 | 12.8 % |
| barrier | 10,818 | 8.9 % |
| short_scoreboard | 8,491 | 7.0 % |
| selected | 6,346 | 5.2 % |
| lg_throttle | 3,861 | 3.2 % |
| branch_resolving | 3,002 | 2.5 % |
| no_instruction | 2,372 | 2.0 % |
| not_selected | 2,048 | 1.7 % |
| dispatch_stall | 756 | 0.6 % |

Two-term, 233,355 samples:

| reason | samples | share |
|---|---:|---:|
| **mio_throttle** | **76,116** | **32.6 %** |
| math_pipe_throttle | 45,356 | 19.4 % |
| long_scoreboard | 26,317 | 11.3 % |
| wait | 24,735 | 10.6 % |
| barrier | 22,198 | 9.5 % |
| lg_throttle | 9,473 | 4.1 % |
| selected | 9,307 | 4.0 % |
| short_scoreboard | 8,871 | 3.8 % |
| not_selected | 5,224 | 2.2 % |
| branch_resolving | 3,394 | 1.5 % |

### 1.3 Source-line term table (share of samples x bench ms)

One-term fused (1.264 ms):

| term | line | samples | share | ~ms | top reason | insts |
|---|---|---:|---:|---:|---|---:|
| `hm_mma` HMMA | 1718 | 27,744 | 22.9 % | 0.289 | math 19,180, wait 4,228 | 7.29 M |
| `hm_fetch_down` LDG + spill `STL [R1+0x4]` | 1668 | 12,821 | 10.6 % | 0.134 | long_sb 8,887 | 7.84 M |
| block-prologue spill `STL [R1+0x10]` | 3423 | 10,799 | 8.9 % | 0.113 | long_sb 7,735 | 3.30 M |
| `ldmatrix` `LDSM.16.M88.4` | 2702 | 10,299 | 8.5 % | 0.107 | mio 9,354 | 3.11 M |
| `hs_activation_fetch` gain + spill `STL [R1+0x8]` | 2465 | 9,440 | 7.8 % | 0.119 | long_sb 8,296 | 2.15 M |
| `ew_sigmoid` `expf` body | 102 | 7,336 | 6.0 % | 0.092 | wait 3,164, short 1,845 | 13.93 M |
| `ew_sigmoid` three asserts | 101/103/104 | 6,615 | 5.5 % | 0.083 | wait/branch | 9.63 M |
| `hs_up` k-loop barrier | 2864 | 5,714 | 4.7 % | 0.072 | barrier 5,634 | 0.41 M |
| `hs_activation_store_fused` `unnorm` FMUL | 3199 | 3,296 | 2.7 % | 0.041 | long_sb 3,242 | 0.66 M |
| `hs_activation_fetch` value loads | 2472/2474 | 2,901 | 2.4 % | 0.036 | long_sb 931 | 3.95 M |
| `hm_fetch_down` next slab (LDG) | 1687 | 2,788 | 2.3 % | 0.035 | mio/lg/wait | 4.79 M |
| barriers `if (next < ...)` | 3268/2866 | 3,838 | 3.2 % | 0.048 | barrier 3,498 | 1.31 M |
| `hm_store_slab` STS | 1702 | 1,934 | 1.6 % | 0.024 | mio 1,273 | 1.64 M |
| `hs_activation_store_fused` bf16 store + barrier | 3200 | 1,937 | 1.6 % | 0.024 | barrier 1,631 | 1.31 M |
| `hs_up` epilogue `raw * scale * gain` | 2971/2980 | 1,438 | 1.2 % | 0.018 | long_sb 1,000 | 1.80 M |
| rest | | ~8,000 | ~6.6 % | ~0.083 | | |

**The single largest named term in the one-term block is its local-memory spills**: the three
`STL` instruction sites alone are 24,858 of 121,257 samples = **20.5 %**, all `long_scoreboard`
(the store consumes a register produced by a global load). Removing the generic fallback branch
did not remove the spills (still 24 B stack / 40 B stores / 24 B loads), yet is worth 1.046x
(§2.1) — so the spill term is still open for the next one-term swing.

Two-term (2.541 ms):

| term | line | samples | share | ~ms | top reason | insts |
|---|---|---:|---:|---:|---|---:|
| **`hm_pair` LDS.32 fragments** | 1732 | 69,290 | 29.7 % | 0.813 | **mio 57,221** | **25.33 M** |
| `hm_mma` HMMA | 1718 | 53,762 | 23.0 % | 0.631 | math 44,727, wait 6,464 | 14.58 M |
| epilogue bf16 conversions (`cuda_bf16.hpp:657`) | — | 12,861 | 5.5 % | 0.151 | long_sb 11,709 | 2.64 M |
| scale pass `sum_squares +=` | 2328 | 9,970 | 4.3 % | 0.117 | long_sb 9,819 | 0.66 M |
| staging `if (inject)` barrier | 1845 | 8,900 | 3.8 % | 0.105 | barrier 8,854 | 0.35 M |
| `hm_fetch_down` LDG | 1668 | 8,822 | 3.8 % | 0.104 | lg 3,769, mio 2,937 | 9.17 M |
| `hm_up` `if (next < lowrank)` barrier | 2113 | 8,507 | 3.6 % | 0.100 | barrier 8,333 | 1.64 M |
| `ew_sigmoid` `expf` body | 102 | 7,633 | 3.3 % | 0.090 | wait 3,335, short 2,074 | 13.93 M |
| `ew_sigmoid` three asserts | 101/103/104 | 7,635 | 3.3 % | 0.080 | wait/branch | 9.63 M |
| staging inject-weight load | 1850 | 7,261 | 3.1 % | 0.086 | mio 3,590, lg 2,208 | 2.29 M |
| `hm_store_slab` STS | 1702 | 6,405 | 2.7 % | 0.075 | mio 4,424 | 3.28 M |
| `hm_fetch_up` LDG | 1687 | 5,971 | 2.6 % | 0.070 | mio 2,887 | 10.65 M |
| staging `scaled` expression | 1857 | 4,599 | 2.0 % | 0.054 | short_sb 3,025 | 3.60 M |
| epilogue `raw * scale * gain` | 2199 | 3,649 | 1.6 % | 0.043 | long_sb 3,375 | 0.66 M |
| `hm_activation_fetch` | 1806 | 2,997 | 1.3 % | 0.035 | lg 1,089, mio 837 | 2.63 M |
| scale pass value load | 2327 | 2,587 | 1.1 % | 0.030 | lg 1,403 | 0.94 M |
| rest | | ~27,000 | ~11.5 % | ~0.293 | | |

The two-term block's dominant term is the `hm_pair`/`hm_a_words` fragment loads: **29.7 % of
stall samples, 20.2 % of the kernel's 125.2 M warp instructions, 57,221 of its 76,116 MIO-throttle
samples (24.5 % of all samples)** — four `LDS.32` per fragment, on an M=16 block the shared budget
caps at 2 residents (rule 37). That is the term the swing cuts (§2.2).

## 2. The swing, priced before implementation

At split 14/12/10/12, rank 0 owns layers 0..13 = **6 two-term layers (0-5) + 8 one-term layers
(6-13)**, 16 launches a layer a chunk (2 blocks x 8 walks at walk 2,048): **96 two-term + 128
one-term launches**. Pre-change hyper read on rank 0 = 96 x 2.541 + 128 x 1.264 = **243.9 + 161.8
= 405.7 ms** of its 2,743.7 ms compute; rank 0 is the max rank, so a cut there pays **1:1** on the
3,690.037 ms wall. The bar was 1.05x on the family = 19.3 ms = the task's ~20-25 ms.

### 2.1 One-term fused entry: generic fallback removed (byte-identical)

`ew_hyper_mma_single_fused_bf16` / `_pf_bf16` carried `if (hidden == prod ...) hs_block_fused<...>
else hs_block<-1,-1,-1,1>`; the `else` is exactly the layout block the launcher can bind. The
branch is gone from both entries (`assert` production geometry) and `launchHyperMixMmaFused` in
`elementwise.zig` routes any other geometry to `ew_hyper_mma_single_layout_bf16` — the same GPU
code the fallback ran, so every shape keeps its arithmetic.

| arm | round 1 | round 2 | vs pre-change |
|---|---:|---:|---:|
| pre-change (`hp_now`, 04:24) | 1.264 | — | — |
| **fallback removed** | **1.209** | **1.208** | **1.046x** |

Values against the pre-fusion reference are unchanged from the shipped fused block (5,240,493 of
5,242,880 `mixed` differ, worst 1.18e-4; 6,138 of 8,192 `injection` — the fused reassociation);
`_pf` vs plain 0 differ. `ptxas` 128 regs, 24 B stack / 40 B stores / 24 B loads (pre-change was
24 B / 36 B / 20 B): the 1.046x is the removed generic code/branch, not the spills.

### 2.2 Two-term block: `ldmatrix` fragments + L2-prefetched epilogue (byte-identical)

1. **`hm_down` and `hm_up` MMA fragments through `ldmatrix.x4/x2`** — the same helpers the
   one-term block uses (`hs_ldm_a`, `hs_ldm_b`, `hs_ldm_b_last`, `hs_ldmatrix_x4/x2`, moved above
   `hm_mma` once for both blocks). `down` per k half: 8 `hm_a_words` + 10 `hm_pair` (18 LDS.32)
   -> 2 `ldmatrix.x4` A + 2 `x4` + 1 `x2` B = **5 instructions** (per chunk 36 -> 10). `up` per k
   half: 8 A + 8 B -> 4 `ldmatrix.x4` (per chunk 32 -> 8). The operand words and the per-accumulator
   high-then-low MMA order are unchanged.
2. **`hm_block` layout** drops the unused 36 B `ew_scratch` gap so `a_hi`, `a_lo`, `mixv_hi`,
   `mixv_lo` start at 25,856 B (16 B aligned, as `ldmatrix` requires; the scale pass reduces in
   lane and never used the scratch). 49,408 B used of the 49,444 B request; 2 blocks/SM kept.
3. **`hm_up` epilogue L2 prefetch** — one 128 B line a thread for the window's
   16 tokens x 4 streams x 64 columns read (128 threads x 2 lines = the whole window), issued at
   the top of the window so the k loop's MMA work covers the fill. A hint; no value moves.

Bench `tools/bench/hyper_two_term_phases.cu` (128 blocks, 2 blk/SM), 2 locked repeats:

| arm | round 1 | round 2 | vs pre-change |
|---|---:|---:|---:|
| pre-change (`ht_now`, 04:24) | 2.541 | — | — |
| **`ew_hyper_mma_bf16` after** | **2.188** | **2.187** | **1.162x** |
| control pre-28b732c | 3.012 | 3.010 | (four-pass reference) |

Byte identity: **0 of 5,242,880 `mixed` and 0 of 8,192 `injection` values differ from the
pre-28b732c control** in both repeats (and the no-injection form: 0 differ). `ptxas` 126 regs,
0 spills, 49,408 B of 49,444 B, 2 blocks/SM. `hm_pair` executed 25.33 M warp instructions and
57,221 MIO samples pre-change; the cut removes 3 of 4 instruction groups on the hottest term.

### 2.3 Priced effect

| arm | before | after | ratio |
|---|---:|---:|---:|
| two-term launch (96 on rank 0) | 2.541 ms | 2.1875 ms | 1.162x |
| one-term fused launch (128 on rank 0) | 1.264 ms | 1.2085 ms | 1.046x |
| **rank-0 hyper read** | **405.7 ms** | **364.7 ms** | **1.112x** |
| predicted wall (rank 0 max, 1:1) | 3,690.037 ms = 4,440 t/s | **~3,649 ms = ~4,490 t/s** | **-41.0 ms** |

The bar (1.05x = ~19-20 ms) is met with ~2x margin (41.0 ms predicted); rank 0 stays max
(2,702.7 vs rank 1's 2,510.2 ms). **No wall arm was run** (box load 1.2-2.1 and other lanes
measuring); the wall number is a bench-ratio prediction, not a measurement.

## 3. Gates

- **Engine digest** (`INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4
  INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release --test real_determinism --
  --nocapture`): **ROW-DIGEST `0fbd2d6b82aea526` twice**, 0 of 248,320 logits differ between the
  two forwards, 200.13 s — the shipped digest reproduced, so both cuts are byte-identical on the
  real model.
- `tools/lane-gate.sh` (fast battery: fmt, core ReleaseSafe, device-free shard, quad-rank group,
  cargo fmt/clippy/build) — **passed** on the final tree.
- `zig build test-attn-ew` in `core/` (elementwise/hyper kernel shard, including the tests that
  the fused/layout blocks match and that the two-term block matches the pre-28b732c reference) —
  **passed**.

## 4. What is left for the family

- **One-term fused block still spills** (24 B stack / 40 B stores / 24 B loads; the three STL
  sites are 20.5 % of its stall samples, all long-scoreboard). The standalone folded arm in
  `/tmp/sl18/tools/bench/bench_arms.cu` (9-arg kernel, no entry asserts/fallback) measured
  **1.159 ms** vs the shipped 1.350 ms control in that binary (which compiles the pre-ldmatrix
  fused entry) — a clean A/B of `ew_hyper_mma_single_fused_bf16` against that arm is the next
  one-term swing: priced ~1.04x on the block = ~6 ms wall on rank 0. The 1.046x here already
  came from removing the generic branch; the spills are a separate, still-open term.
- **Remaining one-term terms**: `hm_mma` 22.9 %, `hm_fetch_down` 10.6 %, `ldmatrix` MIO 8.5 %,
  `ew_sigmoid` `expf` + asserts 11.5 % (fast sigmoid was measured at 1.043x alone / 1.224x
  combined with descending windows in the earlier arm bench, worst 1.79e-7 — a KLD arm, not
  taken).
- **Two-term block is now 58 % of rank 0's hyper read** (210.0 of 364.7 ms); its arithmetic is
  what buys T=66 KLD 0.05495 against all-one-term 0.05613, so it stays two-term. Post-change
  ncu was not re-run (bench only); the next candidate there would be the activation staging's
  scale/inject loads (the remaining 14.7 M of non-fragment LDS/LDG instructions).
- `hs_block` (the non-fused layout path) still keeps the `ew_scratch` gap and does not use
  `ldmatrix`; it is not on the shipped default path.

## Provenance

| item | path |
|---|---|
| pre-change ncu reports (both kernels) | `/tmp/sl18/now_fused.ncu-rep`, `/tmp/sl18/now_two.ncu-rep` |
| pre-change source-attributed CSVs | `/tmp/sl18/fused_source.csv`, `/tmp/sl18/two_source.csv` (mapped via `/tmp/sl18/ew_now.sass`) |
| disassembly with line info | `/tmp/sl18/ew_now.cubin`, `/tmp/sl18/ew_now.sass` |
| bench pre-change (in-tree) | `/tmp/sl18/hp_now_run1.log`, `/tmp/sl18/ht_now_run1.log` |
| bench arms, 2 repeats | `/tmp/sl18/arm1_run1.log`, `/tmp/sl18/arm1_run2.log` (`/tmp/sl18/hp_arm1`, `/tmp/sl18/ht_arm1`) |
| ptxas logs | `/tmp/sl18/build_hp_arm1.log`, `/tmp/sl18/build_ht_arm1.log` |
| digest | `/tmp/sl18/digest1.log` |
| lane gate | `/tmp/sl18/lane_gate_final.log` |
| elementwise shard | `/tmp/sl18/test_attn_ew.log` |
