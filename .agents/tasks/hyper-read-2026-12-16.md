# hyper read (Q3): the term is the four global reads of one activation; the one term that can be cut is the slab-store bank conflict — bench 1.781 -> 1.701 ms (1.047x), byte-identical

2026-12-16 04:10, worktree `slot-17` at `5ddd95e` (detached), shipped kernel
`ew_hyper_mma_single_layout_bf16` at the engine's own shape (walk 2,048 -> 64 blocks of 32
tokens, `tools/bench/hyper_single_phases.cu`). Cold-start resume of the lane; **the gate, the
engine digest and the wall arm were not run** — `slot-17` has no build tree, and the box carried
another lane's 4-chunk qualitygate plus a queued lane-gate through the lane's budget. All three
are owed before merge (§5).

## 1. What the shipped layout block is doing now (ncu, 64 blocks, 2,048 tokens)

`ncu --section SpeedOfLight,Occupancy,SchedulerStats,MemoryWorkloadAnalysis` on the shipped
kernel, one launch, at the locked box:

| metric | value |
|---|---:|
| duration | **1.94 ms** (isolated bench 1.781) |
| DRAM | 184.4 GB/s = **37.7 %** of peak; L2 hit 71.8 % |
| L1/TEX · L2 · Compute(SM) | 28.6 % · 27.8 % · 28.8 % |
| tensor pipe active | **28.8 %** (6.55 M MMA = 26.8 GFLOP = 0.48-0.56 ms of floor) |
| occupancy | theoretical 33.3 % = 2 blk/SM (126 regs, 49,700 B), achieved 28.5 % |
| waves per SM | **0.89** (grid 64 against 72 slots: 28 SMs run 2 blocks, 8 run 1) |
| issued warps/scheduler | **0.13** (no eligible warp 86.5 %, active 3.40 of 12) |
| executed warp-instructions | 95.39 M: ALU 24.39, LSU 23.06, FMA 21.16, **tensor 6.55** |
| shared wavefronts | 31.03 M: ld 16.26 M (37.6 k conflicts, 0.2 %), **st 14.59 M (6.70 M conflicts)** |
| global loads | 4.18 M requests, 40.06 M sectors = **1.282 GB** a launch (L2 absorbs 72 %) |

Stall budget per issued instruction (25.28 cycles total): **long_scoreboard 7.32 (29 %)**,
**MIO throttle 6.18 (24.4 %)**, math pipe 3.00 (11.9 %), wait 2.55, barrier 2.33, short_sb
1.08, selected 1.00, lg throttle 0.72.

**Nothing is saturated and the grid is under one wave**, so the wall of this launch is the block's
own latency at 3.4 warps a scheduler. `-lineinfo` + `--section SourceCounters` attribution
(160,336 stall samples) names where it goes:

| term (source line) | samples | share | dominant stall |
|---|---:|---:|---|
| **`hm_pair` B-fragment read** (the innermost product of the block) | 30,612 | **19.1 %** | MIO throttle 23,617 |
| **the scale pass** `sum_squares += value*value` (one rolled load + FFMA, 80x16 a warp) | 13,365 | **8.3 %** | long_scoreboard 13,201 |
| **injection staging** `raw.x * gain * (1+w)` (float4 read, consumed immediately) | 11,814 | **7.4 %** | long_scoreboard 11,796 |
| **`up` epilogue** `(raw.x*scale.x)*gain.x`, low + high token | 18,230 | **11.4 %** | long_scoreboard 18,000 |
| `hs_activation_store` (down staging of `a`) | 9,040 | 5.6 % | barrier 5,344 / short_sb 2,150 |
| slab prefetch address (`hm_fetch_down`), store (`hm_store_slab`) | 11,580 | 7.2 % | MIO / lg throttle |
| `ew_sigmoid` (injection + up epilogue) | 10,600 | 6.6 % | wait / short_sb |
| down activation fetch (`hs_activation_fetch`) | 5,640 | 3.5 % | long_scoreboard 3,289 |
| injection dot `a_tile[...] * weight` | 4,965 | 3.1 % | MIO 2,524 |
| up k-loop barrier | 4,148 | 2.6 % | barrier 4,055 |

**The named term: the block reads the same 84 MB activation tensor from global four times** —
scale pass, `down` staging, `up` epilogue, injection staging (each 1.31 MB a block) — and 39 % of
the kernel's stall samples are `long_scoreboard` on the three that are consumed without a
prefetch. 1.282 GB of load sectors against 84 MB of distinct activation + 13.1 MB of weights.

**It is not cuttable byte-identically.** The three passes need the *same f32 expression* but in
different orders: the injection dot is one lane-strided accumulator (`k = step*32 + lane`, then
`ew_warp_sum` per token), and the `up` epilogue walks columns by warp with a 4-stream in-lane
mean. Fusing any of them onto the `down` staging loop (which is the only pass that holds the value
in registers) reassociates the dot or the mean, i.e. it is a **KLD arm** — and the T=66 quality
number is already 0.05613 against the 0.05568 bar, with the whole reclaim pre-spent on Q4
(`EXPERT_MMA=bf16` + hyper two-term on layers 0-11). So it is reported, not built.

## 2. What *was* cut: the staged-slab store conflict — 6.70 M of 14.59 M store wavefronts

`hm_slab_stride` = 40 bf16 = 20 banks a row is what makes the B *fragment* read conflict-free
(rows 0..7 start at banks 0,20,8,28,16,4,24,12; a `hm_pair` read is 8 rows x 4 words = 32 distinct
banks). The same stride is what makes the **16 B store** conflict: an `STS.128` wavefront is eight
consecutive lanes = two rows of four 16 B chunks, and two rows 20 banks apart cover 0..15 and
20..31,0..3 — **2-way, 8 wavefronts where 4 are required**. Measured: 6,697,393 conflicts on
14,590,385 store wavefronts (3.9 a store instruction, 1.72 M `STS.128` a launch).

A row 4 further on starts 16 banks on (4 x 20 = 80 = 16 mod 32), so pairing rows `g` and `g+4` in
each 8-lane wavefront covers all 32 banks. `hm_slab_row()` permutes the row order inside each
eight-row warp group (`0,4,1,5,2,6,3,7`); every thread still stages its own chunk of the same row
set, only *which thread copies which row* changes, so **no value moves**. Applied identically in
`hm_fetch_down`, `hm_fetch_up` and `hm_store_slab`, so the fetch/store pairing is preserved for
both shipped kernels (`hs_block` and `hm_block`).

Second, smaller, and also byte-identical: `hs_inject`'s dot ran **one warp a stream over all 16
tokens — 4 of the block's 8 warps busy, 4 idle**. Two warps a stream, one per eight-token half
(`stream = warp % streams`, `first_token = (warp/streams)*8`) leaves every lane's partial sum and
every `ew_warp_sum` butterfly unchanged. Worth **1.005x** on its own (it halves the dot, which is
a third of a 9 % phase): kept because it is free and byte-identical, not because it pays.

`ptxas`: 126 regs, 0 spills, 49,700 B shared, 2 blocks/SM — **unchanged** (the one-term entry
point drops 128 -> 124; `hs_inject`'s `total[8]` replaces `total[16]`).

### Bench (`tools/bench/hyper_single_phases.cu`, 12 warm-up + 6 x 50, 2,048 tokens, locked, two rounds)

| arm | round 1 | round 2 | vs shipped |
|---|---:|---:|---:|
| shipped (`5ddd95e`) | 1.787 | 1.787 | — |
| + slab-row permutation | 1.706 | 1.707 | −4.4 % = **1.047x** |
| **+ injection token halves (this tree)** | **1.703** | **1.699** | −4.8 % = **1.050x** |

Cross-run control: the same binary measures 1.781 in one lock and 1.787 in the next (0.3 %), so
only within-run pairs are quoted. Byte-identity on every arm of every run:
**0 of 5,242,880 `mixed` values differ, 0 of 8,192 `injection` values differ.**

### ncu after (same launch shape)

| metric | shipped | this tree |
|---|---:|---:|
| store wavefronts / conflicts | 14.59 M / **6.70 M** | 8.10 M / **0.21 M** (−96.9 %) |
| store wavefronts vs ideal 6.88 M | **2.12x** | **1.18x** |
| all shared wavefronts | 31.03 M | **24.54 M** (−20.9 %) |
| tensor pipe active | 28.80 % | **30.60 %** |
| duration (profiled launch) | 1.94 ms | **1.83 ms** |
| stall long_scoreboard / MIO | 29.0 % / 24.4 % | 29.55 % / 22.75 % |

## 3. The write path (`model_inject`, 323.9 MSigma) is at its byte floor — confirmed, not cut

`hyper[idx] += block[idx] * weight` over 2,048 x 4 x 2,560 f32 a launch: hyper read-modify-write
2 x 83.9 MB + block read 21.0 MB = **188.7 MB** at the walk-2,048 shape. Recorded Sigma 323.9 ms
over 768 launches (96 applications x 8 slices) = **0.4217 ms a launch = 447 GB/s**, i.e. 1.00x the
448 GB/s nominal rate (95 % at the 4,096-token shape, launch-census 0.8513 ms against 377 MB).
No kernel lever: the only way to move it is fewer bytes, i.e. a **bf16 hyper state** — an
arithmetic change and a KLD arm, the parent's decision, and not affordable with the margin spent.

## 4. What this lane did not reach

- **The other named term in the family, `hyper_read`'s four-pass activation re-read** (§1): 39 %
  of stall samples, needs a reassociation to fuse -> KLD arm, not spent.
- **The two crumbs the queue listed beside hyper** (router 2.50x, shared 1.34x, PLE 1.36x,
  +49 ms/stage together): untouched. They are separate families and were not in this lane's
  budget once the read kernel's term was named.
- **The `MIO throttle` on the fragment reads** (19.1 % of samples at one line, 12.66 M
  instructions): the operands are conflict-free (37.6 k conflicts of 16.26 M load wavefronts),
  and the 8-warp redundancy — every warp reads the same A fragment because every warp owns a
  different n8 tile of the same m16 — is the tile's own shape, as is the 2 blocks/SM ceiling
  (rule 37). No byte-identical cut found.

## 5. Owed before merge

1. `tools/gpu-lock.sh bash tools/gate.sh --core-only` in `slot-17` (no build tree exists there;
   the `core/src/kernels/elementwise.zig` test `the conflict-free hyper layout is bit-identical
   to the shipped one-term block` covers the entry points, and `zig build test` compiles the
   two-term kernel that shares `hm_store_slab`).
2. `INFERNO_DET_RUNS=2 cargo test --release --test real_determinism` for the engine digest
   (**expected `58d29f013e3f87df`** at 16,384 / walk 2,048 — the change is a thread-to-row
   permutation and a warp-to-token assignment, so a digest move would be a bug, not a tolerance).
3. `tools/longwall.sh hyper-read` — **expected ~-18 ms of the 4,070 ms wall** (rank 0 runs 224
   read launches a chunk x 0.080 ms), which is 4x the recorded p10-p90 spread (4.2 ms) and so is
   resolvable, unlike the GDN lane's <= 1.05x remainder.
4. `INFERNO_HYPER_LAYOUT=0` is untouched: the escape hatch binds `ew_hyper_mma_single_bf16`,
   which also gets both changes (it shares `hs_block`).

## Provenance

| arm | log |
|---|---|
| ncu shipped (SpeedOfLight/Occupancy/Memory/Scheduler) | `/tmp/sl17/ncu1.txt` |
| ncu shipped (stall table + pipe mix + op_ld/op_st split) | `/tmp/sl17/ncu2.txt` |
| ncu shipped, source attribution + SASS | `/tmp/sl17/ncu3.txt`, `/tmp/sl17/src3.ncu-rep`, `/tmp/sl17/src3_src.csv` |
| ncu this tree (conflict counters) | `/tmp/sl17/ncu4.txt` |
| bench A/B rounds (old / perm / perm+inject) | `/tmp/sl17/ab.sh`, `/tmp/sl17/ab2.sh`, `/tmp/sl17/ab3.sh` output on the console |
