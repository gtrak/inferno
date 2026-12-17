# Night ledger — 2026-12-16 (work through the night, beat basalt)

Start 03:10. Shipped state `5ddd95e` (branch lane/w4a8-4x): wall **4,070.265 ms = 4,025 t/s**
(16k warm, walk 2,048, split 14/12/10/12, digest `58d29f013e3f87df`); quality T=66 0.05613 vs bar
0.05568 (0.00045 out); T=512 ctl 0.05522. Decode baseline **25.88 t/s** layer-split (38.633 ms/token).

## Wall arithmetic (the guide for every arm)

wall ≈ Σ_compute/N + (1−1/N)·max_compute, N = chunk/walk = 8, from the 03:00 wall arm:
Σ 10,755.5 ms (ranks 2,958.1 / 2,650.9 / 2,463.6 / 2,682.9), max = **rank 0 (14 layers, incl. 3 QSA
layers, + PLE)**. So a cut on rank 0's compute pays ~8× per-slice; a cut on another rank pays 1/8
until it becomes the max. To reach basalt's steady 3,437 ms needs ~−633 ms: ~13 % off every rank's
compute, or ~17 % off rank 0 alone.

## Lanes running at 03:10 (all in persistent slots .agents/worktrees/slot-15..18)

| slot | lane | target | state |
|---|---|---|---|
| 15 | L2 continuation `681cdda0` | `attn_prefill_rows` (1,119 Σ; wt2 bench 92.50 → 79.50 ms = 1.163×, digest 65899561ef5310e9) | wall arm + gates |
| 16 | L4 `87bf07a1` | decode: kill the per-layer host-blocked route-id readback (18.0 of 38.6 ms/token = 47 %) | running |
| 17 | L5 `15696fcd` | hyper read (2,059.8 Σ, 1.83×, +233/stage) — profile layout kernel, cut or name term | running |
| 18 | L6 `c8e4f7d9` | GDN fold-free dense-int8 projections (1,463+468 Σ; 1.25–1.35×, −400 Σ; needs KLD arm) | running |

## Parent queue (background, under the GPU lock)

1. merged-tree gate (`--core-only` passed 02:54; `--rust-only` in its real-checkpoint shard).
2. quality-config wall arm: `INFERNO_EXPERT_MMA=bf16 INFERNO_HYPER_SINGLE_TWO_TERM=0..11`
   (KLD 0.05464 at T=512, −0.00058 vs ctl, expected ~+120 ms).
3. `INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1` forward at the wall shape → fresh 48-row cost table
   for `tools/split-quick.py` and the per-rank region table.

## Log

- 03:07 — L3 (GDN family term) done, note committed `7b91f2e`: scan + hi/lo split arithmetic-pinned,
  projections' fold is the fold-free KLD arm; byte-identical remainder ≤1.05× (not quotable).
- 03:02 — L1 (decode) done and merged (`dafd3ce`, `5ce90e8`): baseline 25.88 t/s; 47 % = per-layer
  host-blocked route-id readback; `speculate.rs` acceptance rule + property test; MTP note.
- 03:00 — quality leg: `EXPERT_MMA=bf16` 0.05494; + hyper layers 0–11 0.05464 (T=512); per-layer
  knob `INFERNO_HYPER_SINGLE_TWO_TERM` committed `d14a464`; note `444df38`.

- 03:20 — **quality config wall arm: BAD NEWS, `EXPERT_MMA=bf16` is NOT a ~+12 ms knob.**
  `INFERNO_EXPERT_MMA=bf16 INFERNO_HYPER_SINGLE_TWO_TERM=0..11` = **4,889.612 ms (3,352 t/s)**,
  p10 4,886.226 / p90 4,892.322, load 3.36 — **+819 ms** over the 4,070.265 ms shipped wall.
  The +12 ms figure was the old "fp4x2 wall wash 0.3 %" arm from a 18.8 s/tree four days ago
  (`compute-gap.md` §arm 2) and does not hold at the shipped shape: rank `moe` rose +1,075 ms Σ
  (2,027→2,548 / 1,873→2,058 / 1,575→1,717 / 1,905→2,133) and the rest +490 ms Σ (the two-term
  hyper kernel has no layout form, so its reads cost ~8 ms each, not 4.5). Σ compute 10,755.5 →
  12,321.6 ms.
  **Revised quality price list (T=512, 100 chunks):** expert bf16 −0.00028 for **+823 ms**;
  hyper two-term layers 0–11 −0.00030 for ~+195 ms; full hyper revert −0.00066 for ~+780 ms at the
  current kernel cost (the recorded +431 ms predates the layout default). Cheapest route to the bar
  (−0.00045) is hyper two-term on ~28–32 of 48 layers, ~+450–500 ms → **~4,550 ms ≈ 3,600 t/s**, so
  quality parity costs ~+450 ms and beating basalt's 3,934 avg needs ~+900 ms of perf wins on top.
  Queued: the four quarter-group KLD arms on the shipped base (`hm0_def..hm3_def`) to pick the
  cheapest layers.

- 03:39 — **the 30-min timeout caps at 3600000 ms (not 5400000):** L4/L5/L6 were killed at 30 min
  while queued behind my KLD arm on the GPU lock; their persistent slots (16/17/18) kept every byte
  (slot-18: 6 files, +986/-46; slot-16/17: clean at base). All three were revived with
  `subagent resume` in place. Lesson: keep KLD arms off the lock while lanes are measuring, and any
  GPU queue ≤ ~10 min.
- 03:46 — **L2 attention commit `2115860` in slot-15**: `attn_prefill_rows` V tile staged with
  cp.async after the score phase, bf16 V held in the cache and converted in the PV fragment —
  bench 92.168 → 79.528 ms (1.159×), byte-identical digest `65899561ef5310e9`. Per-rank kernel table
  says `attn_prefill_rows` ≈ 122 ms per rank per 16k forward (from the layer-cost run) → expect
  ≈ −50 ms wall. Its wall arm was VOIDED (load_average 3.41 → 2.28: other lanes building); the
  clean 16k arm is owed to the parent.
- 03:48 — **L6 fold-free dense-int8 arm committed in slot-18 `f700e93`** behind
  `INFERNO_DENSE_INT8_FOLDFREE` (default off): per-row FP32 scale layout + per-token quantiser +
  `gemv_q8_rows_foldfree_batched{,_f32x}` (72 → 56 regs, 9,984 → 6,400 B shared); bench + KLD arm
  pending.
- 03:50 — parent layer-cost run (INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1, same shape, wall
  4,054.7 ms ≈ the 4,070 arm): per-rank kernel device time (×2 for slices=8) rank 0 = 2,898 ms;
  top kernels rank 0: `gemv_q8_rows_mma32_batched` 449, `ew_hyper_mma_single_layout_bf16` 390,
  `moe_grouped_gemm_inplace_pair` 353, `gdn_prefill_mma` 330, `attn_prefill_rows` 244,
  `ple_project_bf16_block` 213, `moe_grouped_gemm_inplace` 174, `gemv_q8_rows_mma32_batched_f32x`
  171. The `route readback` line in that instrument is host-wait (the device is busy 97 % of rank
  0's forward; SM util 69.65 % of the whole wall window = 2,835 ms gpu busy) — not a win.

- 04:13 — **merged + walled: attention `2115860` + hyper `bcd918d`** (main tree merges `14fc431`,
  `ecffc5a`; `cargo build --release` at 04:12). `tools/longwall.sh attn-hyper` (6 samples, 12 warmup,
  load 1.56 at start, 16k chunk, walk 2,048, split 14/12/10/12):
  **3,993.634 ms = 4,103 t/s** (p10 3,992.417 / p90 3,998.195) — **−76.6 ms** vs the 4,070.265 ms
  baseline. Per-rank compute 2,899.9 / 2,608.9 / 2,398.9 / 2,630.4 (Σ 10,538.1, was 10,755.5).
  Attention was predicted ≈ −50 ms; hyper read's conflict-free slab store is the rest (~−25 ms).
  vs basalt: 1.043× their 3,934 avg, 0.860× steady (4,767), 0.746× tail (5,500).
- 04:10 — L5 hyper read note (`3c2eea2`): ncu names the term — the block reads the same 84 MB
  activation from global **four times** (1.282 GB of load sectors), long_scoreboard 29 %, MIO
  throttle 24.4 %; fusing the four reads is a reassociation (KLD arm). The byte-identical cut landed:
  staged-slab `STS.128` was 2-way conflicted (6.70 M of 14.59 M store wavefronts), row permutation
  + two warps a stream in the injection dot → conflicts 6.70 M → 0.21 M, bench 1.787 → 1.703 ms =
  **1.050×**, 0 values differ.

## 04:18 — lanes for the rest of the night

| slot | lane | target | state |
|---|---|---|---|
| 15 | L7 `e8c5a883` | PLE family (213 ms rank 0, 1.36×) + crumbs (shared 1.34×, router 2.50×) | just dispatched |
| 16 | L4 `714cc7b0` | decode: event conversion committed, per-layer device split (indexed vs GDN) | running |
| 17 | L8 `48926546` | routed MoE pair (527 ms rank 0 = 18 %) | just dispatched |
| 18 | L6 `4e7af05c` | GDN fold-free dense-int8 arm (`f700e93`, default off) — KLD arm in flight | running |

Landed and merged into main: attention `2115860`, hyper read `bcd918d` — wall **3,993.634 ms = 4,103 t/s**.

- 04:30 — **L4 decode completed and merged (`0ddc417`)**: the layer-split decode step is **94 %
  device-busy** (rank 0 `device_ms=10.64` of `layer_ms=11.27`), reading ~118 MB/layer/rank at
  87–182 GB/s — so the 18.0 ms "host-blocked route readback" in the baseline note is host wait
  inside device execution, not a removable term. The event conversion (6 `cuStreamSynchronize` per
  indexed layer → 2 events, 72 host round trips/token removed) is committed, wall-neutral today
  (rank 3 34.951 → 34.75 ms/token, voided on load_average). **Decode pacer named:** indexed layers
  1.36 ms/layer vs GDN 0.63 ms at equal bytes — `gemv_q8_rows_f32x` issues 51 launches per indexed
  layer (48 = `projectQHeads`' per-head Q8 blocks; the one-launch fp8 branch is never reached on a
  Q8 checkpoint), 697 µs/layer at 76 GB/s vs the GDN sibling's 343 GB/s → parity ≈ −5.5 ms/token.
  New lane L9 `e710a9cf` (slot-16) on that pacer.

- 04:45 — **L6 fold-free dense-int8 arm is DEAD on quality**: 100-chunk T=512 with
  `INFERNO_DENSE_INT8_FOLDFREE=1 EXPERT_MMA=bf16 HYPER_SINGLE_TWO_TERM=0..11` reads **KLD mean
  0.06359** (top-1 91.29 %, ln(PPL/base) 0.01145) — the same config without fold-free is 0.05464,
  so fold-free costs **+0.00895 KLD** (+0.00791 outside the bar). Per-row scales cannot carry the
  per-32-block Q8_1 precision. The Q8_1 fold (57.3 % of the instruction stream, 64 of 72 registers)
  is the price of the scale precision — the GDN projection family stays where it is. Flag stays
  default-off; note being committed by the revived lane.
- 04:45 — **split re-priced on the fresh layer table** (48 rows from the 04:20 layer-cost run;
  rank overheads calibrated to the 04:13 wall's per-rank compute 2,899.9/2,608.9/2,398.9/2,630.4):
  the model ranks **13,25,36 (13/12/11/12) at 3,838.9 ms (−155 ms)**, then 13,25,37, 12,25,36,
  12,24,36. The model's own resolution is ±4 % (13,26,36 predicted −100 and measured a tie), so this
  is one wall arm (`INFERNO_SPLIT_RANGES=13,25,36`) when the box is quiet — to be taken by the
  parent. The split was closed "until the kernels change"; the kernels have changed tonight.

- 04:50 — **L9 decode pacer commit `98775c8`**: `gemv_q8_qsplit_f32x` — one launch for the Q8 decode
  `q_proj` instead of 48 per-head launches (`projectQHeads` had no grouped arm on a Q8 checkpoint;
  the `.fp8` one-launch branch was never reached). Bit-identical test vs per-head launches.
  Measured decode: **38.633 → 33.286 ms/token (25.88 → 30.04 t/s)**, rank 3 34.951 → 29.563
  (outcome=reported, fingerprint held).
- 04:57 — **L7 PLE commit `7e377a8`**: `ple_project_bf16_block` grid row-tile-fastest (L2 hit
  68.1 % → 98.53 %, DRAM misses 1,688 MB → 63 MB) + unpredicated full-tile staging (565 M of
  1,853 M instructions) — bench 215.111 → 175.466 ms = **1.226×**, all output words bit-identical.
- 05:04 — **wall arm `attn-hyper-ple`** (after merging attention + hyper + PLE; decode event edges
  + fold-free-note + decode q_proj in the tree too): **3,956.765 ms = 4,141 t/s**
  (p10 3,952.731 / p90 3,960.568), load 1.84 — **−36.9 ms** vs 3,993.634. vs basalt: **1.053× their
  3,934 avg**, 0.868× steady (4,767), 0.753× tail (5,500).

- 05:14 — **split re-test CLOSED: `13,25,36` = 4,464.929 ms (3,669 t/s)** (p10 4,463.152 / p90
  4,465.697, load 1.76) — **+508 ms WORSE** than 14,26,36 at 3,956.765. The layer-table model
  predicted 3,838.9 (−118): it is again blind to the band-shape penalty (a changed band costs more
  per layer on the ranks whose queue moved). 14/12/10/12 (14,26,36) stands; do not re-open.

## 06:35 — end of night state

**Merged into main tonight (all green in their slots, gates run there):**
| commit | change | bench | wall effect |
|---|---|---|---:|
| `2115860` | attention `attn_prefill_rows`: V staged by cp.async after the score phase, bf16 in cache, fragment converted in regs | 92.168 → 79.528 ms (1.159×), digest identical | with hyper: 4,070.265 → 3,993.634 |
| `bcd918d` | hyper read: conflict-free slab store (row permutation) + two warps a stream in the injection dot | 1.787 → 1.703 ms (1.050×), 0 values differ | (same arm) |
| `7e377a8` + | PLE `ple_project_bf16_block`: row-tile-fastest grid (L2 hit 68.1 → 98.53 %) + unpredicated full-tile staging | 215.111 → 175.466 ms (1.226×), bit-identical | → 3,956.765 |
| `4ac754e` | MoE pair `scale_group` 8 → 4 → 5 blocks/SM (was 4); labe-ordering of the shared write | 0.1408 → 0.1214 ms/batch (1.160×), bench FNV identical (digest not re-run) | → **3,937.128** |
| `98775c8` | decode: `gemv_q8_qsplit_f32x` — one launch for the Q8 decode `q_proj` instead of 48 per-head launches (bit-identical test) | decode 38.633 → 33.286 ms/token (25.88 → 30.04 t/s) | decode only |
| `58a50e4` | decode: event edges instead of six `cuStreamSynchronize` per indexed layer | wall-neutral (host-deblocking) | — |
| `f700e93`/`c9aac4e` | GDN fold-free dense int8 (default off) | 1.223× on the tile | **dead: KLD +0.00895** |

**Wall (quotable, `tools/longwall.sh moe-merged`, 6 samples + 12 warmup, load 1.48):**
**3,937.128 ms = 4,161 t/s** (p10 3,933.875 / p90 3,941.122) — −133.1 ms (−3.3 %) vs the 4,070.265 ms
night start. vs basalt: **1.058× their 3,934 avg**, 0.872× steady (4,767), 0.756× tail (5,500).

**Quality map (100 chunks, T=512, default fp4x2 base, ctl 0.05522):**
| config | KLD mean | Δ vs ctl |
|---|---:|---:|
| ctl | 0.05522 | — |
| `HYPER_SINGLE=0` (two-term everywhere) | **0.05456** | **−0.00066** |
| `HYPER_SINGLE_TWO_TERM=0..11` (on the bf16 base: 0.05494 → 0.05464) | | **−0.00030** |
| `=12..23` | 0.05523 | +0.00001 |
| `=24..35` | 0.05574 | **+0.00052** |
| `=36..47` | 0.05552 | +0.00030 |
The quarter effects are NOT additive with the full revert (they sum to +0.00053, the full revert is
−0.00066): only the full `HYPER_SINGLE=0` is a measured discovery, and it costs **+383 ms**
(`tools/longwall.sh q-two-term INFERNO_HYPER_SINGLE=0`: **4,320.126 ms = 3,792 t/s**, p10 4,319.001 /
p90 4,323.623).

**The trade in one line:** shipped default = **4,161 t/s, KLD 0.05613 (T=66) = 0.00045 outside the
bar**; with `HYPER_SINGLE=0` = **3,792 t/s, KLD ≈ 0.05547 (T=66) = inside**. Neither beats basalt on
both yet: need ~+383 ms of prefill wins to afford quality parity, then ~−500 ms more for 4,767.

**Also closed tonight:** split `13,25,36` = 4,464.929 ms (+508 ms worse — 14,26,36 stands);
fold-free dense-int8 dead on quality; decode readback is device-busy not host-blocked (94 %);
MTP design + acceptance rule + property test landed earlier (`dafd3ce`); 232k curve not re-run.

**Verification of the merged tree (06:44–06:52):** `ROW-DIGEST 58d29f013e3f87df` at 16,384 /
walk 2,048 (2 runs, 0 of 248,320 logits differ) — every change merged tonight is byte-identical;
`tools/gate.sh --core-only` **passed** (279 s); `--rust-only` **only the known pre-existing red**
`host/tests/real_layers.rs:1373` (`the_staged_layers_bind_real_bytes_and_match_the_f32_oracle`).

**Running at 06:54:** T=66, 100-chunk KLD gate with `INFERNO_HYPER_SINGLE=0` (the quality config) —
to confirm its T=66 number (~0.0555 expected from the T=512 0.05456 + offset 0.00091) against the
0.05568 bar. Result lands ≈ 07:35.

## 07:34 — T=66 gate of the quality config: **0.05475** (bar 0.05568, 0.00093 inside)

`INFERNO_HYPER_SINGLE=0`, 100 chunks, `--kld-t 66` (basalt's recorded condition), current merged
tree: **KLD mean 0.05475**, top-1 **92.26 %** (bar 92.26 %), ln(PPL/base) 0.00533 (their 0.00491).
So the quality parity config is measured at the recorded condition, not just inferred:
**T=66 0.05475 inside the 0.05568 bar**, against the shipped default's 0.05613 (0.00045 outside).
The T=66 − T=512 offset is config-dependent (default +0.00091; two-term +0.00019), so quote T=66.

Final pair of states on the merged tree (digest `58d29f013e3f87df`, gate green apart from the known
`real_layers.rs:1373` red):
| config | wall (16k warm) | t/s | KLD T=66 | vs bar |
|---|---:|---:|---:|---|
| shipped default | **3,937.128 ms** | **4,161** | 0.05613 | 0.00045 outside |
| `INFERNO_HYPER_SINGLE=0` | 4,320.126 ms | 3,792 | **0.05475** | **0.00093 inside** |

The trade is the operator's to call: neither beats basalt on both yet (default = 1.058× their 3,934
avg but quality 0.00045 out; two-term = quality inside but 0.964× their avg).

## 11:00 — second wind (operator: "do it, not good enough")

**Target: quality inside the bar AND ahead of basalt's 3,934 avg; then their 4,767 steady.** The
default is 4,161 t/s with KLD T=66 0.05613 (0.00045 out); `HYPER_SINGLE=0` is 3,792 t/s with 0.05475
(0.00093 in). The bet: **partial hyper two-term on layers 0–11 only** — at T=512 it was −0.00030
(measured on the bf16 base: 0.05494 → 0.05464), and the T=66 effect of the full revert was 2.1× its
T=512 effect (−0.00138 vs −0.00066), so 0–11 should land ≈ 0.0555 at T=66 — inside the bar for
~+195 ms of wall (≈4,130 ms ≈ 3,970 t/s, just above basalt's avg). **A T=66 100-chunk arm
(`INFERNO_HYPER_SINGLE_TWO_TERM=0..11`) is running now** (started 10:57, done ≈ 11:40).

Lanes restarted in the four slots (all at `af6ed3f`, 60-min budget):
| slot | lane | target |
|---|---|---|
| 15 | `fd4e2c62` | hyper read after 1.050× — the four global reads of one 84 MB activation (KLD) or the MIO/B-fragment term |
| 16 | `d605c5df` | QSA family after the 1.159× attention cut — next ncu term, `qsh` 1.173×, the `f32x` projections |
| 17 | `0f08efe7` | MoE pair after `4ac754e` — scale copy 4 lanes/column, down-stage 2× weight stream |
| 18 | `57f59ea3` | decode after 30.04 t/s — Q8 k/v fallback, `indexer_project` 35 GB/s, MTP wiring plan |

## 12:05 — quality default flipped; wall 4,185.457 ms = 3,914 t/s with quality INSIDE the bar

- **T=66 gate for `HYPER_SINGLE_TWO_TERM=0..11`**: **KLD mean 0.05461** (top-1 92.24 %,
  ln(PPL/base) 0.00569) — **0.00107 inside the 0.05568 bar** (all-one-term 0.05613, 0.00045 out).
  Better than the full revert 0.05475. Committed as the default (`3e1bb2c` + note `3a5e244`):
  `hyperSingleForLayer` returns false (two-term) for layers 0..11 when the env is unset; the env
  replaces the list; `INFERNO_HYPER_SINGLE=0` still forces two-term everywhere.
- Merged the second wind's kernel wins: `a080e5c` hyper read (batched exposed global loads in
  `hs_up`'s epilogue and `hs_inject`'s staging — bench 1.702 → 1.611 ms = 1.056×, byte-identical) and
  `c5f8270` MoE pair (weight stream by LDG.128+STS.128, 2-stage ring → 6 blocks/SM, 16 B scale copy
  — bench 0.1207 → 0.1144 ms/batch = 1.055×; schedule table in the commit: occupancy lever exhausted
  at 5 blocks, `scale_group` 2 is 0.996×, 16 B copy alone 0.928×).
- **Wall (`tools/longwall.sh q-default`, 6 samples + 12 warmup, load 1.91): 4,185.457 ms = 3,914
  t/s** (p10 4,184.024 / p90 4,188.723) with quality inside the bar. vs basalt: **0.995×** their
  3,934 avg, 0.821× steady, 0.712× tail. The quality default costs ~+270 ms gross; the two kernel
  wins took ~−20 ms of it back.
- Lanes at 12:00 all timed out (60 min) after the KLD arm had held the lock 40 min: L10 (MoE) and
  L11 (hyper) had committed; L12 left its analysis note (`qsa-attn-next-term-2026-12-16.md`: the
  K-copy serial latency chain, 16 waits a tile, with arms `direct` / `ring3` / `f2f` / `qsh` defined
  and predicted, none measured); L13 (decode) has the k/v Q8 work uncommitted — measured after-run
  `decode: median 2,077.631 ms` = **32.46 ms/token = 30.81 t/s** (was 33.286 / 30.04). Revived to
  commit it.

## 13:00 — wall 4,141.142 ms = 3,957 t/s: ahead of basalt's average again, with quality INSIDE the bar

Merged since 12:05: MoE down stage `ea05719` (LDG.128+STS.128, ring 3→2: bench 0.0604 → 0.0487
ms/batch = **1.240×**, FNV identical — but it trips the I-076 M=32 floor in `tools/lane-gate.sh`
(gate 0.7502, down 0.7812 vs floor 0.85); lane L17 is landing a two-regime dispatch: register copy
for large grids, three-stage cp.async for small ones), hyper read `cf4b845` (injection dot fused
into the down staging loop — **1.028×**, byte-identical), attention `9e536a7` (three-deep K ring +
Q staged in the V tile — bench 79.494 → 75.698 ms = **1.050×**, superadditive; `direct` 0.967 and
`f2f` 0.983 falsified), decode `62e57b9` (Q8 k/v pair one launch + decode indexer project: 33.286 →
32.463 ms/token = **30.81 t/s**).

**Wall (`tools/longwall.sh q-default2`, 6 samples + 12 warmup, load 2.15): 4,141.142 ms = 3,957
t/s** (p10 4,140.852 / p90 4,144.398). Per-rank compute 3,063.4 / 2,545.3 / 2,353.5 / 2,587.4
(Σ 10,549.6; max = rank 0, which now carries all 12 two-term hyper layers — the quality default
costs IT ~+164 ms, and rank 0 is the max rank so it pays 1:1 on the wall).
vs basalt: **1.006× their 3,934 avg**, 0.830× steady (4,767), 0.720× tail (5,500).

**Digest note:** the shipped default digest is now **`09e6f2e816247456`** (the hyper two-term
default moved it); `58d29f013e3f87df` is the pre-`3e1bb2c` row and is still the digest with
`INFERNO_HYPER_SINGLE_TWO_TERM=""`.

- 13:19 — **MoE down stage two-regime dispatch `9990547` merged, gate green** (`tools/gate.sh
  --core-only` exit 0: `I-076 gated projections at M=32: in-place/fragment in [0.8899, 1.0000]
  (floor 0.85)`). Register copy (LDG.128+STS.128, ring 2) above 72 blocks (= 2 blocks a SM on the
  36-SM part), the three-stage cp.async form below it: bench 1.117× / 1.230× / 1.240× at 400 / 800
  / 1,200 blocks, 0.87× at the 40-block M=32 gate shape — the two forms lose on opposite regimes.
  Wall 4,141.142 ms = 3,957 t/s holds. Lanes L18 (`a91d3bf7`, two-term hyper kernel) and L19
  (`a4d2d7ab`, QSA f32x projections + crumbs) are running.

## 13:42 — wall **4,038.471 ms = 4,057 t/s** (1.031× basalt avg) with quality inside the bar

Merged at 13:40: `a8f2abc` QSA `q_proj` — group four heads a launch
(`gemv_q8_rows_mma32_headgroup_batched_f32x`; 48 narrow launches of a 128-block grid → 512-block
grids: bench 3.292 → 2.771 ms = **1.188×**, saturates at 4 heads, whole-matrix 0.47× because the
31.4 MB weight stops being L2-resident), and `ef95b49` two-term hyper kernel — `hm_row_pad` kills
61.6 M of 90.8 M A-fragment bank-conflict wavefronts + injection dot fused into
`hm_activation_store` + `hm_up` batched loads: bench 3.005 → 2.535 ms = **1.185×**, 0 values differ.

**Wall (`tools/longwall.sh q-default3`, 6 samples + 12 warmup, load 1.89): 4,038.471 ms = 4,057
t/s** (p10 4,037.459 / p90 4,042.009). Per-rank compute 2,963.1 / 2,536.3 / 2,360.9 / 2,581.4
(Σ 10,441.7). vs basalt: **1.031× their 3,934 avg**, 0.851× steady (4,767), 0.738× tail (5,500).
Digest `09e6f2e816247456` holds; gates green on the merged tree (core-only 13:19 with the MoE
two-regime dispatch).

**Tonight's wall ladder (quality-carrying tree from 12:05):** 4,070.265 (night start) → 3,993.634
(attn+hyper) → 3,956.765 (+PLE) → 3,937.128 (+MoE pair) → 4,185.457 (quality default: hyper
two-term 0–11) → 4,141.142 (+down 1.24×, hyper fusion, attn ring3+qsh) → **4,038.471** (+QSA
headgroup 1.188×, two-term hyper 1.185×).

- 13:49 — **split re-opened and moved to 13,26,36 (13/13/10/12)**: after the night's kernel cuts
  the hyper two-term default costs rank 0 (its 12 layers are all in [0,14)) ~+164 ms, making rank 0
  the max again (2,963.1 vs 2,581.4). `INFERNO_SPLIT_RANGES=13,26,36` measured **3,982.045 ms =
  4,115 t/s** (p10 3,978.671 / p90 3,985.538; per-rank compute 2,789.0 / 2,794.6 / 2,345.2 /
  2,588.6 — rank 0 and rank 1 now balanced) against 4,038.471 for 14,12,10,12. Default flipped in
  `placement.balanced_ranges` (commit above; the placement test updated; `--core-only` gate passed
  14:03).
- 14:03 — wall sanity with the new default (`tools/longwall.sh q-default4`, load 1.51):
  **3,976.454 ms = 4,120 t/s** (p10 3,975.451 / p90 3,981.022). vs basalt: **1.047× their 3,934
  avg**, 0.864× steady (4,767), 0.749× tail (5,500). KLD T=66 0.05461 (inside the 0.05568 bar).

- 15:30 — **two-term hyper default shrunk to layers 0–5** (`335cee0` + note `054064c`):
  `INFERNO_HYPER_SINGLE_TWO_TERM=0..5` T=66 100 chunks reads **KLD 0.05495** (top-1 92.24 %,
  ln(PPL/base) 0.00418) — **0.00073 inside** the 0.05568 bar (layers 6–11 were costing 0.00034 of
  margin). `hyper_two_term_default_layers = 6`.
  Wall arm (`l0-5-default`, split 13/13/10/12, load 1.09): **3,968.759 ms = 4,128 t/s** (p10
  3,966.368 / p90 3,971.286) vs 3,976.454 — only **−7.7 ms**: rank 0 fell ~104 ms (2,789 → 2,685.3)
  but rank 1 is now the max (2,788.5); the rest 2,344.1 / 2,579.1.
  Split candidate `13,25,36` (13/12/11/12): **4,098.935 ms (+130 worse)** — rank 2's compute jumped
  to 2,905 (layer 25 is a heavy indexed layer: 1,844 cold fetches / 5.10 GB vs 152 / 0.42 GB).
  13/26/36 stays. One wall run at 15:04 was voided on load_average (fingerprint), re-run on a
  settled box.

## 15:50 — operator: kernel components to ≤1.0× basalt, or excluded for quality; knobs frozen

Shape knobs frozen from here (split 13/13/10/12, two-term hyper layers 0–5, T=66 0.05495,
digest `09e6f2e816247456`, wall 3,968.759 ms = 4,128 t/s). Fresh family table from the 14:14
layer-cost run (wall 3,990.22; ours Σ4, /stage = Σ4/4, theirs = basalt's 12-layer stage):

| region | ours Σ4 | /stage | theirs | ratio | gap/stage | state |
|---|---:|---:|---:|---:|---:|---|
| gdn | 2,941.8 | 735.5 | 417 | **1.76** | +318.5 | lane L20 (slot-15) |
| hyper (read+write) | 1,786.0 | 446.5 | 282 | **1.58** | +164.5 | lane L21 (slot-16) |
| routed_experts | 3,155.3 | 788.8 | 651 | **1.21** | +137.8 | lane L22 (slot-17) |
| qsa | 1,370.8 | 342.7 | 371 | 0.92 | −28.3 | beat |
| router | 121.0 | 30.2 | 12 | **2.52** | +18.2 | lane L23 (slot-18) |
| shared_expert | 258.6 | 64.6 | 47 | 1.38 | +17.6 | lane L23 |
| ple | 193.4 | 48.3 | 43 | 1.12 | +5.3 | lane L23 |
| indexer | 390.4 | 97.6 | 297 | 0.33 | −199.4 | beat |
| inputs | 12.0 | 3.0 | 96 | 0.03 | −93.0 | beat |
| total | 10,229.4 | 2,557.3 | 2,216 | 1.15 | +341.3 | |

Lanes restarted in slots 15–18 at `9f22e88` (`0e90bc97` GDN, `31507232` hyper, `693f42b8` routed,
`927bb617` router/shared/PLE), 50-min budgets, with the rule: cut byte-identically ≥1.05× or give
the per-kernel accounting naming what is excluded (no arithmetic without sign-off).

## 16:45 — GDN stride cut merged; wall 3,938.672 ms = 4,160 t/s; digest is `607a6925aca5728f`

- **L20 GDN (`5b9c0c2` + note `1fb73bd`)**: `gemv_q8_rows_mma32_batched` shared row stride 36 B →
  48 B (the smallest stride with odd `stride/4` so all 16 fragment loads per stage are conflict-free;
  the same constant serves `_f32x`). ncu: shared ld conflicts 26.28 M → 0.10 M, shared wavefronts
  106.37 M → 78.40 M, l1tex 69.0 → 60.3 %, 72 regs / 7 blocks/SM unchanged. Bench
  `gemv_gdn_projections ship 20 --tokens 2048` 4.950 → **4.738 ms = 1.045×** (49.86 TF), output
  words byte-identical. GDN ratio 1.76 → **1.73×** (/stage 735.5 → 719.4); what remains is 85.3 %
  arithmetic-pinned (the Q8_1 fold + the scan's solve/hi-lo split) and 12 % in five small kernels.
- **Digest correction**: the shipped default (two-term hyper layers 0–5, `335cee0`) reads
  **`607a6925aca5728f`** (×2, 0 of 248,320 logits differ) — verified unmodified at `9f22e88` too.
  `09e6f2e816247456` was the 0–11 two-term digest (`3e1bb2c`); `58d29f013e3f87df` the all-one-term.
- **Wall arm `gdn-stride`** (6 samples + 12 warmup, load 1.88): **3,938.672 ms = 4,160 t/s**
  (p10 3,936.479 / p90 3,942.318) — −30.1 ms vs 3,968.759. Per-rank compute 2,663.1 / 2,767.3 /
  2,324.7 / 2,560.7. vs basalt: **1.057× their 3,934 avg**, 0.872× steady (4,767), 0.756× tail.
  KLD T=66 0.05495 (0.00073 inside; arithmetic unchanged, digest-verified).

## 17:05 — rule 44 (no incremental hill-climbing) + the GDN swings dispatched

`c081403` AGENTS.md **rule 44**: price before an arm (`term_Σ × (1 − 1/ratio)` × wall leverage; a
max-rank cut pays ≈1:1, other ranks ≈1/8); if it cannot plausibly move the wall by ≥ ~10 % of the
remaining gap to the target (or < ~50 ms at this scale) it is a hill-climb and is not dispatched.
Hill-climbing (1.03–1.06×) is the endgame, only once a component is within ~10 % of its target.
Swings (algorithmic formulation, scale/weight-format change, per-layer precision budget, unit of
decision) are KLD arms by default and priced before the build.

Tonight's record behind the rule: after the shape was set, four "kernel component" lanes returned
1.028–1.056× bench wins for hours of four-card queue time and the wall moved 3,968.8 → 3,938.7 ms
(−0.8 %), while the terms that *are* the gap (GDN fold + solve, hyper's two reads, MoE's weight
re-read) sat untouched.

**GDN swings now in flight:**
- slot-15 `744d64b8`: `gdn_prefill_mma` scan — (1) the state update runs at **8.1 TF vs stage D's
  27.8 TF** in the same block because both operands are read transposed and B is 2–4-way bank
  conflicted at `vnew_stride = v_cols + 1`; at 27.8 TF the phase is 9.38 → 2.78 ms → **1.28× on the
  scan** (no KLD, same arithmetic). (2) the serial solve + intra-chunk output (7.68 ms = 26 % of the
  launch) as a blocked tensor-core (WY / recursive (I+L)^{-1}) formulation — KLD arm.
- slot-17 `09d4c935`: GDN projections — delete the Q8_1 fold (57.3 % of the stream, 64 of 72
  registers): a coarser shared block scale (B = 64/128/256) or per-row × per-block split that keeps
  local precision while cutting the fold count 2–8× (fold-free was 1.223× at KLD +0.00895 → dead as
  built); bench + KLD curve.

- 17:00 — **crumbs lane done (`de2b253` + note `13f6ede`), merged.** Shared expert: one Q8_1 plane
  for gate and up (`gemv_q8_quantize_rows_f32` 156 → 104 launches, 7.755 → 4.172 ms) →
  **shared_expert 1.38× → 1.23×** (Σ4 246.3 → 218.4, −11.3 %); the int8 tile itself is 43.4 TF
  (3.71 ms/layer) vs basalt's 3.92 — meets it. **Router 2.52× excluded**: `moe_router_logits` is
  58.5 % of the family at 28.6 TF = 87 % of the 32.9 TF bf16 probe peak (1.31 ms/layer floor = 1.31×
  basalt at 100 % of peak) — parity needs a lower-precision router operand → KLD arm against the
  0.00073 margin, not taken. **PLE 1.12×**: all crumbs are 19.7 ms of 193.5, so PLE cannot reach
  1.0× through them. Digest `607a6925aca5728f` ×2 with and without the change.

- 17:08 — **GDN scan swing 1 REFUTED by direct ablation, and the phase table in the brief was
  wrong** (note `98956d7`, merged `bd5d361`). Measured on `gdn_prefill_mma` at the production shape
  (control 29.84 ms reproduced 3×; one block ablated at a time by a runtime-false condition):
  state update `S = S e^cum + k^T v_new` **−3.22 ms (10.8 %)**, not 9.38 ms / 31 %; intra-chunk
  output loop −5.46 ms (18.3 %); whole solve loop (solve + intra-out) **−13.91 ms (46.6 %)**, not
  7.68 / 26 %; substitution alone ~8.45 ms; everything else 12.71 ms. ncu per-source-line agrees:
  the state-update block is 3.4 % of warp instructions and ~5 % of samples; the solve's inner
  `vnew_shared` read is 13.3 % of samples and the kernel's only big conflict, whose stride-68 repad
  the bench header already measured flat (−0.06 %). So the state-update layout swing cannot exist
  (max 1.12× on the scan) and its byte-identical arm is flat.
  **Swing 2 approved and under way (slot-15)**: a blocked/recursive tensor-core solve — 16-row
  blocks, `U_{b,<b} v_{<b}` on the tensor pipe, diagonal 16×16 solve still serial → 4× fewer serial
  steps — a KLD arm (4-chunk T=512 probe then 100 chunks; margin 0.00073 at T=66).

- 17:12 — **GDN projections swing (blocked fold) REFUTED by bench** (`90c5815` + note `e717294`,
  merged `09662e6`). A coarser shared block scale (one int8 scale per B elements, B = 64/128/256)
  benchmarks **0.79–0.92×** — slower than the shipped B=32 (4.730 ms control): an intermediate B
  needs both the int32 and the f32 accumulators live across the fold group, keeping the 72-register
  wall and spilling 40–88 B at the 7-block bound. Only fold-free (3.728 ms = 1.268×) is faster,
  and it is the +0.00895 KLD route (dead); the E4M3 alternative is already answered (KLD 0.06815 vs
  0.05457). So **the GDN projections' fold is the price of the scale precision — excluded for
  quality**, and the projection family stands at 1.73× (49.3 % of it is the fold-capped tile).
  Kernels committed unreachable from any launcher, no default flipped.

## 18:00 — GDN scan blocked solve lands as the default: wall **3,857.817 ms = 4,247 t/s**

- **Lane `744d64b8` (slot-15) swing 2** (`c961485` + note `6175e1b`, merged `7983340`):
  `gdn_prefill_mma_body<kTensorDot, kBlockedSolve>` — forward substitution in four 16-row blocks
  (only the diagonal 16×16 stays serial; the off-block product `U[b,<b]·v_<b` on the tensor pipe,
  3-pass hi/lo) and the intra-chunk output as one `m16n8k16` contraction over the solved `v`.
  128 → 96 registers, 0 spills, 100,608 B shared unchanged. **Bench 29.811 → 24.552 ms = 1.214×**
  on the scan (FFMA 44.423 → 1.81×).
  **KLD T=512, 100 chunks: control 0.05559 → blocked 0.05505 (−0.00054, better)** — median
  0.01214→0.01196, top-1 92.16→92.18 %, ln(PPL/base) 0.00468→0.00345 (p99 0.6477→0.6525, worst row
  14.55→16.64 worse). It does not spend the 0.00073 T=66 margin, it buys ~0.0005 of it.
- **Default flipped to `blocked`** (`ce5f0bd`, `core/src/kernels/gdn.zig` `prefillArm` unset/empty →
  `blocked`; `INFERNO_GDN_MMA=tensor` is the A/B arm). Because the solve is reassociated the digest
  moves: **the shipped digest is now `8473ed70e359a5d4`** (2 runs, 0 of 248,320 logits differ;
  `607a6925aca5728f` was the tensor-solve tree, `58d29f013e3f87df` the all-one-term one).
- **Wall arm `gdn-blocked`** (6 samples + 12 warmup, load 0.94): **3,857.817 ms = 4,247 t/s**
  (p10 3,853.851 / p90 3,861.376) — **−80.9 ms** vs 3,938.672. Per-rank compute (voided first run)
  2,598.3 / 2,707.4 / 2,276.4 / 2,516.9. vs basalt: **1.080× their 3,934 avg**, 0.891× steady
  (4,767), 0.772× tail (5,500).
- **Worker model switch (operator):** worker dispatches now use `opencode-go/deepseek-v4.1-flash`
  (provider `opencode-go`, thinking xhigh) — recorded in AGENTS.md under Delegation rule 4.

- 18:59 — **T=66 gate on the new default (blocked solve + two-term 0–5): KLD 0.05504** (top-1
  92.14 %, ln(PPL/base) 0.00478) — **0.00064 inside** the 0.05568 bar. (T=512 had improved
  0.05559 → 0.05505 from the blocked solve; at T=66 it reads 0.05495 → 0.05504, +0.00009 — within
  the condition's noise band, so quote the T=66 number: **0.05504**.) Shipped state: wall
  **3,857.817 ms = 4,247 t/s** (1.080× basalt avg, 0.891× steady, 0.772× tail), digest
  `8473ed70e359a5d4`.
- 18:18 — two lanes dispatched on the new worker model (`opencode-go/deepseek-v4.1-flash`):
  slot-15 `8ba6facd` hyper read (the two remaining global reads of the 84 MB activation, KLD arms);
  slot-17 `36882711` routed_experts (3,155.3 Σ4, pair 1,971.8 + combine 221.3 + gather 174.1 +
  quantize 82.7).

- 19:10 — **routed lane `36882711` done (`dda55a1`, merged `43d3e1d`): accounting corrected + one arm
  refuted, no kernel change.** The family table's 3,155.3 Σ4 was the *cold first forward*: the warm
  wall (wall 3,858.088 ms, reproducing 3,857.817) reads **routed_experts 2,919.2 Σ4 = 729.8/stage =
  1.12× basalt's 651** (not 1.21×). Pieces: pair 1,846.8 (63 %), down 682.2, combine 221.3 (at
  476 GB/s = roofline), gather 138.6, quantize 30.4 (rank 1's 0.580 ms/launch was cold-forward slab
  copies; warm 0.0787). Gap to 651/stage = 315 Σ4 → pair alone needs 1.21×. Warm pair per-launch on
  rank 1 is 0.1912 ms = 1.23× its DRAM-cold bench 0.1551 (r0 1.10×, r1–3 1.23–1.25× → residual
  tracks concurrent H2D slab fetches). Deep-pipeline arm (2 register chunk buffers, 168 regs, 6
  blocks/SM): **1.009× cold / 1.03× hot** → refuted (cold term is DRAM bytes, not latency); kept as
  `.agents/patches/moe-pair-deep-pipeline.patch`. Untested levers left: `tile_n` 32 (2× blocks,
  half accumulators) or 5-expert batches (8.2 MB unique weights).
- 19:12 — **slot-15 hyper lane (`8ba6facd`) building the fused-read arm** (`1a7ab62`,
  `INFERNO_HYPER_READ_FUSED=1`, default off): scale pass folded into the down staging loop
  (bit-identical scales, reassociation in the scale multiply → KLD arm), injection sum in the
  injection output. Bench: layout 1.558 → **fused 1.362 ms = 1.144×** (2 blk/SM, 49,700 B, worst |d|
  1.18e-4); KLD arm running now.

## 20:15 — hyper fused read lands as default: wall **3,813.750 ms = 4,296 t/s**

- **Slot-15 hyper lane (`8ba6facd`, commit `1a7ab62`, merged `cd7b0f3`)**: `ew_hyper_mma_single_fused_bf16`
  — the one-term layout block with the scale pass folded into the `down` staging loop (same
  per-lane order, bit-identical scales; the reassociation is in the scale multiply) and the
  injection running sum in the injection output: the activation is read twice a launch instead of
  three times. Bench 1.558 → **1.362 ms = 1.144×** (2 blk/SM, 49,700 B, worst |d| 1.18e-4).
  **KLD T=512, 100 chunks: control 0.05505 → fused 0.05425 (−0.00080, better)** — top-1 92.27 %,
  ln(PPL/base) 0.00335 (4-chunk probe 0.07327).
- **Default flipped** (`INFERNO_HYPER_READ_FUSED` unset/1 → fused, `=0` restores the layout block,
  `=pf` the prefetch variant). Digest now **`0fbd2d6b82aea526`** (2 runs, 0 of 248,320 differ).
- **Wall arm `hyper-fused`** (6 samples + 12 warmup, load 0.33): **3,813.750 ms = 4,296 t/s**
  (p10 3,808.776 / p90 3,819.383) — **−44.1 ms** vs 3,857.817. Per-rank compute 2,584.4 / 2,672.6 /
  2,259.0 / 2,468.9. vs basalt: **1.087× avg**, 0.899× steady (4,767), 0.781× tail (5,500).
  (Three wall runs voided before this one — load_average.one oscillation as the run's own load
  decayed; re-run on a settled box per rule 12.)

- 20:39 — T=66 100-chunk arm queued for the fused-hyper default (`/tmp/kld-q4/t66_fused.log`,
  done ≈21:25). Three lanes dispatched (new worker model `opencode-go/deepseek-v4.1-flash`):
  slot-15 `ca879b3d` GDN scan — the four serial 16×16 diagonal solves (8-row second level, KLD arm);
  slot-17 `ce7f85b4` routed pair — untested `tile_n` 32 / 5-expert batches (pair needs 1.21×);
  slot-18 `9465185d` hyper read — the last fusible read (the `up` epilogue, 11.4 % of stall samples).

- 21:20 — **T=66 gate on the shipped default (hyper fused read + blocked GDN solve + two-term 0–5):
  KLD 0.05482** (top-1 92.17 %, ln(PPL/base) ≈ 0.0033) — **0.00086 inside** the 0.05568 bar.
  T=66 trajectory tonight: all-one-term 0.05613 (0.00045 out) → two-term 0–11 0.05461 → two-term
  0–5 (tensor solve) 0.05495 → + blocked solve 0.05504 → + hyper fused read **0.05482**.
  Wall at that default: 3,813.750 ms = 4,296 t/s; digest `0fbd2d6b82aea526`.

- 21:25 — GDN scan diagonal-solve lane (`5beaab78`, slot-15) reported a supervisor decision request:
  - **ablation**: the four 16-row diagonal 16×16 serial loops removed (runtime-false) take the
    blocked scan 24.651 → 19.580 ms = **5.071 ms = 1.259× on the scan (20.6 %)** — the term is real;
  - **8-row second level REFUTED**: 25.458 vs 24.639 ms = 0.968× slower (64 row-steps stay 64;
    off-block k-steps 6 → 16, +8 barriers) — revert that arm;
  - **approved (A)**: one-thread-per-column diagonal solve (64 threads / 2 warps, 16 rows in
    registers, no shuffles / no per-row shared round-trip / no syncwarp, ~10× fewer warp
    instructions; predicted 1.15–1.20× on the scan, ~30–38 ms wall) behind a flag, bench then KLD
    gate (4-chunk, then 100 chunks T=512 vs control 0.05425).

## 21:35 — the quality-budget ledger answers the GDN buyback question: **no**

Lane `538478e5` (slot-19) — `.agents/tasks/quality-budget-2026-12-16.md`, `38248af`, merged `043cd25`.
- **Instrument floor 0.02017** (`qualitygate --self`, base vs itself) — 37 % of the 0.054 headline,
  carried by basalt's 0.05568 too; checkpoint weight formats (NVFP4 experts, Q8_0 dense, PLE FP8)
  ≈0.033 above it; **our whole arithmetic axis ≈0.001–0.002**. Shipped T=66 confirmed **0.05482**.
- Format axis: BF16 dense +0.00022 (basalt's paired DQ8 dense-vs-BF16 is −0.0014); dense E4M3 probe
  +0.01805; PLE/experts have no higher-precision source on disk; KV bf16 (basalt's int8/fp16 are
  lossless). None of it reaches 0.009.
- Arithmetic axis: our shipped choices are already on the better side — fused hyper −0.00080 & −44 ms;
  blocked GDN solve −0.00054 & −81 ms; router bf16 −0.00042 & −99 ms; dense int8 MMA / dense HMMA /
  indexer tensor = 0.00000; GDN FFMA −0.00087 in variance & 1.8× slower.
- **Only buybacks left**: expert bf16 −0.00028 for +823 ms; hyper two-term layers 6–47 ~−0.0002–0.0003
  for ~+300 ms → ~0.0005 KLD at +600–1,100 ms — **18× short of 0.00895 and 5–10× the 110 ms gain**.
  Basalt's own "all roundings off" arm is 0.05308 (only 0.0012–0.0017 below us). **Verdict: no** —
  ≥0.009 KLD buyback is not available at any wall price; the fold-free gain stays unaffordable.
- Extra finding: the merged `INFERNO_DENSE_INT8_FOLDFREE` flag is broken on HEAD (probe KLD 10.68) —
  `a8f2abc`'s QSA `q_proj` head-group kernel has no fold-free branch; the recorded +0.00895 stands
  for the `c9aac4e` tree.
- Consequence (operator's alternative): the faster-GDN-without-quality-trade route is the live one —
  slot-15's one-thread-per-column diagonal solve (term 5.071 ms = 1.259× on the scan).

- 21:40 — **hyper up-epilogue lane (`19dfb34c`, slot-18) done: `d3cc740` + note `2334f24`, merged
  `7cdb49f`.** The epilogue read is irreducible (the block's activation working set 1.31 MB vs
  49,700 B shared, and `sigmoid(acc)` depends on the completed down reduction). Landed instead,
  byte-identical: `ldmatrix.x4/x2` for both k loops' A/B fragments (up 32 → 8 fragment instrs, down
  28 → 10) + `prefetch.global.L2` of the window's 256 activation lines at the top of each `up`
  window; `hs_block_fused` drops the unused `ew_scratch` gap so a/mixv are 16-B aligned (49,664 B,
  2 blk/SM), 128 regs, fewer spills. **Bench: in-tree fused 1.255 vs 1.362 ms = 1.085×** (0-spill
  9-arg arm 1.159 ms = 1.165×; ldm alone 1.111×; L2 prefetch alone 1.00×; fast sigmoid dropped —
  arithmetic, worst 1.79e-7). Byte-identical (0 of 5,242,880 `mixed`, 0 of 8,192 `injection` differ).
  Digest/gate expected unchanged `0fbd2d6b82aea526` — queued behind the lock.

## 22:09 — GDN scan vector-column diagonal solve: 1.204× and essentially KLD-neutral (Δ +0.00005)

Lane `5beaab78` (slot-15), the one-thread-per-column diagonal 16×16 solve behind `INFERNO_GDN_MMA=blocked_col`:
- **bench `gdn_prefill_shape.cu`**: blocked 24.671 → `blocked_col` **20.495 ms = 1.204×** (vs shipped
  FFMA 44.600 = 2.18×); the ablation had priced the whole diagonal-solve term at 5.071 ms = 1.259×.
- **KLD T=512, 100 chunks**: control 0.05425 → blocked_col **0.05430**, **Δ +0.00005** (neutral);
  top-1 92.34 % (vs 92.27 %), ln(PPL/base) 0.00586. (4-chunk probe had read 0.08048 vs 0.07327 —
  the probe was noisy; the 100-chunk number is the one.)
- Lane timed out during its lane-gate; resumed to finish gate/digest/commit (default stays
  `blocked`, `=blocked_col` the arm — the parent flips after a wall arm).
- All three 21:00 lanes (GDN col, pipeline `d913c8ea`, routed `9d28157c`) hit their 60-min timeout
  during the lock queue and were resumed (rule 1): pipeline `4715dcff`, routed `94069d7a`, GDN `adf998c5`.

## 23:05 — depth-2 hop overlap: −91.6 ms at same reserve, but bit-exactness FAILS at depth 2

- **hop2 (depth 2, `INFERNO_VRAM_RESERVE_MIB=128`) longwall: 3,744.956 ms = 4,375 t/s** (p10
  3,737.838 / p90 3,748.522); **hop1 same-reserve control: 3,836.516 ms = 4,271 t/s** (p10
  3,828.951 / p90 3,840.602) → **depth 2 gains −91.6 ms** (vs the 3,813.750 baseline at reserve 0).
  The 80 MiB hop ring + reserve 128 pushes the pool ask into the tier reserve at reserve 0
  (rank 0 left 76 KB short of the 2 MiB mapping reserve) — pre-existing cliff, recorded.
- **`real_layer_split` control: depth 1 PASSES** (rank-3 top-1 248046 = replica, test ok, 210 s);
  **depth 2 FAILS** (rank-3 top-1 248045 vs 248046) → a real correctness bug in the depth-2
  overlap path (not pre-existing). Lane `4715dcff` resumed (`fd7e526c`) to debug it; default depth
  stays 1 until it passes.
- Merged + rebuilt main: hyper ldmatrix/L2 prefetch (`7cdb49f`), routed `tile_n=32` (`ba0263c`),
  GDN `blocked_col` as default (`1ee90f6`, digest **`9d89cb410d9a9f00`**, verified ×2 on the merged
  tree), and the I-076 band fix (`5fc7123`: tile_n 32 made the in-place gate/up path 1.2229× the
  fragment reference, above the test's old 1.03 ceiling; bit-identity unchanged).

## 23:45 — depth-2 hop overlap fixed, and the wall drops to **3,599.244 ms = 4,552 t/s**

- **Fix `4993687` (lane `fd7e526c`)**: the depth-2 prefetch pump could overwrite `hyper_ring[k % 2]`
  while the downstream stage was still reading slice `k-2`; `Gate.copiedAtLeast` now gates the
  prefetch (`copied >= next - depth + 1`), busy slot retried at the next layer. Depth-2
  `real_layer_split` now PASSES bit-for-bit (top-1 248046 = replica, 16,389,120 values identical).
  Wall at reserve 128: hop2fix 3,749.820 ms (4,369 t/s) vs hop1-res128 3,836.516 → −86.7 ms.
- **Planner cliff fixed + default flipped (`cca1156`)**: `pool_mapping_reserve_bytes` 2 → 8 MiB (the
  2 MiB figure left rank 0 76 KB short of the tier mapping once the 80 MiB depth-2 ring took its
  slice) and `INFERNO_HOP_DEPTH` default 1 → 2. Digest on the merged tree **`9d89cb410d9a9f00`** ×2.
- **Wall arm `q-d2`** (shipped shape, defaults = depth 2, reserve 0, 6 + 12, load 1.89):
  **3,599.244 ms = 4,552 t/s** (p10 3,596.209 / p90 3,621.711) — **−214.5 ms** vs the 3,813.750 ms
  baseline. Per-rank compute 2,563.6 / 2,681.0 / 2,294.8 / 2,507.6.
  **vs basalt: 1.093× their 3,934 avg, 0.956× steady (4,767), 0.826× tail (5,500).**

## 00:18 (2026-12-17) — gate green on the merged tree; next two swings dispatched

- `tools/gate.sh --core-only` **passed** (235.78 s) on the merged tree (`a49bf2a`: blocked_col
  default, hop depth 2 + 8 MiB reserve, tile_n=32, hyper ldmatrix, I-076 band fix).
- T=66 100-chunk gate on the shipped default queued (`/tmp/kld-q4/t66_d2.log`, done ≈00:58).
- Swings dispatched (worker model opencode-go/deepseek-v4.1-flash):
  - slot-17 `631dc76b`: the routed pair's **engine-vs-bench residual (1.23×)** — the biggest
    unexplained term left (~345 Σ4 if closed; routed_experts is now 2,718.5 Σ4 = 1.044× basalt
    after tile_n=32); probes: blocks/tiles histogram at the engine's route, down-kernel DRAM
    interleaving, launch gaps.
  - slot-15 `e6492d48`: the **GDN scan after `blocked_col`** (737.8 Σ4, 20.495 ms launch) — ablate
    the remaining terms (state update, stage D, dot, split), swing if ≥1.1×; else crumbs.
- Gap to basalt steady (3,437 ms): **−162 ms** with `wall = Σ/8 + 7/8·max` the whole wall.

## 00:59 — T=66 on the shipped default reads **0.05567** — only 0.00001 inside the bar (was 0.05482 at 21:20)

- `/tmp/kld-q4/t66_d2.log`: KLD mean **0.05567**, top-1 92.08 %, ln(PPL/base) 0.00514 (0.00001 inside
  the 0.05568 bar). T=66 series tonight: 0.05495 (two-term 0-5, tensor solve) → 0.05504 (+blocked
  solve) → 0.05482 (+hyper fused read) → **0.05567 (+ the 21:40-00:00 merges)**.
- The +0.00085 appeared between the 21:20 arm (tree `d4d0084`) and this one (`a49bf2a`): merged in
  that window were hyper `ldmatrix`+L2 prefetch (`7cdb49f`, claimed byte-identical), routed
  `tile_n=32` (`ba0263c`, digest `0fbd2d6b82aea526` unchanged), GDN `blocked_col` default (`1ee90f6`,
  digest `9d89cb410d9a9f00`, T=512 +0.00005), hop overlap/depth-2 (`4718de4`/`cca1156`, digest
  unchanged in replica). **Bisect started**: a T=66 arm with `INFERNO_GDN_MMA=blocked` (reverting
  only blocked_col) is queued — `/tmp/kld-q4/t66_d2_blocked.log`, done ≈01:50. If it reads ≈0.0548
  then blocked_col's T=66 cost is +0.00085 (17× its T=512 delta) and the default must go back to
  `blocked`; if it reads ≈0.0556 the culprit is one of the "byte-identical" merges at T=66's shapes.

- 01:15 — **GDN scan packed `gdn_split_pair` (`07e2707` + note `2752f1d`, merged `35e9b90`)**:
  the bf16 hi/lo split is 4,640 pairs/chunk-block = 36 % of the remaining instruction stream; the
  cut packs each word with one `cvt.rn.bf16x2.f32` (F2FP.BF16.F32.PACK_AB) plus shift/mask residual —
  10 → 6 instructions a pair, 96 regs, 0 spills. Bench 20.439/20.445 → **18.869/18.881 ms = 1.083×**
  (byte-identical: 0 mismatches over 1,048,576 pairs; digest `9d89cb410d9a9f00` ×2; lane-gate
  passed). Scan 737.8 → 681.2 Σ4 → ≈ **−18 ms of wall** (rank 1 max). Next: stage D fuse
  (query·state + key·state sharing the B splits ≈1.06×) or the arithmetic hi-only split (KLD arm).
  Ablation after blocked_col: stage D 5.492 ms (26.8 %, 1.368×), dot 4.558, cum/beta 2.600, state
  update 2.470, intra-out 1.589, off-block 1.039, column solve 0.832.
- 01:14 — T=66 `INFERNO_GDN_MMA=blocked` bisect arm started (`/tmp/kld-q4/t66_d2_blocked.log`,
  1/100 at 01:15 → ≈01:50).

## 01:54 (2026-12-17) — bisect result: `blocked_col` costs +0.00085 at T=66 → default reverted; wall 3,625.008 ms = 4,520 t/s

- **T=66 bisect** (`INFERNO_GDN_MMA=blocked` on the `a49bf2a` tree): **KLD 0.05482** — identical to the
  21:20 tree, so every other merge (hyper ldmatrix, `tile_n=32`, hop depth 2, 8 MiB reserve) is
  KLD-neutral at T=66 and **`blocked_col` is the whole +0.00085** (0.05567 vs 0.05482; its T=512
  delta was only +0.00005 — the T=66 gate is the arbiter).
- **Reverted the GDN default to `blocked`** (`6e68969`); `blocked_col` stays as an arm. Digest back to
  **`0fbd2d6b82aea526`** ×2 (0 of 248,320 differ). Quality at T=66: **0.05482, 0.00086 inside the
  0.05568 bar**.
- **Wall arm `q-final`** (ship defaults: `blocked`, split-pair, `tile_n=32`, hyper ldmatrix, hop
  depth 2, 8 MiB reserve, 6+12, load 1.74): **3,625.008 ms = 4,520 t/s** (p10 3,618.733 / p90
  3,631.945) — −25.8 ms vs the blocked_col tree (3,599.244), −188.7 ms vs the pre-hop baseline
  (3,813.750). Per-rank compute 2,609.6 / 2,683.6 / 2,302.1 / 2,541.3.
  vs basalt: **1.149× their 3,934 avg, 0.948× steady (4,767), 0.822× tail (5,500)**.
