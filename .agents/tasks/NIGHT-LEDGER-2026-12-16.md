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
