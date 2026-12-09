# The split's residency map: why `12/12/12/12` is the optimum, and what the cliff is made of

Lane, 2026-12-09, on `main` at `7837ac5` (the boundary branch merged), chunk 16,384, walk
`INFERNO_MICRO_BATCH=2048` (8 slices), `INFERNO_HOP_DEPTH=1`, four-card layer split, one engine
process, every run under `tools/gpu-lock.sh`, 6 samples and **warm-up 12** so each row is quotable,
`buff/cache` 58.6–60.2 GB of 62.6 GB across the session, box settled (load average 0.6–1.4 at each
arm's start), no build during a run.

**Instrument.** `INFERNO_SPLIT_RANGES` now takes the operator's boundaries (`a,b,c`, basalt's
`--layer-split` spelling) beside the two named tables, so a sweep names the ranges it swept instead
of adding an enum variant per arm. Unset is still `even`, and nothing about the default moved.

**Metric: the slowest stage, not the mean.** `perfbench` prints every rank's own
`forward / moe / hop (move, wait) / compute / cold fetches` per sample; the rows below are the median
of 18 samples (12 warm-ups are excluded from the counters' first read, so a row is the steady state).

---

## 1. The table

| arm | ranges | wall ms | t/s | vs even | slowest stage (compute) | cold fetches r0/r1/r2/r3 |
|---|---|---:|---:|---:|---|---|
| **control** | **12/12/12/12** | **7,698.333** | **2,128** | — | **rank 2, 5,606.9 ms** | 0 / 1,037 / 2,748 / 0 |
| C | 12/11/12/13 | 7,699.084 | 2,128 | +0.01 % | rank 3, 5,819.2 ms | 0 / 0 / 2,085 / 1,293 |
| D (`balanced`) | 12/12/11/13 | 7,726.682 | 2,120 | +0.37 % | rank 3, 5,817.1 ms | 0 / 1,037 / 933 / 1,293 |
| A | 11/12/12/13 | 7,821.473 | 2,095 | +1.6 % | rank 3, 5,811.1 ms | 0 / 834 / 2,085 / 1,293 |
| B | 13/11/12/12 | 7,867.873 | 2,082 | +2.2 % | rank 0, 5,652.4 ms | 0 / 0 / 2,748 / 0 |
| F | 13/12/11/12 | 7,872.866 | 2,081 | +2.3 % | rank 0, 5,666.8 ms | 0 / 1,143 / 1,055 / 0 |
| E (dev, unquotable) | 13/12/12/11 | ~7,875 | 2,080 | +2.3 % | rank 0, 5,666 ms | 0 / 1,143 / 2,802 / 0 |
| **basalt's** | **9/12/14/13** | **20,436.950** | **802** | **+165 %** | rank 2, 18,507.4 ms | 0 / 0 / 36,361 / 1,293 |

**Nothing beats the control, so nothing lands.** E was measured twice: the first run (warm-up 12)
aborted with `loaded: forward: stage_timeout` on all four ranks in its first forward, the second
(warm-up 1, 6 samples) completed and was voided by the load-average fingerprint — its row is
directional and marked unquotable. The abort did not reproduce; see §5.

## 2. The control's per-rank decomposition (the numbers the next lane needs)

| rank | layers | pool slabs | resident (480 hot + pool) | cold fetches/forward | compute ms | moe ms | hop ms (move / wait) | forward ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 12 | 4,256 | 4,736 | 0 | 5,382.1 | 3,010.9 | 123.3 (0.0 / 123.3) | 5,505.8 |
| 1 | 12 | 4,350 | 4,830 | 1,037 | 5,068.1 | 3,155.7 | 1,132.6 (94.1 / 1,038.6) | 6,201.2 |
| 2 | 12 | 4,350 | 4,830 | 2,748 | **5,606.9** | **3,753.5** | 1,389.7 (94.1 / 1,295.6) | 6,997.4 |
| 3 | 12 | 4,086 | 4,566 | 0 | 4,871.9 | 2,984.4 | 2,803.4 (94.2 / 2,709.2) | **7,677.5** |

`wall = rank 3's forward = 4,871.9 compute + 2,803.4 hop`, and **2,709.2 ms of that hop is waiting
for rank 2**. That is the 35.8 % term the brief names, reproduced on this tree to within 2 %
(2,709.2 against the census's 2,758).

## 3. What the cliff is made of

Two numbers per rank decide everything, and both are printed at load:

* **Residency** = 480 hot slabs in the arena (`placement.hot_slab_preferred`) + the fetch pool
  (`placement.poolSlabsFor`: the free VRAM beside this rank's arena / 2,768,896 B). It is
  **4,566–4,830 slabs of the 6,144 a rank owns**. The pool is a persistent cache, so a fetched slab
  is only fetched *again* if the walk evicts it.
* **Working set** = the distinct expert slabs a rank routes over the whole 16,384-token chunk. It is
  not printed; the fetches are, and `working set ≈ pool + fetches/forward` because a slab that fits
  is fetched once and never again.

| rank range | pool | fetches/forward | working set (pool + fetches) | over residency by |
|---|---:|---:|---:|---:|
| rank 0 `[0,12)` | 4,256 | 0 | ≤ 4,256 | — |
| rank 0 `[0,13)` | 4,218 | 0 | ≤ 4,218 | — |
| rank 1 `[12,24)` | 4,350 | 1,037 | ~5,387 | 557 |
| rank 1 `[12,23)` | 4,397 | 0 | ≤ 4,397 | — |
| rank 1 `[13,25)` | 4,350 | 1,143 | ~5,493 | 663 |
| rank 2 `[24,36)` | 4,350 | **2,748** | **~7,098** | **2,268** |
| rank 2 `[23,35)` | 4,350 | 2,085 | ~6,435 | 1,605 |
| rank 2 `[24,35)` | 4,397 | 933 | ~5,330 | 500 |
| rank 2 `[25,36)` | 4,387 | 1,055 | ~5,442 | 575 |
| rank 3 `[36,48)` | 4,086 | 0 | ≤ 4,086 | — |
| rank 3 `[35,48)` | 4,038 | 1,293 | ~5,331 | 1,293 |
| rank 3 `[37,48)` | 4,122 | 0 | ≤ 4,122 | — |

Four things fall out of that table, and each one is a rule the next lane can use:

1. **One layer's identity is worth up to 1,815 fetches, and a fetch costs ~0.3 ms of moe.** Adding
   layer 35 to rank 2's range takes it from 933 to 2,748 fetches/forward and its moe from 3,209.8 to
   3,753.5 ms; adding layer 23 takes it to 2,085. That is the "cliff, not a slope": the count moves
   one layer and the residency term moves by a third.
2. **A 13-layer stage is over its pool wherever you put it.** Rank 3 at 13 layers needs ~5,331 slabs
   against 4,038 available (1,293 fetches); rank 0 at 13 is still *inside* its pool (≤4,218) because
   the early layers route the narrowest set on the machine — so the asymmetry is real but it is an
   asymmetry of *routing width by depth*, not of fixed work.
3. **A 14-layer stage does not merely pay more, it thrashes.** basalt's `9/12/14/13` gives rank 2
   fourteen layers and its working set (≈40,636 measured as fetches + pool) is 8.5× its residency:
   36,361 fetches and 16,780.8 ms of moe in a 20,437 ms forward. A competitor's tuned split is
   2.65× worse than the even table **on this machine**, and the reason is not the split's arithmetic
   but the fact that their asymmetry puts the extra layer on the stage that was already the widest.
4. **Equal layers is not equal cost, and the difference is fixed work.** The control's four stages,
   all twelve layers and all three indexed: compute 5,382.1 / 5,068.1 / 5,606.9 / 4,871.9 ms — 15 %
   apart — and pool 4,256 / 4,350 / 4,350 / 4,086. Rank 0's arena is 24 slabs larger than ranks 1–2
   (65.7 MB) yet its pool is 94 slabs smaller: it holds back ~194 MB more before the pool is measured,
   which the log does not break out (`loaded: fetch pool sees ...` is after every per-rank allocation),
   so those two numbers are stated rather than attributed. Rank 3's arena is 728.3 MB larger because it
   owns `lm_head` (635.7 MB of e4m3 plus scales) — so the last stage, the one whose compute lands on
   the wall 1 : 1, is the stage with the **least** room for experts on the whole machine.

## 4. Why the balance direction that looks right is wrong

The pipeline is not overlapped: at `hop depth 1` a slice's residual is one buffer, so slice *k*
moves through the stages in lockstep and the wall is the last stage's own `compute + inherited wait`.
Two consequences, both measured:

* **Lowering the peak stage's compute does not lower the wall when the peak moves downstream.**
  C, D, A, E all take a layer off rank 2 (peak 5,606.9) and give it to rank 3: the peak becomes
  rank 3's own compute (5,811–5,819) and the wall is flat-to-worse (7,699 / 7,727 / 7,822 / ~7,875).
* **Making the last stage cheaper does not lower it either**, because its wait grows by more than
  its compute falls: E gives rank 3 eleven layers (compute 4,566, the cheapest last stage measured)
  and its wait goes 2,709 → 3,215 ms as the upstream stages widen. The wall moves *up* 2.3 %.
* **Slowing the head stage hurts twice**: B and F put the thirteenth layer on rank 0 (compute
  5,652/5,667), and every downstream stage's wait grows — rank 3's wait 2,709 → 2,865/2,874 ms — for
  a wall 2.2–2.3 % worse even though rank 0's *own* compute rose only 5 %.

The even table wins because it is the only table where the last stage — the one whose compute is on
the critical path unconditionally — is also the *cheapest* stage, and that happens because twelve
layers is exactly what its 4,086-slab pool can hold.

## 5. The one open hazard

The first E run aborted in its first forward: all four ranks reported `loaded: forward:
stage_timeout`, `inferno_model_forward_loaded: Kernel`, and the walk panicked in
`perfbench.rs:583` (`a rank thread panicked`). It **did not reproduce** on a second run of the same
arm on the same binary, and no other arm hit it in 9 runs. The gate's rendezvous timeout is 30 s
(`collective.zig`) against slices that are ~1 s warm and a few seconds cold, so this is not a
slow-cold-start artefact — it looks like a lost publish or a rank-thread stall, i.e. the hazard class
`real_determinism` was written for. Log: `/tmp/split-e13-12-12-11.log` (uncommitted).
