# The walk depth on today's tree: walk 2,048 (N=8) wins 12.0 %, walk 1,024 (N=16) loses to it

Measured 2026-12-15 13:58-14:35 on `2ca4a09` (the shipped default: hyper single-term
`ef5e0e2`, router bf16, MoE token fragment). One engine at a time through
`tools/gpu-lock.sh`, 6 samples + 12 warm-up, `INFERNO_EVICT_POLICY=mass`,
`INFERNO_LAYER_COST=1`, chunk 16,384, context 262,144, timed chunk at past 49,152,
four-card layer-split `17/11/9/11`.

Shape: `walk = INFERNO_MICRO_BATCH`, `N = chunk / walk`. **`INFERNO_MICRO_BATCH` unset means
walk = chunk = N=1**, so the 4,096 the record quotes is a harness pin and not a code default:
`microBatchRequest` (`core/src/weights/shard.zig`) returns 0 when unset. Nothing was flipped.

## The three arms and the control

| N | walk | wall median | p10 / p90 | t/s | vs control | Σ compute | max (rank 0) | readback Σ | cold fetches | arena | pool r0..r3 |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 4,096 | **5,462.556** | 5,461.592 / 5,469.127 | 2,999 | — | 10,271.5 | 3,646.6 | 6,422.3 | 470 | 1,738,166,272 B | 3,177 / 3,716 / 4,011 / 3,453 |
| 8 | 2,048 | **4,805.787** | 4,805.362 / 4,806.145 | **3,409** | **−656.769 ms = −12.02 %** | 10,946.3 | 3,762.9 | 6,961.5 | 222 | 919,597,056 B | 3,473 / 4,011 / 4,307 / 3,748 |
| 16 | 1,024 | **4,993.635** | 4,991.314 / 4,996.810 | 3,281 | −468.921 ms = −8.59 % | 13,216.8 | 4,304.2 | 8,401.7 | 147 | 510,312,448 B | 3,620 / 4,160 / 4,455 / 3,896 |

`buff/cache` and load at each start: control re-run 58,557 MB, load 2.27 2.41 2.30;
walk 2,048 55,768 MB, load 1.02 1.41 1.56; walk 1,024 58,615 MB, load 2.24 2.25 1.95.
Arena is 401,408 B/token at every walk and one pool slab is 2,770,282 B on rank 0, so halving the
walk grows every rank's pool by **+296 slabs** (N=8) and **+443** (N=16) — the whole residency
hypothesis, priced.

**The control reproduces.** Re-run on the same binary as the arms: 5,462.556 ms against the
record's 5,465.994 (`ef5e0e2`) = **−0.06 %**, inside rule 16's 1 %. A third independent 4,096
run in the same window (ledger) reads 5,469.292. The binary was relinked at 13:58:32, one second
before the first arm, by the GDN lane's build; all three arms and the control re-run ran on the
same artifact (sha256 `473f5bee…`), and every perfbench ledger row is `outcome=reported`.

## Per-rank detail

| rank | arm | forward | compute | hop wait | cold fetches | fetch GB | exposed |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | N=4 | 3,717.4 | 3,646.6 | 70.6 | 45 | 0.124 | 0.1 |
| 0 | N=8 | 3,845.6 | 3,762.9 | 82.6 | 37 | 0.102 | 0.0 |
| 0 | N=16 | 4,393.1 | 4,304.2 | 88.8 | 35 | 0.097 | 0.5 |
| 1 | N=4 | 4,322.1 | 2,335.7 | 1,892.7 | 241 | 0.666 | 0.5 |
| 1 | N=8 | 4,169.8 | 2,510.4 | 1,565.2 | 96 | 0.265 | 0.1 |
| 1 | N=16 | 4,596.1 | 3,109.9 | 1,392.3 | 72 | 0.199 | 0.4 |
| 2 | N=4 | 4,826.7 | 1,935.0 | 2,799.6 | 0 | 0.000 | 0.0 |
| 2 | N=8 | 4,451.2 | 2,144.2 | 2,213.0 | 0 | 0.000 | 0.0 |
| 2 | N=16 | 4,772.9 | 2,742.4 | 1,936.5 | 0 | 0.000 | 0.0 |
| 3 | N=4 | 5,438.1 | 2,354.2 | 2,990.8 | 184 | 0.509 | 0.2 |
| 3 | N=8 | 4,783.0 | 2,528.7 | 2,160.4 | 89 | 0.246 | 0.3 |
| 3 | N=16 | 4,971.6 | 3,060.2 | 1,819.5 | 40 | 0.111 | 0.9 |

Hop wait falls exactly as the staircase predicts (rank 2: 2,799.6 → 2,213.0 → 1,936.5) — that
half of the model is confirmed. Ranks 1 and 3 stop improving at N=16 because **their own compute
has overtaken the staircase** (rank 1 compute 3,109.9 against a forward of 4,596.1).

## Diagnosis: the model's promise is right, and its terms are not constant

The model is `wall = Σ/N + (N−1)/N·max`. Evaluated on **each arm's own** Σ and max it is
accurate to 2.7-3.0 % (residual +159.7 / +145.0 / +132.3 ms, and the residual *shrinks* with N),
so the model is not what failed. What failed is that Σ and max are functions of N:

| N | Σ/N + (N−1)/N·max (own terms) | measured | residual |
|---:|---:|---:|---:|
| 4 | 5,302.9 | 5,462.6 | +159.7 |
| 8 | 4,660.8 | 4,805.8 | +145.0 |
| 16 | 4,861.3 | 4,993.6 | +132.3 |

**N=8.** Depth alone — the control's Σ and max carried into `N=8` — is worth **−828.2 ms**
(4,474.7 against 5,302.9). Measured −656.8 ms. The 171 ms given back is Σ growth
(674.8 ms ÷ 8 = **84.4**) plus rank 0's growth (116.3 × 7/8 = **101.8**), less 14.7 ms the
residual improved. **Σ did not stay 10,278: it grew 6.6 %.**

**N=16.** Depth alone on N=8's terms is worth −449.0 ms (4,211.8 against 4,660.8). Measured
**+187.8 ms — a loss.** The 636 ms of drag is Σ growth (2,270.5 ÷ 16 = **141.9**) plus max growth
(541.3 × 15/16 = **507.5**), less 12.7 ms of residual. Rank 0's own compute rose 18 % over the
control: **the walk is now priced by `max`, and `max` is going the wrong way faster than `Σ/N`
comes down.**

**Where Σ goes: the MoE route readback, which is a per-slice host round trip.**

| N | rank 0 readback | copies | per copy | per layer | Σ readback | share of Σ |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2,291.3 ms | 68 | 33.7 ms | 134.8 ms | 6,422.3 | 62.5 % |
| 8 | 2,410.1 ms | 136 | 17.7 ms | 141.8 ms | 6,961.5 | 63.6 % |
| 16 | 2,846.7 ms | 272 | 10.5 ms | 167.5 ms | 8,401.7 | 63.6 % |

Halving the slice halves the rows but only halves the stall once: fitting `cost = a + b·rows` to
rank 0 gives **a ≈ 1.7 ms fixed + 7.8 µs/row**, so `Σ_readback ≈ (layers × N) × a + const` and every
doubling of N adds roughly `384 slice-steps × a` under the averaging term while the row term stays
put. **Of the +2,945.3 ms of Σ at N=16, +1,979.4 (67 %) is route readback.** The remaining
+965.9 ms is real small-M inefficiency in the arithmetic, visible in rank 0's per-layer split:
`moe work 148.3 → 233.4 ms` (**+57 %**) and `attn 907.7 → 1,054.6 ms` (**+16 %**) from N=4 to
N=16, while `rest` falls 221.7 → 55.2 ms.

**The residency side of the hypothesis is confirmed and it does not matter.** Halving the walk
frees 819 MB of arena per rank, the pool grows +296/+295/+296/+295 slabs, and cold fetches fall
**470 → 222 → 147** with the exposed time staying at or below 0.9 ms per rank and the PCIe volume
at 0.51 GB through the wall rank. The fetch is already ~0 exposed at N=4, so a walk that buys
residency is buying a term that was worth nothing on this tree — consistent with the 06:00
supply work, and the reason the old 262 k curve (walk 1,024 = 535 t/s) does not reproduce here.

## What this means

1. **Day's optimum is walk 2,048, N=8: 4,805.787 ms = 3,409 t/s, −12.0 % on the shipped shape.**
   Not flipped — the walk is decision authority's (see the brief's "do not flip the default").
2. **Walk 1,024 is behind walk 2,048 by 187.8 ms (+3.9 %)** and behind it on every rank's compute.
   Deeper slicing has passed its knee on today's tree; the old curved shape ("4,096 is the peak")
   was wrong about where the peak is, not about there being one.
3. **The binding term is now rank 0's `max`, and 63 % of every rank's compute is the MoE route
   readback.** That is where a further walk-shaped gain would have to come from: the readback is a
   per-slice host barrier (`issue-125-kill-per-token-barrier`, `issue-109-de-expose-the-fetch`,
   `host thread: ... 3 copy + 33,685 wait`), and at N=8 the engine spends 6,961.5 ms — 64 % of Σ —
   waiting for host route readbacks that are already off the critical path in principle.
4. **Prediction for the next arm, written before running it — arithmetic on the readback fit, not a
   measurement.** The readback has ~1.7 ms of fixed cost per copy on each of the 48 layer-slices
   per slice, so the fixed part of Σ costs 192×1.7 = 326 ms at N=4, 653 at N=8 and 1,306 at N=16,
   and the same per rank on `max`. Removing it (pipelining the readback behind the slice instead of
   blocking on it) leaves Σ 9,945 / 10,293 / 11,911 and max 3,531 / 3,532 / 3,842, i.e. walls of
   **5,134 / 4,523 / 4,478 ms** — at which point walk 1,024 edges walk 2,048 again and the knee has
   moved from N=8 back toward N=16. So the walk question should be re-asked *after* the readback,
   not before, and the falsifiable claim for that arm is that walk 1,024 becomes the better of the
   two by less than 2 % (4,478 against 4,523) rather than losing by 3.9 % as it does today.

## Gate (first deliverable): NOT green — one new core red

`tools/gpu-lock.sh bash tools/gate.sh` on `ef5e0e2` (13:49, wall 222.6 s of build+test,
`buff/cache` 55 GB, load 1.0) stops at `zig build test`:

```
error: 'kernels.elementwise.test.the MMA prefill block tracks the fused hyper-connection
       to the split bound' failed:   silu_mul ... hc mma mixed     scaled 4.614e-4  abs 4.288e-4
       ref 9.293e-1  12/81920
Build Summary: 30/34 steps succeeded; 1 failed; 378/397 tests passed; 18 skipped; 1 failed
```

`mma_tolerance` is `1.0e-4` (`core/src/kernels/elementwise.zig`). The same test printed
`hc mma mixed scaled 1.321e-5` in the 13:05 gate on the pre-flip tree, so this is the flip and
not a pre-existing red: `hyperMmaSingleEnabled` returns true when the variable is unset, so the
test's `.mma` form now binds the one-term block against the two-term block's split bound. The
gate stopped at the core step, so **the Rust side, including the pre-existing
`real_layers.rs:1373` red, never ran in this gate** — the flip is not certified end to end.
No gate line was committed.
