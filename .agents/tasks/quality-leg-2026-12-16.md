# Quality leg 2026-12-16: expert bf16 + per-layer hyper two-term buy back 0.00058 at ~+120 ms

All arms 100 chunks, `--kld-t 512`, `qualitygate` against basalt's T=66 bar 0.05568 (T=512 reads
~0.0009 low on this tree; the shipped ctl reads 0.05522 here).

| arm | KLD mean | top-1 | ln(PPL/base) | Δ vs ctl |
|---|---:|---:|---:|---:|
| ctl (shipped defaults) | 0.05522 | 92.20 % | 0.00376 | — |
| `INFERNO_EXPERT_MMA=bf16` | **0.05494** | 92.29 % | 0.00506 | **−0.00028** |
| + `INFERNO_HYPER_SINGLE_TWO_TERM=0..11` | **0.05464** | **92.43 %** | — | **−0.00058** |

The per-layer price is NOT uniform: layers 0–11 (12 of 48) carry **−0.00030 of the 0.00066** the full
hyper two-term revert buys (`INFERNO_HYPER_SINGLE=0`, sweep arm 0.05456) — 45 % of the margin for
25 % of the layers and 25 % of the +431 ms wall. The early layers are the expensive ones.

## The knob

`INFERNO_HYPER_SINGLE_TWO_TERM=<layer>[,<layer>…]` (`core/src/model/exec.zig`
`hyperSingleForLayer`, `core/src/kernels/elementwise.zig` `launchHyperMixMmaForm`): the named layers
(0..47, both their reads) run the two-term `ew_hyper_mma_bf16`; everything else runs the shipped
one-term block. `INFERNO_HYPER_SINGLE=0` still reverts every layer. Defaults unchanged (all one-term
unless the list is set), so the shipped forward and digest `58d29f013e3f87df` are untouched when the
var is unset.

## What it costs and what to confirm

Wall price (to measure in one arm): ~+12 ms for expert bf16 (wall wash 0.3 % at the earlier rung) +
~108 ms for 12 hyper layer reads (431 ms × 12/48) = **≈ +120 ms → ~4,190 ms ≈ 3,910 t/s** before
the perf leg's wins, against a quality number **0.00013 inside the bar at T=512** (≈ 0.05555 at T=66
vs 0.05568).

Open: (a) a wall arm of `INFERNO_EXPERT_MMA=bf16 INFERNO_HYPER_SINGLE_TWO_TERM=0,1,…,11`; (b) a
narrower arm (layers 0–5) to see whether fewer than 12 layers still clear the bar; (c) the T=66
100-chunk gate on the final tree; (d) no default flipped yet — both are env-only until the wall arm
confirms the price.
