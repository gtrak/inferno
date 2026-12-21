# W17-DRAFTLOOP prediction (written before the lock, rule 14)

Trunk: aa031cb (lane/w17-draftloop). Parent brief says the draft term of a
served round is "2.81 ms/round at 1.875 drafts = 1.50 ms a draft step" against a
1.13 ms standalone pass, and asks for ~0.27-0.37 ms/pass of exposed overhead
(~0.38 ms/round on B).

## Accounting from the recorded served counters (stated before measuring)

The recorded W15-SERVED / W16-SERVED2 counter fits are:
D(k) = 0.70 + 1.13 k ms for the draft counter of a k-draft round (W15-SERVED
k=1 1.82-1.83, k=2 2.95-2.96, k=3 4.09-4.15, k=4 5.23, k=8 9.72-9.75), where a
k-draft round runs `k + 1` module passes (one `draft_advance` + k `draft_step`)
and k bands. D(k) is therefore `advance(0.70) + k * step(1.13)`; it is NOT
`k * 1.50`. B adaptive's 2.81 ms/round = 0.70 + 1.875*1.13 = 2.82 (23 module
passes + 15 bands over 8 rounds).

Prediction for the served-like measurement (`mtp_measure`, prompt B, fresh
process per arm, fixed k and adaptive):

* fixed k=1: draft/round 1.82-1.88 ms; fixed k=2: 2.93-3.00 ms; delta k=1->2
  = one module pass + one band = 1.10-1.15 ms.
* per pass: module GPU g = 0.69 +/- 0.04 ms, band b = 0.43 +/- 0.03 ms,
  step wall g+b = 1.12 +/- 0.05 ms; advance wall g = 0.69 +/- 0.04 ms.
* exposed host per round (R - draft - verify) = 0.10-0.15 ms, not 0.27-0.37 ms
  per pass. The 1.50 figure comes from dividing D by the mean draft depth
  (1.875) while the round pays depth+1 module passes.
* module host issue: ~0.35-0.40 ms (hidden inside g), of which the blocking
  uploads (`loadEmbeddingBf16`, `upstream positions`) contribute ~0.08-0.10 ms
  of waits; band: ~0.38 ms lm_head q8 GEMV (99 % of the 427 GB/s roofline)
  + ~0.05 ms barrier2/launch/reduce.

## Falsifiable prediction for the kernel-audit profile

* Tail module pass: ~40-55 launches; per-kernel recorded device sum ~0.62-0.69
  ms; host launch sum ~0.35-0.40 ms.
* Largest family expected by device time: `ple_project_bf16_qsplit` (62.9 MB
  q_proj) ~0.17-0.25 ms; then FP8 grouped draft MoE (gate/up + down, 49.2 MB)
  ~0.14-0.19 ms; three hyperMix blocks (39.3 MB `ew_hyper_down/up_bf16`) ~0.12
  ms total; `ple_project_bf16_rows` (o_proj 31.5 MB) ~0.08-0.12 ms; the two
  front dense BF16 rows (26.2 MB `moe_dense_f32_gemm_row*`) ~0.06-0.08 ms.
* Largest reducible bit-identical item if the audit confirms the projection
  kernels are below ~350 GB/s: the one-row BF16 column-dot body
  (`ple_project_body` in `ple.cu`, shared by `ple_project_bf16_qsplit` and
  `ple_project_bf16_rows`) issues one scalar bf16 weight load and one f32
  activation load per lane per iteration, serial fma, no unroll; unrolling
  the load issue (same per-lane `i = lane, lane+32, ...` fma order) and
  staging x in shared memory (same values) should lift its bandwidth. Also
  the advance's final mixer + cast outputs are dead (skippable, ~0.03-0.04
  ms/round at 13.1 MB).
* Predicted ceiling of the bit-identical draft work: module roofline 230 MB /
  427 GB/s = 0.54 ms/pass (vs 0.69 measured) + band 0.381 ms/step -> a draft
  round for the B trace cannot go below ~2.27 ms (0.54*2.875 + 0.381*1.875),
  i.e. at most ~0.54 ms/round of draft slack exists at 100 % roofline. The
  realistic unroll/staging item is predicted to return 0.10-0.25 ms/round on B
  (B ~98.4 -> 98.8-99.3 t/s), NOT crossing 100 on its own. A larger result
  would require the audit to find a band or module term the fit did not name.

## Plan

1. Build clean trunk + run `mtp_measure` B fixed k=1, k=2 (and A k=2) in one
   lock session; derive D(k), g, b, exposed host. One instrumented build (not
   committed) with `kernel_audit.beginStep(1)`/`endStep` around the tail module
   in `loaded.draftStep` and `INFERNO_KERNEL_AUDIT=1`/`_HOST=1` gives the
   per-family device and per-launch host table of a module pass in the
   served-like loop.
2. Attack the largest bit-identical item the audit confirms, gate it
   (digest, 64-step ids, mtp_verify guard bands, kernel bit-identity tests,
   zig build test-cpu, host lib), then run paired mtp_measure control-vs-arm
   (fixed k=1/k=2 and adaptive) for ΔR and Δdraft/round, plus the served
   projection.
