# I-077 — W4A4 moves the first id 279 → 72,905. Is that the price of 4-bit activations, or a defect?

## The measurement that forces this
With `INFERNO_GROUPED_PREFILL=1` (I-076 step 3), the forward is finite but prompt A's first id moves **279 → 72,905**. The grouped path is
**W4A4** — activations quantised to FP4 per 16-element block — while the GEMV path keeps them f32. I-073 measured the kernel-level trade at
**1.03e-1 relative on one gate/up projection** (reported, never gated).

**10 % relative on a single projection is not the honest cost of per-block NVFP4 activations.** NVFP4 activations are e2m1 values (max ±6)
with an **e4m3 block scale (max 448)**: a correctly scaled 16-element block round-trips at a few percent RMS, not ten. Two hypotheses, and
nothing yet separates them:
- **(H1) a scale-computation defect** — e.g. dividing by 448 instead of 6, an e4m3 scale written without RNE, a scale taken over the wrong
  block, the `weight_scale_2` per-expert table applied where the activation scale belongs, or the scale computed after (rather than before) a
  gather that reorders rows.
- **(H2) a last wiring error** — the schedule's combine destination, the per-half `c_row_stride`/`c_first` launch split, the scatter onto
  `planRoutedPairs`' combine rows, or the per-expert `weight_scale_2` table (this checkpoint calibrates it per matrix per expert, which the
  per-expert GEMV could fold into one scalar and a ten-expert batch cannot).

## How this checkpoint intends to be run (context, not proof)
`hf_quant_config.json`: `MIXED_PRECISION`, `mlp.experts` = **NVFP4 group 16** on all 48 layers, and it ships `weight_scale_2` per matrix. NVFP4
deployments quantise activations dynamically per block at runtime, so W4A4 is the *intended* semantics and the engine is currently *more*
accurate than the model's own design. That is exactly why a 279 → 72,905 move is suspicious rather than expected.

## Scope, in this order — each step is decisive on its own
1. **Quantiser round-trip against a reference (no model).** Take real activations from a prefill, quantise per the engine's code, dequantise,
   and compare to the input: report **RMS and max relative error per block**, and the same for a straightforward reference implementation in
   `core/src/ref/`. A correct NVFP4 block should land in the low-percent RMS. Also assert the scale is an e4m3 value (RNE), the block is 16,
   and the value grid is e2m1 with ±6. **If the round-trip is >5 % RMS, that is H1 and it is a defect to fix here.**
2. **Isolate wiring from W4A4.** A/B **one** projection, grouped-MMA vs GEMV, with **identical FP4-quantised activations** on both sides. The
   outputs must agree to the same ~3.2e-7 that step 2's in-place-vs-fragment test already achieves. If they do not, the wiring is wrong; if they
   do, the difference is purely the activation dtype.
3. **Model-level price of W4A4, quantified.** With the flag on and the best available quantiser, report on prompt A: first id, top-1 overlap
   with the W4A16 path, **KL**, and the natural-text agreement (8-of-10 rule) at a stated chunk size. That number — not an id equality — decides
   whether W4A4 prefill is acceptable.
4. **Verdict**: fix the defect, or record W4A4's measured price as a quality decision for the user, with the numbers.

## Acceptance
1. Per-block round-trip error table (RMS and max) for the engine's quantiser and the reference, with the block grid and dtype stated.
2. The one-projection A/B with identical activations: agreed to ~3.2e-7 or a named wiring defect.
3. Model-level numbers for the flag-on path: first id, top-1 overlap, KL, natural agreement — with the W4A16 numbers beside them.
4. Both gates; `INFERNO_GROUPED_PREFILL` stays **off by default** whatever the outcome.
5. **Do not flip the flag** and do not change the default path's numerics.

## Do not
Do not widen a tolerance to make ids match. Do not accept an id change without a KL number. Do not add any repack, fragment slot layout or
fragment decode GEMV (I-075 closed that). Do not merge two changes.
