# W19-OPTSET — pre-run prediction (written before the lock is acquired)

Lane W19-OPTSET, slot-15, branch `lane/w19-optset` off trunk `3a10f4a`
(`lane/w4a8-4x`). Port of the W11-HC8/W12-BUYBACK `hc8` hyper-mix format onto
today's trunk (switch `INFERNO_HYPER_HC8` default off), then one lock
acquisition measuring the quality/speed frontier of B-RN × hc8.

## Recorded anchors (T=66, 100 chunks, same deterministic reference)

| arm | T=66 KLD | Δ vs control | Δ 95% chunk-bootstrap CI |
|---|---:|---:|---|
| recorded control 0.05482 (f32 dense scales, bf16 hyper) | 0.05482 | — | — |
| current default **B-RN** (`INFERNO_Q8_SCALES_F16` on; f16 dense scales, bf16 hyper) | 0.05581 | +0.000991 | [−0.00008, +0.00215] |
| hc8 **both** per-32, B-RN off | 0.05643 | +0.001613 | [+0.00076, +0.00245] |
| hc8 **down** per-32, B-RN off | 0.05604 | +0.001225 | [+0.00003, +0.00252] |
| hc8 **up** per-32, B-RN off | 0.05695 | +0.002137 | [+0.00085, +0.00351] |
| hc8 both + two-term everywhere | 0.05667 | +0.00185 | — |
| W13-PLACEBO P1 (1 block, +1 f16 ulp) | 0.05514 | +0.000318 | CI includes 0 |
| W13-PLACEBO P2 (dense scales 7-bit, 64× E) | 0.05558 | +0.000762 | CI includes 0 |

W13-PLACEBO found the T=66 statistic's response saturates in weight-error
energy (P2 has 64× the dense weight-change energy of Q8S and the same response
size), that every arm flips the same ~4.3 % of top-1 rows with ~50–55 %
pairwise overlap, and that the six arm-like draws share a mode of +0.00133
(SE 0.00048, z 2.75). The two hypotheses for stacking a second re-quantisation
on B-RN are therefore:

* **H_sat (shared-mode saturation):** the second perturbation re-flips the
  same near-tie rows and adds little; B-RN + hc8 ≈ 0.0560–0.0565.
* **H_add (additive):** the per-class KLD costs add; B-RN + hc8 both ≈
  0.05482 + 0.000991 + 0.001613 = **0.05742**; B-RN + hc8 down ≈ 0.05704.
* **H_mid (union of flip sets):** distinct perturbations union their flip sets
  (~1.4–1.6× one arm's rows); arm A ≈ 0.0566–0.0570, arm B ≈ 0.0562–0.0566.

## Predictions (before any arm runs, rule 14)

1. **Default path unchanged:** with hc8 off, today's default T=66 rows are
   byte-identical to the recorded B-RN rows on the first 4 chunks (smoke check)
   and the 16,384 digest is `dc85c99fe0092e4d` twice. With
   `INFERNO_Q8_SCALES_F16=0` the first 4 chunks are byte-identical to the
   recorded control rows (`d52fc75a…`).
2. **Arm A — B-RN + `INFERNO_HYPER_HC8=both`:** predicted T=66 KLD **≈ 0.0567**
   (H_mid primary; range 0.0561–0.0574). Decision:
   * saturated if ≤ 0.0562 (Δ vs B-RN ≤ ~+0.0004);
   * additive if ≥ 0.0571 (Δ vs B-RN ≥ ~+0.0013);
   * partial if 0.0562–0.0571.
   Predicted Δ vs recorded B-RN: ~+0.0008–0.0009 (chunk SE ~0.0006 → CI
   likely includes 0 under the noise-aware rule). Δ vs recorded control:
   ~+0.0019 (CI likely lower > 0).
3. **Arm B — B-RN + `INFERNO_HYPER_HC8=down`:** predicted T=66 KLD **≈ 0.0563**
   (range 0.0559–0.0570). Additive (H_add) = 0.05704; saturated (H_sat) ≤ 0.0561.
   Predicted Δ vs recorded B-RN: ~+0.0005 (CI likely includes 0).
4. **Arm C — B-RN off + `INFERNO_HYPER_HC8=both` (re-confirm):** predicted
   0.05643 ± 0.0005, i.e. reproduces the recorded hc8-both-alone rows on
   today's tree (port validity check). Run last if the session allows.
5. **Speed** (paired 64-step warm decode burst, 6 samples + 1 warm-up; control
   is today's default B-RN, hc8 off, ~1,193 ms / 64 = 18.64 ms/token):
   * Arm A: predicted **−0.65 ± 0.20 ms/token** vs control (recorded hc8 both
     on the pre-W18 default was −0.760; today's bf16 `up` has the faster
     streams4 entry, so the hc8 swap can save less).
   * Arm B: predicted **−0.35 ± 0.12 ms/token** (recorded down-only −0.436).
   * `mtp_verify` verify walls (median of 4 ranks, `INFERNO_MTP_VERIFY_STEPS=96`,
     `INFERNO_MTP_VERIFY_DIGEST=0`): Arm A ≈ **−0.50 ± 0.20 ms** at k=1/2/4
     (rows 2/3/5); Arm B ≈ **−0.27 ± 0.12 ms**.
6. **Decision frame for the Pareto table:**
   (a) strict point estimate ≤ 0.05568 (current default 0.05581 already fails
   by 0.00013; any stack above it fails);
   (b) noise-aware paired CI vs the recorded control 0.05482 includes 0
   (B-RN alone passes);
   (c) noise-aware paired CI vs the current default B-RN rows includes 0
   (the marginal cost of adding hc8 to today's default).
