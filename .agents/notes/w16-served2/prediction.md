# W16-SERVED2 prediction (written before the lock is taken)

Tree: `lane/w16-served2` at `1d49915` (= `88785bd`, the trunk with W15-SERVED +
W15-HYPERROW + W15-GDNROW + W15-CHOOSER + W16-VERIFYFORM merged; ATTNROW not
merged). Harness binary sha256
`d5b2dc3297e02339c2ba83091718c1cb88fae18e18502b4fe6ba5e96f2cc79cf`, 0 dirty.

## Question the window settles

Is the served table on the merged trunk the Δverify projection of W16-VERIFYFORM
§6 — **B adaptive ≈ 96.9 t/s (R 29.66 ms), A ≈ 83.2 (27.64), structured auto
≈ 72.9 (35.42)** — or does one of those three lanes' paired Δverify not transfer
to the served wall?

## Predicted table (medians of 6 + 1 warm-up)

Anchors: W15-CHOOSER confirm-window raw numbers (same five arms, same harness)
plus the per-depth Δverify sums W16-VERIFYFORM §6 assembled
(k=1 −1.022, k=2 −1.743, k=4 −1.645 ms):

| arm | A t/s | B t/s | structured t/s |
|---|---:|---:|---:|
| off | 53.0 ± 0.4 | 52.9 ± 0.4 | 50.6 ± 0.3 |
| mtp k=2 (fixed) | 75.5 ± 1.0 | **94.7 ± 1.0** | 64.5 ± 0.7 |
| mtp k=2 adaptive | **83.2 ± 1.0** | **96.9 ± 1.0** | 64.6 ± 0.8 |
| auto | 83.0 ± 1.0 | 96.7 ± 1.0 | **72.9 ± 0.8** |

(off carries none of the three lanes' rows-form deltas, so it is predicted flat
against the chooser window; the fixed k=2 row is (chooser k=2) − 1.743 ms/round
at 3 rows.)

## Falsifiable statements

1. **B adaptive > 95 t/s** (R < 30.3 ms). If B adaptive lands under the
   chooser's 91.81, the HYPERROW + GDNROW + VERIFYFORM projection did not
   transfer to the served wall and that is the finding.
2. **B fixed k=2 > 93 t/s** (its own independent Δverify check: a fixed-depth arm
   has no chooser history and prices the same rows forward).
3. **No arm reaches 100 t/s** in this window; B is the only prompt within 5 %
   and it still owes ~−0.9 ms/round (R 29.66 against 28.75 needed).
4. off brackets hold within 0.3 % of each other (rule 16); the off level is
   unchanged from the chooser window within window calibration (±0.5 %).
5. Depth histograms reproduce the chooser's per-prompt traces: A `k1 5 / k2 5`,
   B `k1 1 / k2 7`, structured auto `k1 3 / k2 5 / suffix k4 4`.
