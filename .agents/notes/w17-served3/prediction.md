# W17-SERVED3 prediction (written before the lock is taken)

Tree: `lane/w17-served3` at `aa031cb` (= `lane/w4a8-4x`, the merged trunk with
W16-ATTNROW, W16-PAIRSPLIT, W16-QSAATTN default-off, W17-PLESHARED and
W17-HYPERDOWN merged; W17-ATTNFOLD is note-only, not merged). 0 dirty.
Harness and perfbench binaries built before the lock; sha256 recorded in
`session.out`.

## Question the window settles

Does the served table on the merged trunk `aa031cb` reproduce the ledger's
projection (B adaptive ~98.4, A ~83.6, structured auto ~72.8), and does
**B reach 98+ t/s** on the merged tree after the three verify-row lanes
(ATTNROW −0.729 k=2, PLESHARED −0.348 k=2, HYPERDOWN −0.072 k=2)?

Baseline: W16-SERVED2 measured served on `88785bd` (12:52–13:04 UTC
2026-12-20, same harness/protocol, medians of 6 after 1 discarded warm-up):

| arm | A t/s | B t/s | structured t/s |
|---|---:|---:|---:|
| off | 53.13 | 53.12 | 50.66 |
| mtp k=2 (fixed) | 74.82 | 93.72 | 63.81 |
| mtp k=2 adaptive | 82.58 | 95.89 | 64.16 |
| auto | 82.38 | 95.63 | 71.99 |
| off (bracket) | 53.03 | 53.02 | 50.69 |

## Predicted table (medians of 6 + 1 warm-up)

| arm | A t/s | B t/s | structured t/s |
|---|---:|---:|---:|
| off | 53.1 ± 0.4 | 53.1 ± 0.4 | 50.7 ± 0.3 |
| mtp k=2 (fixed) | 77.7 ± 1.0 | 97.4 ± 1.0 | 66.0 ± 0.8 |
| mtp k=2 adaptive | **83.6 ± 0.8** | **98.4 ± 0.8** | 65.0–65.9 |
| auto | 83.5 ± 0.8 | 98.3 ± 0.8 | **72.8 ± 0.8** |

- The `off` row carries none of the three lanes' verify-row changes and is
  predicted flat vs W16-SERVED2.
- Fixed k=2 gets the three lanes' k=2 Δverify sum −1.149 ms/round directly
  (30.74/30.68/34.70 → 29.59/29.53/33.55).
- Adaptive A and auto structured use the ledger projections (83.6 / 72.8);
  adaptive structured mixes k=1/k=2 at 1/3–2/3 and lands ~65.0–65.9.

## Falsifiable statements

1. **B adaptive ≥ 97.0 t/s** (R < 29.64 ms): the three merged verify-row
   deltas transfer to the served B wall (vs 95.89 on W16-SERVED2).
2. **B adaptive ≥ 98.0 t/s** (R ≤ 29.34 ms): the brief's 98+ question is
   answered yes. If it lands 97.0–98.0, the chain projection over-counts by
   ~0.5–1 % (within the box's cross-window calibration).
3. **No arm reaches 100 t/s**: B needs R ≤ 28.75 ms (T ≥ 2.998); predicted
   R ~29.1–29.2, ~0.4 ms/round still owed.
4. **Control (rule 16):** the closing `off (bracket)` stays within 0.3 % of
   the opening `off`, and the opening `off` sits within ±0.5 % of W16-SERVED2's
   off (cross-window calibration band).
5. **Depth histograms reproduce W16-SERVED2's traces exactly**: adaptive A
   `k1=30 k2=30`, adaptive B `k1=6 k2=42`, auto structured `k1=18 k2=30 k4=24`
   (suffix 24/72 rounds), fixed k=2 all `k2`.
6. **k=2 verify/rd on the fixed k=2 arm falls 1.0–1.3 ms vs W16-SERVED2**
   (27.61 / 27.58 / 31.27 → ~26.3–26.6 / ~26.3–26.6 / ~30.0–30.3 ms).
