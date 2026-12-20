# W15-SERVED — prediction written BEFORE the lock (rule 14)

Trunk `fcffefc` (25dce60 + ROUTEDROWS 337393e + RAWBASE dc72777 + DRAFT2 736c45d +
A2ROWS 3b64566 [default OFF]).

Recorded baseline to beat (W14 window, control binary at 25dce60):
  off 52.83 / 52.64 / 50.37, k=1 66.37 / 65.68 / 62.11, k=2 68.85 / 86.39 / 59.53,
  adaptive k=2 **76.80 / 73.27 / 59.80** (A / B / structured),
  adaptive round walls 29.95 / 31.39 / 34.56 ms.

Priced deltas from the three merged lanes (all on the verify/draft path):
  ROUTEDROWS  Δverify −0.933 (k=1) / −0.745 (k=2) / −2.818 (k=4)
              → adaptive mix A (50/50) −0.839, B (30/70) −0.801, S (1/3–2/3) −0.808
  DRAFT2      −0.10 ms/pass × 2.5 / 2.7 / 2.67 passes = −0.250 / −0.270 / −0.267
              (−0.30 at fixed k=2, −0.20 at k=1)
  RAWBASE     −0.12 ms/token raw (decode form) → off control −0.12 ms; on the rows
              verify path it may not apply (0..−0.12 ms) — treated as an upside.

Prediction (central):
  off        53.1 / 52.9 / 50.6   (RAWBASE only)
  k=1        69.3 / 68.6 / 64.6
  k=2        71.1 / 89.9 / 61.2
  adaptive   **80.0 / 76.2 / 61.7**  (R 28.75 / 30.20 / 33.49 ms)  ← +3.2 / +2.9 / +1.9
  band: adaptive A 78.5–80.5, B 75.0–77.0, S 60.8–62.5.

Gate: (1) the off bracket must reproduce the start-off within 1 % (rule 16);
(2) every arm's text and token count equal the control's (harness assertion);
(3) adaptive must beat the 25dce60 baseline on all three prompts — it must land
inside the band above, or the merged deltas do not add up and the discrepancy is
the finding.

Cap: 1800 s inside the lock. If cut, the arms completed in order are
off, k=1, k=2, adaptive, off bracket A, then k=3, k=4, k=8, off bracket B —
the four key arms plus the first bracket come first by construction.
