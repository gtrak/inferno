# W17-SERVED4 prediction (written before the lock is taken)

Tree: `lane/w17-served4` at `a4aed17` (= `lane/w4a8-4x`, the merged trunk with
W16-ATTNROW, W16-PAIRSPLIT, W16-QSAATTN default-off, W17-PLESHARED,
W17-HYPERDOWN, W17-SERVED3 note, W17-DRAFTLOOP and W17-VERIFYFIXED merged).
0 dirty. Harness and perfbench binaries built before the lock; sha256 recorded
in `session.out`.

## Question the window settles

**Does served B cross 100 t/s on merged trunk `a4aed17`?** Since W17-SERVED3
(`aa031cb`) two lanes merged:

* **W17-DRAFTLOOP**: skips the draft advance's dead final mixer + sample cast
  → measured **Δdraft −0.048 ms/round** (every depth; bit-identical).
* **W17-VERIFYFIXED**: `gdn_decode_reg_state_rows` final store walks a pointer,
  0 spills (was 660 B/thread) → measured **Δverify k=1 −0.286, k=2 −0.284,
  k=4 −0.483 ms** (STEPS=96 k=2, both orders; bit-identical).

Baseline is the **W17-SERVED3 measured served table on `aa031cb`** (03:10–03:24
UTC 2026-12-21, same harness/protocol, medians of 6 after 1 discarded warm-up):

| arm | A t/s | B t/s | structured t/s |
|---|---:|---:|---:|
| off | 52.81 | 53.08 | 50.59 |
| mtp k=2 (fixed) | 77.67 | 97.28 | 66.11 |
| mtp k=2 adaptive | **84.80** | **99.18** | 65.95 |
| auto | 84.82 | **99.34** | **74.76** |
| off (bracket) | 53.04 | 52.99 | 50.56 |

W17-SERVED3's depth mixes (rounds of the timed samples): adaptive/auto A
5 k1 + 5 k2; adaptive/auto B 1 k1 + 7 k2 (48 rounds: k1=6 k2=42); adaptive
structured 1 k1 + 2 k2; auto structured 3 k1 + 5 k2 + 4 k4; fixed k=2 all k2.

## Projection from W17-SERVED3's measured table

Brief-ledger projections (W17-VERIFYFIXED §4, verify-only from the same
W17-SERVED3 base): B adaptive **100.16**, auto B **100.33**, A 85.71,
structured auto 75.53, fixed k=2 B 98.24.

Full additive chain (**draft −0.048 + verify at the arm's depth mix**), which
is the primary prediction — (B: (6·−0.286 + 42·−0.284)/48 = −0.28425;
A: −0.285; structured auto: (3·−0.286 + 5·−0.284 + 4·−0.483)/12 = −0.35083;
fixed k2: −0.284; every round also −0.048 draft):

| prompt (arm) | R W17S3 ms | Δverify | Δdraft | ΔR | R proj ms | t/s proj |
|---|---:|---:|---:|---:|---:|---:|
| B adaptive | 28.99 | −0.2843 | −0.048 | −0.3323 | 28.658 | **100.32** |
| B auto | 28.94 | −0.2843 | −0.048 | −0.3323 | 28.608 | **100.50** |
| B fixed k=2 | 29.55 | −0.284 | −0.048 | −0.332 | 29.218 | 98.40 |
| A adaptive / auto | 27.12 | −0.285 | −0.048 | −0.333 | 26.787 | 85.86 |
| A fixed k=2 | 29.61 | −0.284 | −0.048 | −0.332 | 29.278 | 78.56 |
| structured auto | 34.55 | −0.3508 | −0.048 | −0.3988 | 34.151 | 75.63 |
| structured adaptive | 31.34 | −0.2847 | −0.048 | −0.3327 | 31.007 | 66.66 |
| structured fixed k=2 | 33.49 | −0.284 | −0.048 | −0.332 | 33.158 | 66.77 |

## Predicted table (medians of 6 + 1 warm-up)

| arm | A t/s | B t/s | structured t/s |
|---|---:|---:|---:|
| off | 52.8 ± 0.4 | 53.1 ± 0.4 | 50.6 ± 0.3 |
| mtp k=2 (fixed) | 78.6 ± 1.0 | 98.4 ± 1.0 | 66.8 ± 0.8 |
| mtp k=2 adaptive | **85.9 ± 0.8** | **100.3 ± 0.8** | 66.7 ± 0.8 |
| auto | 85.9 ± 0.8 | **100.5 ± 0.8** | **75.6 ± 0.8** |

- The `off` row carries neither lane (the one-row decode path
  `gdn_decode_reg_state` and the non-speculative path are untouched); predicted
  flat vs W17-SERVED3.
- B adaptive/auto and A adaptive/auto gain the verify and draft deltas
  directly; structured auto gains the k=4 share on 4 of 12 rounds.

## Falsifiable statements

1. **B adaptive ≥ 100.0 t/s** (R ≤ 28.75 ms): additive prediction R 28.658
   (100.32). The margin over the line is +0.32 t/s; even the brief's verify-only
   chain puts it at 100.16 (R 28.705). If B adaptive lands 99.6–99.9 (R
   28.78–28.87), the additive chain over-counts by 0.1–0.2 ms and the crossing
   sits inside this window's cross-window calibration (~±0.1–0.6 %); if it lands
   < 99.5 the two lanes' deltas did not transfer to the served B wall.
2. **B auto ≥ 100.0 t/s** (R ≤ 28.75 ms): prediction R 28.608 (100.50).
3. **A adaptive/auto ≈ 85.9** (R 26.79), **structured auto ≈ 75.6** (R 34.15),
   structured adaptive ≈ 66.7, fixed k=2 B ≈ 98.4.
4. **Control (rule 16):** the closing `off (bracket)` stays within 1 % of the
   opening `off`, and the opening `off` sits within the box's cross-window
   calibration band vs W17-SERVED3's off (≤ 0.6 % A / ≤ 0.08 % B / ≤ 0.26 %
   structured).
5. **Depth histograms reproduce W17-SERVED3's traces exactly** (both lanes are
   bit-identical; every round/draft/accepted/emitted/position counter equals
   W17-SERVED3's): adaptive A `k1=30 k2=30`, adaptive B `k1=6 k2=42`,
   adaptive structured `k1=30 k2=60`, auto structured `k1=18 k2=30 k4=24`
   (suffix 24/72), fixed k=2 all `k2`.
6. **Per-depth verify walls fall by the lane deltas:** V2 (fixed k=2)
   26.44 / 26.45 / 30.06 → **~26.16 / 26.17 / 29.78** (Δ −0.284); V1 solved
   from the adaptive mixes 22.72 / 23.09 / 25.08 → ~22.43 / 22.81 / 24.79
   (Δ −0.286); V4 structured solved 41.21 → ~40.73 (Δ −0.483, ±0.5 solve).
7. **Draft/rd falls ~0.048 ms on every arm:** fixed k=2 2.97 / 2.99 / 3.21 →
   ~2.92 / 2.94 / 3.16; adaptive B 2.82 → ~2.77; auto B 2.81 → ~2.76.
8. **`off` flat vs W17-SERVED3** within ±0.6 % A / ±0.1 % B / ±0.3 %
   structured (opening and bracket).
