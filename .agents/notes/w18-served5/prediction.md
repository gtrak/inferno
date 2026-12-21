# W18-SERVED5 prediction (written before the lock is taken, rule 14)

Tree: `lane/w18-served5` at `df22f15` (= `lane/w4a8-4x`, the merged trunk with
W17-SERVED4 + W18-FIXED2 + W18-BASEROOM + W18-VERIFYROOM merged), 0 dirty.
Harness and perfbench binaries built before the lock; sha256 recorded in
`session.out`.

## Question the window settles

**Does served B beat basalt's prose band 101.8–102.7 t/s on the merged trunk
`df22f15`?** Since the W17-SERVED4 measured table on `a4aed17` (2026-12-21
06:07–06:21 UTC) three lanes merged:

* **W18-FIXED2**: `moe_route_resolve`'s rows union build is division-free →
  measured `mtp_verify` wall pair means **k=1 −0.177, k=2 −0.002, k=4 −0.467
  ms**; clean-verify device k=2 **−0.150 ms** (the k=2 wall did not resolve it;
  between-pair drift ±0.1–0.16 ms).
* **W18-BASEROOM**: `ew_hyper_up_bf16` 1-row `streams4` entry → paired decode
  burst **−0.251 ms/token** (in-situ family −0.2556); gated q8 shared-band
  prefetch → `mtp_verify` Δverify medians **k=1 −0.158, k=2 −0.089, k=4
  −0.314 ms**. Projected served B 100.35 → 100.76; off 53.10 → 53.58.
* **W18-VERIFYROOM**: exact rows-3 q8 shared entries, f32x shared rows-2,
  hyper `up` rows-3 streams4 → whole verify forward device **−0.714 ms**,
  paired `mtp_verify` walls **k=1 +0.016 (1 pair), k=2 −0.732 mean (3 pairs:
  −0.682 / −0.717 / −0.798; median −0.717), k=4 −0.206 (1 pair)**.

Baseline is the **W17-SERVED4 measured served table on `a4aed17`** (medians of
6 after 1 discarded warm-up, same harness/protocol):

| arm | A t/s | B t/s | structured t/s |
|---|---:|---:|---:|
| off | 52.94 | 53.10 | 50.62 |
| mtp k=2 (fixed) | 77.51 | 98.48 | 66.82 |
| mtp k=2 adaptive | **85.86** | **100.35** | 66.60 |
| auto | 85.56 | 100.21 | **75.33** |
| off (bracket) | 52.90 | 53.05 | 50.50 |

W17-SERVED4's depth mixes (rounds of the timed samples): adaptive/auto A
`k1=30 k2=30`, adaptive/auto B `k1=6 k2=42`, adaptive structured `k1=30
k2=60`, auto structured `k1=18 k2=30 k4=24`, fixed k=2 all `k2`.

## Projection from the brief (the numbers quoted in the task)

Brief-ledger projections on the merged trunk: **B adaptive 103.07 (R 27.893),
B auto 102.92 (R 27.933), fixed k=2 B 101.34 (R 28.369), A adaptive 87.48
(R 26.291), structured auto 76.58 (R 33.730), off 53.58 (18.664 ms/token).**

They are the W17-SERVED4 measured table plus W18-BASEROOM's projected delta
(Δdraft + Δverify at the arm's mix) plus W18-VERIFYROOM's measured Δverify by
depth (k=1 +0.016, k=2 −0.732, k=4 −0.206), with `T` from the measured depth
mix. I reproduce them exactly:

| prompt/arm | mix (k1/k2/k4) | base R ms | Δ BASEROOM | Δ VERIFYROOM | R proj ms | t/s proj | brief |
|---|---|---:|---:|---:|---:|---:|---:|
| B adaptive | 6 / 42 / 0 | 28.65 | −0.1177 | −0.6385 | **27.893** | **103.07** | 103.07 |
| B auto | 6 / 42 / 0 | 28.69 | −0.1177 | −0.6385 | **27.933** | **102.92** | 102.92 |
| B fixed k=2 | 0 / 48 / 0 | 29.19 | −0.089 (verify only) | −0.732 | 28.369 | 101.34 | 101.34 |
| A adaptive | 30 / 30 / 0 | 26.79 | −0.1406 | −0.3580 | **26.291** | **87.48** | 87.48 |
| A auto | 30 / 30 / 0 | 26.88 | −0.1406 | −0.3580 | 26.381 | 87.18 | — |
| A fixed k=2 | 0 / 60 / 0 | 29.68 | −0.1061 | −0.7320 | 28.842 | 79.74 | — |
| structured auto | 18 / 30 / 24 | 34.30 | −0.1998 | −0.3697 | **33.730** | **76.58** | 76.58 |
| structured adaptive | 30 / 60 / 0 | 31.03 | −0.1278 | −0.4827 | 30.419 | 67.95 | — |
| structured fixed k=2 | 0 / 84 / 0 | 33.14 | −0.1056 | −0.7320 | 32.302 | 68.54 | — |
| off | 1 token | 18.898 | −0.2342 | 0 | 18.664 | 53.58 | 53.58 |

Two notes on the inherited projection, recorded so the comparison is honest:

1. **Fixed k=2 B baseline 29.101 = 29.19 − 0.089 (BASEROOM verify only).**
   Adding BASEROOM's draft delta (−0.0201, same 2.875 draft tokens) would make
   R 28.349 → **101.41** rather than 101.34. The brief number is 101.34.
2. **W18-FIXED2's measured wall pair means are not in the brief baseline**
   (k=1 −0.177, k=2 −0.002, k=4 −0.467). If they land additively on the arm's
   mix: B adaptive R **27.870 → 103.16**, B auto **27.910 → 103.01**, A
   adaptive **26.202 → 87.78**, structured auto **33.530 → 77.04**; fixed k=2
   B unchanged (k=2 −0.002). If FIXED2's clean-verify device k=2 (−0.150,
   unresolved in its wall) also lands: B adaptive **103.65**, B auto 103.50,
   fixed k=2 B **101.96**. These are secondary predictions; the brief table is
   the primary one.

## Predicted table (medians of 6 + 1 discarded warm-up)

Official (brief) projection with error bands from the measured pair spread:

| arm | A t/s | B t/s | structured t/s |
|---|---:|---:|---:|
| off | 53.6 ± 0.4 | 53.6 ± 0.4 | 51.1 ± 0.3 |
| mtp k=2 (fixed) | 79.7 ± 1.0 | 101.4 ± 1.0 | 68.5 ± 0.8 |
| mtp k=2 adaptive | **87.5 ± 0.8** | **103.1 ± 0.9** | 68.0 ± 0.8 |
| auto | 87.2 ± 0.8 | **102.9 ± 0.9** | **76.6 ± 0.8** |
| off (bracket) | 53.6 ± 0.4 | 53.6 ± 0.4 | 51.1 ± 0.3 |

* The `off` row gains W18-BASEROOM's 1-row path: decode step 18.8978 →
  18.6636 ms/token (−0.2342 in-situ; paired burst median −0.2509), so off is
  predicted **~53.6 t/s**, ~0.9 % above W17-SERVED4's 53.10, with A 53.57 and
  structured 51.11 from the same −0.2342 ms.
* Speculative rows gain BASEROOM's draft delta and verify delta, plus
  VERIFYROOM's Δverify by depth (and possibly FIXED2's small k=1/k=4 wall
  means).
* Predicted per-row walls (official chain): draft/rd B 2.77 → ~2.75 (fixed k=2
  2.91 → 2.89), verify/rd B 25.75 → ~25.01 (fixed k=2 B 26.14 → ~25.32), A
  adaptive verify/rd 24.27 → ~23.79, structured auto 32.26 → ~31.71. `host =
  R − draft − verify` is unchanged (0.13–0.23 ms).

## Falsifiable statements

1. **B adaptive clears basalt's band top 102.7 t/s** (R ≤ 27.994 ms):
   predicted R 27.893 (103.07), headroom **+0.10 ms / +0.36 % t/s**; headroom
   over the band bottom 101.8 is +0.35 ms. Even the weakest W18-VERIFYROOM
   k=2 pair (−0.682 instead of −0.732 mean) projects R 27.938 → **102.91**
   (still ≥ 102.7); the median pair (−0.717) projects 103.03; the strongest
   (−0.798) projects 103.28. If B adaptive lands < 102.7, the VERIFYROOM wall
   delta did not transfer to served (or FIXED2/BASEROOM regressed).
2. **B auto clears 102.7 t/s**: predicted R 27.933 (102.92); weakest k=2 pair
   projects 102.76.
3. **Fixed k=2 B clears 101.8 but not 102.7**: predicted 101.34 (R 28.369;
   with the draft term 101.41; with FIXED2's device k=2 −0.150, 101.96). It is
   predicted *inside* the band's lower half, unlike adaptive/auto above the
   top.
4. **A adaptive ≈ 87.5** (R 26.291), **auto A ≈ 87.2**, **structured auto ≈
   76.6** (R 33.730), structured adaptive ≈ 68.0, fixed k=2 structured ≈ 68.5.
5. **Controls (rule 16):** the opening `off` is predicted ~53.6 t/s on all
   three prompts (above W17-SERVED4's 52.94 / 53.10 / 50.62 by ~+0.9 %,
   because W18-BASEROOM changed the 1-row path — expected, not drift);
   the closing `off (bracket)` must stay within 1 % of the opening `off` on
   each prompt, and its load/timing must be flat. Any rows-forward gain is
   additionally reported off-normalised to the opening `off` and bracket.
6. **Depth histograms, positions and every structural counter reproduce
   W17-SERVED4's traces exactly** (all merged lanes are bit-identical):
   adaptive A `k1=30 k2=30` (rounds 60, drafts 90, accepted 78, emitted 138,
   refills 12, suffix 0/60, p1 48/60=.800 p2 30/30=1.000); adaptive B `k1=6
   k2=42` (rounds 48, drafts 90, accepted 90, emitted 138, refills 0, p1
   48/48 p2 42/42); adaptive structured `k1=30 k2=60` (rounds 90, drafts 150,
   accepted 102, emitted 192, refills 30, p1 72/90=.800 p2 30/42=.714); auto
   A same as adaptive A; auto B same as adaptive B; auto structured
   `k1=18 k2=30 k4=24` (rounds 72, drafts 174, accepted 114, emitted 186,
   refills 30, suffix 24/72, p1 54/72=.750 p2 30/36=.833 p3 18/18=1.000 p4
   12/18=.667); fixed k=2 all `k2` (A 60/120/84/144/24; B 48/96/90/138/6;
   structured 84/168/102/186/48). Any difference in these counters is a lane
   defect or a wrong trunk, not noise.
7. **Per-depth verify walls fall** by BASEROOM + VERIFYROOM (and FIXED2 if it
   landed): V2 (fixed k=2 rows) A 26.57 → ~25.75, B 26.14 → ~25.32,
   structured 29.74 → ~28.92 (with FIXED2: −0.002 more); V1 solved from the
   adaptive mixes A 24.27 → ~23.79, B 25.75 → ~25.01, structured 28.09 →
   ~27.50; V4 structured auto solved from 18/30/24: ~31.71 total verify/rd
   (W17-SERVED4 32.26; V4 itself 41.01 → ~40.8 at the mix).
8. **The real perfbench warm-up (`--samples 6`, 6 × 64 steps, exit 0) runs
   first and five arms start green**. Predicted clean burst median ~1,194–1,197
   ms/64 = 18.66–18.70 ms/token (W18-BASEROOM's 53.58 t/s arm: 18.66 ms).
   No `barrier_timeout`; if any arm dies at its first forward, warm again and
   retry once in the same lock window.
9. **Gate:** every arm's decoded text and token count equal the control's
   (`1 passed; 0 failed`), 15 decode lines and 9 timed-counter lines; harness
   wall ~10–12 min.
