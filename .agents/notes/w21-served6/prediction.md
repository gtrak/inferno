# W21-SERVED6 — prediction, written before the lock (rule 14)

Lane W21-SERVED6, slot-15, branch `lane/w21-served6` off trunk `eec900c`
(= `lane/w4a8-4x`: W19-A2WARM → W19-OPTSET → W20-HYPERTILE → W20-DRAFTER →
W20-HC8FIX → W20-SAMP → W20-MMATILE → W20-DEBT → W20-VISION →
W21-CLEANUP-INVENTORY, plus the night ledgers and the cleanup plan).

Protocol = W17-SERVED4's exactly (`.agents/notes/w17-served4/session.sh`,
`parse.py`, `analyse.py`; only `OUT` changed): 5 arms × 3 prompts (off,
mtp k=2 fixed, mtp k=2 adaptive, auto, off bracket), 4,096-context plan,
24/24/32-token single-stream greedy replies, 6 samples after 1 discarded
warm-up, text + token-count equality asserted by the harness.

## 1. Baseline — W19-A2WARM's served window on trunk `5ab5f46` (18:36–18:51 UTC)

| arm | A | B | structured |
|---|---:|---:|---:|
| off | 55.19 (18.1 ms) | 55.02 (18.2) | 52.45 (19.1) |
| mtp k=2 fixed | 82.36 | 101.17 | 69.57 |
| mtp k=2 adaptive | 88.99 | 105.01 | 69.00 |
| auto | 88.89 | 105.02 | 77.74 |
| off (bracket) | 55.14 | 55.11 | 52.43 |

Round walls R (ms) / T_stream from that window: k2 A 27.92/2.300, B 28.42/2.875,
S 31.83/2.214; adaptive A 25.84/2.300, B 27.38/2.875, S 29.95/2.067; auto
A 25.87/2.300, B 27.38/2.875, S 33.23/2.583.

## 2. What merged since, and the predicted landing

| lane | default-path effect | projected Δ |
|---|---|---|
| W19-OPTSET | hc8 hyper-mix ported behind `INFERNO_HYPER_HC8`, **default OFF** | none |
| W20-HYPERTILE | rows 2/3/5 hyper up/down/hc8 kernels; paired `mtp_verify` walls **k1 −0.462, k2 −0.457, k4 −2.105 ms** | B mix (6 k1 + 42 k2): −0.458 → B adaptive 106.79 / B auto 106.79; A mix (30/30): −0.460 → A 90.62; structured auto mix (18 k2, 30 k11, 24 k4): −1.008 → 80.16; structured adaptive: −0.459 → 70.09; fixed k2: −0.457 → A 83.8, B 102.81, S 70.6 |
| W20-DRAFTER | new `auto` arm only (suffix long table + bigram fallback + corroboration gate, `RoundCost::CURRENT`, realized-ids depth ladder with prompt-scoped memory, `k = 8`, `suffix_depth = 8`). depth-2 (`adaptive`), fixed k2 and off untouched | measured on its own branch (**no HYPERTILE in its base `5bc5fab`**): auto **A 97.87 (+10.2 %), B 104.74 (−0.11 %, same trace), structured 88.01 (+26.3 %)** against its paired adaptive control 88.84 / 104.86 / 69.67 |
| W20-HC8FIX | `INFERNO_HYPER_HC8` **stays OFF** | none (default path) |
| W20-SAMP | `INFERNO_SAMPLED_SPEC` default off, sampled requests only | none (greedy table) |
| W20-MMATILE | wave-aligned 8-row int8 grid, bit-identical; verify forward device −0.114 ms; paired walls k1 −0.029, k2 −0.098, k4 −0.433 ms | B mix: −0.089 ms/round → **+0.35 t/s** on B; ~+0.30 on A, ~+0.2 on structured |
| W20-DEBT, W20-VISION, W21-CLEANUP-INVENTORY | docs/inventory only | none |

**Predicted served table (this lane, trunk `eec900c`) — falsifiable:**

| arm | A | B | structured |
|---|---:|---:|---:|
| off | 55.1–55.2 | 54.9–55.1 | 52.4–52.5 |
| mtp k=2 fixed | 83.5–84.1 | 102.9–103.4 | 70.4–70.9 |
| mtp k=2 adaptive | **90.2–91.0** (point 90.62) | **106.5–107.5** (point 107.14) | 69.7–70.6 (point 70.09) |
| auto | **99.0–100.6** (point ~99.8) | **106.5–107.4** (point 107.1) | **89.0–90.6** (point ~89.9) |
| off (bracket) | within 1 % of the opening off | | |

Derivation of the three `auto` points, because the drafter's trace is not the
depth-2 mix the HYPERTILE note priced:
* **auto A** — drafter's own tree: 8 rounds/request, T 2.875, R 29.38 ms, mix
  per request 3 k1 + 1 k2 + 4 k3. HYPERTILE Δk1 −0.462, Δk2 −0.457, Δk3
  bounded −0.46 (no growth) to −1.0 (halfway to k4's −2.105) → round ΔR
  −0.46…−0.73 ms, less MMATILE ~−0.10 → R 28.6–28.8 → **99.8–100.6 t/s**;
  conservative cross-check (base 88.89 + drafter's measured +9.03 + hypertile
  A 1.6) → **99.0–99.5**. Point ~99.8.
* **auto B** — drafter's trace equals the adaptive B trace (1 k1 + 7 k2):
  104.74 + 1.78 (HYPERTILE) + 0.35 (MMATILE) → **~106.9**.
* **auto structured** — drafter's tree: 10 rounds/request, T 3.100, R 35.22,
  mix 5 k1 + 4 k3 + 1 k8. HYPERTILE: Δk1 −0.462, Δk3 −0.46…−1.0, Δk8 bounded
  −1.0…−2.5 → round ΔR −0.52…−0.88 ms, less MMATILE ~−0.1 → 89.3–90.6.
  Point ~89.9.

## 3. Gates that make this window sayable

1. **Rule 16 control**: the opening `off` must reproduce W19-A2WARM's
   (55.19 / 55.02 / 52.45) within 1 % → 54.64–55.74 / 54.47–55.57 /
   51.93–52.97; the closing bracket must sit within 1 % of the opening `off`.
   If either fails, the window is **void** and is re-run — nothing is quoted.
2. **Every rows-forward row gains vs W19-A2WARM**: fixed k2 and adaptive on all
   three prompts (HYPERTILE + MMATILE only), and auto on all three (the
   drafter's ladder on A/structured, the same 8-round trace on B).
3. **The B crossing stays and widens**: adaptive B and auto B ≥ 106.5 t/s
   (W19 105.01 / 105.02; HYPERTILE alone projects 106.79).
4. **A clears 99** on the auto arm (W19 auto A 88.89; drafter 97.87 on its own
   branch; the bar for "A lands on the merged tree" is ≥ 99.0, refuted below
   98.0).
5. **structured auto ≥ 89.0** (W19 77.74; drafter 88.01 on its branch).
6. **Depth histograms reproduce** the drafter window-4 traces (auto A
   k1=18 k2=6 k3=24; auto B k1=6 k2=42; auto S k1=30 k3=24 k8=6, suffix 24/60)
   and the W19 adaptive/fixed traces (adaptive A k1=30 k2=30, B k1=6 k2=42,
   S k1=30 k2=60; fixed k2 all k2 at 60/48/84). A counter difference means the
   merged tree changed a trace and must be explained, not averaged away.
7. **Warm-up first**: the real perfbench warm-up (`--samples 6`, 6×64 steps)
   must exit 0 before the harness starts (W15-SERVED §5.4 barrier_timeout; 3/3
   windows green after a real warm-up). Then the harness must read
   `1 passed; 0 failed` with no `barrier_timeout`, no retry.
8. **Build/gate before the lock**: `cargo build --workspace --release`,
   `zig build`, `cd core && zig build test-cpu`, `cargo test --release
   -p inferno-host --lib` all green on `eec900c` before the GPU lock is taken.

## 4. What would refute the projections

* adaptive B or auto B below 106.5 → the HYPERTILE/MMATILE walls did not land
  on the merged tree (would need the per-family device table to locate them).
* auto A below 98.0 or auto structured below 89.0 → the drafter's ladder
  regressed under HYPERTILE (its k=3/k=8 rows are not what HYPERTILE priced).
* auto structured ≥ 95 → a trace change (more rounds merged) — the counters
  would show a different depth histogram than prediction 6.
