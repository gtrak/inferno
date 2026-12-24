# W21-DRAFTERROOT — the depth policy latches on single observations; acceptance on a seeded sampled request is the target's own top-1 mass

Lane W21-DRAFTERROOT, slot-16, branch `lane/w21-drafterroot` off trunk `1e9dd8c`, 2026-12-24.
Host-side only (`host/src/engine/{speculate,drafter,sampled}.rs`, `server/tests/*`); no core,
Zig or arithmetic file in scope.

## 0. Prediction, written before any new code or GPU run (rule 14)

### 0.1 What the recorded counters already say (read, not re-measured)

The trunk `auto` depth counters (W21-DRAFTER3 `/tmp/w21-drafter3/logs/baseline-auto.log`,
reproduced by W21-HC8ACCEPT `/tmp/w21-hc8accept/logs/fixtures-conv-prose-session.log`):

| fixture | rounds | MTP rounds | depth | T | accept | depth rounds | MTP per-position |
|---|---:|---:|---:|---:|---:|---|---|
| conv | 3,588 | 3,312 | 1.14 | 1.814 | .7130 | k1=3360 k2=18 k3=156 k4=42 k5=6 k6=6 | p1 .728 (2412/3312), p2 0/6 |
| prose | 4,260 | 4,020 | 1.08 | 1.689 | .6375 | k1=4068 k2=48 k3=138 k4=6 | p1 .636, p2 0/6 |
| struct | 3,962 | 1,836 | 3.21 | 3.651 | .8258 | k1=836 k2=142 k3=2237 k4=73 k5=238 k6=40 k7=4 k8=392 | p1 .764, p2 .811, p3 .665 |

Working the counters out: conv's 276 suffix rounds carry **all** of the k3..k6 rounds
(suffix_pos p2/p3/p4/p5/p6 = 204/132/24/6/6 tested; k2=18 splits 12 suffix + 6 MTP), so
**3,306 of 3,312 MTP rounds on conv ran at k = 1** while its own first draft stood 72.8 % of
the time, and `mtp_pos p2 = 0/6` — position 2 was reached six times in 3,312 rounds. Prose is
the same shape (4,020 MTP rounds, p1 .636, p2 tested 6 times).

### 0.2 The mechanism predicted before touching the code

**M1 — the k = 1 latch (`AdaptiveDepth::alpha`, `speculate.rs`).** `observe` moves
`alpha[i]` by rate 0.25 only for the indices the round actually compared; index 1 has prior
0.714, so a single miss at index 1 sets `alpha[1] = 0.75 × 0.714 = 0.5355`. The base 1-vs-2
rule prices on `RoundCost::SERVED` (`R(k) = 20.86 + 7.74k`, `R2/R1 = 1.271`) and asks
`alpha[0]·alpha[1] > 0.2706(1 + alpha[0])`; with `alpha[1] = 0.5355` that needs
`alpha[0] > 1.021` — unreachable for any acceptance ≤ 1. Because the rule then stays at
k = 1, index 1 is **never compared again**, so `alpha[1]` never moves off 0.5355 and the lock
is permanent. Reproduced against the trunk code with a direct probe of
`AdaptiveDepth::planned_depth` over the measured conv p1..p8: **597 of 600 rounds at k = 1**;
with a different first-probe outcome the same code locks at k = 3 for 369 of 600. The policy
has absorbing states at k = 1 and k ≥ 3 and **the first probe's coin flip decides which one**.
Predicted cost on conv: the measured optimum is k = 2 (+1.9 % on the W21-MTPWINDOW rate
table); on prose the optimum is k = 1 (so its lock is right by accident).

**M2 — the k = 3 max latch (`AdaptiveDepth::realized`).** `realized[depth]` is the **running
maximum** of ids a round at that depth ever emitted, so one full round at depth d enshrines d
for the rest of the prompt (and across requests via `LadderMemory`). Recorded evidence,
fixture conv under `INFERNO_HYPER_HC8=down` (W21-HC8ACCEPT): k3 = 1,986 of 3,252 rounds while
its own rate is 2.137 / 41.86 = **0.0511 tok/ms** against the off arm's k = 1 1.814 / 34.13 =
**0.0532** — the policy locks a *losing* depth and gives back 51.08 → 53.13 t/s.

**M3 — the stale base cost.** The base 1-vs-2 rule prices with `RoundCost::SERVED` (marginal
7.74 ms) while the ladder's probes price with `CURRENT` (4.85 ms) and today's measured
marginals are **4.9 ms greedy served** (A/hc8-down, k = 1: 22.97 ms/round; A/off mean depth
2.125: 28.55 ms) and **7.4–8.7 ms** on the sampled/struct fixtures (W21-MTPWINDOW fits:
conv 24.95 + 8.06k, prose 23.27 + 7.56k, struct MTP 16.62 + 8.66k). The spread is real (the
sampled path downloads a 1 MB logits row per verified position; struct runs at 7 k context),
so no single constant marginal is right and the base rule's 7.74 is 60 % too dear for greedy.

**M4 — not a defect, a ceiling: seeded sampled requests compare fixed proposals.** `drawn`
is `!greedy && !seed_given` (`local.rs:2829`) and the fixture requests set `seed_given:
true`, so every proposal is `Proposal::Fixed` and the acceptance is `p_target(draft)` — the
target's own top-1 mass (.728 conv, .636 prose at the MTP argmax) — **not the drafter's
quality**. Confirmed by the W21-MTPWINDOW unconditional per-position table (conv .739, prose
.633). The drawn rule (`min(1, p/q)` + residual) has acceptance `Σ min(p,q)` (W20-SAMP
measured 85.18 vs 77.75 t/s on its served prompt) but is *distribution*-exact, not id-for-id:
one uniform a position off the draw stream is what makes the compare path reproduce the
unassisted stream, and acceptance under that rule is bounded by `p(d)` by construction. So
the brief's accept ≥ .85 targets are **not reachable on these fixtures without giving up the
sampled id-for-id identity** — to be recorded, not decided here.

**M5 — the hc8-down collapse is a real head degradation, not a policy artifact.** From the
fixed-depth `mtp k=2` arm in the same W21-HC8ACCEPT log (`served-down.log` vs
`served-control.log`), prompt A: p1 **.800 (48/60) → .583 (42/72)**, p2 **.714 (30/42) →
.429 (18/42)**, accept .684 → .435. The adaptive arm's collapse (accept .882 → .643, depth
2.12 → 1.00, 100.71 → 71.51 t/s) is that head degradation *plus* the M1 latch: each of the
six requests does exactly one k = 2 probe (k2 = 6, p2 = 0/6) and then locks at k = 1 for the
remaining 12 rounds (k1 = 72). At the measured `down` rates k = 1 is near-optimal
(22.9 ms / 1.69 ids = 13.5 ms/token against k = 2's 25.9 / 1.77 = 14.7), so the ladder's
*direction* is right and the latch only makes the response irreversible within a request.
B is unchanged (p1 = p2 = 1.000) and structured unchanged (.840), as recorded.

### 0.3 The fix, stated before measuring

One estimator and one price, in `speculate::AdaptiveDepth`:

* **Per-position acceptance as a decayed count with a prior.** `tested[i]` / `accepted[i]`
  decay by 0.9 every observed round (all indices, so an index the policy stops testing
  *relaxes toward its prior* instead of freezing), plus 1.0 on the indices the round
  compared. `p_i = (accepted_i + prior_i·2) / (tested_i + 2)` with prior `(0.75, 0.65…)` —
  the pooled measured per-position acceptance of the MTP head (conv .739/.629/…, prose
  .633/.582/…, struct .872/.756/…, served A/B).
* **The round's price measured from its own rounds.** `marginal_ns` (one more draft = one
  verify row plus one draft step) is an EMA over depth transitions of
  `(wall − last_wall)/(depth − last_depth)`, frozen when the depth is steady; `fixed_ns` from
  the last round's wall. Defaults are `RoundCost::CURRENT`'s (20.3 fixed + 4.85 marginal).
  This is what makes one policy right on a 4.9 ms greedy round, a 7.5 ms sampled round and a
  7 k-context struct round.
* **The choice is the argmax of `E[T(k)] / R(k)`** over `1..=min(cap, k_max)`, with
  `E[T(k)] = 1 + p_1 + p_1p_2 + …` — no realized table, no `last_full`, no probe margin, no
  latch. `SuffixAcceptance` (the suffix window, decay .97, prior .75) is already an argmax of
  the same shape and is left alone.

Predicted numbers (from the measured per-position tables and cost fits):

| cell | now | predicted after |
|---|---|---|
| fixture auto conv | 53.13, depth 1.14, T 1.814 | **54–55**, depth ~2.0, T ~2.2 (+2 %) |
| fixture auto prose | 53.67, depth 1.08, T 1.689 | **52.5–54.5**, depth 1.0–1.9 (learned 7.5 ms marginal keeps k = 1) |
| fixture auto struct | 81.6–88.2, depth 3.21, T 3.651 | unchanged within 2 % (suffix-driven: 2,126/3,962 rounds) |
| served A off | 100.71, depth 2.12 | 100–105 (cold start k = 2 instead of 3 k = 1 rounds; k settles at 3) |
| served B off | 109.15, depth 1.88 | **115–140** (p1 = p2 = 1.000: the ladder keeps climbing while full; first measurement of what an 8-window is worth on B) |
| served structured | 99.24, depth 2.50 | unchanged within 2 % |
| fixture conv hc8-down | 51.08 (k = 3 locked), accept .509 | **53 ± 1**, k = 1–2 (no max latch) |
| served A hc8-down | 71.51, depth 1.00 | **70–75**: the head's agreement is genuinely .583/.429 at fixed k = 2, so the acceptance stays low; the flip of `INFERNO_HYPER_HC8` stays blocked by prompt A, not by the policy |

Success criterion, written before the runs: fixture `auto` conv improves or holds within 2 %
and no cell regresses by more than 2 % (prose/struct/controls/served A/B/structured/sampled),
`mtp_server_sampled` PASS (seeded id-for-id identity), the unassisted fingerprints unchanged
(conv `9e9ba66a3d54ea65`, prose `db646975edb15133`, struct `9a04593e660a148f`), and new
device-free tests pin that neither latch can recur (a miss at position 1 relaxes and the
ladder re-tests; a lucky full round at depth d does not enshrine d). The brief's stretch
targets (conv/prose accept ≥ .85, auto 65–80, struct accept .93–.95 / T 5–7) are predicted
**not reached**: M4 caps acceptance on the sampled cells and struct's drag is the 1,552
agreement-refusal rounds (W21-DRAFTER3's reverted hybrid showed the MTP probe that would price
them costs more wall than the window gains).

## 1. Measurement plan

1. Add `INFERNO_SERVER_ARMS` / `INFERNO_SERVER_PROMPTS` narrowing to
   `server/tests/mtp_server_throughput.rs` (mirroring the fixture harness) so a traced
   `INFERNO_TEST_LOG=debug` run of arm `auto` on prompt A is minutes, not 750 s.
2. Trace prompt A greedy with `INFERNO_HYPER_HC8` unset and `=down` (per-round `spec round`
   line: kind, drafts, target ids, drafted, depth) to place the divergence and confirm M5.
3. Implement the policy above with device-free tests; `cargo test --release -p inferno-host
   --lib`, `cargo fmt --check`, `cargo build --release --workspace`.
4. Fixture session (one whole-box lock, one warm-up + 6 timed runs conv/prose, 2 generations
   struct): arms `off/raw`, `off/sampled`, `auto`; then fixed-depth arms `k1..k4` on
   conv/prose in the same lock to answer the depth audit directly.
5. Served `mtp_server_throughput` (5 arms x 3 prompts) and `mtp_server_sampled`.
6. If the hc8-down acceptance no longer collapses, re-measure served prompt A `auto` under
   `INFERNO_HYPER_HC8=down` (narrowed arm) and record whether the flip is now available.
7. Commit the arm code first, then this note; push `origin lane/w21-drafterroot`.

Every GPU command is serialized through `tools/gpu-lock.sh`, wrapped in `timeout`, with load
average and `buff/cache` recorded; no build or commit inside a measurement window.
