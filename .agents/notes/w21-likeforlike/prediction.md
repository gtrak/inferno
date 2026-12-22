# W21-LIKEFORLIKE — prediction written before the lock

Tree: `lane/w21-likeforlike` at trunk `cfaa437` + the harness commit `41774d2`
(`server/tests/mtp_fixture_throughput.rs`, new file only) + its fix-up commit.
No engine, kernel, config or default touched.

## What is measured, and against what

Basalt's `kDecode[]` fixtures fed to `LocalEngine::submit` as prompt tokens:

| fixture | ids | max_new | T | top_p / top_k | basalt `--spec 8` (2 reps, mean) |
|---|---:|---:|---:|---|---|
| conv | 38 | 1,200 | 0.6 | 0.95 / 20 | **104.52** t/s (100.305 / 108.727), T 3.50, accept 67.6 % |
| struct | 98 | 8,192 | 0.0 | 0.95 / 20 | **161.05** t/s (147.959 / 174.139), T 7.74, accept 97.1 %, 7,230 tokens |
| prose | 19 | 1,200 | 0.6 | 0.95 / 20 | **102.72** t/s (103.024 / 102.417), T 3.05, accept 63.4 % |
| all three, spec 0 | | | | | **16.3–16.6 ms/token** (59.8–61.3 t/s) |

(`.agents/tasks/BASALT-MEASURED-2026-12-19.md` §4 and §6; basalt's own pack is
`Qwen3.8-FN-NVFP4-DQ8.basalt` at the served expert-tier default, `--seed 42`.)
Ours: 8,320-token plan, seed 42 (`seed_given`), no HTTP, decode wall = first
token → last counted token, `t/s = (tokens-1)/wall` (== basalt's
`generated/decode_ms` under a uniform step).

## Predictions (rule 14 — each is falsifiable)

Off the served table we already have (W21-SERVED6, 4,096-context plan, greedy,
18.2 ms/token off; 55.05 / 55.01 / 52.35 t/s) and W20-SAMP's narrow sampled
path (52.42 t/s unassisted; 77.75 t/s seeded drafted on a 24-token reply):

| arm | fixture | predicted t/s | reasoning |
|---|---|---:|---|
| off/raw (T 0) | conv, prose | **54–56** | 18.2 ms step, flat 20 → 1,240 context (perfbench reads 18.219 ms at 4,096) |
| off/raw (T 0) | struct | **45–52** | 19.1 ms step at 4,096; context grows to 7,328 so the step may rise; 7,230 tokens ≈ 140–160 s |
| off/sampled (T 0.6, top_k 20) | conv, prose | **51–54** | narrow sampler 0.24 ms/token on top of the 18.2 ms step |
| auto + `INFERNO_SAMPLED_SPEC=1` | conv | **82–96** | W20-SAMP's seeded drafted 77.75 at T 0.8, 24 tokens; a 1,200-token run amortises the first-request ladder |
| auto | prose | **85–98** | prose's MTP chain is stronger than conv's on our prompts (B 107.24 vs A 99.19) |
| auto | struct | **125–165** | suffix drafter on a perfectly periodic array: accept ≈ .95+, T ≈ 7–9, round ≈ 50–60 ms |
| adaptive + `INFERNO_SAMPLED_SPEC=1` | conv, prose | **74–90** | k = 2 adaptive: T ≈ 2.3–2.6, accept ≈ .80 |
| adaptive | struct | **65–80** | k = 2 on periodic JSON: T ≈ 2.0–2.2 at a ~30 ms round |

**The claim being tested.** Our own structured prompt (32 tokens, 14 novel
value ids per ledger object) reads 89.18 t/s against basalt's 161 — 0.55×.
Basalt's struct fixture is a 7,230-token strictly periodic array, which is
what its suffix/N-gram drafter is built for (T 7.74, accept 97 %). Prediction:
on **their** prompt, our `auto` arm lands at **0.8–1.05× of basalt's 161**
(125–165 t/s) — i.e. our structured number was a prompt-shape artefact of the
comparison, not a drafter gap. If it lands below 110 t/s (0.68×), the gap is
real and the structured prompt was not the whole story.

**Controls.**
* `off/raw` greedy is the anchor: 54–56 t/s on conv/prose (18.2 ms/token).
* The sampled identity: with `seed_given` the drafted arm runs the comparing
  rule, so its stream must be the unassisted sampled stream id for id
  (fingerprint printed per run, `FIXTURE-IDENTITY` lines).
* Non-vacuity: the two `off` arms run 0 drafted rounds, `auto`/`adaptive` > 0.
