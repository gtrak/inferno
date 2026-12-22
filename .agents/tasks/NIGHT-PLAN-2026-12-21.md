# NIGHT PLAN — 2026-12-21 → 12-22: close the perf gap · production parity · tech-debt sweep

Operator directive: close the perf gap, reach production parity, do a tech-debt sweep.
Worker model (operator, 12-21 ~23:30): `synthetic/hf:deepseek-ai/DeepSeek-V4.1-Flash-1214:xhigh` for all new dispatches/resumes going forward (Wave A lanes were launched on opencode-go).

Trunk at plan time: `0e9935b` (W19-OPTSET merged; W19-HC8FLIP in flight in slot-15 flipping
`INFERNO_HYPER_HC8` default `off` → `down`).

## 0. Where we stand when the hc8-down flip lands (measured + projected)

| | ours (projected after hc8 `down`) | basalt (same box, 12-19) | gap |
|---|---:|---:|---|
| served prose (B) | 105.0 → **~106.5–107** | 101.8–102.7 | **lead +3.8** |
| served structured (auto) | 77.7 → ~77–78 | 161–184.5 | **−84…−107** (drafter T 2.58 vs 7.74) |
| served conv (A) | 89.0 → ~90 | 104.5–121 | −15…−31 (T 2.30 vs 3.50) |
| raw (spec 0) | 55.0 → ~56.2 (18.2 → ~17.8 ms/tok) | 58.7–59.6 (16.8–17.0) | −2.5…−3.4 |
| prefill per 16k chunk | 6,006 t/s | 4,800–6,144 served-log | lead |
| quality (T=66) | **0.05522** (inside bar) | 0.05568 | inside |

Remaining perf pools (all measured, `.agents/tasks/BASALT-KERNELS-2026-12-21.md` §8 + room tables):
verify room 8.0 ms at rows 3: dense q8 projections **2.0–2.6** (small-N MMA — our MMA kernels
exist but are gated at tokens ≥16/64), GDN recurrence **0.737**, hyper bf16 **~1.3** (up 0.70 +
down 0.48 + norm 0.16, bit-identical), W4A8 routed rows+combine **0.76**, attn rows MMA 0.25,
GDN a/b 0.18. Draft loop: realistic remainder <0.15/round. Raw gap after hc8: ~0.8–1.0 ms (room
~2.5 ms fragmented + ~1.0 ms launch/gap; graph/PDL measured 0.19–0.27 → closed, see
`DESIGN-simple-architecture-2026-12-21.md`).

---

## 1. Track A — close the perf gap (served speed)

| id | item | pool / target | gate | lane |
|---|---|---|---|---|
| **A1** | **hyper bf16 multi-row tiles + fold the 97 norm launches** (port `gr_up_multi` one-warp-per-full-4-stream-row weight-stationary shape; `gr_down_staged` cp.async half-stream tile) — bit-identical | ~1.3 ms verify rows → B ~+2.5–3.5 t/s (~109–110) | bit-identical: digest ×2, ids, identity k3, walls k=1/2/4, burst, tests | **W20-HYPERTILE** (slot-16, dispatched) |
| **A2** | **small-N int8 MMA tile for the dense verify-rows projections** (reuse `gemv_q8_rows_mma32_*` arithmetic + Q8_1 plane; M=16/32 × N=8; pair and qsplit forms) | ~2.0–2.6 ms verify room → B +5–7 t/s | KLD arm (T=66 100-chunk; our prefill Q8_1 arm read +0.0005 — margin 0.00046 is thin: measure first, fall back to bit-identical staging if it fails) | W20-MMATILE (wave B) |
| **A3** | **GDN recurrence 4-row-group / 32-state-register rewrite** (cluster-free 512-thread block first) | 0.737 ms | KLD arm for k-split (fp32 sum order); bits-identical variant first | W20-GDNREC (wave B) |
| **A4** | **structured/conv drafter acceptance** — read basalt's `src/spec/suffix_drafter.cpp` (106 lines) + `draft_policy.cpp` (255) + how their block drafter (`dflash`) drives T 7.74; improve our suffix matcher / draft policy (structured suffix hits only 24/72 rounds today) | structured 77.7 → 110–150+; conv 89 → ~100 | served window Δ; digest/ids unchanged (drafter never changes output) | **W20-DRAFTER** (slot-20, dispatched) |
| **A5** | small kernels: GDN a/b unrolled (0.15–0.20, bit-identical), W4A8 routed rows + combine fold (0.61+0.15, KLD), attn rows MMA (0.20–0.30, KLD) | ≤0.6 ms each | as listed | wave B/C |

## 2. Track B — production parity (from `SPEC-production-server-2026-12-17.md` / `PLAN-…-12-18.md`)

| id | item | why it matters | lane |
|---|---|---|---|
| **B1** | **sampled speculation** (p/q acceptance min(1,p/q) + residual max(p−q,0), drafter q capture, allow sampled requests through `speculation_refusal`; basalt does this on narrow top-k/top-p lists — `src/kernels/cuda/sampler.cu` `drawn_pick`) | today a sampled request runs **unassisted** (no MTP/suffix) — the server's default users get none of the speed | W20-SAMP (wave B) |
| **B2** | **long-context cliff** — 262k ctx prefill 646 t/s vs 6,006 at 16k: measure on today's trunk, then one arm (BACKLOG: walk 512 at 262k; state 1.29 GiB decomposition; gather locality; persisted hot set) | the SPEC's workload is agentic coding 10k→200k | W20-LONGCTX (wave B) |
| **B3** | **CPU vision (P4)** — port basalt's `src/vision/{encoder_cpu,gemm_cpu,gemm_cpu_avx512,preprocess,mmproj,video,mrope_positions}.cpp` (~2k lines MIT), load `model.visual.*` (333 tensors, qwen4_exp_vision 27×1152→2560), splice projected embeddings at image tokens (mRoPE already in core), server image inputs | multimodal parity with basalt; CPU-only, ~1 s/image, no GPU lock | W20-VISION (wave B/C) |
| **B4** | ops/soak (P5): soak/trace-replay run, release packaging + user docs, model tooling | "real production" | later wave |
| **B5** | concurrency slots (P2) — engine serves a FIFO queue one at a time | operator withdrew concurrency as an objective — **do not start without operator asking** | — |

## 3. Track C — tech-debt sweep

| id | item | note |
|---|---|---|
| **C1** | **bisect/fix the 9 pre-existing `test-gemm-gemv` int8/q8 failures** on trunk | recorded in every lane since W14 |
| **C2** | **fix the pre-existing `test-gpu-support` failure** (`model.glue` out_proj gemv test pinned to the f32 scale layout; a fix exists on lane/w17-attnfold `244b1fe`) | port the test fix |
| **C3** | **fix tool wording**: `qualitygate.rs` / `kld-t-sweep.sh` call T=66 "basalt's condition" — basalt's gate is T=3 decode-path int8-KV (IND-1 §3); note both conditions in the tool output | doc/string fix |
| **C4** | refresh `BACKLOG.md` stale numbers/rows; update `REFUTED.md`/design/ledger index; audit dead env switches/probes; remove stale branch worktrees if the operator agrees | housekeeping |
| **C5** | after the hc8 flip: record the new default digest, update REFUTED/DESIGN/env docs (`INFERNO_HYPER_HC8` default `down`), note in NIGHT-LEDGER | after W19-HC8FLIP reports |

## 3b. Queued after the optimisation wave: the massive cleanup — `.agents/tasks/PLAN-cleanup-2026-12-22.md` (P0 inventory → P1 deletions → P2 structural refactors → P3 repo housekeeping).

## 4. Wave schedule (one GPU lock — lanes queue on it)

- **Wave A (dispatch now):** `W20-HYPERTILE` (slot-16), `W20-DRAFTER` (slot-20), `W20-DEBT` (slot-18 —
  bisect/fix/grep work; GPU tests queue like everyone).
- **Wave B (when A reports / slots free):** `W20-MMATILE` (A2, KLD), `W20-SAMP` (B1), `W20-LONGCTX` (B2),
  `W20-VISION` (B3, CPU-only).
- Every lane: commits on its lane branch, merges by orchestrator; note + ledger; gates per AGENTS.md;
  no commit into the measuring tree; clear slot caches (rule 42); `timeout` on every run.

## 5. Grading (what "tonight worked" means)

- Track A: B ≥ 109–110 (struct ~+2.5–3.5 from A1), structured ≥ 110 (A4), raw ≥ 57, conv ≥ 95;
  nothing regressed on the served table; every arithmetic change inside the 0.05568 bar.
- Track B: sampled speculation green (identity + sampled-token correctness test + served sampled speed);
  long-context arm measured; vision lane either landed or a complete design with the port done.
- Track C: `test-gemm-gemv` and `test-gpu-support` green on trunk (or failures explained and pinned);
  tool wording fixed; docs consistent with the flipped default.
