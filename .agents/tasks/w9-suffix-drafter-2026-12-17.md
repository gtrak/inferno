# W9-SUFFIX — a suffix / n-gram drafter in Rust (the structured-output lever)

Lane W9-SUFFIX, slot-15, base `33d33bd` (plan: `PLAN-beat-basalt-2026-12-18.md` §2–§3 P2).
Pure Rust business logic, **no GPU kernel and no Zig change**: the verify path is the
existing `engine::mtp::run_round` over `[pending, drafts..]` and
`engine::speculate::Round::accept`, untouched.

**Default is off.** `INFERNO_SUFFIX_DRAFT` unset/0 (and `INFERNO_MTP_K` unset/0) is the
shipped decode loop: the core's plan, state and forwards are `33d33bd`'s, byte for byte.

**Verdict in one paragraph.** The drafter is built, wired as a drafter option over the
unchanged verify path, and gated: the assisted greedy stream is the unassisted stream id
for id (device-free property test + 4-rank runs), the default-off digest
`0fbd2d6b82aea526` ×2 and the 64-step ids are unchanged, and `mtp_verify` k=3 / `mtp_draft`
stay green. On a structured tool-calling prompt (1,617 tokens, three recorded
`create_invoice` calls, a fourth to record) it emits **3.82 ids/round at 81.4 % draft
accept** (k=4) and **1.17–1.44× tok/s** paired against the unassisted loop (34.8–35.7
against 24.9–29.8 tok/s); on prompt A's degenerate cycle it is 2.1–3.2× at 100 % accept;
on prompt B (normal text) it proposes in 1 round of 64 and is neutral. **The brief's
targets (accept ≥ 90 %, ≥ 2× at k=8) are not reached**, and the two reasons are measured:
(a) k=8 cannot be *verified* by this core (nine rows against the decode form's five:
`mtp_k_max = 4`, and the kernels' per-row arrays are sized at 5), so k=8 is quoted as an
**offline acceptance** number only (64.7 % / 5.05 ids a round); (b) the marginal verify row
is **19.6 ms** in this regime, not the 2.8 ms the plan prices, so a 5-row verify costs
111.9 ms (3.3× a 1-row step) and the round's gain over plain is ~2.2× ids for ~3.3× wall.

---

## 1. What was built

| file | what |
|---|---|
| `host/src/engine/suffix.rs` | `SuffixDrafter`: one n-gram index over the token history (FNV-1a of the trailing `min_match`-token gram → the bounded list of positions that gram ended at). `propose()` scans the `candidates` most recent occurrences, extends each match backwards (`max_match` cap), and returns the continuation that followed the best one, at most `drafts` tokens and never past the history's end. Deterministic from history + config. |
| `host/src/engine/drafter.rs` | `DrafterConfig` (`INFERNO_SUFFIX_DRAFT`, `INFERNO_SUFFIX_MIN_MATCH`, `INFERNO_MTP_K`; a malformed or out-of-range value is a refusal, never a default), `DrafterPortfolio::choose` (**suffix when a match exists → MTP when a depth is configured → plain step**), `MtpSeed`, and `run_drafted_round` — the round loop over the unchanged `run_round` / `run_mtp_round` / `speculate::Round::accept`. |
| `host/src/engine/mtp.rs` | one additive field: `RoundOutcome::all_finite` from the verify report. |
| `host/src/config.rs` | `INFERNO_SUFFIX_DRAFT` / `INFERNO_SUFFIX_MIN_MATCH` registered in `FOREIGN_VARIABLES` (the config test requires it; an operator exporting one would otherwise abort startup). |
| `host/tests/support/structured.rs` | the structured prompt: a `create_invoice` tool schema, three recorded calls with their `<tool_response>`s, and a fourth row to record — rendered by the checkpoint's own `chat_template.jinja` (`enable_thinking: false`) and tokenized by its `tokenizer.json`: **1,617 tokens**, 5,818 chars. |
| `host/tests/support/stream.rs`, `suffix_eval.rs` | the recorded greedy-stream file and the **offline evaluator** over it (acceptance at any depth, device-free). |
| `host/tests/suffix_measure.rs` | the 4-rank driver: arms `plain` / `suffix` / `mtp` / `auto`, warm 32 + burst 64, `INFERNO_MTP_K` is also the core's row bound, `INFERNO_SUFFIX_IDS` writes the emitted stream for the identity check. |
| `host/tests/suffix_offline.rs` | the prompt self-probe + the recorded-stream table `k = 1..=8`, `min_match = 2..5`. |

### The drafter's two stated bounds

The proposal is **the longest match among the most recent `candidates = 32` occurrences of
the trailing `min_match`-token gram** (each gram's occurrence list is trimmed to 32 ends),
`max_match = 32`. Everything else is exact: the hash only selects candidates, every
candidate's gram is compared token for token, and every extension step compares actual ids.
`min_match` is configurable (`INFERNO_SUFFIX_MIN_MATCH`, default 3).

### The bookkeeping the four ranks depend on

The portfolio's history is the sequence's rows **plus the `pending` token a round appends**:
`run_drafted_round` pushes `pending` before choosing, and pushes the round's accepted drafts
(`emitted[..emitted.len() - 1]`) after it. The choice is a pure function of (history,
config), so every rank of a layer split picks the same drafter on the same round with no
message between them. A plain round is `Sequence::verify(&[pending])` — the same one-row
forward the re-append of a rejected round uses, whose id **every** rank holds (`step`'s
argmax is the tail's alone), so the loop needs no id broadcast at all.

---

## 2. Findings the lane produced

1. **k=8 cannot be verified by this core.** `verifySequence` refuses `ids.len >
   exec.Model.mtp_rows_max` = `mtpRowsMax(INFERNO_MTP_K)` with `mtp_k_max = 4` in both
   `core/src/model/exec.zig:329` and `core/src/mem/placement.zig:722`; the kernels size
   their per-row arrays at 5 (`gemv.cu`/`gemv.zig` `gemv_shared_tokens_max`, `moe.cu`/
   `moe.zig` `staged_rows_max`, `moe.zig` `dense_row_rows_max`), and `exec.zig`'s `head_rows`
   is `[mtp_k_max + 1]`. Raising the bound to 9 rows is a Zig + CUDA change, and **not just
   bigger arrays**: `moe_dense_f32_gemm_row_rows`'s `float activation[2][5][516]` is 20.6 KB
   of shared memory, 37.3 KB total at 5 rows and **53.8 KB at 9 rows**, past the 2-blocks/SM
   budget (rule 37, `2 × 53.8 KB > 102,400 B`). Supervisor decision (recorded): cap the
   suffix depth at the engine's bound (`MAX_DRAFTS = 4`) in this lane; a k=8 arm is a
   separate Zig/kernel lane with a different design than bigger arrays.
2. **`INFERNO_MTP_K` couples the row bound to the module's placement.** A multi-row verify
   is refused at `INFERNO_MTP_K = 0`, and `INFERNO_MTP_K > 0` also walks and places the
   2,698,026,496 B MTP module on rank 3 (−811 pool slabs). Every suffix arm therefore runs
   with `INFERNO_MTP_K = 4` and the module placed but never called; the measurement is a
   same-configuration comparison (the plain control is also `INFERNO_MTP_K = 4`), and the
   module's placement cost measured neutral in W6-MTP2 (20.493 vs 20.607 ms/token, 0 cold
   fetches) and here (`INFERNO_MTP_K=0` plain 30.12 tok/s vs `=4` plain 28.19/29.84 tok/s,
   inside the box's spread). A production suffix drafter wants a row-bound switch that does
   **not** place the module — a small Zig change for that lane.
3. **The MTP seed after a chunked prefill is a real gap** (found by the S MTP arm). `state.hyper`
   holds only the **last forward walk's** rows, so `MtpSeed::after_prefill(prompt)` (row
   `prompt.len() - 1`) is valid for a one-forward prefill only. The 1,617-token prompt
   prefills in two 1,024-token chunks and the arm seeded row 1,616: the core refused it
   (`an index was past the end`). `MtpSeed::after_prefill_chunks` now refuses a multi-chunk
   prefill **by name** with the reason; the Rust ABI does not report the last walk's rows, so
   a production MTP loop over a long prompt needs that number from the core (W6-MTP2's
   `draft_prefill` has the same one-chunk assumption). The S MTP arm below pins
   `INFERNO_CHUNK_TOKENS=2048` (one chunk) to be callable at all.
4. **A longer match that runs out of continuation is worth less.** Found by the offline
   evaluator on prompt A's periodic tail: a longer match ending 4 tokens before the history's
   end supplied 3 drafts where a shorter occurrence supplied 4. Candidates are now ranked by
   **(drafts the occurrence can supply, match length)**, ties to the most recent occurrence —
   the round's value is the ids it verifies. Offline: prompt A k=4 2.34 → 2.46 ids/round,
   k=8 2.34 → 2.82; S and B unchanged. Pinned by a unit test.
5. **Pre-existing, not touched:** the base tree fails `cargo fmt --all -- --check` (unformatted
   `loaded.rs`, `mtp.rs`, `mtp_draft.rs`, `mtp_measure.rs`) and `cargo clippy` on
   `mtp_measure.rs` (`eq_op` at `assert_eq!(pending, pending)`, `collapsible_if`). The lane's
   own files are rustfmt- and clippy-clean (`cargo clippy -p inferno-host --lib --test
   suffix_measure --test suffix_offline -- -D warnings`).

---

## 3. Gates

| gate | result |
|---|---|
| `cargo test --release -p inferno-host --lib` | **174 passed**, 0 failed, 1 ignored — includes `engine::suffix`'s 12 and `engine::drafter`'s 5 (default off, longest match, incremental, the ranking rule, the selection priority, the verify-bound cap, the one-chunk seed refusal, and the **assisted == unassisted id-for-id property** over a repetitive and a hash target at k = 1/2/4 and min_match 2/3/4) |
| default off, digest | `real_determinism` 16,384 ×2: **`ROW-DIGEST 0fbd2d6b82aea526`** twice, **0 of 248,320 logits differ**, top-1 279, 58.1 s + 46.3 s |
| default off, 64-step ids | `INFERNO_MTP_K=0 INFERNO_DRAFTER=plain` on prompt S: the same 97 ids as the `INFERNO_MTP_K=4` plain control and as the first `S-plain` run (`cmp` clean) |
| assisted == unassisted, real 4 ranks | suffix k=4 (×2 on the final tree, ×2 on the earlier ranking), suffix k=2 and the default-off arm all emit the plain arm's ids id for id over its whole 97-id stream on S; suffix k=4 (×2) does the same on A |
| `mtp_verify` k=3 | **green**: 48-id control, 12 rounds an arm, ids and state digests equal to the control, 4-row verify 37–52 ms, refill 33.2 ms |
| `mtp_draft` k=1 | **green**: teacher-forced draft ids reproduce the oracle's table |

Run it (all of it, alone):
```
INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 INFERNO_MTP_K=4 \
  INFERNO_SUFFIX_PROMPT=S INFERNO_DRAFTER=suffix INFERNO_SUFFIX_DRAFT=4 \
  INFERNO_SUFFIX_MIN_MATCH=3 INFERNO_SUFFIX_WARM=32 INFERNO_SUFFIX_BURST=64 \
  INFERNO_SUFFIX_IDS=/tmp/s.ids INFERNO_SUFFIX_STREAM=/tmp/s.stream \
  tools/gpu-lock.sh cargo test --release -p inferno-host --test suffix_measure -- --nocapture
INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 INFERNO_SUFFIX_STREAM=/tmp/s.stream \
  cargo test --release -p inferno-host --test suffix_offline -- --nocapture
```
`INFERNO_DRAFTER` = `plain` | `suffix` | `mtp` | `auto` (`auto` is the engine's own rule:
suffix → MTP → plain). `INFERNO_SUFFIX_PROMPT` = `S` (default) | `A` | `B` | `16`.

---

## 4. Measurements — 4-rank layer split, 4,096 plan, rank 3, warm 32 + burst 64

All walls below are from one settled window (load average 2.1–3.4). **A first sweep was
VOID and is not quoted** (load average 80–370 from a co-tenant; its arms read 9.5–14.9 tok/s
on the same plain control that reads 28–30 settled, one arm failed on the chunked seed before
that was fixed, four timed out). Arms are paired (plain and drafted adjacent) because the
box's own spread is large: the plain control on S read 24.9–29.8 tok/s and on A 20.0–33.9
across identical runs, while the drafted arms were stable to ±1.1 tok/s (S: 33.5 / 35.3 / 34.8 / 35.7) and ±5 tok/s
(A: 62.9 / 70.6 / 61.3 / 61.3).

### Prompt S — structured tool-calling, 1,617 tokens (the lever)

The model generates the fourth `create_invoice` call: the same function name, the same ten
parameter names, the same constants (`ledger-bot`, `operations`, `EUR`, `net30`, `open`,
`VAT-20`, the fixed note) with only `amount`, `date` and `vendor` differing.

| arm | config | tok/s | ms/token | 1-row step | verify | rounds | ids/round | refills |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| plain (a1) | MTP_K=4 | 28.19 | 35.47 | 33.59 ms | — | 64 | 0.98 | — |
| suffix k=4 (a1) | MTP_K=4, min 3 | 33.49 | 29.86 | 34.33 ms | 111.53 ms | 17 (15 suffix, 2 plain) | 3.82 | 3 × 30.4 ms |
| plain (a2) | MTP_K=4 | 28.67 | 34.87 | 34.07 ms | — | 64 | 0.98 | — |
| suffix k=4 (a2) | | 35.32 | 28.32 | 31.81 ms | 112.20 ms | 17 | 3.82 | 3 × 28.5 ms |
| plain (e) | MTP_K=4 | 29.84 | 33.51 | 32.56 ms | — | 64 | 0.98 | — |
| suffix k=4 (e) | | 34.78 | 28.75 | 32.77 ms | 109.39 ms | 17 | 3.82 | 3 × 28.5 ms |
| suffix k=2 (e) | min 3 | 35.39 | 28.26 | 33.67 ms | 73.55 ms | 24 (22 suffix, 2 plain) | 2.58 | 3 × 28.5 ms |
| plain (f) | MTP_K=4 | 24.87 | 40.21 | 37.65 ms | — | 64 | 0.98 | — |
| suffix k=4 (f) | | 35.71 | 28.00 | 32.83 ms | 112.97 ms | 17 | 3.82 | 3 × 28.4 ms |
| plain, default off | **MTP_K=0** | 30.12 | 33.20 | 31.86 ms | — | 64 | 0.98 | — |

Paired suffix k=4 / plain: **1.19× (a1), 1.23× (a2), 1.17× (e), 1.44× (f)** — median 1.21×;
suffix k=2 is 1.19× (e). The drafted arms are stable (33.5 / 35.3 / 34.8 / 35.7); the ratio
moves with the plain control's drift.

Accepted-length distribution, suffix k=4 (live, a1/e/f identical): **12 rounds emitted 5 ids**
(all four drafts stood), 1 emitted 2, 2 emitted 1 with a wrong first draft, 2 were no-match
plain rounds. α̂ per draft index **0.867 / 0.933 / 1.000 / 1.000** (n = 15, Wilson 95 %
[0.62,0.96] · [0.70,0.99] · [0.80,1.00] · [0.80,1.00]); 70 of 86 drafts accepted = 81.4 %.
Suffix match length min 3 / median 23 / max 32 (the `max_match` cap) over 15 of 17 rounds.
suffix k=2: α̂ 0.909 / 0.955 (n = 22); 19 rounds emitted 3 ids.

### Prompt S — the MTP comparison (chunk pinned to 2,048 so the prefill is one walk)

| arm | tok/s | ms/token | verify | rounds | ids/round | α̂ |
|---|---:|---:|---:|---:|---:|---|
| plain (pin 2048, MTP_K=2) | 24.39 | 41.00 | — | 64 | 0.98 | — |
| MTP k=2 (pin 2048) | 21.26 | 47.03 | 94.33 ms (3 rows) | 26 | 2.38 | 0.769 / 0.769 |
| auto = suffix k=4 + MTP k=4 (pin 2048) | 24.02 | 41.63 | 159.61 ms | 15 (14 suffix, 1 MTP) | 4.07 | 0.867 / 0.933 / 0.933 / 1.000 |

MTP k=2 is **0.87× plain on structured output** (9 of 26 rounds rejected, each paying a
28.4 ms refill); the suffix drafter is the one that works there. The pin itself costs the
plain control ~19 % (24.39 vs 28–30 tok/s at chunk 1,024): a bigger chunk takes fetch-pool
slabs, so the pinned arms are only comparable within that configuration.

### Prompt A — prose whose warm burst is the degenerate cycle (16-token prompt)

| arm | tok/s | ms/token | verify | rounds | ids/round | α̂ | refills |
|---|---:|---:|---:|---:|---:|---|---:|
| plain (e) | 19.95 | 50.12 | — | 64 | 0.98 | — | — |
| suffix k=4 (e) | **62.86** | 15.91 | 80.45 ms (5 rows) | 13, all suffix | 4.92 | 1.000 ×4 | 0 |
| plain (f) | 33.94 | 29.47 | — | 64 | 0.98 | — | — |
| suffix k=4 (f) | **70.57** | 14.17 | 73.76 ms (5 rows) | 13, all suffix | 4.92 | 1.000 ×4 | 0 |
| plain (MTP_K=2, earlier) | 33.73 | 29.65 | — | 64 | 0.98 | — | — |
| MTP k=2 (earlier) | 48.43 | 20.65 | 60.68 ms (3 rows) | 21, all MTP | 2.95 | 1.000 / 1.000 | 0 |

suffix k=4 / plain: **3.15× (e), 2.08× (f)**; the suffix arms are 62.9 and 70.6 tok/s and
beat MTP k=2 (48.4) because the drafts cost nothing and four stand every round. Match length
min 6 / median 32 / max 32 — the cycle is a suffix the drafter has seen.

### Prompt B — normal prose (16-token prompt)

| arm | tok/s | ms/token | rounds | suffix rounds | α̂ |
|---|---:|---:|---:|---:|---|
| plain | 13.23 | 75.58 | 64 | — | — |
| suffix k=4 | 13.07 | 76.50 | 64 | 1 (of 64) | 0/0/0/1 |

Neutral, as it must be: 1 match in 64 rounds; the portfolio falls through to a plain step
(and to MTP when a depth is configured).

---

## 5. Offline evaluation — acceptance at k = 1…8 on the recorded greedy streams

The engine's round emits the target's own id at the first disagreement, so over a recorded
unassisted stream the assisted stream is that stream id for id; what the evaluator measures
is **how much of it a drafter would have drafted** at a depth the core cannot verify yet.
`host/tests/suffix_offline.rs`, `min_match = 3` unless stated.

**Prompt S (structured tool call, 96 ids):**

| k | ids/round | proposed | accepted | accept % | α̂ per draft index |
|---:|---:|---:|---:|---:|---|
| 1 | 1.81 | 49 | 43 | 87.8 | 0.878 |
| 2 | 2.53 | 67 | 58 | 86.6 | 0.912, 0.848 |
| 3 | 3.00 | 84 | 64 | 76.2 | 0.786, 0.821, 0.857 |
| 4 | 3.69 | 86 | 70 | 81.4 | 0.864, 0.864, 0.952, 0.857 |
| 5 | 4.00 | 96 | 72 | 75.0 | 0.850, 0.842, 0.842, 0.842, 0.737 |
| 6 | 4.36 | 102 | 74 | 72.5 | … 0.765, 0.882, 0.941, 0.882, 0.706, 0.706 |
| 7 | 4.80 | 112 | 76 | 67.9 | … |
| **8** | **5.05** | 119 | 77 | **64.7** | 0.800, 0.867, 0.867, 0.867, 0.600, 0.600, 0.600, 0.643 |

min_match 2: k=4 3.84 ids/round / 75.5 %; k=8 5.65 / 62.2 %.
min_match 4: k=4 3.31 / 77.9 %; k=8 4.36 / 62.2 %.
Accepted-length distribution at k=8: 7 rounds emitted 9 ids, 1 emitted 8, 3 emitted 5,
1 emitted 3, 7 emitted 1.

**Prompt A (96 ids):** k=4 → 2.46 ids/round, 89.1 % accept; k=8 → 2.82 / 76.5 %;
k=2 → 2.00 / 94.1 %. min_match 2: k=4 2.59 / 86.8 %; min_match 4: k=4 2.34 / 91.7 %;
min_match 5: k=8 2.59 / 96.7 %.
**Prompt B (96 ids):** k=4 → 4 drafts proposed over 96 rounds, 0 accepted; min_match 4/5:
no proposal at all.

**Why accept falls from 81 % (k=4) to 65 % (k=8) and is not the 98 % the peer engine
reports on struct:** the generated call has three varying fields interleaved with the
boilerplate (`amount`, `date`, `vendor` between constant parameters). A draft that spans a
differing field is wrong at that position and everything after it in the round is
discarded; with k=8 the continuation also runs past the end of the repeated boilerplate into
the next varying field. In the live burst on prompt A's cycle the accept is 100 % (4 of 4 drafts stand in all 13
rounds); over the whole recorded A stream, which begins with 13 non-periodic ids, it is
89–97 %. A struct output with no interleaved varying fields is the same case.

---

## 6. The modelled k=8 wall — a model, not a measurement

Prices the round with the **measured** components of this regime: 1-row step 33.6 ms,
marginal verify row **19.6 ms** (5-row 111.9 − 1-row 33.6, over 4; the 3-row verify gives the
same 20.2), refill `33.6 + stood × 19.6` ms, drafts free (suffix), and the **offline** round
structure of prompt S (rounds, rejected rounds and `Σ stood` over the rejected ones from §5).

| k | rounds / 96 ids | matched | rejected | Σ stood (rejected) | verify | model ms/token | model tok/s | measured |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2 | 38 | 34 | 11 | 4 | 73.9 ms | 31.8 | 31.4 | 35.4 (28.3 ms/token) |
| 4 | 26 | 22 | 10 | 6 | 111.9 ms | 31.8 | 31.5 | 34.8–35.7 (28.0–28.8) |
| **8** | 19 | 15 | 12 | 21 | 190.4 ms (9 rows) | **39.6** | **25.2** | not verifiable |

The model reads ~10 % pessimistic against the two measured arms (its structure is the whole
96-id stream including the first rounds, where nothing matches yet and every round emits one
id; the live burst is measured after 32 warm ids, inside the repeating region). Applied to
k=8 the same bias would put it near **35–36 ms/token ≈ plain's measured 33.5–40.2** — a wash
at best, and clearly not the 2× target: a 9-row verify costs 190 ms for 5.05 ids and 12 of 19
rounds would pay a refill.

**What would make k=8 pay** (the plan's P1 items, priced the same way):
- marginal row 19.6 → **2.8 ms** (basalt's): k=8 = 19 × (33.6 + 8×2.8) / 96 = 11.1 ms/token
  (90 tok/s); k=4 = 26 × (33.6 + 4×2.8) / 96 = 12.1 ms/token (83 tok/s).
- plus reject-free rollback (no refill): k=8 = 19 × (33.6 + 8×2.8) / 96 = 11.1 ms/token;
  with the plan's 19.94 ms step and 2.8 ms row: k=8 = 19 × (19.94 + 22.4) / 96 = 8.4
  ms/token ≈ 119 tok/s, k=4 = 26 × (19.94 + 11.2) / 96 = 8.4 ms/token ≈ 118 tok/s.
  (The plan's 6.6 ms/token assumed ~98 % accept — 7.78 ids/window; with this prompt's 81.4 %
  at k=4 / 64.7 % at k=8, k=4 and k=8 land on the same wall, so **k adaptivity matters more
  than depth** once the row is cheap.)

---

## 7. What this says about the lever, and what is left

1. **The mechanism works where structured output repeats**: 81.4 % draft accept and
   3.82 ids/round on a realistic tool-calling prompt; 100 % on a periodic output; zero on
   normal prose; no model pass and no extra state. It is strictly additive to MTP: the
   portfolio takes suffix when a match exists, MTP otherwise.
2. **Its ceiling here is the verify path, not the drafter.** The marginal row (19.6 ms) and
   the refill on a rejection are the same two terms the plan names in P1 for MTP. The
   drafter's own numbers (accept, ids/round) are already in hand at k=2…4, and k=4 pays
   1.17–1.44× on S / 2.1–3.2× on A **before** either P1 item.
3. **k=8 needs a core change** with a rule-37 answer for `moe_dense_f32_gemm_row_rows`'s
   staging array (9 rows = 53.8 KB smem), and a row-bound switch that does not place the MTP
   module. Until then the honest k=8 figure is the offline acceptance (64.7 % / 5.05
   ids/round) and the model above (25.2 tok/s at today's row cost).
4. **Not built here, deliberately:** no production wiring into `LocalEngine::serve_sequence`
   (its `Verify` arm is the server lane's seam and needs the same row-bound decoupling); no
   per-request adaptive `k` (the plan's P1.2 — the drafter makes it cheap, `choose` already
   returns the match length); no rollback change.

**Handoff for the P1 lane:** the suffix drafter's `Chosen::Suffix(SuffixMatch)` carries
`matched` (how much context repeated) and the offline evaluator turns any recorded stream
into a paired `(k, min_match) → (accept, ids/round)` table with no device, so a k policy
can be fitted before any arm is run.
