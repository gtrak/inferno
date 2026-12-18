# W9-SUFFIX — a suffix / n-gram drafter in Rust (the structured-output lever)

Lane W9-SUFFIX, slot-15, base `33d33bd` (plan: `PLAN-beat-basalt-2026-12-18.md` §2–§3 P2).
Pure Rust business logic, **no GPU kernel and no Zig change**: the verify path is the
existing `engine::mtp::run_round` over `[pending, drafts..]` and
`engine::speculate::Round::accept`, untouched.

**Default is off.** `INFERNO_SUFFIX_DRAFT` unset/0 (and `INFERNO_MTP_K` unset/0) is the
shipped decode loop: the core's plan, state and forwards are `33d33bd`'s, byte for byte.

> **Superseded in part — see §8 (W9-SUFFIX2, 2026-12-18, base `308fbcd`).** W9-ROWBOUND raised
> `mtp_k_max` to 8 (a nine-row decode form) and MTP-3 made a rejection free, so the k=8
> round the brief asked for now exists and is measured end to end. §1–§7 are the record of
> the `33d33bd` tree; §8 is the merged tree's numbers and supersedes the "k=8 needs a core
> change" item (§7.3) and the 19.6 ms marginal-row reading (§4).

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

---

# W9-SUFFIX2 — the k=8 measurement on the merged tree (2026-12-18)

Lane W9-SUFFIX2, slot-15, base `308fbcd` (W9-SUFFIX merged at `bde49cf`, then the ledger;
`308fbcd` carries W9-ROWBOUND `mtp_k_max` 4 → 8 / verify rows 5 → 9, MTP-3's reject-free
rollback + adaptive depth + step-0 band skip, W9-ROW's marginal row, SRV-5's prefix cache).
Pure Rust, no kernel or Zig change. Defaults unchanged: `INFERNO_SUFFIX_DRAFT` unset/0 is
the shipped loop.

**Verdict in one paragraph.** The k=8 round is now legal and works: on the structured
tool-calling prompt it emits **5.09 ids a round at 94.4 % draft accept** (68/72 drafts in the
measured burst) — exactly the offline prediction (5.05 ids a round), and the
reject-free rollback takes a rejection from 28.5 ms to **0.14 ms**. It still does **not**
pay more than k=4 on that prompt: **k=8 31.6–34.0 tok/s against plain 29.3–29.4 (1.07–1.16×),
k=4 35.4 (1.20×), auto (suffix 8 → MTP 2) 33.7 (1.15×)**. On prompt A's periodic output k=8
is the best arm measured on this box: **74.9–86.4 tok/s against plain 18.4–34.7 (2.2–4.7×)**,
8.86 ids a round, α̂ 1.000 at every index, 0 refills. On prompt B the suffix drafter finds 1
match in 64 rounds and `auto` reduces to MTP k=2 (20.9–24.3 against plain 11.5–23.6). The
reason k=8 does not reach 2× on the structured prompt is measured and is **the 9-row
verify's wall, not the accept**: 194–215 ms for 9 rows against 119 ms for 5 and 32.5 ms for
1 (a marginal row of **21.3 ms** on that prompt), while the same 9 rows on prompt A in the
gate regime cost **70.8 ms** (6.3 ms a marginal row over 2 rows). k=8 pays where a 9-row
window fits the pool; on the structured prompt's route set it does not.

## 1. What changed in the lane for this revival (commits on slot-15)

| commit | what |
|---|---|
| `a5cf0c2` | **`MAX_DRAFTS` is `MTP_K_MAX` (8), one spelling.** `drafter.rs` still carried its own `MAX_DRAFTS = 4`, so a k=8 suffix round was refused by the *portfolio's* assert while the core admitted it. **`INFERNO_MTP_DRAFT`** is the depth the MTP fallback proposes (default `INFERNO_MTP_K`, refused above it): with `INFERNO_MTP_K=8` for the row bound, `auto`'s MTP fallback still drafts at the measured prose optimum (k=2), not eight. Registered in `config.rs`'s foreign variables. |
| `4762242` | **The MTP seed is `Option<MtpSeed>`.** A chunked prefill leaves `state.hyper` holding only the last chunk's rows, which the Rust ABI does not report, so `run_drafted_round` takes `&mut Option<MtpSeed>`: a suffix or plain round's verify rows are known and set it, so **`auto` runs on the 1,617-token prompt at chunk 1,024 with no chunk pin**; an MTP round chosen while the seed is still `None` is refused by name (`RoundError::MtpSeedUnavailable`). |
| `b644cdd` | `suffix_measure` prints the box's load averages at both boundaries of the measured window (rule 11). A first sweep of this lane was **void** (co-tenant load 100–153, its plain arm read 7.24 tok/s); the arms below all opened and closed at load 2.1–7.1. |

## 2. Gates (merged tree, `308fbcd` + the three commits)

| gate | result |
|---|---|
| `cargo test --release -p inferno-host --lib` | **199 passed**, 1 ignored. (`engine::handles::tests::a_sequence_is_opened_stepped_reset_and_dropped_without_leaking` fails intermittently when a co-tenant holds card 0 — `driver_out_of_memory` on a 3.5 GiB co-tenant; pre-existing, passes under `tools/gpu-lock.sh`.) |
| default off, digest | `real_determinism` 16,384 ×2: **`ROW-DIGEST 0fbd2d6b82aea526`** twice, **0 of 248,320 logits differ**, top-1 279 (62.3 s + 45.4 s) |
| default off, 64 ids | `INFERNO_MTP_K=0 INFERNO_DRAFTER=plain` on S: the same 97 ids as every other arm (`cmp` clean) |
| identity: suffix k=8 == plain, id for id | **green on all three prompts**: S k=8 ×2, k=4, auto; A k=8 ×2, k=4, auto; B k=8, k=4, auto — each equal to its prompt's plain arm over the plain arm's whole 97-id stream |
| `mtp_verify` k=3 (digests on) | **green**: 49 control positions, 27 rounds checked, 4-row verify 36.5–42.6 ms, refill **0.105–0.137 ms** |
| `mtp_verify` k=8 (digests off) | ran: 9-row verify 70.8 ms, 4 rounds, refill 0.106–0.145 ms |
| `mtp_draft` k=1 | **green**: 12/12 sure positions, α̂ 16/24, draft step 1.39–1.41 ms |
| lane files rustfmt + clippy | clean |

## 3. The measurements — rank 3, four-rank layer split, 4,096 plan, warm 32 + burst 64

Every line opened and closed at load average 2.1–7.1 (`; load a/b/c -> d/e/f` in the logs).
Arms are paired (plain and drafted adjacent) or bracketed. **The plain control drifts** —
the box's own spread on the 1,617-token prompt is 24.9–30.7 tok/s and on prompt B 11.5–24.4
across identical runs — so the ratio against the bracket is the reading, not the absolute
rate; the drafted arms are stable (S k=8: 31.6 / 34.0; A k=8: 74.9 / 86.4).

### Prompt S — structured tool-calling, 1,617 tokens, chunk 1,024, row bound 8

| arm | tok/s | ms/token | 1-row step | verify | rounds | ids/round | refills (median) |
|---|---:|---:|---:|---:|---:|---:|---:|
| plain (1b, bracket) | 29.44 | 33.97 | 32.54 ms | — | 64 | 0.98 | — |
| **suffix k=8 (1b)** | **31.59** | 31.66 | 36.13 ms | 214.51 ms (9 rows) | 11 (9 suffix, 2 plain) | 5.09 | 4 × 0.14 ms |
| suffix k=4 (1b) | **35.39** | 28.25 | 34.14 ms | 119.09 ms (5 rows) | 17 (15 suffix, 2 plain) | 3.82 | 3 × 0.14 ms |
| auto = suffix 8 → MTP 2 (1b) | 33.72 | 29.66 | — | 199.16 ms | 11 (10 suffix, 1 mtp) | 5.73 | 4 × 0.14 ms |
| **suffix k=8 (2b)** | **33.99** | 29.42 | 32.89 ms | 194.02 ms | 11 | 5.09 | 4 × 0.14 ms |
| plain (2b, bracket) | 29.32 | 34.11 | 32.79 ms | — | 64 | 0.98 | — |
| plain, `INFERNO_MTP_K=0` | 30.69 | 32.58 | 31.78 ms | — | 64 | 0.98 | — |
| plain, chunk pinned 2,048 | 21.72 | 46.05 | 44.35 ms | — | 64 | 0.98 | — |
| MTP k=2, chunk pinned 2,048 | 19.05 | 52.50 | — | 119.62 ms (3 rows) | 26 | 2.38 | 9 × 0.14 ms |

Paired against the bracket (mean 29.38 tok/s): **k=8 1.07× (1b) and 1.16× (2b); k=4 1.20×;
auto 1.15×**. k=8 emits more per round (5.09 vs 3.82) but its 9-row verify costs 194–215 ms
against 119 ms for 5 rows, so the extra 1.27 ids a round costs 80–95 ms.

Accepted-length distribution: **k=8** — 5 rounds emitted 9 ids (all 8 drafts stood), 1
emitted 5, 1 emitted 3, 4 emitted 1 (2 of them no-match plain rounds): 57 ids in 11 rounds.
α̂ per draft index (marginal over the proposed drafts): **0.778, 1.000, 0.889, 1.000,
0.889, 1.000, 1.000, 1.000** — 68 of 72 drafts accepted = **94.4 %** in the burst. Suffix
match length min 3 / median 21 / max 32 over 9 of 11 rounds.
**k=4** — 12 rounds emitted 5 ids, 1 emitted 2, 4 emitted 1; α̂ 0.867 / 0.933 / 1.000 /
1.000 (57/60 = 95.0 %); 3.82 ids a round.

### Prompt A — the periodic output (16 tokens, one chunk)

| arm | tok/s | ms/token | verify | rounds | ids/round | α̂ |
|---|---:|---:|---:|---:|---:|---|
| plain (1b, bracket) | 18.41 | 54.31 | — | 64 | 0.98 | — |
| **suffix k=8 (1b)** | **74.93** | 13.35 | 152.67 ms (9 rows) | 7, all suffix | 8.86 | 1.000 ×8 |
| suffix k=4 (1b) | 63.80 | 15.67 | 78.47 ms (5 rows) | 13, all suffix | 4.92 | 1.000 ×4 |
| auto = suffix 8 → MTP 2 (1b) | 82.96 | 12.05 | 131.45 ms | 7, all suffix | 8.86 | 1.000 ×8 |
| **suffix k=8 (2b)** | **86.42** | 11.57 | 125.77 ms | 7, all suffix | 8.86 | 1.000 ×8 |
| plain (2b, bracket) | 34.70 | 28.82 | — | 64 | 0.98 | — |

**k=8 / plain: 4.07× (1b), 2.49× (2b)**; k=4 is 63.8 (3.47× / 1.84×). α̂ is 1.000 at every
index and **0 refills** — the cycle is a suffix the drafter has seen (match length min 3 /
median 30 / max 32). Here the 9-row verify (126–153 ms for 8.86 ids = 14–17 ms a token) is
cheaper per token than the 5-row one (78.5 ms for 4.92 ids = 16 ms a token): the cycle's
9 rows fit the pool.

### Prompt B — normal prose (16 tokens, one chunk)

| arm | tok/s | ms/token | rounds | suffix rounds | ids/round | refills |
|---|---:|---:|---:|---:|---:|---:|
| plain (1b) | 11.51 | 86.90 | 64 | — | 0.98 | — |
| suffix k=8 | 17.45 | 57.31 | 64 | **1** (verify 747.67 ms) | 0.98 | 1 × 0.14 ms |
| suffix k=4 | 22.76 | 43.93 | 64 | 1 (verify 117.03 ms) | 0.98 | 1 × 0.14 ms |
| auto = suffix 8 → MTP 2 | 20.92 | 47.80 | 31, all MTP | 0 | 2.00 | 21 × 0.14 ms |
| plain (2b) | 23.61 | 42.35 | 64 | — | 0.98 | — |
| auto = suffix 8 → MTP 2 (2b) | 24.33 | 41.09 | 31, all MTP | 0 | 2.00 | 21 × 0.14 ms |

No suffix drafting on prose: 1 match in 64 rounds in the suffix-only arms and **0** in
`auto` (the MTP rounds advance two ids at a time, so the matching trigram's cursor is never
reached). `auto` therefore measures MTP k=2 on this tree: **20.9 / 24.3 against a bracket of
11.5 / 23.6** — consistent with MTP-3's own B k=2 window (23.7–27.2 against 23.3–24.6). The
plain arm on B is the most variable on the box (11.51 vs 23.61 in adjacent windows).

**The one suffix round on B is a hazard worth naming**: it fires at **round 0**, before any
warm-up step has filled the pool, so its verify is fully cold — **747.67 ms for 9 rows**
(117.03 ms for 5 rows in the k=4 arm). 0.75 s of a 3.6 s burst for one rejected round. A
production portfolio wants either a minimum warm-up before suffix drafting, or a first-round
depth cap.

## 4. The offline k=8 prediction, checked

`host/tests/suffix_offline.rs` over the recorded greedy streams from this tree (`min_match`
3, `drafts` = k):

| prompt | k | offline ids/round | offline accept | measured ids/round | measured accept (burst) |
|---|---:|---:|---:|---:|---:|
| S | 4 | 3.69 | 81.4 % (70/86) | 3.82 | 95.0 % (57/60) |
| S | **8** | **5.05** | **64.7 % (77/119)** | **5.09** | **94.4 % (68/72)** |
| A | 4 | 2.46 | 89.1 % | 4.92 | 100 % |
| A | **8** | 2.82 | 76.5 % | **8.86** | 100 % |
| B | 8 | 1.00 | 0.0 % | 0.98 | 0/8 |

**ids/round is confirmed**: 5.05 predicted against 5.09 measured (S), 1.00 against 0.98 (B).
**Accept is higher in the live burst than offline** because the offline table covers the whole
96-id stream from position 0 — the first ~13 ids of S are the call's opening, where nothing
matches yet and the offline loop spends seven 1-id rounds — while the live burst is measured
after 32 warm ids, inside the repeating region (and on A after the cycle is established). The
two are different windows of the same stream, not a disagreement: the offline `emitted`
histogram for k=8 (S) has 7 rounds of 1 id in 19; the live 11-round burst has 2 plain + 2
drafted-0 rounds. What the offline prediction did get exactly right is the *depth* curve:
k=8 yields 5.05 ids a round on S, 1.37× k=4's 3.69.

## 5. The verify's marginal row: tree vs harness regime vs chunk pin

| regime | 1–2 rows | 4–5 rows | 9 rows | marginal row |
|---|---:|---:|---:|---:|
| **W9-ROW gate**, pre-MTP-3 tree (recorded) | 26.69 (2) | 41.43 (5) | — | 4.92 |
| **this tree, `mtp_verify` gate** (prompt A, 24 control steps, digest/guard off) | 26.96–26.99 (2) | 36.87–36.88 (4) | **70.84–70.89** | **4.95** (2→4), **6.80** (4→9), 6.27 (2→9) |
| same, successive 9-row verifies (the gate's wrong-draft arm) | | | **108.8 / 117.8 / 148.0** | 9.6–17.3 |
| **suffix harness, prompt A** (suffix rounds after 32 warm ids) | 27.3–46.8 (1) | 78.47 (5) | 125.8–238.3 (9) | 12.3–26.4 |
| **suffix harness, structured prompt S** | 32.5–33.6 (1) | 119.09 (5) | 194.0–214.5 (9) | **21.3** (1→5), 21.3 (5→9) |

**The tree did not widen the gap — it closed the other half of it.** The 2→4 marginal row is
**4.95 ms** on the merged tree against W9-ROW's 4.92 (the MTP-3 per-row state capture does
not show as a marginal cost in this range), the 4→9 marginal is 6.80 ms, and a rejection is
**0.105–0.145 ms** where it was 20–33 ms (`run_round`'s re-append). Its 9-row verify is
70.8 ms in the gate. (An earlier run of these gate arms printed 20–33 ms refills: that was a
**stale pre-merge test binary** in the slot's `target/`, not the tree — the rebuilt binary
reads 0.11–0.15 ms.)

**The harness regime is where the 19.6 ms lived, and it is two things.**
1. *Successive verifies climb*: in the gate, the first 9-row verify is 70.8 ms and the next
   ones (the wrong-draft arm, same forward) are 108.8 / 117.8 / 148.0 ms. A 9-row window
   routes up to 90 distinct experts a layer, so once a second 9-row verify runs with
   different rows the pool is re-fetching. My harness's median is drawn from 7+ such rounds,
   which is why prompt A reads 126–238 ms there against the gate's 70.8 (and why
   `INFERNO_SUFFIX_WARM=160` reads 201 ms, not less than 32's 126–238).
2. *The structured prompt's route set is wider than the 16-token cycle's*: same harness, same
   rounds, 5 rows 78.5 ms on A vs 119.1 ms on S; 9 rows 126 on A vs 194–215 on S — +9 ms a
   row.
3. *The chunk pin is not the cause of the marginal* (both S kernel arms ran at chunk 1,024).
   What the pin costs is the **control**: plain at chunk 2,048 reads 21.72 / 25.15 tok/s in
   the two windows against 29.3–29.4 at 1,024 (39.8–46.1 vs 32.5–34.0 ms/token, +18–36 % — a
   wider chunk takes fetch-pool slabs). The pinned MTP-k=2 arm reads 19.05 / 24.15 against
   those (0.96× / 0.88× plain), i.e. MTP k=2 alone is still not a win on the structured
   prompt. That is why the pinned pair is only read inside its own window, and why this
   revival removed the pin from `auto` (the optional seed).

**So the honest statement of the marginal row on this tree**: 4.95–6.80 ms a row while a
9-row window's working set stays resident (the gate's first verify, prompt A's cycle), and
12–21 ms a row when it does not (repeated 9-row verifies on prompt A; the structured prompt
at any 9-row window). k=8's wall is set by the second number.

## 6. Does k=8 pay?

- **Structured prompt S: no, not more than k=4.** k=8 31.6–34.0 tok/s (1.07–1.16× plain),
  k=4 35.4 (1.20×), auto 33.7 (1.15×). The drafter is not the limit — 5.09 ids a round and
  94.4 % accept are in hand — the 9-row verify is: 194–215 ms against 32.5 ms for one row.
  **If the 9-row verify cost the gate's 70.8 ms** (6.3 ms a row), the same k=8 rounds would
  be `(9×70.8 + 2×32.5 + 4×0.14)/57 = 12.3 ms/token = 81 tok/s` = **2.75× plain**; and k=4
  with a 41.4 ms 5-row verify `(15×41.4 + 2×32.5)/66 = 10.4 ms/token = 96 tok/s` = 3.3×.
  The 2× target is reachable on this prompt at either depth **once a 9-row (or 5-row)
  verify's working set stays resident**, i.e. it is a pool/verify-row question, not a drafter
  question.
- **Prompt A (periodic output): yes, clearly.** k=8 is 74.9–86.4 tok/s against 18.4–34.7
  (2.2–4.7×), 8.86 ids a round, 0 refills; the best arm measured on this box at any depth
  (MTP k=2's 48.4–50.6 on the earlier tree is behind it because the suffix drafts cost no
  model pass and the 9-row verify is amortised over 8.86 ids).
- **Prompt B (prose): the suffix drafter does not fire** (1 match in 64 rounds); `auto`
  reduces to MTP k=2, 20.9–24.3 against an 11.5–23.6 bracket, consistent with MTP-3's
  window. The one suffix round at round 0 of the suffix-only arm costs 747.67 ms (cold
  9-row verify) — a first-round cold hazard the portfolio should avoid (warm-up gate or a
  first-round depth cap).

**Recommended next step for k=8 on the structured lever**: the drafter's side is done
(accept 94 %, 5.09 ids/round, refills free). What k=8 needs is a 9-row verify whose expert
working set is resident — either a prefetch/ring over the 9 rows' routes, or a residency
budget for the verify window on the rank that holds the pool — because `5.09 ids/round` at
the gate's 70.8 ms verify is 81 tok/s (2.75× plain) and at today's 204 ms it is 32 tok/s
(1.1×). Also: fix the first-round cold hazard, and (if the pool cannot be made to hold 9
rows) prefer k=4, which beats k=8 on this prompt at 1.20×.
