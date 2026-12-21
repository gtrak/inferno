# W17-FIRSTDRAFT — the six fixed-k=2 prompt-B p2 misses are round 1, not round 0: the MTP head itself misses " strictly" (no drafter-state defect; no code change)

Lane W17-FIRSTDRAFT (slot-20), branch `lane/w17-firstdraft` off trunk `651504a`
(= `lane/w4a8-4x`: W17-SERVED3 ledger), 2026-12-21. **Diagnosis only — no source change.**
Evidence: `.agents/notes/w17-firstdraft/` (`probe-outputs.txt`, `prompt-and-ids.txt`,
`oracle.txt`, `session.txt`, `probe_src.rs`, `tokenizer_probe_src.rs`) and the full
probe logs in `/tmp/w17-firstdraft/` (`probe.log`, `probe2.log`, `dump33.bin`).

## 0. Verdict

* **The hypothesis was wrong about the round: round 0 (the first round after
  prefill) accepts both drafts.** The six p2 misses of fixed k=2 prompt B sit
  at **round index 1 — the second round of each request**, at the transition
  `"Understood. I will"` → target `" strictly"`, draft1 `" proceed"`.
* **There is no drafter-state defect.** At the failing position (position 32,
  token `668` = `" will"`), the checkpoint's MTP head also fails when
  **teacher-forced with the true target hidden and teacher-forced draft KV**:
  * engine decode-form `h_32` (verify row 1): `25` = `":"`;
  * engine prefill-form `h_32` (33-token prompt, all 33 draft KV rows from
    `draft_prefill`): `3668` = `" apply"`;
  * independent fp32 reference `tools/mtp/mtp_acceptance.py` over the engine's
    dumped prefill `(h_32, 668)`: `25` = `":"`;
  * engine chain hidden `m_1`: `10046` = `" proceed"`;
  * target: `24660` = `" strictly"`.
  Four computations, three different wrong answers, none the target. The MTP
  head simply cannot make this content choice from `(h_32, " will")`; it is
  genuine text/draft-head accuracy, not a stale or missing state.
* **The served trace reproduces exactly in a direct four-rank probe** on the
  28-token chat-templated prompt B (ids from the checkpoint tokenizer and
  `chat_template.jinja`, `enable_thinking=false`), `INFERNO_MTP_K=2`:
  8 rounds/request, p1 8/8, p2 7/8, 1 refill/request — ×6 = the harness's exact
  counters (rounds 48, drafts 96, accepted 90, emitted 138, refills 6, p1
  48/48, p2 42/48).
* **The projected 100-crossing does not follow even if the round-1 second draft
  stood.** With a 24-token budget the request needs 8 rounds either way
  (7 rounds × 3 + the initial pending = 22 tokens < 24; 8 rounds × 3 = 24
  covers the 23 emitted tokens with one unused), and a k=2 round's draft/verify
  walls do not depend on whether its drafts stand (only the 0.105 ms
  `restore_row` refill disappears). `T_stream = 23/8 = 2.875` and the fixed
  arm's ~29.55 ms/round do not move to ~101.6 t/s. Adaptive B already never
  tests `" strictly"` as a second draft: its k=1 round 0 emits two ids and
  shifts every later round boundary so its k=2 draft1 at the same text tests
  `" will"` (which stands); its 99.18 / auto 99.34 are unaffected. The 0.19-0.24
  ms/round gap W17-SERVED3 named is still the gap; this lane closes only this
  hypothesis (added to `REFUTED.md`).

## 1. What was run

Direct `LoadedModel` probe on the released trunk, four ranks, layer split,
`INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4`, context
4,096, one lock window per probe:

| session | UTC | outcome |
|---|---|---|
| `perfbench` warm-up 6×64 (`--samples 6 --warmup 1`, `--perf-dir`) | 05:29:58 → 05:31:57 | exit 0, median **1210.459 ms** (18.92 ms/token); diagnostic only — not a quotable perf arm |
| probe1 (`probe_src.rs`, first build) | 05:33 | failed `verify: OutOfRange`: `INFERNO_MTP_K` must be 2 for the direct 3-row decode form; test-side env fix only |
| probe1, `INFERNO_MTP_K=2` | 05:56:18 → 05:57:58 | exit 0 — B-chat + B-raw traces, decode-seeded chain, interleaved verify |
| probe2, `INFERNO_MTP_K=2` | 06:01:00 → 06:02:44 | exit 0 — the round trace and teacher-forced controls |
| probe2 + `INFERNO_MTP_DUMP=dump.bin` | 06:03:35 → 06:05:13 | exit 0 — 33-token prompt prefill record extracted (`dump33.bin`) for the fp32 oracle |

Window load 1.1-1.9; ~4.3-5.8 GB free; `buff/cache` ~55-58 GB. The probe binaries
were built before each lock (`cargo build --workspace --release` 1 m 23 s green;
probe `cargo test --no-run` green on the unmodified source); both uncommitted probe
files were removed from the tree after the evidence was copied out.

## 2. The prompt and the failing trace

Prompt B through the checkpoint's template (`enable_thinking=false`) is **28
tokens** (not the raw 16):

```
ids: 248045,846,198,767,30800,11,2814,47675,25605,11,321,60445,55404,11,
     27224,11,321,30246,303,248046,198,248045,74455,198,248068,271,248069,271
```

Fixed k=2, 8 rounds, all ranks identical:

| round | start | seed (row, token, pos) | pending | drafts | verified | drafted | emitted |
|---:|---:|---|---:|---|---|---:|---|
| 0 | 28 | (27, 271, 27) | 15771 `"Under"` | 49942 `"stood"`, 13 `"."` | 49942, 13, 353 | **2** | 3 |
| 1 | 31 | (2, 13, 30) | 353 `" I"` | 668 `" will"`, **10046 `" proceed"`** | 668, **24660 `" strictly"`**, 440 | **1** | 2 |
| 2 | 33 | (1, 668, 32) | 24660 | 46839 `" adhere"`, 310 `" to"` | 46839, 310, 279 | 2 | 3 |
| 3 | 36 | (2, 310, 35) | 279 `" the"` | 2614 `" following"`, 15694 `" principles"` | 2614, 15694, 303 | 2 | 3 |
| 4 | 39 | (2, 15694, 38) | 303 `" in"` | 660 `" all"`, 14090 `" responses"` | 660, 14090, 25 | 2 | 3 |
| 5 | 42 | (2, 14090, 41) | 25 `":"` | 271 `"\n\n"`, 16 `"1"` | 271, 16, 13 | 2 | 3 |
| 6 | 45 | (2, 16, 44) | 13 `"."` | 2972 `" **"`, 1536 `"Key"` | 2972, 1536, 2601 | 2 | 3 |
| 7 | 48 | (2, 1536, 47) | 2601 `" Ass"` | 367 `"um"`, 1255 `"ptions"` | 367, 1255, 92217 | 2 | 3 |

Completion (24 tokens): `"Understood. I will strictly adhere to the following
principles in all responses:\n\n1. **Key Assumptions**:"`.

Why the p2 counts agreed with W17-SERVED3: this 8-round trace gives rounds 8,
drafts 16, accepted 15, emitted 23, refills 1, p1 8/8, p2 7/8; ×6 requests is
exactly the harness's 48 / 96 / 90 / 138 / 6, p1 48/48, p2 42/48. Every sample
runs the same greedy trace, so the six p2 misses are round 1 of each request.

**Why adaptive B shows p2 = 42/42.** Its round 0 runs at k=1 (the prior picks
k=1 while `alpha_0 = 0.5`), emits `[49942, 13]`, and its round 1 starts at
position 30 with `pending = 13`, seed `(h_29, 49942, 29)`. Its chain then
proposes `" I"` then `" will"` — both stand — and round 2 begins with
`" strictly"` already a target token at position 33. It never asks the head to
draft `" strictly"`, so the fixed and adaptive traces diverge after round 0 and
adaptive's 42 k=2 rounds are not the fixed arm's rounds.

## 3. Teacher-forced controls: the head misses with the true hidden

At round 1, manual re-run after round 0 accepted both drafts:

```
MANUAL r0: pending 15771 -> drafts [49942, 13], verify -> [49942, 13, 353]
MANUAL r1: seed(row 2 = target h_30, token 13, pos 30)
  step0 pos30 token 13   -> 353  " I"        (pending, right)
  step1 pos31 token 353  -> 668  " will"     (draft0, right)
  step2 pos32 token 668  -> 10046 " proceed" (draft1, wrong; target 24660 " strictly")
  verify [353, 668, 10046] -> [668, 24660, 440]
```

Teacher-forced controls at the same text (all four fail to produce `24660`):

| control | hidden at pos 32 | draft KV context | prediction |
|---|---|---|---|
| engine decode-form verify row 1 (`seed_draft(1, 32); draft_step(668)`) | target `h_32` (decode form) | actual mixed chain rows 0..31 | `25` = `":"` |
| engine prefill-form 33-token prompt, `draft_prefill` then `seed_draft(32, 32); draft_step(668)` | target `h_32` (prefill form) | all-teacher-forced prefills rows 0..32 | `3668` = `" apply"` |
| fp32 oracle `tools/mtp/mtp_acceptance.py --positions 1` on the dumped 33-token prefill record | target `h_32` (prefill form, fp32) | all-teacher-forced, fp32 reference | `25` = `":"` (0/1; `first ids [24660]`, `draft ids [25]`) |
| engine chain | module hidden `m_1` | actual mixed chain rows | `10046` = `" proceed"` |

Control that passes in the same sequence: `TF pos31` with target `h_31` and
token `353` predicts `668` (`" will"`), matching `verified1[0]`; `TF pos33`
predicts `440`, matching `verified1[2]`. So the teacher-forced path is healthy
one position earlier/later; position 32 is a genuine head failure. The
decode-vs-prefill `h_32` disagreement (`":"` vs `" apply"`) and the three
distinct wrong answers indicate a low-margin token for the draft head, not a
state read.

Code inspection for the hypothesised mechanisms (`host/src/engine/{drafter,mtp,
local}.rs`, `core/src/model/{exec,loaded,state}.rs`):

* the round's index-0 step **is** an advance (`draft_advance` →
  `exec.draftStep` with `out_token = null`); there is no missing pre-draft pass;
* after prefill the seed is `MtpSeed::after_prefill(prompt)` = row `len - 1`
  = 27, token `prompt[27]` = 271, position 27; `draft_prefill` filled draft KV
  rows 0..27;
* the draft pass's writes to `state.hyper` touch row 0 only
  (`copy_d_to_d` of `hyper` bytes and `launchInject` with `tokens = 1`), so row
  27 stays the target hidden; `seed_draft` asserts `hidden_row < last_rows`
  and row 27 is valid after a one-walk 28-token prefill;
* after every verify, `seed_draft(stood, position - 1)` reads the verify row
  `stood` (target `h` of the last accepted token); round 0's verify left rows
  0/1/2 = target `h_28/h_29/h_30`, and round 1's seed row 2/token 13/pos 30 is
  exactly `(h_30, prompt token at 30)`; its step0 predicts the pending token
  353 correctly (`MANUAL r1 step0 pred 353`), confirming the seed;
* `draft_prefill`'s last id (332 on the 28-token prompt) is not pending 15771,
  but that row is never sampled — step 0 is `draft_advance` — and its hidden
  `m_0` feeds step 1 as designed.

No state mechanism explains the miss.

## 4. Projection note

The brief's "if those 6 first-round second drafts stood, T = 3.0 at R ≈ 29.5 →
~101.6 t/s" does not hold on either count: the failures are round 1, not round 0;
and at a 24-token budget the fixed arm still runs 8 rounds (23 emitted tokens =
ceil(23/3) rounds, and 7 rounds emit only 22 total including the initial pending),
with the same 3-row verify and 3 draft passes per round. Removing the six
0.105 ms refills is ~0.02 ms/round at most. Fixed k=2 B stays ~97.3 t/s and
adaptive B ~99.2 t/s. The remaining route to 100 is the wall's 0.19-0.24 ms/round
(W17-SERVED3 §3), not this hypothesis.

## 5. Gates / status

* No source changed: no identity/KLD/wall gate applies. The workspace release
  build and both probe builds compiled green; the one real perfbench warm-up
  (6×64) ran green at 05:29:58-05:31:57 (median 1210.459 ms).
* One probe run failed on test setup (`INFERNO_MTP_K` unset → verify
  `OutOfRange`), re-run with `INFERNO_MTP_K=2`; no engine fault.
* Lane closed with no code change; the hypothesis is registered in
  `.agents/tasks/REFUTED.md` under speculation/drafter.
