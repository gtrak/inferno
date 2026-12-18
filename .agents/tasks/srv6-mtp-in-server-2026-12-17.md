# SRV-6 — MTP in the server: the drafted decode loop wired into `LocalEngine`

Slot 16, 2026-12-18. Base `308fbcd` (MTP-3 merged). Commits on top:
`0e1f810` (the `[speculation]` configuration and the drafted loop's device seam),
`993a950` (`LocalEngine`'s drafted decode loop, the rank round commands, the
speculation metrics), `78e1f98` (the HTTP identity gate and the throughput
harness), and the commit carrying this note.

**No default is flipped.** `[speculation] enabled` defaults to **false**, the
core's decode-form row bound (`INFERNO_MTP_K`) is written as `0`, and the decode
loop is the one it was: `ROW-DIGEST 0fbd2d6b82aea526`, 65 decode ids identical
over seven runs, the recorded greedy chain on prompt A.

---

## 0. Verdict

The speculative round is now a served path: a greedy `/v1/chat/completions`
stream with speculation on (`k = 2`, adaptive, `drafter = auto`) is the
unassisted stream **id for id** on prompt A, prompt B and a structured prompt,
with one SSE delta per token (never one per round), and the engine publishes the
acceptance, ids a round, depth, refill, draft and verify walls it paid.

Measured end to end over HTTP in one window (load 2.0-3.5, 4,096-token plan,
19-32 token turns, medians of six samples, the control bracketed at both ends):

| prompt | arm | TTFT ms | TPOT ms | decode tok/s | vs control |
|---|---|---:|---:|---:|---:|
| A | off | 524.6 | 20.1 | 49.82 | — |
| A | mtp k=2 adaptive | 583.7 | **16.2** | **61.71** | **1.24×** |
| A | suffix k=4 | 546.9 | 20.0 | 50.00 | 1.00× |
| A | auto | 584.7 | 16.2 | 61.82 | 1.24× |
| B | off | 536.5 | 20.1 | 49.75 | — |
| B | mtp k=2 adaptive | 597.6 | **12.7** | **78.93** | **1.59×** |
| B | suffix k=4 | 559.2 | 20.0 | 49.92 | 1.00× |
| B | auto | 597.8 | 12.6 | 79.06 | 1.59× |
| structured | off | 440.3 | 21.1 | 47.40 | — |
| structured | mtp k=2 adaptive | 747.2 | 17.9 | 55.88 | 1.18× |
| structured | suffix k=4 | 464.2 | 20.1 | 49.86 | 1.05× |
| structured | auto | 748.4 | 18.1 | 55.32 | 1.17× |
| A | off (bracket) | 524.9 | 20.1 | 49.65 | +0.6 % on the control |
| B | off (bracket) | 536.8 | 20.1 | 49.87 | +0.6 % |
| structured | off (bracket) | 440.1 | 21.0 | 47.69 | +0.6 % |

**What the table says and what it does not.**

* **The decode rate is up 1.18-1.59× on MTP at `k = 2` adaptive** (2.21 ids a
  round, acceptance 0.800, mean depth 1.52, 56 refills at 0.106 ms), and the
  control reproduces itself within 0.6 % across the bracket (rule 16 holds in
  this window).
* **TTFT grows with the prompt, not with the turn.** MTP pays +59 ms on the two
  16-token prompts and **+307 ms** on the ~200-token structured prompt: that is
  the draft module's KV fill over the prompt (one draft step a prompt row,
  1.57 ms a prompt token, `inferno_gpu_local_spec_draft_prefill_ns`). At the 4 k
  plan this is cheap because these prompts are short. At a 1,024-token chunk a
  1,000-token prompt would pay ~1.6 s of TTFT — this is the shipped cost of the
  draft module and it is published, not hidden.
* **The suffix drafter is neutral on prose and +5 % on the structured prompt**
  (acceptance 0.500 over 224 drafts, 1.26 ids a round, mean depth 0.52: half its
  rounds have no repeated suffix to propose and run the plain one-row round).
* These are 19-32 token turns on a 4,096-token plan, one stream at a time, with
  the expert pool warm after one warm-up request. **The absolute rates are not
  quotable for the 262,144-token plan or for long turns**; the ratios inside the
  window are.
* The counters an arm publishes include its warm-up request; the timings above
  do not.

---

## 1. The configuration (`[speculation]`)

`host/src/engine/drafter.rs` (`SpeculationConfig`, `DrafterChoice`) is the
server's whole surface, embedded as `config::Config.speculation` and validated
in `Config::validate`:

```toml
[speculation]
enabled = false          # the decode loop before it, byte for byte
k = 2                    # the deepest MTP round (1..=4, MAX_DRAFTS)
adaptive = true          # pick each round's depth from the request's acceptance
drafter = "auto"         # mtp | suffix | auto
suffix_depth = 4         # drafts one suffix proposal may carry
suffix_min_match = 3     # shortest trailing suffix that earns a proposal
```

`SpeculationConfig::portfolio()` drops the drafter that was not selected (so
`choose()` cannot pick it), and `row_bound()` is the core's `INFERNO_MTP_K`:

| drafter | portfolio | row bound (`INFERNO_MTP_K`) |
|---|---|---|
| `mtp` | `mtp_k = k`, `suffix_drafts = 0` | `k` |
| `suffix` | `mtp_k = 0`, `suffix_drafts = suffix_depth` | `suffix_depth` |
| `auto` | both | `max(k, suffix_depth)` |

A suffix round verifies `depth + 1` rows as much as an MTP round does, so a
suffix-only deployment still asks the core for the rows (which places the draft
module on rank 3 and never calls it — W9-SUFFIX's measured-neutral placement).
A malformed depth is a refusal (`Config::validate`, and `LocalEngine::start` for
callers that build `LocalConfig` directly), never a clamp.

**`INFERNO_MTP_K` is written by the engine, not read from the operator's shell.**
The core reads it at plan time (`placement.mtpKRequested`, which places the
module and sizes its KV and indexer) and at bind time (`exec.Model.initLoaded`,
which sets `mtp_rows_max`), and there is no ABI for it: `open_cluster` writes
`config.speculation.row_bound()` before `Session::open`. `0` — the default — is
the unassisted plan and forward, byte for byte. The `unsafe { set_var }` is on
the engine thread before the plan opens and before any rank worker exists.

---

## 2. The engine path

### 2.1 The rank worker protocol

Three commands carry a round across the four ranks (`host/src/engine/local.rs`):

| command | worker calls | reply |
|---|---|---|
| `Round { pending, drafts }` | `mtp::run_round` — the `[pending, drafts..]` verify, the accept rule and the reject-free `restore_row` | `Rounded { outcome, position }` |
| `MtpRound { pending, last_row, last_token, last_position, k }` | `mtp::run_mtp_round` — the `k + 1`-step draft chain (a four-rank band rendezvous a step) and its verify | `MtpRounded { round, position }` |
| `DraftPrefill { prompt }` | `mtp::draft_prefill` — the draft module's KV filled teacher-forced over the prompt | `DraftPrefilled { steps, elapsed_ns }` |

`run_round` now takes an empty `drafts` slice: it is the plain one-row round
(`[pending]`, the argmax a single-token step produces), so the drafted loop's
plain arm and the suffix arm are the same call. Every rank runs the same
command and computes the same ids (`verify`'s per-row argmax is reduced inside
the banded head, so all four hold every id); the driver takes the tail's answer
and **checks the peers agree** — a disagreement about `drafted`/`emitted` is a
divergent sequence and fails the cluster.

### 2.2 The drafted loop

`engine::drafter` gained a `RoundDevice` trait (the policy's device half) and
`run_drafted_round` is now generic over it:

* `impl RoundDevice for Sequence<'_>` is the rank thread's own model — what
  `suffix_measure` and the device-free gate drive;
* `local::ClusterRounds` is the engine thread's four-rank cluster: each call is
  one command, its failure kept as `ServeFailure` (so `lost` still poisons the
  engine) and reported to the policy as `RoundError::Cluster`.

One implementation of the bookkeeping (choose → device → accept → seed →
history), so the gate that says "the assisted stream is the unassisted stream"
(`engine::drafter::tests::the_drafted_loop_emits_the_unassisted_stream_id_for_id`,
over a device-free `FakeTarget`, suffix / MTP fixed / MTP adaptive / auto, right
/ wrong / alternating heads, two targets) covers the served loop.

`DrafterPortfolio` owns the per-request adaptive depth: `with_adaptive` seeds an
`AdaptiveDepth::new(k)`, `choose()` asks it for the MTP arm's depth
(`RoundCost::MEASURED`), `observe()` records **only MTP rounds** (a suffix round
is no evidence about the module's head), and the configured `k` is the ceiling.

`run_drafted_round` also takes `max_drafts`, the deepest round the sequence's
position has room for (`context − position − 1`): a deeper choice is clamped and
a round with no room is a plain one-row round, so a round never appends rows
past the plan's context.

### 2.3 The decode loop

`run_open_sequence` keeps one emission path: the unassisted loop queues one
`(id, row)` at a time, a drafted round queues its `1..=k + 1` accepted ids, each
with the row it occupies, and the queue is streamed **one `EngineToken` a
token** (`TOKEN_FLAG_FIRST` on the first, `TOKEN_FLAG_FINAL` on the last). So
the transport emits one SSE delta a token and never one a round, and
`usage.completion_tokens` is the emitted tokens.

Two refusals, both the request's own properties (`speculation_refusal`), and
both fall back to the unassisted loop with the reason logged:

* **`temperature > 0`** — the accept rule (`speculate::Round`) is a greedy rule;
* **a prompt that prefilled in more than one forward** — the draft module's KV
  fill and the round's seed read the prompt's hidden rows (`state.hyper`), which
  only the *last* forward leaves; the prefill answer now carries `chunks` and the
  rows the last command carried, and the loop requires `chunks == 1 &&
  rows == prompt.len()`.

The seed is `MtpSeed::after_prefill(prompt)` (the prompt's last row), valid
because of the second refusal. The draft module's KV is filled once per request
when the portfolio can choose the module (`portfolio.mtp_k > 0`).

### 2.4 Metrics (`inferno_gpu_local_spec_*`)

Sums: `rounds`, `drafts`, `accepted`, `emitted`, `refills`, `refill_ns`,
`draft_ns`, `verify_ns`, `draft_prefill_ns`. Ratios, computed from the sums so a
scrape cannot see a mean of two windows (and zeros, never NaN, before the first
round): `acceptance` (accepted / proposed), `tokens_per_round` (emitted /
rounds), `depth` (mean drafts a round ran at — 0 for a plain round), `refill_ms`
(mean rollback wall of a rejected round). `/metrics` re-exports them as
`inferno_gpu_*`; `/v1/stats` carries them under `engine_metrics`.

What the arms published in the throughput window (counters include each arm's
warm-up requests: 3 prompts × 7 requests):

| arm | rounds | drafts | accepted | acceptance | ids/round | depth | refills | refill ms | verify ms | draft ms | draft prefill ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| off | 0 | 0 | 0 | — | — | — | 0 | — | 0 | 0 | 0 |
| mtp k=2 adaptive | 231 | 350 | 280 | 0.800 | 2.21 | 1.52 | 56 | 0.106 | 11,656.9 | 752.7 | 2,551.5 |
| suffix k=4 | 427 | 224 | 112 | 0.500 | 1.26 | 0.52 | 28 | 0.106 | 15,493.4 | 0 | 0 |
| auto | 210 | 455 | 301 | 0.662 | 2.43 | 2.17 | 77 | 0.104 | 11,815.3 | 594.6 | 2,550.9 |

`draft` is zero in the suffix arm because the module is never called. The
refill stays at the ~0.1 ms reject-free `restore_row` measured by MTP-3 (rule 16
of the note: `refills` is the count of rounds a draft did not stand in).

---

## 3. Gates

All runs on the committed tree, each alone under `tools/gpu-lock.sh`.

| gate | result |
|---|---|
| **HTTP identity** `server/tests/mtp_server_identity.rs` (two engines loaded in turn: speculation off, then `k = 2, adaptive, drafter = auto, suffix_depth = 4`) | **green, 144.7 s**: ids identical at the engine boundary on prompt A, prompt B and the structured prompt; SSE text, delta count, `usage.completion_tokens` and `finish_reason` identical; delta count == the tokenizer's own count over the emitted ids (19/19, 24/24, 32/32 = per-token emission); raw prompt A is `279, 2614, 10895, 11, 321, 3019, 25522, 1518` in both arms; the off arm's `spec_rounds` is 0; the on arm ran **70 rounds, 161 ids, 91 drafts accepted (0.607), 2.30 ids/round, depth 2.14, 30 refills at 0.109 ms, draft prefill 776.5 ms** |
| **Throughput** `server/tests/mtp_server_throughput.rs` | **green, 439.2 s**, table above; every arm's text and token count equal the control's on all three prompts; control bracketed within 0.6 % |
| **k = 0 default unchanged** `real_determinism` 16,384 | **green**: `ROW-DIGEST 0fbd2d6b82aea526` ×3, 0 of 248,320 logits differ, top-1 279 (234.6 s) |
| **64 ids** `perfbench --scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1` (`INFERNO_DECODE_IDS=1`) | **green**: the same 65 ids in all seven bursts, starting `279, 2614, 10895, 11, 321, 3019, 25522, 1518, 4237, 866, 1970, 25, 248046, …`; warm step **19.94-20.14 ms/token** (cold first burst 84.4 ms) |
| **`mtp_verify` k = 3** (`INFERNO_MTP_K=3 INFERNO_MTP_VERIFY_STEPS=24`) | **green**: 25 control positions, 13 rounds checked, state digests equal to the control after every rollback, refill 0.080-0.136 ms, ids equal to the recorded chain (50.4 s) |
| **`mtp_draft` k = 1** | **green**: 12/12 sure positions matched the oracle, 8 mid ties (1 runner-up), 4 coin flips (1 runner-up), teacher-forced α̂ 16/24 (oracle 17/24), draft step **1.41 ms** (module 0.76 + band 0.65) (43.1 s) |
| **suffix identity** `suffix_measure` plain vs suffix k = 4 on prompt S | **green**: the two streams identical (33 ids, `cmp` clean); plain 24 rounds at 29.07 tok/s, suffix 7 rounds (5 suffix, 2 plain) at **40.33 tok/s** (1.39×) (79.3 s + 80.4 s) |
| **the prefix cache, unbroken** `server/tests/prefix_cache_engine.rs` (real checkpoint, `INFERNO_CHECKPOINTS=8` in the test) | **green**: cold 23,894 ms vs hit 1,527 ms, `cached_tokens` 2,048, 2 hits / 1 miss, 1 banked + 1 parked block, every `spec_*` counter 0 on the default configuration (68.9 s) |
| `cargo test -p inferno-server --test local_engine` (real checkpoint) | **green**: ready 47.6 s, greedy chain the recorded one, stop string after 3 tokens, cancel, sampling repeatable (62.0 s) |
| `cargo test -p inferno-host --lib` | **204 passed, 0 failed** (with the four cards to itself; the tiny-fixture test opens a device context) |
| `cargo test -p inferno-server` | **all green** (8 + 0 + 8 + 6 + 19 + 1 + 1 + 1 + 1 + 2) |
| `cargo clippy --workspace --all-targets -- -D warnings` | **clean** |
| `cargo fmt --all -- --check` | **clean** |

New unit tests: `speculation_refusal` (the two refusals), the speculation metric
ratios (zeros before the first round, the sums and their quotients),
`SpeculationConfig::portfolio/row_bound/validate` for the three drafters and
five out-of-range refusals, the portfolio's adaptive wiring (a standing head
reaches the ceiling, the portfolio answers the depth rule's own pick, a fixed
portfolio holds its depth, a suffix-only portfolio never asks for a module
depth), the `max_drafts` clamp (including the plain fallback at 0), and the
drafted loop's identity gate over `FakeTarget`.

---

## 4. What is not done, and what to know before deploying it

1. **A prompt longer than one forward runs unassisted.** `speculation_refusal`
   refuses speculation when the prompt prefilled in more than one forward: the
   draft module's KV fill walks `MTP(h_i, prompt[i])` with `h_i` read from
   `state.hyper`, which holds only the last forward's rows, and the seed row is
   the prompt's last row. At the 4 k plan the chunk bound is 1,024 tokens, so
   **any prompt over 1,024 tokens runs unassisted** — and with the prefix cache
   on, so does any prompt whose last command is a tail chunk rather than the
   whole prompt. Lifting this needs either a draft KV fill that streams the
   prompt's chunks with the hidden rows captured as it goes, or an ABI call that
   reports the seed's hidden row for a chunked prefill (the seam
   `MtpSeed::after_prefill_chunks` names). **This is the one functional gap a
   production deployment would hit immediately.**
2. **The draft module's KV fill is a TTFT cost linear in the prompt** —
   measured 1.57 ms a prompt token (16 tokens: ~60 ms; ~200 tokens: +307 ms;
   a 1,000-token prompt would be ~1.6 s). It is published as
   `inferno_gpu_local_spec_draft_prefill_ns`. No batched draft-prefill exists:
   `draftStep` is the `tokens == 1` decode form.
3. **Greedy only.** A `temperature > 0` request runs unassisted; the API surface
   does not say so per response, only the engine log
   (`"the request runs unassisted"`, `reason = "a sampled request runs
   unassisted"`). If the API should carry it, that is a product decision.
4. **Rank 3 pays the draft module** (811 pool slabs, 2.7 GB) whenever the row
   bound is above 0 — including a suffix-only deployment. Measured neutral in
   W6-MTP2; the 4-session 262 k budget still does not fit with it (D5).
5. **The measurement window is not the production plan**: 4,096 context, 19-32
   token turns, one stream, load 2.0-3.5, and the box was shared with slot-15
   (which held the GPU lock in a loop for the first ~40 min of this lane; the
   host-lib tiny-fixture test fails with `driver_out_of_memory` while that is
   true — co-tenancy, not a code fault).
6. **`INFERNO_MTP_K` is process-global.** Two `LocalEngine`s in one process
   cannot run different row bounds at once (the identity test loads them one
   after the other, and each writes its own before its plan opens).
7. The plans' gate 4 (adaptive-k unit test: α = 0.95 → k = 4, α = 0.3 → k = 1,
   never above `mtp_rows_max − 1`, a slot's k independent of another's) is
   `speculate::AdaptiveDepth`'s existing tests plus the portfolio wiring test
   here; the "independent slots" half is vacuous while `LocalEngine` serves one
   request at a time.

---

## 5. The merge with W9-SUFFIX2 + MTP-4 (`1d8fddc`)

Main gained `W9-SUFFIX2` (`e3f0811`: `MAX_DRAFTS = MTP_K_MAX` = 8 drafts / 9
verify rows, `DrafterConfig.mtp_draft_k` = `INFERNO_MTP_DRAFT` the portfolio's
MTP fallback depth, `MtpSeed::after_prefill_chunks` returning `Option`, and
`RoundError::MtpSeedUnavailable` for an MTP round with no seed) and `MTP-4`
(`a564277`: `speculate::AdaptiveDepth` re-fit — chain-product
`expected_tokens`, a rolling-mean acceptance with rate 0.25 and a `[f64;
MTP_K_MAX]` state, the fitted `RoundCost` with `fixed_ns`/`row_decay`/
`advance_ns` — and `ReplayDisagreement` removed). Merged, not rebased.

**How the two sides combine.**

* `speculate.rs` is main's MTP-4 version (the re-fit and its tests). SRV-6's
  only change there was a clippy lint.
* `mtp.rs` keeps `MtpSeedUnavailable` and drops `ReplayDisagreement`, and adds
  `RoundError::Cluster(String)` — the engine's cluster failure, which the
  policy sees while the adapter keeps the `ServeFailure` (and its `lost` flag).
  `run_round` still takes an empty `drafts` slice (SRV-6's plain round).
* `drafter.rs` keeps both sides' configuration: `SpeculationConfig` /
  `DrafterChoice` (SRV-6) and `mtp_draft_k` (W9-SUFFIX2) with `MAX_DRAFTS =
  MTP_K_MAX`. `SpeculationConfig::portfolio()` now fills both MTP numbers:
  `mtp_k` is the core's row bound (the deeper of the two drafters — a suffix
  round verifies `suffix_depth + 1` rows) and `mtp_draft_k` the depth the
  module's chain proposes. `row_bound()` is `portfolio().mtp_k` when enabled.
* The portfolio keeps SRV-6's adaptive depth (`with_adaptive` / `observe` /
  `mtp_depth`) over W9-SUFFIX2's `mtp_draft_k`: `choose()` uses `mtp_depth()`
  when `mtp_draft_k > 0`, which is the adaptive pick capped at `mtp_draft_k`,
  or `mtp_draft_k` when the portfolio is fixed. `observe` still records only MTP
  rounds.
* `run_drafted_round<D: RoundDevice + ?Sized>(device, portfolio, pending, seed:
  &mut Option<MtpSeed>, max_drafts)`: the suffix and plain arms run with or
  without a seed and leave `Some(...)`; the MTP arm requires one
  (`MtpSeedUnavailable` otherwise) and leaves `Some(...)`.
* `local.rs`'s drafted loop seeds `Some(MtpSeed::after_prefill(prompt))` — it
  only runs over a prompt that prefilled in one forward (`speculation_refusal`),
  so the W9-SUFFIX2 `None` path is the refused case there — and fills the draft
  module's KV only when `portfolio().mtp_draft_k > 0` (the module is chosen only
  when the fallback depth is non-zero; `mtp_k` may be non-zero for a
  suffix-only deployment).

**Re-run on the merged tree** (all under `tools/gpu-lock.sh`; the box was
loaded by another lane's `zig test`, so the walls are not quotable and the
digests/ids are the gate):

| gate | result |
|---|---|
| `cargo build --release`, `cargo clippy --workspace --all-targets -D warnings`, `cargo fmt --check` | clean |
| `cargo test --release -p inferno-host --lib` | **209 passed**, 0 failed |
| `cargo test -p inferno-server --release` | all green |
| `mtp_verify` k = 3 | **green**: 25 control positions, 13 rounds, refill 0.139 ms, ids the recorded chain |
| `server/tests/mtp_server_identity.rs` (HTTP identity, `k = 2`, adaptive, auto) | **green, 154.4 s**: ids id for id on A/B/structured, deltas 19/19, 24/24, 32/32, raw prompt A the recorded chain; assisted arm 77 rounds, 161 ids, 84 accepted (0.600), 2.09 ids a round, mean depth 1.82, 31 refills at 0.106 ms, draft prefill 789.3 ms — MTP-4's rolling-mean tracker runs one round shallower than MTP-3's beta posterior did (depth 1.82 against 2.14) |
| `real_determinism` 16,384 | **green**: `ROW-DIGEST 0fbd2d6b82aea526` ×3, 0 of 248,320 logits differ, top-1 279 |
| `perfbench --scenario decode … --steps 64 --samples 6 --warmup 1` (`INFERNO_DECODE_IDS=1`) | **green**: the same 65 ids in all 7 bursts (`279, 2614, 10895, 11, 321, 3019, 25522, 1518, 4237, 866, 1970, 25, 248046, …`), warm step 19.97-20.00 ms/token |

The throughput table in §0 was measured before the merge (MTP-3's tracker);
the merged tracker is MTP-4's, whose note reports the re-fitted adaptive re-run,
and the identity arm above is the merged tree's own reading.
