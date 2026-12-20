# W15-STRUCTDRAFT — the structured prompt's suffix drafter: diagnosis and the agreement bound

Lane W15-STRUCTDRAFT (slot-19), branch `lane/w15-structdraft` off trunk
`lanes/w4a8-4x` `fcffefc`, 2026-12-20. Pure Rust, **no kernel and no Zig
change**: the verify path is unchanged, the drafter is off in the shipped
config.

**Verdict in one paragraph.** The suffix matcher is **not broken and not
mistuned** — it indexes the prompt *and* the generated tail, its ids are the
target's, and its 42 % match rate on the 199-token structured prompt is a
property of *that prompt*, not of the matcher: 19 rounds per 31-token reply,
9 of which have a repeated trailing trigram at all, because three of the
record's five fields are new values and the trigram window straddles them for
10 rounds. What the matcher *did* get wrong is the drafts it put behind a
match: of the 7 rounds per reply that proposed at depth 4, **4 drafted the
continuation of a differing field** (the previous row's vendor, amount or day)
and kept **0 of the 5 verify rows** each — **191 ms of the reply's 601 ms wall
(32 %), 112 ms of it waste net of the plain steps they replace**. `SuffixDrafter::propose` now bounds the
drafts by **agreement across the trailing gram's occurrences** (and proposes
nothing when they disagree on the next id), which is the whole of the landed
change: offline over the served 32-id stream, suffix k=4 **54.2 → 60.1 t/s**
and the `auto` model **56.3 → 62.9**. Depth 8 is legal (`MAX_DRAFTS =
MTP_K_MAX = 8`) and **loses** on this prompt (52.9): the cap is the agreed
prefix, not the depth knob. **Served: suffix k=4 structured 59.50 t/s (same config 51.62 before, +15.3 %)
and `auto` 67.90 (55.80 before, +21.7 %) — `auto` is +10.2 % over the trunk's
production config in the same window (61.61) with A/B unchanged to 0.05 %.** Against the 100 t/s
target this is a term of ~1 ms/round, not the path: the 14 rounds per reply
that are plain steps at 19.8 ms set the ceiling of any n-gram drafter on a
record whose values are new.

---

## 1. The diagnosis: what the matcher sees on this prompt

Device-free, over the prompt rendered by the checkpoint's own
`chat_template.jinja` (`enable_thinking: false`) and tokenized by its
`tokenizer.json` (199 ids), plus the control reply the served window prints
(`server/tests/mtp_server_throughput.rs`'s structured prompt; the greedy reply
is byte-identical across every arm, which the harness asserts).

**The record's token shape** (from the tokenizer; every token shown):

```
{"  date  ":  2 0 2 4 - 0 1 - 1 8  ","  vendor  ":  Cont oso  Inc  ","  amount  ":  1 5 5 0 . 2 5  ,"  currency  ":  EUR  ","  status  ":  open  "}
```

Three facts drive everything:

1. **The digits are single tokens.** `2024-01-18` is **10 ids**, `1550.25` is
   **7**. The two varying numeric fields are 17 of the reply's 32 ids.
2. **The boilerplate between them is 1–3 ids per field boundary**
   (`","vendor":"` = 3, `","amount":` = 3, `,"currency":"` = 3,
   `","status":"open"` = 5). The longest run the history agrees on anywhere in
   the reply is `{"date":"2024-01-1` — 10 ids, because every row's year, month
   and day-tens digit agree — so `drafts 4` walks it in two rounds and never
   reaches further.
3. **The prompt carries a false friend.** `Record row 4: 2024-01-18, Contoso Inc,
   1550.25` repeats the *new* date and the two other new values token for token,
   but its continuation is prose (`, Contoso Inc`) where the model writes JSON
   (`","vendor":"`). A trailing gram that lands there (`-`,`1`,`8`) matches a
   unique occurrence and drafts the wrong thing.

### Per-round trace, `min_match 3`, `drafts 4`, the shipped matcher (before)

Reply truncated at `max_tokens 32`; `matched` is the backward extension length,
`stood` is the accepted drafts, `take` is the ids the round emitted.

| # | pending | trailing gram | matched | drafts (what the matcher proposed) | the target's ids | stood |
|---:|---|---|---:|---|---|---:|
| 0 | `{"` | — | 0 | – | `date` | plain |
| 1 | `date` | — | 0 | – | `":"` | plain |
| 2 | `":"` | `{" date ":"` | 3 | `2 0 2 4` | `2 0 2 4 -` | **4** |
| 7 | `-` | `2 4 -` | 8 | `0 1 - 1` | `0 1 - 1 8` | **4** |
| 12 | `8` | `- 1 8` | 10 | `,` ` Cont` `oso` ` Inc` (the prose line) | `","` `vendor` `":"` `Cont` | **0** |
| 13 | `","` | — | 0 | – | `vendor` | plain |
| 14 | `vendor` | — | 0 | – | `":"` | plain |
| 15 | `":"` | `"," vendor ":"` | 3 | `In` `itech` ` GmbH` `","` (row 3's value) | `Cont` `oso` ` Inc` `","` | **0** |
| 16–18 | `Cont`,`oso`,` Inc` | — | 0 | – | … | plain ×3 |
| 19–20 | `","`,`amount` | — | 0 | – | … | plain ×2 |
| 21 | `":` | `"," amount ":` | 3 | `2 3 1 0` (row 3's amount) | `1 5 5 0` | **0** |
| 22 | `1` | `amount ": 1` | 4 | `2 0 0 .` (row 1's amount) | `5 5 0 .` | **0** |
| 23 | `5` | — | 0 | – | `5` | plain |
| 24 | `5` | `1 5 5` | 3 | `0 . 2 5` (the prose's own value) | `0 . 2 5 ,"` | **4** |
| 29 | `,"` | — | 0 | – | `currency` | plain |
| 30 | `currency` | – | 3 | `":"` `EUR` `","` `status` | `":"` `EUR` `","` `status` | **4** |
| 35 | `":"` | `"," status ":"` | 8 | `open` (capped by the history's end) | `open` `"}` | **1** |

**19 rounds, 31 streamed ids = 1.63 ids/round** — the harness's own
`T_stream 1.632` (W13-SPEC §2) to the digit. **8 rounds matched and 4 of them
kept nothing**, and the four each paid a 5-row verify
(`19.8 + 4 × 7.0 = 47.8 ms`) for one id: 191 ms of the reply's 601 ms wall,
**112 ms of it waste** net of the plain steps they replace.

Why each of the four failed is the *same* reason and it is in the shape of the
record, not in the matcher:

* `","vendor":"` occurs three times in the prompt with three different
  vendors — the gram the round matched is a gram the history says is
  **variable**;
* `","amount":` likewise (1200.00 / 840.50 / 2310.75);
* `- 1 8` occurs once, in the prose line, whose continuation is a comma and the
  vendor's name in prose form.

The matcher proposed the continuation of *one* occurrence (the longest match,
then the most recent) as if it were certain.

### The three questions the brief asked, answered

| question | answer |
|---|---|
| does it search only the prompt, not the generated tail? | **No.** `start_drafted` pushes the whole prompt (`portfolio.push_all(prompt)`) and `run_drafted_round` pushes `pending` before choosing and the accepted drafts after; an assert pins `history().len() == position`. Rounds 24 and 35 match inside the *generated* tail and the prompt alike. |
| is the depth wrong (default 4 against a 9-row verify bound)? | **No.** `MAX_DRAFTS = MTP_K_MAX = 8` (W9-ROWBOUND), so k=8 is legal today and was measured (below): **k=8 loses** on this prompt, because the four zero-value rounds then cost 8 rows each. The optimum is at the agreed prefix, not at a depth knob. |
| are the tokens right, `min_match` wrong, the candidate list wrong? | **The ids are the target's** (a rejected draft is rejected on a real id compare). `min_match` is not wrong: 2 is 1.2 t/s better *with* the agreement bound (`61.3` vs `60.1` offline) and 1.6 t/s worse without it (`52.6` vs `54.2`) — the shorter gram only became safe once a disagreeing gram stopped drafting. `candidates = 32` is not reached (the gram occurs at most 4 times). |

### Depth and `min_match` over the served stream (offline, the round model)

Cost model, from the W13-SPEC window: a plain one-row round **19.8 ms**, a
draft round **19.8 + 7.0 k ms** (`V(k) = 20.86 + 7.075 k` fitted on the
structured prompt; suffix rounds pay no draft step). The model reproduces the
measured arm to −3 % (below, `current` k=4 = 54.2 against 51.62 measured; its
`auto` column 56.3 against **55.80** measured — the model is a control, not a
guess).

| drafts | before (`current`) | after (agreement bound) | rounds | proposing | suffix ids | zero-value rounds |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 55.4 | 56.9 | 24 | 10 | 17 | 3 |
| 2 | 53.9 | 58.1 | 22 | 7 | 16 | 2 |
| 3 | 51.9 | 57.2 | 21 | 7 | 17 | 3 |
| **4** | **54.2** | **60.1** | 19 | 5 | 17 | **2** (was 4) |
| 6 | 46.3 | 55.5 | 19 | 5 | 17 | 2 |
| 8 | 41.1 | 52.9 | 19 | 4 | 16 | 2 |

(`host/examples/structprobe` prints both tables over the served reply; the
model cuts the last round's proposal at the stream's end, so it counts 5
proposing rounds where the engine runs 6 — the last one over-emits past
`max_tokens`. The arm's own counters are in §3.2.)

`min_match` at `drafts 4`, after: 2 → **61.3**, 3 → 60.1, 4 → 56.5, 5 → 56.0,
6 → 53.5. No default was changed: the depth and the threshold stay the
operator's config, and the offline optimum (`min_match 2`) is inside the box's
own spread.

---

## 2. What landed

**`host/src/engine/suffix.rs` — the agreement bound.**
`SuffixDrafter::propose` still ranks the occurrences of the trailing gram the
way W9-SUFFIX fixed it (drafts the occurrence can supply, then match length,
then most recent), and then bounds the drafts with `agreed_prefix`: position
`j` of the continuation is drafted only when **every** occurrence of the
trailing gram that *reaches* position `j` holds the same token there; the
first disagreement ends the proposal and a disagreement at position 0 proposes
nothing at all. An occurrence too close to the history's end to reach a
position does not vote (so a periodic history still drafts the full depth —
pinned by a test).

* It is still a pure function of (history, config): every rank of the layer
  split proposes the same ids without a message.
* It cannot change the stream: the verify path is `run_round` over the
  proposal, unchanged, so an accepted draft is the unassisted id by the same
  argument as before. Pinned by the existing property test
  (`the_drafted_loop_emits_the_unassisted_stream_id_for_id`, which still passes
  *and* still asserts the drafter is non-vacuous on a repetitive target) and by
  the served harness's byte-identity assertion against the control.
* Four unit tests were rewritten or added for the new contract:
  `occurrences_that_disagree_on_the_next_id_propose_nothing`,
  `agreeing_occurrences_keep_the_most_recent_occurrence`,
  `the_drafts_stop_where_the_occurrences_part_company` (the agreed prefix, and
  the periodic history that still drafts the full depth),
  `more_continuation_beats_a_longer_match_that_runs_out` (a self-overlapping
  repeat is two occurrences that disagree).

**`host/src/engine/local.rs` — `inferno_gpu_local_spec_suffix_rounds`.** The
served counterpart of the offline matched-round count: rounds whose drafter was
`DrafterKind::Suffix`. It is what turns "the suffix matched 42 % of rounds"
from a log-derived number into a counter reading.

**`server/tests/mtp_server_throughput.rs` — the W15 arms and the stream
print.** Arms: `off`, `mtp k=2 adaptive` (the trunk production config),
`suffix k=4`, `auto` (suffix → MTP k=2 adaptive → plain), `off (bracket)`.
Every arm's timed counters now print `suffix rounds N/M`, and the control's
structured reply is printed with its re-encoded ids so the offline evaluator
runs over the stream the served loop actually produced.

---

## 3. The served window (one lock session, 07:10:53–07:31:33 UTC)

Built before the lock (`cargo test --release --no-run` for
`mtp_server_throughput` and `real_determinism` with `INFERNO_SHARD_LOAD=1` set,
so no build overlapped the window). Lock acquired 07:10:53Z (busiest card
2 MiB), released 07:31:33Z status 0. Open load 0.29, `buff/cache 57,667 MB`;
arm-start loads 1.24 / 1.59 / 1.76 / 2.15 / 2.10; close load 1.27,
`buff/cache 59,467 MB`. Evidence: `.agents/notes/w15-structdraft/session1.log.gz`
and `probe.txt`.

### 3.1 The arms — medians of 6 samples after one discarded warm-up

4,096-context plan, greedy, one stream, 24/24/32-token replies. Every arm's
text and token count equal the control's byte for byte (the harness's
assertion, `1 passed` in 685.26 s).

| arm | A t/s | B t/s | structured t/s | × off (structured) |
|---|---:|---:|---:|---:|
| `off` | 53.03 | 53.09 | 50.62 | 1.000 |
| `mtp k=2 adaptive` (trunk production config) | 79.01 | 75.51 | 61.61 | 1.217 |
| `suffix k=4` (the arm, agreement bound) | 53.13 | 53.08 | 59.50 | 1.175 |
| **`auto`** (suffix → MTP k=2 adaptive → plain) | **79.05** | **75.57** | **67.90** | **1.341** |
| `off` (bracket) | 53.01 | 53.12 | 50.31 | 0.994 |

**The bracket holds (rule 16):** the closing control reproduces the opening one
within −0.04 % (A), +0.06 % (B) and −0.61 % (structured). The window is a quiet
one — its trunk production config reads 79.01 / 75.51 / 61.61 against the
ledger's 76.8 / 73.3 / 59.8 — so the **ratios** are the quotable figures and the
absolute rates are window-only.

**What it says.**

* **The landed change pays on both arms that use the suffix drafter.**
  `suffix k=4` structured **59.50** against W13-SPEC's **51.62** for the same
  config before the change — **+15.3 %** — with the two windows' off controls
  agreeing to 0.32 % (50.46 / 50.62). The offline model predicted 54.2 → 60.1
  (+10.9 %); the served arm reads 59.50, i.e. the model was +1 % high.
  `auto` structured **67.90** against W13-SPEC's **55.80** for the same config
  — **+21.7 %**.
* **`auto` is now the best structured arm and it costs nothing on prose.**
  Against the trunk production config in the same window: structured
  **67.90 vs 61.61 (+10.2 %)**, A 79.05 vs 79.01 (+0.05 %), B 75.57 vs 75.51
  (+0.08 %). `auto`'s A/B rounds are all MTP (`suffix rounds 0/60`) and
  reproduce the production arm to 0.05 %; `suffix k=4` alone is **neutral**
  on A/B (53.13 / 53.08, `suffix rounds 0/138`).
* **The suffix drafter alone is not the production config on this prompt**:
  59.50 against 61.61 for MTP k=2 adaptive (−3.4 %). Its value is on the rounds
  MTP does not draft and it does — which is what `auto` is.
* **Against basalt's structured 161–184.5 t/s**: `auto` is **0.42× / 0.37×**
  (different prompts and plan — a like-for-like comparison does not exist,
  §4). Against the operator's 100 t/s target: **0.68×**.

### 3.2 The per-prompt counters (the timed samples' own deltas)

| arm | prompt | rounds /req | drafts | accepted | accept | depth | T_stream | round ms | draft/rd | verify/rd | suffix rounds | p_i |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `mtp k=2 adaptive` | A | 10.00 | 90 | 78 | 0.867 | 1.50 | 2.300 | 29.11 | 2.40 | 26.67 | 0/60 | p1 .800 p2 1.000 |
| `mtp k=2 adaptive` | B | 10.00 | 102 | 78 | 0.765 | 1.70 | 2.300 | 30.46 | 2.63 | 27.65 | 0/60 | p1 .800 p2 1.000 |
| `mtp k=2 adaptive` | structured | 15.00 | 150 | 96 | 0.640 | 1.67 | 2.067 | 33.55 | 2.80 | 30.56 | 0/90 | p1 .733 p2 .714 |
| `suffix k=4` | structured | 19.00 | 144 | 96 | **0.667** | 1.26 | 1.632 | **27.42** | 0 | 27.29 | **36/114** | p1 .667 p2 1.000 p3 1.000 p4 1.000 |
| `auto` | structured | 13.00 | 174 | 108 | 0.621 | 2.23 | **2.385** | 35.12 | 1.35 | 33.59 | **30/78** | p1 .769 p2 .750 p3 1.000 p4 .667 |

**The mechanism, measured.** `suffix k=4` matched **36 of 114 rounds (31.6 %)**
where W13-SPEC's old rule matched 56 of 133 (42 %), and its acceptance rose
**0.500 → 0.667** at the *same* `T_stream 1.632`: the rounds it gave up were the
zero-value ones (each of the four per reply drafted a differing field and kept
none of its five rows, 28 ms a round for one id). Its conditional acceptance is
now p1 = 0.667 and **p2 = p3 = p4 = 1.000** (`24/24` each): when the agreement
bound lets a proposal through, the rest of it stands. The round wall fell
31.65 → **27.42 ms** and the reply is the same 19 rounds.

**`auto`'s structured arm**: 13 rounds a reply (was 14 at W13-SPEC's 55.80), 30
suffix rounds of 78 (5 per reply), T_stream 2.385, round 35.12 ms — the suffix
drafts carry the boilerplate and the module carries the new values.

### 3.3 Gates

| gate | result |
|---|---|
| `cargo test --release -p inferno-host --lib` | **212 passed, 1 failed, 1 ignored** — includes `engine::suffix`'s 15 and `engine::drafter`'s 6 (the agreement-bound tests, the ranking, the incremental/one-chunk properties and the **assisted == unassisted id-for-id** property, which is still non-vacuous on its repetitive target). The one failure is the pre-existing `engine::handles::tests::a_sequence_is_opened_stepped_reset_and_dropped_without_leaking`: `driver_out_of_memory` while another lane held 15.8 GB on every card (W9-SUFFIX2 recorded the same failure under a co-tenant) |
| `cargo test --release -p inferno-host --lib -- suffix`, `-- drafter speculate` | **17 passed** and **26 passed**, 0 failed |
| `cargo clippy --release -p inferno-host --lib -- -D warnings` | clean |
| `cargo fmt --check -p inferno-host`, `-p inferno-server` | clean |
| 64-step decode ids, speculation default off | **one distinct 65-id chain across all 7 bursts of the burst log**, identical to the recorded chain (`279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,…`) — the drafter is outside the shipped path and moves nothing |
| prefill digest ×2, 16,384 | **`ROW-DIGEST dc85c99fe0092e4d` twice** (56.740 s + 45.249 s), device top-1 279, **0 of 248,320 logits differ**, `1 passed` in 434.28 s |
| served harness byte-identity | **passed**: every arm's text and token count equal the control's on all three prompts, 685.26 s |
| `perfbench` burst (control of the day) | decode median **1208.030 ms** (p10 1207.402, p90 1209.126) over 6 samples — in band with the recorded 1210.687 |

**Not run:** `mtp_verify` identity k=3 (no kernel, no Zig and no verify-path
change — the harness's arm-vs-control text equality covers the drafted stream
and the digest covers the model); `zig build test-*` shards (no Zig source
changed); a KLD arm (no arithmetic changed, rule 20).

## 4. What this says about the gap to 100 t/s and to basalt's 161–184.5

1. **The drafter's acceptance is not the binding limit on this prompt — the
   plain steps are.** 13 of the 19 rounds per reply have no repeated trailing
   gram at all and run one row (19.8 ms) for one id: 257 ms, **49 % of the
   reply's 521 ms wall**. An *oracle* suffix drafter — every proposal accepted,
   no zero-value round — would take the same reply in
   `13 × 19.8 + 3.6 × 47.8 = 429 ms = 72 t/s`: the ceiling of this mechanism on
   this prompt is 72, whatever the matcher does. The landed bound moved the arm
   from 51.62 to 59.50 of that 72.
2. **The mechanism's own numbers are on a repeated prompt, and they are good.**
   W9-SUFFIX2 measured this same drafter at **5.09 ids/round at 94.4 % accept**
   on a 1,617-token tool-calling transcript (prompt S) and **8.86 ids/round,
   α̂ 1.000 ×8** on prompt A's cycle. The 199-token harness prompt is the weak
   case for it: three records whose differing fields interleave with 1–3-id
   boilerplate.
3. **A like-for-like comparison of basalt's structured 161–184.5 t/s (98 %
   accept, T 7.74) to this prompt is not available.** T 7.74 needs ~8 drafted
   ids a round that nearly all stand, i.e. a reply with repeated runs of ~8
   ids and no differing field inside them. That is prompt S's regime, not this
   one — and prompt S's `T = 5.09` at 94.4 % was already measured *here*
   (W9-SUFFIX2), gated by the 9-row verify's 194–215 ms, not by the drafter.
4. **The next lever on this prompt is the round, not the drafter**: 14 plain
   steps at 19.8 ms are 277 ms of the ~520 ms reply, and the marginal verify
   row is 7.0 ms against basalt's 2.8. Both are the terms W13-SPEC §6 named
   first, and neither is a drafter change.

---

## 5. Limits and provenance

* **One window, five arms, one stream.** Medians of 6 samples after a discarded
  warm-up per arm and prompt; 4,096-context plan; 24/24/32-token greedy
  replies; the closing control reproduces the opening one to 0.61 % or better.
  Absolute rates are window-only (this window's production arm reads 79.01 /
  75.51 / 61.61 against the ledger's 76.8 / 73.3 / 59.8).
* **The before/after comparison on the suffix arm is cross-window** (W13-SPEC's
  51.62 and `auto` 55.80 against this window's 59.50 / 67.90) — legitimate
  because both windows' `off` controls agree to 0.32 % (50.46 / 50.62), but a
  paired window with both rules in one binary (an `INFERNO_SUFFIX_AGREE=0`
  switch) would be tighter. **No such switch was added**: the old rule is
  recorded in the note's §1 trace and in the offline model's `current` column.
* **The offline model is a model** (plain 19.8 ms + 7.0 ms a row, no draft step
  for suffix rounds). It read 60.1 for the shipped `suffix k=4` where the arm
  measured 59.50 (+1 %) and 56.3 for `auto` where W13-SPEC measured 55.80.
* **Depth 8 was priced offline, not served** (52.9 at `min_match 3`): the
  `suffix k=8` arm was left out to keep the window to five arms. W9-SUFFIX2
  measured k=8 on a *repeated* prompt (5.09 ids/round) and on the 199-token
  prompt's regime the model and W13-KDEPTH's fixed-depth sweep (k=8 33.90 t/s
  at the MTP row cost) agree it loses.
* **The agreement bound's risk, stated:** a trailing gram that a model copies
  *verbatim from one earlier occurrence while a different occurrence of the same
  gram exists* no longer drafts. On a periodic stream the occurrences agree
  (test `the_drafts_stop_where_the_occurrences_part_company`); on a stream with
  one-off repeats it can only lose drafts that are already ambiguous. No such
  loss was measurable on A, B or the structured prompt.

**Commands.** One lock session, 07:10:53–07:31:33 UTC, built before it:

```text
CARGO_BUILD_JOBS=4 INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=… \
  cargo test --release -p inferno-server --test mtp_server_throughput --no-run   # 7.10 s
CARGO_BUILD_JOBS=4 INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=… \
  cargo test --release -p inferno-host --test real_determinism --no-run          # 9.14 s
INFERNO_GPU_WAIT=2700 tools/gpu-lock.sh /tmp/w15-structdraft/session1.sh
```

which runs, in order: `perfbench --scenario decode --dense-mode layer-split
--context 4096 --steps 64 --samples 6 --warmup 1` with `INFERNO_DECODE_IDS=1`
(64-step ids, 07:11→07:12:53); the served harness
(`target/release/build/inferno-server/5b00adccdc5fbd33/out/mtp_server_throughput-5b00adccdc5fbd33`,
sha256 `87436ca656d0…`, 07:12:53→07:24:19); `real_determinism` with
`INFERNO_GUARD_BANDS=0 INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384`
(07:24:19→07:31:33). Log: `.agents/notes/w15-structdraft/session1.log.gz`;
the device-free probe's output: `.agents/notes/w15-structdraft/probe.txt`.

**Provenance.** Code commit `0ef19f7` on `lane/w15-structdraft` off
`lane/w4a8-4x` `fcffefc`; the note and the probe follow in a second commit
(rule 7). `host/examples/structprobe` is the device-free instrument behind §1:
`INFERNO_MODEL_DIR=… cargo run --release -p inferno-host --example structprobe`.
The served control's structured ids it reproduces (`4754,993,3147,17,15,17,19,
12,15,16,12,16,23,2129,18633,3147,792,26273,4693,2129,5856,763,16,20,20,15,13,
17,20,1288,15501,3147`) are the harness's own printed ids, checked equal.
