# Overnight runbook — Rust migration, then inference, quality, performance

User's instruction (2026-11-25, before sleeping): *"Get the rust migration done, then continue our
planned work, prove inference, prove quality, hill-climb performance."*

Target end state: `.agents/design/target-state.md`. Alignment instrument: the exact-ids architecture gate.

## Lane protocol (unchanged, restated so it survives a context restart)

- Worker model `opencode-go/syn:large:text`; one worktree slot per lane
  (`.agents/worktrees/slot-1..4`). Workers **never commit**, never touch main or another slot.
- **A ceiling written in the brief is not a ceiling.** The subagent harness enforces 30 minutes by default, so
  four lanes were briefed "90-minute ceiling" and all four were killed at 30. Raising it means PASSING THE
  OPTION (`options.timeoutMs`), not writing a sentence. Fixed 2026-11-25 after the second stage-C timeout.
- **Worker timeout: 30 min on the first attempt, 90 min for every attempt after the first failure**
  (user, 2026-11-25). Only raise the ceiling after a lane has actually failed once — the first pass is
  where a badly-scoped brief shows up cheaply. 90 min is a ceiling, not a target: a lane that runs 90
  min and produces nothing committed has failed regardless.
- A timed-out worker still leaves green partial work; read its log for the last suite result, verify it
  myself, commit it, and **narrow the retry's scope** rather than re-sending the same brief with more time.

### Staying productive (user: "the work needs to stay productive")

- Every dispatch must be capable of ending in one of: a commit, or a written finding in this log. No
  lane may run without a defined output artifact.
- No idle waiting: while a lane runs, do verified non-conflicting work (read-only investigation, specs,
  review of a previous lane's diff). Never dispatch a second lane that touches the parent's files.
- If a lane returns "could not finish X", the parent splits X and says so — it does not silently retry
  the same larger task.
- Partial value is banked immediately: green + measured work gets committed before the next attempt.
- **Verification runs in RELEASE** (user, 2026-11-25): `cargo test --workspace --release`, and `gate.sh` does
  this now. Heavy tests are heavy; the debug profile's 108 MB binaries and ~54 s links bought nothing the suite
  needs. Use debug only for a specific investigation that wants it. The Zig core is ReleaseSafe in every profile,
  so the engine's guards are unaffected.
- **Do not re-run a gate the worker already ran** (user, 2026-11-25, twice). It is a duplicate cost and it
  verifies the wrong thing: a gate says "still green", which the worker already told me. The value after a
  lane lands is in **reviewing the code**, which a gate cannot do.
- **What review means** (the thing that actually catches problems):
  1. Read the diff, not just the summary. Look for: assertions weakened or removed, tests skipped or
     deleted, test counts dropping without a name, behaviour changed inside a "no behaviour change" issue,
     silent fallbacks, swallowed errors, new `TODO`s, magic numbers, hard-coded paths, unguarded casts.
  2. Check that new tests can FAIL. A test that cannot fail is the silence-as-pass class. For a `compile_fail`
     doctest, prove the failure is the intended error (E0277) and not an unresolved import — that exact bug
     already happened once in I-039.
  3. Verify claims by **inspection**, not by re-running: grep counts, `nm` on the archive the worker already
     built, reading the test bodies, comparing against the invariant list.
  4. Spot-run something only when the worker's claim is both load-bearing and unverified by any pasted
     output — and say which claim you are spot-checking and why.
- Record what the review found in the run log, including "no findings" when that is true.
- Merge discipline: commit on the lane branch, `git merge --no-ff` into main, reset all slots to main.
- Every dispatch must carry: the spec path, the acceptance gates, the two measurement traps, G3 (bulk
  paths take an arena), and "state plainly what you could not do".

## Order of work

| # | issue | why now | done when |
|---|---|---|---|
| 1 | **I-036** handles (running) | prerequisite for everything | ABI exports exist; 3 refusal tests; gate ids unchanged |
| 2 | **I-039** crate split `host/` vs `server/` | behaviour must land in the right home | two crates, `host` has no `axum`, binary still `inferno-server`, gate includes `--probe` |
| 3 | **I-040** ABI conformance suite | the boundary is currently untested | Rust client suite: lifecycle, refusals, determinism, 16 golden ids, thread rules; **missing ABI is a hard failure, not a skip** |
| 4 | **I-037** decode loop → Rust | removes the runtime `epochs` checks it replaces | Rust owns loop+stop+sampling; Zig steps only; runtime_check equivalents in Rust first, then Zig deleted |
| 5 | **I-038** load pipeline → Rust | loading is integration | Rust owns mapping lifetime/ordering/pacing/capacity/verification + production parser; Zig keeps placement algebra (as data) and the fixture reader |
| 6 | **I-017c** real weights → `exec.Model` | **proves inference** | real checkpoint through the ABI → finite, deterministic, plausible logits; layer-level relative-RMS vs fp32 oracle reported |
| 7 | **I-031 grader** quality | **proves quality** | short context (2048) vs the published bf16 trace: KL, ΔPPL, router top-k agreement; ulp in the output format |
| 8 | perf hill-climb | only on a stable, correct shape | honest composed throughput vs 150 tok/s @ 262144 decode and 5000 tok/s prefill, measured once, same conditions |

4 and 5 may run in parallel **only after** 2 and 3 are merged, and only if their files do not overlap
(037 owns sequence/decode/stop; 038 owns weights/load). If they collide, serialize.

## Milestones and what counts as proof

**M-A boundary (1–3).** Zig infers, Rust integrates, and the ABI has a client suite. Proof: Rust tests
call the FFI; stale and closed handles are refused with distinct codes; `!Send`/`!Sync` enforced by a
compile-fail test.

**M-B Rust owns integration (4–5).** Proof: no Zig module owns a sequence lifetime; `epochs` reduced to
entries with a written reason; production parser and pipeline are host-side; the Zig suite still passes
with only the named tests moved.

**M-C inference proven (6).** Proof, in order: logits finite; two runs identical; `max|logit|` sane;
per-layer relative-RMS against the fp32 oracle reported as numbers; and — the milestone — **first
coherent tokens** from the real checkpoint. There is **no golden id for the real checkpoint**; do not
invent one and do not compare against another GPU path.

**M-D quality proven (7).** Short context only (§7i): 2048 positions against
`jyohukuchan/qwen38-flash-next-bf16-logits`. Report KL, ΔPPL, router top-k agreement, per-layer
relative-RMS. Cosine is a **localiser only** (scale-invariant, saturates, 0.999+ on degraded models).
Tolerance in the output format's precision, never a blanket 1e-6.

**M-E performance (8).** Numbers measured under identical conditions, with the two traps recorded:
`-Doptimize=ReleaseSafe` does **not** build the test artifact (stale binary), and piping `zig build test`
through awk gives a single timestamp. Targets: ≥150 tok/s decode at 262,144 ctx, ≥5000 tok/s prefill.

## Measurement discipline (this was my miss — user, 2026-11-25)

The timeout investigation was mine to solve and it consumed the user's attention it should not have.
What went wrong: I reported a 13.64 s figure that was **compile time**, then a ">150 s hang" I had not
isolated, and only found the real causes — orphaned `zig`/`test` processes spawned by my own aborted tool
calls, and then `std.testing.allocator` in a bulk path — after the user intervened three times
("do one at a time", "we have leftover process", "don't re-run gates").

**A checklist did not prevent this and would not have: both traps were already written in my notes when
I walked into them.** So the control is mechanical — `tools/measure.sh` refuses to produce a number on a
busy box, always runs twice, and rejects the pair when they disagree by more than 25 %. Any timing number
I report must come from its `quotable` line; hand-timed figures are not reportable. It caught a live busy
box on its first day (the running lane's `zig`/`build` processes).

### The allocator heuristic (my second miss, per the user)

The other thing the user had to draw out: a bulk path handed `std.testing.allocator` does not look
**slow**, it looks **hung** — measured on this repo on the real checkpoint, 478 ms with an arena versus
not finished in 600 s with the tracker. Two consequences:

- **If a test appears to hang, suspect the allocator before the algorithm.** Check, in this order: (1)
  orphaned processes, (2) the tracked allocator on a bulk path, (3) the algorithm itself.
- **Isolate cheapest-first.** The user's phrase — "do one at a time, fast one first" — is the method that
  made this take seconds. The cheap variant (arena, which also proved the parse was never the problem)
  answers the question before the expensive one is worth running.
- **A tool only guards what it is pointed at.** `testing_alloc.trackedBudget(n)` asserts a path you own
  allocates O(1) times, and G3 keeps an arena at the bulk entry points. Neither can be forced onto a
  leaky-by-design parser (`weights/config.zig`'s `parse` hands out slices of the caller's memory), so that
  path stays on an arena with the reason written next to it. §7d triage: guard where meaningful,
  document the rest — not a blanket rule that churns 12 working tiny-fixture tests.

Standing checklist before any timing claim or slow-path diagnosis:

1. **Prove the box is idle.** `pgrep -x zig; pgrep -x test; pgrep -x cargo` and GPU memory. My own aborted
   calls leave processes running; a timing taken with them alive is void.
2. **Separate compile from run.** Run twice; the second run is the measurement. `zig build` time is not
   test time, and `-Doptimize=ReleaseSafe` does not rebuild the test artifact at all.
3. **Instrument phases before restructuring anything.** The manifest was 0.57 s the whole time; the
   "optimisation" I nearly started would have fixed nothing.
4. **Bisect with one variable.** Same build, one allocator swapped — not a shard redesign.
5. **Never route debugging to the user.** They get decisions and authorisations, not "it's slow, help".
   If I catch myself asking for a debugging opinion, the correct move is another measurement.

## Time discipline: budgets, and never waiting instead of diagnosing

**Generalised into a reusable skill** (user, 2026-11-25): `~/.pi/agent/skills/time-blindness/` —
`SKILL.md`, plus a project-agnostic `scripts/measure.sh` (configurable competitors via
`TIMING_COMPETITORS`, budget table via `TIMING_BUDGETS`) and a `time-budgets.tsv` template. Use it in any
project; this repo keeps its own copy of the budget table because its numbers are its own.

User, 2026-11-25: *"expensive polling and idle waiting masks a problem for too long. Time blindness also
doesn't help. We should track time expectations of different things and escalate if we exceed them."*

`tools/time-budgets.tsv` holds an expectation for every long operation (expected seconds, cap seconds,
and whether the number is measured, derived or still unmeasured). `tools/measure.sh --budget NAME -- cmd`:

- refuses on a busy box, runs twice, and reports the quotable number (as before);
- **caps the run with `timeout`**, so a wedged operation is stopped rather than waited on (exit 7, with
  the diagnosis order printed: orphaned processes → tracked allocator on a bulk path → cold compile
  mistaken for the run → the algorithm);
- **reports exceeding `expected` as a finding** (exit 6) and says explicitly that it is not a reason to
  wait longer.

Escalation ladder: **> expected** = record the real number as the new normal or diagnose the move;
**> 2× expected** = stop and diagnose before doing anything else; **= cap** = stopped automatically.

Judgment rules that go with it:

- **No polling loops.** One blocking wait with a timeout, never a repeat-until-done loop. A subagent's
  native completion is the wake; `status` is for a decision, not for a heartbeat.
- **Waiting is not an activity.** If something is slow, the next action is to measure *what* is slow, not
  to wait again. Every instance of "still running, let me check again" in this project's history replaced
  a measurement that would have answered in seconds.
- **A budgeted number is the only kind I report.** Unmeasured entries are placeholders with a cap; the
  first use must write the real number into the table.
- **Estimate a lane's wall time before dispatching it**, from the budgets (a load is ~15 s, a sharded suite
  is ~25 s, a gate is ~160 s), and say the estimate in the dispatch. A lane whose scope cannot finish
  inside its ceiling is a mis-scoped brief, not a slow worker.

## Standing constraints

- Guard bands **on** by default: iterate with `INFERNO_GUARD_BANDS=0`, verify without.
- `INFERNO_BENCH=1` for measurement sweeps; the default suite never touches 132 GB.
- Checkpoint only via `INFERNO_MODEL_DIR`; 52 GB load only via `INFERNO_SHARD_LOAD=1`.
- Disk ~82 GB free (92 % used): no large files, never copy the checkpoint.
- Ask-before-expensive (§7h) is suspended overnight for **critical-path** work only; anything
  irreversible, any download >2 GB, any >15 min single action outside the critical path waits for the user.
- A test lives in the layer that owns the behaviour (`.agents/design/target-state.md`). If a test is
  awkward in Rust because it needs a Zig internal, that is evidence the behaviour has not moved.

## Night of 2026-11-26 (user asleep; orchestrator drives)

**State at handover.** Main `1803d29`, clean tree. Slot-1 is mid-lane on **chunked prefill** (dirty:
`c_api.zig`, `model/loaded.zig`, `tiny_check.zig`, `host/build.rs`, `load/{ffi,mod}.rs`, `real_quality.rs`,
`quality_rows.py`), running `real_quality` at the 26-minute mark. Slots 2–4 idle and clean. GPUs: GPU0
15.9 GB in use by that lane, GPUs 1–3 idle; do not start a second GPU job while it holds the lock.

**Sequence for the night** (strictly one GPU lane at a time; each reviewed before merge):

| # | lane | spec | est. | gate before merge |
|---|---|---|---|---|
| A | chunked prefill — **LANDED** `75d86aa`, gates re-run by me (1m58 cold / 22 s warm) | run log stage 24 | — | done: 10/10 exactly stage 23's; state carry bit-exact; chunk size recorded as a correctness parameter |
| B | decode on the loaded path + sequence ABI — **LANDED** `a4d2419` (gates re-run: 2m20 / 23 s) | `issue-045-loaded-decode.md` | — | done: prompt A 279/279 rel RMS 4.2e-2, prompt B 660/660 1.06e-1, determinism bit-identical |
| C | sampler (temp/top-k/top-p, seeded) — **IN FLIGHT** slot-3, run `142ca3c9`, CPU-only (no GPU, no checkpoint) | `issue-046-sampler.md` | 30 min | the four non-vacuous tests |
| D | perf harness (bench/ledger/watchdog/lock) | `issue-047-perf-harness.md` | 45 min | median refused <6; void on fingerprint change; lock refuses |
| E | indexer profile at 262k (stage 1) | `issue-048-indexer-scan.md` | 30 min | slice table sums to measured; profile is a valid deliverable |
| D | TP=4 head wiring in the loaded forward — **COMMITTED AS WIRING ONLY** `757b4f1` (not merged to main) | `issue-049-…` | — | caveats: (a)(b)(c) unverified, no number claimed |
| E | verify the TP=4 wiring — **LANDED** `eece431`: byte-identical `[16][248320]` blocks on all four ranks, top-1 279/660 | continue of D | — | done; two barrier defects fixed on the way |
| F | fix I-043 — **LANDED** `a32f19e`: device mutex; 1-in-10 → 10/10 green; root cause documented | gate blocker | — | done; my hypothesis refuted, real cause is open-time vs live free VRAM |
| G | **attribute the forward** (93 % unaccounted; 700x off budget) — **IN FLIGHT** slot-3, run `fb4302c5` | `issue-053-attribute-the-forward.md` | 30 min (2 forwards) | attribution table sums to wall within 10 %; cold vs warm run |
| — | expert pool sized from the working set | `issue-049-…` | **BLOCKED by G** | premise corrected: cold fetches are 5-7 %, not 90 % |

Every lane gets a same-model read-only reviewer with a VERDICT before merge. The orchestrator re-runs the
gate itself; it does not re-run a gate the worker already pasted.

**Two findings from the skill re-review that shape the night.**
1. `THEORY.md`'s ~205 tok/s assumed a fast indexer. At I-026's measured 2.619 ms the 262k budget sums to
   6.73 ms = **~149 tok/s**, so the target sits exactly on the ceiling. Indexer work is critical path, not
   polish — hence lane E.
2. CUDA graphs (the survey's first decode lever) **cannot capture the MoE path** while 91 % of selections
   are cold: per-token routes + LRU + H2D from a rotating bounce + a host-side barrier. Graph capture
   therefore depends on expert residency (EP=4 + pinned tier), which makes residency a speed decision, not
   just a capacity one.

## Decisions waiting for the user (do not take these overnight)

**D1 — the 150 tok/s @ 262k target vs the 4-bit-dense rejection.** They are in direct conflict:

| configuration at 262k | ceiling tok/s (design) |
|---|---:|
| as shipped (bf16 dense, bf16 KV) — *before* indexer fix | 50 |
| + FP8 KV | 78 |
| + FP8 KV and layer-parallel KV (I-042) | 107 |
| + FP8 dense weights (L2 trade) | 197 |
| + 4-bit dense (= the rejected M3) | 305 |

With the indexer at its memory bound the practical band is 20–40 % of ceiling. Only the 4-bit-dense row
clears 150 with margin; the FP8-dense row clears it on paper and needs the measured confirmation. The
alternative is to restate the target at ~100–150 tok/s at 262k. **Waiting on the user.**

**D2 — resolved by measurement into a lane (I-049), no decision needed yet.** The ~340 ms/token at 262k is
not a fetch-bandwidth problem: the pool is carved from the leftovers beside the 16 GiB arena and the driver
hands back **27.6 MiB = 10.5 slabs**, against a **1.24 GiB per-token working set** (480 selections, 91.7 %
cold). So it is a capacity bug, and the arithmetic fix is already written into the lane: replica → TP dense
frees **1.80 GiB = 699 slabs**, and EP=4 cuts the working set to **0.31 GiB**. The 16 exact ids are the
acceptance, which makes the TP move safe to *try* rather than assume. It stays the user's call only if it
turns out TP placement changes the ids and the architecture has to move.

**State at the end of stage 24 (updated overnight).** Main `dfb56d8`. Slot-1 clean, merged. Slot-2 running
lane B. Slots 3–4 idle and clean at main. GPU: single-device lanes only until I-049 lands TP=4 — the loaded
forward still has **zero collectives**, so every loaded-path number is a single-device number.

**The stage 24 finding, which changes how we report quality.** The state carry is bit-exact (KV 0 of 384 words,
recurrence 1.164e-10) but the end-to-end logits are not: the NVFP4 top-10 router is discontinuous, so a 1-ulp
residual move flips expert routes — 1 chunk vs 2×32 at 64 ids keeps the argmax and moves `max|dlogit|` to 1.109,
and 3 chunks drop natural-text top-1 to 8/10. Hence the rule now in `plan.md` §7i: **every published quality
number carries its chunk size**, and stage 23's numbers are the plan-bound chunk. A quality claim at one chunk
size does not transfer to another.

**Two things still need a dedicated window, and neither fits a 30-minute lane:**
- the **2,048-position case** (~2.8 h: a 66-token prefill costs 314–315 s against the 47.7 GiB demand-paged PLE
  table; code is in place at `INFERNO_LONG_CONTEXT=2103` and has never executed);
- the **full natural-text set at a non-default chunk size** (the 8/10 at chunk 22 is a finding, not a regression
  to chase — but if the user wants chunk-22 quality published, it needs its own run).

**Stage 27a's correction to the orchestrator's brief, recorded so it is not repeated.** I wrote "all-reduce the
`lm_head` partials". That is wrong for a **row split**: rank `r` computes rows `[r·vocab/4, (r+1)·vocab/4)`, so the
correct exchange is a **concat of disjoint bands** (peer-copy into the local logits row), not a sum — which is also
why the gathered row can be asserted **bit-identical** to the single-device row instead of inside a tolerance band.
Two consequences the campaign must not lose: with a **replica arena** the head split frees **no VRAM** and the
fetch pool stays at 10 slabs, so this is infrastructure and not the fix; and the real payload (TP arena + pool sized
from the working set) needs the dense gather, including the 36 GDN `out_proj` that `connect` currently **refuses**
rather than produce a quarter residual that reads as a real number.

**Gate blocker, recorded because it decides every merge.** `tools/gate.sh --rust-only` fails ~1 run in 3 on
`an_overcommitted_arena_is_refused_before_anything_is_allocated` (`host/tests/load_real.rs:167`), which measures free
VRAM in the same binary where `the_real_checkpoint_loads_into_four_ranks…` holds 4 x 15.9 GiB. Passes 3/3 standalone.
Lane F fixed it (`a32f19e`) — and refuted my hypothesis while doing so: `INFERNO_SHARD_LOAD` is unset under the gate,
so the 4-rank load test allocates nothing. The flake was `inferno_load_open` caching free VRAM once while the arena
guard compares against that cache and `free_vram()` re-measures live, so another test's 2 MiB can slip `free + 1`
inside the ceiling. **Gate is trustworthy again** (1-in-10 → 10/10, 4/20 → 0/20 at binary level).

Two findings from that lane are now **I-052**: a mutation proved the overcommit test *cannot* distinguish the capacity
guard from a driver OOM (both map to `Refused`), and the same open-time-vs-live mismatch means `load_with` can refuse
a legitimate plan whose sizing used a live figure. One measurement per session plus a distinct capacity code.

**Priority inversion recorded (2026-11-26, late).** I wrote I-049 as "the pool is the largest number in the
campaign". Recomputing it: 22,031 cold slabs x 766 us = 16.9 s over a whole 66-token forward = **5-7 %** of the
measured 4,758 ms/token. Two of my premises were wrong in the same way as the KV one: I read a field name
(`tier_bytes`) and assumed a mechanism (a pinned reservation — it is `cold_count x stride` = 56.8 GiB, the size of a
file-backed mapping). So **I-053 (attribution) now BLOCKS I-049**, and no optimisation lane runs until the forward's
time is attributed. Leading hypothesis (to be killed or confirmed): the 47.7 GiB demand-paged PLE table costs ~240 s
at 200 MB/s = 76 % of the 314 s.

## STOPPING POINT after the power outage (2026-11-26 ~13:40, storm pending)

**Machine rebooted; main tree clean and green.** `main` at the run-log commit after stage 30; `tools/gate.sh
--core-only` **passed** on the rebooted box (3m21 cold — page cache was empty). GPUs idle, 45 GB disk free,
checkpoint intact at `/home/gary/models/qwen38-flash-next-nvfp4` (124 GB).

**Lane M (I-051, right-size the scratch) died in the outage with NOTHING WRITTEN** — slot-2 was clean on inspection,
so there is no half-finished code to recover. I-051 is unstarted, not partial. Slot-1/3 are clean at or behind main.

### What is verified as of this stopping point
| claim | evidence |
|---|---|
| the engine computes this checkpoint | 279/660 top-1, tiny-16 exact ids, stage-L per-expert agreement 1.677e-6 |
| the engine **generates text** | greedy " the following instructions, and plan thoroughly before writing any code:"; seeded replay/divergence; EOS/stop-string/budget |
| decode on the loaded path | 8 prefill + 8 steps vs one chunk: same argmax, RMS 2.338e-2 / 6.322e-2 |
| TP=4 head gather | **byte-identical** 15.9 MB blocks on four ranks |
| the forward is 17.5x faster | 4,920 → 280 ms/token, MoE on the device slab (kernel 3.587e-7 vs `ref/`) |
| the gate is trustworthy | I-043 fixed: 1-in-10 → 10/10 |

### The evidence gap is CLOSED (lane N + lane O)
`real_quality` re-run at the device-slab path, same chunk (66): prefix 5/5 (KL 6.7696e-2, was 5.3212e-2), natural
top-1 **8/10** with mean KL **−25 %**, worst row **−41 %**, ΔPPL 1.294 → **1.182**. Two near-ties flipped (rows 59, 60:
7.8e-3 and 4.7e-2 apart) and a repeat run is **bit-identical on all 15 rows** (same sha, same 20,484 cold fetches), so
the movement is deterministic, not noise. **Lane N's rows are now the same-chunk reference**; the next comparison goes
against them, not against the stage 23/24 rows.

### ~~The one open evidence gap~~ (superseded)
`real_quality` has **not** been re-run since the MoE moved to the device slab, so the published-reference KL/ΔPPL/scale
rows are host-dequant vintage. Lane N runs it (a forward is 18.5 s now, so it is minutes not hours) and compares
against: prefix 5/5, scale 0.8483–0.9984x, KL 5.3212e-2, crosscheck 5/5; natural text 10/10, KL 1.8127e-1, worst row
56 at 4.8915e-1, ΔPPL 1.294454.

### Next steps, in the order the measurements justify
1. **I-051** (unstarted): right-size the oracle-shaped scratch — 5.00 MiB/token dense combine, 0.95 f32 logits row,
   0.47 bf16 head row — so `chunk_tokens` rises from 66 toward ~630. Two jobs: it frees the VRAM the pool needs, and
   it lifts the grouped-MoE M per expert from ~1.9 toward the 8–16 band (prefill).
2. **I-049** (blocked only by VRAM): pool 10 slabs → sized from the 480-slab per-token working set. Cold fetch is
   **84.8 %** of the forward; this is the dominant lever.
3. **Launch batching**: expert products are 36.6 ms/token against a **3.1 ms** bandwidth floor (76 µs/pair vs 6.4 µs) —
   fuse gate+up or batch the routed rows per (layer, expert).
4. **I-055** (filed): tensor-core MoE for prefill — the shape I-054 correctly did not use (fragment order needs a
   repack once per (layer, expert), amortised over a chunk).
5. Then the target work: indexer 2.619 ms → its 0.24 ms bound (I-048), FP8 dense weights, and the 2,048-position case.

### Standing rules the next session inherits
- Verify in RELEASE; gates in the foreground, never backgrounded-and-slept-on (that cost two lanes minutes each).
- A quality number carries its **chunk size** (stage 24); a difference across chunk sizes is not a regression.
- Never validate a GPU path against another GPU path — `ref/` or published goldens only.
- Brief with measured numbers and invite the worker to **refute the brief**: five of my briefed assumptions were
  wrong tonight and every one was caught by the lane reading the code first.

## RESUMED 2026-12-01 (after a pause of ~5 days and a second reboot)

**Box state:** up 2d18h; the competitor engine ("basalt", `/home/gary/opt/basalt`, the engine whose 100-150 tok/s
decode and ~5,000 tok/s prefill are the bar) **auto-started 3 minutes after boot and held ~15.7 GB on every card**.
Stopped cleanly with SIGTERM on its three processes (serve.server + basalt-vision + basalt --serve); all four GPUs now
read **2 MiB**, 53 GB RAM free, **93 GB disk free** (was 45 GB). The box is clean for the first time.

**Tree:** `main` clean at `f1c884c` (I-057 doc). All four slots moved to main and clean. Gates re-run on the resumed
box: **`--core-only` 2m17, `--rust-only` 25 s, both passed.**

**Lane P in flight (slot-2, `e066599e`):** step 0 measures a **decode step at M=1**, which we have never had — every
number so far is a 66-token prefill where dense weights are amortised 66x. That number decides whether FP8 dense
(I-057: 20.2 -> 8.0 ms/token at M=1) or the tier is the next lever. Step 1 is **I-051**: right-size the oracle-shaped
scratch (5.00 of the 7.06 MiB/token is the reference's `[512][token][hidden]` combine) so the chunk goes 66 -> ~630,
which both frees the VRAM I-049 needs and lifts the grouped-MoE M per expert from 1.9 toward 12.

**Note on a premise I checked while taking basalt down:** the tiny fetch pool is **not** basalt's fault. Our own plan
allocates a 15.27 GiB arena (92 % of the card) for hot slabs + state + KV, which is why only ~39 MB is left beside it
for the pool. Basalt being down removes tenant noise and PCIe contention, not the pool constraint — I-051 then I-049
remain the fix.

## Base-speed milestone (user decision 2026-12-01): make inference fast WITHOUT MTP first

**Why:** MTP divides the per-token dense read by the accepted length *and* adds an acceptance rate that depends on
workload and context. Enabling it before the base path is plateaued makes every later attribution ambiguous — a tok/s
move could be the pool, the launch batching, or the acceptance rate, and those are not separable after the fact.

**Therefore: I-058 (shipped MTP draft head) is gated.** No lane loads, runs or benchmarks it until the ladder below is
met with the attribution tables to prove each step.

### The ladder, in measured order (each step = one lane + its own attribution table)
| # | lever | measured now | why it is next |
|---|---|---|---|
| 1 | **I-051** right-size the oracle-shaped scratch | 7.06 MiB/token, 6.42 of it oracle-only | frees the VRAM the pool needs; chunk 66 → ~630 |
| 2 | **I-049** fetch pool + reuse, sized from the working set | pool 10 slabs, **84.8 % of the forward is cold fetch** | the single largest term |
| 3 | **launch batching** (fuse gate+up, batch routed rows) | 36.6 ms/token vs a **3.1 ms** floor (76 µs/pair) | second largest once the pool lands |
| 4 | re-attribute, then decide **TP=4 arena** vs **FP8 dense** for the M=1 dense term | 20.2 ms/token replicated bf16 | only after 1–3, so the dense term is visible instead of buried |
| 5 | **CUDA graphs** | blocked: data-dependent tier fetches | becomes possible once the routed set is resident |
| 6 | **indexer** at 262k | 2.619 ms vs a 0.24 ms bound | matters only at long context |

### What "as fast as possible" has to mean, numerically
Prefill is the bigger gap and it must be stated plainly: **66 tokens in 18.5 s = 3.6 tok/s** against a ~5,000 tok/s
bar, because 84.8 % of it is cold fetch and the chunk is 66. Decode at M=1 is being measured now (lane P step 0) and
had no number before. So the ladder's targets are: prefill ≥ **2,000 tok/s** at chunk ≥ 256, then ≥ 4,000; decode M=1
≤ **30 ms/token**, then ≤ **15 ms**, then ≤ **8 ms** — each with a median of ≥6 samples through the I-047-style harness
before it counts as a number, and each step's attribution table pasted next to the previous one.

## AUTONOMOUS NIGHT 2026-12-01 (user asleep; orchestrator drives the sequence)

**State at handover.** `main` clean at stage 32 (`3a40c08`): chunk 448 single-device / 70 for 4-rank, scratch
1.50 MiB/token, both gates green, `real_quality` green at the new chunk. Basalt (the competitor) is **stopped**; all
four GPUs idle; the box is clean.

**Measured baselines to beat** (single runs unless noted):
| metric | now | bar | where it goes |
|---|---|---|---|
| decode M=1 | **499.5 ms/token (2.0 tok/s)** | 100–150 tok/s | tier (~96 % of it) |
| prefill, 57 tokens | 21.5 s (**377 ms/token**) | ~5,000 tok/s | tier (84.8 %) + chunk M |
| cold fetch share | **84.8 % prefill / ~96 % decode** | — | the whole fight |
| hot slabs / pool | 2,412 slabs (6.4 GB) / **10 slots** | — | misallocated |
| expert products | 36.6 ms/token | 3.1 ms floor | 4 launches/pair |

**Two lanes in flight.**
| lane | what | why now |
|---|---|---|
| **Q** (slot-2, `b3daf0c8`, GPU) | hot:pool sweep — `pool_slots = device_slot_count - hot_slab_count`, LRU already exists in `multi.ExpertTier` | costs no VRAM; 84.8 % cold against 6.4 GB of "hot" |
| **R** (slot-3, `8147ae85`, CPU-only) | I-047 harness: median-of-≥6, fingerprint-voided runs, watchdog, flock, ledger | every number above is a single run |

**Then, in order** (each reviewed + gated by me before merge): expert launch batching (76 µs/pair vs 6.4 µs floor) →
a ≥448-token prompt (the grouped-MoE M gain is still unmeasured) + fix the `head_ns` hole → **I-059** variable-extent EP
exchange (the 4-rank deployment derives only a 70-token chunk) → **TP=4 dense collectives** (the loaded path still has
zero; frees 1.68 GB/rank, the only source big enough for a 480-slab pool) → **I-048** indexer at 262k (2.619 ms vs a
0.24 ms bound) → re-attribute, then **I-057** FP8 dense (8.0 vs 16.0 ms/token at M=1) → **I-058 MTP last**, per the
user's sequencing.

**Standing rule for this night:** the ladder targets only count from the harness — median of ≥6, environment recorded,
voided if it moved. Tonight's numbers stay labelled single-run until lane R lands.

## PLAN REVISION (user, 2026-12-01): maximise ONE GPU first, and PROVE PCIe is what remains

Correcting my own jump: "EP=4 divides the working set by four" is a scale-out answer to a single-GPU question. The
single-GPU ceilings are arithmetic, from measured PCIe rates (single-stream slab fetch 766 us/slab = **2.74 GB/s**;
measured cold 4-stream **6.56 GB/s**) and measured expert traffic (216 cold slabs/token = **598 MB** at the hot480/pool1951
split; a 448-token chunk touches ~all 24,576 experts = **68 GB**):

| metric | measured now | fetch-bound ceiling, 1 stream | fetch-bound ceiling, 4 streams |
|---|---:|---:|---:|
| decode | 2.0-2.4 tok/s (411 ms/token) | 4.6 tok/s | **11.0 tok/s** |
| prefill, 448-token chunk | ~5 tok/s | 18 tok/s | **43 tok/s** |

**So the bar (100-150 decode, ~5,000 prefill) is 10x and 100x above anything one GPU can do** — that is arithmetic, not
tuning, and it is the evidence that makes scale-out a decision rather than an assumption. The order is therefore:

### Phase S — single GPU, maximised (do this before touching EP=4)
1. **Pool rebalance** — done, lane Q: −35 % prefill, −33 % decode, cold fetches halved (stage 34).
2. **Fetch pipeline**: move the slab fetch from one stream to several and **overlap it with compute** (prefetch layer
   n+1's routed set while layer n runs). Ceiling: 218 ms → 91 ms/token just from bandwidth; overlapping can hide most of
   the rest. This is the largest single-GPU lever left.
3. **Launch batching** (compute side): 4 launches per (token, expert) at 76 us/pair against a 6.4 us floor.
4. **Grouped MoE per (layer, expert)** for prefill (I-055): one pass per expert per chunk instead of per (token,
   expert) — the prefill-side equivalent of the same idea.
5. **The PCIe proof**: after 2-4, show the residual is *bytes/PCIe_bw* — a pure-copy baseline on the same box, the
   fetch at 1 vs 4 streams, and a per-token byte count times the measured rate against the observed time. If those
   agree, single-GPU is finished and the number is the ceiling.

### Phase X — scale out, justified by Phase S's number
EP=4 residency (I-059 + the 4-rank wiring, 68 GB of experts over 4 x 16.66 GB — marginal, which is why FP8 dense and
tight KV matter), then re-run the same attribution. Only then does the ladder's higher rungs (decode <= 30 <= 15 <= 8 ms)
mean anything at 4-rank.

## LANE QUEUE (so the pipeline never idles) — updated 2026-12-02

**Rule learned the hard way (user asked "why did you stop?"):** never end a turn with an idle GPU while a lane is queued.
Merging a lane is not the end of a cycle; dispatching the next one is.

State: main `2daa04e`. Decode **179.7 ms/token (5.6 tok/s)**, prefill **61.4 ms/token (16.3 tok/s)**; GPU execution ~85 ms
of the step, fetch exposed ~70, host assembly ~51. Basalt (the competitor) is stopped; the box is ours.

| # | lane | measured headroom | gate |
|---|---|---|---|
| 1 | **Y (in flight, `a03732d8`)** `gemv_nvfp4_f32` rows/block + `moe_router_topk` threaded | 20.2 + 6.3 ms | bit-identity split vs unsplit; audit `each` µs before/after |
| 2 | hyper combine/norm still 1 block | 7.9 ms | same |
| 3 | **I-066** `real_layers` fails at baseline + the gate skips it | blind spot, not speed | verdict by inspection, named skip |
| 4 | re-audit: GPU execution vs fetch exposed vs host assembly | attribution | the audit instrument is in-tree |
| 5 | then decide FP8 dense (I-057) / TP=4 (scale) / MTP (I-058) on the *ratio*, now that decode has moved 5.6 tok/s | — | user's sequencing: base speed first |

**Measurement rule from stage 40:** a wall delta under ~10 ms is not evidence — the fetch spread is ±10 ms. Use per-launch
device events for anything smaller; keep the wall medians for the campaign-level number.

## Efficiency metrics are now part of the harness (user, 2026-12-02) — I-067

**The objection:** "the time windows are kind of a lossy measure without more context... having no visible effect on the time might
still be a win if it's more efficient elsewhere."

**Recorded as a standing rule:** a campaign number now carries, alongside ms: **J/token** (GPU + CPU), **bytes/token**, **achieved
GB/s and % of the 427 GB/s roofline**, **SM/memory utilisation (mean/max)**, **SM clock**, **throttle reasons**, and the **GPU-busy
integral**. Four lanes produced collapsed spans with flat walls, so wall alone cannot separate "overlapped term removed" from "nothing
happened" — these columns can.

**Measured range the panel must resolve** (live capture during another lane's forward): power **6.56 → 114.13 W**, SM util
**0 → 100 %**, SM clock **397 → 3030 MHz**, sustained draw well under the 180 W limit.

**Why it matters for the current bottleneck:** stage 46 showed the GPU is **65 % busy** in prefill and hidden under a host that is
100 % busy issuing 1.33 M launches. So GPU time is now a *fraction* of wall, and **energy per token is the honest cost** — a launch-count
reduction should show up as J/token falling even before the wall moves.

**Implementation:** `host/src/perf/efficiency.rs`, NVML via `dlopen` (no `nvidia-smi` subprocesses) + RAPL, 10 Hz thread, per-sample
medians with p10/p90, ledger schema 2, non-vacuity scripted idle-vs-loaded test, and timing medians asserted unchanged with the meter
attached. Committed in slot-3 (`2e1bc90`); **full gate owed when the GPU frees**.

## HARD RULE before every dispatch (learned by losing a lane, 2026-12-02)

**A lane was dispatched on a slot 42 commits behind main**, built a coherent 2,100-line feature against stale code, and then a merge
reverted main's newer fingerprint test (my `--theirs` resolution) before a union resolution duplicated a function. The rebase cost a
full window and it was entirely avoidable.

**Every dispatch now begins with:**
```
git -C .agents/worktrees/slot-N checkout --detach main     # and the brief quotes the resulting sha
git -C .agents/worktrees/slot-N status --porcelain          # must be empty
```
and the brief's first line states **the sha the lane is based on**. If a lane's work later needs rebasing, that is the evidence that the
rule was skipped.

**Two merge rules that came out of it:**
- **Never resolve a conflict with `--theirs` wholesale.** AE's `notes`/`efficiency` conflict was *additive on both sides*; the union was
  right and `--theirs` reverted a test fix.
- **A rebase beats a merge when the base is far behind.** Check `git merge-base main <commit>` and `git rev-list --count base..main`
  first: if the answer is "dozens of commits", rebase.

**Cross-lane interference, again:** one lane ran `gate.sh` (which uses GPUs) while another was measuring, and the fingerprint may have
voided the measurement as a foreign tenant. The rule stands — **one GPU lane at a time, and a CPU-only lane must not run the gate.**

> **Worker model (set by the user 2026-12-02): `syn:large:text`.** All lanes dispatch with `model: "syn:large:text"`. This replaced
> `opencode-go/deepseek-v4.1-flash`; do not drift back to it by copying an old dispatch.
