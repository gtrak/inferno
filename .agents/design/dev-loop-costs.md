# Dev-loop costs — measured observations (no fixes applied)

Captured 2026-11-25 during the I-017c campaign. Purpose: record where lane wall-clock actually goes, with the
measurement behind each item, so a later decision is made on evidence. **Nothing here is implemented.**

## Measured, in order of how much lane time they consume

| # | observation | measurement | cause |
|---|---|---|---|
| 1 | **Real-path verification reloads the 52 GB checkpoint once per test binary** | `real_layers` alone ≈ 20–29 s, of which the load is ~15 s; a lane runs it several times per pass | each integration test is its own process, and each opens the load session and copies ~16.4 GB/rank |
| 2 | **Cold cargo builds are 2–4 min per change** | observed repeatedly across lanes | every worktree has its OWN `target/` dir (`slot-1` 8.8 GB, `slot-2` 1.4 GB, main 6.3 GB; no `.cargo/config.toml`, so no shared target dir). Deps are recompiled per worktree |
| 3 | **A lane spends ~10–20 min of its window reading before writing** | stage briefs are long by design (state digest, invariants, conventions) and the run log is now ~1,600 lines | fresh context per lane (deliberate), so no carried state |
| 4 | **Verification commands exceed the 240 s tool-attention threshold** | earlier: `cargo test --workspace` 243 s (debug) and `zig build test` 30–46 s; full gate 150–400 s | resolved for the gate by `--core-only/--rust-only` (83 s each) and for tests by release mode; flagged here as the *class*: any single verification over 4 min produces an interruption |
| 5 | **Two of 17 lanes spent their whole window on analysis and produced no code** | stage J (tier premise wrong), stage C first attempt (aborted by an uninitialised field) | my briefs encoded wrong premises (tier reusable as-is; layer 0 has cold slabs; +169 MiB). A wrong premise costs a full window |
| 6 | **Lane context burn is high** | 190k–450k tokens per lane over 110–190 turns | long code files (exec.zig ~3.4k lines, loaded.zig ~1.2k, multi.zig 3.4k) plus repeated read/grep cycles |

## Measured, and NOT a problem (do not "optimise" these)

| observation | measurement | note |
|---|---|---|
| `zig build` warm | **0.09 s** | the Zig side is not the bottleneck |
| `cargo test --release -p inferno-host --lib --no-run`, warm | **2.99 s** | incremental Rust builds are fine |
| `cargo test --release --workspace --no-run`, warm | **0.11 s** (the 30.26 s seen once was the invalidation right after the `[profile.test]` removal) | do not chase the 30 s: it was a one-off |
| `cargo test --workspace` in release | binaries 15 MB instead of 108 MB; one target links in ~11 s wall / 97 s user (parallel) | release is now the project default for tests |
| worker timeout | harness default is **30 min**; four lanes briefed "90 minutes" were killed at 30 until `options.timeoutMs` was passed | a ceiling in prose is not a ceiling |
| gate | `--rust-only` **83 s**, `--core-only` ~3 min with bands on | split landed; full gate remains the final check |

## Release-for-tests costs panic traceability, and the escape hatch is known

Recorded after a lane spent six identical runs on a panic that printed no file:line. The cause was **not** the Zig
side: `libinferno_core.a` carries DWARF (`.debug_info` present). The **Rust test executable** is linked with
`debug = 0` - which is exactly the release-for-tests decision - so the panic printer had no line tables to read.

Working escape hatch, measured once and worth reusing verbatim:

```
CARGO_PROFILE_RELEASE_DEBUG=2  +  setarch -R (fixed PIE base)  +  addr2line per frame
```

That produced `inferno_model_measure_attention_loaded -> measureAttention -> runLoadedAttention -> attentionBlock ->
attentionBlockLoaded -> projectQHeads -> state.view -> assert` and the bug was found in minutes. So: release by
default is right, but a panic without a location should be treated as "turn on debuginfo for ONE run", not as a
mystery to re-run.

## Consequence worth recording

The dominant per-lane costs are (1) checkpoint reloads per test process, (2) per-worktree cold dep builds, and
(3) the 10–20 min of reading. Numbers 1 and 2 are mechanical and measurable; number 3 is the cost of the
fresh-context protocol and is only reducible by making each brief's *premises* right — item 5 is the evidence that
wrong premises are the expensive part, not reading speed.

A candidate that would address 1 and 2 at once (a single-load real-path harness; a shared `CARGO_TARGET_DIR` across
worktrees) is deliberately **not** implemented here.

## Performance measurement discipline (from the inference-optimisation skill, applied to this repo)

The skill's ground rules are not yet adopted here, and until they are **no performance number in this repo should be
quoted as evidence**. Concretely, the gaps:

| rule | our current state |
|---|---|
| ≥6 samples, median, ±5-10% noise band | every perf figure so far is a **single run** (e.g. "9.96 s for 2 tokens", "766-786 µs/slab") |
| control → candidate → control A/B | none; no candidate has been A/B'd against a control |
| one GPU job at a time, serialized by a lock | enforced by convention only; several lanes have overlapped by accident |
| environment recorded and runs voided if it changed | not recorded (load average, clocks, other tenants) |
| memory watchdog for the cap | none |
| stability gates before calling anything "best" (long-context needle, soak, greedy equivalence) | only the short-context quality gate exists |
| ledger of every run (`ledger.jsonl` + `PLAN.md`) | the run log is prose, not a machine-readable ledger |

The consequence is a rule for the campaign: **treat the existing numbers as orders of magnitude, not as measurements.**
The first performance lane is the harness (bench + ledger + watchdog + serialized queue), and only then the hill-climb —
in the skill's lever order: persistent JIT/graph caches, then CUDA graphs (~2x c1 on their own), then speculation, then
KV/state sizing, prefill chunking, and kernel work last.

One skill note that lands directly on this model: **"for hybrid SSM/GDN models, size the state slots — they, not KV,
often cap concurrency."** Ours confirms it: GDN state is 624 MB at 4k and 1,747 MB at 262k per rank, so state slots cap
concurrency before KV does.
