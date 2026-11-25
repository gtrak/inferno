# I-047 — the measurement harness the campaign is missing (bench, ledger, watchdog, lock)

## Why
Re-reviewing the inference-optimisation skill produced one finding about this repo's *process*: **every
performance number here is a single run.** The skill's ground rules (median of ≥6 samples, control →
candidate → control, environment recorded and runs voided when it changes, one GPU job at a time, a
watchdog on the memory cap, a machine-readable ledger) are unmet, and until they are, no perf claim in
this repo is evidence. This issue builds that, before any hill-climbing.

## Measured starting point
- Sharded test suite: **24.3–24.8 s** warm; full gate **141–156 s** warm, ~400 s cold.
- One real forward: **9.96 s** for 66 tokens (single run — see above; that is the point).
- Fetch pool is **9–10 slots** (driver `free_bytes` over-reports); cold slab fetch **766–786 µs**.
- Checkpoint load is 52 GB behind `INFERNO_SHARD_LOAD=1`; peak RSS 39.89–40.67 GB.

## Scope (45 min)
1. `host/src/bin/perfbench.rs` (host, metrics/ownership layer — not `server/`, not the Zig core): drives a
   named scenario through the public ABI, takes `--samples N` (default 6), reports **median, p10, p90**, and
   refuses to report a median from fewer than 6 samples.
2. **Environment fingerprint**, recorded before and after each run: GPU clocks, memory used per device,
   load average, the tenant set on all four GPUs (a foreign context invalidates the run), and the git rev
   of engine + host. **A run whose before/after fingerprints differ is voided, not reported.**
3. **Watchdog**: a poll on RSS and per-device VRAM with a cap; on breach it kills the run, writes the
   ledger line with `outcome=killed`, and exits non-zero.
4. **Ledger**: one JSON line per run appended to `.agents/perf/ledger.jsonl` (git-ignored): scenario,
   git revs, fingerprint hashes, samples, median/p10/p90, outcome, void reason.
5. **Lock**: a single exclusive `flock` on `.agents/perf/gpu.lock` around any GPU-touching run, so lanes
   cannot overlap. Refuse with a named code, never wait silently.

## Acceptance (tests that can fail)
1. A unit test proves **the median is refused below 6 samples** (non-vacuity: the same code path returns a
   median at 6).
2. A unit test proves a **changed fingerprint voids the run** (mutate the fingerprint struct; assert
   `outcome=void` with the reason naming the changed field).
3. A test proves the **lock refuses a second holder** (spawn a holder, assert the named refusal code and
   that no timing is emitted).
4. A test proves the watchdog **kills on breach** using an injected cap (no real allocation needed).
5. A real scenario runs end-to-end and its ledger line parses; paste one line. Label it honestly
   ("first measured number" or "order of magnitude") in the report.

## Out of scope
Any optimisation. Any claim that the engine got faster. `THEORY.md`/`plan.md` edits (the orchestrator does
those). Do not weaken `gate.sh`.
