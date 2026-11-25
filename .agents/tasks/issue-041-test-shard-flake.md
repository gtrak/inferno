# I-041 — the Zig test shards abort intermittently (signal 6 at a free)

**Severity: blocks trusting the suite as a migration gate.** I-037 and I-038 both land on the promise that
"the suite is green" means something; a suite that aborts 1 run in 3 cannot carry that weight.

## Symptom

`zig build test --summary all` (the sharded run: one shard per GPU, quad-rank group last) aborted once in
three standalone runs during I-040:

```
model.runtime_check.test.a prompt longer than the arena is refused before any compute
signal 6 (SIGABRT), unreachable at c.free / std/heap.zig
```

It did not reproduce in the next run, nor inside `tools/gate.sh`. Guards bands were **on** (default) for the
aborting run. The Zig source is byte-identical to main, so this is pre-existing, not caused by I-040.

## Why this is not "just a flake"

- A SIGABRT inside `c.free` means the allocator saw a pointer it did not own — double free, use after free,
  or a free through a different allocator/context. That is the same family as the five seam bugs of
  2026-11-24 and exactly what `hw/epochs.zig` and the guard bands exist to catch.
- The shards pin one **GPU** each via `CUDA_VISIBLE_DEVICES`, but that does not isolate the **host
  allocator or the driver context**: several Zig processes now run concurrently on one box, and the
  `runtime_check` tests allocate and free device buffers.
- "It passes on retry" is silence-as-pass at the process level. The suite must be deterministic, or the
  nondeterminism must be named and bounded.

## Hypotheses, cheapest first

1. **Concurrent shards share host-side state.** Two processes, one driver, one set of device buffers in a
   guard-band registry: a free in one process racing the registry of another (only if any registry is
   process-external — verify, do not assume).
2. **The arena in that test is freed twice on an error path** — the test's own teardown after an expected
   refusal. Reproducible in isolation by running the single test in a loop (100 iterations), which is cheap
   and decisive.
3. **Guard-band bookkeeping itself** (band byte + payload free) mis-handles a zero-length or
   refused-allocation path.
4. **Driver-level context contention**: two contexts, one device — the previously measured 2-of-5 flake had
   this shape, and the shards only pin visibility, not serialisation.

## Deliverable

- A reproduction that fails reliably (a loop over the single test, or a script that runs the sharded suite
  N times and reports the failure rate). No hypothesis is accepted without one.
- Root cause, or a bounded statement of the nondeterminism with evidence.
- A test that fails if reverted (the regression guard).
- If the cause is cross-process device contention, decide deliberately: serialise GPU shards, or give each
  shard its own device *and* its own state — and record the measured cost of serialising, since it is the
  difference between a 25 s and a ~60 s suite.

## Alignment

Suite green **N times in a row** (N ≥ 20) is the acceptance criterion, with the failure-rate measurement
attached. Gate stays green. No assertion weakened; no test skipped to make it pass.
