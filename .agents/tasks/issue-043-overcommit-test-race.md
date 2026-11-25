# I-043 — the overcommit-refusal test measures free VRAM twice and can pass when it should fail

**Found by:** the I-017c stage-A lane, which hit it once and then could not reproduce it.

## Symptom

`host/tests/load_real.rs::an_overcommitted_arena_is_refused_before_anything_is_allocated` failed once, in a gate
run immediately after the Zig suite, and passed alone and in two later full gates.

## Cause, as reported and confirmed by reading the test

The test asks the session for free VRAM at open, then requests `free_now + 1` bytes. **`free_now` is a fresh
`cuMemGetInfo`.** If another process (or a previous test in the same run) releases or takes memory between the
two calls, the requested size is no longer over the free amount, the capacity check legitimately passes, and
`cuMemAlloc` may even succeed — so the test sees `Ok` where it expects a refusal.

That is a test that cannot fail deterministically, which is the silence-as-pass class: it will be green most of
the time and green for the wrong reason.

## Fix

Compare against **`free_at_open`** — the value the session recorded and the test then reasons about — not a
fresh measurement. If a live measurement is also wanted, it belongs in its own assertion with its own tolerance,
not folded into the refusal case. A refusal test must be a property of the number the session promised, not of
whatever the driver answers a microsecond later.

## Why it is worth doing now rather than later

Every remaining lane loads the real checkpoint through this path, and the arena refusal is the guard that stops
an overcommitted load from reaching `cuMemAlloc` and failing with a driver error nobody can attribute. A
probabilistic guard on the load path is exactly the kind we have said is decoration.

## Acceptance

- The test is deterministic: 20 consecutive runs, no failure, with the shared-device mutex held as it is now.
- A test that fails if reverted: requesting `free_at_open + 1` is refused even when live free VRAM has changed.
- No assertion weakened; the live-number behaviour, if kept, is a separate named test with a stated tolerance.
