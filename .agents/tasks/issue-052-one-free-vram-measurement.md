# I-052 — one free-VRAM measurement per session, and a refusal code that says which check refused

## Why — two symptoms, one cause, found while fixing I-043
`inferno_load_open` **caches** free VRAM once; `inferno_load_arena`'s guard compares against that cached figure;
`DeviceSession::free_vram()` is a **live** re-measurement. Three consumers, two different numbers, and the gap is
whatever another context allocates in between (I-043's flake was exactly 2 MiB of driver granularity).

Two consequences, both measured tonight:

1. **A test cannot tell which refusal fired.** Mutation B2 — delete the capacity guard entirely — leaves
   `an_overcommitted_arena_is_refused_before_anything_is_allocated` **green**, because a `cuMemAlloc` OOM maps to the
   same `LoadError::Refused`. So the test's name and its old comment both over-claimed, and I-043 honoured one of
   them by making the comment honest instead.
2. **A legitimate plan can be refused for the wrong reason.** `load_with` sizes the plan from a **live** measurement
   while the guard uses the **open-time** figure, so free VRAM dropping in between refuses a plan that fits. That is
   a production refusal, not a test artifact.

## Scope
1. **One measurement per session**: take free VRAM once, store it, and have the plan sizing and every guard use
   *that* number — or re-measure once and update the stored value at a documented point. Pick one and write down
   which, because the two consumers must not disagree.
2. **A distinct refusal code for a capacity refusal** (e.g. `capacity`, separate from a driver OOM / `Refused`), so a
   caller and a test can both tell "we refused it on purpose" from "the driver said no".
3. Update `an_overcommitted…` to assert the *distinct* code, which makes mutation B2 fail as it should.

## Acceptance
1. **Mutation B2 now fails**: deleting the capacity guard must make the overcommit test fail, and the refusal the
   test sees must be the capacity code, not `Refused`. Paste both runs.
2. The distinct code is exercised by an existing or new test (not only by the mutation).
3. `the_real_checkpoint_loads_into_four_ranks_and_reproduces_the_baseline` still passes, and a plan that fits is
   still accepted on a live-shrinking device (state how you made that deterministic — e.g. by measuring once).
4. `gate.sh --rust-only` × 5 green, `--core-only` green; no assertion weakened; the `DEVICE` mutex from I-043 stays
   (it is still needed for cross-*process* noise, which no in-file lock can cover).

## Out of scope
The tier/pool work, TP placement, anything on the forward path.
