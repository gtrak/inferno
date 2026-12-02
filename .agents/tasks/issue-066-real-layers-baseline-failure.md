# I-066 — `real_layers`' routed-expert assertion fails ON MAIN, and the gate skips the file

## The fact
`host/tests/real_layers.rs` fails at its routed-expert assertion with `rel_rms ≈ 0.99` — and lane W verified by **stashing its
own diff** that **the baseline fails identically**. So it is not any recent change; it is either a stale/incorrect
assertion or a genuine mismatch in the routed path that every other signal hides (the 279/660 ids, the published-reference
quality rows, and the per-phase oracle figures all pass).

It is invisible to `tools/gate.sh` because the file is behind `INFERNO_SHARD_LOAD=1`, i.e. **a real-checkpoint test that
disagrees with the engine is skipped by the gate that is supposed to catch exactly that.** That is the blind spot worth
closing regardless of which answer is true.

## Scope
1. **Decide which it is**: read the assertion and compare what it feeds from each side (which provider, which rows,
   `rel_rms 0.99` means essentially no correlation — a wrong buffer, a wrong stride, or a stale expectation are the
   candidates, not a tolerance).
2. Fix the test if it is wrong, or fix the engine if the engine is wrong — **do not adjust the tolerance to make it pass**;
   a 0.99 correlation is not a tolerance question.
3. Then make the gate able to see it: either the test joins a gated suite that CI can run, or its skip becomes a **named
   skip reason** in the gate output so a skipped real-checkpoint test is visible rather than silent.

## Acceptance
1. The verdict, with the evidence: which side is wrong and why (`0.99` is decided by inspection, not by tuning).
2. The test passes for the right reason, or its refusal is named.
3. A gate run that lists it (or explicitly names it as skipped and why).
4. Both gates green.
