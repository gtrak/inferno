# I-099 — make the 16 ms measurable, then cut the 13.4 ms tier assembly

## The step, measured (stage 67)
```
75.7 ms/token = 42.27 kernels + 17.3 fetch exposed + ~16 ms host work the device does not cover
                                                             └── 13.4 ms = the tier's host-side assembly
```
The **16 ms is inferred** (`75.7 − 42.27 − 17.3`), not measured, because **`INFERNO_KERNEL_AUDIT_HOST=1` prints nothing in the Rust-driven process**
(stage 61's defect, still open). It is the only instrument that sees the per-launch host time, and it is the ceiling of what a CUDA graph could ever buy.

## Scope, in this order
1. **Fix the host-launch audit.** It works in the Zig-driven path and prints nothing when Rust drives the process. Find why (an env var not propagated across
   the C ABI? an initialisation order? a silent early return?) and make it **fail loudly** rather than print nothing — a silent instrument is how this defect
   survived four stages.
2. **Measure the 16 ms directly**, split by kind: launch issue, tier assembly, and anything else. Name the top three contributors with numbers.
3. **Then cut the assembly term.** It is host-side work between the ids arriving and the MoE launching: fetch decisions, copy issue, slot ownership, event
   ordering. Candidates, in order of expected value: hoisting work the device does not depend on, batching the copies, and removing per-layer bookkeeping that
   can be computed once. **Do not touch stage 45's `slot_read` ownership ordering** — it is load-bearing.
4. **Say whether graphs would still be worth anything** after the cut: if launch issue is a few ms, the graph lever is a few ms, and that is a finding.

## Acceptance
1. The 16 ms **measured**, with its split, and the instrument defect fixed with a test that would have caught it.
2. The assembly term reduced, with a **wall** number from a clean run (host audit **off**) against **77.411 ms/token** — the last clean number, ids
   `279, 2614, 10895, 11, 321, 3019, 25522, 1518` (8 ids, FNV-1a-64 as the harness prints it).
3. Ids exact; prefill 448-chunk unchanged; `real_quality` unchanged.
4. Both gates. **A null is a valid result** — reported as null.

## Rules
FP8 default untouched. Nothing else on the box during a measurement (a sibling lane voided two runs tonight at 0.58/0.79 against a 0.5 tolerance); start a run
only under load < 1.5. `INFERNO_KERNEL_AUDIT_HOST=1` runs are attribution only, never wall. No commit; patch to `/tmp/laneBW-*.patch`.
