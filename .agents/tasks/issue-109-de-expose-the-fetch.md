# I-109 — de-expose the fetch before shrinking it: move the gather onto a side stream with a device-side hit list

## Where this comes from
`why-basalt-is-faster.md` §3b/§4.3b, after the user's correction. Both engines move expert blobs over the same class of link — theirs **≤ 64 MB/token**, ours
**268.2 MB/token** — but **theirs is 0 exposed and ours is 17.9 ms exposed** (of a 30.0 ms span, with 9.5 ms of that span being our host assembly). Their swaps run
as **periodic overlapped refresh rounds on a side stream** (`expert_tier.hpp:296,402`; `docs/configuration/adaptive.md:3,20`); ours runs the copies inline, on the
compute stream, in the layer that needs them.

So the ordering is: **hide what we already move** (this lane) **before** reducing it (EP residency, I-097/I-105).

## Scope
1. **Put `gather_experts`' copies on a side stream**, with the compute stream waiting on an event only at the point of use. The copies are per-peer P2P; they do not
   depend on the current layer's dense work, only on the previous layer's router output. Measured expectation from the analysis: **1.23–1.32×** on the step
   (17.9 ms exposed → a few ms), and it needs **no coverage change**.
2. **Feed it a device-side hit list** where possible, so the host does not have to be in the loop to start the copies: the router's top-k is already on the device for
   the MoE launch, so the "which slabs" decision can be made there rather than after a D2H readback. If a partial version is all that fits, do the side stream only and
   say what the device-side list would add.
3. **Keep the ownership rules**: stage 45's `slot_read` ordering is load-bearing. A copy on a side stream must not let a slot be swapped while it is in flight.
4. Report the span/exposed split before and after (`INFERNO_FETCH_AUDIT=1`), the wall from a clean run, and whether the 268.2 MB/token changed (it must not).

## Acceptance
- Exposed fetch down, span unchanged or slightly up (that is the expected shape when hiding), with the audit numbers for both.
- Wall from a **clean run** (host audit off, load < 1.5 at start) against **71.08 ms/token**; ids `279, 2614, 10895, 11, 321, 3019, 25522, 1518`; prompt A
  `130d0de5c58edc70`.
- **Slab images bit-identical** (`check_tier_resolution`'s `equal == 1` on a fetched slot), `real_quality` unchanged (KL `9.0522e-3`, top-1 `9/10`), ids exact.
- No change to bytes/token — this lane hides, it does not shrink.
- Both gates.

## Rules
One lane; runs start under load < 1.5; voided runs reported not quoted. Do not change the pool's eviction policy or the expert partition. If hiding is impossible for a
structural reason (a dependency on the current layer's own output), name it precisely and stop.
