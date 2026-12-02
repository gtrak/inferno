# I-075 — stage B1b: fuse the fragment permute into the tier assembly (no extra pass)

## The decision (user, binding)
**Repack the hot set once at startup; never add a per-fetch pass.** Dense weights are resident so a one-time transformation of them is free
(that is I-071). Expert slabs churn — the pool holds 2,430 of 24,576 slabs (9.9 %) and a run produced **5,133 cold fills** — so a
per-fetch repack is a tax on the hot path. Measured, it cost **0.49 ms/fill = 2.75 s** and showed up as prefill fetch **1.389 → 2.806 s** and
decode **0.378 → 1.049 s**. Reverted on main; this lane restores the fragment layout the correct way.

**Chosen: option C — fuse the permute into the assembly copy that already happens.** `fillTierSlab` already gathers twelve tensors and three
scales per slab from the checkpoint mapping into the pinned bounce buffer. The permutation is of 32-bit words within (k/64 × n/8) tiles, so
it becomes a change of **destination offset** in a copy that is already being paid for — not a second pass over 2.76 MB.

## Scope
1. **Hot slabs**: repack once at tier open, as today (219 ms for 480 slabs — a startup cost, accepted).
2. **Cold slabs**: write the gather in **fragment order directly** into the bounce buffer. No second pass, no extra buffer, no extra bytes
   moved. Where the copy loop is per-tensor, iterate per tile so the destination is contiguous.
3. Keep the "one slot, one layout" property: the slot image stays fragment order, so the fragment GEMV and (later) the MMA both read it.

## Acceptance
1. **The fused image is byte-identical to the reference image.** Build both for the same slab — the current host repack (kept as a test-only
   reference) and the fused gather — and assert equality, for gate, up and down shapes. This is what proves the fusion is a permutation and
   not a re-derivation.
2. **The tax is gone**: prefill fetch span and decode fetch span back to the pre-merge record — **prefill 1.389 s**, **decode 0.378 s** on the
   same ids and fetch counts (**5,133 fills**). Report both spans and the per-fill cost. If the fused copy costs more than ~1.3× the plain
   memcpy, say so with the number; do not hide it in a total.
3. **Decode byte-identical** (the fragment GEMV already passes this; re-assert after the change): `real_pool_split` ids exact, prompt A, and
   the kernel-level byte comparison.
4. Repack counter: hot 480 at open, **cold 0 extra passes** — cold fills must no longer register a separate repack.
5. Both gates, foreground, quiet box.

## After this (stage B2, not this lane)
Wire the MMA into `routedExpertSlabRows` for prefill, measure MAC/s and % of peak at the real per-expert M (~8.75, padded to 64), then the
W4A4 quality table. Do not start it here.

## Do not
Do not add a second copy of the weights. Do not add a per-fetch pass. Do not change the summation order of any kernel that is bit-identical
today. Do not merge two changes.
