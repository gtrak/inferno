# I-070 — attribute the GPU's own time: both phases are GPU-bound and we do not know on what

## Why this is now the only question that matters (stage 51, measured)
```
decode  --steps 32   93.8 ms/token   GPU busy 94.4 %   idle 5.25 ms   bytes 362.3 MB   J/token 5.899
prefill 448 tokens   24.29 ms/token  GPU busy 100.0 %  idle 0          bytes  57.7 MB   J/token 2.355
```
So decode spends **~88.5 ms of GPU time per token** and prefill **100 % of 24.29 ms/token**. Host-side work has been shown three times
over to be *overlapped*, not wall (I-064, stage 45, stage 51). **Everything left is GPU work**, and the earlier GPU attributions are
stale or invalid:
- stage 43's "35 ms of 4,111 launches" was a CUPTI lower bound (it ran out of events) on a **pre-batching** binary;
- the stride-200 event sample was invalidated in stage 48 (21.5 s of "device time" inside a 16.6 s wall);
- since then, launches fell from 4,111 to a few hundred per token (stage 48-49), so a **full, unsampled event audit is now affordable**.

## Scope
1. **Per-kernel-family GPU time for one decode token** (steady state, ~16 tokens in) and one 448-token prefill chunk — a full event audit
   now that launches are few. Rows should sum to the measured busy time within 10 %.
2. For each family, also report **bytes moved and achieved GB/s**, so the table says which families are at the 427 GB/s roofline and which
   are running at a fraction of it. That ratio, not the ms, is the lever.
3. Name the **largest family by ms** and, separately, the **worst family by % of roofline** — they may differ, and the second is usually
   where a fix exists.
4. Stop. Do not optimise in this lane.

## Acceptance
1. Two tables (decode token, prefill chunk) summing to the busy time within 10 %, with achieved GB/s and % of roofline per family.
2. The two named targets, with the arithmetic for what each would be worth if it reached the roofline.
3. Ids unchanged (they cannot change; no forward edit), gates green if any file is touched at all.
4. If a family shows **>90 % of roofline**, say so — that one is finished and should not be revisited.

## Notes
- Expected suspects, to be confirmed or refuted by the table rather than assumed: the dense GEMV family at batch 1 (the f32 slab GEMV was
  measured at **68-74 GB/s against a 427 GB/s roofline**, stage 41), the attention/GDN chain, and elementwise/hyper.
- Do not use stride sampling unless a full audit truly does not fit; if you must sample, state the stride and prove the extrapolation
  against wall time (the stage-48 test).
