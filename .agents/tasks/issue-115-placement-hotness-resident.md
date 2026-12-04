# I-115 (R3) — placement as the primary design axis: hotness-ranked, resident per mode

## Why
**95.9 % of our 17.3 ms exposed fetch is copies already on the wire**, one 2.77 MB slab takes 389.2 µs on one stream (7.11 GB/s), and four concurrent streams get
28.69 GB/s aggregate — the box is four independent ×4 slices, so no scheduling change makes a saturated slice faster. The only levers are fewer bytes and residency.
EP measured **116.3 vs 142.1 ms** and its advantage was *entirely* that its quarter-sized tier stayed resident with a fetch term of exactly zero.

## Scope
1. **Hotness-ranked placement**: homes dealt in routing order (our current partition is four contiguous 128-expert shards), so VRAM buys the experts actually used.
   Measure the hit rate and bytes/token against today's 268.2 MB/token.
2. **Residency per mode**: for a mode whose tier fits (EP=4 at 4,096 already shows the shape), make the working set **resident** rather than pooled, with a measured
   statement of what fits and at what context it stops fitting.
3. **The pool stays as the fallback**, not the foundation.
4. Report the exposed/hidden split, bytes/token, and wall — and at what context each mode's residency breaks.

## Acceptance
Bytes/token and exposed fetch measured against **268.2 MB / 17.3 ms**; hit rate measured; wall from a clean run; ids exact; KL unchanged; both gates. Do not change
the kernels.
