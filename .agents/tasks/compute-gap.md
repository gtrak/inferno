# The compute gap: where our device time goes, and the order to beat it down

Measured 2026-12-11, `INFERNO_LAYER_COST` family attribution (commit `c0bab79`, table in
`per-family-cost.md`), chunk 16,384 tokens, 12 layers, 262,144 context, walk 4,096, rank 3
(the wall rank). Compared against the peer engine's `--prefill-profile` at the same chunk shape
(its CUDA1 = layers 35-47, 12 chunks of 16,384 tokens, per-chunk figures divided out).

**Device time is 3.0x theirs, and the gap has a shape:**

| family | ours ms | theirs ms | ratio | absolute gap |
|---|---:|---:|---:|---:|
| QSA attention | 1,552 | 260 | **6.0x** | **-1,292** |
| GDN | 1,086 | 417 | 2.6x | -669 |
| hyper read | 830 | 166 | **5.0x** | -664 |
| indexer (scores+select) | 863 | 297 | 2.9x | -566 |
| routed experts | 994 | 430 + 221 GEMM | 1.5x | -343 |
| QSA projections | 304 | 111 | 2.7x | -193 |
| router | 74 | 12 | **6.2x** | -62 |
| shared expert | 94 | 47 | 2.0x | -47 |
| hyper write | 101 | 116 | 0.87x | +15 |
| inputs (embed/hand-off) | 0 | 96 | - | +96 |
| **device total** | **5,918** | **1,951** | **3.0x** | **-3,967** |

Two families are already faster than theirs (`hyper write`, `inputs`); everything else is behind,
and the deficit is concentrated: **QSA attention alone is 33 % of it**, and the top four families
are 80 %.

## The queue, by absolute gap

1. **QSA attention** — -1,292 ms. 6.0x on the largest single family. Start here.
2. **GDN** — -669 ms. Their largest family at 25 % of their compute; ours is 2.6x slower.
3. **hyper read** — -664 ms. 5.0x, and a mixer read should not cost five times theirs.
4. **indexer** — -566 ms. 2.9x; superlinear in tokens (90 ms at 8,192 vs 863 at 16,384), so it is
   the family that most affects the *long-context curve*.
5. **routed experts** — -343 ms, via fp4 (`INFERNO_EXPERT_MMA=fp4x2`, two-term, checkpoint needs no
   requantisation, measured 400.43 TF through smem+ldmatrix). The earlier "wash" was measured on a
   fetch-bound wall and is void.
6. **QSA projections** — -193 ms. 2.7x.
7. **router** — -62 ms. 6.2x in ratio but small in absolute; cheapest to fix while nearby.
8. **shared expert** — -47 ms.

## Rules for this workstream

- **Arithmetic changes here, so the gate is KLD <= 0.05568, not byte-identity.** Each arm reports
  its KLD. A family kernel rewritten to the same arithmetic can still be byte-identical; check
  which it is and say so.
- **Measure the family, not the wall, first.** A 20 % kernel win inside a 33 %-of-device family moves
  the wall by ~2 %; only the top four families move it. Do not micro-optimise outside them.
- **Every claim carries the same shape**: chunk 16,384, context 262,144, walk 4,096, rank 3, per
  family, ms and share, beside theirs.
- **The wall is not only compute.** At the time of this table the wall was 19,643 ms: device 5,918
  (30 %), fill 9,271 (47 %), exposed fetch 2,766 (14 %), host/other ~3,175 (16 %, derived by
  subtraction and never measured directly). The residency rewrite attacks the fetch and host terms;
  this workstream attacks device. Neither alone reaches 5,500 t/s: matching their device (1,951)
  with ~500 ms of overhead gives ~6,700 t/s, and that is the target shape.
