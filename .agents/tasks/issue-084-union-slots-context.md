# I-084 — `unionSlotsOf` scales with context while its scratch term is a constant: the 262k load refuses

## The defect (I-083, measured)
`unionSlotsOf = min(16·slots, arena_length)` makes the three gathers grow with **context**, but `forward_scratch_fixed` is **one constant**. Measured on
the real-config carve at **262,144**: the buffers spend **60,030,976 B more** than the formula — **58,998,784** union gather at 32,816 rows plus
**1,032,192** of `rope_positions` (already context-scaled before I-083). Consequences:
- a 262,144-token load fits **~22 fewer expert slabs** than the 256 K rows promise;
- `State.bind`'s **carve equality assert would refuse the region** — i.e. the user's target context does not load.

## The decision (mine, so the lane is not blocked on it)
**Cap `unionSlotsOf` at the QSA ceiling and make the term a genuine constant.** `slots` saturates at `block_topk·ratio = 2,051` (I-081 measured the
saturation), so `16·2,051 = 32,816` is a **constant upper bound** once saturated — the union never needs more. Capping it there:
- makes `forward_scratch_fixed` honestly fixed, so the carve equality holds at every context;
- keeps the union exact at the saturation point, which is the worst case;
- costs the scratch of 32,816 rows once, instead of an ever-growing term.

If you find a reason this is wrong — e.g. `slots` can exceed 2,051 for a reason I-081 missed — **stop and report it**; the cap must not truncate a
union, and a truncated union is a wrong answer, not a smaller buffer.

## Acceptance
1. The carve equality holds at **262,144** and at **4,096**: `State.bind`'s assert passes, and the plan's byte accounting reproduces the allocations
   byte for byte at both contexts (the no-carve-arena measurement method I-083 used).
2. `unionSlotsOf` is a **constant** with the derivation in a comment, and a test pins it at the saturation case (2,051 visible) and just past it.
3. **Bit-identity past 2,051** still holds (gathered keys per row and the per-row mask match the per-row path).
4. **The owed A/B**: prefill 448-chunk at `past > 2051`, `before` vs `after`, **one run each** (state it as single-run), with the **id list count + FNV
   hash**; plus the `visible ≤ 2051` confirmation (17.22 ms/token class, ids exact `279, 2614, 10895, 11, 321, 3019, 25522, 1518`).
5. Both gates, foreground, quiet box.

## Do not
Do not grow a buffer to cover a formula error in the other direction. Do not loosen the carve equality assert. Do not change the default chunk. Do not
touch decode. Do not attempt a 16,384 chunk.
