# I-085 — the state reservation is short at 32,768 (by 14,966,784 B) and the load dies; make the grid hold at EVERY context

## The defect (measured, lane BG, 10:11)
```
loaded: bound, arena 11853791232 B, state offset 9953071104 B, reserved 1900720128 B
state: 33554432 B asked at 1882132480 of 1900720128 B reserved
error: cuMemFreeHost: driver_invalid_value
exec: initLoaded failed
```
The ask ends at **1,915,686,912** against a reservation of **1,900,720,128** — **short by 14,966,784 B**. The load then dies on `cuMemFreeHost` with
`driver_invalid_value`, which may be a secondary symptom or its own bug: say which, with evidence.

**Why this is the worst possible shape:** I-084 validated the formula at **4,096** and **262,144** — both exact, delta 0 — so the grid is right at the
endpoints and wrong in between. A two-point check cannot see that, and any context the campaign actually uses (32,768, 65,536, 131,072) is in the blind spot.

## Scope
1. **A property sweep, not two points.** For a list of contexts spanning the range (at least 1,024, 2,048, 4,096, 8,192, 16,384, 32,768, 65,536,
   131,072, 262,144, and the boundaries of any piecewise term), assert **allocations == formula byte for byte** using I-083/I-084's no-carve-arena method:
   build a `State` from the real checkpoint config and sum the allocations. The test must **fail** on the current tree at 32,768 and pass after the fix.
2. **Find the missing term**, name it, and derive it in a comment: 14,966,784 B at 32,768 is ~456 B/token, or a single 14.27 MiB buffer, or a rounding term
   — determine which, from the code, not by fitting the number.
3. **`cuMemFreeHost: driver_invalid_value`**: is it caused by the overrun (a partially-constructed `State` freeing something it never mapped), or is it
   independent? If independent it is a second defect — report it rather than folding it into this one.
4. **Then 262,144 for real**: it still refuses with `vram_below_resident_set` — that is **capacity, not arithmetic**, and it needs I-042's layer-sharded KV.
   Do **not** try to make 262k fit by shrinking a reservation; state what the shortfall is and leave the capacity question to I-042.

## Acceptance
1. The sweep as a test: fails at 32,768 on the current tree (paste), passes after (paste), and covers the listed contexts.
2. The missing term named and derived; the grid's piecewise boundaries stated.
3. The `cuMemFreeHost` verdict with evidence.
4. A load at 32,768 that completes and runs a forward with **ids exact** (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`) and prefill cold **3,617**.
5. Both gates, foreground, quiet box.

## Do not
Do not shrink a reservation to make an allocation fit — the allocation is the requirement and the reservation must meet it. Do not fix the two endpoints and
call it done: the sweep is the deliverable. Do not touch decode or the default chunk.
