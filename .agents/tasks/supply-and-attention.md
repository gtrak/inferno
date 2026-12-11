# Supply line: stopped after one attempt (with the reason). Attention: the loop order is already block-major, and the defect is the 16-row tile.

## 1. The static set through the planner: more than one arm, so it stops here

Attempted, per the brief: raise `SwapSet.hot_slot_count` to the device tier bar a 512-slab streaming
tail and let a first-touch fetch prefer a free never-evicted slot. **It aborts at load** (SIGABRT,
`reached unreachable code`, no `tier addresses` line, 0 forwards). `SwapSet.initHot` ties the hot count
to the plan's VRAM split, so the number has to come from `placement.policyHotSlabs`, not from the tier's
init call. Reverted.

**And the planner change alone would not reach the target, for a reason worth recording before anyone
builds it.** `policyHotSlabs` gives this shape **2,724 device slots** (480 hot + 2,244 pool), not the
3,683 the 7,383-fill bound assumed (that number came from the arena arm's config, whose pool was
larger). At 2,724 slots against 6,144 distinct slabs and 18,432 accesses:

| resident set | hits (upper bound) | fills (lower bound) |
|---|---:|---:|
| 3,683 (the bound's assumption) | 11,049 | **7,383** |
| **2,724 (this plan's actual device slots)** | **8,172** | **10,260** |
| today's LRU (measured) | 5,680 | 12,752 |

So a *perfect* static set at today's sizing is **12,752 -> ~10,260 fills, 35.3 -> ~28.5 GB, span 5.2 ->
4.2 s** - a real 20 % cut, but not the 42 % the target states, because the resident set the planner can
afford is 2,724 slabs and not 3,683. Reaching 7,383 needs either more VRAM for the tier or mass-driven
admission at the chunk boundary (which I did not build in either attempt).

That is more than one arm - planner change, the loader's admit loop, two digests, one arm - so per the
brief the supply line stops here and attention starts.

## 2. QSA attention: the loop order is not the defect

Read, not measured. `attn_prefill_mma` (`core/src/kernels/attention.cu:1393`) is **already
block-major over keys**: a CTA owns a 16-query m-tile (`mma_rows = 16`, grid.y = rows/16), loops key
tiles of 64 (`mma_keys_per_tile`), stages each tile's V into shared memory once, reads K per warp for the
QK^T, and runs the online softmax across tiles. So "iterate the selected blocks, stage each once, apply
to every query that selected it" is what it does within a tile - the parent's requested restructure is
**already the loop order**, and changing it is not where the 7.3x is.

**What is left is arithmetic intensity, and it is a 16x gap with a clean first step.** Per (16-query
tile, 64-key tile) the CTA reads 64 x 256 x 2 B of K + the same of V = 64 KB to do
2 x 2 x 16 x 64 x 256 = 1.05 MFLOP: **16.4 FLOP/B**. This box's link is 448 GB/s, so 16 FLOP/B caps the
kernel at ~7.3 TF - and the family's measured rate, at 629 ms per indexed layer with the dense-union
arithmetic, is the same order. Doubling the query rows per staged tile (`mma_rows` 16 -> 32, two m-tiles
sharing one staged K/V) doubles the intensity to 33 FLOP/B and costs 32 more accumulator registers per
thread, which fits register file. That is the first change to try, and it is per-row order-identical -
the online softmax for a row still accumulates over the same key tiles in the same order - so it should
be **byte-identical**, which is the better claim and the cheaper gate.

**The second question, unmeasured and bigger:** how much arithmetic the union gather hands the kernel.
`qsa_attn` swings 463-916 ms across twelve identically shaped layers while `qsa_proj` and `indexer` are
flat to +-5 %, which points at the *selection's shape* (the union's slot count) rather than at the
tiling. A one-line probe at `attendUnion` (the `gathered.count` it already computes, and the per-row
selection lengths) answers it in one arm: if the ratio is ~9x, the fix is packing queries per selected
block, not the tile; if it is ~1x, the tile above is the whole answer.
