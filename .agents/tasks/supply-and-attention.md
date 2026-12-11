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

## 3. Attention's budget, computed from the kernel (no arm run)

**The kernel is not bandwidth-bound, and that changes the first move.** Per (16-query tile, 64-key
tile) the CTA reads 64 x 256 x 2 B of K plus the same of V = 64 KB for 1.05 MFLOP. Over a 2,048-slot
selection that is 2 MB per query tile, so one indexed layer at a 16,384-token chunk moves
24 heads x 1,024 query tiles x 2 MB = **~49 GB**, which at this box's 448 GB/s link would take 110 ms.
The family table says `qsa_attn` is **629 ms per indexed layer** (7,551 ms over 12), so the kernel runs at
**~78 GB/s = 17 % of the link**. It is not bandwidth-bound; it is **issue/latency-bound**, and the
occupancy arithmetic says why: 40,768 B of shared memory per CTA with 128 threads is **2 CTAs, 8 warps,
of 48 warp slots per SM** - ~17 % occupancy - and there is nothing behind a stall.

**Current shared-memory budget (measured from the source, `attention.cu`'s constants):**

| buffer | bytes |
|---|---:|
| `v_tile` 64 x 264 half (V staged per key tile) | 33,792 |
| `tile_scores` 16 x 64 float | 4,096 |
| `tile_p` 16 x 72 half | 2,304 |
| `tile_key` 64 int | 256 |
| `tile_mask` 16 x 2 uint | 128 |
| row_position, running_sum, row_correction | 192 |
| **total per CTA** | **40,768** |

Per thread: `accumulator[8][4]` = 32 floats, `scores[2][4]` = 8, plus the online-softmax scalars.

**Two tile shapes that fit, with their numbers:**

| shape | smem/CTA | accum regs/thread | CTAs/SM at 100 KB | warps/SM | K+V traffic vs today |
|---|---:|---:|---:|---:|---:|
| today: M=16, K-tile 64 | 40,768 B | 40 | 2 | 8 | 1.0x |
| **V tile 64 -> 32** (M=16) | **23,872 B** | 40 | **4** | **16** | 1.0x (transitions 2x) |
| M=32, K-tile 64 | 47,232 B | 80 | 2 | 8 | **0.5x** |
| **M=32, V tile 32** | **30,336 B** | 80 | **3** | **12** | **0.5x** |

**Which one to try first, and why it is the opposite of the brief's order.** Halving V's staged tile
costs nothing but transitions and takes occupancy from 8 to **16 warps/SM** on a kernel that is at 17 %
of its link - that is the lever that matches the diagnosis. Doubling M halves K+V traffic, which we are
*not* limited by, and it doubles the accumulators to 80 floats/thread (registers, not smem, become the
bind). The combination (M=32, V=32) is the one worth building second: 12 warps/SM *and* half the traffic.

Byte-identity: **both shapes are per-row order-preserving** - a query row still accumulates over the same
key tiles in the same order, and the online softmax sequence per row is unchanged - so the stronger claim
applies and digest equality is the gate, not KLD. If a shape changes the *key-tile order* (it does not,
by construction), KLD would be owed instead.

## 4. The V tile 64 -> 32 was built, measured, and REVERTED: it is not order-preserving

Implemented (smem 40,768 -> 23,872 B, `mma_keys_per_tile` 32, one 8-key n-tile per warp, one mask
word per tile), built clean, and the digest **moved**:

```
4,096 tokens, three forwards:  ROW-DIGEST 77a19a4d3dd473ba   (recorded: fcb9ded94cf95932)
```

Stable across three runs, so it is a deterministic arithmetic difference and not a race — and it is a
**stop-and-report correctness finding**, not a tolerance: rule 19 says a digest that moves is a finding,
and the stronger claim I made in §3 ("both shapes are per-row order-preserving") **is wrong**.

**Why, exactly:** the online softmax rescales the accumulator once per *tile*
(`row_max`/`correction`/`running_sum`). A 32-key tile performs **twice as many rescale steps** per query
row as a 64-key tile, each with an `expf` and a multiply. The result is mathematically equivalent and
numerically different — the rounding of every rescale lands in the accumulator. So *any* change to
`mma_keys_per_tile` is an arithmetic change, and **every tile arm owes KLD <= 0.05568**, not a digest.
The same is true of any change that alters how many softmax tiles a row crosses (a wider M tile is fine
only because it does not change the *key* tiling — that is why M=32 remains the digest-safe lever).

**What was measured before the revert** (worth keeping, because it prices the next attempt): the build
and all three forwards ran, at 24.0 / 14.2 / 9.3 s for 4,096 tokens against 24.9 / 14.7 / 9.1 s on the
64-key tile — i.e. **no visible win at this size**, on a shape whose attention is a small share of the
wall. The `qsa_attn` family sum and achieved GB/s were not taken: with a moved digest the arm is not a
performance result until KLD licenses it, and taking the wall first would have been the wrong order.

**So the attention line's next step is a KLD-gated arm, not a digest-gated one**, and the first candidate
should be the one that is still digest-safe: **M=32 at the unchanged 64-key tile** (0.5x traffic, no
change in the softmax's tile sequence). If that wins, the 32-key tile can be priced *on top of it* with
KLD, and its 13.5-minute gate applies once.

## 5. M = 32: the exact edit list, and the two facts that make it a different job from the V tile

**Why M is expected digest-safe and the V tile was not:** the online softmax rescales once per **key**
tile. Doubling M leaves `mma_keys_per_tile` at 64, so each query row crosses the *same* tiles in the
*same* order with the *same* rescale sequence — the new rows are rows that did not exist in this CTA
before, not rows whose arithmetic changed. That is the whole claim, and it is falsifiable in one digest.

**What it costs, from the constants:** smem 40,768 → 47,232 B (`tile_scores` 16×64→32×64 float = 8,192;
`tile_p` 32×72 half = 4,608; `v_tile` unchanged; `tile_mask` 32×2 uint; three row arrays 32), accumulators
40 → 80 floats/thread, **2 CTAs/SM** and 8 warps unchanged, K+V traffic **0.5x**.

**It is not a constants change — it is six coupled edits, and this is the list:**

1. `mma_rows` 16 → 32, and `row_base = blockIdx.y * 32`; peaks still clamp at `rows - 1`.
2. `accumulator[mma_dim_tiles][4]` → `[2][mma_dim_tiles][4]`: 80 floats/thread. This is the register
   bind, and `ptxas -v` must be read before the arm is believed.
3. The QK^T A-fragment loop needs **both** halves of the 32 rows: `query_row0/1` (rows 0-15) and
   `query_row0/1 + 16` (rows 16-31), i.e. two `mma_bf16` calls per n-tile instead of one.
4. The softmax distribution changes: 8 threads per row × 8 keys is 16 rows for 128 threads, so 32 rows
   needs either `mma_softmax_threads` 8 → 4 (4 keys each, and the shuffle reduction over 4 lanes) or two
   full passes over the row block. The first keeps the barrier count; the second keeps the code shape.
5. `tile_mask` and the three row arrays double, and `correction0/1` becomes four values (rows +0/+8 and
   +16/+24) applied to `accumulator[0]`/`accumulator[1]`.
6. The PV `ldmatrix` A-fragment read of `tile_p[p_row]` needs the same second half, and the epilogue's
   `store_bf16_pair` runs for four rows per lane instead of two.

**The union question, answered from the config without an arm.** The per-row selection is **constant**:
`indexer_budget = 2048`, `compress_ratio = 4`, so at our context every row's `selectionCount` is 2,048
and the `indexer` family measures flat at 287-301 ms per layer, which is the confirmation. What varies
across layers is therefore **not how much each row selects but how much the 16-row batch's selections
overlap** — the *union* width (`gathered.count`), which the attention kernel is shaped by. So the
463-916 ms swing is **linear in the union and data-dependent**, not a second kernel defect: the same
kernel over a batch whose selections are 16 nearly-disjoint 2,048-slot sets does ~2x the MMA work of one
whose rows overlap. That also means the tile work is the whole story for the *rate*, while the *amount*
is set by the selection's overlap and is a property of the model's attention, not of the kernel.

**Verdict on this turn: not implemented.** Six coupled edits with a 32-row softmax redistribution and a
2x accumulator set is not a change to land without building, digesting and reading `ptxas` — and the
digest is the gate that just caught the V tile in two minutes. It is written down in the form above so
the next lane can do it in one pass rather than rediscovering the coupling.

## 6. Sort the query rows by selection key: the plan, its real cost, and the one correction to §5

**Correction first:** the batch is **32 rows**, not 16 - `attention.zig`'s `prefill_mma_rows = 32` and the
kernel's `mma_rows = 16` is the m-tile *inside* a 32-row batched launch (a batch spans two m-tiles). So the
union is built over **32** rows' selection lists (`exec.zig`'s `union_selected`, sized by
`prefill_mma_rows`), and the spread between sixteen disjoint 2,048-slot sets and an overlapping batch is
the same argument at 32. That makes the sort *more* valuable, not less: there are 32 chances to find overlap
instead of 16.

**Where the sort has to live, and why the naive version is unaffordable.** The kernel reads
`queries[(row * heads + head) * head_dim]` and writes `out[...]` from `row_base`, where `row_base` comes
from the grid - so changing *which rows share a batch* means either (a) a per-batch Q staging buffer, or
(b) a permutation applied to the layer's whole row space. (a) is 32 rows x 24 heads x 256 dims x 2 B =
**393 KB per batch**, times 512 batches = **201 MB per layer**, which is the full Q tensor and therefore no
saving at all. (b) is the same 201 MB but paid **once per layer** instead of once per batch - a gather of Q
into permuted order plus a scatter of the output back, ~400 MB of device traffic per layer, about
**1 ms per layer / 48 ms per forward** at the measured rate. Against a `qsa_attn` that is 7,551 ms and
whose cost is linear in union width, one forward's 48 ms buys back any union reduction above **0.6 %**.

**The plan (b), in order:**
1. Per layer, after the selection lists exist, compute a compact key per row: the **minimum selected
   slot** (one `min` over 2,048 `i32`) - cheap, monotone with locality, and stable for a radix sort. If the
   selection is contiguous-ish, min-slot alone groups rows well; if it is diffuse, the bitmap's first word
   is the better key and costs one read.
2. Sort 16,384 keys host-side (a counting/radix pass on a small range) -> `perm[rows]`, ~1 ms.
3. Gather Q into `q_sorted[i] = q[perm[i]]` and set the batch boundaries over sorted order, so each batch's
   32 rows are neighbours in key space.
4. Scatter `out[perm[i]] = out_sorted[i]` - or, cheaper, write through `perm` in the epilogue.
5. Report **mean and p90 union width per 32-row batch before and after** (`gathered.count` on the current
   union build), which is the mechanism and moves even when the wall does not.

**Digest safety:** a row's accumulation depends only on its own selected set and its key-tile order, both
unchanged; only the CTA that runs it changes. So `3817c4a7752d9132` and `fcb9ded94cf95932` must hold, and a
move is a refutation worth more than the win.

**Not implemented this turn:** it needs a sort, a Q gather, an output scatter and two digest runs, and the
selection key's quality is the whole bet - if the model's attention is diffuse the union barely moves. The
probe that decides it (mean/p90 union width on today's batches) is one field in the existing union build and
should be measured *before* the sort is built, because it costs one line and the sort costs a hundred.

## 7. Measured: the union is 92-96 % overlapped already, so the sort is dead

`INFERNO_UNION_PROBE=1` prints one line per indexed layer at the union build (mean, p50, p90, and the
`rows * slots` disjoint bound). Shape: 8,192-token chunk at `past` 245,760, layer split, four ranks.

```
union-probe layer=0 batches=192 mean=3043 p50=2048 p90=3072 disjoint=65632 headroom=95.4 percent
union-probe layer=1 batches=128 mean=5389 p50=5120 p90=5120 disjoint=65632 headroom=91.8 percent
union-probe layer=2 batches=128 mean=5326 p50=5120 p90=5120 disjoint=65632 headroom=91.9 percent
```

**p50 union is 2,048-5,120 against a 65,632 disjoint bound** - the batch's 32 rows share their
selections so heavily that the union is *one and a half to two and a half rows' worth* of slots, not
thirty-two. The headroom a perfect sort could win is therefore **4-8 % of the union width**, not the
24 % the decision rule asked for. **The permutation is dead: there is nothing to compress.** The
model's attention pattern is as overlapped as the mechanism can make it, which also means the 463-916 ms
per-layer spread is *not* union width - it is the per-layer variation in which slots are selected (the
gather's stride and the count are already flat), and that is a different question from this one.

## 8. The V slice: byte-identical, 5x the occupancy, wall still open

Changed (kept): V is staged **one contraction step at a time** (`v_tile[mma_k][mma_v_row_elements]`,
16 keys), not a whole 64-key tile.

| quantity | before | after |
|---|---:|---:|
| shared memory per CTA | 40,768 B | **15,424 B** |
| registers (`ptxas -v`) | - | **96** |
| spills | - | **0 bytes** |
| CTAs/SM from smem | 2 | 6 |
| CTAs/SM from registers (12,288 regs/CTA) | - | **5** (20 warps of 48) |
| warps/SM | 8 | **20** |
| key tile | 64 | **64** (unchanged - this is why it is digest-clean) |
| G4 digest, 4,096 | fcb9ded94cf95932 | **fcb9ded94cf95932 x3** |
| G4 digest, 16,384 | 3817c4a7752d9132 | **3817c4a7752d9132 x3** |

Both digests hold, so the change is a buffering change and nothing else - the strongest gate passes.
Cost: three extra barriers per key tile and V read once per step instead of once per tile, from a link
that is 83 % idle.

**The wall is not measured.** The 262k family arm (`--scenario forward --past-tokens 245760`,
`--samples 6`, `INFERNO_LAYER_FAMILY=1`) **timed out at the 2,400 s wrapper** without reaching its
summary or its family table; the per-rank forwards it did print (13,918 ms rank 0, **28,810 ms rank 3**)
come from an arm whose residency configuration is not the baseline's - it shows `cold fetches 18,415 /
50.9 GB / 6.6 GB/s / exposed 3.1 s` on rank 2, which is the arena pattern, not the mass policy's 12,752
fills. **So those numbers are not comparable to 19,078.8 and are not quoted as a regression.** What can
be said from a shape that did finish: the 4,096 determinism forwards were **19.795 / 16.061 / 9.223 s**
against ~9.1 s before, i.e. inside noise where the union path is not engaged.
