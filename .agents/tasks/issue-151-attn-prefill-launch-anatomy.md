# attn_prefill_mma: what the 3,072 launches are, and why the batch is not a knob

Base `fee9ab4`. No code change: the batch change was made, measured, broke the engine, and reverted.

## The 64 launches a layer are not heads, KV blocks or GQA groups

`attention.zig:1032` launches `grid(heads, ceil(rows / prefill_mma_rows))` and the engine's
`attend` loop (`exec.zig:8567`) passes **16 rows per call** - one union gather per call, because at
chunk 4,096 the rows' selections no longer nest and `selectionsNest` fails, so each 16-row batch
needs its own gathered K/V and its own per-row bitmap.

So a launch is `grid(24, 1)` = **24 blocks of 128 threads**, one block per query head, and every
launch already spans all heads. 3,072 = 12 indexed layers x 256 m-tiles. The count is set by the
row batch, nothing else: not the head count (already all in), not the KV head count (2, folded
into the block), not the KV length (tiled inside the block, 32 sequential tiles of 64 keys).

## Each launch is ramp, not work

`/tmp/laneC/attn_price` at the production shape (24 heads, 2 kv heads, head_dim 256, count 2,051):

| rows in one launch | blocks | ms | us per 16-row batch |
|---:|---:|---:|---:|
| 16 | 24 | 0.1966 | 0.1966 |
| 32 | 48 | 0.2416 | 0.1208 (**1.63x**) |
| 64 | 96 | 0.4356 | 0.1089 (1.81x) |
| 128 | 192 | 0.7069 | 0.0884 (2.22x) |
| 256 | 384 | 1.2509 | 0.0782 (**2.51x**) |

24 blocks is 24 of 36 SMs and four of the 48 warps an SM holds: **8.3 % occupancy**, and 0.1966 -
0.0782 = 0.118 ms of every 0.1966 ms launch is ramp the 16-row batch cannot amortise. The family
pays that 3,072 times a chunk.

## The batch is load-bearing, not a constant

`prefill_mma_rows` looks like the knob, so it was tried: 16 -> 32 (two m-tiles per batch, which the
kernel already supports through `grid.y`). It builds and the buffers resize themselves via
`unionSlotsOf`, but **the engine goes non-finite at layer 2** -
`model.loaded.test.the state grid holds at every context` fails with `forward: layer 2 is not finite`
and `kernels.attention.test.attention matches the fp32 oracle across the working-set sweep` fails
too. Layer 2 is the first indexed layer, so it is the prefill path, and the failure is structural
(non-finite, not a 1e-6 drift), so 16 rows is wired into the union/mask/gather geometry somewhere
beyond the two sizing formulas.

## Verdict

Grouping is worth 1.63x at 2x rows and 2.51x at 16x rows - 115 us/token would go to ~71 or ~46 - but
it is **not** a knob and not a launch-geometry change: it needs the union, mask and gathered-K/V
regions restructured so each batch keeps its own union and its own ascending order, which is what
makes the per-row arithmetic unchanged. Batching rows into one *shared* union would move tile
boundaries for every row, and the brief says stop rather than spend the gate on that; I did not
reach the point of being able to certify bit-identity either way.

Not attempted: the 76 % ramp could also be attacked by more warps per block, but the four warps
split `head_dim` and their partial dots are reduced across warps, so changing the warp count changes
the reduction order - the one thing attention's argmax cannot afford.

## Resolved: the batch is a knob once 16 is untangled from three jobs

`prefill_mma_rows = 16` was doing three jobs at once, and the coincidence is what made the earlier
16 -> 32 attempt go non-finite at layer 2 instead of merely wrong:

1. **The device m-tile** — `row_blocks = ceil(rows / prefill_mma_rows)` while the block advances
   `row_base = blockIdx.y * mma_rows` with `mma_rows = 16`. At 32 the grid collapsed to one y-block
   and rows 16..31 were never written: uninitialised `attn_out`, hence non-finite. Now
   `prefill_mma_tile_rows`, and `row_blocks` divides by it.
2. **The union reservation** — `unionSlotsOf = prefill_mma_rows * slots` and the gathered K/V are
   `[union_slots, kv_dim]` bf16 each. At 32 that is 65,632 entries = **+134 MB** of scratch, and the
   plan's fixed `forward_scratch_fixed` has no room: `StateArenaFull` at a 1,024-token context, which
   is the *second* source of the non-finite layer (it stays non-finite with the union path off).
   Now `prefill_union_rows = 16`: the reservation keeps its documented worst case and a wider batch
   is admitted against it at runtime, falling back to one row per launch on `UnionOverflow`.
3. **The batch width** — the engine loop stride and mask row count. Now `prefill_mma_rows = 32`.

## Measured

- Suite green: `zig build test` exit 0, including the `kernels.attention.` oracle and
  `model.loaded.test.the state grid holds at every context` (17 contexts x 3 replica configs,
  every reservation equal to the carve byte for byte).
- **Bit-identity, measured not asserted**: the whole suite's output at batch 16 vs batch 32 is
  **517 numeric result lines, identical line for line** — every logprob, id, norm, selection and
  golden value. Re-tiling without reordering is exact: the union stays ascending by position, the
  online softmax accumulates in that order, and a masked key adds exactly 0.0 and rescales by
  exactly 1.0.
- **Wall** `attn-batch`: **9,584.805 ms = 2.340 ms/token = 427 t/s** (p10 9,575.5 / p90 9,605.2)
  against the 9,812.299 / 2.396 / 417 baseline: **-2.32 %**, ~14x the +-0.16 % band. A second
  audited run reproduced 9,581.210 / 2.339 / 428.
- Launches per chunk halve, 3,072 -> 1,536, and every batch's host round trip (list download, union
  upload, fence) halves with them, which is why the wall gain (-56 us/token) exceeds the kernel-side
  1.63x (-44 us/token). The family at 115 us/token is therefore at most ~59 us/token now.
