# The QSA `q_proj` at the shape the engine launches it: 48 narrow launches are the term

2026-12-16 late, slot-16, base `28b732c`. Commit **`a8f2abc`**:
`gemv_q8_rows_mma32_headgroup_batched_f32x`, four heads of one parity a launch.
Bench **3.292 -> 2.771 ms = 1.188x** on the launch sequence, byte-identical by
construction and by test (0 of 137,216 and 0 of 32,768 words differ from the
per-head launches).

Bench: `tools/bench/gemv_qsa_projections.cu` (`k` 2,560, `n` 12,288, tokens as
argv, 20 iterations, 3 warm-ups, whole box under `tools/gpu-lock.sh`).

## The term

`projectQHeads` splits the checkpoint's interleaved `[(query, gate) per head]`
`q_proj` into 24 heads x 2 halves and issues one
`gemv_q8_rows_mma32_batched_f32x` launch each: **`n` 256, `k` 2,560**. The tile is
64 x 64 rows, so one launch is a `4 x 32 = 128`-block grid at the engine's
2,048-token walk, over 36 SMs at a 7-block/SM limit: **3.6 blocks a SM**, a
little over half the SM's block slots. The family is 51 launches (48 of them
this) at ~150-171 ms of rank 0's 16,384-token forward.

## The granularity curve (same kernel, same bytes, same arithmetic)

The weight is packed queries-then-gates so a launch's output rows stay
contiguous; only the grid moves.

| tokens | grid a launch (ship) | ship | pair (2 heads) | quad (4) | oct (8) | wide (all 24) |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 4 x 16 = 64 | 2.414 ms (26.7 TF) | 1.685 (**1.43x**) | 1.630 (1.48x) | 1.438 (1.68x) | 3.399 (0.71x) |
| 2,048 | 4 x 32 = 128 | 3.292 ms (39.1 TF) | 3.164 (1.04x) | **2.771 (1.188x)** | 2.769 (1.19x) | 7.024 (0.47x) |

Three readings, and the third is why the group is four:

1. **The narrow grid is the term at 1,024.** 64 blocks over 36 SMs is 1.8 blocks
   a SM, and doubling `n` per launch buys 1.43-1.68x. (The shipped wall walks
   2,048, so the 1.188x row is the one that applies.)
2. **The cut saturates at four heads.** Eight heads a launch (32 x 32 = 1,024
   blocks, 28 a SM) is 2.769 ms against quad's 2.771: no further gain, and quad
   is the smaller weight view (4 x 2 x 0.655 MB).
3. **The whole matrix in one launch is 2.1x SLOWER** (7.024 against 3.292). The
   31.4 MB weight then exceeds the 32 MiB L2 and each of the 32 token-tiles
   re-reads it from DRAM. **L2 residency, not block count, sets the ceiling** -
   the same reading the MoE pair's and GDN projections' traffic arms recorded.

`ship` and `wide` agree word for word on all 25,165,824 output words
(`--dump`), so the comparison is one kernel against itself at two grid shapes.

## What shipped

`gemv_q8_rows_mma32_headgroup_batched_f32x` adds one runtime integer to the
batched tile: `head_rows`, and the weight row a tile starts at becomes
`(n0 / head_rows) * head_rows + n0 + tile_row`. The arithmetic, the fold order,
the fragments and the epilogue are `q8_mma_batch_tile`'s line for line - the
batched entry passes a literal 0 for the same parameter, so its SASS cannot
move.

`projectQHeads` groups `q8_head_group = 4` heads when `heads % 4 == 0`,
`head_dim % q8_mma_rows == 0` and the staged tile serves the wider `n`; the
per-head loop stays as the fallback. The weight view spans to the group's
**last** head (`head_dim * (2 * group - 1)` rows): `out_rows` output rows read
`out_rows + head_rows * (out_rows / head_rows - 1)` weight rows.

Test `the head-grouped int8 tile matches the per-head launches word for word`
covers `head_dim` 256 / group 4 at a partial token tile and 128 / 2 at a whole
one.

## Open

- The digest (`INFERNO_DET_RUNS=2 cargo test --release --test real_determinism`)
  and `tools/lane-gate.sh` were **owed when the lane's clock ran out**: the
  release build completed and the new unit test passes inside `zig build test`
  (0 words differ), but slot-15 was holding the GPU lock with its own
  `lane-gate.sh`. Take both on a quiet box before merging.
- `zig build test` on this tree has **two pre-existing reds**, neither this
  change: `kernels.moe.test.the grouped MMA reads the packed slab in place,
  bit-identically` (the same one in slot-17's gate log) and
  `model.loaded.test.the state grid holds at every context` (failed in the
  2026-12-12 base full runs too).
- The same narrow-grid question applies to the **shared expert**
  (`gemv_q8_rows_mma32_batched_f32x`, 62.5 ms rank 0, 408 launches) and to GDN's
  `in_proj_z` / `out_proj`: they are whole-matrix launches already, so nothing
  to group, but the L2 ceiling above is the number to check them against.
