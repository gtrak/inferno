# W21-HYPERDOWN-SPLIT — pre-run prediction (2026-12-23)

Lane W21-HYPERDOWN-SPLIT, slot-20, branch `lane/w21-hyperdown-split` off trunk
`ae91fb4`. This file is the rule-14 prediction, written before the first new
build or GPU measurement. The profile input is W21-RAWPROF §4–5:
`ew_hyper_down_bf16` 20.77 us, 6.71 MB, 66.29 % DRAM, 18.67 % achieved
occupancy, grid 324x1 x 32 threads; 97 launches are about 1.85 ms of the
device walk. The nominal byte floor at 474 GB/s is 14.16 us, so the roof gap is
6.61 us/launch (about 0.64 ms over 97 launches), not a promise of recoverable
wall time.

## Exact accumulation shape and the split constraint

At the production shape, one output row has `hyper = 10240` k terms. The shipped
`ew_chain_dot_bf16` stages 1024-element tiles. Logical lane `l` adds
`a[l + 32*j] * b[l + 32*j]` for `j = 0..31` in ascending `j`, then proceeds to
the next tile in ascending tile order. After all ten tiles, `ew_warp_sum` applies
the shuffle-down tree at offsets 16, 8, 4, 2, 1; lane 0 divides by `streams`
and applies the same SiLU/sigmoid epilogue. A conventional split-k that gives
different warps different k ranges and adds their partial sums is **not**
bit-identical: it changes the rounding at each tile boundary and in the final
tree. That arm is rejected before implementation.

The candidate is a two-warp lane-ownership split instead. Each output row still
has one block, but the block has two warps. Warp 0 owns logical lanes 0..15 and
warp 1 owns logical lanes 16..31. Each owned logical lane executes the complete
original k chain, in the original order, with its own staging tile and the same
four 16-byte loads per tile. The two per-lane sums are written to shared memory;
one warp then reproduces the five shuffle-down addition stages in the same
order through shared slots. No k term is moved between accumulators and no
partial sums are reassociated. The output row mapping and epilogue are unchanged.

## Prediction and success criterion

The predicted launch shape is 324 blocks x 64 threads (two warps), with two
4 KiB staging tiles and a small reduction scratch area per block. If the
hardware keeps the nine blocks/SM implied by the grid, achieved occupancy should
roughly double from 18.67 % to about 37 %; the theoretical occupancy is also
expected to be shared-memory/register limited rather than grid limited. The
additional warps should increase outstanding weight loads enough to approach
the byte roof. Because each warp has only half of its logical lanes active, the
prediction is explicitly conditional on the extra memory-level parallelism
outweighing the doubled half-active instruction issue.

**Success criterion before measuring:** a cold-L2 standalone launch at the
production shape must be bit-identical for every low-rank and injection output
word and must be <= 15–16 us/launch (target), with occupancy above the control
and no local/shared spills. The desired family effect is -0.4..-0.6 ms over 97
launches. If the exact lane split is slower, it will not be landed; the result
will be reported as a refuted design rather than hidden by a tolerance or a
changed accumulation order.

## Gate plan

1. Compile the candidate with the engine's `sm_120a` flags and inspect ptxas
   registers, stack/spills, and SASS for the new entry; keep the old entry as the
   rollback.
2. Run the hyper oracle/bit-identity shard, including a direct old-vs-new output
   comparison at the production shape. Required digest is
   `dc85c99fe0092e4d` twice and the 64-step id chain unchanged.
3. Under `tools/gpu-lock.sh`, with a timeout, record ncu duration, DRAM bytes/%,
   achieved occupancy, instruction counts and spills; record load average and
   buff/cache with every wall. No build during a GPU window.
4. Only if bit-identical and faster: land the small launcher toggle/rollback,
   then run paired perfbench decode burst (6 samples + warm-up), fixture conv +
   struct off/raw cells (6-run / 2-run), digest x2, 64-step ids, `zig build
   test-cpu`, `cargo build --release`, and `cargo fmt --check`.
5. Commit code and the measurement note separately, push
   `origin lane/w21-hyperdown-split`, and report numbers or "not reached".
