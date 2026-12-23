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

## Execution record — no kernel landed (2026-12-23)

The prediction was committed as `4e69a6a` before the first new build or GPU
measurement. The standalone harnesses and logs are under
`/tmp/w21-hyperdown-split/`; they include the current slot-20
`core/src/kernels/elementwise.cu` directly. No engine kernel or launcher source
was changed.

Two exact-arithmetic designs were screened. Both preserve each logical lane's
complete k chain. A random-input per-lane debug comparison passed for both
(`debug: 0 differ`), and the final output checks passed (`check: lowrank 0
differ, injection 0 differ`; the group3 check also used random inputs).

### A. Two-warp cooperative lane split (`ew_hyper_down_bf16_coop2`)

The 64 threads cooperatively stage one complete 1024-element tile (two 16-byte
vectors a thread), then warps 0 and 1 compute logical lanes 0..15 and 16..31,
respectively. A shared-memory offset 16,8,4,2,1 tree reproduces `ew_warp_sum`.
This is the bit-identical lane-ownership split; it does not split k between
accumulators. ptxas: 38 registers, 0 local/shared spills, one barrier.

Final paired session under the whole-box lock (start load 0.57/0.60/0.79,
buff/cache 53,052 MiB; end load 1.00/0.72/0.82, buff/cache 52,875 MiB):

| measurement | original | coop2 |
|---|---:|---:|
| warm standalone median, 6 samples + 12 warm-up launches | 16.689 us | 18.499 us (+1.810) |
| ncu cold-L2 duration | 20.29 us | 35.10 us |
| DRAM bytes / % | 6.71 MB / 67.77 % | 6.69 MB / 39.03 % |
| achieved occupancy | 18.68 % | 37.28 % |
| executed instructions | 809,132 | 1,266,244 |
| local/shared spills | 0 / 0 | 0 / 0 |

The occupancy prediction was borne out, but the roof prediction was refuted:
the half-active compute and per-tile block barriers more than offset the extra
warps. It is not faster and was not landed.

### B. Exact three-output-row warp tile (`ew_hyper_down_bf16_group3`)

As a separate exact mechanism check, the existing grouped body was instantiated
with one activation row and three weight rows a warp (108 one-warp blocks, 12
KiB shared). ptxas: 183 registers, 0 spills. This does not raise occupancy; it
tests whether more independent weight chains per warp can reach the byte roof.

Same final session: warm standalone original 16.708 us, group3 16.922 us
(+0.214 us). Cold ncu group3 was 18.78 us, 6.71 MB, 73.30 % DRAM, 6.24 %
achieved occupancy, 617,656 instructions, 0 spills, against the same-session
original 20.29 us / 67.77 % / 18.68 %. The cold kernel improved 1.51 us but
missed the <=15–16 us target and regressed in the warm standalone comparison;
it was not landed either.

## Stop / gates not run

The required <=15–16 us target was **not reached** by either exact design. Since
neither candidate is faster, there is no landing, rollback toggle, digest x2,
64-step id run, paired perfbench burst, fixture wall run, `zig build test-cpu`,
`cargo build --release`, or `cargo fmt --check` to report. The old engine entry
remains unchanged. The next decision is whether to pursue a different mechanism
or explicitly relax the bit-identity gate for a split-k/KLD arm; this lane does
not make that arithmetic decision.
