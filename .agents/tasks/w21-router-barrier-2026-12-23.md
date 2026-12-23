# W21-ROUTER-BARRIER — pre-run prediction (2026-12-23)

Lane W21-ROUTER-BARRIER, slot-16, branch `lane/w21-router-barrier` off trunk
`7b83ea9`. This is the rule-14 prediction, written before the first new build
or GPU measurement. The input is W21-RAWPROF §4–5: `moe_router_row_topk`
15.78 us, 2.66 MB, 34.49 % DRAM, 14.47 % achieved occupancy, grid 64x1 x 128,
dominant stall CTA barrier 48.6 %; 48 launches are about 0.72 ms/token. The
nominal 2.66 MB / 474 GB/s roof gap is about 10.17 us/launch, but it is not a
promise of recoverable wall time.

## What the barriers actually do in this tree

The current fused kernel is the staged one-row GEMM followed by
`router_topk_warp_body`. The selection is already one warp with shuffle
reductions; it has no CTA barrier and is not a 128-thread shared top-k
reduction. The barriers are in the fused GEMM's `dense_row_staged_body`: two
`__syncthreads()` per 512-k chunk (five chunks at k=2560, hence ten), plus two
around the cross-block arrival counter. The first barrier in each chunk publishes
the cp.async weight/activation tile; the second prevents the next stage from
overwriting a tile while another warp is still reading it.

## Exact bit-identity argument

The small arrival arm leaves the GEMM and selection untouched. After the body's
final barrier, only warp 0 writes logits. Warp 0 can therefore use
`__syncwarp()` for the counter's publication and a shuffle of lane 0's atomic
result instead of the second CTA barrier; the existing fence/atomic ordering and
last-block counter reset remain in force.

The larger arm is router-specific. Each block still has eight output columns,
but warp `w` owns columns `2*w` and `2*w+1`. Each warp issues cp.async copies for
only its own two columns and uses `__syncwarp()` between stages, so no warp reads
a weight tile written by another warp. The activation is read directly from the
same `a[k]` words by the owning accumulator instead of being staged through a
cross-warp shared buffer. Every column still has one f32 accumulator and executes
the unchanged `dense_row_accumulate` chain in ascending k, with the same eight-term
vector grouping and scalar tail. No partial sums are added or reassociated. A
single final CTA barrier publishes the four warps' logit stores before the
existing one-atomic/warp0 arrival; the two arrival barriers become warp0
synchronization/shuffle. The one-warp top-k, probability sum, normalization,
rank key, tie rule, ids and weights are untouched. Thus logits and top-k should
be bit-identical, including exact ties; no KLD arm is predicted or authorized.

## Prediction and success criterion

Removing the ten per-chunk CTA waits should expose copy/accumulate work that the
old barriers serialized. The arrival arm should remove two more waits. I predict
the combined router launch can reach **<= ~10–11 us/launch** (about -0.2..-0.45
ms/token over 48 launches), with lower CTA-barrier stall and no arithmetic change.
This is conditional: partitioning eight columns into two accumulators per warp
reduces each warp's independent-chain count, and direct activation reads may
cost more than the saved barriers. The success criterion is bit-identical
logits/ids/weights plus a measured cold and warm standalone improvement, targeting
<=10–11 us/launch; if either exact design is slower, it will be reported as
refuted rather than landed or hidden by a tolerance.

## Gate plan

1. Compile the candidate with the engine's `sm_120a` flags and inspect registers,
   spills and the new entry; keep the old body as rollback.
2. Run the router oracle/bit-identity shard, including the existing random,
   all-equal and twelve-equal tie cases and the non-whole-block width. Required
   digest is `dc85c99fe0092e4d` twice and the 64-step id chain unchanged.
3. Under `tools/gpu-lock.sh`, with a timeout, record standalone cold ncu duration,
   DRAM bytes/%, achieved occupancy, instructions/spills and top stall, plus
   warm standalone timings. Record load average and `buff/cache` with every wall;
   never build during a measurement.
4. Only if bit-identical and faster: run the paired perfbench decode burst (6
   samples + warm-up), fixture conv/struct off/raw cells (6-run / 2-run), digest
   x2, 64-step ids, `zig build test-cpu`, `cargo build --release`, and
   `cargo fmt --check`.
5. Commit code and the measurement note separately, push
   `origin lane/w21-router-barrier`, and report numbers or "not reached".
