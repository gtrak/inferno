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

## Execution record — both exact arms refuted; no kernel landed

The prediction was committed as `afab4df` before the first new build or GPU
measurement. Standalone sources, binaries and logs are under
`/tmp/w21-router-barrier/`; they include the current slot-16 `moe.cu` directly.
The small arrival arm and the larger warp-partition arm were each built outside
a measurement window and run under the whole-box `tools/gpu-lock.sh`. The
router bit-identity shard passed for both arms, including random, all-equal,
twelve-equal, non-whole-block and k=640 cases; the full `zig build test-moe`
shard also exited 0 with `INFERNO_GUARD_BANDS=0` for iteration. No arithmetic
or KLD arm was taken.

### A. Arrival-only arm (reverted)

The two arrival CTA barriers became warp0 `__syncwarp` plus a shuffle of the
atomic result. ptxas reported 65 registers, 0 local/shared spills and 22,816 B
of shared memory. Same-session cold-L2 ncu:

| measurement | baseline | arrival-only |
|---|---:|---:|
| duration | 15.49 us | 15.65 us |
| DRAM bytes / % | 2.66 MB / 35.20 % | 2.66 MB / 34.90 % |
| achieved occupancy | 14.47 % | 14.01 % |
| executed instructions | 696,896 | 693,188 |
| CTA-barrier stall guidance | 50.3 % | 50.7 % |

Warm standalone, 6 samples + 12 warm-up launches, paired again at 12:04 UTC:
baseline median **14.400 us**, arrival-only **13.984 us** (-0.416 us). An
earlier pair was 14.560 -> 14.400 us, so the small warm effect is not stable
enough to quote as a landing. The cold result was slower and neither arm reached
the <=10–11 us target. This arm was reverted.

Paired warm session: start load **0.76, 0.81, 0.77**, `buff/cache` **52,982
MiB**; end load **0.78, 0.82, 0.77**, `buff/cache` **52,982 MiB**.

### B. Four-warp column partition (reverted)

Each warp owned two columns, used `__syncwarp` for its own cp.async stages, and
read the activation directly from `a`; one final CTA barrier published the logit
stores before warp0 arrival. The per-column accumulation chain and top-k were
unchanged, and the bit-identity shard passed. ptxas reported 92 registers, 0
local/shared spills and 18,688 B of shared memory, but the result was much
slower:

| measurement | baseline | four-warp partition |
|---|---:|---:|
| cold ncu duration | 15.49 us | **42.37 us** |
| DRAM bytes / % | 2.66 MB / 35.20 % | 2.66 MB / 12.87 % |
| achieved occupancy | 14.47 % | 14.71 % |
| executed instructions | 696,896 | **2,577,412** |
| average active threads/warp | 14.68 | 3.16 |
| dominant stall guidance | CTA barrier 50.3 % | L1TEX 35.5 % |
| warm median, 6 + 12 | 14.656 us | **25.920 us** |

The larger session started at load **1.02, 0.84, 0.77**, `buff/cache` **53,169
MiB**, and ended at load **1.06, 0.87, 0.79**, `buff/cache` **52,980 MiB**.
The extra half-active instruction issue and direct activation reads refuted
the prediction; the target was not reached.

**Stop:** both kernel edits were reverted. The final tree has no router code
change. Since neither arm was faster, no engine landing, digest x2, 64-step id
run, paired perfbench burst, fixture wall run, `zig build test-cpu`, release
Cargo build, or Cargo fmt gate was run. The next decision is whether to pursue
a different router mechanism; this lane does not take a KLD arm without a new
approved direction.
