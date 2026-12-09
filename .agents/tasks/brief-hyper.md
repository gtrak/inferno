# BRIEF—HYPER KERNEL: 243 µs/token at 5.8 TF of 18.1

Step 3 of `NIGHT-PLAN.md`. One question, answered with counters: **what bounds this kernel, and is the
bound the hi/lo bf16 split?**

## What is measured, and what it means

| | value |
|---|---:|
| hyper kernel | **243 µs/token = 24.3 % of the 1,000 µs/token budget** |
| achieved | **5.8 TF** |
| dense bf16 peak on this box | 18.1 TF (an earlier under-measurement; the expert tile has since proven **32.9 TF** achievable on the same silicon) |

At 243 µs and 5.8 TF the kernel is moving **~1.41 GFLOP/token**. Two candidate explanations, and they
imply opposite decisions:

1. **The arithmetic is 2× what it looks like** — a hi/lo bf16 split emulates higher precision with two
   MMA passes. Then 5.8 TF of *useful* work is 11.6 TF of *issued* work, the kernel is at 64 % of the
   18.1 dense peak, and **there is nothing here to win — redirect to GDN.**
2. **The arithmetic is 1× and the kernel is issue- or latency-bound** — then 5.8 of 18.1 is 32 %, the
   same shape of gap the expert tile had (16.05 of 32.9) before occupancy was found to be the bound,
   and **there is 2–3× here.**

**Do not guess between them. Count.**

## Order of work

1. **Count the issued MACs**, not the mathematical ones: from the kernel source, the launch geometry
   (`m`, `n`, `k` per MMA, tiles per block, blocks) compute issued MMA instructions per token ×
   (16×8×16) and compare to the 1.41 GFLOP/token figure. A ratio of 2.0 settles hypothesis 1 in ten
   minutes with no profiler. Report the ratio explicitly.
2. **Decompose the 243 µs.** Use the pattern that worked on the expert tile: a standalone microbench
   (`tools/bench/…`, real weights and shapes, allocated once, looped over :128 token iterations, median
   of ≥6) sweeping one variable at a time — blocks/SM, threads, tile_k, shared-memory bytes, and one
   variant with the global f32 accumulator traffic removed. Rank the terms by µs, not by theory.
3. **Test the top two candidates** with a fix each, keeping output **bit-identical** where the change is
   structural (tiling, occupancy, scheduling, shared-memory layout) and owing a **100-chunk KLD at
   `--kld-t 512`** (810 s, effective bar 0.05546) if the change touches activation rounding. The expert
   lane's history is the template: `cvt.rn.bf16x2.e2m1x2`+`mul.bf16x2` replacing a table, two
   barrier-fenced stages collapsed to one, 45,056 B of shared memory to get two blocks/SM → **16.05 →
   28.98 TF in one lane.** Suspects worth naming up front: shared-memory bank conflicts on the lane
   transpose, an MMA dependency chain with no software pipelining, low blocks/SM from shared-memory or
   register pressure, and f32 accumulator traffic to global in the epilogue.
4. **Report a bound, not a vibe**: "term X is 140 of the 243 µs, and it is there because Y" is the only
   acceptable form. If after step 2 the split in step 1 turns out to be 2×, say so plainly and stop —
   a disproved hypothesis is a better deliverable than a kernel nobody asked to change.

## Gates

- Structural change: output **byte-identical** (the harness from `9ebe28f`, `host/tests/real_determinism.rs`,
  proves the forward reproduces), plus `tools/lane-gate.sh`, plus `tools/gate.sh` → `tier FULL` on the
  final commit.
- Arithmetic change: the KLD arm above, plus the same gate.
- Iterate on `tools/dev-wall.sh <name> CHUNK=16384` (~175 s, UNQUOTABLE); the number that goes in the
  commit message needs `/tmp/wallrun.sh` (6 samples, warmup 12) and `buff/cache` quoted.

## Why this is on the critical path

The wall is 91 % kernels on one card and hyper is the largest single term after the expert tile. A 2×
here is ~120 µs/token, i.e. **654 → ~800 t/s** on the current single-card default, and it compounds with
the four-card split because every rank runs the same kernel. But if the split proves inherent, that time
belongs to GDN instead — which is why the brief stops and reports rather than committing to a rewrite.
