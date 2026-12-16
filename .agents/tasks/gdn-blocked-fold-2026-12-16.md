# Blocked-fold dense int8 GDN projections: the block width is not a knob on the register wall

2026-12-16, slot-17 at `c081403`, branch `lane/w4a8-4x`. The swing was a scale
design between the shipped per-32-block Q8_1 grid and the per-row grid that
measured **KLD +0.00895** (`.agents/tasks/gdn-foldfree-2026-12-16.md`): one
scale per **B** contracted elements on both operands (B = 64/128/256), so the
fold runs `k / B` times instead of `k / 32`. **Built, priced, and it loses on
speed — no KLD arm was spent (rule 14: the bench had already decided).**

## 1. The bench: 0.79-0.92x, and B = 32 itself is the control that names the cause

`tools/bench/gemv_gdn_projections.cu --tokens 2048` (the engine's walk), card 0,
20 iterations, under the box lock. The shipped control reproduces the recorded
4.738 ms layer-slice to -0.2 %, so the arm is like-for-like.

| arm | tile ms | TFLOP/s | vs ship | regs / stack | shared |
|---|---:|---:|---:|---|---:|
| **ship, per-32 fold (control)** | **4.730** | 49.94 | 1.000 | 72 / 0 | 11,520 |
| blocked B=32 (same grid, batched fetch) | 4.843 | 48.78 | **0.975** | 72 / 40 | 11,520 |
| blocked B=64 | 5.951 | 39.70 | **0.793** | 72 / 40 | 11,520 |
| blocked B=128 | 5.983 | 39.48 | **0.789** | 72 / 80 | 11,520 |
| blocked B=256 | 5.136 | 46.00 | **0.921** | 72 / 88 | 11,520 |
| fold-free (B = k, one fold) | 3.728 | 63.37 | **1.268** | 55 / 0 | 7,936 |

**Correctness before speed:** `blocked --block 32` is the shipped grid read by
the blocked tile, and its 38,797,312 output words are **byte-identical** to
`ship`'s (`cmp`). So the staging, the fragments and the fold's order are the
shipped tile's, and the block width changes nothing but the grouping.

**The first build was worse still** (per-fold scalar scale reads, 2x of the
kernel's global traffic by the shipped tile's own counter): B=64 7.247, B=128
5.403, B=256 4.602 ms. Replacing that with the shipped 8-wide batched scale
fetch (`q8_mma_scale_group_fetch`, parameterised by the row stride's column
count) brought B=32 to 0.975x and is what makes the table above a measurement of
the *fold* rather than of the scale stream.

## 2. Why: the fold's register wall is binary, not a knob

The shipped tile holds **64 accumulator registers**: 32 f32 sums and 32 int32
block sums. Fold-free holds only the int32 set — **55 registers, 9 blocks a SM
instead of 7, no stack** — which is where its 1.268x comes from (`gdn-family-
term-2026-12-16.md` §2 records the same kernel at 1.223x before the 48 B stride
fix, against the same control the fix moved).

An intermediate B needs **both** sets live across the whole fold group: the
int32 sums accumulate for B/32 stages, then fold into the f32 totals. So it
keeps the shipped tile's 72-register wall *and* adds live-range pressure on top
of it. nvcc spills at the 7-block launch bound (40-88 B of stack, growing with
B) and the tile runs 0.79-0.92x — slower than the shipped tile, and still
leaving fold-free's 9-blocks-a-SM gain on the table.

The two ends of the axis, then:

| design | fold count (k 2,560) | regs / blocks a SM | tile | KLD |
|---|---:|---|---:|---:|
| per-32 block, shipped | 80 | 72 / 7 | 4.730 ms | 0 (control) |
| **any intermediate B** | 40 / 20 / 10 | 72 / 7 + spill | **0.79-0.92x** | not reached |
| per-row, fold-free | 1 | 55 / 9 | **3.728 ms (1.268x)** | **+0.00895** (dead) |

**Verdict: no shippable arm here.** The 1.268x exists only at the per-row end,
which costs +0.00895 KLD against a margin of ~0.0007; the fold count is not
tunable independently of the register budget, so there is no middle to trade.

## 3. Candidate 3 (fp8 E4M3 dense) is already answered by the record

`dense_int8.zig`'s header: our shipped E4M3 dense measures **KLD 0.06815**
against the int8 grid's 0.05457 (+0.0136, ~18x the whole margin). Its layout is
per-row (no fold) and it carries a tensor-core tile, so it is the same quality
trade as fold-free, only larger. No arm.

## 4. What is in the tree

Commit `90c5815`, **unreachable from any launcher** — the shipped path is
untouched, no default flipped, no engine wiring:

- `gemv_q8_rows_blocked{1,2,4,8}_batched{, _f32x}` (gemv.cu): the batch tile's
  staging, fragments and batched scale fetch with the fold every `FoldBlocks`
  32-k stages. One kernel a width, because a runtime width put four inlined
  copies in one kernel and nvcc gave each its own `__shared__` (28,672 B →
  3 blocks a SM).
- `gemv_q8_quantize_rows_blocked_{f32,bf16}`: the per-B activation quantiser
  (one warp a block, the per-32 quantiser's arithmetic at the block's width).
- `q8_mma_scale_group_fetch` now takes `scale_columns` and refuses the 16 B read
  when it is not a multiple of four: 256-wide blocks over k 2,560 is 10 columns
  a row and the vector read faulted on an odd row.
- `tools/bench/gemv_gdn_projections.cu` mode `blocked <B> --block B`.

## 5. What remains (one thing, and it is the parent's call)

To ship *any* fold-free-order speedup the quality margin has to exist first:
1.268x is −144 ms on the 681 ms of tile this bench measures at 2,048 tokens
(432 launches), and it costs +0.00895 KLD. Tonight's quality map has no
0.009 to spend (the whole reclaim of expert-bf16 + hyper-two-term is 0.0006).
Until then the GDN projection family stays at 4.73 ms a layer-slice and the
register wall stands.

## Provenance

| arm | command | result |
|---|---|---|
| bench control | `tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0 /tmp/l17/gemv_gdn_projections ship 20 --tokens 2048` | 4.720 / 4.730 ms, 49.94-50.04 TF (recorded 4.738) |
| bench blocked | same binary `blocked B --block B --tokens 2048`, B = 32/64/128/256 | 4.843 / 5.951 / 5.983 / 5.136 ms |
| bench fold-free | same binary `foldfree 20 --tokens 2048` | 3.728 ms, 63.37 TF |
| correctness | `ship --dump` vs `blocked --block 32 --dump`, `cmp` | byte-identical, 38,797,312 words |
| registers / shared | `cuobjdump --dump-resource-usage /tmp/l17/gemv_gdn_projections` | table §1 (§4 lists the 28,672 B one-kernel form) |
