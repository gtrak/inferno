# GDN scan phase table, re-measured by ablation: the state update is 3.2 ms, the
# solve + intra-chunk output is 13.9 ms (46.6 %)

2026-12-16, slot-15 (`c081403` + this note), branch `lane/w4a8-4x`. **No engine change.**
The lane brief priced the scan's first swing on a phase table — state update `9.38 ms`
of a 29.894 ms launch, "fix its operand layout, 2.78 ms at stage D's 27.8 TF → −6.6 ms =
1.28× on the scan". That table is a reconciliation of the *FFMA* kernel's ablations, not a
measurement of `gdn_prefill_mma`, and this note replaces it with four direct ablations of
the shipped tensor kernel. The swing it named cannot exist.

## Control, then four ablations of one block

`tools/bench/gdn_prefill_shape.cu`, production shape (16,384 tokens, 16 k-heads x 128,
48 v-heads x 128, chunk 64, 96 blocks x 512 threads, 100,608 B shared, 1 block/SM),
20 iterations, one build and one run per arm, `tools/gpu-lock.sh`, box idle.

Each ablation is one line in a `/tmp` copy of `core/src/kernels/gdn.cu`; the condition is a
runtime one (`tokens < 0`, `tokens` is a kernel argument) so the compiler keeps the whole
block and the launch geometry is unchanged — what is removed is the work, not the shape.

| arm | patch | `gdn_prefill_mma` | Δ vs control | share |
|---|---|---:|---:|---:|
| control | — | **29.84 / 29.86** (three runs: 29.838, 29.857, 29.86) | — | — |
| state update skipped | `if (tokens < 0) {` on the `S = S e^cum + k^T v_new` block (gdn.cu:1451) | **26.62** | **−3.22** | **10.8 %** |
| intra-chunk output skipped | `if (column_valid && tokens < 0)` on the `row_acc` loop (gdn.cu:1424) | **24.38** | **−5.46** | **18.3 %** |
| solve loop skipped | `for (int row = 0; row < (tokens < 0 ? gdn_chunk : 0); ++row)` (gdn.cu:1410) | **15.93** | **−13.91** | **46.6 %** |
| ⇒ the substitution alone (by subtraction) | | | **−8.45** | **28.3 %** |
| ⇒ everything else (stage D, dot MMA, key stage, cum/beta, remainder) | | | **12.71** | **42.6 %** |

The control reproduces the recorded 29.894 to 0.2 % in every arm's own build (44.40-44.65 /
36.53-36.59 / 29.84-29.86 on the three arms), so the ablations are attributable.

Note on the fourth row of the original brief: the FFMA-vs-tensor difference is **8.01 ms**
(44.54 → 36.53) for the state update and **6.69 ms** (36.53 → 29.84) for the dot matrix.
Neither is a phase's own cost: 8.01 ms is what the *FFMA* state update cost over the tensor
one, and the tensor one's own cost is the 3.22 ms measured above.

## ncu agrees, independently (one launch, `--set detailed --import-source yes`)

4,875.1M warp-instructions, 2,768,750 stall samples, 1,313.9M shared wavefronts of which
**701.6M excessive**. Per-source-line, from the SASS rows mapped through `nvdisasm -g`:

| line | inst | samples | shared wf / excessive | source |
|---|---:|---:|---|---|
| 154 | 128.6M (2.6 %) | **13.5 %** | — | the `mma.sync` itself (all three stages) |
| 1415 | 364.1M | **13.3 %** | 421.5M / **311.4M** | solve: `vnew_shared[inner * vnew_stride + safe_column]` |
| 1429 | 453.0M (9.3 %) | 8.7 % | 113.2M / 0 | intra-chunk output: `row_acc[slot] += row_out[...] * fresh` |
| 1414 | 513.9M (10.5 %) | 6.7 % | 110.1M / 0 | solve: `total -= row_out[row * ut_stride + inner] * vnew` |
| 139 | 75.5M | 6.6 % | — | `gdn_sum_lanes` butterfly (the solve's 64 reductions) |
| 1413, 1412, 1410, 1419, 1423, 1428 | 1,196.7M | 4.8 % | | the solve loop's skeleton and its `fresh` read/write |
| **state-update block, 1460-1535** | **168.0M (3.4 %)** | **2.4 %** | 169.9M / 113.2M | the whole `S = S e^cum + k^T vnew` stage |

The state update's MMAs are 20 % of the 240 MMA a warp issues a chunk (stage D 96, dot 96,
state 48), so the block's total is 3.4 % of the stream and ~5.1 % of the samples — 1.5 ms,
under the 3.22 ms the ablation prices it at (an ablation also removes the barrier tail
behind the loop, so it is the ceiling, not the floor).

The one big conflict in the kernel is the **solve's** `vnew_shared[inner * vnew_stride +
safe_column]` read: 4 lanes x 8 rows a warp on stride 65 → bank `(inner + column) mod 32`,
3.83x the ideal wavefronts (421.5M against 110.1M). Stride 68 puts those 32 lanes on 32
banks (`4*lane + column` is a bijection) — and that is exactly the `vnew +4` arm the bench
header already measured at **−0.06 %, flat** (29.842 → 29.825), so the conflicts are latency
the 16 warps hide and not throughput. No repad arm exists here.

## What the numbers leave

- **The state update (`3.22 ms`, 10.8 %) is not a swing.** Its entire cost is under a third
  of the brief's 9.38 ms, so a perfect fix is 29.84 → 26.62 ms = **1.12×** on the scan, and
  the one byte-identical layout arm (`vnew_stride` 65 → 68) is already measured flat. Rule
  44: 1.12× on a component at 1.73× is a hill-climb, and its own worst case is 1.03×.
- **The term is the solve loop: 13.91 ms = 46.6 % of the launch** (substitution 8.45 +
  intra-chunk output 5.46). Both are reassociations under any blocked or tensor-core form
  (`vnew[r] = vnew0[r] - sum_{i<r} U[r][i] vnew[i]`, r = 0..63, serial by construction; the
  intra-chunk output accumulates in ascending row order per output element), so both are
  **KLD arms** — rule 20, `qualitygate`, 100 chunks at T=512, and the recorded T=66 margin
  is 0.00073 against the 0.05568 bar.
- Byte-identical work inside the solve is small and already priced: the inner loop recomputes
  `inner * vnew_stride` and `row * ut_stride + inner` every step — ~4-6 of the ~11
  instructions a step (`gdn-family-term-2026-12-16.md` §1 prices the whole remainder at
  <=4.3 % of the stream, <=1.05× on the bench).
- The dot matrix's 2x MAC waste (L3 §2c: 20 of 32 tiles are usable) is a byte-identical
  **1.03-1.04×** once the dot's MMAs and A-splits are skipped on the 12 one-sided tiles —
  still a hill-climb, and it does not touch the term.

**Net: the scan's swings are all in the 13.9 ms solve loop and all of them change
arithmetic.** The priced delivery of the scan at 1.25x (Σ4 1,060 → ~850, wall −60…−90 ms)
needs a blocked/recursive solve (16-row blocks: `U_{b,<b} v_{<b}` on the tensor pipe, the
diagonal 16x16 solve still serial → 4x fewer serial steps) behind a flag, plus two KLD
gates. That is a >60-minute build and a ~12-minute gate, and it needs the parent's sign-off
on the KLD budget, not a layout sweep.

## Provenance

| arm | command |
|---|---|
| control, three builds | `tools/gpu-lock.sh /tmp/l15/gdn_prefill_shape 20` (29.838); the three ablation binaries' own control lines (29.857, 29.86, 29.86) |
| ablations | `nvcc -arch=sm_120a -O3 -o /tmp/l15/gdn_abl_{state,solve,intraout} bench_abl_*.cu` (bench copy with the include repointed, `gdn.cu` copy with the one-line patch above) then `tools/gpu-lock.sh /tmp/l15/gdn_abl_<v> 20` |
| counters | `ncu -k "regex:^gdn_prefill_mma$" -c 1 --set detailed --import-source yes` on the `-lineinfo` build; SASS ↔ line via `nvdisasm -g` on the cubin (`cuobjdump -xelf all`), addresses matched to the report by offset from `0x10005955100` |
| clocks | box idle during every run (load 3.1 falling, no other lane on the cards), `tools/gpu-lock.sh` whole-box lock, `pgrep perfbench|qualitygate|ncu` empty before each |
