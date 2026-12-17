# GDN scan stage D product fusion: 0.97× — 8 active warps lose to latency at 1 block/SM

2026-12-17, slot-15 at `c74b7a2` (no code change shipped; this note only). The approved A1 direction
was to fuse stage D's query·state and key·state products so they share the state B hi/lo splits
(static estimate ≈1.06×, 32 accumulator regs, ptxas gate 128 regs / 0 spills). **Implemented, gate
met, output word-identical, and slower: `blocked` 23.01 → 23.63 ms = 0.974×; `blocked_col`
18.85 → 19.69 ms = 0.957×.** Per rule 44 the arm stops at the bench: no KLD/digest/gate was spent
and `core/src/kernels/gdn.cu` is reverted to HEAD.

## 1. The cut, as implemented

Stage D in `gdn_prefill_mma_body` was 16 warps = 2 products × 2 column halves × 4 row bands, each
warp owning one product for a 16-row band × 32 columns (16 accumulators). The fusion gives one
warp **both** products for a 16-row band × 32 columns (`q_acc` + `k_acc` = 32 accumulators): 8 warps
(2 column halves × 4 row bands), warps 8–15 branch over the stage (SASS:
`ISETP.GT.U32.AND P1, PT, R80, 0xff; @P1 BRA`). It splits the A operands for query and key once per
band-half and the state tile's B fragments (`gdn_split_pair` hi/lo) once instead of twice, and
evaluates `expf(cum_shared[row])` once per row instead of once per product. Each product's `mma`
sequence over k is unchanged, so the output words are identical.

`__launch_bounds__(prefill_threads)` was added to the four tensor-pipe entry points: without it the
fused `gdn_prefill_mma` arm (non-blocked) compiled to **131 registers**, which at 512 threads
exceeds the 65,536-register file and cannot launch. With it all four arms are 128 regs / 0 spills.

## 2. Bench: `tools/bench/gdn_prefill_shape.cu`, production shape, 20 iterations, card 0, box lock

Two paired old/new rounds (`old`, `new`, each built from the in-tree bench source + its `gdn.cu`),
plus an isolated build row (`oldlb` = old `gdn.cu` + the same `__launch_bounds__` only) to separate
the fusion from the launch-bounds codegen change:

| arm | blocked ms (r1 / r2) | blocked_col ms (r1 / r2) |
|---|---:|---:|
| old (the cut) | 23.018 / 23.002 | 18.849 / 18.843 |
| oldlb (old + launch_bounds) | 23.123 / 23.100 | 18.949 / 18.942 |
| new (fused + launch_bounds) | 23.633 / 23.656 | 19.685 / 19.690 |

Isolated rerun (one more paired round, load 2.75):

| arm | blocked ms | blocked_col ms |
|---|---:|---:|
| old | 23.025 / 23.004 | 18.861 / 18.848 |
| oldlb | 23.123 / 23.100 | 18.949 / 18.942 |
| new | 23.618 / 23.622 | 19.671 / 19.678 |

- **blocked, old → new: 23.01 → 23.63 ms = 0.974×** (2 paired repeats, spread < 0.05 %).
- **blocked_col, old → new: 18.85 → 19.69 ms = 0.957×.**
- launch_bounds alone is +0.10 ms blocked (+0.43 %) and +0.10 ms blocked_col (+0.53 %); the fusion
  is the remaining +0.52 ms / +0.66 ms.

ptxas (`--ptxas-options=-v`), 0 spills on every arm:

| | blocked | blocked_col | mma | mma_state |
|---|---:|---:|---:|---:|
| old | 119 | 96 | 114 | 128 |
| fused, no launch_bounds | 128 | 127 | **131** | 128 |
| fused + `__launch_bounds__(512)` | 128 | 128 | 128 | 128 |

So the 128-reg / 0-spill gate was met, not missed.

## 3. Why: the fusion deletes the intended work and still loses

SASS of the `gdn_prefill_mma_blocked` stage-D k-loop (`nvcc --cubin -O3 -lineinfo`, `nvdisasm`),
one iteration of the k loop (= one `k` step):

| | old (per warp) | new (per warp) |
|---|---:|---:|
| instructions | 149 | 204 |
| HMMA | 12 | 24 |
| F2FP | 24 | 32 |
| loads | 24 (16 LDS + 8 LD.E) | 32 (24 LDS + 8 LDG) |
| warps active | 16 | 8 |
| **block-wide warp-instructions** | **2,384** | **1,632 (−31.5 %)** |
| **block-wide loads** | **384** | **256 (−33 %)** |
| **block-wide HMMA** | **192** | **192** |

The fusion does exactly what it set out to do: every B split is computed once instead of twice
(33 % fewer `gdn_split_pair` pairs block-wide, 31.5 % fewer warp-instructions per k, same HMMA
count). Yet the phase moved the wrong way. Ablation (stage-D block gated by runtime-false
`tokens < 0`, one binary per arm, 20 iterations, same lock):

| | total ms | no-stage-D ms | stage D by subtraction |
|---|---:|---:|---:|
| blocked old | 23.007 | 18.446 | 4.56 |
| blocked new | 23.552 | 18.065 | 5.49 (**+0.92 ms, +20 %**) |
| blocked_col old | 18.843 | 13.865 | 4.98 |
| blocked_col new | 19.601 | 13.825 | 5.78 (**+0.80 ms, +16 %**) |

(Caveat: the gated builds' remaining phases differ by −0.38 ms blocked / −0.04 ms blocked_col from
register layout; the un-gated paired bench is the quote, and both ablations agree in direction.)

Reading: stage D at 1 block/SM with 16 warps is **latency-bound, not issue-bound**. Halving active
warps to 8 (2 per scheduler; the other 8 park at `__syncthreads`) doubles the exposed latency of
the HMMA dependency chains and the shared/global operand loads, and the 31.5 % instruction cut does
not pay it back. This is rule 25's "what did it interfere with": the fusion interfered with the
warp parallelism the stage needs.

Checked the two escape routes, both closed by construction on this geometry:
- Keep 16 warps by splitting the 8 n-tiles into quarters (both products, 2 n-tiles a warp): each
  warp then repeats the A splits, returning the block to 192 split pairs/k — the old total — so
  there is no instruction win left.
- Rule 37's 2 blocks/SM: the kernel's 100,608 B dynamic shared request is twice the per-SM budget
  (102,400 B), so a second block cannot be resident.

No unroll/schedule hill-climb attempted (rule 44).

## 4. Identity: the change was byte-exact, so the loss is not arithmetic

- **`split_identity`** (compiled against the shipped `gdn.cu`, `gdn_split_pair` vs the scalar
  round-to-nearest-even bf16 reference): **n = 1,048,576 random finite pairs + 256 edge pairs**
  (16×16 of ±0, 1e-45, −1e-45, 1.175e-38, 3.38953139e38, −3.38953139e38, 0.1, 1/3, 65504, ...) →
  `hi_mismatch=0 lo_mismatch=0` (old and new binaries both).
- **Blocked kernel output, old vs new** (`--dump-blocked`, `cmp`): tokens = 16,384 → out (16,384
  rows) identical, state identical; tokens = 63 → out (63 rows) identical, state identical;
  tokens = 1 → out (1 row) identical, state identical.

## 5. Not run (rule 44 stop)

- ROW-DIGEST `0fbd2d6b82aea526` ×2 and `tools/lane-gate.sh` fast green were **not** run: no code
  ships (the slot is clean at `c74b7a2`, whose default digest is the recorded
  `0fbd2d6b82aea526`), and rule 44 says stop after a <1.03× bench rather than polish the arm.
- No further stage-D arm (hi-only, unroll, schedule) attempted.

## Provenance

| arm | command |
|---|---|
| identity | `/tmp/l15e/{old,new}/split_identity` (from `gdn.cu`'s `gdn_split_pair`, 1,048,576 pairs + 256 edges) |
| word identity | `/tmp/l15e/{old,new}/bench_{old,new} 1 --tokens {16384,63,1} --dump-blocked ...`, `cmp` out rows + state |
| paired bench | `tools/gpu-lock.sh /tmp/l15e/run_measure.sh` (04:29–04:30), log `/tmp/l15e/measure.log` |
| isolation | `tools/gpu-lock.sh /tmp/l15e/run_iso.sh` (04:33–04:34): old / oldlb / new, 2 rounds |
| ablation | `tools/gpu-lock.sh /tmp/l15e/run_abl.sh` (04:46–04:46): old / oldabl / new / newabl |
| builds | `nvcc -arch=sm_120a -O3` (bench) and `nvcc -arch=sm_120a --cubin -O3 -lineinfo` (`nvdisasm -g -c` for SASS) |
| tree | `core/src/kernels/gdn.cu` reverted to `c74b7a2`; only this note is committed |
