# I-148 — `gdn_prefill`: 90.78 → 29.31 ms a launch (3.10×), verified against the oracle

Lane C, worktree `slot-5`, base `bc6b874`. **Not committed** — patch `/tmp/laneC-gdn-prefill.patch`.
The first attempt's patch is kept beside it as `/tmp/laneC-gdn-attempt2-failing.patch`.

## 0. Which arm the 17.6 % board came from (checked against the tree)

The 3,375 ms / 17.6 % row is the **`INFERNO_INT8_PREFILL=1` arm** (19,221 ms of device in a
21,387 ms forward). On the shipped default that arm is off — `core/src/model/exec.zig:5238`,
`int8PrefillEnabled()` returns `false` unless the variable is set (`orelse return false`) — so the
shipped default is the 46,357.7 ms / 88.35 t/s arm of I-147 with the routed GEMV.

`gdn_prefill`'s own cost is arm-invariant (bf16 activations, f32 q/k/v — nothing dense-quantised
enters it): **3,384 ms of device time**. Only its share moves.

| forward it sits in | `gdn_prefill` share of device |
|---|---:|
| `INFERNO_INT8_PREFILL=1` arm (19,221 ms device) | **17.6 %** |
| shipped default, from the two measured walls (46,357.7 / 21,167.5 = 2.19×) | **~8 %** |

The kernel audit that would settle the denominator is still not taken: card 0 has been held by
lane A throughout and the lane was redirected to cards 1–3 for kernel work. **This is arithmetic
from two measured walls, and it is labelled as such.**

## 1. What one launch does

4,096 tokens, 16 key heads × 128, 48 value heads × 128, chunk 64; 36 launches per chunk.
MAC per (chunk, value head), from the reference's own steps (`modeling_qwen4_exp.py:346-411`):

| stage | MAC | shape | form |
|---|---:|---|---|
| 64×64 dot products (one per `(i,j)`, feeding either `ut_system[i][j]` or `intra[i][j]`) | 524,288 | 64×64 ← K=128 | matmul |
| two triangular solves | 516,096 | 64-row unit-lower, K=64 | **sequential** |
| `k_cumdecay @ S_prev` | 1,048,576 | 64×128 ← K=128 | matmul |
| `q_decayed @ S_prev` | 1,048,576 | 64×128 ← K=128 | matmul |
| `intra @ v_new` (masked `j ≤ i`) | 266,240 | 64×128 ← K=64 | matmul |
| `k_decayed^T @ v_new` | 1,048,576 | 128×128 ← K=64 | matmul |
| **total** | **4,452,352 MAC = 8.90 MFLOP** | | **88.4 % contraction** |

**27.355 GFLOP per launch**, 6.68 MFLOP/token/layer, 985 GFLOP per 4,096-token forward.

| | old (measured) | new (measured) |
|---|---:|---:|
| ms per launch | **90.78** (audit: 94.00) | **29.31** (3 runs: 29.312 / 29.309 / 29.343) |
| GFLOP/s | 301 | **933** |
| % of f32 FFMA peak 23.7 TFLOP/s | 1.27 | **3.94** |
| % of bf16 tensor peak 32.9 TFLOP/s | 0.92 | 2.84 |
| its own FFMA roofline | 1.17 ms → **78× off** | 1.17 ms → **25× off** |
| s per 4,096-token chunk (36 layers) | 3.268 | **1.055** |

## 2. Why it was slow: two causes, both in the launch shape

`ptxas` on the old kernel: **87 registers and a 512-byte stack frame** — `float
substitution_rhs[64]` + `float new_value[64]`, indexed by the substitution row, i.e. dynamic, so
all 512 B lived in local memory. 256 threads × 512 B = 128 KiB of local working set per block on an
SM whose L1 is 97 % allocated to the 99,840 B shared request — so those loads went to L2. The
`#pragma unroll`ed `for (inner) if (inner < row)` is 4,096 predicated local loads per thread per
chunk, **32 sectors wide** across a warp: ≈33 MB per chunk per block, ≈100 GB per launch, for a
33 MB input.

And 24,960 f32 = **99,840 B** of dynamic shared (64 KiB state + 32 KiB chunk output) is one block per
SM of a 100 KiB/SM budget, with 256 threads of 1,536 → **8 warps of 48**. Grid 48×1 on 36 SMs is
**two waves, 36 then 12** (67 % wave efficiency).

## 3. What the patch does

Measured device: 36 SM, 1,536 threads/SM, 102,400 B shared/SM, **opt-in 101,376 B**.

1. **Value columns split across blocks** — `prefill_v_cols_max = 64`, so 48 heads become **96
   blocks** and a block's state slice is 128×64 f32 = 32 KiB, not 64 KiB.
2. **The substitution history is in shared** (`vnew[chunk][v_cols]`, padded) — the two local arrays
   are gone. `ptxas`: **0 stack frame, 0 spills, 90 registers**. Shared request **85,760 B**.
3. **The chunk's keys are staged in shared** (stride `k_head + lanes`) so the 64 `k_j` dot products
   of a row are not 64 sectors of L2 apiece.
4. **The chunk's output is 8 registers per thread**, not a 32 KiB shared tile (threads own rows
   `i ≡ lane (mod 8)`).
5. **One triangular solve instead of two**: `solve(ut, ·)` is linear and
   `ut · k_cumdecay = k·β·e^cum` by construction, so
   `v_new = solve(ut, v·β − (k·β·e^cum)·S_prev)` is the same number as
   `new_values − k_cumdecay·S_prev`. This is what makes 128 value columns fit beside the state: the
   128-wide key-side right-hand side no longer has to be stored.
6. **Eight lanes per output column** (512 threads) reduce over the key dimension; the lanes are one
   warp's low bits, so reductions are butterfly shuffles with no barrier.

`prefill_lanes` is the one width knob and it was chosen by measurement, not taste:
4 lanes (256 threads) → 43.83 ms, **8 lanes (512 threads) → 29.31 ms**, 16 lanes (1024 threads,
56 registers) → 43.50 ms. Sixteen lanes loses more to ILP (4 output registers, 8 state dimensions
a thread) than it gains in occupancy.

## 4. Exactness — stated, then measured

Two re-associations, both bounded:

- **one solve instead of two** — one contraction moves ahead of the triangular solve;
- **eight-lane partial sums** over the key dimension (the reference contracts serially).

Measured against the fp32 oracle in `core/src/ref/gdn.zig` (the project's gate is 4e-3 on the
output, 1e-3 on the final state):

| check | result |
|---|---|
| `prefill` at S = 1 / 63 / 64 / 65 / 128 / 1024 (tiny head dims) | 2.041e-3 / 2.147e-3 / 3.182e-3 / **3.221e-3** / 2.602e-3 / 2.591e-3 |
| `prefill` at the production head dims (16×128 key, 48×128 value), S = 3 | 2.351e-3 |
| **worst scaled error, all lengths** | **3.221e-3 against a 4e-3 gate** |
| prefill vs S decode steps, output and final state, S = 1 | identical (0.000e0) |
| final recurrent state, standalone harness at 4,096 tokens | **5.5e-7 relative** |

The output error is dominated by the **bf16 store** the path already pays (`out` is bf16): the
same harness reads 2.2e-3 with the store included and 1e-7 without. **The decode-critical part —
the recurrent state — is at 1e-7 to 4e-7**, so the re-association costs nothing where it matters.
The 24 % margin under the output gate is the honest cost of the 8-lane sums.

`zig build test`: **exit 0, zero failures**, all four `kernels.gdn.*` tests green, including the
prefill-vs-`S`-decode-step invariant. (An earlier run on the *broken* first attempt reported 12
`kernels.moe.*` and 3 other failures; those do not reproduce on the fixed tree and were not
pre-existing.)

## 5. The bug in the first attempt, named

`SIMULATION FAIL`, relative error 1.0 on state. A staged comparison — one chunk of `ut`, `intra`,
`v_new`, `out`, state from each side — named it in one run:

> the pre-fill computes each thread's own rows (`row = lane + 4·slot`) but stored them behind
> `if (lane == 0)`, so **three of every four rows' right-hand side was never written**.

`ut` and `intra` matched the oracle to 3.3e-7 while `v_new` was zero on 75 % of its rows, which is
exactly the "structural, not precision" signature. Fixed by storing from every lane. The lesson
worth keeping: **a whole-kernel gate cannot distinguish 88 %-correct from 0 %-correct**; the
per-stage trace did it in one run.

## 6. Where the remaining 25× is

Diagnostics on the finished kernel (one line changed, correctness deliberately broken, to price a
term):

| removed term | ms | share of 29.3 |
|---|---:|---:|
| global `query` read in the pre-fill | 21.20 | **27 %** |
| global `query` read in the dot phase | 26.64 | 9 % |

Both are the same defect: `query` is read from global with **64× amplification** (every value
column re-reads the whole q tile) because there is no room to stage it — shared is 85,760 B of a
101,376 B limit, and a f32 q tile is another 32.8 KiB.

The two routes from here, both large enough to be their own lane:

1. **Stage q as bf16** beside the already-staged k: 16.4 KiB instead of 32.8, which fits — and bf16
   is the operand HMMA wants anyway. Then convert the six contractions to `m16n8k16` f32-accumulate
   using `gemm_bf16`'s tiling (the tiling lane DU took from 1.04 to 2.91 TFLOP/s on another
   shape). That is the remaining 25×: 88.4 % of this work is contraction-shaped and the kernel now
   runs at 3.9 % of the FFMA peak.
2. **Chunk-parallel stage 1** (ut + intra + the solve are independent of the state): 64 chunks ×
   48 heads = 3,072 independent units, 30 % of the MACs. It needs a chunk-sized scratch
   (2 × 64 × 128 f32 per chunk-head ≈ 200 MB a launch) and leaves the other 70 % 48 heads wide,
   which is why this lane did not take it.

What is **not** worth doing: more lanes per column (16 measured worse), or more blocks per SM
(the 85,760 B shared request still allows only one).
