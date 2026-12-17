# W3-A — the routed-expert decode DOWN GEMV: a block covers several row blocks off one stage

Lane slot-15, 2026-12-17, tree `050ff9f` (+ this lane's commit). The down
projection `gemv_nvfp4_f32_split_grouped` (`n=2560 k=640`, 10 experts) was
27.4 µs a launch / **336 GB/s** on rank 0, against the fused gate/up kernel's
398 GB/s on the same per-byte arithmetic. It is now **26.0 µs / 354 GB/s** and
**5.13 %** of rank 0's sampled device time. The swing is **bit-identical**: the
grid, not the arithmetic.

## 1. What the deficit is not

`tools/bench/gemv_nvfp4_routed_down.cu` (this commit), down shape, 6 cold 9.216 MB
copies (> 32 MiB L2), median of 31 launches, card 0. Every arm but the
`trivial`/`hot-x`/`no-table` diagnostics computes the shipped arithmetic per row
and is checked word for word against `ship` by the probe itself.

| arm (down `n=2560 k=640`, 10 groups) | µs | GB/s |
|---|---:|---:|
| ship (control) | 28.03 | 328.8 |
| weight-only, same grid (access pattern's ceiling) | 23.04 | **400.0** |
| stage-trivial (the shipped stage load + table fill + barrier, trivial body) | 25.98 | 354.7 |
| stage-hot-x (shipped body, every unit reading `stage + 0`) | 28.64 | 321.8 |
| stage-no-table (shipped body, constant decode table) | 28.00 | 329.1 |
| rows ×2 (2 output rows per row group, 64 rows/block) | 28.06 | 328.4 |
| rows ×4 (128 rows/block) | 28.58 | 322.5 |
| rows ×2 + grid-stride (58 regs) | 30.02 | 307.0 |
| grid-stride + next unit's load issued before the body | 26.24 | 351.2 |
| gate/up fused at its own shape (calibration of the 398) | 48.54 | 379.7 |
| **fused at the down shape** (two distinct matrices, `k=640`) | 49.09 | **375.5** |

Three things fall out, and two of them killed the obvious swings:

* **The prologue is the term, not the arithmetic.** `weight-only` streams the
  same bytes on the same grid at 400 GB/s; the stage load, table fill and
  barrier alone cost **2.2 µs** of the kernel's 4.5 µs over that ceiling, and
  the whole body (32 table `LDS` + 32 `FFMA` + nibble shifts per unit) the other
  2.3 µs. A down block streams 32 rows × 640 columns = **11.5 KB** of weights, an
  eighth of a gate/up block's, so it pays that prologue 800 times for 9.22 MB
  and the grid runs as 3.7 waves of the card's 216 resident blocks (measured:
  36 SMs, 1,536 threads/SM, `cudaOccupancyMaxActiveBlocksPerMultiprocessor` = 6
  blocks/SM at the kernel's 40 registers).
* **Sharing the staged activation across rows is not a swing**, which is what
  W2-C's "a down has no second matrix to share the activation" invited. Sharing
  it 2× or 4× measures **nothing** (328.4 / 322.5 against 328.8), because the
  compiler already vectorises a unit's 32 staged floats into **eight `LDS.128`**
  (in the SASS of the shipped kernel: 8 `LDS.128` against 34 scalar `LDS`, the
  scalar ones being the e2m1 table) - there are four shared reads an iteration
  to save, not 32. The fused kernel's own win on the gate/up shape is therefore
  not the activation read either; its 2-stream block is simply twice the work per
  prologue, which is what the fused-at-down-shape row above shows (375.5 GB/s at
  `k=640`, i.e. the fusion's rate does **not** depend on the contraction depth).
* **The address pattern of the shared reads is not a term either**: every unit
  reading `stage + 0` (321.8) or a constant decode table (329.1) is inside the
  control's own spread, against the 176 → 346 GB/s staging win measured when the
  reads were global.

## 2. The swing: `blockIdx.x` strides over row blocks

`gemv_nvfp4_f32_split_grouped` now stages the activation row **once per block**
and loops its row blocks grid-stride off that stage
(`gemv_nvfp4_f32_rows_block_at<gemv_warps_per_block>`, the shipped body with the
row block named instead of read from `blockIdx.x`). The grid's `.x` is the
launcher's: `gemv.zig` `groupedRowBlockPasses` picks the smallest divisor of the
row-block count whose grid still fits the card's resident blocks, so the passes
are **even** and the grid is one wave.

| arm (down, same session) | µs | GB/s |
|---|---:|---:|
| ship (control) | 28.03 | 328.8 |
| **grid-stride, `.x = 20` (4 passes, 200 blocks, one wave)** | **26.05** | **353.8** |
| grid-stride, `.x = 40` (2 passes, 400 blocks) | 26.59 | 346.6 |
| grid-stride, `.x = 16` (5 passes, 160 blocks) | 26.66 | 345.7 |
| contiguous 4-row-block block (hand-written control) | 26.24 | 351.2 |
| grid-stride, `.x = 27` (80/27: 3 and 2 passes mixed, 270 blocks) | 30.08 | 306.4 |
| grid-stride, `.x = 32` (2.5 passes mixed, 320 blocks) | 30.66 | 300.6 |

**322.5 → 349.1 GB/s (+8.2 %)**, third run of the same session, where the
control read 322.5 and the weight-only ceiling 384.5. The even-pass grid is what
pays: the mixed ones leave some blocks with a third pass and the grid waits for
them. `weight-only` at `.x = 20` reads 377.0 against 384.5 at the full grid, so
the persistent shape does not raise the ceiling - it only stops the prologue from
being paid per row block.

**The arithmetic does not move.** Each row is computed by the same eight lanes,
in the same ascending unit order, with the same two `fmaf` and the same
`reduce_row_group` butterfly; only the block index that reaches it changes. The
in-tree test `the grouped f32 nvfp4 gemv is bit-identical to one launch per
expert` now also runs the multi-pass grids (`2560x640` × 10 groups = 4 passes /
200 blocks, × 7 groups = 4 passes / 140 blocks, × 1 = 1 pass) and reports **0
words differ** at all six shapes; the probe's own check says the same of every
new arm (0 of 25,600 words).

Grid rule (`gemv.zig`), and the device-free test that pins it:

| launch | row blocks × groups | passes | grid | blocks |
|---|---:|---:|---|---:|
| decode down `n=2560 k=640`, 10 experts | 80 × 10 = 800 | **4** | 20 × 10 | **200** |
| same, 7 experts | 80 × 7 = 560 | 4 | 20 × 7 | 140 |
| same, 1 expert | 80 × 1 = 80 | 1 | 80 × 1 | 80 (unchanged) |
| `n=640`, 10 experts | 20 × 10 = 200 | 1 | 20 × 10 | 200 (unchanged) |

`grouped_target_blocks = 6 * 36` (the card's resident 256-thread blocks). The
formula is "smallest divisor of the row-block count whose grid fits", so a
launch that already fits is exactly the grid it always had.

## 3. Measured in the engine

**1-token steady-state audit, rank 0** (`INFERNO_KERNEL_AUDIT=1
INFERNO_KERNEL_AUDIT_TOKENS=1 INFERNO_KERNEL_AUDIT_SKIP=40`, layer split, ctx
4096, whole-box lock, 17:05): 403 launches recorded of 403 issued, **7.0983 ms
sampled in a 21.7322 ms forward (32.7 %)**.

| | before (W2-C's tree) | after (this commit) |
|---|---:|---:|
| `gemv_nvfp4_f32_split_grouped` down | 14 × 27.4 µs = **0.381 ms** | 14 × **26.0 µs** = **0.364 ms** |
| share of rank 0's sampled device time | 5.4 % | **5.13 %** |
| rate of the 9.216 MB launch | 336 GB/s | **354 GB/s** |
| scaled to 48 serial layers | 1.31 ms/token | **1.25 ms/token** |
| `..._gate_up` (untouched, the 398 control) | 14 × 46.0 µs | 14 × 46.4 µs = 0.650 ms |

The audit's 26.0 µs is the bench's grid-stride arm (26.05 / 26.40 µs) to within
its own spread, which is the cross-check that the bench's shape is the engine's.

**64-step decode burst** (`--scenario decode --dense-mode layer-split --context
4096 --steps 64 --samples 6 --warmup 1`, whole-box lock, load average 2.6-3.1,
sm 3,016 MHz, no throttle, 17:07):

| | burst median | ms/token | t/s |
|---|---:|---:|---:|
| baseline on main (`050ff9f`) | 1,458.695 ms | 22.792 | 43.87 |
| **this commit** | **1,456.065 ms** (p10 1,455.021 / p90 1,460.385) | **22.751** | **43.95** |

**-2.63 ms per burst = -0.041 ms/token = -0.18 %.** The audit priced -0.058
ms/token (0.017 ms on rank 0 × 48/14); the burst's own p10-p90 spread is 0.37 %,
so the wall does not resolve a 0.26 % term. The attribution rests on the audit's
per-launch microseconds and the paired bench, not on the wall.

A second arm on the committed tree (18:01, same binary, same shape) reads
**1,458.052 ms median (p10 1,456.430 / p90 1,531.651) = 22.782 ms/token**; its
worst sample is 1,472.6 ms and carries 80 ms of `assemble` (a cold slab fetch),
which is the p90. Both of this tree's arms sit on the recorded 1,458.695 ms
baseline to within 0.2 %.

A run at 16:59 read 1,477.907 ms median (p10 1,456.628 / p90 1,530.495, 5 %
spread) while other lanes were queued on the lock; its own 16-step burst read
22.763 ms/token. **Void**: the spread is the box, not the kernel.

## 4. What is left in this family

354 GB/s against the 384.5-400.0 GB/s weight-stream ceiling, i.e. **10 %**: the
decode body (32 table `LDS` + 32 `FFMA` + shifts per unit, 2.3 µs of 26.0) plus
the amortised stage (0.55 µs). Nothing bit-identical was found that reduces it:

* sharing the staged activation across 2 or 4 rows: 0 % (§1 - the compiler
  already emits the 32 floats as 8 `LDS.128`);
* issuing the next unit's weight load before the current unit's body: 351.2
  against 349.1, inside the spread;
* a 256-entry nibble-pair table would halve the table `LDS`, but its 8-byte
  entries land on even banks only (16 positions for 32 lanes) and one `LDS.64`
  costs two shared-memory cycles anyway, so the pipe work is unchanged - K1
  refuted its pre-stage form and this lane did not spend an arm on it;
* the fused gate/up kernel reaches 375.5 GB/s at the *down* shape, so a
  **two-matrix** down-shaped kernel exists at ~6 % over this one; the down has
  one matrix, so that shape needs a second projection to fuse with. There is
  none in this family (the shared expert is a different kernel and different
  bytes).

Also outside this change, from the same audit: `gemv_q8_rows` is **26.01 %** of
rank 0's sampled device time (33 launches at 55.9 µs) and `ew_hyper_up/down_bf16`
**15.4 %** combined - the down GEMV was 5.4 % and is now 5.13 %. The next
prefill-side ordering of this family is unchanged: `moe_dense_f32_gemm_row_staged`
(router logits) 12.7 µs at 204 GB/s and `moe_router_topk` 7.7 µs are two K4
families, not this one.

## 5. Gates

| gate | result |
|---|---|
| `zig build test-gemm-gemv` (card 2, guard bands off, 51.7 s) | **green** - incl. the grouped bit-identity test at 6 shapes (0 words differ) and the new device-free grid-rule test `the grouped decode gemv grid lands on the resident blocks in even passes` |
| probe's own word check (`tools/bench/gemv_nvfp4_routed_down.cu`) | **0 of 25,600 words differ** for rows ×2, persistent, grid-stride ×16/20/27 and rows ×2 + stride |
| prefill digest (`INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release --test real_determinism`, whole-box lock, 17:20) | **ROW-DIGEST `0fbd2d6b82aea526` x2**; 0 of 248,320 logits differ, max abs diff 0; 54.4 s / 43.9 s a forward. A prefill launch's group count is over `grouped_target_blocks`, so it runs one pass and its grid is the one it always had; the multi-pass grid's bytes are pinned by the kernel tests above |
| 64-step decode argmax ids 0..63, layer split, 16-id prompt | **identical to control**: 65 ids, `279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,198,248045,846,248046,198,248045,...` - the same string on a clean `050ff9f` build (17:13) and on this tree (17:07), all 7 bursts of each run (`INFERNO_DECODE_IDS=1`) |
| `tools/lane-gate.sh` fast (guard bands on, whole-box lock, 17:22-17:37) | **passed** - zig fmt, core ReleaseSafe build, device-free shard, quad-rank group (111.9 s), cargo fmt, cargo clippy `-D warnings`, cargo build --release |

The control arm above is a rebuilt `050ff9f` binary run with the tree stashed, so
both sides are measured from trees that match their binaries (perfbench refuses
a stale stamp). Its *wall* is not quoted: the term is below the burst's
resolution and the ledger line for it did not print.

## 6. Residual risk

* **The wall claim is the audit's, not the burst's.** The burst moved -0.18 %
  against a priced -0.25 % and a 0.37 % p10-p90 spread; anyone re-quoting this
  lane should quote the audit's per-launch 27.4 → 26.0 µs and the paired bench
  322.5 → 349.1 GB/s.
* **`grouped_target_blocks = 6 * 36` is this card's number** (36 SMs × 6 resident
  blocks, measured through `cudaOccupancyMaxActiveBlocksPerMultiprocessor`). On a
  device with a different SM count the grid would not be one wave; the kernel is
  correct either way (the stride loop covers every row block), only the
  scheduling would be off. The same 36 is already named in `gemv.zig`
  (`control_blocks = 4 * 36`) and in the GDN notes.
* **The quad-rank group in the fast gate passed with guard bands on** at 111.9 s,
  inside its 300 s budget, on a box that was free (load 2.6-3.1).
