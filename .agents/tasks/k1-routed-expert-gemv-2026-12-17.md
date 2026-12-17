# K1 — the routed-expert decode GEMV is bound by its activation read (1.89x, -3.23 ms/token)

Lane slot-17, 2026-12-17, tree `8eb0b97` (+ this lane's commit). The family
`gemv_nvfp4_f32_split_grouped` was the largest single kernel family on rank 0's
decode step (**2.149 ms = 22.5 %**, 42 launches, 175-180 GB/s of a 427 GB/s
roofline — `decode-route-audit-2026-12-17.md`). It is now **1.1357 ms = 13.09 %**
and the decode step is **29.269 ms/token = 34.17 t/s**.

## 1. What the term is

Same bytes, same grid, six cold 9.2 MB weight copies (> 32 MiB L2), median of 31
launches (`tools/bench/gemv_nvfp4_routed_decode.cu`; probe arms of the same
session for the deletions):

| arm (10 groups) | gate/up `n=640 k=2560` | down `n=2560 k=640` |
|---|---:|---:|
| shipped (control) | 175.1 GB/s | 176.4 GB/s |
| weight stream only, trivial body | **409.7** | **400.6** |
| shipped body, every unit reading `x+0` (one line) | 354.2 | 354.2 |
| shipped body, the 32 `x` loads deleted | 377.5 | 356.0 |
| shipped body, the e2m1 table deleted (+12 %) | 195.0 | 198.2 |
| shipped body, the nibble shifts deleted (+18 %) | 204.7 | 208.8 |
| shipped body, `fmaf` -> `+` (0 %) | 173.7 | 175.5 |
| eight `float4` activation loads per unit (0 %) | 175.0 | 174.9 |
| unit loop unrolled 2x, both loads hoisted (0 %) | 171.0 | 175.2 |

**The activation read**, and nothing else: the grid, the weight stream, the
occupancy (24 blocks/SM at 64 threads), the decode table, the load width and the
dependent-chain length all measure free. The arithmetic is 0 %, and the
consumer-architecture `float4` activation load is 0 % for the second time (it
was refuted for the split kernel on 2026-12-02; the refutation reproduces here).

Why: lane `l` of a row owns unit `l + 8i`, so a warp-level 4-byte load of element
`j` reads eight addresses **128 B apart** — 8 distinct cache lines per
instruction, 4 row groups broadcasting — costing **5.6 SM-cycles per warp
instruction** against the 16-byte weight load's 1. It is not DRAM traffic (x is
10 KB and L1-resident, and `__ldg`/`__ldcs` change nothing); it is the number of
lines one instruction touches. `float4` amortises the instruction count 4x and
the line count 4x with it, which is why it cannot help: the cost tracks the
*lines per warp instruction*, not the instructions.

## 2. The swing: stage the activation row once per block in shared memory

`gemv_nvfp4_f32_split_rows_block` (the same body, parameterised by the unit
stride) + `gemv_nvfp4_f32_split_grouped` copying `group.x` into a dynamic shared
stage before the loop.

| arm | gate/up | down |
|---|---:|---:|
| shipped, 2 warps, 8 rows/block | 175.1 | 176.4 |
| staged, 2 warps, 8 rows/block | 250.4 | 325.4 |
| staged, 4 warps, 16 rows/block | 306.7 | 332.9 |
| **staged, 8 warps, 32 rows/block (shipped)** | **346.6** | **346.6** |
| staged, 4 warps x 2 row passes | 351.6 | 350.4 |
| staged at a **32**-float stride (refuted) | 156.9 | 167.2 |

The stage is **36 floats per 32-element unit**, and the padding is load-bearing:
at stride 32 all eight lanes of a row land on one bank (`(32*unit + j) mod 32 =
j`), which is slower than no stage at all; at 36 they land on
`(4*unit + j) mod 32` — eight distinct banks — and 36 floats is 16-byte aligned
so the stage can be written with `float4` stores. 346.6 GB/s is 98 % of the
`x+0` arm (354.2) and 85 % of the weight-stream-only ceiling (409.7).

Block shape follows from the amortisation and lands on the file's own full-width
block: 8 warps / 256 threads / 32 rows, i.e. `gemv_warps_per_block`, so one
staged row covers four times the rows the 2-warp split did and the kernel is
the split's grid with `rows_per_block` back at 32. Dynamic shared memory is
`(k / 32) * 36` floats — 11,520 B at `k = 2560`, 2,880 B at `k = 640`, against a
227 KiB limit (the launch asserts it rather than truncating).

**The arithmetic does not move.** The stage holds the activation's own f32 bits
at a different address; the eight lanes, the k-strided unit order, the two
`fmaf` per unit and the `reduce_row_group` butterfly are the shipped ones. So
every output word is the per-expert launch's word, and the in-tree test
`the grouped f32 nvfp4 gemv is bit-identical to one launch per expert` says so
at both decode shapes and at 1 and 3 groups (0 words differ).

## 3. Measured on the engine's own route

**1-token kernel audit, rank 0** (`INFERNO_KERNEL_AUDIT=1
INFERNO_KERNEL_AUDIT_TOKENS=1 INFERNO_KERNEL_AUDIT_SKIP=4 --steps 8 --samples 6`,
card 0, whole-box lock):

| | before (`27ade8e`) | after (this commit) |
|---|---:|---:|
| family device ms | 2.149 | **1.1357** |
| share of rank 0's sampled device time | 22.5 % | **13.09 %** |
| launches | 42 | 42 |
| gate/up (28 launches) | grid 80x10, block 64, ~51.5 us | **grid 20x10, block 256, 27.1 us** |
| down (14 launches) | grid 320x10, block 64, ~51.5 us | **grid 80x10, block 256, 26.9 us** |
| achieved | ~180 GB/s | **340 / 343 GB/s** of 9.216 MB per launch |

Family ratio **1.89x**; the residual to the 410 GB/s ceiling is the decode table
(`+12 %` when deleted) and the nibble shifts (`+18 %`), both still bit-identical
work.

**64-step decode burst** (`perfbench --scenario decode --dense-mode layer-split
--context 4096 --steps 64 --samples 6 --warmup 1`, 16-id prompt, whole-box lock,
sm 2,980 MHz, no throttle):

| | burst median | ms/token | t/s |
|---|---:|---:|---:|
| baseline (`0a22768`) | 2,080.218 ms (p10 2,078.810 / p90 2,080.949) | 32.503 | 30.77 |
| **this commit** | **1,873.201 ms** (p10 1,869.148 / p90 1,886.076) | **29.269** | **34.17** |

**-3.234 ms/token = -9.95 %, 1.111x** — the target was 1.25x on the family, i.e.
1.5 ms/token off the step. Per-rank MoE laps in the arm: 5.484 / 4.432 / 3.628 /
4.460 ms/token (18.0 ms/token over the four ranks, from 20.3 in the campaign
doc's per-rank table).

## 4. Gates

| gate | result |
|---|---|
| `zig build test-gemm-gemv` (whole-box lock) | **59/59 green**, 0 errors — incl. `the grouped f32 nvfp4 gemv is bit-identical to one launch per expert` (640x2560 x 10/1/3 groups, 2560x640 x 10 groups: 0 words differ) |
| prefill digest (`INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release --test real_determinism`) | **ROW-DIGEST `0fbd2d6b82aea526` x2**, 0 of 248,320 logits differ, max abs diff 0 |
| 64-step decode argmax sequence, 4-rank layer split (16-id prompt) | **identical to control**: 65 ids, `279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,198,248045,846,248046,198,248045,…` — same string on the control tree and on this one |
| `tools/lane-gate.sh` | **passed (fast)** — zig fmt, core build ReleaseSafe, device-free shard, quad-rank group (125.8 s), cargo fmt, cargo clippy `-D warnings`, cargo build --release |

The decode-sequence check is a scratch test (it asserts nothing — the sequence is
evidence, not a fixture) run on both trees; the command is
`CUDA_VISIBLE_DEVICES=0,1,2,3 INFERNO_MODEL_DIR=… INFERNO_SHARD_LOAD=1
cargo test --release --test k1_decode_ids -- --nocapture`, and its `K1
DecodeIds[65]` line is identical on `8eb0b97` and on this commit. It is not
committed for that reason.

## 5. What is left in this family

346.6 GB/s against the 409.7 GB/s weight-stream ceiling: the remaining ~15 % is
the e2m1 decode (32 LDS lookups + 32 shift/mask per unit — deleting the table is
+12 %, deleting the shifts +18 %). `cvt.rn.f16x2.e2m1x2` is **not available on
sm_120** (`ptxas: not supported on .target 'sm_120'`), so there is no hardware
fp4 decode to swap in; an ALU decode measured 185.6 GB/s against the table's
175.1 (probe `G`, 2 selects + 1 IMAD per weight — not bit-identical as written
and not a win). A 256-entry nibble-pair table halves the lookup count but its
8-byte entries land on even banks only, so it trades 32 conflict-free LDS for 16
2-way-conflicted ones; not measured as a win and not shipped.

Also untouched and outside this family: `moe_silu_mul` (0.35 ms on rank 0,
16 % of the family's old time) could be folded into a gate+up launch that
computes both matrices per block, which would also drop a launch per layer
(56 -> 28 launches per token on rank 0). Not done here: it changes the group
record (two matrices per group) and belongs to a lane that can price it.
