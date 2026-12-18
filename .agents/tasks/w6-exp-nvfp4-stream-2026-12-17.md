# W6-EXP — the routed-expert NVFP4 GEMV: the decode table was the term, not the grid

Lane slot-15, 2026-12-17, tree `d4d5aaa` + this lane's commit. The routed
decode's two launches were **354 GB/s (down) and 398 GB/s (fused gate/up)**
against a 409.7 GB/s nvfp4 weight-stream control. The down projection is now
**393.8 GB/s** and the gate/up **405.1 GB/s** in situ — **98.3 % and 98.9 % of
their own stream controls** — and the decode step is **20.806 ms/token**
(paired: 20.989 → 20.806, **−0.180 ms/token**). The change is bit-identical in
every word.

## 0. Headline

| | control | this commit |
|---|---:|---:|
| `gemv_nvfp4_f32_split_grouped` (down, 48 launches) | 25.8 µs = **355.8 GB/s** | **23.4 µs = 393.8 GB/s** |
| `..._gate_up` (fused, 48 launches) | 46.8 µs = **395.5 GB/s** | **45.5 µs = 405.1 GB/s** |
| the two families, audit | 3.4847 ms | **3.3089 ms (−0.176 ms/token)** |
| audit sampled total | 20.8563 ms | **20.6918 ms** |
| 64-step decode burst, paired | 1343.27 / 1343.27 ms | **1332.44 / 1331.20 ms** |
| decode step | **20.989 ms/token** | **20.806 ms/token (−0.180)** |
| grid | 20×10 for both | down 20×10, gate/up **10×10** |

The 0.2 ms/token the brief asked for is not all there: the two stream controls
bound a *perfect* kernel at 0.216 ms/token (`18.432 MB / 409.7` + `9.216 /
400.6` against the measured 46.8 / 25.8 µs), so 0.176–0.180 is 83 % of the
whole available gap, and what is left is 1.7 % of the gate/up launch and 1.7 %
of the down launch.

## 1. What the term is: the L1TEX request pipe, 32 of 44 requests a warp

ncu on the down launch at the engine's grid (`20x10`, 256 threads, 40
registers, 6 blocks/SM, 200 blocks):

| unit | util |
|---|---:|
| `dram__throughput` | 69.8 % |
| `l1tex__throughput` | 70.5 % |
| **`l1tex__lsuin_requests`** | **71.4 %** (the busiest sub-unit) |
| `sm__throughput` / `issue_active` | 41 % / 70.5 % |
| warps active | 78.7 % (37.8 of 48) |

`l1tex__lsuin_requests` is the count of **LSU instructions** the L1TEX stage
accepts, and one warp-iteration of the down kernel issued **44** of them per
16-byte weight load: 1 weight `LDG.128`, 1 scale `LDG.16`, 8 `LDS.128` for the
staged activation, 2 `LDS` for the e4m3 block scales and **32 `LDS` for the
16-entry e2m1 decode table** (one per nibble). The table was 73 % of the
requests. Its bank pattern was *not* the problem — 16 entries in 16 banks is
conflict-free, and the kernel's own counter read 0 conflicts.

The two diagnostics that named it (same grid, bit-identical bodies, 6 cold
copies, `tools/bench/gemv_nvfp4_routed_stream.cu`):

| arm | µs | GB/s | instructions |
|---|---:|---:|---:|
| weight-only stream, same grid (the ceiling) | 23.2–24.0 | 384–391 | 0.63 M |
| shipped body, decode table removed (diag) | **23.7** | **389** | 2.73 M |
| shipped body, staged-x read removed (diag) | 25.1 | 367 | 3.47 M |
| shipped body (control) | 27.1 | 346 | 3.64 M |

Removing the table's 32 `LDS` put the kernel on the weight stream; removing the
activation read did not. (The `no-x` arm's 32 fewer wavefronts bought 2 µs, the
table's 32 fewer *requests* bought 3.4 µs, and that is what the request counter
was saying.)

## 2. The swing: the hardware E2M1 converter — `sm_120a`, not `sm_120`

`cvt.rn.f16x2.e2m1x2` (`F2FP.F16.E2M1.UNPACK_B` in the SASS) decodes a weight
byte's two e2m1 codes to two f16 values in one instruction. K1 recorded it as
unavailable:

> `cvt.rn.f16x2.e2m1x2` is **not available on sm_120** (`ptxas: not supported on
> .target 'sm_120'`)

— and that is exactly right: `ptxas` refuses it for `sm_120`, and accepts it
for **`sm_120a`**, which is the architecture every kernel in this tree is built
for (`core/build.zig`, `-arch=sm_120a`). The note was one `a` short.

Every e2m1 grid value is exact in f16 (0, 0.5, 1, 1.5, 2, 3, 4, 6 and their
negatives) and f16 → f32 is exact, so the widened pair is **the table's float
bits**: the probe checks all 256 bytes against the shipped table (0 of 512 words
wrong) and the in-tree bit-identity tests compare the kernels' output bytes.

The e4m3 block scale goes the same way: `__nv_cvt_fp8_to_halfraw` then
`__half2float` is *the table's own construction* (`fill_decode_tables` builds
the 256 entries with it), so it is bit-identical by construction and removes the
last 2 `LDS` a unit issued.

Both grouped kernels now declare no decode tables at all (the f32 NVFP4 family
shares `gemv_nvfp4_f32_rows_block_at`, so `gemv_nvfp4_f32`, `..._split` and
`..._split_rows` lose them too — same arithmetic, and their bit-identity tests
against each other are the check).

Result on the down shape: **26.46 → 24.45 µs (348 → 377 GB/s)**, which *is* the
weight-only stream control on that grid (23.94–24.54 µs, 375–385 GB/s).

### Arms that were built, checked and refused

| arm | down µs (control 26.5) | why it lost |
|---|---:|---|
| 256-entry byte-pair table, two bf16 in one 32-bit word | 38.3 | halves the requests, but 256 entries over 32 banks: ~4-way conflicts |
| the same as `float2` (`LDS.64`) | 79.1 | 8-byte entries, worse |
| `__shfl_sync` table (one entry per lane, no shared read) | 30.6 | 48 registers; the down shape's 20 units / 8 lanes pads to 3 full iterations so every lane reaches the shuffle |
| half `__shfl` + half `LDS` | 28.2 | same, halved |
| `rows2` (2 output rows per lane group off one staged-x read) | 26.0 | halves the 8 `LDS.128` per unit but 61 registers → 4 blocks/SM; `__launch_bounds__(256,5/6)` spill 104/164 B → 30.1 / 38.8 |
| `rows4` | 32.1 | 110 registers → 2 blocks/SM |
| `__ldcs` on the weight loads | 26.0 | no change |
| next unit's load issued before the body (2 in flight) | 26.1 | no change |
| grid `.x` = 10 / 16 / 27 / 40 / 80 | 25.9 / 24.0 / 26.4 / 26.0 / 26.0 | 20 (4 passes, 200 blocks) and 16 (5 passes, 160) are tied at the ceiling |

## 3. The fused gate/up: two terms, neither of them the decode

The fused kernel had the same table but was already DRAM-bound (83.1 % DRAM,
68 % L1TEX), so the hardware decode alone measured **nothing** there (49.1
against 48.5 µs at its old grid). What it did have:

* **A 1.85-wave grid.** It holds two weight streams and two accumulators — **72
  registers**, so 3 blocks/SM = **108 slots**, not the 216 the launcher's
  `grouped_target_blocks = 6 * 36` assumed. Its 200-block one-pass grid was
  1.85 waves and the 92-block tail cost 8 %. `groupedRowBlockPasses` now takes
  the kernel's own target (`grouped_fused_target_blocks = 3 * 36`), which lands
  the decode launch on **100 blocks, two passes each, one wave**.
* **A scalar stage load.** 2,560 floats over 256 threads was 10 scalar
  `LDG`+`STS` a thread. `stage_nvfp4_activation` does it in `float4` (four
  consecutive activation floats lie inside one 32-element unit at a 4-float
  offset, so the shared store is 16-byte aligned inside the 36-float stride).

| arm (gate/up shape, 6 cold copies, 6-block copies, median of 41) | µs | GB/s |
|---|---:|---:|
| control (tables, 20×10, scalar stage) | 48.38 / 48.51 | 381 / 380 |
| control + stride, 10×10 (grid change alone) | 48.70 / 48.48 | 378 / 380 |
| hw decode + stride, 10×10, scalar stage | 46.5 | 396 |
| **hw decode + stride + `float4` stage** | **44.90 / 44.99** | **410.5 / 409.7** |
| stage-trivial (prologue + weight stream, trivial body) | 44.45 / 44.90 | 411–415 |
| weight-only, 10×10 (no stage, no body) | 42.75 | 431 |

So the fused kernel is now **within 0.5 % of its own stage-trivial ceiling** and
**−2.5 %** of a pure weight stream that does no staging at all. The `float4`
stage is worth −1.4 µs (46.5 → 45.0) on its own; `__launch_bounds__(256, 5/6)`
spill (100/144 B) and read 49.4 / 65.0 µs, and the sequential (non-interleaved)
body is 61 registers at 47.0 µs — neither adopted.

## 4. Measured in the engine

**Kernel audit, `INFERNO_KERNEL_AUDIT=1 _TOKENS=1 _SKIP=300`,
`--scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples
6 --warmup 1`, whole-box lock, both binaries rebuilt from their trees:**

| | control (`/tmp/w6/audit-control.log`) | this commit (`/tmp/w6/audit-w6-s300b.log`) |
|---|---:|---:|
| launches | 1142 recorded of 1142 issued | 1143 of 1143 |
| sampled total | 20.8563 ms in a 23.7090 ms forward (88.0 %) | **20.6918 ms** in 23.4478 ms (88.2 %) |
| `..._gate_up` | 48 × 46.8 µs = 2.2457 ms (10.77 %) grid 20×10 | **48 × 45.5 µs = 2.1845 ms (10.56 %) grid 10×10** |
| `..._grouped` | 48 × 25.8 µs = 1.2390 ms (5.94 %) grid 20×10 | **48 × 23.4 µs = 1.1244 ms (5.43 %) grid 20×10** |
| the two families | 3.4847 ms | **3.3089 ms (−0.1758 ms/token)** |

The control's per-launch figures reproduce the recorded post-W5 ones (46.6 /
25.9 µs) inside the instrument's own spread.

**64-step decode burst, paired and interleaved on one binary pair**
(`INFERNO_ALLOW_STALE=1` on the control, whole-box lock, no throttle, sm
3,015 MHz, buff/cache 56 GB):

| series | burst median (ms) | p10 / p90 | ms/token |
|---|---|---:|---:|
| control, round 1 | 1343.272 | 1342.021 / 1344.679 | 20.989 |
| **this commit, round 1** | **1332.441** | 1331.360 / 1333.433 | **20.819** |
| control, round 2 | 1343.265 | 1342.283 / 1345.466 | 20.989 |
| **this commit, round 2** | **1331.201** | 1330.567 / 1333.380 | **20.800** |

**−11.0 / −12.1 ms per burst = −0.180 ms/token (−0.86 %)**, and the control's
two readings agree to 0.007 ms. A standalone run with `INFERNO_DECODE_IDS=1`
read 1331.777 ms median (p10 1330.973 / p90 1342.023) = 20.809 ms/token.

## 5. Gates

| gate | result |
|---|---|
| `zig build test-gemm-gemv` (guard bands off) | **green** — `nvfp4_f32 grouped … byte-identical to … single-row launches` at 640×2560 ×{10,1,3} groups and 2560×640 ×{10,7,1} (the multi-pass grids), 0 words differ |
| `zig build test-moe` (guard bands off) | **green** — `fused gate/up 640x2560: 10/1/3 groups byte-identical to gate + up + silu_mul` (0 of 20,480 words) |
| prefill digest (`INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release --test real_determinism -- --nocapture`) | **ROW-DIGEST `0fbd2d6b82aea526` ×2**, 0 of 248,320 logits differ, max \|d\| 0; 62.7 s / 43.2 s a forward |
| 64-step decode argmax ids (layer split, 16-id prompt, `INFERNO_DECODE_IDS=1`) | **identical to the recorded sequence**: 65 ids, `279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,198,248045,846,248046,198,248045,…` |
| `tools/lane-gate.sh` fast (guard bands on, whole-box lock) | **passed** — zig fmt, core ReleaseSafe, device-free shard, quad-rank group (112.7 s), cargo fmt, clippy `-D warnings`, cargo build --release |
| bench word-identity (`tools/bench/gemv_nvfp4_routed_stream.cu`) | **0 words differ** against the pre-change table body at both shapes × 10/3/1 groups |

## 6. Residual risk

* **The audit instrument is not thread-safe across the four ranks.** One of two
  `SKIP=300` runs of this tree panicked inside the dump path (`reached
  unreachable code` — a failed `assert` in `hw/kernel_audit.zig`): the four
  ranks are threads of one process (`std::thread::scope`) and `entries`,
  `count`, `open_record` and `in_target` are plain globals. The recorded
  post-W5 log shows the same race as `1143 launches recorded of 1142 issued`.
  It is not this kernel change — a plain decode burst, a `SKIP=40` audit run, a
  second `SKIP=300` run and the control binary were all clean — but whoever
  next attributes a family from this instrument should re-run a panicked dump
  rather than trust a count.
* **The grid constants are this card's** (36 SMs): 6 blocks/SM for the
  40-register down kernel (`grouped_target_blocks`), 3 blocks/SM for the
  72-register fused kernel (`grouped_fused_target_blocks`). On a device with a
  different SM count the grid is not one wave; both kernels are correct either
  way because the stride loop covers every row block.
* **The `float4` stage load assumes the group record's `x` is 16-byte aligned.**
  Every device buffer is (256 B) and this model's row offsets are multiples of
  2,560 B, so no caller can break it today; a caller that handed the kernel a
  misaligned activation row would now issue a misaligned `float4` load.
* **The wall claim rests on the paired burst** (0.180 ms/token, two rounds, the
  control agreeing to 0.007 ms) and the audit (0.176). The box drifts about 1 %
  across a session — the recorded 20.930 ms/token baseline read 20.989 today on
  the control — so an unpaired comparison against the ledger would have been
  −0.12 ms/token rather than −0.18.

## 7. Files

* `core/src/kernels/gemv.cu` — `decode_e2m1x2`, `dot_e2m1_8_hw`, `e4m3_value`,
  `stage_nvfp4_activation`; the f32 NVFP4 family loses its `DecodeTables`; the
  fused gate/up gains the grid-stride loop.
* `core/src/kernels/gemv.zig` — `groupedRowBlockPasses(row_blocks, group_count,
  target_blocks)`, `grouped_fused_target_blocks`, the gate/up launcher's grid,
  and the device-free grid-rule test.
* `tools/bench/gemv_nvfp4_routed_stream.cu` — the arms, the pre-change body as
  the control, the word check and a warm-up arm.
* this note.

## Provenance

| item | command | result |
|---|---|---|
| ncu, down launch at 20×10 | `ncu --metrics l1tex__lsuin_requests… /tmp/w6/prof2` | `lsuin_requests` 71.4 %, DRAM 69.8 %, 44 requests a warp-iteration |
| hardware decode accepts sm_120a | `nvcc -arch=sm_120a --cubin gemv.cu` | `F2FP.F16.E2M1.UNPACK_B`; and `ptxas` refuses `.target sm_120` |
| e2m1 order check | `tools/bench/gemv_nvfp4_routed_stream.cu` (`k_order_check`) | 0 of 512 words wrong; 0 of 25,600 kernel outputs differ |
| bench matrix | `tools/gpu-lock.sh gemv_nvfp4_routed_stream 41`, 01:07 and 01:19 | §2 / §3 tables (two repeats each) |
| audit | `INFERNO_KERNEL_AUDIT=1 _TOKENS=1 _SKIP=300 perfbench --scenario decode …`, 01:39 (control) and 01:44 (swing), whole-box lock | §4 table |
| wall | paired interleaved bursts, control `/tmp/w6/pb-control` under `INFERNO_ALLOW_STALE=1`, 01:49 | 1343.27 → 1331.6 ms per 64 steps |
| decode ids | `INFERNO_DECODE_IDS=1 perfbench --scenario decode …`, 01:36 | 65 ids identical to the recorded string |
| digest | `INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release --test real_determinism -- --nocapture`, 01:59 | `0fbd2d6b82aea526` ×2, max \|d\| 0 |
| fast gate | `tools/gpu-lock.sh tools/lane-gate.sh`, 02:04 | passed, bands on |
