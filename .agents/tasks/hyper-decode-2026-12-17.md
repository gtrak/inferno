# K3 — decode hyper read path: 1.42x the family, −1.32 ms/token off the step

Campaign item 2 (`DECODE-CAMPAIGN-2026-12-17.md`), lane slot-19. Measured 11:37–12:12 on
`8eb0b97` (control) vs the same tree plus this change (arm). Arithmetic unchanged: every arm
is **byte-identical** to the kernel it replaces, so the prefill digest and the 64-step decode
argmax sequence are the same bytes, not a tolerance.

## 1. What the decode read path was doing

Production decode geometry one hyper-connection block (`hidden` 2560, `streams` 4, `lowrank` 320,
`hyper` 10240): `mix_down` and `mix_up` are **6.554 MB each**, `inject_weight` 81.9 KB, `normed`
and `mixed` 40 KB each. Three launches (`launchHyperMixDecode`) plus `model_inject` after the
block. **The family is a cold-DRAM read: nothing is reused inside a token** (96 hyper blocks a
token across four ranks = 1.26 GB of distinct weights, L2 is 32 MB).

`tools/bench/hyper_decode_phases.cu` (new) times each launch at that geometry and **cycles 16
distinct copies of every weight matrix** (210 MB), because one 6.55 MB matrix in a bench loop is
an L2 hit and would have quoted an L2 number. Read floor for 6.55 MB on this card, measured with a
16-byte-load kernel: **15.06 us = 435.3 GB/s** (320/640/1280 blocks all within 0.5 %).

| phase | control | grid | GB/s | arm | grid | GB/s |
|---|---|---:|---:|---|---:|---:|
| norm | 2.10 us | 4 × 256 | 49 | 2.10 us (unchanged) | 4 × 256 | 49 |
| **down** (+ inject rows) | **19.11 us** | 40 × 256 | **343** | **16.19 us** | 324 × 32 | **410** |
| **up** | **28.88 us** | 1284 × 256 | **230** | **16.21 us** | 640 × 128 | **404** |
| model_inject (glue) | 1.74 us | 40 × 256 | 71 | 1.74 us (unchanged) | 40 × 256 | 71 |
| **4-launch chain** | **51.01 us** | | | **36.07 us** | | |

Ablation of what the 36.07 us is: 15.06 (floor) + 15.06 (floor) + ~2.1 (norm) + 1.7 (inject) =
~33.9 us, so the two dot phases are at 92-94 % of the box's read floor and the rest is two launch
latencies.

### What the two losses were

* **down, 343 GB/s: the grid, not the depth.** 40 blocks of 8 warps over 36 SMs puts one block on
  36 SMs and **two on four**, and those four set the time. One warp a block → `lowrank + streams`
  = 324 blocks = exactly nine a SM. Screened: tile 1024 **16.19** / tile 512 16.40 / tile 2048
  17.06 / 2 warps a block 18.65 us. The injection rows ride in the same grid for free (they read
  only `normed` and `inject_weight`, which the norm already produced), which also takes them out
  of `up`'s tail warps.
* **up, 230 GB/s: one warp per (column, stream) had ten 2-byte loads in flight.** A 320-wide row
  a warp is ten dependent steps of 64 B per warp, so the phase was latency-bound, not
  bandwidth-bound. Holding **all `streams` dots of one column in one warp** makes them four
  independent chains over the same `lowrank` activation: 40 loads a lane, and the mixed mean
  becomes a register combine instead of a shared-memory pass behind a barrier (no dynamic shared
  at all now). Screened, all byte-identical: 1 column/warp **16.21-16.29** (4 warps a block best,
  16.21) / 2 columns a warp 16.88 / the runtime-lowrank general form 17.14 us.
  `lowrank_values` is also read once per lane and reused by all four streams.

Both phases were at ~50-72 % of the roofline before; they are at 92-94 % now. **Per-layer
hyper-connection precision was not touched** — the bytes read are the same 13.2 MB, so there is
no KLD price and no quality arm.

## 2. In the engine: the 1-token kernel audit (rank 0)

`INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=1 INFERNO_KERNEL_AUDIT_SKIP=4 perfbench
--scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1`
(one 1-token forward, 26 hyper blocks on rank 0; before-column is the 11:11 audit of
`decode-route-audit-2026-12-17.md`, 475 launches / 9.55 ms sampled; arm 450 launches / 8.79 ms):

| kernel | before | after | grid after |
|---|---:|---:|---|
| `ew_hyper_up_bf16` | 0.894 ms (31.9 us a launch) | **0.531 ms (20.4 us)** | 640 × 128, 0 B shared |
| `ew_hyper_down_bf16` | 0.595 ms (21.3 us) | **0.474 ms (18.2 us)** | 324 × 32, 4 KiB shared |
| `ew_hyper_norm_bf16` | 0.111 ms (4.0 us) | 0.097 ms (3.7 us) | 4 × 256 |
| `model_inject` | 0.102 ms (3.6 us) | 0.096 ms (3.6 us) | 40 × 256 |
| **family** | **1.702 ms (17.8 % of sampled)** | **1.198 ms (13.6 %)** | **1.42x** |

The in-engine per-launch times sit ~2 us above the isolated bench (launch gaps, colder L2).

## 3. The wall

`INFERNO_SHARD_LOAD=1 perfbench --scenario decode --dense-mode layer-split --context 4096
--steps 64 --samples 6 --warmup 1`, load 2.45 → 2.00, `buff/cache` 54 GB, both runs unvoided.

| | burst median | ms/token | t/s | p10 / p90 | whole forward |
|---|---:|---:|---:|---|---:|
| recorded baseline 11:11 (`0a22768`) | 2,080.218 ms | 32.503 | 30.77 | 2,078.810 / 2,080.949 | 28.8 |
| **control** (`8eb0b97` + the ids instrument) | 2,085.186 ms | 32.581 | 30.69 | 2,083.258 / 2,087.150 | 28.8 |
| **arm** (this change) | **2,000.802 ms** | **31.263** | **31.99** | 1,998.389 / 2,003.010 | **27.4** |

Control reproduces the recorded baseline to **+0.24 %** (inside the 1 % rule-16 band).
**Arm − control = −84.384 ms over 64 steps = −1.319 ms/token = −4.05 %** (the bar was ≥ 0.3
ms/token off the step; this is 4.4x the bar). Per-rank medians, serial chain:

| rank | control | arm | Δ | MoE lap |
|---|---:|---:|---:|---:|
| 0 | 8.531 | **8.129** | −0.402 | 5.0 → 4.8 |
| 1 | 15.595 | **14.851** | −0.342 | |
| 2 | 21.626 | **20.612** | −0.270 | |
| 3 | 28.784 | **27.444** | −0.326 | |

The four ranks are serial (layer-split), so the ~0.33 ms a rank saves adds: 28 hyper blocks a
rank × 14.7 us a block = 0.41 ms predicted, 0.40 ms measured on rank 0. The host relay is
unchanged (3.80 → 3.82 ms/token).

Note on the control binary: it was built from `8eb0b97` before the kernel edit, so the harness's
tree-stamp guard had to be told `INFERNO_ALLOW_STALE=1` for that run only; the binary is that
tree's own build byte for byte.

## 4. Gates

| gate | result |
|---|---|
| prefill digest, 16,384 tokens (`INFERNO_DET_RUNS=2`) | **`0fbd2d6b82aea526`**, 0 of 248,320 logits differ, device top-1 279 — unchanged |
| 64-step decode argmax sequence, control vs arm (`INFERNO_DECODE_IDS=1`) | **identical**, 65 appended ids (`279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,198,248045,846,…`) — the arm's 7 bursts and the control's are the same line |
| byte-identity, split vs fused `ew_hyper_mix_bf16` | Zig test `the split decode block is bit-identical to the fused hyper-connection`, extended with the final-mixer (no injection) grid; both arms `expectEqualSlices(u8)` |
| byte-identity, every screening arm | 0 of 2560 `mixed` and 0 of 4 `injection` differ, in `hyper_decode_phases.cu` |
| `zig build test-attn-ew` | green |
| `tools/lane-gate.sh` (fast) | **passed** |

## 5. Left on the table (measured, not taken)

* **`model_inject` 3.6 us and `norm` 3.7 us a hyper block are launch latency**, not bandwidth
  (the bytes are 90 KB and 100 KB). 2 of the 4 launches per block; fusing them means a
  grid-wide barrier (cooperative launch) or a cross-module epilogue, and each is worth ~0.1 ms a
  token. Not taken: an architectural change for 0.3 % of the step.
* **The decode path's 6.55 MB matrices are read at 404-410 GB/s against a 435 GB/s floor** —
  14.7 us of the 36 us a block is left. The residual is two launch latencies plus the two phases'
  0.9-1.1 us of slack each.
* The next decode term is not hyper: the audit's top two are `gemv_nvfp4_f32_split_grouped`
  22.5 % and `gemv_q8_rows` 19.3 % of the sampled device time.

## 6. Files

* `core/src/kernels/elementwise.cu` — `ew_hyper_down_bf16` (one warp a block, `lowrank + streams`
  blocks, injection rows folded in) and `ew_hyper_up_bf16` (one column a warp, all streams in the
  warp, `Streams` template over 1/2/4/8, no shared memory).
* `core/src/kernels/elementwise.zig` — the grids (`hyper_up_warps = 4`, `hyper_warp = 32`),
  `hyperDownSharedBytes` 32 KiB → 4 KiB, `hyperUpSharedBytes` deleted, the final-mixer test arm.
* `tools/bench/hyper_decode_phases.cu` — the instrument: the 16-matrix cold loop, the read floor,
  the arms and their byte-identity checks.
* `host/src/bin/perfbench.rs` — `INFERNO_DECODE_IDS=1` prints the tail rank's appended ids, off
  by default, read once before the burst so the wall arm is untouched.
