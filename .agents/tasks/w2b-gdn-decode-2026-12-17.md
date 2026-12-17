# W2-B — the GDN decode path: `gdn_decode` one wave, prologue one launch

Lane slot-16, 2026-12-17, tree `3419c6c` (main HEAD) → `a69c3ea`, `377de39`.
Scope: the GDN decode (`recurrent_form`) kernels of the 1-token audit — `gdn_decode`
(K4's named defect), `model_gdn_prepare`, `model_gdn_decay`, `gdn_conv`, and the
`model_gdn_*` casts they read.

| | ms/token | t/s |
|---|---:|---:|
| recorded baseline on `3419c6c` (task brief, median 1,602.848 ms) | 25.045 | 39.93 |
| **this tree** (median **1,559.741 ms**, p10 1,558.744 / p90 1,568.299) | **24.371** | **41.03** |

Δ **−43.1 ms a 64-step burst = −0.674 ms/token (−2.69 %)**, +1.10 t/s. Not voided
(fingerprint held; 0 cold fetches a token on every timed rank). Per rank
6.618 / 12.137 / 17.001 / 22.650 ms/token against the control's
6.834 / 12.503 / 17.334 / 23.055; stage increments 6.618 / 5.519 / 4.864 / 5.649
against 6.834 / 5.669 / 4.831 / 5.721.

The control arm was run on `3419c6c` in this slot (`INFERNO_DECODE_IDS=1`, same
command) and **its own median is void** — `outcome=Void code=fingerprint-changed:
load_average.one 4.540 -> 4.020`, another lane busy on the box CPU. Its per-rank
bursts 6.834 / 12.503 / 17.334 / 23.055 ms/token reproduce the recorded baseline
6.84 / 12.51 / 17.36 / 23.09 to 0.15 %, so it is a valid control for the wall
(rule 16) and it is what the decode argmax ids are compared against.

---

## 1. The measurement: 48 blocks on 36 SMs, and a scalar copy loop

`tools/bench/gdn_decode_shape.cu` (new) times `gdn_decode` at the production
shape — 48 value heads × 128 × 128 fp32 state = **6.291 MB read + written** —
in the engine's own cold-state regime: 24 state copies rotated so a launch never
reads the copy the previous one left in L2 (the engine's own layer evicts it with
~118 MB of weight reads). Whole-box lock, 200 iterations, queue = event pair over
the whole loop ÷ N, bracket = median of 64 per-launch event pairs:

| arm | threads | shared | regs | blocks/SM | waves | queue µs | bracket µs | GB/s | vs floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ship` (shipped) | 1024 | 67,200 | 40 | **1** | **2** | 31.58 | 33.79 | 199.2 | 2.25× off |
| `vec` (shipped geometry, `float4` copy) | 1024 | 67,200 | 44 | 1 | 2 | 23.14 | 25.60 | 271.9 | 1.65× off |
| **`reg`** (state in registers) | **128** | **1,664** | 187 | **2** | **1** | **13.60** | **15.36** | **462.7** | **at the ceiling** |

The 448 GB/s byte floor is 14.0 µs, so `reg` is at the read ceiling of the card
and no longer has a leaf. The two mechanisms separate cleanly:

* **the wave** is the 64 KiB state tile in shared against the 100 KiB a
  multiprocessor offers — one block resident, so 48 heads are 36 then 12, a 1.5×
  parallel time whatever the block does. It cannot be fixed by splitting a head
  across two blocks: the gated norm sums the head's 128 value columns in one
  block, and that sum is the reduction whose order the digest fixes.
* **the copy loop** was a second, smaller term: the same geometry with the state
  moved by `float4` is 1.36× faster on its own, which is why the shipped 1024
  threads bought 223–330 GB/s at all — they exist only to move the state.

Prediction written before the arm (rule 14): *"ship 28.2 µs in the engine, ~14 µs
byte floor, one block a SM and two waves ⇒ 223 GB/s; reg one wave with three
blocks a SM ⇒ 2× the shipped rate at best, bar 1.4× = ≤ 20 µs; if it lands at
≤ 18 µs the wave was the term."* Landed at 13.6 µs (**2.32×**), which is the
byte floor — the wave plus the copy loop were the whole gap.

## 2. What landed, and the engine's own audit of it

Two commits, both bit-identical, both with a byte-for-byte test:

**(a) `a69c3ea` — `gdn_decode_reg_state`**: the same rule and the same gated norm
with the head's state in the registers of the thread that owns its value column,
128 threads a block, one block per value head, 1.7 KiB of shared, 187 registers,
**2 blocks a multiprocessor ⇒ 48 heads in one wave**. Launched by `gdn.zig`'s
`decodeEntry` for `v_head == head_dim_max` (the production 128 × 128); the shared
form stays in the cubin as the generic entry and as the form the arithmetic is
stated against.

**(b) `377de39` — `model_gdn_decode_prologue`**: the decode prologue's **five
launches become one** — the two `moe_convert_f32_rows` widens of the gate
projections, `gdn_conv`, `model_gdn_prepare` and `model_gdn_decay`. One block per
128-channel row of the conv (`2 * k_heads + v_heads` = 80 of them, which is
exactly one head of the prepare stage, since `conv_dim` is a whole number of
128-wide rows) plus one block for the beta/decay gates; 128 threads a block
(`prepare_threads_per_row`, so the l2 norm's four-warp butterfly and ascending
fold are unchanged); the gates are read as the **bf16** words the gates GEMV
wrote, because a bf16 → f32 widen is exact.

`INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=1 INFERNO_KERNEL_AUDIT_SKIP=4
perfbench --scenario decode --steps 16 --samples 6 --warmup 1` (rank 0 = 14
layers, 11 of them GDN):

| family | control `3419c6c` | this tree | Δ |
|---|---:|---:|---:|
| launches recorded | 475 | **431** | **−44** |
| sampled device time | 7.8125 ms | **7.5603 ms** | −0.252 |
| `gdn_decode` → `gdn_decode_reg_state` | 11 × 28.2 µs = 0.3105 | 11 × **15.6 µs** = **0.1712** | **−0.139** |
| `model_gdn_prepare` + `model_gdn_decay` + `gdn_conv` | 0.0402 + 0.0404 + 0.0398 | — | −0.120 |
| `moe_convert_f32_rows` (22 of its 37 were the a/b widens) | 37 × 4.1 µs = 0.1504 | 15 × 4.1 µs = 0.0609 | −0.090 |
| `model_gdn_decode_prologue` | — | 11 × **3.6 µs** = 0.0399 | +0.040 |

The prologue is now **one launch at the audit's 3.6 µs event floor**, and
`gdn_decode` is 15.6 µs of which ~2 µs is that same bracket (13.6 µs device,
462.7 GB/s). The family table's −0.25 ms on rank 0 is the −0.674 ms/token step:
each of the four ranks carries the same 36/11 multiple of the same kernels.

## 3. Gates

| gate | result |
|---|---|
| prefill digest (`INFERNO_SHARD_LOAD=1 INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release --test real_determinism -- --nocapture`) | **`0fbd2d6b82aea526` ×2**, 0 of 248,320 logits differ, 69.3 / 46.2 s |
| 64-step decode argmax ids vs the `3419c6c` control (`INFERNO_DECODE_IDS=1`, 7 bursts each) | **ids 0..63 identical**, every burst on both trees; the 65th alternates 198 / 248046 on this tree (198 only on the control), which is the documented alternation and is excluded |
| `gdn.zig` `gdn_decode and gdn_decode_reg_state agree byte for byte` (16 key heads × 48 value heads × 128 × 128) | **0 of 6,144 output bits, 0 of 786,432 state bits** differ |
| `glue.zig` `the decode prologue agrees with the three separate launches byte for byte` (same geometry) | conv history 0/122,880, conv output 0/20,480, query 0/8,192, key 0/8,192, value 0/24,576, beta 0/192, decay 0/192 bytes differ |
| `zig build test-gpu-support` (guard bands off) | passed |
| `tools/lane-gate.sh` (fast, under the whole-box lock) | **passed** |

Bit-identity is by construction and then checked: one thread still owns one value
column and walks `dim` ascending for the same `decayed = state * step_decay` and
the same three chains; the norm's row group is still four warps and `gdn_row_fold`
pairs those four partials exactly as it paired the shipped block's (its warps
4..31 held zeros); the fused prologue keeps the conv's ascending four-tap window,
SiLU and bf16 round, and the prepare stage's per-warp butterfly with thread 0
summing the four partials in ascending order.

## 4. What is left in this family, priced

| item | rank-0 audit | per 48 layers | leaf |
|---|---:|---:|---|
| `gemv_bf16_rows` (GDN 48-wide a/b gates, one launch for both) | 11 × 9.9 µs = 0.1089 | **0.36 ms/token** | 491 KB a launch at **~50 GB/s** (floor 1.1 µs), grid **3** — three of 36 SMs. Not in this lane's budget; it is the next swing in the family (same disease K4 fixed on the router GEMM, but the row group's lanes fix the reduction order, so it owes a bit-identity test of its own) |
| `model_cast_f32_bf16` (23 × 3.1 µs) | 0.0722 | 0.24 | only 14 are the per-layer stream cast, which is not GDN's |
| `gdn_decode_reg_state` residual | 15.6 µs at 462.7 GB/s | — | **none bit-identical**: the 6.29 MB state is the traffic and the card's read ceiling is reached. Halving it is a bf16 state — an arithmetic change, so a KLD arm (rule 20), not this lane |
| the prologue residual | 3.6 µs = the event floor | — | launch count is now 1 |

## 5. Provenance

| item | command | result |
|---|---|---|
| shape bench | `nvcc -gencode arch=compute_120a,code=sm_120a -O3 -Xptxas -v -o /tmp/gdn_decode_shape tools/bench/gdn_decode_shape.cu` then `tools/gpu-lock.sh /tmp/gdn_decode_shape 200` | table §1 (`reg` 187 regs, 0 spill; `ship` 40) |
| audit, control | `INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=1 INFERNO_KERNEL_AUDIT_SKIP=4 perfbench --scenario decode --steps 16 --samples 6 --warmup 1` on `3419c6c` | 475 launches, 7.8125 ms |
| audit, this tree | same on `377de39` | 431 launches, 7.5603 ms |
| wall | `tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0,1,2,3 INFERNO_MODEL_DIR=… INFERNO_SHARD_LOAD=1 [INFERNO_DECODE_IDS=1] perfbench --scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1` | 1,559.741 ms / 24.371 ms/token / 41.03 t/s (control 1,602.848 recorded, 6.834/12.503/17.334/23.055 reproduced, own median void) |
| digest | `INFERNO_SHARD_LOAD=1 INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release --test real_determinism -- --nocapture` | `0fbd2d6b82aea526` ×2, 0 of 248,320 differ |
| byte identity | `zig build test-gpu-support` | both new cases, 0 bytes differ |
| fast gate | `tools/lane-gate.sh` | passed |
