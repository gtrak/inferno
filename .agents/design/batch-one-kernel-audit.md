# I-065 audit table — every token-gridded launch at ONE token (Qwen3.8-Flash-Next, 48 layers)

Instrument: `core/src/hw/kernel_audit.zig` (kept in the tree, `INFERNO_KERNEL_AUDIT=1`),
a device-event pair around every `kernel.Function.launch` while a forward is in flight;
`exec.Model.forward` dumps the first one-token forward and switches the recorder off.
Source data: one `perfbench --scenario decode --samples 6 --vram-cap-gib 15.9` run on
`gary-agents`, clocks sm 375-495 MHz / mem 405 MHz idle before the run, 4111 launches
recorded, 0 dropped. `ms` is the sum over the whole 48-layer step; `each` is per launch.
Event recording inflates absolute times slightly, so the RANK and the ratio to the
roofline are the numbers to trust, not the total.

Roofline: 427 GB/s (measured, THEORY.md). GPU execution in the step is ~85 ms of 186 ms.

| kernel | grid at 1 token | blocks | bytes/block | each | step ms | bytes/block/ms | verdict |
|---|---|---:|---:|---:|---:|---:|---|
| moe_dense_f32_gemm (shared gate 640 cols) | 10x1 | 10 | 327 KB | 177 us | 17.0 | 1.9 GB/s | **split — FIXED** |
| moe_dense_f32_gemm (router, 512 experts) | 8x1 | 8 | 327 KB | 153 us | 7.4 | 2.1 GB/s | **split — FIXED** |
| moe_dense_f32_gemm (shared down 2560 cols) | 40x1 | 40 | 82 KB | 78 us | 3.8 | 1.1 GB/s | **split — FIXED** |
| gemv_nvfp4_f32 (expert gate_up 640x2560) | 20x1 | 20 | 45 KB | 15.4 us | 14.7 | 2.9 GB/s | needs split: rows_per_block 32 -> 20 blocks |
| gemv_nvfp4_f32 (expert down 2560x320) | 80x1 | 80 | 5.8 KB | 11.4 us | 5.5 | 0.5 GB/s | launch-latency bound (30 launches/layer) |
| moe_router_topk | 1x1 | 1 | ~2 KB | 131 us | 6.3 | - | **one block — worst of the class left** |
| gemv_bf16 (in_proj_qkv, n=10240) | 320x1 | 320 | 164 KB | 117 us | 4.2 | 1.4 GB/s | fine for 320 blocks; 36 launches |
| ple_project_bf16 | 32x1 | 32 | - | 6.9 us | 4.0 | - | fine: 12 launches/layer, launch bound |
| moe_silu_mul | 3x1 | 3 | 1.3 KB | 7.1 us | 3.7 | - | launch-latency bound (11/layer) |
| gemv_bf16 (lm_head, n=248320) | 7760x1 | 7760 | 32 KB | 2700 us | 2.7 | 470 GB/s | **at/over roofline** |
| ew_hyper_down_bf16 (split, 320 rows) | 40x1 | 40 | 82 KB | 25.4 us | 2.5 | 3.2 GB/s | fine after I-063 (was 1 block) |
| ew_hyper_combine_bf16 | 1x1 | 1 | 100 KB | 23.9 us | 2.3 | 4.2 GB/s | one block; 3.45 ms with norm below |
| ew_hyper_up_bf16 (split, 10240 rows) | 1280x1 | 1280 | 82 KB | 19.9 us | 1.9 | 4.1 GB/s | fine after I-063 |
| ew_hyper_norm_bf16 | 1x1 | 1 | 60 KB | 11.7 us | 1.1 | 5.1 GB/s | one block, 4 serial group reductions |
| indexer_project | 1x5 | 5 | 1.2 MB | 94.2 us | 1.1 | 12.7 GB/s | 5 blocks; 12 layers only |
| gdn_decode | 48x1 | 48 | 2.4 MB | 27.0 us | 1.0 | 89 GB/s | out of scope (roofline, I-009/I-063) |
| gemv_bf16 (in_proj_z, n=6144) | 192x1 | 192 | - | 73 us | 2.6 | - | fine |
| model_moe_combine | 1x1 | 1 | 20 KB | 11.4 us | 0.5 | 1.8 GB/s | one block, 48 launches, small |
| model_inject / record_finite / gdn_prepare | 40x1/80x1 | 40/80 | 100 KB | 3.5 us | 0.6 | - | launch-latency bound |
| attn_prefill (indexed, decode uses prefill) | 6x1 | 6 | 0.7 MB | 19.4 us | 0.2 | 36 GB/s | fine |
| moe_convert_f32 / cast / gather / rmsnorm / rope | flat | 1..970 | < 4 KB | 1.6-3.7 us | 1.1 | - | launch-latency bound; nothing to split |
| ple_gate, ple_norm_conv | 1x1 | 1 | 1.7 KB | 18/16 us | 0.03 | - | one block, 1 launch for the step |

## What changed
`moe_dense_f32_gemm` (exact f32 FFMA over bf16) tiled 64 rows, so at one token 63 of
its 64 tile rows were padding it multiplied anyway, on 8-40 blocks. `moe_dense_f32_gemm_row`
gives each output column one thread and keeps the fused kernel's per-output accumulation
order, so every column is byte-identical (pinned by a 4-shape test) and only the block
count changes. Gate: `tokens == 1` at the three decode call sites (router logits, shared
gate/up, shared down), so a prefill chunk of 448 can never reach it.

Measured: 28.1 ms -> 10.0 ms of GPU per step (gate 177 -> 66 us, router 153 -> 41 us,
down 78 -> 37 us); decode median 186.6 -> 179.7 ms/token (p10 177.9, p90 181.3), while the
fetch's exposed span moved the *wrong* way in the same run (70.0 -> 79.3 ms), so the gain
is not the fetch.

## Update (lane Y, 2026-12-02): block count was NOT the limiter — memory-level parallelism is

| item | before | after | verdict |
|---|---:|---:|---|
| `moe_router_topk` (threaded, order-preserving tie rule) | 130.6 us | **7.8 us** | **16.8x** — 6.27 -> 0.37 ms/step, ids and order bit-identical |
| `gemv_nvfp4_f32` gate/up, 20 -> 80 blocks | 16.8 us | 15.3 us | 8 % only |
| `gemv_nvfp4_f32` down, 80 -> 320 blocks | 12.8 us | 12.4 us | 3 % only |

**4x the blocks bought 8 %, and 4x again bought 0 %.** The limiter is per-lane memory parallelism: the f32 slab GEMV's k-loop is
**10 dependent DRAM round-trips deep** at k=2560 (one 16 B weight load per lane, consumed before the next issues), and 160 warps
keep only **~80 KB in flight** against the ~256 KB a 427 GB/s roofline needs. The control is in the same file: `gemv_bf16`
reaches **447 GB/s** with the same one-load-per-iteration shape and **2,560 warps**.

So the next mechanism for this kernel is a **prefetch-unroll of the `unit` loop** (load 2–4 units ahead, apply in the same
ascending order => still bit-identical), bounded by the kernel's ~8.5 us launch floor (`moe_silu_mul` shows it).

Also recorded: the slab GEMV is a **one-row product at every `tokens`** — the caller loops tokens and passes a single row view
(`exec.zig:3400`) — so the `tokens == 1` gate on the split is a scope choice, not a bit-identity requirement, and prefill can
have the same 8 % if a measurement shows it does not regress the 448-token chunk.

## Stage 42: the f32 slab GEMV is not cheaply addressable — three mechanisms refuted

| mechanism | result | evidence |
|---|---|---|
| block count (20 → 80 → 320) | **8 %, then 0 %** | audit `each` µs |
| prefetch-unroll (5 units/lane) | **+2.1 µs SLOWER**, reverted | paired cubin A/B |
| vector activation loads (32 `LDG.E` → 9 `LDG.E.128`) | **−0.6 % / +0.0 %**, reverted | paired interleaved A/B, 400 launches/shape, **cold weight copies**; in-situ audit inside the spread |

The SASS premise was real: the committed kernel issues 32 scalar 4-byte activation loads per unit against one 16-byte weight
load, and the vectorised candidate was byte-identical (same 34 FFMAs, same 40 registers, no spill). It simply does not help:
with a measured **3.78 µs empty-launch floor** and ~11.6 µs of memory time that none of the three mechanisms moved, the
remaining cost is not addressable by scheduling or grid shape.

**The methodology trap worth keeping:** the first A/B showed a **19–22 % "win"** because both variants read the *same* weight
copy back to back, so the second launch hit **L2**. Cold weight copies removed it entirely. Rule: **any A/B on a bandwidth-bound
kernel must interleave the variants and use cold weight copies**, or the measurement is of the cache and not of the kernel. An
unpaired single-run audit would have shipped it as a ~3 ms/step win.

Verdict: this kernel is done. Do not spend further lanes on it.

## Stage 43: hyper combine and norm split — and the batch-1 class is CLOSED

| kernel | grid @1 token | each before → after | step before → after |
|---|---|---|---:|
| `ew_hyper_norm_bf16` | 1x1 → 4x1 | 11.6 → **4.0 / 4.1 µs** | 1.120 → 0.389 / 0.400 ms |
| `ew_hyper_combine_bf16` | 1x1 → 10x1 | 24.0 → **15.9 / 15.8 µs** | 2.323 → 1.541 / 1.536 ms |
| **hyper family (4 launches)** | | | **7.83 → 6.32 / 6.33 ms** |

Both splits keep the *exact* summation: the norm's four streams were independent and ran serially in one block (each block now
keeps the same 256 threads, the same `i += 256` indices and the same `ew_block_sum` tree), and the combine's injection cannot be
divided without reordering its 320-term lane accumulation — so block `b < streams` gives stream `b` to warp 0, which walks the
same indices and the same `ew_warp_sum` tree as the fused block's warp `b`.

Controls, stated honestly: the **whole-step GPU sum is not a control** (66.61 before vs 65.76 / 67.71 after — a 1.95 ms spread
over a 1.50 ms gain), and decode wall medians (171.87 → 172.83 / 172.75 ms) are **not evidence** against the ±10 ms fetch spread.
The causal numbers are the per-launch `each` µs. Residual: ~12 µs of sequential lane chain per injection stream (what the order
forbids splitting) and the norm at the ~3.5–4 µs launch floor.

### Class closed
| kernel | outcome |
|---|---|
| `moe_dense_f32_gemm` (3 launches) | split: 28.1 → **10.0 ms** |
| `moe_router_topk` | threaded around its order: 6.27 → **0.37 ms** (16.8×) |
| hyper family | split: 7.83 → **6.32 ms** |
| `gemv_nvfp4_f32` | **retired** — block count (8 %, then 0 %), prefetch-unroll (+2.1 µs), vector loads (−0.6 %) all refuted against a 3.78 µs launch floor |
| `gemv_bf16` in_proj, `lm_head` | already at the roofline / fine |

**Next target is not a kernel**: prefill moves 57.7 MB/token of expert traffic at only **2.01 GB/s**, against decode's **6.85 GB/s**
on the same link. That is an unsaturated transport, not an instruction bound — the first thing in the campaign since stage 35
that is a *link* problem rather than a kernel problem.
