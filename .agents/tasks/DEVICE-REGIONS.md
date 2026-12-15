# Where the device time goes, per rank, by region — and it sums

2026-12-14, shipped tree `fa4a563` (fp4x2 default, KLD 0.05490). Instrumentation only: **no engine
change, no split change, arithmetic untouched.** One arm, one recorded forward, all four ranks,
`dropped=0 untimed=0`.

**The 57 % was an interval-nesting error, and the table below is the settlement of it.** Rank 0's
device is 5,879 ms; its *moe kernels* are 1,017 ms and its *attention* is 379 ms — not 1,483. The
1,483 was a quarter of the cluster-wide Σ device, charged against rank 0's device clock. Nothing on
this rank was ever unattributed: 98.5 % of rank 0's device-busy time is inside a kernel with a
name, and the 1.5 % that is not is copies and inter-kernel waterfall, both of which the harness
already measures separately.

---

## 0. The two arms, and why one of them is not this engine's forward

| arm | env difference | wall | rank 0 cold fetches | verdict |
|---|---|---:|---:|---|
| shipped control (`/tmp/longwall-moe-ship-fp4x2.log`) | — | **8,530.377 ms** | 36 | the reference |
| `longwall-regions` | `INFERNO_MICRO_BATCH` **unset** | 18,815.4 ms | 2,396 | **a different engine shape — not an instrument cost** |
| **`longwall-regions2`** (the table below) | `INFERNO_MICRO_BATCH=4096` | **8,534.965 ms** (p10 8,533.632 / p90 8,563.738) | 36 | **+0.05 % of the control; the instrument is free** |

`INFERNO_MICRO_BATCH` is not a walk-length knob, it is a **residency** knob: the forward arena is
sized by the walk (7,469,625,344 B at a 4,096 walk, **12,380,991,488 B** at 16,384), and the expert
pool is the residual claimant of what is left (`loaded: split: … the pool asks for N slabs`). Unset,
rank 0's pool falls **3,177 → 1,404 slabs**, the tier's miss rate goes 3.0 % → 270.8 %, and the
forward pays 2,396 cold fetches at 6.6 GB/s instead of 36 — **+10,285 ms of wall for one unset
variable.** The two arms are otherwise byte-identical: same arena plan, same split, same ids, and
the *device-busy* time is unchanged (NVML 5.948 s vs 5.8777 s recorded). Anything measured on the
18,815 ms arm describes a 4 GB-smaller pool, not a slower kernel.

### What the instrument costs, and what it syncs (asked, and answered)

Recovery of the parent's two questions, against the source rather than against the wall:

- **Per launch the instrument takes no lock and no synchronisation.** `beginLaunch` records a start
  event, `endLaunch` records an end event (`core/src/hw/kernel_family.zig:recordStart`,
  `:endLaunch`); both are `cuEventRecord` on the launch's own stream, i.e. *enqueued*, not waited.
- **The only synchronisation is `readPending` (`:readPending`)**, one `cuEventSynchronize` per
  recorded launch, and it runs inside `endForward` **after the forward's last launch has been
  issued** — it drains the device once, on the one recorded forward, never inside the per-launch
  path. That is why the recorded forward's own wall is longer than its neighbours and why the
  median is not touched: `recorded_forward=91`, and `Table.ready` stops recording after it.
- **Measured, not argued: 8,534.965 against 8,530.377 = +4.6 ms, +0.05 %.** The device-busy figure
  reproduces too (5.880 s against the recorded 5.8777 s). The instrument is inside the ±1 % band
  and the 18,815 ms arm's cause is named above in one variable.

The one real cost is *inflation of Σ*, stated in §3: each event pair adds ~1–2 µs of device time to
the kernel it brackets, so a kernel sum over 7,932 launches reads high by up to ~16 ms (0.3 %).

---

## 1. The table

Arm: chunk 16,384 / walk 4,096 / context 262,144 / past 49,152 / split `17/11/9/11` / `mass`,
6 samples + 12 warm-ups, `INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=90`.
Device ms are **event-pair kernel time inside the one recorded forward (#91, 16,384 tokens, 4
slices)**, aggregated by the kernel's own name and filed under the phase that launched it.

Shapes: rank 0 = 17 layers (13 linear + 4 indexed) · rank 1 = 11 (8+3) · rank 2 = 9 (7+2) ·
rank 3 = 11 (8+3). Launches a rank: 7,932 / 7,905 / 7,112 / 7,348 (Σ 30,297).

### The per-rank columns (device ms)

| region | kernels (and the names inside) | r0 | r1 | r2 | r3 | Σ | % of Σ |
|---|---|---:|---:|---:|---:|---:|---:|
| **GDN — projections** | `gemv_q8_rows_mma32_staged`, `gemv_q8_quantize_rows_bf16`, `gemv_bf16_rows_tiled`, `model_cast_f32_bf16`, `moe_convert_f32_rows` | 779.7 | 456.1 | 421.7 | 473.8 | **2,131.3** | 13.5 % |
| **GDN — scan** | `gdn_prefill` (UT transform, chunk 64) | 579.0 | 339.7 | 308.2 | 351.1 | **1,578.0** | 10.0 % |
| GDN — conv/prepare | `gdn_conv`, `model_gdn_prepare`, `model_gdn_decay` | 91.7 | 54.9 | 49.1 | 56.0 | 251.6 | 1.6 % |
| GDN — gate+norm | `gdn_gate_norm` | 32.1 | 19.1 | 17.2 | 19.5 | 87.9 | 0.6 % |
| **GDN, whole family** | | **1,482.5** | **869.8** | **796.2** | **900.4** | **4,058.9** | **25.8 %** |
| **hyper read** | `ew_hyper_mma_bf16` (+4 `model_cast` on r3) | 1,044.8 | 651.7 | 550.2 | 697.3 | **2,944.1** | 18.7 % |
| **MoE routed — gate+up** | `moe_grouped_gemm_inplace_pair` (fp4x2 `OMMA.SF`) | 416.5 | 349.5 | 322.4 | 339.0 | **1,427.4** | 9.1 % |
| **MoE routed — down** | `moe_grouped_gemm_inplace` | 195.7 | 144.9 | 127.0 | 143.4 | **611.1** | 3.9 % |
| MoE routed — quantise | `moe_quantize_gathered_f32` (per *gathered* row, 10× a token) | 98.8 | 80.2 | 70.3 | 77.4 | 326.7 | 2.1 % |
| MoE routed — combine | `model_moe_combine` | 80.2 | 51.6 | 42.3 | 51.7 | 225.8 | 1.4 % |
| **MoE routed, family** | | **791.2** | **626.3** | **562.0** | **611.6** | **2,591.0** | **16.4 %** |
| **indexer** | `indexer_block_scores` (dominant), `indexer_project_tiled`, `indexer_group_topk`, `indexer_expand` | 740.8 | 532.1 | 367.7 | 549.1 | **2,189.7** | 13.9 % |
| **dense projections (qkv/o)** | `gemv_q8_rows_mma32_staged_f32x`, `gemv_q8_quantize_rows_f32`, `ew_rmsnorm_grouped`, `rope_apply_rotary`, `model_sigmoid_mul` | 406.5 | 299.5 | 203.7 | 304.0 | **1,213.7** | 7.7 % |
| **QSA attention** | `attn_prefill_rows` (one block per row × kv head) | 379.3 | 274.3 | 188.8 | 283.0 | **1,125.4** | 7.1 % |
| **PLE** | `ple_project_bf16_tiled` 559.2 of 578.8, then `ple_gate`, `ple_conv_apply`, `ple_norm_conv`, `ple_cast_rows`, `ple_conv_state` | 578.8 | — | — | — | **578.8** | 3.7 % |
| hyper write | `model_inject`, `model_record_finite` | 144.2 | 93.1 | 76.3 | 93.2 | 406.8 | 2.6 % |
| shared expert | `gemv_q8_rows_mma32_staged_f32x`, `gemv_q8_quantize_rows_f32`, `moe_silu_mul` | 113.3 | 83.1 | 60.3 | 73.0 | 329.7 | 2.1 % |
| MoE router | `moe_dense_f32_gemm`, `moe_router_topk` | 109.2 | 68.4 | 57.4 | 70.1 | 305.2 | 1.9 % |
| head / logits | `gemv_q8_rows_tiled_f32` 20.1, `ew_argmax` 0.3 (rank 3 only) | — | — | — | 20.4 | 20.4 | 0.1 % |
| embeddings / inputs | `moe_convert_f32_rows` on rank 0; the PLE embedding gather itself is a host copy | 2.8 | — | — | — | 2.8 | 0.0 % |
| **Σ kernels (event pairs)** | | **5,793.4** | **3,498.2** | **2,862.6** | **3,602.1** | **15,756.3** | 100 % |
| **copies + inter-kernel waterfall (remainder, §3)** | hop residual copy 94.0–94.1 on r1–r3, launch tails, event inflation | **47.7** | **122.8** | **104.3** | **68.2** | **343.0** | 2.1 % |
| **= device-busy window** | `compute` + `hop move` | **5,841.1** | **3,621.0** | **2,966.9** | **3,670.3** | **16,099.3** | |
| class device share (of 16,099.3) | | 36.3 % | 22.5 % | 18.4 % | 22.8 % | | |

The rows sum to the family footer **exactly** on every rank (no `name=other` overflow: name sums
5,793.36 / 3,498.23 / 2,862.61 / 3,602.13 against footers 5,793.36 / 3,498.23 / 2,862.61 /
3,602.13). Every launch of the recorded forward is in a named row.

### Registers, shared memory, occupancy of the rows that decide a target

**CORRECTED 2026-12-14: this table's occupancy column was not measured and two of its rows are wrong, and
`gdn_prefill`'s shared-memory figure (42,816 B) is wrong everywhere it appears - the launcher passes
`prefillSharedBytes(shape)`, which is 100,608 B at the production shape, and the driver agrees.**
The cells were computed as `floor(102,400 / (static+dynamic))` capped by
`floor(65,536 / (regs x threads))` from `ptxas` plus *this table's own guess at each launcher's dynamic
request*, not from the driver. Querying `cuOccupancyMaxActiveBlocksPerMultiprocessor` on the shipped cubins at
the launchers' real block sizes and real dynamic-smem requests (`tools/bench/occupancy_probe.cu`, which carries each row's launch site) gives this:

| region | kernel | regs | smem B (static + dynamic) | threads | **blocks/SM this table claimed** | **blocks/SM measured** | warps of 48 |
|---|---|---:|---:|---:|---:|---:|---:|
| MoE gate+up | `moe_grouped_gemm_inplace_pair` | 168 | 13,824 + **0** | **64** | 1 (smem: 58,880) | **6 (regs)** | 12 |
| MoE down | `moe_grouped_gemm_inplace` | 79 | 6,912 + **0** | **64** | 1 (smem) | **12** | 24 |
| GDN — projections | `gemv_q8_rows_mma32_staged` | 72 | 5,376 + 0 | 128 | 7 (regs) | 7 (regs) | 28 |
| hyper read | `ew_hyper_mma_bf16` | 124 | 0 + 48,384 | 256 | 2 (regs) | 2 (regs) | 16 |
| **GDN — scan** | **`gdn_prefill`** | **127** | 0 + **100,608** | **512** | **1** | **1 (smem and regs)** | **16** |
| QSA attention | `attn_prefill_rows` | 108 | 46,720 + 0 | 256 | 2 (smem) | 2 (smem) | 16 |

The rows that were right are the ones whose dynamic request happened to be zero. The two that were
wrong are the MoE pair and the MoE down stage, and both were wrong the same way: **`dequant_shared_bytes`
(45,056 B) is the dequant-HMMA rung's carve, and neither fp4x2 kernel requests any dynamic shared memory at
all.** `moe_grouped_gemm_inplace_pair` is declared `__launch_bounds__(inplace_threads)` with
`inplace_threads = inplace_m_tiles * warp_size = 64` (`core/src/kernels/moe.cu:1506`, `moe.zig:107`), and
`moe.zig:2104` launches it with `.src = 0`. So it is 13,824 B, 64 threads and **six** resident blocks -
reg-bound at 168 registers, not smem-bound at 58,880 B - and the MoE family was never in the one-block regime.

The consequence for anything built on this table: **the "three largest regions are in the one-block regime, 60.9 %
of device time between them" reading is withdrawn.** Of the three heaviest rows, only `gdn_prefill` is at one
block/SM. `gemv_q8_rows_mma32_staged` (GDN projections, 13.5 %) is at 7 blocks and 28 warps - it has no
occupancy constraint to apply - and the MoE pair (9.1 %) is at 6 blocks and 12 warps. `ew_hyper_mma_bf16`'s 2
blocks/SM is real and is already rule 37's condition satisfied.

`NIGHT-LEDGER.md:753`'s "168 regs, 0 spills, 13,824 B (2 blocks a SM = 27,648 B, rule 37 clear)" is the smem
side of the condition and reads as though two blocks were the achieved figure; the measured figure is six. It is
not edited here because that file carries another lane's uncommitted work.

Original cells, kept so the error is legible. **The `blocks/SM` and `smem` columns below are superseded by the
measured table above** for the MoE pair and the MoE down stage (13,824 + 0 B at 64 threads = 6 blocks, and
6,912 + 0 B at 64 threads = 12 blocks); the other rows reproduce.

`ptxas -v` at the build's own flags (`-arch=sm_120a --cubin -O3 -lineinfo`), cross-checked against
the launcher's block size and dynamic-smem request. `blocks/SM = floor(102,400 / (static+dynamic))`
capped by `floor(65,536 / (regs × threads))`, on this part's 102,400 B smem and 65,536 reg file.

| region | kernel | regs | smem B (static + dynamic) | threads | **blocks/SM** | warps of 48 |
|---|---|---:|---:|---:|---:|---:|
| GDN — projections | `gemv_q8_rows_mma32_staged` | 72 | 5,376 + dyn | 128 | 7 (regs) | 28 |
| GDN — scan | **`gdn_prefill`** | **127** | 0 + **100,608** | **512** | **1 (smem and regs: 65,024 of 65,536)** | **16** |
| GDN — conv | `gdn_conv` | 37 | 1,408 | 32 × 8 = 256 | 6 (regs) | 48* |
| hyper read | `ew_hyper_mma_bf16` | 124 | 0 | 256 (`__launch_bounds__(256,2)`) | **2 (regs)** | 16 |
| MoE gate+up | `moe_grouped_gemm_inplace_pair` | **168** | 13,824 + 45,056 | 128 | **1 (smem: 58,880)** | 4 |
| MoE down | `moe_grouped_gemm_inplace` | 79 | 6,912 + 45,056 | 128 | 1 (smem) | 4 |
| routed quantise | `moe_quantize_gathered_f32` | 60 | 0 | 128 | 8 (regs) | 32 |
| indexer scores | `indexer_block_scores` | 47 | 0 | 128 | 10 (regs) | 40 |
| indexer project | `indexer_project_tiled` | 92 | 0 | 128 | 5 (regs) | 20 |
| QSA attention | `attn_prefill_rows` | 108 | 46,720 | 256 | **2 (smem)** | 16 |
| qkv/o projections | `gemv_q8_rows_mma32_staged_f32x` | 72 | 5,376 + dyn | 128 | 7 (regs) | 28 |
| PLE | `ple_project_bf16_tiled` | 40 | 0 | 256 | 6 (regs) | 48 |
| router | `moe_dense_f32_gemm` | 64 | 8,704 | 256 | 4 (smem 11 / regs 4) | 32 |
| shared expert | `gemv_q8_rows_mma32_staged_f32x` | 72 | 5,376 + dyn | 128 | 7 (regs) | 28 |
| head | `gemv_q8_rows_tiled_f32` | 148 | 64 | 128 | 3 (regs) | 12 |

\* `gdn_conv`'s block is `(32, tile=8)`, so 256 threads and the *tile* is the parallel dimension.
Two cells in the table above contradicted what the ledger records, and **the correction is that the ledger was
right and this table was wrong** (measured 2026-12-14, the corrected table is at the top of this section): the
fp4x2 MoE pair does compile to 168 regs and 13,824 B static, but the `dequant_shared_bytes` carve belongs to the
**dequant-HMMA** rung and the pair never asks for it, so the pair is **six resident blocks at 64 threads**, not
one. The MoE family is not in the one-block regime. `gdn_prefill` is: **one 512-thread block a SM on both of
rule 37's counts** - 100,608 B of dynamic shared against 51,200 for two blocks, and 127 regs x 512 threads =
65,024 of the 65,536-byte file. It is an FFMA/reduction kernel (rule 37's other class), so 16 warps is a
statement about ILP, not about the tensor pipe, and `tools/bench/gdn_prefill_shape.cu` now prices the one-block
regime directly: removing the 33,792 B staged key tile and halving the block reaches 2 blocks/SM and is
**+113.3 % slower, byte-identical** - the tile is what the dot stage buys, and the register ceiling for two
blocks (128 regs at 256 threads) does not fit the tile plus the 64-entry per-thread dot array.

---

## 2. Reading the shares

- **Rank 0 is the device-heaviest rank, not rank 3.** Rank 0's device is busy 5,880 of its
  5,912 ms forward (**99.5 %**, NVML `gpu_busy_seconds` 5.880 s, independent of the event table);
  rank 3's device window is **3,670 ms** of an 8,507 ms forward (43.1 %). Rank 3's forward is the
  wall because it accumulates **4,837 ms of hop wait**, not because it computes more. The premise
  that "rank 3's device work is ~8.4 s against rank 0's 5.9 s" is the same nesting error as the
  57 %: 8.4 s is rank 3's *forward*, and 4.8 s of it is parked waiting for its upstream.
  Consequence for the re-derivation that comes next: **per-rank device time is a balance target,
  and on this measurement it is 5,841 / 3,621 / 2,967 / 3,670 ms — rank 0 is 1.6× rank 1.**
- **No family is a monolith.** The largest single *kernel* share of rank 0 is `ew_hyper_mma_bf16`
  at **18.0 %**, and it is one kernel in one family; the largest *family* is GDN at 25.6 %, and it
  is four different kinds of work, of which the scan (`gdn_prefill`) is 39 %.
- **Four families are within 12 points of each other on the max rank** (GDN 25.6 %, hyper read
  18.0 %, routed 13.7 %, indexer 12.8 %), as the moe reconciliation said. There is no
  order-of-magnitude term; the choice of next kernel is therefore made by *ratio against basalt*,
  not by size alone.

---

## 3. The remainder row, and exactly what the event pairs can contain

**The remainder is 2.1 % of cluster device and it is fully accounted** — it is not unmeasured
kernels:

| term | r0 | r1 | r2 | r3 | source |
|---|---:|---:|---:|---:|---|
| hop residual copy (160 MiB/boundary, peer→local) | 0.0 | **94.1** | **94.0** | **94.0** | harness `hop (move …)`, a copy, no kernel |
| inter-kernel waterfall + copies on the compute stream + event inflation | 47.7 | 28.7 | 10.3 | −25.8 | derived: `compute + hop move − Σ kernels` |
| **remainder** | **47.7** | **122.8** | **104.3** | **68.2** | |

What the nesting allows, stated as the bounds it imposes:

1. **Inside** the sum: every kernel launch on a non-null stream, attributed to the phase last named
   by `exec.zig` at the seam the phase begins. Coverage is 100 % of issued launches
   (`issued=7,932 dropped=0 untimed=0`).
2. **Outside** the sum, by construction: `cuMemcpyAsync` traffic — the peer hop (94 ms), the tier's
   expert fetch, the H2D of PLE rows and token ids, the route readback D2H. The tier's fetch is
   measured separately and is **overlapped** (rank 0 19.1 ms of span, **0.0 ms exposed**; rank 1
   103.8 / 0.0; rank 3 46.6 / 0.2), so it is neither in Σ nor in device-busy on the compute chain.
3. **Reads high**: the pairs cost 1–2 µs each, so Σ is inflated by ≤16 ms on rank 0 (0.3 %) and the
   remainder is correspondingly *understated*. On rank 3 the inflation exceeds the waterfall,
   which is why that cell is negative (−25.8 ms).
4. **Cannot** contain the host's own time: the 3,208 / 4,612 / 4,837 ms of hop wait on ranks 1–3
   and the 3,337 ms route readback on rank 0 are host parking, not device work — they are the
   *absence* of queued work and are why the device-busy window is smaller than the forward.

So the answer to "what can the remainder be": **copies on the compute stream, the peer residual
copy, launch tails, and the instrument's own event cost — in that order, with nothing left over.**
There is no fourth, unnamed consumer of rank 0's device time.

---

## 4. The largest region, against basalt

**GDN: 4,058.9 ms of 15,756.3 = 25.8 % of cluster device; 1,482.5 ms on rank 0 = 25.6 % of its own
device time, the largest family on the max rank.**

The peer engine's per-family device table for this same model at this same chunk is on record
(`compute-gap.md`, from their `--prefill-profile`: their CUDA1 card = layers 35–47, 12 × 16,384-token
chunks, divided out per chunk). Ours is this arm's rank 3 — layers 37–47, 11 layers, same chunk:

| family | ours, rank 3 (11 layers) | ours / layer | theirs (12 layers) | theirs / layer | ratio |
|---|---:|---:|---:|---:|---:|
| **GDN** | **900.4 ms** | **81.86** | **417** | **34.75** | **2.36×** |
| hyper read | 697.3 | 63.4 | 166 | 13.83 | **4.58×** |
| indexer | 549.1 | 49.9 | 297 | 24.75 | 2.02× |
| routed experts | 611.6 | 55.6 | 430 + 221 GEMM | 54.25 | 1.02× |
| QSA projections | 304.0 | 27.6 | 111 | 9.25 | 2.99× |
| QSA attention | 283.0 | 25.7 | 260 | 21.67 | 1.19× |
| router | 70.1 | 6.37 | 12 | 1.00 | **6.37×** |
| shared expert | 73.0 | 6.64 | 47 | 3.92 | 1.69× |
| hyper write | 93.2 | 8.47 | 116 | 9.67 | **0.88× (ahead)** |
| head/logits | 20.4 | 1.85 | 96 (their "inputs") | 8.00 | 0.23× |
| **device total** | **3,602.1** | **327.5** | **1,951** | **162.6** | **2.01×** |

Caveat, stated because it bounds the claim: their card and ours are different layer mixes (they did
not print how many of their 12 are linear). If their 12 were all linear the GDN ratio is 2.36×; if
their card carries the model's own 36-in-48 linear mix (9 of 12) it is **1.77×**. The bound is
**1.8–2.4× per layer**, and GDN is a *larger* share of our device (25.0 % vs 21.4 %) than of theirs.

**Per-token, per-linear-layer, measured on our side and derived on theirs:**

| | ours | theirs | ratio |
|---|---:|---:|---:|
| GDN scan (`gdn_prefill`) | 2.72 µs/token/layer (579.0 / (13 × 16,384)) | — (not separated from the 34.75) | — |
| GDN projections | 3.66 µs/token/layer | — | — |
| GDN conv + gate/norm | 0.58 µs/token/layer | — | — |
| **GDN, whole family** | **6.96 µs/token/layer** | **2.12–2.83 µs/token/layer** (34.75 ms / 16,384, and 417/9/16,384) | **2.5–3.3×** |

Their GDN is not hill-climbable into ours as a coefficient: **it is a different mechanism**, and the
difference is at the unit we would have to change:

| | ours (`core/src/kernels/gdn.cu:10,48,60`) | theirs (`src/kernels/cuda/gdn_prompt.cu:12,20-22`, `include/basalt/kernels/gdn_prompt.hpp:4`) |
|---|---|---|
| chunk of the delta rule | **64 tokens**, UT transform held in shared | **16 tokens** |
| arithmetic unit | **FFMA**, 8 lanes cooperating on one output column's reduction | **TF32 / BF16 MMA** (`I + L)^-1 solve, prediction `K S` and history `Q S` on the tensor cores |
| block | 512 threads, **1 block/SM** at 127 regs | 256 threads, 2 kernels (prepare + carry) |
| shared tile | fp32, **100,608 B** total (key tile 33,792 + UT matrix 16,384 + state 33,280 + v_new 16,640 + 512) | fp32, carried across chunks by the second kernel |

That is rule 39's case **for** the change and not against it: GDN is an FFMA/reduction kernel on
this box while theirs runs the same rule on the tensor pipe, and it is 25.8 % of our device at the
2.4× gap. Two things must be said before it is priced, and neither is decided here: (a) ours is not
at its FFMA ceiling until someone measures it — the scan's 1 block/SM at 99.2 % of the register
file is a *configuration* fact, not a verdict on the idea (rule 25: check the accounting before the
verdict); (b) an MMA chunked rule is a KLD arm (rule 20), because the solve's reassociation is
exactly the class that moved `attn_prefill` 0.00059.

---

## 5. The one line: the next kernel target

**`gdn_prefill` — the GDN scan, 1,578.0 ms of cluster device (10.0 %) in 144 launches, an
FFMA chunk-64 UT transform at one 512-thread block a SM (127 regs, 99.2 % of the register file,
100,608 B shared), against a competitor that runs the same rule in 16-token chunks on the tensor
cores at 1.8–2.4× our per-layer rate — and it is inside the largest family on the max rank, where
the wall has leverage 1.0.**

Ranked purely by single-kernel share the order is different, and the difference is the reason to say
so out loud: `ew_hyper_mma_bf16` **18.7 %** (4.58× theirs), `indexer_block_scores` **11.2 %**
(1,772.8 ms, 2.02× theirs), `gdn_prefill` **10.0 %** (2.36× on its family). The scan goes first
because it is the only one of the three where ours is a *different mechanism* rather than the same
mechanism at a worse coefficient: hyper read's remaining term is already known to be `1/M` — a VRAM
decision, not a kernel one (`compute-gap.md:1221`) — and the indexer's 2.0× is the same one-block
threshold search it already runs, with the select/score split still unpriced. Price those two
before spending a lane on either.

### The one-block regime on this kernel is priced, and it is not what the kernel is paying for (2026-12-14)

`tools/bench/gdn_prefill_shape.cu` now carries a variant (`gdn_prefill_l2`) that reaches **2 blocks/SM**:
32 value columns, 256 threads, the 33,792 B staged key tile read from L1/L2 instead of shared, 128 regs,
42,752 B. It **reproduces the shipped kernel's `out` and `state` bit for bit** (0 of 100,663,296 words,
0 of 786,432) and it is **+113.3 % slower**: 44.61 → 95.15 ms for the 48-value-head, 16,384-token launch
(2.72 → 5.81 us/token/layer). Two arms, same numbers.

So the conclusion this section's caveat (a) asked for is in: the scan's 1 block/SM **is** a configuration
fact, and undoing it costs 2.13x, because the 16 extra warps are bought with the locality that the dot
stage's 64-rows-a-step reads depend on. The register ceiling is the second wall: two blocks at 256 threads
is exactly 128 regs a thread, which the tile *plus* the 64-entry per-thread dot array does not fit inside.
The only remaining route to two blocks is a smaller chunk - `dots[chunk]`, the key tile and the UT matrix
all scale with it - and that reassociates the solve, i.e. it is a KLD arm (rule 20) and not a structural one.
**Occupancy is not the term to attack on `gdn_prefill`.**

---

## 6. What this file does not say, and what is not reached

- **It does not change the split, and it is not the re-derivation.** It is the input to one. The
  quantity that derivation should balance is now measurable: **device ms per rank 5,841 / 3,621 /
  2,967 / 3,670 against the capacity law as the residency constraint.**
- **It does not price a lever.** Every ratio here is a share of a measured device table; the ms a
  fix would return is a separate arm and needs its own control.
- **Not reached: a measured per-region rate from basalt's own tree.** Their per-family figures above
  are their `--prefill-profile` as recorded in `compute-gap.md`; their source carries no measured
  GDN/PLE/indexer timing of its own (`grep -rn "us/token" docs/ src/` = nothing), and producing one
  would mean running their engine, which is a separate arm. The GDN ratio therefore rests on their
  per-chunk family totals plus an assumption about their card's linear-layer count, and it is
  quoted as the bound **1.8–2.4×** rather than as a point.
- **The occupancy cells are now reconciled** (2026-12-14, section 1's corrected table): the driver was
  asked, and the fp4x2 pair is six resident blocks at 64 threads with no dynamic carve. The instrumentation
  this table lacked was `cuOccupancyMaxActiveBlocksPerMultiprocessor` at the launch site, and
  `tools/bench/occupancy_probe.cu` is now that instrument.
- **Nothing here is a KLD or digest arm** — no arithmetic changed, in the engine or in the instrument.

## 7. hyper read: both M routes are closed, the geometry was the term (-16.2 %), and the hi/lo split is the decision that decides parity

Lane, 2026-12-15. The brief was to take the two-160-wide-lowrank-pass route and price the
hi/lo split. **Both priced M routes are now closed, one by measurement and one by arithmetic,
and the term that was actually there is a different one: the block was re-deriving its own
geometry on every address.** Every number below is a locked arm.

### Route (2) — two 160-wide lowrank passes — is not buildable, and the reason is `up`'s accumulator

`mixv` is the interface between the phases and `up` needs all 320 columns inside one window
iteration, so halving `mixv` in shared requires splitting the contraction. That works in
`down` (4 warps x 5 n8 tiles = 160 rows, two passes) and **cannot work in `up`**:

- `up`'s output is `sum_streams sigmoid(dot_stream) * normed / 4`, so each stream's dot must be
  **complete over all 320 k** before its sigmoid. The accumulator is four values per
  (token, output column), one per stream — 32 floats a thread at M=32 for **one** window.
- Making the half the outer loop therefore needs that state live across both halves for **all
  40 windows**: 1,280 floats a thread, or 4 x (M x hidden) f32 = **1.31 MB a block** in global
  (168 MB a launch at a 4,096 walk). Neither exists.
- So `up` can only walk both halves inside one window iteration, which means both halves of
  `mixv` are resident, which means `mixv` is 320 wide: the split saves nothing.
- And at M=16 the split buys no occupancy anyway — the register file caps at two residents
  (124 x 256 x 2 = 63,488 of 65,536), so L-tiling only makes room for a wider tile later.

### Route (1) — M=32 with `mixv` in a global scratch — works, and the VRAM is smaller than priced

`tools/bench/hyper_occupancy.cu`, 100 iterations, whole box locked, every arm **0 of 10,485,760
`mixed` values differ**. Its control row now carries the shipped kernel's own shape (slab row
stride `tile_k + 8`, the activation prefetch split into fetch/store, `kShippedShared` derived
from `hm_slab_stride`) and is byte-identical to the kernel and agrees with it in time to 0.3 %:

| arm | shared | blk/SM | ms @ 4,096 tokens |
|---|---:|---:|---:|
| shipped kernel, before this lane | 48,420 | 2 | 7.675 |
| **control** (M16, k32, split, `mixv` shared) | 48,420 | 2 | **6.412** |
| M16, `mixv` global | 27,940 | 2 / 3 | 8.053 / 7.094 |
| M32, `mixv` shared | 71,204 | **1** | 8.169 (the +22.7 % shape, reproduced) |
| M32, `mixv` global | 30,244 | 2 / 3 | **6.641** / 8.394 |
| M64, `mixv` global | 34,852 | 2 | 6.600 |
| M16, single term | 37,156 | 2 | 5.649 |
| **M32, single term, `mixv` shared** | **48,676** | **2** | **4.524** |
| M32, single term, `mixv` global | 28,196 | 3 | 4.941 |

So M=32 is worth **-13.5 %** against the pre-change kernel but **+3.6 % against today's** — the
`1/M` slab saving at M=32 is spent on the global `mixv` round trip and the wider activation,
exactly the entanglement the M=32 refutation described. The VRAM ask is smaller than the 5.24 MB
on record: 5.24 MB is one region a block of the walk, and only **2 blocks/SM x 36 SMs = 72
blocks are ever resident**, so a slot pool sized by `cudaOccupancyMaxActiveBlocksPerMultiprocessor
x multiProcessorCount` needs **2.95 MB, walk-independent** (block dispatch is in order, so
resident tickets span at most the pool width and a monotonic ticket mod pool is collision-free).
That is still **7x the 413 KB headroom** I-017a recorded. A placement decision, not a kernel one.

### What landed instead: the geometry was the term — 7.675 -> 6.431 ms, byte-identical

The control row being 14.2 % faster than the kernel at identical bytes (`-DNDEBUG`, 7.357 ->
6.312 ms) named it: `hidden`, `lowrank` and `hyper = streams * hidden` arrive as kernel
parameters and are re-derived on every activation address and on `up`'s A-fragment stride.
`hm_block<HIDDEN, STREAMS, LOWRANK>` now folds the production shape (2,560 / 4 / 320) and `-1`
keeps the runtime form for any other geometry, so the tiny-model fixtures still run it. The
asserts in the per-chunk staging loops were worth **4.1 %** on their own (7.675 -> 7.357 at
`-DNDEBUG`) and are dropped, as `hm_pair` already documents for its own loop.

| | value |
|---|---|
| isolated bench, 4,096 tokens, 150 iterations, locked | 7.675 -> **6.431 ms (-16.2 %)** |
| `ptxas` | 118 registers, 0 spills (was 124), shared unchanged, 2 blk/SM |
| **`ROW-DIGEST` 16,384, `INFERNO_MICRO_BATCH=4096`, x3** | **`5615d2b8a42c59f4`** — unchanged, and the value this tree records (the `3817c4a7752d9132` pair in AGENTS.md predates the layer split) |
| family, rank 3, `ew_hyper_mma_bf16` | **291.14 ms over 46 launches = 6.329 ms a launch**, against the bench's 6.431 (1.5 %) |
| family, cluster | 435.17 + 271.24 + 229.72 + 291.14 = **1,227.34 ms** |
| wall, `tools/longwall.sh` chunk 16,384 / past 49,152 / 6 samples + 12 warm-up | **7,459.127 ms** (p10 7,455.496 / p90 7,467.350), 0 dropped on all four ranks, EXIT 0, `gpu-lock: acquired whole box`, load 1.65 1.63 1.68 |
| against the recorded 7,713.065 | **-3.29 %** |

**Three caveats, stated because they bound the claim.** (a) The 7,713.065 control's env is not
recorded in its log and this arm ran `INFERNO_MICRO_BATCH=4096`, so the wall carries one
uncontrolled variable; the quotable instrument for this family is the isolated bench, which
calibrates to 0.5 %. (b) The cluster 1,227.34 ms cannot be set against the 2,944.1 ms on record
for the same kernel — that arm's launch count and slice shape differ — so it is reported as an
absolute and not as a ratio. (c) The first wall arm of this lane was **voided** (it ran co-tenant;
it produced no `forward: median` and none of its numbers appear here).

### The hi/lo split, priced: with it our floor is above their measured rate

| quantity | with the split | without |
|---|---:|---:|
| issued FLOP a token a block | 26.215 M | 13.107 M |
| issued TFLOP a chunk a rank (25 applications) | 10.738 | 5.369 |
| **roofline at 55.73 TF** | **192.7 ms** | **96.4 ms** |
| theirs, measured, 12 layers | **166 ms** | — |
| measured, isolated bench | 6.412 ms | **5.649 ms (-11.9 %)** |
| measured, M=32, `mixv` shared, 2 blk/SM | does not fit (71,204 B -> 1 blk) | **4.524 ms (-29.5 %)** |

**So parity is arithmetically unreachable with the split and reachable without it**: at 192.7 ms
of floor against their 166 ms, no kernel work closes the hyper gap; halving the issued FLOPs puts
the floor at 96.4 ms, which is the first shape in this ledger where it is below their number.
And the split is what blocks M=32: one term frees 20,480 B of `mixv` and 2,048 B of activation,
which is exactly what makes `M x lowrank` fit two resident blocks without a VRAM scratch.

That is a quality decision and it is not this lane's: no KLD was spent. The size of what a KLD
arm would test is measured — the single-term arm's worst |Delta| on `mixed` is **9.35e-5**
against the two-term form, on 10.5 M of 10.5 M values — and the gate is `KLD <= 0.05568` against
the recorded control **0.05493 / top-1 92.20 % / ln(PPL/base) 0.00679**, which reproduces digit
for digit with `INFERNO_SHARD_LOAD=1` and no `--context`. **Owed: one KLD arm at
`kernels/elementwise.cu` single-term, `mixv` shared, M=32.** Not run here.

### Not reached
- The M=32 + single-term shape is priced but **not built in the kernel** — it is an arithmetic
  change and needs the KLD arm above.
- Route (1)'s VRAM (2.95 MB against 413 KB) is a placement decision for the orchestrator.
- No re-measurement of the 262,144-context wall on this tree.

## 7a. The owed one-term arm: built, priced on its own entry point, and **held** — 0.00004 inside the bar

Lane, 2026-12-15. §7 owed one KLD arm at `kernels/elementwise.cu` single-term, `mixv` shared,
M = 32. It is built (`ew_hyper_mma_single_bf16`, selected by `INFERNO_HYPER_SINGLE=1`, default
off, shipped source unchanged) and the arm passes the gate. **It is held, not adopted**: it
spends 95 % of what the project has left, and the indexer arm wants margin too. The decision is
an allocation, not a verdict.

### What it costs and what it buys, on the kernel the engine can bind

`tools/bench/hyper_occupancy.cu` now launches the engine's own entry points as well as the
parameterised copies, so these rows are the kernel and not a port of it — whole box locked, one
card, 150 iterations, `hidden` 2,560, four streams, `lowrank` 320, a 4,096-token launch, load
2.77 1.90 1.75 at the run. **`buff/cache` is not recorded for this arm**: the script's
`/proc/meminfo` key was `Mem:`, which this kernel does not emit (`MemTotal:`), so the field
printed empty — `tools/longwall.sh` has the same bug, so every wall log on this box that carries
an empty `buff/cache` is missing it rather than zero. The block streams its own 13.1 MB weight
set per application, so its cache warmth is not what the launch time rests on.

| row | shared | blk/SM | ms a 4,096-token launch | issued TF | vs the shipped kernel |
|---|---:|---:|---:|---:|---|
| `ew_hyper_mma_bf16` (shipped, two-term, M=16) | 48,420 B | 2 | **6.440** | 8.39 | — |
| `ew_hyper_mma_single_bf16` (the arm, M=32) | **48,676 B** | **2** | **4.305** | 12.55 | **-33.2 %** |

`ptxas -v` on `elementwise.cu` at the engine's flags (`-arch=sm_120a --cubin -O3 -lineinfo`):
**126 registers, 0 spill stores, 0 spill loads** (the shipped kernel is unchanged at 118). The
register file is what caps the second resident block — `126 x 256 x 2 = 64,512` of 65,536 — and
the shared request is the sizing: `2 x 48,676 = 97,352` of 102,400.

The control rows of the same run reproduce §7's table to 0.1 % (shipped shape 6.412, M32 `mixv`
shared 8.169, M32 single-term copy 4.530 against the recorded 4.524), so the harness is
calibrated and the 4.305 is the same shape it priced, on the real entry point.

The arithmetic difference is the one §7 measured, reproduced exactly: **10,479,503 of 10,485,760
`mixed` values differ, worst |Delta| 9.35e-5**, and the `injection` phase is **0 of 2,048
different** (it is f32 in both forms — see the per-layer note below).

### The KLD gate: 0.05564 against 0.05568

Recorded condition: `--chunks 100 --kld-t 512`, no `--context`, `INFERNO_SHARD_LOAD=1`, exclusive
lock, busiest card 2 MiB at acquisition, load 1.2-2.9 (`buff/cache` not captured — see the note
above). Tree `3119581` plus the arm; the control is the same tree with the arm off.

| arm | KLD mean | median | p99 | max | top-1 | ln(PPL/base) |
|---|---:|---:|---:|---:|---:|---:|
| control (two-term, shipped) | **0.05490** | 0.01216 | 0.6524 | 9.2478 | **92.35 %** | 0.00465 |
| single-term M=32 | **0.05564** | 0.01218 | 0.6504 | 13.2608 | **92.20 %** | 0.00387 |
| bar | 0.05568 | | | | 92.26 % | 0.00491 |

The control reproduces `/tmp/kld-gdn-control.log` digit for digit (that is where the 0.05490
figure on record comes from; §7's 0.05493 / 92.20 % / 0.00679 pair is an earlier tree). So the
arm costs **+0.00074 of KLD** and moves top-1 by -0.15 pp, and it leaves **0.00004 of the
0.00078 margin** — 95 % of it. `ln(PPL/base)` improves slightly (0.00465 -> 0.00387), which is
why the number is not readable as "worse model by this much": the arm's GDN-relative KLD and its
PPL move in opposite directions at this size, and the gate is KLD.

**Held, not rejected.** Two arithmetic changes cannot both spend 0.00074 of a 0.00078 budget; the
indexer's block score is the larger term (Σ 2,189.7, 2.02x, context-linear) and its KLD has not
landed yet. The lever below is how the margin would be *allocated* rather than spent whole.

Provenance: `/tmp/hs/hold1.log` (bench), `/tmp/kld-hyper-control.log`, `/tmp/kld-hyper-single.log`.

### The next lever if the margin is to be allocated: per-layer, and it is additive on the speed side

**The speed side separates cleanly and linearly, because every application has the same shape.**
The hyper block is 2,560-wide with four streams and a 320 low-rank in all 48 layers and in both
the attention and the MLP block, so one application is one launch of the same geometry: k of 96
applications on the single-term form buys k/96 of the 2.135 ms a 4,096-token launch that the arm
saves. That is decision granularity a general engine cannot express (rule 35) and it costs no
extra shared memory or VRAM, only a per-launch predicate.

**The quality side does not separate by the same fraction, and two of the three candidates the
brief named are already settled.** The `injection` term is computed in f32 in both forms — 0 of
2,048 values differ — so it carries none of the cost and a "single-term injection" does not
exist. Of the two rounds that do carry it, the activation round and the `mixv` round are both
2^-9 on their operand, but only one of them is separable *at two resident blocks*: keeping the
activation split and dropping the `mixv` split is `48,676 + 2,048 = 50,724 B`, still inside
51,200, while keeping the `mixv` split is 69,156 B and one block. That variant is priced by
arithmetic rather than measured: 1.5x the issued MACs of the arm, which interpolates between the
two measured endpoints at ~5.35 ms against 4.305 — half the speed for, if the two errors add in
quadrature, ~0.7 of the KLD, i.e. ~0.0554. It is the cheapest candidate **if** the activation and
`mixv` rounds are near-independent, which nothing has measured.

Which layers dominate is **not separable without measurement, and not predictable from the
depth argument either**. The perturbation does not enter the residual stream as a 1e-4 nudge to a
smooth output: it enters a 512-expert router with top-10 whose selection is discontinuous, so the
KLD is dominated by *selection flips* rather than by the perturbation's own size — an early
layer's flip propagates through more nonlinearity, a late one lands closer to the logits, and
which of those is larger is a property of this checkpoint's routing margins, not of the
mechanism. One arm tests it and the instrument is not KLD per layer: a per-layer mask
(`INFERNO_HYPER_SINGLE=layers:<list>`) run twice — the first 24 applications, then the last 24 —
against the control, reading **router top-k agreement per layer** from the engine's own
`route_ids` readback (the localiser of §7f) with KLD as the grader on the two runs. If the
flips concentrate, the mask buys the same k/96 of the speed for less than k/96 of the KLD and the
margin is allocatable; if they are flat, the arm is all-or-nothing at 0.00074 and only the
`mixv`-split variant above is worth a run.

## Provenance

| arm | log | env beyond the shipped shape |
|---|---|---|
| control | `/tmp/longwall-moe-ship-fp4x2.log` | — |
| the table | `/tmp/longwall-regions2.log` (median 8,534.965 ms) | `INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=90 INFERNO_MICRO_BATCH=4096` |
| the void arm | `/tmp/longwall-regions.log` (18,815.372 ms) | same, **without** `INFERNO_MICRO_BATCH` |
| occupancy | `/tmp/ptxas-verbose.txt` (`nvcc -arch=sm_120a --cubin -O3 -lineinfo -Xptxas -v` per `.cu`), **superseded 2026-12-14 by `tools/bench/occupancy_probe.cu`** (`cuOccupancyMaxActiveBlocksPerMultiprocessor` at each launcher's block size and dynamic request) | — |
| 4-device SM utilisation | `/tmp/smutil-regions2.csv` (`nvidia-smi -lms 500`, four devices) | used only to confirm rank 0's busy fraction against NVML; 500 ms polling is too coarse to quote for ranks 1–3 |
