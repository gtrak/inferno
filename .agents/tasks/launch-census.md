# The launch census, and what the launch tax is actually worth

Lane, 2026-12-09, on `main` at `9df9f48` (the tree the fp4 ladder's last result was taken on).
Instrument: `INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=<chunk>
INFERNO_KERNEL_AUDIT_HOST=1 INFERNO_KERNEL_AUDIT_SKIP=1`, i.e. **stride 1 on the second forward**
(the first is cold: its 40 GB of expert fetch is in it), plus the copy-site table every loaded
forward prints. One engine process, every run under `tools/gpu-lock.sh`, no build during a run.

**Read the ms columns as attribution, not as a wall.** The recorder fees about 0.5 µs a launch and
a chunk of these are 5 µs kernels; the family table is for *ranking and counts*, and the counts are
exact (100.0 % coverage, 0 dropped). The two things it cannot tell you are the wall and the fetch,
which the run's own wall line and the tier's fetch line give.

---

## 1. Chunk 4,096, one card (replica), warm forward

`forward: median 9,132.2 ms` (dev wall, 6 samples, warm-up 1 — **UNQUOTABLE**), 2,229 µs/token,
450 t/s. The audited forward's own wall was 9,397.1 ms; `buff/cache` 56 GB.

| family | launches | launches/layer | ms recorded | ms each | % of audited forward |
|---|---:|---:|---:|---:|---:|
| `moe_grouped_dequant_hmma` (gate, up, down) | **4,512** | **94.0** | 1,034.74 | 0.2293 | 22.57 |
| `ew_hyper_mma_bf16` | 97 | 2.0 | 841.95 | 8.6799 | 18.37 |
| `gemv_q8_rows_mma_staged` (dense) | 108 | 2.3 | 562.78 | 5.2110 | 12.28 |
| `gdn_prefill` | 36 | 0.75 | 442.15 | 12.2820 | 9.64 |
| `attn_prefill_mma` | 1,536 | 32.0 | 362.96 | 0.2363 | 7.92 |
| `gemv_q8_rows_mma_staged_f32x` (dense) | 900 | 18.8 | 262.38 | 0.2915 | 5.72 |
| `ple_project_bf16_tiled` | 8 | — | 139.16 | 17.3954 | 3.04 |
| `moe_scatter_rows` (one per gather tile) | **1,504** | **31.3** | 133.91 | 0.0890 | 2.92 |
| `gemv_q8_quantize_rows_f32` | 900 | 18.8 | 117.89 | 0.1310 | 2.57 |
| `model_inject` | 96 | 2.0 | 81.72 | 0.8513 | 1.78 |
| `indexer_project_tiled` | 12 | 1.0 | 72.23 | 6.0188 | 1.58 |
| `moe_dense_f32_gemm` (shared expert) | 48 | 1.0 | 70.82 | 1.4754 | 1.54 |
| `moe_silu_mul` | **1,600** | **33.3** | 61.62 | 0.0385 | 1.34 |
| `model_moe_combine` | 48 | 1.0 | 56.52 | 1.1775 | 1.23 |
| `indexer_block_scores` | 192 | 16.0 | 55.93 | 0.2913 | 1.22 |
| `model_gather_bf16` | 3,072 | 64.0 | 50.48 | 0.0164 | 1.10 |
| `moe_router_topk` | 48 | 1.0 | 6.09 | 0.1268 | 0.13 |
| 22 further families | 1,380 | — | 108.9 | — | 2.4 |
| **total** | **15,800** | **329.2** | **4,584.26** | — | **48.8** |

Host launch issue: **54,128 µs total, 3,425 ns a launch = 0.6 % of the wall** (the host is not
the pacer at this shape).

Copy sites: **1,698 copies, 930 barriers, host blocked 2,279,802 µs**. 96 % of that is one site:
`route_ids`, 48 copies (one a layer) blocked on `cuStreamSynchronize` for 2,196,147 µs — the host
waiting for the layer's own device work to drain, which `.agents/design/copy-census.md` §1
established is device time, not host work.

Fetch (the tier's own line, per token × 4,096): **14,704 slabs, 40.5 GB moved, fetch span 6.1 s at
6.80 GB/s, 2.9 s of it exposed** and 3.3 s overlapped.

## 2. Chunk 16,384, one card (replica), warm forward

`forward: median 23,109.4 ms` (dev wall — **UNQUOTABLE**), 1,411 µs/token, 709 t/s. Audited
forward 23,683.3 ms.

| family | launches | launches/layer | ms recorded | ms each | % |
|---|---:|---:|---:|---:|---:|
| `attn_prefill_mma` | 6,144 | 128.0 | 3,539.76 | 0.5761 | 17.85 |
| `moe_grouped_dequant_hmma` | **5,100** | **106.3** | 3,236.33 | 0.6346 | 16.32 |
| `ew_hyper_mma_bf16` | 97 | 2.0 | 3,030.13 | 31.2385 | 15.28 |
| `gemv_q8_rows_mma_staged` | 108 | 2.3 | 2,209.33 | 20.4568 | 11.14 |
| `gdn_prefill` | 36 | 0.75 | 1,780.19 | 49.4497 | 8.98 |
| `gemv_q8_rows_mma_staged_f32x` | 1,764 | 36.8 | 1,001.47 | 0.5677 | 5.05 |
| `indexer_block_scores` | 768 | 64.0 | 888.73 | 1.1572 | 4.48 |
| `ple_project_bf16_tiled` | 32 | — | 556.96 | 17.4052 | 2.81 |
| `moe_scatter_rows` | **1,700** | **35.4** | 467.26 | 0.2749 | 2.36 |
| `gemv_q8_quantize_rows_f32` | 1,764 | 36.8 | 459.14 | 0.2603 | 2.32 |
| `model_gather_bf16` | 12,288 | 256.0 | 454.59 | 0.0370 | 2.29 |
| `model_inject` | 96 | 2.0 | 328.33 | 3.4201 | 1.66 |
| `indexer_project_tiled` | 12 | 1.0 | 308.95 | 25.7461 | 1.56 |
| `moe_dense_f32_gemm` | 48 | 1.0 | 264.37 | 5.5077 | 1.33 |
| `model_moe_combine` | 48 | 1.0 | 226.23 | 4.7131 | 1.14 |
| `moe_silu_mul` | **2,084** | **43.4** | 176.98 | 0.0849 | 0.89 |
| `moe_router_topk` | 48 | 1.0 | 25.0 | 0.52 | 0.13 |
| 23 further families | 1,800 | — | 551.6 | — | 2.8 |
| **total** | **34,432** | **717.3** | **19,826.88** | — | **83.7** |

Host launch issue: 127,104 µs (3,691 ns a launch) = **0.55 % of the wall**.
Copy sites: **12,337 copies, 6,961 barriers, host blocked 8,738,306 µs** (`route_ids` 96 copies,
2,937,612 µs; `selection_lists` 21 copies, 49,448 µs; `selection_index` 1,344 copies, 13,108 µs).
The audited forward is **83.7 % kernel windows**, so at this shape the device is nearly fully
attributed and the launch census is the wall's own budget.

## 3. Chunk 16,384, four-card layer-split, m=2,048 (`INFERNO_MICRO_BATCH=2048`)

**The quotable wall of this tree**: `tools/wallrun-flags.sh fuse-m8-quote --dense-mode layer-split`
under `tools/gpu-lock.sh`, chunk 16,384, `INFERNO_MICRO_BATCH=2048`, `INFERNO_EXPERT_FUSE=1`,
6 samples, **warm-up 12**, box settled (load average 0.31 one minute before the start), `buff/cache`
58 GB of 62 GB, outcome reported — **no fingerprint change**:

| arm | wall, 6 samples | p10 / p90 | µs/token | t/s |
|---|---|---:|---:|---:|
| **two-launch expert path (this tree)** | **7,704.065 ms** | 7,698.827 / 7,707.599 | **470.2** | **2,127** |
| the campaign's previous quotable arm (`fef38cf`) | 8,551.097 ms | 8,547.139 / 8,553.306 | 521.9 | 1,916 |

+11.0 % on the headline since the layer split, of which this lane's fuse is the smallest part.

The A/B of the fuse itself is a **dev** wall (warm-up 1, so **UNQUOTABLE**, and the load-average
fingerprint voids it because the run's own CPU work is still climbing the 1-minute average when
the before-fingerprint is taken):

| arm | rank 3 (head) forward, 6 samples | µs/token | t/s |
|---|---:|---:|---:|
| five-launch expert path (`INFERNO_EXPERT_FUSE=0`) | 7,753.0 ms (7,739.7–7,787.9) | 473.3 | 2,113 |
| two-launch expert path | **7,688.8 ms (7,685.6–7,699.7)** | **469.4** | **2,131** |

The 64 ms is 0.83 % of the wall and 4× the fused arm's own spread; the 6-sample quotable run above
reproduces it (7,704.1 ms, p10/p90 within 0.11 %), so the arm-to-arm ordering is stable even though
the absolute level moved 1 % between sessions. Per rank, quotable run: rank 0 5,501.3 ms (compute
5,374.4, hop wait 126.9), rank 1 6,197.6 ms, rank 2 6,992.4 ms (hop wait 1,292.8), rank 3
7,673.7 ms — **2,699.8 ms of rank 3's forward is waiting for rank 2**, so this arm is hop-bound,
not launch-bound.

The 4-rank **event** audit could not be taken: `INFERNO_KERNEL_AUDIT=1` at this shape aborts the
walk (`loaded: forward: stage_timeout`, reproduced twice on two different binaries while the same
arm without the audit completes), so the per-family census of §1–§2 is the one-card
(replica) shape and the four-card arm reports its per-rank wall and hop instead.

## 4. What the expert path is made of, before and after the fuse

The routed MoE issues, per (expert batch, gather tile) **entry**: `capacity` = min(pool slots,
top_k) = **10 experts** a batch, so a layer's entries are `ceil(distinct/10)` and every entry is one
launch chain. Distinct experts a layer, measured with a temporary schedule trace (48 layers × the
chunk's own ids): **92–449 at 4,096 tokens** (mean 308, 31.3 entries a layer) and **354 mean at
16,384** (35.4 entries). One entry per batch at both shapes — `tile_rows_max` is 20,640 gathered
rows and a batch is ~4,100 of them at 4,096 and ~16,500 at 16,384 — which is why a per-batch
persistent loop has exactly one work item to walk here.

| | 4,096 off | 4,096 on | 16,384 off | 16,384 on |
|---|---:|---:|---:|---:|
| expert launches a forward | 7,520 | **3,008** | 8,884 | **3,400** |
| launches a layer | 156.7 | **62.7** | 185.1 | **70.8** |
| launches a forward (all families) | 15,800 | **11,288** | 34,432 | **29,332** |
| gate/up/down ms | 1,034.74 | 943.96 | 3,236.33 | 3,157.72 |
| `silu * up` ms | 61.62 | 2.84 | 176.98 | 11.17 |
| scatter ms | 133.91 | 0 | 467.26 | 0 |
| **expert path ms** | **1,230.27** | **946.80** | **3,880.57** | **3,168.89** |
| **µs/token** | **300.4** | **231.2** | **236.9** | **193.4** |
| gate/up/down TFLOP/s | 18.7 | **20.5** | 23.9 | **24.5** |
| wall (dev, same session) | 9,132.2 | 9,108.5 | 23,050.3 | 22,969.1 |

`on` = `INFERNO_EXPERT_FUSE=1`, the shipped default: gate+up+`silu` in one kernel that stages the
shared activation tile once, and the down projection writing the combine rows directly instead of
a scatter launch. Byte-identity is proven, not argued: `ROW-DIGEST` is `fcb9ded94cf95932` at 4,096
and `3817c4a7752d9132` at 16,384 — the same digests the recorded history has — on **both** arms,
plus 0 of 20,480 activation words and 0 of 81,920 product words differing at the kernel level.

## 5. The ceiling this census puts on the rest of the work

- **At 4,096 tokens the wall is the fetch.** 40.5 GB at 6.80 GB/s is 6.1 s of a 9.1 s forward, and
  2.9 s of it is exposed; the kernels are 4.58 s. Removing **every** expert launch would recover at
  most the part of 1.23 s that is not already overlapped, and the measurement says most of it is:
  the two-launch path takes 23.0 % out of the expert path and **0.26 %** out of the wall.
- **At 16,384 tokens the device is 83.7 % attributed**, so a kernel-side saving does reach the wall
  (0.35 % from the same change on one card, 0.83 % on the four-card arm). The expert path is then
  14 % of the wall and the launch *count* is 12 % of the launches; the biggest single family is
  attention, and the biggest per-launch cost is `ew_hyper_mma_bf16` at 31.2 ms a launch.
- **The 689 ms of host-blocked time the brief names is not recoverable by removing launches.**
  This arm's copy table prints 2,280 µs of host block a forward at 4,096 tokens and 8,738,306 µs at
  16,384, and in both the block is 96 % one site (`route_ids`) whose `cuStreamSynchronize` returns
  when *the layer's own device work* drains. `.agents/design/copy-census.md` measured the device at
  99.4 % resident during those waits. What the census recovers of it is **0.83 % of the 16,384
  four-card wall** — 64 ms — which is the honest number for this lane's change.
- **One launch per layer is not reachable from here, and the reason is residency, not the kernel.**
  The tier holds `capacity` = min(pool, top_k) = 10 experts a batch and the host rewrites their six
  `u64` bases and three scales in the pinned table between batches, so a single launch for a layer
  would need all 512 experts resident (1.47 GB a layer) — 512 instead of ~308 fetched experts a
  layer at 4,096 tokens, i.e. **+66 % on the PCIe term that already paces this shape**. The
  device-side queue the brief asks for therefore cannot cross a batch boundary without the
  residency work the brief itself defers; what a device-scheduled grouped GEMM can consume here is
  the schedule's tile map, which it already does.

## 6. The next lane's brief, with one hypothesis each

Three terms are named by measurement and none of them is a launch count. Each line is the
hypothesis to test, not a conclusion:

1. **`route_ids`, 2,196,147 µs of host block at 4,096 tokens (96 % of the copy table's total).**
   Hypothesis: the 45.8 ms a layer is the host waiting on a *`cuStreamSynchronize`* whose flush
   boundary is this one readback, so the fix is a pipeline (read layer *k*'s route while layer *k-1*
   computes) and not a faster copy. Test: one event pair around the sync and one around the
   preceding launch; if they differ, the wait is the queue, not the copy.
2. **40.5 GB of fetch, 6.1 s of span, 2.9 s exposed at 4,096 tokens.** Hypothesis: the exposure is
   the *first* batch of each layer, whose fetch cannot start before that layer's route is known, so
   it scales with `capacity` and not with the chunk. Test: `INFERNO_EXPERT_MMA=gemv` at a fixed
   expert count across two chunk sizes — a chunk-invariant exposure is the serial head.
3. **Rank 3 waiting 2,699.8 ms on rank 2 at 16,384/m=2,048.** Hypothesis: the skew is the *cold*
   fetch count (rank 2 reports 2,748 cold slabs, rank 3 none), so balancing by *slab reads* rather
   than by layer count moves the wait. Test: the same wall with `INFERNO_SPLIT_RANGES` and a
   slab-count-balanced range, two runs, 6 samples.
