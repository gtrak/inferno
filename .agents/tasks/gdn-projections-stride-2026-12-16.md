# GDN projections: the shared-tile stride was the last byte-identical term (1.045×), and the family's remaining gap is arithmetic

2026-12-16, lane GDN, worktree `/home/gary/dev/inferno/.agents/worktrees/slot-15` at `9f22e88`,
branch `lane/w4a8-4x`. Shipped family: **2,941.8 ms Σ4, /stage 735.5 against basalt's 417 = 1.76×**
(layer-cost run 14:14). Two byte-identical notes on this family already existed
(`gdn-family-priced.md`, `gdn-family-term-2026-12-16.md`); both priced the scan and the fold and
both closed. This lane found the one term neither had measured: **`q8_mma_row`, the shared-memory
row stride of the Q8_1 MMA tile** — `q8_mma_row` is the tile `gemv_q8_rows_mma32_batched` runs, the
biggest GDN kernel at 49.2 % of the family.

## 1. The arm: 36 B → 48 B row stride, one constant

A fragment load reads `row * stride + quad` words: eight rows (`group = lane >> 2`) and four words a
row (`quad = lane & 3`). Thirty-two lanes × one word is exactly the 32 banks, so the load is
conflict-free **iff `stride / 4` is odd** (the eight row starts must be the eight disjoint
four-bank groups; `stride` in words is a multiple of 4 for the 16 B half-row stores). The shipped
stride was `q8_mma_stage_k + 4` = 9 words = 36 B → **every one of the 16 fragment loads a warp does
per stage was 2-way conflicted**. 12 words = 48 B (`+16`) is the smallest conflict-free stride and
keeps the 16 B alignment of a staged half-row.

`tools/bench/gemv_gdn_projections.cu ship 20 --tokens 2048`, exclusive lock, one build an arm;
`ncu` on one `gemv_q8_rows_mma32_batched` launch (in_proj_qkv, grid 160 × 32, 80 stages):

| | 36 B (shipped) | 48 B (this commit) | |
|---|---:|---:|---|
| layer-slice tile | **4.950 ms** | **4.738 ms** | **1.045×** (47.72 → 49.86 TF) |
| in_proj_qkv / z / out | 2.314 / 1.340 / 1.296 | 2.232 / 1.277 / 1.228 | 1.037 / 1.049 / 1.055 |
| shared wavefronts | 106.37e6 | 78.40e6 | −26 % |
| shared **ld** bank conflicts | 26,284,474 | **102,791** | −99.6 % |
| shared st bank conflicts | 16,762,160 | 14,989,038 | −11 % |
| l1tex throughput | 69.02 % | 60.32 % | |
| instructions | 394.0e6 | 380.9e6 | −3.3 % |
| registers / blocks a SM / warps active | 72 / 7 / 57.54 % | 72 / 7 / 57.50 % | unchanged |

The control reproduces the recorded 47.75 TF / 4.947 ms at 4.950 ms (+0.06 %).

**Byte-identical, twice over.** Bench output `cmp` identical (38,797,312 bf16 words, md5
`f56eb2b25ab7600e37eb878137ee6bc7`) and the engine digest identical (below). The change is a shared
row stride: same values staged, same fragment layout, same fold order.

**What is left in the same kernel, and why it stops here.** The store side still has 14.99e6
conflicts (29.74e6 wavefronts against 14.75e6 ideal) and cannot be fixed at any stride: 16 rows ×
two 16 B halves = 32 words, and a stride that makes the loads conflict-free (stride/4 odd) maps the
32 store words onto only 8 bank groups, so ≥ 4 wavefronts a store instruction is structural. A
`uint4` (STS.128) store form was measured at 4.732 ms — 0.13 % and not worth the diff. The fold
(57.3 % of the instruction stream, 64 of 72 registers) and the 7-block occupancy it caps are the
remaining term, and its only structure is fold-free accumulation: **KLD +0.00895, dead**
(`gdn-foldfree-2026-12-16.md`).

## 2. The family accounting: where the 1.76× actually lives

Per **linear layer at 16,384 tokens**, from the 14:14 layer-cost run (`INFERNO_LAYER_COST=1
INFERNO_LAYER_FAMILY=1`, deviation ×2 for the 16k forward, 10 linear layers on rank 0):

| GDN kernel | ms/layer | share | term |
|---|---:|---:|---|
| `gemv_q8_rows_mma32_batched` | 40.76 → **38.94** | **49.2 %** | the three projections; **the Q8_1 fold** |
| `gdn_prefill_mma` | 29.94 | **36.1 %** | the 64-row serial solve (47 % of its warp stream) + the bf16 hi/lo split (30 %) |
| `model_gdn_prepare` | 3.16 | 3.8 % | byte-bound |
| `gdn_conv` | 2.68 | 3.2 % | byte-bound |
| `gemv_q8_quantize_rows_bf16` | 1.89 | 2.3 % | the activation plane, 2 per layer-slice |
| `gdn_gate_norm` | 1.52 | 1.8 % | byte-bound, 1.13× of its byte floor |
| `gemv_bf16_rows_tiled` | 1.47 | 1.8 % | the 48-wide `b`/`a` pair |
| `moe_convert_f32_rows` | 0.74 | 0.9 % | — |
| `model_cast_f32_bf16` | 0.54 | 0.6 % | — |
| `model_gdn_decay` | 0.08 | 0.1 % | — |
| **family** | **82.8 → 81.0** | | Σ4 2,980 → 2,915 (table: 2,941.8 → **2,877**) |

Read across, and this is the finding the brief asked for:

- **85.3 % of the family is two kernels and both are arithmetic-pinned.** The projection tile's
  floor is its own instruction stream (2.24×), which is the fold — a weight-format property, and its
  only removal is fold-free (measured KLD +0.00895, dead). The scan's floor is 2.33× its instruction
  count, and its two top terms reassociate (blocked solve, single-pass bf16) — with T=66 **0.05495
  against the 0.05568 bar (0.00073 of margin, the harness's own resolution 0.00003)** there is no
  room and no unmeasured room: prior notes priced the scan's byte-identical remainder at ≤ 6 % of
  its stream = ≤ 1.05× on a latency-bound loop.
- **The byte-identical remainder is 5 kernels holding 12 % of the family** (10.1 ms/layer): prepare
  and conv at 1.87× of their byte floor, gate+norm at 1.13×, the rest launch-scale. A perfect
  rewrite of all of it is −5 ms/layer = −180 ms Σ4 ≈ −22 ms of one rank's device, and the family
  would still be ~1.68× because the two arithmetic kernels do not move.
- **So the family's ratio is not a kernel-quality number.** Against basalt's 417 ms a 12-layer
  stage, 1.76× is: ~1.5× the fold (they run a per-row scale with no fold — a format we cannot adopt
  without the KLD arm) and ~1.9× the scan (their GDN solve is a different formulation). No
  byte-identical arm in this family reaches 1.05× of the **family**, and none reaches 1.5× of a
  kernel.

## 3. Provenance

| arm | command | result |
|---|---|---|
| control, bench | `tools/gpu-lock.sh ./ship_base ship 20 --tokens 2048` | 4.950 ms tile, 47.72 TF (recorded 4.947 / 47.75, +0.06 %) |
| this commit, bench | `tools/gpu-lock.sh ./ship_s48 ship 20 --tokens 2048 --dump …` | **4.738 ms**, 49.86 TF; dump `cmp` identical to the control's |
| counters | `ncu --kernel-name "regex:^gemv_q8_rows_mma32_batched$" --launch-count 1 --metrics l1tex__data_pipe_lsu_wavefronts_mem_shared.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{ld,st}.sum,smsp__inst_executed.sum,launch__registers_per_thread` | table §1 |
| digest, control | `INFERNO_MODEL_DIR=… INFERNO_SHARD_LOAD=1 INFERNO_DET_RUNS=2 cargo test --release --test real_determinism -- --nocapture` at `9f22e88` | `607a6925aca5728f` ×2, 0 of 248,320 logits differ |
| digest, this commit | same | **`607a6925aca5728f` ×2**, 0 of 248,320 logits differ |
| gate | `tools/gpu-lock.sh timeout 900 tools/lane-gate.sh` | see commit |

**Digest correction for the ledger.** The brief's `09e6f2e816247456` is the digest of the **0..11**
hyper two-term default (`3e1bb2c`). Shrinking that default to layers 0..5 (`335cee0`) moved the
digest and nothing re-ran it: the unmodified tree at `9f22e88` reads **`607a6925aca5728f`**, twice,
on the same invocation. `607a6925aca5728f` is the digest to quote for the shipped shape.

## Next step (one)

The family has no byte-identical arm left above 1.05× of a kernel; the next move is the parent's:
either spend quality margin on the scan's reassociation, or accept the fold (a weight-format
decision already measured at +0.00895 KLD) as the family's standing exclusion, and take the
remaining wall from the families with live terms (`hyper` 1.58×, `router` 2.52×, `shared_expert`
1.38×).
