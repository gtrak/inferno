# GDN family (Q2, lane L3): the two terms the family lives in, priced on the current tree — neither is cuttable byte-identically

2026-12-16, worktree at `37395a9`, branch `lane/w4a8-4x`. **No engine change was made.**
The family is 3,029 Σ and the brief's two candidates are `gemv_q8_rows_mma32_batched`
(1,463.1 Σ, 864 launches, the projections) and `gdn_prefill_mma` (1,068.9 Σ, 288 launches,
the scan). Both were profiled and priced on this tree at the shape the engine now launches
(walk 2,048); in both, the largest term is pinned by arithmetic, and the byte-identical
remainder does not reach 1.15×. That is the result, and it is why nothing is shipped.

## 1. The scan: the two terms are the serial solve (47 % of the stream) and the hi/lo split (30 %)

`gdn_prefill_mma` at the production shape (16,384 tokens, 48 v-heads x 64 cols, chunk 64),
`ncu --set detailed` on one launch, `-lineinfo`, `--import-source yes`, per-source-line
attribution summed from the SASS rows:

| term (gdn.cu lines) | warp-inst | share | stall samples | share |
|---|---:|---:|---:|---:|
| **forward substitution + intra-chunk output** (1410-1440 + `gdn_sum_lanes` 139/449 + `__syncwarp` 110) | 2,829.6M | **47.2 %** | 1,362,098 | **38.4 %** |
| **bf16 hi/lo split** (`gdn_split_pair` 158-174 + the inlined `F2F.BF16.F32` / `__bfloat162float` 563/657/669/680) | 1,807.2M | **30.1 %** | 874,605 | **24.6 %** |
| the MMA instruction itself (line 154) | 128.6M | 2.1 % | 374,438 | **10.5 %** |
| everything else (staging, expf epilogues, chunk skeleton) | 990.6M | 16.5 % | | |
| **launch** | **5,999.7M** | | **3,550,337** | |

The MMA line's 10.5 % of samples against 2.1 % of the stream is the operand-delivery wait
(short scoreboard), not tensor-pipe work — the pipe is 1.9 % of the stream, as recorded.

Ablation prices on the same binary (the recorded 16,384-token phase table, reproduced here
to 0.2 %): shipped FFMA `gdn_prefill` **44.576 ms** (recorded 44.546, +0.07 %),
`gdn_prefill_mma_state` **36.553** (36.581), `gdn_prefill_mma` **29.894** (29.842). So of the
29.894 ms a launch:

| phase | ms | share | form |
|---|---:|---:|---|
| state update `S = S e^cum + k_d^T v_new` | 9.38 | 31.4 % | tensor |
| **substitution + intra-chunk output** | **7.68** | **25.7 %** | FFMA, serial by construction |
| stage D (state read `q S`, `k S`) | 5.56 | 18.6 % | tensor |
| intra-chunk dot matrix | 4.16 | 13.9 % | tensor |
| cum/beta + staged key tile | 2.04 | 6.8 % | — |
| remainder | 1.04 | 3.5 % | — |

**Why the two top terms cannot be cut byte-identically.** The solve is `vnew[r] = vnew0[r] -
sum_{i<r} U[r][i] vnew[i]` for r = 0..63: each row depends on every earlier one, so any
blocked or tensor-core form reassociates the 64-row forward substitution. The intra-chunk
output (`row_acc[slot] += row_out[row][ahead] * fresh`) accumulates in ascending row order
per output element, so moving it to the tensor pipe reassociates it too. The hi/lo split is
the precision of the three bf16 contractions (hi + lo reproduces f32 to 2^-18); dropping a
pass, or a single-pass bf16 contraction, changes arithmetic. Every ≥1.5× route in this
kernel is therefore a **KLD arm**, which is the same conclusion `gdn-family-priced.md` §3b
reached and the same margin question §4 records.

**The byte-identical remainder, priced from this profile.** Three items, all arithmetic-free:

| item | stream share | how it was priced |
|---|---:|---|
| runtime integer division `index / k_head` in the key staging loop (line 1137: `MUFU.RCP` + the `SEL`/`LOP3` chain, 18 instructions a step, 16 steps a thread a chunk) | **1.9 %** (112.5M) | SASS attributed to the line; a `row`/`dim` decomposition removes it |
| the solve's per-step address arithmetic (`inner * vnew_stride` recomputed each unrolled step: ~2.5 of the 12 instructions a loop step, lines 1413-1415 = 1,237.8M) | **≤4.3 %** | instruction mix at the line, from the same report |
| the redundant `expf` (stage D recomputes `expf(cum[row])` in 1,024 thread-slots for 64 values; `chunk_decay` in 512 for 1) | **0.02 %** | 1,406 fewer `expf` a block-chunk / 32 |

Sum **≤6 % of the stream**, and the solve is latency-bound so it converts at a fraction of
its instruction share: **≤1.05× on the bench, ≈30-50 Σ, ≈10 ms of one rank's device** — inside
the shipped wall's own 22 ms p10-p90 spread, so no wall arm could resolve it (rule 14). Not
built.

The other recorded routes are unchanged and stay closed: the 64x64 UT matrix is recomputed by
6 blocks (3 v-heads x 2 column splits per key head), priced at **1.05-1.08×** (`gdn-family-
priced.md` §3c); 2 blocks/SM is **+113.7 % slower** and byte-identical (reproduced here:
95.255 against 44.576 ms, 0 of 100,663,296 out words and 0 of 786,432 state words differ);
the shared-memory bank pads are flat (0.06 %).

## 2. The projections: the fold caps occupancy, and the only ≥1.5× is a weight format

`gemv_q8_rows_mma32_batched` at the shape the engine now launches — **walk 2,048**, not the
4,096 the earlier pricing used (`tools/bench/gemv_gdn_projections.cu --tokens 2048 ship 20`):

| launch | n | k | tile ms | TFLOP/s | % of 219.37 |
|---|---:|---:|---:|---:|---:|
| `in_proj_qkv` | 10,240 | 2,560 | 2.308 | 46.53 | 21.2 |
| `in_proj_z` | 6,144 | 2,560 | 1.344 | 47.93 | 21.8 |
| `out_proj` | 2,560 | 6,144 | 1.296 | 49.73 | 22.7 |
| **layer-slice** | | | **4.947** | **47.75** | 21.8 |

47.75 TF at 2,048 tokens against 48.07 at 4,096 (recorded), i.e. **the tile is flat in M** —
2 x 712.4 ms = 1,424.8 ms of tile against the 1,463.1 Σ the engine records (launch overhead
and the 1.4 % the bench is cheaper by its own clock). So the walk change did not move the
kernel's rate, and the earlier tile table's negative result (every traffic arm worse at 4,096:
`t64r128` +0.2 %, `t128r64` +3.9 %, `t128r128` +20.8 %, `sts128` +4.8 % with spills) holds at
the shipped shape.

`ncu` on one 2,048-token launch, this tree: **L1/TEX 71.66 %**, **L2 69.84 %**, compute (SM)
48.55 %, issue slots busy 39.67 %, IPC 1.59, **72 registers -> block limit 7 a SM** (shared
limit 10, warps 12), achieved occupancy 57.49 % (27.6 warps of 48); shared wavefronts 101.7e6
against 62.4e6 ideal (1.63×). Stall budget (pcsamp, 241,921 samples): **MIO throttle 33.8 %**,
long scoreboard 17.6 %, barrier 13.1 %, not-selected 11.8 %, short scoreboard 6.5 %, selected
5.8 %, wait 5.7 %.
That is the recorded 4,096-token reading to within a point — **the limiter is the same at the
shape the engine runs**.

So the named term is unchanged: **the per-32-block Q8_1 fold** (57.3 % of the instruction
stream, and why 64 of 72 registers are the 32 f32 sums + 32 int32 block sums), which holds
occupancy at 7 blocks / 28 warps against a shared-memory cap of 10 blocks / 40 warps. The only
structure that deletes it is **fold-free accumulation** — one scale per output row and one per
token, the int32 accumulator running the whole `k` and folding once — priced at 1.25-1.35× /
**−400 ms Σ**. It is not a kernel tweak: it changes the dense int8 scale layout
(`weights/dense_int8.zig` + `copyConvertedQ8` + `Q8Matrix.check` + the placement's slot sizing),
needs a per-token activation quantiser, a new kernel entry, and a KLD arm. That is a
quantisation-granularity decision, and it is the parent's (rule 39: replacement, not tuning).

**The one fact that makes it worth a decision:** the attribution sweep reads
`INFERNO_DENSE_INT8_MMA=0` at **Δ 0.00000** KLD (0.05522 against the 0.05522 control, T=512,
100 chunks) — the dense int8 quantisation currently contributes nothing measurable to the
quality number, so a coarser per-row scale is not obviously expensive. It is a hypothesis to
measure with a KLD arm, not a claim.

## 3. Why this lane ships no arithmetic arm

The shipped tree fails the quality bar: **T=66 0.05613 against 0.05568 = 0.00045 outside**,
and `PLAN-quality-perf-2026-12-16.md` §3 spends the whole reclaim (expert bf16 −0.00028,
hyper single-term per layer −0.00017) to reach the bar. There is **zero margin** for one more
arithmetic change tonight, so a fold-free or a reassociated-solve arm could not be quoted as
passing whatever it measured. That is the binding constraint, and it is already recorded
(`gdn-family-priced.md` §4).

## Provenance

| arm | command | result |
|---|---|---|
| control reproduction, scan | `tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0 /tmp/l3/gdn_prefill_shape --tokens 16384 20` | shipped **44.576** (recorded 44.546, +0.07 %), `mma_state` **36.553** (36.581), `mma` **29.894** (29.842, +0.17 %) |
| 2-blocks arm | same bench, variant A | **95.255** (+113.7 %), 0 out words and 0 state words differ |
| counters, scan | `ncu --kernel-name "regex:^gdn_prefill_mma$" --launch-count 1 --set detailed --import-source yes` on `gdn_prefill_shape.cu` built `-lineinfo` | table §1 (5,999.7M warp-inst, 3,550,337 samples) |
| projections at the shipped walk | `tools/gpu-lock.sh ... /tmp/l3/gemv_gdn_projections ship 20 --tokens 2048` | 47.75 TF a layer-slice, 4.947 ms |
| counters, projections | `ncu --kernel-name "regex:^gemv_q8_rows_mma32_batched$" --launch-count 1 --set detailed` at `--tokens 2048` | L1 71.66 / L2 69.84 / tensor 21.11 %, 72 regs, 7 blocks, MIO throttle 34.3 % |
| clocks / state | SM 2.64 GHz, DRAM 15.29 GHz, whole box locked for every arm, no co-tenant during the runs (a decode arm started after the last one) | |

## Next step (one)

Operator/parent decision on the **fold-free dense int8 arm**: per-output-row weight scale +
per-token activation scale, −400 ms Σ at 1.25-1.35× — the largest single KLD-free-bound cut
left in the family, and one that needs the quality margin to exist first. Everything else in
the family is ≤1.08× byte-identical or reassociates arithmetic.
