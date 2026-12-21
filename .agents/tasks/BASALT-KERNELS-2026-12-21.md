# W19-KERNELSURVEY — basalt's kernel mechanisms against our measured room

Lane W19-KERNELSURVEY (slot-20), branch `lane/w19-kernelsurvey` off trunk `3a10f4a`,
2026-12-21. **Read-only documentation lane:** no GPU work, no lock, no source changes.

**Sources surveyed.** Basalt source at `/home/gary/opt/basalt/git` (`009e501a`,
2026-11-23, 0.5.6-era tree; the worktree has uncommitted prefill/flags edits, none in
`src/models/qwen4exp/kernels/` or `src/kernels/cuda/`); docs under `docs/` and the lab
notebook `/home/gary/opt/basalt/pp4.md` (2026-11-02/03).

**Provenance flag that matters for every "theirs" number.** The binary measured on
this box on 2026-12-19 (`.agents/tasks/BASALT-MEASURED-2026-12-19.md`) is
`v0.2.0-14-gebe016fc` (**2026-11-02**); `pp4.md` is from the same date and describes
that build. The source tree read here is **three weeks newer** (0.5.6, with
`dense_tc`, `mid_chain`, cluster GDN, persistent `hc_fused`, TMA, PDL chaining). So
their mechanisms below are what the *current source* does; their measured rates are
labelled with the build they came from (`pp4.md` = 0.2.0-era on this box; `docs/
changelog/0.5.5–0.5.6` and `docs/precision/qwen38-flash-next.md` = their later docs,
mostly RTX 5090-based except where stated).

**Our numbers are from the room tables only:** `.agents/tasks/w18-verifyroom-2026-12-20.md`
§2 (tokens=3 verify forward, trunk `68010cd`, 1,208 launches, recorded 28.375 ms,
bracket 3.443, **net 24.932 ms**, floor 16.858, **room +8.075 ms**, 320.7 GB/s = 67.6 %
of the 474.3 GB/s ceiling; note the 4-rank parallel head band overcounts the wall by
1.131 ms, serial-equivalent net 23.80 / floor 15.79 / room 8.01) and `.agents/tasks/
w18-baseroom-2026-12-20.md` §2 (1-row decode, trunk `4c607b6`, 1,083 launches,
**net 16.421 ms**, floor 13.430, **room +2.991 ms**, 387.9 GB/s = 81.8 %). Their bench
ceiling is **448 GB/s** (`pp4.md` §0); ours is **474.3 GB/s** (`hbm_read_ceiling.cu`).
W18's landed items (between the two tables) reduce `gemv_q8_rows_shared_f16` by
−0.398 ms, `gemv_q8_rows_f32x_f16` by −0.156 ms, `ew_hyper_up_bf16_rows_streams4` by
−0.157 ms; those are noted where they matter.

**The one-line answer.** What basalt has on the `k+1`-row verify path that we do not
is a *class* of kernel, not a tuning knob:

| axis | ours (verify rows, tokens 2..9) | theirs (verify window, T 1..8) |
|---|---|---|
| dense projections | FFMA `gemv_q8_rows_*` | int8 tensor-core MMA `mma.sync.m16n8k32`, 16×8 tile (`dense_tc`) |
| routed experts | FFMA `gemv_nvfp4_f32_split_grouped_*_rows` (f32 act × E2M1 via `cvt.f16x2.e2m1x2`) | W4A8 q8_1 act × E2M1 via int8 **dp4a** with multi-row weight reuse (`dec_moe`) |
| hyper | FFMA `ew_hyper_*_rows*` (bf16) | persistent queue kernel `hc_fused` (int8 copies + two-term f16 MMA up + router + top10 in one launch) |
| GDN recurrence | `gdn_decode_reg_state_rows`: 48 blocks × 128 threads, 128 state regs/thread, rows looped, norm per row | `gdn_window` `rec_kernel`: 4-CTA cluster per head (192 blocks), 32 state regs/thread, 4-way k-split, all rows' conv/norm staged first, norm+q8_1 epilogue after, commit separate |
| attention | per-row `attn_prefill_row` (FFMA streaming, 36 launches) | 64-cell chunk flash `mma.sync.m16n8k16` f16 (`qsa_dec_attn`) |
| layer middle | one launch per projection/op (1,208 launches in the verify forward) | `mid_chain` persistent kernel: qkv+z pair → recurrence → out proj in one launch per GDN layer; PDL-chained; 225 PDL launches for a captured 1-token window in the 0.2.0 build |

Our MMA/quantised kernels exist and ship (`gemv_q8_rows_mma32_staged` int8 dense MMA,
`moe_grouped_gemm_inplace` fp4x2 experts, `ew_hyper_mma_single_bf16` hyper one-term MMA),
but every one of them is gated at **tokens ≥ 16/64** (prefill); the verify rows form
deliberately runs FFMA (`decodeForm(tokens)` routes to `*_rows*` FFMA kernels, experts
`routedPrefillPath` returns `.gemv`, hyper `hyperMmaPreferred` needs `tokens >= 64`,
attention `attn_prefill_rows` is off by default for verify). The verify room table
(+8.075 ms) is mostly that gap.

---

## 1. GDN decode (+ prompt / commit)

Files: `src/models/qwen4exp/kernels/fused_gdn.cu`, `gdn.cu`, `src/kernels/cuda/
gdn_window.cu`, `gdn_prompt.cu`, `gdn_commit.cu`, `verify_kernels.cu` (multi-row
forms), `native_gdn.cu` / `native_gdn_preprocess.cu` (llama.cpp fallback).
**Note:** `fused_gr.cu` and `gr.cu` in the same directory are the gated-residual
**hyper-connection** read, not GDN (see §5); the brief's file list grouped them with
GDN by name — they are counted under hyper.

**Their mechanism.**

* *1-row decode (`fused_gdn.cu`, 0.2.0-era default).* Three launches per layer:
  `gdn_conv_l2` (4-tap conv + SiLU + L2 norm of q/k folded into one pass; one
  128-thread block per 128-channel chunk, grid `C/128`); `gdn_ab` (alpha/beta BF16
  GEMV, 256-thread block, 8 rows/block, one warp per output row, 32 lanes stride
  `k/8` in `uint4` = 8 bf16, softplus/sigmoid epilogue fused); `gdn_step_norm`
  (grid `h_v` = 48 blocks of 128×4 threads; thread `(rg ∈ 0..3, col)` holds 32 state
  rows `r = rg*32..+31` of value column `col` as `float s[32]` in registers; 4-way
  `kv` reduction through shared `red[4][128]`; decay-before-update per the reference;
  output readout + sum-of-squares butterfly + gated RMS norm with `gamma` and
  `sigmoid(z)` in the same kernel).
* *Verify/window rows (`gdn_window.cu` `rec_kernel<MAXT, NJ>`).* **A 4-CTA cluster
  (`__cluster_dims__(4,1,1)`, 128 threads each) per value head** = 192 blocks for 48
  heads on 36 SMs. Block `rank` owns state columns `[32r, 32r+32)`; thread
  `(rg=warp, lane)` owns rows `[32rg, 32rg+32)` of column `32r + lane` — **32 state
  floats a thread instead of 128**. All T tokens' conv + SiLU + L2 norms are computed
  *before* the recurrence (q/k/v/gates staged into shared, one token-row per warp
  step), alpha/beta weight rows are `cp.async`ed to shared, gates are computed
  rank-parallel (rank 0 alpha, rank 1 beta) and exchanged through distributed shared
  memory (`map_shared_rank`); the recurrence loop over T then costs only the 4-way
  `kv` and `o` reductions (one shared/DSM write + barrier per token), state stays in
  registers across every row and is **not** written for the window (optional
  `state_out` capture + conv history update); the head's sum-of-squares is exchanged
  via DSM and the **gated RMS norm + q8_1 output quantise runs afterwards** (one warp
  per token). PDL `pdl_launch_dependents`/`pdl_wait` lets the next projection stage
  its weights; `rec_split_kernel` is the same body without clusters (multi-GPU head
  split); `rec_seg_kernel` runs a segmented `SegRow` table for batched windows;
  templates by `MAXT` and `NJ = n_embd/256` (2/4/8/16 rows).
* *Commit (`gdn_commit.cu` + `verify_kernels.cu`).* State-only
  `gdn_step_commit_kernel`: 48 heads × 4 column blocks of 32 (192 blocks, 128
  threads, 32 state regs/thread) replays the recurrence and writes state once at
  window commit; `gdn_commit_layers` is a persistent claim/drain kernel
  (`CommitPre` double-buffered item prefetch, `atomicAdd(claim)`), plus
  `gdn_commit_lazy_kernel` whose 32 blocks read ahead into L2 (`prefetch.global.L2`,
  128 KiB steps) and a bounded `wait_abort` wait instead of a trap.
* *Prompt (`gdn_prompt.cu`).* 16-token chunks: a prepare kernel per (chunk, value
  head) builds the L2-normed BF16 q/k packet, the within-chunk solve
  `(I+L)^{-1} diag(beta)`, decayed q·k products and cumulative decays; the chunk
  kernel carries the FP32 state with TF32/BF16 `mma.sync.m16n8k16` for `K·S`, `Q·S`
  and `S = decay·S + Kᵀ diag(suffix) Δ`; 256 threads, `cp.async`, XOR-swizzled
  packets for bank-free `ldmatrix`.

**Their reported rate.** Not published per kernel. `pp4.md`'s window decomposition
(22.68 ms GPU work per window, 4 stages, T≈2.33; T=1 step 16.3–16.6 ms/token measured
on their 0.2.0 build on this box for the auto/expert-tier default, 16.8–17.0 for the
served production config) has no GDN line; those end-to-end numbers are the only
rate. Their docs claim GDN prompt "output depends on where the 16-token grid falls
(about 1e-3 relative)".

**Our kernel + our room.**

| kernel (family) | launches | net ms (rows 3) | floor | room | GB/s | %ceil |
|---|---:|---:|---:|---:|---:|---:|
| `gdn_decode_reg_state_rows` | 36 | 1.214 | 0.478 | **+0.737** | 186.5 | 39.3 |
| `gemv_q8_rows_shared_f16` (GDN qkv/z/out) | 108 | 5.638 | 4.651 | +0.987 | 391.2 | 82.5 |
| `gemv_bf16_rows_split` (GDN a/b gates) | 36 | 0.255 | 0.037 | +0.218 | 69.3 | 14.6 |
| `model_gdn_decode_prologue_rows` | 36 | 0.084 | — | — | — | — |

(1-row base: `gdn_decode_reg_state` 0.469 net vs 0.478 floor, **−0.008 room / 101.8 %**
— already at the ceiling; `gemv_q8_rows_f16` 5.066 net / 0.415 room / 91.8 %;
`gemv_bf16_rows_split` 0.250 net / 0.213 room / 14.9 %.) W18-VERIFYROOM's landed items
move `gemv_q8_rows_shared_f16` to 5.240 (−0.398), room ≈0.59.

Our recurrence mechanism (`core/src/kernels/gdn.cu` `gdn_decode_reg_state_rows`):
one 128-thread block per value head (48 blocks on 36 SMs → 2 waves), thread `column`
owns the whole 128-deep state column as `float state_reg[128]` (168 regs/thread after
W17's spill fix, 0 spills), loops `token 0..T` inside the block with 3
`__syncthreads()` per token, and runs the gated RMS norm **inside each row's loop**;
W15-GDNROW's attribution: at rows 3 the family grows +1.74 ms over 1 row = recurrence
+1.013 (58 %), q8 projections +0.672 (39 %), prologue +0.058 (3 %); per-row serial
work ≈0.27 ms/row (three 128-deep dependent FMAs + 3 barriers + gate norm) + ~0.07 ms
shadow stores, and the last-row shadow was cut there. Our state layout is
`[head][k][v]` with `v` contiguous (`state[head*k*v + dim*v_head + column]`); theirs is
`[i][h_v][j]`. (The per-row q8 projections at 3 rows sit at 82.5 %; that room, ≈0.59
ms after W18, is *projection* FFMA work, not the recurrence.)

**Portability.**

* The recurrence mapping ports cleanly to our kernel/layout. The cluster is only
  needed because their 4 blocks split a head's **128 columns** (32 columns each), and
  the gated RMS-norm sum of squares is a cross-column reduction. A cluster-free form
  keeps one **512-thread block per value head** (4 row-group warps × 4 column-slice
  warps = 16 warps; thread `(rg, col)` holds 32 state floats of its column's rows
  `[32rg, 32rg+32)`): 48 blocks of 512 threads with ~50–60 registers fit two blocks
  per SM, so all 48 blocks are resident in one wave on 36 SMs (12 SMs host two), every
  reduction (4-way `kv`/`o`, norm sum) is in-block shared memory, and the FMA chains
  are 32 deep instead of 128. Pre-stage all T rows' query/key/conv/gates before the
  loop, defer the gated RMS norm + output to after the loop, write state once (and
  keep our restore-point shadow contract). The 4-CTA cluster + DSM version is a
  refinement for 192 one-wave blocks, not a prerequisite.
* **Arithmetic:** the 4-way k-split changes the fp32 summation order of `kv`, `o` and
  the state update (not bit-identical to our sequential 128-deep loop). Everything
  else (staging, deferred norm, 32-register layout, single state write) preserves
  arithmetic. Rule 20: an arithmetic change owes a KLD arm; on this fp32 reordering
  the risk is tiny but it is still an arm, not a free swap. A bit-identical variant
  (keep 128-deep per-column order, only cut block shape / defer norm) is possible but
  does not shorten the chain and recovers only part of the room.
* Expected gain bounded by our room: **≤0.737 ms at tokens=3** (the floor already
  includes the state read+write). Realistically 0.4–0.6 ms if the 32-deep chains and
  better block shape do what their comment says (their `gdn.cu` records that MAX_H=8
  → 24 blocks of 32 threads was the latency-bound failure mode and MAX_H=1 → 192
  blocks was the fix; the window kernel starts from that lesson). At B's depth mix
  (1 k=1 + 7 k=2) ≈ −0.4 ms/round ≈ **+1.4–1.5 t/s**; 1-row base is untouched
  (already at floor).
* Effort: **1.5–3 days** (kernel rewrite in `gdn.cu` + launch shape in `gdn.zig` +
  rows bit-identity/parity tests; plus a small KLD arm if the k-split ships). The
  cluster + DSM + commit-lazy machinery is another 1–2 days and not needed for the
  room.

**Verdict: read-and-reimplement (priority 2).** Port the 4-row-group / 32-register /
all-rows-pre-staged / deferred-norm recurrence (cluster-free, 512-thread block per
head first, 4-CTA cluster later if useful), keep our commit/restore-point contract,
KLD-arm the k-split. Skip `rec_split`, lazy commit and chunked prompt variants (our
prefill GDN already has MMA + blocked solve default; not where the room is).

---

## 2. QSA attention + indexer

Files: `qsa_dec_attn.cu`, `qsa_dec_fused.cu`, `qsa_prompt_attn.cu`, `qsa_select.cu`,
`native_qsa_indexer.cu`, `qsa.cu`, `src/kernels/cuda/gqa_attn.cu`; headers
`qsa_dec_attn.hpp`, `qsa_select.hpp`.

**Their mechanism.**

* *Decode/window attention (`qsa_dec_attn.cu`).* `CHUNK = 64` cells; one 256-thread
  block per `(chunk, kv_head, query)`, grid `(n_chunks, n_kv_heads, n_q)`.
  `ChunkSmem` stages the chunk's K/V rows (fp16 or int8+per-64 f16 scales) and the 12
  query heads in shared via `cp.async`; scores and `P·V` run on **`mma.sync.m16n8k16
  f16×f16→f32`** (12 heads packed in the m16 rows, q rows 12–15 zero), online softmax
  per chunk, then `attn_merge_v2` merges chunk partials (one block per head/query)
  and folds the sigmoid gate + q8_1 quantise of the gated rows (`q_full`, `xq`).
  `draft_attn_chunk`/`draft_merge` is the T≤8 draft-layer form with double-buffered
  `DT=64` tiles and `draft_tpc` chunks/CTA by width. `QsaSegTable` gives per-row
  slots for batched windows.
* *Prompt attention (`qsa_prompt_attn.cu`).* `m16n8k16` f16 MMA with a power-of-two
  prescale and hi/lo f16 split of q (rows 12–15 zero); int8 KV widened exactly to f16
  with the mantissa-bias trick (`1024 + (c+128) - 1152`); 32-cell chunks, 128 threads.
* *Indexer projection / append (`src/models/qwen4exp/decode/layer.cpp`,
  `native_qsa_indexer.cu`, `qsa_dec_fused.cu`).* Indexer q/k projections go through
  the dense `gemv_quantized`/`project_bf16` path (see §6); `native_qsa_indexer_append`
  / `commit_layers` / `commit_seg` pool blocks in **fp64** with fixed order, rotate
  per block completion, keep a `tail` snapshot and the spare key; `qsa_dec_fused.cu`
  fuses K norm + RoPE + int8 K/V pool append + indexer append (`kv_post_kernel`) and
  Q norm + RoPE + indexer q norm/rope (`q_post_kernel`), one 256-thread block per row
  (or row×head).
* *Selection (`qsa_select.cu`).* `qsa_block_scores`: one warp per (query, block), FP32
  dot over 4 indexer heads × 128 dims, ReLU per head summed, `dead` tail block scored
  separately; a 3×TF32 `mma.sync.m16n8k8` tile variant for prompt (different summation
  order, documented as not bitwise); `qsa_block_topk`: one block per query, 4-pass
  8-bit **radix threshold** over block scores (each block weighted by its cell count
  R=4), then emits cells ascending with ties to the lowest index — provably the same
  set as `(score desc, index asc)`; 1024-thread register variant reads keys once; an
  8-CTA-per-query cluster variant for many queries; `qsa.cu` keeps the old
  one-block-per-head `qsa_attend`, FP64 `qsa_index` and 32-pass bit-serial `topk` as
  reference.
* *Generic GQA (`gqa_attn.cu`).* For non-QSA models: decode `decode_mma_kernel`
  (128 threads, 32-cell chunks, `kDecSplits=64` round-robin per kv head, merge), prompt
  f16/i8 kernels, PDL chaining.

**Their reported rate.** No per-family rate in their docs or `pp4.md`. Claims:
`docs/changelog/0.5.6.md` — "a 3-row window runs the fused window attention" and
"Flash-Next: the wide QSA threshold selection of long prompts scans with every warp";
`docs/precision/qwen38-flash-next.md` — prompt attention "output within 1.5e-3 of an
FP64 reference", "fp16 against fp32 indexer keys (below 2,048 tokens): 0, 25,500 of
25,500 rows equal". Our measurement of their 0.2.0 build on this box: decode
16.3–16.6 ms/token overall, 225 captured PDL launches for the 1-token window.

**Our kernel + our room.**

| kernel (family) | launches | net ms (rows 3) | floor | room | GB/s | %ceil |
|---|---:|---:|---:|---:|---:|---:|
| `gemv_q8_qsplit_f32x_shared_rows2_f16` (qsa q_proj+q_gate) | 12 | 1.017 | 0.846 | +0.171 | 394.5 | 83.2 |
| `indexer_project_staged` | 12 | 0.230 | 0.083 | +0.147 | 171.1 | 36.1 |
| `attn_prefill_row` | 36 | 0.249 | 0.106* | +0.143 | 201.8 | 42.5 |
| `gemv_q8_rows_f32x_split_f16` (qsa k/v proj) | 24 | 0.173 | 0.070 | +0.102 | 193.6 | 40.8 |
| `model_cast_f32_bf16` | 12 | (fixed pool) | — | +0.042 | — | — |
| selection / rope / norm / append kernels | in "remaining 22" | ≤0.058 ea, 0.40 total | — | — | — | — |

*`attn_prefill_row`'s floor uses the 2,048-key bytes; the recorded forward is at
STEPS=96 (~100-token context), so its floor is an upper bound and the real room at
this context is launch + short-context attention. At 1-row base (4k context):
`attn_prefill_row` 12 launches, 0.133 net, 4.2 MB, floor 0.009, room **+0.124**
(31.7 GB/s, 6.7 % — pure launch/latency at this byte count); `indexer_project_staged`
0.113 net / 0.030 room (347 GB/s, 73.2 %); `gemv_q8_qsplit_f32x_f16` 0.928 / 0.082
(432 GB/s, 91.1 %).

Our kernels (`core/src/kernels/attention.cu`): `attn_prefill_row(_f16)` is one warp
per query head streaming online-softmax over the gathered key list — **FFMA, not MMA**
— and the verify rows path launches it **once per row** (36 launches at tokens=3).
`attn_prefill_rows(_f16)` — the `m16n8k16` MMA tile form with the m-extent over rows —
**exists and is tested**, and `exec.zig:17018` exposes `INFERNO_QSA_ATTN_ROWS` to send
the verify rows through it; default is the per-row launch (the w16-verifyform fixed
pool counted `attn_prefill_row` 12→24→36). `indexer_project_staged` is our staged
indexer projection GEMV (12 launches; 36 % of ceiling at rows 3 vs 73 % at 1 row — the
staged rows form is 2× below its own 1-row rate). Selection kernels
(`indexer_block_scores`, `indexer_select`, `indexer_group_topk`, `indexer_expand`)
exist and sit below the table's cutoff at short context; at long context they matter
(not in the base 4k table's top rooms either).

**Portability.**

* *Attention:* enabling the existing MMA rows kernel for verify is a dispatch/A-B
  change, not a new kernel. It should close a large fraction of the 0.143 ms rows
  room if the tile efficiency holds at 3 rows (and more at 4k context where keys are
  many). **Arithmetic:** the rows kernel groups the arithmetic differently (MMA tile
  with fp16 P against the streaming f32 softmax — `attention.zig`'s
  `checkRowsAgainstPerRow` measures how far apart they are; it is not a bit-identity
  test), so moving verify to it is an arithmetic change and owes a KLD/quality arm
  (rule 20). The same MMA arithmetic already runs in our chunked prefill.
* *`qsa_dec_fused` fusion:* merging k/v post (norm+rope+pool append+indexer append)
  and q post into one block each removes a few small launches per layer. At the
  recorded context the remaining kernel pool is only 0.40 ms total, so this is ≤0.05
  ms. Bit-identical if the same per-element expressions/order are kept.
* *Selector rewrite (radix + TC 3×TF32 + cluster):* not justified by the recorded
  rooms at short context. Only consider after a long-context (4k+ or
  128k/256k) room measurement names indexer selection as a top term; their TC 3×TF32
  scores are documented as *not* bitwise (another summation order), so they owe a
  KLD-quality argument (score-only selection near ties) that their own note accepts
  only because floating scores have no exact tie guarantee.
* *`gqa_attn` chunk flash MMA* is the right pattern for decode attention at long
  context; our `attn_prefill_row` (FFMA streaming) is what the 1-row base pays 0.124
  ms room for at 4k. Worth measuring at 4k context under the rule-44 price before
  building.
* Expected gain bounded by our room: rows ≈ **0.20 ms** in attention/post
  (attn 0.143 + cast 0.042) + ≤0.05 fusion; `indexer_project_staged` 0.147, qsa k/v
  0.102 and qsplit 0.171 are dense GEMV rows counted in §6. 1-row base ≈ **0.15 ms**
  (attn 0.124 + indexer proj 0.030).
* Effort: **0.5–1 day** to enable/validate `attn_prefill_rows` for verify (+A/B);
  **1–2 days** for the fused post kernel; **3+ days** for a chunk-flash decode
  attention at long context; selector rewrite **skip**.

**Verdict: read-and-reimplement selectively.** First: flip/validate our existing
`attn_prefill_rows` MMA for verify (KLD/quality arm owed for the arithmetic change)
and close `indexer_project_staged`'s rows-form deficit (the small-N dense tile of §6
can take it); together 0.29 ms of measured room. Second: one fused q/k post kernel
modelled on `qsa_dec_fused.cu` (bit-identical). Skip the selector/cluster rewrite and
`qsa.cu`/`gqa_attn` until a long-context room table makes them a top term.

---

## 3. Routed experts NVFP4

Files: `src/models/qwen4exp/kernels/dec_moe.cu`, `dec_moe.cuh`,
`dec_moe_kernels.cuh`, `dec_moe_host.cuh`, `dec_moe_prelude.cuh`, `dec_moe_peer.cuh`,
`pk_moe.cuh`, `native_moe.cu`, `s2_expert_grouped.cu`, plus
`src/kernels/cuda/iq_kernels.cu` (the `block_nvfp4` dot / split / sub-warp row dots).

**Their mechanism.**

* *Format / arithmetic.* NVIDIA's NVFP4 codes and UE4M3 per-16 scales are kept bit for
  bit in the blob: `block_nvfp4` = 64 values (32 B E2M1 nibbles + 4 B UE4M3 per-16
  scales = 4.5 bits/weight) plus a **16-byte per-matrix FP32 tail** `{s_gate, s_up,
  s_down, 0}` in the blob (`expert_out_scale`). Decode is **W4A8**: activations are
  quantised to **q8_1** (`block_q8_1` = half2 `{d, d·sum}` + 32 int8 = 36 B per 32
  values; `dm_route_kernel` writes the device rows and mapped copies for peers while
  the router runs). `vec_dot_nvfp4_q8_1`: per 16-value sub-block, `get_int_from_table_16`
  turns E2M1 nibbles into int8 LUT values (`kvalues_fp4`), `__dp4a` gives an exact
  int32 sum, scaled in f32 by `d8 · d4`; the per-expert FP32 tail multiplies once at
  the output. Their own doc (`docs/precision/qwen38-flash-next.md`) lists this as the
  decode gate arithmetic and measures W4A8 lossless (+0.0002 KLD, CI includes 0).
* *Row shape / multi-row reuse.* `row_dot_multi<TY, NC>`: a row of K is walked one
  warp (lane-strided "calls", one call per 32/64-value block), the weight call loaded
  **once** and applied to up to `NC = 4` token activations (`GRP_NC`); the same calls
  in the same order for each activation (`exact_n` specialisations for n = 1, 2).
  `rows_dot_multi<TY, NC, NR>` shares the loop over `NR` rows a warp (up to 3 weight
  loads/row issued before the adds). Down projection at n_ff = 640 uses the 8-lane
  sub-warp row dot (`row_dot_40_sub8`, 4 rows/warp, 32 rows per 256-thread block);
  gate/up pairs use `gu2::pair` (two interleaved rows a warp: gate then up in the blob).
* *Launch / plan / tier machinery.* The verify window's MoE tail is
  `dm_route_kernel` (group plan for VRAM/peer/CPU/SSD kinds + q8_1 quantise + q8_1
  mapped copies + doorbell/ring header + shared-expert gate partial; PDL-triggered into
  the router tail) → `dm_glue_gu1_kernel` / `dm_glue_gu_kernel` (persistent item-claim
  gate/up blocks, 256 threads, 4 blocks/SM, `pdl_wait`, item counter) → SwiGLU + q8_1
  of the intermediate **in shared** (`dm_swiglu_q8`, one group's rows in `hq` shared) →
  down items (`dm_down_item`, `kDmSpan` columns/item) → combine in the same persistent
  kernel or `dm_combine4_kernel` / `pk_moe_kernel`. The peer/CPU/SSD tiers have ring
  hand-off kernels (`dm_stage_kernel`, `dm_wait_kernel`, `dm_wait_ge`,
  `dm_arrive`, `dm_grid_sync`), a TMA variant (`dm_vram_tma_kernel`), and a
  `pk_moe_kernel` that fuses gate/up → SwiGLU → q8_1 → down → combine+shared in one
  persistent kernel (256 threads, 2 blocks/SM, 64-column combine spans). Route kinds
  are computed on device (`dm_group_keys`); the host only writes the plan pointers.
* *Prefill variants.* `s2_expert_grouped.cu` is the S-family GGUF grouped expert
  (interleaved gate/up row-slot blob, int8×int8 dp4a, fp16 scale per 32/64, one warp
  per row, gate-major output then SwiGLU/quantise). Not our format; their NVFP4 prompt
  uses MMQ int8 (W4A8) for small chunks and FP4 block-scaled tensor cores (W4A4,
  two-term activations ≈8 bits) from 1,024-token chunks (docs precision).

**Their reported rate.** `pp4.md` (§ "kernel work: … MoE"), measured on the
0.2.0-era binary on this box: **MoE expert reads 466 GB/s = 104 % of their 448 GB/s
bench peak** at a 2.33-token window ("22.7 distinct experts a layer-window, 2.75 MB of
gate/up+down rows each = 62 MB"), verdict "saturated; the MoE read cannot be
improved" — the bytes are routing-driven and the row dot's re-read hits L1/L2. Their
precision doc: W4A8 +0.0002 KLD lossless; FP4 prompt path vs MMQ +0.0018 on 2,049-token
prompts, unresolved at 8,193.

**Our kernel + our room.**

| kernel (family) | launches | net ms rows 3 | floor | room | GB/s | %ceil | 1-row room |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gemv_nvfp4_f32_split_grouped_gate_up_rows` | 48 | 4.509 | 4.174 | **+0.335** | 439.0 | 92.6 | +0.230 |
| `gemv_nvfp4_f32_split_grouped_rows` (down) | 48 | 2.360 | 2.087 | **+0.273** | 419.4 | 88.4 | +0.082 |
| `model_moe_combine` | 48 | 0.183 | 0.031 | +0.152 | 80.5 | 17.0 | +0.171 |
| `moe_route_resolve` | 48 | 0.038 | 0.006 | +0.038 | 68.8 | 14.5 | (in 1-row table) |

(1-row base: gate_up 2.096 net / 422.1 GB/s / 89.0 %; down 1.015 net / 436.0 / 91.9 %.)

Our mechanism (`gemv.cu`, `gemv.zig`, `moe.zig`): checkpoint-packed NVFP4 blocks of
32 (16 B E2M1 nibbles + 2 B E4M3 per-16 scales) + per-tensor scale; **f32 activations**
staged into a 36-float-stride shared tile; E2M1 decoded with the hardware
`cvt.rn.f16x2.e2m1x2` then `fmaf` in f32; 8-lane row groups, 32-row blocks, gate/up
fused into one launch reading both matrices per row (`gemv_nvfp4_f32_grouped_gate_up_
rows_body<kRows>`), rows 1/2/3 or a 4-row tile, `blockIdx.y` = group with a stride over
row blocks; a device-counted grid variant for the no-readback route. Combine is a
separate 48-launch kernel (0.183 ms, room 0.152) reading the 10 expert rows + shared;
route resolve is a device scan (0.038). Our prefill experts already ship two-term
block-scaled FP4 MMA (`moe_grouped_gemm_inplace`, default, `moe.mma_rows = 16`,
`tokens % 16 == 0`), and the `q8` rung (`expert_int8_mma.cu`) implements W4A8 int8 MMA
for tokens ≥ 16; but `routedPrefillPath` forces `.gemv` whenever
`decodeForm(tokens)` — i.e. **all verify rows 2..9 run the FFMA rows GEMV**.

**Portability.**

* The mechanism difference at rows 2..9 is the **instruction/pipe**: our E2M1×f32
  path issues ~2× the arithmetic instructions of their E2M1-doubled-to-int8 × q8_1
  `dp4a` (per 32 values: theirs 8 `dp4a` + one scale multiply, ours 4 hardware
  `cvt.f16x2.e2m1x2` + 32 `fmaf`), and our activation read is 4 B/value vs their 1 B.
  That is why they reach 466 GB/s (over their 448 bench) while we sit at 419–439 GB/s
  (88–93 % of 474.3). Their multi-row reuse (`NC` activations per weight call) and
  8-lane down sub-warp we already do in spirit (`kRows` tile, `lanes_per_row=8`).
* A port means a **W4A8 q8_1 activation path for the grouped rows GEMV** (either
  dp4a or the existing `expert_int8_mma` int8 MMA tiled at N ≤ 8 rows), plus a q8_1
  quantiser for the row activations (their `dm_route_kernel` fuses it; we would need a
  small quantise launch or fold it into the previous RoPE/norm/combine kernel).
  **Arithmetic changes** (f32 activations → int8 q8_1 per 32; int exact per 16 vs f32
  FMA) → **rule 20 KLD arm owed**. Their own measurement (+0.0002, lossless) is on
  their pack; ours must be measured. The tree already carries both sides of the
  contract (`expert_int8_mma.cu`'s quantiser and Q8_1 kernels), so this is mostly
  tile/dispatch work.
* Expected gain bounded by our room: **≤0.608 ms at rows 3** (0.335 + 0.273; 0.312 at
  1-row). If dp4a hits ~97 % of the 474.3 ceiling (their 104 % of 448 is ~98 % of a
  real 448), that is ~0.45 ms at rows 3. Folding combine into the down launch is
  another 0.152 ms (their `pk_moe`/`dm_combine4` do this; bit-identical sum order +
  shared added last is easy to pin). Total ~0.6 ms ≈ **+2 t/s** at B's mix.
* Effort: **2–4 days** for a W4A8 rows path (dp4a or int8-MMA small-N + quantiser +
  rows parity tests) and **1 day** for the combine fold; KLD arm ~1 day.

**Verdict: read-and-reimplement (priority 3), gated on a KLD arm.** Port the W4A8
q8_1 activation operand for the verify rows experts (and, if the arm passes, for the
1-row grouped decode too: 0.312 ms more), plus fuse combine into the down launch.
Skip `s2_expert_grouped` (GGUF S-family, not our pack), the peer/CPU/SSD ring kernels
and the persistent `pk_moe`/`dm_glue` tier machinery (we have our own route form and
EP=4 shard).

---

## 4. Verify (their `k+1`-row window machinery)

Files: `verify_kernels.cu` (the multi-row elementwise/GDN forms and the window's
bookkeeping), `verify_kernels.hpp`, plus the row-capable kernels already covered
(`gdn_window.cu`, `dense_tc.cu`, `qsa_dec_attn.cu` draft form, `hc_fused.cu`,
`dec_moe*`), `mid_chain.cu` + `attn_chain_kernel.cuh`, `docs/design/batching.md`.

**Their mechanism.**

* `verify_kernels.cu`: `gdn_conv_l2_multi_kernel` (grid `(chunks, T)` — one block per
  (128-channel chunk, token), conv window read from history + the T qkv rows);
  `gdn_ab_multi_kernel` / `gdn_ab_multi_unrolled_kernel` (one 64-thread block per 2
  output rows, one warp per row, **all weight `uint4`s loaded before `pdl_wait`**,
  token loop unrolled in registers → one weight read for T tokens; same sum order as
  the 1-row kernel); `gdn_step_commit_kernel` + `gdn_commit_layers` /
  `gdn_commit_lazy_kernel` (state commit split into 192 blocks of 32 columns, separate
  from the window recurrence which does not write state); `gdn_step_norm_multi_kernel`;
  segmented `SegRow` forms for batched windows.
* The window is a sequence of size-specialised kernels chosen by row count
  (`n <= mid_max_t_`, `kVerifyMaxT = 8`), stitched between **PDL launches**
  (`launch_pdl`, `pdl_wait`, `pdl_launch_dependents`, `early_trigger`) and recorded
  into a **CUDA graph per composition** (`docs/changelog/0.5.5.md`; measured on the
  0.2.0 build: "captured the 1-token window … 225 programmatic dependent launches").
* On a card with <160 SMs (ours has 36 — `record_layer.cpp` gates on the device and
  `dec_hc && read_q8 && router_multi`), a GDN layer's middle runs as **`mid_chain`**:
  ONE persistent kernel per layer (one CTA per SM) executing the qkv+z projection
  pair (int8 MMA `dense_tc`, tile ring in shared with TMA/cp.async), then the
  cluster GDN recurrence (state in shared `[0,64 KB)`), then the output projection
  (int8 MMA), phases handing over through global counters + mbarriers; arithmetic is
  claimed bitwise to the kernels it replaces.
* Their verify window's dense projections (`projection.cpp` → `dense_tc` when the
  projection's bit is in `dense_tc_mask = 29`) use `dense_tc.cu`: exact integer MMA
  on ggml blocks (`mma.sync.m16n8k32.s8.s8.s32`, one MMA per 32-value block, two for
  Q6_K's 16-value scales; Q8_0 codes are the A operand as stored), **16 output rows ×
  8 token columns** per tile (`ncols 1..8`), 128–256 threads, warp = half super-block
  of chunks, chunks staged through a double-buffered ring of `S` slots (cp.async or
  TMA bulk tile copies with mbarrier expect_tx), persistent grid, ordered warp-sum
  reduction. A pair form shares x for two matrices (qkv+z / shared gate+up). The
  product is exact int32 per block, multiplied by `d * d8` in f32; a row's bits do
  not depend on T or on neighbouring rows.
* `hc_fused.cu`: one persistent queue-driven kernel (98 KB dynamic shared, 1 CTA/SM)
  for the whole hyper read: norm, down items over half-streams (int8 copies, TMA
  tensor-map loads, mbarriers), up slices on **int8 MMA** with the two-term f16 split
  (`hc_up_main_mma8`), q8_1 quantise of the mixed rows, router rows and the top-10
  item — all in one launch claimed by CTA counters. PDL-chained after the previous
  kernel and before `mid_chain`.
* `q80_vhead.cu`: the two-stage verify head: Q8_0 rows stored as bit planes; a screen
  pass reads block scales + the top 6 bits and bounds each logit with a provable
  interval, the exact pass scores only rows whose upper bound reaches each column's
  K-th largest lower bound. Lossless by proof for K ≤ 64; K=0 scores every row.
  (Their doc: 350 µs/window against 439 µs for the plain Q8_0 head on a 5090.)
* `window_gemm.cu`: up-to-16-row products against FP8 / NVFP4-planes / BF16 / Q8
  planes via `mma.sync.m16n8k16` bf16-in-f32-accum (weights dequantised to bf16 in
  registers, exact); SwiGLU pair epilogue; PDL. (Short-read prompt path; noted for the
  row-count-class idea.)

**Their reported rate.** Two-stage head 350 vs 439 µs/window (their doc, 5090);
verify window T1 vs T3 bitwise equal on 5,100/5,100 rows (their doc); on this box the
0.2.0 build's raw spec-0 verify is **15.5–15.7 ms/token** (our 2026-12-19 measurement;
their 4-card `gpu_ms = 16.14 + 2.80·T`, window 24.56 ms at T=2.33, 102 t/s prose /
113 conv / 192 struct, their `pp4.md` measured). Their 1-token window is a captured
graph of **225 PDL launches**; our verify forward is **1,208 launches** (352/298/256/302
by rank's families).

**Our kernel + our room.** The verify forward's whole table is W18-VERIFYROOM §2
(net 24.932, floor 16.858, **room +8.075 ms / 67.6 %**; serial-equivalent net 23.80 /
floor 15.79 / room 8.01). The rooms by class:

| class | kernels (launches) | room ms (rows 3) | post-W18 note |
|---|---|---:|---|
| dense q8 projections | `gemv_q8_rows_shared_f16` 108 (+0.987), `gemv_q8_rows_f32x_f16` 60 (+0.792), `gemv_q8_pair_f32x_rows_split_f16` 48 (+0.385), `gemv_q8_qsplit_f32x_shared_rows2_f16` 12 (+0.171), `gemv_q8_rows_f32x_split_f16` 24 (+0.102), `indexer_project_staged` 12 (+0.147) | **2.584** | W18's two q8 items: −0.398, −0.156 → ≈2.03 |
| hyper | `ew_hyper_up_bf16_rows_streams4` 97 (+0.852), `ew_hyper_down_bf16_rows3` 97 (+0.479), `ew_hyper_norm_bf16_rows` 97 (+0.160) | **1.491** | W18 up rows3 −0.157 → ≈1.33 |
| GDN recurrence | `gdn_decode_reg_state_rows` 36 (+0.737), `gemv_bf16_rows_split` 36 (+0.218), prologue 36 (0.084 net) | **~0.96** | unchanged |
| routed experts | gate_up (+0.335), down (+0.273), combine (+0.152), route resolve (+0.038) | **0.798** | `moe_route_resolve` fixed in W18-FIXED2 |
| router | `moe_router_rows_topk` 48 (+0.358) | **0.358** | unchanged |
| attention/indexer | `attn_prefill_row` 36 (+0.143), cast (+0.042) | **0.185** | unchanged |
| everything else | head band (at floor 94.5 %), PLE (0.020), remaining 22 entries (~0.40) | ~0.45 | — |

Our verify path deliberately prefers FFMA rows kernels (see §0's table); the launch
count is 5.4× theirs (1,208 vs 225) and the fixed launch floor is why the small
families (hyper_norm 0.160, bf16_rows 0.218, cast 0.042, combine 0.152) carry rooms
far above their byte floors.

**Portability.**

* *Wholesale persistent-kernel architecture (`mid_chain`, `hc_fused` queue, `pk_moe`):
  not a kernel port — it is an exec/graph-layer rewrite.* It needs one-CTA-per-SM
  persistent launches sized to the device, TMA tensor maps/mbarriers, PDL scopes, a
  per-composition CUDA graph cache, and host-kernel placement rules ("mid_chain needs
  every SM; no side branch may run beside it"). Weeks, and it touches our route
  provider, restore-point/shadow contract and graph capture (I-019). **Do not attempt
  as one port.**
* *The separable mechanism that attacks the largest pool is the row-count-appropriate
  tensor-core tile.* We already ship the arithmetic (`dense_tc`'s analogue:
  `gemv_q8_rows_mma32_staged(_f32x)` int8 MMA m16n8k32 over our q8 pack, KLD-measured
  at 0.05507 with the Q8_1 activation; shipped for tokens ≥ 64 via
  `q8_mma_rows = q8_mma_tokens = 64`). What is missing is the **small-N tile**: a
  16-output-row × 8-token-column tile (their `dense_tc` ncols ≤ 8) so the rows 2..9
  verify can use the same int8 MMA arithmetic and Q8_1 plane without a 64×64 tile
  that wastes 87 % of its N at T=3. That is the single biggest identified lever in
  the verify room (**2.0–2.6 ms of the 8.0 ms room**) and it matches their exact
  mechanism. Arithmetic: **Q8_1 activation is an arithmetic change** (our rows path
  reads f32/bf16 activations today); rule 20 KLD arm owed; the tree's own dense-int8
  record (+0.0005 KLD at 0.05507 vs 0.05568, FFMA 0.05457) and the current tight
  margin mean this is an operator quality decision. Alternative that keeps arithmetic:
  none is exact; a bf16 dequant-in-shared HMMA (their `dequant_hmma` expert rung / our
  dense `fp8_hmma_f32x` pattern) rounds the activation to bf16 (two-term) and also
  owes an arm, and is the slower instruction class — int8 MMA is the cheaper path.
  Either way, effort: **3–5 days** for a small-N int8 MMA tile reusing
  `q8_mma_*`'s arithmetic + Q8_1 staging + tests, plus a KLD arm.
* *Combining row launches where the bytes don't justify a separate launch:* their
  fused post / pair kernels map to our `gemv_q8_pair` and `qsplit` forms; ours already
  fuse pairs. Fusing the small elementwise families (hyper norm 97 launches, cast 12,
  combine 48) is bit-identical and worth ~0.3–0.4 ms, but each is a per-family change;
  do behind the big ones.
* *`q80_vhead` two-stage head:* skip — our head band is already 94.5–96.5 % of the
  474.3 ceiling (0.377 ms net vs 0.356 floor per rank band) because it is sharded
  across 4 ranks in parallel; their single-card head needs the screen.
* *PDL + graph capture:* separately owned (I-019); their 225 launches vs our 1,208
  argues for finishing our graph path, but that is the engine lane's item, not a
  kernel port from this survey.
* Expected gain: the small-N MMA dense rows (2.0–2.6 ms of room, KLD-gated); GDN
  recurrence 0.4–0.6 (§1); hyper 0.5–1.0 (§5); W4A8 experts 0.5–0.6 (§3); attention
  ~0.20 (§2); launches/fusions 0.3–0.4. Together potentially ~3.5–4.5 ms of the 8.0 ms
  room, each with an arithmetic or effort price.
* Effort: small-N int8 MMA dense tile **3–5 days**; GDN recurrence **1.5–3 days**;
  hyper tiles/fusion **2–4 days**; W4A8 experts **2–4 days**; attention enable
  **0.5–1 day**; persistent architecture **weeks (skip)**.

**Verdict: read-and-reimplement the four row-count-appropriate pieces above; skip the
persistent-kernel rewrite and the two-stage head.** The verify room (+8.075 ms) is
the largest addressable pool measured on the served path; their code shows the shape
(int8 MMA at N=8 rows, 4-way GDN k-split, multi-row weight sharing, PDL/graph) but the
arithmetic-changing pieces (Q8_1 activations, W4A8, attention's fp16-P MMA) need KLD
arms first.

---

## 5. Hyper (hyper-connections / gated residual)

Files: `fused_gr.cu`, `gr.cu`, `hc_fused.cu`, `hc8_gr.cu`; headers `fused_gr.hpp`,
`hc_fused.hpp`. (Brief note: "ours is faster per byte; just note their mechanism
briefly.")

**Their mechanism.**

* *BF16 multi-token read (`fused_gr.cu`).* `gr_norm_multi_kernel` (one block per
  token, weighted RMS norm of R per stream), `gr_down_multi_kernel` (one warp per
  output row of `w_down`; per tile `TILEV = 2560` or `1280`, the lane's weight chunks
  are loaded *before* the activation tile is staged in shared; token loop unrolled in
  registers → one weight read for T tokens; `w_inject` rows in the same launch),
  `gr_up_multi_kernel` (160 blocks × 256 threads; 16 columns × 4 streams = 64 rows of
  `w_up` per block; each warp takes a row, loads its 40 `uint4` chunks once, reduces
  each token's dot with `warp_sum`, lane `k` runs token `k`'s epilogue in parallel),
  plus split/staged down variants (`gr_norm_split`, `gr_down_staged` with cp.async
  double-buffered 1280-float half-stream tiles, bank-free two-plane staging,
  `gr_down_staged_deep`).
* *8-bit copies (`hc8_gr.cu`, `hc8_enabled()` true).* Separate int8 copies of the
  hyper matrices with one f16 scale per 32 values of a row (298 entries, 713 MB in
  the pack): `hc8_norm_kernel`, `hc8_down_kernel` (`DOWN_ROWS=2`, 160 threads,
  half-stream `CN_W=1280`), `hc8_up_kernel` (256 threads). Bytes halve.
* *Fused persistent read (`hc_fused.cu`, the default decode/verify path on this box).*
  ONE kernel (`hc_fused_kernel<T, DBG>`, `__grid_constant__`, 98 KB dynamic shared,
  1 CTA/SM, 256 threads) claiming work items from a device queue: norm tasks, down
  items over half-streams (`w_down` + `w_inject` on the int8 copies via TMA tensor
  maps / `cp.async.bulk`, mbarriers with expect_tx, sums scored per token), up slices
  on **int8 MMA** (ascending `m16n8k16` int8, two-term f16 hi/lo split, f32 sums;
  `hc_up_main_mma8`), q8_1 quantise of the mixed rows (`hc_up_q8`), router logits rows
  summed per warp (lane L adds experts with `expert & 31 == L` in rank order) and the
  top-10 selection item (fused `native_router_top10` arithmetic) — all in one launch,
  PDL-chained, with `early_trigger` so the next projection may stage weights.
  `hc8_quant_kernel`/`hc8_dequant_bf16_kernel` build the copies.

**Their reported rate.** `pp4.md` (0.2.0-era, this box, 4 cards): hyper-connections
**153 GB/s = 34 %** of 448 in the first 8-layer decomposition (0.74 ms of stage-0
3.79 ms, 113 MB); a later hc8 read of 118.7 MB "per window" measured **0.49 ms = 242
GB/s (54 %)**; "forcing the bf16 fallback costs 12–14 % t/s (conv 113→99, struct
192→169, prose 103→91)"; remaining headroom estimated **0.5 ms of 3.78 ms = 2–3 % end
to end, below the noise band**; their verbatim verdict: "There is no free decode win
left in the hyper-connection path; it has been collected." Their precision doc: int8
hc copy measured −0.0002 [−0.0014,+0.0011] lossless on their pack.

**Our kernel + our room.**

| kernel (family) | launches | net ms (rows 3) | floor | room | GB/s | %ceil |
|---|---:|---:|---:|---:|---:|---:|
| `ew_hyper_up_bf16_rows_streams4` | 97 | 2.193 | 1.340 | **+0.852** | 289.9 | 61.1 |
| `ew_hyper_down_bf16_rows3` | 97 | 1.836 | 1.357 | **+0.479** | 350.7 | 73.9 |
| `ew_hyper_norm_bf16_rows` | 97 | 0.186 | 0.025 | +0.160 | 64.2 | 13.5 |

(1-row base: up 1.780 net / 0.439 room / 75.3 %; down 1.517 / 0.177 / 88.3 %; norm
0.177 / 0.156 / 11.7 %. W18's landed items: 1-row up single-entry streams4 → 1.524
(421.8 GB/s, 96 % of read floor), rows3 up `_rows3_streams4` → 2.036 (−0.157), so the
rows-3 up room is now ≈0.70 ms; the 1-row up room is ≈0.18 ms.) Our hyper weights are
BF16 as stored (1.27 GB), read per layer as two reads × (down 6.55 MB + up 6.55 MB +
inject 0.08 MB). The rows path reads BF16 both for activation and weight; the up
kernel is a warp-shared multi-row dot like their `gr_up_multi_kernel`, and the down
kernel is grouped 3 rows/warp (W17-HYPERDOWN). The norm family is 97 launches of
tiny work — almost entirely launch latency.

**Portability.**

* Their **bytes advantage is hc8** (int8 + f16 scale per 32): half our bytes. **Do not
  port it without a fresh KLD arm**: our own W11-HC8 measured down-only **+0.00122**
  and full **+0.00161** KLD against the then-0.00086 margin (COMPONENT-VS-BASALT §3,
  both rejected). Even their doc puts it at −0.0002 CI-includes-0; our measurement on
  our pack says otherwise, and the current margin is tighter, not looser.
* Their **bf16 multi-token kernel shape** maps to ours without arithmetic change:
  weight-stationary one-warp-per-row up with all T token dots reduced by xor (their
  `gr_up_multi_kernel`) and the tile-staged down with weights loaded ahead of the
  shared activation tile. We already do most of this in `ew_hyper_up_column_rows<4,3>`
  / `ew_hyper_down_column_rows` after W15/W17/W18; the residual gap is 0.70 ms up +
  0.48 ms down at rows 3. The remaining mechanism difference worth trying is their
  **one-warp-per-output-row over the full 4-stream width** (`up`: one warp handles one
  `w_up` row across 4 streams) with 160 blocks, versus our 97-launch grid; and their
  staged-down cp.async half-stream double buffer. Both are bit-identical if our
  per-lane chunk order and ascending stream combine are kept.
* Their **persistent hc_fused + router/top-10 fusion** would take the hyper family
  from 291 launches (up 97 + down 97 + norm 97) to ~1 per layer + remove router's 48
  launches (0.358 room) and several norm launches; ~1.1–1.5 ms of room. But it is a
  TMA/mbarrier persistent kernel with a work queue — the same architectural cost as
  §4's `mid_chain`, and it would need hc8 for its bytes (KLD-blocked) to match their
  numbers. A **cluster-free bf16 version** that fuses norm+down+up for one hyper read
  into 2–3 launches (or one block-per-token) is the tractable piece: removes the 97
  norm launches (~0.12 ms of real latency) and re-tiles up/down for ~0.5–0.8 ms.
* Expected gain bounded by our room: **≤1.49 ms at rows 3** (post-W18 ≈1.33 ms);
  1-row ≤0.77 ms (post-W18 ≈0.52 ms). A bf16 re-tile/fusion plausibly takes
  0.4–0.8 ms at rows 3; the full persistent queue (bf16) an estimated 1.0–1.2 ms with
  weeks-class risk. Arithmetic unchanged for all bf16 ports → no KLD arm; hc8 would be
  a new KLD arm and already failed once.
* Effort: up/down re-tile + norm fold **2–4 days**; persistent fused bf16 read
  **1–2 weeks** (skip for now); hc8 **skip (KLD-blocked)**.

**Verdict: read-and-reimplement the bf16 warp-per-row / cp.async-staged shapes and
fold the norm launches (bit-identical, priority 1/2 by room); skip hc8 (measured KLD
fail) and the persistent TMA queue in the first pass.**

---

## 6. Dense / GEMV

Files: `dense_tc.cu`, `s_gemv.cu`, `q80_vhead.cu`, `src/kernels/cuda/native_mmvq.cu`,
`bf16_gemv.cu`, plus `window_gemm.cu`, `window_gemm_nvfp4.cu`
(`include/basalt/kernels/window_gemm.hpp`).

**Their mechanism.**

* *Decode 1-row (`native_mmvq.cu`).* llama.cpp-derived MMVQ: q8_1 activations ×
  ggml blocks (Q8_0, Q6_K, Q5_K/Q4_K/IQ4_XS/Q3_K/Q2_0/MXFP8) via int8 dp4a or int8
  MMA; `VDR = 2` rows, 4 warps, `QK = 256`, per-32/64 block scales folded in fp32;
  specialised `_small_` / `_multi_` / `_row_s` / `staged` entry points; `q8p` bit-plane
  Q8_0 with 2-bit groups and `native_q8p_mma_kernel`; `native_quantize_q8_1` and
  `native_swiglu_quantize_q8_1` producers. Their dense pack in the DQ8 build is Q8_0
  (int8 + f16 scale per 32, ggml reference rounding); the default pack is Q6_K.
* *Verify rows (`dense_tc.cu`, used whenever `dense_tc_mask & bit` and `ncols 1..8`).*
  Exact integer tensor-core GEMM: **`mma.sync.m16n8k32` int8** (Q8_0, Q4_K etc.) /
  `m16n8k16` (Q6_K scales), tile **16 output rows × 8 token columns**, K chunked in
  super-block stages (KS=2, 1024-value chunks), warp = half super-block of chunks;
  weights staged in a double-buffered ring of shared slots via `cp.async` or bulk TMA
  (`mbarrier.expect_tx`, whole 16-row tiles contiguous), persistent grid, ordered
  warp-sum reduction (`((w0+w4)+(w1+w5)) + ((w2+w6)+(w3+w7))`); pair form shares x
  for two projections (qkv+z, shared gate/up); `dense_tc_one` for a single token,
  `dense_tc_pair_kernel`, `dense_tc_l2`. Results: exact int32 per block × `d * d8`
  in f32; per-row bits independent of T.
* *Single-thread-per-row fallback (`s_gemv.cu`).* Naive dequant-on-the-fly fp32 row
  dot, one thread per output row, no shared memory, no vector loads; used for the
  S-family GGUF types. Their own comments call it the naive reference; useless for
  us.
* *Two-stage header (`q80_vhead.cu`).* Q8_0 rows in bit planes; screen kernel reads
  block scales + top 6 bits, computes a provable interval per (row, column) via
  block max/min lower/upper bounds and histograms, exact pass rescores only rows
  whose upper bound reaches the column's K-th largest lower bound; fused with a
  cross-card link (`kLink*` mapped words) for a peer share; Q6_K variant uses a 2-bit
  approximate tail + exact rescore within 4. Measured 350 vs 439 µs/window (5090).
* *`bf16_gemv.cu`.* The router/shared-expert BF16 GEMV used by decode: one warp per
  output row (coalesced `lane` stride over `n_in`), a split variant (`tpr` threads
  per row, shared tree) when `n_out` is too narrow to fill the machine; the naive
  one-thread-per-row kernel is explicitly kept only as the A/B reference ("took
  `gr_read` from 262 ms/token to 8.9" uncoalesced → warp).
* *`window_gemm.cu`.* A decode-window product library for up to 16 rows: FP8 E4M3,
  NVFP4 **planes** (codes / scales separated), BF16, and Q8 planes (int8 codes + f16
  scales as planes) converted to bf16 in registers then `m16n8k16` bf16 MMA (two-term
  for fp32-activation accuracy; explicit `kRows=32` window columns, split-K with
  ticket counters, `Store/Add/AddBf16/SwiGLU` epilogues, PDL scope).

**Their reported rate.** `pp4.md` (0.2.0-era, this box): **projections 344 GB/s =
77 % of 448** (258 MB / 0.75 ms for an 8-layer stage, their dense pack Q6_K/Q8_0 —
"different pack (dense 1.5 GiB), not comparable" was already our note's caveat);
two-stage head 350 µs vs 439 µs/window (their doc, 5090). Their 1-row dense kernel
(native_mmvq) has no published rate.

**Our kernel + our room (dense q8 is the same pool as the verify table's §4 rows):**

verify rows 3:  `gemv_q8_rows_shared_f16` 5.638 net / +0.987 room (82.5 %);
`gemv_q8_rows_f32x_f16` 1.391 / +0.792 (43.1 %); `gemv_q8_pair_f32x_rows_split_f16`
0.737 / +0.385 (47.8 %); `gemv_q8_qsplit_f32x_shared_rows2_f16` 1.017 / +0.171
(83.2 %); `gemv_q8_rows_f32x_split_f16` 0.173 / +0.102 (40.8 %); `indexer_project_staged`
0.230 / +0.147 (36.1 %); `moe_router_rows_topk` 0.623 / +0.358 (42.6 %);
`gemv_bf16_rows_split` 0.255 / +0.218 (14.6 %); `ple_project_bf16_tiled` 0.158 /
+0.020 (87.4 %); head band 0.377/rank at floor 94.5 %; `gemv_q8_rows_shared_f32_f16`.

1-row base: `gemv_q8_rows_f16` 5.066 / +0.415 (91.8 %); `gemv_q8_rows_f32x_f16` 0.728
/ +0.129 (82.3 %); `gemv_q8_pair_f32x_f16` 0.595 / +0.172 (71.1 %); `gemv_q8_qsplit_
f32x_f16` 0.928 / +0.082 (91.1 %); `moe_router_row_topk` 0.548 / +0.283 (48.4 %);
`gemv_q8_rows_f32_f16` (head) 0.369 / +0.013 (96.5 %); `gemv_bf16_rows_split` 0.250 /
+0.213 (14.9 %); `ple_project_bf16` 0.145 / +0.007 (95.1 %).

Our dense pack: int8 codes + one f16 block scale per 32 (the W13-STACK default;
`INFERNO_Q8_SCALES_F16=0` is the f32 layout). Our kernels: `gemv_q8_rows*` read
**bf16 or f32 activations** and decode int8 weights via `decode_q8_16` into f32 (four
16-code groups) then `fmaf`; rows forms stage a weight row across 2..9 activations;
`gemv_q8_rows_f32x_shared_rows2` (two output rows a lane), m3 exact rows-3 bodies,
split grids. **We also already have the int8 tensor-core dense tile**:
`gemv_q8_rows_mma32_staged(_f32x)` (`mma.sync.m16n8k32.s8.s8.s32`, int32 per 32-value
block, then `d_weight · d_act` f32), gated at `q8_mma_rows = q8_mma_tokens = 64`
(`tokens >= 64`, `n % 64 == 0`, `k % 32 == 0`) with Q8_1 activation plane staging
(`gemv_q8_quantize_rows_{f32,bf16}`, head-plane sharing); shipped for prefill and
KLD-measured in the tree (`denseInt8MmaEnabled` comment: FFMA 0.05457 → int8 MMA
0.05507 on 100 chunks against the 0.05568 bar; staged identical 0.05462).

**Portability.**

* **The mechanism to port is the small-N (≤8 rows) int8 MMA tile** — our existing
  `gemv_q8_rows_mma32_*` arithmetic and Q8_1 plane, re-tiled to **M=16 output rows ×
  N=8 token columns** per block (their `dense_tc` shape), with the same per-32 exact
  int32 block accumulation and f32 scale multiply. It does not need a new arithmetic
  contract: our own int8 MMA dense arm already changed the activation to Q8_1 and was
  KLD-accepted at prefill (`0.05507` vs bar `0.05568`, though the margin is
  tight; re-arm at T=3/rows against the current control). What it needs is:
  1. a small-N tile kernel (M=16 or 32, N=8; 2–4 warps; K staged per 32-value block,
     Q8_1 codes/scales for the 2..9 rows quantised once per call — our
     `launchQ8QuantizeRows` already exists);
  2. dispatch in `launchQ8*`/`launchQ8F32x` for `tokens 2..shared_tokens_max` where
     the rows form is used today, before the FFMA rows kernels;
  3. an M=16 row grid so narrow n (e.g. o_proj 2,560, shared down 2,560) still fills
     36 SMs (160 blocks); pair form for gemv_q8_pair (shared gate/up) and qsplit
     (q/gate) to keep the fused reads;
  4. bit-parity tests vs the FFMA rows kernels **will not pass** (Q8_1 activation is
     lossy) — the gate is the KLD arm plus the rows-form output tolerance against the
     oracle, as our dense int8 MMA prefill path already does; the staged path is
     byte-identical to the inline path and can be tested.
  The dense rows room is **2.584 ms at tokens=3** (2.03 after W18: −0.398 and −0.156)
  and 0.81 ms at 1-row. If the small-N tile reaches the 92–96 % of ceiling our
  prefill MMA reaches, that is ~1.5–2.2 ms at rows 3 (≈ +5–7 t/s at B's mix) — the
  single biggest lever in the survey.
* **Router (`moe_router_rows_topk`, 0.358 room)**: their router is `project_bf16`
  (warp-per-row bf16 GEMV) + `native_router_top10` in a separate launch, or the
  router items fused into `hc_fused`. Our rows router is already a fused single
  launch (GEMM+topk) whose room is the dependent FFMA chain (per W9-ROW/W16 notes) —
  same arithmetic class as theirs. The only mechanism gain would be persistent fusion
  (§5) or an int8/bf16-MMA router GEMM with Q8_1 activations (KLD arm; router BF16
  weights would need quantising — not worth it for 0.36 ms). Skip.
* **`q80_vhead` two-stage head**: skip (our head band at floor, sharded four ways).
* **`s_gemv.cu`**: skip (naive S-family fallback; ours is int8 + per-32 scales).
* **`native_mmvq.cu` W4A8 machinery**: directly relevant as the arithmetic template
  for §3's experts (and the Q8_1 quantiser), not as a dense port (our `q8` pack is
  already the same block shape as their Q8_0; the dense win is the tile, not the
  format).
* **`window_gemm` NVFP4 planes / two-term bf16 MMA**: not needed for rows 2..9; ours
  already ships `fp4_two_term` for prefill and `gemv_nvfp4_f32` rows for verify.
* Effort: small-N int8 MMA dense tile + dispatch + tests **3–5 days**, plus KLD arm
  (~1 day). Router: skip. Head: skip.
* **Verdict: read-and-reimplement (priority 1).** Add a small-N (≤8 rows) int8 MMA
  tile over our existing Q8_1 dense arithmetic for the verify-rows projections
  (including the qsplit/pair forms so the fused reads stay), with the KLD arm as the
  gate.

---

## 7. Summary table

Verification-row ms are the W18-VERIFYROOM §2 tokens=3 table (net / room); "our ms"
is the family net and "our room" the measured room above its byte floor. Post-W18
notes are where a landed item moved it. "Their mech" is one line; "expected ms" is the
gain bounded by our measured room; effort is worker-days incl. tests.

| family | our ms | our room | their mechanism (one line) | port verdict | expected ms | effort |
|---|---:|---:|---|---|---:|---|
| Dense q8 projections (GDN qkv/z/out, shared down+o_proj, qsa q/gate/k/v, shared pair, indexer) | 9.186 | 2.58 (≈2.03 post-W18) | `mma.sync.m16n8k32` int8, 16-row × 8-token tile (`dense_tc`) over Q8_0/Q6_K blocks with Q8_1 activations; persistent TMA/ring | **port (priority 1)**: small-N int8 MMA tile on our existing Q8_1 dense arithmetic | **~1.5–2.2** | 3–5 d + KLD arm |
| Routed experts (gate/up + down + combine) | 7.052 | 0.608 (+0.152 combine) | W4A8 q8_1 × E2M1 via int8 `dp4a`, multi-row weight reuse, 8-lane down rows; `pk_moe` fuses SwiGLU+q8_1+down+combine; persistent tier glue | **read-and-reimplement (priority 3)**: W4A8 rows path + combine fold; KLD arm | **~0.45–0.60** | 2–4 d + KLD arm |
| Hyper connections (up + down + norm) | 4.215 | 1.49 (≈1.33 post-W18) | bf16 multi-token warp-per-row read (`fused_gr`: weights before staged tile, T tokens in regs); **hc8** int8 copies; persistent `hc_fused` queue fuses norm+down+up(int8 MMA)+router+top10 | **read-and-reimplement bf16 shapes + fold norm** (bit-identical); **skip hc8** (KLD fail); skip persistent queue | **~0.4–0.8** (0.7–1.2 with fusion) | 2–4 d (persistent: 1–2 wk, skip) |
| GDN decode recurrence | 1.214 | 0.737 | `gdn_window` `rec_kernel`: 4-CTA cluster/head, 32 state regs/thread, 4-way k-split, all rows staged, norm+q8_1 after; `gdn_commit` state-only 192 blocks + lazy L2 prefetch | **read-and-reimplement (priority 2)**: 4-row-group/32-reg recurrence, cluster-free first; k-split KLD arm | **~0.4–0.6** | 1.5–3 d (+arm) |
| GDN a/b gates (`gemv_bf16_rows_split`) | 0.255 | 0.218 | `gdn_ab_multi_unrolled`: one warp per row, all uint4 weights loaded before `pdl_wait`, T tokens unrolled in regs, 48 blocks (2 rows/block) | **read-and-reimplement** (small, bit-identical) | **~0.15–0.20** | 0.5–1 d |
| QSA attention + post (`attn_prefill_row`, cast) | 0.249 | 0.18 | 64-cell chunk flash `m16n8k16` f16 MMA (`qsa_dec_attn`), fused kv/q post (`qsa_dec_fused`), TC 3×TF32 block scores + radix topk | **read-and-reimplement select**: enable our MMA rows attention for verify (KLD arm) + fused post; skip selector rewrite | **~0.20–0.30** | 0.5–2 d + KLD arm |
| Router (`moe_router_rows_topk`) | 0.623 | 0.358 | warp-per-row bf16 GEMV + top-10 (`native_router_top10`), or fused in `hc_fused` persistent kernel | **skip** (same FFMA class; only persistent fusion would touch it) | 0 | — |
| Head band (recorded 1.508, serial 0.377), PLE 0.158, prologue 0.084, route resolve 0.038, remaining 22 (~0.40) | 2.19 rec. (1.06 serial) | ~0.48 | two-stage bit-plane head `q80_vhead` (350 vs 439 µs/window); `pk_moe`/`hc_fused` fusion | **skip head** (ours 94.5–96.5 % at floor; serial band 0.377 vs 0.356 floor); launch-fold later (bit-identical) | ~0.10–0.20 | 1 d |
| **Verify total** | **24.932** (net) | **8.075** | captured graph of 225 PDL launches, persistent `mid_chain`/`hc_fused`/`pk_moe` | **mixed**: reimplement the 4 row-count pieces; skip persistent rewrite | **~3–5 of the 8.0** | — |
| GDN decode 1-row recurrence | 0.469 | −0.008 | `fused_gdn_step_norm` 48 blocks × 512 threads, 32 state regs/thread | already at ceiling; only the rows path has a room | 0 | — |

(1-row base totals for reference: net 16.421, floor 13.430, room 2.991; the 1-row
room is dominated by hyper up 0.439→~0.18 post-W18, q8 rows 0.415, router 0.283,
routed 0.312, bf16 rows 0.213, combine 0.171, hyper norm 0.156, attn 0.124, q8 pair
0.172, q8 f32x 0.129.)

---

## 8. Ranked first moves (behind the 103.57 B served baseline)

1. **Small-N int8 MMA tile for the dense verify-rows projections** (3–5 days + KLD
   arm). Pool: ~2.0–2.6 ms of the verify room, the largest single mechanism. Reuse
   `gemv_q8_rows_mma32_*`'s arithmetic and Q8_1 plane; shape M=16/32 × N=8; pair and
   qsplit forms to keep fused reads; KLD arm decides whether the Q8_1 activation
   ships (our own prefill arm already measured +0.0005 KLD at 0.05507 against 0.05568;
   the current margin is tight).
2. **GDN recurrence 4-row-group/32-state-register rewrite** (1.5–3 days). Pool 0.737
   ms; cluster-free 512-thread-block version first; k-split changes fp32 sum order →
   KLD arm.
3. **Hyper bf16 multi-row tiles + fold the 97 norm launches** (2–4 days,
   bit-identical, no KLD arm). Pool ~1.3 ms post-W18 (up 0.70 + down 0.48 + norm
   0.16). Port `gr_up_multi`'s one-warp-per-full-4-stream-row weight-stationary shape
   and `gr_down_staged`'s cp.async half-stream tile; do **not** port hc8 (W11-HC8
   failed: +0.00122 down-only / +0.00161 full).
4. **W4A8 q8_1 path for the routed rows GEMV + fuse combine** (2–4 days + KLD arm).
   Pool 0.608 + 0.152 ms. Reuse `expert_int8_mma.cu` quantiser/contract; their own
   W4A8 is +0.0002 lossless on their pack; ours needs its own arm.
5. **Enable our existing `attn_prefill_rows` MMA for verify + fused q/k post**
   (0.5–2 days + KLD arm). Pool ~0.20–0.30 ms at rows 3 (attention 0.143 + cast 0.042
   + ≤0.05 fusion; the dense-GEMV indexer/k/v rooms are item 1's pool). The rows MMA
   groups arithmetic differently from the streaming f32 attention (fp16 P), so it is a
   KLD/quality arm; validate at short and 4k context. Selector/cluster rewrite stays
   parked until a long-context room table names it.
6. **GDN a/b unrolled multi-row kernel** (0.5–1 day, 0.15–0.20 ms, bit-identical) —
   cheap home for the remaining `gemv_bf16_rows_split` room.
7. **Do not start** the persistent-kernel architecture (`mid_chain`, `hc_fused` TMA
   queue, `pk_moe`) as a port: it is an exec/graph-layer rewrite (weeks) and its
   headline byte wins (hc8, W4A8) are arithmetic changes; our own graph work (I-019)
   owns the 1,208→few-hundred launch gap.

## 9. What NOT to port (so it is not re-proposed)

| item | why not |
|---|---|
| `hc8` int8 hyper copies (`hc8_gr.cu`, `hc_fused` 8-bit up) | our W11-HC8 measured +0.00122 (down-only) / +0.00161 (full) KLD, both outside the recorded margin; re-opening needs a fresh KLD arm on today's tree and a margin that is tighter, not looser |
| persistent `mid_chain` / `hc_fused` queue / `pk_moe` | one-CTA-per-SM persistent kernels + TMA maps + mbarriers + PDL scopes + per-composition graph cache is an engine rewrite (weeks); our graph capture is I-019 |
| `qsa_select` radix/cluster/TC-3×TF32 rewrite | not in our top rooms at short context; 3×TF32 is a non-bitwise summation order; revisit only when a long-context room table names indexer selection |
| `q80_vhead` two-stage head | our head band is 94.5–96.5 % of ceiling and sharded across 4 ranks; the 2-stage screen solves a single-card 675 MB head problem we do not have |
| `s_gemv.cu`, `s2_expert_grouped.cu` | naive / GGUF S-family types, not our checkpoint pack |
| `window_gemm` NVFP4-planes / two-term bf16 | our prefill already ships two-term block-scaled FP4 MMA (`fp4_two_term`, `moe_grouped_gemm_inplace`) and our rows path is f32/bf16-activation q8/nvfp4; no arithmetic or tile gain at 2..9 rows |
| `gdn_prompt.cu` chunk-16 solve | our prefill GDN already ships MMA + blocked solve default; not a verify-rows lever |
| `launch_pdl` / PDL chaining as a kernel-level project | engine/graph lane (I-019); our 1,208-launch forward is a graph-capture problem, not a per-kernel one |

## 10. Provenance

| item | value |
|---|---|
| basalt source tree read | `/home/gary/opt/basalt/git` @ `009e501a` (2026-11-23), read-only; uncommitted prefill/flags edits present, kernels clean |
| basalt measures quoted | `pp4.md` (`/home/gary/opt/basalt/pp4.md`, 2026-11-02/03, 0.2.0-era), `docs/precision/qwen38-flash-next.md`, `docs/changelog/0.2.0–0.5.6.md`, `docs/design/batching.md`; our 2026-12-19 measurement of their installed `v0.2.0-14-gebe016fc` in `.agents/tasks/BASALT-MEASURED-2026-12-19.md` |
| our verify table | `.agents/tasks/w18-verifyroom-2026-12-20.md` §2 (tokens=3, trunk `68010cd`, 1,208 launches, net 24.932, floor 16.858, room 8.075; serial-equivalent 23.80/15.79/8.01) |
| our 1-row table | `.agents/tasks/w18-baseroom-2026-12-20.md` §2 (trunk `4c607b6`, 1,083 launches, net 16.421, floor 13.430, room 2.991) |
| per-family vs pp4 | `.agents/tasks/COMPONENT-VS-BASALT-2026-12-19.md` §1 (ceiling 474.3 ours vs 448 theirs), §3 (KLD arm history W11-Q8S/W11-HC8) |
| verify form attribution | `.agents/tasks/w16-verifyform-2026-12-20.md`; `.agents/tasks/w15-gdnrow-2026-12-20.md`; `.agents/tasks/w17-verifyfixed-2026-12-20.md` |
| our tree facts checked | `core/src/kernels/gemv.cu`/`gemv.zig` (`q8_mma_rows/tokens = 64`, `shared_tokens_max = 9`, `hyper_mma_preferred_tokens = 64`), `core/src/model/exec.zig` (`routedPrefillPath`, `decodeForm`, `denseInt8MmaEnabled`, `qsaAttnRowsEnabled` / `INFERNO_QSA_ATTN_ROWS` default 0), `core/src/kernels/gdn.cu`/`gdn.zig` (`gdn_decode_reg_state_rows`), `core/src/kernels/elementwise.zig` (`hyperMmaPreferred`), `core/src/kernels/moe.zig` (`mma_rows = 16`), `core/src/weights/dense_int8.zig` (`scalesF16Enabled` default on) |
| lane | read-only documentation lane; no GPU work, no lock, no source edits; commit is this note only on `lane/w19-kernelsurvey` |
