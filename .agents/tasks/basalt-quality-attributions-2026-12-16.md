# basalt's per-component quality attributions — DQ8 pack only (2026-12-16)

**Scope (operator):** only the served DQ8 pack (`Qwen3.8-FN-NVFP4-DQ8.basalt`, 132,367,747,589 B = 123.28 GiB).
DQ6_K / QAD / FP4Local / UD-Q4_K_XL comparisons are explicitly out of scope and are not used here.
This note does **basalt's** side; slot-19 owns our side's full ledger. Our numbers quoted in the
comparison table are the recorded ones from the 2026-12-16 quality ledger/brief.

Sources read (all read-only; nothing under `/home/gary/opt/basalt` was modified):

| what | file |
|---|---|
| pack header + sections + `meta` (tensor types, conversions, hc8 table) | `/home/gary/opt/basalt/models/Qwen3.8-FN-NVFP4-DQ8.basalt` via `tools/model_file.py` |
| formats per family | `tools/convert/checkpoint.py`, `tools/convert/convert.py`, `tools/convert/hc8.py`, `docs/model-file.md` |
| gate condition | `tools/ppl_gate.py`, `docs/precision/quality.md`, `models/PACK-COMPARISON.md` |
| kernel arithmetic | `docs/precision/qwen38-flash-next.md`, `docs/models/qwen38-flash-next.md`, `src/models/qwen4exp/**`, `src/kernels/cuda/**`, `include/basalt/**` |
| basalt tree HEAD | `009e501a` |

---

## 1. The DQ8 pack: what is actually in it (from the 64 KiB header + `meta` + `experts.layout` + `hc8`)

| section | bytes | contents |
|---|---:|---|
| `dense` | 1,538,035,200 | the BF16/F32/F16 pool: hyper-connections BF16 (48×2 `hc_*_down/up/inject` + `output_hc_*`), `hc_*_norm` F32, `ffn_gate_inp.weight` BF16 (router), `ffn_gate_inp_shexp.weight` BF16, `ssm_a/conv1d/dt/norm` F32, `attn_q/k_norm` F32, indexer `q/k_proj` BF16 + norms F32, PLE `key/value` BF16 + `conv1d` F16 + norms F32 |
| `gguf` | 60,381,535,232 | all 1,079 non-PLE LM tensors as ggml blocks (Q8_0 + raw BF16/F32) **plus** the PLE table |
| `experts` | 67,948,118,016 | 48 layers × 512 experts, NVFP4 type 40 blobs of 2,764,816 B each (`experts.layout` v6: every layer `gu_type 40 d_type 40`) |
| `hc8` | 712,920,832 | 298 int8 copies (see §2 hyper): 288 layer HC matrices + `output_hc_down/up` + 8 MTP HC matrices; each = int8 codes + f16 scale per 32 values of a row (`BASALTH8` v1) |
| `mtp/dense` + `mtp/experts` + `mtp/draft_vocab` | 116,099,072 + 707,788,800 + 425,196 | drafter; `meta.mtp.expert_format = "q2_0"`, `mtp/dense` self-distilled copy from the base pack |
| `vision/mmproj` + `vision/text_vocab` | 907,543,008 + 10,946,560 | not on the text path |
| `meta` | 8,096,261 | JSON: `gguf_kv`, per-tensor `type/shape/bytes/offset`, `checkpoint` record, `conversions` |

Stored types over all 1,080 LM tensors (`meta.tensors`): **Q8_0 × 303, BF16 × 484, F32 × 292, F16 × 1**.

Quantized families, from `meta.tensors` (DQ8 = `--dense-q8-0`, `meta.checkpoint.dense.projections = "Q8_0"`):

| family | tensors | stored type | bytes |
|---|---|---:|---:|
| attention projections `attn_q/k/v/output.weight` | 12×4 | Q8_0 | 0.635 GB |
| GDN projections `attn_qkv`, `attn_gate` (z), `ssm_out` | 36×3 | Q8_0 | 2.206 GB |
| shared expert `ffn_gate_shexp/up_shexp/down_shexp` | 48×3 | Q8_0 | 0.251 GB |
| `output.weight` (lm_head) | 1 | Q8_0 | 675,430,400 |
| `token_embd.weight` | 1 | Q8_0 | 675,430,400 |
| `per_layer_token_embd.weight` (PLE n-gram table) | 1 | Q8_0, 170 B/row | 54,400,261,120 (rows 320,001,536 × 160) |
| routed experts | 48×512 | NVFP4 (type 40, E2M1 codes + UE4M3 scale/16, **bit-for-bit NVIDIA codes/scales**, FP32 tail `{s_gate,s_up,s_down,0}`) | 67.95 GB |

Conversions (`meta.checkpoint` / `meta.conversions`):
- Dense projections: quantized **once** from the checkpoint's BF16 (NVIDIA main-model layers are BF16) to
  Q8_0 in ggml's reference rounding (`q8_0_method: "ggml reference rounding"`); `--dense-q8-0` is the DQ8 arm
  (the default pack is Q6_K; not used here).
- PLE table: checkpoint stores F8_E4M3 rows × one BF16 table scale (`scale = 1.993e-4`). DQ8 requantizes once to
  Q8_0 blocks of 32 (`fp8 code x per-tensor BF16 scale, Q8_0 blocks of 32 (ggml reference rounding)`).
- Experts: codes and UE4M3 scales moved **unchanged**, nibbles regrouped into 64-value blocks; tail from
  `weight_scale_2`. This is exactly the checkpoint's own NVFP4 format (same as ours).
- Norms: BF16 + 1 folded in f32 (exact) → F32. `ssm_a`: `-exp(A_log)` in f64 rounded once to f32. `ssm_conv1d` F32.
- Indexer q/k_proj, GDN `ssm_alpha/beta`, router `ffn_gate_inp`, shared-expert gate `ffn_gate_inp_shexp`,
  PLE `key/value`: **BF16 as stored** (never quantized); PLE `conv1d` F16; all norms F32.
- Hyper-connections: the pack keeps BF16 matrices in `dense`, and additionally writes the `hc8` int8 copy
  (298 entries: `blk.<l>.hc_{attn,ffn}_{down,up,inject}`, `output_hc_{down,up}`, `mtp.*hyper_connection*`).
- Drafter: copied from base; `Q2_0` experts, Q8_0 + BF16 dense (`meta.mtp`).

---

## 2. Kernel arithmetic basalt actually runs, per component

Two paths matter. **The quality gate scores the decode path**: `docs/precision/quality.md` — the first 256
tokens of each 512-token chunk are prefilled, then rows 256–510 are scored **through the decode path in verify
windows of `--quality-t` (default 3) tokens** with reference (teacher-forced) tokens. The 256-token prompt half
runs the prompt path (MMQ for Flash-Next's routed experts). Their own paired measurement of prompt path vs
decode path is −0.0000 [−0.0010, +0.0009] (lossless), so the split does not itself bias the comparison.

| component | decode path (what 0.05568 scores) | prompt path (differences) |
|---|---|---|
| **dense projections** (attn q/k/v/o, GDN qkv/z/out, shared expert) | Q8_0 weights × **q8_1 activations** (int8 codes + fp16 scale and fp16 sum per 32); `dense_tc` in verify windows: `d * d8 * dot`, the int32 block dot exact (`mma.sync m16n8k16` at 16 rows × 8 cols; terms are "the native kernels' math with fewer roundings, not their bits"); single-token fallback `native_mmvq` (llama.cpp generic MMVQ, dp4a / int8 mma, fp32 block scale-add). FP32 output. | weights dequantized to **fp16**, `cuBLAS` fp16×fp16 GEMM with **fp32 accumulate** (fp16 activations); `bf16_proj` uses cuBLAS BF16×BF16 with fp32 accumulate. |
| **routed experts** (NVFP4) | weights NVFP4 as stored; **W4A8**: q8_1 activation rows (`dec_moe` route kernel writes 256-value quantized rows), exact int32 per 16-value sub-block, fp32 per-16 UE4M3 scales and fp32 tail `{s_gate,s_up,s_down}`; grouped by expert (`native_expert_grouped` / persistent `pk_moe`); SwiGLU fp32; down projection symmetric (q8_0/q8_1 of the SwiGLU output). | `MMQ` q8_1 + int8 tensor cores (same W4A8) for small chunks; from chunk ≥ 1,024 tokens the NVFP4 prompt path runs **W4A4 FP4 block-scaled tensor cores** (`mma kind::mxf4nvf4`, E2M1 activations + UE4M3 per 16 + one fp32 scale per token, optional two-term activation quantisation ≈8 bits). Measured vs MMQ: +0.0018 [0.0002,0.0035] KLD on 2,049-token prompts (24 chunks), +0.0008 [−0.0015,+0.0030] at 8,193 (6 chunks, unresolved). **Not reached by the 256-token gate prompt.** |
| **router** | `ffn_gate_inp.weight` BF16 × **fp32** activation (BF16 GEMV contract, fp32 sums) → fp32 logits; `native_router_top10`: **fp32 softmax over all 512**, stable descending top-10 (ties by index), gather, renormalise with ggml's `2^-14` lower clamp; weights fp32. `ffn_gate_inp_shexp` gate BF16 × fp32 → sigmoid, one scalar. | `bf16_proj` cuBLAS BF16×BF16 fp32-accumulate for the router logits, same `route()`. |
| **combine** | `native_moe_combine`: k contiguous **f32** rows, weights f32; first product rounds to f32, later products `fmaf` in expert order; shared expert added once afterwards (not router-weighted). "shared expert is ADDED, not weighted against." | same combine kernel. |
| **hyper-connections** | reads the **hc8 copies** (`hc_fused_read` in verify windows / `hc8_gr` fallback; `fused_gr` default on when no GPU stages): weights **int8 with one f16 scale per 32** values of a row; activations and residual streams **fp32** (`R[T][4][2560]`, `mhc.hpp`: "All activations are fp32"). Down/inject dots are fp32 `fmaf` over dequantized weights. The **up product is two-term**: `lo` split into **f16 hi + f16 lo** parts, both fed to `mma.sync.m16n8k16 f16×f16→f32`, each group's sums multiplied by its row's f16 scale into the fp32 total (`split_f16`, `hc_up_main_mma8`); sigmoid/softmax/Sinkhorn in fp32. Not a single-term form. | `Gemm::bf16_w` dequantizes the hc8 copy back to BF16 and runs cuBLAS BF16×BF16 fp32-accumulate. |
| **GDN** (36 layers) | `fused_gdn_step_norm` / `native_gdn`: conv+SiLU and L2 norms in fp32; **state `[128,48,128]` fp32**; recurrence `S ← gS + k(β(v − g Sᵀk))ᵀ` in **fp32** (one thread per (head,column), `g = __expf(gate)`); `o = (Sᵀq)/√128` fp32; out `rmsnorm(o)·γ·sigmoid(z)` fp32. No chunked solve on the decode path. | `gdn_prompt.cu`: recurrence over **16-token chunks on tensor cores**; q/k L2-normalised and rounded to **BF16**, state kept **fp32**; within-chunk solve `(I+L)^-1 diag(β)` in fp32 control, prediction K·S / history Q·S on **TF32 / BF16 MMA**; closing norm to **E4M3 per token** for the out projection (W8A8). `gdn_recurrence_bf16` variants. |
| **QSA attention** (12 layers) | `qsa_dec_attn` (T ≤ 8, arithmetic bit-identical to `qsa_decode_attn_batch`): reads the KV pools directly via page table + selection ids; **KV storage fp16 (served default) or int8 (gate condition: int8 codes + fp16 scale per 64 values)**; int8 cells `kv_gather_q8` dequantized to fp16 scratch; K/V converted to fp32 for scoring; **scores, online softmax and output in fp32**, 64-cell chunks merged in fp32. Indexer: raw-key cache **F16** (half-rounded then expanded to f32), f32 pooling, weighted RMSNorm, ReLU per head, f32 scores, top-k selection; measured fp16 vs fp32 indexer keys = 0 (25,500 of 25,500 rows equal). Weights `attn_q/k/v/o`, `indexer.q/k_proj` BF16/Q8_0 as above. | `qsa_prompt_attn`: int8 KV → QK on int8 tensor cores (q rounded int8 per 64), V decoded to fp16, PV on fp16 tensor cores, online softmax + output fp32; fp16 KV → QK fp16 mma fp32-accumulate, PV fp16. Precision doc: "q and p in fp16, one fp16 mma, fp32 accumulate". |
| **norms** | F32 weights (`1+w` folded at convert); `rms_norm_rows` and friends: fp32 sums (`fmaf`), `rsqrtf`, fp32 output. Norms are never quantized. | same F32 arithmetic; BF16 rows variant still FP32 math/output. |
| **residual stream** | **fp32** in decode: hyper streams `R` are fp32, the hyper up/write and all elementwise ops are fp32; the activation is quantized to int8 only at each quantized matmul's input (Q8_1). | prompt path: BF16 activations between GEMMs (`mixed_bf`, `mixed_h`), fp32 accumulations. |
| **KV cache** | **gate condition: int8** (`--kv int8`: int8 codes + fp16 scale per 64 values, storage-only; K/V dequantized before scoring). Served speed flags use `--kv fp16` (default). `q4_0` and `k8v4` exist and are measurably worse (below). | same cache and float dequant as decode. |
| **PLE** | table Q8_0 rows gathered and dequantized to fp32 (16 rows/token); `ple_key`/`ple_value` BF16 × fp32 activations and sums (`ple.hpp` / `native_ple_postops`: pinned llama.cpp build_ple arithmetic); conv1d taps F16, norms F32, post-ops fp32; result added to the residual stack in fp32. | `native_ple_postops_batch`: element-for-element the arithmetic of T single tokens. |
| **lm_head** | `output.weight` **Q8_0** held as bit-planes; two-stage verify head: screen reads scales + top 6 bits, bounds each logit within `1.5·Σ|y|` (widened for float rounding), scores exactly every row whose upper bound reaches the K-th largest lower bound — "every row of the exact top K is among them": **lossless by proof** for K ≤ 64, K=0 runs every row exactly; exact kernel = `native_mmvq`'s q8_1 × Q8_0 int32 dot, fp32. `int8 activations into the head` measured −0.00009 (−0.00012,−0.00005), 0.1 % of KLD. | same Q8_0 head kernels; sampling/gating only needs K. |
| **MTP / drafter** | DQ8 pack carries a drafter (`meta.mtp.expert_format = q2_0`): Q8_0 + BF16 dense, Q2_0 experts. Gate runs with `--spec 5` set by `ppl_gate.py`, but **drafting does not change output** unless `--relaxed-drafting` is set (275/275 greedy prompts identical, 62,271/62,271 rows bit-identical), and the gate teacher-forces reference tokens anyway. No contribution to 0.05568. | n/a |
| **softmax / elementwise / fast-math** | `fast math and approximate intrinsics` measured −0.0003 [−0.0012,+0.0006] lossless; some TUs built without fast math to match llama.cpp (`fused_gdn`/`native_gdn` use `__expf` deliberately). | same. |

---

## 3. Their measured per-component KLD attributions (only what applies to DQ8)

All from `docs/precision/qwen38-flash-next.md` ("Measured costs"), 100 chunks, **T 3**, **int8 KV**, tiers
pinned, 400 W RTX 5090 + 180 W RTX 5060 Ti (their doc box; same base file and same gate recipe as the 0.05568
row in `PACK-COMPARISON.md`, which was measured on 4× RTX 5060 Ti). The paired table's baseline arm is the
default pack = **Q6_K dense**, int8 KV — that is the one caveat: the kernel-arithmetic rows are single-variable
paired ablations on the Q6_K-dense pack, not re-measured on DQ8; only the dense rows are DQ8-specific.
"Lossless" = 95 % CI contains 0 or outputs bitwise equal.

| switch (DQ8-relevant) | paired ΔKLD [95 % CI] | top-1 pts | verdict |
|---|---|---|---|
| **Q8_0 dense, against BF16 dense** (this is DQ8's dense choice) | −0.0014 [−0.0025, −0.0003] | +0.27 | measurable, small: BF16 dense is ~0.0014 KLD better than Q8_0 dense |
| int8 hc copy (`hc8`) in decode | −0.0002 [−0.0014, +0.0011] | +0.02 | lossless |
| int8 activations into GDN and QSA projections | −0.0004 [−0.0014, +0.0006] | −0.04 | lossless |
| int8 activations into shared expert | +0.0005 [−0.0004, +0.0014] | −0.02 | lossless |
| int8 activations into head | −0.00009 [−0.00012, −0.00005] | 0.00 | measurable, 0.1 % of KLD |
| int8 activations into routed experts (W4A8) | +0.0002 [−0.0008, +0.0012] | −0.15 | lossless |
| fast math and approximate intrinsics | −0.0003 [−0.0012, +0.0006] | +0.11 | lossless |
| int8 KV against fp16 KV | +0.0000 [−0.0010, +0.0010] | +0.15 | lossless |
| fp16 KV prompt attention, one fp16 mma vs hi+lo parts | −0.0003 [−0.0012, +0.0006] | −0.09 | lossless |
| k8v4 KV / q4_0 KV | +0.0056 / +0.0093 | −0.20 / −0.38 | measurable — not used by the gate |
| CPU tier vs GPU tiers (98.8 % of rows on CPU) | −0.0005 [−0.0015, +0.0005] | +0.28 | lossless |
| prompt path against decode | −0.0000 [−0.0010, +0.0009] | +0.13 | lossless |
| verify window width T 1 against T 3 | 0 | 0 | **lossless, 5,100 of 5,100 rows bitwise equal** |
| fp16 against fp32 indexer keys (< 2,048 tokens) | 0 | 0 | no effect, 25,500 of 25,500 rows equal |
| **all roundings off** (BF16 dense, fp32 activations, fp16 KV, exact math) | KLD **0.05308 vs 0.06213** default; PPL 3.2866 vs 3.2975 | 92.55 vs 91.59 | −0.009 (15 %) total; "the Q8_0-dense pack alone gives −0.0059 of that" |

Reading of the aggregate: on the default pack the Q6_K dense choice was ~0.006 of the ~0.009 total; on **DQ8**
the dense choice is only ~0.0014 worse than BF16, so the **whole remaining kernel-arithmetic + activation +
KV + hc8 + indexer budget is ≲0.003 KLD**, and every individual row is ≤0.001 and inside its CI (except the
head's 0.00009). The DQ8 pack's 0.05568 is essentially its weight formats (Q8_0 dense + Q8_0 PLE + NVFP4
experts), not its kernel arithmetic.

Other DQ8-era numbers that belong to this gate and are worth keeping: drafting does not change output;
`--relaxed-drafting` / `--route-prior` / `--route-tail-skip` are off in the gate (all three are lossy and are
named as such in basalt's own docs); two-stage Q8_0 head is lossless by proof; the Q6_K tail-approximation head
(+0.0022) belongs to a different pack and does not apply.

---

## 4. Measurement condition: their gate vs ours (like-for-like check)

| element | basalt (what 0.05568 was measured under) | ours (`qualitygate`) | like-for-like? |
|---|---|---|---|
| base file | `flashnext-bf16-base.kld` (header: n_ctx 512, n_vocab 248,320, n_chunk 100) | the **same file** | **yes** |
| chunks / rows | 100 chunks of WikiText-2; first 256 tokens prompt; rows 256–510 scored (255/chunk = 25,500 rows) | same 100 chunks, same 25,500 rows | **yes** |
| scoring rule | `PplGate::row`; KLD = Σ_{logp_base > −16} exp(logp_base)(logp_base − lg[i] + lse), summed in double; `same`, `dlp`; llama.cpp base quantised log-probs | reproduced term for term in `qualitygate.rs`; rows.tsv readable by their `ppl_gate.py --report` | **yes** |
| context | `--max-context 4096` (set by `ppl_gate.py`) | `--context 4096` default | **yes** |
| **T** | **T 3**: verify-window width (`ppl_gate.py --t` default 3; `docs/precision/quality.md`: "default 3"; `PACK-COMPARISON.md`: "T 3"). Measured **bitwise invariant**: T 1 vs T 3 = 0 on 5,100 rows. | `--kld-t 66` (default) or 512: tokens per forward on our engine (T=66 = 8 forwards per 512-token chunk; T=512 = 1). **Not bitwise invariant**: T=66 vs T=512 differ by ~0.00022 on the mean; T=512 reads ~0.0002 low/high depending on tree (recorded: T=512 sat ~0.00022 above T=66 on the Phase-1 tree; on the shipped tree ~0.0009 low — config-dependent, quote T). | **no** — and the label "T=66 is basalt's condition" in `qualitygate.rs` / `CAMPAIGN-basalt.md` is **wrong**; 66 is our engine's `forward_arena` logits window (`PrefillLimits::chunk_tokens`), not theirs |
| path for scored rows | **decode path** verify windows (T=3 tokens, teacher-forced); prompt half (256 tokens) runs prompt path (MMQ experts + fp16 cuBLAS dense). Their prompt-vs-decode paired ΔKLD = −0.0000 [−0.0010,+0.0009]. | **prefill forward** of T tokens per call, fed through the chunk (our gate scores whatever the chunk forward produces) | **no** — but basalt's own prompt-vs-decode measurement says the path is worth ≤0.001 and centred on 0 |
| KV storage | **int8** (codes + fp16 scale per 64), `--kv int8` in the gate run; served speed flags use fp16 | **bf16** | **no** — basalt's int8-vs-fp16 KV measured +0.0000 [−0.0010,+0.0010] lossless |
| placement / flags | `--adapt-swaps 0 --peer-adapt-swaps 0`, tiers pinned, resident experts; `--spec 5` (drafting does not change output); lossy flags off | fixed `INFERNO_SHARD_LOAD=1` placement (2-term hyper layers 0–5 default, etc.) | comparable (both pinned); our engine's other kernel choices are what's under test |
| box | pack table on 4× RTX 5060 Ti (this box); official packs on 4× 5060 Ti; precision doc ablations on 400 W 5090 + 180 W 5060 Ti | 4× RTX 5060 Ti | same pack/bar; attributions cross-box |

**Verdict.** The 0.05568 bar is like-for-like on the *measured quantity*: same base file, same 100 chunks, same
25,500 rows, same scoring arithmetic, same 4,096 context. It is **not** an identical inference path: basalt's
number is a **decode-path, int8-KV, T=3** measurement; ours is a **prefill-forward, bf16-KV, T=66 (or 512)**
measurement. Basalt's own paired ablations bound both condition gaps at ≤0.001 and centred on zero (prompt vs
decode −0.0000; int8 vs fp16 KV +0.0000), so neither flips a 0.0007 margin, but both should be stated whenever
the bar is quoted. Our own instrument bias (T=66 vs T=512, ~0.0002) is the larger of the two and is *ours*, not
basalt's. A strict like-for-like arm for us would be `--kld-t 66` quoted as such (the lowest T our plan allows,
closest to a small teacher-forced window), with the caveat that our forward path is still the prefill path.

---

## 5. The comparison table (basalt DQ8 vs ours; our ΔKLD/ms are the recorded ledger values, slot-19 owns the full table)

Sign convention for our column: recorded contribution of the shipped/measured arm vs our baseline (negative =
lowers KLD = better). "ms" is wall or per-family device cost where recorded.

| component | basalt DQ8 quantization | basalt kernel arithmetic (gate path) | our quantization (as shipped) | our kernel arithmetic | our measured ΔKLD / ms |
|---|---|---|---|---|---|
| **dense projections** (attn q/k/v/o, GDN qkv/z/out, shared gate/up/down) | Q8_0, once from BF16 (ggml reference rounding) | q8_1 activations (int8 + fp16 scale/sum per 32) → int8 mma (`dense_tc`) / MMVQ, exact int32 block dot, fp32 scales; prompt: fp16 weights + fp16 cuBLAS fp32-accum | int8 weights with per-32 block scale (Q8_1 fold; 8-bit codes, same block granularity) | `gemv_q8_rows_mma32_batched` (`_f32x`), int8 MMA, Q8_1 shared fold; fold-free arm (per-row scale) measured +0.00895 → dead; dense int8 MMA and dense HMMA both recorded at 0 | dense int8 MMA **0**; dense HMMA **0**; family 1.73× basalt (fold 49.3 % of it, excluded for quality) |
| **lm_head** | Q8_0 (`output.weight`), 675 MB | q8_1 × Q8_0, int8 block dot; two-stage bit-plane head, provably lossless for top-K (K=0 all rows exact); int8 head activations −0.00009 | BF16 as stored (1.27 GB, untied); not requantized | bf16 matvec / head band (prefill head reads the 66-row band) | not separately listed in ledger (head not quantized; dense-family entries 0) |
| **token embedding** | Q8_0 (675 MB), dequant one row to fp32/token | gather + dequant fp32 | BF16 as stored, gather-only | gather | n/a (output-equivalent at 0 cost) |
| **routed experts** | NVFP4 as stored (E2M1 + UE4M3/16 + F32 tensor scale, bit-for-bit; FP32 tail) | **W4A8**: q8_1 int8 activations, exact int32 per 16-value sub-block, fp32 per-16 scale + tail; grouped; SwiGLU fp32; combine: f32 rows, FMA in expert order, shared added once after. Prompt path ≥1,024-token chunks: W4A4 FP4 tensor cores (not in gate); W4A8 measured +0.0002 lossless | **same NVFP4 as stored** (identical codes/scales) | default **fp4x2**: two-term FP4 block-scaled MMA (`moe_grouped_gemm_inplace*`, W4A4 two-term activation); `EXPERT_MMA=bf16` alternative dequant-to-bf16 HMMA | **fp4x2 +0.00028** vs bf16; **bf16 buyback costs +823 ms** (revised quality price list, NIGHT-LEDGER 03:20); default fp4x2 kept |
| **router** | BF16 as stored (126 MB) + BF16 shared gate | BF16×fp32 GEMV, fp32 logits; fp32 softmax over 512, stable top-10, `2^-14` renorm clamp | BF16 as stored | `moe_router_logits` bf16 (28.6 TF = 87 % of 32.9 TF bf16 probe peak; 1.31 ms/layer floor = 1.31× basalt at 100 % peak), fp32 softmax/top-10 | **router bf16 −0.00042** (recorded; negative = better) |
| **hyper-connections** | dense BF16 + F32 norm, **plus `hc8` int8 copy** (298 entries, int8 + f16 scale per 32; 713 MB) | decode reads hc8: weights int8/f16-per-32, **activations + residual streams fp32**; down/inject fp32 fmaf; **up product two-term fp16 (hi+lo) MMA**; sigmoid/softmax/Sinkhorn fp32. hc8 measured −0.0002 lossless | **BF16 as stored** (1.27 GB) | `ew_hyper_mma_single_layout_bf16` / `_fused_bf16` **one-term** on layers 6–47; `ew_hyper_mma_bf16` **two-term** on layers 0–5 (default `hyper_two_term_default_layers = 6`) | all-one-term vs two-term **+0.00066** (T=512); two-term 0–5 bought 0.05613 → 0.05495 at T=66 (**−0.00118**); fused read **−0.00080** (T=512); two-term 0–5 ≈ **+104 ms** on rank 0 (derived from the 15:30 rank-0 delta 2,789 → 2,685 when layers 6–11 were removed; 0–11 +195 ms; full revert +383 ms) |
| **GDN** (36 layers) | projections Q8_0, alpha/beta BF16, A_log/dt/conv/norm F32 | decode `fused_gdn_step_norm`: conv+SiLU+L2 fp32, **state fp32**, recurrence fp32, `__expf` gate, output norm fp32; prompt: 16-token chunks, q/k BF16, state fp32, solve fp32, TF32/BF16 MMA, E4M3 out-proj | projections **int8 Q8_1 fold** (per-32 shared block scale); scan tensor+blocked; rest F32/BF16 as stored | `gdn_prefill_mma` (tensor core scan) + **blocked solve** (16-row blocks on tensor pipe, 3-pass hi/lo) as default; Q8_1 fold kept | GDN tensor **+0.00001**; blocked solve **−0.00054** (T=512) / **+0.00009** (T=66); fold-free **+0.00895** → dead; blocked solve **−80.9 ms** wall; fold excluded for quality (+0.00895) |
| **QSA attention** (12 layers) | q/k/v/o Q8_0, indexer q/k_proj BF16, norms F32; **KV int8 in gate** (codes + fp16/64), fp16 served | decode: K/V dequantized, **scores/softmax/output fp32**; indexer key cache F16, f32 pooling/scores, top-k 2,048. Prompt: int8/fp16 KV on int8/fp16 tensor cores, q/p fp16, fp32 accumulate | q/k/v/o int8 (dense family), indexer BF16, KV **bf16** | `attn_prefill_rows` (bf16 V tile, cp.async staging), bf16/bf16 tensor cores; no attention KLD changes recorded (byte-identical digests through the night's attention cuts) | attention kernel cuts byte-identical (digest `607a6925aca5728f` etc.); no ΔKLD attributed; qsa family 0.92× basalt (beat) |
| **norms** | F32 weights (`1+w` folded) | fp32 sums, `rsqrtf`, fp32 output | F32 `1+w` as stored | fp32 | none attributed |
| **residual stream** | fp32 in decode | fp32 hyper streams / elementwise; int8 only at matmul inputs | f32 residual streams | f32 residual (issue-135 f32-residual-hmma) | none attributed |
| **KV cache** | **int8** (gate) / fp16 (served) / q4_0 / k8v4 | int8 storage dequantized before scoring; scores fp32; int8 vs fp16 KV +0.0000 lossless | **bf16** replicated | bf16 | n/a (more precise storage than their gate condition) |
| **PLE / n-gram table** | table **Q8_0**, 170 B/row, 54.4 GB, requantized once from the checkpoint's F8_E4M3 × BF16 scale; key/value BF16, conv F16, norms F32 | gather 16 rows/token dequantized to fp32; key/value BF16×fp32; post-ops pinned llama.cpp build_ple arithmetic in fp32; added to residual stack | **F8_E4M3 native checkpoint table** (51.2 GB, gather-only), projections BF16/F32 as stored | gather + key/value projections bf16, ple_project tiled (1.226× bench, bit-identical) | none attributed (PLE table never requantized on our side); ple family 1.12× basalt |
| **MTP / drafter** | mtp/dense (self-distilled, copied), mtp/experts Q2_0 | proposes only; gate teacher-forces; drafting does not change output | MTP design + acceptance rule + property test landed; not wired into quality | — | none (off the scored path) |

---

## 6. Where basalt is more precise, and less precise, than us

**Basalt more precise than us (the short list):**
1. **Hyper-connection up product:** basalt is **two-term fp16 (hi+lo) with fp32 activations/sums**, and its hc8
   int8-per-32 weights cost −0.0002 (lossless). Our default is **one-term bf16** on layers 6–47 (two-term only
   on 0–5): all-one-term costs **+0.00066** at T=512 against two-term, and two-term on 0–5 buys 0.00118 at T=66.
   This is the single component where basalt's arithmetic is clearly ahead and where most of our remaining
   quality budget lives. (Our weights are more precise — BF16 vs their int8 — but their kernel is not paying for
   it; their measured hc8 cost is ~0.)
2. **Routed-expert activations:** basalt's **W4A8** (q8_1 int8 activations, exact int32 per 16, fp32 scales) is
   measured **+0.0002 lossless**; our default **fp4x2** (two-term FP4 W4A4) costs **+0.00028** vs bf16 HMMA,
   and buying the bf16 arm back costs **+823 ms**. Same weight format (NVFP4 bit-for-bit), so the difference is
   purely activation arithmetic, and basalt's choice is cheaper *and* slightly more precise.
3. **KV storage in the gate condition:** basalt's int8-per-64 KV is half our bf16 bytes at +0.0000 measured KLD
   (lossless) — not a precision advantage over our bf16, but it is a bytes-per-quality trade they proved for free
   (relevant to decode VRAM, not prefill KLD).

**Basalt less precise than us (or equal):**
1. **lm_head:** basalt Q8_0 (int8 block dot, int8 head activations −0.00009, two-stage exact screen lossless);
   ours keeps **BF16** as stored — we are more precise here.
2. **Hyper-connection weights:** basalt reads int8 `hc8` (f16 scale per 32) in decode; ours keeps **BF16**.
   (Their loss is measured ≈0, so this is a precision statement, not a quality gap.)
3. **PLE table:** basalt requantizes the checkpoint's F8_E4M3 table to Q8_0 (one rounding); ours keeps the
   **native F8_E4M3** table. No separate attribution either way; width is disk, not speed (their own note).
4. **Dense weights:** basalt Q8_0 vs our int8-Q8_1 fold — both ~8-bit with per-32 block scales. Comparable;
   basalt's own Q8_0-vs-BF16 dense measurement is −0.0014 (Q8_0 is only ~0.0014 KLD behind BF16 dense).
5. **Hyper-connection activations / residual:** basalt decode fp32 streams and fp32 hyper arithmetic; ours
   f32 residual as well — parity.
6. **Norms / router / indexer keys:** both keep F32 norms (`1+w` folded), BF16 router weights + fp32
   softmax/top-10, BF16 indexer weights with F16 key cache (their F16-vs-F32 indexer-key delta measured 0).
   Parity, except our recorded router bf16 change reads −0.00042 (slightly better, not worse).
7. **GDN:** basalt decode is plain fp32 recurrence (no tensor cores, no chunked solve); prompt is 16-token
   chunked with BF16 q/k, fp32 state, fp32 solve, TF32/BF16 MMA and E4M3 out-proj activations. Our default
   tensor + blocked-solve GDN spends ~0 (tensor +0.00001; blocked solve −0.00054 T=512 / +0.00009 T=66).
   Parity-to-better for us; our Q8_1 fold is the same per-32 block-scale granularity as their q8_1 contract,
   whose GDN/QSA projections measure −0.0004 (lossless).

**Where our budget differs most — one line:** our two visible spends are **hyper one-term on layers 6–47**
(+0.00066 T=512 all-one-term basis; the shipped default already pays two-term on 0–5) and **expert fp4x2**
(+0.00028 with an +823 ms buyback), whereas basalt's *entire* remaining kernel-arithmetic budget on DQ8 is
≲0.003 KLD total and ≈0 per row (every row inside ±0.0015 CI; head 0.00009) — their 0.05568 is set by the
Q8_0 dense/PLE + NVFP4 weight formats, not by kernel arithmetic.

**Slot-19's question — can we buy back the GDN fold-free +0.00895 cheaply, per basalt's attributions?** No.
Basalt's only comparable rows are (a) int8 activations into GDN and QSA projections **with the per-32 q8_1 block
scale**: −0.0004 [−0.0014,+0.0006] lossless; and (b) W4A8 int8 expert activations **with exact int32 per-16
scales**: +0.0002 lossless. Both keep a per-16/per-32 local scale; neither supports a per-row-only scale.
Our fold-free arm replaced the per-32 block scale with a per-row scale and cost **+0.00895** — larger than
basalt's whole non-dense rounding budget (≲0.003) by 3×. Basalt's table has no component where a coarser-than-
per-32 activation scale is a cheap win, and the one thing its rows do endorse (int8 activations with per-32
scales) is what our shipped Q8_1 fold already does. So the fold remains the price of the scale precision; the
only cheap KLD buybacks basalt's attributions suggest are the ones we already hold: two-term hyper (their
standard) and, if anything, trading expert activations toward int8/W4A8 rather than our two-term FP4 — which
would be a *perf* arm against a +823 ms bf16 buyback, not a fold-free revival.

---

## 7. Residual risks / open items

- Our half of the comparison table is taken from the 2026-12-16 quality ledger / brief; slot-19 is producing
  the authoritative per-component numbers (including the shipped-default KLD and the T=66 fused arm in flight).
  Merge their rows in when they land.
- The precision-doc ablation table's baseline is the **Q6_K-dense** default pack on basalt's 400 W 5090 + 180 W
  5060 Ti box; only the dense rows are DQ8-specific, and the kernel rows were not re-run on DQ8. A DQ8-specific
  paired run would need basalt to rebuild the pack — not available here.
- The 0.05568 row in `PACK-COMPARISON.md` was measured on 4× RTX 5060 Ti; the official HF-card gate numbers
  (100 chunks, T 3, int8 KV, resident experts, tiers pinned, 5090 + 5060 Ti) match the same recipe. Treat the
  cross-box match as expected-but-not-proved here.
- `T=66 is basalt's condition` in `qualitygate.rs` / `CAMPAIGN-basalt.md` is a mislabel (basalt's gate is
  T=3; 66 is our forward_arena logits window). The bar itself is unaffected (their T is bitwise invariant,
  ours differs by ~0.0002 between T=66 and T=512); fix the comment/label separately.
- `hc8` header read: 298 entries = 288 main-layer HC matrices + `output_hc_down/up` + 8 MTP HC matrices; the
  pack also contains 100 (320,10240) and 100 (10240,320) matrices, consistent with 48×2×2 + output 2 +
  MTP 4 of each (48×2×(down,up) = 96 each + output + 2 MTP each = 98+2). Verified against the section bytes
  (712,920,832 B total).
