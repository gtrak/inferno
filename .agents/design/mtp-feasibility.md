# MTP feasibility — from the checkpoint's own tensors (I-058a)

CPU-only lane. Every number below is either **read from a safetensors header** (shapes, dtypes,
offsets), **quoted from a doc/issue that measured it**, or **arithmetic on those two** — and each one
says which. Nothing here was measured on a GPU in this lane.

**Byte numbers state `resident` or `per token`, always.** The 55.6 MB per-token figure this issue
started from is wrong by 15.6× (see §3); mixing the resident 2.698 GB into a per-token argument is the
error that produced it.

---

## 0. Verdict, in one paragraph

The checkpoint ships a **complete one-layer draft head whose non-expert tensors are byte-for-byte a main
indexed layer** — same names, shapes and dtypes as `model.language_model.layers.3.*`, 141,769,216 B
each. So the *layer* is nearly free to build: no new kernels, no new layouts, and the existing
`final_mixer` binder already matches its module-level hyper-connection mixer exactly. What is **not**
free is the per-token byte cost of a draft pass: **867.0 MB, of which 73 % is the second read of the
shared `lm_head`** and only 5.7 % is the 512-expert MoE. Because of that, **at k=1 the byte-model
multiplier is 1.08× at 70 % acceptance and its hard ceiling is 1.27×** — it cannot reach the ~1.6× the
bar needs while the draft pays a full head read per candidate token. The k=1 break-even acceptance is
**0.23–0.57 depending on how much adjacent-token routes overlap**, and that overlap is *not measured*.
`fc_embedding` + `fc_hidden` + the layer's own hyper blocks are ~4.5 % of a draft pass. In today's
inefficiency-bound engine (77.5 ms/token against an 8.8 ms byte floor) the same design measures
**1.11–1.37×**, because the draft's 3.6 ms is small next to the step; the multiplier is largest exactly
where the engine is worst, which is why the byte model is the one that decides the 150 tok/s question.

Recommendation: **do not start the implementation on this census.** Run the two measurements in §7
first (teacher-forced acceptance, and the adjacent-row route union). They cost one GPU decode run and
they decide go/no-go arithmetically: `M(α̂) × projected base tok/s ≥ 150`. If they pass, the shape in
`.agents/tasks/issue-058-mtp.md` is what to build, in the order given there.

---

## 1. Evidence base

| what | where |
|---|---|
| tensor names, dtypes, shapes, byte offsets | `model-00009-of-00010.safetensors` (9 tensors), `model-00010-of-00010.safetensors` (20), `model-fp8-mtp-ple.safetensors` (3,072) — read from each file's header only |
| `mtp.*` → file map | `model.safetensors.index.json` `weight_map`: 3,101 entries |
| module config | `config.json`: `text_config.mtp = {hybrid: true, layer_types: ["full_attention"], num_hidden_layers: 1, mtp_use_hidden_state_from_layer: null, rope_theta: 10000000}`, `mtp_num_hidden_layers: 1`, `mtp_use_dedicated_embeddings: false` |
| draft expert quant | `config.json` `quantization_config.quantized_layers.mtp.layers.0.mlp.experts = {quant_algo: FP8_PB_WO, group_size: 128}`; model card: "MTP routed experts use 128x128 block-scaled FP8" |
| engine step being multiplied | `77.500 ms/token`, kernels `42.27 ms`, fetch `33.4 ms` (268.2 MB at 8.0 GB/s, **17.5 exposed**), per-layer route readback `540–630 µs` — I-096, `.agents/design/headroom-to-target.md` |
| per-launch decode costs | `.agents/design/batch-one-kernel-audit.md` (I-065 instrument, `INFERNO_KERNEL_AUDIT=1`) |
| which decode paths are gated at `tokens == 1` | `core/src/model/exec.zig:2365, 3857, 3914, 5536, 4578` |
| arena/KV/plan algebra | `core/src/mem/placement.zig` (`kvBytesPerRank`, `stateBytesPerRank`, `placeMeasured`), pinned by `core/src/weights/shard.zig`'s plan tests |

There is **no HF reference for MTP**: `tools/ref-trace/reference/modeling_qwen4_exp.py` (and the
installed transformers copy) has no MTP module and sets `_keys_to_ignore_on_load_unexpected = [r"^mtp.*"]`.
So the module's *arithmetic* cannot be checked against HF, only against the fp32 oracle we write for it,
and its *usefulness* only by measurement (§7). The vendor's own serving example is
`--speculative-config '{"method":"mtp","num_speculative_tokens":1}'` — k=1 — plus "use expert parallelism
so the MTP expert width remains compatible with its 128x128 FP8 blocks".

---

## 2. Tensor census — 3,101 tensors, 2,698,026,496 B resident (2.698 GB / 2.513 GiB)

Counts and bytes are exact from the headers (`resident`, i.e. the whole module once).

| group | tensors | dtype | shape (out × in) | resident B | share |
|---|---:|---|---|---:|---:|
| `mtp.fc_embedding` | 1 | BF16 | 2560×2560 | 13,107,200 | 0.49 % |
| `mtp.fc_hidden` | 1 | BF16 | 2560×2560 | 13,107,200 | 0.49 % |
| `mtp.pre_fc_norm_embedding` / `_hidden` | 2 | BF16 | 2560 / 10240 | 25,600 | 0.001 % |
| `mtp.hyper_connection_mixer` (norm, down, up) | 3 | BF16 | 10240 / 320×10240 / 10240×320 | 13,127,680 | 0.49 % |
| `mtp.layers.0.attn_hyper_connection` (4 tensors) | 4 | BF16 | norm 10240, 320×10240, 10240×320, inject 4×10240 | 13,209,600 | 0.49 % |
| `mtp.layers.0.mlp_hyper_connection` (4 tensors) | 4 | BF16 | same | 13,209,600 | 0.49 % |
| `mtp.layers.0.mlp.gate` (router) | 1 | BF16 | 512×2560 | 2,621,440 | 0.10 % |
| `mtp.layers.0.mlp.shared_expert{,_gate}` | 4 | BF16 | 3 × 640×2560 + 1×2560 | 9,835,520 | 0.36 % |
| `mtp.layers.0.self_attn` (q,k,v,o,q_norm,k_norm,indexer qk + 2 LN) | 10 | BF16 | q 12288×2560, k/v 512×2560, o 2560×6144, indexer 640×2560 | 102,893,056 | 3.81 % |
| `mtp.layers.0.mlp.experts.{gate,up,down}` | 1,536 | **F8_E4M3** | gate/up 640×2560, down 2560×640 | 2,516,889,600 | 93.29 % |
| … `weight_scale_inv` per matrix | 1,536 | BF16 | (5,20) / (20,5) | (in above) | — |
| **total** | **3,101** | | | **2,698,026,496** | |

Per expert: **4,915,800 B** (`3 × 1,638,400` F8 + `3 × 200` inverse scales) → slab stride
`4,919,296 B`. Compare a main-model NVFP4 expert: `2,764,824 B` values+scales, stride `2,768,896 B`
(48 × 10 × that = 1.329 GB per token, which reconciles with the 1.32 GB/token the docs use).
**The MTP expert is 1.78× the bytes of a main expert** — its 128×128 FP8 is coarser than the main
path's NVFP4 with F8-per-16 scales, and that ratio shows up directly in the draft's fetch term (§5).

Dense (non-expert) mass: **181,136,896 B resident**, 6.71 % of the module.

### 2.1 The layer is a clone of main layer 3, tensor for tensor

Main layer 3 is one of the 12 indexed-attention layers. Its non-expert tensor set is *identical* in
names, shapes and dtypes to `mtp.layers.0.*`, and **both sum to exactly 141,769,216 B**:

| | main `layers.3` | `mtp.layers.0` |
|---|---:|---:|
| `attn_hyper_connection` (4) | 13,209,600 | 13,209,600 |
| `mlp_hyper_connection` (4) | 13,209,600 | 13,209,600 |
| `mlp.gate` | 2,621,440 | 2,621,440 |
| `shared_expert` + gate (4) | 9,835,520 | 9,835,520 |
| `self_attn` + indexer (10) | 102,893,056 | 102,893,056 |
| **non-expert total** | **141,769,216** | **141,769,216** |

Consequences, all of them load-bearing for cost: the draft layer takes the *same* attention kernel, the
same indexer path, the same hyper-connection kernels, the same shared-expert/router kernels, the same
KV layout (2 kv heads × 256 head_dim, rotary 64 = `partial_rotary_factor 0.25`), and the same
`rope_theta = 10,000,000` — so it needs **no new mRoPE tables and no new position grid**, and the arena
grows by KV + indexer only (§6).

---

## 3. Per-token bytes of one draft pass — and the 55.6 MB correction

A k=1 draft pass is: gather `embed_tokens` for the candidate token → 2 pre-norms → `fc_embedding` +
`fc_hidden` → the module mixer → 1 layer (hyper → attention+indexer → hyper → router → 10 of 512 FP8
experts + shared expert) → the **target's** `lm_head` for the candidate's argmax.

`per token`, whole-model convention (each weight read once across the 4 ranks — the same convention as
the 3.74 GB step, so the ratio is like-for-like):

| term | per-token B | of the pass | basis |
|---|---:|---:|---|
| `lm_head`, shared, **EP4/E4M3 as shipped** | 636,692,480 | 73.4 % | 248,320×2560×1 + 248,320×4; `lm_head` is in the FP8 whitelist (`weights/dense_fp8.zig`) |
| the layer: attention+indexer, hyper×2, router, shared expert | 141,769,216 | 16.4 % | header sum, §2.1 |
| `fc_embedding` + `fc_hidden` + 2 pre-norms | 26,240,000 | 3.0 % | header |
| module `hyper_connection_mixer` | 13,127,680 | 1.5 % | header |
| 10 of 512 FP8 experts | 49,158,000 | 5.7 % | 10 × 4,915,800 |
| **draft pass, per token** | **866,987,376** | 100 % | 867.0 MB = **23.2 % of the 3.74 GB step** |

Resident vs per token, side by side, because this is where the brief went wrong:

| | resident | per token (k=1 pass) |
|---|---:|---:|
| 512 FP8 experts | 2,516,889,600 (93.3 %) | 49,158,000 (5.7 %) |
| everything else | 181,136,896 (6.7 %) | 817,829,376 (94.3 %) |
| **module** | **2,698,026,496** | **866,987,376** |

**The correction, with the arithmetic.** The brief's "per token ≈ 55.6 MB (1.5 %)" reproduces only as a
*per-rank, head-omitted* number: non-head dense per rank `181,136,896/4 = 45,284,224` + experts per rank
`49,158,000/4 = 12,289,500` = **57.57 MB** (and 57.57/3740 = 1.54 %). It is wrong in one dimension and
right in another:

- right that the 512 experts contribute only ~1.3 % of the step per token (49 MB of 3.74 GB) — the
  resident 2.698 GB must never be divided by a step;
- wrong that the *pass* therefore costs 1.5 %: the pass also reads the whole dense layer **and the shared
  `lm_head`**, which together are 778.5 MB = **20.8 % of a step**. The head alone is 13× the 55.6 MB.

Two follow-on corrections of the same kind:

- **"its own cold expert fetches (~25 MB ≈ 3 ms on one link)"**: the draft's expert set is 49.16 MB
  whole-model. With EP=4 that is 12.29 MB per link = **1.54 ms** at the measured 8.0 GB/s; all on one
  link (EP=1) it is **6.15 ms**. 25 MB / 3 ms matches neither, and it is not the sum of anything in the
  census.
- **"`fc_embedding` (248,320 × 2560) is about half the head's resident bytes"**: `fc_embedding` is
  2560×2560 = **13,107,200 B = 0.49 %** of the module and **1.03 %** of `embed_tokens`
  (248,320×2560×2 = 1,271,398,400 B). It is half of the *`fc`/pre-norm group* (26,240,000 B) and that is
  all. It shares nothing with `embed_tokens` in bytes; what it consumes is the *gathered row* of
  `embed_tokens`, 5,120 B/token.

---

## 4. Q1 Depth — one layer, applied as many times as you ask (k is a runtime choice), k=1 shipped

The tensors that decide it:

1. **Exactly one instantiated layer** — `mtp.layers.0.*` and nothing else; `text_config.mtp.num_hidden_layers = 1`,
   `mtp_num_hidden_layers = 1`. There is no per-depth tensor anywhere in the 3,101 (no `layers.1`, no
   depth embedding, no k-specific head).
2. **The module is a function of (next-token embedding, hidden)**, and both inputs are 2560 wide:
   `fc_embedding` 2560×2560 and `fc_hidden` 2560×2560, each fed by its own pre-norm. Its output is a
   2560-wide hidden — i.e. **of exactly the type it consumes**, so `h_{i+1} = M(embed(t_{i+1}), h_i)`
   iterates without any adapter. This is what makes k>1 possible with one set of weights.
3. **`mtp_use_dedicated_embeddings = false`** and no vocab-width tensor in the group: the embedding it
   is fed is the *target's* `embed_tokens`, at every depth. (A dedicated embedding would have made the
   recursion ambiguous; this is the flag that rules it out.)
4. **The draft keeps its own KV** (`k_proj`/`v_proj` 512×2560, `k_norm`, and its own indexer), so
   successive drafted positions can attend to each other and to the context. A one-shot predictor would
   not need them.
5. **The module carries state across applications** — `mtp.hyper_connection_mixer` (top-level, 10240-wide
   = `hc_count 4 × 2560`) plus the layer's two hyper blocks and `block_inject_weight` (4×10240). That is
   the mechanism by which depth-i information reaches depth-i+1, and it exists precisely because the
   module is applied more than once.

So: **structurally k is arbitrary** (weights shared). What is *not* established is that the head was
trained to be chained: per-depth acceptance is a quality question, measured only (§7, metric M1b), and the
vendor's own example is `num_speculative_tokens: 1`. Treat k as a **config value with k=1 as the shipped
default**, and let §5's tables — not intuition — decide whether k>1 is worth enabling.

---

## 5. Q2 Sharing, Q3 the multiplier

### 5.1 What the draft reuses, and what it duplicates

| | evidence | consequence |
|---|---|---|
| **`embed_tokens` reused** | `mtp_use_dedicated_embeddings: false`; no vocab-width tensor in the group | the gather is the existing host-side path; 5,120 B H2D per draft token (negligible) |
| **`lm_head` reused, row-split** | no `mtp.lm_head` / output tensor exists, and the widest output anywhere in the group is q_proj's 12,288 against the vocab's 248,320 | the draft's logits are the target's head applied to the draft's hidden, so the draft needs **the same all-ranks reduction the target's step does** — 636.7 MB/token aggregate, 159 MB/rank, and a second full-vocab read per candidate |
| **mRoPE tables reused** | `mtp.rope_theta = 10,000,000` = `rope_parameters.rope_theta`; rotary width 64 = `rotary_dim` in `placement.zig` | no new cos/sin tables, no new position grid |
| **module mixer binder reused** | `mtp.hyper_connection_mixer` = {`hc_norm`, `input_mix_weight_down`, `input_mix_weight_up`} and *no* `block_inject_weight` — exactly `manifest.FinalMixer` + `fillFinalMixer`, whose doc comment already says "the final hyper-connection mixer has no block injection weight" | the existing binder takes it unchanged (into a second `FinalMixer` record) |
| **whole layer duplicated** | §2.1: 141,769,216 B, tensor-for-tensor | a *second* KV cache, a second indexer table, a second expert set — the costs in §5.2 and §6 |
| **512 experts duplicated, at worse precision** | FP8_PB_WO 128×128 vs main NVFP4 | 1.78× bytes per expert, 2.52 GB resident |

### 5.2 The multiplier — two models, because they disagree and both matter

Notation: `D = 2.39 GB` per pass (target dense + head at the shipped FP8, `headroom-to-target.md`);
`e = 0.132907 GB` per row (48 layers × 10 experts × 2,768,896 B); `draft = 0.8670 GB` per draft token
(§3); `base = 3.74 GB` per emitted token today; `U(n) = 512·(1 − (502/512)^n)` distinct experts per layer
for `n` rows (independent routing: `U(2) = 19.80`, `U(3) = 29.42`, `U(5) = 48.08`); tokens per round
`= 1 + Σ_{i=1..k} α^i`.

    per_token(k,α) = [ D + e·U(k+1) + k·draft ] / [ 1 + Σ α^i ]        M = base / per_token

**Model A — byte-bound (the end state, and the one the 150 tok/s question is asked in).** Weights counted
once, at 427 GB/s.

| k=1 | tokens/round | round GB | per token GB | **M** |
|---|---:|---:|---:|---:|
| α = 30 % | 1.300 | 5.889 | 4.530 | **0.83** |
| α = 50 % | 1.500 | 5.889 | 3.926 | **0.95** |
| α = 70 % | 1.700 | 5.889 | 3.464 | **1.08** |
| α = 85 % | 1.850 | 5.889 | 3.183 | **1.18** |
| α → 100 % | 2.000 | 5.889 | 2.944 | **1.27** ← hard ceiling for k=1 |

**k=1 break-even α depends on one unmeasured quantity — how much adjacent rows' routes overlap:**

| `U(2)` (distinct experts for a 2-row verify) | round GB | break-even α |
|---:|---:|---:|
| 10 (perfect overlap) | 4.586 | **0.226** |
| 12 | 4.852 | **0.297** |
| 15 | 5.251 | **0.404** |
| 19.8 (independent) | 5.889 | **0.574** |

**k sweep, byte model, independent routing** (the ceiling rises with k but so does the cost, so k>1 only
pays at high acceptance):

| | tokens/round | round GB | per token GB | M |
|---|---:|---:|---:|---:|
| k=2, α=0.70 | 2.19 | 8.03 | 3.67 | 1.02 |
| k=2, α=0.85 | 2.57 | 8.03 | 3.12 | 1.20 |
| k=4, α=0.70 | 2.77 | 12.25 | 4.42 | 0.85 |
| k=4, α=0.85 | 3.71 | 12.25 | 3.30 | 1.13 |
| k=4, α→1 | 5.00 | 12.25 | 2.45 | 1.53 (ceiling) |

**One design lever would change all of the above**: a **restricted draft vocabulary** (the competitor's
container has an `mtp/draft_vocab` section for exactly this; our checkpoint has no such tensor, so the
subset would have to be a chosen/served set, and the acceptance cost of restricting it is a measurement).
At a 32,768-row draft vocab the head read falls 636.7 → 84.0 MB and the draft pass to 314.3 MB:

| k=1, 32k draft vocab | `U(2)=12` | `U(2)=19.8` |
|---|---:|---:|
| break-even α | **0.150** | **0.427** |
| M at α=0.70 | 1.48 | 1.19 |
| M at α=0.85 | 1.61 | 1.30 |

**Model B — measured latency, today's engine** (77.5 ms/token; components in §5.3). `M = 77.5·(1+α) / (C_verify + k·C_draft)`,
`C_draft = 3.6 ms`:

| k=1 | verify as today's code would run it (115 ms) | verify fixed to decode form (102 ms) | + route overlap `U(2)=12` (92 ms) |
|---|---:|---:|---:|
| α = 30 % | 0.85 | 0.96 | 1.05 |
| α = 50 % | 0.98 | 1.10 | 1.21 |
| α = 70 % | **1.11** | **1.25** | **1.37** |
| α = 85 % | 1.21 | 1.36 | 1.50 |
| break-even α | 0.53 | 0.36 | 0.24 |

**Why the two models differ, and which one to believe.** Today's step is 8.8× its 8.8 ms byte floor, so
3.6 ms of draft is cheap *relative to the step*; that is a property of our inefficiency, not of MTP. As
residency, the route readback and graphs land, the step approaches its floor and Model A is what is left.
**A multiplier that shrinks as the engine improves cannot be the mechanism that reaches 150 tok/s** —
unless the draft's own per-token bytes come down (draft vocab) and the routes overlap.

Also worth stating plainly: **the dominant draft term is not the MoE, it is the shared head.** 73.4 % of
a draft pass is `lm_head`. Any MTP budget argument that starts from "one layer instead of 48" has the
wrong denominator.

---

## 6. Q4 The serial cost, per component, measured vs inferred

A draft pass is a **second sequential pass**: it cannot overlap the verify (its input is the verify's own
output hidden — well, the *previous* step's), and a k=1 round adds exactly one layer's worth of work plus
one head read, one route readback, one cold expert fetch.

| component | value | basis |
|---|---:|---|
| draft route readback | **0.54–0.63 ms** | **measured** (I-096: 540–630 µs/layer), taken as fully exposed for a single-layer pass |
| draft cold expert fetch, EP=4 | **1.54 ms** | **measured rate** (8.0 GB/s) × **arithmetic** 12.29 MB/rank |
| draft cold expert fetch, all on one link | 6.15 ms | measured rate × 49.16 MB |
| draft layer kernels (attention+indexer 370 µs, MoE non-expert ~160 µs, 10 FP8 experts 274 µs, 3 hyper blocks 243 µs, `fc` pair 58 µs) | **~1.11 ms** | **measured per-launch** (I-065 audit and I-096's grouped GEMV) × **inferred** layer mix + the 1.78× FP8 expert byte ratio |
| draft's own `lm_head` read (159 MB/rank at roofline) | **0.37 ms** | **inferred** at the measured 427 GB/s. The I-065 audit's 2.7 ms is a *different* quantity (the whole 1.271 GB BF16 head in one launch on one card), so it is a scale check on the roofline, not a substitute for this term |
| **`C_draft` total** | **3.5–4.0 ms** | sum of the above; the spread is the head's |

Then the **verify pass**, which is where the surprise is: in today's code a `k+1 = 2` row pass is not
"a decode step plus ε". It takes the **prefill** form of attention (`exec.zig:2365`,
`recurrent_form = tokens == 1 and past > 0`) and falls off the `tokens == 1` fast path in three places
(`exec.zig:3857, 3914, 5536`), and at `tokens > 1` it uploads the route per layer (`exec.zig:4578`).

| verify term | value | basis |
|---|---:|---|
| the step itself | 77.5 ms | **measured** |
| shared expert + router f32 fall back to the 64-row tiled kernel: (177+153+78) − (66+41+37) = 264 µs × 48 | **+12.7 ms** | **measured per-launch**, both variants |
| second row's extra distinct expert slabs (~9.8/layer) through the grouped GEMV | **+7.2 ms** | **measured** family rate (154 µs/layer for 10 slabs) × arithmetic |
| second row's extra cold expert fetch: +262.8 MB/rank at the measured 52 % exposure | **+17.2 ms** | measured rate and exposure ratio × arithmetic |
| prefill-form attention + per-layer route upload | **not costed** | **unknown**; also the reason the ids-unchanged gate cannot pass until it is decode-form (§7, M3) |

So **`C_verify(2) ≈ 115 ms` as the code stands, ≈ 102 ms once attention is decode-form and the row-split
f32 path is extended to small token counts** (both are code-shape fixes, not new kernels — the audit
states `moe_dense_f32_gemm_row` is byte-identical per output column, and the slab GEMV already loops rows).

Per-round launch count: ~2,382/token measured, so a round is ~2,432 — the draft adds ~2 %, and the launch
floor (~3.8 µs, measured) is already inside the kernel numbers above.

---

## 7. Q6 Acceptance — the measurement, its metric and its criterion

**Nothing about acceptance is known.** No number is proposed here as a target; the criterion below is
derived from the measurements the same run produces.

**M1 — teacher-forced k=1 acceptance (the deciding experiment).**
Run the real checkpoint with the **shipped FP8-dense default** on one card (or TP=4), the project's two
A/B prompts, and `N = 256` target-greedy tokens per prompt. For each position `t`: take the target's
hidden `h_t` and its argmax `a_t`; feed `(embed_tokens(a_t), h_t)` to the draft; take the draft's argmax
through the **same row-split `lm_head`** with the same all-ranks reduction; count a hit iff
`draft_argmax == a_{t+1}`.
*Metric*: `α̂ = hits / N` per prompt, with a **Wilson 95 % lower bound**. Report the two prompts
separately (they are known to differ: 279 / 660).

**M1b — per-depth acceptance** (only if k>1 is under consideration): chain the draft to depth 2, 3, 4
and report `α_2 = P(d^2_t == a_{t+2})` etc. This is the only evidence for or against §4's "k is arbitrary".

**M2 — the adjacent-row route union.** From the same run, per layer, record the top-10 of each position
(the existing `route_stats` history already stores exactly this at `tokens == 1`) and compute the distinct
count for windows of 2, 3, 5 rows. `U(2)` is the single unknown that moves the k=1 break-even from 0.23 to
0.57 (§5.2), and it is free to obtain.

**Criterion (arithmetic, not invented):**
1. `α_break-even = (C_verify(k+1) + k·C_draft) / C_step − 1` in the latency model and
   `(D + e·U(k+1) + k·draft)/base − 1` in the byte model, each computed from **that run's** measured
   `C_step`, `C_draft`, `C_verify` and `U(2)` — never from this document's numbers.
2. **Go** iff the Wilson lower bound on `α̂` exceeds `α_break-even` on **both** prompts, in **both**
   models, and `M(α̂) × projected base tok/s ≥ 150` (the bar), where the base projection is the project's
   own measured component sum.
3. **No-go** if the byte-model `α_break-even` at the measured `U(2)` exceeds the measured `α̂` upper bound.
4. Label everything short-context: M1 is a 256-position measurement, and per §7i of the plan no
   short-context quality claim transfers to 262,144.

**M3 — correctness gates, not acceptance** (must be in place *before* M1 can be trusted to mean anything):
speculative greedy ids == non-speculative greedy ids **bit-identically**; after a rejection, position and
KV/indexer state equal a no-speculation run at the same point. That requires the verify to run
**decode-form attention** (`recurrent_form` must not be `tokens == 1`-gated) and the row-split f32 path to
accept `tokens = k+1` — the two fixes costed in §6.

---

## 8. Q5 Loader readiness — what exists, what refuses, what binding costs

**Do we already load `mtp.*`?** No. `core/src/weights/manifest.zig:52` has
`deferred_prefixes = { "mtp.", "model.visual." }`; the classifier returns `.deferred` for every one of
them ("Recognised, counted, unused"), and `shard.zig:281` skips them ("not this engine's to load").
`load_api.zig:161` and `shard.zig:1499` carry a `deferred_bytes` field that reports their size. The
manifest reconciles against the index's `metadata.total_size` (132,639,846,394 B) exactly, so **the 3,101
tensors are already counted — 2,698,026,496 B — and never read**.

**Does anything refuse them?** Nothing refuses them; but three things must not be broken when they stop
being deferred:
- `config.zig` already parses `mtp`, `mtp_num_hidden_layers`, `mtp_use_dedicated_embeddings`
  (`MtpConfig`, "one speculative-decoding layer, deferred for now").
- The plan constants are 48 layers / 12 indexed / 36 GDN (`placement.zig`). **The draft layer must not
  join that walk** — it is a separate module with its own layer index 0, its own KV, and no GDN state.
- The tensors live in **three files**: 9 in shard 9, 20 in shard 10, and the 3,072 expert tensors in
  `model-fp8-mtp-ple.safetensors` — the same 53.7 GB file the n-gram table is read from. Binding the
  module therefore touches the big file, which is host-resident today.
- `quant.zig` already has the FP8 128×128 blockwise decoder ("the layout of the MTP experts") and
  `gemv.zig` the matching tiled path, so the expert dtype is not new work.
- `tools/ref-trace/make_tiny.py` **forbids** `mtp.` keys in the tiny fixture; that stays.

**What binding costs, weight side** (`resident`, per rank — the arena is not involved here):

| shape | per rank | shipped slabs (2,768,896 B) |
|---|---:|---:|
| replicated module | 2,698,026,496 | 974 |
| dense TP=4 + experts EP=4 (the engine's existing dense/expert modes) | 713,848,704 | 258 |

**What binding costs, state side** (the `CARVE`/budget machinery — `kvBytesPerRank` + the indexer term in
`stateBytesPerRank`; the draft layer is `full_attention`, so **no GDN state and no new mRoPE tables**):

| context | KV for one layer (bf16, K+V, 2 kv heads × 256) | indexer (128-wide key + pooled key at ratio 4) | **total added to the arena** |
|---:|---:|---:|---:|
| 4,096 | 8,388,608 | 1,310,720 | **9,699,328 B (3.5 slabs)** |
| 262,144 | 536,870,912 | 83,886,080 | **620,756,992 B (224 slabs)** |

The machinery does not *refuse* the extra layer: `placeMeasured` shrinks the hot expert set until
everything fits (`hot_slab_count` falls, `tier_bytes` rises). So the cost is **displacement, not
refusal** — and at 262,144 it is measurable in the thing that paces the step:

| what is added | slabs displaced (shipped stride) | effect on the 262k plan's 2,510 hot slabs (`shard.zig` pins 2,510) |
|---|---:|---|
| draft KV + indexer at 262,144 | 224 | 2,510 → ~2,286; under a uniform-random slab model the cold-hit rate rises 59.1 % → 62.8 %, i.e. **≈ +16 MB/token of fetch ≈ +2 ms/token** |
| module weights, EP=4/TP=4 shape | 258 | a further ~10 % of the hot set |
| module weights, replicated | 974 | 2,510 → ~1,536; cold rate 59.1 % → 75.0 %, i.e. **≈ +72 MB/token ≈ +9 ms/token** |

At 4,096 the state term is 3.5 slabs, i.e. noise; the weight term is the same 258/974.

The uniform-random model above is an **inference**, not a measurement — `route_stats` measures the real
working set (I-049/I-068), and the displacement figure should be re-derived from it rather than quoted.

---

## 9. What would overturn this document

1. **`U(2)` is much lower than 19.8.** If adjacent-token routes overlap heavily (`U(2) ≤ 12`), the k=1
   byte break-even falls to ~0.30 and M at α=0.70 is 1.31 — a materially different recommendation.
2. **A restricted draft vocabulary.** It cuts the draft pass from 867 MB to 314 MB and takes M at α=0.70
   to 1.19–1.48. It is a *product* decision (it changes what the draft can propose), not a fork of this
   analysis.
3. **The head is not actually FP8 in the draft path.** If `lm_head` binds BF16 for the draft, the head
   term doubles to 1.271 GB/token and the k=1 ceiling falls to 1.13×.
4. **`fc_embedding`/`fc_hidden` are not two summed 2560×2560 projections.** The shapes are consistent with
   a 5,120→2,560 `Linear` split on the input axis, and there is no HF module to check it against; the
   draft's *arithmetic* must be pinned by the fp32 oracle before any acceptance number means anything.
   (The two-norm structure rules out a fused single norm, so the sum form is the only one the tensors
   support — but "supported" is not "verified".)
5. **The step stops being byte-bound** (graphs + readback removal take it to ~20 ms while still reading
   3.74 GB/token): then Model B governs again and M ≈ 1.5 at α=0.85.

## 10. Residual risk list

- Acceptance is **unmeasured** in every direction; §7 is the only cure.
- The draft layer's forward has **no reference** (no HF module). The oracle plus the ids-unchanged gate is
  the whole correctness story.
- `fc` ordering, the mixer's position, and the hyper-stream carry across depth are **shape-consistent but
  unverified**; they are the three places a wrong guess would produce plausible, wrong text.
- The k=1 ceiling (1.27×, byte model) is below the ~1.6× the bar needs. If the bar is the objective, MTP
  at k=1 is **not sufficient on its own** — it needs the draft-vocab lever and route overlap, and even
  then reaches ~1.5–1.6× only at α ≥ 0.85.
