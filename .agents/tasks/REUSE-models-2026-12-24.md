# Model-family reuse and the next family: Mistral NemoChonk-Nano (95B-A7B) — 2026-12-24

Question from the operator: how much of the Zig core is reusable across model families; we target
Mistral NemoChonk-Nano after beating basalt on Qwen3.8-Flash-Next-NVFP4; what work makes more of it reusable.

Checkpoint on this box: `/mnt/model-weights/NemoChonk-Nano-95B-A7B-Preview` (59 GB, 4 shards + index,
60,861 tensors, `params.json` + `tekken.json`; README: "Mistral 5 Nano Preview", Mistral/n4-v6 tokenizer,
95.2B total / 6.7B active, 1M context, MXFP4 routed experts, FP8 dense, GDP linear attention + sparse DSA).

## 0. Bottom line

Core Zig is **~158k lines** (kernels 55.1k, model 55.2k, weights 17.7k, hw 10.6k, ref 8.2k, mem 6.9k,
abi 2.1k, bench 1.6k) + 28.3k CUDA. Against a *near-relative* family (which NemoChonk is — see §2):

| class | LOC | share | what it means for family #2 |
|---|---:|---:|---|
| **Reusable as-is / behind a descriptor** — generic engine plumbing and generic kernel bodies | ~85-95k | ~55-60 % | hw/*, mem/*, abi, multi/collective/handles, shard/placement, safetensors, gemv/gemm/elementwise/moe-routing machinery, attention gather/mask/split-K/prefill, host Rust engine (sampling, suffix drafter, spec, server, perf, cache) |
| **Same patterns, family-shaped** — adapted or re-instantiated per family | ~55-65k | ~35-40 % | `model/{exec,loaded,state,glue}.zig`, `weights/{manifest,config}.zig`, `kernels/{gdn,ple,attention-indexer}.zig`, `ref/*`, `vision/tower.rs` |
| **Genuinely new for NemoChonk** | ~10-15k | ~7-10 % | GDP recurrence variant, DSA with MQA+FP8 KV/indexer, latent-bottleneck MoE + squared_relu + router bias/shortcut, ue8m0/mxfp4 codec variants, tekken tokenizer, wide-residual stream update |

Rough port cost: **weeks** for a new family *after* the adapter seam exists (the design doc's own
estimate), and today's tree is **single-model by construction** (no adapter seam; Qwen names/shapes are
hardcoded through manifest, config, exec, loaded). Without the seam it is a fork, not a port.

## 1. Where the coupling actually is (measured by inspection)

1. **`weights/manifest.zig` (2.4k) is a Qwen tensor-name switch.** `classify()` matches literal names
   (`model.layers.`, `linear_attn.in_proj_qkv`, `self_attn.q_proj`, `hyper_connection_mixer`,
   `mtp.*`, `model.visual.*`, `ple.*`); an unknown tensor is `error.unknown_tensor`. The `Layer` struct
   (manifest.zig:323) names Qwen's exact slots (`attn_hyper_connection`, `linear_attn`, `self_attn`,
   `ple`). `config.zig` mirrors **every key of Qwen's `text_config`** (asserts on
   `validateAttention/validateLinearAttention/validatePle`). Nothing else in the engine knows tensor names.
2. **`model/exec.zig` (18k) + `model/loaded.zig` (17.3k)** are the Qwen layer program: the GDN/QSA/hyper/
   PLE ordering, projection list, norms, MoE shared-expert + routed flow, indexer/top-k, MTP draft,
   A2 route speculation + adaptive policy, verify rows, snapshots, layer-split hop ring, decode-form
   dispatch (`decodeForm`), `*_counted` sync forms. The *mechanisms* (split-K rows attention, fold,
   adaptive A2, fused silu, hyper tiles, counted kernels) are valuable and generic in spirit, but they
   are written against Qwen's structures.
3. **Kernel families** (`kernels/*.zig` + `.cu`) are mostly generic shapes, but the **model-specific
   math** lives in: `gdn.*` (4.0k, Qwen's GatedDeltaNet), `ple.*` (4.8k, Qwen's hashed n-gram PLE —
   NemoChonk has no PLE), the QSA indexer parts of `attention.*` (~7.8k total, the majority reusable
   sparse-attention machinery), and the format specialisations in `weights/{dense_fp8,dense_int8,
   expert_int8,hyper_hc8,pack_nvfp4}.zig`.
4. **`ref/` (8.2k)** is the oracle/reference model for Qwen (tests + byte-identity gates). Per-family.
5. **Host Rust (38.3k)** is mostly model-agnostic (openai server, sampling, suffix drafter, sampled
   spec, MTP verify, prefix cache, perf harness); family-specific are `vision/*` (4.6k, Qwen3-VL
   27-block ViT constants), tokenizer/chat-template, `config.rs` FOREIGN_VARIABLES list, and the
   core ABI bindings (`load/abi_generated.rs`).

## 2. NemoChonk-Nano vs Qwen3.8-Flash-Next — why this is a near-relative port

`params.json`: `dim 3072, n_layers 72 sublayers (44 layer indices: 40 attention + 4 dense-FFN),
head_dim 256, n_heads 16, n_kv_heads 1, vocab 262144, max_position 1048576, rope_theta 10000`,
`hybrid_layer_pattern "M-M-M*EMEMEM*..."` = 32 M (GDP) + 8 `*` (DSA) attention sublayers, 28 E (MoE)
+ 4 `-` (dense FFN) sublayers; `first_k_dense_replace 0`.

| NemoChonk component | Qwen Flash-Next equivalent | Reuse verdict |
|---|---|---|
| **GDP** linear attention (32 layers): `wq,wk,wv,wo,wo_gate,w_beta,w_decay`, `decay.A_log/dt_bias`, `q/k/v_conv1d` (kernel 4), `o_norm`, `num_householder 3`, n_qk_heads 24, n_v_heads 24, qk_head_dim 128, v_head_dim 64, output_gate mamba2, softplus decay | GDN (36 layers): fused `in_proj_qkv`, `in_proj_z` gate, `in_proj_a/b`, conv1d, `out_proj`, gated RMS norm, A_log/dt_bias | **Pattern reuse high, kernel new**: same gated-delta family (conv prologue → decay → delta rule → gate → norm/out); the state/conv/scan/chunk mechanics carry over. New: separate q/k/v projections, Mamba2 output gate (`wo_gate`), **num_householder 3** (3 reflections in the update), qk 128 vs v 64 head dims |
| **DSA** sparse attention (8 layers): `wq,wk,wv,wo` with fp8 block scales (`qscale_weight`), indexer 4 heads/128 dim (`wq_b, wk, k_norm, q_input_norm, weights_proj`), `topk 2048`, `fp8_indexer`, `fp8_kv_cache`, `rope_head_dim 0` in indexer, n_kv_heads 1 (MQA) | QSA (12 layers): `q/k/v/o_proj` + indexer qk/norm, topk ~2049, bf16 KV | **Machinery high reuse** (indexer score → top-k → gather → compacted attention → split-K rows → prefill MMA). New: **FP8 KV cache** + **FP8 indexer** (block-scaled), **MQA n_kv_heads=1**, fp8 projection scales |
| **wide_residual**: `attention_connection`/`ffn_connection` with `reader.read_logit`, `writer.write_logit`, `writer.discount.retention_logit`, `num_residuals 3`, retention init .999 | hyper-connections: `hc_count` streams, up/norm/down mixers, `hyper_hc8` | Same idea (learned multi-stream residual read/write/discount); **new small kernel** for scalar-logit write/retention/read over 3 streams; can live beside `ew_hyper_*` |
| **MoE**: 512 experts top-10, `experts.N.w1/w2` (**mxfp4** packed, block-32), **latent bottleneck**: `routed_expert_down_proj` (3072→768), `routed_expert_norm` (RMSNorm 768), `routed_expert_up_proj` (768→3072), expert_hidden_dim 4096 in latent 768, `shared_experts.w1/w2` (fp8), `gate` + `router_biases` (load-balance), `NORMALIZED_SIGMOID` renorm, `routed_scale 3.16`, FFN `squared_relu` (tanh clamp 16), `shortcut_moe_pre_norm/reader` (input shortcut), `expert_latent_dim 768` | MoE 512 top-10 NVFP4, shared expert gate/up/down, sigmoid renorm, silu_mul, combine, grouped gate_up/down | **Routing/grouping/gather/combine/rows/prefill kernels high reuse**. New: mxfp4 codec (e2m1 + **ue8m0 block-32 scales**, vs our NVFP4 block-16 e4m3), latent down/norm/up around the expert call (same gemv/gemm kernels), squared_relu elementwise, router bias + scale, shortcut |
| **Quantization**: weights fp8_e4m3 block-32 with **ue8m0** scales (`use_ue8m0_for_qscales`), dynamic fp8 activation (`qdynamic_act`), indexer/projections fp8, routed mxfp4 | dense fp8_e4m3 block scales, q8 int8, hyper hc8, NVFP4 | **Codec layer reused with a scale-format parameter** (f32/f16/fp8/ue8m0; block 16/32); same dot kernels, scale decode differs (ue8m0 = power-of-two → cheap) |
| **MTP**: `mtp_layers.0` (1 layer, depth 3, is_moe, DSA topk 2048), `mtp_norm`, `mtp_norm_e`, `mtp_linear`, `mtp_layers.0.*` | Qwen MTP module (1-2 hybrid layers), `model.layers.N.mtp...` / `mtp.` role | **Host draft/verify machinery reused**; core MTP layer wrapped by the same descriptor |
| **Vision**: `vision_encoder` 30 layers, hidden 2048, inter 6144, 16 heads, patch 14, image 1540, `patch_merger` 2x2, GELU-tanh, `pre_mm_projector_norm`, `vision_language_adapter` | Qwen3-VL 27-block ViT + merger → 2560 (`host/src/vision`, CPU f32, verified 2.16e-5) | Same ViT+merger structure; **parameterise tower.rs** (blocks/dims/patch/activation) as the seam |
| **Tokenizer** `tekken.json` (Mistral n4-v6), chat template | Qwen `tokenizer.json` | **New host tokenizer adapter** (Mistral tekken), small but non-zero |
| Tensor naming: Megatron style (`layers.N.attention.*`, `ffn`, `experts.N.w1.weight{,_scale}`, `tok_embeddings`, `output`, `norm`) | HF Qwen (`model.layers.N.linear_attn.*`, `self_attn.*`, `mlp.*`) | **New manifest/config adapter** (params.json keys, hybrid pattern) — do not hardcode in core classify |

## 3. What to build to make more of it reusable (in order)

These are the P2.3 "model adapter seam" items from `PLAN-cleanup-2026-12-22.md`, now concrete:

1. **Split `exec.zig` / `loaded.zig` along the seam** (already P2.2) — plan / forward stages / draft /
   route / state / checkpoint. Moves ~35k lines into pieces where only the "layer op" slice is
   family-specific.
2. **Structural model descriptor** (`model/descriptor.zig`): a `ModelSpec` = layer list (kind, dims,
   heads, kv heads, head dims, rope params, norm eps, activation), global tensors, stream/connection
   mode, MoE spec (experts, top-k, latent, scale, norm), quant formats per tensor class, MTP spec,
   vision spec. `placement`, `forward_arena`, `state`, and `shard` size themselves from it (today they
   read Qwen's `config.TextConfig` fields directly).
3. **Per-family adapter modules** (compile-time selected: `adapter/qwen_flash_next.zig`,
   `adapter/nemochonk.zig`):
   - config parser (Qwen `config.json` vs NemoChonk `params.json` + `hybrid_layer_pattern`);
   - tensor-name → semantic-slot table + shape validation (replaces `manifest.classify`);
   - per-kind op dispatch table: `gemm/proj`, `recurrence` (GDN | GDP), `sparse_attention`
     (QSA | DSA: projections, indexer, KV format, heads), `stream_update` (hyper | wide_residual),
     `ffn` (moe | dense, activation, shortcut), `head`.
   The generic layer walk in exec calls the table; new family = new adapter file + new kernels only
   for math that differs.
4. **One parameterised quant codec layer**: block length (16/32), code grid (q8 / e4m3 / e2m1),
   scale format (f32 / f16 / e4m3 / ue8m0) chosen per tensor class from the manifest. Today
   `dense_fp8`, `dense_int8`, `expert_int8`, `hyper_hc8`, `pack_nvfp4` each hardcode one tuple.
   NemoChonk needs fp8 e4m3 + ue8m0 block-32 and mxfp4 (e2m1 + ue8m0 block-32); our NVFP4 kernel
   body is reusable with a scale-decode branch.
5. **Keep model-specific fast paths behind the dispatch, not in the walk**: split-K rows attention,
   fold, adaptive A2, fused silu, hyper tiles, and the `*_counted` forms should be selectable per
   kernel kind (so family #2 inherits the infrastructure and re-implements only its math).
6. **Oracle per family**: `ref/<family>/` reference implementations + golden fixtures, driven by the
   same conformance tests (the load/conformance gate pattern from `tools/real_checkpoint_gate.py`
   generalises: a new family registers its checkpoint + conformance tests).
7. **Host seams**: tokenizer interface (Qwen tokenizer.json | Mistral tekken.json), chat template
   registry, `vision/tower.rs` descriptor (blocks/dims/patch/merge/activation), `config.rs`
   FOREIGN_VARIABLES per adapter rather than one global list.
8. **Cheap generality wins while still on Qwen** (avoid baking Qwen assumptions deeper):
   - `n_kv_heads != n_heads` mapping generalisation (QSA has GQA; DSA needs MQA 1 KV head);
   - KV dtype parameter (bf16/f16/fp8) in the KV cache/gather/attention kernels (FP8 KV is also a
     general perf feature);
   - scale-format parameter in the q8/fp8/nvfp4 decode helpers;
   - activation parameter (silu vs squared_relu) in the FFN epilogue;
   - route/renorm parameter (sigmoid vs normalized-sigmoid, bias, scale) in the router;
   - `tokens`/`rows` dispatch table keyed by op kind rather than by `decodeForm` only.

## 4. Suggested sequence

1. **Now**: keep beating basalt on Qwen (single sequence) — the campaign is mid-flight; nothing here
   should slow it.
2. **Then P2 cleanup**: P2.1 oracle extraction → P2.2 split exec/loaded → P2.3 descriptor + adapter
   seam, with Flash-Next as descriptor #1 and bit-identical gates (digest `dc85c99fe0092e4d` ×2,
   64-step ids, tests).
3. **Then NemoChonk bring-up lanes** (each with a conformance gate):
   a. `params.json` + `hybrid_layer_pattern` parser, tensor-name adapter, manifest/plan for 44 layer
      indices / 72 sublayers, 12-shard index reconciliation (~60,861 tensors);
   b. quant codecs: fp8 e4m3 block-32 ue8m0 + mxfp4 block-32 (verify the exact scale format from the
      checkpoint's `qscale_weight`/`weight_scale` tensors — the index shows F32 `qscale_weight`
      `[4096, 96]` etc.);
   c. GDP recurrence kernel family (Mamba2 gate, 3 Householder, qk 128 / v 64, conv1d k=4) + oracle;
   d. DSA: MQA + fp8 KV + fp8 indexer top-k 2048 + `rope_head_dim 0` in indexer + projections;
   e. MoE: latent bottleneck projections + norm, mxfp4 experts, squared_relu clamp 16, router bias +
      normalized-sigmoid + routed_scale, shortcut, shared experts;
   f. wide_residual stream update; g. tekken tokenizer + chat template; h. 30-layer ViT + patch
      merger; i. MTP layer (depth 3, DSA 2048);
   j. quality gates (KLD vs reference) and fixture throughput (add NemoChonk fixtures).
4. **Estimate**: with the seam, ~4-8 weeks of lane work for NemoChonk (near-relative); without it,
   the same work starts by forking 35k lines of `exec.zig`/`loaded.zig` and rewriting `manifest.zig`.
   The ~55-60 % generic core (hw, mem, abi, gemv/gemm/moe-routing, attention machinery, codecs,
   host engine) is reusable regardless.
