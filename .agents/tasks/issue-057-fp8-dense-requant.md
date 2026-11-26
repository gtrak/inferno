# I-057 — FP8 dense weights: a re-quantisation WE perform, not a checkpoint property

## The question this answers
"Isn't FP8 dense determined by our checkpoint?" **No.** What the checkpoint gives us, and what we must create:

| weights | shipped dtype | FP8 work needed |
|---|---|---|
| routed experts | **NVFP4** (4 b/param + E4M3 per-16) | **none** — used natively (`OMMA.SF`), which is the 4× storage edge over any engine that dequantises |
| PLE n-gram table (47.7 GiB) | **FP8 E4M3**, per-tensor | **none** — already FP8 |
| dense value path (linear_attn, self_attn+indexer, hyper, shared) | **BF16**, 7.15 GB | **all of it** — offline quantisation + new kernels |
| `lm_head` | **BF16**, 1.271 GB | same |
| router `mlp.gate`, indexer projections, `A_log`, `dt_bias`, all norms, `conv1d`, PLE projections | BF16 | **must stay exact — do not touch** (`.agents/design/requant.md` §1: discrete decisions and compounding gates) |

So FP8 dense is a **precision reduction we introduce**, and therefore a labelled quality trade — the mild sibling of
the rejected 4-bit dense (M3). The ceiling that made it attractive is a *decode* argument (see §"when it pays").

## The work, in order
1. **An offline quantiser with provenance.** E4M3, one f32 scale per output row (`.agents/design/requant.md` §2),
   quantised **from the checkpoint's own values** and pinned by revision — the same discipline as the 78.82 GiB
   reference. Per-output-row scaling is free: the scale folds into the epilogue, nothing inside the k-loop.
   Ship the reconstructed max/RMS error per tensor so a wrong scale is visible before any model runs.
2. **Kernel work — this does not exist yet.** `kernels/gemv.zig` has only `fp8Bytes(shape)`, a sizing helper; there is
   **no fp8 dense entry point**. Need W8A16 GEMV for decode (E4M3→BF16 dequant in registers, a shift not a multiply)
   and W8A8 GEMM for prefill (`mma.sync.m16n8k32.e4m3.e4m3`, 2× bf16 rate). Keep W8A16 as the numerical reference and
   gate W8A8 against it.
3. **Plan/walk selection.** The plan already has the terms (`dense_value_path_fp8` 2.96 GB, `lm_head_fp8` 640 MB,
   `placement.zig:237/260`); the walk must *select* fp8 tensors and the halved fixed-bytes must propagate into
   `hot_slab_count`. A plan that sizes fp8 and walks bf16 (or vice versa) is this repo's bug class #1.
4. **Quality validation**: the published-reference rows re-measured with the chunk size stated (stage 24's rule), plus
   W8A8-vs-W8A16 agreement. The gate thresholds are not to be widened.

## When it pays — and when it does not
Measured attribution, 66-token **prefill**: attention + PLE + head + gather + checks = **388 ms of 18,501 = 2.1 %**.
Dense weights are read **once per forward** and amortised over 66 tokens, so FP8 dense buys almost nothing here.

Decode is the opposite, because weights are read per token:
| config at M=1 | dense read | at 427 GB/s |
|---|---:|---:|
| replica bf16 (today) | 8.62 GB | **20.2 ms/token** |
| TP4 bf16 | 6.82 GB | **16.0 ms/token** |
| TP4 **fp8** | 3.41 GB | **8.0 ms/token** |

Against the expert term's 3.1 ms floor, dense is 5× bigger — so **FP8 dense is the dominant decode lever after the
tier is fixed**, and irrelevant to prefill. This is the number the 150 tok/s target needs (THEORY.md: indexer at bound
+ FP8 dense → 101–168 practical).

## Sequencing (do not run this before the others)
1. **I-051** — right-size oracle-shaped scratch: frees VRAM with **no quality trade at all**.
2. **I-049** — spend it on the fetch pool: cold fetch is **84.8 %** of the forward.
3. **Measure a real decode step at M=1** — we have **no post-stage-30 number for it** (280 ms/token is a 66-token
   prefill). This measurement decides whether FP8 dense is worth a quality trade on this box.
4. Launch batching (expert products are 12× their 3.1 ms floor).
5. **Then** this issue.

## Acceptance
- Reconstruction error per tensor measured and reported before any model run.
- W8A8 agrees with W8A16 inside a stated, dtype-derived band; published-reference rows re-measured with their chunk.
- Fixed-bytes halves in the plan report and `hot_slab_count` rises accordingly, proven by the plan's own numbers.
- The exact-decision list above is provably untouched (a diff of the selected tensor set).
