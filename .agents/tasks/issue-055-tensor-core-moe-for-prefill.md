# I-055 — tensor-core MoE for PREFILL: repack once per (layer, expert), amortised over a chunk

## Why this exists (and why it is not what I-054 does)
I-054 takes the **decode** shape: M=1 per expert, so `gemv_nvfp4_*` consumes the checkpoint's row-major slab
**in place** (`w_row = w_packed + row*(k/2)`, `s_row = w_scales + row*(k/16)` — verified at `gemv.cu:187`). No repack,
no activation quantisation, ~3.1 ms/token of expert traffic at the measured 383.4 GB/s.

`moe_grouped_gemm` (OMMA.SF m16n8k64, **192.5 TFLOPS** measured) needs **fragment order** instead: `moe.cu:680` uses
`scale_base = (m_tile*k_tiles + k_tile)*warp_size`, `frag_base = scale_base*omma_a_words`, which is exactly what
`weights/pack_nvfp4.zig`'s `packWeights` produces ("Repacks row-major NVFP4 weights into fragment order", used at
`kernels/gemm.zig:608`). So the tensor-core path is **not** wireable to a raw slab — that was I-054's brief error,
found and refuted by the lane.

For decode that does not matter: at M=1 the tensor cores are idle anyway. For **prefill** it is the whole game, and
the arithmetic flips in favour of paying the repack:

| | decode (M=1) | prefill (M = 66…630 per chunk) |
|---|---|---|
| per expert contraction | GEMV, bandwidth-bound | grouped GEMM, compute-bound |
| repack cost | 2.46 MB read + 2.46 MB write **per (token, expert) pair** = 156 GB per 66-token forward | once per (layer, expert) **per chunk**, amortised over M tokens |
| tensor cores | idle | 192.5 TFLOPS, 92.8 % GEMM efficiency measured |
| verdict | I-054's GEMV path | this issue |

## Scope
1. **A repack kernel** (device→device) that turns a checkpoint-layout slab into the fragment buffers
   `weightFragmentWords` / `weightScaleWords` expect — once per (layer, expert), cached in the tier alongside the slab.
2. **An activation quantiser for A** (`moe_quantize_gathered` exists but takes bf16; the stream is f32, so either a
   convert or a variant — do not write a second contraction, reuse).
3. **Grouped GEMM over the routed set** with the existing `launchGroupedGemm`, then the existing combine.
4. Both shapes must coexist: decode uses I-054's in-place GEMV, prefill uses this. A caller asks for a shape; the
   wrong shape on the wrong phase is a refusal, not a silent fallback.

## Acceptance
1. **Numerics**: the 16 exact ids on the tiny path, the quality gate unchanged, prompt A/B top-1 279/660 — or a
   dtype-derived band stated with its reason (A is quantised to FP4 here, so this path legitimately differs from the
   GEMV path; that difference is expected and must be *quantified*, not assumed).
2. **Prefill throughput at the new chunk size**, against the 5,000 tok/s bar, with the chunk size stated (stage 24's
   rule: every quality number carries its chunk size).
3. The repack is cached: a second chunk over the same experts must **not** repack them again, proven by a counter.
4. Gates green; the reference/oracle paths still run the host dequant when asked.

## Do not
Do not replace I-054's decode path. Do not delete the host-dequant reference. Do not let a shape choice be implicit.
