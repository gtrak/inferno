# I-051 — right-size the forward scratch: the chunk bound is holding prefill at ~1/6 of the bar

## Why — the user's clarification turned prefill from "15 % short" into a structural problem
The bar is ~5,000 tok/s prefill, reached by the competitor at the **tail end of a large prefill with a warm expert
cache**. That is a large-M grouped-MoE number. We cannot produce it: our prefill chunk is **66 tokens**, because
`forward_buffer_bytes = 488,628,224` at **7.06 MiB/token**, and at 66 tokens the MoE is a grouped GEMM with
**~1.9 tokens per expert** (66 × 10 picks over ~350 distinct experts per layer) — far below the 8–16 the tensor-core
tiles want, so most of the work is padding.

## Where the 7.06 MiB/token actually goes (from the plan's own docstring and the constraint at `loaded.zig:5262`)
| term | MiB/token | production actually needs |
|---|---:|---|
| `[512 experts][token][hidden]` combine (oracle slot-order sum) | **5.00** | `[top-10]` = **0.10** |
| full-vocab f32 logits row | **0.95** | only the sampled/requested rows |
| full-vocab bf16 head row | **0.47** | only the sampled/requested rows |
| everything else | 0.64 | 0.64 |
| **total** | **7.06** | **~0.74** |

Right-sizing the three oracle-shaped terms (keeping the dense 512-wide combine for the *reference* path, which needs
slot-order summation) gives **~0.74 MiB/token**, so the same 488 MB budget fits **~630 tokens instead of 66** and the
grouped GEMM sees **~12 tokens per expert instead of 1.9** — inside the efficient band, without touching a kernel or
a weight.

## Scope
1. **Two combine shapes, chosen by mode**: the oracle/reference path keeps `[num_experts][token][hidden]`; the
   production path allocates `[top_k][token][hidden]` and combines only the selected slots. The current assert must
   become a check against *the mode's* shape, not the oracle's.
2. **Logits/head buffers sized to what is asked for**: `prefill_logits_at` already takes a `positions` list; the
   buffers should hold those rows, not every token's full-vocabulary row.
3. **Report the new chunk bound from the plan**, not a literal: `tokens_max` must be derived from the per-token term
   and the byte budget, and the derivation printed once.

## Acceptance
1. **The chunk bound moves and the plan says why**: `PrefillLimits.chunk_tokens` ≥ **512** at context 4,096, with the
   per-token term and the budget it divides printed.
2. **The model is unchanged**: the 16 exact greedy ids, `ulp_error ≤ 16`, and the existing quality gate (top-1 5/5,
   scale, KL) hold. Chunk-dependent quality is *recorded* per stage 24's rule (every number carries its chunk size) —
   a change here moves the chunk, so re-state the numbers with the new chunk rather than comparing across them.
3. **Prefill throughput measured at the new chunk**: tokens/s at a large prefill vs the 66-token case. Single run
   unless the I-047 harness exists — say which, and do not call it a speedup without a control.
4. The oracle path's slot-order summation still passes its existing oracle tests (it must not silently become top-k).

## Out of scope
Kernels, weights, the tier. This is an allocation and mode-plumbing change; if a number moves it is a *chunk-size*
effect and must be reported as such.
