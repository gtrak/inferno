# I-117 — measure prefill at the chunk the arena bought (4,096), and the tier stream with it

## Why — one number is missing and it is the whole rung
Stage 82 wired the forward arena and **the chunk went 448 → 4,096** (the loader printed
`forward arena: 3318521856 B at 4096 tokens (884736 B/token, saturating: 0 B once)`), the binding constraint now being the PLE block's ceiling. **No prefill measurement was taken at
it.** Everything the chunk lever promised is still unmeasured:

- prefill ms/token and tok/s at 4,096, against **17.668 ms/token = 56.6 tok/s at 448**;
- **the tier stream per token** (was **55.4 MB/token** at 448; a 9.1× larger chunk should take it toward ~6);
- whether `assemble_ns/token` actually fell (the projection the rung rested on: assembly is **per slab**, stage 80);
- and **no KL number exists for this change** (`real_quality` named-skipped, never run by hand).

## Scope — measurement only, one lane, ~45 min
1. **Prefill at 4,096** on the same 448-id list extended, `--steps`/samples as the harness needs: ms/token, tok/s, p10/p90, ids exact, **chunk size printed with the number**.
2. **The tier stream per token** and the **exposed/hidden split** at 4,096 — from `INFERNO_FETCH_AUDIT=1` (attribution only, never a wall number).
3. **`assemble_ns` per token** at 4,096 vs 448, to confirm it fell with the chunk (per-slab scaling, measured not inferred).
4. **`real_quality` at 2,048** — the reference is on disk at
   `tools/ref-trace/traces/published/logits/reference/wiki2_r0.f32` (2,088,867,840 B). Report KL and top-1 with the chunk size; if it cannot run, say exactly why.
5. If the chunk is **not** 4,096 in the run, say what it was and why — the printed load line is the evidence, not this issue.

## Acceptance
- The four numbers above, each with its scope, and **a null stated as a null**.
- Ids exact (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`) in every arm.
- No code changes unless a measurement is impossible without one — if so, say what and why, and keep it separate.

## Rules
One lane; runs start under load < 1.5; **two measurement runs maximum** then report; voided runs reported, not quoted. Do not change the chunk logic, the arena, or any kernel.
