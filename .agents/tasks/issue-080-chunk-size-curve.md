# I-080 — measure the chunk-size curve inside the current ceiling, and price the way to 16,384

## Why (measured, stage 59)
The grouped MMA delivered **9.8× on the expert family** (253.9 → 2,483 GMAC/s, −3.73 s of device time) and **1.6 % on the chunk**, because
**the 3.46 s expert term is a FETCH term, not a compute term**: that chunk pulls **12,756 slabs = 35.3 GB at 6.7 GB/s = 5.2 s of copy span** and the
MoE lap is **7.0 s of an 8.8 s chunk on both sides**. Removing compute removed what the copy hid behind (overlapped 8.8 → 6.8 ms/token, exposed
2.9 → 4.9).

So the lever is **fewer slab bytes per token**, and the competitor runs a **16,384-token chunk** (vs our 448) — 36× fewer fetches per token.

## Part 1 — the curve, with no new code (this lane's deliverable)
The caller may already request a chunk **smaller** than the plan's bound (`prefill_logits_at(chunk_tokens)`), and the ceiling is
`token_bound_max = 1024`. So measure the curve that exists today:

| chunk | wall | per token | fetch span | cold slabs/chunk | bytes/token | J/token |
|---|---|---|---|---|---|---|

at **448, 512, 768, 1024** — two runs each, one id list, same box, fingerprint recorded. Then report:
1. **The curve's shape**, and whether fetch bytes/token falls as `distinct/chunk` predicts (the prediction: at a chunk of `c`, expert bytes/token ≈
   (slabs touched in `c`) × 0.92 MB / c, so it should fall steeply until slabs saturate at 24,576).
2. **Where the wall actually turns**, if at all — and if it does not turn inside the ceiling, say that plainly and say what limits it.
3. If 1024 **does not fit** the VRAM budget, report the exact refusal and how much is short — that number is the price of the next step.

## Part 2 — price the road to 16,384 (analysis, no implementation)
Name the concrete blockers with their byte counts at 16,384, so the next lane starts from numbers:
- `token_bound_max = 1024` (`loaded.zig:134`) is a compiled ceiling;
- the Rust prefill scratch is `vec![0.0f32; chunk * vocab]` → **16.3 GB of host RAM at 16,384** (must sample requested rows instead);
- the combine buffer `[top_k][tokens][hidden]` in f32 = **1.68 GB** at 16,384 (bf16 halves it; or stream it);
- per-forward activations scale with `tokens`;
- `attn_prefill` is 1.129 s at a 448-token chunk and 12 full-attention layers see 36× more keys per token at 16,384 — is it tiled enough to
  survive that, or is it the real wall?
Estimate what a 16,384 chunk needs in **VRAM and host RAM**, and rank the blockers by cost.

## Acceptance
1. The table above, two runs per point, with the fingerprint note.
2. The curve's shape and whether the prediction holds; a plain statement if the wall does not turn.
3. The 16,384 price list with byte counts and a ranking.
4. Both gates if any file is touched; **no default change** — this is measurement plus analysis.
5. If the box has anything else on it, say so per run rather than reporting a number you cannot defend.

## Do not
Do not raise `token_bound_max` in this lane. Do not change the default chunk. Do not touch decode. Do not merge two changes.
