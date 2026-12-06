# The quality bar is basalt's pack, measured in basalt's units

## Policy (user, 2026-12-05)
> "I'm pretty happy with basalt quality, so if we meet it we're doing well. I wouldn't want to quantize further than basalt without a coherent case for it."

So quality stops being an abstract tolerance and becomes **a competitor-comparable number**:

| quantity | basalt's served pack (measured on this box) |
|---|---|
| **KLD mean** vs a published BF16 base | **0.05568** |
| same top-1 | **92.26 %** |
| PPL | 3.2894 (BF16 base 3.2733) |
| gate | 100 chunks of wikitext-2, T 3, against `flashnext-bf16-base.kld` |

And their placement of the quantisation, which is now **permitted for us** because it is what meets that bar:
- experts **NVFP4 with UE4M3 scales**, unchanged
- **dense Q8_0**, PLE table **Q8_0**
- **expert activations quantised to int8** per 32-block (`q8_1_store`), integer dot products at M=1

## What this changes in our tree
1. **`W8A8` / int8-activation is no longer refused by policy.** It is refused *unless* a coherent case exists, and the coherent case is precisely: **match basalt's KLD at basalt's placement.** If our engine meets 0.05568 with int8 expert activations, we are at the bar and may use them. If it does not, we may not — and "no" is then an answer we can defend with their own metric.
2. **The old refusals keep the status they earned.** W4A4 (activation *and* weight to FP4) is **further than basalt** (they keep weights FP4 but activations int8, and they keep dense at Q8 rather than FP4), and our own measurement had it at 9.8× worse KL. It stays refused, and now with a second reason: it is past the bar, not at it.
3. **We need their measurement.** `tools/ppl_gate.py` in their tree defines it exactly: base file header `_logits_`, `(n_ctx, n_vocab, n_chunk)`, wikitext-2 512-token chunks with the second half scored, `KLD mean / median / p99 / max`, same top-1, and delta-PPL. **The base is on this box**: `/home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld` (12.6 GB, `_logits_` header, and readable — the first chunk's token ids are ahead of the logits).

## The immediate consequence
**We cannot currently answer "are we at the bar?"** Our `real_quality` reports a natural-text mean KL on a 66-id arm and a 2,103-id arm; basalt reports KLD over 100 wikitext-2 chunks against a BF16 base. **One arm of ours must be measured in their units** before any quantisation decision is argued — including the int8-activation option now on the table for the expert family (63.2 % of the wall).

**Until that number exists, every quality argument in this project is unfalsifiable**, including mine.
