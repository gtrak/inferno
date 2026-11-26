# I-050 — wire the sampler into decode, and make a sampled row cheap

## Why — the sampler exists but nothing calls it, and calling it naively is too slow
I-046 landed a seeded sampler (`host/src/sampling.rs`, 8 tests) and measured the cost of using it at full width:

| operation, 248,320 rows | cost |
|---|---:|
| readback (496,640 B/token) | 74 MB/s at a 6.7 ms budget — 1.0 % of PCIe |
| greedy (argmax, raw comparison) | **0.15 ms** |
| sampled (rank the whole row) | **18 ms = 2.7× the token budget**, nearly all of it the sort |

So the readback is free and the **sort is not**. A sampled decode step must not rank 248,320 values on the host.

## Scope
1. **Device-side top-k pre-truncation**: one kernel that returns the `k` highest logits with their token ids
   (`k` ≈ 64–256), so the host ranks `k` values instead of the vocabulary. Keep greedy on the raw full-width
   comparison — it is already the fastest path (0.15 ms) and it is what the quality gate uses.
2. **Wire it into the loaded decode loop**: `Sequence::step` returns logits; the loop takes a `&mut Sampler` and
   emits the token. The sampler must be per-request state, not per-model.
3. `k` is a request parameter with a stated default and a named refusal when `k` < the number of tokens the mode
   could keep (`top_k` larger than `k`, or a `top_p` whose nucleus exceeds `k` rows).

## Acceptance
1. **Sampled decode is replayable end to end**: same prompt + same seed ⇒ the same token sequence, twice, on the
   real checkpoint; a different seed differs at some position.
2. **Truncation is not a quality change**: `top_k = k` sampled distribution over 10,000 synthetic draws matches
   the untruncated sampler's within a stated band (the two are the same distribution, so this is testable without
   the checkpoint), and greedy output is unchanged (ids and logits identical).
3. **Cost**: the host rank of a truncated row is measured and reported, not assumed; state it against the 18 ms
   full-width figure and the token budget. Single run unless I-047's harness exists — say which.
4. Gates green; no existing test or threshold weakened; the quality gate's greedy path untouched.

## Out of scope
Grammar, repetition penalties, batching, GPU sampling of the draw itself (host-side drawing is free once the row
is short).
