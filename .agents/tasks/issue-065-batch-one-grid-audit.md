# I-065 — audit every kernel's grid against the ONE-TOKEN shape (`blockIdx.x = token` is a decode trap)

## Why — a 53.9 % decode win came from one such kernel
`ew_hyper_mix_bf16` launches with `blockIdx.x = token`. At prefill that is a perfectly good grid; at decode `tokens == 1`
it runs **one block on one SM** and streams **13 MB** of mix weights at **5.6 GB/s** instead of the **427 GB/s** the card can
do. Splitting it by phase (stage 39) cut decode **405.2 → 186.7 ms/token**, bit-identically.

Two `ew_hyper_mix` launches per layer were **4.67 ms of a 5.29 ms lap** — 88 %. That is what one-block-at-batch-one looks
like, and it hid behind a prefill-shaped test suite for the whole campaign.

## Scope
1. **Enumerate every kernel launch whose grid is derived from the token count** — elementwise, norms, hyper mixes,
   combines, casts, the PLE block, indexer prep, GDN prep/decay. For each, compute the decode shape (one token) and ask:
   how many blocks, how many bytes streamed per block, and is that within an order of magnitude of the roofline?
2. **Rank by measured cost** (device events on one decode step, per kernel), not by suspicion.
3. **Fix the worst offenders only** — the pattern that worked is the same: a phase/row split so the stream spreads across
   blocks, gated on `tokens == 1`, keeping the prefill path untouched, with a **bit-identity test** between the fused and
   split paths (stage 39's shape).
4. Any kernel that cannot be split must say why in a comment, so the next reader does not re-audit it.

## Acceptance
1. The audit table: kernel, grid at one token, blocks, bytes/block, measured ms, and a verdict (fine / split / needs redesign).
2. For each fix: `perfbench` median of ≥6 with the span split, bit-identity between paths, and prefill **unchanged by
   construction** (state the gate).
3. Ids unchanged: prompt A `279, 2614, 10895, 11, 321, 3019, 25522, 1518`; cold fetches 3,617 / 1,511; tiny 16 exact; GDN
   block 4.127e-3.
4. Both gates, foreground.

## Out of scope
The GDN block proper (measured at the roofline, 0.330 ms), the fetch pipeline (at 96 % of a pure copy), and the host spans
(two lanes proved they only move waiting around).
