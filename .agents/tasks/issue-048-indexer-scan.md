# I-048 — the indexer scan at 262k: profile first, then close the 11× gap

## Why
Recomputing the 262k decode budget from the design's own measured terms made this the **largest single term
and the critical path to the 150 tok/s target**:

| term | ms/token |
|---|---:|
| weight read (rung-2 requantised) | 2.79 |
| GDN state, per rank | 0.20 |
| KV working-set read (bf16, 48 MiB) | 0.118 |
| 4-GPU comms | ~1.0 |
| **indexer scan (I-026, measured)** | **2.619** |
| total | **6.73 → ~149 tok/s** |

So the target sits **exactly on the ceiling with no margin**: at the indexer's memory bound (96 MiB/token =
0.24 ms) the total is ~4.3 ms = 232 tok/s; sharded 4× → 210. That is why this is worth a lane.

## Measured starting point (say early if wrong)
- `indexer_block_scores` 93.4 µs — 65,536 CTAs of near-zero work, **717 GB/s = 40 % of peak: CTA
  scheduling, not bandwidth** (full-context-single-stream.md).
- `indexer_select` 103.1 µs — **a single CTA** doing 8 radix passes over 65,536 scores, ~20 GB/s.
- Those two sum to ~196 µs, but the measured 262k path is **2.619 ms**. **7 % of it is accounted for.**
  Finding where the other 2.4 ms goes is the first deliverable, and it is worth more than any optimisation.

## Scope — two stages, stage 1 is the whole lane if needed
**Stage 1 (profile only, 30 min).** Time-slice the 262k indexer path into: index-key *acquisition* (are the
keys HBM-resident, or gathered from the tier?), scoring, selection, and the top-k merge. Report a table of
µs per slice summing to ~2,619 µs, with the method. If the keys are being gathered from the tier, **that is
the answer** and stage 2 changes completely.
**Stage 2 (only if stage 1 is clean and time remains).** Attack the largest slice: shard per-block scoring
across ranks with a per-rank top-k and a merge (the named shape), or fix the CTA scheduling of
`indexer_block_scores` (near-zero work per CTA is a grid-shape bug, not a memory bug).

## Acceptance
- Stage 1: the slice table sums to the measured total within 10 %, method stated, and a one-line verdict on
  which slice is addressable. **A profile is a valid deliverable**; do not invent an optimisation to fill
  the window.
- Stage 2 (if reached): indexer selection **5/5 exact** against the existing oracle (the invariant that
  already exists), the 16 exact greedy ids unchanged, and the same 262k timing **median of 6** via I-047's
  harness if it has landed (otherwise say the number is a single run).

## Out of scope
Quality work, KV dtype, quantisation. Never trade selection exactness for speed — a wrong top-k is
silently wrong output, not a slower one.
