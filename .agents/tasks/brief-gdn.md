# BRIEF—GDN: 169 µs/token at 0.93 TF of 24

Step 4 of `NIGHT-PLAN.md`. The gated-delta-net (linear-attention) recurrence is **169 µs/token = 17 %
of the token budget at 0.93 TF against a ~24 TF peak** — the largest *relative* gap on the box, and the
one term where the fix may be an algorithm rather than a kernel.

## The decisive experiment, first, before any code

A linear-attention recurrence has a sequential dependency along the token axis. A chunked formulation
removes it. **Which one we have is decided by one measurement: time per token as a function of chunk
length.**

| observation | conclusion | action |
|---|---|---|
| per-token cost **flat** in chunk length | the kernel is already parallel; the bound is arithmetic/occupancy | treat as a kernel problem (same method as the expert tile) |
| per-token cost **linear** in chunk length | the recurrence is still being walked serially, one token at a time | implement the chunked formulation: the 4× is in the algorithm, not the kernel |

Run it at 1,024 / 4,096 / 8,192 / 16,384 with everything else fixed, quote µs/token at each, and state
the slope. **This single table decides the next four hours of work** and costs minutes — do it before
reading further into the kernel.

## If parallel (flat slope)

The 0.93 of 24 TF is then the same story as the expert tile's 16.05 of 32.9: find the bound with
counters, then fix it — occupancy from shared memory or registers, the delta-rule update's dependency
chain and whether it is software-pipelined, the `(k−β)·S` state traffic between phases, and whether the
gate/β vectors are being recomputed rather than reused across the sequence. Decompose by term in µs,
rank, fix the top one, hold output byte-identical.

## If serial (linear slope)

Then the chunked formulation is the deliverable, and the standard decomposition is exact, not an
approximation:
- **Intra-chunk** the recurrence is not associative in general, so the accepted form is the 2-term
  split: an in-chunk pass that computes each token's local update against the chunk-entry state `S₀`
  (fully parallel across the chunk), plus a chunk-level correction that folds the chunk's aggregate
  transition into the state before the next chunk. Every token's output must match the sequential
  recurrence **bit-for-bit or to a tolerance the KLD arm supports** — the campaign's rule is that
  quality is a gate, so the chunked form must be validated as an *identity*, not an improvement.
- Chunk length interacts with the micro-batch walk (16 k ÷ m). Report the per-token cost curve after
  the change so the split can choose its chunking.

## Gates

- Structural/parallel change: output **byte-identical** (`host/tests/real_determinism.rs`), `tools/lane-gate.sh`
  per step, `tools/gate.sh` → `tier FULL` on the final commit.
- Any change to the recurrence's arithmetic (including the chunked split, if it reassociates floats):
  a **100-chunk KLD at `--kld-t 512`** (810 s, effective bar **0.05546**) — this is not optional, because
  reassociation is exactly the change that walks a 0.0005 margin to nothing.
- Iterate on `tools/dev-wall.sh <name> CHUNK=…` (UNQUOTABLE); quote only `/tmp/wallrun.sh` numbers with
  `buff/cache`.

## Why it is on the critical path

At 0.93 TF the ceiling is enormous: reaching 8 TF on this term alone is **~150 µs/token**, which is
654 → ~900 t/s on one card, and it compounds across the layer-split because every rank runs the same
recurrence. And unlike the hyper kernel — where the brief's first job is to check whether the arithmetic
is 2× what it looks like — this term has no such excuse to hide behind. Either the algorithm is serial
(and can be made chunked) or the kernel is at 4 % of peak for an ordinary reason. Both endings are wins.
