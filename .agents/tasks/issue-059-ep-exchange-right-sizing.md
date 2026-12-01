# I-059 — right-size the 4-rank expert exchange (the variable-extent all-to-all)

## Why
I-051's premise, corrected by the lane: the `[num_experts][tokens][hidden]` buffer (**5.00 MiB/token**) is not the
reference's convenience buffer — it is the **EP=4 exchange**. Each rank computes only its own 128 experts' selected
products, then `Cluster.gather_experts` (declared `exec.zig:901`, called `:3631`) copies *every rank's expert range* in,
and `model_moe_combine` (`glue.cu:275`) reads it **by expert id**. The CPU oracle in `ref/moe.zig` never touches it.

So on the single-rank path that buffer only ever holds the 10 selected experts (I-051 right-sizes it there, safely), but
on the **4-rank deployment — which is the target** — it stays 5.00 MiB/token, and the reservation must remain large
enough for it. The scratch win would be lost exactly when we ship.

## Scope
A variable-extent all-to-all addressed by **(token, slot)** instead of by expert id: each rank sends the products it
computed for the routes it owns, and each rank receives only the routes it needs to combine. The combine kernel already
takes an index array (I-051 introduces the constant top-k index for the single-rank path); this generalises it to a
per-rank extent.

Constraints:
- the combine must stay **exactly** the same sum, in the same slot order, or the tiny-path 16 exact ids and the
  published-reference rows move for no dynamical reason;
- a rank that sends a short extent must not be able to silently truncate another rank's accumulation — that is a
  refusal, not a shorter sum;
- the reference/`.staged` path keeps the dense buffer.

## Acceptance
1. 16 exact ids (tiny path) and prompt A/B 279/660 unchanged; the published-reference rows re-measured with the chunk
   stated.
2. The plan reports the right-sized reservation for the 4-rank deployment, with the per-token term printed.
3. A mismatch in extents is a named refusal, with a test that provokes it.
4. Gates green; the single-rank right-sizing from I-051 still holds.

## Sequencing
After **I-049's hot/pool rebalance**, because that costs no VRAM and this one costs implementation risk. File it before
anyone claims the 4-rank scratch is small.
