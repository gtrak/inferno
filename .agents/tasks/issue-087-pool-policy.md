# I-087 — the pool is at 73 % measured against 80 % reachable at the same capacity

## The measured gap (stage 50, never acted on)
Route locality on real text, per layer: **lag-1 overlap 44.6 %** (prediction is dead), but **window coverage 80.0 % at k=8** needing **1,510 distinct
slabs**, which **fits the shipped 1,950-slot pool**. Yet the engine achieves **72.7 % steady-state hit** (131 cold slabs/token) with
**free_swap_pick_index**-style eviction. So **~7 points of hit rate are available with no VRAM at all**, and the pool is the binding constraint on
decode because the PCIe link is saturated:

| | steady decode (prompt A, horizon 32) | long context (past 4,000) |
|---|---:|---:|
| cold slabs/token | **131** | **770** |
| bytes/token | **362 MB** | **1,065 MB** |
| fetch span | 45.1 ms (8.02 GB/s, 101 % of link) | 134.9 ms (7.89 GB/s, 82.5 ms exposed) |

## Scope
1. **Implement a window-aware replacement policy at fixed capacity**: when a slot must be evicted, prefer a slab that no recent route (the last *k*
   routes, k = 8) references, over pure recency/frequency. Keep the hot/cold split (`hot_slab_preferred = num_experts_per_tok × layer_count`)
   and the ownership table's invariants (stage 45: a refill waits its victim slot's own read event, not a global fence) untouched in spirit.
2. **No VRAM change and no new buffer**: this must fit inside the existing 1,950-slot pool. If it cannot, stop and say what it would need.
3. **A counter that proves the policy is doing what it claims**: evictions that landed on a slab referenced by the current window, and evictions that
   did not — plus hits before/after.

## Acceptance
1. **Cold slabs/token and bytes/token at steady state** (prompt A, horizon 32) and at **past 4,000**: baseline **131 / 362 MB** and **770 / 1,065 MB**.
   Two runs per side, quiet box, **id list + FNV hash** beside every wall number.
2. **Decode wall**: baseline **93.8 ms/token** steady (prompt A) and **216.31 ms/token** at past 4,000.
3. **Ids exact** (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`), prefill cold **3,617**, and `real_quality` unchanged (top-1 5/5, KL ≤ 1.0,
   natural 8/10) — a cache change must not move an answer.
4. If the 7 points do not materialise, **report the measured hit rate and stop** — that re-ranks the pool work and is a real result.
5. Both gates, foreground, quiet box.

## Do not
Do not grow the pool (that is FP8 dense's job, a separate lane). Do not change the hot/cold split without measuring it. Do not touch prefill numerics.
Do not weaken the ownership/refill invariants from stage 45 — the `slot_read`/`compute_fence` ordering is load-bearing.
