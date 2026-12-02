# I-068 — break the per-layer lockstep: prefetch by route prediction

## Why this is now the single largest term in BOTH phases (measured)
| | prefill (448-chunk) | decode (per token) |
|---|---:|---:|
| **per-layer route readback** (blocking D2H of the top-k ids) | **4.5 s of 10.9 s (41 %)** | **71.6 ms of 175 ms (41 %)** |
| everything else | MoE lap rest 2.9 s, assembly 1.5 s, tail 1.2 s | assembly 46.5, exposed fetch 51.5 |

The dependency chain per layer is `dense(n) → router(n) → ids(n) → fetch(n) → MoE(n) → dense(n+1)`. The host must intervene between
the router and the MoE, and that intervention (readback + assembly + fetch issue, ~2.5 ms) is longer than the GPU's own dense work
per layer (~1.4 ms), so the GPU idles waiting for the host. **No amount of kernel or launch work removes this**, because the chain
itself is the constraint.

## The move: predict, prefetch, correct
1. **Predict layer `n`'s route** from the previous token's (or previous layer's) route — the router is sticky, which is exactly why a
   ~90 % expert hit rate is achievable by a well-built engine while we sit at ~30 %.
2. **Prefetch the predicted experts** during the GPU's dense phase for layer `n`, so the fetch happens where there is slack instead
   of after the readback.
3. **Correct on the true ids** when they land: a predicted-but-wrong slab costs bandwidth, never correctness. The MoE still consumes
   the *actual* ids, and the combine still runs in slot order.

## Why this is safe to try, and cheap
- **Prefetching cannot change an answer.** The failure mode is wasted bandwidth (measurable: `cold_fetches` and bytes/token), not a
  wrong result. Every id assertion must stay exact.
- It is the same discipline as the I-044/tier work: the *tier* decides what is resident; the *forward* decides what it reads.

## Acceptance
1. **Hit rate and stall time as numbers**: predicted-vs-actual route overlap per layer, `cold_fetches` per token before/after,
   `route_ns` before/after (it should fall only if the prefetch lets the ids land earlier — measure, do not assume).
2. Prefill both ways (two runs per side, baseline **10,894.8 / 10,910.6 ms = 24.33 ms/token**) and decode (**175 ms**), with the
   span split.
3. **Ids exact** with `INFERNO_SHARD_LOAD=1`: prompt A `279, 2614, 10895, 11, 321, 3019, 25522, 1518`, prefill cold 3,617,
   decode cold ~1,516, tiny 16 exact, `real_decode` RMS inside 0.25.
4. If prediction is useless (routes are not sticky on this text), report the overlap percentage and **stop** — that is a result and it
   redirects the effort to the assembly/readback cost instead.
5. Both gates, foreground.

## Do not
Do not change what the MoE consumes — prediction may only affect *prefetching*. Do not weaken an id assertion. Do not merge this with
another change.
