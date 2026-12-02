# I-069 — window-scheduled MoE: compute the window, select on the device, delete the readback from the critical path

## Why (stage 50, measured)
The blocking per-layer route readback is the largest term in **both** phases at **every** horizon and independent of residency:
- **46.2 %** of the cold decode token (81.1 of 175.7 ms)
- **47.6 %** of the steady decode token (44.75 of 94.0 ms)
- **40.2 %** of prefill (4.380 s of 10.9 s)

And route locality says the *window* is capacitable while prediction is not:
```
window k      1      2      4      8      16
coverage   44.6%  56.0%  68.9%  80.0%  90.2%
distinct     480    747   1,122  1,510  2,823
```
`lag 1` overlap is only 44.6 % (prediction dropped). But **k=8 covers 80 % and fits the shipped 1,950-slot pool**, and k=16 covers
90.2 % if the pool grows.

## The idea that removes the dependency rather than shortening it
Today the host cannot launch layer `n`'s MoE until it has read `n`'s top-k ids, so it stalls for the GPU it is waiting on. Instead:

1. **Launch the MoE over the whole WINDOW** of experts (the union of the last `k` routes — e.g. 1,510 slabs for k=8) in ONE batched
   pass, using the row-batched/GEMV primitives already in place. This needs **no ids**: the window is known from history before the
   router runs.
2. **Select on the device at combine time** from the true ids, exactly as today: `model_moe_combine` already indexes by expert id, so
   an expert that was computed but not selected is simply never referenced.
3. The ids therefore stop being on the host's critical path for *fetching and launching* — they are needed only by the combine, which
   reads them device-side.

Cost: the window computes `1,510/480 ≈ 3.1×` the expert products. Those products are only **3.2 ms of a 94 ms token**, so the added
compute is ~7 ms against the **44.75 ms** readback it removes. Net expected ≈ **−35 to −40 ms/token decode (94 → ~55-60 ms)** and a
similar proportional cut in prefill, whose readback is 40 %.

## Acceptance
1. **The readback leaves the critical path**: `route_ns` per token must collapse, and the GPU must stay busy (nvidia-smi 250 ms windows)
   while the host stops stalling. Report both.
2. **Ids exact** with `INFERNO_SHARD_LOAD=1`: prompt A `279, 2614, 10895, 11, 321, 3019, 25522, 1518`, prefill cold 3,617, decode cold
   ~1,516, tiny 16 exact, `real_decode` RMS inside 0.25. **The combine must still run in slot order on the true ids** — computing extra
   experts is allowed; using a wrong one is not.
3. Steady-state decode measured at horizon **16 and 32** (the campaign's own lesson: 175 ms was cold start; steady is 94.0 ms), plus
   prefill (baseline 10,881.9 / 10,891.1 ms), both with `J/token` and `bytes/token` from the harness.
4. **A bit-identity test** between window-scheduled and route-scheduled MoE on a real layer: same products for the selected experts at
   the same combine rows, in the same order.
5. Both gates, foreground.

## Do not
Do not trade an id assertion for speed. Do not silently change `k` — it is a tunable with a measured coverage/bytes curve, so report the
`k` used with every number. Do not merge with another change.

## Result (lane AJ, measured): STOP — the window costs 7.3 ms/token and the readback it removes is not idle

**Not implemented.** The stop condition above fired on measurement before any forward code was written: the window compute is larger
than everything the readback can be costing, and coverage is below 100 % at every `k`, so the readback is not removed at all.

Baseline at main `9917a0d`, `perfbench`, median of 6 samples, `--vram-cap-gib 16` (the plan's 15.38 GiB does not fit the harness's
15.5 GiB default cap), logs `/tmp/laneAJ-baseline-{decode16,decode32,prefill448}.log`:

| run | median | per token | GPU busy (SM util × time) | idle/token | route wait/token | bytes/token | J/token |
|---|---:|---:|---:|---:|---:|---:|---:|
| decode `--steps 16` | 1,899.8 ms | 118.7 ms | 95.2 % | 5.75 ms | 52.1 ms | 549.0 MB | 6.825 |
| decode `--steps 32` | 3,001.0 ms | 93.8 ms | 94.4 % | 5.25 ms | 46.4 ms | 362.3 MB | 5.899 |
| prefill, 448 tokens | 10,880.8 ms | **24.29 ms** | **100.0 %** | 0 | 4.38 s/forward | 57.7 MB | 2.355 |

The prefill row reproduces the recorded baseline (10,881.9 / 10,891.1 ms); decode reproduces stage 50 (120.0 / 94.0 ms).

**1. The readback is not idle, so it cannot be removed.** The timer is host time parked in `cuStreamSynchronize` while the GPU executes
the work queued ahead of the copy — the copy itself is 0.007–0.013 ms (stage 36). At 94.4 % busy, **at most 5.25 ms** of the 93.8 ms
decode token is idle, and the readback is 46.4 ms of it: if the GPU were idle during the readback, busy could not exceed 50.5 %.
Prefill is **100.0 %** busy, so its 4.38 s of readback has **zero** reclaimable wall time. This is I-064 (stage 38) again: removing 48
per-layer readbacks per token moved 55 ms into the MoE lap and left decode unchanged, because "the removed round trips were sampling
completion the GPU owed anyway".

**2. The window costs more than that ceiling.** One slab is 2,768,384 B and the roofline is 427 GB/s. At `k=8` (measured union
1,510 slabs/step over 48 layers) plus the 20 % of the 480-slab route the window misses, the pass computes 1,606 slabs — **1,126 more
than today = 3.117 GB/token = 7.30 ms**. `k=16` = 15.5 ms. The route's own 480 slabs are 1.329 GB = 3.11 ms, which is the 3.2 ms the
issue quotes, so this model is calibrated. `k=4` (5.13 ms) is under the idle ceiling and still useless — see 3.

**3. Coverage is below 100 % at every `k` (90.2 % at `k=16`), so the readback stays anyway.** The misses' ids are only known from the
readback; exactness (acceptance 2) forbids dropping them. The window therefore cannot even collect the idle ceiling it already exceeds.

Best case — a perfect superset and the whole 5.25 ms idle reclaimed — decode would be 88.5 + 7.3 = **95.8 ms/token, +2.0 ms worse than
93.8**. The real case is the full +7.3 ms because (3) leaves the readback in place.

**Recommendation:** take the fallback named above — the 7-point window-residency policy gap at fixed capacity (72.7 % measured hit rate
against 80 % coverage for a `k=8` window cache), which adds no products. Arithmetic, not measurement: a window cache makes the route
~96 cold slabs/token instead of 131, i.e. 266 vs 362 MB/token, and its wall-time win is bounded by the same 5.25 ms idle — but at no
added compute.
