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
