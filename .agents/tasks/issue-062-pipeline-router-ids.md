# I-062 — pipeline the router-id download: 220 of 408 ms is 48 host round-trips per token

## The attribution, from direct per-span timers (stage 36 — not extrapolation)
Decode is **408 ms/token**. The MoE lap is 308 ms and 302 of it is attributed:

| span | ms/token | % |
|---|---:|---:|
| **`state.downloadRaw`** — per-layer **blocking router-id D2H + `cuStreamSynchronize`**, 48 per token | **220.3** | **71** |
| `provider.prepare` — host wait on the fetch lanes | 78.0 | 25 |
| every expert product, all 480/token, incl. `slab()` and ~2,400 launches | **3.2** | **1** |
| shared expert / combine / router | 0.6 | 0.2 |

Transport is at 96 % of a pure copy (stage 35), so it is not the link. Compute is 1 %. **The cost is 48 synchronous
round-trips to the host**, each one stalling the stream so the host can read the top-k ids — after which the host decides
what to fetch and the stream resumes.

## Why this is fixable without new hardware
The ids for layer `n` are only *needed* when layer `n`'s MoE begins fetching. They are produced when layer `n`'s router
runs, which is one layer earlier than that point in program order — and there are 48 independent layers to pipeline
against. So:
1. **Async D2H into a ring** (≥2 entries, one stream event each): issue layer `n`'s id copy right after its router, and
   wait for it only at the moment the fetch for layer `n` is queued.
2. **Replace `cuStreamSynchronize` with an event wait** on the copy's completion, so the stream is not drained.
3. Keep the host's fetch decision where it is for now (device-side dispatch is a later, larger change) — this lane only
   removes the *stall*, not the round trip.

## Acceptance
1. **`perfbench` median of ≥6**, fingerprint held: decode ms/token against **408.0**, prefill against **62.6 ms/token**,
   with the same span split reported (`downloadRaw`, `prepare`, expert products, total). The expected shape: the 220 ms
   falls to roughly the exposed part of one copy (~a few ms), leaving fetch-wait + compute.
2. **Ids unchanged**: prompt A `279, 2614, 10895, 11, 321, 3019, 25522, 1518`; `real_pool_split` cold fetches identical
   (3,617 / 1,511); tiny-path 16 exact.
3. A test that a pipelined id wait observes the *right* layer's ids (a stale-ring bug would change routing silently, so
   assert ids per layer, not just the final token).
4. Both gates, foreground.

## Do not
Do not remove the host's fetch decision in this lane (that is the follow-on). Do not widen any tolerance. Do not report a
speedup without the span split — stage 36 exists because an unattributed number survived a review.

## Notes
- `perfbench --vram-cap-gib 15.9`; clocks recorded-not-compared; label cold samples.
- Preserve work to `/tmp/laneU-*.patch` before any risky revert.
