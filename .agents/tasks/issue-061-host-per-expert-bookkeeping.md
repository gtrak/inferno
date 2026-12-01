# I-061 — delete the per-expert host bookkeeping (0.67 ms × 336 experts/token ≈ 225 ms/token)

## Why, from stage 35's attribution
Decode is **408 ms/token** and the fetch transport is now at **96 % of a pure copy / 90 % of the link** — there is nothing
left in the transfer. But: 374 of the 408 ms is **host/compute**, `prepare_ns` is 83.5 ms of the 307.6 ms MoE lap, and the
remainder is **~0.67 ms of host time per routed expert**, 336 experts per token, inside `slab()`:

- it **re-walks `shard.slabRecords`** to rebuild the twelve extents of a slab, and
- it **reads `weight_scale_2` out of the mapping**,

**for every expert, on every token** — although neither value can change between tokens, or between forwards, or for the
life of the process. That is ~225 ms/token of pure bookkeeping against 8 GB/s of VRAM that could be doing work.

## Scope
1. **Precompute per (layer, expert) once**, at tier open or first touch: the twelve extents (offset, length, part) and the
   per-tensor scales. 24,576 slab entries × ~200 B is **~5 MB** — the metadata is not the memory.
2. Keep the *layout validation* that stage 30 relied on (records built per (layer, expert), offsets asserted against the
   layer layout) — the point is to compute it once, not to stop checking it. A cached entry that disagrees with a freshly
   built one is a refusal, and the cheap place to prove that is a test, not per-token.
3. The weight-scale read stays **outside** the token loop; if a scale is needed per expert, it comes from the cache.
4. No behaviour change: same extents, same scales, same bytes moved.

## Acceptance
1. **Decode and prefill through `perfbench`, median of ≥6**, fingerprint held: report ms/token against **408 ms decode**
   and **62.7 ms/token prefill**. The expected shape is decode ≈ 180–200 ms if the bookkeeping really is the remainder;
   report the split (`prepare_ns`, MoE lap, decode total) so the new residual is attributable rather than "faster".
2. **Ids unchanged**: prompt A `279, 2614, 10895, 11, 321, 3019, 25522, 1518`; `real_pool_split` passes; tiny-path 16 exact.
3. A test that the cache matches a freshly built record set (so a manifest change cannot silently reuse stale metadata).
4. Both gates, foreground.

## Do not
Do not move the bookkeeping into a background thread to hide it — the point is that it should not exist per token. Do not
cache the mapping *bytes* (the slab contents still come from the mapping; only the metadata is cached).
