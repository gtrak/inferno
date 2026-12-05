# I-120 — widen the decode hiding window: launch the batch's *resident* expert products first

## The measurement this comes from (stage 87, lane CQ)
A miss costs **~244 µs of wall regardless of scheduling**, because the hiding window is small and fixed:

```
exposure ≈ Σ_misses × 388 µs  −  Σ_layers × 145 µs  ≈ 19 ms
  388 µs = one 2.77 MB slab on the wire at 7.11 GB/s  (a 5-slab batch = 5 × 388 µs)
  145 µs = the only device work between the router's ids and the first product launch = the shared expert
```
The route for layer *N* cannot exist before layer *N*'s attention, and after the route the device has only **~145 µs** of work to hide a **388 µs** miss. **The second stream is
already shipped** (`lane_count = 4`, per-lane copy streams, per-slab completion events, compute waits at the point of use), so no scheduling change helps — the window itself must
grow.

## The lever
**Launch the batch's *resident*-expert products first and the missed ones after.** Resident experts need no fetch, so their products are available immediately and their device
time *precedes* the misses' products, widening the window by roughly:

```
~9 resident experts per layer × ~15 µs = +135 µs per miss-carrying layer
→ est. −2 to −4 ms of the 19.2 ms exposed   (measure, do not assume)
```
This is a hot-path change in `exec.zig`: split `moeRoutedSlab` / `routedExpertSlabGrouped` into two grouped launches per projection — resident set, then the misses.

## Scope
1. Implement the two-phase grouped launch per projection, with the ordering **asserted** rather than implied (a test that fails if a missed slab's product is issued before the
   resident phase completes).
2. Keep stage 45's per-slot `RefineOrder.slot_read` ordering intact — 0 `compute_fence` fallbacks today, and it must stay 0.
3. Measure the window (`need − lane_begin`) per miss-carrying layer before and after, and the exposed term.

## Acceptance
- **Exposed fetch** and the **wall** against **71.03 ms/token** (stage 86, 32-step samples): exposed was **19.2 ms**, span 33.1, overlapped 13.8, assembly 11.5, 272.3 MB/token.
- Ids exact (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`), prompt A `130d0de5c58edc70`; **burst length stated on every number** (16-step bursts are ~27 % slower: 419.9 vs
  272.3 MB/token).
- `check_tier_resolution` `equal == 1` on a fetched slot (slab images bit-identical); `real_quality` KL `9.0522e-3` at 2,048 with chunk stated.
- Both gates.

## Rules
Full **90-minute** window, two measurement runs then report, `--warmup 12`. **A −2 to −4 ms estimate on a 71 ms step is a labelled result, not a proof** — if it lands, say the
number; if it does not, say that too. Do not touch placement, the pool, the arena, the chunk, or graphs (stage 86 priced graphs at 0.83 ms).
