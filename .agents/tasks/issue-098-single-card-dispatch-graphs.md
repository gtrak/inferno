# I-098 — single card: cut the per-layer round trip, then capture what a graph can hold

## The measurement this starts from (I-096, paired)
Decode is **77.500 ms/token**; its **kernels are 42.27 ms**, so **35 ms is not kernels**, and the two named parts are:

| term | measured |
|---|---:|
| expert fetch | 33.4 ms (268.2 MB at 8.0 GB/s, **17.5 ms exposed**) |
| **per-layer route readback** | **~540–630 µs × 48 = 26–30 ms** |

The skill ranks **decode graphs #2** ("the first lever", 2× c1 on its own on three other engines) and puts kernel work last — which matches what happened
tonight: two families got faster and the wall stopped responding. **Graphs cannot contain a host decision**, and this step has two: the route readback (ids →
host → fetch and launch) and the tier's refill. So the work is "make the step graphable, then graph it".

## Scope, in this order
1. **Attribute the 540–630 µs per layer.** Copy or synchronise? An id readback of 10 × u32 is 40 bytes, so that number is a **wait**, not a transfer (stage
   51 measured the copy at 0.007–0.013 ms). Say what the host is waiting on, with the instrument (`INFERNO_KERNEL_AUDIT_HOST=1`, per-layer timers).
2. **Then remove or hide the wait**, whichever the attribution supports: an event instead of a stream sync; issuing the D2H as early as the router allows;
   or deferring the host's use of the ids behind independent GPU work.
3. **Then capture what is graphable.** Even with the readback in place, everything between readbacks (dense, attention, GDN, elementwise — ~50 launches per
   layer) is capturable. Do that first: it is self-contained and its gain is measurable without touching the tier. **Full-step capture only if (2) removes
   the host branches**, and say plainly which of the two you achieved.
4. **Report the graph's launch cost** against today's 2,382 launches/token.

## Acceptance
1. The attribution of the 540–630 µs, with the instrument and the per-layer spread.
2. Whatever shipped, measured against **77.500 ms/token** (FP8 default): decode wall, `J/token`, launches/token, and the non-kernel remainder from the audit.
3. **Ids exact** (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`), prefill 448-chunk unchanged, `real_quality` unchanged.
4. A test that the graph path and the eager path produce **the same ids and the same logits bit-for-bit** where claimed — a graph that changes an answer is
   worse than no graph.
5. Both gates, foreground, quiet box.

## Rules
- FP8 stays the default; do not change the switch or the whitelist.
- Do not touch the expert kernel, the prefill path, or the tier's ownership rules (stage 45's `slot_read` ordering is load-bearing).
- `perfbench` refuses a stale binary; pass `--vram-cap-gib 15.9` rather than being killed; a voided run is reported, not quoted.
- If graphs turn out to buy less than the readback fix, say so with both numbers — the ranking is the result.
