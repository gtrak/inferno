# I-104 — the 17.3 ms exposed fetch: find out which part of it cannot hide

## Measured state (stage 68/69, one card, FP8 default, `main` b8bb00b)
```
decode 71.08 ms/token = 42.27 kernels + 17.3 fetch exposed + 2.9 launch issue + ~8.6 other host
fetch span 33.0 ms, exposed 17.3 ms, overlapped 15.6 ms
268.2 MB/token per rank at 8.0 GB/s achieved (~97 cold slabs of 480 selections)
tier host assembly 9.5 ms — and stage 68 established it sits INSIDE the exposed-fetch term, because it blocks the pipeline
pool 3,174 slabs of 24,576 (12.9 %)
```

So the pipeline already hides **15.6 ms of 33.0** and cannot hide the other 17.3. The question is which of these is true, and it is not answerable by
argument:

1. **Serialisation behind the assembly** — 9.5 ms of host work between "ids known" and "copy issued" is dead time the device cannot cover.
2. **The copy is issued too late** — nothing prefetches layer *n+1* while layer *n* computes, so the first fetch of a layer starts after its router.
3. **Bandwidth-bound** — 8.0 GB/s against a ~7.2 GB/s link (`multi.zig`'s recorded figure) means the link is already saturated and only fewer bytes help.

## Scope
1. **Timeline per layer, measured**: for a decode token, the timestamps of (a) router readback complete, (b) assembly start/end, (c) copy issue, (d) copy
   complete, (e) the consuming kernel's start — for the layers with the largest exposure. Stage 67's `RouteAudit` already splits sync/span; extend that shape rather
   than inventing a second instrument.
2. **Then fix whatever (1) shows**, cheapest first:
   - if it is **assembly serialisation**: double-buffer the bounce so layer *n+1*'s slabs are assembled while layer *n* computes. The arena bytes must not change and
     the slab images must stay **bit-identical** — the existing `tierSlabProbe` `equal` flag is the check.
   - if it is **issue timing**: prefetch the *route's* slabs as soon as the ids are known, ahead of the hyper/attention work that does not need them.
   - if it is **bandwidth**: say so with the achieved-vs-link numbers, and stop — then the only lever is fewer bytes (pool policy) or EP (I-097, queued).
3. **Report the split of the 17.3 ms into those three causes with numbers**, so the next lane inherits a fact.

## Acceptance
1. The per-layer timeline, for at least 12 steady-state steps, naming the largest-exposure layers by index (stage 67's open question: the spread is 568–3,005 µs
   and nobody knows which layers carry the tail).
2. Whatever ships, with **wall** evidence from a clean run (host audit off, load < 1.5 at start) against **71.08 ms/token**; ids
   `279, 2614, 10895, 11, 321, 3019, 25522, 1518`; prompt A `130d0de5c58edc70`.
3. **Slab images bit-identical** (`tierSlabProbe` `equal` on the fetched slot) and `real_quality` unchanged (KL `9.0522e-3`, top-1 `9/10`).
4. Both gates; nothing weakened.

## Rules
One lane, nothing else on the box; a run starts under load < 1.5; voided runs reported, not quoted; host-audit runs are attribution only. Do not touch stage 45's
`slot_read` ownership ordering. Do not change the pool's eviction policy in this lane — that is a separate decision with a quality signal.
