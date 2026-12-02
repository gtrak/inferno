# I-063 — the dense GDN/QSA block: ~186 ms/token, the actual elephant in decode

## Why this is now the top decode lever, measured
Stage 36 and lane U's direct probes (temporary per-span timers + device events) attribute decode **408 ms/token** as:

| term | ms/token | note |
|---|---:|---|
| **dense GDN/QSA GPU execution** | **~186** | **36 GDN layers at 5.23 ms + 12 QSA layers at 2.67 ms**, minus fetch exposure |
| head/finish | 67 | **60 of it `recordLayerFiniteness`** — 48 readbacks/token, being batched in lane U |
| host `prepare` | 84 | ≈42 assembly + ≈42 `lane.landed` waits (lane U double-buffers the bounces) |
| fetch exposed | 34 | transport itself is at 96 % of a pure copy |
| expert products | 3.2 | 480/token, ~2,400 launches — **1 %** of decode |

So the MoE is *not* 71 % of decode — it is mostly overlapped transport plus host work. **The dense GDN/QSA layers are the
largest single term**, at 5.23 ms per GDN layer.

## THE WALL IS GPU-TIMELINE BOUND (established by two lanes in a row)
Lane U moved 40 ms of waiting from `prepare` into `exposed`; lane V moved 86 ms from `finish` (86.8 -> ~1 ms) into the MoE
lap (+55 ms) with decode unchanged at ~405 ms. **Host spans are not where decode's time is** — the host has been sampling
device completion it was going to wait for anyway. So the remaining terms are GPU execution, and this issue is the biggest
of them. Do not spend the window on further host-side restructuring; measure the dense block.

## Why this needs a kernel lane, and what to measure before changing anything
5.23 ms for one GDN layer at a batch of one is far above the previously measured **20.3 µs/layer** for the GDN
decode kernel chain (I-009). Two explanations, and the lane must decide between them *before* optimising:
1. the loaded path's per-layer sequence does more than the kernel chain (extra elementwise work, redundant copies, per-layer
   synchronisation), or
2. it is the same work at a different shape/occupancy, and the 20.3 µs figure was measured on a different path.

## Scope
1. **Break the 5.23 ms down** into: conv, in_proj, recurrence/delta, gate-norm, out_proj, elementwise, and any
   synchronisation or copy per layer. A per-span table summing to 5.23 ± 10 % is the deliverable, exactly as stage 36 did
   for the token.
2. Then attack the largest span, and only that span.
3. Do not touch numerics: the GDN block is validated against `ref/` and the layer's agreement figure (4.035018e-3 on the TP
   prefix / 4.127e-3 over 2,560 columns) must not move.

## Acceptance
1. The 5.23 ms breakdown table, summing within 10 %.
2. The largest span's improvement, measured through `perfbench` median of ≥6, with the same per-span split reported.
3. Ids unchanged: prompt A `279, 2614, 10895, 11, 321, 3019, 25522, 1518`; `real_pool_split` cold fetches identical
   (3,617 / 1,511); tiny-path 16 exact; GDN agreement figures unchanged.
4. Both gates, foreground.

## Do not
Do not change the model's arithmetic to make a number. Do not average several span changes into one delta — report each
separately. A profile is a valid deliverable.
