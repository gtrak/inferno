# I-114 (R2) — device-side dispatch and one graph per token: the 28.8 ms that isn't kernels

## Why this is the rung that gates everything
```
step 71.08 ms = 42.27 kernels + 17.3 fetch exposed + 2.9 launch + ~8.6 other host
                 └── 28.8 ms (40 %) is not kernels
```
Every kernel win has failed to reach the wall: **I-096 removed 12.7 ms of kernel time and the step did not move**; **stage 78 removed 0.78 ms of hyper time
and 0.61 ms reached the step**; **stage 78 also measured the hyper family as launch-bound** (1.02 ms of 5.45 is per-launch floor over 97 sequential blocks).
The graph lever is already priced by measurement: **3.85 ms over 1,758 launches**, and stage 76 established a full-step graph needs the two host branches gone.

## Scope — the two host branches, then the capture
1. **Route dispatch on the device.** The router's top-k is already on the device for the MoE launch; make the *hit list* (which slabs, which expert groups, which
   scatter rows) a **device-side artifact**. The host must not need a D2H readback to decide what to launch.
2. **Fetch decisions from that artifact.** The tier's copy set is derived from the hit list on the device; the host issues one batched copy descriptor rather than
   per-layer decisions. (Placement stays as it is — this is *dispatch*, not residency.)
3. **One graph per token.** With both branches device-side, capture the token: 48 layers, all kernels, no driver call in the loop. Report the **launches inside the
   graph** and the wall with the graph on and off, on the same tree.
4. **Name what a full-step graph still cannot hold**, if anything — and if something cannot, capture the largest legal segment and say which.

## Acceptance
1. The two host branches **device-side**, with the host's per-token driver calls counted before/after (`INFERNO_KERNEL_AUDIT_HOST=1`).
2. **The graph captured and replayed**, with wall from a clean run (host audit off, load < 1.5) against **71.08 ms/token**; ids `279, 2614, 10895, 11, 321, 3019,
   25522, 1518`, prompt A `130d0de5c58edc70`.
3. **Ids exact and logits equal between graph and eager** — per the new contract (decision audit #4), equality of *outputs*, not of intermediate bit patterns; graph
   replay is the same arithmetic, so identical logits **are** expected here and their absence is a finding.
4. `real_quality` KL `9.0522e-3` at 2,048 with chunk stated; both gates.

## Rules
One lane; runs start under load < 1.5; voided runs reported not quoted. Do not change placement, residency or the pool policy — those are R3. Do not repack. If the
graph cannot include the tier's refill because a copy depends on a host-computed descriptor, **say so and capture without it**, then report the residual.
