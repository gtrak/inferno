# hop ring depth 2 + overlapped peer copy — slot-16, 2026-12-16

## What was built (committed `ca1be31` in slot-16; WIP, NOT validated)

- `exec.Stage` at ring depth ≥ 2 uses a private non-blocking copy stream and per-slot
  `copy_done` / `slice_done` events (`loaded.openHopOverlap` creates them on the receiver's
  context; depth 1 and rank 0 keep the landed synchronous path byte-for-byte).
- `pumpIncomingHop` runs between layers and after each route readback: it retires copies whose
  `copy_done` event completed (`markCopied`) and issues slice `k+1`'s copy as soon as the
  producer has published it (`Gate.isPublished`, now unit-tested).
- `receiveResidual` only enqueues `compute.wait_event(copy_done[slot])` when the copy was
  prefetched; `slice_done[slot]` (recorded at the end of each slice) orders a later prefetch
  into a slot after the kernels that read it. Depth 1 path unchanged.
- Local checks green: `zig build`, `zig fmt --check`, `zig build test-cpu`.

## Findings

1. **Bit-exactness at depth 2 FAILS.** `real_layer_split`, chunk 16,384 / walk 4,096 /
   context 16,384 / reserve 512 (`/tmp/slot16/layer_split_d2_res512.log`): replica top-1
   `248046`, layer-split rank-3 top-1 **`248045`** (the byte comparison is after the top-1
   assertion and did not run). So the overlap is **not correct yet and must not become the
   default**. A depth-1 control of the same test is queued to disambiguate our path from a
   pre-existing layer-split mismatch (`/tmp/slot16/layer_split_d1_res512.log`).
   Before the OOM rank failed in an earlier shape (walk 2,048), rank 0 ran all 8 slices and
   rank 1 ran 4 slices through the new path with no assertion or CUDA error.
2. **Pool-ask cliff at the shipped shape (pre-existing, pushed over by the ring).** A depth-2
   ring is 83,886,080 B/rank (30 fetch-pool slabs). At chunk 16,384 / walk 2,048 / context
   262,144 the pool ask (rank 0: 3,813 x 2,769,152 B) left 2,021,144 B free against the
   2,097,152 B tier mapping reserve — 76 KB short — and 2 ranks hit
   `loaded: tier init: driver_out_of_memory` before any forward ran. The depth-1 baseline
   (reserve 0) fits by only a few MB of slack: a latent cliff. The wall arm therefore runs at
   `INFERNO_VRAM_RESERVE_MIB=128` (costs ~46 slabs, 1.2 %), and its depth-1 twin at the same
   reserve is the control.
3. **The 24.7 ms wall − rank-3-forward gap is not wrapper overhead.** The wall log's copy-site
   table shows the `argmax_index` D2H copy waited **21,756 us** (21.8 ms) for the compute
   stream after the forward's timer stopped: the last slice's device tail plus the 66-row
   `lm_head` band drain (the head only enqueues). The other ~2.9 ms is thread spawn/join and
   report bookkeeping. Replica run agrees (20.25 ms wait).

## Pricing model (validated against today's numbers)

Flow-shop recurrence including the depth-1 outgoing `awaitRoom` wait reproduces the recorded
rank-3 forward: 3,786.6 ms modelled vs 3,789.1 measured. It predicts depth 2 alone = 3,704.3
(-82.3: the 7 x 11.76 ms outgoing room waits) and depth 2 + overlapped copy = 3,621.9
(-167.2 on rank-3 forward); the overlap removes 7 x 11.76 ms of the bottleneck stage's
copies from the makespan, the last two boundaries' copies stay in the tail.

## Partial arm evidence (incomplete; aborted on my own timeout / orphaned perfbench)

Warmup forwards of `hop2`, reserve 128, shipped shape (`/tmp/longwall-hop2now.log`):
rank 3 forward 3,722.9–3,725.2 ms (baseline 3,789.1); rank 1 hop move 1.7–3.2 ms (baseline
94.1), wait 322.5 ms (baseline 405.0 = fill 323 + 7 x 11.76 room); rank 0 hop 0.0 ms
(baseline 219.5). Cold fetches rose ~25 % on rank 1 (745 vs 588, exposed 6.6–10.5 ms vs 2.6)
from the reserve + ring pool shrink, so the same-reserve depth-1 control is required before
quoting. A complete median was not reached.

## Queued (slot-16 `tools/gpu-lock.sh /tmp/slot16/run7.sh`, log `/tmp/slot16/job7.log`)

1. `tools/longwall.sh hop2 INFERNO_HOP_DEPTH=2 INFERNO_VRAM_RESERVE_MIB=128`
   -> `/tmp/slot16/longwall-hop2.out`
2. `tools/longwall.sh hop1-res128 INFERNO_VRAM_RESERVE_MIB=128` (same-reserve control)
   -> `/tmp/slot16/longwall-hop1-res128.out`
3. `real_layer_split` depth 1, chunk 16,384 / walk 4,096 / reserve 512 (the disambiguating
   control) -> `/tmp/slot16/layer_split_d1_res512.log`
