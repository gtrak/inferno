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

## Wall arms (job7 finished 23:05:59)

| arm | median | p10 / p90 | t/s | box load | pool per rank (slabs) |
|---|---:|---|---:|---|---|
| baseline depth 1, reserve 0 (20:26) | 3,813.750 ms | 3,808.776 / 3,819.383 | 4,296 | 0.33 | 3843/3936/4048/3711 |
| hop1-res128 (depth 1, reserve 128) | 3,836.516 ms | 3,828.951 / 3,840.602 | 4,271 | 3.61 | 3795/... (30 fewer than baseline + 46 reserve) |
| **hop2 (depth 2, reserve 128)** | **3,744.956 ms** | 3,737.838 / 3,748.522 | **4,375** | 3.20 | 3764/3632/3858/3970 |

- At the **same reserve 128**, depth 2 + overlap is **-91.6 ms** vs depth 1 (3,744.956 vs
  3,836.516). Reserve 128 itself costs depth 1 +22.8 ms vs the reserve-0 baseline
  (3,836.516 vs 3,813.750; cold fetches 659 vs 588 on rank 1, exposed fetch 5.8 vs 2.6 ms),
  so the depth-2 mechanism at reserve 0 would be ~3,722 ms if it loaded there.
- Rank lines (hop2, last sample): r0 2,646.5 (hop 0.0, was 219.5-232.6); r1 3,098.0
  (move 1.0 ms vs 94.2, wait 322.5 vs 404.8); r2 3,402.0; r3 3,726.2 (move 0.2 vs 94.1).
- The depth-1 `real_layer_split` control (chunk 16,384 / walk 4,096 / reserve 512) PASSES
  bit-exact (rank-3 top-1 248046 = replica, test ok, 209.98 s); depth 2 FAILS (top-1 248045).
  So the depth-2 bug is in the overlap path, not a pre-existing mismatch.

## Bug found and fixed (commit 4993687)

An interior rank's ring slot is **both** the destination of its incoming copy and the source
of its outgoing copy. `awaitHandoffRoom` at the top of slice `k` guarantees the downstream
stage's copy of slice `k - depth` has landed, so the fallback (copy issued at the top of the
slice) was safe; but the prefetch pump runs **one slice earlier** (during slice `k - 1`) and
only waited on the rank's own `slice_done`, not on `gates[rank].copied` for the outgoing edge.
With depth 2, slice `k`'s prefetch could overwrite `hyper_ring[k % depth]` while the downstream
stage's copy of slice `k - depth` was still reading it. Fix: `pumpIncomingHop` refuses to
prefetch until `gates[rank].copied >= next - depth + 1` (locked peek `Gate.copiedAtLeast`,
unit-tested), and retries at the next layer; the fallback path is unchanged; depth 1 and
rank 0/rank 3 paths are untouched.

**Depth-2 bit-exactness now PASSES** (commit 4993687): `real_layer_split`, chunk 16,384 /
walk 4,096 / context 16,384 / `INFERNO_VRAM_RESERVE_MIB=512`:
`layer-split: rank 3 walked 12 layers, top-1 248046` (= replica), "the four-stage walk's head
window is the replica row's own bytes (16389120 values, 66 rows of vocab 248320)", test ok
(219.78 s) — `/tmp/slot16/layer_split_d2_fix1.log`.

## hop2 wall with the fix (job8)

`tools/longwall.sh hop2fix INFERNO_HOP_DEPTH=2 INFERNO_VRAM_RESERVE_MIB=128`, shipped shape
(chunk 16,384, walk 2,048, context 262,144, past 49,152, 6 samples + 12 warmup), started
23:14:36, load 2.60 3.30 3.34 before:

| arm | median | p10 / p90 | t/s | box load |
|---|---:|---|---:|---|
| hop2, pre-fix (wrong output) | 3,744.956 ms | 3,737.838 / 3,748.522 | 4,375 | 3.20 |
| **hop2fix (depth 2, correct)** | **3,749.820 ms** | 3,744.496 / 3,752.657 | **4,369** | 2.60 |
| hop1-res128 (depth 1, same reserve) | 3,836.516 ms | 3,828.951 / 3,840.602 | 4,271 | 3.61 |
| baseline depth 1, reserve 0 (20:26) | 3,813.750 ms | 3,808.776 / 3,819.383 | 4,296 | 0.33 |

- **The fix costs ~5 ms** (3,749.820 vs 3,744.956, inside the load difference); the gain holds:
  **-86.7 ms vs the same-reserve depth-1 control** (3,749.820 vs 3,836.516).
- Rank lines (hop2fix, last sample): r0 2,618.7 (hop 0.0 vs baseline wait 232.6); r1 3,105.6
  (move 0.7 ms vs 94.2, wait 322.0 vs 404.8); r2 3,407.4 (move 0.3, wait 1,010.4); r3 3,730.5
  (move 0.2, wait 1,101.9); the ~86 ms is the removal of the depth-1 outgoing room waits.
- Depth 1 is unaffected by the fix (the pump returns before touching the ring at depth 1), so
  the hop1-res128 control measured on the pre-fix binary still stands as the A/B control.
- **The default depth stays 1**: depth 2 still needs a non-zero `INFERNO_VRAM_RESERVE_MIB`
  (128 MiB here) at the shipped shape because of the pool-ask / mapping-reserve cliff above;
  at reserve 0 it OOMs in `tier init` before any forward. Depth 2's gain at reserve 0 would be
  ~3,727 ms (reserve 128 costs depth 1 +22.8 ms vs the reserve-0 baseline) if the cliff were
  fixed. Options: raise `placement.pool_mapping_reserve_bytes` (2 MiB -> 8 MiB costs ~2 slabs
  of pool) so the pool always leaves the tier's mapping room, then re-quote hop2 at reserve 0;
  or flip the default depth and the reserve together. That is a planner/product choice, not
  made here.

## Gate and digest (job9, after the fix)

- `tools/lane-gate.sh` under the held lock: **passed** — zig fmt, `zig build -Doptimize=ReleaseSafe`
  (162.5 s), device-free core shard, quad-rank core group (284.2 s), cargo fmt, clippy -D
  warnings, cargo build --release.
- `real_determinism` (16,384 / walk 2,048, 2 runs): ROW-DIGEST `0fbd2d6b82aea526` twice, 0 of
  248,320 logits differ, test ok (201.33 s) — the shipped replica path is unchanged by the
  overlap code (it only runs when a stage is attached at depth ≥ 2).
