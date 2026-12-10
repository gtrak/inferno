# Regime B measured: the stream runs and is byte-identical, and its wall is host memcpy

Lane, 2026-12-10 evening, `main` at `ca75300`/`9fd856e`, one engine process at a time under
`tools/gpu-lock.sh` (the fp4 datatype lane held the box until 18:38), `tools/gate.sh` tier FULL green
before any number below (`779 s`), no build during a measurement, `buff/cache` 57-58 GB, load 0.28-1.70.

**The one-line verdict:** `INFERNO_EXPERT_STREAM` is no longer unmeasured - it is measured twice
(byte-identity at both chunk sizes) and refused once (it cannot complete a 262 k layer-split forward,
because 86 % of a streamed walk is host assembly out of the checkpoint mapping, at 2.84 GB/s, on the
same thread that feeds the walks).

## 1. Byte identity: the stream changes *when* a slab arrives, never what it holds

`host/tests/real_determinism` (replica, one rank, the recorded arms' own ids), `INFERNO_EXPERT_STREAM=on`:

| chunk | digest, stream **on** | recorded digest (stream off) | verdict |
|---:|---|---|---|
| 4,096 | `fcb9ded94cf95932` (2 runs, 3 runs on the first check) | `fcb9ded94cf95932` | **identical**, 0 of 248,320 logits values differ |
| 16,384 | `3817c4a7752d9132` (2 runs) | `3817c4a7752d9132` | **identical**, 0 of 248,320 differ |

Cost of the gate: ~100-170 s per chunk including the 132 GB load. It is the cheapest real-model
correctness check in the tree and it now covers the stream.

## 2. Three ledger defects stood between the mechanism and its first forward

All three are the same shape - **a ledger written for one supply mechanism and read by two** - and each
is stated as the invariant it restores, because the next change to this path will meet them again.

1. **The lookahead is a floor, not a ceiling.** `cursor` is the next slab ordinal to issue; `consumed`
   is the last slab the walk has passed. `prepare` refuses a batch that reads at or past `cursor`, so a
   refill must put the batch's **last** expert on the wire - which for a sparse route is 70-109 slabs
   past the window's end. The old assertion demanded `cursor - consumed <= stream_window` (64) and so
   fired on the first forward of every shape, contradicting the function's own comment ("the copies are
   then further ahead than the window ... never a wrong byte"). The bound is now
   `lookahead <= max(window, reach)` with `reach = through + 1 - consumed` (zero once the cursor has
   passed the batch), plus an explicit `through < cursor`.
2. **Every entry must name a copy *this* walk issued.** `ring_lane[s]`/`ring_bounce[s]` name the
   (lane, bounce) carrying slab `s`, and `awaitPending` waits that bounce's `landed` event. The
   guarantee "a read is preceded by its own issue in this walk" only holds if the table is empty at the
   start of a walk; a chunk wider than the walk re-enters layer 0 with the previous walk's entries for
   every slab the route never read, and `streamIssue` refuses to re-issue over a set entry. The restart
   branch now clears both tables (one byte per tier slab per walk) instead of weakening the assertion.
3. **A table is freed by whoever allocated it.** `TierProvider.deinit` freed `ring_lane`/`ring_bounce`/
   `ring_moves` only when `ring_depth > 0`, and asserted nothing was allocated otherwise - but `init`
   allocates them for `ring_depth > 0 **or stream**`. Every streamed run leaked them and aborted at
   teardown, *after* its measurements, which is what made the run look like it had worked.

**Record correction, because two logs are ambiguous about it.** The panic text `reached unreachable
code` appears in streamed logs for two different reasons and neither is a live defect after
`ca75300`: (a) the pre-fix logs (`/tmp/det-stream-4096.log`) are the defects above; (b) the 262 k
layer-split logs (`/tmp/longwall-s16384.log`, `/tmp/longwall-s4096.log`) are the harness aborting -
`perfbench.rs:583` panics on a *refused* forward, `:704` re-panics on the join, and the Zig abort line
follows. The cause there is `loaded: forward: stage_timeout`, i.e. section 4 below.

## 3. What a streamed walk actually costs: the assembler, not the link

Replica, chunk 4,096, one walk = 24,576 slabs = **68.0 GB**, `INFERNO_FETCH_AUDIT=1`:

```text
layer fetch total: span 25.48 s = precopy 1.22 + copy 24.25
                   exposed 0.62 s  (the copy on the wire: 2.2 % of the forward)
                   assembly 23.90 s, issue 0.13 s
forward 27.84 s        ROW-DIGEST fcb9ded94cf95932
```

**Assembly is 86 % of the forward and runs at 2.84 GB/s; the copy is hidden behind it.** The mechanism
sets `host_slot = no_slot` on every move, so `SlabSource.fill` rebuilds each slab out of the
checkpoint mapping - twelve memcpys plus a padding fill - on *every walk*, where the demand path does it
once per cold slab and then keeps the slab in its pool.

That is the missing term in "17.6 GB / 6.62 GB/s = 2.66 s, 13 % of the wall, fully overlappable": the
2.66 s is real, and it is *hidden*, but the 6 s of assembly in front of it is not, and it is on the host
thread that also has to keep four lanes fed. Per rank in a layer split (17.0 GB a walk) it is ~6.0 s of
assembly per walk; at walk 4,096 a 16,384-token chunk is four such walks (68 GB per rank), and at walk
16,384 it is one walk but the chunk is then one slice and the layer split has no overlap at all.

| shape | streamed bytes per rank per chunk | assembly at 2.84 GB/s | demand path's exposed fetch |
|---|---:|---:|---:|
| walk 4,096 (4 slices) | **68.0 GB** | ~24 s | 1.84 s (wall rank) |
| walk 16,384 (1 slice) | **17.0 GB** | ~6 s | — (no overlap to hide it in) |

Both walks show the same two facts: the stream moves **more** bytes than the demand path on three of the
four ranks unless the walk is the whole chunk, and the walk that makes the bytes minimal is the walk that
has no pipeline.

## 4. The 262 k layer-split arm refuses, and it is a timeout, not an assert

```
loaded: forward: stage_timeout
inferno_model_forward_loaded: Kernel
rank 3: forward refused: a device call or a kernel refused     (perfbench.rs:583)
```

Cold prefix + first warm-up at 262,144 context / chunk 16,384 / walk 16,384 (`/tmp/longwall-s16384.log`,
6 prefix forwards then warm-ups; 43,002 cumulated slabs ≈ 7 walks) and the same arm at walk 4,096
(`/tmp/longwall-s4096.log`, aborts earlier, during the prefix). The layer split's rendezvous watchdog is
`collective.zig`'s `timeout_ns = 30 s`: a stage that spends longer than that between rendezvous points
returns `error.stage_timeout`. Under a stream a cold stage has 17.0 GB of page-cache-missing assembly in
front of it (2.84 GB/s hot, worse cold, on a 99 %-full NVMe), so the first forwards exceed the watchdog.

**This is a design consequence, not an assert to relax**: raising the watchdog would let the arm finish
and report a wall that is worse than the demand path's anyway (sections 3 and 5). It is recorded here
rather than changed, because the timeout is the guard that catches a lost publish (its other appearance,
`split-residency-map.md` §5, was never reproduced).

## 5. What would make Regime B real

The stream needs an **assembly-free source for the whole tier**, and there is exactly one in the tree:
the pinned cold cache (`tier.cache`, `INFERNO_COLD_CACHE`). `prefetch` copies from a cached pinned slot
instead of the mapping when one exists, which removes the memcpy entirely and leaves only the link
(17.0 GB at 6.62 GB/s = 2.6 s per walk per rank, hidable behind 700-930 ms/layer of compute across 12
layers). It needs 17.0 GB per rank resident; this box has 60 GB of DRAM for four ranks beside a 132 GB
mapping, so a **partial** cache is the only version that fits - and then assembly is paid per walk only
for the part off it, i.e. the term shrinks in proportion to `1 - cached_fraction`. That is the next
experiment, and it is one flag (`INFERNO_COLD_CACHE`), not a new mechanism.

Second candidate, in the same direction and cheaper: assemble only the slabs a walk's **route** needs
(the stream knows the whole layer's route before the walk starts - `planRoutedPairs` groups it), i.e.
`min(tier, route)` bytes per layer instead of the whole tier. At 512-of-512 distinct experts per layer
for a 16 k chunk that changes nothing; at a 4 k walk slice it is the difference between 17.0 GB and the
route's own mass, and it is measurable from the per-layer table below.

## 6. The per-layer cost table: instrument built, not yet measured

`INFERNO_LAYER_COST=1` (commit `1da6363`) makes `runForwardLoaded` print, per layer of each rank's
scope, rank-tagged:

```text
layer cost rank=2 layer=30 kind=linear_attention tokens=16384 slices=4 \
  total_ms=… moe_ms=… attn_ms=… rest_ms=… fetches=… fetch_mb=… exposed_ms=… experts=…/512
layer cost rank=2 total: layers=12 slices=4 layer_ms=… hop_ms=… head_ms=… embed_ms=… unattributed_ms=… wall_ms=…
```

`moe_ms`/`attn_ms` are the existing `Timings` laps attributed to the layer that took them, `total_ms` is
a lap around the whole layer, `rest_ms = total - moe - attn` (hyper-connections, injection, norms),
`fetches`/`fetch_mb`/`exposed_ms` are `multi.LayerFetch` (per-layer, whatever the supply mechanism is),
and `experts` is the distinct route mass from `TierProvider.routed_bits`. The footer closes the forward's
wall against the rows, so a missing term reads as `unattributed_ms` instead of as a plausible breakdown.

**It has not been run**: every 262 k arm in this lane was spent on the stream, and the two that should
have carried it aborted (section 4). The command is

```bash
tools/gpu-lock.sh env INFERNO_MICRO_BATCH=4096 INFERNO_LAYER_COST=1 \
    bash tools/longwall.sh table            # 262 k, chunk 16,384, walk 4,096, even split
grep 'layer cost' /tmp/longwall-table.log    # 4 ranks x 12 layers = the 48-layer table
```

and it is the first thing the next lane should run: it is one arm, it needs no stream, and it is the
input every split decision has been guessing at.
