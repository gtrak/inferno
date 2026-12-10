# The expert-blob prefetch ring — the mechanism basalt uses that we lack

## What we measured (ours)

At 262,144 context, four-card layer-split, chunk 16,384, walk 1,024 (`lane-warmup` `28e4919`):

| context | pool slabs/rank | cold fetch/chunk (rank 2) | wall | t/s |
|---:|---|---:|---:|---:|
| 16,384 | 4,541-4,635 | 1,689 | 7,173 ms | **2,284** |
| 65,536 | 4,406-4,499 | 2,303 → 1,423 | 34,382 ms | 1,906 |
| 262,144 | **3,864-3,958** | **8,883 → 56,217-63,981** | 101,362 ms | **646** |

Attention grows only 11 % (236 vs 213 ms/slice) while rank 2's fetches rise **33-38×**: the wall stage's 1.94 s
slice is **1.52 s of waiting on that rank**. The knee is at **~4,200 pool slabs per slice**, and at 262 k we sit at
**3,958 — just below it**. Locality is not the cause; **supply** is.

## What basalt does instead (`src/models/qwen4exp/prefill/common.hpp`)

```cpp
constexpr int kPrefillRing     = 256;   // slots, chunks below 16,384 tokens
constexpr int kPrefillRingDeep = 384;   // from kDeepRingTokens = 16,384 on
constexpr int RING_MAX         = 384;
constexpr int DQ               = 2;     // dequantized-expert ring
extern int64_t g_stream_all_min;        // chunk size from which EVERY expert streams
```

Their own comment states the problem and the fix in one sentence:

> *"From `kDeepRingTokens` tokens on, a layer's attention half outlasts the copies a `kPrefillRing`-slot ring
> holds: **the copy engine stops** until the layer's experts start, and their walk then waits for the layer's
> last copies. Such a chunk streams through a deeper ring."*

So they **stop depending on residency** at long context: from `stream_all_min` the chunk streams *every* expert,
through a **256/384-deep ring of whole expert blobs**, with the copy engine running ahead of the walk. Capacity is
not the mechanism; **depth** is.

## Why this reframes three of our results

1. **Hot set / LRU pool / mass eviction bought ~nothing (+0.5 %)** because they optimise a *cache*. The binding
   quantity is a *stream*.
2. **The ~4,200-slab knee is not fundamental.** It is the point where our pool drops below the working set
   because nothing prefetches ahead of it — not a hardware boundary.
3. **The ring we tested was the wrong ring.** Hop depth 1-4 stages *activations* (42 MB/slot, 0.015 % — worthless).
   The ring that matters carries **expert blobs** (2.87 MB/slot, hundreds deep).

## What we would build

An **expert-blob prefetch ring** in the tier, behind a flag:

- N slab slots in VRAM (start small: 64, 128; basalt runs 256/384), used as the *destination* of expert copies.
- **Prefetch ahead of the walk, not per batch**: for layer L+1's route set, issue every copy while layer L computes.
  Today the path is just-in-time — `capacity = min(pool, top_k) = 10` experts per batch with the host rewriting
  the pointer table between batches — so a miss stalls the stage instead of costing latency.
- **Depth derived, not pinned** (their rule: 256 below 16 k tokens, 384 above), so long context deepens the ring
  automatically instead of collapsing.
- Byte-identity is the gate: a prefetch changes *when* a slab arrives, never *what* it contains, so both digests
  must be unchanged (`3817c4a7752d9132` at 16,384, `fcb9ded94cf95932` at 4,096).

**The measurement that justifies it**: at 262 k, the stage's wait must fall below the fetch it replaces. Success is
rank 2's slice dropping from 1.94 s toward ~0.5 s, i.e. **646 → 1,500-1,900 t/s at basalt's own context**, from
supply depth rather than from precision, KV format, or a bigger pool.
