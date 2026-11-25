# I-042 — layer-parallel attention: shard KV and attention weights by layer

**Why.** Replicated KV does not fit the 262k target, and streaming is the wrong tool at this context.
Both were priced (`.agents/run-log.md`, "KV placement"): replicated KV is 3.00 GiB/rank, which forces
1,707 of each rank's 6,144 expert slabs cold and costs up to ~12 ms/token. Streaming those KV blocks from
host costs 24 MiB/token/rank = 3.5-3.8 ms at the measured 6.7-7.2 GB/s, i.e. over half the 6.7 ms decode
budget, and buys nothing that residency cannot.

**The move.** The 12 full-attention layers are a *sequential chain*, so they need not be replicated. Give
each rank a disjoint set (3 each) and let the owner compute that layer's attention. The other 36
(Gated DeltaNet) layers divide 9/9/9/9 the same way.

**Why this composes with TP4 — verified in the code, not assumed.** `model/exec.zig`'s split is
column-parallel *then gathered*: one boundary per layer, 3,840 B/rank (~32 us/token over 48 layers), and
"every slice is a complete dot product over the full contraction". Every rank therefore already holds the
**full activation at each layer boundary**, which is exactly the precondition for "rank i computes layer j".
The attention output rides the gather that already happens for the next dense block: **no new comms
primitive, no extra sync point**.

## What it buys (per rank, at 262,144 context)

| item | today | layer-parallel |
|---|---|---|
| KV (FP8, 12 full-attention layers) | 3.00 GiB | **0.75 GiB** |
| `q/k/v/o_proj` (replicated) | 1,195 MB | ~299 MB |
| `attn_hyper_connection` (replicated) | 634 MB | ~159 MB |
| `indexer` (replicated) | 39 MB | ~10 MB |
| **freed per rank** | — | **~3.65 GiB** |
| expert slabs cold | 1,707 of 6,144 | **~0** |

Latency is **unchanged** and must not be claimed otherwise: 12 layers x ~50 us = ~600 us whether one rank
does all twelve in parallel with its peers or four ranks take turns. This is a **capacity** change that
removes a ~12 ms/token penalty, not a speedup.

## Scope

1. **Role table** (`weights/shard.zig`, `shardingFor`): move attention-side roles from `.replicated` to a
   layer-parallel role, keyed on `layer_index % rank_count`. Kernels untouched.
2. **Placement** (`mem/placement.zig`): KV becomes `kvBytesPerRank(context) / rank_count` for full-attention
   layers, and the resident set reserves only the owned layers' weights. The `PlacementError` set already
   has `ranks_disagree`; keep the total-KV check (a rank's KV must equal the sum of its owned layers).
3. **Executor/harness**: the forward computes attention only on the layer's owner, and the owned slice is
   gathered with the existing dense gather. The tiny fixture path must keep working (it has 4 layers, so
   1 each — or keep the tiny path replicated and record why).
4. **Indexer follows its layer** (owner computes it). Sharding the indexer's per-block scoring *within* a
   layer across all four ranks is a separate, orthogonal lever (~4x on the measured 2,619 us/token indexer)
   and is **out of scope here** unless it falls out for free.

## Hard constraints

- The architecture gate stays exact: 16 ids, `ulp_error <= 16`, cached == recompute, deterministic. A change
  in ids is stop-and-report.
- Exactly one rank owns a layer's KV; never two copies "temporarily". The target state forbids two owners of
  the same device memory.
- Layout algebra stays single-sourced in `placement.zig`; no second sizing formula in the harness.
- Numeric differences across the move are **reported, not gated** (§7e); token ids are gated.
- Report the measured per-token comms cost before/after, and the resulting cold-slab count at 262k.

## Acceptance

- KV per rank at 262k is ~0.75 GiB and the planner reports ~0 cold slabs at the measured 15.37 GiB of
  available VRAM, at every context in {16, 2048, 262144}.
- Suite green, gate green, architecture gate ids exact, and decode latency unchanged (report the number).
- A test that fails if reverted: constructing the placement with `rank_count` copies of one layer's KV must
  be refused.
