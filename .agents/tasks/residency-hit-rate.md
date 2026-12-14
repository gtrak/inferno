# The residency term: what it is, and the two numbers that were invisible

Lane 2026-12-14, tree `451c524`. Started as a MoE-dispatch lane; the profile said the
dispatch is not the overhead (§4) and the parent redirected the lane at the term that *is*.

## 1. The datapoint that started it

Same tree, same shape (chunk 16,384, context 262,144, past 49,152, walk 4,096, split
17/11/9/11), same pool (2,734 / 3,273 / 3,568 / 3,010 slabs), same routing:

| arm | rank 1 cold fetches | rank 1 PCIe bytes | wall |
|---|---:|---:|---:|
| `INFERNO_EVICT_POLICY=mass` | **1,842-2,018** | 5.58 GB | **9,150.8 ms** (p10 9,147.6 / p90 9,153.6) |
| policy omitted (`recency`) | **8,073** | 22.32 GB | 10,059.9 ms |

4.4x the slabs and **910 ms of wall** on the victim policy alone, deterministic across six
samples. The ledger says `mass` is "the flag every challenger must use" (§188) and every
recorded number was taken with it; every arm that omitted it silently ran a different
engine. **`mass` is now the default** (commit with this file), `recency` stays as the A/B
arm, and `INFERNO_EXPERT_STREAM` still displaces by arithmetic (it now says so instead of
refusing a deployment that asked for neither).

## 2. The instrument: `hit=` and `pcie=`, per rank, per forward

Printed unconditionally, rank-tagged, one line a forward, and `tools/longwall.sh` now
summarises it beside the median:

```
tier rank=1: hit=9.2 % (1333 of 14414 selections) pcie=1842 slabs moved, 5.09 GB this
             forward; resident 480 hot + 3273 pool of 5632 tier slabs, miss rate 56.3 % of the pool
```

`hit` is the share of the router's selections served **in place** from the pinned arena -
the peer engine's `hit=expert cache`. Read on this tree (the shipped arm, §1's `mass` row):

| rank | layers | tier slabs | hot (arena) | pool | pool / tier | hit | churn vs pool |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 17 | 8,704 | 480 | 2,734 | 31 % | **3.1 %** | 2.2 % |
| 1 | 11 | 5,632 | 480 | 3,273 | 58 % | **9.2 %** | **56.3 %** |
| 2 | 9 | 4,608 | 480 | 3,568 | 77 % | **10.3 %** | 5.2 % |
| 3 | 11 | 5,632 | 480 | 3,010 | 53 % | **10.8 %** | 20.1 % |

**The pinned hot set serves 3-11 % of the selections.** 480 slabs of a 4,608-8,704-slab
tier is 5-11 % of the tier, and it is the *first 480 slabs of the walk's own numbering*,
not the 480 the router actually reads. The pool carries everything else, and on rank 1 it
re-fetches 1,842 slabs of a 5,632-slab tier in **one** forward - a third of its tier,
every forward, with 58 % of the tier nominally resident. Rank 1's whole tier (5,632 <
3,273 pool + 480 hot = 48 % of it) does **not** fit, so the reuse distance is the tier and
the LRU cannot see it.

Peer engine, same box, same model: `hit=expert cache` **96.6 %**, `pcie` **0.0 %**. So
there is nothing physical about 3-11 %; it is the placement.

## 3. What the mechanism already is, and what it is missing

`core/src/mem/route_profile.zig` is the offline ranked profile the parent asked for: it
counts **appearances** of each (layer, expert) over real forwards (one fetch per
appearance, so appearances is the right currency), writes `<prefix>.rank<r>` per rank,
text and diffable, "read by the planner of a later process". `loaded.zig`'s
`evictionMass()` already turns it into a per-slab weight array and `SwapSet.setWeights`
already consumes it; the capacity law already sizes the pools.

What is missing is **that it never runs**: with `INFERNO_ROUTE_PROFILE` unset the mass is
this process's *own live route counter*, which is zero for every slab until it is routed
and therefore cannot rank the first fetch of a forward - the policy is learning the order
it needs. Measured consequence is §1's rank-1 churn.

The sequence to run (two arms, one to write, one to read):

```
# 1 write: the policy must not need the file it is producing
tools/longwall.sh rp-write INFERNO_MICRO_BATCH=4096 \
    INFERNO_EVICT_POLICY=recency INFERNO_ROUTE_PROFILE=/tmp/rp-16384
# 2 read: the placement is now from the profile
tools/longwall.sh rp-read  INFERNO_MICRO_BATCH=4096 INFERNO_ROUTE_PROFILE=/tmp/rp-16384
```

Targets on the record (parent, 2026-12-14): miss rate <= 5 % of resident slabs, PCIe per
chunk down from 7.5-13.5 GB, wall <= 8,600 ms, and the run-to-run 2x gone.

## 4. The MoE dispatch profile (the original lane, priced)

A MoE lap (`moe_ms`, rank 0, 17 layers, 8,192-token walk, warm, `INFERNO_LAYER_COST=1
INFERNO_LAYER_FAMILY=1`) decomposes as:

| bucket | ms / forward | share |
|---|---:|---:|
| **route readback wait** (`cuStreamSynchronize` on the top-k ids, once per layer x slice; 34 copies a chunk, 3-4 us copy + 39-44 ms wait each) | **1,392** | **55 %** |
| routed GEMM: `moe_grouped_dequant_hmma_pair` 378.0 (256 launches) + `_hmma` 171.2 (256) + `model_moe_combine` 40.2 (17) | 589 | 23 % |
| exposed fetch | 273 | 11 % |
| fetch host assembly, bounce waits, issue | ~186 | 7 % |
| shared expert + router kernels | 110 | 4 % |
| launch issue 2,257 x 1,687 ns + route-pairs/schedule uploads | ~4 | 0.1 % |

So: **no launch, gather, scatter or quantise bucket exists.** The token->expert gather and
destination are device-read index arrays, the bf16 path has no activation quantiser, and
the launch count is 0.1 % of the wall. 55 % of the lap is a wait for *this layer's own*
GDN/hyper/QSA device work (the rank is 82 % device-busy during it), which is why `moe` read
as 65 % of `S` while moe kernels are 24 % of device time. `route_ms=` is now a column on
every `layer cost` row (and `moe work` in the footer) so that cannot recur.

The kernels are at their own bench rate: `ncu` at the engine's shape gives
`moe_grouped_dequant_hmma_pair` **72 regs, 45.06 KB smem, 2 blocks/SM** (smem-limited; reg
limit 7), **16.3 % achieved warps = 100 % of what 2 blocks allows**, 40.4 % of the 55.73 TF
bf16 ceiling; `_hmma` 80 regs, same smem and occupancy. `tools/bench/moe_routed_entry.cu`
prices them flat at **12.0-12.4 us a block** from 50 to 150 blocks, and the engine's own
12.6 us/block is that number.
