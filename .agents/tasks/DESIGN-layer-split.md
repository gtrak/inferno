# DESIGN — a four-rank layer-split in this engine

**Status:** design only. No code, no GPU, no build. Written while the TP4 lane owned the box.
**Base:** `67a55d3` (the expert-parallel re-pricing). Every measured number below is cited to the
document that measured it; every derived number shows its arithmetic so one line can be rejected
without rejecting the rest.
**Audience:** a fresh worker who will execute the step list in §8 one step at a time.

---

## 0. Verdict first, because it changes what the steps are for

A four-rank layer-split is **the right four-way split for this engine** and it is **not a 4× on the
wall**. Both halves of that sentence are load-bearing, so here they are before the design.

**Why it is the right split.** Today's wall is `1,519.4 µs/token = 658 t/s` and it is made of three
terms: **kernels 1,284.6** (measured, `CAMPAIGN-basalt.md` 16k kernel audit less the tile lane's
delta), **exposed fetch 100** and **host/assembly 134.8**. TP4 divides only the families it can
tensor-parallel — hyper 243 + attention 182 + GDN 169 + dense 223 = **817 µs/token, 54 % of the
wall** — so TP4 at best reaches ~1,100 t/s, and its all-reduce sits on the critical path. A
layer-split divides **all three terms**, because each rank owns 12 layers *whole*: its compute, its
12 layers' expert tier, and its 12 layers' route readbacks. It also needs **no combine at all** —
`CombineLayout.slot` still works, because the router, the shared expert and all 512 routed experts
of an owned layer are computed on that layer's owner.

**Why it is not 4×.** Two independent reasons, both quantitative:

1. **A layer-split does not shorten a critical path by itself.** With one chunk and three handoffs
   the ranks run one after another: the wall is the sum of four quarter-stages, i.e. the same
   kernels as today, plus the hops. A *serial* layer-split is worth only what it saves on the wire
   and the host — measured-model **736 t/s against today's 658**, +12 %, not 4×. To divide the
   compute you must fill the pipeline with micro-batches, and a pipeline's efficiency is
   `m/(m+p−1)`: at depth `m = 4` over `p = 4` stages that is **2.29×**, not 4×; the ceiling is 4×
   only as `m → ∞`.
2. **Filling the pipeline multiplies the expert wire.** Small micro-batches lose route sharing: a
   16,384-token forward touches each layer's 512 experts once, a 4,096-token micro-batch touches
   them once *per micro-batch*. The multiplication is survivable only because the smaller
   micro-batch also shrinks the forward arena by ~4× (9.93 GB → 2.93 GB at 4,096 tokens), which
   hands ~7 GB of VRAM back to the expert hot set. Residency and pipelining are not independent
   levers here; they are the same lever seen from two sides.

**The honest expectation (§6):** **~1,480 t/s at `m = 4` (4,096-token micro-batches), ~1,610 at
`m = 6`, plateau after that; 736 for the serial first step; 1,108 in the pessimistic case where the
residency gain does not materialise.** 2,298 is not reachable by this change alone: on top of it
the kernel-efficiency work (`hyper 243`, `gdn 169`, `attention 182`, `dense 195`) still has to
halve the kernel term, which is the only arithmetic that gets from ~1,500 to ~2,300.

**What the operator's framing gets right and where it needs correcting.** Basalt's
`--layer-split 9,21,35 --resident-experts` is exactly this shape plus a resident expert set — the
layer splits at 9, 21 and 35 are *unbalanced* (9 / 12 / 14 / 13), which a 4-stage pipeline wants
when the last stage also carries the head. **Their 435 µs/token is NOT VERIFIED for our box**: no
measurement of basalt's internals exists here, only the wall. The correction that matters is the
handoff size: an activation boundary is **not** 42 MB of bf16. A hidden-wide bf16 plane at 16,384
tokens is 83,886,080 B (80 MiB), and the boundary the forward actually hands over is the
hyper-connection residual — **four** hidden-wide streams, 671,088,640 B (640 MiB) in f32. Both
numbers are in §3.2; the handoff is still cheap, but not for the reason the brief assumed.

---

## 1. What exists today, and what does not

| seam | where | state |
|---|---|---|
| placement mode | `mem/placement.zig:177` `DenseMode{tensor_parallel, replica, expert_parallel}` | three modes; **no layer split**. `fromCode` asserts `fields.len == 3` |
| combine layout | `placement.zig` `CombineLayout.forMode` | `.slot` for replica (a rank computes whole layers), `.expert` for TP/EP |
| per-tensor walk | `weights/shard.zig:355` `walkRank` → `walkGlobal` 391, `walkHyper` 410, `walkAttention` 427, `walkMoe` 485, `walkExperts` 513, `walkPle` 542 | iterates **all 48 layers** on **every rank** |
| role policy | `shard.zig:236` `shardingFor(role)` | `.replicated` / `.tensor_parallel` / `.expert_parallel` / `.host_resident`, **no per-rank layer policy** |
| per-rank sizing | `placement.zig:1232` `placeMeasured`, `shard.zig:1735` `planRank` | one arena + one tier per rank, sized from measured free VRAM |
| state carve | `model/state.zig:163` `Carve`, `:202` `Scope{first,count}`, `:580` `initScoped`, `:1179` `allocateLayers`, `:1194` `hasLayer` | **a rank already holds a scope of layers**, and `forwardLayer` refuses outside it (`error.LayerNotCached`) |
| layer loop | `model/exec.zig:2542` `forwardLayers` → `:2558` `forwardLayerWalk` → `:2837` `forwardLayer` | walks `state.scope.first .. first+count`, then `forwardMixer` unconditionally |
| loaded forward | `exec.zig:2735` `runLoadedLayers`, `loaded.zig:5188` `runForwardLoaded` / `:5203` `runForwardIds` | one rank, one model, one chunk |
| multi-rank harness | `model/multi.zig:3496` `Forward` (fixture path): one thread per rank (`runRank`), a host `Barrier` (`reachBoundary` 3900), peer copies (`copy_peer` via `hw/cuda_context.zig:452`) | **works, fixture only** — this is the pattern the loaded path needs |
| peer copy primitive | `hw/cuda_context.zig:452` `copy_peer` (`cuMemcpyPeerAsync`), `:354` `Stream.wait_event` (`cuStreamWaitEvent`) | both bound; `multi.gatherSlices` uses `copy_peer` + `synchronize()` |
| loaded cluster | `loaded.zig:2042` `connect(peers)`, `inferno_model_connect_loaded`, `:2285` `gatherHead`, `:2418` `gatherExperts` | **head only**; dense/expert hooks refuse by name |
| expert tier | `model/multi.zig:1385` `ExpertTier`, `initOnArena` 1601; `loaded.zig:3437` `openTier` | 24,576 slab addresses (48 × 512) on **every** rank, hot set from `placement.policyHotSlabs` |
| slab index | `shard.zig:1163` `buildSlabIndex(allocator, loaded, owners, first_expert)` | iterates all 48 layers; **no `first_layer`** |
| ABI | `abi/manifest.zig:344`, `abi/generated.zig:764-770` pin codes 0/1/2; `host/src/load/pipeline.rs:63` `LoadOptions.dense_mode` | a fourth mode is an ABI-visible addition |

**Two facts that make this cheaper than it looks.** (a) The state carve is *already* scope-shaped
(`Scope{first,count}`, `hasLayer`, `forwardLayerWalk` looping over the scope), because the fixture
multi-rank path and I-042 needed it. (b) The in-process four-rank harness with a thread per rank,
a barrier and peer copies already exists — in `multi.zig`, for the tiny fixture. The loaded path
needs the same driver, not a new concept.

**Two facts that make it more expensive than it looks.** (a) `loaded.zig:2637 openForward` binds
**all 48 layers** on every rank and returns `BindError.MissingTensor` when a layer binds zero
tensors (`stagedSlot(index)` is a static slot table), so a rank that owns 12 layers refuses to open
until that loop is scoped. (b) `shard.zig:1568 plan` asserts every rank's
`accounting.device_bytes_all` and `mapping_bytes` are **equal** (`ShardError.rank_bytes_disagree`).
They are equal today by construction; under a layer split they are equal only if the head, the
final mixer and the PLE layer are handled deliberately — which is exactly the design decision in
§5.

---

## 2. Placement

### 2.1 The mode, and what it means

Add a fourth `DenseMode` (code 3): **`.layer_split`**, label `"layer-split=4"`, meaning:

> Rank `r` owns layers `[a_r, b_r)` **whole** — every dense tensor of those layers, all 512 of
> their experts, their KV/indexer/GDN state, and their router. `a_0 = 0`, `b_3 = 48`, and
> `b_r = a_{r+1}`. Nothing is exchanged per expert and nothing is all-reduced per layer; the only
> cross-rank traffic is the residual handoff at each boundary.

Default range for 48 layers over 4 ranks: **12 / 12 / 12 / 12**. The range is a function, not a
literal, so basalt's unbalanced shape stays expressible later (`§8`, step 7):

```zig
pub const LayerRange = struct { first: u32, count: u32 };
pub fn layersOf(rank: u32) LayerRange;   // the one spelling; report and walk both read it
```

Encoding, in `mem/placement.zig`:

- `DenseMode.layer_split = 3`, `fromCode(3)`, `label()`; update the two `std.meta.fields(...).len`
  asserts (`placement.zig` `fromCode`/`label`, and `abi/generated.zig:764` which pins codes 0/1/2).
- A new `Sharding.layer_local`: **whole on the rank that owns the layer, absent on the others.**
  That is the honest name — not `.replicated` (which today means "every rank holds it"), not
  `.tensor_parallel`. `effectiveSharding(role, .layer_split)` returns `.layer_local` for every
  device-resident role; `shardingFor(role)` (the design's TP=4 policy) is untouched.
- `CombineLayout.forMode(.layer_split)` → **`.slot`**. This is the whole point: the router runs on
  the layer's owner over the full 512-expert space, so a selected expert's product is addressed by
  its router slot exactly as in `replica`. The arena keeps the 10-row `moe_expert_out`
  (2,560-wide f32 × 10 rows/token) and **pays no `[512]`-row penalty** — the EP penalty
  `placement.zig`'s test measures as 502 rows × 2,560 × 4 B × tokens.
- Scope-aware sizing, one spelling each, with the existing whole-model functions kept for the
  replica path so nothing that is gated today moves:

| today | layer-split |
|---|---|
| `kvBytesPerRank(context)` (`:470`) | `kvBytesPerRankFor(context, range)` |
| `layerStateBytes(context)` (`:998`) | `layerStateBytesFor(context, range)` |
| `stateBytesPerRank(context, layout, chunk)` (`:1033`) | `stateBytesPerRankFor(..., range)` |
| `expertsBytesTotal() / rank_count` | `expertsBytesPerRankFor(mode)` = `range.count × 512 × stride` |

### 2.2 The walk (`weights/shard.zig`)

The walk is where "rank `r` owns layers `[a,b)`" becomes per-tensor bytes. Minimal change set:

1. **`walkRank` (:355)**: skip a layer the rank does not own, before `walkHyper`/`walkAttention`/
   `walkMoe`/`walkPle`:
   `if (mode == .layer_split and !placement.layersOf(rank).contains(layer.index)) continue;`
   Every existing per-layer emitter (`emitFull`) then stays exactly as it is — the tensors of an
   owned layer are whole on that rank, which is what `.layer_local` means.
2. **`walkGlobal` (:391)**: three decisions, and they are the only asymmetric ones in the design.
   - `embed_tokens` — unchanged, `.host_resident`, mapping on every rank; only rank 0 runs the
     gather, so the *walk* does not change and the *forward* skips it elsewhere.
   - `lm_head` — emitted on the **last stage only**, whole (`.layer_local`). It is 1.27 GB of bf16
     and its *compute* is negligible (`forwardHeadBand` writes a 66-row window), so splitting it
     four ways to save 950 MB of VRAM on three ranks is not worth an extra exchange in step 1.
     The vocab-split alternative is priced in §5.
   - `final_mixer` (`norm`, `mix_down`, `mix_up`) — last stage only: it consumes the residual that
     the last stage produces.
3. **`walkExperts` (:513)**: for `.layer_split` a rank owns **all 512** experts of its 12 layers,
   not 128 of every layer. So `per_rank = layer.experts.len` (512) and the slab address becomes
   `local_layer * 512 + expert`, with `local_layer = layer.index - a`. The slab *count* is
   unchanged — `12 × 512 = 48 × 128 = 6,144` — which is a pleasant coincidence worth leaning on:
   `placement.expert_slabs_per_rank` does not move, so nothing that sizes the tier moves; only the
   **mapping from slab address to (layer, expert)** moves.
4. **`buildSlabIndex` (:1163)**: takes `owners` and `first_expert`; a layer split needs
   **`first_layer`** and a layer count so the index is 12 × 512 rather than 48 × 512, and
   `SlabIndex` grows those two fields. `loaded.zig`'s `tierAddress(layer, expert, owners)` (:3707)
   becomes `tierAddress(local_layer, expert, 512)`; `slabLayer`/`slabExpertInShard` in
   `multi.zig:193/203` follow the same arithmetic.
5. **`expectedRankBytes` (:1234) / `checkCompleteness` (:1282) / `plan` (:1568)**: the "the four
   ranks are equal" assumption is now false by construction. Replace with
   `expectedRankBytesFor(subject, mode, range)` — the sum over the rank's own layers plus the
   global rows it was given — and keep the *completeness* check (every text tensor accounted for
   exactly once **across the four ranks**, not on each rank). `ShardError.rank_bytes_disagree`
   stays but its meaning changes to "a rank's bytes are not its range's expectation".

### 2.3 The report

Two prints change, and both are the operator's only window on whether the plan is what was asked
for. `shard.zig:1920 renderRank` gains, beside the existing lines:

```
  rank 0: vram … | arena … | 12 layers [0,12) of 48 | experts 6,144 = 12 layers x 512
```

and `render` (:1872) prints the mode it already crosses through `mode.label()`
(`"layer-split=4"`). `placement.zig:1610 render` prints, per rank, the owned range and the fact
that KV is `range`-scaled. **Both must say the range in the same words**, because the failure mode
this design is most exposed to is a plan that loads 12 layers and a forward that walks 48.

### 2.4 The expert tier: 17.01 GB per rank against a 16.4 GB card

The arithmetic, from the checkpoint's own slab, not from a table:

| quantity | value | source |
|---|---:|---|
| slab image on disk | 2,764,8xx B | `shard.slabImageBytes` (12 records) |
| slab **stride** in an arena | **2,768,896 B** | `placement.slabStrideBytes`; confirmed by the load print `pinned 22,151,168 B` = 8 × 2,768,896 |
| slabs one rank owns | **6,144** = 12 layers × 512 | §2.2 |
| **expert bytes per rank** | **17,012,576,256 B = 17.01 GB** | 6,144 × 2,768,896 |
| per token, one 16,384-token chunk | **1.038 MB/token** | 17.01 GB / 16,384 |
| link time, one rank, own x4 | **165 µs/token** at 6.3 GB/s<br>**145** at 7.14<br>**125** at 8.33 | measured rates: 6.32 GB/s achieved fetch (`/tmp/wall-p3-audit16k.log`), 7.14 GB/s peer copy (`/tmp/laneSpike/FINDINGS.md`), 8.33 GB/s engine copies (PLAN-four-cards 0.1) |

For comparison, today one rank reads **17,823 slabs = 49.35 GB = 3.01 MB/token** over its single
link: **478 µs/token of span**, measured 0.5 ms, 76 % overlapped, 100 µs exposed
(`CAMPAIGN-basalt.md`, 16k fetch audit). So the layer-split's central wire claim is: **one link
carrying 3.01 MB/token becomes four links carrying 1.04 MB/token each**, i.e. the span falls ~4×
and the whole machine's aggregate goes from 3.01 to 4.15 MB/token — it *rises* 38 % in aggregate
while the per-link span falls 4×. That is only a win if four disjoint x4 links really deliver
4 × 6.3 GB/s. **That is the one measurement this design rests on and nobody has taken** (§7, M1).

**Does anything have to be evicted?** Yes, and it is not optional: 17.01 GB of experts per rank
against a 16,514,613,248 B measured free (`shard plan: rank 0 vram 16514613248 B`) minus the
non-expert resident set. With the arena at a 4,096-token micro-batch (2.93 GB), the dense path of
12 layers (~1.4 GB, `NOT VERIFIED` — needs the load print), the layer state (154 MB at a 16k
context) and the workspace + modules (113 MB), a rank has **~12.0 GB for experts = 4,339 slabs =
71 % of its shard**; **1,805 slabs = 5.00 GB per rank must live outside VRAM**. Across four ranks
that is **20 GB**, which fits the box's 60 GB of DDR4 — and it is exactly the campaign's Phase 2
shape (pinned-RAM expert tier) rather than the present one (assemble each cold slab out of the
checkpoint mapping at fetch time).

The distinction matters more than it looks, because the **current** cold path costs three DDR4
touches per byte: a read from the page cache, a write into the pinned bounce
(`loaded.fillTierSlab` → `assembleSlabFromIndex`), and the copy engine's DMA read of that bounce.
Today that is 49.35 × 3 = 148 GB/chunk = 9.03 MB/token ≈ **226 µs/token of DDR4 time at 40 GB/s**,
against a measured `host assembly 0.2 ms` of the fetch span — the model reproduces the measurement
to 12 %, which is why it is trusted below. A pinned cache read **in place** (Phase 0.1: 6.68 GB/s,
0.91–0.93× of a copy, i.e. the same link) removes two of the three touches and the whole assembly
term with them.

**So: `mem/placement.zig` must express the tier as "this rank's 6,144 slabs, as many hot as VRAM
holds, the rest in DRAM read zero-copy", and `loaded.openTier` must be able to serve the cold set
from a pinned cache rather than from the mapping. The layer-split's pipelined form depends on
that; its serial form does not.**

---

## 3. The forward

### 3.1 Where the layer loop lives

`core/src/model/exec.zig`:

```
forward (2469)
  loadEmbedding / loadEmbeddingLoaded        (rank 0 only under a layer split)
  forwardLayers (2542)
    forwardLayerWalk (2558)                  <-- the loop: state.scope.first .. first+count
      forwardLayer (2837)  x count
        runPle                   (only the layer whose plan has_ple; layer index 1 today)
        hyperMix(.attn)  ->  gdnBlock | attentionBlock  ->  inject(.attn)
        hyperMix(.mlp)   ->  moeBlockLoaded          ->  inject(.mlp)
    forwardMixer (3348)                      <-- last stage only
  forwardHead (3391)                         <-- last stage only
```

The loop is **already** a scope walk. The change is therefore small in principle and consists of:

1. `forwardLayers` gains a stage predicate: run `forwardMixer` only when
   `range.last == placement.layer_count - 1`; `forward` / `runForwardIds` gains the same for
   `forwardHead`.
2. `loadEmbeddingLoaded` runs only on the stage that owns layer 0 (the embedding row is the
   residual's initial value).
3. A new per-rank entry — `Model.runLayerRange(ids, tokens, past)` — that does the position
   upload, the finiteness bookkeeping and `forwardLayerWalk` over the scope, and **nothing else**.
   `forwardLayerWalk` already takes `(ids, tokens, past)`, so this is a wrapper, not a rewrite.
4. The residual is the only thing that crosses. Everything else a layer needs (its weights, its
   KV, its indexer, its GDN state, its router, its expert tier) is on the owner.

### 3.2 The handoff

Mechanism: **device-to-device peer copy over P2P**, one sender→receiver flow per boundary, which is
the primitive the operator has confirmed and which the tree already has in two forms:

- `hw/cuda_context.zig:452 copy_peer` = `cuMemcpyPeerAsync(dst, dst_ctx, src, src_ctx, bytes,
  stream)`; used today by `multi.gatherSlices` (3913) and `multi.gatherExperts` (4053).
- Ordering: the fixture's `reachBoundary` (3900) is `stream.synchronize()` + a host `Barrier`. That
  is correct and is what **step 2 should use**. Step 3 (pipelining) needs the copy to be issued
  *before* the receiver's stage is free, so it needs a cross-device
  `Stream.wait_event` (`cuda_context.zig:354`, `cuStreamWaitEvent`): sender records an event after
  its layer's last write, receiver's comms stream waits that event, `copy_peer`, receiver's compute
  stream waits the copy's event. `cuStreamWaitEvent` across two contexts with peer access enabled
  is the documented behaviour but **NOT VERIFIED in this tree** — §7, M2.

**What crosses, and how big it is at a 16,384-token chunk** (all sizes exact from the shapes in
`state.zig` and `fixtures.RefConfig`; `hidden 2,560`, `hc_count 4` → `hyper_size 10,240`):

| buffer (`model/state.zig`) | shape | bytes at 16,384 | crosses a boundary? |
|---|---|---:|---|
| **`hyper`** f32 `[tokens, 10,240]` | the 4-stream residual | **671,088,640 (640 MiB)** | **yes — this is the handoff** |
| `stream_in` / `stream_out` f32 `[tokens, 2,560]` | per-layer block I/O | 167,772,160 (160 MiB) each | no — layer-local scratch |
| `stream_bf16` bf16 `[tokens, 2,560]` | per-layer block I/O | 83,886,080 (80 MiB) | no — layer-local scratch |
| `mixed` f32 `[tokens, 2,560]` | the final mixer's output | 167,772,160 (160 MiB) | no — final stage only |
| `injection` f32 `[tokens, 4]` | hyper gate weights | 262,144 | no |
| `positions` i32 `[tokens]` | absolute positions | 65,536 | **no — recomputed per rank from `past`** |
| route data (`moe_indices`, `moe_weights`, `moe_slots`) | `[tokens, top_k]` | 655,360 each | **no — each rank routes its own layers** |
| KV / indexer / GDN state | per owned layer | §4 | **no — never crosses** |
| PLE rows / `id_stream` | per token | host-side | **no — only the PLE layer's owner (rank 0)** |

**Correcting the brief's 42 MB.** A hidden-wide bf16 plane at 16,384 tokens is **83,886,080 B
(80 MiB)**; 42 MB is a hidden-wide *fp8* plane (41.9 MB). Neither is the boundary payload: the
residual is four hidden-wide streams, so the handoff is **640 MiB in f32** per boundary. (bf16 would
halve it to 320 MiB and change activation numerics from the second layer onward, which is a KLD arm
worth 8.6 µs/token — **not worth paying**: keep f32.)

### 3.3 What the hops cost

- **Three stage boundaries** per chunk (`p − 1 = 3`): 12/12/12/12.
- **Per forward:** 3 × 640 MiB = **1.93 GB** = 16,384 tokens × 3 × 10,240 × 4 B. At the measured
  peer-copy 7.14 GB/s that is **270 ms per 16k chunk = 16.5 µs/token**, 1.2 % of a 1,359 µs wall.
- **Hop events:** `3 × m` per chunk — **12 at `m = 4`**, which is where the brief's "12 hops per
  forward" comes from. Each carries `chunk/m` tokens: 160 MiB at `m = 4`, 23.5 ms on the link,
  against a stage of 1.32 s (1.8 %). Plus ~5 µs of copy latency per event (measured,
  `/tmp/laneSpike/FINDINGS.md`), 60 µs per chunk at `m = 4`, negligible.
- **The hops are the one part of this design whose rate is already measured point-to-point.** They
  do not need the four-way aggregate figure, because at any instant at most one boundary flow per
  pipeline edge is in flight.

The conclusion is worth stating plainly because it is the opposite of the intuition the brief
carries: **the handoff is not the problem.** 640 MiB per boundary is 0.5 % of the per-token budget.
The problems are the pipeline bubble and the wire multiplication, in §6.

### 3.4 Where the four ranks are driven from

`multi.zig:3496 Forward.greedy` is the template: one `std.Thread` per rank, each with its own
primary context made current, a host `Barrier` for the boundaries, hooks that turn a peer copy into
a gathered activation. The loaded path has no equivalent and needs one:

- **`core/src/model/pipeline.zig` (new)**: holds `[4]*loaded.Model`, the ranges, per-boundary
  semaphores (not one global barrier — a pipeline needs r→r+1, not all-four), and the residual
  handoff buffers; `spawn` a thread per rank; each thread drives
  `model.runLayerRange` for micro-batch `i` while its neighbours run `i±1`.
- **C ABI**: `inferno_model_forward_layer_split(peers[4], ids, count, report)` — the whole
  four-rank forward as one call, so Rust stays a client and the four contexts' threads stay in Zig
  where the driver handles live. It mirrors `inferno_model_connect_loaded`'s peer-array shape.
- **`host/src/load/pipeline.rs`**: `LoadOptions::layer_split(context)` beside `replica`/
  `expert_parallel`; `perfbench` and `qualitygate` keep calling `replica`.
- **`exec.zig:94 route_lags` / the fetch attribution tables** (`multi.zig:1179`,
  `layer_fetch_rows = placement.layer_count`) are model-wide; with 12 layers per rank either keep
  them keyed by global layer index or shrink them with the range. Do not leave them sized for 48
  and indexed by a local index — that is a silent misattribution in the one instrument that
  decides whether the wire is hidden.

---

## 4. State ownership

**Rule: per-layer state lives on the rank that owns the layer, and nowhere else.** That is already
expressible: `state.zig:202 Scope` + `initScoped` + `hasLayer`, and `forwardLayer` refuses a layer
outside the scope with `error.LayerNotCached` rather than reading unallocated bytes.

`state.zig` carves, in `initScoped` → `allocateForwardBuffers` / `allocateRope` /
`allocateLayers` (`:1179`) → `allocateLayer` (`:1201`):

| state | function | per layer | replicated today | layer-split (3 of 12 owned) |
|---|---|---:|---:|---:|
| KV, bf16, `[arena, 2 heads × 256]` | `attentionKeyBytes` ×2 (`key`,`value`) | 2 × ctx × 1,024 B | 12 layers = 24,576 B/token | **3 layers = 6,144 B/token** |
| indexer keys + pooled | `indexerKeyBytes`, `indexerPooledBytes` | ctx × 128 × 2 + (ctx/4) × 128 × 2 = 320 B/token | 3,840 B/token | **960 B/token** |
| GDN conv ring | `gdnConvBytes` | 122,880 B, **per sequence** | 36 layers = 4.42 MB | **9 layers = 1.11 MB** |
| GDN recurrent | `gdnRecurrentBytes` | 3,145,728 B, **per sequence** | 36 layers = 113.2 MB | **9 layers = 28.3 MB** |
| mRoPE cos/sin | `ropeBytesPerRank` | ctx × 64 × 4 × 2 | **134.2 MB at 262k, every rank** | **unchanged — every rank needs the whole table** |
| position grid | `ropePositionsBytesPerRank` | ctx × 4 | 1.05 MB | unchanged |
| forward arena | `forward_arena.plan(...)` | `chunk`-scaled | 9,930,055,680 B at 16k | **same 9.93 GB unless micro-batched** |

**What that does to the 9.4 GiB figure.** The campaign's "state 9.4 GiB at a 16k chunk" is exactly
the carve's state term — `state 10,119,094,272 B = 9.42 GiB` in the load print, against a reserved
total of `10,521,747,456 B` with KV's `402,653,184 B` beside it. Inside the state term, the
forward arena is `9,930,055,680 B` and the layer state + rope is the remaining `189,038,592 B`.
Divided four ways:

- KV: 402,653,184 → **100,663,296 B** per rank.
- layer state + rope: 189,038,592 → **47,259,648 B** per rank (the rope tables do *not* divide;
  this is a rounding, but the term is small at a 16k context).
- forward arena: **not divided by the layer split at all.** It is per-rank scratch for the tokens
  in flight, so it divides by the **micro-batch depth**: 9.93 GB at 16,384 tokens, **2.93 GB at
  4,096**, 1.77 GB at 2,048.

At a 262,144-token context the same terms become: KV 12 layers 6.44 GB → **1.61 GB per rank**;
indexer 1.007 GB → 252 MB; GDN 117.7 MB → 29.4 MB; rope 135 MB → unchanged 135 MB. So a rank's
layer state at full context is **~2.03 GB instead of ~7.70 GB**, which is I-042's ~3.65 GiB/rank
capacity argument arriving for free, without a separate layer-parallel-attention issue. **The
layer-split subsumes I-042.**

**Implementation note.** `state.zig:580 initScoped` asserts
`reserved.buffer.bytes == placement.kvBytesPerRank(context) + placement.stateBytesPerRank(...)`.
That assert is the design's guard against a reservation that lies, and it must **not** be deleted —
it must be re-pointed at the scope-aware spellings (`kvBytesPerRankFor(ctx, scope)`,
`stateBytesPerRankFor(...)`), so the reservation and the carve stay one arithmetic.

---

## 5. What must stay global, and where the host sits

| item | stays where | why, and what it costs |
|---|---|---|
| **PLE n-gram table** (51.2 GB, 128 shards) | the read-only mapping, on every rank; never device-resident (`loaded.zig:2464`, **"the table is mapped, never read"**) | only the rank owning the PLE layer (index 1 → **rank 0**) opens the block. `loaded.zig:2478 openPle` and its per-token scratch (184,320 B/token, allocated outside the arena by `kernels/ple.zig`'s `Block`) plus its conv ring are **not** needed on ranks 1-3: skip them and that rank's workspace term gets smaller. The mapping itself costs no VRAM on any rank. |
| **head / `lm_head`** | **last stage only**, whole (1.27 GB bf16), with `forwardHeadBand`/`rerunHeadBand`'s 66-row window unchanged | `gatherHead` (`loaded.zig:2285`) already exists if the vocabulary is split later. Splitting is a 950 MB VRAM saving on three ranks for a `mixed` broadcast: 3 copies × 167,772,160 B = 503 MB per chunk = 70 ms = **4.3 µs/token** at 7.14 GB/s — cheap, and *not in step 1*: the head runs once per chunk on a 66-row window, so its VRAM is the only thing at stake. Keep the head whole on rank 3 and, if rank 3's budget refuses, drop it to 11 layers and give rank 0 13. |
| **router + route readback + expert fetch planning** | **per rank, per owned layer** (`exec.zig:4256 loadedRouter`, `loaded.zig:2376 prepareExperts`, `multi.ExpertTier.prefetch`) | this is a genuine 4× on the host term: today `route_ids` is **48 copies, 215 ms host-blocked each, 10.343 s per 16k forward = 631 µs/token** (`CAMPAIGN-basalt.md`). Under a layer split each host thread waits on 12 layers instead of 48, and the four threads wait **concurrently**. Per rank: 12 × 215 ms = 2.58 s per chunk = **157 µs/token of host block, overlapped with the other three ranks' compute**. |
| **the host's position in the pipeline** | four host threads, one per rank, each issuing its own rank's work | the pipeline's throughput is the **slowest stage**, so the host block becomes the stage's floor if it is not overlapped: at `m = 4` a stage is 1.32 s of compute and the host's own readbacks for that stage are 12 × 54 ms = 645 ms (**49 % of the stage**). It fits, but with no room, and it is the reason the campaign re-ordered "get the host out of the route round-trip" ahead of the multi-rank phases: under a layer split that work divides by four, under TP4 it does not. |
| **expert fetch planning** | per rank, its own tier (6,144 slabs) | no cross-rank fetch, no expert exchange, **no combine** — `CombineLayout.slot` holds. |
| kernel modules, gemv/attention/gdn/moe kernel sets | every rank, identical | `module_reserve.measure` 25,165,824 B per rank; unchanged. |

---

## 6. The expected wall

Everything below is `µs/token` of the 16,384-token chunk, from the measured composition of the
current wall plus the derivations named in each column. The measured starting point
(`CAMPAIGN-basalt.md`): **kernels 1,284.6** (of which the expert family is 195 after the tile lane),
**exposed fetch 100**, **host/assembly 134.8**, total **1,519.4 = 658 t/s**.

Model, stated so it can be attacked line by line:

- **work** = `1,284.6 / p`, `p = 4` → 321.15 µs/token per rank.
- **pipeline** = `(m + p − 1) / m` stages → `kernels = 321.15 × (m+3)/m`; the **bubble** is
  `321.15 × 3/m`.
- **cold bytes per rank per chunk** = `m × 12 × 512 × 2,768,896 × (1 − hot/6,144)`, with `hot` from
  the arena the micro-batch leaves.
- **span** = cold bytes / 6.3 GB/s / 16,384 tokens.
- **exposed fetch** scales as `100 × span/478.1` (today's span at 6.3 GB/s is 478 µs/token for
  49.35 GB).
- **host/assembly** scales as `134.8 × (cold bytes per rank / 49.35 GB)` — one rank's assembly in
  parallel with its peers.
- **handoff** = 16.5 µs/token (3 × 640 MiB at 7.14 GB/s) plus 12 copy latencies of ~5 µs per
  chunk (0.004 µs/token — negligible).
- **arena** = `601,923,584 + 569,344 × tokens` (the forward arena's own saturating plan, from the
  load print), resident budget 16,514,613,248 B free, minus 1.4 GB dense (**NOT VERIFIED**), 154 MB
  layer state, 113 MB workspace+modules.

| arm | micro-batch | arena | hot slabs | cold GB/rank | span | **kernels** (work + bubble) | exposed | host | handoff | **wall** | **t/s** | wire/stage | DDR4 util. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **today, replica, measured** | 16,384 | 9.93 GB | 15 | 49.35 | 478 | **1,284.6** | 100 | 134.8 | — | **1,519.4** | **658** | — | 16 % |
| **`m=1` serial split** | 16,384 | 9.93 GB | 1,812 | 12.0 | 116 | **1,284.6** + 0 | 24 | 33 | 16.5 | **1,358** | **736** | 36 % | 16 % |
| `m=2` | 8,192 | 5.27 GB | 3,497 | 14.7 | 142 | 321 + 482 | 30 | 40 | 16.5 | 890 | 1,124 | 44 % | 30 % |
| **`m=4` recommended** | 4,096 | 2.93 GB | 4,339 | 20.0 | 194 | 321 + 241 | 41 | 55 | 16.5 | **674** | **1,483** | **60 %** | **54 %** |
| `m=6` | 2,730 | 2.16 GB | 4,620 | 25.3 | 245 | 321 + 161 | 51 | 69 | 16.5 | 619 | 1,614 | 76 % | 75 % |
| `m=8` | 2,048 | 1.77 GB | 4,760 | 30.7 | 297 | 321 + 120 | 62 | 84 | 16.5 | 605 | 1,654 | **92 %** | **93 %** |

Read the last two columns before the `t/s`. **The wire and the DDR4 bounce path both climb linearly
in `m` while the stage compute is fixed, so the frontier ends at `m ≈ 6`**: at `m = 8` the wire is
92 % of the stage and the DDR4 three-touch path is at 93 % of the wall, which is to say the pipeline
is no longer compute-bound and the model that produced the row has stopped being valid. **Do not
run `m ≥ 8` for a wall number**; if that arm is wanted, it needs the pinned in-place tier first.

**Stated separately, as asked:**

- **Pipeline bubble:** 241 µs/token at `m = 4` (36 % of the wall), 161 at `m = 6`, 120 at `m = 8`.
  It is the largest single new cost in the design and it is *not* removable by engineering — only by
  depth, and depth is capped by the wire.
- **Handoff:** 16.5 µs/token of transfer plus < 0.01 µs/token of copy latency at `m = 4`.
  **1.2 % of the wall.**

**Pessimistic case** — the residency gain does not materialise (the hot set stays at what a
16k arena leaves, 15 slabs — i.e. the pinned in-place tier does not land and the arena is not
micro-batched for the hot set): at `m = 4`, cold 67.9 GB/rank, span 658, exposed 138, host 185,
kernels 562, handoff 16.5 → **902 µs/token = 1,108 t/s**. That is still 1.7× today and roughly
level with TP4's ~1,100 — but it is a different product from the 1,483 row, and the difference is
entirely the expert residency.

**Why this beats TP4 even though both are 4-way.** TP4 divides 817 of 1,519 µs/token (54 %) and
leaves the expert family, the indexer/GEMV remainder, the wire and the host where they are:
`~1,100 t/s` per the brief, and even with the expert families free it lands ~1,675. The layer-split
divides **all 1,519 µs/token** at the price of a bubble. On these numbers the ranking is
**layer-split+residency (~1,480) > TP4 (~1,100) > layer-split serial (736)** — but TP4 and the
layer-split are not additive and cannot both be bought with four cards.

**What it takes to reach 2,298.** `435 µs/token` needs, e.g., `m = 4` **and** the kernel term
halved by the kernel-efficiency work already registered (hyper 243 → ~120, GDN 169 → ~60,
attention 182 → ~110, dense 195 → ~60): `321/2 + 241/2 = 281` + exposed 41 + host 55 + hop 17 =
**394 µs/token = 2,538 t/s**. Either lever alone is short. That is the campaign's real conclusion
and it should be written into the next plan rather than discovered at the end of it.

---

## 7. What is NOT VERIFIED, and the measurement that settles it

| # | assumption | why it matters | how to settle it |
|---|---|---|---|
| **M1** | four disjoint host→device flows deliver ~4 × 6.3 GB/s aggregate | the whole wire claim: today's 3.01 MB/token on one link becomes 1.04 MB/token on each of four. If the bifurcated x16 upstream caps the aggregate at ~6.3 GB/s, the layer-split's wire *quadruples* and the design is dead | `/tmp/laneSpike/spike` `runFabric` — four concurrent disjoint peer flows and four concurrent H2D transfers, each against the same transfer alone. Written, `zig ast-check`ed, **never run**. Two seconds of box time |
| **M2** | `cuStreamWaitEvent` across two contexts with peer access is a legal cross-device wait here | step 3's overlap; step 2 does not need it | a 20-line test in the gate: record on rank 0's stream, wait on rank 1's, copy, verify |
| **M3** | per-rank dense (non-expert) bytes at 12 layers ≈ 1.4 GB | sets the hot-set size, i.e. every number in §6 | the load print already has it: `state_offset − hot_bytes` per rank under `LoadOptions::layer_split` |
| **M4** | experts hit per layer per 4,096-token micro-batch on **real** text is 512 | the §6 table **assumes 512**, which is the conservative reading (306 was measured on the 8-distinct-token synthetic; real text should saturate, and a *lower* hit count would make the wire cheaper and the `m = 4` row better). So this measurement can only move the estimate up, not down — but if it comes back materially *above* the model's assumption of full coverage the table is wrong in the other direction | `INFERNO_PHASE_AUDIT=1` on `.agents/perf/ids-16384-varied.txt` (9,389 distinct tokens) at a 4,096 chunk, and a real-text corpus when one exists |
| **M5** | the pinned in-place expert cache (campaign Phase 2) lands, and 20 GB of pinned DRAM is available across four ranks | the difference between 1,483 and 1,108 | Phase 2's own gate; §2.4 has the byte count |
| **M6** | basalt's 435 µs/token is layer-split at `9,21,35` with resident experts | the whole premise of the campaign; no measurement of their internals exists on this box | not measurable here. Treat their config as reported, not verified |
| **M7** | micro-batching does not change the scored logits | the NVFP4 router is discontinuous, and `plan.md` §7i records that chunked prefill is **bit-exact in the state carry but not in the logits** (1 chunk vs 2×32 at 64 ids moved logits by 1.109). A pipeline walks the chunk as `m` micro-batches, so **the equivalence is not free and must be measured, not assumed** | a 100-chunk KLD arm at the chosen micro-batch width, against `flashnext-bf16-base.kld`, bar **0.05546 at T=512** (the T=512 instrument sits 0.00022 above T=66) |

---

## 8. The step list

Each step names the smallest change, the number that proves it, and the gate. Steps 1-2 are pure
machinery and should be taken even if step 3 is later abandoned: they are also what I-042 wants.

### Step 1 — placement and ownership only (no forward change, no wall claim)

`mem/placement.zig`: `DenseMode.layer_split` (code 3), `Sharding.layer_local`, `LayerRange` +
`layersOf`, the four scope-aware sizing functions, `CombineLayout.forMode(.layer_split) = .slot`,
and the ABI code table (`abi/manifest.zig`, `abi/generated.zig`, `host/src/load/ffi.rs`).
`weights/shard.zig`: the walk filter, `walkGlobal`'s last-stage rule, `walkExperts` at 512/layer,
`buildSlabIndex`'s `first_layer`, the per-range `expectedRankBytesFor`/completeness check, and the
report lines. `host/src/load/pipeline.rs`: `LoadOptions::layer_split`.

**Gate:** `tools/gate.sh` green (`tier FULL`). New unit tests: the four ranges tile `[0,48)`; a
rank's KV/state equals the sum over its own layers (the `state.zig` carve assert must pass with a
scoped reservation); the slab address space is 12 × 512 and `tierAddress` round-trips. **No KLD
owed — no arithmetic changes.** The load may still refuse to run a forward on this mode; say so.

**Proves:** the plan prints 12/12/12/12, 6,144 slabs and 17.01 GB of experts per rank, and a
deliberately wrong range is refused rather than served.

### Step 2 — the serial handoff (`m = 1`) — **the first step with a wall number**

`core/src/model/pipeline.zig`: four threads, one per rank, each driving
`Model.runLayerRange`; `reachBoundary` (synchronize + barrier) and `copy_peer` of
`state.hyper` at the three boundaries, modelled on `multi.zig:3490-4170`. `exec.zig`: the mixer and
head predicates. `loaded.zig`: scope `openForward`'s layer loop to the owned range, skip `openPle`
on ranks that do not own the PLE layer, `openTier` at `owners = 512` with `first_layer`, and the
new C ABI call.

**Gate:** (a) 4-rank logits **bit-identical** to the `.replica` path on a fixed 256-id prompt — a
*diagnostic*, never an architecture gate (`plan.md` §7e); (b) the real-checkpoint suite
(`tools/real_checkpoint_gate.py`, which runs every `host/tests/real_*.rs` — so a new
`real_layer_split.rs` is picked up automatically) green, `real_layers` and `real_decode`
included; (c) `qualitygate --chunks 100 --kld-t 512` ≤ **0.05546**; (d) the wall.

**Expected: 736 t/s (1,358 µs/token) against today's 658. If it comes in under 700, stop and
report — the wire model in §6 is wrong and step 3's arithmetic goes with it.**

### Step 3 — the pipeline (`m = 4`, 4,096-token micro-batches)

Cross-device `wait_event` at each boundary (M2), the per-boundary semaphores instead of the global
barrier, and the `m`-way chunk walk in `pipeline.zig`; the plan's chunk becomes 4,096
(`INFERNO_CHUNK_TOKENS=4096` pins it for the arm).

**Gate:** the KLD arm of M7 at the micro-batch width (the router is discontinuous — this arm is
owed, not optional); a determinism test (the same chunk twice → identical logits); the wall at
equal tokens (per token, never per chunk — a chunked forward's wall is not comparable per chunk).

**Expected: ~1,483 t/s.** Pessimistic: 1,108.

### Step 4 — residency from the arena the micro-batch freed

Raise the hot set from `policyHotSlabs`' quarter-route rule to what the shrunken arena actually
allows (4,339 slabs at `m = 4`), and — if the campaign's Phase 2 has landed — serve the remaining
1,805 slabs from a **pinned cache read in place** instead of the mapping (removes two of the three
DDR4 touches per cold byte, §2.4). A statistics-driven hot set (I-021) is *not* required for the
first cut: `openTier`'s admission loop makes the hot set a static prefix, which under a layer split
is the **first 8.5 of the rank's 12 layers whole** — actually useful, unlike today's 15 slabs of
layer 0.

**Gate:** `INFERNO_FETCH_AUDIT=1` (span, exposed, assembly per rank), the wall, KLD neutral
(residency changes no arithmetic — if KLD moves, something else moved).

**Expected: ~1,480 → ~1,600 with the in-place tier.**

### Step 5 — the host out of the route round-trip

The 631 µs/token readback, now divided by four and overlapped across four host threads, but still
49 % of a stage. Device-side route consumption / one-layer-ahead readback (`exec.route_lags` is the
existing scaffold), or the grouped pointer tables the MoE path already has.

**Gate:** the audit's host-block per rank; the wall.

### Step 6 — kernel efficiency, on the four families

`hyper 243 → ~120`, `gdn 169 → ~60`, `attention 182 → ~110`, `dense 195 → ~60`. This is the
existing Phase 5 table and it is **the only arithmetic that reaches 2,298** (§6).

**Gate:** each family's own oracle, then the wall, then KLD for anything that changes an activation
operand.

### Step 7 — only if steps 4-6 show the last stage as the bottleneck: the unbalanced split

`9 / 12 / 14 / 13` (basalt's shape), which needs `layersOf` to be a table rather than a division.
Not before — an unbalanced split costs bubble on the slowest stage.

### The `.replica` path

`.replica` **stays the default in every binary** until the new one wins on measurement:

- `LoadOptions::new` keeps `DenseMode::TensorParallel`, `replica()`/`expert_parallel()` unchanged;
  add `layer_split()` beside them. `perfbench`, `qualitygate`, `inferno-generate` keep calling
  `.replica` until step 3's wall beats 650 t/s **and** its KLD is inside the bar; a binary switches
  by a flag (`--dense-mode layer-split`), never by a default flip in the same commit as the code.
- `DenseMode.fromCode` keeps answering `null` for an unknown code — an old client must be refused,
  not defaulted. The ABI conformance suite (`host/tests/abi_conformance.rs`,
  `load_conformance.rs`) gains code 3 and keeps codes 0-2 where they were.
- **The gate for deleting anything from `.replica` is that the layer-split arm has been the default
  and green for a full campaign phase.** Nothing in this design should remove `.replica`; it is the
  oracle the handoff is compared against.

---

## 9. Risks, in the order they would bite

1. **M1 (four-way host↔device aggregate) is unmeasured and the whole wire claim depends on it.**
   Two seconds of box time settles it. Run it before step 2, not after step 3.
2. **The `m` frontier is narrow and its top end is invalid.** `m = 4-6` is where the bubble saving
   still beats the wire multiplication; at `m = 8` the wire is 92 % of the stage and the DDR4
   three-touch path is at 93 % of the wall, so that row is the *edge* of the model's validity, not
   a target. The depth is capped by the wire, which is capped by M1.
3. **The hot set must be a *usable* set.** A static prefix happens to be the first 8.5 layers,
   which is fine; a policy that scatters slabs would not be. This is why the `hot_share_divisor`
   rule must not be reused unchanged.
4. **Micro-batching changes the scored logits** (M7). It is measurable and it is a gate, but it is
   the one place where a pipeline can quietly become a different model.
5. **Two host-block waits per layer over four threads** (49 % of a stage at `m = 4`) means a slow
   route readback on *one* rank stalls the whole pipeline, not just that rank. Step 5 is not
   optional if step 3 is kept.
6. **The layer-split makes `shard.zig`'s "all four ranks are equal" assumption false**, and that
   assumption is currently an `assert` in `plan` and a `ShardError`. Relaxing it is the change most
   likely to hide a real defect: keep a cross-rank completeness check (every text tensor exactly
   once across the four) rather than deleting the check.

---

## 10. One-page summary

- The layer-split is the only 4-way split that divides the wire and the host term along with the
  compute, and it needs **no combine**: each rank routes its own layers over the full 512 experts,
  so `CombineLayout.slot` (10 rows) still holds.
- It is **not** a 4×: a single-chunk split is 736 t/s (+12 %); a 4-stage pipeline at depth 4 is
  2.29× on the kernel term, and depth multiplies the expert wire unless the smaller arena's VRAM
  goes to a resident expert set.
- Expected **~1,480 t/s at `m = 4`**, ~1,610 at `m = 6`, **1,108 pessimistic**; the bubble alone is
  241 µs/token and the handoff is 16.5 µs/token.
- 2,298 needs this **plus** the kernel-efficiency halving; neither lever alone gets there.
- First step with a number: the serial four-rank split with a 640 MiB residual handoff.
