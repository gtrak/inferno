# Sequence parallelism for the 12 indexed layers: counted, and it cannot pay

Lane, 2026-12-12. **No GPU, no arms, no code.** Every constant below is read out of the tree and
cited; every derived number is arithmetic on those constants. Where a number is not knowable from the
tree or a recorded measurement it is marked **UNKNOWN** with the measurement that would supply it.

**The answer, in one line: a token split of the 12 indexed layers buys `0 ms` per chunk and costs
`1.12-1.64 s` per 8,192-token chunk (6.9-10.2 % of the wall), because per-rank attention work is
invariant under a repartition of `(layers × tokens)` and the one thing the split adds - a per-layer
combine - is priced by the 4.05 GB/s P2P rate.**

That is not a story about a weak idea. It is the arithmetic that `AGENTS.md` §25 and §26 ask for
before the mechanism is judged, and it says the mechanism's *premise* is void here: it is offered as a
way to divide attention, and per-rank attention is already divided to exactly 1/4 by the layer split,
with no bytes on the link inside a layer.

---

## 0. The shape, and the frame

| constant | value | source |
|---|---:|---|
| context | 262,144 | `core/src/model/config_bridge.zig:261` (real config test) |
| text layers | 48 | `core/src/mem/placement.zig:57` |
| indexed (full-attention) layers | **12**, every 4th | `placement.zig:60`; `layer_types` in the checkpoint config (`full_attention_interval: 4`) |
| indexed layer indices | 3, 7, 11, … 47 | same; also `.agents/tasks/per-layer-cost.md` §1 `kind` column |
| `num_attention_heads` / `num_key_value_heads` / `head_dim` | 24 / 2 / 256 | `core/src/model/config_bridge.zig:258-260` |
| `kv_dim` | 512 | `core/src/mem/forward_arena.zig:404` |
| KV element bytes | 2 (bf16, as shipped) | `placement.zig:94-98` |
| KV bytes per token per layer (K+V) | **2,048 B** | `kvBytesPerLayerToken()`, `placement.zig:449-455` |
| QSA selection | **2,051 keys/row, at any context** | `indexer_selected_slots() = budget + ratio - 1`, `core/src/ref/fixtures.zig:381-385`, from `indexer_budget 2048` / `indexer_compress_ratio 4`; cap asserted `placement.zig:530-536` |
| indexed layers per rank today | 3 (`even` 12/12/12/12) | `per-layer-cost.md` §1 `rank` column |
| hyper-connection width | 10,240 | `forward_arena.zig:919`; `per-layer-cost.md` §4 (`hc_count 4 × hidden 2,560`) |
| chunk (campaign shape) | 16,384 tokens, walk 4,096 | `.agents/tasks/per-family-cost.md` header |
| per-card bf16 MMA ceiling | **55.73 TF** | `.agents/tasks/experiment-0-mma-family-rate.md:23` |
| HBM bandwidth | 448 GB/s | `.agents/tasks/compute-gap.md:110` |
| P2P bandwidth | **4.05 GB/s per rank** (16.46 aggregate) | `.agents/tasks/CAMPAIGN-basalt.md:800-812` |
| host RAM bandwidth | 6.68 GB/s per rank | same |

**The frame.** Every token of the chunk passes through every indexed layer exactly once, so
**rows per indexed layer per chunk = 16,384** by construction, and per rank the row-pass count is
`layers × rows`:

| | today (layer-parallel) | token-split |
|---|---:|---:|
| indexed layers a rank runs | 3 | 12 |
| query rows per layer | 16,384 | 4,096 |
| **row-passes per rank per chunk** | **49,152** | **49,152** |

That row is the whole document. Everything below is the consequence of it being equal.

*Reconciliation note, because two quoted figures differ by a factor of 2.* `compute-gap.md:62-76`
prices an indexed layer at **412.9 GFLOP** and **7.41 ms** of roofline, from **8,192 query rows**
(12,288 CTAs = 24 heads × 512 m-tiles, `compute-gap.md:102`), where one row-pass here is **16,384**
rows at the campaign's 16,384-token chunk. So `compute-gap`'s per-layer ratios are at half this
frame: read them as 10.6× its roofline rather than 21.2×, and 5.2 TF achieved rather than 2.63 TF.
Nothing in this document's verdict depends on which frame is right, because every comparison is
between two partitions of the *same* frame.

---

## 1. KV bytes per rank per chunk

The requested formula, evaluated from the code constants:

```
context × kv_heads × head_dim × 2 B × 2 (K and V) × layers_owned
= 262,144 × 2,048 B × layers_owned
```

| | today | token-split | basis |
|---|---:|---:|---|
| KV bytes per indexed layer at 262 k | 536,870,912 B (512 MiB) | 134,217,728 B (128 MiB) | `attentionLayerKvBytes()`, `placement.zig:540-547` |
| layers owned | 3 | 12 | §0 |
| **KV per rank** | **1,610,612,736 B (1.50 GiB)** | **1,610,612,736 B (1.50 GiB)** | `kvBytesPerRankFor()`, `placement.zig:1610-1617` |
| fleet total | 6,442,450,944 B (6.00 GiB) | 6,442,450,944 B (6.00 GiB) | `kvBytesPerRank()`, `placement.zig:508-515`, pinned by test at `placement.zig:3396` |

**The ÷4 for the KV read is exactly cancelled by the ×4 in layers owned.** `layers × tokens` is the
conserved product: 3 × 262,144 = 12 × 65,536. So the split is **neutral on KV capacity**, per rank and
per fleet. It cannot free a byte, and it cannot buy the +4.5 GiB/rank that variant A of §5 needs. The
bytes the split *adds* are in §3, and they are **2,237-3,281 ms per chunk against a compulsory KV read
that costs 21.4 ms of HBM time** — the combine is 100-150× the thing it is supposed to save.

`core/src/model/state.zig:666-694` (the carve's own reservation check) already sizes each rank's KV by
the indexed layers *it owns*, so the layer split is already sharding KV by layer; the arena is not
replicated. (The `render` header still prints "kv bf16 replicated, attention replicated"
(`placement.zig:2719`) — that string is about the **weights** block being paid for four times, which
`weightsBytesAcrossRanks` documents at `placement.zig:413-416`.)

### The arena is not the read: QSA caps the window at 2,051 keys/row

`qsa_budget_keys = 2_048` is documented as "how many keys one query attends to, **at any context**"
(`placement.zig:117`) and `kvTailBytesPerToken()` asserts it (`placement.zig:530-536`). So the bytes
attention actually moves per chunk are set by the selection, not by the 262 k arena. Counting the
per-32-row union read once (`prefill_mma_rows = 32`, `core/src/kernels/attention.zig:100`; union mean
3,043 slots, `compute-gap.md:102`):

| per rank per 16,384-token chunk | today | token-split |
|---|---:|---:|
| batch-layers (`rows/32 × layers`) | 512 × 3 = **1,536** | 128 × 12 = **1,536** |
| compulsory KV read (union × 512 dims × 2 B × 2, union mean 3,043) | 6,232,064 B × 1,536 = **9.57 GB** | **9.57 GB** |
| issued KV read (each CTA-tile re-reads the slice, 24× compulsory — counted at `compute-gap.md:108-121`) | **227 GB** | **227 GB** |

Equal again, and for the same reason: the unit of dedup is a batch of 32 rows **within one launch**, and
`rows × layers` is invariant. A narrower launch does not improve the union, because the union is per
batch and the batches are counted the same either way.

---

## 2. Attention FLOPs and the two rooflines

FLOPs = `2 (mul+add) × rows × sel × head_dim × heads × 2 (QK and PV)`, with `sel = 2,051`:

```
per row-pass    50,405,376 FLOP
per rank, chunk 2.4775 TFLOP   (49,152 row-passes)
per layer, chunk  825.84 GFLOP
```

| per rank per 16,384-token chunk | today | token-split | basis |
|---|---:|---:|---|
| FLOPs | 2.478 TF | **2.478 TF** | §0 row-passes |
| `t_compute` @ 55.73 TF | **44.5 ms** | **44.5 ms** | `experiment-0-mma-family-rate.md:23` |
| `t_memory`, compulsory 9.57 GB @ 448 GB/s | **21.4 ms** | 21.4 ms | `compute-gap.md:110` |
| `t_memory`, issued 227 GB @ 448 GB/s | **506 ms** | 506 ms | `compute-gap.md:108-121` |
| `t_memory`, issued 227 GB @ 2.5 TB/s (L2) | **90.7 ms** | 90.7 ms | `compute-gap.md:110` |
| **measured** | **1,552.2 ms** (rank 3) / **1,887.8 ms** (mean) / **2,224.4** (rank 2) | — | `per-family-cost.md` §2 |

**Which dominates, stated as three separate verdicts because the answer depends on the tier, and only
one of them is about compute:**

1. Against the **compulsory** figure (each selected key read once) compute dominates by 2.1× —
   44.5 ms of compute against 21.4 ms of memory.
2. Against the **issued** figure served from **HBM**, memory dominates by 11× (506 vs 44.5).
3. Against the **issued** figure served from **L2**, memory leads by 2× (90.7 vs 44.5) — and
   `compute-gap.md:385-396` settles that L2 is the right tier: 72 resident CTAs span 1.5 batches, so the
   live working set is 9.1 MB inside a 32 MB L2, and the launch is already batch-major
   (`grid(heads, row_blocks)`, `compute-gap.md:387-390`).

**So the floor is 90.7 ms of L2 traffic and 44.5 ms of MMA, and the measured family is 1,552-2,224 ms
— 17× the memory floor and 35× the compute floor.** Dividing either floor four ways divides 90.7 ms;
dividing the measured 1,552 ms four ways would require the work itself to shrink, and §0 says it does
not.

---

## 3. The communication the split adds

Per indexed layer, the partial attention output that has to be combined is
`tokens × heads × head_dim × 4 B`, and it must cross the link **once per layer**, 12 times a chunk.
A ring all-reduce moves `2(R-1)/R = 1.5 ×` the payload **per rank**.

| item | per layer | × 12 layers, per rank | @ 4.05 GB/s P2P | @ 6.68 GB/s host |
|---|---:|---:|---:|---:|
| f32 partial, 16,384 rows (384 MiB) | 402,653,184 B | **7.25 GB** | **1,790 ms** | **1,085 ms** |
| the same at 8,192 rows (the 232 k plateau chunk) | 201,326,592 B | 3.62 GB | 895 ms | 542 ms |
| residual replication, 16,384 rows × 10,240 × 4 B, all-gather 0.75× | 503,316,480 B | 6.04 GB | 1,491 ms | 904 ms |
| Q replication (only for the key-split variants), bf16, 0.75× | 150,994,944 B | 1.81 GB | 447 ms | 271 ms |

**Priced at 4.05 GB/s per rank, as rule 31 requires** (not the 16.46 aggregate, which is 0.61× of a
local read per rank because the bifurcated x16 is four x4s — `CAMPAIGN-basalt.md:806-812`).

Two structural addenda, both from this checkpoint rather than from the mechanism:

- **The residual cannot be gathered for free, and it cannot be gathered once.** `full_attention_interval`
  is 4, so **no two indexed layers are adjacent** (3, 7, 11 … 47). A sequence-parallel region therefore
  cannot be contiguous: the token shard must be re-materialised on the layer-parallel owner at *every*
  indexed layer, 12 crossings per chunk, at the ring's slice granularity
  (`core/src/model/state.zig:390-396`: the residual is `hyper_ring[slice % hop_depth]`, one slice,
  4,096 × 10,240 × 4 = 167,772,160 B). Only the variant that all-reduces over **all** rows (keys split,
  queries replicated) replicates the whole activation as a side effect and skips this; it pays the
  larger 1,790 ms above.
- **A reduce in bf16 halves it and is still 58 % of the family**: 895 ms per chunk (bf16 at 16,384
  rows) against 1,552 ms of attention on the wall rank. There is no cheaper combine — the payload is
  `rows × heads × head_dim`, and none of the three is negotiable.

---

## 4. The verdict

| | today | token-split | delta |
|---|---:|---:|---:|
| per-rank row-passes / chunk | 49,152 | 49,152 | **0** |
| attention compute floor, per rank | 44.5 ms | 44.5 ms | **0** |
| attention family, per rank | 1,620 / 2,155 / 2,224 / 1,552 ms | 1,888 ms each | **0 in total**; ±268/−267/−336/+336 by stage |
| KV per rank / fleet | 1.50 / 6.00 GiB | 1.50 / 6.00 GiB | **0** |
| compulsory KV read, per rank | 9.57 GB | 9.57 GB | **0** |
| added link traffic | — | reduce 1,790 ms + (Q 447 or residual 1,491 ms) | **+2,237 to +3,281 ms per 16,384-token chunk** |
| 16,384-token chunk wall (19,078.8 ms, ledger) | — | — | **+11.7 % to +17.2 %** |
| 8,192-token plateau chunk (16,092.3 ms, `long-prompt-curve.md:151`) | — | — | **+6.9 % to +10.2 %** |

**Answer to the question as asked: sequence parallelism for the 12 indexed layers reduces attention
time by 0 ms per chunk, net of the reduce it adds 1,118-3,281 ms per chunk depending on the frame and
the variant, and it is bounded by the interconnect.** The saving is not small, it is structurally
zero: the resource it divides is already divided to exactly 1/4 by the layer split, and layer
parallelism is the only partitioning in this engine that costs **no bytes inside a layer**.

**And the balance argument does not rescue it.** The one real thing a token split equalises is the
attention spread across stages (1,620 / 2,155 / 2,224 / 1,552 ms, 1.43×). Rank 2 — the stage that sets
the wall at 232 k — gains 336 ms of that, while the reduce adds 1,790 ms to every rank including
rank 2. Net on the wall stage: **+1,454 ms**. The stage imbalance worth attacking in this engine is
`moe` at 4.0× (539 / 604 / 2,152 / 1,594, `long-prompt-curve.md:173-175`), and it is exactly what
the indexed-layer split leaves untouched.

**The context for how much is even available:** attention is 11 % of the 232 k chunk, and 72.5 % of that
chunk is hop wait (`long-prompt-curve.md:166`). Even a *perfect* attention — 0 ms — returns 11 %.
This mechanism returns none of it and pays 7-10 % for the privilege.

---

## 5. Every axis proposed for sharding the indexed layers, and why each is refused

The prompt's premise — "each rank holds and reads 1/4 of the KV" — is true **per layer** and false
**per rank**, and the choice of *which axis* is split decides everything. All four partitioning axes are
priced below (A and A' are one axis with and without a remote gather); the last row is not a
partitioning change and is listed only because it is the one thing that moves the payload.

| variant | KV per rank | KV read per rank | combine | verdict |
|---|---:|---|---|---|
| **A** query split, KV prefix replicated | **6.0 GiB (+4.5)** | same | none | refused on VRAM: the load runs to 413 KB of headroom (`plan.md` I-017a) |
| **A'** query split, remote KV gather | 1.50 GiB | local 1/4 + **7.2 GB over P2P = 1,780 ms** | none | refused: same price as B for the same zero |
| **B** key split (true SP / ring) | 1.50 GiB | same | f32 all-reduce **1,790 ms** + Q replication 447 ms (+ residual if queries also split) | refused: 2.2-3.3 s for 0 ms |
| **C** head split, 24 q heads ÷ 4 = 6 each | **3.0 GiB (+1.5)** | **2× (19.1 GB)** | W_O all-reduce, bf16 `[rows × 2,560]` = **373 ms** (186 ms at the 8,192-row chunk) | refused: doubles KV read and +1.5 GiB for 0 ms |
| **D** fp8 KV *with* any of the above | 0.75 GiB | half | unchanged | this is I-020's precision lever, not a partitioning one; priced separately |

Variant C is the cheapest combine on the box (373 ms at the campaign chunk) and it is exactly **tensor
parallelism for attention** — the thing `placement.zig:89-90` already refuses with a reason: *"GQA key/value heads:
two, so their projection is replicated, not split."* With 24 query heads over 4 ranks, each rank gets
6 heads and the two kv heads are each read by two ranks; there is no 4-way split of a 2-head KV. So
the engine's attention is replicated on purpose, and C would buy 1.5 GiB of KV read for a 6-head
per-rank share that changes no arithmetic.

---

## 6. The honest risk: what would have to be true for this to pay

Three conditions, in order of how cheaply they can be settled.

1. **Per-rank attention work would have to fall.** It cannot under any
   `(layers, tokens)` repartition — this is arithmetic, not measurement, and it is the whole reason the
   verdict is negative. The only version of "it falls" that could be true is if `qsa_attn`'s cost per
   row rose with the **arena span** (a 512 MiB slice) rather than with rows × union, in which case a
   128 MiB quarter-arena could be cheaper per row. **This is measurable at zero cost**: the existing
   `INFERNO_LAYER_COST=1` audit prints `qsa_attn` per launch beside the union probe's p50, and a
   `--past-tokens` sweep with the union saturated separates arena span from union width with no new
   code. The evidence already in hand is against it: attention's context growth is 2.01×
   (`per-layer-cost.md:196`, `BACKLOG.md:279`) and is attributed to its **input** growing (the selection
   and the row gather), and the union is per 32-row batch, which the split does not change.
2. **The combine would have to be cheaper than the fraction of attention the split removes.** Even
   granting the hypothetical that per-rank attention falls to a quarter, the saving is
   `0.75 × 1,552 = 1,164 ms`, so the break-even payload at 4.05 GB/s is
   `1,164 ms × 4.05e9 / 1.5 = 3.14 GB` per rank per chunk. The payload is **7.25 GB — 2.3× over**, and
   it is 7.25 GB because it is f32 at `rows × heads × head_dim`, three quantities the model fixes.
   **Settled by arithmetic.** The measurement that would overturn it is a P2P rate above ~9.3 GB/s per
   rank, 2.3× the measured link and a platform change (`BACKLOG.md` item 12: gen 4, width 4 on every
   card).
3. **The residual would not have to be re-materialised at every indexed layer.** False by the
   checkpoint's own layout (`full_attention_interval = 4`, so the 12 indexed layers are isolated
   singletons), which makes 12 crossings per chunk mandatory unless *all* 48 layers go
   sequence-parallel — and full-model SP routes every token through every expert shard, i.e. an
   all-to-all of `2 × 16,384 × 10 × 2,560 × 2 B = 1.68 GB` of fleet dispatch+combine **per layer**
   (`top-10` of 512 experts, hidden 2,560), ~80 GB per chunk, **~15 s per rank per chunk at
   4.05 GB/s**. **Settled by arithmetic on the config.**

So: **one condition is cheaply measurable (item 1, from logs already collected), and two are settled by
arithmetic. Item 1 would have to be true by a factor of ~17 to make the reduce affordable**, which is
the size of the gap between the measured family and its L2 floor — i.e. it would have to be true that
essentially *all* of attention's excess is arena scanning, which the K-ring, M=32, 32-key-tile and
barrier arms have each independently contradicted (`.agents/tasks/NIGHT-LEDGER.md`, "Refuted").

---

## 7. The falsifiable bar

Stated before anything is built, in the campaign's own unit (the 232 k average, 591 t/s = 393,212 ms
over 29 chunks):

- **Build it if** the net wall change is **≥ +3 % of the 232 k average, i.e. ≥ 407 ms saved per
  8,192-token chunk (591 → ≥ 609 t/s)**. 3 % is the acceptance granularity this campaign has used for
  every arm, and 407 ms is above the run-to-run spread.
- **Kill it if** the net change is **≤ 0 ms**. **The arithmetic above puts the net at −1,118 to
  −1,641 ms per 8,192-token chunk (−6.9 % to −10.2 %, 591 → 528-553 t/s)**, so the mechanism is killed
  on the count, not on a measurement.
- A single number that would reopen it: **`qsa_attn` per 4,096-row launch ≤ 25 % of the same kernel at
  16,384 rows** (i.e. per-rank attention *falls* when rows are split 4 ways), measured in one audit arm
  at fixed past. The GDN precedent says a 4-way launch split costs ≈ +0.3 %
  (`NIGHT-LEDGER.md`, "context penalty is NOT slice size": four 4,096 launches = +0.3 % over one
  16,384), so this bar is not expected to be met — and even if it were met at 20 %, the 1,790 ms reduce
  still exceeds the entire 1,552 ms family it would be dividing.

---

## 8. What this leaves standing

- **The KV capacity claim is exactly zero** (12 × 1/4 = 3 layers' worth): do not expect a VRAM saving
  from any repartition of `(layers × tokens)`.
- **The attention gap is not a partitioning gap.** 1,552 ms against a 90.7 ms L2 floor and a 44.5 ms
  MMA floor; the kernel is at 3 % of its ceiling, and the lever that addresses that is a different
  attention design (`compute-gap.md`, "Attention line: closed"), not a different owner for the same
  arithmetic.
- **The partitioning lever with measured motivation on this box is the one already queued**: the `moe`
  stage spread at 4.0× and the 72.5 % hop wait behind it (`long-prompt-curve.md:166-180`), which the
  per-layer placement search and the `LayerSet` type address — and whose *own* premise was refuted by
  Arm 0's non-additivity finding (`NIGHT-LEDGER.md`), which is a reason to fix that model, not to
  change the axis.
