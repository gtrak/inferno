# BACKLOG — deferred work, each with the trigger that would justify doing it

**Purpose.** Tonight produced far more *closed* questions than open ones, and the open ones were
scattered across `NIGHT-PLAN.md`, `CAMPAIGN-basalt.md`, `AUDIT-zig-vs-rust-and-scaling.md`,
`launch-census.md` and subagent reports that live in `/tmp`. This file is the single list of what we
deliberately did **not** do, why, and what would change the answer.

**Rule for this file:** an item with no *trigger* is a wish, not a backlog entry. Every row must say
what measurement or requirement would promote it. Items are removed only when done or when a
measurement kills them (with the number recorded).

## Where the campaign actually stands (measured)

| shape | t/s | note |
|---|---:|---|
| prefill, 16,384-token chunk, **context 16 k** | **2,298** | quotable, 6 samples, walk 1,024, four-card layer-split, byte-identical |
| prefill, same chunk, **context 65 k** | 1,906 | 34,381.9 ms for a 65,536-token prompt |
| prefill, same chunk, **context 262 k** (basalt's config) | **646** | 101,362.1 ms — **the comparable number** |

The gap between rows 1 and 3 is **3.6×**, and it is not a kernel problem: at 262 k each card gives
**1.5 GiB to KV and 1.29 GiB to state**, leaving ~9.2 GiB for experts and arena (~3,200 of 6,144
slabs ≈ 52 % residency, against ~78 % at short context), and the capped 2,048-token selection
becomes a **random gather over a 1.5 GiB buffer** instead of a dense one over 100 MB.

## The backlog

| # | item | why deferred / what we know | **trigger to promote** | cost |
|---:|---|---|---|---|
| 1 | **DRESSED — residency, by 34×** | `lane-warmup` `28e4919`: rank 2's cold fetches/chunk go **1,689 → 8,883 → 56,217-63,981** at 262 k while the pool shrinks only 15 % and attention grows 11 % (236 vs 213 ms/slice); the wall stage's 1.94 s slice is **1.52 s of waiting**. Locality is NOT the cause. **The knee is ~4,200 pool slabs/slice; 262 k sits at 3,958 — just below it**, which is why 646 vs 1,906 t/s. | — (answered) | — |
| 2 | **NOT DOING — fp8 KV** | KV stays **fp16** by operator decision. It would have freed 0.80 GiB/card ≈ 280 slabs (pool 3,958 → ~4,238, across the measured knee) for 646 → ~1,900 t/s, but attention numerics at long context are not a trade we are taking. Kept here so the option and its arithmetic are not rediscovered later. | Requires an explicit change of that decision. | — |
| 2b | **walk 512 at 262 k context — the cheap route to the same slabs** | Walk 512 frees the arena *and* shrinks the per-slice working set, which is the quantity the knee is measured on. At 16 k it cost 11 % wall for +144 pool slabs and was not worth it; at 262 k the pool sits **below** the knee, so the same +144 slabs could be worth far more than 11 %. Never tested at long context. | **Immediate** — one arm, ~15 min, no code change. | 15 min |
| 3 | the **1.29 GiB of state** at 262 k | Now the largest reducible consumer with KV fixed: 1.38 GB/rank against KV's 1.61 GB. Never decomposed — may be conv window + S + PLE staging in one allocation, in which case part of it is reclaimable. | If 2b does not cross the knee. Decompose before changing. | 1 night |
| 3 | the **1.29 GiB of state** at 262 k | Second-largest VRAM consumer at long context, never decomposed. May be conv window + S + PLE staging in one allocation. | Item 1 says residency. Decompose before changing. | 1 night |
| 4 | gather locality: KV layout / prefetch depth / block ordering | If the gather is the cause, residency work is wasted. Our selection is capped at 2,048 tokens/query (§ "context-independent" claim was count-only, not locality). | Item 1 says locality. | 1–2 nights |
| 5 | **DRESSED — hop ring is worthless** | Measured at walk 1,024: depth 2 = **7,172.039 ms vs 7,173.136 ms (0.015 %)**, inside both p10/p90 bars, costing 41,943,040 B/rank and 15 pool slabs. **No ring.** Walk 1,024 is optimal on both sides (512 → 2,032; 2,048 → 2,128). | — (closed) | — |
| 6 | **decode measurement** | **Never measured in this campaign.** Single-session is the stated objective and decode is basalt's strongest axis (102–192 raw, ~250–500 with `--spec 8`). | **Promote early.** Nothing about prefill tells us our decode. | 1 night |
| 7 | TP4 at decode | Landed and bit-identical (`9ff14c5`), parked for decode; 1.65× *slower* at prefill. Divides per-layer latency 4× with a 10 KB collective at batch 1. | Item 6 exists (needs a decode baseline to compare against). | 1 night |
| 8 | speculation (`--spec 8`-class) composed with TP4 | Basalt picked one lever; the two multiply (campaign thesis 2). Untouched. | Item 6 exists. | 2+ nights |
| 9 | per-rank hot set from a **persisted routing profile** | `INFERNO_HOT_POLICY=demand` and `INFERNO_ROUTE_PROFILE` exist and are **off by default**; nothing persists across runs. Basalt's `--expert-profile-save` does, and their `prefill_chunk` even *depends* on having a profile. | Long-context residency work (items 2–4) failing to close the gap. | 1 night |
| 10 | **q8 rung panic** (`prepare-failed: an index was past the end`) | Built, kept only as the basalt-parity instrument; it does not run. | Any claim needing int8-parity comparison. | hours |
| 11 | oracle harness extraction (`model/measure.zig`) | 2,445 lines + **16 of 26 C ABI probe exports** live inside the production type `loaded.Model`; the test rig is inside the thing under test. Nothing was half-moved. | When `loaded.zig` churn hurts again, or before any large refactor of it. | 1 night |
| 12 | **platform: Gen4 x4 vs the cards' Gen5 x8** | `nvidia-smi` reports all four at **gen 4, width 4**; GPU 0's slot advertises x16, GPUs 1–3 x8. Measured 6.68 GB/s per card, P2P 4.05. | Cheap to investigate (riser/bifurcation rating, x8/x8 with two cards). **Promote if any peer-residency idea is wanted**, because it is what makes them viable. | hours |
| 13 | peer-VRAM expert residency / stage duplication + affinity routing | Priced out **on this link**: peer 4.05 GB/s vs host fetch 6.62 GB/s, and exposed fetch is 0.2 ms of 7,728 ms. | Exposed fetch > 5 % of wall, **or** P2P ≥ 2× host fetch (i.e. after item 12). | 2 nights |
| 14 | per-card SSD / GPUDirect capacity tier | Bandwidth would match today's path (~6.5 GB/s); it buys **capacity and freedom from page cache**, not speed. We measured what page-cache starvation costs: 655 → 407 t/s. | Effective fetch bandwidth < 4 GB/s, or a requirement for multi-session / bigger tiers. | 2 nights |
| 15 | PLE on dedicated storage | PLE is 52.56 GB, mapped-never-resident, **184,320 B/token ≈ 3 GB per 16 k forward**, competing for the same page cache the experts need. Pure sequential streaming. | Item 14, or page-cache pressure at long context. | 1 night |
| 16 | 4 k-context shape (fetch-paced: 6.1 s fetch span, **2.9 s exposed**) | Only matters for short-prompt serving, which is not the target shape. Batch-8 prefill answered this before; not revisited since the layer split. | A product requirement for short prompts. | 1 night |
| 16b | **fuse the fp4x2 activation quantiser into the producing epilogue** | The two-term rung is a wall wash **not** because FP4 is slow: its expert GEMM is **3,118.8 → 1,812.8 ms (−1,306)**, of which **~466 ms** went to the quantiser's device work and **~770 ms** to launch *gaps* (+5,100 launches, 4.9 µs host entry each but ~150 µs of stream serialisation each). Fusing the quantiser removes those gaps. | Only if 16 k-context prefill becomes the target; the measured remainder is **~3.8 %** (740 vs 713 t/s), well behind the long-context supply work. | 1 night |
| 17 | continuous batching | **Withdrawn by the operator**: single session is the objective; this model's expert caching degrades with concurrency and a dense model + SGLang owns that space. | A change of product objective. | — |

## Closed tonight (kept so nobody re-opens them)

`fp4` single-term (KLD **0.09125**), `fp4x2` (wall wash, 0.3 %), `w4a8` (operand format: `ptxas` accepts
only `scale_vec::1X`+`ue8m0`), `q8` (panics, item 10 above), stage balance (8 quotable arms, every
perturbation worse; basalt's own `9/21/35` is **62 % worse**), hop depth 1/2/4 at walk 2,048 (worse),
hot-set growth (18,308 ms, starves the pool), cross-card reallocation (**VRAM is per-card**), expert tile
ablations (63 % MMA issue, 79 % of its own instruction floor; the 0.420 ms around it is SM120's
register-based operand path), `mxfp8` for dense (`mxf8f6f4` needs per-32 `ue8m0`; int8 `m16n8k32` is the
same rate and byte-identical).

## Landed tonight (for context on what already paid)

| change | effect |
|---|---|
| determinism fix (embedding staging) | forward went from **nondeterministic** (247 k of 248 k values wrong) to byte-identical across runs/processes |
| four-card layer-split + micro-batch + mass eviction | **654 → 2,298 t/s** at 16 k context, byte-identical |
| hyper occupancy (2 blocks/SM) | 240 → 185 µs/token |
| GDN one-matrix dots | 169 → 108 µs/token |
| expert fusion (gate/up/silu, down/scatter) | 20.5 TF, launches 8,884 → 3,400 at 16 k |
| dense `int8x32` | GDN dense **−12.6 %**, byte-identical |
| boundary types (`SlabAddress`, DMA-scoped staging) | two defect classes now unrepresentable |

## What reopens if the prefetch ring makes 262 k compute-bound

Everything closed tonight was closed **at a supply-bound operating point**. If supply stops pacing the stage, the bound
moves to compute and these reopen with better odds — re-measure rather than re-argue:

| reopens | why it was closed | what changes when compute-bound |
|---|---|---|
| **fp4x2 + fused quantiser** (16b) | wall wash: 1,306 ms of GEMM saving lost to **~466 ms quantiser device work + ~770 ms launch gaps** | the GEMM saving converts instead of being eaten; ~3.8 % at 16 k, more at 262 k |
| **hyper kernel** | "2.00× split inherent, occupancy fixed at 2 blocks/SM" — a *rate* verdict | 185 µs/token at **13.8 TF issued = 24.8 % of 55.73** is the largest remaining compute term |
| **attention / indexer at long context** | grew only 11 % (213 → 236 ms/slice) — small **because** we were stalled on copies | becomes a genuine share of a smaller budget |
| **GDN** (108 µs/token) | improved 36 %, deprioritised | meaningful fraction of a shrinking budget |
| TP4 + speculation | parked for decode | unchanged — different axis (items 6–8) |

**Do not reopen** (supply does not touch these): stage balance (cliff, 8 arms), hop depth (0.015 %), hot-set capacity
(starves the pool), cross-card reallocation (VRAM is per-card), `w4a8` (operand format), expert-tile ablations
(63 % MMA issue, 79 % of its own instruction floor).

## Mode switching: prefill and decode must share one weight partition

**Prefill runs `layer_split`** (rank r owns layers `[12r, 12r+12)` in full); **decode's fast path is `tensor_parallel`**
(rank r owns 1/4 of *every* layer). The two are **disjoint partitions of the same weights**, so switching per request
re-shards **~74 GB** (70.47 experts + 3.55 dense fp8) over a **16.46 GB/s** aggregate ring — **~4.5 s per switch**, and
P2P per rank is only 4.05 GB/s. Keeping both layouts resident needs 2× the tier, which does not exist.

**Therefore the mode is a boot-time choice, and the default for a mixed workload is `layer_split` for both phases.**
Decode in layer-split costs ~one full model pass per token (four serial stages + three hops) — which is exactly the
102-192 t/s raw that basalt reports with `--layer-split` — and the lever that closes it is **speculation** (8 tokens per
step), not re-sharding. KV and state never move: in layer-split the KV for a layer stays with the rank that owns it.

| option | data moved | decode |
|---|---|---|
| switch to TP4 per request | ~74 GB, ~4.5 s | 4× per layer, swamped by the move |
| **layer-split + speculation** | **none** | ≈ one-card decode ÷ tokens/step |
| TP4, decode-only deployment | none (boot-sharded) | best; prefill then pays the 1.65× TP penalty |

**Consequence:** the decode baseline (item 6) must be measured **in layer-split**, because that is the path a real
session takes. TP4 stays landed for the decode-only case and composes with speculation; it is not the same process as
our prefill, and no prefill tuning may bake a mode into shared state.

## MTP: the decode lever both engines have in their weights, and only one has built

**Our checkpoint ships MTP heads**: 3,101 tensors, **2.70 GB = 2.03 %** of the model, one layer
(`mtp.fc_embedding`, `mtp.fc_hidden`, `mtp.hyper_connection_mixer.*`, `mtp.layers.0.*`). No separate draft model.

**Basalt ships MTP as a first-class spec path** (`src/spec/controller.cpp`): `CostModel::step_ms(k, mtp)` picking between
`mtp_draft_ms` and `lookup_draft_ms`, `mtp_p_.fill(0.86)` acceptance, `Controller::choose(lookup_available,
lookup_match, mtp_ready)`, flags `--mtp-window`, `--mtp-max-t`, `--spec-oracle`, `--suffix-draft`.
At p = 0.86 and a 3-token window the expected tokens per step is `1 + 0.86 + 0.86² + 0.86³ = 3.2×`, which is precisely
their **102-192 → ~250-500 t/s** decode range. **So their decode win is MTP at ~0.86 acceptance, not only suffix lookup.**

We have neither MTP nor suffix drafting. Given item 6's finding that prefill and decode must share one weight partition
and layer-split decode costs ~one model pass per token, **tokens-per-step is the only lever that closes decode** — and
MTP is the version that costs 2.70 GB of weights rather than a second model.

**Cost to build:** 2.70 GB resident (≈940 expert slabs, ~24 % of the 262 k pool — so decode-time only, paid deliberately);
a draft loop (propose k, one verification forward, accept a prefix by exact match); a per-step k policy. **Gate: the
assisted path must produce byte-identical tokens to the unassisted path on the same prompt and seed** — the same
discipline that caught the nondeterminism bug.

**Trigger: immediately after the prefill queue,** because it is the only decode lever of size and the weights are
already on disk.

## MEASURED 2026-12-10 (dawn): the walk is a context-dependent lever, and it reverses

Four-card layer-split, chunk 16,384, **timed chunk** (past tokens held at the context), 6 samples, one arm at a time
under `tools/gpu-lock.sh`, `buff/cache` recorded, prefix built at `chunk_tokens_max` (`0917178`):

| context | walk 1,024 | walk 2,048 | walk 4,096 | walk 8,192 |
|---:|---:|---:|---:|---:|
| 16,384 | **2,298 t/s** | 2,128 (−8 %) | — | — |
| **65,536** | **1,736 t/s** (9,440.9 ms) | 750 (21,862.0 ms) | — | — |
| **262,144** | **535 t/s** (30,614.3 ms) | 748 (21,900.7 ms) | **829** (19,752.9 ms) | *unfinished (lane timeout)* |

**Two behaviours, not one trend:**

1. **walk 1,024 is context-sensitive**: 1,736 → 535 t/s as context grows (3.2× collapse), because its arena keeps the
   pool above the ~4,200-slab knee at 65 k and loses it at 262 k.
2. **walk 2,048 is context-*invariant***: **750 at 65 k, 748 at 262 k**. Its larger arena puts the pool below the knee at
   *both* contexts, and once below it throughput plateaus near ~750 t/s.

So the variable that matters is **pool slabs, not context**, and the walk is the thing that crosses the knee.
**At 262 k, coarser still wins** (535 → 748 → 829, **+55 %**), which the knee story alone does not predict — that is
churn (fewer slices, fewer eviction rounds), and it is the reason to finish the 8,192 arm.

**Open, and cheap:** walk 8,192 and 16,384 at 262 k (the single-slice arm would mean "turn micro-batching off at long
context", a default change rather than a tuning one); walk 512 at 65 k (voided, needs a quiet box); and the crossover
for 1,024-vs-2,048 lies between 65 k and 262 k. **Unavailable:** walk 512 **refuses** at 262 k (`a device call or a
kernel refused`), so the usable range has a measured floor — capture the bytes that explain it.

## STOP TUNING THE WALK — it is a compensation, not a lever

Measured at 262 k (timed chunk, chunk 16,384): walk 1,024 → **535 t/s**, 2,048 → **748**, **4,096 → 829 (peak)**,
8,192 → 772, 16,384 → **555**. At 65 k: 1,024 → **1,736**, 2,048 → 750. At 16 k: 1,024 → **2,298**, 2,048 → 2,128.
Walk 512 **refuses** at 262 k.

**That peak is an artifact of the supply path, not a property of the hardware.** A demand-fetch tier starves the pool at
certain working-set sizes, so the "best" walk is wherever the arena happens to leave enough slabs — which is exactly the
quantity a working supply mechanism would change. **Any walk value we tune now is invalidated by the next supply fix.**

**Therefore:** the default stays `walk 1,024` with `INFERNO_MICRO_BATCH` as the pin, no policy and no threshold is
committed, and the 65 k walk-4,096 and ring-at-4,096 arms are **cancelled** — both existed only to pick a walk value.
The real work is supply: **bulk sequential streaming (`stream_all_min`)** or the ring tested in the regime it was built
for. Re-measure the walk *after* supply changes, once, and expect the peak to move or disappear.

### The curve, with the counters that explain the peak

Four-card layer-split, chunk 16,384, **timed chunk at past 49,152**, 6 samples, warm-up 12, one arm per process under
`tools/gpu-lock.sh`, `buff/cache` 53-58 GB, no build during any arm. `pool` is the per-rank hot slab count **in rank
order** (the load line prints in thread order and names its layer range, so it is mapped back: rank r owns
`[12r, 12r+12)`), `cold` the straggler rank's cold slab fetches per chunk (`--scenario forward`'s own per-rank report).

| context | walk | median | t/s | forward arena | pool r0/r1/r2/r3 | cold/chunk (straggler) |
|---:|---:|---:|---:|---:|---|---:|
| 65,536 | 1,024 | 9,440.9 ms | **1,735** | 985,305,088 | 4,398/4,491/4,491/4,229 | 1,527 |
| 65,536 | 2,048 | 21,862.0 ms | 749 | 1,799,917,568 | 4,104/4,198/4,198/3,934 | 34,429 |
| **262,144** | 1,024 | 30,614.3 ms | 535 | 985,305,088 | 3,857/3,951/3,951/3,688 | 59,387 |
| 262,144 | 2,048 | 21,900.7 ms | 748 | 1,799,917,568 | 3,563/3,656/3,656/3,393 | 34,429 |
| **262,144** | **4,096** | **19,752.9 ms** | **829** | 2,964,492,288 | 3,143/3,236/3,236/2,973 | 18,171 |
| 262,144 | 8,192 | 21,212.7 ms | 772 | 5,293,637,632 | 2,301/2,394/2,394/2,131 | 9,469 |
| 262,144 | 16,384 | 29,525.5 ms | 555 | 9,951,932,416 | 619/712/712/568 | 4,899 |
| 262,144 | 16,384 + ring 128 | 30,372.4 ms | 539 | 9,951,932,416 | 619/712/712/568 | 4,899 |

(16 k rows, walk 1,024 → **2,298 t/s** and 2,048 → 2,128, come from the ramp lane's tree, where the arena at walk
1,024 was 964,505,600 B; this tree measures 985,305,088 B for the same walk, so the two rows are not mixed into the
table above.)

**Two mechanisms, and the peak is where they cross:**

1. **Above the ~4,200-slab knee, residency holds** and the wall is compute — 65 k at walk 1,024 fetches 1,527 slabs a
   chunk and runs 1,735 t/s. Below the knee the walk's own slice count sets the churn: **cold fetches fall as the walk
   grows, 59,387 → 34,429 → 18,171 → 9,469 → 4,899**, i.e. roughly one re-read of the route set per slice, while the
   pool simultaneously shrinks 3,857 → 619. Through 4,096 the churn saving wins (+55 % over walk 1,024); past it the
   arena has taken so much of the card that the pool is 10 % of the tier and the wall goes *up* again.
2. **A one-slice chunk removes the layer-split pipeline.** At walk 16,384 every rank's forward is its own compute plus
   the whole of its predecessor's — rank waits are 0 / 6,616 / 13,819 / 22,038 ms and the wall (29,525 ms) is the sum
   of the four stages, against 19,753 ms when four slices overlap. So chunk-granular work is not "no micro-batching
   overhead", it is **no pipelining**, and it costs 33 % here on that alone.

**The prefetch ring, tested in the supply-bound regime at last:** `INFERNO_PREFETCH_RING=derived` (depth 128, the
maximum this tier carries) at 262 k / walk 16,384 measured **30,372.4 ms against 29,525.5 ms off**, with the cold-fetch
count **identical rank for rank** (1,024/3,667/4,899/3,729) and the ring's 88,604,672 B of pinned bounces per rank. It
does not help because at that shape the wall is stage serialisation, not fetch — the ring has never been the missing
term at any walk measured so far, and the untested regime is the streamed tier, not a deeper ring.

## THE STRUCTURAL BET: no cache, a pipeline

The general design we have been tuning is wrong **for this topology**, and the measurements say so plainly:

- The working set of one 16,384-token chunk is **~17.6 GB per rank — the entire expert tier**. Every expert is routed
  by every chunk, so **a hot set cannot exist at that working-set size**. Hot slabs, LRU, mass eviction and pool sizing
  are all optimising a cache that the workload makes meaningless — which is why every one of them measured at ±0.5 % and
  why the "best" walk is an artifact of where the arena leaves the pool.
- The fetch path runs at **6.62 GB/s per card** over **four independent x4 links** (**26.43 GB/s aggregate**, measured),
  and we use **8 %** of it.
- Streaming the whole tier per rank costs **17.6 GB / 6.62 GB/s = 2.66 s**, against **~19.7 s** of compute at the best
  walk — **13 % of the wall**, and fully overlappable.

**So: stream the entire tier, deterministically, every chunk, with no residency policy at all.** Fixed order (layer,
then expert), every card on its own link, copies issued ahead of the walk and consumed in route order. This is a design a
general engine cannot take: it needs the tier size, the chunk shape and the per-card link topology known in advance —
our specialization, not a knob.

**What it removes rather than improves:** the pool cliff, hot/pool sizing, eviction policy, the ~4,200-slab knee, and the
walk artifact (there is no arena/pool trade left to make). **What it must prove:** that 13 % of link time stays hidden
behind compute at every context, and that byte-identity holds (a stream changes *when* a slab arrives, never *what* it
holds).

**Reject the alternative explicitly:** tuning the demand-fetch path further — walk values, ring depth, hot-set policies —
is optimising an inferior mechanism. The thesis of this project is structural specialization on one topology; a
general-purpose cache is the thing we are supposed to beat.
