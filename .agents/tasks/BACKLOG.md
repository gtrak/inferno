# BACKLOG — deferred work, each with the trigger that would justify doing it

**Purpose.** Tonight produced far more *closed* questions than open ones, and the open ones were
scattered across `NIGHT-PLAN.md`, `CAMPAIGN-basalt.md`, `AUDIT-zig-vs-rust-and-scaling.md`,
`launch-census.md` and subagent reports that live in `/tmp`. This file is the single list of what we
deliberately did **not** do, why, and what would change the answer.

**Rule for this file:** an item with no *trigger* is a wish, not a backlog entry. Every row must say
what measurement or requirement would promote it. Items are removed only when done or when a
measurement kills them (with the number recorded).

## STATUS REFRESH — 2026-12-21 (read this first; the body below is a 2026-12-14 snapshot)

The campaign below records the long-context prefill position of 2026-12-14. Between then and 12-21
cross-chunk overlap, decode, MTP/suffix drafting and the quality budget moved; the current numbers of
record are in `NIGHT-LEDGER-2026-12-17.md` (12-21 entries), `NIGHT-PLAN-2026-12-21.md` §0 and
`DESIGN-simple-architecture-2026-12-21.md`:

| shape | ours (12-21 trunk, default env) | basalt (same box, 12-19) |
|---|---:|---:|
| served prose (B) | **104.85 auto / 104.83 adaptive** (W19-HC8FLIP control, hc8 off; 105.02/105.01 on W19-A2WARM) | 101.8–102.7 |
| served structured (auto) | **77.64** | 161–184.5 |
| served conv (A) | **88.75** adaptive | 104.5–121 |
| raw (spec 0) | **55.02** (18.2 ms/token) | 58.7–59.6 |
| prefill, per 16k chunk | **6,006 t/s** (2,728 ms, chunk 4 of a 65k prompt; 5,127 t/s whole-prompt avg at 65.5k) | served-log interval 4,800–6,144 t/s (IND-1) |
| quality, T=66 100-chunk | **0.05581** on trunk default (B-RN only; bar 0.05568). Measured optimal set B-RN + hc8 `down` = **0.05522**, but the flip was **not merged**: served A conv −23 % via draft acceptance (W19-HC8FLIP; trunk keeps hc8 off) | 0.05568 measured under their T=3 decode-path int8-KV condition (not like-for-like; IND-1 §4) |

Superseded below: the pre-overlap 16k/65k prefill table (2,298 / 1,906 t/s) is a 12-14 snapshot; the
262 k long-context cliff (~646 t/s) is still open and is W20-LONGCTX in `NIGHT-PLAN-2026-12-21.md` §2
(re-measure on today's trunk first). Items 6–8 and the MTP section are now done/closed (in-line notes
below); the live deferred-work list is the `NIGHT-PLAN-2026-12-21.md` tables.

## Where the campaign actually stands (measured) — 2026-12-14 snapshot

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
| 4 | gather locality: KV layout / prefetch depth / block ordering | If the gather is the cause, residency work is wasted. Our selection is capped at 2,048 tokens/query (§ "context-independent" claim was count-only, not locality). | Item 1 says locality. | 1–2 nights |
| 5 | **DRESSED — hop ring is worthless** | Measured at walk 1,024: depth 2 = **7,172.039 ms vs 7,173.136 ms (0.015 %)**, inside both p10/p90 bars, costing 41,943,040 B/rank and 15 pool slabs. **No ring.** Walk 1,024 is optimal on both sides (512 → 2,032; 2,048 → 2,128). | — (closed) | — |
| 6 | **DONE (12-21) — decode measurement** | Measured in layer-split: raw 18.2 ms/token = **55.0 t/s** on the 12-21 default (A2 on); B-RN + hc8 `down` takes −0.365…−0.447 ms/token → ~17.8 ms/token (~56.2 projected); served B **105.02 auto / 105.01 adaptive**, A 88.99, structured 77.74 (W19-A2WARM, W19-OPTSET, W18-SERVED5). | — (closed) | — |
| 7 | **CLOSED (W12-TP4-INVEST) — TP4 at decode** | Landed and bit-identical, then measured at **≈14.5 ms/token (1.4×, not 4×)**; the ring's comm dominates and prefill was 1.65× slower. Shelved. | — (closed; see `REFUTED.md`) | — |
| 8 | **DONE — speculation + suffix drafter** | MTP module draft (`INFERNO_MTP_K`), suffix n-gram drafter (`INFERNO_SUFFIX_DRAFT`) and adaptive depth shipped (W9-SUFFIX2, W15-STRUCTDRAFT, W17-SERVED4). Structured 77.7 auto still trails basalt's 161–184.5 (T 2.58 vs 7.74) — drafter acceptance is the live item (W20-DRAFTER). | — (speculation closed) | — |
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
| 18 | **the residency cliff, one arm** — is the `width_sum + 222·L` capacity model conservative at 3-5 % over? | The split re-derivation (`NIGHT-LEDGER.md`, 2026-12-14) finds the shipped `17/11/9/11` is the min-max-**device** split *under residency*: the device optimum `12/12/12/12` (max device 4,027 against 5,448) needs rank 2 at **1.243×** capacity, and the next three splits need only **1.03-1.05×** — but nobody has measured where between 1.0 and 1.24 the fetch cliff actually is. Rank 1 already runs at 0.970 with 223 fetches and **0.0 ms exposed**, so the model may be conservative. This arm prices the cliff; it does not ship a split. `INFERNO_MICRO_BATCH=4096 INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=90 tools/gpu-lock.sh tools/longwall.sh split-14-12-10-12 INFERNO_SPLIT_RANGES=14,26,36` — **prediction ~7,330 ms / 2,236 t/s (−9.0 %); falsified at ≥ 9,000 ms.** | **Immediate** — one arm, no code change, and it decides whether the device-balance lever (−16.6 % ceiling) is open at all. | 15 min |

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

*(NOTE 2026-12-21: the analysis below is the 12-14 record. MTP and suffix drafting have since landed
and serve B 105.0 adaptive / structured 77.7; the open gap is drafter acceptance — W20-DRAFTER.)*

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

## MEASURED 2026-12-10 (afternoon): the 262 k fetch is at link rate and worth 9 %, so the residency story was a counter and not a time - and the family table names the real context-scaler

Four-card layer-split, chunk 16,384, walk 4,096, timed chunk at **past 49,152**, 6 samples, warm-up 12, one arm per process under `tools/gpu-lock.sh`, `buff/cache` 58,606 MB, load 0.64 -> 1.70, root `2074d41` with `host/build.rs` back at `ZIG_OPTIMIZE=ReleaseSafe` (see the next section). `perfbench`'s per-rank line now prints the tier's own bytes, rate, span and exposed time; before this arm it printed a fetch **count** and nothing else, which is how a 34x count became a "residency" conclusion.

| rank | forward ms | cold fetches | fetch bytes | achieved | span ms | **exposed ms** | overlapped ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8,882.7 | 0 | 0.000 GB | - | 0.0 | 0.0 | 0.0 |
| 1 | 12,219.3 | 5,916 | 16.357 GB | 6.55 GB/s | 2,497.5 | 851.0 | 1,646.5 |
| 2 | 17,088.2 | 18,171 | 50.241 GB | 6.76 GB/s | 7,431.9 | 2,766.0 | 4,665.9 |
| 3 (wall) | **19,684.8** | 12,752 | 35.258 GB | 6.76 GB/s | 5,214.4 | **1,843.5** | 3,370.9 |

`forward: median 19,690.8 ms = 832 t/s` (the recorded curve's 19,752.9 / 829, so the tree matches history).

**The verdict, and it is the opposite of the structural bet's premise.** The fetch is **at the link's own measured rate** (6.55-6.76 GB/s against the 6.62 GB/s the transport measures), and the entire supply term is **1,843 ms of the wall rank's 19,691 ms = 9.4 %** (0.11 ms/token). Streaming the tier cannot beat a copy that is already at wire rate: it can only remove an exposed slice that is bounded by ~9 % of the wall, and a stream moves strictly *more* bytes than the demand path on three of the four ranks (17.0 GB per walk against 0.0 / 16.4 / 50.2 / 35.3 GB). **`INFERNO_EXPERT_STREAM` stays default off** and its doc line now says built, never executed, and cannot pay.

**Correcting the record: this campaign inferred a bottleneck from a counter, twice.** The count rose 33-38x between 16 k and 262 k (1,214-1,890 -> 12,752-18,171 cold slabs a chunk) and the time did not: exposure stays inside single-digit percent of the wall at every context measured, because 12,752 slabs x 2.77 MB is 35 GB of a 5.2 s span on a 6.76 GB/s link that was already there. **A fetch counter says how many trips were made, never how long anyone waited for one.** The printed `exposed` term is the only number that decides a supply mechanism, and no lane had printed it per rank until this arm.

**The stream itself was never executed.** `INFERNO_EXPERT_STREAM=on` panics (`reached unreachable code`) in `streamAhead` on the first forward at 262 k/walk 4,096, 16 k/walk 4,096, 16 k/walk 16,384 and 4 k/walk 4,096 - diagnosed by instrumentation: its final `assert(cursor - consumed <= stream_window)` (64) fires on the second batch of the first layer, because a ten-expert batch of a sparse route reaches 70-109 experts ahead, which the function's own comment calls legal ("the copies are then further ahead than the window ... never a wrong byte"). Built, never run, unmeasurable as shipped.

### Where the context cost actually is, per kernel family

Same shape both arms (chunk 16,384, walk 4,096, four-card layer-split), `INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_HOST=1 INFERNO_KERNEL_AUDIT_STRIDE=8`, 12.5 % coverage (2,951 of 23,609 launches at 16 k, 2,954 of 23,632 at 262 k), one family per kernel entry point, all four ranks in one table:

| family | 16 k ms | 16 k % | 262 k ms | 262 k % | x8 est. 16 k | x8 est. 262 k | **ratio** |
|---|---:|---:|---:|---:|---:|---:|---:|
| attention (`attn_prefill_mma`) | 212.12 | 16.6 | 425.42 | 23.3 | 1,697 | 3,403 | **2.01** |
| indexer (7 kernels) | 53.06 | 4.1 | 245.18 | 13.5 | 425 | 1,962 | **4.62** |
| row gather (`model_gather_bf16`) | 26.74 | 2.1 | 69.47 | 3.8 | 214 | 556 | **2.60** |
| hyper (`ew_hyper_mma_bf16`) | 222.74 | 17.4 | 272.39 | 15.0 | 1,782 | 2,179 | 1.22 |
| GDN (5 kernels) | 142.32 | 11.1 | 160.68 | 8.8 | 1,139 | 1,285 | 1.13 |
| dense + shared expert (8 kernels) | 280.98 | 21.9 | 319.80 | 17.6 | 2,248 | 2,558 | 1.14 |
| MoE routed (5 kernels) | 265.26 | 20.7 | 245.17 | 13.5 | 2,122 | 1,961 | **0.92** |
| PLE (8 kernels) | 43.64 | 3.4 | 48.75 | 2.7 | 349 | 390 | 1.12 |
| norms / rope / epilogue | 34.57 | 2.7 | 35.54 | 2.0 | 277 | 284 | 1.03 |
| **total** | **1,281.44** | 100 | **1,822.40** | 100 | **10,252** | **14,579** | **1.42** |

**One family's input grows with context and only one**: the indexer at **4.62x** (`indexer_block_scores` alone 29.3 -> 213.3 ms = **7.28x**), then attention at 2.01x and its row gather at 2.60x. Everything whose input is the chunk alone is flat to 1.2x, and MoE *falls* (0.92x) because a longer context buys larger m per launch. So the target is the **indexer's block-score path plus the attention it feeds**: 37 % of device time at 262 k and 79 % of the device-time growth (2,335 -> 5,921 ms of the x8 estimates).

**The other half of the story is not compute at all, and it is the larger half.** At the *same* walk the wall rank's forward is 14,864 ms at 16 k and 19,685 ms at 262 k - **1.32x, not 2.8x** - and at 262 k its 19,685 ms splits into `moe` 7,255 (37 %), **hop wait 9,302 (47 %)**, and 3,034 ms of everything else. The 2.8x in the campaign's framing compares 262 k at walk 4,096 against 16 k at walk 1,024 (7,128 ms), so most of it is the **walk**, i.e. layer-split pipelining, not context. Consistent with that: switching the kernel audit on costs +24 % of the wall at 16 k (12.07 -> 14.93 s) and **+0 % at 262 k** (19.691 -> 19.694 s), because at 262 k the machine is waiting, not computing.

**Instrument repairs this measurement needed, all diagnostic and none changing a default:** `perfbench`'s per-rank line now prints bytes, achieved GB/s, span and exposed (it printed a count before); `host/build.rs` is back to `ReleaseSafe` (the previous commit had shipped `Debug`, +24 % wall and a 5x slower checkpoint classification); and the kernel audit now **counts and skips** launches on the driver's legacy null stream instead of panicking inside the audited forward - the long-context attention path's row gather launches that way, which is why the 262 k arm could not be audited at all.

## MEASURED 2026-12-10 (evening): the stream runs and is byte-identical, and Regime B is refused by the host assembler, not by the link

`INFERNO_EXPERT_STREAM=on` now completes forwards: `ROW-DIGEST` **`fcb9ded94cf95932`** at chunk 4,096 and
**`3817c4a7752d9132`** at 16,384 — the recorded history's digests, replica, `host/tests/real_determinism`
green (`ca75300`). Three ledger defects had to move first, all "a ledger written for one supply mechanism
and read by two": the window assertion was a ceiling where the documented behaviour is a floor; a walk
restart inherited the previous walk's stale (lane, bounce) entries; and teardown freed the ring tables only
when a *ring* had allocated them. Full detail in `.agents/tasks/stream-regime-b.md`.

**What it costs, measured (`INFERNO_FETCH_AUDIT=1`, 24,576 slabs = 68.0 GB per walk):** `span 25.48 s =
precopy 1.22 + copy 24.25`, **`exposed 0.62 s`** (2.2 % of the forward), **`assembly 23.90 s`** of a
27.84 s forward. Assembly is **86 %** of the walk at **2.84 GB/s**, and the copy is hidden behind it,
because a streamed walk sets `host_slot = no_slot` on every move and so rebuilds every slab out of the
checkpoint mapping (`SlabSource.fill`, twelve memcpys) on every walk. The demand path's pool *is* the
assembler and pays it once per cold slab.

**So "1.47 GB/layer ≈ 217 ms, hidden behind 700-930 ms of compute" priced the link and omitted the
assembler**, which is four times the link and not overlappable — it is the same host thread that feeds the
walks. Per rank in a layer split that is 17.0 GB a walk ≈ 6 s; at walk 4,096 a chunk is four such walks
(68 GB per rank, against the demand path's 0/16.4/50.2/35.3 GB), and at walk 16,384 the bytes are minimal
but the chunk is one slice and the layer split has no overlap at all.

**The 262 k layer-split arm refuses rather than panics:** the cold prefix/warm-up exceeds the layer
split's 30 s rendezvous (`collective.zig`), the core returns `error.stage_timeout`, and `perfbench` turns
a refused forward into a panic (`:583` then `:704`) — which is why a timeout read like an assert in the
logs. Raising the watchdog would only let an arm finish that loses anyway.

**The lever that remains, and it is one flag:** the pinned cold cache (`INFERNO_COLD_CACHE`) is the only
path in the tree where `prefetch` copies from pinned host memory instead of the mapping, i.e. the only one
that removes the memcpy. 17.0 GB per rank does not fit beside the 262 k state carve in 60 GB of DRAM, so the
version to test is **partial**: assembly falls in proportion to `1 - cached_fraction` while the link term
stays hidden. Promote when a stream is wanted again; do not re-derive the assembly term.
