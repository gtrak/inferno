# Why basalt is faster, and where our 71 ms goes

**Lane CF / I-107.** Read-only analysis of `~/opt/basalt` against this tree at `affe9f6`.
Every number below is tagged with its source: `file:line` in their checkout, a log line, a config
key, or one of our own ledger entries. Anything inferred rather than read is marked
**`NOT VERIFIED`** inline and collected in §8.

---

## What changed after the user's correction

**The user's correction:** *"They do move expert weights in EP mode, which is still a lot faster
than us. Check again."*

**They are right and my first version was wrong.** I wrote that basalt's expert-parallel arm
*"never moves the blob"* and hung the decode story on it. That came from reading one counter —
`pcie=0.0%` in `basalt-server.log` — as if it were total expert bytes on the bus. It is not. It is
one of four dispatch kinds, incremented at exactly one place (`expert_dispatch.cpp:187`) and only
for `kind == 1`. The bus also carries, and this document now accounts for, **pinned-RAM→VRAM
promotions on a side stream** (`expert_tier.hpp:296, 402`), **adaptive swap rounds** described by
basalt's own docs as moving *"about 2.6 MiB per NVFP4 expert each way"*
(`docs/configuration/adaptive.md:20`), and **prefill staging copies** (`expert_stream.cpp:24-52`).
`docs/configuration/adaptive.md:3` states the design plainly: the tier *"moves the most used
experts into VRAM"*.

A scope error of precisely the class §4 of this document warns about — a counter whose name I did
not check against its definition. Recorded rather than quietly fixed.

**What survives, and what does not:**

| claim | status after the correction |
|---|---|
| their EP arm moves expert weights over PCIe | **TRUE, by design** — but in **periodic overlapped refresh rounds**, not within a token (§3b.5). The distinction the brief asked for: *resident set + refresh*, not *move every token* and not *never move* |
| their EP arm moves *less* of it than we do | **TRUE, and now bounded: ≤ 64 MB/token vs our 268.2 MB/token** (§3b) |
| their EP arm *hides* what it moves | **TRUE, and this is the load-bearing difference** (§3b) |
| they move the *same payload* as our `gather_experts` | **TRUE** — a 2.6-2.83 MB NVFP4 expert blob, read out of pinned host memory in both engines. **Different trigger**: theirs is a cold-set promotion between rounds; ours is a synchronous per-layer gather of the experts the router just picked, inside the step |
| "we move the wrong bytes" | **withdrawn** — both engines move expert blobs over the same class of link |
| the decode gap is execution efficiency inside the step | **strengthened** — the byte explanation is gone, so ~all of it is time, not traffic (§4.3b) |

The ranked table moved: **P2 is rewritten** (was "compute near the weight, never move the blob"),
and a new **§3b** gives the EP arm its own byte-and-time account. Everything else stands.

---

## 0. Broad strokes — one screen

Both engines run the same 48-layer model (36 GDN + 12 QSA, 512 experts top-10, `n_embd` 2560,
`hc` 4) on the same four RTX 5060 Ti. They are not the same *shape* of engine.

**basalt is a host-orchestrated, weight-resident, device-dispatch engine.**

1. **An expert's bytes are dealt out once and then moved only when the routing moves.** Every
   (layer, expert) pair has a *home* — a main-card slot, a second card's slot, the pinned RAM tier,
   or the pack file — assigned at start-up **in routing-hotness order**, not by expert index
   (`include/basalt/core/expert_tier.hpp:3-9`, `src/models/qwen4exp/load/resident_plan.cpp:125`,
   `src/program/gpu_select.cpp:266-291`). A routed expert is then computed one of four ways
   (`decode/expert_dispatch.cpp:141-190`): **in main-card VRAM**; **by the card that owns it, which
   returns rows not blobs** (`peer_experts.hpp:1-13, 63`); **over PCIe, zero-copy, by the kernel
   reading the pinned blob in place** (`expert_dispatch.cpp:179`, `device_alias`); or **by the CPU
   pool from pinned RAM**. Expert weight *does* cross the bus — a zero-copy read, promotions,
   adaptive swaps and prefill staging (§3b) — but **the steady-state per-token volume is ≤ 64 MB and
   the copy paths are on side streams that overlap the step** (§3b.4). Our `gather_experts` moves
   268.2 MB/token and 17.3 ms of it is exposed (§4.2).
2. **The whole token is one CUDA graph.** `struct TokenGraph` holds all 48 layers; the host's job
   inside the token is to *poll rings, run the CPU pool and write doorbell flags — with no driver
   call in the loop* — `include/basalt/models/qwen4exp/decode/session.hpp:391-401`. Their
   per-layer fallback is 96 graph launches/token (`session.hpp:391`), and their "obvious"
   alternative is explicitly rejected by arithmetic: *"five launches per expert per layer is over
   a thousand launches per token, and their launch cost eats most of what the tier is supposed to
   save … **four launches per layer, not five per expert**"*
   (`include/basalt/models/qwen4exp/kernels/s2_expert_grouped.hpp:9-18`, quote at `:12` and `:18`).
3. **Decode and prefill run different dtypes.** Decode reads Q6_K dense (6.56 b/param) and int8
   hyper-connections; prefill dequantises to **BF16/FP16 and calls cuBLAS**
   (`include/basalt/models/qwen4exp/prefill/gemm.hpp:1-8`, `docs/precision/qwen38-flash-next.md:30, 54`).
4. **Prefill streams whole expert blobs through a deep ring and multiplies them on the block-scaled
   FP4 tensor cores** (`mma kind::mxf4nvf4`, `kTileTokens = 64`, `kMaxExperts = 16` per launch —
   `include/basalt/prefill/moe_fp4.hpp:1-13`). The shipped chunk is 16,384 in split mode and 32,768
   in tier mode (`configs/qwen38-fn-qad.v1/basalt-ctl`); the production telemetry log ran 12,288.
   Not 448.

**inferno is a replicated, fetch-on-demand engine.** All 48 layers live on every rank; every expert
a rank does not hold is **fetched whole** from the owning rank over a shared ~6.2 GB/s PCIe fabric
(268.2 MB/token, `95.9 %` of the exposed fetch is wire time); dispatch is host-side per layer; the
step is **1,758 kernel launches**; prefill is capped at a 448-token chunk by the forward scratch.

**The conclusion, in one sentence:** the gap is *not* chunk size, *not* the layer split, and
**not** which bytes get moved — both engines move expert blobs over the same class of link; ours
moves 4× more and exposes it. It is that **their step is ~100 % kernels running at the HBM
roofline with the paging hidden, and ours is 59 % kernels running at 21 % of our own byte floor
with 41 % of the step spent not-in-kernels.** Chunk size (27× amortisation) is the *prefill*
mechanism; execution efficiency inside the step is the *decode* mechanism; both are quantified in
§2, §3b and §4.

---

## 1. Correcting the baseline we were comparing against

**The `167.8` and `181.8` tok/s figures are retracted in basalt's own notebook.** `pp4.md` §5,
entry `2026-11-02 — baseline — the instrument to keep`:

> "The 167.8 figure that circulated earlier is **retracted**: it does not reproduce and no command
> for it is known."

Their reproducible decode numbers are `113 / 192 / 102` t/s on `conv / struct / prose` (cut
`8,20,34`, 180 W, `-r 2 --seed 42`; `pp4.md` §5) and `101.6 … 115.0` t/s on 12×512-token runs
(`~/opt/basalt/oc-decode.log`). The `struct` fixture is drafting-bound (98 % acceptance) and is not
a prose number.

What we can measure from disk instead — 18,077 completed requests in `basalt-server.log`, split by
the `[server] engine` line that precedes each (6,179 of them carry a full `pp/tg` timing pair and
are the ones the rates below are taken from):

| architecture | decode, per emitted token | long uncached prompt reads (>100 k tokens) |
|---|---:|---:|
| **expert tier (EP)** — 5,313 requests | median **96.7 t/s** (p10 71.8, p90 98.4) | median **3,928 t/s** (n=39, p10 3380, p90 4270) |
| **layer split** — 866 requests | median **114.5 t/s** (p10 97.5, p90 137.9) | median **3,577 t/s** (n=36, p10 3391, p90 3851) |

Two things follow, and the second contradicts the brief's framing in a way worth recording:

1. The split is ~18 % better at decode and **~9 % worse at long prefill** on this box's real
   traffic. This is the opposite of `pp4.md` §1's `2354 vs 1611`, which compared a 12,288 chunk
   against a 32,768 one and has since been superseded by the operator's own re-sweep
   (`configs/qwen38-fn-qad.v1/basalt-ctl`: `8,20,34 → 3843` prefill / `124` conv;
   `9,21,35 → 4074` / `117`; `12,24,36 → 4151` / `113`, 131 k prompt).
2. **The EP arm is the right comparison and it is *not* weak at prefill.** Their untuned-tier mode
   reads a 232 k prompt at 3,882 t/s (`basalt-server.log:33`,
   `s1 done pp=231897/0c 59.7s 3882t/s`). That is the number our 56.6 t/s has to be set against.

The like-for-like pair used throughout this document:

| | ours (source) | theirs, EP/tier (source) | ratio |
|---|---|---|---:|
| decode | **71.08 ms/token** (`morning-2026-12-04.md:49`) | **10.34 ms/token** (96.7 t/s median, `basalt-server.log`) | **6.9×** |
| prefill | **17.668 ms/token at a 448 chunk** = 56.6 t/s (`run-log.md:1350`) | **3928 t/s** median, uncached >100 k | **69×** |
| step composition | 42.27 kernels + 17.3 fetch + 2.9 launch + 8.6 host | ~103 % GPU work, 3 % CPU pool, 0.00 ms PCIe (`pp4.md` §5) | — |
| expert bytes on the wire, per token | **268.2 MB** (`run-log.md`, stage 63 FP8 row) | **≤ 64 MB** (§3b.3 bound from their own step time) | **≥ 4.2×** |

Their decode figure carries speculative decoding (MTP `--spec 8`, `acc` 59-85 %); ours carries
none. §4.3 separates that out.

---

## 2. Ranked mechanisms

Ranked by estimated contribution *to the gap we can actually close*, with decode and prefill
scored separately. Contributions are estimates derived from the arithmetic shown in §3–§4; the
`how to test` column is a sub-day experiment on our engine.

### The ranking moved after the correction

IDs are stable (`P1`-`P7`) so cross-references survive, but the **order is not what it was**, and
this is the change the user's correction forces:

| order | mechanism | decode | prefill | was |
|---|---|---:|---:|---|
| **1** | **P1** — the step is 41 % not-kernels | **1.68×** | indirect | 1 (unchanged) |
| **2** | **P4** — the kernels run at a fifth of our own byte floor, theirs at 104 % of HBM peak | **2.23×** | 1.5-2.5× | **4** ↑ |
| 3 | **P2** — 4× more expert weight moved, and exposed | **1.2-1.4×** (inside P4) | large | **2** ↓ |
| 4 | **P5** — dense dtype (Q6_K vs FP8) | ~1.3× | 0 | 5 ↑ |
| 5 | **P3** — chunk size and the scratch that licenses it | 0 | **up to 27.4×** | 3 ↓ (prefill only) |
| 6 | **P6** — fetch/adaptation policy | coverage-dependent | 0 | 6 (unchanged) |
| 7 | **P7** — QSA sparsity | 0 | 0 | 7 (unchanged) |

**P4 and P2 swapped because the correction removed P2's independent explanation.** Their EP arm
moves expert blobs over PCIe; when that is accounted for, the byte difference is a **1.2-1.4×
contributor inside P4's 2.23×**, not a 4× factor beside it, and what is left of the gap is how fast
the kernels consume memory they already have. **The top two rows are both execution efficiency, and
together they are 3.75× of the 6.9×** — which is the user's read, now with the byte alibi removed.


### P1 — their step is ~100 % kernels; ours is 59 %

| | |
|---|---|
| **what they do** | Whole token is one captured CUDA graph (`TokenGraph`, `session.hpp:391-401`); per-layer fallback is 96 graph launches/token; host writes doorbell flags and polls rings with **no driver call in the loop** (`include/basalt/core/graph.hpp:8-21`). Graph-replay hazards are enumerated and tested, not assumed. |
| **evidence** | `s2_expert_grouped.hpp:12,18` ("over a thousand launches per token … eats most of what the tier is supposed to save"); `session.hpp:391` ("the per-layer loop above makes 96 of them per token"); `pp4.md` §5 `decode: the window IS the GPU work`: *window 22.09 ms, sum of the four stages' GPU work 22.67 ms = **102 %** — fully serialized; CPU expert pool 0.68 ms, **3 %**; PCIe **0.00 ms***. |
| **our term** | 2.9 ms launch issue + ~8.6 ms other host + 17.3 ms exposed fetch = **28.8 of 71.08 ms is not kernels** (`morning-2026-12-04.md:49`). |
| **decode** | **1.68×** (71.08 → 42.27 if the host term vanished entirely). This is the single largest decode term. |
| **prefill** | small directly; large *indirectly* — a captured graph is what makes a 16 K chunk's ~2,000 launches affordable. |
| **test in <1 day** | We already priced this: *"3.85 ms = 5 % of the step"* and, more importantly, *"the real blocker is not budget: no `cuGraph` bindings exist, slab addresses move with LRU ownership, the routed GEMV's group tables are rebuilt on the host per layer, and the route readback plus tier refill sit inside the segment. **A graph is the reward for a device-side dispatch, not a lever on top of it.**"* (`morning-2026-12-04.md:22-25`). The sub-day test is therefore not "add graphs": it is **move the route readback and the tier refill out of the segment** and measure the host term; graphs follow. Control: `INFERNO_KERNEL_AUDIT_HOST=1` step-launch tally before/after. |

### P2 — both engines move expert blobs over PCIe; theirs is 4× smaller and hidden

| | |
|---|---|
| **what they do** | Each (layer, expert) pair has a **home** — main-card slot, peer-card slot, pinned-RAM tier, or pack file — dealt out at start-up **in routing-hotness order** (`expert_tier.hpp:3-9`; `resident_plan.cpp:121-127` iterates `profile`; `gpu_select.cpp:266-291` gives the next-hottest pair to the least-loaded tier by bandwidth). A routed expert is computed one of four ways (`decode/expert_dispatch.cpp:141-190`): **main-card VRAM** (`kind 0`); **the owning peer card runs it and returns rows** (`kind 2`); **the GPU reads the pinned blob over PCIe zero-copy, in place** (`kind 1`, `expert_dispatch.cpp:179` `device_alias`); or **the CPU pool** (`kind -1`). Expert weight crosses the bus on three further paths: **promotions** into the main card's LRU on a side stream (`expert_tier.hpp:296, 402`; `docs/configuration/adaptive.md:3`), **adaptive swap rounds** — *"copy out, copy in on a side stream"*, *"about 2.6 MiB per NVFP4 expert each way"* with `adapt-swaps 96` and `adapt-every 1` on a server (`adaptive.md:9, 20, 12`) — and **prefill staging** of blobs host→device into the ring (`prefill/expert_stream.cpp:39-52`). |
| **evidence** | the four dispatch kinds at `expert_dispatch.cpp:141-190`, `++d.pcie_experts` at `:187`, `pcie_ok`/`m = nmiss·pcie_num/256` at `:133-134`; `pcie_frac_for_gbps(7.2, 0.55) = 0.20` (`load/helpers.cpp:164`), matching `pp4.md` §5 M0's *"PCIe probe: 7.2 GB/s … -> pcie_frac 0.20"*; the TIER breakdown line exists and counts exactly these shares — *"TIER %s: %lld lookups: %.1f%% VRAM, %.1f%% second card, **%.1f%% bus copy**, %.1f%% CPU (file %.1f%%); promoted %lld, dropped %lld"* (`core/expert_tier.cpp:1562-1565`), with one measured instance in this checkout: `TIER final: 16.6 % VRAM, 78.3 % second card, **1.3 % bus copy**, 3.7 % CPU` (`configs/hy4-flash-nvfp4/NOTES.md:80-81`, a different model). |
| **our term** | `gather_experts` copies **one 2.77 MB slab per fetched expert** from its owner; **268.2 MB/token** measured over the fetch tier at 8.93 GB/s achieved, **30.0 ms span of which 17.9 ms is exposed** and 9.5 ms of that is host assembly (`run-log.md` stage 63; I-104). 268.2 MB ÷ 2.77 MB = **96.8 slabs/token = 20.2 % of the 480 routed entries** — our coverage is ~80 % and the 20 % fetched is the whole cost. |
| **their bounded volume** | **≤ 64 MB/token.** A 10.34 ms/token step on a 6.2 GB/s effective link cannot carry more bus traffic than fits in the step — 10.34 ms × 6.2 GB/s = 64.1 MB — and their step is ≥ 95 % GPU work, so the real figure is lower still. At `pp4.md` §5's measured 8.55 GB/s four-way aggregate the bound is 88 MB. **Ratio to ours: ≥ 4.2×.** Derivation and its assumptions in §3b. |
| **decode** | **volume 1.23×, overlap 1.32×, together 1.2-1.4×.** If our 268.2 MB were 4.2× smaller it would fit a 7.1 ms span, taking the exposed term 17.3 → ~4 ms (71.08 → 57.8 ms); hiding all of it takes the step to 53.8 ms. Their exposure is **0** against our 17.9 ms, because the copies run on a side stream (`expert_tier.hpp:402`) and the CPU pool computes the misses in parallel with the GPU. |
| **prefill** | **large, and unchanged from the last revision**: no per-stage hand-off at all in tier mode vs their split's 240 KiB/token (3 boundaries × 2 crossings × 40 KiB, `pp4.md` §2) — and vs our 268.2 MB/token. |
| **test in <1 day** | Two separable tests, both on our engine. **(a) Volume**: re-run stage 63 with coverage forced to 100 % on a synthetic routing trace (zero fetch) — if wall falls by ≈17 ms the exposure term is confirmed at its present size. **(b) Overlap**: move the `gather_experts` copies onto a second stream fed by a device-side hit list ahead of the layer that needs them (the mechanism is ours already; only the scheduling is missing), and measure the exposed fraction against the same 30.0 ms span. (a) bounds the prize; (b) is the way to collect part of it without any coverage change. |

### P3 — chunk size, and the scratch term that licenses it

| | |
|---|---|
| **what they do** | Prefill chunk = 16,384 (split) / 32,768 (tier); above `stream_all_min = 6144` every non-resident expert streams once through a 256–384-slot ring, so tokens-per-blob rises with the chunk (`src/models/qwen4exp/prefill/common.hpp:34-52`). Per-chunk scratch is **332 KB/token at a 12,288 chunk and 307 KB/token at 16,384** (§3) — it *falls* with T because ≈694 MB of the MoE half is sized for 6,143 tokens regardless of chunk, and the attention half and the MoE half **share one region sized `max(...)`, not the sum** (`src/models/qwen4exp/prefill/layout.cpp:80-84`: *"THE ATTENTION HALF AND THE MoE HALF SHARE THEIR BUFFERS … one region the size of the largest holds them all. That is a large part of what a prompt token costs, which is what lets a chunk grow"*). |
| **evidence** | layout.cpp:80-84 and the `max` itself at `layout.cpp:265`; `common.hpp:34-52`; `layout.cpp:372-410` (`bytes_needed`, the exact `take` sequence); chunk sweep `pp4.md` §5 (`8192 2781 / 12288 3007 / 14336 3021 / **16384 3069** / 20480 2901 / 32768 971`); the collapse at 32,768 is **not** the pipeline — it is *"the prompt path borrowing so much of the expert cache that evicted experts fall through to the SSD"* (`pp4.md` §5, PP4-3 CAUSE FOUND). |
| **our term** | 448-token chunk (I-051); forward scratch **26.92 GiB/rank at 16,384 = 1.68 MiB/token**, vs their 0.307 MiB/token — **5.5× worse per token**. I-051 itemises the cause: `[512 experts][token][hidden]` combine **5.00 MiB/token** where production needs 0.10, full-vocab f32 logits **0.95**, bf16 head **0.47** — of 7.06 MiB/token. |
| **decode** | **0**. Nothing about a bigger chunk helps a single-token step. |
| **prefill** | **up to 27.4×** if prefill is weight-read bound (12,288/448). Our own stage-63 note says it is: *"At a 448-token chunk the dense weights are read once per chunk, so the dtype's byte saving is amortised away"* (`run-log.md:1318`). A measured, not modelled, check is in P3's test. |
| **test in <1 day** | I-051's three right-sizings (combine `[top_k]`, logits to requested rows, head to requested rows) plus a `tokens_max` derived from the per-token term instead of a literal. Then measure prefill at 448, 2,048 and 8,192 chunks. Prediction to falsify: t/s roughly linear in chunk while the read is weight-bound, flattening where compute binds. Our own MoE-only microbench (M-001, `plan.md` §7c) says the *block* rises only +29 % from 2K→16K, i.e. **the 27.4× is an upper bound and the real number is smaller** — which is exactly why this must be measured, not asserted. |

### P4 — block-scaled FP4 tensor cores for prefill experts, cuBLAS for dense

| | |
|---|---|
| **what they do** | Prefill experts: 64-token tiles, 128-row GEMM blocks, 16 experts per launch, `mma kind::mxf4nvf4` W4A4 with a UE4M3 scale per 16 values and one fp32 scale per token. Dense projections: dequantise native blocks to FP16/BF16 into a reusable scratch and call **cuBLAS**. |
| **evidence** | `include/basalt/prefill/moe_fp4.hpp:1-13` (`kTileTokens = 64`, `kMaxExperts = 16`; `plan_blocks` → "the first GEMM block **(two tiles, 128 rows)** of each expert"); `docs/precision/qwen38-flash-next.md:56` ("Routed experts, FP4 tensor cores (NVFP4, chunks of 1,024 or more) … `mma kind::mxf4nvf4` — W4A4"); `include/basalt/models/qwen4exp/prefill/gemm.hpp:1-8` ("**Tensor-core GEMM through cuBLAS**"). |
| **our term** | Our FP4 block-scaled MMA exists as a design and a probe (`.agents/design/mma-sm120-nvfp4.md`) and is not on the prefill path; our measured MoE routed throughput is 74.99 TFLOPS = 39.0 % of 192.5 at M=16,384 (`plan.md` §7c, M-001). Their authority for the same MMA family, same card. |
| **decode** | **small** — at M ≈ 1-4 the expert read is HBM-bound, not compute-bound, in both engines (`pp4.md` §5: MoE read 466 GB/s = **104 % of peak**, "the FLOPs were never the cost"). |
| **prefill** | **1.5-2.5×** on the MoE half after the chunk lever is spent. Ours: routed 74.99 TFLOPS of 192.5 peak. Comparable scope, not identical: our M-001 is 1 GPU, EP=1. |
| **test in <1 day** | We already have the measurement: M-001's `routed TFLOPS / 192.5` at 8K and 16K is the instrument. What is missing is a *tile-shape* comparison. Cheapest test: run our grouped MoE at 16 K with `n_ff` tiling at 128 rows × 64-token tiles and record TFLOPS; if the tile change alone moves 39 % → 55 %, the mechanism is confirmed without building the MMA. |

### P5 — dense dtype at decode: Q6_K (6.56 b) vs our FP8 (8.5 b), and Q8_0 at prefill

| | |
|---|---|
| **what they do** | Decode reads **Q6_K** dense projections (default `NVFP4-DQ6_K` pack; `DQ8` = Q8_0 dense is available and *slower*), hyper-connections as an **int8 copy with one fp16 scale per 32 inputs (`hc8`)**, head as Q8_0. **Prefill uses FP16/BF16 dense via cuBLAS**, i.e. the decode dtype is not the prefill dtype. |
| **evidence** | `docs/precision/qwen38-flash-next.md:30` (the "Where each stage rounds" table) and `:54` (the prefill table: "Dense projections \| **fp16 weights and activations, cuBLAS**, fp32 accumulate"); `docs/models/qwen38-flash-next.md:10` (packs: `NVFP4-DQ6_K` default, `DQ8` "is slower than DQ6_K and has a lower KLD"); measured costs at `docs/precision/qwen38-flash-next.md:99-101`: Q6_K vs BF16 dense = **−0.0072 KLD, +0.82 top-1**; Q8_0 vs BF16 = −0.0014. |
| **our term** | 7.26 GB BF16 → **3.545 GB FP8** dense (`run-log.md` stage 64: `7,090,995,200 → 3,545,497,600 B`). Their dense is **1.5 GiB** (`pp4.md` §0) — consistent with 2.13 B dense params at 6.56 b/param (**`NOT VERIFIED`**: the 2.13 B count is my arithmetic from `layout.hpp:30-56` geometry, not their file). |
| **decode** | **~1.3× on the dense read** (6.56 vs 8.5 b/param), and up to **4× more per card** once their layer split divides the dense stack across four stages while we replicate all 48 layers per rank. |
| **prefill** | **0, and negative for us.** Both engines use higher-precision dense at prefill; our own measurement has FP8 dense making prefill **2.0 % slower** at a 448 chunk (`run-log.md:1318-1326`). This is a decode-only lever and it is already taken on both sides. |
| **test in <1 day** | Re-quantise dense to Q6_K (6.5625 b/param) with our existing requantiser and run the `real_quality` KL gate plus the decode benchmark. The gate is already calibrated (KL `9.0522e-3`, top-1 9/10 under FP8). Prediction: bytes −23 %, decode wall −~8 %, KL moves by ≈ +0.006 (their published Q6_K-vs-Q8_0 delta is −0.0059, i.e. Q6_K is *worse* by that much **against Q8_0**, and Q8_0 is what we are near). Quality call is the supervisor's, not this lane's. |

### P6 — expert fetch/adaptation policy (tier mode)

| | |
|---|---|
| **what they do** | Static residency for the duration of a token; between rounds an **adaptive swap** moves the most-routed missing experts into the least-used slots, **copies issued on an idle GPU between rounds** (`src/models/qwen4exp/load/decode.cpp:123-135`, the `adapt` lambda with `pending`/`apply_pending` on an event); **one expert per layer prefetched on the CPU** (`cpu_warm`, scoring layer l+1's router in 4-bit right after layer l's doorbell); misses not held by any GPU/RAM tier are computed on an **11-worker AVX2 CPU pool**. |
| **evidence** | `src/models/qwen4exp/load/decode.cpp:123-135` (adapt/pending/`cudaEventQuery`, "Copies run between rounds, when the GPU is idle"); `pp4.md` §5 `expert prediction` (`cpu_warm.cpp:81-84`, `kDmPredExperts = 512`, A/B `--exp cpu_warm=0`: **115/193/102 on and off, window 22.07 vs 22.08 ms — it costs nothing and saves nothing here**); `basalt-server.log:6` `auto pool-affinity=auto pool=11`. |
| **our term** | We have no adaptation and no CPU expert path (`plan.md` L4/L5, I-021, unstarted), and no hotness-ranked partition: our shards are contiguous by expert index (§3b.1). |
| **decode** | **small at high coverage, decisive at low coverage.** Their own A/B says cpu_warm is worth **0** at 73 % VRAM residency and the CPU pool is **3 % of the window** there; at *their* one-card residency the pool is **30.05 ms of a 73.73 ms window** (`pp4.md` §5). **The bigger half of this mechanism is not the prefetch — it is that the misses are computed in parallel instead of fetched serially**, which is what makes their ≤ 64 MB/token free (§3b.4). |
| **prefill** | **0** — CPU share of streamed prompt experts is a chunk-below-6144 path (`--prefill-cpu-share` 0.6); at a 12,288 chunk it is not used. |
| **test in <1 day** | Nothing to test: their own measurement is a null at high coverage. **Do not spend a day on prefetch.** Spend it on coverage. |

### P7 — QSA / indexer sparsity

| | |
|---|---|
| **what they do** | Same artifact constant as us: `idx_top_k = 2048`, `idx_block = 4`, selection width `min(n_kv, 2048+3)` — so at 205 k tokens attention looks at ≤ 2,051 cells of 205,000 (**100× sparse**), and the selection is the *identity* below 2,051 (`qsa_selection_width`, `include/basalt/models/qwen4exp/kernels/qsa.hpp:128-134`). Prefill allocates `T × cap` selection ids (`layout.cpp:290`), so prefill selects per row too. |
| **evidence** | `qsa.hpp:123-134`; `layout.cpp:290` (`m.sel_ids = b.take<int32_t>(T * (size_t) m.cap, ok)`). |
| **our term** | Identical architecture (our I-008). Our indexer is measured at 3,183.8 µs/token at 65,536 blocks = full 262,144 context (`plan.md` §7c). |
| **decode / prefill** | **0 / 0 as a differentiator.** This is a shared property of the model, not a mechanism they have and we lack. Their prefill attention *is* cheap because of it, and so is ours. |
| **test** | None needed. |

### Mechanisms the brief expected to matter and do not

- **Pipeline split vs replica.** The split is worth ~18 % decode *against their own tier mode*
  (§1) and costs ~9 % prefill. It is not the source of a 6.9× gap. Their own accounting says the
  four stages are **92-102 % serialised** and *"total GPU work is cut-invariant (~22.6 ms for
  every cut tried), so cuts redistribute, they do not reduce"* (`pp4.md` §5). Adopting their split
  would move us by tens of percent, not multiples.
- **"They never move expert weights."** **Retracted.** See the top-of-document note and §3b: they
  move the same 2.6-2.83 MB NVFP4 blob over the same class of link, in periodic overlapped refresh
  rounds, at ≤ 64 MB/token against our 268.2 MB. The difference is *scheduling and resident-set
  policy*, not payload.
- **The 50 KiB/token hand-off.** `51,216 B` per token per boundary (`verify.hpp:233`,
  `handoff_floats = hc·n_embd + n_embd + hc`), 3 boundaries = 150 KiB/token on decode ≈ **0.024 ms**
  at 6.2 GB/s. It is not a term.
- **Host round trips per layer.** They do have a per-layer host loop in the non-tier path, and it
  is 96 graph launches/token — but the *tier* path, which is the one we compare against, is a
  single token graph. Either way the mechanism is P1, not a separate one.

---

## 3. The 12,288-vs-448 memory account, in bytes per rank

Both sides derive from a function that counts the allocation sequence exactly, so this is
arithmetic from source, not estimation.

### 3.1 Theirs

`Prefill::bytes_needed` (`src/models/qwen4exp/prefill/layout.cpp:372-410`) is the same `take`
sequence `carve` uses (`:245-330`), so the count is exact by construction. Constants:
`N=2560, HC=4, D=10240, LR=320, K=10, NE=512, C=10240, ZV=6144, HV=48` (`common.hpp:17-18`),
`GEMM_SCRATCH = 32<<20` fp16 elements, `GEMM_WS = 32 MiB` (`layout.hpp:40-41`), `MAXBLOB ≈ 2.832 MB`
(`pp4.md` §0: 64.8 GiB / 24,576 pairs), `ring_slots(T) = min(384, 256)` for `6144 ≤ T < 16384`
(`common.hpp:46-52`).

At **T = 12,288**:

| term | arithmetic | bytes | source |
|---|---|---:|---|
| GEMM dequant scratch | `32 Mi` fp16 elements × 2 | 67.1 MB | `layout.hpp:40` |
| cuBLAS workspace | `32 Mi` | 33.6 MB | `layout.hpp:41` |
| `R` (residual, `T·D` f32) | 12288 × 10240 × 4 | 503.3 MB | `layout.cpp:251` |
| `mixed`, `mixed_bf`, `mixed_h`, `bo`, `inj`, `steps` | `T·(N·4+N·2+N·2+N·4 + 16 + 16)` | 377.9 MB | `layout.cpp:252-255` |
| **shared attention/MoE region — `max`, not sum** | see below | **2,183.5 MB** | `layout.cpp:80-84, 265` |
| dequantised-expert ring `DQ = 2` | 2 × (1280·2560 + 2560·640) × 2 B | 19.7 MB | `layout.cpp:311` |
| MMQ group slots | 16 × 1280·2560·0.5625 + 16 × 2560·640·0.5625 | 44.2 MB | `layout.cpp:314-318` |
| **expert staging ring** | `ring_slots(12288) = 256` × 2.832 MB | **725.0 MB** | `common.hpp:46-52`, `layout.cpp:322-326` |
| PLE gathered rows | `T·N·4` (never `T·V`) | 125.8 MB | `layout.cpp:328` |
| **total** | | **≈ 4,080 MB = 3.98 GiB = 332 KB/token** | |

The shared region, term by term at T = 12,288 (`gdn_set_bytes`/`qsa_set_bytes`/`moe_set_bytes`/
`hc_set_bytes`, `layout.cpp:87-105, 224-243`; `sel_batch = 256`, `attn_batch = 32` from
`layout.cpp:265-267`):

| half | bytes |
|---|---:|
| GDN (qkv uses `.max(T·C·4, work)` + z + ab + gate + beta + hbuf + y + y_h) | 1,771.0 MB |
| QSA (Kc, Vc, Qf=`T·12288` f32, q, idx_raw, q_idx, attn, attn_h, sel_ids=`T·2051`, sel/attn scratch) | 1,702.0 MB |
| **MoE** (`logits T·512`, `w`, `ids`, `GU`, **`Dm = T·K·N`**, shared, `Xq` int8 planes, `H` f32, `Hq`) | **2,183.5 MB** |
| hyper-connections (`gated T·D`, `lo`, `lo16`, `xn16`, `grs`) | 778.8 MB |
| **region = max of the four** | **2,183.5 MB** |

The MoE half, and the second fact (after `max()`) that makes their chunk possible
(`moe_bufs`, `layout.cpp:198-215`):

| term | arithmetic | bytes |
|---|---|---:|
| router weights + ids + slot/src tables | `T·(512 + 4·K)` f32 | 27.1 MB |
| `GU` (gate/up group buffer) | `max(ts·K·1280, …)·4` | 314.5 MB |
| **`Dm` — the top-10 combine** | **`T·K·N·4`** | **1,258.3 MB** |
| shared expert, `Xq` int8 token planes, `H` f32, `Hq` | | 702.6 MB |

where **`ts = min(T, stream_all_min() − 1) = 6,143`**: every buffer the MMQ path needs is sized for
6,143 tokens *regardless of T*, because from 6,144 tokens on the fused FP4 path needs only the
grouping tables (`layout.cpp:210-215`, `common.hpp:41-44`). **≈ 694 MB of their MoE scratch is
T-independent.**

The number that decides the chunk is still **`Dm = T·K·N·4` — the top-10 combine**, 1,258.3 MB of
the 2,183.5 MB at T=12,288. It is `[top-10][token][hidden]`. Ours is `[512 experts][token][hidden]`.

At **T = 16,384** the same count gives ≈ **4,913 MB = 4.79 GiB = 307 KB/token** (the staging ring
stays at 256 slots because `fused_ring()` suppresses the deep ring, `common.hpp:46-52`). Per-token
scratch is flat in T — that flatness is what makes 32,768 possible at all in tier mode, and what
makes 32,768 fail in *split* mode for a different reason (the region is borrowed from the expert
cache, so the cache shrinks and evicted experts fall through to the SSD — `pp4.md` §5, PP4-3).

### 3.2 Ours, and precisely which of our three blockers their design does not have

| our blocker | ours | do they have it? | why not |
|---|---|---|---|
| **1. forward scratch 26.92 GiB/rank at 16,384** (1.68 MiB/token) | the attention half's and the MoE half's scratch are **summed**, and the two oracle-shaped buffers are sized for every token | **no** | Their equivalent is `max()` of the four halves (`layout.cpp:80-84, 265`), ≈694 MB of their MoE scratch is sized for 6,143 tokens regardless of T, and their three big terms are `T·K·N`, `T·2051` ids and `T·N` PLE rows — **307 KB/token**, **5.5×** smaller per token. |
| **2. a Rust `vec![f32; chunk·vocab]` zeroed per call** (62.9 GiB with the PLE table at 16,384 vs 62 GB RAM) | full-vocab logits row per token, `0.95 MiB/token` (`issue-051:8-14`) | **no** | They never materialise `T·vocab`. Prefill logits are `T·N` gathered PLE rows (`layout.cpp:328`) and the head runs where the *sampled* rows are needed; the full-vocab readback is a per-token cost they account for explicitly under `--stats` as `readback` (`token_path.cpp:335`, `report.cpp:31`). |
| **3. 262k does not load** | 51.2 GB PLE table + 67.95 GB experts + 7.26 GB dense against 66.6 GB VRAM / 60 GB RAM | **no, and they solved it exactly this way**: `--ple-io direct` reads the n-gram table **unbuffered from the SSD** so it never enters RAM or the file cache (`configs/qwen38-fn-qad.v1/basalt-ctl`: *"PLE (the 320M-row n-gram table) must NOT be in RAM … `direct` is the default and reads it unbuffered from the SSD"*), and the expert complement is split VRAM / pinned RAM / SSD with `--resident-budget-gib 37`. |

**The single decisive sentence:** their chunk is not "bigger" because they tuned it; it is bigger
because their largest per-token scratch term is **`T × 10 × 2560 × 4` (98 KiB/token)** where ours is
**`T × 512 × 2560 × 4` (5.00 MiB/token)** — a **51× difference on one allocation**, which is what
I-051 already says and what `layout.cpp:295` (`m.logits = c.take<float>(T * m.g->n_expert, ok)` —
the router *weights* only, 2 KB/token) confirms on their side.

---

## 3b. The EP arm: what crosses PCIe, byte for byte

This is the section the user's correction asks for, and it is where the "we move the wrong bytes"
story dies. **Their expert-parallel arm is the expert tier.** There is no `--ep` flag; the mode is
selected by `--gpu 0,1,2,3`, which makes cards 1-3 `ExpertTier` roles and pushes their devices into
`peer_devices` (`src/program/cli/gpu.cpp:56-62`), with `--resident-experts` /
`--resident-budget-gib` adding the pinned RAM half and `--expert-cache` sizing the main card's
slots. `--peer-device` cannot be combined with `--layer-split` (`cli/options.cpp:128-129`): the two
architectures are exclusive, and the tier is the expert-parallel one.

### 3b.1 How the 24,576 pairs are partitioned

**By routing hotness, then by free room and link speed — not by expert index.**

- `expert_tier.hpp:3-9`: *"An expert's home is a slot of the main card, a slot of a second card, the
  pinned RAM tier or the pack file mapped read-only; **the routing order deals them out at the
  start**."*
- `resident_plan.cpp:121-127`: the ranked list is `for (const auto& pr : profile) if
  (xcache.slot_of(...) < 0)` — i.e. experts **in profile order**, skipping those the main card
  already holds. The profile is the saved routing histogram (`--expert-profile-save`).
- `gpu_select.cpp:266-291` `spread_experts`: each ranked pair goes to the open tier with the lowest
  `taken[t] / tiers[t].gbps`, closing a tier when the next blob no longer fits.
- Measured shape in the production log: `loading weights into cuda0 10.2 GiB`, `cuda1..3 11.9 GiB`,
  `ram 26.0 GiB`, and *"16 % of the experts (10.3 GiB) are only in the file"*
  (`basalt-server.log:8-14`) — ~42 % of pairs in VRAM, ~37 % in pinned RAM, ~16 % on the SSD.

**Ours, for contrast:** EP=4 as four **contiguous 128-expert shards** plus a 4.30 GB/rank host
overflow chosen by index. Consequence: their resident set is the *maximally routed* set of that
size; ours is an arbitrary subset of a shard. Same miss *rate* per rank, different miss *cost* per
byte of VRAM.

### 3b.2 The four ways a routed expert is computed, and which move weight

| kind | code | who computes | expert bytes on PCIe, per fetch |
|---|---|---|---:|
| `0` VRAM | `expert_dispatch.cpp:145-150` | main card, from its own slot | **0** |
| `2` peer | `:149-150`, `peer_experts.hpp:1-13` | **the owning card**, rows returned | **0** (rows only: `n_rows × 2560 × 4 B`) |
| `1` PCIe | `:151-160`, ptr at `:179` | main card, reading the pinned blob **zero-copy over the bus** | **2.83 MB**, inside the matmul |
| `-1` CPU | default at `:141`; share reported at `expert_tier.cpp:1562` | the CPU pool, from pinned RAM or the file (`expert_tier.hpp:6-11`) | **0** for the compute; **2.83 MB** if the result is **promoted** into VRAM (`adaptive.md:3`) |

plus, out of band: **adaptive swaps** at *"about 2.6 MiB per NVFP4 expert each way"*
(`adaptive.md:20`) with `adapt-swaps 96` and `adapt-every 1` on a server (`:12`), and **prefill
staging** (`expert_stream.cpp:39-52`, which copies `lay.blob_bytes(l)` per non-resident expert into a
ring slot).

So there are **four** paths that put an expert's full blob on the PCIe bus — the zero-copy read,
promotions, adaptive swaps and prefill staging — and the `pcie=` counter in the
`done` line reports **only the third row's `kind 1`** (`++d.pcie_experts` occurs once, at
`:187`), and its share is capped at `pcie_frac ≈ 0.20` of *misses* (`:133-134`,
`helpers.cpp:164`). `pcie=0.0%` therefore means "no expert was computed by zero-copy bus read in
this boot"; it does **not** mean "no expert bytes crossed the bus". That is the mistake in the first
version of this document.

### 3b.3 Their per-token bus volume, bounded

Their engine does not expose a per-token PCIe byte counter that I can read off disk (the `TIER`
line reports **lookup shares**, not bytes, and `basalt-server.log` has none — it is printed by
`ExpertTier::report`, `expert_tier.cpp:1559-1571`, which this log never reaches). So the volume is
**bounded from their own step time**, which is a legitimate and much stronger instrument than a
modelled byte count:

```
step time per emitted token         10.34 ms          (96.7 t/s median, basalt-server.log; §1)
effective link rate                  6.2 GB/s         (pp4.md §0; 7.15 one-at-a-time, 8.55 4-way)
⇒ hard bound on bus bytes per token  10.34e-3 × 6.2e9 = 64.1 MB
⇒ at the measured 4-way aggregate    10.34e-3 × 8.55e9 = 88.4 MB
```

and this bound is *conservative in their favour* twice over: their step is **≥ 95 % GPU work**
(`pp4.md` §5: *"sum of the four stages' GPU work 22.67 ms = 102 %"*, CPU pool 3 %, PCIe 0.00 ms on
the split), so the link is idle most of the step; and the copies run on a **side stream**
(`expert_tier.hpp:402`, *"promotions, off the token path"*), so link time overlaps rather than
serialises.

**Their bound is ≤ 64 MB/token. Ours is 268.2 MB/token measured.** At least **4.2× less**, and
whereas 17.9 ms of our 30.0 ms span is **exposed**, none of theirs is.

### 3b.4 Time, not just bytes

| per emitted token | ours | theirs |
|---|---:|---:|
| expert blob bytes over PCIe | **268.2 MB** measured | **≤ 64 MB** (hard bound, §3b.3) |
| link span if fully serialised at ~6-8.9 GB/s | **30.0 ms** measured | ≤ 10.3 ms by construction |
| **exposed** | **17.9 ms** | **≈ 0** (side stream; `expert_tier.hpp:402`) |
| host assembly of the gathered bytes | **9.5 ms** | 0 (the copy engine or a zero-copy kernel read; no host staging) |
| who computes the missing experts | nobody — we fetch and compute on the owner's behalf | **the CPU pool, in parallel with the GPU** (`expert_tier.hpp:6-11`) |

**This is the whole of the difference on this axis, and it is not a byte-count difference.** They
move a quarter of the weight and hide all of it; we move four times as much and expose 60 % of it.
Both halves are actionable on our side, and neither requires adopting their partition policy.

### 3b.5 Distinguishing "moves weights every token" from "resident set + occasional refresh"

The brief asked for this distinction explicitly, and the evidence says **the second**:

- **Steady state is static.** Residency is fixed for the duration of a token — a device-resident
  `n_layers × n_expert` slot table built once and uploaded (`load/token_path.cpp:265-323`), so the
  hit decision runs **on the device** and no host step interleaves. A token does not re-deal the
  experts.
- **Refresh is periodic and off the critical path.** Swaps happen in *rounds* of `adapt-every`
  windows (`adaptive.md:12`, default 1 on a server, 4 with a split), issued *"between rounds, when
  the GPU is idle"* (`load/decode.cpp:123-135`), on a stream the engine documents as
  *"off the token path"*.
- **Consequence for the comparison:** the correct statement is *"their EP arm moves expert weights
  in periodic, overlapped refresh rounds of ≤ 64 MB/token, and moves none at all within a token"* —
  **not** *"moves weights every token"* and **not** *"never moves weights"*. Our `gather_experts`
  is the first kind: a synchronous, per-layer, per-token gather of exactly the experts the router
  just picked, inside the step.

That distinction is the one that matters, and it is a **scheduling** property, not a traffic one:
the payload is the same 2.6-2.83 MB NVFP4 blob, read from pinned host memory in both engines.

---

## 4. Per-token accounting, unit for unit

Scopes are stated on every row, because this project has been bitten three times by a rate whose
numerator and denominator came from different scopes (`run-log.md:1274-1275`).

### 4.1 Bytes per token

| | ours | theirs (EP/tier) | scope note |
|---|---:|---:|---|
| dense projections | 3.545 GB FP8, replicated per rank | **1.5 GiB Q6_K total**, on card 0 only in tier mode | theirs is 6.56 b/param; `pp4.md` §0, `docs/precision/…:30` |
| hyper-connections | inside the 7.26 GB BF16 budget | **170 / 367 / 564 MiB** int8 copies per stage (`pp4.md` §5, hc8) | theirs is int8 + 1 fp16 scale/32 |
| routed experts | 1.36 GB/token nominal (48 × 10 × 2.83 MB), **fetched as 268.2 MB/token over PCIe after pool hits** (96.8 slabs = 20.2 % of entries) | 48 × 10 × 2.83 MB = **1.36 GB** read, of which ~42 % main-card/peer VRAM, ~37 % pinned RAM (CPU), ~16 % file; **≤ 64 MB** of it crosses PCIe | ours: `run-log.md` stage 63; theirs: §3b |
| attention / GDN weights | inside the dense figure | inside the 1.5 GiB | — |
| KV (12 QSA layers) | FP8 KV | `int8`, 1,056 B/cell | `configs/*/basalt-ctl` |
| expert blob bytes **on the wire** | **268.2 MB** measured | **≤ 64 MB** (§3b.3 hard bound from their step time), and **0 within a token** (§3b.5) | the two engines move the same payload for different reasons |
| **byte floor per token** | **3.74 GB → 8.8 ms at 427 GB/s** (`morning-2026-12-04.md`) | **≈ 4.4 GB → 9.8 ms at 448 GB/s** (`pp4.md` §5: *"0.47 ms/layer … ~10.2 GB per window at 448 GB/s — about 4.4 GB per token"*, window = 2.33 tokens) | **the two byte floors are within 1.2× of each other** |

That last row is the whole finding: **they are at ~100 % of their byte roofline (9.5-9.7 ms/token
measured against a 9.8 ms floor) and our kernels alone are at 21 % of ours (42.27 ms against
8.8 ms), before the 28.8 ms we then spend not in kernels.** Their statement of the same fact, from their own instrument: MoE expert reads
`1.06 ms / 62 MB / 466 GB/s = **104 % of 448 peak — saturated**`, projections 344 GB/s (77 %),
hyper-connections 153 GB/s (34 %) (`pp4.md` §5, `2026-11-03 — kernel work`). Ours: 42.27 ms of
kernels against an 8.8 ms floor.

### 4.2 Time, scope by scope

Their own unit is a **window** that emits `T` tokens; ours is one token. Both are given at both
scopes, because a per-token rate whose window width is unstated is exactly the scope error this
project keeps repeating.

| ms per **window** | ours | theirs |
|---|---:|---:|
| window width | 1 token (no speculation) | T = 2.91 (prose, measured) / T = 1 |
| kernels (GPU work) | **42.27** | **22.67** at T=2.91 (`pp4.md` §5); **18.94** at T=1 (`16.14 + 2.80·T`) |
| expert fetch **exposed** | **17.3** (9.5 of it host assembly) | **≈ 0** — the copies are on a side stream (`expert_tier.hpp:402`) and the misses are computed by the CPU pool in parallel (§3b.4) |
| launch issue | **2.9** (1,758 launches, 2,915 µs) | ~0 (captured) |
| other host | **~8.6** | **0.68**, the CPU pool = 3 % of the window |
| drafter (outside verify) | 0 | **~1.5** |
| **window** | **71.08** | **24.56** at T=2.91 / **≈20.5** at T=1 |

Per **emitted token**: ours **71.08 ms** (T=1), theirs **10.5 ms** (24.56 / 2.33 —
`pp4.md` §5, which reproduces the `basalt-server.log` median of 96.7 t/s to within 1 %).

### 4.3 Decomposing the 6.9× decode gap — EP arm, after the correction

The comparison arm throughout is **their EP/tier mode** (96.7 t/s median, §1), not the split and
not the peer tier. The factorisation is unchanged in form; what changes is **what each factor is
allowed to mean.**

| factor | value | what it is, now | evidence |
|---|---:|---|---|
| (a) our non-kernel term | 28.8 / 71.08 → **1.68×** | ours is 41 % not-kernels; theirs is ~3 % + a hidden side stream | §4.2 |
| (b) kernel efficiency for the same work | 42.27 / 18.94 → **2.23×** | **no longer "we move the wrong bytes"** — both move blobs; theirs is 4× less and overlapped (§3b). What is left here is: per-kernel work at 21 % of our own byte floor vs their 104 % of HBM peak, **plus** the 4× traffic difference which is not separable from it at this level of instrumentation | §4.1, §3b.4, `pp4.md` §5 |
| (c) speculation | 24.56 / 2.33 → **1.93×** | unchanged | §4.2 |
| product | **7.2×** | vs measured **6.9×** | |

**What the correction does to (b), stated plainly.** If the traffic difference mattered on its own,
(b) would shrink by 4.2× and the product would come out near 1.7×; the measured gap is 6.9×. So
the 4× traffic difference is *not* worth 4× of wall time — most of it is already absorbed inside a
step that is HBM-bound on what it does read. The honest reading is:

- **the traffic difference is a contributor inside (b), not a factor beside it**, worth at most the
  1.4× that de-exposing our own fetch would return (§3b.4, P2's `decode` row);
- **(b) is dominated by kernel efficiency**: their MoE expert read runs at **104 % of HBM peak**
  (`pp4.md` §5), their projections at 77 %, ours at 21 % of our byte floor over the whole 42.27 ms.

### 4.3b The decomposition with each factor re-anchored

| question | answer | number |
|---|---|---:|
| how much of the decode gap is **not being in kernels**? | our 28.8 ms of 71.08 | **1.68×** |
| how much is **running the kernels slower than the memory can feed them**? | 42.27 ms of kernels against their 18.94 ms for a one-token window; 21 % of our byte floor, 104 % of HBM peak for theirs | **2.23×** |
| how much is **moving 4× more expert weight and exposing it**? | a contributor *inside* the 2.23×, not a factor beside it: 268.2 → ≤64 MB takes the exposed term from 17.3 to ~4 ms (71.08 → 57.8, **1.23×**), and full overlap alone takes it to 53.8 (**1.32×**) | **1.2-1.4×** |
| how much is **emitting more than one token per step**? | 2.33 tokens/window at their prose acceptance | **1.93×** |

**Execution efficiency inside the step is ~¾ of the decode gap; speculation is ~¼.** The
correction removes the byte-traffic alibi and leaves that split intact.

## 5. Where their step time actually goes, and what we lack structurally

**Is ours unusual at 60 % kernels?** Yes, and they say so about their own engine when it happens to
them. From `src/models/qwen4exp/measure/gpu_modes.cpp:80-88`:

> "In `--no-capture` those gaps are the host's launch latency and they are **proportional to the
> KERNEL COUNT** rather than to any work, so the no-capture stage shares are shares of kernel
> count — which is why the attention block, with the most kernels, looks like 55 % of the token
> there."

That is a description of our 71 ms step, written by the engine that fixed it. Theirs is measured
with `--gpu-only-full` (48 layer graphs + head, nothing else) precisely so that *"this is the
measurement that says whether the engine is host-bound or GPU-bound"* (`gpu_modes.cpp:75-85`).

**Launches per token.**

| | launches/token | note |
|---|---:|---|
| ours | **1,758** | `morning-2026-12-04.md` |
| theirs, per-layer loop | **96** | `session.hpp:391`: "the per-layer loop above makes 96 of them per token" (2 graphs/layer × 48) |
| theirs, token graph (tier mode) | **1** | `TokenGraph`, `session.hpp:391-401`; used whenever `hit_fn && !profile.empty() && !no_pool` (`token_path.cpp:265`) |

Their *kernel* count per token is the same order as ours (hundreds to ~1,000: hyper-connection
alone is "96 + 96 times per token" before `fused_gr` collapses it to 2 per layer —
`kernels/fused_gr.hpp:3-6`, "96 + 96" at `:5`). **The difference is submission, not kernel count** — which is exactly
why our "device-side dispatch, then graphs" ordering in `morning-2026-12-04.md:22-25` is right and
graph capture alone is not a lever.

---

## 6. Three buckets

### (a) Adopt in a week

1. **Right-size the three oracle-shaped scratch terms (I-051).** `[top_k]` combine, logits/head at
   requested positions only, `tokens_max` derived from the per-token term. 1.68 MiB/token →
   ~0.74 MiB/token is our own measured target (I-051); they sit at 0.307. **Unlocks the chunk; the
   chunk is the prefill lever.** Highest value per day of work in this document.
2. **Share one region between the attention half and the MoE half, sized `max`.** Same issue,
   separate change, independently cheap — and it is the one line (`max` instead of `+`) that they
   credit for *"a large part of what a prompt token costs … which is what lets a chunk grow"*
   (`layout.cpp:80-84`).
3. **Read the PLE table from the SSD, unbuffered, and never in RAM** (`--ple-io direct`, their
   config comment says why in as many words). Removes 51.2 GB of the load-side pressure that is
   one of our three 262k blockers.
4. **An `--gpu-only` style floor measurement.** 48 layer graphs and the head and nothing else, so
   we can state our own GPU floor the way they state theirs. Without it we cannot price P1 vs P4
   and will keep guessing.

### (b) A month

5. **Device-side route dispatch + device-resident residency table, then the whole-token graph.**
   Their order, and their reason: graphs are the *reward*. This is our I-097/I-019 path and the
   1.68× term.
6. **Make the expert fetch quieter, in two steps that do not need their partition policy.**
   (i) **De-expose it.** 268.2 MB/token at 8.93 GB/s is a 30.0 ms span of which 17.9 ms is exposed
   and 9.5 ms of that is host assembly; moving the copies to a side stream fed by a device-side hit
   list is worth **1.2-1.4×** on its own (§4.3b) and needs no coverage change. (ii) **Shrink it.**
   Their bound is ≤ 64 MB/token (§3b.3) because their resident set is chosen by **routing hotness**
   (`gpu_select.cpp:266-291`), not by expert index — the same bytes buy more coverage. **Do not
   copy their peer-rows path**: it is only free for experts a *peer* already holds, and in their
   own TIER line it is 78.3 % of lookups yet worth nothing unless coverage is already high.
7. **FP4 block-scaled tensor cores with their tile shapes at prefill** (`kTileTokens = 64`,
   128-row blocks, 16 experts/launch). Our M-001 says 39 % of peak; their authority says the shape
   is reachable.
8. **Speculative decoding** (L7). Worth **1.93×** of their observed advantage and quality-neutral
   by their own gate (275/275 prompts identical, every logit row bit-identical —
   `docs/precision/qwen38-flash-next.md:11`). Note their caution: a deep *draft chain* pays
   acceptance risk per link, so measure, do not assume.

### (c) A genuine trade we refused, and should not copy

9. **Q6_K dense at decode (1.5 GiB).** We closed our ceiling at FP8 weights / FP8 KV / native
   4-bit experts, and our own quality gate is calibrated there (KL `9.0522e-3`, top-1 9/10). Their
   own numbers price Q6_K at **−0.0072 KLD / +0.82 top-1 against BF16**, i.e. measurably worse than
   Q8_0's −0.0014. It is a real speed lever (~1.3× on the dense read) and it is a quality trade
   their published table shows they took knowingly. **Do not adopt without the supervisor's
   quality call**; the numbers are in §2/P5.
10. **int8 hyper-connections (`hc8`).** Same class: a 4× byte reduction on a term that is 34 % of
    HBM peak on their card. Worth measuring, not worth assuming.
11. **`--route-prior` / `--route-tail-skip` / `--relaxed-drafting`.** Lossy routing shortcuts,
    off by default on their side and named in a start warning (`docs/models/qwen38-flash-next.md`
    "Lossy flags"). **Not for us.**
12. **Their 32,768 chunk on a split.** It measures **971 t/s** — an 11× collapse from borrowing
    64-68 % of each stage's expert cache and falling through to the SSD (`pp4.md` §5, PP4-3). The
    chunk is only free when the scratch comes from somewhere other than the expert cache.

---

## 7. What we should change in our own measurement discipline, having read theirs

Three practices on their side that we do not have and that made this analysis possible:

1. **A pure-GPU floor flag** (`--gpu-only-full`) whose only job is to answer host-bound vs
   GPU-bound, and a companion `--graph-only` that launches pre-graphs only (`gpu_modes.cpp:75-98,
   226-260`). Our 42.27/71.08 split came from an audit instrument, not from a floor measurement.
2. **Six named per-token host accumulators** (`PLE, embed, LAYERS, head, readback, sample`) printed
   as "sum X of Y ms" (`src/models/qwen4exp/cli/report.cpp:29-33`). Their comment is the lesson:
   *"That measurement never enters the token loop, so it excludes all six of these: non-layer work
   that is a sizeable part of the token and is not the pool."*
3. **A numerator/denominator scope check built into the report**: *"the denominator is the
   positions the pool actually ran on, not the decoded tokens … accumulating `cpu_ms` over prefill
   and then dividing by `decoded` inflates this figure"* (`report.cpp:36-40`).

---

## 8. `NOT VERIFIED` — everything inferred rather than read

1. **Their dense parameter count (2.13 B) and therefore the 6.56 b/param derivation of "1.5 GiB".**
   The 1.5 GiB is quoted from `pp4.md` §0; the bits/parameter figure is my arithmetic against the
   geometry in `layout.hpp:30-56`. What *is* read: Q6_K is the default dense format
   (`docs/models/qwen38-flash-next.md:10`) and Q8_0 is the alternative (`docs/precision/…:30`).
2. **Their tokens-per-window in the EP/tier log (2.3-3.0).** The `dl=` field is not present on the
   `done` lines in `basalt-server.log`; the figure is imported from their prose fixtures on the
   *split* (`pp4.md` §5). The `acc=` values (p50 ≈ 70 %) are read from the log.
3. **The per-token GPU/non-GPU split for their EP/tier arm specifically.** The 102 %/3 %/0.00 ms
   decomposition is measured on the **4-card split** at T=2.33 (`pp4.md` §5). I could not find a
   per-token phase table for tier mode in the log.
4. **Their per-token PCIe byte count in EP mode.** I could not read it: `basalt-server.log`
   contains no `TIER` line (it is emitted by `ExpertTier::report`, `expert_tier.cpp:1559-1571`,
   which this log never reaches), and the counter that does exist reports **lookup shares, not
   bytes** (`:1562-1565`). The figure in §3b.3 is a **hard upper bound derived from their step
   time**, not a measurement: `10.34 ms × 6.2 GB/s = 64.1 MB`. The true value is lower, possibly
   far lower — a spilling boot (`hit` p10 92.6 %, 126 requests with `pcie` up to 73.9 %) moves much
   more than a settled one.
5. **The row-exchange volume of their peer path (~2.4 MB/token).** Derived from 10 rows × 2560
   floats × 48 layers × the peer's share of experts. Their `pcie=` metric counts only `kind 1`, so
   it does not measure the row path either.
6. **How many of their `adapt-swaps 96` actually fire per round.** The setting is a **cap**; the
   source's own `adapt` lambda only swaps an expert *"routed clearly more often"* than its victim
   (`load/decode.cpp:123-135`), so 96 × 2.6 MiB × 2 = 499 MiB per round is a ceiling no measured
   rate on this box could sustain (it would exceed the whole step time on a 6.2 GB/s link).
7. **Our own per-rank split of the 3.74 GB floor** (how much is dense vs experts vs head per rank
   under TP=4). Taken from the published floor figure, not decomposed by me.
8. **Whether their prefill applies the 2,051-cell QSA selection per row.** `layout.cpp:290`
   allocates `T · cap` selection ids, which implies yes; I did not read the prefill attention call.
9. **`MAXBLOB = 2.832 MB`.** From `pp4.md` §0's 64.8 GiB / 24,576. The exact per-layer blob size
   lives in the pack's `experts.layout` section, which is in `models/` and was not read.

## 9. Artefacts that would answer what is still open

- **A per-token phase table from their EP/tier arm** — one `basalt generate --stats` run, or the
  engine's own log (`~/.cache/basalt/<hash>/engine.log`) from a tier-mode session. Would settle
  §8.3 and turn §4.2's `18.94 ms` from a fitted model into a measurement.
- **Their `dl=` field in the server log** (a one-line change on their side, or a `--decode-timing`
  run). Would settle §8.2 and therefore how much of the 6.9× is speculation.
- **The pack's `experts.layout` header** (text, a few KB, not the weights). Would settle
  `MAXBLOB` exactly and make §3.1's ring term exact.
- **A `TIER final:` line from a Qwen tier-mode session.** This one artefact would replace §3b.3's
  bound with a measurement, because it reports the VRAM / second card / **bus copy** / CPU split of
  lookups **and** the `promoted`/`dropped` counts (`expert_tier.cpp:1562-1565`). It is printed by
  `ExpertTier::report` and is absent from `basalt-server.log` only because that log never reaches
  the call. One clean `SIGTERM` of a tier-mode server, or any run with `--stats`, would produce it.

---

## 10. One-paragraph answer to the question that was asked

Basalt is faster because **its step is a captured graph whose kernels run at the HBM roofline and
whose paging happens on a side stream, emitting 2-3 tokens per step** — not because it avoids
moving expert weights. It moves them: promotions, adaptive swap rounds and prefill staging all put
2.6-2.83 MB NVFP4 blobs on the bus, and their own docs say so. What it does do is move **≤ 64 MB
per token** against our **268.2 MB**, keep the resident set chosen by **routing hotness** rather
than by expert index, and **hide all of it** — while our `gather_experts` is a synchronous
per-layer gather with a 30.0 ms link span, 17.9 ms exposed, inside a 71.08 ms step that is 41 %
not-kernels and whose kernels run at a fifth of our own byte floor. The prefill gap is mostly chunk
(27× available, of which some is blocked by a `[512][token][hidden]` combine and a full-vocab logits
row their design simply does not allocate); the decode gap is 1.68× of host term, 2.23× of kernel
efficiency and 1.93× of speculation, with the expert-traffic difference a 1.2-1.4× contributor
inside the second. The layer split, the 50 KiB hand-off and the prefetch policy are all real and
all second-order.
