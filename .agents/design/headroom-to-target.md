# Headroom to the target — what FP8 dense actually buys, in ceiling terms

The question this answers: not "is 14.6 % good", but **how much of the gap to 150 tok/s decode does it close, and what does the
remaining gap consist of.** Inputs are measured, not assumed: HBM roofline **427 GB/s**, dense bytes **4.79 GB/token BF16** (3.515 dense + 1.271
`lm_head`) halved to **2.39 GB** by FP8, expert weights **480 selections × 2.76 MB = 1.32 GB/token**, QSA-capped KV **~25 MB** (12 layers × 2,051 keys ×
2 kv heads × 256 × fp8, K+V).

## The ceiling, which is the only thing FP8 changes

| | bytes/token | roofline time | **ceiling** |
|---|---:|---:|---:|
| BF16 dense | 6.14 GB | 14.37 ms | **69.6 tok/s** |
| **FP8 dense** | **3.74 GB** | **8.77 ms** | **114.1 tok/s** |
| FP8 dense + EP=4 (experts ÷ 4) | 2.75 GB | 6.44 ms | **155 tok/s** |
| *target* | *2.85 GB* | *6.67 ms* | *150 tok/s* |
| *bar (basalt, measured)* | 3.98 GB | 9.32 ms | *107.4 tok/s* |

**So FP8 dense does not buy a percentage; it moves the hardware ceiling from 70 to 114 tok/s (+64 %).** That is the whole of its value, and it is
decisive at the strategic level: **at BF16 dense the bar is unreachable on one card** (69.6 < 107.4), and with FP8 it is reachable. In that sense FP8 is
an enabler, not an optimisation.

It is also **not sufficient**: 150 tok/s needs 2.85 GB/token and FP8 alone reaches 3.74 GB — 31 % over. The remaining 0.89 GB is the expert set, and it is
recovered only by spreading experts across cards (**EP=4 → 2.75 GB → 155 tok/s**), or by amortising them across tokens (**MTP/speculation**, which
multiplies tokens per pass rather than shrinking bytes).

## Where the current 12.9 tok/s sits

Measured decode is **77.6 ms/token = 12.9 tok/s**, which is **8.9× the FP8 roofline**. So the campaign's remaining gap is **efficiency, not bytes** —
and the two terms that account for most of it are already attributed:

| term | measured | share of 77.6 ms | what fixes it |
|---|---:|---:|---|
| exposed expert fetch | 33.5 ms | 43 % | residency (the 262k/EP=4 plan); the link is saturated, so only fewer bytes or more cards |
| routed-expert GEMV | ~17.8 ms | 23 % | **17.5 % of roofline** — the kernel, not the data (tensor cores or a roofline read) |
| router + shared expert (f32) | ~9.5 ms | 12 % | **14.7 % of roofline** — worst family in the engine |
| dense (FP8 now) | ~6.8 ms | 9 % | already ≈ its byte floor |
| everything else | ~10 ms | 13 % | PLE, silu, hyper, indexer, lm_head |

Note the shape of that: **dense — the thing FP8 fixed — is now 9 % of the time**, and the two terms above it are a saturated link and two kernels running at
a fifth of what the memory system can deliver.

## What that means for the order of work
1. **FP8 dense: feature-gated, ceiling-raising, keep it.** Not a default flip on quality grounds — on the grounds that it is the difference between a
   reachable bar and an unreachable one.
2. **The 43 % fetch term needs residency, not a faster kernel.** At 262,144 with the expert set resident on four cards, this term goes to zero; the
   coupling is why "make it fast, then make it big" eventually inverts — the big configuration is what makes decode fast.
3. **The two low-efficiency kernels are the only 8.9× that is ours to fix on one card.** A roofline expert GEMV and a roofline router/shared path would take
   27 ms to ~7 ms, i.e. 77.6 → ~57 ms (−27 %) with no new memory and no quality trade.
4. **MTP is the multiplier past the byte floor** — it is what turns 114 into 150+ once the per-token bytes are as small as they can get.

## Caveat on the arithmetic
Everything above is arithmetic from **measured** bandwidth and **measured** bytes. This campaign has had four arithmetic errors (a stale binary read as a
code defect, an aggregate count over a per-rank denominator, an infinity norm compared with an RMS, and a round-trip bar a correct block cannot meet), so
the ceiling figures should be read as **bounds with their inputs stated**, and re-derived if the byte model changes — not as predictions of what the engine
will do.

## UPDATE (I-096, measured): the balance flipped — decode is now paced by fetch and host, not kernels

The grouped decode expert GEMV took its family from **18.2022 → 7.3946 ms (2.46×)** and from **17.1 % → 42.0 % of roofline**, and decode went **77.633 →
77.500 ms/token (−0.17 %)**. **12.7 ms of kernel time left the audit and none of it left the step.** The step's kernels are now **42.27 ms of 77.5**, paced by:

| term | measured | note |
|---|---:|---|
| expert fetch | **33.4 ms** (268.2 MB at 8.0 GB/s, **17.5 ms exposed**) | the link is saturated; only fewer bytes or residency helps |
| host per-layer route readback | **~540–630 µs × 48 = 26–30 ms** | masked while the GPU was saturated; **exposed now** |

**This reverses stage 51's conclusion, and the reason is a changed condition, not a changed mind.** When kernels filled the step, host-blocked time was
overlapped and I-068's device-side dispatch was refuted on that basis. Kernels are 55 % of the step now, so host time is wall time again. I-068 must be
**re-measured**, not re-argued.

### Re-ranked levers, in the new order
1. **Residency (EP=4 / the 262k plan)** — kills the 33.4 ms fetch term outright, and takes the ceiling 114 → 155 tok/s. This is the "big" move that makes
   decode fast, exactly as the ceiling arithmetic said.
2. **Remove the per-layer route readback from the critical path** (device-side dispatch / async ids) — 26–30 ms of exposed host time, no memory cost, and the
   condition that refuted it no longer holds.
3. **Kernel work on decode is now exhausted for wall time.** Two families were made faster tonight (attention −13.1 % of the chunk, expert GEMV 2.46×) and the
   wall has stopped responding, because what remains is a saturated link and a host round trip.
4. **Router + shared f32 (14.7 % of roofline, ~9.5 ms)** — still worth doing for **energy** (the grouped change cut J/token 2.6 % with no wall change), but it
   is no longer a wall lever.

## RESIDENCY: SHELVED (user decision, 2026-12-03)

Recorded because it changes the path to 150 tok/s: **the competitor reaches its bar with a lot of CPU-offloaded experts**, so residency is not the
mechanism that matters, and the 33.4 ms fetch term is something to make **cheap** rather than something to eliminate.

What that retires: the requant ladder as a prerequisite (MXFP4 per-32 would have been an unapproved quality trade plus a ~66 GB artifact), the
multi-rank EP execution path, and the DRAM/CPU tier as a *residency* rung. What it does **not** retire:

- **The fetch term is now the target in its own right**: **268.2 MB/token** at 8.0 GB/s, **17.5 ms exposed**. For comparison the competitor is
  described at ~130 MB/token (~90 % hits); we are at 80 % — so **hit rate is the first-order lever**, and tonight's FP8 change already moved the pool from
  1,896 to 3,174 slots.
- **Offload is a design choice to be measured, not assumed**: their cost model implies serving cold experts where they already are, which is our recorded
  L5 idea (compute cold experts on the idle CPU: 14 invocations/token × 2.4 MB from DDR4 at ~40 GB/s) rather than PCIe→VRAM→GPU.
- **Layer-sharded KV (I-042)** is still required for any 262,144 measurement, independent of residency.

**CORRECTED BY MEASUREMENT (stage 67, I-098).** That paragraph was wrong about the readback. A route audit that splits the 540–630 µs into copy, sync and
device span shows the **copy is 1 µs**; the rest is the host blocking in `cuStreamSynchronize` while the **device finishes its own layer**, with
**sync < span on 47 of 48 layers** — the host is *ahead* of the device, not behind it. So the readback sits **inside** the 42–56 ms device span rather than on
top of it, and removing it hands back nothing. That is stage 51's lesson re-measured (host-blocked time is not wall time), and it was repeated here anyway.

Measured decomposition: **75.7 ms = 42.27 kernels + 17.3 fetch exposed + ~16 ms of per-layer host work the device does not cover**, of which **13.4 ms is the
tier's host-side assembly alone**. Graphs attack launch issue, not that assembly.

Also corrected: **MTP's draft pass is 867.0 MB per token, not 55.6 MB** (23.2 % of the step, not 1.5 %), because a draft needs its own read of the shared
`lm_head`, which is **73.4 %** of the pass. k=1 is 1.08× at 70 % acceptance, hard ceiling **1.27×**; a restricted 32k draft vocabulary cuts the pass to
314.3 MB. So MTP is a multiplier **conditional on pruning the draft head** — the skill's own recorded remedy, and the one thing this checkpoint does not
ship.

Ranked path to 150, revised: **fix the dead host-launch instrument** (the only thing that measures the 16 ms) → **the 13.4 ms tier assembly** (graph-proof) →
**the 17.3 ms exposed fetch** (EP=4 divides it four ways; I-097, queued) → graphs for launch issue → **MTP with a pruned draft vocab**, gated on
`mtp-feasibility.md` §7. EP=4 residency stays parked, not rejected.

### Clarification from the user (2026-12-03): basalt is **pipeline-split**, not EP, with a hot expert cache
Its expert-parallel path exists but is **not tuned for this hardware**. So the bar we are chasing was reached by splitting **layers** across cards and
keeping a **hot expert cache** — and an EP implementation done properly for four 5060 Ti's is a place we can plausibly beat it rather than match it.

**That re-opens EP as a fetch-scaling move, which is a different thing from residency:**

| | pool coverage of the set it must serve | fetch per token | link | wall fetch |
|---|---:|---:|---|---:|
| replica (now) | 3,174 of **24,576** slabs = **12.9 %** | 268.2 MB | one link at 8.0 GB/s | **33.5 ms** |
| **EP=4** | 3,174 of **6,144** per-rank slabs = **51.7 %** | **67.0 MB per rank** | **that card's own link** | **≈ 8.4 ms** |

Scope of the two numbers, stated because a rate whose numerator and denominator come from different scopes is the recurring error in this project: the
**268.2 MB/token is per rank** — in replica every rank holds the same weights, so every rank fetches its own copy of the same ~97 cold slabs, and 268.2 MB ÷
8.0 GB/s = 33.5 ms is that rank's own span on its own link (the box is one x16 bifurcated four ways, so each card sees roughly a Gen4 x4 link — the figure
`multi.zig` records as 7.2 GB/s). The EP row below is therefore a per-rank division of work already done four times over, and it is **conservative** because it
assumes the hit rate stays at 80 % when a rank's pool would cover 51.7 % of its shard instead of 12.9 %.

Two independent wins, neither of which needs more VRAM or a new quantisation:
1. **Four times the coverage** per rank for the same pool bytes — 12.9 % → 51.7 % of the shard a rank actually serves.
2. **Four links in parallel.** The PCIe aggregate is per-card here, so dividing the fetch across ranks divides the wall time by ~4.

And the resident-set problem that made EP look expensive disappears: each rank only has to *hold or fetch* its own 6,144 slabs, not all 24,576. Residency
(holding the lot) stays shelved; EP (serving a quarter of it per card) does not.

Cost is unchanged and it is the real work: the multi-rank execution path (dense TP collectives, EP dispatch/combine of the token activation, row-split
`lm_head`), plus the `.expert` plan's `StateArenaFull` refusal is unfixed. The design doc's own budget says ~1 MiB/token of collectives — 50 µs of bandwidth
but **1–1.5 ms of latency** if issued naively, which is why the two all-reduces must be batched into one per layer.

## CEILING CHANGE (user decision, 2026-12-04): **HC8 — int8 hyper-connections — is approved**

> "HC8 is a minimal quality loss, it can be on the table for us."

**What it is**: the hyper-connection tensors (`input_mix_weight_up/down`, `block_inject_weight`, `hc_norm`) at int8 with one fp16 scale per 32 elements, instead of
BF16. Measured against our own manifest: **1.320,796,160 B total**, and the family is read in full every token, so it is **≈1.27 GB/token** at BF16 — which matches the
measured **6.32 ms at 47 % of the byte roofline** (floor 2.97 ms).

**Why this is the best single kernel win on the board:**

| | bytes/token | floor | at 47 % | after HC8 + roofline |
|---|---:|---:|---:|---:|
| hyper-connections now | ≈1.27 GB | 2.97 ms | **6.32 ms** | — |
| with HC8 (half the bytes) | ≈0.66 GB | 1.55 ms | 3.30 ms | **≈1.7 ms** |

So **≈−4.6 ms of the 42.27 ms kernel total**, which is larger than closing the router + shared expert to roofline (−6.1 ms is the family total, but router is also a
shape problem), and it is a *pure dtype* lever with no arithmetic change beyond the dequant.

**The ceiling is therefore: FP8 weights · FP8 KV · native 4-bit experts · int8 hyper-connections.** Still refused: **FP8 activations** (W8A8 — nobody has approved it),
and **dense→NVFP4** (rejected earlier on quality). HC8 sits between them: it is a weight-only change on a family that is 1.5 % of the model, with a per-32 scale block.

**The evidence bar stays the same**: dtype-derived tolerance stated with its reason, the KL gate at short context (`9.0522e-3` today, top-1 `9/10`), ids exact, and the
chunk size carried on every quality number (§7i).
