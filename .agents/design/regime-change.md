# Regime change: a device-paced int8 engine. The old structure is not a base to improve.

User, 2026-12-06: *"I'm after regime change. I literally don't care about what's already been written."*

## What is thrown away
- **The host-paced forward.** 87,179 launches per 4,096-token chunk, 48 synchronous per-layer round trips, a routing decision that leaves and re-enters the device.
- **The per-family GEMV zoo.** `gemv_nvfp4_f32_split_rows`, `gemv_fp8_rows_tiled`, `_f32x`, `gemv_fp8_rows_hmma*` — eight shapes, each capped by its own shape, 76 % of the wall in the largest one.
- **The four-rank scaffolding** wrapped around a path that measures as a replica (`11.2999` one card against `11.3026` four).
- **The env-var default dance.** A structure where the shipped configuration is a footnote to the measured one.

## What survives, because it is measurement rather than structure
`core/src/ref/` (the fp32 oracle), the KLD gate in basalt's units, `real_quality`'s gated arms, the ledger with ids/hash/chunk provenance, `tools/gpu-lock.sh`, the checkpoint layout knowledge, `tools/invariants.py`.

## The new engine
1. **One dispatch authority, on the device.** One launch (or one captured graph) per forward. The expert work queue, the routing decision and the slab prefetch all live on the device; the host issues work and collects a result. A per-forward wall must not depend on the token count through the *host*.
2. **One matmul family, quantisation-parameterised.** int8 × int8 → int32 with a per-block float scale applied after — the same kernel serves decode (M=1, integer dot) and prefill (M batched, `mma.sync.aligned.m16n8k32...s8.s8.s32`). Shapes differ by tile, not by kernel identity.
3. **Weights: NVFP4 → int8 at load, losslessly** (an e2m1 magnitude ×2 is an integer), scale factored out. **Activations: int8 per 32-block** — the only lossy step, and the competitor's own.
4. **Expert streaming as a device pipeline.** A prefetch ring the device drives, so the 7.11 GB/s slice stays saturated without the host in the loop. Streaming is the physical constraint (63.3 GiB of experts against a 16.6 GB card) and the engine is built around it rather than on top of a residency story.
5. **KV int8 with per-block scales**, measured against bf16 on the KLD gate before it ships.
6. **Targets are measured, not projected.** Success is: prefill ≥ 4× the current 10.52 ms/token, decode ≥ 4× the current 70.73 ms/token, KLD at or below basalt's 0.05568, all on one card. Anything less is not a regime change.

## Non-negotiables
- Every number carries ids, hash, chunk, context and `warmup 12`; voids are reported as voids.
- `ref/` is the oracle; integer paths must be bit-identical where the arithmetic makes that possible.
- A gate to `tier FULL` before anything is called done.
- **No projection is quoted as a result.** This document exists because six projections in one night were wrong in the optimistic direction; the new engine is measured step by step or not claimed at all.

## Decision 1 — how the fetch stops needing the route (lane DO, 2026-12-06)
**Shipped: device-initiated fetch (C).** A fetch kernel reads pinned host slabs into VRAM off a device work queue, so the host is not the fetch engine and `route_ids` loses its last shipped
consumer. Approved as the structure; (B) — a device-written request ring the host consumes without a sync — is **rejected** because deleting the synchronise while still consuming the value is a
re-spelling, not a deletion.

**Interim: address-ordered iteration (A), prefill only**, gated on a *measured* fetch-set comparison (the estimate and the measurement disagree: 14,695 slabs ≈ 40 GB measured at chunk 4,096 against
512 owners × 48 layers × 2.7 MB ≈ 66 GB by arithmetic) and **never at decode**, where it is 51× the fetch. The policy threshold is encoded, not assumed.

**The finding that matters more than the choice:** the fetch pool is **10 slabs** because `loaded.zig:3496` sizes it as `min(free/stride, top_k)` and the arena leaves ~40 MB free after load. A
streaming engine must **reserve its pool deliberately** and state the number; what is left over after the arena claims the card is not a policy. Int8 weights double the slab bytes, so the reserve is
chosen with that in mind.

**Broken instrument on main:** `perfbench --scenario moe --layer 0` → `MoE block failed: an index was past the end`, at 4,096 and 448 ids, both `warmup-failed`. Acceptance for the host term comes from
`kernel_audit.zig:428`'s `host launch time N us`, which reports the term positively rather than by subtraction.

## Decision 2 — the bandwidth arithmetic forbids materialised int8 weights, and it decides the card count
Measured inputs: **40.7 GB** of expert fetch per 4,096-token chunk (lane DK), **7.11 GB/s** per PCIe slice (measured), four slices. Nothing below is a projection; it is
division.

| weights as stored | cards | aggregate BW | fetch time/chunk | fetch-bound prefill |
|---|---:|---:|---:|---:|
| **FP4 (4-bit)** | 1 | 7.11 GB/s | 5.72 s | **716 t/s** |
| **FP4 (4-bit)** | 4 | 28.44 GB/s | 1.43 s | **2,862 t/s** |
| int8 (requant in memory) | 1 | 7.11 GB/s | 11.45 s | 358 t/s |
| int8 (requant in memory) | 4 | 28.44 GB/s | 2.86 s | **1,431 t/s** |

Basalt's **2,298 t/s** needs **1.78 s** per chunk: **22.8 GB/s** with FP4 weights (3.2 slices), **45.7 GB/s** with int8 weights (**6.4 slices — we have four**).

**Two conclusions, both forced:**
1. **Weights stay 4-bit in memory.** The requant to int8 must happen **inside the kernel**, per tile, in registers or shared — never materialised. Materialising doubles the bytes and
   makes the target arithmetically unreachable on this machine, no matter how good the kernel is.
2. **Beating 2,298 t/s needs all four PCIe slices.** One card's fetch floor is **716 t/s** — real (7.5× today's 95) but not basalt. The four cards are needed as **aggregate
   bandwidth**, not as compute parallelism: every slice must serve expert fetches.

So the order is: single-card structure and kernels first (it is where correctness and the per-token cost live), and **the four-card bandwidth structure is the prefill target's
prerequisite, not an optimisation on top of it.** "Single-GPU first" was right for structure and wrong as a statement about where the prefill number comes from.

## Decision 3 — the bandwidth answer, and two lanes that had to be stopped
**Four slices aggregate.** Measured on a quiet box, concurrency proven by comparison rather than assumed: **7.110 GB/s serialised vs 28.094 GB/s concurrent = 3.95×** (2,770 KiB slab, wall 0.511 s → 0.129 s); at 64 MiB, 7.214 vs 28.786 = **3.99×**. Per-slice at four: 7.018–7.198 GB/s. No contention.

**The arithmetic closes with 19 % of slack:**
| weights | need for 2,298 t/s | ceiling | verdict |
|---|---:|---:|---|
| **FP4 (4-bit)** | **22.83 GB/s** | 28.07 | **81 % utilisation — reachable** |
| int8 in memory | 45.67 GB/s | 28.07 | **163 % — impossible** |

**The requant is lossless on real weights** (`core/src/weights/expert_int8.zig`, committed `ed9b56c`): 14,745,600 weights, **0 non-zero mismatches**; products **0 differing bits**; integer dot **0 mismatches over 4,096 blocks** across four summation orders. The block scale folds **once per 16 elements after the int32 accumulator** (worst 8.0e-8; per-element folding 1.762e-4, 2,190× worse).

## The orchestration failures, recorded because they cost the only GPU
1. **Lane DN was briefed with two coupled deliverables** (price the MMA *and* measure the dequant), so it built the kernel and debugged `prmt`/nibble-unpacking for an hour instead of pricing. **One number per lane.**
2. **My briefs said "gate to `tier FULL` before done",** so DN ran **three full gates** (~30 min of a one-GPU machine) while the box sat idle and the decisive measurement went untaken. Gates are for shipping; a lane whose deliverable is a *measurement* must be told not to gate at all.
3. **Killing a subagent's children is whack-a-mole.** Its queued command re-spawns the tree; only interrupting the *run* stops it. And a killed gate leaves a `real_checkpoint_gate.py` survivor holding the lock fd, so the box reads idle while the lock says held.
**Rule: a lane gets one deliverable, no gates, and an explicit prohibition on test suites.** Lane DM — briefed that way — produced the lossless proof, the dequant spec and the bandwidth table in one pass.

## The price — measured, and it clears the bar (lane DP)
`mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32` on `sm_120a`, plain 64×64×32 tile, no TMA, no warp specialisation, single-buffered shared.
Shape: `C[4096×640] = A[4096×2560] int8 @ W[640×2560]ᵀ`. Instrument: `tools/bench/mma_price.cu`.

| M | ms | TFLOP/s | expert family ms/token | serialised with the fetch |
|---:|---:|---:|---:|---:|
| 1024 | 0.0840 | 39.95 | 0.0945 | — |
| 2048 | 0.1437 | 46.72 | 0.0808 | — |
| **4096** | **0.2777** | **48.33** | **0.0781** | **1.43 + 0.32 = 1.75 s/chunk = 2,340 t/s** |

**Against the bar of 2,298 t/s, the MMA is 22 % of the fetch it must hide under — and that is with zero overlap.** A pipeline that overlaps fetch and compute lands near **1.5 s/chunk
≈ 2,700 t/s**. Today's expert family is **8.00 ms/token; this is 0.078 — about 100× cheaper**, and the arithmetic of the whole forward changes with it.

**Two qualifiers that must travel with the number:**
1. **48.33 TFLOP/s is a plain tile.** The plan's FP4 peak (192.5 TF) implies an int8 class rate several times higher, so this is a floor and it can only fall in time. The decision does not
   depend on it falling — it already clears.
2. **These M are chunk sizes. Nothing here prices M = 1 decode**, which is a latency/GEMV question and a different kernel. The decode number is not implied by this table and must not be read
   from it.
3. Widening measured separately: **1.384 µs per expert per projection** (upper bound; the arms were VRAM-read-bound at 452.7 GB/s so the true cost is bracketed 0.12–1.38 µs).

## Decision 4 — the transport stays on the copy engine; the device decides (lane DO's measurement)
`slab_fetch` works: a kernel reading device-mapped pinned host memory into VRAM with per-block fences and arrival counters, correctness-verified (`expectEqualSlices`, zero timeouts), gated
to `tier FULL` (516 s). **And it measures 6.643 / 6.661 GB/s against the copy engine's 7.157 / 7.171 — 92.8 %, twice independently.**

That 7 % matters less than what it implies: **a kernel fetch spends SMs, and the SMs are where the int8 MMA lives.** The two candidate pipelines, priced with the measured MMA (0.32 s/chunk)
and fetch (1.43 s/chunk):

| transport | overlap | s/chunk | t/s |
|---|---|---:|---:|
| **DMA, copy engine** | free — SM untouched | **1.43** | **2,864** |
| kernel fetch | none — SM busy copying | 1.75 | 2,341 |

**So the transport should stay `cuMemcpyAsync` on the copy engines, and the *decision* should be device-side.** Concretely: the device writes the slab list and an arrival counter to mapped
host memory (DO's machinery, reused), the host issues `cuMemcpyAsync` per slab **without blocking on the compute stream**, and the device consumes when the arrival counter says it landed. That
is device-decided and host-issued, which beats device-fetched by **523 t/s** because the copy engine is free hardware that a kernel would replace with SM cycles.

This revises Decision 1: **(C)'s mechanism is kept as the fallback, not the shipped transport.** (B) — which I rejected earlier as "a re-spelling" — turns out to be the correct engineering
once the transport is priced, because the thing to eliminate was the *blocking sync*, not the *copy engine*. The rejection was right about the sync and wrong about the transport, and the
measurement is what separates them. **Both stay available; the end-to-end number chooses.**

## Decision 5 — the host wait is the device backlog, and the copy table proves nothing (lane DO, measured)
The route mailbox was built and measured against the download path, same arm, both real:
| arm | wall | ms/token | host-blocked | barriers |
|---|---:|---:|---:|---:|
| download (today) | 43,074.954 ms | 10.516 | **23.68 s** | 1,650 |
| mailbox (device publishes) | 43,084.847 ms | 10.518 | **0.49 s** | 1,602 |

**Wall delta +0.023 %, with disjoint p10–p90 bands — a real 10 ms regression.** And the host term: **480,252 µs/layer draining vs 479,983 µs/layer spinning.** The wait did not shrink; it moved.

**What that settles:**
1. **The 23 s of "host blocked" is not a sync cost — it is the compute stream's queue depth.** The publish kernel is queued after the router, and the router is behind every earlier layer's MoE, so both the drain and the spin wait on the *same backlog*. **A reader of the copy table would score this as a 23.7 s win (−97.9 % host blocked, barriers 1,650 → 1,602) and the wall would not move at all.** That is the third time a copy-table figure has been read as a wall figure, and this is the cleanest demonstration of it in the project.
2. **The device is at 99.912 % SM utilisation**, MoE lap 32.95 s of a 43.08 s chunk, fetch fully overlapped (span 0.8 ms/token, exposed 0.0 ms, host assembly 0.5 ms). **Nothing on the fetch or handoff path is exposed while the GEMV zoo owns the SMs.** The premise "the fetch and the host turnaround are now the entire problem" is **true only after the int8 MMA lands** — the ordering matters, and I had it backwards.
3. **The mailbox costs 10 ms and the cause is quantified**: 1,536 uncoalesced 4-byte kernel stores into mapped host memory per layer ≈ 0.2 ms/layer ≈ 29 MB/s. **A kernel writing u32s to host memory is the wrong instrument**; a device-published list must be vectorised or issued by the copy engine.
4. **`slab_fetch` is exonerated** — it was never on the critical path, so its 7 % is irrelevant until the MMA frees the SMs.

**Consequence: the critical path is the int8 MMA, and nothing else.** Only after the MMA replaces the GEMV does the host term expose, and then the removals are (A) route-independent address-ordered fetch at prefill (1.63× the bytes, and the fetch has the headroom) or a device-side fetch. **The mailbox is the control that proves the term survives a transport swap** — keep it as such and do not ship it as a win.

## The expert kernel — measured, and the 76 % term is 58× cheaper (lane DQ)
`core/src/kernels/expert_int8_mma.cu`: 4-bit weights read as packed NVFP4, widened to int8 **in shared** through a 256-entry pair table, `m8n8k16...s8.s8.s32`, one scale multiply per 16-element
block after the int32 accumulator, **device-resident expert list**. Plus `expert_int8_silu_mul_quantize`. **3 launches per layer, 144 per chunk, against 1,152.**

| arm | TFLOP/s | ms/token | × priced 78.1 µs | × today 8.00 ms |
|---|---:|---:|---:|---:|
| price, no widening/epilogue (DP) | 48.33 | 0.0781 | 1.00 | 102× |
| **this kernel, real** | **27.64** | **0.1366** | **1.75×** | **58.6×** |
| epilogue dropped (control) | 31.40 | 0.1202 | 1.54× | 66.5× |
| balanced grouping 512×64 | 22.35 | 0.1689 | 2.16× | 47.4× |

**Arithmetic on measured parts, not a projection:** today is 10.52 = expert **8.00** + other **2.52**. Substitute the measured kernel: **2.52 + 0.137 = 2.66 ms/token = 376 t/s**, from 95.
**This is composition of two measurements, not a wall measurement — it must be confirmed by wiring the kernel into the forward.**

**And it says where the next 8× is:** to reach 2,298 t/s (0.435 ms/token) the **non-expert term must fall from 2.52 to 0.30 — 8.4×**. The largest single piece of that is now
**`ew_hyper_mix_bf16_tiled` at 17.45 % of the old wall = 1.84 ms/token**, which becomes the dominant term the moment the expert kernel lands.

**Note the grouping result:** balanced 512×64 grouping is *worse* (22.35 vs 27.64 TFLOP/s) — padding costs more than load balance gains at this shape. And 3 launches/layer is not 1:
`down` consumes `silu(gate)·up`, so a single launch per layer needs a device-wide barrier (persistent cooperative kernel), which is the next structural step.

## The int8 expert kernel in the real forward — measured wall (lane DQ, log `arm-int8-4096.log`)
```
forward: median 18,474.021 ms   p10 18,421.936   p90 18,516.371   over 6 samples
4,096 tokens = 4.510 ms/token = 221.7 t/s      (was 10.516 ms/token = 95.03 t/s)  -> 2.33x
```
**Decomposition of the new wall:** MoE lap **3.46 ms/token**, of which the **per-layer route readback wait is 2.61 ms/token (58 % of the wall)**; non-MoE **1.05 ms/token**; actual MoE
work about **0.85**.

**So the expert matmul is no longer the lever, and the route wait now is — at 2.61 ms/token it is the single largest term.** That is precisely what lane DO's (A) address-ordered route-independent
fetch targets, which is why it is measuring that right now.

**Honest note on the composition arithmetic I published earlier:** I said 2.66 ms/token (376 t/s) by substituting the measured kernel into the measured non-expert term. **The measured wall is
4.51 (222 t/s).** The reason is visible in the laps: the MoE lap fell **2.3×**, not 58×, because the lap still contains the silu·quantise pass, the combine and the per-layer wait. **A component
measured at 58× does not make its container 58× faster** — the same error class as tonight's "4.9× family win becomes 8 % of the wall", in the opposite direction.

## The int8 prefill kernel wired and measured — 2.03× (lane DQ)
```
baseline (DO, same arm, quiet box)  43,074.954 ms  10.516 ms/token   95.03 t/s
int8 prefill GEMM wired            21,167.479 ms   5.168 ms/token  193.6 t/s   (p10 20,894.8 / p90 21,527.2)
```
`INFERNO_INT8_PREFILL` default on, `=0` restores the GEMV. Bit-identical where the integer arithmetic allows: **0 of 161,280 gate/up and 0 of 322,560 down elements** differ from
`expert_int8.dotInt8Row` on real layer-0 weights.

### The board, after the expert family dies (19,221 ms device in a 21,387 ms forward, 100 % coverage)
| family | ms | % device |
|---|---:|---:|
| **`ew_hyper_mix_bf16_tiled`** | **5,266** | **27.4** |
| **`gemv_fp8_rows_tiled_f32x`** | **4,527** | **23.6** |
| **`gdn_prefill`** | **3,375** | **17.6** |
| `expert_int8_mma_gate_up` | 1,911 | 9.9 |
| `gemv_fp8_rows_hmma` | 810 | 4.2 |
| `expert_int8_mma_down` | 809 | 4.2 |
| `attn_prefill_mma` | 589 | 3.1 |
| `ple_project_bf16` | 491 | 2.6 |
| `indexer_project` | 399 | 2.1 |
| `expert_int8_silu_mul_quantize` | 373 | 1.9 |

### Three findings
1. **The expert family went 8.05 → 0.757 ms/token (10.6×) — but that is 3.7× worse than the microbenchmark's 0.207, and the cause is launch granularity.** 15,665 launches = **326 per layer**,
   each ~30 blocks on 36 SMs, **4.1 µs/block against the grouped launch's 0.55 µs**. The grouped form — one launch per expert set, needing a device pointer table, mechanism already present as
   `moe_grouped_tables` — is worth **0.55 ms/token** (2.3 s/chunk). This is a contained, known fix.
2. **The fetch did not become exposed. The other three families did** — hyper (1.29 ms/token), dense f32x (1.11), GDN (0.82). The tier moved 10.4 MB/token with fetch exposed 0.4 ms: **this is a
   warm-cache arm exactly like the baseline's**, so the comparison is like-for-like but does not price a cold tier.
3. **The route readback is now half the wall: 10.68 s of 21.17 s, 222 µs a layer.** It was 26.2 s of the 43.07 s baseline — it did not shrink with the kernel, so the kernel simply exposed it.
   That is lane DO's `(A)` arm.

### Outstanding, and it gates the ship decision
**The KLD arm has not been run.** The gain ships default-on and the quality claim is unmeasured — the activation is now `Q8_1`, so this cannot be bit-identical to the path it replaces, and the
W4A8 error we have (rel RMS 9.3e-3) was measured on **drawn** activations. **The bar is KLD ≤ 0.05568 and it has not been taken.**

## Decision 6 — (A) is dead: the blind fetch set does not fit in RAM (lane DO)
The three `(A)` failures were **perfbench's RSS watchdog**, not the engine and not the tier's bookkeeping:
`host/src/perf/watchdog.rs:141` + `exit_on_breach: true` (`perfbench.rs:203`) → `outcome: killed, code=memory-cap, rss_bytes = 61,629,837,312 B exceeds cap 60,129,542,144 B`.
The forward completes and the harness kills the process at the first sample boundary.

**Why it cannot be raised away:** route-independent iteration fetches **24,096 slabs × 2.77 MB = 66.8 GB** of checkpoint pages, and that is **independent of chunk size** (48 layers × 512 owners)
because the threshold that admits the arm still takes every owner. The routed set is **14,639 slabs = 40.6 GB**, which fits. **66.8 GB exceeds both the 56 GiB cap and the box's 60 GB of RAM**,
so no cap setting makes it honest.

**So (A) is rejected on memory, not on merit** — it did what it promised (host-blocked 10.83 s → 1.4–1.6 s, −87 %) and the box cannot hold its working set. Two things came out of it anyway:
1. **A real I-044 ordering hole, found and fixed**: the arm arms one `pending` entry per fetched slab whose only consumer is `awaitPending` inside `slab()`, so owners the route never named were never
   drained and `noteReads` marked a slot read at a stream position *before* its copy landed. An unread owner now drains its copy explicitly.
2. **`driver_unknown_failure` at reset was the same kill seen from the other side** — not a separate defect. Worth recording because three attempts were spent treating it as one.

**What is left for the route wait (10.68 s = 50 % of the wall): device-initiated fetch (C)**, which is different in kind from the mailbox: the device both selects and fetches, so the host never sees
the route at all. It costs SM cycles (6.64 GB/s per slice against the copy engine's 7.16) — and now that the int8 kernel has freed the SMs, that cost is affordable in a way it was not an hour ago.
**The mailbox experiment warns that this may still not move the wall** (it relocated the wait and gained nothing when the device was saturated), but the device is no longer saturated, so it is worth
exactly one clean measurement.

## Hyper-connections are a matmul at 1.00 TFLOP/s — an 18× term (lane DO, analysis)
`ew_hyper_mix_bf16_tiled` is **27.4 % of device time**: 97 launches, 54.29 ms each, 5,266 ms a chunk. It is **not** an elementwise mix:
`hidden` 2,560, 4 streams, `hc_lowrank` 320 → per launch it computes **54.11 GFLOP** (`mix_down` 13.42 G MACs + `mix_up` 13.42 G MACs + inject + stream-mix) at **1.00 TFLOP/s**.

It also re-reads its 6.55 MB mix matrices **once per block** — 512 blocks → **6.76 GB of logical weight traffic** for a 13.2 MB working set — plus 1.35 GB of activation staging: **8.15 GB logical in 54.29 ms = 150 GB/s**.

| bound | ms/launch | ms/chunk | vs measured |
|---|---:|---:|---:|
| measured | **54.29** | **5,266** | 1× |
| bandwidth at its own logical volume (8.15 GB @ 452 GB/s) | 18.0 | 1,749 | 3.0× |
| **repo's own `gemm_bf16` at 18.1 TFLOP/s** | **2.99** | **290** | **18×** |
| FP32 FFMA ceiling (23.7 TFLOPS) | 2.28 | 221 | 24× |
| DRAM floor (weights deduplicated through L2, 223 MB) | 0.49 | 48 | **110×** |

**So the fix is not tuning an elementwise kernel — it is calling a GEMM**, and the repo already has one measured at 18.1 TFLOP/s. Worth **~5.0 s of a 21.17 s wall** (→ ~16.2 s ≈ 253 t/s), and it is the largest contained win left after the route wait.

**Also landed from lane DO** (`246 lines`, applies clean on `a3dda75`): `slab_fetch_one` with `MappedHostBuffer` bounces, `ExpertTier.transport` (`.copy_engine` default, `.sm_kernel` behind `INFERNO_FETCH_TRANSPORT=kernel`), one `switch` at the single copy site, and — worth having on its own — **`tier.fetch_kernels.?` converted from an `unreachable` in ReleaseSafe into a named `bookkeeping_inconsistent` refusal**. The transport arm itself is **unmeasured** (its run voided; DO's own assessment is that it can only win when the copy engines are contended and the SMs are idle).

## The quality verdict — int8 costs 3 %, and the bar was already missed by 22 % (lane DQ)
`qualitygate`, 100 chunks, basalt's base, 25,500 rows, exit 0:

| arm | KLD mean | same top-1 | ln(PPL/base) |
|---|---:|---:|---:|
| **int8 prefill** | **0.07019** | **91.18 %** | **+0.01522** |
| pre-int8 (lane DL, same tool/base/params) | 0.06815 | 91.33 % | +0.01500 |
| basalt's bar | 0.05568 | 92.26 % | +0.0049 |
| **base against itself (`--self`)** | **0.02017** | 100 % | +0.02018 |

**Three conclusions, in order of importance:**
1. **The default stays off** — above the bar. But **int8 costs only +0.00204 KLD (+3.0 %), −0.15 pp top-1.** The int8 arm is *not* the quality problem.
2. **The bar was missed by 0.0125 (22 %) before int8 existed.** So the quality gap is in the base engine, and every hour spent worrying about the expert kernel's activation was aimed at 3 % of a 22 % gap.
3. **The `--self` floor is 0.02017** — llama.cpp clips stored log-probs at −16, so **37 % of the bar is a floor every arm pays**. Excess over that floor: ours **0.0500** against the bar's **0.0355** — **41 % above**, which is the number to close.

**Where the 22 % most likely lives**: basalt's own pack table prices dense precision directly — **Q8_0 dense 0.0557 against NVFP4 dense 0.0883**. Our dense is **FP8 e4m3**, whose 3-bit mantissa sits between those, and we measure 0.068. **That is the gap, and dense → int8 is the lever the user has already approved.**

## The grouped launch has a topology bound (lane DQ, spec'd not wired)
`loaded.zig:4179`: `batch_slots = min(pool_slots, num_experts_per_tok)` and `moeBlockRouted` refuses `capacity > top_k` → **capacity is 10**. A layer's 326 distinct experts arrive in ~33 batches, so **a launch cannot span a layer** and the microbenchmark's 20,480-block launch is unreachable in a forward at any chunk size. The reachable form is **one launch per batch of ~10 (~400 blocks), 52 launches/layer/phase against 326.** My 0.55 ms/token stands as a bound; the achievable figure is most of it. Spec written as `.agents/tasks/issue-146-int8-grouped-launch.md` rather than a half-wired second arm — the right call on the day the arm was proved outside the bar.
Real correction found on the way: **`moe_down_frag` (13.2 MB) is too small for a batch's down plane (26 MB worst case)** — it must be `moe_down_out`.

## WE ARE INSIDE BASALT'S QUALITY BAR — dense precision was the whole 20 % (lane DR)
`qualitygate`, 100 chunks, basalt's base and scoring rule, 25,500 rows. **Basalt's own `ppl_gate.py --report` on our `rows.tsv` reproduces these exactly.**

| arm | KLD mean | same top-1 | ln(PPL/base) |
|---|---:|---:|---:|
| **int8 (Q8_0) dense** | **0.05457** | **92.31 %** | **+0.00347** |
| FP8 e4m3 dense (shipped) | 0.06815 | 91.33 % | +0.01500 |
| **basalt's bar** | **0.05568** | **92.26 %** | **+0.0049** |
| base vs itself (floor) | 0.02017 | 100 % | — |

**Raw −19.9 %, +0.98 pp top-1, ln(PPL) −0.01153. We are 2.0 % inside the bar raw and at 96.9 % of the bar's excess-over-floor.** Excess 0.03440 against the bar's 0.03551.
**It was not attention and not the selector. It was dense precision, exactly as basalt's own pack table priced it.**

Requant is **toleranced, not bit-identical**, and DR said so rather than hoping: a block's grid is `widest/127` steps and 127 is prime, so **126 of 8,001** e4m3-magnitude × block-max pairs round-trip exactly; the error is bounded by `scale/2` and the worst measured ratio to that bound is 1.000. Within 2× of a block's maximum, **int8 is 15.9× finer than e4m3** (1.764 absolute against 28.0). The shipped path quantises **from the checkpoint's BF16** — one rounding, not a chained grid on a 3-bit mantissa.

**VRAM measured (context 4,096, per rank): arena 7,606,329,344 → 8,044,298,240 B = +437,968,896 (+5.8 %).** My "+222 MB" assumed f16 block scales; they are f32. That is the cost and it is affordable.

## The ship decision this creates
The int8 **expert** arm was 0.07019 on e4m3 dense. This gain is −0.01358, so **int8 experts + int8 dense should land near 0.05661 — 0.00093 above the bar.** They are not additive by right, and that is the one measurement that decides whether **193.6 t/s ships at the bar** or the expert arm stays an A/B. **`INFERNO_DENSE_INT8` is off by default until that pair is measured** — dense alone already beats the bar, so there is no reason to ship a combination whose quality is unmeasured.

## The pair — 0.00036 outside the bar, and it is a product decision (lane DR)
| arm | KLD mean | same top-1 | verdict |
|---|---:|---:|---|
| **int8 dense alone** | **0.05457** | **92.31 %** | **inside the bar** |
| **int8 dense + int8 experts** | **0.05604** | 92.19 % | **0.00036 outside (0.65 %)** |
| basalt's bar | 0.05568 | 92.26 % | — |

**So the quality win ships and the speed arm sits a hair outside.** The expert arm costs **0.00147 KLD** on top of the dense change, and the bar falls between the two arms.

**Decision: `INFERNO_DENSE_INT8` should ship on (clearly inside the bar), `INFERNO_INT8_PREFILL` off (outside it).** ⚠ **CORRECTION (2026-12-06 evening): this is a DECISION, not a landed default.** The tree still defaults to e4m3 (`dense_int8.zig:51`), and **the q8 forward path fails on `perfbench`** — first warm-up forward, `an index was past the end` (`LoadError::OutOfRange`), zero samples. `qualitygate` runs the same arm fine, so the fault is on a path `perfbench` takes and `qualitygate` does not. **The flip waits for a wall and a running arm; a quality win with a crashing forward path is not shippable.**

**The remaining question is not a measurement, it is a trade the user owns**: 2.03× prefill (95.03 → 193.6 t/s) for **+0.00036 KLD and −0.07 pp top-1** — 0.65 % outside a bar whose own clip floor is 0.02017. Under the standing rule ("I wouldn't want to quantize further than basalt without a coherent case") a coherent case exists and is quantified; whether it is enough is a judgement about tolerance, not about data. **Options if it is not enough: an activation block of 16 instead of 32 on the expert path (finer grid, same bytes), or accept 193.6 t/s as an A/B arm and take the speed from hyper/dense/GDN instead — those are still worth ~2.5× and cost no quality at all.**

## The wall instrument is down, and it outranks every perf question (reproduced by the orchestrator)
```
ids 512 (8 greedy cycled 64×), INFERNO_MODEL_DIR + INFERNO_SHARD_LOAD=1
perfbench --scenario forward --context 4096 --samples 6 --warmup 12
-> exit 139, SIGSEGV, core dumped
```
**Localisation:** **all 18 forwards complete** (18 `copy sites total` blocks = 12 warm-up + 6 samples), and **no `forward: median` line appears**. The print is `perfbench.rs:254` from `report.timing()` at `:250`, fed by `harness.run(&mut source)` at `:244`. So the window is **inside `harness.run` after the sample loop, or in the drop of `Harness`/`CheckpointScenario`/`environment`** — and `perfbench.rs:236-242` hands the harness `Box::new(environment.clone())` **and** `Arc::new(environment)`, two owned handles to one environment, which is exactly the shape that survives until teardown.

Not DR's change (reproduces on pristine `c39a3bf` with it stashed), not a stale binary (core rebuilt ReleaseSafe + host), not a Rust panic (139, no panic message).

**Consequence: 43,074.954 and 21,167.479 are not reproducible today.** Every wall figure in this document is now *historical* until the instrument returns. Lane DS owns the fix, with the reproduction above, a bisect fallback at `c104c1d` (last known-good wall) vs `a3dda75`, and an explicit ban on leaking to dodge the crash.

## The instrument is repaired and the 2.03× reproduces on it (lane DS)
```
e4m3 dense (tree default)   43,085.280 ms   10.519 ms/token   95.06 t/s   vs recorded 43,074.954 / 95.03   (+0.02 %)
INFERNO_INT8_PREFILL=1      21,104.395 ms    5.152 ms/token  194.1 t/s    vs recorded 21,167.479 / 193.6   (-0.30 %)
```
Canonical ids `925e9008f57ca325`, chunk pinned 4,096, warm-up 12, 6 samples. **Both arms reproduce inside 0.3 %, so the wall figures in this document stop being historical and become quotable again.**

The teardown segfault is fixed at its cause: `ExpertTier` was `var tier = undefined` with field-by-field assignment in both constructors, so `transport`/`fetch_kernels` (added by `cea7dae`, **committed by me without a gate**) were never written, and `deinit` called `cuModuleUnload(0xaaaaaaaaaaaaaaaa)` from an uninitialised `?Kernels` tag.

**Outstanding and unchanged: `INFERNO_DENSE_INT8=1` does not run on `perfbench`.** It has now failed two ways — `LoadError::OutOfRange` (`an index was past the end`) and, after the teardown fix, a **Zig `assert` (`reached unreachable code`, exit 134) right after the tier opens and before the first sample**. `qualitygate` runs the same arm to completion at 0.05457, so the fault is on a `perfbench`-only path. **The quality win is real and measured; the shipping path for it is not yet proved, and the default stays e4m3 until it is.**

## The q8 arm runs, and the quality bar is bought for 7.6 % of the wall (lane DT)
**The bug** (`core/src/kernels/gemv.zig`, `launchQ8`, landed in `1e8a2ae`): six q8 entry points share one launch body whose `y`-extent assert
multiplied unconditionally by `f32_bytes`, but **two of the six (`gemv_q8_rows`, `gemv_q8_rows_tiled`) write BF16**. So the *check* demanded twice the buffer they write.
**Nothing was mis-sized** — the destination is bf16-wide and the kernel writes bf16; the assertion was wrong. The E4M3 family never had this because it has six separate launchers,
each with its own width. Instrumented evidence from lane DS's log: `y short rows=4096 n=10240 k=2560 bytes=83886080 need=167772160` — exactly ×2 against ×4.

**Why `qualitygate` passed and `perfbench` was refused**: the forward arena's buffers are sized at `tokens_max`, so a forward with `tokens < tokens_max` satisfies a doubled extent.
Unpinned, the chunk derives to 1,024, and `qualitygate`'s 512-token forward sits **exactly on the boundary** (512×10240×4 == 1024×10240×2); a pinned 4,096 chunk sets `tokens == tokens_max`
and trips it. **A bug only findable by running two configurations — which is the argument for keeping both.**

**The wall, the first time this arm has existed:**
| arm | median | ms/token | t/s | MoE lap | KLD | vs bar |
|---|---:|---:|---:|---:|---:|---|
| e4m3 dense (was default) | 43,085.280 ms | 10.519 | **95.06** | 8.0 | 0.06815 | 22 % outside |
| **int8 dense (now default)** | **46,357.701 ms** | **11.318** | **88.35** | 8.8 | **0.05457** | **inside** |

**+7.59 % wall for being inside the quality bar.** The whole delta is inside the MoE lap (+0.8 ms/token), and it is there because **the shared expert's three dense projections take the
HMMA tile under e4m3 and the FFMA tile under int8 — `exec.zig`: "There is no tensor-core arm yet."** So the 7.6 % is a **missing kernel, not the format**, and it is recoverable: the expert
path already runs int8 tensor cores at 27.64 TFLOP/s for the same arithmetic at a different shape.

## Base optimisation, round 2 — two lanes, both zero quality cost
Baseline is now the **shipped default** (int8 dense): **46,357.701 ms / 11.318 ms/token / 88.35 t/s, KLD 0.05457**. The e4m3 tree (43,085.280 / 95.06) is
*not* the baseline any more — comparing against it would measure a config we no longer ship.

| lane | target | measured scope | mechanism |
|---|---|---|---|
| **DU** | hyper mix → real GEMM | **27.4 % of device, 1.00 TFLOP/s, 18× available** | `mix_down`/`mix_up` are matmuls; the repo has `gemm_bf16` at 18.1 TFLOP/s. Exact arithmetic, **no quality trade** |
| **DV** | int8 dense tensor-core arm (`issue-147`) | **+7.59 % wall / −6.7 t/s vs e4m3**, all inside the MoE lap | shared expert projections are FFMA under int8 because there is no tensor-core arm; expert path already does this at **27.64 TFLOP/s** |

**Success for DV is the combination we do not have yet: inside the bar *and* not slower than the e4m3 default** — 95 t/s or better at KLD 0.05457.
**Success for DU is the hyper term at 290 ms/chunk (the `gemm_bf16` bound) instead of 5,266**, worth ~5.0 s of the wall.

Both are arithmetic fixes, not precision trades: DU is exact by construction, DV is exact int8×int8→int32 modulo summation order. **Neither may move KLD**, and each lane must prove that rather than assert it.
