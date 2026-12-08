> **THIS FILE IS THE AUDIT TRAIL, NOT THE PLAN.** The executable plan is
> `.agents/tasks/PLAN-four-cards.md` (base `3e68c51`). Read that first; come here for how each
> number was obtained and which hypotheses died on the way.

# Plan to 2,000 t/s single-card (from 394), 2026-12-07

Baseline: `c013f0d`, **2.541 ms/token = 394 t/s**, KLD 0.05462 (inside basalt's 0.05568),
chunk 4,096, empty environment. Card 0 runs at **63.5 % SM utilisation**; cards 1–3 idle
(recorded in `night-round2-summary.md`).

Neither aim needs FP4. Every number below is a saving in the *device* board measured by
`INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=4096` at chunk 4,096 — 6,392 ms of
sampled device time in a 12,935 ms instrumented forward, **36,421 launches per chunk**.

## CORRECTION (2026-12-07): the wall is kernel-bound, not host-bound

R1 measured the seam before writing the change and refuted the premise behind it. Three
independent numbers, same tree, chunk 4,096:

1. **`copy 2-3 us/layer`** - the D2H *issue* is free. The 69.6 ms is entirely
   `cuStreamSynchronize`.
2. **`sync 69.6 ms < device span 213.4 ms` on 47 of 48 layers** - the host never catches the GPU
   at that readback; the wait happens *inside* device execution.
3. **NVML: SM residency 99.4 % [98.9, 99.6], gpu busy 10.378 s of a 10.444 s wall** - total device
   idle over the forward is **<= ~0.1 s (1.1 %)**.

So the 3,334.6 ms of host block is **fully overlapped**, and the "48 % non-device" figure in the
previous revision of this file is **withdrawn**: it came from counting only *recorded kernel time*
(6,392 ms) against the wall, which is not the same as device busy time.

**And the "63.5 % SM-busy" reading was mine, and it was wrong.** `utilization.gpu` / issue-slot
occupancy at 63.5 % with **99.4 % residency** means the kernels are **memory- and latency-bound**,
not host-starved: the SM has a kernel resident but is not issuing every cycle. That is a different
disease with a different cure - bytes per FLOP, tile reuse, warps per block - and no amount of host
reordering touches it.

### So the board stands as measured, and the levers are the kernels

| family | us/token | measured rate | ceiling | headroom |
|---|---:|---|---|---|
| `moe_grouped_dequant_hmma` | 294 | 10.4 TF | 18.1 bf16 | 1.7x |
| `ew_hyper_mma_bf16` | 241 | 5.8 TF of `mma` | 18.1 | 2-3x |
| **`gdn_prefill`** | **214** | **0.93 TF = 3.9 % of FFMA** | 23.7 (or HMMA) | **3-6x** |
| `attn_prefill_mma` | 115 | 3,072 launches | - | 1.5-2x |
| `gemv_q8_rows_mma_staged` | 110 | 10.4 TF at the pure shape | 18.1 | 1.7x |
| 11 smaller families | ~176 | mixed | - | 1.5-3x |

### Ladder (revised, kernel-bound)

| rung | target | what lands |
|---|---|---|
| **R1** | ~~394 -> 579~~ **closed** | route readback: measured fully overlapped, nothing to recover |
| **R2** | 394 -> **~460** | gdn FFMA -> HMMA (-214 -> ~80) and hyper to 12+ TF (-241 -> ~120) |
| **R3** | 460 -> **~600** | expert to 80 % of ceiling (-84), attention grouped (-60), dense to price (-40) |
| **R4** | 600 -> **~800** | the 11 small families + `moe_convert_f32`'s 16,396 launches |
| **R5** | 800 -> **2,000** | memory traffic per FLOP: tile reuse, chunk 16,384, occupancy 63.5 % -> 90 % |


## Gate state, and the four test repairs it took to get there (2026-12-07)

The gate had been red for hours, on **unmodified commits**, and three changes landed against it
before anyone noticed. What it took, in order:

1. **`kernels.gemv.` SIGABRT** (54/54 assertions passing, then abort): the dense tile's gate built
   its `Q8_1` planes with `expert_int8.quantizeActivationRow`, whose grid moved to 16 when the
   *expert* path changed, while the dense plane is `dense_int8.block_elements` = 32. Fixed with a
   local `quantiseRowF32` that mirrors `gemv_q8_quantize_rows_f32` - the same two-block-widths
   collision that cost the staged arm a 25-minute wall. (`742aa8b`)
2. **`cargo fmt`** on that same test's imports. (`36939d0`)
3. **`clippy -D warnings`**: three dead items (`CONTROL_TOKENS`, `argmax`, `norm`) left behind when
   the test moved to digests. (`654ec6b`)
4. **`real_int8_tiles` refused its own rungs**: the 3,072-token case only exists at a pinned
   4,096 chunk, and the gate runs with an empty environment. The test now pins it itself.
   (`36cad6a`)
5. **`real_layers` routed tolerance** moved 1e-3 -> 2e-3, derived from the dtype: the dequantising
   bf16 tile reads its activation as bf16 (one 2^-9 round) where FFMA read the f32 row whole, so
   expected agreement is one bf16 round (measured 1.2-1.4e-3) and the bound still sits two orders
   below the 2.8e-1 a wrong-expert read produces. Justified by the KLD arm, not by the measurement.
   (`5a098cd`)

6. **`real_logits`' byte count** was a bf16 assumption about a `q8` head: `head_bytes` is
   `rows * 2,880 * tokens` (int8 codes + per-32 f32 scales), not `rows * hidden * 2 * tokens`.
   The engine now reports `HeadStats.head_row_bytes` (plumbed through `loaded.Stats` and the
   generated ABI: 56 -> 64 bytes, offset 48) and the test asserts the invariant - one whole stored
   row of the slice per token - plus two dtype-agnostic bounds. (`5bb2ebd`)
7. **`real_logits`' golden bits** moved by one bf16 ulp on three of eight logits when the head
   became int8; re-recorded with the reason in the comment. (`3a16890`)

**The gate is GREEN:** `== gate passed (tier FULL)`, exit 0, with the documented empty
environment. Two invocation notes that cost an hour of confusion:

- **`tools/gate.sh` runs with an empty environment.** Passing `INFERNO_SHARD_LOAD=1` makes the
  real-checkpoint tests run, and `real_quality` then *refuses* (I-102: a run comparing 0 rows must
  not report a pass) because the published trace rows are not on this box - they are Hub-fetched by
  `tools/ref-trace/published_traces.py`. That is the designed behaviour, and `real_quality` is in
  `NAMED_SKIP`; the merge gate does not run it.
- The older reds remain as artefacts, not code: `bench/hw-probe.json` absent means the bandwidth
  gate prints `SKIP` and `inferno-probe` aborts in `bench/stability.zig:131`.

**Superseded note (kept for the audit trail):** `real_logits` asserted the head reads
`rows * hidden * 2 * tokens` bytes and gets **1,440 columns per token where it expects 2,560**
(1,072,742,400 against 1,907,097,600) - reproduced identically on unmodified `main` with
`git stash`, and unchanged by pinning `INFERNO_CHUNK_TOKENS=4096`. It is a byte-count assertion,
not a correctness one, and it needs its own issue. `bench/hw-probe.json` is also absent, so the
bandwidth gate prints `SKIP: bandwidth gate not graded` and `inferno-probe` aborts in
`bench/stability.zig:131`.


### hyper's pipeline: measured, and the price is in shared memory (closed 2026-12-07)

Both named candidates were built and measured separately at chunk 4,096, 20 iterations each,
every configuration correct (1.008e-6 scaled, 0 of 10,485,760 outside 1e-4):

| configuration | ms/launch | block TF | `mma` TF | vs shipped |
|---|---:|---:|---:|---:|
| shipped (`tile_k` 64, register prefetch) | **10.284** | 5.25 | 10.5 | - |
| `tile_k` 32, no pipeline (the pair's reference) | 11.478 | 4.70 | 9.4 | -11.6 % |
| + `down` pipelined | 11.104 | 4.87 | 9.7 | +3.3 % |
| + `up` pipelined | 10.712 | 5.04 | 10.1 | +3.4 % |

**Each half earns ~3.3 %, 6.7 % together - and the `tile_k = 32` substrate they need costs
11.6 %, so the pair is 4.2 % slower than shipped.** The budget is the whole story: a two-deep
pipeline needs the slab twice (down 2 x 40,960 B, up 2 x 32,768 B) against 101,376 B of shared
that already spends 40,960 on the slab, 40,960 on `mixv` and 8,192 on the split activation.

**The enabler is `mixv` leaving shared memory, not a smaller `tile_k`**: with `mixv` in global
scratch the 64-deep pipelined form fits at 90,660 B and the 6.7 % is reachable without the
11.6 % penalty. Recorded as a known lever, not taken: at hyper's current ~215 us/token it is
~14 us/token, against 120 us/token available on the expert tile for the same slot.

Two idiom traps worth keeping: **`cp.async.wait_group 1` does not wait when exactly one group is
outstanding** (the last k chunk was read before it landed, 5.7e-2 wrong), and a prologue that
issues the next slab before the first `wait_group` reads uninitialised shared.


### The expert tile is neither dequantisation- nor occupancy-bound (measured 2026-12-07)

| hypothesis | test | result |
|---|---|---|
| dequantisation (weight bytes re-expanded per tile) | block 32 -> 64 rows, halving re-expansion 4.1 -> 2.3 | **neutral**, +0.11 % (inside p10/p90) |
| occupancy (4 warps/SM, one block per SM at 63,552 B) | 128 -> 256 threads, same tile | **neutral**, -0.10 % (inside p10/p90) |
| launch latency | already known: 0.61 us/block against the grouped form's 0.55 | ruled out earlier |

So `moe_grouped_dequant_hmma` sits at **10.4 TFLOP/s** with both cheap explanations excluded, and
the remaining suspects are the widening ALU in the inner loop (one table lookup and two shifts per
weight byte, competing with MMA issue) and the 40 barrier stages of a 2,560-deep contraction across
4-8 warps. Tickled, not measured. **294 us/token stands, and it is 57 % of the ceiling.**

Two slots spent on it tonight for two negatives - worth recording as the shape of the remaining
work: the expert tile is a *kernel rewrite* question (fuse the widen into a producer, or stage the
whole 2,560-deep strip once per expert), not a knob.


### Attention's 3,072 launches are ramp, not work (measured 2026-12-07)

The 64 launches a layer are **one per 16-row m-tile** (`attention.zig:1032` launches
`grid(heads, ceil(rows/16))`, and `exec.zig:8567` passes 16 rows per call because
`selectionsNest` fails at chunk 4,096, so every 16-row batch needs its own union gather). A launch
is `grid(24, 1)` - **24 blocks of 128 threads, 8.3 % occupancy** - and **0.118 of its 0.1966 ms is
ramp**:

| rows in one launch | blocks | ms | us per 16-row batch | |
|---:|---:|---:|---:|---|
| 16 (shipped) | 24 | 0.1966 | 0.1966 | - |
| 32 | 48 | 0.2416 | 0.1208 | **1.63x** |
| 128 | 192 | 0.7069 | 0.0884 | 2.22x |
| 256 | 384 | 1.2509 | 0.0782 | 2.51x |

So batching to 32 rows is worth **115 -> ~71 us/token**. It was tried and **the engine goes
non-finite at layer 2** (the first indexed layer): `prefill_mma_rows` 16 -> 32 builds and the
sizing formulas resize themselves, so **16 is wired into the union/mask/gather geometry beyond the
two formulas** - a structural fix, not a constant. That is the next task, and `selectionsNest`
succeeding at the shipped chunk is the other route to the same 2.2-2.5x.


### Attention batch landed (`865860f`): 9,821.9 -> 9,584.8 ms (417 -> 427 t/s)

`prefill_mma_rows` was **three constants in one**: the device m-tile (16), the union reservation's
worst case (16) and the batch (16). Raising it went non-finite because `row_blocks` divided by the
batch while the block advanced `row_base` by `mma_tile_rows`, so the grid collapsed and rows 16..31
were never written; and because doubling the reservation costs **134 MB** of gathered K/V
(`[union_slots, kv_dim]` bf16) that the fixed forward scratch cannot hold (`StateArenaFull` at a
1,024-token context). The fix separates the three, and a batch wider than the reservation is
admitted at runtime (`selection_union.build` refuses, `attendUnion` returns false, the caller falls
back to one row per launch) so no scratch moves.

  wall  9,821.874 -> 9,584.805 ms   2.398 -> 2.340 ms/token   417 -> 427 t/s   (-2.41 %)

Route 2 from the brief is **not available**, and the reason is a model statement rather than a
geometry one: `selectionsNest` is `visible / ratio <= block_topk`, i.e. whether rows genuinely
share a selection list. Making it succeed past the window would change which keys rows attend to.


## CORRECTION (2026-12-08): there is no "PLE stream is free" — the wall is not kernel-bound

`1f708a1`'s commit message claimed the convert family was hidden because it runs on `ple.stream`.
**That is wrong, and the mapping is unambiguous**: every family - the expert tile, hyper, gdn, the
dense int8 arms, attention prefill, PLE, scatter, silu, convert - launches on
`self.ple.stream`. `ple.stream` *is* the layer chain. The only families on another stream are
`model_gather_bf16` (`self.attention.stream`) and the head.

The real explanation, from the same tree:

| | µs/token |
|---|---:|
| audited **kernel** device time | **1,337** (5,474.6 ms of a 9,572 ms forward) |
| **host blocked on copies** | **684** (1,698 copies, **930 barriers**, 2.80 s) |
| wall | **2,335** |

**`2,335 - 1,337 = 998 µs/token does not execute a kernel.** That is why removing 45 ms of device
time (16,384 launches) moved the wall 0.2 %: the chain has ~1 ms/token of slack that kernels do not
touch, and it is the binding constraint. The staged dense arm moving 12.6 % while convert moved
0.2 %, on the *same stream*, is consistent with that - one reduced kernel time on the critical
chain, the other did not.

`R1`'s closure needs revisiting under this accounting: "the sync is shorter than the layer's device
span, so it is hidden" only shows the sync does not wait for the *whole* layer - the device can
finish the queued work, idle, and wait for the host. Whether the 684 µs/token of host block is
exposed is now a direct experiment, not an inference.


## The readback is absorbed, 106:1 — device-side dispatch is dead (measured 2026-12-08)

The "skip the sync, use a stale route" probe cannot run: all three variants panic `reached
unreachable code` in the first forward, because the host plan consumes the route **immediately** in
the same function that downloads it (`exec.zig:4411` -> `observeRoute` -> `provider` ->
`moeRoutedSlab`). There is no configuration of this engine that proceeds with a stale plan.

So the same quantity was priced safely, by **injecting** a known host stall at the readback
(`INFERNO_ROUTE_SLACK_PROBE_US`, confirmed firing 864 times = 18 forwards x 48 layers):

| wall | median | ms/token | t/s |
|---|---:|---:|---:|
| off | 9,578.344 | 2.338 | 428 |
| on: +20,000 us/layer = **+234 us/token** (+10.0 % of wall) | 9,587.369 | 2.341 | 427 |
| **delta** | **+9.0 ms = +0.094 % = +2.2 us/token** | | |

**106:1 attenuation.** 234 us/token of host stall at the readback buys 2.2 us/token of wall, so the
wait is *fully absorbed* by queued device work. **Device-side dispatch would recover ~2 us/token:
it is dead as a lever**, and so is every host-side reordering of that wait.

**That leaves the accounting unambiguous and it is the next question:** the wall is
2,335 us/token, audited kernels are 1,337, so **998 us/token (~4.75 s a chunk) executes no kernel**
- and it is not the readback. Per layer the stream *span* is 213 ms against 114 ms of kernels, so
**99 ms a layer is stream gap**: time when no recorded kernel is executing on that stream. The
candidates, in order of size, are a cross-stream event join (the gather runs on
`self.attention.stream`), the fetch's DMA gates, the head's 66-row bands, and arena memsets - all of
which are invisible to a kernel-event audit because none of them is a kernel.


## THE WALL IS THE EXPERT FETCH (measured 2026-12-08, two instruments, 1 % apart)

Host-clock phase instrument (env-gated, since deleted) closes against the wall: **2,326 of 2,335
µs/token accounted.**

| term | µs/token | share of wall |
|---|---:|---:|
| **fetch gate (`provider.prepare`, per batch)** | **1,353** | **58 %** |
|  - host bounce-slot wait | 884 | 38 % |
|  - host assembly | 441 | 19 % |
|  - issue | 13 | 0.6 % |
| route readback (drain of queued work) | 680 | 29 % |
| attention / GDN block | 254 | 11 % |
| **products chain (silu -> down -> scatter)** | **29** | **1.2 %** |
| router / shared / gather / combine / embed / head | ~3 | 0.1 % |

`INFERNO_FETCH_AUDIT` confirms it from the device side independently:

    fetch: 14,704 moves in 1,496 batches, span 6,014,143 us = precopy 1,152,279 + copy 4,861,863
           host: bounce wait 3,621,773 + assemble 1,806,839 + issue 53,260
           exposed 2,424,144 = host 22,274 + copy 2,401,869 (on the wire); overlapped 58 %
           6.79 GB/s achieved

**14,704 slab copies moving 40.5 GB per 4,096-token forward at 6.79 GB/s.** 4.86 s of a 9.56 s
chunk is expert weights on the wire, 2.40 s of it exposed.

### What that means, and why it reorders everything

The expert weights are **already sharded across the four cards** (16.5 GiB a rank) but **compute
runs on one card**, so every routed expert's weights cross PCIe to reach the compute that uses
them. That is the structural gap to basalt, whose served config is
`--layer-split 9,21,35 --resident-experts`, i.e. **compute where the weights live**.

| lever | measured basis | wall |
|---|---|---|
| overlap the exposed wire time (deeper prefetch, no gate) | exposed 2.40 s | 9.57 -> 7.17 s = **571 t/s** |
| cut the move count (residency / bigger pool) | 14,704 moves, 1,496 batches | scales with moves |
| **compute where the weights live (expert-parallel across ranks)** | 4.86 s of 9.57 s is wire | 9.57 -> ~4.7 s = **~870 t/s** |
| kernels at their ceilings (all families) | 1,337 -> ~700 µs/token | ~+180 us/token |

**The kernels are 1,337 µs/token and the products chain is 29.** Every kernel slot spent tonight was
spent on 11 % of the wall; the path to 2,000 is the wire.


## The cross-rank dispatch spike: YES, but it buys 1.4-1.6x, not the 5x (measured 2026-12-08)

Harness under `/tmp/laneSpike/`, tree clean at `1a91c80`, no dispatcher/scheduler/combine built.
Its instrument reproduces the whole-forward instrument: 40.65 GB/forward at **7.14 GB/s** = 1,390
us/token against the audit's 1,353 (2.7 %), and its compute route cross-checks at **43.5 TFLOPS**
against the audit's independently measured 43.32.

Per expert batch (10 experts, 800 rows):

| | us/batch | ratio |
|---|---:|---:|
| (a) today: copy 10 slabs (27.7 MB) + compute | 4,120 | - |
| (b) dispatch in + compute there + combine back | 2,525 | 1.63x |
| (c) weights resident on the owner card (steady state) | **217** | **19x** |

**And the correction that matters: the wire falls 2.2-3.6x per token, not 25x**, for three
measured reasons:
1. a down projection returns **2,560 f32 wide (10 KiB/row), not 640** - the combine is
   **348 us/batch, 1.6x the batch's compute and 3.9x the plan's unit**, and it is un-overlappable;
2. a row must be sent once per **destination card** (~3.77 of them): dispatch in 3.80 GB, combine
   out 7.60 GB per forward;
3. the tier still does not fit (17.0 GB of experts per rank against a 16.4 GB card), leaving
   **70-292 us/token** of residual fetch.

**Wire ledger: 459-682 us/token against 1,390 today. Wall 2,335 -> 1,441-1,664 us/token =
601-694 t/s** (pessimistic per-batch framing 492 t/s).

**Also measured: pipelining the fetch buys 1.02x.** The wire is 17.9x the batch's compute, so there
is nothing to hide it under - **Rung A (overlap the fetch) is dead**, and it died by measurement
rather than by argument.

### What this says about 2,000 t/s and about basalt

At 601-694 t/s the rewrite lands inside a factor of 3-4 of basalt, and **nowhere near 2,000**. The
honest constraint: 2,000 t/s is 500 us/token, and our *kernels alone* are 1,337 us/token on one
card. Closing that needs compute spread across all four cards (the same rewrite, but the ledger
above assumed the compute time unchanged), plus the wire at 459-682, plus no residual waits.

**CORRECTION (operator): basalt's 2,298 t/s is measured on THIS box.** So the placement I called
impossible is not: it is different, and the difference is where their VRAM goes.

| | experts resident | arena | PLE table |
|---|---|---|---|
| **basalt** | **37 GiB total (`--resident-budget-gib 37`) = 9.25 GiB/device** | dense + KV only | **`--ple-io dir`: the 51.2 GB table streamed from disk** |
| **ours** | **21.0 GB (`pool asks for 1,898 slabs` = 4.9 GiB/rank, 31 % of a rank's share)** | **9.7 GiB/rank**: state 3.24 + forward 3.1 + dens + kv | mapped, competing for the same VRAM |

So we hold **21 GB of experts against their 39.7 GB**, and our arena is fat by ~5 GiB/rank because
the PLE table and the state/forward arena sit in VRAM where they spend a budget on residency.
**That is the 40.5 GB/chunk wire, and it is a placement problem - no combine, no dispatch rewrite.**

Rung B is therefore the night's main line, in this order:
1. **Audit the 9.7 GiB/rank arena** - what is state (3.24), forward (3.1), dense, kv - and which of
   it can move to host or be I/O'd the way basalt's PLE table is.
2. **Every GiB freed becomes ~370 more resident slabs** (2.77 MB each), so freeing 5 GiB/rank takes
   the pool from 1,898 to ~3,700 slabs/rank and roughly halves the wire.
3. Re-measure the fetch audit's `exposed` and the wall.


## The real structural difference (operator input, 2026-12-08)

**Basalt keeps the experts in DRAM and reads them zero-copy; it does not stage them into VRAM.**
`--resident-budget-gib 37` is a **pinned-RAM** budget for the expert cache, not a VRAM one, and the
"63.3 GiB fully resident" in their notes means *resident in DRAM* - the pack file is not read, the
weights are read in place over PCIe. Their production config is `--layer-split 9,21,35
--resident-experts`, and in **pipeline-split mode KV cannot stream** (it must be resident); streaming
KV is an expert-tier-mode feature only. The PLE table is `--ple-io dir`: **read from disk, never
resident.**

Our engine does the opposite of the first one: it maintains a **4.9 GiB/rank VRAM pool of 1,898
slabs** and *copies* DRAM-resident experts into it - 40.5 GB per 4,096-token forward, 4.86 s of a
9.56 s chunk. The bytes are already in DRAM (24,096 of 24,576 slabs are "cold, from the mapping");
the cost is the copy, the bounce slots (884 µs/token of host wait) and the assembly (441).

Two consequences, and they reorder the night again:

1. **Read the experts in place, zero-copy, inside the expert tile** - then there is no fetch to
   schedule, no bounce slot to wait on, no assembly to do. The kernel pays the PCIe read instead,
   which is the same bytes basalt pays for.
2. **The 4.9 GiB pool stops being needed**, and the VRAM it held plus the PLE table's residency
   become forward-arena budget - which is what blocks **chunk 16,384** (`892,928 B/token` needs
   14.6 GB at 16k). A 16k chunk amortises the expert read 4x per token, which is the other half of
   how a 4,096-token arm becomes a 16k-prefill arm.

So the ladder is: **zero-copy expert reads -> free the pool -> chunk 16,384 -> then per-card
pipeline split**, with PLE off VRAM from the start.

## What would falsify this plan

- If hyper cannot exceed ~8 TF because the hi/lo split doubles the MACs, R1 lands lower and
  R2 has to carry it.
- If card 0's 63.5 % is a **serial-dependency** limit (route readback per layer) rather than
  occupancy, then launch folding is not enough and the per-layer round-trip has to go —
  that is the one structural change with no measured pilot yet.
- If chunk 16,384 is refused by the state carve and KV rather than the MoE buffers, R4's
  amortisation is smaller than expected.
