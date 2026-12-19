# W13-DS — removing the non-kernel 2.82 ms from the layer-split decode step

Lane W13-DS (`5f8d516a`), slot-19, 2026-12-19. **Design only: CPU, no GPU, no lock, no build, no
measurement.** Tree: `lane/w4a8-4x` @ `9eff2a7` (the campaign trunk; see §11 on the base commit).
Every number below is either a recorded measurement (cited) or arithmetic on one, labelled
`[measured]` / `[derived]` / `[prediction]`.

## 0. Verdict

| | |
|---|---|
| subject | the **2.82 ms/token** that is neither a kernel nor bytes in the 20.10 ms layer-split decode step (W10-BASE §2b) |
| **reconciled** | 2.82 ms = **1.17** per-command device turnaround (1,027 × 1.14 µs) + **0–1.26** token-boundary relay + **0.25–0.45** hop rendezvous (3/token) + **0.34** per-layer host-exposed drains — four terms, each from a separate measurement, bracketing 2.82 to ±0.7 ms (§2) |
| launch inventory | **1,027 launches**, 48 layers × (19 GDN / 27 indexed) + 19 outside the walk. **955 of 1,027 (93.0 %) already have token-invariant launch arguments**; **72 (7.0 %)** carry a `past`-derived value; **12** of those (`indexer_pool_blocks`) are *conditionally* launched, so a graph cannot contain them as they stand (§4) |
| mechanism chosen | **(a) device-side route consumption**, in two steps: **A1** resolver + residency gate (sync kept) then **A2** sync-free with a miss retry. (b) persistent graph is **blocked on A2** (a capture cannot contain a host sync; `hw/graph.zig:19`) and is **gated on one cheap measurement** that decides whether it is worth 0.1 ms or 1.1 ms (§6.4) |
| predicted wall | **A1 −0.2 ms → 19.7**; **A2 −0.4 more → 19.3**; **(b) −0.1 to −1.17 → 18.1–19.2** (`[prediction]`, control 19.94) |
| the finding that outranks both | the largest single term in the 2.82 ms is probably **neither (a) nor (b)**: the token-boundary relay (measured 1.26 ms/token at W2-D) and the 3 hop rendezvous. §2 and §7 price them and name the two instruments that settle the split |
| what this does not close | even the best case here (19.94 → ~18.1) leaves ~2 ms of the 3.96 ms gap to basalt's 16.14 fixed term to the byte arms — the arithmetic is in §10 |

## 1. Scope and method

Read, not built: `core/src/model/exec.zig` (15,853 lines), `core/src/model/loaded.zig`,
`core/src/model/state.zig`, `core/src/model/multi.zig`, `core/src/kernel*/**.zig`,
`core/src/hw/graph.zig`, `core/src/hw/kernel.zig`, `core/src/hw/kernel_audit.zig`,
`host/src/bin/perfbench.rs`, `host/src/engine/loaded.rs`.

The brief's decomposition (W10-BASE §2b) is the contract:

```
20.10 ms = 13.88  bytes at the 474.3 GB/s read ceiling
         +  3.40  per-kernel ramp/drain (1,027 launches × 3.3 µs, a fit over the per-family "room")
         +  2.82  inter-launch / sync gaps (1,027 × 2.7 µs, a fit over the audit residual)
```

Note what 2.82 **is**: `clean step wall (20.098) − audited device time net of the instrument
(19.627 − 2.346 = 17.281)`. It is the time in the step during which no kernel is executing on any
of the four cards. It is not a location, and the `2.7 µs/launch` in the brief's own line is a
division, not a measurement. §2 replaces the division with four measurements.

## 2. What the 2.82 ms actually is (the reconciliation)

Four independent numbers already exist in the record. They bracket 2.82 ms to ±0.7 ms without a
new run.

### 2.1 The per-command price: 1.14 µs, measured twice, two ways

| evidence | number | source |
|---|---:|---|
| deleting **108** launches by folding them into their neighbours moved the 64-step wall by **0.132 ms/token** | **1.22 µs/launch** | W6-TAIL3 §0 ("108 × 1.1 µs = 0.119 predicted, 0.132 measured … there is no 3.5 µs launch hiding in one"); W3-D's 1.1 µs |
| the audit's own event pairs — **two extra stream commands per launch** — inflated the step by **2.346 ms** over 1,027 launches | **1.14 µs per stream command** | W10-BASE §2b (22.444 audited vs 20.098 clean) |
| `cuLaunchKernel` *host* time | 1.69–1.72 µs/launch | G1 §1; `hw/kernel_audit.zig` host tally — and it is **hidden**: the device is busy 98.8 % of the compute (route-readback note §2) |

`1,027 × 1.14 µs = 1.17 ms`. This is the part a graph could touch (§6).

### 2.2 The host-exposed per-layer drain: 0.34 ms, measured

`INFERNO_HOST_GAP` (`exec.zig:163` `HostGap`, printed by `Model.printHostGap` at `exec.zig:7648`)
measured **readback-return → first launch issued = 7 µs/layer** (7/8/9/6 on ranks 0–3) with the
whole MoE block after the readback at 48 µs and the host 100+ µs *ahead* of the device (W2-E,
ledger 2026-12-17 15:40: "total exposed drains ≈ 0.4 ms/token, host work ~4–5 µs/drain + 1.9 µs
launch call").

`48 × 7 µs = 0.34 ms`, plus the 12 selection readbacks and the head's own drains.

**This supersedes G1's 0.5–1.2 ms bound and it supersedes the `moe work` lap reading.** The 52–56
µs `moe work` lap (G1 §2) is host work that the shared expert's ~30 µs of device time already
covers — proven by G1's own §7 arm (issuing the shared expert between the copy and the wait
measured +0.04 ms, no change).

### 2.3 The hop rendezvous: 3 per token, derived

Default hop ring depth is **2** (`weights/shard.zig:2446`, `INFERNO_HOP_DEPTH` default 2), so a
single-slice decode token takes the depth ≥ 2 path (`exec.zig:4190` `receiveResidual`):

* producer: `stage.stream.synchronize()` → `gates[rank].publish()` (`exec.zig:4378` `sendResidual`);
* consumer: `gates[rank-1].awaitPublished()` — a **mutex + condvar wait** (`collective.zig:187`,
  a host wake), then `issueIncomingCopy` on `copy_stream` + an event record, then the compute
  stream `wait_event`s it (`exec.zig:4349`, `4258`);
* plus `awaitHandoffRoom` (`exec.zig:4138`) at the head of the next slice.

**The prefetch cannot hide any of it at decode**: `pumpIncomingHop` is only useful when a *next
slice* exists, and at T=1 the next slice is the next token, which does not exist until the tail's
argmax has been reduced and relayed. So the hop is on the serial critical path.

Bytes per hop = `tokens × hyper_size × 4 = 1 × 10,240 × 4 = 40,960 B` (`Stage.bytes`,
`exec.zig:2322`) — wait, 4 streams × 2,560 × 4 = **40,960 B** per boundary; at the measured
**4.05 GB/s per-rank P2P** (plan.md §6 rule 31) that is **~10 µs** of transfer, plus two host
wakes and one `cuStreamSynchronize` per boundary. `[derived]` **0.25–0.45 ms/token** for the
three boundaries; `Timings.hop_wait_ns`/`handoff_ns` already count it and the perfbench decode
line does **not** print it (only `print_decode_rank_reports`'s moe/fetch terms are printed) —
**this is the one term with no instrument in the decode burst**.

### 2.4 The token-boundary relay: 0–1.26 ms, measured once

W2-D's combined arm reported per-rank *forward* times of 6.260 / 11.447 / 16.088 / **21.534**
ms/token against a burst wall of **22.792 ms/token**: "**relay 21.534 → 22.792 = 1.26 ms/token**"
(NIGHT-LEDGER 2026-12-17, 15:50). That relay is everything a step spends **outside all four
ranks' `forward` timers**:

1. `runForwardIds`' post-forward block (`loaded.zig:7798`): `tier.settleFetchTimings()`,
   `printFetchAttribution` (gated on `INFERNO_FETCH_AUDIT`, `multi.zig:4842`), and an
   **unconditional per-rank, per-forward stderr print** —
   `arena rank={d}: {d} slots x {d} B …` (`loaded.zig:7812`) — four threads writing one fd per
   token when an arena exists (it does: the tier line in W10-BASE reads "480 hot + 4,582–4,825
   pool"). This is a **10-line fix (gate it) and it sits in the relay path**;
2. `beginFetchAttribution` (`multi.zig:4708`) and `provider.resetRouted()` (a 3 KiB clear,
   `loaded.zig:7724`) at the top of the next step;
3. the FFI crossing each way (`inferno_model_sequence_step_loaded`, `loaded.zig:14504`), the
   handle lookup (`liveSequence`), `setCurrent(session)` (a `cuCtxSetCurrent`, 4 per token);
4. the Rust relay: `decode_burst`'s `outbox.send(pending)` to three ranks and their
   `recv_timeout` wakes (`host/src/bin/perfbench.rs:744`);
5. `uploadPositions` (`exec.zig:4609`) — a staged copy **plus a synchronise** — and, on rank 0,
   `loadEmbeddingBf16` (`exec.zig:6193`) — the host-side embedding gather, another
   copy + synchronise — before the first launch of the next token.

`[measured, 12-17 tree]` 1.26 ms. **Today's value is unmeasured** — nothing in W10-BASE's audit
instrument (which starts at `Model.forward`, `exec.zig:3746`) sees it.

### 2.5 The ledger

| # | term | ms/token | class | instrument in the record | attacked by |
|---:|---|---:|---|---|---|
| 1 | per-command device turnaround, 1,027 × 1.14 µs | **1.17** | device | W6-TAIL3 fold; W10-BASE bracket | **(b)** if a graph node is cheaper |
| 2 | token-boundary relay | **0 – 1.26** | host | W2-D (one number, other tree) | neither (a) nor (b); host path work |
| 3 | hop rendezvous ×3 | **0.25 – 0.45** | host + copy | derived; `Timings.hop_wait_ns` exists, unprinted | neither; needs its own design |
| 4 | per-layer host-exposed drains, 48 × 7 µs + selection/head | **0.34 – 0.40** | host | W2-E `INFERNO_HOST_GAP` | **(a) A2** |
| 5 | head band + 2 host barriers + 8 argmax readbacks/token | **~0.1 – 0.2** | host | derived (`exec.zig:5921` `forwardHeadBandSplit`) | device-side band reduce |
| | sum of 1+3+4+5 with relay = 0 | 1.86 | | | |
| | sum with relay = 1.26 | **3.12** | | **W10-BASE residual: 2.82** | |

**Prediction (falsifiable, rule 14).** W13-GAP's census (`INFERNO_HOST_GAP`) will read
`first_us × layers × ranks ≈ 0.34 ms/token` and `after_us` (the hidden part) `≈ 48 µs/layer`;
it **cannot** account for the remaining ~2.5 ms, because that census is armed per forward
(`exec.zig:3746`) and the two largest terms live outside the layer walk (the hop is inside
`forwardSlice`, `exec.zig:3828`, before the layer walk, and the relay is outside `forward`
entirely). **If the census lands on 0.3–0.5 ms, the residual is 1.17 ms per-command + the relay +
the hops, and the priority order is §7, not §8.**

Two instruments close the split, both cheap and both for the build lane:

* **S0a** — time the two `synchronize`s that `hw/graph.zig:graphCaptureCost` already issues
  (`eager_drain_ns` after the eager loop, `drain_ns` after each launch) for the 1,661-node
  kernel population. `(eager_drain − replay_drain) / nodes` is the per-node device turnaround a
  graph removes. One `zig build test` under the lock, one card, seconds.
* **S0b** — a step-boundary lap: `perfbench`'s burst already has the numbers (per-rank burst
  ms/token vs the burst wall, `print_decode_rank_reports`, `perfbench.rs:1469`); print the
  difference and the `Timings.hop_wait_ns` sum per rank. Ten lines, no engine change.

## 3. The decode path, mapped (what runs, in order, per token)

Rank `r` owns `layersOf(r)` (`mem/placement.zig:1788`, default `balanced` = **14/12/10/12**,
`placement.zig:1580`), so **3 indexed layers per rank** (`layerKindAt`: `(layer+1) % 4 == 0`,
`placement.zig:1549`) and 11/9/7/9 GDN layers. Rank 0 also owns the PLE layer (index 1) and the
embedding; every rank owns a quarter of `lm_head` (`Stage.head`).

```
perfbench decode_burst (host/src/bin/perfbench.rs:744)  —— token id arrives here ——
 └ sequence.step(token) → inferno_model_sequence_step_loaded (loaded.zig:14504)
    └ runForwardIds (loaded.zig:7608)
       ├ setCurrent(session); openTier(); resetRouted(); beginFetchAttribution()
       └ Model.forward(ids) (exec.zig:3746)                     ← the audit / HostGap window
          ├ forwardSlice (3828)
          │  ├ awaitHandoffRoom (4138)   [hop, host gate]
          │  ├ selectResidual (4165)     [hop ring slot]
          │  ├ rank 0: loadEmbeddingLoaded (6225) → loadEmbeddingBf16 (6193)  [copy+sync]
          │  │         + hc_count × moe_convert_f32_rows
          │  ├ rank>0: receiveResidual (4190)  [awaitPublished + copy_peer + wait_event]
          │  ├ forwardLayers (3922)
          │  │  ├ forwardLayerWalk (3944): uploadPositions (4609) [copy+sync]
          │  │  │    beginFiniteness (4425) [copy] · for each layer: pumpIncomingHop () · forwardLayer
          │  │  │    finishFiniteness (4475) [copy+sync]
          │  │  ├ !last: sendResidual (4378)   [stream.synchronize + gate.publish]
          │  │  └ last:  forwardMixer (5469)
          │  ├ rank 3: forwardHeadBandSplit (5921)  [barrier · band head · argmax ·
          │  │         6027/6032 downloadRawAt · barrier]  |  rank<3: forwardHeadBandStage (6067)
          │  └ guards (debug only)
          └ runForwardIds tail: settleFetchTimings · printFetchAttribution(gated) ·
                 ★ unconditional `arena rank=` print (7812)
 └ decode_burst: report.next_token → outbox.send to 3 ranks (relay)
```

Per **layer** (`forwardLayer`, `exec.zig:4631`):

```
hyperMix(.attn)   3 launches  (launchHyperMixBf16 → hyper_norm_bf16_rows, hyper_down_bf16_rows,
                               hyper_up_bf16_rows; elementwise.zig:2101 launchHyperMixDecodeRows)
[PLE on layer 1]  runPle (4821) → ple_block.runCaptured: 6 launches + 2 (ple_project_bf16)
block:            gdnBlockLoaded (14414) | attentionBlockLoaded (12599)
                    GDN:  cast* · projectGdnQkvZ (gemv_q8_rows ×2) + out_proj (×1) ·
                          gemv_bf16_rows (a+b) · model_gdn_decode_prologue ·
                          gdn_decode_reg_state
                    QSA:  qsplit q_proj · k/v pair · rope_apply_rotary_pair ·
                          ew_rmsnorm_grouped_pair · indexerScores (project_staged,
                          norm_rope_q_append_key, pool_blocks?, block_scores, group_topk,
                          expand) · gather_key_value_bf16 · attn_prefill_row ·
                          o_proj (rows_f32x, carries the .attn injection) · sigmoid_mul
inject(.attn)     **0 launches**: rides in out_proj's GEMV tail (attnInjectionRidesInOutProj)
hyperMix(.mlp)    3 launches
moeBlockRouted (7171):
   loadedRouterRowTopk (6901)   moe_router_row_topk             ← route produced (device)
   ★ downloadRawAt(moe_indices, 40 B, .route_ids) + cuStreamSynchronize   ← THE SYNC
   observeRoute (7369)  [off unless INFERNO_ROUTE_*]
   planRoutedPairs (8211)      [host counting sort of 10 ids]
   prepare_experts / provider.prepare (loaded.zig:6563)  [tier residency plan]
   loadedSharedExpert (6993)    3 launches (pair g/u, silu_mul, down)
   routedExpertSlabGrouped (10054):
        10 × provider.slab (loaded.zig:6466)   [host metadata walk]
        2 × copy_h_to_d of the F32GroupPair[10] + F32Group[10] tables  ← 2 copies/layer
        gemv_nvfp4_f32_split_grouped_gate_up · gemv_nvfp4_f32_split_grouped
        (gemv.zig:1144, 1086 — one launch for all 10 experts)
   provider.noteReads (7023)     [per-slot read-marker events]
   combineLoaded (7084)   model_moe_combine (carries the .mlp injection + finiteness record)
```

Everything above is **one forward = one step at T=1**; nothing is pipelined across tokens because
the next token does not exist until rank 3's head has produced it.

## 4. The launch inventory (1,027 launches/token)

Counts are W10-BASE §1's audited family table (1,027 launches, all four ranks, 100 % coverage,
`INFERNO_KERNEL_AUDIT_SKIP=300`, `--scenario decode --dense-mode layer-split --context 4096`).
`class` is the question the brief asks: **does any *launch argument value* change from token to
token** (pointers to buffers whose *contents* change do not count — a graph freezes argument
values, not buffer contents).

### 4.1 Families

| family (kernel) | n | launcher (file:fn) | class |
|---|---:|---|---|
| `gemv_q8_rows` (GDN in_proj_qkv, in_proj_z, out_proj) | 108 | `exec.zig:14837` `projectBf16Activations` → `gemv.launchGemvQ8Rows` (`gemv.zig:2542`) | **invariant** (n, k, tokens=1, pointers) |
| `gemv_nvfp4_f32_split_grouped_gate_up` | 48 | `exec.zig:10054` `routedExpertSlabGrouped` → `gemv.zig:1144` | **args invariant** (table ptr, n, k, **group_count=10**) — *contents* vary with the route |
| `gemv_nvfp4_f32_split_grouped` (routed down) | 48 | same fn → `gemv.zig:1086` | **args invariant** — *contents* vary |
| `ew_hyper_up_bf16` | 96 | `elementwise.zig:2101` `launchHyperMixDecodeRows` (`hyper_up_bf16_rows`) | **invariant** |
| `ew_hyper_down_bf16` | 96 | same (`hyper_down_bf16_rows`) | **invariant** |
| `ew_hyper_norm_bf16` | 96 | same (`hyper_norm_bf16_rows`) | **invariant** |
| `gemv_q8_qsplit_f32x` (QSA q_proj) | 12 | `exec.zig:12812` `projectQHeads` → `gemv.zig:2836` | **invariant** |
| `gemv_q8_pair_f32x` (shared g/u ×48, attn k/v ×12) | 60 | `gemv.zig:2958` | **invariant** |
| `gemv_q8_rows_f32x` (shared down ×48, o_proj ×12) | 60 | `gemv.zig:2802` (+ `RowInjection` tail) | **invariant** |
| `moe_router_row_topk` | 48 | `exec.zig:6901` `loadedRouterRowTopk` → `moe.zig:launchRouterRowTopk` | **invariant** (writes `moe_indices`/`moe_weights`, `router_arrived`) |
| `gdn_decode_reg_state` | 36 | `exec.zig` `gdnBlockLoaded` → `gdn.zig` | **invariant** |
| `model_gdn_decode_prologue` | 36 | `glue.zig:647` `launchGdnDecodePrologue` | **invariant** |
| `gemv_bf16_rows` (GDN in_proj_a+b, combined) | 36 | `combineBf16Rows` → `launchBf16Rows` | **invariant** |
| `model_moe_combine` | 48 | `glue.zig:885` `launchMoeCombine` | **invariant** (reads `moe_slots`/`moe_indices` **on device**) |
| `moe_silu_mul` | 48 | `moe.zig` (`launchSiluMul`) | **invariant** |
| `gemv_q8_rows_f32` (lm_head bands, 4 parallel) | 4 | `exec.zig:5615` `forwardHeadBand` | **invariant** (window = 1, first_row = 0) |
| `indexer_project_staged` | 12 | `kernels/attention.zig:1115` | **invariant** |
| `indexer_norm_rope_q_append_key` | 12 | `attention.zig:1172` `normQueriesAndAppendKeys` | **past-derived: `arena_length`** |
| `indexer_pool_blocks` | 12 | `attention.zig:1248` `poolBlocks` | **past-derived: `first_block`, `block_count`** *and* **conditionally launched** (`if (blocks > first_block)`, `attention.zig:1016`) |
| `indexer_block_scores_tc` | 12 | `attention.zig:1288` `scoreBlocks` | **past-derived: `block_count`, `first_block`** |
| `indexer_group_topk` | 12 | `attention.zig:1361` `groupTopk` | **past-derived: `group_blocks`, `first_block`** |
| `indexer_expand` | 12 | `attention.zig:1397` `expandSelected` | **invariant** (rows, slots, ratio, block_topk) |
| `model_gather_key_value_bf16` | 12 | `exec.zig:14289` `gatherRow` → `glue.zig:232` | **past-derived: `count`** (`selectionCount(past+1,…)`) |
| `attn_prefill_row` | 12 | `exec.zig:14227` `attendRow` → `attention.prefill` | **past-derived: `count`** |
| `rope_apply_rotary_pair` / `ew_rmsnorm_grouped_pair` / `model_sigmoid_mul_bf16` | 36 | `attention.zig:applyRopePair`, `elementwise.launchRmsnormPair`, `glue.zig:449` | **invariant** (positions are a *pointer*; the buffer's contents change) |
| PLE: `ple_gate` / `ple_norm_conv` / `ple_cast_rows` / `ple_conv_state` / `ple_conv_apply` / `model_cast_f32_bf16` | 6 | `exec.zig:4821` `runPle` → `ple_block.runCaptured` | **invariant** (the 16 n-gram ids are a host-derived *upload*, `id_stream.appendAll`) |
| `ple_project_bf16` | 2 | `exec.zig:4821` | **invariant** |
| `ew_argmax_partials` / `ew_argmax_pairs` | 7 | `elementwise.zig:2360` `launchArgmax` (2 launches per call) | **invariant** |
| **total** | **1,027** | | |

### 4.2 What the classes add up to

| class | n | share |
|---|---:|---:|
| argument-invariant | **955** | 93.0 % |
| past-derived value in an argument | **72** | 7.0 % |
| — of which *conditionally launched* (`indexer_pool_blocks`) | **12** | 1.2 % |

Per layer the structure is exact: **GDN 19** = 6 hyper + 6 dense + 7 MoE; **indexed 27** = 6 hyper
+ 14 attention + 7 MoE; `36 × 19 + 12 × 27 = 1,008`; the remaining **19** are the 4 head bands, 7
argmax, 6 PLE and 2 PLE projections. *(Accounting note: `loadEmbeddingLoaded` also issues
`hc_count = 4` `moe_convert_f32_rows` on rank 0 — 4 launches that this table's sum has no room
for. Either the audit's argmax row is 3 not 7, or those 4 are filed inside a family row; the
build lane should reconcile it with one `grep` of the audit log. It changes nothing at the margin
of a 1,027-launch inventory.)*

Per rank (`14/12/10/12` layers, 3 indexed each):

| rank | layers | layer launches | outside the walk | total | past-derived |
|---|---:|---:|---:|---:|---:|
| 0 | 14 (11 GDN) | 290 | PLE 8, embed 4, head 1, argmax ~2 | **~305** | 18 |
| 1 | 12 (9 GDN) | 252 | head 1, argmax ~2 | ~255 | 18 |
| 2 | 10 (7 GDN) | 214 | head 1, argmax ~1 | ~216 | 18 |
| 3 | 12 (9 GDN) | 252 | head 1, argmax ~2 | ~255 | 18 |

### 4.3 The copies and host synchronises (not launches, but they are commands too)

Per token, from the copy-site tables (`state.zig:75` `CopySite`) and the code:

| command | n/token | class | site |
|---|---:|---|---|
| `route_ids` D2H + `cuStreamSynchronize` | 48 | **per-token** | `exec.zig:7237` |
| group-table H2D (pair + down) | **96** | per-token *contents*, fixed address | `exec.zig:10176`, `10186` |
| `gemv_group_events[slot]` poll + record (ring) | 48 | per-token | `exec.zig:10094`, `10208` |
| selection-list D2H + sync | 12 | per-token | `attendByBatch` → `downloadUnionLists` |
| argmax index + value D2H + sync | 8 (2 × 4 ranks) | per-token | `exec.zig:6009`, `6014` |
| `positions` H2D + sync | 4 (1/rank) | per-token | `exec.zig:4609` |
| `embedding_rows` H2D + sync | 1 (rank 0) | per-token | `exec.zig:6193` |
| PLE n-gram id H2D | 1 (rank 0) | per-token | `ple_block.runCaptured` |
| finite-mask seed + read | 8 (2/rank) | per-forward | `exec.zig:4430`, `4475` |
| KV append `copy_d_to_d` ×2 per indexed layer | 24 | **per-token destination offset** (`past`) | `exec.zig:13430` |
| peer copy (residual) ×3 | 3 | per-token | `exec.zig:4300` / `4270` |

**A graph does not absorb copies** (G1 §3: copy nodes cost 1,547 ns against 1,687 eager = 92 %).
So every per-token copy that can be replaced by a kernel or deleted is worth more than a graph
node: 96 group-table copies → 48 resolver kernels (mechanism A) is a *win* in itself; the 24 KV
append copies → 12 append kernels (§5.4) deletes 12 commands.

## 5. Mechanism (a) — device-side route consumption

### 5.1 What it deletes and what it adds

Deletes, per token: the 48 `route_ids` readbacks **and their 48 `cuStreamSynchronize`**, the 96
group-table H2D copies, the 48 ring event records, `planRoutedPairs`' host sort, 10
`provider.slab()` metadata walks per layer (`loaded.zig:6466`), and the 48 `gemv_group_events`
polls. Adds: **1 `moe_route_resolve` launch per layer** (48) and three small device tables.

Net command count: **−144 (copies + events) − 48 (readbacks) + 48 (resolvers) = −144 commands**,
plus the 48 host syncs gone. At 1.14 µs/command `[derived]` **−0.16 ms** of the per-command term
and **−0.34 ms** of the exposed drains once the sync itself goes (A2). A1 (sync kept) therefore
buys **~0.2 ms**; A2 buys **~0.4 ms more**.

### 5.2 The three device tables (per rank, one page-scale side buffer each)

| table | shape | bytes (rank 0, 14 layers) | written by |
|---|---|---:|---|
| `slab_dir` u32 | `[rank_layers × experts_total]` → slot index, `no_slot = 0xFFFFFFFF` | 14 × 512 × 4 = **28,672** | `TierProvider.prepare` after `tier.planLayer` (`loaded.zig:6651`) for every planned move and every eviction; one 4-byte H2D per entry, or one row copy per layer |
| `slab_scale2` f32 | `[rank_layers × experts_total × 2]` (gate/up share one `weight_scale_2`, `loaded.zig:6500`) | 57,344 | once at open, beside `slab_index`; immutable (a scale never moves) |
| `slab_extents` u64 | `[rank_layers × 12]` — the intra-slab byte offsets of gate/up/down packed+scales | 1,344 | once at open |

Plus `pool_base` and `slot_stride` as kernel arguments (constants: `tier.slotBuffer(slot)` is
`base + slot × stride`, `multi.zig`; the tier's `slab_stride_bytes`).

`assert`-able invariants (the codebase's style): the directory is sized from `layersOf(rank)` at
reservation (like `exec.zig:3355` `allocateRouterCounter`) so an over-indexing layout cannot be
built; every write is `state_module.view`-bounded; the residency bit is `no_slot` and not a
separate flag, so a stale slot number cannot be read as valid.

### 5.3 The resolver kernel

`moe_route_resolve` in `core/src/kernels/moe.cu` (one kernel, one block, `top_k` threads, no
shared memory, no tensor pipe — AGENTS rule 37 does not apply):

```
in : indices[top_k] (device u32, written by moe_router_row_topk)
     slab_dir, dir_offset = local_layer * experts_total
     slab_scale2, slab_extents, pool_base, slot_stride
     stream_in, moe_act, moe_expert_out pointers; hidden, inter, combine_layout
out: pairs[top_k]  (F32GroupPair, 56 B each — the same bytes routedExpertSlabGrouped writes)
     groups[top_k] (F32Group,      40 B each)
     route_pairs[2*top_k] (source row, destination row)
     resolved[top_k] (slot indices, read back only by the audit and by noteReads)
     miss_flag (u32 word; 0 = every selected expert was resident)
```

Body, per thread `i` (one expert, no cross-thread interaction):

1. `id = indices[i]`; `slot = slab_dir[dir_offset + id]`;
2. `slot == no_slot` → set `miss_flag = 1`, write a record of zero pointers, continue;
3. `base = pool_base + slot × slot_stride`;
4. `pairs[i] = {base+ext[0], base+ext[1], base+ext[4], base+ext[5], x = stream_in,
   y = moe_act + i·inter·4, gate_scale_2, up_scale_2}`;
   `groups[i] = {base+ext[8], base+ext[9], x = moe_act + i·inter·4,
   y = moe_expert_out + dst_row·hidden·4, scale_2}`;
   `route_pairs[i] = 0; route_pairs[top_k + i] = dst_row`.

`dst_row = i` under `combine_layout == .slot` (`combineRow(slot, &single, expert)` returns the
slot), and `id` under `.expert` (`state.zig:1057` `fillCombineSlots` is the same mapping). Both
are one line and one `assert`.

**Bit-identity argument.** The resolver writes the *same structs with the same values* the host
writes today (`routedExpertSlabGrouped`'s loop, `exec.zig:10117–10158`): the same pointer
arithmetic from the same `packedMatrix` extents, the same `scale_2`, the same `x`/`y`. The
grouped GEMV blocks are independent per `blockIdx.y` (its own test compares every group's bytes
against one launch per expert, `gemv.zig:12076`), so the **table row order cannot change a
result** — the resolver may write in router order rather than `plan.experts`'s ascending order,
which removes the need for a sort. `group_count = top_k` is a constant (top-k over 512 experts
returns 10 distinct ids; `provider.capacity = min(pool_slots, top_k)` = 10, `loaded.zig:5994`) —
today it is `batch.len` from the counting sort and is also always 10.

**Ordering.** The resolver must read a slot only after its copy has landed. In the steady state
(`planLayer` returns 0 moves) there is nothing in flight and this is free; when a move *is*
planned the existing per-slot read markers and `awaitPending` (`loaded.zig:6478`) order it — the
build rule is: **a layer with ≥ 1 planned move takes the eager path** (§6.5).

### 5.4 The three launch-argument fixes that make the step capturable

Only the 72 past-derived launches block a graph, and only six kernels produce them. All six
already take a `u32` "how long is the arena / how many slots" argument that the host computes
from `past`; the fix is the same in each: **read the length from a device word instead of an
argument value** (a pointer argument is invariant; its contents change per token).

| kernel | argument today | fix |
|---|---|---|
| `indexer_norm_rope_q_append_key` (`attention.zig:1172`) | `arena_length` | read `arena_length` from `state.arena_length` (device) |
| `indexer_pool_blocks` (`1248`) | `first_block`, `block_count` | derive both from the device length; **launch it unconditionally** with `block_count = 0` early-returning (a 1-line guard) so the node set is fixed |
| `indexer_block_scores_tc` (`1288`) | `block_count`, `first_block` | derive from the device length |
| `indexer_group_topk` (`1361`) | `group_blocks`, `first_block` | derive from the device length |
| `model_gather_key_value_bf16` (`glue.zig:232`) | `count` | derive `selectionCount(visible, ratio, block_topk)` on device |
| `attn_prefill_row` (`exec.zig:14227` → `attention.prefill`) | `count` | same expression on device |

`state.arena_length`: a new `u32[1]` device word in `State` (`state.zig:397` region, allocated in
`allocateForwardBuffers` like `moe_token_rows`), written once per forward by the **same** upload
that writes `positions` (`uploadPositions`, `exec.zig:4609`) — one `uploadRawPairAt`, which
already exists (`state.zig:1699`) and takes one barrier for two copies. Note `positions[0]` **is**
`past` at T=1 (`positions_host[0] = past + 0`), so the kernels could read `positions[0]` with no
new buffer at all; a dedicated word is cleaner (an i32 position read as a u32 length is the kind
of overloading that produces a defect later).

The KV append (`exec.zig:13430`, two `copy_d_to_d` at offset `past·kv_dim·2`) has the same
problem in copy form: a graph memcpy node freezes its destination pointer. Fix: one kernel
`model_append_kv(rows, key, value, arena_length)` writing both rows at the device-read offset —
**1 launch replacing 2 copies** (a byte copy, bit-identical by construction; the `d2d` copy is
`memcpy`).

**Blocker to check first (G1 §3, not priced there):** the attention module runs on its own
stream and the executor fences with `attentionFeedFromCompute` / `attentionReturnToCompute`
(`exec.zig:13283`, `13298`). A capture that contains `attention.stream` work must open a **fork**
on that stream with an event recorded inside the capture; `cuStreamWaitEvent` inside a capture on
an event recorded *outside* it is `capture_unsupported`. So the graph region must capture **both**
streams (`beginCapture` on the compute stream, then on the attention stream after a captured
event), or the indexed block must move to one stream (a bigger change: the second stream exists
because the indexed module owns its queue, `exec.zig:9`). **This is a 1-hour experiment, not a
guess: it should be S0c, before any build, because it decides whether "per-manifest graph" is a
2-stream capture or the attention module joins one stream.**

### 5.5 A1 vs A2 — the residency problem, named honestly

The route readback exists because the tier must know the route **before** the layer's products
run. A device-side resolver removes the *host work* but not the *knowledge*: the host still has
to know whether every selected expert is resident, or the products would read a slot that holds
another expert's bytes.

**A1 (safe, ships first): keep one host sync per layer, read the 4-byte `miss_flag` instead of
the 40-byte ids.**

* the exposed window is then *wake + the shared-expert launch*, which is what W2-E measured as
  **7 µs/layer** — so A1 does **not** shrink the exposed term; it deletes the 96 copies, 48 ring
  events, the ring's `event.completed()` poll and all of the host-side plan/prepare/slab work
  from the region (which the shared expert already covered).
* **predicted: −0.15 to −0.25 ms/token** `[prediction]` — below the rule-44 bar (0.38 ms) on its
  own. **A1 is justified only as A2's and (b)'s prerequisite**, and this note says so rather
  than dressing it up.
* bit-identical by construction (§5.3) — the gate is `0fbd2d6b82aea526` ×2 and the 64-step id
  chain, not a KLD arm (no arithmetic changes; rule 19's first class).

**A2 (the prize): drop the sync.** With the sync gone the host queues the whole layer ahead of
the device; the exposed 0.34 ms goes, 48 more commands go, and — this is the point — **the step
becomes capturable**.

The miss safety problem, and the design that closes it:

* A miss cannot be made *impossible* cheaply: holding all 512 experts of a rank's 14 layers is
  14 × 512 × 2.7648 MB = **19.8 GB against a 16 GB card** (`slabOfExpert`, `placement.zig:1825`;
  slab 2.7648 MB from the tier note). Route prediction is not it either: lag-1 overlap is
  **44.6 %** (I-069), window *k* = 8 covers 80 %, *k* = 16 covers 90.2 % — never 100 %.
* So A2 is **speculative with a detection point at the end of the step**:
  1. the resolver writes `miss_flag`; on a miss it writes zero-pointer records so the products
     cannot fault while the token is already known to be void;
  2. at the end of the step the host reads **one** word (piggybacked on the existing
     `finishFiniteness` readback, `exec.zig:4475` — one copy, no new barrier) plus the
     per-layer flags in one 48-word read;
  3. any miss → **the token is re-run through the eager path**, after restoring the state the
     token mutated. The machinery exists: `snapshot.RowPoints` / `gdn.RowStateShadow` capture the
     GDN recurrent state and the conv ring per row and `restore_row` puts them back (`verifySequence`,
     `loaded.zig:8634`; W9-MTP4 "restore row m in place + truncate the KV cursor, no forward"),
     and the KV rows are position-addressed so `State.length = position` truncates them with no
     copy.
  4. **cost of a miss: ~20 ms** (the re-run) plus ~0.1–0.2 ms/row of capture. So A2 is gated on a
     **measured miss rate on a natural-prompt 64-step burst**, not on the bench's repeated
     prompt: W10-BASE's tier line reads **0 cold fetches, 0 PCIe slabs** for the campaign shape,
     which is a *repeat* artefact. The gate is: `cold_fetches/token ≤ 0.02` over a 64-step burst
     on a natural prompt (`--past-tokens 16` plus non-cyclic ids), i.e. ≤ 1 miss in 50 tokens;
     at 1 miss/token the retry would cost +20 ms and A2 must be **switched off by default**
     (`INFERNO_ROUTE_SPECULATIVE`, default off, flipped only after the number).

**A2 also needs `noteReads` re-thought**: today the host records a per-slot read marker after
each batch's products so a later fetch lane waits it before overwriting the slot
(`exec.zig:8122`, `loaded.zig:7023`). Without the host knowing the slots, the conservative
replacement is one event per *layer* on the compute stream (`slice_done` already exists as a
pattern, `exec.zig:2296`) that a `planLayer` waits when it is about to evict. Steady state
(no moves) pays nothing; the cold path pays a coarser fence, which is the right trade because the
cold path is not the one being optimised.

### 5.6 What (a) does not touch

No arithmetic changes at all: routing is the same router, the same top-k, the same expert set,
the same order of products per row. So **no KLD arm is owed** (rule 20 triggers on arithmetic);
the gate is bit-identity plus the existing quality control unchanged.

## 6. Mechanism (b) — a persistent CUDA graph per rank

### 6.1 What the surface has today

`core/src/hw/graph.zig` resolves **7** driver symbols (`stream_begin_capture_v2`,
`stream_end_capture`, `instantiateWithFlags`, `graph launch`, `graph node count`,
`graph destroy`, `exec destroy`) — **no `cuGraphExecKernelNodeSetParams`, no
`cuGraphKernelNodeGetParams`**. So today the only way a graph can be reused across tokens is
**token-invariant node arguments**; per-token argument patching would need 2–3 more symbols and a
recorded node-index map, which is the second-best route (it also costs ~72 driver calls/token,
≈0.1 ms of host, hidden but not free).

Measured prices (G1 §3, `graph.zig:graphCaptureCost`, 1,661 nodes):

| | measured |
|---|---|
| `cuGraphLaunch` of a 1,661-node kernel graph | **3 µs** (1.8 ns/node) |
| first launch of a fresh exec | 145 µs |
| capture of the 1,661-node region | 410 µs |
| instantiate | 1.04 µs/node |
| **copy** node | **1,547 ns at every launch** (92 % of eager 1,687 ns) — *not absorbed* |
| refused inside a capture | any `cuStreamSynchronize` / synchronous copy → `capture_unsupported` |

So a **per-token** capture is dead by construction (capture 410 µs + instantiate ≈ 4.2 ms/token
across four ranks, G1 §3), and a **persistent** graph needs the node args frozen.

### 6.2 The regions a per-rank persistent graph can cover

Break the per-rank step at the two things a capture refuses or cannot hold:

* the **route sync** (removed by A2),
* the **hop** (`sendResidual`/`receiveResidual`: `cuStreamSynchronize`, `cuMemcpyPeerAsync`,
  condvar gates) — one per stage boundary,
* the **head phase** (`forwardHeadBandSplit`: two host barriers, a peer copy of the activation
  window, two D2H readbacks per rank, a host reduce) — stays eager.

Everything else is layer work and is invariant once §5.4 is done. Node counts after (a)
(1 resolver per layer, 1 KV-append kernel per indexed layer):

| rank | layers | nodes per GDN layer | nodes per indexed layer | total | graphed | eager |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 14 (11 GDN, 3 QSA) | 20 (19 + resolver) | 29 (27 + resolver + kv-append − 2 copies) | 319 (incl. PLE 8, embed widen 4) | **319** | head band, argmax ~2 |
| 1 | 12 (9, 3) | 20 | 29 | 267 | **267** | head, argmax |
| 2 | 10 (7, 3) | 20 | 29 | 227 | **227** | head, argmax |
| 3 | 12 (9, 3) | 20 | 29 | 267 | **267** | head, argmax |
| | | | | **1,080** | **99.4 % of the ~1,087 launches** | 7 |

**Replay cost:** 4 replays per token × ≤ 3 µs = **≤ 12 µs/token** (host). It replaces ~1,027
`cuLaunchKernel` calls ≈ **1.75 ms/token of host issue** (`1,027 × 1.7 µs`), which is **already
hidden** (G1 §2: the device is busy 98.8 % of the compute) — *that* is why G1 priced a
persistent per-layer graph at only 0.1–0.2 ms and why the brief's "1,027 × 2.3 µs if graphs
absorb it" is the only quantity in play.

**One-off cost per rank:** capture ≈ 0.25 µs/node (410/1,661) × 319 ≈ 80 µs; instantiate
1.04 µs/node × 319 ≈ 0.33 ms; first launch 145 µs → **≈ 0.55 ms, once per process** (and again
on any re-reservation of state — key the invalidation on the state reservation epoch,
`hw/epochs.zig`, so a moved buffer cannot be read by a stale exec).

### 6.3 What is NOT captured, and why it is fine

| not captured | why | cost |
|---|---|---|
| the 3 hops (`sendResidual`/`receiveResidual`, gate publish/await, `copy_stream` + events) | host sync + condvar + peer copy — a capture refuses `cuStreamSynchronize` and cross-context peer copies; and the next token does not exist, so there is nothing to prefetch | unchanged (0.25–0.45 ms, §2.3) — **this is a separate lever** |
| the head band phase (`forwardHeadBandSplit`, `exec.zig:5921`): `head.barrier.wait()` ×2, the peers' 5120-byte activation `copy_peer`, the per-rank band head (1 launch), `launchArgmax` (2), 2 D2H readbacks per rank, the host reduce | **host barriers** and host readbacks inside it; the band head's inputs come from a peer | unchanged (~0.1–0.2 ms). The band head + argmax *could* be a second small graph (3 nodes) once the readbacks are the only sync left — not worth it before the relay is priced |
| the token relay (Rust channels, FFI, `setCurrent`, the unconditional `arena rank=` print, `uploadPositions`, the embedding gather) | outside the engine's streams entirely | unchanged; §2.4 — **the biggest single term** |
| rank 0's embedding gather + H2D, the PLE n-gram id derivation + H2D, `positions`/`arena_length` H2D, the finiteness seed/read | host-derived *contents*: the buffers' addresses are fixed, so the **copies are issued eagerly before the replay** and the graph reads the new contents. They must not be *inside* the graph (copy nodes are 92 % of eager, and a synchronous copy is refused) | 6 commands/token, unchanged |
| any layer whose `prepare` planned ≥ 1 move (a **cold fetch**) | needs host-driven copies on the fetch lanes, per-slot event waits and the eager table build | eager fallback for that layer (§6.5) |
| the instruments (`INFERNO_KERNEL_AUDIT`, `INFERNO_LAYER_COST`, `INFERNO_LAYER_FAMILY`, `INFERNO_HOST_GAP`, `INFERNO_ROUTE_AUDIT`) | events and host laps between launches; a graph has no hook point | force the eager path |
| `guards.enabled()` (`verifyGuards`, debug only) | host readback per layer | force the eager path |

### 6.4 The decisive unknown: does a graph absorb the 1.17 ms?

The per-command price (§2.1) is a **device-side** turnaround between stream commands (the
event-bracket inflation proves a bare event record costs 1.14 µs of device time). A graph replay
is **one** stream command, but the GPU still dispatches 1,080 nodes. Whether the graph scheduler
dispatches a node more cheaply than a stream launch is **not measured on this box** — and it is
the difference between (b) being worth **0.1 ms** (G1's number: only the launches inside the
exposed window) and **1.1 ms** (the whole per-command term).

**S0a decides it, before any build work**, and it is a test-only edit to a function that already
times both halves:

```zig
// core/src/hw/graph.zig, graphCaptureCost (line ~430)
cost.eager_ns = timer.lap();
try stream.synchronize();                 // <-- time this: eager_drain_ns
...
try exec.launch(stream); cost.launch_ns = timer.lap();
try stream.synchronize(); cost.drain_ns = timer.lap();   // already timed
```

`per_node_absorbed = (eager_drain_ns − drain_ns) / nodes` over the 1,661-node `KernelEmit`
population:

* **≥ 0.8 µs/node** → a graph absorbs the device-side turnaround → (b) is worth ≥ 0.85 ms →
  **build it** (S4 below).
* **≤ 0.2 µs/node** → (b) is worth ≤ 0.2 ms → **do not build it**; the 2.82 ms is host- and
  relay-shaped, and the campaign's next lane is §7, not §8.
* between → build the small thing only: the group-table copies removed by (a) are already the
  larger half of that band.

### 6.5 The fallback contract (how the eager path stays correct)

One predicate, one spelling, asserted from both sides — the pattern the codebase already uses
for `attnInjectionRidesInOutProj` (`exec.zig:5392`) and `moeInjectionRidesInCombine`
(`exec.zig:5370`):

```zig
fn graphReplayEligible(self: *const Model, tokens: u32) bool
// tokens == 1 and past > 0 (the steady step) and
//   route_speculative is on (A2) and no layer of this step planned a fetch and
//   none of: check_layers-with-guards, probe, route_audit, host_gap, cost,
//   cost_family, kernel_audit, head_row_argmax, row_capture,
//   and state reservation epoch == the graph's captured epoch
```

`forwardSlice` asks it once; both branches `assert` the predicate's value. A cold step (any
`planned > 0`) is detected **before** the replay: the tier's `prepare` runs per layer on the
eager path, so a step that fetches is a step that never replays. **The graph is never launched
with an argument set it was not captured with**: the resolver reads the directory at run time,
so a residency change is consumed by the next replay without re-capturing — that is the whole
reason the directory is a device table and not a host-built table.

A miss inside a replay is A2's problem, not the graph's: the flag is written by the resolver
node, read at the end of the step, and the token is re-run (§5.5). A graph capture *invalidated*
by a re-reservation is caught by the epoch assert, not by a wrong answer.

## 7. The term neither mechanism touches (and it may be the largest)

If §2.5's closure holds, the 2.82 ms is ~1.17 per-command + **0–1.26 relay** + 0.25–0.45 hops +
0.34 exposed. Both candidates in this brief are 930 lines of design against the *second* and
*third* largest terms, while the largest is a host-path relay the brief does not mention as a
candidate. That is a fact about the ledger, not a reason to abandon the brief's direction:

1. **A1/A2 are still right** because they are (b)'s only path and because 0.5 ms is 13 % of the
   3.96 ms gap;
2. **but the lane that outranks them is a relay lane**, worth up to 1.26 ms for a host-path
   cleanup. Concretely, in order of price-per-line:
   * **gate the `arena rank=` print** at `loaded.zig:7812` (`if (getenv("INFERNO_ARENA_AUDIT") !=
     null)` or a once-per-process flag) — one line, four threads writing one fd per token today;
   * **replace the two `head.barrier.wait()` calls** (`exec.zig:5956`, `6046`) with an event-free
     design: the tail already gets every rank's argmax pair via two D2H copies; if the peers
     instead `copy_peer` their pair (8 bytes) into the tail's buffer and the tail reduces on
     device, the two host barriers and six of the eight readbacks go (the tail still reads one
     16-byte pair);
   * **the hop**: at depth 2 the producer's `stage.stream.synchronize()` + the consumer's condvar
     `awaitPublished` are 3× per token; a device-side publish (a sentinel word + an event) removes
     the condvar and keeps the ordering;
   * **`uploadPositions`' copy+sync** can ride the `arena_length` upload (§5.4) and the positions
     buffer only needs one word at T=1.

   Each is small; together they are the largest single lever left in the step and **none of them
   is a graph or a device-side route**.

**Recommendation to the supervisor: dispatch S0b (the relay + hop instrument) *with* the build
lane, not after it.** The instrument is ten lines in `perfbench` and it decides whether this
note's chosen mechanism is the right next 900 lines or whether the relay lane should go first.

## 8. Priced plan and the choice

### 8.1 The two candidates, priced against the four terms

| term | ms | (a) A1 | (a) A2 | (b) graph |
|---|---:|---|---|---|
| per-command device turnaround (1.17) | 1.17 | −0.16 | −0.16 | **0 or −1.17** (S0a) |
| token relay (0–1.26) | 0–1.26 | 0 | 0 | 0 |
| hop rendezvous (0.25–0.45) | 0.25–0.45 | 0 | 0 | 0 |
| host-exposed drains (0.34–0.40) | 0.34–0.40 | ~0 | **−0.34** | ~0 (they are the syncs, which stay unless A2) |
| head band + barriers (0.1–0.2) | 0.15 | 0 | 0 | 0 |
| **candidate total** | | **−0.16** | **−0.50** | **−0 to −1.17, needs A2** |
| build size | | M (1 kernel + 3 tables + provider edits + tests) | M–L (+ snapshot retry, + miss gate) | L (capture boundaries, 2-stream fork, epoch invalidation, fallback contract) |

**(b) without (a) is not expressible**: a capture refuses the 48 host syncs (`hw/graph.zig:19`,
`capture_unsupported`), so the only graph that does not need (a) is the 31-node post-readback
per-layer region G1 already priced at 0.1–0.2 ms (and G1 declined it).

### 8.2 The choice

**Chosen: mechanism (a), staged A1 → A2; mechanism (b) as S4, gated on S0a, S0c and A2.**

```
S0  instruments + the three gates (no engine change; one short lock window)
     S0a  graph-absorb: time graphCaptureCost's two synchronises           (hw/graph.zig, test-only)
     S0b  relay + hop lap: per-rank burst ms/token vs burst wall; print   (perfbench.rs:1469 +
          Timings.hop_wait_ns and Timings.handoff_ns per rank              a 10-line readout)
     S0c  2-stream capture probe: capture a 3-node region with one        (hw/graph.zig test)
          attention.stream fork; expect success, not capture_unsupported
    ---------------- GATE G0: A1/A2 proceed; S4 proceeds only if S0a ≥ 0.8 µs/node -------

S1  the device route path, A1 (sync KEPT, reads a 4-byte miss_flag)
     - state.zig: slab_dir / slab_scale2 / slab_extents device tables + state.arena_length
     - loaded.zig TierProvider.prepare: write the directory entries for every planned move
       and every eviction; expose them through interfaceSlab (one new provider field)
     - kernels/moe.cu: moe_route_resolve (one block, top_k threads) — writes the same
       F32GroupPair/F32Group records, route_pairs and a miss_flag
     - exec.zig moeBlockRouted/moeRoutedSlab: when route_speculative is off, keep the eager
       path; the A1 path replaces the ids readback with the flag read and calls the resolver
       instead of planRoutedPairs + slab()×10 + 2 copies + the ring
     - tests: resolver output == the host's table byte for byte on a real layer; a miss sets
       the flag and the eager path is taken; the miss flag is not stale (a second call)
    ---------------- GATE G1: digest ×2 + 64-step ids identical + lane-gate + wall ≤ control ---

S2  A2: the sync goes (INFERNO_ROUTE_SPECULATIVE, default OFF)
     - the end-of-step flag read rides finishFiniteness (one copy, no new barrier)
     - a miss → restore via snapshot.RowPoints/State.length and re-run the token eagerly
     - gate: a natural-prompt 64-step burst: cold_fetches/token ≤ 0.02 (0.02 × 20 ms ≈
       0.4 ms/token, still net-positive against a 0.34 ms saving ONLY if ≤ 0.017/token;
       state the break-even: 0.34 ms / 20 ms = 1.7 % = 0.017 misses/token)
     - default flip only if the break-even holds on the natural-prompt burst
    ---------------- GATE G2: digest ×2 + ids identical + miss-rate report + wall -----------

S3  the six launch-argument fixes (§5.4) + the KV-append kernel
     - independent of S1/S2; bit-identical; 12 commands removed
     - gate: each kernel's own bit-identity test against its predecessor form (the model
       every fold in W6-TAIL3 used), digest ×2, ids identical
    ---------------- GATE G3: lane-gate + digest ×2 + ids -------------------------------

S4  the persistent per-rank graph   [ONLY if S0a ≥ 0.8 µs/node and S0c passed and S2 is on]
     - hw/graph.zig: keep the graph + exec handles on Model; capture per rank once, at the
       first eligible step; invalidate on the state reservation epoch
     - forwardSlice: graphReplayEligible (§6.5) → replay (one call) else the eager path
     - gate: ids identical to the eager path over 64 steps AND the digest ×2; wall
    ---------------- GATE G4: predicted vs measured per-command absorb (report both) -------

S5  the relay + hop lane (§7) — NOT this lane; dispatch on S0b's number
```

Order rationale, briefly: S0 is one short lock window and it decides whether S4 (the largest
build) is worth building at all; S1 is (b)'s prerequisite and is bit-identical; S2 is where (a)
pays; S3 can be interleaved and is needed by S4; S4 last because it is the only piece whose
prize is unknown until S0a reports.

### 8.3 Predicted wall at each gate (`[prediction]`, control 19.94 ms/token = 50.2 t/s)

| gate | predicted ms/token | predicted t/s | go/no-go |
|---|---:|---:|---|
| control (recorded) | 19.94 | 50.2 | — |
| G1 (A1) | 19.70–19.80 | 50.5–50.8 | **go** — below the 0.38 ms bar alone; justified only as S4's prerequisite, and that justification is written in the commit |
| G2 (A2) | 19.30–19.45 | 51.4–51.8 | **go iff** the miss rate on a natural-prompt burst is ≤ 0.017/token; else ship the flag read without the sync removal (default off) |
| G3 (§5.4) | −0.03 | — | **go** — bit-identical, needed by S4 |
| G4 (graph) | **18.1–19.2** | 52.1–55.3 | **go iff** S0a ≥ 0.8 µs/node; a null result here is a result (G1's 0.1–0.2 ms) and closes the graph question for this tree |
| S5 (relay, separate) | −0.5 to −1.26 | up to 58 | out of this lane's scope; S0b decides |

**Honest ceiling of (a)+(b) on the layer split: 19.94 → ~18.1–18.6 ms/token (54–55 t/s).** Against
basalt's 15.3–16.1 ms this is still 2.0–2.8 ms short, and it does not close the gap. With the two
byte arms in flight (W11-Q8S −0.588 ms [measured]; down-only hc8 −0.36 ms) the step lands at
**~17.2–17.7 ms (56.5–58 t/s)** — closer, still behind. The remainder is the relay/hop (0.5–1.7
ms) and the byte budget's tail (§10).

## 9. Gate discipline for the eventual build

**Nothing here changes arithmetic**, so per AGENTS rule 19 (current wording: digests are an
instrument) and rule 20 (KLD is the arithmetic gate) **no KLD arm is owed** — but a launch
structure change must be **bit-identical by construction**, and that is the cheapest bug detector
this project has:

| gate | command | expected |
|---|---|---|
| prefill determinism digest ×2 | `INFERNO_SHARD_LOAD=1 INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release --test real_determinism -- --nocapture` | **`0fbd2d6b82aea526` ×2**, 0 of 248,320 logits differ (the recorded digest, `kernels/gdn.zig:369`) |
| 64-step decode id chain | `INFERNO_DECODE_IDS=1 … perfbench --scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1` | `279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,198,248045,846,248046,198,248045…` identical across every sample of every commit (W6-TAIL3's chain) |
| the lane's fast battery | `tools/lane-gate.sh` (under `tools/gpu-lock.sh`; it opens all four cards) | fmt, core build, device-free shard, quad-rank group, cargo fmt, clippy `-D warnings`, release build |
| the full gate before the wall | `tools/gate.sh` through `tools/gpu-lock.sh` | tier FULL |
| per-shard while iterating | `zig build test-moe`, `test-attn-ew`, `test-gemm-gemv`, `test-gpu-support` | green, under the lock |
| new bit-identity tests | resolver table == host table word for word; `pool_blocks` with `block_count = 0` is a no-op returning; the KV-append kernel == two `copy_d_to_d` byte for byte; a graph replay of a region == the same region eager, word for word | each with a non-vacuity control (a value that must move) |
| the wall | `tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0,1,2,3 INFERNO_MODEL_DIR=… INFERNO_SHARD_LOAD=1 ./target/release/perfbench --scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1` | 6 samples + ≥ 1 warm-up; quote load and `buff/cache`; control must reproduce 19.94–20.10 within 1 % (rule 16) before any arm means anything |

Discipline notes earned by this campaign, restated because this design trips all three:

* the **control binary must be rebuilt at the lane's start** and must reproduce 19.94–20.10
  within 1 % before the arm is read;
* a **test shard is a co-tenant** — the 24.9→20.1 ms campaign lost a burst to a concurrent
  shard (W6-TAIL3 §3); everything goes through `tools/gpu-lock.sh`, and **never commit while a
  lane is measuring** (AGENTS rule 36 — a commit voids an arm);
* **state the success criterion before the run** (rule 14): each stage's predicted number is in
  §8.3; a stage that lands outside its band is a finding to report, not a number to re-fit.

## 10. What this leaves on the table (the 3.96 ms base gap, re-stated)

```
20.10 ms  current
 −0.16    A1 (device route, sync kept)
 −0.34    A2 (the sync, i.e. 48 × 7 µs)
 −0.03    §5.4 argument fixes
 −0.0–1.17 (b) graph, S0a-gated
 −0.588   W11-Q8S dense Q8_0 scales f32 → f16        [measured, in flight]
 −0.36    W12-BUYBACK down-only hc8                  [priced, in flight]
 −------
 16.4–18.5 ms/token   (54–61 t/s)
 basalt's no-spec fixed term: 15.3–16.1 ms (62–65 t/s)
```

The remaining after that is: the relay and hop (0.5–1.7 ms, S5), the per-layer precision budget
on the Q8 dense (rule 35: 3.45 GB = 51 % of the bytes), and the byte levers W10-BASE §4a priced
and the quality gate has not cleared (dense fold-free −0.84 ms). **This note's mechanisms are
~0.5–1.7 ms of the 3.96; they cannot close it alone and must not be sold as if they could.**

## 11. Base commit, and why

The brief said `git reset --hard origin/main`. **`origin/main` is `22e0394` (2026-12-10, the
I-039 era) and does not contain the decode campaign** — `gemv_nvfp4_f32_split_grouped`,
`moeRoutedSlab`, `INFERNO_HOST_GAP` and the 1,027-launch audit are all absent there (`grep -r
gemv_q8_rows core/src` returns nothing). The campaign trunk is **`lane/w4a8-4x` @ `9eff2a7`**
(the newest commit across all refs, 2026-12-19 02:07, and the branch the night-ledger entries for
this very lane are committed on). This note is written on `lane/w13-ds-4x` branched from
`9eff2a7`, and the design cites that tree. Flagged rather than taken as a licence: if the
orchestrator wants the note rebased onto another trunk it is a one-commit move.

## 12. Provenance

| item | source |
|---|---|
| 1,027 launches, 19.627 ms device in a 20.098 ms clean step, the 3.42 ms room, 2.35 ms bracket, the family table | `.agents/tasks/w10-base-gap-2026-12-18.md` §1, §2, §2b (tree `1631f2d`) |
| the layer-split ranges 14/12/10/12, 3 indexed layers a rank, `slabOfExpert`, `layerKindAt` | `core/src/mem/placement.zig:1549`, `1580`, `1788`, `1825` |
| per-command price 1.14 µs (event pair) | W10-BASE §2b: 22.444 audited vs 20.098 clean = 2.346 ms over 1,027 launches |
| marginal price 1.22 µs/launch (fold) | `.agents/tasks/w6-tail3-launch-folds-2026-12-17.md` §0: 108 launches → −0.132 ms/token |
| host-exposed 7 µs/layer, 0.4 ms/token total, host 100+ µs ahead | NIGHT-LEDGER 2026-12-17 15:40 (W2-E, `INFERNO_HOST_GAP`) |
| relay 1.26 ms/token | NIGHT-LEDGER 2026-12-17 15:50 (W2-D: 21.534 ms/token rank-3 forward vs 22.792 burst) |
| graph prices (3 µs replay, 410 µs capture, 1.04 µs/node, 145 µs first launch, 92 % copy nodes, capture_unsupported) | `.agents/tasks/decode-graphs-2026-12-17.md` §3; `core/src/hw/graph.zig:1`, `graphCaptureCost` |
| `INFERNO_HOST_GAP` phases and the print | `core/src/model/exec.zig:163` (struct), `:7648` (print), `:7237` (the readback), `:7921` (the slab form) |
| the route readback is the rendezvous, not the transfer | `.agents/tasks/route-readback-2026-12-15.md` §2 (2 µs copy, 17.6 ms wait) |
| device-side dispatch is worth "at most ~20 %" on the 38.6 ms tree and needs a device directory + residency check | `.agents/tasks/decode-readback-2026-12-16.md` §0 |
| lag-1 route overlap 44.6 %, k=8 80 %, k=16 90.2 %; window compute refuted at 7.3 ms | `.agents/tasks/issue-069-window-scheduled-moe.md` |
| 0 cold fetches, 480 hot + 4,582–4,825 pool in the campaign shape | W10-BASE §1 tier lines |
| tier: `prepare` / `planLayer` / `slab` / `noteReads` / `capacity = min(pool_slots, top_k)` | `core/src/model/loaded.zig:6563` (prepare), `6651` (planLayer), `6466` (slab), `7023` (noteReads), `5994` (batch_slots) |
| hop ring default 2, `receiveResidual`'s publish/copy/event path, 40,960 B a boundary | `core/src/weights/shard.zig:2446`, `core/src/model/exec.zig:4190`, `:2378` (`Stage.bytes`), `core/src/model/collective.zig:187` |
| head band: barriers, readbacks, reduce | `core/src/model/exec.zig:5921` (esp. `5956`, `6027`/`6032`, `6046`) |
| the unconditional per-forward `arena rank=` print | `core/src/model/loaded.zig:7811-7812` |
| invariant/km/host-issue figures (1.69–1.72 µs, 98.8 % busy, 0.5–1.2 ms bound) | `.agents/tasks/decode-graphs-2026-12-17.md` §1, §2 |
| digest `0fbd2d6b82aea526`, the 64-step id chain, the wall command | `.agents/tasks/w6-tail3-launch-folds-2026-12-17.md` §3, §4 |
| rule-44 bar (0.38 ms), the byte arms' prices, the quality gate | W10-BASE §4, §6; `PLAN-beat-basalt-2026-12-18.md` §1, §3 |
