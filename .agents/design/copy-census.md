# The host-copy census — one row per copy site, who reads it, and whether it can move

Lane DH, 2026-12-06, on main `04ae616`. Every host↔device transfer `core/src/model/`
issues is listed here with its consumer cited **by line**, and with the column the
plan asked for that nobody had: **is the reader the shipped path, or the auditor?**

The short answer is in §1 and it changes the lane's premise, so it is first.

---

## 1. The deciding fact: the copies run on the compute stream, so "host blocked" is device time

`State`'s copy queue **is** the executor's compute stream:

- `core/src/model/exec.zig:1622` — `state_module.State.initScoped(allocator, &self.ple.stream, …)`
  (and `:1771` for the fixture path)
- `core/src/model/state.zig:642` — `.stream_handle = queue`

Every forward kernel is launched on the same stream (`self.ple.stream`), and every
counted barrier is `cuStreamSynchronize` **on that stream** (`state.zig:1494`
`synchronizeAt`, `state.zig:1527` `downloadRawAt`). So when the reported table says

```
route_ids  48 copies  15,360 KiB  48 barriers  host blocked 54,648,953 us   (chunk 8,192)
```

it is saying: *the host spent 54.65 s inside `cuStreamSynchronize` waiting for the
compute stream to drain.* A synchronise returns only when the stream is **empty**, so
during those 54.65 s the device was busy — with this layer's router, attention and the
previous layer's MoE, i.e. with work the forward has to do anyway.

Four consequences, all arithmetically checkable, none of them a matter of opinion:

1. **Host-blocked copy time is *inside* the MoE lap, by construction — it is not a
   separate cost.** The route download at `exec.zig:4223` happens inside
   `moeBlockRouted`, which `moeBlock` times (`exec.zig:6794`), so every microsecond of
   `route_ids`' host-blocked time is already counted in `moe_ns`. Measured tonight:
   `moe lap 36,096,992 us` in the same forward whose copies blocked the host for
   `26,873,693 us` — **74 % of the MoE block is the host waiting for the device to
   finish the layer.** Removing the wait means removing the dependency that the MoE
   has on the device finishing, not removing a copy. (The recorded baseline makes the
   same point more bluntly: its copies blocked 26.9 s of a 32.16 s chunk while the same
   instrument printed Σ kernels at 28.15 s — 171 % of one wall, from two measurements
   of it.)
2. **The ceiling on removing *every* copy site is the wall minus the device's own work.**
   Stage 93's 100 %-coverage audit put Σ kernels at **28,151.1 ms of a 32,063.2 ms
   forward (87.8 %)**, i.e. 3,912.2 ms outside every launch window — and that residual
   also holds the (overlapped) PCIe fetch and the host's own turnarounds. So at chunk
   4,096 the entire copy lever is bounded by **~3.9 s of 32.16 s = 12.2 %** on that arm
   — and by less on tonight's 46.29 s one, where the device's share is larger.
3. **A copy *cost* is bytes ÷ link rate, and the bytes are nothing.** At chunk 4,096 the
   whole table moves **~253 MiB** (embedding 20, `route_ids` 7.5, `route_pairs` 15,
   `selection_lists` 192, `selection_index` 12, `selection_mask` 6, `positions` 16 KiB) —
   **39 ms at the measured 6.7 GB/s, 0.08 % of the 46.29 s chunk measured below.** `route_ids` on its own is
   160 KiB per layer, ~24 µs, against a ~560 ms wait beside it. A copy volume three orders
   of magnitude below the wall cannot be 46–84 % of it, however many barriers it issues;
   what the table is timing is the drain, and a drain is the device finishing.
4. **The copy *count* is per-layer, so its host-blocked time is linear in tokens for the
   same reason the wall is:** the wait behind it is the chunk's own device work
   (≈560 ms/layer at 4,096 tokens, ≈1.17 s/layer at 8,192). "Host-blocked time is linear in
   tokens" is a statement about the kernels, not about the copies.

This is stage 92's lesson at the copy level, and it is the same shape: that lane took
barriers **−64.3 % for a wall change of +0.07 %** and recorded *"a sync count is not a
cost"*. The copy sites are the same object seen from the other side.

---

## 2. The census

`T` = tokens in the chunk (4,096 unless stated), `K` = top-k (10), `H` = hidden (2,560),
48 layers (12 indexed, 36 GDN), 512 experts. "copies/forward" is what the measured table
prints; "§4096" is the quantity computed from the code's own formula, for comparison.

| site | issued at | one copy | copies / forward | copies / layer | **who reads it (line)** | shipped path or auditor? | verdict |
|---|---|---|---|---|---|---|---|
| `route_ids` | `exec.zig:4223` (`downloadRawAt` → `.route_ids`, `:4226`) | `T·K·4` = 160 KiB | **48** | **1** | (a) `observeRoute` `exec.zig:4237` → `:4331` — route-lag/window statistics, `INFERNO_ROUTE_STATS` only; (b) `planRoutedPairs` `exec.zig:4749` → counting sort `:4903`–`:4941`, placement `:4943`–`:4982`, uploaded back at `:5003`; (c) the tier's fetch plan: the `batch` cut at `exec.zig:4793` is handed to `cluster.prepare_experts` `:4802` / `provider.prepare` `:4808` | **(b) and (c) shipped; (a) auditor** | **genuinely-host-work** — see §3 |
| `route_pairs` | `exec.zig:5003` → `.route_pairs` `:5006` | `2·T·K·4` = 320 KiB | **48** (only when `T > 1`, `:4999`) | **1** | `routedExpertSlabRows` `exec.zig:5776`–`:5783` (the `source`/`source_rows`/`destination_rows` views) and `routedExpertSlabGrouped` `:5961`–`:5962` | shipped | **needs-a-device-substitute** — no wall effect (§3.2) |
| `grouped_schedule` | `exec.zig:5266` → `.grouped_schedule` `:5269` | `(2·row_max + 3·tile_max)·4` ≈ 350 KiB | **0** on the shipped arm; 48 on the A/B arms | 1 | `groupedBatchProducts*` — tile maps `exec.zig:5477`, `:5538`, `:5567`, `:5661`, `:5689` | **A/B arm only** (`INFERNO_DEQUANT_PREFILL` / `INFERNO_GROUPED_PREFILL`, both off by default: `exec.zig:5027` `routedPrefillPath`, `:5054` `groupedPrefillEnabled`, `:5073` `dequantPrefillEnabled`) | not on the shipped path |
| `selection_lists` | `exec.zig:7773` (`downloadUnionLists`) | `rows·2051·4` = 16.0 MiB at §4096 (48 MiB at §8192) | **12** (one per indexed layer) | 1 per indexed layer | `attendUnion` `exec.zig:7869` → `selection_union.build` `:7908` builds the union index + bitmap on the host | shipped (the chunk tail past 2,048 visible) | **needs-a-device-substitute** (a union-bitmap kernel); ~0.5 % of wall |
| `selection_index` | `exec.zig:7946` (`uploadRawPairAt`) | `count·4` ≈ 8 KiB | **1,536** (§4096: 128 m-tiles × 12 layers) | 128 per indexed layer | `attention.prefill` args `exec.zig:7969` region (`gather_index`), `gatherRow` `:8042` | shipped | **needs-a-device-substitute** (same kernel as `selection_lists`); host blocked 32 ms total at §8192 |
| `selection_mask` | `exec.zig:7946` (paired, no second barrier) | `16·stride·4` ≈ 4 KiB | **1,536** | 128 per indexed layer | `attention.prefill` `.selection_mask` `exec.zig:7969` | shipped | as above |
| `embedding_rows` | `exec.zig:3486` (`loadEmbeddingBf16`) | `T·H·2` = 20 MiB | **1** | — | `stream_bf16` read by the widening into the residual, `exec.zig:3510` | shipped | **genuinely-host-work** — the table is host-side by placement (`plan.md` §3(b)) |
| `positions` | `exec.zig:2708` (`uploadPositions`) | `T·4` = 16 KiB | **1** | — | mRoPE / indexer launch args `exec.zig:7549`, `:7559`, `:7620`, `:7829`, `:7964` | shipped | removable (a device kernel writing `past + t`) for **~0** wall |
| `finite_mask_seed` / `finite_mask_read` | `exec.zig:2522` / `exec.zig:2572` | 8 B each | **1 + 1** | — | `finishFiniteness` `exec.zig:2572` → `firstNonFiniteLayer`, the layer guard | guard (`check_layers`), off in a plain forward | genuinely needed: one 8-byte round trip replaces 48 |
| `argmax_index` / `argmax_value` | `loaded.zig:5277` / `:5283` | 4 B each | **2** | — | the next-token decision, `loaded.zig:5266` and `core/src/model/generate.zig:271` | shipped | genuinely-host-work: the token **is** the product |
| `head_band` | `exec.zig:6699` (`runHeadOnly`) | `band·rows·4`, 66-row bands | **0 in a forward**; `ceil(T/66)` per teacher-forced call | — | `inferno_model_logits_loaded` `loaded.zig:10302` → `runHead` `loaded.zig:2965`; the only callers are **Rust tests** `host/tests/real_logits.rs:91`, `host/tests/real_layers.rs:484` | **auditor only** | **instrumentation, not the shipped path** |
| `selected_experts` | `exec.zig:6967` | `T·K·4` | **0 in a forward** | 1 | `exec.zig:6825`, inside `moeBlock`'s **fixture** branch (`self.fixture().layers[index].moe`, `:6798`) | **reference/fixture path only** | instrumentation |
| `other` | `uploadRaw` / `downloadRaw` default | — | **0** | — | stage 92 measured `other = 0` on every forward: the table attributes the whole count | — | — |

Reading the table by column: **four sites are instrumentation** (`head_band`,
`selected_experts`, the `observeRoute` consumer of `route_ids`, and `grouped_schedule`
on its off-by-default arm), **nine are the shipped forward**, and of those **only
`route_ids` and `route_pairs` are per-layer** — everything else is per-forward or per
m-tile.

### 2.1 The census under-counts: 11 host barriers are not in the table

`host_copy_barriers` counts only `state.zig:1494`/`:1527`. `exec.zig` also calls bare
`stream.synchronize()` at `:7544`, `:7565`, `:7607`, `:7629`, `:7670`, `:7718`, `:7926`
(and `:2060`, `:5399`, `:5935`, `:998`). They are **cross-stream fences** between the
executor's stream and the attention module's own queue — `attendUnion` alone pays one per
union batch, i.e. **1,536 at chunk 4,096, three times the entire counted table**. Each is
a full drain of a stream while the other catches up.

So a report of "1,650 barriers" is a report about `State`'s copies, not about the forward.
Anyone pricing "host in the loop" from that number is measuring a third of it.

### 2.2 And one whole class of transfers is invisible to it: the guard-band pass

`hw/buffer.zig:324` `verifyEntry` copies each guarded allocation's 2 MiB canary band to the
host **one 1 MiB chunk at a time, synchronising after each chunk** (`:337`–`:338`), and
`exec.zig:2473` runs `verifyGuardsAll` after every decoder layer. With the bands on
(`INFERNO_GUARD_BANDS=1`, which is what `tools/gate.sh` exports and what `plan.md` §7j
makes the project default) that is **66 entries × 2 chunks × 48 layers = 6,336 full stream
drains and 6.3 GB of PCIe per chunk forward** — 3.8× the entire counted table in both
barriers and bytes, and **none of it attributed to any `CopySite`**. It is a debug pass,
not a defect; but the copy table is silent about it, and a wall measured with the bands on
is not comparable with one measured off.

---

## 3. Why the two per-layer sites must stay, and what removing them would take

### 3.1 `route_ids` — genuinely host work, twice over

The 300-byte answer to *"who reads the ids"* is **the host's dispatch and the host's
fetch**, not the auditor:

1. **Dispatch.** `planRoutedPairs` (`exec.zig:4749`) is a counting sort over the ids that
   produces the gather/scatter row lists the shipped routed path is *addressed* by
   (`exec.zig:5776`–`:5783`). The device is told *which rows to gather* by a host-built
   table.
2. **Fetch.** The tier's slab placement is driven by the batch list (`exec.zig:4793` →
   `provider.prepare` `:4808`), and
   the slabs are copied over PCIe by the host. At chunk sizes where the route touches
   nearly every expert this is route-independent in *fact* — 40,960 pairs over 512 experts
   selects ~512 distinct — but the batch list still comes from `plan.experts`
   (`exec.zig:4793`), and at `T = 1` it is 10 of 512, so no chunk-size rule can be made
   id-independent without branch divergence between decode and prefill.

Removing this copy therefore requires **device-side dispatch** (a permutation and tile map
built on the device — `moe_permute` `core/src/kernels/moe.cu:622` and `moe_build_tiles`
`:683` already exist for the fixture path) **plus** a fetch that does not need the host to
know the route. That is the "much bigger job" the plan named, and nothing in this census
makes it smaller.

### 3.2 `route_pairs` — the substitute exists, and it buys nothing

A counting sort on the device is the shape `moe_permute` already implements: it writes
`row_index` (position → token) and `assign_pos` (pair → position) from `indices` alone, and
the shipped lists are `sources[place] = token` and
`destinations[place] = combineRow(slot)·T + token`, both derivable from those two tables.
So this site **is** removable with a ~40-line kernel and no new decisions.

It is not worth doing tonight: the barrier it removes fires on an **empty queue** (the
`route_ids` synchronise immediately before it already drained the stream), so its host-blocked
time is the ~10 µs of the copy itself, and the 320 KiB upload is ~50 µs of PCIe. The win is
in the noise floor of the wall, and it would add a kernel to the path that most needs to stop
changing.

### 3.3 The rest

`selection_lists`/`selection_index`/`selection_mask` are the one real *volume* in the table
(576 MiB at chunk 8,192) but their total host-blocked cost is **84.7 ms + 32.1 ms** — 0.4 % of
a 32 s chunk, and stage 92 already recorded that batching two thirds of those barriers moved
the wall by +0.07 %. Their device substitute also needs chunk-sized device buffers, which is
the VRAM the arena does not have (`stage 92`: "irreducible in place"). `positions` and
`embedding_rows` are 16 KiB and 20 MiB per *forward*, not per layer.

---

## 4. What the fix actually is, named

The host is in the routing loop at **one** place that matters, and it is not a copy count:
**`exec.zig:4223`–`:4275`**, the block between the router's top-k launch (`:4198`) and the
first expert launch (`.slab => try self.moeRoutedSlab` `:4275`). In order it is *read the
ids back* (`:4223`), *wait for the compute stream to be empty*, *record statistics if the
auditor asked* (`:4237`), then *build the dispatch on the host* (`:4749`→`:5003`). The
readback is the smallest part of that sequence — 160 KiB — and the **wait** is the whole
≈560 ms/layer, because the stream must drain before its bytes are visible to the CPU.

Two independent changes would each cut that, and neither is a copy removal:

| change | what it deletes | cost | risk |
|---|---|---|---|
| **device-side dispatch** (permute + tile map on device, as the fixture path already does) | the host's dispatch build and the `route_pairs` upload; the ids still come back for the fetch | new kernel + the routed-exactness gate; the fetch still needs `route_ids` | the fetch keeps the per-layer synchronise, so the wall gain is the host turnaround only |
| **route-independent fetch** (fetch a layer's resident set, not the routed set) | the per-layer synchronise entirely — the host would no longer need the ids before queueing the MoE | +PCIe when the route is sparse (decode: 10 of 512), which is the regime where fetch already costs 33.4 ms/step | stage 87 measured the fetch schedule as already optimal; this trades decode for prefill |

Both are architecture, not copies. That is the finding this lane owes the plan: **the
4.6× is not in the copies; the copies are where the wall is *observed*.** The measured
86–88 % of the wall that is kernel time (stage 93) is the thing to attack, and it is the
GEMV-shaped families in `perf/`'s kernel map, not this table.

---

## 5. Measurement

One window under `tools/gpu-lock.sh` (acquired 02:35:13Z on a box whose busiest card read
2 MiB), `perfbench --scenario forward --context 4096 --past-tokens 0 --samples 6
--warmup 12`, ids `.agents/perf/ids-4096-canonical.txt`, `INFERNO_CHUNK_TOKENS=4096`.

**Arm, stated because it is the whole argument:**

| item | value |
|---|---|
| tree | slot-1 @ `04ae616` + this document, `cargo build --release` (core `ReleaseSafe`, `host/build.rs:23`) |
| ids | 4,096, `study.fnv1a64 = 925e9008f57ca325` — the canonical arm, verified in the ledger |
| outcome | `reported` (not void); spread p10 46,283.5 / p90 46,298.0 over 6 samples = **0.03 %** |
| chunk / context | 4,096 / 4,096, one chunk, `past = 0` |
| guard bands | **off** (`INFERNO_GUARD_BANDS` unset ⇒ `hw/buffer.zig:99` returns false) |
| finiteness guard | **on** — `loaded.zig:5227` sets `check_layers` unconditionally |
| dense fp8 | on (the shipped default since stage 64; 301 tensors, 3.55 GB e4m3) |
| routed prefill | `.gemv` — the shipped default (`exec.zig:5027`, both grouped arms off) |

**Wall: 46,293.8 ms median = 11.30 ms/token = 88.5 t/s.**

### 5.1 The copy table at chunk 4,096, measured

| site | copies | KiB | barriers | host blocked | per copy |
|---|---:|---:|---:|---:|---:|
| **`route_ids`** | **48** | 7,680 | **48** | **26,232,458 us (97.6 % of the total)** | **546,509 us** |
| `finite_mask_read` | 1 | 0 | 1 | 526,645 us | 526,645 us |
| `argmax_index` | 1 | 0 | 1 | 73,818 us | 73,818 us |
| `selection_lists` | 12 | 196,896 | 12 | 28,261 us | 2,355 us |
| `selection_index` | 1,536 | 17,180 | 1,536 | 9,026 us | 5 us |
| `embedding_rows` | 1 | 20,480 | 1 | 2,907 us | 2,907 us |
| **`route_pairs`** | **48** | 15,360 | **48** | **2,381 us** | **49 us** |
| `selection_mask` | 1,536 | 8,628 | 0 (paired) | 0 us | — |
| `positions` | 1 | 16 | 1 | 5 us | 5 us |
| `finite_mask_seed` / `argmax_value` | 1 / 1 | 0 | 1 / 1 | 3 us / 3 us | — |
| **total** | **3,186** | **~253 MiB** | **1,650** | **26,869,693 us** | |

It reproduces the earlier table to 0.1 % (26,898,949 µs on the recorded run), so the census
is of the same object.

### 5.2 Three predictions this measurement confirms, and one it refutes

1. **Confirmed — the bytes are irrelevant.** 253 MiB at 6.7 GB/s is **39 ms**; the measured
   host-blocked time is **26.87 s**, 690× the transfer. The clock is the drain.
2. **Confirmed — `route_ids` is the only site that costs anything**: 97.6 % of all
   host-blocked time, 546 ms per layer, which is the chunk's own per-layer device work.
3. **Confirmed — `route_pairs` is worth nothing.** 48 barriers, **49 µs each**, 2.4 ms per
   chunk. §3.2 predicted "a barrier on an empty queue"; measured, it is 49 µs. Removing
   the site with a device-side counting sort would move the wall by **0.005 %**.
4. **Refuted — that host-blocked time is 46–84 % of the wall *as a recoverable cost*.** At
   this arm it is 26.87 s of a 46.29 s wall (58 %), and the wall's own instrument says the
   device is the rest: `moe lap 36.09 s` of the 46.29 s, with the per-layer route wait
   inside it.

### 5.3 The wall does not reproduce, and the baseline contradicts itself

| source | wall @ chunk 4,096 | ms/token | moe lap | host blocked |
|---|---:|---:|---:|---:|
| this lane, today | **46,293.8 ms** | **11.30** | 36.09 s | 26.87 s |
| lane DI, slot-3 tree, 02:19Z — **wall voided** (`load_average.five` moved, possibly including a 43 s `cargo build` of this lane's) | `whole forward 11.3 ms` | 11.3 | 36.09 s | 26.88 s |
| DF, recorded baseline | 32,158 ms | 7.851 | *not recorded* | 26.90 s |
| stage 94 | 24,961 ms | 6.091 | — | — |

Two independent trees tonight measure **11.3 ms/token** at this arm, and the pivot document
(`design/single-gpu-first.md`) already uses **11.30 ms/token / 88.48 t/s** as the shipped
number — so this arm is the one the campaign is now aimed at. DI's *wall* is void and is
quoted only as a second reading of the same shape; its launch counts (§7) are structural.
The recorded 7.851 ms/token does not reproduce, and the baseline is **internally
inconsistent**: the same
instrument that produces the copy table prints `moe lap 36.09 s` on every forward at this
arm — a lap that would not fit inside a 32,158 ms wall. So the 32.16 s figure was measured
under an arm that is not recorded here, and **the 29 % "unexplained gap" cannot be
resolved by bisecting commits until the baseline arm is named** (chunk, context, ids,
bands, dense-HMMA/dequant flags). This is lane DI's call to make; the census only supplies
the observation that a ≤12.2 % copy lever is not the explanation either way.

---

## 6. What this census does not claim

- It does not claim the host is idle while blocked. The host is blocked *because* the
  device is working; the only exposed host time is the turnaround after each drain, and
  that is bounded by the 12.2 % residual in §1.2, not measured per site.
- It does not re-derive stage 93's kernel sum. It quotes it, and the 29 % gap between
  32,158 ms (current main) and 24,961 ms (stage 94) is lane DI's to bisect; the census is
  consistent with either, because a copy lever of ≤12.2 % cannot explain a 29 % gap.
- It does not measure `T = 1`. All quantities above are chunk 4,096 unless stated, and the
  decode step has a different mix (the fetch, not the route, is the wall there:
  33.4 ms/token).

---

## 7. Dispatch-consolidation map (the census's actual target after the pivot)

The campaign pivoted to **property 1 of `.agents/design/single-gpu-first.md`: one dispatch
authority, O(1) launches per forward.** This section is the census pointed at that, and it
needs no GPU: the launch *counts* are structural and are read off the 100 %-coverage kernel
audit (87,179 launched of 87,179 issued, 0 dropped), which is co-tenant-independent even
though the wall beside it was voided.

### 7.1 Where the 87,179 launches go, chunk 4,096

`launches/layer` = ÷48; `×tokens` flags a count that grows with the chunk.

| family | launches | /layer | device ms | share | what issues it (line) | why it is that many | collapse to |
|---|---:|---:|---:|---:|---|---|---:|
| **`gemv_nvfp4_f32_split_rows`** | **44,349** | **924** | 27,036.7 | **58.2 %** | `routedExpertSlabRows` `exec.zig:5838`–`:5888` (`slabGemvRows` per projection) | one launch per (expert, projection): ~308 distinct experts × gate/up/down | **3/layer** (one grouped launch per projection) or **1** (persistent work-queue kernel) |
| **`moe_convert_f32`** | **16,396** | 341 | 56.4 | 0.1 % | `loadEmbeddingLoaded` `exec.zig:3503`–`:3531` | **one launch per (token, hyper-stream)**: 4,096 × 4 = 16,384 `×tokens` | **1** (a broadcast widen) |
| **`moe_silu_mul`** | **14,831** | 309 | 118.3 | 0.3 % | `exec.zig:5838` region, one per expert | one launch per expert | **1 per batch** (`:5673` already launches it over `schedule.rows`) |
| `model_gather_bf16` | 6,144 | 128 | 99.1 | 0.2 % | `gatherRow` `exec.zig:8053`, `:8062` | 2 per union batch, per 16-row m-tile | 2/layer |
| `attn_prefill_mma` | 3,072 | 64/indexed | 582.0 | 1.3 % | `exec.zig:7975` | one per 16-row m-tile, per indexed layer | 1/layer |
| `gemv_fp8_rows_tiled_f32x` | 756 | 15.8 | 4,531.2 | 9.8 % | dense f32-activation projections | one per row-block tile | ~1 per projection (48×3) |
| `gemv_fp8_rows_tiled` | 108 | 2.25 | 3,964.7 | 8.5 % | dense bf16-activation projections | one per row-block tile | ~1 per projection |
| `ew_hyper_mix_bf16_tiled` | 97 | 2 | 5,279.1 | 11.4 % | hyper-connections (stage 94 tiling) | 2 per layer | already minimal |
| `gdn_prefill` | 36 | 0.75 | 3,391.8 | 7.3 % | GDN chunked scan | already ~1/layer | 1/layer |
| `indexer_*` (6 families) | 624 | 13 | 476.0 | 1.0 % | indexer scores/topk/expand | per block | ~3/layer |
| `moe_dense_f32_gemm`, `model_moe_combine`, `moe_router_topk`, `model_record_finite` | 48 each | 1 | 153.1 | 0.3 % | already one per layer | — | — |
| … 20 more families … | ~1,200 | | | | | | |

**Three families are 86.7 % of all launches** (`gemv_nvfp4_f32_split_rows`,
`moe_convert_f32`, `moe_silu_mul`) and **two of the three are the same routed path**: the
per-expert GEMV chain is 44,349 + 14,831 = 59,180 launches for work `moe_grouped_dequant_hmma`
does in **4,488** (stage 93), and the third is a 16,384-launch widen of the embedding.

### 7.2 The host's per-layer round trips, and which need a value

| # | what the host does synchronously, in order | where | needs the **value**? | could be a device-side decision? |
|---|---|---|---|---|
| 1 | `cuStreamSynchronize` for `route_ids` D2H (546 ms) | `exec.zig:4223` | **yes** — it is the routing decision (dispatch + fetch) | only with device-side dispatch **and** a route-independent fetch (§3.1) |
| 2 | counting sort + `route_pairs` H2D (49 µs) | `exec.zig:4943`–`:5006` | yes (carries #1's decision) | **yes** — `moe_permute` (`moe.cu:622`) already does this sort on device |
| 3 | `ple.stream.synchronize()` before RoPE | `exec.zig:7544` (indexed only) | **no — ordering only** | **yes: `cuStreamWaitEvent`**. This is a handover fence between two streams, and the host is not using the result |
| 4 | `attention.stream.synchronize()` after RoPE | `exec.zig:7565` (indexed only) | **no — ordering only** | **yes**, same |
| 5 | `ple.stream.synchronize()` before the indexer | `exec.zig:7607` (indexed only) | no — ordering | **yes** |
| 6 | `attention.stream.synchronize()` after the indexer | `exec.zig:7629` (indexed only) | no — ordering | **yes** |
| 7 | `ple.stream.synchronize()` before attention | `exec.zig:7670` (indexed only) | no — ordering | **yes** |
| 8 | `attention.stream.synchronize()` at the end of attention | `exec.zig:7718` (indexed only) | no — ordering | **yes** |
| 9 | `attention.stream.synchronize()` per union batch | `exec.zig:7926` (1,536× at 4,096) | no — ordering | **yes** |
| 10 | per-batch `provider.prepare` + `noteReads` | `exec.zig:4755`–`:4860` | yes (placement) | yes, if the fetch becomes device-driven |
| 11 | `argmax_index`/`argmax_value` D2H (74 ms) | `loaded.zig:5277` | yes — it **is** the token | no (it is the product) |

So of eleven synchronous host touch-points per layer, **two carry a value the host must
decide on** (#1/#2, and #11 once per forward), and **seven are stream-handover fences that
could be device-side event waits with no change to anything the host computes.** Those seven
run 6× per indexed layer = 72 per chunk forward, plus 1,536 for the union batches.

### 7.3 The smallest set of changes that collapses launches by 10×

In payoff order, each with what it costs in numerics:

| change | launches | after | ×10? | numerics |
|---|---:|---:|---|---|
| **C1 embed widen** — one broadcast widen instead of per-(token, stream) `exec.zig:3503` | 16,396 | ~13 | −18.8 % | **exact**: a widen with the same rounding |
| **C2 routed GEMV work queue** — one launch per projection per layer, a device work table naming (expert, pair-span) drives the *same* `gemv_nvfp4_f32_split_rows` body | 44,349 + 14,831 | ~96 + 48 | **−67.2 %** | **exact by construction**: same kernel, same per-pair arithmetic; this is the `blockIdx.y` grouping argument that was already measured bit-identical |
| **C3 per-batch CUDA graph** — capture the work between two fetches (26 batches/layer) | all of a batch's families | ~1,250 total | −98 % host launches | exact if the captured launches are the same ones |
| **C4 attention per layer, not per m-tile** (`attn_prefill_mma` + 2 gathers) | 9,216 | ~144 | −10.4 % | designed to be exact (the union path); needs the chunk-sized union buffer stage 92 could not allocate |
| **C5 grouped MMA** (`moe_grouped_dequant_hmma`, off by default) | 59,180 | 4,488 | −62.8 % | **not exact**: activation rounded to bf16, rel 1.436e-3 against a 1.0e-3 gate — needs property 3's two-term hi/lo split |

**C1 alone is 19 % of all launches for an exact change**, and it is the only one that touches
no kernel body: `moe_convert_f32` over the whole `stream_bf16`, writing each row to the four
`hyper` stream slots. **C2 is the structural item** — it turns the routed family from
per-expert dispatch into a work queue, which is property 1's own words ("the host issues
O(1) launches"), and it is numerically free, which is why it should precede C5 and not wait
for it. **C1 + C2 is 86 % of the launches (`87,179 → 11,760`), exact.** Add C4 and the
forward is at 2,688. **C3 is the alternative that satisfies property 1 without touching a
kernel at all**, at the cost of a capture per (shape, batch) and the constraint that the
tier's host-issued fetch must sit outside the graph.

### 7.4 What this map means for the copy sites

It closes the loop on §1: the copies are not a lever, but they are a **symptom of the same
structure** — a per-expert, per-row-block, per-(token, stream) host loop. Deleting the
`route_ids` readback without C2 would leave 44,349 launches a chunk and gain nothing;
doing C2 makes #2 of §7.2 removable as a side effect (`moe_permute` on device). **Fix the
loop and the copies fall out; delete the copies and the loop is still there.**
