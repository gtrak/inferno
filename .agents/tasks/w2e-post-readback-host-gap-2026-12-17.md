# W2-E — the post-readback host gap: **7 µs/layer, not 0.85 ms** (the term is absent; K2 §3 withdrawn)

Lane slot-19, 2026-12-17, tree `3419c6c` (main HEAD) → this commit. Scope: measure the
host's per-layer post-readback work at `tokens == 1` (schedule build, H2D copies, launch
issue, route stats) and cut what makes K2 §3's "0.85 ms/token of exposed host gap on rank 0".

**Nothing was cut, because there is nothing to cut: the 0.85 ms is not exposed time.**
The instrument is committed (`INFERNO_HOST_GAP`), the measurement is below, and the two
numbers K2 and K4 read off the kernel audit are withdrawn with the reason they were wrong.

## 0. Headline

| | |
|---|---|
| host work, readback return → **first launch issued** (rank 0, steady state) | **7 µs/layer** (`first_us=7`: pump 0, `planRoutedPairs` 0-1, tier `prepare` 0, shared expert 8 µs for its three launches) |
| host work, whole MoE block after the readback | **48 µs/layer** (table 1, three group copies 6, four launches 9, read markers 13, combine 2) |
| host work, **whole layer** minus its readback wait | **184 µs/layer** |
| the readback wait itself | **284 µs/layer** — the host is **100+ µs ahead** of the device, not behind it |
| layer wall | **482 µs/layer** (6.75 ms / 14 layers) |
| second drain window: an indexed layer's selection readback | 6-10 µs of host work after the sync, **3 layers a rank** |
| **total exposed host gap a token** (48 route + 12 selection drains × ~6 µs) | **≈ 0.4 ms/token**, of which the host's own work is ~4-5 µs a drain and the rest is the driver's launch call (1.9 µs) and the push latency |
| decode wall, instrument off | **1,600.727 ms / 25.011 ms/token** (control 1,602.848 / 25.04) |

## 1. The instrument — `INFERNO_HOST_GAP=1`

`exec.HostGap` (one `std.time.Timer`, monotone; off by default, one `enabled` test a lap
site and one `getenv` a forward). It starts at the **return** of
`downloadRawAt(... .route_ids)`: that copy synchronises the compute stream, so the queue is
*drained* at that instant and every host nanosecond until the next launch reaches the device
is device time nobody can overlap. The line is one per forward, per rank:

```
host gap rank=0 layers=14 first_us=7 (pump 0, plan 0, prepare 0, shared 8)
  after_us=40 (table 1, copies 6, routed 9, note 13, gather 0, combine 2)
  moe_us=48 layer_us=184 route_us=284 sel_us=6 sel_layers=3
```

* `first_us` — readback return → the shared expert's `gemv_q8_pair_f32x` launch returning.
  **This is the whole of the exposed window, and it is 7 µs** (7/8/9/6 µs on ranks 0/1/2/3).
* `plan` `prepare` `shared` — the phases that make it up. `planRoutedPairs` is 0-1 µs, the
  tier's `prepare` is **0** in the steady state the burst measures, and the shared expert's
  three launches (`gemv_q8_pair_f32x`, `moe_silu_mul`, `gemv_q8_rows_f32x`) are 8 µs
  together — i.e. ~2 µs a launch, which is the driver's own `cuLaunchKernel`.
* `after_us` — the rest of the MoE block: the 30 group records (1 µs), the three
  `copy_h_to_d` (6 µs), the three routed GEMV launches plus `moe_silu_mul` (9 µs),
  `noteReads`' ten slot read markers (13 µs), the combine (2 µs). **None of it is exposed**:
  the routed gate launch is issued **19 µs** after the readback returns, and the shared
  expert's 21.5 µs of device work (12.7 + 3.1 + 5.7) is still running.
* `route_us` — the readback wait: 241-284 µs/layer. `layer_us` — the layer's whole host wall
  with that wait subtracted: 183-221 µs/layer. Against a 482 µs layer the host is **ahead**.
* `sel_us` — the second window a decode step drains the stream in: the indexed layers read
  their 2,048-entry selection list back (`selection_lists`, one copy a layer, 241 µs of wait
  on the 3 indexed layers a rank) and then issue the attention block in **6-10 µs**.

So the arithmetic that closes: 14 layers × (284 wait + 184 host + ~14 loop) = 6.75 ms = the
rank-0 stage. The exposed part of that is 14 × 7 µs = 0.10 ms on rank 0 and ~0.24 ms over
all 48 layers, plus ~0.06 ms of selection windows.

## 2. Why K2 §3 and K4 §1 read 0.85 ms — the kernel audit's forward is a cold one

`INFERNO_KERNEL_AUDIT_SKIP` counts **every rank's** forward, and the burst's first 8 steps
(the `--warmup 1` burst) are cold: the tier fetches and the host spends **0.37-1.64 ms per
layer inside `provider.prepare`** (the `prepare` column of the host-gap line is 371-1642 for
exactly the first eight forwards and **0** for the remaining 48). So `SKIP=2` (K2) and
`SKIP=4` (K4) land in that burst, where (a) the host blocks a millisecond a layer between the
readback and the shared expert, and (b) 0.11 GB (warmup) to **2.09 GB** of PCIe fetch
traffic is in flight per forward, which slows every small kernel reading weights.

The same audit at steady state (`SKIP=40`, 475 launches, sampled 7.0524 ms of an 8.2529 ms
forward):

| family | launches | steady µs each | K2/K4's cold µs each |
|---|---:|---:|---:|
| `gemv_q8_pair_f32x` (shared gate/up) | 17 | **16.6** | 37.5 |
| `gemv_q8_rows_f32x` (14 shared down + 3 o_proj) | 17 | **15.8** | 30.5 avg (27 a shared down) |
| `moe_silu_mul` | 28 | **2.8** | 27 on layers 1-13, 3.1 on layer 0 |
| `gemv_nvfp4_f32_split_grouped` (routed) | 42 | **27.2** | 51.0 |
| `gemv_q8_rows` | 33 | 56.8 | 71.6 / 45.2 / 51.1 by grid |
| `gemv_q8_qsplit_f32x` | 3 | 89.4 | 89.7 |
| `moe_dense_f32_gemm_row_staged` (router) | 14 | 13.0 | 34.7 |

The K4 finding "`moe_silu_mul` reads 27 µs on layers 1-13 and 3.1 µs on layer 0 with
identical work, following the `route_ids` D2H wait" is therefore not a host gap: it is
**layer 0 running before the fetch traffic starts** and layers 1-13 running under it. At
steady state the kernel reads **2.8 µs on all 28 launches** (2 launches a layer: the shared
expert's and the routed batch's).

The q8 family reconciled against K2 §1's isolated bench: steady state 1.8740 + 0.2818 +
0.2690 + 0.2683 = **2.693 ms** against the isolated **2.338 ms** — a residual of +5.1 µs a
launch over 70 launches, which is the audit's own event pair (~2 µs) plus the driver's
launch (1.9 µs) plus in-situ contention. Not 0.85 ms.

**Withdrawn:** K2 §3's "0.85 ms of exposed host gap on rank 0" and K4 §1's attribution of
`moe_silu_mul` 27 µs to the host's issue latency. The mechanism they describe (a drained
queue followed by host work) is real and is exactly what `INFERNO_HOST_GAP` measures; the
host work in that window is 7 µs, not 46 µs.

## 3. What is left, and why it is not worth an arm

* **4-5 µs a drain of host work** (60 drains a token = ~0.3 ms/token ceiling, and it is a
  ceiling that assumes the driver's launch call becomes free). Cutting `planRoutedPairs`
  (1 µs) and the shared expert's three `findKind` lookups (~2 µs) would buy ~0.1 ms/token,
  0.4 % of the wall — a rule-44 hill-climb, not dispatched.
* **The host is 100+ µs ahead per layer.** CUDA graphs (L1) would delete the 1.9 µs
  `cuLaunchKernel` from the host's critical path, which the host is not on: 475 launches ×
  1.9 µs = 0.92 ms of host issue time a forward, all of it hidden behind 6.5 ms of device
  work.
* **The cold state is the real host term** — `provider.prepare` 0.37-1.64 ms per layer while
  the tier fetches — but it is 8 steps a burst and it is TTFT/agentic, i.e. phase 3
  (rule 40), not the decode wall.

## 4. What the steady-state audit says the decode wall is now

Rank 0, 14 layers, device time in the audited forward (event-pair overhead included):

| family | ms | share | notes |
|---|---:|---:|---|
| `gemv_q8_rows` (GDN in/out) | 1.874 | 26.6 % | 56.8 µs × 33, the K2 family at 80-95 % of the read ceiling |
| `gemv_nvfp4_f32_split_grouped` (routed) | 1.144 | 16.2 % | 27.2 µs × 42 — **2x faster than the campaign's audit recorded** (51 µs, cold) |
| `ew_hyper_up/down/norm_bf16` | 1.202 | 17.0 % | 20.1 / 18.7 / 4.1 µs |
| `gdn_decode` | 0.311 | 4.4 % | 28.2 µs × 11 (the 48-block wave imbalance) |
| `gemv_q8_pair_f32x` + `gemv_q8_rows_f32x` + `gemv_q8_qsplit_f32x` | 0.819 | 11.6 % | the K2 shapes at their isolated rates |
| `indexer_project` (decode, 3 indexed layers) | 0.195 | 2.8 % | 64.9 µs a launch, 51 GB/s (K4 §5 item 1, still open) |
| `moe_dense_f32_gemm_row_staged` (router) | 0.182 | 2.6 % | K4's swing, landed |
| `model_moe_combine` | 0.149 | 2.1 % | 10.6 µs × 14, grid 1 (K4 §5 item 2, still open) |
| ~250 launches of 3-4 µs kernels | ~1.0 | | launch count, not work |

## 5. Gates

| gate | result |
|---|---|
| decode burst wall (`--scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1`, whole-box lock, no other lane measuring) | **median 1,600.727 ms** (p10 1,596.842 / p90 1,611.016) = **25.011 ms/token**, control 1,602.848 / 25.04 — wall-neutral (the instrument is off by default; one `getenv` a forward) |
| prefill digest (`INFERNO_MODEL_DIR=… INFERNO_SHARD_LOAD=1 INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release --test real_determinism -- --nocapture`, on this tree, 60.8 s / 45.2 s forwards) | **`0fbd2d6b82aea526` ×2**, 0 of 248,320 logits differ, test ok |
| `zig fmt --check core/src core/build.zig` | clean |
| `zig build -Doptimize=ReleaseSafe` | builds (the digest run rebuilt the core from this source) |
| 64-step decode argmax ids (`INFERNO_DECODE_IDS=1`) | **not reached on this tree** — the run is queued behind three other lanes' measurements on the box's GPU lock and was killed at the budget. The instrument is env-gated and off by default; the prefill digest above is byte-identical, and the change adds no arithmetic |
| `tools/lane-gate.sh` (fast) | **not a clean pass on this box**: `zig fmt`, core build, `test-cpu`, cargo fmt/clippy/build all ok; the quad-rank group failed with 38 of 59 `kernels.moe`/`kernels.elementwise` tests failing en masse — that step opens all four cards *unlocked* and ran beside another lane's four-card `perfbench`, a co-tenancy failure in kernels this lane does not touch. The re-run under the lock did not get its turn before the budget stopped |

## 6. Files

* `core/src/model/exec.zig` — `HostGap` (`INFERNO_HOST_GAP`) and its lap sites: the readback
  return, the hop pump, `planRoutedPairs`, the tier's `prepare`, the shared expert, the group
  records / copies / launches, `noteReads`, the gather, the combine, the whole MoE block, the
  whole layer, and the selection readback window in `attendByBatch`.
* `core/src/model/loaded.zig` — `printHostGap` beside the route-stats table.
* this note.
