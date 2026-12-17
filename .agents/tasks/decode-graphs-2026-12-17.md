# G1 — decode CUDA graphs: the launch-issue term on today's tree, and why a graph is not the
# arm that pays

Lane slot-20, 2026-12-17, tree `6e75c56` (main HEAD), binary rebuilt for it
(`cargo build --release --bin perfbench`, 56 s). Every number below is from this tree and this
box, whole-box `tools/gpu-lock.sh`, 4 cards, `--dense-mode layer-split --context 4096`,
`INFERNO_SHARD_LOAD=1`.

## 0. Control

`perfbench --scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6
--warmup 1`:

| | burst median | ms/token | t/s |
|---|---:|---:|---:|
| recorded baseline (`3419c6c`) | 1,602.848 ms | 25.045 | 39.93 |
| **this tree, control** | **1,594.856 ms** (p10 1,593.646 / p90 1,604.616) | **24.920** | **40.13** |

Per-rank own stage (steady, layer-cost footer, one warm forward): **6.73 / 12.32 / 17.08 /
22.71 ms** cumulative → increments **6.73 / 5.59 / 4.76 / 5.63 ms** for 14 / 12 / 10 / 12 layers
= **466–481 µs per layer**, + ~2.2 ms tail (`lm_head` 1.89 + argmax).

## 1. The launch term, measured

**Launches per token** — `INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1
INFERNO_LAYER_COST_SKIP=40` (the family table is per model, not per process, so all four ranks
report their own count; `dropped=0 untimed=0`, `launches == issued`):

| rank | layers | launches (warm step) | launches (cold step, SKIP=4) |
|---:|---:|---:|---:|
| 0 | 14 | **475** | 478 |
| 1 | 12 | **402** | 405 |
| 2 | 10 | **340** | 343 |
| 3 | 12 (incl. head) | **408** | 411 |
| **process** | 48 | **1,625** | 1,637 |

A cold-fetch step adds exactly 3 launches per rank (the fetch path's own), independent of how
many slabs it moves. Rank 0's 14 layers are 32.6 kernel launches/layer; the 3 indexed layers
carry ~42 each (q/k/v/o, rope, indexer ×7, gather ×2, attn), a GDN layer ~30.

**Host issue per launch** — `INFERNO_KERNEL_AUDIT_HOST=1 INFERNO_KERNEL_AUDIT_SKIP=40`
(the tally is process-global; the rank that reaches its `endStep` first prints, which is rank 0
in a layer-split chain, and its 451-launch count is ~24 short of the 475 the per-rank family
table counts — the per-launch figure is the number to quote):

```
kernel audit host: 1-token forward, 451 launches issued, host launch time 773 us (1716 ns each), forward 22.5388 ms
```

**1,716 ns per `cuLaunchKernel`** (1,687 ns measured on the 71 ms/token tree in `graph.zig`).
Per token, summed over the four ranks: **1,625 × 1,716 ns = 2.79 ms** — 0.815 / 0.690 / 0.583 /
0.700 ms per rank. That is **11.2 % of the 24.92 ms/token step** if every nanosecond of it were
exposed. It is not.

**Copies and barriers per token** (state copy-site tables, warm step):

| rank | copies | barriers | split |
|---:|---:|---:|---|
| 0 | 21 | 21 | embedding_rows 1, positions 1, finite_mask_seed 1, finite_mask_read 1, **route_ids 14**, selection_lists 3 |
| 1 | 18 | 18 | route_ids 12 + 6 |
| 2 | 16 | 16 | route_ids 10 + 6 |
| 3 | 20 | 20 | route_ids 12 + selection_lists 3 + argmax_index/value 2 + 3 |

**75 host synchronises per token** (48 route readbacks + 27 others). Beside them: 3 H2D
gemv-group copies per layer (42 on rank 0, direct `copy_h_to_d`, no barrier) — the step's whole
GPU-op population is ~531 per rank (475 launches + 42 group copies + 14 route D2H).

## 2. How much of the host term is exposed

The device is **busy essentially the whole layer**: the per-layer family device sum on rank 0
(`gdn_ms 0.22 + hyper_read 0.09 + routed 0.10 + shared 0.03 + router 0.02 + hyper_write 0.01`
= 0.47 ms for a GDN layer) matches the layer wall (0.46–0.48 ms), even after the ~0.6–1.5 µs
per launch the event pair adds. So there is **no large device idle** inside the 481 µs layer —
which is the fact the rest of this section turns on.

The one place the queue *is* empty is the instant the route readback lands. `moeBlockRouted`
issues the ids copy as the last thing on the stream (router GEMM → topk → `markRoute` →
`downloadRawAt`), so when `cuStreamSynchronize` returns the device has executed everything
queued ahead of the copy. The `moe work` lap in the layer-cost footer is that window
(`moe_ms − route_ms`, measured warm):

| rank | moe lap | of which route readback | **`moe work`** | per layer |
|---:|---:|---:|---:|---:|
| 0 | 4.69 ms | 3.91 ms | **0.79 ms** | **56 µs** |
| 1 | 3.82 | 3.19 | 0.63 | 52 µs |
| 2 | 3.08 | 2.56 | 0.52 | 52 µs |
| 3 | 3.83 | 3.21 | 0.62 | 52 µs |

That 52–56 µs is *host* work (10 launches ≈ 17 µs of `cuLaunchKernel` + `planRoutedPairs`,
`provider.prepare`, 30 `F32Group` records, 3 copy descriptors). **It is not 52 µs of device
idle**: §7's arm proved it — the shared expert is already the first launch after the readback
and its ~30 µs of device work covers the rest of the host's bookkeeping. What actually leaks is
the host's *wake plus pre-launch* work before the shared gate/up kernel starts, which K2
measured directly from the bracket excess: **+24.8 µs** on the shared gate/up and **+17 µs** on
the shared down, per layer, on the predecessor tree.

So the exposed host term is **~10–25 µs/layer = 0.5–1.2 ms/token** (K2's 0.85 ms on rank 0 =
0.64 ms real + 0.21 ms event-pair artifact, scaled to 48 layers = 2.2 ms is the *upper* end and
already includes a second bracket excess that the warm layer-cost data does not show). Of that,
**launch issue is 1–2 launches per layer ≈ 2–4 µs/layer ≈ 0.1–0.2 ms/token**: the rest is
`cuStreamSynchronize` wake latency plus `planRoutedPairs` + `provider.prepare` running with the
device empty, and **no graph removes that work** — a graph can only be issued after the args it
reads exist.

## 3. Pricing a decode graph

What the graph surface measures (`core/src/hw/graph.zig`, 1,661-node population):

| | measured |
|---|---|
| kernel-node graph replay | **3 µs** for 1,661 nodes (1.8 ns/node), first launch of a fresh exec 145 µs |
| copy-node graph replay | **2.57 ms at every launch** = 1,547 ns/copy node vs 1,687 ns eager (92 %) — **copy nodes are not absorbed** |
| capture | 410 µs for the 1,661-node region, instantiate 1.04 µs/node |
| refused inside a capture | any host synchronise or synchronous copy (`capture_unsupported`) |

**A per-token capture loses by construction.** Capture 410 µs + instantiate 1.04 µs × N +
145 µs first launch: on rank 0's 475 nodes that is **1.05 ms/token/rank ≈ 4.2 ms/token over the
four ranks**, against a ceiling of 0.5–1.2 ms/token of exposed host. Per-layer regions are
worse: capture is dominated by its fixed part (410 µs × 14 regions), instantiate alone 0.45 ms.

**A one-capture-replayed-across-tokens graph needs token-invariant node args.** The decode step
is split into 14–21 regions per rank by its 75 host barriers, and the args that change per token
are:

* **the route**: the 3 `gemv_nvfp4_f32_split_grouped` nodes read a group table the host rebuilds
  per layer per token from the tier's *current* slab pointers (`provider.slab`), and the 3 H2D
  copies that carry it are copy nodes (92 % of eager cost inside a graph);
* **`past`**: reaches the launch arguments of the rotated-attention/rope/KV-append path
  (`attentionBlockLoaded` → `ropeAndCache(…, past, …)`, `attend(…, past, …)`), i.e. every node of
  the 3 indexed layers per rank;
* the token id (embedding gather, PLE id derivation), the positions upload;
* the tier's cold-fetch assembly (rare in steady state — 0.0–0.4 cold fetches/token — but a cold
  step must still fall back, and it syncs inside `prepare`).

**What is genuinely token-invariant** (verified by reading the launch arguments): the GDN decode
block — 12 launches (`model_cast_f32_bf16`, `gemv_q8_rows` ×3, `gemv_bf16_rows`,
`moe_convert_f32_rows` ×3, `gdn_conv`, `model_gdn_prepare`, `model_gdn_decay`, `gdn_decode`;
**none of them takes `past`** — the conv/recurrent state is a device buffer), both
hyper-connection reads (3 launches each), `model_inject`, the shared expert (3), the combine (1),
the router GEMM + topk (2).

So the smallest expressible graph is **one persistent graph per layer over the post-readback
region** — shared expert (3) + 3 group copies + 3 gemvs + silu + combine + inject + next layer's
hyper (3) + GDN (12) + inject + hyper (3) + router (2) ≈ **31 nodes** — or the same stretch
captured from the router's end through the next readback for the token-invariant part. What it
buys:

| term, per layer | today | with the persistent per-layer graph |
|---|---:|---:|
| the launches **inside the exposed window** (before the shared gate/up starts) | 1–2 × 1.7 µs | ~0 |
| the 10 launches' issue in the `moe work` lap | 17 µs | ~0 (hidden anyway) |
| 3 group copies inside the region | 3 × 1.7 µs eager | 3 × 1.55 µs in the graph |
| `planRoutedPairs` + `prepare` + the 30 records | 41 µs | **41 µs — unchanged** |
| `cuStreamSynchronize` wake | ~10 µs | **unchanged** |

**Net: ~0.1–0.2 ms/token** (the launch calls that sit in the exposed wake+plan window), before
the 3 indexed layers (whose `past` needs a per-node `cuGraphExecKernelNodeSetParams` or a
device-side position buffer) are handled at all. Per AGENTS rule 44 that is a ~1 % hill-climb on
the gap to the bar, against a large build (per-layer capture boundaries through `forwardLayer`,
per-node param updates, invalidation on any state re-reservation).

**Not built: no graph path clears the ≥0.5 ms/token bar on the step as it is.**

## 4. What the measurements do point at (priced, not built)

The exposed 0.5–1.2 ms/token is created by **48 per-layer host synchronises that drain the
host's lead to zero**, and it is 80–90 % `cuStreamSynchronize` wake + `planRoutedPairs` +
`provider.prepare` — not `cuLaunchKernel`. Two consequences:

1. **D1 (device-side route consumption) was stopped on a *wait* argument** ("the GPU never waits
   on the host's readback round trip, so removing it cannot move the wall" —
   `decode-route-audit-2026-12-17.md`). The wait is hidden, and the drain behind it is
   **≤ 0.5–1.2 ms/token** — smaller than the 2.0–2.7 ms/token the `moe work` lap first suggested
   (the cause of that over-read is §7). D1's price is therefore **≤ 1.2 ms/token**, not
   2.0–2.7, and it is also the only thing that makes a whole-step persistent graph expressible.
2. **The remaining host term that is not launch issue is `planRoutedPairs` + `provider.prepare`
   (52–56 µs/layer including the launches)**, and it is hidden behind the device except for the
   wake window. Cutting it (a device-side schedule kernel, D1's first half) buys the 0.5–1.2 ms
   at most.

## 5. Caveats

* `INFERNO_LAYER_COST` / `INFERNO_LAYER_FAMILY` runs are **attribution only**: the family arm
  brackets every launch with an event pair (+~0.6–2 µs measured per launch) and prints ~50 lines
  per step. Their burst walls (414 ms / 16 steps = 25.9 ms/token) must not be quoted; the launch
  counts and the per-layer laps are.
* `INFERNO_KERNEL_AUDIT_HOST` adds two timer reads and a linear name scan per launch, so its
  1,716 ns/launch is an upper bound on the bare driver call; the graph-era 1,687 ns and the
  `graph.zig` test agree with it within 2 %.
* Launch counts are one warm forward per rank (all four ranks, `dropped=0`); a cold step is
  +3 launches per rank.
* The exposed-host split in §2 rests on K2's bracket excesses (predecessor tree) plus the null
  arm in §7; it is a 0.5–1.2 ms/token *bound*, not a single instrument's dial.

## 6. Commands

```
cargo build --release --bin perfbench
tools/gpu-lock.sh env INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 INFERNO_SHARD_LOAD=1 \
  ./target/release/perfbench --scenario decode --dense-mode layer-split --context 4096 \
  --steps 64 --samples 6 --warmup 1                        # control 1,594.856 ms
… INFERNO_KERNEL_AUDIT_HOST=1 INFERNO_KERNEL_AUDIT_SKIP=40 … --steps 16 --samples 6 --warmup 1
… INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=40 … --steps 16 --samples 6 --warmup 1
```

## 7. The arm that refuted the first reading (built, measured, reverted)

The first reading of §2 was that the whole 52–56 µs `moe work` lap was device idle (the queue is
empty when the readback lands), worth **2.0–2.7 ms/token**. The arm: on the `.slab` decode step,
split the readback into *issue the ids copy → queue the shared expert → wait for the ids*
(`staging.beginDownload`/`endDownload`, `State.beginReadback`/`finishReadback`, `moeRoutedSlab`
told not to launch the shared expert twice). The shared expert does not read the route, and
queueing it between the copy and the wait keeps I-060's property (the copy is still the first
thing on the stream, so the ids land at the earliest instant and `prepare`'s fetch still starts
then) while giving the device 30 µs of its own work during the host's route planning.

| | burst median (64 steps) | ms/token |
|---|---:|---:|
| control `6e75c56` | 1,594.856 ms (p10 1,593.646 / p90 1,604.616) | 24.920 |
| **arm: shared expert inside the readback** | **1,597.558 ms** (p10 1,596.740 / p90 1,601.145) | **24.962** (+0.17 %, inside noise) |

Predicted −1.3 ms/token; measured +0.04 ms/token (the 65 appended ids were identical on all
seven samples of the arm, and every step was finite — the new ordering ran the same arithmetic).
The
prediction was wrong and the reading with it: **the shared expert is already the first launch
after the readback**, so its 30 µs of device work already covers `planRoutedPairs` +
`provider.prepare` + the group records in the current order. Only the host's wake and pre-launch
work before that kernel leaks, which is what pins the exposed term at 0.5–1.2 ms/token in §2
and the graph's ceiling at ~0.1–0.2 ms/token in §3.

The arm was reverted (`git checkout` of `core/src/hw/staging.zig`, `core/src/model/state.zig`,
`core/src/model/exec.zig`); the tree is `6e75c56` + this note.
