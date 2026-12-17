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

## 2. Where the host term is exposed

The route readback is the last thing queued on the stream before the host waits
(`moeBlockRouted`: router GEMM → topk → `markRoute` → `downloadRawAt`). When that copy lands the
queue is **empty**: everything the layer had queued ahead of it has executed. The device then
idles while the host wakes and issues what follows. The `moe work` lap in the layer-cost footer
is exactly that window (`moe_ms − route_ms`, measured warm):

| rank | moe lap | of which route readback | **`moe work`** | per layer |
|---:|---:|---:|---:|---:|
| 0 | 4.69 ms | 3.91 ms | **0.79 ms** | **56 µs** |
| 1 | 3.82 | 3.19 | 0.63 | 52 µs |
| 2 | 3.08 | 2.56 | 0.52 | 52 µs |
| 3 | 3.83 | 3.21 | 0.62 | 52 µs |

So the per-layer exposed window is **52–56 µs**: device idle ≤ the whole lap, and K2's bracket
reconciliation on the predecessor tree put the idle at +24.8 µs (shared gate/up) + 17 µs (shared
down) = **~42 µs/layer** (0.64 ms on rank 0's 14 layers; its "0.85 ms" headline also carried
~0.21 ms of event-pair artifact). Scaled to 48 layers: **the exposed host gap is 2.0–2.7
ms/token**, not 0.85 — K2's 0.85 was one rank of four.

Inside that 52–56 µs lap the launch calls are **9 × 1,716 ns = 15 µs** (shared expert 3, routed
3 gemvs + `moe_silu_mul` + `model_moe_combine`, and the 3 group-table copies). The other
**~37–41 µs/layer is host bookkeeping**, not submission: `planRoutedPairs` (two passes over 512
expert counts + the placement pass), `provider.prepare` (the tier's slab resolution per expert),
30 `F32Group` records built into the pinned ring, 3 copy descriptors. **No graph removes that
work** — the graph can only be issued after the args exist.

## 3. Pricing a decode graph

What the graph surface measures (`core/src/hw/graph.zig`, 1,661-node population):

| | measured |
|---|---|
| kernel-node graph replay | **3 µs** for 1,661 nodes (1.8 ns/node), first launch of a fresh exec 145 µs |
| copy-node graph replay | **2.57 ms at every launch** = 1,547 ns/copy node vs 1,687 ns eager (92 %) — **copy nodes are not absorbed** |
| capture | 410 µs for the 1,661-node region, instantiate 1.04 µs/node |
| refused inside a capture | any host synchronise or synchronous copy (`capture_unsupported`) |

**A per-token capture loses by construction.** Capture 410 µs + instantiate 1.04 µs × N + 145 µs
first launch: on rank 0's 475 nodes that is **1.05 ms/token/rank ≈ 4.2 ms/token over the four
ranks**, against a ceiling of 2.0–2.7 ms/token of exposed host. Per-layer regions are worse:
capture is dominated by its fixed part (410 µs × 14 regions), instantiate alone 0.45 ms.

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
`moe_convert_f32_rows` ×3, `gdn_conv`, `model_gdn_prepare`, `model_gdn_decay`, `gdn_decode`,
**none of them takes `past`**; the conv/recurrent state is a device buffer), both
hyper-connection reads (3 launches each), `model_inject`, the shared expert (3), the combine (1),
the router GEMM + topk (2).

So the smallest expressible graph is **one persistent graph per layer over the post-readback
region** — shared expert (3) + 3 group copies + 3 gemvs + silu + combine + inject + next layer's
hyper (3) + GDN (12) + inject + hyper (3) + router (2) ≈ **31 nodes**, replayed at ~2–3 µs with
the group tables re-uploaded by the region's own copy nodes:

| term, per layer | today | with the per-layer graph |
|---|---:|---:|
| post-readback launch calls | 15 µs | ~0 (one replay ~3 µs) |
| 3 group copies | 3 × 1.7 µs eager | 3 × 1.55 µs inside the graph |
| `planRoutedPairs` + `prepare` + records | 41 µs | **41 µs — unchanged** |
| **exposed window** | 52–56 µs | ~44–48 µs |

**Net: ~10–12 µs/layer = 0.48–0.58 ms/token as a ceiling**, before the indexed layers (whose
`past` needs a param update per node or a device-side position buffer) are handled at all. Per
AGENTS rule 44 that is a ~3 % hill-climb on the gap to the bar, not a swing — and a large build
(per-layer capture boundaries through `forwardLayer`, per-node `cuGraphExecKernelNodeSetParams`
for the indexed layers, invalidation on any state re-reservation).

**Not built:** no graph path clears the ≥0.5 ms/token bar with margin on the step as it is.

## 4. What the same measurement does point at (priced, not a graph)

The exposed 2.0–2.7 ms/token is **created by the per-layer readback draining the host's lead to
zero**, 48 times a token. Before the readback the host is ~280 µs ahead (the sync wait); the
copy lands only after that lead is spent, and the queue is empty. Two consequences:

1. **The shared expert does not need the route.** It is launched *after* the readback only so the
   ids copy is not queued behind it (I-060's fetch-start argument). Splitting the readback into
   *issue the copy → queue the shared expert → wait for the ids* keeps the copy first (the fetch
   still starts at the earliest instant) and gives the device 27 µs/layer of shared-expert work
   (`shared_ms` 0.38 ms / 14 layers) to execute while the host's 41 µs of route bookkeeping runs.
   Predicted **~27 µs/layer = ~1.3 ms/token** (24.92 → ~23.6 ms/token), decode-only
   (`tokens == 1`), no arithmetic change.
2. **D1 (device-side route consumption)** was stopped on a *wait* argument ("the GPU never waits
   on the host's readback"). The wait is hidden; the **drain after it is not**, and D1 removes
   both the drain and the 41 µs/layer of host route planning, and is also what makes a
   whole-step persistent graph expressible. Its price is the 2.0–2.7 ms/token above, not 0.

## 5. Caveats

* `INFERNO_LAYER_COST` / `INFERNO_LAYER_FAMILY` runs are **attribution only**: the family arm
  brackets every launch with an event pair (+~1.5–2 µs measured per launch) and prints ~50 lines
  per step. Their burst walls (414 ms / 16 steps = 25.9 ms/token) must not be quoted; the launch
  counts and the per-layer laps are.
* `INFERNO_KERNEL_AUDIT_HOST` adds two timer reads and a linear name scan per launch, so its
  1,716 ns/launch is an upper bound on the bare driver call; the graphite-era 1,687 ns and the
  `graph.zig` test agree with it within 2 %.
* The launch counts are from one warm forward per rank (all four ranks, `dropped=0`); the cold
  step differs by +3 per rank.

## 6. Commands

```
cargo build --release --bin perfbench
tools/gpu-lock.sh env INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 INFERNO_SHARD_LOAD=1 \
  ./target/release/perfbench --scenario decode --dense-mode layer-split --context 4096 \
  --steps 64 --samples 6 --warmup 1                        # control 1,594.856 ms
… INFERNO_KERNEL_AUDIT_HOST=1 INFERNO_KERNEL_AUDIT_SKIP=40 … --steps 16 --samples 6 --warmup 1
… INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=40 … --steps 16 --samples 6 --warmup 1
```
(Two `python3 -c` style sum checks over the family tables are not needed: the family footers
print the per-rank device sums and the launch counts directly.)
