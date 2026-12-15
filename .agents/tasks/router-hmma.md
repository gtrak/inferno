# The MoE router: f32 FFMA at 31 % of a peak the tensor pipe clears at 94.5 % (2.65x)

2026-12-15. Lane: the router, **6.37 ms a layer against the peer engine's 1.00** — the largest
per-layer ratio left in the device-region table after tonight's wins, and 1.9 % of cluster device
(305.2 of 15,756.3 ms). Shipped: `bdee801`. Instrument: `tools/bench/router_shape.cu`.

| | before | after |
|---|---:|---:|
| router family, per layer on rank 3 (11 layers) | 6.35 ms | **2.42 ms** |
| ratio against basalt's 1.00 ms/layer | **6.37x** | **2.42x** |
| router family, cluster Σ | 304.4 ms | **116.1 ms** |
| per launch (192 launches a forward) | 1.585 ms | **0.605 ms** |
| wall, chunk 16,384 / context 262,144 / walk 4,096 | **6,096.488 ms** | **5,997.545 ms** |
| t/s | 2,687 | **2,732** |

## 1. The roofline, from the kernel's own counts

Shape, read from `moe.zig`'s own launch assertions and not from memory: **M = 4,096 tokens** (a
4,096-token walk of a 16,384-token chunk, 4 slices), **N = 512 experts**, **K = 2,560 hidden**.
10.737 GFLOP a launch, 192 launches a forward (48 layers x 4 slices), **42.95 GFLOP a layer**.

| arm (`tools/bench/router_shape`, 7 samples x 20 iterations, median) | ms | TF | of its own peak |
|---|---:|---:|---:|
| `moe_dense_f32_gemm` (shipped FFMA control) | **1.4856** | 7.228 | **31.0 %** of the 23.3 TF f32 FFMA peak |
| `cast_f32_bf16` (what a bf16 operand needs) | 0.1383 | — | 456 GB/s, i.e. **at the DRAM floor** |
| `moe_router_logits` (bf16 HMMA, `bf16_gemm_tile<1>`) | **0.3453** | 31.095 | **94.5 %** of the 32.9 TF bf16 probe peak |
| `moe_router_topk` | 0.1236 | — | — |
| **router path, FFMA** (gemm + top-k) | **1.6091** | | |
| **router path, HMMA** (cast + gemm + top-k) | **0.6072** | | **2.65x** |
| per layer x 4 slices | 6.4366 -> **2.4276** | | **2.65x** |

**The limiter is f32 arithmetic, and nothing else in the list is close.**

- **Not traffic.** 0.238 GB a layer at 37 GB/s = **8 %** of the card's 448 GB/s (the floor test in
  `NIGHT-LEDGER.md` §3 already said so, and this run agrees).
- **Not the top-k's sort.** `moe_router_topk` is 0.1236 ms — 7.7 % of the FFMA path and 20 % of the
  HMMA path. It is one block a token and its three serial sections are order-fixed by the reference
  (`moe.cu`'s router header), so 20 % is the most it can be asked for later, not a term to attack now.
- **Not a small M.** M = 4,096 is 64 whole 64-row tiles; the grid is 512 blocks on 36 SMs, 14 waves.
- **Not the gather.** The router has no gather; it reads the layer's activation once.
- The FFMA tile is at **31 %** of the f32 peak with 256 threads, a 64x64 output tile and one
  shared-memory load per two FFMA, which is what a dequantise-and-multiply body costs. The bf16 tile
  reaches **94.5 %** of *its* peak, so the 2.65x is the mechanism, not a tuning gap.

The consequence for the ratio: even a *perfect* f32 FFMA router would be 42.95 GFLOP / 23.3 TF =
1.84 ms/layer, still 1.84x basalt's 1.00. **The FFMA family could not have reached parity at any
tuning.** The bf16 tensor pipe is what makes 1.00 ms reachable at all, and its ceiling is
42.95 / 32.9 = 1.31 ms/layer — 1.3x of basalt, which is the same asymmetry rule 27 records for the
attention family.

## 2. What the pair of engines already had

`moe_router_logits` (`bf16_gemm_tile<1>`) was **already in the tree**, shipped for the shared
expert's gate/up and `k`-wide down projection, and already gated in `moe.zig`:
`the router matches the oracle on random and tied logits` runs it over an input **rounded to bf16**
and asserts the **selected ids are exact** against the f32 oracle across four gate variants
(random, group ties, pair ties, all-equal) plus a realistic-magnitude case. So the arm is a
*wiring* change in `exec.zig` — the cast, then `launchRouterLogits` — and not a new kernel.

Numerics of the two paths, `tools/bench/router_shape` on i.i.d. uniform data (a worst case: 512
mutually near-parallel random gate rows make top-10 near-degenerate):

| form | value |
|---|---:|
| logit error, absolute | 3.012e-2 |
| logit error, scaled by the tile's largest logit | **1.354e-3** |
| top-10 rows differing from the FFMA path | 422 of 4,096 |

The absolute error is the f32 -> bf16 **activation** rounding (2^-9 relative on a 2,560-term sum),
not the accumulation: the same kernel over an exactly-bf16 input lands at the f32 path's own
residual. That is why the gate is KLD and not identity.

## 3. The KLD pair

| condition | arm | KLD mean | top-1 | ln(PPL/base) | margin to 0.05568 |
|---|---|---:|---:|---:|---:|
| **recorded gate**: 100 chunks, T 512, `INFERNO_SHARD_LOAD=1`, no chunk pin, 25,500 scored rows | `INFERNO_ROUTER_HMMA=0` (control) | **0.05491** | 92.35 % | 0.00474 | 0.00077 inside |
| same | `INFERNO_ROUTER_HMMA=1` (arm) | **0.05456** | 92.22 % | 0.00434 | **0.00112 inside** |
| *not* the gate: 25 chunks, T 4,096, `INFERNO_CHUNK_TOKENS=16384 INFERNO_MICRO_BATCH=4096` | flag off | **0.06224** | 93.63 % | 0.00129 | — |
| same | flag on | **0.06146** | 93.73 % | 0.00155 | — |

**The 25-chunk rows are a different number and must never be compared to a 100-chunk one.** At 25
chunks the shipped control reads 0.06224 against its own 0.05491 at 100 chunks — fewer scored rows
and a different warm-up share — so the 25-chunk pair says only what a *relative* arm can say:
`on` is lower than `off` by 0.00078 and top-1 is higher. The decision was taken on the 100-chunk
pair, where the **control reproduces the shipped tree's 0.05491 digit for digit** (rule 16).

**The rounding is not a cost.** KLD moves *down* 0.00035, p99 0.6508 -> 0.6295, max 12.14 -> 9.96,
and `ln(PPL/base)` improves 0.00474 -> 0.00434 against basalt's 0.00491. The one number that moves
the other way is top-1 agreement with the base, 92.35 -> 92.22 %, on a base that is itself 92.26 %:
the arm sits 0.04 pp *below* the base where the control sits 0.09 pp above it. The prediction
recorded before the arm was "the bf16 activation rounding may cost quality"; the measurement says
it does not, and the bar is what decides, not the story.

## 4. The wall pair

Both arms `INFERNO_MICRO_BATCH=4096 INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1
INFERNO_LAYER_COST_SKIP=90 tools/longwall.sh <name>`, chunk 16,384, context 262,144, past 49,152,
6 samples + 12 warm-ups, whole box locked, `buff/cache` 56-58 GB, load 1.2-1.9.

| arm | median | p10 | p90 | t/s | log |
|---|---:|---:|---:|---:|---|
| `INFERNO_ROUTER_HMMA=0` (control) | **6,096.488 ms** | 6,095.897 | 6,122.261 | 2,687 | `/tmp/longwall-router-off.log` |
| `INFERNO_ROUTER_HMMA=1` (arm) | **5,997.545 ms** | 5,996.554 | 6,023.158 | **2,732** | `/tmp/longwall-router-on.log` |

-99 ms = **-1.62 %**, against a recorded control of 6,097.499 ms (the control reproduces it to
**0.02 %**). The arm's saving is larger than its rank-0 wall would allow — the router's Σ saving is
188 ms of device across four ranks, and the wall is set by the max rank plus the hop chain — so the
number is *smaller* than Σ/4 and should be read that way.

Per-layer device time from the same runs' layer-cost table (`router_ms`), 48 rows a forward:

| rank | layers | control | arm | per layer, control -> arm |
|---|---:|---:|---:|---:|
| 0 | 17 | 107.8 ms | 41.1 ms | 6.42 -> 2.43 |
| 1 | 11 | 69.8 | 26.6 | 6.35 -> 2.42 |
| 2 | 9 | 57.1 | 21.8 | 6.35 -> 2.42 |
| 3 | 11 | 69.8 | 26.6 | 6.35 -> 2.42 |
| **Σ** | 48 | **304.4** | **116.1** | **2.62x** |

The control's Σ 304.4 against `DEVICE-REGIONS.md`'s 305.2 (0.3 %) and the arm's 116.1 against the
bench's 4 x 0.6072 x 48 = 116.6 (0.4 %) — the bench and the engine agree, which is the check that
the instrument priced the shipped code and not a copy of it.

## 5. What is left in the router, named

The family is 116.1 ms of Σ now, and its terms are the cast (0.1383 ms a launch = **23 %**), the
top-k (0.1236 = **20 %**) and the logits (0.3453 = 57 %):

1. **The cast is removable, not tunable.** `exec.zig`'s linear-attention block and its `indexer`
   already cast `stream_in -> stream_bf16` at their own start, i.e. **the bf16 layer input exists by
   router time in both layer kinds**; the cast is repeated here so this launch does not depend on
   another block having left that buffer current. Reusing it is worth **0.55 ms a layer (23 % of the
   family)** and needs either a byte-identity digest arm on the whole forward (which is exactly the
   test that would catch a stale buffer) or a hand-off of the buffer's ownership. Not done here: it
   is a lifetime decision across block boundaries, not a router decision.
2. **The top-k is 20 %** and order-fixed in two of its three serial sections; the selection is
   already threaded. A one-block-a-token launch at 4,096 blocks is latency, not arithmetic.
3. **The logits are at 94.5 % of the bf16 probe peak.** There is no 2x in this family's kernel any
   more; the remaining multiplier is a smaller dtype, which is a KLD arm against the 0.00112 margin
   we now have, not a kernel arm.

## 6. Provenance

| arm | command |
|---|---|
| bench | `nvcc -gencode arch=compute_120a,code=sm_120a -O3 -o router_shape router_shape.cu`; `tools/gpu-lock.sh tools/bench/router_shape 7 20` |
| wall off | `INFERNO_MICRO_BATCH=4096 INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=90 tools/gpu-lock.sh tools/longwall.sh router-off` |
| wall on | same + `INFERNO_ROUTER_HMMA=1` |
| KLD 100-chunk off | `INFERNO_MODEL_DIR=… INFERNO_SHARD_LOAD=1 INFERNO_GPU_LOCKED=1 tools/gpu-lock.sh target/release/qualitygate --base /home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld --chunks 100 --kld-t 512 --out /tmp/kld100-router-off` |
| KLD 100-chunk on | same + `INFERNO_ROUTER_HMMA=1` |
| KLD 25-chunk pair | same with `--chunks 25 --kld-t 4096 INFERNO_CHUNK_TOKENS=16384 INFERNO_MICRO_BATCH=4096` |
| gate | `tools/gpu-lock.sh tools/gate.sh` — every step green except `real_layers`, red at `574ef64^` too |

Two pre-existing conditions met on this lane and worth naming:

- **`host/tests/real_layers.rs` fails on a clean tree.** `the_staged_layers_bind_real_bytes_and_match_the_f32_oracle`
  panics at `real_layers.rs:1373` — "the routed product read the wrong expert's bytes (rel_rms 1.011e-2 >
  2.0e-3). The tier served this token's route from a slab that does not hold those weights." It is the
  routed-expert tier, not the router, and it was proven pre-existing by checking `exec.zig` out to its
  parent commit and re-running: the same assertion, the same rel_rms. **It is a red gate line on main,
  not a regression from this lane**, and it is the same shape as open issue I-043.
- **`core/src/kernels/moe.cu` carried another lane's uncommitted work** (`moe_gather_frag` /
  `moe_grouped_gemm_inplace_pair_rows`, a token-major quantise) which did not compile at one point
  (`moe.cu:964`, `source_scale` used as a pointer). This lane stashed it to gate its own change and
  left it in the working tree for its owner; it was default-off and never executed here.

## 7. Shipped as the default (2026-12-15 12:30): the oracle routes at the device's precision

The one thing holding this arm out of the default was never a number — it was `real_layers`'
`RouteDisagreement` (`loaded.zig:6868`, `routerWeight` returning null). The device's bf16 router logits
pick a different top-10 on some rows than an oracle that multiplies the whole f32 residual, and the
test read that as a kernel finding. It is the precision this tile deliberately takes, so the fix is
the oracle, not the tile: `ref/moe.zig`'s `RouterOperand` (`f32` | `bf16`) rounds the activation once,
`exec.Model.routerRunsBf16` is the single predicate both sides ask, and `loaded.Model.routerOperand`
answers it for a given layer and token count.

| what routes | when | operand |
|---|---|---|
| `ref/moe.forward_route` / `forward` | every caller | explicit `RouterOperand` |
| `ref/layer.forward` (the layer oracle) | threaded from `loaded.zig` | the device's, same layer |
| `loaded.Model.routerOracle` (logits) | layer 0's router bytes | layer 0's device router |
| `loaded.Model.selectedUnion` (expert set) | third route = `ref/layer`'s own | the device's |
| `kernels/moe.zig` oracle tests, `ref/model.zig`, `ref/tests.zig`, `kernels/ple.zig` | fixtures, f32 abs/rel gates | `.f32` |

**`.bf16` is not a tolerance, it is the same operand the device multiplies.** `__float2bfloat16_rn`
and `ref/ops.zig`'s `round_bf16` are one rounding, and a bf16 x bf16 product is exact in the f32
accumulator, so the oracle and the tile differ only by accumulation order.

`real_layers` on the real checkpoint (`INFERNO_SHARD_LOAD=1`, 5 tokens, layer 0), control vs shipped:

| | `INFERNO_ROUTER_HMMA=0` | default (bf16 tile) |
|---|---:|---:|
| route agreement (`RouteDisagreement`) | pass | **pass** (was the blocker) |
| router logits, `runMoeRouted` rel_rms | 8.012e-7 | **2.533e-6** |
| layer total rel_rms | 4.449e-3 | 4.462e-3 |
| routed per token | 1.011e-2 / 8.229e-3 | 1.011e-2 / 8.228e-3 |
| first failure | `real_layers.rs:1373` (tier) | `real_layers.rs:1373` (tier) |

The routes agree on this data — the bf16 rounding moves the logits by 2.5e-6 and no expert — so the
arm's cost stays where the KLD pair put it: **0.05491 → 0.05456**, which is the number for the
default as shipped (the flag selected the same code path).

**Gate (default on, `tools/gpu-lock.sh bash tools/gate.sh`):** every step green — `zig fmt`,
`zig build` (both directions), `zig build abi`, `zig build test` with guard bands
(111.7 s), `cargo fmt`/`build`/`clippy`/`test --workspace --release` (23.4 s) — except the
**pre-existing** `real_layers` tier red at `:1373` (rel_rms 1.011e-2 > 2.0e-3, recorded in §6 and
red at `574ef64^` too). `real_head_bands` and `load_conformance` in the same suite pass (82.4 s /
38.4 s) with the bf16 router on. Gate wall 729.7 s, `buff/cache` 53 GB, load average 2.24 before the
run. `INFERNO_ROUTER_HMMA=0` remains the FFMA A/B arm.
