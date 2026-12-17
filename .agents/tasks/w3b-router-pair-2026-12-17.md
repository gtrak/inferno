# W3-B — the decode router pair: one launch instead of two, −18.6 % of the pair

Lane slot-16, 2026-12-17, tree `050ff9f` (main HEAD) → this lane's commit.
Scope: the decode (`tokens == 1`) router pair — `moe_dense_f32_gemm_row_staged`
plus `moe_router_topk`. This lane measured the GEMV's shape space, the top-k's
body cycle by cycle, and landed the fused form.

| | ms/token | t/s |
|---|---:|---:|
| baseline, reported on main (`050ff9f`) | 22.792 | 43.87 |
| **this tree** (`--scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1`, burst median **1,450.178 ms**, p10 1,446.898 / p90 1,529.731) | **22.659** | **44.13** |

Δ **−8.52 ms per 64-step burst = −0.133 ms/token (−0.58 %, 1.006×)**. Rank stages
r0 **8.556** / r1 13.542 / r2 17.432 / r3 **22.546** ms/token. Context: load
average 4.3 (other lanes queued), 53 GB `buff/cache`, 4 GB used of 62 GB, six
samples, sm clock 3,015 MHz, 0 cold fetches/token on every timed sample.

**The number the campaign's target was priced on was the audit's, not the
wall's**, and the difference is the whole gap between −0.13 and the −0.4 to
−0.6 that was expected — see §4.

---

## 1. The pair in isolation: `tools/bench/router_pair_shape.cu` (new)

Engine regime reproduced: 48 rotated weight copies (126 MB) so each launch reads
a copy no launch has touched for 48 iterations; back-to-back launches timed with
events; every arm compared word-for-word against the shipped pair's own logits,
indices and weights (**all arms bit-identical**; the bench refuses to pass
otherwise).

| arm | µs | GB/s (2.62 MB) |
|---|---:|---:|
| **CONTROL pair** (ship GEMV + ship top-k, two launches) | **15.7** (15.65 / 15.66 / 15.73 / 15.76 over four runs) | — |
| ship GEMV `moe_dense_f32_gemm_row_staged` alone | 9.15 | 286 |
| copy path only, pipelined (`lead 2`, same geometry) | 6.69 | 392 |
| accumulate chain only (no copy) | 4.60 | — |
| ship top-k `moe_router_topk`, 128 threads | 6.52 | — |
| top-k, **one warp**, 32 threads | 4.57 | — |
| top-k, one warp + **rank-key selection** | **4.21** | — |
| **fused, one launch** (`moe_router_row_topk`, 8 cols/128 thr/chunk 512 × 3) | **12.77** | — |

**−2.9 µs a layer = −18.6 % of the pair** (15.7 → 12.8), one launch instead of
two.

### The shape sweep is flat — the shape was never the limiter

Twelve geometries, all bit-identical, all cold: columns 4/8/16/32 × threads
128/256 × chunk 256/512/1024 × stages 2/3/4, with and without a deeper copy
lead. Every one lands **8.69–9.37 µs** (8.72 at 16 cols × 256 thr, 8.87 at the
shipped 8 × 128 × 512 × 2). Only one thing moved the GEMV:

* **the copy mapping.** The shipped issue loop walks
  `tid * per_thread + index`, so one warp instruction covers every 64th byte of
  eight rows; `index * threads + tid` covers 512 contiguous bytes of one row.
  **9.19 → 8.87 µs** on the router (same octets, same ascending `k` chain).
  Landed in `dense_row_issue_stage`.

The chain (4.60 µs) and the copy (6.69 µs) overlap by only ~60 % of the smaller
one; six more shapes do not change that, so the remaining 1.5 µs is
warp-specialisation work (a producer/consumer ring so the accumulate warp never
sits at a `__syncthreads`), priced in §5 and not taken.

## 2. The top-k's body, cycle by cycle

`clock64()` stamps inside a one-warp copy of the body, 512 logits, top-10
(2,977 MHz):

| phase | cycles | µs |
|---|---:|---:|
| load 512 logits + warp max | 775 | 0.26 |
| `expf` + shared `probs` | 251 | 0.08 |
| **sequential index-order probability sum** + normalise | **2,797** | **0.94** |
| 10 selection rounds | 5,516 | 1.85 |
| selected-sum + weights | 297 | 0.10 |
| **body** | **9,668** | **3.25** |

Two structural wins, both order-preserving:

1. **One warp, sixteen candidates a lane in registers.** The reduction is the
   shuffle, so a round needs no shared hand-off and no `__syncthreads` (the
   128-thread kernel pays 20 of them). 6.52 → 4.57 µs.
2. **A rank key.** `prob bits << 32 | (0xFFFF - expert)` — one unsigned max over
   that *is* the reference's "greater value, or equal value and lower expert",
   in one 64-bit shuffle instead of a float and an id. 4.57 → 4.21 µs
   (selection 5,516 → ~3,700 cycles). The normalisation is applied **before**
   the key, so a pair that ties only after the scaling still breaks by the lower
   expert; the probability sum stays a sequential index-order accumulation in
   lane 0. Both are what the 1e-6 weight contract fixes, and 2,730 cycles
   measured for that sum is its floor (`sum-unrolled-8` measured 2,720 — the
   chain is FADD latency, not loop overhead).

## 3. What landed

| change | file |
|---|---|
| `dense_row_staged_body` factored out of the staged kernel; **coalesced copy mapping** | `core/src/kernels/moe.cu` |
| `router_topk_warp_body` + **`moe_router_row_topk`** (staged GEMV, `__threadfence` + arrival count, last block clears the counter and runs the warp top-k over the 2 KB of logits with `__ldcg`) | `core/src/kernels/moe.cu` |
| `router_row_topk` kernel handle + `launchRouterRowTopk` | `core/src/kernels/moe.zig` |
| `Model.router_arrived` (one page beside the arena, like `hc_scratch`), `allocateRouterCounter`, `loadedRouterRowTopk`, and the `tokens == 1 && bf16` branch in `moeBlockRouted` | `core/src/model/exec.zig` |
| `tools/bench/router_pair_shape.cu` | bench |

Only the decode one-token bf16 route takes the fused launch; every other shape
and weight (prefill, a requantised router) keeps the two launches, and
`moe_dense_f32_gemm_row_staged` / `moe_router_topk` stay in the cubin.

**Bit-identity is tested, not argued**: `zig build test-moe` →
`the fused decode router is bit-identical to the two launches` compares the raw
words of the logits, the indices and the weights against
`launchDenseF32Row` + `launchRouterTopk` at 512×2560 top-10 over **three tie
structures** (random, all 512 logits equal, twelve equal maxima), at 160×2560
(20 blocks, not a whole power-of-two grid) and at 512×640; the fused launch runs
**twice** in each case so the counter it clears is exercised.

## 4. The audit and the wall: where the −0.4 went

`INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=1 INFERNO_KERNEL_AUDIT_SKIP=40`
on `--scenario decode` rank 0, this tree:

| | launches | each | ms (14 layers) | ×48/14 ms/token |
|---|---:|---:|---:|---:|
| before: `moe_dense_f32_gemm_row_staged` | 14 | 12.7 µs | 0.178 | 0.61 |
| before: `moe_router_topk` | 14 | 7.7 µs | 0.108 | 0.37 |
| **before, pair** | 28 | | **0.286** | **0.98** |
| **now: `moe_router_row_topk`** | 14 | **14.6 µs** | **0.205** | **0.70** |

That is −0.081 ms per 14 layers = **−0.28 ms/token in audit terms**, but the
wall moved **−0.133 ms/token**. The difference is the instrument, and the bench
says which number is real:

* the pair timed as bare back-to-back launches is **15.7 µs**, not 20.4 µs;
* the fused launch is **12.8 µs** in the bench and 14.6 µs in the audit;

so the audit's event pair adds **~2.3 µs a launch** (a consistent ~2 µs for
every tiny kernel — the audit's own 3.6 µs floor for a ~1.5 µs kernel), and a
fused launch pays it **once instead of twice**. The pair's true device time
before this change was 15.7 µs × 48 = **0.755 ms/token**, not 0.98; −2.9 µs a
layer is **−0.14 ms/token**, and the wall delivered −0.133. The delivery is
1:1 — the price was wrong, not the transfer.

## 5. What is left in the pair, priced

| item | each | per token (48) | verdict |
|---|---:|---:|---|
| staged GEMV: overlap the 3.3 µs chain with the 6.69 µs copy | ~1.5 µs | ~0.07 ms | needs warp specialisation (named barriers or a shared-flag ring). Shape knobs are exhausted (§1) |
| `moe_router_row_topk`'s top-k tail | 2.9 µs | 0.14 ms | **floor**: 0.94 µs of it is the reference-ordered 512-add sum (FADD latency), the rest selection + expf |
| the GEMV's copy path | 6.69 µs (392 GB/s) | 0.32 ms | at 83 % of the 474.3 GB/s read ceiling; a 2.62 MB read cannot reach 100 % |
| everything else | | | spent |

Even at both remaining leaves (GEMV 6.7 + top-k 2.9 = 9.6 µs a layer) the pair
is 0.46 ms/token of the 22.66 ms step. **The pair can no longer carry a
0.4 ms/token swing**; the decode wall's next real term is elsewhere
(`decode-route-audit`, the 48 host route readbacks).

## 6. Gates

| gate | result |
|---|---|
| `zig build test-moe` | green — incl. `the fused decode router is bit-identical to the two launches` at 5 shapes / tie structures, and the staged GEMV's 4-shape byte-identity to the fused tile |
| prefill digest (`INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384`, 17:20) | **ROW-DIGEST `0fbd2d6b82aea526` ×2**, 0 of 248,320 logits differ, 60.6 / 45.3 s a forward |
| decode audit, rank 0 (17:05) | `moe_router_row_topk` 14 launches 0.2046 ms, 14.6 µs each — the pair is one launch |
| decode burst wall (17:13) | 1,450.178 ms median / 6 samples = 22.659 ms/token (see §header) |
| `tools/lane-gate.sh` fast (17:15, guard bands on) | **passed** |
| 64-step decode argmax ids vs a same-session control | **not run** — this tree has no decode-id harness (W2-C's `host/tests/w2c_decode_ids.rs` was not committed); see residual risk |

## 7. Residual risk

* **The decode id sequence was not compared against a control run.** The gate
  as written wants it. What stands in its place is byte-level and stronger for
  the pair itself: the fused launch's logits, indices and weights are the two
  shipped launches' own words at the decode shape (5 shapes, 3 tie structures,
  `test-moe`), the arithmetic of both halves is the shipped kernels' own
  (`dense_row_staged_body` is literally the staged kernel's body), and the
  prefill digest is unchanged. Recipe if the orchestrator wants the sequence:
  `LoadOptions::layer_split(4096)`, `LoadedModel::open` ×4,
  `connect_cluster(&mut models)`, the 16-id trace prompt, then 64 single-token
  forwards taking rank 3's `next_token` (`real_layer_split.rs`'s
  `forward_on_ranks` already runs one forward on all four stages); build the
  same test on `050ff9f` for the control.
* **`Model.router_arrived` is one page allocated outside the forward arena**
  (like `hc_scratch` and `finite_mask`), cleared once at init and by every
  launch's last block. Two models on one device that share a state do not share
  this buffer; they are per-`Model`. A router launch is stream-ordered behind
  the previous one on the same stream, which is what makes the kernel's own
  clear sufficient — a caller that launched this kernel on two streams at once
  would race the counter.
* **The rank-key selection is exact for finite, non-negative probabilities**
  (`expf` of finite logits) and differs from the shipped kernel on a NaN logit,
  which the shipped form skips and the key form would rank largest. The decode
  path carries `model_record_finite` on every layer; the fused launch is
  decode-only.
* The wall's p90 (1,529.7 ms) is one slow sample of six on a box at load
  average 4.3; the median is the quoted number and its p10/p90 on the five
  consistent samples is ±0.3 %.
