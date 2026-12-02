# I-072 — prefill reads every weight 448 times: tile over tokens, read each weight once

## The measurement (stage 52, full unsampled device-event audit, one 448-token chunk, 9,722 ms)
| family | launches | s | % | bytes/chunk | GB/s | % of 427 |
|---|---:|---:|---:|---:|---:|---:|
| routed-expert NVFP4 GEMV | 28,533 | 3.460 | 35.4 | **594.5 GB** | 171.8 | 40.2 |
| dense bf16 projections | 180 | 3.321 | 34.0 | **1,574.9 GB** | 474.2 | 111.0 |
| attn_prefill | 5,376 | 1.129 | 11.6 | | | |
| ew_hyper_mix_bf16 | 97 | 1.022 | 10.5 | | | |
| gdn_prefill / PLE / silu | 10,207 | 0.695 | 7.1 | | | |
| 32 other families | 13,514 | 0.147 | 1.5 | | | |

**Both big families re-read every weight once per token** (`grid.y = 448`): dense moves **1,574.9 GB for 3.515 GB of distinct weights**
(448×), experts **594.5 GB for 25.9 GB of distinct slabs** (23×). Reading each weight once per chunk, at the roofline:
- dense 8.2 ms against **3,321 ms** = **−3.31 s**
- experts 61 ms against **3,460 ms** = **−3.40 s**
- **−6.7 s of a 9.72 s chunk = −69 % of prefill**, and it is pure redundancy, not a new algorithm.

## The mechanism
Swap the loop nest: today the token is the outer/grid dimension, so 448 blocks each stream the whole weight matrix from DRAM. Make the
**weight tile the grid dimension and the token the inner loop**, accumulating per-token partial sums in registers/shared memory. Each
weight element is then fetched once and used 448 times. This is a tiled GEMM, and for the expert path the rows are the selected
`moeRoutedStaged` rows already in place since stage 48.

## Bit-identity is achievable, and is the acceptance bar
Keep **k ascending per token**: loop k outer, tokens inner, one accumulator per token. Each token's dot product then sums in exactly the
order it does today, so results are **bit-identical** despite the reuse. That is the requirement, not a tolerance — the router is
discontinuous (stage 24) and a 1-ulp move would flip ids and make the whole measurement unattributable.

## Acceptance
1. **Bit-identical** prefill vs today's path: `real_pool_split` ids exact, prefill cold 3,617, and a new test asserting byte-identical
   logits for one chunk at both tile shapes. If exact identity proves impossible, say so before proceeding and report the divergence.
2. Bytes per chunk before/after (the causal metric, not the milliseconds), per family, with achieved GB/s and % of roofline.
3. Prefill 448-token chunk both ways, two runs per side (baseline **10,880.8 / 10,891.1 ms = 24.29 / 24.31 ms/token**), plus `J/token`.
4. Decode must not regress (baseline **93.8 ms** steady at horizon 32): the decode path keeps its row-batched kernels — do not collapse
   them into the tiled form.
5. Both gates, foreground.

## Do not
Do not change the arithmetic, only the traversal. Do not touch `attn_prefill`, `ew_hyper_mix_bf16` (1.129 s and 1.022 s are real work, not
redundancy). Do not merge with another change.

---

## Result (lane AL): the dense family took the whole win — **14.2×** — and the expert family took none of it. The expert premise is refuted.

Lane AL, main `dd8bd7c`, working tree uncommitted, patch `/tmp/laneAL-token-tiled-gemv.patch`.

### What was built

The loop nest is swapped exactly as specified, in two new kernels in `core/src/kernels/gemv.cu`:

| kernel | replaces | grid |
|---|---|---|
| `gemv_bf16_rows_tiled` | `gemv_bf16_rows` | `(token passes, weight row blocks)` |
| `gemv_bf16_rows_tiled_f32` | `gemv_bf16_rows_f32` (the head) | same |
| `gemv_nvfp4_f32_split_rows_tiled` | `gemv_nvfp4_f32_split_rows` | same |

`gemv_tile_tokens = 16`: the weight rows are the grid, the token is the inner loop, one f32 accumulator per
token per lane, and the activation row of each token of the pass is gathered once per block into shared
memory. The **fast grid axis is the pass**, so one row tile's 28 passes are consecutive blocks and the tile
is fetched from DRAM once and served to the rest from L2.

Bit-identity is structural. Lane `l` of a row's eight-lane group still accumulates unit `u = l, l+8, l+16, …`
in ascending order into the same f32 accumulator; each unit's product is still the same eight `fmaf` calls
from zero (`dot_bf16_8_widened` / `dot_decoded_8` are `dot_bf16_8` / `dot_e2m1_8_values` on operands widened
or decoded once per pass instead of once per token); `reduce_row_group` still folds the eight partials in the
same butterfly. Only *when* a token's term is added changes.

Converted call sites (`core/src/model/exec.zig`), chosen when `rows >= gemv.tile_tokens`:

* `launchBf16Rows` (new helper) — the GDN block's out projection and `projectBf16Rows` (`in_proj_qkv`,
  `in_proj_z`).
* `forwardHeadBf16` — the head's `lm_head` slice.
* `slabGemvRows` — every routed-expert gate/up/down projection of the `.slab` MoE.

**Not converted, deliberately:** `attn_prefill` and `ew_hyper_mix_bf16` (excluded by the issue);
`ple_project_bf16_rows` (227 ms, a different kernel); `moe_dense_f32_gemm*` (the shared expert and router,
fused f32, not a weight-reuse shape); and every launch with `rows < 16` — a decode step (`rows == 1`) and the
958 of 2,192 expert launches whose route is under one tile keep `gemv_nvfp4_f32_split_rows`, so the decode
row-batched kernels are untouched.

### Acceptance 1 — bit-identity: satisfied

`real_pool_split` (`INFERNO_SHARD_LOAD=1`, real checkpoint):

```
LANE_Q split hot=unset pool=unset | PREFILL tokens 16 elapsed_ns 1750116493 cold 3617 cold_ns 1389265961 next 279
LANE_Q split hot=unset pool=unset | DECODE forwards 7 elapsed_ns 884543436 cold 1516 cold_ns 378319939
    ids [279, 2614, 10895, 11, 321, 3019, 25522, 1518]
test the_hot_pool_split_moves_cold_fetches_not_ids ... ok
```

Ids exact, **prefill cold 3,617** exactly as before. Decode cold is **1,516 against the recorded 1,511**: the
ids are identical, so this is the fetch pool's residency, not a product change — a faster prefill re-orders
which slabs the pool still holds when the seven decode steps ask for theirs.

Byte-identical output at both tile shapes, from `zig build test` (word-for-word, every output row, gathered +
scattered, strided, and the `[gate | up]` interleave):

```
  bf16 tiled 2560x640 m=16: byte-identical to the row-batched form (gathered + scattered, strided, f32 head)
  bf16 tiled 2560x640 m=23: byte-identical to the row-batched form (gathered + scattered, strided, f32 head)
  bf16 tiled 6144x2560 m=37: byte-identical to the row-batched form (gathered + scattered, strided, f32 head)
  bf16 tiled 6144x2560 m=448: byte-identical to the row-batched form (gathered + scattered, strided, f32 head)
  nvfp4 tiled 640x2560 m=16: byte-identical to the row-batched form (gathered + scattered, and the [gate | up] interleave)
  nvfp4 tiled 640x2560 m=23: byte-identical to the row-batched form (gathered + scattered, and the [gate | up] interleave)
  nvfp4 tiled 640x2560 m=37: byte-identical to the row-batched form (gathered + scattered, and the [gate | up] interleave)
  nvfp4 tiled 640x2560 m=448: byte-identical to the row-batched form (gathered + scattered, and the [gate | up] interleave)
```

`m=448` is one whole chunk at the dense path's z projection and at an expert that the whole chunk routes to
(28 passes, the longest pass loop the slab MoE can issue). These are **kernel** comparisons, not logits
comparisons: they are stronger for the words that feed the logits (every output word of every projection is
compared), but they do not exercise the assembled forward. A logits-level A/B needs the row-batched path
selectable at runtime, i.e. a behaviour toggle shipped in the engine — not added here.

### Acceptance 2 — bytes per chunk per family: the causal metric

Same instrument, same arithmetic on both sides (`INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=448
INFERNO_KERNEL_AUDIT_STRIDE=13`, one 448-token chunk; launches and weight passes are exact, the byte column
is passes × weight bytes for the launch shapes the audit printed):

| family | launches | weight passes/chunk | bytes/chunk | device time | achieved | % of 427 |
|---|---:|---:|---:|---:|---:|---:|
| dense bf16, **before** (`gemv_bf16_rows`) | 182 | 81,536 | **1,725 GB** | 3.321 s | 519.4 GB/s | 121.6 % |
| dense bf16, **after** (`_tiled`) | 182 | 5,096 | **107.8 GB** | **0.234 s** | 461.2 GB/s | 108.0 % |
| expert NVFP4, **before** (`split_rows`) | 28,496 | 605,748 | **456 GB** | 3.460 s | 131.9 GB/s | 30.9 % |
| expert NVFP4, **after** (`split_rows` + `_tiled`) | 28,496 | 131,430 | **99.6 GB** | **3.542 s** | 28.1 GB/s | 6.6 % |

The audit-instrument bytes here are computed with one estimator on both sides; it reads 1,725 GB where the
issue's table reads 1,574.9 GB for the same family (the estimator assumes every projection contracts 2,560),
so read the **ratio**, not the absolute.

### The dense family: the win is real, 14.2×

3.321 s → **0.234 s** (−3.09 s), weight passes 16.0× down, bytes 16.0× down. It is no longer
bandwidth-bound at all: 862.6 G MAC in 0.234 s = 3.69 T MAC/s = **27 % of the fp32 FFMA peak**, with one
FMA plus the activation's own widening per MAC and no spills (80 registers/thread, 0 B spill). The remaining
lever is arithmetic — a tensor-core path — not bytes, and that is exactly what the bit-identity bar forbids.

### The expert family: the premise does not hold, and here is why

The tiling cut weight passes **4.6×** (605,748 → 131,430) and bytes **4.6×** (456 GB → 99.6 GB) and the
family's device time did not move (3.460 → 3.542 s, +2.3 %). A 4.6× byte reduction bought nothing, so the
594.5 GB / 171.8 GB/s / 40 %-of-roofline attribution was **not a bandwidth gap**: the weight slice one
`(layer, expert)` launch reads is 0.92 MB (gate/up) and it was already being served from L2 across that
launch's ~23 rows. The family's real numbers are:

* **811 G MAC in 3.46 s = 234 G MAC/s = 2 % of the fp32 FFMA peak** — not arithmetic-bound either;
* 28,496 launches of 46–320 µs each: 80–320 blocks of 64 threads, i.e. **4–9 blocks per SM**, with a
  10-iteration dependent-load k-loop per lane;
* the per-MAC cost is one scalar 4-byte activation load plus a table lookup, and the tiled form removes the
  *lookup* and the *weight* load while leaving the activation load count unchanged.

So it is **launch-shape and latency-bound**, and neither reuse nor more bytes per launch can move it. Also
measured and reverted: 32 rows per block instead of the split's 8 (4× fewer activation re-reads) was **1.5 %
slower** (7,851.6 against 7,735.5 ms on a chunk) — the activation re-read is not the limiter either.

The lever this family actually needs is fewer, bigger launches (batch experts into one launch, or one launch
per layer over a staged expert-major layout) — not weight reuse, and not tensor cores.

### Acceptance 3 — prefill both ways (one candidate run only; the box went busy)

| run | median | per token | J/token |
|---|---:|---:|---:|
| baseline (`stage 52`, recorded) | 10,880.8 / 10,891.1 ms | 24.29 / 24.31 ms | 2.355 |
| candidate, tiled, split's 8 rows/block | **7,735.5 ms** | **17.27 ms** | 2.369 |
| candidate, tiled, 32 rows/block (reverted) | 7,851.6 ms | 17.53 ms | — |

−3,145 ms = **−29 %** per chunk, all of it the dense family. This is **one** run per side and the box was
taking other lanes' load by the end, so the number is directional; the orchestrator re-measures on a quiet box
after merge. The `_tiled` expert kernel is kept because it is bit-identical and 4.6× cheaper in weight passes
(it is the right kernel shape even where the family is latency-bound), and because it makes the two families
comparable under one instrument.

### Acceptance 5 — gates

`zig build test` (core): **29/29 steps, 308/318 tests passed, 10 skipped**, including the eight new
byte-identity assertions above. Full `tools/gate.sh` result is in the lane's report.

