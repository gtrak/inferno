# W3-D — the tiny-kernel launch tail: four folds, 42 launches off rank 0, and what a deleted launch is worth (~1.1 µs, not 3.5)

Lane slot-18, 2026-12-17, tree `050ff9f` (main HEAD) → commit `dd16e5a`. Scope: the
launch-floor-bound kernels of the decode step (`tokens == 1`) — fold them into the
neighbour that already touches their data, and measure both the launch count and the wall.

## 0. Headline

| | before (`050ff9f`) | after (`dd16e5a`) |
|---|---:|---:|
| launches, rank 0, 14 layers (steady-state audit, SKIP=40) | **403** | **361** (−42, −10.4 %) |
| sampled device time, that forward | **7.1299 ms** | **6.8868 ms** (−0.2431 ms, −3.4 %) |
| decode burst, paired A/B, median of 6 × 64 steps | **1,464.519 ms** (22.883 ms/token, 43.70 t/s) | **1,454.223 / 1,462.566 ms** (22.722 / 22.850 ms/token, 44.01 / 43.76 t/s) |
| Δ wall | | **−0.03 to −0.16 ms/token (−0.13 % to −0.70 %)** |

**The one number that changes the campaign's arithmetic:** a deleted launch is worth
**≈ 1.1 µs of wall** (0.10–0.16 ms/token for 144 deleted launches a token), not the 3.5 µs an
event bracket reads. 42 launches × 64 steps = 2,688 deleted launches a burst bought 2–10 ms of a
1,464 ms burst. The audit's 5.8 µs per tiny launch is ~2 µs of event pair + ~1.5 µs of kernel +
the inter-launch gap, and most of the gap was already hidden behind the host being ahead
(`w2e-post-readback-host-gap-2026-12-17.md` §0: the host is 100+ µs ahead per layer).

Consequences for the tail term (recorded so nobody re-prices it at 3.5 µs):

* the four folds here are worth ~0.1–0.16 ms/token (0.4–0.7 % of the decode wall);
* the **whole remaining** tiny-launch tail is ~130 launches a rank-0 forward
  (`model_inject` 17, `ew_hyper_norm_bf16` 28, `model_cast_f32_bf16` 9, `model_inject_bf16` 11,
  `model_gdn_decode_prologue` 11, indexer smalls 15, `model_gather_bf16` 6, `ew_rmsnorm_grouped` 6,
  `rope_apply_rotary` 6, `model_sigmoid_mul_bf16` 3, `moe_convert_f32_rows` 4) ≈ 0.14 ms of rank 0
  ≈ **0.5 ms/token (2 %) if every one of them could be fused away**, and each individual fusion left
  is 1–3 launches a layer = 0.01–0.05 ms/token. That is below the 0.15 ms/token bar this lane was
  given, so the remaining tail is **not** worth a kernel each; the ones that pay are done.

## 1. The four folds (all bit-identical, all one launch instead of two)

| fold | launch deleted | per rank-0 forward | why the arithmetic is the same |
|---|---|---:|---|
| **A** `model_inject` carries the layer's finiteness reduction | `model_record_finite` | 14 | the injection's grid covers exactly the `hidden * streams` values a token's residual holds (`rows == hidden` for every loaded call); each thread checks the value it just wrote, the block ORs and one 64-bit `atomicAnd` clears the bit — the same reduction, one spelling (`glue_clear_finite_bit`) shared by both kernels |
| **B** `ew_hyper_up_bf16` writes the bf16 word beside the f32 one | `model_cast_f32_bf16` (the mixer block's activation) | 14 | the decode split holds `total / divisor` in one lane and already stores it as f32; `__float2bfloat16_rn` of that word is the word the cast kernel wrote from it |
| **C** `model_inject_bf16` reads the GDN `out_proj` bf16 row | `moe_convert_f32_rows` (the widen) | 11 | bf16 → f32 is exact, so the value added is the value the widen wrote; the kernel also leaves the f32 row in `stream_out` (the probes and `measureLayerTotal`'s `block_rel_rms` read a block's output there) |
| **D** `model_sigmoid_mul_bf16` reads attention's bf16 output | `moe_convert_f32` (the widen) | 3 | the gate's only reader was the widen; bf16 → f32 exact, same `glue_sigmoid`, same product |

Family table, steady-state audit (rank 0, SKIP=40):

| family | before | after |
|---|---:|---:|
| `model_record_finite` | 14 @ 3.6 µs | **0** |
| `model_cast_f32_bf16` | 23 @ 3.1 µs | **9** (the q/k/v casts of the 3 indexed layers) |
| `moe_convert_f32_rows` | 15 @ 5.4 µs | **4** |
| `moe_convert_f32` | 3 @ 3.8 µs | **0** |
| `model_inject` | 28 | **17** |
| `model_inject_bf16` | — | **11** @ 3.6 µs |
| `model_sigmoid_mul` / `_bf16` | 3 @ 3.4 µs | **3** @ 3.0 µs |
| `ew_hyper_up_bf16` | 28 @ 20.7 µs | 28 @ 20.9 µs (+0.2 µs for the extra store, inside the noise) |

### The seams, named once

Four predicates/records carry the contracts, so the two sides of each fold cannot drift:

* `glue.FinitenessRecord` (`mask`, `layer`) and `launchInject(..., finite: ?FinitenessRecord)` /
  `launchInjectBf16(..., finite)`: `model_inject` and `model_inject_bf16` run the reduction over the
  values they wrote when it is given. `forwardLayer` builds it for the layer's **second** injection
  and returns `recorded`; `forwardLayerWalk` asserts it instead of launching the scan. The standalone
  `model_record_finite` stays for `guardWalkOver`'s poisoned buffer, which no injection writes.
* `Model.mixedBf16Ready(tokens)` = `weights != .fixture and tokens == 1 and hc_scratch != 0` — the
  decode split of the hyper mix, the only form that writes the bf16 copy. It is asked by
  `hyperMix(.attn)` (which passes `want_bf16`) and by the block that then launches no cast.
  `launchHyperMixBf16` asserts the bf16 destination is `stream_bf16` only when `mixed` is
  `stream_in`, and every prefill form (`fused`, `tiled`, `gemm`, `mma`) asserts
  `tensors.mixed_bf16 == 0`.
* `Model.mixerBlockOutputIsBf16(index)`: the GDN block leaves its output in bf16 in `gdn_stage_bf16`
  when this rank owns the whole hidden stream (`out_proj` rows == hidden, column 0, no dense split).
  Asked by `gdnBlockLoaded` (no widen), by `inject` (reads bf16) and by `runLoadedBlock` (the phase
  harness downloads the bf16 row and widens on the host). A split `out_proj` still widens and
  gathers in f32 — that refusal is explicit and asserted on both sides.
* `stream_bf16_current` is a **parameter** of `gdnBlock` / `attentionBlock` / `indexer`, not a
  guess: a caller that uploads the block's own input (`runLoadedBlock`, `runLoadedAttention`) passes
  `false` and owes the cast.

## 2. What was left, and why it was not done

Per indexed layer the remaining launch-floor cluster is `ew_rmsnorm_grouped` ×2, `model_cast_f32_bf16`
×3 (q/k/v), `rope_apply_rotary` ×2, and the indexer chain `indexer_norm_rope_q`,
`indexer_append_key`, `indexer_block_scores_tc`, `indexer_group_topk`, `indexer_expand` (all grid 1
or 1×4 at decode), plus `model_gather_bf16` ×2. The pay, priced at the measured 1.1 µs:

* q-norm+k-norm+their two casts → one launch: 3 launches an indexed layer = 9 a rank-0 forward
  = 31 launches/token = **0.03 ms/token**;
* the five grid-1 indexer stages → one block-sequenced kernel: 4 an indexed layer = 12 a forward
  = **0.04 ms/token** — and it needs `__syncthreads` staging between a tensor-core score block
  (256 threads) and two 128-thread selection kernels, i.e. new arithmetic-order risk for 0.04 ms.

Neither clears the 0.15 ms/token bar on its own, and the pair is 0.07 ms/token (0.3 %). Recorded
here rather than built.

## 3. Gates

| gate | result |
|---|---|
| prefill digest (`INFERNO_SHARD_LOAD=1 INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release --test real_determinism -- --nocapture`) | **`0fbd2d6b82aea526` ×2**, 0 of 248,320 logits differ (52.3 s / 44.1 s forwards) |
| 64-step decode ids, `INFERNO_DECODE_IDS=1` (`--scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1`), control `050ff9f` vs `dd16e5a`, 2 control runs (14 samples) and 1 new run (7 samples) | **ids[0..63] identical in all 21 samples** — `279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,198,248045,846,248046,198,248045×many` |
| the 65th id (the burst's last) | **not a gate and not caused by this lane**: the control tree itself emits `248046` instead of `198` in 2 of its 14 samples, `dd16e5a` in 3 of 7. A pre-existing decode-path nondeterminism on the final step, invisible to the (byte-identical) prefill digest — **open, worth its own ticket** |
| `tools/lane-gate.sh` (fast, under the whole-box lock) | **passed**: fmt, core build, device-free shard 47.4 s, quad-rank group 111.6 s, cargo fmt, clippy `-D warnings`, release build |
| per-shard, run on this tree before the fast gate | `zig build test-moe`, `test-attn-ew`, `test-gpu-support` (covers `model.glue.`, `model.exec.`, `model.tiny_check.`, `model.loaded.`) all exit 0 |
| kernel bit-identity, new tests | `model.glue.` "the bf16 injection is the widen and the f32 injection in one launch" (hyper **and** the f32 block row, word for word); "the injection's folded finiteness reduction agrees with the separate scan" (clean + a NaN in the injection weight, mask compared with the two-launch form); "the bf16 attention gate is the widen and the f32 gate in one launch"; `kernels.elementwise.` the split-decode test now also checks the bf16 copy is `quant.f32_to_bf16` of the f32 word it wrote |

## 4. The wall, in full

`tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0,1,2,3 INFERNO_MODEL_DIR=… INFERNO_SHARD_LOAD=1
perfbench --scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6
--warmup 1`, whole-box lock, no other lane measuring, 0 cold fetches/token on the timed samples:

| tree | median | p10 / p90 | ms/token | t/s | r0 / r1 / r2 / r3 ms/token |
|---|---:|---|---:|---:|---|
| control `050ff9f` (rebuilt in place) | 1,464.519 ms | 1,460.992 / 1,478.210 | 22.883 | 43.70 | 6.258 / 11.449 / 15.872 / 21.175 |
| `dd16e5a` run 1 | **1,454.223 ms** | 1,452.618 / 1,481.807 | **22.722** | **44.01** | 6.231 / 11.421 / 15.831 / 21.075 |
| `dd16e5a` run 2 | 1,462.566 ms | 1,449.136 / 1,486.917 | 22.850 | 43.76 | (one sample took 0.2 cold fetches/token) |

The campaign's recorded main baseline (**1,458.695 ms / 22.792 ms/token / 43.87 t/s**) sits *between*
the control and the two new runs, because the median's run-to-run spread here is ±0.7 % and the
effect is 0.4–0.7 %. **Only the paired A/B is the statement**: −10.3 ms/burst on run 1, −1.95 ms/burst
on run 2 → −0.03 to −0.16 ms/token. Per-rank stages moved together (r0 −27 µs, r1 −48, r2 −41,
r3 −100 µs a token on run 1), consistent with all four ranks carrying the same 42 folds.

## 5. Files

* `core/src/model/glue.cu` — `glue_clear_finite_bit`; `model_inject`'s `mask`/`layer` tail;
  `model_inject_bf16`; `model_sigmoid_mul_bf16`.
* `core/src/model/glue.zig` — `FinitenessRecord`, `launchInject(..., finite)`, `launchInjectBf16`,
  `launchSigmoidMulBf16`, three new oracle tests.
* `core/src/kernels/elementwise.cu` / `elementwise.zig` — `ew_hyper_up_bf16`'s `mixed_bf16`,
  `HyperTensors.mixed_bf16` (asserted zero on every prefill form), the bf16 word checked against
  `quant.f32_to_bf16` in the split-decode test.
* `core/src/model/exec.zig` — `inject`'s bf16 path and finiteness record, `mixerBlockOutputIsBf16`,
  `mixedBf16Ready`, `stream_bf16_current` threaded through `gdnBlock`/`attentionBlock`/`indexer`,
  `forwardLayer`'s `record_finite` parameter and return, `runLoadedBlock`'s bf16 read.
* this note.

## Provenance

| item | command | result |
|---|---|---|
| audit before | `INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=1 INFERNO_KERNEL_AUDIT_SKIP=40 perfbench --scenario decode --steps 16 --samples 6 --warmup 1` on `050ff9f` | 403 launches, 7.1299 ms of 23.2157 ms |
| audit after | same, on `dd16e5a` | 361 launches, 6.8868 ms of 21.8140 ms |
| wall control | `git stash; cargo build --release` → same decode burst | 1,464.519 ms median |
| wall new | decode burst, twice | 1,454.223 / 1,462.566 ms |
| decode ids | `INFERNO_DECODE_IDS=1` + the decode burst, control ×2 and new ×1 | ids[0..63] identical in 21/21 samples |
| digest | `real_determinism`, DET_RUNS=2, DET_CONTEXT=16384 | `0fbd2d6b82aea526` ×2, 0 of 248,320 differ |
| fast gate | `tools/gpu-lock.sh tools/lane-gate.sh` | passed (fast) |
