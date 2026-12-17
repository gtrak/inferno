# W4-B — decode launch tail round 2: two folds, 20 launches off rank 0, and one fold that lost

Lane slot-16, 2026-12-17, tree `e99d16b` (main HEAD) → commits `b81a87b`, `2cbc715`.
Scope: the launches left after W3-D's four folds — the 0.607 ms of 6.177 ms sampled
device time that sits in the ~90 launches outside the top-13 families.

## 0. Headline

| | control (`e99d16b`) | after (`2cbc715`) |
|---|---:|---:|
| launches, rank 0, 14 layers (steady audit, `SKIP=300`) | **349–350** | **329** (−20) |
| sampled device time, that forward | **6.2401 ms** | **6.1072 ms** (−0.133 ms) |
| `model_inject` | 17 @ 3.3 µs | **3** @ 3.5 µs |
| `model_cast_f32_bf16` | 9 @ 3.4 µs | **3** @ 3.7 µs |
| decode burst, paired A/B, 64 steps, 6 samples, 2 runs each | **1,417.155 / 1,419.298 ms** (median 1,418.2) | **1,414.268 / 1,416.437 ms** (median 1,415.35) |
| Δ wall | | **−2.85 ms/burst = −0.045 ms/token (−0.20 %)**, 22.147 → 22.099 ms/token = **45.25 t/s** |

Both new runs sit below both control runs, but the control's own run-to-run spread on this
box is 2.1 ms/burst and the p90s wobble by 40 ms, so read the wall as *−0.03 to −0.06
ms/token*, not as a third decimal. The **launch count is the firm number**: 20 launches
gone from rank 0's forward, 96 deleted launches a token across the four ranks (each fold
applies to every rank that owns the layer kind), against W3-D's measured 1.1 µs a deleted
launch → **0.106 ms/token predicted, 0.045 measured**.

The lane's bar was ≥ ~0.10 ms/token. **It is met on the launch arithmetic and only half met
on the wall.** The remaining tail is priced below, and one candidate was built, measured
and thrown away (§3).

## 1. The two folds (both bit-identical)

| fold | launch deleted | per rank-0 forward | why the arithmetic is the same |
|---|---|---:|---|
| **1** (`b81a87b`) `model_moe_combine` writes the layer's `.mlp` residual injection | `model_inject` | 14 | the combine's column thread already holds `stream_out[column]`; `model_inject`'s body is `hyper[s][col] += block[col] * weight[s]` plus `!isfinite` over the values it wrote, and the combine's 10 column stripes are disjoint, so the reduction sees each residual value once. The finiteness reduction rides in the same tail (`glue_clear_finite_bit`, 256-thread blocks on both sides) |
| **2** (`2cbc715`) `ew_rmsnorm_grouped` writes the bf16 word beside the f32 one | `model_cast_f32_bf16` | 6 (q and k × 3 indexed layers) | `__float2bfloat16_rn` of the f32 word the norm already holds is the word the cast kernel wrote from `attn_out_f32`. The key cast folds only while the fp16 KV arm is off — that arm rounds to ten mantissa bits through `model_cast_f32_fp16`, a different kernel and a different rounding, so it keeps its launch |

Family table after both (rank 0, `SKIP=300`, 329 launches, 6.1072 ms of 6.8684 ms forward):

* `model_inject` 17 → **3** (the 3 indexed layers' `.attn` injections);
* `model_inject_bf16` 11 (the 11 GDN layers' `.attn` injections — untouched, see §4);
* `model_moe_combine` 14 @ 5.6 → 7.1 µs (it absorbed 14 × 3.3 µs);
* `model_cast_f32_bf16` 9 → **3** (the v casts);
* `ew_rmsnorm_grouped` 6 @ 3.6 µs — **unchanged** (the bf16 store is free).

### The seam

`Model.moeInjectionRidesInCombine()` = the loaded walk. It is asked twice and nowhere
else: `moeBlock` hands `moeInjection(finite)` to the combine, and `forwardLayer` launches no
`.mlp` `model_inject` when it holds. `runLoadedMoe` passes no record (a phase harness runs
`runLoadedMoe` and `runLoadedInject` as two steps) and the fixture's combine is the same
kernel with `inject = null`. `glue.InjectionRecord` is the contract: weights, residual,
streams, and the optional `FinitenessRecord`.

## 2. What the audit also showed (this is the cheap part of the lane)

Steady-state counts are `SKIP`-sensitive by ±1 launch: the recorded forward's four
embedding-row widens showed up as 4 in one run and 3 in the next (350 vs 349 at `e99d16b`).
Differencing two runs' family tables is exact; comparing totals across runs is not.

## 3. The fold that lost: the `.attn` injection in the hyper mix's norm (`ew_hyper_norm_bf16`) — REVERTED

The natural consumer-side home for the 14 remaining `.attn` injections is the next mix's
norm phase (grid = 4 blocks, one per residual stream, each walking the whole `hidden`
strip). Built, measured, reverted:

| arm | launches | `ew_hyper_norm_bf16` | `model_inject*` | sum of the three |
|---|---:|---:|---:|---:|
| `b81a87b` (fold 1 only) | 335 | 28 @ 4.77 µs = 0.1336 ms | 14 = 0.0506 ms | **0.1842 ms** |
| + pending injection, branchy loop | 321 | 28 @ 7.74 µs = 0.2166 ms | 0 | 0.2166 ms (+32 µs) |
| + pending injection, hoisted loops | 305* | 26 @ 8.16 µs = 0.2123 ms | 0 | 0.2123 ms |
| + pending injection, vectorised pass (4 columns a thread) | 319 | 28 @ 7.49 µs = 0.2096 ms | 0 | 0.2096 ms (+25 µs) |

(*that run's recorded forward was ragged by one GDN layer; the per-launch column is the
comparable one.)

**The mechanism, not the arithmetic:** the norm is a 4-block kernel on a 36-SM card and its
strip loop is latency-bound, so a second dependent load+store a column costs ~5 µs of
device time where the 40-block `model_inject` it replaced cost ~1.6 µs. Vectorising the
injected pass four columns a thread recovered only a third of it. Every arm was
bit-identical in arithmetic; none of them was worth a launch. **The place for a residual
injection is a wide kernel that already owns one column a thread** — which is exactly why
fold 1 (10 stripes of 256 threads) paid and this did not.

## 4. What is left of the tail, priced at 1.1 µs a deleted launch

Rank 0's remaining sub-5 µs launches, with the fold each would need and what it is worth
(`× 4 ranks` is the per-token count; the bar was 0.15 ms/token per fold, 0.10 for the lane):

| family | n | per launch | per-token launches | what it would take | worth |
|---|---:|---:|---:|---|---:|
| `model_inject_bf16` | 11 | 3.6 µs | 36 | the GDN `out_proj` GEMV epilogue (`gemv_q8_rows`'s `store_bf16_row` already has the column) | 0.040 ms |
| `model_inject` (indexed `.attn`) | 3 | 3.5 µs | 12 | the same epilogue on `gemv_q8_rows_f32x` | 0.013 ms |
| `model_gdn_decode_prologue` | 11 | 3.6 µs | 36 | inline into `gdn_decode_reg_state` (its blocks own the same heads) | 0.040 ms |
| `indexer` grid-1 chain (5 stages) | 15 | 3.7–7.7 µs | 48 | one block-sequenced kernel; W3-D already refused it for the tensor-core/syncthreads risk | 0.053 ms |
| `model_gather_bf16` ×2 | 6 | 4–6 µs | 24 | reads the selection list the attention kernel also reads | 0.026 ms |
| `rope_apply_rotary` q + k | 6 | 4.6 µs | 24 | one launch taking both buffers | 0.026 ms |
| `ew_rmsnorm_grouped` q + k | 6 | 3.6 µs | 24 | one launch taking both | 0.026 ms |
| `moe_silu_mul` (shared expert) | 14 | 2.8 µs | 48 | gate/up+silu fusion, priced at ≤0.24 ms/token by W3-C and declined | 0.053 ms |
| `ple_gate`/`ple_norm_conv`/`ple_conv_apply`/`ple_conv_state` | 4 | — | 4 (rank 0 only) | one PLE block | 0.005 ms |

**The one worth a lane next is the `out_proj` GEMV epilogue**: 48 launches a token
(0.053 ms) and it is the same shape of work as fold 1 — a wide kernel whose thread already
holds the column. It needs the injection record threaded through `launchQ8`'s shared
argument array (four q8 row kernels) and `launchGemvQ8RowsF32x`, then through
`projectBf16Activations` / `projectBlock`, which is why it was not started in this lane's
budget. The `.attn` injection would then leave `inject()` for good (nothing left but the
fixture path).

## 5. Gates

| gate | result |
|---|---|
| prefill digest (`INFERNO_SHARD_LOAD=1 INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release --test real_determinism -- --nocapture`) | **`0fbd2d6b82aea526` ×2**, 0 of 248,320 logits differ (54.2 s / 43.6 s forwards) — run after fold 1 and again after fold 2 |
| 64-step decode ids, `INFERNO_DECODE_IDS=1`, `--scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1` | **ids[0..63] identical in 7/7 samples**, both folds: `279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,198,248045,846,248046,198,248045×many`. The 65th id's pre-existing flake (W3-D §3) shows in 1 of 7 samples, as in the control |
| `tools/lane-gate.sh` (fast, whole-box lock) | passed: fmt, core build, device-free shard, quad-rank group 112.7 s, cargo fmt, clippy `-D warnings`, release build |
| kernel bit-identity test, new | `model.glue.` "the combine's injection tail is the model_inject launch in the same kernel": 2 tokens × 512 columns × 2 stripes × 4 streams, clean **and** a NaN in the shared output — `out` word-identical, residual word-identical, mask identical, and the clean/poisoned cases assert the reduction is not vacuous |
| rmsnorm bf16 word, extended test | `kernels.elementwise.` `checkRmsnorm` now also checks `out_bf16` is `quant.f32_to_bf16` of the f32 `out` element for element (both shapes: the 10240/2560 HC norm and the whole-row 2560) |
| per-shard before the fast gate | `zig build test-gpu-support` green (covers `model.glue.`, `model.exec.`, `model.loaded.`, `kernels.elementwise.` is the attn-ew shard, covered by lane-gate) |

## 6. The wall, in full

`tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0,1,2,3 INFERNO_MODEL_DIR=…
INFERNO_SHARD_LOAD=1 perfbench --scenario decode --dense-mode layer-split --context 4096
--steps 64 --samples 6 --warmup 1`, whole-box lock, nothing else measuring, 0 cold
fetches/token on every timed sample:

| tree | median | p10 / p90 | ms/token | t/s | r0 / r1 / r2 / r3 stage ms/token |
|---|---:|---|---:|---:|---|
| control `e99d16b`, run 1 (rebuilt in place) | 1,417.155 ms | 1,416.600 / 1,430.768 | 22.143 | 45.16 | 6.095 / 11.138 / 15.677 / 20.868 |
| control `e99d16b`, run 2 | 1,419.298 ms | 1,417.456 / 1,438.607 | 22.177 | 45.09 | 6.071 / 11.108 / 15.446 / 20.602 |
| `2cbc715` run 1 | **1,414.268 ms** | 1,412.889 / 1,475.123 | **22.098** | **45.25** | 6.094 / 11.116 / 15.381 / 20.448 |
| `2cbc715` run 2 | 1,416.437 ms | 1,415.703 / 1,452.987 | 22.132 | 45.18 | 6.076 / 11.106 / 15.368 / 21.607 |

Δ median-of-medians: **−2.85 ms/burst = −0.045 ms/token** (−0.20 %). Rank 2 (10 layers, the
narrowest rank) is the only one that reads consistently lower (15.68/15.45 → 15.38/15.37);
rank 0's stage is flat, so the measurement is not a clean per-rank confirmation of where the
launches went — read the launch count, not the stage column.

## 7. Files

* `core/src/model/glue.cu` — `model_moe_combine`'s injection + finiteness tail.
* `core/src/model/glue.zig` — `InjectionRecord`, `launchMoeCombine`/`launchMoeCombineStriped`
  take one, the new device test.
* `core/src/model/exec.zig` — `moeInjectionRidesInCombine`, `moeInjection`,
  `combineLoaded`/`moeBlockRouted`/`moeBlock` thread the record, `forwardLayer` skips the
  `.mlp` injection when it holds; the indexed attention's two norms write `out_bf16` and
  their two casts are gated on `!self.attention.kv_fp16`.
* `core/src/kernels/elementwise.cu` / `elementwise.zig` — `ew_rmsnorm_grouped`'s `out_bf16`,
  `NormTensors.out_bf16` (asserted zero on the bf16 form), `checkRmsnorm`'s bf16 check.
* this note.

## Provenance

| item | command | result |
|---|---|---|
| audit control | `INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=1 INFERNO_KERNEL_AUDIT_SKIP=300 perfbench --scenario decode --steps 16 --samples 6 --warmup 1` on `e99d16b` | 350 launches, 6.2401 ms sampled (the orchestrator's own run: 349) |
| audit after fold 1 | same on `b81a87b` | 335 launches, 6.1444 ms |
| audit after fold 2 | same on `2cbc715` | **329** launches, **6.1072 ms** |
| wall control | rebuild `e99d16b` in place, decode burst ×2 | 1,417.155 / 1,419.298 ms |
| wall new | `2cbc715`, decode burst ×2 | 1,414.268 / 1,416.437 ms |
| decode ids | `INFERNO_DECODE_IDS=1` + the burst, both folds | ids[0..63] identical in 7/7 |
| digest | `real_determinism`, DET_RUNS=2, DET_CONTEXT=16384, both folds | `0fbd2d6b82aea526` ×2, 0 of 248,320 differ |
| fast gate | `tools/gpu-lock.sh tools/lane-gate.sh` | passed (fast) |
| dev shard | `zig build test-gpu-support` | passed |
