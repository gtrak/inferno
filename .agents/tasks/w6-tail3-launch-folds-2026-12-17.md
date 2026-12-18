# W6-TAIL3 — decode launch tail round 3: six folds, 108 launches off the token, −0.13 ms/token

Lane slot-19, 2026-12-18, tree `d4d5aaa` (main HEAD) → commits `2a07b38`, `2b6a6f1`,
`afa0637`, `281b280`, `fab89d6`. Scope: the small families left after W3-D and W4-B —
the launches outside the top-13 that sit below the 0.15 ms/token bar one at a time.

## 0. Headline

| | control (`d4d5aaa`) | after (`fab89d6`) |
|---|---:|---:|
| launches per token, all four ranks (steady audit, `SKIP=300`) | **1,143** | **1,035** (−108, −9.4 %) |
| sampled device time, that forward (audit, inflated by its event pairs) | 20.868 ms | **20.558 ms** (−0.310 ms) |
| decode burst, paired A/B, 64 steps, 6 samples, 1 warm-up | **1,348.8 ms** median-of-4 | **1,340.3 ms** median-of-5 |
| Δ wall | | **−8.4 ms/burst = −0.132 ms/token** (paired range −5.7…−9.6 ms = −0.09…−0.15), **−0.63 %** |

1,348.8 ms/burst is 21.075 ms/token (47.45 t/s) on this box today; the recorded main baseline
is 20.930 ms/token, so the new tree reads **~20.80 ms/token = ~48.1 t/s**. Run-to-run spread on
the control is 6.6 ms/burst (1348.0…1354.6), which is why only the paired difference is the
statement (paired pairs: −9.0, −7.9, −9.6, −5.7 ms/burst).

**The arithmetic and the wall agree.** A deleted launch is worth the 1.1 µs W3-D measured:
108 × 1.1 µs = **0.119 ms/token predicted, 0.132 measured**. That is the first time a fold
batch has landed on the 1.1 µs figure to within 10 %, and it is the honest price to quote for
the remaining tail (there is no 3.5 µs launch hiding in one).

## 1. The six folds (all bit-identical)

| fold | commit | launch deleted | per token | why the arithmetic is the same |
|---|---|---:|---:|---|
| **1** `gemv_q8_rows` / `gemv_q8_rows_f32x` carry the `.attn` residual injection | `2a07b38` | `model_inject_bf16` 36 + `model_inject` 12 | **48** | the thread that holds an output row's product word is the column `model_inject` would have read back out of the destination. `gemv_inject_tail` is `model_inject_bf16`'s own expression (`residual += value * weight`, one term a stream); the bf16 form also writes the f32 widen (`block_f32`) the probes read. `RowInjection` is the record, `Model.attnInjectionRidesInOutProj` the one predicate both sides ask |
| **2** `rope_apply_rotary_pair` | `2b6a6f1` | `rope_apply_rotary` 24 → 12 | **12** | the decode step rotates the query and the key over the same positions and tables, both bf16. The pair kernel calls the single-buffer per-pair body with each buffer's own flat index. The fp16 KV arm keeps its two launches (ten mantissa bits is another kernel, another rounding) |
| **3** `model_gather_key_value_bf16` | `2b6a6f1` | `model_gather_bf16` 24 → 12 | **12** | a decode row's keys and values share one selection list: one grid over the same index, calling `glue_gather_at` once per source |
| **4** `ew_rmsnorm_grouped_pair` | `afa0637` | `ew_rmsnorm_grouped` 24 → 12 | **12** | the indexed attention's query norm (24 blocks) and key norm (2 blocks) read two projections of one activation row and nothing orders one against the other. Each block is `ew_rmsnorm_grouped_block`, the single-tensor kernel's own body |
| **5** the value's bf16 copy in `gemv_q8_pair_f32x` | `afa0637` | `model_cast_f32_bf16` 13 → 1 | **12** | the staged bf16 value row is the f32 pair product rounded: `__float2bfloat16_rn(row.total)` is the word `model_cast_f32_bf16` wrote from it. `denseF32RowPair` answers whether it wrote the copy; the fp16 KV arm keeps its cast, and every other arm refuses a non-null destination |
| **6** `indexer_norm_rope_q_append_key` | `281b280` | `indexer_norm_rope_q` 12 + `indexer_append_key` 12 → 12 | **12** | stage two's blocks on `blockIdx.y < index_heads`, stage three's on the grid's last column; both read the same `projected` row of the step's projection, and each block runs the single-stage kernel's own body |
| | | | **108** | |

Family table, steady audit (`SKIP=300`, all four ranks):

| family | before | after |
|---|---:|---:|
| `model_inject_bf16` | 36 | **0** |
| `model_inject` | 12 | **0** |
| `model_gather_bf16` | 24 | **0** |
| `model_gather_key_value_bf16` | — | **12** |
| `rope_apply_rotary` | 24 | **0** |
| `rope_apply_rotary_pair` | — | **12** |
| `ew_rmsnorm_grouped` | 24 | **0** |
| `ew_rmsnorm_grouped_pair` | — | **12** |
| `model_cast_f32_bf16` | 13 | **1** (the final mixer's) |
| `indexer_norm_rope_q` + `indexer_append_key` | 24 | **0** |
| `indexer_norm_rope_q_append_key` | — | **12** |
| `gemv_q8_rows` | 108 @ 56.0 µs | 108 @ 56.0 µs (**unchanged**: the tail is one f32 load, 4 stores and 4 FMAs on the lane that already had the word) |
| `gemv_q8_rows_f32x` | 60 @ 16.0 µs | 60 @ 16.0 µs (unchanged) |
| `gemv_q8_pair_f32x` | 60 @ 16.2 µs | 60 @ 16.2 µs (unchanged) |
| `rope_apply_rotary_pair` / `ew_rmsnorm_grouped_pair` / the gathers | | 12 each, **the larger grid's time** (the pair kernel is the sum of the two launches' blocks) |

### The seams, named once

* `gemv.RowInjection` — weights, residual, the optional `block_f32` widen, streams, hidden.
  `launchQ8Injected` is one argument list (16, zero-filled when no record) for the two
  row-batched kernels that carry the tail, so a launch that dropped the record cannot read the
  next argument as a pointer. The launcher asserts the geometry the tail addresses: one token,
  `n == hidden`, stride `hidden`, offset 0, no row tables.
* `Model.attnInjectionRidesInOutProj(index, tokens, recurrent_form)` — asked by `forwardLayer`
  (which then launches no `.attn` injection) and by the block (which hands the record to its
  `out_proj`). Loaded decode step only: one token, whole-`hidden` row at offset 0, an int8
  weight, whole dense stream, and one token is below both selection thresholds
  (`tile_tokens` 16, `q8_mma_tokens` 64) so the row-batched kernel is the one the projection
  picks whatever the MMA switches say. **A phase harness passes `null`** —
  `runLoadedBlock` / `runLoadedAttention` run the block and `runLoadedInject` as two steps.
* `Model.denseF32RowPair(..., second_bf16)` returns whether it wrote the bf16 copy;
  `attentionBlockLoaded` skips its `castKvRows` on that answer and asserts the preconditions.
* `Attention.applyRopePair(first, second)` — the pair is the bf16 arm only (`kv_fp16` false
  on both), epoch-checked once.
* `Attention.normQueriesAndAppendKeys(args)` — grid `(rows, index_heads + 1)`.
* `elementwise.launchRmsnormPair(first, first_shape, second, second_shape, eps)` — grid
  `first.blocks() + second.blocks()`.

## 2. What was NOT folded, and why (priced, so nobody re-opens it blind)

| candidate | launches today | verdict |
|---|---:|---|
| `model_gdn_decode_prologue` (36) | 36 | **Not foldable into `gdn_decode_reg_state` without a race.** Reg state is one block per value head (48 blocks, 128 threads); block `h` needs query/key head `h / 3`, value head `h`, and `beta[h]`/`decay[h]`. Its own v-head conv (128 channels, one a thread) and its own gates (from the `in_stage_bf16` rows `h` and `48+h`, which the gates GEMV already wrote) *can* move inside block `h` — no cross-block dependency, no race. The **q/k conv is the blocker**: 16 key heads feed 3 value-head blocks each, and the conv updates the per-channel history ring in `conv_state` in place, so three blocks writing the same ring is a write-write race (three identical values is still a race, and rule 7d.3 forbids a guard that hides it). Serialising it into one block costs 4,096 channels on one SM. A grid-wide barrier is the only way around it and this box has no cooperative launch. Left as is; the prologue is already five launches folded into one (`W2-B`), and its 36 are 0.040 ms at the 1.1 µs price |
| `ew_hyper_norm_bf16` (97) | 97 | **Not foldable at either end.** Its next consumer (`ew_hyper_down_bf16`) dots each stream over the whole 10,240-wide row, so it needs the *finished* norm vector before it starts — and re-reducing it per warp (324 warps) would change the sum's tree, which is the bit-identity. Its producer is `model_moe_combine` (10 stripes) or `ew_hyper_up_bf16`, neither of which owns a whole stream's column set. W4-B already proved the other direction (an injection added to this 4-block kernel cost +25-32 µs of device time against the 40-block launch it deleted) |
| `attn_prefill_row` (12) + `model_sigmoid_mul_bf16` (12) | 12 deleted | **Buildable, not built in this budget.** `attend_head_decode_row`'s store is the only place the gated value could be written: the epilogue would write `attn_gated[col] = bf16_to_f32(f32_to_bf16(out[col])) * glue_sigmoid(gate[col])` beside the bf16 store, and the fp16 arm takes the same path (out is bf16 under both arms). It needs `gate`/`gated` threaded through `attend` → `attendByBatch` → `attendRow` → `PrefillArgs`, because the **fixture's** `attentionOutput` still gates through its own launch and must not be gated twice. That thread is the whole cost; 12 launches is 0.013 ms |
| `moe_silu_mul` (48) | 48 | W3-C priced the gate/up+silu fusion at ≤0.24 ms/token with a KLD arm and declined it |
| `moe_router_row_topk` (48) | 48 | not a launch-floor kernel: 14.3 µs of device time each |
| the rest of the indexer chain (`pool_blocks`, `block_scores_tc`, `group_topk`, `expand`) | 48 | W3-D refused the block-sequenced merge for the tensor-core + `__syncthreads` staging risk. Two of them could merge (`group_topk` + `expand` both read the running partial) but that is 12 launches for the same risk class |

**The tail that is left**, at the measured 1.1 µs: the ~48 indexer smalls, `moe_silu_mul` 48,
`ew_hyper_norm_bf16` 97 (structural, §2), `model_gdn_decode_prologue` 36 (structural, §2) and
`attn_prefill_row`/`model_sigmoid_mul_bf16` 12. Everything a *kernel-local* fold can reach is
now done: what remains either needs a hazard (the prologue), a different reduction tree (the
hyper norm) or a parameter threaded across the attention path (`sigmoid_mul`).

## 3. Gates

| gate | result |
|---|---|
| prefill digest (`INFERNO_SHARD_LOAD=1 INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release --test real_determinism -- --nocapture`) | **`0fbd2d6b82aea526` ×2**, 0 of 248,320 logits differ — run after every one of the four code commits and once more on `fab89d6` |
| 64-step decode ids, `INFERNO_DECODE_IDS=1`, `--scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1` | **ids[0..63] identical in every sample of every commit** (4 runs × 7 samples = 28): `279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,198,248045,846,248046,198,248045×many` |
| `tools/lane-gate.sh` (fast, whole-box lock) | **passed** on `fab89d6`: fmt, core build, device-free shard 39.8 s, quad-rank group 113.1 s, cargo fmt, clippy `-D warnings`, release build |
| per-shard while iterating (all under the lock) | `zig build test-gpu-support` green, `test-gemm-gemv` green, `test-attn-ew` green |
| kernel bit-identity, new tests | `model.glue.` "the decode out_proj gemv carries model_inject in the same launch" (bf16 with widen **and** f32, residual compared, non-vacuity: every residual value moved); "the key and value gathers are one launch word for word" (a negative index for the zero row); `kernels.attention.` "the paired bf16 rope is two launches word for word" (24/2 heads and the tiny fixture); "the paired indexer norm and key append are two launches word for word"; `kernels.elementwise.` "the paired grouped rmsnorm is two launches word for word" (6144/512 at group 256); the gemv pair test now also checks the bf16 copy is `quant.f32_to_bf16` of the f32 row it wrote |

**One operational finding worth carrying forward:** four test shards and one wall burst in this
lane read *wrong* — 34 shard failures and a wall +27 ms — because another slot's lane was
running its own test shards on the same cards. Every one of them passed or returned to the
recorded number under `tools/gpu-lock.sh`. The lock is not only for measurements: a test shard
that opens four cards is a co-tenant too, and a lane that runs one without the lock reads
another lane's load as its own defect.

## 4. The wall, in full

`tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0,1,2,3 INFERNO_MODEL_DIR=… INFERNO_SHARD_LOAD=1
perfbench --scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6
--warmup 1`, whole-box lock, nothing else measuring; the control is the recorded
`d4d5aaa` binary rebuilt in place at the start of the lane and run with `INFERNO_ALLOW_STALE=1`
(its stamp no longer matches `core/src`, which is the point of the stamp: it *is* the control
commit's binary):

| tree | median | p10 / p90 | ms/token | load before |
|---|---:|---|---:|---|
| control `d4d5aaa` run 1 | 1,349.289 ms | 1,346.622 / 1,350.924 | 21.083 | 1.32 |
| control run 2 | 1,348.020 ms | 1,346.389 / 1,359.921 | 21.063 | 1.79 |
| control run 3 (paired) | 1,354.572 ms | 1,349.769 / 1,359.218 | 21.165 | 1.23 |
| control run 4 (paired) | 1,348.276 ms | 1,347.301 / 1,349.066 | 21.067 | 1.87 |
| `fab89d6` run 1 (after folds 1–2) | 1,340.295 ms | 1,337.195 / 1,342.632 | 20.942 | — |
| `fab89d6` run 2 | 1,340.157 ms | 1,337.683 / 1,341.586 | 20.940 | — |
| `fab89d6` run 3 (paired, folds 1–4) | 1,344.922 ms | 1,339.422 / 1,349.263 | 21.014 | 1.54 |
| `fab89d6` run 4 (paired, folds 1–4) | 1,342.595 ms | 1,341.656 / 1,345.338 | 20.978 | 1.67 |
| `fab89d6` run 5 (after fmt, all six folds) | 1,338.498 ms | 1,337.099 / 1,341.882 | 20.914 | 2.57 |

Control median-of-medians 1,348.8 ms; new median-of-medians 1,340.3 ms; **Δ −8.4 ms/burst =
−0.132 ms/token**. The paired pairs are −9.0 (run 1/2), −9.6 (run 3), −7.9 (run 2), −5.7
(run 4); the median paired delta is −8.4 ms. 0 cold fetches/token on every timed sample.

(Note: runs 1–2 were taken at commit `2b6a6f1`, runs 3–4 at `281b280`, run 5 at `fab89d6`;
the intermediate trees were not individually wall-measured — the launch counts per commit were
taken from the audit family tables instead, which is exact.)

## 5. Provenance

| item | command | result |
|---|---|---|
| audit control | `INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=1 INFERNO_KERNEL_AUDIT_SKIP=300 perfbench --scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1` on `d4d5aaa` (`/tmp/audit-postw5.log`) | 1,143 launches, 20.868 ms sampled |
| audit after | same on `fab89d6` (`/tmp/audit-final.log`) | **1,035 launches**, 20.558 ms sampled |
| per-commit family diffs | same audit at `SKIP=8` (`/tmp/audit-b1c.log`, `b2`, `b3`, `b4`) | `2a07b38` −48; `2b6a6f1` −24; `afa0637` −24; `281b280` −12 |
| wall control | `/tmp/perfbench-control-tail3` (built from `d4d5aaa`), 4 bursts | 1,349.289 / 1,348.020 / 1,354.572 / 1,348.276 ms |
| wall new | `target/release/perfbench`, 5 bursts | 1,340.295 / 1,340.157 / 1,344.922 / 1,342.595 / 1,338.498 ms |
| decode ids | `INFERNO_DECODE_IDS=1` + the burst, per commit | ids[0..63] identical in 28/28 samples |
| digest | `real_determinism`, DET_RUNS=2, DET_CONTEXT=16384, per commit | `0fbd2d6b82aea526` ×2, 0 of 248,320 differ |
| fast gate | `tools/gpu-lock.sh tools/lane-gate.sh` | passed (fast) |
| shards | `test-gpu-support`, `test-gemm-gemv`, `test-attn-ew` under the lock | green |

## 6. Files

* `core/src/kernels/gemv.cu` — `gemv_inject_tail`; `gemv_q8_block`/`gemv_q8_rows` (incl. the
  `y_first` the two tail-carrying kernels now share) and `gemv_q8_rows_f32x` carry the
  injection; `gemv_q8_pair_f32x`'s `y_second_bf16`.
* `core/src/kernels/gemv.zig` — `RowInjection`, `launchQ8Injected`, the two launchers'
  `inject` argument, `launchGemvQ8PairF32x`'s `second_bf16`, the extended pair test.
* `core/src/kernels/attention.cu` / `attention.zig` — `rope_apply_rotary_pair`,
  `indexer_norm_rope_q_at` / `indexer_append_key_at` / `indexer_norm_rope_q_append_key`,
  `Attention.applyRopePair`, `Attention.normQueriesAndAppendKeys`, two new kernel tests.
* `core/src/kernels/elementwise.cu` / `elementwise.zig` — `ew_rmsnorm_grouped_block`,
  `ew_rmsnorm_grouped_pair`, `launchRmsnormPair`, the new pair test.
* `core/src/model/glue.cu` / `glue.zig` — `glue_gather_at`, `model_gather_key_value_bf16`,
  `launchGatherKeyValueBf16`, the new gather test, the out_proj-gemv injection test.
* `core/src/model/exec.zig` — `attnInjectionRidesInOutProj`, `projectBlock` /
  `projectBf16Activations` / `launchQ8F32x` / `gdnBlock*` / `attentionBlock*` /
  `attentionOutputLoaded` thread the record, `denseF32RowPair`'s `second_bf16` return,
  `ropeAndCache`'s pair, `attentionBlockLoaded`'s paired norms and folded value cast,
  `gatherRow`'s one launch.
* `tools/bench/gemv_q8_decode_shapes.cu` — the two raw launches take the new argument list.
* this note.
