# decode-readback-2026-12-16 — the per-layer route readback is overlapped with device work, not a removable host cost

Lane L1 follow-up (decode), 2026-12-16, slot-16 on `5ce90e8`. Follows
`.agents/tasks/decode-mtp-2026-12-16.md` §1.1, whose decomposition put **18.0 ms/token
(47 % of the 38.633 ms step)** on "host-blocked route-id readback".

## The finding, stated plainly

**That 18.0 ms is host wait inside device execution, and removing the host block does not
move the step.** Measured, not argued:

| what | number | how |
|---|---:|---|
| rank 0's own step (no upstream hop wait) | **10.06 ms/token** over its 14 layers = **719 µs/layer** | `perfbench` rank line |
| the same layer's weight bytes | **~97 MB/layer/rank** (GDN: 62.6 fp8 dense + 26.2 bf16 hyper + 4.9 shared + 6.9 experts + router) | safetensors headers + the loader's fp8 census |
| achieved rate | **135-180 GB/s = 32-42 % of the 427 GB/s roofline** | 97 MB / 719 µs |
| device busy on the driven card | **21.1 % of the 38.6 ms step = 8.1 ms = 80 % of rank 0's own 10.06 ms** | the harness panel, `sm util` |
| per-layer stream syncs removed | **6 per indexed layer x 12 indexed layers = 72 host round trips per token** (the code commit's message says 60; the count is 72) | this commit |

So the step is device-bound at 719 µs/layer of dense weight reads; `LayerCost.route_ns`'s
own doc comment already says what the synchronise waits for — *"this layer's own dense
projections … it is therefore not MoE work and it is not dispatch overhead"* — and this is
the fifth measurement of the same fact (run-log stages 36, 51, plan-to-2000 R1, and the
layer-split baseline's own `route_ms ⊆ total_ms` rows).

**The ≤ 25 ms/token target is NOT reached, and cannot be by this route.** 38.633 →
~38.4 ms/token is noise. What is left of the readback: the one per-layer block that
survives is the ~20 % of the step that is not device-busy, and removing *that* needs
device-side route consumption (a device-side group-table builder, a device slab directory
and a residency check) — worth at most ~20 % (→ ~31 ms/token), not 35 %.

## The change (code commit) — 72 host round trips per token removed, wall-neutral

`core/src/model/exec.zig`: the indexed-attention block runs on a **second CUDA stream**
(`attention.Attention.stream`), so each hand-over between the executor's queue and that
stream was a `cuStreamSynchronize` — **six per indexed layer**:

| seam | direction | was | now |
|---|---|---|---|
| `ropeAndCache` | compute → attention (casts before `applyRope`) | `ple.stream.synchronize` | `attentionFeedFromCompute` |
| `ropeAndCache` | attention → compute (rope before the k/v arena copies) | `attention.stream.synchronize` | `attentionReturnToCompute` |
| `indexer` | compute → attention (the `stream_bf16` cast) | `ple.stream.synchronize` | `attentionFeedFromCompute` |
| `indexer` | attention → compute (selections, read by the union path's D2H) | `attention.stream.synchronize` | `attentionReturnToCompute` |
| `attend` | compute → attention (KV rows for the attention kernels) | `ple.stream.synchronize` | `attentionFeedFromCompute` |
| `attend` / `attendByBatch` | attention → compute (`attn_out` before `attentionOutputLoaded`) | `attention.stream.synchronize` | `attentionReturnToCompute` |

Two events (`attention_feed`, `attention_return`), created with the model's other events and
destroyed with them. The helpers record on the producer stream and `wait_event` on the
consumer, which is the **same dependency edge** the synchronise drew — same kernels, same
launch order, same arithmetic. `Stream.wait_event` captures the event's state at the call,
so one event per direction is re-recordable per hand-over. The fixture path (no events)
keeps the synchronise it had.

**Kept because**: it removes the host from six round trips per indexed layer that today
cost wall only inside the device's own waiting, but bind as soon as the device work gets
faster (`sm util` 80 % → the host would become the pacer) and with MTP's `k + 1` rows, where
the same six seams are paid per verified row.

## Measurement

`CUDA_VISIBLE_DEVICES=0,1,2,3 INFERNO_MODEL_DIR=… INFERNO_SHARD_LOAD=1 tools/gpu-lock.sh
perfbench --scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6
--warmup 1`, 16-id prompt, whole-box lock, no build during the arm.

| rank | before (`5ce90e8`) | after (this commit) |
|---:|---:|---:|
| 0 (14 layers) | 10.075 ms/token | **10.06 ms/token** |
| 3 (12 layers, tail) | 34.951 ms/token | **34.75 ms/token** |

**Voided, and therefore not quotable**: `outcome=Void code=fingerprint-changed:
load_average.one changed 4.960 -> 4.110` — another lane's build ran during the arm. The
per-rank numbers are identical sample to sample (spread < 0.5 %) and reproduce the recorded
baseline's shape, so they are reported as diagnosis, not as a wall. The step is unchanged
within noise either way.

Gates: `ROW-DIGEST 58d29f013e3f87df` at 16,384 tokens / walk 2,048, both runs of
`INFERNO_DET_RUNS=2 cargo test --release --test real_determinism` — the prefill digest is
unchanged (the arithmetic did not move; only the cross-stream fence mechanism did).

## (B) the pacer: the indexed layer's projections, 51 launches a layer at 76 GB/s

Warm decode step, `INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=80`
(recorded forward 81 = sample 1 step 16, `tokens=1`, 0 cold fetches, all four ranks). The
instrument brackets every launch with an event pair, so both the wall and the device columns
are inflated (633 launches on rank 0); the **ratios** are what it is for.

Per-layer wall (`layer cost rank=R layer=L … total_ms=`, mean over the rank's layers):

| rank | GDN layers | ms/layer | indexed layers | ms/layer | ratio |
|---:|---:|---:|---:|---:|---:|
| 0 | 11 | **0.653** | 3 | **1.360** | 2.08x |
| 1 | 9 | 0.619 | 3 | 1.347 | 2.18x |
| 2 | 7 | 0.629 | 3 | 1.370 | 2.18x |
| 3 | 9 | 0.634 | 3 | 1.363 | 2.15x |

Both kinds read the **same bytes**: GDN 119.1 MB/layer (57.7 Q8 dense + 26.2 bf16 hyper +
4.9 shared + 27.7 ten routed experts + 2.6 router), indexed 117.9 MB (53.2 Q8 projections +
3.3 bf16 `index_qk_proj` + the same 26.2/4.9/27.7/2.6). So:

| kind | wall/layer | bytes/layer | achieved |
|---|---:|---:|---:|
| GDN | 0.63 ms | 119 MB | **182 GB/s** |
| indexed | 1.36 ms | 118 MB | **87 GB/s** |

Rank 0's device column closes the step: `device_ms=10.64` against `layer_ms=11.27` = **94 %
device busy** — the host is not the pacer anywhere in this step.

Where the indexed premium is (rank 0, `layer cost kernel …` rows of that step):

| kernel | launches | device ms | per indexed layer | bytes | rate |
|---|---:|---:|---:|---:|---:|
| `gemv_q8_rows` (GDN in_proj/out_proj) | 33 (3/layer) | 1.851 | - | 57.7 MB | **343 GB/s** |
| `gemv_q8_rows_f32x` (indexed q/k/v/o) | 153 (**51/layer**) | **2.090** | **697 µs** | 53.2 MB | **76 GB/s** |
| `indexer_project` (bf16 `index_qk_proj`) | 3 | 0.281 | 94 µs | 3.3 MB | 35 GB/s |
| `ew_hyper_down/up_bf16` | 56 (2/layer) | 1.497 | 107 µs | 26.2 MB | 245 GB/s |
| `gemv_nvfp4_f32_split_grouped` (10 experts) | 42 (3/layer) | 2.145 | 153 µs | 27.7 MB | 181 GB/s |
| `gemv_q8_rows_f32x` (shared expert) | 42 (3/layer) | 0.488 | 35 µs | 4.9 MB | 140 GB/s |

**The lever is `gemv_q8_rows_f32x` on the indexed layer: 51 launches per layer where the GDN
sibling issues 3, 697 µs/layer at 76 GB/s against 343 GB/s for the same kind of Q8 read.** The
51 is `projectQHeads`' `.q8` branch: `q8HeadPlaneEnabled()` loops `heads` (24) and issues two
`projectQ8BlockPlane` per head = 48 launches for `q_proj` alone, each a one-token GEMV of 24
head-blocks. The `.fp8` branch one line above has the one-launch decoder for exactly this
shape (`launchGemvFp8QSplitF32x`); the shipped checkpoint is Q8, so decode never reaches it.

At 343 GB/s the indexed layer's projections would be 155 µs instead of 697 µs: **-540 µs a
layer x 12 indexed layers = -6.5 ms/token instrumented (~-5.5 ms uninstrumented)**, i.e.
34.8 -> ~29 ms/token — the largest single inefficiency in the decode step and the one the
next lane should take. The second is `indexer_project` at 35 GB/s (3.3 MB bf16, 12 x 94 µs =
1.1 ms/token).
