# W6-MTP2 — bind the draft module, carry its state, and the road to the draft pass (I-058 items 1–3, 6)

Lane W6-MTP2 (slot-20), 2026-12-18, base `69bc7b1` (W6-MTP1 merged: verify decode form + rollback
gate green; decode 20.607 ms/token).

**No default is flipped.** `INFERNO_MTP_K` is unset (0) and every plan and forward is the one that
shipped, byte for byte: the draft module is walked and its state reserved **only** when a depth was
asked for (§2).

**Status.** I-058 scope items 1 and 2 are **committed and gated** (`ecce1a2`, and the state commit
below). Items 3 (the draft pass), 4's remainder and 6 (the measurement) are **designed here and not
built** — §4 has the arithmetic, the two decisions the design needs and the order to build it in.

---

## 0. Verdict, in one paragraph

The draft (MTP) module is now a **role of its own** in the manifest (3,101 tensors,
2,698,026,496 B) rather than deferred bytes, and the plan **places it whole on the last stage** of a
layer split — the rank that holds the target's pre-final-mixer multi stream, the final mixer and a
band of `lm_head` — which costs rank 3 its 811-slab pool (4,582 → 3,771) and nothing on the other
three; decoded at k = 0 that is 20.493–20.515 ms/token against the 20.607 baseline with the 64-step
ids identical. Its **state is its own term** in the plan: KV 8,388,608 B at 4,096 / 536,870,912 B at
262,144 beside the target's KV, and the indexer 1,310,720 / 83,886,080 B inside the state term, with
`State.initScoped`'s carve equality asserted **at both contexts** for `mtp` off and on. The walk also
exposed a **latent defect**: `Accounting.fixed_bytes` never counted the 16-byte alignment padding the
extent sink writes, which the page rounding had been absorbing until 3,101 tensors' worth of it
(1,536 200-byte FP8 inverse scales) pushed the cursor past the arena the plan had sized.

---

## 1. What was built (committed)

| commit | what |
|---|---|
| `ecce1a2` | `manifest.Role.mtp` (3,101 tensors / 2,698,026,496 B) out of `deferred` (which is the vision tower alone now: 333 / 897,862,112 B); `shard.walkMtp` emits the module whole on `placement.rankHoldsDraft(mode, rank)` at `INFERNO_MTP_K > 0`; `Accounting.fixed_padding_bytes`/`fixed_cursor` and the arena sized from the padded fixed region |
| this commit | `placement.mtpKRequested`/`mtpEnabled`/`rankHoldsDraft`, `mtpKvBytes`/`mtpIndexerBytes`/`mtpStateBytes`; `kvBytesPerRankFor`/`layerStateBytesFor`/`stateBytesPerRankFor`/`MeasuredSet`/`RankQuery` take `mtp`; `RankPlacement.mtp_state_bytes`; `State.draft: ?AttentionCache` carved by `allocateDraft` and both carve asserts extended; the state grid test runs `mtp` off **and** on at 4,096 and 262,144; a placement test pins 8,388,608 + 1,310,720 and 536,870,912 + 83,886,080 |

### The placement decision, and the numbers behind it

The brief's two candidates, priced against what this deployment can actually run:

| option | per rank | slabs | runnable? |
|---|---:|---:|---|
| dense TP=4 + experts EP=4 | 713,848,704 B | 258 | **no** — a `.tensor_parallel` dense plan has no all-reduce and the layer split has no expert exchange (I-105: it "can neither join a cluster nor run a forward"); a 2..5-row draft pass would need both for one layer |
| replicated on every rank | 2,698,026,496 B | 974 | yes, and pointless: three of the four copies are never read |
| **chosen: whole on the last stage** | **2,698,026,496 B on rank 3** | **811 of its 4,582 slabs** | **yes**, and it is the rank that already holds `h_t`, the final mixer and the head band |

Measured on the real checkpoint (`perfbench --scenario decode --dense-mode layer-split --context
4096`): rank 3's arena 3,321,000,000 → **6,013,841,408 B** (exactly +2,698,026,496), its fetch pool
**4,582 → 3,771 slabs** (−811, measured; the brief's 974 is the raw byte ratio 2,698,026,496 /
2,768,896 and the pool's cap and the mapping reserve make the actual drop smaller), ranks 0–2
untouched (4,825 / 4,750 / 4,712), 0.0 cold fetches/token at 64 steps, 64-step ids identical,
**20.493–20.515 ms/token** against 20.607 at `69bc7b1`.

### The state terms

| context | draft KV | draft indexer | total |
|---:|---:|---:|---:|
| 4,096 | 8,388,608 | 1,310,720 | 9,699,328 |
| 262,144 | 536,870,912 | 83,886,080 | 620,756,992 |

KV sits beside `placement.kvBytesPerRank` (`kvBytesPerRankFor(…, mtp)`), the indexer inside
`stateBytesPerRank` (`layerStateBytesFor(…, mtp)`), and `State.initScoped` takes the same `mtp` flag
so the reservation it asserts against
(`kvBytesPerRankFor + stateBytesPerRankFor`) and the four buffers `allocateDraft` carves
(`mtp.key`, `mtp.value`, `mtp.index_keys`, `mtp.index_pooled`) cannot disagree. No GDN state and no
second mRoPE table: the module has no linear layer and its one attention layer rotates at the
target's own `rope_theta` and width.

`exec.Model.initLoaded` reads it as `mtpEnabled() and stageIsLast(scope, num_layers)`, so in a layer
split exactly rank 3 carries the draft's state, and in every other mode every rank does — the same
predicate `placement.rankHoldsDraft` the plan uses.

### The defect the walk exposed

`Accounting.fixed_bytes` was the sum of tensor byte lengths, but `ExtentSink.add` rounds every fixed
tensor's slot up to `alignment_bytes = 16`, and the only slack was the page rounding of the fixed
region (≤ 4,095 B). 299,545 tensors' padding had stayed under it; the draft module's 3,101 (1,536 of
them 200-byte `weight_scale_inv` matrices, rounded to 208) pushed the extent cursor **9,472 B** past
the region the arena was sized for — an assertion in `collectExtents`, i.e. a load that dies rather
than an overrun. `Accounting` now carries `fixed_padding_bytes` and `fixed_cursor`, accumulated
under the sink's own rule, and the fixed region is sized from `fixed_bytes + fixed_padding_bytes`.
`fixed_bytes` stays the checkpoint's byte sum, because `checkCompleteness` reconciles it against the
manifest.

---

## 2. The switch, on one reading

`placement.mtpKRequested()` is the only parse of `INFERNO_MTP_K` (`exec.mtpKRequested` is an alias).
The plan reads it for `mtpEnabled()`; with 0/unset:

* the draft module is not walked, so the plan, the arena, the extents and the pool are `69bc7b1`'s;
* `State.draft` is null and neither state term is reserved;
* `exec.Model.mtp_rows_max` is 1, so `decodeForm(tokens)` is `tokens <= 1` and every forward gate is
  the shipped expression (W6-MTP1).

---

## 3. What is left, and in what order

1. **Bind the module's views (`loaded.zig`'s `Binder`).** `bindExtent` routes `.mtp` visits into
   `bindLayer`, which returns early for `item.layer == null` — the extents are consumed and nothing
   is bound. A `bindDraft` needs: the four `fc`/pre-norm matrices, the module mixer (a second
   `LoadedMixer`, the `fillFinalMixer` seam), the nine attention/indexer tensors (the existing
   `bindAttention` path with a `LoadedLayer`-shaped record), both hyper blocks, the router, the
   shared expert and the 512 FP8-blockwise experts (`Fp8BlockProjection`: `weight` E4M3 +
   `scale_inv` BF16 `[5,20]`), for which `gemv.launchGemvFp8Blockwise` already exists
   (`gemv_fp8_blockwise_bf16`, one activation row in bf16).
2. **The draft pass (`exec.Model` entry point, `tokens == 1`).** One forward through the model's own
   kernels, no second executor:
   `e = gemma_rms(embed[a_t], pre_fc_norm_embedding) [2560] → fc_embedding → x_embed [2560]`;
   `h_n = gemma_rms(h_t, pre_fc_norm_hidden) [10240]`; `multi = fc_hidden(h_n.reshape(4,2560))`;
   `hyper = multi + x_embed` on every stream; then one indexed layer **as the main model runs it**
   (`hyperMix` attn → `attentionBlock` over the draft's own KV/indexer at the draft's position →
   `inject` → `hyperMix` mlp → router + shared + 10 of 512 FP8 experts + combine → `inject`); then
   the module mixer (`launchHyperMixBf16` with no injection) → `sample [2560]`.
   The oracle to gate it against already exists: `tools/mtp/mtp_acceptance.py`, whose recorded
   prompt-A draft ids are `1439, 2614, 11, 11, 321, 381, 680, 1518` against the engine's
   `279, 2614, 10895, 11, 321, 3019, 25522, 1518` — a draft-pass gate is "teacher-forced on the
   engine's chain, the draft's argmax ids equal those eight" (α̂ 0.9141 on prompt A, 0.6055 on B).
3. **The band interaction — the design decision.** `lm_head` is banded under a layer split
   (`effectiveSharding` keeps the row split for it; W5), so the sampling call is a **rendezvous**,
   not a tail-local head: the tail writes the draft's `sample` row (bf16, 5,120 B) into its own
   `state.stream_bf16` row 0, and **every rank** calls the existing
   `forwardHeadBandSplit(loaded, tokens = 1, window = 1, gather = false)` — the same barrier, the
   same 5 KB P2P pull of the tail's row into each rank's `stream_bf16`, the same per-band argmax and
   `head_rows[0]` reduce. Only `head_rows[0].index` (the id) then crosses to the host; no logits do.
   That is the choice to keep: `forwardHeadBandSplit` already implements the exchange and the tie
   rule, and a `head_row_argmax = false` single-row window is exactly the generation case it runs
   for a decode step.
4. **The loop's ordering — the second decision.** `run_round(sequence, pending, drafts)` verifies
   `[pending, drafts..]`, so `drafts[0]` competes with `verified[0]` = the target's id *after*
   `pending`, while the checkpoint's MTP arithmetic is `MTP(h_t, a_t) → a_{t+1}` (pair the target's
   hidden and the token at the *same* position). So the draft for `drafts[0]` needs `h_p`, the hidden
   of the pending row — which the verify computes only inside the round. Two ways, and the first is
   the one the arithmetic allows:
   * run the pending row first (`step(pending)` → `h_p`, `a_{p+1}`), then draft `k` steps from
     `(h_p, a_p)`, then verify only the drafts (k rows), accepting `drafts[i]` against
     `verified[i]`; the snapshot is taken before the pending row so a rejection still rewinds to
     `p` and re-appends the accepted rows;
   * or keep the `k + 1`-row verify and run the draft chain one position behind (a draft step for
     position `p` that is already known), which spends a draft pass per round for nothing at k = 1.
   The first adds one 1-row target forward per round; at k = 1 the round is then `1 + 1 + 1`
   forwards (pending row, draft, verify row) instead of `k + 1` rows in one forward — a **wall**
   question for the measurement, not a correctness one.
5. **The measurement (item 6).** `perfbench --scenario decode-mtp` or a test driver over the two A/B
   prompts and the 16-id prompt: MTP off vs k = 1/2/3, tok/s, the accepted-length distribution, α̂
   with a Wilson interval through the engine's own draft, C_draft, and the warm Δ_row inside a burst
   (the MTP-1 note's number: ~12.7 ms a marginal row, 50.2 ms for a 2-row verify warm).

---

## 4. Gates this milestone has to clear, and where each stands

| gate | status |
|---|---|
| k = 0 default unchanged: digest `0fbd2d6b82aea526` ×2, 64 ids | **green on the state commit**: `ROW-DIGEST 0fbd2d6b82aea526` ×2, 0 of 248,320 logits differ, top-1 279 (188.2 s); the weight commit measured the 64-step ids identical, 20.493–20.515 ms/token |
| `zig build manifest` reconciles | **green**: 299,545 = 296,111 text + 3,101 mtp + 333 deferred |
| `zig build test-cpu` | **green** (includes the new placement test at 4,096 and 262,144) |
| carve equality at 4,096 and 262,144, `mtp` off and on | **green**: `zig build test-gpu-support` with the real checkpoint, the state grid test over 17 contexts × 3 modes × `mtp` off/on: "every reservation equal to the carve byte for byte" |
| `mtp_verify` (MTP-1's identity + rollback gate) | **green** at k = 3 on the state commit: 13 control positions, 6 rounds, ids and state digests equal to the control; 4-row verify 76.3 ms |
| MTP-on greedy ids identical to MTP-off on the A/B prompts, 16-id prompt | **not reached**: needs the draft pass + loop (items 3–4 above) |
| α̂ / tok/s / C_draft / Δ_row | **not reached** |

---

## 5. Step 3a — the binder (done)

`loaded.zig`'s `bindExtent` now routes `.mtp` visits to `Binder.bindDraft` instead of into
`bindLayer`'s early return, and the views land in `Model.draft_bindings`, assembled once into
`exec.Loaded.draft: ?LoadedDraft`:

* `draftVisit(manifest.Mtp, TensorRef)` resolves each visit against the manifest's typed slots —
  the four `fc`/pre-norm matrices, the module mixer's three (`fillFinalMixer`'s second instance,
  no `block_inject_weight`), the one layer's 22 tensors (two hyper blocks, the nine
  attention/indexer tensors, router, shared expert + gate) and the 512 experts by position. The
  three dtypes are the checkpoint's: BF16 for everything but the experts, E4M3 codes + one BF16
  inverse scale per 128 x 128 block (`exec.DraftFp8Matrix`).
* The one layer's shapes are **identical to a main indexed-attention layer** (checked against
  `model.language_model.layers.3`: q_proj `[12288,2560]`, k/v `[512,2560]`, o_proj `[2560,6144]`,
  q_norm `[256]`, k_norm `[256]`, index_qk_proj `[640,2560]`, index layernorms `[128]`, both hyper
  blocks, router `[512,2560]`, shared `[640,2560]/[2560,640]`), so `attentionBlockLoaded` reads the
  plan's indexed-attention parameters unchanged. The record is a `LoadedLayer` with
  `index = exec.draft_layer_index` (`placement.layer_count`, the sentinel) — the plan's 48/12/36
  counts are untouched.
* `Model.draft_bindings.complete()` requires all 22 layer views, all seven dense/mixer views and
  all six bits of every expert (codes bit 1/2/4, scale bit 8/16/32); a partial module is a
  `BindError.MissingTensor`, not a zero view. `exec.Model.initLoaded` asserts the module is present
  **iff** `mtpEnabled() and stageIsLast(scope, layers)`, and `LoadedDraft.check(config)` pins every
  shape against the config.
* The draft's widened params (q_norm tiled 24x, k_norm 2x, index norms, shared gate logit) go into
  `draft_bindings.params`, freed in `release`; `widenParam`/`widenTiled` now delegate to
  `widenParamInto`/`widenTiledInto` so both parameter sets share one path.

**Gate**: `INFERNO_MTP_K=1` `mtp_verify` on the real four-rank checkpoint opens and binds rank 3's
module whole (22/22 layer views, 512/512 experts) and the k=1 round gate stays green (24 rounds,
ids and state digests equal to the control); at k=0 nothing is visited (`draftLoaded` returns null,
the assert holds) and the digest gate is unchanged.

**Seams for the draft pass (found, not yet wired)**: `elementwise.launchRmsnorm`
(`NormTensors{x, weight, out, out_bf16}`, `1 + w`) is the gemma rms for both
pre-norms (`pre_fc_norm_hidden`: one group over 10,240; `pre_fc_norm_embedding`: one
group over 2,560); `gemv.launchGemvBf16RowsF32` (bf16 weight, bf16 x rows, f32 y) is
the `fc_hidden` (4 rows of 2,560, shared weight) and `fc_embedding` (1 row) product;
`elementwise.launchHyperMixDecodeRows` with explicit `HyperTensors.input/mixed/injection`
pointers is the per-row mix for the draft's own 10,240/2,560/4 buffers (no refactor of
`launchHyperMixBf16` needed — its decode-form path already takes them from `tensors`);
`gemv.launchGemvFp8Blockwise(weight, scale_inv, x bf16, y bf16, n, k)` is the
`DraftFp8Matrix` expert projection. The draft pass still needs (a) a draft-side scratch
(hyper 10,240 f32, mixed 2,560 f32, injection 4 f32, sample row 2,560 bf16) beside
`state.hyper`, (b) `attentionBlockLoaded` over `state.draft` at the draft position with
explicit buffers instead of the target's `state.stream_in/hyper`, (c) the 10-of-512
router + combine for the FP8 experts, (d) the sample row written to `state.stream_bf16`
row 0 for the four-rank `forwardHeadBandSplit(tokens=1, window=1, gather=false)`.

**Not done yet**: the draft pass (`exec.Model` entry point), the band rendezvous, the loop wiring
and the measurement (items 3b, 4, 6). The draft pass's chain semantics, to be settled when it is
written: `MTP(h_t, a_t) -> a_{t+1}` with `h_t` the target's pre-mixer multi-stream
(`state.hyper`), and a chained step's `h_t` = the module's own pre-mixer multi-stream (`hyper`,
the same role), not the tiled `sample`.

## 6. Open risks

1. **Rank 3 loses 811 pool slabs at `INFERNO_MTP_K > 0`** for the whole draft module. That is the
   price of the tail-only placement; if the draft pass turns out to be head-dominated in this
   layout (the acceptance note's `C_draft` was 1.49 ms of head at 2.1 ms), the alternative worth
   pricing later is keeping the draft's 512 FP8 experts in the fetch pool (974 slabs) and only the
   dense 180 MB resident — the experts are 93 % of the module's bytes.
2. **The draft chain's position/rollback** is not designed here: the draft's KV is indexed by the
   draft's own positions (`State.draft`), so a rejected round must rewind it too — the target's
   `snapshot.zig` covers the target's state; the draft's KV needs either its own snapshot entry or a
   rewind of `State.draft`'s length (its rows are overwritten by the next accepted position).
3. **`mtp_verify`'s existing gate is unchanged** and still runs at k = 3; this milestone has not
   touched the verify path.
4. **Two GPU-test shards were failing during this lane's runs** (`kernels.gemm` timing gates and,
   once, the whole elementwise family) because **slot-15 and slot-19 were measuring on the same
   box**; those runs are not evidence and the gates above were re-run under `tools/gpu-lock.sh`.
   The lane stopped running device tests while the other lanes held the cards.

## 7. Step 3b + 4 + 6 — the draft pass, the loop and the measurement (2026-12-18)

### The pass (`exec.Model.draftStep`, `seedDraft`; `loaded.Model.draftStep` adds the band)

One teacher-forced draft step, `tokens == 1`, through the model's own kernels:
`gemma_rms(embed[a_t], pre_fc_norm_embedding)` → `fc_embedding` → `x_embed`;
`gemma_rms(h_t, pre_fc_norm_hidden)` → `fc_hidden` over the 4 streams →
`hyper = multi + tile(x_embed)`; the module's one indexed layer exactly as a
main indexed layer runs (`hyperMix` attn → `attentionBlockLoaded` over
`state.draft` at the draft position → `inject` → `hyperMix` mlp → router
(`moe_router_row_topk`) + shared expert + 10 of 512 E4M3-blockwise experts
(`gemv_fp8_blockwise_bf16`, gate/up → `moe_silu_mul` → down) + one combine →
`inject`); the module's own mixer → the bf16 sample row in `state.stream_bf16`
row 0. `loaded.Model.draftStep` then runs the four-rank rendezvous
(`forwardHeadBandSplit(1, 1, false)`) — one draft step is a collective command,
only the reduced id crosses to the host.

Three shared-code fixes the pass forced (all found by the gate, none silent):

1. **`denseF32RowPair` folds the value's bf16 staging row only for a Q8 pair.**
   `attentionBlockLoaded` asked for the fold whenever `!kv_fp16`; the E4M3 pair
   refuses one and the BF16 pair (the draft's k/v) takes the fallback two
   `denseF32Row` calls, so the ask is now `pair_folds_value_cast` (both weights
   `.q8` and `!kv_fp16`). The decoder path is unchanged (its k/v are Q8).
2. **`state.positions` is per forward.** The rotation reads its position from
   `state.positions` (the cos/sin grid is built once for the whole arena); the
   draft step uploads its own (`uploadPositions(1, position)`). Without it the
   gate matched only because the target's last forward happened to be at the
   same position; in a chain of `k + 1` draft steps it would be wrong.
3. **`norm_group_max = norm_columns_max` (16,384).** The module's
   `pre_fc_norm_hidden` is **one group over the 10,240-wide multi-stream**; the
   kernel's loop strides `group` by its threads and its reduction is over the
   threads, so no group length is special (the cap was 8,192 = one 2,560-dim
   vector).

### The loop (`engine::mtp::run_mtp_round`, `draft_prefill`) — option (b)

After each round the sequence holds `p + stood + 1`, the last accepted position
is `sequence.position() - 1`, and its hidden is `state.hyper` row `stood` with
token `rows[stood]` (`rows = [pending, drafts..]`): `seedDraft(stood,
position - 1)` puts the pair back in the module's `h` and the draft KV cursor at
that row. The chain is `k + 1` steps: step 0 is `MTP(h_m, a_m)` → the pending
token the round already holds (the bonus) and the module hidden; steps 1..k
chain that hidden with `pending, c_1, .., c_{k-1}` → the `k` drafts; then
`run_round([pending, drafts..])` unchanged. **The draft KV needs no
snapshot/restore**: every round restarts its chain at the last accepted
position and overwrites rows from there, and every row below it was written by
a chain whose tokens stood. `draft_prefill` fills the module's KV over the
prompt (`MTP(h_i, prompt[i])` for every prompt row, 16 steps, 0.02 s).

### The measurement (`host/tests/mtp_measure.rs`)

`INFERNO_MTP_K` = 0/1/2/3, `INFERNO_MTP_PROMPT` = A(16)/B, `INFERNO_MTP_WARM`
(default 32) unassisted-equivalent ids thrown away before the measured
`INFERNO_MTP_BURST` (64). Prompt A, warm 32 + burst 64, rank 3:

| arm | ids | wall | tok/s | 1-row step / verify | refills (median) | α̂ per draft index |
|---|---|---|---|---|---|---|
| k=0 | 64 | 2.44 s | 25.81 | 34.86 ms | — | — |
| k=1 | 65 | 2.40 s | 26.63 | 2 rows 56.21 ms | 9 (20.24 ms) | 0.757 [0.599, 0.866] |
| k=2 | 63 | 1.33 s | 46.61 | 3 rows 62.96 ms | 0 (—) | 1.000, 1.000 |
| k=3 | 63 | 2.29 s | 27.06 | 4 rows 68.55 ms | 21 (39.00 ms) | 1.000, 1.000, 0.000 |

Prompt B, same shape:

| arm | ids | wall | tok/s | 1-row step / verify | refills (median) | α̂ per draft index |
|---|---|---|---|---|---|---|
| k=0 | 64 | 5.63 s | 11.20 | 73.48 ms | — | — |
| k=1 | 63 | 5.67 s | 10.93 | 2 rows 128.19 ms | 13 (20.17 ms) | 0.658 [0.499, 0.788] |
| k=2 | 65 | 4.55 s | 14.06 | 3 rows 121.95 ms | 18 (29.31 ms) | 0.767, 0.500 |
| k=3 | 64 | 5.17 s | 12.18 | 4 rows 142.19 ms | 24 (29.08 ms) | 0.633, 0.533, 0.567 |

Draft step: **C_draft = 1.47 ms** median (module 0.85 ms on the tail + band
0.63 ms on every rank). Warm Δ_row inside a burst: A (62.96 − 34.86)/2 = 14.1 ms
a marginal row on a 3-row verify, B (121.95 − 73.48)/2 = 24.2 ms.

**Identity gate**: MTP-on greedy ids equal MTP-off id for id — prompt A and
prompt B, k = 1/2/3, first 90 ids of each 97..99-id stream (`cmp` clean).

**What the numbers say.** MTP pays only where α̂ is high: prompt A's burst sits
in a degenerate 3-cycle (`198, 248045, 248046`) where drafts 0 and 1 are always
right (k=2, +81 %), while on prompt B (normal text, α̂ 0.5-0.77) k=2 is +25 %
and k=3 +9 %, k=1 −2 %. Two costs hold it back: (i) a rejected round re-appends
the accepted rows (`verify(kept)`, 20 ms for 1 row, 29-39 ms for 3), and (ii)
the 1-row/2-row/3-row/4-row verify scales with rows in the cold-pool regime
(34.9 / 56.2 / 63.0 / 68.6 ms on A). The box's own run-to-run spread is large
(prompt A k=0 34.9 ms a step against prompt B k=0 73.5 ms), so the arms are
only comparable inside one sweep.

**α̂ caveat**: per-index α̂ is the marginal rate `drafts[i] == verified[i]` over
all rounds, not conditioned on the earlier drafts standing; where the target is
confident after a wrong token the two can coincide. On prompt A the third draft
is never right in the warm burst — the module itself (fp32 oracle included)
ranks `74455` above the actual next id `248046` there, so it is the module's
own miss and not a chaining defect.

**Not done**: a paired/interleaved arm ordering to cancel the box drift, and
the `k` sweep on a third prompt. The `C_step` → `C_draft` accounting is measured
but the break-even α̂ formula is not fitted into a report yet.

### Paired re-run (the box drifts; the first sweep's absolute walls are not stable)

Interleaved `k=0, k=2, k=0, k=2`, warm 32 + burst 64, rank 3:

| prompt | k=0 (tok/s) | k=2 (tok/s) | 1-row step | 3-row verify | ids/round | refills (of rounds) |
|---|---|---|---|---|---|---|
| B | 21.79, 23.94 | 19.25, 21.27 | 41.8, 37.5 ms | 84.9, 77.5 ms | 2.17 | 18 / 30 |
| A | 21.08, 34.84 | 44.89, 47.48 | 44.0, 27.1 ms | 63.0, 61.6 ms | 2.95 | 0 / 21 |

So on this box, in this layout: **prompt A's warm burst (the degenerate
`198, 248045, 248046` cycle, α̂ = 1.000 on drafts 0 and 1) is 1.3-2.1x faster
with k=2** (63 ms a round for 3 ids = 21 ms/id against 27-44 ms/id unassisted),
and **prompt B (normal text, α̂ 0.77 / 0.50) is ~11 % slower with k=2** (19.3 /
21.3 against 21.8 / 23.9 tok/s). The separator is the round's cost structure: a
`k + 1`-row verify costs ~1.9x a 1-row step (the extra rows route extra experts,
which the pool fetches), and a rejected round re-appends the accepted rows
(20-29 ms). Break-even needs α̂ high enough that the round emits ≥ ~2 ids and
rejections are rare.
