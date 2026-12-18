# w6-mtp1 — MTP milestone 1: the verify path in decode form, and the rollback (I-058 items 1–4)

Lane W6-MTP1 (slot-20), 2026-12-17, base `d4d5aaa` (20.930 ms/token decode, W5 band lm_head).
**No default is flipped**: `INFERNO_MTP_K` is unset (0) and every decode-form gate then reads as
the one that shipped. **The equivalence gate does not pass yet** — the finding is §5, and it is the
next lane's first job.

---

## 0. Verdict, in one paragraph

The verify plumbing is **in and reachable**: a `k + 1`-row (2..5) forward of the real checkpoint
runs the decode form at the four places I-058 names — the Gated DeltaNet recurrence applies
`gdn_decode` a row at a time, the router and the shared expert take the one-row kernels a row, and
attention runs `attendRow` a row instead of the `attn_prefill_rows` MMA tile — the routed experts
take the row-batched GEMV instead of the fp4 prefill MMA, and the banded head now returns **every
window row's argmax**, so all four ranks learn every verified id without a broadcast. A sequence
verify ABI plus a snapshot/restore/digest pair over `model/snapshot.zig` give the round its
rollback, and `engine::mtp::run_round` is the whole round over `speculate::Round::accept`.
**Three real defects were found and fixed on the way** (§4): `snapshot.zig` assumed one rank holds
all 48 layers and that every rank opens a PLE block, and the restore point's shadows found the card
full once the expert tier had sized its pool.

**The identity gate fails at row 1.** A 4-row verify of `[279, 2614, 10895, 11]` argmaxes
`[2614, 4884, 13, 204113]` where the unassisted stream's next ids are `[2614, 10895, 11, 321]`:
row 0 agrees, rows 1..3 do not (same at k = 1, so it is not a row-count threshold). So the decode
form is **one or more kernel forms short** of the single-token step's arithmetic; the named gates
are necessary and not yet sufficient. The rollback gate could not be reached behind it, and Δ_row
is therefore **not reached** as a warm number (§6).

---

## 1. What was built

| commit | what |
|---|---|
| `708e466` | `INFERNO_MTP_K` (0 default) read once at open (`exec.mtpKRequested` → `Model.mtp_rows_max`, `1` for k=0, else `k+1`); one predicate `Model.decodeForm(tokens)`; the gates: `recurrent_form = past > 0 and decodeForm(tokens)`, the three `denseF32Row` sites (`loadedRouter`, `loadedSharedExpert`'s down, `sharedGateUp`) as per-row loops, `attend`/`attendByBatch` a row at a time, `routedPrefillPath` `.gemv` inside the row bound, `routerRunsBf16` taking the row bound; `gdn.launchDecodeRows` |
| `02d9bf1` | banded **and** whole-head per-row argmax (`head_rows`, `head_row_argmax`), `loaded.zig`'s `verifySequence` + `captureSequenceSnapshot`/`restoreSequenceSnapshot`/`sequenceDigest` + the four C ABI exports (`zig build abi -Dabi-write=true`), `host/src/engine/mtp.rs::run_round`, `host/tests/mtp_verify.rs` |
| this commit | `snapshot.zig` walks the state's **scope** and gates the PLE ring on `ple_open`; the restore point is reserved at sequence open; the verify gate reports walls beside a failure |

### The gates, where they are

| gate | before | now |
|---|---|---|
| GDN recurrence (`exec.zig` `forwardLayerWalk`) | `tokens == 1 and past > 0` | `past > 0 and self.decodeForm(tokens)`; the fused one-row prologue is `tokens == 1` only, and the recurrence is `gdn.launchDecodeRows` (one `gdn_decode` launch a row, at the row views a step passes: `query`/`key` `num_k_heads*k_head`, `value`/`gate`/`out` `num_v_heads*v_head`, `beta`/`decay` `num_v_heads`) |
| router f32 (`loadedRouter`) | `if (tokens == 1) denseF32Row` | `if (self.decodeForm(tokens)) denseF32RowRows` — one `moe_dense_f32_gemm_row` a row |
| shared expert (`loadedSharedExpert` down, `sharedGateUp`) | `rows == 1` / `tokens == 1` | `decodeForm(rows)`: `denseF32RowRows` / a per-row `denseF32RowPair` |
| attention (`attend`) | `tokens > 1` → `attn_prefill_rows` MMA | short-circuited for the decode form; `attendByBatch` runs `attendRow` a row (the gather + `attn_prefill_row`/`_split` launch a single-token step makes) |
| routed experts (`routedPrefillPath`) | default `.fp4_two_term` for any `tokens > 1` | `.gemv` inside the row bound: `gemv_nvfp4_f32_split_rows`, documented bit-identical to one launch per row, against the grouped decode launch which is documented bit-identical to the same launches |
| per-layer route upload | `tokens > 1` (kept, per I-058) | unchanged; the verify route-union window (`2dd17bb`) untouched |
| head argmax | last window row only | every window row when `head_row_argmax`, reduced across the four bands after **one** barrier; the generation path reads the same `head_pair` it always did |

`INFERNO_MTP_K=0` reads as `mtp_rows_max = 1`, so `decodeForm(tokens)` is `tokens <= 1` and every
gate above is the expression that shipped.

### The round (`host/src/engine/mtp.rs`)

`run_round(sequence, pending, drafts)`: snapshot → `sequence.verify([pending, drafts..])` →
`speculate::Round::accept` → if a draft did not stand, `restore` and re-append the rows that stood
(one `step` when only `pending` stood, else a `verify` of those rows). The re-append is the
**unassisted** forward of the accepted rows, which is why the state after a rejection is the
no-speculation state at that position: the Gated DeltaNet state is a recurrence updated in place
after the `k + 1`-row verify and cannot be inverted to the `drafted + 1`-row state. A round where
every draft stood pays no re-append. The snapshot is `model/snapshot.zig`'s copy/restore — not a
second path.

---

## 2. The equivalence + rollback gate (`host/tests/mtp_verify.rs`)

Four ranks, layer split (the measured deployment), the decode scenario's 16-id prompt. Three arms,
each rank walking the same procedure so the split's own gates and the head barrier line up:

* **control** — unassisted single-token steps; the tail's ids are broadcast to the peers (only the
  tail's `step` report carries the argmax — an interior rank that fed itself its own 0 corrupted the
  tail's chain, which is why the channel is there); the recurrent-state digest `D[p]` at each
  position.
* **teacher-forced** — drafts are the control's own next `k` ids, so every draft must stand.
* **one wrong draft** — the last draft of every round is replaced by an id that cannot stand, so the
  round rejects exactly one row and takes the restore + re-append path.

Each round asserts (1) the emitted ids equal the control's next ids and (2) `state_digest` equals
`D[position]`.

```
INFERNO_SHARD_LOAD=1 INFERNO_MTP_K=3 INFERNO_MODEL_DIR=… \
  cargo test --release --test mtp_verify -- --nocapture          # the gate, digests on
  INFERNO_MTP_VERIFY_DIGEST=0 … same                             # the wall arm
```

**Result: FAILS at row 1** (§5). The control arm is right: its 9 ids
`279, 2614, 10895, 11, 321, 3019, 25522, 1518, 4237` are the recorded chain, and the 64-step
decode ids at k=0 (below) reproduce it.

---

## 3. What is byte-identical, and the evidence

* **row digest**: `cargo test --release --test real_determinism` (`INFERNO_DET_CONTEXT=16384
  INFERNO_DET_RUNS=2`): `ROW-DIGEST 0fbd2d6b82aea526` ×2, **0 of 248,320 logits differ**,
  device top-1 `279`. 195.2 s.
* **64-step decode ids** at k=0 (`perfbench --scenario decode --dense-mode layer-split --context
  4096 --steps 64 --samples 6 --warmup 1`, `INFERNO_DECODE_IDS=1`): the recorded chain
  `279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,198,248045,846,…` for ids 0..63
  (the 65th is the unconsumed final step's id, per the ledger's note). 1,354.6 ms median =
  **21.17 ms/token** (baseline 20.930, +1.1 %, inside the box's spread).
* **the one-token path is untouched by the switch**: the same 8-step burst with
  `INFERNO_MTP_K=3` emits the same 9 ids, and 64 steps at k=3 also reproduce ids 0..63.
* `tools/lane-gate.sh` (fast): **passed**.

---

## 4. Three defects found and fixed on the way (all real, all fixed here)

1. **`snapshot.zig` assumed one rank holds the whole model.** `entryCount`/`init`/`verify`/
   `liveBuffers` walked `plan.layer_count` (48) and asserted
   `state.layer_count == plan.layer_count`; a layer split's state holds 14/12/10/12 layers, so the
   first `inferno_model_sequence_digest_loaded` aborted in ReleaseSafe as
   `reached unreachable code`. Now a `ownedLayers` helper walks the state's **scope**, which is
   every layer on the tiny fixture and this rank's range on a split — the four ranks each shadow
   their own layers.
2. **`snapshot.zig` assumed every rank opens a PLE block.** Only the PLE-owning rank (rank 0 here,
   layer 1) opens one, so the PLE conv ring and the n-gram `id_stream` do not exist on the other
   three: reading `ple_block.buffers.conv_state` there was uninitialised memory and the digest's
   allocation failed (`OutOfMemory` on ranks 1–3). Both the ring and the stream are now gated on
   `exec.Model.ple_open`.
3. **The restore point's shadows found the card full.** The expert tier sizes its pool to every
   free byte beside the arena at open, so a `guards.allocate` at *capture* time returns
   `driver_out_of_memory` on the first snapshot. A speculative deployment now takes its reserve
   point at sequence open, **before** the prompt's forward opens the tier, and the pool asks for
   what is left: ~40 MB a rank = ~15 slabs a rank at 4,096 (measured: rank 0's pool 4,813 → 4,736
   with `INFERNO_MTP_K=3`), paid only when `INFERNO_MTP_K` is set. **This is a placement
   consequence the operator should confirm** — the alternative (shadows at capture time) does not
   fit.

---

## 5. The finding: the decode form is one or more kernel forms short of the step

k = 3, prompt 16 ids, control chain `279, 2614, 10895, 11, 321, 3019, 25522, 1518, 4237`:

| verify rows | the verify argmaxed | the unassisted next ids | agree |
|---|---|---|---|
| `[279, 2614, 10895, 11]` | `2614, 4884, 13, 204113` | `2614, 10895, 11, 321` | **row 0 only** |
| `[279, 2614]` (k = 1) | `2614, 4884` | `2614, 10895` | **row 0 only** |

So the divergence is **not** a row-count threshold and **not** an off-by-one in the argmax: row 0
of a batched forward is the single-token step's row, and row 1 is not. It reproduces on all four
ranks identically (the ranks agree on every verified id, which is what the head's per-row reduce
buys).

**What is ruled out.** The row offsets of the per-row GDN launches (`model_gdn_prepare` divines
them: `query`/`key` `k_heads*k_head`, `value`/`gate`/`out` `v_heads*v_head`; `model_gdn_decay`
`heads`), the positions (`uploadPositions` writes `past + index`), the head's per-row argmax
(row 0 is right, and the k = 1 arm fails the same way), and the attention path — `attendRow` is the
single-token path itself, and at `past` 16 the indexer selects every visible position, so the key
set is the row's own.

**What is left, in the order I would look.** Every kernel that takes a *rows* form at `tokens > 1`
and a one-row form at `tokens == 1`, where the two are documented as "the same arithmetic" but not
as bit-identical **to each other**:

1. the dense projections — `projectBlock`/`projectRows` (q8, e4m3, bf16) and `denseFp8F32x`/
   `denseQ8F32x`, which serve `k`/`v`/`q`/`o`/`out_proj`/GDN `in_proj`/`out_proj`. At `tokens == 1`
   the q8 `q_proj` takes `launchGemvQ8QSplitF32x` (one launch, interleaved head blocks) and `k`/`v`
   take `denseF32RowPair`; at 2..5 rows the same matrices go through the row-batched or MMA-tile
   forms (`q8_rows_mma32_headgroup_batched_f32x` is a **tensor-core** tile);
2. the indexer's `project`/`normQueries`/`appendKeys`/`poolBlocks`/`scoreBlocks` at `rows = 2..5`
   (`indexer_row_chunk` splits by rows);
3. the elementwise rows forms — RMSNorm, `moe_convert_f32_rows`, `sigmoid_mul`, the hyper block's
   fused form (documented bit-identical to the decode split, so lowest suspicion).

The gate is the instrument: each candidate gated per row, re-run in 45 s (the checkpoint stays in
page cache), until rows 1..3 agree.

---

## 6. Δ_row — not reached

A warm `Δ_row = C_verify(k+1) − C_step` needs a round that completes; the gate fails on the first
one. What the arms did measure is **cold** and must not be quoted as Δ_row. At k = 1, 2 rows took
**607 ms** against **115 ms** for one unassisted step in the same arm (5.3× the step); a second
run of the same tree measured 367 ms and 70–85 ms (4.3×). Both are dominated by the pool state the
arm's own 16-token prefill leaves behind — the tier's lines say the prefill moves 2.85 GB at rank
0, and at k = 1 the verify's 17 experts a layer come off disk, not out of the pool (the 2-row
forward's 31 host-blocked copies waited 63 ms against the step's 8–11 ms). The absolute numbers
also move 3× between runs on this box with the page cache, so neither the step (70–115 ms against
the 20.930 ms warm baseline) nor the verify is a comparable wall here. **A warm Δ_row needs the
identity gate green first**, so that several rounds run into a warm pool and the burst is measured
the way the decode campaign measures one (`--samples 6 --warmup 1`); the wall arm is already in the
test (`INFERNO_MTP_VERIFY_DIGEST=0`).

The design doc's projection for the delta at k = 1 is 0.05 ms (attention row) + 1.7 ms (the 7 extra
experts' GEMVs) + 0.6 ms (0.93 GB of VRAM reads) ≈ **2.4 ms**; that is the number this gate has to
be able to reproduce and cannot yet.

## 7. What the next lane (draft module bind + draft forward) inherits

* **The verify is a function it can call**: `Sequence::verify(ids)` → one forward, `k + 1` ids,
  every rank learns them; `engine::mtp::run_round(sequence, pending, drafts)` → the emitted ids and
  the rollback. It needs only `drafts`.
* **Do not build the draft pass on a red identity gate.** The first job of the next lane is §5:
  gate the remaining rows-form kernels per row until the teacher-forced and wrong-draft arms both
  reproduce the control's ids *and* its state digest. Only then does a draft id matter.
* **The rollback is in place and unproven**: `Snapshot`'s scope fix and the reserve are in;
  `run_round`'s restore + re-append is written; the digest comparison is the instrument. It has
  never run past row 0 because the round rejects there.
* **The row bound is `mtp_rows_max`** (1 at k = 0, `k + 1` otherwise) and `verifySequence` refuses
  a count above it by code. A draft module that wants k = 4 sets `INFERNO_MTP_K=4`.
* `INFERNO_MTP_K` is read by the core at model open; `host/build.rs`'s scan registers it, so the
  server's config layer accepts it without a hand-maintained entry.

---

## 8. Open risks

1. **The identity gate is red** — the whole point of the milestone. Priced as §5.
2. **The reserve point costs ~15 pool slabs a rank** when MTP is on. An operator decision: accept,
   or fold the restore point into the plan's state terms (I-058 scope item 2's own advice for the
   draft module's KV).
3. **The per-layer route upload at `tokens > 1`** (`exec.zig`'s `moe_route` copy) stays on the
   path per I-058 and is ~5 µs a layer (measured in the copy-site table) — not a term.
4. **The verify's cold-fetch wall at 2..5 rows** is dominated by the extra distinct experts; that
   is the `U(2) = 17` the acceptance note measured, and it is the reason `Δ_row` will be larger
   than the design doc's 2.4 ms in any arm whose pool is cold.
5. `forwardHeadBandSplit` now downloads `window` band pairs instead of one (k launches + 2k copies
   + one barrier). At k = 3 that is 4 launches and 8 small copies a forward — priced only when the
   gate runs; if it shows up in Δ_row, one buffer of `window` pairs replaces the loop.
