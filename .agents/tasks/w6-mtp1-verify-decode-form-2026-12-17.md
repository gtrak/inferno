# w6-mtp1 — MTP milestone 1: the verify path in decode form, and the rollback (I-058 items 1–4)

Lane W6-MTP1 (slot-20), 2026-12-17, base `d4d5aaa` (20.930 ms/token decode, W5 band lm_head).
**No default is flipped**: `INFERNO_MTP_K` is unset (0) and every decode-form gate then reads as
the one that shipped, byte for byte (§3). **The acceptance-1 identity gate and the acceptance-2
rollback gate both pass** at k = 1 and k = 3 on the real four-rank layer-split checkpoint.

---

## 0. Verdict, in one paragraph

A `k + 1`-row (2..5) verify forward now computes, row for row, the single-token step it stands in
for, and a rejected round rolls back to the no-speculation state as bytes. The verify runs the
decode **form** at every site that has a one-row form — Gated DeltaNet recurrence, router, shared
expert, attention, routed experts, and the hyper-connection mix — the banded head returns every
window row's argmax so all four ranks learn every verified id without a broadcast, and
`engine::mtp::run_round` is the whole round (snapshot → verify → `speculate::Round::accept` →
restore + re-append). **Five real defects were found and fixed on the way** (§4), the fifth being
the row-1 divergence the earlier report left as a finding: `gdn.launchDecodeRows` stepped the two
bf16 rows (`gate`, `out`) by the f32 row stride.

Wall (digests off, warm medians, rank 0, load 2.0–4.2): a 2-row verify is **50.2 ms**, a 5-row
**89.2 ms**, i.e. **~12.7 ms a marginal row** plus ~25 ms of the verify's own fixed cost, against
a **21.06 ms/token** warm decode step. In the gate's own cold-pool arms the verify is **0.39×** the
`k + 1` unassisted steps it replaces at k = 1, 3 and 4, and a wrong-draft round (verify + re-append)
is **0.59–0.75×**. Getting there cost one arm: `ew_hyper_mix_bf16` (the fused hyper mix, one block
per token) was **223.5 ms of a two-row verify's 276.9 ms device time**, which is now gone (§6).

---

## 1. What was built

| commit | what |
|---|---|
| `708e466` | `INFERNO_MTP_K` (0 default) read once at open (`exec.mtpKRequested` → `Model.mtp_rows_max`, `1` for k=0, else `k+1`); one predicate `Model.decodeForm(tokens)`; the gates: `recurrent_form = past > 0 and decodeForm(tokens)`, the three `denseF32Row` sites (`loadedRouter`, `loadedSharedExpert`'s down, `sharedGateUp`) as per-row loops, `attend`/`attendByBatch` a row at a time, `routedPrefillPath` `.gemv` inside the row bound, `routerRunsBf16` taking the row bound; `gdn.launchDecodeRows` |
| `02d9bf1` | banded **and** whole-head per-row argmax (`head_rows`, `head_row_argmax`), `loaded.zig`'s `verifySequence` + `captureSequenceSnapshot`/`restoreSequenceSnapshot`/`sequenceDigest` + the four C ABI exports (`zig build abi -Dabi-write=true`), `host/src/engine/mtp.rs::run_round`, `host/tests/mtp_verify.rs` |
| `739ec64` | `snapshot.zig` walks the state's **scope** and gates the PLE ring on `ple_open`; the restore point is reserved at sequence open; the verify gate reports walls beside a failure, and the peers get the tail's control ids |
| `2a47ef6` | **the row-1 fix**: `gdn.launchDecodeRows` steps `gate`/`out` by the bf16 row (`num_v_heads * v_head * 2`), not by the f32 `value_row` (§5) |
| `e15f4be` | `verifySequence` takes **1..=mtp_rows_max** rows; `run_round` re-appends through `verify` for every standing length, so the `replayed == emitted` check reads an id on all four ranks |
| `0cb16d2` | the hyper-connection mix takes the **decode split at decode-form rows** (`elementwise.launchHyperMixDecodeRows`, `mixedBf16Ready` is the decode form rather than one token) — 268.4 → 50.2 ms at two rows (§6) |

### The gates, where they are

| gate | before | now |
|---|---|---|
| GDN recurrence (`exec.zig` `forwardLayerWalk`) | `tokens == 1 and past > 0` | `past > 0 and self.decodeForm(tokens)`; the fused one-row prologue is `tokens == 1` only, and the recurrence is `gdn.launchDecodeRows` (one `gdn_decode` launch a row, at the row views a step passes: `query`/`key` `num_k_heads*k_head`, `value`/`gate`/`out` `num_v_heads*v_head`, `beta`/`decay` `num_v_heads`; `gate`/`out` in **bf16** elements) |
| router f32 (`loadedRouter`) | `if (tokens == 1) denseF32Row` | `if (self.decodeForm(tokens)) denseF32RowRows` — one `moe_dense_f32_gemm_row` a row |
| shared expert (`loadedSharedExpert` down, `sharedGateUp`) | `rows == 1` / `tokens == 1` | `decodeForm(rows)`: `denseF32RowRows` / a per-row `denseF32RowPair` |
| attention (`attend`) | `tokens > 1` → `attn_prefill_rows` MMA | short-circuited for the decode form; `attendByBatch` runs `attendRow` a row (the gather + `attn_prefill_row`/`_split` launch a single-token step makes) |
| routed experts (`routedPrefillPath`) | default `.fp4_two_term` for any `tokens > 1` | `.gemv` inside the row bound: `gemv_nvfp4_f32_split_rows`, documented bit-identical to one launch per row |
| hyper mix (`mixedBf16Ready`, `launchHyperMixBf16`) | `tokens == 1` → three-phase decode split, else fused one block per token | `decodeForm(tokens)` → `launchHyperMixDecodeRows`, one three-phase launch a row; a prefill chunk keeps the fused/tiled/GEMM forms |
| per-layer route upload | `tokens > 1` (kept, per I-058) | unchanged; the verify route-union window (`2dd17bb`) untouched |
| head argmax | last window row only | every window row when `head_row_argmax`, reduced across the four bands after **one** barrier; the generation path reads the same `head_pair` it always did |

`INFERNO_MTP_K=0` reads as `mtp_rows_max = 1`, so `decodeForm(tokens)` is `tokens <= 1` and every
gate above is the expression that shipped.

### The round (`host/src/engine/mtp.rs`)

`run_round(sequence, pending, drafts)`: snapshot → `sequence.verify([pending, drafts..])` →
`speculate::Round::accept` → if a draft did not stand, `restore` and re-append the rows that stood
through the same `verify` call (it takes one row too, and its ids are uniform on every rank — a
`step` report carries the argmax on the tail alone, which is why the re-append does not use it).
The re-append is the **unassisted** forward of the accepted rows, which is why the state after a
rejection is the no-speculation state at that position: the Gated DeltaNet state is a recurrence
updated in place after the `k + 1`-row verify and cannot be inverted to the `drafted + 1`-row
state. A round where every draft stood pays no re-append, and the two forwards are compared id for
id (`RoundError::ReplayDisagreement`). The snapshot is `model/snapshot.zig`'s copy/restore — not a
second path.

---

## 2. The equivalence + rollback gate (`host/tests/mtp_verify.rs`)

Four ranks, layer split (the measured deployment), the decode scenario's 16-id prompt. Three arms,
each rank walking the same procedure so the split's own gates and the head barrier line up:

* **control** — unassisted single-token steps; the tail's ids are broadcast to the peers (only the
  tail's `step` report carries the argmax); the recurrent-state digest `D[p]` at each position.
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

**Result: PASSES**, on the committed tree (`0cb16d2`), all four ranks:

| arm | control positions | rounds checked | ids | state digests |
|---|---|---|---|---|
| k = 1, `INFERNO_MTP_VERIFY_STEPS=16` | 17 | 23 (8 teacher-forced + 15 wrong-draft) | the control's | equal at every position |
| k = 3, `INFERNO_MTP_VERIFY_STEPS=24` | 25 | 13 (6 + 7) | the control's | equal at every position |

The first nine ids on all four ranks are the recorded chain
`279, 2614, 10895, 11, 321, 3019, 25522, 1518, 4237`, and the 64-step decode ids at k = 0 (§3)
reproduce it.

---

## 3. What is byte-identical, and the evidence

Measured on the final tree (`0cb16d2`), k = 0 (`INFERNO_MTP_K` unset):

* **row digest**: `cargo test --release --test real_determinism` (`INFERNO_DET_CONTEXT=16384
  INFERNO_DET_RUNS=2`): `ROW-DIGEST 0fbd2d6b82aea526` ×2, **0 of 248,320 logits differ**,
  device top-1 `279`. 185.6 s (the two forwards 56.9 s and 44.5 s).
* **64-step decode ids** (`perfbench --scenario decode --dense-mode layer-split --context 4096
  --steps 64 --samples 6 --warmup 1`, `INFERNO_DECODE_IDS=1`): the recorded chain
  `279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,198,248045,846,…` in every one of
  the 7 passes (the 65th id is the unconsumed final step's, per the ledger's note). Median
  **1,347.994 ms = 21.06 ms/token** (baseline 20.930, +0.6 %), 0.0 cold fetches/token,
  3.6 ms/token MoE lap. Load average 1.35–2.18.
* `tools/lane-gate.sh` fast: **passed** (`cargo fmt --check`, `clippy -D warnings`,
  `cargo build --release`).

---

## 4. Five defects found and fixed on the way (all real, all fixed here)

1. **`snapshot.zig` assumed one rank holds the whole model.** `entryCount`/`init`/`verify`/
   `liveBuffers` walked `plan.layer_count` (48) and asserted `state.layer_count == plan.layer_count`;
   a layer split's state holds 14/12/10/12 layers, so the first
   `inferno_model_sequence_digest_loaded` aborted in ReleaseSafe as `reached unreachable code`. Now
   an `ownedLayers` helper walks the state's **scope**.
2. **`snapshot.zig` assumed every rank opens a PLE block.** Only the PLE-owning rank (rank 0 here,
   layer 1) opens one, so the PLE conv ring and the n-gram `id_stream` do not exist on the other
   three: reading them was uninitialised memory (`OutOfMemory` on ranks 1–3). Both are now gated on
   `exec.Model.ple_open`.
3. **The restore point's shadows found the card full.** The expert tier sizes its pool to every
   free byte beside the arena at open, so a `guards.allocate` at *capture* time returns
   `driver_out_of_memory` on the first snapshot. A speculative deployment now takes its reserve
   point at sequence open, **before** the prompt's forward opens the tier, and the pool asks for
   what is left: ~40 MB a rank = ~15 slabs a rank at 4,096 (measured: rank 0's pool 4,813 → 4,736
   with `INFERNO_MTP_K=3`), paid only when `INFERNO_MTP_K` is set.
4. **`gdn.launchDecodeRows` stepped the bf16 rows by the f32 stride** — the row-1 divergence; §5.
5. **The `kept.len() == 1` re-append compared two different argmax conventions.** `step`'s
   `next_token` is the tail rank's alone (`loaded.zig`'s `rankOwnsTail`), so at k = 1 the replay
   check read `0` against `2614` on ranks 0–2. `verifySequence` now takes `1..=mtp_rows_max` rows
   and the re-append always uses it: at one row the forward is the step's (same decode form,
   `head_row_argmax` false → one argmax row), and the ids come from the banded head's per-row
   reduce, which every rank holds. **This widens the verify row bound by one** (2..5 → 1..5), so
   the k = 1 replay path is exercised rather than vacuous.

---

## 5. The row-1 divergence: how it was found, and what it was

Rows 1..3 of a verify argmaxed ids the unassisted stream does not produce, identically on all four
ranks, while row 0 agreed (k = 3: `[2614, 4884, 13, 204113]` against `[2614, 10895, 11, 321]`).

**The instrument was a per-row phase digest.** `INFERNO_MTP_TRACE=1` gated a temporary
`Model.traceRows(phase, layer, tokens, buffer, row_stride, first, len)`: it synchronised, downloaded
the first `tokens * row_stride` bytes of a phase buffer and printed one FNV hash per row
(`mtp trace rank R phase layer L rows N row r digest`). One 45 s gate run produced 46,576 lines:
a 2-row verify plus two unassisted 1-row steps, comparable phase by phase and layer by layer.

**Three lessons, in order:**

1. *Hash only what the phase wrote.* `gdn_stage_bf16` is a 2,560-wide staging row that the gate
   projection fills 96 wide. Hashing the whole row compared **stale tail bytes** and read as a
   divergence at `gdn_gates` that was not one. The two halves (`a` at 0, `b` at `heads`) have to be
   hashed separately, because an uncombined load leaves the second half stale.
2. *The right phase is the output, not the input.* With the gate halves clean, every GDN input row
   matched (`gdn_conv_in`, `gdn_gate`, `gdn_gate_a/b`, `gdn_conv_out`, `gdn_query`, `gdn_value`,
   `gdn_beta`, `gdn_decay`) and only `gdn_core` differed — the recurrence's own output.
3. *The state settled it.* Hashing the whole recurrent cache after the forward showed the verify's
   state after 2 rows **equalling the state two unassisted steps leave** (`f69f6d10ca0dc7b7`). So
   `q`/`k`/`v`/`beta`/`decay` row offsets were right and the **output** write was wrong:
   `gdn.launchDecodeRows` passed `.gate` and `.out` at `at * value_row`, `value_row` being the f32
   row (`* 4`), where both are the kernel's only **bf16** rows (`* 2`). Row 1 read its gate at
   twice the offset and wrote its output past the buffer.

With the stride fixed, every traced phase of a 2-row verify matches two unassisted steps at row 1,
on all four ranks.

**Kept:** nothing — the trace was a temporary instrument and is not in the tree. A lane that needs
it again re-adds `traceRows` in one edit; the phase list above is the order to walk.

---

## 6. Δ_row — reached

`INFERNO_MTP_VERIFY_DIGEST=0`, `INFERNO_GUARD_BANDS=0`, 24–40 control steps so each arm has 8 or
more rounds, median over rounds, rank 0 (the three other ranks agree to ±1 ms on the verify):

| k | rows | verify ms | before §6's fix | refill ms (1 row) | control step ms | `(k+1)` steps ms | verify / steps |
|---|---|---|---|---|---|---|---|
| 1 | 2 | **50.2** | 268.4 | 21.1 | 63.9 | 127.7 | 0.39× |
| 2 | 3 | **64.1** | 278.7 | 50.5 | 64.7 | 194.2 | 0.33× |
| 3 | 4 | **76.9** | 288.3 | 64.1 | 48.9 | 195.5 | 0.39× |
| 4 | 5 | **89.2** | 297.7 | 76.5 | 45.8 | 229.0 | 0.39× |

* **The marginal row is ~12.7 ms** (13.9, 12.8, 12.3 across k) and the verify's own fixed cost is
  ~25 ms. The design doc's projection for a k = 1 row was 2.4 ms, so **the marginal row is 5×
  the projection** — the remaining per-row work is the row-batched GEMVs and the per-row launches
  (`gemv_nvfp4_f32_split_rows` 2,409 launches / 26.5 ms and `gemv_q8_rows_f32x` 708 / 9.0 ms in a
  two-row forward), not a term that can be deleted here.
* **A wrong-draft round** (verify + re-append) costs 78.2 / 128.3 / 146.7 / 170.9 ms at k = 1..4,
  **0.61× / 0.66× / 0.75× / 0.75×** of the `k + 1` unassisted steps of the same run.
* **Read the control step honestly.** Those control medians (45.8–64.7 ms) are a **cold-pool**
  number: the control arm walks 24–40 steps from the arm's own 16-token prefill, so its early
  steps pay cold fetches. The warm step is **21.06 ms/token** (§3), and the gate's own 1-row
  re-append verify measures **21.0 ms** — that is the number a `Δ_row = C_verify(k+1) − (k+1)·C_step`
  should be read against: `+8 ms` at k = 1, `−7.5 ms` at k = 3, `−16 ms` at k = 4 against warm
  steps. The verify's *proportional* win is largest when the pool would otherwise be refilled every
  step, which is what the cold arms show.

**The 268.4 ms that was there first** (`INFERNO_KERNEL_AUDIT=1`,
`INFERNO_KERNEL_AUDIT_TOKENS=2`, one two-row forward, 282.9 ms wall, 100 % launch coverage):

```
ew_hyper_mix_bf16               97 launches   223.5091 ms   2.3042 ms each   80.73 %
gemv_nvfp4_f32_split_rows     2409 launches    26.4527 ms   0.0110 ms each    9.55 %
gemv_q8_rows_f32x              708 launches     8.9568 ms   0.0127 ms each    3.24 %
gemv_q8_rows                   108 launches     6.5766 ms   0.0609 ms each    2.38 %
```

`ew_hyper_mix_bf16` is the **fused** hyper mix: one block per token, each streaming the layer's two
6.55 MB mix matrices through a single SM (~5.7 GB/s). `mixedBf16Ready` asked for the three-phase
**decode split** only at `tokens == 1`, so every verify row pair took the fused form.
`elementwise.launchHyperMixDecodeRows` runs the split once per row at the row views the fused
kernel's own indexing names, and `mixedBf16Ready` is now the decode **form** — the 2.30 ms a launch
is gone and the 2-row verify is 50.2 ms. Bit-identity is the gate's: the ids and the state digests
match with the split at 2..5 rows.

**`INFERNO_LAYER_COST=1` on the same arm** (laps only, tokens = 2 vs tokens = 1): the verify's 14
rank-0 layers read `layer_ms 77.7` of which `route readback 72.6` (`moe work 2.6`, `attn 1.8`,
`rest 0.7`), `unattributed 190.9`; the 1-row re-append reads `layer_ms 5.9` (`route readback 3.8`)
and `unattributed 14.9`. The per-layer `route_ms` (a synchronous D2H that waits for the queue) is a
**symptom** of the device work in front of it, not a term: it fell with the hyper fix.

---

## 7. What the next lane (draft module bind + draft forward) inherits

* **The verify is a call, and it is green**: `Sequence::verify(ids)` → one forward, `1..=k+1` ids,
  every rank learns them; `engine::mtp::run_round(sequence, pending, drafts)` → the emitted ids, the
  verify and refill walls, and the rollback. It needs only `drafts`.
* **The rollback is proven as bytes**: after a rejection `state_digest` equals the control's at the
  same position, at k = 1 (where only `pending` stands, so the re-append is a single row) and at
  k = 3 (where 3 rows are re-appended in one verify).
* **The row bound is `mtp_rows_max`** (1 at k = 0, `k + 1` otherwise) and `verifySequence` refuses
  a count above it by code. A draft module that wants k = 4 sets `INFERNO_MTP_K=4`.
* **The remaining wall is the marginal row (~12.7 ms)**, whose terms are the row-batched GEMV
  launches (`gemv_nvfp4_f32_split_rows` 2,409 launches a two-row forward) and the `k + 1`
  per-row launches of everything that has no rows form (attention rows, GDN rows, the hyper split).
  A rows form for the routed experts' GEMV or one hyper launch over all `k + 1` rows is the next
  swing, priced as `(k + 1) · 12.7 ms` against the round.
* **`INFERNO_MTP_K`** is read by the core at model open; `host/build.rs`'s scan registers it, so
  the server's config layer accepts it without a hand-maintained entry.
* **The gate runs in ~50 s** with the checkpoint in page cache, at any k: it is cheap enough to be
  the identity check on every MTP commit.

---

## 8. Open risks

1. **The reserve point costs ~15 pool slabs a rank** when MTP is on (~40 MB at 4,096, paid only
   when `INFERNO_MTP_K` is set). Accepted here as the arm default; folding the restore point into
   the plan's state terms is still the clean fix (I-058 scope item 2's own advice for the draft
   module's KV).
2. **The per-layer route upload at `tokens > 1`** (`exec.zig`'s `moe_route` copy) stays on the
   path per I-058 and is ~5 µs a layer (measured in the copy-site table) — not a term.
3. **The verify's cold-fetch wall**: in a cold pool the verify pulls the route union of `k + 1`
   rows (`U(2) = 17` extra experts a layer at k = 1); the union window is what makes the verify
   cheaper than `k + 1` steps there (0.39×), so it is not a cost to remove.
4. **Δ_row is measured in the gate's regime, not a 64-step warm burst.** The warm step is the
   21.06 ms/token of §3 and the gate's 1-row re-append (21.0 ms), but the `k + 1`-row verify has
   not been measured inside a long warm decode burst — there the pool is warm for every forward and
   the ratio will be closer to the marginal row (~12.7 ms a row against 21 ms) than the 0.39× the
   cold arms show.
5. `forwardHeadBandSplit` downloads `window` band pairs instead of one (k launches + 2k small
   copies + one barrier, ~0.4 ms a row at 3 rows in the audit's shadow) — inside the marginal row,
   not a term yet; one buffer of `window` pairs is the fix if it ever is.
6. **The k = 1 wrong-draft round's re-append is a one-row `verify`,** not a `step`. That is
   deliberate (§4.5) and is what makes the replay check uniform across ranks; a future change that
   gives `StepReport` an argmax on every rank should collapse the two paths again.
