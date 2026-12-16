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

## (C) the Q8 decode `q_proj` is one launch now — 38.53 → 33.29 ms/token

Lane L1 follow-up, 2026-12-16, slot-16 on `0ddc417` + `98775c8`.

**The cause.** `exec.zig`'s `projectQHeads` has a one-launch split only in its
`.fp8` branch (`launchGemvFp8QSplitF32x`). The `.q8` branch's grouped arm is the
MM **staged plane**, which needs `tokens >= q8_mma_tokens = 64`, so a decode step
(tokens 1) fell through to the per-head loop: one `gemv_q8_rows_f32x` per
(head, half) = **48 launches of an 8-block grid** for one 12288x2560 `q_proj`
(`head_dim` is 256, not 128, so the blocks are 256 rows and the grid is 8 CTAs of
32 rows). The other three projections are 3 launches (k/v through
`denseF32RowPair`'s fallback, `o_proj` whole), hence the measured 51 a layer.

**The change.** `gemv_q8_qsplit_f32x`: `gemv_fp8_qsplit_f32x`'s grid, parity rule
and store over the int8 codes and per-block scales, and `gemv_q8_row_acc_f32x`'s
arithmetic unchanged, so a word is the per-head launch's word for the same row.
`launchGemvQ8QSplitF32x` is the launcher; `projectQHeads` takes it for
`tokens == 1` and nothing else moved.

**Measurement** (`--scenario decode --dense-mode layer-split --context 4096
--steps 64 --samples 6 --warmup 1`, 16-id prompt, whole-box lock, both arms
`outcome=reported` with the fingerprint held, 6 samples spread ±0.2 %):

| arm | burst median | ms/token | t/s | rank 0 | rank 1 | rank 2 | rank 3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| control (`0ddc417`, rebuilt) | 2,466.030 ms | 38.532 | 25.95 | 10.057 | 18.555 | 26.093 | 34.773 |
| `98775c8` | **2,130.277 ms** | **33.286** | **30.04** | 8.757 | 15.982 | 22.196 | **29.563** |

The control reproduces the recorded baseline (2,472.527 ms / 38.633) to 0.3 %.
Delta: **-5.246 ms/token (-13.6 %), +15.8 % t/s**; rank 3 34.773 → 29.563
(-5.21 ms), i.e. **-0.43 ms per indexed layer** over the 12 of them, against the
-0.46 ms the instrumented decomposition predicted from 697 → ~190 µs.

Digest: `ROW-DIGEST 58d29f013e3f87df` at 16,384 tokens / walk 2,048, both runs
of `INFERNO_DET_RUNS=2 cargo test --release --test real_determinism`, 0 of
248,320 logits differ. Gate: `tools/gpu-lock.sh timeout 600 tools/lane-gate.sh`
passed; `zig build test-gemm-gemv` passed including the new
`the interleaved-block int8 gemv is bit-identical to one launch per head and
half` (24x256x2560 and a padding shape, byte-for-byte).

**What is left in the same layer.** `indexer_project` still reads its 3.3 MB
bf16 `index_qk_proj` at 35 GB/s (94 µs/indexed layer ≈ 1.1 ms/token) and the
indexed layer is now ~0.93 ms against the GDN sibling's 0.63 ms at equal bytes -
the remaining 0.30 ms is that bf16 projection plus the per-head k/v fallback
(`denseF32RowPair` pairs `.fp8` only, so Q8 k and v are still 2 launches).

## (D) the Q8 k/v pair and the decode `indexer_project` — 33.286 -> 32.463 ms/token

Lane L1 follow-up, 2026-12-16, slot-18 on `af6ed3f`. Both items of §C's "what is
left", both **decode-only** (`tokens == 1` / `rows < index_row_tile` gated) and
both **bit-identical arithmetic**, so no KLD arm was spent.

### The two changes

1. **`gemv_q8_pair_f32x`** (`kernels/gemv.cu`) + `launchGemvQ8PairF32x`
   (`kernels/gemv.zig`) + the `.q8`/`.q8` arm of `denseF32RowPair`
   (`model/exec.zig`): the pair form `gemv_fp8_pair_f32x` already had, over the
   int8 codes and per-block scales. On the shipped Q8 checkpoint this makes the
   indexed layer's `k`/`v` **one launch instead of two** and the shared expert's
   `gate`/`up` one instead of two on **every** layer (both callers of
   `denseF32RowPair` are `tokens == 1`). Arithmetic is
   `gemv_q8_row_acc_f32x`'s unchanged; only the store's destination is the
   caller's. Gate: `the paired int8 f32x gemv is bit-identical to two
   single-matrix launches` (512x2560, 640x2560 and 200x128, byte-for-byte).
2. **`indexer_project` at decode** (`kernels/attention.cu`): four 16-byte octets'
   loads hoisted per trip (eight loads in flight per thread) instead of one
   4-byte pair load per trip, over the same ascending
   `total += a.x * b.x + a.y * b.y` sequence. The untiled path only; the tiled
   prefill form is untouched. Gate: `the decode indexer project is bit-identical
   to the tiled prefill form` (k 2560 and k 64, through the six-stage indexer).

### Measurement

`CUDA_VISIBLE_DEVICES=0,1,2,3 INFERNO_MODEL_DIR=… INFERNO_SHARD_LOAD=1
tools/gpu-lock.sh target/release/perfbench --scenario decode --dense-mode
layer-split --context 4096 --steps 64 --samples 6 --warmup 1`, 16-id prompt,
whole-box lock, `outcome reported`, fingerprint identity `b7b47aded044ab69`
held, 6 samples spread +-0.04 % (p10 2,077.113 / p90 2,079.297 ms), 0 cold
fetches/token on every timed sample.

| arm | burst median | ms/token | t/s | rank 0 | rank 1 | rank 2 | rank 3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| control (`98775c8`, recorded) | 2,130.277 ms | 33.286 | 30.04 | 8.757 | 15.982 | 22.196 | 29.563 |
| this change | **2,077.631 ms** | **32.463** | **30.81** | 8.52 | 15.55 | 21.59 | **28.74** |

Delta: **-52.65 ms over the 64-step burst = -0.823 ms/token (-2.5 %), +2.6 % t/s**. Per-stage
increments (the chain is the sum of four serial stages):

| stage | layers | before | after | delta |
|---|---:|---:|---:|---:|
| rank 0 | 14 | 8.757 | 8.52 | -0.24 |
| rank 1 | 12 | +7.225 | +7.03 | -0.20 |
| rank 2 | 10 | +6.214 | +6.04 | -0.17 |
| rank 3 | 12 | +7.367 | +7.15 | -0.22 |

**Control, stated honestly**: the control is the **recorded** arm (2,130.277 ms),
not a fresh one — the 60-min box expired during the after-arm. Between
`98775c8` and `af6ed3f` the only commit that touches the decode path is the MoE
pair (`4ac754e`, the prefill pair shape), and the night ledger re-recorded decode
at **30.04 t/s** on the merged tree (`a7ad410`), i.e. the recorded baseline is
this tree's decode baseline. A fresh control arm is owed before the wall is
quoted.

### The prediction did not stand, and the reason names the next lever

§C's decomposition priced this at **-2.2 ms/token** (`indexer_project` 94 us x 12
indexed layers = -1.0 ms, the two Q8 k/v launches ~200 us x 12 = -1.2 ms). The
measured change is **-0.82 ms/token, 2.7x smaller.** The decomposition was read
at 633 event-bracketed launches per step, and the note says so: the instrument
inflates both the wall and the device columns. Two specific corrections:

- **Two launches of a 16-block grid are not 48 launches of an 8-block grid.** The
  `q_proj` win (§C: 697 -> ~190 us) was 48 host-issued launches of one matrix;
  pairing k/v removes one of *two* launches over a 512-row grid, and the pair's
  grid is still 32 blocks reading both matrices' 2.6 MB. It pays the launch and
  the tail, not the bytes: ~-0.1 ms a layer, not -0.2.
- **`indexer_project`'s decode arm is MLP-starved, not load-width-starved.** The
  grid is `ceil(640/128) = 5` blocks, 640 threads; four hoisted octets put
  ~20 KB in flight against a weight the layer's own 118 MB of reads evict from
  L2 every step. Widening the load helps by ~2x at most, which is what it
  returned (~-0.15 ms a layer against the 94 us the instrument charged). The
  kernel's own doc already names the fix — **split the contraction across CTAs
  and reduce** (40 blocks instead of 5). That changes the summation order, so it
  is *not* bit-identical and needs a KLD number; the T=66 margin is 0.00107
  (`t66_l0_11`, 0.05461), so it is a quality-arm decision, not a free win.

### Gates

- `zig build test-gemm-gemv` passed, including the new paired int8 bit-identity
  test; `zig build test-attn-ew` passed, including the new
  `the decode indexer project is bit-identical to the tiled prefill form`.
- `tools/gpu-lock.sh timeout 600 tools/lane-gate.sh`: **passed** (fmt, core
  ReleaseSafe build, device-free shard, quad-rank group 89.0 s, cargo fmt /
  clippy / build).
- **Prefill digest `58d29f013e3f87df`: not re-run, unchanged by construction.**
  Every touched path is gated on `tokens == 1` (`denseF32RowPair`'s two callers)
  or `rows < index_row_tile = 16` (`indexer_project`); the determinism arm is a
  16,384-token walk-2,048 prefill, whose indexer rows are 256-row chunks
  (`indexer_row_chunk`) and therefore always the tiled kernel. The re-run is
  owed, not skipped by choice: the 60-min box did not leave time for
  `INFERNO_DET_RUNS=2 cargo test --release --test real_determinism`.

## (E) MTP wiring plan — where the rule, the verify and the rollback each plug in

Read against this tree (`af6ed3f` + the decode change of §D). Nothing here is a
shipped default; the pieces below are what has to exist before an acceptance
number means anything (`decode-mtp-2026-12-16.md` §4).

### 1. The rule already exists; the seam it plugs into does not

`host/src/engine/speculate.rs::Round::accept(drafts, verified, out)` is the
policy and its property test proves the assisted stream equals the greedy
stream id for id. Its input shape is `drafts[0..k]` plus `verified[0..k+1]`,
where `verified[i]` is the target's own argmax for the position after
`[pending, drafts[0..i]]`.

The decode loop that must call it is `host/src/engine/decode.rs::decode`, over
the `Stepper` trait (`fn step(&mut self) -> Result<Step, HandleError>`), whose
production impl is `handles.rs::Sequence::step` → `inferno_seq_step`
(`core/src/c_api.zig` → `model/handles.zig::stepSequence`). That ABI is
**one row in, one id out**; a round is `k + 1` rows in, `k + 1` argmax ids out.
So the first new piece is a **verify step**, not a change to `Round`:

    inferno_seq_verify(seq, drafts: *const u32, rows: u32,
                       out_tokens: *mut u32, out_stats: *mut f32, cap: u32) -> i32

- `rows` = `k`, the draft ids; the core prepends the sequence's pending id (the
  id the last step emitted, which is not yet in the KV/indexer state) and runs
  **one forward over `k + 1` rows**, returning that forward's per-row argmax.
  Nothing else moves: the pending id's own position is appended by row 0, which
  is exactly what `stepSequence` does for one row today.
- `decode.rs` grows a `RoundStepper` (a second trait impl or a second method on
  `Stepper`), which calls the verify ABI, builds
  `Round { drafts, verified }`, calls `.accept(&mut out)`, and yields
  `Accepted.emitted` ids to the loop one at a time so `StopSurface::check`
  stays the one place a stop is decided — an emitted id that hits EOS or the
  predicate must stop the loop mid-round, and the ids after it must not be
  emitted.

### 2. The prerequisite that gates the whole identity claim: decode-form at rows > 1

`exec.zig` gates the decode form on `tokens == 1` in 22 places
(`recurrent_form = tokens == 1 and past > 0`, the `k`/`v` pair, the shared
expert's `gate`/`up` pair, `projectQHeads`' one-launch split and the rest). A
`k + 1`-row verify therefore runs the *prefill* form of attention and GDN today, which is
not the unassisted rows and is up to 13 % slower on the replica path
(`mtp-feasibility.md` §6). Two ways, and this plan takes the first:

1. **Per-row decode form**: the verify forward keeps `tokens` as a *row count*
   and runs the decode kernels per row (`recurrent_form` becomes
   `past > 0 and tokens <= verify_rows_max`), so a verified row's arithmetic is
   the decode row's arithmetic word for word. This is what makes the gate in §4
   hold by construction rather than by luck on near-ties.
2. A `k + 1`-row decode-shaped kernel per family — rejected here: it changes the
   arithmetic of the verified rows, so the byte-identity gate would be empirical
   and would fail on the first near-tie.

Row 0..k share the weight read (that is the whole 1.3 GB-per-token-per-card
saving of a verify); only the token-dimension tile changes. §3's cost table is
priced at (2) today and would improve under (1).

### 3. The KV / GDN rollback: the snapshot is a *ring*, not a point

`core/src/model/snapshot.zig` (behind `handles.zig::captureSnapshot` /
`restoreSnapshot`) captures the **recurrent bytes**, the logical position and
the pending id. It does not capture KV or indexer rows, and it does not need to:
`restoreSnapshot`'s own doc states the contract — rows written past the
restored position stay in the arena, cannot be read while the length is
restored, and the ordinary append path overwrites them. That covers a **full
rejection** (restore to capture, emit `verified[0]`) exactly as the `Armed`
type in `handles.rs` already models it.

It does **not** cover a **partial acceptance**, which is the common case
(`drafted = j`, `emitted = j + 1`): the Gated DeltaNet state updates in place,
so the recurrent bytes after a `k + 1`-row forward are the state after *all*
`k + 1` rows, not after `j + 1`. `handles.rs` says this outright — a partial
keep is "a rewind followed by feeding the accepted ids again" — and re-feeding
them one at a time is `j + 1` extra forwards, i.e. the round's gain deleted.

So the round needs **one shadow per verified row**:

- `captureSnapshot` grows a row argument (or a `captureRows` that captures at
  each row's end) — `k + 1` shadows of the recurrent state instead of one.
  Cost: 113 MB per shadow per sequence, device-to-device inside each rank, so
  `k` extra copies of ~28 MB per rank ≈ 0.1 ms each at the measured copy rate —
  affordable against a 44-55 ms round, and it is the only thing that makes a
  partial keep O(1) instead of O(j) forwards.
- `restoreSnapshot(row)` then restores the shadow taken after row `j + 1` (the
  last emitted id's row): recurrent bytes, logical position and pending id all
  come from there. KV/indexer rows past that position are dropped by the
  position, per the existing contract.
- `Armed` in `handles.rs` becomes the round's proof with the row index on it:
  `Armed::accept(drafted)` keeps rows `0..=j` and drops the shadow behind them;
  `Armed::reject()` is `Armed::accept` with `j = 0`. The snapshot epoch check the
  core already carries stays the runtime guard on a stale shadow.

The one row that cannot be rolled back to is the capture point itself (the
state the round started from, which is the durable state); keeping shadow 0 as
the capture is what makes a full rejection the same code path as a partial one.

### 4. The draft head: rank 3 only, and it re-reads `lm_head` every draft

Per `decode-mtp-2026-12-16.md` §2 the MTP layer (2.698 GB, one layer, 128x128
block-scaled FP8 routed experts) is placed wholly on **rank 3** — the tail stage
already owns the final mixer, `lm_head` and the hidden state `h_t` the draft
consumes, so a draft pass needs no cross-rank hop and no residual exchange.
`weights/shard.zig` currently places experts by the contiguous 128-expert
shard; the MTP layer is a separate tensor set (`mtp.*`, 3,101 tensors) and has
to be loaded by the same `load.zig` path with a rank-3-only placement.
Cost per draft pass: one MTP layer (~0.73 ms) + `fc_hidden`/`fc_embedding` +
the mixer (~0.05 ms) + the shared `lm_head` GEMV (637 MB at the measured
roofline, ~1.5 ms) ≈ 2.5 ms, 73 % of it the head. `k` drafts are `k` sequential
passes because draft `i` consumes the embedding of draft `i - 1`.

No HF reference exists for the MTP layer, so its arithmetic is pinned against
an fp32 CPU oracle we write (`core/src/ref/`, the `mtp` block) before any
acceptance number is quoted.

### 5. The gates, in the order they can fail

1. **The verify forward is the unassisted rows**: a `k + 1`-row verify's argmax
   ids equal `k + 1` single-row `inferno_seq_step` calls' ids, id for id, on the
   same prompt. This is a device test on the ABI, no speculation involved — it
   is §2's per-row decode form being right, and it is the gate that catches the
   `tokens == 1` gating before `Round::accept` is ever asked.
2. **Byte-identical tokens** (`decode-mtp-2026-12-16.md` §4.1): assisted vs
   unassisted stream on a fixed prompt, same greedy settings, same deployment,
   **every id equal**. `Round::accept` makes this exact given (1); the GPU test
   is what proves the verify and the rollback agree with it.
3. **State after a rejection**: `Sequence::state_digest()` (recurrent bytes +
   logical position) at the post-round position equals the unassisted run's at
   the same position — for a full rejection and for each `j` of a partial
   accept. This is the M3 rollback check and it is the one the ring in §3 exists
   for; with one shadow the partial case fails and the digest says so.
4. **The draft layer against its fp32 oracle**: the MTP block's logits, before
   `lm_head`, against `core/src/ref/`.
5. **Quality is not a gate here**: the rule emits the unassisted model's greedy
   stream, so the KLD gate does not apply. The per-draft acceptance `α̂`
   (teacher-forced, Wilson lower bound) is a *measurement* — it is the one input
   both prediction tables in `decode-mtp-2026-12-16.md` §3 are missing.
