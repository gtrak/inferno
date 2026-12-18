# SRV-3 — P1 prefix cache, the core (Zig) half (2026-12-17)

Slot-16, base `9a18239`. Task: `PLAN-production-server-2026-12-18.md` §4 (P1, Zig side),
§1 (the split and the ABI additions). Binding principle: **Zig is the engine (device memory /
device work); Rust is the business logic** — this lane is the device half, the Rust half (block-hash
radix, session pinning, parking store, server extensions) is the next lane and builds on what is
exposed here.

Two commits: `b78eac8` (the plan term) and the step-2 commit (the ABI + tests).
Default path unchanged: `INFERNO_CHECKPOINTS` unset is 0 sets, no allocation, no new code on the
prompt prefill path; `INFERNO_MTP_K=0` and no checkpoint use leaves the digest
`0fbd2d6b82aea526` ×2 and the 64-step decode ids identical (structurally: `openSequence` runs the
same `prefillIds` loop, `rank`/`count`/`value` unchanged, and the only added statement on the
default path is an assert on a zero count).

---

## 1. What a block checkpoint is

`core/src/model/checkpoint.zig` (new). A checkpoint is `model/snapshot.zig`'s `Snapshot` — the
**same copy/restore path the MTP rollback uses**, not a second one — given two things that module
does not have:

* a **handle** (`checkpoint.Checkpoint`, a cell of a static pool, generations + address range check
  exactly as `loaded.Sequence`), so a caller can hold several at once and restore one into a *later*
  sequence;
* a **reserve** (`checkpoint.Reserve`), because the shadows cannot be allocated when they are
  needed.

**What a checkpoint captures** (`snapshot.zig`'s buffer list, unchanged):

| buffer | bytes, shipped rank 0 |
|---|---:|
| every GatedDeltaNet layer's `GdnCache.recurrent` (+ `conv` ring) in scope | 11 × 3,268,608 = 35,954,688 |
| the PLE block's conv ring, on the rank that owns the PLE layer | 368,640 |
| the PLE n-gram `IdStream` (host state) | — |
| `State.length` (the logical position), `State.pooled_blocks` | — |

= **36,323,328 B on rank 0**, 29,786,112 / 23,248,896 / 29,786,112 on ranks 1/2/3 —
**36/29/23/29 MB a rank, 117 MB across four ranks, 8× a 2,048-token KV block**. That price is
what makes checkpoints a **ladder** (one per session turn end, one per `prefix_checkpoint_tokens`
= 8,192 on the shared head) and the KV blocks the cache.

**What it does not capture**: the KV and indexer rows. They are addressed by absolute position, so
a restore only rewinds the length and the rows come from `kv_export`/`kv_import` or from the
sequence's own forwards. That is `snapshot.zig`'s contract and this lane keeps it.

**Where a restore rewinds to**: the captured `State.length` — exactly. After it the sequence's
position is the checkpoint's, the ordinary append path writes over whatever a diverged run left
past it, and the model's `state.length` and the slot's `position` move together.

**The epoch**: `snapshot.Snapshot.restore` refuses a sequence whose epoch differs from the captured
one. For the MTP restore point that epoch is the sequence slot's generation (a reset invalidates
it); for a **checkpoint** it is `&Model.exec_model` — the model's own identity — because a
checkpoint belongs to the model and outlives the sequence that captured it. `Model.deinit` frees
the reserve and orphans every handle, so the address is unique for the whole time a checkpoint
can be restored.

## 2. The reserve discipline (W6-MTP1 §4.3)

Two halves, both needed:

1. **The plan pays for it.** `INFERNO_CHECKPOINTS=N` (0..8, default 0) →
   `placement.checkpointsRequested()` → `MeasuredSet.checkpoints` / `RankQuery.checkpoints` →
   `placeMeasured` charges `N × checkpointBytesPerRank(range)` into `immovable` and
   `resident_bytes`, so the **hot set and the expert pool are sized after the shadows**
   (`RankPlacement.checkpoint_state_bytes`, `.checkpoints`). It is **room beside the arena**,
   like `workspace_bytes` and `modules_bytes`, **not** carve: the shadows are `guards.allocate`
   allocations, so `state_bytes` is unchanged and the state grid's carve equality stays exact.
2. **The sequence open reserves it.** `openSequence` calls `reserveCheckpoints` **before**
   `prefillIds` — that forward is what opens the expert tier, and the tier sizes its pool to every
   free byte (`openTier` reads `free_bytes()`), so a shadow set allocated after it is the
   `driver_out_of_memory` §4.3 paid ~15 slabs a rank for. `Reserve.open` allocates the `planned`
   sets once; `release` returns a set to the reserve (never to the driver), the model's close frees
   them.

`INFERNO_CHECKPOINTS` also reaches `shard.plan`, which prints the reservation. `checkpointBytesPerRank`
charges the PLE conv ring on **every** rank, as the PLE block's own bytes are (`pleBlockBytes`),
because placement does not know which range owns the PLE layer: 0.37 MB beside a 36 MB term.

## 3. The ABI (`core/src/abi/manifest.zig` + `zig build abi -Dabi-write=true`)

Nine new exports, all in `loaded.zig`, all pinned by `host/src/engine/loaded_abi_generated.rs`;

| export | what it does |
|---|---|
| `inferno_model_sequence_checkpoint_create_loaded(seq, out)` | issues a handle over one reserved set |
| `…checkpoint_capture_loaded(ckpt, seq, report)` | copies the recurrence + position into the set |
| `…checkpoint_restore_loaded(ckpt, seq, report)` | copies it back and rewinds the position |
| `…checkpoint_release_loaded(ckpt)` | returns the set to the reserve; idempotent |
| `…sequence_append_loaded(seq, ids, count, logits, cap, report)` | **the tail re-prefill** |
| `…sequence_kv_export_loaded(seq, first, count, host, cap)` | device → host, bit for bit |
| `…sequence_kv_import_loaded(seq, first, count, host, cap)` | host → device, bit for bit |
| `inferno_model_block_bytes_loaded(model, block_tokens, out)` | **the block-bytes answer** |
| `inferno_model_checkpoints_loaded(model, out)` | how many sets this deployment reserved |

Two new records (`loaded.BlockBytes` 32 B, `checkpoint.Report` 16 B), two unmirrored handle types
(`loaded.Sequence`'s precedent: `checkpoint.Checkpoint`), three new codes —
**16 `code_checkpoint_unavailable`** (no reserve / all issued / nothing captured / other model),
**17 `code_stale_checkpoint`**, **18 `code_kv_rows_not_valid`** — and
`CopySite.kv_export` / `.kv_import` so the parked-KV copies are named in the barrier table.

`code_checkpoint_unavailable` is deliberately **not** named `code_no_checkpoint`: that name is
`load_api`'s "no checkpoint directory" (`LoadError::NoCheckpoint`), a different refusal with a
different fix.

## 4. How the Rust half drives it (the call sequence this implements)

**Cold turn (no hit)** — unchanged: `sequence_open(ids)` → `step`/`verify`.

**Hit, session still open (turn end)**:

```
capture:  checkpoint_create(seq)              # one handle per entry in the ladder
          checkpoint_capture(ckpt, seq, r)    # r.position = seq.position
          ... kv_export(seq, first, count, host) per block, into the parking store
```

**Hit, sequence reopened (stateless client, the common case)**:

```
open:     sequence_open(ids[0..1])            # any non-empty prompt; one row's forward,
                                              #  ~0.4 ms, and it is what reserves the sets
import:   kv_import(seq, first, count, host)  # block by block from 0 — contiguous, no gaps
restore:  checkpoint_restore(ckpt, seq, r)    # rewinds to the deepest checkpoint <= boundary
tail:     sequence_append(seq, ids[L..N])     # re-prefill the tail, one plan-bound chunk at a time
decode:   step / verify ...
```

`open` with one id is the cheapest way to get a sequence whose `kv_rows_valid` is non-zero, which
is what the import guard requires (`first <= kv_rows_valid` — `first = 0` always passes).
**Import before restore**: the restore is refused (`code_kv_rows_not_valid`) when the checkpoint's
position is past the rows this sequence has written or imported.

**The identity contract is Rust's** (D3: pin the last chunk's width, clamp the hit outside it).
The core's contribution is that the tail prefill and the cold prefill are **one loop**
(`Model.prefillIds`), so a restored-then-appended suffix executes exactly the code the cold run
did; the chunk grid is the plan's `chunk_tokens` in both.

## 5. The KV block layout (documented in the ABI manifest)

`kv_export` / `kv_import` move rows `[first, first+count)` for **each indexed layer of this rank's
scope, in ascending layer order**, and within a layer:

1. `key` rows — `count × num_key_value_heads × head_dim × 2` B
2. `value` rows — the same
3. `index_keys` rows — `count × indexer_head_dim × 2` B
4. `index_pooled` rows — `(count / indexer_compress_ratio) × indexer_head_dim × 2` B

No header, no padding, native bytes as the device holds them: a round trip is bit-exact by
construction and `capacity` must be **exactly** the bytes the range holds.

* `first` and `count` must be multiples of `rows_ratio` (`indexer_compress_ratio`, 4 on the real
  config; 2 on the tiny fixture) — a range that splits a pooled row is refused
  (`code_out_of_range`), never rounded. A 2,048-token block always satisfies it.
* `first + count <= position` on export (a block past the position would bank bytes no forward
  produced), `first + count <= arena_length` on import.

**The block-bytes answer** (`inferno_model_block_bytes_loaded`, derived from the config and this
rank's layer scope, never a constant):

```
bytes_per_token = indexed_layers × (2 × kv_row + index_row + index_row / rows_ratio)
                = 3 × (2 × 1,024 + 256 + 64) = 7,104 B/token/rank
block_bytes     = block_tokens × bytes_per_token
                = 2,048 × 7,104 = 14,548,992 B = 13.9 MiB/rank (55.5 MiB across four ranks)
```

KV 6,144 + indexer 960. The mRoPE cos/sin tables are a function of position and are **not**
stored; `BlockBytes` also reports `indexed_layers` (1 on the tiny fixture, 3 per rank on the
shipped split) and `rows_ratio`. **Rust must not re-derive any of these.**

## 6. The guards, and their honest limits

* **The import gap guard** (`SequenceSlot.kv_rows_valid`): rows `[0, kv_rows_valid)` are the ones
  this sequence may read — its own forwards' plus whatever `kv_import` restored. An import refuses
  `first > kv_rows_valid`; a checkpoint restore refuses `position > kv_rows_valid`; a restore sets
  `kv_rows_valid = position` (rows at or past the rewind point are unknown until re-appended).
  *Limit*: a row written by a diverged run is indistinguishable from an imported one. The
  **prefix**, not the row, is the caller's contract.
* **The epoch guard** (`epochs.Sealed` on the shadows): a restore of a set nothing has captured is
  `NoSnapshot` → `code_checkpoint_unavailable`, not a copy of whatever the allocation held.
* **The model-identity guard**: `capture`/`restore` refuse a handle whose model is not the
  sequence's model (`CheckpointModelMismatch`), and a released/forged handle is refused by the
  address test before anything is loaded.
* **The reserve**: a handle can only be issued over a set the plan reserved; a deployment that
  reserved none answers `code_checkpoint_unavailable` instead of allocating after the tier opened.

## 7. Gates run

| gate | result |
|---|---|
| `zig build -Doptimize=ReleaseSafe` | clean |
| `zig build test-cpu` (placement: the checkpoint term at 4,096 and 262,144) | passed |
| `zig build test-gpu-support` (`INFERNO_GUARD_BANDS=0`) | passed |
| `zig build test` (guard bands **on**, all shards + quad-rank + probe) | **passed** (exit 0), both new tests printed their lines |
| `zig build test-multi-ranks` (quad rank) | passed alone under `tools/gpu-lock.sh` |
| `zig build abi` (regenerate-and-diff) | `3 artifacts up to date` |
| `cargo test --release --test abi_conformance` | 10 passed |
| `cargo clippy --workspace --all-targets -- -D warnings` | clean |
| `zig fmt --check`, `cargo fmt --check` | clean |
| `tools/lane-gate.sh` | **passed (fast)** under `tools/gpu-lock.sh` |

**One co-tenancy failure, recorded because it is the measured flake and not a defect of this
tree**: the first `tools/lane-gate.sh` run (unwrapped — the gate's quad-rank step opens all four
cards and the gate does not take the lock itself) FAILED on `zig build test-multi-ranks` with ten
`kernels.gemv` / `kernels.gemm` / `kernels.fetch` failures plus `ExpertRig` leaks, while another
slot was building on the same box. Re-run alone under `tools/gpu-lock.sh`: `test-multi-ranks`
passed (65.8 s), and the wrapped `tools/lane-gate.sh` passed end to end. Nothing in this lane
touches those kernels.

New Zig tests:

* `checkpoint: a checkpoint restores the recurrence at the position it was captured` — tiny
  fixture, 49,152 B of shadows: digest equal at capture and after the restore, a control that the
  digest differs once the sequence has moved two steps, `state.length`/`view.cached` rewound, the
  reserve bounds the handles (`error.OutOfCheckpoints` on the third), a set nothing captured
  answers `error.NoSnapshot`, releasing returns the set.
* `checkpoint: a stale or forged checkpoint handle is a refusal, never a load`.
* `checkpoint: a checkpoint of one model is refused by another model's sequence` (skips on a
  one-card shard: two contexts on one card is the measured 2-of-5 flake).
* `loaded: a parked KV block round-trips bit for bit through the export and the import` — the
  tiny fixture's 12 rows over key/value/index_keys/index_pooled, a scramble control, the block
  answer's row widths, and off-granularity ranges refused.
* `placement: a block checkpoint is room beside the arena, at both contexts`.

## 8. Risks / what the next lane (SRV-4, Rust) needs to know

1. **No real-checkpoint run here.** Every Zig test above runs on the tiny fixture; the loaded
   path's own `Model` cannot be built without the 132 GB checkpoint. The Rust half's identity gate
   (`host/tests/prefix_cache_identity.rs`) is the first place the real path runs end to end.
2. **`open` with one id costs one forward** (~0.4 ms) and is what makes `kv_rows_valid` non-zero
   for the import. If SRV-4 needs a zero-prefill open, that is a new ABI entry point, not a change
   to this one.
3. **A checkpoint belongs to the model instance** — it does not survive `inferno_model_close_loaded`
   (the handles are orphaned and answer `code_model_closed` / `code_stale_checkpoint`).
4. **`Restore` lowers `kv_rows_valid` to the restored position**, so a ladder that wants to go
   *forward* again must import or append. That is the guard doing its job; do not work around it.
5. **The reserve is a plan-time number.** `INFERNO_CHECKPOINTS=8` on rank 0 is 8 × 36 MB = 288 MB
   = 104 slabs of the fetch pool. The default is 0: the Rust half must set the count it wants
   (and the plan prints the trade).
6. **A 2,048-token block is 13.9 MiB/rank** — the resident device cache is deducted from the same
   aggregate context budget (7,104 B/token, not 7,620: no mRoPE rows), as PLAN §4 states.
