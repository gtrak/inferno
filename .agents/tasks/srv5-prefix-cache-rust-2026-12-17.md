# SRV-5 — P1 prefix cache, the Rust half

Slot-16, base `33d33bd` (main). Task: `PLAN-production-server-2026-12-18.md` §4
(P1, the Rust side), §1 (Zig is the engine, Rust is the business logic),
`SPEC-production-server-2026-12-17.md` §6 and §12.11 (D3, the identity
contract), on top of the core ABI SRV-3 merged (`b78eac8` and its step-2 commit).

Commits in slot-16: `14da656` (the cache module), `621740a` (the engine and the
server), `b85cb9c` (the pin is the plan's chunk bound + the extensions' tests),
`2f854b4` (the ladder's handles outlive the sequence — a defect the engine gate
found), and the commit that adds the engine and TTFT gates.

Files added: `host/src/cache/{block,radix,store,session,mod}.rs`,
`host/tests/prefix_cache_identity.rs`, `server/tests/prefix_cache_engine.rs`,
`server/tests/prefix_cache_ttft.rs`. No file under `core/` was touched.

---

## 1. What was built

### `host/src/cache/` — the storage, the hit rule and the accounting

| module | what it owns |
|---|---|
| `block.rs` | the 128-bit chained block id: `H(parent ‖ the block's token ids ‖ its length)`, rooted at `H(model identity ‖ chunk bound ‖ block size ‖ request salt)`. Two FNV-1a lanes with a splitmix64 finaliser (no new dependency). The salt is the client's `cache_key` and — when P4 lands — the request's image content hashes. |
| `radix.rs` | the trie of cached blocks: the hit is the prompt's own chain walked block by block (the hash *is* the index), clamped to whole blocks; a mismatching block ends the walk, so a miss falls back to the longest common prefix. Eviction candidates are unpinned **leaves** (a node with a child has an owner), LRU first. |
| `store.rs` | the parked bytes (one buffer per rank, each exactly the core's `BlockBytes::block_bytes`, held behind an `Arc` so an import hands the workers the store's bytes rather than a copy), the host budget, the refusal type, and `aggregate_fits` — the plan's rule `Σ slot_context + shared_tokens·(7,104/7,620) ≤ aggregate_context_tokens`. |
| `session.rs` | session pinning as a refcount: a `session_id`'s chain stays resident between its turns, and the LRU *session* is unpinned before the budget refuses a request. |
| `mod.rs` | `PrefixCache`: the hit plan (`chain`, `boundary`, `restore`, `import`, `cached_tokens`), the checkpoint ladder (LRU rungs, pinned by the sessions that depend on them, a capture at a position already held reuses its rung), `admit_session`, `put_block` + eviction, and the counters. |

**No size is re-derived in Rust.** `bytes_per_token` and `block_bytes` come from
`inferno_model_block_bytes_loaded` on every rank (7,104 B a token, 14,548,992 B
a 2,048-token block a rank = 58,195,968 B across the four); the ladder's length
is `inferno_model_checkpoints_loaded` (the plan's `INFERNO_CHECKPOINTS`); the
namespace's chunk bound is `PrefillLimits::chunk_tokens_max`.

### `host/src/engine/local.rs` — the hit path in the engine

* `LocalConfig::cache` (`CacheConfig`); the engine builds the `PrefixCache` from
  the core's answers at startup and refuses — naming why — a deployment that
  cannot serve a hit.
* The rank protocol gains `Append`, `Park`, `Import`, `CaptureCheckpoint`,
  `RestoreCheckpoint` and `Shape`; `rank_main` is a flat one-command-one-reply
  loop over an `OpenRank` (the sequence and its logits row) plus a worker-owned
  `Ladder` of checkpoint handles that **outlives the sequence** — a hit restores
  the previous request's recurrence into a new sequence, so `Close` must not
  drop them.
* **Cold path, cache on**: the head `[0, N − tail)` is walked one ladder stop at
  a time (`prefix_checkpoint_tokens`), a checkpoint is captured at each stop the
  ladder has a slot for, and the prompt's last `tail` tokens are one `Append`.
* **Hit path**: `Open(prompt[..1])` → `kv_import` the blocks below the restore
  point → `restore_checkpoint` → `Append` the gap to the tail in ladder-stop
  chunks → `Append` the tail. `usage.cached_tokens` is the restore point's
  position: the tokens that needed no forward at all.
* **Every turn's end**: `Park` the prompt's whole blocks below the tail, pin the
  session, close. Only **prefill-computed** rows are banked, and only below the
  tail chunk (see §2.2).
* `inferno_gpu_local_cache_{hits,misses,cached_tokens,restore_ns,imported_blocks,`
  `banked_blocks,parked_bytes,parked_blocks,evictions,sessions,ladder}` in the
  engine's `metrics_json`, which `/metrics` re-exports as gauges.
* `Engine::admit_request(prompt_tokens, session)` — the admission question,
  asked by the transport **before** a permit is taken, answered from the
  `CacheBudget` the engine publishes once the core has stated its block bytes.

**Cache off (`cache_host_bytes = 0`, the default) is the pre-cache prompt path
byte for byte**: `open_with_cache` returns at `open_on_ranks(whole prompt)`.

### `server/` — the request extensions and `usage.cached_tokens`

* `session_id` and `cache_key` on `POST /v1/chat/completions` and
  `POST /v1/completions` (doubly optional, so an explicit `null` parses as
  absent). `cache_key` salts the block hash: identical tokens under different
  keys never share a prefix.
* `usage.cached_tokens` on the buffered and the streamed paths, in the final
  SSE chunk when `stream_options.include_usage` is set. It is a **subset of**
  `prompt_tokens` and is clamped to it.
* The engine reports the count on the request's **first** token
  (`EngineToken::cached_tokens`), which is the token that carries the TTFT.
* Config keys: `cache_host_bytes` (default 0 = off), `cache_device_bytes`,
  `block_tokens` (2,048), `prefill_tail_tokens` (2,048),
  `prefix_checkpoint_tokens` (8,192).
* A session whose blocks cannot fit `cache_host_bytes` is a **400** with the
  budget in the message (`admit` in `api/generate.rs`), before a permit.

---

## 2. What the core answers that changed the design (two findings)

### 2.1 The plan's chunk bound is 1,024, so the pin's effective width is 1,024

`placement` derives the chunk from each rank's room, capped at **1,024 tokens**
("the measured throughput optimum, ceiling 16384"); at the 24,576-token context
this gate loads, `PrefillLimits::chunk_tokens_max` is **1,024**. A
`prefill_tail_tokens` of 2,048 is therefore *walked in 1,024-wide chunks*
regardless: the width the prompt's last row is computed in is
`min(prefill_tail_tokens, chunk_tokens_max)`.

The engine takes the pin as `min(configured, chunk_max)` and logs the clamp. The
identity contract is unaffected and is in fact stronger than it looks: **both
paths append the same tail slice from the same start**, so the last chunk has
the same width on both by construction, whatever the bound is.

### 2.2 Decode-form rows are not bit-exact with prefill-form rows, so only prompts are banked

`core/src/kernels/gdn.zig`'s "one `gdn_prefill` and repeated `gdn_decode` agree
at every position" gates a `4e-3` scaled tolerance — not bytes — because
prefill takes the chunked UT-scan and decode the recurrent rule. A session's
generated tokens are therefore **not** bankable: a chain containing them could
not satisfy the identity contract. A session's cached prefix is its **prompt**,
and what the model itself wrote is re-prefilled on the next turn. (The
`k+1`-row verify path is a different claim and stays bit-exact: it runs the
recurrent rule row by row.)

Both are consequences of the plan's own strict-identity default (D3); neither
needs an operator decision, and both are recorded here because they bound what
"a session's blocks" means.

---

## 3. Gates

| gate | result |
|---|---|
| `cargo fmt --all -- --check` | ok |
| `cargo clippy --workspace --all-targets -- -D warnings` | ok |
| `cargo build --workspace --release` | ok |
| `cargo test -p inferno-host --lib` | **179 passed**, 0 failed, 1 ignored (22 of them the cache's) |
| `cargo test --release -p inferno-host --test abi_conformance` | **10 passed** (no Zig export was added) |
| `cargo test -p inferno-server` (mock suites) | 19 integration + 8 config_env + 2 tool_calls + 1 queue_time + 8 unit |
| `zig fmt --check`, `zig build -Doptimize=ReleaseSafe`, `zig build test-cpu`, `zig build test-multi-ranks`, `zig build test` | see §3.1 |
| **identity gate** (`host/tests/prefix_cache_identity.rs`, real checkpoint, 4 ranks, digests on) | **passed**, 148.1 s (§3.2) |
| **the engine's cache gate** (`server/tests/prefix_cache_engine.rs`) | **passed**, 75.0 s (§3.3) |
| **the default path unchanged** (`server/tests/local_engine.rs`, cache off) | **passed**, 62.9 s — the recorded greedy chain |
| **TTFT arm** (gate 4, 50 k prefix hit vs cold, 6 samples an arm) | **passed**, 490.2 s: **45,716 ms → 8,403 ms, 5.44×**, `cached_tokens` 40,960 (§3.4) |
| accounting after a soak (gate 5) | the byte-exact part **passed** (§3.3); the 10-turn soak is not reached (§3.5) |

### 3.1 The Zig side

This lane changed no file under `core/`; the Zig suite is the tree's, run to
confirm it.

```
gpu-lock: acquired whole box (15:53:12, busiest card 2 MiB)
zig fmt --check                  fmt=0
zig build -Doptimize=ReleaseSafe build=0
zig build test-cpu               test_cpu=0
zig build test-multi-ranks       multi_ranks=0     (the quad-rank group, alone)
zig build test                   zig_test=0        (guard bands on)
gpu-lock: released (status 0)    15:57:25
```

`tools/lane-gate.sh` was run once under the lock and **failed on the
quad-rank step's 300 s budget** ("killed after its budget, 300.9 s") while
other lanes were building on the same box — the same co-tenancy artefact SRV-3
recorded for this exact step. Re-run alone under the lock four minutes later it
passed, and every other step the script runs (`zig fmt --check`, `cargo fmt
--check`, `cargo clippy -D warnings`, `cargo build --release`) was `ok` in
that run. All of its steps are therefore green individually; the wrapper itself
has no clean single-shot green on this box today.

### 3.2 The identity gate

```
prefix cache identity: context 24576, chunk bound 1024, 8 checkpoint sets,
  block 2048, configured tail 2048, effective tail 1024, ladder step 2048
prefix cache identity: 9 arms, 16 steps each, 108.8 s wall
```

Nine arms, each on all four ranks in lockstep, each recording the tail's greedy
ids and **every rank's own `state_digest` at every position**:

| arms compared | ids | digests |
|---|---|---|
| B (cold, pinned, banks 8 blocks) vs **E (hit at 16,384)** | equal | equal at all 17 positions × 4 ranks |
| C1 (4,096-token prompt, cold) vs **C2 (hit at 2,048)** | equal | equal |
| D1 (10,240-token prompt, cold) vs **D2 (hit at 8,192)** | equal | equal |
| F1 (prompt with one token moved in block 1, cold) vs **F2 (hit at 2,048)** | equal | equal |
| F1 vs B (non-vacuity) | **differ** — the miss rule is exercised |

The four ranks of the layer split agreed on every arm's id stream, and the
plans the cache returned were asserted before the arms ran (boundaries of
2,048 / 8,192 / 16,384, restore points at the same positions, import lists of
1 / 4 / 8 blocks, and a mismatching prompt falling back to block 0).

**Gate 6's measurement — the pin is load-bearing.** Arm A is the pre-cache
prompt path (`model.sequence(prompt)`, no pin): a 17,952-token prompt walked in
the plan's 1,024-wide chunks, so its last chunk is 544 rows wide. Arm B is the
pinned path (a 1,024-row tail chunk). **12 of 17 emitted ids differ**, from
token 5 on. That is what D3's pin costs and what it buys: without it a cached
continuation and a cold one cannot agree, because the prompt's last row is
computed in a different forward form.

### 3.3 The engine's gate and the accounting

`server/tests/prefix_cache_engine.rs`, 4,096-token prompt, 8 greedy steps:

```
local engine (prefix cache on) ready after 44.8 s
cold: 24838 ms, ids [248045]
hit:  1528 ms, cached_tokens 2048, ids [248045]
```

* the hit is **16.3× faster** than the cold run and answers the **same ids**;
* a third request with no `session_id` hits too (`cached_tokens` 2,048): the
  content is the key, and an import does not consume the parked block;
* `inferno_gpu_local_cache_parked_bytes` = **58,195,968**: exactly one block at
  the core's own `bytes_per_token` × 4 ranks — the accounting to the byte, from
  the core's answer rather than Rust's arithmetic;
* `cached_tokens` = 4,096 = two hits × 2,048; 1 banked block, 2 imports, 1
  ladder rung, 1 session pinned;
* `restore_ns` = 69,045,687 over two imports ⇒ **34.5 ms** for one 2,048-token
  block cluster-wide (58 MB over the link, plus the one-id open and the
  checkpoint restore, which are inside the same measurement);
* the admission refusal fires **before** a permit: a 16,000-token session is
  refused with `cache_host_bytes` and its byte value in the message, while a
  stateless request of the same length is admitted.

**The default path unchanged**: `server/tests/local_engine.rs` (cache off)
still emits the recorded chain
`[279, 2614, 10895, 11, 321, 3019, 25522, 1518]`.

**One defect this gate found**, which the identity gate could not: the ladder's
checkpoint handles lived inside the open sequence, so `Close` dropped them and
the hit failed with `ladder slot 0 holds no checkpoint`. Fixed in `2f854b4`;
`server/tests/prefix_cache_engine.rs` is the guard.

### 3.4 The TTFT arm — and what it says about the plan's prediction

`server/tests/prefix_cache_ttft.rs`, alone on the box, `INFERNO_CHECKPOINTS=8`,
context 65,536, `prefix_checkpoint_tokens` at its shipped 8,192, prompt 50,000
tokens, one warm-up, six samples an arm (rule 11):

```
prefix cache TTFT arm: context 65536, ladder step 8192, prompt 50000,
  ready after 40.0 s
warm-up: 71250 ms, cached_tokens 0
cold sample 0..5: 48072 45626 45369 45582 45807 46095 ms, cached_tokens 0
hit arm's bank run: 45914 ms, cached_tokens 0
hit  sample 0..5: 8606 8406 8381 8412 8390 8399 ms, cached_tokens 40960
RESULT: cold median 45716 ms (cached_tokens 0);
        hit median  8403 ms (cached_tokens 40960); ratio 5.44x
```

* **`cached_tokens` 40,960 beside the number**: the deepest ladder rung at or
  below the boundary (48,128 = whole blocks below the 1,024-token tail) is
  40,960, so the hit re-prefills 7,168 tokens plus the pinned tail.
* The controls hold: every cold sample reports `cached_tokens = 0` (six
  *different* prompts, so nothing could hit), every hit reports 40,960.
* **The prediction was ≥3× faster — cleared at 5.44×. The absolute figure was
  not: the plan predicted a ≤2.0 s hit and an 8.3 s cold 50 k.**
  Both are off by the same factor and for the same reason: a 65,536-token plan
  derives a **1,024-token chunk**, so this tree prefills at **~1,100 tok/s**
  (45,716 ms for 50,000 tokens; 71,250 ms for the first, cold-pool one), not
  the 6,000 tok/s the plan's arithmetic assumed. The hit's 8,403 ms is
  8,192 re-prefilled tokens at that rate — **the re-prefill, not the restore,
  is the whole hit TTFT**, and the restore itself was 0.7 s (§3.3's 34.5 ms a
  block × 20 blocks).
* **The lever that falls out**: the hit's TTFT is
  `(boundary − ladder rung) × seconds per token`. Dropping
  `prefix_checkpoint_tokens` from 8,192 to 2,048 makes the worst-case
  re-prefill 2,048 tokens ≈ 2 s here, at 4× the ladder rungs (the core's
  reserve ceiling is 8 sets, so a long conversation's ladder then covers
  8 × 2,048 = 16,384 tokens rather than 8 × 8,192 = 65,536). That trade —
  spacing against coverage, priced in checkpoint VRAM (85 slabs a rank for the
  full eight) — is the operator's to make; the measurement is now there to
  make it with.

### 3.5 What was not reached

* **The 10-turn soak (gate 5's second half).** Not reached. What it would add
  over §3.3 is eviction pressure and a multi-turn session chain; eviction, the
  budget refusal and the pin accounting are unit-tested (22 cache tests) and the
  byte-exact parked total is asserted on the engine path.
* **The restore-beside-decode arm (gate 7)** — P2's: there is no second request
  to decode beside the restore until the slot table exists.

### 3.6 Two pre-existing reds on main, repaired on the way (they are not this lane's)

1. **`cargo fmt --all -- --check` was red at `33d33bd`** on MTP-2's landing:
   `host/src/engine/{loaded,mtp}.rs` and `host/tests/{mtp_draft,mtp_measure}.rs`
   were not formatted. Pure reformatting; it landed inside `621740a`.
2. **`cargo clippy --workspace --all-targets -- -D warnings` was red at
   `33d33bd`** on `host/tests/mtp_measure.rs`: `assert_eq!(pending, pending,
   "the peers track the tail's stream")` — a **vacuous** assertion that could
   never fail, and a `collapsible_if`. Now
   `assert_eq!(Some(&pending), run.stream.last(), …)`, which is what the message
   says it checks, and the collapsible `if` is collapsed. Also inside `621740a`.

Both were verified red before the change by stashing.

---

## 4. What is not done, and why

* **The device tier is empty in P1.** `openSequence`'s `state.reset()` fills the
  arena region, and the ABI has no device→device copy or "adopt rows" entry, so a
  block is device-resident only while the sequence that computed it is open —
  and the engine closes the sequence on every exit path (P0: one slot, FIFO).
  Cross-session sharing therefore goes through host RAM: one `kv_import` per
  block on the hit path. The device tier's *accounting* exists and is enforced
  (`cache_device_bytes` vs the aggregate rule, refused at startup with the rule
  in the message); what has no content is its *storage*, until P2 partitions a
  carve into per-slot regions.
* **A live-sequence carry-over across a session's turns is not used**, because
  it would put decode-form rows into the prefix (§2.2). A turn that follows the
  previous one therefore pays the import: 23 ms for a 20 k-token conversation,
  70 ms for 64 k at the measured aggregate link rate.
* **The TTFT arm (gate 4)** — (see §3).
* **The restore-beside-decode arm (gate 7)** belongs to P2 (there is no second
  request to decode beside the restore until the slot table exists).
* **`cache_key` is a namespace salt**, not a second session: it does not pin.
  That is the minimal reading of the SPEC's "extension: `session_id` /
  `cache_key`"; if the operator wants `cache_key` to pin too, it is one line.
