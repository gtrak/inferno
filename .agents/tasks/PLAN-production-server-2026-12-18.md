# PLAN — `inferno-server`, from today's tree to the production server (2026-12-18)

Lane SRV-2, slot-18, base `9df2240` (main). Doc-only lane: no GPU, no device runs.
This plan turns `SPEC-production-server-2026-12-17.md` (v0.1, → v0.2 in the same commit) into
six phases with scope, files, dependencies, gates, sizing and risks.

Inputs read for it: the spec (§0 workload, §1 capabilities, §2 process shape, §3–§6 API/caching/
scheduling, §8 MTP, §9 observability, §9b concurrency study, §12 open questions);
`concurrency-residency-2026-12-17.md`; `mtp-acceptance-2026-12-17.md`;
`w6-mtp1-verify-decode-form-2026-12-17.md`; `NIGHT-LEDGER-2026-12-17.md` (through the 04:15
12-18 W7 dispatch); `server/README.md`, `server/src/api/*`, `host/src/engine/{mod,loaded,mtp,
speculate,generate,zig}.rs`, `host/src/load/{ffi,pipeline}.rs`, `host/src/{admission,sampling,
stop,template,config}.rs`, `core/src/model/{snapshot,state,loaded,exec}.zig`, and the checkpoint's
own `config.json` / `chat_template.jinja` (read from `~/models/qwen38-flash-next-nvfp4`).

---

## 0. Verdict, critical path, recommended order

```
P0  SRV-1  local engine backend in Rust (4 rank workers)         IN FLIGHT
P1         prefix / conversation cache (the headline)            core ABI -> Rust cache
P3         MTP in the server (decode lever)                      after MTP-2 lands
P2         concurrency slots (N resident sequences)              core state/arena rework
P4         vision on CPU                                          independent, later
P5         observability, soak, trace replay, reliability        last + continuous
```

**Recommended order: P0 → P1 → P3 → P2 → P4 → P5.** The argument, in one line each:

* **P0 is the only phase that turns a model into a product**: one real token over HTTP with a
  measured TTFT and TPOT. In flight as SRV-1.
* **P1 is the headline and it is cheap in the position that matters**: a prefix-hit turn costs
  a suffix prefill instead of a 200 k prefill (35–45 s → ≤ 0.6 s). It needs one new Zig ABI
  (block checkpoints + KV export/import) which P2 reuses.
* **P3 is the largest single decode lever already measured** — but it is a **multiplier on
  Δ_row**, not free: at today's 12.7 ms marginal verify row, k = 3 yields **≈ 22.8 ms/token on
  prompt A against 20.6 unassisted** (23.6 at the pre-banding `C_draft` of 2.1 ms; arithmetic in
  §P3). It only pays once W7-ROW lands 3–4 ms. That is why it is *third* and gated on the
  marginal row, not first.
* **P2 is the biggest and riskiest core change** (one `State.length` cursor per rank, one arena,
  one `GdnCache` per layer, `Model.sequence_open` a single bool, `sequences_max =
  placement.rank_count` with one open at a time). It is worth doing only after the cache
  multiplies one slot's value and after the residency envelope is enforced (§9).
* **P4 (vision) and P5 (soak/reliability/versioning) are independent tails.** P5's metric
  plumbing, however, starts in P0 and never stops.

**The five decisions that need the operator's confirmation** are in
`.agents/tasks/srv2-plan-summary.md` and §10 below: D1 slots × context, D2 API surface,
D3 prefix-cache identity contract, D4 parked-KV location and budget, D5 MTP placement versus
the slot budget. Nothing in P2, P4 or the MTP default should be built before D1/D4/D5 are
answered; P0 and P1 can start on the defaults written beside each.

---

## 1. The split: **Zig is the engine; Rust is the business logic** (binding)

Everything in the server / front-end / orchestration layer lives in Rust (`host/` + `server/`).
The Zig core is the device engine behind the existing `host/src/load` FFI
(`LoadedModel`, `Sequence::{step, step_logits, verify, snapshot, restore, state_digest}`,
`forward_ids`, `openSequence`/stream). Rust never touches device memory and never re-derives a
size; Zig never parses a request, chooses a token, or keeps a queue.

| concern | owner | where it lives today | note |
|---|---|---|---|
| HTTP/SSE, OpenAI schema, errors, cancellation | **Rust** | `server/src/api/*`, `server/src/server.rs` | exists (mock engine) |
| chat template, tool-call parsing, reasoning split | **Rust** | `host/src/template.rs` (+ new `reasoning.rs`) | template + tool parse exist; reasoning split does not |
| tokenizer | **Rust** | `host/src/tokenizer.rs` | exists |
| stop strings, stop ids, `max_tokens` | **Rust** | `host/src/stop.rs`, `engine/generate.rs` | exists |
| sampling (temperature/top-p/top-k/min-p/seed) | **Rust** | `host/src/sampling.rs` | exists; costs 18 ms/draw at 248,320 rows (§P0 risk 2) |
| admission, queue, slots, scheduler | **Rust** | `host/src/admission.rs` + new `host/src/serve/` | permits exist; queue/slots do not |
| prefix/conversation cache, session pinning, LRU, accounting | **Rust** | new `host/src/cache/` | all of P1 |
| MTP round policy, adaptive k, emission, acceptance stats | **Rust** | `host/src/engine/{mtp,speculate}.rs` | `run_round` + `Round::accept` exist |
| metrics, tracing, `/v1/stats` | **Rust** | `host/src/{metrics,telemetry}.rs` | Prometheus registry exists |
| 4 rank workers, the lockstep collective, abort/watchdog | **Rust** | new `host/src/engine/ranks.rs` | P0 (SRV-1) |
| model graph, forward forms (decode/prefill/verify), kernels, expert tier, KV/GDN buffers, head bands, placement algebra, arena/state carve, snapshot copy layout | **Zig** | `core/src/model/*`, `core/src/mem/*` | untouched by P0/P3/P5 |

### Zig ABI this plan would have to add — and why each one is unavoidable

| new ABI | phase | why it cannot be done in Rust |
|---|---|---|
| `sequence_checkpoint_create/capture/restore/release` — a **handle** per checkpoint, not the one implicit slot | P1 | The GDN recurrence is device memory updated in place and cannot be inverted. Today there is exactly one restore point per model (`Model.seq_snapshot`, reserved at sequence open, captured by `run_round` before a verify). A cache radix node needs its own, and many. Only the core knows the per-rank buffer list (`snapshot.zig`'s `entryCount`/`ownedLayers`) and their addresses. |
| `sequence_kv_export/import(seq, first, count, host_ptr, capacity)` | P1 | Parked KV must live in host RAM; the KV/indexer arenas are inside the per-rank carve that `placement.zig` sizes and Rust must not re-derive a row stride. |
| per-slot state: a `slot` argument on `open/step/verify/snapshot`, per-slot `length`, per-slot `GdnCache`, per-slot KV row base | P2 | State ownership is Zig's (`state.zig`): one `arena_length` arena, one `length` cursor, one `LayerCache` per layer, `sequence_open: bool`, `sequences_max = placement.rank_count` with one open at a time. |
| `sequence_open` with **embedding-row overrides** (`positions[]`, `rows[4×hidden]`) | P4 | The embedding gather is in the core's first stage (`exec.Model.loadEmbedding`, host-side `embed_tokens` table, rank 0 only). Image embeddings have no token id to gather from. It is the only path by which a vision patch row can enter the graph. |

**Not needed** (explicitly): logprobs. `Sequence::step_logits` already returns the whole row
(248,320 f32 = 993 KB, ~0.17 ms D2H at the measured link), and a top-N selection is a Rust
reduction. A device-side top-k sampler would be a kernel + ABI and is **not** on the path: the
Rust partial-select fix in §P0 costs no ABI (§P0 risk 2).

---

## 2. What is already done (so no phase re-builds it)

| capability | state | evidence |
|---|---|---|
| HTTP/SSE surface, OpenAI chat + completions, errors, `/healthz` `/readyz` `/metrics` `/v1/models` | **done, on `MockEngine`** | `0d6512a` (I-007), `5a26c98` (I-039 split), `fb7b321` (config/env); 14 integration tests + `chat_goldens.rs` (template byte-identical to Python jinja2 + real-tokenizer ids) |
| chat template (minijinja) + `<tool_call>` parsing + `finish_reason: tool_calls` | **done** | `host/src/template.rs` (444 lines), `server/tests/tool_calls.rs` |
| config registry (TOML + `INFERNO_*` + CLI, `deny_unknown_fields`) | **done** | `host/src/config.rs` (1,013 lines) |
| tokenizer, stop matcher, sampling (greedy/top-p/top-k/min-p/seed) | **done** | `host/src/{tokenizer,stop,sampling}.rs` |
| admission permits, 429, drain, graceful shutdown | **done** | `host/src/admission.rs`, `server/src/server.rs` |
| Prometheus metrics (TTFT, inter-token, queue depth, tokens, errors, GPU gauges) | **done** | `host/src/metrics.rs`, `server/tests/integration.rs` |
| real-checkpoint generation loop (sample → append → repeat, stop surface, context refusal) | **done** | `bccc96c` (I-050), `host/src/engine/generate.rs` (830 lines), `host/tests/real_generate.rs` |
| `LoadedModel` per rank + `connect_cluster` (4-rank, banded head rendezvous) | **done** | `7811161` (W5-HEAD); `host/src/load/ffi.rs:1593` |
| `Sequence::{step, step_logits, verify, snapshot, restore, state_digest}` over the real checkpoint | **done** | `02d9bf1`, `739ec64`, `e15f4be` (W6-MTP1) |
| state rollback (snapshot/restore) proven as bytes; verify decode-form identity gate green | **done** | `41bbc88`; `host/tests/mtp_verify.rs` (k=1: 23 rounds; k=3: 13 rounds; ids + `state_digest` equal) |
| MTP round policy (`Round::accept`), `run_round` (snapshot → verify → accept → restore + re-append) | **done** | `host/src/engine/{mtp,speculate}.rs` |
| ABI pinning (regenerate + diff gate) | **done** | `host/tests/abi_conformance.rs`, `host/src/{load/abi_generated.rs,engine/loaded_abi_generated.rs}`, `core/src/abi/manifest.zig`, `zig build abi` in `tools/gate.sh` |
| decode baseline | **20.607 ms/token = 48.53 t/s** (past=16, 64 steps, `--scenario decode`, banded lm_head + launch folds) | `69bc7b1` (ledger 04:05) |
| prefill baseline | **6,006 t/s at a 16,384-token chunk**; 232 k stream 5,505 t/s avg (voided on load), reported 5,127 t/s at 65.5 k | ledger 05:35, 15:30 |
| concurrency study (residency, KV aggregate, prefill eviction, N=4 envelope) | **done, instruments committed** | `0e4fed7` (W4-CONC), `tools/concurrency/*` |
| in flight (do not duplicate) | **W7**: MTP-2 draft module bind + draft pass (slot-20), W7-ROW marginal verify row (slot-15), W7-Q8 dense family (slot-19) | ledger 04:15 |

---

## 3. P0 — local engine backend in Rust (SRV-1, in flight)

### Scope

* **`host/src/engine/ranks.rs`** — four dedicated OS threads, one `LoadedModel` per rank on
  devices `0,1,2,3`, joined with `LoadedModel::connect_cluster`. **One forward at a time for the
  whole cluster**: every forward is a four-rank rendezvous (the banded head's reduce + the hop
  gates, `7811161`). Commands cross tokio → workers on a bounded `mpsc`; tokens come back over
  the existing `TokenSink` (`mpsc::Sender<EngineToken>`, `TOKEN_CHANNEL_DEPTH = 1024`).
* **`Engine` impl over the real model** (keep the trait as it is:
  `submit/cancel/metrics_json/ready/shutdown`); `MockEngine` stays for tests.
* **One resident sequence + FIFO queue.** The admission permit *is* the queue
  (`max_concurrent_requests`); queued requests wait for the one slot, not rejected, while the
  permit count is the bound. State machine: `queued → prefilling → decoding → done/cancelled`.
* **Streaming `/v1/chat/completions` + `/v1/completions`** over the real model: tokenize →
  template → `LoadedModel::sequence(ids)` (prefill) → greedy or sampled loop → detokenize →
  SSE deltas → `finish_reason` → optional `usage` → `[DONE]`.
* **Template / stop / tool calls / reasoning**: template and tool-call parse exist
  (`template.rs`); add the **reasoning split** (`<think>…</think>` → `delta.reasoning_content`
  before content, `thinking_budget` + `enable_thinking` from `chat_template_kwargs`).
* **Metrics**: TTFT (submit → first token), TPOT, queue wait, tokens, finish_reason,
  cached_tokens (0 until P1), `usage{prompt_tokens,completion_tokens}` exact.
* **Cancellation**: client disconnect → the worker abandons the sequence (`close` →
  `resetState`), the permit is released, the 429 boundary is unaffected.
* **Startup/shutdown**: load + plan + warm-up (one short prefill + decode to warm pools/clocks)
  before `/readyz` returns 200; drain bounded by `drain_timeout_ms`; `inferno_model_close_loaded`.

### Files

`host/src/engine/ranks.rs` (new), `host/src/engine/zig.rs` (the real engine alongside
`ZigEngine`), `host/src/serve/{mod,queue,slot}.rs` (new), `host/src/reasoning.rs` (new),
`host/src/engine/generate.rs` (wire `LoadedModel` + `Generator`), `server/src/api/{chat,
completions,generate}.rs`, `server/src/server.rs`, `host/src/config.rs` (chunk/walk/context keys),
`host/tests/server_real.rs` (new).

### Dependencies

None beyond main. **Do not** promise the exact 9-id chain in the gate until the chunk/walk config
the test uses is pinned — the banded head and the launch folds that produced the recorded chain
are on main (`69bc7b1`), so a control run first, then the assertion.

### Gates

1. `tools/lane-gate.sh` (fast) on every commit; `tools/gate.sh` (full, through
   `tools/gpu-lock.sh`) before the phase is called done.
2. **`host/tests/server_real.rs`** (`INFERNO_SHARD_LOAD=1`, 4 ranks, axum on port 0, raw socket):
   a greedy chat completion's first 9 ids equal the control run's, and the control run equals the
   recorded prompt-A chain `279, 2614, 10895, 11, 321, 3019, 25522, 1518, 4237`
   (`host/tests/real_decode.rs`'s `TRACE_IDS[0..16]`).
3. **Wall arm** (`timeout`, `tools/gpu-lock.sh`, 6 samples + 1 warm-up, control reproduces
   20.607 ms/token within 1 %): decode through the HTTP path ≤ **22.5 ms/token** greedy
   (20.6 + relay ≤ 1.9); a 16,384-token prompt prefills at **≥ 5,700 t/s** (6,006 − 5 %).
4. **TTFT** on that prompt: measured and recorded (predicted ≈ 2.73 s = one 16 k chunk + 21 ms).
5. Cancellation: drop a streaming response mid-decode → slot free, next request admitted,
   `inferno_requests_total{status="client_gone"}` increments.
6. 429 at the permit boundary; 503 from `/readyz` before the warm-up completes.
7. Context overflow → **400** with `max_context` detail, before any forward
   (`max_context` vs `prefill_limits().context_tokens`).
8. Soak: 200 sequential requests, `free VRAM` per rank unchanged within 1 slab, no fd/thread growth.

### Sizing

One lane-night (SRV-1 in flight). The remaining work is the rank-worker scheduler, the real
engine impl, the reasoning split, and one real end-to-end test.

### Risks

1. **The lockstep collective hangs if one rank errors.** Every forward is a four-rank rendezvous.
   A core error code return on rank 1 leaves ranks 0/2/3 waiting. Mitigation: one abort
   broadcast per forward + a watchdog (a bounded wait, then `inferno_model_close_loaded` and
   fail every in-flight request); rule-1b (no panic across the C ABI) is what makes the code
   path exist at all.
2. **The host sampler is 18 ms per sampled draw** at 248,320 rows (`host/src/sampling.rs`
   doc: full descending sort; greedy 0.13 ms). At 20.6 ms/token, a `temperature > 0` request
   costs **+87 %/token**. Fix inside Rust, no ABI: one pass for max and the normaliser, then
   bucket by logit and sort **only the kept prefix** (the ordered prefix up to the top-p / top-k
   cut is exact: the buckets give the group order and only the boundary bucket needs sorting).
   Predicted ≤ 2 ms. Gate: for a fixture of recorded rows and 1,000 seeds, the sampled id is
   identical to today's full-sort sampler. Greedy keeps `step` (argmax on the tail rank, no
   D2H row); sampling and logprobs use `step_logits`.
3. `step`'s `next_token` is the **tail rank's** argmax only (`rankOwnsTail`); `verify` gives
   every rank the id. The worker must take the id from the report on the tail rank / broadcast
   it, or the peers' token streams diverge silently. (This is the defect W6-MTP1 §4.5 fixed for
   the one-row re-append.)
4. The warm-up forward must not be the first request's prefill: the expert tier sizes its pool
   to every free byte at open (`W6-MTP1 §4.3`), so the first sequence to open decides what is
   left. Warm-up must run *before* `/readyz`, not lazily.
5. `max_context` default in `host/src/config.rs` is 32,768 against a 262,144 plan; the effective
   context is `min(config.max_context, prefill_limits().context_tokens)` and must be **reported**
   in `/v1/models` and `/v1/stats` so a 400 is never a surprise.

---

## 4. P1 — prefix / conversation cache (the headline for agentic coding)

### Scope

**Rust (`host/src/cache/`)** — all of it:

* **Block-hash radix/trie** over token ids: per block `id = hash(parent_id ‖ block token ids ‖
  image content hashes ‖ model digest ‖ chunk config)`. Block size **default 2,048**
  (override: 1,024 for finer sharing at 2× the node count).
* **Hit path**: longest cached prefix → restore (see below) → prefill only the suffix.
* **Session pinning**: `session_id` keeps the conversation's blocks resident between turns and
  pins them against eviction while active; a snapshot is taken at the end of each turn.
* **Content-hash sharing**: two requests whose token prefix is identical in the same blocks
  share them without a `session_id` (the shared 5–15 k system-prompt + tool-definition head).
* **Storage & eviction**: in-device blocks up to a budget (`cache_device_bytes`), parked blocks
  in host RAM up to `cache_host_bytes` (D4), LRU across sessions/blocks, refcounted by node.
  **The device cache is not extra VRAM — it is deducted from the same aggregate context
  budget**: the expert tier sizes itself to every free byte at open (headroom measured at
  413 KB, I-017a), so a resident block costs 13.9 MiB/rank = **5.0 slabs of pool per rank**,
  the same 7,104 B/token the arena pays. The rule is
  `Σ slot_context + Σ resident_cache_tokens · (7,104/7,620) ≤ aggregate_context_tokens`.
  A **pinned** session keeps its KV in its own slot's region for nothing; the device tier exists
  for blocks *shared* across sessions (the system-prompt head) and for restore-before-append.
* **Exact accounting**: `bytes_per_block_rank` comes **from the core**, not from Rust
  (7,104 B/token/rank: KV 6,144 + indexer 960; the mRoPE cos/sin tables are a function of
  position and are **not** stored). A 2,048-token block = **13.9 MiB/rank, 55.5 MiB across the
  four ranks**.
* **Cache key** carries the image content hash (P4), the model digest and `chunk_tokens`.
* **Server**: `session_id` / `cache_key` extensions in the request, `usage.cached_tokens`,
  metrics: hit rate, cached tokens, parked bytes, restore ms, evictions.

**Zig (`core/src/model/*`)** — two additions, listed in §1:

* **Block checkpoints** (`sequence_checkpoint_*`): the GDN recurrence + PLE conv ring +
  `IdStream` + length. **117 MB per checkpoint across the four ranks** (36/29/23/29 MB per
  rank), i.e. **8× a 2,048-token KV block.** So checkpoints are *not* per block: they form a
  ladder — one at every session turn end (where the next turn starts) and one per
  `prefix_checkpoint_tokens` (default 8,192) on the shared head. A hit restores the deepest
  checkpoint ≤ its boundary and **re-prefills the tail** from it: worst case 8,192 tokens at
  6,000 t/s = **1.4 s**, and the KV blocks below it are still reused.
* **KV export/import** (`sequence_kv_export/import`): device↔host of `[first, first+count)`
  rows of `key`, `value`, `index_keys`, `index_pooled` for the indexed layers in scope.

### The identity contract (this is what the phase is judged on)

The measured fact that constrains it (`plan.md` §7i): **chunked prefill is bit-exact in the
state carry but not in the logits, because the NVFP4 router is discontinuous** — 1 chunk vs
2×32 at 64 ids moves logits by 1.109, and 3 chunks drop natural-text top-1 to 8/10. A cache
restore changes the chunk grid of the suffix relative to a cold run, so a literal
"byte-identical to a cold run at any boundary" is **not** free.

Recommended mechanism (**default**, D3): **pin the last chunk's width.** Every prefill ends with
a tail chunk of exactly `prefill_tail_tokens` (default 2,048), and a cache hit is clamped to
`min(boundary, N − prefill_tail_tokens)`. Then the prompt's last row is computed in a
2,048-wide chunk on both the cold and the cached path, the state carry is bit-exact, the first
token is identical, and every token after it is decode-form — so the continuation is identical.
Cost: the tail 2,048 tokens pay the 2,048-chunk expert traffic instead of riding a 16,384 chunk
(cold fetch 95.7 µs/token at M=2,048 vs 11.96 µs/token at M=16,384, ledger M-001) =
**+171 ms on a 35 s cold prefill (+0.5 %)**; zero on a hit path.
**This is a prediction and the phase's first arm measures it** (gate 6).

### Files

New `host/src/cache/{mod,block,radix,store,session}.rs`; `host/src/engine/loaded.rs`
(+ checkpoint handle + kv export/import wrappers); `core/src/model/snapshot.zig` (+ checkpoint
handle, per-checkpoint shadow own/lifecycle), `core/src/model/{loaded,state}.zig` (kv
export/import, `blockBytes` answer), `core/src/c_api.zig`, `core/src/abi/manifest.zig`, and the
regenerated `host/src/{load/abi_generated.rs,engine/loaded_abi_generated.rs}`;
`server/src/api/{chat,completions}.rs` (`session_id`, `cache_key`, `cached_tokens`);
`host/src/metrics.rs`; `host/src/config.rs` (cache budget/block/tail keys);
`host/tests/prefix_cache_identity.rs` (new).

### Dependencies

P0 (a sequence the server can drive). Shares the checkpoint design with P2.

### Gates

1. `zig build abi` clean (`zig build abi -Dabi-write=true` diff reviewed) and
   `cargo test --release --test abi_conformance`.
2. `zig build test-cpu` + `zig build test` (snapshot/loaded shards; guard bands **on** for the
   final run — iterate at `INFERNO_GUARD_BANDS=0`).
3. **Identity gate** — `host/tests/prefix_cache_identity.rs`, real checkpoint, 4 ranks,
   `INFERNO_MTP_K=0`, greedy, digests on: prompt of 2–3 chunks (e.g. 20,000 ids);
   (a) cold `sequence()` + 16 steps; (b) open → park all blocks → close → reopen with a hit at
   block 2,048, at 8,192 and at 16,384 → same 16 steps. Assert **id-for-id equal** and
   `state_digest` equal at every position, with the tail chunk pinned (`prefill_tail_tokens`)
   and the hit clamped outside it. Also: a mismatching block falls back to the longest common
   prefix (not a wrong hit).
4. **Wall / TTFT arm** (6 samples + 1 warm-up, `tools/gpu-lock.sh`, void-checked): a 50 k prefix
   hit vs cold. Cold 50 k ≈ 8.3 s at 6,000 t/s; predicted hit = suffix prefill + one step.
   Report `cached_tokens` beside every number.
5. **Accounting**: after a 10-turn soak, `parked_bytes` equals Σ block bytes × ranks and the
   per-rank device cache bytes equal the core's own answer, to the byte. Refuse to admit a
   session whose blocks cannot fit (`429`/`400` with the budget in the detail).
6. **The identity-contract arm** (the prediction above): with `prefill_tail_tokens` pinned, a
   cached run and a cold run of the same prompt agree id-for-id; **without** it, record the
   top-1 disagreement rate over a fixed prompt set. If the pinned arm is *not* identical, D3
   comes back to the operator (§10).
7. **Restore-beside-decode arm** (the parking tier shares the 25 GB/s PCIe link with the expert
   tier): a 64 k restore (1.8 GB cluster, predicted ~70 ms) while another request decodes —
   report the decoder's ms/token delta. Prediction ≤ +5 %.

### Sizing

Two lane-nights: (a) the core ABI (checkpoint handle + KV export/import + tests + ABI regen),
(b) the Rust radix/session/parking + server extensions + gates.

### Risks

1. **The router's chunk discontinuity** (above) — the phase's first arm exists because of it.
2. **The checkpoint shadow allocation goes through `guards.allocate`, and the expert tier sizes
   its pool to every free byte at open.** This is the defect W6-MTP1 §4.3 already paid for
   (~15 slabs/rank per reserve point, because the reserve was taken after the tier opened).
   **Each checkpoint reserve must be taken at sequence open, before the prompt's forward opens
   the tier**, and the tier's pool must be planned against the checkpoint budget — otherwise a
   parked session costs pool slabs nobody priced. P1's plan item: fold checkpoints into
   `placement.zig`'s state terms.
3. **A 2,048-token block is 13.9 MiB/rank (55.5 MiB across four ranks) and comes out of the
   expert pool** (5.0 slabs/rank) — the device cache and the slots compete at the same rate.
   Parked instead: one 262 k session is 7.4 GB of host RAM and **a 64 k session is 1.8 GB**
   (D4, and the PLE n-gram table already holds 47.7 GiB of 60 GB DDR4).
4. The prefix key must include the image hash: two different images produce *identical*
   `image_pad` token ids (the template emits one `<|image_pad|>` per image, expanded by the
   processor), so a token-only key would serve the wrong prefix.
5. An evicted block's KV rows are still in the arena; nothing may read them without an import —
   the core's epoch/written guard is what makes a missing import loud (`snapshot.zig`'s
   `epochs.Sealed`).

---

## 5. P2 — concurrency slots (N resident sequences)

### Scope

**Core (the state/arena rework — unavoidable, and the whole cost of this phase):**

| today | needed |
|---|---|
| `Model.sequence_open: bool`; `sequences_max = placement.rank_count` (4 cells, **one open at a time**) | a slot table of `slots_max` (from the plan), every sequence call taking a `slot` |
| `State.length: u32` — one cursor | per-slot `length` |
| `LayerCache.gdn: ?GdnCache` — one per layer (29–36 MB/rank) | per slot per layer (4 slots = 116–144 MB/rank: **cheap**, 10–13 slabs each) |
| `arena_length = context_tokens` rows, one KV/indexer arena, addressed by absolute position | the same carve **partitioned into N per-slot regions** with a per-slot row base plumbed through the attention/indexer kernels (ΣC = the carve; the aggregate budget *is* the carve) |
| one PLE conv ring + one `IdStream` (PLE rank) | per slot |
| one mRoPE cos/sin pair (position-addressed) | shared; a per-slot position base |
| MTP restore-point reserve ~15 slabs/rank | × N |

**Elastic KV** (a per-slot page map + growth) is **not** in P2 — the marginal cost of context is
per token (one 32 k of growth = 0.25 GB/rank = **92 pool slabs**), so a fixed partition at the
aggregate budget is the first cut and elastic is a later, separate change. (W4-CONC §4.)

**Rust (`host/src/serve/`)**: slot table, scheduler loop — one `step` per decoding slot
round-robin, prefill chunks interleaved with **decode priority**, the widest chunk the plan
allows; admission `sum(slot_context) <= aggregate_context_budget`; preemption = a queued
prefill never preempts a decoder.

### Files

`core/src/model/{state,loaded,exec}.zig` (slot table, per-slot state, row bases),
`core/src/mem/placement.zig` (context budget terms, per-slot state bytes),
`core/src/{c_api.zig,abi/manifest.zig}` + regenerated ABI, `host/src/engine/loaded.rs` (slot
handle), `host/src/serve/{slots,scheduler}.rs` (new), `host/src/config.rs` (`slots`,
`aggregate_context_tokens`), `host/tests/concurrency_slots.rs` (new).

### Dependencies

P1's checkpoint/KV-export ABI; P3's per-slot draft state if MTP is on (see D5).

### The envelope the admission policy enforces (measured, W4-CONC)

| slots × context | ΣC | pool rank 0 | resident | 4-session working set | deficit | floor |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 262 k (today) | 262,144 | 3,773 | 4,253 | 1,399 (N=1) | 0 | 0 |
| 2 × 128 k | 262,144 | 3,773 | 4,253 | 2,478 | 0 | 0 |
| **4 × 32 k** | 131,072 | 4,133 | 4,613 | 4,523 | **0** | 0 |
| 4 × 64 k | 262,144 | 3,773 | 4,253 | 4,523 | 270 | 4.3 slabs/token |
| 4 × 262 k | 1,048,576 | 1,608 | 2,088 | 4,523 | 2,435 | 38.6 |

**Default `aggregate_context_tokens = 131,072`** (the zero-deficit row); 4 × 262 k is refused at
admission, not at an allocation failure.

### Gates

1. `zig build test` (state/loaded/exec shards) + `zig build abi` + `cargo test --workspace`.
2. **Identity at N=2 and N=4** — `host/tests/concurrency_slots.rs`, real checkpoint:
   each slot's greedy ids identical to the single-session control for the same prompt, and each
   slot's `state_digest` equal to the control's at the same position (this is the gate that the
   per-slot state does not cross-contaminate).
3. **The measurement W4-CONC could not take** (`no multi-session ms/token`), prediction written
   down **before** the arm, 6 samples + 1 warm-up, control reproducing 20.607 within 1 %:
   **at ΣC = 131,072 (4 × 32 k), past = 16, round-robin over 4 slots: per-forward ≤ 1.10 ×
   20.6 ms and aggregate ≥ 3.5 × 48.5 = 170 tok/s; at ΣC = 262,144 (4 × 64 k): per-forward
   +2 ms (the 4.3 slabs/token floor) and aggregate 160–180 tok/s.** If the per-forward cost
   rises more than 1.5×, the working-set floor is not the whole story and the phase reports it
   before the scheduler is tuned.
4. **Prefill beside decode** (re-run of the W4-CONC arm through real slots): the post-prefill
   decode burst ≤ +10 % (measured +8.7 % on the instrument).
5. Admission: Σ context over budget → 400 with the budget; 429 beyond `max_concurrent_requests`.
6. VRAM per rank after 4 slots == the plan ± 1 slab.

### Sizing

Three lane-nights: core slot state + kernel row bases (2), Rust scheduler + gates (1).

### Risks

1. **The kernels' row addressing.** `attn_*`, the indexer, `rope`, and the pooled-block
   arithmetic all address rows by absolute position; each one needs the per-slot base. A missed
   site is a cross-slot KV read — silent wrong output, not a crash. Mitigation: rule 7d — make
   the base part of the row type the kernels take, not a parameter someone can forget.
2. **The longer the context, the larger the working set** (the N=4 4,523-slab figure is a
   `past = 16` lower bound; the 232 k curve ran a 97–118 % pool miss rate for *one* session).
   The ΣC ≤ 131 k default is what keeps the measured row at zero deficit; a long-context
   4-session server is not a supported configuration yet.
3. **Rank 3 owns MTP's 909 slabs** (pool 3,678 → 2,769, resident 3,249 against a 4-session
   working set of 3,321) — see D5. MTP and a 4-session budget do not both fit.
4. The banded head's rendezvous and the hop gates make every forward a cluster-wide step: N
   slots are *interleaved forwards*, not parallel forwards. The scheduler's win is the interleave
   (prefill beside decode) and the admission order, not a batched MoE forward. A batched N-row
   MoE forward is a separate, unmeasured idea (W4-CONC §6).

---

## 6. P3 — MTP in the server

### Scope

* **Bind the draft module** (MTP-2 in flight, W7: 3,101 tensors / 2.70 GB; placement 258
  slabs/rank TP4+EP4 vs 974 replicated; **909 slabs on rank 3** when placed as one rank's) and
  **the draft pass** (`tokens == 1` through `exec.Model`'s kernels). Draft state is its own plan
  term (KV + indexer; **224 slabs at 262,144** measured in `mtp-acceptance` §8).
* **Per-slot draft state** — draft KV per slot at that slot's context, its own restore point.
* **Adaptive k per slot** from a rolling acceptance (EWMA of the last R rounds; start k = 3;
  `k = argmax_j (1 + Σ_{i≤j} p̂^i) / round_cost(j)` with `round_cost(j) = verify(j+1) + j·C_draft`;
  clamped to the core's `mtp_rows_max = k+1 ≤ 5`). A pure Rust policy, unit-tested without a
  device.
* **Emission per accepted token**: the accepted prefix is known after the verify
  (`Round::accept`), so the round's `emitted` ids are streamed as individual SSE deltas —
  *not* one chunk per round (the spec's TBD; default in §12). `usage.completion_tokens` counts
  emitted tokens.
* **Identity + rollback gates**: the assisted stream equals the unassisted stream id for id
  (greedy), and a rejected round's state equals the unassisted state (the rollback gate is
  already green: `41bbc88`).

### The arithmetic that sets P3's position (do not skip this)

Measured verify walls (rank 0, cold-pool arms, `w6-mtp1` §6): `verify(rows) ≈ 25 + 12.7·rows`
ms → k=1: 50.2, k=2: 64.1, k=3: 76.9, k=4: 89.2. Tokens per round `E = (1 − α^{k+1})/(1 − α)`:
A (α 0.914): k=3 → 3.52, k=4 → 4.2; B (α 0.606): k=3 → 2.20. `C_draft` is quoted at **2.1 ms
warm**, but that was measured **before W5-HEAD banded `lm_head` across four ranks** — 1.49 ms
of it was the whole 635.7 MB head on rank 3, now ~0.37 ms/rank plus a rendezvous, so
**C_draft ≈ 1.0 ms and must be re-measured** in the MTP-2 lane.

| Δ_row (marginal verify row) | k=3 round | ms/token (A) | tok/s (A) | vs 20.6 unassisted |
|---:|---:|---:|---:|---|
| 12.7 ms (today) | 76.9 + 3.3 = 80.2 | **22.8** | 43.9 | **worse** |
| 3.0 ms (W7-ROW target) | 37.0 + 3.3 = 40.3 | **11.5** | **87** | 1.79× |
| 4.0 ms | 41.0 + 3.3 = 44.3 | 12.6 | 79 | 1.63× |

So: **MTP in the server is a multiplier on Δ_row.** P3's gate is the identity and the emission
policy; its throughput gate is stated against whatever Δ_row W7-ROW delivers, and the phase is
only worth landing for speed once Δ_row ≤ ~5 ms.

### Files

`host/src/engine/mtp.rs` (+ `AdaptiveK`, per-slot acceptance stats),
`host/src/serve/slot.rs` (draft state per slot), `server/src/api/generate.rs` (multi-token
deltas per round), `core/src/model/{loaded,exec}.zig` + `core/src/mem/placement.zig` (draft
module bind, draft pass, draft KV/state terms — the MTP-2 lane),
`host/tests/mtp_server_identity.rs` (new).

### Dependencies

MTP-2 (draft module + draft pass) and W7-ROW (marginal row). P0's streaming path.

### Gates

1. `host/tests/mtp_verify.rs` (existing, k=1 and k=3) stays green — the rollback gate.
2. **`host/tests/mtp_server_identity.rs`**: greedy chat over HTTP, `INFERNO_MTP_K=3` vs k=0 on
   prompts A and B → the emitted id stream is identical token for token, and the SSE delta
   count equals the token count (per-token emission, not per-round).
3. **Throughput arm** (6 samples + 1 warm-up, control reproducing 20.607 within 1 %): assisted
   decode tok/s at k = 1..4 on A and B, quoted **with the measured Δ_row of the same tree**.
   Prediction to beat: at Δ_row 3.0 ms, ≥ 60 tok/s on A at k=3.
4. **Adaptive-k policy** unit test (no device): α = 0.95 converges to k=4; α = 0.3 converges to
   k=1; k never exceeds `mtp_rows_max − 1`; a slot's k does not affect another slot's.
5. Wrong-draft round: force a wrong draft → the stream is still the control's and the state
   digest equals the control's (the existing gate, driven through the server path).
6. `zig build abi` + `abi_conformance` if the draft pass changes the C ABI.

### Sizing

One lane-night after MTP-2 and W7-ROW land.

### Risks

1. **Rank 3's pool**: 909 slabs of resident draft experts against 3,678 (N=1, 262 k) → 2,769.
   At N=1 that is ample (1-session working set 1,399); at N=4 it does not fit (3,249 resident vs
   3,321). D5.
2. **`k > 1` acceptance is unmeasured** — only teacher-forced k=1 was measured (M1b not run).
   The geometric model above is an assumption; the MTP-2 lane owes the k>1 measurement.
3. `C_draft` re-measure after W5-HEAD (§ above).
4. The draft's restore-point reserve is ~15 slabs/rank **per sequence** (W6-MTP1 §8.1); with N
   slots it is N × 15. Fold it into the plan's state terms, not into an arm default.
5. Sampling + MTP: a round emits `drafted + 1` ids from **one** verify forward, whose rows were
   argmaxed — speculative decoding is greedy-only in this design (`speculate::Round` is a greedy
   rule). A `temperature > 0` request runs unassisted (k = 0) unless and until a rejection-sampling
   rule is built. State this in the API surface, not as a silent behaviour.

---

## 7. P4 — vision on CPU

### Scope

Transcribed from the checkpoint's own `vision_config` (read 2026-12-18):
`model_type qwen4_exp_vision`, `depth 27`, `hidden_size 1152`, `num_heads 16`,
`intermediate_size 4304`, `patch_size 16`, `spatial_merge_size 2`, `temporal_patch_size 2`,
`num_position_embeddings 2304`, `out_hidden_size 2560` (the text hidden size),
`hidden_act gelu_pytorch_tanh`. `image_token_id 248056`, `vision_start 248053`,
`vision_end 248054`. The checkpoint's `chat_template.jinja` renders **one**
`<|vision_start|><|image_pad|><|vision_end|>` per image — the expansion to
`(h/16/2)·(w/16/2)` `image_pad` tokens is the *processor's* job, i.e. ours.

* **Rust (`host/src/vision/`)**: decode a data URL / base64 JPEG or PNG → resize to the pixel
  budget (aligned to `patch × merge = 32`) → patchify (16×16, `temporal_patch_size 2`) →
  normalise → run the 27-layer tower on a dedicated CPU pool → project to 2560 →
  `grid_t` patch rows. Then expand the prompt's image placeholder into the computed number of
  `image_pad` ids and **splice the rows by position**.
* **Why Rust, not Zig**: the tower is 0.90 GB of host-side BF16 GEMM with no device memory, no
  kernel and no planner term; `core/`'s justification is pointer-shaped device unsafety and the
  host crate already owns the mappings and the tensor parse. Zig would be a second BLAS for no
  boundary benefit. (The splice is the only core change: an embedding-row override on
  `sequence_open`, §1.)
* **Token budget**: `num_position_embeddings` 2,304 bounds the grid; the pixel cap is derived
  from it (`2304 × 32 × 32 = 2.36 Mpx` at the ceiling) and is configurable lower. The image's
  token count is known before the request is admitted, so `max_context` is checked up front.
* **Caching**: the cache key carries the **image content hash** (P1); two requests with the same
  bytes hit; different bytes never share a prefix.
* **Bounds**: `max_images_per_request` (default 4), `max_image_pixels`, `vision_threads =
  nproc − 1` (**23 threads on this box**: `nproc` = 24 logical CPUs on the 12-core 5900X), a
  per-request CPU budget that queues or 429s.

### Priced first (this is the phase's gate 0)

**The tower's own bytes, from the manifest**: the deferred set is 3,595,888,608 B = MTP
2,698,026,496 B + **333 vision tensors, 897,862,112 B (0.90 GB BF16)** — `mtp-acceptance`
§1's reconciliation. (`plan.md` §3's "vision tower 0.68 GB" is low; use the manifest's number.)
That is ≈ **449 M parameters** = 27 layers × (`4·1152² + 2·1152·4304`) ≈ 15.2 M, plus the patch
embed and the merger — a **2-matrix FFN**, no gate, consistent with `gelu_pytorch_tanh`.

**The FLOPs**: 2 × 449 M = **0.90 GFLOP per patch token**, so

| patch tokens | pixel example | GEMM | at ~400 GFLOP/s f32 AVX2 on `nproc − 1` threads |
|---:|---|---:|---:|
| 256 | 512 × 512 | 0.23 TFLOP | **0.6 s** |
| 1,024 | 1024 × 1024 | 0.92 TFLOP | **2.3 s** |
| 2,304 | the `num_position_embeddings` ceiling (≈1536 × 1536) | 2.07 TFLOP | **5.2 s** |

(400 GFLOP/s is a conservative fraction of the AVX2 f32 FMA peak on the 12-core 5900X at
4.2 GHz; the weight stream itself is
only 0.90 GB / 40 GB/s = 22 ms and is not the term.) So the encode is a **seconds-per-image
TTFT term**, exactly as §4b says — and it is *before* the model's own prefill. **Measure it
before the phase is scheduled.** If the ceiling lands above ~5 s, cap the pixel budget (a
512×512 image is 256 tokens ≈ 0.6 s) and record that cap as the default rather than building
the tower at the ceiling.

### Files

New `host/src/vision/{decode,preprocess,tower,pool}.rs`; `host/src/template.rs` (image
placeholder expansion); `host/src/engine/loaded.rs` + `core/src/model/{loaded,exec}.zig`
(embedding-row override); `core/src/weights/manifest.zig` (`model.visual.` out of
`deferred_prefixes` → a `validateVision` like `validateMtp`); `server/src/api/chat.rs`
(`image_url` content parts); `host/Cargo.toml` (an image decoder — deliberate: it changes the
dependency graph `tools/invariants.py` reports, so update the recorded count);
`host/tests/vision_encode.rs` (new).

### Dependencies

P1's cache key (image hash). Nothing else. Independent of P2/P3.

### Gates

1. `zig build manifest` reconciles the vision tensors (**333 tensors, 897,862,112 B**) and
   `validateVision` refuses an incomplete tower — mirroring `validateMtp`.
2. **Tower numerics vs a Python reference** (`tools/ref-trace` or HF's processor): one image,
   per-stage relative error against the f32 reference, the same tolerance discipline as the text
   kernels; and end-to-end: a one-image prompt's first 8 greedy ids equal the reference's.
3. **Latency arm**: encode seconds per image at 256 / 1,024 / 2,304 patch tokens on `nproc − 1`
   threads (23 here),
   6 samples + 1 warm-up. Prediction: **0.6 / 2.3 / 5.2 s**.
4. **Identity + cache**: two requests with the same image bytes → second hits (`cached_tokens`
   covers the patch rows); different bytes → no shared prefix, asserted by the cache key.
5. `max_context` refusal with the image's token count included, before the encode.
6. `cargo test --workspace --release`; `tools/invariants.py` green with the new dependency count.

### Sizing

Two lane-nights (the tower + preprocess is the work; the splice is small once P1's cache key
exists).

### Risks

1. **Seconds per image.** The operator's CPU decision makes the encode a TTFT term; the pixel
   cap is the lever, and it must be measured, not assumed.
2. **No fused reference**: like `mtp.*`, `model.visual.*` has no HF oracle for this checkpoint
   shape unless the `-FP8` variant ships one; the authority would be vLLM's processor + tower
   (the path `mtp-acceptance` already took), transcribed and pinned by a per-stage test.
3. The processor's exact normalisation, patch ordering (`temporal_patch_size 2` for a still
   image) and mRoPE position assignment for the image tokens are **not** in the template —
   transcribe them from the reference processor; a wrong patch order is a silent quality loss.
4. Host RAM: the tower's 0.90 GB of BF16 weights stay mapped; do not copy them into a second
   buffer (the PLE table already holds 47.7 GiB of host RAM).
5. A CPU pool of `nproc − 1` threads contends with the tokenizer/HTTP workers and with the PLE gather's
   worker pool; put the encode on its own threads and never on a tokio worker.

---

## 8. P5 — observability, soak, trace replay, reliability, versioning

### Scope

* **Metrics (extend the existing registry)**: per request — queue wait, TTFT, TPOT, tokens/s,
  `cached_tokens`, `cache_hit`, `finish_reason`, MTP `accepted_drafts` / `emitted` / `k`;
  aggregated — requests/s, queue depth, per-slot context bytes, cache blocks resident/parked/
  evicted, hit rate, acceptance rate, per-rank busy, VRAM free per rank. `/v1/stats` JSON with
  the effective plan (context, ΣC, slots, chunk, cache budgets, MTP k) — the 400-with-detail
  contract needs the server to say what it actually has.
* **Agentic-session trace replay benchmark** (`tools/trace-replay/` or `host/src/bin/`): a
  recorded multi-turn agentic session (system prompt + tools 5–15 k, turns growing 10 k → 200 k
  with tool results, 0.5–10 k output each) replayed against the server; reports per-turn TTFT,
  cached_tokens, TPOT, and tokens/s. This is the *product* measurement; `perfbench` stays the
  engine measurement.
* **Soak**: hour-long, mixed greedy/sampled, cancellations, cache evictions, N slots, MTP on/off,
  with a leak check (VRAM free per rank, fd count, RSS, thread count).
* **Reliability**: rank-worker crash → every in-flight request fails with a 500 and a reason,
  `/healthz` red, **bounded restart** (at most R restarts in a window; a rank rebuild costs its
  load — the checkpoint load is the whole cost, so the policy states it); graceful shutdown
  (drain bounded by `drain_timeout_ms`, cancel the rest, release devices, exit 0); a hung
  forward is caught by the watchdog and treated as a crash.
* **Versioning**: `/v1/models` reports model id, quantisation, context, chunk, cache and MTP
  settings; `/healthz` reports the core version and the ABI version; a `/version` on the wire
  records the digest (`0fbd2d6b82aea526` is the prefill row digest of the current tree) so a
  served response can be tied to a tree.

### Files

`host/src/metrics.rs`, `server/src/api/{health,models,stats}.rs`, `host/src/serve/watchdog.rs`
(new), `tools/trace-replay/` (new), `host/tests/{soak,crash_recovery,shutdown}.rs` (new).

### Dependencies

P0 for the metrics and the worker; the benchmark is best after P1 (it must show the prefix cache
paying) and after P3 (decode rate).

### Gates

1. **Trace replay**: the harness's own report committed with its numbers (per-turn TTFT,
   cached_tokens, TPOT); the headline two are **prefix-hit TTFT** and **decode tok/s** (spec
   §12.10). Success criterion stated before the first run: prefix-hit TTFT ≤ 0.6 s for a 2 k
   suffix on a pinned 200 k session; decode ≥ 45 tok/s unassisted / ≥ 60 assisted on prompt A.
2. **Soak**: 1 h with no VRAM drift > 1 slab/rank, no fd or thread growth, RSS stable, zero 500s.
3. **Crash recovery**: kill rank 2's worker mid-request → the request 500s with a reason,
   `/healthz` red, restart bounded, `/readyz` green after the reload, the next request correct.
4. **Graceful shutdown**: SIGTERM with 3 in-flight → drained or cancelled within
   `drain_timeout_ms`, exit 0, devices released (`nvidia-smi` free VRAM returns).
5. Metrics contract test: every name documented in `server/README.md` exists and moves.

### Sizing

Continuous from P0; one lane-night for the benchmark + one for soak/crash/shutdown.

### Risks

1. A bounded restart of a rank is a **full reload** (132 GB mapped, 61 GiB into VRAM, measured
   4.39 GB/s in I-017a) — a restart is minutes, not seconds; the policy must say so rather than
   imply a hot spare.
2. Soak on the real checkpoint needs `INFERNO_SHARD_LOAD=1` and the whole box; it collides with
   every measurement rule (rules 9, 10, 36) — schedule it as its own window.
3. The trace replay's numbers are only comparable if the tree fingerprint and the config are
   recorded with them (`host/src/perf/fingerprint.rs` already does this for arms).

---

## 9. The four numbers that bound this plan

| bound | value | what it decides |
|---|---|---|
| **aggregate context per rank** | 7,620 B/token/rank; 1 × 262 k = 2 × 128 k = 4 × 64 k = 8 × 32 k | ΣC, not slots × context, is the budget; **ΣC ≤ 131,072** is the only zero-deficit 4-session row (4 × 32 k). **The resident prefix cache is deducted from the same budget** (7,104 B/token) — it is not free VRAM. |
| **rank 3** | MTP's 2.52 GB = **909 slabs**; pool 3,678 → 2,769 | MTP and a 4-session budget do not both fit (3,249 resident vs 3,321 working set). D5. |
| **host RAM** | 60 GB DDR4, of which the PLE n-gram table is **47.7 GiB resident** | parked KV shares what is left: a 262 k session is 7.4 GB, a 64 k session 1.8 GB across four ranks. D4. |
| **PCIe** | ~25 GB/s aggregate host↔device, ~6.7 GB/s per rank; 49 GB of expert traffic per 16 k prefill chunk | a 64 k restore ≈ 70 ms, a 200 k restore ≈ 230 ms — cheap beside a 35 s prefill, but it competes with the tier's fetch. Measure the arm, do not assume. |

Two derived terms every phase must quote rather than re-derive: **a 2,048-token KV block is
13.9 MiB/rank (55.5 MiB across four ranks)** and **a GDN checkpoint is 117 MB across the four
ranks** (8× a KV block) — which is what makes checkpoints a ladder and the KV blocks the cache.

---

## 10. Operator decisions (details in `srv2-plan-summary.md`)

| id | question | default (recommended) | override |
|---|---|---|---|
| **D1** | slots × per-slot context for v1 | **1 resident slot + FIFO queue** through P1/P3; then `slots_max = 4` with `aggregate_context_tokens = 131,072` (4 × 32 k, zero deficit) once P2 lands | 4 × 64 k now (accepts the 270-slab deficit, 4.3 slabs/token floor, ~+2 ms/forward) |
| **D2** | API surface | chat completions + completions; `logprobs`/`top_logprobs` yes (row already on host); stream **per accepted token**; `response_format`/JSON-schema grammar **out of v1**; Responses API deferred | Responses API in v1; or grammar-constrained decoding |
| **D3** | prefix-cache identity contract | **strict**: pin the tail chunk (`prefill_tail_tokens = 2,048`, +0.5 % on a long cold prefill) so cached == cold byte-for-byte; the clamp keeps a hit out of the tail chunk | loose (accept the NVFP4 router's chunk-form drift) — or a fixed fine chunk grid, which costs prefill throughput |
| **D4** | parked KV: where and how much | **host RAM only** in v1, `cache_host_bytes ≤ min(8 GiB, 25 % MemAvailable at start)`; disk spill out of v1. Measured today: `MemAvailable` 45 GiB of 62 GB, ~45 GiB of it buff/cache holding the 51.2 GB PLE table → 8 GiB fits but displaces ~8 GiB of that cache (a cold PLE gather on the evicted shards); **2–4 GiB is the polite default** (one parked 64 k session = 1.8 GB) | add a paged-KV NVMe tier (the SSD already holds the 51 GB PLE table) |
| **D5** | MTP versus the slot budget | **MTP on by default at N ≤ 2**; admission refuses the combination (MTP + 4 slots at 262 k context) rather than silently streaming the draft experts | MTP off for a 4-session server |

Defaults that do **not** need confirmation (they are in §12 of the spec as
`default (override: X)`): overflow → 400; localhost default + optional bearer token; reasoning
streamed as `reasoning_content` with a budget; `engine = local`; startup warm-up before
`/readyz`; the gate metrics (prefix-hit TTFT, decode tok/s).

---

## 11. Recommended next dispatches

1. **SRV-1** (in flight): finish P0 against its gate 2 (the recorded chain over HTTP) and gate 3
   (decode ≤ 22.5 ms/token, prefill ≥ 5,700 t/s).
2. **SRV-3 (P1 core)**: `sequence_checkpoint_*` + `sequence_kv_export/import` + the ABI regen +
   tests. Reserve the checkpoint shadows at sequence open, before the tier opens (risk 2).
3. **SRV-4 (P1 Rust)**: radix + session pinning + parking + `session_id`/`cache_key`, after
   SRV-3's ABI exists; its first commit is the identity gate's scaffolding, its second the
   identity-contract arm (D3's prediction).
4. **W7-ROW** (in flight) then **SRV-5 (P3)**: MTP in the server, gated on Δ_row ≤ 5 ms.
5. **SRV-6 (P2 core)**: draftable in parallel with SRV-4 (it touches `state.zig`/`loaded.zig`,
   not the cache), only *built* after D1/D5.
6. **SRV-7 (P4)**: gate 0 — measure the tower's seconds per image before committing to it.
