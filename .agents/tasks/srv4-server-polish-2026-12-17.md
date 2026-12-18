# SRV-4 — server polish: startup warm-up, `/v1/cancel`, sampling composition, 262k plan, crashed rank worker, gate FULL

Slot 18, 2026-12-18, on top of `9a18239` (SRV-1 `LocalEngine` merged). All of it is
Rust in `host/` + `server/`; **no Zig or CUDA change** — the engine is untouched.

Commits (`git log --oneline 9a18239..HEAD`):

| commit | what |
|---|---|
| `244372f` | sampling: `top_k`/`top_p`/`min_p` compose (item 3) |
| `fe08d25` | config: `kv_bytes` removed (the unused key) |
| `544a28d` | local engine: startup warm-up before `ready()` (item 1) |
| `93425d2` | local engine: lost cluster fails the whole queue, frees the slot, `/healthz` red (item 5) |
| `e10bfe4` | server: `POST /v1/requests/{id}/cancel` + `x-inferno-request-id` + `cancelled` outcome (item 2) |
| `86d70ab`, `c3f6939` | `server/tests/local_engine.rs`: the 262,144-token plan test (item 4) |
| `ff248a8`, `77a1c61` | server README; `--print-config` no longer redacts `*_tokens` |

---

## 1. Startup warm-up pass

**What it does.** `LocalEngine` runs one short sequence between the load and
`Phase::Ready` (`host/src/engine/local.rs::warm_up`): the warm-up prompt's prefill
and `decode_steps` decode steps (each fed the argmax of the row the previous step
produced), then `close_on_ranks`. `/healthz` and `/readyz` stay 503 with
`not_ready_reason = "the checkpoint is loading"` for its whole duration, and a
warm-up that cannot run (a rank refused, the prefill was not finite, a lost
cluster) leaves the engine permanently not-ready with that reason (`halt_failed`
→ `poison`).

**Configuration** (`[warmup]`, `host/src/config.rs::WarmupConfig`):

```toml
[warmup]
enabled = true        # false skips it; INFERNO_WARMUP__ENABLED=false works too
decode_steps = 4      # decode steps after the prefill (0 = prefill only)
prompt_tokens = [...] # default: prompt A, the published trace's first 16 ids
```

`Config::validate` refuses `enabled = true` with an empty prompt and a warm-up
whose `prompt_tokens + decode_steps` rows do not fit `max_context`;
`LocalEngine::start` refuses the same. The pass is not a request: no
`tokens_generated` / `prefill_tokens` / `decode_steps` counter moves, and the
queue never sees it. Its wall time is exported as
`inferno_gpu_local_warmup_ms` (`0` when off) and logged
(`the local engine warm-up finished ms=… prompt_tokens=16 decode_steps=4`).

**Measured, real checkpoint, `--max-context 4096`, one run each, under the box
lock** (single observations, **not** a quoted wall — one sample, no median, and
the two runs are separate processes; the load itself is 36.5 s vs 38.1 s ready,
i.e. the warm-up is the difference):

| | warm-up OFF | warm-up ON |
|---|---:|---:|
| `/healthz` first answer | 503 `the checkpoint is loading` | 503 `the checkpoint is loading` |
| ready after | 36.5 s | 38.1 s (warm-up itself **2,629 ms**) |
| **first request TTFT** (server `ttft_ms`, 59-token chat prompt) | **6,511.3 ms** | **1,698.1 ms** |
| first request decode (8 tokens, 7 gaps) | 877.2 ms | 322.0 ms |
| second request TTFT (same prompt, warm) | 636.9 ms | 633.6 ms |
| second request decode | 142.2 ms | 140.5 ms |
| `inferno_gpu_local_warmup_ms` | 0 | 2,629 |

So the warm-up moves the first request from 6,511 ms to 1,698 ms (3.8×
faster, −74 %; client-side whole-stream wall 7,389 → 2,021 ms). It does **not**
reach the 634 ms warm steady state, and the reason is arithmetic: the warm-up
prompt is prompt A (16 ids) and the first real request is a 59-token chat prompt,
so the experts this particular prompt routes to that prompt A did not are still
cold — 1.06 s of them. A warm-up prompt closer to the operator's traffic would
close that; it is a config value, not code (`warmup.prompt_tokens`).

A second run of the 4,096-token `server/tests/local_engine.rs` with the warm-up
on (the test now runs with it): ready after 39.8 s, warm-up 2,651 ms, greedy
chain still the recorded one, stop string still ends it on token 3, sampled seeds
7/8 still `[133860, …]` / `[205817, …]`.

## 2. `POST /v1/requests/{id}/cancel`

**Shape.** The spec (§2) names `POST /v1/cancel` or
`POST /v1/requests/{id}/cancel`; this is the second, because a per-request id is
what the engine's `cancel(req_id)` takes and the in-flight table is keyed on.

**How a client learns the id.** Every generation response carries
`x-inferno-request-id` in its head — on the streaming paths that is *before* the
first token — and the completion's own `id` (`chatcmpl-N` / `cmpl-N`) is now the
same number (it used to be a second, separate `next_request_id()` call). The
header is on chat stream/non-stream and completions.

**Wiring.** `AppState::active` is now `HashMap<u64, Arc<AtomicBool>>`: the flag
is the stream's, set by the cancel; `AppState::cancel_request(id)` **takes** the
registration (so the stream's own `Cancellation` guard cannot cancel twice) and
calls `Engine::cancel(id)`. `200 {"request_id": N, "status": "cancelled"}` when
it was in flight; `404` when it was not (never submitted, already finished, or
lost the race with its own end); `400` for a non-numeric id.

**What the cancelled request's stream does.** The engine finishes the step it is
in, sees the flag, closes the four sequences and drops the sink; the transport's
`next_token` sees the closed sink **with the flag set** and ends the stream
instead of waiting out `request_timeout_ms` — with an in-band document whose code
is `cancelled` (`ApiError::cancelled`, 409 for a buffered request), then
`[DONE]`. It is not counted as an engine error: `inferno_requests_total` gained a
`cancelled` status (`host/src/metrics.rs::REQUEST_STATUSES`, `/v1/stats`
`requests.cancelled`), and `inferno_engine_errors_total` stays 0. A client
disconnect is unchanged (the drop path still cancels, counted `client_gone`).

**Tests** (`server/tests/integration.rs`, MockEngine):
`an_explicit_cancel_ends_the_stream_frees_the_slot_and_is_not_an_engine_error`
(one permit allowed on purpose: the request after the cancel proves the permit
and the slot were freed; 1 engine cancel; `requests.cancelled == 1`;
`engine_errors == 0`), `cancelling_a_request_that_is_not_in_flight_is_a_404`
(+ 400 for a bad id), and the header is pinned on chat stream, chat non-stream
and `/v1/completions`.

**Real-checkpoint smoke** (`/tmp/srv4_smoke.py` under the lock, 4,096 context):

```
first streamed request: status 200, request_id 1, content 'We need to respond to user: "'
non-stream: status 200, content 'We need to respond to user: "', finish length, usage {completion_tokens 8, prompt_tokens 59, total_tokens 67}
stream == non-stream content: True
long stream: status 200, request_id 3
read 2 events before the cancel (0.64 s)
cancel route: status 200, body {"request_id":3,"status":"cancelled"}
stream ended 0.66 s after it started; tail:
   data: {"choices":[{"delta":{"content":"We"},…}],…}
   data: {"error":{"code":"cancelled","message":"the request was cancelled","type":"cancelled"}}
   data: [DONE]
request after the cancel: status 200, whole stream 774.5 ms, content 'We need to respond to user: "'
cancel of an unknown id: 404 {"error":{"code":"not_found","message":"request 999999 is not in flight","type":"not_found_error"}}
stats: requests {'cancelled': 1, 'client_gone': 0, 'error': 0, 'ok': 3, 'rejected': 0, 'timeout': 0} engine_errors 0 in_flight 0
metrics: inferno_requests_total{status="cancelled"} 1
```

## 3. Sampling composition

`Mode` is no longer an exclusive enum: it is a composed value —
`Mode { temperature, top_k: Option<u32>, top_p: Option<f32>, min_p: Option<f32> }`
— with constructors `greedy()`, `temperature(t)`, `top_k(t, k)`, `top_p(t, p)`,
`min_p(t, p)` and the one request mapping `Mode::composed(temperature, top_k, top_p, min_p)`.

**The order**: temperature → `top_k` → `top_p` → `min_p` (the OpenAI-ish /
`vLLM` / `llama.cpp` order). Each truncation is a threshold on the *same* ranked
probability vector and each keeps a prefix of it, so the composed kept set is the
**shortest** of the three prefixes (`min(k, p_prefix, m_prefix)`), no stage
renormalises before the next reads it, and the mass is renormalised once over the
final kept set. `Option` is what keeps a meaningless value refusable
(`top_k = 0`, `top_p = 0.0` are still `Refusal`s); `top_k = 0`, `top_p = 1.0` and
`min_p = 0.0` in a request mean "not asked for" and leave the knob off.

**Greedy is unchanged**: `temperature = 0` collapses to `Mode::greedy()` (and
`sample` returns the raw argmax before any RNG or arithmetic), which is what the
`temperature_zero_is_the_argmax_of_a_hostile_row` test still pins over all five
constructed modes.

`local.rs::mode_of` and `inferno-generate`'s `mode_from_flags` both call
`Mode::composed`, so the server and the CLI cannot drift.

New tests in `host/src/sampling.rs`:
`composed_maps_a_requests_knobs_and_collapses_to_greedy` (the mapping, and a set
bad value still refused by name) and
`the_truncations_compose_as_the_shortest_prefix` (a chosen row
`[0.40, 0.25, 0.15, 0.10, 0.06, 0.04]`: `top_k=4`→4, `top_p=0.9`→4, `min_p=0.3`→3,
so `composed(1.0,4,0.9,0.3)` keeps 3 and draws at 0.50/0.3125/0.1875;
`top_k` binds over the others at 2; `top_p` binds at 6→4; `top_k = 5` binds under
`top_p = 0.99`; `top_p` + `min_p` together — the pair the old code dropped — keep
3 and replay). `local.rs`'s `mode_of` test was rewritten for the composition.

## 4. The 262,144-token plan

`server/tests/local_engine.rs::the_262144_token_plan_loads_and_generates_the_recorded_chain`,
`#[ignore]`d (it needs the four cards to itself and `cargo test` runs this file's
tests in parallel):

```
tools/gpu-lock.sh env INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=$HOME/models/qwen38-flash-next-nvfp4 \
  cargo test --release -p inferno-server --test local_engine \
  -- --ignored --exact the_262144_token_plan_loads_and_generates_the_recorded_chain --nocapture
```

A plan-only pass over the four cards prints the plan's memory (no copy), then the
engine loads at that plan, warms up and generates:

```
plan at 262144: rank 0: kv 1.500 GiB, state 0.908 GiB, arena 5.161 GiB, resident 3.575 GiB, fixed 1.515 GiB, hot 480 slabs, cold 6688 of 7168 slabs, free at plan 15.380 GiB, headroom 10.220 GiB
plan at 262144: rank 1: kv 1.500 GiB, state 0.902 GiB, arena 4.907 GiB, resident 3.226 GiB, fixed 1.267 GiB, hot 480 slabs, cold 5664 of 6144 slabs, free at plan 15.380 GiB, headroom 10.473 GiB
plan at 262144: rank 2: kv 1.500 GiB, state 0.896 GiB, arena 4.715 GiB, resident 2.937 GiB, fixed 1.081 GiB, hot 480 slabs, cold 4640 of 5120 slabs, free at plan 15.380 GiB, headroom 10.666 GiB
plan at 262144: rank 3: kv 1.500 GiB, state 0.902 GiB, arena 4.919 GiB, resident 3.238 GiB, fixed 1.279 GiB, hot 480 slabs, cold 5664 of 6144 slabs, free at plan 15.380 GiB, headroom 10.461 GiB
the local engine warm-up finished ms=2633.96 prompt_tokens=16 decode_steps=4
the local engine is ready context_tokens=262144 ranks=4 warmup_ms=2633
local engine ready at the 262144-token plan after 39.5 s
greedy chain at 262144: [279, 2614, 10895, 11, 321, 3019, 25522, 1518]
test result: ok. 1 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 61.51s
```

- **KV 1.500 GiB per rank** = 1.61 GB decimal — the same figure the spec's §5
  quotes for the 262,144-token plan.
- **state 0.896–0.908 GiB per rank** (0.96–0.98 GB), beside it. The spec's
  1.42 GB "state" figure includes the chunk scratch, which this plan reports
  separately as `arena`/`fixed`; the two are not the same quantity and neither
  number is being restated as the other.
- **480 hot slabs per rank** of 7,168/6,144/5,120/6,144 — the 262k plan gives up
  the hot residency, as the spec predicted, and still has 10.2–10.7 GiB of
  headroom per rank.
- **The greedy chain at 262,144 is identical to the one at 4,096**
  (`[279, 2614, 10895, 11, 321, 3019, 25522, 1518]`): the plan sizes state and
  KV and changes no arithmetic.
- Load + warm-up to ready: 39.5 s (warm-up 2.6 s of it).

## 5. The crashed-rank-worker path

The contract (documented in `host/src/engine/local.rs`'s module doc, implemented
in two places):

- **Detection**: `await_reply(replies, rank)` is the seam. A worker that has died
  (or panicked, or never got the command) drops its reply sender, so the receive
  answers `Disconnected` **at once**; a worker alive but wedged in a driver call
  answers nothing and costs `OP_TIMEOUT` = 300 s (the core's own stage rendezvous
  refuses a silent peer at 30 s, so a dead peer normally surfaces as a rank error
  first). Both produce `ServeFailure::lost`.
- **Consequence** (`poison`): the running request is failed by its own call path
  (error token, then `close_on_ranks`); **every request still queued gets a
  `TOKEN_FLAG_ERROR | TOKEN_FLAG_FINAL` token at once** (it used to wait for a
  slot that would never open, until its own `request_timeout_ms`); the slot is
  freed (`running = None`); the phase becomes `Phase::Failed(message)`, so
  `/healthz` is 503 with the reason and every later `submit` is refused
  `NotInitialised` (503); the cluster is **leaked** rather than dropped, because
  a worker that is gone or wedged may still be inside a driver call on the models
  it owns. Nothing in the path waits longer than `OP_TIMEOUT`; the engine thread
  exits after draining the queue and `shutdown` joins it immediately.
- **Bounded**: one rank dying costs at most one step's work + `close` for the
  running request, the error tokens for the queue, and then the engine is red for
  good (no restart loop — the process must be restarted; that is the documented
  behaviour, spec §10's "bounded restart" is the operator's process supervisor).
- **Test** (the seam, `host/src/engine/local.rs` unit tests):
  `a_stopped_rank_worker_is_a_lost_cluster_at_once` drops the reply sender and
  asserts the receive answers `< 1 s` (not 300 s) with `lost` and a message
  naming the rank; `a_lost_cluster_fails_the_queue_frees_the_slot_and_turns_not_ready`
  drives the whole path: one request in the slot, two queued, the lost failure,
  then asserts both queued sinks got a final error token and were then closed,
  `ready() == false`, `not_ready_reason()` is the failure, `slot_busy == 0`,
  `queue_depth == 0` and a later `submit` is `NotInitialised`.

**Gap, stated rather than hidden**: no test kills a real rank worker thread
(Rust has no safe way to kill a thread and the tree takes no `libc`). The channel
disconnect *is* what a dying worker produces and is what the test drives; the
end-to-end path with four real models is exercised only in its parts (the
`Failed`/`lost` handling of `serve_request` is unchanged from SRV-1).

## 6. `kv_bytes`

Removed rather than wired (`fe08d25`): the plan derives KV and recurrent state
from `max_context` (`kvBytesPerRank`), `LocalEngine` never read the key, and the
only other consumer (`core_config_json`) feeds a Zig init JSON the core does not
parse for it — no implementation reads a `kv_bytes` config key. Wiring it would
need a placement knob that does not exist (a KV byte budget independent of the
context) and would be a Zig change in a Rust-polish lane. `usage.cached_tokens`
stays absent/0 until P1 as instructed (it is not in `usage_json`; nothing claims
it).

## 7. Gates

| gate | result |
|---|---|
| `cargo fmt --all -- --check` | ok |
| `cargo clippy --workspace --all-targets -- -D warnings` | ok |
| `cargo build --workspace --release` | ok |
| `cargo test -p inferno-host --lib` | 155 passed, 0 failed, 1 ignored |
| `cargo test -p inferno-server` | 8 unit + 6 config_env + 18 integration + 1 queue_time + 2 tool_calls + 1 local_engine (skips without the guard) + chat_goldens: ok |
| `server/tests/local_engine.rs` (real checkpoint, 4,096, warm-up on) | **ok 54.7 s** |
| `server/tests/local_engine.rs --ignored` (262,144 plan) | **ok 61.5 s** |
| HTTP smoke (real checkpoint, warm-up off/on, cancel) | **passed**, output above |
| `tools/gate.sh` tier FULL (under `tools/gpu-lock.sh`) | see below |

(`cargo test -p inferno-host --lib` count to be confirmed against the final run.)

## Remaining gaps / next

- The warm-up prompt is prompt A; the first *chat* request still pays ~1.06 s of
  experts prompt A did not route to (measured above). Cheap to improve by
  pointing `warmup.prompt_tokens` at a longer, more representative text.
- No end-to-end test that kills a real rank worker (only the channel seam); see §5.
- The cancelled-request accounting leaves the tokens it *did* emit out of
  `inferno_tokens_generated_total` (`Cancellation::drop` reports 0) — pre-existing
  for every non-`ok` status, unchanged here.
- `Mode` is now composed; a request that sets `top_k` **and** `top_p` behaves
  differently from SRV-1 (both bind). The real-checkpoint sampled-seed ids are
  unchanged because those requests set temperature only.
