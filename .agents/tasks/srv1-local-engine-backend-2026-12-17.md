# SRV-1 — the real engine backend for `inferno-server` (`LocalEngine`)

Slot 16, 2026-12-18. Commits on top of `9df2240`:
`1c1d58c` (LocalEngine + server wiring + tests), `70b45dd` (core
`SequenceOpenReport.all_finite` fix for a layer split + test tolerances),
and the commit that carries this note.

## What was built

`host/src/engine/local.rs` — `LocalEngine`, the `Engine` trait over the real
checkpoint, one process, four dedicated rank worker threads, layer split
14/12/10/12, over the existing loaded-model API (no new C ABI):

- **Load** (`open_cluster`): `Session::open(dir, max_context)` →
  `DeviceSession::open(0..4)` → `load_with(&mut plan, dir,
  &LoadOptions::layer_split(context), &mut devices)` → one `LoadedModel::open`
  per rank → `LoadedModel::connect_cluster(&mut models)`. Guarded by
  `INFERNO_SHARD_LOAD=1` (refused synchronously, before any device opens). The
  directory is the configured `model_path` (`--model-path` /
  `INFERNO_MODEL_PATH`); the server does not read `INFERNO_MODEL_DIR` (that is
  the test/CLI variable).
- **Four rank workers** (`rank_main` / `serve_sequence`): one dedicated OS
  thread per rank, each owning that rank's `LoadedModel` (handed over as a
  `RankModel` pointer; `RankCluster::drop` joins all four before the models
  drop, in the ABI's order models → devices → plan). Commands are an enum —
  `Open{prompt, gather}` / `Step{token, gather}` / `Close` / `Shutdown` — and
  **every command gets exactly one reply**, so an early failure cannot
  desynchronise the four channels.
- **One engine thread** (`engine_thread`): loads the checkpoint on a background
  thread (so `/healthz` is 503 while it does), then serves a FIFO queue **one
  resident sequence at a time**. Per request: `Open` on all four ranks (the
  collective prompt prefill through `LoadedModel::sequence` — its own chunked,
  cross-chunk-streaming prefill), then the decode loop. Greedy takes the tail
  rank's `StepReport::next_token` (the device argmax of the four gathered head
  bands — the same reduce `host/tests/real_ep.rs` pins); a sampled request asks
  for the full row (`Sequence::step_logits`, the collective band gather) and
  the tail's row is drawn from with `host/src/sampling.rs`. `Close` runs on
  every exit path, so the slot is always freed.
- **Stop surface**: `max_tokens`, the request's `stop_token_ids`, the
  tokenizer's EOS, `stop` strings matched on the incremental detokenized text
  (`StopMatcher` + `Tokenizer::decode_delta`), and the plan's context limit;
  precedence is `engine::generate`'s (stop id → stop string → budget → context).
  Flags: `TOKEN_FLAG_FIRST` on the first token, `TOKEN_FLAG_FINAL` on the last,
  `TOKEN_FLAG_ERROR` on failure.
- **Sampling**: `temperature = 0` is greedy; above zero `top_k` → `top_p` →
  `min_p` → temperature alone (the modes are exclusive in `Mode`).
  `Mode::MinP` (+ `Refusal::MinPOutOfRange`) was added to `host/src/sampling.rs`
  so `min_p` is honoured rather than accepted and ignored.
- **Cancellation**: `cancel(req_id)` removes a queued request (it never reaches
  the device) or flags a running one, read between steps (a step cannot be
  interrupted inside the core); a dropped sink also ends the loop.
- **Failure**: a rank answering `Failed` fails that request only (the sequence
  closes, the next request opens a new one); a rank that stops answering
  (timeout 300 s / dead channel) is a **lost cluster**: the request fails, the
  engine turns permanently not-ready, and `shutdown` leaks the cluster rather
  than dropping models a wedged thread may still drive.
- **Server wiring**: `EngineKind::Local` (the default; `--engine mock` stays
  for CI, `--engine zig` still refuses — I-15); `AppState::build` constructs it;
  `GET /healthz` (and `/readyz`) 503 until loaded+ready, with the engine's
  reason in the body (`Engine::not_ready_reason`); `GET /v1/stats` (requests by
  status, tokens, `ttft_seconds` / `tpot_seconds` as count/sum/mean, gauges,
  the engine's `metrics_json`); `/metrics` re-exports `inferno_gpu_local_*`;
  `/v1/models` unchanged. `GenerateRequest` gained `stop_strings`;
  `Metrics::snapshot()` reads the TTFT/TPOT sums out of counters tracked beside
  the histograms (`prometheus-client` compiles `Histogram::sum`/`count` only
  under its `test-util` feature).

## Two defects found and repaired on the way

1. **`SequenceOpenReport.all_finite` was 0 on every rank of a healthy layer
   split** (`core/src/model/loaded.zig`). `openSequence` compared its
   `layer_finite` against the whole 48-layer mask `(1 << 48) - 1`, while a
   stage's mask is its own scope's (`ForwardReport.all_finite` already compares
   against `scopeMask(state.scope)`). Replica / tp4 / ep are unaffected (their
   scope is the whole range). Fixed to `scopeMask(self.exec_model.state.scope)`
   and documented; `LocalEngine` checks the prefill's finiteness per rank and
   is what found it.
2. **`config::tests::every_environment_variable_the_tree_reads_is_a_config_key_or_registered`
   was already red at `9df2240`** on `INFERNO_DECODE_IDS` (host/src/bin/perfbench.rs)
   and `INFERNO_HYPER_READ_FUSED` (core/kernels/elementwise.zig, a const-string
   variable so the derived list misses it). Both registered in
   `FOREIGN_VARIABLES` (2 lines); verified red before the change by stashing.

Also observed in the smoke: `INFERNO_GPU_WAIT` (the lock script's own variable)
exported into the server aborts startup through `deny_unknown_fields` — the
discipline working; the smoke `unset`s it.

## Gates run

| gate | result |
|---|---|
| `zig fmt --check core/src core/build.zig` | ok |
| `cd core && zig build -Doptimize=ReleaseSafe` | ok |
| `cd core && zig build test-cpu` | ok 48.8 s |
| `cd core && zig build test-multi-ranks` | ok 113.9 s |
| `cargo fmt --all -- --check` | ok |
| `cargo clippy --workspace --all-targets -- -D warnings` | ok |
| `cargo build --workspace --release` | ok |
| `cargo test -p inferno-server` | 16 integration + 1 queue_time + 2 tool_calls + 6 config_env + unit: ok |
| `cargo test -p inferno-host --lib` | 152 passed, 0 failed, 1 ignored (pre-existing) |
| `cargo test -p inferno-host --test abi_conformance --test decode_loop --test load_conformance` | 10 + 7 + 4 ok |
| `tools/lane-gate.sh` (fast, under `tools/gpu-lock.sh`) | **passed** (zig fmt, core build, test-cpu, quad-rank, cargo fmt, clippy, cargo build --release) |
| `server/tests/local_engine.rs` (real checkpoint, `INFERNO_SHARD_LOAD=1`, under the lock) | **ok 62.7 s** |
| HTTP smoke (real checkpoint, under the lock) | **passed**, output below |

New tests: 5 unit tests in `host/src/engine/local.rs` (the mode mapping's
precedence, the stop policy's EOS/stop-id/stop-string/budget/context
precedence), 1 new + 2 extended in `host/src/sampling.rs` (`Mode::MinP`
distribution and floor, greedy collapse, refusals for `min_p` out of range),
2 in `server/tests/integration.rs` (`/healthz` 503→200 with a reason;
`/v1/stats` counters + TTFT/TPOT means + the null-mean cold case), and
`server/tests/local_engine.rs`.

## Real-checkpoint test output (`server/tests/local_engine.rs`)

Prompt A (the published trace's first 16 ids), 4,096-token context, layer split:

```
local engine ready after 41.6 s
greedy chain: [279, 2614, 10895, 11, 321, 3019, 25522, 1518]
stop string " the following instructions" ended the run after 3 token(s)
sampled seed 7: [133860, 101638, 71639, 145309, 156173, 162425, 100763, 34872]
sampled seed 8: [205817, 129321, 175477, 247073, 96457, 166907, 142675, 134407]
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 62.73s
```

Checked, in order: the greedy ids equal the recorded chain (`host/tests/real_ep.rs`)
with `FIRST`/`FINAL` flags and no error; a second request after the first
reproduces it; a stop string stops on the token that completes it; a cancel
mid-stream emits no final token and the request after it reproduces the chain;
sampling replays for the same seed and differs for another; the engine counters
move (tokens, completed, cancelled, decode steps) and `slot_busy` returns to 0.

## HTTP smoke (real checkpoint over `inferno-server --engine local --max-context 4096`)

```
healthz first: 503 {"reason":"the checkpoint is loading","status":"not_ready"}
healthz ready after 38.3 s: {"engine":"inferno-local 0.1.0","model":"qwen3.8-flash-next-nvfp4","status":"ready"}
readyz: 200
models: {"data":[{"context_length":4096,...,"id":"qwen3.8-flash-next-nvfp4","object":"model","owned_by":"inferno"}],"object":"list"}
chat finish_reason: length usage: {'completion_tokens': 8, 'prompt_tokens': 56, 'total_tokens': 64}
chat content: 'We need to respond to user: "'
stream events: 12, finish_reason: length, usage: {'completion_tokens': 8, 'prompt_tokens': 56, 'total_tokens': 64}
stream == non-stream content: 'We need to respond to user: "'
completion finish_reason: length usage: {'completion_tokens': 8, 'prompt_tokens': 4, 'total_tokens': 12}
completion text: ', in a magical land called Schoolville'
completion stream == non-stream: ', in a magical land called Schoolville'
inferno-generate --raw ids: [11, 303, 264, 22960, 4128, 2512, 5833, 7669]
inferno-generate text: ', in a magical land called Schoolville\n'
inferno-generate == /v1/completions greedy continuation: True
cancelled stream got 16 SSE events before the client left (client walked away at 2 s of a 512-token stream)
request after the cancel: 'We need to respond to user: "'
request after cancel succeeded in 840.6 ms   (a pinned slot would have waited for 512 tokens)
server exit status on SIGTERM: 0   (drain, engine shut down 3.4 s after the signal)
```

`/v1/stats` after the smoke (also the `/metrics` Prometheus text):

```
requests: ok 5, client_gone 1, rejected/timeout/error 0
tokens_generated: 40
ttft_seconds:    count 6,  sum 10.149 s, mean 1.692 s
tpot_seconds:    count 49, sum 4.563 s,  mean 93.1 ms
engine_metrics:  decode_steps 50, prefill_tokens 232, requests_completed 5,
                 requests_cancelled 1, tokens_generated 55, slot_busy 0, ready 1
queue_depth 0, in_flight 0, engine_errors 0
```

Per-request lines from the server log (smoke observations, **not** a quoted
wall — one run, no median/fingerprint/cache-warmth quoted):

| request | TTFT | decode (8 tokens = 7 gaps) |
|---|---:|---:|
| first chat (cold pool) | 7,014.9 ms | 792.0 ms = 113 ms/token |
| chat again (warm, same prompt) | 685.3 ms | 145.2 ms = **20.7 ms/token (48 t/s)** |
| completions (new 4-token prompt) | 781.7 ms | 2,079.1 ms (cold pool again) |
| chat after the cancel | 284.6 ms | 146.2 ms = 20.9 ms/token |

The 20.7 ms/token warm greedy decode matches the recorded 22.79 ms/token
baseline; the 7.0 s cold TTFT is the first request paying the full cold expert
pool (no warm-up pass at startup yet, see gaps).

## Seams left for the next lanes (not built)

- **MTP**: the decode loop makes exactly one collective call per token
  (`step_on_ranks`) and `RankCommand` is an enum whose inner loop in
  `serve_sequence` is where a `Verify{ids}` arm goes (`Sequence::verify`,
  `k + 1` rows behind `INFERNO_MTP_K`, default 0). The accept rule is
  `engine::speculate::Round::accept` and `engine::mtp::run_round` takes a
  `&mut Sequence`; on a layer split every rank runs the same round in lockstep,
  and the tail's per-row ids are already broadcast by the banded head
  (`verifySequence`'s `head_rows` are on every rank).
- **Prefix cache**: the sequence is opened and closed in one place
  (`serve_sequence`) and nothing in `local.rs` assumes where the prompt begins.
  A Rust `PrefixCache` over `Sequence::{snapshot, restore}` replaces
  `open_on_ranks`'s whole-prompt prefill with restore + suffix prefill. The
  observability to add with it: `usage.cached_tokens` (not in `usage_json`
  today) and a cache hit-rate metric.

## Remaining gaps

- **No warm-up pass before ready** (spec §2). The first request pays the cold
  expert pool: 7.0 s TTFT vs 0.69 s warm. A short prefill+decode at startup
  would make the first real request warm; it costs one sequence open at boot.
- **One resident sequence, no batching** (v1 by design). `priority` on
  `GenerateRequest` is ignored; the queue is strict FIFO.
- **No `/v1/cancel` HTTP endpoint.** Cancellation works through the transport's
  `Cancellation` guard (client disconnect, request timeout) and `Engine::cancel`;
  an explicit HTTP cancel route is not wired (spec §2 lists it).
- **Sampling pays the full-width host sort** (`sampling.rs`: 18 ms at 248,320
  rows), so a sampled token is ~2× a greedy one at today's 20.7 ms/token. The
  device-side top-k is the later lever, unchanged by this lane.
- **`top_p` and `min_p` are not composed**: `Mode` is exclusive, so a request
  that sets both truncates by `top_p` only (documented in `mode_of`).
- **A crashed rank worker is handled (channel disconnect → lost cluster →
  `/healthz` red, all later submits 503) but not tested** with a deliberately
  killed worker.
- **The 262,144-token plan was not loaded.** The engine plans `config.max_context`;
  all real runs here used 4,096 (the recorded-chain context). A 32,768 or 262k
  plan fits by giving up hot slabs, and is untested.
- **`kv_bytes` is unused by `LocalEngine`**: the plan measures free VRAM itself
  (`load_with` passes zero entries). The config key stays for the Zig path.
- **`metrics_json` keys are gauges**: `inferno_gpu_local_requests_completed` and
  friends are exported as Prometheus gauges by `append_engine_metrics`
  (counters and gauges are rendered the same way there); a real counter type
  would need the transport to know the names.
