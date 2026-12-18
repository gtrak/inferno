# `inferno-server` — the Rust transport layer

The OpenAI-compatible HTTP surface in front of the Zig inference core. The hot
path (CUDA driver, kernels, scheduling, sampling) is `core/` in Zig; the
integration layer is `host/` in Rust; this crate is only the transport on top:
HTTP/SSE, and the CLI that starts it. Nothing here touches per-token compute or
model ownership.

```
server/src/        transport only, depends on inferno-host
  api/             axum handlers: chat, completions, cancel, models, health, metrics
  server.rs        AppState, bind, serve, drain, engine shutdown
  main.rs          the `inferno-server` binary, --probe / --version / --print-config
  lib.rs           re-exports the inferno-host modules this crate integrates
```

```
host/src/          inferno-host: integration and ownership, never axum
  engine/          the Engine trait, the Zig C ABI (ffi.rs), handles.rs, ZigEngine, MockEngine
  tokenizer.rs     tokenizer.json (HF `tokenizers`)
  template.rs      chat_template.jinja (minijinja) + tool-call parsing
  stop.rs          stop strings, matched on decoded text
  admission.rs     the max_concurrent_requests permits (429 beyond them)
  config.rs        TOML + INFERNO_* env + CLI, deny_unknown_fields
  metrics.rs       the Prometheus registry
  telemetry.rs     tracing subscriber setup
host/build.rs      runs `zig build` and links libinferno_core.a (this crate, not the server)
host/tests/fixtures/  the fixture model directory + chat-template goldens
```

## Quick start (no GPU)

`--engine mock` serves a deterministic engine that emits the tokenization of

> `inferno mock engine: one two three four five six seven eight nine ten.`

so the whole HTTP layer can be exercised on a laptop or in CI.

```bash
cargo run -p inferno-server --release -- --engine mock \
  --model-path ~/models/qwen38-flash-next-nvfp4 \
  --model-id qwen3.8-flash-next-nvfp4 --listen 127.0.0.1:8080
```

The real engine is `--engine local` (the default): `engine::LocalEngine` loads
the checkpoint over four in-process rank worker threads (the layer split
14/12/10/12) through the host crate's loaded-model API and serves one resident
sequence at a time from a FIFO queue. It copies ~52 GB into the four cards, so
it refuses to start unless `INFERNO_SHARD_LOAD=1` is exported, and `/healthz`
answers 503 until the load, the four rank workers and the startup warm-up are
done. The warm-up is one short prefill plus a few decode steps (`[warmup]`
below): the expert pools start empty, so without it the first request pays
~7 s of cold fetches while with it that cost is paid at boot, behind the 503.

```bash
INFERNO_SHARD_LOAD=1 cargo run -p inferno-server --release -- \
  --engine local --model-path ~/models/qwen38-flash-next-nvfp4 \
  --max-context 4096 --listen 127.0.0.1:8080
```

`--engine zig` is the C ABI of issue I-15; the core library does not export that
ABI yet, so it refuses to start with a clear message. `--engine mock` is the
CI/benchmark mode.

### Smoke commands

```bash
inferno-server --probe      # JSON device probe from the Zig core
inferno-server --version    # version of the linked core
inferno-server --print-config   # effective configuration, secrets redacted
```

## curl examples

```bash
# liveness / readiness / model list / stats
curl -s localhost:8080/health
curl -s localhost:8080/readyz
curl -s localhost:8080/healthz          # 503 until the engine is loaded and ready
curl -s localhost:8080/v1/models
curl -s localhost:8080/v1/stats         # counters, TTFT and TPOT as JSON

# buffered chat completion
curl -s localhost:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
        "model": "qwen3.8-flash-next-nvfp4",
        "messages": [{"role": "user", "content": "What is the capital of France?"}],
        "max_tokens": 32,
        "temperature": 0.0
      }'

# streaming chat completion (-N keeps curl from buffering the SSE body)
curl -N -s localhost:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
        "model": "qwen3.8-flash-next-nvfp4",
        "messages": [{"role": "user", "content": "Count to five."}],
        "max_tokens": 64,
        "stream": true,
        "stream_options": {"include_usage": true}
      }'

# a stop string and a tool schema
curl -s localhost:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "stop": ["\n\n"],
        "tools": [{
          "type": "function",
          "function": {
            "name": "get_weather",
            "description": "Current weather for a city",
            "parameters": {"type": "object",
                           "properties": {"city": {"type": "string"}},
                           "required": ["city"]}
          }
        }]
      }'

# legacy completion
curl -s localhost:8080/v1/completions \
  -H 'content-type: application/json' \
  -d '{"model": "qwen3.8-flash-next-nvfp4", "prompt": "Once upon a time", "max_tokens": 16}'

# cancel one in-flight generation by the id its response head carries
curl -s -X POST localhost:8080/v1/requests/7/cancel

# metrics
curl -s localhost:8080/metrics
```

The streaming body is `text/event-stream`, one `data: {json}` per delta, a final
chunk carrying `finish_reason`, an optional usage chunk, then `data: [DONE]`.

Every generation response carries `x-inferno-request-id` in its head — before
the first token, on the streaming paths too — and the completion's own `id`
(`chatcmpl-N`, `cmpl-N`) is the same number. `POST /v1/requests/{id}/cancel`
cancels that request: `200 {"request_id": N, "status": "cancelled"}` when it was
in flight, `404` when it was not. The cancelled request's stream ends by itself
with an in-band error document whose code is `cancelled` (the permit and the
slot are freed; `/v1/stats` counts it under `cancelled`, not `error`).

## Configuration

Precedence: defaults → `--config <file.toml>` → `INFERNO_*` environment →
command line. Nested keys use `__` in the environment
(`INFERNO_LOG__LEVEL=debug`). Unknown keys are refused at startup, so a typo can
never silently fall back to a default.

The one `INFERNO_*` name that is not a configuration key is `INFERNO_LOG`: like
`RUST_LOG` it sets the log filter (see `telemetry::init`) and is skipped by the
config layer, so `INFERNO_LOG=debug` turns up the verbosity without touching the
`[log]` section.

```toml
listen = "0.0.0.0:8080"
model_path = "/home/gary/models/qwen38-flash-next-nvfp4"
model_id = "qwen3.8-flash-next-nvfp4"
max_concurrent_requests = 8      # excess requests get 429 immediately
max_context = 32768             # the plan sizes the KV and recurrent state for it
engine = "local"                 # or "mock" (CI), "zig" (C ABI, I-15)
request_timeout_ms = 120000
drain_timeout_ms = 10000

[warmup]                         # the pass before /healthz turns 200
enabled = true                   # false skips it (INFERNO_WARMUP__ENABLED=false)
decode_steps = 4                 # decode steps after the prefill
# the prompt: default is prompt A (the published trace's first sixteen ids)
prompt_tokens = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472]

[log]
level = "info"                   # any tracing filter directive
format = "json"                  # or "pretty"

[metrics]
enabled = true
```

## Behaviour worth knowing

- **Backpressure**: `max_concurrent_requests` permits *are* the queue. A request
  that cannot take one gets `429` at once; nothing queues unboundedly.
- **Stop strings** are matched on the decoded text, never per token, and the
  stop text is never emitted — not even when it spans several tokens.
- **Client disconnect** (the SSE body being dropped) cancels the request in the
  engine and frees the permit; the engine's own cancel counter shows it.
- **Explicit cancel** is `POST /v1/requests/{id}/cancel` (see above); a
  non-numeric id is a `400`, an id that is not in flight a `404`.
- **Sampling** composes `temperature`, `top_k`, `top_p` and `min_p` in that
  order (three prefix cuts on the same ranked row, kept set = the shortest);
  `temperature = 0` is greedy and ignores the rest.
- **Graceful shutdown** on `SIGINT`/`SIGTERM`: stop accepting, wait up to
  `drain_timeout_ms` for in-flight requests, cancel whatever is left (a stream
  that would otherwise hold the process open), then `inferno_core_shutdown`. No
  forced kills.
- **Readiness** (`/readyz` and `/healthz`) follows the engine handle, not the
  tokenizer: the process can be alive and serving `/health` while both are 503,
  and the body names the engine's own reason (`the checkpoint is loading`, a
  load or warm-up failure, or a lost rank worker).
- **Tool calls**: the model's `<tool_call><function=…><parameter=…>` output is
  parsed from the buffered answer into OpenAI `tool_calls` (with
  `finish_reason: "tool_calls"`). Streaming carries the raw text as content
  deltas; no tool-call assembly is done mid-stream.

## Metrics

Prometheus text (0.0.4) at `/metrics`, names per the issue contract:

| metric | type | meaning |
|---|---|---|
| `inferno_requests_total{status}` | counter | `ok`, `client_gone`, `cancelled`, `timeout`, `error`, `rejected` |
| `inferno_tokens_generated_total` | counter | tokens emitted by the engine |
| `inferno_ttft_seconds` | histogram | submit → first token |
| `inferno_inter_token_seconds` | histogram | token-to-token latency |
| `inferno_queue_depth` | gauge | admitted requests waiting for their first token |
| `inferno_in_flight` | gauge | requests holding an admission permit |
| `inferno_engine_errors_total` | counter | engine failures |

Plus every `inferno_gpu_*` key the engine reports in its own `metrics_json`,
re-exported as a gauge.

## Tests

```bash
cargo test -p inferno-host            # unit tests of the integration layer
cargo test -p inferno-server          # unit + integration (mock engine, port 0)
cargo test --workspace                # both, as the gate runs them
bash tools/gate.sh                    # the project gate
```

- `tests/integration.rs` (18 tests) starts the server in-process on a random port and drives
  it over a raw socket: buffered and streamed answers must contain exactly the
  mock's scripted text, `max_tokens` must be honoured exactly, a stop string must
  truncate without leaking, the 429 must appear when the permit is taken, a
  dropped stream must cancel in the engine, an explicit `POST
  /v1/requests/{id}/cancel` must end the stream and free the permit (and an
  unknown id must be a 404), `/metrics` must carry the contracted names and a
  real histogram, and `/health`/`/readyz` must follow the engine.
- `tests/local_engine.rs` is the real-checkpoint engine test (guarded by
  `INFERNO_SHARD_LOAD=1` and `INFERNO_MODEL_DIR`, run alone under
  `tools/gpu-lock.sh`): the recorded greedy chain with the warm-up on, the
  flags, a stop string, a cancel that frees the slot, and a sampled run that
  replays for one seed and differs for another. Its `#[ignore]`d companion runs
  the same chain at the 262,144-token plan and prints that plan's memory.
- `tests/chat_goldens.rs` pins the chat template against Python `jinja2` (byte
  identical, all cases) and the prompt token ids against the real model
  tokenizer (needs `INFERNO_MODEL_DIR`, default `~/models/qwen38-flash-next-nvfp4`;
  it fails rather than skips when the tokenizer is absent).
- `host/tests/fixtures/make_fixtures.py` regenerates both fixture sets and records
  the provenance (renderer, tokenizer path, SHA-256 of tokenizer and template).
  The fixture model directory lives with `inferno-host` because the tokenizer and
  the chat template are its behaviour; the integration tests above consume it
  through `config.model_path`, the way an operator does.

## Notes on the engine boundary

`host/src/engine/ffi.rs` declares the C ABI of issue I-15 verbatim, including
the `flags` bits (`1` final, `2` error, `4` first token). `host/build.rs` looks
for those symbols in `libinferno_core.a`; while they are missing it compiles the
`not implemented` fallbacks in `host/src/engine/ffi_absent.rs`, so the crate
links and `--engine zig` fails with a message instead of a link error. The day
the core exports the ABI the fallbacks disappear without an edit.

`inferno-host` is the only crate that links the Zig archive; `inferno-server`
gets it through that dependency and must never name it directly. The handle ABI
check in `host/build.rs` is mandatory: a missing symbol fails the build with a
sentence rather than a linker error.
