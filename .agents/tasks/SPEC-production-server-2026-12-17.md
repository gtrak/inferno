# SPEC (draft v0) — inferno production server for agentic coding

Status: draft for iteration with the operator, 2026-12-17. Supersedes the
`server/` README assumptions where they conflict (the current crate is a
transport shell with `MockEngine` only).

## 0. Target workload (agentic coding)

One operator, an agent loop like pi / Claude-Code / Codex CLI:

- Prompt = tool definitions + system prompt (~5–15 k tokens) + a conversation that grows
  every turn by a user message, an assistant turn (thinking + tool call), a tool result
  (file read/diff/command output) — **10 k → 200 k+ tokens**.
- Every API call re-sends the whole conversation (stateless client) → **prefix caching is
  the single most important feature**: a new turn should only prefill the suffix.
- Output: 0.5–10 k tokens/turn, mostly structured (code, JSON tool calls) → **high MTP
  acceptance** (α̂ 0.91 on our probe A).
- Multiple concurrent turns (sub-agents / parallel sessions) are the norm, not the exception.
- Cancellations are frequent (user interrupt, tool timeout).
- Latency: TTFT on a prefix-hit turn should be ~one decode step + suffix prefill; decode
  tok/s is the agent's felt speed; a 200 k prompt read from scratch takes ~40–60 s today.

## 1. Current engine capabilities (what the server can rely on)

- 4-card layer split (14/12/10/12), walk 2,048, hop depth 2, cross-chunk streaming; bf16 KV,
  NVFP4 experts, FP8 dense; 262,144-token context plan.
- Measured today: 232 k stream prompt 5,505 t/s avg (voided) / 65 k stream 5,127 t/s (reported)
  ≈ 6,000 t/s steady; decode **22.79 ms/token = 43.87 t/s** at past=16 without speculation;
  MTP measured (α̂ 0.914 / 0.606, U(2)=17, draft 2.1 ms) but **not wired**.
- Host is 100+ µs ahead per layer (host work 184 µs vs 482 µs device layer).
- Sequence ABI: `LoadedModel::sequence(ids)` per rank → `Sequence::step/step_logits`,
  `open_report()`; `inferno_model_sequence_*`; a sequence pool of `rank_count` slots per
  process; `reset()`; snapshots/restore ABI exists (`inferno_seq_snapshot`-style) but is not
  used by any driver yet.
- A single process can host all four ranks (perfbench does it with four threads, one
  `LoadedModel` per rank, P2P hop; `qualitygate` runs 4 replicas per card on 1 card).

## 2. Process / deployment shape

- **One process does everything (operator):** a single `inferno-server` binary — an async
  **tokio** HTTP/SSE front end (axum) and the 4 rank workers in the same process. The rank
  workers are dedicated OS threads (what perfbench does, with the hop's shared-memory
  gates); requests cross tokio→workers over channels, tokens come back over tokio
  broadcast/stream channels. No separate supervisor process, no FFI boundary in the request
  path beyond the host crate's existing `LoadedModel` calls.
- Config: TOML + `INFERNO_*` env + CLI (the existing `host/src/config.rs` registry);
  `deny_unknown_fields`; `--print-config` shows effective config.
- Listen: localhost TCP (default `127.0.0.1:8080`), optional bearer auth.
- Startup: load + plan + warm-up (one short prefill+decode to warm pools/clocks) before
  reporting ready; `/healthz` returns 503 until ready.
- Shutdown: drain in-flight (bounded grace), release devices, exit 0.
- Endpoints: `GET /healthz`, `GET /v1/models`, `GET /metrics` (Prometheus),
  `POST /v1/chat/completions` (stream + non-stream), `POST /v1/completions` (small),
  `POST /v1/cancel` (or `POST /v1/requests/{id}/cancel`), `GET /v1/stats` (JSON).

## 3. API — request/response contract

`POST /v1/chat/completions` (OpenAI-compatible):

- Request: `model`, `messages` (roles: system/user/assistant/tool; content string or parts),
  `tools` (function definitions), `tool_choice`, `max_tokens` / `max_completion_tokens`,
  `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop` (strings), `stream`,
  `stream_options.include_usage`, `logprobs`/`top_logprobs`, `response_format`
  (text / json_object / json_schema if we do grammar), `chat_template_kwargs`
  (`enable_thinking`, `thinking_budget`), and **extension**: `session_id` / `cache_key`.
- Response: `choices[]` with `message{role, content, reasoning_content, tool_calls[]}`,
  `finish_reason` (`stop` / `length` / `tool_calls` / `content_filter`), `usage{prompt_tokens,
  completion_tokens, cached_tokens, ...}`.
- Streaming: SSE `data: {delta}` chunks, `delta.reasoning_content` before content, optional
  `usage` final chunk, `data: [DONE]`; per-chunk granularity = one token (or one verify
  round's accepted tokens emitted together — TBD).
- Cancellation: client disconnect or explicit cancel → request aborted, slot freed.
- Errors: 400 invalid/context overflow (with `max_context` detail), 404 model, 429 busy/queue
  full, 503 not ready, 500 internal.

Open question for operator: exact API breadth — chat completions only, or also the OpenAI
Responses API? Are `response_format` grammars needed, or is tool-call formatting enough?

## 4. Chat template, tool calls, reasoning

- Template: `chat_template.jinja` via minijinja (`host/src/template.rs` exists); keep the
  Qwen3 system/user/assistant/tool markup and tool-call plain-text format exact.
- Parse the assistant's emitted text for tool calls (`<tool_call>…</tool_call>` or the
  model's actual format) into `tool_calls`; stop at the tool-call end token.
- Thinking: separate `reasoning_content` stream; budget/disable per request.
- Guided decoding (JSON-schema for tool arguments) — v1: out of scope unless operator asks.

## 4b. Vision — CPU-computed (operator)

- Input: OpenAI content parts `{"type":"image_url","image_url":{"url":"data:image/...;base64,..."}}`
  (also accept a local path under an allowed root). DECODE + resize/normalise + patchify on
  the **CPU**, then run the checkpoint's vision tower (`model.visual.*`, 333 tensors, deferred
  today) on the **CPU** too — SIMD threads, no GPU memory spent, no extra VRAM plan.
- Output: image embeddings projected into the model's hidden size and spliced in where the
  template's image placeholder tokens sit; token count per image known up front (needed for
  the context budget).
- Latency is a TTFT term (seconds per image, amortised: one encode per new image; a
  conversation turn that reuses an earlier image gets it from the prefix cache).
- Caching: the cache key includes the image content hash (or the post-encode token rows) —
  two requests with the same bytes hit; different bytes never share cached prefix.
- Bounds: max images per request, max pixels (downscale), per-request CPU budget (a worker
  pool shared with nothing else — the GPU ranks are separate threads).
- Open: which image formats / max resolution; whether CPU vision encoder is a Rust or Zig
  implementation; do images appear in multi-turn history as re-encoded embeddings or as
  placeholder ids whose embeddings are cached?

## 5. Scheduling, slots, batching

- **Slots**: N concurrent sequences resident. Each slot = one sequence's KV + recurrent state
  on every rank. Memory is the limit: the 262,144-token plan reserves 1.61 GB KV + 1.42 GB
  state per rank — one full-context slot per rank today.
  - Decide: (a) one full-context slot + queue (simple, serializes agents), or (b) elastic /
    smaller per-slot context budgets so 2–4 slots coexist (e.g. 4 × 64 k, growing on demand).
  - Operator question: how many concurrent agents should be live at once, and typical/max
    context per agent?
- **Queue**: FIFO (optional priority); admission `max_concurrent_requests` (429 beyond);
  request states: queued → prefilling → decoding → done/cancelled.
- **Prefill**: chunked (16,384-token chunks today; streamed slices). Policy for interleaving
  prefill chunks with decode steps of other slots (prefill priority vs decode cadence):
  bound a prefill burst to X chunks before servicing decoders.
- **Decode**: one step per token (or one MTP verify round when wired); round-robin across
  decoding slots; speculative k adaptive per slot from its recent acceptance.
- **Preemption**: a queued long prefill doesn't preempt a decoding slot (or preempt + resume
  from a snapshot if memory forces).

## 6. Prefix / conversation caching (the core feature for agentic use)

Requirements:

1. **Stateless prefix cache** — key: the exact token-id prefix (hash of the token id list per
   block, standard radix/block-hash design); on a request, find the longest cached prefix
   and restore KV/state up to it, prefill only the suffix.
2. **Session pinning** — with `session_id`, the conversation's KV/state stays resident
   between turns (no re-hash, no eviction while active); a snapshot is taken at the end of
   each turn so a later turn can resume.
3. **Storage & eviction** — KV snapshots per block in device memory up to a budget, then
   host RAM (parked conversations), LRU across sessions/blocks; optional disk spill (TBD).
   Memory accounting must be exact; hit rate + cached tokens in usage/metrics.
4. **Correctness** — a prefix-cached turn must produce a byte-identical continuation to the
   same request with no cache (greedy; seeded sampling identical) — the snapshot/restore
   ABI plus the KV being a pure function of the token prefix is the reason this can be
   asserted.
5. **Cost model** — a 50 k-token prefix hit turns a ~10 s prefill into ~0; a cached 200 k
   conversation costs only the new suffix.

**KV cache sizing is a function of concurrency and per-session context (operator):**
- **KV is an aggregate budget (measured, W4-CONC): 7,620 B per token of context per rank → 2.00 GB
  at 262k; 1×262k = 2×128k = 4×64k = 8×32k all cost the same 2.00 GB and 721 pool slabs.** The
  per-slot overhead beyond context is only its GDN state (29–36 MB). So concurrency × context is
  an admission / working-set question, not a KV one; the budget is per rank and summed over slots;
- the cache design (how many session snapshots, block size, eviction) follows from the N×C
  budget chosen in §9b — decide after the concurrency study reports;
- candidate modes to price: (a) elastic KV per slot growing from a small base up to the cap,
  (b) fixed per-session context budget (e.g. 4 × 64 k), (c) one full-context slot + queue.

Open questions (to re-ask after §9b): block size (e.g. 1,024 or 2,048 tokens), cache capacity, session count,
what to do when a session's prompt is not a prefix of the cached one (drop to longest common
prefix or full prefill), and whether parked sessions are in RAM or disk.

## 7. Memory and context model

- Per rank at load: KV 1.61 GB + recurrent state 1.42 GB (262,144 plan), arena, expert
  pools (3.9–4.8 k slabs), and on rank 3 the MTP layer (2.52 GB resident FP8 experts +
  dense) when wired.
- Context limit per request: 262,144; overflow → 400 (never a panic); optional policy
  "truncate oldest" is out (TBD).
- Context budget planning for multi-slot: see §5; elastic KV growth from a small initial
  allocation is the natural fit (basalt has elastic KV; we'd need the state carve to
  support growth).
- OOM safety: plan-time room check per rank; refuse to start if the config does not fit.

## 8. Speculation (MTP) — server-side requirements

- One MTP draft path on rank 3; verify window k+1 (k adaptive: 1–5); acceptance rule
  already in `engine/speculate.rs` (byte-identical greedy stream).
- Per-slot state: draft KV, acceptance statistics (rolling p̂), adaptive k (start k=3;
  drop to 1–2 on low acceptance, raise on high).
- Emission: accepted tokens can be streamed per token as they are verified (not per round)
  — or one chunk per round (TBD).
- Gate: assisted stream == unassisted stream id-for-id (greedy) under the same prompt.

## 9. Observability, performance targets

- Metrics per request: queue wait, TTFT (prefill complete → first token), TPOT (ms/token),
  tokens/s, cached-token count, finish_reason; aggregated: requests/s, queue depth,
  KV used, cache hit rate, acceptance rate, per-rank busy.
- Targets (today's numbers, 16-id prompt, past 16): prefill 6,000 t/s steady (chunk 16,384),
  decode 22.79 ms/token (43.87 t/s) no-spec; with MTP wired k=3: ~11 ms/token (91 t/s
  projected, A). A 200 k prompt from cold: ~35–45 s; prefix-hit turn: TTFT ≈ suffix prefill
  + one decode step.
- A benchmark harness that replays an agentic session trace (tool-heavy, 50–200 k context)
  so we measure the real use-case, not just `perfbench`.

## 9b. Concurrency viability: MoE residency and streaming under N sessions (operator asked)

We do not yet know whether N concurrent sessions is viable — the question is how the MoE
tier's residency (pool 3.9–4.8 k slabs/rank of 5.1–7.2 k tier slabs) and its PCIe streaming
degrade when N sessions' routes are live at once, and what that does to per-token time.
This is a measurement study first, a design input second.

**STUDY DONE (W4-CONC, note `.agents/tasks/concurrency-residency-2026-12-17.md`):**
- **N=1 today**: one sequence per rank (`sequence_open` + one `State.length` cursor) — N live sessions
  is not expressible yet; multi-session needs the state/arena rework.
- **Residency**: 4 sessions' decode routes = **36.85 distinct experts/layer** vs 10 (3.7×); their
  63-step working set is **4,523 slabs on rank 0** — fits the 4,096-ctx plan (5,126 resident),
  **exceeds the 262,144-ctx plan by 270 slabs** (4,253 resident) → 4.3 slabs/token floor there.
- **KV is an aggregate budget**: KV + indexer + mRoPE = **7,620 B per token of context per rank**
  (2.00 GB at 262k) → **1×262k = 2×128k = 4×64k = 8×32k cost the same 2.00 GB and 721 pool slabs**;
  per-slot overhead beyond context is only GDN state (29–36 MB). A context split is not a KV decision.
- **Prefill beside decode does not evict the decoder** (it evicts itself): after a 16k prefill of a
  different prompt the decoder pays 0–6 slabs/step (median 2 of 140) and +8.7 % burst wall; the
  prefill pays 546 cold slabs per 512-token chunk (1.53 GB/chunk, ~49 GB per 16k prompt). Shared
  LRU + `mass` victim already protects the decode set — no per-session pool partition.
- **Envelope**: N=4 needs ΣC ≲ 131k (4×32k) for the measured working set with no deficit; 4×64k
  sits at a 270-slab deficit; 4×262k must be refused at admission. Rank 3's MTP layer (2.52 GB =
  909 slabs) and a large session budget do not both fit on rank 3.
- Policy: shared LRU + `mass`, an **aggregate** per-rank context budget (not per-slot), decode
  priority on admission, prefill in the widest chunk the plan allows.

What to measure (done — kept for reference, a `perfbench`/harness arm, N = 1, 2, 4 sessions with distinct prompts):

1. **Per-step expert union** — the distinct (layer, expert) set a decode step touches with
   N interleaved sessions vs 1; predicted by the measured route equipment (within a session
   adjacent rows share ~3 of 10 experts, U(2) = 17; across sessions the overlap is unknown).
2. **Residency / miss traffic** — cold fetches/token, PCIe GB/step, pool miss rate per rank
   for N = 1, 2, 4 (decode-shaped, past = 16 and past = 4 k per session). The tier's own
   lines already report this per forward.
3. **Exposed streaming time** — `fetch span` / `exposed ms` per step as N grows; whether the
   fetches overlap compute or become the critical path.
4. **Per-token latency** — ms/token with N sessions round-robin (and, if N rows are batched
   into one verify-like forward, the batch form) vs the single-session 22.79.
5. **Prefill beside decode** — one session's 16 k chunked prefill while another decodes:
   does the prefill's broad expert selection evict the decoder's hot set (misses, exposed)?
6. **Per-session KV budget** — the 262,144-token plan is 1.61 GB KV + 1.42 GB state per
   rank, one full-context slot today; what N × C (slots × context) fits (elastic KV? smaller
   fixed per-slot context?).

Decision inputs: max N that keeps steady-state decode within X % of single-session; KV
budget table (N slots × per-session context); whether the tier pool must be partitioned per
session or shared LRU.

## 10. Reliability, determinism, testing

- Greedy determinism: temperature=0 → byte-identical tokens across runs and across the cache
  paths; seeded sampling reproducible.
- Failure modes: rank worker crash → fail all in-flight requests, `/healthz` red, bounded
  restart; request cancellation is cheap and leak-free; slots always freed.
- Tests: template/tool-call goldens; prefix-cache identity; cancellation; concurrency;
  context overflow; graceful shutdown; soaks with real checkpoint
  (`INFERNO_SHARD_LOAD=1` guarded).
- Versioning: `/v1/models` reports model id/quantisation/context; core version in `/healthz`.

## 11. Non-goals for v1

- Multi-model hosting, LoRA/adapters, multi-node, tensor-parallel (the layer split is fixed),
  grammar-constrained decoding (unless asked), batch request endpoints (embeddings), vision.
- Changing kernel arithmetic or quantisation defaults (quality gate KLD T=66 0.05482 stands).

## 12. Open questions for the operator (to resolve this draft)

1. **Concurrency**: how many simultaneous agent sessions should be live/resident (1, 2, 4?)
   and typical/max per-session context (32k? 128k? 262k?)?
2. **API surface**: chat completions only vs Responses API; logprobs needed?; streaming
   granularity per token vs per verify round?
3. **Caching**: session-pinned conversations vs pure content-hash prefix cache (or both);
   where can parked KV live (host RAM? disk?); how many parked sessions to keep?
4. **Structured output / tool calls**: is plain tool-call text parsing enough, or is
   JSON-schema constrained decoding wanted?
5. **Reasoning**: expose `reasoning_content` streaming and a thinking budget?
6. **Latency policy**: for concurrent sessions, prefill chunk size and interleaving
   policy (decode priority vs prefill priority), TTFT target?
7. **Context policy on overflow**: hard 400 or truncate-and-continue?
8. **Auth/network**: localhost only or LAN bind + token?
9. *(answered)* one process, async tokio front end + 4 rank worker threads (operator).
   Open: how many tokio worker threads / CPU cores for the vision CPU pool?
10. **Priorities**: is prefix-hit TTFT + decode tok/s the top two metrics to gate on?
