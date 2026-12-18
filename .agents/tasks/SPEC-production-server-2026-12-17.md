# SPEC (v0.2) — inferno production server for agentic coding

Status: v0.1 (2026-12-17) → **v0.2 (2026-12-18)**: the §12 open questions are answered with
recommended defaults beside each question (the operator's originals are kept verbatim, never
overwritten), one new question is added (§12.11), and the build plan that consumes this spec is
`.agents/tasks/PLAN-production-server-2026-12-18.md` (phases P0–P5, gates, sizing, risks).
Summary of the five decisions that need the operator's confirmation:
`.agents/tasks/srv2-plan-summary.md`. Supersedes the `server/` README assumptions where they
conflict (the current crate is a transport shell with `MockEngine` only).

## 0b. v0.2 deltas (numbers that moved since v0.1, and what was added)

- **Decode baseline**: 22.79 ms/token (43.87 t/s) in v0.1 → **20.607 ms/token = 48.53 t/s**
  (`69bc7b1`, past = 16, 64 steps, banded `lm_head` + launch folds). Every gate in the plan
  quotes the 20.607 control, and the control must reproduce it within 1 %.
- **Prefill**: **6,006 t/s at a 16,384-token chunk**; the 232 k stream is 5,505 t/s average
  (voided on load) and the reported long number is 5,127 t/s at 65.5 k.
- **The MTP verify path is decode-form and green** (`41bbc88`): identity + rollback gates pass
  at k = 1 and k = 3; the `k+1`-row verify is `≈ 25 + 12.7·rows` ms and the **marginal row is
  12.7 ms, not the 2.4 ms projection** — which is what decides MTP's *position* in the plan.
- **The KV budget is aggregate** (7,620 B/token/rank) and the 4-session envelope is
  ΣC ≤ 131 k — §5/§9b now say so, and §6's cache sizing follows from it.
- **The prefix cache's identity guarantee is a decision, not a given**: the NVFP4 router is
  discontinuous under chunking (§12.11).
- **Split, binding**: *Zig is the engine; Rust is the business logic* — transport, scheduling,
  prefix cache, session management, sampling, stop strings, chat template, tool-call parsing,
  MTP round policy/adaptive k and metrics live in Rust; the Zig core is the device engine behind
  the existing `host/src/load` FFI. Plan §1 lists the four places where **new Zig ABI is
  unavoidable** and why.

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
  **v0.2 update**: the ABI is now `inferno_model_sequence_{open,step,verify,snapshot,restore,
  digest,close}_loaded` and `snapshot`/`restore` **are** used — by `engine::mtp::run_round`
  (one restore point per model, reserved at sequence open, captured before each verify round;
  `41bbc88`). `verify` takes `1..=k+1` rows (≤ 5). One consequence to design around:
  **every forward is a four-rank rendezvous** (the banded `lm_head` reduce + the hop gates),
  so all four rank workers step the same request in lockstep, and only the tail rank's `step`
  report carries the argmax (`verify` gives every rank the id).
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
  - **v0.2 recommended (D1, plan §P2)**: one resident slot + FIFO queue for v1; after the
    state/arena rework `slots_max = 4` with an **aggregate** `aggregate_context_tokens =
    131,072` (4 × 32 k, the only zero-deficit 4-session row). `Σ context ≤ budget` is the
    admission rule; 4 × 262 k is refused at admission. Override: 4 × 64 k now, at a 270-slab
    deficit (4.3 slabs/token floor, ~+2 ms per forward).
  - **v0.2 note on the 1.42 GB**: ~1.14 GB of that carve is chunk scratch (forward arena + PLE
    block + hop ring), one copy per rank however many slots; a slot's only private state is its
    GDN recurrence, 29–36 MB a rank (10–13 slabs).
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

**v0.2 recommended answers** (plan §P1; the study is in — §9b):

- **block size 2,048** tokens (override: 1,024 for finer sharing, at 2× the nodes). One block is
  **13.9 MiB/rank, 55.5 MiB across the four ranks** (KV 6,144 + indexer 960 = 7,104 B/token/rank;
  the mRoPE cos/sin tables are a function of position and are not stored).
- **what is stored**: the KV/indexer blocks are the cache (position-addressed, cheap). The GDN
  recurrence is **not** stored per block — it is 36/29/23/29 MB per rank = **117 MB per
  checkpoint across four ranks, 8× a KV block**. Checkpoints form a **ladder** (one per session
  turn end, one per `prefix_checkpoint_tokens` = 8,192 on the shared head); a hit restores the
  deepest checkpoint ≤ its boundary and re-prefills the tail (worst case 8,192 tokens = 1.4 s at
  6,000 t/s).
- **a prompt that is not a prefix of the cached one** → fall back to the longest common prefix
  (never a near-miss hit); a mismatching block is a cache miss, not a warning.
- **parked sessions live in host RAM, not on disk** (D4): a 262 k session is 7.4 GB across four
  ranks, a 64 k session 1.8 GB; the PLE n-gram table already holds 47.7 GiB of the 60 GB DDR4.
  Default `cache_host_bytes ≤ min(8 GiB, 25 % MemAvailable)` ≈ one parked 262 k session or four
  parked 64 k ones. Disk spill is an override.
- **restore is cheap beside prefill**: a 64 k restore moves 1.8 GB at ~25 GB/s aggregate ≈ 70 ms
  against 10.9 s of prefill; a 200 k restore ≈ 230 ms against ~35 s.
- **identity**: see §12.11 — the cache boundary and the prefill chunk grid interact.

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
  — or one chunk per round (TBD). **v0.2 default: per accepted token** (the round's emitted
  prefix is known after the verify, so `emitted` ids become `emitted` SSE deltas).
- Gate: assisted stream == unassisted stream id-for-id (greedy) under the same prompt.
  **v0.2: green** at k = 1 and k = 3 (`41bbc88`, `host/tests/mtp_verify.rs`), with the state
  digest equal at every position after both a fully-accepted and a rejected round.
- **v0.2 status (what the measurement changed)**: the verify is `≈ 25 + 12.7·rows` ms and the
  **marginal row is 12.7 ms** against a 2.4 ms projection, so at k = 3 the round is
  ~80 ms for 3.52 tokens on prompt A = **22.8 ms/token, slightly worse than the 20.6
  unassisted**. At W7-ROW's 3–4 ms/marginal row it is 11.5–12.6 ms/token (79–87 tok/s).
  **MTP is a multiplier on the marginal verify row; the server wiring is gated on Δ_row ≤ 5 ms.**
  `C_draft` was 2.1 ms warm *before* W5-HEAD banded `lm_head` (1.49 ms of it was the whole head
  on rank 3, now ~0.37 ms/rank + a rendezvous) → re-measure, expected ≈ 1.0 ms.
  Placement: 909 slabs on rank 3 (pool 3,678 → 2,769), draft KV 224 slabs at 262,144, and a
  ~15 slab/rank restore-point reserve **per sequence** — see D5: MTP and a 4-session budget do
  not both fit. Speculation is **greedy-only** (`speculate::Round` is a greedy rule): a
  `temperature > 0` request runs unassisted (k = 0) unless a rejection-sampling rule is built.

## 9. Observability, performance targets

- Metrics per request: queue wait, TTFT (prefill complete → first token), TPOT (ms/token),
  tokens/s, cached-token count, finish_reason; aggregated: requests/s, queue depth,
  KV used, cache hit rate, acceptance rate, per-rank busy.
- Targets (today's numbers, 16-id prompt, past 16): prefill 6,000 t/s steady (chunk 16,384),
  decode 22.79 ms/token (43.87 t/s) no-spec; with MTP wired k=3: ~11 ms/token (91 t/s
  projected, A). A 200 k prompt from cold: ~35–45 s; prefix-hit turn: TTFT ≈ suffix prefill
  + one decode step.
  **v0.2 correction**: the unassisted baseline is now **20.607 ms/token = 48.53 t/s**
  (`69bc7b1`, past 16, 64 steps); the 22.79 was an earlier tree. The MTP projection stands
  **only at a 2.4–4 ms marginal verify row**: measured at **12.7 ms** the k=3 round is
  ~22.8 ms/token (slightly worse than unassisted); at 3–4 ms it is 11.5–12.6 ms/token
  (79–87 tok/s, A). Prefill is 6,006 t/s at a 16,384 chunk; a cold 200 k prompt ~35 s at that
  rate; a prefix-hit turn on a pinned 200 k session ≤ 0.6 s (2 k suffix + one decode step).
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

## 12. Open questions for the operator — v0.2: recommended answer beside each

Format: the operator's original question is kept verbatim; the line under it is the
**recommended default**, with `override:` naming the alternative and what it costs. Where a
question needs the operator's confirmation before it is built it is marked **DECISION Dn** and
also appears in `.agents/tasks/srv2-plan-summary.md`. Unmarked answers are defaults the plan
builds on without asking.

1. **Concurrency** *(DECISION D1)*: how many simultaneous agent sessions should be
   live/resident (1, 2, 4?)
   and typical/max per-session context (32k? 128k? 262k?)?
   **default (override: 4 × 64 k now):** 1 resident slot + FIFO queue for v1; then
   `slots_max = 4` with `aggregate_context_tokens = 131,072` (4 × 32 k) after the P2 state
   rework. Measured: 4 × 32 k has zero residency deficit, 4 × 64 k is 270 slabs short, 4 × 262 k
   is refused. Typical per-session context 32 k, max 262 k on a single slot.
2. **API surface** *(DECISION D2)*: chat completions only vs Responses API; logprobs needed?;
   streaming granularity per token vs per verify round?
   **default (override: Responses API in v1; or grammar decoding):** chat completions +
   completions; **logprobs yes** (`top_logprobs` from the row already on the host for sampled
   requests; greedy adds one 993 KB D2H ≈ 0.17 ms); **streaming per accepted token** (an MTP
   round's emitted ids are individual SSE deltas); Responses API deferred; JSON-schema grammar
   out of v1.
3. **Caching** *(DECISION D4)*: session-pinned conversations vs pure content-hash prefix cache
   (or both); where can parked KV live (host RAM? disk?); how many parked sessions to keep?
   **default (override: add an NVMe paged-KV tier):** **both** — content-hash prefix cache plus
   `session_id` pinning; parked KV in **host RAM only**, budget `cache_host_bytes ≤ min(8 GiB,
   25 % MemAvailable)` (measured 2026-12-18: `MemAvailable` 45 GiB of 62 GB, ~45 GiB of it
   buff/cache holding the 51.2 GB PLE table, so **2–4 GiB is the polite default**); a parked
   262 k session is 7.4 GB across four ranks and a parked 64 k session 1.8 GB; disk spill out of
   v1.
4. **Structured output / tool calls**: is plain tool-call text parsing enough, or is
   JSON-schema constrained decoding wanted?
   **default (override: grammar-constrained decoding):** plain tool-call text parsing (already
   implemented: `host/src/template.rs` + `server/tests/tool_calls.rs`) plus the tool-call end
   token as a stop; JSON-schema grammar out of v1.
5. **Reasoning**: expose `reasoning_content` streaming and a thinking budget?
   **default (override: no reasoning channel, or an unbounded one):** yes — `<think>…</think>`
   split into `delta.reasoning_content` before content; `chat_template_kwargs.enable_thinking`
   and `thinking_budget` per request (default: thinking on, no budget cap, budget enforceable
   per request).
6. **Latency policy**: for concurrent sessions, prefill chunk size and interleaving
   policy (decode priority vs prefill priority), TTFT target?
   **default (override: prefill priority):** **decode priority** — a prefill burst is bounded and
   a decoder is serviced between chunks (measured: a 16 k prefill of another prompt costs the
   decoder +8.7 % burst wall and 0–6 slabs/step, median 2 of 140); prefill in the **widest chunk
   the plan allows** (16,384 shipped) because the prefill's own fetch traffic is paid per chunk
   (546 cold slabs per 512-token chunk). TTFT target: **≤ 0.6 s** for a 2 k suffix on a pinned
   200 k session (suffix prefill + one decode step); a cold 200 k prompt ≤ 45 s.
7. **Context policy on overflow**: hard 400 or truncate-and-continue?
   **default (override: truncate-oldest with a warning field):** hard **400** with
   `max_context` in the detail, checked before any forward; truncation stays out (it changes the
   prompt the client thinks it sent).
8. **Auth/network**: localhost only or LAN bind + token?
   **default (override: `--listen 0.0.0.0:8080` + required bearer):** localhost
   (`127.0.0.1:8080`) by default; an optional bearer token (`INFERNO_AUTH_TOKEN`) enables any
   other bind, and the server refuses a non-loopback bind without a token.
9. *(answered)* one process, async tokio front end + 4 rank worker threads (operator).
   Open: how many tokio worker threads / CPU cores for the vision CPU pool?
   **default (override: name the counts):** 4 tokio worker threads (the front end is transport;
   the four rank workers are dedicated OS threads and never tokio workers) and a **vision CPU
   pool of `nproc − 1` = 23 threads** on this box (`nproc` = 24 logical CPUs; separate from
   tokio and from the PLE gather pool).
10. **Priorities**: is prefix-hit TTFT + decode tok/s the top two metrics to gate on?
   **default (override: add a third, e.g. prefill tok/s at depth):** yes — **prefix-hit TTFT**
   and **decode tok/s** are the two gate metrics; prefill t/s and cache hit rate are reported
   beside them, never substituted.
11. **NEW in v0.2 — the prefix cache's identity contract** *(DECISION D3)*: may a
   prefix-cached turn differ from a cold run of the same request, given that the NVFP4 router is
   discontinuous under chunking (measured: 1 chunk vs 2×32 at 64 ids moves logits by 1.109; 3
   chunks drop natural-text top-1 to 8/10; the *state carry* is bit-exact)?
   **default (override: loose; or a fixed fine chunk grid):** **strict identity** — every prefill
   ends with a fixed-width tail chunk (`prefill_tail_tokens = 2,048`) and a cache hit is clamped
   outside it, so the prompt's last row is computed in the same forward form on both paths and
   the continuation is byte-identical. Cost: the tail 2,048 tokens pay a 2,048-wide chunk's
   expert traffic instead of riding a 16,384 chunk = **+171 ms on a 35 s cold prefill (+0.5 %)**,
   zero on the hit path. The first P1 arm measures this prediction; if it fails, this question
   comes back to the operator with the measured drift.
12. **NEW in v0.2 — MTP versus the slot budget** *(DECISION D5)*: MTP's resident draft experts
   are 909 slabs on rank 3 (pool 3,678 → 2,769) and a 4-session 262 k budget needs 3,321
   resident against 3,249 — **do not both fit**.
   **default (override: MTP off for a 4-session server):** MTP on by default at **N ≤ 2**,
   adaptive k per slot (start k = 3), and admission refuses the MTP + 4-slot/long-context
   combination rather than silently streaming the draft experts (+6.1 ms a draft pass).
