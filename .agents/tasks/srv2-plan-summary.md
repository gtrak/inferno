# SRV-2 summary — the five decisions the operator must confirm before they are built

Plan: `.agents/tasks/PLAN-production-server-2026-12-18.md` (phases, gates, sizing, risks).
Spec: `.agents/tasks/SPEC-production-server-2026-12-17.md` v0.2 (open questions resolved with
recommended defaults, the operator's originals kept visible).
Split, binding: **Zig is the engine; Rust is the business logic** (plan §1, including the four
Zig ABI additions and why each is unavoidable).

Phase order recommended: **P0 (SRV-1, in flight) → P1 prefix cache → P3 MTP → P2 slots →
P4 vision → P5 soak/reliability**. P0 and P1 can start on the defaults below; P2, P4 and the
MTP default should not be built until D1/D4/D5 are answered.

| # | decision | recommended default | override, and what it costs |
|---|---|---|---|
| **D1** | **How many concurrent slots, and how much context each?** Measured: the KV bill is *aggregate* — 7,620 B/token/rank, so 1×262 k = 2×128 k = 4×64 k all cost 2.00 GB/rank. The 4-session decode working set is 4,523 slabs on rank 0: **4×32 k (ΣC 131 k) fits with zero deficit, 4×64 k is 270 slabs short (4.3 slabs/token floor), 4×262 k must be refused.** | **v1 = 1 resident slot + FIFO queue.** After the P2 state rework: `slots_max = 4`, `aggregate_context_tokens = 131,072` (4×32 k), admission enforces `Σ context ≤ budget`. | **4×64 k now**: accepts the 270-slab deficit → ~4.3 slabs/token ≈ +2 ms per forward at N=4, and the long-context working set is a lower bound (measured at past = 16). **4×262 k**: refused; 1,608 pool slabs against a 4,523-slab working set. |
| **D2** | **API surface.** | chat completions + completions; `logprobs`/`top_logprobs` **yes** (the full row is already on the host for sampled requests; greedy adds one 993 KB D2H ≈ 0.17 ms); streaming **per accepted token** (not per verify round); `response_format` / JSON-schema grammar **out of v1**; OpenAI **Responses API deferred**. | Responses API in v1 (a pure-Rust translation layer, ~1 lane-night, nothing else changes); or grammar-constrained decoding (a Zig sampler change + KLD arm — the largest of the three). |
| **D3** | **What "byte-identical continuation" means for the prefix cache.** Measured (`plan.md` §7i): chunked prefill is bit-exact in the *state carry* but **not** in the logits — the NVFP4 router is discontinuous (1 chunk vs 2×32 at 64 ids moves logits by 1.109; 3 chunks drop natural-text top-1 to 8/10). A cache restore shifts the suffix's chunk grid, so literal cold-vs-cached identity is not free. | **strict identity**: every prefill ends with a fixed-width tail chunk (`prefill_tail_tokens = 2,048`) and a cache hit is clamped outside it, so the prompt's last row is computed in the same forward form on both paths → cached == cold byte-for-byte. Cost **+171 ms on a 35 s cold prefill (+0.5 %)**, zero on the hit path. The phase's first arm measures the prediction. | **loose**: accept the router's chunk-form drift (cached and cold can differ at some positions). Or a **fixed fine chunk grid** (cached == cold always) — the expensive one: a 2,048-token chunk pays the expert tier's weight reads per chunk (cold fetch 95.7 µs/token at M=2,048 vs 11.96 µs/token at M=16,384). |
| **D4** | **Where may parked conversations live, and how many?** A 262 k session is 7.4 GB of KV across four ranks, a 64 k session 1.8 GB. Host RAM is 60 GB DDR4 and the PLE n-gram table already holds **47.7 GiB resident**. | **host RAM only in v1**, `cache_host_bytes ≤ min(8 GiB, 25 % of MemAvailable at start)`; measured today `MemAvailable` 45 GiB, ~45 GiB of it buff/cache holding the 51.2 GB PLE table, so **2–4 GiB is the polite default** (one parked 262 k session = 7.4 GB, one 64 k session = 1.8 GB); disk spill out of v1; both a content-hash prefix cache and `session_id` pinning. | **disk spill** (a paged-KV tier on the NVMe that already holds the 51 GB PLE table): buys many parked sessions at NVMe latency — a separate lane, and it competes with the PLE gather already streaming from that SSD. |
| **D5** | **MTP versus the slot budget.** MTP's resident draft experts are 2.52 GB = **909 slabs on rank 3**, whose pool falls 3,678 → 2,769 (−25 %): **3,249 resident against a 4-session working set of 3,321.** MTP and a 4-session 262 k budget do not both fit. | **MTP on by default at N ≤ 2**, `k` adaptive per slot (start 3, rolling acceptance); admission **refuses** the MTP + 4-slot/262 k combination instead of streaming the draft experts (streaming them costs +6.1 ms a draft pass). | **MTP off** for a 4-session server; or MTP on with `ΣC ≤ 131 k` only. |

## Also worth knowing (measured, not decisions)

* **MTP in the server is a multiplier on the marginal verify row, not free.** At today's
  **12.7 ms** marginal row, k = 3 gives **22.8 ms/token on prompt A against 20.6 unassisted** —
  slightly *worse*. At W7-ROW's 3–4 ms target it gives **11.5–12.6 ms/token (79–87 tok/s)**.
  P3 is scheduled third and gated on Δ_row ≤ 5 ms.
* **The host sampler costs 18 ms per sampled draw** at 248,320 rows (greedy 0.13 ms). At
  20.6 ms/token a `temperature > 0` request pays +87 % per token until the cheap Rust fix
  (bucket-and-sort only the kept prefix, exact, no ABI) lands in P0.
* **Every forward is a four-rank rendezvous** (banded `lm_head` + hop gates): concurrency is
  interleaved forwards, not parallel forwards, and any rank error must abort the other three.
* **New Zig ABI is unavoidable in four places** (block checkpoints, KV export/import, per-slot
  state, embedding-row overrides for vision) — each is listed with its reason in plan §1.
  Logprobs, sampling, the cache, the scheduler, MTP round policy and metrics need **no** new ABI.
