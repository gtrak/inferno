# PLAN — beat basalt (2026-12-18)

Synthesis after the 12-17/12-18 prefill + decode + MTP + server work. Every number is measured
unless marked otherwise; sources are in the ledger and the notes named at the bottom.

## 1. Where we stand

| axis | basalt | ours | verdict |
|---|---|---|---|
| **quality** (KLD vs BF16 base, 100 chunks) | **0.05568** (T=3, int8 KV, NVFP4-DQ8 pack) | **0.05482** at T=66; 0.05410 at T=1 (decode path) | parity, inside their ±0.001 CI |
| **prefill** | pp16k **2,298 t/s** (their bench); served reads 4,800–6,144 t/s per 16k chunk; whole-prompt median 4,116 t/s over 310 fresh ≥90k reads | **6,000–6,088 t/s** steady per 16k chunk (2,728 ms); whole-prompt **1.25–1.34×** ahead; 5,127 t/s reported at 65.5k | **ahead** |
| **decode, no speculation** | ~15.3 ms/token (65 t/s, 0.3.0 no-spec prose); window model at T=1 = 18.94 ms GPU | **19.94 ms/token = 50.16 t/s** at past 16 (20.05 on the merged tree) | behind ~1.3× |
| **decode, speculative** | prose **102±3** / conv **113** / struct **192** t/s (accept 63.7 / 67.8 / 98.0 %; T = 2.33 / 2.57 / 7.78 tok/window; window 24.56 / 25.52 / 42.35 ms) | MTP wired + identity-gated: prompt A (high-α cycle) k=2 **44.9–47.5 t/s**; prompt B (normal text, α̂ 0.77/0.50) k=2 **19.3–21.3** (~11 % slower than unassisted) | behind 2–4× |
| **long context** | served at 262k max-context | past 4,000: 32.3 ms/token default; **22.9** with W4-A split-K arm (default off, KLD +0.00079 at T=1) | behind at depth unless the arm is on |
| **server** | production engine (prefix cache, graphs, CPU expert pool, MTP, suffix draft) | `LocalEngine` in-process 4-rank backend, warm-up, `/v1/cancel`, metrics; **prefix-cache core ABI merged (SRV-3)**; Rust half next | behind; plan in `PLAN-production-server-2026-12-18.md` |

Basalt's decode window model (fitted, residual < 0.3 ms): **`gpu_ms = 16.14 + 2.80 · T`** where
T = tokens per verify window. Prose: 2.33 tok/window at 24.56 ms = **10.5 ms/token**.

## 2. Why our decode is behind — the gap decomposed

Our MTP round (k=2, normal text, prompt B, measured 12-18):

| term | ours | basalt |
|---|---:|---:|
| fixed step / window | **19.94 ms** (1-row step) | **16.14 ms** (window fixed term) |
| marginal verified row | **5.45 ms** (W8-ROW2; 2.2 is the routed extra-slab fetch floor at 427 GB/s, ~1.3 hyper occupancy + sequential recurrence, ~1.9 rest) | **2.80 ms** |
| draft step | **1.47 ms** (module 0.82 + band 0.64) per draft | ~1.5 ms outside the window |
| reject cost | **20–29 ms** re-append per rejected round (18 of 30 rounds on B) | ~0 (no re-append in their window) |
| accept (T) | 2.17 ids/round on B (α̂ 0.77 / 0.50); 2.95 on A | 2.33 prose / 7.78 struct (suffix draft) |

So the gap is **not acceptance** on prose (2.17 vs 2.33): it is the round's cost structure —
fixed step 19.9 vs 16.1, marginal row 5.45 vs 2.80, **and a reject that re-runs the accepted rows**.

## 3. The plan (in order)

### P1 — Make MTP pay on normal text (the decode campaign's next wave)

1. **Reject-free rollback** (biggest single win). A rejected round currently rewinds the
   snapshot and re-appends the rows that stood (`verify(kept)`, 20 ms for 1 row, 29–39 ms for
   3) because the GDN state is an in-place recurrence. But the verify computes the GDN state
   **sequentially along the rows** — snapshot the GDN recurrent state (36 MB/rank, all GDN
   layers) after each verify row (double-buffer, ~0.1–0.2 ms/row) and a rejection restores
   row m's state in place + truncates the KV cursor (`State.length`), no forward. Removes
   20–29 ms from 60 % of rounds on B. Target: −8…−15 ms/round → **~13–15 ms/token at k=2
   (~70 t/s)**.
2. **Adaptive k** (pure Rust: `engine/mtp.rs` + `speculate.rs`): rolling α̂ per request;
   k=1 when α̂ is low (verify 2 rows = 25.4 ms + 2 drafts = 28.3 ms for 1+α tokens), k=2–3
   when high; emit accepted tokens per token. Break-even math with reject cost removed:
   k=1 at α=0.77 → 16.0 ms/token (62 t/s); k=2 at α=0.77/0.50 → 16.3; k=2 at α=0.98 →
   12.1 ms/token (82 t/s).
3. **Marginal verify row 5.45 → ~2.8 ms** (match basalt): overlap the extra-expert slab fetch
   (2.2 ms floor: 0.93 GB at one card's 427 GB/s) with compute via the fetch ring / hop
   depth, hyper rows occupancy, and the sequential GDN decode. Each 1 ms off the row is
   ~1.5 ms/token at k=3.
4. **Draft cost 1.47 → <1 ms**: batch the k drafts' band argmax into one rendezvous (band
   0.64 ms per draft → amortised), keep the module pass 0.82 ms.

### P2 — Drafter portfolio (the struct lever: their 192 t/s = 7.78 tokens/window at 98 % accept)

- **Suffix / n-gram drafter** in Rust (their `--suffix-draft 8`): longest-suffix match in the
  token history — code / JSON / tool calls repeat boilerplate; accept near 100 %; k up to 8.
  With reject-free rollback and marginal row 2.8: k=8 → verify 9 rows ≈ 19.9 + 8×2.8 = 42.3
  ms + 9 drafts (~9 ms) = 51 ms for ~7.8 tokens = **6.6 ms/token ≈ 150 t/s**; with the
  marginal row at 5.45: ~9.7 ms/token ≈ 103 t/s.
- **MTP for prose** + per-request selection (suffix draft when a long match exists, else MTP,
  else plain), k adaptive.
- Gate: assisted stream == unassisted stream id-for-id (already the rule in `speculate.rs` /
  `mtp_verify`).

### P3 — Close the raw-step gap (19.9 → ~16 ms) and long context

- The 1-row step is at ~90 % of the 474 GB/s read ceiling: Q8 dense 8.85 ms, routed 3.31,
  hyper 3.85, router 0.68, rest ~3. Remaining known levers: router rows, GDN decode, PLE,
  the launch ramp (~0.22 ms over 132 q8 launches) — realistic ~0.5–1.5 ms.
- **Long context**: W4-A split-K `attn_decode_row` takes past-4,000 from 32.3 to **22.9
  ms/token** (−29 %), currently default-off because of KLD +0.00079 at T=1 (100 chunks:
  0.05410 → 0.05489, still inside the 0.05568 bar). Operator decision: accept it, or fund a
  KLD-neutral reduction (match the existing reduction order). Agentic coding runs 50–200k.

### P4 — Server / production (the agentic workload)

Per `PLAN-production-server-2026-12-18.md`: **P1 Rust half** (block-hash radix + session
pinning + parking over SRV-3's checkpoint / KV-export ABI → prefix-hit TTFT = suffix prefill
+ one step instead of ~8 s cold), **P3 MTP in the server** (adaptive k per slot, per-slot
draft state), **P2 concurrency slots** (N=4 at ΣC ≤ 131k per the W4-CONC envelope, aggregate
KV budget), **P4 CPU vision**.

### Quality guard

KLD ≤ 0.05568 at T=66 (now 0.05482, margin 0.00086); decode-path T=1 100-chunk 0.05410.
Every arithmetic change (the W4-A default, any precision/quantisation move) owes a T=1 or
T=66 100-chunk arm (rule 20).

## 4. Definition of "beat basalt"

On this box, single stream, same quality bar:
- **prefill**: keep ≥ their served per-chunk rate and whole-prompt lead (already 1.25–1.34×).
- **decode**: prose ≥ 102 t/s, conv ≥ 113, struct ≥ 192 — via reject-free rollback + adaptive
  k + suffix drafter + marginal row ≤ 2.8 ms.
- **quality**: KLD ≤ 0.05568 on the same BF16 base.
- **server**: prefix-hit TTFT ≪ cold prefill; concurrent sessions (N=4 envelope).

## 5. Immediate next steps

1. Reject-free rollback + adaptive k in `engine/mtp.rs` (one lane-night) — the single biggest
   decode lever.
2. Suffix/n-gram drafter in Rust (pure business logic) — the struct lever.
3. Marginal verify row to ~2.8 ms + draft band amortisation.
4. P1 Rust half (prefix cache) + MTP in the server.
