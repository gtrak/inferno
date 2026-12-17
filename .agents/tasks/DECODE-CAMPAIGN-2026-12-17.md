# DECODE CAMPAIGN — 2026-12-17 (rule 40 item 2; prefill shelved, `HANDOFF-prefill-2026-12-17.md`)

## Baseline, measured 11:11 on `0a22768` (fresh `--scenario decode` arm)

`CUDA_VISIBLE_DEVICES=0,1,2,3 INFERNO_MODEL_DIR=… INFERNO_SHARD_LOAD=1 perfbench --scenario decode
--dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1` (16-id prompt, past 16):

| | ms/token | t/s |
|---|---:|---:|
| **burst median 2,080.218 ms** (p10 2,078.810 / p90 2,080.949) | **32.503** | **30.77** |

Per-rank stage (serial chain): r0 8.52 → r1 15.55 → r2 21.57 → r3 28.72 ms/token (increments
8.52 / 7.04 / 6.03 / 7.15); **host relay between steps = 32.50 − 28.72 = 3.79 ms/token**.
Per-rank MoE lap: 6.16 / 5.00 / 4.08 / 5.07 = **20.3 ms/token**, of which the **host-blocked route
readback ≈ 18.0 ms/token (55 % of the step; one D2H copy of the 10 top-k ids per layer, 48 per
token; 396/372/350/374 µs per layer)** and the MoE remainder ≈ 2.3. Rest of the layer (hyper, GDN/
attention at past 16, norms, dense/shared, head) = 32.5 − 18.0 − 2.3 − 3.8 = **8.4 ms/token**.

At a **4,000-token history** (`--ids` 4,000, past 4,000): **+22.4 ms/token** — attention + indexer
over the history (the MoE laps and route readback are unchanged) → 61.0 ms/token = **16.4 t/s**
(`decode-mtp-2026-12-16.md` §1.2).

Basalt: 102–192 t/s raw, ~250–500 with `--spec 8 --suffix-draft 8`.

## Terms and levers, priced

| # | term | today | priced effect |
|---|---|---:|
| **D1** | **host-blocked route readback** (48 host round trips per token) | **18.0 ms/token, 55 %** | device-side route consumption for `tokens == 1`: step 32.5 → **~14.5 ms/token ≈ 69 t/s (2.2×)** if fully removed; 50 % removed ≈ 45 t/s. **The one that must land to reach the bar.** |
| **D2** | **speculation (MTP)** — fixed cost / tokens-per-round | fixed 30.2 (readback 18 + rest 8.4 + relay 3.8); per-row = attention over history (22.4 at 4k) + MoE 2.3; draft pass ~2.5 ms (lm_head = 73 %) | p=0.86, k=3 → 3.23 tok/round: with today's step 32.5 + 16.5 ≈ 49 ms → **~66 t/s**; with D1 (14.5) also → **~104 t/s**; at 4k history per-row 24.7 → ~25 t/s (long-history MTP is attention-bound). |
| **D3** | attention + indexer over history | +22.4 ms/token at 4k | per-row, paid k+1 times in a verify; `indexer_project` split-k is a KLD arm (margin 0.00086 at T=66 — 4-chunk probe first). |
| **D4** | host relay between steps | 3.79 ms/token (12 %) | after D1 it is 26 % of a 14.5 ms step. |

## Sequence

1. **D1 — device-side route consumption (decode, `tokens == 1`) — lane 1 (slot-17).**
   The router's top-10 ids are produced on device; the host currently copies them back
   (`route_ids`, one D2H wait per layer) to build `route_pairs`/`grouped_schedule` and launch the
   decode expert path. Replace for `tokens == 1` with a device-side path: fixed-grid decode MoE
   kernel (blocks read the route from device memory; one expert per block or grouped) or a device
   schedule kernel + device-driven grouped GEMM — no host round trip, no per-layer schedule
   upload. Arithmetic must stay bit-identical to the shipped decode expert path (same fp4 GEMV
   order) → digest `0fbd2d6b82aea526` + identical 64-step decode argmax sequence. Gate: decode
   burst wall `--scenario decode` (report ms/token; target ≤ 20 ms/token = 50 t/s), prefill
   unchanged (`--scenario forward` digest), `tools/lane-gate.sh`.
   Start: `exec.zig` MoE block (`moeBlockRouted`, route readback + `grouped_schedule_host` +
   `route_pairs`), `multi.zig`/`state.zig` MoE device buffers, `kernels/moe.cu` decode expert
   kernels, `kernels/gemv.cu` nvfp4 GEMV.
2. **D2a — MTP layer + teacher-forced acceptance α̂ + adjacent-row route union U(2) — lane 2 (slot-18).**
   The draft layer is **not implemented** (manifest defers `mtp.`, no forward code; non-expert
   tensors are byte-for-byte indexed layer 3, its 512 routed experts are FP8 at 1.78× bytes; `fc_embedding`,
   `fc_hidden`, `final_mixer`-matched hyper blocks). Build the loader binding + a forward for the
   MTP layer, pin its arithmetic against an fp32 CPU oracle, then run **M1** (teacher-forced k=1
   acceptance: feed `(embed(a_t), h_t)` to the draft, count hits against the target's
   `a_{t+1}`; N=256 per prompt, two prompts, Wilson 95 % lower bound) and **M2** (per-layer
   adjacent-row route union for windows 2/3/5 from `route_stats` history). Deliverable: α̂ (both
   prompts, Wilson), U(2), the oracle proof, and the measured `C_draft` (draft pass ms) — the
   go/no-go numbers (`mtp-feasibility.md` §7 criterion). Note only if it stays off the default path.
3. **D2b — verify path + draft loop + KV rollback** (after D2a passes): decode-form attention for
   `tokens = k+1` (`recurrent_form = tokens == 1` gating in `exec.zig` + the three other
   `tokens == 1` fast paths), draft loop on rank 3 (owns `lm_head` + `h_t`), snapshot/rollback of
   KV/indexer/GDN state; gate: byte-identical tokens vs unassisted (`speculate.rs` rule already
   tested).
4. **D3/D4** after D1+D2: attention/indexer at long history; the relay.

Dead / do not reopen: `__stcs`/`__stwt` hints, GDN stage-D fusion, `blocked_col` default,
fold-free GDN. Quality: T=66 gate 0.05482 (0.00086 inside 0.05568); arithmetic changes owe T=512
(4-chunk probe) first, then T=66 for a default.

## Operator decisions

- 2026-12-17: **fp16 KV stays** — int8 KV (`--kv int8`-style) is not on the table for decode;
  long-context decode work must keep the fp16 KV cache.
- 2026-12-17: MTP wiring waits until the pre-MTP decode step is pushed as far as it pays
  ("push harder before mtp").
