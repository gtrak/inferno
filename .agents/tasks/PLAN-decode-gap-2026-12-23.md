# PLAN-decode-gap — close the like-for-like decode gap (2026-12-23)

Status: active. Written after the 12-22 merges (attn_prefill_row_fold `2c4263b`, W21-A2LONG `6851bb6`).
Basalt bar (measured this box, `.agents/tasks/BASALT-MEASURED-2026-12-19.md`):
raw **60.3-61.3 t/s** (16.3-16.6 ms/token; served split 16.78-17.03: conv 16.93 / struct 16.78 / prose 17.03 — **flat with context**);
`--spec 8` **conv 104.52 / prose 102.72 / struct 161.05 t/s** (2.33 / 2.57 / 7.78 tokens a window).

## 0. Scoreboard now (like-for-like, basalt's own fixtures, 6-run medians on merged trunk)

| fixture (positions) | ours raw `off/raw` | basalt raw | gap | ours assisted `auto` | basalt spec-8 | gap |
|---|---:|---:|---:|---:|---:|---:|
| conv (38 -> 1,092, mean 565) | **47.61 t/s = 21.00 ms** | 60.3 = 16.6 ms | +4.4 ms | pending (window 12-22/23) | 104.52 | — |
| prose (19 -> 1,211, mean 574) | **48.20 t/s = 20.75 ms** | 60.6 = 16.5 ms | +4.3 ms | pending | 102.72 | — |
| struct (98 -> 7,327, mean 3,700) | **~40.5 t/s = 24.7 ms** (2 of 6 runs) | 60.3 = 16.6 ms | +8.1 ms | pending | 161.05 | — |

Before today: raw 25.67 / 27.81 / 25.68. The jump is the fold (`attn_prefill_row_fold`, ~2.6x at 2,049 keys)
plus W21-A2LONG (the A2 route-spec miss had been running a **second full walk** every served step: 38.81 -> 20.93 ms/token on conv).
Served short-prompt control (past<60, W21-SERVED6): raw **55.05 t/s = 18.17 ms/token**, auto B **107.24 t/s** (basalt 102.72).

## 1. Why the gap is what it is (measured, not inferred)

1. **The context term is ours; basalt does not pay it.** Our step goes 18.2 ms (past<60) -> 20.9 (past 565)
   -> 24.8 (past 3,700): +2.7 / +6.6 ms. Basalt raw is 16.78-17.03 across conv / struct / prose (flat).
   The mechanism is the rows==1 attention: one warp a head streaming online softmax over ~2,049 selected
   keys (12 launches, **4.78 ms = 19.5 %** of the single-walk device sum at past ~950-2049; audit
   `served-routeoff-audit-skip3800.log`, post-fold, 0.398 ms a launch). W4-A's split-K
   `attn_decode_row` (32 warps a head) is built and measured **37.3 us vs 815.9 us = 21.9x** a launch
   (`.agents/tasks/`, `tools/bench/attention_decode_row.cu`). Left off only because it is an arithmetic
   change (10 of 6,144 bf16 outputs, 1 ulp) and the T=66 KLD gate never launches the rows==1 kernel.
2. **The base raw gap (past<60) is ~1.3 ms** (18.2 vs 16.8-17.0): the non-byte stack — launch/ramp floor
   of ~1,086 launches vs 225 (basalt: captured graph + PDL), hyper family 4.05 ms / 291 launches, dense
   q8 8.7 ms, router topk 0.70 ms (`COMPONENT-VS-BASALT-2026-12-19.md` §2: route seams, MoE seams,
   hyper room 0.44, router 0.31).
3. **The assisted gap is not acceptance — it is per-row verify cost.** On struct `auto`, the suffix
   drafter already reaches **T 3.755, accept 0.846, depth 3.26, p5-p8 = 1.000** (W21-LIKEFORLIKE), but
   a round costs **147.02 ms for 4.26 verified rows = 33.7 ms a row against 39.0 for an unassisted step**
   — the multi-row verify amortises almost nothing at long context (T 3.755 returns 1.06x). Basalt's
   verify of 9 rows is **15.58 ms = one raw step**, and their draft is 0.02 ms (suffix table lookup).
   Our draft is not the blocker; the per-row verify is. (W19-KERNELSURVEY ranked the port list:
   small-N int8 MMA dense verify ~2.0-2.6 ms, GDN 4-row-group 0.737, hyper bf16 tiles ~1.3,
   W4A8 routed rows+combine 0.76, attn rows MMA 0.25, GDN a/b 0.18.)

## 2. The plan — ordered lanes, each with a number and a gate

### L1 (P0, immediate): unpark split-K attention for rows==1 AND gate it with a KLD that actually runs it
- Change: default `rows==1 && head_dim==256 && no mask` to the split-K form (`attn_decode_row`, 32 warps a head).
  Keep `INFERNO_ATTN_DECODE_SPLIT=off` as the rollback arm. Bits are inside `attention.zig`/`.cu` already.
- Quality gate (rule 20): the recorded T=66 chunk gate never launches rows==1, so run
  `qualitygate --kld-t 1` (1 token a forward -> the rows==1 kernel) paired control/arm on 100 chunks,
  chunk-clustered SE + 95 % CI, and require the arm **<= 0.05568** and the paired Δ CI to include 0
  (the control at `--kld-t 1` is its own baseline; T=66 unchanged control is the cross-check).
  Also record the controlled 1-ulp logit diff (which rows, magnitude) and the 64-step id digest.
- Prediction: attention 12 x 398 us -> 12 x ~37 us = **-3.5-4.3 ms/token** on conv/struct raw;
  conv 20.9 -> **~17.0 ms (58-59 t/s, level with basalt raw 60.3)**, struct 24.8 -> **~20.5 (49 t/s)**;
  and the same delta off every `auto` round.
- Kill criterion: KLD arm > 0.05568, or the fixture cells do not improve >= 2.5 ms.

### L1b (P0, parallel with L1): the same split-K/rows attention for tokens>1 (verify rows)
- The verify rows currently pay the row attention per row too (to be confirmed by L3a). Same kernel family.

### L3a (P0, measurement, needed before L3b): price the verify-by-rows curve post-fix
- `INFERNO_KERNEL_AUDIT=1` on verify windows at k = 1, 2, 4, 8, at past ~1,000 and ~3,700:
  total device, launches, and the top families, plus the marginal ms/row.
- Deliverable: the per-row marginal table (which families scale with rows, which do not) and the
  predicted verify(k) after each port. One lock window (~40 min).

### L3b (P1): make verify rows share the weight reads (the speculation multiplier)
- Port in ranked order from W19-KERNELSURVEY, each as an A/B with the row-cost table as the gate:
  dense int8 rows MMA (est. 2.0-2.6 ms), routed rows+combine W4A8 (0.76), hyper bf16 tiles (1.3,
  bit-identical), GDN 4-row-group (0.74), attn rows MMA (0.25), GDN a/b (0.18).
- Metric: verify wall at k=1,2,4,8 on conv (past ~565) and struct (past ~3,700); assist multiplier
  T = accepted rows / verify cost. Target: verify(8 rows) <= 1.5 x verify(1 row) at past ~1,000.
- With accept 0.846 (already) and T 3.755-7: **conv/prose >= 100 t/s, struct >= 160 t/s** = basalt spec-8 parity.

### L4 (P1): speculative production defaults after L1+L3b
- Sampled-spec default (`INFERNO_SAMPLED_SPEC`), top_p-only requests, adaptive depth ladder on the
  fixtures' sampling (conv/prose T .6 top_p .95 top_k 20), `auto` on struct.

### L5 (P2): the base 1.3 ms raw gap (past<60)
- Launch floor / hyper tiles / router FMA chain; graph+PDL is below the bar in situ (-0.19 ms measured).
- Byte levers are blocked by the KLD bar (all arms failed; per-layer precision allocation hc8-down
  0.05522 remains the only untested byte class, L6).

### L6 (P2): per-layer precision (hc8 down = 0.05522) — only after L1/L3.

## 3. What the plan does NOT do (refuted / parked, do not re-run)
- CUDA graph / PDL as a standalone win (in-situ -0.193 ms/token; synthetic graph -0.142).
- Small-N int8 MMA tile for the rows==1 decode step (0.36-0.79x; behind `INFERNO_Q8_ROWS_MMA`, off).
- Persistent kernels / TMA (gap census does not justify).
- hc8 default (raw +2.2 %, A -23 %), TP4+EP4 (1.4x, shelved), QSA attention rows form (default off).
- Byte levers under the KLD bar (all previous arms failed; 0.00086 margin).

## 4. First actions (this session)
1. Finish W21-FIXTURES2 (auto cells pending) -> complete scoreboard row 1.
2. Dispatch **L1**: split-K attn rows==1 default + the `--kld-t 1` paired KLD gate + fixture cells;
   merge if KLD <= 0.05568 and cells improve >= 2.5 ms.
3. Dispatch **L3a** (verify-row cost table) on the same worker slot right after L1.
