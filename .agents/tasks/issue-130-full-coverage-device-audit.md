# I-130 — 90 % of prefill's device time is outside the kernel audit. Attribute it.

## The measurement that forces this (I-129, lane CW)
The barrier attribution worked and named the per-token term exactly:

```
barrier site selection_lists  1,536 barriers  375/1000 tokens
barrier site selection_index  1,536 barriers  375/1000 tokens
barrier site selection_mask   1,536 barriers  375/1000 tokens
   → 4,608 of 4,758 total = 1.125/token  (48 layers × 32 chunks × 3 uploads)
```

**And then the batching proved the barriers were not the cost:** barriers fell **4,758 → 1,698** (2.8×) and the time attributed to the wait did **not move** — "route readback 20.06 s" before and after, MoE lap 26.90 → 26.88 s.

**4.21 ms per barrier before, 11.8 ms after** — each barrier simply waits longer. So the 20 s is **device work the host is waiting for**, not host overhead. The barriers are where the host *observes* the device, not where the time goes.

## Which leaves the actual question
`MoE lap 26.9 s` of a **32.0 s** chunk at 4,096 (6.57 ms/token), against measured components of only ~10 s (fetch span 6.14 s, expert kernel 1.44 s, assembly 2.46 s). **~17 s per chunk is unattributed.**

And that is a *known blind spot*: the kernel audit reports **`sampled 2,421 ms in a 24,168 ms forward (10.0 %)`**. **Ninety per cent of prefill's device time has never been attributed** — which is why the last four lanes each found that their fix was not the bottleneck.

## Scope — measurement only
1. **Turn the audit up to full coverage** for one 4,096-token prefill chunk (`INFERNO_KERNEL_AUDIT_TOKENS` / `_STRIDE`, and the host-side counter): every launch recorded, no stride.
2. **Report the per-family table summing to the whole forward**, so the 17 s is named. Include the families that have never been in a table: `selection`/indexer builds and uploads, the PLE gather, `moe_scatter_rows`, `moe_quantize_gathered_f32`, combine, `moe_silu_mul`, the attention prefill path, GDN.
3. **Say what the audit itself costs** and whether the numbers are from a comparable run (the audit inflates; give the audit-on wall and the audit-off wall so both are known).
4. **Name the top three terms and their share.** If a term is host-blocked rather than device-busy, say which — the previous five lanes have shown that distinction is where the surprises live.

## Acceptance
- A per-family table whose total **reconciles with the measured forward time** (state the residual).
- The **top three terms by share**, each with its own measured denominator.
- No code changes beyond instrumentation; if instrumentation needs a new env var, register it (the gate's scan will catch it if not).

## Rules
Two measurement runs then report; `--warmup 12`; chunk and burst stated. Do not optimise anything in this lane. **If full coverage is impossible** (a hardware or driver limit), report the best coverage achieved and what fraction it is — a named 60 % beats a silent 10 %.
