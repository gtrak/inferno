# I-113 — audit the forward-scratch base and raise the chunk ceiling (the prefill lever)

## Why this is high priority
Prefill pays a **fixed per-chunk** expert-tier stream (~24.8 GB) against a chunk that is capped at **448 tokens**, so it costs **55.4 MB/token** where a
16,384-token chunk would cost **~1.5**. The cap is **not** VRAM and **not** kernels: it is

```
forward_scratch_budget        = 488,628,224 B        (frozen in stage 32 at the 66-token reservation)
forward_scratch_base_per_token = 1,460,200 B        (93 % of the .slot per-token cost)
```

Stage 32 already did this once — it found **5.5 MiB/token of oracle-shaped buffers** (a `[512 experts][token][hidden]` combine at 5.00 MiB, a full-vocab f32 logits
row at 0.95, a bf16 head row at 0.47) and cut **7.06 → 1.50 MiB/token**, moving the chunk **66 → 448**. The pattern did not run out; it stopped being anyone's job.

## SCOPE CHANGE (user, 2026-12-04): **greenfield — break things**
> "remember this is all greenfield. I literally do not care about breaking stuff."

This is **not** an audit of legacy code to be preserved. Redesign the workspace:

1. **Arena by phase and lifetime**, not a shaved-down sum. The forward is an ordered pipeline (norm → attention/GDN → router → gather → experts → combine → MLP → head);
   non-overlapping phases **share bytes**. Size every region by its **live set** (routed-wide: 10 rows, never 512).
2. **Delete the wrong shape, do not shrink it.** The `[num_experts]`-wide combine has no reason to exist; the `.expert` variant's 512-row buffer should go. If the combine
   layout stops being a deployment-mode input, that is a simplification.
3. **Replace the frozen budget with a load-time derivation**: compute the chunk from **measured free VRAM after the carve**, with a sane maximum. No more number typed in
   December against a 66-token reservation.
4. **Change the carve contract if it is the problem** — derive the reservation from the arena layout instead of asserting it against a parallel hand-maintained sum.
5. **Target the PLE floor (~0.15 MB/token) and 16k directly**, not my earlier 0.3–0.5 / 4–6k, because compatibility is no longer a cost.

**What still binds, and it is not preservation:** measure everything (number, scope, chunk size); check ids and KL **because they are our instrument** — an *unexplained*
difference is the problem, a explained one is a result; keep guard bands on because read-before-write is what makes a phase-aliased arena **provable** rather than hopeful; and
the `assemble_ns` per-slab-vs-per-token check still decides whether any of it pays.

## Target
**0.3–0.5 MB/token**, from 1.56. At a budget raised to ~2 GB that yields **4,000–6,600 tokens per chunk**; the tier-stream cost per token falls **9–15×**. A true 16k
needs the per-token cost near the PLE floor (~0.15) — second-order, not the first target.

## Scope — audit first, then change what the audit justifies
1. **Enumerate every per-token term in the base**, term by term, from the code: `forward_scratch_base_per_token`, `pleBlockPerToken()` (gathered n-gram row per head,
   the f32 embedding gather, **seven 10,240-wide hyper-stream buffers**), `forwardScoresBytes` (capped at 256 rows — one thing already right),
   `forwardGroupedBytes/Schedule/Table`, `forwardGemvGroupBytes`, `forwardScratchAlignment`. Produce a table: **term · bytes/token · what needs it · what its live range
   is · class**.
2. **Classify each term**:
   - **(a)** live across a layer boundary → keep; check dtype/width only.
   - **(b)** live only within one phase → **aliasable** (share bytes with a phase that cannot overlap it), with the lifetime asserted.
   - **(c)** shaped by the wrong thing → experts-wide where **routed-wide** would do (10 rows, not 512), f32 where **bf16** would do, full-vocab where the last row
     suffices. Stage 32's own findings are the template for what (c) looks like.
3. **Implement in that order**: (c) corrections first — they are local and provable — then (b) aliasing, which is riskier and needs the lifetime argument written down.
4. **Then raise the chunk** and measure prefill at the new bound.

## The safety net already exists — use it
**Guard bands ON.** `hw/epochs.zig`'s read-before-write refusal is exactly the instrumentation that makes aliasing safe: an aliased buffer read in a phase that did not
write it **refuses by name**. Any aliasing that trips it is a lifetime bug, not a nuisance. Do not add an alias that needs the guard relaxed.

## Acceptance
1. **The audit table**, complete, with bytes and live ranges.
2. The per-token scratch **before/after**, and the **chunk ceiling** it buys (state it as the carve proves it: byte-exact reservation).
3. **Prefill measured at the new chunk** against **17.668 ms/token = 56.6 tok/s at 448** — same 448-id list extended as needed, p10/p90, ids exact, and **the chunk
   size printed with the number** (the quality rule applies).
4. **The `assemble_ns` scaling check** — does host assembly scale per **slab** or per **token**? If per token, a bigger chunk buys the tier stream and nothing else, and the
   whole amortisation projection collapses. Do this **early**: it decides whether the rest of the lane is worth finishing.
5. **Bit-identical where the arithmetic allows**: the existing chunked-vs-recurrent state check, plus prefill logits against `ref/` with a dtype-derived tolerance if a
   dtype changed.
6. Ids exact (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`); `real_quality` KL `9.0522e-3` at 2,048 with its chunk stated; both gates.

## Rules
One lane; runs start under load < 1.5; voided runs reported not quoted; a wall delta under 10 ms is labelled. **Do not raise the budget without the audit** — a bigger
reservation with the same per-token cost just moves tokens from one out-of-memory to another. Do not repack, do not touch the decode kernel path, and if a term cannot be
classified from the code, say so and leave it alone.
