# I-118 — `token_bound_max` is a 4× mismatch that panics *inside* the C ABI

## The blocker (measured, stage 83)
The forward arena derives a **4,096-token** chunk and prints it. The forward body caps at **1,024**:

```
core/src/model/loaded.zig:152   const token_bound_max: u32 = 1024;
:5089                           assert(ids.len <= token_bound_max);
:5091                           var sequence: [token_bound_max]i64 = undefined;
```

| ids passed | result |
|---|---|
| 1,024 | reported |
| **1,025** | `thread panic: reached unreachable code`, **exit 134** |
| **4,096** | same, after load, at the warm-up sample |

Two defects, and the second is the worse one:

1. **The ceiling is 4× under the arena's chunk**, so the whole chunk rung is capped at 1,024 until this moves. Prefill at 1,024 is **13.294 ms/token = 75.22 tok/s**; the arena is built for 4,096.
2. **The ABI accepts `count` up to `state.tokens_max` (4,096) at `loaded.zig:10574` and then panics inside the C ABI** rather than returning a refusal code. That is the project's standing
   rule (§ "no assert/panic across the C ABI — panics must become named refusal codes"), and it is only unreachable in production because the shipped sequence path chunks by
   `min(tokens_max, logits_rows = 66) = 66`.

## Scope
1. **Move `sequence` out of the stack** into the state arena (it is `[tokens]i64` — 32 KB at 4,096, trivial there) **or** size it from the plan's derived bound rather than a constant.
   Take the ABI's own `tokens_max` as the ceiling, since that is what the loader carved for.
2. **Refuse, don't panic.** `ids.len > tokens_max` must return the named code the ABI already has for a bad count, with a test that passes 1,025 and asserts the code rather than a crash.
3. **Delete or justify `token_bound_max`** — one constant describing the *forward's* ceiling while another describes the *state's* is exactly the class of mismatch that produced the
   1,460,200 B scratch base and the 50,348 alignment term.
4. **Then measure prefill at 4,096** and at the loader's own choice, against the 1,024 numbers above.

## Acceptance
1. A forward at **4,096 tokens executes and reports** (or the loader's printed chunk is the ceiling and the two agree — state which).
2. `1,025` returns a **named refusal code**, exit code per the ABI contract, with a test.
3. **Prefill ms/token and tok/s at 4,096** vs **13.294 ms/token = 75.22 tok/s at 1,024** and 17.668 at 448; p10/p90; ids exact; **chunk printed with the number**.
4. **Tier stream per token** and the **pool size** at 4,096 — the arena took the pool from 3,174 to 1,947 slabs, so say what it takes at 4,096.
5. `real_quality` at 2,048 with the chunk stated (runnable: its chunk is 66); KL against `9.0522e-3`.
6. Both gates.

## Rules
One lane; **two measurement runs then report**; runs use `--warmup 12` so the load spike decays before the before-fingerprint (stage 83's finding — this is what voided four wall runs
tonight); voided runs reported, not quoted. Do not touch the arena's layout, the kernels, or the pool policy. If raising the ceiling needs more state carve than the card has, report the
byte shortfall by name rather than trimming the bound.
