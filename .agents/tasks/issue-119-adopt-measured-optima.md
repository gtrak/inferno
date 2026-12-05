# I-119 — adopt the two measured optima: grouped MMA on, chunk at 1,024

Two settings are currently *below* their measured optimum, and both already have the measurement that justifies changing them. Each is independently
revertible, and each gets its own verification.

## 1. `INFERNO_GROUPED_PREFILL` → default **on**
- **Measured** (stage 81): expert prefill family **0.35 % → 4.8 % of FP4 peak** (14× on the family), gated green twice on a tree identical to its patch.
- **Why it is still opt-in**: `real_quality` never ran against it — "the one step I did not earn". The reference is now known to be on disk
  (`tools/ref-trace/traces/published/logits/reference/wiki2_r0.f32`, 2,088,867,840 B), and CN ran `real_quality` successfully for the arena change in 121 s.
- **Work**: run `real_quality` at 2,048 positions **with the grouped path on**, record **KL and top-1** against the FP8 baseline **9.0522e-3 / 9/10**, then flip the default (keep an
  opt-out `INFERNO_GROUPED_PREFILL=0`). If KL moves, **report the number and do not flip**.

## 2. The loader's chunk → **1,024**, not the maximum
- **Measured** (stage 84, three points, same id list): 448 → **17.668 ms/token (56.6 tok/s)**; **1,024 → 13.294 ms/token (75.22 tok/s)**; 4,096 → 13.731 (72.83 tok/s).
  **The optimum is ~1,024; the max is 3.3 % worse** because the fetch is already 100 % hidden at 1,024 and a wider chunk only takes pool slots
  (3,174 → 1,947 at 1,024; fewer still at 4,096).
- **Work**: make the loader choose a chunk by **throughput**, not by what fits — the plan's ceiling stays 4,096 as an upper bound, and the chosen value is printed with its bytes. Take 1,024 as
  the default from the three measured points, and **say in the code that it is a measured optimum with its curve**, so a future change has to beat it rather than guess.

## Acceptance
1. **KL and top-1 at 2,048 with the grouped MMA on**, stated with the chunk; the default flipped only if it holds.
2. **Prefill measured with both defaults on**: ms/token and tok/s at the chosen chunk, ids exact (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`), **chunk printed with the number**.
3. The chunk choice printed at load with its bytes and the reason (optimum vs ceiling).
4. Both defaults **independently revertible** by one env var each, and both reported separately — do not merge their results into one number.
5. Both gates.

## Rules
One lane; **two measurement runs then report**; `--warmup 12` on every perf run (stage 83: the load's CPU spike decays under the samples and that is what voided four wall runs). Voided runs
reported, not quoted. **Do not touch the arena layout, the kernels, or the pool policy** — this lane changes defaults and the chunk policy only. If the KL moves under the grouped MMA beyond what
the gate tolerates, report it and leave the default off.
