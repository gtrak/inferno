# I-134 — the KL gate cannot see the new kernel, and the ambiguous result needs a noise floor

## Two findings from stage 96 that are both about the instrument
1. **The gate is blind to the kernel by construction.** `real_quality`'s prefix arm is **5 tokens**; the new HMMA tile is **64 tokens**. A 5-token forward is shorter than the tile, so
   **both arms take the FFMA path** and the gate reports `9.0522e-3` for both. The modelled gate number moving *or not moving* therefore says nothing about this kernel.
2. **The arms that do reach it disagree with each other:**
   | arm | 66-id natural | 2,103 ids in 32 chunks of 66 (60 rows) |
   |---|---|---|
   | FFMA | 1.4686e-1, 9/10 | **2.9998e-1, top-1 47/60** |
   | HMMA | **1.7446e-1**, 9/10 | **2.2198e-1, top-1 49/60** |

   **Worse at 66 ids, better at 2,103** — with no noise floor, so we cannot say whether either difference is real.

## Scope — measurement only, ~45 min
1. **Noise floor**: run each arm **three times** on the same tree, same ids, same chunk, and report the **spread per arm** for: 66-id natural KL, the 2,103-id KL, and top-1 counts.
   **A difference smaller than the spread is not a difference.** State the spread explicitly.
2. **Then** say whether HMMA is better, worse, or indistinguishable — per arm, not averaged across them, because the two arms disagree in sign.
3. **Fix the blind spot**: make the quality check exercise a forward **longer than the tile** (e.g. a 128-token prefix arm, or run the 2,103-id sweep as a first-class arm with its own
   pass criterion), so a 64-token-tile kernel cannot hide behind a 5-token forward. **A gate that cannot see the code under test is the same class of defect as a test that passes in 0.00 s
   (I-102).** State the new arm's baseline numbers and derive its pass criterion from the measured spread, not from taste.

## Acceptance
- **The three-run spread per arm** for all three measurements, with the numbers.
- A **verdict per arm** (better / worse / indistinguishable) against that spread.
- The gate coverage fix: which arm you added, its baseline, its criterion, and its **reason**.
- If HMMA is confirmed acceptable: flip `INFERNO_DENSE_HMMA` on and report the wall at chunk 4,096 against **6.094 ms/token = 164.07 t/s** (the HMMA arm measured **188.2 t/s**).
- Both gates; register any new env var.

## Rules
Measurement first; no kernel changes. Two hours is not needed — **three runs per arm, then report**. Chunk and burst stated on every number; ids `925e9008f57ca325` for the wall arms. Pin
`INFERNO_DEQUANT_PREFILL=1` and `INFERNO_CHUNK_TOKENS=4096` for wall numbers; the KL arms size their own chunk (66) and that must be stated too. **Do not tune a threshold to make the kernel
pass** — if the spread says the difference is real and adverse, the kernel stays off and that is the answer.
