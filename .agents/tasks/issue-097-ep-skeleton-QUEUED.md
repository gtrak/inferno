# I-097 — EP skeleton (QUEUED behind single-card work): the `.expert` plan refuses, and no EP path exists

## Why this is queued, and why it matters when it runs
User clarification (2026-12-03): **basalt is pipeline-split with a hot expert cache**, and its expert-parallel path is not tuned for this hardware. So EP is a
place we can plausibly **beat** the bar rather than match it — and the arithmetic says it is a *fetch-scaling* move, not a residency one:

| | pool coverage of what it serves | fetch/token | link | wall fetch |
|---|---:|---:|---|---:|
| replica (now) | 3,174 of **24,576** = **12.9 %** | 268.2 MB | one link at 8.0 GB/s | **33.5 ms** |
| **EP=4** | 3,174 of **6,144** per-rank = **51.7 %** | **67.0 MB/rank** | **that card's own link** | **≈ 8.4 ms** |

Residency (holding all 24,576) stays shelved. EP (serving a quarter per card) does not.

## The case is now MEASURED, not modelled (stage 73, I-104)
The single-card fetch lever is closed: **95.9 % of the 17.3 ms exposed term is copies already on the wire**, one 2.77 MB slab takes **389.2 µs on one stream
(7.11 GB/s)** and **386 µs each on four concurrent streams (28.69 GB/s aggregate)**. The box is four independent ×4 slices under one ×16, so no scheduling change makes
a saturated slice faster. 268.2 MB per rank at 7.11 GB/s is **37.7 ms** of wall that either hides behind compute (15.6 ms does) or must be removed — and EP=4 removes
three quarters of it: **67.05 MB per rank on its own link = 9.4 ms**.

So this lane is no longer speculative. It is the only remaining single-box lever on the largest exposed term.

## The precondition, measured
- **`DenseMode.tensor_parallel` exists but is never exercised**; `exec.zig` has no expert-parallel path.
- **The `.expert` plan refuses with `StateArenaFull` at every context** (found in I-085, unfixed).

## Scope
1. **Fix the `.expert` plan's arena refusal** — with a test at 4,096 and 32,768 that the carve reproduces byte for byte, the way I-085's sweep does for `.slot`.
2. **Prove one layer on one rank with only its own 128 experts**: bind the shard, route, and compare against the single-rank result for the same layer and
   token. Bit-identity if the arithmetic allows it; otherwise a dtype-derived tolerance with its reason.
3. **Measure the collectives before building them**: what one batched all-reduce per layer costs on this box (the design doc predicts ~50 µs of bandwidth but
   **1–1.5 ms of latency if issued naively**).

## Acceptance
1. The `.expert` carve reproduced at two contexts, and the refusal gone.
2. One-layer EP agreement with the single-rank path, with the shape of the comparison stated.
3. The measured one-batched-all-reduce latency on this hardware.
4. Both gates. **No default change** — this is a skeleton lane.

## Do not
Do not attempt the four-rank run, the dense TP collectives, or any qualitisation change. Do not re-open residency.
