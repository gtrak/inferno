# I-054 — wire the NVFP4 MoE kernels into the loaded forward and delete the host dequant

## Why — the measured answer, from stage 28
A 66-token loaded forward takes **324,683 ms** (4.9 s/token) with the GPU at **19 %** and one CPU core at 98.8 %:

| term | ms | % |
|---|---:|---:|
| host dequant of expert weights, once per (token, expert) pair (31,680 pairs) | 219,574 | **67.6** |
| slab D2H + pinned memcpy + H2D (9.83 MB/pair = 311 GB) | 83,754 | **25.8** |
| tier cold-fetch wait | 20,964 | 6.5 |
| attention, PLE, checks, head | ~390 | 0.1 |

The fast path already exists and is measured (`moe_grouped_gemm`, NVFP4 `OMMA.SF`, **192.5 TFLOPS**, I-001..I-012).
The loaded forward simply uses `TierProvider`, which was built to validate numbers: it dequantises every expert's
slab **on the host** and ships it to the device per (token, expert) pair.

## Scope
1. **Move the expert slab's dequant onto the device**: the tier already places NVFP4 slab bytes in a device slot;
   the MoE kernel consumes them there. Delete the host `dequantRows` from the hot path (keep the function for the
   oracle/measure path, which needs it).
2. **Run the routed set through `moe_grouped_gemm`** with the top-10 routing the router already produces, rather than
   dequantising + uploading per pair.
3. Keep the measurement path intact: stage-L's per-expert agreement and the reference comparisons must still be
   runnable, and must still use the host dequant when they ask for it. Two providers, chosen by purpose — the same
   shape as `DenseMode`, and the choice must be refused if a caller asks for the wrong one.

## Acceptance
1. **Numerics unchanged**: the 16 exact greedy ids (tiny path) and the single-device real answers — prompt A
   **top-1 279**, prompt B **top-1 660** — hold; the quality gate's thresholds untouched.
2. **The attribution moves**: re-run the stage-28 profile and show terms 1+2 gone, with the new total. Expect ~25 s
   for 66 tokens; if the device path is slower than the host dequant, that is the finding, with the table.
3. **The oracle path still works**: the per-expert agreement test still passes using the host dequant.
4. Cold-fetch counters reported before/after, so the next lane knows whether the tier is now dominant.

## Do not
Do not touch `ref/` semantics. Do not delete `dequantRows` — it stays as the reference path. Do not change a
tolerance to absorb a difference; a difference is either the dequant's rounding (state it) or a bug.
