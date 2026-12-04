# I-116 (R6) — allow a one-time load-time repack when it buys tensor cores

## Why — a policy change, priced
I-075 closed "no repack, ever" and it earned its keep (bit-identical in-place MMA, 132× the GEMV at M=448). But as an **absolute** it now blocks the fix for our worst
measured number: the expert prefill family runs at **0.35 % of NVFP4 peak in an FFMA GEMV** (84.4 % of prefill kernel time), and **I-110 priced a scale-plane repack at
6.25 % of blob bytes ≈ 1.1 ms of the 17.3 ms exposed fetch**.

## The policy
- **No repack in the hot path** — unchanged, and still absolute.
- **A one-time load-time repack is allowed** when it buys a tensor-core path, provided: the repack cost is **measured** (bytes, ms, arena delta), it happens **once at
  load**, the repacked layout is **verified byte-for-byte against the quantiser/checkpoint**, and the run prints what it bought.

## Scope
1. Implement the load-time scale-plane repack for the block-scaled MMA path, with the cost measured at load.
2. Take the expert prefill kernel to the **block-scaled MMA** with token tiling in the block (I-112's remaining 86×), validated against `ref/` with a dtype-derived
   tolerance and **ids + KL** per the new contract.
3. Report: repack bytes/ms at load, family ms and % of peak before/after, chunk tok/s, ids, KL.

## Acceptance
As above, plus both gates and a printed repack report. **If the repack buys nothing, say so and revert it** — the policy permits the trade, it does not require it.
