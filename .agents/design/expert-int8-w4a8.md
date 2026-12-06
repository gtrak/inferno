# The expert path: int8 weights (exact) × int8 activations (W4A8). Approved 2026-12-06.

## Why this and nothing else
**76 % of the prefill wall is one GEMV** (`gemv_nvfp4_f32_split_rows`, 8.00 of 10.52 ms/token), and the wall is **flat across chunk size**
(11.4190 / 11.1801 / 11.3026 ms/token at 1,024 / 2,048 / 4,096) — the signature of a shape that cannot amortise. Batching buys us **6.7×**
(70.73 → 10.52 ms/token); the competitor gets **22.5×** (9.80 → 0.435). That ratio is the whole gap.

The reason we have a GEMV: `OMMA.SF` needs **4-bit on both sides**, so tensor cores demand FP4 activations, and **W4A4 is refused** (KL 9.05e-3 → 8.90e-2,
chunk-equivalence 3.141e-1 against a 0.25 ceiling).

**The escape is int8, not FP4** — the competitor's own shape: int8 activations per 32-block, integer dot at M=1, int8 tensor-core GEMM
(`mma.sync.aligned.m16n8k32...s8.s8.s32`) at prefill.

## The property that makes this cheap, and must be proved first
**An NVFP4 weight value is exactly representable as an integer.** e2m1's magnitudes are `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`; scaled by 2 they are
`{0, 1, 2, 3, 4, 6, 8, 12}` — all integers, all inside int8. So:
- **the weight requant FP4 → int8 is LOSSLESS** (the per-16 block scale stays a float and is applied after the integer dot),
- **the only lossy step is the activation**, and it is exactly the competitor's step, at the bar the user has accepted.

If that lossless claim holds under test, the quality question is settled before any kernel is written. If it does not hold, the design is wrong and we stop.

## Costs, stated up front
- **Weight bytes double** (4-bit → int8). Our experts are *streamed* (40.7 GB per 4,096-token chunk), so this becomes ~81 GB/chunk = 1.9 GB/s of a 7.11 GB/s
  slice. **Affordable while we stream; it would not fit if we went resident.**
- Quality: activation quantisation to int8 per 32-block — the exact step the competitor ships at KLD 0.05568.
- Numerics: the integer dot is **exact** in int32 for these magnitudes; only the activation rounding and the float scale multiply carry error.

## Order of work
1. **`ref/` proof** (no GPU): requant real experts FP4→int8 and show **bit-identical** products against the FP4 path, then measure the activation-quantisation
   error in our own gated units against the current arm.
2. **Loader requant** with the lossless property asserted in a test.
3. **Microbenchmark the int8 GEMM** at the real expert shapes (M = 1,024/2,048/4,096, N = 640, K = 2,560) against the current GEMV — price the win before writing the kernel.
4. **Kernel**: M-batched int8 tensor-core expert GEMM for prefill; int8 integer dot for decode.
5. Measure wall + both gated KL arms + basalt's KLD gate.

## Also approved
**Dense → Q8_0 or FP8** (user, 2026-12-06). Dense is 2.67 % of the wall after the HMMA flags, so this is a **quality** decision, not a speed one: Q8_0 buys
the remaining `0.0125` KLD at **+3.55 GB resident**, which does not fit beside 262 k context (640 KiB spare) and does at shorter context.
