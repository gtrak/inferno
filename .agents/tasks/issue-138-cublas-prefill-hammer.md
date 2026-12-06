# I-138 — the bigger hammer: call a real GEMM (cuBLASLt) for every prefill projection instead of a hand-written GEMV

## Why this and not another family conversion
Per-family conversion has bought 4–27× **on one family at a time** and lands at ~4.3× overall. The structural fact underneath:

- **Compute roofline for a 4,096-token chunk: 49 TFLOP → ~1.07 s** at the 45.9 TFLOPS we measured. **We spend 17,628 ms of kernels — 16.5× off.**
- Every family is a **GEMV derived kernel** at 3–20 % of peak. Stage 89 measured a plain bf16 GEMM at these shapes at **84.5 % of peak** and FP8 at **81.2 %**.
- **Our dense weights are FP8 with per-output-row f32 scales, and a row scale is post-multipliable**: `out[i] = scale[i] · (W_fp8 @ x)[i]`. So a library GEMM can consume the checkpoint's own bytes and we scale rows afterwards — **no repack, no precision loss**, per the `off-the-shelf-policy.md` tests.

Coverage from the measured map: hyper 5,414 (bf16 GEMM) + GDN 3,384 + dense 3,954 + `_f32x` 1,057 = **13,809 ms = 78 % of kernel time**, across ~7 standard shapes
(`[10240×2560]`, `[6144×2560]`, `[2560×6144]`, `[640×2560]`, `[2560×640]`, `[512×2560]`, `[12288×2560]`). At 70–84 % of peak that is **~1.3 s — 10.6× on 78 % of the kernels.**

## Scope — price it before wiring it
1. **Microbenchmark cuBLASLt on the seven shapes at M = 1,024 / 2,048 / 4,096**, FP8 (e4m3 in, f32 out) and BF16, reporting **TFLOP/s and % of the measured peak**, plus the **per-row scale post-pass** cost as a separate term.
2. **Validate numerically against `core/src/ref/`** with identical dtype-rounded inputs and a dtype-derived tolerance — and say explicitly whether a row-scaled cuBLAS result is **identical to our kernel's** or merely toleranced.
3. **If it wins, wire ONE family** (the biggest: hyper bf16, or GDN's `in_proj_qkv`) behind a switch, with the gated KL arms and an `INFERNO_CUBLAS_PREFILL` flag.
4. Say what it costs: a new dependency (CUDA's own `libcublas`/`libcublasLt` — already on the box, but it breaks the Zig core's "dependency-free" rule **as a link, not a source**; state whether that is acceptable under G1 or needs a `hw/`-confined shim).

## Acceptance
- The seven-shape table: ours vs cuBLASLt, TFLOP/s, % of peak, at three M values.
- The numeric comparison to `ref/`, with the tolerance and its reason (or bit-identity if it holds).
- If wired: family ms before/after, wall at chunk 4,096 against **5.2479 ms/token = 190.55 t/s** (and 7.851 at the current main), ids exact, gated KL arms, both gates to `tier FULL` on a quiet box.
- **The G1 answer**: does linking `libcublas` from `hw/` keep "core is dependency-free" true as the gate defines it? Quote `tools/invariants.py`.

## Rules
Two runs then report. **Check `nvidia-smi` reads ~2 MiB on every card before any real-checkpoint run or gate** — three times tonight a co-tenant's memory made a load refuse and looked like a regression. Do not touch the expert kernel (per-16 block scales cannot be post-applied; it stays ours). Do not change the chunk policy, the arena or the fetch.
