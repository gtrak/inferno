# I-123 — the prefill expert kernel that should exist: grouped, dequantise-into-shared, HMMA

## Why this one
Stage 89 priced every route at the expert shape (M=1024 N=640 K=2560) with peaks measured in the same run:

| route | total/chunk @1,024 | vs today | tok/s | VRAM |
|---|---:|---:|---:|---|
| NVFP4 + FFMA GEMV (**today**) | 12.1 s | 1.0× | **75.2** | 0 |
| BF16 staging + GEMM | 2.78 s | 4.4× | ~240 | 629 MB |
| FP8 staging + GEMM | 1.76 s | 6.9× | ~313 | 315 MB |
| **dequantise into shared → HMMA** | **~1.35 s** | **9.0×** | **~359** | **0** |
| mixed MXFP4 × FP8 (needs load-time requant) | ~0.8 s | ~15× | ~445 | 0 + requant |
| W4A4 MMA | 0.49 s | 13.4× | 427 | 0 — **refused** |

And the microbenchmark that makes it credible: **BF16 GEMM at this shape runs at 84.5 % of peak**, against today's GEMV at **0.35 %**.

**Winner among quality-neutral routes: dequantise NVFP4 → BF16 in shared memory, then HMMA. Zero VRAM cost, no staging buffer, no quality change** (BF16 is more precise than the 4-bit source it came from).

## Scope
1. **A grouped prefill expert kernel**: per expert group, dequantise the checkpoint's packed NVFP4 slab **in place** into shared memory as BF16, then run HMMA against the chunk's routed rows.
   - **Grouped, because N=640 starves the grid**: 10 blocks over 36 SMs = 20.3 % of peak; **fuse gate+up to N=1,280** (40.6 %), and consider two expert rows (48.4 %).
   - **M = the chunk's token count** (start at 1,024; also measure 4,096).
   - **No repack of the checkpoint.** Dequantisation is a read-side transform into shared memory, not a rewrite of the slab — I-075 stays intact.
2. **Keep the decode path untouched** (M=1 GEMV is right there) and select by chunk size, asserting the selection.
3. **Measure at 1,024 and at 4,096** — stage 89 re-priced the chunk: padding waste is **3.2× at 1,024, 1.6× at 4,096**, so a GEMM path may want the bigger chunk that the GEMV did not.
4. **Report the kernel's own TFLOP/s and % of peak**, against the 84.5 % the microbenchmark says is available.

## Acceptance
- Prefill **ms/token and tok/s at 1,024** against **13.294 / 75.22**, and at 4,096 against stage 84's 13.731 / 72.83 — **chunk stated on every number**.
- Ids exact (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`); **KL at 2,048 with chunk stated** against `9.0522e-3`; the **chunk-equivalence check**.
- The kernel's TFLOP/s and % of peak, and the achieved fraction of the microbenchmark's 84.5 %.
- Both gates.

## Rules
One lane; **two measurement runs then report**; `--warmup 12`. **No W4A4 and no load-time requant** — those are separate decisions with their own quality gates (stage 89 priced them; they are not this lane). Do not touch the decode path, placement, the fetch, the arena or the chunk policy. If the shared-memory dequant cannot be made to pay — e.g. the dequant rate caps it below the staging route — **say so with the two numbers and stop**; that is a finding, not a failure.
