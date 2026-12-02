# I-071 — FP8 dense weights: halve the dominant per-token read

## Why (stage 51: the ranking inverted)
Both phases are GPU-bound — decode **93.8 ms/token at 94.4 % busy** (5.25 ms idle), prefill **24.29 ms/token at 100 %**. So levers are
*GPU bytes or GPU efficiency*, and the largest single read in decode is the dense path:

- attention + shared + main + embed, **bf16 = 8.62 GB read per token** = **20.2 ms at the 427 GB/s roofline**.
- decode spends **~88.5 ms** of GPU per token, so the dense GEMVs cannot be at roofline — the f32 slab GEMV family measured **68-74 GB/s
  against 427** (stage 41). Halving these bytes at unchanged efficiency removes ~half of whatever they actually cost.
- FP8 dense is also what frees the ~4 GB of VRAM that lets the expert pool grow from 1,950 toward the 2,823 slabs a k=16 window needs
  (stage 50: 90.2 % route coverage, 20-45 % short today).

## Part 1 — runtime quantiser at load (no quality decision lives here)
Convert whitelisted bf16 dense tensors to **e4m3 with per-output-row (per-column-of-weight-matrix) scales**, hashed and provenance-
stamped so a converted checkpoint is verifiable and reproducible. **Whitelist only** the big matmul weights — attention q/k/v/o, the
shared expert, the wide main projections, embed/unembed. **Excluded by measurement or by size** (do not quantise): router (already
NVFP4), indexer, all norms, `A_log`, `dt_bias`, `conv1d`, PLE projection, and anything with < 1 MB of traffic per token.

## Part 2 — w8a16 kernels
`gemv_fp8_rows` (decode, one row per token, the row-batched shape that stage 49 established) and the prefill tiled/rows form. Activations
stay bf16/f32; scales applied in fp32 at accumulation, matching how the NVFP4 path already handles `weight_scale_2`.

## Tolerances (dtype-derived, stated with their reason — never 1e-6)
e4m3 carries **3 mantissa bits**, so a single rounding is ≤ 2^-4 = 6.25 % relative and ~1.8 % RMS. Kernel validation therefore compares
against `core/src/ref/` with **e4m3-rounded inputs** at a tolerance derived from that, and the *engine* comparison against bf16 is a
**quality** metric (ids, KL), not a correctness one. Do not tune the kernel to match bf16 bit-for-bit; that is not what it computes.

## THE RISK, stated up front
Quantising dense changes the residual stream by ~1e-2 relative, and the **NVFP4 router is discontinuous** (stage 24: a 1-ulp residual
move flips expert routes). So **prompt A's ids will probably move.** That is a quality question, not a bug, and it is scored by the
existing gate:
- `real_quality`: top-1 **5/5**, scale in **[0.5, 2.0]**, mean **KL ≤ 1.0** (bf16 reference: KL 6.7696e-2, prefix 5/5);
- natural text **≥ 8/10** at the same chunk size as the reference (stage 24 rule: every quality number carries its chunk size);
- every number recorded **beside** its bf16 counterpart, not instead of it.
If quality fails, that is a real result: report it and stop. Do not quietly narrow the whitelist until the numbers pass — report which
tensors are responsible.

## The bar, as set by the user: **30-40 % off decode** (94.0 -> 56-66 ms/token, i.e. 14-18 tok/s)

**Scope: this is a decode-only lever.** In prefill the dense matrix is read once per 448-token chunk — 8.62 GB across a 10.9 s chunk is
~0.2 % of it — so prefill is expected to move **~0** (it is 100 %-busy NVFP4 expert GEMMs). If prefill moves materially, say so: it means
the prefill model is wrong and that is worth knowing.

The bar only holds if dense is 60-80 % of the decode token's GPU time. Two ways it lands BELOW the bar, both of which must be reported with
their measurement rather than smoothed over:
1. **Request-bound rather than byte-bound.** At 22 % of roofline the limiter is outstanding loads, not bytes. Halving bytes halves the
   time ONLY if the number of requests also halves — 2560 fp8 at 16 B/load is **160 loads against bf16's 320**. If the kernel degrades to
   narrower loads, requests do not halve and the gain approaches zero. Report **loads per row** before and after.
2. **Dequant becomes the new limiter.** The fp8->f32 widening is per element; in a register-bound loop it can replace precisely the time
   the bandwidth saved. Report achieved GB/s per family so this is visible as "bytes fell, GB/s did not rise".

## Acceptance
1. Conversion cost, bytes on disk, and a hash proving the converted weights are reproducible run-to-run.
2. Decode steady state at horizon 16 and 32 and prefill 448 (baselines **93.8 / 118.7 ms**, **10,880.8 ms = 24.29 ms/token**), with
   `J/token`, `bytes/token` and GPU busy alongside.
3. Kernel-vs-`ref/` validation with e4m3-rounded inputs, tolerance derived from e4m3 precision and **stated with its reason**.
4. The quality gate above, bf16 numbers beside it.
5. Both gates, foreground.

## Do not
Do not touch the router, indexer, norms, `A_log`, `dt_bias`, `conv1d`, or the PLE projection. Do not merge with another change. Do not
trade a quality assertion for a speed number.
