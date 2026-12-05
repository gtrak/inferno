# I-124 — the chunk sweep with the new kernel: measure 4,096 (and 2,048), because the fixed cost is per chunk

## Why this is the next measurement, and it is cheap
Stage 90 shipped the grouped dequant-in-shared HMMA expert kernel: the family went **84.4 % → 9.30 % of kernel time**, at **19–22 % of peak** useful rate. But the chunk only
gained **1.09–1.12×** (11.849 / 12.169 ms/token at 1,024 against 13.294), because kernels are now only ≈**20 %** of the chunk. The rest is **fixed per chunk**:

```
host assembly:  all 24,576 slabs per chunk × 185 µs/slab (stage 83)  = 4.5 s/chunk   ← independent of chunk size
tier stream:    68 GB per chunk / 7.11 GB/s                          = 9.6 s/chunk   ← independent of chunk size
token count:    divides both
```
**Every expert is touched by any chunk**, so prefill's cost is a per-chunk constant. At 1,024 tokens that constant is 66 MB/token of fetch and 4.4 ms/token of assembly; at 4,096 it is a
quarter of that per token. **Stage 84 measured 4,096 as 3.3 % worse — but that was on a GEMV whose kernels dominated, so it does not transfer** (stage 89 re-priced the padding: 3.2× waste
at 1,024, 1.6× at 4,096, 1.00× at 16,384).

## Scope — one lane, measurement only
1. **Prefill at 1,024, 2,048 and 4,096** with the new kernel, same id list extended, `--warmup 12`, 6 samples: **ms/token, tok/s, p10/p90, chunk printed** on each.
2. For each: the **fixed-cost split** — fetch span and exposed, host assembly (`assemble_ns`), MoE lap — so the amortisation is visible rather than inferred.
3. **The kernel's own % of peak at each chunk** (padding falls as the chunk grows: an expert serves ~20 rows at 1,024 and ~80 at 4,096 against a 32-row block).
4. State which chunk **maximises tok/s**, with the three points, and whether the optimum is now the ceiling.

## Acceptance
- The three-point table with every number carrying its chunk.
- Ids exact (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`); **KL at 2,048 at the best chunk** against `9.0522e-3`.
- **No code changes** unless a chunk above 4,096 is needed, which it is not (PLE caps `chunk_tokens_max` at 4,096) — if that cap turns out to bind the optimum, say so with the number and stop.

## Rules
Two measurement runs then report; `--warmup 12`; voided run → one retry. Do not touch the kernel, the chunk policy, the fetch, placement or the arena. **Do not change the chunk default** —
the policy already derives it; this lane produces the curve that says whether the derivation should cap at 1,024 or at the ceiling.
