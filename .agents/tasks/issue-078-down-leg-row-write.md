# I-078 — the grouped down stage writes 1 of 32 rows; everything else in the grouped path is proven

## Exactly where it stands (I-077, measured)
Exonerated, block-for-block against `core/src/ref/nvfp4.zig` (an independent implementation of the format):
- **The activation quantiser.** `quantizeWeightRow` (host twin of `quantize_activations_nvfp4` / `moe_quantize_gathered`) matches the reference
  over **8,192 blocks**, scale byte and all 16 nibbles, across normal / heavy-tailed / uniform / one-outlier shapes. A *correct* NVFP4 block
  round-trips at **~9–10 % RMS** (e2m1 steps are 0.5, 1, 2, 3, 6 — the coarseness is the format, not the engine).
- **The gate/up wiring.** 32 rows × 1,280 columns of the real `[row][gate|up]` layout, two experts in one batch with **different**
  `weight_scale_2`, a non-identity gathered row order, gate → 0–639 and up → 640–1279 via `c_row_stride`/`c_first`: **err/|ref| = 9.664e-8**
  against a 3e-6 band, 40,958 of 40,960 outputs distinct.

**The defect:** the grouped **down** stage (`moe_silu_quantize` → grouped down → `moe_scatter_rows`) leaves **79,457 of 81,920 products exactly
zero — 1 of 32 output rows written** — while the *same* weights and activations through the row GEMV match an f64 oracle to **2.619e-10**.
Both fragment producers verified, so the fault is **between the activation fragment and the down epilogue**.

Model-level consequence (why this is worth a lane): W4A4 reads 0/5 prefix top-1, mean KL **1.26e1**, logit scale shrunk to **0.132–0.605** —
lost signal, not added noise. The control on the same tree is 5/5, KL 6.77e-2, natural 8/10.

## Suspects, in the order I would test them
1. **Row-tile geometry for the down leg.** Down is N=2560, K=640 with 32 gathered rows; gate/up is the transpose. The row-tile arrays (expert
   slot, first gathered row, live rows) are built **per batch and locally per tile** — if they are built for the gate/up shape and reused for
   down, only the first tile's rows land.
2. **`moe_scatter_rows`** writing only row 0 (destination stride / base), since the symptom is *one row written*, not *nonsense in all rows*.
3. **`moe_silu_quantize`'s** fragment geometry for the down projection's K=640 (its activation fragment is `[rows][640]`, a different tile count
   from gate/up's `[rows][2560]`).
4. The epilogue's `c_row_stride`/`c_first` for the down half (the `[row][gate|up]` split does not exist here — down writes `[row][hidden]`).

## Acceptance
1. **One failing test first**: reproduce "1 of 32 rows written" in a unit test at the real shape (32 gathered rows, down 2560×640, two experts,
   non-identity gather) — a test that fails before the fix and passes after, asserting **every** row, not a tolerance.
2. After the fix: the same test asserts grouped-down == row-GEMV within the **in-place-vs-fragment** agreement (~3e-7), not a dtype-derived band,
   because the operands and the summation order are identical.
3. Then the model-level table with `INFERNO_GROUPED_PREFILL=1`: prompt A's first id, prefix top-1, **mean KL**, natural 8/10, logit scale — with
   the W4A16 control beside it. **Ids may still move**; the deciding number is KL, and if W4A4 costs the model even correctly wired, report that
   as the answer rather than hunting further.
4. Both gates. **Flag stays off by default**, and the default path's numerics must not change (control: 5/5, KL 6.77e-2, natural 8/10).

## Do not
Do not widen a tolerance, do not skip a row in an assertion, do not add a repack or fragment slot layout, do not merge two changes.
