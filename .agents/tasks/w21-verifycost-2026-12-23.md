# W21-VERIFYCOST — post-A2ROWS verify-row marginal cost

Lane W21-VERIFYCOST (slot-20, branch `lane/w21-verifycost` off trunk
`908f247`), 2026-12-23.

## 0. Prediction before the first GPU run (rule 14)

The served post-A2ROWS verify forward is expected to remain a single walk, but
its marginal cost is still dominated by the row-batched weight-carrying
families, not by attention or route resolution. The fresh audit will test that
against the steady one-row reference in W21-RAWPROF (1,071 launches, 19.0135 ms
sampled device) and the existing post-A2ROWS rows=5 audit (1,343 launches,
37.1067 ms). The prediction is deliberately conditional on the fresh rows 2..4
table:

1. **Primary:** `gemv_q8_rows_shared_f16` and the NVFP4
   `..._grouped_gate_up_rows` / `..._grouped_rows` families will carry most of
   the rows>1 excess. Their shared weight walk is reused, but the per-row
   arithmetic and activation streams grow with the row count; the Q8 standalone
   matrix (28.5–28.7 MB at m=1/2/4/8 while duration rises 64.99 -> 193.28 us)
   is the mechanism to check in the served table.
2. **Secondary:** `gdn_decode_reg_state_rows`, the two hyper rows families, and
   the other Q8 rows families will add linear row cost. `attn_decode_row` and
   `moe_route_resolve` are expected to be small on the warm post-A2ROWS path;
   if the fresh table instead names either as dominant, the audit stops the
   proposed kernel edit and records that refutation.
3. **Target:** reduce the served verify marginal from roughly 6.5 ms/row to
   **<= 4 ms/row**, which is the stated route to auto conv >= 60 t/s and struct
   >= 100 t/s. This is a falsifiable target, not a promised result. One gated
   change will be chosen only from the largest fresh marginal family; no
   rows==1 arithmetic or adaptive A2 policy will be changed.

The audit will use the served `auto` conv fixture (and struct if the first window
is cheap), `INFERNO_KERNEL_AUDIT=1`, a nonzero `INFERNO_KERNEL_AUDIT_SKIP`, and
the token gate for rows 2..4. Each GPU window will use `tools/gpu-lock.sh`, with
a timeout, load average, and `buff/cache` recorded; no build will run inside a
window. If the change is arithmetic, the matching paired rows>1 KLD gate is
T=66 / 100 chunks (or a documented reason it is too expensive to run); if it is
path-choice/bit-identical, the digest, 64-step ids, fixture cells, and raw
controls are the gate. `zig build test-cpu`, `cargo build --release`, and
`cargo fmt --check` are required.

No GPU measurement has been run for this lane when this prediction was written.

## 1. Audit result and the single gated change (prediction updated before the edit)

The fresh windows confirm the predicted family ranking. In the warm rows=2
window the grouped NVFP4 gate/up family is 3.4067 ms and down is 1.8387 ms;
the rows=4 window has 5.6716 ms and 3.1840 ms, and the post-A2ROWS rows=5
reference has 7.3399 ms and 4.0395 ms. Attention and route resolution remain
small (the preliminary rows=2/4/5 regression is about 0.29 and 0.03 ms/row,
respectively). The cold rows=3 window is retained as a cold datapoint, not as a
steady wall reference. The prior W21-VERIFYATTN warm probe is comparable in
engine shape (same checkpoint hash and real loaded engine, with warm
checkpoint restore); its rows=1/rows=5 counted-launch table also shows the
NVFP4 families, rather than attention or route resolution, carrying the warm
excess. It is historical evidence, not a new current-lane wall measurement.

The source review found a specific repeated term in the two row-batched NVFP4
kernels: each activation row calls `dot_e2m1_8_hw` again for the same packed
weight word, so the E2M1 decode is repeated once per row. The Q8 shared-row
kernel already decodes a unit once and reuses it across its row accumulators.
The selected change is therefore to decode each NVFP4 unit's gate/up (or down)
words once per unit and reuse those exact values across the row accumulators.
The fmaf order, scales, reductions and output words stay unchanged; the
rows==1 single-row kernels and the adaptive A2 policy are untouched. This is a
term-removal change (repeated decode -> one decode per unit), not a tile or
knob sweep.

The change is bit-identity/path-choice only. The gate is the existing
row-batched-versus-per-row identity test, two `dc85c99fe0092e4d` digests at
16,384 with 64-step ids, unchanged fixture auto conv/prose/struct cells and
raw off/raw controls, plus `zig build test-cpu`, `cargo build --release`, and
`cargo fmt --check`. No KLD arm is needed unless the identity test fails; if
it fails, the lane stops rather than silently accepting new arithmetic.

Before the first post-edit GPU window, the arm prediction is: rows>1 NVFP4
row-batched gate/up and down recorded time falls because the same packed word
is decoded once rather than once per row; rows==1 and all non-NVFP4 families
are unchanged. The acceptance criterion for the arm is a lower paired auto
conv `verify_ms` with identical ids and no fixture-cell regression beyond the
sample spread, followed by a fresh marginal table. The <=4 ms/row and >=60
conv / >=100 struct t/s targets remain goals, not claimed results. The first
confirmation will be the clean auto conv cell; the full fixture matrix and
digest follow only if that arm is correct and not slower.

## 2. Decode-reuse arm refutation and revert

The first post-edit clean auto conv cell was correct (`streams_agree=true`,
`ids_fnv=9e9ba66a3d54ea65`) and measured 51.07 t/s median / 50.90 mean,
against the prior unpaired 50.86 / 50.67; this is not a paired win claim. The
post rows=2 SKIP=4 audit was 3.4168 ms gate/up versus 3.4188 ms before and
1.9371 ms down versus 1.9335 ms before. The post rows=5 SKIP=4 audit was
7.3499 ms gate/up versus 7.3399 ms before and 4.0330 ms down versus 4.0395 ms
before. Neither is a material improvement.

The decisive check is the compiled body: baseline and edited down SASS both
contain 64 `F2FP.F16.E2M1.UNPACK_B` and 340 `FFMA` instructions; baseline and
edited gate/up both contain 128 and 767 respectively. The compiler had already
reused the decode, so the source edit did not remove the predicted term. Both
versions use 128 registers in gate/up and 80 in down, with no spills. The edit
was reverted; no kernel change remains. A rows=2 SKIP=1000 post-audit attempt
also aborted with status 134 in the known concurrent audit recorder path and
is not used as evidence. The next mechanism needs a new decision; this lane
has not silently started a second kernel arm.
