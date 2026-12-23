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

The initial source-review hypothesis was a specific repeated term in the two
row-batched NVFP4 kernels: each activation row calls `dot_e2m1_8_hw` again for
the same packed weight word, so the E2M1 decode might be repeated once per row.
The Q8 shared-row kernel already decodes a unit once and reuses it across its
row accumulators. Section 2 records that the compiled NVFP4 body already reused
the decode and refutes this hypothesis.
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

## 3. Audit windows and marginal-cost attribution

The table below is the collected audit record, not a set of clean wall-time
measurements. `Q8` is the canonical Q8 rows/shared family (shape variants are
summed); `G/U` and `D` are the NVFP4 grouped gate/up and down families. Family
entries are recorded ms / launches. The rows=1 reference is the steady
W21-RAWPROF window; the rows=4 SKIP=160 window and the rows=5 reference have
incomplete forward coverage and are not steady wall references either.

| rows | window | launches recorded / issued | sampled ms | forward ms (sampled/wall) | largest recorded families (ms / launches) |
|---:|---|---:|---:|---:|---|
| 1 | steady RAWPROF | 1,071 / 1,071 | 19.0135 | 20.8160 (91.3%) | Q8 5.4500/108; G/U 2.1725/48; hyper-down 1.8465/97; D 1.1445/48 |
| 1 | cold SKIP=4 | 1,200 / 1,200 | 22.8026 | 207.3645 (11.0%) | Q8 5.3753/108; pair 2.2046/103; f32x 2.1859/103; G/U 2.1803/48 |
| 2 | cold SKIP=4 | 1,363 / 1,363 | 26.1581 | 221.1945 (11.8%) | Q8 5.6587/108; G/U 3.4188/83; D 1.9335/83; hyper-down 1.8882/97 |
| 2 | warm SKIP=1000 | 1,196 / 1,196 | 22.9790 | 32.2033 (71.4%) | Q8 5.6721/108; G/U 3.4067/52; D 1.8387/52; hyper-down 1.8903/97 |
| 3 | cold SKIP=4 | 1,263 / 1,263 | 28.0415 | 46.9623 (59.7%) | G/U 5.3856/64; Q8 6.3230/112; D 2.8417/64; hyper-down 1.9509/97 |
| 4 | cold SKIP=4 | 1,642 / 1,642 | 37.8611 | 436.2114 (8.7%) | G/U 7.2441/174; Q8 6.2896/108; D 4.2103/174; hyper-up 3.2451/97 |
| 4 | SKIP=160, low coverage | 1,362 / 1,362 | 33.3861 | 59.8432 (55.8%) | Q8 7.0767/112; G/U 5.6716/82; hyper-up 3.2480/97; D 3.1840/82; hyper-down 2.4149/97 |
| 5 | post-A2ROWS SKIP=4 reference | 1,343 / 1,344 | 37.1067 | 45.1733 (82.1%) | G/U 7.3399/71; Q8 7.5735/110; D 4.0395/71; hyper-down 2.2115/96; hyper-up 1.9693/96 |

A current-lane warm rows=1 event dump was not obtained: the exact-token audit
gate did not fire for the warm fixture, and SKIP=4 landed on a cold forward.
The steady rows=1 reference is therefore used only as a reference, not as a
paired wall measurement. Cold SKIP=4 forwards are excluded from the slope fit;
rows=3 is also excluded because its window is cold.

Using the canonical family times at rows 2 (warm), 4 (SKIP=160), and 5
(post-A2ROWS reference), a least-squares slope in rows gives **4.77985 ms/row**
for total sampled device time. The pairwise total slopes are 5.20355 ms/row
from rows 2 to 4, 3.72060 ms/row from rows 4 to 5, and 4.70923 ms/row from rows
2 to 5. The steady rows=1 to warm rows=2 difference is 3.96550 ms/row, but it
crosses different context/fixture conditions and is not a clean marginal wall.

The leading canonical-family regression slopes (rows 2/4/5) are:

| family | ms/row |
|---|---:|
| NVFP4 grouped gate/up | +1.2855 |
| NVFP4 grouped down | +0.7249 |
| Q8 rows/shared | +0.6436 |
| GDN decode | +0.3085 |
| Q8 pair | +0.3073 |
| attention decode | +0.2903 |
| Q8 f32x | +0.2888 |
| hyper up / down | +0.1578 / +0.1292 |
| Q8 qsplit / gather | +0.1539 / +0.1345 |
| route resolution | +0.0328 |

These are audit-attribution slopes with device-event inflation and mixed
coverage, not a claim that the served wall marginal is 4.77985 ms/row. For a
historical warm cross-check only, the prior W21-VERIFYATTN probe has rows=1
20.8318 ms and rows=5 36.6764 ms sampled, an excess of 15.8446 ms over four
rows, or **3.96115 ms/row**; it is not a current-lane wall result. The <=4
ms/row target, auto conv >=60 t/s, and struct >=100 t/s are not established by
this profile. The recommended next mechanism for another lane is to investigate
true NVFP4 row-group weight-slab reuse/scheduling (including the groups beyond
`group_rows_tile` that loop over rows), priced with a new prediction and SASS
check; decode reuse alone is already present in the compiler output. No second
kernel mechanism was attempted in this lane.
