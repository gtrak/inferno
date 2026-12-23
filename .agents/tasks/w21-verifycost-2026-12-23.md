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
