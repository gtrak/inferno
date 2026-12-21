# W19-HC8FLIP — prediction (written before the lock; rule 14)

Lane W19-HC8FLIP, slot-15, branch `lane/w19-hc8flip` off trunk `0e9935b`.
Tree at prediction: `37a685a` + `6b11828` (the flip: `INFERNO_HYPER_HC8` absent
→ `.down`; explicit empty/`0`/`off` → `.off`; plus the two mechanical repairs
of merged-trunk build breaks, `FOREIGN_VARIABLES` count 71→72 and the ABI
rendered-header trim for Zig 0.14.1's ~112 KB comptime segfault).

The decision is the operator's: flip the default to `down` on W19-OPTSET's
measured T=66 number (B-RN + hc8 down = 0.05522, 0.00046 inside the 0.05568
bar; B-RN alone 0.05581, 0.00013 outside). The arm changes arithmetic, so the
flip's gates are (a) the route actually becomes the measured arm and the old
arm is recoverable, (b) determinism and verify-identity gates hold on the new
default, (c) the speed repeats on the flipped default, (d) served table.

## Success criteria and predictions

1. **`real_determinism` 16,384 ×2, default env (hc8 down + A2 on).** The
   prefill forms read a per-rank bf16 mirror of `hc8` values (`widenHyperMixHc8`),
   which is the hc8 values rounded once more to bf16, so the default digest is
   **predicted to differ from `dc85c99fe0092e4d`** (the bf16 path's digest):
   an arithmetic change, not a bug. Both in-process forwards must agree byte
   for byte (`0 of 248320 logits values differ`), exit 0. Whatever digest it
   is, record it.
2. **`real_determinism` 16,384 ×2, `INFERNO_HYPER_HC8=off`.** Must reproduce
   the pre-flip default exactly: both forwards **`ROW-DIGEST dc85c99fe0092e4d`**,
   0 of 248,320 differ.
3. **4-chunk T=66 smoke rows.** `INFERNO_HYPER_HC8=off` rows byte-identical to
   the recorded `rows-brn.tsv.gz` (md5 `42bca7a1…`, the pre-flip default).
   Default env (hc8 down) rows byte-identical to the first 4 chunks of recorded
   W19-OPTSET `rows-brn-down.tsv.gz` (the measured arm), proving the flip
   routes to the arm that was priced.
4. **64-step decode ids.** Control (`off`) chain equals the recorded pre-flip
   control chain; default chain equals W19-OPTSET's recorded `decode-down`
   chain, diverging from control at token 24; every repeat within and across
   processes identical.
5. **Paired 64-step decode bursts (control = off, arm = default), 2 interleaved
   pairs.** Predict arm Δ **−0.37…−0.45 ms/token** (W19-OPTSET's down arm
   −0.365…−0.447); a paired mean in **−0.30…−0.50** confirms; sign negative on
   every pair.
6. **`mtp_verify` identity k=3, guard bands ON, default env.** PASS exit 0,
   25 control positions / 13 rounds checked, teacher-forced and wrong-draft ids
   equal the control on all 4 ranks.
7. **Paired `mtp_verify` verify walls, k=1/2/4, STEPS=96, DIGEST=0, 3
   interleaved pairs (ctl = off, arm = default).** Predict k=1 **−0.64 ms**
   and k=2 **−0.50 ms** (W19-OPTSET single runs); k=4 settles W19-OPTSET's
   single-run +1.13 ms sign — either a consistent positive (~+0.5…+1.1 ms,
   rows hc8 kernel at 5 rows slower) or noise around 0; the three pair deltas
   are the evidence, no single run quoted.
8. **Served window (W17-SERVED4 protocol, 5 arms × 3 prompts, 6 samples + 1
   warm-up; default env = flipped).** Predict: off **~56–57 t/s** (W19-A2WARM
   55.02–55.19 at 18.2–18.3 ms/token, down cutting −0.37…−0.45 ms/token);
   adaptive/auto B **~106–107 t/s** (W19-A2WARM 105.01/105.02); adaptive A
   ~90–91 (W19-A2WARM 88.99); auto A ~90–91 (88.89); fixed k=2 B ~102–103
   (101.17); structured adaptive ~70 (69.00); structured auto ~78–79 (77.74).
   Opening/bracket off control within 1 % (rule 16).
9. **Gates.** `zig build abi` write+check ok, `zig build test-cpu` ok, host lib
   215 passed, clippy `-D warnings` ok, cargo fmt / zig fmt ok,
   `zig build test-gpu-support` expected 1 pre-existing trunk failure only
   (`model.glue` out_proj gemv inject), all others pass.
