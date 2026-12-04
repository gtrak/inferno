# I-100 — price the graph lever by capturing one, and batch the family that is a fifth of the launches

## Established (stage 68, measured)
- **Launch issue 3.85 ms/token** over **2,382 launches** (~1.6 µs each; instrument-inflated by ~0.2 ms).
- **756 of the 2,382 are one family**: `gemv_fp8_rows_f32x`, **1,179 µs** of the 3.85 ms. `gemv_nvfp4_f32_split_grouped` is 144 launches / 235 µs.
- Assembly is now 9.5 ms and sits *inside* the 17.3 ms exposed-fetch term.
- Step ≈ 75.7 ms = 42.27 kernels + 17.3 fetch (9.5 assembly) + 3.85 launch + ~12 other host. Wall 76.279.

## Scope, in this order (cheapest lever first)
1. **Close the fingerprint reporting trap** (small, do it first, CPU-only): the ledger's before/after hashes are FNV over the whole struct while `diff()`
   compares a subset, so a correctly reported run can show two different hashes. **Make them agree by construction** — hash the fields `diff()` compares, keep
   the full hash for identity — and add a test that a reported run's compared hashes are equal. A guard whose evidence reads as "it didn't fire" is not a guard.
2. **Batch `gemv_fp8_rows_f32x`.** 756 launches for ~1.2 ms: find why the family is issued per-row, batch it the way `gemv_nvfp4_f32_split_grouped` already
   batches (144 launches for 10 experts), and measure **launch count and host launch time** before/after with the now-working host audit. Target ≥ 4× fewer
   launches on that family.
3. **Capture the inter-readback segment as one graph** — the ~50 launches per layer between two router readbacks, MoE releases and fetch decisions outside it.
   Then replay it for all 48 layers. Report the captured **wall** and the **launch count inside the graph**.
4. **Say what a full-step graph would need**: the two host branches (route readback, tier refill) are the blockers; name what a device-side dispatch would have
   to produce for the whole token to become one graph, since that decision follows from (3)'s number.

## Acceptance
1. Compared-hash congruence with a test; no behaviour change to the ledger's schema beyond what that needs.
2. The family batched, with launch count and host launch time measured before/after (host audit is now trustworthy), and **ids exact**.
3. **A captured graph, replayed, with bit-identical ids AND bit-identical logits against the eager path — asserted by a test**, not in prose. If capture is
   impossible for a named structural reason, that reason plus the launch-count result is the deliverable.
4. Wall from a **clean run** (host audit off, load < 1.5 at start) against 76.279; ids `279, 2614, 10895, 11, 321, 3019, 25522, 1518` (8 ids) and the 16-id
   prompt A FNV-1a-64 `130d0de5c58edc70`.
5. Both gates. Nulls reported as nulls; a sub-10 ms wall delta is not evidence and must be labelled as such.

## Rules
**You are the only lane** — nothing else on the box, no sibling analysis lane (two runs were voided at 0.58/0.79 against a 0.5 tolerance). Host-audit runs are
attribution only. FP8 stays default. Do not touch stage 45's `slot_read` ordering or the expert kernel. No commit; patch to `/tmp/laneBX-*.patch`.
