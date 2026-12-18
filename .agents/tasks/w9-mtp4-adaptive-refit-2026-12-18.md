# W9-MTP4 — the adaptive depth re-fitted from a bracketed window, and the unused Snapshot reservation dropped

Lane W9-MTP4 (slot-20), 2026-12-18, base `308fbcd` (MTP-3 merged at `518e2b7`, ledger
`308fbcd`). Two items from the MTP-3 report:

1. `AdaptiveDepth` picked one draft too deep on prompt B (k = 3 where the measured optimum is
   k = 2) because `RoundCost::MEASURED` put a constant 5.45 ms on each verify row while the
   chain's own walls read 10–17 ms.
2. The whole-sequence `snapshot.Snapshot` reservation (36 MB at open) was dead: MTP-3's
   reject-free rollback uses `RowPoints`, not the pre-round snapshot.

**No default is flipped**: `INFERNO_MTP_K` unset is still 0, `INFERNO_MTP_ADAPTIVE` is still off
by default, and k = 0 is byte-identical (§4).

## 0. Verdict

* **Item 2 done**: the loaded path reserves only `RowPoints` at open (`reserveVerifyRowPoints`),
  and the two dead exports (`inferno_model_sequence_snapshot_loaded` / `_restore_loaded`), their
  Rust wrappers, `seq_snapshot` and `captureSequenceSnapshot` / `restoreSequenceSnapshot` are
  gone. `Snapshot` itself stays: the prefix cache's block checkpoints (`model/checkpoint.zig`)
  hold it.
* **Item 1 done, with one correction to the hypothesis**: the bracketed window's verify walls
  put the marginal row at ~13 ms (not 5.45) and its *second* difference **negative** — the
  per-row cost *falls* with the row index (rows 2→3 → 4), it does not grow: the distinct expert
  slabs an extra row routes to are a union that saturates. The re-fit also fixed a real error in
  the expectation (`expected_tokens` summed *conditional* per-index acceptances; it is the
  chain product) and added the round's own fixed cost, which is what makes a deeper round pay.
* **The rule's choice** after the re-fit: prompt A → **k = 2**, the measured optimum (51.5 tok/s
  against k = 3's 45.5 and k = 1's 37.4). Prompt B → see §3: the rule now sits on the k = 1 /
  k = 2 boundary (model margin < 1 %) and no longer overruns to k = 3.

## 1. The Snapshot reservation

`loaded.zig` reserved two things at sequence open: `snapshot.Snapshot` (a whole-sequence copy of
the GDN recurrence, conv rings and n-gram stream — 36 MB on rank 0) and, since MTP-3,
`snapshot.RowPoints` (the per-row verify points). Nothing read the first after MTP-3: a
rejection restores a row from `RowPoints`, and a round that is accepted never touches it.

Removed: the `seq_snapshot` field, `captureSequenceSnapshot`, `restoreSequenceSnapshot`, the
two C exports, their ABI manifest entries (regenerated) and the Rust `snapshot()` / `restore()`
wrappers with their `snapshot_position`. `reserveSequenceSnapshot` became
`reserveVerifyRowPoints` and allocates the per-row region only. `model/snapshot.zig`'s header now
says what `Snapshot` is for (the checkpoints) and that speculation uses `RowPoints`.

## 2. The re-fit

### 2.1 What changed in the model

1. **The expectation is the chain product.** `alpha_i` is conditional on the drafts before it
   having stood, so the probability that draft `i` is reached *and* stands is
   `alpha_0 * ... * alpha_i`, and `expected_tokens(k)` is `1 + a_0 + a_0 a_1 + ...`. MTP-3 summed
   the conditional probabilities (`1 + sum a_i`), which counts a draft that a round reaches one
   time in three as if it paid on every round: on prompt B it read a 2.13-id round as
   2.77 ids — one draft too many, and one draft too deep.
2. **The round's fixed cost is fitted, not the unassisted step.** `fixed_ns` is the verify
   forward's first row *plus* the round's own host work (id broadcast, position read, restore,
   stream wait). The unassisted `k = 0` step is not in the fit: a one-row forward pays every
   row's expert fetch exposed where a `k + 1`-row verify overlaps them, and it reads under the
   fit's intercept at the same row count (window: 30.0 vs 31.4 ms on A, 38.1 vs 52.0 on B).
3. **The per-row cost is `row_ns * row_decay^(i-1)`**: the first added row at `row_ns`, each
   further one scaled. `row_decay` can express growth (> 1) or decay (< 1); the fit says < 1
   (see 2.3).
4. **The estimator is a rolling mean (rate 0.25, a four-round memory)** over the rounds that
   compared the index, 0.5 until an index is compared. A cumulative beta posterior (MTP-3's
   estimator, with trials) was measured first: on prompt A the warm-up's low acceptance held
   `alpha_0` at 0.54 while the burst was accepting 0.76, leaving the rule at k = 1 for 35 of 37
   rounds (34.1 tok/s against k = 2's 51.5). The acceptance the rule is deciding about is the
   next round's.

### 2.2 The bracketed window

One `tools/gpu-lock.sh` acquisition, 18:11:39–18:19:01, load 1.7–3.2, arms `k = 0, 1, 2, 3, 0`
per prompt on rank 3 (all four ranks agree to 0.01 ms on the verify wall), 16-token prompts,
32 warm-up ids + 64-id burst:

| arm | A tok/s | A verify ms | B tok/s | B verify ms |
| --- | ---: | ---: | ---: | ---: |
| k=0 (first) | 31.46 | 30.00 | 23.57 | 38.14 |
| k=1 | 37.39 | 43.50 | 24.54 | 60.60 |
| k=2 | **51.50** | 57.63 | **25.81** | 72.80 |
| k=3 | 45.50 | 61.85 | 21.77 | 87.87 |
| k=0 (repeat) | 34.70 | 27.22 | 24.36 | 36.80 |

The control bracket: A 31.46 / 34.70 tok/s (9.3 % apart), B 23.57 / 24.36 (3.3 %).
Verify-wall deltas: A 13.50 (1→2), 14.13 (2→3), 4.22 (3→4); B 22.46, 12.20, 15.07. On the
verify path (rows 2→3→4, the arms that all run the verify forward): A 14.13 then 4.22, B 12.20
then 15.07.

### 2.3 The fit, and the shape it gives

* first added row `row_ns` = 13.2 ms (mean of the 2→3 deltas: 14.13 and 12.20),
* `row_decay` = 0.73 (ratio of the pooled 3→4 delta to the pooled 2→3 delta: 19.29 / 26.33),
* `fixed_ns` = 41.7 ms (the k = 1 round wall less its row and its maintainance, pooled: A 31.4,
  B 52.0 — the round's fixed cost is 1.05× the unassisted step on A and 1.36× on B),
* `draft_ns` = 1.46 ms (module 0.81 + band 0.65), `advance_ns` = 0.87 ms (module pass only).

**The growth hypothesis is refuted in this regime.** A per-row cost that grows with the row
count predicts the second delta above the first; the window measures the opposite on A
(14.13 → 4.22) and, in the other two clean windows MTP-3 recorded (sweep3: A 14.94 → 6.00, B
11.45 → 9.68; sweep4: A 12.99 → 5.03, B 19.47 → 11.29), in five of six prompt-windows. The
mechanism the hypothesis named — more rows route to more expert slabs — is a union that
saturates: W9-ROW counted 231 distinct experts at 2 rows and 388 at 4 (78.5 a row, not growing).
The one place a marginal row *does* rise is the warm verify harness above five rows
(W9-ROWBOUND: 4.6–6.4 ms at 2..5 rows, 6.2–8.1 at 6..9, the hyper-connection 4-row tile), which
this fit does not cover and the exponential does not carry.

## 3. The adaptive arm re-run

One lock acquisition each, rank 3, 64-id burst after 32 warm-up ids, `INFERNO_MTP_K=3` as the
deepest round. The bracket is the k = 0 arm at both ends; the box drifted within the B window
(its controls are 11.54 / 17.54 tok/s apart), so B's absolute rates there are not quotable.

**Prompt A** (control 30.34 / 34.26 tok/s; measured optimum k = 2 at 51.50 in the §2 window):

| arm | tok/s | verify rows mean | depth per round |
| --- | ---: | ---: | --- |
| k=0 | 30.34 – 34.26 | 1 | — |
| **adaptive** | **49.92** | 3.0 | **k = 2 for 20 of 21 rounds** (k = 3 once), from round 0 |
| k=2 (window 2) | 51.50 | 3.0 | — |
| k=3 (window 2) | 45.50 | 4.0 | — |
| k=1 (window 2) | 37.39 | 2.0 | — |

The rule holds k = 2 on prompt A — the measured optimum — where MTP-3's rule picked k = 2 as
well, and where the two intermediate estimators measured during this lane did not: a
cumulative beta posterior read 34.1 tok/s (k = 1 for 35 of 37 rounds) and a ten-round rolling
mean 32.9 (21 of 31 round at k = 1). Both were held down by prompt A's warm-up, whose
acceptance is ~0.3 against the burst's 0.77.

**Prompt B** (control 11.54 / 17.54 tok/s — the box was contended, this window is not quotable):

| arm | tok/s | verify rows mean | depth per round |
| --- | ---: | ---: | --- |
| adaptive | 21.41 | 2.1 | k = 2 for 2 rounds, then **k = 1 for the rest** (35 of 38) |
| k=2 (a1 window, adaptive at k = 2) | 26.97 | 2.9 | — |
| k=1 (window 2) | 24.54 | 2.0 | — |
| k=2 (window 2) | 25.81 | 3.0 | — |
| k=3 (window 2) | 21.77 | 4.0 | — |

**The residual on B, and where it comes from.** With the chain-fitted cost the k = 1 and k = 2
rounds on prompt B are within 1-2 % per token — the rule needs `alpha_0` above 0.634 to deepen
(with the 0.5 prior on the untested index 1) and prompt B's `alpha_0` is 0.63-0.77 — so the rule
explores k = 2 twice, sees draft 1 land at 0.47, and settles at k = 1. The measured optimum is
k = 2 by 5-14 % (`w2` 25.81 against 24.54; `sweep5` 27.15 against 23.74; `sweep4` 25.12 against
23.74; `sweep3` 23.65 against 22.27). Two things would close it, and neither is in this commit:

1. **The round's fixed cost is a property of the regime, not of the model**: the verify walls
   read `fixed` 31.4 ms on A and 52.0 ms on B (the chain fetches its expert slabs at different
   rates), and the shipped constant is their mean, 41.7. Calibrating `fixed` per request from
   the `verify_ns` every round already reports would put B on the k = 2 side — and prompt A on
   the k = 1 side (`fixed` 31.4 raises A's threshold for a second draft to `alpha_0` 0.90
   against a measured 0.77), where only exploration would recover it.
2. **Exploration**: the rule's estimate at its current depth is not an unbiased estimate of a
   deeper round, because a rejection changes the positions the chain samples
   (`alpha_0` 0.77 at k = 1 against 1.00 at k = 2 on prompt A).


## 4. Gates

All on the committed tree (`d475cfc`), under `tools/gpu-lock.sh`:

```
mtp_verify k=3 (INFERNO_MTP_VERIFY_STEPS=16, digests on)
  -> ok; digests 17 control positions, 9 round(s) checked; wrong-draft verify + refill 0.110 ms;
     ids [279, 2614, 10895, 11, 321, 3019, 25522, 1518, 4237] on all four ranks
real_determinism (INFERNO_DET_CONTEXT=16384, 2 runs)
  -> device top-1 279, ROW-DIGEST 0fbd2d6b82aea526 x2, 0 of 248,320 logits differ
mtp_measure identity, prompt B: k=3 and k=0, INFERNO_MTP_IDS, cmp first 90
  -> IDENTITY OK (24 rejected rounds at k=3)
zig build test-cpu    -> ok
cargo test --release --lib -p inferno-host (under the lock) -> 202 passed, 0 failed, 1 ignored
```

One earlier run of the same gates at 18:47-18:53 on the intermediate tree (item 2 plus the
first version of the model) read the same three numbers: refill 0.107 ms, digest
`0fbd2d6b82aea526` x2, identity OK.
