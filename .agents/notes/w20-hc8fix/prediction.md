# W20-HC8FIX — prediction (written before the first lock session)

Tree: `cd66ff7` (trunk `5bc5fab` + the draft-mixer hc8 claim). Default
`INFERNO_HYPER_HC8` stays **off**; every arm below sets it explicitly.

## Arms

| arm | env | draft's 3 mixers |
|---|---|---|
| ctl | `INFERNO_HYPER_HC8=off` | BF16 (model BF16) |
| tdown | `INFERNO_HYPER_HC8=down INFERNO_HYPER_HC8_DRAFT=0` | BF16 (model down hc8 = W19-HC8FLIP's arm) |
| dd | `INFERNO_HYPER_HC8=down` | hc8 (model + draft down hc8) |

## 1. Draft-mixer hc8 (task 1) — acceptance prediction

W19-HC8FLIP measured the served MTP acceptance falling under hc8 down with the
draft left BF16 (A adaptive accept 0.867 -> 0.667, 88.75 -> 68.28 t/s;
structured adaptive 0.680 -> 0.652 / 68.93 -> 64.54; structured fixed 69.47 ->
64.60) while the structured output text and ids were **byte-identical** between
the arms. Same target stream, worse draft agreement, draft arithmetic unchanged
=> the draft's weights no longer match the target's perturbed residual stream.

**Prediction (falsifiable, rule 14).** With the draft's own three `down`
matrices in hc8 (`dd`):

* prompt A adaptive/auto: acceptance recovers to **>= 0.80** (ctl 0.867) and
  t/s to **>= 84** (ctl 88.75, tdown 68.28);
* structured adaptive/fixed: t/s within **2 %** of ctl (i.e. >= 67.5 / 68.0
  against ctl 68.93 / 69.47);
* prompt B: unchanged at ~104.6-104.8 (its acceptance never fell);
* plain `off` rows: ~56.3 t/s in every window (hc8 down's decode gain; the
  draft does not run there).

If `dd` sits on top of `tdown` for A and structured, the flip is viable on
acceptance. If `dd` is flat against `tdown`, the acceptance loss is not the
draft's weights and the flip stays off.

## 2. The k=4 (rows 5) verify penalty (task 2) — attribution prediction

W19-HC8FLIP: paired `mtp_verify` k=1 −0.556, k=2 −0.293, **k=4 +1.073 ms**;
warm served rows-only deltas V1 −0.35 / V2 +0.13 / V4 +0.64 ms.
The bf16 rows path has two entries the hc8 rows path does **not**:

* `ew_hyper_down_bf16_rows5` (and `rows3`): the grouped body
  (`ew_hyper_down_rows_grouped`, `ew_hyper_down_rows_weight` = 3 output rows a
  warp) — the activation re-read is the rows form's growth term (324 warps x
  `rows` x 40 KiB of `normed` f32 from L1/L2), and grouping cuts it 3x. The
  hc8 down rows entry (`ew_hyper_down_hc8_rows`) is the **one-output-row**
  body for every depth, and hc8 halves the *weight* read while leaving that
  activation term untouched, so the grouping matters more under hc8.
* `ew_hyper_up_bf16_rows_streams4` (`__launch_bounds__(128, 8)`) and
  `ew_hyper_up_bf16_rows3_streams4` (128, 9): the streams-4 binding. The hc8 up
  rows entry (`ew_hyper_up_hc8_rows`) is the all-stream-counts dispatcher (its
  eight-stream five-row instantiation sets the register count), so it runs at
  fewer blocks a SM.

**Prediction.** In the k=4 `INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1` probe
(one recorded 5-row verify forward, 97 launches a family, same recorded index
in both arms):

* `ew_hyper_down_hc8_rows` (n=97) is **slower** than `ew_hyper_down_bf16_rows5`
  at rows 5 despite reading 3.48 MB against 6.55 MB — the activation re-read
  dominates at 5 rows;
* `ew_hyper_up_hc8_rows` (n=97) is slower than `ew_hyper_up_bf16_rows_streams4`
  at rows 5;
* the `hyper_read` family total under `down` is **>= +1.0 ms** over ctl, and
  the two kernels carry **>= 60 %** of the wall's verify delta.

If instead a different family carries the delta (qsa/gdn/routed), the fix
belongs elsewhere and this note is the record of where it actually was.

## 3. Success criteria

1. `dd` acceptance / t/s table against `tdown` and `ctl` (above).
2. k=4 attribution from the probe; then a bounded, bit-identical fix to the
   hc8 rows path, measured as a paired k=4 verify wall (3 interleaved pairs,
   4 ranks) before (session 1) and after (session 2).
3. Recommendation on the flip with the full gates if `dd` recovers A and
   structured to >= ctl.
