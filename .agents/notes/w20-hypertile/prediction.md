# W20-HYPERTILE pre-run prediction (written before the gate/wall sessions)

Lane W20-HYPERTILE, slot-16, branch `lane/w20-hypertile` off trunk `b7d25ab`
(`5e4281c` + night plan doc + W20-DEBT). 2026-12-21/22.

## What is implemented

Bit-identical (same per-lane accumulation order, same `ew_warp_sum`, same
stream combine — the combine is written `fmaf`, which is the contraction the
shipped `total += ew_sigmoid(total) * normed` compiles to):

1. **Up rows** (`ew_hyper_up_bf16_rows{2,3,5}_streams4`): block's 4 columns x
   4 streams weights staged in shared bf16 through 5 `LDG.128` a thread
   (10,240 B), `4*kRows`-lane parallel epilogue, `__launch_bounds__(128, 9)`,
   56 regs 0 spills.
2. **bf16 down rows** (`ew_hyper_down_bf16_rows{2,3,5}`): grouped 3 weight
   rows a warp, full `#pragma unroll` on the `j` loop, `3*kRows`-lane parallel
   epilogue (was lane-0 serial).
3. **hc8 down rows** (`ew_hyper_down_hc8_rows{2,3,5}`, production shape only):
   36 blocks x 3 warps, cp.async activation double buffer staged once per
   block, raw int8 code tiles + fp16 scale tiles in shared, two-tile weight
   pipeline (unroll-by-2 alternating slots), four bf16 injection rows as slot 2
   of four warps placed one per block (8/44/80/107).

**Not taken — the 97 norm launches (0.186 ms family, 1.92 us/launch).** Examined
and rejected on the arithmetic: a bit-identical sum-of-squares needs the
256-thread `ew_block_sum` tree over `i = tid + 256k` (10 terms a thread), which
a `down` block cannot reproduce without either re-reading `hyper_input` per
block (36 blocks x 120 KB once for scales + once for the dot, and 12 trees per
block) or a grid-wide barrier; the inline-normalised dot adds ~4 arithmetic
ops per (element, row) plus a per-element stream lookup (hidden 2560 is not
tile-aligned), which prices above the 1.92 us launch it would save.  Nothing
in the lane's brief says the fold must ship if it does not survive; this is
the arithmetic it failed on.

## Bench predictions vs realized (16 cold mix matrices, production shape)

| kernel | arm | bench before | bench predicted | bench realized |
|---|---|---:|---|---:|
| `up` rows 2 | `vec<2,9>` | 19.73 us | 16.0-17.0 | 16.59 |
| `up` rows 3 | `vec<3,9>` | 21.74 us | 16.5-18.0 | 17.20 |
| `up` rows 5 | `vec<5,9>` | 30.96 us | 18.0-21.0 | 18.91 |
| `down` bf16 rows 2 | `grouped_u<2>` | 18.19 us | 17.0-17.5 | 17.15 |
| `down` bf16 rows 3 | `grouped_u<3>` | 19.25 us | 17.0-18.0 | 17.49 |
| `down` bf16 rows 5 | `grouped_u<5>` | 21.93 us | 18.5-20.0 | 18.94 |
| `down` hc8 rows 2 | `pipe2<2>` | 14.66 us (inject-free) | 13.5-14.5 | 14.39 |
| `down` hc8 rows 3 | `pipe2<3>` | 19.95 us (inject-free) | 15.0-17.0 | 15.99 |
| `down` hc8 rows 5 | `pipe2<5>` | 26.57 us (inject-free) | 16.0-18.0 | 16.03 |

All bench arms word-for-word equal to the shipped row entry they replace
(`DIFFER` count 0; the first `up` build was 1 ulp off on 3,312/7,680 words
until the combine was written `fmaf`, the contraction the shipped expression
compiles to).

## In-situ predictions (written before the gate sessions)

* Kernel bit-identity shard: PASS; new hc8 rows test PASS for rows 2/3/5 with
  and without injection.
* `mtp_verify` identity k=3 guard bands on: PASS, ids unchanged.
* `real_determinism` 16,384 x2: both `ROW-DIGEST dc85c99fe0092e4d`, 0 of
  248,320 logits differ (the 16,384 forward is prefill; decode-form kernels
  are not in it).  64-step decode ids: one 65-id chain, same prefix.
* Paired `mtp_verify` walls (delta verify = arm - ctl, 4-rank medians):
  * k=2 (rows 3): predicted **-0.45 .. -0.65 ms** (up ~-0.37, bf16 down
    ~-0.17; bench delta 4.54 + 1.76 = 6.3 us x 97 = -0.61 ms, in-situ usually
    0.7-1.0x of bench).
  * k=1 (rows 2): predicted **-0.25 .. -0.45 ms**.
  * k=4 (rows 5): predicted **-1.2 .. -2.0 ms** (bench delta 12.05 + 2.99 =
    15.0 us x 97 = -1.46 ms).
  * With `INFERNO_HYPER_HC8=down` (hc8 down, bf16 up): k=2 **-0.6 .. -0.8 ms**,
    k=4 **-2.2 .. -3.5 ms** (hc8 down rows 5 bench 26.57 -> ~16.5).
* Paired decode burst: unchanged (+-0.02 ms/token; the 1-row kernels are not
  touched).
* Projected served B (baseline 105.0 t/s / R 28.53 ms from W17-SERVED4 +
  W18/W19 stack; B's adaptive mix is roughly 6 k=1 + 42 k=2 verify rounds per
  48 rounds, verify share ~0.875): `dR = 0.125*dk1 + 0.875*dk2` = 0.125*(-0.35)
  + 0.875*(-0.55) = -0.52 ms/round -> R 28.01 -> **B ~106.9 t/s** (+1.8-2.0),
  below the night plan's +2.5-3.5 target (which priced the whole ~1.3 ms
  hyper pool); the remaining pool is the 0.9 ms still inside the kernels
  (up 17.2 vs ~15.5 practical floor, down 17.5 vs ~15.5) plus the 0.186 ms
  norm launch family the analysis above could not fold bit-identically.
* A (adaptive) projected: 0.5*(-0.35) + 0.5*(-0.55) = -0.45 ms/round -> ~+1.5 t/s.
* Structured auto (k 1/2/4 mix 3/5/4 of 12): 0.25*(-0.35) + 0.42*(-0.55) +
  0.33*(-1.6) = -0.87 ms/round -> ~+2 t/s; with hc8 down ~+3.5 t/s.
