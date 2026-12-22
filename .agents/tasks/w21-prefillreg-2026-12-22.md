# W21-PREFILLREG — is `INFERNO_Q8_SCALES_F16` (B-RN) the prefill regression?

Lane W21-PREFILLREG (slot-20), branch `lane/w21-prefillreg` off trunk `08d923a`
(`git fetch . lane/w4a8-4x && git checkout -B lane/w21-prefillreg FETCH_HEAD`).
Binary: `slot-20/target/release/perfbench` (built 12:09Z from `c11f93c`; trunk `08d923a`
differs from it in no `core/`/`host/`/`server/` source file, so **no build is owed for
the arms**). Logs `/tmp/w21-prefillreg/logs/`, scripts `/tmp/w21-prefillreg/`.

## 0. The finding this lane was opened on

W20-LONGCTX §5: the 16,384-token chunk at 16k context inside a 262,144-token reservation
(`ctl65`, ids-16384, 65,536-token prompt, split 14/12/10/12, walk 2,048, hop 2) measures
**chunk 4 = 3,552.6 ms = 4,612 t/s** today against the recorded 2026-12-17 05:13 row
(`/tmp/slot15-stream-wall.log`, 7 samples, median chunk 4 **2,729.5 ms = 6,003 t/s**) —
**−23 %** on the same shape, the same flags, the same plan lines, the same clocks
(sm 2,987.8 vs 2,997.2 MHz, throttle 0x0). W20 ruled out the prompt, the clocks, the page
cache, the plan and the flags; what is left is a kernel or path change between `c74b7a2`
(12-17) and `c11f93c`. The prime suspect by date is the f16 dense-q8 block-scale default
(`INFERNO_Q8_SCALES_F16`, B-RN, **default ON since 12-19 20:30** — after the 6,006 run).

## 1. Prediction, written before the first GPU run (rule 14)

### 1a. What the code says before any measurement

* **Every** q8 launcher picks its entry through `q8Function(f32, f16)`
  (`core/src/kernels/gemv.zig:2894`): under `dense_int8.scalesF16Enabled()` a launch calls
  the `_f16` sibling of the same kernel, else the f32 one. The f16 entry **exists for the
  whole family**, both prefill tiles included —
  `gemv_q8_rows_mma32_batched_f16`, `gemv_q8_rows_mma32_batched_f32x_f16` and
  `gemv_q8_rows_mma32_headgroup_batched_f32x_f16` (`gemv.cu:6242/6273/6320`), plus the
  `mma_staged` pair. **There is no missing f16 prefill entry and no fallback path**: the two
  are one template body (`q8_mma_batch_tile<Out, Scale>`) instantiated twice, same
  `__launch_bounds__(q8_mma_threads, 7)`, same fragments, same int32 per-block accumulator,
  same fold order.
* The only difference the template makes is the scale read
  (`q8_scale_group_row`, `gemv.cu:5989`): **one** 16 B `uint4` word carries all eight f16
  scales a group needs, against **two** for the f32 row. The f16 layout is therefore *half*
  the scale traffic at kernel level as well as 5.56 % fewer bytes resident — it should be
  equal or **faster**, never slower.
* One hazard in that read, found by reading the guard: the vector path needs
  `scale_columns % (16 / sizeof(Scale)) == 0` and a 16 B-aligned `source + first`, i.e.
  **`blocks_per_row % 8 == 0` for f16 against `% 4 == 0` for f32**, where
  `blocks_per_row = k / 32`. A dense shape with `k ≡ 128 (mod 256)` would take the vector
  fetch under f32 and the scalar fallback (eight `__half` loads a group) under f16. Every
  shipped dense q8 shape is k 2,560 / 5,120 / 10,240 → 80 / 160 / 320 blocks, all divisible
  by 8, so the hazard should **not** fire on the real model. It is checked anyway
  (attribution step 2), because it is the one way the f16 layout could lose a fast path.
* The activation plane (`plane_scale`) is f32 in **both** layouts — `Q8_1` is per-32 f32 —
  so the prefill quantiser's 16,384 rows a chunk are unchanged.

### 1b. The prediction

| arm | predicted chunk 4 | predicted whole stream |
|---|---|---|
| `ctl65` default (**f16** scales, control) | 3,400–3,700 ms (reproduces 3,552.6 within 4 %) | ~14,400–15,200 ms |
| `ctl65` `INFERNO_Q8_SCALES_F16=0` (**f32** scales, the arm) | **3,400–3,700 ms, within ±4 % of the control**; if anything *slower* | ~14,400–15,200 ms |

**Stated as a falsifiable criterion:** *"B-RN is the cause"* means the f32 arm lands
**≤ 3,000 ms** (≥ 12 % below the control, on the way to the recorded 2,729.5 ms). The
prediction is that it does **not**: the f16 scales are equal or cheaper on the prefill
tile, so the 23 % gap is **not** B-RN and the attribution moves to the other lanes that
landed between `c74b7a2` and today.

**Control criterion (rule 16):** the default arm must reproduce W20's recorded 3,552.6 ms
chunk 4 within this engine's spread (~4 %). If it does not, the box moved and the arm is
not comparable — the hold is re-read against `load_average` before any conclusion.

**Void guard:** every arm prints `load=` before and after, and the harness's own
`outcome=` line is quoted as-is; a row that voids on `load_average` is reported as void and
used for direction only (rule 12).
