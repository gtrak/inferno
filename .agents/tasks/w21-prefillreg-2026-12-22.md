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

## 2. Session 1 — the arm (2026-12-22, one lock hold 14:53:51–15:06:17Z)

Shape is W20-LONGCTX's `ctl65`: four-card layer-split, `INFERNO_CHUNK_TOKENS=16384`,
walk 2,048, split 14/12/10/12, hop 2, `--context 262144`, 65,536-token prompt,
`.agents/perf/ids-16384.txt`, `--samples 6 --warmup 2`. Binary
`slot-20/target/release/perfbench` sha256 `4b1f2fea…9b4cb2` (built 12:09Z from `c11f93c`,
which differs from trunk `08d923a` in no `core/`/`host/`/`server/` source). One variable:
`INFERNO_Q8_SCALES_F16=0` (the 12-17 f32 scale layout) against the default (f16, B-RN).
Logs `/tmp/w21-prefillreg/logs/p1_*.log`, `buff/cache` 58.3 GB → 58.0 GB, load 1.46 → 1.97.

| arm | chunk 2 | chunk 3 | **chunk 4** | stream total |
|---|---:|---:|---:|---:|
| `p1_ctl65_f16` (**default**, control) | 3,601.4 ms | 3,558.7 ms | **3,555.7 ms = 4,608 t/s** | 14,835.7 ms |
| `p1_ctl65_f32` (**`INFERNO_Q8_SCALES_F16=0`**) | 3,606.3 ms | 3,587.7 ms | **3,581.2 ms = 4,575 t/s** | 14,972.5 ms |
| **delta (f32 − f16)** | +0.1 % | +0.8 % | **+0.7 %** | +0.9 % |

Single 16k chunk at a 16k context (W20's `canary16k`, `--scenario forward --context 16384`):

| arm | median | t/s |
|---|---:|---:|
| `p1_canary16k_f16` (**Reported**) | **3,530.2 ms** (p10 3,517.7 / p90 3,536.4) | 4,642 |
| `p1_canary16k_f32` (`=0`) | 3,542.2 ms | 4,625 |

**Control criterion (rule 16) met to 0.1 %:** the default arm reproduces W20's recorded
`ctl65` chunk 4 (3,552.6 ms) at **3,555.7 ms** and its `canary16k` (3,530.2 ms) at
**3,530.2 ms** — the same binary-level behaviour on a different day.

**Void honesty (rule 12):** the `stream` arms both voided on
`load_average.one changed` (the engine's own four rank threads raise the 1-minute EWMA
inside the fingerprint window: 2.280 → 3.490 and 2.030 → 3.180), exactly W20's §7 defect;
the `canary16k` f16 arm is **Reported** and the f32 arm voided (1.320 → 1.970). The
per-chunk and per-sample walls are printed before the fingerprint check, and the arm pair
was taken back to back in one hold. The comparison is not marginal on the void scale: a
void costs a few percent, and the hypothesis under test was a **−16 %** step (3,552 →
2,750). It is the direction that is being read here, and it is read twice (262k carve and
16k carve) and in the same direction both times.

## 3. Ruling: **B-RN is not the cause of the 12-17 → today prefill gap**

f32 scales — the layout the 6,006 t/s row of 12-17 was measured on — make today's chunk 4
**0.7 % slower**, not 23 % faster (3,581.2 against 3,555.7 ms), and the 16k-context
single chunk 0.3 % slower. That is the sign and the size the code audit in §1a predicted:
the f16 layout halves the weight-scale stream in the prefill tile
(`q8_scale_group_row` reads one `uint4` for eight f16 scales, two for eight f32), the
f16 and f32 cubin entries are the same body with identical `REG:72 SHARED:11520 LOCAL:0`
(`cuobjdump -res-usage` on
`core/.zig-cache/o/4bc3d9fe…/gemv`), and there is **no missing f16 prefill entry and no
runtime conversion**: `q8Function(f32, f16)` (`core/src/kernels/gemv.zig:2894`) selects an
`_f16` sibling for all 24 q8 entries, including both prefill tiles
(`gemv_q8_rows_mma32_batched_f16`, `_f32x_f16`, `gemv_q8_rows_mma32_headgroup_batched_f32x_f16`).

The one hazard the audit found in the f16 fast path does not fire on any dense shape the
model prefill runs: `q8_scale_group_row`'s vector branch needs
`blocks_per_row % (16 / sizeof(Scale)) == 0`, i.e. `% 8` for f16 against `% 4` for f32.
Every shipped dense q8 shape is k 2,560 / 6,144 / 10,240 → 80 / 192 / 320 blocks, all
divisible by 8. Only `mlp.shared_expert.down_proj` (k 640 → 20 blocks) takes the scalar
fallback, and the whole `shared` family is 60.05 ms of rank 0's 2,706 ms device time
(W20 §3.1) — an upper bound two orders below the 823 ms gap.

**So the trade question does not arise:** there is no prefill cost to weigh against
decode's −0.558 ms/token. Keeping B-RN is free on prefill and −0.3…−0.9 % *favourable*.

## 4. What the gap is not, and where the attribution now stands

The 12-17 row is not reproduced by reverting the scale layout, and W20 had already ruled
out the prompt (both prompts read 4,330–4,612 t/s today), the clocks, the page cache, the
plan and the flags. Reading the two logs side by side adds one asymmetry that
the earlier census did not name:

| rank 0, chunk 4 (a warm sample) | 12-17 `/tmp/slot15-stream-wall.log` | today `ctl65` |
|---|---:|---:|
| per-rank printout | **absent** (`INFERNO_FETCH_AUDIT` unset) | present |
| route readback (host blocked on the device) | 2,318–2,386 ms | 2,198–2,225 ms |
| `moe lap` (host wall of `moeBlockRouted`) | **2,701–2,791 ms** | **2,429–2,579 ms** |
| chunk wall | 2,729.5 ms | 3,555.7 ms |
| **chunk wall − `moe lap`** | **≈ 25 ms** | **≈ 1,000 ms** |
| copy sites (host barriers per forward) | 368 | 403 |

Today's device families on rank 0 sum to **2,706 ms** (W20 §3.1) of a 3,578 ms chunk —
i.e. roughly **1,000 ms of every chunk is not device work at all** — and the same
per-family table on 12-17 cannot be read because that run printed no rank lines. The
`moe lap` (host-measured, so it includes the readback's drain) is now *smaller* than the
chunk by ~1 s, where on 12-17 it covered 99 % of the chunk: **the regression is outside
the kernels the family table names**, i.e. in host-side time or in the device idle between
launches, not in a device family.

Two candidate mechanisms are named and untested here:

1. **A host-side per-chunk cost added since 12-17.** By the logs, the host waits 2.2 s in
   the route readback (unchanged) and spends ~1.35 s a chunk outside it against ~0.43 s
   on 12-17. Nothing in the q8 layout can produce that.
2. **The CPU governor.** `/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor` reads
   **`powersave`** with most cores at **1.73 GHz** today — the exact condition under which
   W13-ROWCOST/D1ROWS declared this box's walls unquotable (they measured 69.09 ms against
   a recorded 55.75 ms verify wall under it). Prefill is host-fed; a host at 1.73 GHz
   instead of 3.8–4.5 GHz costs exactly this shape of device idle. **Whether the box was
   in `powersave` on 12-17 05:13 is not recoverable from the logs** — this is a hypothesis
   with a cheap test (one `policy`/`governor` check plus a governor-perf arm inside a hold,
   recorded and restored), not a result.

The instrument that separates (1) from (2) is `INFERNO_LAYER_COST=1 INFERNO_LAYER_GAPS=1`
at this shape: the gap census names the seam the idle sits at (a host sync, a transition,
or a group-table copy). Session 2 is written for it
(`/tmp/w21-prefillreg/session2.sh`: family + gap table at chunk 4, f16 and f32) and is
queued on the flock behind W21-ATTNDECCTX's second hold.
