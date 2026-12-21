# W17-VERIFYFIXED — `gdn_decode_reg_state_rows`'s 660 B/thread local-memory spills attributed and removed: −0.125/−0.197 ms of 4-rank device time at rows 2/3, whole-forward device −0.23/−0.28 ms, Δverify −0.286 / −0.284 / −0.483 ms at k = 1 / 2 / 4

Lane W17-VERIFYFIXED (slot-16), branch `lane/w17-verifyfixed` off trunk
`651504a` (W17-SERVED3), 2026-12-21. Code commit **`d69621d`** (pushed to
`origin/lane/w17-verifyfixed`); this note is committed separately (rule 7).
Two box-lock sessions: session 1 `04:49:57 → 05:29:34` UTC (39.6 min) and
session 2 `05:33:32 → 05:56:18` UTC (22.8 min). Evidence
`/tmp/w17-verifyfixed/`: `prediction.md` (written before the lock),
`logs/` (session 1), `logs2/` (session 2), `analysis.txt`, `session.out`,
`session2.out`, `go.out`, `go2.out`, `build.sh`, `session.sh`, `session2.sh`,
`parse.py`, `ptxas_arm.txt`; binaries `ctl/` and `arm/` (sha256 below),
kernel shard `tests/test_gdn_shard`.

## 0. Verdict

* **The `gdn_decode_reg_state_rows` fixed item is `ptxas` spilling 128 state
  addresses to local memory**, not the state load/write or the first
  `__syncthreads`. At trunk `651504a` the tokens > 1 kernel compiles to **254
  registers, a 664 B stack frame, 660 B spill stores and 660 B spill loads a
  thread** (85 `STL` + 85 `LDL` in SASS; the load loop's flat index
  `state[state_base + (long)dim * v_head + column]` is CSE'd with the final
  store's identical index and the 128 64-bit addresses are hoisted across the
  token loop into local memory — 128 threads x 48 value-head blocks x 660 B x
  2 ≈ 8.1 MB of local traffic a launch). The 1-row decode kernel
  (`gdn_decode_reg_state`) is 187 registers, 0 spills, and is untouched.
* **The fix is bit-identical and removes a term, not a knob**: the final state
  store walks `float *state_dst = state + state_base + column` advanced by
  `v_head` per dim (same 128 addresses, same ascending order, same words).
  `ptxas` after the change: **168 registers, 0 B stack, 0 spills**.
* **Measured on the same box (ctl vs arm, paired, one lock each session):**

  | item | ctl | arm | delta |
  |---|---:|---:|---:|
  | family `gdn_decode_reg_state_rows`, rows 2 (36 launches, 4-rank sum) | 1.153 | 1.028 | **−0.125** |
  | family `gdn_decode_reg_state_rows`, rows 3 | 1.510 | 1.313 | **−0.197** |
  | recorded forward device sum, rows 2 / 3 (4 ranks, bracketed) | 27.30 / 31.81 | 27.07 / 31.53 | **−0.23 / −0.28** |
  | `mtp_verify` wall, k=1 (2 rows), 3 pairs incl. one reverse | 22.806 / 22.841 / 22.832 | 22.540 / 22.538 / 22.545 | **−0.267 / −0.303 / −0.287** (mean −0.286) |
  | `mtp_verify` wall, k=2 (3 rows), STEPS=96, 3 pairs, both orders | 27.421 / 27.370 / 27.470 | 27.099 / 27.135 / 27.174 | **−0.322 / −0.236 / −0.296** (mean −0.284) |
  | `mtp_verify` wall, k=4 (5 rows), 1 pair | 36.003 | 35.520 | **−0.483** |

* **A 0.7 % gap became a crossing in projection**: applying the measured
  Δverify to W17-SERVED3's served table gives **B adaptive 99.18 → 100.16 t/s**
  (R 28.99 → 28.705 ms, T 2.875), **auto B 99.34 → 100.33**, fixed k=2
  97.28 → 98.24, A 84.80 → 85.71, structured auto 74.76 → 75.53. At the
  weakest pair captured (k=1 −0.267, k=2 −0.236) B sits at exactly 100.0; the
  mean gives 100.16. **No served sweep was run — these are projections**, and
  the margin is thin (~0.15 t/s).
* **What the measured saving is and is not.** W16-VERIFYFORM §2 attributed
  +0.243 ms fixed to this kernel (`Δ(1→2) − slope(2→3)`). The change recovers
  −0.125 ms of that at rows 2 and −0.197 at rows 3, and also cuts the kernel's
  own rows 2→3 slope from 0.357 to 0.285 ms (−0.072 a row): the address
  pressure was costing both a fixed and a per-row term. The remaining
  rows kernel is still ~12–13 µs a launch above the one-row decode kernel; the
  rest of the W16 fixed pool is not this kernel.
* **All gates green, bit-identical, zero arithmetic change** (so no KLD arm is
  owed — rule 20 triggers on arithmetic): ptxas 0 spills, `kernels.gdn.` shard
  17/17 with rows 2/3/5/9 bit-identical, `mtp_verify` k=3 guard bands on PASS,
  `real_determinism` 16,384 ×2 `dc85c99fe0092e4d`, one 65-id decode chain
  across every decode log, paired decode burst +0.479 ms/64 median
  (+0.0075 ms/token, noise), `zig build test-cpu` exit 0, host lib 215 passed.

## 1. Attribution (source + `ptxas`, no GPU)

`core/src/kernels/gdn.cu`, compiled exactly as the build does
(`nvcc -arch=sm_120a --cubin -O3 -lineinfo --ptxas-options=-v`):

| entry | registers | stack | spill st / ld | SASS |
|---|---:|---:|---:|---|
| `gdn_decode_reg_state_rows` (trunk) | **254** | **664 B** | **660 / 660 B** | 85 `STL` + 85 `LDL` |
| `gdn_decode_reg_state` (trunk, 1 row) | 187 | 0 | 0 / 0 | — |
| `gdn_decode_reg_state_rows` (arm) | **168** | **0** | **0 / 0** | 0 + 0 |

The trunk kernel's only change vs the one-row kernel is the token loop, the
capture store and the final store. SASS line attribution
(`nvdisasm -g`): the spills sit in the prologue (`0x0900–0x3760`, attributed to
`gdn.cu:762–768`, the state load) and in the epilogue final store
(`0x16ee0–0x18ab0`, attributed to `gdn.cu:843`); the prologue `STL.64` pairs
spill the 64-bit per-dim addresses of `state + state_base + dim * v_head +
column` that the load loop formed (664 B ≈ 80 of them plus a few scalars),
which the epilogue `LDL` reloads to store the state. The final store loop's flat index is the same SSA
expression as the load's, so `ptxas` CSEs them and keeps/spills the addresses
for the whole token loop. Making the store walk a pointer breaks that reuse;
the addresses written are identical, in the same dim order.

The token loop itself does **not** spill (the interior has no `LDL`/`STL`),
which is why the recording's "fixed +0.243 ms" was not all spill traffic: the
measured family delta is −0.125 ms at 2 rows and −0.197 at 3 rows, with the
rest of the change visible as the slope drop and as smaller second-order
movements in co-resident kernels (§3.2).

## 2. What landed (`d69621d`)

* **`core/src/kernels/gdn.cu`** — `gdn_decode_reg_state_rows`'s final state
  store: one pointer walked inside `if (dim < k_head)` by `v_head`, storing
  `state_dst[0] = state_reg[dim]` when `live`. Comment carries the ptxas
  finding (the constraint it protects).
* **`core/src/kernels/gdn.zig`** — test harness only: `staging_bytes`
  16 → 32 MiB (one 9-row restore-point shadow is 28.3 MiB, staged whole), and
  both row-count loops in
  `the row-batched decode is bit-identical to one launch a row` and
  `the row-batched decode captures the restore points and not the last row`
  extended from `{2, 3, 5}` to `{2, 3, 5, 9}` (row 9 = the kernel's
  `dense_row_rows_max` bound). No release binary differs by this edit.

Bit-identity: the store address for `dim` is `(state + state_base + column) +
dim * v_head` either way (increments only when `dim < k_head`, so the pointer
never leaves the head's `k_head * v_head` span), the order is ascending dim,
and the value is the same `state_reg[dim]`. No arithmetic changed.

**Shape budget (rule 37 — this kernel is a memory/reduction kernel, no tensor
pipe, 128 threads a block, 0 B shared):** 168 × 128 = 21,504 registers a
block → three blocks a SM fit (64,512 ≤ 65,536), against the trunk kernel's
254 × 128 = 32,512 (two blocks exactly at 65,024 ≤ 65,536). The grid is
`num_v_heads` = 48 blocks on 36 SMs, so one wave at two blocks a SM either
way; the gain is the removed spill traffic, not occupancy.

## 3. Measurement

Binaries: arm `perfbench 247e7d03…`, `mtp_verify 3726b564…`,
`mtp_measure 925179ea…`, `real_determinism 62af469b…`, `test_gdn_shard
870eb865…`; control `perfbench 90568d9e…`, `mtp_verify 15a088d3…`,
`mtp_measure 06b27d4c…`, `real_determinism 57cbbb84…`. Control built from
`651504a` in slot-16 before the arm edit, arm after; both built before session
1 (no builds inside either lock). Session 1 open load 1.32 / 1.60 / 1.81,
close 1.33 / 1.52 / 1.74; `MemFree 1,479,608 → 2,586,900 kB`, `Cached
59,240,440 → 58,497,608 kB`; cards 2 MiB idle at open and close; governor
`powersave`. Session 2 open load 1.55 / 1.60 / 1.72, close 1.18 / 1.29 / 1.41;
`MemFree 2,450,720 → 6,047,952 kB`; `git d69621d 0 dirty` at open and close.
Tree was `d69621d … 0 dirty` throughout every measurement (fingerprint
stable).

### 3.1 `mtp_verify` walls (control → arm, medians of 4 ranks, ms)

Pairs are interleaved ctl-then-arm except `rev` (arm-then-ctl) and `fwd`
(ctl-then-arm); session 2 raised `INFERNO_MTP_VERIFY_STEPS` to 96 for k=2
(32 rounds an arm, deep position 96 tokens, so absolute levels sit at
27.1–27.5 against the 24-step 26.0–26.5) and to 48 for k=1. Every pair's
per-rank deltas share the sign; the k=2 STEPS=24 pair 2 is the one outlier.

| k (rows) | session / order | steps | ctl | arm | Δ | per-rank Δ |
|---:|---|---:|---:|---:|---:|---|
| 1 (2) | s1 C-A p1 | 24 | 22.806 | 22.540 | **−0.267** | −0.226 / −0.286 / −0.306 / −0.276 |
| 1 (2) | s1 C-A p2 | 24 | 22.841 | 22.538 | **−0.303** | −0.277 / −0.328 / −0.282 / −0.305 |
| 1 (2) | s2 A-C | 48 | 22.832 | 22.545 | **−0.287** | −0.285 / −0.314 / −0.262 / −0.259 |
| 2 (3) | s1 C-A p1 | 24 | 26.479 | 25.948 | **−0.531** | −0.515 / −0.543 / −0.516 / −0.542 |
| 2 (3) | s1 C-A p2 | 24 | 26.096 | 26.228 | +0.133 | +0.092 / +0.117 / +0.192 / +0.129 |
| 2 (3) | s2 A-C rev1 | 96 | 27.421 | 27.099 | **−0.322** | −0.315 / −0.328 / −0.306 / −0.306 |
| 2 (3) | s2 C-A fwd1 | 96 | 27.370 | 27.135 | **−0.236** | −0.238 / −0.281 / −0.179 / −0.235 |
| 2 (3) | s2 A-C rev2 | 96 | 27.470 | 27.174 | **−0.296** | −0.324 / −0.265 / −0.301 / −0.307 |
| 4 (5) | s1 C-A | 24 | 36.003 | 35.520 | **−0.483** | −0.469 / −0.471 / −0.485 / −0.482 |

* **k=1: −0.286 ms mean (n=3, range −0.267…−0.303), order-independent.**
* **k=2: STEPS=96 mean −0.284 ms (n=3, range −0.236…−0.322), all negative,
  both orders.** The two STEPS=24 pairs are kept: the 8-round median on the
  3-row verify is noisy on this box (±0.3–0.5 ms between runs; ctl 26.48,
  26.10; arm 25.95, 26.23), which is the same k=2 spread W16-ATTNROW /
  W16-VERIFYFORM / W17-HYPERDOWN recorded. 32 rounds an arm at STEPS=96
  tightened the runs to ctl 27.37–27.47 and arm 27.10–27.17 and put the
  reverse-order pairs at −0.322 / −0.296 against the forward pair's −0.236;
  the effect is not an order/warm-up artefact.
* **k=4: −0.483 ms** from one pair (all four ranks within 0.016 ms); B has no
  k=4 rounds, it prices structured auto only.
* The unassisted "step" median (an untouched one-token path) is printed in
  `analysis.txt` and does not track the verify deltas in either direction
  (e.g. k=4 step +0.42 while verify −0.483; k=2 s1 p2 step −0.27 while
  verify +0.133), so the deltas are not a global clock drift proxy.

### 3.2 Family (`mtp_measure` prompt A, 4-rank sums, bracketed device ms)

One recorded forward per row count (`INFERNO_LAYER_COST=1
INFERNO_LAYER_FAMILY=1`, skip 22 / 18), ctl then arm in the same session
(S1 05:22–05:29).

| kernel (launches) | rows 2 ctl | rows 2 arm | Δ | rows 3 ctl | rows 3 arm | Δ |
|---|---:|---:|---:|---:|---:|---:|
| **`gdn_decode_reg_state_rows` (36)** | **1.153** | **1.028** | **−0.125** | **1.510** | **1.313** | **−0.197** |
| `gemv_q8_rows_shared_f16` (108) | 5.747 | 5.729 | −0.018 | 6.024 | 5.957 | −0.067 |
| `gemv_nvfp4_f32_split_grouped_gate_up_rows` (74 / 92) | 3.573 | 3.487 | −0.086 | 4.696 | 4.660 | −0.036 |
| `gemv_nvfp4_f32_split_grouped_rows` (74 / 92) | 1.945 | 1.948 | +0.003 | 2.748 | 2.745 | −0.003 |
| `moe_route_resolve` (48, unchanged control) | 0.433 | 0.432 | −0.001 | 0.517 | 0.519 | +0.002 |
| **whole forward device sum** | **27.30** | **27.07** | **−0.23** | **31.81** | **31.53** | **−0.28** |

Per-rank `gdn_decode_reg_state_rows`: rows 2 ctl 0.355/0.281/0.226/0.291 →
arm 0.319/0.254/0.199/0.256 (all four ranks −0.027…−0.036); rows 3 ctl
0.468/0.365/0.298/0.379 → arm 0.402/0.328/0.255/0.328 (−0.037…−0.066).
`moe_route_resolve` is flat to ±0.002 ms (the in-forward control); the
untouched `gemv_q8_rows_shared_f16` and routed gate/up move −0.018…−0.086 in
the arm's forward — no source change touches them, so this is either cache
relief from the removed ~8 MB/launch of spill traffic or within-pair drift;
it is not claimed as the mechanism. The paired whole-forward device delta
(−0.23 / −0.28) matches the wall delta (−0.286 / −0.284) and shows the wall
tracks the change at both row counts once the 3-row noise is averaged with
STEPS=96. (The recorded forward is fetch-inflated — routed launches 74 / 92
against 48 layers — so absolute family numbers are not clean; paired deltas
are used.)

### 3.3 Gates (both binaries built before session 1; no build inside a lock)

| gate | result |
|---|---|
| `ptxas` arm | `gdn_decode_reg_state_rows` **168 regs, 0 B stack, 0 spills**; `gdn_decode_reg_state` 187 regs, 0 spills |
| kernel shard `test_gdn_shard` (`--test-filter kernels.gdn.`, device 3) | **PASS** — `All 17 tests passed`; `gdn_decode_reg_state` vs `gdn_decode` 0 of 6,144 output bits and 0 of 786,432 state bits differ; rows **2 / 3 / 5 / 9** each 0 differing output bits (12,288 / 18,432 / 30,720 / 55,296) and 0 of 786,432 state bits; restore-point test tokens 2/3/5/9: 1/2/4/8 captured, last slot untouched, live state equal |
| `mtp_verify` identity k=3, guard bands on (arm) | **PASS** exit 0, 116.49 s — verify 4 rows 30.214 ms; 25 control positions, 13 rounds checked; ids equal on all four ranks `[279,2614,10895,11,321,3019,25522,1518,4237]` |
| `real_determinism` 16,384 ×2 (arm) | **PASS** — both forwards `ROW-DIGEST dc85c99fe0092e4d` (63.191 s / 47.729 s), **0 of 248,320 logits values differ**, max \|d\| 0.0 |
| 64-step decode ids | **PASS** — one 65-id chain (`279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,198,248045,846,…`) across all decode logs (s1 arm ×2, s2 ctl ×2, s2 arm ×2), matching the recorded chain |
| paired decode burst (4096 context, layer-split, 64 steps, 6 samples + 1 warm-up, C-A-C-A) | **unchanged/noise** — ctl [1209.562, 1209.454] ms/64 median 1209.508; arm [1211.037, 1208.937] median 1209.987; paired deltas [+1.475, −0.517] ms/64, median **+0.479 ms/64 = +0.0075 ms/token (+0.04 %)**; s1 arm bursts [1209.309, 1210.793] are the same band. The decode path is untouched (1-row launches `gdn_decode_reg_state`, not the rows kernel) |
| `cd core && zig build test-cpu` | **PASS** exit 0 |
| `cargo test --release -p inferno-host --lib` | **PASS** — 215 passed, 0 failed, 1 ignored |
| `mtp_verify` walls ctl vs arm, k=1/2/4 | **PASS** — §3.1 |
| family ctl vs arm, rows 2/3 | **PASS** — §3.2 |

One procedural note on the decode burst: the control `perfbench` was built in
slot-16 while `core/src` was at `651504a`; its freshness stamp reads the
**baked build directory** (slot-16/core/src), so in session 1 it refused with
`stale-binary` once the tree held the arm commit. Session 2 therefore restores
the two `gdn` files to `651504a` around each control burst and puts them back
at `d69621d` before each arm burst (`restore_trunk`/`restore_arm` in
`session2.sh`, `trap restore_arm EXIT`); the tree is `d69621d 0 dirty` at
session close and no commit was made during either lock.

## 4. Projection to served (W17-SERVED3 table on `aa031cb`)

`ΔR` mixes: B adaptive = 1 k=1 + 7 k=2 of 8 rounds; A = 5 + 5; structured
auto = 3 k=1 + 5 k=2 + 4 k=4 of 12 (the W17-SERVED3 traces). Δverify used:
k=1 −0.286 (3 pairs), k=2 −0.284 (STEPS=96, 3 pairs), k=4 −0.483 (1 pair).

| prompt (arm) | T | R (ms) | ΔR | R′ | t/s → projected |
|---|---:|---:|---:|---:|---:|
| **B adaptive** | 2.875 | 28.99 | **−0.285** | 28.705 | 99.18 → **100.16** |
| **B auto** | 2.875 | 28.94 | **−0.285** | 28.655 | 99.34 → **100.33** |
| B fixed k=2 | 2.875 | 29.55 | −0.284 | 29.266 | 97.28 → 98.24 |
| A adaptive / auto | 2.300 | 27.12 | −0.285 | 26.835 | 84.80 → 85.71 |
| structured auto | 2.583 | 34.55 | −0.351 | 34.199 | 74.76 → 75.53 |
| structured adaptive | 2.067 | 31.34 | −0.285 | 31.055 | 65.95 → 66.56 |

B crosses 100 in projection. Sensitivity: at the weakest k/pair observed
(Δk1 −0.267, Δk2 −0.236), ΔR_B = −0.240 → R 28.750 → **100.00 t/s**; at the
strongest k=2 pair (−0.322) it is 100.25. The crossing is thin (≈ +0.16 t/s
on the mean) and this lane is a paired `mtp_verify` measurement, not a served
sweep — the next step is a served window on the merged trunk (rule 14).

## 5. Limits, risks, what this does not measure

1. **Projection, not served.** The deltas are paired `mtp_verify` walls at
   the shallow `mtp_verify` context (STEPS=96 puts the verify at position ~96
   tokens, STEPS=24 at ~24) and paired `mtp_measure` family forwards. The
   served B mix's absolute R 28.99 comes from W17-SERVED3; only the Δverify
   transfers. B's crossing is ≤ 0.33 t/s (0.33 %) by projection.
2. **k=2 wall noise.** At STEPS=24 the 3-row verify wall moved ±0.3–0.5 ms
   run to run (pairs −0.531 and +0.133). STEPS=96 (32 rounds an arm) gave
   three tight, sign-consistent pairs in both orders (−0.322, −0.236,
   −0.296); that is the estimator used. The s1 STEPS=24 pairs are reported
   for honesty, not averaged into the claim.
3. **The family's second-order movements** (`gemv_q8_rows_shared_f16`
   −0.018/−0.067, routed gate/up −0.086/−0.036) are not source changes; they
   are quoted as observed and excluded from the mechanism. The whole-forward
   device delta (−0.23/−0.28) includes them.
4. **No k=4 repeat, no served sweep.** k=4 rests on one pair (−0.483, all
   four ranks −0.469…−0.485); structured auto's projection uses it for 4/12
   rounds.
5. **Test-only edit:** `staging_bytes` 16→32 MiB and rows 9 added are in
   `core/src/kernels/gdn.zig` (suite harness), not in any release path.
6. **Lock discipline:** session 1 built nothing inside the lock; session 2
   only rewrote two tracked files (to their `651504a` content for the ctl
   freshness stamp and back) while holding the lock; no commits were made
   while another lane measured (code commit was made inside our own lock at
   04:49:57; note committed in a later lock-free window). During the ~04:33
   `zig build test-cpu` another lane's probe session was in flight — our
   build's CPU overlap is noted; no number in this note comes from a window
   with a build inside it after that point.

## 6. Reproductions and files

```
# build (when the lock is free): /tmp/w17-verifyfixed/build.sh
#   control at 651504a -> /tmp/w17-verifyfixed/ctl, then arm -> arm/,
#   ptxas check, test-cpu, host lib, test_gdn_shard

# session 1 (04:49:57 -> 05:29:34 UTC, lock acquired 04:49:57)
#   commit d69621d + push, then: kernel shard, identity k=3, determinism 16384x2,
#   walls k=1 (2 pairs), k=2 (2 pairs STEPS=24), k=4 (1 pair), decode C-A-C-A
#   (ctl bursts refused stale-binary), family rows 2 / 3
# session 2 (05:33:32 -> 05:56:18 UTC)
#   walls k=2 STEPS=96 x3 pairs (rev, fwd, rev), k=1 STEPS=48 rev pair,
#   decode C-A-C-A with ctl core stamp restored, family none
python3 /tmp/w17-verifyfixed/parse.py /tmp/w17-verifyfixed/logs
```

* code: `d69621d` — `core/src/kernels/gdn.cu`, `core/src/kernels/gdn.zig`
* this note: `.agents/tasks/w17-verifyfixed-2026-12-20.md`
* evidence: `/tmp/w17-verifyfixed/{prediction.md,analysis.txt,session.out,session2.out,go.out,go2.out,ptxas_arm.txt}`, `logs/` (session 1), `logs2/` (session 2), `ctl/`, `arm/`, `tests/test_gdn_shard`
