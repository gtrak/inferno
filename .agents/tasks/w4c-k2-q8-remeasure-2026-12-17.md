# W4-C — the K2 Q8 swings re-measured on today's tree: both re-refuted, and why

Lane slot-17, 2026-12-17, tree `e99d16b` (main HEAD, decode **22.147 ms/token = 45.15 t/s**).
Scope: re-test K2's two banked Q8 arms — the f32-activation family on the decode split's grid,
and the BF16-activation unit loop unrolled 2x — which K2 landed and reverted after a paired
wall A/B, and reverted *on a reading of the gain that was later withdrawn*
(`w2e-post-readback-host-gap-2026-12-17.md`: the 0.85 ms "exposed host gap" is 7 us/layer and
the host is 100+ us ahead per layer). K2's own next step was to re-measure them after that.

**No kernel change is committed: both arms are re-refuted, now on the in-situ evidence rather
than on the host-gap hypothesis.** The instrument gained one shape (`q8_rows head`), and the
lane's durable finding is a property of the bench, not of the kernels (§2).

## 0. Headline

| arm | isolated bench predicts | measured **in situ** (rank 0, 14 layers) | paired decode wall | verdict |
|---|---:|---:|---:|---|
| **A** decode split grid on `gemv_q8_pair_f32x` + `gemv_q8_rows_f32x` | −0.14 ms/token | **−0.014 ms a forward = −0.048 ms/token** | **−0.26 ms/burst = −0.004 ms/token** | re-refuted |
| **B** `gemv_q8_block` unit loop unrolled 2x | −0.31 ms/token | **+0.016 ms a forward = +0.055 ms/token** | +8.4 ms/burst = +0.13 ms/token | re-refuted, no gain |
| **B2** B + `__launch_bounds__(256, 6)` | −0.31 ms/token | +0.010 ms a forward = +0.033 ms/token | +9.0 ms/burst = +0.14 ms/token | re-refuted, no gain |

**The box drifted ≈ +0.7 % across this lane's session** and it bounds the wall column: the same
control tree read 1,413.418 ms at 19:15 and **1,422.798 ms at 20:17** (§1.3). The arms' wall
deltas are of that size, so the wall can say "arm A is flat" and "arm B and B2 show no gain",
and **the decision rests on the in-situ audit**, which is unambiguous and independent of the
drift: the two families together go 0.542 -> 0.528 ms under arm A (−2.6 %) and the GDN family
1.8508 -> 1.8671 / 1.8606 ms under B / B2 (+0.9 % / +0.5 %). Nothing clears 0.05 ms/token.

**The finding that outlives the arms:** the isolated bench's arm kernels are **not** the tree's
kernels. The bench's own copy of the unrolled loop reads the `out_proj` shape at **41.5 us**
while the tree's landed spelling of exactly that loop reads it at **46.8 us**, on the same grid,
the same buffers and the same register count (§2). Every price K2 put on these arms came from
the instrument's copy, and no arm of this family has ever reproduced its isolated number in
place.

## 1. The arms, measured three ways

Every number below is from the whole-box lock on an idle box (load 1.4, `buff/cache` 56 GB, sm
clock 3,015 MHz, 0 cold fetches/token on the timed samples), same binary pair for the A/B,
control = `e99d16b`.

### 1.1 Isolated: `tools/bench/gemv_q8_decode_shapes.cu 30` (reproduces K2 §1 to within 1 %)

| shape | shipped | split | unroll2 | best |
|---|---:|---:|---:|---|
| `in_proj_qkv` 10,240x2,560 | 65.5 | 66.8 | 65.8 | shipped |
| `in_proj_z` 6,144x2,560 | 40.7 | 40.8 | **39.4** | unroll2 −3.2 % |
| `out_proj` 2,560x6,144 | 45.6 | 46.0 | **41.5** | unroll2 −9.0 % |
| `q8_pair shared g/u` 2x640x2,560 | 12.7 | **11.1** | 13.6 | split −12.6 % |
| `q8_pair attn k/v` 2x512x2,560 | 11.4 | **9.1** (staged 9.0) | 11.6 | split −20 % |
| `q8_rows_f32x shared down` 2,560x640 | 5.8 | **5.3** | 5.9 | split −8.6 % |
| `q8_rows_f32x attn o_proj` 2,560x6,144 | 47.0 | **46.0** | 47.6 | split −2.1 % |
| `q8_qsplit q_proj` 12,288x2,560 | 79.4 | — | — | shipped (94 % of ceiling) |
| **`q8_rows head` 248,320x2,560 (new)** | **1,555.7** | 1,548.5 | **1,526.1** | unroll2 −1.9 % |

Priced over the token with the in-situ launch counts (36/36/36 GDN + 48/12 shared-pair +
48/12 f32x-rows), the two arms are **−0.14** (A) and **−0.19** (B, without the head's −0.018)
ms/token of *isolated* device time — the numbers that justified the re-test.

### 1.2 In situ: the steady kernel audit (`INFERNO_KERNEL_AUDIT=1 _TOKENS=1 _SKIP=300`), rank 0, 14 layers

| family | control `e99d16b` | arm A (split grid) | arm B (unroll2) | arm B2 (+6 blocks/SM) |
|---|---:|---:|---:|---:|
| `gemv_q8_rows` grid 320 (`in_proj_qkv`, n=11) | 72.0 us | — | 70.8 | 72.9 |
| `gemv_q8_rows` grid 80 (`out_proj`, n=11) | 51.3 | — | 50.6 | 50.9 |
| `gemv_q8_rows` grid 192 (`in_proj_z`, n=11) | 44.9 | — | **48.4** | 45.3 |
| `gemv_q8_rows` family total (33 launches) | **1.8508 ms** | 1.8513 | 1.8671 | 1.8606 |
| `gemv_q8_pair_f32x` (17) | 16.7 / 13.4 us | 16.5 / 13.3 | — | — |
| `gemv_q8_pair_f32x` family total | 0.274 ms | 0.2715 | — | — |
| `gemv_q8_rows_f32x` (17) | 15.7 us = 0.268 ms | **15.1 us = 0.256 ms** | 15.4 = 0.262 | 16.7 = 0.285 |
| **the two families together** | **0.542 ms** | **0.528 ms** | — | — |

Arm A's grid is live in situ — the audit prints `gemv_q8_pair_f32x grid 80x2x1 block 64x1x1`
and `gemv_q8_rows_f32x grid 320x1x1 block 64x1x1` — and it buys **2.3 %** of the pair launch and
**3.8 %** of the rows launch, against 12.6 % and 2.1 % isolated. The grid change is real and
almost entirely absorbed: `n / 8` blocks instead of `n / 32` buys 0.2 us a launch on a shape
that is not block-starved in the step.

### 1.3 The wall: paired, interleaved, one binary pair

`--scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1`,
whole-box lock, alternating control/swing; the control binary runs under
`INFERNO_ALLOW_STALE=1` (its stamp is `e99d16b`'s, which the guard refuses once the tree has a
swing in it).

| series | control burst medians (ms) | swing burst medians (ms) | Δ |
|---|---|---|---:|
| arm A, paired ×2 | 1,413.353 / 1,423.298 (p90 1,448) | 1,413.086 / 1,412.763 | −0.26 / −10.5 |
| arm A, interleaved, single runs | 1,413.418 (p10 1,412.5 / p90 1,426.2) | 1,413.157 / 1,414.622 / 1,410.680 | −0.26 (median) |
| arm B, paired ×3 (2 controls; one control run produced no burst line and is excluded) | 1,417.118 / 1,412.746 | 1,422.995 / 1,422.823 / 1,421.715 (p10 1,421.1 / 1,420.3 / 1,418.9) | +8.4 |
| arm B2 | (see below) | 1,422.323 (p10 1,418.7 / p90 1,464.8) | ~0 |
| **control again, on the reverted tree, 20:17** | **1,422.798** (p10 1,418.1 / p90 1,436.1) | — | — |

The last row is the load-bearing one for the wall column. The same tree that read 1,413.4 ms at
19:15 read **1,422.8 ms at 20:17**, and arm B's three swing medians (1,421.7-1,423.0) and arm
B2's (1,422.3) sit **on** the later control, not above it. The within-series pairs still say
arm B was 8-10 ms above the controls taken minutes earlier (p10 1,418.9-1,421.1 against
1,410.2-1,410.4), and arm A was −0.26 ms against controls taken either side of it — so:

* **arm A is flat**, −0.004 ms/token, consistent with the audit's −0.048 ms/token ceiling and
  with the drift being the only thing that moved the wall while it ran;
* **arm B and B2 show no gain** on the wall (flat to +0.14 ms/token against a ±0.35 ms/token
  drift-plus-spread), and their in-situ device time is **worse** (family +0.9 % / +0.5 %), so
  there is nothing to keep either way. The one in-situ effect that is arithmetic and not noise
  is `in_proj_z`'s 44.9 -> 48.4 us under arm B, which is the wave boundary in §1.4.

### 1.4 What the unroll did to the kernel: registers, and a wave boundary

`ptxas -v` on `gemv_q8_rows` and `gemv_q8_rows_f32`:

| | registers | blocks/SM (65,536 / (regs x 256), 1,536 threads) | 192-block `in_proj_z` |
|---|---:|---:|---|
| control | **37** | **6** (216 slots on 36 SMs) | **one wave** |
| arm B | **44** | **5** (180 slots) | two waves — 44.9 -> 48.4 us in situ |
| arm B2 (`__launch_bounds__(256, 6)`) | 40 (+8 B spill, prologue/epilogue only) | 6 | one wave again (45.3 us) |

The 2,560-row `out_proj` (80 blocks) fits one wave either way and is flat in situ (51.3 ->
50.6), and the 10,240-row `in_proj_qkv` (320 blocks) is two waves either way (72.0 -> 70.8) —
so the unroll's only visible in-situ effect was **losing 0.6 blocks/SM and pushing `in_proj_z`
over a wave boundary**. B2 recovers the wave and lands the family total at +0.5 % — still not a
gain. That is rule 26 in miniature: the change took a resource (registers) that the launch's
wave arithmetic was using.

## 2. The finding: the instrument's arm is not the tree's kernel

Isolated, in one run, same grid 80x1x1, same 256 threads, same cold weight copies:

| `out_proj` 2,560 x 6,144 | us |
|---|---:|
| tree `gemv_q8_rows` (`e99d16b`, 37 regs) | **45.6 - 46.8** |
| tree `gemv_q8_rows` (unroll2 landed, 44 regs) | 46.8 |
| tree `gemv_q8_rows` (unroll2 + 6 blocks/SM, 40 regs) | 46.8 |
| **bench's own `bench_q8_rows_unrolled<2>` (40 regs)** | **41.5** |

The bench's variant and the tree's spelling compile to the same instruction mix (9 `LDG.E.128`,
~50 `FFMA`, 40 registers, no inner-loop spill) and differ by 5.3 us a launch — a gap that
persisted across all three tree spellings and was invisible until the arm was landed. The same
holds for the split grid: 12.6 % isolated against 2.3 % in place.

So for this family **the isolated bench is a screens-out instrument, not a pricing instrument**:
it can say a shape is below the read ceiling (its real value — the head at 97 % of 474.3 GB/s
is a ceiling that cannot be argued with), and it cannot say what an arm is worth on the wall.
Two consequences for whoever picks this family up again:

* price a Q8 arm from the **in-situ audit** (`SKIP=300`, 350 launches, family µs), not from
  `gemv_q8_decode_shapes`;
* land the arm in `gemv.cu` and re-measure it there **before** the wall A/B, because the
  landed spelling is what the 20 revisions of `gemv_q8_block`'s surroundings make of it.

## 3. The head shape, measured for the first time (kept in the bench)

K2 §5 said the unroll "should only be benched after the head shape (`gemv_q8_rows_f32` at
vocab x 2,560) is benched", and it was not: rank 3 owns `lm_head`, and no rank-0 audit sees it.
Added as a case (`q8_rows head (f32 st)`, `Kind::Rows`, 248,320 x 2,560 — `gemv_q8_rows_f32`
shares `gemv_q8_block` with it):

| | us | GB/s | % of the 474.3 read ceiling |
|---|---:|---:|---:|
| tree kernel | **1,555.7** | **459.7** | **96.9 %** |
| bench's unroll2 copy | 1,526.1 | 468.6 | 98.8 % |
| split grid | 1,548.5 | 461.8 | 97.4 % |

**715 MB a token, 1.56 ms, 97 % of the card's read-only ceiling** — the largest single Q8 shape
in the step (more bytes than every GDN shape together) and the one with the least headroom of
any of them: at most 0.03 ms/token is available to any bit-identical change on it. K2's worry
that the unroll would hurt it is refuted (it is flat to −1.9 %), and so is any hope of a win
there.

## 4. What was kept, and what was not

* **Kept**: `tools/bench/gemv_q8_decode_shapes.cu` — the head case, and its shape list.* **Reverted**: arm A (`gemv_q8_row_acc_f32x_at`, the split grids on
  `gemv_q8_pair_f32x` / `gemv_q8_rows_f32x`, the `row_block` argument to `launchQ8`) and arm B
  (`gemv_q8_unit_unroll`, the two `__launch_bounds__`). Both were built, bit-identity-tested
  and measured before the revert; the tree is `e99d16b` plus the bench and this note.
* **The banked set is closed.** K2's summed −0.35 ms/token was isolated device time from the
  instrument's own copies. In place the whole set prices at −0.048 ms/token (arm A) and
  +0.03..0.06 (arm B). The remaining sub-ceiling shapes — `o_proj` 80 %, shared down 69 %,
  shared pair 61 %, k/v pair 55 % — carry at most **0.15 ms/token of device time between them**
  at the read ceiling (their bytes are 175 MB of the family's 3,273 MB), and none of their four
  candidate swings (staged, split, staged+split, unroll2/4) moved a launch by more than 4 % in
  place. That is below what the decode campaign's D1/D2 terms are worth and below this lane's
  0.05 ms/token bar; they are closed for bit-identical work.

## 5. Gates

| gate | result |
|---|---|
| `zig build test-gemm-gemv` on arm A (whole-box lock) | green — includes `the paired int8 f32x gemv is bit-identical to two single-matrix launches` (512/640/200 rows) and `the interleaved-block int8 gemv is bit-identical to one launch per head and half`, which compare the split-grid body against the whole-block one word for word |
| `zig build test-gemm-gemv` on arm B | green — `q8 10240x2560: rows vs oracle rel=4.517e-7 (tiled 4.517e-7)`, `q8 2560x640` likewise, i.e. the unrolled loop is the same arithmetic to the last word |
| `tools/lane-gate.sh` (fast, whole-box lock, on this committed tree) | **passed** |
| prefill digest `0fbd2d6b82aea526` x2 | **not re-run**: no engine source is committed (the tree is `e99d16b` + `tools/bench` + this note), so the digest is `e99d16b`'s by construction |
| 64-step decode ids 0..63 vs control | **not re-run**, same reason; the intermediate trees' arithmetic was bit-identical by the two word-for-word tests above, which is what the digest and the ids would have re-stated |

## 6. Files

* `tools/bench/gemv_q8_decode_shapes.cu` — the `q8_rows head (f32 st)` case (248,320 x 2,560)
  and the shape-list note that rank 3 owns it.
* this note.

## Provenance

| item | command | result |
|---|---|---|
| isolated matrix (control) | `tools/gpu-lock.sh gemv_q8_decode_shapes 30`, 19:12 | K2 §1 reproduced, +head case 1,555.7 us |
| arm A in situ | `INFERNO_KERNEL_AUDIT=1 _TOKENS=1 _SKIP=300 perfbench --scenario decode …` on control and arm A | 0.542 -> 0.528 ms of the two families; `grid 80x2x1 block 64x1x1`, `grid 320x1x1 block 64x1x1` live |
| arm B / B2 in situ | same, on each tree | 1.8508 -> 1.8671 / 1.8606 ms; `ptxas -v` 37 / 44 / 40 registers, 6 / 5 / 6 blocks a SM |
| wall | paired interleaved decode burst, control `e99d16b` under `INFERNO_ALLOW_STALE=1`, whole-box lock | §1.3; drift control 1,413.418 (19:15) -> 1,422.798 (20:17) |
| bit-identity | `zig build test-gemm-gemv` on arm A and on arm B | green both times, the paired/qsplit/rows-vs-oracle word-for-word tests |
| fast gate | `tools/gpu-lock.sh tools/lane-gate.sh` on the committed tree | passed |
