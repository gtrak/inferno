# K2 — decode dense-Q8 GEMV family: the term, the ceiling, and why the swing does not reach the wall

Lane: slot-16. Base: `a9738de` (K1 + R1 merged; decode **25.04 ms/token = 39.93 t/s**).
Deliverable of this commit: the instrument (`tools/bench/gemv_q8_decode_shapes.cu`,
`tools/bench/hbm_read_ceiling.cu`) and this note. **No kernel change is committed** —
two swings were built, measured and reverted (§4, §5).

## 0. Headline

| | |
|---|---|
| family (isolated kernel time, 1 token, 48 layers) | **7.99 ms/token = 31.9 % of the step**, 240 launches |
| bytes a token | **3,273.5 MB** |
| achieved average | **409.7 GB/s** = **86.4 %** of this card's read-only ceiling |
| read-only ceiling (`hbm_read_ceiling.cu`) | **474.3 GB/s** (the 427 GB/s in `THEORY.md` is a *copy*, read+write) |
| floor at the ceiling | **6.90 ms/token** -> at most **-1.09 ms/token** is available to any bit-identical change |
| floor at the best shape already achieved (`in_proj_qkv`, 450.4 GB/s) | **7.27 ms/token** -> **-0.72 ms/token** |
| the brief's target (family 1.25x = -1.5 ms/token) | **withdrawn, and why below** |

**Why the target is withdrawn.** 1.25x on 7.99 ms is 6.39 ms, i.e. 512 GB/s, which is
above the card's read-only ceiling (474.3). The target was priced from the kernel
audit's 3.18 ms for rank 0, which is **inflated by exposed host gaps on the two
shapes that follow the per-layer route readback** (§3): rank 0's true family device
time is 2.34 ms (70 launches), so the family over 48 layers is 7.99 ms, not the
10.9 ms the audit's 3.18 ms scales to.

## 1. The term, shape by shape

`tools/bench/gemv_q8_decode_shapes.cu 30` — 30 launches per arm, **each launch reading
a different weight copy** (4-36 copies so the sampled reads exceed the 32 MiB L2 by 2x),
whole-box lock, 2026-12-17 13:43. `% read` is against 474.3 GB/s.

| shape (kernel, activation) | MB | /token | us | GB/s | % read | grid |
|---|---:|---:|---:|---:|---:|---|
| `gemv_q8_rows` in_proj_qkv 10,240x2,560 (bf16) | 29.491 | 36 | **65.5** | 450.4 | 95.0 % | 320x1 |
| `gemv_q8_rows` in_proj_z 6,144x2,560 (bf16) | 17.695 | 36 | **40.6** | 435.8 | 91.9 % | 192x1 |
| `gemv_q8_rows` out_proj 2,560x6,144 (bf16) | 17.695 | 36 | **45.6** | 387.7 | 81.8 % | 80x1 |
| `gemv_q8_pair_f32x` shared gate/up 2x640x2,560 | 3.686 | 48 | **12.7** | 291.2 | 61.4 % | 20x2 |
| `gemv_q8_pair_f32x` attn k/v 2x512x2,560 | 2.949 | 12 | **11.3** | 260.4 | 54.9 % | 16x2 |
| `gemv_q8_rows_f32x` shared down 2,560x640 | 1.843 | 48 | **5.7** | 325.9 | 68.7 % | 80x1 |
| `gemv_q8_rows_f32x` attn o_proj 2,560x6,144 | 17.695 | 12 | **46.8** | 378.0 | 79.7 % | 80x1 |
| `gemv_q8_qsplit_f32x` q_proj 12,288x2,560 | 35.389 | 12 | **79.2** | 447.0 | 94.3 % | 384x1 |

Sum: 3,273.5 MB, 240 launches, **7.99 ms/token**. 80 % of the time is in the four
large shapes, and those are at 80-95 % of the read ceiling already.

**The rate tracks the block count, and the block count tracks `n`.** `build` 320
blocks (10,240 rows) 450 GB/s; 192 (6,144) 436; 80 (2,560) 388; 20x2 (640) 291; 16x2
(512) 260. Total warps are fixed at `n * 8 / 32` by the eight lanes a row owns, so a
shape with few rows has few warps per SM (512 rows = 4.4/SM) no matter how the grid
is cut. That is what the arms in §2 attack.

## 2. Four candidate swings, measured

Every arm was compared against the shipped arm **word for word** before being timed
(`OUTPUT WORDS DIFFER` aborts the run; 0 words differed on every shape). Full matrix in
the bench's output; best arm per shape:

| shape | shipped | staged (shared-memory activation, K1's swing) | split (8 rows/block, 4x blocks) | unroll2 | unroll4 | best |
|---|---:|---:|---:|---:|---:|---|
| in_proj_qkv | 65.5 | — | 66.9 | 65.9 | 65.7 | shipped (flat) |
| in_proj_z | 40.6 | — | 40.9 | **39.5** | 43.4 | unroll2 -2.7 % |
| out_proj | 45.6 | — | 45.9 | **41.5** | 43.5 | unroll2 **-9.0 %** (387.7 -> 426.2 GB/s) |
| pair shared g/u | 12.7 | 11.3 | **10.9** | 13.5 | 12.3 | split **-14 %** (291 -> 338 GB/s) |
| pair attn k/v | 11.3 | **8.8** | 8.9 | 11.4 | 10.0 | staged **-22 %** (260 -> 334 GB/s) |
| shared down | 5.7 | 5.5 | **5.1** | 5.8 | 5.4 | split **-11 %** (326 -> 363 GB/s) |
| o_proj | 46.8 | 46.5 | **45.9** | 47.3 | 46.4 | split -1.9 % |
| qsplit | 79.2 | — | — | — | — | shipped (94 % of ceiling) |

What the matrix says:
* **The f32-activation body is activation-read bound** (it reads `x` with sixteen
  scalar loads a 16-element unit, and lane `l` of a row owns unit `l + 8i`, so a
  warp-level 4-byte load touches eight 128-byte lines). Staging the row once per block
  in shared memory at a bank-conflict-free stride (`kQ8UnitStageStride` = 20 floats;
  `20*l mod 32` is eight distinct banks) — K1's swing, one unit narrower — buys 10-23 %
  on the two pair shapes and nothing on the long-`k` ones.
* **The pair shapes are also block-starved** (40 and 32 blocks on a 36-SM card): the
  decode split's grid takes the pair 291 -> 338 GB/s.
* **The bf16-activation body gains from the unroll instead** (its activation loads are
  already 2 x 128-bit): two weight units in flight takes `out_proj` 387.7 -> 426.2 GB/s;
  four is worse everywhere.
* Prices, summed over the 48-layer token: **-0.35 ms/token** if every best arm landed.

## 3. The audit's 3.18 ms is 2.34 ms of device time plus 0.85 ms of exposed host gap

The K2 brief's 33.5 % came from the 1-token kernel audit. Reconciling it against §1
(rank 0, 14 layers, `INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=1
INFERNO_KERNEL_AUDIT_SKIP=2`; the audit's four family rows are `q8_rows` x3 grids,
`pair_f32x` x2 grids, `rows_f32x` one mixed grid, `qsplit` one grid):

| audit row | launches | audit each | isolated | gap |
|---|---:|---:|---:|---:|
| q8_rows grid 320 (in_proj_qkv) | 11 | 71.6 | 65.5 | +6.1 |
| q8_rows grid 192 (in_proj_z) | 11 | 45.2 | 40.6 | +4.6 |
| q8_rows grid 80 (out_proj) | 11 | 51.1 | 45.6 | +5.5 |
| **pair_f32x grid 20x2 (shared gate/up)** | **14** | **37.5** | **12.7** | **+24.8** |
| pair_f32x grid 16x2 (attn k/v) | 3 | 13.9 | 11.3 | +2.6 |
| **rows_f32x grid 80 (14 shared down + 3 o_proj)** | **17** | **30.5 avg = 0.519 ms** | **0.223 ms** | **+0.296 ms** |
| qsplit grid 384 | 3 | 89.7 | 79.2 | +10.5 |

Sum of the four audit rows: 1.8385 + 0.5633 + 0.5209 + 0.2649 = **3.188 ms**. Isolated:
2.338 ms. The difference 0.85 ms is the bracketed gap.

The two shapes carrying ~21-25 us each are **the two launches that follow the per-layer
route readback**: `exec.zig` `moeBlockRouted` downloads the top-k ids and synchronises
(`downloadRawAt`, one drain per layer) *before* the shared expert is queued, so the
stream is empty when the shared gate/up and the shared down are issued and the bracket
measures the host's own launch latency. Those two rows account for 0.347 + 0.296 =
**0.64 ms** of the 0.85 ms; the rest is the ~3-5 us an event pair costs on the other 70
launches.

Consequence, and it is the reason the swing cannot reach the wall: **inside that window
the GPU is idle, not busy.** A kernel that is 2 us faster there idles 2 us longer. Where
the queue *is* full — the routed experts, 51 us a launch with a 0.4 us gap — device
savings transmitted 1:1 (K1: -3.23 ms/token for -1.0 ms/rank-0 of device time). The term
that owns the post-readback window is **D1** (device-side route consumption), not this
family.

## 4. The two arms that won in isolation, landed, and the paired A/B that reverted them

Landed on top of `a9738de` (bit-identical, tests green):
1. `gemv_q8_pair_f32x` on the **decode split grid** (8 rows/block, 64 threads; 80x2 and
   64x2 blocks instead of 20x2 and 16x2). `gemv_q8_row_acc_f32x` gained a `rows_per_block`
   argument; the other three callers pass the full-width constant, so one body still
   serves the whole family.
2. `gemv_q8_block`'s unit loop **unrolled 2x** (two weight units loaded before either is
   consumed; `fmaf` chain still ascending in unit order; tail runs the one-unit step).

Both were confirmed **live in situ**, so the A/B tested the mechanism and not a stale
binary: the audit's shape table moved to `gemv_q8_pair_f32x grid 80x2x1 block 64x1x1
n=14` (was `20x2x1 block 256x1x1`) and `grid 64x2x1 block 64x1x1 n=3` (was `16x2x1`),
and `gemv_q8_rows`'s SASS carries two `LDG.E.128` weight loads per pass

Paired, interleaved A/B on the **wall** (both binaries built from this tree, alternating
control/swing, whole-box lock, `--scenario decode --dense-mode layer-split --context
4096 --steps 64 --samples 6 --warmup 1`):

| arm | burst median (ms) | p10 | p90 | ms/token |
|---|---:|---:|---:|---:|
| control | 1,593.842 | 1,591.760 | 1,600.276 | 24.90 |
| control | **1,596.976** | 1,592.739 | 1,614.445 | **24.95** |
| control | 1,599.086 | 1,595.183 | 1,602.782 | 24.99 |
| swing | 1,601.690 | 1,599.734 | 1,667.843 | 25.03 |
| swing | 1,601.567 | 1,596.523 | 1,646.326 | 25.02 |
| swing | 1,603.845 | 1,601.246 | 1,607.814 | 25.06 |

Every control arm is below every swing arm: **the swing is +4.7 ms/burst = +0.07 ms/token
(+0.3 %) slower.** The in-situ audit agrees - no shape improved (pair 640 37.5 -> 38.6 us,
pair 512 13.9 -> 13.9, out_proj 51.1 -> 51.3, in_proj_z 45.2 -> 46.3, in_proj_qkv
71.6 -> 72.5, qsplit 89.7 -> 89.7; the before column is the 11:28 audit log, the after
column the 13:31 one, so that comparison is across trees and only corroborates the
paired wall A/B, which is on one tree and one session).

**Reverted.** The mechanism is not refuted by the isolated measurement — it did what it
promised, up to -22 % a launch — but the family is not device-paced in this regime (§3),
and the unroll also touches `gemv_q8_rows_f32`, the decode head body on rank 3, which
this bench does not cover; the +0.3 % is consistent with that one shape losing more than
the six benched shapes gain.

## 5. What to do with this family

* **Closed for bit-identical work in this regime.** 86.4 % of the read ceiling, and the
  ceiling bounds every bit-identical change at -0.72 to -1.09 ms/token. This is the
  rule-44 endgame ("within ~10 % of the target -> hill-climb"), and the remaining
  hill-climbs are worth 0.3-1.0 ms/token of *device* time that the wall currently
  absorbs as idle time.
* **Re-measure after D1.** The two banked arms (pair decode split 291 -> 338 GB/s;
  bf16 unroll2 out_proj 388 -> 426 GB/s) are the right next moves *once the per-layer
  host drain is gone*, and they should then be A/B'd **individually**: the pair split
  first (a pure grid change, the decode split's fourth form), the unroll only after the
  head shape (`gemv_q8_rows_f32` at `vocab x 2,560`) is benched.
* **A bytes change is the only structural swing left** and it is not bit-identical: the
  per-32 f32 block scale is 0.125 B of the 1.125 B an element costs (**11.1 % of the
  family's traffic**). A bf16 scale plane would be a KLD arm (margin 0.00086 at T=66),
  worth ~0.4 ms/token of bytes, and it is a quality decision rather than a kernel one.

## 6. Gates run

| gate | result |
|---|---|
| prefill digest (`INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release --test real_determinism`) | **ROW-DIGEST `0fbd2d6b82aea526` x2** (75.3 s / 52.7 s forwards), test ok — run on the swung tree, so the swung arithmetic was bit-identical too |
| 64-step decode argmax, 4-rank layer split | ids 0..63 **identical** between the control and swung binaries and to K1's recorded string (`279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,198,248045,846,248046,198,248045,...`) — `INFERNO_DECODE_IDS=1`. **The 65th id is not a gate**: it alternates within one binary's own bursts (`198` / `248046`), because it is the id of the final step, which nobody consumes; a gate should compare the first 64 |
| `zig build test-gemm-gemv` (whole-box lock) | green, 59 tests, on the swung tree (incl. `the paired int8 f32x gemv is bit-identical to two single-matrix launches` at 512/640/200 rows, which compares the split pair grid against two whole-block single-matrix launches byte for byte) |
| `tools/lane-gate.sh` | **passed (fast)** on the committed tree |
| bench word-identity | 0 words differ for every arm on every shape |

## 7. Files

* `tools/bench/gemv_q8_decode_shapes.cu` — the instrument: 8 decode shapes x
  shipped/staged/split/unroll2/unroll4, cold weight copies, word-for-word check.
* `tools/bench/hbm_read_ceiling.cu` — the read-only HBM ceiling (474.3 GB/s), which is
  the number this family is actually bounded by.
* this note.
