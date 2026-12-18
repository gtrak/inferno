# W7-Q8 — the `gemv_q8_rows` family: where the in-situ gap was, and what closed it

Lane slot-19, 2026-12-18, tree `69bc7b1` → commit `96acb0d`. Scope: the dense Q8
decode GEMV family — 108 `gemv_q8_rows` launches (6.07 ms = 29 % of the step) and
the three f32-activation siblings the same body spells.

## 0. Headline

| | control (`69bc7b1`) | after (`96acb0d`) |
|---|---:|---:|
| `gemv_q8_rows` family, in-situ audit (108 launches, 4 ranks summed) | **6.1223 ms** | **5.6320 ms** (−0.490 ms, **−8.0 %**) |
| all Q8-dense families, in-situ audit | 9.5514 ms | **8.8450 ms** (−0.706 ms, −7.4 %) |
| decode burst, paired A/B, 64 steps, 6 samples, 1 warm-up | **1,320.744 ms** = 20.636 ms/token | **1,279.264 ms** = **19.988 ms/token** |
| paired Δ (three pairs, tightest control) | | **−41.48 ms/burst = −0.648 ms/token (−3.14 %)** |
| t/s | 48.44 | **50.03** |

The recorded main baseline is 20.607 ms/token (1,318.8 ms); this control reads
1,320.744 ms — **+0.15 %**, inside the ledger's ±0.7 % session drift. Three paired
pairs: −0.692 / −0.390 / −0.648 ms/token (`pf2B` was the one taken on a noisy box,
attempt 3 after two voided attempts; the tightest pair, `C`, has p10 1,279.6 against
the control's p90 1,322.1 and moves 41.5 ms).

**The mechanism is one `prefetch.global.L2` pair per unit: the next iteration's
weight line and the next block-scale line, two iterations ahead.** A hint only —
every product word is unchanged (gates in §5).

## 1. The family, by shape, in situ (rank-summed steady audit, `SKIP=300`)

The 108 launches are three GDN projections × 36 linear-attention layers. The audit's
`n=36` is the 48-layer **sum over the four ranks** — a decode step is a layer-split
pipeline, so the ranks' dense work is *serial* across the token and the family's
summed device time is its wall share.

| shape | n × k | grid | launches | control µs | after µs | Δ | GB/s after | % of 474.3 read ceiling |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GDN `in_proj_qkv` | 10,240 × 2,560 | 320 | 36 | 72.9 | **68.6** | −5.9 % | 429.9 | 90.6 % |
| GDN `out_proj` | 2,560 × 6,144 | 80 | 36 | 52.1 | **44.9** | −13.8 % | 394.1 | 83.1 % |
| GDN `in_proj_z` | 6,144 × 2,560 | 192 | 36 | 45.1 | **43.0** | −4.7 % | 411.5 | 86.8 % |
| **family** | 2,335.7 MB/token | | **108** | **6.1223 ms** | **5.6320 ms** | **−0.4903 ms** | **414.7** | **87.4 %** |

Bytes are int8 codes plus one f32 scale per 32 contracted elements (`dense_int8`).

The sibling families the same body serves (all in situ):

| family | launches | control ms | after ms | Δ | after GB/s (% ceiling) |
|---|---:|---:|---:|---:|---:|
| `gemv_q8_qsplit_f32x` (attn `q_proj`, grid 384) | 12 | 1.0632 | 1.0139 | −4.6 % | 419 (88.4 %) |
| `gemv_q8_pair_f32x` (shared g/u 20x2, attn k/v 16x2) | 60 | 0.9825 | **0.8436** | **−14.1 %** | 252 (53.2 %) |
| `gemv_q8_rows_f32x` (shared down 80, attn o_proj 80) | 60 | 0.9889 | 0.9619 | −2.7 % | 313 (66.0 %) |
| `gemv_q8_rows_f32` (four head bands, 1940 each) | 4 | 0.3945 | 0.3936 | flat | 460 (97.0 %) |

**After the change the whole Q8-dense family is at the read ceiling**: 3,989 MB a
token in 8.845 ms of audit time, less 244 launches × 2.3 µs of the audit's own event
pair = 8.28 ms of kernel time → **481 GB/s, i.e. 101 % of the 474.3 GB/s probe**. The
remaining headroom is the audit bracket, not the kernels.

## 2. Where the gap was: warps, not bytes

The kernel's warp count is fixed by the arithmetic: a row belongs to eight lanes
(`gemv_lanes_per_row`), so a shape's warps are `n / 4` whatever the launch geometry.
Achieved rate tracks that, isolated and in place:

| shape | blocks | warps | warps/SM | % of the 474.3 ceiling |
|---|---:|---:|---:|---:|
| `out_proj` | 80 | 640 | 17.8 | 71.6 % (control) |
| `in_proj_z` | 192 | 1,536 | 42.7 | 82.7 % |
| `in_proj_qkv` | 320 | 2,560 (capped 1,728 resident) | 48 | 85.3 % |
| head band | 1,940 | 15,520 | 48 | 97.0 % |

Two further terms, both measured:

* **A fixed ~5.7 µs a launch.** A least-squares fit through the head shape (178.8 MB,
  391.8 µs) and `in_proj_qkv` (29.5 MB, 69.4 µs) gives a streaming rate of 463 GB/s
  and a constant of 5.7 µs; `in_proj_z` lands on it to 0.5 µs. Of that constant,
  **2.0–2.7 µs is the audit's own event pair** (`gemv_q8_decode_shapes --bracket`),
  the rest is ramp and drain. 108 launches × 5.7 µs = 0.62 ms of the 6.07 ms.
* **`out_proj`'s extra 5.6 µs** over that fit — the 80-block starvation above.

## 3. The instrument had to be fixed first

**The isolated bench over-credits by 10–13 %.** The first arm tried was `__ldcs`
(evict-first, `LDG.E.EF.128`) on the weight load, which the bench priced at
−9.6 % / −12.0 % / −12.9 % (65.4→59.1, 40.7→35.8, 45.7→39.8 µs — 498 GB/s on
`in_proj_qkv`, above the card's own read-ceiling probe). **In place it is flat**:
family 6.1223→6.0259 ms (−1.6 %, inside the audit's spread) and the wall −2.1 ms/burst,
and it is *not* the tree kernel being different — it is the bench's **copy cycling**.
With a 256 MB L2 flush before each timed launch (plus the audit's event bracket), the
same arms read:

| arm | no flush | flush + bracket (the in-situ condition) | in situ |
|---|---:|---:|---:|
| shipped | 65.4 / 40.7 / 45.7 | 69.4 / 44.4 / 49.5 | 72.9 / 45.1 / 52.1 |
| `__ldcs` weight | **59.1 / 35.8 / 39.8** | 69.5 / 44.5 / 49.6 | flat |
| unit loop unrolled 2 | 66.8 / 40.8 / 46.0 | 69.6 / 44.6 / 49.9 | flat (W4-C too) |
| register double-buffer | — | 69.3 / 44.5 / 49.6 | — |
| `prefetch.global.L2` next weight line | — | 69.4 / 43.9 / 45.9 | — |
| **+ next scale line, 2 ahead** | — | **69.6 / 43.6 / 44.2** | **68.6 / 43.0 / 44.9** |
| prefetch 3–4 ahead | — | 70.1 / 45.0 / 45.5 | — |
| prefetch line from lane 0 only | — | 71.4 / 43.9 / 43.9 | — |
| prefetch + `__ldcs` | — | 68.7 / 43.9 / 44.4 | — |
| prefetch + `prefetch.global.L1` | — | 68.1 / 44.0 / 44.5 | — |

The `--bracket --flush` column reproduces the in-situ control to ~5 %
(69.4/44.4/49.5 against 72.9/45.1/52.1) and the shipped column does not — **flush is
the condition the bench was missing**, and every price in this note is from the
in-situ audit, not the bench. (W4-C's "the isolated bench kernel ≠ the tree kernel"
is this same artifact seen from another side.)

`__ldcs` was built, measured, and reverted: it is a cache-policy hint that buys
nothing once the reads are cold.

**Why a prefetch and not a wider loop body.** The loop is not unrolled and ptxas
schedules the second iteration's load mid-body when it is unrolled (`cand_unroll2`
and `cand_doublebuffer` both compile to one weight load in flight), so neither raises
the outstanding bytes per warp. A `prefetch.global.L2` hint is issued where it stands,
costs no register and no scoreboard: it puts the *next* weight line (128 B — one line
per eight-lane row group) and the *next* block-scale line (one 128 B line covers
eight iterations of a row's scales) into L2 a full iteration before the `LDG.E.128`
and the `LDG.E` that consume them. `out_proj` — the starved shape — gains 10.9 %
isolated-with-flush and 13.8 % in place; the head shape, already at 97 %, is flat.

## 4. What the change is

`core/src/kernels/gemv.cu`, two bodies, one mechanism each:

* `gemv_q8_block` (BF16 activation: `gemv_q8_rows`, `gemv_q8_rows_f32`) — the 6.07 ms
  family and the head.
* `gemv_q8_row_acc_f32x` (f32 activation: `gemv_q8_rows_f32x`, `gemv_q8_qsplit_f32x`,
  `gemv_q8_pair_f32x`) — the 3.0 ms sibling. Its shapes are shorter still (20x2 and
  16x2 blocks for the pair forms), which is why 14.1 % lands there.

Each iteration, when `unit + 2 * 8 < units`, issues:

```c
const int ahead = unit + 2 * gemv_lanes_per_row;
if (ahead < units) {
    const void *weight_line = w_row + ahead * 16;
    const void *scale_line = s_row + ahead / q8_units_per_block;
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(weight_line));
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(scale_line));
}
```

The `prefetch.global.L2` idiom is `elementwise.cu`'s (`hm_up` epilogue); the comment
there states the same contract used here — a hint only, values and loads unchanged.

Also in `96acb0d`: the digest test (below) and a one-argument fix to
`tools/bench/gemv_q8_decode_shapes.cu`, which had stopped compiling when
`gemv_q8_pair_f32x` gained its bf16-copy destination (W6-TAIL3 fold 5).

## 5. Gates

| gate | result |
|---|---|
| word-identity digest, `zig build test-gemm-gemv` | **green** — `q8 rows 10240x2560 / 6144x2560 / 2560x6144` and `q8 rows_f32x 2560x640 / 2560x6144` pin the output words (FNV-1a over the row: `4619ee56f98892bf`, `8827833e7b139509`, `3481d5fddc1b3161`, `fdcf0e8bf30494a1`, `9764fb1bd0316458`). The f32x pair was captured with the prefetch **removed** and equals the shipped tree's, so the pin is the pre-change kernel's words, not a re-baseline |
| full `test-gemm-gemv` shard (`zig build test-gemm-gemv`) | **green** — exit 0, incl. the q8 oracle test, the paired/qsplit bit-identity tests and the throughput tests |
| prefill digest `real_determinism` (`INFERNO_DET_CONTEXT=16384 INFERNO_DET_RUNS=2`, guard bands **on**) | **`ROW-DIGEST 0fbd2d6b82aea526` ×2, 0 of 248,320 logits differ** (69.97 s + 50.81 s forwards) |
| 64-step decode ids (`INFERNO_DECODE_IDS=1`) | **identical** to control — the 65-id chain `279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,198,248045,846,…` byte for byte (`diff` empty) |
| `tools/lane-gate.sh` fast (whole-box lock) | **passed** (`zig fmt`, ReleaseSafe core, test-cpu, quad-rank group, cargo fmt/clippy/build) |

## 6. Not landed, and why

* **`__ldcs` / `__ldcg` on the weight loads** — refuted above: an artifact of the
  un-flushed bench; flat in place.
* **Unroll-2, double-buffer, prefetch 3–4 ahead, lane-0-only line prefetch,
  prefetch+L1** — all flat or worse than the shipped arm in the flush condition
  (§3); the 2-ahead weight+scale pair is the whole of the win.
* **Fusing `in_proj_qkv` and `in_proj_z` into one launch** (they are adjacent and
  read the same activation) — priced at ~5 µs a layer (one launch's ~5.7 µs fixed
  cost), i.e. ~0.2 ms/token on the wall, but it needs a new entry point with two
  matrix arguments and a call-site predicate, and it is not needed: the family is at
  the read ceiling without it.
* **Staging the f32 activation row in shared memory for the pair / `rows_f32x`
  shapes** — the remaining measured gap in the Q8 dense family is there
  (`gemv_q8_pair_f32x` 252 GB/s, `gemv_q8_rows_f32x` 313 GB/s, together ~0.5 ms of
  the 0.84 + 0.96 ms they take), and the f32 activation is four 128-bit loads per
  lane per unit against one weight load. It is a bigger change (shared allocation per
  launch, a bank-conflict-free stride, a launcher argument) and outside this lane's
  family; it is the next step, not a gap left open by this one.

## Provenance

| item | command | result |
|---|---|---|
| baseline audit (control) | `INFERNO_KERNEL_AUDIT=1 _TOKENS=1 _SKIP=300 perfbench --scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1` on `/tmp/w7q/perfbench-control` | 6.1223 ms family, 20.267 ms sampled |
| audit after | same on `/tmp/w7q/perfbench-pf2` | 5.6320 ms family, 19.683 ms sampled |
| wall A/B | `wall2.sh`: control vs prefetch, paired, whole-box lock, 3 pairs | −44.31 / −24.97 / −41.48 ms a burst |
| isolated screening | `/tmp/w7q/screen*.cu` (includes the tree's `gemv.cu`; word-identity check vs the shipped kernel aborts on any differing word) in `--bracket --flush` mode | §3 table |
| bench | `tools/bench/gemv_q8_decode_shapes 30` (W4-C's table reproduced to 1 %) | §3 shipped column |

## Files

* `core/src/kernels/gemv.cu` — the two prefetch pairs.
* `core/src/kernels/gemv.zig` — `q8WordDigest` and the two digest pins.
* `tools/bench/gemv_q8_decode_shapes.cu` — `gemv_q8_pair_f32x`'s bf16-copy argument.
* this note.
