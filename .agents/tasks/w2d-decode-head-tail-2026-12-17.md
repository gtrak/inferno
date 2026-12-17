# W2-D — the decode tail off-timer: the head GEMV is at the ceiling, the argmax was the term

Lane: slot-18. Base: `3419c6c` (K2's ledger commit; decode **25.04 ms/token = 39.93 t/s**).
Arm: `perfbench --scenario decode --dense-mode layer-split --context 4096 --steps 64
--samples 6 --warmup 1` (16-id prompt), `INFERNO_SHARD_LOAD=1`.

## 0. Headline

| | |
|---|---|
| brief's premise: `lm_head` 636.7 MB at **337 GB/s** = 71 % of the 474.3 ceiling | **refuted**: 636.7 MB / 1.888 ms was the *whole* drain, not the head |
| `gemv_fp8_rows_f32` at the head's shape, isolated (`decode_head_tail.cu`) | **1,368.4 us = 465.3 GB/s = 98.1 %** of the 474.3 read ceiling |
| head swings (split grid, unroll2, staged x, staged+unroll2) | 465.3 / 465.3 / 465.5 / **469.4** GB/s - at most **-0.012 ms/token**, a rule-44 hill-climb |
| `ew_argmax` over the 248,320 logit row | **0.133 ms** isolated, **0.303 ms** in the step (audit) - one block, one SM, 993 KB |
| landed: staged argmax (128 blocks + pair reduce) | argmax **0.303 -> 0.004 ms**, tail **1,702 -> 1,413 us** back to back |
| the term, in the step: `argmax_index` drain over 448 decode steps | **1,874 -> 1,581 us/token = -0.293 ms/token** (distributions do not touch) |
| decode wall, paired and reported | **1,598.663 -> 1,575.665 / 1,576.942 ms = 24.98 -> 24.62/24.64 ms/token** (-0.35 ms/token, 40.03 -> 40.6 t/s) |

**The term the tail was hiding is the argmax, not the head.** The tail rank's drain is 1.874 ms;
the head is 1.37-1.45 of it and already at the card's read ceiling, the mixer split is 0.043, the
cast 0.003, and the *argmax* - one block of 256 threads scanning the whole vocabulary in a
data-dependent loop - is 0.30 of it. Splitting that scan over 128 blocks is bit-identical and
costs 0.004 ms.

## 1. The instrument: `tools/bench/decode_head_tail.cu`

The head's shape and the three other terms of the tail, each timed alone and then back to back as
the step issues them, on the tail rank's card (`CUDA_VISIBLE_DEVICES=3`, whole-box lock, 10
iterations; the head's one 636.7 MB weight copy is a cold read by construction):

| kernel (grid, block) | us | rate | note |
|---|---:|---:|---|
| `gemv_fp8_rows_f32` head 248,320 x 2,560 (7760x1, 256) | **1,368.4** | **465.3 GB/s = 98.1 %** of 474.3 | +1.0 MB row scales = 636.7 MB |
| head, decode split grid (8 rows/block, 64 thr, 31040 blocks) | 1,368.5 | 465.3 | same words |
| head, unit loop unrolled 2x | 1,368.4 | 465.3 | same words |
| head, activation staged in shared (24-elem stride, conflict-free) | 1,367.9 | 465.5 | same words |
| head, staged + unrolled 2x | **1,356.3** | **469.4 (99.0 %)** | same words; -0.9 % = -0.012 ms/token |
| `model_cast_f32_bf16` over 2,560 (10x1, 256) | 2.09 | - | the head's input, one launch |
| `ew_argmax` over 248,320 (1x1, 256) | **132.96** | - | one SM reads 993 KB in a dependent loop |
| `ew_argmax` staged, 128 blocks + pair reduce (2 launches) | **3.99** | - | same value and index |
| mixer decode split, 3 launches at the production shape | 18.8 | - | L2-warm weight copies; ~43 us cold in the audit |
| **the tail back to back** (mixer 3 + cast + head + argmax) | **1,702.2** | | the step's drain, reconstructed |
| the same with the staged head + staged argmax | **1,412.8** | | **-289 us** |

Every swing is compared word for word against the shipped kernel on the same weight copy before
it is timed; 0 words differ for every arm (`OUTPUT WORDS DIFFER` aborts).

## 2. The head is at the ceiling; the 337 GB/s was the drain divided by the head's bytes

R1 measured `argmax_index` D2H at 1.888 ms and attributed nearly all of it to "the fp8 `lm_head`
636.7 MB read at 337 GB/s". 636.7 / 1.888 = 337, i.e. the rate was inferred by giving the whole
drain to the head. Measured alone the head runs at **465.3 GB/s - 98.1 % of the card's 474.3 GB/s
read-only ceiling** (`hbm_read_ceiling.cu`) - and its four bit-identical swings move it by at most
+0.9 % (staged + unroll2, 469.4 GB/s, -0.012 ms/token).

The in-situ number agrees once the audit's own inflation is allowed for. Replica-mode audit (whole
model on rank 0, one decode step, `INFERNO_KERNEL_AUDIT=1 ... _TOKENS=1 _SKIP=2`):

| kernel | audit each | isolated | audit inflation |
|---|---:|---:|---:|
| `gemv_q8_rows_f32` grid 7760 (the head) | **1.5520 ms** | 1.3684 | **+13.4 %** |
| `gemv_q8_rows` grid 320 (in_proj_qkv) | 0.0728 | 0.0655 | +11.1 % |
| `gemv_q8_qsplit_f32x` grid 384 | 0.0869 | 0.0792 | +9.7 % |
| `gemv_q8_rows` grid 80 (out_proj) | 0.0513 | 0.0456 | +12.5 % |
| `ew_argmax` | **0.3027** | 0.1330 | +128 % |

The head's audit inflation is the same ~12 % every other large GEMV carries, so the head has no
in-situ shortfall to find: it is a ceiling-bound kernel. The argmax's +128 % is not bracket
overhead: after the head has streamed 636.7 MB through L2 the 993 KB logit row is a cold read,
and the back-to-back tail shows the same thing (cast+head+argmax 1,666.6 us against
1,368.4 + 2.1 + 133.0 = 1,503.5 us isolated).

## 3. What landed: the staged argmax

`ew_argmax` is one block of 256 threads: 248,320 logits = 970 loop iterations a thread, a
load-dependent compare in each. At or above `argmax_staged_min_count` = 8,192 values
`launchArgmax` now runs two launches:

* `ew_argmax_partials` - `argmax_staged_blocks` (128) blocks of 256 threads, grid-strided over the
  row, each writing the best `(value, index)` pair of its own subset;
* `ew_argmax_pairs` - one block reducing those 128 pairs.

**Same value, same index.** `ew_outranks` (larger value; exact tie to the lower index) is a strict
total order over the row's indices, and a maximum over a partition of a set under a total order is
the maximum over the set. The subsets are a stride union rather than contiguous ranges, which
changes which block holds an index and never the ordering, so no tie rule moves. Below the
threshold the one-block `ew_argmax` is unchanged (`launchArgmax(..., partials = 0)`).

Scratch: `forward_arena.Buffer.argmax_partials` (head phase only, `argmaxPartialsBytes()` =
128 x 2 x 4 B), claimed by `state.argmax_partials` and passed from the two head call sites. It
aliases inside the head phase's existing span, so the arena's region does not grow.

Measured: `ew_argmax` 0.303 ms in the step -> 0.004 ms for both staged launches; the reconstructed
tail 1,702.2 -> 1,412.8 us (-289 us, of which -12 us is the staged head arm that is *not* landed).

## 4. Priced and not landed

* **The head's staged + unroll2 arm** (469.4 GB/s, -0.012 ms/token). Bit-identical and measured,
  but it is a 0.9 % hill-climb on a kernel already at 98 % of the ceiling, and K2's own lesson is
  that a ~1 % isolated win on this family did not reach the wall. Left in the bench as an arm.
* **Fusing the cast into the head** (`f32 -> bf16` in the register before the widen, deleting one
  launch): ~5 us, a new head kernel variant for 0.005 ms/token.
* **Packing `argmax_index` and `argmax_value` into one D2H**: the value copy is 5 us.
* **The mixer's remaining ~15 us** over its 27.6 us cold floor - a hill-climb on a 0.043 ms term.
* **The last layer's post-readback MoE** (~0.15 ms of the drain, after the layer-47 route
  readback the host enqueues the MoE, the mixer, the cast, the head and the argmax): that is D1's
  window, not the head's.

## 5. What the drain decomposes to now (1,874 us, rank 3, one token)

| term | ms | source |
|---|---:|---|
| `lm_head` `gemv_fp8_rows_f32`, 636.7 MB | 1.37-1.45 | 1,368.4 us isolated, 465 GB/s = 98 % of the read ceiling |
| `ew_argmax` over 248,320 logits | **0.30 -> 0.004** | 0.303 ms in the audit; staged 0.004 |
| final mixer, decode split (3 launches, 13.1 MB cold) | 0.043 | audit: down 19.3 + up 19.8 + norm 3.8 us |
| `model_cast_f32_bf16` (the head's input) | 0.003 | 2.1 us isolated |
| `argmax_value` D2H | 0.005 | copy-site table |
| layer 47's post-readback MoE + launch gaps | ~0.1-0.2 | the remainder |

## 6. Numbers

Control: `/tmp/perfbench-control` = `3419c6c`'s own build (its `core stamp` is the pre-change
one, so the control arms ran with `INFERNO_ALLOW_STALE=1`; the swing binary is stamped with the
tree it measures). Three sibling lanes were building on the box during this window, so two arms
were voided on the harness's `load_average.one` fingerprint; the arm quoted is the one that
reported.

**The term** - the tail drain (`copy site argmax_index ... us a copy`, the D2H that waits for the
whole stream; one per token, 7 samples x 64 steps, steady steps only so the warm-up's cold sample
is excluded, 448 steps an arm):

| arm | drain median (us/token) | p10 | p90 | rank 3's own stage (burst) |
|---|---:|---:|---:|---:|
| control `3419c6c` (15:00) | **1,874** | 1,873 | 1,877 | 1,477.1 ms = 23.08 ms/token |
| control `3419c6c` (15:19, the paired arm) | **1,875** | 1,873 | 1,885 | 1,474.9 ms = 23.04 ms/token |
| **swing, staged argmax** (15:02) | **1,581** | 1,578 | 1,590 | 1,470.3 ms = 22.97 ms/token |
| **swing, staged argmax** (15:17) | **1,581** | 1,578 | 1,590 | 1,476.4 ms = 23.07 ms/token |

The drain is **-293 us/token** and the two arms' distributions do not touch (the swing's p90 is
12 us below the control's p10). Rank 3's own reported stage is unchanged inside its run-to-run
spread: the whole change is off the timer, in the tail the drain measures, and it is the 0.303 ms
`ew_argmax` the staged form removes (0.004 ms for both launches).

**The burst** (`--steps 64 --samples 6 --warmup 1`, whole-box lock, `INFERNO_SHARD_LOAD=1`):

| arm | burst median (ms) | p10 / p90 | ms/token | t/s | outcome |
|---|---:|---|---:|---:|---|
| control (recorded baseline 11:11) | 1,602.848 | - | 25.04 | 39.93 | recorded |
| control `3419c6c` (15:00) | 1,601.373 | 1,598.7 / 1,624.9 | 25.02 | 39.97 | void (`load_average.one` 4.070 -> 3.350) |
| control `3419c6c` (15:19) | **1,598.663** | 1,596.8 / 1,648.4 | **24.98** | **40.03** | **reported** |
| **swing (15:02)** | **1,575.665** | 1,574.5 / 1,578.2 | **24.62** | **40.62** | **reported** |
| **swing (15:17)** | **1,576.942** | 1,574.2 / 1,580.5 | **24.64** | **40.58** | **reported** |
| control `3419c6c` (15:03) | median void (1,607-1,777) | | | | void (`load_average.one` 2.960 -> 4.750) |

**Paired, reported: 1,598.663 -> 1,575.665 / 1,576.942 ms = -22.4 ms/burst = -0.35 ms/token**
(-1.4 %), the two swing arms 1.3 ms apart and the control's median 22 ms above the slowest swing
sample. The drain accounts for -18.8 ms/burst of the 22.4; the rest is box noise between arms.
**Quote -0.293 ms/token off the drain** (the term-level paired measurement, 448 steps an arm, no
distribution overlap): step 25.04 -> 24.75 ms/token = **40.4 t/s**; the wall arm measured
24.62-24.64.

## 7. Gates

All on the committed tree (`3419c6c` + this lane), whole-box lock, box otherwise idle for the GPU
steps.

| gate | result |
|---|---|
| `zig build test-attn-ew` (the staged argmax's bit-identity test lives here) | **passed** (15:26, 2.9 min) |
| prefill digest (`INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release --test real_determinism`) | **ROW-DIGEST `0fbd2d6b82aea526` x2**, 0 of 248,320 logits differ, device top-1 279; 53.9 s / 43.5 s forwards |
| 64-step decode argmax ids, 4-rank layer split (`INFERNO_DECODE_IDS=1`) | ids **0..63 identical** between the control and the swing binary and across all 7 samples of each (14 swing sequences against 14 control sequences). The 65th id is not a gate and alternates inside the control's own bursts (`{198, 248046}`) |
| `tools/lane-gate.sh` (fast): zig fmt, core ReleaseSafe build, device-free shard, quad-rank group, cargo fmt, clippy `-D warnings`, release build | **passed** (all steps green; quad-rank group 56.3 s, device-free shard 0.4 s, clippy 1.0 s, release 5.7 s) |
| bench word-identity (`decode_head_tail.cu`) | 0 words differ for every head arm on the same weight copy; the staged argmax returns the same value and index as the one-block form |

Two runs failed on a **co-tenant on card 0** (15.8 GiB in use, not the lock's): `gpu-lock` refused
the digest once (`67`) and the quad-rank group failed 14 of 41 with card-allocation errors while
it was resident. Both passed on the re-run with the cards free - the failures name the co-tenant,
not this change.

**Not run here**: `tools/gate.sh` tier FULL (the real-checkpoint GPU suite). This lane's GPU work
is the two arms above plus the digest; the wall is quoted against `3419c6c`'s own binary, which
this tree is based on.

## 8. Files

* `core/src/kernels/elementwise.cu` - `ew_argmax_partials`, `ew_argmax_pairs`.
* `core/src/kernels/elementwise.zig` - the two entries, `argmax_staged_blocks` /
  `argmax_staged_min_count` / `argmaxPartialsBytes`, the staged dispatch in `launchArgmax`, and
  the test `the staged argmax returns the one-block form's value and index`.
* `core/src/mem/forward_arena.zig`, `core/src/model/state.zig`, `core/src/model/exec.zig` - the
  `argmax_partials` scratch buffer and its two call sites.
* `tools/bench/decode_head_tail.cu` - the instrument (head arms, argmax arms, cast, the tail).
