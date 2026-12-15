# GDN scan: the roofline, the tensor-core price, and the arm it implies

2026-12-14, lane `gdn-tensor-core`. Target: `gdn_prefill`, the chunked (UT-transform) gated
delta rule. Measured at 1,578.0 ms of cluster device (10.0 %) and **579.0 ms on rank 0 = 44.5 ms
per linear layer**, 2.72 µs/token/layer (`DEVICE-REGIONS.md` §1, §5). Against basalt's 34.75 ms a
layer for their whole GDN family, ours is 81.86 ms a layer → the bound **1.8-2.4×**.

Nothing in this file is a decision. It is (1) the arithmetic the kernel's own cost has to be
compared against, (2) the price of the formulation our competitor runs, and (3) the arm that price
implies, with the number it has to beat written down before it is built (AGENTS.md rule 14).

---

## 1. The roofline of the shipped kernel, from its own issue counts

Shape: 16,384 tokens, 16 key heads × 128, 48 value heads × 128, chunk 64, 256 chunks, 96 blocks
(48 value heads × 2 column splits of 64), 512 threads, 100,608 B dynamic shared, 127 regs, 1
block/SM. Measured 44.61 ms a launch (`tools/bench/gdn_prefill_shape.cu`, 48 v-heads, 16,384
tokens) = 2.72 µs/token/layer.

MAC the launch issues, per (value head, chunk), from `core/src/kernels/gdn.cu`:

| stage | MAC | pipe |
|---|---:|---|
| stage D: `q e^cum . S` and `k beta e^cum . S` | 2 × 64×128×128 = 2,097,152 | tensor, **×3 hi/lo passes** = 6,291,456 |
| intra-chunk dot matrix `k_j.k_m` / `q_i.k_j` (both column blocks) | 2 × 64×64×128 = 1,048,576 | FFMA |
| forward substitution (64 rows, unit lower) | 258,048 | FFMA, **serial** |
| intra-chunk output | 2 × 133,120 = 266,240 | FFMA |
| state update `k_decayed^T v_new` | 2 × 128×64×64 = 1,048,576 | FFMA |
| **logical total** | **4,718,592** | |

Per layer (48 value heads × 256 chunks) and per token:

| | FLOP a layer | FLOP/token/layer | floor | achieved |
|---|---:|---:|---:|---:|
| FFMA pipe (dot, solve, intra out, state) | 64.4 GF | 3.93 M | **2.72 ms** @ 23.7 TF | 1.44 TF = **6.1 %** |
| tensor pipe (stage D, 3 passes) | 154.6 GF | 9.44 M | **2.77 ms** @ 55.73 TF | 3.47 TF = **6.2 %** |
| logical (no hi/lo passes) | 116.0 GF | 7.08 M | - | 2.60 TF |
| both, perfectly overlapped | - | - | **2.77 ms** | **6.2 %** |
| **measured** | | | **44.61 ms** | **16.1× the floor** |

Bytes, per layer:

| traffic | bytes | at 448 GB/s |
|---|---:|---:|
| compulsory DRAM (query 134.2 + key 134.2 + value 402.7 + out bf16 201.3 + state 3.1 + beta/decay 6.3) | **881.8 MB** | **1.97 ms** |
| L2-level (query and key are each read by 6 blocks: 3 value heads × 2 splits) | 2.22 GB | 4.95 ms |
| shared memory (52,224 warp-LDS/block-chunk × 24,576 block-chunks × 128 B) | **145 GB** | **10.5 ms** (36 SM × 128 B/cy × 2.99 GHz = 13.8 TB/s) |

**One line: `gdn_prefill` is FFMA-throughput-bound at 6.1 % of the pipe, bytes-bound at 4.4 % of a
448 GB/s run, and 4.2× above its shared-memory floor — so it is neither. It is
shared-memory-issue/latency bound: 0.53 warp-instructions a cycle of 4, 4 warps a scheduler, and the
operand it re-reads 64 times (the chunk's key tile, once per value column) is the thing MMA reads
once.**

That is the same conclusion `compute-gap.md:737` reached from the ablation (`state update` 35.3 %,
`dot matrix` 22.0 %, `substitution + intra out` 15.6 %, `cum/beta + tile` 13.8 %, `stage D` 11.3 %)
and the same one the `gdn_prefill_l2` arm reached from the other side: buying 16 more warps by
halving the block and reading the tile from L2 instead of shared is **2.13× slower**, because the
tile in shared memory is what the dot stage was buying. The term is *redundant operand reads*,
and the fix is an arithmetic unit that reads each operand once.

---

## 2. The price of the tensor-core formulation

### 2a. The chunk is not the lever (so the 16-token chunk is not what to copy)

MAC per token per value head, asymptotically, for the chunked delta rule at chunk `c`:

| term | c = 64 (ours) | c = 16 (theirs) |
|---|---:|---:|
| inter-chunk read `q . S_prev` | 16,384 | 16,384 |
| prediction `k beta . S_prev` | 16,384 | 16,384 |
| state update `k^T v_new` | 16,384 | 16,384 |
| dot matrix (`k.k^T` + `q.k^T`) | 8,192 | 2,048 |
| intra-chunk output | 4,160 | 260 |
| substitution | 32 | 8 |
| **total** | **61,536** | **51,468** |

The three terms that hold 95 % of the work are **per token, not per chunk** - they are the state's
own 128×128 contraction and neither the solve nor the dot matrix. Going 64 → 16 buys **16.4 %** of
the MAC and costs **4×** the chunk passes: 4× the `cum`/`beta` reads, 4× the barriers, 4× the
serial solve steps, and - if the state is carried through global memory between the two kernels the
way a prepare/carry split must - 4× the state traffic: 48 heads × 64 KiB = 3.1 MB a pass, so
1.6 GB a layer at chunk 64 and **6.4 GB** at chunk 16, i.e. +3.3 ms against +14.3 ms at 448 GB/s.
**The 16 % MAC saving is worth 0.9 ms; the state carrying costs 11 ms.** Reported as one line: the
chunk size is not the mechanism, the arithmetic unit is, and chunk 64 is the cheaper place to run
an MMA formulation.

### 2b. The price, at the rate this kernel's own tensor stage already achieves

Stage D is a measured control for the converted form: it is the same operand pattern (an f32 tile
split into bf16 hi/lo pairs as the fragments are built, three `mma.m16n8k16` passes), it runs in
this kernel's block, and its ablation prices it at **5.56 ms for 154.6 GFLOP = 27.8 TF**, 50 % of
the 55.73 TF ceiling. Every converted phase below is priced at that in-situ 27.8 TF, not at the
ceiling.

| phase | today (ms) | as MMA (GFLOP @ 3 passes) | predicted (ms) | saves |
|---|---:|---:|---:|---:|
| stage D (already tensor) | 5.56 | 154.6 | 5.56 | 0 |
| **state update** | **17.40** | 77.3 | **2.78** | **14.62** |
| **intra-chunk dot matrix** | **10.82** | 154.6 (two products: `k.k^T` and `q.k^T`, both triangles) | **5.56** | **5.26** |
| substitution + intra out | 7.68 | - (solve stays serial) | 7.68 | 0 |
| cum/beta + staged key tile | 6.78 | - | 6.78 | 0 |
| remainder | 1.04 | - | 1.04 | 0 |
| **launch** | **44.61** | | **29.34** | **1.52×** |

**PREDICTION, written before the arm ran (2026-12-14 23:40 UTC):**

- **state update alone: 44.61 → 30.0 ms (1.49×), the phase 17.40 → 2.78 ms.**
- **state update + dot matrix: 44.61 → 24.7 ms (1.80×), 1.51 µs/token/layer.**
- The scan reaches 24.7 ms a layer against basalt's 34.75 ms a *whole GDN family*, and the family's
  2.36× per-layer gap closes to 1.65× of theirs against the model's own 81.86 ms a layer
  (81.86 - 19.9 = 61.9 ms).

Success criterion for the arm, stated so it can fail (and it did fail this one - see 2d): **the state update's MMA form must land under
8.0 ms, i.e. at least 2.2× on the phase.** A result between 8 and 17.4 ms is a partial win that
does not clear the 1.5× bar on the launch and gets reported as such; above 17.4 ms the tensor pipe
cannot be fed in this kernel's 16-warp, 1-block shape and the conclusion is that the formulation
needs the 2-block shape before it needs the chunk.

### 2c. What is *not* claimed

- The dot matrix as MMA computes both products in full (the triangle is not expressible in an
  `m16n8k16` tile), so it does 2.97× the MACs the shipped select does per block. Skipping the six
  fully-one-sided 16×16 tiles of each product would cut that to 20 of 32 tiles, i.e. 3.5 ms instead
  of 5.56 - left out of the prediction so it cannot flatter it.
- `(I+L)^-1` is not solved as MMA here. The substitution is linear in `c` and the shipped form
  already folds the reference's two solves into one; a blocked tensor-core solve reassociates it
  further and is a second KLD arm, not this one.
- No claim about the family's other 51 %: GDN's projections are 2,131.3 ms of cluster device and are
  priced separately (section 4).

---

## 2d. Measured (2026-12-15 00:14, exclusive lock, box idle, load 1.38 / 1.62 / 1.69,
buff/cache 54 GB, 20 iterations, `tools/bench/gdn_prefill_shape.cu`, 48 v-heads x 16,384 tokens)

| arm | launch ms | us/token/layer | vs shipped | predicted |
|---|---:|---:|---:|---|
| shipped `gdn_prefill` (control) | **44.452** | **2.71** | - | recorded 44.61, reproduces to 0.4 % |
| variant A (2 blocks/SM, tile from L2) | 95.012 | 5.80 | +113.7 % | recorded +113.3 %, reproduces |
| **`gdn_prefill_mma_state`** | **36.518** | **2.23** | **-17.8 % (1.22x)** | 30.0 ms (1.49x) - **missed** |
| **`gdn_prefill_mma`** (state + dot) | **29.812** | **1.82** | **-32.9 % (1.49x)** | 24.7 ms (1.80x) - **missed by 0.8 ms** |

Both controls reproduce their recorded figures, so the invocation is confirmed and the two arms are
attributable against them.

**Numerics, and why they have to be read at two chunks.** At `--tokens 128` the state arm reproduces
chunk 0's output **word for word** (0 of 393,216 words in tokens 0-63, i.e. the intra-chunk path is
untouched), and the state after two chunks differs by 5.02e-2 = **1.449e-05 of max |state|**; the
full arm by **2.599e-05**, with 2,976 words of chunk 0 moved by the dot matrix's own reassociation.
That is the 2^-18 hi/lo class stage D already runs at, twice compounded - i.e. the conversions are
arithmetically right.

At the production 16,384 tokens the bench's **synthetic signal overflows**: the state grows from
0.1 to a max of 3,466 in two chunks and reaches `inf` over 256 in *both* kernels, so the
word-for-word control is not a numerics test at that length and the earlier `inf` deltas are the
recurrence's conditioning, not a kernel defect. The 44.61 / 44.45 ms timings are still valid - they
are the same shape the recorded control was taken at - but nothing about precision may be read off
them. **Correctness for this arm comes from `--tokens 128` and from the engine's KLD gate.**

**What the miss is and where it points.** The state update converted to 9.46 ms, not the 2.78 the
price predicted: 77.3 GFLOP at **8.1 TF, 3.4x worse than stage D's own 27.8 TF in the same block**.
The dot matrix landed at 6.71 ms against a predicted 5.56 (fine). So the deviation is entirely in
the one phase whose fragment pattern differs from stage D's: it reads **both** operands transposed
out of shared (`key_shared[row][dim]` as A, `vnew_shared[row][col]` as B) against stage D's one
operand transposed, and its B reads are 2- to 4-way bank conflicted at `vnew_stride = v_cols + 1`.
Per rule 25 that is a bug report about *this implementation* before it is a verdict on the tensor
pipe: stage D proves 27.8 TF is reachable in this 16-warp, 1-block shape, so the next arm is the
state update's operand layout (a transposed `vnew` stage, or a padded `vnew_stride`), not the idea.

## 3. The arm

`gdn_prefill` + a second entry point `gdn_prefill_mma` in the same cubin, chosen by
`INFERNO_GDN_MMA` (default off), on the shipped chunk-64 shape.

- **state update**: `S = S * e^cum[63] + k_decayed^T v_new` as `m16n8k16` bf16 hi/lo, M = 128 key
  dims, N = 64 value columns, K = 64 chunk rows, 16 warps as 8 m-tiles × 2 column halves. The row
  scale `e^(cum[63]-cum[row])` moves to the A side (it is a per-row scalar on the key tile), and
  the per-thread `expf` that recomputed it 512 times a row is hoisted to a 64-entry table.
- **dot matrix**: `k.k^T` and `q.k^T` as two accumulators over the same B (the key tile
  transposed), then the same triangular select and the same two `expf` row/column scalings the
  shipped epilogue applies, so `row_out` holds the same 4,096 numbers.
- **gate**: arithmetic changes → **KLD ≤ 0.05568** (rule 20), control 0.05493 / 92.20 % / 0.00679,
  shipped 0.05490, margin 0.00078. The substitution and the intra-chunk output are untouched, so
  the two reassociated contractions are the only source of movement.

## 3b. The gate: KLD passes, and by one unit in the fifth decimal

`tools/gdn-mma-kld.sh` (new), the recorded invocation — `--chunks 100 --kld-t 512`, no
`--context`, `INFERNO_SHARD_LOAD=1`, base `flashnext-bf16-base.kld`, 25,500 scored rows, one
process an arm, exclusive lock — differs only in `INFERNO_GDN_MMA`.

| | control (`ffma`, shipped) | arm (`tensor`) | delta |
|---|---:|---:|---:|
| **KLD mean** | **0.05490** | **0.05491** | **+0.00001** |
| KLD median | 0.01216 | 0.01193 | -0.00023 (better) |
| KLD p99 | 0.6524 | 0.6508 | -0.0016 (better) |
| KLD max | 9.2478 | 12.1438 | +2.896 |
| same top-1 | **92.35 %** | **92.35 %** | 0 |
| ln(PPL/base) | 0.00465 | 0.00465 | 0 |
| PPL | 3.2885 | 3.2885 | 0 |
| mean \|dlogp\| of the base top-1 | 0.11152 | 0.11176 | +0.00024 |
| scored prefill wall | 616 s | **595 s** | **-3.4 %** |
| scored, at 7.25 s/chunk | 725 s | 705 s | -2.8 % |
| cold expert fetches | 1,362,836 | 1,363,009 | +173 |

**The control reproduces the recorded shipped 0.05490 digit for digit**, so the two arms are
attributable (rules 16, 17), and the arm's cost is **0.00001 against a 0.00078 margin** — the bar
is 0.05568 and the arm sits 0.00077 inside it. `top-1` and `ln(PPL/base)` are unchanged; the
median and the p99 of the per-row KL are both *better*; only the single worst row moved. So the
reassociation of the state update and the dot matrix is quality-neutral at the resolution this
harness can see, which is what §2b's 1.4e-05 / 2.6e-05 relative predicted.

The gate's own engine run is a second, independent speed datum: **616 → 595 s of scored prefill,
-3.4 %**, on 100 chunks of T=512. That is larger than the -2.5 % a rank-0 projection from the
bench gives (`DEVICE-REGIONS.md` §1: rank 0's scan 579.0 ms × 29.812/44.452 = 388.3 ms, i.e.
-190.7 ms of a 7,713 ms wall at leverage 1.0), because at T=512 the MoE pays more per token and
GDN is therefore a larger share of the forward. **Both are consistent; the four-card wall at chunk
16,384 has since been run and is §3c: -268.1 ms = -3.594 %.**

## 3c. The wall, measured (2026-12-15 01:44–02:09, exclusive lock, box idle, load 1.18 / 1.11 / 1.31
at the control and 1.30 / 1.71 / 1.70 at the arm, buff/cache 58 GB both, `forward: median` printed
for both, `outcome=reported`, fingerprint unchanged inside each run, 0 dropped launches)

The measurement §3b and `DEVICE-REGIONS.md` §1 both deferred, at the shipped shape and with its own
control (`WALL_SAMPLES=6 WALL_WARMUP=12 INFERNO_MICRO_BATCH=4096 INFERNO_LAYER_COST=1
INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=13 INFERNO_EVICT_POLICY=mass`, chunk 16,384 / walk
4,096 / context 262,144 / past 49,152 / split `17/11/9/11`, one process an arm, only
`INFERNO_GDN_MMA` differing):

```
tools/gpu-lock.sh env WALL_SAMPLES=6 ... INFERNO_EVICT_POLICY=mass [INFERNO_GDN_MMA=tensor] \
  tools/longwall.sh gdn-tensor-{control,wall}
```

| arm | wall median | p10 / p90 | t/s at chunk 16,384 |
|---|---:|---|---:|
| control (`ffma`, shipped) | **7,458.987 ms** | 7,454.535 / 7,466.145 | 2,197 |
| **`tensor`** | **7,190.918 ms** | 7,184.836 / 7,196.341 | **2,278** |
| delta | **-268.069 ms = -3.594 %** | no p10/p90 overlap | +3.7 % |

**The control is this tree's shipped wall, and that had to be established before the delta means
anything.** It reproduces `DEVICE-REGIONS.md`'s recorded **7,459.127** to 0.14 ms (0.002 %), with two
instrument variables that run did not have (`INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=13`, which
puts the event-pair attribution on recorded forward #14 — the second timed sample — instead of on the
cold first forward, whose half-shape table the hypershape log shows). The instrument is therefore
free at this shape, and the 3.29 % between 7,458.987 and the older **7,713.065** is the hyper-read
geometry change, not this environment.

**The GDN family and the scan, per rank** (device ms, one recorded forward, launch counts identical
in both arms so the delta is arithmetic and not a shape change):

| rank | GDN family ctl | arm | Δ | `gdn_prefill` ctl | `gdn_prefill_mma` | Δ |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 1,291.1 | 1,100.9 | -190.2 | **579.0** | **389.3** | **-189.8 (-32.8 %)** |
| 1 | 763.4 | 653.7 | -109.7 | 340.3 | 229.5 | -110.7 (-32.5 %) |
| 2 | 693.1 | 592.8 | -100.3 | 309.9 | 209.1 | -100.8 (-32.5 %) |
| 3 | 789.9 | 673.1 | -116.7 | 352.2 | 237.1 | -115.1 (-32.7 %) |
| **Σ** | **3,537.5** | **3,020.4** | **-517.0 (-14.6 %)** | **1,581.4** | **1,065.0** | **-516.4 (-32.65 %)** |

The control's scan reproduces `DEVICE-REGIONS.md` §1's 579.0 / 339.7 / 308.2 / 351.1 within 0.5 %,
and the per-rank -32.5 to -32.8 % is the isolated bench's **-32.9 %** (§2d) confirmed at engine scale
with the same 52 launches on rank 0. Nothing in the family other than the scan moved: the projections
are 517.6 → 517.2 ms on rank 0, i.e. flat.

**Why the wall took 268 ms when the record predicted 190.** The prediction was `rank 0's scan ×
29.812/44.452 = -190.7 ms at leverage 1.0`, and its premise is wrong: rank 0 is not the max rank
here, rank 3 is (7,429.5 ms against rank 0's 5,048.7). The wall follows the max stage, and that
stage took **-270.1 ms** (7,429.5 → 7,159.4): compute **-111.0 ms** (its own scan -115.1) plus
the hop **wait** 4,072.2 → 3,913.2 = **-159.0 ms**, because the three stages upstream of it are
faster, so the last stage waits less. The single-rank figure was a lower bound missing the wait term
- the arm removed work from the term that sets the makespan (`max`, rule 38), and the pipeline
carried the rest of the saving to the last stage for free.

## 3d. The default is the tensor form (operator decision 2026-12-15, rule 19 as amended)

Both gates reported, so `INFERNO_GDN_MMA=tensor` is what the engine binds when nothing asks for a
particular kernel. The change is three lines in `core/src/kernels/gdn.zig`'s `prefillEntryName`:
unset or empty now selects `gdn_prefill_mma`, `ffma` still selects the FFMA kernel the arm replaced
and is the escape hatch kept for a bisect, and `state` is untouched (the state update alone, which
no gate shipped). A value that is none of those still refuses with the error it always did.

`tools/gdn-mma-kld.sh` now passes **`ffma` explicitly** for its control arm. An empty value no longer
means the old kernel, so the script as it stood would have compared the arm against itself and
reported 0.05491 against 0.05491 as if it were a control (rule 16's failure mode, silently).

**The new control for the next lane, and it must not be lost:** the shipped wall is **7,190.918 ms**
(p10 7,184.836 / p90 7,196.341) = **2,278 t/s at chunk 16,384**, `outcome=reported`, with the
invocation in §3c and the only difference from that table's arm row being that `INFERNO_GDN_MMA` is
not set. The FFMA form it replaced reads 7,458.987 ms on the same tree, shape, split and policy, so
any later wall that lands on 7,459 has measured the escape hatch and not the default.

What this does **not** change: the kernel itself (identical cubin entry point, identical launch
shape, 52 launches a rank), the split, the walk, any other kernel, and any default of any other
family. The digests are not the gate here (rule 19): the arithmetic moved, and the KLD is the
number that judged it.

### Verified on the default path (2026-12-15 03:12–03:26, exclusive lock, binary rebuilt after the
flip at 03:13, `INFERNO_GDN_MMA` **not set**)

`tools/gdn-mma-kld.sh`'s tensor arm run, with `INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1
INFERNO_LAYER_COST_SKIP=13` added so the bound entry point is printed:

| | arm via `INFERNO_GDN_MMA=tensor` (§3b) | **default, variable unset** |
|---|---:|---:|
| KLD mean | 0.05491 | **0.05491** |
| KLD median / p99 / max | 0.01193 / 0.6508 / 12.1438 | **0.01193 / 0.6508 / 12.1438** |
| same top-1 | 92.35 % | **92.35 %** |
| mean \|dlogp\| of the base top-1 | 0.11176 | **0.11176** |
| ln(PPL/base) / PPL | 0.00465 / 3.2885 | **0.00465 / 3.2885** |
| cold expert fetches | 1,363,009 | **1,363,009** |
| kernel bound | `gdn_prefill_mma` | **`gdn_prefill_mma`** (family table, rank 0) |
| verdict | AT OR ABOVE THE BAR, 0.00077 inside | AT OR ABOVE THE BAR, 0.00077 inside |

Every scored row, the fetch count and the entry point are the arm's, digit for digit: the flip
selects the kernel the gates judged, and does not merely resemble it. One number here is **not**
quotable and must not be: this run's scored prefill is 607 s against the arm's 595 s, because it
carries the per-launch event-pair instrument on one forward. The wall for the default is
**7,190.918 ms** from §3c, taken without that instrument.

**Not re-run after the flip: `zig build test`.** The one attempt compiled a tree that also carried
another lane's uncommitted `core/src/kernels/attention.cu/.zig` edits, so its 3 failures are not
attributable to this change, and one of them is the I-041 class failure `issue-101` documents as
present on both trees. That run printed `chunked prefill: recurrent state max|d| 2.400e-3 against
max|state| 1.233e-3` in its buffer; per `issue-101` a failure's message is the accumulated stderr of
the tests before it, so that line is not evidence of a failure - but it is 4 orders larger than the
1.4e-05 / 2.6e-05 relative the arm's reassociation measures, so a clean-tree suite run is owed before
anyone treats the core suite as a gate on this default. **It was run, and it was red: §3e.**

## 3e. The default was launched at shapes it was not built for, and the fix is a shape gate

The suite the flip was owed came back with three red GDN tests, all of them the same mistake:
`prefillEntryName` returned `gdn_prefill_mma` for **every** shape, and the tiny fixture is not the
production geometry - it is 2 key heads of 16 and 6 value heads of 16 (`tests/golden/tiny/config.json`,
`linear_num_key_heads` 2 / `linear_key_head_dim` 16 / `linear_num_value_heads` 6 /
`linear_value_head_dim` 16), against the checkpoint's 16 x 128 and 48 x 128. The state update runs
`M = 128` key dimensions as eight m-tiles and **writes every one of them**, and a block owns 64 value
columns, so at the fixture's shape it wrote outside its own state tile.

**The gate is the geometry, and deliberately not the length.** `prefillServes` now requires
`k_head == 128`, `v_head == 128`, 16 key heads and 48 value heads; `prefillEntry` returns the
asked-for arm when the shape is its own and `gdn_prefill` otherwise - the same selection
`attention.zig` makes for `indexer_block_scores_tc`. The length is out of the gate because it was
**measured** rather than assumed: `tools/bench/gdn_prefill_shape.cu --control --tokens N` compares the
tensor form's `out` and `state` against the FFMA form's own bytes at the production heads, and at
1, 12, 63 and 64 tokens the state agrees to **1.8e-05 of max|state|** with no non-finite word (the
chunk remainder is masked exactly as the FFMA form masks it). So a real prompt that is not a multiple
of 64 keeps the tensor form, which a length-shaped gate would have silently taken away.
`test "the tensor-pipe prefill serves the checkpoint's geometry and no other"` pins the condition.

**The gate run, `tools/gpu-lock.sh bash tools/gate.sh` at `c2532c1`:** `zig fmt`, both core builds,
`zig build abi`, `zig build test` with guard bands (**164 s, every shard green** - the three GDN
tests included), `cargo fmt`, `cargo build`, `cargo clippy -D warnings`, and `cargo test
--workspace --release` **138 passed / 0 failed**. The one red is
`host/tests/real_layers.rs:1373 the_staged_layers_bind_real_bytes_and_match_the_f32_oracle`, the
routed-expert tier assertion - and it **reproduces identically with `INFERNO_GDN_MMA=ffma` on the same
binary** (rel_rms 1.000e-2 against 1.011e-2, same line, same message), so it is independent of the GDN
kernel. It is the red `NIGHT-LEDGER.md` already records under "A pre-existing red in the full gate at
HEAD, so nobody blames their own change", and `real_checkpoint_gate.py`'s own docstring records the
same test as 3-of-5 under concurrency (I-043's free-VRAM class).

**The config layer, so nobody re-opens it:** `INFERNO_GDN_MMA` needs no `FOREIGN_VARIABLES` entry,
because `prefillArm` reads it with a literal `getenv("INFERNO_GDN_MMA")` and `host/build.rs` scans for
exactly that pattern into the generated `CORE_VARIABLES`, which `config.rs` unions in - the "single
landing" its own comment promises. `INFERNO_INDEXER_MMA` does need one (it is read through
`scores_variable`, so the scan cannot see it) and is registered in the same commit; the foreign-variable
test passes on the run above.

**The production path is unchanged, and the wall was not re-taken.** A KLD on the shape-gated default
at the recorded invocation (binary 05:03:20, core stamp `6cf50f5972015c3b`, `INFERNO_GDN_MMA` unset)
reads **KLD mean 0.05491**, median 0.01193, p99 0.6508, max 12.1438, same top-1 92.35 %, mean |dlogp|
0.11176, ln(PPL/base) 0.00465, 1,363,009 cold expert fetches - every digit the recorded arm's - and its
family table prints **`name=gdn_prefill_mma`**, i.e. the gate selects the same entry point for the
production shape that the 7,190.918 ms wall and the 0.05491 KLD were taken with. The wall itself was
**refused rather than re-taken**: by then the indexer's default flip had landed in `core/src`, so
`perfbench` stopped at `stale-binary: this binary was built from core stamp 6cf50f5972015c3b, but
core/src is now f44f901b9074c95c`, and `INFERNO_ALLOW_STALE` is never for a number that will be
reported. **7,190.918 ms stands as this shape's wall**; the re-wall belongs to the next relink.

## 4. The other half of the family: the projections (2,131.3 ms of cluster device, 13.5 %)

`gemv_q8_rows_mma32_staged` carries the four GDN input projections and is the largest *sub-region*
of the family: 2,131.3 ms over four ranks, 3.66 µs/token/layer, 779.7 ms on rank 0.

- **It is not GEMV-shaped.** It issues an int8 `mma.m16n8k32` (`IMMA`) over a 64-output-row ×
  64-token tile with an int32 accumulator per 32-block, 7 blocks/SM at 72 regs and 28 warps
  (`DEVICE-REGIONS.md` §1's measured occupancy table). Its shape is a GEMM.
- **Its rate is 26.8 TFLOP/s** (12.44 TFLOP over the 9 GDN layers a rank at chunk 16,384, arm 2a of
  `compute-gap.md`), which is **49.4 % of the 54.33 TF its own instruction can issue** and 12.2 % of
  the `m16n8k32` rung's 219.37 TF that is now the default.
- **It is not DRAM-bound**: the isolated launch of exactly this shape measures **25.9 ms against a
  33.7 ms all-DRAM floor** for its own 15.1 GB of operand traffic - 23 % *below* the floor, so the
  32 MB L2 is serving the weight sweep (`compute-gap.md`, "Arm 2's discriminator").
- The one measured gap left in it is **context, not the kernel**: the same kernel runs at 33.2 TF
  standalone and 23.2 TF inside the forward, i.e. **~165 ms of the family is L2 the forward does not
  get** because 108 other launches sit between the projection calls. That is a scheduling question
  and it is host-side.

So the projections are **1.7× off their own instruction's ceiling, not 2× off their roofline**, and
the arm that plain numbers call for is the one `compute-gap.md` already named (the staged double
buffer, which is built). No arm is spent here.

## Provenance

Roofline from `core/src/kernels/gdn.cu`'s own issue counts and the ceilings already measured on this
box (23.7 TF f32 FFMA, 55.73 TF bf16 `m16n8k16`, 448 GB/s, 13.8 TB/s shared). Phase shares from
`compute-gap.md:737`'s ablation; stage-D's in-situ 27.8 TF from the same table (154.5 GFLOP /
5.56 ms). The projection rates are `compute-gap.md`'s two measured arms. No counter was read: the
box refuses `ncu` (`ERR_NVGPUCTRPERM`).
