# The indexer's block scores: the context-linear term, priced before it is built

Lane, 2026-12-15. Component: `indexer_block_scores` — **1,771.8 ms of cluster device (11.2 %),
768 launches, 2.307 ms a launch**; the indexer family is 2,189.7 ms (13.9 %). Per indexed layer
ours is **49.9 ms** against the competitor's **24.75 ms (2.02×)** (`DEVICE-REGIONS.md` §4).

It is also the term that *grows*: 16k → 262k context the kernel goes **29.3 → 213.3 ms (7.28×)**
inside an indexer family that goes 4.62×, and along with attention (2.01×) and the row gather
(2.60×) it is **37 % of device time at 262k and 79 % of the device-time growth**. Every term whose
input is the chunk is flat (≤ 1.2×) and routed MoE falls (0.92×). So this kernel is the one that
decays a long read.

This file is the price, written before the build (rule 14). The measurement and the verdict are
appended below it; **nothing here is a result.**

---

## 1. What the shipped kernel does, and what it costs

`attention.cu:indexer_block_scores`, production shape (rows 256 a launch, each group
`count` blocks, `index_heads` 4, `index_dim` 128, 128 threads):

```
score[row][block] = clamp0( sum_h clamp0( q[row][h] . pooled[block] ) / sqrt(128) )
```

One warp per block, one CTA per 16 blocks × 4 rows. The warp loads the block's key pair once per
`(warp, block, dim-pass)` and dots it against 4 rows × 4 heads held in registers, then does **16
warp reductions** (`warp_sum_to_lane0`, five dependent `SHFL.DOWN` + `ADD` stages each) to turn
16 per-lane partials into 16 scores.

| quantity | value | source |
|---|---:|---|
| dots a launch | 256 × count × 4 = **16.78 M** | shape |
| MAC a launch | 16.78 M × 128 = **2.147 G** (4.295 GFLOP) | shape |
| achieved | 1.86 TFLOP/s at 2.307 ms = **8.0 %** of the 23.3 TF f32 FFMA peak | 1,771.8/768 |
| issued key bytes | 1.07 GB a launch (each key read once per 4 rows) | bench |
| warp instructions | ~4,320 per (warp, block) → 70.8 M → **186 µs** issue floor | count |

**The kernel is at 8 % of its own issue floor and 8 % of the FFMA pipe, and the measured cause is
not either pipe.** The family's bucket table puts **45.9 %** in the per-dot warp reduction, and the
one instrument that removes it (`ix_scores_no_reduce`, same loads, same FMAs, no shuffle tree) takes
the 4-row arm **2.719 → 1.526 ms**. The bytes are ruled out from the other side: pointing every block
at one key address changes nothing measurable (**−0.7 %**), so the 1.07 GB of issued key reads is
served without cost and an arithmetic-intensity roofline was the wrong reading. What is left is the
five-stage dependent shuffle tree: 16 of them a warp-block, ~300 cycles of latency each.

## 2. The two candidates, both priced

### Route B — one lane per dot (kills the shuffle reduction)

Each lane sums a whole 128-deep dot, so the 16 reductions become 3 register adds.

- **Ceiling: 1.78×** (2.719 → 1.526 ms), measured, not modelled — the no-reduce arm *is* route B
  with its access pattern left alone.
- One lane per dot means one key value and one query value per FMA slot. The 32 lanes of a warp
  scoring 32 different dots of one block read `key[dim]` as a **broadcast** (free) but `q[(row,head)][dim]`
  as a 32-line, 32-sector gather: 4 KB of L1 traffic for 256 B used. Staged transposed into shared
  instead, the warp needs **2 wavefronts per dim** (`LDS` key broadcast + `LDS` 32 consecutive
  query floats) for 32 MAC: `16.78 M dots / 32 × 128 dims × 2 = 134 M` wavefronts ÷ 95.3 G
  wavefronts/s = **1.41 ms** — 2.0× at best, before the transpose itself, which has to be staged
  per CTA and read 16,384/`blocks-per-CTA` times.
- **Prediction: 1.4–1.8×**, LDS-issue bound.
- Another summation order (one lane walks the 128 dims consecutively instead of 64 float2 pairs
  across 32 lanes), so it owes KLD.

### Route A — bf16 tensor-core block scores (the competitor's mechanism, one step cheaper)

It is the same object as `qsa_block_scores_tc`, with one difference the arithmetic hands us:

> **Both operands are already bf16.** `queries` and `pooled` are `__nv_bfloat16` today; the shipped
> kernel converts them to f32 and FFMAs. A bf16 product is *exact* in f32 (9 × 9 significand bits ≤
> 24), so `m16n8k16.bf16.bf16.f32` has the same product set and an f32 accumulator — **the only
> change is the summation order.** The competitor needs 3×TF32 because their operands are f32; we
> do not, which is a 3× on the FLOP side of the same idea.

The form that matters here is not the obvious one, and the two constraints are the reason:

1. `relu` is per head, so the four head dots cannot be folded into one 512-deep contraction. Each
   head must be a separate accumulator.
2. If the block index is the MMA's **M** extent and the query is its **N**, then a C fragment's
   lane holds `(block = lane/4, column = 2*(lane%4))` — and the four heads are four fragments over
   the *same* `(block, column)`, so `sum_h relu(C_h)` is **a register add in one lane, no shuffle
   at all**. The resident operand is then the query: 8 rows × 4 heads = 32 vectors, 128 dims each,
   spread 4 k-values a lane per k-step → **64 registers a lane**.

| quantity | value |
|---|---:|
| `m16n8k16` instructions a launch | 16.78 M dots / 128 dots an instruction = **1.048 M** |
| **floor at 55.73 TF** | 4.295 GFLOP / 55.73 TF = **77.1 µs** (a launch) |
| floor vs the shipped 2.307 ms | **30×** |
| key traffic (16 blocks a tile, 64 rows a CTA → 4 row-CTAs) | 16,384 × 256 B × 4 = **16.8 MB** a launch |
| scores store | 16.78 MB = 2.1 M sectors = **22 µs** of store wavefronts |
| residency | 64 (B) + 16 (C) + 4 (A) + addressing ≈ 99 regs; 4,352 B shared → 2 blocks a SM |

**Prediction: 0.20–0.40 ms a launch over 768 launches = 160–310 ms of cluster device, i.e. 6–14×**,
against a 30× floor. Under 1.5× is a stop-and-report; this is not close to that.

### The prediction at both contexts, written before the arm

The kernel's work is linear in `count`, so the two contexts are two `count`s and the
prediction is one number with a thin launch-latency tail on the small one:

| | count (blocks a launch) | predicted ms a launch | predicted 768-launch total |
|---|---:|---:|---:|
| **16k context** (16,384 tokens, ratio 4) | 4,096 | **0.06–0.12** | **45–92 ms** |
| **262k context** (past 49,152 + one 16,384 chunk) | 16,384 | **0.20–0.40** | **150–310 ms** |

The 16k arm is the one that can miss: 4,096 blocks over `scores_tc_blocks_per_cta` 128 is 32
block slices × 4 row groups = **128 CTAs**, i.e. 1.8 waves of the 72 a 36-SM box holds, so its
per-launch number carries almost one launch's worth of tail that the 262k arm's 512 CTAs amortise.
If the 16k arm comes in above 0.12 ms while the 262k arm is inside its band, the cause is the wave
count and not the kernel - and the fix is a smaller CTA, which is a knob (rule 38), not a term.

Against the shipped kernel the family claim follows: `indexer_block_scores` 1,771.8 → 150–310 ms at
262k and the indexer family 2,189.7 → 570–730 ms, which is 13.9 % → 3.5–4.5 % of cluster device.

**The claim being tested is that this is the growth term**, so the number that decides it is the
*ratio of the arm's 262k column to its 16k column* against the shipped kernel's 4.62× for the
family and 7.28× for this kernel. A tensor form whose work is linear in `count` should show the
same 4× between those two columns; one that shows more is bound by something that grows faster
than the block count.

### Which the arithmetic favours

Route A by **4–7×**, and the reason is not the pipe but the operand ratio: route B removes a shuffle
tree and keeps the one-load-per-FMA structure that *caused* the kernel to need 1,700 ms; route A
contracts 16 dims × 16 blocks per operand fetch, so the same dots need 1.048 M instructions instead
of 70.8 M. Route B's ceiling is a measured number (1.78×) and route A's floor is arithmetic (30×).

## 3. KLD risk, stated as a prediction

The score changes only in its last bits: `2^-22`-class reassociation against the shipped ascending
f32 accumulation (the GDN MMA arm measured 1.4–2.6e-5 relative on a harder kernel and cost
+0.00001 KLD of a 0.00078 margin). The score is consumed by **one discontinuous thing**, the block
top-k, so the risk is not error in a value but a **flip in the selection**:

- relu makes every negative dot exactly `0.0`, so a large population of scores ties at zero and is
  already ordered arbitrarily (the sort key is `(score bits, block index)`). A reassociation can move
  a `0.0` to `+1e-7` and reorder that tie population. If at least `block_topk` blocks score positive
  the selected set cannot move; where the tie population fills the selection, the set was already
  index-arbitrary.
- **Prediction: KLD ≤ 0.0553** against the 0.05568 bar and the control 0.05493 / 92.20 % / 0.00679.
  If the flips are frequent enough to matter they will also show as a top-1 drop, which the gate
  prints.

Arithmetic changed, so this is a **KLD arm** (rule 20) and the shipped FFMA kernel stays the default.

---

## 4. The arms, and the gate

Build: a second entry point `indexer_block_scores_tc` in `core/src/kernels/attention.cu`, selected by
`INFERNO_INDEXER_MMA=tensor` (default `ffma` = the shipped kernel, byte-identical path). Served only
when `index_heads == 4 && index_dim == 128` — the checkpoint's shape; the golden fixture
(indexer dim 16) keeps the shipped kernel, so it is unaffected by construction.

Gate (the recorded condition, `tools/gdn-mma-kld.sh`'s invocation):
`--chunks 100 --kld-t 512`, no `--context`, `INFERNO_SHARD_LOAD=1`, exclusive lock, one process an
arm, only `INFERNO_INDEXER_MMA` differing. Bar **KLD ≤ 0.05568**.

Then the family at **both 16k and 262k context** (`INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1`),
because the claim is that this is the growth term: the win has to appear in the 262k column, not
only at 16k adjacent.

---

## 5. The measurements

All four arms are on the committed tree **`a2813af`** (`HEAD:core` `a1cf0a1…`, the GDN tensor-pipe
arm `3119581` included, so the control is the shipped 0.05490/0.05491 tree), one engine on the box
at a time through `tools/gpu-lock.sh`, blocking, `buff/cache` and load reported beside every wall.

Provenance, so a later lane can re-derive rather than trust: the binaries are
`target/release/{perfbench,qualitygate}` built at **03:26:35**, i.e. from `a2813af`'s `core/src`;
`3ce719f` (03:26:59) is docs-only and does not move the stamp. Every arm held
`gpu-lock: acquired whole box` with the busiest card at 2 MiB in use, and the arms are
`tools/longwall.sh <name> INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=4
INFERNO_MICRO_BATCH=4096` with `WALL_CONTEXT`/`WALL_PAST` per context and
`INFERNO_INDEXER_MMA=tensor` only on the arm.

| arm | wall median [p10, p90] | load at start |
|---|---:|---|
| 262k control | 7,190.538 [7,187.220, 7,192.787] ms | 1.42 1.56 1.55 |
| 262k arm | 6,291.252 [6,290.477, 6,291.916] ms | 0.61 1.14 1.43 |
| 16k control | 6,407.782 [6,406.923, 6,414.076] ms | 2.38 2.04 1.78 |
| 16k arm | 6,225.833 [6,225.207, 6,229.014] ms | 1.60 1.65 1.62 |

The p10–p90 spread is under 0.3 % on all four, so the 899 ms of the 262k pair is 15× the
spread, and the 182 ms of the 16k pair is 7× it.

### 5a. The kernel, isolated (`tools/bench/indexer_scores_tc.cu`, 20 iterations an arm, whole box)

Same inputs, same score buffer, both kernels, 256 rows a launch:

| arm | 16,384 blocks a launch (262k) | 4,096 blocks (16k) |
|---|---:|---:|
| `indexer_block_scores` (shipped) | 2.560 / 2.591 ms | 0.643 / 0.643 ms |
| `indexer_block_scores_tc` | **0.102 / 0.102 ms** | **0.031 / 0.031 ms** |
| ratio | **25.07×** | **21.02×** |
| the 77.1 / 19.3 µs MMA floor | 76 % of 55.73 TF | 62 % |

The prediction was 0.20–0.40 ms a launch at 16,384 blocks and a possible miss at 4,096; both arms
beat it, so the wave-count tail I flagged was not there. **The kernel reaches 76 % of the bf16
MMA instruction rate**, which is why the arm is 4× better than the 6–14× I predicted: the operand
path is 8 ldmatrix + 32 `mma` per 16-block × 8-row × 4-head tile, i.e. the tensor pipe is fed and
the key traffic (1.07 GB → 16.8 MB a launch) never becomes a term.

Numerics, on the same 4,194,304 scores at 16,384 blocks: **2,340,088 differ (55.8 %), worst
|a−b| 7.15e-07 against a mean score of 0.533 (1.34e-06 of the mean, 3.9e-07 relative to its own
score), and 0 of 264,430 exact zeros moved.** Reassociation moves the last two bits and never
crosses the relu boundary — which is the KLD risk priced in §3, measured before the gate ran.

### 5b. The gate: KLD (`tools/indexer-mma-kld.sh`, `--chunks 100 --kld-t 512`, no `--context`,
`INFERNO_SHARD_LOAD=1`, 25,500 scored rows, one process an arm, exclusive lock, only
`INFERNO_INDEXER_MMA` differing)

| | control (`ffma`) | arm (`tensor`) |
|---|---:|---:|
| **KLD mean** | **0.05491** | **0.05491** |
| KLD median / p99 / max | 0.01193 / 0.6508 / 12.1438 | 0.01191 / 0.6508 / 12.1438 |
| same top-1 | 92.35 % | 92.35 % |
| ln(PPL/base) | 0.00465 | 0.00474 |
| PPL | 3.2885 | 3.2888 |
| scored prefill | 602 s | 600 s |
| wall | 775 s | 774 s |

The gate is **0.05491 against the 0.05568 bar, 0.00077 inside, and the mean is identical to the
control digit for digit** — inside the reference's own two-run noise (the GDN arm moved
0.05490 → 0.05491; this arm moves 0.05491 → 0.05491). The median is *lower* (0.01193 → 0.01191),
top-1 is unmoved, and `ln(PPL/base)` moves +0.00009 while still inside their 0.00491. Predicted
≤ 0.0553; measured equal.

**The gate's own wall is not the speed claim and must not be read as one** (602 → 600 s): its chunk
is 512 tokens, where the prefill is dominated by weight traffic — 1,363,009 cold expert fetches
over 100 chunks — and the indexer is a low-single-digit share. A KLD run at T=512 is a quality
instrument. The speed instrument is 5a and 5c.

### 5c. The family at both contexts (6 samples + 12 warm-ups, `INFERNO_LAYER_COST` recording one
forward, `dropped=0 untimed=0` on every rank)

`layer cost kernel` per name, summed over the four ranks, one recorded forward:

| | 262k context, past 49,152 | | 16k context, past 0 | |
|---|---:|---:|---:|---:|
| | control | **arm** | control | **arm** |
| `indexer_block_scores` | 582.36 ms | **23.85** | 318.64 | **17.24** |
| launches (4 ranks) | 384 | 384 | 768 | 768 |
| **per launch** | 1,516.6 µs | **62.1 µs** | 414.9 µs | **22.4 µs** |
| **ratio** | | **24.42×** | | **18.49×** |
| `indexer_project_tiled` | 142.3 | 142.0 | 284.8 | 284.5 |
| `indexer_group_topk` | 48.7 | 48.5 | 79.6 | 79.6 |
| `indexer_expand` etc. | 5.4 | 5.3 | 10.8 | 10.8 |
| **indexer family** | **778.7** | **219.7** | **693.9** | **392.1** |
| **family ratio** | | **3.54×** | | **1.77×** |

**And the wall**, `tools/longwall.sh` chunk 16,384, 6 samples + 12 warm-ups, same shape both arms:

| | control | arm | delta |
|---|---:|---:|---:|
| 262k context, past 49,152 | 7,190.5 ms (2,279 t/s) | **6,291.3 ms (2,604 t/s)** | **−12.5 %** |
| 16k context, past 0 | 6,407.8 ms (2,557 t/s) | **6,225.8 ms (2,632 t/s)** | **−2.8 %** |

The wall saving at 262k (899 ms) is *larger* than the family's device saving (559 ms), so the arm
is not only cheaper, it is off the critical path sooner; the arm that gains 2.8 % at 16k gains
12.5 % at 262k, which is the shape the thesis predicted — **the win is in the growth term.**

### 5d. The growth column, stated as its own number

Per launch, the shipped kernel goes **414.9 → 1,516.6 µs (3.66×)** from the 16k arm to the 262k
arm and the tensor kernel goes **22.4 → 62.1 µs (2.77×)**. The arm grows *sublinearly* because
its 16k arm is wave-limited (128 CTAs) while its 262k arm is 512, so the fixed dispatch cost that
dominates the small shape is amortised at the large one. The shipped kernel's 3.66× is the term
this lane exists to remove, and at 262k it is now 62 µs a launch against a 24.4× larger
competitor-of-ours gap.

**Caveats, stated because they bound the claim.** (a) The two contexts are not one variable
apart: the 16k arms report `slices=4` and the 262k arms `slices=2`, so the launch counts differ
(768 against 384) — the comparison that is controlled is control-vs-arm *within* a context, and
the 16k↔262k columns are two different arm shapes, as the brief asked for and not a
single-variable experiment. (b) The 262k pair's starting loads were 0.61 and 1.42; a 12.5 % wall
difference is outside that, but the loads are recorded rather than argued. (c) The family table
and the rank totals come from different forwards (the table is the one recorded forward), so the
share-of-device arithmetic is quoted from the family totals only.

### 5e. What is not done

- **`tools/gate.sh` is red on three GDN tests on this tree, and none of them is this change:**
  `kernels.gdn.test.gdn kernels match the CPU reference at every tested length`,
  `kernels.gdn.test.one gdn_prefill and repeated gdn_decode agree at every position` and
  `model.tiny_check.test.a chunked prefill lands at absolute positions and carries the recurrence`
  (gdn at the model's head dimensions). 373/394 tests pass; every attention and indexer test does
  (the indexer's own oracle rows print `set_difference 0`, `list_order 0`). The failures are in
  `gdn.cu`/`gdn.zig`/`tiny_check`, which this lane did not touch, and they predate its commit. They
  are reported, not fixed here: the GDN lane owns that code and the tree cannot go green until it
  looks.

- **The arm is not the default.** It clears its gate and is 24× faster on the term, but shipping a
  default needs the orchestrator's call, not this lane's: the flag stays `ffma` and the shipped
  launch is byte-identical.
- The 262k arm's 62.1 µs a launch is measured over launches whose block count *walks* (12,288 → the
  group's last) rather than the bench's fixed 16,384, so its floor is not the bench's 77.1 µs and
  the two must not be divided; what the pair says consistently is the ratio to the shipped kernel
  (24.4× in the engine, 25.1× in the bench). The remaining term inside the arm is the score
  **store** (16.78 MB a launch at the bench shape, 4-sector wavefronts) and the two
  `__syncthreads()` a tile, neither of which is priced here.
- `indexer_group_topk` (48.7 ms at 262k, 114.6 ms cluster in the shipped 768-launch table) is
  untouched and is now **2×** `indexer_block_scores` in the same family — it is the next kernel in
  this term, not a knob on this one.
