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
