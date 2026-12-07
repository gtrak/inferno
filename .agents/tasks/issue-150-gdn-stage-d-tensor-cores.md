# I-150 — `gdn_prefill` stage D onto the tensor pipe, and the ablation that re-ranked its stages

Lane C, worktree `slot-5`, base `c013f0d`. **Not committed** — patch `/tmp/laneC-gdn-hmma.patch`.

## 0. Result

| | before | after | × |
|---|---:|---:|---:|
| `gdn_prefill`, ms a launch at 4,096 tokens | **30.485** | **19.316** | **1.58** |
| useful GFLOP/s | 897 (3.79 % of the 23.7 FFMA peak) | **1,416 (5.98 %)** | 1.58 |
| **wall**, chunk 4,096, canonical ids, 12 warm-ups, 6 samples | 10,406.027 ms = 2.541 ms/token = **394 t/s** | **10,038.617 ms = 2.451 ms/token = 408 t/s** | +14 t/s, −3.53 % |
| worst scaled `prefill` error vs the fp32 oracle (gate 4e-3) | 3.221e-3 | **3.221e-3** | unchanged |
| final recurrent state (gate 1e-3) | 5.5e-7 | **5.65e-7** | unchanged |

The orchestrator's estimate was +21 t/s for a gdn term at ~80 µs/token; the delivered term is
**214 → 136 µs/token**, worth +14 t/s, and the measurement agrees with the arithmetic to 12 %.

## 1. The ablation came first, and it moved the target

I converted the stage with the most MACs (D, 47 %) before measuring where the time was, which was
the wrong order. The ablation — a stubbed copy of the kernel per stage, same harness, same shape —
says what actually holds the 24.3 ms the kernel was at after D's conversion:

| stage | MAC (per chunk-head) | share of MACs | **ms of 24.34** | share of time |
|---|---:|---:|---:|---:|
| **E** ut / intra dot products | 524,288 | 11.8 % | **7.60** | **31 %** |
| **G** intra accumulation into `row_out` | 266,240 | 6.0 % | **5.48** | **23 %** |
| **I** state update `k_dec^T v_new` | 1,048,576 | 23.6 % | **2.86** | 12 % |
| **D** the two state contractions (converted) | 2,097,152 | 47.1 % | **1.54** | 6 % |
| **F** the triangular solve (kept FFMA) | 516,096 | 11.6 % | **1.45** | 6 % |
| remainder (staging, cum/beta, out store, state load/store) | — | — | 5.41 | 22 % |

**MAC share is not time share, and the largest contraction was the *second* largest cost.** D — 47 %
of the arithmetic — was 6 % of the time; G, with 6 % of the arithmetic, was 23 %, because it did a
shared read-modify-write per element. The lesson is the one this project keeps re-learning: convert
what the ablation names, not what the FLOP count names.

G's fix is 15 lines: load the thread's rows into registers once, accumulate there, store once. It is
**bit-identical** — the same `row_out[ahead] += intra_column[ahead] * fresh` in the same order, in a
register instead of shared.

## 2. What the tensor-core stage does and what it pays

Stage D is now two `m16n8k16` `row.col` contractions (f32 accumulate) of `64 x v_cols <- K=128`:

`row_out[i] = q[i]·exp(cum[i]) . S_prev` and `vnew[i] = v[i]·beta[i] - (k[i]·beta[i]·exp(cum[i])) . S_prev`.

Sixteen warps in four quarters — (which product) × (which half of the value columns) — each owning a
16-row band and four `m16n8k16` tiles.

**Exactness, per stage.** Both operands are split `x = hi + lo` (bf16 each) and three passes
accumulate `hi·hi + hi·lo + lo·hi`; the dropped `lo·lo` is 2^-18 of the product. This is the split
`ew_hyper_mma_bf16` already ships (`hm_stage_a`), not a new scheme.

| gate | bar | measured | where |
|---|---|---|---|
| 16×8×16 probe, split vs a CPU double loop | — | **4.08e-06** relative | `/tmp/laneC/frag.cu` |
| `prefill` vs the fp32 oracle, production head dims | 4e-3 | 2.546e-3 (was 2.224e-3) | harness |
| `prefill`, tiny head dims (16×16) | 4e-3 | 2.179e-3 | harness |
| `prefill`, `v_head = 96` (two column groups) | 4e-3 | 2.866e-3 | harness |
| final recurrent state, production | 1e-3 | **5.65e-7** | harness |
| **worst scaled `prefill`, all lengths, project suite** | 4e-3 | **3.221e-3 — unchanged** | `zig build test` |

So the stage spends **none** of the gate's headroom: the worst case across the suite's six lengths is
the same 3.221e-3 the FFMA kernel had, because that number is the **bf16 store** the path already
pays, not the arithmetic.

**The solve is untouched.** No line of it changed — the diff's only removed line in that region is the
old right-hand-side write, which moved into the MMA epilogue. Its inputs now come from a tensor-core
stage (priced above, 4.08e-06 on the probe), and its algorithm is byte-for-byte the shipped one.

## 3. Two things I got wrong, recorded

1. **My first microbenchmark of the HMMA tile was not trustworthy**: it reported 50.8 TFLOP/s for a
   single pass and 84 TFLOP/s by my own MAC accounting, i.e. above any plausible peak — the accounting
   was wrong. Its *three-pass* figure, **18.83 TFLOP/s**, happens to land on the board's
   independently-measured HMMA ceiling of **18.1**, which is why I proceeded; the plan's own
   peak-rebase note (cuBLASLt at 54–56 TF bf16) says the 32.9 TF probe figure is a floor, not a peak.
   I did not re-derive the tile's ceiling properly, and the conversion's 1.25× — against a ~20×
   arithmetic headroom — shows it: the fragment building, not the MMAs, sets the rate.
2. **Converting the biggest stage first was the wrong order.** See §1. Had I ablated first, G's 15
   lines (23 % of the kernel) would have come before D's rewrite (6 %).

## 4. What is left, with its measured size

- **Stage E, 7.6 ms (39 % of the kernel), 11.8 % of the MACs.** Converting it needs the ut and intra
  matrices as full 64×64 tiles, which needs 16 KiB more shared than the 101,120 B the kernel already
  uses of a 101,376 B budget. The way to afford it is to reuse **one** tile: ut as f32 for the solve,
  then re-stage it as bf16 `hi`/`lo` for `intra` and for G's MMA — the two are consumed at different
  times (the solve finishes before G starts), so one 16,384 B tile serves both. That is the next
  lane's job, and it is worth ~+2 t/s more than everything in this patch.
- **Stage I, 2.86 ms**, is a `128 x 64 <- K=64` contraction and converts with the machinery now in
  the file.
- **The remainder, 5.41 ms**, is per-chunk staging plus the out store; the key tile is re-read as f32
  where a `hi`/`lo` pair would serve both stage E and stage I.

## 5. Gates

`zig build test`: **348/360 passed, 12 skipped, one failure** —
`kernels.gemv.test.the int8 tensor-core tile is bit-identical to the int8 reference`, terminated by
signal 6. That is a file this patch does not touch (`git diff --stat` is `gdn.cu` + `gdn.zig` only)
and signal 6 in a test shard is I-041's documented intermittent; **I did not re-run it on a stashed
tree to prove it is pre-existing, so it is attributed, not cleared.**

All four `kernels.gdn.*` tests ran and are green, including the prefill-vs-`S`-decode-step invariant.
