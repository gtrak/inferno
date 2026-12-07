# I-149 — the untiled M dimension: `ple_project_bf16` 3.54× and `indexer_project` 4.65×, 0 ulp

Lane C, worktree `slot-5`, base `c8f1c7e`. **Not committed** — patch `/tmp/laneC-untiled-m-dimension.patch`.
Measured on cards 1–3 (`CUDA_VISIBLE_DEVICES=1`); no wall was taken (the orchestrator owns it).

## 0. What the two families were doing

Both kernels held **one output element per warp or per thread**, so the weight matrix was read once
per token row. At the shipping 512-token chunk that is the whole story:

| family | shape per launch | weight | read once per token row | = DRAM at 427 GB/s | measured |
|---|---|---:|---:|---:|---:|
| `ple_project_bf16` key_proj | [512 × 10240 × 2560] | 52.4 MB | **26.8 GB** | 62.8 ms | 57.2 ms |
| `ple_project_bf16` value_proj | [512 × 2560 × 2560] | 13.1 MB | 6.7 GB | 15.7 ms | 3.9 ms (L2: 13.1 MB fits in 32 MB) |
| `indexer_project` | [512 × 640 × 2560] | 3.3 MB | 1.7 GB | 4.0 ms | 4.0 ms (L2-resident, so it was *latency*: 2,560 serially dependent steps per thread) |

So `ple_project_bf16`'s two launches (**61.3 ms, matching the board's 61.3 exactly**) were
re-reading their own weights, and `indexer_project` was a single dependent accumulator chain with
two loads per step. Achieved rates against the f32 FFMA peak (23.7 TFLOP/s):

| | before | after |
|---|---:|---:|
| key_proj | 0.47 TFLOP/s = **2.0 %** | 1.81 = **7.6 %** |
| value_proj | 1.74 = 7.3 % | 2.74 = 11.6 % |
| indexer_project | 0.42 = **1.8 %** | 1.95 = **8.2 %** |

`ple_project_bf16`'s own compute roofline is **1.42 ms** for the pair; it was taking 61.3 ms.

## 1. The change

One idea, applied twice: **tile the M (token row) dimension inside the warp/thread** so each weight
element loaded is applied to several rows, and the tile's accumulators give the contraction the
independent chains a single accumulator never had.

- `ple.cu`: `ple_project_tiled_body` with `ple_row_tile = 4`, plus `ple_project_tiled`,
  `ple_project_bf16_tiled`, `ple_project_bf16_rows_tiled`.
- `attention.cu`: `indexer_project_tiled` with `index_row_tile = 16`.
- `ple.zig` / `attention.zig`: register the tiled entry points and **dispatch on whether `rows`
  fills a tile**; below that the untiled kernel runs.

The tile width is measured, not chosen:

| `ple_row_tile` | key_proj | value_proj | note |
|---:|---:|---:|---|
| 2 | 28.82 ms (2.0×) | 2.93 ms (1.3×) | weight reuse too small |
| **4** | **14.82 ms (3.9×)** | **2.45 ms (1.6×)** | activation tile 4 × 2560 f32 = **40 KB, fits L1** |
| 8 | 16.72 ms (3.4×) | 3.76 ms (1.0×) | 80 KB tile, L1 thrashes, the win collapses |
| 16 | 30.15 ms (1.9×) | 6.42 ms (**0.6×, a regression**) | x re-read from L2 |

`index_row_tile`: 4 → 1.94 ms, 8 → 1.06, **16 → 0.86**, 32 → 1.07. Its activation rows are bf16 and
its block is 128 threads, which is why it prefers a wider tile than the PLE path.

### Why the dispatch is not optional

The slot loop is unrolled and **predicated**, so a launch with `rows` smaller than the tile pays the
tile's instruction count for one row's arithmetic. The indexer's decode path is exactly `rows == 1`
(`attention.zig` asserts it in the cost test), and shipping the tile unconditionally **failed both
indexer cost gates** — steady state 4,612 µs/token against a 2,900 limit — with the kernel 4.65×
*faster* at chunk shape. The dispatch fixes it and the two arms are bit-identical, so it is a cost
decision only.

## 2. Exactness: 0 ulp, so no KLD arm is owed

Nothing is re-associated. Each output's sum is still `i = lane, lane + 32, …` in increasing order
followed by the same `__shfl_down` tree (or, for the indexer, `total += a.x*b.x + a.y*b.y` over `base`
in increasing order followed by the same tail). The tile changes which rows a warp holds and how many
times a weight element is read; it never touches the order of a sum. No activation is quantised.

Measured, not argued — the tiled entry point against the untiled one it replaces, at the three
shipping shapes, **6,934,080 elements**:

| case | elements | differing bits | worst abs |
|---|---:|---:|---:|
| ple key_proj [10240, 2560] | 5,242,880 | **0** | 0.000e+00 |
| ple value_proj [2560, 2560] | 1,310,720 | **0** | 0.000e+00 |
| indexer [640, 2560] | 327,680 | **0** | 0.000e+00 |

The same harness reproduces bit-identity on a second run and after the timing loop has run, so the
equality is not an artifact of a cold first launch.

## 3. Gates

`zig build test` on the patch: **12 `kernels.moe.*` + 1 `model.loaded`, and nothing else** — the
identical failure set to the same suite on the tree **with the patch stashed** (12 + 1). Those are
pre-existing and unrelated (expert tier / real-checkpoint skips on a busy box). No
`kernels.ple.*` or `kernels.attention.*` failure remains, and `zig fmt --check` and
`tools/invariants.py` are clean.

One process failure worth recording: the first cut of this patch shipped `ple_row_tile = 4` in the
kernel and left `project_row_tile = 16` mirrored in `ple.zig`, so the launcher asked for one row tile
while the kernel covered four and **row 4 of 5 was never computed**. The existing bit-identity test
(`the row-batched bf16 projection is bit-identical to one launch per row`) caught it by name. A
mirrored constant is a contract; the test suite is the only thing that checks it.

## 4. What this is worth, and what is left

| | before | after | × | saved |
|---|---:|---:|---:|---:|
| `ple_project_bf16`, 2 launches | 61.09 ms | 17.26 ms | **3.54** | 43.8 ms |
| `indexer_project`, 12 launches | 48.0 ms | 10.3 ms | **4.65** | 37.7 ms |
| **both** | **109.1 ms** | **27.6 ms** | **3.95** | **81.5 ms** |

In the board's units: those two families go **218 → 55 µs/token**, and the patch removes **6.2 % of
the 1,315 ms device** (before the f32x family, which is untouched — see §5).

Still on the table, in payoff order:

1. **`ple_project_bf16` is still 10× off its own 1.42 ms roofline** (14.8 ms). The remaining term is
   the *activation* re-read once per column block — an L2 term, since the weight no longer repeats.
   A shared-staged tile over (rows × columns) would take it, and `gemm_bf16`'s `m16n8k16` tiling is
   the starting point.
2. **bf16 HMMA would take both to the tensor pipe**, but it quantises the activation operand, so it
   owes a KLD arm and we hold **0.0006 of headroom** (0.05507 against 0.05568). The 2-term split
   that shipped on the shared expert (5.475e-6 vs the FFMA path's 1.054e-6, 91× inside its gate) is
   the precedent to reuse — and it is still a KLD arm before it defaults. **Not attempted here.**
3. The indexer at 1.95 TFLOP/s has the same shape of remaining term as (1).

## 5. `gemv_q8_rows_mma_f32x` — measured, and not what the board's label suggests

154.3 ms in 756 launches (0.204 ms each). It is **not one launch per head**: the launcher
(`gemv.zig:2029`) issues `grid = (n / q8_mma_rows, ceil(rows / q8_mma_tokens))` with
`q8_mma_rows = q8_mma_tokens = 64`, so one launch already covers **all output columns and all token
rows** of one weight matrix. The 756 is the graph's — one **dense projection** per launch across 48
layers — not the kernel's tiling.

So the two levers the brief asks about do not exist for it in this tree: there is no head dimension
in the grid to group, and M is already tiled. Grouping launches could only come from **batching the
weights of several projections into one launch**, which is a load-time layout change (the expert
path's gate/up grouping works because those two projections share a slab and an owner table); that
is a project, not a lane, and I did not start it.

What that family would need first is a price per launch against its own tile ceiling: at 0.204 ms
and `n / 64 × ceil(512/64) = n/64 × 8` blocks, whether it is launch-bound or MMA-bound is not
decidable from the audit's aggregate, and the honest statement is that **I did not measure it**.
