# PLE projection: the two terms ncu named, both cut byte-identically

Lane L7 (slot-15), 2026-12-16. Target family: `ple_project_bf16_block`, 212.7 ms on
rank 0 = 7.3 % of its 2,899.9 ms compute. Result: **1.226×** on the bench at the engine
shape, all 52.4 MB of output words bit-identical, engine digest
`58d29f013e3f87df` × 2 at 16,384 / walk 2,048.

## Where the time was

ncu on `ple_project_bf16_block` at the engine shape — rows 1,024 (one `run_tile_tokens`
tile), K 2,560, N 10,240 (key) / 2,560 (value), 320 × 32 blocks at tile 32 × 32,
512 threads, 128 registers, 36,864 B shared, **1 block/SM (33 % occupancy)**:

| metric | before | after grid swap |
|---|---:|---:|
| key launch duration | 12.22 ms | 10.61 ms |
| L2 hit rate | 68.13 % | **98.53 %** |
| L2 read-miss sectors | 52.76 M = **1,688 MB** | 1.97 M = 63 MB |
| `long_scoreboard` | 27.3 % of warp cycles | 14.5 % |
| `smsp__inst_executed` | 1,853.2 M | 1,853.0 M |
| — fma pipe | 972.2 M (52 %) | 972.4 M |
| — alu pipe | 564.9 M (30 %) | 564.8 M |
| — lsu pipe | 223.8 M (12 %) | 223.8 M |
| — adu pipe | 62.4 M | 62.4 M |
| shared store bank conflicts | 157.3 M of 209.7 M wavefronts | same |
| issue active | 46.1 % | 46.1 % |

Terms, in the order they set the wall:

1. **The weight matrix does not fit the cache, and the grid walked it once per row
   tile.** The key projection's weight is 52.4 MB against a 32 MB L2, and the launch
   was `(columns, row_tiles)` — `blockIdx.x` = column tile, so the first 320 blocks
   swept the whole matrix before any row tile repeated. 32 row tiles × 52.4 MB =
   1.69 GB of DRAM reads per 1,024-token tile (26.8 GB per 16k chunk) for 52.4 MB of
   distinct bytes. Row-tile-fastest (`blockIdx.x` = row tile) puts the 32 row tiles of
   one column tile in flight together; they share a 164 KB slab. 12.22 → 10.61 ms.
2. **Address/predicate instructions dominate issue.** Only 839 M of the 1,853 M
   executed warp instructions are the FFMA the kernel exists for; 565 M ALU + 133 M
   IMAD are staging's indices, bounds predicates and 64-bit addresses. A tile wholly
   inside both matrices (every block of an engine chunk: rows 1,024 and
   out_features 10,240/2,560 are multiples of the tile, K 2,560 of the stage) needs
   none of the per-element predicates. 189.8 → 175.5 ms.

What was *not* the term, measured rather than assumed: DRAM bandwidth after the grid
fix (L2 hit 98.5 %), shared-memory load conflicts (0 — the stride-36 transposed read
is conflict-free as documented), and occupancy (128 registers, fixed by the 64-float
accumulator tile; the shared pipe runs at 36 % of capacity).

## Numbers

Bench: `tools/bench/ple_project_shape.cu` shape — 16 × 1,024-token tiles, key + value,
5 samples after 3 warm-ups, `CUDA_VISIBLE_DEVICES=0` under `tools/gpu-lock.sh`.

| arm | ms | vs base |
|---|---:|---:|
| shipped (column-fastest, predicated staging) | 215.111 (min 215.094) | 1.000× |
| + row-tile-fastest grid | 189.786 (min 189.493) | 1.133× |
| + unpredicated staging for a full tile (shipped) | **175.466** (min 175.266) | **1.226×** |

Reproducible from the tree bench, which now carries an arm for the engine's own
kernel (`engine block 32x32`, plus the previous body as `pipe 32x32 k128 xw`):

| tree bench arm | ms | TFLOPS | vs previous body |
|---|---:|---:|---:|
| `pipe 32x32 k128 xw` (the previous shipped body) | 215.795 | 4.976 | 1.000× |
| `engine block 32x32` (shipped) | **176.106** | 6.097 | **1.225×** |
| `32x32 ablate acc` (staging loaded once) | 131.761 | 8.149 | staging is 84 ms of it |

All three produce byte-identical output: 52,428,800 bytes (`cmp`) over the key and
value buffers of one 1,024-row tile, and the tree bench's own `check_bits` passes for
the engine arm against the per-column form.

Engine check: `INFERNO_MODEL_DIR=… INFERNO_SHARD_LOAD=1 INFERNO_DET_RUNS=2 cargo test
--release --test real_determinism -- --nocapture` → `ROW-DIGEST 58d29f013e3f87df` twice
(forward 59.790 s / 44.811 s), 176.6 s total.

Gate: `tools/lane-gate.sh` passed (fast).

## Expected wall effect, not measured

212.7 ms on rank 0 ÷ 1.226 = 173.5 ms, i.e. about **−39 ms** on the max rank. A cut on
rank 0 pays ≈ 1.0× (`wall ≈ Σ/8 + 7/8·max`), so the expectation is **≈ 3,955 ms**. The
quotable arm is owed to the parent: other lanes held the GPU lock and were building
throughout, so no `longwall.sh` arm was taken from this lane.

## Left on the table (measured, not taken)

- **Epilogue**: 320 `SHFL.DOWN` + 320 `FADD` per warp per block — the 32-lane
  reduction of 64 outputs — is 105 M of the 1,853 M instructions (~5 %). A
  shared-memory transpose would cut it to ~96 instructions a lane, but the shfl tree
  *is* the summation order, so it is a reassociation: a KLD arm, not a byte-identical cut.
- **Two barriers a stage** (40 a block, `stall_barrier` 9 %): a double-buffered stage
  removes the second one at 73.7 KB shared, which still fits one block/SM but not two.
- **Shared store conflicts** carry 157 M wavefronts (store `sts.32` is 4-way
  conflicted by construction at stride 36). The bench already measured vectorising
  them (`v4s`, `sts.128`) as no better (145.7 vs 139.3 ms of staging), so this is only
  worth revisiting if the accumulate stops being the larger half.
- **Occupancy is 33 %** (128 regs, 1 block/SM) and the kernel is latency-bound at
  46 % issue. Reaching 2 blocks/SM needs ≤ 64 registers, which the 8 × 8 accumulator
  tile forbids; the alternative is a 32 × 16 tile at 256 threads (2 blocks, same 16
  warps, two independent barrier domains) at 1.5× the shared traffic per FMA. Not
  tried — it needs a bench arm of its own.
