# routed_experts pair: `tile_n` 32 is 1.12x cold, byte-identical; the H2D copy residual is refuted

Lane, 2026-12-16 (slot-17, resumed after a provider 503). Brief: the untested pair
levers — `tile_n` 32, 5-expert batches, the 1.23x engine-vs-bench residual — against the
warm table (`routed_experts` 2,919.2 Σ4 = 729.8/stage = 1.12x basalt's 651; pair
1,846.8 Σ4 needs 1.21x). Shipped state at dispatch: wall **3,813.750 ms = 4,296 t/s**,
digest `0fbd2d6b82aea526`, KLD T=512 **0.05425**.

**Landed: `tile_n` 32 on the grouped FP4 GEMM** — pair bench **1.126x** cold at rank 1's
shape, **1.118x** at rank 0's, **byte-identical** (FNV unchanged), 167 -> 96 registers,
12,288 -> 8,192 B shared, **6 -> 10 blocks a SM**. The digest, lane-gate and wall for it
are owed (the GPU lock was held by other lanes' quality arms; see §5).

## 1. Price first (rule 44)

| term | Σ4 warm | /stage | share of family |
|---|---:|---:|---:|
| routed_experts family | 2,919.2 | 729.8 | 1.12x basalt 651 (gap 315.2 Σ4 = 78.8/stage) |
| pair (`moe_grouped_gemm_inplace_pair`) | 1,846.8 | 461.7 | 63.3 %; needs 1.21x alone |

Wall leverage: rank 1 is the max band (compute 2,672.6 ms), and its pair is
2 x 268.017 = **536.0 ms** (20.1 % of its compute); rank 0's is 268.5 ms of 2,584.4.
A pair ratio R moves the wall by `536.0 x (1 - 1/R)` ms until rank 0 becomes max:

| pair ratio | pair Σ4 saved | family after | wall (predicted) |
|---:|---:|---:|---:|
| 1.10x | 167.9 | 2,751.3 = 687.8/stage (1.056x) | -48.7 ms -> 3,765 ms |
| **1.122x (measured)** | **200.7** | **2,718.5 = 679.6/stage (1.044x)** | **-58.3 ms -> 3,755 ms = 4,364 t/s** |
| 1.21x | 320.0 | 2,599.2 = 649.8/stage (0.998x) | -93.0 ms -> 3,721 ms |

## 2. The bench: `tools/bench/moe_pair_copy_stream.cu`

The engine-shape bench (`moe_pair_engine_shape.cu`, which includes `moe.cu` and so takes
the kernel's own `tile_n`) extended with two knobs: a **batch `capacity`** argument (10 vs
5 experts) and a **concurrent H2D copy stream** (2,764,800 B pinned host slab DMA'd into a
device buffer on a non-blocking stream, `copy_every` N = one copy per N pair launches).
Engine rank 1's copy rate is 508 slabs / 1,402 launches = **0.36 copies a launch** ->
`copy_every` 3; `copy_every` 1 is 2.8x that (saturating).

All runs 7 samples x 40 iterations, terms 2, 12 rotating batches, `/tmp/slot17x/probe.log`;
the control binary `/tmp/slot17x/pair_copy` was compiled against the pre-change
`moe.cu` (`git show d4d0084:core/src/kernels/moe.cu`), `pair_copy_tn32` against the
`tile_n` 32 kernel.

| arm (rows/expert, blocks) | hot ms | cold ms | cold ratio | FNV (down_frag + scales) |
|---|---:|---:|---:|---|
| shipped `tile_n` 64, 71 rows, 300 blocks | 0.1148 | 0.1553 | 1.000 | `f7c2de0a19ffa5e5` |
| **`tile_n` 32, 71 rows, 600 blocks** | **0.0944** | **0.1379** | **1.126x** | **`f7c2de0a19ffa5e5`** |
| shipped `tile_n` 64, 175 rows, 600 blocks | 0.1943 | 0.2209 | 1.000 | `fca7cf6ac7d92885` |
| **`tile_n` 32, 175 rows, 1200 blocks** | **0.1722** | **0.1976** | **1.118x** | **`fca7cf6ac7d92885`** |

Register / shared / occupancy (`nvcc -Xptxas -v`, 64 threads a block, 36 SMs):

| | registers | static smem | blocks/SM | warps/SM |
|---|---:|---:|---:|---:|
| `tile_n` 64 (shipped) | 167 | 12,288 B | 6 (regs: 65,536 / 10,688) | 12 |
| `tile_n` 32 | 96 | 8,192 B | **10** (regs: 65,536 / 6,144) | **20** |

The FNV is over the whole `down_frag` and `down_scale` for the same inputs, and both
shipped shapes reproduce the previous lane's recorded hashes, so the 32-column kernel is
**byte-identical** to the 64-column one: the MMA k order, the epilogue's per-16-value
window quantiser and the fragment layout are untouched. What changes is only which block
computes which 32-column strip and where its 16 B weight chunks land in the stage.

Why it wins: the pair's cold–hot delta at 71 rows is 40.5 us for 18.4 MB of unique
weights (453 GB/s marginal, DRAM-byte-bound), so the **hot** 114.8 us — L2 re-read +
compute, with no unit saturated at 6 blocks/SM (ncu: warps_active 21.3 %, L2 43.3 %,
tensor 19.2 %) — is what a larger resident grid can shrink. It does: hot 1.216x. The cost
is that each block still reads the same 32-row A fragment, so A-fragment L2 reads double
(24.6 -> 49 MB a launch); the 18.4 MB of unique DRAM weights and the 3-row-tile L2 weight
re-read are unchanged.

## 3. Refuted: the 1.23x engine residual is not the concurrent H2D copy stream

The previous lane's correlation: warm pair per-launch on rank 1 0.1912 ms = **1.23x** the
0.1551 cold bench, rank 0 (zero fetches) 0.2740 = 1.10x. The copy-stream arm prices that
directly:

| arm | control cold ms | + copy stream ms | delta |
|---|---:|---:|---:|
| 71 rows, copy every 8 launches (0.35x engine rate) | 0.1553 | 0.1565 | +0.8 % |
| 71 rows, **copy every 3 (engine rate 0.36/launch)** | 0.1553 | 0.1590 | **+2.4 %** |
| 71 rows, copy every launch (2.8x engine rate) | 0.1553 | 0.1602 | +3.2 % |
| 175 rows, copy every 3 | 0.2209 | 0.2227 | +0.8 % |
| 175 rows, copy every launch | 0.2209 | 0.2249 | +1.8 % |

At the engine's own copy rate the DMA costs **+3.7 us** a launch, ~10 % of the +36 us
residual; even a saturating copy stream costs only +4.9 us. `tile_n` 32 under the engine
rate: 0.1379 -> 0.1427 (+3.5 %), still **1.088x** faster than the 64-column control's cold
0.1553. **The residual is something else** — candidates not yet tested: per-launch block
count from the real route's skew (the bench is uniform 71 rows/expert), the interleaved
down kernel's 9.2 MB of DRAM reads, or GPU clock state under the mixed engine load.

## 4. Refuted: 5-expert batches

| arm (10-expert equivalents) | hot ms | cold ms | vs 10-expert cold |
|---|---:|---:|---:|
| 10 experts a launch, 71 rows (300 blocks) | 0.1148 | 0.1553 | 1.000 |
| 5 experts a launch, 71 rows (150 blocks) x2 | 0.1360 (2 x 0.0680) | 0.1772 (2 x 0.0886) | **1.14x slower** |
| 5 experts + copy every 3, x2 | - | 0.1830 (2 x 0.0915) | 1.18x slower |

Halving the batch halves the unique weight footprint per launch but doubles the launches,
so the total DRAM bytes are unchanged; the 150-block launch is over 36 SMs at 4.2
blocks/SM and its per-block time rises 0.518 -> 0.591 us. Nothing to win there.

## 5. What landed (slot-17, `moe.cu` + `moe.zig`)

`core/src/kernels/moe.cu`:

- `tile_n` 64 -> 32 (`omma_n_tiles` 8 -> 4, `b_stage_words` 512 -> 256,
  `b_scale_stage_words` 64 -> 32, `b_chunks` 128 -> 64); the static asserts are expressed
  in the new geometry and `b_chunks_per_thread = b_chunks / inplace_threads` (1) replaces
  the fixed two-chunk loop in `load/store_b_weight_chunks` and `prefetch_b_weights`.
- `b_inplace_lane_offsets`: one 16 B chunk a thread — lane pairs (t, t+16) of a warp read
  the two halves of one 32 B sector (coalesced) and write half 0 / half 1 of one column;
  the 8-lane phases write words 0..31, 32..63, 64..95, 96..127, 128..159, 160..191,
  192..223, 224..255 — the 32 banks once each (the 64-column form's property, kept).
- `prefetch_b_inplace_scale` / `prefetch_scale_group`: guard `thread >= tile_n` so the
  upper half of the 64 threads does not read the next block's columns.
- the pair epilogue: `fragment_tile = blockIdx.x / (omma_k / tile_n)` and
  `window_base = (blockIdx.x % (omma_k / tile_n)) * windows` — the even block writes
  windows 0..1 of the shared 64-wide k tile and the odd block windows 2..3 (disjoint
  `reg` slots and disjoint scale bytes of the same words, `write_fragment`'s own layout).
- the one-warp `moe_grouped_gemm` generic kernel's `prefetch_b`: chunk and scale loops
  sized from `b_chunks` / `b_scale_stage_words` so it also works at 32 columns.

`core/src/kernels/moe.zig`: `grouped_columns = 32` and the three grouped launchers'
grid.x / asserts (`launchGroupedGemm`, `launchGroupedGemmInPlace`,
`launchGroupedGemmInPlacePair`) use it. `dense_columns = 64` stays for the router and
dense kernels.

What also changes, and is **not** covered by the bench: `moe_grouped_gemm_inplace` (the
down stage) is launched on the same constant, so its grid doubles too (rank 1: 40 -> 80
blocks a row-tile entry, 1,200 -> 2,400 blocks a launch; `b_weight_chunks` is one chunk a
thread and the weights/scale copies are half per block). The dev-wall below is the net
measurement of pair + down together.

Checks already run on the ported tree (device-free): `zig build -Doptimize=ReleaseSafe`
(clean), `zig fmt --check`, `zig build test-cpu` (pass), `cargo fmt --check`,
`cargo clippy -D warnings`, `cargo build --release`, `cargo test --release --test
real_determinism --no-run` — all pass.

**Owed on the GPU (queued under `tools/gpu-lock.sh`, blocked behind another lane's
two 100-chunk T=512 quality arms and slot-16's hop arm):**

- digest 16,384 / walk 2,048, `INFERNO_DET_RUNS=2 cargo test --release --test
  real_determinism` -> expect `0fbd2d6b82aea526`;
- `tools/lane-gate.sh`;
- `tools/dev-wall.sh tn32 CHUNK=16384` (pair + down net; predicted ~3,755 ms if the
  bench ratio carries and the down stage does not regress).

## 6. What remains in `routed_experts`

- **The pair is 1.12x basalt after this** (2,718.5 Σ4 = 679.6/stage = 1.044x 651), not
  cleared: the gap that remains is 114.5 Σ4, and the pair would need a further 1.076x to
  take it alone.
- **The 1.23x engine-vs-bench residual is still unexplained** and is now larger than the
  bench gap: at 1.0x the warm pair would lose ~345 Σ4 — more than the whole family gap.
  Next probes should print the actual blocks and tiles a launch at the engine's route (the
  bench is uniform rows/expert), and measure the pair launch with the down kernel's
  DRAM reads interleaved on the same stream.
- combine (221.3 Σ4, 476 GB/s roofline), gather (138.6), quantize (30.4) unchanged.

## Provenance

| arm | command | result |
|---|---|---|
| pair bench log | `/tmp/slot17x/probe.sh` -> `/tmp/slot17x/probe.log` (21:31:49, load 2.88, buff/cache 30.7 GB) | tables above |
| registers / smem | `nvcc -arch=sm_120a -Xptxas -v -cubin moe.cu` | pair 167 -> 96 regs, 12,288 -> 8,192 B, 0 spills |
| FNV control | pre-change binary `/tmp/slot17x/pair_copy` | `f7c2de0a19ffa5e5` (71), `fca7cf6ac7d92885` (175) — same as the previous lane's 64-col bench |
| FNV `tile_n` 32 | `/tmp/slot17x/pair_copy_tn32` | identical hashes both shapes |
| device-free checks | `cd core && zig build -Doptimize=ReleaseSafe && zig build test-cpu`; `zig fmt --check`; `cargo fmt/clippy/build` | pass |
| digest / lane-gate / dev-wall | queued in `/tmp/slot17x/after.sh` | **owed** — fill in when the lock frees |
