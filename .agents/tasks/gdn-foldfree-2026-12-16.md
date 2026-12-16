# Fold-free accumulation for the dense int8 GDN projections (Q2, lane L3): 1.223× on the tile, dead on quality

2026-12-16, worktree `.agents/worktrees/slot-18`, branch `lane/w4a8-foldfree` at `c9aac4e`.
**Built, gated against its own reference, priced, and NOT shipped** — it is behind
`INFERNO_DENSE_INT8_FOLDFREE` (default off) because the per-row scale layout costs
**+0.00895 KLD** against the quality-leg config.

## 1. The mechanism

`gemv_q8_rows_mma32_batched` (1,463.1 Σ, 864 launches) and its `_f32x` twin are flat in M
and limited by the **per-32-block Q8_1 fold** — 57.3 % of the instruction stream and 64 of
the 72 registers, which is what holds the tile at 7 blocks / 28 warps against a shared cap
of 10 (`.agents/tasks/gdn-family-term-2026-12-16.md` §2). Fold-free deletes it:

- **layout** (`weights/dense_int8.zig`): one FP32 scale per output row instead of one per
  32 contracted elements. `blocksPerRow` / `groupElements` are the one answer every sizing,
  fill, bind and launch asks, so the arena cannot be sized in one granularity and filled in
  the other. The loaded arena shrinks 7,597,248,512 -> 7,159,279,616 B (**−438 MB**).
- **quantiser** (`gemv_q8_quantize_rows_foldfree_{f32,bf16}`): one block a row, four warps
  reducing the row's amax, one scale a row — the per-block quantiser's arithmetic
  (`amax/127`, `round` half away from zero, a zero row gets 1) at the width the layout's
  scale covers.
- **tile** (`gemv_q8_rows_foldfree_batched{,_f32x}`): one `int32` accumulator over the whole
  `k`, one fold — `q * (weight_row_scale * activation_token_scale)` — at the end. The scales
  are loaded once into shared before the loop. **72 -> 56 registers, 9,984 -> 6,400 B
  shared.** The accumulator cannot saturate: `6,144 x 127 x 127 = 9.9e7` against 2.1e9, and
  the launcher asserts it.
- **selector**: the fold-free branch sits one branch *ahead* of the instruction-width
  selector in `launchGemvQ8RowsMmaStaged{,F32x}`, so an `int8x16` rung cannot route around
  it into a tile that would read per-row scales as per-block ones. A q8 shape the tile does
  not serve is refused (`error.Q8FoldfreeNeedsTile`), not silently read with the wrong stride.

**Gate**: `gemv.zig`'s `the fold-free int8 tile matches its own reference word for word`
holds the tile, both quantisers and the plane against a fold-free CPU reference — 0 of
32,768 words differ for each product dtype — with the shipped per-block grid as the
sanity control (its codes must differ or the flag would be doing nothing).

## 2. The bench: 1.223× on the tile, 1.253× on the region

`tools/bench/gemv_gdn_projections.cu` at the engine's shape (`--tokens 2048`, walk 2,048),
`ship` against `foldfree`, 20 iterations, card 0, SM 3,015 MHz / DRAM 15,301 MHz:

| launch | n | k | ship tile ms | foldfree tile ms | ship TF | foldfree TF |
|---|---:|---:|---:|---:|---:|---:|
| `in_proj_qkv` | 10,240 | 2,560 | 2.314 | 1.863 | 46.41 | 57.63 |
| `in_proj_z` | 6,144 | 2,560 | 1.348 | 1.129 | 47.79 | 57.06 |
| `out_proj` | 2,560 | 6,144 | 1.300 | 1.065 | 49.55 | 60.50 |
| **layer-slice** | | | **4.962** | **4.057** | **47.61** | **58.22** |

- **tile: 4.962 / 4.057 = 1.223×** (47.61 -> 58.22 TFLOP/s, 21.7 % -> 26.5 % of 219.37).
- **quantiser**: 0.290 -> 0.088 ms a layer-slice (**3.3×**), so the region is
  **790.6 -> 631.1 ms** = **1.253×** of 144 layer-slices / 432 launches.
- The shipped control reproduces the recorded 4.947 ms layer-slice to +0.3 %, so the arm is
  like-for-like at the shape the engine launches.

No engine wall arm was taken: the quality leg below kills the arm, and rule 14 says a wall
arm the bench has already decided is not worth the box.

## 3. The KLD arm: **dead**

Same invocation as `tools/gdn-mma-kld.sh`, the quality-leg config
(`INFERNO_EXPERT_MMA=bf16 INFERNO_HYPER_SINGLE_TWO_TERM=0..11`), `qualitygate --kld-t 512`,
`INFERNO_SHARD_LOAD=1 INFERNO_GPU_LOCKED=1`, all four cards:

| arm | chunks | KLD mean | top-1 | ln(PPL/base) | vs the 0.05568 bar |
|---|---:|---:|---:|---:|---|
| quality-leg config (recorded) | 100 | **0.05464** | — | — | 0.00104 inside |
| **+ `INFERNO_DENSE_INT8_FOLDFREE=1`** | 100 | **0.06359** | 91.29 % | 0.01145 | **0.00791 OUTSIDE** |
| control, my run | 4 | 0.07813 | 94.12 % | 0.01534 | — |
| + fold-free, my run | 4 | 0.08590 | 93.63 % | 0.03043 | — |

**ΔKLD = +0.00895 at 100 chunks** (0.06359 against 0.05464), and the 4-chunk probe agrees
in sign and magnitude (+0.00777). The bar's margin is ~0.00013 at T=512, so this is ~69×
the margin — there is no reading of it that passes.

**Why**: the per-32-block grid bounds each element by its own block's `amax/254`; a per-row
grid bounds the whole row by `row_max/254`, and a weight row with outliers is 10-100×
coarser in its interior. The per-block Q8_1 scale was not overhead — it *is* the precision.
The arm's own premise ("`INFERNO_DENSE_INT8_MMA=0` reads Δ 0.00000, so a coarser scale is
not obviously expensive") was wrong for a measurable reason: that sweep swapped the MMA for
FFMA over the *same* per-32 int8 weights and only removed the activation quantisation; the
weight granularity itself was never priced until this arm, and it is worth 0.009.

## 4. Verdict and what is left

**Verdict: dead on quality at per-row scales.** The 1.22-1.25× is real and the mechanism is
sound — the fold *is* the register wall — but it cannot be bought with a scale layout this
coarse. Do not re-tune it: the next rung (per-32 scales kept, fold-free accumulation) is not
available, because one accumulator over `k` can only carry one scale per row; a *blocked*
fold (per 64 or 128) would buy at most half the registers back and would be a sweep, not a
term (rule 38).

If anyone revisits, the only shape that could pass is a **finer** scale than per-32 — e.g.
per-row *weight* scales with per-token activation scales only where the activation's dynamic
range is known small (the GDN projections read a normed residual, whose row amax is stable),
while keeping per-32 weights. That is a different arm with its own prediction, and the
per-row weight layout this lane built is exactly the plumbing it would need.

## Provenance

| arm | command | result |
|---|---|---|
| bench, ship | `tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0 /tmp/l18/gemv_gdn_projections ship 20 --tokens 2048` | 4.962 ms tile / 47.61 TF a layer-slice, 790.6 ms region |
| bench, fold-free | same binary, `foldfree 20 --tokens 2048` | 4.057 ms tile / 58.22 TF, 631.1 ms region, 0.088 ms quantiser |
| kernel gate | `cd core && zig build test-gemm-gemv` | 0 of 32,768 words differ, f32 and bf16, both quantisers |
| KLD 4-chunk, control | `qualitygate --chunks 4 --kld-t 512`, quality-leg config | 0.07813 |
| KLD 4-chunk, arm | same + `INFERNO_DENSE_INT8_FOLDFREE=1` | 0.08590 |
| KLD 100-chunk, arm | `qualitygate --chunks 100 --kld-t 512`, same env | **0.06359** (top-1 91.29 %, ln(PPL/base) 0.01145, wall 749 s) |
| registers / shared | `cuobjdump --dump-resource-usage` on the cubin | ship 72 regs / 9,984 B; fold-free 56 regs / 6,400 B |
| gate, core | `tools/gpu-lock.sh bash tools/gate.sh --core-only` at `3c010c0` | **passed**, 231 s, tier FULL — fmt, both `zig build`s, ABI drift, `test-cpu` and the GPU shards incl. `test-gemm-gemv` (the fold-free gate above), structural invariants |
| gate, rust | `tools/gate.sh --rust-only` **not run** (the box went to another lane's gate) | its two relevant CPU test groups were run directly and pass: `cargo test --release --lib -p inferno-host config::` (12/12, including `every_environment_variable_the_tree_reads_is_a_config_key_or_registered` for the new `dense_int8_foldfree` entry) and `load::` (11/11). `cargo fmt --all -- --check` clean. Known pre-existing red: `host/tests/real_layers.rs:1373` |

Landing state: `f700e93` (layout, kernel, launcher, tile gate) and `c9aac4e` (end-to-end
gaps: load ABI scale count, the `lm_head` band's fold-free arm and the partial-tile row
contract, the Rust verifier's scale count and the switch's `FOREIGN_VARIABLES` entry, the
bench mode). Flag default off: the shipped path is byte-identical, and the arm is a switch a
future lane can flip rather than a rewrite.
