# hyper read (Q3, third cut): the two-term block's 61.6 M bank conflicts and its fourth activation pass — bench 3.005 -> 2.535 ms (1.185x), byte-identical

2026-12-16 13:50, `slot-15` at `28b732c` + commit `ef95b49`. Target: `ew_hyper_mma_bf16`
(`hm_block`, 16 tokens a block), which the quality default runs on layers 0-11 — both reads of
each, i.e. 24 launches a chunk on rank 0, and rank 0 is the max stage.

## 1. The named term

The two-term block had none of the three byte-identical cuts the one-term block took tonight.
ncu on the control (`bench_hyper_mma_pre`, 128 blocks = 2,048 tokens) names them:

| counter (one 2,048-token launch) | control | this tree |
|---|---:|---:|
| shared **load** wavefronts | 90,796,858 | **25,930,114** (-71.4 %) |
| shared **load** bank conflicts | **61,633,338** | **43,394** (-99.93 %) |
| shared store wavefronts / conflicts | 15,682,818 / 560,386 | 14,804,985 / 337,913 |
| global load sectors (L1 -> L2) | 65,372,160 | 63,733,760 |
| tensor pipe active | 36.81 % | **44.47 %** |
| profiled duration | 3.30 ms | **2.74 ms** |

`a_hi`/`a_lo` sat at `hm_tile_k` 32 bf16 = 16 banks a row and `mixv_hi`/`mixv_lo` at `lowrank`
320 bf16 = 160 = 0 mod 32, so the eight rows a warp's A fragments read collided four ways and
eight ways — **61.6 M of 90.8 M load wavefronts were conflicts**, 68 % of the block's shared
traffic. `b_tile` already carried the +8 bf16 pad that fixes exactly this (`hm_slab_stride`).

## 2. What was cut (all three are layout or issue, no arithmetic)

1. **Row strides.** `hm_row_pad` = 8 bf16 on every row of both activation terms (`hm_a_stride`)
   and both low-rank terms (`mv_stride = lowrank + hm_row_pad`). `hs_pad` is now an alias of the
   same constant. Shared 48,420 -> **49,444 B**, two resident blocks (98,888 of 102,400).
2. **The injection dot fused into `hm_activation_store`**, `hm_inject` (and its f32 staging of
   the same values in `b_tile`, 64 barriers, its fourth global read of the 84 MB activation) is
   deleted. The identity is the one `hs_activation_store` already uses: the dot gave each lane
   one residue class of k mod 32 in ascending k and reduced with `ew_warp_sum`; the staging
   gives thread `threadIdx.x` the column `kc + threadIdx.x % 32` for the tokens
   `token0 + step * 8`, `kc` ascending by 32, and warp `w`'s lanes are the same token set
   (`w, w + 8` for M = 16). `hm_tile_k == ew_warp` is the whole of it. `hm_down` owns
   `total[hm_act_steps][hm_streams]` (8 floats), accumulates only on `row0 == 0`, and reduces
   after the loop; `inject_weight == nullptr` is the accumulator-free path.
3. **`hm_up`'s epilogue batches the four streams' `float2` reads and gains** before the first
   multiply — the same change `hs_up` took at `a080e5c`.

`ptxas`: 126 registers (was 120), 0 spills, 2 blocks/SM kept (126 x 256 x 2 = 64,512 of 65,536).

## 3. Bench (`tools/bench/hyper_two_term_phases.cu`, 128 blocks = 2,048 tokens, locked)

The control is a verbatim copy of the `28b732c` block (`hp_*`) in the **same binary**, compared
byte for byte against the shipped entry point; 12 warm-up + 6 x 50, two rounds:

| arm | round 1 | round 2 | vs control |
|---|---:|---:|---:|
| control (`28b732c`, four-pass injection) | 3.005 | 3.012 | — |
| **`ew_hyper_mma_bf16` (this tree)** | **2.535** | **2.544** | **1.185x / 1.184x** |

Byte-identity: **0 of 5,242,880 `mixed` values differ, 0 of 8,192 `injection` values differ**,
and the `inject_weight == nullptr` form (the final mixer and the tests) 0 differ as well.

The control copy compiles to 114 registers against the shipped 120, and in the same binary it
reads 0.4 % slower than the pre-change entry point did (3.007 against 2.995 before the change),
so the ratio above is conservative by <1 %.

## 4. Engine digest (16,384 tokens, walk 2,048, `INFERNO_DET_RUNS=2`)

`ROW-DIGEST 09e6f2e816247456` twice, **0 of 248,320 logits differ** — the shipped default
digest, unchanged. (The pre-`3e1bb2c` row `58d29f013e3f87df` is the all-one-term configuration
and is not this one.)

## 5. Gate

`tools/gpu-lock.sh timeout 600 tools/lane-gate.sh`: **one red**, and it is pre-existing —
`kernels.moe.test.the grouped MMA reads the packed slab in place, bit-identically`
(8.219e-7 relative, `test-moe` shard, 21/23). It fails **identically at `28b732c` with this
change stashed** (checked). Every other step passed (zig fmt, core ReleaseSafe, device-free
shard, quad-rank group, cargo fmt/clippy/build). `zig build test-attn-ew` (the
elementwise/hyper shard) **passed**.

## 6. What is left, and what was not reached

- **No wall arm run.** Expected from the bench: 0.47 ms a launch x 24 two-term launches a chunk
  on rank 0 (the max stage, so 1:1) = **~11 ms of 4,141 ms** (0.27 %), above the 4.2 ms
  p10-p90 spread but not run inside this lane's budget. Note the ledger's "+164 ms for 24
  launches" (~6.8 ms a launch) does not reconcile with a 2,535 ms bench at the walk-2,048 shape
  and was not re-derived here.
- **The two remaining activation reads are still not byte-identical cuts**: the scale pass
  (`sum_squares`, one rolled load + FFMA a warp) and the `up` epilogue's read. Both need a
  reassociation -> KLD arm, and the margin is 0.00107 at T = 66.
- **`M = 32` for the two-term block** is still blocked by `M x lowrank` at L = 320 (71,204 B,
  one resident block; measured last night at +22.7 %).
- The MoE red above is somebody else's open item (the `ea05719` down-stage regime), named here
  so the next gate reader does not attribute it to this change.

## Provenance

| arm | log |
|---|---|
| bench, control vs this tree, 2 rounds | `/tmp/sl15/htp2`, output on the console |
| ncu counters (conflicts, sectors, tensor pipe), both kernels | `/tmp/sl15/ncu_after.txt`, console |
| engine digest, shipped default | console, 2 runs, `09e6f2e816247456` |
| lane gate | console; `zig build test-attn-ew` green |
