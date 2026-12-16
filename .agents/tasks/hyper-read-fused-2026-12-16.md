# hyper read (Q3, second cut): the injection dot moved into the `down` staging loop — 1.028x, byte-identical

2026-12-16 12:52, worktree `slot-15` at `da6cc0e` + commit `cf4b845`, shipped kernel
`ew_hyper_mma_single_layout_bf16` (and the non-layout `ew_hyper_mma_single_bf16`), bench
`tools/bench/hyper_single_phases.cu`.

## 1. The term, and why it *is* cuttable byte-identically

The predecessor's ncu note named the block's four global reads of one 84 MB activation (scale
pass, `down` staging, `up` epilogue, injection staging — 1.282 GB of load sectors) and called
the fusion a reassociation. It is for the `up` epilogue, whose lane holds two columns x four
tokens x four streams and therefore partitions k into different residue classes; but **the
injection dot is the same partition as the `down` staging**:

- the dot gave each lane the k of one residue class mod 32, ascending (`k = step * 32 + lane`),
  reduced with `ew_warp_sum` over the warp's 32 lanes;
- `hs_activation_fetch`/`hs_activation_store` gives thread `threadIdx.x` the column
  `kc + threadIdx.x % 32` for the tokens `token0 + step * 8`, with `kc` ascending by 32.

`hm_tile_k == ew_warp` is the whole of it: the same terms in the same order per lane, the same
butterfly, and warp `w`'s 32 lanes are the same token set (`w, w+8, w+16, w+24`). The staged
value is the f32 expression the staging loop already computes, `(value * scale) * (1 + w)`.

## 2. What moved

- `hs_activation_store` accumulates the four injection rows from the value it stages; the four
  bf16 `inject_weight` reads are per (thread, kc chunk) and coalesced.
- `hs_down` owns `float total[hs_act_steps][hm_streams]` (16 accumulators), accumulates only on
  `row0 == 0` (the dot is over the whole contraction), and reduces/writes `injection` after the
  `row0` loop with the same `ew_warp_sum` and `2 * sigmoid(reduced / streams)`.
- `hs_inject` (157 lines, both its `VEC` stagings and its 64 barriers, 205 KB of shared staging
  traffic a block) is deleted; the `VEC` template parameter goes with it, so the runtime-geometry
  instantiation is fused too.
- `inject_weight == nullptr` (`use_combine = false`, the final mixer and the tests) is the
  no-accumulator path, unchanged in behaviour.

`ptxas`: 128 registers (was 127), 0 spills, 2 blocks/SM kept (128 x 256 x 2 = 65,536);
`ew_hyper_mma_single_bf16` 2.027 -> 1.695 ms (1.196x, its scalar staging is gone with the phase);
`ew_hyper_mma_bf16` (two-term, untouched) 120 registers.

## 3. Bench (`tools/bench/hyper_single_phases.cu`, 64 blocks, walk 2,048, 2 rounds, locked)

The bench now carries `bench_kernel_pre<1>`: a verbatim copy of the block before this change
(`hs_down` with no accumulator, `hs_up`, and the deleted four-pass `bench_inject_shipped`), and
every engine entry point is byte-compared against it.

| arm | round 1 | round 2 | vs pre-fusion |
|---|---:|---:|---:|
| pre-fusion, four-pass injection (PAD=1) | 1.620 | 1.620 | — |
| **`ew_hyper_mma_single_layout_bf16` (fused)** | **1.561** | **1.562** | **1.038x** |
| `ew_hyper_mma_single_bf16` (fused, PAD=0) | 1.693 | 1.695 | — (2.027 before) |
| no injection (ablation, wrong on purpose) | 1.541 | — | the phase cost 0.079 ms |

Byte-identity: **0 of 5,242,880 `mixed` values and 0 of 8,192 `injection` values differ.**

The same difference against the shipped entry point's own pre-change measurement in the same
harness (1.607 / 1.608 ms) is **1.028x**: the bench's pre-fusion copy compiles to 124 registers
against the shipped 127, which is the 0.8 % between the two baselines.

## 4. Engine digest (16,384 tokens, walk 2,048, `INFERNO_DET_RUNS=2`, 2 runs each)

| configuration | ROW-DIGEST | runs differ |
|---|---|---|
| `INFERNO_HYPER_SINGLE_TWO_TERM=""` (all one-term = the configuration the recorded digest was taken on) | **`58d29f013e3f87df`** x2 | 0 of 248,320 |
| shipped default (two-term on layers 0-11) | **`09e6f2e816247456`** x2 | 0 of 248,320 |

**`58d29f013e3f87df` is reproduced, so the fusion is byte-identical on the real model.** The
default's digest is `09e6f2e816247456`, not the recorded `58d29f013e3f87df`: the quality default
flip (`3e1bb2c`, two-term on layers 0-11) moved it, and **that is the digest HEAD should be
quoted at from now on** — the recorded baseline predates the flip.

## 5. Gate

`tools/gpu-lock.sh timeout 600 tools/lane-gate.sh` — **passed** (fast battery: fmt, core
ReleaseSafe, device-free shard, quad-rank group, cargo fmt/clippy/build). `zig build
test-attn-ew` — passed (the elementwise/hyper kernel shard, including the test that
`ew_hyper_mma_single_layout_bf16` is byte-identical to `ew_hyper_mma_single_bf16`).

## 6. What is left, and what was not reached

- **No wall arm was run**: 1.028x on the kernel is under the lane's 1.05x bar for one. The
  expected wall is ~-10 ms of the 4,185.457 ms (0.044 ms x 224 launches on rank 0, rank 0 being
  the max stage), i.e. 0.24 %, resolvable in principle against the 4.2 ms p10-p90 spread but not
  worth a lock while other lanes are measuring. The arm is owed if the parent wants it.
- **The activation is now read three times, not four**: scale pass, `down` staging, `up`
  epilogue. Neither remaining cut is byte-identical:
  - the `up` epilogue must re-read because its lane's k partition differs (a reassociation ->
    KLD arm, and it would hold 32+ accumulators per lane);
  - the scale pass cannot be fused into the `down` staging (the staging needs the scale the
    pass produces; buffering a row is 1.31 MB of shared).
  - `MIO throttle` on the `hm_pair` B-fragment reads (19.1 % of samples) is untouched: the
    operands are conflict-free (37.6 k of 16.26 M load wavefronts) and the 8-warp redundancy is
    the m16n8 tile's own shape; 2 blocks/SM is rule 37's ceiling.
- A remaining arithmetic option for the family: the `up` epilogue's activation read is 11.4 % of
  stall samples and the largest exposed-load term left. Fusing it with the injection is now moot
  (the injection is gone from its own phase), and the scale pass is 8.3 % — both need a KLD arm,
  and the margin is 0.00107 at T=66.

## Provenance

| arm | log |
|---|---|
| bench, pre-fusion vs fused, 2 rounds | `/tmp/sl15/hp_after` (bin), output on the console |
| bench, shipped 1.607 vs the fused arm before the engine change | `/tmp/sl15/hp_fused` |
| engine digest, default and all-one-term | console, `/tmp/sl15` |
| lane gate | `/tmp/sl15/lane-gate.log` |
