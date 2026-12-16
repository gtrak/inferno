# `attn_prefill_rows`: the V staging loop was the term — cp.async after the score phase, 1.159x, byte-identical

2026-12-16, lane L2 / queue Q1 of `NIGHT-PLAN-2026-12-16.md`. Base `5ce90e8`.
Commit `2115860` (kernel) on top of `875c2c5` (bench instrument).

## The term

`attn_prefill_rows` (QSA prefill attention, one block per query row × kv head) was
1,125.4 ms of Σ kernel time across the four ranks in `DEVICE-REGIONS.md` — rank 0
379.3 / rank 1 274.3 / rank 2 188.8 / rank 3 283.0 — 1.19× the competitor's
attention rate. The kernel itself, at the production shape (`tools/bench/attention_shape.cu`
`--by-row`, rows 16,384 / pool 16,384 / 24 heads / group 12 / 32,768 blocks /
2,051 keys a row), is **92.168 ms a launch** (median of 6, p10 92.148 / p90 92.179).

The term is the **value tile's staging loop**, which sat at the top of every 64-key
tile iteration, in front of the score phase:

* one block-wide synchronous loop, `load bf16 -> convert to fp16 -> store to shared`,
  64 keys × 32 eight-dim chunks = 2,048 items over 256 threads (8 items a lane);
* each item was **four 4-byte loads** with a store between them, so one lane touched
  16 sectors for 128 bytes — a quarter of the sector bandwidth the copy needs — and
  the loop was a load-convert-store the score MMA could not start behind;
* the previous attempt's ablations of the same base (binaries kept under
  `/tmp/l2attn`: `bench_vnone` removes the loop, `bench_vstconst` keeps the stores
  and drops the loads) priced it at **17.5 ms of the 92.5 ms launch**, 14.5 ms of
  that the warp waiting on its own load.

## The change (`2115860`, `core/src/kernels/attention.cu`)

1. **The V tile is staged after the score phase, with `cp.async`.** Same 2,048 items,
   one `copy_async_16` a lane instead of four 4-byte loads, issued *after* the QK MMA
   so the copy is in flight across the score stores, the barrier and the softmax;
   `copy_async_wait<0>()` before the `__syncthreads()` that publishes it to the PV warps.
2. **V stays in the cache's own bf16 in shared**, and the PV MMA's B fragment is
   converted in registers (`bf16_pair_as_half_pair`) where `ldmatrix_x2_trans` reads it.
   The conversion is the identical round-to-nearest `__floats2half2_rn` on the same
   values, moved from the staging store to the fragment — so the tile the MMA sees is
   bit for bit the one a converted store would have left.
3. **The P tile is written with one `uint4` a lane** instead of eight 2-byte stores
   (the eight weights a lane owns are 16 contiguous bytes; the `uint4` store took a
   quarter of the shared wavefronts). `tile_p` now carries `__align__(16)` for it.

Shape is untouched: **108 registers, 1 barrier, 46,720 B shared, 0 spills** (base was
108 / 1 / 46,720 / 0), i.e. rule 37's two-block-SM budget is unchanged and no tile got
bigger.

## Measured

**Kernel, the production shape** (`attention_shape --by-row --rows 16384 --count 16384
--heads 24`, 50 launches a sample, 6 samples, warm-up in every sample, box alone, lock
held):

| build | median | p10 / p90 | digest (100,663,296 values) |
|---|---:|---:|---|
| base (`5ce90e8`) | 92.168 ms | 92.148 / 92.179 | `65899561ef5310e9` |
| **this commit** | **79.528 ms** | **79.497 / 79.682** | **`65899561ef5310e9`** |

**1.159x**, byte-identical (the digest is the same one the previous attempt recorded
for `wt2`; its preserved binaries re-run to 92.187 and 79.670 ms on this tree).

**Engine, the shipped 16,384 digest** (`INFERNO_DET_RUNS=2 cargo test --release --test
real_determinism`, walk 2,048, `INFERNO_SHARD_LOAD=1`, `INFERNO_GUARD_BANDS` unset):

```
determinism: forward 57.330 s (16384 tokens), device top-1 279, ROW-DIGEST 58d29f013e3f87df
determinism: forward 44.938 s (16384 tokens), device top-1 279, ROW-DIGEST 58d29f013e3f87df
```

the shipped digest `58d29f013e3f87df`, both runs, 0 of 248,320 logits differing.

**Wall: owed.** `tools/longwall.sh l2-attn-wt` at chunk 16,384 / walk 2,048 / split
14/12/10/12 started at 03:39:37 and was **voided** (`outcome=Void code=fingerprint-changed:
load_average.one changed: 3.410 -> 2.280`) — three lanes were building and profiling on
the box, so no number is quoted and none is claimed. The parent takes the clean 16k arm.

**Prediction for that arm**, written before it is run, from the pipeline law used for
this tree (`makespan = Σ(stage)/N + (N-1)/N · max(stage)`, N = chunk / walk = 8):
the kernel saves 13.7 % of 1,125.4 ms of Σ, i.e. 26-52 ms a rank (rank 0 the widest at
379.3 ms), so `Δmakespan = 154/8 + (7/8)·39 ≈ 53 ms` → **≈ 4,017 ms ≈ 4,080 t/s**
against the 4,070.265 ms / 4,025 t/s baseline. **Falsified at ≥ 4,070 ms** — that is,
no gain on the wall — and it must not move the digest `58d29f013e3f87df`.

## What was dropped, and why

The previous attempt had four further variants measured on the same bench: `qsh`
(78.86 ms, 1.173x — Q staged into the value tile during the score phase and read with
`ldmatrix`), `cdiv` (79.20 ms), `qshc` (80.06 ms). `qsh` is 0.8 % faster than the
landed change for a second structural rewrite (it overwrites the value tile with Q and
needs a barrier before V is staged) with no digest run of its own; the time-box was to
land the measured byte-identical 1.163x cleanly. It stays unlanded, with its number.

## Gates

* `tools/gpu-lock.sh bash tools/lane-gate.sh` (fast, targeted): **passed** —
  `zig fmt --check`, core ReleaseSafe build, `zig build test-cpu` (49.3 s),
  `zig build test-multi-ranks` (109.5 s), `cargo fmt --check`, `cargo clippy -D warnings`,
  `cargo build --workspace --release`.
* Tier FULL (`tools/gate.sh --core-only` / `--rust-only`): **owed on the merged tree** —
  the parent's gate of the merge carries it. The one red already known on this tree is
  `host/tests/real_layers.rs:1373` (I-044), which reproduces on `5ce90e8` untouched.

## Provenance

| arm | command | result |
|---|---|---|
| kernel bench, base | `CUDA_VISIBLE_DEVICES=0 attention_shape_base 50 --by-row --rows 16384 --count 16384 --heads 24` x6, under `tools/gpu-lock.sh` | 92.168 ms, digest `65899561ef5310e9` |
| kernel bench, this commit | same with `attention_shape_wt` | **79.528 ms**, digest `65899561ef5310e9` |
| engine digest | `INFERNO_MODEL_DIR=… INFERNO_SHARD_LOAD=1 INFERNO_DET_RUNS=2 tools/gpu-lock.sh cargo test --release --test real_determinism -- --nocapture` | `58d29f013e3f87df` x2 |
| fast gate | `tools/gpu-lock.sh tools/lane-gate.sh` | passed |
| wall | `WALL_TREE=<slot-15> tools/gpu-lock.sh tools/longwall.sh l2-attn-wt` | **void**, fingerprint `load_average.one`; owed |
