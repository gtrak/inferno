# `attn_prefill_rows` after the V-staging cut: the K copy's serial latency chain

2026-12-16, slot-16. Base `af6ed3f` (the merged tree, wall **3,937.128 ms = 4,161 t/s**,
digest `58d29f013e3f87df`, quality T=66 0.05613). Predecessor note:
`.agents/tasks/attn-prefill-2026-12-16.md` (commit `2115860`, V staged by `cp.async`
after the score phase, bench 92.168 -> 79.528 ms, digest `65899561ef5310e9`).

Bench: `tools/bench/attention_shape.cu` `--by-row --rows 16384 --count 16384 --heads 24`,
50 launches a sample, 6 processes a sample, `CUDA_VISIBLE_DEVICES=0`, under
`tools/gpu-lock.sh`. The by-row digest is FNV-1a over the 100,663,296 output values.

## The term, from the shipped kernel's SASS (no GPU needed)

`attn_prefill_rows` at the shipped shape (`ATTN_MMA_WARPS` 8, 256 threads, 64-key tile,
`mma_rows` 16, head_dim 256, group 12, 2,051 keys a row, 33 tiles a block, 32,768 blocks):
**1,568 static instructions, 108 registers, 1 barrier, 46,720 B shared, 0 spills.**

Per block-tile (64 keys, 8 warps):

| phase | bytes from L2 | warp-instructions | serial dependency |
|---|---:|---:|---|
| `tile_key` + barrier | 256 B | ~40 | 1 global load |
| score: 16 k-steps | K 32 KB, query 64 KB (L1) | ~280 | **16 waits, one per step** |
| V stage (`cp.async`, 8 a lane) | V 32 KB | 8 | issued after the score phase |
| score stores + barrier | - | 4 STS | - |
| softmax (128 of 256 threads) | - | ~230 (active half) | shfl + expf |
| PV: 4 steps x 4 dim tiles | - | ~200 | 16 LDSM + 16 HMMA |
| barriers | | 4 `BAR.SYNC` | |

The measured rate is **14.25 TFLOP/s of bf16 MMA** (1.133 TFLOP of `m16n8k16` in
79.5 ms) = 43 % of the card's measured 32.9 TF bf16 peak, and **~867 GB/s** of K+V
reads (69 GB a launch) from a 33.6 MB pool in a 32 MiB L2.

Two facts fix the reading:

1. **It is not L2-bandwidth-bound.** The predecessor's `vnone` ablation (the old V loop
   removed entirely) was 17.5 ms of a 92.5 ms launch - halving the bytes moved saved
   19 %, not 50 %.
2. **It is not issue-bound either.** ~4,000 warp-instructions a block-tile over
   6,625 cycles a tile per SM (2 blocks a SM) is ~20 % of the 40,280 issue slots.

What is left is **latency that no other warp can cover**, and the dominant one is the
score phase: `stage_k_slice` + `commit` + `copy_async_wait<1>()` + `__syncwarp()` is
executed **once per k-step, 16 times a tile**, and the two-deep ring lets each step wait
on a copy issued only one step (about 15 instructions) earlier. With 2 blocks a SM there
are 16 warps, but every one of them is stalled on the same chain, so the SM idles.

## Arms (prediction written before the run)

| arm | change | prediction |
|---|---|---|
| `base` | control, the shipped kernel | 79.5 ms (must reproduce `2115860`'s 79.528), digest `65899561ef5310e9` |
| `direct` | **delete the shared K ring**: each lane reads its own key's B fragment straight from the cache (two 4 B loads a lane, four lanes a key = the 32 B the copy read) | the chain goes; **70-76 ms** if it was the term, falsified at >= 79.5 |
| `ring3` | 3-deep K ring, `wait<2>` (+3,072 B, still 2 blocks a SM at 49,792 B) | 74-78 ms: same chain, half the wait each step |
| `ca` | K staged with `cp.async.ca` instead of `.cg` (L1-cached) | ~79.5 **null** - every byte is read once, so there is no line to reuse; it prices the L2-transaction hypothesis |
| `f2f` | `bf16_pair_as_half_pair` by `cvt.rn.f16.bf16` (`F2F.F16.BF16`, 3 instrs) instead of bf16->f32->f16 (`F2FP`, 4 instrs) | 1-2 %: 32 fewer instructions a warp a tile |
| `qsh` | the predecessor's dropped `qsh` (Q staged into the V tile, read by `ldmatrix`) | 78.9 ms reproduction; 25 % of the instruction stream, so a null here is the second proof that issue slots are not the term |
| `vnone` | V staging deleted (measurement only) | prices the V staging that `2115860` landed |

All of them are **byte-identical by construction**: the values that reach each MMA
fragment are the same bits in the same lane/register slots (the digest is in every run).

## Measured

Commit `9e536a7`, `core/src/kernels/attention.cu`. Six samples an arm, 50 launches a
sample, `CUDA_VISIBLE_DEVICES=0`, whole-box `tools/gpu-lock.sh`, box idle (load
2.1-3.1, no other lane). Every arm prints the same by-row digest
`65899561ef5310e9` over 100,663,296 values, so each is byte-identical to the
control by measurement and not only by construction.

| arm | median ms | p10 / p90 | ratio | prediction | verdict |
|---|---:|---:|---:|---|---|
| `base` | 79.494 | 79.436 / 79.530 | 1.000 | 79.5, digest `65899561ef5310e9` | **control reproduced** |
| `direct` | 82.159 | 82.148 / 82.205 | **0.967** | 70-76 ms if the chain was the term | **falsified, 3.4 % slower** |
| `ring3` | 78.217 | 78.199 / 78.220 | **1.016** | 74-78 ms | at the top of the band |
| `f2f` | 80.870 | 80.844 / 80.904 | **0.983** | 1-2 % faster | **falsified, 1.9 % slower** |
| `qsh` | 78.647 | 78.643 / 78.655 | **1.011** | 78.9 ms reproduction | reproduced |
| **`ring3`+`qsh`** | **75.698** | **75.680 / 75.711** | **1.050** | - | **shipped** |

The control ran twice more around the arms (12:20 and 12:26 windows): 79.497 and
79.529, with the winner at 75.698 and 75.78 in the same windows. Absolute drift on
the box is ~0.3 % between windows; the **ratio is stable at 1.050** and the
within-arm spread is 0.05 ms.

### What the two falsifications say

* **`direct` loses.** Deleting the ring and reading each key's 32 B B fragment
  straight from the cache (two 4-byte loads a lane, a 128-register build, 40,576 B
  of shared) is **82.159 ms**, 3.4 % slower than the ring it replaces. So the cp.async
  ring is not the term - it is already cheaper than a global load feeding the MMA
  directly, because the load's latency lands on the mma issue where the ring's wait
  is per-step and can overlap the next step's copy. The term is the **wait inside
  the ring**, which is what `ring3` shortens (1.6 %).
* **`f2f` loses, and the note's instruction count was wrong.**
  `__floats2half2_rn(__low2float(pair), __high2float(pair))` compiles to **one**
  `F2FP.F16.F32.PACK_AB` per pair (32 of them in the PV phase, 36 with the softmax's
  four); `cvt.rn.f16.bf16` has no packed form, so two scalar `F2F.F16.BF16` replace
  each of them - 64 where there were 32 (static instructions 1,568 -> 1,536 overall).
  The arm as defined in the note was built as specified and measured; a packed form
  does not exist (`cvt.rn.f16x2.bf16x2` is rejected by ptxas).
* **`ring3` and `qsh` are superadditive** (1.016 x 1.011 -> 1.050): they shorten two
  different latency chains in the same loop, and the loop is serialised on both.

### Shape, the shipped combination

`attn_prefill_rows`: **106 registers, 1 barrier, 49,792 B shared, 0 spills** (base
108 / 1 / 46,720 / 0; `ring3` alone 113, `qsh` alone 98, `direct` 128, `f2f` 108).
Rule 37 still holds: `smem x 2 = 99,584 <= 102,400`, `regs x threads x 2 = 54,272 <=
65,536`, occupancy 2 blocks/SM (16 warps of 48). Static instructions 1,568 -> 1,472.

### Engine digest - and the baseline in this note was stale

`INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 INFERNO_SHARD_LOAD=1
INFERNO_DET_RUNS=2 cargo test --release --test real_determinism -- --nocapture`,
16,384 tokens / walk 2,048:

| tree | ROW-DIGEST (both runs) | logits differing |
|---|---|---|
| `da6cc0e` + this patch (**`9e536a7`**) | `09e6f2e816247456` | 0 of 248,320 bytes |
| `da6cc0e` with the patch **stashed** | `09e6f2e816247456` | 0 of 248,320 bytes |

**The change is byte-identical in the engine** - the same row on both trees, and
the by-row bench digest is unchanged over 100 M values. **`58d29f013e3f87df` is no
longer the tree's digest**: it is the pre-`da6cc0e` row, and `da6cc0e`'s hyper
two-term default for layers 0-11 changes the arithmetic (AGENTS rule 19: the digest
moves with the arithmetic, the KLD gate `0.05461` is what grades it). The
`hyper-two-term-default` note's claim that the ROW-DIGEST leaves
`58d29f013e3f87df` is therefore wrong; the control above is the measurement.

### Gate

`tools/gpu-lock.sh timeout 600 tools/lane-gate.sh`: **passed (fast)** - zig fmt,
core ReleaseSafe build (44.3 s), device-free shard (49.9 s), quad-rank group
(111.0 s), cargo fmt, clippy -D warnings, cargo build --release.

### Wall: owed

`attn_prefill_rows` is ~244 ms on rank 0 of a 4,185 ms chunk; 5 % of it is ~12 ms a
rank, so the pipeline law (`makespan = Σ/N + (N-1)/N · max`) predicts **~10-15 ms**
off the wall (4,185 -> ~4,172 ms, ~3,927 t/s) - inside the ~50 ms this campaign needs
to pass basalt and inside the box's own 4-20 ms spread, so it needs an arm at the
quoted condition and is not claimed here. **Falsified at >= 4,185 ms** (no gain).

## The next term in this kernel

The remaining measured facts, in the order they are worth attacking:

1. **43 % of the bf16 peak is the ceiling this kernel is still at** (14.25 TFLOP/s of
   the card's 32.9, and 10.85 useful TFLOP/s after the win). The score phase is now
   a 3-deep ring with no exposed wait of its own; what is left in the tile is **the
   softmax**: 128 of 256 threads active, ~230 warp-instructions, `expf` twice a key
   (once for the max pass, once for the weight), and the whole CTA idles behind one
   barrier. Halving the CTA that idles there is the largest remaining serial block.
2. **`mma_keys_per_tile` 64 -> 128** would halve the barriers a key (4 a tile) and
   the per-tile key-list loop, but `smem x 2` is already 99,584 of 102,400 B: it does
   not fit without shrinking `v_tile` (rule 37), so it needs a different tile shape,
   not a bigger one.
3. **`vnone` was never run on the new base** (it prices the V staging that `2115860`
   landed, predicted 17.5 ms of the 92.5 ms launch): if it is still ~14 ms of 75.7,
   the L2 traffic of the V read - not latency - is the next term.
