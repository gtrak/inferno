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

(filled in below when the GPU lock is released)
