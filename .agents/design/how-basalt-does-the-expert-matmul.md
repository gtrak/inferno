# How basalt does the expert matmul — and what it says about our design

Source: their own code (`/home/gary/opt/basalt/git`) and their own pack report (`/home/gary/opt/basalt/models/PACK-COMPARISON.md`).
Read at the user's request for a specific comparison; broad-stroke, not a design mine.

## Decode: integer dot product, not tensor cores, with quantised ACTIVATIONS
- Expert weights stay **NVFP4 with UE4M3 block scales** ("bit for bit — byte-identical layout", QAD report line 57). They do **not** requantise experts
  for the served pack; DQ8 is the **dense** weights and the PLE table (Q8_0, 170 B/row).
- **Activations are quantised per step**: `q8_1_store(xi, (block_q8_1*) xq, i)` in `dec_moe_kernels.cuh:121` — int8 with a per-32-block **float** scale
  (llama.cpp's `Q8_1` layout), which the down-projection and gate/up kernels consume.
- The inner product is **integer**: `gu2.cuh` (included by `iq_kernels.cu`) does warp-level integer dot products over dequantised block values, then applies
  the block-scale product as a fused float multiply-add (`s += apply`). **Two rows per warp**, so one activation load serves both; gate and up share it.
  It supports the integer grid formats (IQ1_S..IQ3_S, Q2_0, IQ4_XS) plus their NVFP4 path.
- **Prefill** uses a different family: `q8_gemm.cu` — "2-CTA/SM warp-specialized Blackwell TMA + int8 tensor-core GEMM for block-32 Q8_0 matrices",
  `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`, 35 KiB shared/CTA, two CTAs per SM. And `moe_mmq.cu` is llama.cpp's MMQ (`src/prefill/mmq/`, MIT),
  ported, with a gather kernel that concatenates per-expert blobs including the 16-byte NVFP4 scale tail.

**So the answer to "how does basalt do the expert GEMV": 4-bit weights, int8 activations, integer arithmetic, 2 rows per warp, fused gate/up — no tensor
cores at M=1.** Tensor cores appear only in prefill (int8 MMA), which is exactly where they pay.

## Their own conclusion, in their words: fit decides speed, format decides quality
> "What decides speed here is fit, not bits per weight… QAD, DQ8, DQ6_K and FP4Local all keep 63.3 GiB of NVFP4 experts and are fully resident:
> **0 bytes read from the pack file while decoding**." … "UD-Q4_K_XL's experts are Q4_K, 71.7 GiB, which does not fit: 11 % of expert lookups went to the
> SSD and the bench read **1.06 TB** from the file, which is the whole **2.9× prefill gap**. Raising `--resident-budget-gib` to 44 cut the file reads to
> 291 GB and lifted decode **82 → 102 t/s**, confirming fit as the cause."

Served config: `--layer-split 9,21,35 --split-device 2,3,1 --resident-budget-gib 37 --prefill 16384 --spec 8 --kv fp16 --max-context 262144
--resident-experts --suffix-draft 8`. **Layer-split residency, not expert-parallel streaming.** Measured **pp16k 2,298 t/s**, decode **102 t/s**,
KLD mean **0.05568**, top-1 agreement **92.26 %**, PPL 3.2894 against a BF16 base of 3.2733 (wikitext-2, 100 chunks, T 3).

## What this says about us, stated plainly
1. **They quantise activations; we refused to.** Our expert family is a GEMV over dequantised weights at **5.13 TFLOP/s FFMA**. Theirs is an integer
   dot product at roughly 4× that per lane, on the same 4-bit weights, with the activation's precision traded away — and their quality gate says KLD 0.0557.
   **The "W8A8 refused" position is the single biggest performance decision in this project, and the competitor takes the other side of it.** Whether the bar
   is met is a *measurement* question we have not asked in their units.
2. **They are resident; we stream.** Their speed conclusion is fit. Our engine's fetch pool moves **9.9 MB/token** at chunk 4,096; theirs moves **zero expert
   bytes during decode**. We have **66.6 GB of VRAM** and a **68 GB** expert tier — **~1.4 GB short of full residency**, which is the wedged door.
3. **Their prefill number on this box is 2,298 t/s at 16 k, ours is 88.48 at 4 k** — 26×, and the gap is not one kernel.

## The comparisons that need to be made before any of this is acted on
- **Put our KL on their scale.** Ours is a natural-text mean KL (`1.4686e-1` on the 66-id arm, `2.9998e-1` on 2,103 ids); theirs is a KLD mean over 100
  wikitext-2 chunks at T 3 against a BF16 base. **These are not obviously the same quantity** and I will not claim our quality is better or worse until one
  arm is measured in their units. A wrong comparison here would be the same error class as tonight's "84 % of the wall".
- **Ask the residency question with their arithmetic**: 66.6 GB VRAM − (dense 3.55 + KV at the target context + arena) against a 68 GB expert tier, with host
  RAM as the second tier the way they do it. If a layer-split residency layout fits where expert-parallel streaming does not, that is a larger lever than any
  kernel on the board.
