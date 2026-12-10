# The dense path's instruction was a quarter of the pipe: `INFERNO_DENSE_MMA=int8x32`

Lane, 2026-12-09/10. Behind a flag, default off. **No quality budget spent**: the new
tile's products are bit-identical to the shipped one's.

## 1. Where dense actually stood (the measurement the brief asked for first)

The mission's premise was that the dense path issues the **plain FP8** MMA
(`mma.m16n8k32.e4m3.e4m3`, 110.91 TF) and that the block-scaled form would double it.
It does not. SASS of the engine's own kernel:

```
nvcc -arch=sm_120a --cubin -O3 -lineinfo -o gemv.cubin core/src/kernels/gemv.cu
cuobjdump -sass gemv.cubin | grep -oE 'IMMA|HMMA|QMMA|OMMA[^ ;]*' | sort | uniq -c
    128 IMMA.16816.S8.S8.SAT      <- gemv_q8_rows_mma_staged{,_f32x}: the dense path
     16 HMMA.16816.F32.BF16       <- gemv_fp8_rows_hmma_f32x, off by default
      0 any FP8 MMA
```

| arm (the dense path) | instruction | MAC/instruction |
|---|---|---:|
| `gemv_q8_rows_mma_staged` (GDN qkv/z/out, 108 launches @16k) | `IMMA.16816.S8.S8.SAT` (`m8n8k16`) | 1,024 |
| `gemv_q8_rows_mma_staged_f32x` (attn q/k/v/o + `lm_head`, 1,764) | `IMMA.16816.S8.S8.SAT` | 1,024 |
| `gemv_q8_quantize_rows_f32` (the plane) | — | — |
| `moe_dense_f32_gemm` (shared expert, BF16) | `HMMA.16816.F32.BF16` | — |

**Instruction ceilings, one probe, one clock, medians of 7, 8,192 rounds**
(`tools/bench/mma_family_rate.cu`, `tools/gpu-lock.sh`, whole box):

| family | TFLOP/s | MMA/SM/clock |
|---|---:|---:|
| `m16n8k16` bf16 | 55.34 | 0.125 |
| **`m16n8k32` s8** | **219.37** | 0.249 |
| `m16n8k32` e4m3 (plain FP8) | 110.62 | 0.125 |
| `m16n8k64` mxf4nvf4 (ue4m3, 4X) | 435.73 | 0.248 |
| `m16n8k32` mxf8f6f4 e4m3×e2m1 ue8m0 | 218.62 | 0.248 |
| `m16n8k32` f8f6f4 unscaled (e4m3×e2m1) | 110.64 | 0.125 |
| **`m16n8k32` mxf8f6f4 e4m3×e4m3 ue8m0** | **217.12** | 0.248 |
| **`m8n8k16` s8 — what dense issues** | **54.33** | 0.248 |

**Dense achieves 56–74 % of its own instruction's ceiling**, i.e. the tile is well
filled and the instruction is the problem:

| family, chunk 16,384, one replica rank (audited) | TFLOP | ms | TFLOP/s |
|---|---:|---:|---:|
| GDN qkv/z/out (`_staged`) | 68.0 | 2,209.33 | 30.8 |
| attention q/k/v/o + `lm_head` (`_staged_f32x`) | 40.4 | 1,001.47 | 40.3 |
| shared expert (`moe_dense_f32_gemm`, BF16) | 7.7 | 264.37 | 29.2 |
| **dense total** | **116.2** | **3,475.2** = 212 µs/token | 33.4 |

Tile: 64 activation rows × 64 output rows, 4 warps in a 2×2 arrangement, one 32-element
block per stage, **5,376 B of shared** (`Q8MmaTiles` 5,120 + a 64-entry row map 256),
128 threads, **120 registers** → 4 blocks/SM by registers.

## 2. Why the block-scaled rung was not the answer (and what was)

`kind::mxf8f6f4` **does** exist for FP8×FP8 (`m16n8k32...f32.e4m3.e4m3...ue8m0`, 217.12 TF,
first measured here) — but it is **the same pipe and the same rate as the int8 MMA the
tree already has** (219.37 TF, both 0.248 MMA/SM/clock), and it costs precision:

* its weights are `e4m3`, a 3-bit mantissa, and the last time the dense path ran at 3
  bits it measured **KLD 0.06815 against a 0.05568 bar, 22 % outside** (issue-147), while
  the shipped int8 per-32 default is **0.05457**;
* the brief's "keep the mantissa untouched" is not achievable from a per-row f32 scale:
  one power-of-two `ue8m0` per 32 cannot reproduce a per-row scale exactly, so the codes
  must either be rescaled by a non-power-of-two (a requantisation) or re-derived from
  BF16 at load. Either way the precision is 3 bits;
* its remaining deltas are +0.33 GB of dense VRAM (dense is compute-bound, not
  byte-bound) and a cheaper scale encode.

**The 4× was in the int8 family all along**, at identical numerics: `m16n8k32 s8`
contracts 32 K per instruction instead of 16, at the same issue rate.

## 3. The change

`core/src/kernels/gemv.cu`
* `q8_mma32_step`: one `mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32` —
  A four `.b32` (rows `group`, `group+8` × contracted `quad*4`, `16+quad*4`), B two
  `.b32`, C four `.s32`.
* `q8_mma_tile<Source, Out, Wide>`: one body, the MMA chosen at compile time. Both
  widths fill the same `block_sums[4][4][2]` int32 slots — a K-32 instruction covers two
  K-16 row tiles — so **staging, the row map, the per-block int32 flush and the f32
  epilogue are one owner**.
* `gemv_q8_rows_mma32_staged_f32x` and `gemv_q8_rows_mma32_staged`: same arguments, same
  grid, same 5,376 B of shared.

`core/src/kernels/gemv.zig`
* the two entry points and their launchers;
* `INFERNO_DENSE_MMA` = `int8x16` | `int8x32`, read once per staged launch **in this file**
  because this is where both kernels are in scope. Unknown values are **refused**
  (`kernel.KernelError.invalid_value`) and the refusal names `mxfp8` with the number that
  closed it, so a typo cannot silently run the shipped arm.

SASS of the new kernel, same compile:

```
gemv_q8_rows_mma_staged{,_f32x}     32 × IMMA.16816.S8.S8.SAT   120 registers
gemv_q8_rows_mma32_staged{,_f32x}    8 × IMMA.16832.S8.S8.SAT    72 registers
```

**4× the MAC per instruction, a quarter of the instructions, and 48 fewer registers** —
so the wide tile also raises occupancy from 4 blocks/SM to 7 (5,376 B of shared is not
the limit at 99 KB/SM).

## 4. Why bit-identity is the right gate, and how it is asserted

The int32 accumulator is exact at both widths (`32 × 127 × 127 = 516,352` — no
overflow), and the epilogue folds the block's `weight_scale × activation_scale` into
`sums` **once per 32-element block in both widths** (the shipped kernel's `block_sums`
is already declared per block and cleared per block, its two 16-K steps accumulating
into the same int32). So the two products must be the same f32 words, not merely close.

Gates in `gemv.zig`:
* `the K-32 int8 tile is bit-identical to the K-16 one` — f32 product vs the **CPU int8
  reference** (`dotQ8MmaRow`) and vs the K-16 staged tile, at the shared expert's two
  production shapes and the GDN `out_proj`'s 6,144-deep contraction;
* the BF16 entry point (the GDN arm, ~64 % of the dense term) is asserted the same way
  in `checkQ8MmaBf16Agree`, against the reference and the K-16 staged tile.

## 5. Numbers

<!-- filled in below by the measurement section -->
