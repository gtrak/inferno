# `w4a8` reopened: the closure was measured against the wrong instruction

**Verdict, in the order the gates run.**

1. **`4X` + `f32.ue4m3` + `m16n8k64` is real at the recorded rate** — 439.52 TF
   register-fed, and **400.43 TF** with its operand path (A through
   `ldmatrix.x4`, B and the scale words through `ld.shared`) in the tile shape
   the shipped expert kernels use. The format gate passes with ~9 % to spare.
2. **The checkpoint needs no re-quantisation.** Its expert tensors are `U8
   [N, K/2]` (e2m1 nibbles) + `F8_E4M3 [N, K/16]` (**one e4m3 scale per 16
   values, per-16 consecutive**) + an `F32` per-tensor scale. That is the
   operand format `4X`/`ue4m3` consumes, and our in-place expert kernel already
   reads it exactly as it lies on disk.
3. **The wall does not follow from it, and that is the finding that matters.**
   The expert GEMM is one term inside a `moe` stage that is itself 37 % of the
   262 k wall, and the `moe` stage is dominated by expert-weight fetch, not
   arithmetic. Reaching 1,000–2,000 ms of expert time at 262 k is not available
   on this axis; see §4.

## 1. Why the closure was wrong

`w4a8` was closed as *"ptxas accepts only `scale_vec::1X` + `ue8m0` per-32; the
checkpoint carries `e4m3` per-16 → 55.3 TF = 1.00× bf16"*.

Every clause of that is true of **`kind::mxf8f6f4`**, the *mixed-width* family
(8-bit activations × 4-bit weights), which takes `.scale_vec::1X` with `ue8m0`
and asserts `VS == 32` in the CUTLASS reference
(`.agents/design/mma-sm120-nvfp4.md` §6, `.agents/reference/cutlass/mma_sm120.hpp:2604`).
It was then read as a statement about the NVFP4 *instruction* our checkpoint's
own format feeds. It is not one: `kind::mxf4nvf4.block_scale.scale_vec::4X`
takes `f32.ue4m3`, one scale per 16 values — `4X` **means** four scale bytes per
64 contracted values.

So `w4a8` as *mixed 8×4-bit* is genuinely closed, for the right reason and
independently of this note. What was never asked is the question this note
answers: does the checkpoint's own 4-bit × 4-bit format run at hardware rate
with its operands in shared memory, in the tile shape the shipped expert
kernels use?

## 2. The rate (`tools/bench/mma_family_rate.cu`)

One RTX 5060 Ti, 36 SMs, 2,647 MHz (reported), medians of 7 samples, three loop
lengths, one block per SM. `mma_fp4_4x_ue4m3` names the asm string **once** and
both arms below issue that one helper, so the two rows differ only in how the
operands arrive.

| arm | 32,768 rounds | 8,192 | 1,024 | MMA/SM/clock | vs bf16 |
|---|---:|---:|---:|---:|---:|
| registers, `m16n8k64` `4X` `ue4m3` | **439.52** | 439.53 | 414.25 | 0.248 | 7.88× |
| **smem + `ldmatrix.x4`, shipped tile shape** | **400.43** | 411.09 | 409.27 | 0.233 | 7.18× |

bf16 in the same run: 55.75. int8 `m16n8k32`: 221.31. So the checkpoint's
format is **7.2–7.9× bf16**, i.e. 91 % of the instruction's own ceiling is
reachable *with* its operand path — the operand path costs 8.9 %, not the 4× a
register-based path was being charged for.

The smem arm is basalt's `gemm_kernel` geometry: 256 threads, 8 warps, each
64 tokens × 32 weight rows, 4 m-tiles × 4 n-tiles riding one weight fragment, 2
k groups per round. Its smem images are the blob layout (`32` code bytes + `4`
scale bytes per 64 values in 80-byte 16B-aligned rows, the four 16B chunks
rotated by `swz`), the two stages alternate by round parity so no load is
loop-invariant, and `ptxas -v` reports 117 registers, 0 spills.

**SASS, not the source, is the evidence:** `cuobjdump -sass` on the smem arm
shows `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` ×32, `LDSM.16.M88.4` ×8 and 28
`LDS` per warp-round, so the loop is the instruction plus its real operand path
and the number is the tensor pipe's, not a compiler's.

`core/src/kernels/fp4_mma_probe.cu` already carries this exact instruction as a
SASS verdict (`OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`, `bench/fp4-mma-probe.txt`)
— the *capability* half was in the tree and correct; only the *rate with an
operand path* was missing.

## 3. What the checkpoint actually stores (read, not assumed)

`model.language_model.layers.0.mlp.experts.0.gate_proj`, straight out of
`safetensors` headers plus a byte dump of the planes:

| tensor | dtype | shape | B | what it is |
|---|---|---|---:|---|
| `weight` | `U8` | `[640, 1280]` | 819,200 | N=640 rows × K/2=1280 bytes; **e2m1 nibbles**, 2 per byte, along K |
| `weight_scale` | `F8_E4M3` | `[640, 160]` | 102,400 | **one e4m3 per 16 weights**, K/16 = 160 per row, row-major so a row's 160 scales are consecutive |
| `weight_scale_2` | `F32` | `[]` | 4 | per-tensor scale (6.612e-05), the epilogue multiply |
| `input_scale` | `F32` | `[]` | 4 | the calibration's activation scale; our kernels quantise activations per row and do not use it |

`down_proj` is `U8 [2560, 320]` + `F8_E4M3 [2560, 40]`, i.e. K=640, same rule.

**The scale dtype is e4m3 and not ue8m0, and that is testable rather than
readable**: over all 102,400 scale bytes of that tensor the sign bit is set
**0 times**, and the mantissa histogram is spread over all eight values
(`0:12,966 1:15,298 2:14,270 3:13,049 4:13,251 5:11,977 6:11,068 7:10,521`).
A `ue8m0` scale is a power of two — 100 % zero mantissas — so these are real
e4m3 values. Exponents run 11–15 with a median block scale of **80.0**
(block amax/6, ModelOpt's convention) and a maximum of 448.

**So: e2m1 payload + e4m3 per-16 scales + an f32 per-tensor scalar — exactly
the `4X` / `ue4m3` operand format. No re-quantisation, no re-rounding, no
quality arm for a format change.** The only transformation the blob layout asks
for is an *interleave* — 32 nibble bytes then 4 scale bytes per 64 values, per
row — and even that is optional: `moe_grouped_gemm_inplace` already streams the
two planes in place (`16` B code chunks and `4` B scale chunks per row per k
tile), so nothing on disk has to move for a `4X` kernel to read it.

One caveat worth writing down because it is a trap for a repack: the nibble
order within a 16-value block is **not** the same in our checkpoint and in
basalt's own quantiser output. Ours is `k, k+1` in one byte, low nibble first
(`pack_nvfp4.zig`'s `readWord`, verified by the engine's own logits);
basalt's `quantize_kernel` writes `j` low / `j+8` high in an 8-byte sub-block.
A blob copied byte-for-byte is safe; a blob rebuilt through their code would
permute K within each 16.

## 4. What the wall can and cannot get — the honest arithmetic

Measured on this branch, four-card layer-split, chunk 16,384, **walk 4,096,
context 262,144, past 49,152**, `perfbench --scenario forward`, 6 samples,
warm-up 1 (dev cadence: **unquotable**, and it is a reproduction of the recorded
arm, not a new number). `buff/cache` 58.1 GB, load 0.22, one arm per process
under `tools/gpu-lock.sh`.

`forward: median 19,684.9 ms = 832 t/s`, against the recorded **19,690.8 ms /
832** — the tree matches history, so the decomposition below is the recorded
wall's.

| rank | forward ms | **moe ms** | hop wait ms | compute ms | cold fetches | fetch GB | achieved | exposed ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8,875.4 | 2,818.3 | 2,232.8 | 6,642.6 | 0 | 0.000 | – | 0.0 |
| 1 | 12,191.6 | 4,750.2 | 3,860.1 | 8,331.5 | 5,916 | 16.357 | 6.70 GB/s | 937.1 |
| 2 | **17,070.1** | **9,354.4** | 4,031.2 | 13,038.9 | 18,171 | 50.241 | 6.70 GB/s | 2,866.5 |
| 3 (wall) | **19,671.3** | 7,212.0 | 9,425.9 | 10,245.5 | 12,752 | 35.258 | 6.82 GB/s | 1,962.0 |

Rank 2's `moe` is **9,354.4 ms**, i.e. the 9,354 ms baseline in the brief, and
rank 3's forward is 19,671 ms, i.e. the 19,685 ms wall. Three facts then decide
the axis:

1. **`moe` is not the expert GEMM.** It is the whole routed block — router topk,
   permute, quantise, the grouped GEMM launches, silu, scatter, combine and, at
   this shape, the wait for expert weights. Rank 2's `moe` spans 50.2 GB of
   host fetch at 6.70 GB/s = **7.5 s of copy span** inside a 9.35 s term, of
   which 2.87 s is exposed. Rank 0, which fetches nothing, has `moe` 2,818 ms.
   The two ranks differ by 6.5 s almost entirely because one of them is waiting
   for bytes.
2. **The routed GEMM's own share is small.** The recorded per-kernel audit at
   this shape puts the five MoE routed kernels' device time at **1,961 ms
   across all four ranks** (~490 ms/rank, ×8 from 12.5 % coverage) — ~7 % of
   rank 3's `moe` term and **~2.5 % of the 19.7 s wall**. That audit is the
   previous arm's, not re-measured here; the audit arm I started did not reach
   its event dump before it was stopped, so this is the one number in this note
   that is quoted from history rather than re-taken.
3. **Host launch cost is not the term either.** The host tally from the same
   arm: an 8,192-token forward issues **5,684 launches costing 14,559 µs** of
   host launch time (2.56 µs each) against a 6,677 ms forward — **0.2 %**.

So the ceiling of *any* expert-GEMM work, including a perfect one, is a few
percent of this wall, and the 4× tiling lever that basalt's geometry offers (8
warps sharing one weight stage = 128 rows per block instead of 32) buys either
67 % fewer weight reads or 33 % more padded MMA depending on which way the
padding at 80 rows/expert/slice falls — a bet on a term worth ~2.5 %.

**One sentence, as asked:** the expert path cannot plausibly reach
1,000–2,000 ms at 262 k, because the entire `moe` stage on the slowest rank is
9,354 ms of a 19,671 ms wall and most of *it* is a copy that is already running
at wire rate — zeroing the whole stage on every rank leaves a wall of ~11–12 s
(≈1,400 t/s), so 5,500 t/s needs the hop wait and the non-expert 3,000 ms to
fall by an order of magnitude as well, not the experts.

### The third finding, deliberately not chased here

The same host tally reports **`host blocked 1,433,885 us for 8192 tokens`**
across 854 copy barriers (1.43 s of a 6.68 s forward spent with the host thread
blocked on copies). That is larger than the whole expert GEMM term and it is
not on this axis; it belongs to whichever lane owns the copy-barrier supply
path.

## 5. Where the next step actually is

Not in the expert GEMM. In order of measured size at 262 k:

1. **hop wait, 9,426 ms of the wall rank's 19,671** — the layer-split pipeline,
   i.e. ranks 0–2 each finishing their 12 layers late. Rank 2's `moe` (9,354) is
   the term that makes it late, and rank 2's `moe` is 50 GB of fetch.
2. **the exposed fetch, 1.96 s (rank 3) / 2.87 s (rank 2)** — already at 6.7 GB/s
   against a measured 6.62 GB/s link, so this is a *topology* problem
   (bifurcated x4), not a copy-loop problem.
3. **the host copy-barrier block, 1.43 s per 8 k-token forward.**
4. the routed expert GEMM, ~0.5 s/rank.

## Reproduction

```
# rate, both arms (no engine, one card, ~15 s)
nvcc -gencode arch=compute_120a,code=sm_120a -O3 -D__CUDA_ARCH_SPECIFIC__ \
     -o /tmp/mma_family_rate tools/bench/mma_family_rate.cu
tools/gpu-lock.sh /tmp/mma_family_rate 32768

# the 262 k shape (four cards, ~30 min, 6 samples, warm-up 12 for a quotable one)
tools/gpu-lock.sh tools/longwall.sh base INFERNO_MICRO_BATCH=4096
```

`-gencode arch=compute_120a,code=sm_120a` is mandatory: plain `-arch=sm_120a`
makes this toolchain emit `compute_120.ptx` and ptxas then rejects every
block-scaled form.
