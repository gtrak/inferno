# `w4a8` is killed by its operand format, not by a wall

Lane, 2026-12-10, on `main` at `f01cb9c`. The ladder's fifth value —
`INFERNO_EXPERT_MMA=w4a8`, FP4 weights × FP8 activations — cannot be built as
specified, and this note is the measurement that says so. Nothing in the engine
changed: the finding is one `ptxas` matrix and one rate probe, both reproduced
below.

## 1. The instruction exists, is native, and is fast

`mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0`
assembles to **`QMMA.SF.16832.F32.E4M3.E2M1.E8`** on `sm_120a` and issues at
**218.56 TFLOP/s** (0.248 MMA/SM/clock, **3.94× bf16**), so nothing here is
emulated and the family is not the problem.

## 2. It accepts one scale form, and that form is not the checkpoint's

`ptxas` V13.2.86, `-gencode arch=compute_120a,code=sm_120a`, every scale-vector
length and scale dtype the mixed family could plausibly take:

| spelling | verdict |
|---|---|
| `...scale_vec::1X...ue8m0` | **ACCEPTED** → `QMMA.SF.16832.F32.E4M3.E2M1.E8` |
| `...scale_vec::1X...ue4m3` | REJECT `Incorrect instruction type specified for mma with shape '.m16n8k32'` |
| `...scale_vec::2X...ue8m0` | REJECT `Illegal modifier '.scale_vec::2X' for instruction 'mma'` |
| `...scale_vec::2X...ue4m3` | REJECT `Incorrect instruction type specified for mma with shape '.m16n8k32'` |
| `...scale_vec::4X...ue4m3` | REJECT `Incorrect instruction type specified for mma with shape '.m16n8k32'` |
| `kind::mxf4nvf4...scale_vec::4X...ue4m3` (control) | ACCEPTED → `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` |

So the mixed family's scale factor is **one `ue8m0` — a power of two — per 32
elements on each operand**, with no per-16 form and no non-power-of-two form.

The checkpoint carries the opposite: `model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale`
is `F8_E4M3` `[640, 160]` against a `U8` `[640, 1280]` weight, i.e. **one `e4m3`
per 16** weights (plus an `F32` per-tensor `weight_scale_2` that rides the f32
accumulation). That is exactly what `mxf4nvf4` wants and what our fp4 rung reads
in place today (`omma_nvfp4`, `core/src/kernels/moe.cu:220` — `.ue4m3`,
`scale_vec::4X`).

Three of the `e4m3` scale's four mantissa bits (8 significand values per
exponent against `ue8m0`'s one) have nowhere to go in the mixed instruction, and
its 16-element granularity has no slot either. Neither mismatch is a
permutation, so "weights as stored, the model's own block scales on the FP4
operand" is not expressible in hardware.

## 3. The one in-place route is rate-identical to bf16

The mixed family's *unscaled* form does exist —
`mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e2m1.f32` →
`QMMA.16832.F32.E4M3.E2M1` — and it has no scale operands at all, so it can read
the checkpoint's nibbles in place. Two things make it useless:

1. It issues at **110.65 TFLOP/s**, exactly half the block-scaled form's
   218.56: the 3.94× is a property of the *block-scaled* pipe, not of FP8
   operands.
2. With no scale operand, a per-16 weight scale can only be applied by splitting
   K at 16 into two masked partials and scaling each partial sum in f32 — two
   MMA issues per 32-K, so **110.65 / 2 = 55.3 TFLOP/s effective, 1.00× bf16**,
   before the eight extra f32 multiply-adds per MMA and the second activation
   tile that a two-partial scheme costs.

A rung whose MMA ceiling equals bf16's and whose non-MMA work is strictly larger
cannot win, so this route is closed by arithmetic rather than by an attempt.

## 4. The rates, measured on this box

`tools/bench/mma_family_rate.cu` with the unscaled arm added, one RTX 5060 Ti,
4 warps/block, 8 chains, 8,192 rounds, medians of 7, one process under
`tools/gpu-lock.sh`, busiest card 2 MiB:

| family | TFLOP/s | MMA/SM/clock | vs bf16 |
|---|---:|---:|---:|
| `m16n8k16 bf16` | 55.52 | 0.125 | 1.00× |
| `m16n8k32 s8` | 219.63 | 0.249 | 3.96× |
| `m16n8k32 e4m3` | 110.91 | 0.125 | 2.00× |
| `m16n8k64 mxf4nvf4` | 436.17 | 0.248 | 7.86× |
| `m16n8k32 mxf8f6f4` | 218.56 | 0.248 | 3.94× |
| `m16n8k32 f8f6f4` unscaled | 110.65 | 0.125 | 1.99× |

The block-scaled forms (0.248 MMA/SM/clock) run on **twice** the pipe the
unscaled ones (0.125) do, which is why the same 4,096 MAC per instruction is
worth 2× more in `mxf8f6f4` than in `e4m3` or in the unscaled mixed form.

## 5. What this closes, and what it does not

* **Closed: the precision axis at the instruction level.** There is no
  FP4-weight × FP8-activation rung that reads this checkpoint's scales in place.
  The only expressible w4a8 is a load-time NVFP4 → MXFP4 requantisation (per-32
  `ue8m0`), which is a lossy weight-format change — up to a bit of effective
  weight precision — for 1.45× the fp4 rung's instruction rate. It was refused
  on 2026-12-10 against a 0.00053 KLD margin: that is basalt's `DQ8` trade made
  against our own bar.
* **Not closed, and now the *cheapest* rung on the ladder: `mxf4nvf4` at 436
  TFLOP/s is the checkpoint's own `e4m3` / `scale_vec::4X` format, read in place
  with zero requantisation loss.** The format-native path is the fp4 rung, not
  w4a8, and it is 7.86× bf16. Its measured failure was never the instruction:
  its expert GEMM was **1.88×** the bf16 one per 4,096-token forward
  (993.62 → 530.68 ms) while the forward was 33 % slower, because the FP4
  activation quantiser and the per-tile schedule cost more off the GEMM than the
  GEMM saved. That is an implementation cost with a named shape, not a hardware
  limit.

## 6. Reproduction

```
# the format matrix (each spelling compiled on its own)
/usr/local/cuda-13.2/bin/nvcc -gencode arch=compute_120a,code=sm_120a \
    -O3 -std=c++17 -cubin -o t.cubin t.cu
/usr/local/cuda-13.2/bin/cuobjdump -sass t.cubin | grep -E 'QMMA|OMMA'

# the rates
/usr/local/cuda-13.2/bin/nvcc -gencode arch=compute_120a,code=sm_120a -O3 \
    -std=c++17 -o /tmp/mma_family_rate tools/bench/mma_family_rate.cu
tools/gpu-lock.sh /tmp/mma_family_rate 8192
```
