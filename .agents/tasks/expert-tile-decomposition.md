# The expert tile's rate, decomposed — and why the 2× is not there

Lane, 2026-12-10, on `main` at `3598a3e`. Instrument: `tools/bench/moe_fused_block.cu`,
one card, medians of 6-8 samples x 3-5 repetitions, every run under `tools/gpu-lock.sh`,
no build during a measurement. The shipped kernels are **unchanged** by this lane: the
question was where the fused expert block's 1.129 ms goes, and the answer closes the axis
rather than opening it.

## 1. The shape, and what is measured

One **schedule entry** of a 16,384-token chunk: 10 experts (the tier's `capacity`), 4,640
gathered rows, 150 tile-map slots - the entry `launch-census.md` §4 measures as 35.4 a layer.
Two launches an entry: the fused gate/up/`silu` pair (`moe_grouped_dequant_hmma_pair`,
10 column blocks) and the down projection (`moe_grouped_dequant_hmma`, 20 column blocks),
32 rows x 64 k per block-stage, two resident blocks per SM, 45,056 B of shared.

FLOP basis: `2 * tiles * 32 rows * (2 * 640 * 2560 + 2560 * 640)` = 47.2 GFLOP an entry, i.e.
padded tiles, the same basis the census uses.

| launch | ms | TFLOP/s | MMA issued | floor at 55.73 TF |
|---|---:|---:|---:|---:|
| fused gate/up pair | **1.129** | **27.9** | 7.68 M | 0.564 ms |
| down | 0.551 | 28.5 | 3.84 M | 0.282 ms |
| entry | 1.679 | 28.1 | 11.52 M | 0.846 ms |

The two shipped kernels priced **directly** (not through the harness's copies) are 1.185 ms
and 0.551 ms - see §4, which is where the 4.6 % this paragraph ignores comes from.

The MMA floor is arithmetic, not a probe: 11.52 M `m16n8k16` at the 55.73 TF instruction rate
this part measures (`tools/bench/mma_family_rate.cu`) is 0.846 ms of the entry's 1.679, i.e.
**50 %**. A 2× on the expert path would therefore need every non-MMA term to vanish *and*
the pipe to run at 100 % of its own ceiling.

## 2. The decomposition (fused pair launch, 1.129 ms)

Each row removes exactly one term and keeps every other line: `A - X` is that term's cost.
All arms are verbatim copies of the shipped body in one binary, and the control is that copy
against the shipped kernel (`0 of 2,969,600` `moe_act` words and `0 of 11,878,400`
down-product words differ, and the same for the two 32-bit/`ldmatrix` arms).

| arm | what it removes | ms | TFLOP/s | vs ship |
|---|---|---:|---:|---:|
| A | the shipped block, verbatim | **1.129** | 27.9 | - |
| B | the B fragments, from registers | 0.916 | 34.3 | **-18.9 %** |
| D | the FP4 dequant chain, replaced by a fill | 0.946 | 33.3 | **-16.2 %** |
| S | `silu` replaced by a multiply (same accs) | 1.007 | 31.2 | -10.8 % |
| P | the B pair as one 32-bit `ld.shared` | 1.007 | 31.2 | -10.8 % |
| X | the A fragments, from registers | 1.023 | 30.7 | -9.4 % |
| H | the ue4m3 scale via `cvt.rn.satfinite.bf16x2.e4m3x2` | 1.051 | 29.9 | -6.9 % |
| L | one of the two per-stage barriers | 1.083 | 29.0 | -4.1 % |
| M | the B fragments via two `ldmatrix.x4` a step | 1.103 | 28.5 | -2.3 % |
| G | the gather (identity rows) | 1.116 | 28.2 | -1.2 % |
| **F** | **all of the above at once** (MMA + barriers + loop only) | **0.709** | **44.4** | **-37.2 %** |

The last column is the pair launch, `(1.129 - ms) / 1.129`; the second run of the same
harness at 6 samples x 3 repetitions (in the same file, `MOE_FUSED_VERBOSE=1` prints the
per-sample values) reproduces every row within 0.4 %.

Two things the table says that the individual rows cannot:

1. **The MMA issue is 0.709 ms of the 1.129 (63 %), and it is there because the block issues
   128 `m16n8k16` per SM-stage against an instruction rate of 55.73 TFLOP/s.** Inside that
   0.709 the pure-MMA time at the ceiling is 0.564 and the two per-stage barriers plus the
   `cp.async` pipeline are the other 0.144.
2. **The 0.420 ms around it is not the sum of its terms** (they add to 0.70, 1.67x the
   path): the best single removal - the B read, nominally 0.213 ms - recovers 0.121, i.e.
   a little over half. The MMAs, the fragment loads and the expansion are the same
   instruction stream on the same eight warps, so a term's cost is mostly the issue slot a
   *neighbouring* term is already waiting on.

## 3. The named bound

> **The `m16n8k16` issue is 0.709 ms of the fused pair launch's 1.129 ms (63 %, 0.564 ms of
> it at the 55.73 TF instruction rate), and the 0.417 ms around it is shared-memory latency
> and issue slots that no single term owns — the largest, the B-fragment read at 0.211 ms,
> is there because each MMA's two 4-byte operand words are built from two 2-byte
> `ld.shared` and a shift/or.**

## 4. What the candidate fixes actually did — and why none of them landed

* **One 32-bit `ld.shared` for the B pair** (`bf16_pair`'s two half loads are exactly the
  little-endian word at `row + k`, and the tile's 72-element stride keeps it 4-byte
  aligned): **byte-identical**, and in the arm copy it is worth 10.8 % of the launch. Shipped
  into `moe.cu` it measured **+4.9 % on the pair and +15 % on the down launch**. The cause is
  visible in `ptxas -v`: the arm's instantiation takes **96 registers**, the shipped kernel
  **72**, and the register allocation alone reruns the schedule. Adding
  `__launch_bounds__(dq_threads, 2)` moved the shipped kernels to 112 registers: the pair
  improved 1.6 % and the down kernel lost 7.3 %. So the delta is a codegen lottery, not a
  property of the instruction: **reverted, and `moe.cu` is byte-identical to `3598a3e`.**
* **`ldmatrix.x4`** (16 instructions a stage instead of 64) buys 2.3 % — the `m8n8.x4` form
  does not reduce this part's LSU work, so the B path is not instruction-count-bound alone.
* **The ISA's own e4m3-to-bf16 conversion** for the per-block scale (exact: an e4m3 value is
  3 mantissa bits against bf16's 7, and 0x7f/0xff - the patterns where e4m3 has no NaN - are
  kept as the decode's 480.0 by a two-instruction guard) buys 6.9 % alone; combined with the
  32-bit pair load it is *slower* than either (+2.4 %). Same lottery.
* **A saddle worth recording**: the same instruction stream, two compilations in one binary,
  differ **4.6 %** (shipped 1.191 ms against a verbatim copy at 1.136 ms, three interleaved
  A/A rounds, both 72 registers, both 2 blocks/SM). Any claim under ~5 % on this kernel is
  inside that.

## 5. `w4a8` was not built, and the decomposition is why

The lane's steering said: build the `mxf8f6f4` rung (FP4 weights x FP8 activations, 219.78
TF) **only if the FP4 dequant chain is the top term**. It is not: it is the **third** term
(0.182 ms, 16.1 %, behind the B-fragment read at 18.9 % and ahead of the `silu` epilogue at
10.8 %), and the block is 63 % MMA issue. Nor would `w4a8` remove it: `mxf8f6f4` takes
`ue8m0` scales per 32 against the checkpoint's `ue4m3` per 16, so the weights cannot be read
in place and the rung needs a load-time MXFP4 requantisation (`experiment-0-mma-family-rate.md`
§"`w4a8` - why it is a refusal and not a gap in the code"). What would have to be true for
`w4a8` to pay is the opposite of the measurement: the dequant chain would have to be the
largest term *and* the FP8 activation quantiser would have to cost less than the 6.5 s the
FP4 one did - and the axis that keeps it alive is the 3.94x instruction rate, not this tile's
0.182 ms.

## 6. What would actually move it

* **A faster MMA family.** The block is 50 % of its own ceiling with *every* operand term
  removed; 2× needs an instruction that issues 2× faster. The measured candidates are int8
  (220.72 TF, whose `Q8_1` activation misses the KLD bar by 0.09 %) and `mxf8f6f4` (219.78
  TF, requiring the requantisation above) - both are quality lanes, not tiling lanes.
* **More warps per SM** (2 blocks x 4 warps today, shared-memory-bound at 45,056 B): the
  activation tile is 17,408 B of that and is the only term a redesign can shrink without
  changing the arithmetic; a 4-blocks/SM layout needs it out of shared memory entirely, and
  reading the activation per lane from L2 is the one structural change this decomposition
  leaves untested. It is the honest next experiment, and it is worth at most the 0.417 ms the
  operand path occupies.

## 7. Reproduction

```
nvcc -gencode arch=compute_120a,code=sm_120a -O3 -std=c++17 \
     -o /tmp/moe-fused-block tools/bench/moe_fused_block.cu
tools/gpu-lock.sh /tmp/moe-fused-block 8 5        # MOE_FUSED_VERBOSE=1 for per-sample
```

`-gencode arch=compute_120a,code=sm_120a` is required: `-arch=sm_120a` emits
`compute_120.ptx`, and ptxas then rejects every block-scaled form in `moe.cu`.
