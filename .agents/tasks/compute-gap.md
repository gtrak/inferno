# The compute gap: where our device time goes, and the order to beat it down

Measured 2026-12-11, `INFERNO_LAYER_COST` family attribution (commit `c0bab79`, table in
`per-family-cost.md`), chunk 16,384 tokens, 12 layers, 262,144 context, walk 4,096, rank 3
(the wall rank). Compared against the peer engine's `--prefill-profile` at the same chunk shape
(its CUDA1 = layers 35-47, 12 chunks of 16,384 tokens, per-chunk figures divided out).

**Device time is 3.0x theirs, and the gap has a shape:**

| family | ours ms | theirs ms | ratio | absolute gap |
|---|---:|---:|---:|---:|
| QSA attention | 1,552 | 260 | **6.0x** | **-1,292** |
| GDN | 1,086 | 417 | 2.6x | -669 |
| hyper read | 830 | 166 | **5.0x** | -664 |
| indexer (scores+select) | 863 | 297 | 2.9x | -566 |
| routed experts | 994 | 430 + 221 GEMM | 1.5x | -343 |
| QSA projections | 304 | 111 | 2.7x | -193 |
| router | 74 | 12 | **6.2x** | -62 |
| shared expert | 94 | 47 | 2.0x | -47 |
| hyper write | 101 | 116 | 0.87x | +15 |
| inputs (embed/hand-off) | 0 | 96 | - | +96 |
| **device total** | **5,918** | **1,951** | **3.0x** | **-3,967** |

Two families are already faster than theirs (`hyper write`, `inputs`); everything else is behind,
and the deficit is concentrated: **QSA attention alone is 33 % of it**, and the top four families
are 80 %.

## The queue, by absolute gap

1. **QSA attention** — -1,292 ms. 6.0x on the largest single family. Start here.
2. **GDN** — -669 ms. Their largest family at 25 % of their compute; ours is 2.6x slower.
3. **hyper read** — -664 ms. 5.0x, and a mixer read should not cost five times theirs.
4. **indexer** — -566 ms. 2.9x; superlinear in tokens (90 ms at 8,192 vs 863 at 16,384), so it is
   the family that most affects the *long-context curve*.
5. **routed experts** — -343 ms, via fp4 (`INFERNO_EXPERT_MMA=fp4x2`, two-term, checkpoint needs no
   requantisation, measured 400.43 TF through smem+ldmatrix). The earlier "wash" was measured on a
   fetch-bound wall and is void.
6. **QSA projections** — -193 ms. 2.7x.
7. **router** — -62 ms. 6.2x in ratio but small in absolute; cheapest to fix while nearby.
8. **shared expert** — -47 ms.

## Rules for this workstream

- **Arithmetic changes here, so the gate is KLD <= 0.05568, not byte-identity.** Each arm reports
  its KLD. A family kernel rewritten to the same arithmetic can still be byte-identical; check
  which it is and say so.
- **Measure the family, not the wall, first.** A 20 % kernel win inside a 33 %-of-device family moves
  the wall by ~2 %; only the top four families move it. Do not micro-optimise outside them.
- **Every claim carries the same shape**: chunk 16,384, context 262,144, walk 4,096, rank 3, per
  family, ms and share, beside theirs.
- **The wall is not only compute.** At the time of this table the wall was 19,643 ms: device 5,918
  (30 %), fill 9,271 (47 %), exposed fetch 2,766 (14 %), host/other ~3,175 (16 %, derived by
  subtraction and never measured directly). The residency rewrite attacks the fetch and host terms;
  this workstream attacks device. Neither alone reaches 5,500 t/s: matching their device (1,951)
  with ~500 ms of overhead gives ~6,700 t/s, and that is the target shape.

## Attention roofline: compute-bound by 780x, so the gather is not the fix

Constants read from the config, not from memory: `indexer_selected_slots() = indexer_budget +
compress_ratio - 1 = 2048 + 3 = **2,051 keys per row**` (`core/src/ref/fixtures.zig:381`), so a selection
unit is a **key**, and the union probe's p50 of 2,048-5,120 slots is keys per 32-row batch. `queries` =
8,192 rows per layer per rank (the layer-cost table's `tokens=8192`), `heads` 24, `kv_heads` 2,
`head_dim` 256.

| quantity | value |
|---|---:|
| FLOPs per indexed layer (`2 x q x sel x hd x heads x 2`) | **412.9 GFLOP** |
| bytes, each selected key read once (`sel x kv_heads x hd x 2 B x 2`) | **4.20 MB** |
| arithmetic intensity | **98,304 FLOP/B** |
| `t_compute` at 55.73 TF | **7.41 ms** |
| `t_memory` at 448 GB/s | **0.0094 ms** |
| **roofline** | **7.41 ms per layer** |

| | ms/layer | x roofline | achieved TF |
|---|---:|---:|---:|
| ours | 157 | **21.2x** | **2.63** |
| theirs | 21.7 | **2.9x** | **19.03** |

**Verdict: at our shape attention is compute-bound by 780x, and our kernel is at 2.63 TF of a 55.73 TF
ceiling - 4.7 % of the tensor-core rate.** The staged-gather design (`/home/gary/opt/basalt/git/src/
models/qwen4exp/kernels/qsa.cu`: `kv_gather_kernel` at 406, `qsa_attend_kernel` at 439) reads each selected
key once and is *worth remembering*, but the roofline says traffic is 0.0094 ms of a 7.41 ms budget: it
cannot be where our 157 ms lives. **Do not build the gather on this evidence.** The defect is MMA
utilisation - a 16-row m-tile at 2 CTAs is a shape that spends most of its issue slots on staging,
barriers and softmax rather than on `mma.sync`.

**Theirs is 2.9x the roofline, which is a fact about the constants.** Their 21.7 ms at 19.03 TF would be
71 % of a single card's FP32 peak with scalar dot products and no tensor cores, which is not credible. Read
the other way: at a plausible scalar-FP32 rate of 4.7-9.5 TF their FLOPs per layer are 102-206 GFLOP, i.e.
**507-1,024 selected keys per row, not 2,051**. So one of two things is true and both are worth knowing:
their effective selection is a quarter to a half of ours, or their `QSA attention` family boundary is
narrower than ours. **The family-boundary question (d) is not yet ruled out** - it needs their
`--prefill-profile` family definitions read beside ours, and the 2.9x-to-roofline gap is exactly the
signature of a boundary difference.

## Attention's 157 ms per indexed layer, in four buckets

`ncu` is installed but the profile **timed out at the 3,000 s wrapper without emitting a table** - it
serialises 12,288 CTAs a layer per instrumented launch, so it is not an arm this shape can afford. The
buckets below are therefore **static counts from the kernel's own loops**, which is enough to name the
dominant term because the spread is two orders of magnitude. Per indexed layer: 8,192 query rows,
24 heads, union 3,000 keys (measured mean 3,043), one CTA per (head, 16-row m-tile) = **12,288 CTAs**,
47 key tiles each, **256 `mma.sync` per (CTA, tile)** = 128 QK (16 k-steps x 2 n-tiles x 4 warps) + 128 PV
(4 steps x 8 dim tiles x 4 warps).

| bucket | count per layer | rate | time | share of 157 ms |
|---|---|---:|---:|---:|
| 1. MMA | 147.8 M `mma.sync` = **606 GFLOP** | 55.73 TF | **10.9 ms** | 7 % |
| 2. softmax / scalar | **591 M `expf`**, 9.2 M row-rescales (32 FMA each), 6 shuffles a row a tile | 1.49e12 expf/s | **~1 ms** | <1 % |
| 3. global loads | **37.8 GB** issued (32 KB K + 32 KB V per CTA-tile) | 448 GB/s HBM, 2.5 TB/s L2-served | **84 ms** / **15 ms** | 10-53 % |
| 4. remainder = stalls | - | - | **49-130 ms** | 31-83 % |

**Two facts fall out of the counts.**

**The union costs 1.47x of arithmetic.** 606 GFLOP of MMA for 413 GFLOP of minimum work: each CTA computes
all 3,000 union slots for its 16 rows, but a row selects only 2,051 of them, so 31 % of every `mma.sync`
multiplies masked-out scores. Changing nothing but the batch width would not fix it (the union is already
92-96 % overlapped); computing per row would.

**Traffic is 24x the compulsory figure, and that is not the bottleneck either.** 37.8 GB issued against
157.3 MB compulsory = 24.1x, because 12 heads share a kv_head's slice and each re-reads it. At HBM rates
that is 84 ms, but the per-batch working set is 6.1 MB and the card's L2 is larger, so it should be served
at 15 ms. **Bucket 2 - your hypothesis - is quantitatively dead: 591 M `expf` is 0.40 ms, and the rescale
rounds are 1 ms.** The online softmax is not what costs 157 ms.

**So the dominant term is bucket 4: latency, not throughput.** The counts say throughput is 12-95 ms of a
157 ms layer, and the kernel has **8 warps per SM with a dependent load chain**: in the QK loop each
k-step computes `slot`, loads 16 B of K, and issues `mma.sync` on the result, sixteen times per tile with
no prefetch. Nothing is in flight behind it. That is also why raising occupancy to 20 warps bought nothing
(the V slice, `db6540e`): the barrier-per-step it added serialised the CTA harder than the extra warps
helped. **The fix is to make the loads asynchronous - double-buffer K so step i+1's loads are in flight
while step i's `mma.sync` runs - and to remove the 4-lane quad's redundant 16 B reads, not to widen the
softmax or build the gather.**
