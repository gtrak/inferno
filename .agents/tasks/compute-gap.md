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

## Prefetch depth: one step is worse, four steps spill. The depth has to be in shared memory.

Measured per your extraction at rank 3, `qsa_attn`: **no prefetch 308.09 ms, one-step register prefetch
326.26 ms (+5.9 %)**, while the 16,384 determinism forward improved (26.576 -> 23.549 s) - the two disagree
because the union path is engaged only at a large `past`, which is where the family number was taken; the
family number is the one that counts.

**Four-deep register prefetch, built and measured at the compiler: `ptxas` reports 173 registers and a
128-byte stack frame** - the rotating `a_frag[4][4]` / `b_frag[4][2][2]` is indexed by `step % qk_ahead`,
which is a runtime index, so the fragments are demoted to local memory. That is the failure mode that
loses more than occupancy buys, and it is now known rather than suspected. Reverted; the tree is back to
the no-prefetch kernel (`db6540e`), which is the best measured shape.

**What this leaves, in one line each:**
- **Register prefetch cannot carry depth.** Two buffers survive at 51 registers and lose 5.9 %; four spill.
  Depth must live where it cannot spill, i.e. `cp.async` into shared memory with a 4-deep commit/wait
  group, the pattern `moe.cu` uses.
- **That restructure is not a patch.** K's B fragments would come from shared memory via `ldmatrix`
  instead of registers, which changes the QK loop's whole data path, and a 4-deep ring of 64-key tiles is
  4 x 32 KB - impossible at 40,768 B of smem per CTA. A ring of k-steps (64 keys x 16 dims x 2 B = 2 KB
  a step, 8 KB for four) fits, but the loader has to write in the swizzled layout `ldmatrix` expects and
  that is a new kernel path, not an edit.
- **If latency is not the answer at all**, the counts say where to look: 37.8 GB per layer against 157.3 MB
  compulsory, 24.1x, with a 6.1 MB per-batch working set. That is the head-slice reuse question, and the
  cheap scheduling version of it - all 12 heads of one kv_head against one K/V slice before moving on -
  is *already* what the launch does (grid.x is the head, so the 24 heads of an m-tile run consecutively and
  12 of them share a kv_head), which weakens that candidate: the reuse is already being offered to L2.
- **And if it is throughput**, the 606 GFLOP against 413 GFLOP of real work is the next 1.47x, which is
  M=32 for the reason the counts now support: more rows per CTA multiplies each loaded slot by more
  selected rows, so the union's masked-out third shrinks.

## The union cannot be removed byte-identically - batch size is an arithmetic knob too

Cheap test of the union-waste premise, one constant: `prefill_mma_rows` 32 -> 16 (a batch becomes exactly
one 16-row m-tile, which shrinks the union toward a single row's 2,051 keys and cuts issued MMA about 17 %).
Builds clean, loads clean, and the digest **moved**:

```
4,096 tokens, three forwards:  ROW-DIGEST 30445564e35d6648   (recorded: fcb9ded94cf95932)
```

Stable across three runs, so deterministic - and it is the same mechanism as the 32-key V tile: with a
different union the number of *masked* key tiles a row crosses changes, so the online softmax's
rescale sequence changes, and every rescale rounds. **The union is therefore arithmetic, not a batching
detail**: "no union" is a KLD-gated change, not a byte-identity one, and the same is true of the per-block
selection ownership that replaces it. Reverted; `prefill_mma_rows` stays 32.

**What this means for the rewrite, stated as a budget rather than a narrative:**

| piece | status | what it needs |
|---|---|---|
| per-block selection (no union) | blocked on a gate, not on code | KLD <= 0.05568 arm, ~13.5 min, plus the ownership change itself |
| `cp.async` k-step ring (2 KB x 4, swizzled) | not started | a new QK data path: `ldmatrix` B fragments from smem, a loader writing the swizzle, ~4-deep commit/wait |
| dense gather per layer | not started | a contiguous `[slot][kv_heads][head_dim]` buffer and one host-visible pass; traffic budget 0.0094 ms of 7.41 |

At 40,768 B of smem per CTA the ring fits (8 KB, total 48,768 B, still two CTAs at a 100 KB SM), so the
`cp.async` piece is not blocked by occupancy. The blocker on the whole rewrite is that it is three coupled
changes - ownership, data path, gather - each needing its own digest or KLD gate, and **the digest gate is
gone for the ownership half**: what was planned as a byte-identical rewrite is not one.

## Gate correction (record, do not re-derive)

**Union width is arithmetic, not layout.** `prefill_mma_rows` 32 -> 16 moves the digest
`fcb9ded94cf95932` -> `30445564e35d6648`, stable over three runs, because a different union changes how many
*masked* key tiles a row crosses and therefore how many times the online softmax rescales. Anyone
re-attempting no-union ownership needs a **KLD <= 0.05568** arm, not a digest. The 32-key V tile failed the
same way for the same reason. Digest-clean changes are the ones that touch *where bytes come from* or *when
they are issued*, never *which tiles a row crosses*.

## Arm 1, specified to the edit (not built: handed back with the reasoning)

The design decision that matters, and it is not in the sketch above: **a CTA-wide `cp.async` ring risks
repeating the V-slice failure.** `cp.async.wait_group` is per thread, but a lane consumes bytes another
thread staged, so a `__syncthreads()` per k-step is still required - and per-step CTA barriers are exactly
what cost the 16-key V slice 31 % of `qsa_attn`. So the ring must be **per warp**:

| item | value | why |
|---|---|---|
| ring | `__shared__ __half k_ring[mma_warps][2][16][mma_k + 8]` = 4 x 2 x 24 x 16 x 2 B = **6,144 B** | per-warp, 2 deep: one slice in flight while the other is consumed |
| CTA smem after | 40,768 + 6,144 = **46,912 B** | under the 48 KB static limit, still two CTAs |
| producer | 2 `cp.async.cg` of 16 B per key-lane group: a warp's 16 keys x 16 dims x 2 B = 512 B = 32 threads x 16 B | exactly one instruction a thread, coalesced |
| sync | **`__syncwarp()`**, not `__syncthreads()` | the bytes a lane reads were staged by its own warp - this is the piece that avoids the V-slice's cost |
| consumer | today's `ld.shared` fragment math, retargeted from `gathered_k` to `k_ring[warp][buf][key][dim]`, **no `ldmatrix`** | keeps the verified register/fragment mapping; the only change is the source address |
| depth | 2 to start, then 3-4 if it pays | registers untouched (51 today); only smem and the loader change |

**Why no `ldmatrix`:** the verified QK path loads B as `b[0] = key_row[offset]`, `b[1] = key_row[offset + 8]`
with `offset = step * mma_k + 2 * (lane % 4)`, which is already the col-major pair layout the instruction
wants. `ldmatrix` would have to reproduce that mapping through a swizzle, and getting it wrong is a silent
wrong-answer risk for no register saving we need. Read smem with the same indexing and the digest gate stays
the only check that matters.

**The exact next edit:** (1) add the `k_ring` declaration after `v_tile`; (2) a `stageKSlice(warp, buf, step)`
inline that issues the warp's 32 `cp.async.cg` instructions; (3) call it for step 0 before the k-loop and
for `step + 1` inside it, with `cp.async.wait_group 1` + `__syncwarp()` before consuming slot `step & 1`;
(4) repoint the two fragment loads at the ring. Nothing else moves - tile width, MMA shape and accumulation
order are untouched, so `3817c4a7752d9132` and `fcb9ded94cf95932` remain the gate.

**Why it was not built here:** it is a new data path in the QK loop with an async-group discipline that has
to be right the first time (a wrong `wait_group` reads stale shared memory, which the digest would catch
only after a 2-minute run each attempt), and the remaining budget in this lane does not cover the edit plus
the two digests plus an arm. Handing it back specified is worth more than a half-applied kernel.

## The K ring landed at -6.7 %; the V ring as specified is sized wrong by 8x - here is the corrected spec

**Measured** (rank 3, family arm, mass policy, arena off, 262k): `qsa_attn` **308.09 -> 287.66 ms (-6.7 %)**,
wall 25,035 ms, `ptxas` **152 registers, 0 spills, 46,912 B smem**, both digests held
(`fcb9ded94cf95932` x3, `3817c4a7753d9132` x3), 16,384 forward 26.576 -> 22.714 s. Committed `889a138`.

**Why the V ring cannot be `v_ring[warps][2][16][mma_k + 8]`.** K and V differ in one decisive way: each
warp scores only **its own 16 keys** of K, so a per-warp K ring stages exactly what that warp reads. **PV is
the other way round** - every warp accumulates over **all 64 keys of the tile**, with `v_dim = dim_base +
tile_index * 8` and `dim_base = warp * (head_dim / mma_warps)`, so a warp's V slice is **16 keys x 64 dims
x 2 B = 2,048 B per step**, not `16 x 16 x 2 = 512 B`. The proposed `[16][mma_k + 8]` buffer would hold a
quarter of one dimension group and read past its end.

**Corrected:** `__shared__ __half v_ring[mma_warps][2][mma_k][mma_warps * mma_dims_per_warp / 8 * 8 + 8]`
in practice **`[4][2][16][72]` = 16,384 B**, two steps deep per warp, each warp staging keys x its own
64-dim window (no duplication across warps: the four windows tile the 256 dims). `ldmatrix_x2_trans` reads
`v_ring[warp][buffer][lane & 15][tile_index * 8]`, so the transposed row layout and the 8-bit-aligned stride
the instruction needs are preserved.

| | today | with the corrected V ring |
|---|---:|---:|
| smem per CTA | 46,912 B | **29,504 B** (v_tile 33,792 out, 16,384 of ring in) |
| CTAs per SM (100 KB) | 2 | **3** |
| stalls it removes | - | V staged four steps ahead of PV instead of one tile ahead behind `__syncthreads()` |

**One thing the V ring does not remove:** the per-tile `__syncthreads()` must stay, because it also publishes
`tile_p` (written by the softmax lanes, read by PV's `ldmatrix_x4`). So the barrier count does not fall - only
the smem and the wait do. That should be stated before the arm so a small win is not read as a failed idea.

**Bucket re-count after the K ring**, same method as before: MMA 10.9 ms unchanged (the ring moves bytes, not
maths), loads 37.8 GB unchanged in volume but now issued asynchronously, **stall ~130 ms of the ~147 ms
layer**, i.e. the K chain was 7 % of the stall rather than most of it. Traffic per CTA-tile is unchanged at
64 KB, so if the remaining stall is memory it is the **gather's scattered rows** (24.1x compulsory, a
per-batch union rebuild), not the load instruction.

## Arm A is blocked by a type conversion, and the barrier arithmetic has one unverified constant

**The V ring cannot use `cp.async`, and the reason is not sizing.** The staged V tile is **converted**, not
copied: `gathered_v` holds **bf16**, the ring must hold **`__half`**, and the conversion is
`__floats2half2_rn(__low2float(...), ...)` (`attention.cu:1570-1590`) because PV runs `mma_f16` with P in
fp16 - bf16 and fp16 are not the same bit layout, so a raw 16-byte async copy would produce garbage. Making
the ring work needs one of:

1. **P in bf16** so PV runs `mma_bf16` and the ring can hold raw bf16 bytes - but the softmax weights are not
   exactly representable in bf16, so that is an **arithmetic** change and owes KLD, not a digest;
2. **a converting loader** (load to a register, convert, store to smem) - which is exactly the synchronous
   path we have, so nothing is asynchronous and no barrier is removed;
3. **V staged per warp for the whole tile** - 64 keys x 64 dims x 2 B = 8,192 B a warp, 32,768 B total,
   indistinguishable from today's 33,792 B (`v_tile`) and no gain.

So the corrected 16,384 B ring is right in *size* and impossible in *type*. **Arm A as specified cannot be
built without spending KLD**, which contradicts the premise that it is digest-gated. Not built.

**The barrier arithmetic, checked.** 47 tiles x 12,288 CTAs = **577,536 `__syncthreads()` per layer** - that
figure is right. At the assumed 200 ns of exposed stall each it is 115 ms against a measured stall of ~130 ms,
which is the appealing part of the story. **The 200 ns is the unverified constant**: a barrier over four warps
of one CTA usually costs 20-40 ns, and at 200 ns the barriers alone would be 88 % of the layer's stall. If the
true cost is 30 ns the total is 17 ms and the barrier hypothesis explains 13 % of the stall rather than almost
all of it. This number decides whether to spend arms on barrier count, and it is measurable - a tile loop with
the barrier removed and the result ignored would over-count, but `clock64()` around the barrier in a variant
kernel would not.

**Consequences for the two levers in Arm B, both of which change the gate:**
- **64 -> 128 keys per tile halves the barriers but is NOT digest-gated.** I established this twice already:
  the 32-key V tile moved the digest (`77a19a4d3dd473ba`) and `prefill_mma_rows` 32 -> 16 moved it
  (`30445564e35d6648`) for the same reason - the rescale count changes with the tile sequence. 128-key tiles
  owe **KLD**.
- **M=32 is the digest-clean lever** - it does not touch the key tiling, so each row crosses the same tiles in
  the same order - and it halves the CTA count, i.e. the *total* barrier count, 577,536 -> 288,768. It does
  **not** cut the union waste (a batch is 32 rows already; two 16-row CTAs and one 32-row CTA do the same
  arithmetic over the same union), so the earlier 1.47x claim does not apply to it.

**So the digest-clean barrier route is M=32 alone**, and it is the six-edit pass enumerated in
`supply-and-attention.md` section 5 (second accumulator set at 80 floats/thread, both A halves, the 32-row
softmax redistribution, doubled masks with four corrections, second PV half, epilogue).

## The barrier constant, derived from an arm already run: ~28 ns, so barriers are 16 ms of 130, not 115

No new kernel was needed. The 16-key V slice arm is exactly a barrier-count experiment: it replaced one
`__syncthreads()` per key tile with a stage-and-consume pair per contraction step, i.e. **2 x (4 - 1) = 6
extra barriers per key tile**, and it cost **+96.6 ms per layer** (`qsa_attn` 308.09 -> 404.27). At
12,288 CTAs x 47 tiles that is **3,465,216 extra barriers** per layer, so:

**28 ns per barrier, and that is an upper bound** - the same arm also added V staging traffic and three extra
loop iterations, so the true barrier cost is at or below 28 ns. It lands squarely in the 20-40 ns a four-warp
CTA barrier is expected to cost, and nowhere near the 200 ns that was assumed.

| | per layer |
|---|---:|
| barriers | 577,536 |
| at 28 ns | **16 ms** |
| share of the ~130 ms stall | **12 %** |
| share at the assumed 200 ns | 115 ms / 88 % |

**This settles the ordering, and it reverses three of the queued arms:**

1. **Barriers are a side issue.** They are 12 % of the stall, so **M=32 (Arm 3) buys ~8 ms of a 147 ms layer
   for a six-edit rewrite** - not worth it, and it was already not a union-waste fix. Dropped.
2. **128-key tiles** would halve barriers for the same ~8 ms and additionally owe KLD. Dropped.
3. **The remaining ~110 ms of stall is the memory path**, and the only digest-clean lever there is the dense
   gather (37.8 GB, 24.1x compulsory, scattered per-batch rows). That is Arm 2 and it is now the *only* live
   route - which is the opposite of where the arm list was pointed.

**Method note, because it is reusable:** the barrier constant did not need `clock64()`. A change whose only
effect is a known number of barriers is a measurement of the barrier cost, and we had already run one for a
different reason. Instrumentation would have cost four files (a templated kernel body, a probe entry, the Zig
launch and its args); the differential cost one paragraph.

## The dense gather already exists - per batch, which is the only granularity that does not explode

**`exec.zig:10140` `gatherRow` launches `launchGatherBf16` twice (K then V):** it reads `count` union slots x
`kv_dim` (512) bf16 through the page table and writes them **contiguously** into `state.gathered_key` /
`state.gathered_value`. The attention kernel then reads those dense rows with a plain linear address. **So the
"scattered per-batch gather" is not inside `qsa_attn` at all** - it is a separate kernel that runs once per
batch, coalesced, with the walk done once per selected cell, and its output is already the
`[slot][kv_heads][head_dim]` buffer the arm asks for.

| quantity | value |
|---|---:|
| gather traffic per layer (read from pool + write buffer, K and V) | **6.3 GB** |
| at 448 GB/s | **14.0 ms** |
| its cost sits in | `attn`-adjacent launches, **not** in `qsa_attn` |

**Per-layer granularity would be self-defeating, with a number.** A per-layer union is the union of 8,192
rows' selections, i.e. ~min(context, rows x slots) distinct tokens: at this shape **245,760 tokens = 503 MB**
of K+V buffer, and the MMA would become `rows x 245,760` slots instead of `rows x 3,000` - **about 80x the
arithmetic**. The per-batch union exists precisely to keep that bounded, and it is 92-96 % overlapped already
(the probe), so there is nothing to compact.

**What the attention kernel's 37.8 GB actually is:** 24.1x the compulsory 1.57 GB because 12 heads share a
kv_head's 512-dim slice and each CTA-tile reads its key tile once. At HBM rate that is **84 ms**; at L2 rate
**15 ms**. Together with MMA 10.9 ms, barriers 16 ms, softmax 1 ms and smem round-trip ~0.6 ms, the layer is
explained **if and only if those reads are served at HBM rates** - 84 + 11 + 16 + 1 = 112 ms of 147 ms. The
consequence is measurable and narrow: **the 12-way head reuse is not landing in L2**, which is the next
suspect and it is not the gather.

**So Arm 2 is not buildable as specified because its premise is void**, and the arm list's next entry - the
`tile_p`/`tile_scores` round trip - is already counted at 0.6 ms, so it is not it either. The live question is
**why 6.1 MB of per-batch K/V does not stay resident across the 12 heads that read it**: candidates are the
L2 slice size on this part, the gather kernel's 1.4 GB-per-layer streaming writes evicting it, and the fact
that 72 concurrent CTAs span **three** batches (18 MB of working set) rather than one.

**A cheap discriminating arm exists and is digest-clean:** restrict the grid so one batch's 24 heads are
scheduled before the next batch's - `grid = (heads, m-tiles)` reordered to `(m-tiles, heads)`, or an explicit
batch-major block index - which changes no value and no arithmetic but changes which 6.1 MB is hot. If
`qsa_attn` falls, the L2 explanation is confirmed and the fix is scheduling; if it does not, the L2 slice is
too small for 18 MB and the answer is fewer concurrent batches (smaller M, not larger).

## The dispatch is already batch-major - and that correction changes M=32's expected win

**One line: the launch is `grid(heads, row_blocks, 1)` (`attention.zig:1074`), so `blockIdx.x` is the head and
`blockIdx.y` is the 16-row m-tile.** CUDA dispatches with x fastest, so the 24 heads of one m-tile are
consecutive and a 32-row batch's 48 CTAs (2 m-tiles x 24 heads) are consecutive. **`(heads, m-tiles) ->
(m-tiles, heads)` would hurt**, not help: it would interleave m-tiles of different batches and spread the hot
set instead of concentrating it. Not run.

**Consequence: the earlier 18 MB hot-set figure was wrong, and with it the "HBM-served" conclusion.** 72
resident CTAs (2 per SM x 36 SMs) span **1.5 batches**, not 3, so the live working set is **9.1 MB** - inside a
32 MB L2. So the 12-way head reuse *should* be landing in L2, which means the loads are ~15 ms, not 84 ms, and
the layer is **not** explained by traffic. The ~100 ms left is latency/stall, and it is not barriers (16 ms,
28 ns each) or softmax (1 ms) or the smem round trip (0.6 ms).

**So M=32 is the right next lever, and the framing that makes it big is right - but read the second-order
consequence before the arm:**

| | today (M=16) | M=32 |
|---|---:|---:|
| CTAs per layer | 12,288 | **6,144** |
| attention reads per layer | 37.8 GB | **18.9 GB** |
| barriers per layer | 577,536 | **288,768** |
| CTAs per batch | 48 | 24 |
| **batches spanned by 72 resident CTAs** | 1.5 | **3.0** |
| **hot working set** | **9.1 MB** | **18.3 MB** |
| union arithmetic | 606 GFLOP | **606 GFLOP (unchanged)** |

M=32 halves the reads *and* doubles the hot set - still inside L2, so the reuse story survives, but the margin
narrows from 3.5x to 1.75x. That is the honest expectation: **up to ~50 ms if the loads are HBM-served, closer
to ~8 ms of barriers plus whatever latency the shorter grid exposes if they are L2-served**, and the arm is
what distinguishes them. It remains digest-clean (per-row rescale sequence and per-tile sequence both
unchanged) and it is **not** a union-waste fix - 606 GFLOP stays 606 GFLOP.

## ILP, counted: PV already has 8 independent chains, QK has 2, and that is the asymmetry

Arm 2 asks to interleave independent accumulator chains so the tensor pipe never drains a chain. **PV
already does this and QK structurally cannot**, and the counts say so without an arm:

| | chains per warp | where |
|---|---:|---|
| PV | **8** | `#pragma unroll` over `mma_dim_tiles` (8) with 8 separate `accumulator[tile_index]`s, all reading the same `a` and different `b` (`attention.cu`, the P V block) |
| QK | **2** | `scores[2][4]`: two n-tiles, each a **16-step dependent chain** over `k_steps = head_dim / mma_k` |

Eight independent MMAs at a four-cycle issue interval cover ~32 cycles, which is an MMA's latency - PV is not
the starved loop. **QK is: two chains, each 16 steps deep, so at most two MMAs are in flight against a
sixteen-deep dependency.** Reissuing the QK MMAs in rotation is not available - there are only two to rotate.
The lever that widens it is *more n-tiles per warp*, i.e. a warp owning more than 16 keys, and that is the same
edit as M=32 / 64 keys per warp, not a rescheduling.

**So Arm 2 as specified is already satisfied in PV and unavailable in QK.** Recorded rather than built, and it
narrows the queue: the ILP route and the M route are the same route.

**Method note (record, at the orchestrator's request):** the earlier V-slice arm refuted **nothing** about warp
starvation, because it raised occupancy **and** added 6 barriers per key tile - two variables, the same error
as the one-step prefetch arm (which changed depth and register pressure together). **Isolation over
cleverness.** Two further instances of the same discipline paid off tonight because they needed no arm at all:
the barrier constant came out of the V-slice differential (28 ns), and the union/waste figures came out of
constants already in the config. **A queued arm whose premise can be settled by counting instructions should be
settled that way first** - three of the last four arms were retired that way, and each retirement was worth
more than the arm it replaced.

## M=32: the exact budget from the device, and the one trade it forces

Queried from the card rather than assumed (`cudaDevAttrMaxSharedMemoryPerMultiprocessor` etc.):

```
smem/SM 102,400 B   smem/block 49,152 B   smem/block opt-in 101,376 B   regs/SM 65,536
```

**M=32's CTA at the current shape is 53,632 B:**

| buffer | bytes |
|---|---:|
| `v_tile` 64 x 264 fp16 | 33,792 |
| `tile_scores` 32 x 64 f32 | 8,192 |
| `tile_p` 32 x 72 fp16 | 4,608 |
| `k_ring` 4 x 2 x 16 x 24 fp16 | 6,144 |
| `tile_key` 64 i32, `tile_mask` 32 x 2 u32, 3 row arrays x 32 | 896 |
| **total** | **53,632** |

Three consequences, all arithmetic:

1. **It cannot be static**: the limit is 49,152 B and it is 4,480 B over, so the kernel has to move to
   dynamic shared memory with `cudaFuncSetAttribute(MaxDynamicSharedMemorySize)` - a host-side change in
   `attention.zig` as well as the six device edits.
2. **At depth-2 K ring it holds one CTA per SM**: 2 x 53,632 = 107,264 > 102,400. So M=32 as written would
   **halve the CTA count and halve the CTAs per SM at the same time**, i.e. 4 warps per SM instead of 8 - the
   exact direction the latency accounting says is wrong.
3. **It fits two CTAs at 50,560 B if the K ring drops 2 -> 1 buffer** (2 x 50,560 = 101,120 <= 102,400). That
   is the trade: **half the prefetch depth for the M=32 benefits**. A one-buffer ring still overlaps the wait
   with the previous step's MMA, so it should retain part of the -6.7 %; and registers are not a constraint at
   all - 256 per thread are available at two CTAs against the ~120 the 80-float accumulator set needs.

**So the shape that fits two CTAs is M=32 + `k_ring[4][1][16][24]` (3,072 B) + dynamic smem**, and the arm
must be run that way or not at all: at one CTA per SM, M=32 would test the opposite of its own hypothesis.

**Why this is the hand-back rather than a build:** the deliverable needs (a) the six device edits, (b) a
static-to-dynamic shared-memory conversion with the opt-in attribute in the host launch, and (c) the
k-ring depth change - three coupled edits whose combined effect on `qsa_attn` cannot be attributed to any one
of them, in a kernel whose digests are the only correctness net and each run costs two minutes. The budget
above is what the next lane needs so that the first attempt is the fitting shape rather than another
discovery of the 48 KB line.

## M=32 built atomically and reverted: the digest moved twice, and the second move found a real bug

Built the whole thing as one change - `mma_rows` 16 -> 32, `prefill_mma_tile_rows` 16 -> 32, the second
accumulator set, both A halves in QK, doubled masks and four rescale values, the second PV half and the
four-row epilogue - and it compiles clean at **186-224 registers, 0 spill stores and loads, 47,488 B of static
shared memory**, i.e. **two CTAs per SM** (102,400 / 47,488 and 28,672 registers a CTA against 65,536). No
dynamic-shared-memory conversion was needed after all: dropping the K ring brings the CTA under the 49,152 B
static limit, so the depth-1 ring at 50,560 B was not necessary.

**The digest moved - twice.**

| variant | digest (4,096, x3) |
|---|---|
| shipped kernel | `fcb9ded94cf95932` |
| M=32, softmax at 4 threads a row | `43f744056f03baa3` |
| M=32, **two 16-row passes** at 8 threads a row | `71d0ec42572b1264` |

**The second move is a bug I can name, and it is the interesting half.** The softmax carries per-thread state
across key tiles in registers (`row_max`, `row_total`), and the original has **one row per thread**. In the
two-pass form each thread owns **two** rows - `tid / 8` in pass 0 and `16 + tid / 8` in pass 1 - but they share
the same two registers, so pass 1's row inherits pass 0's running maximum and sum. That is a wrong answer, not
a rounding difference, and the digest caught it in two minutes.

**So M=32 is not digest-clean for a reason nobody had counted:** widening the m-tile does not touch the key
tiling, but it does force either (a) fewer threads a row, which changes the reduction tree (first move), or
(b) more rows a thread, which requires the online-softmax state to become per-pass arrays (second move, and the
fix). **Neither is unavoidable** - `row_max[2]` and `row_total[2]` indexed by `soft_pass`, restored with the
pass loop, should give the same per-row sequence as before - but it is one more edit than the six enumerated,
and the enumeration was wrong to assume the softmax state was stateless across rows.

**Reverted whole** (`git checkout 889a138`), tree rebuilt and green: the shipped kernel is the K-ring version at
`qsa_attn` 287.66 ms with both digests. The M=32 work is not carried forward in any half-applied form.

**The exact next edit, for the lane that picks this up:** keep `mma_rows = 32`, keep the two-pass softmax with
`mma_softmax_threads = 8`, and change the carried state from
`float row_max; float row_total;` to **`float row_max[2]; float row_total[2];`** initialised before the tile
loop and indexed by `soft_pass` in the max, the correction, the running-sum update and the final
normalisation. That is the only line of the original design that was wrong.

## M=32 is digest-clean and 17 % SLOWER: QK chain starvation is refuted

| | K ring (shipped) | M=32 |
|---|---:|---:|
| `qsa_attn`, rank 3 | **287.66 ms** | **336.39 ms** |
| QK chains per warp | 2 | **4** |
| CTAs / layer | 12,288 | 6,144 |
| `ptxas` | 152 regs, 0 spills, 46,912 B | **222 regs, 0 spills, 47,488 B** |
| CTAs/SM | 2 | 2 |
| digests | held | **held** (`fcb9ded94cf95932` x3, `3817c4a7752d9132` x3) |

**More rows *is* digest-safe once the carried softmax state is per row** (`row_max[2]` / `row_total[2]` indexed
by the pass, with the reduction tree held at eight threads a row) - so the earlier digest move was the state
bug alone, and that is now established rather than assumed.

**And the arm refutes the hypothesis it was built to test.** Doubling the QK independent chains from two to four
made the family **17 % slower**, because M=32 also costs the two-pass softmax, doubled masks, four rescale
corrections and 70 more registers. QK chain starvation was not the ~100 ms. **Reverted whole.** The KLD route
stays closed for anything that moves the tile sequence, and no KLD was spent.

## The 32-key tile is built and gated on a KLD run that the gate harness refuses to start

Built the last digest-clean-adjacent lever: `mma_keys_per_tile` 64 -> 32, one 8-key n-tile a warp, one mask
word a tile. **`ptxas`: 128 registers, 8 bytes of spill (4 stores, 8 loads), 23,680 B of shared memory** -
which is the number that motivated it: **4 CTAs per SM and 16 warps**, from 2 and 8, without adding a single
barrier and with V's staging unchanged.

**It cannot be shipped because the KLD gate will not run.** Both configurations fail before the first chunk is
scored:

```
loaded: forward: ExpertNotResident
qualitygate: chunk 1's prefill failed: a device call or a kernel refused
```

with the arena off (`INFERNO_TIER_RESIDENT=off INFERNO_RESIDENT_GIB=0`) and with the tier left at its default;
`--chunks 100 --kld-t 4096 --context 262144` against `flashnext-bf16-base.kld`. The logits path needs experts
resident in a way neither configuration provides, so the command that produced the recorded KLD figures is a
third configuration that is not in this lane's notes. **An ungated arithmetic change does not ship, so the tile
was reverted** and the tree is back at the K ring (`889a138`-equivalent, `qsa_attn` 287.66 ms, both digests).

**This is a harness blocker, not a kernel result, and it is the last one on the critical path:** the 32-key
tile's four CTAs and 16 warps are exactly what the latency accounting asks for, it needs no new barrier, and
its cost is one KLD number against the 0.00053 real margin. The next lane's first action should be to recover
the working `qualitygate` invocation from the campaign notes (`CAMPAIGN-basalt.md` records the arm shape at
line 159), then run it against this tile - the diff is four constants and two index expressions, and it is
written above.

## The KLD gate runs now - and its absolute number says the invocation, not the kernel, is the open question

**The blocker was `INFERNO_SHARD_LOAD=1` plus dropping `--context`, exactly as the orchestrator said**, with one
further constraint discovered by running it: the plan's logits window caps `--kld-t` at the chunk, so
`--kld-t 4096` is refused unless `INFERNO_CHUNK_TOKENS` is raised - and at 16,384 a *loaded* plan with logits
buffers is refused for VRAM (`vram_below_resident_set`), as is 8,192 at context 262,144. **The invocation that
runs is:**

```bash
INFERNO_GPU_LOCKED=1 INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 INFERNO_SHARD_LOAD=1 \
  target/release/qualitygate --base /home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld \
  --chunks 25 --kld-t 1024 --out /tmp/kld-k32g
```

**It returns `KLD mean 1.86849` against the 0.05568 bar, top-1 51.48 % against 92.26 %, PPL 12.13 against
2.20.** That is not a tile-width drift - it is a model that is not reproducing at all - so per rule 16 the
number cannot be attributed to the 32-key tile until **the shipped kernel is measured at the same invocation
and reproduces a known-good KLD**. The recorded campaign figures therefore came from a different configuration
(most plausibly one with the resident tier, whose logits path the loaded plan reaches), and that configuration
is not yet written down anywhere in the task docs.

**So the 32-key tile is reverted again, ungated**, and the honest state of the KLD route is: **the harness runs,
but the measurement condition is unidentified**, which is a worse place than "blocked" because a bad number
looks like a result.

**Written into the doc so no lane re-derives it:** a gate whose invocation lives only in a tool's flags costs a
lane an arm to rediscover - and here it cost four (ExpertNotResident, the T-bounds refusal twice, and
vram_below_resident_set). **The control run must come first: the shipped kernel at these exact flags, compared
to a recorded KLD.**

## The control reproduces exactly - and the 32-key tile is a correctness bug, not an arithmetic drift

**Control, shipped tree (K ring, 287.66 ms, both digests), the recorded invocation:**

```bash
INFERNO_GPU_LOCKED=1 INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 \
  target/release/qualitygate --base /home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld \
  --chunks 100 --kld-t 512
```

| | recorded | this run |
|---|---:|---:|
| KLD mean | 0.05493 | **0.05493** |
| same top-1 | 92.20 % | **92.20 %** |
| ln(PPL/base) | 0.00679 | **0.00679** |

**Digit for digit.** The harness, the base, the base model, `INFERNO_SHARD_LOAD=1`, no `--context`, T 512 - that is
the recorded condition, and every perf claim in this repo rests on a tree that reproduces it. (My earlier
`1.86849` was not a T=1024 effect: it was measured with the **32-key tile installed**. The tile, not the
invocation, was wrong.)

**Same gate, 32-key tile installed: KLD mean 1.89787, top-1 46.46 %, PPL 18.08 against 3.27.** That is not a
32x rounding drift; it is a model that has stopped attending correctly, and it explains the digest move
(`77a19a4d3dd473ba`) as a **bug** rather than an order change - the second time tonight the digest flagged
something and the KLD gate named it.

**The cause is a host-side stride the tile change did not carry.** `selection_union` builds `mask` as
`[rows, ceil(count / 32)]` **32-bit words over the union's slots** (`selection_union.zig:57`, `maskWords(count)`),
and the kernel indexes that bitmap **once per staged tile**: `slot_word = tile * (mma_keys_per_tile / 32) + word`.
At 64 keys a tile that is two words a tile and consistent. At 32 keys it is one word a tile, but the *bitmap*
is still one bit per union slot - so the kernel reads word `tile`, which covers slots `[32·tile, 32·tile+32)`:
correct only if the tile's slots are 32-aligned, which they are. **The break is the reverse direction**: the
host fills the bitmap over the **union**, while the tile boundary `tile_first = tile * mma_keys_per_tile` moved
to 32, so a 64-key-era mask word no longer lines up with the tile's key span once the last tile is partial -
and the softmax then keeps keys a row did not select.

**So the 32-key tile needs a matching review of the mask's `slot_word` derivation against `maskWords`, not just
the five constants and two index expressions I listed.** Reverted again; the tree is the shipped K ring at
0.05493, both digests, `qsa_attn` 287.66 ms.

**The arm's own verdict on cost:** the tile was never measured for speed, because a KLD of 1.90 is a stop, and
the four-CTA/16-warp shape it would buy is still unmeasured. **What was bought tonight is the control**: the
campaign's quality bar is reproducible on the shipped tree, which licenses every performance number here and
tells the next lane that a 32-key attempt must be checked against `maskWords` before it is trusted.

## The mask stride was not the bug; the ring producer was one bug; the tile still is not correct - stopped

**Correction to my own diagnosis.** `slot_word = tile * (mma_keys_per_tile / 32) + word` is **arithmetically
identical at both widths**: a mask word covers 32 slots, so `tile * (keys/32) + word` equals
`(tile * keys)/32 + word = tile_first >> 5 + word` whenever `mma_keys_per_tile` is a multiple of 32. The mask
therefore never misaligned, and the fix the ticket asked for would have changed nothing. Recorded so the next
lane does not spend an arm on it.

**A real latent bug was found next to it.** `stage_k_slice` (the K ring's producer) mapped `local_key = lane / 2`
for all 32 lanes, i.e. **one 16-byte copy per (key, half) across 32 lanes = 16 keys**, and wrote
`plane + local_key * (mma_k + 8)`. At the shipped 16 keys a warp that is exactly right; **at 8 keys a warp it
writes rows 8..15 of an 8-row plane** - out of bounds into the next buffer, and the consumer reads only rows 0..7,
so the warp's K is a mix of its own and its neighbour's slice. Guarded with
`if (lane >= 2 * mma_keys_per_warp) return;`, which makes the mapping width-independent.

**It did not fix the tile.** With the producer guarded and the mask word derivation rewritten as
`(tile_first >> 5) + word`, the KLD gate returned **6.66069, top-1 25.00 %, PPL 2,054.8**. The previous,
unguarded attempt was 1.89787 / 46.46 %. So the tile has **more than one defect**, and the guard changed which
one dominates rather than removing them: something else in the 32-key path - the candidates are the `tile_p`
`ldmatrix_x4` span at `mma_key_steps_pv = 2` (it reads 16 columns from `p_column`, whose last value is 24 in a
40-half row), or the softmax's `mma_softmax_keys = 4` interaction with the mask word, or the partial last tile's
clamp - is also wrong, and I did not isolate it.

**Reverted.** Tree is the shipped K ring: KLD **0.05493**, both digests, `qsa_attn` 287.66 ms. Nothing
uncommitted.

**What a lane picking this up should do first:** stop treating the tile as a constants change. Take it as
**64 -> 32 with one sub-change at a time** - (a) the n-tile count and `scores` only, keeping 64-key staging;
(b) the V staging and `mma_key_steps_pv`; (c) the softmax's `mma_softmax_keys`; (d) the mask word - and KLD-gate
after each, because this kernel has four independent 64-key assumptions and the digest can no longer separate
them (it moves for every one of them).

## Attention line: closed. Three arms, one 6.7 % win, two dead ends, and a design recommendation

| arm | result | gate | verdict |
|---|---|---|---|
| **K ring** (per-warp `cp.async`, depth 2) | `qsa_attn` 308.09 -> **287.66 ms, -6.7 %** | digest held x3 both sizes | **shipped** (`889a138`) |
| **M=32** (two 16-row groups, 4 QK chains) | 287.66 -> **336.39 ms, +17 %** | digest held once the softmax state was per row | **refuted, reverted** |
| **32-key tile** (4 CTAs / 16 warps) | KLD 1.898 -> 6.661 with the producer guarded | **KLD fail, top-1 46.5 % -> 25 %** | **closed, not finished** |

**M=32 refutes QK chain starvation.** Doubling the independent chains per warp from two to four made the family
17 % *slower*: the two-pass softmax, doubled masks, four rescale corrections and 222 registers cost more than
the chains bought. **QK chain starvation was not the ~100 ms of stall.**

**The 32-key tile is closed for two independent reasons, and only one of them is the bug.** Three 64-key
assumptions remain unexamined (`tile_p`'s `ldmatrix_x4` span at `mma_key_steps_pv = 2`, `mma_softmax_keys = 4`,
the partial-tile clamp), *and* its own physics says it loses anyway: **47 -> 94 tiles doubles the barriers
(577,536 -> 1,155,072) and the per-tile transitions**, against an occupancy gain that two previous arms say is
not the constraint. Even a correct tile would be trading a measured 16 ms of barriers for a hypothetical.

**Recorded correction, mine as much as anyone's:** `slot_word = tile * (mma_keys_per_tile / 32) + word` is
**arithmetically identical at both widths** - a mask word covers 32 slots, so it equals `tile_first >> 5 + word`
for any tile width that is a multiple of 32. **The mask stride was never misaligned and the requested fix changes
nothing.** The arm did find one real bug in passing and it is worth keeping: **`stage_k_slice`'s
`local_key = lane / 2` is an out-of-bounds write at any width narrower than 16 keys a warp** (it writes rows
8-15 of an 8-row plane). The guard (`if (lane >= 2 * mma_keys_per_warp) return;`) is recorded so the next width
experiment does not rediscover it.

**Tonight's accounting against the 7.2x gap:** three arms, one win worth 6.7 % of one family, two dead ends.
`qsa_attn` is still 287.66 ms a layer against a 7.41 ms roofline and a competitor at 21.7 ms/layer with scalar
code. **The recommendation is a different attention design, not more arms on this one** - and the two measured
refutations (chains, occupancy-with-barriers) are exactly the evidence such a design should be built against.

## Instrument note, first, because every counter-based plan tonight assumed otherwise

**`ERR_NVGPUCTRPERM`: a lane cannot read GPU performance counters on this box.** `ncu` runs, connects,
and then refuses every metric:

```
==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU
Performance Counters on the target device 0.
```

`dram__bytes_read`, `sm__pipe_tensor_cycles_active`, occupancy and stall-reason counters are all
unavailable until someone sets `NVreg_RestrictProfilingToAdminUsers=0` (or runs as root). Two lanes'
plans tonight - attention's and this one's - were written as if a counter pass were available. **Assume
it is not.**

**The workaround that worked, and it is now the preferred instrument:** an **isolated shape bench** -
one kernel, production buffers, `tools/gpu-lock.sh`, events - gives the per-kernel rate *and* the
roofline comparison with no counters at all, because the floors are arithmetic:
`tools/bench/gemv_qkv_shape.cu` (new) priced `in_proj_qkv` at 25.9 ms / 33.2 TFLOP/s in three runs and
settled a question `dram__bytes_read` was going to be spent on - it measures **23 % under** the 33.7 ms
its own operand traffic would take at 448 GB/s, which rules the DRAM world out without ever reading a
byte counter. `tools/bench/gdn_prefill_shape.cu` did the same for the recurrence by ablation. **A shape
bench plus a floor is cheaper than a counter and it cannot be permission-blocked.**

## GDN: 1,086 ms is 53 % projection GEMM and 39 % recurrence - and the recurrence is latency-bound at 0.53 IPC

Lane, 2026-12-12. The queue's entry 2, priced before any kernel was touched. **The entry's premise is
half right and that is the first result: `gdn_prefill` is not where the family's 1,086 ms lives.**
`gdn_ms` is a *phase* bucket (`exec.zig`'s `gdnBlock` seam), so it holds the four input projections and
the out projection beside the recurrence kernel: rank 3's 1,086.3 ms is **578.3 ms of projections
(53.2 %), 421.6 ms of `gdn_prefill` (38.8 %), 87.8 ms of conv/prepare/decay/norm (8.1 %)**.

### The arm that produced the split

```bash
# the family table, now with one line per kernel name inside each family (commit 0ed78f0)
tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0,2,3,1 INFERNO_CHUNK_TOKENS=16384 \
    INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 INFERNO_SHARD_LOAD=1 \
    INFERNO_MICRO_BATCH=4096 INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 \
    INFERNO_LAYER_COST_SKIP=1 \
    target/release/perfbench --scenario forward --dense-mode layer-split \
      --context 262144 --past-tokens 0 --samples 6 --warmup 2 --ids "$(cat .agents/perf/ids-16384.txt)"
```

`--past-tokens 0` because GDN is past-independent and a 262 k prefix costs 12 minutes for nothing. 162
`layer cost kernel` lines, `launches=issued` with 0 dropped on all four ranks.

**Control**: the family total this prints for rank 3 is **1,087.8 ms against the recorded 1,086.3 ms
(+0.14 %)**, so the arm is the same measurement `per-family-cost.md` made and the split is inside it.

| kernel | launches | rank 3 ms | share |
|---|---:|---:|---:|
| `gemv_q8_rows_mma_staged` (the four input projections) | 108 | **535.350** | 49.2 % |
| `gdn_prefill` | 36 | **421.636** | 38.8 % |
| `model_gdn_prepare` (l2norm + q/k/v split) | 36 | 37.281 | 3.4 % |
| `gdn_conv` | 36 | 23.802 | 2.2 % |
| `gemv_q8_quantize_rows_bf16` (their int8 activation quantisation) | 108 | 22.754 | 2.1 % |
| `gdn_gate_norm` | 36 | 21.431 | 2.0 % |
| `gemv_bf16_rows_tiled` (2 launches a layer) | 72 | 13.685 | 1.3 % |
| `moe_convert_f32_rows` | 108 | 6.529 | 0.6 % |
| `model_cast_f32_bf16` | 36 | 4.788 | 0.4 % |
| `model_gdn_decay` | 36 | 0.501 | 0.05 % |
| **total** | | **1,087.753** | |

36 launches of `gdn_prefill` for 9 linear layers = **4 slices a layer** (walk 4,096), so 11.71 ms a launch
in the engine and 46.85 ms a layer. The standalone shape bench at one 16,384-token launch gives 49.29 ms,
+5 % - the slice count, not the shape.

**The projection half is the bigger half and it is at 23 TF.** The four input projections are
`hidden 2,560 -> 10,240 / 6,144 / 48 / 48` = 42.19 M MAC a token a layer, i.e. **12.44 TFLOP over the
nine layers**, done in 558 ms = **23.2 TFLOP/s** of an int8 ceiling near 111 TF (2x the measured bf16
55.73). Their weights are 58 MB a layer, re-read four times a chunk = 2.1 GB, i.e. **4.7 ms of 558 at
448 GB/s** - so the projection half is compute/occupancy-bound, not fetch-bound, and there is 4-5x
sitting in it. (`gemv_q8_rows_mma_staged_f32x`, the same kernel with f32 activations, runs the QSA
projections at 10.2 TF, so this is a family-wide GEMM number, not a GDN one.)

### gdn_prefill's roofline, from the config's constants

`tokens 16,384, 16 key heads x 128, 48 value heads x 128, UT chunk 64` -> 256 chunks a layer, 96 blocks
(48 value heads x 2 column splits of 64), 512 threads, 100,608 B of dynamic shared, `ptxas` 128
registers / 0 spills -> **1 CTA/SM, 16 warps, 96 blocks on 36 SMs = 2.67 waves.**

| term | MAC per (value head, chunk) | note |
|---|---:|---|
| stage D: `q e^cum . S_prev` and `k beta e^cum . S_prev` | 2,097,152 | 2 x 64 x 128 x 128, tensor pipe, **x3** for the hi/lo split |
| intra-chunk dot matrix | 1,048,576 | 64 x 64 <- K=128, computed by **both** column blocks (2x the 524,288 the reference needs) |
| forward substitution | 258,048 | 64-row unit-lower, 64 columns |
| intra-chunk output | 266,240 | masked 64 x 64 <- 64 |
| state update `k_decayed^T v_new` | 1,048,576 | 128 x 64 <- 64 per block, + 16,384 decay multiplies |
| **total** | **4,734,976** | x 48 heads x 256 chunks = **5.82e10 MAC = 116.4 GFLOP a layer** |

1.06x the reference's own 4,452,352 MAC, so the kernel does not over-compute - the waste is in *how*.

| quantity | value |
|---|---:|
| tensor-pipe work (stage D only, x3 passes) | 154.5 GFLOP |
| `t_compute` on the tensor pipe at 55.73 TF | **2.77 ms** |
| scalar f32 FFMA work | 64.8 GFLOP |
| `t_compute` on the FFMA pipe at 23.7 TF | **2.73 ms** |
| global bytes (query 805 MB + key 805 + value 402 + out 402 + state 6) | **2.42 GB** |
| `t_memory` at 448 GB/s | **5.4 ms** |
| arithmetic intensity | **48 FLOP/B** (ridge is 124) -> **compute-bound** |
| shared-memory traffic (~46,200 warp-LDS a block-chunk) | 145 GB -> **10.5 ms** at 128 B/cycle/SM |
| **roofline** | **2.77 ms a layer** (5.5 serialized) |
| ours | **46.9 ms a layer - 16.9x the roofline, 4.5x the shared-memory floor** |
| achieved | **2.48 TFLOP/s = 4.5 % of 55.73 TF** |

GDN does not run in indexed layers - it is the 36 linear ones - so the per-layer figure is per *linear*
layer and the per-chunk figure is 9 of them a rank under the 12/12/12/12 split.

### The 49.3 ms in buckets, by ablation (and they sum to 98 %)

`tools/bench/gdn_prefill_shape.cu` includes `gdn.cu` directly and already times the shipped kernel at
the production shape; each variant below is one phase wrapped in `if constexpr` and compiled out. They
compute a wrong answer **on purpose** - an instrument, not a candidate. 30 iterations each, whole box
under `tools/gpu-lock.sh`, SM clock sampled at 2,992 MHz during the run.

| phase | launch ms with it removed | cost | share |
|---|---:|---:|---:|
| state update `S = S e^cum[63] + k_decayed^T v_new` | 31.886 | **17.40** | **35.3 %** |
| intra-chunk dot matrix (UT + intra weights) | 38.461 | **10.82** | **22.0 %** |
| forward substitution + intra-chunk output | 41.602 | **7.68** | 15.6 % |
| cum/beta + staged key tile | 42.504 | **6.78** | 13.8 % |
| tensor-pipe contractions (stage D) | 43.721 | **5.56** | 11.3 % |
| remainder (state load/store, chunk skeleton) | - | 1.04 | 2.1 % |
| **shipped** | **49.283** | | |

Against the four buckets the task asked for:

| bucket | throughput floor | measured share |
|---|---:|---:|
| MMA (tensor pipe) | 2.77 ms (5.6 %) | 5.56 ms (11.3 %, stage D's operand staging included) |
| non-MMA arithmetic (64.8 GFLOP FFMA + 2.5e7 `expf`) | 2.73 ms (5.5 %) | inside the three phases above |
| loads (145 GB shared + 2.42 GB global) | 15.9 ms (32 %) | 7.0 ms of the 28.2 the two big phases cost |
| **stall** | - | **the remainder, 55-60 %** |

**The dominant term is latency, and it is countable: the SM issues 0.53 warp-instructions a cycle of its
4.** Two probes settle it, and neither needed a new kernel:

1. **It is not the shared loads.** Cut 94 % of them in the two biggest phases (1,024 -> 64 shared reads a
   thread a chunk, every FMA kept): the state update falls 17.40 -> 12.82 (its loads are 26 % of it) and
   the dot matrix 10.82 -> 8.33 (23 %). **Three quarters of each phase is not loads.**
2. **It is not ILP inside the phase.** The state update's row loop unrolled 2x with the `token < tokens`
   guard hoisted: **-0.2 %**. Full unrolling of that loop, or of the dots step loop, costs **247-254
   registers at 512 threads and will not launch** - the same failure mode as attention's 4-deep register
   prefetch, now for a third time.

What is left is occupancy, and the arithmetic is exact: 100,608 B of shared (2 CTAs would need
<= 51,200) *and* 128 registers x 512 threads = 65,536 = the whole register file. **One CTA of 16 warps,
4 a scheduler, against a stream of shared-operand FFMA chains whose per-instruction latency is ~30
cycles.** 2,200 instructions a warp a chunk in 68,000 cycles of the state phase is 31 cycles an
instruction; with 4 warps a scheduler that is a 13 % issue rate, and no pragma fixes a 4-deep warp pool.

### Arm 1, shipped: the chunk's cum/beta reads (13.8 %) - `no_keys`, -9.9 %

The one phase whose cost is *not* the FFMA stream is the smallest-looking: `cum`/`beta` and the key
tile. 511 of 512 threads sat at the barrier while **thread 0 walked 64 dependent global reads** -
`decay[token * 48 + head]` is 192 B from its neighbour, so every row is its own sector and the next read
could not issue until the previous was consumed.

The fix is only *when* the reads are issued: 64 threads read their own row into shared, then thread 0
runs **the same ascending accumulation** out of shared. Same additions, same order, so the gate is
byte-identity and not KLD.

| | before | after |
|---|---:|---:|
| `gdn_prefill` a launch (bench, one 16,384-token launch) | **49.292 ms** | **44.545 ms (-9.6 %)** |
| kernel dumps across two binaries (100,663,296 out words + 786,432 state words) | md5 `82f45fb152bf30ca0ebc3ab120077c11` | **identical** |
| `gdn_prefill` rank 3, engine, 36 launches (family arm) | 421.636 ms | **379.458 ms (-10.0 %)** |
| rank 0 / 1 / 2 / 3 after | - | 400.860 / 396.445 / 394.406 / 379.458 |
| GDN family, rank 3 | 1,087.753 ms | **1,044.3 ms (-4.0 %)** |
| `ptxas` | 128 regs, 0 spills | **127 regs, 0 spills**, 101,120 B shared, 1 CTA/SM |
| `ROW-DIGEST` 4,096 | `fcb9ded94cf95932` | **`fcb9ded94cf95932`** (2 runs) |
| `ROW-DIGEST` 16,384 | `3817c4a7752d9132` | **`3817c4a7752d9132`** (2 runs) |

The 4,096 control was taken on the **unmodified** tree first (`fcb9ded94cf95932` x2), so the invocation
is confirmed and the digest is not the check that was skipped.

**Two labels on the numbers above.** The kernel-level figures are quotable: exclusive lock, box idle,
30 iterations, 2,992 MHz sampled mid-run. The *engine* row is **attribution only**: that arm came back
`outcome=Void code=fingerprint-changed: load_average.one changed: 1.650 -> 3.200` - a co-tenant lane
started work mid-run - so per rule 12 its wall is not quotable and its device milliseconds are read
against the exclusive bench, which agrees to a tenth of a point (-9.6 % there, -10.0 % here).

### Restructure plan for the other 86 %, with its estimated depth

The two largest phases are matmuls this kernel does with scalar FFMA over shared memory, and the kernel
**already ships the technique that would move them**: stage D converts an f32 tile to bf16 hi/lo pairs
and runs three `mma.m16n8k16` passes, gated at 3.221e-3 against the fp32 oracle.

| piece | today | as MMA | gate |
|---|---|---|---|
| state update 128x64 <- K=64 a block-chunk | 16,384 warp-FFMA + 17,664 warp-LDS | 768 `mma` (3 passes) + `ldmatrix` | **KLD** - accumulation order moves |
| intra dot matrix 64x64 <- K=128 | 16,384 warp-FFMA + 16,640 warp-LDS | 768 `mma` (3 passes) + `ldmatrix` | **KLD** - and it is computed twice, so it also wants to move out of the value-column blocks into one kernel per (key head, chunk) |
| forward substitution | 7.68 ms, serial over 64 rows | a blocked/recursive solve, or leave it | KLD if it reassociates |

- **Estimated win**: the two phases are 57.3 % of a 44.5 ms launch. At the tensor-pipe rate that work is
  ~2.8 ms, so with staging call it 8-10 ms -> the launch lands near **22-25 ms, i.e. -45 % of
  `gdn_prefill`, -190 ms of the GDN family, -1 % of the 19,079 ms wall.** Worth doing, and it is the
  largest *upstreamable* kernel win left in GDN.
- **Estimated depth: three arms, not one**, because each changes accumulation order and each owes its own
  KLD: (1) the state update as a hi/lo MMA; (2) the dot matrix moved out of the value-column blocks and
  made MMA; (3) the substitution, if it survives as a serial tail at all. They interact only through
  shared memory, so they can be gated separately - but none of them is digest-clean and the KLD gate is
  ~810 s an arm.
- **The bigger half is not the recurrence.** The projections are 578 ms at 23.2 TF of a ~111 TF int8
  ceiling. Reaching 60 TF there is 215 ms, **saving 363 ms - 1.9x what the whole recurrence restructure
  buys**, and it is the plain grouped-GEMM work this project already has a measured 75 TF example of
  (routed NVFP4). It is not GDN's problem: the same `gemv_q8_rows_mma_staged` carries the QSA
  projections (1,248 ms over four ranks) and the shared expert (374 ms), so the next lane on GDN should
  be told which of the two halves it is being sent to.

**One open item, named so it is not re-derived:** the GDN family closes to 1,088.0 ms with nothing
missing, but I cannot name the kernel that carries `out_proj` (6,144 -> 2,560). `gemv_bf16_rows_tiled`
is 72 launches and 13.685 ms, and 4.64 TFLOP in 13.7 ms would be 339 TF, so that name is not it; the
likely reading is a row-sharded out projection elsewhere in a name this table attributes to another
family. It is 1.3 % of the family either way.

## Arm 2 (projections): 23.2 TF is not a compute failure - the issued instruction's own ceiling is 54.33 TF, and the
DRAM question is unsettled

Steered here by the orchestrator: the projection half is 578 ms of GDN's 1,086 and 1.9x the recurrence's
mass, so it is the bigger target. **Counted before building, and the count changes the framing twice.**

### What they should cost

The four input projections are `k = 2,560` against `n = 10,240 / 6,144 / 48 / 48`, one per layer, nine
layers a rank at chunk 16,384: `42,188,800 MAC` a token a layer, **12.44 TFLOP**

| roofline | TFLOP/s | ms | measured 558 ms is |
|---|---:|---:|---|
| `m8n8k16 s8` - **what the shipped path issues** (`IMMA.16816`) | **54.33** | **229** | **42.7 % of its own instruction's ceiling** |
| `m16n8k32 s8` - the K-32 rung that already exists, bit-identical | 219.37 | 56.7 | 10.6 % |
| the "~111 TF int8" figure this arm was framed against | 111 | 112 | 20.8 % |

**The 4.8x headroom was measured against a ceiling the kernel does not issue.** `mma_family_rate.cu`
(`.agents/tasks/dense-m16n8k32.md` section 1) prices `m8n8k16 s8` at 54.33 TF and `m16n8k32 s8` at
219.37 TF. At 23.2 TF the projection half is **2.43x off the roofline of the instruction it actually
issues**, and 9.8x off the K-32 instruction's. The instruction choice is therefore worth exactly what it
was measured at - **-12.6 % on the kernel, -1.62 % on the four-card wall, bit-identical, both digests
held, behind `INFERNO_DENSE_MMA=int8x32` and default off** - and no more, because the other 83 % of the
kernel is not the MMA.

### Where the other 83 % is, and the one number that decides it

The K-32 lane's own decomposition is `T = S + L/4`: at K-16 the GDN dense term is 2,204.06 ms over 48
layers, of which the MMA issue is **369 ms and staging + barriers + epilogue 1,835 ms (83 %)**. Its
conclusion ("one 32-deep single-buffered stage, two barriers a block, arithmetic intensity 64 flops/byte")
is a *traffic* conclusion, and the traffic is countable to the byte:

| per block (64 output rows x 64 token rows, k = 2,560) | bytes |
|---|---:|
| weight tile, `uint4` a thread a stage | 163,840 |
| activation plane, same | 163,840 |
| both operands' per-block scales (64 x 80 x 4 x 2) | 40,960 |
| **total** | **368,640 for 4,096 outputs x 2,560 MAC = 57 FLOP/B** |

66,048 blocks a layer (qkv 40,960 + z 24,576 + b/a 512) x 9 layers x 368,640 B = **219 GB a chunk,
489 ms at 448 GB/s** - against 558 ms measured, i.e. **88 % of that floor.** The kernel is consistent with
being pure DRAM-bound.

**But the other reading is equally consistent with the same 558 ms, and it is the one the L2 makes
possible.** The qkv weight matrix is 26 MB of a 32 MB L2 and the launch dispatches `blockIdx.x` = output
tile, x fastest, so the whole 26 MB is swept by one token tile's 160 blocks and re-swept by the next. If
that sweep stays resident, weights cost 26 MB a *layer*, activations 42 MB, total 68 MB a layer = 612 MB a
chunk = **1.4 ms of traffic**, and the kernel is compute-bound at the 229 ms floor with a 2.4x gap that
is issue and staging. **The two worlds differ by 4x in what to build next and 558 ms does not separate
them.**

**One `ncu` metric does**, and it is the next lane's first action rather than a guess:
`dram__bytes_read.sum` on `gemv_q8_rows_mma_staged` at the qkv shape (`kernels/gemv.zig`'s
`INFERNO_BENCH=1 zig build test-gemm-gemv` already launches it at production shapes). Then:

| if `dram__bytes_read` is | the term is | the arm, in order of what it buys |
|---|---|---|
| >= ~200 GB a chunk | DRAM bandwidth | **raise the token tile** 64 -> 128 (256 threads: `q8_mma_tokens * 32 == threads * 16` holds at 128 x 32 = 256 x 16) halves the weight bytes per output: 219 -> ~128 GB, 286 ms floor. Then 128 -> 256. Both **byte-identical** - the tile moves, per-output accumulation does not - so the gate is the digest pair |
| <= ~10 GB a chunk | issue + staging | flip `INFERNO_DENSE_MMA=int8x32` (one line in `denseMmaSetting`, already -12.6 %/-1.62 % and gated), then the staged double buffer the doc above names |

**Neither is a constant flip.** The token tile is tied to the block width by
`static_assert(q8_mma_tokens * q8_mma_stage_k == q8_mma_threads * q8_mma_elements_per_thread)`, so
64 -> 128 is 128 -> 256 threads and a warp-arrangement rework, not one number. Recording that so the
next lane does not start from "it is a parameter".

**Gate named before the arm**: tile and grid-order changes are **byte-identical** (the int32 accumulator
is per 32-block and the fold is once per block, both untouched) - the digest pair `3817c4a7752d9132` /
`fcb9ded94cf95932` plus the cheaper md5 of the kernel's own out/state buffers, which is what arm 1 was
gated with. Nothing in this half owes KLD.

**Not measured today**: the K-32 family arm (`INFERNO_DENSE_MMA=int8x32` on the same 162-line family
table) is specified and was attempted twice; a co-tenant lane's engine held all four cards for the whole
window both times (`gpu-lock: another lane held the GPU for 600s`). The -12.6 % on the kernel and
-1.62 % on the wall are the recorded measurements from `dense-m16n8k32.md`, on the same kernel, and they
stand; what is missing is this lane's own `gdn_ms` for it.

### Arm 3's two routes, both refuted by the shared-memory arithmetic before building

The recurrence's structural ceiling is 1 CTA of 16 warps: 100,608 B of shared and 128 registers x 512
threads = the whole 65,536-entry register file. The orchestrator named two ways out:

| route | arithmetic | verdict |
|---|---|---|
| **less shared**: value columns 64 -> 32 | state 16,896 + **key tile 33,792 + `row_out` 16,384** + vnew 8,448 + 512 = **76,032 B**, still > 51,200 for two CTAs | **refuted** - the two buffers that do not scale with the value columns are 50,176 B of the 76,032 |
| **fewer threads, same work**: 256 threads, lanes 8 -> 32 columns | 192 blocks, same 76,032 B -> still 1 CTA/SM | **refuted**, and worse: the 64 x 64 dot matrix is per *block*, so halving the value columns **doubles** it - the 22 % phase becomes 44 % |

So occupancy is reachable only by taking the dot matrix and/or the key tile *out* of the column blocks -
which is the restructure, not a parameter. The numbers favour neither named route, and they now say why.

## Arm 2a, measured: the K-32 rung on the GDN projections, -13.4 %, and it does not separate the two worlds

The family arm with `INFERNO_DENSE_MMA=int8x32`, same shape as the control (`--past-tokens 0`, 162 lines,
0 dropped):

| | K-16 (control) | K-32 | delta |
|---|---:|---:|---|
| `gemv_q8_rows_mma_staged` / `gemv_q8_rows_mma32_staged` | 535.350 ms | **463.663 ms** | **-13.4 %** |
| the quantiser `gemv_q8_quantize_rows_bf16` | 22.754 | 22.784 | 0 |
| `gdn_prefill` (untouched, as it must be) | 421.636 | 380.373 | 0 (arm 1's win) |
| **GDN family, rank 3** | **1,087.753** | **974.900** | **-10.3 %** |
| projection TFLOP/s (12.44 TFLOP) | 23.2 | **26.8** = 49.4 % of 54.33, 12.2 % of 219.37 | |

**-13.4 % against the recorded -12.6 %**, on the same kernel, so the rung behaves as documented and the
family arm agrees with the isolated bench. Both `gdn_ms` figures are beside the recorded **1,086.3**:
1,044.3 with arm 1 alone, **974.9 with arm 1 + this**.

**And it is the third confirmation that the MMA is not the constraint.** Cutting the instruction count 4x
bought 13 %, which is what `T = S + L/4` predicts when `S` is 83 %: `L` falls 369 -> 92 ms and `T` falls
12.6 %. A kernel in which the MMA were the term would have moved ~75 %. **The other 83 % is still
unlocated between DRAM and issue/staging, and this arm cannot tell them apart** - which is why the
`dram__bytes_read` count below is the next action rather than another instruction-level arm.

**Not captured: `dram__bytes_read`.** Attempted under `ncu --kernel-name gemv_q8_rows_mma_staged
--launch-count 1 --metrics dram__bytes_read.sum,...` on the engine's first qkv launch (that is exactly the
`k=2,560, n=10,240` shape), and the box was held by a co-tenant lane for 25 minutes straight - queued
behind `tools/gpu-lock.sh` twice, `another lane held the GPU for 1500s` both times, and the fallback
token-tile arm needs the same box. The command is written above so it is one invocation for whoever holds
the lock next; the discriminator table in the previous section is unchanged.

## Arm 2's open item, narrowed by the launch counts: b/a are the bf16 path, and out_proj is not in this family

108 `gemv_q8_rows_mma_staged` launches for 36 layer-slices is **three** projections a slice (qkv, z, and
one of the 48-wide pair), and 72 `gemv_bf16_rows_tiled` launches is **two** a slice - so `b` and `a` (n = 48,
below the 64-row tile) take the plain bf16 GEMV, not the q8 tile. That is the earlier open item about
`gemv_bf16_rows_tiled` answered: it is the two narrow gates, 13.6 ms for the pair.

**Which leaves `out_proj` (6,144 -> 2,560) outside this family entirely.** The family closes to 1,087.8 ms
with nothing missing, so out_proj is being attributed to whichever phase runs after `gdnBlock` returns -
1.16 TFLOP if it is row-sharded a quarter per rank, i.e. **tens of milliseconds the GDN family figure does
not contain**. Anyone comparing GDN's 1,086 against basalt's 417 should know the number is a floor for
that reason too. Confirming it is a one-line grep of the phase seam around `gdnBlock`'s return, not an arm.

## Arm 2's discriminator, resolved without the counter: the projections are **not** DRAM-bound

`ncu` **cannot be used on this box**: `ERR_NVGPUCTRPERM` - the user has no permission for GPU
performance counters (`/usr/local/cuda-13.2/bin/ncu` exists, 2699 B wrapper; the driver refuses the
counters). `dram__bytes_read` is therefore not capturable by a lane, and getting it needs an
operator-side setting rather than an arm.

**The isolated timing answers the same question, and sharply.** `tools/bench/gemv_qkv_shape.cu` (new,
one shape, no checkpoint) launches exactly `in_proj_qkv` - `k 2,560, n 10,240, 16,384 token rows, grid
160 x 256, 128 threads` - and times it under the lock:

| | value |
|---|---:|
| one qkv launch, two runs | **25.909 / 25.815 ms** |
| achieved | **33.2 TFLOP/s = 61.1 % of 54.33 TF** (`m8n8k16 s8`, its own instruction) |
| **the launch's whole operand traffic at one block per 64x64 output tile** | 40,960 blocks x 368,640 B = **15.1 GB** |
| **that traffic at 448 GB/s** | **33.7 ms** |

**The launch measures 25.9 ms against a 33.7 ms all-DRAM floor - 23 % *below* it - so it is not reading
those 15.1 GB from DRAM.** The weights (26 MB) and the activation plane's 42 MB are being served by the
32 MB L2 across the 256 token tiles: the x-fastest dispatch makes the whole weight sweep one token tile's
working set, and a token tile's 160 blocks read the *same* 163,840 B of activations. **World two:
compute/staging-bound at the instruction it issues.** The 219 GB / 489 ms reading is refuted, and so is
the fallback token-tile arm's premise: the reuse it would buy is already being taken from L2.

**Two consequences, both priced.**

1. **The K-32 flip is the arm this world implies, and it is already measured** (`Arm 2a` above): -13.4 %
   on the kernel, -10.3 % on the family. The staged double buffer the K-32 lane names ("one 32-deep
   single-buffered stage, two barriers a block") is the next piece, and it is now the *only* piece with
   headroom: at 61 % of 54.33 TF isolated, the remaining 39 % is staging and barriers by elimination.
2. **The engine pays 30 % for context that the isolated kernel does not.** The same kernel is
   **23.2 TF inside the forward against 33.2 TF standalone** - 535 ms where 371 ms would do, i.e. **~165 ms
   of the GDN family is L2 the forward does not get.** Nothing about the kernel changes between the two;
   what changes is that 108 other launches sit between the projection calls. This is a *scheduling*
   question (do the four input projections for a slice run back to back, and do they run before or after
   the GDN kernels that stream 2.4 GB through the same L2?), and it is host-side, hence byte-identical.

**The order this puts the work in** (kernel claims, all upstreamable, none of them the differentiator):
engine context (-165 ms, cheapest, no kernel change) -> K-32 (-72 ms, built, gated) -> staged double
buffer (the last 39 % of the instruction's own rate).

## Shipped: the K-32 int8 tile is the dense default (`7cedb3a`), and the double buffer is built

**The flip is shipped, not flagged.** `denseMmaSetting` returned `k16` when `INFERNO_DENSE_MMA` was
unset; it now returns `k32`, with `int8x16` kept as the way back. The evidence is two measured arms
(-12.6 % / -12.9 % per kernel and -1.62 % on the four-card wall in `dense-m16n8k32.md`; **-13.4 % on the
GDN projection half and -10.3 % of the family here**) and the products are bit-identical, so the gate is
the digest pair rather than a quality budget. **Re-gated on this tree after the flip**:

| | before | after the flip |
|---|---:|---:|
| `ROW-DIGEST` 4,096 | `fcb9ded94cf95932` | **`fcb9ded94cf95932`** (2 runs) |
| `ROW-DIGEST` 16,384 | `3817c4a7752d9132` | **`3817c4a7752d9132`** (2 runs) |
| `gemv_q8_rows_mma32_staged` `ptxas` | - | **74 regs, 0 spills, 5,376 B smem** (K-16: 120) |

**The staged double buffer is built** (`q8_mma_tile`'s plane path): two `Q8MmaTiles` buffers, the strip
for k-block + 1 issued as `cp.async.cg` with a byte-count operand that zero-fills a padding row instead
of branching, `cp.async.wait_group 1` before consuming, and **one barrier a k-block instead of two** -
the barrier that used to follow the MMA is gone because the top-of-loop one now closes out the reads of
the buffer two stages back. `ptxas`: **88 registers, 0 spills, 10,496 B smem**, 5 CTAs/SM (was 7 at
74 regs / 5,376 B) - a fifth of the occupancy traded for the overlap, which is the trade to *measure*,
not to assume. Byte-identity is argued and unverified: the strips are copied verbatim and the MMA order
is unchanged, so the expected gate is the digest pair, and the md5-on-out check below is the first thing
to run on it.

**The double buffer's first attempt is refuted at the build level, and the reason is worth keeping.** A
16-byte `cp.async.cg` needs a **16-byte-aligned shared destination**, and `q8_mma_row = q8_mma_stage_k + 4
= 36` is 4-byte aligned only: a stage into shared faults with `misaligned address` on the first launch
(`ptxas` was clean - 88 registers, 0 spills, 10,496 B - so this is a runtime contract, not a compile one).
The three ways out, priced:

| fix | cost |
|---|---|
| 4-byte `cp.async.ca`, four per 16-byte strip | 8 copy instructions a thread a stage instead of 2, and the async overlap survives |
| shared row stride 48 instead of 36 (16-byte aligned) | the eight rows a warp builds a fragment from land on `0,16,0,16,...` banks - the conflict the `+4` exists to avoid - and 1,536 extra shared bytes |
| stage through registers (a synchronous copy one block ahead) | no overlap, because the load must complete before the store: this is the single-buffered schedule again |

**Recorded so the next attempt starts at the 4-byte form.** The 16-byte one was written, compiled and
faulted; nothing in this tree carries it.

**One measured number from the attempt, and it is the K-32 rate isolated:** with the shipped
single-buffered stage, `gemv_q8_rows_mma32_staged` on the qkv shape is **22.944 ms = 37.44 TFLOP/s =
68.9 % of 54.33 TF**, against `gemv_q8_rows_mma_staged`'s **26.102 ms = 32.91 TF = 60.6 %** on the same
binary (40 iterations each). **-12.1 %** at this shape, which is the -13.4 % the family arm saw, and
**68.9 % of the instruction's own ceiling is a much healthier place than the 61.1 %** the K-16 tile holds.

## Final numbers: the shipped K-32 family is 971.6 ms, and the 30 % context penalty is **not** the slice size

**Arm 1, confirmed in the forward** (family arm, chunk 16,384, `--past-tokens 0`, 6 samples, 162 kernel
lines, 0 dropped, `forward: median 16,662.859 ms`):

| rank 3 kernel | K-16 control | shipped K-32 |
|---|---:|---:|
| `gemv_q8_rows_mma32_staged` (the four projections) | 535.350 | **462.133** (-13.7 %) |
| + its quantiser | 558.104 | **484.813** (-13.1 %) |
| `gdn_prefill` (arm 1's win, untouched) | 421.636 | **379.010** |
| **GDN family** | **1,087.753** | **971.569 (-10.7 %)** |
| against the recorded `gdn_ms` | 1,086.3 | **971.6** |
| projection rate | 23.2 TF | **26.9 TF** |

So the two shipped arms together move GDN's phase bucket **1,086.3 -> 971.6 ms**: 421.6 -> 379.0 from
the cum/beta reads and 535.4 -> 462.1 from the instruction, both byte-identical, both gated on the
recorded digests.

**Arm 2, the context penalty, is not the launch granularity.** The engine walks the chunk in four
4,096-token slices, so the question was whether four launches pay more than one. They do not - the qkv
shape across token counts is flat:

| tokens in one launch | ms | TFLOP/s |
|---:|---:|---:|
| 4,096 | 5.749 | 37.36 |
| 8,192 | 11.482 | 37.41 |
| 16,384 | 22.934 | 37.46 |

Four 4,096-token launches are 22.996 ms against one 16,384-token launch's 22.934 - **+0.3 %**, so the
slice size is free and the ~130 ms is not it. **The penalty is what sits between two projections in the
forward**: the same kernel runs at 37.44 TF isolated and **26.9 TF in the forward, 72 % of its own
isolated rate**, and the arithmetic points at eviction - the qkv weight sweep is **26 MB against a 32 MB
L2 per card**, and between one layer's projections and the next the engine pushes the recurrence's 2.4 GB
of query/key/value and the MoE's slabs through that same cache. That is a **placement/scheduling** lever,
worth ~130 ms of this family, and it belongs beside the placement work rather than in a kernel lane.

## The placement lever's instrument was broken for three days, and its premise does not hold (04:40)

The GDN closure above names **placement** as the next lever (~130 ms of this family is eviction between
projections). Two things have to be on the record before any placement arm is believed.

**1. From 2026-12-09 19:41 (`3598a3e`) to 2026-12-12 (`692cf9c`), no split other than `12/12/12/12`
could load.** `placement.slabOfExpert` bounded a rank's slab by `expert_slabs_per_rank` = **6,144 =
12 x 512**, the slab space of a stage that owns *twelve* layers; a stage owning fourteen owns 7,168 and
trips `assert(slab < expert_slabs_per_rank)` on its thirteenth local layer. That is `std.debug.assert` in
ReleaseSafe, so the plan aborted printing **`reached unreachable code` and nothing else** - no shard, no
line. `balanced` (the shipped selectable table), `9,21,35` and every custom table were dead, and the
`even` spelling of the same partition (`custom 12,24,36`) worked, which is precisely why nobody saw it.
The Dec-9 eight-arm sweep (`ad6173b`) is an **ancestor** of the break, so that sweep's result ("nothing
beats 12/12/12/12") is the last valid split measurement; every split decision after it was made on a tree
where the alternatives could not be measured. `hotSetFor` carried the same constant, so a 7,168-slab stage
could never have held its last two layers hot either. Fixed at five sites by asking
`expertSlabsPerRankFor(mode, layersOf(rank))`; digests unchanged, `even` wall **18,911.9 ms** against the
recorded 19,078.8 (-0.87 %), and `9/12/14/13` now fetches **34,106 slabs / 94.3 GB**.

**2. Per-layer `moe` is not additive, so the k=2 map's spread is an artefact.** Arm 0 summed the 48-row
table over `9,21,35`'s ranges and compared it with the measured per-rank `moe` at the same shape:
2,163 / **4,113** / 9,915 / 7,926 predicted against 2,059 / **2,737** / 10,160 / 7,606 measured. Rank 1 is
**-33.5 %** because under `9,21,35` its twelve layers fit its pool and it fetched **194 slabs** where
`even` charged it thousands. `moe` is a property of the stage's working set against its pool, so moving a
layer changes the number that is being summed - the k=2 search optimised a quantity that does not transfer,
and its 1.08x / 2,000-3,000 ms / 1,200-1,500 t/s prediction is **not supported**. The lever that survives
is the *shape* of it (stage working set vs pool), which is what `split-residency-map.md` measured directly
and what makes `9/12/14/13` 2.65x worse; the search that superposed per-layer costs does not.

Consequence for this backlog: the next placement arm is not the ring redesign. It is either (a) a
per-layer table measured **with residency held fixed** (pool size, not per-layer fetch counts), or (b) the
eviction/placement lever the GDN result points at (26 MB sweep against a 32 MB L2), which needs no split at
all.


## hyper read: 830.8 → 732.08 ms (−11.9 %), and the term left is `1/M` — a VRAM decision, not a kernel one

Lane, 2026-12-12. Queue entry 3 priced before the kernel was touched, then two arms, both byte-identical.
**The mixer read path is not short of tensor-core work: it is short of M.** Every number below is a
measurement on this box.

### The roofline, from the kernel's own constants

`ew_hyper_mma_bf16` (`core/src/kernels/elementwise.cu`): `hm_tokens` 16, `hm_tile_k` 32, `hm_down_rows`
320, `hm_streams` 4, `hm_up_columns` 64, 256 threads. Production shape `hidden` 2,560, four streams,
`lowrank` 320, so `hyper` = 10,240.

| quantity | value |
|---|---:|
| MAC per token per hyper block (`down` 320×10,240 + `up` 10,240×320 + `inject` 4×10,240) | **6,594,560** |
| issued FLOP per token per block — the `hi`/`lo` split doubles both matmuls | **26.215 M** |
| hyper-block applications a chunk (12 layers × 2 hc blocks + the final mixer) | **25** |
| issued FLOP per chunk on one rank (25 × 16,384 × 26.215 M) | **10.738 TFLOP** |
| `t_compute` at **55.73 TF** | **192.7 ms** |
| own weights a block stages (`mix_down` 6.5536 MB + `mix_up` 6.5536 MB) | **13.107 MB** |
| weight reads issued per application (1,024 blocks of 16 tokens × 13.107 MB) | **13.42 GB** |
| weight reads issued per chunk (×25) | **335.6 GB** |
| compulsory weight bytes per chunk (×25, one read each) | **327.7 MB** — **amplification 1,024×** |
| activation bytes per application (`hyper_input` read 3× + `mixed` written once) | 2.18 GB → 54.6 GB/chunk |
| `t_memory` at 448 GB/s, issued set (335.6 + 54.6 GB) | **871 ms** |
| issued arithmetic intensity (10.738 TFLOP / 335.6 GB) | **32 FLOP/B**; ridge 124 at HBM, **23.7** at 2.35 TB/s |

**So the roofline is 192.7 ms per chunk and we ran at 12.93 TF, 23.2 % of it — 4.3× above our own floor.**
The issued bytes would take 871 ms at DRAM rate, which is more than the family measured, and that is the
first thing the accounting has to resolve: the 13.107 MB working set is broadcast to the 72 resident blocks
and served from the 32 MB L2, so the weight sweep is an **L2** term, not a DRAM one. Measured, it is 196.8 ms
— 2.35 TB/s.

### The 830.8 ms in buckets, by ablation, summing to 830.8

`tools/bench/hyper_phases.cu` (new) — one kernel, production buffers, `tools/gpu-lock.sh`, events, 100
iterations a arm. Each arm compiles one term out and the cost of that term is `base − arm`; every arm
computes a wrong answer on purpose. `base` is byte-identical to the shipped kernel (**0 of 10,485,760
`mixed` values differ**), which is what licenses the rows. The three arms that read shared memory no warp
stored to are made *finite* rather than tolerance-checked — `ew_sigmoid` asserts and a NaN aborted the
harness on the first attempt.

`base` 8.640 ms at a 4,096-token launch, which is the engine's own 830.8 / 96 = 8.654: **the isolated bench
reproduces the forward to 0.2 %.**

| bucket | term | ms/launch | share | of 830.8 ms |
|---|---|---:|---:|---:|
| **MMA** | `mma.sync` removed, operands still consumed | 0.519 | 6.0 % | **49.9** |
| **non-MMA arithmetic** | epilogue sigmoid + accumulate 0.572, the norm pass 0.146 | 0.718 | 8.3 % | **69.1** |
| **loads / stores** | weight slab's global reads 2.045 (**1.420 of it the addresses**, 0.625 the instructions) | | 23.7 % | 196.8 |
| | B fragment shared reads 0.944 (the 4-way bank conflict, below) | | 10.9 % | 90.9 |
| | the whole injection phase 0.908 | | 10.5 % | 87.4 |
| | activation staging global reads 0.885 | | 10.2 % | 85.1 |
| | epilogue global reads 0.358 + stores 0.146 | | 5.8 % | 48.6 |
| | slab shared store 0.123 | | 1.4 % | 11.8 |
| | **subtotal** | 5.409 | **62.6 %** | **520.6** |
| **barriers + stall** | one of the two barriers per k step removed: 0.461, so 1,504 barriers 0.92 | 0.461 | 5.3 % | 44.4 |
| | unattributed — the shared stalls several terms above have in common | 1.531 | 17.7 % | 146.8 |
| | **subtotal** | | **23.0 %** | **191.2** |
| **total** | | 8.640 | | **830.8** |

**Two controls say the method is sound rather than lucky.** `no slab shared store` costs 2.168 ms against
`no weight prefetch`'s 2.045 — they should be equal, because removing the store also kills the prefetch it
consumes, and 0.123 is the store's own cost. And the structural arm was **thrown out**: `no up epilogue` reads
as 3.251 ms, but SASS shows it took the `up` MMA loop with it (36 `HMMA` in the body → 20, exactly `up`'s 16),
so it is not an epilogue measurement. Two smaller arms price the epilogue cleanly instead (0.572 + 0.358 +
0.146). **`sum of ablations` reads 160 % because marginal costs overlap; the buckets above are the split that
sums.**

### The dominant term, and it is `1/M`

**Loads are 62.6 % and the MMA is 6.0 %.** Inside loads, the largest single item is the staged weight slab's
global re-read at 196.8 ms, and 1.420 of its 2.045 ms is the *addresses* — proved by an arm that keeps the
same five `LDG.128` a k step but from one hot address: 1.420 ms of the 2.045 goes away and the instructions
stay. That is the 1,024× amplification: **a block of 16 tokens streams all 13.107 MB of the mixer's weights,
and there are 1,024 blocks an application.** M is the only axis the weights are amortised over, so this term
is `1/M` by construction.

### `hyper write` at 0.87× is a family-boundary artefact and says nothing about this path

The lead was "same mixer, same data, opposite verdicts". **`hyper_write` contains no mixer.** Its kernels,
from the same arm: `model_inject` 81.6 ms (96 launches) and `model_record_finite` 19.8 ms (48). `model_inject`
is `hyper[idx] += block[idx] * weight` (`core/src/model/glue.cu:71`) — a residual update over
16,384 × 4 × 2,560 f32, no weight matrix, no MMA, 377 MB of traffic a launch. The mixer's weight-side kernel
is `ew_hyper_mma_bf16`, and it is the whole of `hyper_read`. **The two rows cannot be compared**, the same
class of error as the earlier "routed walk vs routed GEMM" conflation.

### Shipped: 830.8 → 732.08 ms, three changes, both digests held

Rank 3, family arm, chunk 16,384, walk 4,096, `--past-tokens 0`, 6 samples + 2 warm-up,
`INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=1`, 0 dropped on all four ranks, no
void.

| arm | change | isolated bench | `hyper_read` rank 3 | gate |
|---|---|---:|---:|---|
| — | recorded control | 8.654 | **830.8** | — |
| 1 (`e19bf2c`) | activation staging prefetched one k step ahead; `up` epilogue as 8 B accesses | 8.654 → 8.096 (−6.5 %) | **774.15** (−6.8 %) | digests held ×2 each |
| 2 (`cf743ea`) | staged slab row stride 32 → 40 bf16: a row was 16 banks, so rows 0/2/4/6 collided four ways on every B fragment read | 8.096 → 7.670 (−5.3 %) | **732.08** (−11.9 %) | digests held ×2 each |
| | | 8.654 → 7.670 (**−11.4 %**) | **−98.7 ms** | |

- **Why arm 1:** `hm_stage_a` was the `down` loop's only global read inside the barrier, 320 times a block,
  with nothing in flight behind it. Smallest correct change: issue the two `hyper_input` values and the one
  `norm_weight` value a thread needs for k step *i+1* before k step *i*'s MMA work. A thread's two indices
  differ by eight tokens and share a column (`ew_threads % hm_tile_k == 0`), so it is two floats and one
  gain. Measured cost of that pass: 0.885 ms, 10.2 %.
- **Why arm 2:** the `no B fragment reads` ablation's 0.944 ms was not instruction count — ptxas already fuses
  the two adjacent bf16 into one `LDS`. It was banks. At 40 bf16 a row is 80 B = 20 banks and the eight rows a
  warp reads land on eight disjoint four-bank windows. Eight and not four because `STS.128` needs 16 B
  alignment and 4 bf16 is 8 B — the wall the GDN dense double buffer already hit. After it, the same ablation
  reads **0.418 ms**, so the mechanism confirms itself; cost 5,120 B of shared (48,420 B a block, still two
  resident blocks) and ptxas is unchanged at 124 registers, 0 spills.
- **Gate, named before the arms:** both are *where and when bytes move* changes, so byte-identity —
  `3817c4a7752d9132` at 16,384 (×2) and `fcb9ded94cf95932` at 4,096 (×2), the recorded values. **No KLD was
  spent** and none is owed: the accumulation order is untouched, and `mixed` differs in 0 of 10,485,760 values
  against the pre-change block on the isolated bench.
- **The wall:** `forward: median 16,490.386 ms` (p10 16,479.0 / p90 16,504.8) against the recorded `--past-tokens
  0` control **16,662.859** = **−1.04 %**. All four ranks: `hyper_read` 735.78 / 733.36 / 729.42 / **732.08**,
  and **no other family moved** — gdn 973.95 vs 972.03, hyper_write 101.36 vs 101.38, qsa_attn 819.35 vs
  819.28, indexer 224.97 vs 224.35, router 74.11 vs 73.99. The 262,144-context wall (19,078.8 ms) was **not**
  re-measured on this tree.
- **One arm was voided and is reported as such:** the first run of arm 2 came back
  `outcome=Void code=fingerprint-changed: load_average.one 2.350 -> 1.800`. Its device milliseconds
  (731.96 rank 3) are attribution only. The clean re-run above agrees to 0.02 %, and the isolated bench — the
  quotable instrument — agrees to 0.5 %.

**Achieved now 14.68 TF, 26.3 % of 55.73 TF**, against a 192.7 ms floor. This is a **kernel** claim:
upstreamable, not a differentiator.

### The next arm, and why it needs a decision rather than a lane

The accounting names exactly one lever with a measured double-digit number left: **raise M**. It is also the
one that cannot be taken inside the kernel.

| arm (`tools/bench/hyper_occupancy.cu`, tested ahead of this lane's work) | ms @4,096 | vs shipped 8.673 |
|---|---:|---:|
| `tokens 64 + k32`, `mixv` in a global scratch | **6.785** | **−21.8 %** |
| `mixv` global alone at M=32 | 6.994 | −19.4 % |
| `tokens 16 + k32`, `mixv` global, 4 blk/SM | 7.064 | −18.5 % |
| shipped at the time (M=16, `mixv` shared) | 8.673 | — |

**The blocker is shared memory, and it is `mixv`.** `mixv_hi/lo` is `2 × hm_tokens × lowrank × 2 B` = 40,960 B
at M=16 — the single largest term of the block's 43,300 B. At M=32 it is 81,920 B and the block cannot be
resident twice, so M>16 forces the low-rank vector into a caller-provided global region. At the campaign's
walk of 4,096 tokens and M=32 that region is `2 × 128 blocks × 32 × 320 × 2 B` = **5.24 MB of VRAM**, against
the **413 KB headroom** I-017a recorded. That is a VRAM decision, not a kernel one, and it touches
`elementwise.zig`'s launcher and whatever allocates the hyper scratch.

**Two ways forward, both priced, neither taken:**
1. **M=32 with `mixv` in a global scratch** — measured −19 %, needs 5.24 MB of VRAM (or a smaller walk).
2. **Halve `mixv` in shared by walking `lowrank` in two 160-wide passes.** `down` would run per half (its
   `hm_down_rows` 320 becomes 160, so 4 warps × 5 tiles rather than 8), and `up`'s accumulator survives both
   passes. The `up` k order stays ascending (`0…159` then `160…319` into the same accumulator), so this is
   **byte-identical** and needs no VRAM — but it is a restructure of both phases' tile ownership, not a
   constant. Expected to reach 3–4 blocks/SM, which the bench prices at −18.5 %.

**And the term that will still be there afterwards:** the injection phase is 87.4 ms (10.5 %) of pure
re-read — it recomputes exactly the `(x * scale) * (1 + w)` that `hm_stage_a` already computed on the same
16,384 × 10,240 values. Fusing it into the staging pass removes a whole pass over the activation, and because
it changes the per-lane partial sums of four dots it is an **arithmetic** change owing **KLD ≤ 0.05568**,
with the control `0.05493 / 92.20 % / 0.00679` named in this file. Not started.

## M=32 is +22.7 %, not −13 %: the `1/M` win is real, halves, and is spent twice over on occupancy

Lane, 2026-12-12 (second sitting). The previous section named the next lever as "raise the token tile and let the
slab amortise". **It was built, gated and measured — and it loses by 22.7 %.** The record below is the refutation
and the mechanical reason, because the reason is what the next arm has to be built around.

### The prediction, written before the edit

`hm_tokens` 16 → 32, nothing else. Blocks/launch 256 → 128, so the weight bytes halve, i.e. the 196.8 ms bucket
→ ~98 ms. Smem 48,420 → 71,204 B, so 2 resident blocks → 1 (8 warps of the SM's 48 instead of 16). Predicted
**net −3 %** (732 → ~755 ms): the slab saving spent, then some, by a stall bucket that roughly doubles.

### Measured

`tools/bench/hyper_phases.cu`, whole box locked, 150 iterations, two runs each; and the digests. `base` is
byte-identical to the shipped kernel at both tiles once the instrument was fixed (see the lesson at the end).

| | M=16 | M=32 | |
|---|---:|---:|---|
| **`ew_hyper_mma_bf16`, per 4,096-token launch** | **7.666 / 7.673** | **9.404 / 9.411** | **+22.7 %** |
| family, ×96 injection-carrying launches | **732.1** (measured) | **~903** (derived, 0.5 % calibration) | back past the 830.8 this family started at |
| `no weight prefetch` (the slab term) | 1.865 | **1.475** | **−21 %** — the arm's only win |
| `no mma` (the tensor pipe) | 0.550 | **1.528** | **×2.8** |
| every other latency-exposed term | | +2.48 ms total | |
| `ptxas` | 124 regs, 0 spills, 48,420 B, 2 blk/SM | **128 regs, 0 spills, 0 stack, 71,204 B, 1 blk/SM** | |
| `ROW-DIGEST` 4,096 | `fcb9ded94cf95932` ×2 | **`fcb9ded94cf95932` ×2** | **the tile does not participate in the reduction** |

**The slab saved 0.39 ms a launch and the halved warp pool cost 2.48 ms.** That is the whole arm in one line.

**And the `1/M` model is directionally right but only ~40 % of the way right.** Halving the weight bytes
recovered **21 %** of the term, not 50 %: at half the resident blocks the same loads cost more to hide, so the
saving and the loss are entangled in the same bucket. The `no mma` term growing **×2.8** is the cleanest single
symptom — a block that is 6.0 % MMA at two residents is 15 % MMA at one, which says the tensor pipe was being
kept fed by *the other block* rather than by its own instruction-level parallelism. That is the same conclusion
the attention lane reached from the other direction (`M=32` there was also +17 %, and also refuted the ILP
reading).

### `M x L` is the conserved product, and it decides every future tile arm

The shared request is `80L + 4ML + 144M + 36` bytes, where `L` is how much of `lowrank` one pass stages. Two
resident blocks allow 51,200 B, so:

| M | L = 320 | L = 160 | L = 80 |
|---:|---:|---:|---:|
| 16 | **48,420 B — 2 blocks (today)** | 25,380 — 2 | 13,860 — 2 |
| 32 | 71,204 — **1 block** | **37,924 — 2** | 21,284 — 2 |
| 64 | 116,772 — **does not fit** | 63,012 — 1 | **36,132 — 2** |

So **no wider tile is reachable at `L` = 320**, and `M` = 32 or 64 becomes reachable only by *also* tiling the
contraction. The register file caps at two residents independently (124 × 256 × 2 = 63,488 of 65,536), so
L-tiling alone at M=16 buys no extra occupancy — it only makes room for a wider tile later. This is the same
shape as the partitioning result in this ledger: `layers × tokens` was the conserved product there, `M × L` is
the conserved product here, and in both cases the axis that looks free is not.

### Withdrawn: the address/instruction split of the weight-slab term

The previous section reported the slab term as "2.045 ms, **1.420 of it the addresses**, 0.625 the
instructions", from `weight prefetch, hot address`. **That split is not reproducible and is withdrawn.** Three
M=16 runs of that arm give 1.420, 1.806 and 0.884 ms — a 2× spread — because pointing every block at one 16 B
address does not remove bandwidth, it removes bandwidth *and* capacity *and* latency at once, and which of those
dominated changed with the tree. The **total** (1.840 / 2.045 / 1.865 ms → ~196 ms of the family) is stable to
±5 % and stays. The decomposition inside it does not exist with this instrument.

### The instrument lesson, because it cost an arm

The first M=32 run reported `base` differing from `shipped` on half of `mixed` — and the bug was **in the bench,
not the kernel**: `hyper_phases.cu` carried its own copy of the activation prefetch with the two steps the M=16
tile needs hardcoded, so at M=32 it under-staged the second m16 tile. Fixed by deleting the copy and calling the
kernel's own `hm_activation_fetch` / `hm_activation_store`. **An instrument that duplicates the block must
derive every tile-dependent constant from the block** — the same rule as the constants themselves, and the
third time this family has been bitten by a duplicated invariant.

Isolated bench ↔ forward calibration, unchanged and worth stating: `shipped` 7.666 ms × 96 = 735.9 against the
measured `hyper_read` 732.08, i.e. **0.5 %**. The bench is the quotable instrument for this family.

## The instrument, stated once so the next kernel gets it first

`tools/bench/hyper_phases.cu` reproduces the forward to **0.2 %**: `base` 8.640 ms a launch against the
measured `hyper_read` 830.8 / 96 = 8.654, and after the tile work `shipped` 7.666 against 732.08 / 96 = 7.626,
0.5 %. `tools/bench/indexer_scores_shape.cu` does the same for the indexer: `shipped` 2.836 ms at 16,384 blocks,
which is 2.48 ms at the engine's mean block count, against 465.53 / 192 = 2.425 ms - **2.3 %**. **Both turn every hypothesis into a 100-launch isolated arm instead of a
6-sample wall**, and both were built *before* an arm was spent. The pattern to copy: include the kernel's own
`.cu`, call the real kernel for the reference row, write a templated copy whose default arm must reproduce it
byte for byte, and keep a **hot-address** arm in the set because it is what distinguishes a bandwidth story
from an instruction story. The hyper numbers this instrument settled: 327.7 MB compulsory → 335.6 GB issued
(**1,024×**), the four-bucket split summing to 830.8, and the M=32 refutation — whose sentence is the whole
arm: **the slab saved 0.39 ms and the halved warp pool cost 2.48 ms.**

## indexer, arm 1 of 2: 861.60 → 566.39 ms (−34.3 %), byte-identical — key reuse, and the family is ONE mechanism

Same method, shape of record (chunk 16,384, context 262,144, walk 4,096, **past 49,152**, rank 3), 6 samples +
12 warm-up, 0 dropped, no void. Control: `indexer_ms` **861.60** against the recorded **863.3**, 0.2 %.

**One mechanism, not two.** `indexer_block_scores` is **760.58 ms = 88.3 %** of the family; projections 68.49
(7.9 %), `group_topk` 27.95 (3.2 %), the other five kernels 4.87 (0.6 %). Unlike `gdn_ms`, nothing is hiding.

### The roofline, and the reading it got wrong

Production shape from the constants: `indexer_row_chunk` 256 means **256 rows a launch**, not 4,096 — 192
launches = 3 indexed layers × 4 slices × 16 row chunks × 1 group — against ~14,336 pooled blocks
(`arena_length / compress_ratio`, walking 12,288 → 16,384). 512 MAC a (row, block) pair.

| | value |
|---|---:|
| pairs per rank-chunk | 16,384 × 14,336 = 2.35e8 |
| FLOP, 3 indexed layers | **721.5 GFLOP** |
| `t_compute` at 55.73 TF (it is scalar FFMA — there is no MMA here) | **12.95 ms** |
| `t_compute` at the 23.3 TF f32 FFMA peak | **30.97 ms** |
| key bytes issued (256 B a pair) | 180.4 GB → **402 ms at 448 GB/s** |
| compulsory key bytes | 50 MB → ~3,600× |
| issued intensity | 4 FLOP/B; ridge 124 at HBM, 9.9 at FFMA+L2 |
| measured, before | 760.58 ms = **0.949 TF, 4.1 % of the FFMA peak** |
| measured, after | 465.53 ms = **1.550 TF, 6.65 % of the FFMA peak** |

**The intensity said memory-bound and the intensity was wrong.** The bench's hot-address arm — every block
reading one key address, same instructions, same store — changed **−0.7 %**. The 1.1 GB of issued key reads a
launch is served without cost. This kernel is **instruction/dependency bound**, and the dominant term is a
reduction.

### The bucket table, summing to 760.6 ms

`tools/bench/indexer_scores_shape.cu`, whole box locked, 40 iterations, every arm **0 of 4,194,304 `scores`
differ** where it claims reuse:

| bucket | cost | of 760.6 ms |
|---|---:|---:|
| **per-dot warp reduction** — 5 shuffle-and-add per 128-deep dot, ten instructions to combine four MACs a lane | 45.9 % | **~349** |
| **key reuse** — re-read once per index head *and* once per row | 26.4 % | **~201** |
| remainder: query loads, FMA, index arithmetic, stores | 42.1 % | ~320 |
| key bytes from one address (discriminator, not a component) | −0.7 % | ~0 |

### Shipped: reuse only, −35.5 %

The key pair was loaded once per index head (4× at the same address) and once per row. `indexer_rows_per_cta`
= 4 rows share one load and the key is hoisted out of the head loop; each dot still accumulates ascending in
`dim` with the same `partial += a.x * b.x + a.y * b.y`, so **the gate is the digest pair and no KLD was owed or
spent**.

| | before | after |
|---|---:|---:|
| `indexer_block_scores`, 192 launches | **760.58** | **465.53** (−38.8 %) |
| `indexer_ms`, rank 3 | **861.60** | **566.39** (**−34.3 %**) |
| achieved TF | 0.949 | **1.550** |
| `ptxas` | 48 regs, no `__launch_bounds__` | **48 regs, 0 spills, `__launch_bounds__(128, 10)`** |
| digests | `fcb9ded94cf95932` / `3817c4a7752d9132` | **both, ×2 each** |
| wall | 19,355.08 | **18,831.10** (**−2.71 %**, p10 18,826.8 / p90 18,849.7) |
| family against theirs | 2.9× | **1.91×** |

**The occupancy sweep, and why rule 37 does not bite here.** First cut was 138 registers — 3 CTAs a SM, twelve
warps of 48 — and bounding it was the first thing the edit did. But the sweep says the trade is flat: 2 rows at
12 CTAs (40 regs, full 48 warps) 2.868 ms, **4 rows at 10 CTAs (48 regs) 2.846**, 4 rows at 8 CTAs (64 regs)
2.836, 8 rows at 6 CTAs (80 regs) 2.893 — within 2 %. The attention and hyper tiles need two resident blocks
because they have a **tensor pipe** to keep fed; this kernel has none and is shuffle-latency-bound, so the
shuffle pipe saturates per warp rather than per SM. Ten CTAs was taken for its register margin over the arm it
ties with.

### What is left, and it owes KLD

**The reduction is 45.9 % of the kernel and it cannot be removed byte-identically.** One warp per 128-deep dot
spends ten shuffle-and-add instructions to combine four multiply-adds a lane; putting a dot on one lane removes
the reduction entirely but sums in sequence instead of a tree, which changes the score's rounding — and the
scores feed the selection, so **a moved selection is arithmetic even when the scores are "just" scores**. That
arm owes **KLD ≤ 0.05568** with this file's control (0.05493 / 92.20 % / 0.00679), and the bench already prices
its ceiling: with the reduction removed the 4-row arm runs **2.719 → 1.526 ms**, i.e. ~2.8× on the kernel and
~590 ms of the family. **That is the next arm and it is the largest single number on this board.**

### The bug the digest pair could not see, and the test that could

The first cut of the reuse change hardcoded `head < 4` in the inner loops and dropped the runtime
`index_heads` bound. **The checkpoint has `indexer_n_heads` 4, so both digests held** — `fcb9ded94cf95932` and
`3817c4a7752d9132`, twice each — while the kernel was summing index heads that do not exist. It was caught by
`zig build test-attn-ew`'s fixture-shaped gate, which runs a *smaller* head count:

```
layer2/attn/indexer/selected   entries 108, selected 70, set_difference 2, list_order 20
expected 0, found 2
```

The fix gates the unrolled passes on loop-invariant predicates (`head_live[]`, hoisted out of the dim loop by
ptxas, so four heads pay nothing for the generality) and costs **2.3 %** of the win: `indexer_block_scores`
465.53 vs the buggy 455.01, `indexer_ms` 566.39 vs 555.65. **Recorded because it is a general lesson: a digest
pair is a statement about one checkpoint's shape.** Where a change replaces a runtime shape constant with a
compile-time one, the digest is not the gate; the fixture-shaped test is, and this is the third time tonight a
gate that could not see the failure was the one being trusted.

## indexer, arm 2 of 2: the dead broadcast, 566.39 → 527.32 ms (−6.9 %) — counted before it was built

The reduction owns 45.9 % of `indexer_block_scores`, so it was the next target. **The count decided the gate
before the edit, and the count refuted the hypothesis it was given.**

### The count: six shuffles a reduction, five of them live

SASS of the shipped kernel, `cuobjdump -sass | grep SHFL`:

```
SHFL.DOWN PT, R24, R36, 0x10, 0x1f     <- stage 16
SHFL.DOWN PT, R24, R20, 0x8,  0x1f     <- stage 8
SHFL.DOWN PT, R24, R24, 0x4,  0x1f     <- stage 4
SHFL.DOWN PT, R24, R24, 0x2,  0x1f     <- stage 2
SHFL.DOWN PT, R24, R24, 0x1,  0x1f     <- stage 1
SHFL.IDX  PT, R24, R24, RZ,   0x1f     <- the broadcast
```

**All five `DOWN` stages are live, and the broadcast is the only dead one**, because the partials are *not*
held by four lanes. `lane_dim(pass, lane) = pass * 64 + lane * 2` over `index_dim` 128 in two passes gives lane
L the dims `{2L, 2L+1, 64+2L, 64+2L+1}` — 32 lanes × 4 dims = 128, every lane live. **Five stages is the floor
for a 32-lane float sum**, and the two-shuffle form (a reduction inside a quad) is not a shorter reduction of
the same partials: it is a different *partition of the contraction*, so lane L would sum different dims and the
rounding would move. That is arithmetic. The broadcast is not.

### Arm 2, shipped: `warp_sum` → `warp_sum_to_lane0`

The score is consumed by lane 0 alone (`if (lane == 0) scores[...] = ...`), so the broadcast back to all 32
lanes is a dead shuffle. `warp_sum_to_lane0` already existed in this file for the decode kernel, with the same
five stages; lane 0's value is bit-identical.

| | arm 1 | **arm 2** | vs control |
|---|---:|---:|---:|
| static `<SHFL>` in the kernel | 192 | **160 (−16.7 %)** | |
| static `<FADD>` | 188 | 172 | |
| `indexer_block_scores`, 192 launches | 465.53 | **426.79** (−8.3 %) | **760.58 → 426.79, −43.9 %** |
| **`indexer_ms`, rank 3** | 566.39 | **527.32** (−6.9 %) | **861.60 → 527.32, −38.8 %** |
| achieved TF (721.5 GFLOP/rank-chunk) | 1.550 | **1.690** | **7.25 % of the 23.3 TF FFMA peak** |
| `ptxas` | 47 regs, 0 spills | **47 regs, 0 spills** | |
| gate | digest pair ×2 | **digest pair ×2** | **no KLD owed** |
| wall | 18,831.10 | **18,777.30** (p10 18,763.9 / p90 18,806.0) | **19,355.08 → 18,777.30, −2.99 %** |
| family vs theirs | 1.91× | **1.78×** | |

**The 8.3 % is more than 16.7 % of the shuffle count predicts**, which says the broadcast was the expensive
one: a `SHFL.IDX` result feeds the store immediately, so its latency is exposed, where a `SHFL.DOWN` stage sits
behind the next one.

### The form that was NOT built, and the gate collision that blocks it

A quad reduction — 4 lanes a dot, 2 stages instead of 5 — is **2.5× fewer shuffles a dot**, and the remaining
bucket is ~175 ms of 426.79 (41 %). It is not built, for two reasons and the second is not mine to decide:

1. It reassigns which dims each lane sums, so it is **arithmetic** and owes **KLD ≤ 0.05568** against the
   control `0.05493 / 92.20 % / 0.00679`.
2. **It collides with a correctness gate that is exact by design.** `zig build test-attn-ew` asserts
   `layer2/attn/indexer/selected … set_difference == 0` against the fp32 reference *and*
   `indexer selection vs fp32 transcription … list_order 0`. A ~1e-7 relative move in the scores reorders ties
   in `select_key`'s packed `(score bits, block index)`, so those gates would go red — and they are the gates
   that caught `824022f`'s hardcoded head count. **Whether the indexer's fixture selection gates become
   tolerance-based or KLD-gated is a policy change to a correctness gate, and it needs the orchestrator.**

So the honest position: 38.8 % is landed and byte-identical; the last ~175 ms of the reduction is available only
by spending quality margin *and* re-specifying an exact gate, and the two must be decided together.

### Three reusable facts from this family

1. **The indexer is ONE mechanism (88.3 %) — the hidden-second-mechanism pattern is 3-for-4, not 4-for-4.**
   `gdn_ms` hid 51.3 % of projections, `hyper read` hid a 1,024× amplification inside one bucket, and the
   indexer's `block_scores` is 88.3 % of its own family with nothing behind it. Checking still costs one
   family arm and is still worth it; it no longer pays to assume.
2. **Intensity said memory-bound and the hot-address arm refuted it at −0.7 %.** 4 FLOP/B issued, 180 GB of
   key reads, a ridge of 124 — and pointing every block at one key address changed nothing measurable. The
   kernel is reduction-bound. **An arithmetic-intensity roofline is a hypothesis, not a floor.**
3. **Rule 37 does not bite on a shuffle-latency-bound kernel.** 2/4/8 rows at 12/10/8/6 CTAs a SM are within
   2 %, because there is no tensor pipe to keep fed and the shuffle pipe saturates per warp. The two-block rule
   is a statement about a pipe, not about tiles — the scope qualification now in `AGENTS.md`.

## routed experts: 994 ms is ONE mechanism, the GEMM is at 40 % of its own ceiling, and the MMA is 41 % of it
## — so the FP4 rung's 8x headroom buys 1.6x and 17 % of the family does not reach the wall

Lane, 2026-12-12. Queue entry 5. Priced before the kernel was touched, then the two arms the entry
asked for. **Two results, and the second one is the one that matters: the two-term FP4 rung is
affordable on quality (KLD 0.05510 against a 0.05568 bar) and it still does not ship, because its
−17 % of the family converts to −0.35 % of the wall at `past 0` and +1.8 % at the campaign shape.**

### The roofline, from the config's constants

`hidden` 2,560, `moe_intermediate` 640, 512 experts, top-10, all read from `kernels/moe.zig`. The arm
is `--dense-mode layer-split`, so each rank owns **12 layers whole, all 512 experts** and therefore
*all* of a layer's pairs: no expert-parallel division appears in this family's numbers.

| quantity | value |
|---|---:|
| pairs a rank's layer takes (`16,384 x 10`) | **163,840** |
| MAC a pair costs (`2 x 640 x 2560 + 2560 x 640`) | **4,915,200** |
| useful FLOP, 12 layers | **19.33 TFLOP** |
| issued FLOP, 12 layers (rows padded to 32, `planGroupedSchedule`'s `advance`) | **22.02 TFLOP** (1.139x) |
| bf16 `m16n8k16` ceiling (`mma_family_rate.cu`) | **55.73 TF** |
| `kind::mxf4nvf4` ceiling, one term, smem + `ldmatrix` | **400.43 TF** |
| the same, two terms (2 MMAs per 64-value K window for one product) | **200.22 TF** |
| weight bytes a chunk reads if each expert's slab is read once (48 slices x 512 x 2.76 MB) | **68.0 GB** |
| the same at the measured **5.4 blocks an expert** (each staged pair re-reads the slab) | **193 GB** |
| `t_memory`, compulsory | **152 ms** at 448 GB/s |
| `t_memory`, issued | **431 ms** at 448 GB/s, **183 ms** at 2.35 TB/s L2 |
| `t_compute` on issued FLOP (22.02 TFLOP) at 55.73 TF | **395 ms** |
| the same at 200.22 TF (fp4x2's two-term rate) | **110 ms** |
| **roofline** | **395 ms bf16 / 110 ms fp4x2** (347 / 97 on useful FLOP) |
| ours | **994 ms = 20.5 TF useful, 36.7 % of 55.73; the GEMM alone is 932.6 ms = 42 % of its own floor** |

**Bytes are not the term, and the sweep is what proves it rather than the arithmetic.** Issued traffic
at DRAM rates would be 431 ms, which is not negligible — but the bench prices it exactly: going from 5
blocks an expert to 15 cuts per-row DRAM by 3x and moved per-row cost from 424 to 389 ns, i.e. **the
whole DRAM term is ~10 % of the kernel** and the re-reads are served from L2 (the entry's 10 slabs are
27.6 MB against a 32 MB L2). So the family is arithmetic and staging, not bandwidth, and the 395 ms
floor is the number to hold it against.

### The buckets, and the family is ONE mechanism

Rank 3, chunk 16,384, `--past-tokens 0`, `INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1`, 6 samples +
2 warm-up, 162 kernel lines, 0 dropped: `routed_ms` **988.73** against the recorded **994** (−0.5 %,
the control).

| kernel | launches | ms | share |
|---|---:|---:|---:|
| `moe_grouped_dequant_hmma_pair` (gate+up+silu) | 1,400 | **638.63** | **64.6 %** |
| `moe_grouped_dequant_hmma` (down) | 1,400 | **293.97** | **29.7 %** |
| `model_moe_combine` | 48 | 56.13 | 5.7 % |
| **total** | 2,848 | **988.73** | |

**One mechanism, not two** — 94.3 % is two launches of one bf16 GEMM. The hidden-second-mechanism
pattern is therefore 3-for-5: `gdn_ms` hid 51 % of projections, hyper hid a 1,024x amplification, the
indexer hid nothing, and this family hides nothing either. No `moe_scatter_rows`, no activation
quantiser, no gather: I-153's fusion and the epilogue row map already removed them.

**And 1,400 launches for 48 layer-slices is 29.2 batches a slice, not the 35.4 the older census
recorded** — the entry is a capacity-10 batch of a 4,096-token slice, so ~292 distinct experts a slice
(a layer's four slices union to ~470, which the per-layer table's `experts=` column shows).

### The bench, and what it says the dominant term is

`tools/bench/moe_routed_entry.cu` (new) launches **the shipped entry points** over one schedule entry
— no copied body, because a body copied into the harness is how the hyper lane's M=32 arm measured its
instrument instead of its kernel. Sweep of the entry shape, 7 samples x 30 iterations, whole box
locked, `-gencode arch=compute_120a,code=sm_120a`:

| rung | blocks | GEMM ms | us/block | useful TF | % of *its* ceiling | MMA floor | MMA share of the kernel |
|---|---:|---:|---:|---:|---:|---:|---:|
| bf16 (pair+down) | 50 | 0.6112 | **12.22** | 22.52 | 40.4 % of 55.73 | 0.2470 | **40.4 %** |
| bf16 | 60 | 0.7422 | 12.37 | 23.31 | 41.8 % | 0.3105 | 41.8 % |
| bf16 | 150 | 1.8062 | 12.04 | 25.25 | 45.3 % | 0.8185 | 45.3 % |
| **fp4x1** | 50 | 0.3128 | **6.84** | 40.25 | 10.1 % of 400.43 | 0.0344 | **11.0 %** |
| fp4x1 | 150 | 0.9405 | 6.71 | 45.31 | 11.3 % | 0.1139 | 12.1 % |
| **fp4x2** | 50 | 0.3360 | **7.73** | 35.59 | 17.8 % of 200.22 | 0.0687 | **20.5 %** |
| fp4x2 | 150 | 1.0092 | 7.52 | 40.43 | 20.2 % | 0.2278 | 22.6 % |

**Calibration**: the cost is flat in blocks (12.0-12.4 us for bf16, 7.5-7.8 for fp4x2's GEMM across a
3x range), and the engine's own per-entry figures — 0.6609 ms for bf16's pair+down and 0.4222 for
fp4x2's GEMM — put its mean entry at **54.4 blocks** under *both* arithmetics, agreeing to 0.4 %. So
the shape is the engine's. **The quantisers do not calibrate and are reported rather than hidden**:
0.1208 ms an entry in the engine against 0.055 here, 2.2x, because `stream_in` is hot in the bench and
is not in the engine.

**The dominant term is the operand path, and it is the same cost in both arithmetics.** The MMA floor
is 4.94 us of bf16's 12.22 us a block and 1.37 of fp4x2's 7.73, so ~6.4-7.3 us a block is staging: the
expert's packed column strip and its scale word staged `tiles` times an entry, the two activation
planes re-read from global per block, three pipeline stages and one barrier a k tile. **8x the MMA rate
moved the kernel 1.6x**, which is the arithmetic of a kernel that is not MMA-bound: 40.4 % of a low
ceiling looks worse than 17.8 % of a high one and means the opposite.

### Arm 1: the FP4 rung's quality, measured for the first time — it passes

`fp4x2` has existed behind `INFERNO_EXPERT_MMA` since I-119 and its **KLD arm had never been spent**
(a wall wash did not justify one). The gate decides the mechanism, so it goes first. Control first, as
this file's own correction demands:

```bash
INFERNO_GPU_LOCKED=1 INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 \
  target/release/qualitygate --base /home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld \
  --chunks 100 --kld-t 512 --out /tmp/kld-control
```

| | recorded | this tree |
|---|---:|---:|
| KLD mean | 0.05493 | **0.05493** |
| same top-1 | 92.20 % | **92.20 %** |
| ln(PPL/base) | 0.00679 | **0.00679** |

Digit for digit, so the invocation is the recorded one. Then the same command with
`INFERNO_EXPERT_MMA=fp4x2`:

| | control | **fp4x2** | delta |
|---|---:|---:|---:|
| KLD mean | 0.05493 | **0.05510** | **+0.00017** |
| inside the 0.05568 bar by | 0.00075 | **0.00058** | |
| same top-1 | 92.20 % | **92.22 %** | +0.02 |
| ln(PPL/base) | 0.00679 | **0.00386** | better |
| wall | 794 s | 785 s | |

**It fits, with 0.00058 of the bar left**, and the two-term split costs 0.00017 KLD for ~8 bits of
activation instead of 4 (the mechanism gate: `stream_in` 9.21 % -> 0.85 % rms, `silu*up` 8.80 % ->
1.25 %). This is the first KLD number the rung has ever had, and it retires the open question: **the
FP4 axis is affordable.** (The single-term rung's 0.09125 does not, and still does not.)

### Arm 2: and it does not convert — the launch count is the wall

Same family arm, same shape, `INFERNO_EXPERT_MMA=fp4x2`; then the same two arms at the campaign shape
(`--past-tokens 49152 --samples 6 --warmup 12 INFERNO_LAYER_COST_SKIP=20`).

| | control | fp4x2 |
|---|---:|---:|
| `moe_grouped_gemm_inplace` (gate, up, down) | — | **597.88** |
| `moe_quantize_gathered_f32` | — | 102.16 |
| `moe_silu_quantize` | — | 67.41 |
| `moe_grouped_dequant_hmma_pair` | 638.63 | — |
| `moe_grouped_dequant_hmma` | 293.97 | — |
| `model_moe_combine` (both) | 56.13 | 56.33 |
| **`routed_ms`, rank 3, past 0** | **988.73** | **823.79 (−16.7 %)** |
| **`routed_ms`, rank 3, past 49,152** | **1,001.39** | **830.21 (−17.1 %)** |
| launches per layer-slice | **2** | **5** (+4,265 on rank 3) |
| wall, past 0 | 16,409.685 | **16,351.467 (−0.35 %)** |
| **wall, past 49,152** | **18,764.851** | **19,097.110 (+1.8 %)** |
| device total, rank 3 | 5,302.39 | 5,117.50 |

So the GEMM itself does what the bench says: 932.60 -> 597.88 ms (**−35.9 %**), and the two quantisers
hand back 169.57 of the 334.72, for **−17 % of the family**. And the wall takes it back and then some:
**+332 ms at the shape the campaign actually runs**, with rank 3's own `compute` *falling* 89 ms while
its hop wait rose 427 — the pipeline is serial across four ranks, so a rank that finishes its stage
earlier waits, and 4,265 extra launches are host work on the stage that produces the residual.

**The per-launch price is therefore the finding**: 503 ms of wall for 4,265 launches, ~118 us each,
against a 171 ms family win. At `past 0`, where the ranks are not fetch-paced, the same 4,265 launches
cost 107 ms and the arm is −0.35 %; **the launch cost is not a constant, it is a function of the
regime**, and at 262 k it exceeds the family's saving. Nothing about the kernel changed between the two
rows — only which term of the wall the rank is waiting on.

**So the FP4 rung as it stands is rejected on the wall, not on quality**, and the entry's 8x-arithmetic
premise is answered: the family is operand-path bound, so a faster MMA cannot carry it, and the rung's
three extra launches per entry cannot be paid for out of a 171 ms saving.

### The change that follows, priced

To bank the −171 ms the rung must launch what bf16 launches: **2 per entry, not 5.** The three it adds
are `moe_quantize_gathered_f32` (the gate/up operand), the split of gate and up into two in-place GEMM
launches, and `moe_silu_quantize` (the down operand). Priced from the measurements above:

| piece | today | the shape that removes it | worth |
|---|---|---|---|
| gate and up as two launches | 2 x `moe_grouped_gemm_inplace` at 10 blocks each | a pair form staging both projections in one block, as `moe_grouped_dequant_hmma_pair` does for bf16 (double the B stage: 6,144 -> 12,288 B static, **rule 37 holds** at 2 x 12,288 <= 102,400 and no register change) | **1,425 launches**, ~168 ms of wall |
| `moe_silu_quantize` | a second pass over the pair's `[gate \| up]` output | the FP4 quantisation in the pair's own epilogue, where `silu(gate)*up` is already computed | 1,425 launches + 67.81 ms of device |
| `moe_quantize_gathered_f32` | 40,960 gathered rows a slice, i.e. each token row quantised 10x | quantise the **token** rows once a slice and index the fragments by token row in the MMA's A load — the pattern the int8 rung already uses (`activation_rows`) | 1,377 launches + ~93 of 102.16 ms |

All three are needed: at 4 launches an entry the launch cost is ~336 ms against the 171, still a loss.
The second row is also the one that attacks the **operand path** the bench names, since it deletes a
full pass over the activation.

**And the tile lever the bench prices, which is smaller but independent of FP4:** the in-place kernel
pairs **2** MMA row tiles per staged weight block (`inplace_m_tiles` 2, 64 threads). Cost is flat per
block (7.73 us for fp4x2), so 4 tiles a block would serve 64 rows for ~the same stage — **worth up to
−22 % of the fp4x2 GEMM and −29 % of the bf16 pair** — at 128 threads with the same 6,144 B of static
shared and the same registers a thread, so rule 37 is satisfied with room (12,288 x 2 <= 102,400;
~80 regs x 128 x 2 = 20,480 <= 65,536). It is **not** a one-line change: the schedule writes one map
entry per block, and `tile_rows` is shared with the bf16 dequant path, whose shared memory would go
45,056 -> 62,464 B and drop it to one CTA a SM. The in-place kernel needs its own pairing.

### Verdict: the arithmetic is proven and affordable, the overheads are why it still loses

Recorded as a **negative with a mechanism**, because it is the most useful kind and because it retires
the standing reason this axis was left closed.

1. **The arithmetic is proven and affordable.** `kind::mxf4nvf4` measures **400.43 TF** through the
   smem + `ldmatrix` operand path this kernel uses (439.52 registers-only, `mma_family_rate.cu`), the
   checkpoint needs **no requantisation** (its `U8 [N, K/2]` e2m1 nibbles + `F8_E4M3 [N, K/16]` per-16
   scales are exactly the `4X`/`ue4m3` operand), and the two-term split measures **KLD 0.05510 against
   a 0.05568 bar: 0.00017 spent of the 0.00075 margin.** That is the first arithmetic change of this
   campaign that fits, and it stays on the record as **available**, not as dead.
2. **The wall still loses 1.77 %** (18,764.851 -> 19,097.110 at the campaign shape), and what takes the
   family's 171 ms back is the two overheads, neither of which was ever fetch-bound. **They are two and
   they must be named separately**, because they have different fixes:
   - **the activation quantiser** — 466 ms of device work on the one-card 16,384-token arm
     (`NIGHT-PLAN.md`, 48 layers: `bf16` 3,118.8 ms of expert GEMM -> `fp4x2` 1,812.8, quantiser
     ~466), and **169.57 ms** on this lane's own 12-layer rank-3 arm at 262 k
     (`moe_quantize_gathered_f32` 102.16 + `moe_silu_quantize` 67.41). It is host/ALU work on an
     operand the bf16 rung gets for free by rounding to bf16 in shared memory.
   - **the launch gaps** — 770 ms on the same one-card arm from **+5,100 launches** over 48 layers;
     **503 ms of wall net of the family win from +4,265 launches**, ~118 us a launch, on this lane's
     four-rank arm at 262 k. The price is not a constant: the same +4,265 launches cost 107 ms at
     `past 0`, so it is a function of which term the rank is already waiting on.
   So the old "wall wash" verdict was **directionally right for a reason it had not measured**:
   1,306 ms of GEMM saving against ~466 + ~770 ms of overhead, and the second term is what closes the
   gap at 262 k where the first is hidden.
3. **What would make it pay, and it is two coupled changes, not one.** Fuse the activation quantiser
   into the producer that already exists (the bf16 pair computes `silu(gate)*up` in its epilogue, so
   the half that is already fused is the half that is *not* the cost), and **group the launches the way
   the competitor does** — `MMQ_GROUP`-style, device-side expert bounds, several experts per launch,
   which is a scheduling change rather than three piecemeal fusions. Each has a measured size (466 and
   770 ms against a 1,306 ms saving), so **the arithmetic closes only if both are addressed**; either
   alone leaves it short. The three structural pieces priced in the previous section are the same
   change seen from the kernel side.
4. **It is the next big item on this family, not a dead axis.** −343 ms on `moe` of the rank that paces
   the wall, with the quality already paid for. What it is not is a lane-sized edit: the quantiser
   fusion and the launch grouping are coupled, which is why both are handed on together.

### What this changes about the queue

- **Entry 5 (−343 ms) is not reachable by the arithmetic route in the shape it exists.** The family's
  own floor is 347 ms and its kernel is operand-path bound, so the deliverable is the launch structure
  above, not a rung flip.
- **The FP4 axis is no longer "unaffordable on quality"** — that was the standing reason not to spend
  arms on it, and it is now false at +0.00017 with 0.00058 of bar left. What blocks it is the launch
  count.
- **A routed-experts family win of 17 % is worth ~0 of wall**, which is the same lesson the hyper and
  indexer lanes measured from the other side: at 262 k the wall is paced by the fetch/hop term, so
  device savings inside one rank's stage do not convert unless they shorten the stage that gates the
  residual. Report the family number *and* the wall number for this family, always.

## The projections, 2026-12-15: the roofline is instruction pressure, the tile's bytes were never the term, and **40 % of the QSA family was one activation plane quantised 51 times**

Lane: QSA projections (2.99× the competitor per card-layer) and GDN projections, the one kernel
`gemv_q8_rows_mma32_staged*`. **The gap is now half closed and it was not a kernel problem at all.**
Both regions' per-launch numbers, the kernel's own issue-count roofline, the tile refutation, and the
one change that landed are below. Control tree: `97532b6` (shipped default, KLD 0.05491).

### 0. The two regions as they stand, per launch (16,384-token chunk, walk 4,096, 4 ranks, one forward)

`INFERNO_MICRO_BATCH=4096 INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=90`,
one recorded forward #91, `dropped=0 untimed=0`, wall **6,293.8 ms** (p10 6,293.1 / p90 6,299.4;
the recorded 6,296.675 reproduces at −0.05 %, rule 16).

| region / kernel | launches | device ms | us a launch | per card-layer |
|---|---:|---:|---:|---:|
| **QSA projections, family** | | **994.24** | | **20.71** |
| `gemv_q8_rows_mma32_batched_f32x` | 2,448 | 483.13 | **197** | |
| `gemv_q8_quantize_rows_f32` | 2,448 | **401.66** | **164** | |
| `ew_rmsnorm_grouped` | 96 | 35.11 | 366 | |
| `model_sigmoid_mul`, `model_cast_f32_bf16`, `moe_convert_f32`, `rope_apply_rotary` | 112/144/48/96 | 32.57 / 20.28 / 16.92 / 4.60 | | |
| **GDN projections, family half** | | **1,611.60** | | **33.6** |
| `gemv_q8_rows_mma32_batched` (bf16 out) | 432 | 1,417.86 | **3,282** | |
| `gemv_q8_quantize_rows_bf16` | 432 | 92.80 | 215 | |
| `gemv_bf16_rows_tiled` (the 48-wide `b`/`a` gates) | 288 | 55.36 | 192 | |
| `moe_convert_f32_rows` + `model_cast_f32_bf16` | 432/144 | 26.26 + 19.35 | | |

Σ both regions **2,605.9 ms of an 11,796.8 ms device sum (22.1 %)** on the control tree. The two
per-card-layer columns are what the competitor's 9.25 ms/layer is comparable to: **QSA 2.24×, and it
was never the tile** (§3).

### 1. The roofline, from the kernel's own issue counts

`ncu` works on this box now (`RmProfilingAdminOnly: 0`) — the ablation harness's header still says it
does not. On the shipped `gemv_q8_rows_mma32_batched` at the qkv shape (k 2,560 / n 10,240 / 16,384
tokens, grid 160 x 256), one launch, **18.568 ms = 46.3 TF**:

| counter | value | reading |
|---|---:|---|
| **executed instructions** | **3,152,281,600** | 1.258e9 of them non-fused FP32 |
| issued warp a scheduler a clock | **0.40** | 40 % of issue; eligible warps **1.23 of 12** |
| warp cycles an issued instruction | 17.43 | of which **MIO throttle 5.9 = 34 %** |
| `l1tex__throughput` / `lts__throughput` | **71.95 % / 70.51 %** | the two binding pipes |
| compute (SM) throughput / tensor | 48.97 % / **21.3 %** | |
| L2 hit / `dram__bytes` | 96.95 % / 36.19 GB/s | not a DRAM kernel |

**The instruction stream decomposes to 53 % fold and 3 % MMA.** Per block-stage (64 x 64 tile, 4 warps,
128 threads, one 32-deep block): fold 32 x (i2f + 2 fmul + fadd) = 512 warp-instructions, MMA 32,
fragment LDS 64, staging 8 STS + 2 LDG a thread. Over the launch: fold FP32 **1,258.3e6 (39.9 %)**,
fold i2f 419.4e6 (13.3 %), LDS 210e6 (6.7 %), addresses and control ~880e6, MMA **104.9e6 (3.3 %)**.

At perfect issue (4 warp-inst a clock a SM, 36 SMs, 2.945 GHz) that stream is **7.43 ms**; the kernel
runs 18.57. So the kernel is **2.5x off its own instruction floor, and the floor itself is 53 % fold**:
a Q8_1 GEMM applies one scaled term per 32 contracted elements per output, which is 4 scalar ops per
32 MAC, i.e. **16 fold instructions for every MMA**. The tensor pipe at 21.3 % and `nomma` (§2) both
say the same thing from opposite sides.

### 2. What the time is, term by term (ablations, `tools/bench/gemv_mma32_pipe.cu`, pre-batch body)

`ship` = 26.846 ms (the recorded body; `base` 25.010, the shipped pre-batch kernel). Each arm differs
from `ship` in one term:

| arm | ms | the term it prices |
|---|---:|---|
| `nostage` (stage copy once, not 80 times) | **8.579** | the global -> shared path whole: **18.27 ms = 68 %** |
| `noload` (global reads gone, addresses kept) | 10.168 | the loads and the store chain under them |
| `nostore` (reads kept, the 8 shared stores gone) | 20.543 | the shared stores: 23 % |
| `nofold` (the fold cut to cvt+add) | 24.689 | the fold's two multiplies: **8 %** |
| `nomma` (MMA replaced by an XOR that consumes both fragments) | 26.491 | **the tensor pipe: 1.5 %** |
| `hoist` (scales in registers) | 26.674 | 0.6 % |

The batched scale fetch (`dd25229`) is what turned the 26.8 ms body into 18.6: it removed **two
uncoalesced 4 B scale reads a warp a stage**, and those dragged 16 sectors each. That was a
*request-count* fix, and it is the clue §3 follows.

### 3. The tile's bytes are not the term — measured, four shapes, byte-identical

`tools/bench/gemv_mma32_tile.cu` (new): the shipped tile generalised to any token/output tile, with
staging, the per-32-block fold, the int32 per-block accumulator and the epilogue held fixed. At
16,384 tokens, 20 iterations, locked, `ship` reproduced at 18.703:

| arm | tile | required traffic | blocks/SM | warps | ms | vs its own control |
|---|---|---|---:|---:|---:|---:|
| `ship` | 64x64 | 15.10 GB | 7 | 28 | **18.703** | — |
| `t64r64` (control copy) | 64x64 | 15.10 | 6 | 24 | 19.950 | — |
| `t128r64` | 128x64 | **11.32 (−25 %)** | 3 | 24 | 19.621 | **−1.6 %** |
| `t64r128` | 64x128 | **11.32 (−25 %)** | 3 | 24 | 18.719 | **+6.2 %** |
| `t128r128` | 128x128 | **7.55 (−50 %)** | 1 | 16 | 22.443 | +12.5 % |
| `t256r64` | 256x64 | 9.44 (−37 %) | 1 | 16 | 27.100 | +35.8 % |
| `sts128` (stride 48, one STS.128 an operand) | 64x64 | 15.10 | 7 | 28 | 19.628 | −1.6 % (spills) |
| `foldfma` (3-op fold, `__fmul_rn(first,a)` only) | 64x64 | 15.10 | 7 | 28 | 19.842 | −0.5 % |
| `noi2f` (`__int_as_float`, no conversion) | 64x64 | 15.10 | 7 | 28 | 19.779 | −0.9 % |

**−25 % of the required bytes buys 1.6 % at constant warps; −50 % costs 12 %.** The kernel's own
1.003x-of-its-byte-floor reading was true and irrelevant: the floor is a property of the tile, and
lowering it does not lower the time. The fold's fourth operation and the int -> float conversion are
0.5 % and 0.9 % — they are instruction *count*, and they overlap. What is monotone in the table is
**occupancy**: 28 warps 18.70, 24 warps 19.95, 16 warps 22.44 with half the traffic.

So the limiter, named: **L1/TEX wavefronts at 72 % and instruction issue at 40 %**, fed by a stage
round trip that is synchronous by construction (8 STS + 2 LDG, then a barrier, then a barrier).
Occupancy cannot rise on this tile — the accumulators are 32 f32 + 32 int32 = 64 of the 72 registers
— and every route that trades occupancy for bytes loses (§3's last three rows, and the recorded
`cp.async` prefetch at +1 % / +22 %).

### 4. The winner was not in the kernel: one activation plane quantised 51 times a layer-slice

`projectQHeads` splits the checkpoint's interleaved `q_proj` into **two launches a head** (24 heads,
head_dim 256, hidden 2,560), and each launch went through `launchQ8F32xStaged`, which quantises the
whole `[tokens][2,560]` activation plane before its tile reads it. **All 51 launches of a layer-slice
read the same rows with the same `k`** (48 head blocks + k + v at k = 2,560, o at k = 6,144), so 50 of
the 51 conversions computed a buffer that was overwritten before it was read: **401.66 ms of a
994.24 ms family, 3.4 % of the device sum, was one 42 MB f32 -> int8 conversion repeated 50 times.**

Shipped behind `INFERNO_Q8_HEAD_PLANE=1` (default **off**; the shipped path byte-for-byte unchanged):
`projectQHeads` quantises once and runs the head loop against that plane, `projectQ8BlockPlane` being
`launchQ8F32x`'s staged arm argument for argument with only the quantise the caller's. The plane's
lifetime stays the stage contract's — written immediately before the launches that read it, on the
same stream — because it is one function (`4f69de5`).

| | control | arm | delta |
|---|---:|---:|---:|
| wall (6 samples, 12 warm-ups, locked) | 6,293.8 | **6,097.499** (p10 6,095.910 / p90 6,117.728) | **−3.12 %** |
| device sum, 4 ranks | 11,796.83 | **11,397.26** | −399.6 |
| QSA projections, Σ | 994.24 | **603.06** | **−39.3 %** |
| `gemv_q8_quantize_rows_f32` | 2,448 launches / 401.66 | **192 / 41.52** | −360.1 |
| `gemv_q8_rows_mma32_batched_f32x` | 2,448 / 483.13 | 2,448 / **451.06** | −6.6 % |
| QSA per card-layer, against their 9.25 | 20.71 = **2.24×** | 12.56 = **1.36×** | |
| **gate** | `ROW-DIGEST 9e23cdefc73f3b2f` | **`9e23cdefc73f3b2f`**, 3 runs each | byte-identical |

The tile launches gained 6.6 % for free, because the quantiser no longer stands in front of each one
evicting the plane's sectors. `tools/lane-gate.sh` passed (`5615d2b8a42c59f4` in the older notes
predates the indexer tensor-pipe default; the gate that holds here is same-tree control vs arm).

### 5. Why 9.25 ms a layer is still not reachable, in one number

The remaining 1.36× is the tile's instruction pressure and nothing else has moved: at 46 TF isolated
the kernel is already at **83 % of the 55.73 TF bf16 rung** (and 21 % of the 219.37 TF int8 K-32
rung it issues), its bytes are at 1.003x of what its tile requires, its tensor pipe is at 21 %, and
its own instruction floor is **7.43 ms of a 18.57 ms launch with 53 % of that stream being the
per-32-block scale fold**. Getting to 9.25 ms/layer is ~92 TF at this shape, i.e. **2.0x fewer
issued instructions an output than a Q8_1 fold allows** — a different rung (fp4 dense weights are
closed: **+0.0326 KLD** against a 0.00078 room, `f494ffd`) or a fold-free weight format (per-row or
per-tensor scales, which is a quantisation decision, not a kernel one). Neither is this lane's.

The cheaper remaining item in the same class as §4, unpriced beyond its launch count: the GDN's
`gemv_q8_quantize_rows_bf16` is 432 launches / 92.80 ms and **three of them a layer-slice share the
same `k = 2,560` activation** (qkv, z, k), and the shared expert's `gemv_q8_quantize_rows_f32` is
1,152 launches / 61.06 ms at 6 a layer-slice. That is ~1.3x on a further ~150 ms of Σ, and it is the
same hoist.

### Provenance

| arm | command | result |
|---|---|---|
| control | `INFERNO_MICRO_BATCH=4096 INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=90 tools/longwall.sh proj-base` | 6,293.8 ms, `/tmp/longwall-proj-base.log` |
| arm | same + `INFERNO_Q8_HEAD_PLANE=1` | **6,097.499 ms**, `/tmp/longwall-proj-headplane.log` |
| counters | `ncu --kernel-name regex:gemv_q8_rows_mma32_batched --launch-count 1 --section SpeedOfLight,WarpStateStats,SchedulerStats,Occupancy,MemoryWorkloadAnalysis,InstructionStats ./gemv_mma32_pipe batch 1` | 3.152e9 inst, 0.40 issue, MIO 34 % |
| ablations | `./gemv_mma32_pipe <arm> 20` for 9 arms | table §2 |
| tiles | `tools/bench/gemv_mma32_tile.cu --tokens 16384 --iterations 20` | table §3 |
| digest | `cargo test --release --test real_determinism -- --nocapture`, `INFERNO_SHARD_LOAD=1 INFERNO_MICRO_BATCH=4096`, flag off and on, 3 runs each | `9e23cdefc73f3b2f` both |
| gate | `tools/lane-gate.sh` under the lock | passed |
| reservations | load 0.8–2.0, `buff/cache` 60.5 GB, whole box locked for every arm | co-tenant seen: `core/src/kernels/attention.cu` was modified by another lane at 06:23, **after** this lane's wall arms and its binary build; the digest arms at 06:23–06:33 both ran the same rebuilt binary |

## The GDN projections, 2026-12-15: instruction pressure again (MIO 34 %, issue 40 %, tensor 21 %), the `q8HeadPlane` class is real here but worth **1.0 %**, and the tile is at its optimum at the production token count

Lane: the GDN projections, **1,611.60 ms of Σ and 33.6 ms a card-layer** the largest
remaining region in the tree. Control tree: the shipped default, wall **6,097.499 ms**, KLD 0.05491
(`257d671`). **No engine change was made**: the one defect of the `q8HeadPlane` class this region has
prices at **1.0 % of the region / 0.06 % of the wall** and a byte-identical wall arm could not have
resolved it (the shipped wall's own p10–p90 spread is 22 ms), so it is reported, not built
(rule 14: the result could not be wrong). Everything below is measured on this box under the lock.

### 0. The target reproduces, and the token count is 4,096

`tools/bench/gemv_gdn_projections.cu` (new) launches the **shipped** kernels —
`gemv_q8_rows_mma32_batched` (BF16 out) and `gemv_q8_quantize_rows_bf16` — at the checkpoint's
three projection shapes and the 4,096-token micro-batch the forward runs them at
(`conv_dim` 10,240, `value_dim` 6,144, hidden 2,560), 3 warm-ups + 20 iterations each:

| launch | n | k | quantise ms | tile ms | TFLOP/s | % of 219.37 |
|---|---:|---:|---:|---:|---:|---:|
| `in_proj_qkv` | 10,240 | 2,560 | 0.109 | **4.631** | 46.38 | 21.1 |
| `in_proj_z` | 6,144 | 2,560 | 0.110 | **2.646** | 48.70 | 22.2 |
| `out_proj` | 2,560 | 6,144 | 0.357 | **2.551** | 50.50 | 23.0 |
| **layer-slice** | | | 0.576 | **9.828** | **48.07** | 21.9 |
| **forward (144 layer-slices, 432 tile launches)** | | | **83.0** | **1,415.2** | | |

**Against the engine's own attribution: tile 1,417.86 recorded vs 1,415.2 here (−0.19 %, rule 16),
quantiser 92.80 vs 83.0 (the bench's quantiser is 12 % cheaper at the same shape — clock, not
shape).** The projection half of the family is 1,415.2 + 83.0 + 55.4 (`gemv_bf16_rows_tiled`, the
48-wide `b`/`a`) + 45.6 (`moe_convert_f32_rows` + `model_cast_f32_bf16`) = **1,599**, against the
recorded 1,611.60. So the region is understood launch for launch, and 432 launches of 3,282 µs
average is three shapes at 4,096 tokens, not one shape at 16,384.

### 1. The roofline, from the kernel's own counters at the GDN qkv shape

`ncu --kernel-name regex:gemv_q8_rows_mma32_batched --launch-count 1`, one launch, grid 160x64,
128 threads, 4,096 tokens. (The harness header that says `ncu` is unavailable predates
`RmProfilingAdminOnly: 0`; it works.)

| counter | value | reading |
|---|---:|---|
| executed instructions | **788,070,400** | exactly ¼ of the QSA shape's 3.152e9 at ¼ the tokens |
| issue (issued / 144 schedulers / cycles) | **0.395** | 40 %; eligible warps 1.2 of 12 |
| pipe split: FMA / ALU / LSU / tensor | **346.8 / 209.9 / 120.6 / 26.2 e6** | 44.0 / 26.6 / 15.3 / **3.3 %** |
| fold + convert | **451.7e6 = 57.3 %** | FMA 346.8 (2 mul + add a block a output) + I2F 104.9 |
| `l1tex__throughput` / `lts__throughput` | **71.21 % / 69.54 %** | the two busy pipes |
| compute (SM) / tensor pipe | 48.32 % / **21.08 %** | |
| L2 sectors / DRAM | 128.5e6 (4.11 GB) / **8.24 %, 40.3 GB/s** | not a DRAM kernel |
| occupancy | **27.77 warps of 48** (58.3 %), 7 blocks/SM | register-capped (72 regs, 64 of them accumulators) |
| own instruction floor | **2.07 ms** (788.07e6 / 144 / 2.64 GHz) | against 4.63 measured = **2.24× off** |

Stalls, per issued instruction (17.53 cycles between issues):

| stall | cycles | share |
|---|---:|---:|
| **MIO throttle** (shared-memory / special-op queue full) | **5.96** | **34.0 %** |
| long scoreboard (global load latency) | 3.11 | 17.7 % |
| **barrier** (`__syncthreads` once a stage, 80 stages) | 2.31 | 13.2 % |
| not selected | 2.05 | 11.7 % |
| short scoreboard (fragment `LDS`) | 1.14 | 6.5 % |
| selected / wait / math pipe / lg throttle | 1.00 / 0.97 / 0.33 / 0.15 | 14 % |

Shared wavefronts: 147.8e6 `LDS` (52.6e6 bank-conflicted) and 63.3e6 `STS` (33.8e6 conflicted) out of
82.3e6 + 29.5e6 shared instructions, on an LSU pipe that issues 120.6e6 in total — **this kernel's
shared traffic costs 1.75 wavefronts an LSU instruction** because of those conflicts, and that is
what fills the MIO queue.

**The limiter, named: the stage round trip's synchronous shared-memory machinery at 28-of-48 warps.**
MIO throttle + barrier + short scoreboard is **53.5 %** of the inter-issue gap; the tensor pipe is
21 % and the MMA 3.3 % of the stream, so no datatype argument reaches this kernel (the ledger's
`f494ffd` already closed fp4 dense at +0.0326 KLD). The fold's 57 % of the stream matters not
because those instructions take 57 % of the time — the predecessor's ablations price two of its four
ops at 8 % (`nofold`) and the whole tensor pipe at 1.5 % (`nomma`) — but because it is why 64 of the
72 registers are accumulators, which is why occupancy is 28 warps and not 40.

### 2. The tile is at its optimum at the production token count — the 16k table does not transfer

`tools/bench/gemv_mma32_tile.cu --tokens 4096`, same shape, 20 iterations. The tile table in §3 of
the previous section was measured at 16,384 tokens, where `t64r128` was worth **+6.2 %**; at 4,096 —
the token count the engine actually launches — **every arm is worse than the shipped tile**:

| arm | traffic | blocks/SM | ms | vs ship |
|---|---|---:|---:|---:|
| `ship` | 3.77 GB | 7 (28 warps) | **4.659** | — |
| `t64r64` (control copy) | 3.77 | 6 (24) | 4.950 | +6.2 % |
| `t64r128` | 2.83 (−25 %) | 3 (24) | 4.669 | **+0.2 %** |
| `t128r64` | 2.83 (−25 %) | 3 (24) | 4.840 | +3.9 % |
| `t128r128` | 1.89 (−50 %) | 1 (16) | 5.628 | +20.8 % |
| `t256r64` | 2.36 (−37 %) | 1 (16) | 6.802 | +46.0 % |
| `sts128` (one `STS.128` an operand) | 3.77 | 7 | 4.882 | +4.8 %, spills |
| `foldfma` / `noi2f` (3-op fold / no convert) | 3.77 | 7 | 4.906 / 4.911 | +5.3 % / +5.4 % |

The copy arm's own +6.2 % against `ship` is this harness's control noise, so read every row as
"inside the band or worse". **The best traffic arm buys nothing at 4,096 tokens, and the fold's form
is not the term.** Rule 37 holds throughout: every arm that halves traffic halves occupancy, and
loses by more than it saves.

### 3. The `q8HeadPlane` class: present, byte-identical, and worth **1.0 %**

The GDN analogue is real. The block quantises `stream_bf16` (`k = 2,560`) once for `in_proj_qkv` and
again, unchanged, for `in_proj_z` — the same rows, the same `k` — while `out_proj` reads a different
plane (`gdn_normed`, `k = 6,144`) and keeps its own. `share` in the new harness is exactly that
hoist and nothing else:

| | quantiser launches a layer-slice | quantise ms | region Σ (tile + quantise) |
|---|---:|---:|---:|
| `ship` (one quantise a launch) | 3 | 0.576 | 1,559.9 ms / 10.833 a layer-slice |
| `share` (one for qkv + z) | 2 | 0.467 | 1,544.2 ms / 10.687 a layer-slice |
| **delta** | **−144 launches a forward** | **−0.109 a layer-slice = −15.7 ms of Σ** | **−1.0 % of the region** |

Byte gate: `ship` and `share` dump the same 77,594,624 bf16 words, `cmp` clean,
`md5 a5da58caee6052514aae96fb12115030` both. **Not built.** At 1.0 % of the region it is 0.06 % of
the wall — 4 ms of a rank's device — which is inside the shipped wall's 22 ms p10–p90 spread, so no
wall arm could have distinguished it and no number could have been quoted (rule 14). It is the one
change here that costs nothing and risks nothing; it needs a wall arm only as part of a batch of
savings large enough to leave the noise.

Two more of the same *class* — launch-count redundancy, not arithmetic — for the record:
`gemv_bf16_rows_tiled` is 288 launches × 192 µs = **55.36 ms (3.4 %)** for 2.0 GFLOP a layer-slice at
**5.2 TFLOP/s**, i.e. pure small-shape cost for the 48-wide `b`/`a` pair; they read the same plane
and could be one launch if the two weights were concatenated at load (a weight-layout change, ~27 ms,
1.7 %). And the region is **1,728 launches a forward — 5.7 % of all 30,297** — of which 864 are
quantiser/convert launches around 432 tiles.

### 4. What a ≥1.5× would have to be, and its price

The only structure that removes a term rather than tuning one is a **fold-free accumulation**: a
per-output-row weight scale and a per-token activation scale let the int32 accumulator run the whole
`k` (2,560 × 127² = 4.1e7, exactly representable) and fold **once** an output instead of 80 times.
That deletes the fold's 57 % of the instruction stream *and* the 32 int32 block-sum registers, which
is 72 → 40 registers and 7 blocks/SM → the shared-memory cap of 10 (40 warps of 48).

Priced from this lane's own numbers, and it does not reach the bar:

- the arithmetic side, **~1.15×**: 8 % for two of the fold's four ops (`nofold`), 5.3 % for the fold's
  form at 4,096 tokens (this section's `foldfma`), and the stream is 57 % fold — instruction count in
  this kernel converts at a fraction of its share, which is the whole lesson of the QSA lane.
- the occupancy side, **~1.10×**: the tile table's occupancy curve is the one monotone column
  (28 warps 4.659, 24 warps 4.950 = +6.2 %, 16 warps 5.628 = +20.8 %), read upwards.
- **together ≈ 1.25–1.35× on the tile**, i.e. 1,415 → ~1,080 ms of Σ and the region to ~1,270 ms,
  against a competitor whose *entire* GDN family (proj + scan + conv + gate) is 417 ms a stage =
  **34.75 ms a card-layer — what our projections alone cost (33.6)**.

And it is not a kernel change: per-row weight scales are a coarser quantisation than the per-32 blocks
we ship, so it needs the offline dense requant, a new weight format in the loader, the kernel, and a
KLD arm against 0.05491 with 0.00078 of margin. **Recommendation: do not spend the margin on a
1.3× that our own ablations bound; if the projections are to be replaced rather than tuned, that is a
quantisation decision for the operator, and the number to beat is 34.75 ms a card-layer for the whole
family.**

### Provenance

| arm | command | result |
|---|---|---|
| control reproduction | `tools/gpu-lock.sh ./tools/bench/gemv_gdn_projections ship 20` | 1,415.2 ms of tile / 83.0 quantise; 10.833 ms a layer-slice |
| the hoist | `... share 20` | 1,544.2 ms of region, −1.0 %, byte-identical |
| byte gate | `... ship 1 --dump` / `... share 1 --dump` + `cmp` | `md5 a5da58caee6052514aae96fb12115030` both |
| counters | `ncu --kernel-name regex:gemv_q8_rows_mma32_batched --launch-count 1 --section SpeedOfLight,WarpStateStats,Occupancy,InstructionStats,MemoryWorkloadAnalysis` + pipe/stall metric runs | tables §1 |
| tile at production tokens | `./tools/bench/gemv_mma32_tile all --tokens 4096 --iterations 20` | table §2 |
| clocks/state | SM 2.64 GHz, DRAM 15.29 GHz, load 0.75–0.85, `buff/cache` 55 GB, box whole-locked for every arm, no co-tenant | |
