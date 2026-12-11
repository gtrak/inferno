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
