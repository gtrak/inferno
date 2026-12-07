# Night round 2 — what happened, morning of 2026-12-07

Read this first; the transcript is 6 hours long.

## The wall, measured on the shipped-config path

| tree | ms / 4,096-token chunk | ms/token | t/s | delta |
|---|---:|---:|---:|---:|
| start of night (`bc6b874`) | 46,357.701 | 11.318 | 88.36 | — |
| **+ hyper-connection GEMM (committed `477a382`)** | **42,364.104** | **10.343** | **96.69** | **−8.61 %** |
| + int8 dense tensor-core arm (committed `94c3370`) | 36,215.460 | 8.842 | 113.10 | −21.88 % |
| + gdn_prefill 3.10× (committed `c517dd1`) | 34,004.760 | 8.302 | 120.45 | −26.64 % |
| **+ dequant expert tile (committed `8b18eb1`)** | **12,588.611** | **3.073** | **325.00** | **−72.84 %** |
| + PLE/indexer M-tiling (committed `05d153b`) | 11,914.788 | 2.909 | 344.00 | −74.30 % |
| **+ staged dense Q8_1 plane (committed `66b5210`)** | **10,412.365** | **2.542** | **393.00** | **−77.54 %** |

All three are `perfbench --scenario forward --context 4096 --samples 6 --warmup 12`,
`INFERNO_CHUNK_TOKENS=4096`, ids `925e9008f57ca325`, one box, p10/p90 inside ±0.03 %.
The +55 ms I measured with the dense arm *off* on the same tree is this instrument's noise floor.

## What landed

`477a382` — **hyper connections are a real GEMM.** `mix_down`/`mix_up` as m16n8k16 with a
hi/lo bf16 split on both f32 operands (one bf16 round costs 1.4e-3 against a 1e-5 gate; the split
measures 5.124e-7, 12× inside), four n-tiles per warp, register prefetch in place of double
buffering because the double-buffered shared form needs 123,172 B against this device's 99 KiB.
5,058 → 1,156 ms a chunk (4.38×). Carried two fixes it found on the way: `hg_tile_k` 128 straddled
`hc_lowrank` 320 and summed 64 columns past the end of the mix row, and the tensor-core form's
8.5e-7 drift flips a sub-noise top-1 in `real_decode`'s chunk-vs-step invariance at 16 tokens, so
the dispatch prefers it only from two token tiles up.

## Measured, verified, and waiting on a decision or a gate

1. **LANDED (`94c3370`) — int8 dense tensor-core arm, default on.** Wall 42,364.1 → **36,215.5 ms**
   (96.69 → **113.10 t/s**), 6.0–7.2× the FFMA tile. KLD **0.05507 against the 0.05568 bar —
   0.00061 inside**, top-1 92.21 % vs 92.26 %, ln(PPL/base) 0.00433 vs their 0.00491. The `Q8_1`
   activation operand costs 0.0005 of KLD and buys 14.5 % of the wall; the FFMA tile (0.05457,
   bit-identical) stays selectable with `INFERNO_DENSE_INT8_MMA=0`.
2. **A live correctness bug in the shipped int8 expert prefill tile**, found by an oracle gate:
   `expert_int8_mma.cu` stored at tile-local rows into an unoffset `out` while `grid.x = rowTiles(rows)`,
   so `expert_int8_mma_gate_up` was correct only for `rows <= 64` — and the `INFERNO_INT8_PREFILL=1`
   arm runs it at ~80–4,096 rows per expert. Fixed (row origin in the store **and** the shared-tile
   load). Widest-slot gate: **old kernel 204,800 of 204,800 gate/up words wrong; fixed 0 of 204,800
   and 0 of 409,600.** Every existing gate was green because `qualitygate` scores 66-token chunks
   (1–2 rows per expert) and the bench compared only the first two slots.
3. **The int8 prefill arm (2.19×) is a bar decision that is yours, not mine.** At the arm's best
   achievable grid it measures **KLD 0.05577 against basalt's 0.05568** — 0.00009 outside — with
   top-1 **92.26 % vs 92.26 % (exact tie)** and ln(PPL/base) **0.00467 vs their 0.00491 (better)**.
   It cannot be improved further: one activation scale per 16-element MMA k-step is the floor,
   because `m8n8k16` sums all 16 products into one int32 accumulator and a per-8 scale is
   inexpressible. So the ladder is 0.05604 (block 32) → 0.05577 (block 16) → **end**.
   **I did not flip it.** Bar missed is bar missed, and `regime-change.md` says this trade is yours.
   It is one `git apply /tmp/laneA-flip.patch` plus a rebuild away; the exception is written into
   the docstring as a deliberate one.
4. **LANDED (`c517dd1`) — gdn_prefill 90.78 → 29.31 ms a launch (3.10×)**, oracle 3.221e-3 against
   a 4e-3 gate, final state 5.5e-7. Wall 36,215.5 → **34,004.8 ms** (113.10 → **120.45 t/s**).
5. **Grouped expert launch: kernel + call site + switch written** (`/tmp/laneB-grouped-callsite.patch`),
   launches per layer `N` → `3·ceil(N/10)` (10× by construction, `capacity = 10`). **No wall**; its
   web estimate was ~2.25 s a chunk and lane B itself flags that the recorded 326 launches/layer
   cannot be reconciled with 40,960 pairs, so the number needs a histogram first.

### Closed tonight with a "cannot", not a "did not"

- **The MoE epilogue's 4,208 launches are structural.** Hoisting `moe_scatter_rows`
  (1,050 → 48 launches) is *not* possible: `moe_down_out` is a **per-batch reused**
  buffer (`groupedRows` = one batch's padded bound), and the down matmul and the
  scatter both pass it with no row offset, so each batch's product lands at rows
  `[0, rows)` and is consumed before the next batch overwrites it. A single
  post-loop launch would scatter only the last batch — the extent assert
  (`moe.zig:1388`) was the smaller half of the problem. 2.9 % of device, and
  unreachable by that route.
- **A persistent MoE kernel** buys ~0.5 µs/token (one launch a layer against a
  4.1 µs/block regime) — two orders below the 546 µs/token fill problem. Not built.
- **The int8 `Q8_1` expert arm** cannot meet the bar at any grid: `m8n8k16` sums 16
  products into one int32 accumulator, so a per-8 scale is inexpressible.


## The structural measurement (2026-12-07, for later — single-card first)

Per-card utilisation sampled at 200 ms across a full 6-sample wall at chunk 4,096,
`main` = `c013f0d`, 394 t/s:

| card | SM util mean | max | samples > 5 % | mean power |
|---|---:|---:|---:|---:|
| **0** | **63.5 %** | 100 % | 642 / 842 | 55 W |
| 1 | 1.3 % | 100 % | 55 / 842 | 6 W |
| 2 | 0.7 % | 70 % | 54 / 842 | 14 W |
| 3 | 1.0 % | 98 % | 54 / 842 | 16 W |

**Compute is single-card.** All four cards hold ~16.5 GiB of sharded weights, but
cards 1-3 are idle apart from fetch bursts. So **394 t/s IS the single-card
number**, and the three idle cards are a ~4x structural lever that is deliberately
*after* single-card parity.

Two consequences worth remembering:

1. **Per card, we are not 6x behind basalt — we are 1.45x.** Basalt's pp16k 2,298 t/s
   over 4 devices is **574 t/s/card** (and 3,882 over 232k is 970/card). We are at
   **394, i.e. 69 % of basalt's per-card rate**, on one card.
2. **Card 0's SM util is 63.5 %, not 95 %+.** A single-card wall of 2.541 ms/token
   with the only compute device at 63.5 % means ~1.5x is available from latency and
   dispatch bubbles *before* any kernel reaches its tile ceiling.

So the path is: single card to >= 574 t/s (the near-term list lands ~580), then
expert-parallel across the three idle cards for the structural win.

### The single-card ladder, with the ceiling computed from measured rates
Expert work is **3.78 GFLOP/token**. At the rates measured on this card:

| expert arithmetic | expert-only floor | + 0.30 ms/token non-expert | + 0.15 ms/token |
|---|---:|---:|---:|
| bf16 tile, 18.1 TFLOP/s (measured) | 209 µs/token (4,788 t/s) | **1,965 t/s** | 2,787 t/s |
| int8/FP4 priced, 48.33 | 78 µs/token (12,786 t/s) | 2,633 t/s | 4,180 t/s |

**2,000 t/s is a single-card target, not a four-card one** — it is the bf16 tile at
its measured rate plus 0.30 ms/token of everything else. Card 0 currently runs at
**63.5 % SM util**, so ~1.5x of it is idle bubbles, before any kernel improves.

Rungs, each gated on a measured wall with an empty environment: **394** (now) ->
**574** (basalt per card) -> **1,000** -> **1,500** -> **2,000**. Everything on this
ladder is bought once and paid four times when the idle cards are put to work.

## What I would do next, in order

1. **Flip the dense arm** if its KLD arm lands at or under 0.05568 — it is 14.5 % of the wall and
   the only thing between it and default is one measurement. If it lands outside, the same
   cost/benefit question as (3) applies to it, and it is again yours.
2. **Wall gdn** (patch ready, 3.10× on a 3.4 s family) and commit it.
3. **Finish the grouped launch's oracle + histogram**, then wall it.
4. **Decide (3).** 0.00009 outside with a top-1 tie and better PPL is a judgement about tolerance,
   not data — `regime-change.md` says so in as many words. One command flips it.

## Instrument notes worth keeping

- The box is **four RTX 5060 Tis** and the engine shards across all four; `CUDA_VISIBLE_DEVICES`
  restriction is refused ("an index was past the end"), so **one engine process at a time, ever**.
- `perfbench` voids a run when the host fingerprint moves — two walls died to `load_average.five`
  changing, once because of my own parallel builds. **No builds, tests or benches while a wall runs.**
- `INFERNO_GPU_WAIT` must not leak into a gated command: I-102 refuses unknown `INFERNO_*`, and it
  failed a gate run of mine twice before I wrapped it as `gpu-lock.sh bash -c "unset INFERNO_GPU_WAIT; …"`.
- `real_logits` fails on this box **on unmodified main** (`the head read the wrong number of bytes`,
  1,072,742,400 against 1,907,097,600). Pre-existing, reproduced on a clean `bc6b874` tree.
