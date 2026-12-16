# Quality budget 2026-12-16: the KLD ledger, and the GDN fold-free's +0.00895 is not buyable

Slot-19 at `c1d1896` (shipped default: wall **3,813.750 ms = 4,296 t/s**, digest
`0fbd2d6b82aea526`, KLD T=512 100 chunks **0.05425**, T=66 100 chunks **0.05482** —
measured 21:20 on the same tree, top-1 92.17 %, ln(PPL/base) 0.00491, PPL 3.2894 equal to
basalt's own 3.2894; bar = basalt's served DQ8 pack **0.05568** against the same BF16
base).

Question: the GDN fold-free projections are 1.268× on the tile (4.730 → 3.728 ms) but cost
**+0.00895 KLD** (100 chunks, T=512). Can any other component's precision knob buy 0.009
back at a wall price below the fold-free's ≈110 ms gain — or not?

**Verdict: no, and not at any wall price this checkpoint/engine offers.**

- Every measured quality-positive knob in the tree totals **~0.0005 KLD at +600…1,100 ms**
  (expert bf16 −0.00028 at +823 ms; the hyper two-term remainder ~−0.0002…−0.0003 at
  ~+300 ms). That is **18× short of +0.00895** and costs 5–10× the fold-free's ≈110 ms.
- Every kernel-arithmetic trade on the board is either already on its better side (fused
  hyper read −0.00080 *and* −44 ms; GDN blocked solve −0.00054 and −81 ms at T=512, T=66
  neutral; router bf16 −0.00042 *and* −99 ms) or measures **ΔKLD 0.00000** (dense int8
  MMA — probe exact; dense HMMA; indexer tensor; GDN FFMA probe −0.00087, inside probe
  variance and 1.8× slower).
- The format axis has one move that could in principle buy a few thousandths: **BF16 dense
  weights** instead of the shipped Q8_0-per-32 dense. The probe measured it today: it loads
  (+3.10 GB arena, expert pool 3,129 → 2,009 slabs, load 59 → 13 s) and reads **+0.00022
  KLD at the 4-chunk probe** — decisively ≤~0.001–0.002 (basalt's own paired DQ8 arm:
  −0.0014 [−0.0025, −0.0003]), not 0.009 — while costing 36 % of the expert pool's
  residency and 2× dense bytes, not saving the ≈110 ms.
- The **~0.054 baseline is not our arithmetic**. Measured today with `qualitygate --self`,
  the base file scored against itself reads **KLD mean 0.020170** (llama.cpp clips stored
  log-probs at −16; every KLD on this base, basalt's 0.05568 included, carries that floor).
  That leaves ~0.034 of model-side divergence (T=512 0.05425 − 0.02017 = 0.03408; T=66
  0.05482 − 0.02017 = 0.03465), of which the whole measured arithmetic axis is ~0.001–0.002;
  the rest is **the checkpoint's own weight quantisation** — NVFP4 experts (67.95 GB), Q8_0
  dense (4.05 GB codes+scales), FP8 per-tensor PLE table (51.2 GB), all shared with
  basalt's served DQ8 pack. Our model-side divergence is already 0.00143 (T=512) / 0.00086
  (T=66) *smaller* than basalt's (0.03408/0.03465 vs 0.03551).
- The fold-free loss is a **weight-scale granularity** loss (per-32 block → per-row), not an
  activation loss: the dense int8 MMA's Q8_1 activation quantisation measures Δ 0.00000 vs
  the FFMA tile (probe exact: 0.07327 = 0.07327). Coarsening the GDN weights' scale by
  k/32 = 80–192× costs ~4× what the whole engine's arithmetic axis holds. Nothing else in the
  model has 0.009 to give back. (Also found today: the merged fold-free flag is **broken on
  HEAD** — probe KLD 10.68 — because `a8f2abc`'s QSA `q_proj` head-group kernel has no
  fold-free branch; the recorded +0.00895 is from `c9aac4e`.)

---

## 1. The ledger — axis (a): quantization / format, per component, ours vs basalt DQ8

Basalt's served pack is `NVFP4-DQ8` (`/home/gary/opt/basalt/models/PACK-COMPARISON.md`);
the basalt-side formats and kernel arithmetic are slot-20's extraction,
`.agents/tasks/basalt-quality-attributions-2026-12-16.md` (source read at basalt HEAD
`009e501a`). **No alternative bytes exist on disk for experts or PLE** (the only checkpoint
under `~/models/` is `qwen38-flash-next-nvfp4`), so those rows are irreducible for us.

| component | our shipped format | basalt DQ8 | our ΔKLD (100 ch, T=512) | wall price of changing |
|---|---|---|---:|---|
| routed experts — weights | NVFP4 U8 pairs + UE4M3 per-16 (checkpoint) | **bit-for-bit the same NVFP4** codes/scales from the same checkpoint | **shared, irreducible** (~the bulk of the remaining 0.034 above the floor) | no alternative source |
| routed experts — activation | fp4 two-term (`fp4x2`) | Q8_0/int8 per-32 | **+0.00028 vs bf16 dequant-HMMA** (0.05522 → 0.05494); single-term fp4 = 0.09125 (dead); fp4x2 vs bf16 was +0.00017 in the earlier arm | `EXPERT_MMA=bf16`: **+823 ms** |
| dense weights | Q8_0 int8, one fp32 scale per 32 contracted (3.60 G whitelist params → 4.05 GB codes+scales) | Q8_0, once from BF16 (ggml reference rounding) | control; **BF16 dense is −0.0014 [−0.0025, −0.0003] better** (basalt's own paired DQ8 ablation, slot-20); E4M3-per-row is **+0.0136** (ours, 0.06815 vs 0.05457); dense+PLE NVFP4 is **+0.0326** (FP4Local 0.08825) | BF16 dense: probe below; **+3.15 GB** (7.20 vs 4.05 GB, +0.79 GB/rank) vs 413 KB headroom — does not fit |
| PLE n-gram table | checkpoint F8_E4M3 per-tensor (one `embedding_scale`), 51.2 GB mmap/gather | Q8_0 170 B/row 54.4 GB, requantised once from the checkpoint's F8_E4M3 × BF16 scale | no knob, no alternative table on disk (the table exists only as the checkpoint's FP8 bytes) | — |
| KV cache | **bf16** both K and V (2 B), prefill QK^T bf16 MMA / PV fp16 | **int8 in the gate condition** (codes + fp16 scale/64), fp16 served | no knob; same bytes as fp16; basalt measured int8-vs-fp16 KV **+0.0000 [−0.0010,+0.0010]** (lossless) and int8-vs-fp16 is not a quality gap either way | an fp16/int8 KV path would need state+kernel code; int8 would free bytes, not buy KLD |
| GDN recurrent state | f32 | — (not listed) | reference precision | — |
| norms / residuals | f32 RMSNorm (`1+w`), f32 residual streams; bf16 only at the weight-read boundaries | f32 weights (`1+w`), fp32 sums/output; fp32 streams in decode | not separately priced (no knob); norms are never quantised on either side | — |
| dense GDN projection weights — scale granularity | Q8_0 per-32 (shipped) | Q8_0 | **per-row fold-free: +0.00895** (0.06359 vs 0.05464; probe +0.00777) | fold-free: **−110 ms wall** (1.268× tile) |
| `lm_head` | **Q8_0 int8** (in the dense whitelist; `forwardHeadBand` dispatches `.q8`) | Q8_0 (675 MB, int8 block dot; int8 head activations −0.00009) | inside dense row | same format class |

## 2. The ledger — axis (b): kernel arithmetic choice, ΔKLD and ms

All numbers are 100-chunk runs at the T and tree named in the provenance; "wall" is the
measured arm difference or the bench/Σ4 price where marked.

| knob | shipped setting | ΔKLD of the shipped choice vs the alternative | wall of the shipped choice | verdict |
|---|---|---:|---:|---|
| hyper read | **fused** (`INFERNO_HYPER_READ_FUSED`, default on) | **−0.00080** vs layout (0.05505 → 0.05425, T=512) | **−44.1 ms** (3,857.817 → 3,813.750) | both axes: keep fused |
| hyper two-term | layers **0–5** two-term (default) | 0–11 = −0.00030 vs all-one-term T=512 (0.05494→0.05464); T=66 all-one-term 0.05613 → 0–11 0.05461 → 0–5 0.05495 → full 0.05475 (−0.00138) | full `HYPER_SINGLE=0`: **+383 ms** measured (3,937.128 → 4,320.126); 0–11 ≈ +248–270 ms; 0–5 vs 0–11 = −7.7 ms wall (rank 1 became max; rank 0 −104 ms) | remaining 6–47 buys ≈−0.0002 (T=66) for ≈+300 ms |
| GDN scan | **blocked solve** (default) | **−0.00054** vs tensor (0.05559 → 0.05505, T=512); T=66 0.05495→0.05504 (+0.00009, in noise) | **−80.9 ms** (3,938.672 → 3,857.817); bench 29.811 → 24.552 ms (1.214×) | both axes: keep blocked |
| GDN scan (tensor vs FFMA) | tensor in the mma scan | +0.00001 (0.05490 → 0.05491) | 1.49× on the scan (44.423 → 29.811 ms); FFMA probe today | tensor chosen for speed |
| router | **bf16 HMMA** (default) | **−0.00042** vs f32 FFMA (0.05564 → 0.05522 ctl; earlier 0.05491 → 0.05456) | BF16 router **2.65× faster** (1.609 → 0.607 ms/launch); wall −98.9 ms at the 6,097 ms tree | bf16 better on both; FFMA is worse KLD *and* slower. Basalt runs BF16 weights × fp32 GEMV |
| dense int8 projections (bf16-activation) | **int8 MMA** (default) | **0.00000** vs FFMA tile (same-tree 100-chunk sweep 0.05522 = 0.05522; an older admission-tree arm read 0.05457 FFMA vs 0.05507 MMA, +0.0005, superseded by the same-tree pair) | MMA tile 4.12× the FFMA tile on GDN shapes; reverting to FFMA costs a large wall (recorded +14.5 % of a 1-card forward at ship) | keep MMA; Q8_1 activation is free in KLD. Basalt: int8 activations into GDN/QSA −0.0004 [−0.0014,+0.0006] lossless |
| dense int8 projections (f32-activation) | **staged MMA** | 0.00000 (inline and staged are bit-identical) | staged tile 2.911 → 2.542 ms/token at ship; inline costs wall | keep staged |
| dense bf16-activation HMMA | `INFERNO_DENSE_HMMA` on (default) | **0.00000** in the sweep — and it is **inert on the int8 dense arm** (`denseF32xHmmaEnabled`/HMMA reach only `.fp8` matrices); the sweep's 0 is the expected reading | 4.12× on the E4M3 arm (10.17 vs 41.87 ms on `in_proj_qkv`), not active on int8 | keep; no KLD to buy |
| indexer block scores | **bf16 tensor** (default) | **0.00000** (0.05491 → 0.05491) | 24.4× at 262k, 18.2× at 16k; wall −181.9 ms at 16k | keep tensor |
| `INFERNO_Q8_HEAD_PLANE` / `_STAGED` | on (default) | 0.00000 (bit-identical planes) | head plane −3.12 % of 6,294 ms at ship | speed only |
| GDN projections fold | per-32 block fold (shipped) | fold-free = **+0.00895** (this is the loss to buy back) | fold-free saves ≈−110 ms wall / −306 Σ4 (1.268× tile) | **dead as built** |

**The arithmetic axis in one sum**: the shipped choices sit on the better side of every
measured arithmetic trade; the two *quality-positive* levers left (expert bf16, hyper
two-term on 6–47) are worth ~0.0005 together. The fold-free's own loss (+0.00895) is larger
than every arithmetic effect this project has ever measured on this model, in either
direction, combined.

## 3. Where the ~0.054 baseline lives — the instrument floor is 0.0202

The engine's quality numbers are all measured against `flashnext-bf16-base.kld` (basalt's
BF16 base, 100 chunks × 512 ids, 25,500 scored rows). The bar, basalt's own served
`NVFP4-DQ8` pack, is 0.05568 on that base. Our shipped config reads 0.05425 (T=512) /
0.05482 (T=66) — i.e. 0.00143 / 0.00086 *better* than the same-model competitor, with the
same checkpoint experts and the same dense-activation placement. Condition caveat (slot-20
§4): basalt's 0.05568 is a T=3 decode-path, int8-KV measurement; ours is a prefill T=512 /
T=66, bf16-KV measurement. Their own paired ablations put both condition gaps at ≤0.001
centred on zero (prompt vs decode −0.0000; int8 vs fp16 KV +0.0000), so neither flips the
margin — state the T with every number.

**The single largest attributable term is the instrument itself.** `qualitygate --self`
run on this base today (100 chunks, 25,500 rows) reads **KLD mean 0.020170**, max row
0.0276, same top-1 100.00 %, base PPL 3.2733. It is not a shape error: llama.cpp clips
stored log-probabilities at −16 and leaves the clipped entries at −16, so a peaked row's
Σexp is 1.02042 while the mass the KLD sums (> −16) is 0.99932; the scorer's `lse` is the
surplus and the residual is `lse × mass`. Every KLD on this base carries it — basalt's
0.05568 too — and the binary's own docstring names it the floor. So:

| | KLD T=512 | KLD T=66 | above the 0.02017 floor |
|---|---:|---:|---:|
| **instrument floor** (base vs itself) | 0.020170 | 0.020170 | — |
| **our shipped tree** | **0.05425** | **0.05482** | **0.03408 / 0.03465** |
| **basalt served DQ8** (the bar) | — | **0.05568** | **0.03551** |

What the 0.034 of *model-side* divergence above the floor is made of:

1. **The checkpoint's weight quantisation** — NVFP4 experts (67.95 GB), Q8_0 dense (7.60 GB
   int8 arena), F8_E4M3 per-tensor PLE table (51.2 GB). This is shared with basalt's DQ8
   pack (same experts; same dense Q8_0 class), and the base is plain BF16, so the model's
   own 4-bit expert quantisation is the dominant term. Why it must dominate: every
   *activation/arithmetic* change the engine can make moves the number by ≤0.0008 (table
   above); the one *weight granularity* change we have (per-32 → per-row on GDN only) moves
   it by +0.00895. Basalt's own pack table prices the whole dense+PLE format slide from
   Q8_0 down to 4-bit at **+0.0326** (FP4Local 0.08825) and to ~6-bit at **+0.0067**
   (DQ6_K 0.0624), which puts the shipped Q8_0 dense+PLE's own error at order ≤0.002
   (error variance falls ~4× per bit: 0.0067 between 8 and 6 bits → ~0.0005; 0.0326 to
   4-bit → ~0.002). Either bound is **an order of magnitude under 0.009**.
2. **Our arithmetic choices** — every knob in §2, total |Δ| ≈ 0.001–0.002, already on the
   better side of each axis. The one direct weight-format probe (BF16 dense) is in §4.
3. **No-knob formats** — PLE table (checkpoint F8_E4M3 per-tensor; no other table on
   disk), KV cache bf16 (same 2 B/element as basalt's fp16; no fp16 path exists, and the
   operator has kept KV precision fixed), GDN state f32 (reference precision).

**Basalt's own ceiling closes it.** Slot-20's extraction of their precision docs gives
their **"all roundings off"** arm (BF16 dense, fp32 activations, fp16 KV, exact math) on the
same base and gate recipe: **KLD 0.05308** against their default pack's 0.06213 (Q6_K
dense). On the DQ8 pack the dense choice alone is only **−0.0014 [−0.0025, −0.0003]**
(Q8_0 × BF16 dense), and "the whole remaining kernel-arithmetic + activation + KV + hc8 +
indexer budget is ≲0.003 KLD total, and every individual row is ≤0.001 and inside its CI".
So an engine that got *every* rounding right on this same checkpoint and base would still
read ≈0.0531 — 0.0329 above the 0.02017 instrument floor, which is the NVFP4 experts + PLE
weight quantisation, and only **0.0012 (our T=512) to 0.0020 (our T=66) below our shipped
0.05425 / 0.05482**. There is no 0.009 of implementation error anywhere in either engine to
buy back; the fold-free's +0.00895 is 4.5–7.6× that entire headroom and ~3× basalt's whole
non-dense rounding budget.

The arithmetic that closes the question: the **maximum buyback any perfect engine could
have over the shipped one is the ~0.0012–0.0017 between our 0.05425/0.05482 and 0.05308** —
0.009 needs a weight-format upgrade, and the only one available (dense Q8_0 → BF16) is
bounded ≤0.0014 by basalt's own paired DQ8 ablation, measures +0.00022 at §4's probe, and
loads only by taking 3.10 GB (36 %) from the expert pool — not a saving.

## 4. Probes run today (4 chunks, T=512, current tree, all four cards)

`qualitygate --base … --chunks 4 --kld-t 512` — the fast bisect instrument (not a gate:
4 chunks is 1/25 of the rows and reads higher than the 100-chunk mean; compare probe-to-probe
on this table, and quote the 100-chunk numbers for real claims).

| arm | probe KLD mean | Δ vs ctl probe | probe wall | 100-chunk value (source) |
|---|---:|---:|---:|---|
| ctl (shipped default) | **0.07327** | — | 127 s (load 59 s) | 0.05425 T=512, 0.05482 T=66 |
| dense BF16 (`DENSE_INT8=0 DENSE_FP8=0`) | **0.07349** | **+0.00022** | 56 s (load 13 s) | none; basalt's paired DQ8 arm: **−0.0014 [−0.0025, −0.0003]** |
| fold-free GDN (`DENSE_INT8_FOLDFREE=1`) | **10.67903** | **broken** (top-1 0.10 %, PPL 81k, 1.3–3.9 s/chunk) | 50 s | recorded **+0.00895** on `c9aac4e` (0.06359 vs 0.05464) |
| dense E4M3 (`DENSE_INT8=0`) | **0.09132** | **+0.01805** | 134 s | +0.0136 (0.06815 vs 0.05457, older tree) |
| GDN FFMA scan (`GDN_MMA=ffma`) | **0.07240** | **−0.00087** | 120 s | not previously measured vs blocked |
| dense int8 FFMA (`DENSE_INT8_MMA=0`) | **0.07327** | **0.00000** | 126 s | 0.00000 (same-tree sweep) |
| base against itself (`qualitygate --self`, 100 chunks, no GPU) | **0.020170** | — | ~7 min, 1 core | instrument floor (the residual *is* the floor) |

What today's six probes say, one line each:

- **Dense BF16 loads and runs, and is not a buyback.** The arena grows 7,597,248,512 →
  10,699,558,912 B (**+3.10 GB** = the whitelist's 7.091 GB BF16 against 4.05 GB int8
  codes+scales, exact), load drops 59 → 13 s (no conversion), the expert pool shrinks
  3,129 → **2,009 slabs** (−36 % residency), and the **4-chunk probe reads +0.00022 KLD**
  against ctl. A +0.009 effect shows at this instrument (see E4M3 +0.01805, recorded
  fold-free +0.00777), so BF16 dense is decisively **≤~0.001–0.002**, matching basalt's own
  paired DQ8 arm (−0.0014 [−0.0025, −0.0003]) and not 0.009. A 100-chunk arm is owed only
  as a refinement; it cannot change the verdict.
- **The merged fold-free flag is broken on HEAD (`c1d1896`)**: `FOLDFREE=1` reads KLD mean
  **10.68**, top-1 0.10 %, PPL 81,222, at 1.3–3.9 s/chunk. Cause (checked in the tree):
  the QSA `q_proj` head-group path added later by `a8f2abc` (`projectQ8HeadGroupPlane` →
  `gemv.launchGemvQ8RowsMma32HeadGroupF32x`) reads `block.scaleBuffer()` with the per-block
  stride and has **no fold-free branch**, so the per-row layout is misread as per-block —
  a 4-chunk-diagnosable wrong-product bug, not an arithmetic delta. The recorded **+0.00895**
  stands for the tree it was measured on (`c9aac4e`, before `a8f2abc`); it is not
  reproducible on HEAD until that kernel is made fold-free-aware or refused.
- **Dense int8 FFMA reads exactly the control probe (0.07327 = 0.07327)**: the Q8_1
  activation quantisation of the dense int8 MMA costs **nothing** at probe resolution, so
  the fold-free's loss is the **weight-scale granularity** (per-32 → per-row), as the
  −0.00054-vs-tensor blocked solve and the dense E4M3 +0.018 probe (per-row E4M3) both say.
- **GDN FFMA scan**: 0.07240 (−0.00087 probe) is inside this instrument's small-delta
  variance (recorded blocked-vs-tensor probe swung −0.00445 for a −0.00054 100-chunk
  delta); at 100 chunks the scan arms measured 0.05490 (ffma) vs 0.05491 (tensor) in the
  tensor-core arm and 0.05559→0.05505 (blocked vs tensor) in the blocked-solve arm — all
  ≤0.0005, on separate trees — so the FFMA scan buys ≈0 and costs 1.81× the scan (44.423
  vs 24.552 ms a launch ≈ +858 Σ4 ≈ +200–290 ms wall).
- **E4M3 dense** reproduces the recorded sign and scale (+0.01805 probe vs +0.0136
  100-chunk) — the calibration that says the probe sees a large format change.
- `qualitygate --self` (100 chunks, 25,500 rows, no GPU) reads **0.020170** — the base
  file's own −16-clip floor, the largest single term in the 0.054 headline.

Arms recorded at 100 chunks on earlier same-day trees but not re-probed today (the 4-chunk
probe cannot resolve a ≤0.0008 delta): `HYPER_SINGLE=0` full revert (T=512 0.05456 vs
0.05522; T=66 0.05475), `EXPERT_MMA=bf16` (0.05494 vs 0.05522), `HYPER_READ_FUSED=0`
(0.05505 vs 0.05425), `GDN_MMA=tensor` (0.05559 vs 0.05505), `ROUTER_HMMA=0` (0.05564 vs
0.05522), `DENSE_HMMA=0` (0.05522) and `DENSE_INT8_MMA=0` (0.05522).

## 5. The price of buying 0.009 back, and why nothing reaches it

| buyback | ΔKLD | wall | ms per 0.001 KLD | reaches 0.009? |
|---|---:|---:|---:|---|
| expert bf16 | −0.00028 | +823 ms | 2,939 | no: 32× short |
| hyper two-term 6–47 | ~−0.0002…−0.0003 | ~+300 ms | ~1,200 | no: ~35× short |
| dense int8 MMA → FFMA | **0.00000** (probe exact) | large (+) | ∞ | no |
| GDN FFMA scan → blocked | ~0 (−0.00087 probe, in variance) | +858 Σ4 ≈ +200–290 ms (scan 1.81×) | ∞ | no |
| dense HMMA → FFMA | 0.00000 (inert on the int8 arm) | 0 | ∞ | no |
| indexer tensor → FFMA | 0.00000 | +182 ms at the ship tree | ∞ | no |
| router bf16 → FFMA | +0.00042 (worse) | +99 ms | — | no |
| dense Q8_0 → E4M3 per-row | +0.0136 (worse) | slightly faster at ship | — | no |
| dense Q8_0 → BF16 | **+0.00022 probe** (≤~0.001–0.002; basalt −0.0014) | +3.10 GB arena (pool 3,129 → 2,009 slabs), 2× dense bytes, load −46 s | — | no |
| **all arithmetic buybacks together** | **~−0.0005** | **+600…1,100 ms** | — | **18× short, 5–10× the 110 ms gain** |

What would 0.009 require? A component whose *weight format* carries ~0.009 of the current
0.054 so its upgrade can give it back. The ledger names the only candidates and their
bounds:
- **dense weights** Q8_0 → BF16: basalt's own paired DQ8 ablation measures it at −0.0014
  and our probe at +0.00022 (≤~0.001–0.002); even at the optimistic 0.0014 it is 6× short
  of 0.009, and it loads only by growing the arena 7.597 → 10.700 GB and cutting the expert
  pool 3,129 → 2,009 slabs (−36 % residency) — a wall cost far above 110 ms, not a gain.
- **PLE table** FP8 per-tensor → higher precision: no BF16/Q8 source on disk; the 51.2 GB
  table exists only as the checkpoint's F8_E4M3; basalt's DQ8 re-quantised table is the
  same lineage at 170 B/row. Not reachable from this box.
- **experts** NVFP4 → higher precision: no alternative weights exist; basalt shares the
  same NVFP4 checkpoint; the shipped arithmetic already recovers all but 0.00028 of what
  bf16 dequant gives.
- **GDN projections** per-32 weights (shipped) → fold-free per-row: that is the loss, not
  the buyback; a scale finer than per-32 (per-16) could only *buy* quality by making the
  fold 2× worse (160 folds over k=2,560) and is not a fold-free mechanism.

**Therefore: the fold-free's +0.00895 is not buyable, and the GDN projection family stays
at the shipped per-32 fold tile (4.73 ms a layer-slice, 1.73× basalt's 417/stage family
rate with the scan now at blocked).** A faster GDN without a quality trade is not in this
ledger: the fold is the price of the per-32 scale precision, the intermediate block widths
(B=64/128/256) were already refuted on speed (0.79–0.92×, register wall), and no other
component has 0.009 of precision error to donate.

## Provenance

| item | source |
|---|---|
| shipped wall / digest / KLD | NIGHT-LEDGER-2026-12-16.md 20:15 (3,813.750 ms, `0fbd2d6b82aea526`, T=512 0.05425); T=66 0.05482 measured 21:20 on the same tree (`/tmp/kld-q4/t66_fused.log`, 2,436 s, 0.00086 inside) |
| component sweep (expert bf16, router, dense MMA/HMMA) | PLAN-quality-perf-2026-12-16.md §2, `.agents/tasks/quality-leg-2026-12-16.md` |
| hyper two-term / per-layer / T=66 | hyper-two-term-default-2026-12-16.md, NIGHT-LEDGER 12:05, 15:30, 07:34 |
| hyper fused read | NIGHT-LEDGER-2026-12-16.md 20:15 (0.05505 → 0.05425, −44.1 ms) |
| GDN blocked solve | gdn-blocked-solve-2026-12-16.md; NIGHT-LEDGER 18:00 |
| GDN tensor / indexer / router | gdn-tensor-core.md, indexer-tensor-core.md, router-hmma.md |
| fold-free | gdn-foldfree-2026-12-16.md; gdn-blocked-fold-2026-12-16.md |
| basalt DQ8 pack + format ladder | /home/gary/opt/basalt/models/PACK-COMPARISON.md; issue-147/int8-dense header |
| slot-20 basalt DQ8 extraction | `.agents/tasks/basalt-quality-attributions-2026-12-16.md` (basalt HEAD `009e501a`): Q8_0-vs-BF16 −0.0014, "all roundings off" 0.05308, per-component formats & kernel rows |
| T=66 shipped-default gate | `/tmp/kld-q4/t66_fused.log` (21:20): KLD 0.05482, top-1 92.17 %, ln(PPL/base) 0.00491, PPL 3.2894, wall 2,436 s, 0.00086 inside |
| probes (4 ch, T=512) | `/tmp/sl19/progress.log`, `/tmp/sl19/{ctl,dense_bf16,foldfree,dense_e4m3,gdn_ffma,dense_mma_off}.log`; batch `/tmp/sl19/probes.sh` under `tools/gpu-lock.sh` |
| instrument floor | `/tmp/sl19/self.log`: `qualitygate --base … --self` (100 chunks, 25,500 rows): KLD mean 0.020170 |
| fold-free break on HEAD | `a8f2abc` `projectQ8HeadGroupPlane` → `launchGemvQ8RowsMma32HeadGroupF32x` (`gemv.zig:2505`) has no `foldfreeEnabled` branch; probe `foldfree.log` KLD 10.67903, top-1 0.10 % |
