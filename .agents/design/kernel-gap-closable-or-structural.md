# I-110 — is the 2.23× kernel factor closable by kernel work, or is something structurally better there?

**Lane CG, 2026-12-04, tree `da3d9ca`, read-only.** No builds, no GPU, no `perfbench`, no tests: another lane
holds the box. Every claim about our engine carries a file, an audit name or a log name **with its date**;
every claim about basalt carries a **measured** number from `pp4.md` or `basalt-server.log` and nothing else.

**Method note (user direction, this lane):** basalt is used here as **two things only** — (a) an *existence
proof* that a level is reachable on this hardware, and (b) a *measurement source*. No tile shape, block size
or kernel structure is taken from its source; where a claim would have rested on that, it is restated as
"achieved X GB/s / Y t/s on this card class" with the number and its scope. The comparison each family is
anchored on is **(i) ours as measured · (ii) the hardware roofline for that family's own bottleneck ·
(iii) the best off-the-shelf component on our exact shapes and dtypes**, with basalt's number as a fourth,
existence-only column.

---

## Verdict

**Of the 2.23× kernel factor, ~70 % is closable by our own kernel work, ~14 % is a dtype trade we refused,
and ~16 % is structural.** The arithmetic: our kernels are **42.27 ms/token** (`morning-2026-12-04.md:49-50`) and
the comparison window is **18.94 ms** at T = 1 (`why-basalt-is-faster.md` §4.2, fitted from `pp4.md` §5), a gap
of **23.33 ms**. Four families sit far enough off their own roofline that the distance to it is measurable and
attributable — router + shared expert 9.5 ms at 14.7 % of the byte roofline, routed-expert GEMV 7.3946 ms at
42 %, hyper-connections 6.32 ms at ≈47 %, GDN 1.0 ms at 21 % — and bringing exactly those four to roofline is
**−16.25 ms**, i.e. **70 % of the gap**, leaving 26.02 ms (**1.62×** of the 2.23×). The refused trades are
worth **−3.3 ms** more (Q6_K dense −1.9, int8 hyper-connections −1.4; q8_1 activations are priced at ≈0 for
decode, §9), **14 %**, leaving 22.72 ms (**1.14×**). The last **3.8 ms = 1.20×** is structural: the 4×
expert-byte difference and the window/dispatch shape of the comparison itself. **So 2.23× = 1.62 × 1.14 × 1.20**
— and *none of the 1.62× shows up in the wall until the 28.8 ms non-kernel term is dealt with*, which is
already measured: I-096 took 12.7 ms of kernel time out of the audit and the step did not move
(`headroom-to-target.md`, 2026-12-04 update). **Prefill is a different answer and a more hopeful one:** at a
448-token chunk the expert family runs at **28.1 GB/s = 6.6 % of HBM** and is **15× off the byte floor of the
bytes it actually moves** (3.542 s vs 233 ms for the measured 99.6 GB/chunk, `issue-072:118-127`). That is
tiling and occupancy in our own kernels — class (A) — with one conditional: the tile that would help most
wants a chunk far beyond 448, and the chunk is blocked by scratch, not by kernels (I-051/I-108, class C).

**And on the A-vs-B framing, per capability (§8):** ours is provably better on **format fidelity** (the native
slab read in place at **50.3 % of peak, bit-identical**, I-074), on **verification**, and on **efficiency** for
dense decode (96 % of roofline), the head (110 %) and the hyper-connection read (47 % vs their 34 %); theirs is
better on **execution scaffolding** (28.8 ms of our 71.08 is not kernels), **expert placement** and **prefill
throughput**. Only two things survive as "close it by *using* something": **FP8 dense prefill** (our own 2× headroom,
testable against a library in a day) and, conditionally, an **in-place NVFP4 MMA idea** for their engine. Neither is
a performance claim we can make today.

---

## 1. What each side's numbers are, with their scope

| | ours | theirs (existence proof only) |
|---|---|---|
| decode step | **71.08 ms/token**, 14.08 tok/s; T = 1, no speculation (`morning-2026-12-04.md:7`) | **10.34 ms/token** = 96.7 t/s median, 5,313 requests, EP/tier arm (`why-basalt-is-faster.md` §1 from `basalt-server.log`) |
| kernels in the step | **42.27 ms** (`morning-2026-12-04.md:49-50`) | **22.67 ms/window at T = 2.91**, **18.94 ms at T = 1** (fitted `16.14 + 2.80·T`, `pp4.md` §5) |
| prefill | **17.668 ms/token at a 448-token chunk** = 56.6 t/s, FP8 dense (`run-log.md:1350`, stage 63/64) | **1,755 / 2,400 / 3,085 t/s** at 16,384 / 32,768 / 65,536 chunks (`issue-108:6` from `pp4.md` §5) |
| prefill efficiency | **0.68 TFLOP/s aggregate, 0.17/card = 0.09 %** of 192.5 TFLOPS/card (`issue-108:7`) | **~21 TFLOP/s aggregate ≈ 5.3/card = ~2.7 %** (`issue-108:7`) |
| byte floor per token | **3.74 GB → 8.77 ms at 427 GB/s** (`headroom-to-target.md:13`) | **≈4.4 GB → 9.8 ms at 448 GB/s** (`pp4.md:678-680`) |

The two byte floors are within 1.2× of each other; we take 42.27 ms to do the kernels and they take 18.94. **The
gap is execution, not payload** — for decode. Prefill is the opposite: there the payload per token is 30×
bigger for both engines and the gap is tiling.

**Peaks used throughout, with their source.** HBM **427 GB/s** measured (`.agents/design/batch-one-kernel-audit.md`
header, THEORY.md §2); NVFP4 block-scaled tensor peak **192.5 TFLOPS/card** (the figure `issue-108` divides by;
the FP8 and BF16 rungs of that ladder are the ISA's 1/2 and 1/4 and are **`NOT VERIFIED`** on this card by
measurement in this lane).

---

## 2. The per-family table (ours measured · roofline · existence proof · class · A/B verdict)

`ms` is per token, whole 48-layer step, one sequence. Shares are of the **42.27 ms** kernel total; the rows come
from two instrument eras, so the column sums to ≈44 — read it as a budget, not a partition. The last column is the
one the A/B decision turns on: **who is better, on what evidence, and would closing it be (i) our kernel work,
(ii) an off-the-shelf adoption, (iii) a small upstream change to their engine, or (iv) a genuine trade.** (iii) is
held to the four tests in `engine-strategy-ab.md` §"What small change upstream would have to mean"; where a
candidate fails one, that is written down.

| family | our kernel, launch shape | ours, measured | roofline (ii) for its bottleneck | % of roofline | theirs (existence) | class | effort | **who is better → close by** |
|---|---|---|---|---:|---|---|---|---|
| **dense projections, decode** | `gemv_fp8_rows_f32x` / `gemv_fp8_qsplit_f32x` — 256 thr, 8 lanes/row, 32 rows/block, `uint4` (16 B) weight loads, x through L1, f32 accumulate (`gemv.cu:1349`, `:1396`) | **411 GB/s** on 6144×2560 fp8 = 38.20 µs/launch, post-batch (`morning-2026-12-04.md:14-15`); family ≈6.8 ms (`headroom-to-target.md:36`) | 427 GB/s (bytes) | **96 %** | projections 344 GB/s = 77 % (`pp4.md:898-899`) | (A) none left | 0 | **ours, and at roofline** — 96 % vs their 77 %, on a family that is 16 % of our step. Nothing to close |
| **expert gate/up/down, decode** | `gemv_nvfp4_f32_split_grouped` — 2 warps (64 thr), 8 lanes/row, 8 rows/block, grid `.x = rows/8, .y = groups`, in-place slab read, fp32 accumulate (`gemv.cu:687`, `:580-600`) | **7.3946 ms**, 1,327.1 MB, **179.5 GB/s** (I-096, 2026-12-03, `gemv.cu:678-684`) | 427 GB/s (bytes) | **42.0 %** | expert reads **466 GB/s = 104 %** of a 448 GB/s stated peak — scope: one stage's 8-layer window, 62 MB, resident experts, 2.75 MB/blob (`pp4.md:889-905`) | (A) closable | 1–2 d | **theirs** (2.5× on the same family). Close by **(i)** — no library does grouped NVFP4 GEMV at ≈11 rows/expert, so (ii) does not exist and (iii) is not ours to give |
| **expert gate/up/down, prefill** | shipped: row-batched W4A16 GEMV `gemv_nvfp4_f32_split_rows` + `_tiled` (`gemv.cu:616`, `:1563`); the in-place MMA `moe_grouped_gemm_inplace` exists and is **flag-off on quality** (`moe.cu:900-915`) | family **3.542 s/chunk = 45 % of prefill**, 99.6 GB/chunk, **28.1 GB/s = 6.6 % of HBM**; MMA kernel inside its own device time **17.65 TFLOPS = 9.2 %** of 192.5, family 8× its own kernel time (stage 53/59, `issue-072:118-127`) | bytes **233 ms/chunk**; compute 2.7 ms | **6.6 % (bytes), 0.4 % (compute)** | prefill **1,755–3,085 t/s** at 16 K–65 K chunks ⇒ **~2.7 %** of the same peak (`issue-108:7`) | (A) closable, conditional on chunk (C) | 2–3 d | **theirs, on chunk and on % of peak.** Close by **(i)** first (occupancy/gaps: our MMA does 50.3 % of peak at a good shape, I-074) or **(ii)** if CUTLASS eats the slab (§4.1). **The block-scaled MMA is A4 by construction, so reaching it needs the W4A4 quality question settled first** — today the shipped path is W4A16. **(iii) fails** — their prefill experts are already on FP4 tensor cores and their dense prefill is BF16+cuBLAS, so there is no bounded patch of *ours* that helps them here |
| **dense prefill GEMM** | `gemm.cu` FP8 tiled (token as the inner loop, tile 16) behind `INFERNO_DENSE_FP8`; BF16 arm tiled (`gemv_bf16_rows_tiled`) | BF16 **461.2 GB/s = 108 % of 427** (`issue-072:120`); FP8 at **92.6 %/80.5 % of the BF16 control's time on half the bytes ⇒ ≈213/≈186 GB/s** (`run-log.md:1319`) | 427 GB/s | **108 % (BF16) / 50 % (FP8)** | their prefill dense is BF16 via a library, measured as part of 1,755–3,085 t/s | (ii) | 1 d | **ours on efficiency, theirs on bytes (6.56 b/param)**. Close by **(ii)** — E5; and this is the one capability where **(iii) is real**: an FP8 dense prefill with our validated w8a16 bound is a bounded dtype+gate change to *their* engine, which already calls a library that can do FP8 |
| **QSA attention, prefill** | `attn_prefill_mma` — m16n8k16 bf16 QK^T + fp16 PV, 16-query-row m-tile, 4 warps over a 64-key tile; **336 launches/chunk** (`attention.cu:23-27`, `:1315`; stage 60) | 5,376 warp-scalar launches at **0.013 % of peak** → after: **−13.1 % of the chunk** (stage 60, 2026-12-01) | KV bytes for ≤2,051 selected cells/row | not a FLOP family | not differentiated — the 2,051-cell cap is the model's own constant (our I-008) | (D) | 0 (done) | **tie, both engines are shaped by the model's own sparsity.** No (ii): FlashAttention-class kernels take masks, not per-row id lists. **(iii) fails** — nothing to fix |
| **QSA attention, decode** | `attn_prefill` single-row path, 6 launches × 19.4 µs (`batch-one-kernel-audit.md`, I-065 audit) | **0.2 ms/step** | 36 GB/s achieved on 0.7 MB/launch | bandwidth-trivial | not a differentiator | — | 0 | tie |
| **indexer scan** | `indexer_project` 1×5 blocks, 5 warps (`batch-one-kernel-audit.md`, I-065 audit) | **3,183.8 µs/token at 65,536 blocks = full 262,144 context**; 1.1 ms at short context | selection read is `T × 2051` cells, not `T × ctx` | `NOT VERIFIED` as a rate | same cap both sides | (D) | 0 at short ctx | tie |
| **GDN** | `gdn_decode` — grid = 48 v-heads, block 1,024, smem `(k_head·v_head + 2·k_head + v_head + 32)` f32 (`gdn.cu:26-38`) | **1.0 ms/step**, **89 GB/s** (I-065 audit) | 427 GB/s on ≈113 MB/seq of state traffic (stage 59) ⇒ 0.26 ms | **21 %** | — | (A) small | 1 d | **not comparable**; close by **(i)** — no library exists for a gated delta rule |
| **the head** | `gemv_bf16` lm_head — 7,760 blocks × 256 thr, 248,320×2560 bf16 (`batch-one-kernel-audit.md`, I-065 audit) | **2.7 ms/step, 470 GB/s** | 427 GB/s | **110 % — at/over** | not differentiated | (A) none left; (B) dtype | 0 (I-106) | **ours on efficiency**; theirs reads fewer bytes (Q8_0). **(iv)** is the dtype part — and I-106's e4m3 gather is its −1.35 ms |
| **hyper-connections** | `ew_hyper_up/down/combine/norm_bf16` — split to 4/10 blocks (stage 43) | **6.32 ms/step** family, **≈200 GB/s = 47 %** (1.27 GB/token ÷ 6.32 ms) | 427 GB/s ⇒ 2.97 ms | **47 %** | hyper-connections **153 GB/s = 34 %**, 113 MB per 8-layer window, **int8** (`pp4.md:900`) | (A) 3.35 ms; (B) 1.4 ms | 1–2 d | **ours on efficiency (47 % vs their 34 %), theirs on bytes (int8).** Close the 47 % by **(i)**; the int8 part is **(iv)** — a quality call, not a kernel |
| **router + shared expert (f32)** | `moe_dense_f32_gemm_row` exact-FFMA row form (stage 46) + `moe_router_logits` 128 thr/64×64 bf16 tile | **≈9.5 ms/step**, **14.7 % of roofline**, worst family in the engine (`headroom-to-target.md:34-35`) | 427 GB/s on 2.6 MB router + 3.3 MB shared ⇒ **1.4 ms** | **14.7 %** | not separately instrumented on their side | (A) | 1–2 d | **ours** (it is 22 % of our kernels and their equivalent is inside their 18.94 ms). Close by **(i)** + **(ii)** for the router GEMV; the shared expert's HMMA path is already in our tree (2.86×) |
| **elementwise / norm glue** | `moe_silu_mul` 3 blocks, `moe_router_topk` 1×1 (16.8× fixed), cast/gather/inject/record/norm/rope | **≈5.2 ms/step** (silu 3.7 + glue 1.5, I-065 audit) | launch-latency bound, not a roofline | — | not differentiated (`pp4.md` §5) | (C) partly | 1 d | **tie on evidence**; close by **(i)** (batch the launches) |
| **execution scaffolding** (graphs, device-side dispatch, host thread) | no `cuGraph` bindings; 1,758 launches, 2.9 ms issue + ~8.6 ms other host (`morning-2026-12-04.md:7-11`) | **28.8 of 71.08 ms is not kernels** | n/a — a dispatch problem | — | ~100 % kernel time, 0.68 ms host, **0 exposed** (`pp4.md` §5) | (C) | weeks | **theirs, decisively.** Close by **(iii) is not applicable** — we cannot give them a bounded patch that removes our deficit; this is our work. **This is the strongest single argument for B**, and it is a *strategy* argument, not a kernel one |

**The two rows that carry the decode answer are the router/shared f32 path and the routed GEMV** — 16.9 ms of
42.27 between them, at 14.7 % and 42 % of their byte rooflines. The two rows that carry the prefill answer are
the expert family and (distantly) the FP8 dense GEMM.

## 3. Off-the-shelf candidates, on our exact shapes

Our engine currently links **no** BLAS and no CUTLASS: `.agents/reference/cutlass/` holds two headers
(`mma_sm120.hpp`, `mma_traits_sm120.hpp`) kept as ISA reference, not a library. **Every row below is therefore
also a dependency decision.** A candidate earns "provably optimal" only with all four tests of
`off-the-shelf-policy.md` §2 — **measured on our exact shape**, **a stated roofline with its peak named**, **the
residual gap attributed** (tile quantisation, padding, tail, occupancy), and **bit-exactness or a dtype-derived
tolerance against `core/src/ref/` with the tolerance's reason**, never "it's a library". The "bar" column below is
test 2; the "validation" phrase in each experiment is test 4.

| family | our shape (M, N, K, dtype, layout) | candidate | what "provably optimal" means here | first experiment → number it produces |
|---|---|---|---|---|
| dense, prefill | per layer: `qkv 448×10240×2560`, `z 448×6144×2560`, `kv 448×512×2560`, `o 448×2560×6144`, `shared 448×640×2560` + `448×2560×640`; FP8 e4m3 weights + one f32/row, x f32 (`gemm.cu`); BF16 arm exists behind `INFERNO_DENSE_FP8=0` | **cuBLASLt** (e4m3 and bf16; `CUBLASLT_ORDER_ROW`, per-row scale via `LtMatmul` alpha vector) | **bytes**, because at M=448 the GEMM is weight-dominated: our own BF16 kernel already runs **461.2 GB/s = 108 % of 427** (`issue-072:120`) — the bar is *that number*, and a library ties it at best. FP8 bar: `R_BF16/2` = **230 GB/s**, and we sit at **≈213 GB/s** on the big shapes | `cublasLtMatmul` sweep M ∈ {448, 2048, 8192, 16384}, both dtypes, on the six shapes; report GB/s and ms. **Bar to beat: 230 GB/s (the FP8 crossover) / 461 GB/s (BF16)** |
| dense, decode | `M = 1..4`, same N/K; fp8 + f32/row | nothing — batch-1 GEMV is a bandwidth problem and we are at **96 %** | 411 GB/s measured is the bar; a library must beat 450 to be worth a dependency | not worth running. Falsifier for "closed": a `cublasLt` GEMV on `248320×2560` beating 470 GB/s |
| expert gate/up/down, prefill | grouped: **4,480 entries/chunk** (448 tokens × top-10) over **≈409 distinct experts/layer** (stage-59 id list), gate/up `M≈11, N=640, K=2560`, down `M≈11, N=2560, K=640`, NVFP4 codes + E4M3/16 scales **read in place from the slab** | **CUTLASS block-scaled NVFP4 grouped GEMM (sm120)**; second choice cuBLASLt's block-scaled FP4 (sm_120 support **`NOT VERIFIED`**) | bytes: the measured **99.6 GB/chunk → 233 ms**, i.e. 4× better than today; compute floor 2.7 ms, so the byte bar is the honest one. Validation: **not** bit-exact — accumulation order changes; gate on (a) ids exact on a fixed prompt and (b) row error inside the block's own **2e-2** W4A4 bound (the bound I-074 recorded) | a standalone harness that runs the slab's own bytes through it at 448 and 2,048 tokens and prints GB/s + the repack answer (§4). **Bar: 233 ms/chunk; today 3,542 ms** |
| QSA attention | prefill: 448 rows × 24 heads × head_dim 256, per-row selection ≤2,051 keys of a 448-token chunk; decode: 1 row × 24 heads × ≤2,051 keys | **no off-the-shelf fit** — FlashAttention-class kernels take a dense or windowed mask, not a per-row 2,051-cell id list (the cap is the model's, our I-008); our union-gather trick (stage 60) is already the algorithmic answer | KV bytes read for the selected cells | none. This is class (D) and the work is done |
| GDN | decode: 48 v-heads × 128×128 recurrent state, f32; prefill: chunk 64 UT-transform | **no library** (a gated delta rule is not a GEMM) | 427 GB/s on 113 MB/token of state | our own tiling; bar **0.26 ms vs 1.0 ms today** |
| the head | `1 × 248,320 × 2560` BF16 | cuBLAS GEMV | 427 GB/s; **we are at 470** | none for BF16; the lever is e4m3 (I-106) at **−1.35 ms** |
| hyper-connections | 4 streams, 320 ↔ 10240, BF16; 1.27 GB/token | nothing (elementwise + small GEMMs) | 427 GB/s ⇒ 2.97 ms | our own split further; bar **2.97 ms vs 6.32** |
| router + shared | `1 × 512 × 2560` router, `1 × 640 × 2560` + `1 × 2560 × 640` shared | cuBLAS BF16 GEMV for the router (7.2 µs at roofline); the **2-term-split HMMA shared expert already in the tree** (2.86×, error 5.475e-6, 91× inside the 5e-4 gate, `plan.md` §7c) | 427 GB/s ⇒ 1.4 ms family | flip the shared expert onto the HMMA path at decode; bar **9.5 → ≈1.5 ms** |

---

## 4. The two questions that decide the answer

### 4.1 Is our NVFP4 slab compatible with an off-the-shelf block-scaled kernel without a repack?

**Partly, and the part that is not is the scale plane.** Stated as facts about our own layout and the ISA:

1. **The codes are compatible in principle.** The checkpoint — and therefore our slab — stores a matrix as
   `[N, K/2]` packed nibbles plus one E4M3 scale per 16 weights as `[N, K/16]`, with one f32 per-tensor scale in
   a 16-byte tail (`core/src/weights/pack_nvfp4.zig:1-10`; `issue-075:1-8`). That is a legal K-major FP4 operand
   for `mma.kind::mxf4nvf4`, and `.agents/design/mma-sm120-nvfp4.md` §2 records that this exact instruction is
   native on this card (`OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`).
2. **Our own hot loop already proves "in place, no repack" is achievable.** I-075's verdict: the permutation is
   a 4-byte-word permutation **inside one 64-k × 8-n tile**, bijective, with no cross-tile dependence, and both
   FP4 GEMM kernels stage B through `cp.async` and read it with `ld.shared` — so only the smem destination and
   the two source offsets change (`issue-075:1-20`, `:52-80`).
3. **A library will not necessarily accept that.** The ISA-level trap is recorded in our own design note: for
   FP4, `ldmatrix` puts the nibble in the low 4 bits where the MMA wants it shifted left by 2, and the
   **scale-factor fragments are broadcast layouts** (`SFALayout`/`SFBLayout` with `_0` strides,
   `mma-sm120-nvfp4.md` §4). Any consumer — ours or a library's — must therefore get the scale *plane* into
   that fragment order; ours gets it for free by computing the address, a library that expects a specific
   `LayoutSF` atom will need the plane rearranged. **Whether CUTLASS's sm120 block-scaled collective accepts a
   plain row-major SF plane is `NOT VERIFIED`** — it is the first thing the harness in §3 must print.

**What that costs if the answer is "repack the scale plane":** the plane is `N·K/16` bytes = **6.25 %** of a
blob. It **cannot** be repacked at load under I-075, because an expert slab is fetched whole from the owner rank
and 24,576 of them do not fit in VRAM; it *can* ride the fetch pipeline, where the bytes are already being
copied — a **+6.3 % on the 268.2 MB/token fetch**, i.e. **≈1.1 ms of the 17.3 ms exposed term**, not a hot-loop
repack. If CUTLASS *rejects* even that and demands a full code repack, the answer is a hard structural "no"
for the expert path (a repack of every blob on the wire is +100 % of the fetch term), and the honest conclusion
is that off-the-shelf block-scaled FP4 is unavailable to us at fetch time — our own in-place MMA stays.

### 4.2 Would an off-the-shelf BF16 GEMM beat our FP8 path at a 448-token chunk, and where does it flip?

**Yes, narrowly — and the crossover is one rate, not a library.** BF16 reads exactly **2×** the bytes of FP8 for
the same matrix, so with `R` = achieved bytes/s the FP8 path is faster iff `W/R_F < 2W/R_B`, i.e.

> **FP8 wins iff `R_FP8 > R_BF16 / 2`.** A BF16 GEMM beating our FP8 path is therefore not a library question at
> all — it proves `R_FP8 < R_BF16/2`, which is a defect in our FP8 kernel, not a reason to prefer BF16.

- **Measured, both by our own kernels at our own 448-token chunk** (`run-log.md:1314-1319`, stage 63, 2026-12-02):
  the FP8 kernel runs at **92.6 % of the BF16 control on the big shapes and 80.5 % on 2560×6144** — it takes
  1.08–1.24× the BF16 time on **half** the bytes. That is `R_FP8 = 0.46–0.40 × R_BF16`; with the BF16 dense GEMM
  measured at **461.2 GB/s** (`issue-072:120`), `R_FP8 ≈ 213 GB/s` (big shapes) and **≈186 GB/s** at 2560×6144.
- **The bar is 230 GB/s and we are 8 % (and 24 %) under it.** That is why the end-to-end result was **+2.02 %**
  for BF16→FP8 rather than −50 %, and it is the whole explanation of "FP8 bought nothing at prefill"
  (`run-log.md:1314-1326`).
- **Where it flips in M: it does not — it flips in our kernel's rate.** As the chunk grows the weight term is
  amortised and activation/compute terms take over, where FP8 also has the higher tensor throughput; BF16 can
  only compete at the weight-dominated end, which is exactly M = 448, and there it leads by 8 %. **Any FP8 GEMM
  above 230 GB/s wins at every chunk size we care about.**
- **What it is worth today:** the dense half is **3 % of the chunk** (0.234 s of 7.915 s, stage 53), so the whole
  BF16-vs-FP8 question is **≤1.4 % of prefill**; moving our FP8 GEMM from 213 to 400+ GB/s is ~113 ms of a 7.9 s
  chunk. **The prefill answer is not "use a library for the dense half" — it is that the dense half has 2×
  headroom and is 3 % of the problem.**
- **`NOT VERIFIED`:** whether cuBLASLt's sm_120 FP8 GEMM reaches 400+ GB/s on `448×10240×2560`, and whether a
  BF16 cuBLAS GEMM exceeds our own 461 GB/s. Those two numbers decide whether a BLAS dependency buys anything,
  and they are the cheapest experiment in this document (E5).

## 5. Dispatch and expert service — the parts that are not kernels

1. **Launch issue, 2.9 ms of 71.08** (1,758 launches, `morning-2026-12-04.md:7-11`). Graphs were **priced, not
   captured**: 3.85 ms at 2,382 launches (stage 68), and the blocker is named — slab addresses move with LRU
   ownership, the routed GEMV's group tables are rebuilt on the host per layer, and the route readback plus tier
   refill sit inside the segment (`morning-2026-12-04.md:22-25`). **Class (C), worth ≤4 % of the step, and it is
   the reward for a device-side dispatch, not a lever on top of it.**
2. **The ~8.6 ms "other host"** is the tier's host-side assembly: 13.4 ms before, **9.5 ms after** the full-image
   memset was cut to the 3,560 B actually used (stage 68; `assembleSlabFromIndex`). It is inside the exposed
   fetch, so it is (C) too, and it is graph-proof: a captured graph cannot touch host assembly.
3. **Expert service: 268.2 MB/token, 17.3 ms exposed** (stage 63/73). Stage 73 measured **95.9 % of the exposure
   is wire time** and one slab takes 389.2 µs on one stream = 7.11 GB/s, so no scheduling change makes a
   saturated ×4 slice faster. I-105's EP=4 divides it: **66.4 MB/rank, 17.9 → 4.67 ms exposed, −73 %** (stage 75).
   I-109's side stream + device-side hit list is worth **1.23–1.32×** and needs no coverage change (I-109 §Scope).
   **Class (C) for the exposure, (C) for the bytes; (A) contributes nothing here.**
4. Their zero exposure on ≤64 MB/token is existence proof that exposure is avoidable, not a design to copy: it
   comes from a resident set chosen by routing hotness plus a CPU pool that computes misses in parallel
   (`why-basalt-is-faster.md` §3b, measured bounds only).

---

## 6. Top 5 experiments, ranked

Each is runnable by one lane without a product decision. All bars are roofline-anchored; all falsifiers are
numbers, not opinions.

**E1 — The router + shared expert at 14.7 % of roofline (9.5 ms of 42.27).**
*Tests:* whether the exact-FFMA f32 path is the reason, by moving the shared expert onto the 2-term-split HMMA
path already in the tree (2.86× measured, error 5.475e-6 = 91× inside the 5e-4 gate, `plan.md` §7c) and the
router to a wide bf16 GEMV. *Expected:* **−8.0 ms/step = 11 % of the wall** (1.13×). *Bar:* 427 GB/s on
2.6 MB + 3.3 MB ⇒ 1.4 ms. *Cost:* 1–2 lane-days. *Falsify:* the KL gate — if the HMMA shared path moves
`real_quality`'s KL past `9.0522e-3`'s recorded band, the term is (D), not (A), and it stops there.
*Measure:* `INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_HOST=1 perfbench --scenario decode --samples 6
--vram-cap-gib 15.9` — the family's `each` µs and step ms, plus one clean run for the wall.

**E2 — The expert prefill tile: 28.1 GB/s → ≥50 % of HBM.**
*Tests:* whether the 15× distance to the byte floor is occupancy/dependency (1-warp blocks, 3 stages, 16-row
tiles) rather than bytes. *Expected:* **3.542 s → ≤0.47 s/chunk**, i.e. prefill **17.668 → ≈10.8 ms/token
(1.63×)**. *Bar:* 214 GB/s on the measured 99.6 GB/chunk. *Cost:* 2–3 lane-days. *Falsify:* the audit shows the
family's HBM read time is *not* the difference (i.e. per-launch time is unchanged at 4× the warps in flight) —
then it is dispatch, and the answer is a chunk change, not a tile change. **Scope note:** the shipped path is
**W4A16**; the block-scaled MMA is A4, so E2 must be measured on the W4A16 path, and moving to the MMA is a
separate decision gated on the W4A4 quality result (KL 1.35e-1 vs 6.77e-2 today, `morning-2026-12-03.md:39-40`).
*Measure:* `INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=448 INFERNO_KERNEL_AUDIT_STRIDE=13
perfbench --scenario prefill` — launches, weight passes, bytes, device time, % of 427 (`issue-072:118-127`
format). **Do not adopt a 64-token tile on the way:** at 448 tokens and ≈11 rows/expert a 64-token tile pads
**5.8×** (448 × 10 / 409 ≈ 10.95 rows/expert), where the present 16-row tile pads 1.46×. The bigger tile is
right at a ≥3,000-token chunk and only there.

**E3 — Off-the-shelf block-scaled NVFP4 grouped GEMM on the slab's own bytes, at 448 and 2,048 tokens.**
*Tests:* (a) the SF-layout/repack question of §4.1, (b) whether a library reaches the 233 ms/chunk byte bar
where our kernel takes 3,542 ms. *Expected:* up to 4× on the family if the layout is accepted; a named repack cost
(+6.3 % of fetch bytes) if only the scale plane must move. *Bar:* 233 ms/chunk; validation = ids exact + row
error inside 2e-2 (not bit-exact; a different accumulation order). *Cost:* 3–5 lane-days (CUTLASS dependency,
grouped dispatch, harness). *Falsify:* if the library needs a full code repack, or lands below 100 GB/s at
M≈11, the off-the-shelf route is closed and E2 is the only path.

**E4 — Expert decode GEMV 179.5 → ≥400 GB/s.**
*Tests:* memory-level parallelism. The family is 42 % of roofline with 8 lanes/row, 8 rows/block, 64-thread
blocks, one 16 B load per lane per k-step, k = 2560 ⇒ 160 dependent iterations; 466 GB/s on this card class is
the existence proof that ≥100 % is reachable. *Expected:* **7.39 → 3.2 ms = −4.2 ms = 5.9 % of the wall**.
*Bar:* 400 GB/s; validation = **bit-identical output** (it is an address/tile change over the same 8-lane
k-strided accumulator, so identity is available and should be required). *Cost:* 1–2 lane-days. *Falsify:* a
**cold-weight-copy, interleaved** paired A/B (the stage-42 methodology rule — back-to-back variants read L2 and
once produced a 19–22 % phantom win) showing <10 % at 4× the bytes in flight.

**E5 — Off-the-shelf FP8 GEMM on the dense prefill shapes: is our ≈213 GB/s real, and what is reachable?**
*Tests:* the 2× headroom implied by §4.2 — our BF16 dense GEMM is at **108 % of roofline**, our FP8 at
**≈213 GB/s = 50 %**, i.e. 8 % under the 230 GB/s crossover. *Expected:* at 400 GB/s, **≤113 ms/chunk = 1.4 % of
prefill** directly, plus it settles the dtype question for every future chunk size. *Bar:* **230 GB/s** (the
crossover, already reachable by our own BF16 kernel); target 400. *Cost:* 1 lane-day, no engine change.
*Falsify:* cuBLASLt FP8 ≤ 213 GB/s at every M ⇒ the gap is not the kernel's tiling and the dense family needs
neither a library nor a dtype change.

---

## 7. Where ours is better — by the roofline, or `NOT VERIFIED`

The A/B question is not "which engine is faster"; it is "which engine is better **per capability**, on evidence".
Four capabilities in our own record look like real advantages. Each is stated with its measured number and the
peak it divides by, or marked `NOT VERIFIED`.

**7.1 Format fidelity: the native NVFP4 block-scaled slab, read in place, no repack.**
- **Measured:** our in-place MMA runs the packed slab at **96.6 TFLOPS at M = 16, N = 10240 = 50.3 %** of a
  **192.0 TFLOPS in-run peak**, and that is **132× the GEMV path's 0.73 TFLOPS** at M = 448
  (`issue-074:6`; stage A, merged). The in-place kernel is **bit-identical** to the fragment-order one — the
  "fragment order" requirement was two index expressions, not an ISA contract (`morning-2026-12-03.md:24-26`;
  I-073/I-076/I-084). Decode reads the same bytes in place through the same tier (`issue-075:1-20`).
- **Why it is a capability and not a curiosity:** it means the hot path touches the checkpoint's own bytes
  exactly once, with **zero dequantisation traffic** and **zero repack** — and it is bit-exact, which the
  reference oracle can prove (`core/src/ref/`). A dequantise-then-GEMM route moves a second copy of the weights:
  at ≈11 rows per expert, one 2.77 MB blob becomes 2.77 MB read + 5.54 MB written + 5.54 MB read ≈ **5× the HBM
  traffic** (arithmetic from our own blob size and the expert row count, stage 59's 10.95 rows/expert).
  **`NOT VERIFIED`** end-to-end: that "5×" is arithmetic, not a measurement, and a real dequant route reuses one
  scratch across experts.
- **The honest limit:** at the *real* routed shape the family measures **9.2 % of peak inside the MMA's own device
  time** (stage 59), i.e. the format advantage is real and the shape is what wastes it. That is (i) work, E2.

**7.2 A verification budget that makes "bit-identical" mean something.**
- Reference oracle in `core/src/ref/` (fp32 CPU) for every kernel family; dtype-derived tolerances with their
  reason rather than a blanket 1e-6; bit-identity assertions where the arithmetic allows (`the row-batched f32
  nvfp4 gemv is bit-identical to one launch per row`; the interleaved-block f32x GEMV; the grouped GEMV;
  `check_tier_resolution`'s `equal == 1` on a fetched slot); ABI pins **generated from a comptime walk** — 27
  records, 265 offsets, 258 field pins, absorbing all 21 hand-written assertions (`morning-2026-12-03.md:27-30`,
  I-079/I-079b); guards that refuse by name and are proven to exist by mutation (`LoadError::Capacity`, I-052);
  gate tiers and a skip that refuses rather than passing vacuously (I-102).
- **Measured evidence it holds:** `real_quality` KL **9.0522e-3**, top-1 **9/10** on 15 rows × 248,320 logits =
  3,724,800 values (`run-log.md:1469`); ids exact on prompt A (`130d0de5c58edc70`); 301-tensor conversion at a recorded hash
  (`run-log.md:1347-1348`).
- **Why this is the load-bearing advantage:** it is the only reason an off-the-shelf component can be evaluated
  at all — `off-the-shelf-policy.md` test (4) *is* our oracle. Their engine has no audited equivalent in our
  record (`NOT VERIFIED`, not a criticism: we have not audited it).

**7.3 FP8 dense, validated at the e4m3 bound.**
- **Measured:** **411 GB/s = 96 % of 427** on the 6144×2560 fp8 shape (`morning-2026-12-04.md:14-15`); the ceiling
  moves from 69.6 tok/s (BF16 dense) to **114.1 tok/s** (`headroom-to-target.md:13`); quality calibrated at KL
  9.0522e-3 with GDN identified as the class that moves (`run-log.md:1320-1339`).
- **Against theirs:** their dense is **smaller** (6.56 b/param, 1.5 GiB) because it is a dtype trade we refused;
  at decode they read fewer bytes and we read bytes faster. Neither is "better" in the abstract — this is
  capability 7.3 for *efficiency* and (iv) for *bytes*.

**7.4 Layer-sharded KV for 262,144 — designed, `NOT VERIFIED` as a capability.**
- `unionSlotsOf` is now the constant 32,816, the union builder is bit-identical to the per-row path, and **both
  4,096 and 262,144 reproduce the carve byte for byte** (I-083/I-084, `morning-2026-12-03.md:36`).
- **But the checkpoint does not load at 262k** — ~1.03 GB short (`headroom-to-target.md`), and their engine reads a
  232 k prompt at **3,882 t/s today** (`why-basalt-is-faster.md` §1). **On this capability theirs is better and
  ours is a design.** It is the clearest capability where B has a real advantage *now*.

---

## 8. A vs B per capability

The four-way answer, collected. `(iii)` is held to the bar in `engine-strategy-ab.md`: bounded patch, no redesign
of their data flow, no risk to their guarantees, measured on our box with an id hash, and **ours to give as a
clean-room idea with our own implementation**.

| capability | verdict | which way to close it | the evidence that decides it | (iii) candidacy, if any |
|---|---|---|---|---|
| dense projections, decode | **A** | nothing — at roofline | 411 GB/s = 96 % vs their 344 = 77 % | none needed |
| expert decode GEMV | **A** (their level is the bar) | **(i)** | 179.5 GB/s = 42 % vs their 466 = 104 % | none — the fix is inside our kernel and there is no library for this shape |
| expert prefill | **A, and it is our worst number** | **(i)** occupancy/gaps; **(ii)** CUTLASS if §4.1 says yes | 6.6 % of HBM, 9.2 % of peak in-kernel, 2.7 % of peak for them | **no.** Their prefill experts are already on FP4 tensor cores; the deficit is ours |
| dense prefill GEMM | **A on efficiency; (ii) to test the 2× headroom** | **(ii)** E5 | BF16 108 % of roofline; FP8 50 %, i.e. 8 % under the 230 GB/s crossover | **yes, this one is real**: switching their BF16 prefill dense to FP8 (library already in place, quality gate exists) is bounded and theirs to receive — but it must be measured on our box before we claim it |
| QSA attention, GDN, the head, glue | **A** | (i) for GDN/glue; (iv) for the head's dtype | head at 110 % of roofline; GDN 21 % | **no** — nothing to fix on their side, and attention is shaped by the model |
| hyper-connections | **A on efficiency, (iv) on bytes** | (i) then a quality call | 47 % of roofline vs their 34 %; they read 1/2 our bytes | no |
| router + shared expert | **A** — largest single kernel term | **(i)** + **(ii)** | 14.7 % of roofline, 9.5 ms of 42.27 | no (their equivalent already sits inside their 18.94 ms) |
| execution scaffolding (graphs, device-side dispatch) | **B on capability** | **(iii) fails** → it is our work | 28.8 ms of 71.08 not in kernels vs 0.68 ms host and 0 exposed | **no.** A bounded patch cannot remove our deficit, and asking them to redesign their dispatch is not a small change |
| expert placement / resident set | **B on capability, parked by user decision (2026-12-03)** | **not ours to copy**; EP=4 is our affordable half (I-105: −73 % exposure) | 268.2 MB/token vs ≤64 MB, 0 exposed | **no** — it is their architecture |
| format fidelity (in-place NVFP4) | **A** | nothing to close | 50.3 % of peak at M=16, bit-identical, zero repack | **maybe** — if their slab layout can express an in-place MMA this is a bounded idea. It is **not measured on their side** and their prefill is already FP4, so the win would be in their decode GEMV; **`NOT VERIFIED`** |
| FP8 dense with validated bounds | **A** | nothing to close | 96 % of roofline, ceiling 70 → 114 tok/s, KL gate calibrated | **yes** — carried by the dense-prefill row |
| verification budget (oracle, tolerances, ABI pins, refusals) | **A, and it is our strongest asset** | n/a | 27 records / 265 offsets / 258 pins derived; KL 9.0522e-3; 3,724,800 values compared | **yes, in principle** — a test harness is bounded and does not redesign data flow, and it strengthens rather than risks their guarantees. It has to be offered as a clean-room idea with our own implementation, and **it is not a performance claim** |
| long context (262k) | **B today** | ours is a design (I-042/I-083/I-084); ~1.03 GB short | they read 232 k at 3,882 t/s; we do not load at 262 k | no — this is our work, not theirs |

**Reading the table honestly.** Ours wins the *format*, the *verification* and — at the family level — the
*efficiency* of dense decode, the head and the hyper-connection read. Theirs wins *execution scaffolding*, *expert
placement* and *prefill throughput*, and on the last two the fix on our side is (i) kernel work plus a parked
architecture decision. **The only (iii) candidates that survive the four tests are FP8 dense prefill and,
conditionally, an in-place NVFP4 MMA idea — and neither is a performance claim we can make today.** Everything
else that would make B attractive is either their architecture (which we may borrow as a *broad-stroke idea*:
side-channel refresh, device-side dispatch, graph capture) or a redesign we are not recommending.

---

## 9. q8_1 activations, priced rather than assumed

Their decode expert path uses q8_1 activations (`peer_experts.hpp:10-11` — cited as a format, not a design).
Priced against **our** numbers on **our** shapes:

| term | ours (f32 activations) | q8_1 equivalent | Δ |
|---|---:|---:|---:|
| activation read per (entry, gate/up), n_embd = 2560 | 10,240 B, **L1-resident** (`gemv.cu:13-17`) | 2,880 B (80 blocks × 36 B) | −7,360 B, but 0 of it is HBM |
| down-projection intermediate H per (token, expert), n_ff = 640, 480 entries/token | 640 × 4 B × 480 = **1.23 MB/token** | 720 B × 480 = 0.35 MB/token | **−0.88 MB/token = −0.002 ms at 427 GB/s** |
| arithmetic | 16 f32 FMA + 16 LUT reads per 16 weights | 4 `dp4a` per 16 weights | ~4× fewer instructions — **but see below** |

**The arithmetic gain does not bind.** The family runs at **0.64 TFLOP/s** (179.5 GB/s ÷ 0.5625 B/param), which
is ~0.3 % of the 192 TFLOPS FP4 peak and ~1–3 % of the card's fp32 FFMA rate: it is a **memory-parallelism**
problem (E4), not an instruction problem. At prefill, where activation bytes *would* matter, they are still not
the term: one expert launch's activations are ≈11 rows × 10,240 B = 112 KB against a 2.77 MB weight tile (**4 %**),
so q8_1 would save ≈2 % of that family's bytes. The W4A4 A-side (which *is* 2× smaller than q8_1) exists in our
tree but its **quality gate fails** — KL 1.35e-1 vs 6.77e-2, natural text 7/10 vs 8/10 — so the flag stays off
(`morning-2026-12-03.md:39-40`; stage 59).

**Conclusion: q8_1 is worth ≈0.002 ms/token to us and the quality refusal costs us nothing measurable at
decode.** Its real function on their side is parity between a CPU pool and the GPU hit path — a mechanism we do
not have and I-109's ordered plan does not need. Keep the refusal.

---

## 10. What we cannot close

1. **Prefill beyond a certain chunk is blocked by memory, not kernels.** Every tile that would amortise the
   expert half properly wants a chunk of thousands of tokens; our chunk is 448 because forward scratch is
   **26.92 GiB/rank at 16,384 = 1.68 MiB/token**, driven by a `[512 experts][token][hidden]` combine at
   **5.00 MiB/token** where the model needs 0.10 (`issue-051`, `why-basalt-is-faster.md` §3.2). That is (C) and
   it is I-051/I-108's work, not a kernel.
2. **Their residency.** ≤64 MB/token on the wire with 0 exposed is a resident set chosen by routing hotness plus
   parallel CPU misses. We chose a replica + fetch-on-demand design and shelved residency by user decision
   (2026-12-03). Nothing in this document reopens it; I-105's EP=4 is the affordable half (−73 % exposure).
3. **MTP (1.93× of the 6.9×).** Not a kernel question at all, and our own census says a draft pass is 867 MB,
   73 % of it a second `lm_head` read, so it needs the pruned draft vocabulary first
   (`headroom-to-target.md`; `mtp-feasibility.md` §7).
4. **Their dtype set** (Q6_K dense, int8 hyper-connections). Priced in §Verdict at −3.3 ms; both are losses our
   own published gate calibrates against, and the call belongs to the supervisor, not this lane.
5. **Their whole-token graph.** Worth ≤4 % of the step to us today (2.9 ms launch issue) and it cannot touch the
   9.5 ms of host assembly or the 17.3 ms of exposed fetch. It is a reward for device-side dispatch, not a lever.

---

## 11. `NOT VERIFIED` — everything inferred

1. **cuBLASLt / CUTLASS sm_120 support for block-scaled NVFP4**, and whether their SF operand accepts a plain
   row-major `[N, K/16]` E4M3 plane. Nothing in this lane executed a library.
2. **Our FP8 dense GEMM's ≈213 / ≈186 GB/s.** Derived from stage 63's measured *kernel* ratios (92.6 % and
   80.5 % of the BF16 control, `run-log.md:1319`) applied to the measured BF16 rate of 461.2 GB/s
   (`issue-072:120`); it was not measured as a rate. The BF16 figure *is* measured.
3. **The FP8/BF16/FP4 peak ladder on this card.** 192.5 TFLOPS/card is quoted from `issue-108`; the 1/2 and 1/4
   rungs are the ISA's ratio.
4. **The mechanism behind the 1.83× expert re-read at prefill** (99.6 GB measured vs 54.4 GB irreducible at
   ≈409 experts/layer × 2.77 MB × 48 layers). Candidate causes: rows of one expert spanning more than one
   16-row tile, and per-matrix pass granularity in the audit's counter. E2's audit discriminates them.
5. **Their 18.94 ms at T = 1** is a *fit* (`16.14 + 2.80·T`) inside `why-basalt-is-faster.md` §4.2, not a
   measured phase table; the measured window is 24.56 ms at T = 2.91.
6. **Our per-family ms figure** mixes two instrument eras (I-065's audit at a 186 ms step and the current
   42.27 ms budget); the shares are stable, the absolute rows are not to be summed as a partition.
7. **GDN's 89 GB/s** is from the I-065 audit, before the stage-60/63 changes; the family's share may have moved.
8. **The 2.33 tokens/window and the 96.7 t/s** come from their log and prose fixtures; the per-token rates are
   per emitted token on the EP/tier arm, while ours are per rank and per token with no speculation.

## 12. Every rate in this document, with both sides' scope

| rate | numerator scope | denominator scope |
|---|---|---|
| ours 42.27 ms kernels | 48-layer step, one sequence, per rank | one **token** (T = 1, no speculation) |
| ours 17.668 ms/token prefill | **one 448-token chunk** | per token inside that chunk, per rank |
| ours 179.5 GB/s expert decode GEMV | 1,327.1 MB, 48 layers, 480 entries, **per rank** | one token |
| ours 28.1 GB/s expert prefill | 99.6 GB, one 448-token chunk, whole model | device time of that chunk |
| ours 461.2 / 411 / 470 GB/s | per-launch bytes, resident weights | per launch |
| theirs 466 / 344 / 153 GB/s | **one stage's 8-layer window**, 62 / 258 / 113 MB, resident | that window (2.33 tokens at the prose fixture) |
| theirs 96.7 t/s → 10.34 ms/token | EP/tier arm, 5,313 requests | emitted token (T = 2.91 inside) |
| theirs 1,755–3,085 t/s prefill | 16,384 / 32,768 / 65,536-token chunk | prompt token |
