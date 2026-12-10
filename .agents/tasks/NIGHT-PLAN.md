# NIGHT PLAN — beat basalt, executed relentlessly

**Operator's mandate: beat basalt or the project is cancelled.** Basalt reaches **5,500 t/s at a
16,384-token prefill chunk** on this box (PCIe 4×4) and roughly **250–500 t/s effective decode**
(the 102–192 raw figure multiplied by their `--spec 8 --suffix-draft 8`). Everything below serves that.

## Verified state at the start of this plan

| | value | note |
|---|---|---|
| 16 k chunk wall | **25,058.1 ms = 654 t/s** | measured **after** the embedding-staging fix; pending the lane's determinism verdict |
| 4 k chunk wall | **9,554.965 ms = 428 t/s** | **history stands**: byte-identical before AND after the fix |
| KLD | **0.05493** at T=512 (reproduced to every printed digit post-fix); 0.05515 at T=66; bar 0.05568 | the corruption never touched it — a 512-token chunk is far below the bulk window |
| expert tile | 28.98 TF = 88 % of this box's 32.9 TF peak | not the limit |
| hyper / GDN | 243 µs/token at **5.8 TF of 18.1** / 169 µs/token at **0.93 TF of 24** | the two remaining kernel terms |
| links | four **independent** x4s = 26.43 GB/s aggregate; P2P 0.61× local | measured (`405c690`) |
| kernels | 91 % of the wall, all single-card | the 4× does not exist yet |

**The critical correctness finding (closed)**: the shipped 16 k forward was **nondeterministic**
(247,194 of 248,320 logits values differed between identical runs; max |d| 3.71) because
`State.uploadRawAt`/`uploadF32` **cycled a 1 MiB pinned staging window through `cuMemcpyHtoDAsync`
without waiting for the DMA reading it**, so any upload larger than `bulk_staging` (62.5 MiB) landed as
a mixture of two adjacent windows, differently each run. Fix `9ebe28f`, ledger `3068ec8`, gate FULL green
(748 s at `9ebe28f`), and the forward is **byte-identical across runs and across processes at both
15 k and 4 k** (digests `3817c4a7752d9132` / `fcb9ded94cf95932`).

**Scope, corrected by measurement (my first estimate was wrong by 30×)**: not "every prefill above ~400
tokens" — only uploads above the 62.5 MiB bulk window enter the racy loop. The embedding upload is
`tokens × 5,120 B`, so the affected prefill is **every chunk above 12,804 tokens**. Chunks of 4 k and
8 k were measured **clean**, and so was the T=512 KLD arm. **Only the pre-fix 16 k history is void; our
4 k history and every quality number stand.** The 16 k wall was re-measured after the fix and is
unchanged (25,058.1 ms → 654 t/s), so nothing in the throughput story needs re-costing.

## The loop, sped up (this is why the night is structured this way)

| change | what | effect |
|---|---|---|
| **tiered gate** (`tools/lane-gate.sh`) | intermediate commits run the device-free shard + build + lint (~60 s), **not** the 500–680 s `tier FULL` | ~10 min saved per commit |
| **dev wall** (`tools/dev-wall.sh`) | warm-up 1 instead of 12, clearly labelled **UNQUOTABLE** | 16 k: ~450 s → ~175 s; 4 k: ~180 s → ~70 s |
| **rule** | a number that goes in a commit message still comes from `/tmp/wallrun.sh` (6 samples, warmup 12) and `tools/gate.sh` → `tier FULL` | discipline preserved |
| **measurement hygiene** | quote `buff/cache` with every wall (a 49.8 GB pin once dropped the same binary from 655 → 407 t/s) | avoids a repeat landmine |

## Work order (relentless, one GPU lane at a time)

1. **Finish the determinism lane** (`7ef346d9`): 4 k verdict, KLD arm, corrected ledger. *Gate: byte-identical
   logits twice in-process and across processes, at 16 k and 4 k.*
2. **Layer-split walk + handoff** — `DESIGN-layer-split.md` §2–§3. Layer range per rank, activation
   handoff over P2P (16.5 µs/token by design), state owned by the rank owning its layers,
   micro-batches per stage. *This is the architecture: the only path to 4×. Intermediate walls are not
   evidence; the lane is judged when the flag flips and the complete machine runs.*
3. **Hyper kernel** — 243 µs/token at 5.8 TF of 18.1. Same method that took the expert tile 16 → 29 TF:
   find the bound with counters, then fix that bound.
4. **GDN** — 169 µs/token at 0.93 TF of 24. Prove or disprove the sequential-recurrence bound (time per
   token vs sequence length); if serial, the chunked formulation.
5. **Re-measure the whole machine**, tune micro-batch size inside the split, then quote.

## The ladder, and what "movement" means

| step | t/s | measured? |
|---|---:|---|
| campaign start, one card | 654 | quotable |
| **four-card layer-split, m=8, even ranges** | **1,916** | **quotable** (8,551.097 ms, p10/p90 ±0.04 %) |
| + hyper/GDN kernel work | ~2,200 | projection |
| + FP4-native MMA on experts and dense (`brief-fp4-native.md`) | ~3,000 | projection, depends on Experiment 0 |
| + residency from halved weight bytes, + deeper overlap | ~4,000–4,500 | projection |
| basalt | 5,500 | their number on this box |

**Where the gap actually is (measured, not guessed):** the single-card kernel budget is 1,529 µs/token,
and basalt's dominant MMA is `m16n8k32.s8.s8.s32` (**int8, 2× our bf16 rate**) on a `DQ8` model that
requantizes NVFP4 weights to Q8_1. Our weights are already NVFP4, so the FP4-native path
(`kind::mxf4nvf4`) is both faster (4× bf16) and free of their second quantization — but its hardware rate
on sm_120 is **unverified**, which is why `brief-fp4-native.md` opens with a 30-minute microbench and
explicitly says *stop and fall back to int8* if the FP4 kind is emulated.

## Basalt parity matrix — the scoreboard is THEIR shapes and THEIR config

An optimisation that moves our number on our shape, while we lose on theirs, is not progress. Basalt's own
files (`/home/gary/opt/basalt`) give the config to match:

| axis | basalt | ours today | owed |
|---|---|---|---|
| prefill, 16,384-token chunk | **5,500 t/s** | **1,916** (quotable) | the headline gap |
| pp16k (435 µs/token) | **2,298 t/s** | **never measured at this shape** | measure it |
| decode, batch 1 | **102 / 192 / 113 t/s** (prose/struct/conv) | **never measured in this campaign** | measure it |
| decode with `--spec 8 --suffix-draft 8` | ~250–500 effective | no speculation at all | the second lever |
| layer split | **`--layer-split 9,21,35`** → 9 / 12 / 14 / 13 | 12/12/12/12 | **free experiment: use their ranges** |
| resident experts | `--resident-experts`, `BASALT_RESIDENT_GIB=44` | tier 6,144 slabs, 480 hot | compare residency policies |
| KV | 262 k, fp16, 6.44 GB | same | parity |
| precision | `DQ8` — NVFP4 requantized to **Q8_1 int8** | bf16 MMA (88 % of bf16 peak) | `brief-fp4-native.md` |
| quality bar | KLD ≤ 0.05568 | **0.05493** (T=512) | we are stricter, and should say so |

**Three obligations that follow from this table:**
1. **Try basalt's ranges (9/12/14/13).** Our balance attempt (12/12/11/13) lost by 0.6 % to the pool
   cliff, but theirs was tuned against a residency policy we don't share. It is a five-minute arm and it
   is a competitor's answer key.
2. **Measure pp16k and decode.** We have quoted neither. A prefill chunk number is not a prompt-processing
   number and it says nothing about decode — and decode is where speculation multiplies, which is the
   only place we have no lever at all.
3. **State precision when comparing — and ship the SAME ladder as one swappable seam.** Basalt's 5,500 runs
   `DQ8` (int8/MXFP8 ladder); ours runs bf16 at **0.05493** against their 0.05568 bar, i.e. we are paying
   ~2× in MMA rate for quality they did not pay for. Both claims are worth making, and they must be **made
   separately** — so the expert/dense path is not one implementation but a **four-way ladder behind one
   flag**, selected at run time, each with its own measured wall and its own KLD arm:

   | variant | seam value | rate vs bf16 | why it exists |
   |---|---|---:|---|
   | bf16 | `bf16` | 1.00× | today's default; the byte-identity reference |
   | **int8 Q8_1** | `q8` | **3.96×** | **basalt parity** — their `DQ8` config, so the head-to-head is like-for-like |
   | W4A8 | ~~`w4a8`~~ | — | **killed 2026-12-10 by operand format, not a wall**: `mxf8f6f4` accepts only one `ue8m0` (power-of-two) scale per 32 and the checkpoint carries one `e4m3` per 16, so "FP4 weights as stored × FP8 activations" is not expressible; its unscaled in-place form issues at 110.65 TF and collapses to 1.00× bf16 once K is split at 16. Full proof: `.agents/tasks/w4a8-format-closure.md` |
   | FP4 | `fp4` | **7.86×** | the ceiling, **and it is the checkpoint's own `ue4m3`/`scale_vec::4X` format read in place** — the format-native path is this rung, not `w4a8`; owed a KLD arm, not a new instruction |

   **int8 is scheduled work, not a fallback**: it is the only variant that can be compared to basalt
   without an argument about precision. The ladder must swap by flag on the same tree so the comparison is
   one binary, one wall methodology, one KLD protocol.

   **Each rung records hit rate, not just t/s.** Weight bytes are the residency currency (2.87 MB per expert
   slab), so every variant reports **cold fetches per forward and hit rate at batch-1 decode** alongside its
   wall. If halving the bytes (q8 → w4a8/fp4 halves the expert tier's footprint against basalt's 8-bit
   `DQ8`) does **not** move the hit rate, we **escalate** — change the lever rather than tune the rung. No
   separate residency ledger, no bytes-vs-policy study: the ladder itself is the experiment.

   **Ladder status — every rung has a state, and a rung cannot disappear by being reordered.** On
   2026-12-10 `w4a8` was in the brief, was moved behind `q8` for the parity claim, and then silently never
   got built when `q8` panicked and `fp4` came back negative — a planned variant lost to a sequencing
   change. The rule from now on: **reordering may change a rung's position, never its existence**; a rung
   leaves the ladder only with a measurement that kills it, and the reason is written here.

   | rung | state | evidence |
   |---|---|---|
   | `bf16` | **shipped default** | 2,298 t/s quotable; digests `3817c4a7752d9132` / `fcb9ded94cf95932` |
   | `gemv` | shipped alternative | pre-ladder path, unchanged |
   | `q8` (int8 Q8_1) | **built, panics** | `prepare-failed: an index was past the end`; owed for basalt parity |
   | `fp4` (`mxf4nvf4`) | **KILLED — no wall gain, and it fails quality** | The format is *solved* — `mxf4nvf4` takes the checkpoint's own `ue4m3`/`scale_vec::4X` per-16 scales in place, zero requantisation, 436–438 TF instruction rate — and the wall still does not move. Measured on `f01cb9c`+ the quantiser rework, 6 samples, warm-up 1 (dev): **4,096 tokens 9,118.4 ms `fp4` vs 9,122.6 `bf16` (parity); 16,384 tokens 23,046.1 vs 22,990.0 (0.24 % worse)**. The expert GEMM is 1.88× the bf16 one (993.62 → 530.68 ms/4,096-token forward) and the tile now runs at a small fraction of its own 436 TF issue ceiling because at these shapes the expert path is **fetch-paced, not MMA-paced** (same 4-bit bytes, ~3× the compute: fp4 converts the path from compute-bound to bandwidth-bound). Quantiser rework: `moe_scatter_rows` folded into the down stage's epilogue (465.8 ms device, 1,737 launches at 16 k, **0 of 327,680 product words differ** from the scatter it replaces), 17,346 → 15,835 launches at 4 k, forward −13.5 ms. So the shortfall was never the quantiser's launches. **KLD arm spent anyway (810 s): mean 0.09125 against the 0.05568 bar**, control `bf16` 0.05493 on the same tree, box and protocol — W4A4 activation quantisation costs 0.0363 KLD, matching the 8.90e-2 W4A4 refusal recorded 2026-12-06. `bf16` stays the default. |
   | **`fp4x2` (two-term)** | **MEASURED — quality recovered, wall a wash; KLD arm NOT spent** | Basalt's residual split, built on the shipped quantisers and the shipped in-place GEMM. **Mechanism proven on the engine's own activations** (32 rows captured from a loaded forward, decoded back through `write_fragment`'s own indices, `zig build test-moe`): `stream_in` **9.21 % → 0.85 % rms** (max\|d\| 3.3877e-1 → 3.4899e-2), `silu*up` **8.80 % → 1.25 %** — **10.83× and 7.04×** error reduction, i.e. the operand really is ~8 bits and not two 4-bit operands. **Wall, 16,384-token chunk, one card, 6 samples, warm-up 1 (UNQUOTABLE), audit on, same tree:** `bf16` **22,975.5 ms** (29,332 launches, 19,044.4 ms device-attributed, expert GEMM 3,118.8 ms), `fp4` **23,031.3** (34,617, 17,972.0, 1,669.4), **`fp4x2` 22,904.5** (34,432, 18,204.6, **1,812.8**). So the second term costs **+143.4 ms of expert GEMM and returns 70.9 ms on the wall — 0.31 % better than `bf16`, inside the p10/p90 spread**: a wash, and the first arm on this axis that is not a *loss* (single term was 0.24 % worse). At 4,096: `fp4` 9,139.1 vs `fp4x2` **9,125.7** (control `bf16` 9,122.6, recorded pre-split on the same tree for the bf16 path, which this rung does not touch). Achieved useful rate on the expert GEMM at 16 k (77.31 TFLOP routed): `bf16` **24.8 TF = 44 % of its 55.7 TF ceiling**; `fp4` **46.3 TF = 10.5 %** of 439.5; `fp4x2` **42.7 TF useful, 85.3 TF issued = 9.7 % / 19.4 %**. **The KLD arm was deliberately NOT spent**, on the orchestrator's rule that a wall wash does not justify an 810 s quality arm (`.agents/tasks/`'s lane report carries the reasoning); what is unspent is therefore both the quality gate *and* a device oracle for the GEMM's two-term accumulation — the quantiser's output is gated, `terms == 1` is bit-identical by the existing tests, and the arm ran two real forwards without fault. |
   | **`w4a8` (`mxf8f6f4`)** | **KILLED — operand format** | The instruction is native and fast (**218.56 TF**, `QMMA.SF.16832.F32.E4M3.E2M1.E8`), but `ptxas` accepts **only** `scale_vec::1X` + `ue8m0` — one power-of-two scale per 32 — for the mixed family, and the checkpoint carries one `e4m3` per 16 (`weight_scale` `F8_E4M3` `[640,160]` against a `U8` `[640,1280]` weight). No per-16 form, no non-power-of-two form: the `e4m3` mantissa has nowhere to go. The in-place alternative (unscaled `kind::f8f6f4`, `QMMA.16832.F32.E4M3.E2M1`) issues at **110.65 TF** — half — and a per-16 scale needs K split at 16, i.e. **55.3 TF = 1.00× bf16** before the extra epilogue. Reproduce + full matrix: `.agents/tasks/w4a8-format-closure.md`; arm added to `tools/bench/mma_family_rate.cu` |

   **`fp4x2` — the two-term split, MEASURED (2026-12-10): the quality is recovered and the wall does
   not move.** Basalt's residual split holds a second activation plane with what the first FP4
   rounding left (`x - dequant(codes) * stored`) and multiplies **each weight tile by both terms into
   one accumulator** — 2× the MMA issues, no extra weight bytes. Measured on this box: the operand's
   reconstruction error falls **9.21 % → 0.85 % rms** (`stream_in`) and **8.80 % → 1.25 %**
   (`silu*up`), **10.83× and 7.04×**; and at a 16,384-token chunk the wall is **22,904.5 ms against
   `bf16`'s 22,975.5 (−70.9 ms, 0.31 %)** with the expert GEMM 143.4 ms *more* expensive than the
   single-term arm's. So the residual buys the quality back and the wall still does not move. Its KLD
   arm is unspent by decision, not by omission. Two defects were found and fixed on the way, both
   recorded because they are the shapes that recur: the split had turned `terms == 1` into a
   **runtime**-bounded loop (92 registers against 79, I-076's in-place/fragment ratio 0.90-1.00 →
   0.55-0.67, i.e. the split charged its second term to the first one — fixed by dispatching
   `grouped_gemm_inplace_body<1>`/`<max>`), and its residual plane left **main red on
   `zig build test-cpu`** because three arena expectations still held the pre-split byte counts
   (`ad9b444`).

   **The precision axis is closed, 2026-12-10, by two measurements that point the same way.**
   (a) *Format is a solved problem*: `kind::mxf4nvf4` `.ue4m3`/`scale_vec::4X` — 16 elements per
   `e4m3` scale — is the checkpoint's own format, sanctioned (`.scale_vec::4X` exists only for
   `mxf4nvf4`), read in place with no requantisation, at 436–438 TF. `w4a8` was the one rung whose
   format did not exist (`mxf8f6f4` admits only 32-element/`ue8m0` scales) and it is now killed by
   `ptxas` itself (`.agents/tasks/w4a8-format-closure.md`). (b) *Even so the wall does not move*: the
   format-native rung at 1.88× the GEMM is a wash on wall and fails the KLD bar by 0.0363, and its
   **two-term form — which removes exactly that quality cause (activation error 9.21 % → 0.85 %) — is
   still a wash (−0.31 %), so the wash is not a quality artefact and closing the axis is not a
   precision compromise.** So on this
   machine, at these tile sizes, **precision is not a lever** — the expert path is fetch-paced
   (`.agents/tasks/split-residency-map.md`) and a faster instruction rate has nothing to convert into.
   The next gain must come from *which families own the wall*, not from a wider MMA for the experts.

   **THE TRANSFERABLE LESSON, for whoever picks the next kernel: an instruction rate pays only on a
   family the fetch does not pace.** Two changes of the same kind, same box, same week, and the
   difference between them is not the ratio — it is whether the tile waits on the MMA or on the
   weights:

   | change | family | share of the 16 k wall | the tile is | instruction rate | result |
   |---|---|---:|---|---|---:|
   | `fp4` / `fp4x2` (`mxf4nvf4`, checkpoint format in place) | routed expert GEMM | ~14 % (1,812.8 of 18,204.6 ms device) | **fetch-paced** — an expert's 2.87 MB slab is read once per chunk out of a tier that misses, so ~3× the compute on the *same bytes* changes nothing | **7.86× bf16** | **wash**: +0.24 % (single term), −0.31 % (two-term, quality fully recovered) |
   | dense `int8x32` | dense GEMV/GEMM (resident weights) | ~22 % | **compute-paced** — the weights are already in VRAM and re-read every layer, so the MMA rate *is* the bound | 3.96× bf16 | **paid 12.6 %** on the same wall (sibling lane, same night) |

   Two consequences, both already load-bearing in this file's lever list. (1) **Price a kernel change
   by `share × (1 − 1/ratio)`, and only on the families whose tiles are compute-paced**: a 7.9× on a
   fetch-paced family converts to zero, and this axis spent three lanes proving it — `w4a8` on format,
   `fp4` on wall and quality, `fp4x2` on wall with the quality fixed. (2) **A precision rung cannot be
   rescued by its own arithmetic**: the two-term split removed the *measured* cause of the single-term
   failure (activation error 9.21 % → 0.85 %) and the wall did not move a step, because the wall was
   never asking about activation precision. Before proposing a faster instruction, state which term of
   the wall it multiplies and what fraction that term is.

   **Next candidate lever, with numbers (not yet kernel work): dense block-scaled MXFP8.**
   `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32...f32.e4m3.e4m3.f32.ue8m0`
   issues at **218.56 TF** in our own probe (`tools/bench/mma_family_rate.cu`, medians of 7, one card)
   against the plain `m16n8k32.e4m3.e4m3` the dense path uses today at **110.91 TF** — 2× for the same
   operands, with **no mantissa requantisation**: our dense weights are *already* `e4m3`, and the only
   load-time work is one `ue8m0` scale per 32 elements (MXFP8's own definition, an exponent, no
   rounding of the values). Dense is ~22 % of the single-card budget (`Q8_1` GEMV 12.4 % + dense GEMM
   families), so a 2× on that family is worth more than a 3.9× on a family the fetch already paces.
   The instruction is verified present on `sm_120a` (`bench/fp4-mma-probe.txt`); the kernel is untouched.

   **SM120 envelope, for whoever builds that tile** (reference: lna-lab's sm120-architecture note, and
   our own measurements agree): 99 KB of shared per SM, **49 KB per block is the 2-blocks/SM budget**,
   which is exactly why the dequant expert tile sits at 45,056 B and hyper was cut 90,660 → 43,300 B.
   There is no `tcgen05`/TMEM/UMMA on `sm_120`; every operand goes through `ldmatrix`/`ld.shared` into
   registers, which is why this file's own decomposition prices the operand path at 28 % and calls it
   the architecture's, not a tiling defect.

## Why a new engine is worth it (the claim, not the cost of entry)

Kernel parity is **necessary and not sufficient**. Matching basalt's MMA rate gets us into their lane; it does
not justify a new engine, because it is a choice they could make too. What a new engine buys is the set of
things their *architecture* cannot do, and those are the claims worth proving:

1. **Context does not trade against concurrency** — **SHELVED, see below.** Basalt's production config keeps
   the KV resident (262 k fp16 = **6.44 GB**), and after pricing the alternative in the same currency we
   concluded **residency is the cheaper purchase on this box**: 6.44 GB of resident KV displaces ≈9 % of the
   expert tier, whose miss traffic is paid every token at decode batch 1, while streaming costs ~0.95 ms per
   ~5 ms decode step *and* the host-RAM budget for it (32 GB expert spill + ~32 GB for 5 × 262 k sessions)
   exceeds the 62 GB this box has — a failure mode we already measured once, when a 49.8 GB pin cut
   `buff/cache` to 10 GB and took the same binary from 655 to 407 t/s. **Full reasoning, and the three
   measured revival conditions, are in `CAMPAIGN-basalt.md` → "SHELVED: KV streaming". No lane budgets for
   it.** The claim narrows honestly: KV resident at 262 k fits at low concurrency, and concurrency at long
   context is an admission-control question, not a fetch-path one.
2. **Single session is the objective — concurrency is out of scope, by the operator's decision.** This model's
expert caching degrades with concurrency (the route set grows, the hot set stops fitting, and the tier
starts missing), whereas a dense model is the better fit for concurrent serving and SGLang is hard to beat
there. So we do **not** compete on batched throughput, and **continuous batching is not a claim** — it was
listed here for a few hours and it is withdrawn. What follows from the choice, and it is a real advantage:
**the whole VRAM budget belongs to the expert tier and one session's KV**, and single-session decode speed is
a direct function of **expert hit rate**. With 65.6 GB of VRAM, 3.5 GB of fp8 dense weights, and 6.44 GB of
262 k KV, ~55 GB can be resident experts against a 70.47 GB tier — where basalt runs 44 GB
(`BASALT_RESIDENT_GIB=44`). **Decode is therefore a residency problem before it is a kernel problem**: at
top-10 × 48 layers = 480 expert looks per token, a 62 % resident set at 2.87 MB per miss costs, at a 10 %
miss, 138 MB/token ⇒ ~20 ms ⇒ ~50 t/s; at a 2 % miss it is ~29 MB ⇒ ~4 ms ⇒ ~230 t/s. That spread is the
whole decode game, and it is measurable from the routing profile. **Prove it: hit rate, miss bytes per token,
and per-step decomposition at batch 1 by resident-set size.**
3. **Reproducibility.** We can state a 16,389,120-value logits row that is **byte-identical across runs,
   processes, ranks and micro-batch sizes**. That is a debugging and trust property, not a benchmark one, and
   it is what let us find the embedding-staging bug and the slab-numbering bug in one night each.
4. **Quality headroom.** 0.05493 against their 0.05568 bar — so we can adopt int8-class arithmetic **without
   their quality cost**, or keep bf16 and be strictly better quality at parity speed. That is a choice their
   bar does not give them.
5. **Levers that compose.** Layer-split × micro-batch × TP4-at-decode × speculation. Basalt picked one
   (speculation). The two multiply, and TP4 is already landed and bit-identical — parked for exactly this.

**So the benchmark matrix that decides the campaign is not one number, and it is single-session.** It is:
prefill 16 k (parity), pp16 k (parity), **decode batch 1 (parity — never measured by us)**, **decode with
`--spec 8`-class speculation composed with TP4 (win: they picked one lever, the two multiply)**, **long single
session at 262 k context (parity: KV resident, 6.44 GB)**, and **a determinism statement (a trust property,
not a benchmark)**. A lane that improves our 16 k number while leaving decode unmeasured is working on the
cost of entry — and with concurrency withdrawn there is no batching multiplier left to hide behind: **5,500
t/s of prefill has to be earned by the machine itself.**



## Non-negotiables

- One engine process at a time; `tools/gpu-lock.sh` for every wall; never build/test/bench during a
  wall; foreground commands; never sleep or poll.
- A quoted number needs `/tmp/wallrun.sh` + `tools/gate.sh` → `tier FULL`.
- Any activation-numerics change owes a 100-chunk KLD at `--kld-t 512` (810 s, effective bar 0.05546).
- Commit each green step immediately; an uncommitted tree is worth nothing if a lane is cut off.
- **Never quote a number measured on a forward whose output is not proven reproducible.** That is the
  lesson of tonight, and it outranks any wall.

## Result — step 2, the layer-split walk and activation handoff (2026-12-09)

**Pipelined, not the prototype.** The serial handoff was built first (`43953a5`) and measured, then
replaced by a point-to-point signal per edge (`ba9d534`): `publish`/`awaitPublished` orders the
producer's write against the consumer's copy, and `markCopied`/`awaitCopied` stops the producer
overwriting the buffer the consumer is still reading out of. It is a four-deep pipeline whose depth
is one slice of lookahead per edge, which is all a linear chain needs.

**The identity gate is byte-exact.** `host/tests/real_layer_split.rs`: the replica plan's 66-row
logits window over a **4,096-token chunk** against the four-stage split's — 16,389,120 f32 compared
as bits, 0 differ, all four ranks reporting their own twelve layers and the head rank reporting the
single-device top-1 (248046). 149.3 s, run by hand (`INFERNO_SHARD_LOAD=1 INFERNO_LAYER_SPLIT=1
INFERNO_CHUNK_TOKENS=4096`) and registered in `tools/real_checkpoint_gate.py`'s `NAMED_SKIP` like
`real_tp4_dense`. `tools/gate.sh` → `== gate passed (tier FULL)` on the final commit.

**Per-rank memory at a 16,384-token chunk with a 4,096-token walk** (the load print, measured):

| term | per rank |
|---|---:|
| KV (3 indexed layers of its 12) | 100,663,296 B |
| state (indexer + 9 GDN recurrent + mRoPE + the arena) | 2,976,808,960 B |
| **reserved tail of the arena** | **3,077,472,256 B** |
| of which the forward arena at the 4,096-token walk | 2,923,208,704 B |
| dense weights (step 1's plan) | 1.18–1.91 GB |
| expert tier: 6,144 slabs, 480 hot in the arena + a pool of 3,664–3,928 | ≈ 11.5–12.2 GB |

The pool counts matter more than the total: the design's step 4 asked for ~4,339 slabs of residency
per rank at m=4, and the arena the micro-batch freed **already gives 4,144–4,408** (hot + pool) on
each rank. The residency gain that the design priced as step 4 is therefore mostly present at m=4;
what step 4 still owes is making the *hot* half a useful set rather than 480 slabs of one route.

**UNQUOTABLE directional datapoints** (`tools/wallrun-flags.sh`, warmup 1 / 6 samples,
`--dense-mode layer-split`; `buff/cache` 56–58 GB):

| arm | serial (barrier) | **pipelined (gates)** | single card, same chunk |
|---|---:|---:|---:|
| chunk 4,096, m=1 | 7,758.4 ms = 528 t/s | 7,766.6 ms = **527 t/s** | 9,602.9 ms = 427 t/s (dev wall) |
| chunk 16,384, m=4 | 24,766.8 ms = 662 t/s | 15,806.1 ms = **1,037 t/s** | 25,008.5 ms = 655 t/s (`12c2730`) |

The m=1 arm is the control: one slice cannot overlap, so the pipelined mechanism must cost nothing —
0.1 % apart. The m=4 arm is **1.57×** the serial prototype and 1.57× the single card on the same
chunk. The dev-wall 4k split number being *ahead* of the single card is residency, not compute: rank
3's tier is warm after warmup (0 cold fetches) where the single card's 2,258-slot pool cannot hold a
4k chunk's working set. **None of the four numbers above may be quoted**; they are warmup-1 medians.

**What step 5 (full re-measure) must test**, in order:
1. **The M7 KLD arm at the micro-batch width** — micro-batching is not expected to be bit-identical to
   a single walk (the NVFP4 router is discontinuous, `plan.md` §7i) and the banded logits API is
   walk-scoped, so the 4-slice path's numerics are *unverified* by this lane. 100 chunks, `--kld-t
   512`, bar 0.05546.
2. **A quotable wall**: `/tmp/wallrun.sh` at 16k for `replica`, `layer-split` m=1 and m=4/m=6, per
   token, with `buff/cache` quoted beside each.
3. **Determinism at m=4**: the same chunk twice, byte-compare (the m=1 identity is not evidence for
   the multi-slice path's scheduling).
4. **Per-rank fetch attribution** (`INFERNO_FETCH_AUDIT=1`): span/exposed/assembly on each of the
   four ranks, because the aggregate wire now rises while each link's span falls (design §2.4).
5. **Whether the last stage is the critical path** — rank 3 carries `lm_head`, the final mixer and a
   larger dense set; if it is, the design's step 7 (unbalanced 9/12/14/13) is the next lever.
6. **Decode through the split at batch 1**, which is the design's §4 claim (cross-rank state reads
   cost nothing there) and is not exercised by anything in this lane.

**Defect classes found by this lane, recorded because they are the shapes that will recur:**
- the expert tier admitted its hot slabs with the *shard's* slab numbering (`layer * 128 + local`)
  while a layer split's walk writes `(layer - first) * 512 + expert`, so a rank multiplied another
  expert's weights and every aggregate number stayed healthy. Fixed in `43953a5` by making the
  arena-slot decode one function, `arenaSlabPair`.
- `tools/lane-gate.sh` ran its two `zig build` steps from the repo root, where there is no
  `build.zig`: both were red with "no build.zig file found" on first use, which is the shape of a
  gate step that never runs. Fixed in `0fef5de`.
- `stageIsLast` was briefly defined against `placement.layer_count` (48) rather than the model's own
  layer count, which the *tiny fixture* walk caught as an assertion failure: the fixture is why the
  predicate takes `layers` as an argument.

## Result — Task A: micro-batching is exact, and it was the licence everything else needed (2026-12-10)

The pipelined split's wall is measured at `m = 4` (a 16,384-token chunk walked as four 4,096-token
slices) while every quality number this project has was measured at `m = 1`, and §7i records that
chunked prefill is bit-exact in the state carry but **not** in the logits. So the equivalence was
owed as a measurement.

`host/tests/real_micro_batch.rs` loads the **replica** plan twice on the same 16,384-token prompt and
changes exactly one variable — `INFERNO_MICRO_BATCH` (16,384 = one slice, 4,096 = four) — then
compares the chunk's last 66 logits rows as bits.

**16,389,120 f32 compared as bits: 0 differ, max |d| 0**, top-1 `248046` on both. 237.6 s, one load
per phase. **Verdict: micro-batching is bit-identical to a single walk.** No KLD arm is owed for
`m > 1`, and an `m > 1` wall is the model's own bytes. §7i's discontinuity is a property of a *chunk*
boundary (two forwards) and not of a *walk* boundary inside one forward — which is what the engine's
own structure promised, since `State.length` is the absolute position and KV/mRoPE/GDN are indexed
identically either way. The test fails by name if it ever stops being true.

The same run records what `m = 4` costs on **one card**: 2,329.5 µs/token (429 t/s) at `m = 1`
against 3,719.6 (269 t/s) at `m = 4`, cold fetches 18,220 against 56,590 — the 4× smaller arena hands
2.1 GB to the tier's pool and a 16k chunk read in four 4k slices fetches each layer's experts four
times. On one card that is a 1.6× loss. The layer split is what turns the same slices into four
ranks' worth of concurrency — and, as below, the *pool* is what decides whether it works.

## Result — Task B: the hop is a ring, and the depth was mispriced (2026-12-10)

**What landed.** `collective.Gate` gained a `depth`: `awaitCopied` became `awaitRoom`, which waits
until fewer than `depth` slices are published and not yet copied — so at `depth = 1` it is exactly the
landed call and at `depth = N` the producer fills `N` slots before waiting. `state.hyper_ring[k %
depth]` is the residual (the working `hyper` is slot 0, so `depth = 1` allocates nothing and every
other deployment is byte for byte unchanged), `placement.hopRingBytes` is a term of
`stateBytesPerRankFor` so the depth is paid for out of the state reservation *before* the expert pool
is sized, `INFERNO_HOP_DEPTH` is the arm switch, and a depth that disagrees across ranks, stages or
the state's own ring is a refusal (the slot index is `slice % depth` on both sides of every edge).

**Correctness.** `real_layer_split` at chunk 4,096/walk 4,096 (151.6 s) and at chunk 16,384/walk
4,096 with `INFERNO_HOP_DEPTH` = 1 (195.5 s), 2 (181.8 s) and 4: the replica row's own bytes every
time — 16,389,120 f32, 0 differ, head rank top-1 `248046`. The ring moves the same bytes into the
same slot, so the identity test is the ring's gate at every depth.

**Depth table** (`tools/wallrun-flags.sh --dense-mode layer-split`, warmup 1 / 6 samples, chunk
16,384; **UNQUOTABLE**). `hop move / wait` and `compute` are per rank, from the per-rank print, and
are medians of the sample the counters came from; `wall` is the slowest rank's:

| chunk | walk (m) | depth | wall ms | µs/token | t/s | hop move (per forward) | rank-3 wait | rank-2 compute (cold fetches) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4,096 | 4,096 (1) | 1 | 7,764 | 1,895 | **528** | — | 6,513 | 2,702 (4,586) |
| 16,384 | 4,096 (4) | **1** | **15,815** | 965 | **1,036** | **94 ms = 23.5 ms/slice/boundary** | 10,177 | 11,392 (17,905) |
| 16,384 | 4,096 (4) | 2 | 15,816 | 965 | 1,036 | — | — | — |
| 16,384 | 4,096 (4) | 4 | 16,130 | 985 | 1,016 | 107–153 ms | 10,415 | 11,400 (17,905) |
| 16,384 | 2,048 (8) | **1** | **8,554** | 522 | **1,915** | 94 ms | 2,908 | 6,235 (2,748) |
| 16,384 | 2,048 (8) | 2 | 8,553 | 522 | 1,916 | — | — | — |
| 16,384 | 2,048 (8) | 4 | 9,001 | 549 | 1,820 | 102–156 ms | 3,326 | 6,712 (4,019) |

The 4,096/m=1 row is the regression control: the landed arm measured **527 t/s** and this binary
measures 528 at `INFERNO_HOP_DEPTH=1`, i.e. the ring costs nothing when its depth is one.

**Three things the numbers say, in order of how much they change the plan.**

1. **The hop was never the problem, and the depth is not the lever.** The hop's *moving* cost is
   **94 ms per 16,384-token forward** — 23.5 ms per 4,096-token slice per boundary, which is the
   design's own 160 MiB / 7.14 GB/s estimate to the millisecond — i.e. **0.6 % of the wall**. What
   the hop spends its time on is *waiting*: 10.2 s of rank 3's 15.8 s is rank 3 being starved by
   rank 2. Depth removes exactly the waiting it can (rank 0's 1,145 ms → 0, rank 1's 4,109 → 1,321 at
   m=4) and leaves the wall where the slowest stage put it.
2. **A depth-1 edge is already a one-slice-lookahead pipeline, and the machine sits on its bound.**
   The producer waits for the consumer to have *copied* its slice, i.e. to have *started* it, so
   `wall ≈ Σ stage compute + (m − 1)·max stage compute`. Predicted from the measured per-stage
   computes: m=4 15,664 ms against 15,815 measured (+1.0 %); m=8 8,384 against 8,554 (+2.0 %); the
   4,096/m=1 control 7,652 against 7,764 (+1.5 %). The landed hop was therefore **not** "1.6 of 4
   stages overlapping": at m=4 the pipeline is within 1 % of what these stage times allow. The
   brief's 6,100 t/s four-stage bound assumed 383 µs/token of compute per stage; the slow stage
   actually costs 695 µs/token at a 4,096-token walk (2,848 ms/slice), and that, not the hop, is the
   distance to the ceiling.
3. **The bound is one stage's expert tier, and the pool is a cliff.** Rank 2's per-slice compute is
   2,848 ms of which its MoE lap is 2,400 ms, with **17,905 cold slab fetches per forward** (~47 GB at
   6.5 GB/s = 7.2 s) against **0** on rank 0 with the same 6,144-slab tier. The four pools differ
   only by the free VRAM each card had at open (3,482–3,746 slots at walk 4,096) and the working set
   per slice is up to 6,144 slabs, so a rank whose pool is a few per cent short does not fetch a few
   per cent more — LRU over a cyclic layer walk makes "just short" cost nearly everything. The ring
   makes this *worse*, because a slot is 181 pool slabs: at m=8 the ring's 480 MiB/rank took rank 2's
   cold fetches from 2,748 to 4,019 (+46 %) and the wall from 8,554 to 9,001 ms (−5.2 %).
4. **Width-down beats depth-up on this machine.** The *same* chunk walked in eight 2,048-token slices
   is **1,915 t/s** against 1,036 at four 4,096-token slices, because the smaller arena hands
   ~600 slots back to the pool (3,482 → 4,085–4,348) and the slow stage's cost halves
   (695 → 380 µs/token; cold fetches 17,905 → 2,748). That is the design's step 4 arriving through
   the micro-batch knob rather than through a residency policy.

**So the next lever is residency, and the depth ring should stay at 1 until it is fixed.**
`INFERNO_HOP_DEPTH` defaults to 1; `INFERNO_MICRO_BATCH=2048` at chunk 16,384 is the best arm measured
here. The ring is kept as the mechanism a *balanced* pipeline will want once the pools stop being the
bound — the design's step 4 (a usable hot set / a pinned in-place cold cache) and step 7 (an
unbalanced 9/12/14/13 split so the head rank's tail is not the slowest stage).

**Defect classes this lane found, recorded because they recur:**
- A hop term that is two different things (moving and waiting) in one counter makes "the pipeline is
  not overlapping" and "one stage is slow" indistinguishable. `handoff_ns`/`hop_wait_ns` are disjoint
  now, and the per-rank print is what turned this lane's answer around.
- `tools/lane-gate.sh --tests <filter>` passes `-Dtest-filter`, which `core/build.zig` does not
  define: the step fails as "invalid option" rather than running a filtered suite. Not used here;
  `zig build test` is the real step.
- Three walls were **voided by perfbench's load-average guard** (`fingerprint changed:
  load_average.one changed: 1.5 -> 2.3`) because the box's own load was still decaying when the run
  started. The per-rank lines and the sample medians are still coherent — and every number here is
  warmup-1 and UNQUOTABLE — but a quotable arm must start on a settled box.

## Result — the lever after depth: stage balance, measured and it does not pay either (2026-12-10)

The orchestrator's read of the depth table was that a pipeline runs at its slowest stage and
therefore the ranges should be rebalanced by **cost**, not by layer count. That is right in
principle and it was implemented, measured, and it lost — for a reason that is worth more than the
0.6 %:

`placement.layersOf` now reads a table (`SplitRanges`). The even `12/12/12/12` and the balanced
`12/12/11/13` (rank 2 gives its last layer to rank 3) are both maintained, `INFERNO_SPLIT_RANGES`
selects, and the **default is `even`** because it is the faster arm on this machine.

| arm (chunk 16,384, walk 2,048, depth 1, dev wall, **UNQUOTABLE**) | median ms | t/s | per-stage compute (0/1/2/3) | cold fetches (0/1/2/3) |
|---|---:|---:|---|---|
| even 12/12/12/12 | **8,554.1** | **1,915** | 6,003 / 5,675 / **6,235** / 5,525 | 0 / 1,037 / **2,748** / 0 |
| balanced 12/12/11/13 | 8,603.4 | 1,904 | 5,978 / 5,686 / 5,209 / **6,479** | 0 / 1,037 / 933 / **1,293** |

The prediction was right about the stage the work moved **off** and wrong about the stage it moved
work **onto**. Rank 2's compute fell 6,235 → 5,209 ms and its cold fetches 2,748 → 933, exactly as
the residency argument says it should. Rank 3 went 5,525 → 6,479 ms and 0 → 1,293 cold fetches,
because a 13-layer working set is 512 slabs past what its pool holds. **The pool is a cliff, not a
slope**: one extra layer on the stage that fetched nothing made it fetch a thousand slabs. So the
maximum *rose*, and the wall rose with it.

Depth on the balanced split is the same story (two runs, `outcome=Void` on perfbench's
load-average co-tenancy guard, per-rank numbers identical run to run, so directional only): rank 3
8,670–8,677 ms at depth 4 against 8,577 ms at depth 1. `INFERNO_HOP_DEPTH` remains 1 by default.

**What this settles, and what it hands on.** Depth (measured, neutral-to-negative), then balance
(measured, negative): both levers were aimed at the *shape* of the pipeline, and neither touched the
term that owns 60 % of the slow stage — its expert fetch. The next lever is residency (design step 4:
a usable hot set and a pinned in-place cold cache), and the balanced table is the first thing to
re-measure after it, because with the tier fixed the deciding term is the work a stage carries and
then 12/12/11/13 is the arithmetic.

**Test defect found and fixed while doing this**, recorded because the symptom was indistinguishable
from an engine fault: the identity test bound `walked` to the sum of the four stages' layer counts,
shadowing `walked`, the walk's width. Phase 2 then asked the head for row `48 - 66` = 4,294,967,278
and the core's `first + band` overflowed — a "integer overflow" panic *after* a correct forward, in
the window read. The core was right to panic; the test computed an offset from the wrong denominator.
The identity arms are now range-agnostic by construction (they assert the four counts *tile* the
model), and all three are green at the balanced table as well as the even one.

## Result — Task 1: the quotable wall of the best arm (2026-12-09)

One stable binary (`target/release/perfbench`, built before the run and not during it), the box
settled (`load average` 0.28 one minute before the start of the run, 1.20 before the second), the
lock held by `tools/gpu-lock.sh`, and **`buff/cache` 58.6 GB** (MemAvailable 62.0 GB) — the same
window as the lane's dev walls, so the page cache is not starving the run.

| arm | wall | p10 / p90 | µs/token | t/s |
|---|---:|---|---:|---:|
| chunk 16,384, layer-split, m=8 (`INFERNO_MICRO_BATCH=2048`), even 12/12/12/12, hop depth 1 | **8,551.097 ms** | 8,547.139 / 8,553.306 | **521.9** | **1,916** |

`tools/wallrun-flags.sh wall-quote-m8-n1 --dense-mode layer-split`, 6 samples, warm-up 12,
`--ids` = `.agents/perf/ids-16384.txt` (fnv1a64 `2f8bad55498c2325`), **outcome reported, no
fingerprint change** — the co-tenancy guard did not void it. Six samples span 8,545.4–8,554.1 ms
(0.1 %), so the p10/p90 bracket is the run's own jitter and not a regime change. `tools/gate.sh` →
`tier FULL` green on the same tree (`fef38cf`, 695.99 s).

Per rank, from the same run: rank 3 (head) 8,565 ms with 3,042 ms of it *waiting* for rank 2; rank
2's compute 6,233 ms with 2,748 cold slab fetches; the hop moves 94 ms per forward. Nothing in this
number is warm-up-1 and nothing in it is a dev wall.

## Result — Task 2: the hyper kernel's arithmetic is 2.00× what it looks like, and that is not the whole story

**The count, from the source rather than from the wall** (`elementwise.cu`'s `ew_hyper_mma_bf16`,
`hidden` 2,560 × 4 streams = `hyper` 10,240, `lowrank` 320, 32 tokens a block, `hm_tile_k` 64):

| phase | issued MMA per block | issued MAC/token | useful MAC/token | ratio |
|---|---:|---:|---:|---:|
| `down` (320 × 10,240) | 8 warps × 5 n8-tiles × 2 m-tiles × 2 (hi, lo) × 4 k-halves × 160 k-chunks = **102,400** | 6,553,600 | 3,276,800 | **2.00** |
| `up` (4 × 2,560 × 320) | 8 × 4 × 2 × 2 × 4 × 5 k-chunks × 40 windows = **102,400** | 6,553,600 | 3,276,800 | **2.00** |
| `inject` (4 rows, FFMA, unsplit) | — | 40,960 | 40,960 | 1.00 |

97 launches a token (48 layers × 2 blocks + the final mixer): **2.543 GFLOP issued against 1.271
GFLOP mathematical, ratio exactly 2.00.** At the audited 243 µs/token that is **10.46 TF issued**
(5.23 TF useful; the brief's 1.41 GFLOP/token is this count × a 10 %-wide derivation from the wall).

**So hypothesis 1 is confirmed: the hi/lo split is inherent.** One bf16 round of a f32 operand is
~1.4e-3, the block's gate needs 1e-5, and the split is what buys it — the second MMA pass is the
accuracy, not waste.

**But the brief's consequence does not follow, and the brief says why itself.** "5.8 TF is really
64 % of peak" is arithmetic against the **18.1 TF** dense peak, which the same brief records as *an
earlier under-measurement*. On the numbers this box has actually produced, the issued rate is
**10.46 TF = 32 % of the 32.9 TF bf16 probe floor** (`peak-rebase-2026-12-05.md`: cuBLASLt reaches
54.1–56.5 TF on matched bf16 pairs, so 32.9 is a floor and 56.5 a working ceiling — 18.5 %), and
the kernel measures **1 block/SM with 90,660 B of shared and 8 warps**, which is the *same shape* as
the expert tile at 16.05 of 32.9 TF before its occupancy fix. The standalone harness
(`tools/bench/hyper_mix_shape.cu`, real shape, 4,096 tokens, 10.69 ms a launch, 5.05 TF
mathematical) reproduces the audit's 253 µs/token to 4 %.

**Verdict as the brief defines it: inherent — the 2× cannot be removed without a quality decision
(dropping the residual term).** The peak correction is recorded because the brief's stop rule rests
on it and the corrected number says the occupancy headroom is still open: at 32 % of the probe floor
with one block per SM, the *next* hyper lane is the expert tile's method (two blocks/SM by cutting
shared, or a taller token tile so the 13.1 MB of staged weights serves more than 32 tokens), not a
different arithmetic.

## Result — Task 3: GDN is flat in sequence length, so the recurrence is not the bound — the per-row barrier was

**The table that decides** (`INFERNO_KERNEL_AUDIT=1`, one card, replica, `--ids` = the 8 canonical
ids cycled, `gdn_prefill`'s own device-event time, 36 launches a forward):

| chunk | `gdn_prefill` per forward | µs/token |
|---:|---:|---:|
| 1,024 | 168.58 ms | **164.6** |
| 4,096 | 691.94 ms | **168.9** |
| 8,192 | 1,385.46 ms | **169.1** |
| 16,384 | 2,768.44 ms | **169.0** |

**Flat to 0.3 % across a 16× range of sequence length.** Read with the source, that is not the
brief's "already parallel" *or* its "serial": the recurrence is **already the chunked UT form**
(chunk 64, in-chunk parallel, a chunk-level fold — `gdn.cu`'s header documents it and I-148/I-150
landed it), so the total is ∝ tokens and the per-token cost is naturally flat. The brief's dichotomy
would read a *serial* walk as linear-in-chunk, which is what a quadratic implementation would show;
this one shows the flat line of an O(T) kernel. So the remaining 169 µs/token was an efficiency
question, and the answer was in the counters.

**The ablation** (`tools/bench/gdn_prefill_shape.cu`, production shape 16,384 tokens × 48 value
heads, 96 blocks × 512 threads, 1 block/SM, medians of 10 launches, one term removed at a time):

| arm | ms | saved | share |
|---|---:|---:|---:|
| shipped | **77.219** | — | — |
| no per-row dot product | 51.737 | **25.48** | **33.0 %** |
| no state-update loop | 64.810 | 12.41 | 16.1 % |
| no per-row block barrier | 68.386 | 8.83 | 11.4 % |
| no substitution inner loop | 73.985 | 3.23 | 4.2 % |
| no `expf` in the row loop | 76.264 | 0.96 | 1.3 % |
| no MMA in the tensor-pipe prelude | 78.281 | −1.06 | noise |

The top two are one term: the intra-chunk 64×64 dot matrix was computed **one row per block barrier**,
16 MACs a thread per row, and the dot's second operand — a `query` row out of L2 — was re-read for
each of the 64 rows. Computing the whole matrix first collapses 64 barriers into 1 and turns 64
re-reads into one.

**Landed** (`4778ab6`): 77.219 → **49.269 ms** a launch, **1.567×**, i.e. **169 → 108 µs/token**, and
**byte-identical** — out (100,663,296 bf16 words) and state (786,432 f32 words) compare equal, 0
differ, against the shipped kernel's own dump — so no KLD arm is owed. Wall: the four-card arm above
went **8,551.097 → 8,209.065 ms (1,916 → 1,996 t/s, +4.2 %)**, and the single card at 4,096
9,555 → 9,337 ms (429 → 439 t/s). Gate FULL green on the committed tree (769.98 s).

**What is left in this kernel**, priced rather than guessed: the state-update loop (12.41 ms, 16.1 %)
is the next term and it has the same shape as the dot had — 64 rows by hand with one `expf` each —
and the substitution (3.23 ms) is inherently sequential over the chunk.

## Result — Experiment 0: FP4 block scaling is hardware, 1.99× int8 and 7.89× bf16 (2026-12-09)

Five MMA families, one probe, medians of 7, real instruction spellings, on one card
(`tools/bench/mma_family_rate.cu`; full table and reasoning in
`.agents/tasks/experiment-0-mma-family-rate.md`):

| family | TFLOP/s | MMA/SM/clock | vs bf16 | vs int8 |
|---|---:|---:|---:|---:|
| `m16n8k16` bf16 | 55.73 | 0.125 | 1.00× | 0.25× |
| `m16n8k32` int8 | 220.72 | 0.249 | 3.96× | 1.00× |
| `m16n8k32` e4m3 | 111.01 | 0.125 | 1.99× | 0.50× |
| **`kind::mxf4nvf4`** (NVFP4's own format) | **439.53** | 0.248 | **7.89×** | **1.99×** |
| `kind::mxf8f6f4` (W4A8) | 219.78 | 0.248 | 3.94× | 1.00× |

**Verdict: build FP4-native.** 1.99× int8 in three separate loop lengths — the block-scaled
forms issue at twice the bf16 instruction rate *and* contract 4× the K, which is a hardware pipe
and not an emulation. Nothing borderline but the last digit.

Two consequences that outrank the decision itself:

1. **The bf16 ceiling is 55.7 TFLOP/s, not 32.9** — this probe reproduces cuBLASLt's 54.1–56.5
   from the other side, so the expert tile's 28.98 TF is **52 % of the ceiling**, not 88 %, and
   every "% of peak" in the campaign that used 32.9 is 1.7× too kind.
2. **The tree already has an NVFP4 MMA GEMM at 36.8–67.0 TF** (the core's own reported numbers),
   i.e. 8–15 % of the 439 ceiling — so the dense path is a tiling problem on a working
   instruction, not a new instruction.

The prize: an expert GEMM at the fraction of its ceiling the bf16 tile already reaches would run
at ~228 TF against today's 28.98, i.e. **195 → ~25 µs/token**, and FP4-native *avoids doubling*
the weight bytes that a Q8_1 fallback would cost. Owed before the default moves: the 100-chunk
KLD at `--kld-t 512` (810 s, bar 0.05568, baseline 0.05493).

## Result — the FP4-native ladder, attempt 1: one flag, two working rungs, and a kernel ratio that does not reach the wall

**Task 2 (hyper occupancy) shipped and is byte-identical.** `ew_hyper_mma_bf16` was one resident per SM
at 90,660 B of shared and 238 registers — the expert tile's pre-fix shape. Cutting the token tile (32 →
16) and the staged chunk (`hm_tile_k` 64 → 32) takes it to **43,300 B, 100 registers, 2 blocks/SM**, and
`__launch_bounds__(ew_threads, 2)` is what caps the register file (at `1` ptxas spent 238 on a block that
could not have a second resident; the same source at 176 runs 1.32× faster at one block). Measured, one
card, medians of 30 launches, the engine's own kernel:

| chunk | before (1 blk/SM) | after (2 blk/SM) | ratio | per token |
|---:|---:|---:|---:|---:|
| 2,048 | 5.400 ms | 4.360 ms | 1.24× | 2.64 → 2.13 µs |
| 4,096 | 10.691 ms | 8.692 ms | 1.23× | 2.61 → 2.12 µs |
| 16,384 | 40.601 ms | 31.304 ms | 1.30× | 2.48 → 1.91 µs |

**5.00 → 6.90 TFLOP/s useful, 10.0 → 13.8 issued = 24.8 % of the 55.73 ceiling** (was 18.5 %), i.e.
hyper ≈ **240 → 185 µs/token** across the 97 launches a token. **Byte-identical, proved across binaries**:
the harness dumps `mixed` and `injection`, and the dump from the pre-change tree `cmp`s equal to the
post-change one at all three chunk sizes (42 M f32 of `mixed` at 16,384 tokens, md5 `ce76748637f7c8f6`).
No KLD arm is owed — a staging granularity is not an accumulation order.

**What is left in that kernel, measured rather than guessed:** the same geometry in a bench-local copy
with `hidden`/`hyper`/`lowrank` as **compile-time** constants runs the same bytes in **25.75 ms** at
16,384 tokens (1.58× over the pre-change kernel). The engine keeps them as runtime parameters (its shape
gate allows any conforming `lowrank`/`hidden`), and the bench copy at runtime shape reproduces the shipped
number — so the last 1.26× is bought by specialising the kernel on the production shape. Ruled out on the
way: in-loop device asserts (1.03×), the carveout, launch order, a first-arm penalty. Five other arms are
priced in `tools/bench/hyper_occupancy.cu`, including `mixv` in a global scratch (a third resident block,
23.2–25.2 ms at 16,384 tokens) which loses at the 2,048-token walk the layer split actually runs.

**Task 1 is now a seam, per the operator's correction, and its first two rungs are measured
(`INFERNO_EXPERT_MMA=gemv|bf16|q8|fp4`, commit `e3cafd5`).** The headline is negative and it is the
useful part: **the FP4 rung's expert GEMM is 1.88× the bf16 one (993.62 → 530.68 ms per 4,096-token
forward, 0.2202 → 0.1171 ms a launch, the checkpoint's slab read in place with zero requantisation) and
the wall does not move — 9,097.2 against 9,125.4 ms, i.e. 2,221 against 2,228 µs/token.** The counters
say why: the FP4 arm's audited forward is 26.0 s against 19.5 s while its kernels are 4,086 against
4,507 ms, and it issues 17,346 launches against 15,800 — the gathered-activation FP4 quantiser and the
per-tile schedule eat more than the GEMM saves, and at a 4,096-token chunk the wall is not expert-bound
(hyper 18.7 %, dense `Q8_1` GEMV 12.4 %, GDN 10 %, 77 % of the forward not kernels).

**`q8` — the rung that carries the like-for-like claim against basalt's `DQ8` — does not run.** Its
`Q8_1` scale planes were reserved one f32 per 32 elements after the activation block had been halved to
16, so the arm tripped its own size assertion; that is fixed (a named defect, +4.85 MB at a 16,384-token
chunk, micro-batch arms unchanged) and **it still panics** with no location, so at least one further
assertion in the int8 launch path is unsatisfiable at the loaded path's shape. `w4a8` is refused by name
(`error.ExpertMmaUnavailable`) because the mixed-width instruction's one `ue8m0` per 32 weights cannot be
the slab's one `ue4m3` per 16 — reaching it is a load-time MXFP4 requantisation with its own arm.

**Next, in order:** name and fix the `q8` panic (a Debug core build, then one forward); measure every rung
on the **16,384-token four-card wall** rather than a kernel profile; then each rung's 100-chunk KLD at
`--kld-t 512`. The ladder's protocol is one binary, one wall methodology, one KLD protocol — and a kernel
ratio at chunk 4,096 is none of those three.

## Result — the two-term FP4 split: the quality is recovered, the wall is a wash, and the axis closes (2026-12-10)

The last open rung on the precision axis is measured, and the answer is the one two earlier arms predicted and
could not prove: **the residual buys the activation precision back and converts to nothing on the wall.**

**Correctness first, because this arm changes the activation arithmetic and byte-identity is unavailable.**
The shipped quantisers are run with one term and with two on **32 rows of real activation** captured from a
loaded forward (`INFERNO_MOE_ACT_DUMP=<dir>` on layer 0's first routed batch writes `stream-in.f32` and
`gate-up.f32`; the test reads them from `INFERNO_MOE_ACT_FIXTURE=<dir>` and skips when unset), the fragment
image is decoded back to f32 on the host through `write_fragment`'s own two indices, and the error is measured
against the operand the kernel read:

| operand | terms | max\|d\| | rms | rms/\|x\| |
|---|---:|---:|---:|---:|
| `stream_in` (gate/up) | 1 | 3.3877e-1 | 3.7428e-2 | **9.21 %** |
| `stream_in` (gate/up) | 2 | 3.4899e-2 | 3.4571e-3 | **0.85 %** |
| `silu(gate)*up` (down) | 1 | 5.8253e-2 | 7.9109e-3 | **8.80 %** |
| `silu(gate)*up` (down) | 2 | 5.8581e-3 | 1.1232e-3 | **1.25 %** |

**10.83× and 7.04×**, which is the mechanism: two planes summed in one accumulator are one operand of ~8 bits,
not two operands of 4. The test asserts the ratio (>4×), so a residual written into the wrong tile, at the
wrong scale, or repeating the first term fails it by name.

**The wall, same protocol as every other arm on this axis** (one card, 6 samples, warm-up 1, audit on, one
binary, box held, `buff/cache` quoted by `tools/dev-wall.sh`; **all UNQUOTABLE**):

| arm | 16,384-token wall | µs/token | t/s | launches | device-attributed | expert GEMM | achieved useful TF |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bf16` (control) | **22,975.5 ms** | 1,402.3 | 713 | 29,332 | 19,044.4 ms | 3,118.8 ms | 24.8 TF (44 % of 55.7) |
| `fp4` (single term) | 23,031.3 ms | 1,405.7 | 711 | 34,617 | 17,972.0 ms | 1,669.4 ms | 46.3 TF (10.5 % of 439.5) |
| **`fp4x2`** (two terms) | **22,904.5 ms** | 1,398.0 | 715 | 34,432 | 18,204.6 ms | 1,812.8 ms | 42.7 TF useful / 85.3 issued (9.7 % / 19.4 %) |

At 4,096 tokens: `fp4` 9,139.1 ms, `fp4x2` 9,125.7, control `bf16` 9,122.6 (the bf16 path is untouched by this
axis, so that control is the pre-split recording on the same tree). **The second term costs 143.4 ms of expert
GEMM and returns 70.9 ms on the wall: `fp4x2` is 0.31 % faster than `bf16`, inside the p10/p90 spread, and
0.55 % faster than the single-term arm.** That is the question the brief asked, answered: **2× the MMA issues
is bought back — and so is the 7.9× instruction rate, in full, by the fetch.** The expert GEMM is 14 % of the
16 k device time and its tile runs at 9.7 % of its own ceiling because it is waiting on weight bytes; not one
millisecond of the 7.86× reaches the wall, exactly as the lesson above says.

**The KLD arm was not spent, by decision.** The orchestrator's rule: a wall wash does not buy an 810 s quality
arm. What that leaves unspent is named rather than implied — the 100-chunk `--kld-t 512` run (bar 0.05568,
baseline 0.05493, single-term 0.09125) **and** a device oracle for the GEMM's two-term accumulation. What *is*
gated: the quantisers' two-term output (above), `terms == 1` bit-identical to the pre-split arms by the existing
identity tests, and two real forwards at 4,096 and 16,384 tokens without fault.

**Two defects found on the way, both fixed and both the shape that recurs.** The split had turned `terms == 1`
into the code of a *runtime*-bounded loop — 92 registers against the pre-split 79, I-076's in-place/fragment
ratio 0.90-1.00 → 0.55-0.67 — so the rung was charging its second term to the first one; `terms` is now a
template parameter and the kernel dispatches `grouped_gemm_inplace_body<1>`/`<fp4_term_max>`, which restores 79
registers and 0.8866-0.9660. And the residual plane's reservation left **main red on `zig build test-cpu`** for
three hours (three arena expectations still held the pre-split byte counts); `ad9b444` is those expectations,
with the deltas named (+41,279,488 B on the sliced arms, +17,022,976 on the whole-chunk arm).

**Gate status, stated rather than implied: `tools/gate.sh` → tier FULL is NOT green on this tree.** Four runs:
two died on the gate's own environment registry (the new `INFERNO_MOE_ACT_DUMP`/`_FIXTURE` names, fixed in
`0d47a1e`, `cargo test -p inferno-host --lib` green afterwards), one died because the lane exported
`INFERNO_GPU_WAIT` into the gate's own cargo step (a harness leak, not a defect), and the fourth was still in
the real-checkpoint suite at the 1,300 s cap after passing every earlier step — `zig fmt`, both core builds, the
ABI diff, **`zig build test` with guard bands on**, `cargo fmt/build/clippy/test`, and the real-checkpoint
`gpu-support` shard (127/130, 3 skipped) and `load_conformance`. What it did not reach is the remaining
`real_*.rs` files, which the 16 k and 4 k forwards above exercise directly. **The gate owes one clean run.**

