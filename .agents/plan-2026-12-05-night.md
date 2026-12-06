# Night plan — 2026-12-05/06. The 10× is in copies, not kernels.

## What the day established, in three numbers
1. **Host-blocked copies are 46–84 % of the prefill wall** — 5.38 / 13.18 / 26.90 / 56.00 s at chunk 1,024 / 2,048 / 4,096 / 8,192, i.e. **5.25 → 6.84 ms/token, linear in
   tokens**. At 8,192, `route_ids` alone is **54.65 s of 56.00 s** (48 copies, 1.14 s/layer), with `selection_lists` moving **576 MB**. **This is why the chunk curve is flat**
   and it is 4.6× at chunk 4,096.
2. **Kernels are 16.5× off the compute roofline** (49 TFLOP → 1.07 s; we spend 17,628 ms) because every dense family is a **GEMV shape** — I-006b's prefill GEMM was planned
   and never shipped; tensor cores were bolted into the GEMV instead (stage 89: a real GEMM reaches 84.5 % of peak, ours 3–20 %).
3. **The shipped default is 87.6 t/s**, not 190.55 — that required `INFERNO_CHUNK_TOKENS=4096` pinned. 127.4 at 4,096. And every number is at **context 4,096**
   (`perfbench.rs:135`), 4× shorter than basalt's reference point and 64× shorter than the target.

## The disease, named
Decisions derived from the **validator** that became the **product** (`run-log.md:778`: "built to validate numbers, not to run fast"):
host-in-the-routing-loop → per-expert dispatch → GEMV shape → stale chunk default. **The GEMV is the symptom.**

## GPU discipline (non-negotiable, after three failures)
**Every real-checkpoint run and every gate goes through `tools/gpu-lock.sh <cmd>`.** It takes an exclusive `flock` and **refuses** if any card shows >1 GiB used. If it exits 67,
another lane holds the box — wait and retry, never measure beside it. This exists because stage 100's five `kernels.moe.*` failures were a co-tenant's memory, not a defect.

## Legs

### A — DG (slot-4, running): price cuDNN, then cuBLASLt
Seven shapes × M = 1,024/2,048/4,096 + **cuDNN fused attention against `attn_prefill_mma`'s 581 ms**; user's ranking is cuDNN > FlashInfer > CUTLASS > Triton at TP4.
Acceptance: TFLOP/s and % of peak per shape, per-row scale post-pass itemised, `ref/` comparison with tolerance **and reason**, G1 verdict **quoted from `tools/invariants.py`**,
a `[2560×2560]` TP4-proxy shape. **A priced refutation is as good as a win.**

### B — DH (slot-1, new): delete the host routing readback — the 4.6×
**The biggest item on the board and it is already measured.** Scope, in order:
1. **Census the copies**, one row per copy site: bytes, copies/layer, *who consumes it*, and **removable / needs-a-device-substitute / genuinely-host-work**. `route_ids` (48×1.14 s),
   `selection_lists` (576 MB), `selection_index` (4,608 copies = 562 per 1k tokens), `selection_mask`, `argmax_index`. Cite the consumer of each in `core/src/model/exec.zig`.
2. **Remove the biggest removable one** end-to-end. The grouped-MMA path (`moe_grouped_dequant_hmma`) already work-queues **on device**, so the suspicion is that most of
   this is **vestigial** — kept because the arena and the audit were built around it.
3. **Measure at chunk 4,096** against **32,158 ms / 7.851 ms/token** (DF, current main) and **24,961 ms / 6.091** (stage 94, unexplained 29 % — do not assume which is correct;
   report both). Wall + ids exact + gated KL arms.
**Acceptance: the census table, and either a measured wall drop or a named reason each site must stay. No gate needed to report the census — it is the deliverable even if no
copy can move tonight.**

### C — DI (slot-3, new): the regime question
Our headline is at context 4,096; basalt's 1,755 is at 16 k; the target is 262,144.
1. Prefill **4,096 tokens at context 4,096 / 16,384 / 65,536** — ms/token, kernel map, copy-site totals. **Does the 4k ranking survive at 16k?** This decides whether the night's
   other work is even aimed at the right regime.
2. **Bisect the 29 %**: chunk 4,096 pinned, `e990a2a` (stage 98) vs current main, identical env, two runs each. Name the culprit or report that stage 94's number was measured
   under something unstated.

### D — me (no GPU): the free 45 %
Flip the chunk default once DF's curve is in and its gate is green, via `tools/gpu-lock.sh`. One line, 87.6 → 127.4 t/s.

## Order of value
**B (4.6×, measured) > A (up to 10× on 78 % of kernels, unpriced) > D (1.45×, free) > C (tells us if any of it is pointed at the target).**

## Morning report
One page: the copy census, the cuDNN table, the 29 % verdict, the context sweep, and what shipped. Every wall number with its id count, FNV-1a-64 hash, chunk and context.

## Leg A verdict (DG, landed): the hammer is blocked by our own policy, not by our kernels
**Priced refutation, in three sentences.** cuBLASLt reaches **194.8–205.8 TFLOP/s FP8** and **54.1–56.5 BF16** on our exact shapes (in-place `[N,K]`, no repack) —
so **stage 89's 45.9/32.9 "peaks" were 3–4× too generous and every "% of peak" in the run-log is now re-based downward** (our FFMA tile is **2.6 %**, not 11 %; **38×** behind,
not 10×). But those rates need **matched dtype pairs**, and ours is FP8 weight × BF16 activation: **`CUBLAS_STATUS_NOT_SUPPORTED` for `MIXED_AB=1` at all seven shapes.** The
fast path therefore requires either **W8A8** (refused on quality) or **widening dense weights to bf16** (+3.55 GB, a repack I-075 forbids). **The hammer is real and our
quantisation policy is what blocks it.**

**Bonus findings that are decision-ready now:**
- **cuDNN fused SDPA: 7.3917 ms/layer at seq 4,096 vs `attn_prefill_mma` 581.1 ms per chunk → 6.55×, 492 ms saved.** Gated on a ruling: our attention is **sparse**
  (indexer budget 2,048 + partial rotary), cuDNN takes dense causal Q/K/V, so the selector must become an unpriced gather or be dropped. **6.55× is an upper bound and 0 until
  someone rules.**
- **cuDNN's GEMM numbers are fake** — every execution leaves the destination buffer untouched (a `0x7e` prefill survives). DG refused to quote them. Do not inherit them.
- **FP8 GEMM is provably bit-identical to `ref/`** — an E4M3×E4M3 product has ≤8 significant bits and is exact in f32, so no accumulation order can change a bit
  (0/655,360 mismatches). **BF16 needs a tolerance**: 2.325e-6 against the f32-accumulation bound 1.148e-4.
- **G1: tested, not argued** — adding `library.linkSystemLibrary("cudnn")` to the core static lib still prints `invariants ok` (exit 0), then reverted. "Dependency-free" as the
  gate defines it is about **Zig package dependencies only**. Loophole worth knowing: `cudnn…`/`cublasLt…` do not match the `cu[A-Z]` regex, so only the docstring confines them.

## Three decisions waiting on the user (not mine to take)
1. **The link** — `libcublasLt` from `hw/`. G1-clean per the gate's own check, but it is a new dependency.
2. **The dtype arm** — W8A8 (refused on quality) **or** dense weights widened to bf16 (+3.55 GB, repack I-075 forbids). **Without one of these, no library can serve the dense
   family at all**, and the 38× stays.
3. **The selector** — dense SDPA + gather (unpriced memory pass, 6.55× before it) vs sparse attention kept as-is.

**None of the three blocks tonight's work.** Copies need no policy decision, which is why that lane is the right one to be running.
