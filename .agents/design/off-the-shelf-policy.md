# Policy — clean-room from basalt, off-the-shelf allowed if provably optimal

**User direction (2026-12-04):** *"I want to keep a safe distance from the basalt implementation details, but off-the-shelf components might be in play if
they are provably optimal."*

## 1. What basalt may be used for
Exactly two things:

1. **An existence proof.** A measured rate on this hardware says "this level is reachable on 4× 5060 Ti". That is legitimate and valuable — it is how the 107.4 tok/s
   bar was set.
2. **A measurement source.** Its published numbers (`pp4.md`, `basalt-server.log`) quoted with their command and scope.

**What it may not be used for:** mining `~/opt/basalt/git/include/...` for design — tile shapes, block sizes, kernel structure, dispatch layout. We do not read their
implementation to copy it. If a claim needs their internals to be true, the claim is restated as "achieved X on this hardware" with the number only.

Reason, in order: it is their design, it is not ours to take, and a number with a scope is worth more to us than a structure without one.

## 2. What "off-the-shelf" means, and what "provably optimal" must show
Allowed: cuBLASLt / cuBLAS (BF16, FP8), CUTLASS block-scaled NVFP4 for sm_120, cuDNN / FlashAttention-class attention kernels, and equivalents — on their own
licences, evaluated on **our** shapes and dtypes.

"Provably optimal" is a **measurement, not a reputation**, and a component earns it only with all four:

1. **Measured on our exact shape** — M, N, K, dtype, layout, at the chunk/batch we actually run.
2. **A stated roofline** — bytes/s if the family is HBM-bound, TFLOP/s at the correct MMA kind if compute-bound, with the peak named.
3. **A gap that is explained**, i.e. the achieved fraction is stated and the residual is attributed (tile quantization, padding, tail, occupancy) rather than hand-waved.
4. **Bit-exactness or a dtype-derived tolerance** against `core/src/ref/` or the manifest, with the tolerance's reason — never a blanket 1e-6, never "it's a library".

A component that fails (4) is not a candidate at all: our whole correctness budget is built on the reference oracle.

## 3. The one constraint that outranks convenience
**I-075 closed "no repack, ever".** Our MMA reads the checkpoint's packed slab in place, bit-identically. So an off-the-shelf kernel is only usable if it accepts
that layout **as-is**; if it needs a repack, that is a hard structural finding to report, not a step to work around.

## 4. How a claim enters the record
Every off-the-shelf adoption carries: the component and version, the shape, the measured rate and the roofline it is divided by, the validation (id list + hash, or
tolerance + reason), and the commit. **A rate whose scope is unstated is not evidence** — per rank vs aggregate, per token vs per window, resident vs per-token.

## Candidate ranking, from the user's own measurement (2026-12-05)
> "try cuDNN, that's the fastest for qwen 27b tp4 sglang vs flashinfer, cutlass, and triton"

So for **this model family at TP4**, the measured order is **cuDNN > FlashInfer > CUTLASS > Triton**. Start from that rather than from a guess, and use the
others as controls so the ranking is confirmed on *our* shapes rather than inherited.

Two consequences that the policy's own tests impose:
- **A ranking is per-shape.** A kernel tuned at `N=10240` may lose at `N=2560` (dense TP=4 splits N four ways). Price at least one `[2560×2560]`-class shape as a TP4
  proxy and say whether the order holds there.
- **cuDNN's fused scaled-dot-product attention is in scope**, not just GEMMs. Our attention path is hand-written MMA too, and it is the same "GEMV heritage"
  argument — `attn_prefill_mma` is 581 ms and has never been priced against a fused kernel.

And the G1 question is unchanged: quote `tools/invariants.py` on whether linking `libcudnn`/`libcublas` from `hw/` keeps "core is dependency-free" true, rather than
asserting that a link is not a source dependency.
