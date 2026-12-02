# I-074 — stage B1: fragment-order slots, a fragment GEMV that keeps decode bit-identical, and a cached repack

## Where stage A left it (merged, gate green)
- Repack proven: **byte-identical** (2,764,800 B slab == fragment, fits the tier's 2,768,896 B stride), 376 µs/expert, round trip **3.176e-7**
  against a `sqrt(K)·2⁻²⁴ = 3.0e-6` band.
- Throughput at M=448: GEMV **0.73 TFLOPS** vs MMA **96.6 TFLOPS** = **132×**, 50.3 % of a 192.0 TFLOPS in-run peak.
- **Refuted**: a tier slot holds ONE layout, and decode reads the checkpoint layout row-major in place, so "repack the slot" and "do not touch
  decode" cannot both hold. Also `quantize_activations_nvfp4` takes **bf16** while the forward's `stream_in` is **f32**.
- Load-cost: an uncached repack is ~1.4 GB/layer, i.e. seconds per chunk. It must be cached per (layer, expert).

## The decision (mine, recorded here so it is not re-litigated)
**Option (b): slots become fragment-order, and decode gets a fragment-order GEMV.** Rejected: (a) decoding on the MMA with M padded to 64 —
it forces W4A4 activation quantisation onto the hot path and moves decode's numbers for a phase that is bandwidth-bound, not compute-bound;
(c) a transient per-layer second copy — 1.4 GB/layer against a pool that does not have it.

Rationale: (b) keeps **decode numerically identical** (a bit-identity requirement below, not a tolerance), so the only quality change in the
campaign is prefill's W4A4, which is measured on its own. One layout everywhere, no second copy, no VRAM growth.

## Scope
1. **Fragment-order slots.** Repack into the slot the tier already reserves: hot slabs at load, cold slabs inside `fillTierSlab` on fetch. A
   counter must prove **exactly one repack per slab** — a second repack of the same slab is a defect.
2. **`gemvFragmentRows`** — a GEMV that reads fragment order, used by decode. Acceptance is **byte-identical logits** against today's path on a
   real prompt: same bytes, same summation order, so exactness is achievable and is the bar.
3. **f32→NVFP4 activation quantiser.** `quantize_activations_nvfp4` takes bf16; add the f32 variant. If instead you route through bf16, that is
   **one extra rounding** — state it and measure its cost, do not slip it in.
4. **Wire the MMA for one expert at prefill M** behind a flag, so the win is attributable before grouped dispatch exists.

## Acceptance
1. **Decode byte-identical** to today (`real_pool_split` ids exact, prompt A, and a logits byte-comparison for one step). Not a tolerance.
2. Repack counter: one per slab, hot and cold, across a prefill chunk and a decode burst.
3. Prefill expert family through the MMA: **MAC/s and % of peak**, at the real per-expert M (~8.75 at a 448-token chunk, padded to 64), with
   the GEMV number beside it. Note that stage A measured M=16 N=10240 at **35.09 TFLOPS = 18.3 % of peak**, so expect the real-M edge, not
   the 132×.
4. **Quality**, because prefill is now W4A4: top-1 **5/5**, scale in **[0.5, 2.0]**, mean **KL <= 1.0**, natural text **>= 8/10 at the same
   chunk size**, with the W4A16 numbers beside it and ids reported. If quality fails, stop and say so.
5. Both gates. If wireless adapters fire and the box is quiet, a prefill wall number is welcome but not required.

## Do not
Do not pad decode to M=64. Do not accept a second copy of the weights. Do not weaken the decode bit-identity to "close". Do not merge two
changes.
