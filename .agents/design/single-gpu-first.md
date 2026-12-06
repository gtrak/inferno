# Pivot: single-GPU structure first. TP4 and library GEMMs are parked, with re-entry conditions.

## Why (the user's call, and the arithmetic agrees)
Per token, on the shipped tree, on **one** card:

| regime | ours | baseline | deficit |
|---|---:|---:|---:|
| prefill | **11.30 ms/token** (88.48 t/s) | basalt 1,755 t/s = 0.57 ms | **20×** |
| decode | **70.73 ms/token** (14.1 t/s) | basalt ~100 t/s = 10 ms | **7×** |

**Decode is 6.3× slower per token than prefill, and it should be the other way round**: one decode step touches ~10.6 MB of weights plus a KV row, where a prefill
token amortises the same weights over 4,096 rows. So decode's deficit is the *larger* structural failure and it is entirely single-card.

Multiplying a weak structure across four cards multiplies the weakness: TP4 at 88 t/s buys ~300 t/s and still loses to 1,755. A library GEMM cannot fix a shape
problem whose real cause is that the expert family runs a **GEMV because W4A4 is refused** — the library refuses the same dtype pair (`MIXED_AB` unsupported).
**Both postponed tracks were compensating for structure, not replacing it.**

## What "the right basic structure" means, as six checkable properties
1. **One dispatch authority.** Host issues **O(1)** launches per forward. Today: **87,179 launches per 4,096-token forward**, and **host-blocked 5.25 → 6.84 ms/token,
   linear in tokens**. Property: the host's per-forward work is independent of token count and of layer count.
2. **One tiling family, M-aware.** A single GEMM kernel with an `M=1` fast path and an `M≥64` tile path. Today: **eight bespoke GEMV-derived families**, each capped by its
   shape at 2.6–10 % of the library's rate.
3. **Quality-clean tensor cores by construction.** The two-term hi/lo activation split (`_f32x`, keeps **~2⁻¹⁷** of the operand) generalised to the expert and dense paths, so
   tensor cores become available **without** W4A4 or W8A8 — both refused on measurement. This is the structural answer to "fast but lossy", and it already exists for one family.
4. **Decode at its byte floor.** ~10.6 MB/step at ~600 GB/s effective = **~18 µs of bytes**; we are at 70.73 ms. The gap is dispatch and kernel-count, not bandwidth.
5. **262k on one card, with a stated budget.** We are ~1.03 GB short today with layer-sharded KV as the planned fix; layer sharding is TP4-flavoured. Single-GPU needs the
   budget written down: weights + experts + KV + arena + scratch ≤ 16.6 GB at 262,144 tokens, and the largest term named.
6. **No env-var-dependent shipping.** Every default is either **on-and-gated** or **off-with-a-cited-refusal**, and a test asserts that a flag with a measured win cannot silently
   be default-off. Tonight's confusion — the board quoting an opt-in arm as shipped for five stages — is this property missing.

## Order of work
1. **Noise floor** (lane DJ, running) — property 3's precondition: which arms are numerically shippable at all.
2. **Two-term split generalised** to the expert path (63.2 % of the prefill wall) and dense, so property 3 holds.
3. **Dispatch consolidation** — property 1. This is the structural item the copies pointed at.
4. **Decode** — property 4, and on the evidence the largest single-card deficit.
5. **262k budget** — property 5, written down and checked against the arena.
6. **The flag-discipline test** — property 6, cheap, and it stops the campaign from repeating tonight.

## Parked, with re-entry conditions
- **cuDNN / cuBLASLt (I-138).** Re-enter when **property 2 and 3 hold** — i.e. when the projections are one M-aware family with a quality-clean operand. Then a library is a
  drop-in comparison against a fair yardstick instead of a rescue. Findings kept: `MIXED_AB` unsupported; cuDNN fused SDPA 6.55× on dense causal; cuDNN GEMM numbers are
  fake (buffer untouched); FP8 GEMM is provably bit-identical to `ref/`; G1 permits the link; the stage-89 peaks were 3–4× too generous
  (`.agents/design/peak-rebase-2026-12-05.md`).
- **TP4 / EP (I-097) and layer-sharded KV (I-042).** Re-enter when **one card is within ~2× of a defensible roofline**. Until then four cards would produce a number that
  measures the structure rather than the parallelism.
