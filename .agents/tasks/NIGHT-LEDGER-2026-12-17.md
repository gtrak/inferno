# NIGHT LEDGER — 2026-12-17

Plan: `.agents/tasks/NIGHT-PLAN-2026-12-17.md`. Start state: wall 3,625.008 ms (4,520 t/s,
split 13/13/10/12), digest `0fbd2d6b82aea526`, KLD T=66 0.05482 (0.00086 inside).

## 04:17 — the large-prompt cliff was the split default; default back to 14/12/10/12 (`a5edc43`)

**232k curve on the shipped tree (`--scenario curve --prompt-tokens 232448 --warmup 1
--samples 6`, chunk 8,192, walk 2,048, evict mass, `INFERNO_CHUNK_TOKENS=16384`): voided on
`load_average.one` jitter (other sessions on the box), but the per-chunk medians are tight
(7 samples, ±1 %) and say:**

| context | 16k | 65k | 131k | 196k | 229k | avg |
|---|---:|---:|---:|---:|---:|---:|
| 13/13/10/12 (default then) | 3,295 | 3,245 | 3,178 | 3,011 | **1,975** | — |
| **14/12/10/12** | **3,419** | 3,391 | 3,326 | 3,269 | **3,204** | **3,254** |
| 159b406 (12-15, 14/12/10/12) | 3,221 | 3,222 | 3,157 | 3,102 | 3,082 | 3,123 |

- **Cause**: rank 1 on 13 layers = 6,656 tier slabs against a 3,904-slab pool (+480 hot =
  66 % of the tier); at deep context its working set outgrew the pool — cold PCIe moves
  1,096 slabs (3.1 GB) @16k → 5,420 slabs (15.0 GB, miss 139 % of the pool) @229k, while
  ranks 2/3 stayed flat (~300 slabs, 0.8-1.0 GB). With 12 layers on rank 1 (6,144 slabs)
  the curve is flat (−6.3 % 16k→229k instead of −40 %).
- **Cost on the 16k chunk-16,384 wall**: 3,625.008 ms (`q-final`, 13/13/10/12) →
  **3,690.037 ms = 4,440 t/s** (`q-split14`, 6+12, load 1.14; per-rank compute 2,743.7 /
  2,510.2 / 2,300.8 / 2,528.3, max = rank 0). 13/13/10/12 stays as
  `INFERNO_SPLIT_RANGES=13,26,36` for the short-chunk arm.
- Default flipped (`a5edc43`), test expectations fixed (14/12/10/12), `zig build test-cpu`
  green, `cargo build --release` at 04:07. Curve on the new default (04:07 run):
  **71,439.8 ms = 3,254 t/s average** (both samples 3,254 / 3,249), 16k 3,419 → 229k 3,204.
- Also noted: the curve is chunk 8,192 (half the pinned 16,384) so its 16k reading (3,419)
  is under the 16k chunk-16,384 wall (4,440) by the 4-vs-8-slice fill — the curve comparison
  is like-for-like only against the earlier curves.

## 05:00 — two lane results merged: GDN stage-D fusion 0.974× (negative), MoE store hint refuted + engine trace

- **GDN stage D product fusion (slot-15, note `c441415`/`3adb475`)**: 8 warps (both products per
  warp, shared state B hi/lo splits), 128 regs 0 spills, byte-identical — **slower**:
  `blocked` 23.01 → 23.63 ms = 0.974×, `blocked_col` 18.85 → 19.69 ms = 0.957×. Cut 31.5 % of
  block-wide stage-D instructions but halved active warps 16→8 at 1 block/SM; stage D is
  latency-bound. No code change.
- **MoE pair store hint (slot-17, `fa2b890` + note `ecc504a`)**: `__stcs`/`__stwt` on the down
  epilogue f32 product — SASS confirmed (`STG.E.EF` / `STG.E.STRONG.SYS`), FNV identical —
  max ratio **1.0069×** (< 1.03 bar) → refuted, no kernel change. The interleaved penalty is
  not an L2-pollution term.
- **Engine trace (real 16,384-token longwall forward, 8 slices, split 14/12/10/12, wall 3,694.998
  ms median / p10 3,691.126 / p90 3,704.325)**:
  - `moe_grouped_gemm_inplace_pair` **1,703.07 Σ4 = 60.3 % of routed_experts (2,824.80), 11.5 %
    of wall×4, 17.9 % of summed device**; down 734.21; combine 221.01; gather 135.18; quantize
    31.34. Per-launch pair: r0 241.89 / r1 **169.41** / r2 156.94 / r3 172.72 µs.
  - **The engine's pair per-launch (169.41 µs r1) equals the bench's pair-alone (170.16 µs, real
    route) — 1.005×**; the synthetic interleaved bench (188.5 µs) was over-pricing the
    sequence term — the engine does not pay it. The earlier 1.23×/1.053× "engine-vs-bench
    residual" is closed: the pair runs at its solo bench rate in the engine.
  - Tier on the recorded forward: r1 302 slabs / 0.83 GB moved, pool miss 7.7 % (warm) —
    ~0.5–0.75 GB on the other ranks; the rotating route bench is always-cold (221 MB > L2) and
    over-predicts.
