# Plan: beat basalt on quality AND perf (2026-12-16 01:10)

Written after the MoE token-fragment fix (`0ad38f6`, default back on) and the per-component KLD
attribution sweep (6 arms, 100 chunks, `--kld-t 512`). Rule 40 order unchanged: (1) prefill,
(2) decode, (3) production.

## 1. Where we stand

| | ours | basalt | ratio |
|---|---:|---:|---:|
| 16k wall (warm, walk 2,048, split 14/12/10/12) | **4,070.265 ms = 4,025 t/s** | 4,164 ms = 3,934 avg | **1.023x** |
| ... their steady | | 3,437 ms = 4,767 | 0.844x |
| ... their tail | | 2,979 ms = 5,500 | 0.732x |
| 232k curve (avg) | 3,123 t/s (at `159b406`) | 3,882 avg | 0.80x |
| KLD mean, T=66, 100 chunks | **0.05613** | 0.05568 | **0.00045 OUTSIDE** |
| top-1 / ln(PPL/base) | 92.11 % / 0.00591 | 92.26 % / 0.00491 | |

The T=66 measurement is on `159b406` (same arithmetic as HEAD); at T=512 the same tree reads
0.05522, so the T=66 − T=512 offset on this tree is **+0.00091** (bar at T=512 ≈ 0.05477).
The cheap 4-chunk T=512 probe reads 0.07743 (top-1 93.92 %) — it is a bisect tool, not a gate.

## 2. Per-component quality attribution (T=512, 100 chunks, Δ vs control 0.05522)

| knob | KLD mean | Δ vs ctl | wall price of the knob (on → off) |
|---|---:|---:|---|
| `ctl` (shipped defaults) | 0.05522 | — | — |
| `INFERNO_HYPER_SINGLE=0` (two-term hyper read) | 0.05456 | **−0.00066** | **+431 ms** full (4.5 ms/layer-app; 96 apps) |
| `INFERNO_EXPERT_MMA=bf16` | 0.05494 | **−0.00028** | **~+12 ms** (wall wash, 0.3 %) |
| `INFERNO_ROUTER_HMMA=0` (ffma router) | 0.05564 | +0.00042 | worse quality AND slower — keep bf16 |
| `INFERNO_DENSE_INT8_MMA=0` | 0.05522 | 0.00000 | keep the faster path |
| `INFERNO_DENSE_HMMA=0` | 0.05522 | 0.00000 | keep the faster path |

Implied all-bf16/ffma baseline: 0.05470. The shipped tree spends 0.00052 of its 0.00046+margin
on the two arithmetic trades above (hyper single-term, expert fp4x2).

## 3. Quality leg — close 0.00045 at the lowest ms price

1. **`INFERNO_EXPERT_MMA=bf16`** — −0.00028 for ~+12 ms. Cheapest buy-back on the board by 20x.
   Measure the exact wall (an arm) and the KLD at T=66.
2. **hyper single-term per layer** — 96 layer-applications (48 layers × attn/mlp read), additive on
   both axes: ≈ **0.0000069 KLD and ≈ 4.5 ms per layer-app**. Buying the remaining −0.00017 costs
   ~25 of 96 ≈ **+110 ms**. (The full revert is +431 ms for −0.00066 — the per-layer split buys
   the same margin at a quarter of the wall if the per-layer price is flat; measure the per-layer
   price first, it is not guaranteed flat.)
3. Total: **+~124 ms** for both → 4,194 ms = 3,907 t/s — *below* basalt's 3,934 average unless the
   perf leg pays for it first. That is the whole point of pairing the two.
4. Gate: a **T=66 100-chunk run** on the final tree (40 min). Record the number; the T=512 sweep
   is the fast instrument, T=66 is the quoted condition.
5. Optional beyond the bar: per-layer precision allocation (rule 35 — spend precision where KLD
   costs least) — only after the bar is met.

## 4. Perf leg — pay for the quality and close the gap to their steady/tail

Every item below is KLD-free (byte-identical digest or shape-preserving) unless marked.

| region | ours Σ /stage | theirs /stage | gap/stage | lever |
|---|---:|---:|---:|---|
| GDN family | 757 | 417 | **+340** | scan instruction-issue bound (2.33x its floor); projections fold-bound (fold-free 1.25–1.35x, **−400 ms Σ**, names a weight format + KLD arm) |
| hyper read | 515 | 282 | **+233** | remaining term is 1/M (VRAM-bound): M=64 needs 2.95 MB, 413 KB headroom; occupancy capped by mixv |
| routed MoE | 720 | 651 | +69 | 1.11x, level with basalt; token-fragment fixed (4,070.265 ms); gather/quantise ALU |
| QSA proj + attn | 435 | 371 | +64 | attention 1.19x (`attn_prefill_rows` 1,119 Σ); head plane done |
| router / shared / PLE | 151 | 102 | +49 | crumbs: 2.50x / 1.34x / 1.36x |
| indexer | 123 | 297 | −174 | we win 0.41x |

Targets: from 4,070 ms, their steady is −633 ms and their tail is −1,091 ms; the per-region gap
totals **+755 ms/stage** (Σ basis), so closing the whole table lands at ≈ their steady.

Sequencing:
1. **KLD-free first** (no margin needed): QSA attention (`attn_prefill_rows`), GDN scan, crumbs —
   digest + gate only; each is an arm with a written prediction.
2. **Re-measure the 232k curve** on the fixed tree and attack the sustained rate (their steady/tail
   is cross-chunk overlap we do not do yet; our curve was 3,123 t/s avg at 0.80x).
3. **The fold-free GDN projection** (−400 ms Σ, 1.25–1.35x) is an arithmetic change: price its
   ΔKLD in the same budget as §3 — do not spend margin already owed.
4. **Re-open the split** after the kernels change (14/26/36 was closed until then;
   `tools/split-quick.py` is the tool, one forward prices all 16,215 splits).

## 5. What "beat on both" means, in numbers

- **Quality**: T=66 100-chunk KLD mean ≤ 0.05568 with top-1 ≥ 92.26 %.
- **Perf**: 16k wall ≤ 3,437 ms (4,767 t/s) to beat their steady, ≤ 2,979 ms (5,500 t/s) to beat
  their tail; and since the quality leg costs ~124 ms, the perf leg must close ≥ 124 ms + the gap.
- Every step commits green: gate (`--core-only` + `--rust-only`, known red `real_layers.rs:1373`),
  digest noted, KLD number with its T when arithmetic moved.
