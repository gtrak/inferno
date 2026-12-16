# Hyper two-term on layers 0–11 becomes the default — T=66 KLD 0.05461 (bar 0.05568)

2026-12-16 11:50. `core/src/model/exec.zig`: `hyperSingleForLayer` returns false (two-term block)
for layer indices `0..11` when `INFERNO_HYPER_SINGLE_TWO_TERM` is unset; the env var replaces the
list (an empty value = all one-term, the pre-2026-12-16 default); `INFERNO_HYPER_SINGLE=0` still
forces two-term everywhere.

## Why layers 0–11 (T=512, 100 chunks, default fp4x2 base, ctl 0.05522)

| config | KLD mean | Δ vs ctl |
|---|---:|---:|
| ctl (all one-term) | 0.05522 | — |
| `HYPER_SINGLE=0` (two-term everywhere) | 0.05456 | −0.00066 |
| `HYPER_SINGLE_TWO_TERM=0..11` (on the bf16 base: 0.05494 → 0.05464) | | **−0.00030** |
| `=12..23` | 0.05523 | +0.00001 |
| `=24..35` | 0.05574 | +0.00052 |
| `=36..47` | 0.05552 | +0.00030 |

The quarter effects are not additive with the full revert; only layers 0–11 pay.

## The gate at the recorded condition (T=66, 100 chunks, current tree)

| config | KLD mean | top-1 | ln(PPL/base) | vs bar 0.05568 |
|---|---:|---:|---:|---|
| all one-term (old default) | 0.05613 | 92.11 % | 0.00591 | 0.00045 outside |
| **layers 0–11 two-term (new default)** | **0.05461** | 92.24 % | 0.00569 | **0.00107 inside** |
| `HYPER_SINGLE=0` | 0.05475 | 92.26 % | 0.00533 | 0.00093 inside |

The arithmetic changes for layers 0–11 only, so the ROW-DIGEST leaves `58d29f013e3f87df` (KLD is the
gate, AGENTS rule 19). Wall cost: ~+195 ms expected (12 layers × 2 reads × ~8 ms on rank 0, the max
rank) — measured by the parent's next wall arm; `tools/longwall.sh q-l0-11`.

## 15:00 — the default narrows to layers 0–5: T=66 KLD 0.05495 (0.00073 inside), wall 3,968.759 ms

The T=66 arm for a six-layer list ran 14:14–14:55 in the main tree
(`INFERNO_HYPER_SINGLE_TWO_TERM=0,1,2,3,4,5`, 100 chunks, `/tmp/kld-q4/t66_l0_5`):

| config (T=66, 100 chunks) | KLD mean | top-1 | ln(PPL/base) | vs bar 0.05568 |
|---|---:|---:|---:|---|
| all one-term | 0.05613 | 92.11 % | 0.00591 | 0.00045 outside |
| **layers 0–5 two-term (new default)** | **0.05495** | 92.24 % | 0.00418 | **0.00073 inside** |
| layers 0–11 two-term (previous default) | 0.05461 | 92.24 % | 0.00569 | 0.00107 inside |

So layers 6..11 were worth 0.00034 of the margin; layers 0–5 alone still clear the bar.
`hyper_two_term_default_layers` 12 → 6 (`core/src/model/exec.zig`, `335cee0`); gate in
slot-15 `--core-only` exit 0 (276 s, guard bands on). No third arm was needed.

**Wall (`WALL_TREE=slot-15 tools/longwall.sh l0-5-default`, 6 samples + 12 warm-up, load
1.09, split 13/26/36): 3,968.759 ms = 4,128 t/s** (p10 3,966.368 / p90 3,971.286) against
**3,976.454 ms** for 0–11 at the same split — **−7.7 ms**. Per-rank compute 2,685.3 /
2,788.5 / 2,344.1 / 2,579.1: rank 0 fell ~104 ms (six fewer two-term layers on its 13), and
rank 1 is now the max rank instead of rank 0.

**Split candidate priced with the same arm** (`INFERNO_SPLIT_RANGES=13,25,36` = 13/12/11/12,
load 0.42): **4,098.935 ms = 3,997 t/s** (p10 4,095.378 / p90 4,101.173) — **+130 ms worse**.
Per-rank compute 2,686.2 / 2,482.0 / 2,905.3 / 2,589.4: layer 25 is a heavy layer (rank 2
cold fetches 1,844 slabs / 5.10 GB against 152 / 0.42 GB at 13/26/36), so handing it to rank 2
makes rank 2 the max rank by 220 ms. The split stays **13/26/36**; the balance did move on
paper (rank 1 now max) but the only candidate that shortens rank 1 puts rank 2 over.

A first run of the wall arm at 15:04 was **voided** by the harness
(`code=fingerprint-changed: load_average.one changed: 3.230 -> 2.680`, the decay of the gate
build's load), so both quoted numbers above were taken on a settled box (load 0.42–1.09).
