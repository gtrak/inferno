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
