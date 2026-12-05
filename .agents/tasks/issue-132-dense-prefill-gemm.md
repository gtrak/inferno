# I-132 — the dense FP8 path at prefill: 8,471 ms = 30 % of device time, ~28× off its roofline

## The map (100 % coverage, stage 93, chunk 4,096, 28,151 ms of kernels)
| family | ms | % device | launches | ms each | grid |
|---|---:|---:|---:|---:|---|
| `ew_hyper_mix_bf16` | 12,466.6 → **5,414.3 (stage 94, tiled)** | 44.28 → 25.70 | 97 | 128.52 → 55.82 | 4096×1 → **512×1** |
| **`gemv_fp8_rows_tiled_f32x`** | **4,517.2** | **16.05** | 756 | 5.98 | 256×8…80 |
| **`gemv_fp8_rows_tiled`** | **3,953.9** | **14.05** | 108 | 36.61 | 256×80…320 |
| **`gdn_prefill`** | **3,384.1** | **12.02** | 36 | **94.00** | **48×1** |
| `moe_grouped_dequant_hmma` | 1,506.2 | 5.35 | 4,488 | 0.336 | — |
| `attn_prefill_mma` | 581.1 | 2.06 | 3,072 | 0.189 | 24×1 |
| `ple_project_bf16` | 491.2 | 1.74 | 2 | 245.59 | 4096×5 |
| `indexer_project` | 398.8 | 1.42 | 12 | 33.23 | 4096×5 |

**The two dense families are 8,471.1 ms = 30.1 % of device time and 26.4 % of the wall.** The dense path is 3.55 GB of FP8 weights read per token, so at a 4,096-token chunk the
work is ~29 TFLOP; at FP8's measured peak that is **~300–600 ms**, against **8,471 ms measured — 14–28× off**.

## Scope — same treatment that just worked on hyper
1. **Tile M (tokens) inside the block, weight-stationary**, for `gemv_fp8_rows_tiled_f32x` and `gemv_fp8_rows_tiled`. Stage 94 is the reference: grid `4096×1` → `512×1`, 8 tokens
   per block, **2.3× and 0 ulp bit-identical because the per-output FMA order was preserved**. Aim for **32–64 tokens per block**, which is where the roofline lives.
2. **Keep the accumulation order per output row** — that is what made stage 94 bit-identical, and it should be achievable again (the contraction dimension is unchanged; only the
   token dimension moves into the block).
3. **Check the `..._f32x` variant separately** — it is 756 launches at 5.98 ms and may be a different shape (q-split / pair kernels); say what it is before changing it.
4. Report the grid, tokens/block, ms and **% of the FP8 roofline** (stage 89 measured **81.2 % of peak at M=1024** is achievable).

## Acceptance
- Per family: **ms, grid before/after, tokens per block, % of roofline**.
- **Bit-identity where achievable** (it was on hyper, by preserving the order); if not, KL at 2,048 with chunk stated and ids exact — **KL is the gate, bit-identity is the diagnostic**.
- Wall at chunk 4,096 against **6.094 ms/token = 164.1 t/s** (stage 94), same id list `925e9008f57ca325`, `--warmup 12`, chunk and burst stated.
- Both gates. Any new env var must be **registered in `host/src/config.rs`** — the I-102 scan will fail the gate otherwise (it has caught four so far).

## Rules
Two measurement runs then report; one family per run so each number is attributable. Pin `INFERNO_DEQUANT_PREFILL=1` and `INFERNO_CHUNK_TOKENS=4096`. Do not touch the expert kernel, GDN, the fetch, placement or the chunk policy.
