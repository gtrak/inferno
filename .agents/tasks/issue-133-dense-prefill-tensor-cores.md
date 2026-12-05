# I-133 — dense prefill is FFMA, not tensor cores: 8.1 % of FP8 peak. Use the expert kernel's trick.

## What the null established (stage 95, lane CZ — two changes tried, both lost, both reverted)
**The dense families were already token-tiled at 16.** Stage 93's grid (`256×80…320`) is the *tile*, not a token-in-grid pathology — the opposite of the hyper family, which was genuinely
one-token-per-block. Tiling to 32 tokens moved family time −2.3 % overall but **+10.6 % on `n=10240`, −22.8 % on `n=2560`, +10.5 % on `n=6144`** — shape-dependent, no win.

| | `gemv_fp8_rows_tiled` | `gemv_fp8_rows_tiled_f32x` |
|---|---|---|
| activation → output | BF16 → BF16 | **f32 residual stream** → f32 |
| launched by | GDN `in_proj_qkv [10240×2560]`, `in_proj_z`, `out_proj` — 36 each | attention q **576** (`[256×2560]` per head-half), k/v 24, shared gate/up 96, shared down 48, o_proj 12 |
| useful FLOPs / chunk | 14.69 TFLOP → **3.71 TFLOP/s = 13.4 % of f32-FFMA peak, 8.1 % of FP8 peak** | 6.83 TFLOP → **1.51 TFLOP/s = 5.5 % / 3.3 %** |
| tokens/block | **already 16** | **already 16** |
| registers / blocks per SM | 84 → **3 blocks/SM** | 80 → **3 blocks/SM** |

**So the two dense families are 8,471 ms (30 % of device) because they do FFMA with 3 blocks/SM of occupancy — not because of tiling and not because of launch count.** `_f32x` is
not a q-split or pair kernel (those exist as `gemv_fp8_qsplit_f32x` / `gemv_fp8_pair_f32x` and are *unused* on the multi-token path); it is the f32-activation spelling of the same
w8a16 GEMV.

## The route that already works in this tree
`moe_grouped_dequant_hmma` (I-123) does **dequantise-into-shared + HMMA** and runs the expert family at **19–22 % of peak useful**. Stage 89 measured a plain **bf16 GEMM at this exact
kind of shape at 84.5 % of peak**, and **FP8 at 81.2 %**. So the dense path needs the same move: **dequantise the FP8 weight tile into shared memory as BF16 and run HMMA**, instead of
FFMA on the FP8 bytes.

## Scope
1. **One kernel first**: the biggest single shape in the family — GDN's `in_proj_qkv [10240×2560]` (3 launches/layer × 36 = the `n=10240` case) or attention q (`[256×2560]`, 576
   launches whose small N is the reason it sits at 3.3 %). **Say which you pick and why**, with the FLOP share.
2. **Dequantise FP8 → BF16 into shared, HMMA against the token tile**, accumulate f32, and keep the per-output contraction order where you can (stage 94 got 0 ulp that way).
3. Report **TFLOP/s and % of the bf16 roofline**, with the register/occupancy numbers — 3 blocks/SM is the number to move.

## Acceptance
- The chosen kernel: **ms, grid, tokens/block, TFLOP/s, % of roofline, blocks/SM**, before and after.
- **KL at 2,048 with chunk stated** + ids exact — **KL is the gate**; bit-identity is a diagnostic to report, not a barrier.
- Wall at chunk 4,096 against **6.094 ms/token = 164.1 t/s**, id list `925e9008f57ca325`, `--warmup 12`, chunk and burst stated.
- Both gates; register any new env var.

## Rules
Two runs then report; one kernel per run. Pin `INFERNO_DEQUANT_PREFILL=1`, `INFERNO_CHUNK_TOKENS=4096`. Do not touch the expert kernel, GDN's own kernel, the fetch, placement or the
chunk policy. **If the dequant cost eats the win, say so with both numbers and stop** — that is exactly what stage 89 warned about for the staging route, and it is a fine outcome.
