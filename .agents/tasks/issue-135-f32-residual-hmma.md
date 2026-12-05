# I-135 — the last big FFMA family: `gemv_fp8_rows_tiled_f32x`, 4,518 ms = 25.4 % of device, 756 launches

## Why this one
After stages 94 and 96, the map is:
| family | ms | % device | status |
|---|---:|---:|---|
| `ew_hyper_mix_bf16` | 12,466 → **5,414** | 44.3 → 25.7 | **tiled, shipped** (stage 94) |
| `gemv_fp8_rows_tiled` | 3,954 → **810** | 14.1 → 3.8 | **HMMA, opt-in** (stage 96, 4.9×) |
| **`gemv_fp8_rows_tiled_f32x`** | **4,518** | **25.4** | **FFMA — this lane** |
| `gdn_prefill` | 3,384 | 12.0 | grid 48×1, unexamined |

**`_f32x` is now the largest FFMA family**, 756 launches: attention q **576** of them (`[256×2560]` per head-half, **3.3 % of FP8 peak**), k/v 24, shared gate/up 96, shared down 48, o_proj 12.

## The obstacle, and the two ways through it
Its operand is the **f32 residual stream**, and stage 96's reason for picking qkv over this was numerics: **an f32 → bf16 round costs 1.38e-3**, which is what failed I-123's routed-exactness gate.
Two routes:
1. **Two-term split**: decompose each f32 activation into `bf16_hi = round_bf16(x)` and `bf16_lo = round_bf16(x - bf16_hi)`, and run **two MMAs** accumulating both. That preserves ~f32
   precision at 2× the MMA work — and 2× of a tensor-core rate still beats 1× of FFMA by a wide margin.
2. **Single bf16 round with measured KL** — cheaper, and legitimate **only** if the now-unblindable gate says it holds (the 66-id and 2,103-id arms, both gated).

## Scope
1. **Start with the 576-launch attention q** (`[256×2560]` per head-half): small N is why it sits at 3.3 %, and 576 launches is also why it is 6 % of device time in launch overhead alone. Say what
   the FLOP share is and whether a fused multi-head tile (one launch per layer per projection instead of per head-half) is available — that may be the bigger win than the MMA itself.
2. **Try route 1 (two-term split) first** — it is the one that does not spend quality.
3. Report **TFLOP/s, % of roofline, launches, blocks/SM** per shape, and the **KL on the gated arms** (66-id **and** 2,103-id, both with chunk stated).

## Acceptance
- Family ms before/after, launches before/after, % of roofline.
- **KL on both gated arms**, with chunk stated — the 2,103-id arm is now **gated and on by default**, so it must pass or the kernel stays off.
- Wall at 4,096 against **6.094 ms/token = 164.07 t/s**, ids `925e9008f57ca325`, `--warmup 12`, chunk and burst stated.
- Both gates. Register any new env var.

## Rules
Two runs then report; one shape per run. **Do not pin `INFERNO_DEQUANT_PREFILL` on KL arms** — stage 97 measured that pinning it moves the FFMA baseline too (1.7180e-1 vs 1.4686e-1), so it is a
confound. Pin it only for wall arms, and say so. Do not touch the expert kernel, GDN, the fetch, placement or the chunk policy.
