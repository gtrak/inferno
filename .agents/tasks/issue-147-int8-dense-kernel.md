# I-147 — the int8 dense arm is inside the quality bar and 7.59 % slower; find the kernel that costs it

Lane DT, 2026-12-06. `INFERNO_DENSE_INT8` is now the **default** (`weights/dense_int8.zig`,
`enabled`), because it is the only dense layout inside basalt's quality bar and the bar is the
binding constraint. **This issue is the price of that flip, measured, and the shape of the fix.**

## What is measured, on the record

`perfbench --scenario forward --context 4096 --samples 6 --warmup 12`, canonical ids
`925e9008f57ca325`, chunk pinned `INFERNO_CHUNK_TOKENS=4096`, one card, warm tier:

| arm | median | ms/token | t/s | MoE lap | whole forward | energy |
|---|---:|---:|---:|---:|---:|---:|
| e4m3 dense (old default, lane DS) | 43,085.280 ms | 10.519 | 95.06 | 8.0 ms/tok | 10.5 | 1.026 J/tok |
| **int8 dense (new default, lane DT)** | **46,357.701 ms** | **11.318** | **88.35** | **8.8** | 11.3 | 1.126 J/tok |
| delta | +3,272.4 ms (**+7.59 %**) | +0.80 | −6.71 | **+0.80** | +0.80 | +9.7 % |

Quality, `qualitygate`, 100 chunks of basalt's base, 25,500 rows, reproduced by basalt's own
`ppl_gate.py`: **KLD 0.05457 against the 0.05568 bar** (top-1 92.31 % against 92.26 %,
ln(PPL/base) +0.00347 against +0.0049), against the E4M3 default's **0.06815, 22 % outside**.

**The whole wall delta is inside the MoE lap** (+0.80 of +0.80 ms/token); the non-MoE term is
2.5 ms/token in both arms. So the cost is in the shared expert's three dense projections, which are
the only dense-whitelisted tensors the MoE lap contains.

## What the cost is *not*, stated because the first attribution was wrong

It is **not** "HMMA under e4m3, FFMA under int8" on the shared expert. `INFERNO_DENSE_F32X_HMMA`
defaults **off** (`model/exec.zig`, `denseF32xHmmaEnabled`), and the shared expert runs through
`denseF32Rows` → `denseQ8F32x` / `denseFp8F32x`, i.e. the **f32-activation FFMA tile in both
arms**: `gemv_q8_rows_tiled_f32x` against `gemv_fp8_rows_tiled_f32x`. The HMMA→FFMA change belongs
to GDN's BF16-activation projections (`projectBf16Activations`: `gemv_q8_rows_tiled` against
`gemv_fp8_rows_hmma`), and **that term did not move** — the non-MoE half of the forward is 2.5
ms/token either way.

So on the shared expert the two candidates are:

1. **The int8 FFMA tile is slower than the e4m3 one at these shapes.** `gemv_q8_rows_tiled_f32x`
   decodes a `uint4` of 16 codes into a scratch `float weight[16]` and then runs four
   `dot_decoded_e4m3_4`; `gemv_fp8_rows_tiled_f32x` converts e4m3 codes natively. Same
   arithmetic, different codegen.
2. **There is no tensor-core dense arm in the int8 family at all** — `model/exec.zig` says so in
   as many words on `.q8` — and the e4m3 family's HMMA tile (I-133/I-135) is what the shared
   expert would reach at these shapes if the flag were on.

## The one measurement that discriminates them

**Kernel audit, both arms, same arm and chunk** (`INFERNO_KERNEL_AUDIT*`, the per-family table
`kernel_audit.zig` prints), e4m3 (`INFERNO_DENSE_INT8=0`) against int8, at chunk 4,096. It names
`gemv_q8_rows_tiled_f32x`'s ms directly. If the shared expert's three projections account for the
0.80 ms/token, candidate 1 is the whole story and the fix is that kernel's codegen.

A control already in the tree that costs nothing: `INFERNO_DENSE_F32X_HMMA=1` **on the e4m3 arm**
prices the tensor-core route for this exact family, so the HMMA ceiling is measurable before
anyone writes an int8 HMMA kernel.

## The shape, for whoever writes it

- **The projections** (`denseF32Rows`' call site, `moeBlockRouted` → `sharedGateUp`): gate
  `[640 × 2560]`, up `[640 × 2560]`, down `[2560 × 640]`, 48 layers, per chunk of 4,096 tokens =
  **3.2 TFLOP per chunk**, `stride` interleaved `[token][gate | up]` for gate/up.
- **Layout**: int8 codes plus one **f32 scale per 32 contracted elements**
  (`dense_int8.block_elements`), the scale folded **once per 32 after the int32 accumulator**
  (lane DM measured per-element folding 2,190× worse: 1.762e-4 against 8.0e-8).
- **The machinery already exists twice**: `expert_int8_mma.cu` (`m8n8k16.s8.s8.s32`, 4-bit
  weights widened in shared through a 256-entry pair table, 27.64 TFLOP/s measured, I-123's
  dequant-in-shared + HMMA route) and `gemv_fp8_rows_hmma` (dense, e4m3, tensor-core tile).
  The dense int8 form is those two minus the widening: the codes are already int8.
- **Activation side**: the shared expert reads the **f32** residual stream, so an int8 HMMA tile
  needs the per-32-block activation quantisation the regime doc designates as the only lossy step,
  and the e4m3 f32x HMMA tile's two-term split (I-135) is the prior art for keeping the error
  where the 5e-4 exactness gate allows it.
- **Do not materialise int8 weights**: they already are int8 in the arena; nothing needs widening
  into VRAM (Decision 2 of `regime-change.md` is about the experts' FP4 bytes).

## Acceptance

- The chosen kernel: **ms, grid, tokens/block, TFLOP/s, blocks/SM**, before and after, and **the
  per-family audit row that moved**.
- **KLD is the gate**: `qualitygate` at the same 100 chunks against 0.05568. A dense kernel is the
  one place a numerics change could cost the 2 % of margin the flip just bought.
- Wall at chunk 4,096 against **46,357.701 ms / 11.318 ms/token / 88.35 t/s**, ids
  `925e9008f57ca325`, `--warmup 12`, 6 samples. The bar to beat is the e4m3 default's
  43,085.280 ms — but **quality, not that number, decides whether this arm ships**.
- One `tier FULL` gate. Register any new env var (`host/src/config.rs`'s list, and the I-102 guard
  that caught three lanes).
