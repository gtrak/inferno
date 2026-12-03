# I-092 — the FP8 forward: the f32-activation kernel, the dispatch, and the first honest number

## Everything upstream is now proven
- **Converted weights**: 301 tensors, 7,090,995,200 → 3,545,497,600 B, 0 bytes on disk, hashed provenance, **resident and byte-verified** — all 10 classes,
  including `lm_head` (248,320 rows) and `gdn_qkv` (368,640), with the device hash
  `30a434fcbf59556fde6afba7807624f1f4c848a65130312fa68e1c1dfde9f23d` equal to the host quantisation's.
- **Load**: 155.2 → **46.9 s** for the converted set; raw load unchanged at 6.876 s.
- **Pool**: the freed VRAM already lands as slots — **1,896 → 3,174 (+1,278, +3.54 GB)** — with hot/cold unchanged.
- **w8a16 kernels** (bf16-x and f32-out variants) validated at the e4m3 `2⁻⁴` bound, bit-identical across shapes.

## The missing piece, precisely
**192 of the 301 tensors feed an f32 activation** — `attention_q/k/v/o` and all three `shared_*` — and **no kernel takes an f32 x**. Those are the
byte-dominant classes, i.e. almost all of the 4.786 → 2.394 GB/token. So:

1. **Add `gemv_fp8_rows_f32x` (and the tiled form)**: f32 activations × E4M3 weights → f32 out, per-row FP32 scales **applied at accumulation** exactly as
   the merged fp8 family does (do not hoist onto the reduced total — two families that round differently are two families you cannot compare).
2. **Validate against `core/src/ref/`** with e4m3-rounded inputs at the same **dtype-derived** bound (≤ 2⁻⁴ per element, RMS 1.8–3.6 % by binade), and
   **bit-identity** against the merged bf16-x family where the shapes allow it.
3. **Dispatch** behind `INFERNO_DENSE_FP8`: each whitelisted projection to its family (bf16-x → the merged kernels, f32-x → the new one, `lm_head` → the
   f32-logits form), chosen by rows the way the BF16 path already chooses row-batched vs tiled.

## Acceptance — the first honest number
1. **Decode both ways**: wall, `J/token`, `bytes/token`, pool slots, cold slabs/token. Baseline **93.8 ms/token** (prompt A, steady). The dtype alone
   should be ≈ **−6.5 ms/token**; if it is not, say where it went. **State the id list and FNV hash.**
2. **Prefill 448-chunk both ways**: baseline **17.22 ms/token**.
3. **Ids and quality**: `real_pool_split` ids exact (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`), prefill cold ~**3,617** (3,622 was measured last
   lane — within pool residency noise; say which you see), and **`real_quality`**: top-1 **5/5**, scale in [0.5, 2.0], KL ≤ 1.0, natural **8/10 at the
   stated chunk size**, BF16 beside it.
4. **Quality is the risk and `lm_head` is the sharp end** (2.5–3.1 % RMS on the logits with a discontinuous router). Ids will probably move: **report the
   KL and the movement**, and if it fails, name the responsible classes — do not narrow the whitelist until it passes.
5. Both gates, foreground, quiet box.

## Rules
- **No W4A4/W8A8**: activations stay bf16 or f32. FP8 activations are a quality trade nobody approved.
- **No default change**: BF16 stays the shipped path; FP8 behind the switch until the numbers and quality are in.
- State the scope of both sides of any rate (three units errors this campaign); id list count + FNV hash beside every wall number; quote the ledger's
  budget verdict; `perfbench` refuses a stale binary — never `INFERNO_ALLOW_STALE` for a reported number.
- If you run short: land the kernel with its `ref/` validation and report the dispatch unrun. A validated kernel is a result; a half-wired forward is not.
