# I-090 — wire the FP8 dense kernels into the forward: resident converted set, then measure

## Where this stands
I-071 part 1 builds the converted weights (301 tensors, **7,090,995,200 → 3,545,497,600 B**, 0 bytes on disk, hashed provenance, switch **off**). I-089
part 2 merged the **w8a16 kernels** and validated them: worst-case conversion **1.000e0 of the e4m3 `2⁻⁴` bound**, RMS **2.67 %**, kernel-vs-`ref/`
**0.436–0.497 bf16 steps**, bit-identical across row-batched/strided/tiled at m = 1 … 448, and **415.6 GB/s = 92.6 % of the BF16 control** on
10240×2560 (1.83× faster on that matrix because half the bytes).

Nothing reads it yet. The projection — dense + `lm_head` **4.786 → 2.394 GB/token** — is explicitly a *projection*, not a measurement.

## The job
1. **Make the converted set resident and consumed.** The loader is Rust-owned (`host/src/load/`): the converted tensors must be allocated and the BF16
   originals skipped or freed so the **~5.4 GB** is actually recovered rather than added. That is the part that turns the projection into a number —
   and the part that pays out as **pool slots**.
2. **Read them in the forward** behind `INFERNO_DENSE_FP8`: every whitelisted projection routes to the matching `gemv_fp8_*` entry point, chosen the
   way the BF16 path chooses row-batched vs tiled (by rows), with `lm_head` on the f32-logits form.
3. **Report the freed VRAM as pool slots** and the resulting cold slabs/token — that is half the value and it is easy to forget.

## Acceptance
1. **Decode** both ways: wall, `J/token`, `bytes/token`, **pool slots**, cold slabs/token. Baseline **93.8 ms/token** (prompt A, steady). Expect
   ≈ **−6.5 ms/token** from the dtype alone; if it is not there, say where it went.
2. **Prefill** 448-chunk both ways: baseline **17.22 ms/token**.
3. **Ids exact** (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`), prefill cold **3,617**, and **`real_quality`**: top-1 **5/5**, scale in [0.5, 2.0],
   KL ≤ 1.0, natural **8/10 at the stated chunk size**, BF16 beside it.
4. **Quality is the risk and `lm_head` is the sharp end**: its well-conditioned logit scale still carries 2.5–3.1 % RMS, and the NVFP4 router is
   discontinuous, so **ids will probably move**. Report the KL and the movement; if quality fails, **name the responsible tensors** — do not narrow the
   whitelist until it passes.
5. Both gates, foreground, quiet box.

## Discipline
- **The converted bytes must replace the BF16 ones, not accompany them.** A wiring that keeps both is a VRAM regression dressed as a win; report total
  VRAM held, not just the delta you like.
- **State the scope of both sides of any rate** (three units errors this campaign came from mixing scopes).
- `perfbench` refuses a stale binary — never `INFERNO_ALLOW_STALE` for a reported number.
- **Id list count + FNV hash** beside every wall number; quote the ledger's **budget verdict**.

## Do not
Do not change the BF16 path's numerics or make FP8 the default. Do not touch the expert path, 262k, or TP=4. Do not weaken a tolerance or a quality
assertion. Do not merge two changes.
