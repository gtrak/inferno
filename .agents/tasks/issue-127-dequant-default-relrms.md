# I-127 — the dequant-prefill kernel fails `real_layers` at rel_rms 1.436e-3 against a 1.0e-3 ceiling

## Why it matters
The dequant-in-shared HMMA kernel is the path that took the expert family from **84.4 % of kernel time at 0.35 % of peak** to **9.3 % at 19–22 % useful**, and it is the path on which
prefill measures **127.8 t/s at 4,096**. It ships **opt-in** because `real_layers`' routed-exactness gate fails at **rel_rms 1.436e-3** against a **1.0e-3** ceiling.

**A failure of this shape is suspicious rather than expected.** Dequantising 4-bit → BF16 *increases* precision relative to the source it came from — the old path ran `OMMA.SF` on the
packed slab (4-bit × 4-bit) and passed the same gate. So a **1.4e-3** error is not a trade: it looks like an **accumulation dtype** issue (4 chips ≈ bf16's 2⁻⁸ = 3.9e-3 relative) or a
**scale-application** defect (per-16 scales applied at the wrong granularity, or dropped on padded rows).

## Scope
1. **Find which.** Compare the new kernel against the f32 oracle **term by term**: dequantise one slab with the kernel's own code and against the reference dequantiser, byte for byte,
   then check the accumulation dtype the MMA uses (it must be f32) and the padded-row handling.
2. **Fix it**, then re-run `real_layers` and report the rel_rms.
3. **If it is genuinely bf16 accumulation**, say so with the number and recommend either f32 accumulation or a labelled trade — **do not widen the gate.**

## Acceptance
- `real_layers` rel_rms **measured before and after**, with the cause named.
- If fixed: prefill at 4,096 (chunk stated) with the kernel as **default**, ids exact, KL at 2,048 against `9.0522e-3`, both gates.
- If not fixed: the named cause and the two numbers that pin it.

## Rules
Do not change the oracle, the gate bound, or the reference dequantiser to make it pass. Two measurement runs then report.
