# I-093 — the dispatch seam: a typed weight view, so a bound weight carries its dtype

## The decision this lane was waiting on (mine, recorded)
I-092 found that with `INFERNO_DENSE_FP8=1` the loaded path **could not produce a correct forward at all, silently**: `shard.Extent.len` is the *source*
byte count in both modes (`dst_len` carries the converted size), so `verifyCopies` matched, and every binder view was built as `item.rows * row_bytes`
**BF16** bytes at a slot holding **E4M3 codes + FP32 scales** — a plausible-garbage read with no assert. There is now a named refusal
(`BindError.WrongDtype`); **lifting it is this lane's job.**

**Consequence for the record**: I-091's **+1,278 pool slots (+3.54 GB)** is a *plan/load* measurement. No forward under the switch ever ran, so the VRAM
win is real at the plan level and **unexercised at the forward level**. Do not quote it as a forward result.

**My decision on the type change the lane declined to take:**
`LoadedTensor.matrix` becomes a **tagged** weight view, `union(enum) { bf16: Bf16Matrix, fp8: Fp8Matrix }`, and `LoadedLayer.findKind` returns it. The
kernel is chosen **by the tag**, not by a parallel lookup table — one source of truth for what a slot holds, and "a weight whose dtype the reader guessed"
becomes unrepresentable, the same discipline as `Buffer(T)` (I-079). `Fp8Matrix` holds the two ranges it actually has: **codes** (`rows*cols` B) at
`extent.slot`, and **scales** (`rows*4` B) at `slot + rows*cols`.

## Scope
1. **The typed view** at the four binder sites (`loaded.zig:8085/8141/8252` and the head at `8043`), replacing the refusal.
2. **The tag through `exec.zig`**: `LoadedTensor.matrix` (249), `LoadedLayer.findKind` (473), and the call sites that pick a kernel.
3. **Dispatch by tag** behind `INFERNO_DENSE_FP8`: bf16-x → the merged `gemv_fp8_rows*`, f32-x → `gemv_fp8_rows_f32x*`, `lm_head` → the f32-logits form;
   row-batched vs tiled by rows, as the BF16 path already chooses.

## Acceptance — the first honest FP8 number
1. **Decode both ways**: wall, `J/token`, `bytes/token`, pool slots, cold slabs/token — baseline **93.8 ms/token** (prompt A, steady). The dtype alone
   should be ≈ **−6.5 ms/token**; if it is not there, **say where it went**. Id list count + FNV hash beside it.
2. **Prefill 448-chunk both ways**: baseline **17.22 ms/token**.
3. **Ids**: exact (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`), prefill cold ~**3,617**.
4. **`real_quality`**: top-1 **5/5**, scale in [0.5, 2.0], KL ≤ 1.0, natural **8/10 at the stated chunk size**, BF16 beside it. **`lm_head` is the sharp
   end**; ids will probably move — report the KL and the movement, and name the responsible classes if it fails.
5. **Non-vacuity for the new view**: a test that a converted extent read as BF16 **fails** (the refusal is lifted by a correct view, not deleted), and that
   the tag drives the kernel (a bf16-tagged weight cannot reach an fp8 entry point).
6. Both gates, foreground, quiet box.

## Rules
- **No W4A4/W8A8**; activations stay bf16 or f32. **BF16 stays the shipped default.**
- Do not delete the `WrongDtype` refusal without the typed view that makes it unnecessary — the point is that the wrong read becomes unrepresentable.
- State the scope of both sides of any rate; id hash + FNV beside wall numbers; quote the ledger's budget verdict; never `INFERNO_ALLOW_STALE`.
- If you run short: land the typed view + dispatch with decode both ways and ids, and report quality as unmeasured rather than rushing it.
