# The wall, finally: the expert GEMV. Everything else tonight was me reading a sync as a cost.

## The measurement that settles it (lane DH, census + the morning's MoE lap timing)
```
wall at chunk 4,096                     46.29 s
  MoE lap                               36.10 s   (78 % of the wall)
    of which host waiting at the readback 26.87 s  (74 % of the lap)
```
**The copy queue IS the compute stream** (`exec.zig:1622` → `state.zig:642`): every µs of "host blocked" is a `cuStreamSynchronize` on the same stream the
kernels run on. Deleting a copy deletes **24 µs of PCIe**, not the wait — the wait is the device computing.

**The copy volume is 253 MiB per chunk = 39 ms at 6.7 GB/s = 0.08 % of the wall.** The site I called the obvious device-side substitution, `route_pairs`,
measures **49 µs per barrier / 2.4 ms per chunk** — a device-side counting sort would move the wall by **0.005 %**.

## So the decomposition I was running all night was wrong
| I claimed | truth |
|---|---|
| "copies are 46–84 % of the wall, delete them for 4.6×" | **copies are 0.08 % of the wall**; the 46–84 % is the host *waiting for device compute* |
| "the residual 12.2 % has no kernel, never attributed" | it is device time observed through a sync; the audit's launch sum is not the wall because of 11 uncounted cross-stream fences |
| "kernel work is 82 % of the chunk" | **the MoE block's device compute is 78 % of the chunk on its own**, and the expert family is **63.2 %** of that |

**The wall is the expert GEMV. Period.**

## Why the expert family is a GEMV, and the one thing that changes it
`groupedPrefillEnabled` is off with a **measured** refusal: it quantises the **activation** to FP4 as well as the weight — **KL 9.0522e-3 → 8.8996e-2, top-1 9/10 → 7/10,
chunk-equivalence 3.141e-1 against a 0.25 ceiling**. That is W4A4 and it stays refused.

**The escape is already in the tree, for one family only**: `_f32x` stages `round_bf16(x)` **and** `round_bf16(x − hi)` and accumulates both, keeping **~2⁻¹⁷** of the
operand at two passes of tensor-core work. That is how a tensor core gets used **without** W4A4 or W8A8. **Generalising the hi/lo split to the expert path is the single
structural lever left on the board**, and it is worth 63.2 % of the wall.

## Two instrumentation gaps DH found, which hid this
1. **11 bare `stream.synchronize()` cross-stream fences in `exec.zig` are not in `host_copy_barriers`** — the union path alone pays **1,536 per chunk, 3× the whole counted
   table**. So the counted copy table was never the whole story.
2. With guard bands on, `hw/buffer.zig:324` `verifyEntry` adds syncs that are also uncounted.

**Consequence for method: a launch-sum audit cannot produce a wall decomposition while uncounted syncs exist.** Any future "X % of the wall" claim has to come from the
one lap timer that brackets the whole block, not from summing launches.

## Quiet-box confirmation, and the capstone (lanes DJ/DH, 2026-12-06 05:33–06:2x)
Both runs acquired the lock with `busiest card 2 MiB` — a genuinely quiet box.

**Shipped defaults**, 4,096-token chunk:
```
gemv_nvfp4_f32_split_rows   347 launches  29,757.30 ms  63.20 %   ← the expert GEMV, 34.8 s of a 46.3 s wall
gdn_prefill                   1 launch    12,060.33 ms  25.61 %   ← 94.22 ms each: THE ROW IS WRONG
copy sites total 3,186 copies, 1,650 barriers, host blocked 26.85 s
```
**`gdn_prefill` is one launch of 94.22 ms whose row reads 12,060 ms.** The audit multiplies by a stride for families it assumes repeat, so a
single-launch family is inflated ×128. **That is the artifact that put GDN on the board as a 25.61 % item**, and it means the family percentages cannot be
summed or compared while a single-launch family sits in the table.

**Both dense flags on** (the combined arm), same chunk:
```
gemv_nvfp4_f32_split_rows        76.05 %    ← unchanged: no flag touches it
ew_hyper_mix_bf16_tiled          17.45 %
gemv_fp8_rows_hmma_f32x           2.67 %    ← was 8.3 % shipped: the flags work, on 8 % of the wall
attn_prefill_mma                  1.36 %
```
**The dense family drops 8.3 % → 2.67 % and the wall moves ~8 %, because the expert GEMV is 76 % of it.** That is the whole explanation of why a 4.9×
family win became an 8 % wall win, and it is why the next nine tenths of the work is the expert inner product rather than any dense kernel.
