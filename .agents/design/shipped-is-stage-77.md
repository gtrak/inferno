# The shipped engine is stage 77. Every kernel win since is behind a default-off flag.

## Verified in `core/src/model/exec.zig` (2026-12-05, 19a1f59)
| gate | unset behaviour | what it protects |
|---|---|---|
| `groupedPrefillEnabled` | **false** | stage 78's grouped MMA expert kernel (measured **5.35 %** of device time, replacing an 84 % GEMV) |
| `dequantPrefillEnabled` | **false** | the dequant-to-shared expert prefill |
| `denseHmmaEnabled` | **false** | stage 96's dequant-in-shared HMMA tile (3,954 → 810 ms, 4.9×) |
| `denseF32xHmmaEnabled` | **false** | stage 98's two-term split HMMA (4,528 → 1,057 ms) |
| `hyperTiledEnabled` | true | stage 94's tiled hyper mix — **the only one on** |

## What that means for the shipped numbers
Lane DF's audit of a shipped-defaults forward at chunk 4,096, canonical arm, quiet box:

```
gemv_nvfp4_f32_split_rows   63.2 %   ← the expert GEMV that stage 78 replaced
gemv_fp8_rows_tiled_f32x     8.3 %   ← FFMA two-term, not the HMMA tile
attn_prefill_mma             1.3 %
no *_hmma* kernel appears at all
```
**11.3026 ms/token = 88.48 t/s.** Every headline from stage 96 onward (164.09 → 190.55 t/s) does not reproduce with shipped defaults. The mechanism is almost certainly
the ambient-env trap stage 97 itself documented: a lane that exports `INFERNO_DEQUANT_PREFILL=1` in its shell measures the FFMA arm and reports it as the default.

**The MoE lap alone is 8.81 of 11.30 ms/token (78 %)** — the expert GEMV, by itself, exceeds stage 96's entire 6.09 ms/token wall. That single sentence is the proof that the
190 number was an opt-in arm: no arrangement of the other families can get under 8.81 while that kernel is the one running.

## The consequence for the campaign
**The 10–20× was not left on the table by the hardware, the library or the shapes. It was built, measured, gated, and then left switched off**, because each stage's lane
measured its win by exporting a variable and the default was never revisited. Stage 78 proved the grouped expert kernel at 5.35 % of device time in **October**; the shipped
engine has been running the 84 % GEMV ever since.

**Therefore the highest-value action available is not a new kernel. It is turning the existing ones on and re-measuring the combination**, with both gated KL arms, which is
what lane DJ is doing. If the four flips hold quality, the sum of their measured deltas is the campaign's headline, not a footnote.

## The other corrections from DF, which also stand
- **The chunk curve is flat** (11.4190 / 11.1801 / 11.3026 ms/token at 1,024 / 2,048 / 4,096). Spread 2.1 %, i.e. 2.6× the 0.8 % run-to-run drift. **The "free 45 %" I
  promised does not exist**; 2,048 is recommended on mechanism (expert row padding 1.6× → 1.25×), not on wall.
- **`gdn_prefill` 12,048 ms was an audit artifact** — `n=1` launch × stride 128. True cost **94.1 ms = 0.20 %**, launched only at ≥4,096 tokens. It is **not** a third-largest
  item; I put it on the board wrongly by reading an extrapolated column.
- **Host-blocked copies are 46.0 / 57.6 / 58.1 / 60.5 % of the wall** — not the 84 % I calculated, because I used the 32.16 s void's wall instead of DF's 46.30 s. And they are
  mostly **host waiting on device work** (48 synchronous per-layer D2H readbacks), so they **cannot be deleted, only overlapped** — stage 92 already measured that batching one
  family moved the wall by **+0.07 %**. **My "4.6× by deleting the readback" was wrong.** The removable part is narrow: **1,650 barriers at 4,096 against 102 at 2,048**.
