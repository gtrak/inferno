# I-096 — group the decode expert GEMV: a measured 1.91×, worth ~10 % of decode

## The measurement (I-095, in situ, scope stated)
The routed-expert family is **1,440 launches/token** (48 layers × 10 experts × 3 projections — not the 480 my brief assumed), **1,327.1 MB** of weight
bytes, **16.652 ms**, **79.7 GB/s = 18.7 % of the 427 GB/s roofline**. Per launch: **921,600 B** at **80 blocks (2.2 blocks/SM)** for 640×2560 and
**320 blocks (8.9/SM)** for 2560×640 — the gate/up shape gets **73.7 GB/s**, the down shape **95.5**. Launch floor: 1,440 × 3.78 µs = **5.44 ms** of the 16.65.

**The mechanism, measured paired in one process, same bytes, same arithmetic, cold-copy discipline (6 copies × 9.2 MB > L2, median of 6):**
```
10 launches of n=640  (80 blocks each)   0.096 ms  =>  95.7 GB/s
 1 launch  of n=6400  (800 blocks)       0.050 ms  => 182.9 GB/s   ratio 1.91x
```
**This does not contradict stage 41/43**: those added blocks over the *same* 921 KB; this makes each launch carry **ten experts' weights**, so the extra
concurrency has real bytes behind it.

**Projection (labelled): family 16.65 ms ÷ 1.91 ≈ 8.7 ms → ~−8 ms/token ≈ −10 % of decode.**

## Scope
1. **`gemv_nvfp4_f32_split_grouped(struct { w_packed, w_scales, x, y, scale_2 } *groups, n, k)`** — `blockIdx.y` selects the group, the body stays
   `gemv_nvfp4_f32_split_rows`'s. Same arithmetic, same summation order.
2. **Host side**: one device array per layer (3 projections × ≤10 experts, ~1.2 KB), filled after `prepare`, uploaded on the compute stream, all groups in
   one launch.
3. **Scratch**: `moe_gate_up` row `2e`/`2e+1` and `moe_act` row `e` per expert — both buffers are already sized for the chunk, so this is an indexing
   change, not a resize. Say so if it is not.

## Acceptance
1. **The family's own numbers**: launches/token (expect 1,440 → 480), device ms, achieved GB/s, share of the token — measured with the audit, not derived.
2. **Decode wall** against **77.616 ms/token** (FP8 default), plus `J/token`; and prefill 448-chunk unchanged (baseline **17.668 ms/token**).
3. **Bit-identity against the per-expert form where the arithmetic allows it**, or a stated dtype-derived tolerance with its reason — the grouped launch reads
   the same weights with the same k order, so exactness is the bar.
4. **Ids exact** (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`); `real_quality` unchanged.
5. Both gates, foreground, **quiet box**. If a run is voided by a fingerprint or a co-tenant, say so and re-run — do not report it.

## Rules
- FP8 stays the default; do not change the switch or the whitelist.
- Do not touch the prefill expert path (it already groups) or the attention path.
- `perfbench` refuses a stale binary; **the watchdog kills at the derived cap** — pass `--vram-cap-gib 15.9` rather than being killed (I-095 lost a run to
  this, and `INFERNO_HOT_SLABS=0` is what makes `nsys` usable if the tier's 2 MiB mapping reserve blocks it).
