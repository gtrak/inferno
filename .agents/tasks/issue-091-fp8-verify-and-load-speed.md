# I-091 — before any FP8 forward number: verify the converted bytes, and stop paying 155 s to load them

## Where I-090/C left it (merged, gate green, switch off)
The load path can now **replace** BF16 extents with converted ones, measured: arena shrink **2,638,217,216 B/rank = 10,552,868,864 B** across four ranks
against a 2,640,166,688 B prediction; free VRAM after/rank **7,618,494,464 → 10,256,711,680**; inertness with the switch unset is **exact** (identical
copy bytes, extent count, mapping witness `fe44623cab9ccd1e`, 15 read-backs, free-VRAM total).

Three things stand between that and a number, and two of them are mine to have caught earlier:

1. **THE CONVERTED DEVICE BYTES ARE UNVERIFIED.** The lane excluded them from `cross_check` and says so. My acceptance asked for a read-back matching
   part 1's provenance hash and it was not done. **Wiring a forward to unverified weights is how a wrong answer gets a plausible number** — the tier
   aliasing bug (I-044) and the `moe_slots` zeroing (I-066) both looked fine until something compared the real bytes.
2. **The quantising copy costs 154.983 s against a 6.857 s raw load** — a 22× regression, **0.21 GB/s**. Every measurement run pays it, and every lane
   after this pays it too.
3. **The freed bytes do not become pool slots** under the default policy (`INFERNO_HOT_SLABS`), so the VRAM win is currently unclaimed.

## Scope, in this order
1. **Verify the converted set.** For a sample of whitelisted tensors (at least one of each class, including `lm_head`), read the resident E4M3 bytes back
   and compare them to what the quantiser produces for the same source rows — **byte for byte**, not a tolerance — and to part 1's provenance hash over
   the full set. A mismatch is a defect; report which tensor and which byte. Then **un-exclude** the converted extents from `cross_check` with the
   comparison that makes it meaningful (device bytes = quantised source), so the exclusion is no longer a blind spot.
2. **Make the copy fast.** 0.21 GB/s is not a design constraint, it is an implementation one. Target **≥ 2 GB/s** (i.e. under ~20 s for the set) and
   report what the ceiling is: if it is the per-row staging window or the row-at-a-time DMA, say which, with the number.
3. **Claim the freed VRAM as pool slots** and report the pool size and cold slabs/token before/after. If the pool sizing cannot use it without a policy
   change, say what change it needs rather than leaving the win on the floor.

## Acceptance
1. The byte-for-byte read-back table (tensor, class, rows compared, verdict) and the full-set provenance hash matching part 1's.
2. `cross_check` covering converted extents, with the comparison it now makes — and a test that fails if a converted extent's device bytes are corrupted.
3. Load wall before/after with the ceiling named; **`perfbench` load time** is the number that matters because every run pays it.
4. Pool slots and cold slabs/token with the switch on vs off — or a named blocker.
5. Inertness re-proven with the switch unset: ids exact (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`), prefill cold **3,617**, arena bytes unchanged.
6. Both gates, foreground, quiet box.

## Do not
Do not wire the forward (that is the next lane, and it needs verified weights first). Do not change the default path. Do not weaken a check to make the
exclusion disappear — the point is to *have* a comparison, not to remove the hole from the list.
