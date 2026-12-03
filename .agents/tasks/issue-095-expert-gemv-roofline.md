# I-095 — the decode expert GEMV reads at 74.7 GB/s on a 427 GB/s link, and it is 23 % of decode

## The headroom, from the measured byte model
Decode is **77.6 ms/token** (FP8 dense) against an FP8 roofline of **8.77 ms** — **8.9×**. The two terms that are ours to fix on one card:

| term | measured | share | rate | what it should be |
|---|---:|---:|---:|---|
| **routed-expert GEMV** | **~17.8 ms** | **23 %** | **74.7 GB/s** (17.5 % of roofline) | 1.327 GB at 427 GB/s = **3.1 ms** |
| router + shared expert (f32) | ~9.5 ms | 12 % | 62.8 GB/s (14.7 %) | 0.598 GB → **1.4 ms** |

**Caution, and it is the reason this lane starts with a measurement**: the 74.7 GB/s figure comes from a **derived** byte column (stage 52: `expert * k_tiles *
n_tiles * 64` and the slab geometry), not from a counter. This campaign has had four arithmetic errors from exactly that kind of derivation, and stage 41/43
already **refuted three mechanisms** for this kernel (block count 8 %/0 %, prefetch-unroll +2.1 µs *slower*, vector loads −0.6 %) against a 3.78 µs launch
floor. So the picture is contradictory: 480 launches × 3.78 µs = 1.8 ms of launch floor, yet the family measures 17.8 ms. **Find out why before optimising.**

## Scope, in this order
1. **Attribute the family honestly**: bytes actually read per launch (counter or a `ncu`-free equivalent — `nsys` works at `INFERNO_HOT_SLABS=0`), blocks per
   launch, waves per SM, achieved GB/s **per launch size**, and the launch-to-launch gap. State the **scope of every rate** (bytes ÷ time for *what*).
2. **Then fix what the measurement says**, not what the brief guesses. Candidates, in the order the data will decide: occupancy/waves at a 2.76 MB slice;
   the per-launch dependent-load k-loop; L2 behaviour across 480 slices; whether the row-batched form's stride is hurting coalescing; whether a grouped launch
   (several experts per launch, as the prefill path already does) applies at M = 1.
3. **Do not** re-try a mechanism the campaign already refuted **unless** the attribution shows the earlier measurement was made under a different condition —
   in which case say which and re-measure it.

## Acceptance
1. The attribution table above, filled with measured numbers, and the previous 17.5 % either confirmed or corrected.
2. A change with its **before/after**: decode wall (baseline **77.616 ms/token** with FP8, **90.930** with BF16 — say which you measure), the family's ms and
   share, achieved GB/s, and `J/token`.
3. **Ids exact** (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`) and prefill 448-chunk unchanged (baseline **17.318 / 17.668 ms/token**, BF16/FP8).
4. Both gates, foreground, quiet box (empty compute-apps before each run; `loadavg` recorded).
5. If the honest answer is "the family is at its limit for this shape", **say so with the numbers and stop** — that re-ranks the remaining headroom onto the
   fetch term and residency, which is a real result.

## Rules
- **FP8 stays feature-gated**; do not change the default.
- No quality trade: do not quantise anything further.
- `perfbench` refuses a stale binary — never `INFERNO_ALLOW_STALE`; id hash + FNV beside wall numbers; quote the ledger's budget verdict.
