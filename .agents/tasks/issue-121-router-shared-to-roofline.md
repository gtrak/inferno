# I-121 — router + shared expert at **14.7 % of roofline**: the largest single kernel term left

## The numbers (stage 76, I-110's per-family table)
| family | measured | % of its roofline | to roofline |
|---|---:|---:|---:|
| **router + shared expert** | **9.50 ms** | **14.7 %** (byte roofline) | **≈ −6.1 ms** |
| routed-expert GEMV | 7.39 ms | 42 % | −4.3 |
| hyper-connections | 5.45 ms (after stage 78) | ~47 % → improved | — |
| GDN | 1.00 ms | 21 % | −0.8 |

**9.5 ms at 14.7 % of its byte roofline is the worst efficiency in the step**, and it is **the largest single kernel term** after the expert path. Closing it to roofline is worth
**~6 ms of a 71 ms step** — more than any other single family, and more than the fetch window work (I-120, est. 2–4 ms).

## Scope — **numerics-neutral first** (lever policy)
1. **Measure before changing**: the family's own byte count, achieved GB/s, launch shapes, and the split between the router's f32 GEMV and the shared expert's three projections. Say
   which of the two carries the 14.7 %.
2. **Fix the tiling/access pattern**: vector width, tile, occupancy, and whether the f32 weight read is the problem (an f32 router read is 2× a bf16 one — **but changing the dtype is a
   trade and is out of scope here**). Target roofline on the *same bytes*.
3. **Assert bit-identity** — same ids and same logits, and ideally the same f32 bit patterns from the family — because the arithmetic must not change. If a change cannot be made
   bit-identical, stop and report it as a trade instead.
4. If the family is **launch-bound rather than bandwidth-bound** (stage 78 found the hyper family was, at 1.02 ms of launch floor), say so and stop: that is a dispatch finding, not a
   kernel one, and it changes what the next lane should be.

## Acceptance
- The family's ms, % of roofline and split **before/after**, with launch shapes.
- **Bit-identical** ids (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`) and logits, or an explicit statement that bit-identity is unavailable and why.
- Wall from a clean run (host audit off, load < 1.5) against **71.03 ms/token**, with **burst length stated** (32-step; 16-step bursts are ~27 % slower).
- `real_quality` KL `9.0522e-3` at 2,048 with chunk stated; both gates.

## Rules
One lane; two measurement runs then report; `--warmup 12`. **Do not change dtypes** (f32→bf16 here would be a trade, and the lever policy says trades are their own experiment). Do not
touch the fetch, placement, the arena, the chunk, or graphs. If 14.7 % turns out to be a **measurement artefact** — e.g. the audit attributing another family's launches — say that
first, because it has happened twice tonight.
