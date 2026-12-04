# I-113b — wire the lifetime arena into the runtime carve, then measure prefill at the chunk it buys

## What is already proven (stage 80, gate green)
```
forward arena: 242,991,104 B at 448 tokens   (the same 66 buffers summed: 449,085,440 B)
               319,488 B/token + 99,860,480 B once
per-token      1,860,856 -> 617,744   (3.0x)
chunk at the UNCHANGED 488,628,224 B reservation:  448 -> 1,216      (2.7x, zero extra VRAM)
chunk at 4 GiB:                                    13,130            (tier stream 55.4 -> ~1.9 MB/token)
```
`forward_arena.zig` exists with 16 ordered phases, 66 named buffers with `{first,last}` live intervals, `bytesOf` moved out of `state.allocateForwardBuffers`, and a
`plan()` that returns **both offsets and the region total**. **It is not wired into the carve.**

And the gating assumption is now verified: **`assemble_ns` is per slab**, so per-token assembly falls as `1/chunk` — a bigger chunk really does amortise.

## Scope — mechanical but real
1. **`state`**: replace the 66 individual pushes with one region and `plan.at(name)` offsets.
2. **`placement`**: the per-token/per-chunk functions become the arena's `plan`/`perToken`; the reservation is **derived** from the arena, not asserted against a
   parallel hand-maintained sum (the gate's byte-exact carve assert must keep meaning something — it should now compare against `plan().total`).
3. **`logits`**: split out behind a `logits_rows` window. **68 % of the per-token base is a full vocabulary row per token**, and only the last row is needed to
   generate. Keep enough rows for teacher-forced quality runs (a named constant with its reason), and make the window explicit.
4. **PLE** is the new limiter at 298,256 B/token: alias the block scratch as a claim (class (b), phase-local to one of 48 layers) and/or move the seven 10,240-wide
   streams to bf16 if the arithmetic allows — **measure** which, do not assume.
5. **Thread the chunk from load-time free VRAM** rather than a frozen constant, with a sane maximum and a printed report (`chunk: N tokens, scratch M B, free V B`).
6. **Then measure prefill** at whatever chunk the card yields.

## Acceptance
1. The arena wired, gate green, **guard bands on**, and `plan().total` equal to the carve to the byte.
2. **Per-token scratch and the resulting chunk**, printed at load.
3. **Prefill measured at the new chunk** against `17.668 ms/token = 56.6 tok/s at 448` — same id list extended as needed, p10/p90, **chunk size printed with every
   number**, and the **tier stream per token** (should fall from 55.4 MB toward ~1.9).
4. Ids exact (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`); KL at 2,048 with chunk stated; both gates.
5. If quality rows are needed for a teacher-forced run, say how many and why — the logits window is a **behaviour change** and must be a stated one.

## Rules
One lane; runs start under load < 1.5; voided runs reported not quoted. Do not delete `CombineLayout.expert` (the four-rank peer gather needs it until I-059). Do not
touch the decode kernel path or the tier's ownership rules. If a buffer cannot be aliased without tripping the read-before-write guard, that is the guard doing its
job — record it and leave that one unaliased.
