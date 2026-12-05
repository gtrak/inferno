# I-126 — lift the chunk cap: turn aliasing on (fix the five intervals) and collapse the PLE's seven streams

## Why, in numbers
After I-125 removes the per-token barrier, prefill's floor becomes the per-**chunk** constant: `3,593 ms/chunk` (fit from 1,024/2,048/4,096). Per token that is **0.88 ms at 4,096** and
**0.22 ms at 16,384** — so the chunk cap is then worth **~1.5–1.7×** on top of I-125. The cap is `chunk_tokens_max = ple.tokens_max = 4,096` (`kernels/ple.zig:65`).

## The two reducible terms (both already measured)
| term | bytes/token | what it is |
|---|---:|---|
| arena, aliasing **off** (`alias_lifetimes = false`) | 884,736 | 67 claims, summed, page-rounded individually |
| arena, aliasing **on** (packer, stage 80) | **319,488** | lifetime-packed — **2.7×**, blocked on five wrong intervals |
| PLE block, outside the arena | **298,256** | of which **286,720 = seven 10,240-wide f32 hyper streams**, phase-local to one layer of 48 |

## Scope
1. **Fix the five declared intervals the first real-checkpoint run proved wrong** — `moe_slots` (host-written constant read by every combine), `stream_in` (read by the combine as its
   residual input), `moe_shared_out` (written in `.router`, read in `.combine`), `gdn_stage_bf16` (two phases), and the attention block's own scratch — **from the launch order in
   `exec.zig`, not from intuition**. Then turn `alias_lifetimes` on.
   - **The epoch guard cannot see an alias overwrite** (it refuses a read of a buffer nobody wrote, not a read of bytes an alias clobbered). So proof is by **bit-identical outputs against
     the un-aliased build**: same ids, same logits, on real forwards at more than one chunk.
2. **Collapse the PLE's seven hyper streams to one buffer** if they are truly phase-local (they serve one layer), or to the minimum the phase order allows. Say which.
3. **Raise the chunk** to whatever the reduced per-token term affords, up to and past 4,096 (the `ple.tokens_max` cap moves with the PLE block's own scratch).

## Acceptance
- **Per-token scratch before/after**, the **chunk the loader now derives**, printed from the load line.
- Prefill at the new chunk against **7.824 ms/token = 127.8 t/s at 4,096** (and whatever I-125 delivered, stated).
- **Bit-identical** ids and logits vs the un-aliased build at two chunks.
- Both gates, guard bands on.

## Rules
Two measurement runs then report; `--warmup 12`; chunk and burst stated. **If an alias cannot be proven safe, leave it unaliased and say which** — a smaller proven win beats a bigger
unproven one, and the guard band cannot catch this class for us. Do not touch the kernels, the fetch, or placement.
