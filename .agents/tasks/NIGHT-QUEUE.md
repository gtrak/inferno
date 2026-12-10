# NIGHT QUEUE — dispatched sequentially, one GPU lane at a time

**Lesson from tonight:** three lanes on one GPU cost more than they gained (co-tenancy voids: `step3-narrow`,
`devwall-fp4x2-4k-bf16`, `warm-w1024-d2` ×2) and each cold worktree build is 5-15 min. So this queue runs **one
GPU lane at a time**, and a lane only starts when the previous one has released the lock.

## Queue, in order

| # | lane | why it is here | expected | state |
|---:|---|---|---|---|
| 1 | **expert-blob prefetch ring** | the one mechanism basalt has that we lack; 262 k is supply-bound (rank 2: **1.52 s of a 1.94 s slice is waiting**) | **646 → 1,500-1,900 t/s at 262 k** if the stall is supply — 2.3-3× | **running** (`69199740`) |
| 2 | **ring follow-ups, per the outcome branch** | operator decision: **prefill first**, and every prefill lever in this queue is decode-neutral or decode-positive by construction (ring = depth, walk = prefill-only, dense/fp4x2 = fewer flops/token, state/KV = more room). See "What is next based on the outcome" in `BACKLOG.md`. | branch A/B/C/D decides: recompute work (fp4x2 fused, hyper) if supply stops pacing; walk-512@262k plus the state carve if the knee still bites; **bulk sequential streaming (`stream_all_min`)** if depth turns out not to matter | next |
| 3 | **walk 512 at 262 k context** | cheap route to the same slabs: frees the arena **and** shrinks the per-slice working set the ~4,200-slab knee is measured on. At 16 k it cost 11 % for +144 slabs; at 262 k the pool is *below* the knee so it could pay. | 646 → 1,000-1,500 t/s if the knee is walk-sensitive | after the ring branch |
| 4 | **state decomposition at 262 k** | 1.38 GB/rank, never decomposed, now the largest reducible consumer with KV fixed at fp16 | names the next lever; possibly 200-400 slabs back | after 3 |
| 4b | **fp8-KV KLD — measured, NOT shipped** | operator is curious, and the arithmetic says it is marginal: fp8 would free 0.80 GiB/card ≈ 280 slabs (646 → ~1,900 at 262 k) but our KLD margin is only **0.00053**. Implement fp8 KV **behind a flag with fp16 as the default**, then run the KLD arm at `--kld-t 512` (810 s, bar 0.05568, baseline 0.05493) and, if the flag is cheap to run at long context, at 262 k as well. **Default does not move regardless of outcome.** | the number itself: delta < 0.0001 → the option is real and cheap; delta ≥ margin → fp8 KV is dead and we stop wondering | after 3 |
| 5 | **q8 panic fix** | the basalt-parity instrument must actually run | enables an int8-parity claim | if time |

## Honest expectations for the morning

- **Big (2-3×, at 262 k):** the prefetch ring. This is the only identified lever of that size, and it is a real build
  (new fetch path, depth policy), so it may land as "ring behind a flag, byte-identical, depth curve measured, 262 k
  arm partial" rather than a finished number.
- **Medium (1.5-2×):** walk 512 at 262 k, *if* the knee is walk-sensitive — cheap to find out.
- **Small but real:** dense `int8x32` (−12.6 % on GDN dense, landed), the state carve.
- **Prefill first** by operator decision; decode gets **one baseline run** only, so that "decode-neutral by design" can be checked
  rather than asserted. Prefill runs layer-split, decode runs TP4 — the switch is what must not be broken by prefill tuning.
- **Unlikely tonight: 5,500.** That needs the 262 k plateau closed *and* the 16 k path improved; closing the plateau
  is the prerequisite, and it is what this queue is aimed at.

## What to read first in the morning

1. `.agents/tasks/BACKLOG.md` — campaign position, every closed item, every deferred one with its trigger.
2. This file's status column, updated as lanes land.
3. `DESIGN-expert-prefetch-ring.md` — the mechanism, with our numbers and basalt's source side by side.
4. The 262 k number: it is the only prefill figure comparable to basalt's 5,500.

## Rules that held tonight and hold now

Byte-identity over everything; KLD only where activation arithmetic changes; no tolerance instead of identity;
`buff/cache` quoted with any wall; 6 samples and warm-up 12 for anything quotable; perfbench voided runs are
re-run alone, never quoted; and **no number measured on a non-reproducible forward** — the rule that found the
nondeterminism bug.
