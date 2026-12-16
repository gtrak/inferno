# hyper: the accounting against basalt's 282 ms/stage — what meets 1.0×, what is excluded

2026-12-16 16:30, worktree `slot-16` at `9f22e88` (clean; **no kernel changed** — the one candidate
this lane priced lost, see §4). Shape: chunk 16,384, walk 2,048, split 13/13/10/12, two-term default
on layers 0-5, quality T=66 KLD 0.05495 (margin 0.00073), digest `09e6f2e816247456`, wall
3,968.759 ms.

Family table (14:14 run): **hyper read+write Σ4 = 1,786.0 ms, /stage 446.5 against basalt's 282 =
1.58×**, the largest remaining gap after gdn in the hyper/gdn pair. `model_inject` (the write,
415.4 Σ4 of it) is already at its byte floor (447 GB/s = 1.00× nominal), so **the whole gap is in
hyper_read** — 1,370.6 Σ4 = **342.7 ms/stage**, against theirs at most 282 and 178 if their write
sits on our floor (1.93×).

## 1. The read family closes against the bench, to 6 %

Launches a chunk = 48 layers × 2 blocks (`attn`/`mlp` `HcBlock`) × 8 walks at walk 2,048 = **768**
(672 one-term, 96 two-term). Bench per 2,048-token launch, `tools/bench/hyper_single_phases.cu` /
`hyper_two_term_phases.cu`, 64 / 128 blocks, locked, `-lineinfo` build of this tree:

| kernel | layers | launches/chunk | ms a launch | Σ4 predicted | share |
|---|---:|---:|---:|---:|---:|
| `ew_hyper_mma_single_layout_bf16` | 6-47 (42) | 672 | **1.560** | 1,048.3 | 76 % |
| `ew_hyper_mma_bf16` (two-term) | 0-5 (6) | 96 | **2.535** | 243.4 | 18 % |
| launch/tail overhead left over | — | — | — | 78.9 | 6 % |
| **measured family** | | | | **1,370.6** | |

672 × 1.560 + 96 × 2.535 = 1,291.7 ms, i.e. 94 % of the measured 1,370.6 — the family is these two
kernels and a launch-tail residue, nothing else. So the component's gap is the one-term layout
block (76 % of the read) plus the two-term block (18 %, kept for the 0.00073 KLD margin).

## 2. The one-term block at engine shape, ncu'd (`--section SpeedOfLight,MemoryWorkloadAnalysis`)

`ew_hyper_mma_single_layout_bf16`, 64 blocks x 256 threads, 2 blk/SM, 49,700 B shared, 126 regs,
0 spills, sm 2.64 GHz:

| metric | value | floor at this shape |
|---|---:|---:|
| duration (ncu / bench) | 1.68 / **1.560 ms** | — |
| Compute (SM) throughput | 33.4 % | 27.0 GFLOP / 55.73 TF = **0.48 ms** |
| DRAM throughput | 34.25 % = 167.5 GB/s | 281 MB / 448 GB/s = **0.63 ms** |
| L2 throughput | 29.95 %, hit 75.9 % | 1.17 GB / 2.32 TB/s = **0.50 ms** |
| achieved occupancy | **27.1 %** (13 warps/SM) | 2 blk/SM by 128 regs and 49,700 B (rule 37) |

DRAM bytes close exactly: 3 activation reads of the 84 MB hyper tensor (252 MB) + the 21 MB
`mixed` write + injection = **281 MB**, i.e. **90 % of the block's DRAM traffic is the same
activation read three times**. No floor is above 0.63 ms, so the block runs at **2.5× its own
memory floor** and is latency-bound at rule 37's 2-blocks/SM ceiling — not bandwidth- or
compute-bound.

Stall attribution (`--section SourceCounters`, 146,731 warp-stall samples, mapped to source lines
with `nvdisasm -g` on a `-lineinfo` cubin):

| term | samples | executed warp-insts |
|---|---:|---:|
| `hm_pair` — the A/B fragment shared loads (`LDS`, conflict-free) | **22.9 %** | 14.8 % |
| the `mma.sync` itself (`hm_mma`) | **21.9 %** | 8.5 % |
| the scale pass (batching exposed loads, 16 in flight already) | **10.3 %** | 1.9 % |
| weight-slab fetch + `LDG.128` stream (`hm_fetch_down/up`) | 9.3 % | 16.3 % |
| `ew_sigmoid` expression in the `up` epilogue | 5.6 % | 16.3 % |
| `ew_sigmoid`'s three `assert`s | 5.2 % | 11.2 % |
| `up` epilogue activation re-read (`raw * scale * gain`) | 5.4 % | 4.0 % |
| activation staging (`hs_activation_store`) | 6.0 % | 10.2 % |
| barrier wait (`if (next < lowrank)`) | 4.0 % | 1.2 % |

## 3. Which sub-kernels meet 1.0×, and what is excluded

| sub-kernel | ours / stage | vs 282 | status |
|---|---:|---:|---|
| `model_inject` (write) | 103.9 | — | **meets 1.0× of its own floor** (447 GB/s of 448 nominal). Excluded from further work: no byte below the floor. |
| one-term read, 42 layers | 262.1 of the read's 342.7 | — | 2.5× its own floors at 27 % occupancy; byte-identical levers spent (§3.1), remainder excluded (§3.2). |
| two-term read, 6 layers | 60.9 of the read's 342.7 | — | **excluded for quality**: two-term on 0-5 is what buys the T=66 KLD 0.05495 against all-one-term 0.05613 (0.00045 *out* of the bar). Removing it is not a kernel cut, it is spending the quality margin. |
| launch/tail residue | 19.7 | — | the 6 % that does not close against the bench (§1). |

The read as a whole is **342.7 ms/stage = 1.22× their entire read+write budget**, and 1.93× their
read if their write sits on our byte floor.

### 3.1 Spent tonight, all byte-identical, all on this block

conflict-free slab store 1.050× (`bcd918d`) · batched exposed loads in `hs_up`/`hs_inject` 1.056×
(`a080e5c`) · injection dot fused into the `down` staging 1.028× (`cf4b845`, 1.038× in-tree) ·
conflict-free `a`/`mixv` rows + the same cuts on the two-term block 1.185× (`ef95b49`). The
one-term block is 1.561 ms a 2,048-token launch against 2.191 ms before the layout work.

### 3.2 Excluded, each with the reason that blocks it

1. **The scale pass's activation read** (10.3 % of samples, 84 MB a launch = 30 % of the block's
   DRAM). Cannot be fused into the `down` staging — the staging needs the scale the pass produces,
   and buffering a row is 1.31 MB of shared. It is also already at MLP 16 (16 batched `LDG`, then
   16 FFMAs in ascending order, rolled 5x), so the remaining cost is one exposed L2/DRAM latency a
   round. Its per-lane sum order (`i = lane + 32k`) is what makes it byte-identical; a `float4`
   load moves which lane sums what. **KLD arm only.**
2. **The `up` epilogue's activation read** (5.4 % of samples, the second 84 MB a launch). The
   epilogue's lane holds two columns x four tokens x four streams, i.e. a different partition of k
   from the staging → a reassociation, and it would hold 32+ accumulators a lane. **KLD arm only.**
   (Fusing the *injection* was byte-identical and is already done — that was the third read.)
3. **`hm_pair` / the fragment loads** (22.9 % of samples, 14.8 % of instructions): 0 excessive
   wavefronts of 16.26 M, so the conflicts are gone; the 8-warp A redundancy is the m16n8 tile's
   own shape and 2 blk/SM is rule 37's ceiling. A wider tile is the only lever and it is blocked:
   M = 64 asks 116,772 B against the 101,376 B block limit, and M = 32 on the two-term block was
   measured **+22.7 %** when it dropped from 2 resident blocks to 1 (`455a508`).
4. **The weight stream** (9.3 %): 1.17 GB through L2 a launch, 838 MB of it the two 6.55 MB mix
   matrices re-read by all 64 blocks. The `1/M` term is the tile size, blocked as above.

## 4. The candidate this lane priced, and why the tree is unchanged

`--section SourceCounters` attributed **11.2 % of the block's 85.66 M executed warp-instructions**
(9.63 M) to the three `assert`s in `ew_sigmoid`, which the `up` epilogue inlines 1,280 times a warp
a launch (`value == value`, `result >= 0`, `result <= 1` — a domain guarantee of
`1/(1+expf(-v))`). Static instructions in the block: **18,016 → 11,840 (-34 %)**; interleaved A/B
in one locked session, two rounds each:

| arm | round 1 | round 2 |
|---|---:|---:|
| before (asserts present) | **1.560** | **1.562** |
| after (asserts deleted) | 1.572 | 1.573 |

**Deleting 11.2 % of the executed instructions made the block 0.7 % slower**, and it was reverted.
That is the useful result: the block is **not issue-bound** (0.14-0.19 issued warp-insts a
scheduler-cycle at 27 % occupancy), so no instruction-count cut on this block pays — the remaining
terms in §2 are latency and bytes, not instructions. Two secondary readings: the asserts were never
on the critical path, and any future `-DNDEBUG`-style global assert strip would be worth ~0 % here.

## 5. What that leaves for the family

- **Byte-identical: nothing identified at ≥1.05×.** The three named remaining terms (§3.2) are one
  data-dependence barrier and one reassociation, i.e. two KLD arms, plus a tile size that rule 37
  and the 101,376 B shared limit close.
- **The only route to 1.0× against 282 is arithmetic**: fuse the scale pass or the `up` epilogue
  read (each worth ~0.19 ms of a 1.56 ms launch = 12 %, i.e. ~1.14x on the one-term block, ~8 % on
  the family) and pay for it in KLD. Margin today is **0.00073** at T=66; a 4-chunk probe
  (`qualitygate --chunks 4 --kld-t 512`) is the cheap price to quote it, and the parent's sign-off
  is required before any arithmetic is wired.
- **Order of magnitude, stated so the family's fate is not confused with this kernel's:**
  hyper_read is **13.4 % of the Σ4 family compute** (1,370.6 of 10,229.3) and the family's gap to
  basalt's 282 is 164.5 ms a stage = **4.1 % of the 3,968.759 ms wall**. Closing half the read's
  gap byte-identically would be ~2 % of the wall; closing it with arithmetic costs quality margin
  that the two-term default already spends most of.

## Provenance

| arm | log |
|---|---|
| bench, before/after the assert deletion, A/B interleaved, 2 rounds | `/tmp/sl16/hp_before`, `/tmp/sl16/hp_after`, console 16:22-16:23 |
| ncu SourceCounters + WarpStateStats, layout block, walk 2,048 | `/tmp/sl16/layout_ncu.ncu-rep`, `/tmp/sl16/src.csv` |
| ncu SpeedOfLight + MemoryWorkloadAnalysis, same shape | console 16:24 (Duration 1.68 ms, DRAM 34.25 % / 167.5 GB/s, L2 hit 75.9 %, occ 27.08 %) |
| source-line attribution | `nvdisasm -g` on `/tmp/sl16/ew.cubin` (`-lineinfo`) mapped onto `src.csv` |
| digest / lane-gate | **not re-run: no kernel changed this lane** (`git status` clean at `9f22e88`) |
