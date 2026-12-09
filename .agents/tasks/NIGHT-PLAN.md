# NIGHT PLAN — beat basalt, executed relentlessly

**Operator's mandate: beat basalt or the project is cancelled.** Basalt reaches **5,500 t/s at a
16,384-token prefill chunk** on this box (PCIe 4×4) and roughly **250–500 t/s effective decode**
(the 102–192 raw figure multiplied by their `--spec 8 --suffix-draft 8`). Everything below serves that.

## Verified state at the start of this plan

| | value | note |
|---|---|---|
| 16 k chunk wall | **25,058.1 ms = 654 t/s** | measured **after** the embedding-staging fix; pending the lane's determinism verdict |
| 4 k chunk wall | **9,554.965 ms = 428 t/s** | **history stands**: byte-identical before AND after the fix |
| KLD | **0.05493** at T=512 (reproduced to every printed digit post-fix); 0.05515 at T=66; bar 0.05568 | the corruption never touched it — a 512-token chunk is far below the bulk window |
| expert tile | 28.98 TF = 88 % of this box's 32.9 TF peak | not the limit |
| hyper / GDN | 243 µs/token at **5.8 TF of 18.1** / 169 µs/token at **0.93 TF of 24** | the two remaining kernel terms |
| links | four **independent** x4s = 26.43 GB/s aggregate; P2P 0.61× local | measured (`405c690`) |
| kernels | 91 % of the wall, all single-card | the 4× does not exist yet |

**The critical correctness finding (closed)**: the shipped 16 k forward was **nondeterministic**
(247,194 of 248,320 logits values differed between identical runs; max |d| 3.71) because
`State.uploadRawAt`/`uploadF32` **cycled a 1 MiB pinned staging window through `cuMemcpyHtoDAsync`
without waiting for the DMA reading it**, so any upload larger than `bulk_staging` (62.5 MiB) landed as
a mixture of two adjacent windows, differently each run. Fix `9ebe28f`, ledger `3068ec8`, gate FULL green
(748 s at `9ebe28f`), and the forward is **byte-identical across runs and across processes at both
15 k and 4 k** (digests `3817c4a7752d9132` / `fcb9ded94cf95932`).

**Scope, corrected by measurement (my first estimate was wrong by 30×)**: not "every prefill above ~400
tokens" — only uploads above the 62.5 MiB bulk window enter the racy loop. The embedding upload is
`tokens × 5,120 B`, so the affected prefill is **every chunk above 12,804 tokens**. Chunks of 4 k and
8 k were measured **clean**, and so was the T=512 KLD arm. **Only the pre-fix 16 k history is void; our
4 k history and every quality number stand.** The 16 k wall was re-measured after the fix and is
unchanged (25,058.1 ms → 654 t/s), so nothing in the throughput story needs re-costing.

## The loop, sped up (this is why the night is structured this way)

| change | what | effect |
|---|---|---|
| **tiered gate** (`tools/lane-gate.sh`) | intermediate commits run the device-free shard + build + lint (~60 s), **not** the 500–680 s `tier FULL` | ~10 min saved per commit |
| **dev wall** (`tools/dev-wall.sh`) | warm-up 1 instead of 12, clearly labelled **UNQUOTABLE** | 16 k: ~450 s → ~175 s; 4 k: ~180 s → ~70 s |
| **rule** | a number that goes in a commit message still comes from `/tmp/wallrun.sh` (6 samples, warmup 12) and `tools/gate.sh` → `tier FULL` | discipline preserved |
| **measurement hygiene** | quote `buff/cache` with every wall (a 49.8 GB pin once dropped the same binary from 655 → 407 t/s) | avoids a repeat landmine |

## Work order (relentless, one GPU lane at a time)

1. **Finish the determinism lane** (`7ef346d9`): 4 k verdict, KLD arm, corrected ledger. *Gate: byte-identical
   logits twice in-process and across processes, at 16 k and 4 k.*
2. **Layer-split walk + handoff** — `DESIGN-layer-split.md` §2–§3. Layer range per rank, activation
   handoff over P2P (16.5 µs/token by design), state owned by the rank owning its layers,
   micro-batches per stage. *This is the architecture: the only path to 4×. Intermediate walls are not
   evidence; the lane is judged when the flag flips and the complete machine runs.*
3. **Hyper kernel** — 243 µs/token at 5.8 TF of 18.1. Same method that took the expert tile 16 → 29 TF:
   find the bound with counters, then fix that bound.
4. **GDN** — 169 µs/token at 0.93 TF of 24. Prove or disprove the sequential-recurrence bound (time per
   token vs sequence length); if serial, the chunked formulation.
5. **Re-measure the whole machine**, tune micro-batch size inside the split, then quote.

## The ladder, and what "movement" means

| step | t/s |
|---|---:|
| today (valid) | 654 |
| + hyper/GDN kernel work | ~750–800 |
| + complete four-card layer-split (m=4, design's own projection) | 1,483 |
| + m=6, + FP4 MMA 2-term split, + continuous batching | 5,500 territory |

## Non-negotiables

- One engine process at a time; `tools/gpu-lock.sh` for every wall; never build/test/bench during a
  wall; foreground commands; never sleep or poll.
- A quoted number needs `/tmp/wallrun.sh` + `tools/gate.sh` → `tier FULL`.
- Any activation-numerics change owes a 100-chunk KLD at `--kld-t 512` (810 s, effective bar 0.05546).
- Commit each green step immediately; an uncommitted tree is worth nothing if a lane is cut off.
- **Never quote a number measured on a forward whose output is not proven reproducible.** That is the
  lesson of tonight, and it outranks any wall.

## Result — step 2, the layer-split walk and activation handoff (2026-12-09)

**Pipelined, not the prototype.** The serial handoff was built first (`43953a5`) and measured, then
replaced by a point-to-point signal per edge (`ba9d534`): `publish`/`awaitPublished` orders the
producer's write against the consumer's copy, and `markCopied`/`awaitCopied` stops the producer
overwriting the buffer the consumer is still reading out of. It is a four-deep pipeline whose depth
is one slice of lookahead per edge, which is all a linear chain needs.

**The identity gate is byte-exact.** `host/tests/real_layer_split.rs`: the replica plan's 66-row
logits window over a **4,096-token chunk** against the four-stage split's — 16,389,120 f32 compared
as bits, 0 differ, all four ranks reporting their own twelve layers and the head rank reporting the
single-device top-1 (248046). 149.3 s, run by hand (`INFERNO_SHARD_LOAD=1 INFERNO_LAYER_SPLIT=1
INFERNO_CHUNK_TOKENS=4096`) and registered in `tools/real_checkpoint_gate.py`'s `NAMED_SKIP` like
`real_tp4_dense`. `tools/gate.sh` → `== gate passed (tier FULL)` on the final commit.

**Per-rank memory at a 16,384-token chunk with a 4,096-token walk** (the load print, measured):

| term | per rank |
|---|---:|
| KV (3 indexed layers of its 12) | 100,663,296 B |
| state (indexer + 9 GDN recurrent + mRoPE + the arena) | 2,976,808,960 B |
| **reserved tail of the arena** | **3,077,472,256 B** |
| of which the forward arena at the 4,096-token walk | 2,923,208,704 B |
| dense weights (step 1's plan) | 1.18–1.91 GB |
| expert tier: 6,144 slabs, 480 hot in the arena + a pool of 3,664–3,928 | ≈ 11.5–12.2 GB |

The pool counts matter more than the total: the design's step 4 asked for ~4,339 slabs of residency
per rank at m=4, and the arena the micro-batch freed **already gives 4,144–4,408** (hot + pool) on
each rank. The residency gain that the design priced as step 4 is therefore mostly present at m=4;
what step 4 still owes is making the *hot* half a useful set rather than 480 slabs of one route.

**UNQUOTABLE directional datapoints** (`tools/wallrun-flags.sh`, warmup 1 / 6 samples,
`--dense-mode layer-split`; `buff/cache` 56–58 GB):

| arm | serial (barrier) | **pipelined (gates)** | single card, same chunk |
|---|---:|---:|---:|
| chunk 4,096, m=1 | 7,758.4 ms = 528 t/s | 7,766.6 ms = **527 t/s** | 9,602.9 ms = 427 t/s (dev wall) |
| chunk 16,384, m=4 | 24,766.8 ms = 662 t/s | 15,806.1 ms = **1,037 t/s** | 25,008.5 ms = 655 t/s (`12c2730`) |

The m=1 arm is the control: one slice cannot overlap, so the pipelined mechanism must cost nothing —
0.1 % apart. The m=4 arm is **1.57×** the serial prototype and 1.57× the single card on the same
chunk. The dev-wall 4k split number being *ahead* of the single card is residency, not compute: rank
3's tier is warm after warmup (0 cold fetches) where the single card's 2,258-slot pool cannot hold a
4k chunk's working set. **None of the four numbers above may be quoted**; they are warmup-1 medians.

**What step 5 (full re-measure) must test**, in order:
1. **The M7 KLD arm at the micro-batch width** — micro-batching is not expected to be bit-identical to
   a single walk (the NVFP4 router is discontinuous, `plan.md` §7i) and the banded logits API is
   walk-scoped, so the 4-slice path's numerics are *unverified* by this lane. 100 chunks, `--kld-t
   512`, bar 0.05546.
2. **A quotable wall**: `/tmp/wallrun.sh` at 16k for `replica`, `layer-split` m=1 and m=4/m=6, per
   token, with `buff/cache` quoted beside each.
3. **Determinism at m=4**: the same chunk twice, byte-compare (the m=1 identity is not evidence for
   the multi-slice path's scheduling).
4. **Per-rank fetch attribution** (`INFERNO_FETCH_AUDIT=1`): span/exposed/assembly on each of the
   four ranks, because the aggregate wire now rises while each link's span falls (design §2.4).
5. **Whether the last stage is the critical path** — rank 3 carries `lm_head`, the final mixer and a
   larger dense set; if it is, the design's step 7 (unbalanced 9/12/14/13) is the next lever.
6. **Decode through the split at batch 1**, which is the design's §4 claim (cross-rank state reads
   cost nothing there) and is not exercised by anything in this lane.

**Defect classes found by this lane, recorded because they are the shapes that will recur:**
- the expert tier admitted its hot slabs with the *shard's* slab numbering (`layer * 128 + local`)
  while a layer split's walk writes `(layer - first) * 512 + expert`, so a rank multiplied another
  expert's weights and every aggregate number stayed healthy. Fixed in `43953a5` by making the
  arena-slot decode one function, `arenaSlabPair`.
- `tools/lane-gate.sh` ran its two `zig build` steps from the repo root, where there is no
  `build.zig`: both were red with "no build.zig file found" on first use, which is the shape of a
  gate step that never runs. Fixed in `0fef5de`.
- `stageIsLast` was briefly defined against `placement.layer_count` (48) rather than the model's own
  layer count, which the *tiny fixture* walk caught as an assertion failure: the fixture is why the
  predicate takes `layers` as an argument.
