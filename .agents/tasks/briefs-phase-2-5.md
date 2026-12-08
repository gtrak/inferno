# Phase briefs — paste-ready, one lane each

Written by the operator-side orchestrator. Every brief assumes the hard rules in
`.agents/tasks/CAMPAIGN-basalt.md` (single occupancy, foreground walls, commit needs a wall **and** a
green `tier FULL` gate, KLD <= 0.05568, delete diagnostics, never revert another lane).

---

## PHASE 2 — pinned-RAM expert cache + in-place reads

```
PHASE 2 — PINNED-RAM EXPERT CACHE + IN-PLACE READS.

The fetch gate is 1,353 us/token: bounce-slot host wait 884 + assembly 441 + issue 13, over 40.5 GB
per 4,096-token forward at 8.33 GB/s (INFERNO_FETCH_AUDIT: 14,704 slab copies in 1,496 batches).

MEASURED (Phase 0, do not re-derive):
- A kernel reading mapped-pinned host memory IN PLACE sustains 6.68 GB/s at a 2.77 MB slab (6.53 at
  410 KiB, 6.37 at 205 KiB) vs 7.21 GB/s for cudaMemcpyAsync — 0.91-0.93x, i.e. the same link.
  64 blocks == 1024 blocks: link-bound, not latency-bound.
- cudaHostRegister REFUSES a file-backed mapping ("invalid argument", measured). The checkpoint
  mapping can NEVER be read in place. In-place reads require ANONYMOUS PINNED memory — hw/api.zig
  exposes cuda_context.MappedHostBuffer (cuMemHostAlloc, mapped) for exactly this.
- Today: model/multi.zig's SlabSource.fill assembles a cold slab from the mapping into a rotating
  host bounce (loaded.zig assembleSlabBytes; a slab image is up to 12 contiguous records at fixed
  offsets, zeroUncovered() zero-fills the gaps), then it is copied into a 4.9 GiB VRAM pool of
  1,898 slots. RAM is 62 GB total; the checkpoint is 124 GB; the expert tier is 68.1 GB.

BUILD, in this order, committing each green step:
1. A pinned host expert cache: one large MappedHostBuffer, slab-granular (2.77 MB/expert), filled
   from the mapping on first use and REUSED ACROSS FORWARDS (today it is refilled every forward).
   Size it from free RAM while leaving the page cache room for the rest of the checkpoint; print the
   chosen size and the hit rate under an audit env var.
2. A transport that hands the tier the DEVICE ALIAS of a cached slab, so the expert tile reads it in
   place: no bounce, no per-forward assembly, no VRAM staging copy. Keep the existing path as the
   miss fallback and as the default if the new one does not win.
3. Point the expert pointer tables (weight_table/scale_table) at the aliases. DO NOT change the
   expert kernels' arithmetic — this is a transport/pointer change, so the expert oracles must stay
   bit-identical.
4. Measure: INFERNO_FETCH_AUDIT=1 — the bounce wait and `exposed` must fall — then the wall.

ACCEPTANCE: expert oracles bit-identical, KLD <= 0.05568, gate FULL green, wall below Phase 1's.
If in-place reads underperform the microbench in situ, report the measurement and leave the old path
default — a priced NO is a valid result.
```

---

## PHASE 3 — expert-parallel experts across four ranks

```
PHASE 3 — EXPERT-PARALLEL EXPERTS.

placement.DenseMode.expert_parallel already exists and the state-grid test already sweeps it ("dense
replicated, experts computed by their owner and exchanged by expert id"); weights/shard.zig already
assigns expert -> .expert_parallel. The forward loads .replica today.

ALREADY PRICED (spike in /tmp/laneSpike, recorded in .agents/tasks/plan-to-2000.md): per batch of 10
experts / 800 rows — today 4,120 us; dispatch-in + compute + combine 2,525 us (1.63x); resident
steady state 217 us (19x). The killer is the COMBINE: a down projection returns 2,560 wide f32
(10 KiB/row), so the combine costs 348 us/batch — 1.6x the batch's compute and un-overlappable. A row
must also be sent once per destination card (~3.77 of them): 3.80 GB in + 7.60 GB of combine out per
forward. P2P works on this driver (operator confirmed).

MITIGATIONS, try IN THIS ORDER and measure each:
 (a) bf16 combine products instead of f32 — this changes an activation operand, so it OWES a
     dedicated 100-chunk KLD arm before it can even be considered;
 (b) scatter-into-combine via destination_rows, the way the existing combine already scatters;
 (c) expert placement that maximises same-rank hits (a token's 10 experts straddle ~3.77 ranks).

BUILD: each rank owns 1/4 of the tier, reads its own experts (Phase 2's pinned cache if landed) and
computes locally; activations are dispatched by expert id; products combined.

ACCEPTANCE: expert oracle bit-identity, real_layers within its routed tolerance (2e-3, reason in the
comment), KLD <= 0.05568, gate FULL green, wall measured against Phase 2's, and the combine cost
reported as MEASURED per batch. If the combine makes it break even or worse, STOP and report that
with numbers — that keeps the campaign on Phases 1+2+4, which do not depend on it.
```

---

## PHASE 4 — TP4 dense

```
PHASE 4 — TP4 DENSE.

The block/attention term is ~715 us/token on one card (attention/GDN block 254 + hyper 215 + dense
110 + gdn 136); TP4 divides it by up to 4 for one all-reduce per layer (hidden 2,560 = ~10 KB per rank
per collective at a 4k chunk, trivial against 40 GB of expert wire).

placement.DenseMode.tensor_parallel already exists; weights/shard.zig already assigns lm_head and
linear_attn to .tensor_parallel; the state grid already reserves tp=4 via bytes_per_rank. The
collectives do NOT exist — that is the work.

ORDER (each step independently valuable, commit each):
1. The all-reduce primitive over 4 ranks on separate streams, with a unit test that sums 4 known
   vectors EXACTLY and a timing for 10 KB and 20 KB payloads.
2. lm_head (one tensor, no layer loop, exact oracle), then linear_attn, then the attention
   projections.
3. Keep .replica behind a flag; a TP4 default that regresses must not land.

ACCEPTANCE: per-family oracles (kernels.attention., kernels.gdn., kernels.gemv.) bit-identical or
within a STATED all-reduce bound, real_decode's chunk-vs-step invariance, KLD <= 0.05568, gate FULL
green, wall measured, and the all-reduce cost per layer reported as measured.
```

---

## PHASE 5 — kernel efficiency

```
PHASE 5 — KERNEL EFFICIENCY (co-equal with the parallelism).

Measured ceilings on this card:
- moe_grouped_dequant_hmma (expert dequant tile): 10.4 TF of 18.1 TF bf16. Block 32->64 rows and
  128->256 threads are BOTH measured neutral (+0.11% / -0.10%), so it is neither
  dequantisation-bound nor occupancy-bound. Find the real bound (shared 63,552->80,960 of 101,376 B
  opt-in, register pressure, store pattern, tile_k substrate) with an A/B or counter argument
  BEFORE changing anything.
- ew_hyper_mma_bf16: 5.8 TF of mma. A tile_k=32 double-buffered pipeline was measured: both halves
  earn 3.3-3.4% but the substrate costs 11.6% -> declined. Look for a different decomposition.
- gdn_prefill: 0.93 TF = 3.9% of FFMA. Stage E is 1.50x but broke prefill-vs-decode invariance
  (7.9e-8 -> 6.37e-3) and the state (1.06e-6 vs its 5.65e-7 bar) — revisit with a 2-TERM SPLIT so
  the rounding stays exact.
- dense staged (gemv_q8_rows_mma_staged): 110-137 us/token at 10.4 TF against an 18.1 TF pure-shape
  ceiling; 5.2 ms per launch.

Pick the ONE family with the biggest measured headroom, fix it, prove it with per-family TF
before/after plus the wall. These are the expert and dense paths: do not change arithmetic semantics.

ACCEPTANCE: the family's own oracle identical, KLD <= 0.05568, gate FULL green, wall measured.
```

---

## Parent-side verification protocol (run by the orchestrator on every lane completion)

1. `git log --oneline -8` and `git status --short` — is the tree clean, are the claimed commits real,
   and is there an untracked probe left behind?
2. Re-run the wall myself, foreground, nothing else on the box:
   `/tmp/wallrun.sh verify-<phase>` (and `WALL_CHUNK=16384` when the phase is about the 16k chunk).
3. Re-run the gate: `env -u INFERNO_MODEL_DIR -u INFERNO_SHARD_LOAD tools/gpu-lock.sh bash -c
   'unset INFERNO_GPU_WAIT; tools/gate.sh'` → must print `== gate passed (tier FULL)`.
4. `target/release/qualitygate --chunks 100` → KLD <= 0.05568.
5. Only then launch the next phase; if a check fails, send the child the exact defect (resume the
   same session — its context is worth more than a fresh one) and do not advance.

---

## The gate arithmetic for Phase 1 (computed from `bytesOf`, exact — do not re-derive)

`batchRowsUpper(4096, top_k 10, capacity 10)` = **41,032 rows** = **10.02 rows/token** today.
With `moeRows` tiling at 2,048 and a 16,384 chunk: **20,552 rows over 16,384 tokens = 1.254/token** —
an 8x cut.

| term | today (4k chunk) | tiled (16k) | saves |
|---|---:|---:|---:|
| slot-scoped MoE (`gate_up` + `act` + `down_out`) | 179,515 | 22,479 | **157,036** |
| PLE block, tiled | 184,320 | 23,040 | **161,280** |
| `moe_expert_out`, tiled with the combine | 102,400 | 12,800 | **89,600** |
| **subtotal** | 1,077,248 | | **407,916** |

**1,077,248 − 407,916 = 669,332 B/token — still 38,704 ABOVE the 630,628 gate.**

So **tiling alone does not fit; bf16 on the GDN value buffers and the attention family (~86 k) is
what closes it**, landing at **~583,332 B/token**. Both cuts are required — a lane that lands only
the tiling must not report the phase as failing, it must continue to the bf16 step.

---

## TIERED-CACHE LANE (operator's architecture decision, `80ed559` — this is the one that matters)

```
REPO: /home/gary/dev/inferno. Read .agents/tasks/CAMPAIGN-basalt.md's ARCHITECTURE DECISION section
first; it is the operator's directive and it supersedes any earlier plan.

ARCHITECTURE (fixed by the operator): experts are resident and treated as a THREE-LEVEL CACHE, and
PLE is SSD-offloaded in basalt's --ple-io style.
  L1 VRAM   hot set per card. Decode's working set is small and heavily reused; prefill at 16k touches
            17,777 slabs and cannot be hot.
  L2 DRAM   ~33-35 GB pinned, ANY card reads it zero-copy over its own link (6.3-6.7 GB/s measured).
  L3 SSD    PLE only (51.2 GB table, ~4.6 KB of rows per token). NO expert traffic from disk: the
            full 68.1 GB tier fits in 33.3 GB VRAM + 34.8 GB DRAM even at a 262k context.
Budget check to keep in the code's comments: 15.38 GB/card - KV 1.6 (layer-split at 262k) - dense 1.8
- arena 2.9 (m=4 micro-batch) - PLE 0.75 = 8.3 GB/card free for experts.

WHY IT IS THE HIGHEST-VALUE BUILD: it removes the assembly (~200 us/token at 16k) and the bounce wait,
AND it decouples where weights live from how compute is split — which is what makes TP4-for-decode and
PP4-for-prefill both possible. It does NOT reduce the bytes: 3.0 MB/token at a 16k chunk is a property
of the tier and the chunk; 51 % of it comes from VRAM and 49 % from DRAM.

MEASURED FACTS (do not re-derive):
- Phase 0: a kernel reading mapped-pinned host memory in place sustains 6.68 GB/s at a 2.77 MB slab,
  0.91-0.93x the cudaMemcpyAsync path, and 64 blocks == 1024 blocks (link-bound, not latency-bound).
- cudaHostRegister REFUSES a file-backed mapping ("invalid argument", measured). In-place reads must
  come from ANONYMOUS PINNED memory: cuda_context.MappedHostBuffer (cuMemHostAlloc, mapped).
- Today a cold slab has no pinned copy: model/multi.zig's SlabSource.fill assembles it from the
  mapping into a rotating host bounce (loaded.zig assembleSlabBytes; up to 12 contiguous records at
  fixed offsets, zeroUncovered() zero-fills the gaps), then copies it into a VRAM pool.
- RAM 62 GB total; expert tier 68.1 GB; the PLE table is already mapped-never-resident (loaded.zig:2463).

BUILD, in this order, committing each green step immediately:
1. A pinned host expert cache (one large MappedHostBuffer, slab-granular, filled from the mapping on
   first use, REUSED ACROSS FORWARDS) with an LRU that reports hit rate under an audit env var.
2. A transport that hands the tier the DEVICE ALIAS of a cached slab so the expert tile reads it in
   place: no bounce, no per-forward assembly, no VRAM staging copy. Keep the existing path as the miss
   fallback and as the default until the new one wins.
3. PLE: read its rows from SSD on demand with prefetch, in the --ple-io style, so it stops competing
   for RAM. Measure the latency it adds per token and keep it off the critical path.
4. Report: the cache's hit rate, the assembly time eliminated (INFERNO_FETCH_AUDIT), the fetch span and
   exposed figures, and the 16k wall before/after.

ACCEPTANCE: expert oracles bit-identical (this is a transport change, not arithmetic), `tier FULL`
green, fetch audit shows the assembly and bounce wait gone, and the 16k wall measured as a default.
Quality arm is owed ONLY if activation rounding moves; say which.
```

---

## HYPER LANE — `ew_hyper_mma_bf16`, 243 us/token at 5.8 TF of 18.1 (the #1 kernel on the board)

```
Measured at a 16,384-token chunk (INFERNO_KERNEL_AUDIT): ew_hyper_mma_bf16 = 3,984.4 ms/forward =
243 us/token = 16 % of the wall, 97 launches (2 per layer), 41 ms per launch. Ceiling 18.1 TF bf16 on
this card; we run 5.8. It is the largest single kernel family now that the expert tile is at 88 %.

ALREADY TRIED AND DECLINED: a tile_k=32 double-buffered pipeline — both halves earn 3.3-3.4 % but the
substrate costs 11.6 %, so it was rejected. Do not re-propose it without a different substrate.

THE QUESTION TO ANSWER FIRST: is the hi/lo bf16 split doubling the MACs? Commit `477a382` records
"hyper connections -> real m16n8k16 GEMM, hi/lo bf16 split, register prefetch". If the weights are FP8
and are expanded into two bf16 halves, then every multiply is done twice and the *useful* rate is
2 x 5.8 = 11.6 TF (64 % of peak) — in which case the win is not in the MMA at all but in avoiding the
split: a native FP8 MMA path with per-block scaling, or an int8 path (the dense families already run
`gemv_q8_rows_mma_staged` at 10.4 TF), or dropping to one bf16 term where the oracle allows it.

Plan: (1) establish the bound with numbers — instruction mix, MMA occupancy, whether the split is
present, and what fraction of the 41 ms/launch is MMA vs unpack/convert; (2) fix the bound you measured;
(3) prove it with the family audit before/after AND the 16k wall, as a default with no env.
If the answer is "the split is inherent and 5.8 TF is the honest number for a 2x-MAC path", say so with
the evidence — that redirects the night to GDN (0.93 TF) instead.
```

---

## GDN LANE — `gdn_prefill`, 169 us/token at 0.93 TF = 3.9 % of FFMA

```
Measured at a 16,384-token chunk: gdn_prefill = 2,767.2 ms/forward = 169 us/token = 11 % of the wall,
36 launches, 77 ms per launch, at 0.93 TF against a ~24 TF FFMA peak.

KNOWN: stage E is a 1.50x win but it broke the prefill-vs-decode invariant (7.9e-8 -> 6.37e-3) and the
state (1.06e-6 against its 5.65e-7 bar) — revisit it only with a TWO-TERM SPLIT that keeps the rounding
exact, and prove it against both bars.

THE LIKELY BOUND, to confirm before acting: GDN is a gated delta-net recurrence, which is sequential
along the sequence. At 16,384 tokens that is 16,384 dependent steps per layer, so the parallelism is
confined to the head dimension (48 heads) — which is exactly the shape that yields 3.9 % of peak. If
that is the bound, the fix is algorithmic, not a tiling tweak: a CHUNKED formulation (parallel
intra-block via the delta-rule closed form, sequential inter-block state), which is the standard
treatment for chunked linear attention and turns the 16k-long serial chain into 16k/blocks parallel
work plus a short serial chain of block states.

Plan: (1) prove or disprove the sequential-recurrence bound with a measurement (e.g. time per token vs
sequence length: flat = parallel, linear = serial); (2) if serial, implement the chunked form for the
PREFILL path only, leaving decode's single-step recurrence untouched, and prove the invariant
(7.9e-8) and the state bar (5.65e-7) are held exactly; (3) family audit before/after + the 16k wall.
Any change to activation rounding owes the 810 s KLD arm at --kld-t 512 (effective bar 0.05546).
```
