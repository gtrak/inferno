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
