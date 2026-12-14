# Basalt vs ours — the per-region comparison, with both sides measured

**Read this before closing a region as "at floor."** Twice this project retired a region against *our own*
roofline (bytes moved, instruction pipe) and called it done; this table shows that a floor for our algorithm is
not a rate they cannot reach. Kept as a file so it survives context compaction.

## Provenance (checkable, not remembered)

| number | source |
|---|---|
| theirs, end to end | `~/opt/basalt/pp4.md` **§1 "Baseline — measured"** (their own lab notebook, from `basalt-ctl`) |
| theirs, per family | recorded in the project's pi session log from the analysis pass that read `pp4.md` §1 + their source; re-derivable from `src/models/qwen4exp/kernels/qsa.cu`, `src/prefill/moe_fp4.cu` |
| ours, per region | `.agents/tasks/DEVICE-REGIONS.md` (commit `bcbaed3`, occupancy cells corrected in `a99d416`/`b649cd6`) |
| ours, per rank / end to end | the shipped arm at `7,739.289 ms` (commit `0a0b3cf` + the PLE resume) |

## The basis (get this wrong and every ratio is wrong)

- **Theirs**: per **stage**, 12 layers, **16,384 tokens**, one 16,384-token chunk. Their 4 stages run the same
  numbers, so a stage is a comparable unit to our rank.
- **Ours**: measured per **rank**; ranks own 9–17 layers under the shipped split `17/11/9/11`. Dividing our
  four-rank Σ by 4 gives a **12-layer equivalent**, which is what makes the two columns comparable.
- Earlier measurements were taken at **walk 8,192** and needed doubling to reach 16,384 tokens. Any table whose
  numbers look half of these was not doubled.

## The table — ours at `7,739.3 ms` (2,117 t/s), Σ 14,852.8 ms across four ranks

| region | theirs (ms) | ours Σ4 (ms) | ours /rank | ratio | gap /rank |
|---|---:|---:|---:|---:|---:|
| **hyper** (read+write) | **282** | 3,350.9 | **838** | **3.0×** | **+556** |
| **GDN** (proj+scan+conv+gate) | **417** | 4,058.9 | **882** | **2.1×** | **+465** |
| **indexer** | **297** | 2,189.7 | **547** | **1.8×** | **+250** |
| router | 12 | 305.2 | 76 | **6.4×** | +64 |
| shared | 47 | 329.7 | 82 | 1.7× | +35 |
| PLE | 43 | 253.5 | 63 | 1.5× | +20 |
| QSA proj + attn | 371 | 1,125.4 + qkv/o 1,213.7 | ~585 | 1.6× | +214 |
| **routed MoE + GEMM** | **651** | 2,591.0 | 648 | **1.0× — level** | ±0 |
| inputs / embeddings | 96 | ~3 | ~1 | **0.03× — we win** | — |
| head | (in inputs) | 20.4 | 5 | — | — |
| **total** | **1,952** | **14,852.8** | **3,713** | **1.9×** | **1,761** |

**The totals reconcile with the end to end**: 1.9× on per-rank device work against a measured **1.83×** on the
wall (7,739.3 vs their 4,220 equivalent). So the breakdown is consistent and the deficit is localised, not diffuse.

## Their end-to-end baselines (`pp4.md` §1) — the numbers to beat

```
--layer-split 8,20,34 --prefill 12288      decode 167.8 tok/s     prefill 2354 t/s @12288 chunk
expert tier  (--prefill 32768)             decode 181.8 tok/s     prefill 1611 t/s
205k-token read @12288 chunks              50.8 s overall | 3934 avg | 1970 first-30k | 4767 STEADY
chunk sweep on a 205k read                 8192: 59.8 s | 12288: 50.8 s | 16384: 55.2 s | 4096: 83.2 s
32768-token chunk                          655 t/s  (collapse; cause UNKNOWN in their notes)
cut sweep                                  even cut ~8 % worse decode; auto search ~9 % worse than 8,20,34
VRAM experts                               48.9 GiB (split) vs 8.6 GiB (tier)
```

Their own warning, worth heeding: **do not compare their 2354 (single 12288-token chunk, cold ramp included)
against a community `prefill64k` 2699 (whole-64k read)**. The legitimate comparison is their whole-read
**3934 avg / 4767 steady**.

Our like-for-like: **472 µs/token = 2,117 t/s** on a 16,384-token chunk at 262,144 context with 49,152 of past.

## What this means for the plan

1. **The three regions closed today on our own rooflines are the three largest gaps**: hyper 3.0×, GDN 2.1×,
   indexer 1.8×. Their veredicts were *"1.07× its bytes"*, *"82.5 % of the LSU pipe"*, *"0.25× ratio,
   instruction-bound"* — all true, all relative to what we build. **A kernel at 82.5 % of its own instruction
   pipe is still 2.1× slower than a kernel issuing fewer instructions for the same work.**
2. **Frame every future kernel target as a rate, not a floor**: "hyper to 282 ms/rank", "GDN to 417",
   "indexer to 297". That is checkable against a competitor measurement on the same box, whereas "at our pipe's
   ceiling" only bounds us against ourselves.
3. **What is already won and should not be re-opened**: routed MoE is **level** (648 vs 651) after the fp4x2 work,
   and inputs/embeddings we win by 30×. Dense projections are at **45.92 TF (20.8 % of the int8 `m16n8k32`
   ceiling)** — also measured in their currency, so also trustworthy.
4. **Known constraint**: the split cannot move to buy balance — `17/11/9/11` is the min-max-**device** split under
   residency, the device optimum `12/12/12/12` needs rank 2 at 1.243× capacity, and the best alternative needs
   **1.3 GB of arena that does not exist**. Route: smaller slabs, which costs dense-4-bit KLD **+0.0326** against
   **0.00078** of room. See the split-derivation section of `NIGHT-LEDGER.md`.

## Metric discipline — the comparison I was making was a mix, and it inflated the gap

| measure | theirs | ours | ratio |
|---|---:|---:|---:|
| **single cold chunk**, per token | **425 µs** (2,354 t/s at 12,288 tokens) | **472 µs** (7,739.3 ms at 16,384) | **1.11×** |
| their **205k read, average** | 254 µs (3,934 t/s) | — not measured on the current engine | — |
| their **205k read, steady** | **210 µs** (4,767 t/s) | — not measured on the current engine | — |

**Quoting "1.83×" compared their long-read *average* against our *single chunk*.** Like-for-like on a cold chunk we
are **1.11× behind**, not 1.83×. Their own notes warn about exactly this trap
("Do not compare 2354 against prefill64k 2699 … the legitimate comparison is 3934 avg / 4767 steady"), and the same
care applies to anyone comparing *our* chunk to *their* average.

**The real structural difference is mid-stream**: they are **1.70× faster per token** in steady state than on a cold
chunk (425 → 210 µs), which is **cross-chunk overlap** — chunk *k+1*'s stages starting while chunk *k* finishes. Our
long-read behaviour on the current engine is **unmeasured**; the pre-lift figure (577 t/s average at 232k) predates
the split, per-row attention, fp4x2, the arena reclaim and every kernel fix, so it must not be quoted.

**So there are two candidate levers and one measurement decides between them:**
- if our steady state is ≈250 µs/token, we are at parity mid-stream and the lever is **per-region rates** (hyper 3.0×,
  GDN 2.1×, indexer 1.8× — see the table above, still real and arithmetic-certain);
- if our steady state decays well above 250, the lever is **cross-chunk overlap**, worth up to 1.7× with no kernel
  change at all.

## The 232k curve (fresh tokens): 591 t/s — and the 2,117 we quote is a warm-repeat number

Measured with `--scenario curve` (new tokens every chunk, walked from an empty context), walk 4,096:

| chunk | chunks | ms | µs/token | t/s |
|---:|---:|---:|---:|---:|
| 8,192 | 29 | 393,006 | **1,690** | **591** |
| 512 (walk 1,024) | 454 | 343,750 | 1,479 | 587 |

Per-chunk decay at 8,192: chunk 1 (cold) **23,414 ms**; chunk 2 **1,217 µs/token**; chunk 28 **1,964 µs/token**.

**Chunk size is not the term.** A 16× range in chunk (512 → 8,192) moves the average by 0.7 % (587 → 591). An earlier claim
that chunk size was worth 2.6–3.4× was wrong and is withdrawn.

**The 3.6× is between the two scenarios, not between configurations.** `--scenario forward` (the wall arm) calls
`forward_ids(&self.ids)` with **the same ids on every sample** (`host/src/bin/perfbench.rs`), so samples 2–6 repeat a
warm expert pool and fetch 36–230 slabs. The curve feeds fresh tokens and fetches cold.

```
warm repeat   (wall arm, same ids x6)      472 us/token   2,117 t/s
fresh tokens  (curve, new ids per chunk)  1,690 us/token     591 t/s
                                                        -> 72 % of the long-read wall
```

So the headline 2,117 t/s is the engine's rate on a chunk it has already seen. **591 t/s on fresh tokens is the
product number**, and 72 % of the long-read wall is expert-residency cost. That is the same mechanism basalt built
`--expert-cache auto`, the 256/384-slot prefetch ring and `--pool-workers` for.

**Also found:** pinning `INFERNO_CHUNK_TOKENS=16384` on the curve crashes the forward with `stage_timeout`
(rank 1/2/3 `inferno_model_forward_loaded: Kernel`, `host/src/bin/perfbench.rs:618`). Open defect.

## Correction: the ring and the stream already exist, and `exposed` says the fetch is not the 72 %

The plan drafted on the fresh-token number ("72 % of the long-read wall is cold-expert fetch, build a prefetch ring") was
an inference from a **counter**. `.agents/tasks/BACKLOG.md` already carries the measurements that refute it, and the
mechanisms exist behind flags:

- **`INFERNO_PREFETCH_RING=derived` (64/128 slabs) is built** (`core/src/model/multi.zig`). Measured at 262 k / walk
  16,384: **30,372.4 ms against 29,525.5 ms off**, cold-fetch counts identical rank for rank. That shape has one slice
  (`N = 1`) where the wall is stage serialisation — **the ring has not been tested at the shipped shape** (walk 4,096,
  chunk 16,384), so it is not yet a fair veto.
- **`INFERNO_EXPERT_STREAM=on` is built and byte-identical** (digests `fcb9ded94cf95932` at 4,096 and
  `3817c4a7752d9132` at 16,384), but a streamed walk rebuilds each slab from the checkpoint mapping — **assembly 23.90 s
  of a 27.84 s forward (86 %) at 2.84 GB/s**, 12 memcpys a slab, against a copy that is hidden behind it.
- **The fetch is at link rate** (6.55–6.76 GB/s against 6.62 measured) and **`exposed` was 1,843.5 ms of the wall rank's
  19,684.8 ms = 9.4 %** at 262 k / walk 4,096. A count says how many trips, never how long anyone waited.
- **The context growth is the indexer, the attention it feeds and the row gather**: kernel audit 16 k → 262 k gives
  indexer **4.62×** (`indexer_block_scores` 7.28×), attention **2.01×**, row gather **2.60×**; everything chunk-only is
  flat to 1.2× and routed MoE *falls* (0.92×). That is 37 % of device time at 262 k and 79 % of the device-time growth.

**Provenance of every number in that section, which I first failed to state: they were all taken BEFORE the layer split.**
That tree measured **19,685 ms on the wall (832 t/s)** and rank 3 fetched **12,752 slabs a chunk** (35 GB at 6.76 GB/s).
The shipped tree is **7,739 ms (2,117 t/s)** with fetches of **36 / 230 / 16**. So the exposed share, the ring arm and the
stream assembly figure describe a supply term three orders of magnitude larger in trips than the one we have now, on a
wall 2.5x longer. They are history: **do not use them to veto the ring, the stream, or a supply hypothesis on today's
tree** - re-measure, and if a number here disagrees with a measurement on the current tree, the measurement wins.

**So the fresh-vs-warm penalty (1,690 vs 472 µs/token) is not yet decomposed.** It is 2.5× per token and the slice count
accounts for only ~7 % (measured: walk 8,192 against walk 4,096 at 262 k, 21,213 vs 19,753 ms). The next measurement is
`exposed` per chunk on a fresh-token curve — which the curve scenario does not print today.
