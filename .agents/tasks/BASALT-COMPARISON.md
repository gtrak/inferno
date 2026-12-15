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

## MEASURED 2026-12-15: the 2.5x was a split confound, and the fresh wall is pipeline wait, not fetch

The curve scenario now prints every rank's attribution per chunk (`INFERNO_FETCH_AUDIT=1`,
commit `c9a6b42`), which is the instrument the last section asked for. With it the fresh-vs-warm penalty decomposes.

**Provenance for the whole section, because it is not the tree's HEAD.** Every arm here ran the host binary built at
`c9a6b42` against core stamp **`b0973817a6156350`**, with `INFERNO_ALLOW_STALE=1`, while the component lanes' working
files (`core/src/kernels/gdn.cu`, `gdn.zig`, `elementwise.cu`, the `tools/bench` arms, the `kld-t-sweep.sh` edit) were
dirty and are **not in the binary**. A fresh build would have put another lane's in-progress kernels into the engine
and destroyed the only comparability we have — the shipped arms below were taken on this same core. Any arm here that
counts as a wall also carries its shape: **chunk 16,384 pinned, walk 4,096, split `balanced` 17/11/9/11**.

### 1. The 591 t/s curve was measured on the WRONG SPLIT — superseded

`INFERNO_SPLIT_RANGES=even` (`12/12/12/12`) was named explicitly for the 232 k curve, and the shipped default is
`balanced` (`17/11/9/11`), which is what the 7,739.289 ms wall arm uses. The plan line says it for each run
(`shard plan: layer ranges ...`). **So "fresh 1,690 vs warm 472 µs/token" compared a fresh chunk on `even` against a
warm arm on `balanced`.** It is not a freshness measurement, and the 591 t/s figure is withdrawn as such.

### 2. At the shipped split the fresh penalty is 1.28x, not 2.5x

`--scenario curve --prompt-tokens 65536 --context 262144`, curve chunks 8,192 (the pinned 16,384-token chunk is
prefilled in halves so no measured forward carries the audited chunk's token count), arena line
`1,738,149,888 B at a 4096-token walk of a 16384-token chunk`:

| arm | µs/token | t/s |
|---|---:|---:|
| warm repeat, same ids x6 (`--scenario forward`, chunk 16,384 = 4 slices) | **472** | **2,117** |
| **fresh tokens**, shipped split (`--scenario curve`, chunk 8,192 = 2 slices), 6 samples, median 39,670.148 ms | **605** | **1,652** |
| ratio | 1.28x | |

`outcome=reported`, p10 39,660.4 / p90 39,751.4 ms. The residual 1.28x is **slice count, not supply**: the curve's
chunk is 8,192 tokens = 2 slices against the wall arm's 16,384 = 4, and `makespan = Σ/N + (N-1)/N × max` with
N = 2 instead of N = 4. That is the same term the walk sweeps were tuning, and it is why the two scenarios were never
comparable per token.

### 3. The decomposition, per rank, with the counters printed

Chunk 8 at 65 k context (steady, 8,192 tokens, 2 slices), last sample:

| rank | forward ms | hop ms (move / **wait**) | compute ms | cold fetches | assemble ms | **exposed ms** |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2,620.3 | 23.6 (0.0 / 23.6) | 2,596.7 | 19 | 3.9 | **0.0** |
| 1 | 3,493.8 | 1,806.4 (47.1 / 1,759.3) | 1,687.4 | 97 | 12.4 | **0.0** |
| 2 | 4,203.3 | 2,836.3 (47.0 / 2,789.3) | 1,367.0 | 0 | 0.0 | **0.0** |
| 3 (wall) | **5,081.3** | **3,378.6** (47.0 / **3,331.6**) | 1,702.6 | 50 | 6.8 | **0.0** |

Same shape at 229 k context (chunk 28): rank 3 forward **6,857.8** = hop 4,495.9 (**wait 4,449.0**) + compute 2,361.9,
cold fetches 30, assemble 3.4, **exposed 0.0**. The 50-97 cold slabs a chunk move 0.14 GB at 5.4 GB/s = a 25.8 ms span.

**So on a fresh chunk `exposed` is zero and the wall is `hop_wait`: 66 % of the wall rank's forward at both 65 k and
229 k.** The tier's supply is not the term. What the wall is made of is the layer split at two slices — rank 3 waits
3,331 ms for ranks 0-2 to finish, and only 1,703 ms of its 5,081 is its own compute. The fresh penalty the campaign was
chasing was never fetch on this tree; it was the split, and then slices.

**The cold chunk is the one arm where supply matters, and it is a cold-start term only.** Chunk 1 of the first sample:
rank 3 forward 20,829.2 = hop 14,292.7 (wait 14,239.0) + compute 6,536.5, **assemble 5,204.4 ms**, exposed 110.6 ms,
3,292 cold slabs (9.1 GB at 1.71 GB/s); rank 0 assemble 3,424.2 ms. The host assembler rebuilds each slab from the
checkpoint mapping and that is four times the link, at 0.24-1.71 GB/s against a 6.62 GB/s wire. It is paid **once**,
on a pool with nothing in it, and it is 25 % of the cold chunk's wall (5.2 of 20.8 s on the wall rank), not 76 %: the
other 69 % of that chunk is still hop wait.

### 4. The 232 k long read at the shipped split: 1,413 t/s average

`--prompt-tokens 232448` (29 chunks of 8,192), same shape, `--warmup 0`, 6 samples:

| chunk | context | ms | µs/token | t/s |
|---:|---:|---:|---:|---:|
| 1 (cold) | 8,192 | 14,049.1 (sample 1; 5,553 on warm samples) | 1,715 (678) | 583 (1,475) |
| 2 | 16,384 | 4,629.0 | **565** | **1,770** |
| 8 | 65,536 | 5,119.9 | 625 | 1,600 |
| 14 | 114,688 | 5,542.9 | 677 | 1,478 |
| 20 | 163,840 | 6,112.9 | 746 | 1,340 |
| 28 | 229,376 | 6,886.5 | **841** | **1,190** |
| **average** | 232,448 | **164,502** | **708** | **1,413** |

`outcome=void code=fingerprint-changed: git.head changed 53aafb0 -> a31e19e`, **stated beside the number rather than
hiding it**: the intervening commit is the orchestrator's docs-only rule-41 commit (`AGENTS.md`, no `core/` or `host/`
tree change), and the six samples agree to **0.1 %** (164,496 / 164,536 / 164,527 / 164,478 / 164,502 / 164,619 ms).
The void is the guard seeing a git head move during a 17-minute arm; it is not a perturbed measurement, and the
samples are quoted with the code so a reader can decide otherwise.

**Against basalt's whole-read numbers this is 1.78x slower on average (708 vs 254 µs/token at their 3,934) and 4.0x in
their steady state (841 vs 210)**, with the caveat both engines keep: our 8,192-token chunks give 2 slices where their
12,288 give a deeper pipeline, and their steady number is cross-chunk overlap we do not do. The honest reading is that
our early chunks are near parity (**1,770 vs their 1,970 t/s at the first 30 k = 0.90x**) and our cost then *grows*
565 -> 841 µs/token with context while theirs *falls* 425 -> 210. The growth is the indexer, the attention it feeds and
the row gather (4.62x / 2.01x / 2.60x from 16 k to 262 k, already in the BACKLOG); the fall is overlap we do not have.

### 5. The ring at the shipped shape, tested for the first time: -3.05 %

The prefetch ring had only ever been measured at walk 16,384, which is **one slice**, where the wall is stage
serialisation and a supply mechanism cannot show (30,372.4 against 29,525.5 ms, identical cold-fetch counts). At the
shipped shape (`tools/longwall.sh`, chunk 16,384, walk 4,096, past 49,152, `WALL_SAMPLES=6 WALL_WARMUP=24`,
`INFERNO_PREFETCH_RING=derived`, `INFERNO_EVICT_POLICY=mass`, `INFERNO_LAYER_COST=1`):

| arm | median | p10 / p90 | t/s |
|---|---:|---|---:|
| shipped, ring off (`7,713.065` after the PLE project change, `3af8939`; `7,739.289` before it) | — | — | 2,117 |
| **ring `derived`** | **7,477.968 ms** | 7,466.1 / 7,481.6 | **2,191** |
| delta | **-235.1 ms = -3.05 %** against 7,713.065 (and -261.3 = -3.38 % against 7,739.289) | | +3.1 % |

`outcome=reported`, 6 samples, spread 0.2 %. **Disclosed:** a co-tenant lane ran an unlocked arm for ~86 s during this
arm's *warm-up* phase (warm-ups 6-8 of 24, killed at 00:36); no measured sample overlapped it and the fingerprint
passed, but the pool's warmth at sample time was set by a warm-up that was not isolated, so this is a first
measurement to be confirmed rather than a settled arm. **"The ring does not help" is now a pre-split statement at the
wrong walk**: at the shipped shape it is worth 3 %.

### What this changes in the plan

1. **Nothing about the fresh penalty is supply on this tree.** `exposed` is 0.0 ms on every fresh chunk and 110 ms on
   the one cold chunk; `assemble` is a 5.2 s cold-start term paid once. The next supply build is not worth it.
2. **The term that owns the fresh wall is `hop_wait` (66 %)**, i.e. slices: 2 in every curve chunk against 4 in the
   wall arm. That is the `N` term of rule 38's equation, and the way to raise `N` without a 16,384-token forward is a
   deeper hop ring (`INFERNO_HOP_DEPTH`), not a deeper fetch ring.
3. **The context growth (565 -> 841 µs/token) is the indexer family**, unchanged from the kernel audit, and their
   steady-state 210 µs is cross-chunk overlap — a different lever, worth up to 1.7x on their own numbers, and one the
   operator has not opened.

## 2026-12-15 17:00 — the per-region table on tonight's tree (walk 2,048, split 17/11/9/11, Σ device 10,828)

Source: `/tmp/longwall-route2048fam.log` (INFERNO_LAYER_FAMILY=1, walk 2,048, balanced split, hyper
single-term default `ef5e0e2`; ranks 3,703 / 2,470 / 2,129 / 2,526). Theirs = the per-12-layer-stage numbers
from `DEVICE-REGIONS.md` §4 (their `--prefill-profile`). Ours/4 = the 12-layer equivalent.

| region | theirs (ms) | ours Σ4 | ours /stage | ratio | gap /stage |
|---|---:|---:|---:|---:|---:|
| **GDN** (proj+scan+conv+gate) | 417 | 3,029.3 | **757** | **1.82×** | +340 |
| **hyper** (read 1,643.3 + write 416.5) | 282 | 2,059.8 | **515** | **1.83×** | +233 |
| **routed MoE + GEMM** | 651 | 2,881.0 | 720 | 1.11× | +69 |
| **QSA proj + attn** | 371 | 619 + 1,119 = 1,737.9 | 435 | 1.17× | +64 |
| router | 12 | 120.0 | 30 | 2.50× | +18 |
| shared | 47 | 252.6 | 63 | 1.34× | +16 |
| PLE | 43 | 233.9 | 58 | 1.36× | +15 |
| **indexer** | 297 | 491.1 | **123** | **0.41× — we win** | −174 |
| inputs | 96 | 2.4 | 0.6 | 0.01× — we win | — |
| other (head) | — | 20.4 | 5 | — | — |
| **total** | **1,952** | **10,828.3** | **2,707** | **1.39×** | **+755** |

**Wall on that table: 4,787.655 ms (3,422 t/s)**; with `INFERNO_SPLIT_RANGES=14,26,36` at the same walk,
**4,197.752 ms = 3,903 t/s** (Σ 11,057, max rank 0 3,054 vs 3,749 at balanced). Basalt: 3,934 avg / 4,767
steady / 5,500 tail. The per-region ratio is now **1.39×** (was 1.9× at 7,739 ms) and the whole of the
remaining gap is GDN (+340) + hyper (+233) + MoE (+69) + QSA (+64) + crumbs.

## 2026-12-15 21:30 — the 232k long read on the shipped tree: **3,123 t/s average** (was 1,413)

Command: `INFERNO_CHUNK_TOKENS=16384 INFERNO_EVICT_POLICY=mass INFERNO_SHARD_LOAD=1
target/release/perfbench --scenario curve --dense-mode layer-split --context 262144
--prompt-tokens 232448 --warmup 1 --samples 6` on `159b406` (walk 2,048, split 14/12/10/12,
hyper layout, GDN repacks). Curve chunk is `chunk_tokens_max/2` = 8,192 = 4 slices at walk 2,048;
`outcome=reported`, exit 0, `median 74,435.342 ms` (p10 74,390.838 / p90 74,477.972) over 6 samples.

| chunk | context | tokens | median ms | t/s |
|---:|---:|---:|---:|---:|
| 1 (warm sample) | 8,192 | 8,192 | 2,885.7 | 2,839 |
| 2 | 16,384 | 8,192 | 2,543.0 | 3,221 |
| 4 | 32,768 | 8,192 | 2,530.1 | **3,238** (peak) |
| 8 | 65,536 | 8,192 | 2,542.2 | 3,222 |
| 12 | 98,304 | 8,192 | 2,560.6 | 3,199 |
| 16 | 131,072 | 8,192 | 2,595.1 | 3,157 |
| 20 | 163,840 | 8,192 | 2,617.8 | 3,129 |
| 24 | 196,608 | 8,192 | 2,641.0 | 3,102 |
| 28 | 229,376 | 8,192 | 2,658.0 | 3,082 |
| 29 | 232,448 | 3,072 | 1,670.6 | 1,839 (remainder) |
| **average** | 232,448 | 29 chunks | **74,435.3** | **3,123** |

**Against the old number**: 164,502 ms / 1,413 t/s at the 2026-12-14 shape (walk 4,096, even split,
no indexer tensor, hyper two-term) → **+121 %**. **The decay is gone**: 3,221 → 3,082 t/s from 16 k to
229 k = **−4.3 %** (was 565 → 841 µs/token = +49 %). The cold first chunk (sample 1, before warm-up)
is 12,509 ms = 655 t/s.

**Against basalt** (their 205k read: 3,934 avg / 4,767 steady / 5,500 tail): **0.79× their average,
0.65× their steady, 0.56× their tail**. We are still behind on max throughput, and the remaining gap
is the steady-state term: their pipeline speeds up with context (4,767 steady) where ours holds
~3,100 flat.

**Two instrument notes**: (a) `--warmup 0` voids the curve on `devices[0].memory_used_bytes` because
the before-fingerprint is taken before the model is loaded — `--warmup 1` is the reported form;
(b) pinning `INFERNO_CHUNK_TOKENS=16384` with `--warmup 0` at this shape was seen to fail once with
`stage_timeout` (the 30 s rendezvous) and then ran clean on retries — the 12.5 s cold first chunk sits
close enough to that watchdog that it can trip.
