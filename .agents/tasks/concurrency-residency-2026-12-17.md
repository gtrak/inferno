# Concurrency viability: MoE residency and streaming under N sessions

Lane W4-CONC, slot-20, tree `fe5e9b5` + `242c2f0` (the instruments). Feeds
`SPEC-production-server-2026-12-17.md` §9b. Operator question: **is N concurrent
sessions viable — what happens to the expert tier's residency and PCIe streaming
when N sessions' routes are live at once, and what does per-session KV cost?**

## 0. Verdict first (five lines)

1. **N=1 today.** The engine holds one sequence per rank (`loaded.zig`'s
   `sequence_open`, `sequences_max = placement.rank_count`, one KV arena with one
   `State.length` cursor), so N live sessions is not expressible and no
   multi-session ms/token exists to measure.
2. **Residency scales with N, worse than linearly, and the working set collides
   with the pool at the 262,144-context plan.** Four sessions' decode routes are
   **36.85 distinct experts/layer** against 10 for one (3.7x); their 63-step
   working set is **4,523 slabs on rank 0**, which fits the 4,096-context plan
   (5,126 resident) and **exceeds the 262,144-context plan by 270 slabs**
   (4,253 resident).
3. **The KV budget is an aggregate, not a per-slot, one — that is the finding
   that changes the question.** KV + indexer + mRoPE cost **7,620 B per token of
   context per rank** (2.00 GB at 262,144), so **1 x 262 k, 2 x 128 k, 4 x 64 k
   and 8 x 32 k all cost the same 2.00 GB and the same 721 slabs of pool**. A
   slot's only per-slot overhead is its GDN state (29-36 MB, 10-13 slabs).
   `4 x 64 k` vs `1 x 262 k` is therefore not a KV decision at all; what changes
   is the working set and the admission policy.
4. **Another session's prefill does not evict the decoder — it evicts itself.**
   Measured: after a 16,384-token prefill of a different prompt the decode burst
   pays **0-6 slabs/step (median 2 of 140 selections)** and +8.7 % ms/token at
   the tail rank, while the prefill pays **546 cold slabs per 512-token chunk**
   (1.53 GB/chunk, ~49 GB for one 16 k prompt). A shared LRU pool with the
   shipped `mass` victim policy already protects the decode set; **a per-session
   pool partition is not needed and would be counterproductive**.
5. **Viable envelope: N=4 needs a total context budget of ~131 k (e.g. 4 x 32 k)
   to hold the measured 4-session working set with no deficit; 4 x 64 k sits at a
   270-slab deficit (4.3 slabs/token floor); 4 x 262 k would need 8 GB a rank and
   leaves 1,608 slabs against 4,523 (a 38.6 slabs/token floor).** Policy: shared
   LRU + `mass`, an **aggregate** context budget per rank rather than a per-slot
   one, decode priority on admission, and prefill in the widest chunk the plan
   allows (the prefill's fetch traffic is paid per chunk).

## 1. What was built, and the arms

Three instruments, one commit (`242c2f0`), all off by default:

| instrument | what it gives |
|---|---|
| `INFERNO_ROUTE_DUMP=1` (`core/src/model/exec.zig`) | one line per layer per **decode step**: `route dump rank=R pos=P layer=L ids=a,b,...`. The ten ids are already on the host for the fetch plan, so the instrument adds a check and one gated write. |
| `--scenario decode-after-prefill --ids-b --prompt-tokens` (`host/src/bin/perfbench.rs`) | warm decode burst on `--ids`, chunked prefill of `--ids-b`, the same burst again; every phase prints the tier's own per-step line and per-rank burst counters. |
| `host/examples/tokenize.rs` | the checkpoint's own tokenizer as a CLI: the four prompts below are tokenized text, so the study does not add hand-typed ids. |

Reducers, both committed: `tools/concurrency/route_union.py`,
`tools/concurrency/prefill_eviction.py`.

**The prompts.** `.agents/perf/ids-16384-varied.txt` **does not exist** in the
tree, and `.agents/perf/ids-16384.txt` is the canonical 8-id list cycled
(`README-ids.md`), so no offset of it is a distinct prompt. Four distinct
16-token prompts were built instead:

| name | source |
|---|---|
| A | `host/tests/real_decode.rs`'s `TRACE_IDS[0..16]` (the published trace; the arm every decode number in the tree quotes) |
| B | `TRACE_IDS[20..36]` (the second recorded prompt) |
| C | tokenized prose: *"def fibonacci(n): return n if n < 2 else..."* |
| D | tokenized prose: *"The quarterly revenue rose by twelve percent..."* |

**Route arm** (4 runs, one per prompt, whole-box lock, `timeout` wrapped):

```
CUDA_VISIBLE_DEVICES=0,1,2,3 INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 \
INFERNO_SHARD_LOAD=1 INFERNO_ROUTE_DUMP=1 \
perfbench --scenario decode --dense-mode layer-split --context 4096 \
          --steps 64 --samples 6 --warmup 1 --ids <prompt>
```

Each run: 7 passes (warm-up + 6), 48 layers x 64 steps x 7 = 21,504 dump lines,
four ranks with the balanced split 14/12/10/12. **Single-session control on this
tree: 21.3 ms/token at the tail rank, 0.0 cold fetches/token, 0.00 ms/token
exposed** — and all four prompts agree (A 21.30, B 21.23, C 21.28, D 21.23).
The spec's 22.79 ms/token is a different tree; this lane's control is the 21.3.

**The shipped decode path is unchanged with the instrument compiled in and off**
(`INFERNO_DECODE_IDS=1` on the same arm): the 64-step argmax is
`279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,198,248045,846,248046,198,248045,...`
— the sequence `k1-routed-expert-gemv-2026-12-17.md` §4 and
`k2-dense-q8-gemv-2026-12-17.md` §4 recorded, including the 3-token repetition loop
from position 15.

**Determinism.** Across the 7 passes 3,038 of 3,072 routes are bit-identical; the
only position that differs is the **last step of the burst** (`pos=79`), the
recorded 65th-id alternation that nobody consumes (`k2-dense-q8-gemv-2026-12-17.md`
§4). It is excluded from every statistic below (63 steps).

## 2. Result 1 — the expert union across N sessions

### 2.1 The control: the dump reproduces the tree's own instrument

`INFERNO_ROUTE_STATS=1` on the same arm (prompt A, 48 layers, 441 steps) against
the same quantity computed from the dump, adjacent steps of one stream:

| window | `route_stats` (tree) | this lane's dump-based pairing |
|---|---:|---:|
| U(2) | **16.03** | 16.04 |
| U(3) | 20.78 | 20.79 |
| U(5) | 25.35 | 25.40 |

**The recorded U(2)=17, U(3)=22.6, U(5)=26.6 in the brief do not reproduce on
this tree** — `mtp-acceptance-2026-12-17.md` measured them on `2dd17bb`; the
tree's own instrument reads 16.03 / 20.78 / 25.35 today. The instrument is not in
doubt (agreement to 0.01 on the same run); the quoted constants are stale.

### 2.2 Across sessions

Sessions are paired at the **same step index** (`pos = 16 + t` for all four, the
decode step's own position). A round-robin continuous batch pairs them that way.

| N | distinct experts/layer | of N x 10 | rank 0 | rank 1 | rank 2 | rank 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | **10.00** | 100 % | 10.00 | 10.00 | 10.00 | 10.00 |
| 2 | **18.94** | 95 % | 19.12 | 18.79 | 18.82 | 18.97 |
| 3 | **28.34** | 94 % | 28.62 | 28.10 | 28.06 | 28.48 |
| 4 | **36.85** | 92 % | 37.23 | 36.34 | 36.53 | 37.18 |

Pairing at the same step index makes no difference (N=2: 18.94 at a shared step
index, 18.87 at different ones) — the streams carry no state across sessions, as
they should not.

### 2.3 Which is why cross-session overlap is nearly nil

| pair | experts shared per layer (of 10) |
|---|---:|
| A-B | 1.06 (11 %) |
| A-C | 0.37 (4 %) |
| A-D | 0.47 (5 %) |
| B-C | 0.31 (3 %) |
| B-D | 1.11 (11 %) |
| C-D | 0.20 (2 %) |

Within one stream adjacent steps share **4.0** of 10 (U(2)=16.04). Across
sessions they share **0.2-1.1**, i.e. **2-11 %**. Four sessions are four nearly
independent draws, so the union is ~3.7x a single session's and there is nothing
to be gained by clustering sessions on the same experts.

### 2.4 The working set against the pool: the crossover

Two plans, both with the 480-slab pinned hot set (`tier rank=r:` lines):

| plan | rank 0 | rank 1 | rank 2 | rank 3 |
|---|---:|---:|---:|---:|
| context **4,096** (this lane's runs) | 4,646 + 480 of 7,168 | 4,815 + 480 of 6,144 | 4,889 + 480 of 5,120 | 4,551 + 480 of 6,144 |
| context **262,144** (`/tmp/curve-232k-split14.log`) | **3,773** + 480 of 7,168 | 3,941 + 480 of 6,144 | 4,016 + 480 of 5,120 | **3,678** + 480 of 6,144 |

The brief's rank-0 pool of 4,646 is the **4,096-context** value and its other
three are the **262,144-context** ones; both columns are labelled here.

Distinct slabs one session / N sessions touch over a burst (rank rows are the slabs
of that rank's own layers, `(layer, expert)` pairs):

| N | steps | rank 0 | rank 1 | rank 2 | rank 3 | fits 4,096 plan? | fits 262,144 plan? |
|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 16 | 1,112 | 773 | 664 | 822 | yes | yes |
| 1 | 32 | 1,310 | 901 | 864 | 1,029 | yes | yes |
| 1 | 63 | 1,399 | 1,140 | 1,101 | 1,236 | yes | yes |
| 2 | 16 | 1,516 | 1,071 | 948 | 1,154 | yes | yes |
| 2 | 32 | 1,905 | 1,374 | 1,263 | 1,538 | yes | yes |
| 2 | 63 | 2,478 | 1,942 | 1,787 | 1,990 | yes | yes |
| 4 | 16 | 2,773 | 2,082 | 1,749 | 2,206 | yes | yes |
| 4 | 32 | 3,679 | 2,750 | 2,387 | 2,773 | yes | yes |
| 4 | 63 | **4,523** | 3,495 | 3,005 | 3,321 | yes | **no (rank 0, +270)** |

**So: 4 sessions at short context fit the pool, and 4 sessions on the 262,144
plan do not** — rank 0's working set passes its resident set (4,253) at some
point between 32 and 63 steps of decode. That is the number §9b asked for, and it
is a **working-set** statement: the pool does not hold 4 sessions' decode slabs
at the plan the spec intends to serve.

**What a miss would cost, priced from this tree rather than assumed.** The floor
is one move per non-resident slab in the working set: 270 slabs / 63 steps =
**4.3 slabs/token** at the 262 k plan for N=4. The measured ceiling for the bad
regime is a cyclic scan (a working set just past the pool): `residency-distribution.md`
recorded a rank whose working set exceeded its residency by 619 slabs and which
paid **2,748** fetches a forward, i.e. 4.4x the floor, because LRU evicted what it
would need next. The shipped victim policy is **`mass`** (route mass, not
recency), which §3 shows protecting high-mass slabs across a foreign prefill, so
the floor is the honest estimate and the scan figure is the tail risk. At
2.77 MB/slab and the measured ~6 GB/s fetch rate, 4.3 slabs/token is ~2 ms/token
of *span* (mostly overlapped); 72 slabs/token (the scan bound, 4,523/63) is
~33 ms/token and would end the argument.

## 3. Result 2 — prefill beside decode: who pays for the co-tenancy

The engine cannot hold two sequences, but **the tier is the model's, not the
sequence's** and a reset does not clear it — so the question "does a prefill chunk
evict the decoder's hot set" *is* measurable in one process, and `decode-after-prefill`
measures it with an in-run control:

```
perfbench --scenario decode-after-prefill --dense-mode layer-split --context 16896 \
          --steps 16 --samples 6 --warmup 1 --ids <A> --ids-b <16,384 varied ids> \
          --prompt-tokens 16384
```

`--ids-b` was 16,384 ids tokenized from the repo's own markdown (25,535 ids
available from `plan.md` + `THEORY.md` + two task notes). 7 passes; each sample is
warm burst -> 16 k prefill of B (32 chunks: `prefix_chunk` halves the plan's
1,024-token chunk) -> the burst again. Rank 0's geometry at context 16,896:
**480 hot + 4,611 pool of 7,168** (the larger context itself costs 35 pool slabs).

| phase (rank 0, 7 passes) | lines | slabs moved: median [min, max] | mean | GB moved |
|---|---:|---|---:|---:|
| warm prompt prefill (16 ids of A) | 7 | **0** [0, 1,032] | 147.4 | 2.86 |
| warm decode step | 112 | **0** [0, 58] | 4.9 | 1.51 |
| **chunk prefill of B (512 tokens each)** | 224 | **546** [338, 2,775] | 554.2 | **343.65** |
| post prompt prefill (16 ids of A) | 7 | **216** [216, 218] | 216.4 | 4.19 |
| **post decode step** | 112 | **2** [0, 6] | 2.8 | 0.85 |

Per-rank burst counters, median over the 7 passes (`--steps 16`):

| rank | warm burst | post-prefill burst | cold fetches/token | exposed ms/token |
|---|---:|---:|---|---|
| 0 | 6.183 ms/token | 7.480 ms/token | 0.00 -> **2.80** | 0.000 -> **0.684** |
| 1 | 11.334 | 12.848 | 0.00 -> 0.50 | 0.000 -> 0.165 |
| 2 | 15.693 | 17.245 | 0.00 -> 0.00 | 0.000 -> 0.000 |
| 3 (tail) | **20.908** | **22.723** | 0.10 -> 0.60 | 0.021 -> 0.172 |

**The answers.**

* **Does the prefill evict the decoder's hot set? No — 0-6 slabs a step out of
  140 selections (median 2), and 0 slabs in the steady warm arm.** The burst
  after the prefill costs **+1.82 ms/token at the tail rank (+8.7 %)** against the
  same burst before it; the exposed fetch attributed to it is 0.68 + 0.17 + 0.00
  + 0.17 = **1.02 ms/token**, so ~0.8 ms/token is not attributed (16-step burst,
  7 passes, load average moving — do not read the residual as a mechanism).
* **The prefill pays instead — and pays per chunk.** 546 slabs/chunk x 32 chunks
  = **~17,500 slab moves, 49 GB for one 16 k prompt**, at ~6 GB/s. Its own
  working set (4,711 selections a 512-token chunk) is *larger than the pool*
  (4,611), so every chunk re-reads what the previous chunk evicted. A control run
  with a 16-token **cycled** prompt B (working set 3,262 < pool) paid **5-14
  slabs/chunk and 0.0 cold fetches/token in the post burst** — the difference
  between the two runs is exactly "the prefill's working set fits the pool or it
  does not".
* **What the decoder loses is the prefill's own prompt set, not its decode set:**
  A's 16-id prompt prefill moved 216 slabs after the prefill of B against 1,032
  when the pool was cold — 21 % of A's prompt slabs were gone, 79 % survived. A
  session that goes away and comes back pays its prompt prefill again
  (~216 slabs = 0.6 GB), not its decode working set.
* **Chunk size is the lever on the prefill's traffic, and it was not re-measured
  here.** The shipped monolithic 16 k chunk addresses its working set **once**
  (`residency-distribution.md`: 2,141-5,447 slabs per forward at chunk 16,384);
  the 512-token prefix chunk addressed it 32 times. This lane measured only the
  512-token convention (`prefix_chunk` halves the plan's chunk). **Flagged as the
  next arm**: one 16 k prompt at chunk 1,024 / 2,048 / 16,384 with
  `decode-after-prefill`'s tier lines, to price the interleave granularity.

One of the two eviction runs is **void for wall purposes**
(`outcome=Void code=fingerprint-changed: load_average.one changed 2.040 -> 1.280`);
its slab counters are quoted above as counters, not as a wall. The figures in this
section are the run that reported (`outcome=Reported`).

## 4. Result 3 — the KV / state budget, and why it is an aggregate

Every term from `placement.zig`'s own formulas, per rank (3 indexed-attention
layers and 11/9/7/9 linear layers under the 14/12/10/12 split):

| term | scales with | per rank at 262,144 aggregate context |
|---|---|---:|
| KV, indexed layers | **per token of context** | **1.611 GB** (3 x 2 x 1,024 B a token) |
| indexer keys + pooled keys | **per token of context** | **0.252 GB** (3 x 320 B a token) |
| mRoPE cos/sin + position grid | **per token of context** | **0.135 GB** (512 B a token) |
| **total context-dependent** | | **2.00 GB = 7,620 B a token = 721 pool slabs** |
| GDN recurrent state + conv ring | **per session, NOT the context** | 0.036 / 0.029 / 0.023 / 0.029 GB (10-13 slabs) |
| forward arena | per rank, chunk scratch | 919.6 MB at a 2,048-token walk of a 16,384 chunk |
| PLE block | per rank, chunk scratch | 179.0 MB at that chunk |
| hop ring (depth 2) | per rank, pipeline depth | 41.9 MB |

**The spec's "1.42 GB recurrent state per rank" is mostly not per session.** Of
the `1,426,362,368 B` state carve, ~1.14 GB is the forward arena + PLE block +
hop ring — **chunk scratch, one copy per rank however many sessions there are**.
A slot's only private state beyond its context is the GDN recurrence, 29-36 MB a
rank.

**And a session's context is not a per-slot quantity: it is a per-token one.**
The KV, the indexer and the mRoPE tables are sized by the **aggregate** context
the arena carries, so the bill is identical for every shape that sums to the same
total:

| shape | ΣC | context-dependent bytes per rank | pool slabs rank 0 (model, anchored to the measured 262 k plan) | resident (+480 hot) |
|---|---:|---:|---:|---:|
| 1 x 262 k (**today**), 2 x 128 k, 4 x 64 k, 8 x 32 k | 262,144 | 2.00 GB | **3,773** (measured) | 4,253 |
| 1 x 128 k, 2 x 64 k, 4 x 32 k | 131,072 | 1.00 GB | 4,133 | 4,613 |
| 1 x 64 k, 4 x 16 k | 65,536 | 0.50 GB | 4,314 | 4,794 |
| 1 x 4 k (this lane's route arms) | 4,096 | 0.03 GB | 4,646 (measured) | 5,126 |

The model is `pool(ΣC) = room(262k) - (context_bytes(ΣC) - context_bytes(262,144))`,
at the measured 2.77 MB a slab, anchored to the 262,144 plan's own line
(`10,455,941,120 B plannable beside the arena ... the pool asks for 3,773 slabs`,
`/tmp/curve-232k-split14.log`). It **predicts 4,483 for the 4,096-context plan
against 4,646 measured**; the 163-slab gap is the forward arena the plan derives
(919.6 MB at the 262 k plan's 2,048-token walk against 510.3 MB at the 4 k plan's
1,024-token walk, i.e. 148 slabs) — so read every row as ±150 slabs.

**The table §9b asked for.** Against the measured N-session decode working set
from §2.4 (rank 0, 63 steps, past = 16):

| slots x context | ΣC | pool rank 0 | resident | N-session working set | deficit | floor slabs/token |
|---|---:|---:|---:|---:|---:|---:|
| 1 x 262 k (today) | 262,144 | 3,773 | 4,253 | 1,399 | 0 | 0.0 |
| 2 x 128 k | 262,144 | 3,773 | 4,253 | 2,478 | 0 | 0.0 |
| 2 x 262 k | 524,288 | 3,052 | 3,532 | 2,478 | 0 | 0.0 |
| **4 x 32 k** | 131,072 | **4,133** | **4,613** | 4,523 | **0** | 0.0 |
| **4 x 64 k** | 262,144 | 3,773 | 4,253 | 4,523 | **270** | **4.3** |
| 4 x 128 k | 524,288 | 3,052 | 3,532 | 4,523 | 991 | 15.7 |
| 4 x 262 k | 1,048,576 | 1,608 | 2,088 | 4,523 | 2,435 | 38.6 |
| 8 x 32 k | 262,144 | 3,773 | 4,253 | unmeasured | — | — |

Read the working-set column as a **short-context lower bound** (§6): these routes
were dumped at past = 16, and the tier's own lines at 232 k context ran a 97-118 %
miss rate of the pool for *one* session. A 4-session working set at long context
is larger, which moves every row down, not up.

Two more claims the same arithmetic settles:

* **MTP on rank 3 (2.52 GB when wired) is 909 slabs — rank 3's pool falls from
  3,678 to 2,769 (-25 %)**, leaving 3,249 resident against a 4-session working
  set of 3,321. §8 of the spec must price the MTP wiring and the session budget
  together: on rank 3 they do not both fit.
* **Elastic KV is worth more than a per-slot cap**, because the marginal cost is
  per token: one 32 k of growth is 0.25 GB a rank = **92 slabs of pool**, while
  reserving the same 32 k for a slot that never uses it costs the same 92 slabs
  from admission. Growing a slot 16 k -> 128 k costs 325 slabs, paid when used.

**What elastic KV needs in the engine.** Today one `State` holds one arena of
`arena_length = context_tokens` rows, one `length` cursor and one GDN recurrence
per layer: a second sequence is refused by name (`BindError.SequenceOpen`,
`OutOfSequences`; `sequences_max = placement.rank_count`). The carve is one
contiguous allocation per rank sized at load (`kv 1,610,612,736 + state
1,426,362,368`), so growth needs (i) KV + indexer carved from a paged pool with
a per-slot page map instead of one arena-sized allocation, (ii) one
length / page-map / GDN-state record per slot (the GDN state is 3.27 MB a layer,
29-36 MB a slot a rank — the cheap part), (iii) the expert pool sized *against*
the total context budget rather than beside a fixed arena, since both draw on the
same free bytes, and (iv) a per-slot mRoPE position base (the tables stay
shared).

## 5. Policy, in the terms §9b asked for

* **Shared LRU pool with the `mass` victim, not per-session pools.** Measured:
  the decoder's working set survives a foreign 16 k prefill (median 2 slabs/step,
  0 in the steady warm arm), and per-session pools would partition a pool that
  cannot hold *one* session's 262 k KV plus N sessions' working sets at 4 x 262 k
  anyway. The `mass` policy is what makes the shared pool safe: it protects the
  slabs the decode stream uses most.
* **Budget the aggregate context per rank, not the slots.** The KV bill is per
  token, so the number to enforce is `sum(slot_context) <= budget`; the slot
  count is then free. From §4: `sum <= 131 k` holds the measured 4-session
  working set with no deficit (4 x 32 k), `sum = 262 k` sits at a 270-slab
  deficit (4 x 64 k, 4.3 slabs/token floor), `sum = 1.05 M` (4 x 262 k) leaves
  1,608 pool slabs and a 38.6 slabs/token floor and must be refused at admission,
  not at an allocation failure. Elastic growth is the improvement, not the
  first cut: it only matters if a slot actually grows, because the marginal cost
  is per token either way (92 slabs a 32 k).
* **Decode priority over prefill.** The decoder's exposure after a foreign
  prefill is ~1 ms/token attributed (0.68 on rank 0) and +8.7 % burst wall; the
  prefill's own cost is 546 cold slabs a chunk. If a chunk is admitted between
  decode steps, the decode steps should go first and the prefill should run in
  the widest chunk the plan allows.
* **A session that parks and returns pays its prompt prefill, not its decode
  set** (216 slabs, 0.6 GB at 16 ids) — parking sessions in host RAM is cheap to
  resume on the expert side; the KV for the parked context is the real cost
  (0.40 GB/rank per 64 k, 145 slabs).

## 6. What was not measured, and the limits of what was

* **No multi-session ms/token.** One sequence per rank: N rows cannot be walked
  together today. §2's union is the *residency* answer; a batched N-row MoE
  forward would also change the compute shape (N rows per expert instead of N
  single-row GEMVs) and that is not priced here.
* **Routes at past = 4,000 were not dumped.** All four route arms ran at
  `--context 4096`, past = 16. The working set grows with context (the tier lines
  of the 232 k curve went to 97-118 % miss rate of the pool), so the 4,523-slab
  N=4 figure is a **short-context lower bound**; a long-context 4-session working
  set would be larger, which makes the 4 x 262 k verdict stronger, not weaker.
* **One prefill chunk size (512 tokens, `prefix_chunk`'s convention) and one
  prompt pair.** The chunk-size lever on prefill traffic (§3) is priced by
  elimination, not measured.
* **One of the two eviction arms is void on the wall** (load average moved);
  its counters are quoted as counters. The reported arm's +8.7 % is a 16-step
  burst across 7 passes, not a 6-sample wall arm.
* **Rank-order effects** (which rank's pool binds first) are reported but not
  swept: rank 0 has the most tiers (7,168) and the most layers (14), rank 3 the
  smallest pool (3,678) plus MTP's 2.52 GB. Since the working set is per rank and
  the pool is per rank, the binding rank at N=4 short context is rank 0 (4,523 of
  5,126) — the largest tier, which is the wrong way round from the single-session
  arms where rank 3's pool is the tightest.

## 7. Files

| file | change |
|---|---|
| `core/src/model/exec.zig` | `RouteDump` (`INFERNO_ROUTE_DUMP`), wired in `observeRoute` for `tokens == 1` |
| `host/src/bin/perfbench.rs` | `--scenario decode-after-prefill`, `--ids-b`; the four-rank burst factored into `four_rank_decode_burst` so a sample can run two bursts and bracket one |
| `host/examples/tokenize.rs` | the checkpoint tokenizer as a CLI |
| `tools/concurrency/route_union.py` | the §2 tables from four `route dump` logs |
| `tools/concurrency/prefill_eviction.py` | the §3 tables from one `tier rank=r:` log |
