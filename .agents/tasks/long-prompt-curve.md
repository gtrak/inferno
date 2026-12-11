# The long-prompt curve: 232,448 tokens in one prompt, 577 t/s average

Lane, 2026-12-11, `main` at `c0bab79` + this lane's curve scenario, four-card layer split `even`,
rank→device `0,2,3,1`, walk 4,096, arena **off**, huge pages on (the mapping default), `buff/cache`
recorded around the run, one process under `tools/gpu-lock.sh`, everything in `timeout`.

**The number: our average over a 232 k prompt is 577 t/s, and the curve decelerates — 761 t/s at chunk 2
to 483 t/s at chunk 28.** The peer engine's 232 k average is 3,882 t/s and its tail is 5,500. So on the
long-prompt number — the one the campaign is judged on — we are **6.7x** behind, and the direction of
travel is opposite: theirs accelerates 2,298 → 3,882 → 5,500, ours falls 37 % within one prompt.

## 1. Why this measurement was missing, and what it corrects

Every 262 k wall in this campaign is **one isolated 16,384-token chunk** at `past` 49,152. That shape
pays the layer split's fill `(stages-1)/n_slices × S_max = 3/4 × 13,011 = 9,758 ms` — **47 % of the
19,643 ms wall is pipeline fill, by construction**. Basalt's 2,839 ms/chunk is an **average over a
twelve-chunk prompt**, where the same fill is amortised three times over twelve slices instead of three
times over four.

So `19,643 vs 2,839` was never a like-for-like: it compared our isolated chunk against their amortised
mean. This file is the like-for-like number, and it is the first long-prompt figure this project has
ever taken.

## 2. The arm

```bash
tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0,2,3,1 INFERNO_CHUNK_TOKENS=16384 \
    INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 INFERNO_SHARD_LOAD=1 \
    INFERNO_MICRO_BATCH=4096 \
    timeout 3600 target/release/perfbench --scenario curve --dense-mode layer-split \
      --context 262144 --prompt-tokens 232448 --ids "$(cat .agents/perf/ids-16384.txt)"
```

`--scenario curve` is new in this commit: it cycles `--ids` to `--prompt-tokens`, walks the prompt one
chunk at a time **from an empty context**, times each chunk and prints its own line, then the average.
It is the same four-rank forward the wall arms use, so a chunk's `perfbench: rank N: …` and `arena rank=N: …`
lines in the same log are that chunk's.

**Shape, stated because it is not the wall arms' shape:** the plan's `chunk_tokens_max` under the layer
split is **8,192**, so the prompt is **29 chunks** (28 × 8,192 + one of 3,072), each walked as 2 slices of
4,096. The context grows 0 → 232,448.

The prompt is the canonical 16,384-id file cycled 14.2 times, i.e. **8 distinct tokens** — the same
synthetic family every wall in this project is measured on (`CAMPAIGN-basalt.md`'s recorded caveat). It is
not real text, and no number here predicts a real-text prefill.

Runs: the harness ran the prompt four times (warm-up + samples). The first was **557 t/s** (cold: the page
cache warming), the other three **576 / 576 / 577 t/s** — a 0.01 % spread, so the curve is repeatable to
three digits. `Cached` before 58.9 GB, after 58.5 GB.

## 3. The curve

| chunk | context | tokens | ms | t/s |
|---:|---:|---:|---:|---:|
| 1 | 8,192 | 8,192 | 11,021.700 | 743 |
| 2 | 16,384 | 8,192 | 10,766.617 | **761** |
| 3 | 24,576 | 8,192 | 12,187.059 | 672 |
| 4 | 32,768 | 8,192 | 12,716.776 | 644 |
| 5 | 40,960 | 8,192 | 12,955.800 | 632 |
| 6 | 49,152 | 8,192 | 13,165.265 | 622 |
| 7 | 57,344 | 8,192 | 12,978.704 | 631 |
| 8 | 65,536 | 8,192 | 12,623.368 | 649 |
| 9 | 73,728 | 8,192 | 12,697.959 | 645 |
| 10 | 81,920 | 8,192 | 12,864.549 | 637 |
| 11 | 90,112 | 8,192 | 13,019.073 | 629 |
| 12 | 98,304 | 8,192 | 13,139.773 | 623 |
| 13 | 106,496 | 8,192 | 13,313.201 | 615 |
| 14 | 114,688 | 8,192 | 13,521.098 | 606 |
| 15 | 122,880 | 8,192 | 13,646.529 | 600 |
| 16 | 131,072 | 8,192 | 13,836.873 | 592 |
| 17 | 139,264 | 8,192 | 14,014.993 | 585 |
| 18 | 147,456 | 8,192 | 14,191.395 | 577 |
| 19 | 155,648 | 8,192 | 14,344.028 | 571 |
| 20 | 163,840 | 8,192 | 15,523.986 | 528 |
| 21 | 172,032 | 8,192 | 15,661.952 | 523 |
| 22 | 180,224 | 8,192 | 15,990.382 | 512 |
| 23 | 188,416 | 8,192 | 16,136.798 | 508 |
| 24 | 196,608 | 8,192 | 15,547.403 | 527 |
| 25 | 204,800 | 8,192 | 16,551.056 | 495 |
| 26 | 212,992 | 8,192 | 16,705.517 | 490 |
| 27 | 221,184 | 8,192 | 16,879.507 | 485 |
| 28 | 229,376 | 8,192 | 16,951.900 | 483 |
| 29 | 232,448 | 3,072 | 10,226.059 | 300 |
| **average** | | **232,448** | **403,179.725** | **577** |

## 4. What the shape says

**The deceleration is a context effect, and its families are known.** From the per-family table
(`per-family-cost.md`, same tree, 262 k): `qsa_attn` 7,551 ms and `indexer` 3,564 ms are **46 % of all
compute**, and both grow with the context the chunk sees — the indexer scores `context/4` blocks
(232 k/4 = 58,112 against 49 k/4 = 12,288, a 4.7x) and the attention gather reads the selected union.
Everything else is flat (`gdn` 4,489, `routed` 3,865, `hyper_read` 3,321 — all context-independent at
fixed chunk width). Chunk 2 → chunk 28 costs **+6.2 s a chunk**, and 46 % of the compute growing 4.7x is
the only term of that size.

**Chunk width dominates everything else at a fixed context.** Chunk 6 (8,192 tokens at 49 k context) is
622 t/s; the wall arms' **16,384**-token chunk at the same 49 k context is **832 t/s** — 34 % better per
token, because the expert tier is read once per chunk either way. The curve is therefore measured on the
*narrower* of the two shapes the campaign has, and a 16,384-token curve would start higher and decay from
there. It was not run: the plan's split ceiling is 8,192 and raising it is a separate change.

**Chunk 29's 300 t/s is a 3,072-token chunk**, i.e. the same fixed per-chunk cost over 37.5 % of the
tokens. It is 2.5 % of the prompt's time and it is the reason the average (577) sits below the arithmetic
mean of the chunks (587).

## 5. The comparison, stated properly

| | prompt | chunks | fill term | average | tail |
|---|---:|---:|---|---:|---:|
| peer engine (basalt) | 231,897 cold | 12 (16,384) | amortised `3/12 × S_max` | **3,882** | 5,500 |
| **ours, isolated chunk** | 16,384 | 1 | `3/4 × 13,011 = 9,758 ms` (47 %) | 832 (single) | — |
| **ours, 232 k prompt** | 232,448 | 29 (8,192) | amortised `3/n × S_max` | **577** | 483 |

So we are not 6.6x behind on an isolated chunk, and we are **6.7x behind on the long-prompt average** —
the number that was never measured and the one that decides the campaign. The isolated-chunk figure was
flattering by 44 % against our own long-prompt average and meaningless against theirs.

**What is not explained by fill or by context, and is therefore the real target:** even our best chunk
(761 t/s at 16 k context, ~1,314 µs/token) is 4.9x off their average, and their average is over a *cold*
232 k prompt. At 761 t/s the wall per 8,192-token chunk is 10.8 s, of which the per-family table says
~4.7 s is compute across four ranks (8,192 tokens × 392 µs/token ÷ 2 slices) — so **more than half of
even the best chunk is not compute**, and the terms left are the hop (which is serial at 2 slices), the
route readback, and the tier's supply.

## 6. What this licenses

1. **Every future prefill claim is quoted as a long-prompt average with its curve**, not as one chunk.
   The one-chunk number is a *pipeline-fill measurement* at that slice count, and it moves with the walk.
2. **The resident tier is the lever, and this curve is its acceptance test**: the rewrite's target is
   that the average beats 3,882 t/s, or that the curve stops decelerating and the residual gap is named.
   The five knobs tonight (arena GiB, walk, fadvise, huge pages, pool size) all exist to manage the
   consequences of assembling slabs at runtime, and each of them measured at roughly ±3 % of the wall.
3. **The chunk width is a real, separate lever** (8,192 → 16,384 was 34 % per token at a fixed context),
   and the plan's split ceiling of 8,192 is what pins it. Not measured here; named so it is not lost.

## 232 k decomposition: the largest term is hop wait, and attention is 11 % of device

Shape: chunk 16,384 (walk 4,096), context 262,144, prompt 232,448 = 29 chunks, layer split over four ranks,
mass policy. Six samples. **Average 591 t/s** (median 393,212 ms, p10 393,024, p90 393,674), **+2.4 % on the
recorded 577 t/s** - that is the K ring's share at the long shape (the forward shape showed -6.7 % on
`qsa_attn`, and this is where it lands).

**Per chunk, the fill amortises exactly as expected and then the context cost takes over:**

| chunk | context | tokens | ms | t/s |
|---:|---:|---:|---:|---:|
| 1 | 8,192 | 8,192 | 10,968.8 | **747** |
| 2 | 16,384 | 8,192 | 9,966.4 | **822** |
| 3 | 24,576 | 8,192 | 11,337.7 | **723** |
| 27 | 221,184 | 8,192 | 16,146.6 | **507** |
| 28 | 229,376 | 8,192 | 16,092.3 | **509** |
| 29 | 232,448 | 3,072 | 9,797.2 | **314** |

So the 761 -> 483 decay in the earlier arm now reads as 822 -> 507 between chunk 2 and chunk 28: **the last
chunk is half-width and pays fill at full cost**, which is why the average (591) sits below the plateau.

**Where the last chunk's 9,770 ms goes, per rank (rank 3 is the wall):**

| rank | layer ms | moe | attn | hop wait | wall | hop share |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1,784.9 | 539.3 | 1,158.7 | 0.0 | 1,804.3 | 0 % |
| 1 | 1,835.1 | 603.7 | 1,231.1 | 1,821.6 | 3,667.3 | 50 % |
| 2 | 3,380.9 | 2,151.8 | 1,228.9 | 3,685.0 | 7,068.4 | 52 % |
| 3 | 2,679.1 | 1,594.2 | 1,084.7 | 7,086.0 | **9,769.8** | **72.5 %** |

**The largest term at 232 k is hop wait, not device.** On the wall-setting rank it is **7,086 ms of 9,770
(72.5 %)**, while its own device work is 2,679 ms (27 %) - and of that device, **attention is 1,085 ms (11 %
of the chunk) and moe 1,594 ms (16 %)**. The single-chunk split recorded earlier (fill 49 %, device 21 %,
fetch 11 %, host 17 %) said fill was large; at the shape the product is judged by, **fill dominates**: every
downstream rank idles while the upstream rank's layer work and hop latency are serialised.

**Rank 2 is the slowest device stage (3,381 ms, moe 2,152 ms) and it is what feeds rank 3's 7,086 ms of wait.**
That is a placement statement, not a kernel one: the stage cost is unbalanced 539 / 604 / 2,152 / 1,594 ms of
moe across the four ranks, a **4.0x spread**, and the pipeline pays the slowest stage on every chunk.

**This decides the axis:** at 232 k the value is in **placement** (even the moe work across stages so the
slowest stage stops setting the wall) and **partitioning**, not in attention's kernel - attention is 11 % of a
chunk that is 72.5 % waiting. A new attention design would be worth at most what it takes off that 11 %.


## Per-layer placement: the arm is blocked on its own input, and on the hop ring

**Blocker 1 - the measured table the map must be derived from does not cover 48 layers.** `per-layer-cost.md`
carries **48 rows but only four distinct layer indices** (0, 1, 2, 3): it is a per-rank table of a few layers, not
one `moe` number per layer of the model. Balancing a 48-way assignment against it is not possible, and the brief
is right that the map must come from measurement rather than a guess - so **the prerequisite is a 48-row `moe`
table**, which is one `INFERNO_LAYER_COST=1` forward over the 232 k shape with the per-layer rows kept for all
twelve layers of each rank (the curve logs already print them; the arm needs them aggregated into a file).

**Blocker 2 - the hop ring is sized for a contiguous split.** `exec.zig:1672` defines the ring as "how many
slices this stage may have in flight", and the load reports `hop ring N slot(s) = B` with the reservation carved
for the contiguous case. A non-contiguous map lets **every adjacent layer cross cards**, so the boundary count
goes from **3 per chunk to as many as 47**, and each live boundary needs a slot and its residual buffer
(167,772,160 B a boundary at 4,096 tokens, per the load line). **47 live boundaries at 4,096 tokens is 7.9 GB of
residual buffers** - more than the card has free beside the KV carve. So a non-contiguous map is not a
`layer -> rank` table alone: it needs the ring resized (fewer slots in flight, i.e. a shallower pipeline across
boundaries) or a boundary count deliberately kept low by construction.

**What that means for the thesis, stated honestly:** the 4.0x `moe` spread (539 / 604 / 2,152 / 1,594 ms) is real
and it is what feeds the 72.5 % hop wait, and a balanced map would set every stage near the mean (1,222 ms) - the
projected wall chunk falls from 9,770 ms toward `1,222 + hop latency`, which would be **well past the 900 t/s
bar**. But the two prerequisites above decide whether the map can be *expressed* on this topology: the ring's
slot count and the residual buffers are the topology constraint that a generic engine does not have to solve and
this one does. **That is exactly the asymmetry the project is built on - it just costs a ring redesign before it
costs a map.**

**The exact next edits, in order:**
1. Emit a **48-row `moe`/`attention` table** from one 232 k curve run (`INFERNO_LAYER_COST=1`, all twelve layers
   per rank, rows concatenated per rank and offset by `rank * 12`).
2. Solve the assignment on it: LPT over `moe` descending with 12 layers a rank (the layer count is the KV and
   state constraint, not a preference), and record the spread achieved.
3. **Before that map runs, price the ring**: with a map that keeps each rank's layers in at most *k* runs
   (contiguity groups), the boundary count is `sum(k_r) - 1`. Ask for `k <= 2` first - a two-block split per rank
   is 8 boundaries, ~1.3 GB of residual, which fits - and only widen if the ring can pay for it.
4. Keep `INFERNO_SPLIT_RANGES=even` as the control on the same run, digest-gate both, then measure per rank:
   `moe`, attention, hop wait, wall, per-chunk curve, and the 232 k average against **591**.
