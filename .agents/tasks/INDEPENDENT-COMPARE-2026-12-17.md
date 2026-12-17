# Independent comparison — basalt's engine vs ours (prefill, decode, quality)

**IND-1, 2026-12-17, independent reviewer.** No GPU run, no code change. Every number below was
re-read at its primary source; where a number in our notes could not be traced to a primary
source it is marked **unsourced**. Where a claim is derived rather than measured on both sides it
says so.

Primary sources used:

- basalt: `/home/gary/opt/basalt/pp4.md` (950 lines, entries 2026-11-02/03), `git/docs/models/qwen38-flash-next.md`,
  `git/docs/precision/qwen38-flash-next.md`, `git/docs/precision/quality.md`, `git/docs/running.md`,
  `git/docs/changelog/0.5.6.md`, `git/docs/community/benchmarks.json` (145 rows),
  `/home/gary/opt/basalt/models/PACK-COMPARISON.md`, `/home/gary/opt/basalt/basalt-ctl` + `extra-env`,
  their **own served log on this box** `/home/gary/opt/basalt/basalt-server.log` (6,198 `done` lines)
  and `~/.cache/basalt/e2dfc9b63c86e678/engine.log`.
- us: `BASALT-COMPARISON.md`, `BASALT-DECODE-COMPARISON.md`, `DEVICE-REGIONS.md`, `compute-gap.md`,
  `NIGHT-LEDGER-2026-12-17.md`, `HANDOFF-prefill-2026-12-17.md`, `cross-chunk-stream-2026-12-17.md`,
  `DECODE-CAMPAIGN-2026-12-17.md`, `quality-budget-2026-12-16.md`,
  `basalt-quality-attributions-2026-12-16.md`, `mtp-acceptance-2026-12-17.md`,
  `decode-mtp-2026-12-16.md`, `host/src/bin/qualitygate.rs`, `tools/kld-t-sweep.sh`.

Tree state: this worktree's branch is `lane/w2b` at `c587e0a`; the main tree
(`/home/gary/dev/inferno`) is on **`lane/w4a8-4x` at the same `c587e0a`**. The branch literally
named `main` is `ad43352` (2026-12-10) and is **498 commits behind** — nothing in this campaign is
on `main`.

---

## 1. The two engines

**basalt.** One C++/CUDA binary (`bin/basalt`, `.basalt` pack format v2) serving `--serve` or
one-shot CLI/bench. Qwen3.8-Flash-Next served pack is **`NVFP4-DQ8`** (123.3 GiB): routed experts
are NVIDIA's NVFP4 type-40 blobs (E2M1 codes + UE4M3 scale per 16, moved bit-for-bit from the
checkpoint, 63.3 GiB); dense projections (attention q/k/v/o, GDN qkv/z/out, shared expert) are
**Q8_0** quantized once from BF16 in ggml's reference rounding; the PLE n-gram table is Q8_0 at
170 B/row (54.4 GB) **streamed from the SSD unbuffered** (`--ple-io direct`); hyper-connections
keep BF16 plus an int8 `hc8` copy (f16 scale per 32) whose up-product is a two-term f16 MMA;
`lm_head` is Q8_0 behind a lossless two-stage verify head; KV is **fp16 by default** (int8 in their
quality gate); GDN state fp32. Parallelism on 4 cards is either an **expert tier** (main card +
3 peer tiers, adaptive copies) or a **layer split** (one stage per card, hand-off through
page-locked host RAM: prompt 40 KiB/token × 2 crossings, decode 50 KiB/token via zero-copy mapped
access). Their own measurement makes **TP4 not wire-viable on this box** (concurrent links saturate
at ~8.5 GB/s; 2.14 GB/s per link at 4-way). Prefill reads `--prefill auto` = **16,384 tokens per
chunk** (32,768 for NVFP4), already **pipelined across stages** (successor stage on its own thread,
double-buffered, one chunk of lookahead), routed experts on W4A4 FP4 tensor cores from chunks
≥1,024 (MMQ int8 below), CPU computes 0.6 of streamed prompt experts. Decode is **speculative
verify windows**: `--spec 8` default (up to 8 rows = 1 token + 7 drafts), an MTP drafter plus
`--suffix-draft` prompt lookup, window width chosen by a draft-acceptance rule; the 4 stages are
**92 % serialized** (window ≈ Σ stage GPU work, `gpu_ms = 16.14 + 2.80·T` fitted with <0.3 ms
residual).

**inferno (ours).** Zig hot path + CUDA C++ kernels compiled for sm_120a, Rust server/CLI, static
C ABI. Same checkpoint (NVFP4 experts from the checkpoint's own codes/scales; dense Q8_0 int8
per-32; `lm_head` Q8_0 with a bit-plane head; PLE table is the checkpoint's F8_E4M3 per-tensor
table, 51.2 GB **host-resident mmap gather**; hyper two-term on layers 0–5; GDN state fp32; KV
**bf16**, kept fp16-class by operator decision — no int8 KV). Parallelism at the shipped shapes is
a **layer split** over 4 ranks (14/12/10/12) with a hop ring (walk 2,048 = 8 slices, hop depth 2)
and an expert slab tier across VRAM+host RAM. Prefill reads **16,384-token chunks**; per-family
kernels differ mechanically from theirs in the two biggest places: **GDN is a chunk-64 FFMA UT
transform** (theirs is a chunk-16 TF32/BF16 MMA solve) and **attention/indexer** are our own
kernels (indexer now tensor-core). Decode is **one token per step, no speculation** (the MTP
layer is typed in the manifest, its acceptance measured, and it is deliberately not wired), one
64-step burst = 24.371 ms/token.

---

## 2. Prefill, both sides, with conditions

Everything on this box (4× RTX 5060 Ti, PCIe 4.0 x4 bifurcated) unless noted. "fresh" = new
tokens from an empty context.

### 2a. basalt

| arm | who / when | chunk | topology | context | KV | spec | clocks/power | result |
|---|---|---|---:|---|---|---|---:|---:|
| `basalt-bench -p 16384,32768,65536 -r 1`, cut 8,20,34 | pp4.md, 2026-11-02 | 12,288 | layer split 8,20,34 | fresh | not stated | `--spec 8` | 180 W | **1,755 / 2,400 / 3,085 t/s** (whole-read) |
| chunk sweep on `-p 65536 -r 1` | pp4.md, 2026-11-02 | 8,192→32,768 | 8,20,34 | 64k read | — | — | 180 W | **16,384 = 3,069 ± 44** (peak); 12,288 = 3,007; 8,192 = 2,781; 32,768 = **971** (SSD collapse, cause found: prompt path borrowing 3,189 cache slots) |
| 205k read, 12,288 chunks | pp4.md §1, 2026-11-02 | 12,288 | 8,20,34 | 205k | — | `--spec 8` | 180 W | 50.8 s, **3,934 avg**, 1,970 first-30k, **4,767 steady** (no "tail" figure exists in pp4.md) |
| `PACK-COMPARISON.md` speed row (DQ8, served flags) | basalt, 2026-11-18 | 16,384 | split 9,21,35, split-device 2,3,1, resident-budget 37, resident-experts | fresh | **fp16** | `--spec 8 --suffix-draft 8` | not stated | **2,298 t/s** (`pp16k`) |
| **served log, this box**, fresh reads ≥90k (n=310) | observed here, 2026-11-03…12-01 | 16,384 | split 9,21,35, resident-experts, 38.94 GiB of experts in RAM | up to 258k | fp16 | spec 8 | box default | whole-read **median 4,116, p75 4,566, max 5,517 t/s**; 146,822 tokens in 32,134 ms = **4,569 t/s** |
| same log, short fresh reads | observed here | 16,384 | same | fresh | fp16 | spec 8 | — | **893 t/s** (6,719 tok, 7,525 ms), **1,266 t/s** (12,874 tok, 10,166 ms) — a ~5–6 s cold ramp |
| community row `sean-248`, NVFP4-DQ8 | submitted via `basalt-bench --community`, 2026-11-20 | 16,384 | **expert tier**, PCIe **4.0 x8**, EPYC, 123 GiB | 66k | int8 | default | 180 W **+350 core/+6000 mem OC** | pp16k **2,832.5**, pp64k **4,126.7** (different box) |

Their own guard against like-for-like mistakes, from pp4.md §1 — *"Do not compare 2354 t/s
against prefill64k 2699 … the legitimate comparison is 3,934 avg / 4,767 steady"*.

### 2b. ours (inferno)

| arm | who / when | chunk | topology | context | KV | spec | load | result |
|---|---|---|---:|---|---|---|---:|---:|
| `--scenario forward` (with per-chunk join, **the control**) | ledger 04:17, 2026-12-17 | 16,384 | 14/12/10/12, walk 2,048 (8 slices), hop 2 | past 49,152, plan 262,144 | bf16 | none | 1.14 | **3,690.037 ms = 4,440 t/s** |
| `--scenario stream`, chunk 4 of a 65,536 prompt | `cross-chunk-stream`, reported | 16,384 | same | 49,152 | bf16 | none | 2.30/3.03/3.06 | **2,728.1 ms = 6,006 t/s** (chunks 2/3 = 6,059/6,053) |
| `--scenario stream --prompt-tokens 65536` whole prompt | `cross-chunk-stream`, **outcome=reported** | 16,384 | same | 65k | bf16 | none | 2.3–3.1 | **12,781.681 ms = 5,127 t/s average** (chunk 1 fill = 4,654.5 ms = 3,520 t/s) |
| `--scenario stream --prompt-tokens 232448` whole prompt | ledger 05:35, **outcome=Void** (load 3.98→4.81) | 16,384 | same | 232k | bf16 | none | jitter | 42,222 ms = **5,505 t/s average**; chunks 2–6 **6,000–6,088**; far end (229k) **5,475** (−9 %) |
| `--scenario curve --prompt-tokens 232448` (with join) | ledger 04:17, **outcome=Void** | 8,192 | same | 232k | bf16 | none | jitter | 71,439.8 ms = **3,254 t/s average** (16k 3,419 → 229k 3,204) — the published long read is still this with-drain arm |

### 2c. The comparison, both ways

| | theirs | ours | reading |
|---|---:|---:|---|
| whole fresh prompt average, long (≥65k) | 4,116 median / 4,569 (146.8k) | 5,127 (65.5k, reported) / 5,505 (232k, voided) | **we are ~1.25–1.34× ahead on the average**, and the reason is their cold ramp: 8,448 tokens in ~6 s (~1,400–2,000 t/s) against our chunk-1 fill at 3,466–3,520 t/s |
| short fresh prompt (6k–16k) | 893–1,266 t/s (served), 2,298 t/s (`pp16k` bench) | chunk 1 fill 3,466–3,520 t/s (cold+fill), **no short-prompt arm of our own** | ours looks better, but we have never measured a standalone 1k–16k fresh prompt |
| steady per 16,384 chunk | implied ~**2.7–3.2 s** (their served log's read intervals 4,800–6,144 t/s) | **2,728 ms** (6,006 t/s) | **parity**; our notes' "0.65× their steady" compared against their *2026-11-02 chunk-12,288* 4,767 |
| with-join control | they have no per-chunk join (pipelined since before 11-02) | 3,690 ms (4,440 t/s) | our with-join figure is a **harness** cost, not an engine cost |
| far end (229k) | 3,816–4,894 t/s in the last intervals of a 232k read | 5,475 t/s (−9 % from 100k) | both engines lose rate with context; basalt's does **not** speed up with context |

**The number to hold against basalt is per-chunk, not per-prompt**: at 16,384 tokens with the
house full, their engine takes ~2.7–3.2 s per chunk and ours takes 2.73 s. The prompt-average gap
is a cold-start gap.

---

## 3. Decode, both sides, with conditions

### 3a. basalt

| arm | who / when | past | spec | power | result |
|---|---|---|---:|---:|---|
| `basalt-bench -t conv,struct,prose -r 2 --seed 42`, cut 8,20,34, chunk 12,288 | pp4.md, 2026-11-02 | fixtures: conv/prose 1,200 tok prompts, struct up to 8,192 | **`--spec 8`** | 180 W | **conv 113 ± 0, struct 192 ± 1, prose 102 ± 3 t/s**; accept 67.8 / 98.0 / 63.7 %; T 2.57 / 7.78 / 2.33; window 25.52 / 42.35 / 24.56 ms |
| served flags, DQ8 | `PACK-COMPARISON.md`, 2026-11-18 | same fixtures | `--spec 8 --suffix-draft 8` | not stated | **conv 121, struct 203, prose 102** |
| community row 4×5060 Ti DQ8 (x8 links, expert tier, int8 KV, OC) | `sean-248`, 2026-11-20 | fixtures | default | 180 W + OC | **conv 121.4, struct 238.9, prose 117.9**; token-weighted **193.0** |
| **served log, this box**, 5,462 requests ≥100 generated tokens | observed here, Nov–Dec | real traffic up to 150k+ | spec 8 + suffix 8 | box default | **median 108.8 t/s**; by acceptance: <70 % → 103.5, 70–79 % → 120.5, 80–89 % → 143.2, ≥90 % → 165.6 (max 190.3) |

Basalt's decode *structure*, all measured by them: `gpu_ms = 16.14 + 2.80·T` (fixed term = 71 % of
a prose window), stages 92 % serialized (Σ 22.64 ms against a 24.54 ms window), stage 0
host-service-bound (~8 layers of ring per window), MoE expert read at 466 GB/s = 104 % of HBM
peak, hyper at 34 % of peak (their only remaining kernel opportunity, ~2–3 %), **167.8 t/s
retracted** ("does not reproduce and no command for it is known"), width already at its optimum
(prose peaks at T≈4–5, 95.6 t/s modelled against 95.6 measured at T 2.9).

Note their "spec on vs off" numbers we quote (code 82.6 vs 62.2, conv 78.1 vs 64.7, prose 69.6
vs 65.2) are from changelog **0.3.0 §"Drafting" and are for DeepSeek-V4.1-Flash on two cards**,
not Flash-Next — see §6.

### 3b. ours (inferno)

| arm | who / when | past | spec | result |
|---|---|---|---:|---|
| `perfbench --scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1`, 16-id prompt | ledger 14:50, **not voided**, whole-box lock | **16** | none | **1,559.741 ms / 64 = 24.371 ms/token = 41.03 t/s** (W2-B, `7a910ed`); prior control 1,602.848 ms = 25.045 ms/token = 39.93 t/s |
| same harness, 4,000-id prompt | `decode-mtp-2026-12-16`, 2026-12-16 tree (pre-wave) | **4,000** | none | **61.008 ms/token = 16.39 t/s** (+22.4 ms/token, all of it attention + indexer over the history) |
| MTP acceptance (not wired) | `mtp-acceptance`, 2026-12-17 | 16 | k=1 teacher-forced | **α̂ 0.914 (A) / 0.606 (B)**, Wilson lower 0.873 / 0.545; U(2) = 17.00; C_draft ≈ 2.1 ms |
| MTP projection at k=3 | ledger 13:45 (on the 25.04 baseline) | 16 | k=3 | ~91 t/s (A) / ~57 t/s (B); at a 4 k history the design note works it out at **1.3–1.4×**, not 1.6–2.4× |

### 3c. The comparison

| | theirs (prose) | theirs (struct) | ours now | ours + MTP k=3 (A / B) |
|---|---:|---:|---:|---:|
| t/s | 102 (bench) / 103.5–108.8 (served median) | 192 (bench, 238.9 OC/other box) | **41.03** | ~91 / ~57 (projection) |
| tokens per weight pass | 2.33 | 7.78 | **1** | 3.51 / 2.20 (projection) |
| ms per window/step | 24.56 (GPU 22.66) | 42.35 | **24.371** | ~37.9 (projection) |
| ms per token | 10.5 | 5.44 | 24.371 | 11.0 / 17.5 |

**The single honest sentence**: our per-window cost is already at their per-window cost (24.37 ms
vs 24.56 ms), and our whole decode deficit is that their window emits 2.33 tokens on prose and
ours emits one. That is **speculation**, and it is measured on their side and measured-not-wired
on ours. The context condition is **not** like-for-like: our 41.03 t/s is at `past = 16`, theirs at
~1,200-token prompts, and our own 4,000-past measurement (on a Dec-16 tree, before the whole
wave-1/2 decode campaign) was +22.4 ms/token.

---

## 4. Quality

Same base file, same scoring rule, same rows: `/home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld`
(100 chunks × 512 wikitext-2 tokens, 25,500 scored rows, base PPL 3.2733), scored with basalt's own
`PplGate::row` arithmetic reproduced in `host/src/bin/qualitygate.rs`.

| | basalt `NVFP4-DQ8` (the bar) | ours |
|---|---:|---:|
| KLD mean | **0.05568** | **0.05482** (T 66) / 0.05425 (T 512) |
| same top-1 | 92.26 % | 92.17 % |
| PPL (base 3.2733) | **3.2894** | **3.2894** |
| gate condition | 100 chunks, **T 3 verify windows through the decode path**, **int8 KV**, tiers pinned, 4×5060 Ti (PACK-COMPARISON); their per-switch ablations are 400 W 5090 + 180 W 5060 Ti | 100 chunks, **T 66 tokens per forward through the prefill path** (8 forwards per 512-token chunk), **bf16 KV**, tree `c1d1896`, measured 2026-12-16 21:20 |
| instrument floor (base against itself) | 0.020170 | 0.020170 |
| divergence above the floor | 0.03551 | 0.03465 (T 66) / 0.03408 (T 512) |

**What the two conditions differ by, and how big it is.** Their gate scores rows through the
decode path in T=3 windows; ours scores rows from a prefill path in T=66 groups; their KV is int8,
ours bf16. Their own paired ablations bound all three conditions: prompt path vs decode path
**−0.0000 [−0.0010, +0.0009]**, int8 vs fp16 KV **+0.0000 [−0.0010, +0.0010]**, T 1 vs T 3
**bitwise equal (5,100/5,100 rows)**. So each uncontrolled condition has a ±0.001 CI half-width
centred on zero — **wider than the 0.00086 margin the 0.05482 is quoted against**. On our own side
the T parameter is not neutral: 0.05482 (T 66) against 0.05425 (T 512) is 0.00057, two-thirds of
the margin. There is no like-for-like claim available at this precision; the defensible statement
is **parity within ~0.001**.

Second, the shared floor: 0.0202 of the 0.055 is llama.cpp's −16 log-prob clip in the base file,
and most of the remaining ~0.034 is the checkpoint's own NVFP4/Q8_0/PLE quantisation, shared with
basalt (same experts bit-for-bit). Basalt's "all roundings off" arm on the same base reads 0.05308
— i.e. **a hypothetically perfect engine would read ~0.0531**, 0.0012–0.0017 below us, not 0.009.
Their served pack is also the *non-default* download: `NVFP4-DQ6_K` (0.0624 KLD, ~9 % faster
prose) is the default pack; DQ8 is what their box and their bench table serve.

Also unmeasured by their gate: their own **FP4 tensor-core prompt path** (the gate's 256-token
prefill halves run MMQ). Measured separately by them: +0.0018 [0.0002, 0.0035] KLD at 2,049-token
prompts, 24 chunks; unresolved at 8,193 tokens / 6 chunks. Our 0.05482 is a prefill-path number,
so it is the closer of the two to that condition.

---

## 5. What explains the gaps, ranked by evidential strength

1. **Speculation — tokens per weight pass. Directly measured on both sides; the whole decode gap.**
   Theirs: prose 2.33 / conv 2.57 / struct 7.78 tokens per window with `--spec 8`, acceptance
   63.7–98 % measured per fixture, delivery exact (275/275 prompts identical, 62,271/62,271 rows
   bit-identical; a forced window at T 1 vs T 7 is byte-identical). Ours: 1 token per 24.371 ms
   step; α̂ and C_draft measured, wiring not started (operator decision 2026-12-17). Our window is
   already theirs: **24.371 ms vs 24.56 ms**. Nothing else in decode is of this size.
   *Confidence: high — both sides direct measurement, same box.*
   *Gap in the evidence: their fixtures are 1,200-token prompts, our arm is `past = 16`; our
   4,000-past step is +22.4 ms/token and was last measured on a Dec-16 tree.*

2. **Cross-chunk prefill overlap — theirs built since before 11-02, ours a harness join until
   today. Directly measured on our side; derived for theirs.**
   Ours: the with-join control 3,690.037 ms against 2,728.1 ms streamed (chunk 4) — the drain was
   `perfbench::forward_four_ranks` spawning and joining four rank threads per chunk, not the core
   (`openSequence` already loops chunks in one call per rank). Theirs: chunk pipelining with a
   thread per successor stage and double-buffered hand-off, so their per-chunk steady rate is
   implied by their served log's read intervals at 4,800–6,144 t/s (~2.7–3.2 s per 16k chunk),
   which is parity with our 2.73 s. *Confidence: high on our number, medium on theirs (interval
   derivation from rounded second stamps; their published steady figure, 4,767, is a Nov-02
   chunk-12,288 measurement).*

3. **Prefill per-family device rates (their GDN on tensor cores vs our FFMA; hyper read; indexer;
   QSA projections; router). One side measured, the other side a single second-hand profile.**
   Our family table is instrumented (event-pair kernel time, 7,932 launches, `dropped=0 untimed=0`)
   — high confidence on our side. Their numbers (GDN 417, hyper read 166, indexer 297, QSA attn
   260, QSA proj 111, router 12, shared 47, hyper write 116, routed 430 incl. 221 GEMM, inputs 96 =
   1,951 ms per stage at chunk 16,384) come from **one `--prefill-profile` run recorded in
   `compute-gap.md` (2026-12-11) whose raw log is no longer on disk**, and their source carries no
   per-family prefill timings of its own. The GDN mechanism difference (chunk 64 FFMA vs chunk 16
   TF32/BF16 MMA solve) is verified in both codebases. *Confidence: medium.*
   *Two defects in the record: the stage is labelled "12 layers" but the 9,21,35 cut gives
   **layers 35–47 = 13 layers** (pp4.md's own cut table is 8/12/14/14 for 8,20,34), an ~8 % error
   in every per-layer ratio; and the same file (`DEVICE-REGIONS.md §4`) states the layer mix is
   unknown, bound 1.8–2.4× on GDN.*

4. **Cold-start cost — the reason our prompt *average* leads. Their PLE table is read from the SSD
   on demand (54.4 GB, `--ple-io direct`); ours is a host-resident 47.7 GiB mmap gather.**
   Measured on both: their served short fresh reads 893–1,266 t/s (a ~5–6 s ramp) and 1,970 t/s
   over the first 30k of a 205k read; our chunk-1 fill 3,466–3,520 t/s. *Confidence: medium-high
   on theirs (own served log), medium on ours (chunk 1 of a 4-chunk prompt, load 2.3–3.1; we have
   no standalone short-prompt arm).*

5. **Long-context growth — same direction on both sides. Ours measured, theirs inferred.**
   Ours: indexer block scores 7.3× and attention 2.0× from 16k to 262k (`ad43352`), 16k→229k
   −4.3 % to −9 % on the curve/stream. Theirs: their served log's read intervals fall from ~5,150
   to ~3,800–4,900 t/s across a 232k read — the same direction; the claim in our notes that "their
   steady state speeds up with context" is not supported by pp4.md or by the log (their *average*
   rises with prompt length because the ramp amortises). *Confidence: medium.*

6. **Quality — parity, and the largest terms are shared.** See §4. Their 0.05568 against our
   0.05482 is 0.00086, inside the ±0.001 CI of the uncontrolled condition difference and
   two-thirds of our own T=66 / T=512 spread (0.00057). *Confidence: high that the two are
   indistinguishable at this instrument's resolution; no claim of a quality win is supportable.*

7. **Geometry and topology decisions — no gap.** Both engines chose a layer split on this box over
   an expert tier for the served config (`basalt: layer split forced on (the price model picked
   expert tier)`), both declined TP4 on measured wire grounds, both keep the checkpoint's NVFP4
   experts bit-for-bit. Their 4 stages vs our 4 ranks is the same coarse structure; the
   differences inside are §3 and §5.3.

---

## 6. What our recent summaries over-claim or omit

Ordered by how load-bearing the claim is.

1. **"decode 24.371 ms/token = 41.03 t/s on the W2-B branch (not yet merged on main)".** Stale.
   `7a910ed` (the W2-B merge) is 2026-12-17 14:50 and is an ancestor of `c587e0a`, which is the
   main tree's HEAD. What makes the sentence feel true is that the branch named `main` is
   `ad43352` (2026-12-10, 498 commits behind) — **nothing in the campaign is on `main`**, and
   should not be quoted as "on main" either way. The real caveat that is buried: the *server* has
   no multi-rank prefill/decode driver at all (`server/` drives `MockEngine`), so neither the
   41.03 t/s nor the 5,505 t/s is a served product number yet.

2. **"prefill: 232k stream prompt 5,505 t/s avg".** `outcome=Void` (load_average.one 3.98 → 4.81,
   other lanes building), per-chunk medians n=7. The **reported** long-prompt number is the
   65,536-token stream: **5,127 t/s average** (fragments equal, load 2.30/3.03/3.06). The "steady
   6,000–6,088" survives — the reported 65k arm's chunk-2/3/4 walls are 2,704/2,707/2,728 ms =
   6,059/6,053/6,006. Quote 5,127 as the reported number and 5,505 as a voided one.

3. **"16k chunk wall with-join 3,690 ms" presented as the prefill wall.** 3,690 ms is *our own
   harness's* per-chunk join (`forward_four_ranks` spawns and joins four threads per chunk) — the
   engine's `openSequence` does not join. Against basalt's per-chunk rate the correct number is
   **2,728 ms**. Quoting 3,690 as "where we are" on prefill understates us by 26 % and gets the
   framing backwards: it presents a harness defect as an engine result.

4. **"1.40× avg / 1.26× steady / level at the tail" (HANDOFF, BASALT-COMPARISON).** The base figure
   is pp4.md's **2026-11-02** notebook at chunk 12,288 (3,934 avg / 4,767 steady), and the
   "**5,500 tail**" is **not in pp4.md** (its §1 has `3934 avg | 1970 first-30k | 4767 STEADY`
   and nothing else) — unsourced in our record. Their *current* served log on this box gives
   4,116 median / 4,569 at 146.8k (so the average comparison holds at ~1.25×) but interval rates
   of 4,800–6,144 t/s, i.e. **per-chunk parity, not a 1.26× lead**. The honest 3-line version:
   we lead on the whole-prompt average because our cold ramp is cheaper; per chunk we are level.

5. **"Basalt: 102–192 t/s raw, ~250–500 with `--spec 8 --suffix-draft 8`" (DECODE-CAMPAIGN).**
   Both halves are wrong. 102 / 113 / 192 **are** the `--spec 8` numbers on 4×5060 Ti (pp4.md
   §5; PACK-COMPARISON's served row is 102 / 121 / 203 with `--spec 8 --suffix-draft 8`). The
   ~250–500 figures come from basalt's **RTX 5090 at 400 W with a 5060 Ti peer at 180 W**
   (precision doc: NVFP4 281.6 prose; 0.2.0 changelog: prose 297→330–337, struct 558→600). Using
   "~250–500" as the audit bar overstates basalt on this box by ~2×.

6. **"spec on vs off: code 82.6 vs 62.2, conv 78.1 vs 64.7, prose 69.6 vs 65.2" (BASALT-DECODE-
   COMPARISON).** Those are changelog 0.3.0's **DeepSeek-V4.1-Flash** numbers on two cards, not
   Flash-Next. Flash-Next has no published spec-on/off pair in their docs; the closest primary
   evidence is the acceptance and T per fixture (63.7 / 67.8 / 98.0 %) and the 275-prompt identity
   test.

7. **"KLD 0.05482, 0.00086 inside the 0.05568 bar" read as a like-for-like win.** Different
   conditions (their T=3 decode path + int8 KV; our T=66 prefill path + bf16 KV), and each
   uncontrolled axis has a ±0.001 CI by their own ablations — **wider than the margin**. Our own
   T=66 against T=512 differs by 0.00057. Quote it as parity, not a win. Related: the bar pack
   (DQ8) is not their default download (DQ6_K, 0.0624 KLD, ~9 % faster prose).
   And the repo's own `qualitygate.rs` / `tools/kld-t-sweep.sh` / `CAMPAIGN-basalt.md` call **T=66
   "basalt's measurement condition"** — it is not (theirs is T 3; 66 is our plan's logits band).
   Slot-20's note caught this; the comment is still in the tree.

8. **The per-family "theirs" column is quoted as if measured for the comparison.** It is one
   `--prefill-profile` run (2026-12-11, `compute-gap.md`), raw log gone, and the stage is labelled
   **12 layers** where the 9,21,35 cut puts **13** layers on the cards (35–47). Similarly
   `BASALT-COMPARISON.md` carries **three different per-stage ratio tables** from three trees
   (1.9× at 7,739 ms / 1.39× at walk 2,048 / DEVICE-REGIONS' 2.01× on rank 3's 11 layers) with no
   marker saying which is current; the first one a reader meets is the oldest. Also note the
   notation "430 + 221 GEMM" sums to 1,952 only if 221 is *inside* 430 — read naively it double
   counts a fifth of a stage.

9. **"their steady state speeds up with context (4,767 steady) where ours holds ~3,100 flat".**
   pp4.md's 4,767 is one steady figure at chunk 12,288 on a 205k read; nothing in pp4.md says it
   rises with context, and their served log on this box shows the interval rate **falling**
   across a 232k read (5,157 → 3,816 t/s). Our compacted notes promoted a whole-read average into
   a context trend.

10. **Omitted conditions on our own arms.**
    - **No power label anywhere in `NIGHT-LEDGER-2026-12-17.md`** — neither watts nor clocks.
      Their bench is explicitly labelled 180 W and their community row is labelled `OC core +350,
      mem +6000`. pp4.md's own rule ("label every rate with its power limit") is not met on our
      side, and rule 11 asks for `buff/cache` and load with any wall (load is present, power is
      not).
    - **Voided arms quoted as numbers in running text**: the 232k stream (load jitter), the
      `q-hyper` wall, the stream audit, and the 04:17 232k curve. Each is disclosed in its ledger
      entry and then used as a headline in the summaries.
    - **Our 41.03 t/s is at `past = 16`** with a 16-id prompt, while their fixtures are 1,200-token
      prompts; our own 4,000-past decode number (61.0 ms/token) is from a Dec-16 tree, before the
      entire wave-1/2 decode campaign, and is never requoted beside 41.03.
    - **We have no cold/short-prompt prefill arm of our own** (the 3,466–3,520 t/s is chunk 1 of a
      4-chunk prompt). The 2,298 t/s `pp16k` bench number our notes compare against is a
      *whole-fresh-16k-read*, a shape we have never run standalone.
    - **The published 232k curve (3,254 t/s) is still the with-drain harness arm**;
      `cross-chunk-stream` left `sample_curve` untouched on purpose, so the only reported long
      number is the 65k stream and the 232k curve is a with-join figure sitting beside it in the
      same ledger.
    - **Their docs are ~3.5 weeks old**: repo HEAD `009e501a` (2026-11-10) with doc commits to
      2026-11-23/24 (0.5.6); last served run on this box 2026-12-01. A "basalt's best" claim is a
      claim about a Nov-24 tree — which is defensible since the repo looks dormant, but it is not
      stated.

---

## 7. Where the record is stale, uncertain, or self-serving — the short list

| # | item | status |
|---|---|---|
| 1 | 167.8 t/s decode (pp4.md §1) | **retracted by basalt itself**; still the first line of their §1 "Baseline" |
| 2 | their "fixed term = CPU misses" reading of 16.14 ms | **refuted by basalt itself** (CPU pool 3 %, PCIe 0.00 %) |
| 3 | "MoE at 13 % of peak" | basalt's units error, retracted to 104 % of HBM |
| 4 | their 32,768-chunk "collapse" | resolved (SSD spill from borrowed cache slots) |
| 5 | "5,500 tail" (ours) | **unsourced** — absent from pp4.md |
| 6 | "~250–500 t/s" for basalt (ours) | **5090 box**, not 4×5060 Ti |
| 7 | spec on/off 82.6/62.2 etc. (ours) | **DeepSeek**, not Flash-Next |
| 8 | "T=66 is basalt's condition" (in-tree comments) | **wrong**; theirs is T 3 |
| 9 | per-family "theirs" 1,951 ms/stage | one profile run, raw log gone, "12 layers" vs 13 |
| 10 | 232k stream 5,505 t/s | **Void** (load jitter) |
| 11 | 24.371 ms/token "not merged on main" | merged at `c587e0a`; `main` itself is 498 commits behind |
| 12 | 232k curve 3,254 t/s | with-join harness arm, published as the long read |
| 13 | their three different per-stage ratio tables in one file | no "current" marker |
| 14 | "steady state speeds up with context" (theirs) | not supported; the log shows it falling |
| 15 | KLD margin 0.00086 | inside the ±0.001 CI of the uncontrolled condition gap; T-moves 0.00057 |
| 16 | power/clocks on our arms | absent from the 12-17 ledger |

---

## 8. Five-line verdict

1. **Prefill: level to slightly ahead, and the lead is cold-start, not steady state** — per 16,384
   chunk we are at 2,728 ms (6,006 t/s) against their ~2.7–3.2 s implied; the whole-prompt average
   favours us (5,127 reported at 65k against 4,116 median at ≥90k) because their SSD-streamed PLE
   ramp costs ~6 s.
2. **Decode: the deficit is speculation and nothing else is of that size** — our window (24.371
   ms) already equals theirs (24.56 ms), but theirs emits 2.33–7.78 tokens per window and ours 1;
   MTP is measured (α̂ 0.914 / 0.606, C_draft 2.1 ms) and unwired, so today we are 41.03 t/s
   against their 102–192 (108.8 median in their own served log).
3. **Quality: parity within the instrument's resolution** — 0.05482 against 0.05568 on the same
   base, 0.00086 margin, inside the ±0.001 CI of the condition gap and 0.00057 of our own T
   spread; 0.0202 of both numbers is the base file's own clip floor.
4. **The largest unmeasured comparison is long-context decode**: our 41.03 t/s is at `past = 16`,
   their fixtures are 1,200-token prompts, and our 4,000-past step was +22.4 ms/token on a Dec-16
   tree — the next honest arm is `--scenario decode` with a 1,200- and a 4,000-token prompt on
   today's tree, beside their fixtures' shape.
5. **Our notes over-claim in four specific places** (5,505 avg, 1.40×/1.26× steady with an
   unsourced 5,500 tail, "~250–500 t/s" and the DeepSeek spec numbers, and per-family "theirs"
   quoted as if fresh) and **the in-tree comment calling T=66 basalt's condition is wrong**; the
   reported, quotable prefill claim today is **5,127 t/s average at 65k, 2,728 ms per 16k chunk
   streamed, KLD parity**.
