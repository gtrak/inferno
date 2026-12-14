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
