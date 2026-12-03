# Headroom to the target — what FP8 dense actually buys, in ceiling terms

The question this answers: not "is 14.6 % good", but **how much of the gap to 150 tok/s decode does it close, and what does the
remaining gap consist of.** Inputs are measured, not assumed: HBM roofline **427 GB/s**, dense bytes **4.79 GB/token BF16** (3.515 dense + 1.271
`lm_head`) halved to **2.39 GB** by FP8, expert weights **480 selections × 2.76 MB = 1.32 GB/token**, QSA-capped KV **~25 MB** (12 layers × 2,051 keys ×
2 kv heads × 256 × fp8, K+V).

## The ceiling, which is the only thing FP8 changes

| | bytes/token | roofline time | **ceiling** |
|---|---:|---:|---:|
| BF16 dense | 6.14 GB | 14.37 ms | **69.6 tok/s** |
| **FP8 dense** | **3.74 GB** | **8.77 ms** | **114.1 tok/s** |
| FP8 dense + EP=4 (experts ÷ 4) | 2.75 GB | 6.44 ms | **155 tok/s** |
| *target* | *2.85 GB* | *6.67 ms* | *150 tok/s* |
| *bar (basalt, measured)* | 3.98 GB | 9.32 ms | *107.4 tok/s* |

**So FP8 dense does not buy a percentage; it moves the hardware ceiling from 70 to 114 tok/s (+64 %).** That is the whole of its value, and it is
decisive at the strategic level: **at BF16 dense the bar is unreachable on one card** (69.6 < 107.4), and with FP8 it is reachable. In that sense FP8 is
an enabler, not an optimisation.

It is also **not sufficient**: 150 tok/s needs 2.85 GB/token and FP8 alone reaches 3.74 GB — 31 % over. The remaining 0.89 GB is the expert set, and it is
recovered only by spreading experts across cards (**EP=4 → 2.75 GB → 155 tok/s**), or by amortising them across tokens (**MTP/speculation**, which
multiplies tokens per pass rather than shrinking bytes).

## Where the current 12.9 tok/s sits

Measured decode is **77.6 ms/token = 12.9 tok/s**, which is **8.9× the FP8 roofline**. So the campaign's remaining gap is **efficiency, not bytes** —
and the two terms that account for most of it are already attributed:

| term | measured | share of 77.6 ms | what fixes it |
|---|---:|---:|---|
| exposed expert fetch | 33.5 ms | 43 % | residency (the 262k/EP=4 plan); the link is saturated, so only fewer bytes or more cards |
| routed-expert GEMV | ~17.8 ms | 23 % | **17.5 % of roofline** — the kernel, not the data (tensor cores or a roofline read) |
| router + shared expert (f32) | ~9.5 ms | 12 % | **14.7 % of roofline** — worst family in the engine |
| dense (FP8 now) | ~6.8 ms | 9 % | already ≈ its byte floor |
| everything else | ~10 ms | 13 % | PLE, silu, hyper, indexer, lm_head |

Note the shape of that: **dense — the thing FP8 fixed — is now 9 % of the time**, and the two terms above it are a saturated link and two kernels running at
a fifth of what the memory system can deliver.

## What that means for the order of work
1. **FP8 dense: feature-gated, ceiling-raising, keep it.** Not a default flip on quality grounds — on the grounds that it is the difference between a
   reachable bar and an unreachable one.
2. **The 43 % fetch term needs residency, not a faster kernel.** At 262,144 with the expert set resident on four cards, this term goes to zero; the
   coupling is why "make it fast, then make it big" eventually inverts — the big configuration is what makes decode fast.
3. **The two low-efficiency kernels are the only 8.9× that is ours to fix on one card.** A roofline expert GEMV and a roofline router/shared path would take
   27 ms to ~7 ms, i.e. 77.6 → ~57 ms (−27 %) with no new memory and no quality trade.
4. **MTP is the multiplier past the byte floor** — it is what turns 114 into 150+ once the per-token bytes are as small as they can get.

## Caveat on the arithmetic
Everything above is arithmetic from **measured** bandwidth and **measured** bytes. This campaign has had four arithmetic errors (a stale binary read as a
code defect, an aggregate count over a per-rank denominator, an infinity norm compared with an RMS, and a round-trip bar a correct block cannot meet), so
the ceiling figures should be read as **bounds with their inputs stated**, and re-derived if the byte model changes — not as predictions of what the engine
will do.
