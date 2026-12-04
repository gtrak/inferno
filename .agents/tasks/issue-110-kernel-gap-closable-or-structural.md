# I-110 — Is the gap closable by kernel work, or is theirs structurally better? (analysis, read-only)

## The question, exactly as the user put it
> "Can we optimize our kernels to get there, or is there something structurally better about theirs?"

## The measured decomposition this must answer against
| factor | value | source |
|---|---:|---|
| our non-kernel term | **1.68×** (28.8 ms of a 71.08 ms step; theirs is 0.68 ms) | `why-basalt-is-faster.md` §4.2–4.3 |
| kernel efficiency, same work | **2.23×** (42.27 ms ours vs 18.94 ms theirs for a one-token window) | §4.2, `pp4.md` §5 window model |
| their speculative decoding | **1.93×** (MTP `--spec 8`, T = 2.91) | §4.2 |
| product vs measured | 7.2× vs 6.9× | §4.3 |
| prefill, as % of NVFP4 peak | **ours 0.09 %**, theirs ~2.7 % | I-108 |

So the answer has **three parts, and only one is "kernels"**:
1. the **2.23×** kernel factor (and prefill's 0.09 % vs 2.7 %) — the user's actual question;
2. the **1.68×** non-kernel factor (our 28.8 ms of host/launch/fetch-exposure vs their 0.68 ms inside a captured graph);
3. **1.93×** speculation, which is not a kernel question at all.

## Method — per family, both sides, from source and measurement
For every family that matters — dense projections, expert gate/up/down (decode and prefill), attention (QSA), GDN, the head, hyper-connections, and the
elementwise/norm glue — build one row:

| column | what goes in it |
|---|---|
| our kernel | file + the launch shape (grid × block, warps, tokens per weight tile, MMA kind, vector width, shared-memory use) |
| our achieved | measured ms and **% of the relevant roofline** (HBM-bound: bytes/s; compute-bound: TFLOP/s), from our audits — say which audit and when |
| their kernel | file + the same shape fields, from `~/opt/basalt/git/include/...` |
| their achieved | their own instrument's numbers where `pp4.md` gives them (e.g. MoE expert reads 466 GB/s = 104 % of 448 peak; projections 344 GB/s = 77 %; hyper-connections 153 GB/s = 34 %) |
| delta | the ratio, and **what mechanism explains it** |
| class | **(A) shape/tiling — closable by kernel work**, **(B) dtype/format — a labelled trade**, **(C) dispatch/graph — structural**, **(D) algorithm — different maths** |
| effort | lane-days to close, with the first experiment named |

## The specific structural questions that must be answered, not waved at
1. **Their prefill dequantises to BF16/FP16 and calls cuBLAS** (`prefill/gemm.hpp:1-8`; `docs/precision/qwen38-flash-next.md:30,54`). We hand-write FP8/NVFP4
   GEMMs. At **our 448-token chunk** the GEMM is weight-dominated, so 4× the bytes for a mature GEMM might lose — but **we already have a BF16 arm**
   (`INFERNO_DENSE_FP8=0`, prefill 17.318 vs 17.668 ms/token) and it is *also* our own kernel, so nothing yet compares a BF16 **cuBLAS** path with ours. Say what the
   experiment would be and what it would prove, and whether our chunk would have to grow first (I-108 owns the chunk question).
2. **Their expert prefill is `mma kind::mxf4nvf4`, `kTileTokens = 64`, `kMaxExperts = 16`** (`prefill/moe_fp4.hpp:1-13`) — block-scaled FP4 tensor cores with 64
   tokens per weight tile. Ours runs the expert path at **2 % of FP32 FFMA peak** (stage 52). Is that a tiling defect (A), or does our NVFP4 slab layout forbid the
   64-token tile (B/C)? The layout is fixed by I-075 ("no repack, ever"), so if the answer is B/C, say so plainly and give the cost of the alternative.
3. **Their dispatch:** one `TokenGraph` for the whole token, host thread polls rings and writes doorbell flags with **no driver call in the loop**; their fallback is
   96 graph launches vs our 1,758. Is our 2.9 ms of launch issue closable by graphs alone (C, structural-but-cheap), and is our ~8.6 ms of "other host" closable
   without a device-side dispatch?
4. **Their expert service moves ≤ 64 MB/token with 0 exposed**; ours 268.2 MB with 17.9 ms exposed. I-109 (side stream + device-side hit list) claims 1.23–1.32×.
   Is that a kernel question, a dispatch question, or both?
5. **q8_1 activations** on their expert path (from `peer_experts.hpp:10-11`). We declined FP8 activations on quality grounds. Quantify what that decision costs us in
   bytes and in tensor-core throughput, so the trade is priced rather than assumed.

## Deliverable
`.agents/design/kernel-gap-closable-or-structural.md`:
- **A one-paragraph verdict** up front: how much of the 2.23× is closable kernel work, how much is a trade we refused, how much is structural dispatch — with the split as
  percentages and the arithmetic behind it.
- The **per-family table** above, complete.
- **A ranked plan of the top 5 experiments**, each with: what it tests, the expected gain, the cost, and the measurement that would falsify it.
- **An honest "what we cannot close"** section: the parts where their design wins for reasons we chose not to copy (residency, q8_1, BF16+cuBLAS prefill, MTP).

## Rules
Read-only; **no builds, no GPU, no `perfbench`, no test runs** — a lane is testing on the box and must not be disturbed by compilation. Grep/read only. `file:line`
citations for every claim about their code, and our audit/log name plus date for every claim about ours. **`NOT VERIFIED`** on anything inferred. **No number without a
source**, and every rate must state the scope of both sides (per rank vs aggregate, per token vs per window, resident vs per-token). Patch to `/tmp/laneCG-*.patch`;
do not commit.
