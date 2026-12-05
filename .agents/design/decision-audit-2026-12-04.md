# Decision audit — decisions that were right once and are now costing us

**User (2026-12-04):** *"Are there other decisions we have made that are too conservative and incremental?"* — then, on this list: *"that all sounds good, queue it up."*

The pattern in every item below is the same: **we kept the simple correct thing and deferred the design thing**, which is right for proving correctness and wrong for building a fast engine. Each entry says what it is, what it costs (measured), what to change it to, and what that unblocks.

---

## 1. Host-side per-layer dispatch, no CUDA graph — **CORRECTED BY MEASUREMENT (stage 86): worth ~0.83 ms, not 28.8 ms**
> **The original claim was wrong.** A route audit shows the 48 per-layer waits end **before** the device finishes that layer in **47 of 48** cases — **the host is already ahead by
> ~1.2 ms/layer, and the step is paced by the device.** The 28.8 ms "not kernels" is overlapped host time, not removable wall. With the graph driver surface built, a per-token capture
> measures **capture+instantiate 1.45 ms** against **replay 3.4 µs**, so a per-token graph is worth **~0.83 ms**; the full 2.8 ms needs **parameter-invariant kernels** so one capture
> replays across tokens. And copy nodes cost **2.18–2.65 ms at every launch**, so the tier's fetch must stay outside any graph.
>
> **What this leaves:** the step is device-bound, so the real levers are the **fetch's 18.4 ms exposed** and the **42.27 ms of kernels** — R3/I-109 and the kernel families, in that order.

### Original entry (kept for the record)
- **Cost:** the step is `42.27 kernels + 17.3 fetch exposed + 2.9 launch + ~8.6 other host` = 71.08 ms; **28.8 ms is not kernels**. Every kernel win fails to reach the wall: I-096 removed 12.7 ms of kernel time with the step flat; stage 78 removed 0.78 ms of hyper time and 0.61 ms reached the step.
- **Change to:** device-side dispatch (route + hit list on the device) and **one captured graph per token**. Numerics-neutral.
- **Unblocks:** every kernel investment on the board, plus the graph lever priced at 3.85 ms.

## 2. Replica placement + fetch-on-demand tier — **95.9 % of exposed fetch is wire time**
- **Cost:** 268.2 MB/token per rank over a saturated ×4 link; EP measured better *only* because its working set stayed resident (116.3 vs 142.1 ms).
- **Change to:** **placement as the primary design axis** — hotness-ranked homes, resident per mode — with the hot/cold pool as fallback rather than foundation.
- **Unblocks:** the 17.3 ms exposed fetch, and makes EP's 73 % exposure cut actually cashed.

## 3. "No repack, ever" as an absolute (I-075) — **blocks the block-scaled MMA**
- **Cost:** blocks off-the-shelf/CUTLASS block-scaled kernels; I-110 priced a scale-plane repack at **6.25 % of blob bytes ≈ 1.1 ms of the 17.3 ms exposed fetch**.
- **Change to:** **no repack in the hot path**; a **one-time load-time repack is allowed** when it buys tensor cores, with the cost measured and stated.
- **Unblocks:** the 86× expert-prefill family win (I-112) via a mature MMA rather than a hand-written one.

## 4. Bit-exactness as the default acceptance contract
- **Cost:** it blocks optimisation by construction — I-112 had to state "bit-identity is not available across a different accumulation order", which is exactly what tilings and MMA rewrites change.
- **Change to:** default contract = **ids + KL at 2,048 + a dtype-derived tolerance with its reason**; bit-identity reserved for changes where the arithmetic order is genuinely unchanged.
- **Unblocks:** tiling, MMA rewrites, arena restructuring.

## 5. Five deployment modes instead of one parameterised placement
- **Cost:** `replica`, `tensor_parallel`, `.slot`, `.expert`, `expert_parallel`, each with its own combine shape and scratch term — which is why the workspace is a hand-maintained sum, and why EP's chunk collapsed 448 → 59 for **one** buffer.
- **Change to:** **one placement model with an experts-per-rank parameter**; the arena **derived** from it. Modes become configuration, not code paths.
- **Unblocks:** the arena rebuild (I-113), and removing the per-token scratch dependency on deployment mode.

## 6. Long context deferred behind a single-rank KV layout — **262,144 does not load**
- **Cost:** ~1.03 GB short for months; a real competitor reads 232k at 3,882 tok/s.
- **Change to:** **layer-sharded KV as the layout**, not as a patch (I-042).
- **Unblocks:** "make it big", and any measurement at full context.

## 7. Conversion-as-a-whitelist (convert-then-store)
- **Cost:** an adapter bolted onto a BF16-first layout — a new dtype (HC8) needs a **third extent mode** through the carve, the Rust pipeline and the ABI.
- **Change to:** **a device-native weight layout that is the layout**, with conversion as its initialiser.
- **Unblocks:** cheap dtype experiments, and HC8/q8_1 as *options* rather than plumbing projects.

---

## What is **not** loosened, and why
- **Measurement hygiene** — one lane at a time, voided-run discipline, id hashes, both-sides scope. Every wrong number this session came from breaking this and none from being careful with it.
- **The reference oracle (`core/src/ref/`) and guard bands** — the oracle is our only external truth; read-before-write is what makes a phase-aliased arena **provable** rather than hopeful.
- **Tolerance discipline** — dtype-derived, with a stated reason, never blanket.

## Redesign roadmap — order, with dependencies
| rung | what | why first | depends on |
|---|---|---|---|
| **R1** | **arena by phase and lifetime; chunk derived from free VRAM at load** (I-113, lane CK) | it is the prefill lever (tier stream amortisation) and it deletes the frozen budget | — |
| **R2** | **device-side dispatch + one graph** (new) | 28.8 ms of 71, and it gates every kernel win | R1's arena is where the dispatch state lives; can start in parallel on the route path |
| **R3** | **placement: hotness-ranked, resident per mode** | the remaining exposed fetch, and EP's win becomes cashable | R2's device-side hit list |
| **R4** | **one placement model, experts-per-rank parameter** | removes the mode×scratch matrix | R1, R3 |
| **R5** | **layer-sharded KV** | 262,144 | R1 (arena) |
| **R6** | **device-native weight layout + one-time repack allowed** (policy change for #3) | the block-scaled MMA and off-the-shelf adoption | R4 |

**The contract change (#4) is not a rung — it is a rule change that applies from now on**: new work defaults to ids + KL + dtype-derived tolerance, and bit-identity is claimed only where it is genuinely available.
