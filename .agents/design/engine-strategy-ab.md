# Strategy — A) ship inferno, or B) treat inferno as the PoC and upstream small changes to basalt

**User direction (2026-12-04):** *"we can borrow broad-stroke ideas from basalt, like side-channel MoE cache updates etc, but I don't want to rewrite identical kernels
or infra if we can just use them directly or if something's better for our case. A) if our engine is better, I will use it. B) if basalt could get better with small
changes, I might consider treating our own engine as a proof of concept and upstream needed changes to basalt."*

## The rules this sets
1. **Broad-stroke ideas are fair game** — side-channel MoE cache updates, resident-set refresh rounds, device-side dispatch, graph capture. Ideas, not code.
2. **We do not rewrite what we could use.** If a kernel or a piece of infrastructure is off-the-shelf and provably optimal on our shape (see
   `off-the-shelf-policy.md`), using it beats re-implementing it, even if it makes our dependency list longer.
3. **We do not rewrite what does not need to exist.** If basalt already has it and a small change captures our advantage, that option is on the table.
4. **The decision between A and B is an evidence question**, per capability, not a loyalty question about either codebase.

## What we believe each side is better at — to be tested, not assumed

| capability | inferno | basalt | basis |
|---|---|---|---|
| reading the checkpoint's native NVFP4 blockscaled slab **in place, no repack** | **yes** — I-075/I-084, bit-identical, 132× the GEMV at M=448 | uses Q6_K dense + q8_1 activations, and **dequantises prefill to BF16 for cuBLAS** | our record; their `docs/precision/*` measured numbers |
| dense dtype economics | FP8 dense, 3.5 GB, w8a16 validated at the e4m3 bound | **1.5 GiB dense at 6.56 b/param** — smaller than ours | theirs is smaller; a trade we refused |
| dense **prefill** GEMM | 108 % of roofline on the tiled family (stage 53) | BF16 + cuBLAS, no hand-written GEMM | both good; different routes |
| **expert** prefill | **2 % of FP32 FFMA peak, chunk capped at 448** | 16k–64k chunks, expert blob streamed through a deep ring | our worst measured number (I-108) |
| execution scaffolding: graphs, device-side dispatch, one host thread polling rings | **no graphs; 1,758 launches; 28.8 ms non-kernel** | whole token in one graph, 0.68 ms host, **0 exposed** expert transfer | our largest structural deficit (§4.3) |
| expert placement | 4 contiguous 128-expert shards, 268.2 MB/token fetched | hotness-ranked homes across cards, ≤ 64 MB/token, periodic overlapped refresh | our I-107 revision |
| verification and correctness budget | **reference oracle, dtype-derived tolerances, bit-identity assertions, ABI pins generated from a comptime walk, gate tiers, guard bands that refuse** | not audited by us | our strongest asset, and the reason a bit-exact claim here means something |
| KV and long context | layer-sharded KV **designed** (I-042), 262,144 still ~1.03 GB short | 205k read measured at 3934 tok/s avg | theirs works today; ours does not yet |
| speculative decoding | **not built**; census says k=1 ceiling 1.27× without pruning, ~1.9× with a restricted draft vocab | `--spec 8`, T = 2.91, 59–85 % acceptance | theirs is in production |

**Read honestly: their engine wins on execution scaffolding and prefill throughput; ours wins on format fidelity, verification, and — potentially — on kernel
efficiency per byte of the shipped weights, which is unproven until the expert path is measured properly.**

## What "small change upstream" would have to mean
For B to be real, each candidate must pass four tests:
1. **Small**: a bounded patch to their engine, not a redesign of its data flow.
2. **Bounded risk to their guarantees**: their `pcie=0.0%`/bit-identical-rows claims must survive.
3. **Measured on our box**: a before/after with the same prompt, dtype and chunk, and the id hash.
4. **Ours to give**: we must own the patch and be able to explain it without their internals — a clean-room contribution of an *idea* with our own implementation.

Candidates that look like they could pass: **native NVFP4 in-place MMA** (if their slab layout can express it), **FP8 dense with our validated bounds**, **our
bit-identity test harness**, **layer-sharded KV for 262k**. Candidates that probably do not: replacing their graph/dispatch design, or their prefill dequant path.

## How A vs B gets decided
Per capability, in this order:
1. Measure **ours** on that capability, with the roofline and the audit (I-108 for expert prefill, I-109 for de-exposure).
2. If ours is at or near the roofline, **A wins that capability** — and the question becomes whether it can be adopted *here* without rewriting (off-the-shelf rule).
3. If theirs is materially better and our fix is a rewrite, ask the B question: **is the gap a small change to their engine?** If yes, B is on the table; if no, A stands
   with a named reason.
4. Whatever the answer, **the number and its scope go in the record.** "We are better" without a roofline is exactly the claim this project has learned not to trust.
