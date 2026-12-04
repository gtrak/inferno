# I-107 — Why is basalt architecturally faster? (analysis lane, read-only)

## Why
Measured gap on the same box:

| | ours | basalt (from `pp4.md` §1) | ratio |
|---|---:|---:|---:|
| decode | **71.08 ms/token = 14.08 tok/s** | **167.8 tok/s** (`--layer-split 8,20,34 --prefill 12288`) | 12× |
| prefill | **17.668 ms/token = 56.6 tok/s at a 448-token chunk** | **2354 t/s at a 12288-token chunk** | 42× |
| expert tier arm | — | decode **181.8 tok/s**, prefill 1611 t/s | 13× |

We are within a few percent on decode and off by ~2 orders on prefill. The user's target is 150 tok/s decode and 5000 tok/s prefill, so **the explanation of the
prefill gap is the most valuable output of this lane.**

## Ground truth to read (all under `~/opt/basalt`, read-only)
- **`pp4.md` (56 KB)** — their worklist/lab notebook, with `file:line` citations everywhere. Start here; §0 has the geometry and §1 the measured baselines.
- **`configs/{hy4-flash-nvfp4, qwen38-fn-fp4local.v2, qwen38-fn-nvfp4-dq8, qwen38-fn-qad.v1}`** — real launch configuration.
- **`basalt-server.log` (6.7 MB)** — production telemetry: chunk sizes, rates, expert/cache statistics.
- **`git/` (7.5 GB checkout)** — the engine source. `include/basalt/core/layout.hpp:27-59` is cited by `pp4.md` as the layout source of truth.
- **`bin/`** — the built binary; `strings`/`--help` for the feature surface.
- Known from `pp4.md` §0 already: 4× 5060 Ti, PCIe 4.0 ×4 (~7.2 GB/s nominal, ~6.2 effective), experts **64.8 GiB** (24,576 pairs, ~2.83 MB each), **dense 1.5 GiB**,
  gguf 55.6 GiB with the **PLE streamed from SSD**, a 12-layer stage owning 6,144 pairs ≈ 17.4 GB, hand-off row **50.0 KiB/token**.

## The questions, in order of how much they explain our gap
1. **How do they run a 12,288-token prefill chunk when our ceiling is 448?** This is a *memory arithmetic* question, not a tuning one: what is resident per rank, what
   is streamed (PLE from SSD, experts?), what is the forward scratch, and how does the scratch scale with chunk length. Ours is blocked three ways (forward scratch
   26.92 GiB/rank at 16,384; a Rust `vec![f32; chunk*vocab]` zeroed per call; 262k does not load) — say which of those their design does not have, and why.
2. **Pipeline split vs our replica.** Their stage owns 12 layers with **all 512 experts resident** (48.9 GiB total). We replicate all 48 layers on every card and
   *fetch* experts from host DRAM (95.9 % of our exposed fetch is wire time). What does the layer split cost them (the 50 KiB/token hand-off, stage serialisation,
   bubble) and what does it buy (no expert fetch, 12× fewer launches per rank)? Their own cut sweep says an even cut is 8 % worse than `8,20,34` — so the split is
   tuned, not accidental.
3. **Kernel shapes for prefill.** They run M = 12,288. We run M = 448 and stage 52 measured that **prefill re-reads every weight 448×** (`grid.y = 448`) with the
   expert half at **2 % of FP32 FFMA peak**. What are their GEMM/MoE tile sizes and grid shapes, and is the expert path a batched GEMM over the union of routed experts
   (which we do) or something else?
4. **Dense dtype.** Their dense is **1.5 GiB**; our FP8 dense is **3.5 GB** and our BF16 was 7.1 GB. What quantisation gives 1.5 GiB for this model's dense tensors,
   and what quality trade does it imply? (We closed our ceiling at FP8 weights / FP8 KV / native 4-bit experts, so this may be a trade we refused on purpose — say
   which, with the bits per parameter.)
5. **Host round trips and graphs.** Do they sync per layer, or keep a device-side loop? Grep the source for stream capture / `cuGraph` / per-layer synchronise. Our
   per-layer route readback is 24–30 ms/token of host-blocked time (overlapped, so not wall) and our step is 1,758 launches — how many do they issue per token?
6. **Expert fetch policy in "tier" mode.** 8.6 GiB of VRAM experts and *faster* decode (181.8) than the split (167.8) — that is the opposite of our experience. What
   is the tier's policy (hot set size, LRU, prefetch, double buffering, CPU-computed experts)? `pp4.md` and the source should say.
7. **QSA/indexer.** They have 36 GDN + 12 QSA layers at `qsa_interval 4`. Is their long-context attention sparse, and does it change the prefill cost at 205k?

## Deliverable
`.agents/design/why-basalt-is-faster.md`, and it must read like evidence, not a summary:
- **A ranked table of mechanisms**, each with: what they do, the evidence (`file:line`, log line, or config key — quoted), the estimated contribution to *each* of our two
  gaps, and **how we would test the claim on our engine in under a day**.
- **A 12288-vs-448 memory account** for their design, in bytes per rank, with the arithmetic shown.
- **A three-bucket split**: (a) adopt in a week, (b) a month of work, (c) a genuine trade we refused and should not copy.
- **`NOT VERIFIED`** on anything inferred rather than read — and no number without a source.

## Hard constraints
- **Read-only: no builds, no `cmake`, no running their server, no GPU use.** Another lane is measuring on this box right now; keep CPU light (grep/read, no
  compilation, no big file copies).
- `models/` is 147 GB — do not read weights; headers or filenames only if a question needs it.
- Do not modify anything under `~/opt/basalt`.
- Patch to `/tmp/laneCF-*.patch`; do not commit.
