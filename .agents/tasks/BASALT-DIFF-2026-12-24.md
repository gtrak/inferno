# What basalt does differently — read from its source and docs (2026-12-24)

Sources: `/home/gary/opt/basalt/git` (docs/design/batching.md, docs/precision/qwen38-flash-next.md,
docs/models/qwen38-flash-next.md, src/models/qwen4exp/*), and our own measured baseline
(`BASALT-MEASURED-2026-12-19.md`: served `Qwen3.8-FN-NVFP4-DQ8.basalt`, layer split 9,21,35, `--spec 8`).

## 0. Short answer

Basalt is not one trick faster; it is architected around the same physics we just measured:
- **a row window (2-8 rows) is the native decode unit**, not a 1-row special case with a verify branch;
- **fewer bytes at every tier, with quality priced honestly and spent** — their *default* pack is Q6_K
  dense (6.56 b/w) + hc8 hyper + int8 (q8_1) activations, and their own gate puts that default at
  KLD ~0.0621, while we hold 0.05568 and refuse every byte cut (we are at 0.05581 — ~0.006 *better*
  than what they ship);
- **dense GEMV on int8 tensor cores at batch 1** (Q6_K/Q8_0 blocks x q8_1 activations, exact int32 per
  32 block) — the shape our W20-MMATILE failed to make fast in our own format;
- **per-layer CUDA graphs + PDL + fused per-layer chains** (~225 launches/window vs our 1,071);
- **expert tiering that computes RAM experts on the CPU in place** (no PCIe slab copy) with ggml dot codes;
- **MTP drafter + suffix-repeat fill** in one window.

Note: our measured 16.6 ms / 104.5 / 102.7 / 161.05 was on their **DQ8** pack (Q8_0 dense + hc8 hyper).
Their default **DQ6_K** pack is measured in their docs 7.8 % (prose) / 5.6 % (conversation) faster still.

## 1. Precision — where basalt spends quality (docs/precision/qwen38-flash-next.md)

| stage | basalt default (NVFP4-DQ6_K) | ours today |
|---|---|---|
| routed experts | NVFP4 E2M1 + UE4M3 scales, 4.5 b/w; q8_1 activations; fp32 tails | NVFP4, similar |
| dense (attention, GDN qkv/z/out, QSA) | **Q6_K** (6.56 b/w) in the default pack; Q8_0 in DQ8; **int8 tensor-core dot** with q8_1 acts, exact int32 per 32 block | **FP8 E4M3** (~8 b/w) / q8, FFMA rows kernels |
| hyper-connections | **hc8**: int8 codes + one fp16 scale per 32 (lossless in their table, dKLD -0.0002) | bf16 by default (hc8 ported, OFF — acceptance regression) |
| activations | **int8 (q8_1) into every quantized matmul** (lossless in their table) | fp8/bf16 |
| KV cache | fp16 default; **int8 lossless** (dKLD +0.0000) | fp16/bf16 |
| router / GDN a,b / indexer / PLE | BF16 stored, fp32 sums | similar |
| head | Q8_0 | ... |

Their quality table:
- "All roundings off at once ... KLD 0.05308 against **0.06213 default**" -> their shipped default sits at
  ~0.0621 in their 100-chunk T=3 gate; Q6_K dense alone is "-0.0072 vs BF16" on their scale, a measured cost
  they take for +7.8 % speed (DQ8 with Q8_0 dense is 7.8 % slower prose, 3 % slower struct).
- int8 hc copy, int8 activations into GDN/QSA/shared/W4A8 experts, int8 KV, fp16 indexer keys: all
  listed lossless (CI contains 0).

Implication for us: our 0.05568 bar is *not* basalt's default bar. Our default 0.05581 is ~0.006 better
than their shipped default (~0.0621). That single calibration decision is the "path dependence": we have
been rejecting every byte-saving arm (hc8, dense 6-bit, int8 activations/kv) against a bar their default
does not meet. Spending 0.006 KLD the way they do buys: dense ~3.55 -> ~2.7 GB (-0.85 GB = -1.9 ms),
hc8 hyper -298 MB (-0.6 ms), plus int8 activations (speed, no bytes) and int8 KV (memory).

## 2. The decode architecture

1. **Window-native (docs/design/batching.md)**: "Every model already runs windows of 2 to 8 rows for
   speculative verify: the anchor and its drafts go through the weights in one pass... A batch is the same
   window with rows from several conversations." Rows are tagged segments; per-row positions staged on
   device; attention reads each row's conversation KV; recurrence/conv reads per-segment rings; the same
   kernels serve verify (1 conversation) and batching (N conversations). Our verify is a separate rows
   path (FFMA rows kernels, counted route syncs, per-layer route readbacks) with its own costs — the
   ~10-14 ms host gap W21-VERIFYGAP is chasing.
2. **Per-layer CUDA graphs + PDL** (`decode/session.cpp`: `gr.execs[l]`, `gr.posts[l]` per layer; captured
   source pointers staged per token; `griddepcontrol.launch_dependents` PDL). Launch chain is tiny:
   ~225 launches/window vs our 1,071 (about 22 launches/layer ours, ~5 theirs).
3. **Fused per-layer chains** (`kernels/hc_fused.cu` 1.5k, `fused_gr.cu`, `verify_kernels.cu`,
   `mid_chain.cu`, `dec_moe.cuh` 1.7k, `dense_tc.cu`, `qsa_dec_attn.cu`): hyper block fused, GDN
   steps/norms fused (row-split forms), MoE decode fused, dense 1% tensor-core tile for Q6_K/Q8_0.
   (Our R1-R5 single-kernel edits each returned 0-0.1 ms; theirs is a per-layer design, not one kernel.)
4. **Dense on int8 tensor cores at batch 1** ("q8_1 activations, int8 tensor-core dot, exact int32 per 32
   block"): their `dense_tc.cu`/`native_mmvq.cu` work at decode width; ours (W20-MMATILE) was 0.36-0.79x for
   our fp8/q8 shapes — their format (Q6_K block, int8 activation) and grid/fusion are built for it.
5. **Expert tiers that don't copy** (docs/precision: "CPU experts quantize activations with ggml's
   `vec_dot_type` (Q8_K per 256...)" and our decode timing "CPU experts 0.25, VRAM hits 7.88, PCIe 0.00"):
   the RAM/SSD tier is computed **on the CPU in place** (ggml dot codes) instead of copied over PCIe into a
   VRAM fetch pool; adaptive tier swaps follow the conversation; 37 GiB resident budget puts most experts
   on card; prefill offloads 0.6 of streamed prompt experts to the CPU.
6. **Drafting**: MTP drafter in the window + `--suffix-draft` repeat fill (default 3; measured run 8),
   `--spec 8`, window = anchor + up to 7 drafts, output identical to plain decoding (tiers pinned).
7. **Mechanism auto-plan**: basalt prints per-window ms for expert tier / layer split / tensor parallel
   and picks (measured: expert tier 24.4, layer split 28.3, tensor parallel 22.8 "not built"); our engine
   hardcodes a layer split (14/12/10/12; served measurement used their 9/21/35 split with split-device 2,3,1).

## 3. What we can take, in order

1. **Re-price the quality bar to basalt's shipped default** and spend the ~0.006 headroom they spend:
   6-bit-class dense (their Q6_K equivalent; biggest single byte cut ~0.85 GB = ~1.9 ms), hc8 hyper default
   (fix the acceptance regression, not the quality), int8 activations, int8 KV. Each has basalt's own
   measured dKLD (mostly lossless). This attacks both raw (20.2 -> ~17.5-18) and the verify round (dense
   bytes read once per window).
2. **Window-native verify path** (W21-VERIFYGAP in flight): remove the route readback/rows-form overhead so
   verify costs like a window (their per-row marginal 2.8 vs ours 4.78).
3. **Fuse per-layer chains + graph** (started W21-FUSE arm 1: -48 launches, -0.06 ms): hyper block,
   MoE epilogues, GDN steps, then per-layer graph capture on the smaller chain (their 225 launches).
4. **Dense int8 tensor-core GEMV at rows 1..9 with their format/tiling** (revisit MMATILE with the Q6_K/q8_1
   recipe instead of our fp8 shapes).
5. **CPU-tier compute instead of PCIe slab copy** for the non-resident experts (long-context/cold-tier).
6. **Drafter**: MTP head for the window + suffix repeat fill — the combination that gets their T 7.78 struct.

## 4. Correction (operator, 2026-12-24): quantization is NOT the decode gap

We beat basalt on **prefill** (~2x: 3,934 avg / 4,767 steady t/s vs their 2,354 @12k / 1,611 @32k) through the
same dense/fp8 GEMM stack — so the weight formats and our GEMM math are not what loses decode (their own
prefill runs dense in fp16, so the Q6_K dense pack is a decode-only choice anyway).
Decode at 1-8 rows is bandwidth/latency-bound, and the gap is execution structure:
1. effective bandwidth on the same byte class: 372 GB/s (79 %) vs 335 GB/s (71 %) -> ~2.3 ms of the 3.6 ms
   raw gap = 1,071 launches of small kernels at 34-72 % roof vs their ~225 launches of fused per-layer
   chains + per-layer graphs + PDL; (the other ~1.3 ms is their hc8 hyper bytes, a decode-only format);
2. the verify path: their window is the same row-tagged kernels; ours has the rows form, counted route
   readbacks and ~10-14 ms host gap (W21-VERIFYGAP);
3. expert tier: they compute RAM-tier experts on the CPU in place (PCIe 0.00), we copy slabs to a VRAM pool;
4. drafter window: MTP head + suffix repeat fill at spec 8 vs our suffix-only ladder.
Priorities: finish VERIFYGAP; fuse per-layer chains then graph+PDL; MTP+suffix drafter; CPU-tier compute;
dense GEMV tiling (kernel efficiency, not precision) last.

## 5. Tier correction (operator, 2026-12-24)

`--resident-budget-gib 37` is the **DRAM** budget for the expert tier, not VRAM. At 37 GiB the measured served
placement is **46.2 GB VRAM / 12.8 GB RAM / 4.3 GB SSD** (1,664 experts on SSD, 93.3 GB read from SSD during
decode). Basalt fills VRAM with weights as far as it fits, puts a pinned-DRAM expert arena behind it, spills the
rest to SSD, and **computes the non-VRAM experts on the CPU in place** (ggml `vec_dot_type` codes) — hence their
decode timing shows PCIe 0.00 and CPU experts 0.25 against 7.88 ms of VRAM hits. ~27 % of the weights never cross PCIe.

Ours: VRAM ~14.7 of 16.5 GB/card = 0.65 GB arena + 480 hot slabs + ~4,600-slab fetch pool (~12.7 GB, ~71 % of the
rank's tier slabs); residual slabs are assembled from the checkpoint mapping (host page cache) and PCIe-copied
on demand — fixture decode logs 48 slabs / 0.13 GB per rank per forward (~0.5 GB/token over 4 ranks), largely
overlapped: fixture conv 20.2 ms vs short-warm 0-fetch 18.0 ms -> **~2 ms exposed**.

CPU tier vs copy+GPU: per 2.76 MB slab, CPU read+dot from DRAM avoids a 0.41 ms copy at 6.7 GB/s/card and runs
alongside the GPU; it loses once the fall-through is large (CPU RAM bandwidth + 24 shared cores). It is how
basalt handles the 27 % outside VRAM, not a blanket win. For us this is a ~2 ms target (grows with context/route
diversity) requiring a new CPU expert-compute path; cheaper first steps: raise the existing pool's residency
(>71 %) and measure whether PCIe contention also slows GPU kernels (tier/fetch ledger).
