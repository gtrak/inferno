# NIGHT PLAN — 2026-12-17: close the gap to basalt's steady, kill the long-context decay, start decode (MTP)

State at 02:00 (2026-12-17), shipped defaults, digest `0fbd2d6b82aea526`:

| | ours | basalt | ratio |
|---|---:|---:|---:|
| 16k warm wall (`q-final`, 6+12, load 1.74) | **3,625.008 ms = 4,520 t/s** | 3,934 avg | **1.149×** |
| ... steady | | 3,437 ms = 4,767 | 0.948× (gap −188 ms) |
| ... tail | | 2,979 ms = 5,500 | 0.822× |
| KLD T=66, 100 chunks | **0.05482** (0.00086 inside bar) | 0.05568 | — |
| decode layer-split 4k | **32.46 ms/token = 30.81 t/s** | 102–192 raw / 250–500 spec | 0.16–0.30× |
| 232k curve avg | 3,123 t/s @ `159b406` (pre-tonight) | 3,882 avg / 4,767 steady / 5,500 tail | 0.80× |

Defaults now: walk 2,048, split 13/13/10/12, **hop depth 2** + 8 MiB mapping reserve, hyper fused
read + ldmatrix (default), hyper two-term on layers 0–5, GDN `blocked` solve, GDN `gdn_split_pair`
packed split, MoE pair copy-form + `tile_n=32`, MoE down two-regime (register copy ≥72 blocks), QSA
`q_proj` headgroup 4, decode Q8 k/v pair + event edges.

Structural facts: `wall = Σ/8 + 7/8·max` is now the whole wall (residual ≈ 0 at depth 2);
per-rank compute **2,609.6 / 2,683.6 (rank 1 = max, layers 13–25) / 2,302.1 / 2,541.3** — a cut on
rank 1's band pays ≈1:1, any other rank 1/8 until it becomes max.

Dead / do not reopen: GDN fold-free (KLD +0.00895; no buyback exists — quality-budget note),
`blocked_col` default (T=66 +0.00085), split moves (`13,25,36` balloons rank 2 via layer 25),
combine/gather/quantize crumbs, two-term hyper kernel (rank 0 → 1/8 leverage), DQ8 comparisons
other than served pack.

## A. Close the 188 ms gap to 3,437 ms (prefill kernels, rule 44 swings)

Priced list, largest first (from the ablation tables in `.agents/tasks/*-2026-12-16.md`):

| # | term | size | leverage | arm |
|---|---|---:|---|---|
| A1 | **GDN scan stage D** (`gdn_prefill_mma`, stage D 5.492 ms = 26.8 % of the 20.456 ms launch; ffma/ldm) | ~−18 ms if 1.06× | rank 1 has ~9–10 GDN layers | fuse query·state + key·state products to share the state B splits — byte-identical, 32 acc regs, ptxas-gate 128 regs (lane's static count ≈1.06×) |
| A2 | **GDN hi/lo split arithmetic** (hi-only or cheaper: split is 36 % of the scan's remaining instruction stream) | 1.5–1.7× on the split | | **KLD arm** — margin 0.00086 at T=66, 4-chunk probe then 100-chunk T=512 vs 0.05425; needs the lane's KLD number before wiring |
| A3 | **MoE pair +13.6 % from the down stage's f32 product write** (interleaved bench: 142.0 → 161.3 µs at rank 1's shape; scales with product bytes 0.8→17.9 MB) | pair 1,640 Σ4 → −13 % ≈ −213 Σ4 ≈ −45 ms wall | pair is on every rank; rank 1 share large | streaming-store hint (`__stcs` / `wt`) on the down epilogue — byte-identical candidate; plus the engine `tn32` trace (per-launch totals, route tile histogram) the note §5 asks for |
| A4 | hyper read residual (after fused + ldmatrix: MIO / `hm_pair` 19.1 % of stall samples — conflicts already 0; 2 blk/SM is rule 37's ceiling) | unquantified | | ncu the layout/ldmatrix block for the next term; do not touch the two-term block (rank 0, 1/8) |
| A5 | split re-price after any kernel change above (rank 2 2,302 vs rank 1 2,684) | — | — | 4-min arm; only contiguous boundary moves, check the heavy-layer trap at 25/26 |

Gates for every A arm: digest `0fbd2d6b82aea526` (byte-identical) or KLD arm at T=512 (4-chunk,
then 100 chunks vs control 0.05425; any arithmetic change owes a T=66 100-chunk confirm, bar
0.05568); `tools/lane-gate.sh` in the slot; wall arm `tools/longwall.sh` on a settled box
(<1.0 load); quote median + p10/p90.

## B. Remove the large-prompt slowdown (232k curve)

**B0 — re-measure first.** The curve has not been run since tonight's −12 % wall (and hop depth 2
+ 8 MiB reserve + split default):

```
INFERNO_CHUNK_TOKENS=16384 INFERNO_EVICT_POLICY=mass INFERNO_SHARD_LOAD=1 \
  INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 \
  tools/gpu-lock.sh timeout 3600 target/release/perfbench --scenario curve \
    --dense-mode layer-split --context 262144 --prompt-tokens 232448 --warmup 1 --samples 6
```
last: 74,435.3 ms median = 3,123 t/s avg (peak 3,238 at 32k, decay −4.3 % 16k→229k, cold first
chunk 12,509 ms = 655 t/s); basalt 3,882 avg / 4,767 steady. `--warmup 0` voids; keep
`--warmup 1`. Curve chunk is 8,192 (4 slices at walk 2,048).

**B1 — the context-growing families** (from the 262k family table, `ad43352`, chunk 16,384 walk
4,096; re-derive at walk 2,048 with `INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1` on a 232k
context):

| family | 16k → 262k | ratio | lever |
|---|---|---:|---|
| **indexer** (block scores 29.3 → 213.3 ms) | 53 → 245 ms | **4.62×** (scores 7.3×) | the block-score gather/tile over the selected 2,048 of up to 65,536 blocks; we already beat basalt's indexer 0.33× at 16k — at 262k the scores are the scale term |
| **attention** | 212 → 425 ms | 2.01× | QSA over the history (the 2,048 selected keys) — `attn_prefill_rows` scales with context at fixed selection? the tile/ring |
| **row gather** | 26.7 → 69.5 ms | 2.60× | the gathered-index read path at long context |
| hyper | 222 → 272 | 1.22× | |
| MoE routed | 265 → 245 | **0.92×** (falls) | fine |
| dense/shared, GDN, PLE, norms | | 1.03–1.14× | flat |

**B2 — the two non-compute terms at long context**:
- **cold first chunk / pool shrink**: at 262k the pools are smaller (walk 2,048 at 16k: 3,473 /
  4,011 / 4,307 / 3,748; at 262k less) and the curve feeds fresh tokens → cold fetches. The 262k
  fetch sets the rate (`6.6–6.8 GB/s` at link; exposed 1,843 ms = 9.4 % of the old wall rank).
  Check after hop depth 2 whether the exposed fetch + hop wait at 229k is still a term (the rank
  lines print `hard`/`exposed`/`hop wait`).
- **hop wait at long context**: with depth 2 the per-rank hop waits (~230 / 405 / 1,116 / 1,226 ms
  at 16k) are gone at 16k; re-check the same lines at 232k (the pipeline balance changes if
  attention/indexer grow unevenly across ranks — each rank owns 3 QSA layers (3/7/11, 15/19/23,
  27/31/35, 39/43/47), so the growth is even).
- **if the decay is <2 %** after B0 — report that the slowdown is already gone and spend the night
  in A and C.

**B3 — order**: B0 (measure), then B1 indexer first (biggest context ratio and absolute at 262k;
we already have the tensor block-score arm — the long-context tile is the target), then attention
row path, then the fetch/hop terms.

## C. Decode — rough plan (start on MTP)

Baseline (layer-split, 4k plan, 16-id prompt): **32.463 ms/token = 30.81 t/s** (rank 3 28.74
ms/token; components: device-busy 94 %, indexed layer ~0.93 ms vs GDN 0.63 at equal bytes; the
4-rank serial chain 34.75 → 28.74 after qsplit; host relay 3.7 ms; `indexer_project` 35 GB/s).
Basalt: 102–192 raw, 250–500 with `--spec 8 --suffix-draft 8` (MTP at p≈0.86, k=3 → 3.1–3.2
tokens/round). Their advantage is **tokens-per-step**, not per-step latency.

**C1 — MTP wiring (the only lever of size).** Checkpoint has the MTP layer (2.70 GB; `mtp.*`:
`fc_embedding`, `fc_hidden`, `hyper_connection_mixer`, `layers.0`, Q2_0/q8 experts). Already
landed: greedy acceptance rule + expected-tokens function + property test
(`host/src/engine/speculate.rs`; assisted stream == unassisted id-for-id), design in
`.agents/tasks/decode-mtp-2026-12-16.md`. To build:
1. Load the MTP head on rank 3 (the tail stage that holds `lm_head`, the hidden state `h_t`).
2. A draft pass (k iterations of the MTP layer — its own layer ≈0.73 ms + lm_head GEMV ≈1.5 ms).
3. One verify forward of the k+1 draft ids through the target (one forward, k+1 rows — the
   layer-split pipeline at `tokens = k+1`), accept the longest matching prefix, roll back the KV
   to the accepted length via the existing `inferno_seq_snapshot` / restore ABI.
4. Per-step k policy (start k=3), round cost ≈ base step 28.7–32.5 ms + ~5.5 ms × k drafts.
5. **Gate: byte-identical tokens to the unassisted path on the same prompts/seed** (property test
   at engine level: N≥16 prompts × 64 tokens, §C1.5); digest unchanged for the unassisted path.
   Predicted: p=0.86, k=3 → 3.23 tokens/round → **~60–70 t/s** (2–2.3× over 30.81); then k-policy
   tuning toward ~90–110.
**C2 — per-step latency after MTP** (matters less once tokens/round is 3+): close the indexed
layer's 0.93 vs GDN 0.63 ms (indexer_project split-k, `gemv_q8_qsplit`-style merges), host relay
3.7 ms.
**C3 — decode-only deployment**: TP4 is landed and bit-identical (parked for decode; 1.65×
slower at prefill) — for a decode-only service TP4 divides per-layer latency 4× and composes with
speculation; keep it a boot-time mode choice (re-sharding costs ~4.5 s).
**C4 — long-context decode**: KV is bf16 (basalt's gate condition is int8 KV, and their paired
measurement int8-vs-fp16 KV is +0.0000 lossless) — an int8 KV option would halve KV bytes and
VRAM (relevant to decode at 232k: attention reads the history per token); a KLD arm candidate,
and a residency win (more expert slabs).

## D. Ground rules tonight

- One GPU user at a time (`tools/gpu-lock.sh`, blocking); a T=66 gate (100 chunks ≈ 40 min) and
  qualitygate runs use all four cards. Wall arms need a settled box (<1.0 load, no builds —
  rule 10). Voided arms (load_average.one moved > 0.5) are not results (rule 12).
- Lanes work in `.agents/worktrees/slot-N` (persistent; reset to HEAD; commit green steps there);
  worker model `opencode-go/deepseek-v4.1-flash:xhigh`.
- Any arithmetic change owes a KLD arm; margin at T=66 is 0.00086 (0.05482 vs 0.05568).
- Register: `tools/gate.sh --core-only`/`--rust-only` green apart from the known
  `host/tests/real_layers.rs:1373`; digest `0fbd2d6b82aea526`; ledger `.agents/tasks/NIGHT-LEDGER-2026-12-16.md`
  (append a new `.agents/tasks/NIGHT-LEDGER-2026-12-17.md`).
