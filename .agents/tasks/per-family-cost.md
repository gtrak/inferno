# The per-family cost table: our compute split into the peer engine's families

Lane, 2026-12-11, `main` at `6f852aa` + this lane's wiring commit, four-card layer split (rank→device
`0,2,3,1`), rank→device via `CUDA_VISIBLE_DEVICES=0,2,3,1`, chunk 16,384, context 262,144, walk 4,096,
past 49,152, 6 samples + 12 warm-up, one process under `tools/gpu-lock.sh`, `buff/cache` 61.0 GB →
61.4 GB (it survived), load 1.21 at the arm's start and 1.73 after, no build during the run.

**The headline, in one sentence: our largest family is QSA attention at 7,551 ms across the four ranks
(29 % of the 25,724 ms of compute this chunk costs, 1,888 ms per rank, and 52 % of an indexed layer),
which is 7.3x the peer engine's 260 ms for the same 12-layer chunk — the attention kernel, not the
indexer and not the projections, is where we lose the prefill.**

**Why this file exists.** Every stage-split and kernel decision after `per-layer-cost.md` was aimed at a
3,009 ms `attention` lump per rank. The lump is now six numbers, and the peer engine's (basalt's) own
table is printed beside them so the gap is a per-family ratio instead of a total.

## 1. The arm

```bash
tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0,2,3,1 INFERNO_CHUNK_TOKENS=16384 \
    INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 INFERNO_SHARD_LOAD=1 \
    INFERNO_MICRO_BATCH=4096 INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 \
    INFERNO_LAYER_COST_SKIP=20 \
    timeout 5400 target/release/perfbench --scenario forward --dense-mode layer-split \
      --context 262144 --past-tokens 49152 --samples 6 --warmup 12 --ids "$(cat .agents/perf/ids-16384.txt)"
```

`forward: median 19,678.622 ms` (p10 19,668.818 / p90 19,687.358) = **832 t/s**, against the recorded
control **19,685 ms** — **−0.03 %**, inside the ±1 % window, so the arm is valid and the instrument does
not perturb the wall it measures. (`INFERNO_LAYER_COST_SKIP=20` puts the recorded forward on the timed
16,384-token chunk; the arm's prefix walks 8,192-token slices and a skip of 0 records one of those,
which is how the first attempt produced a table of the wrong shape.)

**Coverage, per rank, from the instrument's own line**: `launches=issued` on all four ranks — 9,238 /
10,980 / 12,118 / 11,114 launches, **0 dropped, 0 untimed**. So this is not a stride sample: every
launch of that forward is in the table.

## 2. The table

Per family, milliseconds per rank and that rank's share of its own device time; the last two columns are
the four ranks summed (the whole model's compute for one 16,384-token chunk) and the per-token cost per
rank. Basalt's column is its own pp16k per-chunk table, per 12-layer stage.

| family | rank 0 | rank 1 | rank 2 | rank 3 | sum (48 L) | µs/token/rank | basalt (12 L/chunk) | our/basalt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **QSA attention** | **1,620.0** (25.0 %) | **2,154.6** (32.7 %) | **2,224.4** (33.0 %) | **1,552.2** (26.2 %) | **7,551.2** | 115.2 | **260** | **7.3x** |
| GDN | 1,139.7 (17.6 %) | 1,134.8 (17.2 %) | 1,128.3 (16.7 %) | 1,086.3 (18.4 %) | 4,489.1 | 68.5 | 417 | 2.7x |
| routed experts | 811.4 (12.5 %) | 974.1 (14.8 %) | 1,085.9 (16.1 %) | 993.7 (16.8 %) | 3,865.1 | 59.0 | 430 walk + 221 GEMM = 651 | 1.5x |
| indexer | 904.0 (14.0 %) | 899.4 (13.7 %) | 897.0 (13.3 %) | 863.3 (14.6 %) | 3,563.6 | 54.4 | 297 | 3.0x |
| hyper read | 834.1 (12.9 %) | 830.7 (12.6 %) | 826.6 (12.3 %) | 829.9 (14.0 %) | 3,321.3 | 50.7 | 166 | 5.0x |
| QSA projections | 316.2 (4.9 %) | 315.1 (4.8 %) | 313.0 (4.6 %) | 303.6 (5.1 %) | 1,247.9 | 19.0 | 111 | 2.8x |
| PLE | 579.0 (8.9 %) | — | — | — | 579.0 | 8.8 | — (no row) | — |
| hyper write | 101.8 (1.6 %) | 101.8 (1.5 %) | 101.6 (1.5 %) | 101.4 (1.7 %) | 406.5 | 6.2 | 116 | **0.9x** |
| shared expert | 92.4 (1.4 %) | 93.2 (1.4 %) | 94.1 (1.4 %) | 93.7 (1.6 %) | 373.5 | 5.7 | 47 | 2.0x |
| router | 76.9 (1.2 %) | 76.6 (1.2 %) | 76.4 (1.1 %) | 74.1 (1.3 %) | 304.1 | 4.6 | 12 | 6.3x |
| other | 0.0 | 0.0 | 0.0 | 19.6 (0.3 %) | 19.6 | 0.3 | — | — |
| inputs (embed) | 2.8 (0.0 %) | 0.0 | 0.0 | 0.0 | 2.8 | 0.0 | 96 (embed **+ hand-off**) | n/a, see §4 |
| **device total** | **6,478.2** | **6,580.4** | **6,747.3** | **5,917.8** | **25,723.7** | **392.5** | **1,951 stated (2,173 in rows)** | **3.3x** |

**What each family is, as a bucket** (set at the seam the phase begins in `exec.zig`, so the same kernel
can serve two families and be attributed to the right one):

| family | seam | the kernels it holds |
|---|---|---|
| `inputs` | `loadEmbedding*`, outside the walk | `moe_convert_f32_rows` (the embedding gather — our hand-off is a P2P copy, not a launch) |
| `ple` | `runPle` | `ple_norm_conv`, `ple_cast_rows`, `ple_project_bf16_tiled`, `ple_conv_apply`, `ple_gate` |
| `hyper_read` | `hyperMix`, and the final mixer | `ew_hyper_mma_bf16` |
| `hyper_write` | `inject` | `model_inject` |
| `gdn` | `gdnBlock` | `gemv_q8_rows_mma_staged` (the four input projections), `gdn_prefill`, `gdn_conv`, `model_gdn_prepare`, `model_gdn_decay`, `gdn_gate_norm` |
| `qsa_projections` | `attentionBlock` entry and `attentionOutputLoaded` | `gemv_q8_rows_mma_staged_f32x` (q/k/v), `ew_rmsnorm_*`, `rope_apply_rotary`, `gemv_q8_quantize_rows_f32` (out proj) |
| `indexer` | before `self.indexer` | `indexer_project_tiled`, `indexer_block_scores`, `indexer_select`, `indexer_group_topk`, `indexer_expand`, `indexer_pool_blocks` |
| `qsa_attention` | before `self.attend` | `attn_prefill_mma`, `attn_prefill`, `model_gather_bf16` |
| `router` | `loadedRouter` / `moeBlock` | `moe_dense_f32_gemm`, `moe_router_topk` |
| `shared_expert` | `loadedSharedExpert` | `gemv_q8_rows_mma_staged_f32x`, `moe_silu_mul` |
| `routed_experts` | `moeRoutedSlab` / `combineLoaded` | `moe_grouped_dequant_hmma_pair`, `moe_quantize_gathered`, `moe_gather_f32`, `moe_combine` |
| `other` | the head (`forwardHead`), and anything no seam claimed | `gemv_*` for `lm_head`, `ew_argmax` |

The name mapping above was printed by the same instrument on a 4,096-token control arm
(`/tmp/fam-sanity-4k.log`), where every family's dominant kernel was listed; on this arm the per-layer
line prints the twelve columns anchored on the phase seam, which is the attribution that matters, and
`other` is 0.3 % of one rank — i.e. **no seam is missing**.

## 3. The two kinds of layer, which is where the lump actually lived

| | 36 linear layers | 12 indexed layers |
|---|---:|---:|
| compute, all four ranks | 11,239 ms (44 %) | **14,432 ms (56 %)** |
| per layer (mean) | 312 ms | **1,203 ms** |
| GDN | 4,489 (40 % of the kind) | — |
| routed experts | 2,890 (26 %) | 975 (7 %) |
| hyper read | 2,469 (22 %) | 823 (6 %) |
| **QSA attention** | — | **7,551 (52 %)** |
| indexer | — | 3,564 (25 %) |
| QSA projections | — | 1,248 (9 %) |
| hyper write | 305 | 101 |
| shared expert | 280 | 94 |
| router | 228 | 76 |
| PLE | 579 (layer 1 only) | — |

**A linear layer is 312 ms and an indexed one is 1,203 ms — 3.9x — and the whole difference is three
families on the indexed side.** This is the number `per-layer-cost.md` could only see as "`attn`
1,140 ms on an indexed layer, 0.2 ms on a linear one".

**QSA attention varies 2x across twelve identically shaped layers**, and nothing else does:

| layer | rank | qsa_proj | indexer | qsa_attn |
|---:|---:|---:|---:|---:|
| 3 | 0 | 105 | 301 | 611 |
| 7 | 0 | 105 | 301 | 531 |
| 11 | 0 | 105 | 301 | 477 |
| 15 | 1 | 105 | 300 | 736 |
| 19 | 1 | 105 | 300 | 851 |
| 23 | 1 | 105 | 300 | 568 |
| 27 | 2 | 104 | 299 | **916** |
| 31 | 2 | 104 | 299 | 633 |
| 35 | 2 | 104 | 299 | 675 |
| 39 | 3 | 101 | 287 | 463 |
| 43 | 3 | 101 | 288 | 479 |
| 47 | 3 | 101 | 288 | 610 |

Projections and indexer are flat to ±5 %; **the attention kernel alone swings 463-916 ms** at the same
shape and the same context, so its cost is set by *what the selection selected* (the union size the
gather then reads), not by the layer, and not by anything a kernel-tile change would touch. That is the
single most actionable line in this file.

## 4. Reconciliation: device time is 30 % of the wall, and the wait is not the compute

The family sum is **compute**: it excludes everything the host waits for. Closing it against the same
forward's layer laps says where the rest is.

| rank | layer lap (moe+attn+rest) | device (this table) | tier exposed | fetches | GB | lap − device |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 6,569 | 6,478 | 0 | 0 | 0.0 | **91** |
| 1 | 8,554 | 6,580 | 858 | 5,916 | 16.4 | 1,974 |
| 2 | 13,079 | 6,747 | **3,048** | 18,171 | 50.2 | **6,332** |
| 3 (wall) | 10,123 | 5,918 | 1,830 | 12,752 | 35.3 | 4,205 |

Three things follow, and the first is a correction to how the split is being judged:

1. **Compute is already nearly balanced across the four ranks: 5,918-6,747 ms, a 14 % spread.** The
   stage imbalance that `per-layer-cost.md` attributed to "the indexed layers are where they are" is a
   **wait** imbalance: rank 0 waits 91 ms and rank 2 waits 6,332 ms (3,048 of it exposed fetch, the rest
   the assembler and the route readback on the host). A split that moves layers cannot fix a wait that
   is a property of the pool.
2. **The wall is 19,679 ms against 5,918 ms of compute on the wall rank — 30 %.** The other 70 % is
   exposed fetch, host assembly, the route readback and the 9,556 ms of hop on the wall rank, none of
   which a kernel change touches. That is the same conclusion `CAMPAIGN-basalt.md` reached from the
   other direction.
3. **The four ranks' compute summed is 25,724 ms = 1,570 µs/token of the chunk's 1,201 µs/token wall.**
   So compute *overlapped four ways* is not the wall; it is 1.3x the wall. Any family cut by half buys
   less than its absolute number suggests until the wait is fixed — which is what the arena and walk
   work (task 2) is for.

**On `inputs` and basalt's 96 ms**: theirs is "embed **+ hand-off**" and our hand-off is a P2P copy of
the 640 MiB hyper residual, which is a copy engine transfer and not a kernel launch — it appears in the
footer as `hop_ms` (2,274 / 3,752 / 4,080 / 9,556 ms per rank), not here. The two rows are therefore not
comparable, and ours is *not* the better number: our hand-off is an order of magnitude larger than
theirs and it is the wall rank's dominant term. Any table that compares our 2.8 ms with their 96 ms
would be wrong.

## 5. Caveats, stated because they bound what the columns mean

- **The event pair is device work.** Each launch carries a start and an end event, so a family of many
  tiny launches reads high by up to ~1-2 µs per launch. Launch counts are printed with the table
  (`launches=` per rank); the wall control (−0.03 %) says the total inflation is under this harness's
  resolution at 6 samples.
- **One forward per rank is recorded**, the 21st (a timed sample), after `INFERNO_LAYER_COST_SKIP=20`.
  The family columns are printed only on that forward (`Table.attributable()`); every other forward
  prints the laps alone, so a family is never printed beside another forward's laps.
- **`INFERNO_LAYER_FAMILY=1` is its own switch**, off by default, so `INFERNO_LAYER_COST=1` alone stays
  the control `per-layer-cost.md` was measured on.
- **Basalt's rows sum to 2,173 ms against its stated 1,951 ms compute.** The 3.3x in the total row uses
  the stated figure; the per-family ratios use the rows. Neither is a like-for-like gate — their
  `inputs` includes the hand-off and their "routed walk" includes expert fetch, ours does not (see §4).
- **Rank→device is `0,2,3,1`** as briefed, so rank 3 (the wall rank) is on physical device 1.

## 6. What this licenses

1. **`attn_prefill_mma` is the single target on the board** — 7,551 ms of 25,724 (29 %), 7.3x basalt,
   and 2x spread across layers means the selection drives it. Before any tiling work: measure the union
   size per layer against `qsa_attn_ms` on the same forward. If the 2x tracks the union, the lever is
   the gather and the budget cap; if it does not, it is the MMA tile.
2. **GDN at 2.7x and indexer at 3.0x are the next two**, together 8,053 ms (31 %). Both are flat across
   layers, so both are clean kernel-efficiency targets with no selection dependence.
3. **Routed experts at 1.5x is our closest family** — the tile work already took it most of the way —
   and `hyper write` at 0.9x is already *better* than the peer engine's.
4. **Nothing in this table should move the split.** Compute is balanced to 14 %; the 6,332 ms of wait on
   rank 2 is the imbalance, and it is the arena's and the assembler's number, not a partition's.
