# I-072 — prefill reads every weight 448 times: tile over tokens, read each weight once

## The measurement (stage 52, full unsampled device-event audit, one 448-token chunk, 9,722 ms)
| family | launches | s | % | bytes/chunk | GB/s | % of 427 |
|---|---:|---:|---:|---:|---:|---:|
| routed-expert NVFP4 GEMV | 28,533 | 3.460 | 35.4 | **594.5 GB** | 171.8 | 40.2 |
| dense bf16 projections | 180 | 3.321 | 34.0 | **1,574.9 GB** | 474.2 | 111.0 |
| attn_prefill | 5,376 | 1.129 | 11.6 | | | |
| ew_hyper_mix_bf16 | 97 | 1.022 | 10.5 | | | |
| gdn_prefill / PLE / silu | 10,207 | 0.695 | 7.1 | | | |
| 32 other families | 13,514 | 0.147 | 1.5 | | | |

**Both big families re-read every weight once per token** (`grid.y = 448`): dense moves **1,574.9 GB for 3.515 GB of distinct weights**
(448×), experts **594.5 GB for 25.9 GB of distinct slabs** (23×). Reading each weight once per chunk, at the roofline:
- dense 8.2 ms against **3,321 ms** = **−3.31 s**
- experts 61 ms against **3,460 ms** = **−3.40 s**
- **−6.7 s of a 9.72 s chunk = −69 % of prefill**, and it is pure redundancy, not a new algorithm.

## The mechanism
Swap the loop nest: today the token is the outer/grid dimension, so 448 blocks each stream the whole weight matrix from DRAM. Make the
**weight tile the grid dimension and the token the inner loop**, accumulating per-token partial sums in registers/shared memory. Each
weight element is then fetched once and used 448 times. This is a tiled GEMM, and for the expert path the rows are the selected
`moeRoutedStaged` rows already in place since stage 48.

## Bit-identity is achievable, and is the acceptance bar
Keep **k ascending per token**: loop k outer, tokens inner, one accumulator per token. Each token's dot product then sums in exactly the
order it does today, so results are **bit-identical** despite the reuse. That is the requirement, not a tolerance — the router is
discontinuous (stage 24) and a 1-ulp move would flip ids and make the whole measurement unattributable.

## Acceptance
1. **Bit-identical** prefill vs today's path: `real_pool_split` ids exact, prefill cold 3,617, and a new test asserting byte-identical
   logits for one chunk at both tile shapes. If exact identity proves impossible, say so before proceeding and report the divergence.
2. Bytes per chunk before/after (the causal metric, not the milliseconds), per family, with achieved GB/s and % of roofline.
3. Prefill 448-token chunk both ways, two runs per side (baseline **10,880.8 / 10,891.1 ms = 24.29 / 24.31 ms/token**), plus `J/token`.
4. Decode must not regress (baseline **93.8 ms** steady at horizon 32): the decode path keeps its row-batched kernels — do not collapse
   them into the tiled form.
5. Both gates, foreground.

## Do not
Do not change the arithmetic, only the traversal. Do not touch `attn_prefill`, `ew_hyper_mix_bf16` (1.129 s and 1.022 s are real work, not
redundancy). Do not merge with another change.
