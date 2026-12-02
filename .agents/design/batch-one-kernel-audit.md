# I-065 audit table — every token-gridded launch at ONE token (Qwen3.8-Flash-Next, 48 layers)

Instrument: `core/src/hw/kernel_audit.zig` (kept in the tree, `INFERNO_KERNEL_AUDIT=1`),
a device-event pair around every `kernel.Function.launch` while a forward is in flight;
`exec.Model.forward` dumps the first one-token forward and switches the recorder off.
Source data: one `perfbench --scenario decode --samples 6 --vram-cap-gib 15.9` run on
`gary-agents`, clocks sm 375-495 MHz / mem 405 MHz idle before the run, 4111 launches
recorded, 0 dropped. `ms` is the sum over the whole 48-layer step; `each` is per launch.
Event recording inflates absolute times slightly, so the RANK and the ratio to the
roofline are the numbers to trust, not the total.

Roofline: 427 GB/s (measured, THEORY.md). GPU execution in the step is ~85 ms of 186 ms.

| kernel | grid at 1 token | blocks | bytes/block | each | step ms | bytes/block/ms | verdict |
|---|---|---:|---:|---:|---:|---:|---|
| moe_dense_f32_gemm (shared gate 640 cols) | 10x1 | 10 | 327 KB | 177 us | 17.0 | 1.9 GB/s | **split — FIXED** |
| moe_dense_f32_gemm (router, 512 experts) | 8x1 | 8 | 327 KB | 153 us | 7.4 | 2.1 GB/s | **split — FIXED** |
| moe_dense_f32_gemm (shared down 2560 cols) | 40x1 | 40 | 82 KB | 78 us | 3.8 | 1.1 GB/s | **split — FIXED** |
| gemv_nvfp4_f32 (expert gate_up 640x2560) | 20x1 -> 80x1 | 20 -> 80 | 45 KB | 15.4 -> **15.4 us** | 14.7 -> 14.8 | 2.9 GB/s | **split done, +8 % only — see below** |
| gemv_nvfp4_f32 (expert down 2560x320) | 80x1 -> 320x1 | 80 -> 320 | 5.8 KB | 11.4 -> **12.5 us** | 5.5 -> 6.0 | 0.5 GB/s | split done, no change — see below |
| moe_router_topk | 1x1 | 1 | ~2 KB | 131 -> **7.8 us** | 6.3 -> 0.37 | - | **threaded selection — FIXED** |
| gemv_bf16 (in_proj_qkv, n=10240) | 320x1 | 320 | 164 KB | 117 us | 4.2 | 1.4 GB/s | fine for 320 blocks; 36 launches |
| ple_project_bf16 | 32x1 | 32 | - | 6.9 us | 4.0 | - | fine: 12 launches/layer, launch bound |
| moe_silu_mul | 3x1 | 3 | 1.3 KB | 7.1 us | 3.7 | - | launch-latency bound (11/layer) |
| gemv_bf16 (lm_head, n=248320) | 7760x1 | 7760 | 32 KB | 2700 us | 2.7 | 470 GB/s | **at/over roofline** |
| ew_hyper_down_bf16 (split, 320 rows) | 40x1 | 40 | 82 KB | 25.4 us | 2.5 | 3.2 GB/s | fine after I-063 (was 1 block) |
| ew_hyper_combine_bf16 | 1x1 | 1 | 100 KB | 23.9 us | 2.3 | 4.2 GB/s | one block; 3.45 ms with norm below |
| ew_hyper_up_bf16 (split, 10240 rows) | 1280x1 | 1280 | 82 KB | 19.9 us | 1.9 | 4.1 GB/s | fine after I-063 |
| ew_hyper_norm_bf16 | 1x1 | 1 | 60 KB | 11.7 us | 1.1 | 5.1 GB/s | one block, 4 serial group reductions |
| indexer_project | 1x5 | 5 | 1.2 MB | 94.2 us | 1.1 | 12.7 GB/s | 5 blocks; 12 layers only |
| gdn_decode | 48x1 | 48 | 2.4 MB | 27.0 us | 1.0 | 89 GB/s | out of scope (roofline, I-009/I-063) |
| gemv_bf16 (in_proj_z, n=6144) | 192x1 | 192 | - | 73 us | 2.6 | - | fine |
| model_moe_combine | 1x1 | 1 | 20 KB | 11.4 us | 0.5 | 1.8 GB/s | one block, 48 launches, small |
| model_inject / record_finite / gdn_prepare | 40x1/80x1 | 40/80 | 100 KB | 3.5 us | 0.6 | - | launch-latency bound |
| attn_prefill (indexed, decode uses prefill) | 6x1 | 6 | 0.7 MB | 19.4 us | 0.2 | 36 GB/s | fine |
| moe_convert_f32 / cast / gather / rmsnorm / rope | flat | 1..970 | < 4 KB | 1.6-3.7 us | 1.1 | - | launch-latency bound; nothing to split |
| ple_gate, ple_norm_conv | 1x1 | 1 | 1.7 KB | 18/16 us | 0.03 | - | one block, 1 launch for the step |

## What changed

### stage 40: the three padding GEMMs (FIXED)
`moe_dense_f32_gemm` (exact f32 FFMA over bf16) tiled 64 rows, so at one token 63 of
its 64 tile rows were padding it multiplied anyway, on 8-40 blocks. `moe_dense_f32_gemm_row`
gives each output column one thread and keeps the fused kernel's per-output accumulation
order, so every column is byte-identical (pinned by a 4-shape test) and only the block
count changes. Gate: `tokens == 1` at the three decode call sites (router logits, shared
gate/up, shared down), so a prefill chunk of 448 can never reach it.

Measured: 28.1 ms -> 10.0 ms of GPU per step (gate 177 -> 66 us, router 153 -> 41 us,
down 78 -> 37 us); decode median 186.6 -> 179.7 ms/token (p10 177.9, p90 181.3), while the
fetch's exposed span moved the *wrong* way in the same run (70.0 -> 79.3 ms), so the gain
is not the fetch.

### stage 41: the two remaining leaves (Y — router FIXED, gemv split done, mechanism refuted)

**`moe_router_topk`: 131 -> 7.8 us per launch, 6.27 -> 0.37 ms per step (16.8x).** The kernel
was one block per token because its largest *serial* section was a 10 x 512 selection scan on
thread 0. Two of its three serial sections are order-fixed by the reference (the probability sum
and the `norm_topk_prob` sum are accumulated in index/selection order, where a tree reduction is
not the same number) and stay serial. The selection is threaded instead: each thread scans a
`router_threads_max`-strided slice in ascending index order, the warp then the block reduce
`(value, expert)` pairs with "greater value, or equal value and **lower** expert", which is
exactly what the serial scan's `probs[e] > best_value` over ascending `e` computes. Ids, their
order and every selected value are unchanged - pinned by `the threaded router selection is the
serial selection` (512 experts, top_k 10, four exact-tie patterns: all-equal, 11 levels strided
over the row, a unique maximum at the *last* expert with the runner-up at the first, and twelve
equal maxima for ten slots) and by every pre-existing router gate printing byte-identical numbers
before and after. For the record, 7.8 us is close to this kernel's floor: the empty-launch floor
for the GEMV class below measures 3.3-3.8 us, and the serial 512-term sum that cannot be
reordered is most of the rest.

**`gemv_nvfp4_f32`: the split is bit-identical and worth only 8 %, and the audit's stated cause
was wrong.** `rows_per_block` 32 -> 8 (80 blocks instead of 20 for an expert's 640x2560 gate) is
a pure grid change - a row is eight lanes and a k-strided accumulator that never leave the row -
so every output is byte-identical, pinned by a test at 640x2560, 2560x640 and a 40-row partial
block. It measures 16.8 -> 15.4 us on the gate/up and 12.8 -> 12.5 us on the down matrix: the
class went 22.25 -> 20.78 ms, not the 2-3x the block-count theory predicted. **4x the blocks
bought 8 %; a further 4x on the down matrix bought nothing.** Two explanations were then tested
and refuted:

| hypothesis | test | result |
|---|---|---|
| memory-level parallelism: 10 dependent 16 B weight loads per lane | prefetch 5 units per lane, apply in the same ascending order | **2.1 us slower** (15.4 -> 17.4), reverted |
| SM count: 20 blocks start 20 of 36 SMs | 80 blocks, then 320 | +8 %, then 0 % |

What the data does say: both decode shapes - 10 dependent weight round trips at k=2560, 3 at
k=640 - run at the same 68-74 GB/s, which is the signature of a per-byte instruction bound, not
of latency. Per unit a lane issues **32 separate 4-byte global loads for the activations**
(`dot_e2m1_8_values` takes a `const float *`, so the SASS shows `LDG.E` per element) against one
16-byte load for the weights. The next move on this kernel is those 32 loads as 8 vector loads
(the values are identical, so it stays bit-identical), not more weight prefetch.

**The empty launch floor, measured** (`the slab gemv's empty launch, both grids`, device events,
median of 7): 8 rows x 32 deep, one block either way - **split 3.78 us, whole-block 3.30 us**.
So of the 15.4 us a real 640x2560 launch costs, ~3.8 us is launch + block setup (including the
272-entry decode-table fill) and ~11.6 us is memory.

**The `tokens == 1` gate is gone, measured both ways.** The slab GEMV is a one-row product at
*every* token count: `moeBlockRouted` loops tokens and hands `routedExpertSlab` a single row view
of `stream_in`, so the gate was a scope choice, not a bit-identity requirement. Prefill, 448-token
chunk, `perfbench --scenario forward --samples 6`, two reported runs each side:

| prefill, 448 ids | median | p10 | p90 |
|---|---:|---:|---:|
| gate in place (whole-block grid) | 22,423 ms / 22,408 ms | 22,358 / 22,388 | 23,013 / 22,428 |
| gate removed (split grid) | **21,608 ms** | 21,585 | 21,627 |

-815 ms, -3.6 %, with the two gated runs 15 ms apart and the spreads disjoint. Decode is
unchanged by the removal (`perfbench` decode audit after it: gate/up 15.4 us, down 12.5 us), and
the real-checkpoint numbers are identical: prompt A `279, 2614, 10895, 11, 321, 3019, 25522,
1518`, cold fetches 3,617 prefill / 1,511 decode, GDN block rel_rms 4.127e-3.

**Step totals for the lane** (same instrument, same box, before -> after): GPU execution
74.29 -> 67.07 ms (-9.7 %), decode median 181.04 -> 173.60 ms/token. Per stage 40's rule the wall
delta needs the per-launch numbers, and they are above: -5.9 ms of the -7.2 ms GPU delta is the
router alone.

### stage 42: the activation vector loads (REFUTED, reverted)

Stage 41's diagnosis was that the split GEMV issues **32 scalar 4-byte activation loads per unit**
against one 16-byte weight load, and that this instruction/wavefront bound is what holds both
decode shapes at 68-74 GB/s. The SASS confirms the load shape: the split kernel's loop body carries
33 scalar `LDG.E` (32 of them the unit's activations), one 16-byte `LDG.E.128` for the weights and
one `LDG.E.U16` for the scale pair. The loads were rewritten as eight `float4` loads per unit in
`gemv_nvfp4_f32_block`, behind a template parameter so the scalar spelling stayed available as a
byte-identity control. The rewrite is exact: same eight FMAs per nibble word in the same order,
same FFMA count, same 40 registers, no spill, and 9 `LDG.E.128` instead of 33 scalar `LDG.E` in
the split kernel's SASS.

**It does not help, on either instrument, and the first measurement that said it did was an L2
artefact.**

| instrument | scalar | vector | delta |
|---|---:|---:|---:|
| paired A/B, 400 launches each per shape, cold weight copies, interleaved | 11.36 us / 9.28 us | 11.30 us / 9.25 us | **-0.6 % / +0.0 %** |
| audit in situ, gate/up / down | 15.5 / 12.6 us (one run; a second read 18.1 / 14.2 us) | 15.5 / 12.5 us (runs: 14.9/12.1, 15.5/12.7, 15.6/12.5) | **within spread** |
| audit class per step (gate/up 960 + down 480) | 20.89 ms (the 18.1/14.2 run: 21.2 ms) | 20.17 / 20.99 / 20.96 ms | **within spread** |

The A/B's first version ran both variants against the **same** weight copy, so the second launch
hit the matrix the first had just pulled into L2 and the vector build looked 18.6 % / 22.1 %
faster. Giving each variant its own cold copy removed the entire effect. The same trap in
unpaired form is a one-run in-situ comparison: one scalar audit read 18.1/14.2 us, 18 % above the
other scalar run and the stage-41 table, and taking that run alone against a 14.9/12.1 us vector
run would have "proved" a 20 % win. Three vector runs (14.9/12.1, 15.5/12.7, 15.6/12.5) and two
scalar runs (15.5/12.6, 18.1/14.2) overlap completely except for that outlier.

So the bound is **not** activation-load issue slots: those 4-byte loads are L1 hits issued in the
shadow of the ten dependent 16-byte DRAM weight loads. The remaining hypothesis is weight-load
latency at two warps per block (which is also why five-unit prefetch lost 2.1 us and adding blocks
bought only 8 %); any fix has to raise independent weight loads in flight without lengthening the
dependent chain. A permanent instrument now exists for it
(`the slab gemv's two expert shapes, both grids`, `INFERNO_BENCH=1`), with cold weight copies so
an L2-warm comparison cannot happen again.

Correctness side: the vector build passed the byte-identity gate at 640x2560, 2560x640 and the
40-row partial block, which is what a pure load-width change should do. It was reverted anyway -
bit-identical and zero-gain is complexity with no payoff.

**Prefill too, because the split grid now shares the prefill path.** 448 ids (the published trace's
first 16 repeated 28 times, six samples per run), `perfbench --scenario forward --samples 6`,
two runs each side: candidate **21,594.8 / 21,602.3 ms**, shipped scalar **21,600.3 / 21,604.8 ms**
(stage 41's baseline 21,608.5 ms). All four are within 14 ms (0.06 %), the fetch notes are identical
(9,357 slabs, 57.7 MB moved, 7.0 ms exposed), and the spreads overlap - no prefill cost either way.

### stage 43: the hyper combine and norm (FIXED)

The instrument confirms both were still one block at one token: `ew_hyper_norm_bf16` grid 1x1,
`ew_hyper_combine_bf16` grid 1x1, 97 launches each (48 layers x 2 blocks + the final mixer),
**11.6 us and 24.0 us each, 1.120 + 2.323 ms of the step**. With the already-split down/up launches
(25.3 + 19.9 us) the family was **7.83 ms**.

**Norm: one block per stream.** The fused block ran the four stream reductions in series; the streams
are independent and each is a 2560-term block sum. A block now owns one stream with the same 256
threads, the same `i = threadIdx.x; i += 256` indices and the same `ew_block_sum` tree, so its sum is
the fused sum bit for bit; only the block changes. **11.6 -> 4.0 us each, 1.120 -> 0.389 ms.** At
~3.5 us of launch floor most of what is left is launch.

**Combine: the `hidden` outputs over the grid, one block per injection stream.** The mixed mean is
one independent `h` per output, so blocks partition `h` by their own thread and grid stride - the
per-`h` four-term sum is untouched. The injection is the part with an order that cannot be split: one
stream is one warp-strided lane chain (`i = lane; i += 32`) followed by `ew_warp_sum`, so a single
stream's dot cannot be divided across blocks without reordering its 320-term accumulation. It does
not need to be: the streams are independent, so block `b` gives stream `b` to warp 0, whose lanes
walk the same indices and the same tree. **24.0 -> 15.8-15.9 us each, 2.323 -> 1.536-1.541 ms.**
A single dot's sequential lane chain is what remains (~12 us of the 15.9), and it is exactly what
the order forbids splitting; more blocks would only duplicate or reorder it.

| kernel | grid before -> after | each before -> after | step before -> after |
|---|---|---|---|
| `ew_hyper_norm_bf16` | 1x1 -> 4x1 | 11.6 -> 4.0/4.1 us | 1.120 -> 0.389/0.400 ms |
| `ew_hyper_combine_bf16` | 1x1 -> 10x1 | 24.0 -> 15.9/15.8 us | 2.323 -> 1.541/1.536 ms |
| hyper family (4 launches) | | | **7.83 -> 6.32/6.33 ms** |

Two audit runs after the change, one before, same instrument and box (clocks recorded, not compared).
The whole-step GPU sum is **not** a control here: 66.61 ms before and 65.76 / 67.71 ms after, a
1.95 ms spread that swamps the 1.50 ms the two kernels actually released. The per-launch pair is the
evidence, and it moves by 2.9x and 1.5x, far outside the run-to-run spread of these two groups
(combine 1.536/1.541, norm 0.389/0.400). Decode wall medians 171.87 -> 172.83 ms are **not evidence**:
the fetch's exposed span moves +-10 ms between runs and the step is fetch-dominated.

**Byte identity** is the shipped gate, unchanged: `the split decode block is bit-identical to the
fused hyper-connection` compares both `mixed` and `injection` as bytes at the production shape
(1 token, 2560 hidden, 4 streams, 320 lowrank) and passed on the split grids - the block partition
and the warp-`c` assignment change no arithmetic. The bf16 oracle tests are unchanged at 1e-7 rel rms.

**Prefill measured both ways, because the split is decode-only and the fused one-block-per-token
kernel is what prefill still runs.** 448 ids (the trace's first 16 repeated 28 times), six samples
per run, two runs each side: baseline **21,607.2 / 21,622.1 ms**, candidate **21,599.5 / 21,607.8
ms**. All four inside 23 ms (0.1 %) and the fetch notes are identical (9,357 slabs, 57.7 MB moved,
7.0 ms exposed). No prefill path is touched: `launchHyperMixBf16` still gates the split on
`tokens == 1`.

**Real checkpoint after the change:** prompt A `279, 2614, 10895, 11, 321, 3019, 25522, 1518`,
cold fetches 3,617 prefill / 1,511 decode, GDN block rel_rms 4.127e-3 - all unchanged. The
`real_layers` routed-MoE check then fails on the cold-slab tier (rel_rms 9.876e-1, "wrong expert's
bytes"), and it fails with the same numbers on the pre-change tree, so it is a pre-existing tier
failure, not this split.
