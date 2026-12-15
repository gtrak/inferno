# The MoE trio's launch structure, priced: the tail is 3.1–3.6 µs of a 57–63 µs launch, and the term is the 10× gathered redundancy

Lane, 2026-12-15. Target: `moe_quantize_gathered_f32` (5,189 launches, 326.7 ms Σ),
`moe_grouped_gemm_inplace_pair` (5,189, 1,427.4), `moe_grouped_gemm_inplace` (5,189, 611.1) —
**15,567 launches = 51 % of the forward's 30,297**, and the brief's question was whether the
launches are the cost.

**They are not. Measurement: the per-launch tail is 3.1–3.6 µs, i.e. 6 % of the quantise's launch,
and deleting every one of the 5,189 of them is worth 18.7 ms of a 326.7 ms kernel — 1.06×, under
this lane's 1.5× bar.** The term that *is* there is that the quantiser reads a **gathered** row
plane, so each token's row is quantised once per expert it routes to: the work is strictly
proportional to gathered rows (22,672 rows cost 5.31× what 4,096 distinct rows cost — the row
ratio, to 4 %), and the fix that removes it is measured here at **2.6×** (byte-identical, no GEMM
change) or arithmetically at **~11×** (a GEMM A-indexing change that risks the pair).

Instrument: `tools/bench/moe_quantize_shape.cu` (new, this lane) — the shipped kernels from
`core/src/kernels/moe.cu`, `<<<>>>` on the real entry points, one whole box locked, 7 samples × 20
iterations, median. It reproduces the engine: cold-plane entry **61.50 µs** against the recorded
**63.0 µs a launch** (−2.4 %).

---

## 1. What one group is, and the roofline of the three launches

| quantity | value | source |
|---|---|---|
| launches per layer-slice | **27.0** | 5,189 / (48 layers × 4 slices) |
| a group's distinct experts | 10 (`provider.capacity` ≤ `top_k`) | `exec.zig:6562` |
| a layer-slice's route | 40,960 pairs (4,096 tokens × top 10) over ~270 distinct experts | 27 × 10 |
| a group's gathered rows | **1,517–1,744** (40,960 / 27) | and 54.4 blocks × 32 = 1,741 in `moe_routed_entry.cu`'s calibration |
| a group's tile-map entries | **109 blocks** (1,744 rows / 16) | `mma_rows` 16, blocks of `tile_rows` 32 |
| quantise grid | `(2,560/64, 109)` = **4,360 blocks of 32 threads** | `moe.zig:61` `grouped_threads = 32` |
| pair grid | `(1,280/64, 109)` = 2,180 blocks of 64 threads | `intermediate` 640 |
| down grid | `(2,560/64, 109)` = 4,360 blocks of 64 threads | `hidden` 2,560 |

Bytes and time a group:

| stage | reads | writes | measured |
|---|---|---|---|
| quantise | 1,744 rows × 2,560 × 4 B = **17.9 MB** (f32, gathered) | 5.0 MB frag + 0.6 MB scales (2 terms) | **63.0 µs** |
| gate+up pair | 2 × 109 × 64 columns × 1,280 k × 4 bit = 71.6 MB of weights + 100 MB of A frag (20 column blocks × 5.0 MB) | — | 275 µs |
| down | 109 × 64 × 2,560 × 640 ... = 35.8 MB of weights + A frag | — | 118 µs |
| **trio** | | | **456 µs a group** |

The quantise is **13.8 % of the trio's time** and the trio is 2,365 ms of a Σ of ~14,500–15,756
(15–16 %). Its ceiling as a term is therefore ~2.1 % of Σ → ~1.1 % of the wall.

## 2. The measurement, and the three arms that decide it

`tools/gpu-lock.sh /tmp/moe-quantize-shape 7 20` — one whole box, idle (2 MiB a card, load 0.23).

| arm | median | per launch | per entry |
|---|---:|---:|---:|
| `entry` — one launch, 109 tiles, hot 41.9 MB plane | 0.0574 ms | 57.36 µs | **57.36 µs** |
| `merged13` — 13 entries' rows (1,417 tiles) in **one** launch | 0.6984 ms | 698.36 µs | **53.72 µs** |
| `merged52` — 52 entries in one launch | 2.8239 ms | 705.98 µs | **54.31 µs** |
| `slice` — the whole 4,096-token plane, 256 tiles, one pass | 0.1403 ms | 140.33 µs | — |
| `entry-cold` — against a plane 4× the L2, rotated each launch | 0.0615 ms | 61.50 µs | **61.50 µs** |
| `copy1` / `copy13` — frag-row gather out of a token-major frag | 0.0167 / 0.2158 ms | 16.74 / 16.60 µs | **16.7 µs** |

**The per-launch tail is `entry − merged13/13 = 3.64 µs`, and `entry − merged52/52 = 3.06 µs`** —
two merge factors agreeing to 0.6 µs, so it is a tail and not a shape artefact. It is 6.0 % of the
57.4 µs launch, and against the engine's own 63.0 µs it is 5.7 %.

**The memory term is 4.14 µs** (`entry-cold − entry`): the gathered read is *not* the quantiser's
problem either at this shape, which is why the recorded `ncu` read it ALU-bound (`sm__throughput`
53.8 %, `lts` 18.6 %). Consistent, and it means there is no `stream_in` locality win to take.

**The redundancy is the whole of it.** 13 entries carry 22,672 gathered rows and cost 745.7 µs; the
4,096 distinct rows of the same plane cost 140.3 µs = **5.31× for 5.5× the rows**, i.e. the price is
strictly proportional to *gathered* rows and the duplicate rows buy nothing.

## 3. Fusing the quantise into the pair's prologue is negative by arithmetic — 20× the A read

The pair's grid is `(2 * intermediate / 64, tiles)` = **20 column blocks for every row tile**, and
every one of them reads that tile's A operand. Today it reads the quantised fragment: 2 terms ×
512 B a warp a k window = **2,560 B a gathered row**, 20 times = 51.2 KB a row of L2 traffic.

A prologue quantise would have each of those 20 blocks read the row's **f32** activation instead
and quantise it in place: **10,240 B a row × 20 = 205 KB a row**, 4× the bytes and **20× the
quantiser's own arithmetic** — 357 MB of f32 per group against the quantiser's 17.9 MB — to delete
a 3.6 µs tail. There is no version of this that fits the tile: the 32-row, 2-term fragment tile is
81,920 B, and holding it in shared across the column sweep needs 2 blocks/SM at 102,400 B
(rule 37), so the sweep cannot be inside a block at the shipped occupancy either.

## 4. Reducing the group count is worth 1.06×, and it is not free

Merging all 27 groups of a layer-slice into one launch deletes 26 tails: 26 × 3.64 = **94.6 µs of a
1,701 µs quantise per layer-slice = 1.06×**, and the same 1.06× on the pair and the down stage.
It also needs `provider.capacity > top_k`, which three asserts refuse (`exec.zig:5307`, `:6562`,
`moe.zig:1300`) — those asserts are there because the batch's row space, the pinned table stride
and the tier's residency are all sized by it — and it makes 27 experts' slabs resident per batch
instead of 10. A residency change for 1.06× is a knob in rule 38's sense, behind the term.

## 5. The term, and its two prices

The quantiser's price is `gathered_rows × 2,560 × 2 terms` because `exec.zig:6973` quantises the
**gathered** rows (`index_rows`), and a token's row appears once per expert it routes to — 40,960
gathered rows a layer-slice against 4,096 distinct ones, **10×**.

### (a) Quantise the token rows once, gather the fragment per entry — **2.6×, byte-identical**

**STATUS 12:30 — built, green and the shipped default.** `moe_gather_frag` is in
`moe.cu`, its launcher and identity test in `moe.zig` (the identity arm is
**0 of 51,200 words differ**, and it was the arm that found the gather's first
defect: a register offset scaled by `omma_a_words` where it is a word offset),
the token plane (`moe_token_frag`, `moe_token_scale`, `moe_token_rows`) in the
arena and the state, and the flag (`INFERNO_MOE_TOKEN_FRAG`, **default on**, `=0`
is the A/B arm) wires the once-a-slice pass and the per-entry gather in
`exec.zig`. Wall 6,096.634 -> 5,986.626 ms (-110.008 ms, -1.80 %) on the shipped
shape; `.agents/tasks/NIGHT-QUEUE.md` 12:30 carries the arms and the gate line.

The plane is addressed in 16-row MMA tiles, so a slice that is **not** a whole
number of them (a prompt's ragged last chunk, the head-band fixture's 66-token
forward) takes the per-entry quantise instead: that ragged shape is what panicked
`real_head_bands` as `reached unreachable code` while the flag was held off, and
it is a shape, not a chunk (`07320a3`).

At the start of each layer-slice, quantise the slice's 4,096 token rows into a **token-major**
fragment (`moe_quantize_gathered_f32` with an identity row index — no new quantiser at all, 256
tiles, **140.3 µs**). Then each group's launch becomes a **fragment gather**: an 8 B word-pair copy
per (row, k block) that moves the quantised words and touches no arithmetic, so the gathered
fragment is what the quantiser writes today, **byte for byte**.

| | per layer-slice | Σ over a forward | vs today |
|---|---:|---:|---:|
| today (27 × 63.0 µs) | 1,701 µs | **326.7 ms** | — |
| token pass + 27 × 16.7 µs gather | 140.3 + 450.9 = **591 µs** | **113.5 ms** | **2.88×** |
| measured on the bench (13 × 57.36 vs 140.3 + 13 × 16.7) | — | — | **2.6×** |

At the wall's measured 0.54 leverage this is **−213 ms of Σ, ≈ −115 ms of wall, −1.9 %**. It costs
one new kernel (`moe_gather_frag`, written and measured here at 16.7 µs an entry), one launch a
layer-slice, and **13.1 MB a rank** of token-major fragment (10.5 MB + 2.6 MB of scales) — against
the 52.8 + 13.2 MB the existing `moe_a_frag` already holds, so it is a **placement decision**, not a
worker's.

The gather is the floor, not the ceiling: 16.7 µs moves 5.0 MB in and 5.0 MB out = 600 GB/s with
scattered 8 B source reads. A coalesced form (a warp a row, 1,280 B contiguous by lane) should reach
the DRAM/L2 rate; that is a second 10–15 % of the 113.5 ms and is not measured here.

### (b) Index the A fragment by token row inside the GEMM — **~11×, and it is a pair risk**

Skip the gather: the pair's `load_a_fragment` (`moe.cu:943`) would compute its 16 B from the tile's
gathered row → token row → the token-major fragment's `(tile, lane_low, reg)`. **The fragment layout
makes that a 4-scalar-load pattern, not a vector one**: a lane's 16 B spans rows *j* and *j+8* of the
tile, which in token-major coordinates are two unrelated tokens, so the four words land at four
unrelated addresses. The ledger measured the reverse of this on this kernel — one 16 B vector load
removed **43.9 % of its L1 request sectors** for −0.6 % of its time — so the A stream going from
10,240 to ~41,000 of the pair's 26,258 sectors a block is a **4× increase in the stream that is
39 % of a tag pipe already at 68.1 %**. It cannot be assumed to cost −0.6 % in the other direction.

The prize is real: Σ 326.7 → **26.9 ms** (one 140.3 µs pass a layer-slice, 192 launches), −300 ms
of Σ, ≈ −162 ms of wall, −2.7 %, and the launch count falls 5,189 → 192. It is **not built**: it
trades a certain 3.6 µs tail for an unpriced 4× on the pair's binding resource, and this lane's
price list does not contain a measurement of that.

## 5b. (b) is refuted, with its counter: bit-identical and **+10.2 %**

Built as `moe_grouped_gemm_inplace_pair_rows` (the same body with the A operand
addressed through `row_index` into the token-major plane) and priced against the
shipped pair at the engine's entry shape — 10 experts x 140 rows = 50 blocks,
1,440 rows, terms 2, `tools/bench/moe_pair_a_index.cu`, whole box locked, 7 x 50
median. The pass/fail was written down before the arm: **(b)'s quantiser saving
of 299.8 ms of Σ beats (a)'s 213 ms only while the pair's rise stays under 87 ms
of Σ = 6.1 %.**

| | shipped | rows-indexed | |
|---|---:|---:|---|
| pair, ms | **0.2028** | **0.2235** | **+10.2 %** — **FAIL** |
| product: words / scale bytes differing | — | **0 of 230,400 / 0 of 57,600** | the re-index is exactly right |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld` | 8,009,000 | 12,765,000 | **+59 %** |
| `lts__t_tag_requests` | 5,918,512 | 7,604,968 | **+28.5 %** |
| `lts__throughput` (% of peak) | 70.46 | **83.86** | the binding resource |
| `sm__pipe_tensor_cycles_active` (% of peak) | 22.61 | 20.83 | the MMA is not the cost |

So the mechanism works and cannot be afforded: the A operand's own layout gives a
lane sixteen bytes spanning rows `j` and `j + 8`, which in a token-major plane are
two unrelated tokens, and the four scattered word reads put **a third of the tag
pipe back** on the one kernel the ledger had just rescued from it (88.1 -> 68.1 %
on the x8 scale-group fix). Not rescued with a second variant.

Calibration, which is what makes the row credible: the shipped arm's 8,009,000
sectors reproduce `5cea614`'s recorded post-fix 8,009,000 exactly, so this bench
is the engine's shape and not a harness of its own.

**The variant's source was lost, and that is a finding about this night's tree
policy rather than about the kernel.** At 07:01 a concurrent `git` operation in
the main tree (a split-lane wall arm and a `lane-gate.sh` were running; a router
lane held an uncommitted `exec.zig` diff) removed the `moe.cu` edits — the gather
kernel and the pair-rows variant — while this lane was reverting a temporary
stash of its own two files so the other lanes' gate could build. It was not
rebuildable in place: reinstating it would have broken the other lanes' gate a
second time. What is left is the measurement above, the bench that produced it
(`tools/gpu-lock.sh /tmp/moe-pair-a-index`), and the addressing rule, which is
`moe_gather_frag`'s in reverse. **Nothing here should be rebuilt**: the row is
closed as measured-and-refuted, not as unmeasured.

## 6. What this lane did not do

- **No engine change.** Nothing is behind a flag and no wall is quoted: the shipped wall stands at
  **6,097.499 ms** and this lane did not move it.
- **Measured and refuted: the pair with token-major A addressing** (§5b, +10.2 % with its counter).
- **Not measured: a coalesced fragment gather** (§5a's second 10–15 %).
- **Not re-opened**, per the brief: the `down` stage's variant gate (`moe.zig:6493`), the pair's
  scale grouping (`prefetch_scale_group`, `moe.cu:1066`), `moe_slots` narrowing.
- The **3.4 µs a launch host issue cost** recorded in `launch-census.md` §1 is not additive to the
  device tail measured here: the host is not the pacer in this tree (rank 0 is 97.7 %
  device-resident), so the two do not sum.

## Provenance

| arm | command | result |
|---|---|---|
| the accounting | `tools/gpu-lock.sh /tmp/moe-quantize-shape 7 20` | entry 57.36 µs, merged13/13 53.72, merged52/52 54.31, slice 140.33, entry-cold 61.50, copy 16.7 |
| the instrument | `nvcc -gencode arch=compute_120a,code=sm_120a -O3 -std=c++17 -o /tmp/moe-quantize-shape tools/bench/moe_quantize_shape.cu` | builds clean; `-arch=sm_120a` rejects the block-scaled forms, `-gencode` is required |
| the engine's per-launch figures | `DEVICE-REGIONS.md` §1, one recorded forward, 30,297 launches, 100 % attributed | quantise 326.7 / 5,189 = 63.0 µs |
| the group geometry | `exec.zig:6542` (`planGroupedSchedule`), `exec.zig:6973` (the gathered quantise launch), `moe.zig:54–105` (shapes), `:61` (`grouped_threads`) | 27 entries a layer-slice, 109 blocks an entry |
| box state for the arm | `nvidia-smi` 2 MiB a card, load average 0.23; `gpu-lock: acquired whole box` / `released (status 0)` | no co-tenant, no build during the arm |
| (b) the pair arm | `tools/gpu-lock.sh /tmp/moe-pair-a-index 7 50` | shipped 0.2028, rows-indexed 0.2235 (+10.2 %), product identical |
| (b) the counter | `tools/gpu-lock.sh ncu --kernel-name regex:moe_grouped_gemm_inplace_pair(_rows)?$ --launch-count 1 --metrics lts__t_tag_requests.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,lts__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed /tmp/moe-pair-a-index 1 1` | sectors 8,009,000 -> 12,765,000; tags 5,918,512 -> 7,604,968; `lts` 70.46 -> 83.86 % |
