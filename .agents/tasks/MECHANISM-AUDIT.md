# Mechanism inventory: ours against theirs

Read-only audit, 2026-12-13. `AGENTS.md` rule 39 applied: **when our mechanism is worse than theirs in
*kind*, ditch it — do not hill-climb it.** This file is the list that rule needs in order to be
applied.

Method: `grep -n` / `sed -n` over `/home/gary/dev/inferno` and `/home/gary/opt/basalt/git`. **No
build, no GPU, no arm** — another lane was measuring. Every claim about either engine carries a
`file:line`. Numbers are taken from `.agents/tasks/NIGHT-LEDGER.md`,
`.agents/tasks/per-family-cost.md`, `.agents/tasks/compute-gap.md` and the in-tree comments that
record their own measurements; nothing here is re-derived except the wall arithmetic in §6, which
shows its work.

---

## 0. The numbers this file reasons with

| symbol | value | source |
|---|---|---|
| wall | **12,069.8 ms = 1,357.5 t/s** (shipped `17/11/9/11`, chunk 16,384, graph-16 grouping) | `2328ed3`, ledger §g16 |
| Σ | 25,237 ms = moe 12,103 + attn+rest 13,134 | current lane's instrument, quoted to this task |
| max | **8,321 ms** (rank 0) | same |
| fill | 6,241 ms = (N−1)/N · max, N = 4 | same |
| makespan | Σ/N + (N−1)/N · max, validated to 2.1 % on four splits | ledger, rule 38 |
| leverage | ∂wall/∂rank0 = **1.0**, ∂wall/∂others = **0.25** | ledger §g16 |
| one cold fetch | **0.384 ms**, 0.25 leverage ⇒ 3,991 fetches ≈ −383 ms of wall | ledger §g16 |

**The per-family table is stale as an absolute and is used here for *shape and share* only.**
`per-family-cost.md` (commit `6f852aa`, Σ = 25,723.7 ms over four ranks, 48 layers) is on a tree
before `warps8`, before g16, and before the indexer (`863 → 527.32`, ledger §638), GDN
(`1,086 → 971.57`, ledger §36) and hyper read (`830.8 → 732.08`, ledger §617) fixes. Its rows are
marked below where they have since moved.

**Reconciliation of the "83 % masked" figure, because the exact share matters for pricing.** The
measured union of a 32-row batch is `mean 7,846, p50 7,652, p90 10,010, range 3,866–12,261` against
**2,049 selected keys a row** (ledger §1087). So the masked share is a *range*, 47–83 %, and 83 % is
the top of it (`1 − 2,049/12,261 = 83.3 %`). At the shipped g16 grouping the per-m-tile union is
**6,275**, so today's waste is **67 %**; at the g32 default of the era it was **74 %**. The operator's
83 % is the widest measured batch, not the mean — both are in the table so nobody re-derives a third.

---

## 1. The test each verdict was decided by

Rule 39 asks one question of every mechanism: **is ours better than theirs *in kind*, or only in
tuning?** In kind → keep and hill-climb. Only in tuning → replace. So each verdict below is a
statement about *the structure of the decision*, not about the constants in it:

- **DITCH** — their structure makes our work *nonexistent* or *cheaper in a different unit*, and our
  own arms on ours returned small numbers. Rule 39's corollary applies with force: a mechanism whose
  hill-climb returned 2–4 % is evidence the mechanism is bad.
- **KEEP** — ours is equal, finer, or measurably ahead. Named evidence.
- **UNKNOWN** — the reading is not enough to say, and a guessed verdict would be worse than a named
  measurement. The measurement is named.

---

## 2. The table

Units: `ms Σ` is per-forward sum across four ranks; `ms wall` is after leverage. Both shown where a
verdict prices a win (§6 does the arithmetic).

### 2a. Attention

| mechanism | ours | theirs | measured / known cost of ours | verdict |
|---|---|---|---|---|
| **selection unit** — whose keys the MMA iterates | **batch union + per-row bitmap**: one shared gather of every key any row of a 32-row batch selected, rows masked to `-inf` (`core/src/model/selection_union.zig:1-48`, contract at `core/src/kernels/attention.cu:16`), union **6,275–12,261** keys vs **2,049** selected | **the row's own compact list, no mask at all**: `ids` is the indexer's top-k per query position and the kernel walks it densely (`src/models/qwen4exp/kernels/qsa_prompt_attn.cu:80-90`, `ids += qi*cap`); idem `kv_gather` + `qsa_attend` on the generic path (`kernels/qsa.cu:404-422`, `:426-500`), header states the mask is realised by *not gathering* (`include/basalt/models/qwen4exp/kernels/qsa.hpp:188`) | **67 % of score/PV arithmetic on zeros today** (74 % at g32; 83 % at a p90 batch). Attention is **7,551 ms of Σ = 29 %** (family table, 4 ranks, 48 L); on rank 0 — the `max` rank — **1,620 ms**, 25 % of its device. Four arms of tuning it returned **2 %, 4 %, −2.09 %, and a −20 % union that measured as a fetch win, not a kernel win** | **DITCH** |
| **M source** — what occupies the MMA's m | **16 query rows of one head**, two m-tiles per 32-row batch, `grid(heads, row_blocks)` = 48 blocks (`attention.cu:108`, launch at `core/src/kernels/attention.zig:1185-1191`) | **12 query heads of one token** + 4 zero rows, one CTA per (token, kv head), `grid(n_q, n_head_kv)` (`qsa_prompt_attn.cu:22-23`, `:80`, `:846`) | This is *why* the union exists: at m = query rows a per-row list pads 16 rows for 1 real one (**g1 = 2.97x g32**, ledger §1102), so the union is forced. At m = heads the same compaction pads **16/12 = 1.33x**. The 83 % is a consequence of the m choice, not of a bad skip test | **DITCH** (the two rows are one change) |
| **K/V staging** | separate gather kernel `model_gather_bf16` into a dense bf16 scratch, then attention reads the scratch (`attention.cu:12-19`, `core/src/kernels/fetch.cu`) | **no gather kernel for prefill**: the CTA reads the paged pool through the page table itself, one 32-cell chunk at a time, and dequantises into shared while it stages (`qsa_prompt_attn.cu:23`, `:44-46`, `:120-141`) | `gather` is **13.8 % of QSA** on this tree (`model_gather_bf16` 40.97 ms vs `attn_prefill_mma` 296.54 ms, ledger §1133) | **DITCH** (falls out of the selection-unit change) |
| **KV arithmetic** | bf16 K/V, m16n8k16 bf16 MMA, fp16 PV, 8 warps, 64-key tile, mask test per key (`attention.cu:118-172`, `:2078`) | fp16/int8/q4_0 K/V, m16n8k16 f16 MMA, 4 warps, 32-cell chunk, 2 CTAs/SM (`qsa_prompt_attn.cu:20-23`, `:34-38`) | shipped kernel is at **2.63 TF of a 55.73 TF ceiling** = 4.7 % (compute-gap §"attention roofline"); theirs 19.03 TF = 2.9x roofline. `DRAM 2.2 % / L2 21.6 %` — not bandwidth (`ncu`, ledger §1027). Tuning already bought: V `cp.async` −16 % at 48 blocks (unshipped, gate-red at 256 rows), warps8 −2.09 % of the wall, g16 | **KEEP** — the tile/warp work is real and measured; but it is a *coefficient* on a term whose size is set by the row above. Rule 38: tune last |
| **barrier / smem / occupancy levers** | — | — | barrier **28 ns**, softmax 1 ms, smem round trip 0.6 ms, M=32 **+17 %**: all refuted (ledger §19) | **KEEP as closed** — do not revisit |

### 2b. MoE dispatch

| mechanism | ours | theirs | measured / known cost of ours | verdict |
|---|---|---|---|---|
| **dispatch granularity** | **per entry**: one entry per (expert batch, gather tile) (`core/src/model/exec.zig:2793`), **2 launches an entry** for the shipped bf16 pair + down (`exec.zig:7126-7165`, `INFERNO_EXPERT_FUSE=0` restores 5; `moe.cu:2477` pair, `:2271` dequant-HMMA); the int8 rung is **one launch per expert** because "the tier's slabs are pool slots, so there is no device pointer table to group over" (`exec.zig:6229-6236`) | **device-side plan, one launch per group**: `plan_kernel` turns per-expert bounds into tile offsets on the device (`src/prefill/moe_fp4.cu:76`, `:87`, `:112`), `copy16_group_kernel` concatenates per-expert blobs into one contiguous operand with `blockIdx.y` = expert (`src/prefill/moe_mmq.cu:35-46`), then **one** grouped GEMM over all of them (`moe_fp4.cu:464`) | **~118 µs a launch**, measured: +4,265 launches cost **503 ms of wall** against a 171 ms family win (ledger §684). Same mechanism priced in-tree: int8 grouped **0.2071 ms/token** vs **0.757 ms/token** in the forward — **3.7x, purely launch granularity**, "4.1 µs per block against the grouped launch's 0.55" (`exec.zig:6229-6236`) | **DITCH** |
| **operand staging in the GEMM** | dequantise NVFP4 → bf16 into shared, then HMMA; A-fragments read from the staged tile | **4-stage `cp.async` pipeline**, `ldmatrix` A-fragments, bank-rotated B rows (`swz`), 64-token × 128-row tiles, 8 warps, scale regs per 64-wide k step, native `e2m1 × ue4m3` block-scaled MMA (no dequant chain) — `moe_fp4.cu:27-58`, `:464-520` | the MMA share of the GEMM is **40.4 % bf16 / 20.5 % fp4x2**, and **~6.4–7.3 µs a block is staging in both** — 8x the MMA instruction rate bought **1.6x** (ledger §684). That is the definition of a staging-bound kernel | **DITCH** |
| **activation quantisation** | **per gathered row**: `moe_quantize_gathered_f32` re-quantises a gathered row (`core/src/kernels/moe.cu:891`, launch at `core/src/kernels/moe.zig:1034`), and a token row appears once per expert that routes it — ledger §684: "40,960 gathered rows a slice means each token row is quantised **10x**" | **once per token**: `quantize_kernel` / `fused::quantize_act_native` then A fragments indexed by token row (`moe_fp4.cu:161`, `:277`; `src/models/qwen4exp/prefill/expert_fused.cpp:21-23`) | **169.57 ms on rank 3** in the fp4 arm; **466 ms** on the one-card 48-layer arm (ledger §684, §725) | **DITCH** |
| **arithmetic rung** | `.bf16` dequant-HMMA is the shipped default (`exec.zig:7079-7080` "which is the prefill default"; selector at `:6198-6211`); `.q8` int8 is built but off pending KLD (`exec.zig:6248-6259`); `.fp4x2` is built, **KLD 0.05510** (0.00017 of the margin spent) and refused **on the wall**, not on quality (`exec.zig:6135-6160`, ledger §684) | native FP4 grouped GEMM in prefill, int8 MMQ/fused-int8 in the walk (`moe_fp4.cu`, `moe_mmq.cu`, `moe_mxfp8.cu`) | the fp4 axis is **available and gated** here; what refuses it is the launch structure (row 1 of this block) | **KEEP the arithmetic** — do not rebuild it; the launch structure above is what ships it |

### 2c. Expert tier and residency

| mechanism | ours | theirs | measured / known cost of ours | verdict |
|---|---|---|---|---|
| **where experts live** | OS page cache over the 68 GB pack; hot slabs pinned in each rank's pool chosen from a measured route profile (`core/src/mem/route_profile.zig:1-27`); pinned-DRAM tier and an assembled-extent arena both built and refuted | **explicit pinned RAM tier** (`--resident-budget-gib 37`) with a **per-(layer, expert) home** — main card, second card, RAM, or the mapped file — dealt out **in routing-hotness order from a shipped profile** of 48×512 = 24,576 ranked pairs (`include/basalt/core/expert_tier.hpp:1-13`, `src/core/expert_cache.cpp:15-62`, `src/core/expert_tier.cpp:621-638`), plus a **per-layer weighted slot budget** (`expert_tier.cpp:639`, `layer_weights` in `policy::layer_slots`), a per-layer LRU, and **the CPU computing the non-resident** | pinned DRAM **monotone worse at every size** (0/8/38 GiB → 19,636 / 20,270 / 21,456 ms); the arena lost because it duplicated what the page cache already held (ledger §19, rule 25) | **KEEP the level** (page cache is measurably the best level on this box) · **DITCH the miss path** (next row) |
| **cost of a miss** | expert slab fetched **inside the step, on the compute chain**: `slab_fetch` copy kernel + `slab_fetch_wait` spin barrier, so the product launch after it is ordered by a device spin (`core/src/kernels/fetch.cu:65-105`, `:109-…`); ring = **8 copies in flight** (2 bounces × 4 lanes, `core/src/model/multi.zig:2217-2223`); fetch is issued **after** routing is known (`I-060`, ledger §879) | **never in-step**: a copy stream fills a ring of staging buffers under events ("so no host thread waits", `src/prefill/peer_share.cpp:1-14`); first expert groups staged **before** routing (`prepare`, same header); a peer card takes a share and **returns rows, not blobs** (`peer_experts.hpp` via `expert_tier.hpp:19`); the **CPU pool computes a 0.6 share** of the streamed prompt experts (`include/basalt/models/qwen4exp/options.hpp:102`, `src/models/qwen4exp/prefill/cpu_experts.cpp:42-60`) | **exposed fetch is 2,766 ms of a 19,643 ms wall = 14 %** (compute-gap §"the wall is not only compute"); one rank is **structurally cold in all five split arms** (4,934 → 3,991 fetches = **−383 ms of wall** if zero, ledger §466, §578); residency tuning returned **−3 %, refuted, refuted, non-monotone** across five arms | **DITCH** (theirs is better in kind) — **but the magnitude on this box is UNKNOWN**: §5 says what settles it |
| **who is the residual claimant of VRAM** | **the arena is pre-carved** and the expert pool takes what is left beside it (`placement.place` sizes `weights + kv + state` first, `shard.zig` opens the pool from `free - arena`) | **the expert cache is the residual claimant by declaration**: `--vram-reserve-mib 320` and `--expert-cache auto` = *"as many as fit in the VRAM left after the weights, the session and `--vram-reserve-mib`"* — their scratch is not small by packing, it is small by budget | ours: arena 8.13 -> 7.04 -> 6.90 GB a card after 1,226 MB of packing in two decisions (ledger, 2026-12-14), against a **1,014,644,224 B per-token floor** the packer cannot go below, which is 3x their whole scratch budget | **CONSIDER, NOT NOW** — the inversion is the 5x, and it is not available until the per-token terms move: `moe_expert_out` tile-scoped (209.7 MB, a combine-layout change in the MoE loop) first. Measured price of the packed outcome on the wall: +2.3 ms (noise), and 1.089 GB bought 39 ms only because it closed a pool working-set cliff |
| **granularity of the residency decision** | per rank: each rank's pool covers its *own* layer range, and its slabs are chosen by that range's measured routing mass (`route_profile.zig:8-20`) | per (layer, expert) pair, globally ranked, with a per-layer slot weight | the capacity law `width_sum + 222·L ≤ ~6,500` is *fit to our own failures*: taking two layers from a rank costs it 97 % of its fetches, and giving them to another costs that one 9,158 (ledger §412-450) | **KEEP** — ours is the finer unit here, and it is worth −31.3 % of the wall in one decision (ledger §466) |

### 2d. Placement, KV, scheduling, speculation

| mechanism | ours | theirs | measured / known cost of ours | verdict |
|---|---|---|---|---|
| **layer split / placement** | per-rank contiguous boundaries derived from **48 measured per-layer rows** and the rank's own pool arithmetic (`core/src/mem/placement.zig:1-20`; split `17/11/9/11`) | contiguous `--layer-split K[,K2..]` + `--split-device`, `auto` from a price model (`src/program/cli/help.cpp:166-174`), per-layer slot weights | **−31.3 % in one decision** (18,235.6 → 12,489.9 ms), the only arm of the campaign that removed a *term*; every knob axis beside it returned 0–3 % (ledger §466, rule 38) | **KEEP** — finer unit, measured, and it is the one thing a general engine cannot express |
| **KV layout** | one dense bf16 arena, `[arena, kv_heads*head_dim]`, gather-only access (`core/src/model/state.zig:148-154`) | paged fp16, `[page][kv_head][page_size][head_dim]`, page granule a shape constant (`include/basalt/models/qwen4exp/kernels/qsa.hpp:60-72`) | attention is compute-bound by **780x** at our shape (98,304 FLOP/B, compute-gap), so KV bytes are not a speed term for us at one sequence | **KEEP** — a dense arena has no page-table indirection to pay for a single stream |
| **KV precision** | bf16 only | fp16 default, plus **int8 (`kv_q8.cu`) and q4_0 (`kv_q4.cu`)** modes wired into prefill attention as `KV_MODE 3/4` and dequantised into shared (`qsa_prompt_attn.cu:44-46`, `:120-190`) | no KV-quant arm has been run here; it is a capacity lever, not a device-time one | **UNKNOWN** — settling measurement: arena occupancy at 262,144 with `INFERNO_MICRO_BATCH=16384`. Only worth running if the arena, not the expert tier, becomes the binding constraint |
| **indexer keys** | bf16 (`state.zig:152`), streaming group top-k with radix histogram + exact merge (`attention.cu:1205`, `:1266`) | **fp32** keys, exact selection by 32-pass binary-lifting threshold search in one block, no sort (`kernels/qsa.cu:1-23`, `:307`) | indexer **863 → 527.32 ms (−38.8 %)** already banked, byte-identical (ledger §638) | **UNKNOWN** — 527 vs their 297. Settling measurement: family time of the three launches (`indexer_block_scores`, `indexer_select`, `indexer_group_topk`) at 65,536 blocks; if select dominates, their threshold search is the replacement and it is a KLD-free swap |
| **host-side launch issue** | CUDA graph capture exists as a priced surface (`core/src/hw/graph.zig:1-31`) and is **not wired into the forward** | CUDA graphs used (`src/core/graph.cpp:41-78`); **PDL chains** in decode (`src/kernels/cuda/gu2.cuh:441,464-496`, `window_gemm.cu:60`) | host issue is **1,687 ns a launch**; at our 9,238–12,118 launches a forward that is **15.6–20.4 ms a forward** — *not* the 12 s wall | **KEEP as a non-lever** — record it so nobody prices graphs again. The expensive gap is device-side (the 118 µs term above), which graphs do not touch and PDL does. **PDL in prefill: UNKNOWN**, and neither engine uses it there (`grep pdl_launch_dependents src/prefill src/models/qwen4exp/prefill` = empty) |
| **speculative decoding / MTP** | not built (plan.md I-022 `[ ]`, `.agents/design/mtp-feasibility.md`) | shipped: `--spec 8 --suffix-draft 8`, per-window sizing from the drafts' joint chance, relaxed drafting (`src/program/cli/help.cpp:107-118`), MTP layer bound at load (`src/models/qwen4exp/load/prefill.cpp:74-84`) | **zero effect on the prefill wall** — it is a decode lever, and the MTP layer costs them a layer we do not run | **UNKNOWN / out of scope for this objective** — do not touch it while the objective is prefill |

### 2e. Things they do that we do not have at all

| mechanism | theirs | ours | verdict |
|---|---|---|---|
| **CPU pool computes streamed prompt experts** | `--prefill-cpu-share` default **0.6**; the CPU takes the non-resident experts with the fewest rows, on a side stream, while the GPUs stream the rest (`include/basalt/models/qwen4exp/options.hpp:102`, `src/models/qwen4exp/prefill/cpu_experts.cpp:42-60`, `:18-40` for the pinned activation hop) | **nothing**: plan.md L5 is an unbuilt lever, and 12 cores / 24 threads sit idle for the whole forward | **DITCH (nothing → theirs)** — this is the largest *uncontested* resource on the box. Note it is conditional: `lend_pool` requires `batch > 0 && !multi_gpu` (`src/models/qwen4exp/serve/prompt_read.cpp:17`) so their served layer-split arm does **not** get it — the mechanism exists and is off in the configuration we are measured against. Price it before building it (§5, last row) |
| **peer card takes a share of a chunk's experts** | 4 streams (stage / products / out / rows-on-high-priority), events order buffer reuse, rows returned to the caller's block, `prepare` staged before routing (`src/prefill/peer_share.cpp:1-14`) | static EP shard: each rank owns its experts; a peer copy returns blobs | **UNKNOWN** — our P2P is **0.61x** the host link per rank (rule 31), which is the reason not to copy this structure. Settling measurement: bytes a peer share would move per chunk against 4.05 GB/s per rank |
| **async PLE SSD reader** | `issue()` before the embedding, `collect()` before layer 1; 4 KiB reads through a direct-file read API, page dedup inside a ticket, bounded in-flight depth, chunk read-ahead, bounded row cache (`include/basalt/ngram/ple_reader.hpp:1-22`; `src/ngram/ple_reader.cpp:31-40`) | host stages 16 rows/token out of the 51 GB table into one pinned buffer and issues **one H2D copy per token batch**; no kernel touches the table (`core/src/kernels/ple.cu:14-18`) | **DITCH** — theirs cannot be hill-climbed into ours: the overlap is a property of the API split (issue/collect), not of the read |
| **expert-weight staging on a copy stream with a ring filled ahead** | `peer_share.cpp:5-14`, `expert_fused.cpp:24-52` ("the next batch's blobs arrive while one computes", blob ring = `m.ring`, at most a third streamed per launch) | `slab_fetch` + spin barrier on the compute chain, ring of 8 copies in flight | **DITCH** — same row as §2c "cost of a miss" |
| **resident-budget refusal and overcommit guard** | `--resident-budget-gib` validated against available RAM at load, with a warning path (`src/core/expert_source.cpp:547-560`) | `I-043` open: the overcommit-refusal test measures free VRAM twice | **UNKNOWN, not a performance mechanism** — recorded so the inventory is complete |

---

## 3. DITCH: what replaces what, and the size of each win

### D1 · attention: batch union + mask → the row's own compact list, m sourced from heads

**What is replaced.** Three things, which are one change:
1. the shared union gather (`selection_union.zig`, union 6,275–12,261 keys) → per-row list, no mask;
2. `model_gather_bf16` → staging done inside the attention CTA from the paged/arena store;
3. **m sourced from 16 query rows → m sourced from the 12–24 query heads of one token.**

**(3) is the load-bearing one.** Our measured g1 arm (2,049 keys, one row per m-tile) was **2.97x
g32**, so "just use the row's own list" looks closed — and it is closed *for our m*. Their m is heads,
where the same compaction pads 16/12 = 1.33x. That is the whole reason their engine has no union,
and it is why the four refuted arms (V-slice, M=32, 32-key tile, occupancy) all returned 2–4 % on it: the waste is in the pairing,
not in any test.

**Expected win, arithmetic shown.**

| step | value | source |
|---|---|---|
| key-rows of MMA work per real (row, head), ours at g16 | 6,275 | ledger §1102 table |
| the same, theirs (16/12 padding × 2,049 selected) | 2,732 | `qsa_prompt_attn.cu:22-23` |
| ratio | **0.435x** | — |
| attention family, current Σ | **~7,400 ms** (7,551 minus the post-table warps8/GDN/indexer fixes; still 29 % of Σ) | family table |
| ΔΣ, arithmetic only | **−4,180 ms** | 7,400 × 0.565 |
| ΔΣ, plus the gather kernel that disappears and the staging that replaces it | **−4,200 … −5,200 ms** | gather is 13.8 % of QSA |
| Δmax (rank 0's attention 1,620 → 705) | −915 ms | family table |
| **Δwall = ΔΣ/4 + 0.75·Δmax** | **−1,740 … −1,990 ms** | makespan, §0 |

Wall 12,069.8 → **10,080–10,330 ms (1,586–1,626 t/s)**. Band, not a point: the staging read cost of
the replacement is not measured, and their kernel is 19.03 TF against our 2.63.

**Gate.** This changes which keys land in which 64-key tile, so it is a **KLD arm** (rule 20), not a
digest. The measured precedent is the compaction control: a deliberate reassociation moved 1,379 values
by 1 bf16 ulp, −0.8 % (ledger §1133) — the same class, and it must report KLD.

### D2 · MoE dispatch: per-entry launches → device-side plan + one grouped launch

**What is replaced.** Per-entry host-driven launches → their `plan_kernel` + concatenated operand +
one grouped GEMM per group; per-gathered-row activation quantisation → once per token; dequant-then-bf16
staging → 4-stage `cp.async` + `ldmatrix` + native block-scaled MMA.

**Expected win.** This does not invent a number; it **converts a measured loss into a measured win**:

| term | value | source |
|---|---|---|
| fp4x2 family win on rank 3 (KLD 0.05510, inside the bar) | **−171 ms** | ledger §684 |
| launch-gap term that ate it (+4,265 launches × 118 µs) | **+503 ms** | ledger §684 |
| activation quantiser, no longer per gathered row | **−170 ms** on rank 3 (−466 ms on one card) | ledger §684, §725 |
| **net on rank 3 once the launches are grouped** | **≈ −341 ms of its own device** | arithmetic |
| **Δwall, family at 17 % of moe across four ranks** | **−300 … −600 ms** | moe is 48 % of Σ; 0.17 × 0.48 × 25,237 / 4 ≈ 515 ms before overlap |

It also ships an arithmetic **already spent**: `fp4x2` passed KLD on its first arm (`0.05510`, control
reproduced digit for digit) and is refused today only by launch count. The 3.7x grouped-vs-per-expert
figure in `exec.zig:6229-6236` is the same mechanism measured inside our own tree.

### Unranked, but the largest ceiling — expert fetch de-exposure

Not ranked second because its magnitude is **UNKNOWN**, but it has the **largest ceiling on the
board**: exposed fetch was **2,766 ms = 14 %** of an older 19,643 ms wall, and the one arm that moved
it moved the wall −157.5 ms for a −19 % fetch count. Ranked #3 in §6 with its settling measurement
first.

---

## 4. KEEP: the evidence

| mechanism | why it stays |
|---|---|
| **per-layer placement / split** | The only decision in the campaign that removed a term rather than tuning one: **18,235.6 → 12,489.9 ms, −31.3 %**, with the capacity law explaining all eight warm/cold observations (ledger §412-466). Their `--layer-split auto` is a price model over the same three boundaries; ours is derived from 48 measured rows and the rank's own pool arithmetic, re-derived when the model, topology or context moves. Rule 33's fine-grained unit is *this*, and it is ours |
| **page cache as the residency level** | Pinned DRAM monotone worse at 0/8/38 GiB (19,636 / 20,270 / 21,456 ms); the arena duplicated what the page cache held and made the kernel evict at random (ledger §19, rule 25). This is a measured fact about a 68 GB tier in 62 GB of RAM, not an opinion |
| **the fp4/bf16/int8 arithmetic rungs** | All three built, all three gated, `fp4x2` KLD-spent. The rung is not the problem — the dispatch is. Do not rebuild it |
| **attention tile/warp work already banked** | warps8 **−2.09 % of the wall** byte-identical (9/9 digests, 0 of 196,608 values differ); V `cp.async` −16 % at 48 blocks, correctly held back for the 256-row gate. Real, small, and *last* in order (rule 38) |
| **dense KV arena** | No page-table indirection; attention is compute-bound by 780x, so KV bytes are not the term |
| **CUDA graphs as a non-lever** | Measured at 1,687 ns a launch × ~11,000 launches = **~20 ms a forward**. Recorded so it is not priced again |

---

## 5. UNKNOWN, and the measurement that settles each

| question | the measurement |
|---|---|
| **Is the exposed fetch de-exposable on this box?** — the biggest ceiling (−2,766 ms = 14 % of an older wall; −383 ms measured on rank 1 alone) | **The pacing arm, already specified in the ledger and not yet run** (ledger §578): stagger the four ranks' fetch phases without touching a kernel, and see whether rank 1's 3,991 fetches fall the way the g16 kernel made them fall. Success criterion **written first**: rank 1 under 1,000 fetches and wall under 12,069.8 − 300 ms. If it holds, it is a controller (rule 35's scheduling axis, intra-forward, not concurrency) and it should outrank D2 |
| **Why is the indexer 527 against their 297?** | family time of the three launches at 65,536 blocks. If `indexer_select` dominates, their one-block threshold search replaces it and is KLD-free |
| **Would KV int8/q4_0 buy anything here?** | arena occupancy at 262,144. Only relevant if the arena, not the expert tier, becomes binding |
| **Would a peer share of a chunk's experts pay?** | bytes per chunk × 4.05 GB/s per rank (rule 31) against the fetch it replaces. Our P2P is 0.61x the host link, which is why the answer is probably no |
| **Would the CPU pool pay at a 0.6 share?** | their mechanism is **off** in the configuration we are measured against (`prompt_read.cpp:17` requires `!multi_gpu`) — so it is a design claim from their tree, not a measured result from ours. Measure: the expert family's μs/token against the pool's own rate on this 12-core part, with the pinned-activation hop included |

---

## 6. The two mechanisms to ditch first, ranked by expected wall effect

Ordering is by **expected ms of wall**, and the ms is computed with the §0 model
(`makespan = Σ/4 + 0.75·max`) so the two numbers are commensurable. Neither is a measurement — both
are arithmetic on measured family costs, and both name their gate.

### 1st · attention: drop the batch union, source m from heads, stage K/V in the CTA

- **ΔΣ −4,200 … −5,200 ms** (67 % of score/PV work is masked; key-rows per real (row, head)
  6,275 → 2,732, plus the gather kernel's 13.8 % of QSA)
- **Δmax −915 ms** (rank 0's attention 1,620 → 705)
- **Δwall ≈ −1,740 … −1,990 ms** ⇒ 12,069.8 → **10,080–10,330 ms, 1,586–1,626 t/s**
- **Leverage is the argument for doing it first**: attention is 29 % of Σ and 25 % of the `max`
  rank's device, so it is the only single family large enough to move Σ *and* max at once.
- **Gate:** KLD ≤ 0.05568 (it changes which keys share a 64-key tile). **Not** a digest arm.
- **Why not hill-climb:** four arms on the existing kernel returned 2 %, 4 %, −2.09 % and a −20 %
  union that showed up as a fetch win. Rule 39's corollary, satisfied on our own ledger.

### 2nd · MoE dispatch: device-side tile plan, one grouped launch, per-token quantiser

- **Δwall ≈ −300 … −600 ms** (family −17 % at KLD 0.05510 already spent, *minus* the 503 ms launch
  term that refused it, *minus* the 170–466 ms quantiser)
- **It banks a gated arithmetic for free.** `fp4x2` is the only quality gate this project has spent
  on the expert path and it passed; the refusal was `+1.8 %` of wall at `past 49,152`, which is
  exactly the 503 ms of launch gap.
- **The in-tree proof of the mechanism**: int8 grouped **0.2071 ms/token** vs **0.757 ms/token** in
  the forward, "4.1 µs per block against the grouped launch's 0.55" (`exec.zig:6229-6236`). That is a
  measured 3.7x waiting on a device pointer table, which is what their `copy16_group_kernel` +
  `plan_kernel` are.
- **Gate:** digests first (the pair/down fusion is byte-identical today), then KLD for the rung, which
  is already recorded at 0.05510.

### Then, in this order

3. **Expert fetch de-exposure** — ceiling **−2,766 ms of a 14 %-of-wall term**, one measured arm at
   −383 ms. **Run the pacing arm before building anything** (ledger §578); if it holds, this jumps
   ahead of #2 on expected wall and becomes a controller, which is rule 35's scheduling axis applied
   *within* one forward rather than across requests.
4. **PLE on the `max` rank** — 579 ms of rank 0's device (8.9 %), and rank 0 has **leverage 1.0**, so
   every ms there is a ms of wall. Their mechanism (issue before the embedding, collect before layer 1)
   hides the read behind work we already do. The 579 ms is device arithmetic, so the *gather* term is
   not in it — measure the host staging first, then decide.

---

## 7. What this file does not say

- **It does not say our engine is worse.** Of 24 verdict cells, **8 are KEEP, 11 DITCH and 5 UNKNOWN**, and the two that carry
  the campaign's only term-sized win (per-layer placement, −31.3 %) and its best residency level (page
  cache, measured) are ours.
- **It does not re-derive any measured number.** §0 and §6 are the only arithmetic, and both are
  labelled as such.
- **The per-family table is stale** and its absolutes are not this tree's. Every row that uses it says
  so, and every family the ledger has since improved is marked.
- **Two mechanisms are "theirs" only on paper here**: the CPU pool is off in their own layer-split
  configuration (`prompt_read.cpp:17`), and PDL is not used in their prefill at all. Both are recorded
  as what they are.
- **No arm was run.** Every estimated win above is arithmetic on someone else's measurement and must
  be replaced by an arm before it is quoted as a result (rule 29).
