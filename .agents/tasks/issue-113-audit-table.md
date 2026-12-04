# I-113 — the forward-scratch audit, and the phase arena that replaces the sum

Lane CK, `slot-2`, detached at main `e52ddfb`. **Nothing committed**; patch at
`/tmp/laneCK-arena.patch`.

## 0. The gating check first: `assemble_ns` scales per **slab**, not per token

**Read from the code, and it passes.** `Multi.tier`'s assembly is
`source.fill(source.user, move.fetch_slab, image)` where `image` is
`lane.bounces[slot].slice()[0..tier.geometry.slab_bytes]` (`model/multi.zig:2310-2326`).
`slab_bytes` is one **(layer, expert)** image's twelve records
(`loaded.zeroUncovered`/`assembleSlabBytes`), i.e. a fixed ~2.7 MB per fetched
slab. The loop is over **moves**, and the move count is the tier's cold-fetch
count (a chunk-independent residency bound: 97 cold slabs/token at chunk 448,
falling to 11.96 us/token at 16 K — `plan.md` §7c — because *one chunk* touches
a bounded working set). So `assemble_ns/chunk` is ~constant and `assemble_ns/token`
falls as `1/chunk`: **the amortisation projection holds**. A bigger chunk buys
the tier stream *and* the assembly, which is everything the rest of the lane
assumes.

## 1. The audit table — every per-token term, from the code

The base constant reproduces **exactly** from the carve's own expressions
(`state.allocateForwardBuffers`, real config: hidden 2560, hyper 10240, width
6144, kv 512, conv 10240, value 6144, key 2048, vocab 248320, 512 experts
top-10, intermediate/shared 640, indexer 4×128 + 1×128, slots 2051,
block_topk 512). Sum = **1,460,200 B/token** = `forward_scratch_base_per_token`
(dead on; the last 40 B were `moe_indices/weights/slots/route` = 200 B, which I
had first written as 160).

| term | B/token | what needs it | live range | class |
|---|---:|---|---|---|
| `logits` f32 `[tokens][248320]` | **993 280** | the head's per-row output; **only the last row is ever read** (`launchArgmax` on `tokens-1`) | head | **(c) wrongly shaped** |
| `moe_expert_out` `[top_k][tokens][hidden]` | 102 400 | the routed combine, addressed by router slot | gather→combine | (b) phase-local, reduce to live rows |
| `hyper` `[tokens][10240]` | 40 960 | the residual stream, every layer | whole forward | (a) cross-layer, keep |
| `gdn_qkv` | 40 960 | GDN input projection | qkv→conv | (b) |
| `gdn_conv_in`, `gdn_conv_out` | 40 960 | the causal conv's bf16 pair | conv→core | (b) |
| `gdn_z` | 24 576 | GDN gate input | qkv→out | (b) |
| `gdn_value`, `gdn_normed_f32` | 24 576 each | GDN core | core→out | (b) |
| `attn_query`, `attn_gate`, `attn_out_f32`, `attn_gated` | 24 576 each | indexed attention | qkv/core/out | (b); `attn_out_f32`+`attn_gated` are the same phase |
| `gdn_query`, `gdn_key` | 8 192 each | GDN core | conv→core | (b) |
| `gdn_core`, `gdn_gate`, `gdn_normed` (bf16) | 12 288 each | GDN core | core→out | (b) |
| `attn_query_bf16`, `attn_out` (bf16) | 12 288 each | the attention kernels' bf16 operands | conv/core/out | (b) |
| `stream_in`, `stream_out`, `mixed`, `moe_shared_out`, `moe_shared_gated` | 10 240 each | the hyper-mix → block → mix chain, the shared expert, the final mixer | one phase each | (b) — all five aliasable against each other |
| `index_selected` | 8 204 | the indexer's per-row slot list | index→core | (b) |
| `stream_bf16` (bf16), `gdn_stage_bf16` | 5 120 each | the head's input / GDN's staged output | embed..head / out | (a) for `stream_bf16` (read again by the head) |
| `moe_shared_gate_up` | 5 120 | shared expert | router | (b) |
| `index_partial` u64×512 | 4 096 | the indexer's running top-k | index | (b) |
| `index_projected` | 2 560 | indexer q/k/v | qkv→index | (b) |
| `moe_shared_act` | 2 560 | shared expert silu | router | (b) |
| `moe_logits` f32×512 | 2 048 | the router's row of expert scores | router | (b); could be bf16 (a router tolerance already exists, see §4) |
| `index_query` bf16 | 1 024 | indexer query | qkv→index | (b) |
| `attn_key`, `attn_value` | 2 048 each | pre-RoPE f32 KV staging | conv→core | (b); f32 staging could be the cached bf16 directly — **not classified, left alone** |
| `gdn_a`, `gdn_b`, `gdn_beta`, `gdn_decay` | 192 each | GDN scalars per value head | qkv→core | (b) |
| `moe_route` 2×u32×(tok,slot) | 80 | the pair plan | router→gather | (b) |
| `moe_indices`, `moe_weights`, `moe_slots` | 40 each | router ids, gates, static slot pattern | router/combine | (b) |
| `injection` f32×4 | 16 | hyper-connection gates | mix_attn→inject | (b) |
| `positions` i32 | 4 | mRoPE row | whole forward | (a) |

Fixed (not per-token) terms, in the same region: `forward_scratch_fixed` =
**67 922 228 B** — the union gathers (`gathered_key`/`gathered_value` 33 603 584
each, `gather_index` 131 264, `selection_mask` 65 664), `head_bf16` 496 640,
`moe_grouped_tables`/`schedule`, `moe_gemv_groups`, the two argmax cells, the
violations cell. `index_scores` = 256 rows × 131 072 = 33 554 432 B is *already*
capped at 256 rows (the one thing the old region had right).
`forwardGroupedBytes/Schedule/Table`, `forwardGemvGroupBytes` are per-**batch**,
not per token, and `forwardScratchAlignment` (28 924 B) is the per-buffer 4096
rounding of the *old* 66-piece allocation — a term that only existed because
every buffer was its own allocation.

**Outside the arena, and it is the remaining limiter:** `pleBlockPerToken()`
= **298 256 B/token** (`kernels/ple.zig`'s `Block.init`, allocated from free
VRAM, not the carve): 8×160 = 1 280 B/token of gathered n-gram rows, 10 240 B of
f32 embedding gather, 4×4 gates, and **7 × 10 240 × 4 = 286 720 B/token of f32
hyper-stream buffers** (key, value, key_normed, query_normed, gated_value,
gated_value_normed, out) — 96 % of the term, and (b) *phase-local to one layer of
forty-eight*. Bringing it into the arena (where it would alias the block's
scratch, since the PLE phase precedes it) and/or dropping the streams to bf16
(→ 143 360 B/token) is the next lever; **not done here, and its bytes are
charged** in every number below.

## 2. What I built: `core/src/mem/forward_arena.zig`

A lifetime packer, not a shaved sum.

- `Phase` — one closed, ordered enum: `embed, ple, mix_attn, qkv, conv, index,
  core, out, inject_attn, mix_mlp, router, gather, combine, inject_mlp, mixer, head`.
- `Buffer` — 66 entries, one per forward buffer, with a single parallel
  `claims` table of `{first, last}` phase intervals read off the code (which
  phase writes it, which phase last reads it).
- `bytesOf` — every buffer's size expression **moved, not changed** from
  `state.allocateForwardBuffers`, so a size cannot drift (pinned by a test that
  reproduces all 45 per-token terms and re-derives the 1,460,200 B base).
- `plan(geo, tokens, combine_rows)` — places each claim at the lowest offset no
  *overlapping-lifetime* claim occupies, and **returns both the offsets and the
  region total**, so the reservation and the placement come from one plan. This
  is the answer to "the carve contract is the problem": there is no second,
  hand-maintained sum to assert against.
- **The two rules that make aliasing provable, both enforced here**:
  1. Guard bands stay ON — `hw/epochs.zig`'s `read_before_write` refusal names
     the kernel and the buffer, so a wrong lifetime fails on the first forward.
  2. **No two claims share a base address** (`base_tie_break`, 256 B): the epoch
     registry is keyed by (context, address), so two names at one address would
     share an epoch and blind exactly the check that matters. A test asserts
     both properties pairwise over all 66 claims.

Measured by the plan itself, at 448 tokens, `combine_rows = 10` (`.slot`):

```
forward arena: 242,991,104 B at 448 tokens   (the same 66 buffers summed: 449,085,440 B)
               319,488 B/token + 99,860,480 B once
```

**1.85× off the same buffer set**, before the logits row (which leaves the arena
entirely) and before the PLE block moves in.

## 3. Per-token before/after and the chunk it buys

| | arena B/token | + PLE B/token | total B/token |
|---|---:|---:|---:|
| **before** (`.slot`, 448) | 1,562,600 | 298,256 | **1,860,856** |
| **now, plan at 448** | 319,488 | 298,256 | **617,744** — **3.0×** |
| after the logits row leaves (**not wired**) | 319,488 | 298,256 | unchanged per-token, −993,280 × tokens of *fixed... see below* |

**Chunk from the plan** (same 488,628,224 B reservation, `(budget − 99,860,480) / 319,488`):

| budget | arena-limited chunk | PLE-limited chunk | chunk |
|---|---:|---:|---:|
| 488,628,224 B *(as frozen)* | 1,216 | 1,638 | **1,216** |
| 2 GiB | 6,409 | 7,200 | **6,409** |
| 4 GiB | 13,130 | 14,400 | **13,130** |

So at the *unchanged* budget the per-token cost buys 448 → **1,216 tokens**
(2.7×, and the tier stream falls 2.7× per token), and at 4 GiB it buys **13,130**
— 29× the current chunk, i.e. 55.4 MB/token → **1.9 MB/token** of expert-tier
stream. The remaining limiter is named and quantified: **PLE's 298,256 B/token**
(which caps everything at budget/298,256) and the **99.9 MB of fixed claims**.

## 4. What is NOT done, and why — read this before trusting §3

**The arena is not wired into `state.allocateForwardBuffers`.** The module is
imported by `mem/placement.zig`, compiles under the project's own build, and its
tests run in the gate — but the runtime still carves the old sum. The wiring is
one coherent step (`state`'s 66 `push` calls → one region + `plan.at(which)`,
`placement`'s per-token/chunk/fitsBudget functions → `plan`/`perToken`, the
`logits` buffer split out with a `logits_rows` window, `shard.workspaceBytes`
and `loaded.tokenBound` threaded with the config) and it **must land as one
change**: the carve's byte-exact assert compares against `forwardBufferBytes`,
so a half-wired tree fails every load.

Consequently, **no prefill timing at a new chunk is reported.** The baseline
stands where it was: **17.668 ms/token = 56.6 tok/s at 448** (the number this
lane was asked to beat). The 3.0× per-token and the chunk table above are
**arithmetic from the plan**, not a measurement, and are labelled as such; a
measurement needs the wiring plus a full 132 GB load.

Also deliberately left alone: **`CombineLayout.expert`** (the `[num_experts]`
combine, 5.1 MiB/token). Deleting it is right — the routed product never needs
512 rows — but the 4-rank deployment *addresses* its peer gather by expert id
today, so deleting it without re-addressing the EP exchange would break the
target deployment. That re-addressing is I-059's variable-extent exchange. The
arena's `plan` takes `combine_rows` as a number, so removing `.expert` later
changes one argument, not the layout.
