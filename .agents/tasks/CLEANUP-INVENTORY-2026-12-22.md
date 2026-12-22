# CLEANUP INVENTORY — 2026-12-22 (P0 of `PLAN-cleanup-2026-12-22.md`)

Read-only inventory taken on `lane/w21-inventory` at trunk `9df026a` (lane/w4a8-4x), 2026-12-22.
No GPU, no lock, no source change. Every number below was produced by a scan of the working tree at
that commit; the command that produced each count is named, so any row can be re-derived.

**Base commit note.** Every count in this file is stated **at `9df026a`**. Trunk advanced while the
inventory was being taken: `5335469` merged `lane/w20-drafter` and `c67d9a5` is the 03:55 ledger
entry for it, which moved one branch from the unmerged to the merged column and put the 19
`w20-drafter` `.agents/` files on trunk (§5.2). Nothing else in this document is affected — this
document's own commit is rebased onto the new trunk.

**Headline counts**

| surface | count | note |
|---|---:|---|
| `INFERNO_*` names in `core/src` + `host/src` + `server/src` | **98** | the plan's figure, confirmed exactly |
| … of those that are real env switches | **97** | `INFERNO_Q8_BLOCKED_ENTRY` is a **CUDA macro** in `gemv.cu:6818`, not an env var |
| … of those that are dead (no reader anywhere) | **1** | `INFERNO_COLD_CACHE` — a doc-comment mention of a switch that was never built |
| `INFERNO_*` names across the whole tree (incl. `tools/`, `host/tests/`, docs) | **130** | 32 more, all test/script/doc inputs |
| generated `CORE_VARIABLES` (`host/build.rs` scan) | **71 entries / 65 distinct names** | 6 names are read bare from 2 files |
| hand `FOREIGN_VARIABLES` (`host/src/config.rs:286`) | **71 entries** | |
| **FOREIGN ∩ CORE duplicates** | **38** | all 38 are redundant → P1 delete |
| FOREIGN-only | **33** | 17 core-read via a const literal, 16 host-only |
| `.cu` kernel entry points (`__global__`) | **267** across 12 files | incl. 16 in `model/glue.cu`; 5 have no Zig reader at all → dead |
| Zig `pub fn` referenced only from test blocks (or nowhere) | **229** | 5 of them referenced nowhere at all |
| test-block lines inside `core/src/**/*.zig` | **27,170 of 157,259 = 17 %** | kernel files are 39–50 % test/oracle code |
| `core/src/ref/` (the fp32 oracle) | **8,150 lines / 14 files** | BACKLOG #11's figure, confirmed |
| C ABI `export fn inferno_*` in `core/src` | **76** across 5 files | 41 `model/loaded.zig`, 14 `c_api.zig` (spelled `export fn`, not `pub export fn` — a scan for the `pub` form reports 62), 12 `weights/load_api.zig`, 8 `hw/load_session.zig`, 1 `weights/fp8_verify.zig` |
| … of `loaded.zig`'s 41, model-level (non-sequence) | **25** | **17 of 25 are probe-only** (BACKLOG #11 says "16 of 26" — see §4.2) |
| `loaded.Model` probe surface | **≈ 3,800 lines** | 1,035 `measure*`/`probe*` + 755 type lines + ~576 export lines + oracle helpers |
| `git branch` | **104** local at `9df026a` (1 trunk + **81 merged** + 21 unmerged + 1 this lane) | `w20-drafter` merged since |
| `git worktree list` | **38** (5 prunable, 11 under `/tmp`) | |
| `origin/main` vs trunk | **1,589 commits behind**, 0 ahead | origin's HEAD is the I-039 commit `22e0394` |
| `.agents/**/*.md` | **413 files / 76,293 lines** | 350 under `.agents/tasks/`, 25 notes dirs |

---

## 1. Env-switch inventory

### 1.1 Three sources of truth, and why they disagree

| source | how it is built | size |
|---|---|---|
| `host/src/core_variables.rs` (`CORE_VARIABLES`) | `host/build.rs:136` `write_core_variables` scans `core/src/**/*.zig` for the literal `getenv("INFERNO_` | 71 (name, owner) pairs / **65 distinct names** |
| `FOREIGN_VARIABLES` (`host/src/config.rs:286`) | hand-maintained | **71** |
| `foreign_variables()` (`config.rs:516`) | the union of both, handed to `env_layer().ignore(..)` | 71 + 71 − 38 = **104 distinct** |

The scan matches only the **bare literal** `getenv("INFERNO_X")`. A core switch read through a named
constant — `pub const enable_variable = "INFERNO_DENSE_INT8"; … getenv(enable_variable)` — is
**invisible** to it, which is the whole reason the hand list still exists. Seventeen of the
FOREIGN-only 33 are in that class (§1.4).

### 1.2 The 38 FOREIGN/CORE duplicates (delete candidates: all 38)

`git`-free derivation: `CORE_VARIABLES` names ∩ `FOREIGN_VARIABLES` names.

```
bench               chunk_tokens        dense_f32x_hmma     dense_hmma
dense_int8_mma      dense_int8_mma_staged  dequant_prefill  evict_policy
expert_fuse         expert_mma          fetch_audit         fetch_transport
gemm_fixture        grouped_prefill     hop_depth           hot_policy
hot_slabs           hyper_gemm          hyper_single        hyper_tile
int8_prefill        kernel_audit        kernel_audit_order  kernel_audit_skip
kernel_audit_stride kernel_audit_tokens micro_batch         model_dir
moe_act_dump        moe_act_fixture     pinned_slabs        pool_window
prefetch_ring       prefill_union       route_audit         route_stats
shard_load          split_ranges
```

**All 38 are redundant and can be deleted with no behaviour change.** Proof: the ignore list is keyed
on the *name string*, and every one of the 38 already reaches it through `CORE_VARIABLES`. 36 of them
are read bare only; the remaining 2 (`hyper_single`, `model_dir`) are additionally read through a
const literal, but both **also** have a bare read (`exec.zig:6172`, `shard.zig:3614`) so the generated
scan carries them. The registry tests (`config.rs:1007`
`the_core_s_variables_are_derived_from_the_core_s_source`, and the `unregistered` scan at
`config.rs:935-990`) both pass on the union, so removal is mechanical.

Caveat to carry into P1: several of the 38 hand entries are the **only prose** describing the knob
(e.g. `route_speculative`'s entry carries the W13-A2/W19-A2WARM history). Move that prose to the
reader's doc comment or to a doc table before deleting the entry.

### 1.3 FOREIGN-only: 33 entries, 17 load-bearing

| # | name | why it is in the hand list | verdict |
|---:|---|---|---|
| 1 | `alloc_debug` | core reads it via const (`testing_alloc.zig:28`) | keep |
| 2 | `dense_fp8` | core const (`dense_fp8.zig:57`) + host | keep |
| 3 | `dense_int8` | core const (`dense_int8.zig:66`) | keep |
| 4 | `dense_int8_foldfree` | core const (`dense_int8.zig:83`) + host `ffi.rs:1595` | keep (KLD arm) |
| 5 | `dense_mma` | core const (`gemv.zig:4015`) | keep |
| 6 | `guard_bands` | core const (`buffer.zig:46`) | keep |
| 7 | `head_gather_audit` | core const (`loaded.zig:128`) | keep |
| 8 | `hyper_hc8` | core const (`hyper_hc8.zig:78`) | keep |
| 9 | `hyper_layout` | core const (`elementwise.zig:1100`) | keep |
| 10 | `hyper_read_fused` | core const (`elementwise.zig:1108`) | keep |
| 11 | `indexer_mma` | core const (`attention.zig:231`) | keep |
| 12 | `kernel_audit_host` | core const (`kernel_audit.zig:211`) | keep |
| 13 | `layer_gaps` | core const (`kernel_family.zig:141`) | keep |
| 14 | `probe_repeats` | core const (`bench/main.zig:30`) | keep (probe binary) |
| 15 | `q8_scales_f16` | core const (`dense_int8.zig:110`) + host `ffi.rs:1614` | keep (shipped ON) |
| 16 | `route_profile` | core const (`route_profile.zig:37`) | keep (BACKLOG #9) |
| 17 | `route_speculative` | core const (`exec.zig:2693`) | keep (shipped ON) |
| 18 | `allow_stale` | host `perf/freshness.rs:21` | keep |
| 19 | `core_stamp` | `env!("INFERNO_CORE_STAMP")` — build.rs baked | keep |
| 20 | `decode_ids` | host bin `perfbench.rs:767` | keep |
| 21 | `gpu_locked` | host bin `qualitygate.rs:886` | keep |
| 22 | `live_device` | host `perf/efficiency.rs:2234` | keep |
| 23 | `live_reads` | host `perf/efficiency.rs:2257` | keep |
| 24 | `log` | host `telemetry.rs:25` (the documented `INFERNO_LOG`) | keep |
| 25 | `mtp_draft` | host `engine/drafter.rs:215` | keep |
| 26 | `suffix_draft` | host `engine/drafter.rs:212` | keep |
| 27 | `suffix_min_match` | host `engine/drafter.rs:213` | keep |
| 28 | `context_tokens` | `host/tests/real_pool_split.rs` input | keep (test) |
| 29 | `long_context` | `host/tests/real_quality.rs` input | keep (test) |
| 30 | `natural_chunk` | `host/tests/real_quality.rs` input | keep (test) |
| 31 | `pool_slabs` | `host/tests/real_pool_split.rs` input | keep (test) |
| 32 | `quality_trace` | `host/tests/real_quality.rs` input | keep (test) |
| 33 | `tp4` | `host/tests/real_decode.rs` input | keep (test) |

### 1.4 Names read through a const — invisible to the generated scan

These 17 must stay hand-listed (or the scan must learn the accessor spelling). They are the only
*real* justification for `FOREIGN_VARIABLES`:

`alloc_debug`, `dense_fp8`, `dense_int8`, `dense_int8_foldfree`, `dense_mma`, `guard_bands`,
`head_gather_audit`, `hyper_hc8`, `hyper_layout`, `hyper_read_fused`, `indexer_mma`,
`kernel_audit_host`, `layer_gaps`, `probe_repeats`, `q8_scales_f16`, `route_profile`,
`route_speculative`.

**Recommended P1 form:** widen `host/build.rs`'s `inferno_variables` to accept the
`const X = "INFERNO_Y"` → `getenv(X)` spelling (a ~10-line change to the scanner), then delete the
whole hand array — 71 entries, 38 already redundant and 17 of the rest mechanically derivable. That
leaves **16** genuinely host-only names and one source of truth for every switch the engine reads.

### 1.5 Classification of all 98 names

Class: **A** = shipped knob (the default *is* a shipped mode; the switch exists to opt out or select a
documented alternative) · **B** = arm probe (default off / non-default; measured null, rejected, or an
open experiment) · **C** = instrument (prints counters or dumps, does not change arithmetic) ·
**D** = plumbing / test fixture / doc example · **E** = dead or not a switch.

| name (key) | read at | default | class | note |
|---|---|---|---|---|
| `alloc_debug` | `testing_alloc.zig:28` (const) | off | D | test allocator diary |
| `allow_stale` | `perf/freshness.rs:21` (host) | off | D | I-086 stamp escape hatch |
| `arena_release` | `model/multi.zig:435` | off (`"on"` to arm) | **B** | measured and it **loses**: `=on` at an 8 GiB arena took NVMe reads 53.3 GB → **1,644.7 GB** and failed |
| `attn_decode_split` | `kernels/attention.zig:255` | off | **B** | named in the brief; on/off only, KLD arm (arithmetic order) |
| `bench` | `kernels/moe.zig:7209`, `gemv.zig:342` | present = on | C | kernel bench switch |
| `checkpoints` | `mem/placement.zig:680` | `0` | A | prefix-checkpoint capacity |
| `chunk_tokens` | `weights/shard.zig:2499` | `0` | A | chunk arm |
| `cold_cache` | — | — | **E** | **dead**: one doc comment `multi.zig:2646`; the switch was never built |
| `core_stamp` | `env!` in `perf/freshness.rs:17` | build-baked | D | I-086 |
| `decode_ids` | `bin/perfbench.rs:767` | unset | C | prints the tail rank's argmax sequence |
| `dense_f32x_hmma` | `model/exec.zig:10507` | off | B | I-135 f32-activation tensor-core arm |
| `dense_fp8` | `weights/dense_fp8.zig:57` (const) | **ON** (`=0` opts out) | A | I-094 measured; shipped |
| `dense_hmma` | `model/exec.zig:10477` | **ON** | A | I-133 |
| `dense_int8` | `weights/dense_int8.zig:66` (const) | **ON** | A | Q8_0 dense, shipped 2026-12-06 |
| `dense_int8_foldfree` | `weights/dense_int8.zig:83` (const) | off | B | per-row scale layout, host byte-compares |
| `dense_int8_mma` | `model/exec.zig:10537` | **ON** | A | I-147 |
| `dense_int8_mma_staged` | `model/exec.zig:10607` | **ON** | A | I-147b Q8_1 plane |
| `dense_mma` | `kernels/gemv.zig:4015` (const) | `k32` | A | `int8x16` restores the older tile |
| `dequant_prefill` | `model/exec.zig:10231,10419` | present ⇒ legacy | B | I-123 prefill arithmetic |
| `evict_policy` | `model/multi.zig:2471` | `.mass` | A | victim rule `mass` (default) or `recency` |
| `expert_fuse` | `model/exec.zig:10440` | **ON** | A | fused gate/up + down/scatter |
| `expert_mma` | `model/exec.zig:10248` | `.fp4_two_term` | A | selector `gemv\|bf16\|q8\|fp4`; unset ⇒ the shipped two-term rung |
| `expert_stream` | `model/multi.zig:2658` | off | B | streamed tier; measured to move strictly more bytes on 3/4 ranks |
| `fetch_audit` | `model/multi.zig:4868`, `perfbench.rs:1000` | unset | C | fetch attribution print |
| `fetch_transport` | `model/multi.zig:3390` | copy engine | B | `kernel` = SM copy arm; refuses with a pinned cache |
| `gdn_mma` | `kernels/gdn.zig:374` | `.blocked` | A | |
| `gemm_fixture` | `ref/tests.zig:1426` | unset ⇒ skip | D | I-138 off-the-shelf GEMM oracle fixture |
| `gpu_locked` | `bin/qualitygate.rs:886` | unset | D | legacy lock marker (also `GPU_LOCK_HELD`) |
| `grouped_prefill` | `model/exec.zig:10230,10390` | present ⇒ legacy | B | |
| `guard_bands` | `hw/buffer.zig:46` (const) | **1** | A | I-033; `gate.sh` runs both | 
| `head_gather_audit` | `model/loaded.zig:128` (const) | off | C | I-106 |
| `hop_depth` | `weights/shard.zig:2487` | `2` | A | measured worthless (ring buys nothing) — knob only |
| `host_gap` | `model/exec.zig:321` | off | C | inter-launch gap print |
| `hot_policy` | `weights/shard.zig:2543` | `.even` | A | `demand` (route mass) is the measured alt |
| `hot_slabs` | `weights/shard.zig:2425` | `.preferred` | A | `auto` / exact count |
| `hyper_gemm` | `model/exec.zig:6359` | `.mma` | A | `mma\|gemm\|tiled` |
| `hyper_hc8` | `weights/hyper_hc8.zig:78` (const) | off | **B** | W11-HC8/W12-BUYBACK/W19-HC8FLIP/W19-OPTSET: flip evaluated, **not merged** (REFUTED) |
| `hyper_layout` | `kernels/elementwise.zig:1100` (const) | off | B | conflict-free layout, byte-identical arm |
| `hyper_read_fused` | `kernels/elementwise.zig:1108` (const) | **ON** (since 12-16) | A | `=0` restores the layout block, `=pf` the prefetch variant |
| `hyper_single` | `kernels/elementwise.zig:1093` (const), `exec.zig:6172` | **ON** (shipped since `ef5e0e2`) | A | one-term M=32 hyper block |
| `hyper_single_two_term` | `model/exec.zig:6183` | `layer_index >= hyper_two_term_default_layers` | A | per-layer list |
| `hyper_tile` | `model/exec.zig:6351` | **ON** | A | I-131 |
| `indexer_mma` | `kernels/attention.zig:231` (const) | **ON** | A | tensor-pipe block-score arm |
| `int8_prefill` | `model/exec.zig:10229,10374` | present ⇒ legacy | B | |
| `kernel_audit` | `hw/kernel_audit.zig:129` | unset ⇒ off | C | + 5 sub-switches (`_host`, `_order`, `_skip`, `_stride`, `_tokens`) |
| `kernel_audit_host` | `hw/kernel_audit.zig:211` (const) | off | C | |
| `kernel_audit_order` | `hw/kernel_audit.zig:697` | `120` lines | C | |
| `kernel_audit_skip` | `hw/kernel_audit.zig:138,174` | — | C | |
| `kernel_audit_stride` | `hw/kernel_audit.zig:134,173` | `1` | C | |
| `kernel_audit_tokens` | `hw/kernel_audit.zig:131,172` | `1` | C | |
| `kv_fp16` | `kernels/attention.zig:292` | off | **B** | named in the brief; REFUTED ("stay bf16; env-gated default off") |
| `layer_cost` | `model/exec.zig:612`, `kernel_family.zig:947` | off | C | per-layer device table |
| `layer_cost_skip` | `model/exec.zig:549`, `kernel_family.zig:947` | `0` | C | |
| `layer_family` | `model/exec.zig:627` | off | C | 10-family attribution |
| `layer_gaps` | `hw/kernel_family.zig:141` (const) | off | C | W13-GAP census |
| `live_device` | `perf/efficiency.rs:2234` (host) | unset | C | |
| `live_reads` | `perf/efficiency.rs:2257` (host) | unset | C | |
| `log` | `telemetry.rs:25` (host) | unset | A | documented filter var |
| `log__level` | env layer (`log.level`) | `info` | A | nested TOML key, not a bare var |
| `map_hugepage` | `weights/safetensors.zig:177` | ON (`off` opts out) | A | `MADV_HUGEPAGE` on the mappings |
| `micro_batch` | `weights/shard.zig:2527` | `default_micro_batch_tokens` | A | |
| `model_dir` | 8 sites incl. `load_api.zig:818` | unset | A | the checkpoint directory |
| `model_id` | `host/src/config.rs:1073` | `qwen3.8-flash-next-nvfp4` | A | |
| `moe_act_dump` | `model/exec.zig:11223` | unset | C | writes the two-term gate's activation capture |
| `moe_act_fixture` | `kernels/moe.zig:9822` | unset ⇒ skip | D | reads that capture back (test) |
| `moe_schedule` | `model/exec.zig:10846` | off | C | grouped-schedule trace |
| `moe_span` | `model/exec.zig:540` | off | C | |
| `moe_token_frag` | `model/exec.zig:10322` | **ON** | A | |
| `mtp_draft` | `engine/drafter.rs:215` (host) | `INFERNO_MTP_K` | A | portfolio MTP depth |
| `mtp_dump` | `model/loaded.zig:9798` | unset | C | |
| `mtp_k` | `mem/placement.zig:738`, `drafter.rs:214`, `local.rs:152` | `0` | A | speculation depth |
| `pinned_slabs` | `model/multi.zig:488` | `0` | A | cold-cache slot count |
| `pool_window` | `model/multi.zig:2482` | `window_routes_default` | A | |
| `prefetch_ring` | `model/multi.zig:2560`, `loaded.zig:4484,4492`, `config.rs:466` | `.off` | B | the ring is off and the measured row says it buys nothing |
| `prefill_union` | `model/exec.zig:17410` | `"1"` (**ON**) | A | |
| `probe_repeats` | `bench/main.zig:30` (const) | `1` | D | probe binary |
| `q8_blocked_entry` | — | — | **E** | **not a switch**: a CUDA macro name in `gemv.cu:6818` |
| `q8_head_plane` | `model/exec.zig:10596` | **ON** | A | |
| `q8_scales_f16` | `weights/dense_int8.zig:110` (const), `ffi.rs:1614` | **ON** | A | `=0` selects the f32 scale layout |
| `qsa_attn_rows` | `model/exec.zig:17431` | `"0"` = OFF | **B** | named in the brief; W16-QSAATTN **closed, revivable only bit-identical** (REFUTED) |
| `resident_gib` | `model/multi.zig:521` | `0` | A | |
| `router_hmma` | `model/exec.zig:8059` | **ON** | A | |
| `route_audit` | `model/exec.zig:4360` | off | C | |
| `route_dump` | `model/exec.zig:4363` | off | C | |
| `route_profile` | `mem/route_profile.zig:37` (const) | unset | B | BACKLOG #9, off by default |
| `route_snapshot_audit` | `model/exec.zig:4370` | off | C | |
| `route_speculative` | `model/exec.zig:2693` (const) | **ON** (warm-only) | A | W19-A2WARM: `=0`/`off`/`false` restores the A1 readback path |
| `route_stats` | `model/exec.zig:4355` | off | C | |
| `shard_load` | `weights/shard.zig:4233` + 6 host sites | unset ⇒ off | A | opt-in real load; the server refuses to start without it |
| `slab_fill_workers` | `model/multi.zig:586` | `slab_fill_workers` | A | |
| `split_ranges` | `mem/placement.zig:1720` | `balanced` = **14/12/10/12** | A | `even` or explicit `a,b,c` |
| `suffix_draft` | `engine/drafter.rs:212` (host) | `0` | A | |
| `suffix_min_match` | `engine/drafter.rs:213` (host) | `3` | A | |
| `tier_resident` | `model/multi.zig:454` | off | B | arena covering the whole tier |
| `union_probe` | `model/exec.zig:15924` | unset | C | row-group union width study |
| `vram_reserve_mib` | `mem/placement.zig:88` | — | A | |
| `a__b` | — | — | **D** | doc example of the nesting rule (`config.rs`) |
| `model_dir__x` | — | — | **D** | doc example: nested keys under a foreign name still refuse |

**Class totals (97 switches + 2 doc examples + 1 macro = 98):** **A 45 · B 16 · C 26 · D 9 · E 2**.
Of the 16 arm probes, **4 have a closed negative verdict** (`hyper_hc8`, `kv_fp16`, `qsa_attn_rows`,
`prefetch_ring`) and 1 (`route_profile`) is a deferred BACKLOG item; the rest are older rungs of a
ladder whose default has moved on (`int8_prefill`, `grouped_prefill`, `dequant_prefill`,
`dense_f32x_hmma`, `dense_int8_foldfree`, `attn_decode_split`, `hyper_layout`, `fetch_transport`,
`expert_stream`, `arena_release`, `tier_resident`).

### 1.6 The brief's six named probes — verdicts

| switch | default | measured verdict | recommendation |
|---|---|---|---|
| `INFERNO_QSA_ATTN_ROWS` | `"0"` off | W16-QSAATTN: kernel 4.7× faster but **1-ulp arithmetic** flips ids → cold fetches; `mtp_verify` ids RED. Closed, "revivable only as a bit-identical rows attention" | **keep, documented as closed** (a revival needs the switch) |
| `INFERNO_ATTN_DECODE_SPLIT` | off | KLD arm (`on\|off` only), 10 of 6,144 bf16 outputs move at a 2,049-key selection | **keep** as a documented arm |
| `INFERNO_KV_FP16` | off | REFUTED: keep bf16 by operator decision; frees 0.80 GiB/card | **keep, documented** — the KV decision is reversible only through it |
| `INFERNO_HYPER_HC8` | off | 4 lanes measured; flip **not merged** (served A −23 % via draft acceptance, W19-HC8FLIP) | **keep** — W20-HC8FIX is live against it |
| `INFERNO_ROUTE_SPECULATIVE` | **ON** | shipped default (warm-only); `=0` restores the A1 readback | **ship knob, keep + document default** |
| `INFERNO_Q8_SCALES_F16` | **ON** | shipped (W13-STACK B-RN fix); `=0` selects f32 scales | **ship knob, keep + document default** |

### 1.7 Two switches the docs cite that are not on trunk

`INFERNO_PDL_ATTR` and `INFERNO_WALK_GRAPH` are described in
`.agents/tasks/REFUTED.md:53` and `NIGHT-LEDGER-2026-12-17.md:2413` as default-OFF switches that
exist in the code. **Neither name occurs anywhere in `core/src`, `host/src`, `server/src` or
`tools/` on trunk.** They live on the unmerged branch `lane/w19-graph2` (657 insertions across
`hw/kernel.zig`, `hw/graph.zig`, `kernels/ple.zig`, `model/exec.zig`).

Decision needed (P3): land the switches (REFUTED says the PDL attribute measures **−0.193 ms/token,
ids identical** and is "left behind a switch") or drop the branch and strike the two names from
REFUTED/ledger. Right now a reader who tries either variable gets a silent no-op.

---

## 2. Dead code

### 2.1 Zig declarations referenced nowhere (5)

`grep` for each name in `core/src`, `host/src`, `server/src` returns only the definition:

| file:line | decl | lines |
|---|---|---:|
| `core/src/hw/epochs.zig:428` | `pub fn epochOf(pointer) ?Epoch` | 15 |
| `core/src/hw/epochs.zig:459` | `pub fn labelIn(scope, pointer) ?[]const u8` | 14 |
| `core/src/kernels/attention.zig:357` | `pub fn selectionMaskWords(count) u32` | 7 |
| `core/src/kernels/moe.zig:4434` | `fn fillExactGate(values, variant)` | 18 |
| `core/src/weights/shard.zig:126` | `pub fn workspaceBytes(chunk_tokens) u64` | 8 |

Total **62 lines**. Separately, **229** `pub fn`s are referenced **only** from `test` blocks — almost all
of them are the gate harness itself (`check*`, `testAddress`, `slabPattern`, …) and belong to the tests,
not to production. The exact list is reproducible with the scan in §2.3.

### 2.2 `.cu` kernel entry points with no Zig reader (5 dead)

267 distinct `__global__` entry points across 12 `.cu` files (11 under `kernels/`, plus
`core/src/model/glue.cu` with 16 — a kernel source that lives under `model/`); a name with **zero**
non-comment occurrences in
`core/src/**/*.zig` is never launched (the cubin is loaded by symbol name, so a string literal would
count):

| file:line | kernel | note |
|---|---|---|
| `core/src/kernels/attention.cu:2380` | `indexer_group_topk_compact` | superseded by `indexer_select` |
| `core/src/kernels/expert_int8_mma.cu:550` | `expert_int8_mma_gate_up_batch` | batched form of a rung the ladder left behind |
| `core/src/kernels/expert_int8_mma.cu:598` | `expert_int8_mma_down_batch` | same |
| `core/src/kernels/gemv.cu:6646` | `gemv_q8_quantize_rows_blocked_bf16` | blocked Q8 quantiser, bf16 source |
| `core/src/kernels/gemv.cu` | `gemv_q8_quantize_rows_blocked_f32` | blocked Q8 quantiser, f32 source |

Deleting them removes nvcc work and cubin bytes with no reachable change. **Gate: digest ×2
(`dc85c99fe0092e4d`) + `zig build test-cpu`**, because the cubin table is regenerated.

### 2.3 Kernel Zig files are 39–50 % test/oracle code

Measured (top-level `test` block lines + `fn check*` lines over the file):

| file | total | `test` blocks | `check*` fns / lines | test share | `launch*` fns / lines |
|---|---:|---:|---:|---:|---|
| `kernels/gemv.zig` | 14,717 | 2,588 (54 tests) | 39 / 4,744 | **50 %** | 66 / 3,890 (26 %) |
| `kernels/moe.zig` | 11,631 | 3,334 (30) | 12 / 1,507 | **42 %** | 30 / 1,781 (15 %) |
| `kernels/attention.zig` | 7,739 | 828 (29) | 27 / 2,221 | **39 %** | 0 / 0 (launchers are methods) |
| `kernels/elementwise.zig` | 7,419 | 2,530 (29) | 6 / 618 | **42 %** | 30 / 1,645 (22 %) |
| `model/exec.zig` | 17,774 | 465 (9) | 0 | 3 % | — |
| `model/loaded.zig` | 17,143 | 594 (9) | 3 / 83 | 3 % | — |
| `model/multi.zig` | 7,361 | 1,454 (32) | 0 | 20 % | — |

Whole tree: **27,170 of 157,259 Zig lines (17 %)** are inside top-level `test` blocks. This is the real
mass a `src/tests/` split would move; the P2 plan does not list it and probably should not (Zig's
`test { _ = @import(...) }` conventions in `c_api.zig` make it work), but it is worth recording that
**half of `gemv.zig` and `elementwise.zig` is not production code**, which is why those files look
unmanageable in the seam map.

### 2.4 Kernel launcher boilerplate (the P2.4 target)

| file | `launch*` functions | lines | share |
|---|---:|---:|---:|
| `kernels/gemv.zig` | 66 | 3,890 | 26 % |
| `kernels/elementwise.zig` | 30 | 1,645 | 22 % |
| `kernels/moe.zig` | 30 | 1,781 | 15 % |
| `kernels/gdn.zig` | 7 | 408 | 10 % |
| `kernels/attention.zig` | 0 (methods on `Attention`) | — | — |

Each `Kernels` struct (one per family: 8 structs) repeats the same `kernel.Function` field +
`load()`/`unload()` sequence; `gemv.zig`'s `Kernels` is 323 lines (`:496-818`) of fields and its
`load()` is a chain of `kernel.function(library, "<name>")` calls. That is the single largest
mechanical dedupe in the kernel tree (one registration table generated from the cubin symbol list).

### 2.5 Rust side

| finding | count | verdict |
|---|---:|---|
| `#[allow(dead_code)]` in `host/src` + `server/src` | **4** | 3 in `engine/local.rs`, 1 in `load/abi_generated.rs` |
| `pub fn` referenced nowhere but its own definition | 3 | `perf/mod.rs::default_relative`, `tokenizer.rs::from_inner`, `vision/decode.rs::decode_url` |
| clippy `-D warnings` | — | `gate.sh:181` runs it, so **private** dead code cannot survive; `pub` items are never flagged — the residue above is invisible to the gate |

**The one real Rust dead layer: the I-15 engine C ABI (≈ 440 lines).**

| file | lines | state |
|---|---:|---|
| `host/src/engine/zig.rs` (`ZigEngine`) | 293 | implements `Engine` over `inferno_core_init/submit/cancel/metrics/set_token_cb/shutdown/version` |
| `host/src/engine/ffi.rs` | 83 | declares that ABI |
| `host/src/engine/ffi_absent.rs` | 62 | the "not implemented" fallbacks, selected by `cfg(inferno_core_abi_absent)` |

`host/build.rs:236` sets `inferno_core_abi_absent` whenever the archive does not export
`inferno_core_*`. **It never does** — `core/src/c_api.zig` exports `inferno_model_open`,
`inferno_seq_step`, … and no `inferno_core_*` symbol exists in `core/src`. So `--engine zig` is a
config value that can only fail, and `ZigEngine` is dead in every build. The live engine is
`LocalEngine` (`engine/local.rs`, 3,846 lines) through `host/src/load/ffi.rs`.

Recommendation: **delete `engine/zig.rs` + `engine/ffi.rs` + `engine/ffi_absent.rs`, the
`EngineKind::Zig` variant, its `--engine zig` CLI value, and the `defines_engine_abi` branch of
`build.rs`.** Risk: low (no caller can succeed today), but it touches `server/src/server.rs:115` and
the README's config table. If the operator wants the ABI kept as an aspiration, the alternative is a
one-line `TODO` removal note in `BACKLOG.md` — but a dead config value that promises an engine is
worse than an absent one.

`host/src/engine/mock.rs` (164 lines) is **live, keep**: constructed at `server/src/server.rs:250`
(`--engine mock`), 3 times in `server/tests/integration.rs` and once in `server/tests/tool_calls.rs`.

### 2.6 `tools/` orphans

25 entries (21 files + 4 directories). Nothing in `tools/` is broken, but these have **no other
reference in the tree**:

| file | refs in tree | note |
|---|---:|---|
| `tools/four-slice-fetch.cu` | 0 | self-documented build+run header; the fetch ceiling probe |
| `tools/off-the-shelf-gemm-probe.cu` | 0 | I-138 fixture probe |
| `tools/mma-peak-probe.cu` | 1 (`.agents/design/mma-sm120-nvfp4.md:151`) | keep — cited in a design doc |
| `tools/bench/*.cu` (49 files) | 4 with 0 refs: `gdn_gate_norm_shape.cu`, `indexer_topk_shape.cu`, `moe_gather_check.cu`, `widen_cost.cu` | bench probes, one-shot arms |
| `tools/concurrency/*`, `tools/mtp/*` | scripts, not referenced from `gate.sh` | one-shot campaign scripts |

Nothing in `tools/` is invoked by `tools/gate.sh` except `invariants.py` (structural invariants) and
`gpu-lock.sh` as the wrapper. Recommendation: leave `tools/bench/` (it is the arm record), move the 3
orphan probes to `tools/bench/`, or delete if the operator prefers a smaller tree — low priority, no
gate needed.

### 2.7 Modules by reachability

Every `core/src` module has at least one importer. The ones whose only importer is a `test {}`
block or a build-script root are the probe/harness surface; the instrument modules are listed beside
them because they are the ones a `src/` split has to decide about:

| module | lines | reachable from | note |
|---|---:|---|---|
| `hw/bench.zig` | 1,075 | `c_api.zig:469` **inside a `test {}` block** | the hardware probe binary root; `core/build.zig:44` builds it |
| `bench/main.zig` + `bench/report_*.zig` + `bench/stability.zig` | 1,621 | `core/build.zig:39` | probe binary |
| `kernels/fp4_mma_probe.zig` | 311 | `kernels/gemv.zig:5234` **inside a `test {}` block** | device probe kernel |
| `src/attn_tests.zig` | 12 | `core/build.zig:218` (`zig build attntest`) | a one-line test root |
| `abi_main.zig` (150), `weights/manifest_main.zig` (80) | 230 | `core/build.zig:61,94` | build-step roots |
| `hw/kernel_audit.zig` | 922 | `model/exec.zig` (instrument) | keep, but it is instrumentation in the hot path |
| `hw/kernel_family.zig` | 1,094 | `model/exec.zig` (instrument) | same |
| `mem/route_profile.zig` | 315 | `mem/placement.zig` (BACKLOG #9) | off by default |
| `model/tiny_check.zig` (893), `runtime_check.zig` (633) | 1,526 | test blocks | gate harness |

---

## 3. Hotspot seam map

Method: top-level decls + method line ranges per file. "Seam" = a contiguous block whose removal or
move leaves the file compiling with only re-export edits.

### 3.1 `core/src/model/exec.zig` — 17,774 lines, 144 top-level decls, `Model` = 14,443 lines

| lines | block | responsibility |
|---|---|---|
| 1–152 | header + `Timings` | module doc, imports of 31 modules |
| 153–172 | `layer_cost_rows` | instrument sizing |
| 173–349 | `HostGap` (+ `hostGapRequested`) | **instrument** |
| 350–552 | `MoeSpan` (+ `moeSpanRequested`, `moeSpanSkipRequest`) | **instrument** |
| 553–654 | `mtp_k_max`, `mtpRowsMax`, `hyper_two_term_default_layers`, `layerCostRequested`, `layerFamilyRequested` | knob readers |
| 655–799 | `RouteDump`, `RouteStats`, `RouteLayerRow`, `RouteAudit`, bit helpers | **route instrumentation types** |
| 800–954 | `Bf16Matrix`, `Fp8Matrix`, `Q8Matrix`, `Hc8Matrix` | weight views |
| 955–1122 | `Weight` | one weight's kernels + shape |
| 1123–1353 | `WeightBlock`, `BlockKind`, `HcMix`, `HcWeights`, `Matrix`, `LoadedTensor`, `manifest_role_max` | layout types |
| 1354–1937 | `LoadedKind`, `HcBlock`, `LayerProbe`, `LoadedParams`, `LoadedLayer`, `LoadedMixer`, `Draft*`, `Loaded` | **the loaded-graph descriptor** |
| 1938–2121 | `Weights`, `HeadStats`, `HeadError`, `Head` | head |
| 2122–2476 | `alignTo4096`, `embeddingRow`, `launchBf16Rows`, `toF32`, `bf16ToF32` + 3 tests | helpers |
| 2446–2896 | `ExpertSlice`, `Cluster`, `StageLeg`, `HeadBand`, `Stage`, route-status strides, `HyperForm` | **layer-split stage + head-band** |
| **2897–17339** | **`Model`** | 297 methods, see below |
| 17340–17449 | `selectedExpert`, `inRange`, `selectionCount`, `selectionsNest`, `unionPrefillEnabled`, `qsaAttnRowsEnabled` | selection helpers |
| 17450–17774 | `guardWalkOver` + 9 tests | guards |

`Model`'s own method blocks (offsets inside 2,897–17,339):

| lines | block | seam |
|---|---|---|
| 2897–3318 | fields, `decodeForm`, `fixture`, `loadedSource*`, `headMatrix` | init types |
| 3319–3517 | `initLoaded` | **init (loaded)** |
| 3518–4471 | `initOnDevice` + the nine allocators (`allocateFinitenessMask`, `allocateHyperScratch`, `allocateHyperMirror`, `widenHyperMixHc8`, `allocateDraftScratch`, `allocateRouterCounter`, `allocateRopeTables`, `fillRopeTables`, `openPle`, `openPleLoaded`, `allocateHostScratch`) | **state allocation** |
| 4472–4703 | `reset`, `forward`, `forwardSlice`, `loadEmbedding` | **forward entry** |
| 4704–4866 | `forwardLayers`, `forwardLayerWalk` | **forward walk** |
| 4867–5230 | `attachStage`, `awaitHandoffRoom`, `selectResidual`, `receiveResidual`, `retireIncoming`, `issueIncomingCopy`, `pumpIncomingHop`, `sendResidual` | **layer-split hop** (a clean seam: only `forwardLayerWalk` calls in) |
| 5230–5614 | `layerFinite`, `beginFiniteness`, `recordLayerFiniteness`, `finishFiniteness`, `readRouteSpecStatus`, `bookRouteSpec`, `routeSpecArmed`, `captureRouteState`, `reportRouteSnapshotAudit`, `retryRouteSpec`, `firstNonFiniteLayer` | **A2 route speculation + finiteness mask** (seam) |
| 5615–6030 | `runLoadedLayers`, `runMixerBlock`, `runPleBlock`, `runPleBlockCaptured`, `embedIds`, `uploadPositions`, `forwardLayer`, `capture`, `runPle` | **per-block dispatch** |
| 6031–6632 | `hyperMix`, `hyperMixFixture`, `hyperShape`, `hyperMixLoaded`, `hyperSingleForLayer`, `launchHyperMixLoaded`, `hyperTiledEnabled`, `hyperFormSetting`, `inject`, `mixerBlockOutputIsBf16`, `moeInjectionRidesInCombine`, `attnInjectionRidesInOutProj`, `moeInjection`, `forwardMixer` | **hyper-connections** (seam) |
| 6633–7337 | `forwardHead`, `forwardHeadBand`, `rerunHeadBand`, `forwardHeadBandSplit`, `forwardHeadBandStage`, `forwardHeadBf16`, `loadEmbeddingBf16`, `loadEmbeddingLoaded` | **head + head bands** (seam) |
| 7370–8051 | `runLoadedBlock`, `runLoadedAttention`, `indexerSlots`, `reset*`, `runLoadedLayer/Embed/Mix`, `runLoadedInject` | **loaded block dispatch** |
| 8052–8451 | `routerHmmaEnabled`, `routerRunsBf16`, `routerIsPlainBf16`, `loadedRouterRowTopk`, `loadedRouterRowsTopk`, `loadedRouter`, `loadedSharedExpert`, `combineLoaded`, `moeBlockLoaded`, `runLoadedMoe` | **router + shared expert** |
| 8452–9106 | `routeTermsHold`, `deviceRouteEligible`, `moeRoutedDevice`, `moeRoutedDeviceRows`, `moeBlockRouted` | **device route** |
| 9107–9613 | 16 `observe*`/`print*`/`markRoute`/`routeMatches` | **route instrumentation (seam: pure printing)** |
| 9614–9984 | `moeRoutedStaged`, `moeRoutedSlab` | staged/slab route |
| 9985–10636 | `planRoutedPairs`, `prepareTokenFragment`, `routedPrefillPath`, `expertMmaTerms`, `defaultExpertMma`, `expertMmaSetting`, `legacyExpertMma`, `tokenFragmentEnabled`, `int8PrefillEnabled`, `groupedPrefillEnabled`, `dequantPrefillEnabled`, `expertFuseEnabled`, `denseHmmaEnabled`, `denseF32xHmmaEnabled`, `denseInt8MmaEnabled`, `q8HeadPlaneEnabled`, `denseInt8MmaStagedEnabled` | **the prefill ladder's selectors (seam: 17 `*Enabled` fns, 560 lines)** |
| 10637–10891 | `planGroupedSchedule`, `traceMoeSchedule`, `moeScheduleTraceEnabled`, `recordGroupedEntry` | grouped schedule |
| 10892–11497 | `groupedBatchProducts`, `actDumpDirectory`, `dumpActivationPlane`, `dumpMoeActivation`, `dumpMoeGateUp`, `groupedBatchProductsDequant` | **grouped batch + activation dumps** |
| 11498–12316 | `routedExpertSlabRows`, `prepareInt8Activations`, `routedExpertSlabInt8`, `routedExpertSlabGrouped`, `routedExpertSlabGroupedRows`, `slabGemvRows`, `routedExpertRow` | **routed expert products** |
| 12317–12459 | `sharedGateUp` | shared expert |
| 12460–13561 | `denseF32*`, `denseFp8F32x`, `denseQ8F32x`, `q8PlaneFits`, `launchQ8F32xStaged`, `quantizeQ8Plane*`, `q8StagedTileServes`, `projectQ8*`, `launchQ8Bf16Staged`, `launchQ8F32x`, `launchFp8F32x` | **dense path** (seam) |
| 13562–13738 | `runLoadedMoeShared`, `runHeadOnly`, `checkConfigAgrees`, `project` | |
| 13739–14075 | `moeBlock`, `sharedExpert`, `selectedExperts`, `routedExpert`, `routedExpertMatrices`, `attentionBlock` | **generic (fixture) block walk** |
| 14076–14329 | `seedDraft`, `draftStep`, `draftMoe` | **draft (seam: 254 lines, self-contained)** |
| 14330–15408 | `attentionBlockLoaded`, `projectQHeads`, `checkQHeadBuffers`, `projectRows`, `projectBlock`, `attentionOutputLoaded`, `attentionBlockFixture`, `attentionFeed/ReturnToCompute`, `castKvRows`, `ropeAndCache`, `indexer`, `attend` | **indexed attention** (seam) |
| 15409–16238 | `attendByBatch`, `unionListsFirst`, `downloadUnionLists`, `attendBatch`, `attendUnion`, `tileLists`, `buildUnion`, `attendRow`, `gatherRow`, `attentionOutput` | **union/batch attention** (seam) |
| 16239–17044 | `gdnBlock`, `gdnBlockLoaded`, `projectBf16Rows`, `projectBf16Activations`, `widenStage`, `projectGdnQkvZ`, `projectQ8Bf16RowsPlane`, `gdnBlockFixture` | **GDN** (seam: 800 lines) |
| 17045–17339 | `attentionShapes`, `diagnoseReproducibility` | diagnostics |

**Recommended split of `exec.zig` (P2.2), in dependency order:**
1. instruments (`HostGap`, `MoeSpan`, all `observe*`/`print*`, 173–552 + 9107–9613) → `model/exec_instrument.zig`
2. the 17 ladder selectors (9985–10636) → `model/exec_select.zig`
3. hop (4867–5230) + finiteness/route-spec (5230–5614) → `model/exec_stage.zig`
4. hyper (6031–6632) + head (6633–7370) → `model/exec_hyper.zig`, `model/exec_head.zig`
5. attention (14330–16238), GDN (16239–17044), dense (12460–13561), MoE products (11498–12316)
6. draft (14076–14329) → `model/exec_draft.zig`

### 3.2 `core/src/model/loaded.zig` — 17,143 lines, 213 top-level decls, `Model` = 10,482 lines

| lines | block | responsibility |
|---|---|---|
| 1–380 | header, imports, `code_*`, `Model` handle re-export | |
| 381–719 | `MoeReport`, `ColdSlabReport`, `TierSlabReport`, `ForwardReport`, `PrefillLimits`, `SequenceOpenReport`, `BlockBytes`, `SequenceStepReport`, `SequenceVerifyReport`, `SequenceDraftReport` | **C ABI report records** (of which 3 are probe-only) |
| 720–1252 | `Matrix`, `LayerTensor`, `TensorReport`, `BlockReport`, `PhaseReport`, `LayerTotalReport`, `MixerReport`, `PleReport`, `AttentionReport` | more report records (8 probe-only) |
| 1253–1400 | `AttentionHost` | oracle scratch |
| 1573–1699 | `PleOracle` | oracle |
| 1772–1899 | `LayerArena` | arena for the oracle |
| 1950–1980 | `Stats` | |
| **2231–12712** | **`Model`** | 183 methods, see below |
| 12736–13305 | `Binder` | **tensor→handle binding (the plan/load seam)** |
| 13306–13487 | `draftTensor`, `placeDraftProjection`, `draftLoaded`, `WidenedAttention`, `fillRope`, `selectionAgreement` | |
| 13488–13808 | `fnvFold`, `selfAttnKind`, `isStaged`, `stagedSlot`, `isParameter`, `hcKinds`, `aroundKind`, `pleKind`, `gdnKind`, `sameTensor`, `isBoundRole`, `matrixCols`, `valueCount` | **role classification** |
| 13809–13901 | `ProbeScratch`, `fillProbe`, `roundBf16` | **probe** |
| 13902–14093 | `relativeRms`, `compactBlockColumns`, `copyRankColumns`, `subtractRankColumns`, `columnRms`, `allFinite`, `dotRow`, `headError` | oracle math |
| 14094–14212 | 2 tests | |
| 14213–14331 | `sameVisit`, `reportVisit`, `checkTensor`, `verifyCopies` | **copy verification (load)** |
| 14332–14632 | `viewOf`, `bf16ViewOf`, `fp8ViewOf`, `q8ViewOf`, `hc8ViewOf`, `hcMixViewOf`, `weightViewOf`, `headBandData`, `sliceHead` | weight views |
| 14633–14716 | `setCurrent` | |
| 14717–14909 | the **sequence slot pool** (`SequenceSlot`, `sequence_slots`, `sequenceCell`, `liveSequence`, `freeSequenceSlot`, `claimSequenceSlot`, `releaseSequenceSlot`, `issueSequenceCell`, `orphanSequences`) | **sequence handle table (seam)** |
| 14910–16279 | **the C ABI block** (41 `pub export fn`) | **seam** |
| 16280–16540 | `setCurrentFor`, `snapshotError`, `checkpointError`, `kvRowBytes`, `indexRowBytes`, `indexedLayersOf`, `kvBlockOf`, `kvRowsBytesOf`, `copyKvRowsOf`, `copyKvRangeOf`, `codeFor` | error/code mapping |
| 16541–17143 | 9 tests | |

`Model` method blocks (offsets inside 2,231–12,712):

| lines | block | seam |
|---|---|---|
| 2398–3444 | `open`, `joinHeadCluster`, `connect`, `connectStage`, `openHopOverlap`, `closeHopOverlap`, `enablePeer`, `bufferView`, `gatherHead`, `gatherDense`, `prepareExperts`, `gatherExperts`, `openPle`, `checkHeadTable`, `pinnedScale`, `openForward` | **plan / connect / open** |
| 3616–3731 | `deinit` | |
| 3732–4179 | `bind`, `forwardWeight`, `allocate`, `runHead`, `widenView/Param/Vector/Tiled` | **bind + widen** |
| 4180–4298 | `runGdnBlock`, `blockRows`, `firstRow`, `blockRelRms` | **probe** |
| 4299–4437 | `runPhases` | **probe** |
| 4438–5793 | `openTier`, `evictionMass`, `arenaSlotAddress`, `fillTierSlab`, `releaseTierSlab`, `assembleSlab*`, `coversTier`, `countZero`, `zeroUncovered`, `readF32`, `packedMatrix`, `dequantRows*`, `emptyMoeWeights` | **tier materialisation** |
| 5794–7782 | `routeProfileWriter`, `uploadPinned`, `runMoeRouted` | route profile + MoE |
| 7963–8016 | `reset`, `resetState`, `runForwardLoaded` | **reset** |
| 8017–8536 | `runForwardIds` | **forward (the live path)** |
| 8537–8760 | `printLayerCostRow*`, `printLayerCostTotal`, `printLayerCostFamilies` | **instrument** |
| 8760–9424 | `openSequence`, `prefillIds`, `stepSequence`, `verifySequence`, `seedDraft`, `draftStep`, `snapshotView`, `reserveVerifyRowPoints`, `restoreRow`, `ownedLayersForRestore`, `sequenceDigest`, `releaseVerifyRowPoints`, `routeSpeculativeRequested`, `reserveRoutePoints`, `releaseRoutePoints`, `invalidateSequence` | **sequence / draft / verify (the production push surface)** |
| 9425–9793 | `checkpointView`, `reserveCheckpoints`, `createSequenceCheckpoint`, `captureSequenceCheckpoint`, `restoreSequenceCheckpoint`, `appendSequence`, `kvBlock`, `exportKvRows`, `importKvRows` | **checkpoint (seam)** |
| 9794–9947 | `dumpMtpProbe`, `tierSlabProbe` | **probe** |
| 9948–10206 | `digestBytes`, `widenLayerWeights`, `widenHyper`, `fillHyperBefore`, `dequantSelected` | widen |
| 10207–11368 | `measureMixer`, `widenWhole`, `measureLayerTotal`, `measurePle`, `downloadPlePhases`, `measurePlePhases`, `pleProjectPhases`, `pleIdMismatches`, `pleOracleNormConv`, `gatherOracle`, `measureLayerPhases`, `measureMoEDetails`, `localiseRoutedToken`, `selectedUnion`, `oracleMoeInput`, `measureLayerTotalRms`, `addDistinct` | **`measure` harness (seam, 1,162 lines; the remaining oracle helpers run to 12632)** |
| 11369–11599 | `coldSlabProbe`, `dequantDirect`, `hcOracle` | **probe/oracle** |
| 11598–11904 | `incrementOracle`, `routerOperand`, `routerOracle`, `sharedWeights`, `sharedOracle`, `sharedOracleValues`, `measureShared` | **oracle** |
| 11905–12214 | `widenIntoAlloc`, `injectionIncrement`, `downloadWidened`, `download`, `measureAttention`, `widenAttentionWeights` | **probe + widen** |
| 12215–12475 | `runAttentionBlock`, `resetAttentionBlock`, `resetGdnBlock`, `gdnOracleValues`, `gdnOracleOn`, `widenInto` | **probe/oracle** |
| 12476–12632 | `probeLayer`, `probeTensor`, `probeMatrix`, `probeParameter` | **probe (seam, 157 lines)** |
| 12633–12711 | `dotRows`, `planMode`, `mappingRows`, `release` | |

**Split order for `loaded.zig` (P2.1/P2.2):**
`measure`/probe/oracle (10207–12632 + report types + `ProbeScratch`) → `model/loaded_measure.zig`;
the C ABI block (14910–16279) → `model/loaded_abi.zig`; the sequence table (14717–14909) →
`model/loaded_sequence.zig`; then the binder (12736–13305) → `model/loaded_bind.zig`.

### 3.3 `core/src/kernels/gemv.zig` — 14,717 lines

| lines | block | share |
|---|---|---|
| 1–415 | imports, arg structs (`F32Group`, `F32GroupPair`, `F32GroupPairRows`, `F32GroupRows`, `Fp8BlockGroup*`, `DraftExpertPointers`) | small |
| 416–495 | `Shape` | |
| 496–818 | `Kernels` (registration) + `load`/`unload` | 323 lines |
| 819–4013 | **the launchers** (naming: `launchGemvNvfp4*`, `launchGemvFp8*`, `launchGemvQ8*`, `launchGemvBf16*`, `launchGemvDraft*`) | the bulk |
| 4013–4070 | `DenseMma` selector (`dense_mma_variable`) | |
| 4071–6847 | the remaining launchers (`launchGemvQ8RowsMmaStagedF32x` …) | |
| 6848–14717 | **tests + `check*` harness (54 tests + 39 `check*` fns = 7,332 lines)** | 50 % of the file (the 7,870-line tail) |

Seam: everything from 6848 on is test code and can move to a `tests/` payload behind the existing
`c_api.zig` merged import list with no production edit.

### 3.4 `core/src/kernels/moe.zig` — 11,631 lines

| lines | block | note |
|---|---|---|
| 1–321 | imports, arg structs | |
| 322–1170 | 3 tests | |
| 1181–1281 | `Kernels` | |
| 1675–1869 | `RouteResolve` + `launchRouteResolve` | **route resolve (seam)** |
| 2350–2845 | `ExpertWeights`, `launchGroupedGemmInPlace`, `launchGroupedGemmInPlacePair`, `launchGroupedDequantHmma` | **grouped GEMM (seam)** |
| 3520–3974 | **`Stage`** (455 lines: `plan`, `runShared`, `runSharedTensorCore`, `runSharedExactFfma`, `runDispatch`, `runRouted`, `runCombine`, `run`) | **the one structured block in the file** |
| 4791–4899 | `runExact` | |
| 5597–6007 | `Session` | |
| 6741–6994 | `InPlaceAb` | |
| 9238–9472 | `EpStage` | |
| 9688–9798 | `measureActivationTerms` | instrument |
| 10009–10363 | `RouteFixture` | test fixture |
| rest | 30 tests + `check*` (3,334 + 1,507 lines) | 42 % |

### 3.5 `core/src/kernels/attention.zig` — 7,739 lines

| lines | block |
|---|---|
| 231 | `scores_variable` (`INFERNO_INDEXER_MMA`) |
| 403–620 | `Shapes` + `Kernels` |
| 638–805 | `RopeTableArgs`, `RopeApplyArgs`, `IndexerArgs`, `PrefillArgs`, `PrefillRowsArgs`, `DecodeArgs` |
| 806–1898 | **`Attention` (1,093 lines, 66 methods — the launcher object)** |
| 2033–2252 | `Harness` |
| 3033–3148 | `IndexerSession` |
| 3439–3565 | `RandomIndexer` |
| 3620–7582 | tests + `check*` (29 tests, 2,221 lines) |

Seams: `Attention` (the launcher surface), the arg structs, and the test payload.

### 3.6 `core/src/kernels/elementwise.zig` — 7,419 lines

| lines | block |
|---|---|
| 166–425 | `NormShape/Tensors`, `RopeShape/TableTensors/Tensors`, `HyperShape/Tensors`, `SampleParams/Tensors` |
| 426–599 | `Kernels` (174 lines) |
| 1093–1108 | the hyper arm switches (`hyper_mma_single/layout/read_fused_variable`) |
| 2166–2780 | `HyperScratch`, `launchHyperDownPhase`, `launchHyperUpPhase` |
| 3372–3556 | `Harness` |
| 5714–5860 | `SamplerOracle` |
| 5974–6127 | `Hc8Weights` |
| rest | 29 tests + `check*` (2,530 + 618 lines) = **42 %** |

### 3.7 `core/src/model/multi.zig` — 7,361 lines

| lines | block | responsibility |
|---|---|---|
| 1–103 | header | |
| 104–204 | `Options`, `parseOptions` | |
| 205–394 | `Rank`, `SlabGeometry`, `Move`, `SlabSource` | |
| 395–603 | pinned slab acquisition | |
| 604–1241 | `PinnedAcquire`, `PinnedReservation`, **`PinnedColdCache` (580)** | **pinned host cache (seam)** |
| 1242–1424 | `SlabFillPool` | fill pool |
| 1442–2165 | **`SwapSet` (724)** | swap bookkeeping |
| 2252–2836 | `LayerFetch`, `CacheMarks`, `CacheWindow`, `PoolWindow`, `parseOptions`-adjacent `getenv` readers (`ARENA_RELEASE`, `POOL_WINDOW`, `PREFETCH_RING`, `EVICT_POLICY`, `EXPERT_STREAM`, `TIER_RESIDENT`, `PINNED_SLABS`, `RESIDENT_GIB`, `SLAB_FILL_WORKERS`) | **policy readers** |
| **2828–5041** | **`ExpertTier` (2,214 lines, 50 methods: `init*`, `planLayer`, `prefetch`, `awaitHostSlot`, `fetchAndWait`, `waitReady`, `recordNeed`, timings, attribution)** | **the tier — the largest single block after the two model files** |
| 5042–5258 | `FetchAttribution`, `Ranks`, `PairLatency`, `TokenChain` | |
| 5463–5649 | `writeCommsBench`, `writeCommsReport`, `AllReduceLatency` | bench |
| 5650–7361 | tests + bench drivers (32 tests, 1,454 lines) | 20 % |

Seams: `PinnedColdCache`, `SwapSet`, `ExpertTier` (split into *policy* (`planLayer`, `refillOrder`,
`eviction`), *transport* (`prefetch`, `awaitHostSlot`, `fetchAndWait`, `waitReady`) and *attribution*
(4528–4957)).

---

## 4. Oracle / probe surface (BACKLOG #11)

### 4.1 The `measure` harness inside `loaded.Model`

| component | lines | count |
|---|---:|---:|
| `measure*`/`probe*` methods (`measureMixer`, `measureLayerTotal`, `measurePle`, `measurePlePhases`, `measureLayerPhases`, `measureMoEDetails`, `measureLayerTotalRms`, `measureShared`, `measureAttention`, `probeLayer`, `probeTensor`, `probeMatrix`, `probeParameter`) | **1,035** | 13 |
| probe-only report/harness types (`MoeReport`, `ColdSlabReport`, `TierSlabReport`, `TensorReport`, `BlockReport`, `PhaseReport`, `LayerTotalReport`, `MixerReport`, `PleReport`, `AttentionReport`, `AttentionHost`, `PleOracle`, `LayerArena`, `ProbeScratch`) | **755** | 14 |
| the 17 probe-only C exhausts (§4.2) | ≈ **576** | 17 |
| oracle helpers reachable only from those (`coldSlabProbe` 131, `tierSlabProbe` 98, `gdnOracleOn` 105, `hcOracle` 69, `routerOracle` 61, `sharedOracleValues` 70, `localiseRoutedToken` 94, `selectedUnion`, `oracleMoeInput`, `widenAttentionWeights` 74, `pleProjectPhases`, …) | ≈ **1,400** | ~30 |
| **total** | **≈ 3,770** | **22 % of `loaded.zig`** |

BACKLOG #11's "2,445 lines" undercounts: it is about the `measure*` family + the exports. The
measured figure is **≈ 2,366 by direct count, ≈ 3,770 including the oracle helpers**.

### 4.2 C ABI probe exports: 17 of 25 model-level (41 in `loaded.zig`)

`loaded.zig` exports 41 symbols: 16 `inferno_model_sequence_*` (production, driven by
`host/src/engine/loaded.rs`), 8 production model-level (`open`, `close`, `connect`, `reset`,
`forward`, `prefill_limits`, `block_bytes`, `checkpoints`), and **17 probe-only**:

| symbol | line | called from |
|---|---:|---|
| `inferno_model_logits_loaded` | 15589 | `host/tests/real_layers.rs`, `real_logits.rs` |
| `inferno_model_layer_probe_loaded` | 15627 | `real_layers.rs` |
| `inferno_model_block_rows_loaded` | 15672 | `real_layers.rs` |
| `inferno_model_run_gdn_block_loaded` | 15704 | `real_layers.rs` |
| `inferno_model_reset_gdn_block_loaded` | 15748 | `real_layers.rs` |
| `inferno_model_run_attention_loaded` | 15767 | `real_layers.rs` |
| `inferno_model_measure_attention_loaded` | 15795 | `real_layers.rs` |
| `inferno_model_reset_attention_loaded` | 15822 | `real_layers.rs` |
| `inferno_model_run_phases_loaded` | 15840 | `real_layers.rs` |
| `inferno_model_ple_loaded` | 15869 | `real_layers.rs` |
| `inferno_model_mixer_loaded` | 15897 | `real_layers.rs` |
| `inferno_model_layer_total_loaded` | 15927 | `real_layers.rs`, `bin/perfbench.rs` |
| `inferno_model_run_moe_loaded` | 15958 | `real_layers.rs`, `bin/perfbench.rs` |
| `inferno_model_cold_slab_loaded` | 15989 | `real_layers.rs` |
| `inferno_model_forward_logits_loaded` | 16076 | `real_decode.rs`, `real_ep.rs`, `real_head_bands.rs`, `real_quality.rs`, `real_tp4_dense.rs` |
| `inferno_model_head_band_loaded` | 16204 | `real_determinism.rs`, `real_head_bands.rs`, `real_layer_split.rs`, `real_micro_batch.rs`, `real_stream_chunks.rs` |
| `inferno_model_tier_slab_loaded` | 16250 | `real_layers.rs` |

**17 of 25** (BACKLOG says 16 of 26 — the count drifted by one export and the total by one): 14 are
the contiguous probe block 15589–16009, two are the tail (`head_band`, `tier_slab`), and
`forward_logits` is the 17th — test-only but *named* like production, which is probably why it was
not counted.

Two more family-level facts for the P2 probe extraction:

- `perfbench.rs` (2,129 lines) calls **3** of the probe wrappers — `copy_baseline` (`:1836`),
  `run_moe` (`:1962`), `run_layer_total` (`:1982`); all the rest are reachable only from
  `host/tests/` (chiefly `real_layers.rs`). So the probe exports have exactly two callers in the
  whole tree: `host/tests/` and `host/src/bin/perfbench.rs`.
- The Rust wrappers for all 17 live in `host/src/load/ffi.rs` (`layer_probe` 1849, `gdn_block_rows`
  1886, `run_gdn_block` 1909, `run_attention_block` 1950, `measure_attention` 1967,
  `reset_attention_block` 1993, `run_phases` 2001, `run_ple` 2019, `run_mixer` 2037, `run_moe` 2056,
  `run_layer_total` 2073, `cold_slab` 2094, `tier_slab` 2105, `head_band` 2281) — so the probe surface
  also has a **Rust** half to move (≈ 450 lines) if the C exports are to be feature-gated.

### 4.3 `core/src/ref/` — 8,150 lines / 14 files

| file | lines |
|---|---:|
| `ref/tests.zig` | 1,498 |
| `ref/gdn.zig` | 988 |
| `ref/fixtures.zig` | 892 |
| `ref/attention.zig` | 818 |
| `ref/layer.zig` | 727 |
| `ref/ple.zig` | 705 |
| `ref/moe.zig` | 533 |
| `ref/ops.zig` | 512 |
| `ref/nvfp4.zig` | 392 |
| `ref/model.zig` | 347 |
| `ref/hc.zig` | 254 |
| `ref/rope.zig` | 220 |
| `ref/conv.zig` | 195 |
| `ref/mod.zig` | 69 |

Imported from **44 top-level `@import("../ref/…")` lines across 17 files** (9 in `loaded.zig`, 6
`kernels/ple.zig`, 4 each `gdn.zig`/`elementwise.zig`/`attention.zig`, 3 each `moe.zig`/`gemm.zig`,
2 `config_bridge.zig`, 1 each in `dense_fp8.zig`, `tiny_check.zig`, `state.zig`, `plan.zig`,
`multi.zig`, `load.zig`, `glue.zig`, `exec.zig`, `gemv.zig`). `core/build.zig:420` builds it as its
own `inferno_ref` library so it cannot rot, and `zig build refcheck` runs it against the golden
fixtures; the core module gets a `fixtures_dir` option (`build.zig:659-662`) only so the kernel test
blocks can import it.

**P2 move is safe but not free:** the imports are top-level, not inside the `test` blocks, so the
module graph contains `ref/` even in a release build (Zig's lazy analysis keeps it out of the shipped
object, but it is in the source `@import` graph). Moving it means editing those 44 lines.

### 4.4 The rest of the probe/instrument surface

| module | lines | note |
|---|---:|---|
| `hw/kernel_audit.zig` | 922 | per-launch event brackets (in the hot path when enabled) |
| `hw/kernel_family.zig` | 1,094 | 10-family attribution table |
| `hw/bench.zig` + `bench/*` | 2,696 | the hardware probe binary |
| `mem/route_profile.zig` | 315 | persisted route mass (BACKLOG #9) |
| `kernels/fp4_mma_probe.zig` + `.cu` | 311 | MMA-instruction probe |
| `model/tiny_check.zig` + `runtime_check.zig` | 1,526 | test harnesses |
| `hw/gemm_peak.zig`, `hw/pcie_link.zig` | (2 importers each) | probe helpers |

---

## 5. Branches and worktrees

### 5.1 Counts

| | count |
|---|---:|
| local branches | **104** (incl. this lane) |
| merged into trunk `9df026a` (`git merge-base --is-ancestor`, excluding trunk itself) | **81** |
| unmerged | **21** |
| local-only (never pushed) | **49** |
| remote-tracking `origin/*` | **55** (+ `origin/HEAD`) |
| `origin` branches with no local counterpart | 0 |
| worktrees | **38** (1 main, 24 under `.agents/worktrees`, 11 under `/tmp`, 2 under `/home/gary/dev`) |
| worktrees marked `prunable` | **5** (`slot-10`, `slot-11`, `slot-12`, `slot-14`, `slot-17`) |

### 5.2 Unmerged branches — recover first, then decide

Live optimisation-wave lanes (**do not delete** — the cleanup plan starts after these merge):
`lane/w20-hc8fix` (8 ahead) and `lane/w20-samp` (1). `lane/w20-drafter`, `lane/w20-vision` and
`lane/w20-hypertile` merged into trunk while this inventory was being taken (the counts in the
tables below are at the base commit `9df026a`, where `w20-drafter` was still unmerged).

Unmerged branches whose **`.agents/` files are not on trunk** (recovery candidates) — counted with
`git ls-tree -r --name-only <branch> -- .agents` minus the same for `9df026a`:

| branch | ahead | behind | unique `.agents/` files | what to recover |
|---|---:|---:|---:|---|
| `lane/w19-hc8flip` | 5 | 24 | **53** | `.agents/tasks/w19-hc8flip-2026-12-20.md` **is not on trunk**, plus `notes/w19-hc8flip/` (48 gate+served logs, `prediction.md`, `analysis.txt`) |
| `lane/w13-buy` | 22 | 233 | **47** | `notes/w13-buy/*` (B-RN evidence, `rows-*.tsv.gz`) |
| `lane/w13-hc8two` | 19 | 233 | **23** | `notes/w13-hc8two/*` |
| `lane/w12-buyback` | 17 | 233 | **21** | `notes/w12-buyback/*` |
| `lane/w13-placebo` | 8 | 225 | **20** | `notes/w13-placebo/*` (the KLD noise-floor evidence) |
| `lane/w20-hc8fix` | 8 | 20 | **9** | **live lane** — `notes/w20-hc8fix/*` (prediction, session scripts, `binaries.sha`) |
| `lane/w13-rowcost` | 1 | 177 | **1** | `notes/w13-rowcost/extract.txt` |

Total **174 `.agents/` files** on 7 branches that trunk at `9df026a` does not have (P3.1 recovers
them; `w20-hc8fix` will land its own, and `w20-drafter`'s 19 arrived with `5335469`).

Unmerged branches whose notes **are** already on trunk — nothing to recover:

| branch | ahead | behind | state |
|---|---:|---:|---|
| `lane/w19-graph2` | 3 | **89** | notes on trunk; the **657-line code** (`INFERNO_PDL_ATTR` / `INFERNO_WALK_GRAPH`) is not — and the branch is 89 behind and predates trunk's `REFUTED.md` edits, so landing it means a **rebase**, not a merge (§1.7) |
| `lane/w20-drafter` | 8 | 20 | **merged** into trunk at `5335469` / `c67d9a5` during the inventory — its 19 `.agents/` files are now on trunk |
| `lane/w20-samp` | 1 | 13 | live lane |
| `lane/w13-relay-4x`, `lane/w13-bmeas`, `lane/w13-ds-4x`, `lane/w13-gap-4x`, `lane/w17-attnfold`, `lane-warmup` | 1–5 | 89–986 | task notes on trunk; branch dead |
| `i017-wip`, `lane/w11-q8s-t66`, `slot-2`, `slot-3`, `slot-4` | 1–2 | 230–1,640 | no `.agents/` delta at all — delete candidates after a code diff check |

### 5.3 Merged branches = delete candidates (81)

The 81, by family: `i017*` **18** (real-weights + `stage-b..r`), `i031-*` 2, `i036/037/038/038b/039/040/044`
7, `i067-efficiency` 1, `lane/w*` **42** (the whole `w11`–`w20` merged series), `lane-*` 6
(`lane-du-mma2`, `lane-hyper-single`, `lane-l2-attn-rows`, `lane-moe-frag-default`, `lane-moe-launches`,
`lane-moe-tile`), `boundary-types`, `main`, `slot-1`, and the two `pi-subagents/worker-…` managed
branches (a managed worktree may still exist for them).

### 5.4 A note on `main` and `origin`

- `main` is an **ancestor** of trunk (0 commits ahead), at `22e0394` = the I-039 merge — every commit
  since 2026-11-24 lives only on `lane/w4a8-4x`.
- `origin/main` is the same commit. **Trunk is 1,589 commits ahead of `origin/main` and there is no
  `origin/lane/w4a8-4x`.** Nothing today is published to origin from the working trunk.
- 49 local branches were never pushed.

This is a P3 decision, not a cleanup action: the operator needs to say whether trunk is to be pushed
so the remote stops advertising a 24-day-old tree.

### 5.5 Worktrees

- 5 `prunable` entries are stale metadata for already-moved directories → `git worktree prune`.
- 11 under `/tmp/*` (`w13-d1rows-wt-base`, `w13-moeseam-wt-A`, `w13-moeseam-wt-base`,
  `w13-stack-ctl`, `w14-rawbase-wt-base`, `w14-routedrows-wt-base`, `w15-hyperrow-wt-base`,
  `w16-attnrow-wt-base`, `w17-attnfold-wt-base`, `w17-hyperdown-wt-base`, `w17-pleshared-base`) —
  all detached at base commits, none holding unique work; `/tmp` may be gone after a reboot.
- Two worktrees live **outside** the repo: `/home/gary/dev/inferno-boundary` (`boundary-types`) and
  `/home/gary/dev/inferno-step1` (detached `11b1239`).
- Live lanes: `slot-15` (w20-hc8fix), `slot-18` (w20-samp), `slot-16` (this lane);
  `slot-19` (w20-vision) and `slot-20` (w20-drafter) are merged (`w20-drafter` at `5335469`).

**Rule 42 reminder for the P3 pass:** clear the build caches (`target/`, `core/.zig-cache`,
`core/zig-out`) of every slot that is not one of the active 4 before creating new worktrees.

---

## 6. Docs drift

### 6.1 The ledgers

| file | lines | header | state |
|---|---:|---|---|
| `.agents/tasks/NIGHT-LEDGER.md` | 2,302 | "Night ledger — 2026-12-11/12" | the **12-11/12** ledger, still the file name people mean by "the ledger" |
| `.agents/tasks/NIGHT-LEDGER-2026-12-16.md` | 644 | 12-16 | one night |
| `.agents/tasks/NIGHT-LEDGER-2026-12-17.md` | 2,503 | 12-17 | **carries 12-17 through 12-22** (2,200+ lines; the current ledger) |
| `.agents/tasks/NIGHT-PLAN-2026-12-21.md` | — | 12-21 | the live plan |

Drift: **`NIGHT-LEDGER.md` has no pointer to the current file.** Its title says 12-11/12, but a
reader who greps for "ledger" hits it first and gets numbers three regimes old (basalt 3,882 t/s,
591 t/s baseline, the 12,489.9 ms split numbers). Fix: a one-line stub at the top of the 12-11 file
naming `NIGHT-LEDGER-2026-12-17.md` as the current ledger (and, later, rename both to the dated form).

### 6.2 `BACKLOG.md`

- Header `## STATUS REFRESH — 2026-12-21 (read this first; the body below is a 2026-12-14 snapshot)`
  is present and honest.
- The **body** is still the 12-14 snapshot (18 numbered rows, `2b`/`16b` variants; there is no
  item 19+). Concrete stale rows: item 6 ("2,298 / 1,906 / 646 t/s"), item 11 ("16 of 26 C ABI
  probe exports … 2,445 lines" — measured **17 of 25** and ≈ 2,445 direct / ≈ 3,770 with helpers,
  §4), item 18 (the split-14-12-10-12 arm still written as an open experiment), and the whole
  "Where the campaign actually stands (measured) — 2026-12-14 snapshot" table.
- 350 files in `.agents/tasks/` with ~30 "night plan/ledger/backlog" generations; several
  (`NIGHT-QUEUE.md`, `HANDOFF-prefill-2026-12-17.md`, `NIGHT-PLAN.md` undated) are undated or
  superseded and read as current.

### 6.3 `plan.md` / `AGENTS.md` numbers that contradict the code

| claim | where | code says |
|---|---|---|
| "the shipped `17/11/9/11` forward" | `plan.md` §7c (twice) | `balanced_ranges` = **14/12/10/12** (`placement.zig:1637`), set 2026-12-17 03:55 (`a5edc43`), with a 20-line comment explaining why 13/13/10/12 was reverted |
| "split `17/11/9/11`" as "shipped" | `BASALT-COMPARISON.md` ×4, `DEVICE-REGIONS.md:56`, `MECHANISM-AUDIT.md:20,95` | same |
| "`INFERNO_PDL_ATTR` … default OFF" | `REFUTED.md:53`, `NIGHT-LEDGER-2026-12-17.md:2413` | not on trunk at all (§1.7) |
| "`engine local` … split 14/12/10/12" | `host/src/config.rs:47` | matches code (this one is right) |
| `17/11/9/11` in a code comment | `exec.zig:10220` (`defaultExpertMma`) | the split in that measurement line is stale |

The rule-42/rule-38 machinery in `AGENTS.md` is current; the numeric "shipped split" claims are not.
This is the single most dangerous doc drift in the tree — a lane that prices a split arm from
`plan.md` will assume the wrong baseline.

### 6.4 `server/README.md` vs `host/src/config.rs`

| claim | README | code |
|---|---|---|
| default `listen` | `0.0.0.0:8080` in the toml block | default is **`127.0.0.1:8080`** (`config.rs:532`) |
| default `log.format` | `"json"` in the toml block | default **`Pretty`** (`config.rs:90`) |
| documented config keys | 13 keys in the sample toml | `Config` has **six more** undocumented: `cache_host_bytes`, `cache_device_bytes`, `block_tokens`, `prefill_tail_tokens`, `prefix_checkpoint_tokens`, `[speculation]` (`SpeculationConfig`) — all `deny_unknown_fields`, so a reader cannot discover them from the README |
| "then `inferno_core_shutdown`" | README graceful-shutdown section | the live engine is `LocalEngine`; `inferno_core_shutdown` is the dead I-15 ABI (§2.5) |
| "It copies ~52 GB into the four cards" | README §Real engine | worth re-measuring; the ledger says 61.1 GiB in VRAM (I-017a) |
| `engine = "zig"` | README toml comment "C ABI, I-15" | a value that cannot work (§2.5) |

### 6.5 Env table vs code

There is **no env table in any committed doc**; the registry is `config.rs`'s `FOREIGN_VARIABLES`
(hand) + `CORE_VARIABLES` (generated). So "env table vs code" drift is exactly §1.2: 38 stale hand
entries and 17 load-bearing hand entries whose *only* record is a one-line prose string in that array.

### 6.6 `tools/` scripts and docs that name defaults

`tools/gate.sh:38` defaults `INFERNO_GUARD_BANDS=1`, matching `buffer.zig` — consistent.
`tools/real_checkpoint_gate.py:145-172` documents `INFERNO_LAYER_SPLIT=1` (a **host-test** variable,
read by `host/tests/real_layer_split.rs:92` and `real_stream_chunks.rs:88`) — it is not a core switch
and is not in the registry; that is correct today (tests are outside the config layer) but the
script reads as if it were an engine knob.

---

## 7. Ranked commit list (P1 / P2 / P3)

Gate shorthand: **G1** = `zig build test-cpu` + `cargo build --workspace --release` +
`cargo clippy --workspace --all-targets -- -D warnings`; **G2** = G1 + doc digests **`dc85c99fe0092e4d` ×2**
at 16,384 (hc8 default off today — record the digest if a flip lands first); **G3** = G2 + 64-step
ids identical (any change reaching the decode path); **G4** = touched shard (`test-gemm-gemv`,
`test-gpu-support`, `server tests`) + full `tools/gate.sh`. Effort in lane-hours.

### P1 — low-risk deletions and dedupes (bit-identical, mechanical)

| # | scope | files | risk | gate | effort |
|---:|---|---|---|---|---:|
| P1.1 | **Delete `INFERNO_COLD_CACHE`** (dead name) and the 5 unreferenced Zig decls (§2.1) | `core/src/model/multi.zig` (comment), `hw/epochs.zig`, `kernels/attention.zig`, `kernels/moe.zig`, `weights/shard.zig` | none | G1 | 0.5 |
| P1.2 | **Delete the 38 duplicate `FOREIGN_VARIABLES` entries**; move any unique prose to the reader's doc comment first | `host/src/config.rs` | none (proved §1.2) | G1 | 1 |
| P1.3 | **Teach `host/build.rs` the const spelling** (`const X = "INFERNO_Y"` → `getenv(X)`), then reduce `FOREIGN_VARIABLES` to the 16 host-only entries — one source of truth | `host/build.rs`, `host/src/config.rs` | low; the registry tests are the guard | G1 | 2 |
| P1.4 | **Delete the 5 dead `.cu` kernel entry points** (§2.2) | `attention.cu`, `expert_int8_mma.cu`, `gemv.cu` | none reachable; cubin changes | G2 | 1 |
| P1.5 | **Delete the dead I-15 engine ABI**: `engine/zig.rs`, `engine/ffi.rs`, `engine/ffi_absent.rs`, `EngineKind::Zig`, the `defines_engine_abi` branch in `build.rs`, the README row | 5 files + `server/src/server.rs`, `server/README.md` | low — no caller can succeed today | G4 | 2 |
| P1.6 | **Docs: ledger pointer + split truth.** Stub `NIGHT-LEDGER.md` → `NIGHT-LEDGER-2026-12-17.md`; correct the "shipped 17/11/9/11" claims to `14/12/10/12` (and point at `placement.zig:1637` as the authority); refresh `BACKLOG.md` item 11 + the campaign table | 5 `.md` | none | none | 1 |
| P1.7 | **`server/README.md` config truth**: fix the two defaults, document the 6 missing keys, drop `engine = "zig"` | `server/README.md` | none | none | 0.5 |
| P1.8 | **Document the 16 arm probes in one place** (a table in `.agents/tasks/` or the `REFUTED.md` header) so B/D/C classes stop being invisible; no code | docs | none | none | 1 |

### P2 — structural refactors (bit-identical; the big ones)

| # | scope | files | risk | gate | effort |
|---:|---|---|---|---|---:|
| P2.1 | **Oracle/measure extraction** (BACKLOG #11): move the ≈ 3,770-line probe surface out of `loaded.Model` into `model/loaded_measure.zig`; move the 17 probe exports to a probe ABI block and the ≈ 450 Rust wrapper lines out of `ffi.rs` | `model/loaded.zig`, new `model/loaded_measure.zig`, `host/src/load/ffi.rs`, `host/src/load/abi_generated.rs` (regen) | medium — the largest diff; keep the exports as re-exported thin wrappers so the generated ABI diff is mechanical | G2 + `zig build test-gpu-support` | 8 |
| P2.2a | **Split `exec.zig` part 1: instruments + selectors** (173–552, 9107–9613, 9985–10636) → `exec_instrument.zig`, `exec_select.zig`; re-export names | `model/exec.zig` | low (pure moves) | G2 | 4 |
| P2.2b | **Split `exec.zig` part 2: stage/hop + notice** (4867–5230, 5230–5614) → `exec_stage.zig` | `model/exec.zig` | medium — the hop is timing-sensitive; the move must not add a call layer | G2 + a stage arm | 5 |
| P2.2c | **Split `exec.zig` part 3: hyper + head + draft** (6031–6632, 6633–7370, 14076–14329) | `model/exec.zig` | low | G2 | 5 |
| P2.2d | **Split `exec.zig` part 4: attention + GDN + dense** (14330–16238, 16239–17044, 12460–13561) | `model/exec.zig` | medium (10k lines moved) | G2 | 8 |
| P2.2e | **Split `loaded.zig`**: ABI block (14910–16279) → `loaded_abi.zig`; sequence pool (14717–14909) → `loaded_sequence.zig`; `Binder` (12736–13305) → `loaded_bind.zig` | `model/loaded.zig` | medium | G2 | 6 |
| P2.1b | **`core/src/ref/` out of the shipped tree** — move to `core/tests/ref/` (or keep as its own module root with a `test`-only import path) and rewrite the 44 top-level `@import` lines | 17 files + `core/build.zig` | medium — 44 edit sites, one build option | G1 + `zig build refcheck` | 5 |
| P2.4 | **Kernel launcher hygiene**: one registration table generated from the cubin symbol list (8 `Kernels` structs, 133 `launch*` fns / 7,700 lines of boilerplate) | `kernels/{gemv,moe,attention,elementwise,gdn,ple,gemm}.zig` | medium-high — a launch-wrapper change can move a launch | G2 + the touched shard | 10 |
| P2.3 | **Model adapter seam** (the modularity item that decides model #2): structural model descriptor + generic layer walk + per-kind kernel dispatch | `model/{plan,exec,loaded}.zig` | high | G2 + digest ×2 at two shapes | days |

### P3 — repo housekeeping (operator-confirmed)

| # | scope | risk | gate | effort |
|---:|---|---|---|---:|
| P3.1 | **Recover stranded notes to trunk** (§5.2): 174 `.agents/` files on 7 branches — `w19-hc8flip` 53 (incl. its task note), `w13-buy` 47, `w13-hc8two` 23, `w12-buyback` 21, `w13-placebo` 20, `w20-hc8fix` 9, `w13-rowcost` 1 | none (docs only) | none | 2 |
| P3.2 | **Decide `lane/w19-graph2`**: the branch is 89 behind trunk and its `REFUTED.md` predates trunk's — landing the 657 lines behind `INFERNO_PDL_ATTR` / `INFERNO_WALK_GRAPH` needs a **rebase + re-measure** (then register both names), **or** drop it and strike both names from `REFUTED.md` + the ledger | low for the drop; a rebase re-opens a measured arm | G2 | 2 (drop) / 4 (rebase) |
| P3.3 | **Delete the 81 merged branches** + `git worktree prune` (5 prunable) + remove the 11 `/tmp` worktrees + the 2 outside-repo worktrees | none | none | 1 |
| P3.4 | **Delete the 4 unmerged code-only branches** after a diff check (`i017-wip`, `lane-warmup`, `lane/w11-q8s-t66`, `slot-2/3/4`) | none (all > 100 behind, notes on trunk) | none | 0.5 |
| P3.5 | **`origin` policy**: decide whether to push trunk (1,589 commits ahead of `origin/main`, no `origin/lane/w4a8-4x`) and whether the 49 local-only branches stay local | none | none | 0.5 |
| P3.6 | **Archive superseded docs**: 30+ night plan/ledger generations, undated `NIGHT-QUEUE.md`/`NIGHT-PLAN.md`; add an index in `.agents/tasks/README.md` | none | none | 2 |

### Ordering

```
P1.1 P1.2 P1.5 P1.4  (mechanical deletions, independent)
   → P1.3 (one source of truth)
   → P1.6 P1.7 P1.8 (docs)
   → P2.1 (measure/probe out of loaded.Model — the first real structural step)
   → P2.2a..e (splits, on the smaller tree)
   → P2.1b (ref move)  → P2.4 (launchers)  → P2.3 (adapter seam, days)
   → P3.1..P3.6 in parallel with anything
```

---

## 8. Open questions for the operator (decide before P1/P3 execute)

1. **`EngineKind::Zig` / the I-15 ABI (P1.5)** — delete, or keep as an aspiration behind a note? It is
   ~440 lines and today a `--engine zig` value that can only fail.
2. **`lane/w19-graph2` (P3.2)** — land the `INFERNO_PDL_ATTR` switch (−0.193 ms/token, ids identical,
   currently unlanded) or drop the branch? Either way `REFUTED.md` must stop citing a switch that
   does not exist.
3. **Trunk vs origin (P3.5)** — is `lane/w4a8-4x` to be pushed? `origin/main` is 1,589 commits stale
   and no remote branch carries the working trunk.
4. **Branch deletion list (P3.3/P3.4)** — the plan says deletions need operator confirmation; the
   candidate lists are in §5.2/§5.3.
5. **The 16 arm probes (§1.5)** — keep all as documented switches (recommended: they are the A/B
   record), or delete the 4 with a closed negative verdict (`hyper_hc8`, `kv_fp16`, `qsa_attn_rows`,
   `prefetch_ring`) and their `.cu`/Zig arms? Deleting `kv_fp16` in particular removes the only
   executable form of a reversible operator decision.
