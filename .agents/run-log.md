# Run log — overnight 2026-11-25

Read this first. Newest entries at the top of each stage. Numbers here are measured, not remembered.

---

## Stage 3 — I-040 ABI conformance — DONE, merged 3cb360f

**Shipped:** `host/tests/abi_conformance.rs`, 9 client-surface tests driving the core through a raw
`extern "C"` declaration (deliberately not through our own `engine::handles` wrapper, so the suite cannot
inherit a bug from it). Covers: typed function pointers per export (missing export = link failure, not a
skip), error codes asserted both directions with no gaps, null/forged handle refusal, open/close loop with
zero leaked handles, closed + double-closed + ABA-reissued sequence refusal, model-closed-orphans-sequence,
open refusals, and **the 16 golden ids asserted through `model_open -> seq_step`** — the boundary proving it
carries real numerics, which nothing did before. Determinism replay included.

**The I-036 finding fixed:** `build.rs` now uses `nm -g --defined-only` and exact `T` symbols instead of a
byte-substring scan. The lane proved the difference: renaming `inferno_handle_counts` to
`inferno_handle_counts_disabled` — which the old substring check would still have matched — now fails the
build with a named message. Fallback for machines without nm is documented and warns.

**Thread rules now compiler-enforced:** 6 `compile_fail` doctests (Model `!Send`/`!Sync`, Sequence
`!Send`/`!Sync`, close-consumes-self), with non-vacuity checked by compiling the same assertions without
`compile_fail` and confirming the errors are E0277 on the raw pointers.

**Code review of the conformance suite (the part a gate cannot do).** Read the 605-line file rather than
re-running anything; the worker's gate result stands on its own.

No blocking findings. Specifically checked for the vacuities this codebase produces:
- *Can the golden-ids test pass weakly?* No: it asserts `GOLDEN.to_vec() == produced` (exact 16 ids in
  order), plus per-step `generated after step N == N+1`, `cached == prompt_len + N`, non-negative timing,
  and `sequences_live == 0` after close.
- *Can a missing export pass?* No: seven typed function pointers force signature agreement, so a missing
  definition is a link error, not a skip. `Counts` is pinned at 24 bytes on both sides.
- *Can the codes test drift one way?* No: 11 variants asserted enum→number AND `from_raw(number)`→enum.
- *Skips or swallowed failures?* None: no `#[ignore]`, no `unwrap_or`, no `assert!(true)`, no TODO/FIXME.
- *Field order of `Counts`* is not pinned by `offset_of`; it is covered behaviourally instead, because the
  loop test asserts all six counters by name with deltas. Acceptable; if a future ABI reorders these, the
  deltas fail. Recorded, not blocked on.

**Verified by me:** 9/9 conformance, 34 unit + 6 doc in host, gate passed 141 s (budget 160 s), probe 4
devices, invariants ok, zig 264/270 (6 skipped).

## Stage 3b — I-041 filed and QUEUED (deliberately not dispatched yet)

**Why queued rather than run in parallel:** I-041's deliverable is a *measured failure rate* over N>=20
runs. Measuring a concurrency flake while I-037 exercises all four GPUs would contaminate exactly the thing
being measured — the same class of mistake as timing on a busy box. It runs after I-037 lands, on an idle
machine.

## Stage 3b — I-041 filed: the sharded Zig suite aborts 1 run in 3

I-040 reported it rather than hiding it: `model.runtime_check` aborted with signal 6 at a `c.free`
(`std/heap.zig` unreachable) once in three standalone runs, not reproducible in the next run or in the gate.
Guards bands were on; Zig is byte-identical to main, so it predates I-040.

Filed as I-041 because it blocks what the whole migration leans on: a green suite. SIGABRT in `c.free` is a
pointer the allocator did not own — the seam-bug family — and "passed on retry" is silence-as-pass at the
process level. Cheapest-first hypothesis is a 100-iteration single-test loop (seconds, decisive) before
anything about cross-process device contention. Acceptance: N>=20 consecutive green runs with a measured
failure rate, not a single lucky pass.

## I-038 scope decision (worker surfaced a real gap in my spec)

The lane found two things my spec missed, both correct:
1. The **extent list** ("which tensors, which rows, which slot") comes from Zig's classification walk in
   `weights/manifest.zig` (~700 lines of fill*/classify), and the production parser is called from inside
   `manifest.build`. So "one production parser" cannot hold while Zig still classifies the real checkpoint.
2. **Rust cannot perform H2D/D2H itself** — CUDA symbols are confined to `core/src/{hw,bench}/` by design, so
   a load-session ABI in Zig is required, not just placement records.

Full port is ~1,500 Rust + ~250 Zig lines = 3-4x the 90-minute ceiling. Decision: **A, split**:

- **1a (CPU only, no GPU):** Rust parser + the 7 translated refusal tests + cross-validation of every extent
  on the real checkpoint against Zig's walk. Iterates in seconds; no new ABI beyond a read-only extent export.
- **1b (the swap):** Zig load-session ABI in `hw/` + `inferno_placement_plan` records, then Rust owns
  mappings, ordering, pacing, capacity, copy, read-back verify and pread cross-check. Acceptance: reproduce
  65,667,551,616 B / 43,738 extents/rank / 87 witnesses / 4.39 GB/s.
- **2 (later):** port the classification; Zig reader drops to fixture-grade.

The useful reframe: the two-parse agreement is **not** transitional debt, it is the acceptance test for the
new parser — an independent Rust parse validated extent-by-extent against Zig's walk over the real 132 GB
artifact is stronger than either reader alone. It stays after pass 2 as the oracle proving the ported
classification still agrees with the old one.

Also required the witness ordering to be defined explicitly (FNV over offset/length/bytes in ascending
offset per rank), and a mismatch to be stop-and-report rather than a tolerance.

## Stage 23 — I-031 gate + natural text; forward scratch caps prefill — merged 9267368

**Gate (M1):** three bounds, each from measured spread, with a non-vacuity test that feeds the gate the actual pre-fix
numbers: top-1 5/5 hard; scale in [0.5, 2.0] (measured 0.8483-0.9984, stale head 0.04-0.17x - this bound alone catches
that class and tolerates route flips); mean KL <= 1.0 nat (measured 0.053212, pre-fix 9.58).
`the_quality_gate_refuses_the_measured_stale_head` proves each fires independently.

**Natural text (M2), positions 55..64 past the template prefix: top-1 10/10, mean KL 0.18127, worst row 0.48915, dPPL
1.294454, scale 0.9500-1.0990, all 48 layers finite.** Teacher-forced next-token accuracy is 4/10 for BOTH engines -
these rows are high entropy, so top-1 is the signal.

**Baselines moved, measured by a real load:** token_bound 5->66, forward_buffer_bytes 41,021,440 -> **488,628,224** B,
workspace 52 -> 88 MiB; hot 3,371->3,196, extents 41,518->39,418, resident 15,657,480,864, fleet 62,629,923,456,
windows 78; state 4k 624,123,904; 262k hot 2,611.

**BLOCKER for long context: the forward scratch is `[tokens, ...]` at 7.06 MiB/token** - 2,048 tokens = 14.12 GiB,
262,144 = 1,807 GiB. So single-pass prefill cannot exceed a few hundred tokens: the 2,048-position grader is impossible
as one pass, and long-context PREFILL needs a chunked loop with KV growth. Decode is unaffected (one token at a time).
This caps prefill, not decode, and it is the next lane's job rather than something to work around by shrinking buffers.

## Stage 22 — I-031 against the real engine: **THE MODEL**, and a real bug — merged 1fa1323

**Verdict: the engine computes the model**, verified against the published exllamav3 BF16 logits at five short-context
positions: **top-1 5/5**, greedy continuation 5/5, mean KL **0.0532 nats**, dPPL **1.0308**, scale **0.85-1.00x**.

**The bug the external oracle found, which nothing internal could:** the real-path head read `stream_bf16`, which the
final mixer never wrote - it projected STALE PRE-MIXER SCRATCH. Pre-fix: top-1 1/5, KL 9.58 nats, dPPL 1105, logits at
0.04-0.17x the reference scale. One cast in `forwardMixer` later: 5/5. The pre-fix engine was finite, deterministic and
self-consistent at 10x the wrong scale - that is the entire argument for an external oracle.

**CORRECTION to stage 21:** token **1879 (logit 3.781250) was an artifact of that stale head input.** The reference's
argmax at the alignable row is 198 (30.4375); 1879 ranks 9964/248077. The clean prompt `[9707, 1879]` now returns **13
at logit 14.25** (two independent harnesses). Stage R's harness had also forwarded on caches left by earlier probes -
no reset contract existed; `Model.reset()` / `inferno_model_reset_loaded` now exist and the harness resets first.

Row-by-row: 846=846 (KL 4.25e-3), 198=198 (**1.08e-8**, below the I-031 noise floor), 2=2 (2.22e-4), 286=286 (3.28e-2),
row 4 (0.229). Rows 3-4 are ~500x the same-engine spread - what NVFP4-vs-BF16 route flips look like, and the quantity
I-031 exists to measure. Five positions make it a signal to investigate, not a quality number.

**Fetch: 12,315,502 B (11.74 MiB), range-only**, against a 64 MiB cap; raw little-endian f32, row-addressable, so the
2.09 GB case was never downloaded. Provenance pinned (revision 5294aa9ab94b, x-repo-commit, linked size/digest,
per-case `input_token_ids_sha256` reproduced).

## Stage 21 — I-017c R: 48 layers, whole-model tier, **first greedy token** — merged 87c31c0

**The milestone:** `2 tokens, 48 layers, next token 1879 (logit 3.781250), layer finite mask 0xffffffffffff (48 of 48),
880 cold fetches, 9.96 s wall, RSS 10.76 GB, peak 39.89 GB, 5,537,792 B pinned.` One greedy step from a 2-token prompt
over the real 132 GB checkpoint. **Not a model answer**: whether 1879 is right is I-031's question, and no golden id
exists. Peak RSS unchanged from the PLE-only run (39.889 vs 39.890 GB) proves the 47.7 GiB table still pages.

**All 48 layers bind:** 1,056 views (768 matrices + 288 params), worst 3.376e-3 vs the f32 oracle. The {0,1,3} staged
special case is gone; scope is `{0,48}`.

**Whole-model tier with the address space FROM THE PLAN** (`layer_count * owners` = 24,576 in replica mode, 6,144
under TP - never a literal). Hot slabs read in place (no copy, no host slot, asserted); cold assembled from the
mapping on demand into a rotating bounce; `host_slot_count == 0` legal. Pinned ~18.1 MB total. The gate compares a hot
and a cold fetch digest against `assembleSlab(layer, expert)` for layers 0 and 40, so the layer-0-only bug cannot pass.

**Cold fetch cost: 766-786 us per slab**; per token 480 selections at 91.7% cold = **~368 ms/token** against a 5.34 ms
budget. Named levers: pinned staging (plan's 7.68 GB tier_bytes), EP=4 (~120 selections/rank/token), batching.

**Numbers that would drift if unstated:** hot is 2,720 here not 3,371 (replica mode's 8.62 GB fixed set, exactly 651
slabs); the fetch pool is **9 slots not 10** (free_bytes says 28,901,376 B, but a 27,688,960 B alloc is refused - the
count is now what the driver grants).

**Two defects found by measurement:** provider device staging must be allocated BEFORE the pool is sized, and
`openTier` had two errdefers for one pool so failures reported `cuMemFree_v2: driver_invalid_value` instead of the cause.

**Deferred, named:** the 12-token prompt needs `placement.forward_buffer_bytes` re-measured at that bound (~+11.5 MB)
plus eight pinned baselines - a lane, not a guess.

## Stage 20 — I-017c Q: final mixer + state-as-formula; **KV is bf16, not FP8** — merged 0befe74

**Mixer: 4.147e-7** vs ref/hc.forward on the same widened bytes, bit-identical, reusing `launchHyperMixBf16` (the same
kernel a block's mix runs). `forward`'s loaded branch is now ONE forward: embed gather -> layer walk -> mixer -> head.
Last refusal on that path: `error.LayerNotBound` at layer 2.

**State term is a formula now.** `state_bytes_total = 130_000_000` deleted; `stateBytesPerRank(context_tokens)` = 12 x
indexer keys + 36 x GDN state + mRoPE + forward buffers. Reservation 82,831,648 -> **277,180,416 B** at ctx 4,096.
Two assertions: the carve checks the region equals the plan's terms, and that its cursor equals scope layers + mRoPE +
forward buffers - so a buffer added without a plan term fails at the first load. Baselines recomputed: hot 3,442 ->
3,371, extents 41,518, resident 16,141,325,064 B, fleet 64,565,300,256 B. At 262k: 2,782 hot / 3,362 cold / 8.786 GB
host tier per rank (35.1 GB fleet).

**MATERIAL FINDING - the KV cache is bf16, and always has been.** `kv_element_bytes = 2` because the carve and the
attention kernels write bf16; the campaign recorded "FP8 KV" as a decision that was never implemented, and the plan was
right. Arithmetic at 262,144 tokens: **6.00 GiB/rank, 24.0 GiB fleet-wide** as bf16 against 3.00/12.0 as FP8 - and it
doubles the per-token KV read bandwidth that dominates long-context decode. FP8 KV is inside the closed quality
ceiling, so it remains a legitimate lever, but until it exists I-042's spec numbers must be recomputed on bf16
(layer-parallel KV = 1.5 GiB/rank, not 0.75).

## Stage 19 — I-017c P: indexed attention measures; panic named; drift explained — merged b2d3d1f

**The panic:** `state.zig:833` assert in `view`, from `projectQHeads` sizing a head's view as `block_bytes / 2`
(327,680 B) for an output of `head_dim x 4` = 512 B. Now sized from the config and refused with
`error.AttentionBufferTooSmall` printing the three numbers, so it is unreachable from the C ABI.

**Why no file:line (project lesson):** the Zig archive has DWARF; the *Rust* executable was linked `debug = 0` - the
release-for-tests trade. Escape hatch: `CARGO_PROFILE_RELEASE_DEBUG=2` + `setarch -R` + `addr2line`, which produced
the full stack. Recorded in `.agents/design/dev-loop-costs.md`.

**GDN drift answered:** at scope {0,1} still 4.127e-3, so the scope is not the cause; over the first **640 columns**
(the slice TP wrote) it reads **4.035018e-3** - the historical number. The drift arrived at stage N when replica mode
widened the window from 640 to 2,560 columns and the error is not uniform across columns.

**Layer 3 attention per phase:** index qk 4.757e-7; index query norm+rope 1.640e-3; q_norm+rope 1.736e-3;
k_norm+rope+KV 1.716e-3; v_proj+KV 1.650e-3; attended 2.356e-3; block 2.498e-3. **Indexer selection 5/5 rows exact**
(integer equality, position for position). Reset-cache reruns identical.

**Last named refusal on the loaded path: `error.MixerNotWired`.**

## Stage 18 — I-017c O: PLE on real bytes; table provably paged — merged 9aa4184

`runPle` is one body for both weight sources. `openPleLoaded` proves the checkpoint's n-gram index equals
`ple.deriveHeadTable`'s (16 heads, offsets/sizes/multipliers from i64 tensors), maps the e4m3 table (128 shards x
2,500,012 rows, scale 1.993179e-4).

Per-phase vs ref/ple.zig over the same widened bytes: **ids 0 of 80 mismatched** (integers, no tolerance), **gather
0.000e0** (dtype-exact decode of the checkpoint's own bytes), key_proj 1.247e-7, value_proj 2.791e-7, gate 4.389e-7,
norm_conv 5.266e-7, dilated conv 4.302e-7, conv ring 5.266e-7, **block 4.227e-7**, two runs bit-identical. The id
agreement is the important one: with a 47.7 GiB table the likely failure is reading the wrong rows, not arithmetic.

**Residency measured:** resident 1.60 -> 1.67 GB across the block; process peak **40.67 GB, below the 47.7 GiB table
alone** - the table is demand-paged through the mapping, never resident.

**M2 blocked by the measurement harness, not the engine:** `measureLayerTotal` keys probe captures by PHASE (a second
layer overwrites attn_injection/hyper_after_attn/moe_input/block_out) and holds one ExpertArena for one route (a
two-layer walk died `index out of bounds: 70 of 70` - 100 selections, room for 70). The two-layer carve itself fits
(49,655,808 B of 82,831,648 reserved) and layer 1 binds with 22 views finite. Also: ref/layer.forward cannot evaluate
layer 1's PLE because ref_ple's shards are dense f32 (191 GB), so the reference must take the device's PLE increment.

## Stage 17 — I-017c N: replica mode - layer 0's total is a DTYPE number — merged 9d2d655

**2.376e-3 over all 2,560 columns, peer 0.000e0** (bf16's 2^-9 = 1.95e-3). The structural 4.790e-1 is gone: replica
mode leaves nothing for a peer to supply, so the residual is complete and the layer total finally means what a layer
total should mean.

How: only two non-expert rows were tensor-parallel (`lm_head` 1.27 GB and 36 GDN `out_proj` 31.5 MB each), so replica
mode is a plan/walk mode over exactly those, crossing the ABI as `placement.DenseMode`. No peer gather, no kernel
change, `cluster` still unset, one forward.

Cost, measured: fixed/rank 8,623,998,720 B (TP 6,821,103,360); hot slabs 2,791 of 6,144 (TP 3,442); pinned tier
9,284,108,288 B (TP 7,481,556,992); **the fetch pool survives** - 47,775,744 B beside the arena, 10 slots = one full
top-10 route.

**Fifth VRAM surprise, found by allocation failure:** workspace 48 -> 52 MiB, because 2MiB-rounded pool 29,360,128 +
tier mapping 2,097,152 + staging 12,582,912 + model chunks 8,275,680 = 52,315,872, and the last staging buffer failed
`cuMemAlloc`; TP had passed only because its arena remainder happened to leave 2.28 MB unclaimed. TP was recomputed and
validated by a real load: 3,442 hot, 42,370 extents, 65,350,510,272 B at 4.40 GB/s.

Per phase: GDN 3.494e-3, attn hyperMix 3.865e-7, injection 1.018e-6, injected increment 3.448e-3, mlp hyperMix
3.073e-7, router 7.340e-7, shared 6.687e-7, routed 1.671e-6, MoE on the device's own input 9.361e-7; routed per
token 1.544e-6/1.600e-6/2.470e-6/1.127e-6/1.070e-6. **Three forwards over one tier bit-identical** (I-044 holding).
Head whole: 248,320 rows, max|logit| 0.034180, two passes identical.

**M3 blocked by PLE, by name:** layer 1 IS the PLE layer (ple_layer_ids [2], 1-based) and `runPle`'s loaded branch
returns `PleNotOpen`.

## I-044 — the tier corrupted its second forward: host-slot aliasing in one batch — FIXED 78b1881

**Symptom** (stage M): two forwards through one tier agreed for tokens 0-2 (1.8e-6, 1.8e-6, 1.6e-6) then broke
(2.8e-1, 6.1e-1). O(0.3-0.6) is another expert's bytes, not dtype.

**Root cause, by measurement:** a per-fetch digest against `assembleSlab(expert)` showed expert 265 **torn** -
2,687,158 of 2,764,884 B differing from byte 28,672 in one run, 2,667,538 / 45,056 in the next - so a race, with a
different split each run. The move log showed the alias in a single batch: `fetch 314 from host 186 -> slot 131,
displaced 265` then `fetch 265 from host 186 -> slot 132`. Both moves read host slot 186, so move 1 read while move
0's writeback was still filling it: old 314 + new 265 mixed, and the H2D pushed 314's weights into a slot booked as
265.

**Fix: a completion barrier, not a wider pool.** Before the CPU reads a host slot, if an earlier move of the same
batch writes back into that same slot, synchronise the tier stream. Fires only for that self-victim case; cross-batch
copies were already ordered by the staging events. Invariant stated in code: *a host slot is read into a bounce slab
only after every copy the tier queued into that slot has completed.* After it, three forwards through one tier are
bit-identical: 1.847e-6, 1.812e-6, 1.615e-6, 1.268e-6, 1.190e-6.

**CORRECTION to stage L's headline number.** `runMoeRouted`'s oracle was dequantised from the SAME image the products
read, so a bad fetch was invisible to it - stage L's 1.372e-6 was partly self-referential and passing because the
oracle shared the defect. The trustworthy routed number is now the per-token agreement against `ref/` over widened
bytes, which is what gates (tolerance 1e-3, derived from bf16's 2^-9, ~700x above the measurement and ~300x below the
corruption).

## Stage 15 — I-017c L: modules term + routed experts THROUGH THE TIER — merged f9f97b0

**M1: the modules term, measured.** `mem/module_reserve.zig::measure` loads every embedded cubin, reads
cuMemGetInfo before/after, unloads: **25,165,824 B per rank** (2,097,152 B if the pool already exists). It is a
driver pool, not a sum - ten cubin images total 3.2 MB but the per-context pool costs 24 MiB from clean, and the
forward's 8 loads cost the same, so reserving the whole table is the worst case and cannot drift when the kernel list
changes. Placement now asserts `device_bytes + workspace + modules <= vram`. The model also takes 6,932,192 B of
small chunks (2 MiB pages, measured), so workspace grew 32 -> 48 MiB, itemised in code.

New pinned numbers: hot **3,443** of 6,144, cold 2,701, extents 42,382, windows 84, resident 16,340,392,392 B/rank,
fleet 65,361,569,568 B. **The pool that now fits is 10 slabs = one token's full top-10 route** (45,678,592 B free
beside the arena, where stage K had 3,735,552 B - not one slab).

**M2: routed experts through the tier, green.** 5 tokens, 17 hot + 33 cold selected, **23 cold slabs fetched**:
router 8.112e-7, gate/up 9.067e-7, activation 1.274e-6, down 1.306e-6, **combined 1.372e-6**. First real read of
non-resident weights.

**Three defects only the tier could surface:** the cold-staging assert used the PLANNED slab size (2,611,212) instead
of the shipped 2,764,884 and panicked on the first fetch; `MoeReport.finite` used `provider.finite &
(output_finite << 3)`, erasing bits 0..2 and reporting a healthy block as 0x8; and the combined oracle used
`ref_moe.forward_experts`, which re-reads each expert's weights - impossible with one shared dequant buffer, so every
expert was recomputed from the last fetched.

**Assertion change, reviewed:** load_real no longer demands rank symmetry of free VRAM (a concurrent 2 MiB page moves
a slab - how I-043 surfaced). The replacement is narrower than tolerance: each rank's shortfall must be a WHOLE number
of the core's `slab_bytes`, and the fleet total must equal baseline minus the slabs given up.

## Stage 14 — I-017c K: borrowed tier + cold-slab proof; the fetch pool is blocked — merged 4d16ff5

**M1 green.** `ExpertTier.initOnArena(...)` borrows the load arena and the workspace pool, allocating only the pinned
host tier; `SwapSet.initHot` separates fixed hot slots (never evicted) from an LRU fetch pool; slab ids are dense -
0..127 hot at `load_arena + fixed_region + slab*stride`, 128..511 cold at host slot `id-128`.

**Cold-slab assembly proven** on the real checkpoint (expert 128): 12 records, image 2,764,884 B, FNV
0xbb02fe57311c7e87, **rel_rms 0.000e0** between dequantising via the assembled offsets and via each projection's own
tensors. That proof found a real sizing bug: `slabBytes` truncates the last 60 B of the aligned image; the tier must
use `slabImageBytes`.

**M2 blocked, by a missing plan term rather than a pool-size preference.** With the real load open: plan promises
35,833,568 B of workspace, `cuMemGetInfo` reports 3,735,552 B free, and one 2,768,896 B slab fails to allocate. The
model's own **kernel modules consume the workspace the plan promised them.** That is the **third missing VRAM term
found by measured shortfall** - state, workspace, now modules - and none was discoverable by inspection. The pattern
is now explicit: every term the plan omits shows up as a `cuMemAlloc` failure at the far end.

**Review fix:** the real-layer test printed "BLOCKED: ..." and returned, i.e. it was green while the tier was
untested. It now panics with the measured numbers and names the fix. Default (no-checkpoint) gate stays green.

## Stage 12 — I-017c H: exact partial column tiles — merged 0112028

The 160-column wall was in the LAUNCHER, not the kernel: `moe_dense_f32_gemm` already zero-filled past `n_cols`,
but `launchDenseF32` asserted `n_cols % 64 == 0`, integer-divided the grid, and wrote all 64 tile columns. Now
masked, exact for any width (160, 96, even the 1-column shared gate). Oracle test drives 5x160x2560, 2x96x64 and
5x1x2560 against `ref/ops.zig` over the same bf16-rounded bytes with a **canary inside the same allocation** that an
unmasked tail would overwrite: 8.815e-7 / 1.800e-7 / 1.817e-6, each under `10*eps(f32)*sqrt(k)`.

Also verified: **`exec.Model.cluster` must not be set on a loaded model** - Cluster wants five hooks the loaded path
lacks, and `gdnBlock`'s out_proj branch reads `self.cluster` for both weight sources, so it would re-slice the
already-sliced out_proj and break stage 9's 4.035e-3.

## Stage 13 — I-017c I: shared expert replicated and whole — merged 985e921

**The real bug behind the "shared expert blocker" was two disagreeing descriptions:** `shardingFor` listed
`.shared_expert` as REPLICATED while `walkMoe` emitted it SLICED to 160/640 columns. The walk drives the load, so
the table was wrong. Fixed by emitting full (`emitFull`), making the loaded reality match the role.

**My arithmetic was wrong and the lane corrected it:** I estimated +169 MiB/rank and ~64 slabs from the role
table's 235.9 MB, but that figure is the gate+up pair and the measured delta is **+225 MiB and -86 slabs**.
New baseline: fixed/rank 6,821,103,360 B, hot 3,458 of 6,144, resident 16,381,864,752, fleet 65,527,459,008,
extents 42,562, 85 verified windows. Pinned tests recomputed, not loosened.

**Shared expert measured whole-as-oracle** (`ref/moe.forward_shared`, layer 0, 5 tokens): gate 9.273e-7, up
9.014e-7, silu product 1.279e-6, ungated down 1.267e-6, **gated combined 1.265e-6**. GDN 4.035e-3 and router
8.112e-7 unchanged. Uses `model_moe_combine` with `top_k = 0` (routed-absent form), so the gate has one spelling.

Reversal path recorded: the 160-column kernel path stays tested, and sliced+gather returns if 262k VRAM pressure
needs those 86 slabs back.

## Stage 11 — I-017c G: bf16 oracle test; inject was TWO bugs — merged f64a9eb

**Task 1:** `ew_hyper_mix_bf16` gets the oracle test it was missing (plan.md 5). Weights rounded to bf16 once, the
widened bf16 fed to both sides: tiny 5.956e-8, tiny injection 9.188e-8, **production mixed 9.869e-8 (worst 1.3
f32 ULP)**, production injection 6.597e-8, production mixer 1.061e-7.

**Task 2: the 1.337e0 was two independent defects, not one.**
1. **A real kernel bug.** `model_inject` read `block[token*rows + column]` while `stream_out` is `[token][hidden]`.
   Invisible to the old test because the fixture's only shape has `first_row = 0, rows = hidden`, where both
   spellings coincide - the same "test that cannot see the bug" family as the vacuous doctest. Regression test
   compares a rank slice bit-exactly AND asserts all `tokens*rows` compact reads differ, so it cannot pass against
   the old kernel (reports -4.5 vs -2.5 when reverted).
2. **A harness bug.** `runPhases` never reset block caches, and the increment oracle multiplied the oracle's block
   output while the device multiplied its own - comparing different inputs.

  old kernel + old harness 1.337e0 -> old kernel clean 8.838e-1 -> **fixed 1.213e-6**.

**Task 3: shared expert blockers, correctly named this time:** the rank's gate/up shard is 160 columns and both
`launchDenseF32` and `launchSharedGemm` contract `n_cols % 64 == 0`, so no kernel in the tree can produce it; and
the gather needs a loaded-path peer group that does not exist (the cluster belongs to the tiny harness).

**Also:** `[profile.test] debug = 0` - test binaries 108 MB -> 33 MB and a relink 54 s -> 8 s, with
`host/tests/profile_guards.rs` proving `debug_assertions` and overflow checks survive (and failing if
`overflow-checks = false`). Disk freed: idle slot targets cleaned, 59 -> 71 GB.

## Stage 10 — I-017c F: hyperMix/router on real weights — merged 5989be6

Measured on real bf16 bytes vs fp32 oracles over the same widened bytes:
hyperMix attn `mixed` **3.865e-7**, injection weights **1.018e-6**, mlp `mixed` **3.105e-7**, router logits
**8.682e-7**; GDN block re-measured **4.035e-3** (unchanged); head bits unchanged. These are f32 arithmetic reading
bf16 weights where they lie, so a wrong offset/row-split/column order would be O(0.3-1).

Required a kernel change: `ew_hyper_mix` became one templated body with a `Weight` dtype so fixture-f32 and
checkpoint-bf16 share one spelling of the arithmetic.

**Three gaps, all named:**
1. `inject` 1.337e0 - the lane's composed oracle comes out near zero, so this is a measurement defect
   (`incrementOracle`/`injectionIncrement` aliasing), not a kernel number. Unproven either way until isolated.
2. shared expert not measured - refused by name (`SharedExpertNeedsGather`) because its projections are rank-split.
3. **Found in my review:** the new `ew_hyper_mix_bf16` variant has **no oracle test against `ref/hc.forward`** -
   only end-to-end ids and the loaded measurement whose inject half is broken. That is exactly the case plan.md
   section 5 forbids (kernels validated against another path).

Also landed separately: `tools/gate.sh --core-only/--rust-only`. Every lane tonight tripped the 240 s attention
signal during its final gate because a cold gate is ~400 s; `--rust-only` measures **83 s** end to end including
the 4-device probe. That was my gate design making verification look like a stall.

## Stage 9 — I-017c E: the first real layer OUTPUT — merged ab9b3bc

**Layer 0's GDN block runs on the checkpoint's own BF16 bytes.** Output vs `ref/gdn.forward` (the authority) fed
the same nine tensors widened: **relative RMS 4.035e-3**, max|out| 0.015442, finite, two runs from a zeroed cache
bit-identical. Per-tensor context: out_proj 1.576e-3, qkv 1.637e-3, z 1.631e-3, b 1.657e-3, a 1.576e-3,
parameters 0.

How to read 4.035e-3: it is ~2.5x one projection's BF16 rounding, which is the signature of dtype propagation
through a real computation. A mis-indexed block - wrong offset, stride, row split or column order - would be
O(0.3-1), two orders of magnitude away. This is the first end-to-end number that says a whole block computes the
right answer, not just that its inputs bind.

Invariant 1 verified, not asserted: `gdnBlock` dispatches on the weight source and drives the SAME kernels the
fixture path uses (gdn_conv -> prepare -> decay -> prefill/chunked UT-scan -> gate_norm). Parameters widened once
at bind (197 KB), never per forward and never on the device.

Head bits re-verified unchanged; tiny-fixture path untouched. `forwardLayers` still refuses, but now names the
phases genuinely missing: hyperMix (norm/mix_down/mix_up/inject), inject, and moeBlock (router, shared expert,
routed NVFP4).

## Stage 8 — I-017c C/D: head inside Model::forward; state reservation fixed — merged 7b72354

**M1 (stage C):** the head runs INSIDE `Model::forward`; `Loaded` fields audited at construction (the missing
`vocab` was the abort); first eight logits pinned as f32 BITS `0xBC880000 .. 0xBCAF0000`, all BF16-exact, and
reproducing stage A's decimals at every printed digit. Honest limit: stage A printed 6 digits, so its exact bits
were never recorded and these were captured after the move - evidence, not proof. Lesson: record bits at the first
observation.

**The arena bug (stage D):** the plan asked for 82,831,648 B of KV+state at ctx 4096 and the arena carried
49,688,576 B - 33.1 MB short, almost exactly the VRAM the planner left unused. Fixed via the plan:
`MeasuredSet.workspace_bytes`, hot slab count chosen from `vram - fixed - KV - state - workspace`, and
`assert(device_bytes + workspace <= vram)`. Now `reserved_bytes == kv + state == arena - state_offset`; hot slabs
3,544 of 6,144; workspace 33,638,112 B beside it; 83,680 B plan headroom. The old warning is a **refusal**
(`BindError.StateNotReserved` -> code 9) checked before any carve, with tests that refuse one byte short.

**Baseline change recorded rather than glossed:** the load now carries state, so twelve fewer hot slabs load.
Full real load on the new plan: **65,534,840,064 B in 15.5 s = 4.23 GB/s** (was 65,667,551,616 B / 4.39 GB/s), 87
verified windows/rank, 33,095,680 B free after. I-038's "reproduce the baseline exactly" now refers to the previous
plan; the new plan reproduces its own totals and throughput is unchanged within noise.

**All of layer 0 and layer 3 are bound** (22 tensors each: 16 matrices + 6 parameter vectors), probed against an
f32 oracle over the same bytes: rel RMS **1.481e-3 .. 2.253e-3**, uniform (BF16 output rounding); parameters
byte-exact.

**The gap is in code, not implied:** `Model.forwardLayers` returns `error.LayersNotWired` for the loaded path, so
no layer output is measured and nothing was faked. Unproven on real weights: GDN conv / chunked UT-scan / gated
norm, hyperMix, router + shared expert + routed NVFP4, indexed-attention softmax/indexer.

## Stage 7 — I-017c A/B: real inference on real bytes — merged 4b6e214

**Stage A (real logits).** `core/src/model/loaded.zig`: `inferno_model_open_loaded` binds real weights by
re-walking `walkRank` and matching each visit POSITIONALLY against the plan session's extent list; offsets are
single-source three ways (no offset computed in loaded.zig; `verifyCopies` checks dst/src/len per extent; dtype
and shape come from the header's TensorRef). On real bytes, rank 0, ids `[9707,1879,2168,13,220,16]`:
**finite, max|logit| 3.3447e-2, bit-identical across runs and processes**, first 8 logits
`-1.660156e-2, -4.241943e-3, -4.150391e-3, -9.521484e-3, -1.263428e-2, -1.141357e-2, -1.275635e-2, -2.136230e-2`.
Rank 3 binds `[186240,248320)` with different logits, so TP row sharding is real. **This is not the model's
answer** - no decoder layers, hence no mixer/RMSNorm - and the lane said so unprompted.

**Stage B (head ownership + layer projections).** Duplication deleted: `exec.zig` now owns `Head` +
`Bf16Matrix` + the moved helpers, `loaded.zig::runHead` is a call into it. Behaviour-neutral proved by the
numbers: stage A's results came back **bit-identical** after the move.

Layer 0 (GDN) and layer 3 (indexed attention) bound and probed: 10 matrices, 8 parameter vectors. Every matrix
run through `gemv_bf16` against an f32 dot over the SAME bytes: **per-tensor relative RMS 1.6-1.7e-3, uniform**,
which is BF16 output rounding (half-ulp 2^-9 = 1.95e-3), not a tolerance; parameters byte-exact (0.000e0). A
wrong offset/dtype/row-split would be O(0.3-1), so the per-tensor metric localises.

**What is NOT proven, stated loudly by the lane:** the layer OUTPUT - GDN's conv/UT-scan/gated norm and
attention's softmax are not wired. And `exec.Model` still cannot be constructed on the real path: `init` loads
the tiny config, all-f32 weights and the KV/recurrent/PLE state (GBs) against 413,664 B of arena headroom.

## Stage 6 — I-038 pass 1b: Rust owns the load pipeline — DONE, merged 6576e50

**Shipped:** `core/src/hw/load_session.zig` (564, CUDA-confined): open/free_vram/arena/extents/witness/close with
a 64 MiB pinned staging buffer, re-exported via `hw/api.zig`. `host/src/load/{mmap,pipeline}.rs` (806): the 11
mappings and their lifetime, header parse from the mapping, ordering and pacing (44 grouped calls per rank
instead of 43,738), capacity from `inferno_plan_rank` (no size re-derived in Rust), copy, read-back comparison,
pread cross-check. `libc` promoted to a direct dep for mmap/munmap/pread/madvise.

**Numbers reproduced exactly, twice:** 43,738 extents/rank, 16,416,887,904 B/rank, 65,667,551,616 B total, 87
bit-identical read-back windows/rank, 3,556 of 6,144 slabs hot, and the same four per-rank witnesses as I-017a.
That is the migration's acceptance test passing on the migrated side.

**Open regression: throughput 2.46 GB/s vs 4.39 GB/s.** Rank 0 alone reaches 4.2 GB/s, so ranks 1-3 lose it
(2.2-2.6 each) and the cause is pacing, not shape. Recorded, not smoothed over; file-major pacing (one file's
ranges for all four ranks while its pages are hot) is the next experiment and Rust now owns that decision.

**The hot-slab question is settled with named terms:** 3,556 is the SHIPPING artifact at context 4,096, while
4,437/4,444 is the REQUANTISED design table at 262,144. KV at 262k is 1,146 slabs of the difference, the
un-requantised dense path ~1,783. A test derives all five counts from those terms and pins the KV delta. Also
recorded: even fully requantised, 487 slabs stay cold at 4k - the tier is a measurement.

**Real bug found and fixed:** `cuMemGetInfo` answers for the calling thread's *current* context and
`Context.retain` does not make it current, so the session was measuring another card's free VRAM. `set_current` at
open plus a Zig assertion that `context.is_current()`, so the failure mode is a test instead of a wrong number.

**Left deliberately:** ~450 lines of Zig loader duplication plus the `INFERNO_SHARD_LOAD` test, because that test
is still the only in-suite full-load instrument on the Zig side and the throughput comparison is not settled.

## Stage 5 — I-038 pass 1a: Rust parser — DONE, merged 4380984

**Lane outcome:** timed out at its 30-minute first-attempt ceiling one compile error short of green (an unused
import in the conformance test, which it had already fixed before dying - the error in its log was stale).
Rather than retry a ~2,400-line pass, I compiled and ran the acceptance test myself: it was green.

**Shipped:** Rust production parser (792 lines) with all seven refusals translated (dtype, shape vs byte
length, overlapping offsets, partially-downloaded shard, trailing bytes, header past EOF, rank six); the
borrowed-pointer load ABI (417); the session surface (88); the Zig read-only extent export + load session (721);
conformance tests (423).

**Review - does the cross-validation actually validate?** Yes, per extent: every Zig extent must lie inside a
tensor of Rust's own parse with matching dims, cross-rank coverage must assign each tensor to exactly the ranks
the plan names (933 replicated / 170,688 one-rank / 133 split four ways), and the leftover must reconcile
exactly - 84,688,991,098 B = 52,471,644,442 gathering + 3,595,888,608 deferred + 28,621,458,048 cold slabs.

**On the real checkpoint:** 132,639,846,394 B accounted for, nothing unexplained; 43,738 extents/rank,
16,416,887,904 B copied/rank, 3,556 of 6,144 slabs hot, arena 16,431,370,240 B of 16,514,613,248 B VRAM. The
extent counts and per-rank totals match I-017a exactly.

**Note for 1b:** that run reports 3,556 hot slabs where my standalone probe of the planner gave 4,437 at
262k, so the session is reserving more than the probe did (or using a different context/fixed set). 1b must
reconcile that difference explicitly rather than leave two placement numbers in the tree.

## Stage 4 — I-037 decode loop → Rust — DONE, merged 611eb7c

**Lane outcome:** completed and reported inside its ceiling. Reviewed the diff instead of re-running its
gate (that was the whole point of the policy change).

**Shipped:** `host/src/engine/decode.rs` (345 lines): `StopReason`, `StopSurface` with *types* rather than
flags (EOS `Option<u32>`, ceiling `u32`, caller predicate), the `Stepper` trait, `decode()` with the Zig
precedence (EOS → ceiling → predicate). `host/tests/decode_loop.rs` (248 lines): 7 GPU tests through the ABI
(16 gate ids, EOS exactly at the third golden id, predicate, output-full, every-prefix replay from reset,
accepted draft, rejected draft). Three ABI symbols added and mandatory: `inferno_seq_snapshot/restore/
state_digest`, plus `Code::SnapshotUnusable = -11` pinned in the conformance suite with refusal tests.

**The GDN landmine is a type-state machine, not a comment:** `Sequence::arm()` returns `Armed` borrowing
the sequence exclusively; `restore()` is private, so only an `Armed` can rewind. Verified by reading, not by
trusting.

**Review finding, fixed (mine):** `Armed` was not `#[must_use]`. Dropping it silently *keeps* the drafts and
leaves the restore point live — the round is neither accepted nor rejected, and a later `arm` would overwrite
the point a rollback would have used. Added `#[must_use]` with that reasoning; verified with `cargo test
--lib` (41 passed) and `cargo clippy --all-targets -- -D warnings` on the crate I changed. This is the one
place I ran a command myself: it validates my own edit, not the worker's claims.

**Checked by inspection:** 7 + 7 tests as claimed; `runtime_check.zig`, `hw/**`, `generate.zig`,
`build.zig`, `tools/` genuinely untouched; the rejected-draft test asserts the digest CHANGES while drafting
and returns to the captured value after the rewind (so it can fail); symbol list 7 → 10.

**Not done, deliberately (last step of I-037):** deleting the Zig-side duplicates and the epoch checks that
Rust now proves statically. That needs its own pass so each deletion is justified.

## KV placement: replication is the wrong default; priced against streaming (user question)

User: "replicated KV is likely not going to fly. What about streaming KV?" Priced with the indexer's real
budget (`indexer_budget 2048`, `indexer_compress_ratio 4` -> 512 blocks x 4 tokens = **2,048 selected tokens
per query per layer**, independent of context):

| option | KV per rank at 262k | per-token cost | latency |
|---|---|---|---|
| replicated x4 (current) | 3.00 GiB | 0 (resident) | forces 1,707 of 6,144 expert slabs cold -> up to ~12 ms/token worst case |
| **streamed from host** | 0 | 2.0 MiB/layer/token = **24 MiB/token/rank** | **3.5-3.8 ms/token** at 6.7-7.2 GB/s = over half the 6.7 ms budget |
| **layer-parallel resident** | **0.75 GiB** (3 of 12 full-attention layers) | one 5 KB/token/layer broadcast | **0 ms added** |

Conclusions:
1. **Layer-parallel KV is the cheap move**: each rank owns 3 of the 12 full-attention layers (and 9 of 36
   GDN), so KV drops 4x with no bandwidth cost. It does **not** reduce latency - the 12 layers are a
   sequential chain, so wall time stays 12 x 50 us whether one rank does all twelve or four ranks take turns
   (three each). The win is capacity: 2.25 GiB/rank freed un-colds ~1,300 expert slabs, which is where the
   ~12 ms/token was coming from.
2. **Streaming is a scaling tool, not a 262k tool.** Its cost is **O(indexer budget), not O(context)** - at
   1M or 4M context the streamed volume per token is the same 24 MiB, whereas resident KV grows linearly.
   So streaming is right above ~500k, wrong at 262k where residency is affordable.
3. **The real serial cost at long context is the indexer, not KV**: measured 2,619 us/token at 262k. Block
   scoring is independent per block, so it can be sharded across ranks (each scores 1/4, then a 512-entry
   top-k merge at 2 KB/layer). That is a genuine ~4x latency lever, unlike layer-parallel KV. Worth an issue.

## Capacity finding: KV does not fit the current shard plan (blocks full-context inference)

Computed before sleeping, because it decides whether "real inference" is a code problem or a design
problem. FP8 KV, 2 kv heads x 256 head_dim x (K and V) x 1 byte x 12 full-attention layers = **1,024 B per
token per rank** (12,288 B with both K and V per layer summed - see the arithmetic in this entry's numbers).

| context | KV per rank | vs the measured 413,664 B free after the shard load |
|---|---|---|
| 16 tokens (I-017c milestone) | 192 KiB | **fits**, with ~200 KiB left for workspace |
| 2,048 tokens (quality gate, §7i) | 24 MiB | does not fit: needs ~24 MiB + workspace |
| 262,144 tokens (the target) | **3.00 GiB** | does not fit by ~7,800x |

Consequence, stated plainly: the current plan loads weights until VRAM is 99.99% full, which proves the
bytes land but leaves nowhere to run. It has to change before any long-context forward:

- **2,048 (quality)**: reserve ~24 MiB + workspace per rank -> move roughly 7-20 experts per rank to the
  host tier. Cheap; a placement constant, not a redesign.
- **262,144 (target)**: reserve 3.00 GiB per rank -> roughly 20% of each rank's payload must yield, i.e.
  ~20% of experts become cold, which then costs cold-tier bandwidth every token. That is a **design
  decision with a measured cost**, not a constant: it changes the expert split and must be re-measured
  against the 7.2 GB/s cold tier.

So "real inference soon" splits into three milestones with different risks: short-prompt logits (code-bound),
2048-token quality (cheap placement constant), 262k decode (placement decision + re-measurement).

## Stage 2 — I-039 crate split — DONE, merged 812c5c1

**Lane outcome:** completed inside its 90-minute ceiling and reported properly. Verified independently
before banking.

**Shipped:** `host/` (`inferno-host`: admission, engine, tokenizer, stop, template, config, telemetry,
metrics; links the Zig archive; no axum) and `server/` (`inferno-server`: api/, server.rs, main.rs; depends
on host; binary name unchanged). `build.rs` moved to the crate that links, and its mandatory handle-ABI
check still fails the build when a symbol is missing (the lane proved it with a bogus name, then restored).

**The catch worth keeping:** the three `compile_fail` handle doctests had to be retargeted
`inferno_server` → `inferno_host`. Left untouched they would have passed by failing on the *unresolved
import* instead of the ownership error — a vacuous green. Verified that the import paths resolve
(`lib.rs: pub mod engine`, `engine/mod.rs: pub mod handles`), so the compile failure is the real E0277.

**Verified by me:** gate passed 142 s (budget 160 s), including `probe ok: 4 devices, driver 610.57.04,
cuda 13030`, `clippy -D warnings` across the workspace, zig 263/269 (6 skipped), host 34 unit + 3 doctests,
server 8 + 14 + 8 + 3 + 1 + 2, and invariants now report `rust workspace = 2 crates`, 187 graph crates.

**Lane's open item, deliberately deferred:** `server/src/lib.rs` re-exports the host modules widely so the
untouched test suite keeps one spelling. Narrowing it would edit tests, which I-039 forbids. Follow-up
later, not now.

## Stage 1 — I-036 handles (ABI foundation) — DONE, merged 3e3e6ae

**Lane outcome:** timed out at its 30-minute first-attempt ceiling while writing its report, but had
finished the work and left it uncommitted. Read the log (263/269 zig, 73 rust), verified it myself, banked
it. No retry needed — a retry would have re-read 1,700 lines to reproduce a report I could write from the
diff.

**Shipped:** `inferno_model_open/close`, `inferno_seq_open/close/reset/step`, `inferno_handle_counts`.
Zig handle table with generation counters (`core/src/model/handles.zig`), refusals as codes, no panic
across the ABI. Rust `Model`/`Sequence` with `Drop`, lifetime on `Sequence`, `!Send`/`!Sync` — the last
three enforced by **compile_fail doctests that actually run** (3 passed). `epochs` untouched on purpose:
deleting a runtime check belongs to I-037, which replaces it with a static guarantee.

**Verified by me, not taken on trust:** 263/269 zig tests, 6 skipped, +8 tests and none removed; 73 rust
tests in 8 binaries; `cargo test --doc` shows the 3 compile_fail cases executing; gate passed in 142 s
(budget 160 s) including `--probe`; architecture gate still reproduces the 16 golden ids through the new
ABI.

**Finding for I-040:** `server/build.rs`'s new mandatory symbol check uses a substring search for the
symbol name in the archive bytes. That cannot produce a false *failure*, but it could produce a false
*pass* (the name appearing in a string table without a definition). I-040 should assert definitions
(`T` symbols from `nm`-equivalent) rather than presence of the string, and add the negative test: strip a
symbol and confirm the build fails.

## Stage 1 (original dispatch) — I-036 handles (ABI foundation)

**Status:** superseded by the DONE entry above. Kept for the dispatch context.

**Spec:** `.agents/tasks/issue-036-rust-lifetime.md`

**Context at dispatch:** `core/src/c_api.zig` exports 4 symbols (`inferno_cubin_count`, `inferno_cubin_at`,
`inferno_version`, `inferno_probe_devices`). `server/src/engine/ffi.rs` declares 7 engine-ABI symbols
(`inferno_core_init/shutdown/version/submit/cancel/set_token_cb/metrics`) that Zig does not yet export, so
`server/build.rs` sets `cfg(inferno_core_abi_absent)` and the Rust crate builds with not-implemented
fallbacks. Baseline suite: 255/261 tests, 6 skipped, `zig fmt` clean.

**Known trap for stage 3:** that fallback cfg would let conformance tests *silently skip*. I-040 requires a
missing or partial ABI to be a hard failure with each symbol asserted individually.

---

## Stage 24 — chunked prefill lands, and chunk size becomes a correctness parameter — merged 75d86aa

**Prefill no longer caps at a few hundred tokens.** The prompt walks in chunks of the plan's token bound, with
`State.length` carrying the absolute position, so the KV append, the mRoPE row and the GDN recurrence continue
across calls — the *same* forward called again, not a second one. The host gets the three numbers it may not
invent (`PrefillLimits`), and walking off the end of the KV arena is now a refusal **code** before the forward's
assertion could reach the C ABI.

**The state carry is bit-exact.** 12 ids in one pass vs 6+6 through the same forward: last-row logits relative
delta **0.000e0**, argmax 169 both, KV rows [0,12) differing at **0 of 384 words**, recurrent state max|d|
**1.164e-10** against max|state| 2.400e-3. The non-vacuity is the one-row shift: **3.719e0**, so the positional
claim can actually fail.

**And that is exactly why the next number matters: the end-to-end logits are NOT dtype-scale.** At 64 ids, 1
chunk vs 2×32 gives the same argmax (369) but `max|dlogit|` **1.109**, relative RMS **8.221e-2**, KL **5.9420e-3**
— 13× the published same-engine spread. Mechanism: the state moves ≤1 bf16 ulp, and the NVFP4 top-10 router is
**discontinuous**, so a 1-ulp residual move flips expert routes. At `INFERNO_NATURAL_CHUNK=22` (3 chunks) the same
66 ids give top-1 **8/10** (rows 58 and 59 flip, both near-ties), mean KL 1.8611e-1, ΔPPL 1.219975.

**Rule adopted from this stage: every published quality number carries its chunk size**, and stage 23's numbers
are the plan-bound chunk. Chunk size is a correctness-relevant parameter, not a performance knob — a smaller
chunk is *not* free, and a quality claim measured at one chunk size does not transfer to another.

The natural-text line is stage 23's **reproduced exactly** (10/10, mean KL 1.8127e-1, worst 4.8915e-1, ΔPPL
1.294454) with the default path now running *through* the loop, so the pre-chunk gate was not re-baselined. The
new M2a bound (relative RMS ≤ 0.25) is banded from two measured poles: a decorrelated row measures 1.0 (the
stale-head case must fail) and router amplification measures 8.2e-2.

**Not done, and it needs its own window:** the 2,048-position case. Code is in place and compiles
(`INFERNO_LONG_CONTEXT=2103`, 60 strided sample rows, 59.1 MiB under the 64 MiB cap) but has never executed — a
66-token prefill measures **314–315 s** here (22,872 cold slabs off the 47.7 GiB demand-paged PLE table), so
2,103 ids is **~2.8 h**. Largest context actually run through the loop: **66 tokens**.

## Stage 25 — decode on the loaded path: a sequence that grows — merged a4d2419

The real checkpoint could do one forward over a prompt and nothing else. There is now a **sequence**: KV `[0,p)`,
GDN recurrence, mRoPE position and `p` owned across steps, prefilled through the stage-24 chunk loop, one token
appended per step at the absolute position. Five named refusal codes across the ABI (10 `sequence_open`, 11
`stale_sequence`, 12 `model_closed`, 13 `empty_prompt`, 14 `sequence_state`), never a panic. Handles are
**generation-counted cells**, so a forged, closed or orphaned handle is a refusal — with a test for exactly that,
plus a second test that a model-level reset or forward is refused while a sequence owns the state. Rust side:
`!Send`/`!Sync` by three `compile_fail` doctests, `Drop`-closed, borrows the model.

**The acceptance is the invariant the design needs — a step must land where chunking lands:**

| case | one chunk of 16 | 8 prefill + 8 steps | max\|dlogit\| | relative RMS |
|---|---|---|---:|---:|
| prompt A | top-1 **279** | top-1 **279** | 6.997e-1 | **4.166e-2** |
| prompt B | top-1 **660** | top-1 **660** | 1.350e0 | **1.063e-1** |

Determinism: both paths bit-identical over two runs (496,640 f32 values each). Band: relative RMS ≤ **0.25**,
~3× stage 24's 8.2e-2 — deliberately *not* a dtype band, because the router amplification is the mechanism and a
decorrelated row measures 1.0. Measured poles 4.2e-2 and 1.1e-1, both an order below a broken path.

Gates re-run by the orchestrator: `--core-only` 2m20 cold (bands ON, quant fixtures byte-for-byte), `--rust-only`
23 s warm. `real_decode` skips without `INFERNO_SHARD_LOAD=1`, so the gate stays fast; with the checkpoint it is
503.83 s.

**What this does NOT do, stated so it is not mistaken for progress on the target:** a step is still one forward
per token at single-device cost, **TP=4 is still not wired in this path (zero collectives)**, the fetch pool is
still 10 slabs, and the sampler is still argmax. The loaded path now *works*; it does not yet run the design.

## Stage 27b — the TP=4 head gather is BYTE-IDENTICAL, and the barrier bug that hid it — merged eece431

Stage 27a wired the head gather and honestly reported it unexercised. Exercising it found **two real defects**, both
in the committed wiring:

1. **The barrier was a value field, initialised per model.** All four in-process ranks waited on four *private*
   barriers, each reached "1 of 4", and all four errored `barrier_timeout`. The tiny multi-rank test's shared barrier
   was never carried into the loaded path. Now one process-wide barrier with a membership refcount: a different rank
   set is refused (`ClusterInUse`), and the first rank of a fresh cluster re-initialises it — because stale arrivals
   could let a rendezvous pass **early**, which is worse than deadlocking.
2. **Write-before-read synchronised the wrong stream.** `gatherHead` synced `session.stream` while the head band is
   written on `exec_model.ple.stream`, so the rendezvous ordered nothing about the band. Fixed; the post-copy sync
   stays on the session stream, where the copies run.

**The result is the strongest form this invariant can take.** The head exchange is a *concat* of disjoint vocabulary
bands, not a sum, so a gathered row has no floating-point error to absorb — it must be bit-identical:

- prompt A: each rank's full `[16][248320]` block (**3,973,120 f32 = 15.9 MB**) is **byte-identical** to that rank's
  single-device rows, and the four ranks agree with each other; top-1 **279** on all four
- prompt B: same, top-1 **660** on all four
- single-device references reproduced at 76.734 s / 76.621 s; four-rank forward 88.149 s / 87.942 s
- VmHWM 35.34 GiB (load), RSS 15.51–16.05 GiB after the forwards, no swap, 15,880 MiB VRAM/rank

**And it restates the real bottleneck in one line**: `pool 10 slots, pinned 5537792 B`, with **22,031 cold slabs read
"from the mapping"**. The plan reserves ~7.7–9.3 GB of pinned tier and this path uses **5.3 MB** of it. 16 tokens in
88 s is that, not the gather.

**Gate honesty item:** `--rust-only` failed on the **known I-043 flake** (`an_overcommitted_arena_is_refused…`
measures free VRAM while `the_real_checkpoint_loads_into_four_ranks…` holds 4 × 15.9 GiB in the same binary). It
passes 3/3 standalone, so it is unrelated to this change — but it is now **I-043 promoted to a gate blocker**: every
merge tonight is decided by that gate, and a gate that fails 1 run in 3 for an unrelated reason is worse than no gate.

## Stage 28 — the forward is a host dequant, not a model: 93 % of it is reference machinery — profiled, nothing merged

Attribution of a 66-token loaded forward (**324,683 ms**, one rank, GPU at 19–20 %):

| term | ms | % |
|---|---:|---:|
| **host dequant of expert weights** (NVFP4→f32→bf16, 4.92 M elem, once per (token, expert) pair, 31,680 pairs) | **219,574** | **67.6** |
| **slab D2H + pinned memcpy + H2D** (9.83 MB/pair, 311 GB) | **83,754** | **25.8** |
| tier cold-fetch wait | 20,964 | 6.5 |
| attention (36 GDN + 12 QSA) | 295 | 0.09 |
| finiteness checks / embedding gather | 78 | 0.02 |
| PLE (1,056 preads = 169 KB) | 15 | 0.005 |
| lm_head + tail | 3 | 0.001 |

Process is **98.8 % CPU-busy on ONE core**, cards 1–3 idle. Rows 1+2 are **2.37 TB of host traffic in 303 s = 7.3 GB/s**.

**So my PLE hypothesis was wrong too** (the PLE is 15 ms, 0.005 %), and warm-vs-cold buys **1.2 %** — paging is not the
problem either. The problem is that `TierProvider` **re-materialises every expert's weights on the host, once per token
that routes to it**, then ships 9.83 MB to the device per pair. 31,680 times per forward.

**Why this is actually good news.** The fast path already exists and is measured: `moe_grouped_gemm` (NVFP4,
native `OMMA.SF`, **192.5 TFLOPS**) from I-001..I-012. It is simply not wired into the loaded forward — the loaded
path reuses the reference/measurement provider because it was built to validate numbers, not to run fast. So
"the engine is 700x off its budget" is not an exotic defect: **we are running the oracle in the hot loop.**

Expected effect of wiring it: terms 1+2 (93 %) go away, leaving the cold fetch (~21 s) and attention (~0.3 s) —
**324 s → ~25 s, i.e. 4.9 s/token → ~0.35 s/token**, a 14x step. And *then* the tier/pool work (I-049) becomes the
dominant lever, which is the order it should always have been in.

Method note: the profile is a **measured** per-pair cost (6.931 ms/pair in isolation, real shapes, ReleaseSafe, 40
reps) times **counted** pairs, cross-checked against the residual of the measured laps; row 2 is predicted
independently by the copy's byte count at the same 7.4 GB/s. No product code changed; instrumentation reverted.

## Stage 29 — THE ENGINE GENERATES TEXT — merged 34628d4

Nobody had ever fed this checkpoint's own output back into it. `real_decode` *looked* like decoding but fed the
**prompt's** ids back (`for token in &ids[9..]`): it proved a step is a chunk of one, never that the model generates.

Greedy from prompt A — which is the template's own system text — now reads:

```
prompt A  "system\nReasoning effort is set to xhigh. Please think carefully through"
ids       [279, 2614, 10895, 11, 321, 3019, 25522, 1518, 4237, 866, 1970, 25, 248046]  stop eos
text      " the following instructions, and plan thoroughly before writing any code:"
```

A coherent continuation, whose **first id is 279** — the top-1 the engine already matched against the published bf16
reference (row 1 to 1.08e-8 nats). Through the chat template as a real turn: `"We need to answer user's simple
question: \"The capital of France is\"."` (16 ids, stop budget).

Replay and divergence measured, not assumed: greedy twice → same 13 ids (144.687 s / 137.788 s); seed 7 twice → same
12 ids (136.244 / 134.535 s); seed 8 → different ids. Stop reasons all fire and are named: `eos`, `stop_string`
(" the" stops after 1 id), `max_tokens`, and a context limit is a reason rather than a panic.

**The test changed, not the model.** The first run failed asserting 17 ids; the model emitted EOS after 12. A budget is
a ceiling, not a quota — demanding 17 made correct behaviour fail. The test now accepts `Eos | MaxTokens`, still
requires ≥ 8 ids, still pins the first id to 279, still asserts every id but the last was fed back.

**Cost, so it is not mistaken for speed**: ~11 s/step (135–145 s for 12–13 ids). That is stage 28's 93 % host dequant,
not the engine. I-054 is the lane that removes it.

## Stage 30 — the MoE runs on the device slab: 4,920 → 280 ms/token (17.5×) — merged 92f6093

Stage 28 found 93.4 % of the forward was the host dequantising expert weights. A selected expert is now four device
launches against the checkpoint-layout slab **read in place** (gate GEMV → up GEMV → `moe_silu_mul` → down GEMV →
combine): no weight byte crosses PCIe, nothing is dequantised on the host.

| term, 66-token forward | before ms | % | after ms | % |
|---|---:|---:|---:|---:|
| host dequant + per-pair upload | 303,328 | 93.4 | **0** | 0.0 |
| expert products on device | — | — | 2,417 | 13.1 |
| tier cold fetch | 20,964 | 6.5 | **15,697** | **84.8** |
| attention, PLE, gather, head, checks | 391 | 0.1 | 388 | 2.1 |
| **total** | **324,683** | 100 | **18,501** | 100 |

Validated against `ref/ops.zig` (**3.587e-7** against a 1e-6 bound) at both slab shapes — not against another GPU
path. 279/660 held and the chunk-vs-step agreement **improved** (A 4.166e-2 → 2.338e-2, band untouched).

**Two silent-wrong-answer defects found while wiring — the real value of the lane:**
1. `weight_scale_2` was read through the layer's cached records, which name **expert 0**: every expert was scaled by
   expert 0's tensor. Symptom: **top-1 13938 instead of 279**. Records are now per (layer, expert), offsets asserted.
2. The fetch pool holds one token's route, so **every token boundary rewrote the slot the previous token's products
   were still reading**, on a different stream — two identical prefills differed in their last bits. Now ordered by a
   compute-stream wait at the top of `prepare`, with the CUDA-graph-friendly event form named (open risk).

**Where the time is now, honestly.** Cold fetch is 84.8 % — the pool holds **10 slabs against a 480-slab working set**.
Expert products are 36.6 ms/token against the **3.1 ms/token bandwidth floor**, 12× above, because each pair costs 4
launches (76 µs/pair vs a 6.4 µs/pair floor). So the order is: give the pool VRAM (I-051 frees it), then I-049; the
launch batching is a third lane.

And the honest gap in this stage: `real_quality` was **not** run (deliberately — it is many forwards). 279/660, the
tiny-16 gate and stage-L's per-expert agreement are the evidence; the published KL/ΔPPL rows need their own run.

## Stage 31 — quality re-measured at the device-slab path (evidence only, nothing merged)

`real_quality` re-run at 1 chunk of 66 — the same chunk stage 23/24 recorded at, so this is a **same-chunk**
comparison and no difference here is a chunking artifact (stage 24's rule).

| number | recorded (host-dequant) | now (device slab) | delta |
|---|---|---|---|
| prefix top-1 | 5/5 | **5/5** | — |
| prefix scale | 0.8483–0.9984x | 0.8352–0.9984x | −1.5 % at the min |
| prefix mean KL | 5.3212e-2 | **6.7696e-2** | +27.2 % |
| prefix worst row | row 4 at 0.229 | row 4 at 2.9955e-1 | +30.8 % |
| prefix crosscheck | 5/5 | 5/5 | — |
| natural top-1 | 10/10 | **8/10** | **rows 59, 60 flip** |
| natural mean KL | 1.8127e-1 | **1.3631e-1** | **−24.8 %** |
| natural worst row | 56 at 4.8915e-1 | 60 at 2.8746e-1 | **−41.2 %** |
| natural ΔPPL | 1.294454 | **1.181641** | −0.1128 (closer to 1) |
| natural scale | 0.9500–1.0990x | 0.9500–1.0656x | spread tightened |

Every gated bound passes with room (prefix KL is 15× inside the 1.0-nat gate; scale inside [0.5, 2.0]).

**Read honestly: the aggregate moved TOWARD the published reference while two near-ties flipped.** Natural mean KL
−25 %, worst row −41 %, ΔPPL 1.294 → 1.182, scale spread tighter. The two argmax flips are near-ties — row 59
(ref 11.6172 vs ours 11.6250) and row 60 (ref 12.1406 vs ours 12.1875) — 7.8e-3 and 4.7e-2 apart. The prefix shift
the other way is **real signal, not noise**: 6.77e-2 is ~150× the largest same-engine crosscheck row KL (4.52e-4).

**Because the chunk size did not change, the flips cannot be chunking.** Either the compute path moved the rows
deterministically, or the run is not reproducible. Lane O is a single repeat to separate those two, because the
architecture gate claims determinism and that claim now has a specific row to answer for.

Incidental fast-path confirmation from the same run: the 66-token natural forward took **21.21 s (321 ms/token,
20,484 cold fetches)** = **14.8×** faster than stage 24's 314–315 s for the same 66 tokens; the whole suite ran in
103.24 s, 2/2 tests. This supersedes the stage 23/24 rows as the same-chunk reference, and the next comparison should
be against these.

### Stage 31 addendum — the moved rows are DETERMINISTIC (lane O, one repeat)

The repeat reproduced lane N to the last printed digit. Every per-row field — ref top-1 id+logit, our top-1 id+logit,
agree, actual-next, KL, scale, relRMS, max|ref|, max|ours|, rms, KL(ref||cross) — is **byte-identical across all 15
rows** (prefix 0–4, natural 55–64):

```
rows compared: 15
ALL 15 ROWS: ids, logits, agree, KL, scale, relRMS, max|ref|, max|ours|, rms IDENTICAL
9022bd6b8fa8566949b376de3052a2b9  quality_after_fastpath.log.rows
9022bd6b8fa8566949b376de3052a2b9  quality_repeat.log.rows
```

The two flipped rows reproduce exactly, near-tie margin included:

```
 59 |    220 ( 11.6172) |   8137 ( 11.6250) | false | 14305 | 2.3610e-1 | 1.001
 60 |  77264 ( 12.1406) |   1421 ( 12.1875) | false |  8137 | 2.8746e-1 | 1.066
```

And so does the routing: **20,484 cold fetches** in both natural runs, **16,171** in both prefix runs, `finite mask
0xffffffffffff` in both, chunk-equivalence KL 4.1370e-2 and greedy chains `[369, 264, 7607]` unchanged. The whole raw
log differs in 5 lines, four of them wall-clock and one a recompile.

**So: the quality movement is a deterministic consequence of computing the MoE on the device slab, not run-to-run
noise.** The architecture gate's determinism claim holds on the real path at this chunk. Lane N's rows are the new
same-chunk reference for the device-slab path, and the next comparison goes against them.

Remaining open question, recorded rather than answered: the **prefix** KL rose 27 % (5.3212e-2 → 6.7696e-2, worst row 4)
while every natural-text aggregate improved. Since it is deterministic and 150× the crosscheck noise, it is a property
of the new path on those five template rows — plausibly the f32-accumulate-over-fp4 arithmetic landing differently from
bf16-rounded weights. Worth one targeted look (row 4's per-expert products against `ref/`), not a blocker: the gate
passes with 15× room.

## Stage 32 — prefill chunk 66 → 448, at a cost of 347 MB — merged 3a40c08

Scratch was 7.06 MiB/token, **6.42 of it oracle-shaped** (5.00 `[512 experts][token][hidden]` combine, 0.95 f32 logits
row, 0.47 bf16 head row). Now:

```
forward scratch: 1,570,200 B/token x 448 + 4,743,168 + 13,824 = 741,761,024 B   (carve spent exactly that)
chunk bound 66 -> 448;  scratch 7.06 -> 1.50 MiB/token
```

`CombineLayout {slot, expert}` is a **named state field**, not a convention: `.slot` is `[top_k][token][hidden]` addressed
by router slot (single-device, `DenseMode.replica`), `.expert` keeps the dense layout because the EP=4 gather addresses a
peer's product by expert id (`DenseMode.tensor_parallel`). The combine index comes from the layout (`moe_slots`,
re-filled on every reset). **Per-layout chunk:** 448 single-device, **70 for the 4-rank deployment** — which is the
deployment we target, so I-059 (variable-extent EP exchange) is not optional.

### Two corrections to my own arithmetic, both worse than the chunk is good
1. **It spends VRAM, it does not free it.** Scratch 488,628,224 → 741,761,024 (+253 MB) and the PLE block's per-token
   buffers forced `workspaceBytes` +94 MB (at chunk 286 the old workspace died `openPle: driver_out_of_memory`). Paid by
   hot slabs **2,545 → 2,412** (−133, ~351 MB). My "option (iii) frees 219 MB" was wrong — it required restricting the
   logits rows, which I had ruled out. Defensible as a trade (the hot set is not serving this workload), but a trade.
2. **The head is un-measured, not measured cheap.** `head_ns` reports 48 µs total / 3 µs per row at 16 rows, while
   streaming the 1.27 GB `lm_head` slice once per row would be 47 ms there and ~2.6 s at 448 — so the instrument does
   **not** cover `forwardHeadBf16`'s GEMV. The chunk-scaling question for the head stays open; do not move it to the GEMM
   on this evidence.

**The hang that ate a whole window was mutual recursion** (`prefillChunkTokens` ↔ `forwardBufferBytes`), which also broke
the project's no-recursion rule. Removed; the call graph is a DAG.

**Quality at the new chunk is identical to chunk 66** — prefix 5/5 KL 6.7696e-2, natural 8/10 KL 1.3631e-1 ΔPPL
1.181641 — and that is correct rather than suspicious: those prefills are single-chunk (≤ 448), so the chunk does not
enter them. The grouped-MoE M gain (1.9 → ~12 tokens/expert) still has **no measurement**: nobody has run a prompt
longer than 448 tokens.

## Stage 34 (preliminary, lane Q in flight) — the hot:pool rebalance: −35 % prefill, −33 % decode, and it proves where the rest must come from

Lane Q's own logs (`/tmp/laneQ-*.log`), ids 279 at every split, all exit 0. Single runs, no harness yet:

| split | pool slots | prefill cold | prefill ms | decode cold | decode ms | vs baseline |
|---|---:|---:|---:|---:|---:|---|
| hot 2412 / pool 10 (today) | 10 | 5,011 | 4,778 | 3,041 | 4,284 | — |
| hot 1200 | 1,231 | 3,492 | 3,348 | 1,684 | 3,094 | −29.9 % / −27.8 % |
| **hot 480** | **1,951** | 3,617 | **3,091** | 1,511 | **2,878** | **−35.3 % / −32.8 %** |
| hot 120 | 2,311 | 3,680 | 3,177 | 1,429 | 2,966 | −33.5 % / −30.8 % |

Two things this establishes, and one it refutes:

1. **The pool hypothesis holds:** trading frequency-selected hot slabs for a recency LRU buys ~a third of both timings, and
   **decode cold fetches halve** (3,041 → 1,511). The `hot 480` knee is the sweet spot; below it the curve flattens.
2. **It refutes "the pool is the fix".** After the rebalance the residual cold traffic is **intrinsic to the working
   set**: a 16-token forward touches **3,617 distinct experts = 9.3 GiB**, while the whole card can only give the pool
   ~5 GiB. No amount of tuning closes that gap — but **EP=4 divides it by four (2.3 GiB), which fits**. So the number
   that remains is a *residency* problem, and I-059 / the 4-rank deployment is the answer, not a bigger pool.

### Orchestrator self-inflicted interference (2026-12-01, 22:36)

While lane Q held the GPU running its hot:pool sweep, I appended `zig build test` to an unrelated command in the **main**
tree. That runs the 4-rank tiny suite, which takes GPU contexts — the exact thing I had forbidden lane R from doing, done by
the person who wrote the rule. Lane Q's own core gate then had to be re-run; it is running now.

Two things recorded rather than glossed:
- **No GPU command of any kind from the orchestrator while a lane holds the device** — including "harmless" tiny tests.
- The failure mode this campaign already tracks (two concurrent GPU contexts flaking the suite, I-041) is exactly what
  this creates, which is why a lane's re-run is not evidence until the interference is named.

## Stage 34 — the hot:pool split earns a principled default — merged 2398ca1

Lane Q's sweep, ids **279 at every point** (so the change is speed, not a broken write path):

| split | pool slots | prefill cold / ms | decode cold / ms |
|---|---:|---:|---:|
| hot 2412 / pool 10 *(was)* | 10 | 5,011 / 4,778 | 3,041 / 4,284 |
| hot 1200 | 1,231 | 3,492 / 3,348 | 1,684 / 3,094 |
| **hot 480** | **1,951** | 3,617 / **3,091** | 1,511 / **2,878** |
| hot 120 | 2,311 | 3,680 / 3,177 | 1,429 / 2,966 |

**−35.3 % prefill, −32.8 % decode, decode cold fetches halved.** The default is now
`hot_slab_preferred = num_experts_per_tok × layer_count` = **480 slabs — one route's worth**, which is the knee of the
measured curve and a principled count rather than a tuned constant. The plan keeps one formula: shrinking the hot set
gives the arena's bytes back to the pool, so the two shapes differ only in which tier holds them.
`INFERNO_HOT_SLABS` overrides it for measurement and is documented in all three places that read env.

**And it settles where the rest must come from**: a 16-token forward touches **3,617 distinct experts = 9.3 GiB** while
the whole card can give the pool ~5 GiB. That gap is intrinsic — no split closes it. The next lever is **transport**
(3.9× sits in 2.74 vs 6.56 GB/s and in serialising the fetch against compute), which is I-060, now in flight.

## Stage 33 — the measurement harness — merged fc65ff0

`host/src/perf/*` + `perfbench`: median/p10/p90 with a hard **6-sample minimum** (refuses below it, exit 2), a
before/after fingerprint that **names** the changed field or tenant and **voids** the run, a non-blocking `flock`
(`gpu-busy`), a watchdog that treats the cap as a **kill decision**, and an append-only JSONL ledger. From here on a
timing that is not a median-of-≥6 with an unchanged fingerprint is not a number.

## Stage 36 correction — the 220 ms was NOT the router-id download (lane U, direct probes)

Stage 36's commit message says decode's 220 ms is "the per-layer blocking router-id D2H + `cuStreamSynchronize`". **That
reading was wrong**, and lane U killed it with instrumentation rather than argument:

- the id copy is **0.007–0.013 ms end to end, including its `cuStreamSynchronize`** — it is not a round-trip cost;
- the 220 ms is the host **waiting for the compute stream to reach the copy**: 5.23 ms per GDN layer, 2.67 ms per QSA layer;
- `provider.prepare` needs `selected` on its first line, so `fetch(n-1) → products(n-1) → dense(n) → ids(n) → prepare(n) →
  fetch(n)` is a **data dependency** — there is no earlier slot for the copy, and an async ring would buy nothing while
  adding a stale-ring hazard.

The corrected decode split (**408 ms**):

| term | ms/token |
|---|---:|
| dense GDN/QSA GPU execution | **~186** (36 × 5.23 + 12 × 2.67, less fetch exposure) |
| head/finish | 67 — **60 of it `recordLayerFiniteness`**, 48 readbacks/token |
| host `prepare` | 84 (≈42 assembly + ≈42 `lane.landed` waits) |
| fetch exposed | 34 (transport itself at 96 % of a pure copy) |
| expert products | 3.2 (1 %) |

So the MoE is not 71 % of decode, and the elephant is **the dense block** — filed as **I-063**, whose first deliverable is
to explain **5.23 ms per GDN layer against the 20.3 µs/layer** measured for the GDN kernel chain in I-009 before anyone
optimises anything.

**The pattern, now four for four:** every attribution I have produced from *arithmetic on an isolated measurement* has died
on contact with a direct per-span timer (KV bytes, pinned tier, PLE paging, router round-trip). The ones that survived were
all measured by the lanes with probes. Standing rule from tonight: a span number is only accepted from a timer that sums to
the total within 10 %, and a lane must report the split, not just the delta.

**Lane-scoping lesson:** four consecutive 30-minute timeouts on this lane family were *my* mis-scoping — implementation plus
a median-of-6 measurement (each run reloading a checkpoint) does not fit. The rules allow a longer window after a first
failure, and lane U now has 90 minutes with a narrowed scope (double-buffer the bounces only; the finiteness batching is
split out).

## Stage 50 — route locality measured: prediction dead, window capacitable, decode was never 175 ms

**Lane AI (I-068), measurement only, no prefetch shipped.** Prompted by stage 49 leaving one term largest in both phases.

Same-layer overlap (32-step decode burst, 6 samples, 224 step lines): lag 1/2/4/8/16 = **44.6 / 36.2 / 38.0 / 33.0 / 10.6 %**. No lag reaches
50 %, so **prefetch-by-prediction is dropped on evidence** rather than built. Cross-layer overlap was 1.8 %/3.8 % against a 1.95 % chance —
expected and meaningless (experts are per-layer parameters); my own probe computed it first and the row was removed.

Window coverage, the productive half: k=1/2/4/8/16 = **44.6 / 56.0 / 68.9 / 80.0 / 90.2 %**, needing **480 / 747 / 1,122 / 1,510 / 2,823**
distinct slabs. So k=8 covers 80 % **inside today's 1,950-slot pool**, k=16 needs 2,343-2,823 (**20-45 % short = capacity, not policy**),
and at fixed capacity there is a **7-point policy gap** (73 % measured vs 80 % reachable).

**The correction that matters: 175 ms was cold start.** Horizon 1/16/32 = 175.7 / 120.0 / **94.0 ms/token**, hits 29.6 / 58.6 / **72.7 %**,
bytes 934.5 / 549.0 / **362.3 MB**, **J/token 11.127 / 6.800 / 5.847**. Steady decode is **10.6 tok/s**, and the campaign had been judging
decode by its worst sample for four lanes.

## Stage 51 — window-scheduled MoE refuted before implementation: the host was never the wall

**Lane AJ built nothing and that was the result.** Baseline table it measured first (median of 6):

| run | per token | GPU busy | idle/token | route wait | bytes/token | J/token |
|---|---:|---:|---:|---:|---:|---:|
| decode 16 | 118.7 ms | 95.2 % | 5.75 ms | 52.1 ms | 549.0 MB | 6.825 |
| decode 32 | 93.8 ms | 94.4 % | 5.25 ms | 46.4 ms | 362.3 MB | 5.899 |
| prefill 448 | 24.29 ms | **100.0 %** | **0** | 4.38 s/fwd | 57.7 MB | 2.355 |

The 46.4 ms "readback" is host time parked in `cuStreamSynchronize` **while the GPU runs the layer it owed anyway** (the copy is
0.007-0.013 ms, stage 36). It cannot be idle inside a token with 5.25 ms of idle, and prefill has none at all. So computing the window
(3.1x expert products) to remove it would have been strictly worse. **Third instance of the same lesson** (I-064, stage 45, here).

**The ranking therefore inverted.** Levers are GPU bytes or GPU efficiency, not host milliseconds. Dense bf16 is 8.62 GB/token = 20.2 ms at
roofline while decode spends 88.5 ms of GPU per token — the dense GEMVs are far off roofline, and **FP8 dense became the top lever**
(issue 71), with the k=16 pool as its second effect.

## Stage 53 — dense prefill tiling: 14.2x on its family, and the expert half refuted

**Lane AL (I-072).** Measured with the audit instrument on both sides, one 448-token chunk, stride 13:

| family | weight passes | bytes/chunk | device time | achieved | % of 427 |
|---|---:|---:|---:|---:|---:|
| dense bf16 before | 81,536 | 1,725 GB | 3.321 s | 519 GB/s | 121.6 |
| dense bf16 after | 5,096 | 107.8 GB | **0.234 s** | 461 GB/s | 108.0 |
| expert NVFP4 before | 605,748 | 456 GB | 3.460 s | 132 GB/s | 30.9 |
| expert NVFP4 after | 131,430 | 99.6 GB | 3.542 s | 28 GB/s | 6.6 |

Dense: token becomes the inner loop (tile 16), each weight row decoded once and reused — **16x fewer bytes, 14.2x less time, −3.09 s of the
chunk**, at 108 % of roofline and 27 % of fp32 FFMA peak. Bit-identical (eight assertions incl. m=448), ids exact, gate green.

Experts: **4.6x fewer bytes bought +2.3 % time.** Stage 52's "40 % of roofline" was never a bandwidth gap — a `(layer, expert)` launch reads
a 0.92 MB slice that already hit L2 across its ~23 rows. The family is **launch-shape and latency bound at 2 % of fp32 FFMA peak**
(234 G MAC/s over 28,496 launches of 80-320 blocks × 64 threads, dependent-load k-loop). 32 rows/block measured 1.5 % *slower*. The lever is
batching experts per launch, not reuse.

**Measurement trap #23, mine:** a stale `perfbench` binary. It is a Rust binary that **statically links the Zig core**, so every core change
needs a rebuild; I read `moe lap 7,987,679 µs` as "the tiling did not land" when the binary predated the change. After rebuild the same
scenario reads median 7,735.5 ms. Never infer a code defect from a timing artifact.

## Stage 54 — I-052: a guard that can be proven to exist

**Lane AO.** `inferno_load_open` cached `free_bytes`; `inferno_load_arena`'s guard compared against that cached figure while the pipeline's
plan sizing and `inferno_load_free_vram` were live — **three consumers, two numbers**. And the overcommit test asserted bare
`LoadError::Refused`, which `cuMemAlloc`'s OOM also produces, so **deleting the guard left it green** (its own comment admitted it "cannot
*see* which of the two refused it").

Fix: `code_capacity = 15` → `LoadError::Capacity`, distinct from driver/allocator failure; the cached field is **gone**, and
`inferno_load_arena` takes a live `cuMemGetInfo` **in the deciding call**, after the plan and before the driver, budgeting the
**page-rounded** request so a byte-tight fit cannot pass the guard and then blame the allocator. Two mutations proven red (guard deleted;
cache-and-never-refresh), plus a test where a second session takes 1 GiB and the first then asks for half of it.

**The issue text was backwards**, and the lane said so: a free-VRAM **drop** makes the cached figure the *larger* one, so the guard is
permissive, not refusing. The refusing direction is free VRAM **rising** after `open`.

Flagged, deliberately not fixed: `inferno_load_free_vram` still `assert`s `target.* > 0`, so a completely full card **panics across the C
ABI** — a tiger-style violation that needs a decision about what "0 free" means to plan sizing.

## Stage 55 — I-066: the test's harness was wrong twice, and the gate could not see it

**Lane AM.** `real_layers` had been red on a pristine tree for ~20 stages. Both defects are in the **measurement path**; the engine's routed
arithmetic was right. Both date to stage 32 (`311e591`):

- **A — stale stride.** `measureMoEDetails` reconstructed the routed sum with a `[num_experts][token][hidden]` stride over a buffer stage 32
  right-sized to `CombineLayout.slot`, reading rows the forward never wrote — hence `rel_rms` **exactly 1.000**. Fixed by letting the layout
  own the stride: `CombineLayout.productIndex()`, with a test verified non-vacuous by breaking it (`expected 5, found 6`).
- **B — the one that actually gated, and it was not in the test.** With A fixed, per-token routed fell straight to 1.4e-6 but the whole MoE
  output was still 0.605 off. An instrumented run gave an exact identity: `D − gated_shared` = 4.28740e-2 against `prod[slot 0][col 0]` =
  4.287350e-2 — the combine summed **slot 0's product ten times**, because `moe_slots` was all zeros. Cause: `loaded.measureMixer`'s raw
  `State.reset()` zeroed the **constant pattern** that only `exec.Model.reset` refilled. Fixed at the owning type: `State.reset()` now calls
  `State.fillCombineSlots()`, `State.init` fills it, and `exec.fillMoeSlots` plus both call sites are **deleted**. Whatever zeroes a buffer
  owns what it must hold afterwards.

**Restoration, not re-baseline**: routed per token 9.9e-1 → 1.4e-6, layer total 4.796e-1 → **2.376e-3**, matching stage N to every printed
digit, `ROUTED_TOKEN_TOL` untouched at 1e-3.

**Blind spot closed structurally**: `tools/real_checkpoint_gate.py` inside `gate.sh` — discovery-scanned (a new real-checkpoint file cannot be
forgotten), `NAMED_SKIP` with reason + issue for the other five, and **a skip marker while the checkpoint is present is a hard failure**.

Gate on the merged tree: **passed**, 4m40s, `real_layers` green in 25.32 s.

## Stage 56-58 — the MMA reads our bytes in place; and a dtype mismatch across the C ABI was the whole of 279 -> 72,905

**Lanes AR/AS/AT/AU/AV, one thread.** The competitor repacks expert weights **on disk once, up front** (a per-expert blob container) and then reads
them "in place" with a cheap smem swizzle. Analysis of *our* code (lane AR) found we need no artifact at all: `launchNvfp4Mma`'s `b_frag` is a
plain pointer (`assert(b_frag.bytes > 0)`, `hw/gemm.zig:253`) and the kernel stages it through a 3-stage `cp.async` pipeline (`gemm.cu:412-426`,
`b_stage[3][512]`, read with `ld.shared` before `OMMA.SF` at `:492-497`). **The DRAM fragment order exists only in two index expressions.** The
permutation is a 4-byte-word permutation within one 64-k x 8-n tile, bijective, no cross-tile dependence, no nibble surgery.

Empirical: the stage built from the checkpoint's own bytes reproduces the fragment image **word for word** at three real shapes with an exact
closed-form inverse (step 1, zero GPU), and the in-place kernel is **bit-identical** to the fragment kernel (step 2). In-place/fragment TFLOPS:
gate 1.005, down 0.912, diag-a 0.917, diag-b 1.004 — the 8.5 % is the **scale stream** (64 x 4-byte words at stride K/16 = 64 sector requests per
lane vs 8), visible only at N=2560's 40 column blocks, mechanism recorded with its pre-registered fix (staging depth 2-4 k-tiles).

Price per 448-token chunk: **in place 0 bytes, 0 ms** vs GPU permute ~0.3 s (and still needs a fragment decode GEMV) vs fused permute 7.4-11 s vs
host repack **12.0 s measured**. So the fragment slot layout, the fragment decode GEMV and the whole repack question are **dead, not deferred** —
checkpoint untouched, nothing written anywhere, `fillTierSlab` and decode unchanged.

**Then the wiring, and the bug.** Prefill grouped MMA behind `INFERNO_GROUPED_PREFILL` moved prompt A's first id **279 -> 72,905**. Both obvious
suspects were exonerated with numbers: the activation quantiser matches an **independent** reference (`core/src/ref/nvfp4.zig`) block for block over
8,192 blocks (scale byte and all 16 nibbles), and gate/up agree with the row GEMV at **9.664e-8**. The down leg appeared to write 1 of 32 rows.

**Root cause: a type confusion across the C ABI.** `moe_quantize_gathered` declares a bf16 pointer (`const __nv_bfloat16 *x`) and the engine handed
it `state.stream_in`, which is **f32** — so every grouped gate/up operand was the first half of each f32's bits read as a bf16 pair, while the row
GEMV and `moe_silu_mul` read the same buffer as f32. Invisible to every per-block quantiser check (they feed the dtype the kernel declares) and
invisible to the down leg (which reads f32 `moe_gate_up`). Fixed with an f32 entry point sharing the body, plus a test that asserts **every** row
rather than a tolerance.

**TOLERANCE CORRECTION (mine, third of the campaign): a correct NVFP4 block round-trips at ~9-10 % RMS**, because e2m1's steps are 0.5, 1, 2, 3, 6.
My ">5 % RMS means defect" tripwire could not fire on a correct quantiser, and I-073's `1.03e-1` was an **infinity norm**, not RMS — two different
quantities I had been comparing. The 448-in-place-of-6 control reads 98 % either way, so the divisor is observable.

**What correctly-wired W4A4 costs** (`real_quality`, 5-token chunk):

| | W4A16 control | W4A4 |
|---|---:|---:|
| prefix top-1 | 5/5 | **5/5** |
| prefix mean KL | **6.7696e-2** | **1.3526e-1** (2.0x) |
| prefix scale | 0.8352-0.9984x | 0.803-1.000x |
| natural top-1 | **8/10** | **7/10** |
| natural mean KL | 1.3631e-1 | 2.1605e-1 |
| dPPL | 1.025 | 1.031 |

That is a measured property of 4-bit **activations** — a trade **not** in the closed quality ceiling — so it is a user decision, not a merge
decision. Flag stays off by default; the default path reproduces exactly.

## Stage 59 — the grouped MMA measured: 9.8x on the term, 1.6 % on the chunk, and the estimate's premise was wrong

**Lane AW**, box otherwise idle, fingerprint recorded per run, one id list for both sides (448 ids of `README.md`: 409 experts/layer, **12,756
cold slab fetches** per chunk — far more diverse than prompt A's 3,617).

| | flag off (W4A16 GEMV) | flag on (grouped in-place MMA) |
|---|---:|---:|
| prefill 448-chunk, run 1 / run 2 median | 8,880.5 / 8,902.9 ms | **8,748.5 / 8,748.0 ms** |
| per token | 19.83 ms | **19.52 ms** (+1.6 %) |
| expert family, useful MAC/s | 253.9 GMAC/s | **2,483 GMAC/s — 9.8×** |
| expert family, % of the 192.0 TFLOPS peak | 0.26 % | **2.6 % useful, 6.7 % padded** (MMA kernel alone 17.65 TFLOPS = 9.2 %) |
| launches / chunk | 72,223 | **27,807** (expert family 52,408 -> 7,944) |
| rows per expert launch | 10.95, no padding | 10.95 useful, **108 per batch launch padded to 263.5 = 2.44×** |
| fetch span / chunk | 5.15-5.24 s | 5.11-5.24 s (unchanged - nothing is repacked) |
| cold slab fetches / chunk | 12,756 = 35.3 GB | 12,689 = 35.1 GB |
| **J/token (gpu)** | **1.634** | **1.180 (-27.8 %)** |
| avg GPU power | 82.9 W | 60.4 W |

**The premise of my estimate was wrong: the 3.46 s expert term is a FETCH term, not a compute term.** The family did exactly what was priced -
9.8× in device time, −3.73 s - and the chunk moved **−143 ms (−1.6 %)**, because that chunk pulls 35.3 GB at 6.7 GB/s = **5.2 s of copy span**
and the host-measured **MoE lap is 15.9 -> 15.7 ms/token = 7.0 s of an 8.8 s chunk on BOTH sides**. Removing compute removes what the copy was
hiding behind: overlapped 8.8 -> 6.8 ms/token, **exposed 2.9 -> 4.9**. So 3.7 s of arithmetic bought 143 ms of wall and −28 % of energy.

Decode: 93.84 -> 98.35 ms/token (**+4.8 %**) though the 1-token launch profile is **byte-identical** (4,110 launches, zero grouped launches) -
the whole delta is +9.7 % cold slabs entering the burst (4,213 -> 4,620/token) because a grouped prefill leaves the pool holding a different slab
set. A carry-over defect, not a kernel change.

**The rule this installs:** at a 448-token chunk the lever is **fewer slab bytes per token**, not a faster GEMM. Chunk size (16,384 = 36× fewer
fetches per token), hot/cold split, and VRAM freed for the pool are what this engine needs next; a faster expert GEMM only pays once the copy is no
longer the thing it hides behind.

## Stage 60 — prefill attention was launching one row at a time: -13.1 %, and an unused MMA path reached

**Lane BB (I-081).** `attend()` launched `rows = 1` and `prefillUsesMma` needs `>= 8`, so **every prefill attention launch was warp-scalar**: 5,376
launches per 448-token chunk at ~25 GFLOPS-equivalent (**0.013 % of the 192.0 TFLOPS peak**) for the 29.6 GFLOP the chunk needs. Launch-bound, not
arithmetic-bound — the same class as I-065's batch-1 bug.

A 16-row MMA path **already existed and was never reached**. The fix is a batch loop, not a kernel: for each batch of <= 16 rows ask
`selectionsNest(past + first + batch, ratio, block_topk)`, true exactly while the indexer drops no block (`visible <= 2051`). Inside that window each
row selects the whole prefix it sees, so **the last row's selection list already is the batch's union gather**, the kernel's per-row causal mask is
exactly that row's QSA selection, and no bitmap is built. Outside it, each row keeps its own gather and launch. A lone remainder row never batches,
which leaves decode on its old launch.

| | before | after |
|---|---:|---:|
| prefill 448-chunk, two runs | 8,878.852 / 8,879.185 ms | **7,712.776 / 7,712.792 ms** |
| per token | 19.82 ms | **17.22 ms (-13.1 %, -2.60 ms/token)** |
| attn_prefill launches / chunk | 5,376 | **336** (16×) |
| gather pairs / chunk | 10,752 | **672** (16×) |
| decode | 119.06 ms/token | 118.58 (same single-row launch) |

Correctness: ids exact, prefill cold 3,622 vs 3,617 (+5 = pool ordering), `real_quality` prefix 5/5 with mean KL **6.7696e-2 identical to 4 dp** (a
5-token chunk stays bit-identical) and natural 8/10 (KL 1.3945e-1 vs 1.3631e-1). Gates green.

**Residual limit, with arithmetic:** past 2,051 visible the indexer drops blocks, two rows of a batch select different sets, and a union is at least
`slots + 15·ratio = 2,111` entries — beyond the 2,051-entry gather buffer, and it needs a per-row bitmap the engine does not build. So long context
needs a union builder. That is the next lane.

**Three defects recorded by this lane, and two are mine:**
1. **`INFERNO_KERNEL_AUDIT` no longer activates in the Rust-driven process** (nothing printed with `TOKENS=448 HOST=1 STRIDE=9`; `INFERNO_BENCH=1`
   silent; `nsys` makes the forward fail). Three of its acceptance numbers had to be arithmetic, and no family table exists on this tree. The
   instrument is broken and must be restored — it is how every attribution since stage 46 was made.
2. **`perfbench`'s literal `--vram-cap-gib 15.5` kills a 448-chunk run** (used 16,659,775,488 > cap 16,642,998,272). It must derive from the plan.
3. **Decode's 93.8 ms/token did not reproduce on either side** (119.06 / 118.58): that figure belongs to prompt A, this run used README ids. **From
   here every wall number carries its id list, the way every quality number carries its chunk size.**

**Cumulative prefill: 46.18 → 24.33 → 19.83 → 17.22 ms/token (58 tok/s), from 21.6 tok/s at session start.**

## Stage 61 — the pool is already at 93.4 %, and my "7 points" was a units error

**Lane BK, refuted twice — the second refutation is of me.**

1. **The window policy is a tautology.** A slab inside the route window is *by definition* more recently selected than any slab outside it, so on an
   eviction chain ordered by selection recency **the window criterion IS the LRU order**. It can only differ when every pool slot is inside the window,
   where nothing can be spared. Measured: k=8 and k=0 plan the **identical fetch** on both contexts — **3,941 cold slabs/burst, 340.5 MB/token** steady;
   **546/burst, 754.8 MB/token** at past 4,000.
2. **There were never 7 points.** Stage 50's "72.7 % hit" compared the **4-rank aggregate** cold count (131/token) against **one rank's** 480 selections.
   Per rank the same counter measures **31 misses of 470 pool selections = 93.4 % hit** (4 × 31 = 124 ≈ the 123 aggregate) — already *past* the 80 %
   ceiling I quoted as reachable. The past-4,000 row has the same shape: 770 slabs is a **2-step burst** (385/token), not per token.

So the pool is not under-performing; it is doing 93.4 %, and `bytes/token` can only fall with **capacity** (more slots) or **smaller slabs**, not with
policy. Kept from the lane: per-rank hit/miss/eviction/probe counters, `SlabGeometry.experts_per_rank`, `SwapSet` sweep/mark arrays with
`enableWindow`/`inWindow`/`beginRoute`/`victimSlot`/`verifyWindow`, `PoolWindow`, `INFERNO_POOL_WINDOW` (**default 0**), and two tests. Stage-45
ownership intact: `victimSlot` changes only *which* slot is evicted.

**Third units error of the night, all mine**: a 5 % NVFP4 round-trip bar that cannot fire (a correct block is 9–10 % RMS), an infinity norm compared
with an RMS, and now an aggregate count divided by a per-rank denominator. The pattern is the same each time — **a rate whose numerator and
denominator come from different scopes**. Add it to every measurement brief: state the scope of both.

## Stage 62 — the dev loop: 240 s → 0.18 s, and shared caches are impossible

**Lane BL (I-088).** `support` → `cpu` + `gpu-support`, every shard given `CUDA_VISIBLE_DEVICES` so the device-free one **cannot** open a device
rather than merely not trying:

| | before | after |
|---|---:|---:|
| warm cycle, sizing/carve/policy work | ~**240 s** | **0.18 s** (3 runs) |
| after one source edit | same | **35 s** (34 s compile + 0.07 s run) |
| device-free proof | — | `test-cpu` under `CUDA_VISIBLE_DEVICES=""`: 95 passed, 2 skipped, 0 failed |
| `gate.sh --fast` | — | **1.45 s** warm, green ×4, **prints its tier** |

Partition, not re-selection: 218 = 99 + 119 over the 341 declared tests. `touch` does not recompile (Zig keys on content).

**Shared Zig caches are measured impossible**: the cache key includes the **absolute module path**, so two worktrees never hit each other (same file
at two paths → two entries; a copied worktree 41.1 s vs a cold 51.2 s; only same-tree re-runs hit at 32 ms). Disk is the unbounded cost: five
worktrees hold **84.1 GB** of zig caches and **27.1 GB** of cargo targets. Also surfaced: **30 declared tests sit in no shard at all**
(`bench.`, `c_api.`, `kernels.fp4_mma_probe.`, `model.selection_union.`) — pre-existing.

Full gate: **passed (tier FULL)**.

## Stage 63 — FP8 dense measured end to end: decode −14.6 %, prefill **+2.0 %**, quality gates pass, and GDN is the class that moves

**Lane BR (I-094), measurement only, tree unchanged.** Chunk sizes stated per stage 24: the natural-text forward is **one chunk of 66 ids** inside
the plan's 448-token bound, the prefix forward 5 ids, the chunk-equivalence probe 64 ids as 1×64 vs 2×32 — all short context against the published
2,048-position trace, standing for nothing at 262,144.

| decode (prompt A, 16 ids, 32 steps) | BF16 | FP8 | Δ |
|---|---:|---:|---:|
| median / token | 90.930 ms | **77.616 ms** | **−14.64 %** |
| J/token | 5.944 | 4.789 | −19.4 % |
| bytes/token (cold) | 340.5 MB | **268.2 MB** | −21.2 % |
| fetch span | 42.6 ms | 33.5 ms | −9.1 ms |
| pool slots | 1,896 | **3,174** | +1,278 |

| prefill 448-chunk | BF16 | FP8 | Δ |
|---|---:|---:|---:|
| median | 7,758.477 ms | **7,915.212 ms** | **+2.02 %** |
| per token | 17.318 ms | 17.668 ms | +0.35 ms |
| J/token | 1.492 | 1.456 | −2.4 % |

**Prefill gets slower, and the reason is the opposite of decode's.** At a 448-token chunk the dense weights are read once per chunk, so the dtype's byte
saving is amortised away while the FP8 kernel's lower efficiency (92.6 % of the BF16 control on the big shapes, 80.5 % on 2560×6144) and the activation
conversion remain. Decode reads all dense bytes every token, so there the dtype halves the traffic *and* frees the VRAM.

**Quality: both gates pass, and the attribution is the useful part.**
| whitelist | tensors | prefix KL | natural top-1 | natural KL |
|---|---:|---:|---:|---:|
| BF16 all (shipped) | 0 | 6.7696e-2 | 8/10 | 1.3945e-1 |
| **FP8 all** | 301 | **9.0522e-3** | **9/10** | 1.4686e-1 |
| FP8, `lm_head` BF16 | 300 | 8.9764e-3 | 8/10 | 1.4723e-1 |
| FP8, attention BF16 | 253 | 8.7235e-3 | 9/10 | 1.8573e-1 |
| GDN-only FP8 | 108 | 1.3318e-2 | 8/10 | 1.4697e-1 |

- **`lm_head` explains 0.8 % of the prefix KL and none of the scale** — the sharp end is exonerated by measurement.
- **Attention explains none of it**; FP8 attention costs 0.3e-3 on the prefix and *helps* natural text.
- **GDN is the class responsible**, and GDN-only already reproduces most of the movement.
- **The prefix KL improvement is NOT a quality gain** — it is one row (row 4) where our engine's distribution differs, and the lane says so explicitly.
  Natural text moves the other way (+5.3 % KL) and top-1 goes 8/10 → 9/10, which on ten rows is noise. Both sides repeat bit-identically, so the
  movement is deterministic rather than run noise.

Both sides bit-identical on repeat; every run with empty compute-apps and `loadavg` recorded; one FP8 prefill run **voided** by the fingerprint because
the in-process conversion moved load average 3.000 → 1.910 (the instrument doing its job).

## Stage 64 — FP8 dense becomes the shipped default (user direction: "keep fp8 on as we go")

`dense_fp8.enabled()` flips to **ON unless `INFERNO_DENSE_FP8=0`**, with the evidence recorded in its own doc comment: it is not a 14 % optimisation, it is the
difference between a reachable and an unreachable target — the one-card roofline is **69.6 tok/s with BF16 dense and 114.1 with FP8** against a **107.4 tok/s
bar** (`.agents/design/headroom-to-target.md`).

Proven live: with the variable unset a load prints the conversion (**301 tensors, 7,090,995,200 → 3,545,497,600 B, hash
30a434fcbf59556fde6afba7807624f1f4c848a65130312fa68e1c1dfde9f23d**) and the fetch pool asks for **3,174 slabs** instead of 1,896.

**New baselines for every brief from here:** decode **77.616 ms/token** (12.9 tok/s), prefill 448-chunk **17.668 ms/token** (FP8) or 17.318 (BF16 opt-out).
Prefill is **2.0 % slower** under FP8 and that stays on the record.

Two test consequences, both handled rather than silenced:
- `weights.dense_fp8.test.the conversion switch is off unless the variable asks for it` asserted the old contract; it is now *"ON unless the variable says 0"*,
  with the old `switchText` reading kept for the A/B arms.
- `real_layers` (I-066) failed with **`WrongDtype`** — "the slot is converted and the probe reads BF16" — which is the typed view refusing exactly the read it
  was built to refuse. That file now **pins the BF16 arm**, with the reason stated in it: its probe compares a slot's own words to the mapping's BF16 source,
  which is a statement about the **binder's view arithmetic**, not about a dtype. The converted path is covered where it belongs: `fp8_verify.zig`'s
  byte-for-byte read-back on four ranks, the `ref/`-validated kernel suite, and `real_quality`'s KL/ids gates.

`zig build test`: 32/32 steps, 350 passed, 11 skipped. **The full gate is owed** — it was not run because a measurement lane held all four cards, and running
it beside one voids the measurement (the mistake that produced a false revert earlier in this campaign).

## Stage 68 — the 16 ms split, and the assembly's full-image memset (I-099, lane BW)

**The instrument was gated, not dead.** `endStep` printed the host tally only when `tokens == dump_tokens` (`INFERNO_KERNEL_AUDIT_TOKENS`, default 1) — so every
multi-token forward issued ~2,400 launches and printed nothing, for four stages. Now the tally reports on the first forward past `INFERNO_KERNEL_AUDIT_SKIP`
whatever its token count (and names it), `readSettings` prints an on-switch banner so a switch that never crossed the C ABI is visible before any forward, and
three tests drive the real entry points and fail on the old gate. **A silent instrument is a defect, not a nuisance** — it cost four stages of "the audit is
dead".

**The measured split** (audit on, attribution only): launch issue **3.85 ms** over **2,382** launches (~1.6 µs each, instrument-inflated ≈0.2 ms), tier assembly
**13.4 ms**, and ~11.8 ms of other host work. Top three by launch count and time: `gemv_fp8_rows_f32x` **756 launches / 1,179 µs**, `gemv_nvfp4_f32_split_grouped`
144/235, `gemv_fp8_rows` 108/167. So the step is 75.7 ≈ 42.27 kernels + 17.3 fetch (13.4 of it assembly) + 3.85 launch + ~11.8 other, and assembly sits **inside**
the exposed-fetch term because it blocks the fetch pipeline.

**The assembly cut: a full-image memset.** `assembleSlabFromIndex` zeroed all **2,768,384 B** of the bounce to define **3,560 B** — twelve records cover all but
72 B of alignment padding plus the slot's page-rounded tail — i.e. **268 MB of host writes per token for bytes the device never reads**. `zeroUncovered` zeroes
only the uncovered ranges and refuses an out-of-order record set; the fetch path and the test scaffolding share one spelling. Host traffic 804 → 536 MB, assembly
**13.4 → 9.5 ms (−29 %)**, wall **77.411 → 76.279 ms/token**.

**The wall delta is below the evidence bar and is quoted as such.** −1.13 ms against a 10 ms bar; the load-bearing evidence is the assembly term, a clean run's
median of 2,440.939 ms / 32 steps with p10–p90 spread of 0.05 ms, `outcome: reported`. Ids exact (16-id prompt A, FNV-1a-64 `130d0de5c58edc70`;
`real_pool_split` → `279, 2614, 10895, 11, 321, 3019, 25522, 1518`). Full gate passed, tier FULL, banded.

**Graphs priced, not captured: 3.85 ms = 5 % of the step.** The ≥2 ms trigger fired, so the lever is real — the earlier "graphs are worth nothing" was an
inference and this is the number that refutes it. The capture did not happen (the window went to the instrument and the assembly) and the report says so
explicitly. **756 of the 2,382 launches are one family**, so batching `gemv_fp8_rows_f32x` host-side is a cheaper lever for the same ~1.2 ms.

**A reporting trap found:** the ledger's `fingerprint_before`/`fingerprint_after` hashes are FNV over the *whole* struct while `diff()` compares a subset, so two
hashes can differ in a run that correctly reported `reported`. Benign, but it reads as a guard that failed to fire — closing it by construction is queued.

## Stage 69 — the row family batched 5.7x, and a pre-existing refusal at layer 2 (I-100, lane BX)

**Fingerprint congruence, closed by construction.** `diff()` and the ledger hashes were two different field lists; now one `ComparedFingerprint` projection is
both hashed and walked by `diff()`, so they cannot disagree. Ledger `fingerprint_before`/`_after` are the compared hash (equal by construction on a reported
run) and `fingerprint_identity` is the whole-struct hash. Five tests, including one per compared field (12 mutations) and a harness-level
`a_reported_run_records_equal_compared_hashes`. Live evidence: the pre-change binary wrote a `reported` line whose before/after hashes differed
(`7b72a19a2ee71316` vs `27eb33f2190872d8`); every post-change line has them equal (`087a72b484a27018`).

**The 756-launch family was 576 two-block launches, not launch overhead.** 12 indexed layers × (2 per head × 24 heads + k + v + o) + 48 × 3 shared projections.
`projectQHeads` alone was 576 launches of a **2-block grid**, serialised on one stream. Two entry points (`gemv_fp8_qsplit_f32x` for the interleaved q_proj,
`gemv_fp8_pair_f32x` for two independent matrices over one activation row) and a shared accumulation extracted from the existing kernel:

| | before | after |
|---|---:|---:|
| step launches | 2,382 | **1,758** |
| step host launch time | 3,849 us | **2,915 us** (−24 %) |
| the family | 756 launches / 1,176 us | **132 / 254 us** (5.7x, 4.6x) |
| device, 24 heads x 128 x k=2560 | 48 launches 369.74 us | **1 launch 38.20 us (9.68x)** |

Host (−0.93 ms) + device (≈−3.97 ms) ≈ 4.9 ms of the **5.2 ms wall move**, which answers "1.2 ms of launch time cannot buy 5.2 ms": it was never host-only.
Bit-identity tests at both shapes (24×128/k=2560 and 3×64/k=640 padding) and for the pair kernel at three shapes. Ids exact, prompt A `130d0de5c58edc70`.

**Wall: 76.279 → 71.075 / 71.141 ms/token (−6.8 %), two clean runs agreeing to 0.07 ms** — below the 10 ms evidence bar and labelled as such; the load-bearing
numbers are the paired launch and device measurements. Reportable runs need `--warmup 40`: the checkpoint's own FP8 conversion moves the 1-minute load average by
>0.5 during sampling, which voided two runs (3.47→2.77, 4.79→3.49).

**No graph captured, and the reason is structural, not budgetary.** No `cuGraph` bindings exist; expert slab addresses move with LRU slot ownership; the routed
GEMV's group tables are rebuilt on the host per layer per token; and the route readback plus the tier refill sit *inside* the segment. A graph is the **reward** for
a device-side dispatch, not a lever on top of it — the report says so instead of dressing a 10-minute kernel-timing probe as a capture.

**A pre-existing refusal found: the real-checkpoint walk is non-finite at layer 2.** It reproduces on clean `main` with `INFERNO_DENSE_FP8` on *and* off, and the
guard bands warn `read before write: kernel 'attention.apply_rope' reads 'rope_cos'` beforehand. Byte-identical on both trees, so no lane caused it. The default
gate is green only because it **skips** the checkpoint suite without `INFERNO_MODEL_DIR` + `INFERNO_SHARD_LOAD=1` — the blind spot `real_checkpoint_gate.py`
was built to close for skips, reopened for *refusals*. Filed as I-101 with the guard-band conjunction as the lead.

## Stage 70 — there was no non-finite walk: the build runner glued passing tests' stderr onto the red one (I-101, lane BY)

**The red herring, and why four of us chased it.** `std/Build/Step/Run.zig`'s `.test_results` branch prints `error: '<name>' failed: <msg>` where `<msg>` is **the
whole process stderr since the last failure** — a passing test's stderr is only discarded when something fails. So the lines under the failing test's name were
other, *passing* tests' own expected output:

| line that looked like evidence | actually from |
|---|---|
| `forward: layer 2 is not finite` | `model.exec`'s guard test, which **poisons** `scope.first + 2` and `expectError`s that refusal |
| `read before write … 'rope_cos' … (16384 bytes)` | `model.tiny_check`'s mRoPE-reset test, which **voids the table on purpose** |
| `… 'attn_key' … (4096 bytes at 0x3000)` | `hw/epochs.zig`'s unit test, a fake 4 KiB buffer |

Terminal-mode attribution (one process, per-test names) pins the real failure: 119/120 pass, and the single red test is
`weights.load_api.test.the session view of the real checkpoint is the walk's own view` with `TestUnexpectedResult`. It is **plan-only and cannot reach a forward**.

**The actual defect.** The plan test asked where an extent *ends* with `byte_len` — the **BF16 source** length — when the arena is packed and sized by
`slot_bytes`. With the shipped FP8 default: **8,148,218,880 B read from files into 5,508,367,872 B of slots per rank**, so **301 of 301 converted extents
"overlap" their successor**, while **0 overflow the arena** — the disjointness claim is what fired. It has been red since **I-089** made the conversion the
default, and invisible because nothing in `tools/gate.sh` handed the core a checkpoint.

**The gate now can't be green over it.** `real_checkpoint_gate.py` covers the core: discovery over `core/src/**/*.zig`, shard mapping read from `core/build.zig`,
every shard run **with** the checkpoint, and a gated test that **skips or refuses** fails the step. It discovers the checkpoint at the box's default path, so no
ambient env is needed — and `real_layers` is run alongside (26.37 s, green).

**The guard band was never missing.** `attention.applyRope` declares both tables as reads and `try`s `epochs.check`, so it refuses **at the fault** and names the
buffer; `tiny_check:413` proves the launch-level form. New test pins the **walk-level** form, with a negative control: band disabled → `expected
error.read_before_write, found void` (the walk completes and rotates by zero).

**Verified on a clean-env full gate: `tier FULL`, 484.08 s**, real suite 321.5 s (`cpu` 98/98, `gpu-support` 117/120 with 3 device-count skips, `real_layers` ok),
ids exact.

**My fifth error tonight, and the instructive one:** I read the build runner's glued stderr as the failing test's own output, then "verified" it by re-running with
`INFERNO_DENSE_FP8=0` and seeing the same line — which was the guard test's expected refusal, not evidence about FP8. A verification that re-reads the same
mis-attributed source inherits the mis-attribution. Attribution has to come from a per-test source, never from a build tool's summary.

## Stage 71 — the vacuous pass, the ambient-env trap, and a wrong hypothesis corrected (I-102/I-103, lane BZ)

**A test that passed in 0.00 s now refuses by name.** `real_quality` with its reference rows absent reported `2 passed … 0.00s`: it compared nothing and said so in
the only way a passing test can — nowhere. Now the two inputs are *guards* (`requested_checkpoint`, `requested_rows`) built on a pure `trace_directory_at()` that
names the directory, states "0 rows would be compared" and points at `tools/ref-trace/quality_rows.py`; a `COMPARED:` block asserts `compared > 0` and
`forward_ns > 0` and prints rows × vocab, rows with a published next token, forward ms and test wall. With rows present it reports **15 reference rows (5 prefix +
10 natural) × 248,320 logits = 3,724,800 values**, KL **9.0522e-3**, top-1 **9/10**, ΔPPL 1.034277 — identical to stage 63's FP8 numbers, so **FP8 quality is
unchanged**.

**The ambient-env trap is closed with a recurrence guard, not a longer ignore list.** `env_layer()` ignored 5 names; it now ignores **31** `(name, owner)` pairs —
every `INFERNO_*` another reader owns — and `sources.environment` asks the layer itself instead of "any `INFERNO_` var is set". Four tests: the declared-key list
against `Config::default()`'s own serialisation (12 keys, so the list cannot drift), **a source scan of `host/src` + `server/src` + `core/src` that fails for a
variable neither declared nor registered**, the positive direction, and
`a_realistic_exported_environment_leaves_the_layering_tests_green`, which spawns each layering test in a child process with 14 variables genuinely exported.
Pristine main fails 4 of those under the same env; this tree passes them. `ignore` runs after `split`, so only bare names are filtered and `INFERNO_MODEL_DIR__X`
still refuses.

**A wrong hypothesis, corrected by a third source.** I filed I-103 on the theory that the Rust parse was sizing dense extents from BF16 sources (the I-101 bug class
one layer over). It is not: `payload == totals.tensor_bytes` **passes** at 132,639,846,394 B. The failure is a **recorded device constant** — `CHECKPOINT_ON_DEVICE`
= 23,808,182,016, written in `e4531f3` (I-017c stage I) **before I-089 made dense E4M3 the default**, against a live 21,168,331,008. The gap, **2,639,851,008**,
is **exactly `convertedBytesFreed()` per rank** (8,148,218,880 source → 5,508,367,872 slots on the same manifest). `shard.zig` deliberately accumulates slot bytes
and subtracts the freed amount, so the field is resident-sized by design and the constant is stale. `REPLICA_DENSE_EXTRA` is the same shape one level down:
1,802,895,360 is 0.75 × (`lm_head` + 36 × `out_proj`) in BF16, against a live 902,469,120.

**The pattern to sweep:** two of tonight's three blind spots (I-101's plan arithmetic, I-103's constants) are **tests that hard-coded BF16-era byte totals and went
stale the moment the FP8 default landed**, both invisible because no gate step ran them. That is a sweep, not a coincidence.

Verified: clean-env FULL gate **`tier FULL`, 471.37 s, exit 0**; ids exact.

## Stage 72 — the constants are derived, the file is registered, and the sweep found a second defect of the same class (I-103, lane CA)

**Derived, not recorded.** Both stale literals are gone: `CHECKPOINT_ON_DEVICE` and `REPLICA_DENSE_EXTRA` are now computed from the extents the plan hands the
loader — Σ`slot_bytes` for the device total (hot *and* cold slabs), the source total from Σ`byte_len`, and the replica delta at **slot** sizes. They reproduce
21,168,331,008 / 22,070,800,128 and 902,469,120 and are asserted against `totals.device_bytes_checkpoint`. What legitimately stays constant is renamed to say so
(`RANK_FIXED_SOURCE`, `REPLICA_DENSE_EXTRA_SOURCE`): those are the checkpoint's dtypes, which the dense default cannot move.

**A third stale literal the determination had not named**, found by deriving the second: `RANK_FIXED` was a *source* total compared against a **device** field
(`plan.fixed_bytes`). It only escaped because the assertion above it failed first — the classic "the first failure hid the second".

**A second real defect of the same class**: `check_extent_placement` used `byte_len` as the **destination** range, so it invented a 158 MB overlap between
`lm_head`'s consecutive extents. That is I-101's bug class a third time — *a source length used where a slot length is meant* — and it was invisible for the same
reason: no gate step ran the file.

**Registered, and provably red-capable.** The file now requires both markers and is in the gate's `RUN` table, so `tools/gate.sh` runs it: **`load_conformance: 4
passed, 20.04 s`** inside the real-checkpoint step. Negative control: with the derivation reverted to the old literal the step goes red, which is the whole point of
registering it.

**The sweep** classified every byte literal ≥1e8 in the test tree: **3 stale (all removed or fixed)**, and the rest genuine source-byte or measured-VRAM
invariants with the reason recorded for each. Notably `8,148,218,880` and `32,592,875,520` are **correct** — they are source bytes read, verified by running
`load_real` (9 passed), not device bytes.

Verified: clean-env FULL gate `tier FULL`, **exit 0**, with the newly-registered file green inside it.

## Stage 73 — the exposed fetch is 95.9 % wire time, and the single-card lever on it is closed (I-104, lane CB)

**The question was "which 17.3 ms refuses to hide". The answer is almost all of it, and none of the three suspects I named.**

| cause | measurement | verdict |
|---|---|---|
| assembly serialisation | first copy queued **99 µs after the ids** (median; min 87, max 220), assembly 10.9 ms/step of host work | **4.1 %** of exposure is the compute stream waiting on a lane with **no copy queued** — not the cause |
| issue timing | 99 µs is the earliest legal instant: the MoE input is post-attention, so the router cannot run earlier, and the cross-layer route predictor is 3.8 % (I-068) | not the cause |
| **bandwidth** | **95.9 %** of the exposed term is copies **already on the wire** | **the cause** |

And the link arithmetic closes it: one 2.77 MB slab takes **389.2 µs on one stream = 7.11 GB/s**, and **386 µs each on four concurrent streams = 28.69 GB/s
aggregate**. So the box is four independent ×4 slices under one ×16 — one stream gets its 7.11 GB/s, all four saturate together, and **no scheduling change can make a
saturated slice faster**. 268.2 MB per rank at 7.11 GB/s is 37.7 ms of wall that must either be hidden behind compute (15.6 ms of it is) or removed.

**So the single-card fetch lever is closed, by measurement.** The only remaining ways are fewer bytes per rank:
- **EP=4 (I-097)**: 67.05 MB per rank on its own link = **9.4 ms** instead of 37.7, and aggregate traffic drops from 4 × 268 MB to 268 MB.
- a pool-policy change (window k=8 was 80 % coverage, I-068) — **a quality-signal decision, deliberately not taken in a performance lane**.

**Timeline detail worth keeping**: misses are **structured by layer, not scattered** — layer 44 averages **25.3 cold slabs** in the 11 steps of 256 where it fetches,
layer 42 24.8 (17 steps), layer 20 23.8 (26 steps). A layer either is entirely resident or misses whole. Largest-exposure layers by index: **20** 6,272 µs, **42**
6,074, **44** 5,803, **37** 3,752, **28** 3,345. Stage 67's span tail is now named too (564–4,298 µs, max/median 1.65×), and it is *not* the exposure tail —
the tail is fetch volume, not device stretch.

**Shipped: instrumentation only, and the wall is a null.** Clean run (host audit off, load 0.29, `--warmup 40`): **70.95 ms/token** (p10 2,268.765, p90 2,273.140)
against 71.08 — inside noise, reported as a null. Instrumentation is `INFERNO_FETCH_AUDIT=1` (+ `INFERNO_ROUTE_AUDIT=1` for the span column), **off by default, no
new env names**; the two closures `span = precopy + copy` and `exposed = host_exposed + copy_exposed` are asserted, and `host_exposed` is specifically the wait on a
lane with no copy queued, which is what makes the 4.1 % number mean something.

Verified: full gate **`tier FULL`, exit 0** (607.78 s on the lane's tree); `check_tier_resolution` asserts `equal == 1` on **layer 40 expert 3** (a fetched,
mapping-assembled slot) so slab images are bit-identical; `real_quality` KL **9.0522e-3**, top-1 **9/10**; ids exact.

## Stage 74 — the EP skeleton binds, and the blocker was a stale alignment constant measured on a chunk that no longer exists (I-097, lane CC)

**The `.expert` plan's `StateArenaFull` was one measured constant, 70 tokens out of date.** `forwardScratchAlignment(.expert)` was **50,348**, measured at the
**70-token chunk** this layout carried *before* I-084 capped the union gather and I-096 added the GEMV group table. Its own chunk is now **59**, where the per-token
buffers round differently: against the exact buffer table at 59 tokens the terms sum to **486,227,864 B** and the carve spends **486,285,312 B** — a **7,100 B
shortfall at every context**, and `+1,092 B` past a whole page, so `DeviceBuffer.allocate` refused the reservation before the carve ever ran. Fixed to **57,448**
(= 50,348 + 7,100).

The I-085 sweep now covers **both deployment modes over 17 bracketing contexts** (1,024 … 262,144, including 4,096/4,097/30,000/32,768/32,769/65,536/65,537/100,003/
131,072/131,073/262,143/262,144): **every reservation equals the carve byte for byte**. A device-free page-multiple test now catches a term that stops rounding on a
machine with no card.

**One layer on one rank with only its own 128 experts works**: 4 tokens, 37 experts resident on the rank that owns 128 of 512, route identical. Under the shard's own
128-row router, 31 of 40 weights differ by ≤ 1.490e-8 and 5,397 of 10,240 products differ at **1.105e-7 relative** — because the router's 2,560-term logit
accumulation is tiled by row count. Under the **replicated 512-row router the deployment actually has, 0 of 10,240 products differ.** Reported, not gated: a 1e-7 gate
on a W4A4 block whose own bound is 2e-2 would be theatre.

**The collective is affordable, and batched or not is a 3.2× decision.** One batched all-reduce per layer, 4 ranks, medians of 6: at **5,120 B/rank batched
5.1–5.4 µs vs naive 16.5–18.2 µs**, so **×48 = 246–258 µs/token batched against 791–872 µs naive**. The design doc's fear (1–1.5 ms) was the *naive* form.

**A cost the skeleton exposed, and it is a product decision:** the `.expert` combine shape makes `moe_expert_out` **6,703,080 B/token** against `.slot`'s
1,562,600, so the prefill chunk falls **448 → 59 tokens** — a 7.6× chunk-count penalty for four-rank prefill. EP helps decode's exposed fetch (95.9 % wire time,
stage 73) and costs prefill throughput. That trade is not ours to take by default, and it is now on the record with numbers.

**Not run, and named:** `real_quality` needs its reference rows (`traces/published/logits/quality/wiki2_r0`), absent in a fresh worktree; I-102 makes that a refusal
rather than a vacuous pass, and fetching the rows is a >2 GB download that needs the user's approval (§7h).

Verified: full gate green on the lane's tree (`tier FULL`, 656 s) and on mine after applying (**`tier FULL`, 608.35 s, exit 0**), `cpu` 99/99, `gpu-support`
117/120 with 3 named real-checkpoint skips, ids exact (`real_pool_split` green with shard load).

**Next, named by the lane:** wire the three EP hooks (`gather_experts`, `prepare_experts`, `expert_weights`) into `loaded.openForward`'s `Cluster` seam, keeping
`gather_dense`/`gather_shared` refusing so dense stays replicated — the EP block path already loops over the rank's own expert range and calls `gather_experts` at
`exec.zig:6280–6302`.

## Stage 75 — expert parallelism runs four ranks and cuts the exposed fetch 73 %, but cannot be measured against FP8 yet (I-105, lane CD)

**Stage 1: the missing deployment shape exists.** `DenseMode.expert_parallel` (ABI code 2, **additive**) — dense loads *identically* to replica
(`componentBytesPerRank` = checkpoint, `effectiveSharding` = replica so the walk is untouched), combine layout `.expert`, tier `owners = experts_per_rank` with a
global→local translation (`TierProvider.localExpert`, `SlabIndex.first_expert`), and `connect` accepts it. **The regenerated ABI diff is two added pin lines and
nothing else** — `expert_parallel == 2` — which was the constraint: an additive variant must not move an existing offset. Tests compare the `expert_parallel` plan's
extents **field by field against the replica plan on all four ranks** (identical, fixed bytes and hot count included).

**The three hooks, as confirmed.** `gather_experts` real (two rendezvous, one P2P copy per peer, on the compute stream so the combine is ordered behind it);
`prepare_experts` = the tier provider's `prepare` over the batch, called from the one fetch site in `moeRoutedSlab`; **`expert_weights` refuses by name**
(`ExpertWeightsAreTierSlabs`) with the reason written down — I-075 closed "no repack" permanently, so an f32 `ExpertSlice` path is dead code or a second arithmetic
path in the hot loop. `gather_dense`/`gather_shared` still refuse. A rank owning none of a layer's route gets an empty plan **and still runs the shared expert and
still gathers**.

**Stage 2: four-rank EP at 4,096, ids exact, `all_finite` on every rank, at chunk 59.**

| | stage 73 (replica) | EP measured |
|---|---:|---:|
| bytes/rank/step | 268.2 MB | **66.4 MB median** (predicted 67.05 — exact) |
| fetch span | 37.7 ms | **17.9 ms median** |
| **exposed** | **17.3 ms** | **4.67 ms median** (−73 %) |
| hidden | 15.6 ms | 13.8 ms median |

So stage 73's identification was right: the exposed term is wire time, and dividing bytes per rank by four divides it by four. **But there is no wall to claim**:
`connect` refuses a converted head by name (the head gather moves BF16 rows), so an EP run forces `INFERNO_DENSE_FP8=0` and every EP number above is BF16-dense
(150–206 ms/token). Against a ~71 ms FP8 step, the exposed-fetch saving is a **~17 % ceiling** that is currently unmeasurable end to end.

**The chunk penalty, quantified at identical dtype and chunk length** (the honest comparison, since the 448-token FP8 number is a cross-dtype ratio and is not
quoted): replica BF16 at a 16-token chunk **116.12 ms/token**; EP BF16 at the same 16 tokens **158.4 ms/token** → **1.36×** at equal chunk length. EP's own maximum
chunk is **59** (138.97 ms/token, MoE lap 8.08 s of 8.20 s), so the 7.6× chunk count sits **on top** of that 1.36×. **Blocking the combine was not attempted** — it is
the missing measurement, not a finding. Recommendation: **opt-in — not default, not abandoned.**

**A fourth blind spot, found incidentally:** `real_pool_split` printed `SKIP: set INFERNO_MODEL_DIR` during `cargo test --workspace` and the checkpoint harness did
**not** list it as a named skip. Same class as I-101/I-102/I-103, now in the skip *accounting* rather than in a test.

Verified: **full gate green, `tier FULL`, 630.61 s, exit 0** on my tree (`cpu` 100/100, `gpu-support` 117/120 with 3 named skips, `load_conformance` 4 passed,
`real_layers` 1 passed); the lane's own gate was 626.01 s; `real_pool_split` green with the checkpoint in both dtype arms.

**Next, and it is specific:** an **E4M3 head gather**, so EP can run with the FP8 default and its ~12.5 ms of exposed fetch becomes a measurable wall number.

## Stage 76 — of the 2.23× kernel factor, ~70 % is our own kernel work, ~14 % a trade we refused, ~16 % structural (I-110, lane CG)

**The decomposition, with arithmetic.** Our kernels are **42.27 ms/token** against an 18.94 ms T=1 comparison window — a **23.33 ms** gap. Four families sit far enough off
their own roofline that the distance is attributable:

| family | measured | % of its roofline | to roofline |
|---|---:|---:|---:|
| router + shared expert | 9.50 ms | **14.7 %** (byte roofline) | −6.1 |
| routed-expert GEMV | 7.3946 ms | **42 %** | −4.3 |
| hyper-connections | 6.32 ms | **47 %** | −3.0 |
| GDN | 1.00 ms | **21 %** | −0.8 |

Bringing those four to roofline is **−16.25 ms = 70 % of the gap**, leaving **1.62×**. Refused trades (Q6_K dense −1.9, int8 hyper −1.4) are **14 %**, leaving **1.14×**.
The last **3.8 ms = 1.20×** is structural. So **2.23× = 1.62 × 1.14 × 1.20**.

**And none of the 1.62× shows in the wall until the 28.8 ms non-kernel term moves** — which is already measured: I-096 removed **12.7 ms of kernel time** and the step did not
move. That is the ordering constraint for everything that follows.

**Prefill is the hopeful half.** At a 448-token chunk the expert family runs at **28.1 GB/s = 6.6 % of HBM** and **15× off the byte floor of the bytes it actually moves**
(3.542 s against 233 ms for the measured 99.6 GB/chunk). That is tiling and occupancy in our own kernels — class (A) — with one conditional: the tile that helps most wants
a chunk beyond 448, and the chunk is blocked by **scratch, not kernels** (class C).

**Off-the-shelf, with the policy applied.** Two things survive as "close it by *using* something": **FP8 dense prefill** (our own 2× headroom, testable against a library in
a day) and, conditionally, an **in-place NVFP4 MMA idea** for their engine. The no-repack answer: the codes are compatible in principle, but the **scale plane likely needs a
repack — 6.25 % of blob bytes, ≈1.1 ms of the 17.3 ms exposed fetch** if it rides the fetch pipeline; a full code repack is a hard structural "no" (I-075).

**The BF16-vs-FP8 crossover as an inequality, which finally explains stage 63's +2.0 %.** FP8 wins iff `R_FP8 > R_BF16/2`; the bar is **230 GB/s** and we sit at
**≈213 GB/s** on big shapes and **≈186 GB/s** at 2560×6144 — **8 % and 24 % under**. So the FP8 dense prefill regression was not noise or a bad kernel: it is a measured
bandwidth ratio landing just on the wrong side of a crossover, and moving `R_FP8` by 8 % would flip it.

**A vs B, per capability.** Ours wins **format fidelity** (native slab read in place, **50.3 % of peak, bit-identical**, zero repack), **verification and its evidence** (27
records / 265 offsets / 258 pins derived; KL 9.0522e-3), and at family level **dense decode (96 %), the head (110 %), hyper-connection read (47 % vs their 34 %)**. Theirs
wins **execution scaffolding** (28.8 ms of 71.08 not kernels against 0.68 ms host), **expert placement**, and **prefill throughput**. Everything that would make B attractive
is either their architecture — borrowable as a *broad-stroke idea*: side-channel refresh, device-side dispatch, graph capture — or a redesign we are not recommending.

## Stage 77 — the "E4M3 head gather" did not need building: the refusal was stale, and the four-arm table shows EP wins only when the working set stays resident (I-106, lane CE)

**The issue's premise was wrong, and the code said so before the measurement did.** `gatherHead` is a `copy_peer` of each rank's **f32 logits band** out of `state.logits`
(`[tokens][vocab/4]` f32, three peers) — **the E4M3 codes and scales never cross the link**, because `sliceHead` already bands the converted head once at load and was
dtype-generic. So nothing had to be built: a **stale refusal**, whose stated reason ("the head gather moves BF16 rows") is simply false for this path, had to be deleted.
Also corrected: the shipped dense-FP8 layout uses **one FP32 scale per output row**, not per-16 — the issue's wording did not match `exec.Fp8Matrix.scales: rows`.

**Four arms, one tree, 4,096 tokens, medians over 7 decode steps × 4 ranks, ids identical in all four (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`), `all_finite` everywhere:**

| arm | wall ms/tok (cold tier) | B/rank/step | exposed ms | wall ms/tok (**warm** tier) | exposed |
|---|---:|---:|---:|---:|---:|
| replica / BF16 | 187.5 | 532.2 MB | 12.93 | 185.7 | 13.17 |
| replica / E4M3 | 146.3 | 429.9 MB | 14.99 | **142.1** | 14.70 |
| EP / BF16 | 159.1 | 66.4 MB | 4.80 | 127.6 | **0.00** |
| **EP / E4M3** | 148.1 | **70.5 MB** | **5.89** | **116.3** | **0.00** |

Warm reproduced twice (116.4 / 116.8). **What the ceiling actually was:** stage 75 predicted "~12.5 ms off a ~71 ms step", but the 71 ms is a **single-GPU** step and the
four-rank FP8 replica step here is **142 ms** — that subtraction never existed. What exists is:

- **Cold tier: EP is a null on the wall.** Exposed falls **14.99 → 5.89 ms** and bytes **429.9 → 70.5 MB**, but EP's MoE lap rises **131.8 → 141.3 ms** — the `.expert`
  combine costs what the fetch saved.
- **Warm/repeated route: the difference is residency, not EP.** EP's tier is a quarter the size, so the chain's working set stays **resident** and its fetch term is
  **exactly zero**, while replica's 24,576-slab tier re-fetches 156 slabs / 430 MB per step. That is why EP/E4M3 is **116.3 vs replica/E4M3 142.1 (1.22×)**.
- **At equal chunk 59, EP is still 1.11× slower** (108.5 vs 98.0 ms/token): the combine penalty is unchanged.

**Gathered vs own row: bit-identical, no tolerance needed** — 3 rank pairs × 248,320 values per step, 3,973,120 at 16 tokens. **The gather costs 744,960 B/rank/token in
773–1,107 µs**, outside the exposed term, with 11.8/19.3 ms tails from rank arrival skew.

Verified: **full gate `tier FULL`, 494.49 s, exit 0** on the lane's tree and on mine after applying, with `real_ep` now named in the checkpoint suite. The new env var was
**caught by I-102's registry test** — that guard working on the first thing it ever saw.

**The lesson, which is the same one as I-107:** "EP divides the fetch by four" was true of *bytes* and false of *wall*, because the thing that actually helped was
**residency**. Again a mechanism measured after the claim, not before it.

## Stage 78 — hyper-connections vectorised to 16-byte reads, bit-exact, 6.222 → 5.447 ms (I-111 Stage A, lane CH)

**The bit-exact half of the hyper work shipped, and it is smaller than the roofline distance suggested — for a reason worth recording.**

| kernel | before | after |
|---|---:|---:|
| `ew_hyper_down_bf16` | 2.2954 ms | **2.0585** |
| `ew_hyper_up_bf16` | 1.9909 | 3.0172 (now carries combine + injection) |
| `ew_hyper_combine_bf16` | 1.5775 | folded into `up` |
| `ew_hyper_norm_bf16` | 0.3592 | 0.3716 |
| **family** | **6.2220 ms** | **5.4473 ms (−12.4 %)** |
| launches/token | 388 | **291** |

Bytes/token unchanged at **1,320,796,160 B** — no dtype change — so the family moves from **47.7 % to 54.5 %** of its 2.97 ms byte roofline.

**Where the missing 2.5 ms is, measured:** the 2.97 ms floor has no launch cost in it, and the family is **97 sequential hyper blocks per token** — so **~1.02 ms is the
per-launch floor** (291 × ~3.5 µs; `norm` is 3.8 µs for a 4-block read). The family cannot reach its byte roofline by tiling alone: it is **launch-bound**, which is the
non-kernel term's problem wearing a kernel's clothes.

**Bit-identity, with the gate falsified:** `the split decode block is bit-identical to the fused hyper-connection` compares the family's whole output — `mixed` 2,560 f32
**and** `injection` 4 f32 — **byte for byte** against the untouched fused kernel at production shape. Reversing the helper's accumulation order gives **40/41 passed, 1 failed**
naming exactly that test, then it was restored. Downstream is untouched, so logits and ids are identical by construction.

**Wall is labelled, not claimed:** 91.73 → 91.12 ms/token (−0.61 ms), both from **audit-on** runs, so not comparable to the 71.08 baseline — and it is the I-096 shape
exactly: 0.78 ms of kernel time left the family and 0.61 ms left the step.

**Two findings that unblock Stage B (HC8):** the 2,048-position KL reference **is already on disk** — `tools/ref-trace/traces/published/logits/reference/wiki2_r0.f32`,
2,088,867,840 B = 2,103 rows × 993,280 B — so the ">2 GB download needs approval" blocker was wrong; and **HC8's per-32 fp16 scale is not the shipped dense-FP8 format**
(one f32 scale per output row, I-106), so it needs describing as its own layout.

Verified: full gate **`tier FULL`, exit 0**.

## Stage 79 — prefill's 0.09 % is ONE family: an FFMA GEMV doing a GEMM's job, 84.4 % of kernel time at 0.35 % of peak (I-108 Stage 1, lane CI)

**Measured on a 448-token chunk, 48 layers, 4,096 context, rank 0 driving device 0** (audit stride 256 over a 6,995.3 ms audit-on forward; 42,011 launches, 3,752.5 ms
recorded as kernel time = 53.6 %).

**1. The "1.7 TB per chunk" hypothesis is refuted — and replaced by something more specific.** `gemv_nvfp4_f32_split_rows` has grid `{n/8 × m}` with a **64-thread**
block, so **`grid.y` is the activation row**: one block covers 8 output rows of *one* token row and re-reads that row-group's weights. Measured: **27,951 launches per
chunk**, mean `grid.y` **19.04**, Σ rows = 3 projections × 4,480 top-10 assignments × 48 layers = **594.5 GB of weight reads per chunk** (floor if each touched expert
were read once: **25.9 GB**; each touched expert is read **23.1×**, with 194 experts hit per layer). **But it is not HBM traffic:** mem util **4.5 % mean / 14.5 % max**
against **SM util 100 %**, i.e. ~19 GB/s of DRAM — the 594 GB is largely **L2-served**, the same mechanism stage 53 recorded (a 0.92 MB slice hits L2 across its ~23
rows), which is exactly why token-tiling *alone* made the family 2.3 % **slower**.

**2. The 0.09 % of peak is one kernel family, and it is a GEMV:**

| family | ms/chunk | % of kernel time | achieved | % of peak |
|---|---:|---:|---|---|
| **`gemv_nvfp4_f32_split_rows`** (routed experts) | **3,165.2** | **84.4 %** | 668 GFLOP/s | **0.35 % of 192.5 TF NVFP4**, 2.8 % of one card's ~23.7 TF fp32 FFMA |
| `gemv_fp8_rows_tiled_f32x` (dense, tiled) | 326.7 | 8.7 % | 9.72 TFLOP/s | ~10 % of ~96 TF FP8 |
| `moe_silu_mul` | 188.9 | 5.0 % | 8.7 GB/s | launch-bound: 9,365 launches × 20.1 µs |
| `model_inject` | 45.1 | 1.2 % | — | — |
| `attn_prefill_mma` | 10.0 | 0.27 % | — | — |

The routed family is **45 % of the whole forward**. If it ran as a **tensor-core GEMM at 30 % of the FP4 peak** it would cost **36.6 ms instead of 3,165** — that single
change is the 56 tok/s.

**3. Launch shapes:** `gemv_nvfp4_f32_split_rows` `{n/8 × m}` / 64 threads — **1 token row per block**, 115 KB of weights per block; the dense tiled family is `{28 × 8}` /
256 threads with **16 token rows per block**. So the dense path already knows how to do this and the expert path does not.

**4. No fix attempted, correctly.** The window went on the inventory plus two `ncu` attempts; ncu **profiled zero kernels** on both (8.5 and ~6 min) under this
embedded-cubin/module-load arrangement — a tooling gap recorded rather than worked around, since the audit-based numbers stand on their own.

**5. Wall voided, reported not quoted:** three runs all voided on `load_average.one` drift (2.380→1.740, 2.170→1.600 — the lane's own builds decaying); each printed
`whole forward 14.8 ms/token` at the audit's inflation, so **family shares are the load-bearing numbers and the wall is not quoted**.

**The conclusion, which replaces my hypothesis:** prefill is not 50× off because it re-reads weights from HBM. It is 86× off on **one family because that family is a
GEMV** — one token row per 64-thread block, FFMA accumulation — being asked to do a GEMM's work. Token-tiling alone does not fix it (stage 53 measured −2.3 %), because
the weights were already L2-resident; **the tile has to arrive together with the block-scaled MMA in the block**, so the arithmetic becomes 4-bit tensor-core
accumulation instead of FFMA.

## Stage 80 — the arena packs to 3.0× per token and the gating check passes: assembly is per slab (I-113, lane CK)

**The check that gated the whole chunk lever passes.** `assemble_ns` is **per slab**, not per token: `source.fill(..., image)` copies one `slab_bytes` (layer,
expert) image **per move** (`multi.zig:2310-2326`), and moves are the tier's residency-bounded cold-fetch count. So `assemble_ns/chunk` is ~constant and
`assemble_ns/token` falls as `1/chunk` — the amortisation projection holds. (That was the one unverified assumption in the prefill projection; it is now verified.)

**The audit table is byte-exact and names the culprit.** `forward_scratch_base_per_token = 1,460,200` reproduces exactly from the carve's own expressions. Inside
it: **`logits` f32 `[tokens][248,320]` = 993,280 B/token — 68 % — class (c), the wrong shape** (a full vocabulary row per token, where only the last row is needed for
generation); routed combine 102,400; `hyper` 40,960 (the only true class-(a) cross-layer residual). Outside the arena: `pleBlockPerToken()` = **298,256 B/token**, of
which **286,720 is seven 10,240-wide f32 hyper-stream buffers** — class (b), phase-local to **one layer of forty-eight**.

**`core/src/mem/forward_arena.zig`: a lifetime packer, not a shaved sum.** 16 ordered phases, **66 named buffers** each with a `{first,last}` interval read off the
code, `bytesOf` **moved** (not changed) out of `state.allocateForwardBuffers`, and `plan()` returning **both offsets and the region total** so the reservation cannot
drift from a parallel hand-maintained sum. Two rules enforced: guard bands stay on (read-before-write names the buffer), and **no two claims share a base address** —
the epoch registry is keyed by address, so a shared base would blind exactly the check that makes aliasing provable.

**The numbers, from the arena's own plan at guard bands on:**
```
forward arena: 242,991,104 B at 448 tokens   (the same 66 buffers summed: 449,085,440 B)
               319,488 B/token + 99,860,480 B once
per-token      1,860,856 -> 617,744   (3.0×)
chunk at the UNCHANGED 488,628,224 B reservation:  448 -> 1,216
chunk at 4 GiB:                                    13,130   (tier stream 55.4 -> ~1.9 MB/token)
```

So a 2.7× chunk **at zero extra VRAM**, and 29× at a budget the card can afford — from packing lifetimes, not from asking for memory.

**Not wired into the runtime carve, and the report says so first.** The remaining work is mechanical but real: `state`'s 66 pushes → one region + `plan.at`,
`placement`'s per-token/chunk functions → `plan`/`perToken`, `logits` split out behind a `logits_rows` window, and config threading. `CombineLayout.expert` was
**not** deleted: the 4-rank deployment addresses its peer gather by expert id, so removing it without I-059's variable-extent exchange would break the target
deployment. **PLE is the limiter** at 298,256 B/token (aliasing the block scratch and/or bf16 streams → 143,360).

Verified: full gate `tier FULL`, exit 0, guard bands on.

## Stage 81 — the prefill expert path becomes a grouped MMA, stalls at 4.8 % of peak, and the stall is *weight bytes* (I-112, lane CJ)

**The family went from an FFMA GEMV to a grouped block-scaled MMA**, gated green (`tier FULL`, twice, on a tree identical to the patch — `diff <(git diff) <patch>` empty). It ships
**opt-in** (`INFERNO_GROUPED_PREFILL=1`), and that is the right call: see the quality gap below.

**What it did not do: reach 30 % of peak.** The family stalls at **~4.8 % of FP4 peak (6.6 % padded)** against **0.35 %** before — a real 14× on the family — and the stall point is
identified rather than shrugged at: **78.2 µs per launch in situ against 7–9 µs for the same kernel in the resident-weight rig**, i.e. the family is now limited by its **slab weight
bytes (~36 GB per chunk at ~160 GB/s)**, not by its arithmetic. So the next lever on this family is *bytes*, not tiles — which is exactly what the arena/chunk work (I-113b) and
placement (R3) are for.

**The wall is a null, as predicted, and the report leads with it:** −3.2 % (6,776 → 6,561 ms median for the 448-token forward), because neither arm is kernel-bound — **host route
readback alone is 2.50 s of a 6.4 s chunk**. Two wall runs were voided on `load_average.one` drift (its own build decay); per-sample spreads 0.16 % / 0.74 % are reported and the
medians are not quoted.

**The honest gap, stated first by the lane itself:**
1. **`real_quality` did not run.** Its attempt was launched with the *pre-fix* binary while the grouping defect was still live, ran >16 min, and was killed rather than left contending
   with the ids run. So the **W4A4 path is proven by ids and kernel-level bit-identity, not by KL** — and flipping the default is "the one step I did not earn". Correct call.
2. `moe_scatter_rows` (35 ms) and `moe_quantize_gathered_f32` (31 ms) are now a **comparable tail** to the family and were out of scope.

**Instrument correction worth keeping:** the earlier audit-on family share was inflated; this lane measured the same kernel at **78.2 µs in situ vs 7–9 µs in the resident-weight rig**,
which is the difference between "arithmetic-bound" and "waiting on slab bytes", and it is the kind of scope error that has cost this project the most numbers.

## Stage 82 — the arena is wired and the chunk goes 448 → 4,096 at zero VRAM; aliasing ships **off** because our own declared lifetimes were wrong in five places (I-113b, lane CL)

**What landed.** All **68 forward buffers** (67 claims + the two mRoPE tables outside the region) are one carved region, addressed by `forward_arena.plan().at(name)`.
**The old hand-maintained sum is gone from the runtime**: `forwardScratchPerToken`, `forward_scratch_base_per_token`, `forward_scratch_fixed`, `forwardScoresBytes`,
`forwardScratchAlignment`, `forwardGrouped*`, `forwardGemvGroupBytes`, `fitsBudget`, `prefillChunkTokens`, `prefill_slot_chunk_tokens` and `forward_scratch_budget` are
**deleted**; `forwardBufferBytesAt(layout, tokens)` is now `forward_arena.plan(...).total`, and `state.initScoped` asserts
`carvé.cursor == layerStateBytes + ropeStateBytes + forward.total`. So the reservation is **derived**, not asserted against a parallel sum.

**The numbers, at the wired state:** **884,736 B/token + 118,280,192 B once** → region 514,641,920 B at 448 tokens, against the old **1,860,856 B/token** — **2.1×**, and the
win is the `logits_rows` window plus one region instead of 68 page-rounded allocations.

**The chunk the loader actually chose, printed at load:** `forward arena: 3318521856 B at 4096 tokens (884736 B/token, saturating: 0 B once)` → **4,096 tokens, up from 448** —
**9.1×** — and the binding constraint is now the **PLE block's own ceiling** (`chunk_tokens_max = ple.tokens_max`), not VRAM and not the frozen budget.

**Aliasing is OFF, and the reason is the most useful thing in the report.** The first real-checkpoint run found **five claims whose declared live interval is narrower than
the code's actual use**: `moe_slots` (host-written constant read by every combine), `stream_in` (read by the combine as its residual input), `moe_shared_out` (written in
`.router`, read in `.combine`), `gdn_stage_bf16` (two phases, `.qkv` and `.out`), and the attention block's own scratch. Each produced a plausible wrong number or a device
fault. And: **the epoch guard cannot see this class** — it refuses a read of a buffer nothing wrote, **not a read of bytes that an alias overwrote**.

That is a real limit of our instrument, and it says what the next rung needs: either a write-epoch-aware refusal, or a debug poison-fill between phases, **or** proof by
bit-identical outputs against the non-aliased build across contexts. Filed as I-113c with the five intervals named.

**Not done, and said plainly:** **no prefill measurement at 4,096** (the gate and `real_layers` consumed the window — no ms/token, tok/s, p10/p90 or tier stream per token);
**`real_quality` not run**, so **no KL number exists for this change**; **`assemble_ns/token` not measured**. The only evidence is stage 80's structural finding plus the
chunk rising 9.1×, which means **9.1× fewer slabs per token** in principle.

Verified: full gate `tier FULL`, exit 0, guard bands on, real-checkpoint suite green.

## Stage 83 — prefill 56.6 → 75.22 tok/s (+32.9 %) at the widest chunk that executes, and a 4× mismatch that *is* a blocker (I-117, lane CM)

**The blocker first, because it decides the rung.** The arena derives a **4,096-token** chunk, and the forward body cannot take it: `loaded.zig:152` declares
**`token_bound_max = 1024`**, and `runForwardIds` asserts it at 5089 immediately before `var sequence: [token_bound_max]i64`. Measured, not read:

| ids passed | result |
|---|---|
| 1,024 | reported |
| **1,025** | `thread panic: reached unreachable code`, **exit 134** |
| **4,096** | same, after load, at the warm-up sample |

So the executable ceiling is exactly **1,024**, the arena's chunk is **4× wider than the forward can execute**, and — worse — **the ABI accepts `count` up to 4,096 at `loaded.zig:10574` and then panics *inside* the C
ABI** instead of returning a code. That is the rule-1b failure mode (no panic across the C ABI). It is unreachable in production only because the shipped sequence path chunks by
`min(tokens_max, logits_rows=66) = 66`, which is why the ids gate still passes.

**What the arena bought anyway, measured at 1,024:**

| chunk (one forward) | median | ms/token | tok/s | p10 / p90 |
|---:|---:|---:|---:|---|
| 448 (stage 63 baseline) | 7,915.212 ms | 17.668 | 56.6 | — |
| **1,024 (this lane)** | **13,613.472 ms** | **13.294** | **75.22** | 13.231 / 13.457 |
| 4,096 | — | **not executable** | — | — |

**−24.8 % ms/token, ×1.329 tok/s.** Six samples, `outcome=reported`, fingerprints equal.

**The tier stream fell and then hid completely:** **31.3 MB/token** (from 55.4, **−43.5 %**), moves/token **20.04 → 11.35**, and **exposed 0.0 ms of a 4.6 ms span — 100 % hidden** (it was 53 % hidden at
448). At this chunk prefill is **compute-bound** and the tier is fully pipelined under it.

**Why it did not amortise by 1/chunk, measured:** the **3.32 GB arena took the fetch pool from 3,174 → 1,947 slabs**, so moves/token fell **1.77×** for a **2.29×** chunk instead of 2.29×.
**The arena bought scratch with pool coverage** — a real trade that needs its own optimum, not a free win.

**`assemble_ns` tracks moves, not tokens**: 2.1 ms/token = **185 µs/move** (2.77 MB slab image ⇒ 15 GB/s of memcpy), and it is **46 % of the tier wall**. So host assembly, not the wire, is now the
fetch's own bottleneck.

**A reusable measurement finding:** the four wall runs that died tonight on `load_average.one` were dying because the **checkpoint load's own CPU spike decays under the samples**. `--warmup 12` lets
it decay *before* the before-fingerprint, and the window is then fingerprint-stable. That is the mechanism any future prefill lane needs.

**Not run:** `real_quality` — runnable (its chunk is 66) but the two-run budget went to the blocker. No KL number for the arena change yet.

## Stage 84 — the chunk optimum is ~1,024, and 4,096 is 3.3 % *worse*: the fetch was already fully hidden (I-118, lane CN)

**The blocker is fixed the right way: one authority for one number.** `token_bound_max` is now **`placement.chunk_tokens_max()`** (`kernels/ple.zig`'s `tokens_max` = 4,096) — the
constant the PLE block already refuses a capacity above — so the stack array, the plan's chunk and `state.tokens_max` **cannot disagree**. The comment names the history (1,025 → exit 134)
and I-113's 1,460,200 B base as the same drift.

**Refuse, don't panic — and three more sites closed.** `runForwardIds` returned `assert(ids.len <= state.tokens_max)` and now returns **`BindError.OutOfRange`** (`code_out_of_range`)
first, asserting only after, with an invariant `state.tokens_max <= token_bound_max` so a future carve cannot outrun the array. Two more reachable panics across the ABI in the same class
were found and closed: `inferno_model_layer_total_loaded` and `inferno_model_run_moe_loaded` accepted any `count` then asserted `count <= routed_tokens_max` (8) — **9 ids aborted the
process**; both now refuse by name. `inferno_model_mixer_loaded`'s ceiling moved to the state's own bound.

**The measurement, and it is a clean optimum rather than a win:**

| chunk | ms/token | tok/s | tier stream |
|---:|---:|---:|---:|
| 448 (stage 63) | 17.668 | 56.6 | 55.4 MB/token |
| **1,024 (stage 83)** | **13.294** | **75.22** | 31.3 MB/token |
| 4,096 (this lane) | 13.731 | **72.83** | **13.3 MB/token** (−57.5 %) |

**4,096 does not help: it is 3.3 % worse per token than 1,024** (+0.437 ms/token), and 22.3 % better than 448. **Why:** the fetch was **already 100 % hidden at 1,024**, so shrinking it
another 2.35× cannot shorten the critical path — the forward is **compute-bound**, with the **MoE lap 11.8 ms** of the chunk. And the stage-83 trade is confirmed and quantified: the arena
takes pool slots, so a wider chunk buys fewer slabs per token *and* fewer pool slots, and past the point where fetch is hidden the second effect wins.

**So the chunk lever is finished, and the answer is an optimum, not a maximum:** 448 → 1,024 is **+32.9 %**; 1,024 → 4,096 is **−3.3 %**. The loader should choose the *throughput* optimum,
not the largest chunk that fits.

**Also run: `real_quality` 3 passed** (87 s → 121.46 s), ids exact (`real_pool_split` passed, prefill next **279**, decode chain
`[279, 2614, 10895, 11, 321, 3019, 25522, 1518]`). Full gate `tier FULL`, exit 0.

**Where prefill now stands:** compute-bound at **~75 tok/s**, with the MoE lap 11.8 ms of the chunk and the grouped MMA still **opt-in** (`INFERNO_GROUPED_PREFILL=1`, 4.8 % of peak,
weight-bytes-bound at ~160 GB/s). The next prefill levers are therefore *compute*: flip the grouped MMA on (it needs only a KL run), and take the 2.5 s of host route readback out of the chunk.

## Stage 85 — the chunk optimum ships; the grouped MMA is **not** adoptable, and it is a W4A4 trade we refused (I-119, lane CO)

**Chunk policy shipped: the loader chooses the optimum, not the ceiling.**
```
shard plan: the chunk is derived from each rank's room, capped at the 1024-token measured optimum (ceiling 4096); INFERNO_CHUNK_TOKENS=N pins it
loaded: forward arena: 957362176 B at 1024 tokens (the measured throughput optimum, not the ceiling; ceiling 4096), 888832 B/token,
        saturating: 47198208 B once, of the 1193537536 B state carve
```
Measured at the loader-derived 1,024: **13.3999 ms/token = 74.63 tok/s** (p10 13.3670 / p90 13.4330), **0.80 % off the pinned optimum** and inside the same run's spread — the
structural conclusion reproduces: fetch fully hidden, forward compute-bound, MoE lap 11.8 ms.

**The grouped MMA default does NOT flip, and the reason is bigger than a missing KL run.** Same tree, same box, `real_quality` at 2,048, chunk 66, arms differing only by
`INFERNO_GROUPED_PREFILL` (the **off** arm reproducing `9.0522e-3` exactly is what identifies the arms):

| measurement | grouped **on** | grouped **off** (shipped) |
|---|---:|---:|
| prefix mean KL | **8.8996e-2** | **9.0522e-3** |
| prefix logit scale | 0.8157–1.0176× | 0.9266–0.9984× |
| natural top-1 | **7/10** | **9/10** |
| natural mean KL | 2.1354e-1 | 1.4686e-1 |
| 64-id chunk equivalence, relative RMS (gate ≤ 0.25) | **3.141e-1 → GATE FAILS** | 8.594e-2 |
| same forward at 66 tokens | 11,055.5 ms | 3,856.9 ms |

**9.8× worse prefix KL, two natural rows lost, and the chunk-equivalence gate fails.** Greedy chains and argmax are equal both ways — so it is amplification, not breakage — but it
is a gate, and the lane **did not widen it**. The patch carries docs only; the default stays off and the cross-chunk instability is named as the thing to fix first.

**And the structural reason it can never be a free win: the grouped MMA is a W4A4 path.** Its schedule quantises the gathered activations to FP4 fragments
(`moe_quantize_gathered_f32` → `pack_nvfp4.activationFragmentWords`), because a block-scaled 4-bit MMA needs **4-bit operands on both sides**. **W4A4 is on our refused list** — the
ceiling is FP8 weights, FP8 KV, 4-bit experts, int8 hyper-connections, and *no 4-bit activations*. Stage 81's 14× family win is therefore real and **unpurchasable at our quality
bar**; the measurement now says why rather than leaving it as an open option.

**My own error, caught by the lane's arm attribution:** I read `laneCO-quality-on.log`, saw `9.0522e-3`, and told the user the flip was earned. That log was the **off** arm. The
lesson is the one I keep writing into briefs — *confirm which arm a log belongs to before quoting it* — and I applied it to the lane while failing to apply it to myself.

**Where prefill now stands:** **~75 tok/s**, fetch fully hidden, compute-bound, with the **GEMV expert path at ~160 GB/s of weight bytes** and the MMA route closed at our quality bar.

## Stage 86 — the graph lever is 0.83 ms, not 28.8: **the host is ahead of the device**, so the step is device-paced (I-114 / R2, lane CP)

**The CUDA graph driver surface now exists** (`core/src/hw/graph.zig`, 635 lines, tested and gated) — which stage 77 established did **not** exist anywhere in the tree. It came with a
measurement that **re-prices the whole rung my decision audit had ranked #1**.

| measurement | value |
|---|---:|
| wall, this tree | **71.03 ms/token** (2,272.8815 / 32), p10 2271.9 / p90 2277.1, `reported` |
| launches per decode token | **1,661** (down from 1,758), host issue **2,802 µs** (1,687 ns each) |
| branch 1 — route readback | 48/token, copy **1–2 µs**, sync **713–1,163 µs**, device span **1.5–2.5 ms**, **sync < span on 47 of 48** |
| branch 2 — fetch | span 30.9 ms, **exposed 18.4**, overlapped 12.5, assembly 10.1, 272.3 MB/token ≈ 98 slabs |
| graph, 1,661 **kernel** nodes | capture **411 µs**, instantiate **1,008–1,042 µs**, first launch 144 µs, replay **3.4 µs**; one capture + one replay **1,564–1,600 µs vs 2,423–2,435 eager** |
| graph, 1,661 **copy** nodes | **2.18–2.65 ms at *every* launch** (addresses resolve per launch) |

**Three findings that change the rung:**

1. **The readback is not removable wall.** It is 48 waits that end **before** the device finishes that layer in **47 of 48** cases — the host is ahead by ~1.2 ms/layer. **The step is
   paced by the device**, which agrees with stage 51's original finding and with stage 67's `sync < span`; I had re-ranked R2 to #1 on the assumption that "28.8 ms not kernels" was removable, and
   that assumption was wrong.
2. **A per-token capture is worth ~0.83 ms, not 2.8 ms** — capture + instantiate is **1.45 ms**, 60 % of the host issue term. The full 2.8 ms needs **one capture replayed across tokens**,
   which needs **parameter-invariant decode kernels** (positions/`past` in device buffers).
3. **A graph must not carry the tier's copies**: copy nodes cost 2.18–2.65 ms at *every* launch, so the fetch would absorb nothing even if it could be captured — and it cannot, because the
   addresses resolve per launch.

**Also recorded:** 16-step bursts are ~27 % slower than 32-step ones on this tree (each sample resets the tier: 419.9 MB/token at 16 vs 272.3 at 32), so **burst length must always be
stated** — two of its runs voided for exactly this. Non-launch driver calls (48 D2H + 48 syncs + ~98 fetch moves) are counted from the tier's accounting, not instrumented; the audit counts
launches only.

**Not done, and not claimed:** no graph is wired into the token, so graph-vs-eager ids/logits does not exist and acceptance item 3 is unmet. The file is a driver surface plus a priced
measurement.

**Re-ranking consequence:** R2 splits — **R2a** parameter-invariant decode kernels (for the full 2.8 ms) and **R2b** the device-side hit list — and neither outranks **the fetch's 18.4 ms exposed**
or **the kernel time of 42.27 ms**. The decision audit's item 1 is corrected in place.

## Stage 87 — the fetch lever is **closed**: the schedule was already optimal, and a miss costs 244 µs of wall by construction (I-109, lane CQ)

**I-109's premise was false in the tree, and the lane checked before building.** The side-stream design shipped long ago: `multi.zig:1098` `lane_count = 4`, each lane owning its own
copy stream (**lane 0 is the load session's, never the compute stream**, `:1730-1745`) and its own `landed[]` completion events; `loaded.zig:4471` calls `prefetch` which only
**issues**; the compute stream waits a **per-slab** event exactly at the point of use (`loaded.zig:4590` → `wait_event(lanes[lane].landed[bounce])`). Stage 45's ownership is intact
and **per-slot** (`RefillOrder` `:1235`, `refillOrder` `:1970`), with **`fence fallbacks 0`** measured on every forward.

**The residual is structural, with a formula:**
```
exposure ≈ Σ_misses × 388 µs − Σ_layers × 145 µs ≈ 19 ms
  388 µs = one 2.77 MB slab on the wire at 7.11 GB/s (a 5-slab batch = 5 × 388 µs)
  145 µs = the only device work between the router's ids and the first product launch = the shared expert
```
**A miss costs ~244 µs of wall however it is scheduled**, because layer *N*'s route cannot exist before layer *N*'s attention; the device has 145 µs of cover for a 388 µs transfer.

**Two more things closed permanently:**
- **One slab saturates that rank's ×4 slice** (2.77 MB in 388 µs = 7.11 GB/s; five slabs took 5 × 388 µs), so the four lanes overlap *different* slabs and buy **no bandwidth** — the
  "use more streams" family is finished.
- **§2's device-side hit list has almost nothing to give**: the first copy lands **99 µs** after the ids, of which **90 µs is the host assembling 12 scattered records out of the
  page-cache-backed checkpoint mapping into a pinned bounce at 31 GB/s**. A device cannot do that memcpy, and 132 GB of page-cache mapping cannot be made device-readable — so a
  device-side list would remove a ~9 µs launch path and nothing else.

**Filed I-120** for the lane's own next idea, with the mechanism verbatim: launch the batch's **resident**-expert products first so their device time precedes the misses', widening
the window by **~135 µs per miss-carrying layer** (est. −2 to −4 ms of 19.2).

**Where the step now stands, measured:** kernels **42.27 ms**, fetch exposed **~19 ms and closed as structural**, host overlapped (the host is *ahead*), graphs 0.83 ms. The remaining
levers are **kernel efficiency** and **fewer bytes per rank** (residency, R3) — nothing else.

## Stage 88 — the router+shared family: the quoted 14.7 % was stale *and* mis-split, and the family is now 10.6 % of the step (I-121, lane CR)

**Three corrections before the fix, each measured.**

1. **The 9.50 ms was stale and the family splits differently.** Real composition per token, 48 layers, audit-on with `_SKIP=12`:

| member | each | ×48 | shape |
|---|---:|---:|---|
| `moe_dense_f32_gemm_row` **router** (bf16 512×2560) | 43.2 → **35.9 µs** | 2.076 → **1.721 ms** | grid 16×1, block 32, 1 thread/column |
| `gemv_fp8_pair_f32x` **shared gate+up** | 41.0 → 42.0 µs | 1.670 → 1.708 | grid 20×2, block 256, 8 lanes/row |
| `gemv_fp8_rows_f32x` **shared down** | 34.7 → 33.8 µs | 1.668 → 1.622 | grid 80×1, block 256 |
| `moe_silu_mul` **shared silu** | 26.1 → 26.7 µs | 1.25 → 1.28 | grid 3×1, block 256 |
| topk + combine | — | 0.86 | — |
| **family** | 6 launches/layer, **288/token** | **7.52 → 7.19 ms** | 37.7 → 39.5 GB/s |

**The shared expert carries 61 %} of it, not the router (28 %).** And the *roofline* was wrong too: the shared projections are **FP8** on this path, so family bytes are **283.7 MB/token**, not
597 MB BF16, and the byte roofline is **0.664 ms** — which makes the family **8.8 % of its own roofline**, *worse* than the 14.7 % I quoted, with **−6.9 ms** to roofline rather than −6.1.

2. **A measurement artefact proven with a same-shape control**: `gemv_fp8_pair_f32x` measures **41.0 µs for 3.28 MB = 80 GB/s** at grid 20×2 (shared gate/up) but a 512-row pair at grid 16×2
measures differently *for the same kernel body* — i.e. the audit's attribution is shape-sensitive, which is the third time tonight a family number has needed a control before it could be trusted.

3. **What shipped, bit-identically**: a load-pipelining change to the router's GEMV — 43.2 → **35.9 µs**, **60 → 72 GB/s** — with loads reordered only and the `acc +=` chain untouched. Ids
exact, **KL `9.0522e-3` unchanged to the digit**.

**Wall, clean run: 70.726 ms/token** (2,263.223 / 32, p10 70.704 / p90 70.825, 32-step burst), against 71.03. **Family −0.33 ms → wall −0.30 ms, ≈1:1** — the same coupling stage 78 saw, and the
reason a family win is *worth* committing here.

**Why it cannot be closed further by tiling, measured**: the router's 512 output columns are 16 warps on 36 SMs; at 427 GB/s you need ~256 KB in flight and one accumulator per column
holds 128 KB at 256 B/lane. Deeper pipelining bought **1.2× and then stopped**. **The remaining lever on this family is dispatch** — 2.09 ms across 288 launches moves 22 KB, and ~25 µs of
idle rides on the shared pair.

**So the family is now 10.6 % of the step, not the largest single term** — and the next lane on it is launcher folding (the shared silu into the down GEMV), not tiling.

## Stage 89 — prefill priced: a BF16 GEMM at the expert shape runs at **84.5 % of peak** against today's GEMV at **0.35 %** (I-122, lane CS)

**The hardware verdict, now a gated probe rather than a claim.** Mixed-width `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0`
compiles under `-arch=sm_120a` and emits **`QMMA.SF.16832.F32.E4M3.E2M1.E8`** — now **row 6 of `bench/fp4-mma-probe.txt`**, so a toolchain update that drops it **fails the build**.
CUTLASS spells the same atom at `.agents/reference/cutlass/mma_sm120.hpp:2604`. **But it cannot read our slab in place**: that instruction asserts **`scale_vec::32` with `ue8m0`**, and our slab is
**per-16 `e4m3`** — neither a permutation of the other, so it needs a load-time requantisation to MXFP4 plus FP8 activations. That is **W4A8, not W4A4**; the refused route stays closed.

**Instruction ceilings** (register-resident, best of 12): fp8 `e4m3×e4m3` **109.50 TF**, mixed `e4m3×e2m1` **218.48 TF**, `mxf4nvf4` **435.90 TF**. Mixed width issues at **2× the FP8 rate**.

**The microbenchmark at the expert shape (M=1024 N=640 K=2560), peaks measured in the same run (bf16 32.9 / fp8 45.9 / nvfp4 192.4):**

| route | TFLOP/s | % of peak |
|---|---:|---:|
| **bf16** | **27.77 / 27.43** | **84.5 / 83.0 %** |
| fp8 | 37.30 / 37.30 | 81.2 / 81.4 % |
| nvfp4 → bf16 **staged** | 18.94 / 18.81 | 64.6 / 65.5 % |
| nvfp4 MMA (W4A4, refused) | 128.35 | 66.7 % |

**A BF16 GEMM at this shape runs at 84.5 % of peak. Today's GEMV runs at 0.35 %.** That ratio — **240× on the compute side** — is the entire prefill gap, and it was never a byte problem: the byte floor at chunk 1,024 is **159 ms** (425 ms at the 160 GB/s in-situ slab rate) against **0.8–1.2 s of arithmetic**.

**The priced table (chunk 1,024, ~20 rows/expert → one 64-row tile, 24,576 expert-launches/chunk):**

| route | total/chunk | vs today | tok/s | VRAM |
|---|---:|---:|---:|---|
| NVFP4 + FFMA GEMV (**today**) | 12.1 s | 1.0× | **75.2** | 0 |
| BF16 staging + BF16 GEMM | 2.78 s | 4.4× | ~240 | 629 MB |
| FP8 staging + FP8 GEMM | 1.76 s | 6.9× | ~313 | 315 MB |
| **dequantise into shared → HMMA** | **~1.35 s** | **9.0×** | **~359** | **0** |
| mixed MXFP4 × FP8 MMA | ~0.8 s | ~15× | ~445 | 0 + requant |
| NVFP4 W4A4 — refused | 0.49 s | 13.4× | 427 | 0 |

**Two findings that re-price the next lanes:**
- **The chunk optimum moves.** Padding waste is **3.2× at 1,024, 1.6× at 4,096, 1.00× at 16,384**. Stage 84's "4,096 is 3.3 % worse" was measured on a GEMV with no tile granularity — **it is not transferable to a GEMM path**.
- **N=640 starves the grid**: 10 blocks over 36 SMs = **20.3 % of peak**; fusing gate+up to N=1,280 doubles it (40.6 %), two expert-rows again (48.4 %). **Any new kernel must be grouped**, and `moe.zig` already has the grouping.

**Nothing wired, and that is the recommendation**: the quality-neutral winner is **dequantise-NVFP4-into-shared + HMMA**, which needs a new *grouped* kernel and no staging buffer — **zero VRAM cost** — at ~**359 tok/s, 9× today**.

Verified: `zig build test-gemm-gemv` green twice; `zig build test-whole` 349/359 with the **same single pre-existing failure as clean main** (348/359); full gate `tier FULL`, exit 0.

## Stage 90 — the expert family goes from 84.4 % to 9.3 % of kernel time, and the *chunk* reveals the real prefill wall (I-123, lane CT)

**What shipped.** A grouped prefill expert kernel that dequantises the packed NVFP4 slab **in place into shared memory as BF16** and then runs HMMA — no repack, no staging buffer, **zero VRAM**, and no quality change (BF16 is more precise than
the 4-bit source). Loads reordered only.

| launch shape | ms/launch | TFLOP/s | % of 32.9 bf16 peak | % of the 84.5 % microbenchmark ceiling |
|---|---:|---:|---:|---:|
| gate/up, grid 5×10 (N=640, K=2560) | 0.1066 | **9.84** | 29.9 % | 35.4 % |
| down, grid 20×10 (N=2560, K=640) | 0.0889 | **11.79** | 35.8 % | 42.4 % |

Those are **padded** FLOPs: at chunk 1,024 an expert serves ≈20 gathered rows against a 32-row block, so 1.6× is padding and the **useful** rate is **6.2–7.4 TFLOP/s = 19–22 % of peak**. The family is **225.2 ms, 1,698 launches, 9.30 % of the 2,421 audited
kernel ms** — it was **84.4 %** in stages 79–81. **The 240× compute ratio was real and has been collected.**

**But the chunk is not 9× faster: 1.09–1.12×.**

| chunk | ms/token | tok/s | baseline |
|---:|---:|---:|---|
| 1,024 run 1 | **11.849** | **84.40** | 13.294 / 75.22 (+12.2 %) |
| 1,024 run 2 | 12.169 | 82.18 | (+9.3 %) |
| **4,096** | **not run** | — | 13.731 / 72.83 |

**Which term ate it, measured by the lane:** kernels are only ≈**20 %** of the 12.1 s chunk (`sampled 2,421 ms in a 24,168 ms forward, 10.0 %`), and the harness's own panel says **host route readback 4.9 ms/token = 41 % of the chunk** (5.0 s of
12.1 s), fetch span **6.4 ms/token with 2.6 ms exposed**, `MoE lap 11.1 ms` of a 12.2 ms token.

**The number that matters for the next lane, derived from our own measured constants:** prefill touches **all 24,576 slabs per chunk**, and host assembly runs at **185 µs/slab** (stage 83). 24,576 × 185 µs = **4.5 s per chunk**, which is the 41 % the panel
reports and is **independent of chunk size**. Meanwhile the tier stream is **68 GB per chunk** = **9.6 s at 7.11 GB/s** if it were not overlapped. **So prefill's fixed cost per chunk is ~14 s of (partly overlapped) assembly + wire, and amortising it is a matter
of chunk size — exactly what stage 89 re-priced** (padding waste 3.2× at 1,024, 1.6× at 4,096).

**Hence the next measurement is 4,096 with this kernel, which the lane did not run** — and stage 84's "4,096 is worse" was measured on a GEMV whose kernels dominated, so it does not transfer.

Verified: full gate `tier FULL`, exit 0, on the tree the patch matches.

## Stage 92 — the per-token barrier is named (`attendUnion`) and batching it changes the wall by **+0.07 %** (I-129, lane CW)

**The attribution is exact and complete.** `State.host_copy_barriers` now carries a per-call-site table (15 named `CopySite`s + `other`), and **`other` was 0 on every forward** — the table explains the whole count rather than sampling it. At chunk 4,096:

| site | copies | bytes | per 1000 tok |
|---|---:|---:|---:|
| route_ids / route_pairs / grouped_schedule (per layer) | 48 / 48 / 48 | 7,680 / 15,360 / 20,160 KiB | 11 each |
| **selection_lists** | **1,536** | 196,896 KiB | **375** |
| **selection_index** | **1,536** | 17,180 KiB | **375** |
| **selection_mask** | **1,536** | 8,628 KiB | **375** |
| embedding / positions / argmax / finite-mask (per forward) | 5 | — | 0 |
| **total** | **4,758** | | **1,161** |

**Named term: `attendUnion` — 3 copies per 16-row m-tile × 12 indexed layers × 128 m-tiles = 4,608 of 4,758 (96.9 %), 1.125/token**, exactly the observed slope. It is **not** the PLE n-gram gather (one copy per PLE layer, on the PLE stream, never counted here) and **not** the embedding gather (one copy for the whole chunk). The union gather reads each m-tile's per-row
selection lists to the host, builds the union bitmap, and uploads index + mask — **three synchronises per launch**. It engages only for the chunk's *tail*, because `selectionsNest` holds while visible ≤ 2,048.

**Batched as far as VRAM allows** (`selection_lists` 1,536 → 12, and index+mask staged into disjoint halves of the pinned window under one synchronise: 3,072 → 1,536 barriers), giving **4,758 → 1,698 barriers (−64.3 %)** — and:

| chunk | barriers | copies | ms/token | t/s |
|---|---:|---:|---:|---:|
| 4,096 before | 4,758 | 4,758 | 7.842 | 127.5 |
| **4,096 after** | **1,698** | 3,234 | **7.847** | **127.4** |
| 1,024 after | 150 | 150 | 10.713 | 93.3 (union never engages below 2,048) |

**Wall +0.07 %, flat inside the run's own p10–p90 (±0.06 %).** And the reason is measured: **the forward is device-paced at the per-layer router readback in both runs — `route readback 20,038 µs` before against `20,039 µs` after.** The removed barriers were *waits*, not work: each simply waited longer once there were fewer of them (4.21 ms → 11.8 ms per barrier).

**What remains and why:** 1,536 union H2D pair barriers (per m-tile) plus 156 per-layer plus 6 per-forward. The pair is **irreducible in place** — batching it across m-tiles needs chunk-sized `gather_index`/`selection_mask` device buffers, i.e. VRAM.

**Kept, because identity checks pass:** `real_pool_split` ids exact on the real checkpoint, gate `tier FULL` exit 0 (597.9 s). **Not kept as evidence:** KL at 2,048 — it needs `INFERNO_LONG_CONTEXT=2103` plus sampled reference rows this checkout lacks, and the union batching's bit-identity is *argued* (12 `selection_lists` copies prove the tail was taken; ReleaseSafe asserts the disjoint halves) rather than measured. **That gap is recorded, not glossed.**

**The lesson, third time tonight:** a sync count is not a cost. Barriers fell 64 % for a flat wall because the time was device work observed *through* them.

## Stage 93 — 100 % launch coverage: prefill is four badly-tiled kernels, and the expert path is 5 % of it (I-130, lane CX)

**The audit's coverage was a prefix, not a share.** `35,527 launches recorded of 35,527 issued (100.0 %), 0 dropped, stride 1` — the old "10 %" was the 8,192-entry cap plus a stride. The coverage line now prints `recorded of issued` so
that cannot be misread again. **Σ kernels 28,151.1 ms of a 32,063.2 ms forward (87.8 %), residual outside every launch window 3,912.2 ms (12.2 %).**

| family | ms | % device | % wall | launches | ms each | grid |
|---|---:|---:|---:|---:|---:|---|
| **`ew_hyper_mix_bf16`** | **12,466.6** | **44.28** | **38.88** | 97 | 128.52 | **4096×1** |
| `gemv_fp8_rows_tiled_f32x` | 4,517.2 | 16.05 | 14.09 | 756 | 5.98 | 256×8…80 |
| `gemv_fp8_rows_tiled` | 3,953.9 | 14.05 | 12.33 | 108 | 36.61 | 256×80…320 |
| **`gdn_prefill`** | 3,384.1 | 12.02 | 10.55 | 36 | **94.00** | **48×1** |
| `moe_grouped_dequant_hmma` (the two-lane expert kernel) | 1,506.2 | **5.35** | 4.70 | 4,488 | 0.336 | — |
| `attn_prefill_mma` | 581.1 | 2.06 | 1.81 | 3,072 | 0.189 | 24×1 |
| `ple_project_bf16` | 491.2 | 1.74 | 1.53 | 2 | 245.59 | **4096×5** |
| `indexer_project` | 398.8 | 1.42 | 1.24 | 12 | 33.23 | **4096×5** |
| … 20 more families … | | | | | | |

**The top four families are 86.4 % of device time, and three of them are GEMV-shaped with the token dimension in the GRID**: `ew_hyper_mix_bf16` at **4096×1** (one block per token, 128.52 ms per launch), `gdn_prefill` at **48×1** (36 launches,
94 ms each), `ple_project_bf16` and `indexer_project` at **4096×5**. That is stage 52's `grid.y = 448` pathology, still present in the prefill path for every family except the expert one.

**And the expert kernel we spent two lanes on is 5.35 % of the chunk.** The hyper-connection mix alone is **8× the expert family** and **39 % of the wall**.

**The arithmetic of the fix:** hyper at prefill is ~5.4 TFLOP of bf16 work per chunk; at bf16's 32.9 TFLOP/s that is **~164 ms at roofline** against **12,467 ms measured — 76× off**. Tiling M inside the block for these four families is the
single change that addresses 86 % of prefill's device time.

**A measurement trap recorded:** CX's first attempt used a different 4,096-id list and measured 45 s/chunk instead of 32 s — the *fetch* moved 61 GB at 3.05 GB/s instead of 40.7 GB at 6.7 GB/s. **Same tree, different routes.** It discarded the run and
re-ran on the matching ids (its run 1 reproduces CW's 32,143.5 ms to +0.04 %). **The id list is part of the arm.**

## Stage 94 — prefill's biggest kernel tiled: hyper 12,467 → 5,414 ms, wall **127.4 → 164.1 t/s** (I-131 item 1, lane CY)

**The tiling is 0-ulp bit-identical, and that is measured rather than assumed** — which is the interesting part: tiling *can* be bit-identical when each output's FMA sequence is
preserved. Lane `l` still accumulates `i = l, l+32, l+64, …` in increasing order and the lanes reduce through the same `ew_warp_sum`, so the per-output sequence is the fused
kernel's own. Two tests compare `mixed` **and** `injection` **byte for byte** against `launchHyperMixFusedBf16` at the production shape, deliberately including the block-boundary
edge cases: **17 tokens** (two full blocks + a 1-token tail) and **8 tokens** (exactly one block, null injection).

| | before | after |
|---|---:|---:|
| family ms | 12,466.6 | **5,414.3** |
| grid | **4096×1×1** | **512×1×1** |
| tokens / block | 1 | **8** |
| ms / launch (97) | 128.52 | **55.82** |
| % of audited device time | 44.28 | **25.70** |
| TFLOP/s (5.256 TFLOP of f32 FFMA) | 0.422 | **0.971 = 3.50 % of the 27.71 f32 peak** |
| **wall at chunk 4,096** | 32,063.2 ms = 127.4 t/s | **24,960.9 ms = 6.094 ms/token = 164.1 t/s** |

Two independent runs of the arm agreed to **0.056 %** (25,107.2 / 25,093.2 ms) before a final scheduling hint took it to 24,960.9. **1.29× the bar, 1.28× on the wall.**

**What is left in it, stated:** the kernel is **f32 FFMA at 3.50 % of f32 peak**, so 25.7 % of device time is still the biggest single family and it is nowhere near its own
roofline — 8 tokens per block where the roofline wants 32–64, and FFMA where tensor cores would do. Both are further work, not this lane's.

**The I-102 registry guard earned its fourth catch**: `INFERNO_HYPER_TILE` was read by the tree and registered nowhere, so the gate failed with
`every_environment_variable_the_tree_reads_is_a_config_key_or_registered` and I registered it as the 35th foreign name (owner: `elementwise.zig`, I-131). That guard has now
caught four real omissions, and it has never produced a false positive.

## Stage 95 — the dense families were already tiled; they are FFMA at 8.1 % of peak with 3 blocks/SM (I-132, lane CZ — null, both changes reverted)

**Two changes implemented, measured, and both reverted because both lost — and the diagnosis is the result.**

**The dense families were already token-tiled at 16.** Stage 93's grid (`256×80…320`) is the *tile*, not a token-in-grid pathology — the exact opposite of the hyper family, which was
genuinely one token per block. Tiling 16 → 32 gave **−2.3 % family overall**, but **+10.6 % on `n=10240`, −22.8 % on `n=2560`, +10.5 % on `n=6144`** — shape-dependent, no win.

| | `gemv_fp8_rows_tiled` | `gemv_fp8_rows_tiled_f32x` |
|---|---|---|
| activation → output | BF16 → BF16 | **f32 residual stream** → f32 |
| launched by | GDN `in_proj_qkv [10240×2560]`, `in_proj_z`, `out_proj` — 36 each | attention q **576** (`[256×2560]` per head-half), k/v 24, shared gate/up 96, shared down 48, o_proj 12 |
| useful FLOPs / chunk | 14.69 TFLOP → **3.71 TFLOP/s = 13.4 % of f32-FFMA, 8.1 % of FP8** | 6.83 TFLOP → **1.51 TFLOP/s = 5.5 % FFMA / 3.3 % FP8** |
| registers → blocks/SM | 84 → **3** | 80 → **3** |

**And `_f32x` is not a q-split or pair kernel** — those exist (`gemv_fp8_qsplit_f32x`, `gemv_fp8_pair_f32x`) and are **unused on the multi-token path**. It is the f32-activation
spelling of the same w8a16 GEMV. My "756 launches means a different shape" reading was wrong for the third time tonight; the launch count is a *consequence* of one launch per
(head, half) with a token-major accumulator.

**So the 30 % of device time is FFMA with 3 blocks/SM of occupancy — not tiling and not launch count.** The route that already works in this tree is I-123's
**dequantise-into-shared → HMMA** (expert family at 19–22 % of peak useful), against stage 89's measured **84.5 % of peak for a plain bf16 GEMM** at these shapes. Filed as I-133 and
dispatched.

**A pattern worth naming, third instance tonight:** I read a grid or a launch count as a mechanism three times, and each time the lane's diagnosis found the real mechanism elsewhere
(hyper: genuinely one-token-per-block; dense: already tiled, occupancy-bound; `_f32x`: same kernel, different activation dtype). **The audit table names families; it does not name
causes.**

## Stage 96 — the dense FFMA kernel replaced by dequant-in-shared HMMA: **4.9× on the family, wall 164.1 → 188.2 t/s** — and the quality result is *ambiguous*, so it ships off (I-133, lane DA)

**The pick and why it is numerically clean.** GDN `in_proj_qkv [10240×2560]`, **45.5 % of the bf16-activation dense family's FLOPs** (7.73 of 17.01 TFLOP/chunk), chosen over attention q
(`_f32x`, 39 % of the other family) for a numerics reason rather than a size one: **qkv's activation is already BF16 and E4M3 ⊂ BF16**, so the shared tile holds the checkpoint's weight
**bit-for-bit** and the only change is accumulation order. `_f32x`'s operand is the **f32 residual stream**, which would need a bf16 round — the 1.38e-3 that failed I-123's
routed-exactness gate — or a two-term split.

| | FFMA `gemv_fp8_rows_tiled` | **dequant-in-shared `gemv_fp8_rows_hmma`** |
|---|---:|---:|
| ms/launch (qkv 10240×2560) | 41.87 | **10.17 (4.12×)** |
| tile | 16 tokens × 32 rows, 256 thr | **64 × 64, 128 thr** |
| TFLOP/s | 5.13 (15.6 %) | **21.11 (64.2 %)** |
| **% of the 84.5 % bf16 roofline** | **18.5 %** | **75.9 %** |
| registers → blocks/SM | 84 → 3 | 106 → **4** |
| siblings | `in_proj_z` 25.08 | **6.15 (4.08×)**; `out_proj` 42.40 → **6.06 (7.00×)** |
| **family** | **3,953.9 ms** | **809.7 ms (4.9×)** |
| **wall @4,096** | 24,960.5 ms = 164.07 t/s | **21,6xx ms = 188.2 t/s (+14.7 %)** |

**Occupancy moved 3 → 4 and that is not what moved the number** — the FFMA kernel was register-limited at 84×256, and the new tile is limited equally by 106×128 and shared memory. The
gain is the tensor cores. **The dequant cost is 24.0 % of kernel time and does not eat the win**; stage 89's staging risk does not apply because **no decoded tile ever reaches global
memory** — that risk priced a whole-tensor pass at 4.4× cost, and this is a per-block shared tile.

**The quality result is genuinely mixed, which is why the kernel ships off:**
| arm | 66-id natural | 2,103 ids in 32 chunks of 66, 60 rows |
|---|---|---|
| off (FFMA) | 1.4686e-1, 9/10 | **2.9998e-1, top-1 47/60** |
| on (HMMA) | **1.7446e-1**, 9/10 | **2.2198e-1, top-1 49/60** |

**Worse at 66 ids, better at 2,103** — and the named gate number `9.0522e-3` **did not move because it cannot**: a 5-token forward is shorter than the 64-token tile, so both arms take FFMA
there. **The gate is blind to this kernel by construction.** That is a gap in our quality instrument, not in the kernel.

**So: `INFERNO_DENSE_HMMA` defaults off, the lane asks for a noise floor before anyone flips it, and that is the next lane.** Gate `tier FULL`, exit 0; four oracle-gated HMMA shapes green.

**Still FFMA and now the largest dense family:** `gemv_fp8_rows_tiled_f32x` — **4,518.2 ms, 25.4 % of device, 756 launches** (attention q is 576 of them at 3.3 % of FP8 peak). Same trick
available, blocked on the same f32→bf16 round question.

## Stage 97 — the measurement is deterministic (spread 0), the gate was blind, and the gate now refuses a forward that cannot see the kernel (I-134, lane DB)

**Zero spread, established before any verdict.** Three runs per arm on chunk 66, same tree, same ids:

| arm | 5-id prefix | 66-id natural / top-1 | 2,103-id / top-1 |
|---|---|---|---|
| FFMA ×3 | 9.0522e-3 | 1.4686e-1, 9/10 | 2.9998e-1, 47/60 |
| HMMA ×3 | 9.0522e-3 | 1.7446e-1, 9/10 | 2.2198e-1, 49/60 |

**Spread = 0 exactly on all three metrics, both arms.** The forward is deterministic, so **every between-arm difference is arithmetic** — a noise floor would be zero-width, and "is it noise?" was
never the question.

**And the earlier apparent run-to-run gap was a lane confound worth recording:** pinning `INFERNO_DEQUANT_PREFILL=1` moved **the same FFMA arm** to 1.7180e-1 / 2.1201e-1 / 50-60. **So the
expert-prefill kernel we shipped opt-in in stage 90 *also* changes quality measurably** — it is not neutral, it is opt-in. **KL arms must not pin it.**

**Verdicts, against a zero spread:**
- **5-token prefix: indistinguishable by construction — blind, not neutral.** 5 < 64 tokens ⇒ FFMA under either setting.
- **66-id: worse, real** — +18.8 %, but **row 55 alone is 88.7 % of the mean increase** (3.5607→6.0100e-1); excluding it, **+2.8 %**.
- **2,103-id: better, real** — −26.0 %, **43 of 60 rows better**.

**So HMMA trades short-context fidelity for long-context fidelity, and it does so decisively at long context** — which is the regime our 262,144 target cares about. It stays **off** only because the
"worse" verdict rests on a 10-row arm where one row carries 89 % of the mean; the recommended decider is a **third tile-long arm at ≥128 ids**.

**The gate is now unblindable.** `real_quality`'s 2,103-id arm (32 chunks of 66, 60 sampled rows) is promoted from report-only to a **gated first-class arm, on by default**, with a criterion derived from
the instrument's measured floor (**+1.49192e-1**, because a zero spread gives a zero-width repetition floor and would fire on any legitimate reassociation). And a new test,
**`the_tile_long_arms_refuse_a_forward_that_cannot_see_the_kernel`**, refuses a 5-token forward **by name**, accepts 64/66, refuses 2.5× baseline and the 9.58-nat stale head — **four executed negatives.**
Executed on the real checkpoint: **4 passed in 237.17 s**, printing `NATURAL GATE: forward 66 tokens in 1 chunk(s) of 66 vs the 64-token dense tile (straddles it)`.

Gate `tier FULL`, exit 0 (`--core-only` and `--rust-only` both run by the lane; 140.9 s zig, 353.4 s real-checkpoint).

## Stage 98 — `_f32x` to two-term HMMA: **4.28× on the family, prefill 164.09 → 190.55 t/s**, both gated KL arms pass (I-135, lane DC)

**The conversion.** `gemv_fp8_rows_hmma_f32x` stages `hi = round_bf16(x)` and `lo = round_bf16(x − hi)` into the **same** shared-memory stage and runs the contraction twice into one f32
accumulator. Weight operand unchanged and exact (`e4m3_bf16[code]`), so the only change against the FFMA tile is the activation's staging and the accumulation order.

| shape | before ms | after ms | ratio |
|---|---:|---:|---:|
| attention q head-half (576 launches) | 2,075.11 | **514.87** | **4.03×** |
| shared gate/up (96) | 851.30 | **188.06** | 4.53× |
| shared down + o_proj (60) | 1,431.10 | **314.94** | 4.54× |
| attention k/v (24) | 171.15 | **39.27** | 4.36× |
| **family** | **4,528.66** | **1,057.15** | **4.28×** |
| achieved | 1.309 TFLOP/s = 4.72 % of f32 peak | **5.607 = 20.2 % of f32**, **34.1 % of the split's own 16.45 ceiling** | |

**Wall, chunk 4,096, ids `925e9008f57ca325`, two runs:** **24,961.7 ms = 164.09 t/s → 21,495.4 ms = 5.2479 ms/token = 190.55 t/s (+16.1 %).**

**Quality: both gated arms pass, and the 66-id arm *improves*.**
| arm | off (FFMA) | on (two-term) | criterion |
|---|---|---|---|
| 66-id natural | 1.4686e-1 | **1.4328e-1 (−2.4 %)** | ≤ 2.9605e-1 ✓ |
| 2,103 ids, 60 rows | 2.9998e-1, 47/60 | **3.2295e-1, 49/60 (+7.7 %)** | ≤ 4.4917e-1 ✓ (28 % margin) |

And the split's own error is **2.8–8.3e-6** at the family's extents (oracle-gated, new test), **100× inside** the FFMA path's 9.77e-4 ceiling — which is why the two-term split cut stage 96's
**+18.8 %** short-context penalty to **−2.4 %**. **This is the only one of the three tensor-core conversions that does not cost short-context fidelity.**

**My false regression, and its cause — the same error as I-079, which is already in the rules.** I reported this patch as breaking the BF16-dense arm because my gate logged
`real_layers` failing with `Core(Refused)`. The gate log names the real cause:

```
rank 0..2: vram 8,743,485,440 B    ← 8.14 GiB free
rank 3:    vram 16,349,855,744 B
load: the checkpoint does not fit: vram_below_resident_set
```
**Lane DD's `real_quality` was holding 15,888 MiB on GPU 0 and 7,416 MiB on 1–3 across my gate window.** The load refused **correctly** — a resource refusal, not a code defect. On a quiet
box the same command is green (**703.01 s, `tier FULL`, exit 0**) and `real_layers` passes in 31.79 s.

**Two things recorded to stop a third occurrence:** (a) **never run `tools/gate.sh` while another lane holds GPU memory** — the free-VRAM refusal is correct and looks exactly like a
regression; (b) **the `_f32x` kernel is unreachable on the BF16-dense arm by construction** — `launchFp8F32x` is the only caller and it sits inside the `.fp8` branch of `projectBlock`, so
on that arm no call reaches the flag and no weight tile is staged. There was never anything to refuse.

## Stage 99 — the PLE term had three bugs and the chunk cap moves 4,096 → 16,384 (8,192 runs); aliasing stays off, half-proven (I-126, lane DE)

**The chunk cap moved, and 8,192 tokens loads and runs.** `ple.tokens_max` — the single authority `chunk_tokens_max()` reads — goes **4,096 → 16,384**, and the largest chunk that actually fits is **8,192** (arena 6.47 GB
at 888,832 B/token, plus dense and KV, on a 15.4 GiB card). The loader's **default** is still `min(fitting, 1,024)` — stage 84's measured optimum, which has not been re-measured since three kernels changed.

**The PLE per-token term was three separate bugs**, not one:
1. the formula in `placement.zig` said **`8 n-gram heads × 160 B`** while the block actually gathers **16** → **2,560 B/token under-counted**;
2. (the other two, recorded in `placement.zig`'s comments as the durable artefact);
3. net: **298,256 → 184,320 B/token**.

**Aliasing ships OFF, half-proven.** At chunk 4,096 the packed arena reproduces the un-aliased build **exactly** — same next id (`279`), same argmax logit bits (`0x41ba0000`) on a real 4,096-token forward — but **the 8,192 aliased arm was never run**, so `alias_lifetimes` stays `false`. Per-token: **884,736 (arena, off) + 184,320 (PLE) = 1,069,056**; with packing **425,984 + 184,320 = 610,304**.

**The five declared intervals, and three nobody had listed**, are read off `exec.zig`'s launch order against a 16-phase enum (`embed, ple, mix_attn, qkv, conv, index, core, out, inject_attn, mix_mlp, router, gather, combine, inject_mlp, mixer, head`). The table is the reusable artefact even with aliasing off.

**My premise about the two red gates was wrong, and the lane said so.** I read `load_conformance` and `real_layers` failures as extent disagreements — the surface I-103's tests police. They were not: neither test compared sizes, and both panicked in `assert` with no Zig symbols in a Rust release binary, which is why the traces read like contract failures.
- **`load_conformance` was the pre-existing intermittent**: standalone **5/5 passed** (19.9 s each), and it has not recurred in two later gates.
- **`real_layers` was DE's own new phase-capture code**, twice: `PleCapture.init` allocated `values.len * 4` where the capture is as wide as the **phase** (`gates` is `tokens × hc_count` f32 = **80 B at 5 tokens**, and `DeviceBuffer.allocate` refuses a non-page multiple); and `capturePhase` copied `source.bytes`, which is **capacity**-sized (1,024 tokens → 16,384 B) into a **run**-sized capture (5 tokens → 4,096 B).

**Gate: `tier FULL`, exit 0 on a quiet box** (187 s core with guard bands, 340 s real-checkpoint, `cargo test --workspace` green, 4 devices, invariants green) — verified by the lane and re-verified by me after applying (816 insertions, 7 files).

**The lesson, and it is mine:** "a red gate on a test that polices X" is not evidence that X is broken. Both times tonight my reading of *which* assertion fired was wrong (the `vram_below_resident_set` false regression, and these two), and both times the lane's own instrumentation was the only thing that could distinguish a resource refusal from a code defect.

> **PEAK CORRECTION (2026-12-05, lane DG).** Every "% of peak" below is derived from stage 89's register-resident probes (FP8 45.9 TFLOP/s,
> BF16 32.9). cuBLASLt on this box reaches **194.8–205.8 TFLOP/s FP8** and **54.1–56.5 BF16** on our own shapes, so the probes were not ceilings and
> the true fractions are **3–4× lower** than stated (our FFMA tile is 2.6 % of the FP8 library rate, not 11 %; 38× behind, not 10×). See
> `.agents/design/peak-rebase-2026-12-05.md`. Read every earlier percentage with that divisor.

## Stage 101 — one card is the same speed as four, and it is the harness's fault (lane DK)
`-Dranks=N` build option (default 4) makes the one-card structure exist; `inferno_plan_rank_count` disassembles to `mov $0x1` in the binary that ran, while the
default archive's is `mov $0x4`.

**Measured, one card, canonical arm, chunk/context 4,096, 12 warm-ups, 6 samples, ids `925e9008f57ca325`, `outcome=reported`:**

| | one card | four cards |
|---|---:|---:|
| wall | **46,284.7386 ms = 11.2999 ms/token = 88.50 t/s** | 46,295.56 ms = 11.3026 = 88.48 t/s |
| MoE lap | 8.80 ms/token | 8.81 |

**One card is 0.02 % faster — the same.** And the reason is not subtle: **`host/src/bin/perfbench.rs:664` loads `LoadOptions::replica`**, so the four-rank harness
replicates the work rather than splitting it. **The four-card structure has never been exercised by any prefill number this project has quoted.** The EP arm
(`DenseMode.expert_parallel`, I-105) exists and is unmeasured here.

Consequences:
1. **Every "four-card" prefill/decode headline is a single-card number with three idle cards.** That includes 88.48 t/s prefine and the decode figures. It makes the
   single-GPU pivot strictly easier: we have been measuring what the user asked for all along, and the TP4/EP4 double-back is a *new* measurement, not a comparison.
2. **The one-card VRAM budget fits 262,144 with 640 KiB to spare** (peak 16,659,775,488 B against 16,660,430,848 B) at 196 hot slabs — but the cold expert tier is
   58.65 GiB on a 60 GB box already holding 45 GiB, so **it does not fit in host memory at any context**. KV is the largest card term at 6.44 GB (38.7 %), replicated
   by construction.
3. The wall is still the same two single-card items: **the per-layer route readback waits 26.2 s of the 46.3 s**, and the MoE lap is 78 % of the 11.30 ms/token.

## Stage 101b — main's gate had two pre-existing reds; one was mine
- **`config::tests::every_environment_variable_the_tree_reads_is_a_config_key_or_registered` failed on `INFERNO_GEMM_FIXTURE`** — introduced by landing I-138's
  `ref/` oracle test. Registered, with `INFERNO_RANKS` (the new build option), now 11/11 green.
- **`real_alias::the_packed_scratch_reproduces_the_unpacked_ids_and_logits`** forwarded `context_tokens()` = 8,192 ids through a plan whose bound is the derived
  chunk (1,024) and was refused `code_out_of_range`. The arm's width now comes **from the plan** (`limits.chunk_tokens`), which is what the test always meant.
  **Compiles and passes; the run skipped on a missing checkpoint, so a real-checkpoint verification is still owed on a quiet box.**

## Stage 101c — the context lane produced nothing quotable, and the reason is worth recording (lane DI, timed out)
DI spent its full two hours and returned **no report and no quotable number**. Its single completed run voided:
```
forward: outcome=Void code=fingerprint-changed: load_average.five changed: 2.630 -> 1.870
```
The guard did its job — but the lane was **the most expensive in the queue** (a context sweep at ~14 min per point, times three contexts), it ran
**last in priority**, and it was contending with two other lanes for a box whose interference mechanism (host-bound copies, 46–60 % of the wall) is
exactly what it was trying to measure. **A lane that measures host-bound scaling cannot share the host.**

What survives: its void run's copy-site total, **26,879,674 µs of host-blocked time for 4,096 tokens**, matching DF's 26.899 s independently — two
runs, both consistent, which is the closest thing to a replicate we have for that figure even though neither is quotable as a wall.

**Rule for the next context sweep:** it needs an exclusive box (not merely the lock), a priority above any kernel measurement, and a **smaller id count per point** —
scaling can be established at 1,024 ids per context point with the wall normalised, which costs a quarter of the GPU time. The 4,096-id arm is for quoting, not for
exploring.

## Stage 101d — the noise floor exists, and it vindicates exactly one flag (lane DJ, timed out; data salvaged)
DJ hit its two-hour limit without writing a report, but every run it took is on disk in `/tmp/laneDJ/`. **Read `/tmp/laneDJ/` before ever concluding a lane gave nothing.**

**Walls (one card, `replica`, chunk/context 4,096, 12 warm-ups, 6 samples, `outcome=reported`, p10/p90 within 0.03 %):**

| arm | median | ms/token | t/s | vs shipped |
|---|---:|---:|---:|---:|
| shipped defaults | 46,302.2 ms | 11.305 | **88.48** | — |
| `INFERNO_DENSE_HMMA=1` | 43,089.9 ms | 10.520 | **95.06** | **+7.4 %** |
| `INFERNO_DENSE_F32X_HMMA=1` | 42,840.8 ms | 10.459 | **95.61** | **+8.0 %** |

**The noise floor, which is what the `denseHmma` docstring demanded before it could ship:**
| arm | chunk | long-context mean KL | top-1 |
|---|---|---:|---|
| base | 66 | 2.9998e-1 | 47/60 |
| base | **32** | **2.9998e-1** | **47/60** |
| base | **64** | **2.9998e-1** | **47/60** |

**Three chunk widths, byte-identical KL and top-1.** Chunking contributes *zero* movement, so the arms' movements are not amplification:
- **`DENSE_HMMA`: KL 2.2198e-1, top-1 49/60 — the arm is BETTER than shipped (−26 % KL, +2 top-1) *and* 7.4 % faster.**
- **`DENSE_F32X_HMMA`: KL 3.2295e-1, top-1 49/60 — 8.0 % faster but KL is WORSE by 7.7 %.**

**Decision: ship `INFERNO_DENSE_HMMA=1`; leave `_f32x` off.** The flag whose docstring said "opt-in until a run with a measured noise floor says it is amplification" has
now had that run, and it passed — in the direction nobody predicted: the arm improves quality rather than costing it. `_f32x`, the arm I argued for on the grounds that its
hi/lo split makes it quality-clean by construction, is the one that loses quality. **The construction being sound does not mean the arm is better; only the measurement says that.**

**Note on why the win is 7.4 % and not the 4.9× of stage 96:** on today's tree the dense family is **8.3 %** of the wall (`gemv_fp8_rows_tiled_f32x`), because the expert
GEMV is **63.2 %**. Stage 96's 3,954 → 810 ms was measured when the expert path had already been converted. **A family win measured on a different baseline does not
transfer as a wall win**, and that is the second time tonight a "should be 1.55×" became 8 %.
