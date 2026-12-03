# I-079 — make the boundary foolproof: typed buffers, then a comptime-derived ABI

## Why (the bug this exists to prevent)
`moe_quantize_gathered` declared a bf16 pointer; the engine passed `state.stream_in`, an **f32** buffer. The C signature was correct on both
sides — the **value** was wrong — so it was invisible to every declaration check and to every per-block quantiser test (those were fed the dtype
the kernel declared). Only an instrument that used the real buffer found it. That is the second time this campaign has paid for a missing type.

**A Rust↔Zig declaration generator would NOT have caught it.** So this issue has two parts, and part 1 is the one that matters.

## Part 1 — dtype-tagged buffers (kills the class, at compile time where possible)
1. Give every device buffer an **element dtype**. Prefer the comptime form: a typed wrapper over the raw `DeviceBuffer` — `Buffer(T)` — used for
   the state buffers that cross kernel boundaries, so `launch*(… *const Buffer(bf16))` **cannot** be handed a `Buffer(f32)`. If a full generic
   refactor does not fit the window, do the **runtime** form instead and say so:
   a `dtype: ElementType` field set at allocation, asserted in **every** `launch*` wrapper that takes a buffer.
2. **Non-vacuity proof, which is the real deliverable**: reintroduce tonight's exact defect in a test — hand an f32 buffer to the bf16 quantiser —
   and show it **fails** (compile error for the comptime form; a named assertion for the runtime form). Paste both. A guard whose absence is
   undetectable is not a guard (this is I-052's lesson, learned twice).
3. The check must run in **guard bands**, which are on by default (`INFERNO_GUARD_BANDS=1`), so the ordinary test suite exercises it.

## Part 2 — the ABI derives itself (only if part 1 is complete)
Today `host/src/load/ffi.rs` carries **32 hand-written `offset_of!`/`size_of` assertions** and Zig carries **none** for the same structs, so drift
is caught in one direction only.
1. Use the Zig compiler as the generator: a comptime walk of the ABI `extern struct`s via `@typeInfo` that **emits** the Rust declarations
   (field names, types, offsets, enum values, `extern "C"` signatures) plus the mirrored offset/size assertions for the Zig side.
2. A gate step **regenerates and diffs** against the checked-in file, so drift is a red gate rather than a mystery. No `libclang`, no `cbindgen`,
   no new dependency — the G1 invariants must stay green.
3. Do not replace the hand-written externs yet if that is risky inside the window: emitting and *checking* is the win; the swap can be its own lane.

## Acceptance
1. The non-vacuity proof from part 1, with the compiler/assert output before and after.
2. `zig build test` and `tools/gate.sh` green with guard bands on; `zig fmt --check` clean.
3. Part 2 only if reached: the generator, the checked-in artifact, the gate diff step, and a demonstration that hand-editing the artifact turns the
   gate red.
4. A one-paragraph note on what each part would and would not have caught, in the issue file — the next person should not have to re-derive it.

## Do not
Do not change engine numerics. Do not weaken an existing assertion to make a new one fit. Do not add a dependency to the Zig core (G1).

## Outcome — part 1 done, part 2 not reached (lane AX)

**Form: comptime.** `core/src/hw/typed_buffer.zig` defines `Buffer(T)` (an `extern`-free
struct holding the raw `DeviceBuffer` plus a `T`-derived element type) and `ElementType`
(`f32`, `bf16`, plus `Fp4Pair`/`Ue4m3` for the fragment buffers). The ten state buffers on
the routed-expert path are typed fields, allocated through `State.pushTyped(T, label,
elements)` so the byte count derives from the element size. The six launches that read them
declare `*const Buffer(T)`, so a mismatch is a **compile error at the call site**. There is
no `untyped` member and no reinterpreting constructor: `Buffer(T).view` is the only view
operation and it *preserves* the element type.

**Tagged call sites** (`*const Buffer`): `launchQuantizeGathered` (bf16 rows),
`launchQuantizeGatheredF32` (f32 rows), `launchGroupedGemm` (a_frag/a_scale/output),
`launchGroupedGemmInPlace` (a_frag/a_scale/output), `launchSiluQuantize` (gate_up/frag/scales),
`launchScatterRows` (source/out), and `Model.slabGemvRows` (x/y, the routed slab GEMV's
gate/up/down operands). State fields: `stream_in`, `stream_bf16`, `moe_a_frag`, `moe_a_scale`,
`moe_gate_up`, `moe_act`, `moe_down_frag`, `moe_down_scale`, `moe_down_out`, `moe_expert_out`.

**Untagged, stated rather than implied:** the gemv/attention/elementwise/glue launch wrappers
(`launchGemv*`, `launchSiluMul`, `launchCastF32Bf16`, …) still take `*const DeviceBuffer`, and
the state buffers outside the routed path (`moe_shared_*`, `attn_*`, `gdn_*`, `hyper`,
`logits`, and every index/schedule/tile-map buffer) are untagged. Untagged buffers reach a
tagged launch only through the named `&x.raw` unwrap, which cannot gain a dtype back.

**Non-vacuity, three ways** (`/tmp/laneAX-negative-{A,B,C}.txt`, reproduced here because /tmp
is not durable):
* A — engine hands the bf16 quantiser `&self.state.stream_in` (tonight's exact defect):
  `src/model/exec.zig:4534: error: expected type '*const hw.typed_buffer.Buffer(hw.typed_buffer.Bf16)',
  found '*hw.typed_buffer.Buffer(f32)'`.
* B — a kernel *test* is fed the dtype the kernel declares (bf16) instead of the engine's f32,
  which is the vacuum that hid I-078: `src/kernels/moe.zig:5693: error: expected type
  '*const hw.typed_buffer.Buffer(f32)', found '*hw.typed_buffer.Buffer(hw.typed_buffer.Bf16)'`.
* C — a later lane widens one parameter back to `*const cuda_context.DeviceBuffer`; the
  committed witness test fails by name: `error: parameter 6 of this launch wrapper is
  *const hw.cuda_context.DeviceBuffer, not *const Buffer(f32): the dtype check I-079 added has
  been removed`. That test (`the routed quantisers and both grouped MMAs keep their dtype tags`)
  is what makes the *absence* of this guard detectable, which is I-052's lesson.

**What each part would and would not have caught.** Part 1 would have caught the incident at
`zig build` — it is the only mechanism in this tree that compares the dtype of the buffer
*value* against the dtype the kernel declares, so it also closes the per-block-test vacuum
(case B) that let the bug survive a green suite; what it does not catch is a dtype error that
crosses an untagged wrapper (`launchGemv*`, `launchSiluMul`, `launchCastF32Bf16`), an error in
the untagged state buffers above, or a *size* error, since it tags element type and not shape.
Part 2 (not reached in this window) would catch Rust↔Zig declaration drift — field offsets,
sizes, enum values, signature order — which is the opposite failure: it would **not** have
caught this defect at all, because both declarations were correct; it is worth doing for the
32 hand-written assertions that currently fail in one direction only, and it should be its own
lane.

### Inventory, precisely (the next lane's work item)

`State` fields: **10 typed / 56 raw**. Typed: `stream_in` (f32), `stream_bf16` (bf16),
`moe_gate_up`, `moe_act`, `moe_expert_out`, `moe_down_out` (f32), `moe_a_frag`, `moe_down_frag`
(fp4 pairs), `moe_a_scale`, `moe_down_scale` (ue4m3). Still raw, in the order they appear:
`hyper injection stream_out mixed logits argmax_index argmax_value positions violations
rope_positions gdn_qkv gdn_z gdn_a gdn_b gdn_beta gdn_decay gdn_conv_in gdn_conv_out gdn_query
gdn_key gdn_value gdn_core gdn_gate gdn_normed gdn_normed_f32 gdn_stage_bf16 head_bf16 attn_query
attn_gate attn_key attn_value attn_query_bf16 attn_key_bf16 attn_value_bf16 index_query
index_projected index_scores index_partial index_selected gather_index gathered_key
gathered_value attn_out attn_out_f32 attn_gated moe_logits moe_indices moe_weights moe_slots
moe_route moe_grouped_schedule moe_grouped_tables moe_shared_gate_up moe_shared_act
moe_shared_out moe_shared_gated`. (The last four are the nearest-term follow-up: they are the
shared expert's operands and they sit in the same block as the routed path.)

`launch*` wrappers: **6 typed / 57 raw**. Typed: the six listed above plus `Model.slabGemvRows`.
Raw, and therefore the remaining ways a dtype error can still travel unnoticed — every
`gemv.*` wrapper (all 12), every `elementwise.*` wrapper, every `gdn.*` wrapper,
`moe.launchSiluMul`, `moe.launchSiluSplit`, `moe.launchCombine`, `moe.launchDenseF32*`,
`moe.launchGatherF32`, `moe.launchConvertF32*`, `moe.launchRouterLogits`, `moe.launchRouterTopk`,
`moe.launchSharedGemm*`, `moe.launchPermute`, `moe.launchBuildTiles`, and every `glue.*` wrapper.
The GEMV family is the highest-value next conversion: `launchGemvBf16`.

### Part 2 — not started, and what it needs (brief correction)

Two corrections for whoever takes it: the tree has **27 `extern struct`s** in Zig, not the
32 assertions the brief implies, and `host/src/load/ffi.rs` has **21** `offset_of!` sites, so
the drift surface is smaller than stated. The ABI structs live in `weights/load_api.zig`,
`model/loaded.zig`, `model/handles.zig` and `hw/load_session.zig`; a `@typeInfo` walk needs a
name list (a `[]const type` table beside the structs) because Zig cannot enumerate a
namespace's types, and the generated Rust must mirror `ffi.rs`'s existing spelling of each
field (`*mut c_void`, `u64`, etc.) rather than Zig's. Nothing was written for part 2: a
print-only generator that no gate consumes is scaffolding, and part 1's runtime verification is
still outstanding (the suite is unrun — see the report).
