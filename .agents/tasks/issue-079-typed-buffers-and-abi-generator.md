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
