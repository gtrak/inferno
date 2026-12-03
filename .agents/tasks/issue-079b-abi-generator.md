# I-079b — the ABI derives itself from the Zig definitions (part 2 of I-079)

## Why
`host/src/load/ffi.rs` carries **21 hand-written `offset_of!`/`size_of` assertions** and Zig carries **none** for the same structs, so layout drift is
caught in one direction, by assertions someone remembered to write. There are **27 `extern struct`s** crossing the boundary.

## What
1. A **comptime walk** (`@typeInfo`) over the ABI `extern struct`s that **emits** the Rust declarations — field names, types, offsets, enum values,
   `extern "C"` signatures — plus the **mirrored** offset/size assertions for the Zig side.
2. The artifact is **checked in**; a gate step **regenerates and diffs** it, so drift is a red gate rather than a mystery.
3. A demonstration that hand-editing the artifact turns the gate red.

## Constraints
- **No `libclang`, no `cbindgen`, no new dependency** — G1 (dep-free core) must stay green.
- Do not replace the hand-written externs in this lane if that is risky; emitting and *checking* is the win, and the swap can be its own lane.
- **No GPU work**: this is pure compile-time codegen. Do not run `tools/gate.sh` or `zig build test` — a GPU lane owns the box tonight; run
  `zig build -Doptimize=ReleaseSafe`, your generator, `zig fmt --check`, `python3 tools/invariants.py`, and diff-based checks only.
- Do not change engine numerics or any ABI type.

## Acceptance
1. The generator, the checked-in artifact, and the gate diff step.
2. Proof that hand-editing one field name or offset in the artifact makes the check fail, and that regenerating restores it.
3. The 21 hand-written assertions either absorbed by the generated set or explicitly kept with a reason.
4. `zig fmt --check` and `invariants.py` clean; no GPU touched. Report the artifact's size and what it covers.
