# I-082 — the audit instrument that made every attribution is dead; restore it, and derive the harness cap

## Why this is not housekeeping
**`INFERNO_KERNEL_AUDIT` no longer activates in the Rust-driven process.** With `TOKENS=448 HOST=1 STRIDE=9` nothing is printed; `INFERNO_BENCH=1`
prints nothing; `nsys profile` makes the forward fail outright (`a device call or a kernel refused`). Lane BB therefore had to fall back to arithmetic
for three acceptance numbers and could not produce a family table at all.

Every attribution since stage 46 was made with that instrument: the 1,326,130 launches, the "54 % host issue", the batch-1 audit that found the
`blockIdx.x = token` class, the `attn_prefill` 1.129 s that justified I-081. **Without it the campaign is blind**, and tonight's findings were the
kind that only a family table produces.

## Scope
1. **Restore the audit through the Rust-driven path** (`perfbench`, `real_*` tests). Establish where it stopped working — it worked in the Zig-driven
   bench historically, so the regression is in the path or in the env plumbing (`getenv` read at init? a flag consumed before the process sets it? the
   audit's own `defer` never running?). State the cause, do not just patch.
2. **Prove it non-vacuously**: one `perfbench` forward with the audit on prints a per-family table whose rows sum to the audited wall within the 10 %
   band that stage 52 established, and a **stride-1** run of a single one-token forward prints every launch.
3. **`nsys` failing the forward** is a separate defect — report the error with the failing call, and either fix it or record it as unsupported with the
   reason. `nsys` is the fallback instrument when the event audit is unavailable.
4. **`perfbench`'s `--vram-cap-gib` must derive from the plan**, not a literal: a default of 15.5 kills a legitimate 448-chunk run (used
   16,659,775,488 > cap 16,642,998,272). The harness already knows the plan's needs; make the cap consent to them and refuse only when the plan itself
   would not fit.

## Acceptance
1. The root cause of the silent instrument, named.
2. A `perfbench` forward with the audit on: family table, rows summing to the audited wall within 10 %, and a stride-1 single-token dump.
3. The `nsys` verdict, with evidence.
4. `perfbench` runs a 448-chunk **without** an explicit `--vram-cap-gib`, and still refuses when a plan genuinely overcommits (mutate the cap and show
   the refusal fires).
5. Both gates, foreground, quiet box.

## Do not
Do not change engine numerics, the forward's default path, or any kernel. Do not silence an instrument to make a run pass — a silent audit that returns
"no data" is exactly the failure this lane exists to fix.
