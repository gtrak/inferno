# I-045 — decode on the loaded path: a sequence that grows, and the ABI to drive it

## Why
The real checkpoint can do one forward over a prompt (`loaded.zig`), and the *tiny* path already has a
type-state decode loop in Rust (I-037, `host/src/engine/decode.rs`). What does not exist is the thing the
user asked for: **a loaded sequence that accepts one token at a time, appends its KV at absolute position
`p`, and attends over `[0, p)`**. Without it there is no decode loop on the real model, and every perf
number after this one is measured on a path that does not ship.

## Measured starting point (do not re-derive; say so early if it is wrong)
- Prefill of 66 tokens: `forward_buffer_bytes = 488,628,224` = **7.06 MiB/token** → single-pass prefill
  caps at a few hundred tokens. Chunked prefill (in flight in slot-1) removes that cap for the prompt.
- One forward, 48 layers, 66 tokens: **9.96 s** cold, peak RSS 39.89 GB; 880 cold fetches, 766–786 µs/slab.
  This is a *single run*: treat it as an order of magnitude, not a measurement (dev-loop-costs.md).
- KV is **bf16** (`kv_element_bytes = 2`): at 262,144 tokens, 6.00 GiB/rank, replicated across 4 ranks.
- The existing strongest acceptance in this repo: **cached == full recompute**, and **16 exact greedy ids**
  (`169 252 39 151 132 239 223 20 198 120 47 121 121 144 96 19`) with `ulp_error 0.07`.

## Scope (30 min; this is the whole first attempt)
1. A sequence object on the loaded path that owns: KV for `[0, p)`, the GDN recurrent state, the mRoPE
   position, and `p`. `c_api.zig` exposes open/step/close with named refusal codes (never panic across
   the ABI).
2. `step(prompt_token)` appends KV **at `p`**, attends over `[0, p]`, returns logits for position `p`, and
   advances `p`. No full recompute inside the step.
3. A Rust `Sequence` in `host/src/engine/` that drives it, `!Send`/`!Sync`, `Drop`-closed (the I-036
   pattern is the template, not a new design).

## Acceptance (all four, posted output)
1. **Equality with full recompute**: for a real prompt of N=64 tokens, decoding M=16 tokens one at a time
   must produce **the same greedy ids** as 16 full recomputes over the growing prefix, and a logit delta
   within **the fp32-oracle-consistent band already used by the architecture gate** (`ulp_error ≤ 16`,
   stated with its dtype reason — not a blanket 1e-6).
2. Determinism: two runs, same ids, same logits bit-identical.
3. The existing suite is unweakened: `real_quality` (top-1 5/5, scale ∈ [0.5,2.0], mean KL ≤ 1.0) still
   passes, and `the_quality_gate_refuses_the_measured_stale_head` still fails-for-the-right-reason.
4. `bash tools/gate.sh --core-only` and `--rust-only` green; G1/G3 invariants intact; no new
   `std.testing.allocator` on a bulk path.

## Out of scope
Sampler (I-046), snapshot/restore, chunked prefill (slot-1 owns it), perf. Do not touch `ref/` semantics.

## Report
Paste: the four acceptance outputs, the ids, the logit delta with its band and reason, and anything you
had to change that the brief did not anticipate — **say so early if you spend the window on analysis**.
