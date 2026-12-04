# I-101 — the real-checkpoint walk goes **non-finite at layer 2** on main, and only a checkpoint-enabled run reaches it

## What happens
```
INFERNO_MODEL_DIR=$HOME/models/qwen38-flash-next-nvfp4 INFERNO_SHARD_LOAD=1 \
  (cd core && zig build test-gpu-support)
→ weights.load_api.test.the session view of the real checkpoint is the walk's own view
→ forward: layer 2 is not finite; the walk stops here          (error.NonFiniteLayer, exec.zig:2542)
```

## What is already excluded
- **Not the FP8 dense default**: the same refusal appears with `INFERNO_DENSE_FP8=0` and `INFERNO_DENSE_FP8=1`, on a clean `main` (8b87f9d).
- **Not the maybe-GPU-graph / row-batching diff**: byte-for-byte identical failure on clean main (`/tmp/bx-shard-alone-main-evidence.log` vs `/tmp/bx-shard-alone-mytree.log`).
- **Not a flake**: it reproduces on every checkpoint-enabled run tonight (four separate gates).

## Why the default gate is green anyway
`tools/gate.sh` without `INFERNO_MODEL_DIR` + `INFERNO_SHARD_LOAD=1` **skips** the real-checkpoint suite, so `tier FULL` passes while this refuses. That is the same
class of blind spot `real_checkpoint_gate.py` was built to close for *skips* — a test that runs and refuses is only visible in a checkpoint-enabled gate.

## The lead, from the guard bands
On every failing run the banded build warns, before the refusal:
```
(warn): read before write: kernel 'attention.apply_rope' reads 'rope_cos', which no data path has written since
        allocation or reset
(warn): read before write: kernel 'attention.apply_rope' reads 'attn_key', ...
```
An uninitialised RoPE table / KV row in a walk would put garbage into attention at the layer where attention first runs — and the test's own scope makes layer 2 the
first full-attention layer. **A guard band that warns is not a guard**: if the same conjunction can make a real walk non-finite, it should refuse.

## Also on main, same invocation
`model.runtime_check.test.the stop surface honours eos, max_tokens and a predicate` — the **test process dies** after printing the shard plan (I-041's
signal-6-at-`c.free` class). Present on both trees.

## Scope
1. Reproduce and name the cause: is `rope_cos`/`attn_key` genuinely unwritten on this path (engine bug), or written by a step the test skips (test bug)? Cite the
   allocation, the writer, and the order.
2. Make the refusal loud at the point of the fault, not 40 layers later: a read-before-write on a kernel input should **fail the walk** in a guarded build.
3. **Add the checkpoint-enabled gate to the standard suite** (or make `tools/gate.sh` refuse when the checkpoint is discoverable but the suite was skipped) — the
   blind spot matters more than the bug.
4. Confirm whether `real_generate`/`real_layers` are affected (they pass, so say what they do differently).

## Acceptance
- The cause named with evidence, and either a fix or a recorded reason it is a test-harness defect.
- A guard-band path where this conjures a refusal, with a test that fails without it.
- `tools/gate.sh` cannot be green while a checkpoint-discoverable run skips the real suite.
- Ids unchanged (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`), `real_quality` unchanged.
