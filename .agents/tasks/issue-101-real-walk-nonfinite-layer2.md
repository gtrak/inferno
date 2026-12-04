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

---

## Finding (lane BY, 2026-12-04): there is no non-finite walk. The two "leads" are other tests' expected output.

The Zig build runner prints a failing test as `error: '<name>' failed: <msg>`, and
`<msg>` is **the whole process stderr since the last failure**, not the failing
test's own output (`std/Build/Step/Run.zig`, the `.test_results` branch: every
passing test's stderr accumulates and is discarded only when a test fails).
Two of the tail lines of that buffer are *passing tests' own expected prints*:

| the line | who really printed it | status |
|---|---|---|
| `read before write: kernel 'attention.apply_rope' reads 'rope_cos' … (16384 bytes …)` | `model.tiny_check`'s mRoPE-reset regression test, which calls `applyRope` on a deliberately voided table and `expectError`s the refusal | passes |
| `read before write: … reads 'attn_key' … (4096 bytes at 0x3000)` | the epoch registry's own unit test in `hw/epochs.zig` (a fake 4 KiB buffer at 0x3000) | passes |
| `forward: layer 2 is not finite; the walk stops here` | `model.exec`'s guard test, which poisons **`scope.first + 2`** and expects the refusal | passes |

So the "uninitialised RoPE/KV at the first full-attention layer" lead and the
"layer 2 non-finite" symptom are an artefact of reading a stderr tail as if it
were a stack trace. The band does refuse today and it refuses *at the launch*:
`attention.applyRope` declares `rope_cos`/`rope_sin` as reads and `try`s
`epochs.check`, so a void table stops that kernel's dispatch with the buffer
named. New test `model.tiny_check.test.a walk over a void mRoPE table refuses at
the rotation, not at the layer finiteness guard` pins the walk-level form; with
the band's refusal removed it fails with `expected error.read_before_write,
found void` — i.e. without the band the walk *completes* and rotates by zero.

**The real failure is the plan test, and it is a test defect.**
`weights.load_api.test.the session view of the real checkpoint is the walk's own
view` fails with `TestUnexpectedResult` (reproduced on fe1aca0, 116/120). It
checks the arena with the wrong field: the extents it reads back are packed and
sized by `slot_bytes`, and for a dense-E4M3 extent `byte_len` is the **BF16
source** it replaces. Measured, per rank: 8,148,218,880 B read from the files
into 5,508,367,872 B of slots — so **301 of 301 converted extents per rank**
"overlap" their successor under the old `previous.slot + previous.byte_len`
arithmetic (instrumented run, all four ranks). 0 extents overflow the arena, so
the arena bound held; the disjointness claim is what fired. It has been red
since I-089 made the conversion the default, and nothing saw it because nothing
in the gate handed the core a checkpoint.

`resident_bytes` keeps its existing meaning (the **source** total: the Rust
`load_conformance` test pins it rank by rank), which is why the test now says so
in a comment instead of re-deriving it.

## Delivered
1. `core/src/weights/load_api.zig`: the plan test's slot-range, disjointness and
   packing arithmetic uses `slot_bytes`, and its summary line prints both totals
   (source bytes copied, arena bytes occupied, converted extents).
2. `core/src/model/tiny_check.zig`: the walk-level refusal test above.
3. `tools/real_checkpoint_gate.py` + `tools/gate.sh`: the step now covers the
   **core** as well as the host. It discovers every `core/src/**/*.zig` test that
   gates itself on `INFERNO_MODEL_DIR`, maps each to the shard that runs it by
   reading `core/build.zig`'s shard table, runs those shards with the checkpoint,
   and fails on a checkpoint skip marker or a non-zero exit; the two gated tests
   the single-device shard cannot run are named with their reason. Cost on this
   box: ~6 min added to a FULL gate (~16 min total).

## Verified after the change (lane BY, fe1aca0 + this diff)
- `tools/gate.sh` **FULL, green, 742.6 s**, run with the checkpoint present so the new step
  actually ran the suite: real-checkpoint step **393.2 s**, `cpu` shard 98/98,
  `gpu-support` 117/120 (3 skips, all device-count/capability, none about the checkpoint),
  host `real_layers` ok.
- Plan test with the checkpoint: `plan api: 32,592,875,520 B copied into 22,033,471,488 B of
  arena (1,204 converted extents), 6,144 slabs`.
- **Negative control for the gate**: on the pre-fix `load_api.zig` the same step exits 1
  (`gpu-support: 116/120 passed, 1 failed`) — the blind spot is closed, not decorated.
- **Negative control for the band**: with `checkTracked`'s refusal (and its trailing assert)
  disabled, the new walk test fails `expected error.read_before_write, found void`.
- Ids exact: `real_pool_split` → `279, 2614, 10895, 11, 321, 3019, 25522, 1518` (102 s).
- Core golden logits unchanged: `ulp_error 0.07 (ceiling 16) | max_abs_err 1.347e-4 |
  fp32-relative 4.166e-4` — byte-identical to `bx-shard-alone-main-evidence.log`'s line.
- `real_quality` **did not run here**: in a worktree its reference rows are absent
  (`tools/ref-trace/traces/published/logits/quality/`), and it reports `2 passed … 0.00s`
  with one `SKIP:` line — the same silent-skip shape this issue is about, one level down.
  No engine code is in this diff (2 test files + 2 tools), so its inputs are unchanged.
