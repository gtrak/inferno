# I-103 — `load_conformance` disagrees with the Zig walk on 11–16 % of bytes, and no gate step runs it

## The numbers (pristine `main`, `INFERNO_MODEL_DIR` exported, FP8 on **or** off — the variable alone triggers it)
| test | Rust parse | Zig walk |
|---|---:|---:|
| `the_rust_parse_agrees_with_the_zig_walk_on_every_extent` | 23,808,182,016 B | 21,168,331,008 B |
| `the_replica_plan_holds_the_dense_tensors_whole` | 25,611,077,376 B | 22,070,800,128 B |

Both fail on main, so no lane caused them.

## Why nobody knew
`host/tests/load_conformance.rs` is checkpoint-gated but names only `INFERNO_MODEL_DIR`, **not `shard_load_enabled`** — so `tools/real_checkpoint_gate.py`'s
discovery does not see it and **no gate step runs it**. Same blind-spot class as I-101 (a red plan test) and I-102 (a vacuous pass), one step over.

## The prime hypothesis
The gap is the same order as the dense E4M3 conversion saving, which points at the **I-101 bug class one layer over**: a *source* length (`byte_len`, the BF16
tensor) used to ask where a *packed* extent ends (`slot_bytes`). If so it is a **real product bug in the Rust ownership layer**, not a stale test — the Rust load
pipeline is the side that decides capacity, so an over-count invites spurious refusals and an under-count invites an OOM.

## Scope
1. **Decide which side is right**, with a third source: Σ`byte_len` vs Σ`slot_bytes` over the dense tensors of the same manifest. Whichever the correct count matches,
   the other side is the defect.
2. Fix the wrong side. If the Rust parse is sizing from sources, that is the boundary layer's conversion arithmetic, and it must agree with the Zig walk **by
   construction** where it can (one spelling), not by a test.
3. **Then make it discoverable**: add `shard_load_enabled` (or the equivalent marker) so `real_checkpoint_gate.py` sees the file, and add it to the named tables. A
   checkpoint-gated test that no gate runs is not coverage.
4. State whether anything in the shipped load path can be wrong today as a result (capacity decisions, provenance hash, arena sizing), or whether the disagreement is
   confined to the test's arithmetic.

## Acceptance
- The correct side named with the third-source arithmetic.
- The wrong side fixed, with the disagreement impossible by construction where possible.
- `load_conformance` visible to `real_checkpoint_gate.py` and run by `tools/gate.sh`.
- Full gate green on a **clean env** and on a **realistic ambient env** (the ambient one is where it is red today).
- Ids unchanged.
