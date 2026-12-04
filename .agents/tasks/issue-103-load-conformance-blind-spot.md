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

## DETERMINATION (stage 71, lane BZ) — the hypothesis below was WRONG, and the real cause is better news
**The Rust parse is right.** Its own check passes: `payload == totals.tensor_bytes` = **132,639,846,394 B** — Σ`byte_len` over the 11 headers against the manifest's
own tensor total. What fails is a **recorded device constant**:

| | value | when written |
|---|---:|---|
| `CHECKPOINT_ON_DEVICE` (the test's constant) | **23,808,182,016** | `e4531f3`, I-017c stage I — **before I-089 made dense E4M3 the default** |
| `device_bytes_checkpoint` (live) | **21,168,331,008** | today |
| gap | **2,639,851,008** | **exactly `convertedBytesFreed()` per rank** |

The plan test on the same manifest prints `32,592,875,520 B copied into 22,033,471,488 B of arena (1,204 converted extents)`, i.e. per rank **8,148,218,880 source
→ 5,508,367,872 slots, freed 2,639,851,008**. And `shard.zig` *deliberately* accumulates `itemDeviceBytes(...)` (slot bytes) and subtracts `convertedBytesFreed()`
— the field is resident-sized by design now.

The second failure is the same shape one level down: `REPLICA_DENSE_EXTRA` is **1,802,895,360** = 0.75 × (`lm_head` 1,271,398,400 + 36 × `out_proj` 31,457,280) in
**BF16**; the live replica delta is **902,469,120**, the converted half.

So it is **stale test constants from before I-089**, not a load-path defect. Fix: **derive both from `totals` + `convertedBytesFreed()`** instead of hardcoding, then
register the file in the gate (it needs the `shard_load_enabled` marker that `discover()` requires — it names only `INFERNO_MODEL_DIR` today, which is why nothing
ever ran it).

**The pattern worth sweeping for:** two of the three blind spots found tonight (I-101's plan arithmetic, I-103's constants) are **tests that hard-coded BF16-era byte
totals and went stale the moment I-089 flipped the dense default** — and both were invisible because no gate step ran them.

## The prime hypothesis (refuted by the above, kept for the record)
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

## SCOPE NOW (after the determination) — small, ~45 min
1. **Derive, don't hardcode**: replace `CHECKPOINT_ON_DEVICE = 23,808,182,016` and `REPLICA_DENSE_EXTRA = 1,802,895,360` with values computed from the live manifest
   — `totals.tensor_bytes` minus `convertedBytesFreed()` per rank, and the converted replica delta — so the constants cannot go stale again. Keep a test that would
   fail if the derivation silently degrades to a hard-coded literal.
2. **Register the file**: it names `INFERNO_MODEL_DIR` but not `shard_load_enabled`, and `real_checkpoint_gate.py::discover()` requires both tokens, so no gate step
   has ever run it. Add the marker and the table entry; the negative control is that the gate goes **red** if the derivation is reverted to the old constant.
3. **Sweep for the pattern**, because two of tonight's three blind spots were the same shape — tests hard-coding **BF16-era byte totals** that went stale when
   `I-089` flipped dense E4M3 to default. Grep every test for byte literals in the 1e9–1e11 range and for `141,769,216`-class per-layer constants, and say for each
   whether it is (a) derived, (b) BF16-era and stale, or (c) a genuine invariant that must match the checkpoint byte for byte. Fix the (b)s; leave the (c)s alone
   with the reason recorded.
4. Ids unchanged; clean-env and ambient-env gates green.
