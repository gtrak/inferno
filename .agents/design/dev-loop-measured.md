# Dev-loop costs — measured, and one candidate rejected on measurement

Follows `dev-loop-costs.md` (2026-11-25, "no fixes applied"). This file records what was done about the two mechanical items and what was measured
doing it (I-088, lane BL, 2026-12-03).

## Implemented: the `support` shard was 93 % device-free work behind a GPU pin

`support` (240 s per cycle, pinned to `device 3`) is now `cpu` and `gpu-support`. Every `Shard` is given `CUDA_VISIBLE_DEVICES`, so the device-free
shard is **unable** to open a device rather than merely not trying.

| | before | after |
|---|---:|---:|
| warm cycle for sizing/carve/policy work | `support` ~**240 s** | **0.18 s** (`test-cpu`, three runs) |
| after one source edit | idem | **35 s** (compile 34 s + run 0.07 s) |
| device-free proof | — | `zig build test-cpu` with `CUDA_VISIBLE_DEVICES=""`: **95 passed, 2 skipped, 0 failed** |
| `tools/gate.sh --fast` | — | **1.45 s** warm, green ×4, tier printed |

It is a **partition, not a re-selection**: replaying Zig's substring rule over all 341 declared tests gives old `support` = 218 matched = 99 (cpu) +
119 (gpu-support). A `touch` does not recompile (Zig keys on content), which is why the warm number is 0.18 s.

`--fast` = fmt + build + no-checkpoint build + ABI diff + `test-cpu` + drift guard + invariants. The full gate remains the merge check, and the
gate now prints its slowest steps.

## Rejected on measurement: sharing one Zig cache across worktrees

The earlier doc's item 2 proposed a shared cache. **It cannot work**: Zig's cache key includes the **absolute module path**, so two worktrees never
hit each other's artifacts, whatever `--cache-dir` says.

1. The same file at `/tmp/za/root.zig` and `/tmp/zb/root.zig` against one shared cache: `o/` gained **two** hashes, each compiled separately.
2. A copy of the worktree at `/tmp/laneBL-wt2`, building `test-cpu` against the populated shared cache: **41.1 s** vs a cold **51.2 s** — noise.
3. The same tree's second run: `zig test … cached 32 ms`, i.e. the cache works *within* a tree and not across.

So a shared directory would be the sum of the trees plus lock contention and no reuse.

## Disk, measured (the real cost, and it is unbounded)

Five worktrees hold **84.1 GB** of zig-local caches and **27.1 GB** of cargo targets = **111.2 GB**. One worktree alone reached **46 GB**. Only
pruning fixes that, per worktree; sharing does not.

## Still open, found on the way

- **`gpu-support` is unrun** after the split; the full gate is the only thing that clears it (the lane accidentally ran the GPU shards once, from a
  mis-ordered `if` in its first `--fast` draft, and one failure there is unexplained).
- **`test-support` no longer exists** as a step name; nothing in the repo referenced it, but an out-of-tree script might.
- **The `cpu` shard is device-free but not toolchain-free**: it still runs `nvcc`, because `create_core_module` takes the cubin table.
- **30 declared tests are in no shard at all** (`bench.*`, `c_api.*`, `kernels.fp4_mma_probe.`, `model.selection_union.`) — pre-existing, and now
  visible because the mapping was scripted.
