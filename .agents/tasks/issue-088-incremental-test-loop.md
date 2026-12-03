# I-088 — the test loop pays 4 minutes for work that needs no GPU; split it, share the caches

## Measured (today)
| cost | measurement |
|---|---|
| `support` shard | **~4 min per cycle**, pinned to `device 3`, **19 filter prefixes** |
| …of which device-free | `mem.`, `weights.`, `ref.`, `model.plan.`, `model.loaded.`, `model.state.`, `model.handles.`, `model.config_bridge.`, `model.snapshot.`, `model.runtime_check.`, `testing_alloc.` |
| …of which needs a GPU | `kernels.ple.`, `kernels.gdn.` |
| caches | `core/.zig-cache` **7.0 GB** in main, **46 GB** in one worktree; `target/` 6.5 GB and 4.7 GB — **all unshared** |
| already fast (do not touch) | `cargo test --release -p inferno-host --lib` warm **1.08 s**; `zig build` warm **0.09 s** |

So the exact-sizing / carve / policy / plan work — the majority of recent lanes — pays a GPU-pinned 19-family shard every iteration, and every worktree re-pays its own
cold builds.

## Scope
1. **Split the `support` shard into `cpu` and `gpu-support`** in `core/build.zig`: the device-free families above form a shard that runs **without a device pin**; the two
   `kernels.` families stay with a device. Prove the split: the `cpu` shard runs to completion with `CUDA_VISIBLE_DEVICES=""` (or equivalent) and is **measurably**
   faster — report warm wall before/after for a device-free change.
2. **Share the caches across worktrees**: one Zig cache directory and one `CARGO_TARGET_DIR` for the whole repo (document the environment or the build setting). Report
   the disk reclaimed and the cold-build time before/after.
3. **A `--fast` gate tier** in `tools/gate.sh`: fmt + compile + the ABI diff + the `cpu` shard, with a stated time budget; the full gate stays the merge check. A lane must
   never be able to *believe* it ran the full gate — print which tier ran.
4. **Per-step timing in the gate output** (the build summary already has it; surface the top steps in the tail).

## Acceptance
1. Warm wall for the `cpu` shard vs today's `support` shard, and the exact filter sets.
2. Cold-build time and disk before/after the cache sharing, with the mechanism named.
3. `gate.sh --fast` and the full `gate.sh` both green; the fast tier's coverage stated precisely (which families it does **not** run).
4. **No test is dropped.** Every family in today's `support` shard must appear in exactly one new shard — show the mapping.
5. This lane is **CPU-only**: do not run the GPU shards, the full gate, or any `perfbench` run; another lane owns the GPUs. Use `--summary all` timings and the CPU shard.

## Do not
Do not narrow filters to make the suite faster — Zig filters are compile-time, so that trades runtime for recompilation. Do not drop or skip a test. Do not change
test semantics.
