# PLAN — the massive cleanup (queued after the 12-21/22 optimization wave)

Operator (12-22): "queue up a massive cleanup after the rest of the optimization work."
This plan is the cleanup queue. It starts when the optimization lanes of the night are merged
(W20-DRAFTER gates, W20-HC8FIX, W20-SAMP, W20-MMATILE, W20-LONGCTX, the vision splice) — do NOT
refactor `exec.zig` / `loaded.zig` / kernels while those lanes are open: they merge into the same
files.

Ground rules for every item:
- **One bit-identical step per commit.** No refactor mixed with an arithmetic/kernel change.
- Gate per commit: build + `zig build test-cpu`, host lib, the touched shard (`test-gemm-gemv`,
  `test-gpu-support`, server tests), **digest `dc85c99fe0092e4d` ×2** (hc8 default is OFF today; if a
  flip lands first the default digest is recorded in the ledger), 64-step ids identical where the
  decode path is touched.
- Nothing deleted that carries an unmerged note/evidence without recovering the note first.
- Branch/worktree deletion only after the operator confirms.

## P0 — inventory (read-only, CPU-only; can start now, no GPU lock)

Deliverable `.agents/tasks/CLEANUP-INVENTORY-2026-12-22.md`:
1. **Env-switch inventory**: every `INFERNO_*` name in `core/src`, `host/src`, `server/src`
   (≈98 distinct) vs `host/src/config.rs` FOREIGN_VARIABLES (71 entries, 38 duplicating generated
   CORE_VARIABLES) vs the generated C ABI table. Classify each: *shipped knob* (documented default,
   keep) / *arm probe* (default OFF, measured null or rejected — delete or keep-as-documented) /
   *dead* (no reader, or reader matches nothing). List the 38 duplicates.
2. **Dead code**: Zig decls referenced only from tests or nowhere (`core/src/ref/` is the oracle —
   keep, but move it out of the shipped tree in P2); unused Rust items / `#[allow(dead_code)]`;
   unused `.cu` kernels / entry points (e.g. from rejected arms like `INFERNO_QSA_ATTN_ROWS`,
   `INFERNO_ATTN_DECODE_SPLIT`, `INFERNO_KV_FP16` — decide: knob vs delete); orphan scripts in
   `tools/`; stale probe modules.
3. **Hotspot seam map**: `exec.zig` (17,774 lines), `loaded.zig` (17,143), `gemv.zig` (14,717),
   `moe.zig` (11,631), `attention.zig` (7,739), `elementwise.zig` (7,419), `multi.zig` (7,361) —
   list responsibility blocks by line range and the natural seams (plan / forward / draft / route /
   state / checkpoint / measure).
4. **Oracle/probe surface**: BACKLOG #11 — the `measure` harness (~2,445 lines in `loaded.Model`)
   + 16 of 26 C ABI probe exports inside the production type; `core/src/ref/` (8,150 lines).
5. **Branches/worktrees**: 103 branches / 38 worktrees — list lane branches whose notes/evidence are
   not on trunk (recover those notes), branches already merged (delete candidates), `origin`
   divergence.
6. **Docs drift**: `NIGHT-LEDGER.md` (12-11 ledger) vs `NIGHT-LEDGER-2026-12-17.md` (current);
   `BACKLOG.md` body (12-14 snapshot); README of root/server; env table vs code.
7. Rank everything by risk/effort and propose the P1/P2 commit list.

## P1 — low-risk, bit-identical deletions/dedupes

- Delete dead env switches and their dead code paths; collapse the 38 FOREIGN/CORE duplicates to one
  source of truth (generated registry).
- Rejected-arm probes: delete or document (agreed case by case in the inventory).
- `core/src/ref/` → a tests-only location; the oracle/probe harness out of `loaded.Model`
  (BACKLOG #11) — the first real structural step.
- Docs: ledger naming/link, BACKLOG body refresh, README/config docs consistent with defaults.

## P2 — structural refactors (bit-identical; the big ones)

1. **Oracle/measure extraction** (`loaded.Model` → separate module; C ABI probe exports behind a
   probe-only build or module). Safety win: the test rig stops living in the production type.
2. **Split `exec.zig` / `loaded.zig`** along the seam map (plan / forward / draft / route / state /
   checkpoint), keeping names re-exported so the diff is mechanical.
3. **Model adapter seam** — the modularity item that decides model #2: a structural model
   descriptor, a generic layer walk driven by it, per-kind kernel dispatch; Flash-Next becomes the
   first descriptor. (Days, not hours; gates as above. Do after 1–2 so the tree is smaller.)
4. **Kernel launcher hygiene**: one registration path for kernel entry points where duplicated;
   the `gemv.zig`/`moe.zig` launcher boilerplate is the largest block.

## P3 — repo housekeeping (operator-confirmed deletions)

- Recover every stranded note from unmerged branches to trunk `.agents/tasks/`; then delete merged
  and dead branches; prune stale worktrees (`.agents/worktrees/slot-*` are the live slots).
- Archive old ledger entries if the file is unwieldy (optional).

## Order

```
optimization wave merges  →  P0 inventory (now, read-only)  →  P1 deletions  →  P2.1 oracle  →
P2.2 split  →  P2.3 adapter seam  →  P3 repo
```

Re-grade at the start: any P1/P2 step that cannot be shown bit-identical (digest + tests) is split
or deferred.
