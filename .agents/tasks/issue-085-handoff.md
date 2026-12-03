# I-085 handoff — state of the previous lane (which derailed, not failed)

The previous lane wrote a substantial probe and then derailed: it tried `cd "C:/Users/g.lafon/source/Workspace/Second cerveau"`, created a stray file
`Secondcerveau` (I removed it), and ended with a malformed tool call and no report.

## What exists in the tree (uncommitted, compiles clean with `zig build -Doptimize=ReleaseSafe`)
`core/src/model/loaded.zig` +132 lines:
- `pinnedCheckpointConfig()` — the shipped checkpoint's geometry pinned field by field from its own `config.json` (`text_config`), so a sweep runs
  without the 132 GB checkpoint on disk. It **prefers** `config_bridge.loadReal` when the checkpoint is present, and prints which it used.
- `test "I-085 probe: formula against the carve, every context"` — builds a `State` over a real CUDA context/stream and loops
  `{1_024, 2_048, 4_096, 8_192, 16_384, 32_768, 65_536, 131_072, 262_144}`, comparing the carve's allocations against the plan's formula.
  It returns `error.SkipZigTest` when no device is present.

**It has never been run**, and it is marked "temporary". The **fix does not exist yet.**

## What the next lane must do
1. **Run the probe and paste the failure** — it must fail at 32,768 with the same arithmetic the real load reports
   (`state: 33554432 B asked at 1882132480 of 1900720128 B reserved`, short by **14,966,784 B**). If it does not, the probe is not measuring what the
   load does; fix the probe first, because finding a term from a probe that disagrees with the load is fitting a number, not deriving one.
2. **Derive the missing term from the code** (~456 B/token, or one 14.27 MiB buffer, or a rounding term) and state it in a comment.
3. **Fix the grid so the sweep passes at every context**, then promote the probe from "temporary" to a permanent test (it is the deliverable: nine
   contexts, not the two endpoints I-084 validated).
4. **`cuMemFreeHost: driver_invalid_value`**: symptom of the overrun or an independent defect? Verdict with evidence.
5. **A 32,768 load that completes and runs a forward**: ids exact (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`), prefill cold **3,617**.
6. **262,144 still refuses with `vram_below_resident_set`** — capacity, not arithmetic, ~1.03 GB short, and that is I-042's layer-sharded KV. Report the
   shortfall as a number; **never shrink a reservation to make an allocation fit**.
7. Both gates, foreground, quiet box.

## Cleanup already done by the orchestrator
Stray `Secondcerveau` file removed. Nothing else touched. The tree compiles.
