# Gate discipline — mechanical rules, learned the hard way

## Before ANY `tools/gate.sh`
```bash
nvidia-smi --query-gpu=memory.used --format=csv,noheader
# every card must read ~2 MiB. If ANY card shows more, a lane holds it — WAIT.
```
**Three times tonight I ran a gate beside a lane and read the resulting failure as a code defect:**
1. **I-079** (older): gate beside a measurement → 10 `driver_out_of_memory` failures → **a false revert**.
2. **Stage 98**: DD's `real_quality` held 15,888 MiB on GPU 0 → `vram_below_resident_set` → I accused DC's kernel of breaking the BF16 arm. It was a correct resource refusal.
3. **Stage 100**: DF's `perfbench` held 15,886 MiB → five `kernels.moe.*` oracle tests failed → I nearly read it as the `INFERNO_DENSE_HMMA` flip breaking the MoE block.

**Printing the number is not checking it.** The check is *acting* on it.

## Before any measurement: no pollers, no leftovers
Three `nvidia-smi --query-gpu=utilization.gpu -lms 250` loops were found running for **three days** out of a stale worktree on 2026-12-05. A 250 Hz GPU poll is
background load on the very device being timed, and it silently weakens any "quiet box" claim.
```bash
ps -eo pid,etime,args | grep -E "nvidia-smi.*-lms|perfbench|zig build" | grep -v grep
```
Anything older than the current session is a leftover: kill it by PID (never `pkill -f`).

## Before blaming a red test
1. **Read which assertion fired**, not which test failed. `load_conformance` red is not proof that the extents disagree; `real_layers` red is not proof of a regression (stage 99: both were `assert` panics with no Zig symbols, and one was the pre-existing intermittent, 5/5 green standalone).
2. **Rerun once** to separate a flake from a defect — `I-041` aborts ~1 run in 3.
3. **Check reachability** before blaming a patch: stage 98's "BF16-arm regression" was a kernel that is *unreachable* on that arm by construction (`launchFp8F32x` sits inside the `.fp8` branch).
4. **A partial gate is not a gate** — `--core-only` / `--rust-only` / `--fast` all skip the real-checkpoint suite, which is where two of tonight's defects lived.

## The full gate is the merge proof
`bash tools/gate.sh` with no flags, checkpoint discoverable, quiet box → must print `gate passed (tier FULL)`. Anything else is a candidate, not a result.

## A patch that adds a field to a struct with `undefined` initialisation needs a gate, not a review
`ExpertTier` is built as `var tier = undefined` plus field-by-field assignment in **both** constructors, so a struct's field defaults never apply. A commit that added
`transport` and `fetch_kernels` (`cea7dae`, lane DO's kernel-transport patch) therefore left both uninitialised; `deinit` read the `?Kernels` tag as `Some` and called
`cuModuleUnload(0xaaaaaaaaaaaaaaaa)`. It did not crash where the bug was — it crashed **after 18 completed forwards, in teardown, before the report**, which is why the wall
instrument looked like it worked and silently produced nothing.

**I committed that patch without a `tier FULL` gate** — the exact rule this document exists to enforce. The gate would not have caught it either unless something ran a full
forward and deinitialised: **so the rule is two-part: a gate for anything that changes a struct's fields or its teardown, and a run that exercises construction → forward →
deinit before any patch is trusted.**
