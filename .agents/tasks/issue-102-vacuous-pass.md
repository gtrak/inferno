# I-102 — a test that reports "2 passed … 0.00s" with its inputs absent is not a test

## The finding (lane BY, stage 70)
`real_quality` in a worktree without `traces/…/logits/quality/` prints **`2 passed … 0.00s`**. Zero seconds means it compared nothing: the reference rows are
absent and the test passes vacuously. That is the **same shape** as the blind spot I-101 just closed one level up (a gate green over a skipped real suite), and the
same principle this project keeps rediscovering: a guard whose absence is undetectable is not a guard.

## Second item, found while verifying I-101
Exporting any `INFERNO_*` variable in the shell **breaks three `config::tests`** (`a_file_value_wins_over_the_default`,
`a_command_line_value_wins_over_the_file`, `a_command_line_log_level_keeps_the_file_format`): the figment env layer merges every `INFERNO_*` var and the test
fixture uses `deny_unknown_fields`, so `INFERNO_MODEL_DIR=<path>` is a parse error. Reproduced deterministically with and without the var.
- The documented invocation needs **no** ambient env (the gate discovers the checkpoint at the box default), so this is not a product defect — but it is a trap:
  an operator following the obvious pattern `INFERNO_MODEL_DIR=... bash tools/gate.sh` gets a red gate from three unrelated tests, and the tempting fix is to
  unset the variable, which is how checkpoint coverage gets lost again.

## Scope
1. **Make a vacuous pass fail.** `real_quality` must fail (not pass) when its reference rows are absent, and when it runs it must report **how many rows it
   compared** and take non-zero time. Same treatment for any other real test that can pass with no inputs.
2. **Make the config tests env-honest**: the fixture declares every `INFERNO_*` field the real `Config` declares (or filters the env layer to declared fields), so
   an operator's env cannot turn a gate red for an unrelated reason. Add a test that exports a realistic `INFERNO_*` set and asserts the config tests still pass.
3. **Say what the gate does when the reference rows are absent** — skip loudly with a reason, or fail. Never a silent pass.

## Acceptance
- `real_quality` with the rows removed: **fails** (with a test that proves it), and when present reports row count + elapsed > 0.
- The three config tests pass with `INFERNO_MODEL_DIR`, `INFERNO_SHARD_LOAD`, `INFERNO_DENSE_FP8` and `INFERNO_KERNEL_AUDIT*` all exported.
- `bash tools/gate.sh` remains green on a clean env (484 s today, `tier FULL`), and is also green with a realistic ambient env.
- Ids unchanged; nothing weakened or renamed to make it pass.
