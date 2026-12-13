#!/usr/bin/env bash
# The FAST, TARGETED gate for intermediate commits inside a lane.
#
# This is NOT `tier FULL` and never substitutes for it. It runs the device-free suite, the
# quad-rank group, the build and lint battery, and skips the expensive steps that dominate a full
# gate: the real-checkpoint GPU suite. Use it so a lane can bank progress every few minutes
# instead of every 500-680 seconds; run `tools/gate.sh` (through `tools/gpu-lock.sh`) before the
# lane's final commit and before any wall that is quoted.
#
# Usage:
#   tools/lane-gate.sh                 # fast battery
#   tools/lane-gate.sh --tests moe     # fast battery + `zig build test` filtered to moe
#   tools/lane-gate.sh --full          # exactly `tools/gate.sh` (tier FULL), no shortcuts
#
# `--tests` is broken and is left as it was found: it passes `-Dtest-filter`, which
# `core/build.zig` does not define, so the step dies with `error: invalid option: -Dtest-filter`.
# Until the orchestrator decides which way to fix it, the per-shard entry points a lane actually
# has are `zig build test-moe`, `test-attn-ew`, `test-gemm-gemv`, `test-cpu`, `test-gpu-support`
# and `test-multi-ranks`.
#
# **The quad-rank group is in here, and it was not until 2026-12-12.** `zig build test-cpu` is the
# device-free shard; its filter list in `core/build.zig` excludes `model.multi.` and
# `model.collective.` entirely, so every lane that ran this gate was blind to the only group that
# covers four-rank assembly, the pinned host arena and its fill pool. Two stale arena-size
# assertions and a deterministic deadlock in `model.multi.` lived behind that blind spot. It is
# seconds when healthy and it is not optional.
#
# **Every step is bounded.** A gate that can hang is a gate nobody runs: on 2026-12-12 a bare
# `zig build test` sat on that deadlocked test for 41 minutes. `timeout` alone is not enough here -
# the hung process was futex-blocked in a *grandchild* of `zig build` and **survived SIGTERM**
# (only SIGKILL took it down), so a plain `timeout` kills `zig build`, leaves the test binary
# holding 140 MiB on card 0, and returns a failure that hides a live process. `run_bounded` puts
# each step in its own session and kills the whole process group, escalating to SIGKILL.
#
# The quad-rank step opens all four cards. Do not run this gate while another lane is measuring:
# the same rule as `tools/gpu-lock.sh`, for the same reason.
#
# Exit status is the first failing step's status.
set -u -o pipefail

tests_filter=""
if [ "${1:-}" = "--full" ]; then
    exec tools/gate.sh
fi
if [ "${1:-}" = "--tests" ]; then
    tests_filter="${2:-}"
    [ -n "$tests_filter" ] || { echo "usage: lane-gate.sh --tests <filter>"; exit 2; }
fi

fail=0

# Runs one command with a hard wall-clock budget, in its own session, and kills the whole process
# group when the budget expires - TERM first, KILL ten seconds later. The watchdog runs in *this*
# script's process group, so it survives even when the bounded command's group ignores TERM. It
# exits within a second of a normal finish, and its own output is discarded so a killed step
# cannot leave a writer holding this script's stdout open.
run_bounded() {
    local budget="$1"; shift
    local child
    setsid "$@" &
    child=$!
    (
        local waited=0
        while [ "$waited" -lt "$budget" ] && kill -0 "$child" 2>/dev/null; do
            sleep 1
            waited=$((waited + 1))
        done
        kill -TERM -"$child" 2>/dev/null
        sleep 10
        kill -KILL -"$child" 2>/dev/null
    ) >/dev/null 2>&1 &
    local watchdog=$!
    wait "$child"
    local status=$?
    kill "$watchdog" 2>/dev/null
    wait "$watchdog" 2>/dev/null
    return "$status"
}

step() {
    local name="$1" budget="$2"; shift 2
    local started; started=$(date +%s%3N)
    printf '== %s (budget %ss)\n' "$name" "$budget"
    run_bounded "$budget" "$@"
    local status=$?
    local elapsed; elapsed=$(echo "($(date +%s%3N) - $started)/1000" | bc -l)
    if [ "$status" -eq 0 ]; then
        printf '   ok  %.1f s\n' "$elapsed"
    elif [ "$status" -ge 128 ]; then
        # 143 = TERM, 137 = KILL: the budget expired and the group was killed, so this is a hang
        # rather than a red step. Say which, because the fix is different.
        printf '   FAILED (killed after its budget)  %.1f s\n' "$elapsed"
        fail=1
    else
        printf '   FAILED  %.1f s\n' "$elapsed"
        fail=1
    fi
}

echo "LANE GATE (fast, targeted) — NOT tier FULL. Run tools/gate.sh before a quoted wall."
step "zig fmt --check"             120 zig fmt --check core/src core/build.zig
# The core's build.zig lives in `core/`, and `zig build` finds no build file from the repo
# root: every core step runs there, the same way `tools/gate.sh` runs them. (Found the first
# time this script was used: the two `zig build` steps were red with "no build.zig file
# found" while everything else was green, which is the shape of a step that never ran.)
# `bash -c` rather than a shell function, because `run_bounded` must `exec` something:
# `setsid zig_core ...` fails with "No such file or directory" for a function.
step "core builds (ReleaseSafe)"   1200 bash -c 'cd core && exec zig build -Doptimize=ReleaseSafe'
step "device-free core shard"      900 bash -c 'cd core && exec zig build test-cpu'
# The quad-rank group: `model.multi.` (pinned arena, fill pool, LRU) and `model.collective.`.
# Both open all four cards, which is exactly why no single-device shard and no device-free shard
# can ever see them. Measured wall on a warm cache: 52.7 s with guard bands on (the five
# single-device shards in front of it are cache hits by then), so 300 s is six times the healthy
# step and a hang fails here in five minutes instead of blocking the gate indefinitely.
step "quad-rank core group"        300 bash -c 'cd core && exec zig build test-multi-ranks'
# Broken, see the header: kept so the breakage stays visible rather than being silently deleted.
[ -n "$tests_filter" ] && step "core tests: $tests_filter" 900 bash -c "cd core && exec zig build test -Dtest-filter='$tests_filter'"
step "cargo fmt --check"           120 cargo fmt --all -- --check
step "cargo clippy -D warnings"    1200 cargo clippy --workspace --all-targets -- -D warnings
step "cargo build --release"       1200 cargo build --workspace --release

if [ "$fail" -ne 0 ]; then
    echo "LANE GATE: FAILED"
    exit 1
fi
echo "LANE GATE: passed (fast). A quoted wall still needs tools/gate.sh -> tier FULL."
