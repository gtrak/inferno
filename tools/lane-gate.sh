#!/usr/bin/env bash
# The FAST, TARGETED gate for intermediate commits inside a lane.
#
# This is NOT `tier FULL` and never substitutes for it. It runs the device-free suites plus the build
# and lint battery, and skips the two expensive steps that dominate a full gate: the 260 s core
# `zig build test` and the real-checkpoint GPU suite. Use it so a lane can bank progress every few
# minutes instead of every 500-680 seconds; run `tools/gate.sh` (through `tools/gpu-lock.sh`) before
# the lane's final commit and before any wall that is quoted.
#
# Usage:
#   tools/lane-gate.sh                 # fast battery
#   tools/lane-gate.sh --tests moe     # fast battery + `zig build test` filtered to moe
#   tools/lane-gate.sh --full          # exactly `tools/gate.sh` (tier FULL), no shortcuts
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
step() {
    local name="$1"; shift
    local started; started=$(date +%s%3N)
    printf '== %s\n' "$name"
    if "$@"; then
        printf '   ok  %.1f s\n' "$(echo "($(date +%s%3N) - $started)/1000" | bc -l)"
    else
        printf '   FAILED  %.1f s\n' "$(echo "($(date +%s%3N) - $started)/1000" | bc -l)"
        fail=1
    fi
}

echo "LANE GATE (fast, targeted) — NOT tier FULL. Run tools/gate.sh before a quoted wall."
step "zig fmt --check"                   zig fmt --check core/src core/build.zig
# The core's build.zig lives in `core/`, and `zig build` finds no build file from the repo
# root: every core step runs there, the same way `tools/gate.sh` runs them. (Found the first
# time this script was used: the two `zig build` steps were red with "no build.zig file
# found" while everything else was green, which is the shape of a step that never ran.)
zig_core() { ( cd core && "$@" ); }
step "core builds (ReleaseSafe)"         zig_core zig build -Doptimize=ReleaseSafe
step "device-free core shard"            zig_core zig build test-cpu
[ -n "$tests_filter" ] && step "core tests: $tests_filter" zig_core zig build test -Dtest-filter="$tests_filter"
step "cargo fmt --check"                 cargo fmt --all -- --check
step "cargo clippy -D warnings"          cargo clippy --workspace --all-targets -- -D warnings
step "cargo build --release"             cargo build --workspace --release

if [ "$fail" -ne 0 ]; then
    echo "LANE GATE: FAILED"
    exit 1
fi
echo "LANE GATE: passed (fast). A quoted wall still needs tools/gate.sh -> tier FULL."
