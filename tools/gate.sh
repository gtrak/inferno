#!/usr/bin/env bash
# Gate for the inferno repository.
#
# Formats, builds and tests the Zig core (including the nvcc cubin step), the
# Rust server, and finally asserts that the probe sees this machine's four GPUs.
# Idempotent: safe to run repeatedly from any directory.
set -euo pipefail

# A gate is a measurement: five `kernels.moe.*` oracle tests failed beside a
# co-tenant in stage 100 and read as the dense-HMMA flip breaking MoE. Refuse
# before spending anything rather than after producing an unattributable red.
if [ "${INFERNO_GPU_LOCKED:-0}" != "1" ]; then
  echo "gate: no lock held — run this as: tools/gpu-lock.sh bash tools/gate.sh" >&2
  exit 67
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

# Where cargo puts the binaries this gate executes. It is the workspace default
# unless a caller has redirected it; honour the redirect rather than assume
# ./target (a shared or off-disk target directory is a legitimate setup).
target_dir="${CARGO_TARGET_DIR:-$repo_root/target}"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.2}"
export PATH="$CUDA_HOME/bin:$PATH"

# Guard bands are on for the core test step (I-033). A guard that runs only
# when someone remembers an environment variable is decoration: the canary
# bands and the context-scoped epoch registry must be exercised by every gate
# run. Measured on 4x5060Ti: `zig build test` is ~196 s with bands on against
# ~106 s with them off (1.85x, +90 s), which is the price of actually running
# them.
#
# The setting is captured and then removed from the environment: the Rust
# server treats every INFERNO_* variable as configuration and refuses an
# unknown key, so it must not reach the cargo steps.
guard_bands="${INFERNO_GUARD_BANDS:-1}"
unset INFERNO_GUARD_BANDS

# This machine has four RTX 5060 Ti cards; a different count is a failure.
expected_devices=4

# A cold gate is ~400 s and a lane harness that watches tool calls flags any call
# over ~240 s, which turned every lane's final verification into an interruption.
# Two halves let a caller run each side under that threshold and get feedback
# twice as early (user-facing reason: lane throughput, not tidiness).
run_core=1
run_rust=1
fast=0
for argument in "$@"; do
    case "$argument" in
        --core-only) run_rust=0 ;;
        --rust-only) run_core=0 ;;
        --fast) fast=1 ;;
        -h|--help)
            echo "usage: tools/gate.sh [--fast | --core-only | --rust-only]"
            echo "  --fast  fmt + core compile + ABI diff + the device-free test shard."
            echo "          A fast tier, NOT the merge check: it runs no Rust step and no GPU"
            echo "          shard. The bare invocation is the full gate."
            exit 0
            ;;
        *)
            echo "gate: unknown argument: $argument" >&2
            exit 2
            ;;
    esac
done
if [ "$run_core" -eq 0 ] && [ "$run_rust" -eq 0 ]; then
    echo "gate: --core-only and --rust-only are mutually exclusive" >&2
    exit 2
fi
if [ "$fast" -eq 1 ] && { [ "$run_core" -eq 0 ] || [ "$run_rust" -eq 0 ]; }; then
    echo "gate: --fast covers both sides, so it takes neither --core-only nor --rust-only" >&2
    exit 2
fi

# ---- Per-step wall clock, in the tail (I-088) ----------------------------------
# `zig build --summary all` already times every build step, but it prints them
# in dependency order and buries them mid-output. The tail lists the expensive
# steps in order, so a lane can see what its cycle actually cost.
step_names=()
step_ms=()
step_started_ms=0

# Monotonic (CLOCK_BOOTTIME) and fork-free: wall-clock deltas are not usable
# here — this box's realtime clock stepped backwards twice in 200 reads.
now_ms() {
    local uptime
    read -r uptime _ < /proc/uptime
    # "12345.67" — seconds and hundredths, always two decimal places — so the
    # digits concatenated are centiseconds and a step to milliseconds is x10.
    printf '%s' $(( 10#${uptime/./} * 10 ))
}

step() {
    local started
    started="$(now_ms)"
    if [ "$step_started_ms" -ne 0 ]; then
        # Close the previous step: the cost between its banner and this one.
        step_ms[$(( ${#step_ms[@]} - 1 ))]=$(( started - step_started_ms ))
    fi
    step_started_ms="$started"
    step_names+=("$1")
    step_ms+=(0)
    echo "== $1"
}

report_timings() {
    if [ "${#step_names[@]}" -eq 0 ]; then
        return 0
    fi
    if [ "$step_started_ms" -ne 0 ]; then
        step_ms[$(( ${#step_ms[@]} - 1 ))]=$(( $(now_ms) - step_started_ms ))
        step_started_ms=0
    fi
    local total index
    total=0
    for index in "${!step_ms[@]}"; do
        total=$(( total + step_ms[index] ))
    done
    echo "== slowest steps"
    for index in "${!step_ms[@]}"; do
        printf '%.3f %s\n' "$(echo "${step_ms[index]}" | awk '{print $1/1000}')" "${step_names[index]}"
    done | sort -rn | head -8 | while read -r seconds name; do
        printf '  %7s s  %s\n' "$seconds" "$name"
    done
    printf '  %7s s  %s\n' "$(echo "$total" | awk '{print $1/1000}')" "sum of every step"
}

trap report_timings EXIT

if [ "$run_core" -eq 1 ]; then
step "zig fmt --check core/src core/build.zig"
zig fmt --check core/src core/build.zig

step "zig build -Doptimize=ReleaseSafe (core, compiles kernels with nvcc)"
(cd core && zig build -Doptimize=ReleaseSafe)

# The 132 GB checkpoint is not a build input. A bare `zig build` must succeed on
# a machine that has no weights at all, so run it again with the model directory
# pointed at a path that does not exist: a build that still read the checkpoint
# (the manifest step used to hang off the install step) fails here.
step "zig build -Doptimize=ReleaseSafe with no checkpoint on disk"
absent_checkpoint="$repo_root/core/.absent-checkpoint"
if [ -e "$absent_checkpoint" ]; then
    echo "$absent_checkpoint exists; it must not" >&2
    exit 1
fi
(cd core && INFERNO_MODEL_DIR="$absent_checkpoint" zig build -Doptimize=ReleaseSafe)

# The ABI artifacts are generated from the types themselves (I-079 part 2), so a
# record or an export that changed without its artifact changing is drift. This
# step regenerates every artifact in memory and diffs it against the checked-in
# bytes: a stale artifact is red here, and `zig build abi -Dabi-write=true` is
# how it gets accepted (one command, plus a diff a reviewer can read).
step "zig build abi (ABI artifacts regenerate to the checked-in bytes, I-079 part 2)"
(cd core && zig build abi)

if [ "$fast" -eq 1 ]; then
# I-088 fast tier: the device-free shard only. `zig build test` below runs every
# shard, including the GPU ones, so it is deliberately not part of this tier.
step "zig build test-cpu (device-free shard, INFERNO_GUARD_BANDS=$guard_bands)"
(cd core && INFERNO_GUARD_BANDS="$guard_bands" zig build test-cpu)
else
step "zig build test (core, INFERNO_GUARD_BANDS=$guard_bands)"
(cd core && INFERNO_GUARD_BANDS="$guard_bands" zig build test)
fi

else
    echo "== skipped: core steps (--rust-only)"
fi

if [ "$run_rust" -eq 1 ] && [ "$fast" -eq 0 ]; then
step "cargo fmt --all -- --check"
cargo fmt --all -- --check

step "cargo build --workspace --release"
cargo build --workspace --release

step "cargo clippy --workspace --all-targets -- -D warnings"
cargo clippy --workspace --all-targets -- -D warnings

# Tests run in RELEASE for this project (user, 2026-11-25). Heavy tests are
# heavy; debuginfo was the dominant cost (108 MB binaries, ~54 s per target,
# ~4-8 min per workspace run) and bought nothing these tests need. The Zig core
# is built ReleaseSafe by build.rs in either case, so the engine keeps its
# guards and bounds in this profile; only the Rust host/server side is
# optimised. Use the debug profile when a specific investigation wants it.
step "cargo test --workspace --release"
cargo test --workspace --release

# The real-checkpoint tests are behind `INFERNO_SHARD_LOAD=1` and
# `INFERNO_MODEL_DIR`, so the workspace run and the core shards above skip them
# silently - which is how `real_layers` failed its routed-expert assertion on
# main for a day while this gate stayed green (I-066), and how the core's
# `weights.load_api` plan test stayed red from the dense-FP8 default (I-089)
# until something finally ran it with a checkpoint on disk (I-101). This step
# runs the host file that measures the loaded layer against the oracle, runs
# every core shard that holds a checkpoint-gated test, names every gated file it
# does not run, and fails if a gated test skips or refuses. With no checkpoint on
# disk it prints a single named SKIP line rather than passing quietly.
step "real checkpoint suite (core shards + host/tests/real_*.rs, I-066/I-101)"
python3 tools/real_checkpoint_gate.py

step "$target_dir/release/inferno-server --probe (expect $expected_devices devices)"
probe_output="$("$target_dir/release/inferno-server" --probe)"
echo "$probe_output"
probe_check='
import json
import sys

document = json.load(sys.stdin)
assert "devices" in document, "probe document has no devices"
devices = document["devices"]
expected = int(sys.argv[1])
assert len(devices) == expected, "expected %d devices, got %d" % (
    expected,
    len(devices),
)
for index, device in enumerate(devices):
    assert device["idx"] == index, "device %d reports idx %d" % (index, device["idx"])
    assert device["vram_bytes"] > 0, "device %d reports no VRAM" % index
print(
    "probe ok: %d devices, driver %s, cuda %d"
    % (len(devices), document["driver"], document["cuda"])
)
'
printf '%s' "$probe_output" | python3 -c "$probe_check" "$expected_devices"
elif [ "$fast" -eq 1 ]; then
    echo "== skipped: rust steps (--fast)"
    echo "   note: --fast builds, lints and tests no Rust and does not probe the server"
else
    echo "== skipped: rust steps (--core-only)"
    echo "   note: --core-only does not build or probe the server, and does not run the"
    echo "   real-checkpoint suite from either side (core shards included) — that step needs the host"
fi

step "quant fixtures are regenerable (drift guard)"
if [ ! -f tools/ref-trace/quant_oracle.py ]; then
    echo "SKIP quant fixture drift guard: tools/ref-trace/quant_oracle.py not present"
elif [ ! -x tools/ref-trace/.venv/bin/python ]; then
    echo "SKIP quant fixture drift guard: no venv (run tools/ref-trace/run.sh)"
else
    # quant_oracle.py takes no arguments and writes tests/golden/quant in place, so
    # copy the committed bytes aside, regenerate, compare, and ALWAYS restore. The
    # trap matters: without it an interrupt or a failed cmp after the rewrite would
    # leave regenerated fixtures in the tree, and a later run would then "pass"
    # against bytes nobody reviewed.
    drift_dir="$(mktemp -d)"
    restore_fixtures() {
        cp "$drift_dir"/*.safetensors tests/golden/quant/ 2>/dev/null || true
        rm -rf "$drift_dir"
    }
    trap 'restore_fixtures; report_timings' EXIT INT TERM
    cp tests/golden/quant/*.safetensors "$drift_dir/"
    drift_status=0
    if ! ( cd tools/ref-trace && ./.venv/bin/python quant_oracle.py >/dev/null ); then
        echo "FAIL could not regenerate quant fixtures"
        drift_status=1
    fi
    if [ "$drift_status" -eq 0 ]; then
        for fixture in nvfp4_case fp8_blockwise_case; do
            if ! cmp -s "$drift_dir/$fixture.safetensors" \
                "tests/golden/quant/$fixture.safetensors"; then
                echo "FAIL tests/golden/quant/$fixture.safetensors is not reproducible from quant_oracle.py"
                drift_status=1
            fi
        done
    fi
    restore_fixtures
    trap - EXIT INT TERM
    trap report_timings EXIT
    if [ "$drift_status" -ne 0 ]; then
        exit 1
    fi
    echo "quant fixtures reproduce byte-for-byte"
fi

step "structural invariants (dep-free core, contained unsafe mass)"
python3 tools/invariants.py

# The tier is stated here, last, and with what it did not cover: a lane must not
# be able to read a green tail and believe it ran the merge check.
if [ "$fast" -eq 1 ]; then
    fast_wall=$(( $(now_ms) - step_started_ms ))
    for index in "${!step_ms[@]}"; do
        fast_wall=$(( fast_wall + step_ms[index] ))
    done
    echo "== tier: FAST — fmt, core compile, ABI diff and the device-free core shard only"
    echo "   NOT the merge check. Not run here: cargo fmt/build/clippy/test, the real-checkpoint"
    echo "   suite (core shards and host files alike, I-101), the server probe, and every GPU shard —"
    echo "   kernels.*, hw.*, model.{tiny_check,"
    echo "   exec,glue,load,loaded,handles,runtime_check,state,snapshot}, weights.{shard,"
    echo "   load_api}, mem.module_reserve. The drift guard and tools/invariants.py did run."
    echo "   The merge check is the bare invocation: tools/gate.sh"
    fast_budget=60
    if [ "$fast_wall" -gt $(( fast_budget * 1000 )) ]; then
        echo "   budget: ${fast_budget} s; this run took $(( fast_wall / 1000 )) s. Over budget means a"
        echo "   recompiled core binary or a cold cache, not a failure."
    else
        echo "   budget: ${fast_budget} s; this run took $(( fast_wall / 1000 )) s"
    fi
    echo "== gate passed (tier FAST, budget $(( fast_wall / 1000 )) s of ${fast_budget} s)"
else
    echo "== gate passed (tier FULL)"
fi
