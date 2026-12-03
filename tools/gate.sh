#!/usr/bin/env bash
# Gate for the inferno repository.
#
# Formats, builds and tests the Zig core (including the nvcc cubin step), the
# Rust server, and finally asserts that the probe sees this machine's four GPUs.
# Idempotent: safe to run repeatedly from any directory.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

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
for argument in "$@"; do
    case "$argument" in
        --core-only) run_rust=0 ;;
        --rust-only) run_core=0 ;;
        -h|--help)
            echo "usage: tools/gate.sh [--core-only|--rust-only]"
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

step() {
    echo "== $1"
}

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

step "zig build test (core, INFERNO_GUARD_BANDS=$guard_bands)"
(cd core && INFERNO_GUARD_BANDS="$guard_bands" zig build test)

else
    echo "== skipped: core steps (--rust-only)"
fi

if [ "$run_rust" -eq 1 ]; then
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

# The real-checkpoint tests are behind `INFERNO_SHARD_LOAD=1`, so the workspace
# run above skips them silently - which is how `real_layers` failed its
# routed-expert assertion on main for a day while this gate stayed green
# (I-066). This step runs the one real-checkpoint test that measures the loaded
# layer against the oracle, names every other gated file it does not run, and
# fails if the discovered set and the step's own tables disagree. With no
# checkpoint on disk it prints a single named SKIP line rather than passing
# quietly.
step "real checkpoint suite (host/tests/real_*.rs, I-066)"
python3 tools/real_checkpoint_gate.py

step "./target/release/inferno-server --probe (expect $expected_devices devices)"
probe_output="$("./target/release/inferno-server" --probe)"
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
else
    echo "== skipped: rust steps (--core-only)"
    echo "   note: --core-only does not build or probe the server"
fi

echo "== quant fixtures are regenerable (drift guard)"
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
    trap restore_fixtures EXIT INT TERM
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
    if [ "$drift_status" -ne 0 ]; then
        exit 1
    fi
    echo "quant fixtures reproduce byte-for-byte"
fi

echo "== structural invariants (dep-free core, contained unsafe mass)"
python3 tools/invariants.py
echo "== gate passed"
