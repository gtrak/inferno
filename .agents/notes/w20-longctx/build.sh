#!/usr/bin/env bash
# W20-LONGCTX build: the core (zig + nvcc cubins) then the workspace binaries.
# Run outside the GPU lock: no measurement may be in flight while this builds.
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-20
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.2}"
export PATH="$CUDA_HOME/bin:$PATH"
cd "$ROOT" || exit 1
echo "== build start $(date -u +%FT%TZ) load=$(cut -d' ' -f1-3 /proc/loadavg)"
(cd core && timeout 2400 zig build -Doptimize=ReleaseSafe) || { echo "zig build FAILED"; exit 1; }
timeout 2400 cargo build --workspace --release || { echo "cargo build FAILED"; exit 1; }
ls -la target/release/perfbench target/release/real_determinism target/release/qualitygate 2>&1
echo "== build done $(date -u +%FT%TZ)"
