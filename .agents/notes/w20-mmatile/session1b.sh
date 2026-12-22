#!/usr/bin/env bash
# W20-MMATILE session 1b: the fixed grid screen (bit-identity of the re-tiled
# FFMA rows kernel), the small-tile screen again for its identity columns, and
# the gemm-gemv shard from `core/` (the small-tile word-identity test).
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-20
OUT=/tmp/w20-mmatile
LOGS=$OUT/logs
mkdir -p "$LOGS"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
cd "$ROOT" || exit 1
stamp "session1b open git=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader

stamp "compile bench_grid (fixed stride)"
timeout 900 /usr/local/cuda-13.2/bin/nvcc -gencode arch=compute_120a,code=sm_120a -O3 \
  -D__CUDA_ARCH_SPECIFIC__ -o "$OUT/bench_grid" \
  "$ROOT/.agents/notes/w20-mmatile/bench_grid.cu" > "$LOGS/bench_grid_build.log" 2>&1
echo "build exit=$?"
stamp "bench_grid 100"
timeout 600 "$OUT/bench_grid" 100 > "$LOGS/bench_grid.log" 2>&1
echo "bench_grid exit=$?"
cat "$LOGS/bench_grid.log"

stamp "gemm-gemv shard from core/"
(cd "$ROOT/core" && timeout 2400 /usr/lib/zig0.14/bin/zig build test-gemm-gemv) \
  > "$LOGS/gemv_shard.log" 2>&1
echo "shard exit=$?"
grep -E '^All|passed|failed|small int8|error:' "$LOGS/gemv_shard.log" | tail -30
stamp "session1b close"
