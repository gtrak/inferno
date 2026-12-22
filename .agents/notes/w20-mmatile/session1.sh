#!/usr/bin/env bash
# W20-MMATILE session 1: screen the small-N int8 tile against the shipped
# verify-rows FFMA kernels (bench_small) and run the gemv test shard (the new
# word-identity test included). One whole-box lock hold, no build during a
# measurement.
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-20
OUT=/tmp/w20-mmatile
LOGS=$OUT/logs
mkdir -p "$LOGS"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
cd "$ROOT" || exit 1
stamp "session1 open git=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader

stamp "bench_small 100 (rows 2/3/5, 8 cold matrices)"
timeout 600 "$OUT/bench_small" 100 > "$LOGS/bench_small.log" 2>&1
echo "bench exit=$?"
cat "$LOGS/bench_small.log"

stamp "gemm-gemv shard (kernels.gemv. incl. the small-tile word-identity test)"
timeout 2400 /usr/lib/zig0.14/bin/zig build test-gemm-gemv > "$LOGS/gemv_shard.log" 2>&1
echo "shard exit=$?"
grep -E '^All|passed|failed|error:|small int8' "$LOGS/gemv_shard.log" | tail -30
stamp "session1 close"
