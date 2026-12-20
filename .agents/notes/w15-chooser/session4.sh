#!/usr/bin/env bash
# W15-CHOOSER confirm window (retry after the first-forward watchdog flake):
# a perfbench engine load warms the path (W15-SERVED §5 precaution), then the
# arm chooser (prior 0.714) with its own off brackets and fixed k=2 reference.
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-15
OUT=/tmp/w15-chooser
MODEL=${HOME}/models/qwen38-flash-next-nvfp4
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=${MODEL}"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
cd "$ROOT" || exit 1
stamp "confirm session4 open"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "=== git: $(git rev-parse HEAD) $(git status --porcelain | wc -l) dirty"
sha256sum "$OUT/arm/mtp_server_throughput"
stamp "warmup: perfbench decode 64 steps"
timeout 420 env $COMMON INFERNO_GUARD_BANDS=0 \
    ./target/release/perfbench --scenario decode --dense-mode layer-split \
    --context 4096 --steps 64 --samples 1 --warmup 1 --perf-dir /tmp/w15-chooser/perf \
    > "$OUT/w4-warm.log" 2>&1
echo "warm exit=$?"
stamp "arm chooser (served cost + measured chain prior 0.714)"
timeout 1500 env $COMMON "$OUT/arm/mtp_server_throughput" --nocapture > "$OUT/w4-arm.log" 2>&1
rc=$?
echo "arm exit=$rc"
if [ "$rc" -ne 0 ]; then
  stamp "retry warmup: perfbench decode 64 steps"
  timeout 420 env $COMMON INFERNO_GUARD_BANDS=0 \
      ./target/release/perfbench --scenario decode --dense-mode layer-split \
      --context 4096 --steps 64 --samples 1 --warmup 1 --perf-dir /tmp/w15-chooser/perf \
      > "$OUT/w4-warm2.log" 2>&1
  echo "warm2 exit=$?"
  stamp "arm chooser retry"
  timeout 1500 env $COMMON "$OUT/arm/mtp_server_throughput" --nocapture > "$OUT/w4-arm-retry.log" 2>&1
  echo "arm retry exit=$?"
fi
stamp "confirm session4 close"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
