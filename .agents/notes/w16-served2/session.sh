#!/usr/bin/env bash
# W16-SERVED2: the served table on the merged trunk 88785bd (W15-SERVED +
# HYPERROW + GDNROW + CHOOSER + VERIFYFORM). One lock session; the harness and
# perfbench binaries were built before the lock. A perfbench engine load warms
# the path first (W15-SERVED §5 precaution against the first-forward watchdog
# flake); if the harness still dies at an arm's first forward, the retry warms
# again and re-runs the harness in the same lock window.
set -u -o pipefail
OUT=/tmp/w16-served2
MODEL=${HOME}/models/qwen38-flash-next-nvfp4
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=${MODEL}"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }

stamp "session open"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
sha256sum "$OUT/mtp_server_throughput" "$OUT/perfbench"

stamp "warmup: perfbench decode 64 steps"
timeout 420 env $COMMON INFERNO_GUARD_BANDS=0 \
    "$OUT/perfbench" --scenario decode --dense-mode layer-split \
    --context 4096 --steps 64 --samples 1 --warmup 1 --perf-dir "$OUT/perf" \
    > "$OUT/logs/warm.log" 2>&1
echo "warm exit=$?"

stamp "harness: mtp_server_throughput (5 arms x 3 prompts)"
timeout 1800 env $COMMON "$OUT/mtp_server_throughput" --nocapture \
    > "$OUT/logs/harness.log" 2>&1
rc=$?
echo "harness exit=$rc"

if [ "$rc" -ne 0 ]; then
  stamp "retry warmup: perfbench decode 64 steps"
  timeout 420 env $COMMON INFERNO_GUARD_BANDS=0 \
      "$OUT/perfbench" --scenario decode --dense-mode layer-split \
      --context 4096 --steps 64 --samples 1 --warmup 1 --perf-dir "$OUT/perf" \
      > "$OUT/logs/warm2.log" 2>&1
  echo "warm2 exit=$?"
  stamp "harness retry"
  timeout 1800 env $COMMON "$OUT/mtp_server_throughput" --nocapture \
      > "$OUT/logs/harness-retry.log" 2>&1
  rc=$?
  echo "harness retry exit=$rc"
fi

stamp "session close (harness exit=$rc)"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
exit "$rc"
