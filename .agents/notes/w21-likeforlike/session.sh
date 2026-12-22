#!/usr/bin/env bash
# W21-LIKEFORLIKE: basalt's own decode fixtures through our engine, one lock
# session. Protocol: a real perfbench warm-up (6 samples x 64 steps, exit 0),
# a load probe at the harness's own 8,320-token plan, then the harness.
set -u -o pipefail
OUT=/tmp/w21-likeforlike
MODEL=${HOME}/models/qwen38-flash-next-nvfp4
FIXTURES=/home/gary/opt/basalt/git/data/bench
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=${MODEL} INFERNO_FIXTURE_DIR=${FIXTURES}"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }

run_warm() {
  local log="$1" context="$2" steps="$3" samples="$4"
  stamp "warmup: perfbench decode context=$context steps=$steps samples=$samples ($log)"
  timeout 600 env $COMMON INFERNO_GUARD_BANDS=0 \
      "$OUT/perfbench" --scenario decode --dense-mode layer-split \
      --context "$context" --steps "$steps" --samples "$samples" --warmup 1 \
      --perf-dir "$OUT/perf" > "$OUT/logs/$log" 2>&1
  local rc=$?
  echo "warm $log exit=$rc"
  grep -E "whole forward|refusing|panic|error:" "$OUT/logs/$log" | tail -3
  return $rc
}

stamp "session open"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
sha256sum "$OUT/mtp_fixture_throughput" "$OUT/perfbench"
ls -la "$FIXTURES"
for f in conv struct prose; do echo "$f.ids: $(tr ',' ' ' < "$FIXTURES/$f.ids" | wc -w) ids"; done

run_warm warm.log 4096 64 6
warm_rc=$?
if [ "$warm_rc" -ne 0 ]; then
  stamp "warm-up failed (exit $warm_rc): not running the harness"
  exit 98
fi

run_warm probe8320.log 8320 4 6
probe_rc=$?
if [ "$probe_rc" -ne 0 ]; then
  stamp "8,320-plan load probe failed (exit $probe_rc): not running the harness"
  exit 97
fi

stamp "harness: mtp_fixture_throughput (4 arms x 3 fixtures)"
timeout 2700 env $COMMON "$OUT/mtp_fixture_throughput" --nocapture \
    > "$OUT/logs/harness.log" 2>&1
rc=$?
echo "harness exit=$rc"

stamp "session close (harness exit=$rc)"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
exit "$rc"
