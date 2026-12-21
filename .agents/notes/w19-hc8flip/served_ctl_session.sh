#!/usr/bin/env bash
# W19-HC8FLIP served window on the flipped default (INFERNO_HYPER_HC8 absent =
# down). Protocol is W17-SERVED4's exactly: one lock session; a REAL perfbench
# warm-up (6 samples x 64 steps, exit 0) then mtp_server_throughput (5 arms x 3
# prompts, 6 samples + 1 discarded warm-up). Binaries built before the lock.
set -u -o pipefail
OUT=/tmp/w19-hc8flip/served-ctl
MODEL=${HOME}/models/qwen38-flash-next-nvfp4
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=${MODEL} INFERNO_HYPER_HC8=off"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }

run_warm() {
  local log="$1"
  stamp "warmup: perfbench decode 6x64 steps ($log)"
  timeout 420 env $COMMON INFERNO_GUARD_BANDS=0 \
      "$OUT/perfbench" --scenario decode --dense-mode layer-split \
      --context 4096 --steps 64 --samples 6 --warmup 1 --perf-dir "$OUT/perf" \
      > "$OUT/logs/$log" 2>&1
  local rc=$?
  echo "warm $log exit=$rc"
  grep -E "whole forward|refusing|panic|error:" "$OUT/logs/$log" | tail -2
  return $rc
}

stamp "session open"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
sha256sum "$OUT/mtp_server_throughput" "$OUT/perfbench"

run_warm warm.log
warm_rc=$?
if [ "$warm_rc" -ne 0 ]; then
  run_warm warm1b.log
  warm_rc=$?
fi
if [ "$warm_rc" -ne 0 ]; then
  stamp "warm-up failed (exit $warm_rc): not running the harness"
  exit 98
fi

stamp "harness: mtp_server_throughput (5 arms x 3 prompts, INFERNO_HYPER_HC8=off control)"
timeout 1800 env $COMMON "$OUT/mtp_server_throughput" --nocapture \
    > "$OUT/logs/harness.log" 2>&1
rc=$?
echo "harness exit=$rc"

if [ "$rc" -ne 0 ]; then
  run_warm warm2.log
  warm2_rc=$?
  if [ "$warm2_rc" -eq 0 ]; then
    stamp "harness retry"
    timeout 1800 env $COMMON "$OUT/mtp_server_throughput" --nocapture \
        > "$OUT/logs/harness-retry.log" 2>&1
    rc=$?
    echo "harness retry exit=$rc"
  else
    echo "warm2 exit=$warm2_rc: not retrying the harness"
  fi
fi

stamp "session close (harness exit=$rc)"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
exit "$rc"
