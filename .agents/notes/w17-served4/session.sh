#!/usr/bin/env bash
# W17-SERVED4: the served table on the merged trunk a4aed17 (W16-ATTNROW +
# W16-PAIRSPLIT + W16-QSAATTN default-off + W17-PLESHARED + W17-HYPERDOWN +
# W17-DRAFTLOOP + W17-VERIFYFIXED).
# Protocol is W17-SERVED3's exactly.
# One lock session; the harness and perfbench binaries were built before the
# lock. A REAL perfbench warm-up (6 samples x 64 steps, exit 0) loads the engine
# and warms the path first (W16-SERVED2 §4: --samples 1 is refused, and a real
# warm-up made 5/5 engine starts green after the barrier_timeout flake). If the
# harness still dies at an arm's first forward, warm again and retry once in
# the same lock window.
set -u -o pipefail
OUT=/tmp/w17-served4
MODEL=${HOME}/models/qwen38-flash-next-nvfp4
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=${MODEL}"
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

stamp "harness: mtp_server_throughput (5 arms x 3 prompts)"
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
