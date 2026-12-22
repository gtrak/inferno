#!/usr/bin/env bash
# W20-HC8FIX session B: the served 3-arm matrix (ONE gpu-lock acquisition, no
# builds, no commits). W17-SERVED4's protocol per window: a real perfbench
# decode warm-up (`--samples 6 --warmup 1`) then mtp_server_throughput
# (5 arms x 3 prompts, 6 samples + 1 discarded warm-up).
#   ctl   = INFERNO_HYPER_HC8=off              (shipped BF16)
#   tdown = INFERNO_HYPER_HC8=down DRAFT=0     (W19-HC8FLIP's arm)
#   dd    = INFERNO_HYPER_HC8=down             (model + draft down hc8)
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-15
cd "$ROOT" || exit 1
if [ "${GPU_LOCK_HELD:-0}" != "1" ]; then
  echo "served_session: GPU_LOCK_HELD is not 1; run under tools/gpu-lock.sh" >&2
  exit 67
fi
MODEL="$HOME/models/qwen38-flash-next-nvfp4"
OUT=/tmp/w20-hc8fix
BIN="$OUT/bin"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
meminfo() {
  grep -E '^(MemTotal|MemFree|Buffers|Cached|MemAvailable):' /proc/meminfo | tr '\n' ' '
  echo
}
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=$MODEL"
CTL="INFERNO_HYPER_HC8=off"
TDOWN="INFERNO_HYPER_HC8=down INFERNO_HYPER_HC8_DRAFT=0"
DD="INFERNO_HYPER_HC8=down"

echo "=== W20-HC8FIX session B start $(date -u +%FT%TZ)"
echo "=== tree $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) load=$(cat /proc/loadavg)"
sha256sum "$BIN/mtp_server_throughput" "$BIN/perfbench"
free -m | head -2
meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader

harness() {
  local tag="$1"; shift
  local dir="$OUT/served-$tag"
  mkdir -p "$dir/perf"
  stamp "warm-up perfbench decode ($tag)"
  timeout 420 env $COMMON INFERNO_GUARD_BANDS=0 "$@" \
    "$BIN/perfbench" --scenario decode --dense-mode layer-split \
    --context 4096 --steps 64 --samples 6 --warmup 1 --perf-dir "$dir/perf" \
    > "$dir/warm.log" 2>&1
  echo "warm-$tag exit=$?"
  grep -E "whole forward|median" "$dir/warm.log" | tail -2
  stamp "harness ($tag)"
  timeout 1800 env $COMMON "$@" "$BIN/mtp_server_throughput" --nocapture \
    > "$dir/harness.log" 2>&1
  echo "harness-$tag exit=$?"
  grep -cE "^  (off|mtp|auto)" "$dir/harness.log"
  return 0
}
harness ctl env $CTL
harness tdown env $TDOWN
harness dd env $DD

stamp "session B close"
free -m | head -2
meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
echo "=== tree $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
