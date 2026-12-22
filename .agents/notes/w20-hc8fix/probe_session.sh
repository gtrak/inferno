#!/usr/bin/env bash
# W20-HC8FIX session A (ONE gpu-lock acquisition, no builds, no commits):
#   1. k=4 verify family probe, ctl (`INFERNO_HYPER_HC8=off`) vs down (`=down`,
#      model + draft): where the rows-5 penalty is (task 2 attribution).
#      STEPS=96 / SKIP=98 is W18-VERIFYROOM's proven setting: the recorded
#      forward is a teacher-forced round, i.e. a 5-row verify at k=4.
#   2. paired mtp_verify k=4 verify walls, 3 interleaved pairs, ctl vs down
#      (the pre-fix number a later fix is measured against).
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-15
cd "$ROOT" || exit 1
if [ "${GPU_LOCK_HELD:-0}" != "1" ]; then
  echo "probe_session: GPU_LOCK_HELD is not 1; run under tools/gpu-lock.sh" >&2
  exit 67
fi
MODEL="$HOME/models/qwen38-flash-next-nvfp4"
OUT=/tmp/w20-hc8fix
BIN="$OUT/bin"
mkdir -p "$OUT/logs"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
meminfo() {
  grep -E '^(MemTotal|MemFree|Buffers|Cached|MemAvailable):' /proc/meminfo | tr '\n' ' '
  echo
}
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=$MODEL"
CTL="INFERNO_HYPER_HC8=off"
DD="INFERNO_HYPER_HC8=down"

echo "=== W20-HC8FIX session A start $(date -u +%FT%TZ)"
echo "=== tree $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) load=$(cat /proc/loadavg)"
sha256sum "$BIN/mtp_verify"
free -m | head -2
meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader

probe() {
  local tag="$1"; shift
  stamp "probe k=4 family ($tag)"
  timeout 900 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_MTP_K=4 \
    INFERNO_MTP_VERIFY_STEPS=96 INFERNO_MTP_VERIFY_DIGEST=0 \
    INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_GAPS=1 \
    INFERNO_LAYER_COST_SKIP=98 "$@" \
    "$BIN/mtp_verify" --nocapture > "$OUT/logs/probe-k4-$tag.log" 2>&1
  echo "probe-$tag exit=$?"
  grep -hE "layer cost families rank=0|recorded forward device_ms per rank" \
    "$OUT/logs/probe-k4-$tag.log" | tail -3
  grep -hE "rank 0: step" "$OUT/logs/probe-k4-$tag.log" | tail -1
  return 0
}
probe ctl env $CTL
if ! grep -q "layer cost families rank=0" "$OUT/logs/probe-k4-ctl.log"; then
  echo "probe ctl produced no family table: stopping"
  exit 97
fi
probe down env $DD
if ! grep -q "layer cost families rank=0" "$OUT/logs/probe-k4-down.log"; then
  echo "probe down produced no family table"
fi

wall() {
  local tag="$1"; shift
  timeout 900 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_MTP_K=4 \
    INFERNO_MTP_VERIFY_STEPS=96 INFERNO_MTP_VERIFY_DIGEST=0 "$@" \
    "$BIN/mtp_verify" --nocapture > "$OUT/logs/k4wall-$tag.log" 2>&1
  echo "k4wall-$tag exit=$?"
  grep -hE "^rank [0-3]: step" "$OUT/logs/k4wall-$tag.log" | head -4
}
for pair in 1 2 3; do
  stamp "k=4 wall pair $pair ctl"
  wall "p${pair}-ctl" env $CTL
  stamp "k=4 wall pair $pair down"
  wall "p${pair}-down" env $DD
done

stamp "session A close"
free -m | head -2
meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
echo "=== tree $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
