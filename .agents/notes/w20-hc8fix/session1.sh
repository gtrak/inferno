#!/usr/bin/env bash
# W20-HC8FIX session 1: ONE gpu-lock acquisition, no builds, no commits.
#   1. k=4 verify family probe, ctl (`INFERNO_HYPER_HC8=off`) vs down (`=down`,
#      model + draft): where the rows-5 penalty is (task 2 attribution).
#   2. served window, ctl: `INFERNO_HYPER_HC8=off` (5 arms x 3 prompts).
#   3. served window, target-down only: `=down INFERNO_HYPER_HC8_DRAFT=0`
#      (W19-HC8FLIP's arm).
#   4. served window, target + draft down: `=down` (the candidate).
#   5. paired mtp_verify k=4 verify walls, 3 interleaved pairs, ctl vs down
#      (the pre-fix number the session-2 fix is measured against).
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-15
cd "$ROOT" || exit 1
if [ "${GPU_LOCK_HELD:-0}" != "1" ]; then
  echo "session1: GPU_LOCK_HELD is not 1; run under tools/gpu-lock.sh" >&2
  exit 67
fi
MODEL="$HOME/models/qwen38-flash-next-nvfp4"
OUT=/tmp/w20-hc8fix
BIN="$OUT/bin"
mkdir -p "$OUT/logs" "$OUT/perf"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
meminfo() {
  grep -E '^(MemTotal|MemFree|Buffers|Cached|MemAvailable):' /proc/meminfo | tr '\n' ' '
  echo
}
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=$MODEL"
CTL="INFERNO_HYPER_HC8=off"
TDOWN="INFERNO_HYPER_HC8=down INFERNO_HYPER_HC8_DRAFT=0"
DD="INFERNO_HYPER_HC8=down"

echo "=== W20-HC8FIX session1 start $(date -u +%FT%TZ)"
echo "=== tree $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) load=$(cat /proc/loadavg)"
sha256sum "$BIN/mtp_verify" "$BIN/mtp_server_throughput" "$BIN/perfbench"
free -m | head -2
meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader

# ---- 1. k=4 verify family probe (fail fast: also proves the draft hc8 load) --
probe() {
  local tag="$1"; shift
  stamp "probe k=4 family ($tag)"
  timeout 900 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_MTP_K=4 \
    INFERNO_MTP_VERIFY_STEPS=48 INFERNO_MTP_VERIFY_DIGEST=0 \
    INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_GAPS=1 \
    INFERNO_LAYER_COST_SKIP=98 "$@" \
    "$BIN/mtp_verify" --nocapture > "$OUT/logs/probe-k4-$tag.log" 2>&1
  local rc=$?
  echo "probe-$tag exit=$rc"
  grep -hE "layer cost families rank=|recorded forward device_ms|rank 0: step" \
    "$OUT/logs/probe-k4-$tag.log" | tail -8
  grep -hE "panic|error:|refusing" "$OUT/logs/probe-k4-$tag.log" | tail -3
  return 0
}
probe ctl env $CTL
probe down env $DD
if ! grep -q "layer cost families rank=" "$OUT/logs/probe-k4-down.log"; then
  echo "probe down produced no family table: stopping before the harness windows"
  exit 97
fi

# ---- 2-4. the served windows ------------------------------------------------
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
  local rc=$?
  echo "harness-$tag exit=$rc"
  grep -cE "^  (off|mtp|auto)" "$dir/harness.log"
  return 0
}
harness ctl env $CTL
harness tdown env $TDOWN
harness dd env $DD

# ---- 5. paired k=4 verify walls (ctl vs down), 3 interleaved pairs ----------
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

stamp "session1 close"
free -m | head -2
meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
echo "=== tree $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
