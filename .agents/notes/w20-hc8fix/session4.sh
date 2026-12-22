#!/usr/bin/env bash
# W20-HC8FIX session D (merged tree `c60132e` = trunk 9df026a + the draft hc8
# claim; ONE gpu-lock acquisition, no builds, no commits):
#   1. elementwise shard (trunk's bit-identity tests incl. the hc8 rows one).
#   2. mtp_verify identity k=3, guard bands ON, digests ON, candidate arm `down`
#      (the draft's three mixers converted: the load/exec path this lane added).
#   3. paired mtp_verify k=4 verify walls, 2 interleaved pairs, ctl vs down.
#   4. the served 3-arm matrix (ctl / tdown / dd), W17-SERVED4's protocol.
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-15
cd "$ROOT" || exit 1
if [ "${GPU_LOCK_HELD:-0}" != "1" ]; then
  echo "session4: GPU_LOCK_HELD is not 1; run under tools/gpu-lock.sh" >&2
  exit 67
fi
MODEL="$HOME/models/qwen38-flash-next-nvfp4"
OUT=/tmp/w20-hc8fix
BIN="$OUT/bin"
TESTS="$OUT/tests"
mkdir -p "$OUT/logs" "$OUT/perf"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
meminfo() { grep -E '^(MemTotal|MemFree|Buffers|Cached|MemAvailable):' /proc/meminfo | tr '\n' ' '; echo; }
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=$MODEL"
CTL="INFERNO_HYPER_HC8=off"
TDOWN="INFERNO_HYPER_HC8=down INFERNO_HYPER_HC8_DRAFT=0"
DD="INFERNO_HYPER_HC8=down"

echo "=== W20-HC8FIX session D start $(date -u +%FT%TZ)"
echo "=== tree $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) load=$(cat /proc/loadavg)"
sha256sum "$BIN/mtp_verify" "$BIN/mtp_server_throughput" "$BIN/perfbench" "$TESTS/test_elementwise_shard"
free -m | head -2; meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader

stamp "elementwise shard (device 1)"
CUDA_VISIBLE_DEVICES=1 timeout 900 "$TESTS/test_elementwise_shard" \
  > "$OUT/logs/shard-elementwise.log" 2>&1
shard_rc=$?
echo "shard exit=$shard_rc"
tail -4 "$OUT/logs/shard-elementwise.log"
if [ "$shard_rc" -ne 0 ]; then
  echo "SHARD FAILED - stopping"
  exit 3
fi

stamp "identity k=3, guard bands ON, digests ON, candidate arm (down, draft included)"
timeout 900 env $COMMON INFERNO_MTP_K=3 INFERNO_MTP_VERIFY_STEPS=24 $DD \
  "$BIN/mtp_verify" --nocapture > "$OUT/logs/identity-k3-down.log" 2>&1
echo "identity-k3-down exit=$?"
grep -hE "rank 0: step|test result|passed|failed" "$OUT/logs/identity-k3-down.log" | tail -3

wall() {
  local tag="$1"; shift
  timeout 900 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_MTP_K=4 \
    INFERNO_MTP_VERIFY_STEPS=96 INFERNO_MTP_VERIFY_DIGEST=0 "$@" \
    "$BIN/mtp_verify" --nocapture > "$OUT/logs/k4m-$tag.log" 2>&1
  echo "k4m-$tag exit=$?"
  grep -hE "^rank [0-3]: step" "$OUT/logs/k4m-$tag.log" | head -4
}
for pair in 1 2; do
  stamp "k=4 wall pair $pair ctl"
  wall "p${pair}-ctl" env $CTL
  stamp "k=4 wall pair $pair down"
  wall "p${pair}-down" env $DD
done

harness() {
  local tag="$1"; shift
  local dir="$OUT/m-$tag"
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

stamp "session D close"
free -m | head -2; meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
echo "=== tree $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
