#!/usr/bin/env bash
# W20-HC8FIX session B (post-fix binaries, ONE gpu-lock acquisition, no builds):
#   1. the elementwise shard's bit-identity tests (the hc8 rows identity gate).
#   2. k=4 verify family probe, down arm: the grouped hc8 down entry must replace
#      the one-output-row hc8 body in the hyper_read family.
#   3. paired mtp_verify k=4 verify walls, 3 interleaved pairs, ctl vs down.
#   4. the served 3-arm matrix (ctl / tdown / dd), W17-SERVED4's protocol.
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-15
cd "$ROOT" || exit 1
if [ "${GPU_LOCK_HELD:-0}" != "1" ]; then
  echo "session2: GPU_LOCK_HELD is not 1; run under tools/gpu-lock.sh" >&2
  exit 67
fi
MODEL="$HOME/models/qwen38-flash-next-nvfp4"
OUT=/tmp/w20-hc8fix
BIN="$OUT/bin"
TESTS="$OUT/tests"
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

echo "=== W20-HC8FIX session B start $(date -u +%FT%TZ)"
echo "=== tree $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) load=$(cat /proc/loadavg)"
sha256sum "$BIN/mtp_verify" "$BIN/mtp_server_throughput" "$BIN/perfbench" "$TESTS/test_elementwise_shard"
free -m | head -2
meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader

stamp "kernel bench: hc8 down rows identity + per-launch us (rows 3 and 5)"
for rows in 3 5; do
  timeout 300 env CUDA_VISIBLE_DEVICES=0 "$OUT/bench_hc8rows" 60 "$rows" \
    > "$OUT/logs/bench-hc8rows-$rows.log" 2>&1
  echo "bench rows=$rows exit=$?"
  cat "$OUT/logs/bench-hc8rows-$rows.log"
done
if grep -h "DIFFER" "$OUT/logs/bench-hc8rows-3.log" "$OUT/logs/bench-hc8rows-5.log" | grep -v "^bf16_rows" | grep -q .; then
  echo "BENCH IDENTITY FAILED - stopping before the model runs"
  exit 3
fi

stamp "elementwise shard bit-identity (device 1)"
CUDA_VISIBLE_DEVICES=1 timeout 900 "$TESTS/test_elementwise_shard" \
  > "$OUT/logs/shard-elementwise.log" 2>&1
shard_rc=$?
echo "shard exit=$shard_rc"
grep -E "hyper mix rows=|hc8 down hyper mix rows=|test result|FAIL|passed" \
  "$OUT/logs/shard-elementwise.log" | tail -24
if [ "$shard_rc" -ne 0 ]; then
  echo "SHARD FAILED - stopping before the model runs"
  exit 3
fi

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
probe downfix env $DD

wall() {
  local tag="$1"; shift
  timeout 900 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_MTP_K=4 \
    INFERNO_MTP_VERIFY_STEPS=96 INFERNO_MTP_VERIFY_DIGEST=0 "$@" \
    "$BIN/mtp_verify" --nocapture > "$OUT/logs/k4fix-$tag.log" 2>&1
  echo "k4fix-$tag exit=$?"
  grep -hE "^rank [0-3]: step" "$OUT/logs/k4fix-$tag.log" | head -4
}
for pair in 1 2 3; do
  stamp "k=4 wall pair $pair ctl"
  wall "p${pair}-ctl" env $CTL
  stamp "k=4 wall pair $pair down"
  wall "p${pair}-down" env $DD
done

harness() {
  local tag="$1"; shift
  local dir="$OUT/fix-$tag"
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
