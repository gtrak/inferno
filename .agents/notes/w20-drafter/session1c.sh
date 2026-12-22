#!/usr/bin/env bash
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-20
cd "$ROOT" || exit 1
OUT=/tmp/w20-drafter
MODEL="$HOME/models/qwen38-flash-next-nvfp4"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
echo "=== W20-DRAFTER session1c (window 2 retry-capable) start $(date -u +%FT%TZ)"
echo "=== tree $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
sha256sum "$OUT/mtp_server_throughput" "$OUT/perfbench"
echo "--- wait for a quiet box (1-min load < 2, up to 600 s)"
for i in $(seq 1 60); do
  load1=$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)
  [ "$load1" -le 1 ] && break
  sleep 10
done
stamp "proceed"
warm() {
  local tag="$1"
  stamp "perfbench warm-up $tag (6x64)"
  timeout 420 env INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR="$MODEL" \
    "$OUT/perfbench" --scenario decode --dense-mode layer-split \
    --context 4096 --steps 64 --samples 6 --warmup 1 --perf-dir "$OUT/perf" \
    > "$OUT/logs/warm-c-$tag.log" 2>&1
  echo "warm-$tag exit=$?"
  grep -E "median|whole forward" "$OUT/logs/warm-c-$tag.log" | tail -2
}
warm 1
for attempt in 1 2; do
  stamp "harness attempt $attempt (5 arms x 3 prompts)"
  timeout 1200 env INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR="$MODEL" \
    INFERNO_TEST_LOG="warn,inferno_host=debug" \
    "$OUT/mtp_server_throughput" --nocapture > "$OUT/logs/harness-trace-c$attempt.log" 2> "$OUT/logs/harness-c$attempt.log"
  rc=$?
  echo "harness attempt $attempt exit=$rc"
  grep -aE "^test result|panicked" "$OUT/logs/harness-c$attempt.log" | tail -2
  if [ "$rc" -eq 0 ]; then
    break
  fi
  echo "--- attempt $attempt failed; second warm-up then retry"
  warm "2-$attempt"
done
stamp "host lib (clean env)"
timeout 300 env -u INFERNO_SHARD_LOAD -u INFERNO_MODEL_DIR -u INFERNO_TEST_LOG -u INFERNO_GPU_WAIT \
  -u INFERNO_HYPER_HC8 -u INFERNO_GUARD_BANDS \
  cargo test --release -p inferno-host --lib > "$OUT/logs/host-lib-c.log" 2>&1
echo "host-lib exit=$?"
grep -E "^test result" "$OUT/logs/host-lib-c.log"
stamp "close"
