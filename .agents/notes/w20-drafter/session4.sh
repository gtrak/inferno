#!/usr/bin/env bash
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-20
cd "$ROOT" || exit 1
OUT=/tmp/w20-drafter
MODEL="$HOME/models/qwen38-flash-next-nvfp4"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
echo "=== W20-DRAFTER session4 (window 3 + gates) start $(date -u +%FT%TZ)"
echo "=== tree $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
sha256sum "$OUT/mtp_server_throughput" "$OUT/perfbench" "$OUT/mtp_verify" "$OUT/real_determinism"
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
    > "$OUT/logs/warm-d-$tag.log" 2>&1
  echo "warm-$tag exit=$?"
  grep -E "median|whole forward" "$OUT/logs/warm-d-$tag.log" | tail -2
}
warm 1
for attempt in 1 2; do
  stamp "harness attempt $attempt (5 arms x 3 prompts)"
  timeout 1200 env INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR="$MODEL" \
    INFERNO_TEST_LOG="warn,inferno_host=debug" \
    "$OUT/mtp_server_throughput" --nocapture > "$OUT/logs/harness-trace-d$attempt.log" 2> "$OUT/logs/harness-d$attempt.log"
  rc=$?
  echo "harness attempt $attempt exit=$rc"
  grep -aE "^test result|panicked" "$OUT/logs/harness-d$attempt.log" | tail -2
  if [ "$rc" -eq 0 ]; then break; fi
  echo "--- attempt $attempt failed; second warm-up then retry"
  warm "2-$attempt"
done
stamp "perfbench decode ids + burst (64-step ids)"
timeout 420 env INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR="$MODEL" INFERNO_DECODE_IDS=1 \
  "$OUT/perfbench" --scenario decode --dense-mode layer-split \
  --context 4096 --steps 64 --samples 6 --warmup 1 --perf-dir "$OUT/perf2" \
  > "$OUT/logs/ids-burst-d.log" 2>&1
echo "ids-burst exit=$?"
grep -E "decode ids|median|outcome=" "$OUT/logs/ids-burst-d.log" | tail -3
stamp "mtp_verify identity k=3 (guard bands on)"
timeout 900 env INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR="$MODEL" INFERNO_MTP_K=3 \
  "$OUT/mtp_verify" --nocapture > "$OUT/logs/verify-k3-d.log" 2>&1
echo "mtp_verify exit=$?"
grep -aE "verify [0-9]+ rows|ids|PASS|FAILED|test result" "$OUT/logs/verify-k3-d.log" | tail -4
stamp "real_determinism 16384 x2"
timeout 1500 env INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR="$MODEL" INFERNO_GUARD_BANDS=0 \
  INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 \
  "$OUT/real_determinism" --nocapture > "$OUT/logs/determinism-d.log" 2>&1
echo "real_determinism exit=$?"
grep -aE "ROW-DIGEST|logits values differ|test result" "$OUT/logs/determinism-d.log" | tail -4
stamp "host lib (clean env)"
timeout 300 env -u INFERNO_SHARD_LOAD -u INFERNO_MODEL_DIR -u INFERNO_TEST_LOG -u INFERNO_GPU_WAIT \
  -u INFERNO_HYPER_HC8 -u INFERNO_GUARD_BANDS \
  cargo test --release -p inferno-host --lib > "$OUT/logs/host-lib-d.log" 2>&1
echo "host-lib exit=$?"
grep -E "^test result" "$OUT/logs/host-lib-d.log"
stamp "close"
