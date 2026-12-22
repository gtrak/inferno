#!/usr/bin/env bash
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-20
cd "$ROOT" || exit 1
OUT=/tmp/w20-drafter
MODEL="$HOME/models/qwen38-flash-next-nvfp4"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
mkdir -p "$OUT/perf3"
echo "=== W20-DRAFTER session5 (gates) start $(date -u +%FT%TZ) tree $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
sha256sum "$OUT/mtp_server_throughput" "$OUT/perfbench" "$OUT/mtp_verify" "$OUT/real_determinism"
echo "--- wait for quiet box (1-min load < 2, up to 600 s)"
for i in $(seq 1 60); do
  load1=$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)
  [ "$load1" -le 1 ] && break
  sleep 10
done
stamp "g1: perfbench decode ids + burst (6x64)"
timeout 480 env INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR="$MODEL" INFERNO_DECODE_IDS=1 \
  "$OUT/perfbench" --scenario decode --dense-mode layer-split \
  --context 4096 --steps 64 --samples 6 --warmup 1 --perf-dir "$OUT/perf3" \
  > "$OUT/logs/ids-burst-e.log" 2>&1
echo "g1 exit=$?"
grep -aE "decode ids \(65\)|median|outcome=" "$OUT/logs/ids-burst-e.log" | tail -4
stamp "g2: mtp_verify identity k=3, guard bands on"
timeout 900 env INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR="$MODEL" INFERNO_MTP_K=3 \
  "$OUT/mtp_verify" --nocapture > "$OUT/logs/verify-k3-e.log" 2>&1
echo "g2 exit=$?"
grep -aE "verify [0-9]+ rows|ids \[|PASS|FAILED|test result" "$OUT/logs/verify-k3-e.log" | tail -5
stamp "g3: real_determinism 16384 x2"
timeout 1500 env INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR="$MODEL" INFERNO_GUARD_BANDS=0 \
  INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 \
  "$OUT/real_determinism" --nocapture > "$OUT/logs/determinism-e.log" 2>&1
echo "g3 exit=$?"
grep -aE "ROW-DIGEST|logits values differ|test result" "$OUT/logs/determinism-e.log" | tail -5
stamp "g4: host lib (clean env)"
timeout 300 env -u INFERNO_SHARD_LOAD -u INFERNO_MODEL_DIR -u INFERNO_TEST_LOG -u INFERNO_GPU_WAIT \
  -u INFERNO_HYPER_HC8 -u INFERNO_GUARD_BANDS \
  cargo test --release -p inferno-host --lib > "$OUT/logs/host-lib-e.log" 2>&1
echo "g4 exit=$?"
grep -E "^test result" "$OUT/logs/host-lib-e.log"
for t in mtp_server_identity local_engine prefix_cache_engine prefix_cache_ttft; do
  stamp "g5: server suite $t"
  timeout 900 env INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR="$MODEL" \
    cargo test --release -p inferno-server --test "$t" -- --nocapture > "$OUT/logs/server-$t.log" 2>&1
  echo "server $t exit=$?"
  grep -aE "^test result|FAILED|panicked" "$OUT/logs/server-$t.log" | tail -2
done
stamp "close"
