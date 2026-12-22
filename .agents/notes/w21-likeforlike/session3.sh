#!/usr/bin/env bash
# W21-LIKEFORLIKE session 3: is the serve path's 39 ms/token a *position*
# growth in the forward, or the serve loop? perfbench's decode burst on conv's
# own ids at 64 / 128 / 512 steps, same box, one lock.
set -u -o pipefail
OUT=/tmp/w21-likeforlike
MODEL=${HOME}/models/qwen38-flash-next-nvfp4
FIXTURES=/home/gary/opt/basalt/git/data/bench
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=${MODEL}"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }

stamp "session 3 open"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader

CONV_IDS=$(tr -d '\n' < "$FIXTURES/conv.ids")

burst() {
  local steps="$1" log="$2"
  stamp "perfbench decode conv ids steps=$steps context=8320 ($log)"
  timeout 900 env $COMMON INFERNO_GUARD_BANDS=0 \
      "$OUT/perfbench" --scenario decode --dense-mode layer-split \
      --context 8320 --steps "$steps" --samples 6 --warmup 1 --ids "$CONV_IDS" \
      --perf-dir "$OUT/perf" > "$OUT/logs/$log" 2>&1
  echo "burst steps=$steps exit=$?"
  grep -E "decode: median|whole forward" "$OUT/logs/$log" | tail -2
}

burst 128 s3-conv-128.log
burst 512 s3-conv-512.log

stamp "harness: the one cell window 1's timeout cut (auto on prose)"
timeout 1500 env INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=${MODEL} \
    INFERNO_FIXTURE_DIR=${FIXTURES} INFERNO_FIXTURE_ARMS=auto INFERNO_FIXTURE_ONLY=prose \
    "$OUT/s2/mtp_fixture_throughput" --nocapture > "$OUT/logs/s3-auto-prose.log" 2>&1
echo "harness auto/prose exit=$?"
grep -E "FIXTURE-SUMMARY|FIXTURE-COUNTERS" "$OUT/logs/s3-auto-prose.log"

stamp "control: off/raw conv, the anchor row of window 1, re-run (rule 16)"
timeout 1500 env INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=${MODEL} \
    INFERNO_FIXTURE_DIR=${FIXTURES} INFERNO_FIXTURE_ARMS=off/raw INFERNO_FIXTURE_ONLY=conv \
    "$OUT/s2/mtp_fixture_throughput" --nocapture > "$OUT/logs/s3-off-raw-conv.log" 2>&1
echo "control off/raw conv exit=$?"
grep -E "FIXTURE-SUMMARY" "$OUT/logs/s3-off-raw-conv.log"

stamp "session 3 close"
free -m | head -2
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
exit 0
