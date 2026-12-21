#!/usr/bin/env bash
# Session 1: clean attribution of the draft step in the served-like loop.
# Built before the lock: /tmp/w17-draftloop/clean/* and /tmp/w17-draftloop/audit/*.
set -u -o pipefail
OUT=/tmp/w17-draftloop
MODEL=${HOME}/models/qwen38-flash-next-nvfp4
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=${MODEL} INFERNO_GUARD_BANDS=0 INFERNO_MTP_BURST=64 INFERNO_MTP_WARM=32"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
mkdir -p "$OUT/logs"
stamp "session open"
free -m | head -2
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
sha256sum "$OUT/clean/mtp_measure" "$OUT/audit/mtp_measure" 2>/dev/null || true

run_arm() {
  local tag="$1"; shift
  stamp "clean $tag"
  timeout 420 env $COMMON "$@" "$OUT/clean/mtp_measure" --nocapture \
      > "$OUT/logs/$tag.log" 2>&1
  echo "exit=$?"
  grep -E "rank 3 .*(prompt=|rounds, mean|draft depth|draft step)" "$OUT/logs/$tag.log" | head -8
}

# clean attribution: prompt B fixed k=1 and k=2, prompt A fixed k=2, B adaptive
run_arm b_k1 env INFERNO_MTP_K=1 INFERNO_MTP_PROMPT=B
run_arm b_k2 env INFERNO_MTP_K=2 INFERNO_MTP_PROMPT=B
run_arm a_k2 env INFERNO_MTP_K=2 INFERNO_MTP_PROMPT=A
run_arm b_ad env INFERNO_MTP_K=2 INFERNO_MTP_PROMPT=B INFERNO_MTP_ADAPTIVE=1

# audit run (instrumented binary; audit events/host timers inflate the wall)
stamp "audit b k=2"
timeout 420 env $COMMON INFERNO_MTP_K=2 INFERNO_MTP_PROMPT=B \
  INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_HOST=1 \
  INFERNO_KERNEL_AUDIT_SKIP=70 INFERNO_KERNEL_AUDIT_ORDER=80 \
  "$OUT/audit/mtp_measure" --nocapture \
  > "$OUT/logs/audit_b_k2.log" 2>&1
echo "audit exit=$?"
grep -E "kernel audit|rank 3 .*prompt=" "$OUT/logs/audit_b_k2.log" | head -80

stamp "session close"
free -m | head -2
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
