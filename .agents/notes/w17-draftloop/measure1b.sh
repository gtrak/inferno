#!/usr/bin/env bash
set -u -o pipefail
OUT=/tmp/w17-draftloop
MODEL=${HOME}/models/qwen38-flash-next-nvfp4
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=${MODEL} INFERNO_GUARD_BANDS=0 INFERNO_MTP_BURST=64 INFERNO_MTP_WARM=32"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
stamp "session open"
free -m | head -2
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader

run_arm() {
  local tag="$1"; shift
  stamp "clean $tag"
  timeout 420 env $COMMON "$@" "$OUT/clean/mtp_measure" --nocapture \
      > "$OUT/logs/$tag.log" 2>&1
  echo "exit=$?"
  grep -E "prompt=|rounds, mean|draft depth per round" "$OUT/logs/$tag.log" \
      | grep -E '^rank 3' | head -6
}

run_arm b_k1 INFERNO_MTP_K=1 INFERNO_MTP_PROMPT=B
run_arm b_k2 INFERNO_MTP_K=2 INFERNO_MTP_PROMPT=B
run_arm a_k2 INFERNO_MTP_K=2 INFERNO_MTP_PROMPT=A
run_arm a_k1 INFERNO_MTP_K=1 INFERNO_MTP_PROMPT=A
run_arm b_ad INFERNO_MTP_K=2 INFERNO_MTP_PROMPT=B INFERNO_MTP_ADAPTIVE=1

stamp "draft standalone b k=1/k=2"
timeout 300 env $COMMON INFERNO_MTP_K=1 INFERNO_MTP_PROMPT=B \
    "$OUT/clean/mtp_draft" --nocapture > "$OUT/logs/draft_b_k1.log" 2>&1
echo "draft k1 exit=$?"
grep -E 'draft step median' "$OUT/logs/draft_b_k1.log" | tail -1
timeout 300 env $COMMON INFERNO_MTP_K=2 INFERNO_MTP_PROMPT=B \
    "$OUT/clean/mtp_draft" --nocapture > "$OUT/logs/draft_b_k2.log" 2>&1
echo "draft k2 exit=$?"
grep -E 'draft step median' "$OUT/logs/draft_b_k2.log" | tail -1

stamp "session close"
free -m | head -2
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
