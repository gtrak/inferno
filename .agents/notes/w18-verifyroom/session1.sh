#!/usr/bin/env bash
# W18-VERIFYROOM session 1: fresh tokens=3 verify forward room table on trunk
# 68010cd (control binary, built before the lock; no build in this session).
set -u -o pipefail
OUT=/tmp/w18-verifyroom
LOGS=$OUT/logs
CTL=$OUT/ctl
MODEL=${HOME}/models/qwen38-flash-next-nvfp4
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=${MODEL}"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
mkdir -p "$LOGS"
cd /home/gary/dev/inferno/.agents/worktrees/slot-16 || exit 1

stamp "session1 open"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
echo "=== ctl sha"; sha256sum "$CTL"/perfbench "$CTL"/mtp_verify "$CTL"/mtp_measure "$CTL"/real_determinism
echo "=== git: $(git rev-parse HEAD) $(git status --porcelain | wc -l) dirty"

stamp "fresh tokens=3 verify table: mtp_verify k=2 STEPS=96 skip=98 family+gaps (ctl)"
timeout 600 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_MTP_K=2 \
  INFERNO_MTP_VERIFY_STEPS=96 INFERNO_MTP_VERIFY_DIGEST=0 \
  INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_GAPS=1 \
  INFERNO_LAYER_COST_SKIP=98 \
  "$CTL/mtp_verify" --nocapture > "$LOGS/diag_ctl_k2.log" 2>&1
echo "diag exit=$?"
grep -h "layer cost families rank=" "$LOGS/diag_ctl_k2.log"
grep -h "rank 0: step" "$LOGS/diag_ctl_k2.log" | tail -1
grep -h "layer gap rank=0 pairs=" "$LOGS/diag_ctl_k2.log" | head -2

stamp "session1 close"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
echo "=== git: $(git rev-parse HEAD) $(git status --porcelain | wc -l) dirty"
