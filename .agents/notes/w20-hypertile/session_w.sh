#!/usr/bin/env bash
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-16
OUT=/tmp/w20-hypertile
LOGS=$OUT/logs/session_w
MODEL=$HOME/models/qwen38-flash-next-nvfp4
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=$MODEL"
cd "$ROOT" || exit 1
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
mkdir -p "$LOGS"
stamp "W20-HYPERTILE session w start tree=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
sha256sum $OUT/arm/mtp_verify $OUT/ctl/mtp_verify
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader

run_wall() {
  local bin=$1 k=$2 tag=$3 steps=$4
  stamp "mtp_verify wall $tag k=$k steps=$steps"
  timeout 600 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_MTP_K=$k \
    INFERNO_MTP_VERIFY_STEPS=$steps INFERNO_MTP_VERIFY_DIGEST=0 \
    "$bin" --nocapture > "$LOGS/wall_${tag}_k${k}.log" 2>&1
  echo "wall_${tag}_k${k} exit=$? $(grep -h 'mtp verify gate' "$LOGS/wall_${tag}_k${k}.log" | head -1)"
}

# k=2 STEPS=96: three interleaved pairs (C->A, A->C, C->A)
run_wall $OUT/ctl/mtp_verify 2 ctl_f1 96
run_wall $OUT/arm/mtp_verify 2 arm_f1 96
run_wall $OUT/arm/mtp_verify 2 arm_f2 96
run_wall $OUT/ctl/mtp_verify 2 ctl_f2 96
run_wall $OUT/ctl/mtp_verify 2 ctl_f3 96
run_wall $OUT/arm/mtp_verify 2 arm_f3 96
# k=1 STEPS=48 (one pair) and k=4 STEPS=24 (two pairs)
run_wall $OUT/ctl/mtp_verify 1 ctl_f1 48
run_wall $OUT/arm/mtp_verify 1 arm_f1 48
run_wall $OUT/ctl/mtp_verify 4 ctl_f1 24
run_wall $OUT/arm/mtp_verify 4 arm_f1 24
run_wall $OUT/arm/mtp_verify 4 arm_f2 24
run_wall $OUT/ctl/mtp_verify 4 ctl_f2 24

stamp "session w close"
free -m | head -2
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
