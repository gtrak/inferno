#!/usr/bin/env bash
# W18-VERIFYROOM session 3b: paired mtp_verify walls ctl (68010cd) vs final arm
# (abb331d: items 1+2+3). No builds.
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-16
OUT=/tmp/w18-verifyroom
LOGS=$OUT/logs
CTL=$OUT/ctl
ARM=$OUT/arm
SRC=$OUT/arm_src
MODEL=${HOME}/models/qwen38-flash-next-nvfp4
TRUNK=$(git -C "$ROOT" rev-parse 04adc17~2)
FILES=(core/src/kernels/gemv.cu core/src/kernels/gemv.zig core/src/kernels/elementwise.cu core/src/kernels/elementwise.zig core/src/model/exec.zig)
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=${MODEL}"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
restore_arm() {
  cd "$ROOT" || return 1
  for f in "${FILES[@]}"; do cp "$SRC/$(basename "$f")" "$f"; done
}
restore_ctl() {
  cd "$ROOT" || return 1
  for f in "${FILES[@]}"; do git show "$TRUNK:$f" > "$f"; done
}
trap restore_arm EXIT
mkdir -p "$LOGS"
cd "$ROOT" || exit 1
restore_arm
stamp "session3b open trunk=$TRUNK"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
sha256sum "$CTL/mtp_verify" "$ARM/mtp_verify"
echo "=== git: $(git rev-parse HEAD) $(git status --porcelain | wc -l) dirty"

run_wall() {
  local bin=$1 k=$2 tag=$3 steps=$4
  stamp "mtp_verify wall $tag k=$k steps=$steps"
  timeout 600 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_MTP_K=$k \
    INFERNO_MTP_VERIFY_STEPS=$steps INFERNO_MTP_VERIFY_DIGEST=0 \
    "$bin" --nocapture > "$LOGS/wall_${tag}_k${k}.log" 2>&1
  echo "wall_${tag}_k${k} exit=$? $(grep -h 'mtp verify gate' "$LOGS/wall_${tag}_k${k}.log" | head -1)"
}

# k=2 STEPS=96: C1-A1 (C->A), A2-C2 (A->C), C3-A3 (C->A)
restore_ctl; run_wall "$CTL/mtp_verify" 2 ctl_f1 96
restore_arm; run_wall "$ARM/mtp_verify" 2 arm_f1 96
run_wall "$ARM/mtp_verify" 2 arm_f2 96
restore_ctl; run_wall "$CTL/mtp_verify" 2 ctl_f2 96
run_wall "$CTL/mtp_verify" 2 ctl_f3 96
restore_arm; run_wall "$ARM/mtp_verify" 2 arm_f3 96
# k=1 STEPS=48: C-A
restore_ctl; run_wall "$CTL/mtp_verify" 1 ctl_f1 48
restore_arm; run_wall "$ARM/mtp_verify" 1 arm_f1 48
# k=4 STEPS=24: C-A
restore_ctl; run_wall "$CTL/mtp_verify" 4 ctl_f1 24
restore_arm; run_wall "$ARM/mtp_verify" 4 arm_f1 24

restore_arm
stamp "session3b close"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
echo "=== git: $(git rev-parse HEAD) $(git status --porcelain | wc -l) dirty"
