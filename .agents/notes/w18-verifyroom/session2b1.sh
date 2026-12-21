#!/usr/bin/env bash
# W18-VERIFYROOM session 2b1: paired mtp_verify walls ctl (68010cd) vs arm
# (04adc17: q8 rows shared m3 entries). No builds.
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-16
OUT=/tmp/w18-verifyroom
LOGS=$OUT/logs
CTL=$OUT/ctl
ARM=$OUT/arm
SRC=$OUT/arm_src
MODEL=${HOME}/models/qwen38-flash-next-nvfp4
TRUNK=68010cd9f4e7270d5c9c081903dcc45cd4c58625
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=${MODEL}"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
restore_arm() {
  cd "$ROOT" || return 1
  cp "$SRC/gemv.cu" core/src/kernels/gemv.cu
  cp "$SRC/gemv.zig" core/src/kernels/gemv.zig
}
restore_ctl() {
  cd "$ROOT" || return 1
  git show "$TRUNK:core/src/kernels/gemv.cu" > core/src/kernels/gemv.cu
  git show "$TRUNK:core/src/kernels/gemv.zig" > core/src/kernels/gemv.zig
}
trap restore_arm EXIT
mkdir -p "$LOGS"
cd "$ROOT" || exit 1
restore_arm
stamp "session2b1 open"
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

# k=2 (3 rows) STEPS=96: C-A-A-C
restore_ctl; run_wall "$CTL/mtp_verify" 2 ctl_a 96
restore_arm; run_wall "$ARM/mtp_verify" 2 arm_a 96
run_wall "$ARM/mtp_verify" 2 arm_b 96
restore_ctl; run_wall "$CTL/mtp_verify" 2 ctl_b 96
# k=1 (2 rows) STEPS=48: C-A
run_wall "$CTL/mtp_verify" 1 ctl_a 48
restore_arm; run_wall "$ARM/mtp_verify" 1 arm_a 48
# k=4 (5 rows) STEPS=24: C-A
restore_ctl; run_wall "$CTL/mtp_verify" 4 ctl_a 24
restore_arm; run_wall "$ARM/mtp_verify" 4 arm_a 24

restore_arm
stamp "session2b1 close"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
echo "=== git: $(git rev-parse HEAD) $(git status --porcelain | wc -l) dirty"
