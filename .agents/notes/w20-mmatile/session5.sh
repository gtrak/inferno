#!/usr/bin/env bash
# W20-MMATILE session 5: the two perfbench gates the stale-binary guard blocked
# in session 4 (64-step decode ids and the paired decode burst). The tree is
# toggled to each binary's own core stamp - the guard hashes core/ and refuses a
# binary built from a different tree - so `ctl` runs with trunk's three core
# files restored and `arm` with the branch's.
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-20
OUT=/tmp/w20-mmatile
LOGS=$OUT/logs
CTL=$OUT/ctl
ARM=$OUT/arm
PERF=$OUT/perf
MODEL=${HOME}/models/qwen38-flash-next-nvfp4
TRUNK=4e746f5
FILES=(core/src/kernels/gemv.cu core/src/kernels/gemv.zig core/src/model/exec.zig)
mkdir -p "$LOGS" "$PERF"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=${MODEL}"
cd "$ROOT" || exit 1
restore_arm() { cd "$ROOT" && git checkout HEAD -- "${FILES[@]}"; }
restore_ctl() { cd "$ROOT" || return 1; for f in "${FILES[@]}"; do git show "$TRUNK:$f" > "$f"; done; }
trap restore_arm EXIT
sha256sum "$CTL/perfbench" "$ARM/perfbench"
stamp "session5 open git=$(git rev-parse --short HEAD)"

run_ids() {  # $1=bin-dir $2=tag
  timeout 600 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_DECODE_IDS=1 \
    "$1/perfbench" --scenario decode --dense-mode layer-split --context 4096 \
    --steps 64 --samples 6 --warmup 1 --perf-dir "$PERF/$2ids" \
    > "$LOGS/ids_$2.log" 2>&1
  echo "ids_$2 exit=$? $(grep -hE '^decode: median|decode ids' "$LOGS/ids_$2.log" | head -2)"
}
run_burst() {  # $1=bin-dir $2=tag $3=rep
  timeout 600 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_DECODE_IDS=1 \
    "$1/perfbench" --scenario decode --dense-mode layer-split --context 4096 \
    --steps 64 --samples 6 --warmup 1 --perf-dir "$PERF/$2$3" \
    > "$LOGS/burst_$2_$3.log" 2>&1
  echo "burst_$2_$3 exit=$? $(grep -hE '^decode: median' "$LOGS/burst_$2_$3.log" | head -1)"
}

restore_ctl
stamp "ctl: 64-step decode ids"
run_ids "$CTL" ctl
stamp "ctl: decode burst 1"
run_burst "$CTL" ctl 1
stamp "ctl: decode burst 2"
run_burst "$CTL" ctl 2

restore_arm
stamp "arm: 64-step decode ids"
run_ids "$ARM" arm
stamp "arm: decode burst 1"
run_burst "$ARM" arm 1
stamp "arm: decode burst 2"
run_burst "$ARM" arm 2

stamp "session5 close"
git -C "$ROOT" status --porcelain | head -3
