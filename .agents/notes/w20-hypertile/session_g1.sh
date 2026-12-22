#!/usr/bin/env bash
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-16
OUT=/tmp/w20-hypertile
LOGS=$OUT/logs/session_g1
MODEL=$HOME/models/qwen38-flash-next-nvfp4
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=$MODEL"
cd "$ROOT" || exit 1
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
mkdir -p "$LOGS"
stamp "W20-HYPERTILE session g1 start tree=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
sha256sum $OUT/arm/mtp_verify $OUT/ctl/mtp_verify $OUT/tests/test_elementwise_shard_arm
free -m | head -2
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader

stamp "kernel bit-identity shard (arm, device 1)"
CUDA_VISIBLE_DEVICES=1 timeout 900 $OUT/tests/test_elementwise_shard_arm > "$LOGS/shard_arm.log" 2>&1
echo "shard arm exit=$?"
tail -30 "$LOGS/shard_arm.log" | grep -E "hyper mix|hc8 rows|test result|FAIL|passed|failed" | tail -20

stamp "host lib (slot-16)"
env -u INFERNO_GPU_WAIT timeout 600 cargo test --release -p inferno-host --lib > "$LOGS/host_lib.log" 2>&1
echo "host-lib exit=$?"
grep -E "^test result" "$LOGS/host_lib.log"

if ! grep -q "All .* tests passed\|OK" "$LOGS/shard_arm.log"; then
  echo "SHARD FAILED - stopping before model runs"
  stamp "session g1 abort"
  exit 3
fi

stamp "family table arm k=2 (rows 3)"
timeout 900 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_MTP_K=2 \
  INFERNO_MTP_VERIFY_STEPS=96 INFERNO_MTP_VERIFY_DIGEST=0 \
  INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_GAPS=1 \
  INFERNO_LAYER_COST_SKIP=98 $OUT/arm/mtp_verify --nocapture > "$LOGS/fam_arm_k2.log" 2>&1
echo "fam_arm_k2 exit=$?"
grep -hE "layer cost families rank=|recorded forward" "$LOGS/fam_arm_k2.log" | head -20

stamp "family table ctl k=2 (rows 3)"
timeout 900 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_MTP_K=2 \
  INFERNO_MTP_VERIFY_STEPS=96 INFERNO_MTP_VERIFY_DIGEST=0 \
  INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_GAPS=1 \
  INFERNO_LAYER_COST_SKIP=98 $OUT/ctl/mtp_verify --nocapture > "$LOGS/fam_ctl_k2.log" 2>&1
echo "fam_ctl_k2 exit=$?"
echo "fam_ctl_k2 exit=$?"

stamp "session g1 close"
free -m | head -2
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader

stamp "bench_up re-run (fixed fmaf epilogue, 16 cold matrices, 30 reps)"
CUDA_VISIBLE_DEVICES=0 timeout 120 /tmp/w20-hypertile/bench_up 30 > "$LOGS/bench_up_run.log" 2>&1
echo "bench_up exit=$?"
cat "$LOGS/bench_up_run.log" | tail -22
