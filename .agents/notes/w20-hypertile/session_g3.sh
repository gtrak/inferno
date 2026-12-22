#!/usr/bin/env bash
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-16
OUT=/tmp/w20-hypertile
LOGS=$OUT/logs/session_g3
MODEL=$HOME/models/qwen38-flash-next-nvfp4
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=$MODEL"
cd "$ROOT" || exit 1
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
mkdir -p "$LOGS"
stamp "W20-HYPERTILE session g3 (hc8 staged-inject fix) tree=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
sha256sum $OUT/arm2/mtp_verify $OUT/arm2/mtp_measure $OUT/ctl/mtp_verify $OUT/ctl/mtp_measure
free -m | head -2
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader

stamp "bench_hc8_engine (engine kernel with/without inject vs generic rows)"
CUDA_VISIBLE_DEVICES=0 timeout 120 $OUT/bench_hc8_engine 40 > "$LOGS/bench_hc8_engine.log" 2>&1
echo "bench_hc8_engine exit=$?"
cat "$LOGS/bench_hc8_engine.log"

stamp "kernel bit-identity shard (arm2, device 1)"
CUDA_VISIBLE_DEVICES=1 timeout 900 $OUT/tests/test_elementwise_shard_arm2 > "$LOGS/shard_arm2.log" 2>&1
echo "shard arm2 exit=$?"
grep -E "hyper mix rows|hc8 rows|All .* tests passed|FAIL" "$LOGS/shard_arm2.log" | tail -12

run_fam_down() {
  local label=$1 bin=$2 k=$3 skip=$4
  stamp "family $label k=$k skip=$skip hc8=down"
  timeout 420 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_HYPER_HC8=down \
    INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=$skip \
    INFERNO_MTP_K=$k INFERNO_MTP_PROMPT=A INFERNO_MTP_WARM=32 INFERNO_MTP_BURST=64 \
    "$bin" --nocapture > "$LOGS/famdown_${label}_k${k}.log" 2>&1
  echo "famdown_${label}_k${k} exit=$?"
}
run_fam_down ctl $OUT/ctl/mtp_measure 2 18
run_fam_down arm $OUT/arm2/mtp_measure 2 18
run_fam_down ctl $OUT/ctl/mtp_measure 4 14
run_fam_down arm $OUT/arm2/mtp_measure 4 14

run_wall_hc8() {
  local bin=$1 k=$2 tag=$3 steps=$4
  stamp "mtp_verify hc8=down wall $tag k=$k"
  timeout 600 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_HYPER_HC8=down INFERNO_MTP_K=$k \
    INFERNO_MTP_VERIFY_STEPS=$steps INFERNO_MTP_VERIFY_DIGEST=0 \
    "$bin" --nocapture > "$LOGS/wallhc8_${tag}_k${k}.log" 2>&1
  echo "wallhc8_${tag}_k${k} exit=$? $(grep -h 'mtp verify gate' "$LOGS/wallhc8_${tag}_k${k}.log" | head -1)"
}
run_wall_hc8 $OUT/ctl/mtp_verify 2 ctl_f1 96
run_wall_hc8 $OUT/arm2/mtp_verify 2 arm_f1 96
run_wall_hc8 $OUT/ctl/mtp_verify 4 ctl_f1 24
run_wall_hc8 $OUT/arm2/mtp_verify 4 arm_f1 24

stamp "session g3 close"
free -m | head -2
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
