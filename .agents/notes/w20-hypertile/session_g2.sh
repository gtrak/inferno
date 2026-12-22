#!/usr/bin/env bash
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-16
OUT=/tmp/w20-hypertile
LOGS=$OUT/logs/session_g2
PERF=$OUT/perf
MODEL=$HOME/models/qwen38-flash-next-nvfp4
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=$MODEL"
cd "$ROOT" || exit 1
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
mkdir -p "$LOGS" "$PERF"
stamp "W20-HYPERTILE session g2 start tree=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
sha256sum $OUT/arm/mtp_verify $OUT/arm/perfbench $OUT/arm/real_determinism $OUT/ctl/mtp_measure $OUT/arm/mtp_measure
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader

stamp "gate: mtp_verify k=3 identity, guard bands on (arm)"
timeout 900 env $COMMON INFERNO_GUARD_BANDS=1 INFERNO_MTP_K=3 \
  INFERNO_MTP_VERIFY_STEPS=24 $OUT/arm/mtp_verify --nocapture > "$LOGS/verify_arm_k3_identity.log" 2>&1
echo "verify_k3_identity exit=$?"
grep -hE "^rank 0: step|test result" "$LOGS/verify_arm_k3_identity.log" | tail -2

stamp "gate: real_determinism 16384 x2 (arm)"
timeout 1200 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 \
  $OUT/arm/real_determinism --nocapture > "$LOGS/det_arm.log" 2>&1
echo "det exit=$?"
grep -hE "ROW-DIGEST|logits values differ|test result" "$LOGS/det_arm.log" | tail -4

run_fam() {
  local label=$1 bin=$2 k=$3 skip=$4
  stamp "family $label k=$k skip=$skip"
  timeout 420 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 \
    INFERNO_LAYER_COST_SKIP=$skip INFERNO_MTP_K=$k INFERNO_MTP_PROMPT=A \
    INFERNO_MTP_WARM=32 INFERNO_MTP_BURST=64 "$bin" --nocapture > "$LOGS/fam_${label}_k${k}.log" 2>&1
  echo "fam_${label}_k${k} exit=$?"
}
run_fam ctl $OUT/ctl/mtp_measure 2 18
run_fam arm $OUT/arm/mtp_measure 2 18
run_fam ctl $OUT/ctl/mtp_measure 0 40
run_fam arm $OUT/arm/mtp_measure 0 40
run_fam ctl $OUT/ctl/mtp_measure 1 22
run_fam arm $OUT/arm/mtp_measure 1 22
run_fam ctl $OUT/ctl/mtp_measure 4 14
run_fam arm $OUT/arm/mtp_measure 4 14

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
run_fam_down arm $OUT/arm/mtp_measure 2 18
run_fam_down ctl $OUT/ctl/mtp_measure 4 14
run_fam_down arm $OUT/arm/mtp_measure 4 14

for i in 1 2; do
  stamp "decode burst C$i"
  timeout 420 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_DECODE_IDS=1 \
    $OUT/ctl/perfbench --scenario decode --dense-mode layer-split --context 4096 \
    --steps 64 --samples 6 --warmup 1 --perf-dir "$PERF" > "$LOGS/decode_ctl_$i.log" 2>&1
  echo "decode_ctl_$i exit=$? $(grep -h 'decode: median' "$LOGS/decode_ctl_$i.log" | head -1)"
  stamp "decode burst A$i"
  timeout 420 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_DECODE_IDS=1 \
    $OUT/arm/perfbench --scenario decode --dense-mode layer-split --context 4096 \
    --steps 64 --samples 6 --warmup 1 --perf-dir "$PERF" > "$LOGS/decode_arm_$i.log" 2>&1
  echo "decode_arm_$i exit=$? $(grep -h 'decode: median' "$LOGS/decode_arm_$i.log" | head -1)"
done

stamp "session g2 close"
free -m | head -2
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
