#!/usr/bin/env bash
# W18-VERIFYROOM session 2a: paired tokens=3 verify family/gaps delta on trunk
# 68010cd vs arm 64ea7ca + kernel bit-identity shards.
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-16
OUT=/tmp/w18-verifyroom
LOGS=$OUT/logs
CTL=$OUT/ctl
ARM=$OUT/arm
TESTS=$OUT/tests
SRC=$OUT/arm_src
MODEL=${HOME}/models/qwen38-flash-next-nvfp4
TRUNK=68010cd9f4e7270d5c9c081903d29f37add70a
TRUNK=$(git -C "$ROOT" rev-parse 64ea7ca^)
FILES=(core/src/kernels/gemv.cu core/src/kernels/gemv.zig)
mkdir -p "$LOGS"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
restore_arm() {
  cd "$ROOT" || return 1
  cp "$SRC/gemv.cu" core/src/kernels/gemv.cu
  cp "$SRC/gemv.zig" core/src/kernels/gemv.zig
}
restore_ctl() {
  cd "$ROOT" || return 1
  for f in "${FILES[@]}"; do git show "$TRUNK:$f" > "$f"; done
}
trap restore_arm EXIT
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=${MODEL}"
cd "$ROOT" || exit 1
restore_arm
stamp "session2a open trunk=$TRUNK"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
echo "=== ctl sha"; sha256sum "$CTL"/perfbench "$CTL"/mtp_verify "$CTL"/mtp_measure "$CTL"/real_determinism
echo "=== arm sha"; sha256sum "$ARM"/perfbench "$ARM"/mtp_verify "$ARM"/mtp_measure "$ARM"/real_determinism
echo "=== shards"; sha256sum "$TESTS"/*
echo "=== git: $(git rev-parse HEAD) $(git status --porcelain | wc -l) dirty"

stamp "diag ctl: mtp_verify k=2 STEPS=96 skip=98 family+gaps"
restore_ctl
timeout 600 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_MTP_K=2 \
  INFERNO_MTP_VERIFY_STEPS=96 INFERNO_MTP_VERIFY_DIGEST=0 \
  INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_GAPS=1 \
  INFERNO_LAYER_COST_SKIP=98 \
  "$CTL/mtp_verify" --nocapture > "$LOGS/diag_ctl_s2.log" 2>&1
echo "diag_ctl exit=$?"
restore_arm
stamp "diag arm: mtp_verify k=2 STEPS=96 skip=98 family+gaps"
timeout 600 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_MTP_K=2 \
  INFERNO_MTP_VERIFY_STEPS=96 INFERNO_MTP_VERIFY_DIGEST=0 \
  INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_GAPS=1 \
  INFERNO_LAYER_COST_SKIP=98 \
  "$ARM/mtp_verify" --nocapture > "$LOGS/diag_arm_s2.log" 2>&1
echo "diag_arm exit=$?"
grep -h "layer cost families rank=" "$LOGS/diag_ctl_s2.log" "$LOGS/diag_arm_s2.log"
grep -h "rank 0: step" "$LOGS/diag_ctl_s2.log" | tail -1
grep -h "rank 0: step" "$LOGS/diag_arm_s2.log" | tail -1

stamp "gate: kernel shard gemv (device 2)"
timeout 900 env CUDA_VISIBLE_DEVICES=2 "$TESTS/test_gemv_shard" > "$LOGS/test_gemv_shard.log" 2>&1
echo "test_gemv_shard exit=$? $(tail -1 "$LOGS/test_gemv_shard.log")"
grep -E "shared-band|rows shared|tests passed|FAIL" "$LOGS/test_gemv_shard.log" | head -20

stamp "gate: kernel shard elementwise (device 1)"
timeout 900 env CUDA_VISIBLE_DEVICES=1 "$TESTS/test_elementwise_shard" > "$LOGS/test_elementwise_shard.log" 2>&1
echo "test_elementwise_shard exit=$? $(tail -1 "$LOGS/test_elementwise_shard.log")"
grep -E "hyper mix is bit-identical|tests passed|FAIL" "$LOGS/test_elementwise_shard.log" | head -10

stamp "gate: kernel shard gdn (device 3)"
timeout 900 env CUDA_VISIBLE_DEVICES=3 "$TESTS/test_gdn_shard" > "$LOGS/test_gdn_shard.log" 2>&1
echo "test_gdn_shard exit=$? $(tail -1 "$LOGS/test_gdn_shard.log")"
grep -E "bit-identical|tests passed|FAIL" "$LOGS/test_gdn_shard.log" | head -10

stamp "gate: kernel shard moe (device 0)"
timeout 900 env CUDA_VISIBLE_DEVICES=0 "$TESTS/test_moe_shard" > "$LOGS/test_moe_shard.log" 2>&1
echo "test_moe_shard exit=$? $(tail -1 "$LOGS/test_moe_shard.log")"
grep -E "rows 2, 3, 5 and 9|tests passed|FAIL" "$LOGS/test_moe_shard.log" | head -10

restore_arm
stamp "session2a close"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
echo "=== git: $(git rev-parse HEAD) $(git status --porcelain | wc -l) dirty"
