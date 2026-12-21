#!/usr/bin/env bash
# W18-VERIFYROOM session 3a: bit-identity shards for arm2 (items 2+3) and the
# paired tokens=3 verify family/gaps delta arm1(04adc17) -> arm2.
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-16
OUT=/tmp/w18-verifyroom
LOGS=$OUT/logs
CTL=$OUT/ctl
ARM=$OUT/arm
ARM1=$OUT/arm1
TESTS=$OUT/tests
SRC=$OUT/arm_src
MODEL=${HOME}/models/qwen38-flash-next-nvfp4
TRUNK=$(git -C "$ROOT" rev-parse 64ea7ca^)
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
restore_trunk_plus_item1() {
  # arm1 = trunk + gemv.cu/gemv.zig m3 entries (commit 04adc17): restore everything
  # else to trunk and put the item1 gemv files in place from ARM1_SRC.
  cd "$ROOT" || return 1
  restore_ctl
  cp "$ARM1_SRC/gemv.cu" core/src/kernels/gemv.cu
  cp "$ARM1_SRC/gemv.zig" core/src/kernels/gemv.zig
}
trap restore_arm EXIT
mkdir -p "$LOGS"
cd "$ROOT" || exit 1
restore_arm
stamp "session3a open trunk=$TRUNK"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
sha256sum "$CTL/mtp_verify" "$ARM1/mtp_verify" "$ARM/mtp_verify"
sha256sum "$TESTS/test_gemv_shard" "$TESTS/test_elementwise_shard"
echo "=== git: $(git rev-parse HEAD) $(git status --porcelain | wc -l) dirty"

stamp "gate: gemv shard (device 2)"
timeout 900 env CUDA_VISIBLE_DEVICES=2 "$TESTS/test_gemv_shard" > "$LOGS/test_gemv_shard3.log" 2>&1
echo "gemv exit=$? $(tail -1 "$LOGS/test_gemv_shard3.log")"
grep -E "shared-band bf16 rows|rows2 f32x|words differ|45 passed" "$LOGS/test_gemv_shard3.log" | tail -12

stamp "gate: elementwise shard (device 1)"
timeout 900 env CUDA_VISIBLE_DEVICES=1 "$TESTS/test_elementwise_shard" > "$LOGS/test_elementwise_shard3.log" 2>&1
echo "elementwise exit=$? $(tail -1 "$LOGS/test_elementwise_shard3.log")"
grep -E "hyper mix rows=3|All 30 tests passed|FAIL" "$LOGS/test_elementwise_shard3.log" | head -8

stamp "diag arm1: mtp_verify k=2 STEPS=96 skip=98 family+gaps (item1 only)"
# arm1 sources are the item1 commit; restore tree to trunk + item1 so the
# fingerprint matches the arm1 binary.
restore_ctl
git show 04adc17:core/src/kernels/gemv.cu > core/src/kernels/gemv.cu
git show 04adc17:core/src/kernels/gemv.zig > core/src/kernels/gemv.zig
timeout 600 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_MTP_K=2 \
  INFERNO_MTP_VERIFY_STEPS=96 INFERNO_MTP_VERIFY_DIGEST=0 \
  INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_GAPS=1 \
  INFERNO_LAYER_COST_SKIP=98 \
  "$ARM1/mtp_verify" --nocapture > "$LOGS/diag_arm1_s3.log" 2>&1
echo "diag_arm1 exit=$?"
restore_arm
stamp "diag arm2: mtp_verify k=2 STEPS=96 skip=98 family+gaps (items 1+2+3)"
timeout 600 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_MTP_K=2 \
  INFERNO_MTP_VERIFY_STEPS=96 INFERNO_MTP_VERIFY_DIGEST=0 \
  INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_GAPS=1 \
  INFERNO_LAYER_COST_SKIP=98 \
  "$ARM/mtp_verify" --nocapture > "$LOGS/diag_arm2_s3.log" 2>&1
echo "diag_arm2 exit=$?"
grep -h "rank 0: step" "$LOGS/diag_arm1_s3.log" | tail -1
grep -h "rank 0: step" "$LOGS/diag_arm2_s3.log" | tail -1

restore_arm
stamp "session3a close"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
echo "=== git: $(git rev-parse HEAD) $(git status --porcelain | wc -l) dirty"
