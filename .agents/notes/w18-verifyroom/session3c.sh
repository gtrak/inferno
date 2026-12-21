#!/usr/bin/env bash
# W18-VERIFYROOM session 3c: final arm gates - mtp_verify k=3 identity with
# guard bands on, real_determinism 16384 x2, paired decode burst ctl vs arm.
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-16
OUT=/tmp/w18-verifyroom
LOGS=$OUT/logs
CTL=$OUT/ctl
ARM=$OUT/arm
SRC=$OUT/arm_src
PERF=$OUT/perf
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
mkdir -p "$LOGS" "$PERF"
cd "$ROOT" || exit 1
restore_arm
stamp "session3c open trunk=$TRUNK"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
sha256sum "$CTL/perfbench" "$ARM/perfbench" "$ARM/mtp_verify" "$ARM/real_determinism" "$ARM/mtp_measure"
echo "=== git: $(git rev-parse HEAD) $(git status --porcelain | wc -l) dirty"

stamp "gate: mtp_verify k=3 identity, guard bands on (arm2)"
timeout 900 env $COMMON INFERNO_GUARD_BANDS=1 INFERNO_MTP_K=3 INFERNO_MTP_VERIFY_STEPS=24 \
  "$ARM/mtp_verify" --nocapture > "$LOGS/verify_arm_k3_identity2.log" 2>&1
echo "verify_k3_identity exit=$?"
grep -E "^rank 0: step|test result" "$LOGS/verify_arm_k3_identity2.log" | tail -2

stamp "gate: real_determinism 16384 x2 (arm2)"
timeout 1200 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 \
  "$ARM/real_determinism" --nocapture > "$LOGS/det_arm2.log" 2>&1
echo "det exit=$?"
grep -E "ROW-DIGEST|logits values differ|test result" "$LOGS/det_arm2.log" | tail -4

for i in 1 2; do
  restore_ctl
  stamp "decode burst C$i"
  timeout 400 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_DECODE_IDS=1 \
    "$CTL/perfbench" --scenario decode --dense-mode layer-split --context 4096 \
    --steps 64 --samples 6 --warmup 1 --perf-dir "$PERF" > "$LOGS/decode_ctl_f$i.log" 2>&1
  echo "decode_ctl_f$i exit=$? $(grep -h 'decode: median' "$LOGS/decode_ctl_f$i.log" | head -1)"
  restore_arm
  stamp "decode burst A$i"
  timeout 400 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_DECODE_IDS=1 \
    "$ARM/perfbench" --scenario decode --dense-mode layer-split --context 4096 \
    --steps 64 --samples 6 --warmup 1 --perf-dir "$PERF" > "$LOGS/decode_arm_f$i.log" 2>&1
  echo "decode_arm_f$i exit=$? $(grep -h 'decode: median' "$LOGS/decode_arm_f$i.log" | head -1)"
done

restore_arm
stamp "session3c close"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
echo "=== git: $(git rev-parse HEAD) $(git status --porcelain | wc -l) dirty"
