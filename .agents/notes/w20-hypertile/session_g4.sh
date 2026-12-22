#!/usr/bin/env bash
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-16
OUT=/tmp/w20-hypertile
LOGS=$OUT/logs/session_g4
MODEL=$HOME/models/qwen38-flash-next-nvfp4
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=$MODEL"
cd "$ROOT" || exit 1
mkdir -p "$LOGS"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
stamp "W20-HYPERTILE session g4: arm2 gates on the tip tree=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
sha256sum $OUT/arm2/mtp_verify
stamp "gate: mtp_verify k=3 identity, guard bands on (arm2)"
timeout 900 env $COMMON INFERNO_GUARD_BANDS=1 INFERNO_MTP_K=3 \
  INFERNO_MTP_VERIFY_STEPS=24 $OUT/arm2/mtp_verify --nocapture > "$LOGS/verify_arm2_k3_identity.log" 2>&1
echo "verify_k3_identity exit=$?"
grep -hE "^rank 0: step|test result" "$LOGS/verify_arm2_k3_identity.log" | tail -2
stamp "gate: real_determinism 16384 x2 (arm2)"
timeout 1200 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 \
  $OUT/arm2/real_determinism --nocapture > "$LOGS/det_arm2.log" 2>&1
echo "det exit=$?"
grep -hE "ROW-DIGEST|logits values differ|test result" "$LOGS/det_arm2.log" | tail -4
stamp "session g4 close"
