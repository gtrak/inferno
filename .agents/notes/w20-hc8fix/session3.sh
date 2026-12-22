#!/usr/bin/env bash
# W20-HC8FIX session C: the gates on the fixed tree (ONE gpu-lock acquisition,
# no builds). Everything runs on the candidate arm `INFERNO_HYPER_HC8=down`
# (model + draft) beside the shipped `off` control.
#   1. mtp_verify identity k=3, guard bands ON, digests ON, candidate arm.
#   2. real_determinism 16,384 x2, candidate arm and `off` control.
#   3. 64-step decode ids, candidate arm and `off` control.
#   4. zig build test-gpu-support (the device shard with the pre-existing
#      trunk failure; compared against W19's 157/162 signature).
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-15
cd "$ROOT" || exit 1
if [ "${GPU_LOCK_HELD:-0}" != "1" ]; then
  echo "session3: GPU_LOCK_HELD is not 1; run under tools/gpu-lock.sh" >&2
  exit 67
fi
MODEL="$HOME/models/qwen38-flash-next-nvfp4"
OUT=/tmp/w20-hc8fix
BIN="$OUT/bin"
mkdir -p "$OUT/logs" "$OUT/perf"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
meminfo() { grep -E '^(MemTotal|MemFree|Buffers|Cached|MemAvailable):' /proc/meminfo | tr '\n' ' '; echo; }
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=$MODEL"
CTL="INFERNO_HYPER_HC8=off"
DD="INFERNO_HYPER_HC8=down"

echo "=== W20-HC8FIX session C start $(date -u +%FT%TZ)"
echo "=== tree $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) load=$(cat /proc/loadavg)"
sha256sum "$BIN/mtp_verify" "$BIN/real_determinism" "$BIN/perfbench"
free -m | head -2; meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader

stamp "identity k=3, guard bands ON, digests ON, candidate arm"
timeout 900 env $COMMON INFERNO_MTP_K=3 INFERNO_MTP_VERIFY_STEPS=24 $DD \
  "$BIN/mtp_verify" --nocapture > "$OUT/logs/identity-k3-down.log" 2>&1
echo "identity-k3-down exit=$?"
grep -hE "rank 0: step|test result|passed|failed" "$OUT/logs/identity-k3-down.log" | tail -3

stamp "real_determinism 16,384 x2, candidate arm"
timeout 1800 env $COMMON $DD "$BIN/real_determinism" --nocapture \
  > "$OUT/logs/det-down.log" 2>&1
echo "det-down exit=$?"
grep -hE "ROW-DIGEST|differ|test result" "$OUT/logs/det-down.log" | tail -4

stamp "real_determinism 16,384 x2, off control"
timeout 1800 env $COMMON $CTL "$BIN/real_determinism" --nocapture \
  > "$OUT/logs/det-off.log" 2>&1
echo "det-off exit=$?"
grep -hE "ROW-DIGEST|differ|test result" "$OUT/logs/det-off.log" | tail -4

for arm in ctl down; do
  if [ "$arm" = ctl ]; then env_arm="$CTL"; else env_arm="$DD"; fi
  stamp "64-step decode ids ($arm)"
  timeout 900 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_DECODE_IDS=1 $env_arm \
    "$BIN/perfbench" --scenario decode --dense-mode layer-split --context 4096 \
    --steps 64 --samples 6 --warmup 1 --perf-dir "$OUT/perf" \
    > "$OUT/logs/ids-$arm.log" 2>&1
  echo "ids-$arm exit=$?"
  grep -E "decode: median|whole forward" "$OUT/logs/ids-$arm.log" | tail -2
  grep -c "decode ids (65)" "$OUT/logs/ids-$arm.log"
done

stamp "test-gpu-support"
timeout 2400 env CUDA_VISIBLE_DEVICES=3 INFERNO_MODEL_DIR=$MODEL \
  zig build test-gpu-support --build-file core/build.zig \
  > "$OUT/logs/test-gpu-support.log" 2>&1
echo "test-gpu-support exit=$?"
grep -E "tests passed|failed|error:" "$OUT/logs/test-gpu-support.log" | tail -5

stamp "session C close"
free -m | head -2; meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
echo "=== tree $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
