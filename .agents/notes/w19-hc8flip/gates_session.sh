#!/usr/bin/env bash
# W19-HC8FLIP gates + paired speed session: ONE tools/gpu-lock.sh acquisition.
# Runs on the committed tree (no builds, no commits in the session).
#   1. 4-chunk T=66 smoke, INFERNO_HYPER_HC8=off -> must equal recorded rows-brn
#   2. 4-chunk T=66 smoke, default env (flipped = down) -> first 4 chunks of rows-brn-down
#   3. real_determinism 16,384 x2, default env (record the flipped digest)
#   4. real_determinism 16,384 x2, INFERNO_HYPER_HC8=off (old digest dc85c99fe0092e4d)
#   5. paired 64-step decode bursts, 2 interleaved pairs (ctl = off, arm = default), ids on
#   6. mtp_verify identity k=3, guard bands ON, default env
#   7. paired mtp_verify verify walls k=1/2/4, STEPS=96, DIGEST=0, 3 interleaved pairs
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-15
cd "$ROOT" || exit 1
if [ "${GPU_LOCK_HELD:-0}" != "1" ]; then
  echo "gates_session: GPU_LOCK_HELD is not 1; run under tools/gpu-lock.sh" >&2
  exit 67
fi
MODEL="$HOME/models/qwen38-flash-next-nvfp4"
BASE=/home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld
N="$ROOT/.agents/notes/w19-hc8flip"
OUT=/tmp/w19-hc8flip
BIN="$OUT/bin"
mkdir -p "$OUT/logs" "$OUT/perf" "$OUT/kld-smoke-off" "$OUT/kld-smoke-default"
rm -rf "$OUT"/kld-smoke-off/* "$OUT"/kld-smoke-default/*

stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
meminfo() {
  grep -E '^(MemTotal|MemFree|Buffers|Cached|MemAvailable):' /proc/meminfo | tr '\n' ' '
  echo
}
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=$MODEL INFERNO_GUARD_BANDS=0"

echo "=== W19-HC8FLIP gates batch start $(date -u +%FT%TZ)"
echo "=== tree $(git rev-parse HEAD) status_lines=$(git status --porcelain | wc -l) load=$(cat /proc/loadavg)"
sha256sum "$BIN/qualitygate" "$BIN/perfbench" "$BIN/mtp_verify" "$BIN/real_determinism"
free -m | head -2
meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader

echo
echo "=== 1. smoke: INFERNO_HYPER_HC8=off, 4 chunks $(date -u +%FT%TZ)"
timeout 1800 env $COMMON INFERNO_HYPER_HC8=off "$BIN/qualitygate" \
  --base "$BASE" --chunks 4 --kld-t 66 \
  --out "$OUT/kld-smoke-off" > "$OUT/logs/smoke-off.log" 2>&1
echo "smoke-off exit=$?"
grep -E "^KLD mean|^AT OR|^BELOW|^wall " "$OUT/logs/smoke-off.log" | tail -3
python3 "$ROOT/.agents/notes/w19-optset/compare_smoke.py" off-hc8 \
  "$OUT/kld-smoke-off/rows.tsv" \
  "$ROOT/.agents/notes/w19-optset/recorded/rows-brn.tsv.gz"

echo
echo "=== 2. smoke: default env (hc8 down), 4 chunks $(date -u +%FT%TZ)"
timeout 1800 env $COMMON "$BIN/qualitygate" \
  --base "$BASE" --chunks 4 --kld-t 66 \
  --out "$OUT/kld-smoke-default" > "$OUT/logs/smoke-default.log" 2>&1
echo "smoke-default exit=$?"
grep -E "^KLD mean|^AT OR|^BELOW|^wall " "$OUT/logs/smoke-default.log" | tail -3
python3 "$ROOT/.agents/notes/w19-optset/compare_smoke.py" default-hc8 \
  "$OUT/kld-smoke-default/rows.tsv" \
  "$ROOT/.agents/notes/w19-optset/rows-brn-down.tsv.gz"

echo
echo "=== 3. real_determinism 16384 x2, default env (flipped) $(date -u +%FT%TZ)"
timeout 1800 env INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR="$MODEL" \
  INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 \
  "$BIN/real_determinism" --nocapture > "$OUT/logs/det-default.log" 2>&1
echo "det-default exit=$?"
grep -E "ROW-DIGEST|differ|test result|FAIL|error:" "$OUT/logs/det-default.log" | tail -6

echo
echo "=== 4. real_determinism 16384 x2, INFERNO_HYPER_HC8=off $(date -u +%FT%TZ)"
timeout 1800 env INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR="$MODEL" \
  INFERNO_HYPER_HC8=off INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 \
  "$BIN/real_determinism" --nocapture > "$OUT/logs/det-off.log" 2>&1
echo "det-off exit=$?"
grep -E "ROW-DIGEST|differ|test result|FAIL|error:" "$OUT/logs/det-off.log" | tail -6

echo
echo "=== 5. paired decode bursts (64 steps, 6 samples + 1 warmup, ids on) $(date -u +%FT%TZ)"
burst() {
  local name="$1"; shift
  stamp "decode $name"
  meminfo
  timeout 900 env $COMMON INFERNO_DECODE_IDS=1 "$@" "$BIN/perfbench" \
    --scenario decode --dense-mode layer-split --context 4096 --steps 64 \
    --samples 6 --warmup 1 --perf-dir "$OUT/perf" > "$OUT/logs/decode-$name.log" 2>&1
  echo "decode $name exit=$?"
  grep -E "^decode: median|whole forward|Void|refus|error:" \
    "$OUT/logs/decode-$name.log" | cut -c1-300 | tail -3
  grep -c "^decode ids (65):" "$OUT/logs/decode-$name.log" | sed 's/^/  ids64 lines=/'
}
burst ctl1 INFERNO_HYPER_HC8=off
burst arm1
burst ctl2 INFERNO_HYPER_HC8=off
burst arm2

echo
echo "=== 6. mtp_verify identity k=3, guard bands ON, default env $(date -u +%FT%TZ)"
timeout 1200 env INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR="$MODEL" INFERNO_GUARD_BANDS=1 \
  INFERNO_MTP_K=3 INFERNO_MTP_VERIFY_STEPS=24 \
  "$BIN/mtp_verify" --nocapture > "$OUT/logs/verify-identity-k3.log" 2>&1
echo "verify-identity-k3 exit=$?"
grep -E "^rank [0-3]: step|test result|FAIL|error:" \
  "$OUT/logs/verify-identity-k3.log" | cut -c1-260 | tail -6

echo
echo "=== 7. paired mtp_verify walls k=1/2/4, STEPS=96, DIGEST=0, 3 interleaved pairs $(date -u +%FT%TZ)"
verify() {
  local name="$1" k="$2"; shift 2
  stamp "verify $name k=$k"
  meminfo
  timeout 1200 env $COMMON INFERNO_MTP_K="$k" INFERNO_MTP_VERIFY_STEPS=96 \
    INFERNO_MTP_VERIFY_DIGEST=0 "$@" "$BIN/mtp_verify" --nocapture \
    > "$OUT/logs/verify-$name-k$k.log" 2>&1
  echo "verify $name k=$k exit=$?"
  grep -E "^rank 0: step|test result|FAIL|error:" \
    "$OUT/logs/verify-$name-k$k.log" | cut -c1-260 | tail -3
}
for k in 1 2 4; do
  for p in 1 2 3; do
    verify "ctl-p$p" "$k" INFERNO_HYPER_HC8=off
    verify "arm-p$p" "$k"
  done
done

echo
echo "=== W19-HC8FLIP gates batch done $(date -u +%FT%TZ) load=$(cut -d' ' -f1-3 /proc/loadavg)"
free -m | head -2
meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
