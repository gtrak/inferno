#!/usr/bin/env bash
# W19-OPTSET measurement batch: ONE tools/gpu-lock.sh acquisition.
#
# Runs on the committed tree (no builds, no commits):
#   1. smoke: default (B-RN) 4 chunks vs recorded rows-brn first 1020 rows
#   2. smoke: B-RN off (INFERNO_Q8_SCALES_F16=0) 4 chunks vs rows-ctl first 1020
#   3. T=66 100-chunk ARM A: B-RN + INFERNO_HYPER_HC8=both
#   4. T=66 100-chunk ARM B: B-RN + INFERNO_HYPER_HC8=down
#   5. paired decode bursts (64 steps, 6 samples + 1 warm-up): ctl, A, B, ctl2
#   6. mtp_verify verify walls k=1/2/4, STEPS=96, DIGEST=0: ctl, A, B each k
#   7. default digest x2 (16,384): expect dc85c99fe0092e4d
#   8. optional ARM C (RUN_C=1): B-RN off + INFERNO_HYPER_HC8=both, 100 chunks
#
# Prediction and decision table: prediction.md (committed before this runs).
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-15
cd "$ROOT" || exit 1
if [ "${GPU_LOCK_HELD:-0}" != "1" ]; then
  echo "batch: GPU_LOCK_HELD is not 1; run under tools/gpu-lock.sh" >&2
  exit 67
fi
MODEL="$HOME/models/qwen38-flash-next-nvfp4"
BASE=/home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld
N="$ROOT/.agents/notes/w19-optset"
OUT=/tmp/w19-optset
BIN="$OUT/bin"
RUN_C="${RUN_C:-1}"
mkdir -p "$N" "$OUT/perf" "$BIN"
rm -rf "$OUT"/kldT66-* "$OUT"/kld-brn-both "$OUT"/kld-brn-down "$OUT"/kld-f32-both

stamp() {
  echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"
}
meminfo() {
  grep -E '^(MemTotal|MemFree|Buffers|Cached|MemAvailable):' /proc/meminfo | tr '\n' ' '
  echo
}

COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=$MODEL INFERNO_GUARD_BANDS=0"

echo "=== W19-OPTSET batch start $(date -u +%FT%TZ)"
echo "=== tree $(git rev-parse HEAD) status_lines=$(git status --porcelain | wc -l) load=$(cut -d' ' -f1-3 /proc/loadavg)"
sha256sum target/release/qualitygate target/release/perfbench "$BIN/mtp_verify" "$BIN/real_determinism"
free -m | head -2
meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader

run_qg() {
  local label="$1" outname="$2"; shift 2
  stamp "qualitygate $label"
  meminfo
  timeout 5400 env $COMMON "$@" ./target/release/qualitygate \
    --base "$BASE" --chunks 100 --kld-t 66 \
    --out "$OUT/$outname" > "$N/kld-$label.log" 2>&1
  local rc=$?
  echo "qualitygate $label exit=$rc $(date -u +%FT%TZ)"
  grep -E "^KLD mean|^PPL |same top-1|^KLD median|^AT OR|^BELOW|^wall |outside|inside" \
    "$N/kld-$label.log" | tail -6
  if [ "$rc" -eq 0 ]; then
    gzip -c "$OUT/$outname/rows.tsv" > "$N/rows-$label.tsv.gz"
    echo "rows-$label.tsv.gz md5 $(gzip -dc "$N/rows-$label.tsv.gz" | md5sum | cut -d' ' -f1) bytes $(gzip -dc "$N/rows-$label.tsv.gz" | wc -c)"
  fi
}

echo
echo "=== 1. smoke: default (B-RN) 4 chunks $(date -u +%FT%TZ)"
timeout 1800 env $COMMON ./target/release/qualitygate \
  --base "$BASE" --chunks 4 --kld-t 66 \
  --out "$OUT/kld-smoke-brn" > "$N/smoke-brn.log" 2>&1
echo "smoke-brn exit=$?"
grep -E "^KLD mean|^AT OR|^BELOW|^wall " "$N/smoke-brn.log" | tail -3
python3 "$N/compare_smoke.py" default-brn "$OUT/kld-smoke-brn/rows.tsv" \
  "$N/recorded/rows-brn.tsv.gz"

echo
echo "=== 2. smoke: B-RN off (INFERNO_Q8_SCALES_F16=0) 4 chunks $(date -u +%FT%TZ)"
timeout 1800 env $COMMON INFERNO_Q8_SCALES_F16=0 ./target/release/qualitygate \
  --base "$BASE" --chunks 4 --kld-t 66 \
  --out "$OUT/kld-smoke-f32" > "$N/smoke-f32.log" 2>&1
echo "smoke-f32 exit=$?"
grep -E "^KLD mean|^AT OR|^BELOW|^wall " "$N/smoke-f32.log" | tail -3
python3 "$N/compare_smoke.py" f32-ctl "$OUT/kld-smoke-f32/rows.tsv" \
  "$N/recorded/rows-ctl.tsv.gz"

echo
echo "=== 3. ARM A: B-RN + hc8 both, T=66 100 chunks $(date -u +%FT%TZ)"
run_qg brn-both kldT66-brn-both INFERNO_HYPER_HC8=both

echo
echo "=== 4. ARM B: B-RN + hc8 down, T=66 100 chunks $(date -u +%FT%TZ)"
run_qg brn-down kldT66-brn-down INFERNO_HYPER_HC8=down

echo
echo "=== 5. paired decode bursts (64 steps, 6 samples + 1 warmup) $(date -u +%FT%TZ)"
burst() {
  local name="$1"; shift
  stamp "decode $name"
  meminfo
  timeout 900 env $COMMON INFERNO_DECODE_IDS=1 "$@" ./target/release/perfbench \
    --scenario decode --dense-mode layer-split --context 4096 --steps 64 \
    --samples 6 --warmup 1 --perf-dir "$OUT/perf" > "$N/decode-$name.log" 2>&1
  echo "decode $name exit=$?"
  grep -E "^decode: median|whole forward|decode ids|Void|refus|error:" \
    "$N/decode-$name.log" | cut -c1-300 | tail -4
}
burst control
burst both INFERNO_HYPER_HC8=both
burst down INFERNO_HYPER_HC8=down
burst control2

echo
echo "=== 6. mtp_verify walls k=1/2/4, STEPS=96, DIGEST=0 $(date -u +%FT%TZ)"
verify() {
  local name="$1" k="$2"; shift 2
  stamp "mtp_verify $name k=$k"
  meminfo
  timeout 1200 env $COMMON INFERNO_MTP_K="$k" INFERNO_MTP_VERIFY_STEPS=96 \
    INFERNO_MTP_VERIFY_DIGEST=0 "$@" "$BIN/mtp_verify" --nocapture \
    > "$N/verify-$name-k$k.log" 2>&1
  echo "verify $name k=$k exit=$?"
  grep -E "^rank 0: step|verify .* rows|test result|FAIL|error:" \
    "$N/verify-$name-k$k.log" | cut -c1-260 | tail -4
}
for k in 1 2 4; do
  verify ctl "$k"
  verify both "$k" INFERNO_HYPER_HC8=both
  verify down "$k" INFERNO_HYPER_HC8=down
done

echo
echo "=== 7. default-path digest x2, 16384 tokens $(date -u +%FT%TZ)"
timeout 1800 env INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR="$MODEL" \
  INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 \
  "$BIN/real_determinism" --nocapture > "$N/det-default.log" 2>&1
echo "determinism exit=$?"
grep -E "ROW-DIGEST|differ|test result" "$N/det-default.log" | tail -6

if [ "$RUN_C" = "1" ]; then
  echo
  echo "=== 8. ARM C: B-RN off + hc8 both, T=66 100 chunks $(date -u +%FT%TZ)"
  run_qg f32-both kldT66-f32-both INFERNO_Q8_SCALES_F16=0 INFERNO_HYPER_HC8=both
else
  echo "=== 8. ARM C skipped (RUN_C=$RUN_C)"
fi

echo
echo "=== W19-OPTSET batch done $(date -u +%FT%TZ) load=$(cut -d' ' -f1-3 /proc/loadavg)"
free -m | head -2
meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
