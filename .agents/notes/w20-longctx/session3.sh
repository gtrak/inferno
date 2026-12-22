#!/usr/bin/env bash
# W20-LONGCTX session 3 — price the one hypothesis §5 of the note names: the
# f16 dense-q8 block-scale default (`INFERNO_Q8_SCALES_F16`, B-RN, digest
# dc85c99fe0092e4d) landed 12-19 20:30, *after* the 12-17 05:13 stream run that
# recorded 6,006 t/s. Same arm, one variable: the scale layout.
#
# `=0` is a different arithmetic (the f32 layout) — a diagnostic, not a gate.
set -u -o pipefail

ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-20
OUT=/tmp/w20-longctx
LOGS=$OUT/logs
PERF=$OUT/perf
MODEL=${HOME}/models/qwen38-flash-next-nvfp4
BIN=$ROOT/target/release/perfbench
mkdir -p "$LOGS" "$PERF"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
cd "$ROOT" || exit 1

ids=$(tr -s ' \n' ',' < .agents/perf/ids-16384.txt | sed 's/,$//')
COMMON="CUDA_VISIBLE_DEVICES=0,1,2,3 INFERNO_CHUNK_TOKENS=16384 \
INFERNO_MODEL_DIR=${MODEL} INFERNO_SHARD_LOAD=1 INFERNO_GUARD_BANDS=0"

stamp "session3 open git=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader

run() {
  local name="$1"; shift
  local limit="$1"; shift
  stamp "arm $name"
  timeout "$limit" env $COMMON "$@" > "$LOGS/$name.log" 2>&1
  local rc=$?
  echo "arm $name exit=$rc"
  grep -E "^(stream|forward|curve): |outcome=" "$LOGS/$name.log" | tail -3
  return 0
}

# the control for the same hold: the trunk default (f16 scales), one arm.
run s3_ctl65_start 900 \
    INFERNO_FETCH_AUDIT=1 \
    "$BIN" --scenario stream --dense-mode layer-split --context 262144 \
    --prompt-tokens 65536 --ids "$ids" --samples 6 --warmup 2 --perf-dir "$PERF"

# the arm: the 12-17 scale layout (f32 block scales).
run s3_f32scales 900 \
    INFERNO_FETCH_AUDIT=1 INFERNO_Q8_SCALES_F16=0 \
    "$BIN" --scenario stream --dense-mode layer-split --context 262144 \
    --prompt-tokens 65536 --ids "$ids" --samples 6 --warmup 2 --perf-dir "$PERF"

stamp "session3 close"
