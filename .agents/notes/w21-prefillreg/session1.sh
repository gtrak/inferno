#!/usr/bin/env bash
# W21-PREFILLREG session 1 — one variable: the dense-q8 block-scale layout
# (`INFERNO_Q8_SCALES_F16`, B-RN, default ON since 12-19 20:30).
#
# Shape is W20-LONGCTX's `ctl65`: four-card layer-split, chunk 16,384, walk 2,048,
# split 14/12/10/12, hop 2, `--context 262144`, 65,536-token prompt,
# `.agents/perf/ids-16384.txt`, `--samples 6 --warmup 2`.
#
# Prediction is in `.agents/tasks/w21-prefillreg-2026-12-22.md` §1: the f32 arm
# lands within +-4 % of the control (B-RN is NOT the cause); the criterion for
# "B-RN is the cause" is the f32 arm at <= 3,000 ms chunk 4.
set -u -o pipefail

ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-20
OUT=/tmp/w21-prefillreg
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

stamp "session1 open git=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
sha256sum "$BIN"
grep -E '^Cached|^Buffers' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader

run() {
  local name="$1"; shift
  local limit="$1"; shift
  stamp "arm $name"
  timeout "$limit" env $COMMON "$@" > "$LOGS/$name.log" 2>&1
  local rc=$?
  echo "arm $name exit=$rc"
  stamp "arm $name done"
  grep -E "^(stream|forward|curve): |outcome=" "$LOGS/$name.log" | tail -3
  return 0
}

# 1. control: trunk default = f16 dense-q8 block scales. Reproduces W20's ctl65.
run p1_ctl65_f16 1200 \
    INFERNO_FETCH_AUDIT=1 \
    "$BIN" --scenario stream --dense-mode layer-split --context 262144 \
    --prompt-tokens 65536 --ids "$ids" --samples 6 --warmup 2 --perf-dir "$PERF"

# 2. the arm: the 12-17 scale layout (f32 block scales). One variable.
run p1_ctl65_f32 1200 \
    INFERNO_FETCH_AUDIT=1 INFERNO_Q8_SCALES_F16=0 \
    "$BIN" --scenario stream --dense-mode layer-split --context 262144 \
    --prompt-tokens 65536 --ids "$ids" --samples 6 --warmup 2 --perf-dir "$PERF"

# 3. the served shape: one 16k chunk at a 16k context (W20's `canary16k`),
#    both layouts, so the short-context end has the same before/after.
run p1_canary16k_f16 900 \
    "$BIN" --scenario forward --dense-mode layer-split --context 16384 \
    --ids "$ids" --samples 6 --warmup 2 --perf-dir "$PERF"

run p1_canary16k_f32 900 \
    INFERNO_Q8_SCALES_F16=0 \
    "$BIN" --scenario forward --dense-mode layer-split --context 16384 \
    --ids "$ids" --samples 6 --warmup 2 --perf-dir "$PERF"

stamp "session1 close"
grep -E '^Cached|^Buffers' /proc/meminfo
