#!/usr/bin/env bash
# W20-LONGCTX session 2 — the recorded 6,006 t/s row was taken with perfbench's
# *default* 16 ids (the 12-17 stream command passed no `--ids`), while the
# 646 t/s context-ladder row used .agents/perf/ids-16384.txt. Session 1 measured
# the ids-16384 prompt. This session repeats the two arms on the default ids so
# the numbers are like-for-like with the recorded 6,006.
#
# `--warmup 2`: session 1's long arms voided on `load_average.one/five` because
# the box's baseline load is ~1.2-2.5 and the engine's own four rank threads
# push the 1-minute EWMA to ~3.3 *while* the fingerprint window is open. One
# more warm-up sample lets the load settle before the before-fingerprint. The
# warm-up samples are excluded from the median.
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

COMMON="CUDA_VISIBLE_DEVICES=0,1,2,3 INFERNO_CHUNK_TOKENS=16384 \
INFERNO_MODEL_DIR=${MODEL} INFERNO_SHARD_LOAD=1 INFERNO_GUARD_BANDS=0"

stamp "session2 open git=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader

run() {
  local name="$1"; shift
  local limit="$1"; shift
  stamp "arm $name"
  timeout "$limit" env $COMMON "$@" > "$LOGS/$name.log" 2>&1
  local rc=$?
  echo "arm $name exit=$rc"
  grep -E "^(stream|forward|curve): |outcome=" "$LOGS/$name.log" | tail -3
  grep -E "^loaded: tier addresses" "$LOGS/$name.log" | head -4
  return 0
}

# 1. calibration against the recorded 6,006 t/s (default ids, no --ids).
run def65 1500 \
    INFERNO_FETCH_AUDIT=1 \
    "$BIN" --scenario stream --dense-mode layer-split --context 262144 \
    --prompt-tokens 65536 --samples 6 --warmup 2 --perf-dir "$PERF"

# 2. the deep curve on the same prompt, with the family table at chunk 14 of
#    the warm-up samples (SKIP=13).
run def229 2400 \
    INFERNO_FETCH_AUDIT=1 INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 \
    INFERNO_LAYER_COST_SKIP=13 \
    "$BIN" --scenario stream --dense-mode layer-split --context 262144 \
    --prompt-tokens 229376 --samples 6 --warmup 2 --perf-dir "$PERF"

# 3. the walk-512 arm re-run on the ids-16384 prompt (session 1's arm voided on
#    load_average.five while reading 18-21 % worse than walk 2,048).
run arm512b 2400 \
    INFERNO_FETCH_AUDIT=1 INFERNO_MICRO_BATCH=512 \
    "$BIN" --scenario stream --dense-mode layer-split --context 262144 \
    --prompt-tokens 229376 --samples 6 --warmup 2 --perf-dir "$PERF"

stamp "session2 close"
grep -E '^Cached|^Buffers' /proc/meminfo
