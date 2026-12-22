#!/usr/bin/env bash
# W20-LONGCTX session 1 — the 262k-context prefill cliff on today's trunk.
#
# Shape: four-card layer-split, chunk 16,384 (INFERNO_CHUNK_TOKENS), walk 2,048
# (default), split 14/12/10/12 (default), hop depth 2 (default), context
# reserved at 262,144 (basalt's --max-context), ids the canonical
# .agents/perf/ids-16384.txt in the tree.
#
# Protocol per arm: `perfbench --samples 6 --warmup 1` (the harness refuses
# fewer than 6), one arm per process, all arms inside ONE lock hold, no build
# inside the hold. Every arm's log keeps the plan lines (kv/state/arena/pool)
# and, with INFERNO_FETCH_AUDIT, one rank line per chunk.
#
# Order is priority: if the hold is cut short the deep curve and the arm are
# already taken.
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

stamp "session1 open git=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
sha256sum "$BIN"
free -m | head -2
grep -E 'MemTotal|^Cached|^Buffers' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader

run() { # $1=name  $2=timeout_s  rest = extra env + args
  local name="$1"; shift
  local limit="$1"; shift
  stamp "arm $name"
  timeout "$limit" env $COMMON "$@" > "$LOGS/$name.log" 2>&1
  local rc=$?
  echo "arm $name exit=$rc"
  grep -E "^(stream|forward|curve): |outcome=" "$LOGS/$name.log" | tail -3
  grep -E "^loaded: plan context|^loaded: forward arena|^loaded: tier addresses" \
      "$LOGS/$name.log" | head -8
  return 0
}

# 1. canary: the 262k reservation loads and runs one 16k chunk at past 0.
run canary 900 \
    "$BIN" --scenario forward --dense-mode layer-split --context 262144 \
    --ids "$ids" --samples 6 --warmup 1 --perf-dir "$PERF"

# 2. calibration: the recorded 6,006 t/s row is chunk 4 of a 65,536-token
#    stream at this same 262k reservation.
run ctl65 1500 \
    INFERNO_FETCH_AUDIT=1 \
    "$BIN" --scenario stream --dense-mode layer-split --context 262144 \
    --prompt-tokens 65536 --ids "$ids" --samples 6 --warmup 1 --perf-dir "$PERF"

# 3. the deep curve: 229,376 tokens (14 chunks of 16,384) at the 262k
#    reservation, streamed. Per-chunk walls printed by the harness; chunk 14
#    sits at past 212,992. Family table: SKIP=13 records the 14th forward,
#    which is chunk 14 of the *warm-up* sample (the timed samples stay
#    uninstrumented).
run ctl229 2400 \
    INFERNO_FETCH_AUDIT=1 INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 \
    INFERNO_LAYER_COST_SKIP=13 \
    "$BIN" --scenario stream --dense-mode layer-split --context 262144 \
    --prompt-tokens 229376 --ids "$ids" --samples 6 --warmup 1 --perf-dir "$PERF"

# 4. the arm: walk 512 at 262k (frees the arena 919.6 -> 303.0 MB and the hop
#    ring 83.9 -> 21.0 MB, +245 slabs of pool; 32 slices per chunk).
run arm512 2400 \
    INFERNO_FETCH_AUDIT=1 INFERNO_MICRO_BATCH=512 \
    "$BIN" --scenario stream --dense-mode layer-split --context 262144 \
    --prompt-tokens 229376 --ids "$ids" --samples 6 --warmup 1 --perf-dir "$PERF"

# 5. the short-context control of the same carve: one 16k chunk at context
#    16,384, so the KV/state/arena/pool lines differ only in context.
run canary16k 900 \
    "$BIN" --scenario forward --dense-mode layer-split --context 16384 \
    --ids "$ids" --samples 6 --warmup 1 --perf-dir "$PERF"

# 6. the arm at the calibration shape (does walk 512 cost what it cost at 16k?)
run arm512_65 1500 \
    INFERNO_FETCH_AUDIT=1 INFERNO_MICRO_BATCH=512 \
    "$BIN" --scenario stream --dense-mode layer-split --context 262144 \
    --prompt-tokens 65536 --ids "$ids" --samples 6 --warmup 1 --perf-dir "$PERF"

stamp "session1 close"
grep -E '^Cached|^Buffers' /proc/meminfo
