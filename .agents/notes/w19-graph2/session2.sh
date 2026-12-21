#!/usr/bin/env bash
# W19-GRAPH2 in-situ probe, session 2: warm capture at timed sample 1 step 32
# (eligible step 96; past=47, count=48 vs control mean 48.5, blocks 12 vs 11.81).
set -u
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-18
OUT=/tmp/w19-graph2
LOG=$OUT/logs2
PERF=$OUT/perf
BIN=$ROOT/target/release/perfbench
MODEL=${HOME}/models/qwen38-flash-next-nvfp4
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=${MODEL} INFERNO_GUARD_BANDS=0 INFERNO_ROUTE_SPECULATIVE=1 INFERNO_DECODE_IDS=1"
ARGS="--scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1 --perf-dir $PERF"
mkdir -p "$LOG" "$PERF"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
cd "$ROOT" || exit 1
stamp "session2 open (tree $(git rev-parse --short HEAD), dirty=$(git status --porcelain | wc -l))"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
sha256sum "$BIN" | tee "$LOG/sha.txt"

run() {
  local tag="$1"; shift
  local log="$LOG/${tag}.log"
  stamp "$tag"
  # shellcheck disable=SC2086
  timeout 600 env $COMMON "$@" "$BIN" $ARGS > "$log" 2>&1
  local st=$?
  echo "${tag} exit=$st"
  grep -E '^decode: median|whole forward|walk graph rank=|decode ids|panic|error:' "$log" | tail -10
}

stamp "warm-up: C0"
timeout 600 env $COMMON "$BIN" $ARGS > "$LOG/warmup.log" 2>&1
echo "warmup exit=$?"
grep -E '^decode: median|whole forward' "$LOG/warmup.log" | tail -2

for tag in C1 G1 GP1 AP1 AP2 GP2 G2 C2; do
  case "$tag" in
    C*)  run "$tag" ;;
    G*)  run "$tag" INFERNO_WALK_GRAPH=96 ;;
    AP*) run "$tag" INFERNO_PDL_ATTR=1 ;;
    GP*) run "$tag" INFERNO_WALK_GRAPH=96 INFERNO_PDL_ATTR=1 ;;
  esac
done
stamp "session2 close"
free -m | head -2
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
