#!/usr/bin/env bash
# W21-PREFILLREG session 2 — the per-family attribution at the ctl65 chunk-4 shape,
# both scale layouts in the same hold (`INFERNO_LAYER_COST`/`_FAMILY` record the
# 4th forward = chunk 4 of the warm-up samples, so the timed samples stay
# uninstrumented). Only run if session 1 leaves a family to localise.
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

stamp "session2 open git=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
sha256sum "$BIN"

run() {
  local name="$1"; shift
  local limit="$1"; shift
  stamp "arm $name"
  timeout "$limit" env $COMMON "$@" > "$LOGS/$name.log" 2>&1
  local rc=$?
  echo "arm $name exit=$rc"
  stamp "arm $name done"
  grep -E "^(stream|forward): |outcome=|layer cost rank=0" "$LOGS/$name.log" | tail -4
  return 0
}

# 1. family + gap table at chunk 4, trunk default (f16 dense-q8 block scales).
#    `INFERNO_LAYER_GAPS` names the inter-launch seams, which is where the
#    ~1,000 ms that W20 left unattributed (``unattributed_ms``) has to sit.
run p2_fam_f16 1200 \
    INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_GAPS=1 \
    INFERNO_LAYER_COST_SKIP=3 \
    "$BIN" --scenario stream --dense-mode layer-split --context 262144 \
    --prompt-tokens 65536 --ids "$ids" --samples 6 --warmup 2 --perf-dir "$PERF"

# 2. the same table under the f32 (12-17) layout.
run p2_fam_f32 1200 \
    INFERNO_Q8_SCALES_F16=0 \
    INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_GAPS=1 \
    INFERNO_LAYER_COST_SKIP=3 \
    "$BIN" --scenario stream --dense-mode layer-split --context 262144 \
    --prompt-tokens 65536 --ids "$ids" --samples 6 --warmup 2 --perf-dir "$PERF"

stamp "session2 close"
