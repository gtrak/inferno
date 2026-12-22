#!/usr/bin/env bash
# W20-MMATILE session 3: the quality arms the supervisor ruled for this path.
#
# (a) T=66 smoke (4 chunks) with the switch ON: the path is unreachable at 66
#     tokens, so the rows must be byte-identical to the recorded default rows
#     (`rows-brn.tsv.gz`, md5 f7fa1feea884d41ec6ca468c4d4b5f42 full file).
# (b) the verdict arm: `--kld-t 6` with `INFERNO_MTP_K=5`, so every forward is
#     decode-form at <= 6 rows and the small-N tile runs; paired switch off vs
#     on, same binary, same tree, same lock hold.
#
# CHUNKS is the number of chunks arm (b) scores (the 100-chunk pair is ~1.7 h an
# arm at this T - see the note - so the caller chooses).
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-20
OUT=/tmp/w20-mmatile
LOGS=$OUT/logs
BIN=$OUT/bin
N=$ROOT/.agents/notes/w20-mmatile
BASE=/home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld
MODEL=${HOME}/models/qwen38-flash-next-nvfp4
CHUNKS=${CHUNKS:-20}
mkdir -p "$LOGS"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
cd "$ROOT" || exit 1
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=$MODEL INFERNO_GUARD_BANDS=0"
stamp "session3 open git=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l) chunks=$CHUNKS"
sha256sum "$BIN/qualitygate"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
free -m | head -2

stamp "(a) T=66 4-chunk smoke, switch ON (unreachable path -> rows must be the recorded default)"
timeout 1800 env $COMMON INFERNO_Q8_ROWS_MMA=1 "$BIN/qualitygate" \
  --base "$BASE" --chunks 4 --kld-t 66 \
  --out "$OUT/kld-smoke-on" > "$LOGS/kld-smoke-on.log" 2>&1
echo "smoke-on exit=$?"
grep -E "^KLD mean|^AT OR|^BELOW|^wall " "$LOGS/kld-smoke-on.log" | tail -3
python3 "$N/compare_smoke.py" rows-mma-on "$OUT/kld-smoke-on/rows.tsv" \
  "$ROOT/.agents/notes/w19-optset/recorded/rows-brn.tsv.gz"
echo "compare_smoke exit=$?"

stamp "(b) T=6 MTP_K=5, ${CHUNKS} chunks, switch OFF"
timeout 7200 env $COMMON INFERNO_MTP_K=5 INFERNO_Q8_ROWS_MMA=0 "$BIN/qualitygate" \
  --base "$BASE" --chunks "$CHUNKS" --kld-t 6 \
  --out "$OUT/kld-t6-off" > "$LOGS/kld-t6-off.log" 2>&1
echo "t6-off exit=$?"
grep -E "^KLD mean|^AT OR|^BELOW|^wall |cold expert" "$LOGS/kld-t6-off.log" | tail -4

stamp "(b) T=6 MTP_K=5, ${CHUNKS} chunks, switch ON"
timeout 7200 env $COMMON INFERNO_MTP_K=5 INFERNO_Q8_ROWS_MMA=1 "$BIN/qualitygate" \
  --base "$BASE" --chunks "$CHUNKS" --kld-t 6 \
  --out "$OUT/kld-t6-on" > "$LOGS/kld-t6-on.log" 2>&1
echo "t6-on exit=$?"
grep -E "^KLD mean|^AT OR|^BELOW|^wall |cold expert" "$LOGS/kld-t6-on.log" | tail -4

if [ -f "$OUT/kld-t6-off/rows.tsv" ] && [ -f "$OUT/kld-t6-on/rows.tsv" ]; then
  stamp "paired analysis (chunk-cluster bootstrap) off vs on"
  python3 "$ROOT/.agents/notes/w19-optset/pair.py" \
    "$OUT/kld-t6-off/rows.tsv" "mma-on=$OUT/kld-t6-on/rows.tsv" \
    > "$LOGS/kld-t6-pair.log" 2>&1
  echo "pair exit=$?"
  tail -40 "$LOGS/kld-t6-pair.log"
fi
stamp "session3 close"
