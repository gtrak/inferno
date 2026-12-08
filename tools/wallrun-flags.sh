#!/usr/bin/env bash
# Run ONE wall in the foreground and return when it exits: wallrun.sh's body,
# with extra perfbench flags after the name so two deployments can be compared
# on the same ids, chunk and sample count.
#
# Usage: wallrun-flags.sh <name> [perfbench flags...]
set -u -o pipefail
name="$1"; shift
tree="${WALL_TREE:-/home/gary/dev/inferno}"
log="/tmp/wall-$name.log"
idsfile="${WALL_IDS:-.agents/perf/ids-${WALL_CHUNK:-16384}.txt}"
ids=$(tr -s ' \n' ',' < "$tree/$idsfile" | sed 's/,$//')

cd "$tree" || exit 1
{
  echo "=== wall $name start $(date -Is)"
  env CUDA_VISIBLE_DEVICES="0,1,2,3" \
      INFERNO_CHUNK_TOKENS="${WALL_CHUNK:-16384}" \
      INFERNO_MODEL_DIR="$HOME/models/qwen38-flash-next-nvfp4" \
      INFERNO_SHARD_LOAD=1 \
      timeout 2400 target/release/perfbench --scenario forward --context "${WALL_CHUNK:-16384}" \
        --samples "${WALL_SAMPLES:-6}" --warmup "${WALL_WARMUP:-12}" --ids "$ids" "$@"
  echo "EXIT $?"
} > "$log" 2>&1
tail -3 "$log"
grep -E "^forward: median" "$log" || { echo "FAILED: $(grep -iE 'panic|error:|outcome=' "$log" | head -2)"; exit 1; }
python3 - "$log" "${WALL_CHUNK:-16384}" <<'PY'
import re, sys
text = open(sys.argv[1]).read()
chunk = int(sys.argv[2])
m = re.search(r'forward: median ([0-9.]+) ms', text)
if not m:
    sys.exit(1)
n = float(m.group(1))
print(f"{n:.3f} ms = {n/chunk:.3f} ms/token = {n*1000/chunk:.1f} us/token = {chunk*1000/n:.0f} t/s at chunk {chunk}")
PY
