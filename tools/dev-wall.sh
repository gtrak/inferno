#!/usr/bin/env bash
# A DEV wall: fast feedback for a lane, never a quotable number.
#
# `perfbench` needs 6 timed samples for a median and enforces it; the expensive part of a wall is not
# the samples, it is the 12 warm-up forwards. Dropping warm-up to 1 takes a 16,384-token wall from 18
# forwards to 7, i.e. ~450 s -> ~175 s, and a 4,096-token wall from ~180 s -> ~70 s.
#
# ANY NUMBER THIS PRINTS IS UNQUOTABLE: warm-up is too short to claim a steady state, exactly the
# reason the real runner warms 12. Use it to answer "did my change help or hurt", then run
# `/tmp/wallrun.sh <name>` (6 samples, warmup 12) for the number that goes in a commit message.
#
# Usage: tools/dev-wall.sh <name> [CHUNK=4096|16384] [ENV=value ...]
#   tools/dev-wall.sh mb2 CHUNK=16384 INFERNO_MICRO_BATCH=8192
#
# Prints: the median, us/token, t/s, and `buff/cache` (a 49.8 GB host pin once dropped the same
# binary from 655 to 407 t/s by starving the page cache; the cache figure is part of the measurement).
set -u -o pipefail

name="${1:?usage: dev-wall.sh <name> [CHUNK=n] [ENV=value ...]}"; shift
tree="${WALL_TREE:-/home/gary/dev/inferno}"
chunk=4096
envs=()
for arg in "$@"; do
    case "$arg" in
        CHUNK=*) chunk="${arg#CHUNK=}" ;;
        *) envs+=("$arg") ;;
    esac
done

idsfile="$tree/.agents/perf/ids-${chunk}$( [ "$chunk" = 4096 ] && echo -canonical ).txt"
[ -f "$idsfile" ] || { echo "DEV: FAILED, no ids at $idsfile"; exit 1; }
ids=$(tr -s ' \n' ',' < "$idsfile" | sed 's/,$//')
log="/tmp/devwall-${name}.log"
cache_before=$(awk '/^Mem:/{print $6}' /proc/meminfo)

cd "$tree" || exit 1
{
    echo "=== DEV WALL $name (UNQUOTABLE: warmup 1) chunk=$chunk start $(date -Is)"
    echo "=== buff/cache before: ${cache_before} kB"
    env CUDA_VISIBLE_DEVICES="0,1,2,3" \
        INFERNO_CHUNK_TOKENS="$chunk" \
        INFERNO_MODEL_DIR="$HOME/models/qwen38-flash-next-nvfp4" \
        INFERNO_SHARD_LOAD=1 \
        "${envs[@]+"${envs[@]}"}" \
        timeout 1800 target/release/perfbench --scenario forward --context "$chunk" \
            --samples 6 --warmup 1 --ids "$ids"
    echo "EXIT $?"
} > "$log" 2>&1

grep -E "^forward: median" "$log" || { echo "DEV: FAILED: $(grep -iE 'panic|error:|outcome=' "$log" | head -2 | cut -c1-140)"; exit 1; }
python3 - "$log" "$chunk" <<'PY'
import re, sys
text = open(sys.argv[1]).read(); chunk = int(sys.argv[2])
n = float(re.search(r'forward: median ([0-9.]+) ms', text).group(1))
p = re.search(r'p10 ([0-9.]+) ms, p90 ([0-9.]+)', text)
cache = re.search(r'buff/cache before: (\d+) kB', text)
print(f"DEV (unquotable) {n:.1f} ms = {n*1000/chunk:.1f} us/token = {chunk*1000/n:.0f} t/s at chunk {chunk}"
      + (f"   p10/p90 {p.group(1)}/{p.group(2)}" if p else "")
      + (f"   buff/cache {int(cache.group(1))//1024} MB" if cache else ""))
PY
