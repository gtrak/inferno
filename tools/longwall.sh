#!/usr/bin/env bash
# The long-context wall: `perfbench --scenario forward` with the KV/state plan
# sized for 262,144 tokens and the timed chunk placed past `--past-tokens`.
#
# Every 262 k number in this campaign was taken this way and no script in the
# tree did it, so each arm was a hand-typed invocation (chunk 16,384, walk
# 4,096, prefix at 49,152, four-card layer-split). A hand-typed wall is how two
# arms get compared at different shapes; this is the shape, once.
#
# Usage: tools/longwall.sh <name> [EXTRA_ENV ...]
#   tools/longwall.sh base
#   tools/longwall.sh audit INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_HOST=1
#
# Quotable only with WALL_WARMUP=12 (the default): 6 samples and 12 warm-up
# forwards. WARMUP=1 is the dev cadence and makes the number unquotable.
# Prints the median, t/s, buff/cache and the per-rank fetch/moe lines.
set -u -o pipefail

name="${1:?usage: longwall.sh <name> [EXTRA_ENV ...]}"; shift
tree="${WALL_TREE:-/home/gary/dev/inferno}"
chunk="${WALL_CHUNK:-16384}"
context="${WALL_CONTEXT:-262144}"
past="${WALL_PAST:-49152}"
samples="${WALL_SAMPLES:-6}"
warmup="${WALL_WARMUP:-12}"
idsfile="$tree/.agents/perf/ids-${chunk}.txt"
log="/tmp/longwall-${name}.log"

[ -f "$idsfile" ] || { echo "longwall: no ids at $idsfile" >&2; exit 1; }
ids=$(tr -s ' \n' ',' < "$idsfile" | sed 's/,$//')
cache_before=$(awk '/^Mem:/{print $6}' /proc/meminfo)

cd "$tree" || exit 1
{
    echo "=== LONG WALL $name start $(date -Is)"
    echo "=== chunk $chunk, context $context, past $past, samples $samples, warmup $warmup"
    echo "=== buff/cache before: ${cache_before} kB, load $(cut -d' ' -f1-3 /proc/loadavg)"
    env CUDA_VISIBLE_DEVICES="0,1,2,3" \
        INFERNO_CHUNK_TOKENS="$chunk" \
        INFERNO_MODEL_DIR="$HOME/models/qwen38-flash-next-nvfp4" \
        INFERNO_SHARD_LOAD=1 \
        "$@" \
        timeout 5400 target/release/perfbench --scenario forward \
            --dense-mode layer-split --context "$context" --past-tokens "$past" \
            --samples "$samples" --warmup "$warmup" --ids "$ids"
    echo "EXIT $?"
} 2>&1 | tee "$log" >/dev/null

# The rank lines carry the fetch and the wall; `tier rank` carries the number
# they rest on - the hot-set hit rate and the PCIe volume a forward moved. A
# wall quoted without it is a number whose main input is invisible (two arms on
# this tree, same shape and pool, ran 3,991 and 8,073 cold fetches and differed
# by 910 ms of wall on the victim policy alone).
sed -n '/=== LONG WALL/,$p' "$log" | grep -E "^(===|forward: median|EXIT)|rank |moe |exposed|buff|^tier rank" | head -40
grep -E "^forward: median" "$log" >/dev/null || {
    echo "longwall: FAILED"; tail -5 "$log"; exit 1; }
python3 - "$log" "$chunk" <<'PY'
import re, sys
text = open(sys.argv[1]).read()
chunk = int(sys.argv[2])
m = re.search(r'forward: median ([0-9.]+) ms', text)
n = float(m.group(1))
print(f"{n:.1f} ms = {chunk*1000/n:.0f} t/s at chunk {chunk}")
PY
