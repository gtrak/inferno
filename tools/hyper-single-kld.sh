#!/usr/bin/env bash
# The one-term hyper-connection block's quality gate. Two runs, same
# invocation, only the kernel entry point differs: `INFERNO_HYPER_SINGLE` unset
# is the shipped two-term kernel.
#
# The arm is `DEVICE-REGIONS.md` §7's owed KLD arm: with the `hi`/`lo` split the
# block's issued-FLOPs floor is 192.7 ms a chunk a rank, above basalt's measured
# 166; without it the floor is 96.4 ms, and dropping it is also what lets M = 32
# fit two resident blocks (48,676 B of shared). It is a different arithmetic —
# worst |Delta| 9.35e-5 on `mixed` — so it is a quality gate and not a digest.
#
# Recorded condition for the 0.05490 control figure: `--chunks 100 --kld-t 512`,
# no `--context`, `INFERNO_SHARD_LOAD=1`. Bar: KLD <= 0.05568.
#
# `family` runs four chunks with the layer-family accounting on, for the per
# family cost of the same two arms; it is a cost datapoint and not the gate.
set -u -o pipefail
mode="${1:-kld}"
base=/home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld
model_dir="$HOME/models/qwen38-flash-next-nvfp4"
tree="${HYPER_TREE:-$(cd "$(dirname "$0")/.." && pwd)}"
case "$mode" in
    kld) chunks=100; kld_t=512; extra=() ;;
    family) chunks=4; kld_t=512
        extra=(INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1) ;;
    *) echo "usage: $0 [kld|family]" >&2; exit 2 ;;
esac

run_one() {
    local name="$1" arm="$2"
    local out="/tmp/kld-hyper-$name"
    rm -rf "$out"
    local start=$SECONDS
    env INFERNO_GPU_LOCKED=1 INFERNO_MODEL_DIR="$model_dir" INFERNO_SHARD_LOAD=1 \
        INFERNO_GDN_MMA= INFERNO_HYPER_SINGLE="$arm" "${extra[@]}" \
        timeout 2400 "$tree/target/release/qualitygate" --base "$base" \
        --chunks "$chunks" --kld-t "$kld_t" --out "$out" > "$out.log" 2>&1
    local status=$?
    printf '%-10s status %d  %d s  ' "$name" "$status" "$((SECONDS - start))"
    grep -oE "KLD mean [0-9.]+" "$out.log" | tail -1 | tr -d '\n'
    grep -oE "top-1 [0-9.]+ %" "$out.log" | tail -1 | tr -d '\n'
    grep -oE "PPL [0-9.]+" "$out.log" | tail -1 | tr -d '\n'
    echo
    [ $status -eq 0 ] || { echo "  FAILED:"; grep -iE "panic|error|refus" "$out.log" | head -3; }
    if [ "$mode" = family ]; then
        grep -E "family=hyper|ew_hyper_mma" "$out.log" | head -20
    fi
}

echo "tree $tree  mode $mode  chunks=$chunks kld_t=$kld_t" \
     "buff/cache_kB $(( $(awk '/^Buffers:/{print $2}' /proc/meminfo) + $(awk '/^Cached:/{print $2}' /proc/meminfo) ))" \
     "load $(cut -d' ' -f1-3 /proc/loadavg)"
run_one control ""
run_one single 1
echo "after: load $(cut -d' ' -f1-3 /proc/loadavg)" \
     "buff/cache_kB $(( $(awk '/^Buffers:/{print $2}' /proc/meminfo) + $(awk '/^Cached:/{print $2}' /proc/meminfo) ))"
