#!/usr/bin/env bash
# The GDN tensor-pipe arm's quality gate. Two runs, same invocation, only the
# kernel entry point differs: `ffma` is the FFMA form the arm replaced, and an
# empty value is the shipped default, which is the tensor-pipe form since both
# its gates reported (`gdn-tensor-core.md` §3c, §3d). Passing `ffma` explicitly
# for the control is deliberate: an empty value no longer means the old kernel,
# so the script would otherwise compare the arm against itself.
#
# Recorded condition for the 0.05490 figure (NIGHT-LEDGER, fp4x2 arm):
# `--chunks 100 --kld-t 512`, no `--context`, `INFERNO_SHARD_LOAD=1`.
set -u -o pipefail
base=/home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld
model_dir="$HOME/models/qwen38-flash-next-nvfp4"
chunks="${1:-100}"
kld_t="${2:-512}"

run_one() {
    local name="$1" arm="$2"
    local out="/tmp/kld-gdn-$name"
    rm -rf "$out"
    local start=$SECONDS
    env INFERNO_GPU_LOCKED=1 INFERNO_MODEL_DIR="$model_dir" INFERNO_SHARD_LOAD=1 \
        INFERNO_GDN_MMA="$arm" \
        timeout 2400 target/release/qualitygate --base "$base" --chunks "$chunks" \
        --kld-t "$kld_t" --out "$out" > "$out.log" 2>&1
    local status=$?
    printf '%-10s status %d  %d s  ' "$name" "$status" "$((SECONDS - start))"
    grep -oE "KLD mean [0-9.]+" "$out.log" | tail -1 | tr -d '\n'
    grep -oE "top-1 [0-9.]+ %" "$out.log" | tail -1 | tr -d '\n'
    grep -oE "PPL [0-9.]+" "$out.log" | tail -1 | tr -d '\n'
    echo
    [ $status -eq 0 ] || { echo "  FAILED:"; grep -iE "panic|error|refus" "$out.log" | head -3; }
}

echo "chunks=$chunks kld_t=$kld_t  buff/cache_kB $(awk '/^Mem:/{print $6}' /proc/meminfo)  load $(cut -d' ' -f1-3 /proc/loadavg)"
run_one control ffma
run_one default ""
echo "after: load $(cut -d' ' -f1-3 /proc/loadavg)"
