#!/usr/bin/env bash
# The indexer tensor-core arm's quality gate. Two runs, same invocation, only
# the block-score kernel differs: `INFERNO_INDEXER_MMA` unset is the shipped
# FFMA form, `tensor` is `indexer_block_scores_tc`.
#
# The formula is unchanged (`sum_heads relu(q . pooled) / sqrt(index_dim)`, same
# clamp) and both operands are already bf16, so the product set is identical and
# only the order the 128 terms are summed in moves - which is a KLD arm, not a
# digest arm (rule 20).
#
# Recorded condition for the control figure: `--chunks 100 --kld-t 512`, no
# `--context`, `INFERNO_SHARD_LOAD=1`.
#
# Usage: tools/indexer-mma-kld.sh [chunks] [kld-t]
set -u -o pipefail
base=/home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld
model_dir="$HOME/models/qwen38-flash-next-nvfp4"
chunks="${1:-100}"
kld_t="${2:-512}"

run_one() {
    local name="$1" arm="$2"
    local out="/tmp/kld-indexer-$name"
    rm -rf "$out"
    local start=$SECONDS
    env INFERNO_GPU_LOCKED=1 INFERNO_MODEL_DIR="$model_dir" INFERNO_SHARD_LOAD=1 \
        INFERNO_INDEXER_MMA="$arm" \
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
run_one control ""
run_one tensor tensor
echo "after: load $(cut -d' ' -f1-3 /proc/loadavg)"
