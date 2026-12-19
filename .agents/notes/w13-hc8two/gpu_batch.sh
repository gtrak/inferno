#!/usr/bin/env bash
# W13-HC8TWO: does two-term hyper arithmetic everywhere (the form basalt's hc8
# rides on) let hc8 per-32 fit the 0.05568 T=66 bar, and what does it cost?
#
# PREDICTION, written before the arm runs (rule 14):
#   * T=66 100-chunk `INFERNO_HYPER_HC8=both INFERNO_HYPER_SINGLE=0`:
#     ~0.0553-0.0560 (thin; bar 0.05568). Anchors: control 0.05482; hc8 both
#     on shipped default 0.05643 (+0.00161); two-term everywhere alone 0.05475.
#   * SUCCESS (quality): arm KLD mean <= 0.05568.
#   * Wall: interleaved 3x3 paired decode bursts split the net:
#     two-term cost = two - default; hc8 saving = two_hc8 - two;
#     net = two_hc8 - default (recorded hc8 saving ~ -0.76 ms/token).
set -u
cd /home/gary/dev/inferno/.agents/worktrees/slot-16 || exit 1
export INFERNO_MODEL_DIR=$HOME/models/qwen38-flash-next-nvfp4
export INFERNO_SHARD_LOAD=1
export INFERNO_GPU_LOCKED=1
export INFERNO_GUARD_BANDS=0
BASE=/home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld
N=.agents/notes/w13-hc8two
OUT=/tmp/w13-hc8two
mkdir -p "$N" "$OUT" "$OUT/kldT66-arm"
echo "=== W13-HC8TWO batch start $(date -Is) head=$(git rev-parse --short HEAD) load=$(cut -d' ' -f1-3 /proc/loadavg) mem=$(grep -E '^(MemTotal|MemAvailable|Buffers|Cached):' /proc/meminfo | tr '\n' ' ')"
echo "=== bins: qualitygate=$(sha256sum target/release/qualitygate | cut -d' ' -f1) perfbench=$(sha256sum target/release/perfbench | cut -d' ' -f1)"

# Rule 10: build under the lock before any measurement, so the arms measure
# 322da93 and no build overlaps another lane's measurement.
timeout 1800 cargo build --workspace --release > "$OUT/build.log" 2>&1
echo "build exit=$? $(date -Is) head=$(git rev-parse --short HEAD)"
echo "=== bins after build: qualitygate=$(sha256sum target/release/qualitygate | cut -d' ' -f1) perfbench=$(sha256sum target/release/perfbench | cut -d' ' -f1)"
if [ ! -x target/release/qualitygate ] || [ ! -x target/release/perfbench ]; then
  echo "=== build missing binaries, stopping"
  exit 1
fi

echo "=== 1. T=66 100-chunk ARM: INFERNO_HYPER_HC8=both INFERNO_HYPER_SINGLE=0 $(date -Is) load=$(cut -d' ' -f1-3 /proc/loadavg)"
INFERNO_HYPER_HC8=both INFERNO_HYPER_SINGLE=0 timeout 5400 ./target/release/qualitygate \
  --base "$BASE" --chunks 100 --kld-t 66 --out "$OUT/kldT66-arm" \
  > "$OUT/kldT66-arm.log" 2>&1
arm_exit=$?
echo "arm exit=$arm_exit $(date -Is)"
grep -E "^KLD mean|^PPL |same top-1|^KLD median|^AT OR|^BELOW|^wall " "$OUT/kldT66-arm.log" | tail -8

echo "=== 2. paired decode bursts: 3 pairs x default / two / two_hc8, interleaved $(date -Is)"
for pair in 1 2 3; do
  for arm in default two two_hc8; do
    case "$arm" in
      default) env_args=() ;;
      two) env_args=(INFERNO_HYPER_SINGLE=0) ;;
      two_hc8) env_args=(INFERNO_HYPER_SINGLE=0 INFERNO_HYPER_HC8=both) ;;
    esac
    echo "--- $arm $pair $(date -Is) load=$(cut -d' ' -f1-3 /proc/loadavg) mem=$(grep -E '^(MemTotal|MemAvailable|Buffers|Cached):' /proc/meminfo | tr '\n' ' ')"
    env "${env_args[@]}" timeout 900 ./target/release/perfbench \
      --scenario decode --dense-mode layer-split --context 4096 --steps 64 \
      --samples 6 --warmup 1 > "$OUT/decode-$arm-$pair.log" 2>&1
    echo "$arm $pair exit=$? $(date -Is)"
    grep -E "^decode: median|^perfbench: decode rank 0:" "$OUT/decode-$arm-$pair.log" | tail -2
  done
done

echo "=== W13-HC8TWO batch done $(date -Is) load=$(cut -d' ' -f1-3 /proc/loadavg)"
