#!/usr/bin/env bash
# W12-BUYBACK: the **up-only** hc8 arm (INFERNO_HYPER_HC8=up) and the gates the
# previous window could not finish.
#
# PREDICTION, written before the arm runs (rule 14):
#   * the down-only arm measured T=66 0.05604 = +0.00122 on the 0.05482 control;
#     the full 194 matrices measured 0.05643 = +0.00161.  By subtraction the `up`
#     half is ~ +0.00039 (range +0.0002 .. +0.0006) -> T=66 0.05521, INSIDE the
#     0.05568 bar by 0.00047.
#   * bytes: -297,984,000 B a token window; wall: the same 97 matrices as the
#     down-only arm, whose paired burst measured -27.9 ms / 64 steps
#     = -0.436 ms/token.
#   * SUCCESS: arm KLD <= 0.05568 AND delta <= +0.00086.  If the arm also fails,
#     the hc8 lever is closed at per-32 and only the block-width variants remain.
set -u
cd /home/gary/dev/inferno/.agents/worktrees/slot-20
export INFERNO_MODEL_DIR=$HOME/models/qwen38-flash-next-nvfp4
export INFERNO_SHARD_LOAD=1
export INFERNO_GPU_LOCKED=1
export INFERNO_GUARD_BANDS=0
BASE=/home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld
N=.agents/notes/w12-buyback
mkdir -p "$N" /tmp/w12
echo "=== up-only batch start $(date) load $(cut -d' ' -f1-3 /proc/loadavg)"

timeout 1800 cargo build --workspace --release > "$N/build.log" 2>&1
echo "build exit=$? $(date) $(git rev-parse --short HEAD)"

echo "=== 0. smoke: T=66 4 chunks, INFERNO_HYPER_HC8=up $(date)"
INFERNO_HYPER_HC8=up timeout 900 ./target/release/qualitygate --base "$BASE" \
  --chunks 4 --kld-t 66 --out /tmp/w12/smoke-up > "$N/smoke-up.log" 2>&1
echo "smoke exit=$? $(date)"
grep -E "^KLD mean|^AT OR|^BELOW" "$N/smoke-up.log" | tail -3
if ! grep -q "^KLD mean" "$N/smoke-up.log"; then
  echo "=== smoke FAILED, stopping the batch $(date)"
  exit 1
fi

echo "=== 1. T=66 100-chunk ARM, INFERNO_HYPER_HC8=up $(date)"
INFERNO_HYPER_HC8=up timeout 5400 ./target/release/qualitygate --base "$BASE" \
  --chunks 100 --kld-t 66 --out /tmp/w12/kldT66-up > "$N/kldT66-up.log" 2>&1
echo "arm exit=$? $(date)"
grep -E "^KLD mean|same top-1|^PPL|^AT OR|^BELOW|wall " "$N/kldT66-up.log" | tail -6

echo "=== 2. kernel suite (attn-ew, device 1) $(date)"
( cd core && CUDA_VISIBLE_DEVICES=1 timeout 2400 zig build test-attn-ew ) \
  > "$N/test-attn-ew.log" 2>&1
echo "attn-ew exit=$? $(date)"
grep -E "down-only hc8|hc8 decode split|FAIL|error:" "$N/test-attn-ew.log" | tail -8

echo "=== 3. gpu-support shard (device 3) $(date)"
( cd core && CUDA_VISIBLE_DEVICES=3 timeout 2400 zig build test-gpu-support ) \
  > "$N/test-gpu-support.log" 2>&1
echo "gpu-support exit=$? $(date)"
tail -3 "$N/test-gpu-support.log"

echo "=== 4. host lib (needs a free card) $(date)"
timeout 1800 cargo test --release -p inferno-host --lib > "$N/host-lib.log" 2>&1
echo "host lib exit=$? $(date)"
tail -3 "$N/host-lib.log"

echo "=== 5. in-situ audit pair, control then up-only $(date)"
for arm in control up; do
  if [ "$arm" = up ]; then
    INFERNO_HYPER_HC8=up INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=1 \
      INFERNO_KERNEL_AUDIT_SKIP=300 timeout 2400 ./target/release/perfbench \
      --scenario decode --dense-mode layer-split --context 4096 --steps 64 \
      --samples 6 --warmup 1 > "$N/audit-up.log" 2>&1
  else
    INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=1 \
      INFERNO_KERNEL_AUDIT_SKIP=300 timeout 2400 ./target/release/perfbench \
      --scenario decode --dense-mode layer-split --context 4096 --steps 64 \
      --samples 6 --warmup 1 > "$N/audit-control.log" 2>&1
  fi
  echo "audit $arm exit=$? $(date)"
  grep -E "ew_hyper|total" "$N/audit-$arm.log" | tail -4
done

echo "=== up-only batch done $(date) load $(cut -d' ' -f1-3 /proc/loadavg)"
