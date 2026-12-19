#!/usr/bin/env bash
# W12-BUYBACK's GPU batch, one `tools/gpu-lock.sh` acquisition.
#
# Order is by what the answer needs first: the T=66 100-chunk gate for the
# down-only hc8 arm, then the paired decode burst that prices its wall, then the
# default-path gates (byte-identity digest x2, the kernel suite, the MTP pair,
# the in-situ audit, the gpu-support shard).
set -u
cd /home/gary/dev/inferno/.agents/worktrees/slot-20
export INFERNO_MODEL_DIR=$HOME/models/qwen38-flash-next-nvfp4
export INFERNO_SHARD_LOAD=1
export INFERNO_GPU_LOCKED=1
export INFERNO_GUARD_BANDS=0
BASE=/home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld
N=.agents/notes/w12-buyback
mkdir -p "$N" /tmp/w12
echo "=== batch start $(date) load $(cut -d' ' -f1-3 /proc/loadavg)"

# The tree moved after the binaries were last built; rebuild under the lock so
# the arms measure HEAD (rule 10: no build while another lane measures).
timeout 1800 cargo build --workspace --release > "$N/build.log" 2>&1
echo "build exit=$? $(date) $(git rev-parse --short HEAD)"

echo "=== 1. T=66 100-chunk ARM (INFERNO_HYPER_HC8=1) $(date)"
INFERNO_HYPER_HC8=1 timeout 5400 ./target/release/qualitygate --base "$BASE" \
  --chunks 100 --kld-t 66 --out /tmp/w12/kldT66-down > "$N/kldT66-down.log" 2>&1
echo "arm exit=$? $(date)"
grep -E "^KLD mean|same top-1|^PPL|^AT OR|^BELOW|wall " "$N/kldT66-down.log" | tail -6

echo "=== 2. paired decode burst, control then arm $(date)"
for arm in control arm; do
  if [ "$arm" = arm ]; then
    INFERNO_DECODE_IDS=1 INFERNO_HYPER_HC8=1 timeout 2400 ./target/release/perfbench \
      --scenario decode --dense-mode layer-split --context 4096 --steps 64 \
      --samples 6 --warmup 1 > "$N/decode-arm.log" 2>&1
  else
    INFERNO_DECODE_IDS=1 timeout 2400 ./target/release/perfbench \
      --scenario decode --dense-mode layer-split --context 4096 --steps 64 \
      --samples 6 --warmup 1 > "$N/decode-control.log" 2>&1
  fi
  echo "$arm exit=$? $(date)"
  grep -E "median|ms/token|ids" "$N/decode-$arm.log" | tail -4
done

echo "=== 3. default-path digest x2 $(date)"
timeout 3600 cargo test --release --test real_determinism -- --nocapture \
  > "$N/det-default.log" 2>&1
echo "det exit=$? $(date)"
grep -E "ROW-DIGEST|differ" "$N/det-default.log" | tail -4

echo "=== 4. kernel suite (attn-ew, device 1) $(date)"
( cd core && CUDA_VISIBLE_DEVICES=1 timeout 2400 zig build test-attn-ew ) \
  > "$N/test-attn-ew.log" 2>&1
echo "attn-ew exit=$? $(date)"
grep -E "down-only hc8|hc8 decode split|FAIL|error:" "$N/test-attn-ew.log" | tail -8

echo "=== 5. mtp_verify k=3 and mtp_draft k=1 $(date)"
INFERNO_MTP_K=3 INFERNO_MTP_VERIFY_STEPS=16 timeout 1800 \
  cargo test --release --test mtp_verify -- --nocapture > "$N/mtp-verify.log" 2>&1
echo "mtp_verify exit=$? $(date)"
INFERNO_MTP_K=1 timeout 1800 cargo test --release --test mtp_draft -- --nocapture \
  > "$N/mtp-draft.log" 2>&1
echo "mtp_draft exit=$? $(date)"
grep -E "test result|ids" "$N/mtp-verify.log" | tail -3
grep -E "test result" "$N/mtp-draft.log" | tail -2

echo "=== 6. in-situ audit pair $(date)"
for arm in control arm; do
  if [ "$arm" = arm ]; then
    INFERNO_HYPER_HC8=1 INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=1 \
      INFERNO_KERNEL_AUDIT_SKIP=300 timeout 2400 ./target/release/perfbench \
      --scenario decode --dense-mode layer-split --context 4096 --steps 64 \
      --samples 6 --warmup 1 > "$N/audit-arm.log" 2>&1
  else
    INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=1 \
      INFERNO_KERNEL_AUDIT_SKIP=300 timeout 2400 ./target/release/perfbench \
      --scenario decode --dense-mode layer-split --context 4096 --steps 64 \
      --samples 6 --warmup 1 > "$N/audit-control.log" 2>&1
  fi
  echo "audit $arm exit=$? $(date)"
  grep -E "ew_hyper|total" "$N/audit-$arm.log" | tail -4
done

echo "=== 7. gpu-support shard $(date)"
( cd core && CUDA_VISIBLE_DEVICES=3 timeout 2400 zig build test-gpu-support ) \
  > "$N/test-gpu-support.log" 2>&1
echo "gpu-support exit=$? $(date)"
tail -3 "$N/test-gpu-support.log"

echo "=== batch done $(date) load $(cut -d' ' -f1-3 /proc/loadavg)"
