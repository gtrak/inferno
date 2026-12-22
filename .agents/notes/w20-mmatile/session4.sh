#!/usr/bin/env bash
# W20-MMATILE session 4: the landed change's gates and measurements, ctl
# (trunk 4e746f5) vs arm (this branch) binaries, both built before the lock.
#
#   ctl  /tmp/w20-mmatile/ctl/{perfbench,qualitygate,mtp_verify,real_determinism}
#   arm  /tmp/w20-mmatile/arm/{...}
#
# No build runs inside this hold: the binaries are pre-built and the Zig/Rust
# test suites run after the walls are taken.
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-20
OUT=/tmp/w20-mmatile
LOGS=$OUT/logs
CTL=$OUT/ctl
ARM=$OUT/arm
PERF=$OUT/perf
MODEL=${HOME}/models/qwen38-flash-next-nvfp4
mkdir -p "$LOGS" "$PERF"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=${MODEL}"
cd "$ROOT" || exit 1
stamp "session4 open git=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
free -m | head -2
sha256sum "$CTL"/* "$ARM"/*

# --- 1. digest x2 (arm, default path = switch off) --------------------------
stamp "gate: real_determinism 16384 x2 (arm)"
timeout 1500 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 \
  "$ARM/real_determinism" --nocapture > "$LOGS/det_arm.log" 2>&1
echo "det exit=$?"
grep -E "ROW-DIGEST|logits values differ|test result" "$LOGS/det_arm.log" | tail -4

# --- 2. 64-step decode ids --------------------------------------------------
stamp "gate: 64-step decode ids (arm, ctl)"
timeout 400 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_DECODE_IDS=1 \
  "$CTL/perfbench" --scenario decode --dense-mode layer-split --context 4096 \
  --steps 64 --samples 6 --warmup 1 --perf-dir "$PERF/ctl" > "$LOGS/ids_ctl.log" 2>&1
echo "ids_ctl exit=$?"
timeout 400 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_DECODE_IDS=1 \
  "$ARM/perfbench" --scenario decode --dense-mode layer-split --context 4096 \
  --steps 64 --samples 6 --warmup 1 --perf-dir "$PERF/arm" > "$LOGS/ids_arm.log" 2>&1
echo "ids_arm exit=$?"
grep -hE "decode ids|median" "$LOGS/ids_ctl.log" "$LOGS/ids_arm.log" | head -8

# --- 3. mtp_verify k=3 identity, guard bands on ----------------------------
stamp "gate: mtp_verify k=3 identity, guard bands on (arm)"
timeout 1500 env $COMMON INFERNO_GUARD_BANDS=1 INFERNO_MTP_K=3 INFERNO_MTP_VERIFY_STEPS=24 \
  "$ARM/mtp_verify" --nocapture > "$LOGS/verify_arm_k3.log" 2>&1
echo "verify_k3 exit=$?"
grep -E "^rank 0: step|test result" "$LOGS/verify_arm_k3.log" | tail -3

# --- 4. rows-3 family table + gaps, ctl then arm ----------------------------
for tag in ctl arm; do
  stamp "diag $tag: mtp_verify k=2 STEPS=96 skip=98 family+gaps"
  timeout 900 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_MTP_K=2 \
    INFERNO_MTP_VERIFY_STEPS=96 INFERNO_MTP_VERIFY_DIGEST=0 \
    INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_GAPS=1 \
    INFERNO_LAYER_COST_SKIP=98 \
    "$( [ "$tag" = ctl ] && echo "$CTL" || echo "$ARM" )/mtp_verify" --nocapture \
    > "$LOGS/diag_${tag}_k2.log" 2>&1
  echo "diag_$tag exit=$?"
  grep -E "capturing forward|recorded forward" "$LOGS/diag_${tag}_k2.log" | tail -2
done

# --- 5. paired verify walls (interleaved) ----------------------------------
run_wall() {  # $1=bin $2=k $3=steps $4=tag
  timeout 900 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_MTP_K="$2" \
    INFERNO_MTP_VERIFY_STEPS="$3" INFERNO_MTP_VERIFY_DIGEST=0 \
    "$1/mtp_verify" --nocapture > "$LOGS/wall_k$2_$4.log" 2>&1
  echo "wall k=$2 $4 exit=$?"
}
for pair in 1 2 3; do
  run_wall "$CTL" 2 96 "ctl_p$pair"
  run_wall "$ARM" 2 96 "arm_p$pair"
done
for k in 1 4; do
  run_wall "$CTL" "$k" 96 "ctl_p1"
  run_wall "$ARM" "$k" 96 "arm_p1"
done

# --- 6. decode burst, paired (decode path untouched) -----------------------
for i in 1 2; do
  stamp "decode burst ctl $i"
  timeout 400 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_DECODE_IDS=1 \
    "$CTL/perfbench" --scenario decode --dense-mode layer-split --context 4096 \
    --steps 64 --samples 6 --warmup 1 --perf-dir "$PERF/bctl$i" > "$LOGS/burst_ctl_$i.log" 2>&1
  echo "burst_ctl_$i exit=$? $(grep -h 'decode: median' "$LOGS/burst_ctl_$i.log" | head -1)"
  stamp "decode burst arm $i"
  timeout 400 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_DECODE_IDS=1 \
    "$ARM/perfbench" --scenario decode --dense-mode layer-split --context 4096 \
    --steps 64 --samples 6 --warmup 1 --perf-dir "$PERF/barm$i" > "$LOGS/burst_arm_$i.log" 2>&1
  echo "burst_arm_$i exit=$? $(grep -h 'decode: median' "$LOGS/burst_arm_$i.log" | head -1)"
done

stamp "session4 measurements done; suites next (same hold)"
# --- 7. suites -------------------------------------------------------------
stamp "suite: gemm-gemv shard (kernel bit-identity, incl. the new tests)"
(cd "$ROOT/core" && timeout 2400 /usr/lib/zig0.14/bin/zig build test-gemm-gemv) \
  > "$LOGS/gemv_shard.log" 2>&1
echo "shard exit=$?"
grep -E '^All|passed|failed|small int8|rows f32x shared|error:' "$LOGS/gemv_shard.log" | tail -25

stamp "suite: zig build test-cpu"
(cd "$ROOT/core" && timeout 2400 env INFERNO_MODEL_DIR="$MODEL" CUDA_VISIBLE_DEVICES= \
  /usr/lib/zig0.14/bin/zig build test-cpu) > "$LOGS/test_cpu.log" 2>&1
echo "test_cpu exit=$?"
tail -3 "$LOGS/test_cpu.log"

stamp "suite: host lib"
timeout 2400 cargo test --release -p inferno-host --lib > "$LOGS/host_lib.log" 2>&1
echo "host_lib exit=$?"
grep -E 'test result' "$LOGS/host_lib.log" | tail -3

stamp "session4 close"
free -m | head -2
