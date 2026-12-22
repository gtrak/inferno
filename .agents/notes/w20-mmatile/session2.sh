#!/usr/bin/env bash
# W20-MMATILE session 2: build the four measurement binaries (cold cargo tree in
# this slot, so the build runs under this lane's own lock and never beside
# another lane's arm), then the paired verify walls and the rows-3 family table,
# switch off (ctl) vs on (arm) on the same binary and tree.
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-20
OUT=/tmp/w20-mmatile
LOGS=$OUT/logs
BIN=$OUT/bin
MODEL=${HOME}/models/qwen38-flash-next-nvfp4
mkdir -p "$LOGS" "$BIN"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
cd "$ROOT" || exit 1
stamp "session2 open git=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=${MODEL}"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo

stamp "build: perfbench + qualitygate + mtp_verify + real_determinism (cold target/)"
timeout 2400 cargo build --release -p inferno-host --bin perfbench --bin qualitygate \
  > "$LOGS/build_bins.log" 2>&1
echo "cargo bins exit=$?"
timeout 2400 cargo test --release -p inferno-host --test mtp_verify --test real_determinism \
  --no-run > "$LOGS/build_tests.log" 2>&1
echo "cargo tests exit=$?"
cp target/release/perfbench target/release/qualitygate "$BIN/" || exit 1
MT=$(grep -oE 'target/release/deps/mtp_verify-[0-9a-f]+' "$LOGS/build_tests.log" | tail -1)
RD=$(grep -oE 'target/release/deps/real_determinism-[0-9a-f]+' "$LOGS/build_tests.log" | tail -1)
[ -n "$MT" ] && cp "$MT" "$BIN/mtp_verify" || { echo "no mtp_verify binary"; exit 1; }
[ -n "$RD" ] && cp "$RD" "$BIN/real_determinism" || { echo "no real_determinism binary"; exit 1; }
sha256sum "$BIN"/*
stamp "build done"

restore() { :; }

# --- diag: rows-3 family table + gaps, ctl then arm -------------------------
for tag in ctl arm; do
  switch=0; [ "$tag" = arm ] && switch=1
  stamp "diag $tag: mtp_verify k=2 STEPS=96 skip=98 family+gaps"
  timeout 900 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_MTP_K=2 \
    INFERNO_Q8_ROWS_MMA=$switch \
    INFERNO_MTP_VERIFY_STEPS=96 INFERNO_MTP_VERIFY_DIGEST=0 \
    INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_GAPS=1 \
    INFERNO_LAYER_COST_SKIP=98 \
    "$BIN/mtp_verify" --nocapture > "$LOGS/diag_${tag}_k2.log" 2>&1
  echo "diag_$tag exit=$?"
done

# --- paired verify walls ---------------------------------------------------
# k=2 (3 rows): three interleaved pairs - the served B round.
# k=1 (2 rows) and k=4 (5 rows): one pair each.
run_wall() {  # $1=k $2=steps $3=tag $4=switch $5=pair
  timeout 900 env $COMMON INFERNO_GUARD_BANDS=0 INFERNO_MTP_K="$1" \
    INFERNO_Q8_ROWS_MMA="$4" \
    INFERNO_MTP_VERIFY_STEPS="$2" INFERNO_MTP_VERIFY_DIGEST=0 \
    "$BIN/mtp_verify" --nocapture > "$LOGS/wall_k$1_${3}_p$5.log" 2>&1
  echo "wall k=$1 $3 p$5 exit=$?"
}
for pair in 1 2 3; do
  run_wall 2 96 ctl 0 "$pair"
  run_wall 2 96 arm 1 "$pair"
done
for k in 1 4; do
  steps=96; [ "$k" = 4 ] && steps=96
  run_wall "$k" "$steps" ctl 0 1
  run_wall "$k" "$steps" arm 1 1
done

# --- identity on the merged trunk (guard bands on): the identity gate is the
# switch's own arithmetic, so it is run with the switch ON: k=3 teacher-forced
# verify must still emit the control's ids.
stamp "identity: mtp_verify k=3 switch ON, guard bands on"
timeout 1800 env $COMMON INFERNO_MTP_K=3 INFERNO_Q8_ROWS_MMA=1 \
  INFERNO_MTP_VERIFY_STEPS=48 \
  "$BIN/mtp_verify" --nocapture > "$LOGS/identity_k3_arm.log" 2>&1
echo "identity_arm exit=$?"
timeout 1800 env $COMMON INFERNO_MTP_K=3 INFERNO_Q8_ROWS_MMA=0 \
  INFERNO_MTP_VERIFY_STEPS=48 \
  "$BIN/mtp_verify" --nocapture > "$LOGS/identity_k3_ctl.log" 2>&1
echo "identity_ctl exit=$?"
stamp "session2 close"
