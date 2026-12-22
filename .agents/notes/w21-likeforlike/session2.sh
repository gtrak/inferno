#!/usr/bin/env bash
# W21-LIKEFORLIKE session 2: the rows window 1's 2,700 s harness timeout cut
# (auto/struct and the whole adaptive arm), a perfbench decode control on
# conv's own ids, and an off/raw conv control for the cross-window check.
set -u -o pipefail
OUT=/tmp/w21-likeforlike
MODEL=${HOME}/models/qwen38-flash-next-nvfp4
FIXTURES=/home/gary/opt/basalt/git/data/bench
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=${MODEL} INFERNO_FIXTURE_DIR=${FIXTURES}"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }

stamp "session 2 open"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
sha256sum "$OUT/s2/mtp_fixture_throughput" "$OUT/perfbench"

stamp "warmup: perfbench decode context=4096 steps=64 samples=6"
timeout 600 env $COMMON INFERNO_GUARD_BANDS=0 \
    "$OUT/perfbench" --scenario decode --dense-mode layer-split \
    --context 4096 --steps 64 --samples 6 --warmup 1 --perf-dir "$OUT/perf" \
    > "$OUT/logs/s2-warm.log" 2>&1
warm_rc=$?
echo "warm exit=$warm_rc"
if [ "$warm_rc" -ne 0 ]; then
  stamp "warm-up failed (exit $warm_rc): not running the rest"
  exit 98
fi

stamp "control: perfbench decode on conv's own ids (64 steps, context 8320)"
CONV_IDS=$(tr -d '\n' < "$FIXTURES/conv.ids")
timeout 600 env $COMMON INFERNO_GUARD_BANDS=0 \
    "$OUT/perfbench" --scenario decode --dense-mode layer-split \
    --context 8320 --steps 64 --samples 6 --warmup 1 --ids "$CONV_IDS" \
    --perf-dir "$OUT/perf" > "$OUT/logs/s2-conv-ids.log" 2>&1
echo "conv-ids control exit=$?"
grep -E "median|whole forward" "$OUT/logs/s2-conv-ids.log" | tail -3

run_harness() {
  local log="$1"; shift
  stamp "harness $log: $*"
  timeout 1500 env $COMMON "$@" "$OUT/s2/mtp_fixture_throughput" --nocapture \
      > "$OUT/logs/$log" 2>&1
  echo "harness $log exit=$?"
}

# the key verdict row: auto on basalt's struct fixture
run_harness s2-auto-struct.log INFERNO_FIXTURE_ARMS=auto INFERNO_FIXTURE_ONLY=struct
# the adaptive arm on all three fixtures
run_harness s2-adaptive.log INFERNO_FIXTURE_ARMS=adaptive
# the cross-window control: the anchor row of window 1, re-run
run_harness s2-off-raw-conv.log INFERNO_FIXTURE_ARMS=off/raw INFERNO_FIXTURE_ONLY=conv

stamp "session 2 close"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
exit 0
