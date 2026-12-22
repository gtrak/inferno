#!/usr/bin/env bash
# W21-ATTNDECCTX window 3 — name the served-path term.
#
# What window 2 established: the served step is ~20 ms at a low selection and
# ~39.4 ms at the plateau (p50), the forward's kernels are exactly perfbench's
# (~19.9 ms at a ~140-key selection, attn_prefill_row 0.0564 ms a launch), and
# the eager route readback is only +0.43 ms. So there is a term that is ~0 at
# past ~140 and ~+16 ms on the plateau. This window measures (1) where the step
# grows, by position decile, and (2) the served step's own kernel audit on the
# plateau, which the SKIP=400 dump missed (it landed at a ~140-key selection).
# The audit counter is per matching one-token forward, not per token: the four
# ranks each count one forward, so SKIP=3800/4100 lands at past ~950/~1025.
set -u -o pipefail

ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-16
BASE=/tmp/w21-attndecctx/wt-base
OUT=/tmp/w21-attndecctx
LOGS=$OUT/logs3
PERF=$OUT/perf
MODEL=${HOME}/models/qwen38-flash-next-nvfp4
FIXTURES=/home/gary/opt/basalt/git/data/bench
mkdir -p "$LOGS" "$PERF"
DEADLINE=$(( $(date +%s) + ${WINDOW_BUDGET:-4200} ))

stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
left() { echo $(( DEADLINE - $(date +%s) )); }

stamp "window3 open git=$(git -C "$ROOT" rev-parse --short HEAD) budget=${WINDOW_BUDGET:-4200}s"

# 1. the step curve by position decile (instrumented arm harness).
stamp "step curve: instrumented harness conv off/raw"
cp "$OUT/mtp_fixture_throughput.step2.rs" "$ROOT/server/tests/mtp_fixture_throughput.rs"
( cd "$ROOT" && timeout 900 env INFERNO_SHARD_LOAD=1 cargo test --release \
    -p inferno-server --test mtp_fixture_throughput --no-run ) > "$LOGS/build-step2.log" 2>&1
echo "build step2 exit=$?"
step_bin=$(ls -t "$ROOT"/target/release/build/inferno-server/*/out/mtp_fixture_throughput-* 2>/dev/null | grep -v '\.d$' | head -1)
if [ -n "${step_bin:-}" ]; then
  cp "$step_bin" "$OUT/mtp_fixture_throughput-step2"
  ( cd "$ROOT" && timeout 1200 env INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR="$MODEL" \
      INFERNO_FIXTURE_DIR="$FIXTURES" INFERNO_FIXTURE_ARMS="off/raw" \
      INFERNO_FIXTURE_ONLY="conv" "$OUT/mtp_fixture_throughput-step2" --nocapture ) \
      > "$LOGS/step-curve.log" 2>&1
  echo "step curve exit=$?"
  grep -E "FIXTURE-POS|FIXTURE-STEP|FIXTURE-SUMMARY" "$LOGS/step-curve.log" | head -20
fi
git -C "$ROOT" checkout -- server/tests/mtp_fixture_throughput.rs

# 2. the served audit on the plateau: SKIP counts four rank forwards per token,
#    so 3800/4100 map to past ~950/~1025 of the 1054-token conv fixture.
served_audit() { # $1 name, $2 skip
  [ "$(left)" -lt 500 ] && { echo "skip $1: budget out"; return 1; }
  stamp "served audit $1 (SKIP=$2)"
  ( cd "$BASE" && timeout 1200 env INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR="$MODEL" \
      INFERNO_FIXTURE_DIR="$FIXTURES" INFERNO_FIXTURE_ARMS="off/raw" \
      INFERNO_FIXTURE_ONLY="conv" INFERNO_KERNEL_AUDIT=1 \
      INFERNO_KERNEL_AUDIT_SKIP="$2" INFERNO_KERNEL_AUDIT_TOKENS=1 \
      "$OUT/mtp_fixture_throughput-base" --nocapture ) > "$LOGS/served-$1.log" 2>&1
  echo "served audit $1 exit=$?"
  grep -E "^kernel audit total|^kernel audit family: attn|spent only" "$LOGS/served-$1.log" | head -6 | cut -c1-220
  audit_line=$(grep -n '^kernel audit total' "$LOGS/served-$1.log" | tail -1 | cut -d: -f1)
  if [ -z "$audit_line" ]; then
    echo "served audit $1: OVERSHOOT GUARD: no kernel audit dump; SKIP=$2 did not reach a recorded forward"
    return 1
  fi
  if ! awk -v start="$audit_line" 'NR > start && /FIXTURE/ { found = 1 } END { exit(found ? 0 : 1) }' "$LOGS/served-$1.log"; then
    echo "served audit $1: OVERSHOOT GUARD: no FIXTURE line after audit dump at line $audit_line; SKIP=$2 is too high for this fixture"
    return 1
  fi
  echo "served audit $1: position guard passed (audit line $audit_line, later FIXTURE line present)"
}
served_audit skip3800 3800
served_audit skip4100 4100

# 3. The host-gap arm is deliberately dropped in this window. Its existing
#    INFERNO_HOST_GAP=1 path aborts with `reached unreachable code` after partial
#    tables (logs3/served-hostgap.log), and resolving that instrumentation panic
#    would require source changes outside this measurement-only lane. The
#    plateau kernel audit is the decisive measurement; retain the partial log as
#    evidence rather than silently treating its aborted output as a control.
echo "served host gap: dropped (existing instrumentation panic; see note section 8)"

stamp "window3 close"
