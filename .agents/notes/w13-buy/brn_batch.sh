#!/usr/bin/env bash
# W13-BUY B-RN gate: the dense f16 quantiser now rounds the codes against the
# stored f16 scale (dense_int8.f16BlockScale). One lock acquisition.
#
# PREDICTION (written before the arm runs, rule 14):
#   * real dense whitelist E: shipped f32 layout 42.1995 -> B-RN 42.2083
#     (dE +0.0089, +0.021 %), ~0.7 % of codes differ; the error is ordinary grid
#     rounding at the stored scale. Incoherent dense k (3.36e-5 central)
#     predicts dKLD +0.0000003, so T=66 sits at the recorded control 0.05482
#     (+/- 0.0005 instrument). This removes the coherent +0.00127 W11-Q8S
#     measured at 0.05609.
#   * SUCCESS: arm KLD <= 0.05568 (bar) AND >= 0.0002 margin (<= 0.05548);
#     CLEAN iff arm <= 0.05512 (control + 0.0003). If it reads >= 0.05568 the
#     coherent-error explanation is refuted and the T=66 statistic has a flat
#     perturbation floor.
#   * bytes: 221.6 MB/token (arena -221,593,600 B).
#   * speed: W11-Q8S measured -0.588 ms/token paired (6 samples + 1 warm-up);
#     re-confirm control vs arm.
#   * default path (switch off) unchanged: digest 0fbd2d6b82aea526 x2 (16384),
#     64-step ids identical; arm ids identical across two processes.
set -u
cd /home/gary/dev/inferno/.agents/worktrees/slot-20 || exit 1
export INFERNO_MODEL_DIR="$HOME/models/qwen38-flash-next-nvfp4"
export INFERNO_SHARD_LOAD=1
export INFERNO_GPU_LOCKED=1
export INFERNO_GUARD_BANDS=0
BASE=/home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld
N=.agents/notes/w13-buy
OUT=/tmp/w13-brn
mkdir -p "$OUT" "$N" "$OUT/perf"
echo "=== W13-BUY B-RN batch start $(date -Is) tree=$(git rev-parse --short HEAD) load=$(cut -d' ' -f1-3 /proc/loadavg)"
echo "=== binaries: $(sha256sum target/release/qualitygate target/release/perfbench | tr '\n' ' ')"

echo "=== 1. T=66 100-chunk ARM, INFERNO_Q8_SCALES_F16=1 (B-RN) $(date -Is) load=$(cut -d' ' -f1-3 /proc/loadavg)"
INFERNO_Q8_SCALES_F16=1 timeout 5400 ./target/release/qualitygate --base "$BASE" \
  --chunks 100 --kld-t 66 --out "$OUT/kldT66-brn" > "$N/brn-kldT66.log" 2>&1
echo "arm exit=$? $(date -Is)"
grep -E "^KLD mean|^PPL |same top-1|^KLD median|^AT OR|^BELOW|^wall " "$N/brn-kldT66.log" | tail -8

echo "=== 2. paired 64-step decode bursts: control, arm, arm#2 (ids), control#2 (ids) $(date -Is)"
ARGS="--scenario decode --dense-mode layer-split --context 4096 --steps 64"
INFERNO_DECODE_IDS=1 timeout 900 ./target/release/perfbench $ARGS \
  --samples 6 --warmup 1 --perf-dir "$OUT/perf" > "$OUT/burst-control.log" 2>&1
echo "burst control exit=$? $(date -Is)"
INFERNO_Q8_SCALES_F16=1 INFERNO_DECODE_IDS=1 timeout 900 ./target/release/perfbench $ARGS \
  --samples 6 --warmup 1 --perf-dir "$OUT/perf" > "$OUT/burst-arm.log" 2>&1
echo "burst arm exit=$? $(date -Is)"
INFERNO_Q8_SCALES_F16=1 INFERNO_DECODE_IDS=1 timeout 900 ./target/release/perfbench $ARGS \
  --samples 1 --warmup 0 --perf-dir "$OUT/perf" > "$OUT/ids-arm2.log" 2>&1
echo "ids arm2 exit=$? $(date -Is)"
INFERNO_DECODE_IDS=1 timeout 900 ./target/release/perfbench $ARGS \
  --samples 1 --warmup 0 --perf-dir "$OUT/perf" > "$OUT/ids-control2.log" 2>&1
echo "ids control2 exit=$? $(date -Is)"
{
  for f in burst-control burst-arm ids-arm2 ids-control2; do
    echo "--- $f"
    grep -E "^decode: median|^decode ids" "$OUT/$f.log" | cut -c1-400
  done
  echo "ids md5:"
  for f in burst-control burst-arm ids-arm2 ids-control2; do
    printf "%s " "$f"
    grep "^decode ids" "$OUT/$f.log" | sed 's/^decode ids ([0-9]*): //' | sha256sum | cut -d' ' -f1
  done
} | tee "$N/brn-bursts.txt"

echo "=== 3. default-path digest x2 (16384) $(date -Is)"
timeout 3600 env INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release --test real_determinism -- --nocapture > "$N/brn-det-default.log" 2>&1
echo "det exit=$?"
grep -E "ROW-DIGEST|differ|test result" "$N/brn-det-default.log" | tail -6

echo "=== 4. gemm-gemv suite (includes the updated f16 quantiser/kernel test) $(date -Is)"
( cd core && timeout 2400 zig build test-gemm-gemv ) > "$N/brn-test-gemm-gemv.log" 2>&1
echo "gemm-gemv exit=$?"
grep -E "f16 scales|FAIL|error:|test result" "$N/brn-test-gemm-gemv.log" | tail -8

echo "=== 5. T=66 control leg (default) $(date -Is) load=$(cut -d' ' -f1-3 /proc/loadavg)"
timeout 5400 ./target/release/qualitygate --base "$BASE" \
  --chunks 100 --kld-t 66 --out "$OUT/kldT66-control" > "$N/brn-kldT66-control.log" 2>&1
echo "control exit=$? $(date -Is)"
grep -E "^KLD mean|^PPL |same top-1|^KLD median|^AT OR|^BELOW|^wall " "$N/brn-kldT66-control.log" | tail -8
echo "=== W13-BUY B-RN batch done $(date -Is) load=$(cut -d' ' -f1-3 /proc/loadavg)"
