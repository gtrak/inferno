#!/usr/bin/env bash
# W13-PLACEBO: the two T=66 100-chunk placebo arms of the dense quantiser.
#
# PREDICTION + DECISION TABLE, written before either arm runs (rule 14):
#
# Control: recorded deterministic 0.05482 (rows md5 d52fc75ac2ca297237716e7ad104bf9c,
# byte-identical across W11-HC8, W11-Q8S, W12-BUYBACK and W13-BUY binaries).
# Leg 0 re-checks THIS binary's default path against the first 4 chunks of those
# rows (1020 rows byte-for-byte).
#
# Arm P1 (near-zero-E): INFERNO_Q8_PLACEBO_ULP=1 + the 16-byte signature of
# model.language_model.layers.0.linear_attn.in_proj_qkv.weight row 0. One block
# (32 of 3.55e9 dense weights) has its stored f32 block scale moved +1 f16 ulp
# (relative 2^-11..2^-10 ~ 1e-3), codes untouched; every other weight byte is
# the control's. E ~ 5e-10..1e-8 (one block per replica rank).
#   prediction: KLD mean 0.05482 (delta < +0.00005 at the printed 5 decimals);
#               same top-1 92.17%; no top-1 flips expected.
#   decision:   NO FLOOR iff KLD <= 0.05520 (delta <= +0.00038)
#               FLOOR CONFIRMED iff KLD >= 0.05560 (delta >= +0.00078)
#               between -> ambiguous, report.
#
# Arm P2 (larger-E): INFERNO_Q8_SCALE_MANTISSA=7. Every block's stored scale is
# rounded RN-even to 7 mantissa bits while the codes stay on the shipped f32
# grid (the W11-Q8S coherent-scale rule on a coarser grid: 8x the f16 arm's
# relative scale noise, 64x its weight-change energy ~2.9 for the dense
# whitelist). Layout, arena, kernels and plan are the shipped ones - no pool or
# path change.
#   predictions: GRADED (the five-arm common +0.00145 is the second-order
#               convexity term, ~ 1/2 Var_p_ctl(dz), positive and quadratic in
#               the response) -> delta ~ 64 x 0.00145 = +0.093, KLD ~ 0.148
#               (range +0.04..+0.20 if the coefficient is uncertain x2-4).
#             REALIZATION NOISE (zero-mean linear response, no convexity) ->
#               per-row response ~8x -> chunk SE ~0.004 -> KLD 0.0548 +/- 0.01
#               (sign random).
#             CEILING/FLAT -> KLD ~0.0558 +/- 0.002, same as the five arms.
#   response diagnostic: |dnll| median (per-row) should rise from ~0.015 to
#             ~0.12 and |dkld| median from ~0.0033 to ~0.027; if it does not,
#             the arm is not 8x the f16 response and the scaling is off.
#   decision:   GRADED iff KLD >= 0.064 (delta >= +0.009)
#               weak grading 0.0565 < KLD < 0.064 (report the implied coefficient)
#               NO GRADING / CEILING iff KLD <= 0.0565
set -u
cd /home/gary/dev/inferno/.agents/worktrees/slot-19 || exit 1
export INFERNO_MODEL_DIR="$HOME/models/qwen38-flash-next-nvfp4"
export INFERNO_SHARD_LOAD=1
export INFERNO_GPU_LOCKED=1
export INFERNO_GUARD_BANDS=0
BASE=/home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld
N=.agents/notes/w13-placebo
OUT=/tmp/w13-placebo
SIG=8dba353c00bdef3be33b093c0ebcbe3c
mkdir -p "$N" "$OUT"
echo "=== W13-PLACEBO batch start $(date -Is) head=$(git rev-parse --short HEAD) load=$(cut -d' ' -f1-3 /proc/loadavg) mem=$(grep -E '^(MemTotal|MemAvailable|Buffers|Cached):' /proc/meminfo | tr '\n' ' ')"
echo "=== binaries: qualitygate=$(sha256sum target/release/qualitygate | cut -d' ' -f1) perfbench=$(sha256sum target/release/perfbench | cut -d' ' -f1)"

# Rule 10: build under the lock so the arms measure HEAD and no build overlaps
# another lane's measurement (no-op when pre-built).
timeout 1800 cargo build --workspace --release > "$OUT/build-under-lock.log" 2>&1
echo "build exit=$? $(date -Is) head=$(git rev-parse --short HEAD)"
if [ ! -x target/release/qualitygate ]; then
  echo "=== build missing qualitygate, stopping"
  exit 1
fi
echo "=== binaries after build: qualitygate=$(sha256sum target/release/qualitygate | cut -d' ' -f1)"

echo "=== 0. default-path 4-chunk check against the recorded control rows $(date -Is)"
timeout 1800 ./target/release/qualitygate --base "$BASE" --chunks 4 --kld-t 66 \
  --out "$OUT/kldT66-ctl4" > "$OUT/kldT66-ctl4.log" 2>&1
echo "ctl4 exit=$? $(date -Is)"
grep -E "^KLD mean|^AT OR|^BELOW" "$OUT/kldT66-ctl4.log" | tail -2
python3 - "$OUT/kldT66-ctl4/rows.tsv" "$N/rows-ctl.tsv.gz" <<'PY'
import gzip, sys, hashlib
a = open(sys.argv[1], "rb").read()
b = gzip.open(sys.argv[2], "rb").read()
n = len(a)
same = a == b[:n]
print(f"default 4-chunk rows: bytes {n}  matches recorded control first {n}: {same}  md5 {hashlib.md5(a).hexdigest()}")
if not same:
    print("CTL4 MISMATCH - default path differs from the recorded control")
    sys.exit(1)
PY
echo "ctl4 compare exit=$?"

echo "=== 1. near-zero-E arm: INFERNO_Q8_PLACEBO_ULP=1 SIG=$SIG $(date -Is) load=$(cut -d' ' -f1-3 /proc/loadavg)"
INFERNO_Q8_PLACEBO_ULP=1 INFERNO_Q8_PLACEBO_SIG=$SIG timeout 5400 ./target/release/qualitygate \
  --base "$BASE" --chunks 100 --kld-t 66 --out "$OUT/kldT66-ulp" > "$OUT/kldT66-ulp.log" 2>&1
echo "ulp arm exit=$? $(date -Is)"
grep -E "^KLD mean|^PPL |same top-1|^KLD median|^AT OR|^BELOW|^wall " "$OUT/kldT66-ulp.log" | tail -8
echo "placebo matched lines: $(grep -c 'dense_int8 placebo: matching row' "$OUT/kldT66-ulp.log")"
gzip -c "$OUT/kldT66-ulp/rows.tsv" > "$N/rows-ulp.tsv.gz"

echo "=== 2. larger-E arm: INFERNO_Q8_SCALE_MANTISSA=7 $(date -Is) load=$(cut -d' ' -f1-3 /proc/loadavg)"
INFERNO_Q8_SCALE_MANTISSA=7 timeout 5400 ./target/release/qualitygate \
  --base "$BASE" --chunks 100 --kld-t 66 --out "$OUT/kldT66-mant7" > "$OUT/kldT66-mant7.log" 2>&1
echo "mant7 arm exit=$? $(date -Is)"
grep -E "^KLD mean|^PPL |same top-1|^KLD median|^AT OR|^BELOW|^wall " "$OUT/kldT66-mant7.log" | tail -8
echo "placebo announce lines: $(grep -c 'dense_int8 placebo: stored block scales' "$OUT/kldT66-mant7.log")"
gzip -c "$OUT/kldT66-mant7/rows.tsv" > "$N/rows-mant7.tsv.gz"

echo "=== 3. paired analysis $(date -Is)"
python3 "$N/placebo_pair.py" "$N/rows-ctl.tsv.gz" \
  ulp="$N/rows-ulp.tsv.gz" mant7="$N/rows-mant7.tsv.gz" > "$N/placebo-summary.txt" 2>&1
echo "pair exit=$?"
cat "$N/placebo-summary.txt"

for f in kldT66-ulp kldT66-mant7 kldT66-ctl4; do
  gzip -c "$OUT/$f.log" > "$N/$f.log.gz"
done
echo "=== W13-PLACEBO batch done $(date -Is) load=$(cut -d' ' -f1-3 /proc/loadavg)"
