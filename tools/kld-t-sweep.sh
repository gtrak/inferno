#!/usr/bin/env bash
# Does `--kld-t` change the KLD number?
#
# `qualitygate --kld-t` is a pure batching bound (`per_forward`, bounded by the plan's
# `chunk_tokens`); the scoring rule is fixed at positions first..=n_ctx-2. The 100-chunk gate run uses
# T=66 is **our** measurement condition (`--kld-t 0`, the plan's logits window); basalt's printed
# 0.05568 bar was measured under a different one - 100 chunks, T=3 verify windows through the
# decode path, int8 KV (INDEPENDENT-COMPARE-2026-12-17 §4) - so T=66 is our prefill-path arm
# quoted against their bar, not their condition. At 66 tokens per forward every layer
# touches most of its 512 experts to serve 66 tokens - which is why a 512-token chunk costs 24.25 s
# and the whole run 42 minutes.
#
# If the KLD mean is stable across T, routine gating can run at T=4096 (62x fewer forwards, ~1.7 min
# of link instead of ~106) and the full T=66 / 100-chunk run is reserved for the published
# comparison figure against basalt's bar. If it moves materially, T stays at 66 and the cost is real.
#
# Usage: tools/kld-t-sweep.sh [chunks]   (default 25; each run is a fresh process, box held throughout)
#
# Prints one line per T plus a verdict against the 0.00106 margin (0.05462 measured vs 0.05568 bar).
set -u -o pipefail

chunks="${1:-25}"
base="/home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld"
margin="0.00106"
out_root="/tmp/kld-t-sweep"
model_dir="${INFERNO_MODEL_DIR:-$HOME/models/qwen38-flash-next-nvfp4}"

[ -f "$base" ] || { echo "FAILED: base not found at $base"; exit 1; }

run_one() {
    local t="$1" out="$out_root/T$t"
    rm -rf "$out"
    INFERNO_MODEL_DIR="$model_dir" INFERNO_SHARD_LOAD=1 INFERNO_GPU_LOCKED=1 \
    target/release/qualitygate --base "$base" --chunks "$chunks" --kld-t "$t" --out "$out" \
        > "$out.log" 2>&1
    local status=$?
    local kld
    kld=$(grep -oE "KLD mean [0-9.]+" "$out.log" | tail -1 | awk '{print $3}')
    if [ -z "${kld:-}" ]; then
        echo "T=$t  FAILED (status $status): $(grep -iE 'error|panic|refus' "$out.log" | head -1)"
        return 1
    fi
    printf 'T=%-5s KLD mean %s   (%s)\n' "$t" "$kld" "$(grep -oE 'wall [0-9]+ s' "$out.log" | tail -1)"
    echo "$kld" >> "$out_root/means.txt"
}

mkdir -p "$out_root"
: > "$out_root/means.txt"

echo "== kld-t sweep: $chunks chunks, box held by the caller (gpu-lock)"
for t in 66 512 4096; do
    run_one "$t" || true
done

python3 - "$out_root/means.txt" "$margin" <<'PY'
import sys
vals = [float(x) for x in open(sys.argv[1]).read().split()] if len(open(sys.argv[1]).read().split()) else []
margin = float(sys.argv[2])
if len(vals) < 2:
    print("VERDICT: inconclusive (fewer than two successful runs)")
    raise SystemExit(0)
spread = max(vals) - min(vals)
print(f"spread across T: {spread:.5f}   margin to the bar: {margin:.5f}")
if spread < margin / 4:
    print("VERDICT: STABLE — routine gating may use T=4096; reserve T=66/100-chunk for the "
          "published figure against basalt's bar (their own gate is T=3 decode-path int8-KV)")
elif spread < margin:
    print("VERDICT: STABLE WITHIN THE MARGIN — use T=512 for routine gating, T=66 before publishing")
else:
    print("VERDICT: T MATTERS — keep T=66 and pay the 42 minutes; the cost is real")
PY
