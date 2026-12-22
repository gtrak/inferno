#!/usr/bin/env bash
# W20-HC8FIX build: the grouped hc8 `down` rows entries + the bit-identity
# test. Runs OUTSIDE any wall window. Record ptxas register counts, rebuild the
# core and the binaries, compile the elementwise shard binary.
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-15
OUT=/tmp/w20-hc8fix
ZIG=/usr/lib/zig0.14/bin/zig
NVCC=/usr/local/cuda-13.2/bin/nvcc
mkdir -p "$OUT/logs" "$OUT/ptxas" "$OUT/bin" "$OUT/tests"
say() { echo "=== $* $(date -u +%FT%TZ)"; }
cd "$ROOT" || exit 1
say "build start head=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"

timeout 600 "$NVCC" -arch=sm_120a --cubin -O3 -lineinfo --ptxas-options=-v \
  core/src/kernels/elementwise.cu -o "$OUT/ptxas/elementwise.cubin" \
  > "$OUT/logs/ptxas-elementwise.txt" 2>&1
say "ptxas exit=$?"
grep -A 2 -E "Compiling entry function 'ew_hyper_down_hc8_rows(3|5)?'" "$OUT/logs/ptxas-elementwise.txt" | head -20

timeout 1800 cargo build --workspace --release > "$OUT/logs/build-cargo.log" 2>&1
say "cargo build exit=$?"
timeout 1200 cargo test --release -p inferno-server --test mtp_server_throughput --no-run \
  > "$OUT/logs/build-server-test.log" 2>&1
say "server test no-run exit=$?"
timeout 1200 cargo test --release -p inferno-host --test mtp_verify --no-run \
  > "$OUT/logs/build-verify-test.log" 2>&1
say "host test no-run exit=$?"

cp -p target/release/perfbench "$OUT/bin/perfbench"
for pair in "server:mtp_server_throughput" "host:mtp_verify"; do
  crate="${pair%%:*}"; t="${pair#*:}"
  latest=$(ls -t target/release/build/inferno-${crate}/*/out/${t}-* 2>/dev/null | grep -v '\.d$' | head -1)
  say "copy $t from $latest"
  cp -p "$latest" "$OUT/bin/$t"
done

GEN=$(ls -t "$ROOT"/core/.zig-cache/o/*/generated_cubins.zig 2>/dev/null | head -1)
OPT=$(ls -t "$ROOT"/core/.zig-cache/c/*/options.zig 2>/dev/null | head -1)
say "gen=$GEN opt=$OPT"
timeout 1800 "$ZIG" test -fPIC -OReleaseSafe \
  --dep generated_cubins --dep golden_quant_nvfp4 --dep golden_quant_fp8_blockwise --dep fixtures_dir \
  -Mroot="$ROOT/core/src/c_api.zig" \
  -Mgenerated_cubins="$GEN" \
  -Mgolden_quant_nvfp4="$ROOT/tests/golden/quant/nvfp4_case.safetensors" \
  -Mgolden_quant_fp8_blockwise="$ROOT/tests/golden/quant/fp8_blockwise_case.safetensors" \
  -Mfixtures_dir="$OPT" -lc \
  --test-filter "kernels.elementwise." \
  --cache-dir "$ROOT/core/.zig-cache" --global-cache-dir /home/gary/.cache/zig \
  --name test_elementwise_shard --zig-lib-dir /usr/lib/zig0.14/lib/ --test-no-exec \
  > "$OUT/logs/build-shard.log" 2>&1
say "shard compile exit=$?"
BIN=$(ls -t "$ROOT"/core/.zig-cache/o/*/test_elementwise_shard 2>/dev/null | head -1)
say "shard bin=$BIN"
[ -n "$BIN" ] && cp -p "$BIN" "$OUT/tests/test_elementwise_shard"
sha256sum "$OUT/bin/"* "$OUT/tests/"* 2>/dev/null | tee "$OUT/binaries.sha"
say "build done"
