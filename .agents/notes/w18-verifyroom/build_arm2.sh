#!/usr/bin/env bash
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-16
OUT=/tmp/w18-verifyroom
LOGS=$OUT/logs
ARM=$OUT/arm
TESTS=$OUT/tests
ZIG=/usr/lib/zig0.14/bin/zig
NVCC=/usr/local/cuda-13.2/bin/nvcc
mkdir -p "$LOGS" "$ARM" "$TESTS" "$OUT/ptxas" "$OUT/shardlog"
say() { echo "=== $* $(date -u +%FT%TZ)" | tee -a "$LOGS/build_arm2.out"; }
cd "$ROOT" || exit 1
say "build2 open: head=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
for src in gemv elementwise; do
  timeout 300 "$NVCC" -arch=sm_120a --cubin -O3 -lineinfo --ptxas-options=-v \
    core/src/kernels/$src.cu -o "$OUT/ptxas/${src}_arm2.cubin" > "$LOGS/ptxas_${src}_arm2.txt" 2>&1
  say "ptxas $src exit=$?"
done
timeout 2400 cargo build --workspace --release > "$LOGS/build_arm2_cargo.log" 2>&1
say "arm2 cargo build exit=$?"
timeout 1200 cargo test --release -p inferno-host --test mtp_verify --test mtp_measure --test real_determinism --no-run > "$LOGS/build_arm2_tests.log" 2>&1
say "arm2 tests no-run exit=$?"
cp -p target/release/perfbench "$ARM/perfbench"
for t in mtp_verify mtp_measure real_determinism; do
  latest=$(ls -t target/release/build/inferno-host/*/out/${t}-* 2>/dev/null | grep -v '\.d$' | head -1)
  say "arm2 copy $t from $latest"
  cp -p "$latest" "$ARM/$t"
done
say "arm2 sha256: $(sha256sum $ARM/perfbench $ARM/mtp_verify $ARM/mtp_measure $ARM/real_determinism | awk '{print substr($1,1,16), $2}' | tr '\n' ' ')"
cd "$ROOT/core" || exit 1
timeout 1800 "$ZIG" build test-cpu > "$LOGS/test_cpu2.log" 2>&1
say "test-cpu exit=$?"
cd "$ROOT" || exit 1
env -u INFERNO_GPU_WAIT timeout 1200 cargo test --release -p inferno-host --lib > "$LOGS/host_lib2.log" 2>&1
say "host-lib exit=$?"
tail -2 "$LOGS/host_lib2.log" | tee -a "$LOGS/build_arm2.out"
GEN=$(ls -t "$ROOT"/core/.zig-cache/o/*/generated_cubins.zig 2>/dev/null | head -1)
OPT=$(ls -t "$ROOT"/core/.zig-cache/c/*/options.zig 2>/dev/null | head -1)
for pair in "gemv:kernels.gemv." "elementwise:kernels.elementwise."; do
  shard="${pair%%:*}"; filt="${pair#*:}"
  timeout 1800 "$ZIG" test -fPIC -OReleaseSafe \
    --dep generated_cubins --dep golden_quant_nvfp4 --dep golden_quant_fp8_blockwise --dep fixtures_dir \
    -Mroot="$ROOT/core/src/c_api.zig" \
    -Mgenerated_cubins="$GEN" \
    -Mgolden_quant_nvfp4="$ROOT/tests/golden/quant/nvfp4_case.safetensors" \
    -Mgolden_quant_fp8_blockwise="$ROOT/tests/golden/quant/fp8_blockwise_case.safetensors" \
    -Mfixtures_dir="$OPT" -lc \
    --test-filter "$filt" \
    --cache-dir "$ROOT/core/.zig-cache" --global-cache-dir /home/gary/.cache/zig \
    --name "test_${shard}_shard" --zig-lib-dir /usr/lib/zig0.14/lib/ --test-no-exec > "$OUT/shardlog/build_${shard}_shard2.log" 2>&1
  say "$shard shard compile exit=$?"
  BIN=$(ls -t "$ROOT"/core/.zig-cache/o/*/test_${shard}_shard 2>/dev/null | head -1)
  [ -n "$BIN" ] && cp -p "$BIN" "$TESTS/test_${shard}_shard" && sha256sum "$TESTS/test_${shard}_shard" | tee -a "$LOGS/build_arm2.out"
done
say "build2 done"
