#!/usr/bin/env bash
# W21-KERNBENCH harness build. CPU-only; run outside any other lane's measurement window.
set -u -o pipefail
src=$(cd "$(dirname "$0")" && pwd)
tree=$(git rev-parse --show-toplevel)
bin=${KERNBENCH_BIN:-/tmp/w21-kernbench/bin}
mkdir -p "$bin"
nvcc=/usr/local/cuda-13.2/bin/nvcc
arch="-gencode=arch=compute_120a,code=sm_120a -D__CUDA_ARCH_SPECIFIC__=1"
base="-O3 -std=c++17 $arch -I$src -I$tree"
basalt=/home/gary/opt/basalt/git
binc="-I$basalt/include -I$basalt/src"

targets="${*:-ours_hyper theirs_hyper ours_router theirs_router ours_q8 theirs_q8 ours_gdn_state ours_gdn_prologue theirs_gdn}"

for t in $targets; do
  case "$t" in
    ours_*|hc8_*) extra="$base" ;;
    theirs_*) extra="$base $binc -L$basalt/build" ;;
  esac
  libs=""
  case "$t" in
    theirs_hyper) libs="-lmodel_qwen4exp_kernels -lkernels -lcore -ldense -lmmq -lggml_quants -lplatform" ;;
    theirs_router|theirs_gdn) libs="-lkernels -lcore -lplatform -lggml_quants -lmmq -ldense" ;;
    theirs_q8) libs="-lmodel_qwen4exp_kernels -lkernels -lcore -ldense -lmmq -lggml_quants -lplatform" ;;
  esac
  echo "== build $t"
  timeout 900 "$nvcc" $extra -c "$src/$t.cu" -o "$bin/$t.o" 2>&1 | tail -12
  [ -f "$bin/$t.o" ] && timeout 300 g++ "$bin/$t.o" -o "$bin/$t" -L/usr/local/cuda-13.2/lib64 -L$basalt/build $libs -lcudart -lcuda -lpthread 2>&1 | tail -20
  st=${PIPESTATUS[0]}
  if [ "$st" != 0 ]; then echo "FAILED $t (status $st)"; fi
done
