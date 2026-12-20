#!/usr/bin/env bash
set -u
cd /home/gary/dev/inferno/.agents/worktrees/slot-20
BIN=target/release/build/inferno-server/5b00adccdc5fbd33/out/mtp_server_throughput-5b00adccdc5fbd33
echo "=== OPEN $(date -u +%FT%TZ) load $(cat /proc/loadavg)"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
free -m | head -2
echo "=== sha $(sha256sum $BIN)"
echo "=== git $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
timeout 1800 env INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=$HOME/models/qwen38-flash-next-nvfp4 "$BIN" --nocapture 2>&1 \
  | gawk '{ print strftime("%H:%M:%S"), $0; fflush() }' > /tmp/w15-served/session3.log
echo "=== TEST EXIT ${PIPESTATUS[0]} $(date -u +%FT%TZ)"
free -m | head -2
echo "=== CLOSE $(date -u +%FT%TZ) load $(cat /proc/loadavg)"
