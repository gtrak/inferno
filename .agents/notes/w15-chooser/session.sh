#!/usr/bin/env bash
# W15-CHOOSER served window: one lock acquisition, no builds. Control chooser
# (trunk speculate.rs/drafter.rs) then arm chooser (served cost + measured
# chain prior), same harness arms and prompts, same window.
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-15
OUT=/tmp/w15-chooser
MODEL=${HOME}/models/qwen38-flash-next-nvfp4
COMMON="INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=${MODEL}"
stamp() { echo "=== $* load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"; }
cd "$ROOT" || exit 1

stamp "session open"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "=== git: $(git rev-parse HEAD) $(git status --porcelain | wc -l) dirty"
echo "=== binaries"
sha256sum "$OUT/ctl/mtp_server_throughput" "$OUT/arm/mtp_server_throughput"

stamp "control chooser (trunk speculate.rs/drafter.rs)"
timeout 1500 env $COMMON "$OUT/ctl/mtp_server_throughput" --nocapture > "$OUT/ctl.log" 2>&1
echo "ctl exit=$?"
grep -E "timed counters|off \(bracket\)|arm:" "$OUT/ctl.log" | tail -30

stamp "arm chooser (served cost + measured chain prior)"
timeout 1500 env $COMMON "$OUT/arm/mtp_server_throughput" --nocapture > "$OUT/arm.log" 2>&1
echo "arm exit=$?"
grep -E "timed counters|off \(bracket\)|arm:" "$OUT/arm.log" | tail -30

stamp "session close"
free -m | head -2
grep -E 'MemTotal|MemFree|Buffers|^Cached' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
