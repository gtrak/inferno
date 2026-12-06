#!/usr/bin/env bash
# Run a command holding the GPU exclusively.
#
# Three times a co-tenant's GPU memory turned a resource refusal into a
# "regression": I-079 (false revert), stage 98 (`vram_below_resident_set` read as
# a BF16-arm defect) and stage 100 (five `kernels.moe.*` oracle failures read as
# the dense-HMMA flip breaking MoE). Printing `nvidia-smi` was never the check.
#
# Usage: tools/gpu-lock.sh <command ...>
# Refuses rather than queues if a card is already occupied: a lane that waits
# silently for 40 min looks identical to a hang.
set -u -o pipefail
lock=/tmp/inferno-gpu.lock
limit="${INFERNO_GPU_WAIT:-1800}"

if [ "$#" -lt 1 ]; then
  echo "usage: tools/gpu-lock.sh <command ...>" >&2
  exit 64
fi


exec 9>"$lock" || { echo "gpu-lock: cannot open $lock" >&2; exit 65; }
if ! flock -w "$limit" 9; then
  echo "gpu-lock: another lane held the GPU for ${limit}s; refusing to start" >&2
  exit 66
fi

used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ' | sort -rn | head -1)"
if [ -n "$used" ] && [ "$used" -gt 1024 ]; then
  echo "gpu-lock: ${used} MiB in use on the busiest card; refusing to measure beside a co-tenant" >&2
  exit 67
fi

echo "gpu-lock: acquired ($(date -Is), busiest card ${used:-?} MiB)"
# gate.sh refuses to run without this, so a gate can only ever be reached from
# inside the lock. That is the point: the check has to be at the entry point,
# not in the discipline of whoever is running it.
export INFERNO_GPU_LOCKED=1
"$@"
status=$?
echo "gpu-lock: released (status ${status})"
exit "$status"
