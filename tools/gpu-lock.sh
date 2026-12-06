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

# A *probe* must not block for half an hour. Passing `true` (or any no-op) as the
# command, or asking explicitly, gets a short wait so a lane can decide "not now"
# and go and do work that does not need the box. DK lost four minutes of a
# two-hour budget parked in `gpu-lock.sh true` before this existed.
if [ "${1:-}" = "true" ] || [ "${1:-}" = ":" ]; then
  limit="${INFERNO_GPU_WAIT:-5}"
fi
card=""

# `--card N` claims ONE card instead of the whole box, so four independent lanes
# can screen arms in parallel. Screening only: a wall number taken four-up is not
# a wall number, because the engine is host-bound (copies are 46-60 % of the wall)
# and the lanes share a 24-thread CPU. Tier C (confirmation) always uses the
# global lock.
if [ "${1:-}" = "--card" ]; then
  card="${2:-}"
  case "$card" in
    0|1|2|3) ;;
    *) echo "gpu-lock: --card needs 0..3" >&2; exit 64 ;;
  esac
  shift 2
  lock="/tmp/inferno-gpu-card${card}.lock"
fi

if [ "$#" -lt 1 ]; then
  echo "usage: tools/gpu-lock.sh <command ...>" >&2
  exit 64
fi


exec 9>"$lock" || { echo "gpu-lock: cannot open $lock" >&2; exit 65; }
if ! flock -w "$limit" 9; then
  echo "gpu-lock: another lane held the GPU for ${limit}s; refusing to start" >&2
  exit 66
fi

if [ -n "$card" ]; then
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$card" | tr -d ' ')"
else
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ' | sort -rn | head -1)"
fi
if [ -n "$used" ] && [ "$used" -gt 1024 ]; then
  echo "gpu-lock: ${used} MiB in use on the busiest card; refusing to measure beside a co-tenant" >&2
  exit 67
fi

if [ -n "$card" ]; then
  export CUDA_VISIBLE_DEVICES="$card"
  echo "gpu-lock: acquired card $card ($(date -Is), ${used:-?} MiB) — screening tier: do not quote a wall from here"
else
  echo "gpu-lock: acquired whole box ($(date -Is), busiest card ${used:-?} MiB)"
fi
# gate.sh refuses to run without this, so a gate can only ever be reached from
# inside the lock. That is the point: the check has to be at the entry point,
# not in the discipline of whoever is running it.
export INFERNO_GPU_LOCKED=1
"$@"
status=$?
echo "gpu-lock: released (status ${status})"
exit "$status"
