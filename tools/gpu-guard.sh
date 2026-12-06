#!/usr/bin/env bash
# Refuse to load a GPU while another lane holds the measuring lock.
#
# `tools/gpu-lock.sh` only serialises lanes that REMEMBER to use it. Two lanes
# ignored it within an hour (DH's full gate, DF's real-checkpoint gate) and both
# produced numbers that had to be discarded. A discipline nobody can enforce is a
# suggestion, so the check now lives at the point of load:
#
# Sourced or executed from a test harness entry point, this returns 67 when the
# lock is held by someone else. Cheap enough to call before every load.
set -u -o pipefail
lock=/tmp/inferno-gpu.lock

if [ ! -e "$lock" ]; then
  exit 0
fi
holders="$(fuser "$lock" 2>/dev/null | tr -s ' ' '\n' | grep -c '[0-9]' || true)"
if [ "${holders:-0}" -eq 0 ]; then
  exit 0
fi
me=$PPID
if fuser "$lock" 2>/dev/null | tr -s ' ' '\n' | grep -qx "$me"; then
  exit 0
fi
echo "gpu-guard: the measuring lock is held by another lane; refusing to load the GPU." >&2
echo "gpu-guard: wait for it to clear, or wrap your run in tools/gpu-lock.sh." >&2
exit 67
