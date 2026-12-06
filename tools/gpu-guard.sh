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
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

holder="$("$here/lock-holder.sh" "$lock" 2>/dev/null || true)"
if [ -z "$holder" ]; then
  exit 0
fi
# Walk up our own ancestry: if the holder is us or one of our parents, we are
# the lane that took the lock and there is nothing to refuse.
pid=$$
while [ "$pid" -gt 1 ]; do
  if [ "$pid" = "$holder" ]; then
    exit 0
  fi
  pid="$(awk '{print $4}' "/proc/$pid/stat" 2>/dev/null || echo 0)"
  [ -n "$pid" ] || exit 0
done
echo "gpu-guard: the measuring lock is held by pid $holder; refusing to load the GPU." >&2
echo "gpu-guard: wait for it to clear, or wrap your run in tools/gpu-lock.sh." >&2
exit 67
