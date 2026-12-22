#!/usr/bin/env bash
# W20-HC8FIX: build the fix, then queue session B under the box lock.
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-15
OUT=/tmp/w20-hc8fix
cd "$ROOT" || exit 1
before=$(sha256sum "$OUT/bin/mtp_verify" | cut -d' ' -f1)
bash .agents/notes/w20-hc8fix/build_fix.sh > "$OUT/build.out" 2>&1
rc=$?
echo "build rc=$rc" >> "$OUT/build.out"
after=$(sha256sum "$OUT/bin/mtp_verify" | cut -d' ' -f1)
echo "before=$before after=$after" >> "$OUT/build.out"
if [ "$rc" -ne 0 ] || [ "$before" = "$after" ]; then
  echo "build did not produce a new binary; not queueing session B" >> "$OUT/build.out"
  exit 1
fi
INFERNO_GPU_WAIT=3600 timeout 5400 tools/gpu-lock.sh bash .agents/notes/w20-hc8fix/session2.sh \
  > "$OUT/sessionB.out" 2>&1
echo "$?" > "$OUT/sessionB.rc"
