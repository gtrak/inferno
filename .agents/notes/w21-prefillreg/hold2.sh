#!/usr/bin/env bash
# Second hold for W21-PREFILLREG: the family + gap census at the same shape
# (session 2), queued while session 1 is still inside its own hold.
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-20
export INFERNO_GPU_WAIT="${INFERNO_GPU_WAIT:-21600}"
cd "$ROOT" || exit 1
exec tools/gpu-lock.sh bash /tmp/w21-prefillreg/session2.sh
