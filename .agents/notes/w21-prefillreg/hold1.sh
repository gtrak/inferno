#!/usr/bin/env bash
# One lock hold for W21-PREFILLREG session 1 (rule 9: one lock session at a time,
# never co-run with the other lane's hold). Waits behind whichever lane has it.
set -u -o pipefail
ROOT=/home/gary/dev/inferno/.agents/worktrees/slot-20
export INFERNO_GPU_WAIT="${INFERNO_GPU_WAIT:-21600}"
cd "$ROOT" || exit 1
exec tools/gpu-lock.sh bash /tmp/w21-prefillreg/session1.sh
