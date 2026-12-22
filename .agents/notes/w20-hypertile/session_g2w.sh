#!/usr/bin/env bash
set -u -o pipefail
bash /tmp/w20-hypertile/session_g2.sh
rc2=$?
bash /tmp/w20-hypertile/session_w.sh
rcw=$?
echo "=== g2w wrapper: g2=$rc2 w=$rcw"
exit 0
