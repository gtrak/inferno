#!/usr/bin/env bash
# Print the PID holding the measuring lock, or nothing if it is free.
#
# `fuser /tmp/inferno-gpu.lock` is the WRONG tool: it lists every process with
# the file OPEN, which includes every lane waiting in flock. Using it made the
# first guards refuse whenever a lane was merely queued. /proc/locks distinguishes
# the holder (the line without `->`) from waiters (the `->` lines).
set -u -o pipefail
lock="${1:-/tmp/inferno-gpu.lock}"
[ -e "$lock" ] || exit 0
ino="$(stat -c %i "$lock" 2>/dev/null)" || exit 0
[ -n "$ino" ] || exit 0
# Holder line:    `17: FLOCK  ADVISORY  WRITE 3997897 00:1d:128816983 0 EOF`
# Waiter line:    `17: -> FLOCK  ADVISORY  WRITE 4005113 00:1d:128816983 0 EOF`
# So the holder is the FLOCK at field 2, and the inode is the tail of field 6
# after `major:minor:`. A waiter has `->` at field 2 and must never be reported.
awk -v ino="$ino" '
  $2 == "FLOCK" && $6 ~ (":" ino "$") { print $5; exit }
' /proc/locks 2>/dev/null
