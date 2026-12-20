#!/usr/bin/env bash
# W16-SERVED2 wrapper: the running session script passes `--samples 1`, which
# perfbench refuses (fewer than six); the warm-up engine load is the point, so
# the wrapper asks for six samples of the same 64-step decode.
args=()
prev=""
for a in "$@"; do
  if [ "$prev" = "--samples" ]; then a=6; fi
  args+=("$a")
  prev="$a"
done
exec /tmp/w16-served2/perfbench.real "${args[@]}"
