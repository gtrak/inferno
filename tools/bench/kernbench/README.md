# kernbench — ours vs basalt's kernels at the same shapes

Lane W21-KERNBENCH; numbers and verdicts are in
`.agents/tasks/w21-kernbench-2026-12-24.md`.

`ours_*.cu` include this tree's own kernel sources (`core/src/kernels/*.cu`,
`core/src/model/glue.cu`) at the audited grid/block. `theirs_*.cu` link basalt's
prebuilt static libraries from `/home/gary/opt/basalt/git/build` and call their public
launchers (`hc_fused_read`, `router`, `dense_tc`/`dense_tc_pair`/`native_mmvq`,
`dec_gdn_rec`) — override the tree with `BASALT=/path` if it moves.

Every harness flushes L2 (256 MB memset) before each launch and reports the median of
6 samples with 1 warm-up: microseconds, MB, GB/s and % of the 435 GB/s read ceiling
(W21-PEERING), plus the empty-kernel bracket measured in the same process.

Build (from the repo root, outside any other lane's measurement window):

    tools/bench/kernbench/build.sh [target ...]

Run one (hold the box with `tools/gpu-lock.sh`, it is a GPU measurement):

    tools/gpu-lock.sh timeout 300 /tmp/w21-kernbench/bin/ours_hyper
    tools/gpu-lock.sh timeout 300 /tmp/w21-kernbench/bin/ours_hyper hc8
    tools/gpu-lock.sh timeout 300 /tmp/w21-kernbench/bin/theirs_hyper router
