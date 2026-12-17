#!/usr/bin/env python3
"""Does another prompt's prefill evict the decoder's working set?

Reads the `tier rank=r:` lines of one `perfbench --scenario decode-after-prefill`
run (`concurrency-residency-2026-12-17.md` §2) and splits them into the three
phases the scenario drives per sample:

* **warm burst** - a decode burst of prompt A whose slabs the pool already holds;
* **prefill** - `--prompt-tokens` of prompt B walked in the plan's prefix chunks
  (512 tokens: `prefix_chunk` halves the plan's 1,024-token chunk);
* **post burst** - the same decode burst of prompt A again, after the prefill.

The tier line's own fields are the answer: `pcie=<n> slabs moved` is the copies a
forward actually issued, `resident 480 hot + <pool> pool of <tier> tier slabs` is
the geometry, and `selections` the distinct (layer, expert) pairs the batch
addressed. A decode step addresses 140 selections on rank 0 (14 layers x 10
experts), a 16-token prompt prefill ~1,145, and a 512-token chunk ~4,600, so the
scenario's own `perfbench: warm rank 0` / `perfbench: post-prefill rank 0`
markers split the log into samples and the selection count splits the arms.
"""

import argparse
import re
import statistics
from collections import defaultdict

TIER = re.compile(
    r"tier rank=(\d): hit=[\d.]+ % \((\d+) of (\d+) selections\) "
    r"pcie=(\d+) slabs moved, ([\d.]+) GB this forward; resident (\d+) hot \+ "
    r"(\d+) pool of (\d+) tier slabs"
)
# One expert slab's image bytes (`perfbench.rs` SLAB_BYTES): the unit the tier's
# own counter is in.
SLAB_BYTES = 2_768_384


def parse(path):
    """The log as a list of either a tier row or a scenario marker."""
    events = []
    for line in open(path):
        match = TIER.match(line)
        if match:
            events.append(
                (
                    "tier",
                    int(match.group(1)),
                    int(match.group(3)),
                    int(match.group(4)),
                    int(match.group(6)),
                    int(match.group(7)),
                    int(match.group(8)),
                )
            )
        elif line.startswith("perfbench: warm rank 0:"):
            events.append(("mark", "warm burst finished"))
        elif line.startswith("perfbench: post-prefill rank 0:"):
            events.append(("mark", "post burst finished"))
    return events


def phase_of(selections):
    """Which forward a rank-0 line is, by the selections it addressed."""
    if selections < 200:
        return "decode step"
    if selections < 2000:
        return "prompt prefill"
    return "chunk prefill"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--steps", type=int, default=16, help="--steps the run used")
    args = parser.parse_args()
    events = parse(args.log)

    per_phase = defaultdict(list)
    geometry = "n/a"
    # `arm` is which arm of the sample the next tier line belongs to. A
    # "warm burst finished" marker closes the warm arm and makes everything
    # until the "post burst finished" marker the prefill-plus-post arm; that
    # marker closes the sample back to the next warm arm.
    arm = "warm"
    for event in events:
        if event[0] == "mark":
            arm = "post" if event[1] == "warm burst finished" else "warm"
            continue
        _, rank, selections, moved, hot, pool, tier = event
        if rank != 0:
            continue
        geometry = f"{hot} hot + {pool} pool of {tier} tier slabs"
        phase = phase_of(selections)
        if phase == "chunk prefill":
            per_phase["chunk prefill"].append(moved)
        elif arm == "warm":
            per_phase[f"warm {phase}"].append(moved)
        else:
            per_phase[f"post {phase}"].append(moved)

    print(f"geometry (rank 0, last line): {geometry}\n")
    print("| phase | lines | slabs moved: median [min, max] | mean | GB moved |")
    print("|---|---:|---|---:|---:|")
    for phase in (
        "warm prompt prefill",
        "warm decode step",
        "chunk prefill",
        "post prompt prefill",
        "post decode step",
    ):
        moved = per_phase.get(phase, [])
        if not moved:
            continue
        print(
            f"| {phase} | {len(moved)} | "
            f"**{statistics.median(moved):.0f}** [{min(moved)}, {max(moved)}] | "
            f"{statistics.fmean(moved):.1f} | {sum(moved) * SLAB_BYTES / 1e9:.2f} |"
        )

    post = per_phase.get("post decode step", [])
    warm = per_phase.get("warm decode step", [])
    # The process's first sample starts with an empty pool, so its warm arm is
    # the cold reference and every later warm arm is the steady control.
    if len(warm) > args.steps:
        steady_warm = warm[args.steps :]
        print(
            f"\nsteady warm decode steps (samples 2..): median "
            f"{statistics.median(steady_warm):.0f} slabs moved "
            f"[{min(steady_warm)}, {max(steady_warm)}]"
        )
    if len(post) > args.steps:
        steady_post = post[args.steps :]
        print(
            f"steady post-prefill decode steps (samples 2..): median "
            f"{statistics.median(steady_post):.0f} slabs moved "
            f"[{min(steady_post)}, {max(steady_post)}]"
        )
    if post:
        print(
            f"first-sample post-prefill decode step: median "
            f"{statistics.median(post[: args.steps]):.0f} slabs moved "
            f"[{min(post[: args.steps])}, {max(post[: args.steps])}]"
        )


if __name__ == "__main__":
    main()
