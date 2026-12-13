#!/usr/bin/env python3
"""Per-rank medians from one `tools/longwall.sh` log, plus the layer-cost footer.

One arm is one log. The per-rank lines are printed once per sample, so the
quotable stage segments are medians over the samples; the `layer cost <rank>
total:` footer is printed once (the last forward) and is the per-layer sum the
prescription's prediction is written against. Both are reported, because they
are different quantities: the per-rank `forward` is the stage's duration inside
the pipeline, the footer's `layer_ms` is the work that stage did.
"""
import re
import statistics
import sys

RANK = re.compile(
    r"perfbench: rank (\d): forward ([\d.]+) ms, moe ([\d.]+) ms, hop ([\d.]+) ms "
    r"\(move ([\d.]+) ms, wait ([\d.]+) ms\), compute ([\d.]+) ms, cold fetches (\d+)"
)
FOOTER = re.compile(
    r"layer cost rank=(\d) total: layers=(\d+) slices=(\d+) layer_ms=([\d.]+) "
    r"\(moe ([\d.]+), attn ([\d.]+), rest ([\d.]+)\), embed_or_receive_ms=([\d.]+), "
    r"of which hop_ms=([\d.]+), head_ms=([\d.]+), unattributed_ms=([\d.]+), wall_ms=([\d.]+)"
)
MEDIAN = re.compile(r"forward: median ([\d.]+) ms, p10 ([\d.]+) ms, p90 ([\d.]+) ms over (\d+) samples")
RANGES = re.compile(r"layer ranges (\w+): (\d+)/(\d+)/(\d+)/(\d+) layers by rank")
TIER = re.compile(
    r"loaded: tier addresses (\d+) = (\d+) layers x 512 experts \(layers \[(\d+), (\d+)\)\), "
    r"hot (\d+) in the arena, cold (\d+) from the mapping, pool (\d+) slots"
)
ARENA = re.compile(
    r"loaded: forward open: (\d+) of (\d+) B carved, (\d+) B free on the card"
)


def median(values):
    return statistics.median(values) if values else float("nan")


def main(path):
    ranks = {r: [] for r in range(4)}
    footers = {}
    tiers = {}
    arenas = {}
    ranges = None
    wall = None
    for line in open(path, errors="replace"):
        m = TIER.search(line)
        if m:
            tiers[int(m.group(3))] = dict(
                slabs=int(m.group(1)),
                layers=int(m.group(2)),
                hot=int(m.group(5)),
                cold=int(m.group(6)),
                pool=int(m.group(7)),
            )
            continue
        m = ARENA.search(line)
        if m:
            arenas[int(m.group(1))] = int(m.group(3))
            continue
        m = RANK.search(line)
        if m:
            r = int(m.group(1))
            ranks[r].append(
                dict(
                    forward=float(m.group(2)),
                    moe=float(m.group(3)),
                    hop=float(m.group(4)),
                    wait=float(m.group(6)),
                    compute=float(m.group(7)),
                    fetches=int(m.group(8)),
                )
            )
            continue
        m = FOOTER.search(line)
        if m:
            footers[int(m.group(1))] = dict(
                layers=int(m.group(2)),
                layer_ms=float(m.group(4)),
                moe=float(m.group(5)),
                attn=float(m.group(6)),
                embed=float(m.group(8)),
                hop=float(m.group(9)),
                wall=float(m.group(11)),
            )
            continue
        m = MEDIAN.search(line)
        if m:
            wall = dict(median=float(m.group(1)), p10=float(m.group(2)), p90=float(m.group(3)), n=int(m.group(4)))
            continue
        m = RANGES.search(line)
        if m:
            ranges = (m.group(1), "/".join(m.group(i) for i in range(2, 6)))

    print(f"log {path}")
    print(f"split {ranges[0]} {ranges[1]}" if ranges else "split unknown")
    if wall:
        print(
            f"WALL {wall['median']:.1f} ms (p10 {wall['p10']:.1f} / p90 {wall['p90']:.1f}, "
            f"{wall['n']} samples) = {16384 * 1000 / wall['median']:.0f} t/s"
        )
    else:
        print("WALL not reported")
    print(f"{'rank':>4} {'samples':>7} {'forward':>9} {'compute':>9} {'hop':>8} {'wait':>8} "
          f"{'moe':>8} {'fetches':>8} {'layers':>6} {'layer_ms':>9}")
    for r in range(4):
        rows = ranks[r]
        if not rows:
            continue
        f = footers.get(r, {})
        print(
            f"{r:>4} {len(rows):>7} "
            f"{median([x['forward'] for x in rows]):>9.1f} "
            f"{median([x['compute'] for x in rows]):>9.1f} "
            f"{median([x['hop'] for x in rows]):>8.1f} "
            f"{median([x['wait'] for x in rows]):>8.1f} "
            f"{median([x['moe'] for x in rows]):>8.1f} "
            f"{median([x['fetches'] for x in rows]):>8.0f} "
            f"{f.get('layers', 0):>6} {f.get('layer_ms', float('nan')):>9.1f}"
        )
    segments = [footers[r]["layer_ms"] for r in range(4) if r in footers]
    if len(segments) == 4:
        print(
            f"stage segments (layer_ms sum, last forward): "
            f"{segments[0]:.0f} / {segments[1]:.0f} / {segments[2]:.0f} / {segments[3]:.0f}, "
            f"worst {max(segments):.0f}, mean {sum(segments) / 4:.0f}"
        )
        print(
            "footer hop_ms: "
            + " / ".join(f"{footers[r]['hop']:.0f}" for r in range(4))
            + ";  footer wall_ms: "
            + " / ".join(f"{footers[r]['wall']:.0f}" for r in range(4))
        )
    if tiers:
        print("residency by layer range (the pool is a property of the set, not of a layer):")
        for rank, first in enumerate(sorted(tiers)):
            t = tiers[first]
            print(
                f"  rank {rank} layers [{first:>2}, {first + t['layers']:>2}): "
                f"{t['slabs']} candidate slabs, hot {t['hot']}, pool {t['pool']} slots, "
                f"resident {t['hot'] + t['pool']}, cold-from-mapping {t['cold']}"
            )


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
        print()
