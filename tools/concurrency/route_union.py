#!/usr/bin/env python3
"""MoE route union across N decode sessions, from `INFERNO_ROUTE_DUMP` logs.

The concurrency study (`concurrency-residency-2026-12-17.md`) asks what a decode
step's distinct-expert set is when N sessions' routes are live at once, and
whether that set still fits a rank's expert pool. `route_stats` answers a
different question - adjacent steps of *one* stream, the verify union U(2)/U(3)/
U(5) - so the routes themselves are dumped (`INFERNO_ROUTE_DUMP=1`, one line per
layer per decode step) and paired here.

Usage:
    tools/concurrency/route_union.py --session A=/tmp/w4c/route-A.log \
        --session B=... --session C=... --session D=...

Each log is one perfbench `--scenario decode --dense-mode layer-split` run: four
ranks, the layers of `placement.balanced_ranges` (14/12/10/12), the router's ten
expert ids per layer per step, repeated once per `--samples` pass (the passes are
deduplicated, and a pass that disagrees with the first is reported).
"""

import argparse
import itertools
import statistics
import sys
from collections import defaultdict

# `placement.balanced_ranges`: 14/12/10/12 layers, and the tier's geometry as
# every run of this lane printed it (`tier rank=r: ... resident 480 hot + N pool
# of M tier slabs`).
RANK_LAYERS = {0: (0, 14), 1: (14, 26), 2: (26, 36), 3: (36, 48)}
HOT_SLABS = 480
# The pool each rank holds in the two plans this study quotes: context 4,096
# (this lane's own route runs, `tier rank=r:` lines) and context 262,144 (the
# 232k curve run `/tmp/curve-232k-split14.log`), both with the 480-slab hot set.
POOL_SLABS = {0: 4646, 1: 4815, 2: 4889, 3: 4551}
POOL_SLABS_262K = {0: 3773, 1: 3941, 2: 4016, 3: 3678}
TIER_SLABS = {0: 7168, 1: 6144, 2: 5120, 3: 6144}


def parse_log(path):
    """{(rank, layer): {position: frozenset(ids)}}, plus the positions a pass
    disagreed on."""
    routes = defaultdict(dict)
    conflicts = 0
    for line in open(path):
        if not line.startswith("route dump "):
            continue
        parts = dict(field.split("=", 1) for field in line.split()[2:])
        rank = int(parts["rank"])
        layer = int(parts["layer"])
        pos = int(parts["pos"])
        ids = frozenset(int(value) for value in parts["ids"].split(","))
        key = (rank, layer)
        if pos in routes[key]:
            if routes[key][pos] != ids:
                conflicts += 1
        else:
            routes[key][pos] = ids
    return routes, conflicts


def rank_of(layer):
    for rank, (first, last) in RANK_LAYERS.items():
        if first <= layer < last:
            return rank
    raise SystemExit(f"layer {layer} is on no rank")


def mean(values):
    return statistics.fmean(values) if values else float("nan")


def within_session_union(routes, window):
    """Mean distinct experts over `window` adjacent steps of one stream, per
    layer, then over layers - the quantity `route_stats` prints as U(n)."""
    per_layer = []
    for key in sorted(routes):
        positions = sorted(routes[key])
        counts = [
            len(frozenset().union(*(routes[key][p] for p in positions[i : i + window])))
            for i in range(len(positions) - window + 1)
        ]
        if counts:
            per_layer.append(mean(counts))
    return mean(per_layer), per_layer


def cross_session_union(sessions, layers, shared_positions):
    """Mean distinct experts over N sessions' routes at the same step index."""
    counts = []
    agree = 0
    pairs = 0
    for layer in layers:
        for pos in shared_positions:
            sets = []
            for routes in sessions:
                if pos not in routes[(rank_of(layer), layer)]:
                    break
                sets.append(routes[(rank_of(layer), layer)][pos])
            if len(sets) != len(sessions):
                continue
            counts.append(len(frozenset().union(*sets)))
            pairs += 1
    # What independence would have predicted from the same routes: the union of
    # one session's route at `pos` with another's at a *different* step, so the
    # pair shares no step index and no state. Reported for the two-session case
    # only, which is the pair the pairing question is about.
    other = []
    if len(sessions) > 1:
        positions = list(shared_positions)
        for layer in layers:
            for index, pos in enumerate(positions):
                for offset in (7, 23, 41):
                    partner = positions[(index + offset) % len(positions)]
                    if partner == pos:
                        continue
                    first = sessions[0][(rank_of(layer), layer)].get(pos)
                    second = sessions[1][(rank_of(layer), layer)].get(partner)
                    if first is None or second is None:
                        continue
                    other.append(len(first | second))
    del agree, pairs
    return mean(counts), (mean(other) if other else float("nan"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", action="append", required=True, help="NAME=/path/log")
    parser.add_argument("--burst", type=int, default=64, help="steps in one burst")
    args = parser.parse_args()

    names = []
    sessions = []
    for entry in args.session:
        name, path = entry.split("=", 1)
        routes, conflicts = parse_log(path)
        names.append(name)
        sessions.append(routes)
        positions = sorted({pos for key in routes for pos in routes[key]})
        print(
            f"session {name}: {len(routes)} (rank, layer) rows, "
            f"{len(positions)} distinct positions "
            f"[{positions[0]}..{positions[-1]}], {conflicts} pass disagreements",
            file=sys.stderr,
        )

    layers = sorted({layer for key in sessions[0] for layer in [key[1]]})
    shared = sorted(
        set.intersection(*[{pos for key in s for pos in s[key]} for s in sessions])
    )
    # The final step of a burst is dropped: its route alternates pass to pass
    # (the recorded 65th-id alternation, which nobody consumes), and it is the
    # only position that does. Everything else is identical on every pass.
    shared = shared[: args.burst - 1]
    print(f"\n## 1. Within-session union (control: route_stats' U(n))\n")
    print("| window n | mean distinct experts/layer | rank 0 | rank 1 | rank 2 | rank 3 |")
    print("|---:|---:|---:|---:|---:|---:|")
    for window in (1, 2, 3, 5):
        overall, per_layer = within_session_union(sessions[0], window)
        by_rank = []
        for rank in range(4):
            first, last = RANK_LAYERS[rank]
            values = [
                per_layer[index]
                for index, key in enumerate(sorted(sessions[0]))
                if first <= key[1] < last
            ]
            by_rank.append(mean(values))
        print(
            f"| {window} | **{overall:.2f}** | "
            + " | ".join(f"{value:.2f}" for value in by_rank)
            + " |"
        )

    print(f"\n## 2. Union across N sessions, same step index\n")
    print("| N | mean distinct experts/layer | vs N x 10 | rank 0 | rank 1 | rank 2 | rank 3 |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for count in range(1, len(sessions) + 1):
        chosen = sessions[:count]
        overall, _ = cross_session_union(chosen, layers, shared)
        by_rank = []
        for rank in range(4):
            first, last = RANK_LAYERS[rank]
            rank_layers = [layer for layer in layers if first <= layer < last]
            value, _ = cross_session_union(chosen, rank_layers, shared)
            by_rank.append(value)
        print(
            f"| {count} | **{overall:.2f}** | {overall / (10.0 * count) * 100:.0f} % | "
            + " | ".join(f"{value:.2f}" for value in by_rank)
            + " |"
        )
    independent, other = cross_session_union(sessions[:2], layers, shared)
    print(
        f"\nN=2 at a shared step index: **{independent:.2f}**; the same two "
        f"sessions at *different* step indices: **{other:.2f}** "
        f"(a step-index pairing carries no state across sessions, so the two agree)."
    )

    print(f"\n## 3. Distinct-slab working set over a {args.burst}-step burst\n")
    print("| N sessions | rank | distinct slabs | resident (480 hot + pool) | pool | fits? | excess | slabs/token floor |")
    print("|---:|---:|---:|---:|---:|---|---:|---:|")
    for count in range(1, len(sessions) + 1):
        chosen = sessions[:count]
        for rank in range(4):
            first, last = RANK_LAYERS[rank]
            slabs = set()
            for routes in chosen:
                for (route_rank, layer), by_pos in routes.items():
                    if route_rank != rank:
                        continue
                    for pos in shared:
                        for expert in by_pos[pos]:
                            slabs.add((layer, expert))
            distinct = len(slabs)
            resident = HOT_SLABS + POOL_SLABS[rank]
            excess = max(0, distinct - resident)
            print(
                f"| {count} | {rank} | **{distinct}** | {resident} "
                f"({HOT_SLABS} + {POOL_SLABS[rank]} of {TIER_SLABS[rank]}) | "
                f"{POOL_SLABS[rank]} | {'yes' if excess == 0 else '**no**'} | "
                f"{excess} | {excess / args.burst:.1f} |"
            )

    print(f"\n## 3b. Does the working set outgrow the resident set?\n")
    print("| N | steps | rank 0 | rank 1 | rank 2 | rank 3 | fits 4k plan? | fits 262k plan? |")
    print("|---:|---:|---:|---:|---:|---:|---|---|")
    for count in (1, 2, 4):
        chosen = sessions[:count]
        for steps in (16, 32, 63):
            window = shared[:steps]
            distinct = {}
            for rank in range(4):
                slabs = set()
                for routes in chosen:
                    for (route_rank, layer), by_pos in routes.items():
                        if route_rank != rank:
                            continue
                        for pos in window:
                            for expert in by_pos[pos]:
                                slabs.add((layer, expert))
                distinct[rank] = len(slabs)
            fits_4k = all(
                distinct[rank] <= HOT_SLABS + POOL_SLABS[rank] for rank in range(4)
            )
            fits_262k = all(
                distinct[rank] <= HOT_SLABS + POOL_SLABS_262K[rank] for rank in range(4)
            )
            print(
                f"| {count} | {steps} | "
                + " | ".join(f"{distinct[rank]}" for rank in range(4))
                + f" | {'yes' if fits_4k else '**no**'} | "
                + f"{'yes' if fits_262k else '**no**'} |"
            )

    print(f"\n## 4. Pairwise session overlap (how much of the union is shared)\n")
    print("| pair | mean experts shared per layer | of 10 |")
    print("|---|---:|---:|")
    for first, second in itertools.combinations(range(len(sessions)), 2):
        shared_counts = []
        for layer in layers:
            for pos in shared:
                a = sessions[first][(rank_of(layer), layer)].get(pos)
                b = sessions[second][(rank_of(layer), layer)].get(pos)
                if a is None or b is None:
                    continue
                shared_counts.append(len(a & b))
        print(
            f"| {names[first]}-{names[second]} | "
            f"**{mean(shared_counts):.2f}** | {mean(shared_counts) / 10 * 100:.0f} % |"
        )


if __name__ == "__main__":
    main()
