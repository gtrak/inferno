#!/usr/bin/env python3
"""W21-LIKEFORLIKE — parse the fixture harness log into the like-for-like table.

Reads the harness log (and, when given, the perfbench warm-up / probe logs) and
prints:

* every FIXTURE / FIXTURE-COUNTERS / FIXTURE-SUMMARY / FIXTURE-IDENTITY line,
* the per-arm table: fixture, arm, tokens, t/s (median), ms/token, T, accept,
  depth, round wall,
* the device tier accounting behind the decode wall: per decode step (a
  forward that produced 1 token) the slabs and GB each rank moved over PCIe,
  and the rank-identical `hit=` share, attributed to the request the lines sit
  under.
"""
import re
import statistics
import sys

TIER = re.compile(
    r"tier rank=(\d): hit=([\d.]+) % \(\d+ of \d+ selections\) pcie=(\d+) slabs moved, "
    r"([\d.]+) GB this forward; resident (\d+) hot \+ (\d+) pool of (\d+) tier slabs, "
    r"miss rate ([\d.]+) % of the pool"
)
TOTAL = re.compile(r"copy sites total (\d+) copies, \d+ barriers, host blocked (\d+) us")
FOR = re.compile(r"for (\d+) tokens")


def parse(path):
    fixtures = []
    counters = []
    summaries = []
    identity = []
    arms = []
    # per-request device accounting: (arm, fixture, run) -> list of dicts
    steps = []
    current = None
    with open(path, errors="replace") as handle:
        for line in handle:
            if line.startswith("=== arm:"):
                arms.append(line.strip())
                current = None
                continue
            if "FIXTURE arm=" in line:
                if "FIXTURE-COUNTERS" in line:
                    counters.append(line.strip())
                elif "FIXTURE-SUMMARY" in line:
                    summaries.append(line.strip())
                elif "FIXTURE-IDENTITY" in line:
                    identity.append(line.strip())
                elif "FIXTURE-ARM" in line:
                    arms.append(line.strip())
                elif "skipped" in line:
                    arms.append(line.strip())
                else:
                    fixtures.append(line.strip())
                    m = re.search(r"arm=(\S+) fixture=(\S+) run=(\d+)/(\d+)", line)
                    current = m.groups() if m else None
                continue
            m = TIER.search(line)
            if m:
                rank, hit, slabs, gb, hot, pool, total, miss = m.groups()
                steps.append(
                    {
                        "arm": current[0] if current else "?",
                        "fixture": current[1] if current else "?",
                        "run": int(current[2]) if current else -1,
                        "rank": int(rank),
                        "hit": float(hit),
                        "slabs": int(slabs),
                        "gb": float(gb),
                        "slabs_total": int(total),
                        "miss": float(miss),
                    }
                )
    return fixtures, counters, summaries, identity, arms, steps


def tps(summary):
    m = re.search(r"arm=(\S+) fixture=(\S+) temperature=(\S+) runs=(\d+) tokens=(\S+) "
                  r"tps_median=([\d.]+) tps_mean=([\d.]+) ms_per_token_median=([\d.]+) "
                  r"ttft_ms_median=([\d.]+)", summary)
    return m.groups() if m else None


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/w21-likeforlike/logs/harness.log"
    fixtures, counters, summaries, identity, arms, steps = parse(path)

    print("=== arms")
    for line in arms:
        print(" " + line)
    print()
    print("=== runs")
    for line in fixtures:
        print(" " + line)
    print()
    print("=== summaries")
    for line in summaries:
        print(" " + line)
    print()
    print("=== table (one row per arm/fixture)")
    print(f"{'arm':<14}{'fixture':<8}{'runs':>5}{'tokens':>8}{'t/s':>8}{'ms/tok':>8}{'ttft ms':>9}")
    order = []
    rows = {}
    for summary in summaries:
        got = tps(summary)
        if not got:
            continue
        arm, fixture, temperature, runs, tokens, tmed, tmean, ms, ttft = got
        rows[(arm, fixture)] = (int(runs), tokens, float(tmed), float(ms), float(ttft))
        if fixture not in order:
            order.append(fixture)
    arm_order = []
    for (arm, _) in rows:
        if arm not in arm_order:
            arm_order.append(arm)
    for arm in arm_order:
        for fixture in order:
            if (arm, fixture) not in rows:
                continue
            runs, tokens, tmed, ms, ttft = rows[(arm, fixture)]
            print(f"{arm:<14}{fixture:<8}{runs:>5}{tokens:>8}{tmed:>8.2f}{ms:>8.3f}{ttft:>9.1f}")
    print()
    print("=== speculation counters")
    for line in counters:
        print(" " + line)
    print()
    print("=== sampled identity")
    for line in identity:
        print(" " + line)
    print()
    print("=== PCIe expert fetch per decode step (1-token forwards), by arm/fixture")
    print("(median over the timed runs' decode steps, per rank; GB per step per rank)")
    buckets = {}
    for step in steps:
        buckets.setdefault((step["arm"], step["fixture"], step["rank"]), []).append(step)
    keys = sorted(buckets, key=lambda k: (arm_order.index(k[0]) if k[0] in arm_order else 99, k[1], k[2]))
    print(f"{'arm':<14}{'fixture':<8}{'rank':>5}{'steps':>7}{'med GB':>9}{'med slabs':>11}"
          f"{'med hit%':>10}{'med miss%':>11}")
    for key in keys:
        bucket = buckets[key]
        gbs = statistics.median(s["gb"] for s in bucket)
        slabs = statistics.median(s["slabs"] for s in bucket)
        hits = statistics.median(s["hit"] for s in bucket)
        miss = statistics.median(s["miss"] for s in bucket)
        print(f"{key[0]:<14}{key[1]:<8}{key[2]:>5}{len(bucket):>7}{gbs:>9.3f}{slabs:>11.0f}"
              f"{hits:>10.1f}{miss:>11.1f}")


if __name__ == "__main__":
    main()
