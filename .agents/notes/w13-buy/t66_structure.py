#!/usr/bin/env python3
"""W13-BUY: structure of the T=66 per-row deltas — top-1 flips, nll, tail, and
the change in the 'same as base top-1' indicator."""
import math
import statistics
import sys
import gzip

COLS = ("chunk", "pos", "target", "nll", "nll_base", "kld", "same", "top", "top_base", "dlogp")
ARMS = ["hc8", "down", "up", "q8s"]


def open_rows(path):
    import os as _os
    if _os.path.exists(path):
        return open(path)
    return gzip.open(path + ".gz", "rt")

def read(path):
    out = []
    with open_rows(path) as h:
        for line in h:
            p = line.rstrip("\n").split("\t")
            if len(p) != 10:
                continue
            out.append(
                (int(p[0]), int(p[1]), int(p[2]), float(p[3]), float(p[4]), float(p[5]),
                 int(p[6]), int(p[7]), int(p[8]), float(p[9]))
            )
    return out


d = sys.argv[1] if len(sys.argv) > 1 else "."
data = {n: read(f"{d}/rows-{n}.tsv") for n in ["ctl"] + ARMS}
ctl = data["ctl"]
N = len(ctl)
print(f"rows {N}")

for n in ARMS:
    rows = data[n]
    same_ctl = [a[6] for a in ctl]
    same_arm = [a[6] for a in rows]
    top_ctl = [a[7] for a in ctl]
    top_arm = [a[7] for a in rows]
    flip = [i for i in range(N) if top_ctl[i] != top_arm[i]]
    dk = [rows[i][5] - ctl[i][5] for i in range(N)]
    print(f"\n== {n}")
    print(f"same-as-base top-1: ctl {sum(same_ctl)/N*100:.2f}% arm {sum(same_arm)/N*100:.2f}%")
    print(f"rows where arm top-1 != ctl top-1: {len(flip)} ({len(flip)/N*100:.2f}%)")
    pos = sum(1 for i in flip if dk[i] > 0)
    print(f"  of those, delta>0: {pos}, mean delta on flip rows {statistics.fmean(dk[i] for i in flip):+.4f}"
          f" (sum {sum(dk[i] for i in flip):+.4f})")
    print(f"  mean delta on non-flip rows {statistics.fmean(dk[i] for i in range(N) if top_ctl[i] == top_arm[i]):+.6f}")
    # same-indicator transitions vs base
    gain = sum(1 for i in range(N) if same_arm[i] == 1 and same_ctl[i] == 0)
    loss = sum(1 for i in range(N) if same_arm[i] == 0 and same_ctl[i] == 1)
    print(f"  agrees-with-base gained {gain}, lost {loss}, net {gain - loss}")
    # delta by ctl top-1 agreement
    for flag in (1, 0):
        idx = [i for i in range(N) if same_ctl[i] == flag]
        print(f"  ctl same={flag}: n={len(idx)} mean delta {statistics.fmean(dk[i] for i in idx):+.6f} "
              f"sum {sum(dk[i] for i in idx):+.4f}")
    # nll delta vs kld delta relation
    dn = [rows[i][3] - ctl[i][3] for i in range(N)]
    print(f"  mean d(nll) {statistics.fmean(dn):+.6f} sum {sum(dn):+.4f}; "
          f"frac nll improved {sum(1 for x in dn if x < 0)/N:.3f}")

print("\n== chunk-level delta summary (chunks worse than ctl)")
for n in ARMS:
    rows = data[n]
    by = {}
    for i in range(N):
        by.setdefault(ctl[i][0], []).append(rows[i][5] - ctl[i][5])
    means = [statistics.fmean(v) for v in by.values()]
    med = statistics.median(means)
    print(f"{n:4s} chunk mean delta: min {min(means):+.5f} p25 {sorted(means)[25]:+.5f} med {med:+.5f} "
          f"p75 {sorted(means)[75]:+.5f} max {max(means):+.5f}  positive {sum(1 for m in means if m > 0)}/100")

print("\n== delta sign and size distribution (rows)")
for n in ARMS:
    dk = [data[n][i][5] - ctl[i][5] for i in range(N)]
    th = [0.0001, 0.001, 0.01, 0.1, 1.0]
    print(f"{n:4s} " + " ".join(
        f"|d|>{t}: {sum(1 for x in dk if abs(x) > t)} ({sum(x for x in dk if abs(x) > t)/sum(dk):+.2%} of sum)"
        for t in th))
    print("     " + f"sum of positives {sum(x for x in dk if x > 0):+.3f}  negatives {sum(x for x in dk if x < 0):+.3f}")

print("\n== the top-1 disagreement rows between arms (shared?)")
# how often do all arms disagree from ctl on the same row
for n in ARMS:
    pass
flips = {n: set(i for i in range(N) if data[n][i][7] != ctl[i][7]) for n in ARMS}
print({n: len(s) for n, s in flips.items()})
print("pairwise overlap:")
for a in ARMS:
    print(f"{a:4s} " + " ".join(f"{len(flips[a] & flips[b]):5d}" for b in ARMS))
