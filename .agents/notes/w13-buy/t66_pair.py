#!/usr/bin/env python3
"""W13-BUY: paired per-row analysis of the four T=66 100-chunk gates against the
recorded control (0.05482).

Rows are (chunk, pos, target, nll, nll_base, kld, same, top, top_base, dlogp),
identical keys across all five files. Reports per-arm delta vs control with
row SE, chunk-cluster SE and bootstrap CI, trimmed means, tail concentration,
and cross-arm correlations of the per-row delta.
"""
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
                raise SystemExit(f"{path}: bad row {p[:3]}")
            out.append(
                (
                    int(p[0]),
                    int(p[1]),
                    int(p[2]),
                    float(p[3]),
                    float(p[4]),
                    float(p[5]),
                    int(p[6]),
                    int(p[7]),
                    int(p[8]),
                    float(p[9]),
                )
            )
    return out


def cluster_stats(chunks, deltas):
    by = {}
    for c, d in zip(chunks, deltas):
        by.setdefault(c, []).append(d)
    means = [statistics.fmean(v) for v in by.values()]
    se = statistics.stdev(means) / math.sqrt(len(means))
    # deterministic bootstrap over chunk clusters
    state = 0x9E3779B9
    boots = []
    n = len(means)
    for _ in range(2000):
        tot = 0.0
        for _ in range(n):
            state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
            tot += means[(state >> 33) % n]
        boots.append(tot / n)
    boots.sort()
    return means, se, boots[50], boots[1949]


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "."
    data = {name: read(f"{d}/rows-{name}.tsv") for name in ["ctl"] + ARMS}
    ctl = data["ctl"]
    for name, rows in data.items():
        assert len(rows) == len(ctl), (name, len(rows))
        for i, (a, b) in enumerate(zip(rows, ctl)):
            assert a[:3] == b[:3] and a[8] == b[8], (name, i, a, b)
            assert abs(a[4] - b[4]) <= 1e-6 + 1e-2 * abs(b[4]), (name, i, a, b)
    chunks = [r[0] for r in ctl]
    k0 = [r[5] for r in ctl]
    deltas = {n: [a[5] - b[5] for a, b in zip(data[n], ctl)] for n in ARMS}
    print(f"rows {len(ctl)} chunks {len(set(chunks))} ctl mean {statistics.fmean(k0):.5f}")
    print(f"ctl median {statistics.median(k0):.6f} p99 {sorted(k0)[int(0.99 * len(k0))]:.4f} max {max(k0):.4f}")

    print("\n== per-arm delta vs ctl (same rows)")
    print("arm   mean_d    median_d   frac>0  SErow   SEchunk  bootCI               trim5%    trim2.5%  worse/better")
    for n in ARMS:
        dl = deltas[n]
        mean = statistics.fmean(dl)
        se_row = statistics.stdev(dl) / math.sqrt(len(dl))
        _, se_ch, lo, hi = cluster_stats(chunks, dl)
        s = sorted(dl)
        n5 = int(len(dl) * 0.05)
        n25 = int(len(dl) * 0.025)
        trim5 = statistics.fmean(s[n5 : len(dl) - n5])
        trim25 = statistics.fmean(s[n25 : len(dl) - n25])
        by = {}
        for c, x in zip(chunks, dl):
            by.setdefault(c, []).append(x)
        means = [statistics.fmean(v) for v in by.values()]
        worse = sum(1 for m in means if m > 0)
        print(
            f"{n:4s} {mean:+.6f} {statistics.median(dl):+.2e} {sum(1 for x in dl if x > 0)/len(dl):.3f}  "
            f"{se_row:.6f} {se_ch:.6f} [{lo:+.5f},{hi:+.5f}] {trim5:+.6f} {trim25:+.6f} {worse}/{len(means)-worse}"
        )

    print("\n== delta concentration in the control tail (share of total delta by control KLD quantile)")
    order = sorted(range(len(ctl)), key=lambda i: k0[i])
    for n in ARMS:
        dl = deltas[n]
        total = sum(dl)
        parts = []
        for lo_frac, hi_frac in ((0, 0.5), (0.5, 0.9), (0.9, 0.99), (0.99, 1.0)):
            idx = order[int(lo_frac * len(order)) : int(hi_frac * len(order))]
            parts.append(sum(dl[i] for i in idx))
        print(
            f"{n:4s} total {total:+.5f}  <p50 {parts[0]:+.5f}  p50-90 {parts[1]:+.5f}  "
            f"p90-99 {parts[2]:+.5f}  >p99 {parts[3]:+.5f}  top3rows "
            + " ".join(f"{x:+.3f}" for x in sorted(dl, reverse=True)[:3])
        )

    print("\n== cross-arm correlation of per-row deltas")
    def corr(a, b):
        ma, mb = statistics.fmean(a), statistics.fmean(b)
        va = sum((x - ma) ** 2 for x in a)
        vb = sum((x - mb) ** 2 for x in b)
        cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
        return cov / math.sqrt(va * vb) if va > 0 and vb > 0 else float("nan")

    names = ARMS
    print("      " + " ".join(f"{n:>8s}" for n in names))
    for a in names:
        print(f"{a:4s} " + " ".join(f"{corr(deltas[a], deltas[b]):+8.3f}" for b in names))

    print("\n== up+down vs hc8 row-wise")
    s = [deltas["up"][i] + deltas["down"][i] for i in range(len(ctl))]
    diff = [deltas["hc8"][i] - s[i] for i in range(len(ctl))]
    print(
        f"sum(down+up) mean {statistics.fmean(s):+.6f} vs hc8 {statistics.fmean(deltas['hc8']):+.6f}; "
        f"hc8-(down+up) mean {statistics.fmean(diff):+.6f} median {statistics.median(diff):+.2e} "
        f"frac>0 {sum(1 for x in diff if x > 0)/len(diff):.3f}"
    )
    print(f"corr(down,up) {corr(deltas['down'], deltas['up']):+.3f}")

    print("\n== row 0 and the 10 largest control KLD rows")
    for i in order[-10:]:
        r = ctl[i]
        print(
            f"chunk {r[0]:3d} pos {r[1]:3d} ctl {k0[i]:.4f}  "
            + " ".join(f"{n}:{deltas[n][i]:+.4f}" for n in ARMS)
        )

    print("\n== paired nll and dlogp shifts")
    for n in ARMS:
        dln = [a[3] - b[3] for a, b in zip(data[n], ctl)]
        dlogp = [a[9] - b[9] for a, b in zip(data[n], ctl)]
        print(
            f"{n:4s} mean d(nll) {statistics.fmean(dln):+.6f} median {statistics.median(dln):+.2e}  "
            f"mean d(dlogp) {statistics.fmean(dlogp):+.6f} median {statistics.median(dlogp):+.2e}"
        )


if __name__ == "__main__":
    main()
