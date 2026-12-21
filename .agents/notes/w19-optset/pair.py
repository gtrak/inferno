#!/usr/bin/env python3
"""W13-PLACEBO: paired analysis of the T=66 100-chunk placebo arms against the
recorded deterministic control, and the noise-aware re-adjudication of the
historical weight-quantisation arms.

Rows are (chunk, pos, target, nll, nll_base, kld, same, top, top_base, dlogp).
The 95 % CI is a deterministic chunk-cluster bootstrap (2000 resamples over the
100 chunks): the same statistic W13-BUY's t66_pair.py printed, so these numbers
line up with the recorded gates. Under the noise-aware rule a paired delta is
lossless iff its 95 % CI includes 0, rejected iff the lower bound is > 0.

usage: placebo_pair.py <control_rows> [name=arm_rows ...]
"""
import gzip
import math
import os
import statistics
import sys


def open_rows(path):
    if path.endswith(".gz") and os.path.exists(path):
        return gzip.open(path, "rt")
    if os.path.exists(path):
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
                (
                    int(p[0]), int(p[1]), int(p[2]),
                    float(p[3]), float(p[4]), float(p[5]),
                    int(p[6]), int(p[7]), int(p[8]), float(p[9]),
                )
            )
    return out


def chunk_stats(chunks, deltas):
    by = {}
    for c, d in zip(chunks, deltas):
        by.setdefault(c, []).append(d)
    means = [statistics.fmean(v) for v in by.values()]
    se = statistics.stdev(means) / math.sqrt(len(means))
    state = 0x9E3779B9
    n = len(means)
    boots = []
    for _ in range(2000):
        tot = 0.0
        for _ in range(n):
            state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
            tot += means[(state >> 33) % n]
        boots.append(tot / n)
    boots.sort()
    return means, se, boots[50], boots[1949]


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    ctl = read(sys.argv[1])
    arms = []
    for arg in sys.argv[2:]:
        if "=" not in arg:
            raise SystemExit(f"expected name=path, got {arg!r}")
        name, path = arg.split("=", 1)
        arms.append((name, read(path)))
    N = len(ctl)
    chunks = [r[0] for r in ctl]
    k0 = [r[5] for r in ctl]
    nll0 = [r[3] for r in ctl]
    for name, arm in arms:
        assert len(arm) == N, (name, len(arm), N)
        for a, b in zip(arm, ctl):
            assert a[:3] == b[:3], (name, a[:3], b[:3])
            assert a[8] == b[8], (name, a[8], b[8])

    print(f"rows {N} chunks {len(set(chunks))} "
          f"control KLD mean {statistics.fmean(k0):.5f} median {statistics.median(k0):.6f} "
          f"p99 {sorted(k0)[int(0.99 * N)]:.4f} max {max(k0):.4f}")
    print()
    print("arm         KLDmean  delta      med_d     SErow    SEchunk   z     boot95%CI              trim5%    chunks>0  top1flips  |dnll|med  |dkld|med  verdict")
    for name, arm in arms:
        ka = [a[5] for a in arm]
        dk = [a - b for a, b in zip(ka, k0)]
        dn = [a[3] - b for a, b in zip(arm, nll0)]
        mean = statistics.fmean(dk)
        se_row = statistics.stdev(dk) / math.sqrt(N)
        means, se_ch, lo, hi = chunk_stats(chunks, dk)
        z = mean / se_ch if se_ch > 0 else float("nan")
        s = sorted(dk)
        n5 = int(N * 0.05)
        trim5 = statistics.fmean(s[n5:N - n5])
        worse = sum(1 for m in means if m > 0)
        flips = sum(1 for a, b in zip(arm, ctl) if a[7] != b[7])
        if lo > 0:
            verdict = "REJECT (CI lower > 0)"
        elif hi < 0:
            verdict = "ACCEPT (CI upper < 0)"
        else:
            verdict = "ACCEPT (CI includes 0)"
        abs_dn = sorted(abs(x) for x in dn)
        abs_dk = sorted(abs(x) for x in dk)
        print(f"{name:11s} {statistics.fmean(ka):.5f}  {mean:+.6f} {statistics.median(dk):+.2e}  "
              f"{se_row:.6f} {se_ch:.6f} {z:+5.2f} [{lo:+.5f},{hi:+.5f}] {trim5:+.5f}  "
              f"{worse:3d}/100   {flips:4d}     {abs_dn[N // 2]:.3e}  {abs_dk[N // 2]:.3e}   {verdict}")
    print()
    print("notes: delta = arm - control per row; SEchunk from the 100 chunk means; "
          "boot95%CI = deterministic 2000-resample chunk bootstrap of the mean delta; "
          "|dnll|med / |dkld|med are per-row medians of absolute changes (response size).")


if __name__ == "__main__":
    main()
