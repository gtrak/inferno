#!/usr/bin/env python3
"""W13-BUY B-RN gate: pair the arm's T=66 rows.tsv against the recorded control
(rows-ctl.tsv.gz) on (chunk, pos, target) and report the paired delta."""
import gzip, math, statistics, sys

def read(path):
    op = gzip.open if path.endswith(".gz") else open
    rows = []
    with op(path, "rt") as h:
        for line in h:
            p = line.rstrip("\n").split("\t")
            if len(p) != 10:
                continue
            rows.append((int(p[0]), int(p[1]), int(p[2]), float(p[3]), float(p[4]),
                         float(p[5]), int(p[6]), int(p[7]), int(p[8]), float(p[9])))
    return rows

def main():
    arm_path = sys.argv[1]
    ctl_path = sys.argv[2] if len(sys.argv) > 2 else "rows-ctl.tsv.gz"
    arm = read(arm_path)
    ctl = read(ctl_path)
    n = min(len(arm), len(ctl))
    if len(arm) != len(ctl):
        print(f"row count differs: arm {len(arm)} ctl {len(ctl)}")
    deltas = []
    for i in range(n):
        assert arm[i][:3] == ctl[i][:3], (i, arm[i][:3], ctl[i][:3])
        deltas.append(arm[i][5] - ctl[i][5])
    chunks = {}
    for i in range(n):
        chunks.setdefault(ctl[i][0], []).append(deltas[i])
    cm = [statistics.fmean(v) for v in chunks.values()]
    se_c = statistics.stdev(cm) / math.sqrt(len(cm))
    mean = statistics.fmean(deltas)
    se_r = statistics.stdev(deltas) / math.sqrt(n)
    srt = sorted(deltas)
    k5 = int(n * 0.05)
    arm_mean = statistics.fmean(r[5] for r in arm[:n])
    ctl_mean = statistics.fmean(r[5] for r in ctl[:n])
    print(f"rows {n} chunks {len(chunks)}")
    print(f"arm KLD mean {arm_mean:.5f}  ctl {ctl_mean:.5f}")
    print(f"delta mean {mean:+.6f}  median {statistics.median(deltas):+.2e}")
    print(f"SE rows {se_r:.6f} (z {mean/se_r:+.2f})  SE chunks {se_c:.6f} (z {mean/se_c:+.2f})")
    print(f"trimmed 5% {statistics.fmean(srt[k5:n-k5]):+.6f}  chunks worse {sum(1 for m in cm if m>0)}/{len(cm)}")
    # deterministic chunk bootstrap
    state = 0x9E3779B9
    boots = []
    for _ in range(2000):
        tot = 0.0
        for _ in range(len(cm)):
            state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
            tot += cm[(state >> 33) % len(cm)]
        boots.append(tot / len(cm))
    boots.sort()
    print(f"bootstrap 95% CI [{boots[50]:+.6f}, {boots[1949]:+.6f}]")
    print(f"same top-1 arm {sum(r[6] for r in arm[:n])/n*100:.2f}% ctl {sum(r[6] for r in ctl[:n])/n*100:.2f}%")
    print(f"mean |dlogp| arm {statistics.fmean(abs(r[9]) for r in arm[:n]):.5f} ctl {statistics.fmean(abs(r[9]) for r in ctl[:n]):.5f}")
    print(f"max arm {max(r[5] for r in arm[:n]):.4f} ctl {max(r[5] for r in ctl[:n]):.4f}")
    print(f"VERDICT: arm {arm_mean:.5f} vs bar 0.05568 -> inside by {0.05568-arm_mean:+.5f}; "
          f"vs ctl delta {mean:+.6f}")

if __name__ == "__main__":
    main()
