#!/usr/bin/env python3
"""Per-row analysis of one qualitygate arm pair (rows.tsv from two --out dirs).

Columns (chunk, pos, target, nll, nll_base, **kld**, same, top, top_base,
dlogp) -- basalt's own ten-column `rows.tsv`, so column 5 is the KLD. This reproduces the statistic the
kld-cert-decode note reports: the mean delta with its row SE and 100-chunk
cluster-robust SE, a chunk bootstrap CI, the median, the tail counts and the
trimmed means.
"""
import sys
import statistics


def read(path):
    rows = []
    with open(path) as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if not parts:
                continue
            try:
                chunk = int(parts[0])
                pos = int(parts[1])
                token = int(parts[2])
                # column 5 is the KLD; 3 and 4 are our nll and the base's
                kld = float(parts[5])
            except ValueError:
                continue
            rows.append((chunk, pos, token, kld))
    return rows


def main():
    arm_path, ctl_path = sys.argv[1], sys.argv[2]
    arm = read(arm_path)
    ctl = read(ctl_path)
    if len(arm) != len(ctl):
        print(f"row count differs: arm {len(arm)} control {len(ctl)}")
    n = min(len(arm), len(ctl))
    deltas = []
    keyed = []
    for i in range(n):
        if arm[i][:3] != ctl[i][:3]:
            raise SystemExit(f"row {i} is not the same (chunk, pos, token)")
        d = arm[i][3] - ctl[i][3]
        deltas.append(d)
        keyed.append((arm[i][0], d))
    mean = statistics.fmean(deltas)
    sd = statistics.stdev(deltas)
    se_rows = sd / (n ** 0.5)
    chunks = {}
    for chunk, d in keyed:
        chunks.setdefault(chunk, []).append(d)
    chunk_means = [statistics.fmean(v) for v in chunks.values()]
    se_chunks = statistics.stdev(chunk_means) / (len(chunk_means) ** 0.5)
    # deterministic chunk bootstrap
    state = 0x9E3779B9
    boots = []
    for _ in range(2000):
        total = 0.0
        for _ in range(len(chunk_means)):
            state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
            total += chunk_means[(state >> 33) % len(chunk_means)]
        boots.append(total / len(chunk_means))
    boots.sort()
    lo, hi = boots[50], boots[1949]
    trimmed = {}
    for frac in (0.005, 0.01, 0.025, 0.05):
        k = int(n * frac)
        trimmed[frac] = statistics.fmean(sorted(deltas)[k:n - k])
    big = sum(1 for d in deltas if abs(d) > 1e-3)
    bigger = sum(1 for d in deltas if abs(d) > 1e-2)
    huge = sum(1 for d in deltas if abs(d) > 0.1)
    print(f"rows {n}  chunks {len(chunk_means)}")
    print(f"arm  KLD mean {statistics.fmean(r[3] for r in arm[:n]):.5f}")
    print(f"ctl  KLD mean {statistics.fmean(r[3] for r in ctl[:n]):.5f}")
    print(f"delta mean {mean:+.6f}  median {statistics.median(deltas):+.3e}")
    print(f"SE rows {se_rows:.6f} (z {mean / se_rows:+.2f})  95% CI [{mean - 1.96 * se_rows:+.6f}, {mean + 1.96 * se_rows:+.6f}]")
    print(f"SE chunks {se_chunks:.6f} (z {mean / se_chunks:+.2f})  bootstrap 95% CI [{lo:+.6f}, {hi:+.6f}]")
    print(f"per-row sd {sd:.4f}  mean |d| {statistics.fmean(abs(d) for d in deltas):.5f}")
    print(f"rows |d|>1e-3 {big}  >1e-2 {bigger}  >0.1 {huge}")
    print(f"chunks worse {sum(1 for m in chunk_means if m > 0)}  better {sum(1 for m in chunk_means if m < 0)}")
    print("trimmed mean " + "  ".join(f"{f*100:g}%: {v:+.6f}" for f, v in trimmed.items()))
    top = sorted(deltas)[-5:][::-1]
    bottom = sorted(deltas)[:5]
    print("largest five " + " ".join(f"{d:+.3f}" for d in top))
    print("smallest five " + " ".join(f"{d:+.3f}" for d in bottom))


if __name__ == "__main__":
    main()
