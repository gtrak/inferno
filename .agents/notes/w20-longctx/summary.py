#!/usr/bin/env python3
"""Per-chunk wall + rank fetch table from a `perfbench --scenario stream` log.

Reads the `stream chunk=` lines (one per chunk per sample) and the
`perfbench: rank N:` lines the FETCH_AUDIT prints after each chunk, and prints
the median over samples of the chunk wall and the per-rank cold fetches /
exposed ms for the last chunk of each sample.
"""
import re
import statistics
import sys

def parse(path):
    chunks = {}   # index -> list of (context, tokens, ms, t_s)
    ranks = {}    # (chunk_index, rank) -> list of dict
    cur = 0
    rank_pat = re.compile(
        r"perfbench: rank (\d+): forward ([\d.]+) ms, moe ([\d.]+) ms, hop ([\d.]+) ms "
        r"\(move ([\d.]+) ms, wait ([\d.]+) ms\), compute ([\d.]+) ms, cold fetches (\d+), "
        r"fetch ([\d.]+) GB at ([\d.]+) GB/s over ([\d.]+) ms span, assemble ([\d.]+) ms, "
        r"exposed ([\d.]+) ms, overlapped ([\d.]+) ms")
    chunk_pat = re.compile(r"^stream chunk=(\d+) context=(\d+) tokens=(\d+) ms=([\d.]+) t_s=(\d+)")
    for line in open(path, errors="replace"):
        m = chunk_pat.match(line)
        if m:
            i = int(m.group(1))
            chunks.setdefault(i, []).append((int(m.group(2)), int(m.group(3)),
                                             float(m.group(4)), int(m.group(5))))
            cur = i
            continue
        m = rank_pat.search(line)
        if m:
            ranks.setdefault((cur, int(m.group(1))), []).append(dict(
                fwd=float(m.group(2)), moe=float(m.group(3)), hop=float(m.group(4)),
                move=float(m.group(5)), wait=float(m.group(6)), compute=float(m.group(7)),
                fetches=int(m.group(8)), gb=float(m.group(9)), gbs=float(m.group(10)),
                span=float(m.group(11)), assemble=float(m.group(12)),
                exposed=float(m.group(13)), overlapped=float(m.group(14))))
    return chunks, ranks

def main():
    for path in sys.argv[1:]:
        chunks, ranks = parse(path)
        if not chunks:
            print(f"{path}: no stream chunk lines"); continue
        print(f"== {path}")
        print("chunk  context  tokens   median_ms     t/s   n")
        for i in sorted(chunks):
            rows = chunks[i]
            ms = statistics.median(r[2] for r in rows)
            ctx, tok = rows[0][0], rows[0][1]
            print(f"{i:5d} {ctx:8d} {tok:7d} {ms:10.1f} {tok*1000/ms:6.0f} {len(rows):3d}")
        if ranks:
            print("  deep chunk per-rank medians (last chunk index seen):")
            last = max(chunks)
            for r in range(4):
                rs = ranks.get((last, r))
                if not rs: continue
                med = lambda k: statistics.median(x[k] for x in rs)
                print(f"   rank {r}: fwd {med('fwd'):8.1f} moe {med('moe'):8.1f} "
                      f"hop {med('hop'):8.1f} (wait {med('wait'):8.1f}) compute {med('compute'):8.1f} "
                      f"fetches {med('fetches'):8.0f} {med('gb'):7.1f} GB at {med('gbs'):5.2f} GB/s "
                      f"span {med('span'):8.1f} exposed {med('exposed'):7.1f} assemble {med('assemble'):7.1f}")

if __name__ == "__main__":
    main()
