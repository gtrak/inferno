#!/usr/bin/env python3
"""Parse the W16-SERVED2 harness log into the served table (decodes t/s,
TTFT/TPOT) and the timed counters (round ms, draft/verify, depth histogram)."""
import re
import sys

DEC = re.compile(
    r"^\s+(?P<arm>.+?)\s{2,}(?P<prompt>A|B|structured)\s*\((?P<tok>\d+) tok\):"
    r"\s+TTFT\s+(?P<ttft>[\d.]+) ms\s+TPOT\s+(?P<tpot>[\d.]+) ms"
    r"\s+decode\s+(?P<tps>[\d.]+) tok/s\s+\(load (?P<load>[\d.]+)\)"
)
CNT = re.compile(r"^\s+(?P<arm>.+?) (?P<prompt>A|B|structured) timed counters: (?P<rest>.*)$")

def main(path):
    decodes, counters = [], []
    for line in open(path, errors="replace"):
        m = DEC.match(line.rstrip("\n"))
        if m:
            decodes.append(m.groupdict())
            continue
        m = CNT.match(line.rstrip("\n"))
        if m:
            counters.append(m.groupdict())
    print(f"# {path}: {len(decodes)} decode lines, {len(counters)} counter lines")
    print("\n== served decodes (medians of 6 samples) ==")
    print(f"{'arm':<22} {'prompt':<11} {'TTFT':>8} {'TPOT':>7} {'tok/s':>8} {'load':>6}")
    for d in decodes:
        print(f"{d['arm']:<22} {d['prompt']:<11} {d['ttft']:>8} {d['tpot']:>7} "
              f"{d['tps']:>8} {d['load']:>6}")
    print("\n== timed counters ==")
    print(f"{'arm':<22} {'prompt':<11} {'round':>7} {'draft':>6} {'verify':>7} "
          f"{'T_str':>6} {'accept':>7} depth/rnds")
    for c in counters:
        rest = c["rest"]
        def grab(pat, default="?"):
            m = re.search(pat, rest)
            return m.group(1) if m else default
        print(f"{c['arm']:<22} {c['prompt']:<11} "
              f"{grab(r'round ([\d.]+) ms'):>7} "
              f"{grab(r'draft/rd ([\d.]+) ms'):>6} "
              f"{grab(r'verify/rd ([\d.]+) ms'):>7} "
              f"{grab(r'T_stream ([\d.]+)'):>6} "
              f"{grab(r'accept ([\d.]+)'):>7} "
              f"{grab(r'depth rounds ([^;]*)')} | {grab(r'rounds (\d+ \([\d.]+/req\))')} | "
              f"{grab(r'positions (.*)$')}")

if __name__ == "__main__":
    main(sys.argv[1])
