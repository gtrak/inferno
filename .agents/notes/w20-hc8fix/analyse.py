#!/usr/bin/env python3
"""W20-HC8FIX analysis: the served 3-arm matrix (ctl / target-down / down+draft),
the paired k=4 verify walls, and the k=4 family probe tables.

usage: analyse.py <out dir, e.g. /tmp/w20-hc8fix>
"""
import os
import re
import statistics
import sys

SERVED_DEC = re.compile(
    r"^\s+(?P<arm>.+?)\s{2,}(?P<prompt>A|B|structured)\s+\((?P<tok>\d+) tok\):"
    r"\s+TTFT\s+(?P<ttft>[\d.]+) ms\s+TPOT\s+(?P<tpot>[\d.]+) ms"
    r"\s+decode\s+(?P<tps>[\d.]+) tok/s\s+\(load (?P<load>[\d.]+)\)"
)
SERVED_CNT = re.compile(
    r"^\s+(?P<arm>.+?)\s+(?P<prompt>A|B|structured) timed counters: (?P<rest>.*)$"
)
RANK = re.compile(
    r"rank (\d+): step ([\d.]+) ms unassisted; verify (\d+) rows ([\d.]+) ms; "
    r"wrong-draft verify ([\d.]+) ms \+ refill ([\d.]+) ms"
)
FAMILY = re.compile(
    r"^(?P<name>\S+)\s+(?P<family>\S+)\s+(?P<n>\d+)\s+(?P<brk>[\d.]+)\s+"
    r"(?P<net>[\d.]+)\s+(?P<mb>[\d.]+)\s+(?P<floor>[\d.]+)\s+(?P<room>[+\-\d.]+)\s+"
    r"(?P<gbs>[\d.]+)\s+(?P<bucket>[\d.]+)%"
)
TOTAL = re.compile(
    r"^TOTAL \(4-rank sum.*?\)\s+(?P<n>\d+)\s+(?P<brk>[\d.]+)\s+(?P<net>[\d.]+)"
)
RECORDED = re.compile(r"recorded forward device_ms per rank: (.*)")


def read(path):
    return open(path, errors="replace").read()


def grab(rest, pat, default="?"):
    m = re.search(pat, rest)
    return m.group(1) if m else default


def parse_served(path):
    decodes, counters = [], []
    for line in read(path).splitlines():
        m = SERVED_DEC.match(line)
        if m:
            decodes.append(m.groupdict())
            continue
        m = SERVED_CNT.match(line)
        if m:
            counters.append(m.groupdict())
    return decodes, counters


def parse_family(path):
    rows, total, recorded = [], None, "?"
    for line in read(path).splitlines():
        m = FAMILY.match(line.strip())
        if m:
            rows.append(m.groupdict())
            continue
        m = TOTAL.match(line.strip())
        if m:
            total = m.groupdict()
            continue
        m = RECORDED.search(line)
        if m:
            recorded = m.group(1)
    return rows, total, recorded


def parse_walls(path):
    out = {}
    for m in RANK.finditer(read(path)):
        out[int(m.group(1))] = {
            "step": float(m.group(2)),
            "nrows": int(m.group(3)),
            "verify": float(m.group(4)),
            "wrong": float(m.group(5)),
        }
    return out


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/w20-hc8fix"
    print("=== W20-HC8FIX analysis (%s)" % out)
    print()

    # ------------------------------------------------------------ family probe
    print("== k=4 verify family probe (one recorded 5-row verify forward) ==")
    probes = {}
    for tag in ("ctl", "down", "downfix"):
        p = os.path.join(out, "logs", "probe-k4-%s.log" % tag)
        if not os.path.exists(p):
            print("  probe-%s: missing" % tag)
            continue
        rows, total, recorded = parse_family(p)
        probes[tag] = {r["name"]: r for r in rows}
        print("  %-5s launches %s  net %s  recorded %s" % (
            tag,
            total["n"] if total else "?",
            total["net"] if total else "?",
            recorded,
        ))
        for r in rows:
            if r["family"] == "hyper_read" or "hyper" in r["name"]:
                print("    %-34s %-11s n=%-4s brk %7s net %7s MB %8s GB/s %6s" % (
                    r["name"], r["family"], r["n"], r["brk"], r["net"],
                    r["mb"], r["gbs"],
                ))
    for arm in ("down", "downfix"):
      if "ctl" in probes and arm in probes:
        print("  --- family deltas (%s - ctl), sorted by |net delta| ---" % arm)
        names = sorted(set(probes["ctl"]) | set(probes[arm]))
        deltas = []
        for name in names:
            a = probes["ctl"].get(name)
            b = probes[arm].get(name)
            na = float(a["net"]) if a else 0.0
            nb = float(b["net"]) if b else 0.0
            la = int(a["n"]) if a else 0
            lb = int(b["n"]) if b else 0
            deltas.append((nb - na, name, la, lb, na, nb))
        deltas.sort(key=lambda x: -abs(x[0]))
        for d, name, la, lb, na, nb in deltas:
            if abs(d) < 0.005:
                continue
            print("    %-38s n %4d -> %4d   net %7.3f -> %7.3f  delta %+7.3f" % (
                name, la, lb, na, nb, d,
            ))
    print()

    # ---------------------------------------------------------- served windows
    print("== served windows (5 arms x 3 prompts, 6 samples + 1 warm-up) ==")
    arms = ("off", "fixed k=2", "adaptive", "auto")
    tables = {}
    for tag, prefix in (
        ("ctl", "m-ctl"),
        ("tdown", "m-tdown"),
        ("dd", "m-dd"),
    ):
        p = os.path.join(out, prefix, "harness.log")
        if not os.path.exists(p):
            p = os.path.join(out, "served-%s" % tag, "harness.log")
        if not os.path.exists(p):
            print("  %s: missing" % tag)
            continue
        decodes, counters = parse_served(p)
        t = {}
        for d in decodes:
            t[(d["arm"].strip(), d["prompt"])] = d
        tables[tag] = (t, counters)
        print("  --- %s ---" % tag)
        for arm in sorted(set(k[0] for k in t)):
            cells = []
            for prompt in ("A", "B", "structured"):
                d = t.get((arm, prompt))
                cells.append("%7s" % d["tps"] if d else "      ?")
            print("    %-16s A %s  B %s  S %s" % (arm, cells[0], cells[1], cells[2]))
        for c in counters:
            rest = c["rest"]
            acc = grab(rest, r"accept ([\d.]+)")
            depth = grab(rest, r"mean depth ([\d.]+)")
            verify = grab(rest, r"verify ([\d.]+) ms")
            draft = grab(rest, r"draft ([\d.]+) ms")
            rounds = grab(rest, r"rounds (\d+)")
            hist = grab(rest, r"(k\d+=\d+(?: k\d+=\d+)*)")
            print("    %-13s %-10s rounds %s depth %s accept %s verify %s draft %s %s" % (
                c["arm"].strip().replace("mtp ", ""), c["prompt"],
                rounds, depth, acc, verify, draft, hist,
            ))
    print()
    if all(tag in tables for tag in ("ctl", "tdown", "dd")):
        print("  --- deltas vs ctl (t/s) ---")
        for tag in ("tdown", "dd"):
            print("   %s:" % tag)
            for arm in sorted(set(k[0] for k in tables[tag][0])):
                for prompt in ("A", "B", "structured"):
                    a = tables["ctl"][0].get((arm, prompt))
                    b = tables[tag][0].get((arm, prompt))
                    if not a or not b:
                        continue
                    va, vb = float(a["tps"]), float(b["tps"])
                    print("    %-16s %-10s ctl %7.2f  arm %7.2f  delta %+6.2f (%+.2f %%)" % (
                        arm, prompt, va, vb, vb - va, 100.0 * (vb - va) / va,
                    ))
            print("   %s vs tdown:" % tag)
            for arm in sorted(set(k[0] for k in tables[tag][0])):
                for prompt in ("A", "B", "structured"):
                    a = tables["tdown"][0].get((arm, prompt))
                    b = tables[tag][0].get((arm, prompt))
                    if not a or not b:
                        continue
                    va, vb = float(a["tps"]), float(b["tps"])
                    print("    %-16s %-10s tdown %7.2f  %s %7.2f  delta %+6.2f (%+.2f %%)" % (
                        arm, prompt, va, tag, vb, vb - va, 100.0 * (vb - va) / va,
                    ))
    print()

    # ------------------------------------------------------------- k=4 walls
    print("== paired mtp_verify k=4 verify walls (medians of the 4 ranks) ==")
    for prefix, label in (("", "pre-fix"), ("merged", "merged trunk + draft hc8")):
        for pair in (1, 2, 3):
            stem = "k4wall" if prefix == "" else "k4m"
            ctl = os.path.join(out, "logs", "%s-p%d-ctl.log" % (stem, pair))
            down = os.path.join(out, "logs", "%s-p%d-down.log" % (stem, pair))
            if not (os.path.exists(ctl) and os.path.exists(down)):
                continue
            a, b = parse_walls(ctl), parse_walls(down)
            if not a or not b:
                continue
            va = statistics.median(v["verify"] for v in a.values())
            vb = statistics.median(v["verify"] for v in b.values())
            per_rank = ", ".join(
                "%+.3f" % (b[r]["verify"] - a[r]["verify"]) for r in sorted(a) if r in b
            )
            print("  %s pair %d: ctl %7.3f  down %7.3f  delta %+7.3f ms  per-rank %s" % (
                label, pair, va, vb, vb - va, per_rank,
            ))


if __name__ == "__main__":
    main()
