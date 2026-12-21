#!/usr/bin/env python3
"""W19-HC8FLIP analysis: decode bursts, ids, paired verify walls, determinism,
smoke rows, and the served tables (flipped default vs the hc8-off control
window).

usage: analyse.py <notes dir>
"""
import gzip
import hashlib
import os
import re
import statistics
import sys

DEC = re.compile(
    r"decode: median ([\d.]+) ms, p10 ([\d.]+) ms, p90 ([\d.]+) ms over (\d+) samples"
)
FWD = re.compile(r"whole forward ([\d.]+) ms")
RANK = re.compile(
    r"rank (\d+): step ([\d.]+) ms unassisted; verify (\d+) rows ([\d.]+) ms; "
    r"wrong-draft verify ([\d.]+) ms \+ refill ([\d.]+) ms; digests (\d+) control "
    r"positions, (\d+) round\(s\) checked; ids \[([^\]]+)\]"
)
SERVED_DEC = re.compile(
    r"^\s+(?P<arm>.+?)\s{2,}(?P<prompt>A|B|structured)\s+\((?P<tok>\d+) tok\):"
    r"\s+TTFT\s+(?P<ttft>[\d.]+) ms\s+TPOT\s+(?P<tpot>[\d.]+) ms"
    r"\s+decode\s+(?P<tps>[\d.]+) tok/s\s+\(load (?P<load>[\d.]+)\)"
)
SERVED_CNT = re.compile(
    r"^\s+(?P<arm>.+?)\s+(?P<prompt>A|B|structured) timed counters: (?P<rest>.*)$"
)


def read(path):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", errors="replace").read()
    return open(path, errors="replace").read()


def parse_ids(text):
    return [m.strip() for m in re.findall(r"decode ids \(65\): ([0-9,]+)", text)]


def parse_burst(path):
    text = read(path)
    m = DEC.search(text)
    if not m:
        return None
    med, p10, p90, n = map(float, m.groups())
    fw = FWD.search(text)
    return {
        "med": med,
        "p10": p10,
        "p90": p90,
        "n": int(n),
        "ms_tok": med / 64.0,
        "fw": float(fw.group(1)) if fw else None,
        "ids": parse_ids(text),
    }


def parse_verify(path):
    text = read(path)
    rows = []
    for m in RANK.finditer(text):
        rows.append(
            {
                "rank": int(m.group(1)),
                "step": float(m.group(2)),
                "nrows": int(m.group(3)),
                "verify": float(m.group(4)),
                "wrong": float(m.group(5)),
                "refill": float(m.group(6)),
                "dig": int(m.group(7)),
                "rounds": int(m.group(8)),
                "ids": m.group(9),
            }
        )
    return rows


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


def grab(rest, pat, default="?"):
    m = re.search(pat, rest)
    return m.group(1) if m else default


def main():
    notes = sys.argv[1]
    op = os.path.join(notes, "..", "w19-optset")

    print("=== W19-HC8FLIP analysis (notes dir: %s)" % notes)
    print()

    # ---------------------------------------------------------------- smoke
    print("== 4-chunk T=66 smoke (rows byte-identity) ==")
    sess = read(os.path.join(notes, "session.out"))
    for line in sess.splitlines():
        if line.startswith("smoke ") and "matches first" in line:
            print("  " + line)
    for name in ("smoke-off", "smoke-default"):
        text = read(os.path.join(notes, "gates", name + ".log.gz"))
        for pat in (r"^KLD mean.*", r"^wall .*"):
            m = re.search(pat, text, re.M)
            if m:
                print("  %-14s %s" % (name, m.group(0)))
    print()

    # ---------------------------------------------------------- determinism
    print("== real_determinism 16,384 x2 ==")
    for name, label in (
        ("det-default", "default env (flipped: hc8 down + A2 on)"),
        ("det-off", "INFERNO_HYPER_HC8=off"),
    ):
        text = read(os.path.join(notes, "gates", name + ".log.gz"))
        print("  " + label)
        for line in text.splitlines():
            if "ROW-DIGEST" in line or "differ" in line or "test result" in line:
                print("    " + line.strip())
    print()

    # ------------------------------------------------------- decode bursts
    print("== paired 64-step decode bursts (ids on; 6 samples + 1 warm-up) ==")
    bursts = {}
    for name in ("ctl1", "arm1", "ctl2", "arm2"):
        b = parse_burst(os.path.join(notes, "gates", "decode-%s.log.gz" % name))
        bursts[name] = b
        chains = set(b["ids"]) if b["ids"] else set()
        print(
            "  %-5s median %8.3f ms  p10 %8.3f  p90 %8.3f  %6.3f ms/token  "
            "whole forward %s ms  ids lines %d (unique %d)"
            % (
                name,
                b["med"],
                b["p10"],
                b["p90"],
                b["ms_tok"],
                ("%.1f" % b["fw"]) if b["fw"] is not None else "?",
                len(b["ids"]),
                len(chains),
            )
        )
    deltas = [
        ("pair 1 (arm1 - ctl1)", bursts["arm1"]["med"] - bursts["ctl1"]["med"]),
        ("pair 2 (arm2 - ctl2)", bursts["arm2"]["med"] - bursts["ctl2"]["med"]),
        (
            "arm1 vs mean control",
            bursts["arm1"]["med"] - (bursts["ctl1"]["med"] + bursts["ctl2"]["med"]) / 2,
        ),
        (
            "arm2 vs mean control",
            bursts["arm2"]["med"] - (bursts["ctl1"]["med"] + bursts["ctl2"]["med"]) / 2,
        ),
    ]
    for label, d in deltas:
        print("  %-24s %+8.3f ms/64 = %+7.4f ms/token" % (label, d, d / 64.0))
    ctl_med = (bursts["ctl1"]["med"] + bursts["ctl2"]["med"]) / 2
    arm_med = (bursts["arm1"]["med"] + bursts["arm2"]["med"]) / 2
    print(
        "  control mean %.3f ms (%.4f ms/token), arm mean %.3f ms (%.4f ms/token), "
        "delta %+.4f ms/token (%+.2f%%)"
        % (
            ctl_med,
            ctl_med / 64,
            arm_med,
            arm_med / 64,
            (arm_med - ctl_med) / 64,
            100.0 * (arm_med - ctl_med) / ctl_med,
        )
    )
    print()

    # --------------------------------------------------------------- ids
    print("== 64-step ids ==")
    rec_ctl = set(parse_ids(read(os.path.join(op, "decode-control.log.gz"))))
    rec_ctl2 = set(parse_ids(read(os.path.join(op, "decode-control2.log.gz"))))
    rec_down = set(parse_ids(read(os.path.join(op, "decode-down.log.gz"))))
    print(
        "  recorded w19-optset chains: control unique %d (ctl2 %d), down unique %d"
        % (len(rec_ctl), len(rec_ctl2), len(rec_down))
    )
    for name in ("ctl1", "arm1", "ctl2", "arm2"):
        chains = set(bursts[name]["ids"])
        src = []
        for c in chains:
            if c in rec_ctl or c in rec_ctl2:
                src.append("equals recorded pre-flip control")
            elif c in rec_down:
                src.append("equals recorded w19-optset down chain")
            else:
                src.append("NEW")
        print("  %-5s unique chains %d: %s" % (name, len(chains), "; ".join(sorted(set(src)))))
    ctl_chain = sorted(set(bursts["ctl1"]["ids"]))[0].split(",")
    arm_chain = sorted(set(bursts["arm1"]["ids"]))[0].split(",")
    diff = [i for i, (a, b) in enumerate(zip(ctl_chain, arm_chain)) if a != b]
    print(
        "  control == recorded pre-flip control: %s; arm == recorded hc8-down: %s; "
        "arm repeat == arm: %s; ctl repeat == ctl: %s"
        % (
            ",".join(ctl_chain) in rec_ctl,
            ",".join(arm_chain) in rec_down,
            set(bursts["arm1"]["ids"]) == set(bursts["arm2"]["ids"]),
            set(bursts["ctl1"]["ids"]) == set(bursts["ctl2"]["ids"]),
        )
    )
    print(
        "  first ctl-vs-arm divergence: 0-based index %d (1-based token %d); "
        "%d of 65 ids differ"
        % (diff[0], diff[0] + 1, len(diff))
    )
    print("    ctl around divergence:", ",".join(ctl_chain[diff[0] - 2 : diff[0] + 3]))
    print("    arm around divergence:", ",".join(arm_chain[diff[0] - 2 : diff[0] + 3]))
    print()

    # ----------------------------------------------------- verify identity
    print("== mtp_verify identity k=3, guard bands ON, default env ==")
    text = read(os.path.join(notes, "gates", "verify-identity-k3.log.gz"))
    for line in text.splitlines():
        if re.match(r"rank [0-3]: step", line) or "test result:" in line:
            print("  " + line.strip())
    print()

    # -------------------------------------------------------- verify walls
    print("== paired mtp_verify walls (k=1/2/4, STEPS=96, DIGEST=0), 3 interleaved pairs ==")
    for k in (1, 2, 4):
        print("k=%d:" % k)
        pair_deltas = []
        for p in (1, 2, 3):
            c = parse_verify(os.path.join(notes, "gates", "verify-ctl-p%d-k%d.log.gz" % (p, k)))
            a = parse_verify(os.path.join(notes, "gates", "verify-arm-p%d-k%d.log.gz" % (p, k)))
            assert len(c) == 4 and len(a) == 4
            cv = statistics.median([x["verify"] for x in c])
            av = statistics.median([x["verify"] for x in a])
            cw = statistics.median([x["wrong"] for x in c])
            aw = statistics.median([x["wrong"] for x in a])
            cs = statistics.median([x["step"] for x in c])
            as_ = statistics.median([x["step"] for x in a])
            per_rank = [round(a[i]["verify"] - c[i]["verify"], 3) for i in range(4)]
            pair_deltas.append(av - cv)
            print(
                "  p%d: ctl %7.3f [%s]  arm %7.3f [%s]  d=%+.3f  per-rank d=%s  "
                "step %.2f/%.2f  wrong-draft %.2f/%.2f  rounds %d"
                % (
                    p,
                    cv,
                    ", ".join("%.3f" % x["verify"] for x in c),
                    av,
                    ", ".join("%.3f" % x["verify"] for x in a),
                    av - cv,
                    per_rank,
                    cs,
                    as_,
                    cw,
                    aw,
                    c[0]["rounds"],
                )
            )
        print(
            "  k=%d pair deltas %s  mean %+.3f  median %+.3f  (rows %d)"
            % (
                k,
                [round(d, 3) for d in pair_deltas],
                statistics.mean(pair_deltas),
                statistics.median(pair_deltas),
                c[0]["nrows"],
            )
        )
        print()

    # ---------------------------------------------------------------- served
    print("== served window (W17-SERVED4 protocol; 6 samples + 1 warm-up) ==")
    for label, sub in (("arm (flipped default = hc8 down)", "served"), ("ctl (INFERNO_HYPER_HC8=off)", "served-ctl")):
        print("-- " + label)
        warm = read(os.path.join(notes, sub, "warm.log.gz"))
        m = re.search(r"decode: median ([\d.]+) ms.*?over (\d+) samples", warm)
        fw = FWD.search(warm)
        if m:
            print(
                "  warm-up perfbench decode: median %s ms (%s ms/token), whole forward %s ms, %s samples"
                % (m.group(1), "%.3f" % (float(m.group(1)) / 64.0), fw.group(1) if fw else "?", m.group(2))
            )
        decodes, counters = parse_served(os.path.join(notes, sub, "harness-lines.txt"))
        print("  %-20s %-11s %8s %7s %8s" % ("arm", "prompt", "TTFT", "TPOT", "tok/s"))
        for d in decodes:
            print(
                "  %-20s %-11s %8s %7s %8s"
                % (d["arm"], d["prompt"], d["ttft"], d["tpot"], d["tps"])
            )
        print("  timed counters:")
        for c in counters:
            rest = c["rest"]
            print(
                "    %-18s %-10s round %s draft %s verify %s T %s accept %s depth %s"
                % (
                    c["arm"],
                    c["prompt"],
                    grab(rest, r"round ([\d.]+) ms"),
                    grab(rest, r"draft/rd ([\d.]+) ms"),
                    grab(rest, r"verify/rd ([\d.]+) ms"),
                    grab(rest, r"T_stream ([\d.]+)"),
                    grab(rest, r"accept ([\d.]+)"),
                    grab(rest, r"depth rounds (.*?)(?: \| |$)"),
                )
            )
        print()

    # paired served comparison
    print("-- served paired deltas (arm - ctl, same binaries, back-to-back windows)")
    da, ca = parse_served(os.path.join(notes, "served", "harness-lines.txt"))
    dc, cc = parse_served(os.path.join(notes, "served-ctl", "harness-lines.txt"))
    amap = {(d["arm"], d["prompt"]): d for d in da}
    cmap = {(d["arm"], d["prompt"]): d for d in dc}
    camap = {(c["arm"], c["prompt"]): c for c in ca}
    ccmap = {(c["arm"], c["prompt"]): c for c in cc}
    print(
        "  %-20s %-10s %8s %8s %9s %8s   %8s %8s %8s"
        % ("arm", "prompt", "ctl t/s", "arm t/s", "delta", "pct", "ctl R", "arm R", "dR")
    )
    for key in amap:
        a = amap[key]
        c = cmap[key]
        dt = float(a["tps"]) - float(c["tps"])
        pct = 100.0 * dt / float(c["tps"])
        if key not in camap:
            print(
                "  %-20s %-10s %8s %8s %+9.2f %+7.2f%%  %8s %8s %8s"
                % (key[0], key[1], c["tps"], a["tps"], dt, pct, "-", "-", "-")
            )
            continue
        ra = float(camap[key]["rest"].split("round ")[1].split(" ms")[0])
        rc = float(ccmap[key]["rest"].split("round ")[1].split(" ms")[0])
        print(
            "  %-20s %-10s %8s %8s %+9.2f %+7.2f%%  %8.2f %8.2f %+8.2f"
            % (key[0], key[1], c["tps"], a["tps"], dt, pct, rc, ra, ra - rc)
        )
    print()


if __name__ == "__main__":
    main()
