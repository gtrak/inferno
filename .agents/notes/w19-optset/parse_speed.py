#!/usr/bin/env python3
"""Parse the W19-OPTSET speed logs: perfbench decode bursts and mtp_verify
verify-wall runs.

usage: parse_speed.py <notes dir>
"""
import glob
import os
import re
import statistics
import sys

DEC = re.compile(
    r"decode: median ([\d.]+) ms, p10 ([\d.]+) ms, p90 ([\d.]+) ms over (\d+) samples"
)
FWD = re.compile(r"whole forward ([\d.]+) ms")
IDS = re.compile(r"decode ids")
RANK = re.compile(
    r"rank (\d+): step ([\d.]+) ms unassisted; verify (\d+) rows ([\d.]+) ms; "
    r"wrong-draft verify ([\d.]+) ms \+ refill ([\d.]+) ms; digests (\d+) control "
    r"positions, (\d+) round\(s\) checked"
)
ROUND = re.compile(r"rank (\d+): a round's whole wall ([\d.]+) ms")


def main():
    notes = sys.argv[1]
    print("== perfbench decode bursts (64 steps, 6 samples + 1 warm-up) ==")
    for path in sorted(glob.glob(os.path.join(notes, "decode-*.log"))):
        name = os.path.basename(path)[len("decode-"):-len(".log")]
        text = open(path, errors="replace").read()
        m = DEC.search(text)
        if not m:
            print(f"{name:12s} MISSING median line")
            continue
        med, p10, p90, n = map(float, m.groups())
        fw = FWD.search(text)
        ids = IDS.findall(text)
        print(
            f"{name:12s} median {med:8.3f} ms  p10 {p10:8.3f}  p90 {p90:8.3f}  "
            f"{med/64:6.3f} ms/token  samples {int(n)}  "
            f"whole forward {fw.group(1) if fw else '?'} ms  ids_lines {len(ids)}"
        )

    print()
    print("== mtp_verify verify walls (median of 4 ranks, ms) ==")
    for path in sorted(glob.glob(os.path.join(notes, "verify-*.log"))):
        name = os.path.basename(path)[len("verify-"):-len(".log")]
        text = open(path, errors="replace").read()
        rows = RANK.findall(text)
        if not rows:
            print(f"{name:16s} MISSING rank lines (exit/errors see log)")
            continue
        verifies = {}
        steps = {}
        rounds = {}
        for rank, step, nrows, verify, wrong_v, refill, digs, rc in rows:
            steps[int(rank)] = float(step)
            verifies[int(rank)] = float(verify)
        for m in ROUND.finditer(text):
            rounds[int(m.group(1))] = float(m.group(2))
        nrows = int(rows[0][2])
        vals = [verifies[k] for k in sorted(verifies)]
        print(
            f"{name:16s} verify {nrows} rows  median-of-ranks "
            f"{statistics.median(vals):8.3f}  ranks "
            + " ".join(f"{v:.3f}" for v in vals)
            + f"  step {statistics.median(steps.values()):.3f}"
            + (
                f"  round {statistics.median(rounds.values()):.3f}"
                if rounds
                else ""
            )
            + f"  check_rounds {rows[0][7]}"
        )
    print()
    print("== digest ==")
    det = os.path.join(notes, "det-default.log")
    if os.path.exists(det):
        for line in open(det, errors="replace"):
            if "ROW-DIGEST" in line or "differ" in line or "test result" in line:
                print(line.rstrip())


if __name__ == "__main__":
    main()
