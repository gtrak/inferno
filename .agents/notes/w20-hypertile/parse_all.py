#!/usr/bin/env python3
"""Parse W20-HYPERTILE logs: hyper_read family table (4-rank sums), paired
mtp_verify walls, decode bursts, digests and ids."""
import os
import re
import statistics
import sys

DIRS = sys.argv[1:] or ["/tmp/w20-hypertile/logs/session_g1",
                        "/tmp/w20-hypertile/logs/session_g2",
                        "/tmp/w20-hypertile/logs/session_w"]

FAM = re.compile(r"layer cost rank=(\d+) family: tokens=(\d+) device_ms=([\d.]+) "
                 r".*?hyper_read_ms=([\d.]+)")
KERN = re.compile(r"layer cost kernel rank=(\d+) family=(\S+) name=(\S+) launches=(\d+) device_ms=([\d.]+)")
VERIFY = re.compile(r"rank (\d+): step ([\d.]+) ms unassisted; verify (\d+) rows ([\d.]+) ms")
IDS = re.compile(r"decode ids \((\d+)\): ([\d,]+)")
VERIFY_IDS = re.compile(r"ids \[([^\]]+)\]")


def find(dirs, name):
    for d in dirs:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return None


def read(p):
    return open(p, "r", errors="replace").read()


def family_tables():
    print("== hyper_read family, 4-rank sums (device ms, bracketed forward) ==")
    rows_for = {0: 1, 1: 2, 2: 3, 4: 5}
    out = {}
    all_files = []
    for d in DIRS:
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if (f.startswith("fam_") or f.startswith("famdown_")) and f.endswith(".log"):
                    all_files.append(os.path.join(d, f))
    for path in all_files:
        base = os.path.basename(path)
        m = re.match(r"(fam|famdown)_(ctl|arm2?)_k(\d)\.log", base)
        if not m:
            continue
        who = "arm" if m.group(2).startswith("arm") else "ctl"
        label = who + ("_hc8down" if m.group(1) == "famdown" else "")
        k = int(m.group(3))
        text = read(path)
        fam = {}
        for mm in FAM.finditer(text):
            fam[int(mm.group(1))] = float(mm.group(4))
        if not fam:
            continue
        kernels = {}
        for mm in KERN.finditer(text):
            if mm.group(2) != "hyper_read":
                continue
            name = mm.group(3)
            entry = kernels.setdefault(name, [0, 0.0])
            entry[0] += int(mm.group(4))
            entry[1] += float(mm.group(5))
        total = sum(fam.values())
        by = {name: value[1] for name, value in kernels.items()}
        up = sum(v for n, v in by.items() if "up" in n)
        down = sum(v for n, v in by.items() if "down" in n)
        norm = sum(v for n, v in by.items() if "norm" in n)
        launches = sum(v[0] for n, v in kernels.items() if "down" in n)
        out[(label, k)] = dict(total=total, up=up, down=down, norm=norm,
                               launches=launches, by=by, path=base)
        print(f"{label:<4} k={k} rows={rows_for[k]} total={total:8.3f} norm={norm:6.3f} "
              f"down={down:7.3f} up={up:7.3f} launches(down)={launches}  ({base})")
        for name in sorted(by):
            print(f"    {name:<42} {by[name]:>8.3f} ms")
    print("\n== arm - ctl at the same k (4-rank sums) ==")
    for suf in ("", "_hc8down"):
        for k in (0, 1, 2, 4):
            if ("arm" + suf, k) in out and ("ctl" + suf, k) in out:
                a = out[("arm" + suf, k)]
                c = out[("ctl" + suf, k)]
                print(f"{suf or 'bf16'} k={k} rows={rows_for[k]}: total {a['total']-c['total']:+.3f}  "
                      f"up {a['up']-c['up']:+.3f}  down {a['down']-c['down']:+.3f}  "
                      f"norm {a['norm']-c['norm']:+.3f}")


def walls():
    print("\n== mtp_verify walls (ms, medians of 4 ranks) ==")
    logs = []
    for d in DIRS:
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if (f.startswith("wall_") or f.startswith("wallhc8_")) and f.endswith(".log"):
                    logs.append(os.path.join(d, f))
    parsed = {}
    hc8 = {}
    for path in logs:
        base = os.path.basename(path)
        m = re.match(r"(wall|wallhc8)_(ctl|arm2?)_(f\d)_k(\d)\.log", base)
        if not m:
            continue
        ranks = {}
        for mm in VERIFY.finditer(read(path)):
            ranks[int(mm.group(1))] = float(mm.group(4))
        if ranks:
            who = "arm" if m.group(2).startswith("arm") else "ctl"
            dest = hc8 if m.group(1) == "wallhc8" else parsed
            dest[(m.group(4), m.group(3), who)] = ranks
    for k in ("1", "2", "4"):
        pairs = sorted(set(p for (kk, p, _) in parsed if kk == k))
        deltas = []
        for p in pairs:
            c = parsed.get((k, p, "ctl"))
            a = parsed.get((k, p, "arm"))
            if not c or not a:
                continue
            cm = statistics.median(c.values())
            am = statistics.median(a.values())
            pr = " ".join(f"r{r}:{a[r]-c[r]:+.3f}" for r in sorted(c) if r in a)
            print(f"k={k} {p}: ctl {cm:.3f} -> arm {am:.3f}  delta {am-cm:+.3f}  [{pr}]")
            deltas.append(am - cm)
        if deltas:
            print(f"  k={k} pairs {['%+.3f' % d for d in deltas]} mean {statistics.mean(deltas):+.3f} "
                  f"median {statistics.median(deltas):+.3f}")
    if hc8:
        print("\n== mtp_verify walls, INFERNO_HYPER_HC8=down ==")
        for k in ("1", "2", "4"):
            pairs = sorted(set(p for (kk, p, _) in hc8 if kk == k))
            for p in pairs:
                c = hc8.get((k, p, "ctl"))
                a = hc8.get((k, p, "arm"))
                if not c or not a:
                    continue
                cm = statistics.median(c.values())
                am = statistics.median(a.values())
                pr = " ".join(f"r{r}:{a[r]-c[r]:+.3f}" for r in sorted(c) if r in a)
                print(f"hc8down k={k} {p}: ctl {cm:.3f} -> arm {am:.3f}  delta {am-cm:+.3f}  [{pr}]")


def decode():
    print("\n== paired decode burst (ms/64 steps) ==")
    series = {"ctl": [], "arm": []}
    for d in DIRS:
        if not os.path.isdir(d):
            continue
        for i in (1, 2):
            for label in ("ctl", "arm"):
                path = os.path.join(d, f"decode_{label}_{i}.log")
                if not os.path.exists(path):
                    continue
                for mm in re.finditer(r"decode: median ([\d.]+) ms, p10 ([\d.]+) ms", read(path)):
                    series[label].append(float(mm.group(1)))
    for label, values in series.items():
        if values:
            print(f"{label}: {values} median {statistics.median(values):.3f} = {statistics.median(values)/64:.4f} ms/token")
    if series["ctl"] and series["arm"]:
        n = min(len(series["ctl"]), len(series["arm"]))
        deltas = [series["arm"][i] - series["ctl"][i] for i in range(n)]
        print(f"paired deltas: {deltas} median {statistics.median(deltas):+.3f} ms/64 = {statistics.median(deltas)/64:+.4f} ms/token")


def digest_and_ids():
    print("\n== digest / ids ==")
    for d in DIRS:
        det = os.path.join(d, "det_arm.log")
        if os.path.exists(det):
            for ln in read(det).splitlines():
                if "DIGEST" in ln or "differ" in ln:
                    print(" ", ln.strip()[:160])
    seen = {}
    ids_logs = 0
    for d in DIRS:
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if not name.startswith("decode_"):
                continue
            ids_logs += 1
            for mm in IDS.finditer(read(os.path.join(d, name))):
                seen.setdefault(mm.group(2), set()).add(name)
    print(f"  decode logs: {ids_logs}; {len(seen)} distinct 65-id chain(s)")
    for chain, files in seen.items():
        print(f"    {len(files)} log(s): {chain[:110]} ...")
    for d in DIRS:
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if not name.startswith("verify_"):
                continue
            chains = set(mm.group(1) for mm in VERIFY_IDS.finditer(read(os.path.join(d, name))))
            if chains:
                print(f"  {d}/{name}: {len(chains)} chain(s) {[c[:60] for c in sorted(chains)][:2]}")


if __name__ == "__main__":
    family_tables()
    walls()
    decode()
    digest_and_ids()
