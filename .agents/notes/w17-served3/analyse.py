#!/usr/bin/env python3
"""Derived tables for W17-SERVED3 (trunk aa031cb, 2026-12-21 03:10-03:24 UTC)
from the harness log, against W16-SERVED2's measured served on 88785bd."""
import re
import sys

PATH = sys.argv[1] if len(sys.argv) > 1 else "/tmp/w17-served3/logs/harness.log"

DEC = re.compile(
    r"^\s+(?P<arm>off \(bracket\)|mtp k=2 adaptive|mtp k=2|auto|off)\s+(?P<prompt>A|B|structured)\s*\(\d+ tok\):"
    r"\s+TTFT\s+(?P<ttft>[\d.]+) ms\s+TPOT\s+(?P<tpot>[\d.]+) ms"
    r"\s+decode\s+(?P<tps>[\d.]+) tok/s"
)
CNT = re.compile(r"^\s+(?P<arm>mtp k=2 adaptive|mtp k=2|auto) (?P<prompt>A|B|structured) timed counters: (?P<rest>.*)$")

ARMS = {"off": "off", "mtp k=2": "k2", "mtp k=2 adaptive": "adaptive", "auto": "auto", "off (bracket)": "bracket"}
P = {"A": "A", "B": "B", "structured": "S"}

def fnum(rest, pat, default=None, cast=float):
    m = re.search(pat, rest)
    return cast(m.group(1)) if m else default

mine = {}
for line in open(PATH, errors="replace"):
    line = line.rstrip("\n")
    m = DEC.match(line)
    if m:
        a, p = ARMS[m["arm"]], P[m["prompt"]]
        mine[(a, p)] = dict(tps=float(m["tps"]), ttft=float(m["ttft"]), tpot=float(m["tpot"]))
        continue
    m = CNT.match(line)
    if m:
        a, p = ARMS[m["arm"]], P[m["prompt"]]
        rest = m["rest"]
        d = mine[(a, p)]
        d.update(
            r=fnum(rest, r"round ([\d.]+) ms"),
            dr=fnum(rest, r"draft/rd ([\d.]+) ms"),
            v=fnum(rest, r"verify/rd ([\d.]+) ms"),
            T=fnum(rest, r"T_stream ([\d.]+)"),
            acc=fnum(rest, r"accept ([\d.]+)"),
            depth=re.search(r"depth rounds ([^;]*)", rest).group(1),
            rounds=int(fnum(rest, r"rounds (\d+)", cast=int)),
            drafts=int(fnum(rest, r"drafts (\d+)", cast=int)),
            accepted=int(fnum(rest, r"accepted (\d+)", cast=int)),
            emitted=int(fnum(rest, r"emitted (\d+)", cast=int)),
            refills=int(fnum(rest, r"refills (\d+)", cast=int)),
            suffix=int(fnum(rest, r"suffix rounds (\d+)/", cast=int)),
            pos=re.search(r"positions (.*)$", rest).group(1),
        )

# --- W16-SERVED2 measured baseline (trunk 88785bd, 12:52-13:04 UTC 2026-12-20) ---
base = {
    ("off", "A"): dict(tps=53.13, tpot=18.8), ("off", "B"): dict(tps=53.12, tpot=18.8),
    ("off", "S"): dict(tps=50.66, tpot=19.7),
    ("k2", "A"): dict(tps=74.82, r=30.74, dr=2.96, v=27.61, T=2.300, acc=0.700),
    ("k2", "B"): dict(tps=93.72, r=30.68, dr=2.94, v=27.58, T=2.875, acc=0.938),
    ("k2", "S"): dict(tps=63.81, r=34.70, dr=3.22, v=31.27, T=2.214, acc=0.607),
    ("adaptive", "A"): dict(tps=82.58, r=27.85, dr=2.41, v=25.30, T=2.300, acc=0.867),
    ("adaptive", "B"): dict(tps=95.89, r=29.98, dr=2.81, v=27.05, T=2.875, acc=1.000),
    ("adaptive", "S"): dict(tps=64.16, r=32.21, dr=2.79, v=29.24, T=2.067, acc=0.680),
    ("auto", "A"): dict(tps=82.38, r=27.92, dr=2.39, v=25.32, T=2.300, acc=0.867),
    ("auto", "B"): dict(tps=95.63, r=30.06, dr=2.80, v=27.11, T=2.875, acc=1.000),
    ("auto", "S"): dict(tps=71.99, r=35.89, dr=1.85, v=33.83, T=2.583, acc=0.655),
    ("bracket", "A"): dict(tps=53.03, tpot=18.9), ("bracket", "B"): dict(tps=53.02, tpot=18.9),
    ("bracket", "S"): dict(tps=50.69, tpot=19.7),
}

# lane Δverify by depth (ms), measured on each lane's own bench/instrument
lane_k = {"k1": -0.008 - 0.259 - 0.007, "k2": -0.729 - 0.348 - 0.072, "k4": -1.786 - 0.455 - 0.410}
mix = {"A": {"k1": 5, "k2": 5}, "B": {"k1": 1, "k2": 7}, "S_auto": {"k1": 3, "k2": 5, "k4": 4},
       "S_adap": {"k1": 1, "k2": 2}}

def mix_delta(m):
    n = sum(m.values())
    return sum(c * lane_k[k] for k, c in m.items()) / n

names = {"off": "off", "k2": "mtp k=2 (fixed)", "adaptive": "mtp k=2 adaptive",
         "auto": "auto", "bracket": "off (bracket)"}
pnames = {"A": "A", "B": "B", "S": "structured"}

print("## served table (medians of 6 after 1 warm-up) — trunk aa031cb\n")
print(f"{'arm':<20}" + "".join(f"{pnames[p]:>12}" for p in "ABS"))
for a in ["off", "k2", "adaptive", "auto", "bracket"]:
    print(f"{names[a]:<20}" + "".join(f"{mine[(a,p)]['tps']:>12.2f}" for p in "ABS"))

print("\n## per-prompt detail\n")
print(f"{'arm':<20}{'prompt':<12}{'TTFT':>7}{'TPOT':>7}{'tok/s':>8}{'R ms':>8}{'draft':>7}{'verify':>8}{'T':>7}{'acc':>7}")
for a in ["off", "k2", "adaptive", "auto", "bracket"]:
    for p in "ABS":
        m = mine[(a, p)]
        row = f"{names[a]:<20}{pnames[p]:<12}{m['ttft']:>7.1f}{m['tpot']:>7.1f}{m['tps']:>8.2f}"
        if "r" in m:
            row += f"{m['r']:>8.2f}{m['dr']:>7.2f}{m['v']:>8.2f}{m['T']:>7.3f}{m['acc']:>7.3f}"
        print(row)

print("\n## depth histograms and positions (timed samples; steady state)\n")
for a in ["k2", "adaptive", "auto"]:
    for p in "ABS":
        m = mine[(a, p)]
        print(f"{names[a]:<20}{pnames[p]:<12}rounds {m['rounds']:>3}  drafts {m['drafts']:>3}  accepted {m['accepted']:>3}  "
              f"depth {m['depth']:<18} refills {m['refills']:>2}  suffix {m['suffix']:>2}/{m['rounds']}  {m['pos']}")

print("\n## vs W16-SERVED2 (measured on 88785bd, 12:52-13:04 UTC 2026-12-20)\n")
print(f"{'arm':<20}{'prompt':<12}{'W16 t/s':>9}{'now':>9}{'delta':>9}{'pct':>8}{'dR ms':>8}{'off-norm':>10}")
off_ratio = {p: mine[("off", p)]["tps"] / base[("off", p)]["tps"] for p in "ABS"}
for a in ["off", "k2", "adaptive", "auto", "bracket"]:
    for p in "ABS":
        now, was = mine[(a, p)]["tps"], base[(a, p)]["tps"]
        row = f"{names[a]:<20}{pnames[p]:<12}{was:>9.2f}{now:>9.2f}{now-was:>+9.2f}{(now/was-1)*100:>+7.2f}%"
        if "r" in mine[(a, p)] and "r" in base[(a, p)]:
            row += f"{mine[(a,p)]['r']-base[(a,p)]['r']:>+8.2f}"
        else:
            row += f"{'':>8}"
        row += f"{now/off_ratio[p]:>10.2f}"
        print(row)
print("off ratio (now/W16-SERVED2):", {p: round(off_ratio[p], 5) for p in "ABS"})

print("\n## vs projections\n")
# (a) the ledger / brief chain: A adaptive 83.6, B adaptive ~98.4, structured auto 72.8
ledger = {"A": 83.6, "B": 98.4, "S": 72.8}
for p, arm in (("A", "adaptive"), ("B", "adaptive"), ("S", "auto")):
    now = mine[(arm, p)]["tps"]
    lj = ledger[p]
    print(f"{pnames[p]:<12} {names[arm]:<18} ledger {lj:>6.1f}  measured {now:>6.2f}  "
          f"{(now/lj-1)*100:>+6.2f}%  R now {mine[(arm,p)]['r']:>6.2f} ms  (R ledger {1000*mine[(arm,p)]['T']/lj:>6.2f})")

print("\n(b) additive sum-of-Δverify from W16-SERVED2's measured baseline\n")
print(f"{'prompt':<12}{'arm':<18}{'mix':<20}{'dR proj':>9}{'R proj':>8}{'R now':>8}{'dR now':>8}{'t/s proj':>9}{'t/s now':>9}{'d t/s':>8}")
rows = [("A", "adaptive", mix["A"]), ("A", "auto", mix["A"]), ("A", "k2", {"k2": 1}),
        ("B", "adaptive", mix["B"]), ("B", "auto", mix["B"]), ("B", "k2", {"k2": 1}),
        ("S", "auto", mix["S_auto"]), ("S", "adaptive", mix["S_adap"]), ("S", "k2", {"k2": 1})]
for p, a, mm in rows:
    dproj = mix_delta(mm)
    b = base[(a, p)]
    now = mine[(a, p)]
    rproj = b["r"] + dproj
    tproj = 1000 * now["T"] / rproj
    lbl = "+".join(f"{c}{k}" for k, c in mm.items())
    print(f"{pnames[p]:<12}{names[a]:<18}{lbl:<20}{dproj:>+9.3f}{rproj:>8.2f}{now['r']:>8.2f}"
          f"{now['r']-b['r']:>+8.2f}{tproj:>9.2f}{now['tps']:>9.2f}{now['tps']-tproj:>+8.2f}")

print("\n## verify walls a round (R = draft + verify + host)\n")
print(f"{'arm':<18}{'prompt':<12}{'R now':>8}{'draft':>7}{'verify':>8}{'host':>7}   W16: R/draft/verify")
for a in ["k2", "adaptive", "auto"]:
    for p in "ABS":
        m, b = mine[(a, p)], base[(a, p)]
        print(f"{names[a]:<18}{pnames[p]:<12}{m['r']:>8.2f}{m['dr']:>7.2f}{m['v']:>8.2f}{m['r']-m['dr']-m['v']:>7.2f}   "
              f"{b['r']:.2f}/{b['dr']:.2f}/{b['v']:.2f}  (dV {m['v']-b['v']:+.2f})")

print("\n## per-row verify walls solved from the depth mixes (V1/V2/V4)\n")
print(f"{'prompt':<12}{'V1 now':>9}{'V1 W16':>9}{'dV1':>8}{'V2 now':>9}{'V2 W16':>9}{'dV2':>8}")
for p in "ABS":
    n1, n2 = (5, 5) if p == "A" else ((1, 7) if p == "B" else (5, 10))
    v2 = mine[("k2", p)]["v"]
    v1 = ((n1 + n2) * mine[("adaptive", p)]["v"] - n2 * v2) / n1
    v2b = base[("k2", p)]["v"]
    v1b = ((n1 + n2) * base[("adaptive", p)]["v"] - n2 * v2b) / n1
    print(f"{pnames[p]:<12}{v1:>9.2f}{v1b:>9.2f}{v1-v1b:>+8.2f}{v2:>9.2f}{v2b:>9.2f}{v2-v2b:>+8.2f}")

# structured auto k4 solve: 3 k1 + 5 k2 + 4 k4 of 12
n1, n2, n4 = 3, 5, 4
v1s = (3 * mine[("adaptive", "S")]["v"] - 2 * mine[("k2", "S")]["v"])
v2s = mine[("k2", "S")]["v"]
v4 = ((n1 + n2 + n4) * mine[("auto", "S")]["v"] - n1 * v1s - n2 * v2s) / n4
v1sb = (3 * base[("adaptive", "S")]["v"] - 2 * base[("k2", "S")]["v"])
v2sb = base[("k2", "S")]["v"]
v4b = ((n1 + n2 + n4) * base[("auto", "S")]["v"] - n1 * v1sb - n2 * v2sb) / n4
print(f"\nstructured auto (3 k1 + 5 k2 + 4 k4): V1 {v1s:.2f} (W16 {v1sb:.2f}, d {v1s-v1sb:+.2f}); "
      f"V2 {v2s:.2f} (W16 {v2sb:.2f}, d {v2s-v2sb:+.2f}); V4 {v4:.2f} (W16 {v4b:.2f}, d {v4-v4b:+.2f}; "
      f"additive proj {v4b + lane_k['k4']:+.2f})")

print("\n## gap to 100 t/s (t/s = 1000*T/R, needs R <= 10*T)\n")
print(f"{'prompt (arm)':<28}{'T':>6}{'R ms':>8}{'tok/s':>8}{'need R<=':>10}{'dR ms':>8}{'dR %':>8}"
      f"{'need T>=':>10}{'dT':>8}{'dT %':>8}")
best = [("B", "auto"), ("B", "adaptive"), ("B", "k2"), ("A", "auto"), ("A", "adaptive"), ("A", "k2"),
        ("S", "auto"), ("S", "adaptive"), ("S", "k2")]
for p, a in best:
    m = mine[(a, p)]
    T, R = m["T"], m["r"]
    needR, needT = 10 * T, 0.1 * R
    label = pnames[p] + " (" + names[a] + ")"
    print(f"{label:<28}{T:>6.3f}{R:>8.2f}{1000*T/R:>8.2f}{needR:>10.2f}"
          f"{needR-R:>+8.2f}{(needR/R-1)*100:>+7.1f}%{needT:>10.3f}{needT-T:>+8.3f}{(needT/T-1)*100:>+7.1f}%")

print("\n## B round budget\n")
offB = mine[("off", "B")]["tpot"]
for a in ("k2", "adaptive", "auto"):
    m = mine[(a, "B")]
    print(f"B {names[a]:<18} R {m['r']:.2f} = draft {m['dr']:.2f} + verify {m['v']:.2f} + host {m['r']-m['dr']-m['v']:.2f}; "
          f"T {m['T']:.3f}; off step {offB:.1f} ms; extra-token (R-off)/(T-1) = {(m['r']-offB)/(m['T']-1):.2f} ms")
print(f"off B TPOT {offB:.1f} ms (bracket {mine[('bracket','B')]['tpot']:.1f} ms); "
      f"W16-SERVED2 off B TPOT {base[('off','B')]['tpot']:.1f} ms")
