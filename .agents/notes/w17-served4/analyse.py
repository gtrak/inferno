#!/usr/bin/env python3
"""Derived tables for W17-SERVED4 (trunk a4aed17, 2026-12-21) from the harness
log, against W17-SERVED3's measured served on aa031cb (03:10-03:24 UTC
2026-12-21). Since aa031cb: W17-DRAFTLOOP (draft -0.048 ms/round) and
W17-VERIFYFIXED (verify k1 -0.286, k2 -0.284, k4 -0.483 ms) merged."""
import re
import sys

PATH = sys.argv[1] if len(sys.argv) > 1 else "/tmp/w17-served4/logs/harness.log"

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

# --- W17-SERVED3 measured baseline (trunk aa031cb, 03:10-03:24 UTC 2026-12-21) ---
base = {
    ("off", "A"): dict(tps=52.81, tpot=18.9), ("off", "B"): dict(tps=53.08, tpot=18.8),
    ("off", "S"): dict(tps=50.59, tpot=19.8),
    ("k2", "A"): dict(tps=77.67, r=29.61, dr=2.97, v=26.44, T=2.300, acc=0.700),
    ("k2", "B"): dict(tps=97.28, r=29.55, dr=2.99, v=26.45, T=2.875, acc=0.938),
    ("k2", "S"): dict(tps=66.11, r=33.49, dr=3.21, v=30.06, T=2.214, acc=0.607),
    ("adaptive", "A"): dict(tps=84.80, r=27.12, dr=2.39, v=24.58, T=2.300, acc=0.867),
    ("adaptive", "B"): dict(tps=99.18, r=28.99, dr=2.82, v=26.03, T=2.875, acc=1.000),
    ("adaptive", "S"): dict(tps=65.95, r=31.34, dr=2.80, v=28.40, T=2.067, acc=0.680),
    ("auto", "A"): dict(tps=84.82, r=27.12, dr=2.39, v=24.57, T=2.300, acc=0.867),
    ("auto", "B"): dict(tps=99.34, r=28.94, dr=2.81, v=25.98, T=2.875, acc=1.000),
    ("auto", "S"): dict(tps=74.76, r=34.55, dr=1.84, v=32.53, T=2.583, acc=0.655),
    ("bracket", "A"): dict(tps=53.04, tpot=18.9), ("bracket", "B"): dict(tps=52.99, tpot=18.9),
    ("bracket", "S"): dict(tps=50.56, tpot=19.8),
}

# lane deltas since aa031cb (ms): W17-DRAFTLOOP draft -0.048 every round;
# W17-VERIFYFIXED verify k1 -0.286, k2 -0.284, k4 -0.483.
lane_v = {"k1": -0.286, "k2": -0.284, "k4": -0.483}
lane_d = -0.048
mix = {"A": {"k1": 5, "k2": 5}, "B": {"k1": 1, "k2": 7}, "S_auto": {"k1": 3, "k2": 5, "k4": 4},
       "S_adap": {"k1": 1, "k2": 2}}

def mix_delta(m):
    n = sum(m.values())
    dv = sum(c * lane_v[k] for k, c in m.items()) / n
    return dv + lane_d

names = {"off": "off", "k2": "mtp k=2 (fixed)", "adaptive": "mtp k=2 adaptive",
         "auto": "auto", "bracket": "off (bracket)"}
pnames = {"A": "A", "B": "B", "S": "structured"}

print("## served table (medians of 6 after 1 warm-up) — trunk a4aed17\n")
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

print("\n## vs W17-SERVED3 (measured on aa031cb, 03:10-03:24 UTC 2026-12-21)\n")
print(f"{'arm':<20}{'prompt':<12}{'W17S3 t/s':>10}{'now':>9}{'delta':>9}{'pct':>8}{'dR ms':>8}{'off-norm':>10}")
off_ratio = {p: mine[("off", p)]["tps"] / base[("off", p)]["tps"] for p in "ABS"}
for a in ["off", "k2", "adaptive", "auto", "bracket"]:
    for p in "ABS":
        now, was = mine[(a, p)]["tps"], base[(a, p)]["tps"]
        row = f"{names[a]:<20}{pnames[p]:<12}{was:>10.2f}{now:>9.2f}{now-was:>+9.2f}{(now/was-1)*100:>+7.2f}%"
        if "r" in mine[(a, p)] and "r" in base[(a, p)]:
            row += f"{mine[(a,p)]['r']-base[(a,p)]['r']:>+8.2f}"
        else:
            row += f"{'':>8}"
        row += f"{now/off_ratio[p]:>10.2f}"
        print(row)
print("off ratio (now/W17-SERVED3):", {p: round(off_ratio[p], 5) for p in "ABS"})

print("\n## vs projections\n")
# (a) brief / ledger projections from W17-VERIFYFIXED (verify-only)
brief = {"A": 85.71, "B": 100.16, "S": 75.53}
print("(a) brief/ledger projections (W17-VERIFYFIXED §4, verify-only from the W17-SERVED3 base)")
for p, arm in (("A", "adaptive"), ("B", "adaptive"), ("S", "auto")):
    now = mine[(arm, p)]["tps"]
    lj = brief[p]
    print(f"{pnames[p]:<12} {names[arm]:<18} brief {lj:>6.2f}  measured {now:>6.2f}  "
          f"{(now/lj-1)*100:>+6.2f}%  R now {mine[(arm,p)]['r']:>6.2f} ms  (R brief {1000*mine[(arm,p)]['T']/lj:>6.2f})")

print("\n(b) additive sum-of-(Δverify + Δdraft) from W17-SERVED3's measured baseline\n")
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
print(f"{'arm':<18}{'prompt':<12}{'R now':>8}{'draft':>7}{'verify':>8}{'host':>7}   W17S3: R/draft/verify   dDraft  dV")
for a in ["k2", "adaptive", "auto"]:
    for p in "ABS":
        m, b = mine[(a, p)], base[(a, p)]
        print(f"{names[a]:<18}{pnames[p]:<12}{m['r']:>8.2f}{m['dr']:>7.2f}{m['v']:>8.2f}{m['r']-m['dr']-m['v']:>7.2f}   "
              f"{b['r']:.2f}/{b['dr']:.2f}/{b['v']:.2f}  {m['dr']-b['dr']:>+7.2f}  {m['v']-b['v']:>+6.2f}")

print("\n## per-row verify walls solved from the depth mixes (V1/V2/V4)\n")
print(f"{'prompt':<12}{'V1 now':>9}{'V1 W17S3':>9}{'dV1':>8}{'V2 now':>9}{'V2 W17S3':>9}{'dV2':>8}")
for p in "ABS":
    n1, n2 = (5, 5) if p == "A" else ((1, 7) if p == "B" else (5, 10))
    v2 = mine[("k2", p)]["v"]
    v1 = ((n1 + n2) * mine[("adaptive", p)]["v"] - n2 * v2) / n1
    v2b = base[("k2", p)]["v"]
    v1b = ((n1 + n2) * base[("adaptive", p)]["v"] - n2 * v2b) / n1
    print(f"{pnames[p]:<12}{v1:>9.2f}{v1b:>9.2f}{v1-v1b:>+8.2f}{v2:>9.2f}{v2b:>9.2f}{v2-v2b:>+8.2f}")

n1, n2, n4 = 3, 5, 4
v1s = (3 * mine[("adaptive", "S")]["v"] - 2 * mine[("k2", "S")]["v"])
v2s = mine[("k2", "S")]["v"]
v4 = ((n1 + n2 + n4) * mine[("auto", "S")]["v"] - n1 * v1s - n2 * v2s) / n4
v1sb = (3 * base[("adaptive", "S")]["v"] - 2 * base[("k2", "S")]["v"])
v2sb = base[("k2", "S")]["v"]
v4b = ((n1 + n2 + n4) * base[("auto", "S")]["v"] - n1 * v1sb - n2 * v2sb) / n4
print(f"\nstructured auto (3 k1 + 5 k2 + 4 k4): V1 {v1s:.2f} (W17S3 {v1sb:.2f}, d {v1s-v1sb:+.2f}); "
      f"V2 {v2s:.2f} (W17S3 {v2sb:.2f}, d {v2s-v2sb:+.2f}); V4 {v4:.2f} (W17S3 {v4b:.2f}, d {v4-v4b:+.2f}; "
      f"additive proj {v4b + lane_v['k4']:+.2f})")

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
      f"W17-SERVED3 off B TPOT {base[('off','B')]['tpot']:.1f} ms")
