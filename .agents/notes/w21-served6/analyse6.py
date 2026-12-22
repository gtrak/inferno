#!/usr/bin/env python3
"""Derived tables for W21-SERVED6 (trunk eec900c + the one-line FOREIGN_VARIABLES
length repair 8e2125a, 2026-12-22) from the harness log, against the last
measured served window: W19-A2WARM on trunk 5ab5f46 (18:36-18:51 UTC 2026-12-21).

Since that window: W19-OPTSET (hc8 default OFF), W20-HYPERTILE (verify walls k1
-0.462, k2 -0.457, k4 -2.105), W20-DRAFTER (auto arm only: suffix long table +
corroboration gate + realized-ids ladder), W20-HC8FIX (hc8 default stays OFF),
W20-SAMP (sampled only), W20-MMATILE (k1 -0.029, k2 -0.098, k4 -0.433),
W20-DEBT / W20-VISION / W21-CLEANUP-INVENTORY (no perf change)."""
import re
import sys

PATH = sys.argv[1] if len(sys.argv) > 1 else "/tmp/w21-served6/logs/harness.log"

DEC = re.compile(
    r"^\s+(?P<arm>off \(bracket\)|mtp k=2 adaptive|mtp k=2|auto|off)\s+(?P<prompt>A|B|structured)\s*\(\d+ tok\):"
    r"\s+TTFT\s+(?P<ttft>[\d.]+) ms\s+TPOT\s+(?P<tpot>[\d.]+) ms"
    r"\s+decode\s+(?P<tps>[\d.]+) tok/s"
)
CNT = re.compile(r"^\s+(?P<arm>mtp k=2 adaptive|mtp k=2|auto) (?P<prompt>A|B|structured) timed counters: (?P<rest>.*)$")
LOAD = re.compile(r"^\s+(?P<arm>off \(bracket\)|mtp k=2 adaptive|mtp k=2|auto|off)\s+(?P<prompt>A|B|structured)\s*\(\d+ tok\):.*\(load (?P<load>[\d.]+)\)")

ARMS = {"off": "off", "mtp k=2": "k2", "mtp k=2 adaptive": "adaptive", "auto": "auto", "off (bracket)": "bracket"}
P = {"A": "A", "B": "B", "structured": "S"}

def fnum(rest, pat, default=None, cast=float):
    m = re.search(pat, rest)
    return cast(m.group(1)) if m else default

mine = {}
for line in open(PATH, errors="replace"):
    line = line.rstrip("\n")
    ml = LOAD.match(line)
    if ml:
        mine.setdefault((ARMS[ml["arm"]], P[ml["prompt"]]), {})["load"] = float(ml["load"])
    m = DEC.match(line)
    if m:
        a, p = ARMS[m["arm"]], P[m["prompt"]]
        mine.setdefault((a, p), {}).update(tps=float(m["tps"]), ttft=float(m["ttft"]), tpot=float(m["tpot"]))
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
            tmodel=fnum(rest, r"T_model ([\d.]+)"),
            depthmean=fnum(rest, r"depth ([\d.]+),"),
        )

# --- W19-A2WARM served baseline (trunk 5ab5f46, 18:36-18:51 UTC 2026-12-21) ---
base = {
    ("off", "A"): dict(tps=55.19, tpot=18.1), ("off", "B"): dict(tps=55.02, tpot=18.2),
    ("off", "S"): dict(tps=52.45, tpot=19.1),
    ("k2", "A"): dict(tps=82.36, r=27.92, dr=2.89, v=24.99, T=2.300, acc=0.700, depth="k2=60"),
    ("k2", "B"): dict(tps=101.17, r=28.42, dr=2.89, v=25.35, T=2.875, acc=0.938, depth="k2=48"),
    ("k2", "S"): dict(tps=69.57, r=31.83, dr=3.14, v=28.47, T=2.214, acc=0.607, depth="k2=84"),
    ("adaptive", "A"): dict(tps=88.99, r=25.84, dr=2.33, v=23.37, T=2.300, acc=0.867, depth="k1=30 k2=30"),
    ("adaptive", "B"): dict(tps=105.01, r=27.38, dr=2.74, v=24.48, T=2.875, acc=1.000, depth="k1=6 k2=42"),
    ("adaptive", "S"): dict(tps=69.00, r=29.95, dr=2.76, v=27.03, T=2.067, acc=0.680, depth="k1=30 k2=60"),
    ("auto", "A"): dict(tps=88.89, r=25.87, dr=2.48, v=23.38, T=2.300, acc=0.867, depth="k1=30 k2=30"),
    ("auto", "B"): dict(tps=105.02, r=27.38, dr=2.74, v=24.49, T=2.875, acc=1.000, depth="k1=6 k2=42"),
    ("auto", "S"): dict(tps=77.74, r=33.23, dr=1.80, v=31.34, T=2.583, acc=0.655, depth="k1=18 k2=30 k4=24"),
    ("bracket", "A"): dict(tps=55.14, tpot=18.2), ("bracket", "B"): dict(tps=55.11, tpot=18.2),
    ("bracket", "S"): dict(tps=52.43, tpot=19.1),
}

# projections written before the lock (prediction.md)
proj = {
    ("k2", "A"): (83.8, 83.5, 84.1), ("k2", "B"): (103.15, 102.9, 103.4), ("k2", "S"): (70.6, 70.4, 70.9),
    ("adaptive", "A"): (90.62, 90.2, 91.0), ("adaptive", "B"): (107.14, 106.5, 107.5),
    ("adaptive", "S"): (70.09, 69.7, 70.6),
    ("auto", "A"): (99.8, 99.0, 100.6), ("auto", "B"): (107.1, 106.5, 107.4),
    ("auto", "S"): (89.9, 89.0, 90.6),
}

names = {"off": "off", "k2": "mtp k=2 (fixed)", "adaptive": "mtp k=2 adaptive",
         "auto": "auto", "bracket": "off (bracket)"}
pnames = {"A": "A", "B": "B", "S": "structured"}

print("## served table (medians of 6 after 1 warm-up) — trunk eec900c + 8e2125a\n")
print(f"{'arm':<20}" + "".join(f"{pnames[p]:>12}" for p in "ABS"))
for a in ["off", "k2", "adaptive", "auto", "bracket"]:
    print(f"{names[a]:<20}" + "".join(f"{mine[(a,p)]['tps']:>12.2f}" for p in "ABS"))

print("\n## per-prompt detail\n")
print(f"{'arm':<20}{'prompt':<12}{'TTFT':>7}{'TPOT':>7}{'tok/s':>8}{'load':>6}{'R ms':>8}{'draft':>7}{'verify':>8}{'T':>7}{'acc':>7}")
for a in ["off", "k2", "adaptive", "auto", "bracket"]:
    for p in "ABS":
        m = mine[(a, p)]
        row = f"{names[a]:<20}{pnames[p]:<12}{m['ttft']:>7.1f}{m['tpot']:>7.1f}{m['tps']:>8.2f}{m.get('load',0):>6.2f}"
        if "r" in m:
            row += f"{m['r']:>8.2f}{m['dr']:>7.2f}{m['v']:>8.2f}{m['T']:>7.3f}{m['acc']:>7.3f}"
        print(row)

print("\n## depth histograms and positions (timed samples; steady state)\n")
for a in ["k2", "adaptive", "auto"]:
    for p in "ABS":
        m = mine[(a, p)]
        print(f"{names[a]:<18}{pnames[p]:<12}rounds {m['rounds']:>3} ({m['rounds']/6:>4.1f}/req)  drafts {m['drafts']:>3}  "
              f"accepted {m['accepted']:>3}  emitted {m['emitted']:>3}  depth {m['depth']:<18} "
              f"refills {m['refills']:>2}  suffix {m['suffix']:>2}/{m['rounds']}  {m['pos']}")
print("\n trace change vs W19-A2WARM (depth rounds):")
for a in ["k2", "adaptive", "auto"]:
    for p in "ABS":
        was, now = base[(a, p)]["depth"], mine[(a, p)]["depth"]
        print(f"  {names[a]:<18}{pnames[p]:<12}W19 {was:<20}now {now:<20}{'' if was == now else '  <-- CHANGED'}")

print("\n## vs W19-A2WARM (measured on trunk 5ab5f46, 18:36-18:51 UTC 2026-12-21)\n")
print(f"{'arm':<20}{'prompt':<12}{'W19 t/s':>10}{'now':>9}{'delta':>9}{'pct':>8}{'dR ms':>8}{'off-norm':>10}")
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
print("off ratio (now/W19):", {p: round(off_ratio[p], 5) for p in "ABS"})
print("bracket/off within window:", {p: round(mine[('bracket',p)]['tps']/mine[('off',p)]['tps'], 5) for p in "ABS"})
print("bracket/off vs W19:", {p: round(mine[('bracket',p)]['tps']/base[('off',p)]['tps'], 5) for p in "ABS"})

print("\n## vs projections (prediction.md, written before the lock)\n")
print(f"{'arm':<18}{'prompt':<12}{'point':>8}{'lo':>7}{'hi':>7}{'measured':>10}{'d point':>9}{'verdict':>12}")
for a in ["k2", "adaptive", "auto"]:
    for p in "ABS":
        pt, lo, hi = proj[(a, p)]
        now = mine[(a, p)]["tps"]
        if now < lo:
            v = "BELOW"
        elif now > hi:
            v = "ABOVE"
        else:
            v = "in range"
        print(f"{names[a]:<18}{pnames[p]:<12}{pt:>8.2f}{lo:>7.2f}{hi:>7.2f}{now:>10.2f}{now-pt:>+9.2f}{v:>12}")

print("\n## round / draft / verify walls (R = draft + verify + host)\n")
print(f"{'arm':<18}{'prompt':<12}{'R now':>8}{'draft':>7}{'verify':>8}{'host':>7}   W19: R/draft/verify    dDraft  dVerify   dR")
for a in ["k2", "adaptive", "auto"]:
    for p in "ABS":
        m, b = mine[(a, p)], base[(a, p)]
        print(f"{names[a]:<18}{pnames[p]:<12}{m['r']:>8.2f}{m['dr']:>7.2f}{m['v']:>8.2f}{m['r']-m['dr']-m['v']:>7.2f}   "
              f"{b['r']:.2f}/{b['dr']:.2f}/{b['v']:.2f}   {m['dr']-b['dr']:>+7.2f}  {m['v']-b['v']:>+7.2f}  {m['r']-b['r']:>+6.2f}")

print("\n## verify walls per depth solved from the mixes (ms a round)\n")
# prompt A: adaptive (30 k1, 30 k2) + fixed k2 (6 k1, 54 k2)
def solve2(mix_tot, mix_fixed):
    """mix_tot = (n1,n2) for arm x rounds Rx, mix_fixed=(n1,n2) for arm y rounds Ry."""
    (n1, n2), Rx = mix_tot
    (m1, m2), Ry = mix_fixed
    v2 = (n1 * Ry * mine[("k2", "A")]["v"] - m1 * Rx * mine[("adaptive", "A")]["v"]) / (n1 * m2 - m1 * n2)
    v1 = (Rx * mine[("adaptive", "A")]["v"] - n2 * v2) / n1
    return v1, v2

for p in "ABS":
    if p == "A":
        na = (30, 30); nf = (6, 54)
    elif p == "B":
        na = (6, 42); nf = (0, 48)
    else:
        na = (36, 54); nf = (0, 84)
    Ra, Rf = mine[("adaptive", p)]["rounds"], mine[("k2", p)]["rounds"]
    va = mine[("adaptive", p)]["v"] * Ra
    vf = mine[("k2", p)]["v"] * Rf
    det = na[0] * nf[1] - nf[0] * na[1]
    v2 = (na[0] * vf - nf[0] * va) / det
    v1 = (va - na[1] * v2) / na[0] if na[0] else float("nan")
    # W19 baseline, same mix for fixed k2 (all k2) and adaptive's W19 mix
    if p == "A":
        ba, bf = (30, 30), (0, 60)
    elif p == "B":
        ba, bf = (6, 42), (0, 48)
    else:
        ba, bf = (30, 60), (0, 84)
    roundA = {"A": 60, "B": 48, "S": 90}[p]
    roundF = {"A": 60, "B": 48, "S": 84}[p]
    va0 = base[("adaptive", p)]["v"] * roundA
    vf0 = base[("k2", p)]["v"] * roundF
    det0 = ba[0] * bf[1] - bf[0] * ba[1]
    v2b = (ba[0] * vf0 - bf[0] * va0) / det0
    v1b = (va0 - ba[1] * v2b) / ba[0] if ba[0] else float("nan")
    print(f"{pnames[p]:<12} V2 {v2:>7.2f} (W19 {v2b:>7.2f}, d {v2-v2b:>+6.2f})   "
          f"V1 {v1:>7.2f} (W19 {v1b:>7.2f}, d {v1-v1b:>+7.2f})")

# auto A (k1=18, k2=6, k3=24) -> V3 from the A V1/V2 above
na = (30, 30); nf = (6, 54)
va = mine[("adaptive", "A")]["v"] * 60
vf = mine[("k2", "A")]["v"] * 60
det = na[0] * nf[1] - nf[0] * na[1]
v2A = (na[0] * vf - nf[0] * va) / det
v1A = (va - na[1] * v2A) / na[0]
totA = mine[("auto", "A")]["v"] * 48
v3A = (totA - 18 * v1A - 6 * v2A) / 24
print(f"auto A k3 wall (from 18 k1 + 6 k2 + 24 k3): V3 {v3A:.2f} ms a round (24 rows of 48; +-0.4)")
totS = mine[("auto", "S")]["v"] * 60
na = (36, 54); nf = (0, 84)
va = mine[("adaptive", "S")]["v"] * 90
vf = mine[("k2", "S")]["v"] * 84
v2S = (na[0] * vf) / (na[0] * nf[1])
v1S = (va - na[1] * v2S) / na[0]
print(f"auto structured k1 wall solved V1 {v1S:.2f}; 30 k1 + 24 k3 + 6 k8 verify sum = {totS:.1f} ms "
      f"(24 V3 + 6 V8 = {totS - 30*v1S:.1f})")

print("\n## gap to 100 t/s (t/s = 1000*T/R, needs R <= 10*T)\n")
print(f"{'prompt (arm)':<28}{'T':>6}{'R ms':>8}{'tok/s':>8}{'need R<=':>10}{'dR ms':>8}{'dR %':>8}")
for p, a in [("B", "auto"), ("B", "adaptive"), ("B", "k2"), ("A", "auto"), ("A", "adaptive"), ("A", "k2"),
             ("S", "auto"), ("S", "adaptive"), ("S", "k2")]:
    m = mine[(a, p)]
    T, R = m["T"], m["r"]
    needR = 10 * T
    label = pnames[p] + " (" + names[a] + ")"
    print(f"{label:<28}{T:>6.3f}{R:>8.2f}{1000*T/R:>8.2f}{needR:>10.2f}{needR-R:>+8.2f}{(needR/R-1)*100:>+7.1f}%")

print("\n## B round budget and extra-token cost\n")
offB = mine[("off", "B")]["tpot"]
for a in ("k2", "adaptive", "auto"):
    m = mine[(a, "B")]
    print(f"B {names[a]:<18} R {m['r']:.2f} = draft {m['dr']:.2f} + verify {m['v']:.2f} + host {m['r']-m['dr']-m['v']:.2f}; "
          f"T {m['T']:.3f}; off step {offB:.1f} ms; extra-token (R-off)/(T-1) = {(m['r']-offB)/(m['T']-1):.2f} ms")
print(f"off B TPOT {offB:.1f} ms (bracket {mine[('bracket','B')]['tpot']:.1f} ms); "
      f"W19 off B TPOT {base[('off','B')]['tpot']:.1f} ms")
print(f"B adaptive extra-token cost vs W19: {(base[('adaptive','B')]['r']-base[('off','B')]['tpot'])/(2.875-1):.2f} ms -> "
      f"{(mine[('adaptive','B')]['r']-offB)/(2.875-1):.2f} ms")
