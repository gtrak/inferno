#!/usr/bin/env python3
"""Derived tables for W16-SERVED2 from the harness counters."""
import json

# --- measured (W16-SERVED2, trunk 88785bd, 12:52-13:04 UTC 2026-12-20) ---
mine = {
    ("off", "A"): dict(tps=53.13, ttft=520.4, tpot=18.8),
    ("off", "B"): dict(tps=53.12, ttft=534.1, tpot=18.8),
    ("off", "S"): dict(tps=50.66, ttft=434.0, tpot=19.7),
    ("k2", "A"): dict(tps=74.82, ttft=553.3, tpot=13.4, r=30.74, d=2.96, v=27.61, T=2.300, acc=0.700),
    ("k2", "B"): dict(tps=93.72, ttft=567.9, tpot=10.7, r=30.68, d=2.94, v=27.58, T=2.875, acc=0.938),
    ("k2", "S"): dict(tps=63.81, ttft=666.0, tpot=15.7, r=34.70, d=3.22, v=31.27, T=2.214, acc=0.607),
    ("adaptive", "A"): dict(tps=82.58, ttft=554.3, tpot=12.1, r=27.85, d=2.41, v=25.30, T=2.300, acc=0.867),
    ("adaptive", "B"): dict(tps=95.89, ttft=568.3, tpot=10.4, r=29.98, d=2.81, v=27.05, T=2.875, acc=1.000),
    ("adaptive", "S"): dict(tps=64.16, ttft=665.1, tpot=15.6, r=32.21, d=2.79, v=29.24, T=2.067, acc=0.680),
    ("auto", "A"): dict(tps=82.38, ttft=555.9, tpot=12.1, r=27.92, d=2.39, v=25.32, T=2.300, acc=0.867),
    ("auto", "B"): dict(tps=95.63, ttft=569.8, tpot=10.5, r=30.06, d=2.80, v=27.11, T=2.875, acc=1.000),
    ("auto", "S"): dict(tps=71.99, ttft=672.5, tpot=13.9, r=35.89, d=1.85, v=33.83, T=2.583, acc=0.655),
    ("bracket", "A"): dict(tps=53.03, ttft=521.4, tpot=18.9),
    ("bracket", "B"): dict(tps=53.02, ttft=534.6, tpot=18.9),
    ("bracket", "S"): dict(tps=50.69, ttft=434.2, tpot=19.7),
}

# --- W15-CHOOSER confirm window (post-chooser, pre-HYPERROW/GDNROW/VERIFYFORM) ---
chooser = {
    ("off", "A"): 53.04, ("off", "B"): 52.94, ("off", "S"): 50.58,
    ("k2", "A"): 71.39, ("k2", "B"): 89.52, ("k2", "S"): 61.41,
    ("adaptive", "A"): 79.24, ("adaptive", "B"): 91.81, ("adaptive", "S"): 61.73,
    ("auto", "A"): 79.14, ("auto", "B"): 91.61, ("auto", "S"): 69.91,
    ("bracket", "A"): 53.14, ("bracket", "B"): 53.03, ("bracket", "S"): 50.57,
}
chooser_cnt = {
    ("k2", "A"): dict(r=32.22, d=2.97, v=29.03, T=2.300),
    ("k2", "B"): dict(r=32.11, d=2.96, v=29.18, T=2.875),
    ("k2", "S"): dict(r=36.06, d=3.21, v=32.64, T=2.214),
    ("adaptive", "A"): dict(r=29.02, d=2.39, v=26.47, T=2.300),
    ("adaptive", "B"): dict(r=31.31, d=2.80, v=28.37, T=2.875),
    ("adaptive", "S"): dict(r=33.48, d=2.80, v=30.50, T=2.067),
    ("auto", "A"): dict(r=29.06, d=2.39, v=26.51, T=2.300),
    ("auto", "B"): dict(r=31.38, d=2.82, v=28.44, T=2.875),
    ("auto", "S"): dict(r=36.95, d=1.85, v=34.90, T=2.583),
}

# --- W15-SERVED (trunk fcffefc, pre-chooser) ---
served = {
    ("off", "A"): 53.35, ("off", "B"): 53.22, ("off", "S"): 50.82,
    ("k2", "A"): 71.67, ("k2", "B"): 89.81, ("k2", "S"): 61.29,
    ("adaptive", "A"): 79.48, ("adaptive", "B"): 75.81, ("adaptive", "S"): 61.66,
    ("bracket", "A"): 53.35, ("bracket", "B"): 53.36, ("bracket", "S"): 50.83,
}
served_cnt = {
    ("k2", "A"): dict(r=32.09, d=2.96, v=29.04, T=2.300),
    ("k2", "B"): dict(r=32.01, d=2.95, v=28.97, T=2.875),
    ("k2", "S"): dict(r=36.12, d=3.24, v=32.70, T=2.214),
    ("adaptive", "A"): dict(r=28.94, d=2.38, v=26.45, T=2.300),
    ("adaptive", "B"): dict(r=30.34, d=2.62, v=27.62, T=2.300),
    ("adaptive", "S"): dict(r=33.52, d=2.81, v=30.58, T=2.067),
}

proj = {"A": 83.2, "B": 96.9, "S": 72.9}   # W16-VERIFYFORM §6 (B/A adaptive, S auto)

arms = ["off", "k2", "adaptive", "auto", "bracket"]
names = {"off": "off", "k2": "mtp k=2 (fixed)", "adaptive": "mtp k=2 adaptive",
         "auto": "auto", "bracket": "off (bracket)"}
pnames = {"A": "A", "B": "B", "S": "structured"}

print("## served table (medians of 6 after 1 warm-up)\n")
print(f"{'arm':<20}" + "".join(f"{pnames[p]:>12}" for p in "ABS"))
for a in arms:
    print(f"{names[a]:<20}" + "".join(f"{mine[(a,p)]['tps']:>12.2f}" for p in "ABS"))

print("\n## per-prompt detail\n")
print(f"{'arm':<20}{'prompt':<12}{'TTFT':>7}{'TPOT':>7}{'tok/s':>8}{'R ms':>8}{'draft':>7}{'verify':>8}{'T':>7}{'acc':>7}")
for a in arms:
    for p in "ABS":
        m = mine[(a, p)]
        row = f"{names[a]:<20}{pnames[p]:<12}{m['ttft']:>7.1f}{m['tpot']:>7.1f}{m['tps']:>8.2f}"
        if "r" in m:
            row += f"{m['r']:>8.2f}{m['d']:>7.2f}{m['v']:>8.2f}{m['T']:>7.3f}{m['acc']:>7.3f}"
        print(row)

print("\n## vs W15-CHOOSER confirm window (same 5 arms; post-chooser, pre-HYPERROW/GDNROW/VERIFYFORM)\n")
print(f"{'arm':<20}{'prompt':<12}{'chooser':>9}{'now':>9}{'delta t/s':>11}{'pct':>8}{'dR ms':>8}{'off-norm':>10}")
off_ratio = {p: mine[("off", p)]["tps"] / chooser[("off", p)] for p in "ABS"}
for a in arms:
    for p in "ABS":
        now = mine[(a, p)]["tps"]
        was = chooser[(a, p)]
        row = f"{names[a]:<20}{pnames[p]:<12}{was:>9.2f}{now:>9.2f}{now-was:>+11.2f}{(now/was-1)*100:>+7.2f}%"
        if "r" in mine[(a, p)] and (a, p) in chooser_cnt:
            row += f"{mine[(a,p)]['r']-chooser_cnt[(a,p)]['r']:>+8.2f}"
        else:
            row += f"{'':>8}"
        row += f"{now/off_ratio[p]:>10.2f}"
        print(row)

print("\noff ratio (now/chooser):", {p: round(off_ratio[p], 5) for p in "ABS"})
print("off ratio (now/W15-SERVED):", {p: round(mine[("off", p)]["tps"]/served[("off", p)], 5) for p in "ABS"})

print("\n## vs W15-SERVED (trunk fcffefc, pre-chooser; needs the chooser change for B)\n")
print(f"{'arm':<20}{'prompt':<12}{'W15':>9}{'now':>9}{'delta t/s':>11}{'pct':>8}")
for a in ["off", "k2", "adaptive", "bracket"]:
    for p in "ABS":
        now = mine[(a, p)]["tps"]
        was = served[(a, p)]
        print(f"{names[a]:<20}{pnames[p]:<12}{was:>9.2f}{now:>9.2f}{now-was:>+11.2f}{(now/was-1)*100:>+7.2f}%")

print("\n## vs W16-VERIFYFORM projections (A/B adaptive, structured auto)\n")
for p, arm in (("A", "adaptive"), ("B", "adaptive"), ("S", "auto")):
    now = mine[(arm, p)]["tps"]
    pj = proj[p]
    print(f"{pnames[p]:<12} {names[arm]:<18} projected {pj:>6.1f}  measured {now:>6.2f}  "
          f"{(now/pj-1)*100:>+6.2f}%  R now {mine[(arm,p)]['r']:>6.2f} ms")

print("\n## verify-form attribution: verify wall a round (R = draft + verify + host)\n")
print(f"{'arm':<12}{'prompt':<12}{'V now':>8}{'V chooser':>10}{'dV':>8}{'V W15':>8}{'dV vs W15':>10}")
for a in ["k2", "adaptive", "auto"]:
    for p in "ABS":
        v = mine[(a, p)]["v"]
        vc = chooser_cnt[(a, p)]["v"]
        vs = served_cnt.get((a, p), {}).get("v")
        line = f"{names[a]:<12}{pnames[p]:<12}{v:>8.2f}{vc:>10.2f}{v-vc:>+8.2f}"
        if vs is not None:
            line += f"{vs:>8.2f}{v-vs:>+10.2f}"
        print(line)

print("\n## per-row verify walls solved from the depth mixes\n")
# k=2 arm: verify/rd == V2 (all rounds k=2)
# adaptive arm at a prompt with n1 k=1 rounds and n2 k=2 rounds: v = (n1*V1 + n2*V2)/(n1+n2)
mix = {"A": (5, 5), "B": (1, 7), "S": (5, 10)}
print(f"{'prompt':<12}{'V1 now':>9}{'V1 chooser':>12}{'dV1':>8}{'V2 now':>9}{'V2 chooser':>12}{'dV2':>8}"
      f"{'proj dV1':>10}{'proj dV2':>10}")
proj_d = {"V1": -1.022, "V2": -1.743}
for p in "ABS":
    n1, n2 = mix[p]
    V2 = mine[("k2", p)]["v"]
    V1 = ((n1 + n2) * mine[("adaptive", p)]["v"] - n2 * V2) / n1
    V2c = chooser_cnt[("k2", p)]["v"]
    V1c = ((n1 + n2) * chooser_cnt[("adaptive", p)]["v"] - n2 * V2c) / n1
    print(f"{pnames[p]:<12}{V1:>9.2f}{V1c:>12.2f}{V1-V1c:>+8.2f}{V2:>9.2f}{V2c:>12.2f}{V2-V2c:>+8.2f}"
          f"{proj_d['V1']:>10.3f}{proj_d['V2']:>10.3f}")

# structured auto: 3 k1 + 5 k2 + 4 k4 rounds
n1, n2, n4 = 3, 5, 4
V1s = ((n1 + n2) * mine[("adaptive", "S")]["v"] - n2 * mine[("k2", "S")]["v"]) / n1
V2s = mine[("k2", "S")]["v"]
V4 = ((n1 + n2 + n4) * mine[("auto", "S")]["v"] - n1 * V1s - n2 * V2s) / n4
V1sc = ((n1 + n2) * chooser_cnt[("adaptive", "S")]["v"] - n2 * chooser_cnt[("k2", "S")]["v"]) / n1
V2sc = chooser_cnt[("k2", "S")]["v"]
V4c = ((n1 + n2 + n4) * chooser_cnt[("auto", "S")]["v"] - n1 * V1sc - n2 * V2sc) / n4
print(f"\nstructured auto (3 k1 + 5 k2 + 4 k4): V1 {V1s:.2f} (chooser {V1sc:.2f}, d {V1s-V1sc:+.2f}), "
      f"V2 {V2s:.2f} (chooser {V2sc:.2f}, d {V2s-V2sc:+.2f}), V4 {V4:.2f} (chooser {V4c:.2f}, d {V4-V4c:+.2f})")

print("\n## gap to 100 t/s (t/s = 1000*T/R)\n")
print(f"{'prompt (arm)':<26}{'T':>6}{'R ms':>8}{'tok/s':>8}{'need R<=':>10}{'dR ms':>9}{'dR %':>8}"
      f"{'need T>=':>10}{'dT':>8}{'dT %':>8}")
best = [("B", "adaptive"), ("B", "k2"), ("A", "adaptive"), ("A", "k2"),
        ("S", "auto"), ("S", "adaptive")]
for p, a in best:
    m = mine[(a, p)]
    T, R = m["T"], m["r"]
    needR = 10 * T
    needT = 0.1 * R
    print(f"{pnames[p]+' ('+names[a]+')':<26}{T:>6.3f}{R:>8.2f}{1000*T/R:>8.2f}{needR:>10.2f}"
          f"{needR-R:>+9.2f}{(needR/R-1)*100:>+7.1f}%{needT:>10.3f}{needT-T:>+8.3f}{(needT/T-1)*100:>+7.1f}%")

print("\n## B adaptive round budget\n")
m = mine[("adaptive", "B")]
print(f"R {m['r']:.2f} = draft {m['d']:.2f} + verify {m['v']:.2f} + host {m['r']-m['d']-m['v']:.2f}")
offB = mine[("off", "B")]["tpot"]
print(f"off step {offB:.1f} ms; extra-token cost (R - off)/(T-1) = {(m['r']-offB)/(m['T']-1):.2f} ms")
for a in ("k2", "adaptive", "auto"):
    mm = mine[(a, "B")]
    print(f"  B {names[a]:<18} R {mm['r']:.2f} draft {mm['d']:.2f} verify {mm['v']:.2f} "
          f"T {mm['T']:.3f} extra-token {(mm['r']-offB)/(mm['T']-1):.2f} ms")
