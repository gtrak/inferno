#!/usr/bin/env python3
"""Derived tables for W18-SERVED5 (trunk df22f15, 2026-12-21) from the harness
log, against W17-SERVED4's measured served on a4aed17 (06:07-06:21 UTC
2026-12-21). Since a4aed17: W18-FIXED2 (moe_route_resolve rows union build:
walls k=1 -0.177, k=2 -0.002, k=4 -0.467 ms; clean-verify device k=2 -0.150),
W18-BASEROOM (hyper 1-row streams4: decode -0.251 ms/token; gated q8 shared
prefetch verify k=1 -0.158, k=2 -0.089, k=4 -0.314), W18-VERIFYROOM (rows-3
kernels: verify k=1 +0.016, k=2 -0.732, k=4 -0.206) merged."""
import re
import sys

PATH = sys.argv[1] if len(sys.argv) > 1 else "/tmp/w18-served5/logs/harness.log"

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

# --- W17-SERVED4 measured baseline (trunk a4aed17, 06:07-06:21 UTC 2026-12-21) ---
base = {
    ("off", "A"): dict(tps=52.94, tpot=18.9), ("off", "B"): dict(tps=53.10, tpot=18.8),
    ("off", "S"): dict(tps=50.62, tpot=19.8),
    ("k2", "A"): dict(tps=77.51, r=29.68, dr=2.92, v=26.57, T=2.300, acc=0.700),
    ("k2", "B"): dict(tps=98.48, r=29.19, dr=2.91, v=26.14, T=2.875, acc=0.938),
    ("k2", "S"): dict(tps=66.82, r=33.14, dr=3.17, v=29.74, T=2.214, acc=0.607),
    ("adaptive", "A"): dict(tps=85.86, r=26.79, dr=2.35, v=24.27, T=2.300, acc=0.867),
    ("adaptive", "B"): dict(tps=100.35, r=28.65, dr=2.77, v=25.75, T=2.875, acc=1.000),
    ("adaptive", "S"): dict(tps=66.60, r=31.03, dr=2.76, v=28.09, T=2.067, acc=0.680),
    ("auto", "A"): dict(tps=85.56, r=26.88, dr=2.35, v=24.30, T=2.300, acc=0.867),
    ("auto", "B"): dict(tps=100.21, r=28.69, dr=2.77, v=25.75, T=2.875, acc=1.000),
    ("auto", "S"): dict(tps=75.33, r=34.30, dr=1.81, v=32.26, T=2.583, acc=0.655),
    ("bracket", "A"): dict(tps=52.90, tpot=18.9), ("bracket", "B"): dict(tps=53.05, tpot=18.9),
    ("bracket", "S"): dict(tps=50.50, tpot=19.8),
}

# --- lane deltas since a4aed17 (ms) ---
# W18-BASEROOM verify medians; draft -2.635 us/launch, 2T+1.875 launches/round
base_v = {"k1": -0.158, "k2": -0.089, "k4": -0.314}
# W18-VERIFYROOM measured wall k=2 mean -0.732 (k=1 +0.016, k=4 -0.206)
vr_v = {"k1": +0.016, "k2": -0.732, "k4": -0.206}
# W18-FIXED2 measured wall pair means (not in the brief projection)
fx_v = {"k1": -0.177, "k2": -0.002, "k4": -0.467}
mix = {
    ("k2", "A"): {"k2": 1}, ("k2", "B"): {"k2": 1}, ("k2", "S"): {"k2": 1},
    ("adaptive", "A"): {"k1": 5, "k2": 5}, ("adaptive", "B"): {"k1": 1, "k2": 7},
    ("adaptive", "S"): {"k1": 1, "k2": 2},
    ("auto", "A"): {"k1": 5, "k2": 5}, ("auto", "B"): {"k1": 1, "k2": 7},
    ("auto", "S"): {"k1": 3, "k2": 5, "k4": 4},
}

def mixavg(m, vals):
    n = sum(m.values())
    return sum(c * vals.get(k, 0.0) for k, c in m.items()) / n

def draft_delta(T):
    return -(2 * T + 1.875) * 2.635e-3

proj = {}
for (a, p), b in base.items():
    if a == "off":
        nr = b["tpot"] - 0.2342
        proj[(a, p)] = 1000.0 / nr
    elif a == "bracket":
        proj[(a, p)] = 1000.0 / (b["tpot"] - 0.2342)
    else:
        m = mix[(a, p)]
        nr = b["r"] + mixavg(m, base_v) + draft_delta(b["T"]) + mixavg(m, vr_v)
        proj[(a, p)] = 1000.0 * b["T"] / nr

# brief-stated projections (the numbers quoted in the task brief / VERIFYROOM §5)
brief = {
    ("adaptive", "A"): 87.48, ("adaptive", "B"): 103.07, ("auto", "B"): 102.92,
    ("k2", "B"): 101.34, ("auto", "S"): 76.58, ("off", "B"): 53.58,
}

# brief projections for other rows use the same chain (already in proj); the
# k=2 B brief omits the BASEROOM draft delta (29.101 vs 29.081 baseline).

names = {"off": "off", "k2": "mtp k=2 (fixed)", "adaptive": "mtp k=2 adaptive",
         "auto": "auto", "bracket": "off (bracket)"}
pnames = {"A": "A", "B": "B", "S": "structured"}

print("## served table (medians of 6 after 1 warm-up) — trunk df22f15\n")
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

print("\n## vs W17-SERVED4 (measured on a4aed17, 06:07-06:21 UTC 2026-12-21)\n")
print(f"{'arm':<20}{'prompt':<12}{'W17S4 t/s':>10}{'now':>9}{'delta':>9}{'pct':>8}{'dR ms':>8}{'off-norm':>10}")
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
print("off ratio (now/W17-SERVED4):", {p: round(off_ratio[p], 5) for p in "ABS"})
print("  (expected >1 on all prompts: W18-BASEROOM's 1-row hyper up entry "
      "changed the decode path; off is not the pure-noise control vs W17S4 "
      "— the bracket vs opening off is the rule-16 control.)")

print("\n## vs projections\n")
print("(a) brief-stated projections (task brief; VERIFYROOM §5 chain)\n")
print(f"{'prompt':<12}{'arm':<18}{'brief':>7}{'measured':>9}{'Δ':>7}{'Δ %':>7}{'R brief':>8}{'R now':>8}{'dR':>7}")
for (a, p), bj in brief.items():
    now = mine[(a, p)]["tps"]
    if a == "off":
        rb = 1000.0 / bj
        rnow = mine[(a, p)]["tpot"]
    else:
        rb = 1000.0 * mine[(a, p)]["T"] / bj
        rnow = mine[(a, p)]["r"]
    print(f"{pnames[p]:<12}{names[a]:<18}{bj:>7.2f}{now:>9.2f}{now-bj:>+7.2f}{(now/bj-1)*100:>+6.2f}%"
          f"{rb:>8.2f}{rnow:>8.2f}{rnow-rb:>+7.2f}")

print("\n(b) official chain (W17S4 + BASEROOM(draft+verify) + VERIFYROOM verify), "
      "all rows\n")
print(f"{'prompt':<12}{'arm':<18}{'R proj':>8}{'R now':>8}{'dR':>7}{'t/s proj':>9}{'t/s now':>9}{'d t/s':>8}")
for a in ["k2", "adaptive", "auto"]:
    for p in "ABS":
        b, m = base[(a, p)], mine[(a, p)]
        mm = mix[(a, p)]
        nr = b["r"] + mixavg(mm, base_v) + draft_delta(b["T"]) + mixavg(mm, vr_v)
        rp = 1000.0 * b["T"] / nr
        print(f"{pnames[p]:<12}{names[a]:<18}{nr:>8.3f}{m['r']:>8.2f}{m['r']-nr:>+7.3f}"
              f"{rp:>9.2f}{m['tps']:>9.2f}{m['tps']-rp:>+8.2f}")

print("\n(c) same chain PLUS W18-FIXED2 measured wall pair means "
      "(k1 -0.177, k2 -0.002, k4 -0.467)\n")
print(f"{'prompt':<12}{'arm':<18}{'R proj':>8}{'R now':>8}{'dR':>7}{'t/s proj':>9}{'t/s now':>9}{'d t/s':>8}")
for a in ["k2", "adaptive", "auto"]:
    for p in "ABS":
        b, m = base[(a, p)], mine[(a, p)]
        mm = mix[(a, p)]
        nr = (b["r"] + mixavg(mm, base_v) + draft_delta(b["T"])
              + mixavg(mm, vr_v) + mixavg(mm, fx_v))
        rp = 1000.0 * b["T"] / nr
        print(f"{pnames[p]:<12}{names[a]:<18}{nr:>8.3f}{m['r']:>8.2f}{m['r']-nr:>+7.3f}"
              f"{rp:>9.2f}{m['tps']:>9.2f}{m['tps']-rp:>+8.2f}")

print("\n## walls: R = draft + verify + host, vs W17-SERVED4 and predicted lane deltas\n")
print(f"{'arm':<18}{'prompt':<12}{'R now':>8}{'draft':>7}{'verify':>8}{'host':>7}   "
      f"W17S4 R/dr/v   dDraft  dV   predV_delta")
for a in ["k2", "adaptive", "auto"]:
    for p in "ABS":
        m, b = mine[(a, p)], base[(a, p)]
        mm = mix[(a, p)]
        pv = mixavg(mm, base_v) + mixavg(mm, vr_v)
        print(f"{names[a]:<18}{pnames[p]:<12}{m['r']:>8.2f}{m['dr']:>7.2f}{m['v']:>8.2f}{m['r']-m['dr']-m['v']:>7.2f}   "
              f"{b['r']:.2f}/{b['dr']:.2f}/{b['v']:.2f}  {m['dr']-b['dr']:>+7.2f}  {m['v']-b['v']:>+6.2f}  {pv:>+6.2f}")

print("\n## per-row verify walls solved from the depth mixes (V1/V2), vs W17-SERVED4\n")
print(f"{'prompt':<12}{'V1 now':>9}{'V1 W17S4':>9}{'dV1':>8}{'V2 now':>9}{'V2 W17S4':>9}{'dV2':>8}")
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
print(f"\nstructured auto (3 k1 + 5 k2 + 4 k4): V1 {v1s:.2f} (W17S4 {v1sb:.2f}, d {v1s-v1sb:+.2f}); "
      f"V2 {v2s:.2f} (W17S4 {v2sb:.2f}, d {v2s-v2sb:+.2f}); V4 {v4:.2f} (W17S4 {v4b:.2f}, d {v4-v4b:+.2f})")

print("\n## gap to basalt prose band 101.8-102.7 t/s (t/s = 1000*T/R; need R <= 1000*T/rate)\n")
print(f"{'prompt (arm)':<28}{'T':>6}{'R ms':>8}{'tok/s':>8}"
      f"{'Rmax@101.8':>11}{'dR@101.8':>9}{'Rmax@102.7':>11}{'dR@102.7':>9}{'verdict':>12}")
best = [("B", "adaptive"), ("B", "auto"), ("B", "k2"), ("A", "adaptive"), ("A", "auto"), ("A", "k2"),
        ("S", "auto"), ("S", "adaptive"), ("S", "k2")]
for p, a in best:
    m = mine[(a, p)]
    T, R, tps = m["T"], m["r"], m["tps"]
    rlo, rhi = 1000.0 * T / 101.8, 1000.0 * T / 102.7
    if tps >= 102.7:
        v = "ABOVE BAND"
    elif tps >= 101.8:
        v = "IN BAND"
    else:
        v = "BELOW"
    label = pnames[p] + " (" + names[a] + ")"
    print(f"{label:<28}{T:>6.3f}{R:>8.2f}{tps:>8.2f}"
          f"{rlo:>11.3f}{rlo-R:>+9.3f}{rhi:>11.3f}{rhi-R:>+9.3f}{v:>12}")

print("\n## B round budget and extra-token cost\n")
offB = mine[("off", "B")]["tpot"]
offB_w17 = base[("off", "B")]["tpot"]
for a in ("k2", "adaptive", "auto"):
    m = mine[(a, "B")]
    b = base[(a, "B")]
    print(f"B {names[a]:<18} R {m['r']:.2f} = draft {m['dr']:.2f} + verify {m['v']:.2f} + host "
          f"{m['r']-m['dr']-m['v']:.2f}; T {m['T']:.3f}; off step {offB:.1f} ms (W17S4 {offB_w17:.1f}); "
          f"extra-token (R-off)/(T-1) = {(m['r']-offB)/(m['T']-1):.2f} ms "
          f"(W17S4 {(b['r']-offB_w17)/(b['T']-1):.2f} ms)")
print(f"off B TPOT {offB:.2f} ms (bracket {mine[('bracket','B')]['tpot']:.2f} ms); "
      f"W17-SERVED4 off B TPOT {base[('off','B')]['tpot']:.1f} ms; "
      f"W18-BASEROOM paired burst arm 18.66 ms/token")

print("\n## controls (rule 16)\n")
for p in "ABS":
    o, br, o_w = mine[("off", p)], mine[("bracket", p)], base[("off", p)]
    print(f"{pnames[p]:<12} off {o['tps']:.2f}  bracket {br['tps']:.2f}  "
          f"bracket/off {(br['tps']/o['tps']-1)*100:+.2f}%  "
          f"off vs W17S4 {(o['tps']/o_w['tps']-1)*100:+.2f}%  "
          f"off ratios now/W17S4 {o['tps']/o_w['tps']:.5f}")
