#!/usr/bin/env python3
"""W13-BUY: re-anchored pricing from the four T=66 gates and the real-weight
error energies in reanchor.json / f16fix.json / offset_scan.json."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- measured T=66 100-chunk gates (control 0.05482, deterministic) ----
CTL = 0.05482
BAR = 0.05568
MARGIN = BAR - CTL
GATES = {
    "hc8_full": {"d": 0.001613, "arm": 0.05643},
    "hc8_down": {"d": 0.001225, "arm": 0.05604},
    "hc8_up": {"d": 0.002137, "arm": 0.05695},
    "q8s": {"d": 0.001270, "arm": 0.05609},
}

RA = json.load(open(os.path.join(HERE, "reanchor.json")))
F16 = json.load(open(os.path.join(HERE, "f16fix.json")))
OS = json.load(open(os.path.join(HERE, "offset_scan.json")))
DC = RA["dense_classes"]
HC = RA["hyper_classes"]

DE = {}
DSIG = 0.0
for _c, _e in DC.items():
    DSIG += _e["signal"]
    for k, v in _e["energy"].items():
        DE[k] = DE.get(k, 0.0) + v
HE = {}
HSIG = 0.0
for _c, _e in HC.items():
    HSIG += _e["signal"]
    for k, v in _e["energy"].items():
        HE[k] = HE.get(k, 0.0) + v
OS_TOT = {}
for _c, dd in OS.items():
    for k, (e, em) in dd.items():
        a = OS_TOT.setdefault(k, [0.0, 0.0])
        a[0] += e
        a[1] += em

DENSE_PARAMS = 3_545_500_000.0
HYPER_PARAMS = 635_699_200.0
MB = 1e6

# ---- the corrected sensitivities ----
# Dense incoherent anchors: the three W12 anchors scored on the W12 energy scale
W12B = 41.693  # W12's q8_32_f32 dense E (the anchor denominator)
k_e4m3 = 0.0136 / (768.403 - W12B)
gdn_share = (14.783 + 7.686 + 6.476) / DE["q8_32_f32"]
k_fold = 0.00895 / (gdn_share * (284.256 - W12B))
k_bf16 = 0.0014 / W12B
k_dense_lo, k_dense_central, k_dense_hi = sorted((k_e4m3, k_fold, k_bf16))
# Dense coherent f16-scale cost from the W11-Q8S gate on the measured dE
dE_q8s = DE["q8_32_f16"] - DE["q8_32_f32"]
k_dense_coherent = GATES["q8s"]["d"] / dE_q8s

# Hyper anchors on the T=66 operand energy (hc8 + bf16 mirror)
E32 = HE["hc8_32_mirror"]
E32_raw = HE["hc8_32_f16"]
E_down32 = sum(HC[c]["energy"]["hc8_32_mirror"] for c in ("attn_down", "mlp_down", "mixer_down"))
E_up32 = sum(HC[c]["energy"]["hc8_32_mirror"] for c in ("attn_up", "mlp_up", "mixer_up"))
assert abs(E_down32 + E_up32 - E32) < 1e-6
E_down_raw = sum(HC[c]["energy"]["hc8_32_f16"] for c in ("attn_down", "mlp_down", "mixer_down"))
E_up_raw = sum(HC[c]["energy"]["hc8_32_f16"] for c in ("attn_up", "mlp_up", "mixer_up"))
k_full = GATES["hc8_full"]["d"] / E32
k_down = GATES["hc8_down"]["d"] / E_down32
k_up = GATES["hc8_up"]["d"] / E_up32
k_full_raw = GATES["hc8_full"]["d"] / E32_raw
k_down_raw = GATES["hc8_down"]["d"] / E_down_raw
k_up_raw = GATES["hc8_up"]["d"] / E_up_raw

print("== measured error energies (scaled to the model: 3.5455 G dense / 635.7 M hyper params)")
print(f"dense: default E {DE['q8_32_f32']:.4f}  q8s arm E {DE['q8_32_f16']:.4f}  dE {dE_q8s:+.4f}  "
      f"scale-only {DE['q8_32_scale_only']:.4f}  signal {DSIG:.1f}  default rel_rms {(DE['q8_32_f32']/DSIG)**0.5:.5f}")
print(f"dense B-RN (codes vs stored f16 scale) E {F16['br']:.4f}  dE {F16['br']-DE['q8_32_f32']:+.4f}; "
      f"B-cover {F16['bc']:.4f}  dE {F16['bc']-DE['q8_32_f32']:+.4f}; "
      f"B-RN code flips vs default ~{F16['flips_br']/2/150*100:.1f}% of elements (per-tensor 0.6-0.8%)")
print(f"hyper: E mirror 32 {E32:.3f} (raw {E32_raw:.3f}) | down mirror {E_down32:.2f} (raw {E_down_raw:.2f}) | "
      f"up mirror {E_up32:.2f} (raw {E_up_raw:.2f})")
print(f"hyper mirror E by width: 16 {HE['hc8_16_mirror']:.2f}  8 {HE['hc8_8_mirror']:.2f}  4 {HE['hc8_4_mirror']:.2f}")

print("\n== corrected sensitivities (KLD per unit weight-error energy E)")
print(f"  dense incoherent anchors: E4M3 {k_e4m3:.3e}  foldfree {k_fold:.3e}  BF16 {k_bf16:.3e} -> "
      f"central {k_dense_central:.3e}  range [{k_dense_lo:.3e}, {k_dense_hi:.3e}] (x{k_dense_hi/k_dense_lo:.1f})")
print(f"  dense f16-scale COHERENT: k = {k_dense_coherent:.4f} per E ({k_dense_coherent/k_dense_central:.0f}x central); "
      f"dE {dE_q8s:+.4f} -> {GATES['q8s']['d']:+.5f}")
print(f"  hyper hc8 (mirror E): full {k_full:.3e}  down {k_down:.3e} ({k_down/k_full:.2f}x)  up {k_up:.3e} ({k_up/k_full:.2f}x)")
print(f"  hyper hc8 (raw E):    full {k_full_raw:.3e}  down {k_down_raw:.3e}  up {k_up_raw:.3e}")
print(f"  non-additivity: down+up {GATES['hc8_down']['d']+GATES['hc8_up']['d']:+.6f} vs full {GATES['hc8_full']['d']:+.6f} "
      f"-> interaction {GATES['hc8_full']['d']-GATES['hc8_down']['d']-GATES['hc8_up']['d']:+.6f}")

# ---- dense levers ----
print("\n== dense levers re-priced (gains positive = KLD reduction; central + range; coherent f16 cost subtracted in net)")
rows = []
def add_dense(label, dE_incoh, bytes_mb, coh_cost=0.0):
    g_lo, g_c, g_hi = k_dense_lo * dE_incoh, k_dense_central * dE_incoh, k_dense_hi * dE_incoh
    rows.append((label, bytes_mb, dE_incoh, g_c - coh_cost, g_lo - coh_cost, g_hi - coh_cost, coh_cost))

add_dense("per-16 f32 (+443 MB)", DE["q8_32_f32"] - DE["q8_16_f32"], DENSE_PARAMS * (1 + 4 / 16 - 1.125))
add_dense("per-16 f16, W11-Q8S rule (byte-neutral)", DE["q8_32_f32"] - DE["q8_16_f16"], 0.0, GATES["q8s"]["d"])
add_dense("per-16 f16, B-RN quantiser (byte-neutral)", DE["q8_32_f32"] - DE["q8_16_f32"] - (F16["br"] - DE["q8_32_f32"]) * 0.5, 0.0)
add_dense("per-8 f32 (+1,330 MB)", DE["q8_32_f32"] - DE["q8_8_f32"], DENSE_PARAMS * (1 + 4 / 8 - 1.125))
add_dense("per-8 f16, W11-Q8S rule (+443 MB)", DE["q8_32_f32"] - DE["q8_8_f16"], DENSE_PARAMS * (1 + 2 / 8 - 1.125), GATES["q8s"]["d"])
add_dense("per-4 f16, W11-Q8S rule (+1,330 MB)", DE["q8_32_f32"] - DE["q8_4_f16"], DENSE_PARAMS * (1 + 2 / 4 - 1.125), GATES["q8s"]["d"])
class_params = {
    "gdn_qkv": 943.718e6, "gdn_z": 566.231e6, "gdn_out": 566.231e6,
    "attention_q": 377.487e6, "attention_k": 15.729e6, "attention_v": 15.729e6,
    "attention_o": 188.744e6, "shared_gate": 78.643e6, "shared_up": 78.643e6,
    "shared_down": 78.643e6, "lm_head": 635.699e6,
}
for cls in ("gdn_qkv", "gdn_z", "gdn_out", "attention_q", "attention_o", "lm_head"):
    add_dense(f"BF16 on {cls}", DC[cls]["energy"]["q8_32_f32"], class_params[cls] * 0.875)
add_dense("BF16 on attention_k+v", DC["attention_k"]["energy"]["q8_32_f32"] + DC["attention_v"]["energy"]["q8_32_f32"],
          (class_params["attention_k"] + class_params["attention_v"]) * 0.875)
add_dense("BF16 on shared gate+up+down", sum(DC[c]["energy"]["q8_32_f32"] for c in ("shared_gate", "shared_up", "shared_down")),
          3 * class_params["shared_gate"] * 0.875)
add_dense("BF16 on the whole dense set", DE["q8_32_f32"], DENSE_PARAMS * 0.875)

print("| lever | +MB/token | removed E | net dKLD central | range | f16 coherent cost |")
for label, mb, dE, cen, lo, hi, coh in rows:
    print(f"| {label} | {mb:+.0f} | {dE:.2f} | {cen:+.5f} | {lo:+.5f}..{hi:+.5f} | {('+%.5f' % coh) if coh else '-'} |")

# ---- hyper variants ----
print("\n== hyper hc8 variants (E_mirror = T=66 operand energy; T66 predictions A/B/C/D)")
aff_ratio = OS_TOT["hc8_32_block_affine"][1] / OS_TOT["hc8_32_cover"][1]
mir_map = {
    "bf16": None,
    "hc8_32": E32,
    "hc8_16": HE["hc8_16_mirror"],
    "hc8_8": HE["hc8_8_mirror"],
    "hc8_4": HE["hc8_4_mirror"],
    "aff_32": OS_TOT["hc8_32_block_affine"][1],
    "aff_16": HE["hc8_16_mirror"] * aff_ratio,
    "aff_8": HE["hc8_8_mirror"] * aff_ratio,
    "aff_4": HE["hc8_4_mirror"] * aff_ratio,
    "row_32": OS_TOT["hc8_32_row_mean"][1],
    "rn_32": OS_TOT["hc8_32_rn"][1],
}
print(f"affine/cover ratio {aff_ratio:.4f}; affine mirror E: 32 {mir_map['aff_32']:.2f} 16 {mir_map['aff_16']:.2f} "
      f"8 {mir_map['aff_8']:.2f} 4 {mir_map['aff_4']:.2f}")
variants = [
    ("bf16 (shipped)", 2.0, "bf16"),
    ("hc8 per-32 (measured)", 1.0625, "hc8_32"),
    ("hc8 per-16", 1.125, "hc8_16"),
    ("hc8 per-8", 1.25, "hc8_8"),
    ("hc8 per-4", 1.5, "hc8_4"),
    ("hc8 per-32 + block affine (+39.7 MB)", 1.125, "aff_32"),
    ("hc8 per-16 + block affine", 1.1875, "aff_16"),
    ("hc8 per-8 + block affine", 1.3125, "aff_8"),
    ("hc8 per-4 + block affine", 1.5625, "aff_4"),
    ("hc8 per-32 + row-mean offset (+2 MB)", 1.0625 + 2.05 / 1271.4 * 1e0, "row_32"),
    ("hc8 per-32 RN scale (no cover)", 1.0625, "rn_32"),
]
print("| variant | B/param | MB/tok | saved MB | E_mir | A full-k | B per-kind | C sqrt | D k_down |")
for label, bpp, key in variants:
    Em = mir_map[key]
    mb = HYPER_PARAMS * bpp / MB
    saved = 1271.398 - mb
    if Em is None:
        print(f"| {label} | {bpp:.4f} | {mb:.0f} | 0 | 0 | {CTL:.5f} | - | - | - |")
        continue
    r = Em / E32
    dA = GATES["hc8_full"]["d"] * r
    dB = (k_down * E_down32 + k_up * E_up32) * r
    dC = GATES["hc8_full"]["d"] * (r ** 0.5)
    dD = k_down * Em
    print(f"| {label} | {bpp:.4f} | {mb:.0f} | {saved:.0f} | {Em:.2f} | "
          f"{CTL+dA:.5f} ({BAR-(CTL+dA):+.5f}) | {CTL+dB:.5f} ({BAR-(CTL+dB):+.5f}) | "
          f"{CTL+dC:.5f} ({BAR-(CTL+dC):+.5f}) | {CTL+dD:.5f} ({BAR-(CTL+dD):+.5f}) |")

# ---- combinations ----
print("\n== combinations with dense buy-backs (A central gains)")
combos = [
    ("hc8/32 + dense per-16 f32", GATES["hc8_full"]["d"] - 0.000413, 596 - 443),
    ("hc8/32 + dense per-8 f32", GATES["hc8_full"]["d"] - 0.000752, 596 - 1330),
    ("hc8/32 + BF16 gdn_qkv", GATES["hc8_full"]["d"] - 0.000496, 596 - 826),
    ("hc8/32 + BF16 gdn_qkv+gdn_z", GATES["hc8_full"]["d"] - 0.000754, 596 - 1321),
    ("hc8/32 + BF16 whole dense", GATES["hc8_full"]["d"] - 0.001417, 596 - 3102),
    ("hc8/32 + per-16 f16 (W11-Q8S rule, byte-neutral)", GATES["hc8_full"]["d"] + 0.00086, 596),
    ("hc8/16 + dense per-16 f32", 0.001132 - 0.000413, 556 - 443),
    ("hc8/8 + dense per-16 f32", 0.000738 - 0.000413, 477 - 443),
    ("hc8/4 + dense per-16 f32", 0.000420 - 0.000413, 318 - 443),
    ("hc8/8 affine + dense per-16 f32", 0.000462 - 0.000413, 437 - 443),
    ("hc8 per-32 + hyper two-term remainder (wall-only, ~+383 ms)", GATES["hc8_full"]["d"] - 0.0002, 596),
]
for label, d, net in combos:
    t = CTL + d
    print(f"| {label} | +{d:.6f} | {t:.5f} | inside {BAR-t:+.5f} | net saved {net:+d} MB |")
