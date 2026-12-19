#!/usr/bin/env python3
"""W12-BUYBACK: turn the measured weight-error energies into a priced ranking.

The calibration.  KLD near the reference is quadratic in a logit perturbation and
a weight perturbation propagates linearly, so a format's KLD contribution is
proportional to the error energy `sum(err^2)` it puts into the weights:

    KLD(fmt) - KLD(ref) = k . E(fmt),        E(fmt) = sum over the claimed tensors of (w - w_q)^2

`k` is fitted from the measured anchors, separately for the dense set and the
hyper set (they are different tensor classes and their sensitivities differ);
within a class the model is one constant, which is what makes a *new* format
predictable from the bytes rather than from another 40-minute KLD arm.

Anchors used (all measured on this repo's own numbers, 100 chunks):
  dense  E4M3-per-row - Q8_0-per-32   = +0.0136   (0.06815 vs 0.05457)
  dense  fold-free    - Q8_0-per-32   = +0.00895  (GDN projections only; 0.06359 vs 0.05464)
  dense  BF16         - Q8_0-per-32   = -0.0014   (basalt's own paired DQ8 ablation, CI -0.0025..-0.0003)
  hyper  hc8-per-32   - BF16          = +0.00161  (W11-HC8, T=66, 100 chunks)
"""
import json
import sys

MB = 1e6

# Params of the two whitelists, from the checkpoint shapes (see the note's §1):
DENSE_PARAMS = {
    "gdn_qkv": 943.7e6,
    "gdn_z": 566.2e6,
    "gdn_out": 566.2e6,
    "attention_q": 377.5e6,
    "attention_k": 15.7e6,
    "attention_v": 15.7e6,
    "attention_o": 188.7e6,
    "shared_gate": 78.6e6,
    "shared_up": 78.6e6,
    "shared_down": 78.6e6,
    "lm_head": 635.7e6,
}
HYPER_PARAMS = 635.7e6
# Threaded layers per rank: 4 ranks in a serial layer-split pipeline; bytes quoted
# box-wide (the audit's own convention: 6.58 GB serial + 0.18 GB head a token).


def main():
    data = json.load(open(sys.argv[1]))
    dense = data["dense"]
    hyper = data["hyper"]
    E = {k: v for k, v in dense["total"]["energy"].items()}
    H = {k: v for k, v in hyper["total"]["energy"].items()}
    # Per-class energy of the shipped Q8_0 layout: what BF16-on-class-X would remove.
    C = {cls: entry["energy"]["q8_32_f32"] for cls, entry in dense["classes"].items()}

    k_e4m3 = 0.0136 / (E["e4m3_row"] - E["q8_32_f32"])
    gdn_share = (C["gdn_qkv"] + C["gdn_z"] + C["gdn_out"]) / E["q8_32_f32"]
    k_foldfree = 0.00895 / (gdn_share * (E["q8_row_f32"] - E["q8_32_f32"]))
    k_bf16 = 0.0014 / E["q8_32_f32"]
    k_dense = sorted((k_e4m3, k_foldfree, k_bf16))[1]
    # Two measurements of the same weight-format effect on the same tree's
    # default path: T=66 (prefill, reads the bf16 mirror) +0.00161 and T=1 (the
    # decode path, f32 read, no mirror) +0.00201. They agree, which is the
    # model's own support for "the operands, not the mirror".
    k_hyper_low = 0.00161 / H["hc8_32_f16"]
    k_hyper_high = 0.00201 / H["hc8_32_f16"]
    k_hyper = k_hyper_low

    print("# dense calibration, k per unit of error energy")
    print(f"  E4M3-per-row  k {k_e4m3:.3e}")
    print(f"  fold-free     k {k_foldfree:.3e}  (GDN share of the dense energy {gdn_share:.3f})")
    print(f"  BF16 (basalt) k {k_bf16:.3e}")
    print(f"  -> k_dense central {k_dense:.3e}, spread x{k_foldfree/k_e4m3:.1f}")
    print(
        f"  -> k_hyper {k_hyper_low:.3e} (T=66 +0.00161) .. {k_hyper_high:.3e} "
        f"(T=1 +0.00201), both from W11-HC8's own arms"
    )
    print()

    def dense_kld(energy):
        return k_dense * energy

    def range_kld(energy):
        return (k_e4m3 * energy, k_foldfree * energy)

    print("# dense-side buy-backs, from the shipped Q8_0-per-32 (f32 scales)")
    print("| lever | +MB/token | dE | dKLD (central) | range | KLD/GB |")
    print("|---|---:|---:|---:|---|---:|")
    rows = [
        ("per-16, f16 scales (byte-neutral: 1+2/16 = 1.125)", 0.0, E["q8_32_f32"] - E["q8_16_f16"]),
        ("per-16, f32 scales (the brief's lever a)", 3545.5e6 * 0.125 / MB, E["q8_32_f32"] - E["q8_16_f32"]),
        ("per-8, f16 scales", 3545.5e6 * 0.125 / MB, E["q8_32_f32"] - E["q8_8_f16"]),
        ("per-8, f32 scales", 3545.5e6 * 0.375 / MB, E["q8_32_f32"] - E["q8_8_f32"]),
        ("per-4, f16 scales", 3545.5e6 * 0.375 / MB, E["q8_32_f32"] - E["q8_4_f32"]),
        ("BF16 on gdn_qkv only", DENSE_PARAMS["gdn_qkv"] * 0.875 / MB, C["gdn_qkv"]),
        ("BF16 on gdn_z only", DENSE_PARAMS["gdn_z"] * 0.875 / MB, C["gdn_z"]),
        ("BF16 on attention_q only", DENSE_PARAMS["attention_q"] * 0.875 / MB, C["attention_q"]),
        ("BF16 on lm_head only", DENSE_PARAMS["lm_head"] * 0.875 / MB, C["lm_head"]),
        ("BF16 on the whole dense set", 3545.5e6 * 0.875 / MB, E["q8_32_f32"]),
    ]
    for label, mb, dE in rows:
        kld = dense_kld(dE)
        lo, hi = range_kld(dE)
        per_gb = f"{kld / (mb / 1000.0):.4f}" if mb > 0 else "free"
        print(f"| {label} | +{mb:.0f} | {dE:.2f} | -{kld:.5f} | -{hi:.5f}..-{lo:.5f} | {per_gb} |")
    print()

    print("# hyper-side formats, from BF16 (the shipped layout)")
    print("| format | B/param | MB/token | saved vs bf16 | dE | dKLD (pred) | T=66 (pred) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    hy = [
        ("bf16 (shipped)", 2.0, 0.0),
        ("hc8 per-32 f16 (W11-HC8, measured +0.00161)", 1.0625, H["hc8_32_f16"]),
        ("hc8 per-32 f16 + bf16 mirror", 1.0625, H["hc8_bf16_mirror"]),
        ("hc8 per-16 f16", 1.125, H["q8_16_f16"]),
        ("hc8 per-8 f16", 1.25, H["q8_8_f16"]),
        ("hc8 per-4 f16", 1.5, H["q8_4_f32"]),
        ("hc8 per-row f16 (fold-free)", 1.0625, H["q8_row_f32"]),
        ("e4m3 per-row (for scale)", 1.0016, H["e4m3_row"]),
    ]
    for label, bpp, energy in hy:
        mb = HYPER_PARAMS * bpp / MB
        dkld = k_hyper_low * energy
        dkld_hi = k_hyper_high * energy
        print(
            f"| {label} | {bpp} | {mb:.0f} | {1271.4 - mb:.0f} | {energy:.2f} | "
            f"+{dkld:.5f}..+{dkld_hi:.5f} | {0.05482 + dkld:.5f}..{0.05482 + dkld_hi:.5f} |"
        )
    print()

    print("# combinations with the W11-HC8 arm (T=66, control 0.05482, bar 0.05568)")
    print("| combination | MB/token vs bf16 hyper + shipped dense | predicted T=66 | inside? |")
    print("|---|---:|---:|---|")
    free_dense = dense_kld(E["q8_32_f32"] - E["q8_16_f16"])
    combos = [
        ("hc8 per-32 alone (measured 0.05643)", 596.0, 0.05643),
        ("hc8 per-32 + dense per-16 f16", 596.0, 0.05482 + k_hyper * H["hc8_32_f16"] - free_dense),
        ("hc8 per-16 f16", 556.2, 0.05482 + k_hyper * H["q8_16_f16"]),
        ("hc8 per-16 f16 + dense per-16 f16", 556.2, 0.05482 + k_hyper * H["q8_16_f16"] - free_dense),
        ("hc8 per-8 f16", 476.8, 0.05482 + k_hyper * H["q8_8_f16"]),
        ("hc8 per-8 f16 + dense per-16 f16", 476.8, 0.05482 + k_hyper * H["q8_8_f16"] - free_dense),
        ("hc8 per-4 f16", 317.8, 0.05482 + k_hyper * H["q8_4_f32"]),
        ("hc8 per-4 f16 + dense per-16 f16", 317.8, 0.05482 + k_hyper * H["q8_4_f32"] - free_dense),
    ]
    for label, mb, t66 in combos:
        verdict = "inside" if t66 <= 0.05568 else "**outside**"
        print(f"| {label} | -{mb:.0f} | {t66:.5f} | {verdict} by {abs(0.05568 - t66):.5f} |")
    print()
    print("# partial hc8: the whitelist narrowed by matrix kind (`up` vs `down`)")
    print("| hc8 on | matrices | saved MB/token | share of hyper energy | pred dKLD | pred T=66 |")
    print("|---|---:|---:|---:|---:|---:|")
    HC = {cls: hyper["classes"][cls]["energy"]["q8_32_f32"] for cls in hyper["classes"]}
    total_e = sum(HC.values())
    order = ["mlp_down", "attn_down", "attn_up", "mlp_up"]
    taken = 0.0
    for count, kind in enumerate(order, start=1):
        taken += HC[kind]
        share = taken / total_e
        dkld = k_hyper_low * taken
        dkld_hi = k_hyper_high * taken
        print(
            f"| {', '.join(order[:count])} | {48 * count} | {148 * count:.0f} | {share * 100:.1f} % | "
            f"+{dkld:.5f}..+{dkld_hi:.5f} | {0.05482 + dkld:.5f}..{0.05482 + dkld_hi:.5f} |"
        )
    print()
    print("# the brief's exchange rate, re-derived")
    e4m3_bytes_spent = -3545.5e6 * (1.125 - 1.0016) / MB
    print(
        f"  E4M3 -> Q8_0:  dKLD -0.0136 for {abs(e4m3_bytes_spent):.0f} MB = "
        f"{0.0136 / (abs(e4m3_bytes_spent) / 1000):.4f} KLD/GB"
    )
    per16 = dense_kld(E["q8_32_f32"] - E["q8_16_f32"])
    print(
        f"  Q8_0 per-32 -> per-16: dKLD -{per16:.5f} for +384 MB = {per16 / 0.384:.4f} KLD/GB "
        f"({0.0136 / (abs(e4m3_bytes_spent) / 1000) / (per16 / 0.384):.0f}x worse)"
    )


if __name__ == "__main__":
    main()
