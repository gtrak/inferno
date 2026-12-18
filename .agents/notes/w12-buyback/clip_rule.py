#!/usr/bin/env python3
"""W12-BUYBACK: is there free quality in the block *scale rule* itself?

`dense_int8.blockScale` sets `scale = widest / 127` so the block's largest
magnitude lands on the top of the grid (`|err| <= scale/2` on every element, the
invariant the tests pin).  That minimises the worst element's error, not the
block's error *energy* - and the energy is what the KLD calibration prices.

If a weight block carries one outlier far above the rest, the whole block pays
its grid: clipping the outlier to `alpha * widest` (alpha < 1) shrinks the step
for every other element.  Same codes, same scale, same bytes, same kernels: only
the quantiser's scale rule changes.  This sweeps alpha on the real weights.
"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from weight_error import ROOT, Shards, fp16_cover, to_bf16  # noqa: E402

ALPHAS = [1.0, 0.98, 0.95, 0.92, 0.88, 0.84, 0.80, 0.75, 0.70]


def quantise(x, block, alpha, scale_round):
    rows, cols = x.shape
    shaped = x.reshape(rows, cols // block, block)
    widest = np.abs(shaped).max(axis=2) * alpha
    scale = np.where(widest > 0, widest / 127.0, 1.0).astype(np.float32)
    if scale_round == "f16":
        scale = fp16_cover(scale, widest)
    code = np.clip(np.rint(shaped / scale[:, :, None]), -127.0, 127.0)
    return (code * scale[:, :, None]).reshape(rows, cols)


def main():
    shards = Shards(ROOT)
    layers = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    tensors = []
    for layer in layers:
        for block in ("attn_hyper_connection", "mlp_hyper_connection"):
            for matrix in ("input_mix_weight_down", "input_mix_weight_up"):
                tensors.append(f"model.language_model.layers.{layer}.{block}.{matrix}.weight")
    results = {}
    for block, scale_round in ((32, "f16"), (16, "f16"), (8, "f16"), (32, "f32"), (16, "f32")):
        totals = {}
        for alpha in ALPHAS:
            energy = 0.0
            signal = 0.0
            for name in tensors:
                x = shards.read_bf16(name)
                signal += float((x.astype(np.float64) ** 2).sum())
                err = quantise(x, block, alpha, scale_round) - x
                energy += float((err.astype(np.float64) ** 2).sum())
            totals[alpha] = energy / signal
        results[(block, scale_round)] = totals
        line = "  ".join(f"a={a:.2f} {totals[a] ** 0.5:.6f}" for a in ALPHAS)
        print(f"hyper block {block:2d} {scale_round}: rel_rms {line}", flush=True)

    # the dense set, for the same question
    dense = []
    for layer in layers:
        for part in (
            "linear_attn.in_proj_qkv",
            "linear_attn.in_proj_z",
            "linear_attn.out_proj",
            "mlp.shared_expert.gate_proj",
            "mlp.shared_expert.down_proj",
        ):
            name = f"model.language_model.layers.{layer}.{part}.weight"
            if shards.has(name):
                dense.append(name)
    for block, scale_round in ((32, "f32"), (16, "f16"), (16, "f32"), (8, "f16")):
        totals = {}
        for alpha in ALPHAS:
            energy = 0.0
            signal = 0.0
            for name in dense:
                x = shards.read_bf16(name)
                signal += float((x.astype(np.float64) ** 2).sum())
                err = quantise(x, block, alpha, scale_round) - x
                energy += float((err.astype(np.float64) ** 2).sum())
            totals[alpha] = energy / signal
        line = "  ".join(f"a={a:.2f} {totals[a] ** 0.5:.6f}" for a in ALPHAS)
        print(f"dense block {block:2d} {scale_round}: rel_rms {line}", flush=True)


if __name__ == "__main__":
    main()
