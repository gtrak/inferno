#!/usr/bin/env python3
"""W13-BUY: hc8 quantiser variants at per-32 (and per-16) on the real hyper
weights: symmetric max-block, RN scale, clipping, and offsets (per-tensor,
per-row, per-block) with the mirror energy the T=66 prefill actually reads."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reanchor as R

def quant(x, block, rule="cover", offset=None, clip=1.0):
    rows, cols = x.shape
    shaped = R.blocks(x, block)
    if offset is not None:
        shaped = shaped - offset.reshape(rows, 1, 1) if offset.ndim == 1 else shaped - offset[:, :, None]
    widest = np.abs(shaped).max(axis=2)
    raw = np.where(widest > 0, widest / np.float32(127.0) * np.float32(clip), np.float32(1.0))
    if rule == "cover":
        scale = R.cover_f16(raw, widest)
    else:
        scale = raw.astype(np.float16).astype(np.float32)
        scale = np.where(scale > 0, scale, np.float32(1.0))
    inv = np.float32(1.0) / scale
    code = np.clip(R.round_away(shaped * inv[:, :, None]), -127.0, 127.0)
    rec = code * scale[:, :, None]
    if offset is not None:
        rec = rec + (offset.reshape(rows, 1, 1) if offset.ndim == 1 else offset[:, :, None])
    return rec.reshape(rows, cols)

def main():
    shards = R.Shards(R.ROOT)
    specs = R.hyper_specs(shards)
    scale = 48.0 / len(R.LAYERS)
    kinds = {}
    for cls, layer, name, rows in specs:
        x = shards.read_bf16(name, rows)
        mult = scale if layer is not None else 1.0
        out = kinds.setdefault(cls, {})
        def add(key, rec):
            e = R.energy(x - rec)
            em = R.energy(x - R.to_bf16(rec))
            out[key] = out.get(key, (0.0, 0.0))
            out[key] = (out[key][0] + e * mult, out[key][1] + em * mult)
        add("hc8_32_cover", quant(x, 32, "cover"))
        add("hc8_32_rn", quant(x, 32, "rn"))
        # per-tensor offset: midrange and mean
        for label, off in (("tensor_mid", np.float32((x.max() + x.min()) / 2.0)),
                           ("tensor_mean", np.float32(x.mean()))):
            add(f"hc8_32_{label}", quant(x, 32, "rn", offset=np.full(x.shape[0], off, dtype=np.float32)))
        # per-row offset: midrange and mean of each row
        off_mid = ((x.max(axis=1) + x.min(axis=1)) / 2.0).astype(np.float16).astype(np.float32)
        off_mean = x.mean(axis=1).astype(np.float16).astype(np.float32)
        add("hc8_32_row_mid", quant(x, 32, "rn", offset=off_mid))
        add("hc8_32_row_mean", quant(x, 32, "rn", offset=off_mean))
        # per-block affine: offset = (hi+lo)/2, scale = (hi-lo)/254
        shaped = R.blocks(x, 32)
        hi = shaped.max(axis=2); lo = shaped.min(axis=2)
        s = ((hi - lo) / np.float32(254.0)).astype(np.float16).astype(np.float32)
        s = np.where(s > 0, s, np.float32(1.0))
        off = ((hi + lo) / np.float32(2.0)).astype(np.float16).astype(np.float32)
        inv = np.float32(1.0) / s
        code = np.clip(R.round_away((shaped - off[:, :, None]) * inv[:, :, None]), -127.0, 127.0)
        rec = (code * s[:, :, None] + off[:, :, None]).reshape(x.shape)
        add("hc8_32_block_affine", rec)
        add("hc8_16_cover", quant(x, 16, "cover"))
        add("hc8_8_cover", quant(x, 8, "cover"))
        add("hc8_4_cover", quant(x, 4, "cover"))
        print(cls, name.split("layers.")[-1], "done", flush=True)
    json.dump(kinds, open("offset_scan.json", "w"), indent=1)
    tot = {}
    for cls, d in kinds.items():
        for k, (e, em) in d.items():
            a = tot.setdefault(k, [0.0, 0.0])
            a[0] += e; a[1] += em
    print("\n| variant | E raw | E mirror |")
    for k in sorted(tot, key=lambda x: tot[x][0]):
        print(f"| {k:22s} | {tot[k][0]:8.2f} | {tot[k][1]:8.2f} |")

if __name__ == "__main__":
    main()
