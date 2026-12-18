#!/usr/bin/env python3
"""W12-BUYBACK: the weight-error energy of every candidate format, measured on
the REAL checkpoint weights (CPU only, no GPU).

The brief's exchange rate (`0.037 KLD per GB`, from E4M3 -> Q8_0) is a linear
extrapolation through one point, and it cannot be right in general: KLD near a
reference is quadratic in a logit perturbation, a weight perturbation propagates
linearly, so a format's KLD contribution is proportional to its error *energy*
`sum(err^2)` - which is what this script measures, per format, per class.

Formats (all quantised from the checkpoint's own BF16, one rounding):

  q8_32_f32        the shipped dense layout: int8, one f32 scale per 32
  q8_16_f32        lever (a): 16-element blocks
  q8_8_f32         at 8, for the trend
  q8_row_f32       `INFERNO_DENSE_INT8_FOLDFREE`: one scale per output row
  e4m3_row         the pre-switch dense format: E4M3, one f32 scale per row
  hc8_32_f16       W11-HC8's format: int8, one fp16 scale per 32, rounded to cover
  hc8_bf16_mirror  hc8 as the T=66 prefill path reads it: the dequantised value
                   rounded once more to bf16
  q8_16_f16        int8, 16-element fp16 scale (byte-neutral against per-32 f32)
  nvfp4_16         the experts' format (E2M1 code + per-16 scale) for reference
"""
import json
import mmap
import os
import struct
import sys

import numpy as np

ROOT = os.path.expanduser("~/models/qwen38-flash-next-nvfp4")


class Shards:
    """Reads BF16 tensors straight out of the sharded checkpoint."""

    def __init__(self, root):
        self.root = root
        index = json.load(open(os.path.join(root, "model.safetensors.index.json")))
        self.map = index["weight_map"]
        self.headers = {}
        self.files = {}

    def _open(self, shard):
        if shard not in self.files:
            path = os.path.join(self.root, shard)
            handle = open(path, "rb")
            self.files[shard] = (handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ))
        return self.files[shard][1]

    def _header(self, shard):
        if shard not in self.headers:
            mapped = self._open(shard)
            (length,) = struct.unpack("<Q", mapped[:8])
            self.headers[shard] = json.loads(mapped[8 : 8 + length])
            self.headers[shard]["__data__"] = 8 + length
        return self.headers[shard]

    def has(self, name):
        return name in self.map

    def shape(self, name):
        shard = self.map[name]
        return self._header(shard)[name]["shape"]

    def read_bf16(self, name, rows=None):
        shard = self.map[name]
        header = self._header(shard)
        entry = header[name]
        assert entry["dtype"] == "BF16", entry["dtype"]
        shape = entry["shape"]
        assert len(shape) == 2, shape
        cols = shape[-1]
        first, count = (0, shape[0]) if rows is None else rows
        offset = header["__data__"] + entry["data_offsets"][0] + first * cols * 2
        raw = np.frombuffer(self._open(shard), dtype=np.uint16, count=count * cols, offset=offset)
        return (raw.astype(np.uint32) << 16).view(np.float32).reshape(count, cols)


def to_bf16(x):
    """Round f32 to bf16, round-to-nearest-even - what `f32_to_bf16` does."""
    words = x.astype(np.float32).view(np.uint32)
    rounding = 0x7FFF + ((words >> 16) & 1)
    return ((words + rounding) & 0xFFFF0000).view(np.float32)


def fp16_cover(scale_f32, widest):
    """fp16 scale rounded to *cover* the block: hc8's rule."""
    bits = scale_f32.astype(np.float16)
    fine = bits.astype(np.float32) * 127.0 >= widest
    steps = 0
    while not fine.all() and steps < 8:
        stepped = np.nextafter(bits, np.float16(np.inf))
        stepped = np.where(np.isinf(stepped.astype(np.float32)), np.float16(65504.0), stepped)
        bits = np.where(fine, bits, stepped)
        fine = bits.astype(np.float32) * 127.0 >= widest
        steps += 1
    return bits.astype(np.float32)


NVFP4_MAGS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def nvfp4_grid(q):
    """Nearest E2M1 magnitude for a quotient already divided by its block scale."""
    flat = np.abs(q).reshape(-1)
    out = np.empty_like(flat)
    idx = np.clip(np.searchsorted(NVFP4_MAGS, flat), 1, 7)
    lower = NVFP4_MAGS[idx - 1]
    upper = NVFP4_MAGS[idx]
    out[:] = np.where(flat - lower <= upper - flat, lower, upper)
    return (np.sign(q.reshape(-1)) * out).reshape(q.shape)


def block_scaled(x, block, scale_round, grid_max=127.0, grid="int8", mirror_bf16=False):
    """Quantise each row of `x` in blocks of `block` along the contracted axis."""
    rows, cols = x.shape
    assert cols % block == 0, (cols, block)
    shaped = x.reshape(rows, cols // block, block)
    widest = np.abs(shaped).max(axis=2)
    scale = np.where(widest > 0, widest / grid_max, 1.0).astype(np.float32)
    if scale_round == "f16":
        scale = fp16_cover(scale, widest)
    quotient = shaped / scale[:, :, None]
    if grid == "int8":
        code = np.clip(np.rint(quotient), -127.0, 127.0).astype(np.float32)
    else:
        code = nvfp4_grid(quotient)
    restored = code * scale[:, :, None]
    if mirror_bf16:
        restored = to_bf16(restored)
    return restored.reshape(rows, cols)


def row_scaled(x):
    widest = np.abs(x).max(axis=1)
    scale = np.where(widest > 0, widest / 127.0, 1.0).astype(np.float32)
    code = np.clip(np.rint(x / scale[:, None]), -127.0, 127.0)
    return code * scale[:, None]


def e4m3_round(a):
    """Round a non-negative magnitude array to the E4M3 grid (3 mantissa bits)."""
    normal = a >= 2.0**-6
    exponent = np.floor(np.log2(np.maximum(a, 2.0**-6)))
    step = np.exp2(exponent - 3.0)
    normal_out = np.rint(a / step) * step
    subnormal_out = np.rint(a / 2.0**-9) * 2.0**-9
    return np.clip(np.where(normal, normal_out, subnormal_out), 0.0, 448.0)


def e4m3_row_scaled(x):
    widest = np.abs(x).max(axis=1)
    scale = np.where(widest > 0, widest / 448.0, 1.0).astype(np.float32)
    return np.sign(x) * e4m3_round(np.abs(x) / scale[:, None]) * scale[:, None]


FORMATS = {
    "q8_32_f32": lambda x: block_scaled(x, 32, "f32"),
    "q8_16_f32": lambda x: block_scaled(x, 16, "f32"),
    "q8_8_f32": lambda x: block_scaled(x, 8, "f32"),
    "q8_4_f32": lambda x: block_scaled(x, 4, "f32"),
    "q8_row_f32": row_scaled,
    "e4m3_row": e4m3_row_scaled,
    "hc8_32_f16": lambda x: block_scaled(x, 32, "f16"),
    "hc8_bf16_mirror": lambda x: block_scaled(x, 32, "f16", mirror_bf16=True),
    "q8_16_f16": lambda x: block_scaled(x, 16, "f16"),
    "q8_8_f16": lambda x: block_scaled(x, 8, "f16"),
    "nvfp4_16": lambda x: block_scaled(x, 16, "f16", grid_max=6.0, grid="e2m1"),
    "nvfp4_8": lambda x: block_scaled(x, 8, "f16", grid_max=6.0, grid="e2m1"),
}


def dense_specs(shards, layers):
    """(class, layer, tensor, rows) for the dense whitelist's classes on `layers`."""
    specs = []
    for layer in layers:
        prefix = f"model.language_model.layers.{layer}"
        for cls, part in (
            ("gdn_qkv", "linear_attn.in_proj_qkv"),
            ("gdn_z", "linear_attn.in_proj_z"),
            ("gdn_out", "linear_attn.out_proj"),
            ("attention_q", "self_attn.q_proj"),
            ("attention_k", "self_attn.k_proj"),
            ("attention_v", "self_attn.v_proj"),
            ("attention_o", "self_attn.o_proj"),
            ("shared_gate", "mlp.shared_expert.gate_proj"),
            ("shared_up", "mlp.shared_expert.up_proj"),
            ("shared_down", "mlp.shared_expert.down_proj"),
        ):
            name = f"{prefix}.{part}.weight"
            if shards.has(name):
                specs.append((cls, layer, name, None))
    specs.append(("lm_head", None, "lm_head.weight", (0, 65_536)))
    return specs


def hyper_specs(layers):
    specs = []
    for layer in layers:
        for block in ("attn_hyper_connection", "mlp_hyper_connection"):
            for matrix in ("input_mix_weight_down", "input_mix_weight_up"):
                name = f"model.language_model.layers.{layer}.{block}.{matrix}.weight"
                kind = "down" if matrix.endswith("down") else "up"
                specs.append((f"{block.split('_')[0]}_{kind}", layer, name, None))
    return specs


def measure(shards, specs, scale=1.0):
    """Sum the error energy of every format, per class and in total.

    `scale` is the fraction of the layer set a spec list represents: the sample is
    `len(layers)` of 48, and a class that exists on every layer is scaled up
    linearly, a class that exists on a quarter of the layers likewise - both are
    the same ratio because the sample is spread over the layer kinds.
    """
    total = {"signal": 0.0, "elements": 0, "energy": {name: 0.0 for name in FORMATS}}
    classes = {}
    for cls, layer, name, rows in specs:
        x = shards.read_bf16(name, rows)
        entry = classes.setdefault(
            cls, {"signal": 0.0, "elements": 0, "energy": {name: 0.0 for name in FORMATS}}
        )
        # A row slice of a big tensor stands for the whole tensor: its energy and
        # its element count both scale by the same ratio, so the format's
        # *relative* error is the tensor's own distribution sampled.
        if rows is not None:
            # A row slice stands for one whole tensor (the head is not per-layer).
            whole = shards.shape(name)[0]
            multiplicity = whole / (rows[1] - rows[0])
        else:
            multiplicity = scale
        energy = float((x.astype(np.float64) ** 2).sum()) * multiplicity
        for holder in (total, entry):
            holder["signal"] += energy
            holder["elements"] += x.size * multiplicity
        for fmt, fn in FORMATS.items():
            err = fn(x) - x
            e = float((err.astype(np.float64) ** 2).sum()) * multiplicity
            total["energy"][fmt] += e
            entry["energy"][fmt] += e
    return total, classes


def main():
    shards = Shards(ROOT)
    # 24 of 48 layers: 18 GDN + 6 indexed, the kinds in the true 3:1 ratio.
    layers = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 21, 24, 31, 36, 47]
    scale = 48.0 / len(layers)
    out = {}
    for label, specs in (
        ("hyper", hyper_specs(layers)),
        ("dense", dense_specs(shards, layers)),
    ):
        print(f"== {label}: {len(specs)} tensors, x{scale:.2f} to the 48-layer model", flush=True)
        total, classes = measure(shards, specs, scale)
        out[label] = {"total": total, "classes": classes, "layers": layers, "scale": scale}
        print(f"   {total['elements']/1e6:.1f} M params modelled, signal {total['signal']:.4e}")
        for fmt in FORMATS:
            rel = (total["energy"][fmt] / total["signal"]) ** 0.5
            print(f"   {fmt:18s} rel_rms {rel:.6f}  energy {total['energy'][fmt]:.4e}", flush=True)
        for cls, entry in sorted(classes.items()):
            rel = (entry["energy"]["q8_32_f32"] / entry["signal"]) ** 0.5
            share = entry["energy"]["q8_32_f32"] / total["energy"]["q8_32_f32"] * 100.0
            print(
                f"     {cls:14s} {entry['elements']/1e6:7.1f} M sampled  q8_32 rel_rms {rel:.6f}  "
                f"share of q8_32 energy {share:5.1f} %",
                flush=True,
            )
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "/tmp/w12-weight-error.json", "w"), indent=1)


if __name__ == "__main__":
    main()
