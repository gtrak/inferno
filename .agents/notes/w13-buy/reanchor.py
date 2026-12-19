#!/usr/bin/env python3
"""W13-BUY: re-anchor the weight-error model from the four T=66 gates by
measuring, on the real checkpoint weights, the error energies the engine's own
quantisers actually produce.

Dense (Q8_0 int8 + one scale per block):
  engine_q8_32_f32   the shipped default: codes rounded against the f32 scale
  engine_q8_32_f16   the W11-Q8S arm: SAME codes, scale narrowed to f16 RN
  q8_{16,8,4}_{f32,f16}   finer blocks with f32 / f16 scales
  q8_{16,8,4}_f16q   codes rounded against the stored f16 scale (hc8's rule)

Hyper (hc8: int8 + fp16 cover-rounded scale per block):
  hc8_{32,16,8,4}_f16      the W11-HC8 rule at each block width
  hc8_*_mirror             the T=66 operand: dequantised value rounded to bf16
  hc8_32_clip[a]           MSE-optimal global clipping factor a (same bytes)
  hc8_32_affine            per-block (scale f16, offset f16) = 1.125 B/param
  hc8_32_oracle_clip       per-block oracle alpha (upper bound, not storable
                           without side info)

All units are sum of squared weight errors over the sample, scaled to the
model the checkpoint actually carries (dense: 48 layers; hyper: 48 layers).
"""
import json
import mmap
import os
import struct
import sys

import numpy as np

ROOT = os.path.expanduser("~/models/qwen38-flash-next-nvfp4")
MB = 1e6
LAYERS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 21, 24, 31, 36, 47]
DENSE_CLASSES = {
    "linear_attn.in_proj_qkv.weight": "gdn_qkv",
    "linear_attn.in_proj_z.weight": "gdn_z",
    "linear_attn.out_proj.weight": "gdn_out",
    "self_attn.q_proj.weight": "attention_q",
    "self_attn.k_proj.weight": "attention_k",
    "self_attn.v_proj.weight": "attention_v",
    "self_attn.o_proj.weight": "attention_o",
    "mlp.shared_expert.gate_proj.weight": "shared_gate",
    "mlp.shared_expert.up_proj.weight": "shared_up",
    "mlp.shared_expert.down_proj.weight": "shared_down",
}


class Shards:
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
    words = x.astype(np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((words >> np.uint32(16)) & np.uint32(1))
    return ((words + rounding) & np.uint32(0xFFFF0000)).view(np.float32)


def round_away(q):
    return np.sign(q) * np.floor(np.abs(q) + 0.5)


def cover_f16(scale, widest):
    """fp16 scale rounded to cover the block: nearest, then stepped up while
    127 * scale < widest. Vectorised over the last axis."""
    bits = scale.astype(np.float16)
    fine = bits.astype(np.float32) * 127.0 >= widest
    steps = 0
    while not fine.all() and steps < 12:
        stepped = np.nextafter(bits, np.float16(np.inf))
        stepped = np.where(np.isinf(stepped.astype(np.float32)), np.float16(65504.0), stepped)
        bits = np.where(fine, bits, stepped)
        fine = bits.astype(np.float32) * 127.0 >= widest
        steps += 1
    return bits.astype(np.float32)


def blocks(x, b):
    rows, cols = x.shape
    assert cols % b == 0
    return x.reshape(rows, cols // b, b)


def energy(err):
    return float(np.einsum("ij,ij->", err.astype(np.float64), err.astype(np.float64)))


def dense_q8(x, block, scale_kind, quant_against_stored=False):
    """The engine's dense Q8 quantiser at `block`.

    scale_kind: 'f32' or 'f16' (f16 = narrow the f32 scale to f16 RN, like
    dense_int8.narrowScales). quant_against_stored: hc8's rule (round the code
    against the stored f16 scale); otherwise the code is rounded against the
    f32 scale and only then the scale is narrowed (the engine's Q8S arm).
    """
    shaped = blocks(x, block)
    widest = np.abs(shaped).max(axis=2)
    scale = np.where(widest > 0, widest / np.float32(127.0), np.float32(1.0)).astype(np.float32)
    if scale_kind == "f16":
        stored = scale.astype(np.float16).astype(np.float32)
    else:
        stored = scale
    qscale = stored if quant_against_stored else scale
    inverse = np.float32(1.0) / qscale
    quotient = shaped * inverse[:, :, None]
    code = np.clip(round_away(quotient), -127.0, 127.0)
    recon = (code * stored[:, :, None]).reshape(x.shape)
    return recon


def hyper_hc8(x, block, clip=1.0, affine=False, oracle_clip=False):
    """The hyper_hc8 quantiser at `block`: one fp16 scale per block, cover-rounded
    (nearest then stepped up until 127*scale >= widest), codes rounded ties-away
    against the stored f16 scale. `clip` < 1 chooses a smaller scale (MSE-optimal
    clipping); `affine` adds a per-block fp16 offset over [lo, hi]."""
    rows, cols = x.shape
    shaped = blocks(x, block)
    if affine:
        hi = shaped.max(axis=2)
        lo = shaped.min(axis=2)
        span = hi - lo
        scale_f32 = np.where(span > 0, span / np.float32(254.0), np.float32(1.0))
        scale = scale_f32.astype(np.float16).astype(np.float32)
        offset = ((hi + lo) / np.float32(2.0)).astype(np.float16).astype(np.float32)
        inverse = np.float32(1.0) / scale
        quotient = (shaped - offset[:, :, None]) * inverse[:, :, None]
        code = np.clip(round_away(quotient), -127.0, 127.0)
        recon = (code * scale[:, :, None] + offset[:, :, None]).reshape(x.shape)
        return recon
    widest = np.abs(shaped).max(axis=2)
    if oracle_clip:
        # Per-block oracle alpha over a fixed grid (upper bound, needs side info).
        grid = np.array([1.0, 0.995, 0.99, 0.985, 0.98, 0.975, 0.97, 0.96, 0.95, 0.94, 0.92, 0.90], dtype=np.float32)
        best_e = np.full(widest.shape, np.inf, dtype=np.float32)
        best_r = np.zeros(shaped.shape, dtype=np.float32)
        for a in grid:
            scale = (widest / np.float32(127.0) * a).astype(np.float16).astype(np.float32)
            contained = np.where(scale > 0, scale, np.float32(1.0))
            inverse = np.float32(1.0) / contained
            code = np.clip(round_away(shaped * inverse[:, :, None]), -127.0, 127.0)
            recon = code * contained[:, :, None]
            e = ((recon - shaped) ** 2).sum(axis=2)
            better = e < best_e
            best_e = np.where(better, e, best_e)
            best_r = np.where(better[:, :, None], recon, best_r)
        return best_r.reshape(x.shape)
    raw = widest / np.float32(127.0) * np.float32(clip)
    if clip >= 1.0:
        scale = cover_f16(raw, widest)
    else:
        scale = raw.astype(np.float16).astype(np.float32)
        scale = np.where(scale > 0, scale, np.float16(np.float32(1.0)).astype(np.float32))
    inverse = np.float32(1.0) / scale
    quotient = shaped * inverse[:, :, None]
    code = np.clip(round_away(quotient), -127.0, 127.0)
    return (code * scale[:, :, None]).reshape(x.shape)


def dense_specs(shards):
    specs = []
    for layer in LAYERS:
        prefix = f"model.language_model.layers.{layer}"
        for part, cls in DENSE_CLASSES.items():
            name = f"{prefix}.{part}"
            if name in shards.map:
                specs.append((cls, layer, name, None))
    specs.append(("lm_head", None, "lm_head.weight", (0, 8_192)))
    return specs


def hyper_specs(shards):
    specs = []
    names = [
        ("attn_hyper_connection", "input_mix_weight_down", "attn_down"),
        ("attn_hyper_connection", "input_mix_weight_up", "attn_up"),
        ("mlp_hyper_connection", "input_mix_weight_down", "mlp_down"),
        ("mlp_hyper_connection", "input_mix_weight_up", "mlp_up"),
    ]
    for layer in LAYERS:
        for block, matrix, kind in names:
            name = f"model.language_model.layers.{layer}.{block}.{matrix}.weight"
            if name in shards.map:
                specs.append((kind, layer, name, None))
    for kind in ("down", "up"):
        name = f"model.language_model.hyper_connection_mixer.input_mix_weight_{kind}.weight"
        if name in shards.map:
            specs.append((f"mixer_{kind}", None, name, None))
    return specs


def measure_dense(shards, out):
    specs = dense_specs(shards)
    scale = 48.0 / len(LAYERS)
    fmts = {}
    classes = {}

    def add(holder, fmt, e):
        holder.setdefault(fmt, 0.0)
        holder[fmt] += e

    for cls, layer, name, rows in specs:
        x = shards.read_bf16(name, rows)
        if rows is not None:
            mult = shards.shape(name)[0] / (rows[1] - rows[0])
        else:
            mult = scale
        energy_sig = float((x.astype(np.float64) ** 2).sum()) * mult
        entry = classes.setdefault(cls, {"signal": 0.0, "elements": 0, "energy": {}})
        entry["signal"] += energy_sig
        entry["elements"] += x.size * mult
        out["dense_total"]["signal"] += energy_sig
        out["dense_total"]["elements"] += x.size * mult

        recon_default = dense_q8(x, 32, "f32")
        recon_q8s = dense_q8(x, 32, "f16")
        # codes from the engine procedure for both; separate the scale-only term
        e_def = energy(x - recon_default)
        e_q8s = energy(x - recon_q8s)
        # the scale error in isolation (same codes, f16 vs f32 scale)
        shaped = blocks(x, 32)
        widest = np.abs(shaped).max(axis=2)
        s32 = np.where(widest > 0, widest / np.float32(127.0), np.float32(1.0)).astype(np.float32)
        code = np.clip(round_away(shaped * (np.float32(1.0) / s32)[:, :, None]), -127.0, 127.0)
        s16 = s32.astype(np.float16).astype(np.float32)
        dw = (code * (s16 - s32)[:, :, None]).ravel()
        e_scale_only = float((dw.astype(np.float64) ** 2).sum())
        # the engine's f16 arm also has the codes from the same f32 scale
        d = {
            "q8_32_f32": e_def,
            "q8_32_f16": e_q8s,
            "q8_32_scale_only": e_scale_only,
            "q8_16_f32": energy(x - dense_q8(x, 16, "f32")),
            "q8_16_f16": energy(x - dense_q8(x, 16, "f16")),
            "q8_8_f32": energy(x - dense_q8(x, 8, "f32")),
            "q8_8_f16": energy(x - dense_q8(x, 8, "f16")),
            "q8_4_f16": energy(x - dense_q8(x, 4, "f16")),
        }
        for fmt, e in d.items():
            add(entry["energy"], fmt, e * mult)
            add(out["dense_total"]["energy"], fmt, e * mult)
        print(f"dense {cls:12s} {name.split('layers.')[-1]:45s} e32f32 {e_def:9.3f} "
              f"scale_only {e_scale_only:8.4f} e16f16 {d['q8_16_f16']:8.3f}", flush=True)
    out["dense_classes"] = classes


def measure_hyper(shards, out):
    specs = hyper_specs(shards)
    scale = 48.0 / len(LAYERS)
    classes = {}
    for cls, layer, name, rows in specs:
        x = shards.read_bf16(name, rows)
        mult = scale if layer is not None else 1.0
        entry = classes.setdefault(cls, {"signal": 0.0, "elements": 0, "energy": {}})
        entry["signal"] += float((x.astype(np.float64) ** 2).sum()) * mult
        entry["elements"] += x.size * mult
        out["hyper_total"]["signal"] += float((x.astype(np.float64) ** 2).sum()) * mult
        out["hyper_total"]["elements"] += x.size * mult
        d = {}
        for b in (32, 16, 8, 4):
            r = hyper_hc8(x, b)
            e = energy(x - r)
            d[f"hc8_{b}_f16"] = e
            d[f"hc8_{b}_mirror"] = energy(x - to_bf16(r))
        r = hyper_hc8(x, 32)
        m = to_bf16(r)
        d["hc8_32_mirror_only"] = energy(m - r)
        # quantiser improvements at the same 32-block byte count
        for a in (0.995, 0.99, 0.985, 0.98, 0.975, 0.97, 0.96, 0.95, 0.94, 0.92, 0.90):
            d[f"clip_{a:.3f}"] = energy(x - hyper_hc8(x, 32, clip=a))
        d["oracle_clip_per_block"] = energy(x - hyper_hc8(x, 32, oracle_clip=True))
        d["affine_32"] = energy(x - hyper_hc8(x, 32, affine=True))
        for fmt, e in d.items():
            entry["energy"].setdefault(fmt, 0.0)
            entry["energy"][fmt] += e * mult
            out["hyper_total"]["energy"].setdefault(fmt, 0.0)
            out["hyper_total"]["energy"][fmt] += e * mult
        print(f"hyper {cls:11s} {name.split('layers.')[-1]:45s} hc8_32 {d['hc8_32_f16']:8.3f} "
              f"mirror {d['hc8_32_mirror']:8.3f} hc8_16 {d['hc8_16_f16']:8.3f} "
              f"hc8_8 {d['hc8_8_f16']:8.3f} hc8_4 {d['hc8_4_f16']:8.3f} "
              f"clip.97 {d['clip_0.970']:8.3f} affine {d['affine_32']:8.3f}", flush=True)
    out["hyper_classes"] = classes


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"
    outpath = sys.argv[2] if len(sys.argv) > 2 else "reanchor.json"
    if os.path.exists(outpath):
        out = json.load(open(outpath))
    else:
        out = {
            "dense_total": {"signal": 0.0, "elements": 0},
            "hyper_total": {"signal": 0.0, "elements": 0},
        }
        out["dense_total"]["energy"] = {}
        out["hyper_total"]["energy"] = {}
    shards = Shards(ROOT)
    if mode in ("both", "dense"):
        measure_dense(shards, out)
    if mode in ("both", "hyper"):
        measure_hyper(shards, out)
    json.dump(out, open(outpath, "w"), indent=1)
    print(f"wrote {outpath}")


if __name__ == "__main__":
    main()
