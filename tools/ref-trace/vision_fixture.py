#!/usr/bin/env python3
"""Vision fixture image + the numpy preprocess reference (P4, W20-VISION).

Runs on the *system* python3 (numpy + pillow only; no torch, no torchvision),
because its output is the input of `vision_tower_reference.py`, which needs
torch+transformers and runs on the ref-trace venv.

It writes three artifacts:

* `host/tests/fixtures/vision/fixture.png` — a deterministic 256x256 RGB image
  (gradient + colour blocks + a diagonal), committed so the Rust test decodes
  the same bytes;
* `host/tests/fixtures/vision/pixel_values.bin` — the reference processor's
  patch matrix, raw little-endian f32 `[n, 1536]`, produced by the numpy
  implementation below (the transcription of
  `Qwen2VLImageProcessorFast`: smart_resize -> antialias bicubic (Keys a=-0.5)
  -> (x/255 - 0.5)/0.5 -> patchify 16x16, temporal 2, merge-block order);
* `host/tests/fixtures/vision/grid.json` — `{"grid_thw": [1, gh, gw], ...}`.

256x256 is the smallest image the checkpoint's own preprocessor config does not
resize: `shortest_edge` is 65,536 px = 256^2, so smart_resize leaves it at
256x256 (grid 16x16 = 256 patches, 64 merged tokens). The resize path itself is
covered by `smart_resize` unit tests and by a small resize golden from this same
taps code.

Usage:  python3 tools/ref-trace/vision_fixture.py
"""

from __future__ import annotations

import json
import math
import pathlib

import numpy as np
from PIL import Image

PATCH = 16
TEMPORAL = 2
MERGE = 2
FACTOR = PATCH * MERGE
MIN_PIXELS = 65536  # preprocessor_config.json size.shortest_edge
MAX_PIXELS = 16777216  # preprocessor_config.json size.longest_edge
MEAN = 0.5
STD = 0.5

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "host" / "tests" / "fixtures" / "vision"


def make_image() -> np.ndarray:
    """A deterministic 256x256 RGB image, uint8: a gradient, a few blocks, a
    diagonal band. Deterministic from the loop alone - no RNG seed to drift."""
    h = w = 256
    img = np.zeros((h, w, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    img[..., 0] = (xx * 255 // (w - 1)).astype(np.uint8)
    img[..., 1] = (yy * 255 // (h - 1)).astype(np.uint8)
    img[..., 2] = ((xx + yy) * 255 // (w + h - 2)).astype(np.uint8)
    # three saturated blocks and a dark corner
    img[16:80, 32:112] = (200, 40, 40)
    img[96:160, 128:224] = (30, 180, 70)
    img[176:240, 48:144] = (40, 60, 220)
    img[176:240, 160:240] = (250, 250, 250)
    band = np.abs(xx - yy) < 4
    img[band] = (0, 0, 0)
    return img


def round_half_even(x: float) -> int:
    """Python `round()`: nearest integer, ties to even."""
    return int(round(x))


def smart_resize(height: int, width: int, factor: int = FACTOR, min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS):
    """`qwen2_vl.image_processing_qwen2_vl.smart_resize`, transcribed."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError("absolute aspect ratio must be smaller than 200")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def _cubic(x: np.ndarray) -> np.ndarray:
    """Keys bicubic, a = -0.5 (what torchvision / PIL use)."""
    a = -0.5
    ax = np.abs(x)
    near = ((a + 2.0) * ax - (a + 3.0)) * ax * ax + 1.0
    far = (((ax - 5.0) * ax + 8.0) * ax - 4.0) * a
    return np.where(ax < 1.0, near, np.where(ax < 2.0, far, 0.0)).astype(np.float32)


def axis_taps(src_len: int, dst_len: int):
    """Separable antialias bicubic taps: list of (start, weight vector)."""
    scale = src_len / dst_len
    fscale = max(1.0, scale)
    support = 2.0 * fscale
    out = []
    for o in range(dst_len):
        center = (o + 0.5) * scale
        lo = int(center - support + 0.5)
        hi = int(center + support + 0.5)
        lo = max(lo, 0)
        hi = min(hi, src_len)
        xs = np.arange(lo, hi, dtype=np.float64)
        w = _cubic((xs - center + 0.5) / fscale)
        total = float(w.sum())
        if total != 0.0:
            w = w / total
        out.append((lo, w.astype(np.float32)))
    return out


def resize_bicubic_aa(rgb: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """torchvision `tvF.resize(..., BICUBIC, antialias=True)` on a uint8 RGB
    image: both axes in float32, then clamp + round to uint8 once."""
    src_h, src_w, _ = rgb.shape
    img = rgb.astype(np.float32)
    if out_w != src_w:
        taps = axis_taps(src_w, out_w)
        tmp = np.zeros((src_h, out_w, 3), dtype=np.float32)
        for x, (lo, w) in enumerate(taps):
            tmp[:, x, :] = np.tensordot(img[:, lo : lo + len(w), :], w, axes=([1], [0]))
        img = tmp
    if out_h != src_h:
        taps = axis_taps(src_h, out_h)
        out = np.zeros((out_h, img.shape[1], 3), dtype=np.float32)
        for y, (lo, w) in enumerate(taps):
            out[y, :, :] = np.tensordot(img[lo : lo + len(w), :, :], w, axes=([0], [0]))
        img = out
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def patchify(resized: np.ndarray) -> np.ndarray:
    """`Qwen2VLImageProcessor.patchify` for one image, plus the normalisation
    that precedes it: (x/255 - mean)/std, then row = (C, T, P, P) per patch,
    rows in spatial-merge block order (block_row, block_col, in_row, in_col);
    T = temporal_patch_size duplicates the single frame."""
    h, w, _ = resized.shape
    grid_h, grid_w = h // PATCH, w // PATCH
    x = (resized.astype(np.float32) / 255.0 - np.float32(MEAN)) / np.float32(STD)
    # [gh/merge, merge, P, gw/merge, merge, P]
    grid = x.reshape(grid_h // MERGE, MERGE, PATCH, grid_w // MERGE, MERGE, PATCH, 3)
    # -> [gh/merge, gw/merge, merge_h, merge_w, C, P, P]
    grid = grid.transpose(0, 3, 1, 4, 6, 2, 5)
    # temporal duplicate: [.., C, T, P, P]
    grid = np.repeat(grid[:, :, :, :, :, None, :, :], TEMPORAL, axis=5)
    return np.ascontiguousarray(grid.reshape(grid_h * grid_w, 3 * TEMPORAL * PATCH * PATCH)).astype(np.float32)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rgb = make_image()
    Image.fromarray(rgb, mode="RGB").save(OUT / "fixture.png")

    # The reference reads the committed PNG back, so the file is the artifact.
    decoded = np.asarray(Image.open(OUT / "fixture.png").convert("RGB"), dtype=np.uint8)
    assert decoded.shape == rgb.shape
    h, w, _ = decoded.shape
    out_h, out_w = smart_resize(h, w)
    resized = resize_bicubic_aa(decoded, out_h, out_w)
    patches = patchify(resized)
    grid = [1, out_h // PATCH, out_w // PATCH]
    assert patches.shape == (grid[1] * grid[2], 3 * TEMPORAL * PATCH * PATCH), patches.shape

    patches.tofile(OUT / "pixel_values.bin")
    (OUT / "grid.json").write_text(
        json.dumps(
            {
                "source_wh": [w, h],
                "resized_wh": [out_w, out_h],
                "grid_thw": grid,
                "patch_dim": int(patches.shape[1]),
                "min_pixels": MIN_PIXELS,
                "max_pixels": MAX_PIXELS,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"fixture: {w}x{h} -> resized {out_w}x{out_h}, grid {grid}, patches {patches.shape}")


if __name__ == "__main__":
    main()
