#!/usr/bin/env python3
"""Vision tower reference (P4, W20-VISION): run HF's `Qwen3VLVisionModel` in
float32 on the checkpoint's own `model.visual.*` weights and the patch matrix
that `vision_fixture.py` produced.

Runs on the ref-trace venv (torch + transformers, CPU only): the same
environment `run.sh` bootstraps. `vision_fixture.py` runs on the system
python3 (numpy + pillow) and writes its inputs.

What is committed (`host/tests/fixtures/vision/reference.safetensors`):

* `embeddings`    f32 `[n/4, 2560]` - the tower's merged, projected output (the
  Rust tower must reproduce it); the patch matrix it consumed is the sibling
  `pixel_values.bin` from `vision_fixture.py`;
* six stage watermarks (`sum`, `sumsq`, and 32 sampled values each) at
  `patch_embed`, `after_pos`, `layer_0_out`, `layer_13_out`, `last_block_out`
  and `merger_norm`, so a failure localises to a stage without committing 5 MB
  of intermediates.

The oracle is the **f32** model (`model.float()`): the checkpoint's tensors are
BF16 and widening them is the exact f32 oracle the same discipline uses on the
text path. `reference.json` records the tolerance the Rust test gates on.

Usage:  tools/ref-trace/.venv/bin/python tools/ref-trace/vision_tower_reference.py [model_dir]
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import torch
from safetensors.torch import safe_open, save_file
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
FIXTURES = ROOT / "host" / "tests" / "fixtures" / "vision"
DEFAULT_MODEL = pathlib.Path("/home/gary/models/qwen38-flash-next-nvfp4")

CONFIG_FIELDS = (
    "depth",
    "hidden_size",
    "hidden_act",
    "intermediate_size",
    "num_heads",
    "in_channels",
    "patch_size",
    "spatial_merge_size",
    "temporal_patch_size",
    "out_hidden_size",
    "num_position_embeddings",
    "deepstack_visual_indexes",
    "initializer_range",
)


def load_visual_state(model_dir: pathlib.Path) -> dict[str, torch.Tensor]:
    """Every `model.visual.*` tensor, stripped of its prefix, from the shard the
    index names for them."""
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for name, shard in weight_map.items():
        if name.startswith("model.visual."):
            by_shard.setdefault(shard, []).append(name)
    if not by_shard:
        raise SystemExit("the checkpoint index names no model.visual.* tensors")
    state: dict[str, torch.Tensor] = {}
    for shard, names in sorted(by_shard.items()):
        with safe_open(model_dir / shard, framework="pt", device="cpu") as handle:
            for name in sorted(names):
                state[name[len("model.visual.") :]] = handle.get_tensor(name)
    return state


def watermark(name: str, tensor: torch.Tensor, out: dict[str, torch.Tensor]) -> None:
    t = tensor.reshape(-1, tensor.shape[-1]).float()
    rows = t.shape[0]
    sum_ = t.double().sum().item()
    sumsq = (t.double() ** 2).sum().item()
    sample = torch.cat([t[0, :16], t[rows - 1, :16]]).contiguous()
    out[f"tap.{name}.scalars"] = torch.tensor([sum_, sumsq], dtype=torch.float32)
    out[f"tap.{name}.sample"] = sample


def main() -> None:
    model_dir = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_MODEL
    config_json = json.loads((model_dir / "config.json").read_text())
    vc = config_json["vision_config"]
    vision_config = Qwen3VLVisionConfig(**{k: vc[k] for k in CONFIG_FIELDS if k in vc})

    grid = json.loads((FIXTURES / "grid.json").read_text())
    gthw = grid["grid_thw"]
    patch_dim = grid["patch_dim"]
    patches = np.fromfile(FIXTURES / "pixel_values.bin", dtype=np.float32)
    n = int(gthw[0] * gthw[1] * gthw[2])
    patches = patches.reshape(n, patch_dim)

    model = Qwen3VLVisionModel(vision_config)
    model.eval()
    model.float()
    state = load_visual_state(model_dir)
    expected = set(model.state_dict().keys())
    got = set(state.keys())
    if expected != got:
        raise SystemExit(
            f"state dict mismatch: missing {sorted(expected - got)[:5]} "
            f"unexpected {sorted(got - expected)[:5]}"
        )
    # Widen BF16 -> f32 exactly as the checkpoint stores it.
    model.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)

    taps: dict[str, torch.Tensor] = {}
    captured: dict[str, torch.Tensor] = {}

    def grab(key: str):
        def hook(_module, _inputs, output):
            captured[key] = output.reshape(-1, output.shape[-1]).detach()

        return hook

    def grab_input(key: str):
        def hook(_module, inputs):
            captured[key] = inputs[0].reshape(-1, inputs[0].shape[-1]).detach()

        return hook

    model.patch_embed.register_forward_hook(grab("patch_embed"))
    model.blocks[0].register_forward_pre_hook(grab_input("after_pos"))
    model.blocks[0].register_forward_hook(grab("layer_0_out"))
    model.blocks[13].register_forward_hook(grab("layer_13_out"))
    model.blocks[-1].register_forward_hook(grab("last_block_out"))
    model.merger.norm.register_forward_hook(grab("merger_norm"))

    with torch.no_grad():
        out = model(hidden_states=torch.from_numpy(patches), grid_thw=torch.tensor([gthw], dtype=torch.long))
    embeddings = out.pooler_output.float().contiguous()

    result: dict[str, torch.Tensor] = {"embeddings": embeddings}
    for key in ("patch_embed", "after_pos", "layer_0_out", "layer_13_out", "last_block_out", "merger_norm"):
        watermark(key, captured[key], result)
        result[f"tap.{key}.shape"] = torch.tensor(list(captured[key].shape), dtype=torch.int64)

    FIXTURES.mkdir(parents=True, exist_ok=True)
    save_file(result, str(FIXTURES / "reference.safetensors"))
    meta = {
        "grid_thw": gthw,
        "patches": n,
        "tokens": int(embeddings.shape[0]),
        "hidden": int(embeddings.shape[1]),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "oracle": "Qwen3VLVisionModel in float32 on the checkpoint's model.visual.* weights",
        "embeddings_abs_max": float(embeddings.abs().max()),
        "embeddings_rms": float((embeddings.double() ** 2).mean().sqrt()),
    }
    (FIXTURES / "reference.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
