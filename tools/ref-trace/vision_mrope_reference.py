#!/usr/bin/env python3
"""mRoPE positions for image tokens: the HF reference (P4, W20-VISION).

Runs on the ref-trace venv (torch + transformers). Calls the installed
`Qwen3VLModel.get_rope_index` (transformers 5.24: `mm_token_type_ids` + 
`image_grid_thw`) on a synthetic expanded prompt with two images, and writes
the expected `(3, n)` positions to
`host/tests/fixtures/vision/mrope_golden.json`.

The prompt shape is the chat template's: each image appears as
`<|vision_start|><|image_pad|><|vision_end|>` and the processor expands the
single `<|image_pad|>` to `(grid_h/merge) * (grid_w/merge)` copies of the same
id (vLLM's `get_image_replacement_qwen3vl`). Newer transformers exposes the
same segment arithmetic as
`Qwen3VLForConditionalGeneration._get_mrope_input_positions`.

Usage:  tools/ref-trace/.venv/bin/python tools/ref-trace/vision_mrope_reference.py
"""

from __future__ import annotations

import json
import pathlib
import types
from types import SimpleNamespace

import torch
import transformers
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "host" / "tests" / "fixtures" / "vision" / "mrope_golden.json"

IMAGE_TOKEN = 248056
VISION_START = 248053
VISION_END = 248054
VIDEO_TOKEN = 248057
MERGE = 2

# Two images with different, non-square patch grids (t, h_patches, w_patches):
# 4x6 -> 2x3 merged tokens, and 8x4 -> 4x2 merged tokens.
GRIDS = [[1, 4, 6], [1, 8, 4]]


class FakeModel:
    """Just enough of `Qwen3VLModel` to run `get_rope_index`: its config and
    `get_vision_position_ids` (which reads no instance state)."""

    def __init__(self) -> None:
        self.config = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=MERGE))

    def get_vision_position_ids(self, *args, **kwargs):
        return Qwen3VLModel.get_vision_position_ids(None, *args, **kwargs)

    get_rope_index = types.MethodType(Qwen3VLModel.get_rope_index, lambda self: None)


def main() -> None:
    # Prompt: text, image, text, image, text - with each image_pad already
    # expanded to its merged token count, and mm_token_type_ids (0 text,
    # 1 image) marking the image rows.
    tokens: list[int] = [10, 11, 12]
    token_types: list[int] = [0, 0, 0]
    offsets: list[int] = []
    for t, h, w in GRIDS:
        count = t * (h // MERGE) * (w // MERGE)
        tokens += [VISION_START]
        token_types += [0]
        offsets.append(len(tokens))
        tokens += [IMAGE_TOKEN] * count
        token_types += [1] * count
        tokens += [VISION_END]
        token_types += [0]
    tokens += [20, 21, 22, 23]
    token_types += [0, 0, 0, 0]

    model = FakeModel()
    position_ids, deltas = Qwen3VLModel.get_rope_index(
        model,
        input_ids=torch.tensor([tokens], dtype=torch.long),
        mm_token_type_ids=torch.tensor([token_types], dtype=torch.int),
        image_grid_thw=torch.tensor(GRIDS, dtype=torch.long),
    )
    positions = position_ids[:, 0].tolist()  # (3, n)
    assert len(positions) == 3 and all(len(row) == len(tokens) for row in positions)

    document = {
        "note": "expected values from Qwen3VLModel.get_rope_index (transformers)",
        "transformers": transformers.__version__,
        "image_token_id": IMAGE_TOKEN,
        "vision_start_token_id": VISION_START,
        "vision_end_token_id": VISION_END,
        "grids_thw": GRIDS,
        "expanded_tokens": tokens,
        "token_types": token_types,
        "image_token_offsets": offsets,
        "mrope_position_delta": int(deltas[0].item()),
        "positions_thw": positions,
    }
    OUT.write_text(json.dumps(document, indent=2) + "\n")
    print(f"wrote {OUT}: {len(tokens)} rows, delta {deltas[0].item()}")


if __name__ == "__main__":
    main()
