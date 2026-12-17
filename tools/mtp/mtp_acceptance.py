#!/usr/bin/env python3
"""M1 — teacher-forced k=1 acceptance of the checkpoint's MTP draft layer.

There is no HF reference for the MTP module (`modeling_qwen4_exp.py` sets
`_keys_to_ignore_on_load_unexpected = [r"^mtp.*"]`), so this harness *is* the
oracle: it runs the draft in fp32 straight from the checkpoint's own tensors,
with the arithmetic of the published Qwen4Exp MTP implementation
(`vllm/models/qwen4_exp/nvidia/mtp.py`, `.../hyperconnection.py`,
`vllm/kernels/triton/fused_pre_fc_norms.py`, read 2026-12-17):

    e      = gemma_rms(embed_tokens[a_t], pre_fc_norm_embedding)     [2560]
    h_n    = gemma_rms(h_t, pre_fc_norm_hidden)                     [10240]  (one group)
    multi  = fc_hidden(h_n split into hc_count streams)             [10240]  (shared weights)
    hyper  = multi + x_embed on every stream        (unit-weight combine of fc_embedding)
    ... one indexed-attention layer (attn_hc, attention, mlp_hc, MoE) ...
    sample = hyper_connection_mixer.combine_and_mix(...) -> [2560]  for lm_head

`h_t` is the target's **pre-final-mixer multi stream** (the engine's
`state.stream_in`, dumped by `INFERNO_MTP_DUMP`), not the mixed single stream
`lm_head` reads.  At this sequence length (< 2048 keys) the QSA indexer selects
every visible block, so the draft attention is dense causal GQA.

The oracle check `--oracle` re-derives each dumped `next_token` from the dumped
`h_t` with this file's own mixer + lm_head: an exact match on every position
pins the mixer arithmetic, the norms, the head and the dump's semantics before
any acceptance number is quoted.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from dataclasses import dataclass

import numpy as np

HIDDEN = 2560
HC = 4
HYPER = HC * HIDDEN
LOWRANK = 320
EPS = 1e-6
HEADS = 24
KV_HEADS = 2
HEAD_DIM = 256
ROTARY = 64
THETA = 1e7
EXPERTS = 512
TOP_K = 10
MOE_INTER = 640
SHARED_INTER = 640
VOCAB = 248320


# --- dtype decoders ---------------------------------------------------------


def bf16_to_f32(bits: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """bf16 payload as u16 -> f32 (one shift; bf16 is the top half of an f32)."""
    wide = bits.astype(np.uint32) << 16
    return wide.view(np.float32)


def e4m3_table() -> np.ndarray:
    """F8_E4M3 (e4m3fn: bias 7, no inf, 0x7f/0xff NaN) as f32, index = byte."""
    table = np.zeros(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if code & 0x80 else 1.0
        exponent = (code >> 3) & 0x0F
        mantissa = code & 0x07
        if exponent == 15 and mantissa == 7:
            table[code] = np.nan
        elif exponent == 0:
            table[code] = sign * (mantissa / 8.0) * 2.0**-6
        else:
            table[code] = sign * (1.0 + mantissa / 8.0) * 2.0 ** (exponent - 7)
    return table


FP8 = e4m3_table()


# --- safetensors ------------------------------------------------------------


@dataclass
class TensorRef:
    path: str
    offset: int
    dtype: str
    shape: tuple[int, ...]

    @property
    def nbytes(self) -> int:
        return int(np.prod(self.shape)) * dtype_bytes(self.dtype)


def dtype_bytes(dtype: str) -> int:
    return {"BF16": 2, "F8_E4M3": 1, "F32": 4, "I64": 8}[dtype]


class Checkpoint:
    """The `mtp.*` sub-tree plus the shared embed/head, read by name."""

    def __init__(self, directory: str) -> None:
        self.directory = directory
        self.index: dict[str, TensorRef] = {}
        self.files: dict[str, np.memmap] = {}
        weight_map = json.load(open(os.path.join(directory, "model.safetensors.index.json")))[
            "weight_map"
        ]
        self._weight_map = weight_map
        by_file: dict[str, list[str]] = {}
        for name, fname in weight_map.items():
            by_file.setdefault(fname, []).append(name)
        for fname, names in by_file.items():
            path = os.path.join(directory, fname)
            with open(path, "rb") as handle:
                length = struct.unpack("<Q", handle.read(8))[0]
                header = json.loads(handle.read(length))
            base = 8 + length
            for name in names:
                meta = header[name]
                self.index[name] = TensorRef(
                    path=path,
                    offset=base + meta["data_offsets"][0],
                    dtype=meta["dtype"],
                    shape=tuple(meta["shape"]),
                )
        self._mmap: dict[str, np.memmap] = {}
        self._f32: dict[str, np.ndarray] = {}

    def _mapped(self, path: str) -> np.memmap:
        if path not in self._mmap:
            self._mmap[path] = np.memmap(path, dtype=np.uint8, mode="r")
        return self._mmap[path]

    def raw(self, name: str) -> np.ndarray:
        """The tensor's bytes as a (uint8, F8_E4M3) or (uint16, BF16) array."""
        ref = self.index[name]
        flat = self._mapped(ref.path)[ref.offset : ref.offset + ref.nbytes]
        if ref.dtype == "BF16":
            return flat.view(np.uint16).reshape(ref.shape)
        if ref.dtype == "F8_E4M3":
            return flat.reshape(ref.shape)
        if ref.dtype == "F32":
            return flat.view(np.float32).reshape(ref.shape)
        raise ValueError(ref.dtype)

    def f32(self, name: str) -> np.ndarray:
        """The tensor as f32, cached (never call this on embed_tokens or lm_head)."""
        if name not in self._f32:
            ref = self.index[name]
            if ref.dtype == "BF16":
                self._f32[name] = bf16_to_f32(self.raw(name))
            elif ref.dtype == "F8_E4M3":
                self._f32[name] = FP8[self.raw(name)]
            else:
                self._f32[name] = np.array(self.raw(name), dtype=np.float32)
        return self._f32[name]

    def expert(self, index: int, which: str) -> np.ndarray:
        """One MTP routed expert projection, dequantised: 128x128 FP8 blocks."""
        base = f"mtp.layers.0.mlp.experts.{index}.{which}"
        weight = self.raw(base + ".weight")
        scale = bf16_to_f32(self.raw(base + ".weight_scale_inv"))
        rows, cols = weight.shape
        assert rows % 128 == 0 and cols % 128 == 0, (rows, cols)
        block = np.kron(scale, np.ones((128, 128), dtype=np.float32))
        return FP8[weight] * block


# --- arithmetic -------------------------------------------------------------


def gemma_rms(x: np.ndarray, weight: np.ndarray, group: int | None = None) -> np.ndarray:
    """GemmaRMSNorm: `(x / sqrt(mean(x^2)+eps)) * (1 + weight)`, per `group`."""
    size = x.shape[-1]
    chunk = size if group is None else group
    view = x.reshape(-1, chunk)
    scale = 1.0 / np.sqrt((view * view).mean(axis=-1, keepdims=True) + EPS)
    return ((view * scale) * (1.0 + weight.reshape(-1, chunk))).reshape(x.shape)


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max()
    exp = np.exp(shifted)
    return exp / exp.sum()


def rope_tables(position: int) -> tuple[np.ndarray, np.ndarray]:
    """cos/sin for one position: half-width frequencies, duplicated (rope.zig)."""
    index = np.arange(ROTARY // 2, dtype=np.float64)
    inv_freq = 1.0 / (THETA ** (2.0 * index / ROTARY))
    angles = position * inv_freq
    table = np.concatenate([angles, angles])
    return np.cos(table).astype(np.float32), np.sin(table).astype(np.float32)


def rope_apply(head: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Partial rotation: the first `ROTARY` dims rotate, the rest pass through."""
    out = head.copy()
    half = ROTARY // 2
    low = head[:half]
    high = head[half:ROTARY]
    out[:half] = low * cos[:half] - high * sin[:half]
    out[half:ROTARY] = high * cos[half:] + low * sin[half:]
    return out


class HyperBlock:
    def __init__(self, ckpt: Checkpoint, prefix: str, inject: bool) -> None:
        self.norm = ckpt.f32(prefix + ".hc_norm.weight")
        self.down = ckpt.f32(prefix + ".input_mix_weight_down.weight")
        self.up = ckpt.f32(prefix + ".input_mix_weight_up.weight")
        self.inject_w = (
            ckpt.f32(prefix + ".block_inject_weight.weight") if inject else None
        )

    def mix(self, hyper: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Normalise, gate, mean over the streams; the injection weights beside it."""
        normed = gemma_rms(hyper, self.norm, group=HIDDEN)
        lowrank = silu(self.down @ normed / HC)
        gate = sigmoid(self.up @ lowrank).reshape(HC, HIDDEN)
        mixed = (gate * normed.reshape(HC, HIDDEN)).sum(axis=0) / HC
        injection = None
        if self.inject_w is not None:
            injection = 2.0 * sigmoid(self.inject_w @ normed / HC)
        return mixed, injection


class Draft:
    """The MTP module, teacher-forced: one sequential pass per position."""

    def __init__(self, ckpt: Checkpoint, cache_experts: int = 96) -> None:
        self.ckpt = ckpt
        self.embed_ref = ckpt.raw("model.language_model.embed_tokens.weight")
        self.head_ref = ckpt.raw("lm_head.weight")
        self.head_f32: np.ndarray | None = None
        self.pre_norm_embedding = ckpt.f32("mtp.pre_fc_norm_embedding.weight")
        self.pre_norm_hidden = ckpt.f32("mtp.pre_fc_norm_hidden.weight")
        self.fc_embedding = ckpt.f32("mtp.fc_embedding.weight")
        self.fc_hidden = ckpt.f32("mtp.fc_hidden.weight")
        self.attn_hc = HyperBlock(ckpt, "mtp.layers.0.attn_hyper_connection", True)
        self.mlp_hc = HyperBlock(ckpt, "mtp.layers.0.mlp_hyper_connection", True)
        self.mixer = HyperBlock(ckpt, "mtp.hyper_connection_mixer", False)
        self.q_proj = ckpt.f32("mtp.layers.0.self_attn.q_proj.weight")
        self.k_proj = ckpt.f32("mtp.layers.0.self_attn.k_proj.weight")
        self.v_proj = ckpt.f32("mtp.layers.0.self_attn.v_proj.weight")
        self.o_proj = ckpt.f32("mtp.layers.0.self_attn.o_proj.weight")
        self.q_norm = ckpt.f32("mtp.layers.0.self_attn.q_norm.weight")
        self.k_norm = ckpt.f32("mtp.layers.0.self_attn.k_norm.weight")
        self.router = ckpt.f32("mtp.layers.0.mlp.gate.weight")
        self.shared_gate = ckpt.f32("mtp.layers.0.mlp.shared_expert.gate_proj.weight")
        self.shared_up = ckpt.f32("mtp.layers.0.mlp.shared_expert.up_proj.weight")
        self.shared_down = ckpt.f32("mtp.layers.0.mlp.shared_expert.down_proj.weight")
        self.shared_gate_logit = ckpt.f32("mtp.layers.0.mlp.shared_expert_gate.weight")[0]
        self.keys = np.zeros((0, KV_HEADS * HEAD_DIM), dtype=np.float32)
        self.values = np.zeros((0, KV_HEADS * HEAD_DIM), dtype=np.float32)
        self.experts: dict[int, dict[str, np.ndarray]] = {}
        self.cache_experts = cache_experts

    # -- components --

    def embed_row(self, token: int) -> np.ndarray:
        return bf16_to_f32(self.embed_ref[token].copy())

    def logits(self, sample: np.ndarray) -> np.ndarray:
        """`lm_head @ sample`: a contiguous-matrix gemv, not a transposed one.

        `sample @ head.T` is mathematically the same product and 30x slower:
        numpy will not hand a transposed 2.5 GB view to BLAS as a gemv, so it
        falls into a strided loop. `head @ sample` is the row-major form.
        """
        assert self.head_f32 is not None
        return self.head_f32 @ sample

    def prepare_head(self) -> None:
        """Convert lm_head bf16 -> f32 once (2.5 GB) so the matvec is one BLAS call."""
        if self.head_f32 is None:
            self.head_f32 = bf16_to_f32(self.head_ref)

    def expert_weights(self, index: int) -> dict[str, np.ndarray]:
        if index not in self.experts:
            if len(self.experts) >= self.cache_experts:
                self.experts.pop(next(iter(self.experts)))
            self.experts[index] = {
                "gate": self.ckpt.expert(index, "gate_proj"),
                "up": self.ckpt.expert(index, "up_proj"),
                "down": self.ckpt.expert(index, "down_proj"),
            }
        return self.experts[index]

    def attention(self, mixed: np.ndarray, position: int) -> np.ndarray:
        cos, sin = rope_tables(position)
        qkv = (self.q_proj @ mixed).reshape(HEADS, 2 * HEAD_DIM)
        query = qkv[:, :HEAD_DIM]
        gate = qkv[:, HEAD_DIM:]
        query = np.stack(
            [
                rope_apply(gemma_rms(row, self.q_norm), cos, sin)
                for row in query
            ]
        )
        key = (self.k_proj @ mixed).reshape(KV_HEADS, HEAD_DIM)
        key = np.stack(
            [
                rope_apply(gemma_rms(row, self.k_norm), cos, sin)
                for row in key
            ]
        )
        value = (self.v_proj @ mixed).reshape(KV_HEADS, HEAD_DIM)
        self.keys = np.concatenate([self.keys, key.reshape(1, -1)], axis=0)
        self.values = np.concatenate([self.values, value.reshape(1, -1)], axis=0)
        groups = HEADS // KV_HEADS
        scores = np.empty((HEADS, self.keys.shape[0]), dtype=np.float32)
        for head in range(HEADS):
            kv = head // groups
            band = self.keys[:, kv * HEAD_DIM : (kv + 1) * HEAD_DIM]
            scores[head] = band @ query[head] / math.sqrt(HEAD_DIM)
        weights = np.stack([softmax(row) for row in scores])
        out = np.empty((HEADS, HEAD_DIM), dtype=np.float32)
        for head in range(HEADS):
            kv = head // groups
            band = self.values[:, kv * HEAD_DIM : (kv + 1) * HEAD_DIM]
            out[head] = weights[head] @ band
        out = out * sigmoid(gate)
        return self.o_proj @ out.reshape(-1)

    def moe(self, mixed: np.ndarray) -> np.ndarray:
        logits = self.router @ mixed
        probs = softmax(logits)
        order = np.argsort(-probs, kind="stable")[:TOP_K]
        values = probs[order]
        values = values / values.sum()
        total = np.zeros(HIDDEN, dtype=np.float32)
        for slot, expert in enumerate(order):
            weight = self.expert_weights(int(expert))
            gate = weight["gate"] @ mixed
            up = weight["up"] @ mixed
            hidden = silu(gate) * up
            total += (weight["down"] @ hidden) * values[slot]
        shared_gate = self.shared_gate @ mixed
        shared_up = self.shared_up @ mixed
        shared = self.shared_down @ (silu(shared_gate) * shared_up)
        gate_logit = sigmoid(float(self.shared_gate_logit @ mixed))
        return total + shared * gate_logit

    # -- the module --

    def step(self, h_multi: np.ndarray, token: int, position: int) -> np.ndarray:
        """One teacher-forced draft position: `(embed(a_t), h_t)` -> sample hidden."""
        embed = gemma_rms(self.embed_row(token), self.pre_norm_embedding)
        x_embed = self.fc_embedding @ embed
        hidden_normed = gemma_rms(h_multi, self.pre_norm_hidden)
        streams = (self.fc_hidden @ hidden_normed.reshape(HC, HIDDEN).T).T
        hyper = streams.reshape(HYPER) + np.tile(x_embed, HC)
        mixed, injection = self.attn_hc.mix(hyper)
        attn_out = self.attention(mixed, position)
        hyper = hyper + np.tile(attn_out, HC) * np.repeat(injection, HIDDEN)
        mixed, injection = self.mlp_hc.mix(hyper)
        moe_out = self.moe(mixed)
        hyper = hyper + np.tile(moe_out, HC) * np.repeat(injection, HIDDEN)
        sample, _ = self.mixer.mix(hyper)
        return sample


# --- the dump ---------------------------------------------------------------


@dataclass
class DumpRecord:
    tokens: int
    last_id: int
    next_token: int
    residual: np.ndarray  # [tokens, HYPER]


def read_dump(path: str) -> list[DumpRecord]:
    records: list[DumpRecord] = []
    with open(path, "rb") as handle:
        blob = handle.read()
    cursor = 0
    while cursor + 12 <= len(blob):
        tokens, last_id, next_token = struct.unpack_from("<III", blob, cursor)
        cursor += 12
        count = tokens * HYPER
        values = np.frombuffer(blob, dtype=np.float32, count=count, offset=cursor)
        cursor += count * 4
        records.append(
            DumpRecord(
                tokens=tokens,
                last_id=last_id,
                next_token=next_token,
                residual=values.reshape(tokens, HYPER).copy(),
            )
        )
    assert cursor == len(blob), (cursor, len(blob))
    return records


def chain_positions(
    records: list[DumpRecord], prompt: list[int]
) -> list[tuple[np.ndarray, int, int | None]]:
    """The first chain's positions: `(h_t, a_t, a_{t+1} or None)` in order."""
    positions: list[tuple[np.ndarray, int, int | None]] = []
    index = 0
    prefill = records[0]
    assert prefill.tokens == len(prompt), (prefill.tokens, len(prompt))
    assert prefill.last_id == prompt[-1], (prefill.last_id, prompt[-1])
    for offset in range(prefill.tokens - 1):
        positions.append((prefill.residual[offset], prompt[offset], None))
    positions.append(
        (prefill.residual[prefill.tokens - 1], prompt[-1], prefill.next_token)
    )
    index = 1
    while index < len(records) and records[index].tokens == 1:
        record = records[index]
        positions.append((record.residual[0], record.last_id, record.next_token))
        index += 1
    return positions


def wilson_lower(hits: int, count: int, z: float = 1.959963985) -> tuple[float, float]:
    """Wilson score interval on a binomial proportion."""
    if count == 0:
        return (0.0, 1.0)
    phat = hits / count
    denominator = 1.0 + z * z / count
    centre = phat + z * z / (2.0 * count)
    spread = z * math.sqrt(phat * (1.0 - phat) / count + z * z / (4.0 * count * count))
    return ((centre - spread) / denominator, (centre + spread) / denominator)


def oracle_check(ckpt: Checkpoint, positions: list[tuple[np.ndarray, int, int | None]]) -> None:
    """Re-derive each dumped `next_token` from the dumped `h_t`: mixer + head.

    An exact match pins the mixer arithmetic, the grouped norm, the head and what
    the dump's two fields mean, with no draft code involved.
    """
    print("oracle: mixer(h_t) -> lm_head argmax against the dumped next_token")
    mixer = HyperBlock(ckpt, "mtp.hyper_connection_mixer", False)
    head = bf16_to_f32(ckpt.raw("lm_head.weight"))
    matched = 0
    total = 0
    for h, token, next_token in positions:
        if next_token is None:
            continue
        sample, _ = mixer.mix(h)
        argmax = int(np.argmax(head @ sample))
        total += 1
        matched += int(argmax == next_token)
    print(f"oracle: {matched}/{total} positions reproduce the engine's own argmax")
    assert matched == total, "the mixer/head oracle disagrees with the dump"
    del head


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--dump", required=True)
    parser.add_argument("--prompt-ids", required=True)
    parser.add_argument("--positions", type=int, default=256)
    parser.add_argument("--oracle", action="store_true")
    args = parser.parse_args()

    prompt = [int(token) for token in args.prompt_ids.split(",") if token]
    ckpt = Checkpoint(args.model_dir)
    records = read_dump(args.dump)
    positions = chain_positions(records, prompt)
    print(f"dump: {len(records)} records, {len(positions)} positions in chain 0")

    if args.oracle:
        oracle_check(ckpt, positions)
        return 0

    draft = Draft(ckpt)
    draft.prepare_head()
    hits = 0
    counted = 0
    per_position = []
    # The draft's own KV must be filled from position 0, so every position runs;
    # only positions `len(prompt) - 1` onward carry a target argmax to agree with.
    for index, (h, token, next_token) in enumerate(positions):
        sample = draft.step(h, token, index)
        if next_token is None:
            continue
        argmax = int(np.argmax(draft.logits(sample)))
        hit = argmax == next_token
        hits += int(hit)
        counted += 1
        per_position.append((index, token, next_token, argmax, hit))
        if counted >= args.positions:
            break
        if counted % 32 == 0:
            print(f"  position {index}: hits {hits}/{counted}", flush=True)

    low, high = wilson_lower(hits, counted)
    print(
        f"alpha-hat = {hits}/{counted} = {hits / counted:.4f} "
        f"(Wilson 95% [{low:.4f}, {high:.4f}])"
    )
    print(f"first ids: {[row[2] for row in per_position[:8]]}")
    print(f"draft ids: {[row[3] for row in per_position[:8]]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
