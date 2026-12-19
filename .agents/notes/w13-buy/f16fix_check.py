#!/usr/bin/env python3
"""W13-BUY: what the dense f16-scale path looks like when the codes are rounded
against the stored f16 scale (hc8's rule) instead of kept from the f32 grid.

Reads the same 24-layer dense whitelist as reanchor.py and reports, per format:
  E_A     shipped f32-scale layout
  E_q8s   W11-Q8S arm: f32 codes + narrowed scale (coherent scale error)
  E_Bc    f16 cover-rounded scale, codes rounded against it
  E_Br    f16 RN scale, codes rounded against it
  E_ABc   energy of (w_Bc - w_A), the perturbation the arm makes vs default
  flips   fraction of codes that move under Bc
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reanchor as R

def q8(x, block, mode):
    shaped = R.blocks(x, block)
    widest = np.abs(shaped).max(axis=2)
    raw = np.where(widest > 0, widest / np.float32(127.0), np.float32(1.0)).astype(np.float32)
    if mode == "f32":
        s = raw; qs = raw
    elif mode == "q8s":
        s = raw; qs = raw.astype(np.float16).astype(np.float32)
    elif mode == "bc":
        s = R.cover_f16(raw, widest); qs = s
    elif mode == "br":
        s = raw.astype(np.float16).astype(np.float32)
        s = np.where(s > 0, s, np.float32(1.0)); qs = s
    inv = np.float32(1.0) / qs
    code = np.clip(R.round_away(shaped * inv[:, :, None]), -127.0, 127.0)
    return code, s, (code * s[:, :, None]).reshape(x.shape)

def main():
    shards = R.Shards(R.ROOT)
    specs = R.dense_specs(shards)
    scale = 48.0 / len(R.LAYERS)
    out = {}
    for cls, layer, name, rows in specs:
        x = shards.read_bf16(name, rows)
        mult = (shards.shape(name)[0] / (rows[1] - rows[0])) if rows is not None else scale
        ca, sa, ra = q8(x, 32, "f32")
        cq, sq, rq = q8(x, 32, "q8s")
        cb, sb, rb = q8(x, 32, "bc")
        cr, sr, rr = q8(x, 32, "br")
        e = {
            "f32": R.energy(x - ra),
            "q8s": R.energy(x - rq),
            "bc": R.energy(x - rb),
            "br": R.energy(x - rr),
            "ab_bc": R.energy(ra - rb),
            "ab_q8s": R.energy(ra - rq),
            "flips_bc": float((cb != ca).sum()) / ca.size,
            "flips_br": float((cr != ca).sum()) / ca.size,
        }
        for k, v in e.items():
            out[k] = out.get(k, 0.0) + v * mult
        print(f"{cls:12s} {name.split('layers.')[-1]:40s} f32 {e['f32']:8.3f} q8s {e['q8s']:8.3f} "
              f"bc {e['bc']:8.3f} br {e['br']:8.3f} ab_bc {e['ab_bc']:7.3f} flips {e['flips_bc']:.4f}", flush=True)
    json.dump(out, open("f16fix.json", "w"), indent=1)
    print("\nTOTAL scaled to 48 layers:")
    for k, v in out.items():
        print(f"  {k:10s} {v:.4f}")

if __name__ == "__main__":
    main()
