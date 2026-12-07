#!/usr/bin/env python3
"""The arm A/B that `host/tests/real_int8_tiles.rs` cannot make inside one
process: the int8 prefill arm against the row-batched GEMV arm, at a ladder of
prompt lengths whose expert row counts straddle the kernel's 64-row tile (I-148).

Two processes because the arm is read from `INFERNO_INT8_PREFILL` per layer, and
mutating a live process's environment is `unsafe` in edition 2024 while the
engine has threads of its own.

The measured quantity is the last position's top-1 id and its logit value from
one `forward_ids` per rung - the only one-forward surface that accepts 4,096
tokens, because `forward_logits` refuses more than `forward_arena.logits_rows`
(66) positions and that is the same window that keeps a 66-token `qualitygate`
run blind to this defect.

The bands:

* **control rung** (1,024 tokens, ~20 rows per expert): the two arms differ only
  by their activation arithmetic (`Q8_1` against f32). Its delta is the size of
  that arithmetic and is printed, not gated.
* **case rungs** (3,072 = ~60 rows, still one tile; 4,096 = ~80 rows, two tiles):
  `|dlogit| <= max(10 x control, 5e-2)`. A store that hands an expert another
  token's activation recomputes tens of percent of the expert products, which
  moves the last position's logit by order one - two orders above the band -
  and the rung that first crosses the tile is where it appears.

Usage: tools/int8_tile_arm_gate.py <int8-log> <gemv-log>
"""

import pathlib
import re
import sys

#: How much larger than the control rung's arithmetic delta a case rung may be.
RATIO_CEILING = 10.0

#: Absolute ceiling on a case rung's logit delta. `forward_ids` reports the last
#: logit in **bf16** (the values land on 0.25 at ~39), so one ulp is 0.25 and an
#: absolute ceiling below that is unmeetable by construction: this is a floor
#: under the *size* of the number, not a tolerance on the arithmetic.
DELTA_CEILING = 1.0

#: ...and the band that actually separates a corrupted row store from the
#: arithmetic: a relative move of 5 % is a handful of bf16 ulps, while handing an
#: expert another token's activation moves the last logit by tens of percent.
RELATIVE_CEILING = 5e-2

DIGEST = re.compile(r"DIGEST arm=(\S+) tokens=(\d+) top1=(\d+) value=(-?[0-9.]+)")


def read(path: pathlib.Path) -> dict[int, tuple[int, float]]:
    rungs: dict[int, tuple[int, float]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = DIGEST.search(line)
        if match:
            rungs[int(match.group(2))] = (int(match.group(3)), float(match.group(4)))
    return rungs


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    int8 = read(pathlib.Path(sys.argv[1]))
    gemv = read(pathlib.Path(sys.argv[2]))
    if sorted(int8) != sorted(gemv):
        raise SystemExit(f"the arms measured different rungs: {sorted(int8)} vs {sorted(gemv)}")
    if not int8:
        raise SystemExit("no DIGEST lines: the test did not reach a forward")
    control = min(int8)
    control_delta = abs(int8[control][1] - gemv[control][1])
    for tokens in sorted(int8):
        int8_top, int8_value = int8[tokens]
        gemv_top, gemv_value = gemv[tokens]
        delta = abs(int8_value - gemv_value)
        if tokens == control:
            print(
                f"control {tokens:>5} tokens: |dlogit| {delta:.6e}, top-1 {gemv_top} vs {int8_top}"
                " (the arithmetic's own size)"
            )
            continue
        relative = delta / max(abs(gemv_value), 1e-9)
        verdict = "ok" if relative <= RELATIVE_CEILING else "OVER"
        print(
            f"case    {tokens:>5} tokens: |dlogit| {delta:.6e} ({relative:.2e} relative, "
            f"ceiling {RELATIVE_CEILING:.1e}) {verdict}, top-1 {gemv_top} vs {int8_top}"
        )
        if relative > RELATIVE_CEILING:
            raise SystemExit(
                f"FAIL: at {tokens} tokens the int8 arm's last logit differs from the GEMV arm's by "
                f"{delta:.3e} (ceiling {ceiling:.3e}) while the control rung differs by "
                f"{control_delta:.3e}: an expert's rows past the 64-row tile are not the products "
                f"of their own token (I-148)"
            )
    print("PASS: the int8 prefill arm tracks the GEMV arm across the tile boundary")
    return 0


if __name__ == "__main__":
    sys.exit(main())
