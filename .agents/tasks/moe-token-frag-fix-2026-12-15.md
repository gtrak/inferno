# The MoE token-major fragment was wrong because `State.reset` did not restore its identity row map — fixed, default back on

2026-12-16 01:00. Follows `.agents/tasks/moe-token-frag-bug-2026-12-15.md` and the revert in
`45a8f3b` (default off), when `INFERNO_MOE_TOKEN_FRAG` read KLD mean **5.33** (top-1 20 %) at
`--kld-t 512` and the 16,384 digest was `0291bead54de443d` instead of `58d29f013e3f87df`.

## Root cause

`State.reset` (`core/src/model/state.zig`) zero-fills the forward region (`epochs.fillVoid`) and
then refills the one buffer whose content is a constant pattern, `moe_slots` (`fillCombineSlots`).
It did not refill the other constant buffer that lives in the same zeroed region: `moe_token_rows`,
the token-major quantiser's identity row map. After a reset the map was `tokens_max` **zeroes**, so
every identity row read row 0 of `stream_in`, every tile of the token-major plane held **token 0's**
rows, and every routed product that took the fragment was computed from token 0's activation.

`State.init` calls `fillTokenRows` (`state.zig:847`), so a fresh model has the map and the
`test-moe` harness — which never resets — passed its 64-token identity arm (0 of 51,200 words
differing). The engine resets on every `Model.reset` (every second chunk, the determinism harness,
`qualitygate`'s first chunk), which is where it broke.

## Fix

* `core/src/model/state.zig` (+7): `try self.fillTokenRows();` in `State.reset` after
  `fillCombineSlots`, with the comment naming the hazard (the same I-066 class as the combine slot
  pattern).
* `core/src/model/tiny_check.zig` (+36): regression test `a reset restores the token-major
  quantisation's identity row map` — reset the model, download `moe_token_rows`, assert row `i`
  is `i`. Fails without the one-line fix with `expected 1, found 0` (row 1 read 0); passes with it.
* `core/src/model/exec.zig`: `tokenFragmentEnabled` returns **true** unless
  `INFERNO_MOE_TOKEN_FRAG` is `0` / `off` / `false` (empty counts as off); `=0` is the A/B arm.

## Evidence the fragment is now the same forward as the fragment-off path

| check | fragment off (baseline) | fragment on (fixed tree) |
|---|---|---|
| `real_determinism` ROW-DIGEST, 16,384 tokens / walk 2,048, 2 runs | `58d29f013e3f87df` | `58d29f013e3f87df` |
| `qualitygate --chunks 4 --kld-t 512` KLD mean | 0.07743 | **0.07743** |
| same top-1 | 93.92 % | **93.92 %** |
| ln(PPL/base) | 0.00372 | 0.00372 |

Run twice after the default flip as well, with `INFERNO_MOE_TOKEN_FRAG` unset: digest
`58d29f013e3f87df` (0 of 248,320 logits differ between the two runs) and KLD mean `0.07743`,
top-1 93.92 %. So the shipped default now reproduces the fragment-off digest byte for byte and the
fragment-off KLD to the digit; the 5.33 / `0291bead54de443d` reading is gone. The earlier
`0291bead54de443d` was fully explained by the zeroed row map — no other difference remained.

Commands:

```
INFERNO_MODEL_DIR=/home/gary/models/qwen38-flash-next-nvfp4 INFERNO_SHARD_LOAD=1 \
  INFERNO_DET_RUNS=2 tools/gpu-lock.sh cargo test --release --test real_determinism -- --nocapture
INFERNO_MODEL_DIR=/home/gary/models/qwen38-flash-next-nvfp4 INFERNO_SHARD_LOAD=1 \
  tools/gpu-lock.sh target/release/qualitygate \
    --base /home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld \
    --chunks 4 --kld-t 512 --out /tmp/kld-frag-fix
```

## Wall expectation

The fragment was worth **~103 ms of the 4,159.609 ms honest wall** (4,056.948 ms with the fragment
on against 4,159.609 ms with it off: +102.7 ms = 2.5 % give-back when it was reverted). With the
fix the shipped default runs the fragment again, so the honest wall should return to
**~4,057 ms ≈ 4,039 t/s** with the correct forward — a wall arm has not been re-taken here (no
timing measurement in this lane; the box was in use by the KLD attribution sweep until 00:28).

## Gates

* `tools/gpu-lock.sh bash tools/gate.sh --core-only`: **passed** (`zig build test` with
  `INFERNO_GUARD_BANDS=1`: 168.7 s; ABI artifacts regenerate; invariants ok).
* `tools/gpu-lock.sh bash tools/gate.sh --rust-only`: **only the pre-existing red**,
  `host/tests/real_layers.rs:1373` ("the routed product read the wrong expert's bytes", rel_rms
  1.011e-2 > 2.0e-3, issue I-044). It reproduces with `INFERNO_MOE_TOKEN_FRAG=0` as well, and
  the 5-token forward never takes the fragment anyway (`tokens % 16 != 0`), so it is not this
  change. `load_conformance` 4/4, `real_head_bands` 1/1, core real-checkpoint shards
  (`cpu` 136/136, `gpu-support` 135/138 with 3 named skips) passed.

## Measured wall after the fix (2026-12-16 01:05)

`tools/longwall.sh frag-fixed` (chunk 16,384, context 262,144, past 49,152, samples 6, warmup 12,
defaults: walk 2,048, split 14/12/10/12, fragment default on), load 1.29 / 1.62 / 1.76,
buff/cache 57 GB:

| tree | wall median | p10 / p90 | t/s |
|---|---:|---:|---:|
| fragment off (honest baseline `6d1938c`) | 4,159.609 ms | 4,154.338 / 4,161.341 | 3,939 |
| fragment on, broken output (`159b406`) | 4,056.948 ms | 4,055.003 / 4,059.178 | 4,039 |
| **fragment on, fixed (this commit)** | **4,070.265 ms** | **4,068.651 / 4,073.250** | **4,025** |

So the fix returns 89.3 ms (2.1 %) of the 102.7 ms give-back with the correct forward: 4,025 t/s
against basalt's 3,934 average (1.023x), 4,767 steady (0.844x) and 5,500 tail (0.732x). The
`~4,057 ms` expectation was 13 ms optimistic; the measured number is 4,070.265 ms.
