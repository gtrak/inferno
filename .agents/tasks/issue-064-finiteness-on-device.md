# I-064 — move the layer finiteness guard onto the device: 48 readbacks → 1

## Why (~60 ms/token, 15 % of decode, for a 48-bit mask)
`finish` is now **86.8 ms/token**, of which **~60 ms is `recordLayerFiniteness`** (`exec.zig:1798`). What it does per
layer: `state.downloadF32(&state.hyper, host[0..tokens*hyper_size])` — a **40 KB D2H plus a stream synchronise** — then a
host scan for NaN/Inf, setting one bit of `layer_finite`. At 48 layers that is **48 round-trips per token**, and each one
costs ~1.25 ms because the round-trip latency dominates 40 KB of bytes.

## Scope
1. **A device-side reduction**: over the hyper stream, produce a single "has a non-finite value" flag per layer — OR-ed
   into a device-resident 64-bit mask — with **one readback per forward**. A tiny kernel per layer (no host sync) is the
   expected shape; reuse an existing elementwise/reduction kernel if one fits rather than inventing a second contraction.
2. **The mask semantics must not change**: bit `i` set means layer `i` was finite; the existing tests read
   `0xffffffffffff` for 48 finite layers, and the free-finiteness reporting per layer stays.
3. **The guard must remain a guard**: guard-band semantics (on by default, `INFERNO_GUARD_BANDS=0` to iterate) are
   unchanged, and a non-finite layer must still fail the forward **with the layer named**.

## Acceptance
1. `perfbench` median of ≥6, fingerprint held: decode against **405.5 ms** (expect ~345–350 ms if the 60 ms is really the
   readbacks), prefill against **61.9 ms/token**, with the span split reported (`finish`, `prepare`, `exposed`, total).
2. **A non-vacuity test that can fail**: inject a non-finite value into *one specific layer's* hyper buffer and require the
   forward to refuse and name **that** layer. Then disable the device reduction (or point it at another buffer) and require
   the test to fail — a guard that cannot be shown to fire is decoration, which is the rule this repo already holds.
3. Ids unchanged: prompt A `279, 2614, 10895, 11, 321, 3019, 25522, 1518`; `real_pool_split` cold fetches identical
   (3,617 / 1,511); tiny-path 16 exact.
4. Both gates, foreground.

## Do not
Do not remove the check, weaken it to every Nth layer, or gate it behind a debug flag to make the number. The bitmask must
still be per layer. Do not merge this with another change — its delta is the 60 ms and it must be reported alone.

## Notes
- `perfbench --vram-cap-gib 15.9`; clocks recorded-not-compared; label cold samples.
- Preserve work to `/tmp/laneV-*.patch` before any risky revert.
