# I-111 — HC8: int8 hyper-connections (approved: minimal quality loss). The largest single kernel win on the board.

## Why this is first among the kernel families
Measured against our own manifest and today's audit:

| | bytes/token | byte floor | measured | at 47 % → roofline-fixed |
|---|---:|---:|---:|---:|
| hyper-connections, BF16 | **≈1.27 GB** (`input_mix_weight_up/down`, `block_inject_weight`, `hc_norm` = 1,320,796,160 B total, read in full per token) | 2.97 ms | **6.32 ms** | **≈2.97 ms** |
| **with HC8 (int8 + fp16 scale per 32)** | **≈0.66 GB** | **1.55 ms** | 3.30 ms | **≈1.7 ms** |

**≈−4.6 ms of the 42.27 ms kernel total**, from a pure dtype change on 1.5 % of the model's bytes. User decision 2026-12-04: *"HC8 is a minimal quality loss, it can
be on the table for us."* The ceiling is now FP8 weights · FP8 KV · native 4-bit experts · **int8 hyper-connections**.

## Scope — **two stages, each measured separately** (lever policy `lever-policy.md`)
The tiling fix is **bit-exact** and must be measured **before** any dtype change rides along, so the wall result stays attributable:

- **Stage A (bit-exact):** bring the hyper-connection read from **47 % of its byte roofline** to near roofline — vector width, tile, occupancy, and whether the
  `input_mix_weight_up/down` pair can be one pass. Target **6.32 → ≈3.0 ms**, asserted bit-identical (ids + logits) because the arithmetic does not change.
- **Stage B (dtype trade, separate run):** then HC8 halves the bytes — **≈3.0 → ≈1.7 ms** — with its **own** measurement, its **own** KL gate, and its own ids, reported
  as a dtype trade and never merged with Stage A's number.

If only Stage A fits in the window, that is a complete result.

## Scope
1. **The conversion**: int8 payload with one **fp16 scale per 32 elements**, applied to `input_mix_weight_up/down`, `block_inject_weight` (and `hc_norm` only if it
   measures positive — it is 2 MB and may not be worth a separate path). Follow the shape of the FP8 dense path (`dense_fp8.zig`): a whitelist, a content hash, an
   arena saving printed at load, and an env switch defaulting **on** with an opt-out (`INFERNO_DENSE_HC8=0`), because a switch nobody can turn off is not a switch.
2. **One kernel per shape** (dequant-on-read, like the w8a16 family), validated against `core/src/ref/` with **identical dtype-rounded inputs** and a **dtype-derived
   tolerance with its reason** — never a blanket 1e-6.
3. **Provenance**: the converted bytes verified byte-for-byte against the quantiser on every converted class, the way I-089 verified its ten.
4. **Measure**: the family's ms before/after, its bytes/token, the arena delta, and the **decode wall** — with the caveat that the wall will not move much until the
   28.8 ms non-kernel term does (I-096's lesson), so **the family ms is the primary number and the wall is reported as secondary**.

## Acceptance
1. The family's per-token bytes halved and its ms reported before/after, both measured.
2. **Quality**: KL gate at 2,048 positions (`9.0522e-3` today, top-1 `9/10`) with its chunk size stated; ids exact (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`);
   `real_quality` unchanged or improved, and **no movement in the KL gate that is not reported**.
3. Converted bytes byte-identical to the quantiser's own output; load path inert with the switch off.
4. Both gates; the switch defaults on and is proven live (load prints the arena saving).

## Rules
One lane; runs start under load < 1.5; voided runs reported not quoted. Do not touch GDN, attention, the expert path, or the chunk. If HC8 turns out to cost more
quality than the KL gate tolerates, **report the number and stop** — the user approved "minimal loss", not "any loss".

## Stage B — implementation inventory (measured by lane CI, not estimated)
Lane CI read the code before starting and found the acceptance bar does not fit 90 minutes. **Do not re-scope this without reading the following.** The work is
**~2.5–3.5 h**:

1. `weights/hc8.zig` — int8 payload + **fp16 scale per 32**, whitelist, provenance hash, report, round-trip bound.
2. **A third extent mode** threaded through `shard.itemDeviceBytes` / `itemConverted` / `account` / `collectExtents` **and** the Rust load pipeline:
   `host/src/load/pipeline.rs` (`compare_extent`, `cross_check_extent`), a new `inferno_hc8_quantise_rows` in `load_api.zig`, its `ffi.rs` declaration, and
   `zig build abi -Dabi-write=true` artifact regeneration.
3. `load_session.copyHc8`.
4. **Both CUDA paths**: the fused `ew_hyper_mix` (used by **prefill**, i.e. the 66-id quality forward) *and* the decode split (`down` / `up`). **The conversion replaces
   the BF16 arena extent, so a BF16 read of int8 bytes is garbage** — this is the sentence that prevents a half-converted path shipping.
5. `exec.hyperMixLoaded` dtype dispatch.
6. Kernel-vs-`ref/` tests with a dtype-derived tolerance.
7. Then the runs: 52 GB/rank load, the KL/ids arm, a paired BF16 arm, and the full gate.

**Ceiling, stated honestly:** Stage A proved the family is **launch-bound** — 1.02 ms of its 5.45 ms is per-launch floor across 97 sequential blocks — so halving the
bytes (2.97 → 1.55 ms of floor) cannot realise the full −1.4 ms, and the wall will not show it while the **28.8 ms non-kernel term** stands. Measure, do not assume.

**Reference-path wart:** the 2,048-position KL reference exists at `.agents/worktrees/slot-4/tools/ref-trace/.../wiki2_r0.f32` **inside a worktree**, which is why quality
lanes keep reporting "rows absent". It needs a box-level home before the next quality lane.

## STATUS: **DEFERRED** (user decision 2026-12-04)
> "basalt uses hc8, so it wouldn't muddy that particular comparison. I agree to defer it until we can actually measure the win."

So HC8 is **approved and comparison-aligned** — it is the competitor's own dtype, which makes a speed difference attributable to engineering rather than numerics. It is deferred for
one reason only: **the win is currently unmeasurable**, because Stage A proved the family is launch-bound (1.02 ms of 5.45 ms is per-launch floor over 97 sequential blocks) and the
wall will not move while the 28.8 ms non-kernel term stands. The prerequisite is a step whose wall responds to kernel time; until then a HC8 lane could only report a family number.

**Unblock conditions — any one of these makes it worth running:** (a) the non-kernel term is down (I-109/de-exposure lands), or (b) the family becomes compute/bandwidth-bound rather
than launch-bound (fewer, fatter launches), or (c) a lane is budgeted 3–4 h and wants the family number on the record regardless of the wall.
