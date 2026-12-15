# Hyper read: the conflict-free one-term layout is the shipped default — wall 4,197.752 -> 4,056.948 ms (4,039 t/s)

2026-12-15 20:10. Lane `015f17a8` (relaunched as `fa7fbc00` after the 30-min timeout), commits
`f94a8c7` + merge `6150347`; default flip in this commit.

## What changed

`ew_hyper_mma_single_layout_bf16`: the one-term block with **+8 bf16 on the `a` and `mixv` row
strides** (49,700 B shared, still 2 blocks/SM, 126 regs, 0 spills) and the injection staged
**four columns a thread** (float4). Both are layout/issue changes: no value moves, no accumulation
reorders.

ncu at the engine's shape (2,048-token launch, 64 blocks): 111.0M warp-insts; stall long_scoreboard
33.3 % / mio_throttle 24.6 % / wait 9.4 % / math 8.6 % / barrier 8.5 %; **shared wavefronts
62.1M vs 24.6M required = 2.52x**, all 37.5M excess from three rows-carried layouts (mixv 8-way,
`a` 4-way, slab STS.128).

## Price (`tools/bench/hyper_single_phases.cu`, 12 warm-up + 6 x 50 iterations, 2,048 tokens)

| arm | ms | TF | vs shipped |
|---|---:|---:|---:|
| shipped one-term entry | 2.191 | 12.33 | — |
| strides padded | 2.046 | — | −7.1 % = 1.077x |
| inject vectorised | 1.905 | — | −13.6 % = 1.157x |
| **both** | **1.786** | — | **−19.0 % = 1.231x** |

0 of 5,242,880 `mixed` and 0 of 8,192 `injection` values differ; the GPU test `the conflict-free
hyper layout is bit-identical to the shipped one-term block` (69 tokens) holds it.

## Engine (walk 2,048, split 14/12/10/12, chunk 16,384, context 262,144, past 49,152, 6 samples + 12 warm-up)

| arm | wall median | p10 / p90 | t/s | Sigma |
|---|---:|---|---:|---:|
| 14/26/36 baseline (yesterday's best) | 4,197.752 | 4,193.859 / 4,203.455 | 3,903 | 11,056.6 |
| + GDN byte-identical repacks (gate_norm + q8HeadPlane + a/b pair) | 4,172.265 | 4,168.939 / 4,176.405 | 3,927 | 10,996.5 |
| **+ hyper layout (this flip)** | **4,056.948** | 4,055.003 / 4,059.178 | **4,039** | 10,688.8 |

−140.8 ms = −3.35 % against the 4,197.752 shape; **beats basalt's 3,934 avg** on the warm 16k quote
(their steady 4,767 / tail 5,500 still ahead). One earlier arm voided on `load_average.one`
(2.400 → 3.230) and is not quoted; the retry is `outcome=reported`.

Digest: `ROW-DIGEST 0291bead54de443d` at 16,384 / walk 2,048, identical with
`INFERNO_HYPER_LAYOUT=0` and `=1` (0 of 248,320 logits values differ, runs x2). The historical
`3817c4a7752d9132` in older notes predates the arithmetic changes of 2026-12-15 (hyper single-term
flip, KLD 0.05564) — the digest is diagnostic (rule 19), and the byte-identity gate is before ==
after on the same tree.

Gate: `tools/gate.sh --core-only` green (226.98 s, guard bands). `--rust-only` green through
clippy/tests; its real-checkpoint suite stops at the known pre-existing `host/tests/real_layers.rs:1373`
red.

## The GDN repacks that landed in the same merge

`core/src/kernels/gdn.{cu,zig}`, `moe.{cu,zig}`, `model/exec.zig` (commits `9fe2caf`, `e214788`,
`968d4b4`, merge `ff461e9`, fixed in `ca398c2`):
- `gdn_gate_norm` one row group (6 rows) a block: 0.6052 -> 0.3730 ms a launch (250 -> 405 GB/s),
  ~−33 ms Sigma priced;
- `in_proj_qkv` + `in_proj_z` out of one quantised plane (144 fewer launches), −15.7 ms Sigma;
- `in_proj_a`/`in_proj_b` as one 96-row launch (288 -> 144 launches), ~−27 ms Sigma.

`ca398c2` fixed the lane's own bug: `projectGdnQkvZ` called `quantizeQ8PlaneF32` on the bf16
`stream_bf16` (its byte assert tripped → panic on the first forward); added `quantizeQ8PlaneBf16`
(`launchQ8QuantizeRowsBf16`, the same plane `launchQ8Bf16Staged` writes). Also `PrefillLimits`
gained `walk_tokens` (State.tokens_max) and `real_determinism` reads the plan's walk instead of
assuming walk == chunk (the 2,048 default broke its band offset).
