# W2-C — the routed-expert decode sub-kernels: gate/up + `moe_silu_mul` fused (398 GB/s), combine striped

Lane slot-17, 2026-12-17, tree `3419c6c` (+ this lane's commit). The routed
decode GEMV family is `gemv_nvfp4_f32_split_grouped` (K1: staged activation,
1.89x, 1.136 ms on rank 0); this lane measured the family's neighbours and
landed the next two bit-identical swings.

## 1. The routed sub-kernels, per launch (rank 0 = 14 layers, 1 token)

`INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=1 INFERNO_KERNEL_AUDIT_SKIP=4
--scenario decode --dense-mode layer-split --context 4096 --steps 8 --samples 6`
(whole-box lock). Device-event times, so ~11 % inflated against the wall.

| kernel | shape | grid / block | launches | each | bytes | rate |
|---|---|---|---:|---:|---:|---:|
| `gemv_nvfp4_f32_split_grouped` gate+up | n=640 k=2560 | 20x10 / 256 | 28 | **26.8 µs** | 9.216 MB | **344 GB/s** |
| `gemv_nvfp4_f32_split_grouped` down | n=2560 k=640 | 80x10 / 256 | 14 | **27.4 µs** | 9.216 MB | 336 GB/s |
| `moe_silu_mul` routed (10 rows) | 10x640 | 25 / 256 | 14 | 3.2 µs | 77 KB | — |
| `moe_silu_mul` shared (1 row) | 1x640 | 3 / 256 | 14 | 23.1 µs | 7.7 KB | **host-issue artifact** |
| `model_moe_combine` | 1 token, 2560 cols | **1x1 / 256** | 14 | **10.7 µs** | 102 KB | **13 GB/s** |
| `moe_convert_f32_rows` out_proj | 1x2560 | 10 / 256 | 15 | 23.6 / 4.2 µs | 20 KB | artifact |
| `moe_convert_f32_rows` gates | 1x≤256 | 1 / 256 | 22 | 3.6 µs | — | launch floor |
| `moe_router_topk` | 512 logits, top-10 | 1 / 128 | 14 | 7.7 µs | 2 KB | — |
| `moe_dense_f32_gemm_row_staged` (router) | 512x2560 bf16 | 64 / 128 | 14 | 12.9 µs | 2.6 MB | 204 GB/s |

**Two of those `each` columns are not kernel times.** The shared expert's
`moe_silu_mul` (23.1 µs for 640 elements) and `moe_convert_f32_rows` at grid 10
(23.6 µs in one run, **4.2 µs in another with no code change**) are brackets
that include the host-issue gap after a device drain — K4's warning, confirmed
by the repeat. Their sum swings 0.29 ms a forward between runs at 14 layers, so
no attribution uses them; the kernels themselves are at the ~3.5 µs launch
floor. The 3.6 µs floor is the same for `model_inject`, `ew_hyper_norm_bf16` and
`model_gdn_decay`.

Scaled to the 48 serial layers (`x 48/14`), the routed family per token was
gate+up **2.57 ms** + down **1.31 ms** + routed silu **0.15 ms** = 4.03 ms of the
25.04 ms step, and the combine **0.51 ms**.

## 2. Swing 1 — gate, up and `moe_silu_mul` in one launch (398 GB/s)

`gemv_nvfp4_f32_split_grouped_gate_up` (`kernels/gemv.cu`, `.zig`): a
`GemvF32GroupPair` record holds both matrices' operands and the two per-tensor
scales; the block stages the activation row once and runs both streams off it,
then `silu(gate) * up` in the row group's lane 0, straight into the `act` row.
The `[gate | up]` scratch is not read or written by this path at all.

| | before | after | |
|---|---:|---:|---|
| device ms, rank 0, 14 layers | 0.749 (28 launches) + 0.044 (14) = **0.793** | **0.648** (14 launches) | **-18.3 %** |
| per launch | 26.8 x2 + 3.2 = 56.8 µs | **46.3 µs** | 1.23x |
| achieved, 18.432 MB | 344 GB/s | **398 GB/s** | **97 % of the 409.7 GB/s weight-stream control** |
| launches per token (rank 0) | 56 | **28** | gate, up, silu -> 1 |

The win is not the launch count: it is that a unit's 32 staged activation floats
are read **once** and used by both accumulators, and the 51 KB `[gate | up]`
round trip never happens. K1's ceiling was the weight stream (409.7 GB/s, the
`x+0` control 354.2); the fused kernel passes the single-matrix control and
lands 3 % under the stream-only ceiling.

**Bit-identity.** The per-row arithmetic is the shipped kernel's twice — same
eight lanes, same ascending unit order, same two `fmaf` per unit, same
`reduce_row_group` butterfly — and the epilogue is `moe_silu_mul`'s own
`value / (1 + expf(-value))`, spelled in `gemv.cu` because a cubin is one
translation unit. Test `the fused gate/up nvfp4 gemv is bit-identical to the two
launches plus moe_silu_mul` (`kernels/moe.zig`): 10, 3 and 1 groups at
640x2560, every group a different gate matrix, up matrix, activation row and
per-tensor scale, **0 words differ** at all three.

## 3. Swing 2 — `model_moe_combine` on ten blocks instead of one

`blockIdx.y` is now a column stripe (`moeCombineStripes(tokens, hidden)` =
`min(ceil(hidden/256), 32/tokens)`, floor 1; 10 for a decode token, 1 for a
chunk of 32 tokens or more). The gate dot is computed whole-row on every stripe
block — 20 KB that hits L2, the same warp-then-block reduction — so every stripe
computes the same bits.

| | before | after |
|---|---:|---:|
| grid | 1x1 | **1x10** |
| each | 10.7 µs | **5.1 µs** |
| ms, rank 0, 14 layers | 0.150 | **0.072** |
| rate, 102 KB | 13 GB/s | 20 GB/s (body ~1.4 µs over the 3.7 µs floor) |

Test `the striped MoE combine is word-identical to the one-block form`: the real
decode shape (1 token, 2,560 columns, top-10) through `grid.y = 1` and
`grid.y = 10`, **0 words differ**, plus the stripe-count cases (32 tokens -> 1,
16 -> 2, 1x1280 -> 5, 4x64 -> 1).

## 4. Wall

`perfbench --scenario decode --dense-mode layer-split --context 4096 --steps 64
--samples 6 --warmup 1`, whole-box lock, 16-id prompt.

| | burst median | ms/token | t/s |
|---|---:|---:|---:|
| baseline (`3419c6c`, 13:11) | 1,602.848 ms | 25.04 | 39.93 |
| **this commit** (14:35, lock) | **1,556.693 ms** (p10 1,555.628 / p90 1,560.983) | **24.323** | **41.11** |

**-46.155 ms per 64-step burst = -0.721 ms/token = -2.88 % (1.030x).**

Predicted from the rank-0 audit before the run: gate+up+silu **-0.50 ms/token**
and combine **-0.27 ms/token** of device time over 48 serial layers = **-0.77
ms/token**, against the -0.721 measured. The wall follows the device almost 1:1
because the step is device-bound (`decode-route-audit`: 26.1 of 32.5 ms then;
23.1 of 25.04 now).

Per-rank stage (serial chain), ms/token: **6.60 / 12.10 / 16.79 / 22.36**
(baseline 6.84 / 12.51 / 17.36 / 23.09; the tail rank carries the whole
-0.73). Per-rank MoE lap 4.66 / 3.78 / 3.06 / 3.79 = **15.29 ms/token**.
Context for the wall: load average 4.1-4.3 (three other lanes queued on the
lock), 54 GB `buff/cache`, 5 GB used of 62 GB; six samples, p10-p90 spread
0.34 %.

## 5. Gates

| gate | result |
|---|---|
| `zig build test-moe` | green — incl. the fused gate/up word-identity test at 3 shapes |
| `zig build test-gpu-support` | green (131/139 passed, 8 skipped) — incl. the striped combine word-identity test |
| prefill digest (`INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384`, 14:47) | **ROW-DIGEST `0fbd2d6b82aea526` x2**, 44.7 / 56.5 s a forward, test green |
| 64-step decode argmax ids, layer split (15:13) | `279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,198,248045,846,248046,198,248045,...` (65 ids) — **ids 0..18 match K1's recorded control sequence** (`k1-routed-expert-gemv-2026-12-17.md` §4); a same-session control on `3419c6c` was not run (see below) |
| same-session control ids on `3419c6c` | **not run** — the box had 4-6 lanes queued on the whole-box lock; a control needs a second build of `3419c6c` + a run |
| `tools/lane-gate.sh` fast (14:53, guard bands on) | fmt, core build, device-free shard (155.7 s) and the cargo steps **ok**; the **quad-rank group hit its 300 s budget** and was killed (155.7 s for the device-free shard against the 106 s the script's header records = the box was loaded with other lanes). Re-run on its own budget (`zig build test-multi-ranks`, guard bands off, 15:13): **status 0** — the group is green, the 300 s wall was load |

## 6. What is left in the family, priced

| item | each | per token (48 layers) | verdict |
|---|---:|---:|---|
| `gemv_nvfp4_f32_split_grouped` down | 27.4 µs (336 GB/s) | 1.31 ms | the stream ceiling is 22.5 µs -> **-0.24 ms** if the fused kernel's 398 GB/s transfers; a down has no second matrix to share the stage with |
| `moe_dense_f32_gemm_row_staged` (router logits) | 12.9 µs (204 GB/s, 2.6 MB) | 0.62 ms | 2x off the read ceiling; a K4 family, not this one |
| `moe_router_topk` | 7.7 µs (floor 3.5) | 0.37 ms | ~4 µs of body (10 serial selection rounds over 512 probs + the reference-ordered sum); fusing it into the router GEMM's epilogue is the only lever that removes the launch |
| `moe_convert_f32_rows`, 22 gate widens at grid 1 | 3.6 µs | 0.37 ms | launch floor; one launch per GDN layer would need both targets in one record |
| shared `moe_silu_mul` | artifact | artifact | not a term |

Nothing here changes arithmetic, so no KLD arm is owed (rule 19): the digests
and the decode id sequence are the gate, and both are byte-level.

## 7. Residual risk

* **The decode-id control was not run in this session.** The 65-id sequence this
  commit produces matches K1's recorded control on ids 0..18 and the two
  word-identity tests pin the changed kernels' outputs bit for bit at the decode
  shapes, but the gate as written ("identical to control") wants the same-session
  comparison. Recipe, uncommitted (K1's was too):
  `host/tests/w2c_decode_ids.rs` — `LoadOptions::layer_split(4096)`,
  `LoadedModel::open` x4, `LoadedModel::connect_cluster(&mut models)`, the 16-id
  trace prompt, then 64 single-token forwards taking rank 3's `next_token`;
  `cargo test --release --test w2c_decode_ids -- --nocapture` prints
  `W2C DecodeIds[65] ...`. It needs `INFERNO_SHARD_LOAD=1` and
  `INFERNO_MODEL_DIR`, and it fails with `LayerSplitStageMissing` without the
  `connect_cluster` call — the reason the first attempt of this lane failed.
* **The quad-rank group passed with guard bands off**; the banded form exceeded
  `lane-gate.sh`'s 300 s budget on a box with four to six lanes queued on the
  lock (`test-gpu-support` ran 2 m 56 s banded and green, and the device-free
  shard took 155.7 s against the 106 s the script records). Re-run the banded
  gate on an idle box before quoting a tier-FULL pass.
* **`moe_convert_f32_rows` and `moe_router_topk` are measured but untouched.**
  Their per-launch numbers above are launch-floor dominated; neither was worth a
  launch-record change in this lane's budget.
