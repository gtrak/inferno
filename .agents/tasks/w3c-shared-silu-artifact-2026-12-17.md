# W3-C — the shared expert's `moe_silu_mul` is **2.8 µs, not 21**: the audit's forward was cold

Lane slot-17, 2026-12-17, tree `050ff9f` (main HEAD) + this lane's two commits. Scope: settle whether the
shared expert's `moe_silu_mul` (14 launches, 1 row × 640, after W2-C fused the routed path) costs
~21 µs a layer in the real step, and remove it if it does.

**It does not. The 21 µs reading is a bracket in a cold audited forward, and the steady reading is
2.8 µs a launch.** The term was never worth the 1.0 ms/token the ×48/14 extrapolation claims: the
steady cost is **0.133 ms/token (0.58 % of the 22.79 ms step)**. No arithmetic code lands; the
instrument now says which forward it is holding so the table cannot be read this way again.

## 1. The two audits, same tree, same burst, same command

`INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=1` over
`perfbench --scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6
--warmup 1` (whole-box lock, 4 cards, 16-id prompt, rank 0 = 14 layers). Only `_SKIP` differs.

| audit | `_SKIP` | launches | sampled | forward wall | **share of wall** | `moe_silu_mul` | shared `gemv_q8_pair_f32x` | shared `gemv_q8_rows_f32x` |
|---|---:|---:|---:|---:|---:|---|---|---|
| **cold** (the reported reading) | 40 | 403 | 7.1291 ms | **21.6353 ms** | **33.0 %** | 14 × **20.1 µs = 0.2808 ms (3.94 %)** | 35.6 µs | 27.8 µs |
| **steady** | 300 | 406 | 6.4071 ms | **7.2116 ms** | **88.8 %** | 14 × **2.8 µs = 0.0387 ms (0.60 %)** | 16.6 µs | 7.2-7.8 µs |

Four `_SKIP=40` runs reproduce the cold table (`7.1291/21.6353`, `7.1317/21.7311`,
`7.1420/22.4698`, and `7.1420/22.4698` again on the guarded build — 33.0 / 32.8 / 31.8 %), so the
reading is stable, and stable is not the same as steady.

**The same audited forward disagrees with itself 9×.** With `INFERNO_KERNEL_AUDIT_ORDER=140`, the
cold forward's per-layer `moe_silu_mul` (grid 3x1x1, block 256x1x1, identical shape, identical
work, 7.7 KB):

| layer of the audited forward | shared gate/up | `moe_silu_mul` | shared down |
|---|---:|---:|---:|
| 0 | 18.8 µs | **3.1 µs** | 7.1 µs |
| 1 | 38.1 µs | **4.2 µs** | 29.8 µs |
| 2 | 42.5 µs | **27.6 µs** | 32.5 µs |
| 3 | 41.4 µs | **27.2 µs** | 27.3 µs |

A kernel's device time cannot move 9× on identical operands. The three shared launches are the
first launches after the layer's `route_ids` readback, which drains the compute stream: they are
the only launches in the layer whose bracket can span a device-idle window, which is what an event
pair does when the host is what the device is waiting for.

## 2. Why `_SKIP=40` is not steady on this tree

`INFERNO_HOST_GAP=1` on the same command prints one line per forward; on rank 0 the tier's
`prepare` column is **nonzero for forwards 1..64** of the first burst (1287, 979, 898, 873, 1233,
509, 377, 611, 606, 660, 756, … 39, 50, 23, then 0 from forward 65 = step 1 of sample 1). The
warm-up burst is a whole 64-step burst on this tree; W2-E saw the tier warm in **8** forwards on
`3419c6c`, which is why `_SKIP=40` was steady there and is cold here. `_SKIP` counts **every
rank's** forward, so 40 is step 10 — inside the burst that is still filling.

The forward `_SKIP=40` records says so itself, in the same forward's host-gap line
(`INFERNO_HOST_GAP=1` alongside the audit):

```
host gap rank=0 layers=14 first_us=648 (pump 0, plan 0, prepare 642, shared 7)
  after_us=33 (table 4, copies 4, routed 4, note 11, gather 0, combine 1)
  moe_us=682 layer_us=885 route_us=638
kernel audit total: 403 launches ... sampled 7.1317 ms ... in a 21.7311 ms forward (32.8 %)
```

`prepare 642` of `first_us 648`: **99 % of that forward's exposed window is the tier blocking the
host**, and `layer_us 885` is 5.6× the steady 157 µs. The same 5.6-7× is what the shared expert's
bracket inflates by (20.1 against 2.8 µs).

## 3. The real step: the host is ahead, so the silu costs its floor

Steady forwards, `INFERNO_HOST_GAP=1`, rank 0, 14 layers (mean over the rank's layers):

```
host gap rank=0 layers=14 first_us=6 (pump 0, plan 0, prepare 0, shared 7)
  after_us=35 (table 1, copies 4, routed 5, note 13, gather 0, combine 2)
  moe_us=42 layer_us=157 route_us=286 sel_us=6 sel_layers=3
```

* the whole exposed window is **6-7 µs/layer**, and all of it is the shared expert's three launch
  calls (`shared 7` — 2 µs a launch, the driver's `cuLaunchKernel`);
* the 35 µs of host work after it is **not exposed**: `route_us=286` says the device had 286 µs of
  queued work at the readback, and the shared expert's device work (26.6 µs) plus the routed pair
  (46.6 + 26.7 µs) is still queued while the host issues the rest;
* `layer_us=157` against a 447 µs layer wall (6.26 ms / 14) — the host is ~290 µs ahead per layer.

So in a real step the shared `moe_silu_mul` is **2.8 µs of device time at the launch floor**
(`model_cast_f32_bf16` 2.8 µs, `model_record_finite` 3.2 µs, `model_inject` 3.2 µs in the same
table) and 0 µs of exposed host time. W2-E's 2.8 µs on 28 launches (3419c6c) and W2-C's "artifact"
call both stand; K4's 27 µs on layers 1-13 is exactly the cold forward reproduced here.

## 4. The corrected steady audit, rank 0 = 14 layers (6.4071 ms of a 7.2116 ms forward)

| family | launches | ms | each | share |
|---|---:|---:|---:|---:|
| `gemv_q8_rows` (GDN in/out) | 33 | 1.8553 | 56.2 µs | **28.96 %** |
| `gemv_nvfp4_f32_split_grouped_gate_up` (routed gate/up+silu, W2-C) | 14 | 0.6521 | 46.6 µs | 10.18 % |
| `ew_hyper_up_bf16` | 28 | 0.5917 | 21.1 µs | 9.24 % |
| `ew_hyper_down_bf16` | 28 | 0.5101 | 18.2 µs | 7.96 % |
| `gemv_nvfp4_f32_split_grouped` (routed down) | 14 | 0.3743 | 26.7 µs | 5.84 % |
| `gemv_q8_pair_f32x` (14 shared gate/up + 3 o_proj) | 17 | 0.2730 | 16.1 µs | 4.26 % |
| `gemv_q8_qsplit_f32x` | 3 | 0.2616 | 87.2 µs | 4.08 % |
| `gemv_q8_rows_f32x` (14 shared down + 3 o_proj) | 17 | 0.2569 | 15.1 µs | 4.01 % |
| `moe_dense_f32_gemm_row_staged` (router) | 14 | 0.1842 | 13.2 µs | 2.87 % |
| `gdn_decode_reg_state` | 11 | 0.1755 | 16.0 µs | 2.74 % |
| `ple_project_bf16` | 2 | 0.1474 | 73.7 µs | 2.30 % |
| `ew_hyper_norm_bf16` | 28 | 0.1243 | 4.4 µs | 1.94 % |
| `moe_router_topk` | 14 | 0.1083 | 7.7 µs | 1.69 % |
| `model_moe_combine` (striped, W2-C) | 14 | 0.0793 | 5.7 µs | 1.24 % |
| `moe_silu_mul` (shared) | 14 | **0.0387** | **2.8 µs** | **0.60 %** |
| the other 155 launches, 24 families (largest: `gemv_bf16_rows` 11 × 9.7 µs = 0.107, `model_inject` 28 × 3.2 µs = 0.091, `attn_prefill` 3 × 30.3 µs = 0.091, `moe_convert_f32_rows` 15 × 4.5 µs = 0.067, `model_cast_f32_bf16` 23 × 2.8 µs = 0.064) | 155 | **0.7743** | 5.0 µs | 12.1 % |

The cold table overstated the shared expert 3× (pair 35.6 → 16.6 µs, down 27.8 → 7.2 µs, silu
20.1 → 2.8 µs) and the routed family by 1.2-1.4×, while `gemv_q8_rows` and the hyper pair were
essentially unchanged — which is why the *ranking* of the two tables differs and only the steady
one is quotable. (The 403/406 launch difference is three `indexer_pool_blocks` launches in the
steady forward; unexamined, outside this lane.)

## 5. The priced residual: no fusion lands

| item | each | per token (48 layers) | share of 22.79 ms |
|---|---:|---:|---:|
| shared `moe_silu_mul` device time | 2.8 µs | **0.133 ms** | 0.58 % |
| of which a fuse into `gemv_q8_pair_f32x` (W2-C's move) could remove: the launch itself plus one of the exposed window's three launch calls | ~5 µs | **≤ 0.24 ms** | ≤ 1.05 % |

The lane's target was −0.5 to −1.0 ms/token and the campaign's remaining gap to 20 ms/token is
2.8 ms, so rule 44's bar is ~0.28 ms. The upper bound is **below the bar**, it is a launch-count
hill-climb (`gemv_q8_pair_f32x` is also 16.6 µs = 198 GB/s for 3.28 MB, four times the silu, and
`gemv_q8_rows` at 56.2 µs × 33 is 29 % of the sampled device time), and it is not landed. If the
orchestrator wants the launch count down later it is the same epilogue W2-C wrote for the routed
path plus its word-identity test, and the gate is the digest + ids + wall.

## 6. The instrument guard (the only code that lands)

`core/src/hw/kernel_audit.zig`: `deviceShare(sampled_ns, stride, forward_ns)` (pure, extracted from
the percentage the total line already printed) and a printed line when the recorded forward's
device share is below `device_share_floor = 0.60`:

```
kernel audit: this forward spent only 31.8 % of its wall in these launches; the rest is exposed
fetch and host blocking (a cold step: the tier's `prepare` holds the host 0.2-1.6 ms a layer while
its slabs are in flight), so a launch-floor row below reads its bracket and not its kernel time -
a steady step reads ~85-90 %
```

Print-only, after the existing total line (whose text is unchanged, so nothing that greps it
breaks), in an env-gated instrument that is off by default. Test `the device share flags a cold
forward and passes a steady one` pins the two measured forwards (7.13/21.6 and 6.41/7.21), the
stride extrapolation and the zero-wall case.

## 7. How not to re-read the trap

1. Read the **share** on the `kernel audit total` line before the family rows. Below ~85 % the
   forward is host/fetch paced and every launch-floor row is a bracket.
2. Cross-check with `INFERNO_HOST_GAP=1`: `prepare 0` and `layer_us ≈ 155` are what steady looks
   like on this tree; `prepare 600-1300`, `layer_us 850-1560` is the cold burst.
3. `_SKIP=40` is **not** a steady skip on this tree (`--warmup 1`): the tier fills over the whole
   first burst, so the steady forward is past `_SKIP=256` (step 1 of sample 1 — `_SKIP=300` was
   used here).
4. `INFERNO_KERNEL_AUDIT_ORDER=N` prints the sequence: a family whose per-layer readings spread
   5-10× inside one forward is a bracket, not a kernel.

## 8. Runs behind this note

| run | command | result |
|---|---|---|
| cold audit ×4 | `INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=1 INFERNO_KERNEL_AUDIT_SKIP=40` + the decode burst | 403 launches, 7.13-7.14 ms of 21.6-22.5 ms (31.8-33.0 %), `moe_silu_mul` 19.9-20.1 µs |
| steady audit | same, `_SKIP=300` | 406 launches, 6.4071 ms of 7.2116 ms (88.8 %), `moe_silu_mul` 2.8 µs |
| order dump | `_SKIP=40 _ORDER=140` | per-layer silu 3.1 / 4.2 / 27.6 / 27.2 µs in one forward |
| host gap | `INFERNO_HOST_GAP=1` | steady `first_us 6-7 (shared 7)`, `layer_us 157`, `route_us 286`; cold `prepare 642`, `layer_us 885` |
| wall control in the same box state | `--scenario decode --steps 64 --samples 6 --warmup 1` | **1,461.094 ms median (p10 1,460.135 / p90 1,467.388) = 22.83 ms/token** against the recorded 1,458.695 / 22.79 (0.16 %), host-gap run |

## 9. Gates

| gate | result |
|---|---|
| `zig fmt --check core/src core/build.zig` | clean |
| `zig build -Doptimize=ReleaseSafe` | builds |
| prefill digest (`INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release --test real_determinism`, 16:47) | **`0fbd2d6b82aea526` ×2** (56.8 s / 44.7 s forwards), 0 of 248,320 logits differ, test ok |
| 64-step decode ids, `INFERNO_DECODE_IDS=1`, control (change stashed, rebuilt) against this commit | **ids 0..63 identical** on all 7 bursts of each build (`279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,198,248045,846,…`); the 65th id alternates `198`/`248046` inside *each* binary's own bursts, the known non-gate K2 recorded (`k2-dense-q8-gemv-2026-12-17.md`) |
| `tools/lane-gate.sh` (fast, 17:07, whole-box lock) | **passed** — fmt, core build, device-free shard 51.0 s, **quad-rank group 115.9 s**, cargo fmt/clippy/build |
| cold audit on the guarded build | prints the new line (31.8 %); `moe_silu_mul` 19.9 µs as before |
| steady audit on the guarded build | §1; the guard is silent at 88.8 % |
| decode burst wall after (`--scenario decode --steps 64 --samples 6 --warmup 1`, 17:04) | **median 1,467.523 ms** (p10 1,460.172 / p90 1,489.315) = 22.93 ms/token against the recorded 1,458.695 / 22.79 — **+0.6 %**, on a box at load 4.75 with other lanes queued; the change is print-only in an off-by-default instrument and the digest and ids above are byte-identical, so nothing here is a wall claim |

## 10. Files

* `core/src/hw/kernel_audit.zig` — `deviceShare`, `device_share_floor`, the cold-forward line, the
  test.
* this note.
