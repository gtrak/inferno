# decode route audit — the host route readback is NOT on the critical path (D1 stopped)

Lane slot-17, 2026-12-17, tree `27ade8e` (main HEAD). **D1 is stopped before any code was
written.** `DECODE-CAMPAIGN-2026-12-17.md` §1 priced the per-layer `route_ids` D2H as
"18.0 ms/token (55 % of the step), device-side route consumption → ~14.5 ms/token". Both halves
of that premise are refuted by measurement on this tree.

## 1. The refutation — a route audit at steady state

`INFERNO_ROUTE_AUDIT=1 perfbench --scenario decode --dense-mode layer-split --context 4096
--steps 16 --samples 6 --warmup 1` (orchestrator measurement on `27ade8e`, 16-id prompt,
whole-box lock):

| rank | layers | copy | sync (host wait) | device span (per layer) | sync shorter than the span |
|---:|---:|---:|---:|---:|---|
| 0 | 14 | **2 µs/layer** | 389 µs/layer [min 154, max 482] | 562 µs/layer [min 560, max 771] | **13 of 14** |
| 1 | 12 | — | 363 µs/layer | 532 µs/layer | **11 of 12** |
| 2 | 10 | — | 346 µs/layer | 537 µs/layer | **9 of 10** |
| 3 | 12 | — | 366 µs/layer | 540 µs/layer | **11 of 12** |

The copy itself is 2 µs. The ~390 µs "wait" is the device reaching the copy: when the host issues
it, the device still has ~390 µs of work queued ahead of it (the layer's dense projections, which
are queued before the router and the copy). `RouteAudit`'s own print says the same thing — the
sync is *shorter* than the layer's device span on 13 + 11 + 9 + 11 = 44 of 48 layers, i.e. the
host is ahead: by the time the ids land, the layer's next work is already queued behind it.
**The GPU never waits on the host's readback round trip, so removing it cannot move the wall.**

The 18.0 ms/token of `decode-mtp-2026-12-16.md` §1.1 and its 55 % share are withdrawn: those were
measured on the old tree (before the decode Q8 `q_proj` one-launch split, `98775c8`), and the
"readback" term was `RouteAudit`'s `wait_ns` — device time spent executing queued kernels, not
host-blocked time. The step's own per-layer device span on today's tree is 532-562 µs, so
~540-560 µs × 48 layers = **26.1 ms of the 32.5 ms step is device work** (the four ranks' stage
walls sum to 8.52 + 7.04 + 6.03 + 7.15 = 28.74 ms, the 2.6 ms difference being hop waits and the
per-rank argmax/overheads), plus the 3.79 ms host relay between steps. The host is hidden inside
the device's own queue.

## 2. Where the 32.5 ms/token actually goes — 1-token decode kernel audit, rank 0

`INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=1 INFERNO_KERNEL_AUDIT_SKIP=4` (orchestrator
measurement on `27ade8e`, rank 0, **475 launches, sampled 9.55 ms** of rank 0's stage):

| kernel (family) | device ms | share of sampled |
|---|---:|---:|
| `gemv_nvfp4_f32_split_grouped` (10 routed experts × 3 projections) | **2.15** | **22.5 %** |
| `gemv_q8_rows` (GDN in/out projections) | 1.84 | 19.3 % |
| `ew_hyper_up_bf16` | 0.89 | 9.4 % |
| `ew_hyper_down_bf16` | 0.60 | 6.2 % |
| `gemv_q8_pair_f32x` (k/v pair, shared expert gate/up) | 0.56 | 5.9 % |
| `gemv_q8_rows_f32x` (indexed q/k/v/o) | 0.52 | 5.5 % |
| `moe_dense_f32_gemm_row` (router logits) | 0.48 | 5.1 % |
| `moe_silu_mul` | 0.35 | 3.7 % |
| `gdn_decode` | 0.31 | 3.2 % |
| `gemv_q8_qsplit_f32x` (q_proj, one launch) | 0.26 | 2.7 % |
| `indexer_project` | 0.19 | 2.0 % |
| `ple_project` | 0.16 | 1.7 % |
| `model_moe_combine` | 0.14 | 1.5 % |
| `moe_convert_f32_rows` | 0.14 | 1.5 % |
| `ew_hyper_norm_bf16` | 0.11 | 1.2 % |
| `moe_router_topk` | 0.11 | 1.2 % |
| `model_inject` | 0.10 | 1.0 % |

## 3. Conclusion

**Decode is device-bound, per layer.** The step is 48 layers × ~540-560 µs of device work =
26.1 ms, plus the 3.79 ms host relay between steps; the per-layer host route readback is fully
hidden in the device queue (copy 2 µs, sync shorter than the span on 44 of 48 layers). D1's
18 ms/token is not a term and no device-side route path is built; the route-audit numbers stand
as the record that the term is absent.

What the table says the next item should price: the routed-expert GEMV family is now the largest
device term on rank 0 (2.15 ms of 9.55 ms, 22.5 % — 10 experts × 3 projections through
`gemv_nvfp4_f32_split_grouped` at the measured ~180 GB/s), with the Q8 dense family second
(`gemv_q8_rows` 1.84 + `gemv_q8_pair_f32x` 0.56 + `gemv_q8_rows_f32x` 0.52 + `gemv_q8_qsplit_f32x`
0.26 = 3.18 ms, 33.3 %) and the BF16 hyper-connection pair third (1.49 ms, 15.6 %).

## 4. Validated while scoping D1 (for whoever revisits a device-side route path)

The device path itself was small (a 10-thread schedule kernel writing the same 30
`GemvF32Group` records from `moe_indices` + a device slab directory, then the same
`gemv_nvfp4_f32_split_grouped` ×2 + `moe_silu_mul` + down launches — bit-identical arithmetic).
What blocks a device-side route for real is residency, not the kernel:

- the weight pointers come from the tier's residency map (`SwapSet.device_slot_of_slab`, host
  state) via `provider.slab()` → `residentSlot` + `slotBuffer`; the map changes only inside
  `prepare`, which takes the host-known route;
- a rank cannot hold its whole slab scope resident at the decode plan
  (`/tmp/dec-base-0517.log`, the 11:11 baseline): rank 0 7,168 slabs vs 480 hot + 4,646 pool slots
  (2,042 = 28.5 % never resident), rank 1 849 (13.8 %), rank 3 1,113 (18.1 %), only rank 2
  (10 layers = 5,120) fits. 17.0 GB of experts on a 16.3 GB card. So "the layer's 512 experts are
  all resident" is false for every layer on ranks 0/1/3, and a pinned host mirror of the
  non-resident slabs is 11-22 GB of pinned DDR4 on a 60 GB box.

None of this is needed for D1 — it is recorded so a future device-side route proposal starts from
the residency fact instead of re-deriving it.
