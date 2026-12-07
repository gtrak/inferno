# Plan to 2,000 t/s single-card (from 394), 2026-12-07

Baseline: `c013f0d`, **2.541 ms/token = 394 t/s**, KLD 0.05462 (inside basalt's 0.05568),
chunk 4,096, empty environment. Card 0 runs at **63.5 % SM utilisation**; cards 1–3 idle
(recorded in `night-round2-summary.md`).

Neither aim needs FP4. Every number below is a saving in the *device* board measured by
`INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=4096` at chunk 4,096 — 6,392 ms of
sampled device time in a 12,935 ms instrumented forward, **36,421 launches per chunk**.

## CORRECTION (2026-12-07): the wall is kernel-bound, not host-bound

R1 measured the seam before writing the change and refuted the premise behind it. Three
independent numbers, same tree, chunk 4,096:

1. **`copy 2-3 us/layer`** - the D2H *issue* is free. The 69.6 ms is entirely
   `cuStreamSynchronize`.
2. **`sync 69.6 ms < device span 213.4 ms` on 47 of 48 layers** - the host never catches the GPU
   at that readback; the wait happens *inside* device execution.
3. **NVML: SM residency 99.4 % [98.9, 99.6], gpu busy 10.378 s of a 10.444 s wall** - total device
   idle over the forward is **<= ~0.1 s (1.1 %)**.

So the 3,334.6 ms of host block is **fully overlapped**, and the "48 % non-device" figure in the
previous revision of this file is **withdrawn**: it came from counting only *recorded kernel time*
(6,392 ms) against the wall, which is not the same as device busy time.

**And the "63.5 % SM-busy" reading was mine, and it was wrong.** `utilization.gpu` / issue-slot
occupancy at 63.5 % with **99.4 % residency** means the kernels are **memory- and latency-bound**,
not host-starved: the SM has a kernel resident but is not issuing every cycle. That is a different
disease with a different cure - bytes per FLOP, tile reuse, warps per block - and no amount of host
reordering touches it.

### So the board stands as measured, and the levers are the kernels

| family | us/token | measured rate | ceiling | headroom |
|---|---:|---|---|---|
| `moe_grouped_dequant_hmma` | 294 | 10.4 TF | 18.1 bf16 | 1.7x |
| `ew_hyper_mma_bf16` | 241 | 5.8 TF of `mma` | 18.1 | 2-3x |
| **`gdn_prefill`** | **214** | **0.93 TF = 3.9 % of FFMA** | 23.7 (or HMMA) | **3-6x** |
| `attn_prefill_mma` | 115 | 3,072 launches | - | 1.5-2x |
| `gemv_q8_rows_mma_staged` | 110 | 10.4 TF at the pure shape | 18.1 | 1.7x |
| 11 smaller families | ~176 | mixed | - | 1.5-3x |

### Ladder (revised, kernel-bound)

| rung | target | what lands |
|---|---|---|
| **R1** | ~~394 -> 579~~ **closed** | route readback: measured fully overlapped, nothing to recover |
| **R2** | 394 -> **~460** | gdn FFMA -> HMMA (-214 -> ~80) and hyper to 12+ TF (-241 -> ~120) |
| **R3** | 460 -> **~600** | expert to 80 % of ceiling (-84), attention grouped (-60), dense to price (-40) |
| **R4** | 600 -> **~800** | the 11 small families + `moe_convert_f32`'s 16,396 launches |
| **R5** | 800 -> **2,000** | memory traffic per FLOP: tile reuse, chunk 16,384, occupancy 63.5 % -> 90 % |

## What would falsify this plan

- If hyper cannot exceed ~8 TF because the hi/lo split doubles the MACs, R1 lands lower and
  R2 has to carry it.
- If card 0's 63.5 % is a **serial-dependency** limit (route readback per layer) rather than
  occupancy, then launch folding is not enough and the per-layer round-trip has to go —
  that is the one structural change with no measured pilot yet.
- If chunk 16,384 is refused by the state carve and KV rather than the MoE buffers, R4's
  amortisation is smaller than expected.
