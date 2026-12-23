# QUEUE-structural — raw structural fixes after the ncu profile (2026-12-23)

Source: W21-RAWPROF (`40a1967`) counter matrix. Raw step today: fixture conv off/raw **20.15 ms / 49.62 t/s**
(prose ~20.7, struct 21.70); basalt raw 16.6 ms / 60.3 t/s. Big memory kernels are at the roof
(q8 rows 89.7 % DRAM, qsplit 91.6 %, nvfp4 85.6/83.0 %, q8 f32x 81.5 %). The recoverable room is in the
low-roof small kernels (roof gaps, nominal) and the launch/ramp floor. One worker slot, desktop model,
one GPU lock; each item is bit-identical unless stated, gated by digest `dc85c99fe0092e4d` x2 + 64-step ids
+ paired perfbench decode + fixture conv/struct off/raw.

Queue after **W21-DEFAULTS** (running, slot-16).

## R1 — hyper-down split/occupancy (`ew_hyper_down_bf16`) — nominal 0.64 ms
- ncu: 20.77 us, 6.71 MB, **66.3 % DRAM**, achieved occ **18.67 %**, grid 324x1 x 32 threads (1 warp a block).
  Byte floor at 474 GB/s = 14.16 us -> 6.6 us/launch x 97 launches.
- Fix: raise parallelism per weight read — more blocks/warps per output tile with a small shared/final
  reduction (or 2-4 warps a block split along k), keeping the accumulation order integer-equivalent
  (bf16/f32 add order matters: prove bit-identity with the hyper oracle tests + digest).
- Target: <= ~15-16 us/launch -> -0.4..-0.6 ms/token. Gate: bit-identity (digest x2, ids, hyper tests),
  paired perfbench decode, fixture conv/struct off/raw.

## R2 — router barrier (`moe_router_row_topk`) — nominal 0.49 ms
- ncu: 15.78 us, 2.66 MB, **34.5 % DRAM**, occ 14.5 %, dominant stall **CTA barrier 48.6 %**; grid 64x1 x 128.
- 48 launches = 0.72 ms/token. Fix: remove/reduce the block-wide barrier in the top-k reduction (warp-level
  shuffle reduction + one shared combine instead of full CTA syncs, or restructure the two-phase topk).
  Bit-identity of top-k ids/index order must hold (ties!); if semantics change -> paired KLD T=66 arm.
- Target: <= ~10-11 us/launch -> -0.2..-0.45 ms/token.

## R3 — q8 pair occupancy (`gemv_q8_pair_f32x_f16`) — nominal ~0.5 ms
- ncu: 11.65-13.09 us, 2.8-3.5 MB, **49-55 % DRAM**, occ 16-18 %; grid 16x2 / 20x2 x 256 threads.
- 60 launches = 0.79 ms/token. Fix: more blocks (1-2 rows a block instead of a block covering many rows)
  to lift occupancy/roofline; bit-identical.

## R4 — hyper-up (`ew_hyper_up_bf16_streams4`) — nominal 0.49 ms
- ncu: 18.98 us, 6.62 MB, **71.6 % DRAM**, occ 73 %, 97 launches. Try raising roof (vector width /
  stream count keep 4-way?) or lowering occupancy limit; bit-identical, digest-gated.

## R5 — gdn reg-state (`gdn_decode_reg_state`) — nominal ~0.3 ms
- ncu: 16.03 us, 3.28 MB, **42 % DRAM**, occ 11.1 %, grid 48x1 x 128; 36 launches = 0.56 ms/token.
  Tail on 36 SMs (48 blocks); try more blocks per layer-state or lighter register use. Bit-identical.

## Out of scope here (other mechanisms)
- Launch floor/graph: measured in situ PDL -0.193 ms, graph -0.142 (below bar); 1,071 launches vs basalt ~225 PDL.
- Byte levers: hc8 down is within KLD (0.05522) but measured raw +2.2 % / A draft acceptance -23 % (W19-HC8FLIP, not merged).
- Verify rows: marginal 4.78 ms/row (NVFP4 rows 2.0, q8 rows 0.64) — needs a new design (weight-slab
  reuse/scheduling) with its own prediction + SASS gate (decode-reuse refuted, `6b7d1af`).
