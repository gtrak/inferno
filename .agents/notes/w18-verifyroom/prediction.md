# W18-VERIFYROOM prediction (written before the first lock, rule 14)

State: trunk 68010cd (lane/w18-verifyroom), B adaptive projected 100.76 t/s
(R 28.532 ms, T 2.875; W17-SERVED4 100.35 + W18-FIXED2 + W18-BASEROOM).
Bar: basalt 101.8–102.7 t/s → R 28.00–28.24 ms → ΔR −0.29…−0.54 ms/round.

## Fresh tokens=3 verify forward table (control 68010cd)

The recorded forward is mtp_verify k=2 STEPS=96 (#99, tokens=3, 48 layers,
device route, 0 cold fetches, 4-rank sum, event-pair bracket 2.85 us/launch).

1. Launches ~1,208; recorded device sum 28.30–28.45 ms (bracket ~3.44 ms →
   net ~24.9–25.0 ms); the 4-rank sum double-counts the parallel banded head
   (4 x ~0.38 ms, wall share ~0.38) — table notes it.
2. Reproduces W18-FIXED2's session-2 arm table within ±0.10 ms a family:
   `moe_route_resolve` ~0.18 ms recorded (already fixed); `gemv_q8_rows_shared_f16`
   ~5.93–6.00 ms recorded (gated prefetch expected −0.07…−0.11 ms).
3. Room (net vs 474.3 GB/s byte floor), largest first:
   - `gemv_q8_rows_shared_f16` net ~5.6–5.7 vs 4.651 → room ~0.95–1.05 ms
     (81–83 % of ceiling; 108 launches; 2,205.9 MB weight, read once).
   - `ew_hyper_up_bf16_rows_streams4` net ~2.20 vs 1.340 → room ~0.86 ms
     (61 % ceiling; 97 launches; 635.7 MB read once).
   - `gemv_q8_rows_f32x_f16` net ~1.37–1.40 vs 0.599 ideal → room ~0.77 ms
     at weight-once (60 launches; f32x rows kernel reads the matrix per row:
     3x traffic; actual DRAM < 3x via L2).
   - `gdn_decode_reg_state_rows` net ~1.21 vs 0.478 → room ~0.73 ms
     (serial 3-token recurrence; W15-GDNROW measured ~0.27 ms/row).
   - `ew_hyper_down_bf16_rows3` net ~1.84 vs 1.340 → room ~0.50 ms (73 %).
   - `gemv_q8_pair_f32x_rows_split_f16` net ~0.74 vs 0.352 → room ~0.39 ms
     (47 %; 48 launches; 167.0 MB).
   - `moe_router_rows_topk` net ~0.62 vs 0.265 → room ~0.36 ms (42 %).
   - `gemv_nvfp4_f32_split_grouped_gate_up_rows` net ~4.50 vs 4.17 (experts
     sum 1,074 in the recorded forward) → room ~0.33 ms (92 %).
   - `gemv_nvfp4_f32_split_grouped_rows` net ~2.36 vs 2.09 → room ~0.27 ms.
   - `attn_prefill_row` net ~0.25 (rows 3 at ~100 tokens context).
4. Addressable item chosen after the table by rule 44 (biggest room, bit-
   identical mechanism named): candidates are the weight-once / activation
   re-read family (`gemv_q8_rows_shared_f16` kRows/rows-per-lane; f32x rows
   shared band; pair rows split) and the hyper rows kernels (occupancy /
   activation re-read). Predicted B: a 0.4–0.7 ms verify device saving that
   transfers 1:1 to the wall reaches 101.8–102.9 t/s.
