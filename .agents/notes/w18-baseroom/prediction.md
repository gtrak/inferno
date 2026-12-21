# W18-BASEROOM — pre-lock prediction (rule 14)

Lane W18-BASEROOM (slot-20), branch `lane/w18-baseroom` off trunk `4c607b6` (2026-12-21).
State inherited: B 100.35 t/s adaptive (W17-SERVED4 on a4aed17); basalt served prose
101.8–102.7 -> B needs ΔR -0.41..-0.65 ms/round; a device ms saved in the base 1-row
step lands in the verify rounds too (V1/V2 include the base per-row work).

## 1. Fresh in-situ room table (trunk 4c607b6), prediction

Instrument: `INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=1 INFERNO_KERNEL_AUDIT_SKIP=300`
on `perfbench --scenario decode --dense-mode layer-split --context 4096 --steps 64
--samples 6 --warmup 1`, parsed with W14-RAWBASE's correction (net = recorded - n * 2.85 us,
head band one bracket; MB budget as W14: dense q8 f16 scale 1.0625 B/param, routed nvfp4
0.5625, bf16 2; 474.3 GB/s ceiling).

Predictions (from trunk 25dce60 -> W14 arm 18.8976 ms/token; the merged W15-W17 lanes changed
only rows/draft/scheduler paths, not the 1-row kernels):
1. 1,083 launches, 100 % coverage; recorded device sum 19.55-19.65 ms; instrumented forward
   21.5-21.6 ms; clean burst median 1,208-1,211 ms/64 = 18.88-18.93 ms/token.
2. Net kernel 16.35-16.70 ms; dense budget 6,369.7 MB -> 13.430 ms floor; in-kernel room
   2.92-3.26 ms; net rate 381-390 GB/s (80-82 %).
3. Every family reproduces W14-RAWBASE's arm audit within +-0.08 ms. The two largest rooms
   stay `gemv_q8_rows_f16` (~0.38-0.45, qkv/out/z) and `ew_hyper_up_bf16` (~0.38-0.46);
   next tier `moe_router_row_topk` (~0.25-0.32), `gemv_q8_pair_f32x_f16` (~0.15-0.22),
   `gemv_bf16_rows_split` (~0.18-0.24), `ew_hyper_down_bf16` (~0.16-0.22),
   `ew_hyper_norm_bf16` (~0.14-0.18), `model_moe_combine` (~0.14-0.19),
   `gemv_q8_rows_f32x_f16` (~0.12-0.17), `attn_prefill_row` (~0.11-0.15).

## 2. Mechanism hypotheses to screen (chosen after the table; bit-identical only)

H1 `ew_hyper_up_bf16` occupancy: ptxas at trunk `4c607b6` reports **80 registers, 0 spills**
for the 128-thread launch (4 warps/block) = 6 blocks/SM = 24 warps/SM (37.5 % occupancy),
640 blocks -> ~3 waves. The entry inlines 4 stream-count branches (`Streams = 1/2/4/8`);
the worst case sets the register count. W17-HYPERDOWN showed a multi-branch entry costs
2.8-3.5 us/launch in its family. Hypothesis: single-stream-count entries (streams=4) drop
regs to <=48 -> >=10 blocks/SM (>=40 warps/SM) and the in-situ excess (18.19 net vs 16.21
isolated vs 15.06 read floor) shrinks.
Prediction if screened: isolated 16.2 -> 15.2-15.6 us; in-situ net 18.2 -> 16.3-17.0 us
(worth -0.12..-0.18 ms/token alone). Combined with H2/H3 to reach the >= 0.3 ms lane bar.

H2 `gemv_q8_rows_f16` launch count: the family's room is dominated by the per-launch ramp
(W7-Q8 fit: 463 GB/s + 5.7 us/launch recorded, 2.85 bracket -> ~2.9 us true ramp; 108
launches -> ~0.31 ms). qkv (n=10240) and z (n=6144) are independent reads of the same
activation plane text; fusing them into one launch (per-block matrix select, same rows,
same kernel body) removes 36 launches -> predicted -0.08..-0.11 ms/token. Note: in the
decode form `projectGdnQkvZ` returns false for tokens == 1 (staged MMA needs tokens >=
16), so qkv and z are two separate `gemv_q8_rows` launches.
Prediction: paired burst -0.08..-0.12 ms/token (bit-identical structural test).

H3 smaller shapes with real bytes: `gemv_bf16_rows` (GDN a+b, 70 GB/s, 0.215 room; W14
left prefetch/unroll untried), `gemv_q8_pair_f32x_f16` (327 GB/s, room 0.190; split grid at
n=640 measured 1.17x at rows 1 in W16-PAIRSPLIT's bench but was only wired for rows 2..),
`moe_router_row_topk` (226.8 GB/s, room 0.290; 65 regs, 128 B stack; 2,560-deep ordered
FMA chain + 64 blocks / 8 columns).

Decision after the fresh table: pick the biggest addressable item(s) >= ~0.2 ms each,
combined >= 0.3 ms/token; verify with paired decode burst (C-A-C-A-C-A) and mtp_verify
k=1/2/4 walls; all gates in the brief (digest dc85c99fe0092e4d x2, 64-step ids, mtp_verify
k=3 guard bands PASS, kernel bit-identity tests, test-cpu, host lib).
