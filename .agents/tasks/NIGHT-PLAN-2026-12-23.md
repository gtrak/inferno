# NIGHT-PLAN — beat basalt tonight (2026-12-23 04:00 UTC)

State at 04:00: split-K rows==1 attention is in `lane/w21-splitattn` (KLD T=1: fold 0.05478 -> split 0.05438,
CI includes 0; conv off/raw 47.71 -> **49.62 t/s**; struct 40.40 -> **46.15 t/s**; default ON, tests/T=66
cross-check in flight). Target is basalt's measured production bar:
raw **60.3 / 60.6 / 60.3 t/s** (16.6 ms) and spec-8 **104.52 / 102.72 / 161.05 t/s** (conv / prose / struct).

## The two remaining terms (measured)

1. **Assisted (bigger, faster to fix): the multi-row verify is not amortised.**
   `auto` on merged trunk (W21-FIXTURES2): conv 28.87 (accept 0.562, T 1.70, round 58.9 ms, verify 52.7),
   prose 30.88 (T 1.66, verify 47.7), struct 37.16 (~T 3.7). A verify round costs **~31-34 ms per verified
   row against ~21 ms for a whole unassisted step**. Known bad mechanism (rule 39): the rows>1 attention
   runs the **union** of every row's selection masked down (8,803 keys vs ~2,049 per row — 83 % wasted
   arithmetic; basalt compacts per row and runs dense), and every other rows>1 kernel is ~linear in rows.
   The rows==1 split-K kernel is **37 us a launch**; the union-masked multi-row path is the wall.
2. **Raw (harder): ~3.5 ms (conv 20.15 vs 16.6) / ~5.1 ms (struct 21.70 vs 16.6).**
   One-walk device split (past ~950, audited): gemv_q8_rows_f16 5.38 ms (108 x 49.8 us),
   attention (now ~0.5 ms with split-K), hyper up+down+norm 4.05 ms (291 launches),
   nvfp4 MoE gate_up+down 3.35 ms, other q8 rows 3.34 ms, router 0.70, gdn reg 0.56, combine 0.32,
   silu 0.30. Bytes floor 13.88 ms @ 474 GB/s (6.76 GB/token) vs basalt's 13.77; our step is 71 % of the
   ceiling vs basalt ~84 % -> the room is the launch/ramp floor (non-byte ~6.2 ms vs their ~1.5-2.3).

## Lanes (one worker slot, desktop model; one GPU lock at a time)

### LANE V — verify attention (start immediately after splitattn closes)
1. Measure first: `INFERNO_KERNEL_AUDIT=1` on a k=4 and k=8 verify window at past ~565 and ~3,700
   (fixture conv/struct auto cells, audit dump on the verify forward) -> per-family cost by rows.
   Prediction to write down (rule 14): attention is >= 60 % of the per-row verify excess.
2. Fix if so: replace the union-masked multi-row attention with **per-row compacted attention**:
   per-row gather of that row's selected keys (the selection is already per row) + the split-K kernel
   per row (or a rows-batched variant that loops rows inside one launch). Keep the 1-ulp/quality gate:
   paired T=1 KLD if arithmetic changes; fixture cells + ids.
3. Then the depth ladder: with cheap rows the suffix drafter should pick deeper k (struct accept 0.846,
   T 3.755 already; k=8 window with accept 0.846 -> T ~5-7). Measure auto conv/prose/struct.
   Targets: **struct auto >= 100-160 t/s, conv/prose auto >= 70-104 t/s.**
4. Gate: KLD (T=66 unchanged control + T=1 pair if arithmetic), `zig build test-cpu`, fixture cells.

### LANE W — raw kernel room (immediately after, or the next slot if V stalls)
1. **L0 ncu** (counters work on this box; nothing has been counter-profiled since W16): one launch each of
   `gemv_q8_rows_f16` (2,560x10,240 q8 rows, 49.8 us), `ew_hyper_up_bf16_streams4` (18.6 us),
   `ew_hyper_down_bf16` (18.4 us), `moe_router_row_topk` (14.6 us), `gemv_nvfp4_f32_split_grouped_gate_up`
   (46 us) — `--section SpeedOfLight,WarpStateStats,Occupancy,InstructionStats`; plus the rows=1/2/4/8
   `dram__bytes_read` check on the q8 rows kernel. Answer: at the roof, or latency/ramp-bound?
2. Act on what the counters say, ranked by ms: q8 rows family (5.38+3.34 ms), hyper family (4.05 ms),
   launch floor (~0.5-1.4 us x 1,086 launches). Target **-2..-3 ms**: conv raw 20.15 -> ~17-18 ms.
3. Gate: bit-identical digest `dc85c99fe0092e4d` x2 and 64-step ids (these are non-arithmetic changes),
   paired decode burst, fixture cells.

### LANE D — defaults (last, 30 min)
Sampled-spec default (`INFERNO_SAMPLED_SPEC`), top_p-only requests, adaptive depth on fixture sampling;
served short-prompt table re-measured (expect >= W21-SERVED6: 99.19 / 107.24 / 89.18 auto).

## Rules of the night
- One engine on the GPU at a time via `tools/gpu-lock.sh`; every command under `timeout`; never build
  during a measurement; record load_average and buff/cache; commit every green step immediately (rule 5).
- Do not reopen refuted arms (graph/PDL standalone, small-N MMA tile for rows==1, persistent kernels,
  hc8 default, TP4, byte levers under the KLD bar).
- If a lane's measurement contradicts the prediction, record the number and move to the next lane —
  no re-deriving the same hypothesis.
