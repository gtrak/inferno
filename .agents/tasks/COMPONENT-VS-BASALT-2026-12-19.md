# Component comparison vs basalt — 2026-12-19 (raw decode, after the night's gates)

Compiled by the orchestrator from the recorded measurements only. Sources are cited per row;
nothing here is re-measured. Units: ms/token at T=1 (ours, 1-row step) unless stated.
Ours = main tree defaults (19.94 recorded; session controls 20.1–20.4 under load 3–4.6).
Theirs = pp4.md / 0.3.0 changelog via `BASALT-DECODE-COMPARISON.md`, and W10-BASE §3 for the
same-pack bill.

## 0. Headline (raw decode, T=1, no speculation)

**Measured basalt raw (12-19, this box, basalt-bench --spec 0, seed 42, r2 settled):**
- expert tier (auto default): **16.32–16.57 ms/token** (prose 16.44–16.55; 60.4–60.9 t/s)
- forced layer split 8,20,34: **16.51–16.84 ms/token** (prose 16.51–16.74)
- **served layer split 9,21,35 + split-device 2,3,1 + resident-budget-gib 37 (production)**:
  **16.78–17.03 ms/token** (conv 16.93 / struct 16.78 / prose 17.03; **58.7–59.6 t/s**).
  At 37 GiB it spills **4.3 GiB to SSD** (46.2 VRAM / 12.8 RAM / 4.3 SSD, 1,664 experts on SSD,
  93.3 GB read during decode); PACK-COMPARISON's "0 bytes read" is not reproduced at 37 GiB.
  Their decode timing (prose, spec 0): 17.03 ms/window = verify 16.28 (GPU-reach wait 0.00 +
  per-layer host 0.00 [CPU 0.83] + stage 0.66) + draft 0.50; per layer: CPU experts 0.25,
  VRAM hits 7.88, PCIe 0.00.
- ours, same-session control 12-18/19: **20.17–20.30 ms/token** (49.3–49.6 t/s) → **gap
  3.14–3.39 ms (1.18–1.20×) against the served config**; 3.5–3.9 ms against the resident configs.

(The table below is the older inferred version — the measured headline above supersedes
the "15.3–16.1" row.)

| | ours (`cf9c86a` / 977dac8) | basalt raw (0.3.0 no-spec) |
|---|---:|---:|
| ms/token | **19.94** (50.2 t/s) | **15.3–16.1** (62.2–65.2 t/s) |
| weights bytes/token | **6.76 GB** (6.58 serial + 0.18 head) | **~6.17 GB** same-pack bill (hc8 hyper; W10-BASE §3.3) |
| byte floor at ceiling | 13.88 ms @ 474.3 GB/s (measured `hbm_read_ceiling.cu`) | 13.77 ms @ 448 GB/s (their bench) |
| kernel busy (measured) | 17.27 ms net = 382 GB/s = **80.5 %** of ceiling | not published |
| non-kernel gaps (measured) | **2.90 ms** (census 12-19) | not published; implied **1.5–2.3 ms** = 15.3–16.1 − 13.77 |
| non-byte total | **~6.2 ms** (3.40 in-kernel room + 2.82 gaps) | **~1.5–2.3 ms** (implied at 448) |
| **decomposition of the gap** | | |

```
19.94 − 15.3..16.1  =  3.8..4.6 ms
   bytes excess     :  +0.59 GB  →  +1.3 ms at 448
   non-byte excess  :  6.2 − (1.5..2.3)  =  +3.9..4.7 ms
```

**The gap is ~3 parts overhead to 1 part bytes.** The byte half is barred (T=66 gates below);
the overhead half is the route-seam/launch/room stack.

## 1. Per-family — our audit (W10-BASE, 1,027 launches) vs their pp4 families

Our side: 19.627 ms kernel sum (audit bracket 2.35 ms removed → 17.27 net), 6,584 MB serial.

| family | ours MB/tok | ours ms | ours GB/s (% of 474.3) | theirs (pp4.md) | theirs ms/token eq. | read |
|---|---:|---:|---:|---|---:|---|
| Routed experts NVFP4 (gate_up+silu 48, down 48) | 1,327.1 | 3.314 | 400 (84 %) — gate_up 405 (90 % net), down 392 (91.5 % net) | MoE experts 62 MB/layer-window @ **466 GB/s (104 % of 448, saturated)**, 22.7 distinct experts (10×2.33 rows) | ~2.74 | same format & bytes; **they run 8–15 % faster per byte and at peak** |
| Dense Q8_0 projections (in_proj_qkv 1061.7, out 637, in_proj_z 637, q_proj 424.7, shared down+o 300.8, shared g/u+k/v 212.3) | 3,273.5 | 8.477 | 386 (81 %) — range 63 % (pair) to 93.5 % (qkv) | projections 258 MB/8 layers @ 344 GB/s (77 %) — **different pack (dense 1.5 GiB), not comparable** | — | our rate ≥ theirs on the comparable families; 63 % pair is the weak spot |
| Hyper connections (up 629.1, down 629.1, norm 9.8) | 1,268.0 | 4.220 | 298 (63 %) — up 356 net (75 %), down 404 net (85 %), norm 42 net (9 %) | 14.15 MiB/layer (hc8) @ **153 GB/s (34 %)**, 0.74 ms/8 layers-window | ~1.91 | **ours reads 1.77× bytes (bf16 vs hc8) → 2.2× the ms**; our rate is ~2× theirs |
| GDN decode state (f32 rd+wr) | 226.5 | 0.568 | 467 net (98.5 %) | not listed | — | at ceiling |
| Router bf16 512×2560 + topk | 125.8 | 0.687 | 218 net (46 %) | not listed | — | latency-bound (2,560-deep FMA chain) |
| Attention + indexer + KV at 4k (q_proj is in dense; here: indexer proj 39.3 + topk/pool/rope 0.2 + gather 25.2 + attn 25.2) | ~90 | ~0.67 | mixed (36 % attn, 69 % indexer) | not listed | — | |
| Head band lm_head (parallel across 4 ranks) | 178.8/rank | 0.394 | 465 net (98 %) | not listed | — | at ceiling |
| PLE (key+value 65.5, misc 6 launches) | ~66 | ~0.21 | 447 net (94 %) | not listed | — | |
| GDN in_proj_a/b bf16 rows; moe combine; silu; gdn prologue; norm/rope/sigmoid; argmax | ~38 | ~1.37 | mixed (7–50 %) | not listed | — | launch-floor dominated |
| **Total serial kernels** | **6,584** | **17.27 net (19.63 gross)** | **382 (80.5 %)** | back-solve 10.2 GB/window ≈ 4.4 GB/token at T=2.33 | 22.68 ms/window (22.66 measured) | |

## 2. Our non-kernel 2.90 ms (W13-GAP census, 1,004 inter-launch pairs, 4 ranks; control 20.415)

| seam | ms/token | what |
|---|---:|---|
| Route-readback seams (48 × 22 µs) | **1.06** | host wake + plan + prepare between `moe_router_row_topk` ending and the next launch — the D2H route readback window. **This is the A2 target** (device-side route, sync removed). |
| MoE-internal seams (3/layer, 6–10 µs) | 0.85 | suspect: contaminated by the bracket's own host cost; unverified |
| Selection-list readback seams (12 × 15 µs) | 0.18 | |
| Device per-launch transitions (775 × 0.5–1.4 µs) | 0.65 | launch-count floor (1,027 launches; folding boxed at ≤0.1 ms by W6-TAIL3) |
| hyper seam + rope→indexer + misc | 0.13 | |
| hops + prologue/tail | ≤0.1 | hop copy 0.014–0.027 ms; the hop *wait* is the serial chain, not overhead |

In-kernel room (the other 3.40 ms of non-byte time, W10-BASE §4b): every bytes-heavy family is at
85–99 % of ceiling; the room is the launch/ramp floor of many small launches (largest: hyper_up
0.439, router 0.311 — mostly its FMA chain, pair 0.263, hyper_down 0.233, bf16_rows 0.232 — the one
real shape waste (grid 3 blocks) ~0.15–0.2 ms, q8_rows_f32x 0.218, hyper_norm 0.212, routed gate_up
0.208, moe_combine 0.194).

## 3. Byte levers — all T=66 gates failed tonight (bar 0.05568, control 0.05482)

| arm | T=66 KLD | Δ vs control | inside? | paired speed | note |
|---|---:|---:|---|---:|---|
| W11-Q8S dense Q8 scales f16 | 0.05609 | +0.00127 | **no** (0.00041 out) | **−0.563 ms** (1288.4→1252.4 ms/64) | 16-chunk T=1 probe had read +0.00065 |
| down-only hc8 (97 of 194) | 0.05604 | +0.00122 | **no** (0.00036 out) | −0.436 ms | predicted +0.00039 |
| up-only hc8 (97 of 194) | 0.05695 | +0.00213 | **no** (0.00127 out) | not paired | worst of the three |
| full hc8 (194) | 0.05643 | +0.00161 | **no** (0.00075 out) | −0.760 ms (T=1 64-step) | |
| (W4-A split-K attn, long ctx only) | — | +0.00079 at T=1 100-chunk | inside (default off) | past-4k 32.3→22.9 ms/token | operator call |

All byte arms are dead at the margin (0.00086). Dense block-width/bf16 variants were priced at
0.0005–0.0017 KLD/GB (29× worse than the brief assumed) — nothing fits. **No legal byte lever
remains on the record**; the only untested class is a per-layer precision allocation (rule 35).

## 4. Speculation (parked by operator direction; context only)

| | basalt `--spec 8` | ours (MTP, server) |
|---|---|---|
| t/s | 102 / 113 / 192 | server MTP (SRV-6): 1.24× A / 1.59× B / 1.18× structured over raw; adaptive picks k=2 (A) / k=1 (B) |
| T (tokens/window) | 2.33 / 2.57 / 7.78 | adaptive k=2 (A), k=1 (B) |
| accept | 63.7 / 67.8 / 98.0 % | α̂ 0.914 (A) / 0.606 (B) teacher-forced k=1 |
| window fit | gpu 16.14 + 2.80·T | marginal row 4.92 ms; C_draft 1.47 ms |

## 5. What the comparison says to do next (evidence only)

1. The addressable non-byte pool is **1.24 ms measured** (route seams 1.06 + selection 0.18) via
   A2 (device-side route, sync removed; A1 is built + digest-green, lane gate 2 test compile errors
   being fixed). Plus the unverified MoE-internal 0.85 ms.
2. Even taking all of it plus the small shape wins (~0.2 ms): **~17.0–17.5 ms (57–59 t/s)** — still
   short of 15.3–16.1. The rest of the non-byte 6.2 ms is the measured launch/ramp floor.
3. Bytes cannot shrink inside the bar on the record (all arms failed); a per-layer precision
   allocation is the only untested byte class.
4. The graph path's ceiling is ≤0.70 ms (460 ns/node device time vs 1.14 µs/command; the S0a probe
   was host-bound, needs the device-bound probe to settle).
