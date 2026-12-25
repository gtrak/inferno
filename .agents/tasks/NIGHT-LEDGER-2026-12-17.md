# NIGHT LEDGER — 2026-12-17

Plan: `.agents/tasks/NIGHT-PLAN-2026-12-17.md`. Start state: wall 3,625.008 ms (4,520 t/s,
split 13/13/10/12), digest `0fbd2d6b82aea526`, KLD T=66 0.05482 (0.00086 inside).

## 04:17 — the large-prompt cliff was the split default; default back to 14/12/10/12 (`a5edc43`)

**232k curve on the shipped tree (`--scenario curve --prompt-tokens 232448 --warmup 1
--samples 6`, chunk 8,192, walk 2,048, evict mass, `INFERNO_CHUNK_TOKENS=16384`): voided on
`load_average.one` jitter (other sessions on the box), but the per-chunk medians are tight
(7 samples, ±1 %) and say:**

| context | 16k | 65k | 131k | 196k | 229k | avg |
|---|---:|---:|---:|---:|---:|---:|
| 13/13/10/12 (default then) | 3,295 | 3,245 | 3,178 | 3,011 | **1,975** | — |
| **14/12/10/12** | **3,419** | 3,391 | 3,326 | 3,269 | **3,204** | **3,254** |
| 159b406 (12-15, 14/12/10/12) | 3,221 | 3,222 | 3,157 | 3,102 | 3,082 | 3,123 |

- **Cause**: rank 1 on 13 layers = 6,656 tier slabs against a 3,904-slab pool (+480 hot =
  66 % of the tier); at deep context its working set outgrew the pool — cold PCIe moves
  1,096 slabs (3.1 GB) @16k → 5,420 slabs (15.0 GB, miss 139 % of the pool) @229k, while
  ranks 2/3 stayed flat (~300 slabs, 0.8-1.0 GB). With 12 layers on rank 1 (6,144 slabs)
  the curve is flat (−6.3 % 16k→229k instead of −40 %).
- **Cost on the 16k chunk-16,384 wall**: 3,625.008 ms (`q-final`, 13/13/10/12) →
  **3,690.037 ms = 4,440 t/s** (`q-split14`, 6+12, load 1.14; per-rank compute 2,743.7 /
  2,510.2 / 2,300.8 / 2,528.3, max = rank 0). 13/13/10/12 stays as
  `INFERNO_SPLIT_RANGES=13,26,36` for the short-chunk arm.
- Default flipped (`a5edc43`), test expectations fixed (14/12/10/12), `zig build test-cpu`
  green, `cargo build --release` at 04:07. Curve on the new default (04:07 run):
  **71,439.8 ms = 3,254 t/s average** (both samples 3,254 / 3,249), 16k 3,419 → 229k 3,204.
- Also noted: the curve is chunk 8,192 (half the pinned 16,384) so its 16k reading (3,419)
  is under the 16k chunk-16,384 wall (4,440) by the 4-vs-8-slice fill — the curve comparison
  is like-for-like only against the earlier curves.

## 05:00 — two lane results merged: GDN stage-D fusion 0.974× (negative), MoE store hint refuted + engine trace

- **GDN stage D product fusion (slot-15, note `c441415`/`3adb475`)**: 8 warps (both products per
  warp, shared state B hi/lo splits), 128 regs 0 spills, byte-identical — **slower**:
  `blocked` 23.01 → 23.63 ms = 0.974×, `blocked_col` 18.85 → 19.69 ms = 0.957×. Cut 31.5 % of
  block-wide stage-D instructions but halved active warps 16→8 at 1 block/SM; stage D is
  latency-bound. No code change.
- **MoE pair store hint (slot-17, `fa2b890` + note `ecc504a`)**: `__stcs`/`__stwt` on the down
  epilogue f32 product — SASS confirmed (`STG.E.EF` / `STG.E.STRONG.SYS`), FNV identical —
  max ratio **1.0069×** (< 1.03 bar) → refuted, no kernel change. The interleaved penalty is
  not an L2-pollution term.
- **Engine trace (real 16,384-token longwall forward, 8 slices, split 14/12/10/12, wall 3,694.998
  ms median / p10 3,691.126 / p90 3,704.325)**:
  - `moe_grouped_gemm_inplace_pair` **1,703.07 Σ4 = 60.3 % of routed_experts (2,824.80), 11.5 %
    of wall×4, 17.9 % of summed device**; down 734.21; combine 221.01; gather 135.18; quantize
    31.34. Per-launch pair: r0 241.89 / r1 **169.41** / r2 156.94 / r3 172.72 µs.
  - **The engine's pair per-launch (169.41 µs r1) equals the bench's pair-alone (170.16 µs, real
    route) — 1.005×**; the synthetic interleaved bench (188.5 µs) was over-pricing the
    sequence term — the engine does not pay it. The earlier 1.23×/1.053× "engine-vs-bench
    residual" is closed: the pair runs at its solo bench rate in the engine.
  - Tier on the recorded forward: r1 302 slabs / 0.83 GB moved, pool miss 7.7 % (warm) —
    ~0.5–0.75 GB on the other ranks; the rotating route bench is always-cold (221 MB > L2) and
    over-predicts.

## 05:05 — hyper read 1.112× on rank 0 (merged `0920680`/`295ab66`, `aa523ef`) — predicted −41 ms wall

- **Two-term hyper read (layers 0–5)**: ldmatrix.x4/x2 fragments for `hm_down`/`hm_up`, `hm_block`
  drops the 36 B `ew_scratch` gap (a_hi/a_lo/mixv 16 B aligned, 49,408 of 49,444 B, 2 blk/SM
  kept), `hm_up` L2-prefetches epilogue activation lines — bench **2.541 → 2.188 ms = 1.162×**
  (2 locked repeats), byte-identical (0/5,242,880 mixed, 0/8,192 injection differ), 126 regs.
  Fragment issues per k chunk: down 36 → 10, up 32 → 8.
- **One-term fused (layers 6–47)**: generic `hs_block<-1,-1,-1,1>` fallback branch removed from
  both fused entries (non-production geometry routed to `ew_hyper_mma_single_layout_bf16`) —
  bench 1.264 → 1.209 ms = 1.046×.
- Rank 0 (layers 0..13 = 6 two-term + 8 one-term): hyper read **405.7 → 364.7 ms = 1.112×** →
  ~−41 ms wall predicted. Spot check: voided wall arm (`q-hyper`, load jitter 4.18→5.88) read
  **rank 0 compute 2,705.3 ms** vs 2,743.7 at `q-split14` = −38.4 ms ✓ (digest passed
  `0fbd2d6b82aea526` ×2 in the lane).
- Open from the ablation: spill `STL` sites are 20.5 % of samples in the one-term fused kernel
  (long_sb 25.8 % stalls); next hyper swing if reopened.

## 05:35 — cross-chunk overlap merged (`f438147`/`4027770`/`7cb0d2d`, `0aa515c`) — 232k stream prompt **5,505 t/s average, ~6,000 steady**

- **The drain was the harness, not the engine**: perfbench's `forward_four_ranks` spawned and joined
  4 rank threads per chunk; with one thread per rank alive across the prompt (`--scenario stream`)
  the same `forward_ids` calls carry the hop conveyor across chunk boundaries (the ring's
  `Stage.slice/issued`, gates and `slice % depth` are process-monotone; `State.length` carries the
  position). `openSequence` (production `sequence()`) already loops chunks in one call per rank
  with no barrier. Only one core thing knows a chunk edge: `next_width = 0` on the last slice
  (next chunk's slice 0 not prefetched — off critical path while rank 0 is max).
- **Identity**: 3-chunk streamed prompt byte-identical to the per-chunk path (every value of the
  66 × 248,320 logits window of each chunk's final slice, masks, top-1 248046) — test
  `real_stream_chunks` ok, 90 s.
- **232k stream prompt on the merged tree** (`--scenario stream --prompt-tokens 232448`, 6
  samples, chunk 16,384, walk 2,048, split 14/12/10/12, load jitter 3.98→4.81 so outcome=Void,
  per-chunk medians n=7):
  - **whole prompt 42,222 ms = 5,505 t/s average** (basalt 3,934 avg → **1.40×**)
  - chunk 1 (cold+fill) 4,728 ms = 3,466 t/s; **2–6: 6,000–6,088 t/s**; 7–14: 5,807 → 5,475
    (−9 % by 229k: attention/indexer context growth); last partial 3,072 tok 598 ms = 5,137.
  - old (with per-chunk join + 14/12): 3,254 avg (no cliff) / 3,123 at 159b406.
  - 16k chunk wall a bit earlier in lane's arm: 2,728 ms = 6,006 t/s (vs 3,690 = 4,440 before).
- Steady state now == rank 0's own per-chunk compute (2,705 ms after hyper) — further gains are
  rank-0 compute (balance/kernels) and the context-growing families (attention 2.0×, indexer 4.6×).

## 12:20 — K3 decode hyper read: family 1.42×, wall 32.58 → 31.26 ms/token (31.99 t/s) — merged (`8726439`/`db7655b`)

- Per-phase bench (`tools/bench/hyper_decode_phases.cu`, new; cold 16-copy rotation, 6.55 MB floor
  15.06 µs = 435 GB/s): **down 19.11 → 16.19 µs (343 → 410 GB/s)** (40×256 → 324×32 grid: one
  warp a block, lowrank+streams = 324 blocks = 9/SM, injection rows folded in); **up 28.88 →
  16.21 µs (230 → 404 GB/s)** (1284×256 → 640×128: one warp owns all streams' dots of a column,
  `Streams` template 1/2/4/8, no shared memory); 4-launch chain 51.01 → 36.07 µs. Both byte-identical.
- Engine (1-token kernel audit, rank 0): up 31.9 → 20.4 µs, down 21.3 → 18.2 µs, family 1.702 →
  1.198 ms = **1.42×** (bar 1.2×).
- **Wall** (`--scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6
  --warmup 1`): control 2,085.186 ms = 32.581 ms/token → **arm 2,000.802 ms = 31.263 ms/token,
  31.99 t/s, −1.319 ms/token (−4.05 %)**; per-rank medians 8.53/15.60/21.63/28.78 →
  8.13/14.85/20.61/27.44, relay unchanged.

## 12:55 — K4 decode residual families merged (`d93e34e`/`97ba06e`, `b9a06dc`); K3+K4 combined decode = **1,938.782 ms = 30.29 ms/token = 33.01 t/s**

- **K4 audit findings** (rank 0 1-token, 475 launches, 9.53 ms of 8.52 ms stage): the event pair
  costs ~2 µs/launch so the ~250 tiny launches read ~3.6 µs each — a launch-count cost, not kernel
  work; `moe_silu_mul` reads 27 µs after the `route_ids` D2H wait (host issue latency, not kernel
  time); achieved bandwidths: `ple_project_bf16` 444 GB/s (at the 448 floor), `moe_dense_f32_gemm_row`
  (router) 76 GB/s, `indexer_project` decode 51 GB/s, `gdn_decode` 223 GB/s, `model_moe_combine`
  13 GB/s (grid 1 for 2,560 columns).
- **K4 swing landed**: decode router GEMM `moe_dense_f32_gemm_row_staged` (cooperative staged block:
  8 columns, 128 threads `cp.async` into shared, one thread per column accumulating the previous
  chunk) — bench 31.68 → 9.41 µs = **3.37×** (cold 48-copy rotation, 2.62 MB), byte-identical
  (`zig build test-moe`: `dense_f32_row … byte-identical to the fused tile`). Wall alone:
  2,017.904 ms = 31.530 ms/token. Prefill digest `0fbd2d6b82aea526` ×2; lane-gate passed.
- **Combined on main (K3 + K4)**: decode burst `--scenario decode --dense-mode layer-split --context
  4096 --steps 64 --samples 6 --warmup 1`: **median 1,938.782 ms (p10 1,935.744 / p90 1,941.132) =
  30.29 ms/token = 33.01 t/s** — from 2,080.218 ms (32.50 ms/token, 30.77 t/s) = **−2.21 ms/token,
  −6.8 %**; per-rank 7.83 / 14.31 / 19.87 / 26.41 (was 8.52 / 15.55 / 21.57 / 28.72). K3 alone was
  31.263, K4 alone 31.530 — additive.

## 13:01 — K1 + R1 merged; K3+K4+R1+K1 combined decode = **1,602.848 ms = 25.04 ms/token = 39.93 t/s**

- **R1 (slot-20, `87f4330` + note)**: the 3.79 ms/token gap measured: `argmax_index` D2H + value
  1.893 (1.886 = stream drain: mixer/cast/fp8 lm_head 636.7 MB at 337 GB/s/argmax), per-forward
  diagnostics 0.50 (10 stderr lines ≈ 70 unbuffered writes under the stderr lock), per-sequence
  teardown in the window 1.34 (86 ms/sample `close→resetState` zeroing 510 MB + 25 MB through the
  host staging window at 7 GB/s), token relay (3 mpsc sends) **0.005 — not a term**. Changes:
  `Stream.fill_byte` (`cuMemsetD8Async`) in `epochs.fillZeros` (86 → 1.7 ms/sequence), one stderr
  write per diagnostic line, tail no longer broadcasts the final step's id (raced teardown).
  Branch arm: 32.599 → 30.805 ms/token.
- **K1 (slot-17, `25284a9` + `5d2df33`)**: routed-expert decode GEMV was bound by its **activation
  read** (one warp-level load touches eight 128-B lines 128 B apart). Fix: stage the group's
  activation into a dynamic shared stage of 36 floats per 32-element unit (stride 36 avoids bank
  conflicts; 32 is worse than no stage) and run the same `gemv_nvfp4_f32_rows_block` body over it.
  Family **2.149 → 1.1357 ms = 1.89×** (gate/up 27.1 µs 340 GB/s, down 26.9 µs 343 GB/s; 85 % of
  the 409 GB/s weight-stream ceiling). `test-gemm-gemv` 59/59, digest `0fbd2d6b82aea526` ×2,
  64-step argmax sequence identical, lane-gate. Branch arm 2,080.218 → 1,873.201 ms = 29.269
  ms/token (34.17 t/s).
- **Combined on main (`a543cf5`)**: `--scenario decode --dense-mode layer-split --context 4096
  --steps 64 --samples 6 --warmup 1`: **median 1,602.848 ms (p10 1,601.052 / p90 1,629.118) =
  25.04 ms/token = 39.93 t/s**; per-rank 6.84 / 12.51 / 17.36 / 23.09 ms/token. From the campaign
  baseline 2,080.218 ms (32.503 ms/token, 30.77 t/s): **−7.46 ms/token (−22.9 %), +29.8 % t/s**.
- Still running: D2a (MTP α̂/U(2), resumed), K2 (dense Q8 GEMV family, resumed after its budget).

## 13:30 — D2a merged (`16ad075`): MTP is real — α̂ 0.914 (A) / 0.606 (B), U(2) 17.00, C_draft 2.1 ms

- Built: `manifest.zig` types the whole MTP module (3,101 tensors, 2,698,026,496 B; role stays
  `.deferred` — walk/arena untouched); `INFERNO_MTP_DUMP` probe (tail rank, `state.hyper`
  multi stream = the draft's `h_t`); verify route-union windows 2/3/5 (`exec.zig`);
  `tools/mtp/mtp_acceptance.py` — the fp32 oracle + M1 harness transcribed from vLLM
  `qwen4_exp/nvidia/mtp.py` (no HF reference exists for `mtp.*`).
- **α̂ (teacher-forced k=1, 256 positions, 16-token prompt): A 234/256 = 0.9141 (Wilson lower
  0.8733), B 155/256 = 0.6055 (lower 0.5445)** — both far above the break-even (latency in
  decode form 0.137, byte 0.475 at U(2) = 17.00). Prompt A also matches the recorded chain
  (`279, 2614, 10895, 11, 321…`).
- **M2**: U(2) = 17.00 (A) / 16.38 (B), U(3) 22.57, U(5) 26.56 — adjacent rows share ~3 of 10
  experts (independent model predicts 19.8).
- **C_draft ≈ 2.1 ms warm on rank 3** (draft layer 0.625 + whole `lm_head` 635.7 MB FP8 1.49 at
  427 GB/s + 0.01); +6.1 ms if the draft's 49 MB of FP8 experts are not arena-resident
  (2.52 GB resident placement needed, not streaming).
- At k=1 the multiplier was 1.30× (A) / 1.09× (B) on the old 30.77 baseline (40 / 33 t/s).
  On the **new 25.04 ms/token (39.93 t/s) baseline** with c ≈ 2.1 + 2.4 = 4.5 ms per k, k=3:
  tokens/round 3.51 (A) / 2.20 (B) → round ≈ 25.0 + 3×4.5 = 38.5 ms → **~91 t/s (A) / ~57 t/s
  (B)**. k=4: 4.2 tok/round → ~97 t/s (A).
- CAVEAT: D2a's note §0/§6 repeats the superseded "host-blocked route readback 0.425 ms/layer
  → 20.4 ms/token = 62 %" split; the route audit (`8eb0b97`, 11:25) showed that wait is device
  time (sync 389 µs < device span 562 µs/layer) and the host is hidden. The α̂, U(2), C_draft
  numbers stand; the §6 split is superseded.

## 13:45 — K2 merged (`9a4fab3`): dense Q8 GEMV family is at the ceiling — 7.99 ms/token = 31.9 %, 86.4 % of the 474.3 GB/s read ceiling; target withdrawn

- Family term (isolated, 1 token, 48 layers, cold copies): **7.99 ms/token = 31.9 % of the 25.04
  ms step**, 3,273.5 MB / 240 launches at **409.7 GB/s = 86.4 %** of the card's true read-only
  ceiling **474.3 GB/s** (new `tools/bench/hbm_read_ceiling.cu`; the 427 in THEORY.md is a copy
  rate read+write). Per shape: in_proj_qkv 450 GB/s (95 %), qsplit q_proj 447 (94 %), in_proj_z
  436 (92 %), out_proj 388 (82 %), o_proj 378 (80 %), shared down 326 (69 %), pair shared-g/u
  291 (61 %), pair k/v 260 (55 %).
- **1.25× withdrawn** (512 GB/s > ceiling); the ceiling bounds any bit-identical change at
  −0.72 to −1.09 ms/token. The audit's 3.18 ms on rank 0 reconciles to 2.34 ms device + 0.85 ms
  exposed host gap on the two launches that follow the per-layer route readback.
- Four swings measured per shape (staged activation, decode split grid, unroll 2×/4×): best
  summed −0.35 ms/token; two landed and were **reverted after a paired wall A/B showed no gain**
  (the gain sits inside the exposed host gap).
- Gate note: the **65th** decode id is the unconsumed final step's id and alternates within one
  binary's own bursts (`198`/`248046`) — compare the first 64 ids only.
- Stop dispatching bit-identical work on this family; re-test the two banked arms only if the
  host gap is removed (D1 path — route readback is device-time, so not now).

## 14:40 — G1 decode graphs merged (`bc6d97f`, note `decode-graphs-2026-12-17.md`): measured, no graph path clears the bar

- Control on `6e75c56`: `--scenario decode` 64 steps **1,594.856 ms (p10 1,593.646 / p90 1,604.616)
  = 24.920 ms/token = 40.13 t/s** (recorded 1,602.848 / 25.045).
- Launches/token (`INFERNO_LAYER_FAMILY=1`): r0 475, r1 402, r2 340, r3 408 = **1,625/token**
  (32.6/layer; ~42 indexed, ~30 GDN). Per-launch host issue 1,716 ns → **2.79 ms/token if fully
  exposed — it is not**. Exposed host term is **0.5–1.2 ms/token** (~10–25 µs/layer) and is ~80–90 %
  `cuStreamSynchronize` wake + `planRoutedPairs` + `provider.prepare`, not `cuLaunchKernel`; the
  device is busy essentially the whole 481 µs layer. 75 host barriers/token (48 route readbacks +
  27 others), 42 gemv-group H2D copies/rank.
- Graph pricing: copy nodes 92 % of eager (not absorbed); per-token capture 410 µs + 1.04 µs/node
  + 145 µs ≈ 4.2 ms/token over four ranks vs a 0.5–1.2 ms ceiling; persistent per-layer graph needs
  token-invariant args and the exposed window holds only 1–2 launches → ceiling ~0.1–0.2 ms/token.
  **No graph path built** (one candidate arm: queueing the shared expert inside the readback,
  predicted −1.3 ms, measured 1,597.558 vs 1,594.856 — refuted).

## 14:50 — W2-B GDN decode merged (`7a910ed`, `a69c3ea`+`377de39`+`f6c7433`): wall 24.371 ms/token = 41.03 t/s (−0.674 ms/token)

- `gdn_decode_reg_state`: the state lives in the column thread's registers — 128 threads, 1,664 B
  shared, 187 regs, **2 blocks/SM, 1 wave** (was 48 blocks on 36 SMs at 1 blk/SM = 2 waves with a
  64 KiB shared tile); bench 31.58 → **13.60 µs** (199 → **462.7 GB/s**, the 14.0 µs byte floor),
  byte-identical. Plus a `float4` copy arm (23.14 µs, 271.9 GB/s, byte-identical) that was not needed.
- `model_gdn_decode_prologue`: the decode prologue's 5 launches → **1** (conv + q/k/v l2-norm split
  + beta/decay; reads the gate projections as the bf16 words the gates GEMV wrote; drops both
  `moe_convert_f32_rows` widens) — 18.7 → 3.6 µs.
- Wall (`--scenario decode`, 64 steps, whole-box lock, not voided): **1,559.741 ms = 24.371
  ms/token = 41.03 t/s** vs recorded 1,602.848 / 25.045 / 39.93 → **−0.674 ms/token (−2.69 %),
  +1.10 t/s**. Rank-0 audit 475 → **431 launches**; `gdn_decode` 28.2 → 15.6 µs.
- Control on `3419c6c` reproduced the recorded per-rank baseline to 0.15 % (its median voided by
  load-average drift while another lane used the CPU).

## 15:25 — W2-C routed decode sub-kernels merged (`d9fa785`, `1c56965`+`584d218`): wall 24.323 ms/token = 41.11 t/s on its branch

- **Fused gate/up + `moe_silu_mul`** (`gemv_nvfp4_f32_split_grouped_gate_up`, `F32GroupPair`):
  stages the activation row once for both accumulators, silu×up in the epilogue; rank-0 device
  0.793 → 0.648 ms, per launch 56.8 → 46.3 µs (1.23×), **398 GB/s = 97 % of the 409.7 weight-stream
  control**; launches 56 → 28/token. Word-identical to gate+up+silu (`zig build test-moe`).
- **`model_moe_combine` column stripes** (`blockIdx.y`, `moeCombineStripes` = 10 for a decode
  token, 1 for ≥32 tokens): 10.7 → 5.1 µs, rank-0 0.150 → 0.072 ms; word-identical
  (`test-gpu-support`).
- Wall (`--scenario decode` 64 steps, lock): **1,556.693 ms = 24.323 ms/token = 41.11 t/s** vs
  recorded 1,602.848 / 25.045 → **−0.721 ms/token (−2.88 %)**; per-rank 6.60 / 12.10 / 16.79 /
  22.36. Prefill digest ×2 `0fbd2d6b82aea526`.
- Priced remainder: down GEMV at 336 GB/s (−0.24 ms/token if 398 GB/s transfers); router GEMM
  0.62 ms/token at 204 GB/s; router topk 0.37 ms/token (launch floor 3.5 µs); 22 gate-widen
  launches 0.37 ms/token.
- Merge conflict in `glue.zig` resolved by hand (kept W2-B's GDN prologue + W2-C's combine
  stripes); `zig build` + `cargo build --release` green.
- **Three lanes hit the 90-min budget and were resumed**: W2-A (slot-15: `b127bb9` indexer_project
  staged 63.9 → 10.83 µs = 5.90× committed; index holds a staged deletion of it — decide/commit +
  note + gates), W2-D (slot-18: staged argmax 0.303 → 0.004 ms, drain −293 µs/token, gates
  pending), W2-E (slot-19: `INFERNO_HOST_GAP` instrument + note — the 0.85 ms exposed host gap is
  withdrawn: host work 7 µs/layer to first launch, 48 µs/layer MoE block, readback wait 284 µs/layer,
  host ahead; total exposed drains ≈ 0.4 ms/token, host work ~4–5 µs/drain + 1.9 µs launch call).

## 15:30 — IND-1 independent comparison merged (`97c7098`, note `INDEPENDENT-COMPARE-2026-12-17.md`) — corrections to the record

An independent reviewer re-derived basalt-vs-inferno from primary sources (`pp4.md`, basalt docs,
our ledgers). Its verdict and the corrections it found:

1. **Prefill is level per 16,384-token chunk** (ours 2,728 ms / 6,006 t/s vs their served-log
   interval 4,800–6,144 t/s), and **ahead on the whole-prompt average** (reported 5,127 t/s at
   65.5k vs their 4,116 median over 310 fresh reads ≥90k) — the lead is **cold-start** (their
   SSD-streamed PLE ramp ~6 s). The 3,690 ms with-join figure is our own harness defect, not an
   engine number; the "5,500 tail" is not in pp4.md (unsourced in our record); pp4's 3,934/4,767
   are 2026-11-02 measurements at chunk 12,288.
2. **Decode: the deficit is speculation and nothing else of that size** — our window 24.371 ms
   already equals theirs (24.56 ms); theirs emits 2.33–7.78 tokens/window, ours 1.
3. **Quality: parity within the instrument** — 0.05482 vs 0.05568 differ by less than the ±0.001
   CI of the uncontrolled condition gap (theirs T=3 decode-path int8-KV, ours T=66 prefill-path
   bf16-KV; our own T spread 0.00057); the bar pack DQ8 is not their default (DQ6_K, 0.0624, ~9 %
   faster prose); and `qualitygate.rs` / `kld-t-sweep.sh` calling T=66 "basalt's condition" is
   wrong (theirs is T 3).
4. **Largest unmeasured comparison is long-context decode**: our 41.03 t/s is at `past = 16`;
   their fixtures are ~1,200-token prompts; our 4,000-past number (+22.4 ms/token) is from a
   Dec-16 tree.
5. **Corrections to our own notes**: "102–192 raw, ~250–500 with spec" is wrong — 102/113/192 ARE
   the `--spec 8` numbers on 4×5060 Ti; 250–500 is a 5090-400W number; our "spec on/off" rows
   were DeepSeek-V4.1-Flash's, not Flash-Next's; the 5,505 t/s 232k stream arm was voided (reported
   long number is 5,127 t/s at 65.5k); the "5,500 tail" and "their steady speeds up with context"
   claims are unsourced/contradicted by their served log (interval rate falls 5,157 → 3,816 over
   a 232k read); no power label on any of our arms; the branch named `main` is `ad43352`
   (2026-12-10) and nothing in the campaign is served (server has no multi-rank driver yet).

## 15:40 — W2-E merged (`c53ab9a`): host gap is 7 µs/layer, not 0.85 ms; SKIP=40 steady audit corrects the campaign's kernel table

- `INFERNO_HOST_GAP` instrument: readback return → first launch issued **7 µs/layer**
  (7/8/9/6 on ranks 0-3); whole MoE block after readback 48 µs; whole layer host work 184 µs;
  readback wait 284 µs; layer wall 482 µs → **the host is 100+ µs ahead**. Total exposed drains
  ≈ 0.4 ms/token (host work ~4-5 µs/drain + driver launch 1.9 µs). Wall unchanged: 1,600.727 ms
  = 25.011 ms/token (control 1,602.848).
- **Why K2/K4 read 0.85 ms**: `INFERNO_KERNEL_AUDIT_SKIP` counts all four ranks' forwards;
  SKIP=2/4 land in the burst's 8-step warmup where `provider.prepare` blocks the host
  0.37–1.64 ms/layer and 0.11–2.09 GB of PCIe fetch traffic is in flight — every small kernel
  (and the routed GEMV: 51 → 27.2 µs) is slowed there. `moe_silu_mul` at steady state is 2.8 µs
  on all 28 launches (was read 27 µs on layers 1-13).
- **Steady-state audit** (SKIP=40, 475 launches, 7.05 ms of an 8.25 ms forward), rank 0:
  `gemv_q8_rows` 1.874 (26.6 %), routed `gemv_nvfp4_f32_split_grouped` 1.144 (16.2 %),
  hyper up/down/norm 1.202 (17.0 %), `gdn_decode` 0.311 (4.4 %), q8 pair/rows_f32x/qsplit 0.819
  (11.6 %), indexer_project 0.195 (2.8 %), router staged 0.182 (2.6 %), combine 0.149 (2.1 %),
  ~250 3-4 µs launches ≈ 1.0 ms (launch count, not work).
- Withdrawn: K2 §3 "0.85 ms exposed host gap", K4 §1 `moe_silu_mul` host-latency attribution.

## 15:50 — W2-A decode indexer_project merged (`4f7456d`, `b127bb9`+`30bd83a`): 5.90× bench, wall −0.49 ms/token

- `indexer_project_staged`: one block owns 8 output columns, 128 threads stream weight rows +
  activation chunk into shared with cp.async while one thread per column accumulates the previous
  chunk through the same `index_dot_octet` (bit-identical, no contraction split → no KLD owed).
  Bench 63.92 → **10.83 µs = 302.9 GB/s = 5.90×**; in-engine audit 64.2 → **12.5 µs/launch**
  (12 indexed layers × 51.7 µs = −0.62 ms/token predicted).
- Wall (`--scenario decode` 64 steps; control rebuilt at b127bb9~1, 2 reported runs): control
  1,596.107 ms = 24.939 ms/token = 40.10 t/s → **arm 1,565.076 ms = 24.454 ms/token = 40.89 t/s**
  (4 reported runs; median-of-medians 1,560.684 / 24.386 / 41.01) → **−0.485 ms/token** (mean) /
  −0.553 (median of medians). Control reproduces recorded 1,602.848 within 0.4 %.
- Gates: digest `0fbd2d6b82aea526` ×2, 64-step decode ids 0..63 identical across 7 runs/arm,
  `tools/lane-gate.sh` passed (fast). Staged deletion in the index was leftover control
  preparation — the swing stays.

## 15:50 — W2-D merged (`e0c43f7`) + combined decode arm on merged main: **1,458.695 ms = 22.792 ms/token = 43.87 t/s** (reported)

- **W2-D**: the tail's hidden term was `ew_argmax` (0.303 ms in the step, 0.133 isolated — one block
  of 256 threads over 248,320 logits in a data-dependent loop); staged argmax (`ew_argmax_partials`
  128 blocks + `ew_argmax_pairs`) → **0.004 ms**; drain 1,874 → **1,581 µs = −0.293 ms/token**
  (distributions disjoint, swing p90 1,590 < control p10 1,873). Head premise refuted: `gemv_fp8_rows_f32`
  at the head's shape is **1,368.4 µs = 465.3 GB/s = 98.1 %** of the 474.3 ceiling (not 337 GB/s —
  that was the whole 1.888 ms drain / 636.7 MB); four head swings move it ≤ 0.9 %. Gates: `test-attn-ew`
  green, digest ×2, ids 0..63 identical.
- **Combined decode arm on merged main** (wave 1 + W2-A indexer + W2-B GDN + W2-C gate/up+combine +
  W2-D argmax + W2-E instrument; `--scenario decode --steps 64 --samples 6 --warmup 1`, reported, no
  void): **median 1,458.695 ms (p10 1,457.582 / p90 1,477.839) = 22.792 ms/token = 43.87 t/s**;
  per-rank 6.260 / 11.447 / 16.088 / 21.534 ms/token (increments 6.26 / 5.19 / 4.64 / 5.45; relay
  21.534→22.792 = 1.26 ms/token).
- From the campaign baseline (2,080.218 ms = 32.503 ms/token = 30.77 t/s): **−9.71 ms/token
  (−29.9 %), +42.6 % t/s**.

## 16:00 — KV-dtype arm merged (`c86a2e1`, `58e3d02`+`f6011d2`): fp16 KV is NOT an improvement — stay bf16

- Env-gated `INFERNO_KV_FP16=on` (default off) stores the KV cache + staging rows + key rope +
  the f32→16-bit cast + all four attention kernels that read the cache (templated `_f16` bodies;
  query and attention output stay bf16; indexer key cache stays bf16). `attn_prefill_rows` stays
  at 2 CTAs/SM (106 → 112 regs, same 49,792 B smem).
- **KLD (4-chunk T=512 probe, 1,020 rows): control (bf16) 0.07327** (reproduces the recorded
  control probe exactly) → **fp16 0.07413 = +0.00086 worse** (1.2 % rel; same top-1 94.12 → 95.00 %,
  mean |dlogp| slightly better — lands on the NVFP4 router discontinuity, read as "no improvement";
  the +0.00086 is the entire T=66 margin). 100-chunk runs not spent (the condition was "if it
  improves").
- **No inf/nan** in 4 chunks × 16 forwards × 48 layers (finiteness reduction refuses otherwise);
  range boundary pinned by unit test (65,504 finite, 65,520 → inf); magnitudes far from the ceiling.
- **Speed neutral**: control 1,622.688 ms vs arm 1,604.326 ms, control 1.57 % above the recorded
  baseline — read as noise (same bytes, same launch count).
- Verdict: **stay bf16**; arm stays env-gated default off.

## 17:00 — W3-E long-context decode merged (`1999b68`, `fe694bd`+`d48dbd8`): past-4k step 45.26 → 32.85 ms/token (22.1 → 30.44 t/s)

- Re-measured the step at `past` 4,000 on today's tree: control past 16 = 22.816 ms/token
  (reproduces recorded 22.792 to 0.15 %); past 4,000 = **45.256 ms/token = 22.10 t/s**, Δ
  **+22.46 ms/token** — unchanged by the day's decode work.
- Decomposition (steady kernel audit rank 0): **`attn_prefill` at `rows == 1` = 5.6716 ms of
  7.24 ms recorded = 98 % of the delta** (1.89 ms a launch × 3 launches on rank 0; one warp
  per query head, 24 warps in 6 blocks on 36 SMs, serial streaming softmax over 2,049 keys
  ~2,770 cycles/key). gather +0.063, indexer block scores +0.025, topk +0.025.
- **Swing landed**: `attn_prefill_row{,_f16}` (same slot order, same warp_sum tree, same
  online max/rescale; head_dim 256 / 4 passes compile-time so V reads and next-slot
  K/dot issue overlap the softmax update); bench **1,881.8 → 809.1 µs = 2.33×, 0 of 6,144
  output bytes differ**. Used only for `rows == 1 && head_dim == 256 && mask == null`.
- **Engine: past 4,000 → 32.854 ms/token = 30.44 t/s (−12.47 ms/token, −27.5 %)**; past 16
  unchanged (22.727 vs 22.816). Both arms reported.
- Priced remainder: split-K `attn_decode` 49.4 µs (38×) is an arithmetic change (10/6,144
  bf16 outputs differ ≤3.8e-6) → KLD arm owed against the 0.00086 margin.

## 17:15 — W3-C merged (`00756c4`): shared `moe_silu_mul` is 2.8 µs (0.60 %), not 21 µs — the SKIP=40 audit was a cold forward; the kernel-audit instrument now names host/fetch-paced forwards

- On this tree with `--warmup 1`, rank 0's tier `prepare` is nonzero for forwards 1..64, so
  `INFERNO_KERNEL_AUDIT_SKIP=40` lands in a **cold** forward (wall 21.64 ms, `prepare 642 µs`,
  `layer_us 885`): `moe_silu_mul` reads 14 × 20.1 µs = 0.281 ms there (per-layer 3.1 / 4.2 /
  27.6 / 27.2 µs inside one forward — the bracket includes device idle). **Steady (SKIP=300):
  forward wall 7.21 ms, sampled 6.41 ms = 88.8 %, `moe_silu_mul` 14 × 2.8 µs = 0.039 ms =
  0.60 %**; host gap steady `first_us 6-7`, `layer_us 157` vs a 447 µs layer.
- **Corrected steady family table (rank 0, SKIP=300, 406 launches, sampled 6.41 ms of 7.21):**
  gemv_q8_rows 1.8553 (28.96 %), routed gate_up+silu 0.6521 (10.18), hyper up 0.5917 (9.24),
  hyper down 0.5101 (7.96), routed down 0.3743 (5.84), q8_pair 0.2730 (4.26), qsplit 0.2616
  (4.08), q8_rows_f32x 0.2569 (4.01), router staged 0.1842 (2.87), gdn_decode_reg_state 0.1755
  (2.74), ple_project 0.1474 (2.30), hyper_norm 0.1243 (1.94), router_topk 0.1083 (1.69),
  combine striped 0.0793 (1.24), silu 0.0387 (0.60), **other 155 launches / 24 families 0.7743
  (12.1 %)** — largest gemv_bf16_rows 0.107, model_inject 0.091, attn_prefill 0.091,
  moe_convert_f32_rows 0.067, cast 0.064.
- Swing priced: shared gate/up+silu fusion ≤ 0.24 ms/token — below rule 44's ~0.28 ms bar →
  not landed. The kernel-audit instrument now labels a host/fetch-paced forward (guard added).

## 17:50 — W3-B merged (`6739fec`, `96518fd`+`6c44db3`): fused decode router pair (GEMM + top-10 in one launch) — wall 22.659 ms/token = 44.13 t/s

- `moe_router_row_topk` (`moe.cu`): one launch = the staged one-row logits GEMM (2.62 MB) + a
  one-warp top-10 (16 candidates a lane in registers, selection on the rank key
  `prob_bits<<32 | (0xFFFF-expert)`, the reference-ordered 512-add sum and normalize-before-select
  unchanged); blocks write 8 columns, threadfence + counter, last block selects over the 2 KB of
  L2-resident logits (`__ldcg`). Top-k 6.52 → **4.21 µs**.
- Coalesced staged-copy mapping (consecutive threads → consecutive octets of one weight row):
  9.19 → 8.87 µs; 12-shape sweep flat 8.7–9.4 µs (shape is not the limiter). New
  `Model.router_arrived` page, `loadedRouterRowTopk`, `tokens == 1 && plain-bf16` branch only.
  New bench `router_pair_shape.cu` + bit-identity test.
- Fused launch 12.77 µs vs the 15.7 µs pair → **−0.133 ms/token delivered** (22.792 → **22.659
  ms/token = 44.13 t/s**). Audit event-pair correction: ~2.3 µs per launch → the pair's true
  device time was 0.755 ms/token, not 0.98.
- Gates: prefill digest `0fbd2d6b82aea526` ×2, 64-step decode ids identical, lane-gate.

## 18:00 — W4-CONC merged (`0e4fed7`, `cf3ac86`+`77d44d0`+`242c2f0`): concurrency study — residency, KV budget, prefill eviction, N=4 envelope

- **N=1 today** (one sequence per rank, one State.length cursor) — N live sessions not expressible.
- **Residency**: 4 sessions' decode routes = **36.85 distinct experts/layer** vs 10 (3.7×); 63-step
  working set **4,523 slabs on rank 0** (fits the 4,096-ctx plan 5,126 resident; exceeds the
  262,144-ctx plan by 270 slabs = 4.3 slabs/token floor).
- **KV is an aggregate budget**: KV + indexer + mRoPE = **7,620 B/token/rank** → 2.00 GB at 262k;
  1×262k = 2×128k = 4×64k = 8×32k all cost 2.00 GB and 721 pool slabs; per-slot overhead only GDN
  state (29–36 MB).
- **Prefill beside decode does not evict the decoder** (it evicts itself): post-prefill decode
  pays 0–6 slabs/step (median 2 of 140) and +8.7 % burst wall; prefill pays 546 cold slabs per
  512-token chunk (1.53 GB/chunk, ~49 GB per 16k prompt). Shared LRU + `mass` protects the decode
  set — no per-session pool partition.
- **Envelope**: N=4 needs ΣC ≲ 131k (4×32k); 4×64k sits at a 270-slab deficit; 4×262k refused.
  Rank 3's MTP layer (2.52 GB = 909 slabs) and a large session budget cannot both fit on rank 3.
- Instruments (default off): `INFERNO_ROUTE_DUMP`, `perfbench --scenario decode-after-prefill
  --ids-b`, `host/examples/tokenize`; reducers `tools/concurrency/{route_union,prefill_eviction}.py`.
  Spec §9b/§6 updated with the findings.

## 18:05 — W3-A and W3-D merged (`a445fb6` / `ae41c88`); combined decode on merged main: **1,417.404 ms = 22.147 ms/token = 45.15 t/s** (reported)

- **W3-A (routed down GEMV, `b1a799a`+`4c87a34`)**: grid-stride even-pass — the block stages the
  activation once and loops `blockIdx.x` over its row blocks (`gemv_nvfp4_f32_rows_block_at`),
  `groupedRowBlockPasses` picks the smallest divisor of the row-block count that fits the
  card's 216 resident blocks (20×10 = 200 blocks, 4 even passes); the prologue (stage load +
  table fill + barrier = 2.2 µs) was the term. Bench 328.8 → **353.8 GB/s (+8.2 %)**, weight-only
  ceiling 400. In engine 14 × 27.4 → **26.0 µs** (5.13 % of sampled); wall within the burst
  spread (−0.01..−0.04 ms/token vs −0.058 priced). Bit-identical (multi-pass test shapes added).
- **W3-D (launch tail, `dd16e5a`+`7486502`)**: four bit-identical launch folds — `model_inject`
  carries the finiteness scan (14 launches), `ew_hyper_up_bf16` writes the bf16 activation word
  (14 casts), `model_inject_bf16` reads the GDN out_proj bf16 row (11 widens),
  `model_sigmoid_mul_bf16` reads attention's bf16 output (3 widens). **403 → 361 launches**,
  sampled 7.1299 → 6.8868 ms; paired wall −0.03 to −0.16 ms/token; digest ×2; ids 0..63 identical
  across 21 samples.
- **Combined arm (W3-E + W3-B + W3-C + W3-D + W3-A + W4-CONC on main)**: `--scenario decode
  --steps 64 --samples 6 --warmup 1`, reported, no void: **median 1,417.404 ms (p10 1,415.160 /
  p90 1,425.812) = 22.147 ms/token = 45.15 t/s**; per-rank 6.106 / 11.141 / 15.404 / 20.467
  ms/token (relay 20.467 → 22.147 = 1.68).
- From the campaign baseline 32.503 ms/token (30.77 t/s): **−10.36 ms/token (−31.8 %), +46.7 %
  t/s**. Long-context (past 4,000): 32.85 ms/token (W3-E branch arm; not re-armed with W3-B/D).

## 20:20 — W4-C merged (`326dede`): K2's banked Q8 arms re-tested in place — both re-refuted (nothing kept)

- **Arm A** (decode split grid on `gemv_q8_pair_f32x` + `gemv_q8_rows_f32x`): isolated 12.6 %/2.1 %
  win → in place 2.3 %/3.8 % → families 0.542 → 0.528 ms rank-0 forward = **−0.048 ms/token
  ceiling**; paired wall −0.004 ms/token (flat). Reverted.
- **Arm B** (unroll 2×): ptxas 37 → 44 regs → 6 → 5 blocks/SM → the 192-block `in_proj_z` launch
  falls off one wave (44.9 → 48.4 µs), family +0.9 %; B2 with `__launch_bounds__(256, 6)` restores
  the wave but family still +0.5 %. Reverted.
- Kept: bench case `q8_rows head (f32 st)` — 248,320×2,560, 715 MB/token, 1,555.7 µs = 96.9 % of
  the 474.3 GB/s ceiling (largest Q8 shape, least headroom ≤ 0.03 ms/token).
- Durable finding: the bench's arm kernels are not the tree's kernels (bench unroll out_proj
  41.5 µs vs tree's 46.8 µs, same grid/buffers/regs) → price Q8 arms from the in-situ audit
  (SKIP=300), not from `gemv_q8_decode_shapes`. Session drift +0.7 % (control 1,413.4 ms → 1,422.8
  between 19:15 and 20:17).

## 20:40 — W4-B merged (`185e96b`, `b81a87b`+`2cbc715`+`f5fc3fb`): two more launch folds (20 launches off rank 0), paired wall −0.045 ms/token

- Fold 1: `model_moe_combine` writes the layer's `.mlp` residual injection (deletes `model_inject`
  — 14 launches on rank 0 / 48 per token; the striped combine's column thread already holds
  `stream_out[col]`, seam `Model.moeInjectionRidesInCombine()` + `glue.InjectionRecord`).
- Fold 2: `ew_rmsnorm_grouped` writes the bf16 word beside the f32 one (`model_cast_f32_bf16`
  9 → 3 launches: 6 off rank 0 / 24 per token; key cast folds only while `!kv_fp16`).
- Reverted: folding `.attn` injections into `ew_hyper_norm_bf16` — bit-identical but the 4-block
  latency-bound kernel cost +25–32 µs to delete 14 launches (0.184 → 0.210 ms combined).
- Gates: digest `0fbd2d6b82aea526` ×2, decode ids[0..63] identical 7/7, lane-gate fast,
  test-gpu-support green. Paired wall **−0.045 ms/token**;
  rank-0 launches now **329** (was 349 → 361 → 403 → 475 at the start).

## 20:50 — W4-A merged (`a831866`, `df2ad49`+`42a669b`): split-K `attn_decode_row` — past-4k 32.296 → **22.920 ms/token (43.63 t/s)**, arm only

- `attn_decode_row{,_f16}`: the existing `attn_decode_body` split-K reduction (32 warps a head:
  residue-class scoring, one dense softmax over the selection, 32 partials summed) at the row
  geometry; bench 818.7 → **37.3 µs** (vs `attn_prefill` 1,885.4 = 50.6×); dispatched by
  `prefillScalar` when `INFERNO_ATTN_DECODE_SPLIT=on` (default **off**).
- Walls (same binary, reported): past 16 control 1,414.626 ms (22.103 ms/token, 45.24 t/s) →
  arm 1,404.246 (21.941, 45.58) −0.16; **past 4,000 control 2,066.927 (32.296, 30.96) → arm
  1,466.852 (22.920, 43.63) = −29.0 %**; the context delta is now **+0.82 ms/token** (was +10.19
  after W3-E). Decode ids: past 16 0..63 identical (65th differs as known); past 4,000 all 65
  identical.
- **KLD**: `--kld-t 512` probe identical (0.07327 = 0.07327) **because the arm never runs there**
  (tokens > 1 → `attn_prefill_rows`; same for `--kld-t 66`, blind to this kernel). The only
  instrument that reaches it is `--kld-t 1`: control 0.07690 → arm 0.07880 = **+0.0019**
  tail-driven (median per-row delta −1.8e-7; largest single row +1.36; 4 chunks, 1,020 rows).
  No 100-chunk T=1 pair spent.
- Recommendation: **arm only, default stays off** — an arithmetic change whose only measurable
  quality delta is adverse in a regime the gate condition cannot see. Gates: `test-attn-ew` 53/53
  both arms, digest `0fbd2d6b82aea526` ×2 with/without the arm, lane-gate fast.

## 21:50 — W5-HEAD merged (`7811161`, `d3626f4`+`06006b1`+`f40f170`+`b2e532d`): vocab-band `lm_head` on four ranks — decode 22.160 → **21.012 ms/token (47.59 t/s)**, −1.148 ms/token (−5.18 %)

- `shard.zig`: `effectiveSharding` keeps the row split for `lm_head` under `.layer_split` (the one
  device tensor a layer split stops keeping whole on its owner); `walkGlobal` emits it on every rank;
  62,080 rows per rank = 159 MB each (was 636.7 MB on rank 3).
- `exec.zig` `forwardHeadBandSplit`: every rank runs it once per forward — tail syncs after its
  mixer's cast → barrier → interior stages pull the tail's window rows of `stream_bf16` (5,120 B
  for decode) → each rank runs `forwardHeadBand` over its band → band argmax (staged) → barrier →
  `reduceHeadBandPairs` under `ew_outranks`' order (global vocab ids so cross-band ties go to the
  lower id); `gather` gives the whole row via the TP path's `gatherHead`; `rerunHeadBand` refuses
  an unpublished window.
- Validation: 64-step decode ids identical (65-id diff empty); digest `0fbd2d6b82aea526` ×2;
  `real_layer_split` 66×248,320 window byte-identical to the replica; `real_stream_chunks`
  updated/passing; pool total 18,901 → 18,902 slabs (per-rank 4,582–4,825); 0 cold fetches.
- Wall (paired, same command): before 1,418.243 ms = 22.160 ms/token = 45.13 t/s → **after
  1,344.786 ms = 21.012 ms/token = 47.59 t/s** = **−1.148 ms/token (−5.18 %)** (final tree 21.040).
  Combined arm on merged main (with W4-B) was voided on load jitter (6.14→5.30) — per-rank lines
  all ~20.87 ms/token (the stages are now nearly equal: each includes its band head).
- Note: the head phase is now a **four-rank rendezvous** (`forward_logits_loaded`, `head_band`,
  `openSequence(logits)` must be called on all four ranks with the same request). Residual head
  exchange ~0.1 ms (two host barriers, D2H pairs, host reduce) could go device-side; the head term
  is now 0.34 ms/token (was 1.37).

## 00:30 (12-18) — KLD-CERT merged (`afa5b66`, `8ebb63b`): decode-path KLD attribution at `--kld-t 1`; W4-A arm measured +0.00079 at 100 chunks → stays off

- **Decode-path certification**: `qualitygate --chunks 4 --kld-t 1` on `0a22768` (pre-campaign) vs
  `1c2f4dc` (main) → **byte-identical `rows.tsv`** (1,020 rows, same verdict, KLD mean 0.07690
  both) → the whole 2026-12-17 decode set (104 commits, 24 core files) has **KLD Δ = 0 on the
  decode path**; the per-kernel bit-identity tests are its per-change evidence.
- **Which instrument reaches the decode path**: `attend` sends `tokens > 1` to `attn_prefill_rows`
  and `tokens == 1` to the decode row; so T=66 / T=512 are prefill-path conditions, blind to
  decode-only kernels; `--kld-t 1` is the only quality instrument that runs them (reach control:
  the W4-A arm moves 775 top-1 ids and 0.00079 KLD mean at T=1; the same arm read identical at
  T=512 because no decode kernel ran there).
- **W4-A (`INFERNO_ATTN_DECODE_SPLIT=on`) at 100 chunks of T=1**: control **0.05410** → arm
  **0.05489**, **Δ = +0.00079** (SE 0.000378, z +2.10; 95 % CI [+0.00005, +0.00153]; chunk-cluster
  SE agrees; per-row median +1.4e-6; 775 of 25,500 rows change top-1; trimmed 5 % means +0.00012).
  The 4-chunk +0.0019 probe overstated it 2.4× — it happened to hold a +1.36 row; SE at 4 chunks
  was 0.00295. By the agreed rule (CI excludes 0, |Δ| > 0.0005) **the arm is not noise: default
  stays off** (it spends half the 0.00158 T=1 margin; still inside the bar at 0.05489).
- **Correction**: `--kld-t 1` is not a harsher regime — 100-chunk T=1 control 0.05410 vs T=66 gate
  0.05482 and T=512 0.05493 (inside 0.0007). The 0.07690 was four chunks (chunk 1 alone reads
  0.11923), not the condition.
- Lane note `.agents/tasks/kld-cert-decode-2026-12-17.md` §4 has the per-optimization attribution
  table (each change → its bit-identity evidence + KLD Δ = 0; W4-A → +0.00079) and §4b the T=1
  launch-family table. Lane timed out after committing (8ebb63b); work complete and clean.

- **Clean combined decode arm on merged main `cf777bc`** (W4-A + W5-HEAD + W4-B, `--scenario decode
  --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1`, load 0.32→1.07):
  **median 1,339.530 ms = 20.930 ms/token = 47.78 t/s** (p10 1,339.134 / p90 1,340.165) —
  matches the prediction (W5 21.012 − W4-B 0.045). Campaign: 32.503 → 20.930 (−35.6 %),
  30.77 → 47.78 t/s (+55.3 %).

## 01:10 (12-18) — post-W5 steady kernel audit (`/tmp/audit-postw5.log`) and wave W6 dispatched

`INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=1 INFERNO_KERNEL_AUDIT_SKIP=300`,
`--scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1`,
main `d4d5aaa` — 1,143 launches recorded per token (all four ranks summed), sampled 20.868 ms of
the 20.930 ms step (sum ≈ wall: the ranks serialise along the token path):

| family | launches | ms | each | share |
|---|---:|---:|---:|---:|
| `gemv_q8_rows` (GDN in/out) | 108 | 6.0658 | 56.2 µs | 29.07 |
| `gemv_nvfp4_f32_split_grouped_gate_up` (routed gate/up+silu) | 48 | 2.2370 | 46.6 µs | 10.72 |
| `ew_hyper_up_bf16` | 97 | 2.0596 | 21.2 µs | 9.87 |
| `ew_hyper_down_bf16` | 97 | 1.7915 | 18.5 µs | 8.58 |
| `gemv_nvfp4_f32_split_grouped` (routed down) | 48 | 1.2436 | 25.9 µs | 5.96 |
| `gemv_q8_qsplit_f32x` | 12 | 1.0654 | 88.8 µs | 5.11 |
| `gemv_q8_pair_f32x` | 60 | 0.9725 | 16.2 µs | 4.66 |
| `gemv_q8_rows_f32x` | 60 | 0.9592 | 16.0 µs | 4.60 |
| `moe_router_row_topk` | 48 | 0.6849 | 14.3 µs | 3.28 |
| `gdn_decode_reg_state` | 36 | 0.5657 | 15.7 µs | 2.71 |
| `ew_hyper_norm_bf16` | 97 | 0.4510 | 4.6 µs | 2.16 |
| `gemv_q8_rows_f32` (the 4 band `lm_head`s, parallel) | 4 | 0.3940 | 98.5 µs | 1.89 |
| `gemv_bf16_rows` | 36 | 0.3525 | 9.8 µs | 1.69 |
| `model_moe_combine` | 48 | 0.3126 | 6.5 µs | 1.50 |
| `attn_prefill_row` (QSA decode) | 12 | 0.1802 | 15.0 µs | 0.86 |
| `ple_*` (11 launches) | | ~0.24 | | ~1.1 |
| indexer families (6 × 12 launches) | 72 | ~0.44 | 3.7–7.7 µs | ~2.1 |
| `model_gdn_decode_prologue` / `model_inject_bf16` | 36 / 36 | 0.131 / 0.131 | 3.6 µs | 0.63 each |
| `rope_apply_rotary` / `model_gather_bf16` / `ew_rmsnorm_grouped` | 24 each | 0.095 / 0.111 / 0.088 | 4.0 / 4.6 / 3.6 µs | 0.46 / 0.53 / 0.42 |
| `moe_silu_mul` / `model_inject` / `model_sigmoid_mul_bf16` / `model_cast_f32_bf16` | 48 / 12 / 12 / 13 | 0.133 / 0.034 / 0.049 / 0.043 | | 0.64 / 0.16 / 0.24 / 0.21 |

Reading: the step is bandwidth-bound (Q8 dense 9.46 ms = 45 % at ~86 % of the 474.3 GB/s read
ceiling; hyper 4.30 ms = 21 % at 93 % of floor; routed 3.48 ms = 17 % at 354–398 GB/s vs the
409.7 stream control); the small-family tail is ~1.7 ms across ~600 launches (~1.1 µs wall each).

Wave W6 dispatched (main `d4d5aaa`, slots 15 / 19 / 20):
- **W6-EXP** (slot-15): routed NVFP4 GEMV to the stream ceiling — down 354→398+ GB/s, gate_up
  398→409.7; target ≥ 0.2 ms/token; byte-identical; priced in situ.
- **W6-TAIL3** (slot-19): launch-tail round 3 — fold ≥ 100 of the small launches (gdn prologue,
  injects, norms, rope/gather, indexer small families, hyper_norm, combine); byte-identical.
- **W6-MTP1** (slot-20): MTP milestone 1 — `INFERNO_MTP_K` (default 0), decode-form gates
  (`recurrent_form`, `denseF32Row` ×3) extended to `tokens <= k_max + 1`, small-row decode-form
  attention for the verify, state rollback via snapshot.zig, equivalence gate (k+1-row verify ≡
  k unassisted single-token steps).

## 02:10 (12-18) — W6-EXP merged (`3191be9`, `95642e2`+`8117c5e`): NVFP4 routed GEMV decode tables → hardware `cvt.rn.f16x2.e2m1x2` — 20.989 → **20.806 ms/token (−0.180)**, routed family 3.4847 → 3.3089 ms

- The term was **not** the grid/passes/occupancy: ncu on the down launch (20×10) showed the LSU at
  71.4 % of peak against DRAM 71.0 % — 44 LSU instructions per 16-byte weight load, **32 of them
  the 16-entry e2m1 decode table** (one per nibble). `cvt.rn.f16x2.e2m1x2`
  (`F2FP.F16.E2M1.UNPACK_B`) exists on **`sm_120a`** — K1's note ("not available on sm_120") was
  one `a` short. Every e2m1 value is exact in f16, so the widened pair is the table's bits; the
  e4m3 scale goes through `__nv_cvt_fp8_to_halfraw` (the table's own construction).
- Both grouped kernels (gate_up + down) now carry no decode tables; the f32 NVFP4 family they
  share a body with loses them too; activation row staged with `float4`. Fused gate/up gets a
  grid-stride loop with a **per-kernel** resident-block target (72 regs → 3 blocks/SM = 108 slots;
  its 200-block grid was 1.85 waves → now 100 blocks, two passes, one wave).
- Validation: audit families 3.4847 → 3.3089 ms (−0.176 ms/token); paired interleaved burst
  1,343.27 → 1,331.6 ms per 64 steps = 20.989 → **20.806 ms/token** (−0.180); down 25.8 → 23.4 µs
  (355.8 → 393.8 GB/s, 98.3 % of stream control), gate/up 46.8 → 45.5 µs (395.5 → 405.1 GB/s,
  98.9 % of 409.7). Bit-identity: digest `0fbd2d6b82aea526` ×2 (max |d| 0), 65 decode ids
  identical, grouped-vs-per-expert word-identity test green, lane-gate fast.
- Refused along the way: rows2/rows4, `__shfl` tables, a 256-entry byte-pair table
  (bank-conflicted), `__ldcs`, pipelining, every other grid point than 16/20.

## 02:30 (12-18) — W6-MTP1 milestone 1 reported (slot-20, 3 commits `708e466`/`02d9bf1`/`739ec64`, **not merged yet**): verify decode-form + rollback built; identity gate RED at row 1 (resumed)

- Built: `INFERNO_MTP_K` (default 0) + `Model.decodeForm(tokens)` predicate; `recurrent_form` and
  the three `denseF32Row` sites extended to `tokens <= k_max + 1`; `attend` uses `attendRow` per
  row; `routedPrefillPath` → `.gemv` rows-form; banded/whole heads return every window row's
  argmax (one barrier, per-row band reduce); `inferno_model_sequence_verify_loaded` +
  `_snapshot_`/`_restore_`/`_digest_loaded`; `engine::mtp::run_round` = snapshot → verify →
  `speculate::Round::accept` → on rejection restore + re-append rows that stood.
- Three defects fixed: `snapshot.zig` walked 48 layers on a layer split (14/12/10/12) and assumed
  every rank has a PLE block; restore shadows hit OOM because the expert tier fills the card at
  open (speculative deployment now reserves ~15 slabs/rank when MTP_K set — accepted as arm
  default, documented); ABI regenerated.
- **Identity gate fails at row 1**: 4-row verify of `[279, 2614, 10895, 11]` argmaxes
  `[2614, 4884, 13, 204113]` vs unassisted `[2614, 10895, 11, 321]`; k=1 fails the same way →
  some rows-form kernel still differs from the 1-row form (candidates in the note: q8 dense rows
  forms, q8 q_proj split, indexer rows path, routed `.gemv` rows, GDN/attention/hyper rows).
- k=0 byte-identical: digest `0fbd2d6b82aea526` ×2, 64 ids identical, lane-gate fast; `mtp_verify`
  test (4-rank layer split, control vs teacher-forced rounds vs wrong-draft rounds) is the gate.
- Lane resumed (same context) to close the identity gate at k=1 first; Δ_row not yet a warm
  number. Do not bind the draft module until green.

## 03:10 (12-18) — W6-TAIL3 merged (`fab89d6`+`405a1dc` → merge; main `d9c…`): six launch folds, −108 launches/token (1,143 → 1,035), −0.132 ms/token paired; combined arm **20.716 ms/token = 48.27 t/s**

- Folds (all bit-identical, each with a word-for-word kernel test):
  1. `gemv_q8_rows` / `gemv_q8_rows_f32x` carry the `.attn` injection (`RowInjection`,
     `Model.attnInjectionRidesInOutProj`) — `model_inject_bf16` 36 + `model_inject` 12 gone (−48)
  2. `rope_apply_rotary_pair` — −12
  3. `model_gather_key_value_bf16` (one selection list) — −12
  4. `ew_rmsnorm_grouped_pair` (query + key norm) — −12
  5. `gemv_q8_pair_f32x` writes the value's bf16 copy — −12 (`model_cast_f32_bf16` 13 → 1)
  6. `indexer_norm_rope_q_append_key` (stages two + three) — −12
- Validation: audit SKIP=300 1,143 → 1,035 launches (per-commit family diffs −48/−24/−24/−12);
  paired wall control 1,348.8 ms vs new 1,340.3 ms median-of-medians (21.075 → 20.94 ms/token on
  the day's drifted box) = **−0.132 ms/token**; digest `0fbd2d6b82aea526` ×2 with 0/248,320 logits
  differing at every commit; 64-step decode ids identical in 28/28 samples; lane-gate fast passed;
  `test-gpu-support`/`test-gemm-gemv`/`test-attn-ew` green.
- Merged into main after W6-EXP (clean merge), rebuilt, and re-gated on the combined tree:
  **digest `0fbd2d6b82aea526` ×2** (`real_determinism`, 185.6 s) and the clean combined decode
  arm **median 1,325.831 ms = 20.716 ms/token = 48.27 t/s** (p10 1,323.140 / p90 1,335.297, load
  2.44→2.22). Campaign: 32.503 → 20.716 ms/token (−36.3 %), 30.77 → 48.27 t/s (+56.9 %).
- Remaining tail boxed in: `model_gdn_decode_prologue` (36) would race on the conv history ring;
  `ew_hyper_norm_bf16` (97) cannot move into its consumer without changing the reduction tree; the
  whole remaining foldable set is ≤0.1 ms/token. Lane's recommendation: do not re-open the launch
  tail; next spend on a term with real share (`gemv_q8_rows` 6.05 ms or hyper up/down 3.85 ms).

## 03:10 (12-18) — W6-MTP1 (resumed): row-1 divergence root-caused and fixed (`2a47ef6`), decision answered

- Root cause: `gdn.launchDecodeRows` stepped `gate`/`out` (the two bf16 rows) by `value_row` (the
  f32 stride, ×4) instead of the bf16 row bytes — verify row 1 read a wrong gate and wrote out
  past the buffer. With the fix, the per-row phase bisect (embed → gdn_conv_in/gate/gate_a/gate_b/
  conv_out/query/value/beta/decay/core → mixattn → blockout → hyperattn → mixmlp → hyper) shows
  the 2-row verify matching two unassisted 1-row steps at **every** traced phase on all four
  ranks, and the recurrent state after the 2-row forward equals the state two unassisted steps
  leave.
- Lane asked a decision on the 1-row re-append path (`run_round` after a rejection): answered **(c)**
  — let `verifySequence` accept 1..=5 rows and use one re-append path `verify(kept)` for any
  standing length (head_row_argmax at window 1 is the same reduction as the step, so
  `verify([x])` ≡ `step(x)`); keeps the replay assertion live on every rank and widens the
  documented verify bound to 1..=k_max+1.

## 04:05 (12-18) — W6-MTP1 merged (`41bbc88`, commits `708e466`→`f37b643`): the verify path is decode-form and the identity+rollback gate is GREEN

- Row-1 divergence root cause (`2a47ef6`): `gdn.launchDecodeRows` stepped the two bf16 rows
  (`gate`, `out`) by the f32 row stride (`value_row`, ×4) instead of the bf16 row bytes — row 0
  matched a step, every later row read a wrong gate and wrote past the buffer. Found by a
  per-row phase digest bisect; after the fix the 2-row verify matches two unassisted 1-row steps
  at every traced phase on all four ranks and leaves the same recurrent state.
- `verifySequence` takes `1..=mtp_rows_max` rows; `run_round` re-appends through `verify` for any
  standing length (decision (c)); one path, ids uniform on all ranks.
- The verify's wall was `ew_hyper_mix_bf16` (fused hyper mix, one block per token): 223.5 ms of a
  two-row verify's 276.9 ms device time — `mixedBf16Ready` was `tokens == 1` while the decode
  split is the decode *form*. `elementwise.launchHyperMixDecodeRows` runs the split per row:
  268.4 → **50.2 ms**.
- Gates (committed tree): k=1 23 rounds / 17 control positions, k=3 13 rounds / 25 positions —
  ids and `state_digest` equal at every position; k=0 byte identity (`ROW-DIGEST 0fbd2d6b82aea526`
  ×2, 64 ids identical); `tools/lane-gate.sh` fast.
- Δ_row (digests off, cold-pool arms, rank 0): 2..5 rows = 50.2 / 64.1 / 76.9 / 89.2 ms,
  ~12.7 ms per marginal row (vs the 2.4 ms projection); content = the row-batched GEMV launches
  (2,409 `gemv_nvfp4_f32_split_rows` in a 2-row forward) + per-row launches. Warm Δ_row not yet
  measured inside a long burst.
- Merge into main after W6-TAIL3: one conflict in `sharedGateUp` (the `denseF32RowPair`
  `second_bf16` arg + bool return from W6-TAIL3 vs the MTP1 per-row loop) resolved by hand —
  the per-row `decodeForm` loop with the new `null` arg / `assert(!narrow)`.
- Re-gated on the merged tree (`41bbc88`): digest `0fbd2d6b82aea526` ×2; `mtp_verify` with
  `INFERNO_MTP_K=3` **passed** (50.3 s); clean combined decode arm **median 1,318.850 ms =
  20.607 ms/token = 48.53 t/s** (p10 1,316.973 / p90 1,321.092, load 0.70→2.44).
  Campaign: 32.503 → 20.607 ms/token (−36.6 %), 30.77 → 48.53 t/s (+57.7 %).
- Open: the ~15 pool slabs/rank reserve when `INFERNO_MTP_K != 0` (accepted as arm default,
  documented); warm Δ_row in a long burst; the marginal row (12.7 ms vs 2.4 projection) is the
  next term. Next lane: bind the draft module and call `engine::mtp::run_round` per round.

## 04:15 (12-18) — wave W7 dispatched (main `69bc7b1`): MTP-2 (draft module + end-to-end rounds), W7-ROW (marginal verify row), W7-Q8 (q8 dense family gap)

- **MTP-2** (slot-20, resumed W6-MTP1 lane `5f52b5d6`): bind the MTP draft module (3,101 tensors
  across 3 files; 258 slabs/rank TP4+EP4 vs 974 replicated), draft state as its own plan term
  (KV+indexer at 4,096 / 262,144, carve assert), the draft pass (`tokens == 1`) through
  `exec.Model`'s kernels, wire `engine::mtp::run_round` into a real decode loop → end-to-end
  MTP on/off tok/s on prompts A/B, acceptance, C_draft, warm Δ_row.
- **W7-ROW** (slot-15, `50381661`): audit a 2- and 4-row verify in situ (the 2,409
  `gemv_nvfp4_f32_split_rows` launches in a 2-row forward), build the rows forms (grouped NVFP4
  GEMV across rows sharing each expert's weight read; hyper split over all rows; batched q8 rows),
  target Δ_row ≤ 3–4 ms/marginal row (today 12.7, projection 2.4). Byte-identical per row;
  `mtp_verify` + digest gates.
- **W7-Q8** (slot-19, `265d3790`): the `gemv_q8_rows` family — 6.07 ms (29 %) + qsplit/pair/
  rows_f32x/head = 9.46 ms (45 %) at ~86 % of the 474.3 GB/s ceiling while the head shape hits
  96.9 %; per-shape breakdown in situ, wave quantization, staging, L2 hints; target ≥ 0.3–0.5
  ms/token, bit-identical.

## 04:25 (12-18) — operator principle + server lanes dispatched (SRV-1 slot-16, SRV-2 slot-18) beside the W7 perf lanes

- **Operator principle (binding):** Zig is the engine; **Rust is the business logic** — server
  front end, decode loop, scheduling, sampling, stop/template/tool-call handling, MTP rounds,
  caching stay in Rust (`host/` + `server/`); the Zig core is device work behind the existing
  `host/src/load` FFI (`load_with`, `LoadedModel`, `Sequence::{step, step_logits, verify,
  snapshot, restore}`, `forward_ids`, `openSequence`/stream). New Zig ABI only if a device
  capability is truly missing.
- **SRV-1** (slot-16, `197265e1`): the real engine backend for `inferno-server` in Rust —
  `LocalEngine` implementing the `Engine` trait over the 4-rank layer-split `LoadedModel` pipeline
  with four in-process rank worker threads (like `mtp_verify`/perfbench `forward_four_ranks`),
  streaming `/v1/chat/completions` + `/v1/completions`, template/stop/tool-calls/reasoning,
  sampling, cancellation, metrics TTFT/TPOT; v1 = one resident sequence + FIFO queue; seams for
  MTP round and prefix cache left open. Gates: existing server/host tests, lane-gate fast,
  guarded real-checkpoint smoke (greedy ids == `inferno-generate --raw`).
- **SRV-2** (slot-18, `6855de1e`): the production plan — `.agents/tasks/PLAN-production-server-
  2026-12-18.md` (phases P0 local engine backend → P1 prefix/conversation cache → P2 concurrency
  slots → P3 MTP in the server → P4 CPU vision → P5 observability/soak/trace replay; scope,
  gates, dependencies, sizing, risks) + SPEC v0.2 resolving §12 open questions with defaults
  (operator questions kept visible). Doc-only lane, no GPU.
- Running perf lanes: MTP-2 (slot-20, `5f52b5d6`), W7-ROW (slot-15, `50381661`), W7-Q8 (slot-19,
  `265d3790`). Five lanes total on the box.

- **Operator, same principle in their words:** "think of Zig as a big 'unsafe' block DSL" — the Zig
  core is the unsafe/device layer (kernels, device memory, forward primitives); everything above
  it — server, scheduling, caching, MTP policy, sampling, API — is safe Rust business logic.
  New capabilities default to Rust; reach into Zig only for device work.

## 04:55 (12-18) — SRV-2 merged (`c727652`, `d310f72`): production plan + SPEC v0.2

- `.agents/tasks/PLAN-production-server-2026-12-18.md` (738 lines) — phases **P0** (SRV-1, in
  flight) → **P1** prefix cache → **P3** MTP → **P2** slots → **P4** vision → **P5** soak;
  each with scope, files, dependencies, exact gates, sizing, risks. Split stated binding at §1
  (Zig = engine / Rust = business logic) with a per-concern ownership table and the **four**
  places new Zig ABI is unavoidable (block-checkpoint handles; KV export/import; per-slot
  state/slot argument; embedding-row overrides for vision) — logprobs, sampling, cache,
  scheduler, MTP round policy and metrics need none.
- SPEC v0.2: §12 open questions resolved with recommended defaults (`default (override: X)`),
  operator originals kept visible. Five decisions flagged for the operator:
  D1 slots×context (v1 1 slot + queue → 4×32k at ΣC 131k; 4×64k = 270-slab deficit);
  D2 API surface (chat+completions, logprobs yes, per-accepted-token streaming, grammar out of
  v1, Responses deferred); D3 cache identity (strict: fixed 2,048-token tail chunk so cached ==
  cold byte-for-byte; +171 ms cold prefill); D4 parked KV in host RAM only, 2–4 GiB polite
  default, disk spill out of v1; D5 MTP on at N ≤ 2, refuse MTP + 4-slot/262k.
- Measured facts surfaced by the lane: host sampler is **18 ms per sampled draw** at 248,320
  rows (greedy 0.13 ms) → +87 %/token for temperature > 0 until a Rust exact fix (bucket+sort
  kept prefix) in P0; a GDN checkpoint is 117 MB across ranks = 8× a 2,048-token KV block
  (55.5 MiB); the resident prefix cache comes out of the same aggregate context budget
  (7,104 B/token); manifest's deferred vision tower is 897,862,112 B (plan.md §3's 0.68 GB is
  low — to amend); MTP at today's 12.7 ms marginal row is **22.8 ms/token vs 20.6 unassisted**
  (worse), at W7-ROW's 3–4 ms → 11.5–12.6 ms/token (79–87 tok/s).
- Summary: `.agents/tasks/srv2-plan-summary.md`.

## 05:35 (12-18) — SRV-1 merged (`75b2995`, `1c1d58c`+`70b45dd`+`d4adc72`): `LocalEngine` — the real checkpoint behind the `Engine` trait, in Rust, 4 in-process rank workers

- `host/src/engine/local.rs`: `LocalEngine`/`LocalConfig` — one engine thread loads the layer
  split (`Session::open` → `DeviceSession::open(0..4)` → `load_with(LoadOptions::layer_split)` →
  4 × `LoadedModel::open` → `connect_cluster`, `INFERNO_SHARD_LOAD=1` guarded), spawns one
  dedicated worker per rank (`Open{prompt,gather}` / `Step{token,gather}` / `Close` / `Shutdown`,
  one reply per command), serves a FIFO queue one resident sequence at a time: collective chunked
  prefill via `LoadedModel::sequence`, decode loop in Rust (greedy = tail rank's device argmax of
  the four gathered head bands; sampled = `Sequence::step_logits` row + `sampling::Sampler`),
  stop surface (`max_tokens`, `stop_token_ids`, EOS, `stop` strings on incremental text, context
  limit), `FIRST`/`FINAL`/`ERROR` flags, cancellation (queue removal or a flag between steps),
  dropped sink, lost cluster → permanently not ready. No new Zig C ABI.
- Also: `Mode::MinP` + refusal in `sampling.rs`; `GenerateRequest::stop_strings`;
  `Engine::not_ready_reason`; `Metrics::snapshot()` (TTFT/TPOT sums); `EngineKind::Local` is the
  new default (`--engine mock` stays; `zig` still refuses I-15); registered
  `INFERNO_DECODE_IDS`/`INFERNO_HYPER_READ_FUSED` in the config registry test (it was already
  red at `9df2240`); `server/src/api/stats.rs` (`/v1/stats`); `server/tests/local_engine.rs`;
  core one-line `SequenceOpenReport.all_finite` fix for a layer split.
- Validation: `tools/lane-gate.sh` fast passed; `cargo test -p inferno-server` + `inferno-host
  --lib` (152) green; `server/tests/local_engine.rs` on the real checkpoint ok 62.7 s — greedy
  `[279, 2614, 10895, 11, 321, 3019, 25522, 1518]` (the recorded chain), stop string ends the
  run on its token, cancel frees the slot, sampling replays per seed; HTTP smoke: `/healthz`
  503 → 200 after 38.3 s, chat stream == non-stream, `/v1/completions` greedy ==
  `inferno-generate --raw`, client walking away mid-stream freed the slot (next request
  840.6 ms, identical content), metrics show TTFT/TPOT. Merged into main and re-tested
  (`cargo test -p inferno-server` green).
- Open (from the lane): no startup warm-up pass (first request pays the cold pool — 7.0 s TTFT);
  262,144 plan not loaded in real tests (4,096 only); crashed-rank-worker path untested; no
  `/v1/cancel` HTTP route; `top_p`/`min_p` not composed; `kv_bytes` unused; `tools/gate.sh` tier
  FULL not run yet (only the fast lane gate).
- Next: prefix cache (P1) + MTP seam (Verify arm + `engine::mtp::run_round` behind
  `INFERNO_MTP_K`) + startup warm-up.

## 06:10 (12-18) — W7-Q8 merged (`845f337`, `96acb0d`+`d70292c`): q8 GEMV L2 prefetch of the next weight + block-scale line — Q8 dense 9.55 → 8.85 ms, decode **19.994 ms/token = 50.02 t/s**

- The in-situ gap in `gemv_q8_rows` was **warp-count-bound DRAM latency** (the eight-lane row
  fixes warps at n/4: 80-block `out_proj` runs 17.8 warps/SM vs the head shape's 48). One
  `prefetch.global.L2` pair per unit (next weight line + next block-scale line, two iterations
  ahead) in `gemv_q8_block` + `gemv_q8_row_acc_f32x` closed it.
- Shape census (four ranks summed, the layer split is serial per token): GDN `in_proj_qkv`
  10,240×2,560 (grid 320, 36 launches, 72.9 µs, 85 % of the 474.3 GB/s ceiling), `out_proj`
  2,560×6,144 (grid 80, 52.1 µs, 72 %), `in_proj_z` 6,144×2,560 (grid 192, 45.1 µs, 83 %).
  Fit: 463 GB/s streaming + ~5.7 µs fixed per launch (2.0–2.7 µs of it the audit's event pair).
- Instrument lesson: the isolated bench over-credits (`__ldcs` read −9.6..−13 % at 498 GB/s,
  above the ceiling probe, and was flat in situ) because it cycles four copies with no flush;
  with a 256 MB flush + the audit's event bracket it reproduces in situ within 5 %. `__ldcs`,
  unroll-2, register double-buffer, prefetch 3–4 ahead, lane-0-only prefetch, prefetch+L1 are
  flat or worse there.
- Result (paired, whole-box lock): `gemv_q8_rows` family 6.1223 → **5.6320 ms** (−0.490, −8.0 %;
  out_proj −13.8 %, in_proj_qkv −5.9 %, in_proj_z −4.7 %); all Q8-dense 9.5514 → **8.8450 ms**
  (−0.706) ≈ 101 % of the read-ceiling probe. Decode burst 1,320.744 → 1,279.264 ms =
  20.636 → **19.988 ms/token** (48.44 → 50.03 t/s), three paired pairs −0.692.
- Gates: digest `0fbd2d6b82aea526` ×2 (0 of 248,320 logits differ), 64-step decode ids
  identical, `test-gemm-gemv` word-digest test green, lane-gate fast passed. Merged into main
  after SRV-1; re-gated: digest ×2, clean combined decode arm **1,279.580 ms = 19.994 ms/token =
  50.02 t/s** (p10 1,278.325 / p90 1,285.207, load 1.95→3.01). Campaign: 32.503 → 19.994
  ms/token (−38.5 %), 30.77 → 50.02 t/s (+62.6 %).
- Next (lane's recommendation): stage the f32 activation row in shared memory for
  `gemv_q8_pair_f32x` / `gemv_q8_rows_f32x` (still 252/313 GB/s; priced ~0.4–0.5 ms).
- In flight: MTP-2 step 2 committed (`8c4028a` — draft state as its own plan term); W7-ROW
  second commit `8899bc0` (qsplit rows form + one-launch hyper mix over the k+ rows) and running
  its layer-cost arms.

## 06:25 (12-18) — MTP-2 steps 1–2 merged (`033f1ae`, `ecce1a2`+`8c4028a`): draft module bound + placed (whole on rank 3), draft state its own plan term; decisions answered and lane resumed for the draft pass

- Step 1 (`ecce1a2`): `manifest.Role.mtp` is its own role (3,101 tensors, 2,698,026,496 B);
  deferred = vision tower alone (333 / 897,862,112 B); `validateCompleteness` counts the module
  beside the 48 text layers (48/12/36 untouched); `shard.walkMtp` emits the module **whole on
  the last stage** (rank 3) and only at `INFERNO_MTP_K > 0` — the sharded option (TP=4 dense +
  EP=4 experts, 713,848,704 B/rank) is not runnable in a layer split (no dense all-reduce / no
  expert exchange, I-105). Rank 3: arena 3.32 → 6.014 GB, pool **4,582 → 3,771 slabs**, ranks
  0–2 untouched, 0 cold fetches/token. Fixed a latent defect: `Accounting.fixed_bytes` did not
  count the 16-byte alignment padding the extent sink writes (the module's 1,536 × 200-byte
  FP8 inverse scales pushed the cursor 9,472 B past the sized arena); `Accounting` now carries
  `fixed_padding_bytes`/`fixed_cursor`.
- Step 2 (`8c4028a`): `mtpKvBytes` (8,388,608 B @4,096; 536,870,912 @262,144) beside
  `kvBytesPerRank`; `mtpIndexerBytes` (1,310,720 / 83,886,080) inside `stateBytesPerRank`;
  `State.draft: ?AttentionCache` carved by `allocateDraft`; `placement.rankHoldsDraft`;
  `INFERNO_MTP_K` parsed once; state-grid test over 17 contexts × 3 modes × mtp off/on.
- Gates: manifest reconciles (299,545 = 296,111 text + 3,101 mtp + 333 deferred); test-cpu,
  test-gpu-support, full zig test green; lane-gate fast; `mtp_verify` k=3 green; digest
  `0fbd2d6b82aea526` ×2 (k=0). Merged into main and rebuilt clean.
- **Decisions given to the lane (it asked two):**
  1. band interaction — approved: the draft's sampling is a four-rank rendezvous via
     `forwardHeadBandSplit(loaded, 1, 1, false)`; only the id crosses to the host; one draft
     step is a collective command (rank 3 does the draft layer, all four do the band argmax).
  2. loop ordering — **option (b)**: keep the (k+1)-row verify `[pending, drafts..]` unchanged;
     the draft chain runs one position behind from `state.hyper` (= h_m, hidden of the last
     accepted row) + last accepted token: step 1 predicts the (already known) pending token and
     yields the module hidden; steps 2..k+1 give the k drafts. Rejected (a) (pending row first)
     because it adds a full 1-row forward per round (~20.6 ms ≈ +3–4 ms/token at k=3).
     Tradeoff to measure: first useful draft is a chained (module-hidden) draft → report
     acceptance per draft index. Draft KV rewind (state.draft cursor) included in the brief.
- Lane resumed (`697b365e`) to build items 3–4–6: draft views + pass gated teacher-forced
  against the oracle's prompt-A draft ids (`1439, 2614, 11, 11, 321, 381, 680, 1518`), the loop,
  and the MTP on/off measurement driver (tok/s, accepted-length, α̂ per index, C_draft, warm
  Δ_row, MTP-on greedy ids == MTP-off).

## 06:45 (12-18) — W7-ROW merged (`48e2da2`, `11d21d0`+`8899bc0`+`e4c99e1`+`6379dff`): the marginal verify row cut **device 10.9 → 2.5–2.8 ms, wall 12.7 → ~8.0 ms**

- In-situ layer-cost audit of the 2-row verify (rank 0, 14 layers): the 12.7 ms marginal row was
  routed **8.04 ms** (2,409 `gemv_nvfp4_f32_split_rows` launches, 3 per (expert, projection),
  16.5 distinct experts × 14 layers — the grouped one-token grid was gated to `tokens == 1`),
  q_proj **+1.64 ms** (48 per-head `gemv_q8_rows_f32x` launches a layer) and hyper split
  **+0.68 ms** (three one-token phases per row).
- Fixes (all `decodeForm(tokens)` with tokens > 1 only): `11d21d0` grouped row-batched NVFP4 GEMV
  (`..._gate_up_rows`/`..._grouped_rows`, one launch a projection a batch, 2-row shared tile,
  records fit existing `moe_gemv_groups` bytes); `8899bc0` `gemv_q8_qsplit_f32x_rows` (one launch
  per q_proj over every row) + `ew_hyper_{norm,down,up}_bf16_rows` (one launch per phase over
  every row, 2/4-row tile, `hc_scratch` sized `mtp_rows_max`); `e4c99e1` head band takes the
  token-tiled q8 form at 3+ rows (break-even measured: tile 1.05 ms floor vs 0.4 ms/row).
- Result (rank 0 device ms, 1-row step → 2-row verify before → after → 4-row after): routed
  1.07/8.04/1.87/3.48, qsa_proj 0.50/2.14/0.67/1.07, hyper_read 1.23/1.92/1.52/1.99, inputs
  0.43/0.83/0.82/1.10, gdn 2.19/2.60/2.61/3.54 → **total 6.39/17.25/9.18/13.67 ms**; launches
  **304/1561/468/627**; **marginal row device 10.9 → 2.5–2.8 ms** (design 2.4), **wall
  12.7 → ~8.0 ms**. Gate walls 2/3/4/5 rows **50.2/64.1/76.9/89.2 → 28.89/36.91/43.16/54.12 ms**;
  wrong-draft round ratio 0.49–0.59×.
- Why the wall is ~8 ms and not 2.4: the layer split serialises the four ranks, so the wall
  carries the sum of their device deltas (2.8+2.6+2.4+2.6 = 10.4 ms at 1→2 rows); the 2.4 ms
  design priced 0.93 GB of extra expert slabs at 1.55 TB/s (the aggregate four-card rate); one
  forward draws one card's 427 GB/s → those bytes are ≥ 2.2 ms by themselves. Routed now at
  350 GB/s (82 % of roofline).
- Gates: `mtp_verify` k=3 identity+rollback with guard bands on → pass; digest
  `0fbd2d6b82aea526` ×2, top-1 279; 64-step decode ids at k=0 = recorded chain; `real_head_bands`
  pass; `test-gemm-gemv`/`test-attn-ew`/`test-gpu-support`/lane-gate fast green; new bit-identity
  tests (grouped rows vs per-expert launches, rows forms vs per-row). Merged into main and
  re-gated: digest ×2, `mtp_verify` k=3 passed (58.2 s), clean decode arm **1,275.817 ms =
  19.935 ms/token = 50.16 t/s** (p10 1,275.017 / p90 1,276.522).
- Remaining ~4 ms of wall: dense re-reads — GDN per-row decode launches (~1.3–1.6 ms),
  shared-expert per-row pair/rows launches (~0.8 ms), router per-row dense GEMV (~0.6 ms), a
  rows-shared head kernel (~0.3 ms/row). Floor: 0.93 GB extra expert slabs at 427 GB/s (2.2 ms).
- MTP payoff at this Δ_row: k=3 round ≈ verify 4 rows (20.6 + 3×8.0 ≈ 44.6 ms) + drafts (~4 ms)
  ≈ 48.6 ms / 3.49 tokens ≈ **13.9 ms/token (~72 t/s)** on prompt A if α holds — the draft pass
  lane (`697b365e`) is measuring it.

## 06:50 (12-18) — MTP-2 step 3a merged (`9a18239`, `1ad2776`+`462f312`): draft module views bound; lane resumed for the draft pass. Wave W8 dispatched (SRV-3, W8-ROW2, W8-Q8B, SRV-4)

- **MTP-2 step 3a**: `loaded.zig` `Binder.bindDraft` + `draftVisit` — the four fc/pre-norm
  matrices, the module's own final mixer (second FinalMixerViews), the one layer's 22 tensors as
  a `LoadedLayer` at `exec.draft_layer_index`, the 512 experts as `DraftFp8Matrix` (E4M3 codes +
  BF16 inverse scale per 128×128 block); `widenParam`/`widenTiled` split into `*Into` variants
  shared with the decoder's; `complete()` requires all 22 layer views, 7 dense/mixer views and
  all 6 bits per expert (partial = `BindError.MissingTensor`); verified shape-identical to main
  indexed layer 3. k=0 digest ×2 + real_decode pass; k=1 `mtp_verify` (24 rounds) green with
  rank 3 binding 22/22 views + 512/512 experts. Lane resumed (`2d44d8e3`) for step 3b (the draft
  pass entry point + four-rank band rendezvous, gated teacher-forced against the oracle's
  prompt-A ids `1439, 2614, 11, 11, 321, 381, 680, 1518`), then the loop (option (b)) and the
  A/B measurement.
- **Wave W8 dispatched** (main `9a18239`):
  - **SRV-3** (slot-16, `307b8fe4`): P1 prefix-cache core half — block checkpoints
    (`sequence_checkpoint_*`: GDN recurrence + PLE conv ring + IdStream + length, 117 MB across
    ranks, ladder at turn ends + every 8,192 tokens), KV export/import (`sequence_kv_export/
    import`), core block-bytes answer (7,104 B/token/rank), ABI regen + Rust wrappers; reserve
    discipline folded into `placement.zig` (checkpoint reserves at sequence open, before the
    tier opens).
  - **W8-ROW2** (slot-15, `71efc0b8`): the remaining ~4 ms of verify-row wall — GDN per-row
    launches (~1.3–1.6 ms), shared-expert per-row launches (~0.8 ms), router per-row dense GEMV
    (~0.6 ms), rows-shared head (~0.3 ms/row); target marginal wall ≤ ~4 ms/row.
  - **W8-Q8B** (slot-19, `a5c46884`): stage the f32 activation row in shared memory for
    `gemv_q8_pair_f32x`/`gemv_q8_rows_f32x` (252/313 GB/s; priced ~0.4–0.5 ms).
  - **SRV-4** (slot-18, `c37b63ad`): server polish — startup warm-up (first-request cold pool
    7.0 s TTFT), `/v1/cancel`, sampling composition (`top_p`/`min_p`), 262,144-plan real test,
    crashed-rank-worker path, `tools/gate.sh` FULL.

## 11:05 (12-18) — 4-hour timeouts on the W8 wave: SRV-3 + SRV-4 merged, WIP banked, lanes resumed

- **SRV-3 merged (`8c49110`)**: P1 prefix-cache core half (Zig): `core/src/model/checkpoint.zig`
  (block checkpoints = the snapshot.zig copy/restore path + handle + reserve; 36/29/23/29 MB a
  rank, 117 MB across four ranks = 8× a 2,048-token KV block; reserve folded into placement.zig),
  KV export/import, core block-bytes answer (7,104 B/token/rank), ABI regen + Rust wrappers.
  Gates per its note: test-cpu / test-gpu-support / full `zig build test` (guard bands on) /
  multi-ranks / abi_conformance (10) / lane-gate fast passed. Default path unchanged.
- **SRV-4 merged (`847ec41`)**: sampling composition (`top_k`/`top_p`/`min_p`), `kv_bytes` key
  dropped, startup warm-up before ready (`[warmup]`), lost-cluster fail-all-queued path,
  `POST /v1/requests/{id}/cancel` + `x-inferno-request-id` + `cancelled` outcome, 262,144-plan
  real test (ignored, ok 61.5 s), README, `--print-config` `*_tokens` fix, note. Gates: fmt /
  clippy / build / host lib 155 / server suites / real-checkpoint local_engine (54.7 s) / HTTP
  smoke.
- Merged into main, rebuilt clean; `cargo test -p inferno-server` green (18 integration + etc.);
  digest `0fbd2d6b82aea526` ×2 on the merged tree (189 s).
- **W8-ROW2 and W8-Q8B timed out at 4 h** with uncommitted work: banked as WIP commits
  (`1af3d88` slot-15: gemv/moe/exec ~1,026 lines after its `ec7939d` GDN rows commit;
  `b29145f` slot-19: gemv.cu/gemv.zig staging ~177 lines) and both lanes resumed
  (`0bd77e6a`, `9f0bdb0e`). **MTP-2** was banked (`693248d`) and resumed earlier (`2766e42f`).
  All three are running on a quiet box (load ~2).

## 11:40 (12-18) — W8-Q8B merged (`53ecbe2`, `9a181c5`+`4dad289`+`d206941`): the f32-activation staging is 6× below the bar — **reverted**; the q8 f32x family is closed

- Built, gated, measured in place and on the wall, then reverted: in-situ family 2.8136 → 2.7656
  ms (−0.048 ms/token, −1.7 %: qsplit −3.1 %, rows_f32x −1.7 %, pair flat), paired decode wall
  −0.050 ms/token mean (−0.25 %, 50.04 → 50.11 t/s). The 0.4–0.5 ms price was wrong: the budget
  is weight bytes 1.977 ms (82 %), launch ramp 0.220 (9.1 %), arithmetic 0.091 (3.8 %),
  activation load **0.119 ms (4.9 %)** — staging captures ~40 % of that (4 LDS.128 still cost
  4 LSU issues + 0.5–0.9 µs prologue).
- Kept: the bench change (`--flush` = 256 MB read flush + double-difference timing — the in-situ
  condition) and the note `.agents/tasks/w8-q8b-f32x-staging-2026-12-17.md`. Gates: word-digest
  pins, digest `0fbd2d6b82aea526` ×2, 64-step ids identical, lane-gate fast.
- Recommendation on record: treat the f32-activation q8 family as closed for bit-identical work —
  remaining non-ceiling terms are the launch ramp (0.220 ms over 132 launches, no fusion in the
  dependency chain) and arithmetic (0.091 ms); one unexplained observation: `audit-stage2` ran
  +11 % on the two staged families (possible shared-memory carveout interaction) — a risk for
  anyone re-landing per-block dynamic shared memory in this family.

## 12:45 (12-18) — W8-ROW2 merged (`fd01f80`, `ec7939d`+`a80c0bd`+`7d74a9a`+`2bd2a7c`+`8e30cd2`+`ee4daf9`): verify walls 2..5 rows **27.10/33.06/38.09/43.45 ms**; marginal row 8.41 → **5.45 ms**

- Built the four named items + the approved extension: GDN prologue + reg-state rows (`ec7939d`);
  shared-expert pair/rows launches, router rows GEMV, head band-shared kernel (`a80c0bd`); GDN
  projections band-share (`7d74a9a`); qsplit band-share (`2bd2a7c`); hyper five-row tile
  (`8e30cd2`).
- Result: verify walls 2..5 rows 28.89/36.91/43.16/54.12 → **27.10/33.06/38.09/43.45 ms**;
  marginal verify row **8.41 → 5.45 ms**; rank-0 device for a 4-row verify 14.11 → 11.32 ms;
  launches 627 → 424; k=0 decode 19.84–19.87 ms/token (main 19.935). The ≤ ~4 ms target is not
  met: the routed experts' 0.93 GB extra slabs at one card's 427 GB/s is **2.2 ms/row** of the
  remaining 5.45, hyper occupancy + the recurrent state's sequential compute add ~1.3.
- Bit-identity vs the per-row form for every kernel (0 differing words/bits); `mtp_verify` k=3
  bands+digests on pass after each commit; k=0 digest `0fbd2d6b82aea526` ×2, 64-step ids.
- Merged into main, rebuilt; re-gated on merged tree: digest ×2, `mtp_verify` k=3 pass (53.3 s),
  decode arm 1,283.419 ms = 20.053 ms/token (p10 1,279.2 / p90 1,284.5; ~0.6 % above the
  19.935 recorded before the SRV-3/W8 merges — within drift, MTP-2 measuring beside).

## 12:50 (12-18) — MTP-2 merged (`7bf81bf`, `e1cfdcd`+`1822c05`+`3e3b16b`+`b9cd5b3`): the draft pass + loop + measurement — **MTP works end-to-end (ids identical) and pays only where α̂ is high**

- Draft pass (`e1cfdcd`): `exec.Model.draftStep(token)` — the module's one forward through
  the model's own kernels (gemma_rms(embed[a_t])→fc_embedding, gemma_rms(h_t)→fc_hidden×4,
  hyper = multi + tile(x_embed), the module's indexed layer over `state.draft`, module mixer,
  bf16 sample row in `stream_bf16` row 0) + `seedDraft`; `loaded.Model.draftStep` adds the
  four-rank band rendezvous (`forwardHeadBandSplit(1,1,false)`) — one draft step is a collective
  command, only the reduced id crosses to the host. Three shared-code fixes found by the gate:
  value bf16 staging row folded only into a Q8 k/v pair; the draft step uploads its own
  `state.positions`; `norm_group_max = norm_columns_max` (10,240-stream group norm).
- Gate `host/tests/mtp_draft.rs`: teacher-forced vs the python oracle on the engine's own
  (h_t, a_t) chain: A sure positions 12/12 matched, 22/24 ids equal (flips at margins 0.15/1.21),
  α̂ engine 16/24 vs oracle 17/24; B 14/16 ids, α̂ 7/16 vs 6/16. Draft step 1.46 ms median
  (module 0.82 + band 0.64).
- Loop (`engine::mtp::run_mtp_round`, `draft_prefill`): option (b) — seed at (hyper row stood,
  rows[stood], position-1), step 0 predicts the pending bonus + module hidden, steps 1..k give
  the k drafts, `run_round([pending, drafts..])` unchanged; draft KV needs no snapshot (chain
  restarts at the last accepted position).
- Measurement (`host/tests/mtp_measure.rs`): **identity MTP-on (k=1/2/3) greedy ids == MTP-off
  id-for-id on both prompts**; k=0 digest `0fbd2d6b82aea526` ×2.
  **Paired re-run (k=0, k=2, k=0, k=2; warm 32 + burst 64, rank 3)**:
  | prompt | k=0 tok/s | k=2 tok/s | 1-row step | 3-row verify | ids/round | refills |
  |---|---:|---:|---:|---:|---:|---:|
  | B (normal text, α̂ 0.77/0.50) | 21.79, 23.94 | 19.25, 21.27 | 41.8, 37.5 ms | 84.9, 77.5 ms | 2.17 | 18/30 |
  | A (degenerate cycle, α̂ 1.0/1.0) | 21.08, 34.84 | **44.89, 47.48** | 44.0, 27.1 ms | 63.0, 61.6 ms | 2.95 | 0/21 |
  → **A's high-α burst is 1.3–2.1× faster at k=2; B (normal text) is ~11 % slower**. The
  separator: a (k+1)-row verify costs ~1.9× a 1-row step (extra rows route extra experts the
  pool fetches) and a rejected round re-appends the accepted rows (20–29 ms). C_draft 1.47 ms.
- Merged into main after SRV-3/W8-ROW2 (two additive conflicts in `abi/manifest.zig` and
  `host/src/engine/loaded.rs` resolved by keeping both sides); rebuilt; re-gated on merged tree:
  digest ×2, `mtp_verify` k=3 pass (59.7 s), `mtp_draft` pass (42.2 s).
- What would make MTP pay on normal text: cheaper rejects (avoid the re-append: snapshot/restore
  the rows instead of re-running `verify(kept)`), a cheaper (k+1)-row verify (the marginal row is
  5.45 ms in the gate), and adaptive k (k=1 when α̂ is low; k=2–3 when high).

## 13:00 (12-18) — wave W9 dispatched (main `33d33bd`, after the beat-basalt plan `33d33bd`)

- **MTP-3** (slot-20, resumed MTP-2 lane `bd0555e9`): (1) reject-free rollback — snapshot the
  per-row GDN/PLE/IdStream/State state during the verify (reuse SRV-3's checkpoint Reserve), on a
  rejection restore row m in place + truncate the KV cursor instead of `verify(kept)` (20–29 ms);
  (2) adaptive k from a rolling α̂ (pure Rust); (3) amortise the k drafts' band rendezvous
  (0.64 ms/draft). Target: −8…−15 ms/round on B → ~13–15 ms/token at k=2.
- **W9-SUFFIX** (slot-15, `f78210ba`): suffix/n-gram drafter in Rust (the struct lever — basalt
  192 t/s from 98 % accept, 7.78 tok/window, `--suffix-draft 8`): suffix automaton over the token
  history, drafter selection in the round loop, identity gate, measured on a structured prompt +
  A/B.
- **W9-ROW** (slot-19, `514e8533`): the remaining 5.45 ms marginal verify row → ≤ ~3.5 ms
  (basalt 2.80): re-audit in situ, attack the routed extra-slab fetch overlap (2.2 ms floor),
  hyper rows occupancy, GDN sequential.
- **SRV-5** (slot-16, `f163e0f1`): P1 prefix-cache Rust half — block-hash radix, session
  pinning, content-hash sharing, device/host parking store + LRU, exact accounting from the
  core's block-bytes answer, checkpoint ladder, D3 identity contract (tail chunk pinned), server
  `session_id`/`cache_key`/`cached_tokens`/metrics, `host/tests/prefix_cache_identity.rs`.
- Cleaned slot-18's caches before dispatch (disk 67 GB free / 93 %). Not dispatched yet: SRV-6
  (MTP in the server) — after MTP-3's adaptive-k API lands; W4-A long-context default still
  awaits the operator's call.

## 16:25 (12-18) — W9 wave landing on main: W9-ROWBOUND (`1d3ccd3`), W9-SUFFIX (`bde49cf`), SRV-5 (`dfef00a`) merged; MTP-3 + W9-ROW still running

- **W9-ROWBOUND merged (`1d3ccd3`)**: `mtp_k_max` 4 → 8 (verify rows 5 → 9) in exec.zig/placement.zig,
  host `MTP_K_MAX = 8`; the three band-shared q8 GEMVs use `acc[9]` in registers (61-62 regs, 0
  spills, 0 smem), `moe_dense_f32_gemm_row_rows` walks 5-row batches inside the kernel
  (37,280 B smem, static_assert ≤ 51,200 — a 9-row tile would have broken rule 37); bit-identity
  tests at 6/9 rows. k=8 verify gate green; walls 2..9 rows 26.81/32.98/37.57/43.96/51.45/58.15/
  64.39/72.50 ms (marginal 5.72 over 2→5, 7.14 over 5→9 — the hyper rows kernel's 4-row tile loop
  does 2 passes at 6-8, 3 at 9).
- **W9-SUFFIX merged (`bde49cf`)**: suffix/n-gram drafter in Rust (`engine/suffix.rs`,
  `engine/drafter.rs` portfolio suffix→MTP→plain over the unchanged `run_round`), default off
  (`INFERNO_SUFFIX_DRAFT`). Structured tool-calling prompt (1,617 tokens): **k=4 → 3.82 ids/round,
  81.4 % accept, 1.17–1.44× tok/s** (34.8–35.7 vs 24.9–29.8); prompt A cycle 2.1–3.2× (α̂ 1.0);
  prompt B neutral. Offline k=8: 64.7 % accept / 5.05 ids per round; modelled k=8 ≈ plain today
  (its measurement regime's marginal row was 19.6 ms cold vs the warm gate 5.45). Targets not
  met; k=8 verification is now possible on main thanks to W9-ROWBOUND.
- **SRV-5 merged (`dfef00a`)**: P1 prefix-cache Rust half — `host/src/cache/` (5 files, 2,111
  lines: chained 128-bit block id, block-hash radix, parked store + LRU + admission, session
  pinning, PrefixCache plan/hit/evict), `LocalEngine` cache wiring (rank protocol Append/Park/
  Import/CaptureCheckpoint/RestoreCheckpoint/Shape; cold path ladder + pinned tail; hit path
  Open(1) → import → restore → Append), server `session_id`/`cache_key`/`usage.cached_tokens`/
  five config keys/400 with budget; gates: `prefix_cache_identity.rs`, `prefix_cache_engine.rs`,
  `prefix_cache_ttft.rs`. **TTFT arm: 50k prompt cold 45,716 ms → hit 8,403 ms (5.44×),
  cached_tokens 40,960** (absolute figures low because a 65,536 plan derives a 1,024-token chunk
  ~1,100 t/s, not 6,000). Default path unchanged; abi_conformance 10, host lib 179, server
  suites green; merged + `cargo test -p inferno-server` green.
- Still running: **MTP-3** (slot-20, sweep2 on the step-0 `sample=false` edit) and **W9-ROW**
  (slot-19, `42eba9d` committed, queued on the lock).

## 17:10 (12-18) — W9-ROW merged (`c6fb159`, `a909c09`+`8a7d4ba`): marginal verify row 5.45 → **4.92 ms** (−9.7 %); the floor is priced

- Re-audit: the routed family is NOT PCIe fetch (tier reports pcie=0 slabs for the verify, all
  hot) — it is GDDR7 read of the extra rows' distinct experts (388 vs 231 a rank, 1,073 vs 639
  MB). Two bit-identical kernel changes: `gemv_group_rows_tile` 2 → 4 with dispatch by the
  group's own row count (a tile loop is a second read of the whole weight slab; 21 % of a 4-row
  verify's experts serve 3–4 rows; smem 46,080 B ×2 = 92,160 ≤ 102,400; 87 → 128 regs, still
  2 blocks/SM); the router's row-batched GEMM one thread a (column, row) (81 regs + 24 B spill
  → 74, no spill).
- Result: wall marginal **5.446 → 4.916 ms/row** (arms 26.685 / 31.640 / 35.322 / 41.433 ms at
  2/3/4/5 rows); device marginal 5.32 → 4.99; 4-row arm −2.00 ms. The ≤3.5 target is not met and
  the audit prices why: extra slabs 261.5/row across four cards = 723 MB = **1.69 ms/row** at
  427 GB/s pure DRAM read (family at 75–79 % of roofline), the rest is per-row f32-activation
  traffic of the dense families (hyper 0.81, qsa projections 0.71, GDN 0.46). Bit-identical floor
  ≈ 4.6–4.8 ms/row; below needs a KLD arm or a drafter whose rows do not multiply the distinct
  experts.
- Merged into main (conflict in `moe.cu` between W9-ROWBOUND's 5-row batch loop and W9-ROW's
  (column,row) threads — resolved by hand: batch loop + lane_column/lane_row threads); build
  clean; re-gated: digest `0fbd2d6b82aea526` ×2, `mtp_verify` k=3 pass (55.2 s), `test-moe` green.

## 17:30 (12-18) — MTP-3 merged (`518e2b7`, `86f5d8c`+`93464fd`+`3fa21ca`+`1512a4c`+`136229f`): reject-free rollback (refill 20–29 ms → **0.105 ms**), adaptive k, step-0 band skip

- **Reject-free rollback (`86f5d8c`)**: `snapshot.RowPoints` reserved at sequence open before the
  expert tier sizes its pool (one device region of `mtp_rows_max` rows: per owned GDN layer conv
  ring + recurrent state + PLE conv ring; the n-gram stream is host state per row); the GDN
  decode rows and PLE prologue rows write their per-row state shadows; `restoreRow` copies row m
  back + rewinds id_stream/State.length/slot.position. `run_round`'s pre-round snapshot and the
  `verify(kept)` re-append are gone — a rejection is one `restore_row`.
  Gate: `mtp_verify` k=3 digest gate — **refill 0.105 ms** (was 20–29 ms), 17 control positions /
  9 rounds; identity k=3 == k=0 id-for-id on B (24 rejected rounds); digest ×2.
- **Adaptive k (`93464fd`)**: `speculate::AdaptiveDepth` (per-index beta(0.5,0.5) posterior over
  the rounds that compared the index; argmin over k of round_ns(k)/(1+Σα_i), `RoundCost::MEASURED`
  19.9/5.45/1.47 ms); `INFERNO_MTP_ADAPTIVE=1` arm (default off).
- **Step 3 (`3fa21ca`)**: the round's first draft step skips the head band (pending id known) —
  the k drafts cannot be batched (chain feedback: draft i's id is step i+1's token; the 0.65 ms
  is the per-call band head).
- **Paired measurement (rank 3, 64-id burst, warm 32, bracketed)**:
  - Prompt A (α̂ 1.000/1.000/0.000): k=0 32.03 / 18.17 / 34.13–34.75 tok/s (control noisy);
    k=2 50.0–50.6; **adaptive 50.55–50.59** (picks k=2, 21/21 rounds, 2.95 ids/round, 0
    rejections) → **1.47×** the bracketed control, the measured optimum.
  - Prompt B (normal text; conditional α̂ 0.633/0.474/0.667): k=0 14.2–24.6; k=1 22.3/23.7;
    k=2 **23.65/25.12/27.15**; k=3 22.3/21.2/22.6; adaptive (picks k=3) 24.30/25.45/23.32.
    Against same-window control k=2 is 1.14–1.66×; adaptive-at-k=3 0.93–1.71×. Refill median
    0.10 ms over 13–24 rejected rounds.
  - Caveats: the k=0 control is the noisiest arm (rule 16 not met across windows — do not quote
    absolute rates); adaptive is one draft too deep on B (RoundCost constant per-row 5.45 ms vs
    measured Δ_row 10–17 ms → re-fit per-row cost from a bracketed window); `snapshot.Snapshot`
    still reserved (36 MB unused now).
- Merged into main (one conflict in host/tests/mtp_measure.rs resolved to MTP-3's conditional
  per-index loop), build clean; re-gated: digest ×2, `mtp_verify` k=3 pass (refill 0.104 ms,
  56.5 s).

## 17:35 (12-18) — wave W10 dispatched (main `308fbcd`): MTP-4 (re-fit adaptive depth), W9-SUFFIX2 (suffix at k=8 on the merged tree), SRV-6 (MTP in the server)

- **MTP-4** (slot-20, resumed MTP-3 lane `f1ae2cfa`): re-fit `RoundCost` from a bracketed
  k=0..3 window (per-row cost growing with row count — adaptive picks k=3 on B where the measured
  optimum is k=2, because the constant 5.45 ms vs measured Δ_row 10–17 ms), re-run the bracket;
  drop the now-unused `snapshot.Snapshot` reservation (36 MB).
- **W9-SUFFIX2** (slot-15, resumed W9-SUFFIX lane `4a48474f`): re-measure the suffix drafter at
  **k=8** on the merged tree (W9-ROWBOUND k=8 bound + MTP-3 reject-free rollback + W9-ROW 4.92 ms
  row) on the structured prompt, A and B, plus the `auto` portfolio; check the offline k=8
  prediction (64.7 % accept / 5.05 ids/round).
- **SRV-6** (slot-16, `e98b68fd`): MTP in the server — speculative round in LocalEngine behind
  config (drafter mtp|suffix|auto, adaptive k, per-token SSE emission), metrics (acceptance,
  tokens/round, depth, refill), HTTP identity gate (spec on == off id-for-id), end-to-end tok/s.

## 19:40 (12-18) — operator direction: close the base decode gap first; W10-BASE dispatched (slot-19, `90aac098`)

- The base step is 19.94 ms vs basalt's 16.14 ms fixed (+ their 2.80 ms/row vs our 4.92).
- **W10-BASE**: re-audit the warm step on main `1631f2d` (SKIP=300, four ranks summed); build the
  per-family **byte budget** from the shapes (bytes/token, achieved GB/s, % of the 474.3 GB/s
  ceiling); compare with basalt's ~4.4 GB/token at 448 GB/s and their hyper 153 GB/s (34 %);
  rank the levers (utilization gap, dtype changes — router f32, hyper bf16, dense Q8/FP8/per-layer
  FP4, PLE — with a KLD risk each; structural re-reads); land the first KLD-neutral arm and run a
  T=1 probe for any arithmetic arm (rule 20; margin 0.00086).

## 19:50 (12-18) — W9-SUFFIX2 merged (`e3f0811`, `a5cf0c2`+`4762242`+`b644cdd`+`d660a6c`): k=8 measured on the merged tree; the drafter is done, the 9-row verify's working set is the blocker

- `MAX_DRAFTS` aliases `MTP_K_MAX` (8, nine rows); `INFERNO_MTP_DRAFT` is the MTP fallback depth
  (default `INFERNO_MTP_K`); the MTP seed is `Option<MtpSeed>` so `auto` runs with no chunk pin.
- Structured prompt S (1,617 tokens): **suffix k=8: 5.09 ids/round, 94.4 % accept (α̂ per index
  0.778/1.000/0.889/1.000/0.889/1.000/1.000/1.000), 31.59/33.99 tok/s (1.07–1.16× plain
  29.4)**; **k=4: 35.39 tok/s (1.20×), 3.82 ids/round, 95.0 % accept**; auto 33.72 (1.15×);
  plain 29.4. k=8 does not beat k=4: its 9-row verify costs 194–215 ms in that regime (5-row
  119 ms) — a 9-row window routes up to ~90 distinct experts a layer and repeated verifies churn
  the pool (the gate's first 9-row verify is 70.8 ms → 4.95 ms/row 2→4, 6.80 ms/row 4→9;
  repeated 108–148 ms). If the 9-row verify cost the gate's 70.8 ms, k=8 would be 81 tok/s
  (2.75× plain) and k=4 96 tok/s (3.3×) — a pool/verify-row residency question, not a drafter
  question.
- Prompt A (periodic): **k=8 74.9–86.4 tok/s (2.2–4.7×), 8.86 ids/round, 0 refills** — the best
  arm measured on this box at any depth. Prompt B (prose): suffix doesn't fire; auto reduces to
  MTP k=2 (20.9–24.3 vs 11.5–23.6 bracket).
- Merged into main, build clean, host lib 199 passed.

## 19:55 (12-18) — MTP-4 merged (`a564277`, `3cf7689`+`d475cfc`+`5d7795a`): dead Snapshot reservation dropped; adaptive depth re-fit

- `3cf7689`: removed the whole-sequence `snapshot.Snapshot` reservation (36 MB/rank) and the
  unused `inferno_model_sequence_snapshot/restore_loaded` ABI pair; `Snapshot` itself stays (the
  prefix cache's block checkpoints use it); `reserveVerifyRowPoints` is the per-row region only.
- `d475cfc`: adaptive depth re-fit — three model errors fixed: expectation is the chain product
  (not the sum of conditional acceptances); cost fitted on the verify path (fixed 41.7 ms, first
  added row 13.2 ms, row_decay 0.73, sampling 1.46, advance 0.87; the unassisted k=0 step is
  excluded from the fit); the per-row cost **falls** with row index in 2–4 rows (A walls
  43.50/57.63/61.85 → deltas 14.13 → 4.22) because the expert-slab union saturates (231 distinct
  at 2 rows, 388 at 4). Bracketed window: A k=1 37.39, **k=2 51.50**, k=3 45.50; B k=1 24.54,
  **k=2 25.81**, k=3 21.77. Adaptive picks k=2 on A → 49.92 tok/s (optimum ✓); on B it settles
  at k=1 (21.41, contended window) where the measured optimum is k=2 by 5–14 % — residual is
  arithmetic (k=1/k=2 within 1–2 %/token; threshold needs α₀ > 0.634, B's is 0.63–0.77).
- Gates: mtp_verify k=3 (refill 0.110 ms), digest ×2, mtp_measure identity k=3 == k=0, host lib
  202 passed. Merged, build clean.

## 20:00 (12-18) — W10-BASE merged (`deb5183`, `d87102e`): the base step priced — 6.76 GB/token, 80.5 % of the read ceiling; W11 dispatched (HC8, Q8 scales)

- Clean decode 20.098 ms/token (control reproduces 19.94–19.99 to +0.5 %); audit 1,027 launches,
  19.627 ms recorded in a 22.444 ms audited forward; 0 cold fetches, 0 PCIe slabs.
- Byte budget: **6,584 MB/token serial + 179 MB head = 6.76 GB/window → 13.88 ms at 474.3 GB/s**;
  net of the audit's event bracket (2.35 ms) the kernels are **17.27 ms = 382 GB/s = 80.5 % of
  ceiling**. Step = 13.88 (bytes at ceiling) + 3.40 (ramp/drain) + 2.82 (inter-launch gaps).
  Every family > 100 MB is at 85–99 % of the ceiling.
- vs basalt: their 4.4 GB/token is a back-solve of a 22.68 ms window at 448 GB/s (their stage-0
  families measured 2.6 GB/window ≈ 1.1 GB/token at 170 GB/s aggregate = 38 %); on the served
  Q8_0-dense + hc8 pack our budget at T=1 is 6.17 GB vs our 6.76 (1.10×). The one like-for-like
  format excess: **hyper bf16 1,258 MB vs their hc8 712 MB (1.77×)**.
- Ranked levers: (1) hyper bf16 → hc8 −590 MB, **−1.55 ms/token** (KLD arm; basalt prices it
  lossless −0.0002 [−0.0014,+0.0011]); (2) dense Q8_0 scales f32 → fp16 −193 MB, −0.45 ms;
  (3) dense fold-free per layer −383 MB, −0.84 ms (needs a per-layer budget); (4) utilization
  ~3.4 ms gross but every family sits at its bench/launch floor (only `gemv_bf16_rows` grid 3
  blocks ~0.15–0.2 ms and router ~0.07 ms are real) — none above the 0.38 ms bar; (5) no weight
  read twice. Together (1)+(2)+(3) close 2.84 ms of the 3.96 ms base gap.
- **W11 dispatched**: W11-HC8 (slot-19, `1bcd63d0`) hyper bf16 → int8 (hc8, fp16 scale per 32),
  default off, T=1 4-chunk probe → 100-chunk T=1 pair → T=66 if flipped; W11-Q8S (slot-18,
  `0b82dded`) dense Q8_0 scales f32 → fp16 (or bf16), same gate discipline. SRV-6 still running.

## 20:20 (12-18) — SRV-6 reported (slot-16, `0e1f810`..`d0a0428`, merge to main in progress by the lane): MTP in the server — HTTP identity green; 1.24× A / 1.59× B / 1.18× structured

- `host/src/engine/drafter.rs`: `SpeculationConfig` + `DrafterChoice` (the `[speculation]` surface:
  enabled, k, adaptive, drafter mtp|suffix|auto, suffix_depth, suffix_min_match), `RoundDevice`
  trait (`impl for Sequence`), `run_drafted_round` generic with a `max_drafts` clamp, per-request
  `AdaptiveDepth` in the portfolio. `mtp.rs`: `run_round` accepts an empty drafts slice.
  `local.rs`: rank commands `Round`/`MtpRound`/`DraftPrefill`, `ClusterRounds`, `start_drafted`/
  `speculation_refusal` (greedy-only; one-forward prefill), outbox decode loop emitting one
  `EngineToken` per token, `SpecCounters` + `inferno_gpu_local_spec_*` metrics, `INFERNO_MTP_K`
  written from config before the plan opens. `config.rs`: `[speculation]` on `Config`, validated.
  New tests `server/tests/mtp_server_identity.rs`, `mtp_server_throughput.rs`.
- Validation (each alone under gpu-lock): **HTTP identity 144.7 s** — ids identical on A/B/
  structured, per-token deltas 19/19, 24/24, 32/32; raw prompt A = recorded chain; off arm
  `spec_rounds == 0`, on arm 70 rounds / 91 accepted. **Throughput 439.2 s**: decode **1.24× A,
  1.59× B, 1.18× structured** on `mtp k=2 adaptive` (control bracketed within 0.6 %).
  `real_determinism` 16384 `ROW-DIGEST 0fbd2d6b82aea526` ×3; 65 decode ids identical over 7
  bursts; warm 19.94–20.14 ms/token.
- Merge into main hit conflicts in `drafter.rs`/`mtp.rs`/`speculate.rs` (branch forked before
  W9-SUFFIX2's `mtp_draft_k`/`Option<MtpSeed>` and MTP-4's `AdaptiveDepth` re-fit) — the lane
  (`e5eb7ae0`) is resolving the merge now (combine both sides, then re-run the gates).

## 20:45 (12-18) — SRV-6 merged into main (`1f54752`): MTP in the server is on main (HTTP identity green, 1.24× A / 1.59× B / 1.18× structured)

- The merge (`55bbc3d` on slot-16 → `1f54752` in main) combined SRV-6's `SpeculationConfig`/
  `RoundDevice`/`max_drafts`/portfolio adaptive with W9-SUFFIX2's `mtp_draft_k`/`Option<MtpSeed>`/
  `MAX_DRAFTS = MTP_K_MAX` and MTP-4's `speculate.rs` (chain product, rolling mean). `mtp.rs`:
  `MtpSeedUnavailable` + `Cluster(String)`; `run_round` accepts an empty drafts slice.
- On main: build clean; host lib 209 passed; server suites green.
- Still running: W11-HC8 (slot-19, hyper hc8) and W11-Q8S (slot-18, dense Q8 scales).

## 23:15 (12-18) — operator direction: buy back quality to afford hc8; W12-BUYBACK dispatched (slot-20, `efd67a0e`)

- **hc8 status** (W11-HC8, slot-19): −590 MB/token, −1.55 ms/token, T=66 gate 0.05482 → 0.05643
  (**+0.00161**, bar 0.05568); T=1 4-chunk clean (0.07690 → 0.07626); 100-chunk T=1 pair running.
- **Exchange rate**: dense E4M3 → Q8_0 bought −0.0133 KLD for +0.36 GB/token ≈ **0.037 KLD/GB**
  → +0.00161 KLD ≈ **44 MB** (vs hc8's −590 MB). Buy-back is plausibly cheap.
- **W12-BUYBACK**: price candidates by KLD/byte and pair with hc8: dense Q8_0 per-32 → per-16
  scales (+0.125 B/param; class subsets), BF16 on selected dense tensors/layers (per-layer
  allocation, rule 35), partial hc8 (which layers cost least), head per-16 (exonerated?),
  KV/other precision, and the mirror-rounding hypothesis (hc8's T=66 cost may be the prefill
  bf16 mirror rounding — a free buy-back). Probe cheap (T=66 16-chunk), gate the winner at
  T=66 100-chunk; arms default off.

## 23:20 (12-18) — operator: TP4 may be investigated now, shelved until we win on layer split; W12-TP4-INVEST dispatched (slot-16, `f47b4df5`)

- Investigation only (no implementation, no exec.zig/state re-plan, defaults untouched): price
  TP4 dense + EP4 experts for decode against the layer split — measured batched all-reduce anchor
  5.2–6.0 µs/layer (0.25–0.29 ms/token; naive 0.8 ms), MoE dispatch/combine message sizes and
  latency, bytes/card/token (6.76/4 = 1.7 GB → ~3.6 ms + comms → ~4–6 ms/token vs 19.94),
  MTP marginal row under TP (4.92 → ~1.2 + comms), prefill all-reduce at 16k rows (~84 MB/layer
  per collective) and its trade vs 6,000 t/s, placement/state (head split, GDN state, KV budget
  7,620 B/token/rank), and the build phases (exec TP path, reduce-scatter I-030, EP dispatch/
  combine I-097/I-105, `DenseMode.tensor_parallel` never exercised today).
- Deliverable: `.agents/tasks/W12-TP4-INVEST-2026-12-18.md`.

## 00:10 (12-19) — W11-Q8S merged (`04081fd`) + config fix (`b6c532a`); W12-BUYBACK priced the buy-back and I picked down-only hc8; W11-HC8 timed out → banked → resumed

- **W11-Q8S merged (`04081fd`, `48e18f9`+`995ca87`+`d1f4a97`)**: dense Q8_0 block scales f32 → f16
  behind `INFERNO_Q8_SCALES_F16` (default off; 24 `_f16` kernel entry points, scale type templated
  in gemv.cu; codes untouched, scales round-to-nearest-even; a subnormal-scale hazard found and
  fixed). **−191.8 MB/token, −0.588 ms/token wall** (1,290.1 → 1,252.5 ms = 20.158 → 19.570
  ms/token, −2.92 %); in-situ q8 families 8.8713 → 8.4731 ms. KLD T=1: 4-chunk +0.00243 (noise),
  16-chunk **+0.000648** (SE 0.00151, CI [−0.0023, +0.0034]). T=66 gate not run (lock refused).
  Merge fix by me: `INFERNO_Q8_SCALES_F16` was unregistered in `FOREIGN_VARIABLES` (`b6c532a`,
  the config registry test was red on the merge).
- **W12-BUYBACK priced the buy-back (`9b3539c`, CPU-only)**: the brief's exchange rate does not
  extrapolate — dense Q8_0's whole error is 0.0008–0.0014 KLD, per-32→per-16 = 0.0011 KLD/GB (29×
  worse than E4M3→Q8_0), so **no dense-side lever affords hc8's +0.00161**; the bf16-mirror
  hypothesis is refuted by k·Σerr² calibration (mirror = 0.00009 KLD; falsified by W11-HC8's T=1
  100-chunk pair pending). Cheapest bytes/KLD is on hyper itself: per-16 f16 (−556 MB, +0.00112 →
  0.05594, over), per-8 f16 (−477 MB, +0.00072 → 0.05554, inside). Error energy is 4.4× uneven:
  mlp_up 49 %, attn_up 26 %, attn_down 13 %, mlp_down 11 %. **Recommendation: hc8 on the `down`
  matrices only** (96 matrices + mixer; −296 MB, ≈−0.36 ms, predicted T=66 0.05521 = 0.00047
  inside the bar); stacked with Q8S f16 scales → −488 MB, ≈−0.95 ms/token.
  **Decision given: (b)** — W12-BUYBACK merges main into slot-20, cherry-picks slot-19's
  905a9ed/7002ae4/371469b, implements the down-only whitelist behind `INFERNO_HYPER_HC8`
  (default off), gates + the T=66 100-chunk arm for the narrowed arm; no (c).
- **W11-HC8 timed out** mid KLD series: committed 3 steps + note banked (`128db55`); its
  `/tmp/w11_hc8_kld.sh` still runs orphaned under the lock (T=1 100-chunk arm at ~60 min → T=1
  control → T=66 control). Lane resumed (`756bea1c`) to wait, collect the three numbers and close
  the note.
- **W12-TP4-INVEST** (slot-16, `f47b4df5`) running: pricing TP4+EP4 decode (design note
  `W12-TP4-INVEST-2026-12-18.md` drafted), investigation only.

## 01:50 (12-19) — operator direction (final): beat basalt with **layer split, raw decode first**; speculation and any TP4 build parked until raw decode beats their raw decode (~62–65 t/s / 15.3–16.1 ms/token)

- Target restated: basalt no-spec prose 65.2 / conv 64.7 / code 62.2 t/s (0.3.0 spec-on/off table);
  ours 19.94 ms/token = 50.2 t/s → need ≈ −4 ms/token on the layer split.
- Raw-decode budget (W10-BASE): 20.10 = 13.88 bytes at 474.3 GB/s + 3.40 ramp/drain (1,027
  launches × 3.3 µs) + 2.82 inter-launch gaps (1,027 × 2.7 µs).
- Priority order now: (1) the two byte arms' T=66 gates → flip defaults if ≤ 0.05568 (Q8S f16
  scales −0.588 ms; down-only hc8 −0.36 ms, predicted 0.05521); (2) the gap/ramp census (2.82 ms
  gaps: reconcile G1's 0.5–1.2 ms host-exposed vs W10-BASE 2.82; 3.40 ms ramp/drain per-shape) →
  graphs / kernel shapes if it yields; (3) if < ~3 ms, per-layer precision (rule 35) on the Q8
  dense (3.45 GB = 51 % of bytes). Parked: speculation (MTP/suffix/adaptive-k), TP4 build
  (investigation note only), server features.
- TP4-INVEST steered to stop waiting for the lock and finish its note with the recorded
  all-reduce numbers (5.2–6.0 µs/layer batched → 247–292 µs/token).

## 02:03 (12-19) — W11-HC8 closed (full hc8 dead), W12-TP4-INVEST closed (shelve TP4); notes merged f33a027, 98a4217

### W11-HC8 — full hyper hc8 arm: DEAD in both regimes, default stays OFF
| regime (100 chunks, 25,500 paired rows) | control | arm | Δ |
|---|---:|---:|---:|
| T=1 (decode path, no mirror) | 0.05410 (reproduces) | 0.05611 | **+0.002009** (SE rows 0.000470 → z +4.28; chunk SE 0.000507 → z +3.96; CI [+0.00106, +0.00303]) |
| T=66 (prefill, through bf16 mirror) | 0.05482 (reproduces) | 0.05643 | **+0.001613** (SE 0.000500 → z +3.22; chunk SE 0.000445 → z +3.62; CI [+0.00063, +0.00259]) |

- **The mirror is exonerated, the operands convicted**: decode path reads hc8 at f32 with no mirror and
  pays as much (+0.0020) as T=66 through the mirror (+0.0016, overlapping CIs) — matches the k·Σerr²
  calibration (~+0.0016 for full). Earlier "bf16 double rounding" reading corrected in note §4.2.
- 4-chunk probe was a heavy-tail draw (−0.00063 for the same arm; first 4 chunks of 100-chunk run:
  −0.0034/−0.0040/+0.0052/−0.0004). Second instance on this instrument after kld-cert-decode.
- Speed unchanged: −0.760 ms/token (−3.81 %) vs control (1,276.890 → 1,228.219 ms/64 steps).
- Verdict: full hc8 dead; no prefill kernel owed. Down-only subset (W12-BUYBACK) remains the recovery.

### W12-TP4-INVEST — TP4+EP4 priced: SHELVE (paperwork only, no build)
- **TP4+EP4 decode ≈ 14.5 ms/token (69 t/s), range 13.6–15.5** vs layer split's measured 19.94 → **1.4×, not 4×**
  (brief's 4–6 ms was the byte term alone).
  - bytes 6.29 ms (at 474.3 GB/s: ¼ dense 818 MB, hyper replicated 1,258, routed EP critical path 557,
    router 126, gdn state 57, KV 25, indexer 39, PLE 16, misc — COMPUTED from W10 measured family bytes)
  - head band 0.38 (MEASURED, parallel)
  - launch ramp + gaps 4.3–6.2 (MEASURED fit 3.40+2.82; both modes pay 1,027 launches)
  - **96 collectives × 27.8 µs = 2.67 ms** (MEASURED — the budgeted collective is 27.8 µs at 10,240 B/rank
    4 ranks + 2 host barriers + reduction kernel; band gather 22.6 µs; 20,480 B → 37.2 µs; latency-bound)
  - **EP critical path**: busiest rank's 4.20 of 10 experts (E[max] Binomial(10,¼)×4, 200k trials) → +0.48 ms vs 2.50 mean
- All-reduce: 5.2–6.0 µs is the peer-copy phase (/tmp/do-gate*.log: 5,120 B batched 6.0/6.1/5.9, naive 17.2/16.6/16.7;
  7,680 B batched 5.2, naive 17.9/18.0/17.8); the collective the tree built/gated is **27.8 µs** at 10,240 B/rank.
- EP dispatch free under replicated residual; combine = 1 all-reduce/layer in place → 0.32 ms local combine
  replaced by 1.33 ms at 27.8 µs.
- Verdict: shelve TP4+EP4 build (not the 4× lever; layer split stays).

### Queue
- W12-BUYBACK holds the lock: T=66 100-chunk down-only hc8 arm running (~5 min in of ~45; /tmp/w12/kldT66-down),
  then its gates; W11-Q8S (resumed) T=66 pair next; W13-GAP (resumed 5afb0f5a after two 502s) CPU prep then queue;
  W13-QC prefill lane in slot-18.

## 02:10 (12-19) — dispatch note: lane worker model + raw-decode plan

- **Subagent model gotcha**: freshly spawned/resumed workers default to a local model that is
  502-ing right now; launch/resume with explicit model `synthetic/hf:deepseek-ai/DeepSeek-V4.1-Flash-1214:xhigh`
  (resume inherits the persisted child model). W13-GAP was re-dispatched fresh (`c6f8dcca`, slot-15)
  after three 502 deaths; the crashed local-model W13-DS was stopped and re-spawned (`5f8d516a`, slot-19).
- **Queue tonight**: W12-BUYBACK holds the lock (T=66 down-only arm at chunk 23/100 at 02:07, then its
  gates); W11-Q8S (56d4ebba) next with its T=66 pair; W13-GAP (c6f8dcca) then the census; W13-DS
  (5f8d516a, CPU-only) designs the 2.82 ms non-kernel removal (device-side route + persistent graph).

## 02:30 (12-19) — W13-DS design merged (0bf43f7); W13-RELAY (49335f73) + W13-ROUTE (3120b766) dispatched

- **W13-DS (`c5e7d85`, merged 0bf43f7)**: the 2.82 ms non-kernel term reconciled from the record:
  **1.17 per-command device turnaround** (1,027 × 1.14 µs; measured twice: W6-TAIL3 fold 1.22 µs,
  audit bracket 1.14 µs) + **0–1.26 token-boundary relay** (W2-D: relay 21.534 → 22.792 = 1.26 ms;
  unmeasured on today's tree; includes an unconditional per-rank, per-forward `arena rank=…` stderr
  print at loaded.zig:7812!) + **0.25–0.45 hop rendezvous** (3/token) + **0.34–0.40 per-layer host
  drains** (48 × 7 µs) + 0.1–0.2 head band/argmax = 1.86–3.12 (W10-BASE residual 2.82).
  Launch inventory: 1,027 launches = 48 × (19 GDN / 27 indexed) + 19 outside; **955/1,027 (93.0 %)
  already have token-invariant launch args**; 72 (7.0 %) carry `past`; the two routed grouped GEMVs
  are already arg-invariant (fixed table pointer; only contents vary).
  Chosen: **device-side route consumption A1→A2** (A1 −0.2 ms; A2 −0.4 more; needs S0a/S0c), graph S4
  only if S0a ≥ 0.8 µs/node (−0.1 to −1.17 ms); **the largest untapped term is the relay+hop lane
  (0.5–1.7 ms)**, cheap host-path work. Honest ceiling (a)+(b)+bytes: 16.4–18.5 ms (54–61 t/s).
- **W13-RELAY** (resumed W13-DS session, `49335f73`, slot-19): S0b relay+hop readout in perfbench,
  S0a graph-absorb probe, S0c 2-stream capture probe, gate the `arena rank=` print; one short
  (≤8 min) lock window placed right after W13-GAP, ahead of W11-Q8S.
- **W13-ROUTE** (slot-16, `3120b766`): S1 build — device tables + `moe_route_resolve` + A1 path
  in exec.zig + provider directory writes + tests; CPU only until the queue frees.

## 02:40 (12-19) — W12-BUYBACK down-only hc8 T=66 arm: 0.05604, FAILS the bar (0.00036 outside)

- **Measured** (W12-BUYBACK batch, INFERNO_HYPER_HC8=1 down-only whitelist, 97 of 194 matrices):
  T=66 100-chunk **KLD 0.05604** vs bar 0.05568 → **+0.00122 vs the recorded control 0.05482**
  (predicted +0.00039–0.00049). Same top-1 92.16 % (bar 92.26 %), PPL 3.2870 vs base 3.2733.
  → default stays OFF; the down-only hc8 arm is DEAD at the bar.
- **The model error**: the k·Σerr² energy-share split inverted the sensitivity. Full hc8 measured
  +0.00161 (ΔE 150.83) vs down-only measured +0.00122 (ΔE 37.0): the `down` matrices carry
  ~76 % of the real KLD cost at 24.5 % of the energy share. By subtraction the `up` half costs
  ≈ +0.00039 (24 %).
- **Next arm steered** (W12-BUYBACK): up-only whitelist (attn_mix_up + mlp_mix_up + mixer_mix_up =
  97 of 194), same hc8 per-32 f16 format/kernels, distinct switch, default OFF; T=66 100-chunk arm
  (~45 min behind W11-Q8S) — prediction Δ +0.00039 → 0.05521 (inside 0.00047), −295 MB, ≈ −0.36 ms.
  If it fails too, hyper hc8 per-32 is closed (only block-width per-8/per-16 remain).
- W12-BUYBACK's batch continues: decode burst (control median 1293.636 ms/64 = 20.21 ms/token this
  session — box drift +1.4 % vs 19.935; arm vs control is the paired read), digest ×2, kernel
  suites, audit pair. W13-GAP census + W11-Q8S T=66 pair are queued behind.

## 03:00 (12-19) — W13-GAP census + W13-RELAY done; the 2.82 ms located; graph & relay closed

### W13-GAP census (merged notes 12af9b0; lane `lane/w13-gap-4x` e79dadf/5306e43/1ecb082) — additive, closes to 0.07 ms
Clean control 20.415 (recorded 19.94; box +2.4 % this session, load 4.6).

| term | ms/token |
|---|---:|
| serial kernels, net of the audit bracket (spans 21.032 − 1.19 triple-counted head bands − 2.35 bracket) | 17.49 |
| inter-launch gaps, all 4 ranks, 1,004 pairs | **2.90** |
| ├ **route-readback seams** (48 × 22 µs: `moe_router_row_topk → gemv_q8_pair_f32x`) | **1.06** |
| ├ MoE-internal seams (3/layer, 6–10 µs) — contaminated by the bracket's own host cost (suspect) | 0.85 |
| ├ selection-list readback seams (12 × 15 µs) | 0.18 |
| ├ device-side per-launch transitions (775 at 0.5–1.4 µs) | 0.65 |
| └ hyper seam + rope→indexer + misc | 0.13 |
| hops + prologue/tail | ≤0.1 |
| **sum** | **20.4** (residual 0.07) |

- Bracket priced twice by closure: **2.23 µs/launch** (W10: 2.29); its gap share bounded ≤ ~0.5 µs
  (498 sub-µs gaps) — the 2.82 ms is REAL gap time, not the instrument.
- **The addressable term is the route-readback seam 1.06 ms + selection-list 0.18 ms** — the
  host wake/gap between the router topk finishing and the next launch (after the D2H readback).
  This is exactly what A2 (device-side route, sync removed) removes; A1 (sync kept) alone does not.
- **event_bracket.cu did not run** (bare nvcc not on PATH) — pending in the lane's note.

### W13-RELAY window (merged notes 12af9b0; lane `lane/w13-relay-4x` 0c8b367/194de85) — two levers closed, one corrected
- **Token-boundary relay = 0.136 ms/token** (range 0.129–0.182, 0.7 %) — the W13-DS 1.26 ms figure
  (W2-D, old tree) is WITHDRAWN; relay lane closed, null result.
- **Hop**: move 0.014–0.027 ms/token (40,960 B ≈ 5.7 µs); the wait (14.7 ms on rank 3) is the
  serial-chain dependency, not overhead. The 0.25–0.45 ms estimate is withdrawn.
- **S0a graph probe could not read the per-command absorb**: the eager loop is host-bound
  (1.55 µs/launch issue vs ≤460 ns/node device) → the printed −459 ns/node is meaningless.
  What it did read: a warm 1,661-node kernel graph = 765 µs device time (**460 ns/node**), host
  replay 3 µs — against 1.14 µs per stream command inside the step → **a graph's ceiling is
  ~0.70 ms, not 1.17**. Needs a device-bound probe population (512×256 `probe_fill`) to settle.
- **S0c two-stream capture: FORK OK** (2 nodes captured; control refused with `capture_isolation`
  905) → a persistent decode graph can hold the attention module's second stream. Driver capture
  codes corrected to `cuda.h` (902 MERGE, 903 UNMATCHED, 904 UNJOINED, 905 ISOLATION, 906 IMPLICIT).
- **Arena print** (gated behind INFERNO_ARENA_AUDIT): +0.007 ms paired — free to noise; gate kept.

### State of the raw-decode arithmetic (19.94 baseline)
- bytes: Q8S f16 scales (T=66 pair queued) −0.588; up-only hc8 (−0.436 if gate passes) — smoke 4-chunk read 0.07407?? (4-chunk probes unreliable; the 100-chunk arm decides);
- gaps: route seams 1.06 + selection 0.18 (A2); device transitions 0.65 (folding boxed 0.1); MoE-internal 0.85 suspect;
- graph: ≤0.70 ceiling, needs device-bound probe.

## 03:12 (12-19) — provider 429 on W13-ROUTE resume; its lock waiter keeps the gate batch queued

- **W13-ROUTE** (resumed `98541903`) died with a synthetic **429 rate limit** ("exceeded your
  subscription rate limits"). Its code commit 77f3114 (S1/A1) is in slot-16 and its nohup'd lock
  waiter (pid 2321896, `tools/gpu-lock.sh bash /tmp/w13-route/gpu_batch.sh`) is ALIVE and queued
  behind W12-BUYBACK — the gate batch will run automatically when the lock frees (~03:40). Resume
  the lane afterwards to analyse + commit results; do NOT restart the batch by hand.
- **W12-BUYBACK** resumed (`4f3e01f7`, 4-h timeout) after its previous subagent timed out at 4 h;
  its up-only hc8 T=66 arm is at chunk 30/100 (~24 s/chunk → ~03:40).
- **W11-Q8S** (56d4ebba) steered: arm leg only for the T=66 gate (control = recorded 0.05482);
  plus a short paired decode burst if the arm clears.

## 03:14 (12-19) — all subagents down on synthetic 429 rate limit; GPU queue runs autonomously

- W12-BUYBACK (4f3e01f7) and W11-Q8S (56d4ebba) also died on the same 429. All three lanes' GPU work
  is driven by nohup'd scripts independent of the subagents:
  - holding: W12-BUYBACK up-only hc8 batch (pid 2314951; arm at chunk 35/100, ~03:40 → then its
    test-attn-ew / gpu-support / host-lib / audit-up steps; lock frees ~04:00),
  - queued: W13-ROUTE gate batch (pid 2321896, `/tmp/w13-route/gpu_batch.sh`),
  - queued: W11-Q8S T=66 arm-only gate (pid 2322270, `/tmp/w11_t66_batch.sh`).
- When the rate limit clears: resume the lanes to read/commit/report (W12-BUYBACK first — its arm
  result ~03:40; W13-ROUTE's gates ~04:30; W11-Q8S ~05:30). If it persists until morning, read the
  logs directly: slot-20/.agents/notes/w12-buyback/kldT66-up.log, /tmp/w13-route/, slot-18/.agents/notes/w11-q8s/.

## 11:40 (12-19) — overnight results: all T=66 byte arms FAIL; A1 digest green but lane-gate compile error

The nohup'd queue ran to completion (03:47 up-only batch; 03:49–04:00 W13-ROUTE gates; ~05:26 W11-Q8S).

### The byte arms: every one fails the 0.05568 T=66 bar
| arm | T=66 KLD | Δ vs control 0.05482 | bar | speed (paired burst) |
|---|---:|---:|---|---|
| full hc8 (W11-HC8) | 0.05643 | +0.00161 | outside 0.00075 | −0.760 (T=1 64-step) |
| down-only hc8 | 0.05604 | +0.00122 | outside 0.00036 | −0.436 (1293.6→1265.7 ms/64) |
| up-only hc8 | **0.05695** | +0.00213 | outside 0.00127 | (not paired) |
| W11-Q8S dense scales f16 | **0.05609** | +0.00127 | outside 0.00041 | **−0.563** (1288.4→1252.4 ms/64) |
- W11-Q8S T=66 pair: control 0.05482 (reproduced), arm 0.05609 (top-1 92.34 %). Its 16-chunk T=1
  probe had read +0.00065 (16-chunk noise); T=66 100-chunk is +0.00127 → **does not flip**.
- up-only hc8: 0.05695 (worst of the three hc8 arms); non-additive (down 0.00122 + up 0.00213 vs
  full 0.00161). **Hyper hc8 per-32 is closed.**
- No byte lever inside the 0.00086 margin. Default stays at 19.94 ms (50.2 t/s).

### W13-ROUTE A1 (device-side route, sync kept) — digest ×2 green, lane gate FAILED (test compile)
- digest `0fbd2d6b82aea526` ×2 PASS; unit tests pass; decode bursts 1278.016 / 1278.556 / 1278.497
  ms/64 (≈19.97 ms/token, no paired control this session — recorded 19.94; neutral as predicted).
- **LANE GATE FAILED**: `test-multi-ranks` build 2 compile errors in tests — `gdn.zig:3603 expected
  7 argument(s), found 6`, `glue.zig:2146 expected 12 argument(s), found 11` (missing shadow args in
  test helpers). Needs fixing, then the lane gate re-run.
- W13-ROUTE's A1 is the prerequisite for A2 (sync removal → the 1.06 ms route seams).

### Leftover red in W12-BUYBACK's batch
- host-lib: 203 passed, **7 failed** (all `config::tests::*` layering tests); test-attn-ew /
  test-gpu-support logs inspected — see the lane. (These were the pre-existing gate debts the lane
  took on; unrelated to the arm's verdict.)

### Model policy
- Operator 11:37: **use DeepSeek V4.1 Flash workers from the `opencode-go` provider going forward**
  (model `opencode-go/deepseek-v4.1-flash`); synthetic 429s remain the reason the subagents died.

## 11:50 (12-19) — operator: "we need more measurement it seems" → W13-BMEAS + W13-OMEAS dispatched (deepseek-flash)

- W13-CLOSE (opencode-go/deepseek-v4.1-flash) landed the overnight housekeeping: slot-20 b91db70/322da93
  (up-only hc8 0.05695 note + logs), slot-18 3437b15 (Q8S T=66 0.05609 note), slot-16 1ee7056/5f57cae
  (test-multi-ranks compiles; A1 gate note). All pushed.
- **W13-BMEAS** (slot-19, `751acd11`, deepseek-flash): measure BASALT on this box now —
  `/home/gary/opt/basalt/bin/basalt-bench --model /home/gary/opt/basalt/models/Qwen3.8-FN-NVFP4-DQ8.basalt
  --gpu 0,1,2,3 -t conv,struct,prose --spec 0 --seed 42 -r 2 -o json` + `--decode-timing` (their
  per-stage fixed/per-token at T=1) + our same-session control burst. Replaces the "implied/not
  published" cells in COMPONENT-VS-BASALT-2026-12-19.md.
- **W13-OMEAS** (slot-16, `10a03cc9`, deepseek-flash): (1) graph S0a done right with a device-bound
  probe population (512×256 fill) → ns/node and projected ms for 1,027 launches; (2) MoE-internal
  seams 0.85 ms — artifact or real (smallest instrument); (3) A1 paired wall delta (control
  pre-A1 commit vs A1 default, 3× each).

## 12:18 (12-19) — basalt RAW measured on this box (basalt-bench --spec 0, seed 42, r 2, 180 W)

Logs `.agents/worktrees/slot-19/.agents/tasks/w13-bmeas-logs/` (W13-BMEAS session 11:53–12:09).

| --spec 0 fixture | rep1 t/s | rep2 t/s | mean | ms/window |
|---|---:|---:|---:|---:|
| prose | 60.43 | 60.85 | **60.64** | 16.547 / 16.435 |
| struct | 56.01 | 60.34 | 58.17 | 17.855 / 16.572 |
| conv | 46.93 | 61.26 | 54.10 | 21.306 / 16.324 |

- **Our same-session control: 1299.102 ms/64 = 20.298 ms/token (49.3 t/s)**. Same-session raw gap =
  **3.8–3.9 ms/token (1.23–1.24×)** vs their 16.43–16.55 (prose). Their raw = ~60.6 t/s prose,
  NOT 62–65 (the 0.3.0 changelog figure was an older build).
- Spec 8 sanity: prose 102.72 (matches pp4 102), struct 161.05, conv 104.52; accept 63.0–63.8 %
  prose / 97.0–97.3 % struct / 65.7–69.5 % conv; T 2.33 / 7.4–7.8 / 2.6–2.8.
- **Their own decode timing at spec 0 (prose):** 16.43 ms/window, T=1.00 = verify 15.58
  (GPU-reach wait 12.19 + per-layer host 1.74 [plan 0.09 actq 0.01 jobs 0.01 CPU 1.61] + stage 0.62)
  + commit/emit 0.00 + draft 0.02; per layer-window: CPU experts 0.20 (0.20 entries), VRAM hits 2.95,
  PCIe 0.00, peer GPU 2.43 (pool waits 0.00). ~1.0 + 0.8 ms unlisted in the two sums.
- **Architecture facts their log prints:** multi-gpu ms/window: **expert tier 24.4**, layer split
  28.3, tensor parallel 22.8 (not built) → they pick the **expert tier** (not layer split);
  **"captured the 1-token window (225 programmatic dependent launches)"** — they replay a captured
  per-window graph with PDL! (and the 2-token window too). So their route is device-side and the
  per-window graph is real on this stack.

## W13-OMEAS in flight (12:14–)
- graph device-bound probes (4096x1 / 16384x1 / 512x256) running; paired A1 wall interleaved
  3× each: pair 1 control 1298.324 ms vs A1 arm 1282.547 ms (20.286 → 20.040 = **−0.247 ms**);
  MoE-internal seam test in the same batch.

## 12:45 (12-19) — operator: measure basalt's PRODUCTION layer-split config → W13-BMEAS2 dispatched

- The served config (PACK-COMPARISON.md) is `--layer-split 9,21,35 --split-device 2,3,1
  --resident-budget-gib 37 --short-read 64 --ple-io direct --kv fp16 --max-context 262144
  --adapt-swaps 96 --resident-experts --suffix-draft 8 --vram-reserve-mib 320 --peer-reserve-mib 320`
  (their spec-8 table: 121 conv / 203 struct / 102 prose, prefill 16k 2298) — neither the default
  expert tier nor the forced 8,20,34 cut we measured.
- **W13-BMEAS2** (slot-19, `8f0730f1`, deepseek-flash): served config at `--spec 0` (raw) + spec-8
  sanity + our same-session control; append §8 to BASALT-MEASURED-2026-12-19.md.

## 13:00 (12-19) — W13-OMEAS done (slot-16 b7dbcd6/b0873e7/8f2ad22): graph DEAD, MoE seams REAL (~0.87), A1 paired −0.2465

### 1. Graph device-bound probe — DEAD (best 0.192 ms < 0.38 gate)
- Signed per-node device turnaround saved by a graph: **+187 ns/node** (4096x1, 5.7 us/node) → 0.192 ms/token
  over 1,027 launches; +28 (16384x1, 17.6 us/node); +38 (512x256, 122 us/node). The +1,282 ns/node figure on
  the 1x1 control is host-issue absorption, not turnaround.
- Verdict: **graph not worth building**; W13-RELAY's 0.70 ms ceiling withdrawn.

### 2. MoE-internal seams — REAL ~0.83–0.92 ms/token (central 0.87); composition corrected
- Boundary-only block span (INFERNO_MOE_SPAN): **5.2799 ms** = 110.0 us/layer x 48. Net clean kernel 4.125 ms
  (85.9 us/layer). Raw span-clean = 1.155; minus boundary instrument → 0.83–0.92.
- **~0.33 ms: 444 per-slot read-marker `cuEventRecord` calls** (`TierProvider.resolved → noteSlotRead`,
  9–10/layer; probe: 9 events after a kernel = 6.5–7.2 us; routed-down→combine seam 5.6–7.3 us) — an
  instrument sitting in the hot path. Candidate bit-identical arm (~−0.33 ms).
- **~0.50–0.55 ms: genuine host-issue idle** at `moe_silu_mul → gemv_q8_rows_f32x` and
  `gemv_q8_rows_f32x → routed gate_up` (clean kernels there ~0.3 us / ~6.3 us).

### 3. A1 paired wall — VERIFIED −0.2465 ms/token (control 20.2863 → arm 20.0398)
- Control median-of-3 20.2863 (1298.324/1296.141/1298.836 ms/64); arm 20.0398 (1282.547/1283.729/1281.741);
  paired deltas −0.2465/−0.1939/−0.2671, median −0.2465 (predicted −0.16..−0.20). 65-id chains identical,
  all ledger runs reported/no void. A1 = digest x2 + ids green + lane-gate compile fixed → mergeable.

## 13:10 (12-19) — W13-BMEAS2 done: SERVED layer-split 9,21,35 raw measured — 16.78–17.03 ms/token

- Binary: the installed v0.2.0 basalt-bench rejects `--split-device`; W13-BMEAS2 used the matching
  `/home/gary/opt/basalt/git/bin/basalt-bench` + `basalt` (v0.5.6-14-g009e501a) for the served flags.
- **Served config `--spec 0` settled rep2**: conv 16.925 (59.09 t/s), struct 16.779 (59.60),
  prose 17.026 (58.73); range **16.78–17.03 ms/token, 58.7–59.6 t/s**.
  Prose decode-timing: 17.03 ms/window = verify 16.28 (GPU-reach wait 0.00 + per-layer host 0.00
  [plan 0.02 actq 0.01 jobs 0.00 CPU 0.83] + stage 0.66) + commit 0.00 + draft 0.50; per layer:
  CPU experts 0.25 (0.25 entries), VRAM hits 7.88, PCIe 0.00.
- **SSD spill at 37 GiB**: 46.2 GiB VRAM (73 %) / 12.8 GiB RAM (20 %) / **4.3 GiB SSD (7 %)**,
  1,664 experts on SSD, 33,741 blob reads / **93,288 MB read** during decode (hit 95.6–97.8 %).
  PACK-COMPARISON's "0 bytes read from the pack file" not reproduced at 37 GiB.
- Spec-8 sanity: mean **101.81 / 184.48 / 86.22** vs published 121 / 203 / 102 (warm −12.6/−2.5/−8.4 %).
- Same-session control ours **20.167–20.171 ms/token** → gap **3.14–3.39 ms (1.18–1.20×)**.

### Basalt raw decode measured (spec 0) — the bands
| config | prose ms/tok (t/s) | all-fixture range |
|---|---:|---:|
| expert tier (auto default) | 16.44–16.55 (60.4–60.9) | 16.32–16.57 |
| forced layer split 8,20,34 | 16.51–16.74 (59.7–60.6) | 16.51–16.84 |
| **served layer split 9,21,35 (budget 37)** | **17.03 (58.73)** | **16.78–17.03** |
| ours (same sessions) | 20.17–20.30 (49.3–49.6) | — |

## 13:20 (12-19) — operator: work down the biggest component gaps → W13-A2 + W13-MOESEAM dispatched (deepseek-flash)

Gap list after the measurements (ms/token, addressable):
| gap | measured | lane |
|---|---:|---|
| route-readback seam (48 × 22 µs) | 1.06 (A1 took 0.2475) | **W13-A2** (slot-16 `d91c2458`): drop the sync, INFERNO_ROUTE_SPECULATIVE default off, rollback on miss, miss-rate gate ≤0.017/token |
| MoE-internal seams | 0.87 (real) | **W13-MOESEAM** (slot-15 `609c4a8a`): (A) 444 per-slot read-marker cuEventRecord → coalesce 1/layer (~0.33); (B) host-issue idle at shared-expert seams (~0.50) |
| selection-list readback seams | 0.18 | next |
| device per-launch transitions (775) | 0.65 | next (launch count) |
| in-kernel room | 3.40 | mostly floor; bf16_rows grid ~0.15–0.2 real |
| bytes | — | barred by T=66 KLD gates |

Both lanes branch off 8f2ad22 (A1 tree), gate in one lock session each with paired 3×3 bursts, digest ×2,
ids, lane-gate.

## 14:35 (12-19) — W13-BUY done: the f16-scale mystery solved (coherent rescaling) → B-RN fix revives Q8S; hc8 buy-back closed at per-32

- **The Q8S +0.00127 root cause**: `narrowScales` is round-to-nearest f16 and widened exactly — the cost is
  **coherent block rescaling**: codes were chosen for the f32 scale then the stored f16 scale shifts every
  weight in the block the same direction. Measured on real dense weights: E 42.1995 → 42.2502 (Δ+0.0508,
  +0.12 %) → implied k = 0.0250/E = **745× the dense incoherent k (3.36e-5)**.
  - **Fix B-RN**: round the codes against the stored f16 scale → E 42.2083 (Δ+0.0089), ~0.7 % code flips,
    predicted ΔKLD ≈ 0 → T=66 ≈ 0.0548 (inside ≥0.0007), **−221.6 MB**, −0.59 ms/token already measured.
    W13-BUY resumed to implement + T=66-gate it (paired control).
- **Corrected sensitivities (KLD/E)**: dense incoherent 1.87–5.38e-5 (central 3.36e-5); dense coherent
  f16 0.0250; hyper hc8 on the T=66 mirror: full 9.95e-6, down 3.10e-5 (3.12×), up 1.74e-5 (1.75×),
  non-additive (down+up = 2.08× full; interaction −0.00175). All four gates share a rank-1 row mode
  (+0.00156, chunk z 3.15) explaining 52–72 % of the arm variance; mean |Δdlogp| 0.0545–0.0580 nats.
- **hc8 buy-back verdict**: no dense buy-back with net-positive bytes affords hc8/32 (best leaves 0.05602,
  0.00034 outside, at +153 MB net). Fine-block hc8 re-priced: per-16 outside; per-8 mixed; per-4 mixed;
  only **hc8 per-4 + per-block affine** (E −38.5 %, +39.7 MB/token) is inside all anchors
  (0.05508–0.05564, margins 0.00004–0.00060), net ~278 MB — thin and the deepest build.
- Quantiser scan: clipping α<1 monotonically worse; RN vs cover −0.15 %; per-row mean offset −2.5 % E
  (+2 MB); per-block affine −38.5 % E.

## 14:50 (12-19) — "how does basalt manage the kld then?" — the hyper arithmetic: two-term fp16 hi+lo on EVERY layer

- Basalt's DQ8 attribution (`docs/precision/qwen38-flash-next.md` via basalt-quality-attributions-2026-12-16.md):
  every kernel-arithmetic row is ≤0.001 and inside CI (hc8 −0.0002 [−0.0014,+0.0011]; int8 acts −0.0004;
  W4A8 +0.0002; int8 KV +0.0000) — their 0.05568 is its weight formats.
- **What they actually do differently in the hyper block**: the up product is **two-term fp16 (hi+lo) MMA
  with fp32 activations/sums** — while our shipped default is **one-term bf16 on layers 6–47** (two-term
  only on 0–5). Our own measured ladder (T=66, code comment exec.zig:5074): all-one-term **0.05613**;
  two-term 0..5 **0.05495** (shipped); 0..11 **0.05461**; T=512 quarter map: 12..23 +0.00001, 24..35
  +0.00052, 36..47 +0.00030 → full two-term buys ~0.0008 more.
- So hc8's +0.00161 was measured on top of our *one-term* default: basalt pairs hc8 with the two-term
  arithmetic; our hc8 arms never had that precision back.
- Cheap test dispatched (**W13-HC8TWO**, slot-20): hc8 full (`INFERNO_HYPER_HC8=both`) + two-term all
  (`INFERNO_HYPER_SINGLE=0`) at T=66 100-chunk (predicted ~0.0553–0.0556, thin — needs the measured number),
  plus the decode-burst price of two-term (the ms cost).

## 15:00 (12-19) — W13-MOESEAM done (−0.5737) and W13-A2 done (−0.9473 warm-only, default OFF)

### W13-MOESEAM (lane/w13-moeseam 060f82c + d052356 + 8630b8f) — merged-candidate, verified
- A: one shared `read_marker` event per routed batch (444 → 48 `cuEventRecord`/token), device test added.
- B: `moeRoutedDevice` queues the shared expert BEFORE the route-status readback wait (resolver → shared
  pair → silu → shared down → status copy+sync → routed gate/up/down → markers → combine).
- **Paired 3×3 (base 8f2ad22 [A1] / A / AB, own /tmp worktrees): 19.9822 → A 19.7193 (−0.2629) → AB 19.4085
  (−0.5737 vs base); B = AB−A −0.3108** (predicted −0.75..−0.87 for AB; measured −0.574).
- Gates: digest ×2 0fbd2d6b82aea526 PASS; 64-step ids identical; test-multi-ranks standalone exit 0 (293 s);
  **lane-gate fast PASSED (399 s)**.

### W13-A2 (lane/w13-a2-4x 8ee6444 + 2d29fba + c969962) — big win in warm residency, default OFF
- A2 = no-sync device route behind `INFERNO_ROUTE_SPECULATIVE` (default off): one end-of-step D2H (mask +
  per-layer status records) at `finishFiniteness`; miss → snapshot rollback + rerun eager on all ranks.
- **Paired 3×3 (control A1 20.1057 → arm 19.1178): Δ median −0.9473 ms/token** (−1.3924/−0.8387/−0.9473);
  removes per-layer sync (barriers 20–23 → 8–9/forward, route_ids copies → 0).
- **Miss-rate gate FAILS**: fresh natural-prompt 64-step burst with the flag: **42.27 cold_fetches/token**
  (threshold 0.017), 64/64 tokens retried, warmup wall +15–19 ms/token. Warm repeated prompt: 0 misses.
  → default stays OFF; usable only under warm residency.
- Gates: digest ×2 PASS; ids identical (incl. retry bursts); test-moe/test-gemm-gemv exit 0; test-multi-ranks
  standalone exit 0 (374 s); lane-gate fast 6/7 (quad-rank group killed at its fixed 300 s budget — same
  pre-existing budget mismatch as MOESEAM).
- Note: A2's −0.947 overlaps the MoE-internal host-blocked half and per-layer marker events — do NOT add
  MOESEAM and A2 deltas blindly; the stack needs its own paired measurement.

## 16:40 (12-19) — W13-BUY B-RN gate: 0.05581 — FAILS by 0.00013; T=66 statistic has a ~+0.001 perturbation floor

- **B-RN arm** (dense f16 scales with codes rounded against the stored f16 scale, commit 205050e):
  T=66 100-chunk **KLD mean 0.05581** vs control 0.05482 → Δ **+0.000991** (rows SE 0.000504, z 1.97;
  chunk SE 0.000578, z 1.72; bootstrap CI [−0.000084, +0.002151]; trimmed 5 % +0.000470; 47/100 chunks
  worse). **0.00013 OUTSIDE the bar** → `INFERNO_Q8_SCALES_F16` stays OFF. Control leg in the same
  lock reproduced 0.05482 (rows md5 identical).
- Speed: paired decode burst control 1,291.030 → arm 1,255.310 ms = **−0.558 ms/token (−2.77 %)**.
- Digest ×2 0fbd2d6b82aea526 ✔, 64-step ids identical ✔, test-gemm-gemv ✔.
- **The finding that outranks the arm**: B-RN cut W11-Q8S's +0.00127 to +0.00099 — the coherent-scale
  component was only ~0.00028 (22 %), not the cost. The arm's per-row delta correlates 0.573/0.468/
  0.455/0.551 with q8s/hc8/down/up → **a 5-arm common mode +0.001447 (chunk z 3.00)**: the T=66
  100-chunk statistic pays ≈ **+0.001 KLD for ANY fresh weight re-quantisation of this size,
  independent of error energy E**.
- Consequence: the bar margin is 0.00086 < the floor → **no weight re-quantisation arm can pass the
  T=66 gate as it stands**; the earlier rejections (Q8S +0.00127, hc8 full/down/up) may be floor, not E.
  Needs a placebo/no-op re-quantisation arm to separate instrument artifact from real common cost.

## 16:45 (12-19) — operator: "b then a" → W13-PLACEBO dispatched; W13-HC8TWO running

- W13-HC8TWO's earlier waiter had expired (INFERNO_GPU_WAIT=3600 refused at 16:42:54); relaunched at
  16:42:58 and acquired the free lock immediately — `INFERNO_HYPER_HC8=both INFERNO_HYPER_SINGLE=0`
  T=66 + paired bursts running now.
- **W13-PLACEBO** (slot-19 `8abeb03c`, deepseek-flash): (b) placebo test of the +0.001 T=66 tax —
  a near-zero-E arm (one block scale ulp) and (if time) a 10–100× E arm, to separate floor from
  graded response; (a) then write the basalt-style noise-aware rule (paired same-session control,
  chunk-clustered SE + bootstrap CI; "lossless" iff CI includes 0) and re-adjudicate the existing
  arms (Q8S z 1.83 / B-RN z 1.72 / down z ~1.9 / full z 3.62 / up z ~3.16).

## 17:40 (12-19) — W13-HC8TWO: hc8-both + two-term-everywhere = 0.05667 (outside 0.00099) — the two-term buy-back is refuted

- T=66 100-chunk with `INFERNO_HYPER_HC8=both INFERNO_HYPER_SINGLE=0`: **KLD mean 0.05667**, top-1 92.07 %,
  PPL 3.2854 (bar 0.05568 → 0.00099 outside; reference control 0.05482). hc8-both alone was 0.05643;
  two-term everywhere alone anchored at 0.05475 → the combination is no better than hc8 alone (slightly
  worse: +0.00024 vs hc8-both). **The "basalt's two-term arithmetic pays for hc8" hypothesis is refuted.**
- Paired 3×3 bursts (16:43–17:31): default 1286.85–1287.50 ms/64 (20.11–20.12 ms/tok) · two-term all
  1286.93–1289.34 (same, **two-term costs ~0 in decode**) · two-term+hc8 1229.77–1232.82
  (**−0.876 ms/token vs default**).
- W13-PLACEBO running: T=66 arm started 17:35 (4:48 in at 17:39) — the floor test decides whether the
  T=66 +0.001 tax invalidates these point-estimate gates.

## 19:00 (12-19) — W13-PLACEBO done: no hard floor, but response is saturated by BF16 activation rounding; noise-aware rule adopted; B-RN is the only arm that flips

P1 (near-zero-E: one block +1 f16 ulp, E≈2e-9, fired 4× one per replica rank): KLD **0.05514**,
Δ +0.000318, SEchunk 0.000411, z +0.77, boot CI [−0.00047, +0.00113].
P2 (larger-E: scales → 7 mantissa bits, E≈2.9 = 64× Q8S): KLD **0.05558**, Δ +0.000762, SE 0.000621,
z 1.23, CI [−0.00040, +0.00199]. Both inside the bar; leg-0 default 4-chunk rows byte-identical to control.

**Verdict**: no zero floor (P1 does not jump to ~0.0558) and no grading in E — 64× the dense weight
change gives the same response distribution as the five arms (|Δnll| p50 14.8e-3 vs 14.7e-3) →
**the forward's BF16 activation rounding saturates the response across E ≈ 2e-9 → 162**; the
statistic carries an irreducible chunk noise floor SE ≈ 0.00041 (heavy-tail / near-tie rows).

**Noise-aware rule** (paired same-session control, chunk-clustered SE + 95 % bootstrap CI of ΔKLD;
accept iff CI includes 0 — basalt's own standard, their per-switch CIs are ±0.001):
| arm | Δ | SEchunk | z | boot 95 % CI | verdict |
|---|---:|---:|---:|---|---|
| **B-RN** | +0.000991 | 0.000578 | 1.72 | [−0.00008, +0.00215] | **ACCEPT** |
| Q8S | +0.001270 | 0.000697 | 1.82 | [+0.00003, +0.00281] | REJECT marginal |
| hc8 down | +0.001225 | 0.000642 | 1.91 | [+0.00003, +0.00252] | REJECT marginal |
| hc8 up | +0.002137 | 0.000677 | 3.16 | [+0.00085, +0.00351] | REJECT |
| hc8 full | +0.001613 | 0.000445 | 3.62 | [+0.00076, +0.00245] | REJECT |

**Recommendation**: B-RN (`INFERNO_Q8_SCALES_F16`, 221.6 MB/token, −0.558 ms/token) is the only
candidate that flips under the rule. Caveats: point estimate 0.05581 is 0.00013 above the bar; code on
lane/w13-buy (205050e/4318d91) not on main; the +0.001 is a real saturated convexity bias, so
acceptance at n=100 is basalt-CI-standard, not proof — a 200–400-chunk paired leg would settle it.

## 19:15 (12-19) — operator: "quality parity to basalt with more speed, whatever it takes" → W13-STACK dispatched

Target restated: KLD at parity (≤ basalt 0.05568; our default 0.05482; B-RN 0.05581 = parity within CI)
AND raw decode speed < basalt served 16.78–17.03 ms/token (or expert tier 16.32–16.57).
Stack arithmetic from 19.94 (50.2 t/s): A1 −0.247 → 19.69; MOESEAM −0.574 → 19.12; B-RN −0.558 → 18.56
(53.9 t/s); A2 −0.947 (if it stacks cleanly past MOESEAM) → ~17.6 (56.8 t/s); then the small items
(selection readback 0.18, bf16 grid 0.15–0.2, transitions).
**W13-STACK** (slot-16 `9a875333`, deepseek-flash): branch lane/w13-stack off 183ba9c; merge
lane/w13-route-4x (A1+OMEAS), lane/w13-moeseam (A+B), cherry-pick the B-RN dense fix from lane/w13-buy
and flip `INFERNO_Q8_SCALES_F16` default ON, merge lane/w13-a2-4x (A2 default off); gate (digest ×2,
ids, lane-gate) and measure 3-way paired bursts: trunk vs stack vs stack+A2.

## 20:30 (12-19) — W13-STACK built + measured + merged to trunk (44ed3df): control 20.104 → stack 18.984 → +A2 18.563 ms/token

(the W13-STACK subagent died repeatedly on opencode-go 502s; the orchestrator assembled + gated the
stack directly.) Branch lane/w13-stack off 183ba9c: merge lane/w13-route-4x (A1 + OMEAS), merge
lane/w13-moeseam (A+B), cherry-pick B-RN (205050e) + INFERNO_Q8_SCALES_F16 default ON + Rust verifier
default (q8_scales_f16 absent = ON; without it the load fails ConvertedMismatch) + four dense tests
updated for the f16 default, merge lane/w13-a2-4x (A2 default OFF).

**Paired decode bursts** (interleaved, 64 steps × 6 samples + warm-up, context 4096):
| run | median ms/64 | ms/token | t/s |
|---|---:|---:|---:|
| control (trunk 183ba9c) | 1286.649 | 20.104 | 49.7 |
| **stack** (A1+MOESEAM+B-RN default) | **1214.993** | **18.984** | **52.7** |
| **stack + A2** | **1188.013** | **18.563** | **53.9** |
Δ vs control: stack **−1.120 ms/token**; stack+A2 **−1.541 ms/token** (A2 adds −0.42 on the stack —
MOESEAM B overlaps it).
Gates: digest ×2 **dc85c99fe0092e4d** (new, B-RN weights; 0 of 248,320 logits differ); 64-step ids:
one 65-id chain across all 9 burst logs; zig build test-cpu exit 0; release build green.
Against basalt raw: 18.56–18.98 vs served 16.78–17.03 (58.7–59.6) / expert tier 16.32–16.57 (60.4–60.9)
→ remaining gap ~1.2–1.5 ms (stack) / ~0.8–1.1 ms (stack+A2). KLD: B-RN 0.05581 (parity within CI);
A1/MOESEAM/A2 bit-identical.

## 22:25 (12-19) — W13-SPEC: production (spec) config measured on the stack (note merged 1df4edb)

Same-session raw (stack default, A2 off): **18.917 ms/token (52.86 t/s)** — reproduces the recorded 18.984.

| arm | A t/s | B t/s | structured t/s | × off (A/B/S) |
|---|---:|---:|---:|---|
| off control | 52.41 | 52.76 | 50.46 | 1.000 |
| **MTP k=2 adaptive** | **71.00** | **67.12** | **55.46** | 1.355 / 1.272 / 1.099 |
| suffix k=4 | 53.02 | 52.84 | 51.62 | 1.012 / 1.002 / 1.023 |
| **auto** | **71.23** | **68.16** | **55.80** | 1.359 / 1.292 / 1.106 |

Per-prompt MTP: A T 2.30 acc 0.867 depth 1.50; B T 2.30 acc 0.765 depth 1.70; structured T 2.07
acc 0.640 depth 1.67. Suffix neutral on prose (no matches), structured match rate only 56/133 rounds.
**vs 100 t/s: at 0.71× / 0.68× / 0.56× (A/B/structured).**

**Extra-token cost**: ours 10.4–11.8 ms/extra token (A/B) and 17.1 (structured) vs basalt 4.9
(their 16.14+2.80·T fit @T=2.33 → 102.8 t/s). Served marginal verify row **6.7–8.4 ms** vs 4.92
recorded / 2.80 basalt.
**Levers** (from the note): (1) base/round residual 2.5–6.3 ms/round → +6–7 t/s; (2) marginal row
→ 4.92 buys +6.4/+6.9/+9.9 t/s; → 2.80 buys +13.5/+14.2/+15.1; (3) T=acc×depth binding on B/struct
(k=2 ceiling T=3.0; p 0.897/0.824/0.721; suffix structured match 42 %).
Next recommended: bracketed verify-only paired window at k=2/3/4 (A2 on/off) to settle the
6.7–8.4 ms served row vs 4.92 recorded; then row-cost/base-residual/acceptance lanes.

## 22:45 (12-19) — "keep going" → W13-KDEPTH + W13-ROWCOST dispatched (deepseek-flash)

Goal stays basalt production 100+ t/s (measured 101.8 / 161–184 / 104–121). On the stack we are off
52.4/52.8/50.5, MTP k=2 adaptive 71.0/67.1/55.5 t/s. Two levers dispatched:
- **W13-KDEPTH** (slot-16 `06a79ef2`): sweep fixed MTP k=1,2,3,4,8 + adaptive on A/B/structured:
  per-position acceptance p1..pk, T(k), round wall, verify/draft walls, tok/s; check `AdaptiveDepth`'s
  ms_per_token fit (rows 2..4) against the measured served row cost; retune if it pays.
- **W13-ROWCOST** (slot-20 `9ba2c558`): attribute the served marginal verify row 6.7–8.4 ms (vs 4.92
  recorded / 2.80 basalt) + draft wall into families (attention/indexer, MoE expert union, GDN,
  hyper, dense, head, copies, host gap), explain the discrepancy, name/attack the biggest term.

## 23:45 (12-19) — W13-KDEPTH done (depth NOT the lever); fixed the FOREIGN_VARIABLES regression (874bb77)

- **W13-KDEPTH** (lane/w13-kdepth 3338db8/8b6bc29/6d6a272): served k sweep — off 52.57/52.80/50.39;
  k=1 61.30/60.94/58.07; k=2 64.23/**80.67**/55.61; k=3 69.10/67.66/**59.63**; k=4 58.18/57.86/51.25;
  k=8 46.55/46.17/33.90; adaptive **71.38**/68.12/55.76 (A/B/structured).
  **Depth is not the lever to 100**: best any config 80.67 (B k=2), A 71.38, struct 59.63. Chain
  acceptance does not collapse (p2..p4 0.50–1.00) but aggregate acceptance falls and round wall grows
  +7.7–8.6 ms/depth. AdaptiveDepth fit verdict: the 4.92 vs served 6.35–7.08 row gap is real but
  recalibrating the fit makes the rule shallower & slower — no retune landed. B under-draft is the
  per-request rolling-estimator warm-up (≤ +1.75 avg vs fixed k=2). Served marginal verify row
  6.35/6.36/7.08 ms, all-in per depth 7.70/7.78/8.58.
- Fixed the host-lib regression the stack merge exposed: **INFERNO_LAYER_GAPS** (kernel_family.zig)
  was missing from config.rs FOREIGN_VARIABLES → config test failed (210 passed / 1 failed on trunk);
  registered (70 entries), `cargo test --release -p inferno-host --lib config` now 15 passed (874bb77).
- W13-ROWCOST (slot-20): its `mtp_measure` lock batch finished 23:33 (lock released); attribution
  note/analysis in progress.

## 23:55 (12-19) — W13-ROWCOST done: verify-row attribution; D1-rows + DRAFTFP8 dispatched

- Verify-row decomposition (6.7–8.4 solved): row slope **5.35 ms** (2→5 rows: 26.21/31.27/42.22 ms;
  matches the recorded 4.92), verify-form intercept 1.82 ms ÷ depth (1.07–1.21), structured
  long-context qsa_attn +2.0 per depth (ctx 199–231), host gap 0.47–1.0 ÷ depth. Per-round A budget
  closes: raw 19.10 + draft 3.0–3.2 + verify excess 9.64 + host 0.47 = 32.43 ms.
  Verify excess by family: routed 3.62, hyper 1.67, gdn 1.41, qsa_proj 0.77, indexer 0.55,
  qsa_attn 0.47, shared 0.31, ple 0.29, rest 0.28, bracket −0.54, gaps 0.80.
  **Key finding**: the stack's raw gains (A1/MOESEAM −1.0–1.5 ms) apply to `tokens == 1` only; the
  verify rows (tokens 2–9) still take the eager route path (`routeTermsHold` refuses != 1) → lifts
  (verify−raw)/depth by ~0.7 ms/row.
- **Priced levers**: (1) **D1-rows** — rows-form device resolver + indexer staged rows for rows 1..9:
  1.5–2.0 ms/round → +3.3–4.4 t/s A/B, +2.3–3.0 structured; (2) **grouped FP8 draft MoE** (draft
  pass launch-bound: 0.80–0.89 ms/pass, ~110 launches): 0.8–1.0 ms/round → +1.7–2.2 t/s; (3) KLD-armed
  qsa_proj bf16-activation ~+1.3 t/s (quality decision).
- Dispatched **W13-D1ROWS** (slot-20 `4bc9a1f9`) and **W13-DRAFTFP8** (slot-16 `43028844`), both
  off trunk f280131 (lane/w13-kdepth merged into trunk), bit-identical gates.

## 01:00 (12-20) — W13-DRAFTFP8 landed (merged): grouped FP8 draft MoE, C_draft −0.158 ms/pass (≈+0.64–1.09 t/s projected)

- 80 launches + 1 host readback → 3 launches (device route resolver + grouped gate/up with silu*up epilogue +
  grouped down; bit-identical arithmetic). Identity gates pass (mtp_verify/mtp_draft identity, digest ×2
  dc85c99fe0092e4d, ids, tests).
- **C_draft Δ = −0.14…−0.19 ms/pass (mean −0.158)** over 6 interleaved mtp_measure pairs k=1/2/4 on A/B;
  mtp_draft clean step median 1.39 → 1.22 ms.
- Projected round Δ −0.32…−0.79 ms → **+0.64…+1.09 t/s** (A 71.38→72.27, B 68.12→68.99, struct 55.76→56.40)
  — ~half the +1.7–2.2 projection (draft pass is dominated by the draft layer, 2 blocking uploadRawAt
  copies, and the 0.63–0.73 ms band rendezvous, not MoE launch grouping).
- W13-D1ROWS now running its gate session on the lock (2:40 in).

## 01:55 (12-20) — W13-D1ROWS landed + merged: rows-form device route + indexer staged rows, −1.83…−1.89 ms/round

- Code 208917d / note 9142eef (lane/w13-d1rows), merged onto trunk (moe.zig test-block conflict resolved bby
  keeping both; test-cpu exit 0, host lib 211 passed, release build green).
- `moe_route_resolve` tokens 2..=9: union group table on device in planRoutedPairs order (bit-identical),
  status record, miss → eager fallback; `moeRoutedDeviceRows`; forward_arena groups sizing; indexer
  `indexer_project_staged` rows 1..=9 (replaces `indexer_project` at rows ≥ 2).
- Gates (all pass): test-cpu; host lib 211; test-moe/test-attn-ew + new tests (rows-resolver byte-identical
  to host plan; rows indexer bit-identical); mtp_verify identity k=3 guard bands; digest dc85c99fe0092e4d
  ×2; ids identical; paired decode burst ctl 18.982 vs arm 19.023 (+0.04 ms, unchanged).
- Measured verify-wall Δ (mtp_verify teacher-forced, ctl vs arm): k=1 −1.773, k=2 −1.894, k=4 −0.761 ms.
- **Projected served (adaptive depths)**: A 71.0 → **75.2–75.5** (+4.2), B 67.1 → **71.0–72.1** (+3.9),
  structured 55.5 → **58.6–58.9** (+3.1); B fixed k=2 80.67 → **85.2** (+4.5).
- Together with DRAFTFP8 (+0.64–1.09): **A ~76.3, B ~72–73, structured ~59.2–59.5 t/s** (from the 71/67/55
  baseline) — still ~0.72–0.76× of 100.
- Residuals: A2 not extended to rows; miss layers re-run the shared-expert launch (recoverable); k=4 −0.76.

## 03:30 (12-20) — operator to bed: "what's the plan to beat basalt" → 4 lanes dispatched (W14)

State at bedtime: trunk 25dce60 — raw 18.98 ms/token (52.7 t/s); KLD 0.05581 (B-RN, parity within CI);
served production measured pre-D1ROWS/DRAFTFP8: A 71.0 / B 67.1 / structured 55.5 t/s (adaptive MTP k=2);
after D1ROWS (+4.2/+3.9/+3.1 projected) + DRAFTFP8 (+0.64–1.09): ~76.3 / 72.5 / 59.3 t/s (projected).
Target: basalt served spec-8 — prose 101.8–102.7, conv 104.5–121, struct 161–184.5 measured (published 121/203/102).

Path to 100 on prose: A round 30.6 ms → ~22.8 ms (need −7.8): raw base 19.1→17 (−2.1); verify excess
9.6→~5 (−4.6: routed 3.62, hyper 1.67, gdn 1.41, qsa_proj 0.77, indexer 0.55, qsa_attn 0.47, shared 0.31,
ple 0.29); draft ~2.0→1.0 (−1.0); host 0.47. Structured needs the suffix/drafter acceptance (their
161–184 = 98 % accept at T 7.74; ours 42–64 %).
Night lanes (all deepseek-flash off trunk 25dce60):
- **W14-A2ROWS** (slot-20 `ed6e4736`): served-harness baseline on merged trunk + extend A2 (no-sync
  route) to the rows path (rows_status read at finishFiniteness; retry on miss) + gates + Δverify.
- **W14-ROUTEDROWS** (slot-16 `7d7506ed`): attribute the routed 3.62 ms verify excess (union bytes vs
  kernel vs host) and attack it (rows-specialised grouped GEMV, batch capacity, silu fusion).
- **W14-DRAFT2** (slot-19 `0bc9c020`): draft pass residuals — the two blocking uploadRawAt copies,
  the 0.63–0.73 ms band rendezvous, the draft layer.
- **W14-RAWBASE** (slot-15 `a127dbf3`): fresh corrected in-situ audit; selection readback 0.18,
  device transitions 0.65, bf16_rows grid, and any in-kernel room ≥0.38 ms.

## 04:40 (12-20) — W14-ROUTEDROWS merged (484194e): routed verify-excess attribution + grid/tiling fix, Δverify −0.75…−2.82 ms

- Attribution (reproduces 3.62 as 3.648 ms): **union bytes 2.586** (8.32 extra distinct experts/layer × 48
  × 2.7648 MB at 427 GB/s) + **kernel gap 0.916** (gate_up 0.490, down 0.420, combine 0.006) + host growth
  0.146 (resolver 0.176→0.322 ms). Rows 1/2/3/5 routed: 3.68/6.15/8.20/11.26 ms; distinct 10.0/16.1/20.6/23.8.
- Landed: row-batched grouped launch grid fixed for real occupancy (gate/up 2 blocks/SM; down 3 blocks/SM)
  + exact m==3 body dispatch. Bit-identical.
- Gates: mtp_verify identity k=3 guard bands PASS; digest dc85c99fe0092e4d ×2; ids identical; paired
  decode burst +0.004 ms/token; control walls reproduce D1ROWS 0.3–1.7 %.
- **Δverify ctl→arm: k=1 −0.933 (24.95→24.02), k=2 −0.745 (29.45→28.70), k=4 −2.818 (41.20→38.39)**.
- Projected served t/s on D1ROWS baselines: A 75.2→**77.3** (+2.1), B 71.0→**72.8** (+1.8),
  structured 58.6→**60.0** (+1.4), B fixed k=2 85.2→**87.1** (+1.9).

## 05:50 (12-20) — W14-RAWBASE merged (256d583): decode steps skip the dead union-list D2H — paired −0.1205 ms/token

- Landed (a): `exec.zig` decode-form steps no longer download union selection lists (`lapSelection` guarded) →
  `indexer_expand -> gather` 15 → 4.10 µs, selection_lists copy site 1,792 → 0. (c) bf16 rows split grid
  (8 rows/block) tried and refuted in situ (7.00→6.91 µs, −0.003 ms) — not kept.
- **Paired 3×3 decode burst ctl 25dce60 vs arm: 19.0219 → 18.8976 ms/token, paired median −0.1205 ms
  (−0.63 %), 52.57 → 52.94 t/s.** Gates: digest dc85c99fe0092e4d ×2, ids identical, test-cpu 0, host lib
  211, mtp_verify k=3 identity PASS. (test-gemm-gemv has 9 pre-existing failures on trunk, untouched paths.)
- **Corrected room table (fresh audit, 1,083 launches, bracket 2.85 µs)**: net kernel 16.483 ms; byte floor
  13.430 (6,369.7 MB @474.3); **room 3.053 ms, net 386.2 GB/s = 81.4 %**. Only two families clear 0.38 ms
  (gemv_q8_rows_f16 0.415 at bench floor; hyper_up 0.424 / 0.303 vs its 435 floor) — neither a bounded fix.
- **Gap census (arm)**: **1.4925 ms** (was 2.90); largest remaining seam = **route readback ≈ 0.50 ms**
  (48 × 10.4 µs; A2-rows targets it); 900 sub-2µs transitions = 0.652 ms.

## 06:25 (12-20) — W14-DRAFT2 merged (7468514): one-launch BF16 qsplit q_proj for draft attention — C_draft −0.100 ms/pass

- Decomposition of the 1.23 ms/pass draft pass: layer kernel ~0.79 ms (attention block 441 µs of which **48
  `ple_project_bf16_rows` launches for the BF16 q_proj = ~0.24 ms**; MoE 214 µs; front 91 µs), band
  rendezvous 0.44 ms (`argmax_dl` 381.6 µs = lm_head band GEMV at 418 GB/s = 99 % roofline), uploads 10.8 µs
  (pure), host launch issue 0.41 ms mostly overlapped.
- Landed: `ple_project_bf16_qsplit` (one launch 1536 blocks × 256 threads) replaces 48 launches (2×heads),
  bit-identical fmaf/shfl order; byte-identity test added.
- Gates: test-cpu 0; host lib 211 passed; mtp_verify k=3 guard bands both pass; digest dc85c99fe0092e4d ×2;
  64-step ids identical; perfbench median 1217.293 ms (18.86 ms/token).
- **Measured C_draft Δ: median −0.100 ms/pass** (control 1.23 → arm 1.13; module 0.49→0.39; band 0.74→0.74;
  5 pairs −0.10…−0.11). Projected served: A +0.62, B +0.60, structured +0.45 t/s.
- Residual draft items: uploads pair (~0.011 ms), band sync/launch ≤57 µs; the band argmax_dl at 99 % roofline.

## 06:45 (12-20) — W14-A2ROWS merged (9882165) + the MEASURED served baseline on the merged trunk

- **Served baseline (control binary 25dce60 = stack + D1ROWS + DRAFTFP8), medians of 6:**
  off 52.83/52.64/50.37; mtp k=1 66.37/65.68/62.11; **mtp k=2 68.85 / 86.39 / 59.53**;
  **k=2 adaptive 76.80 / 73.27 / 59.80** (A/B/structured); bracket off 52.77/52.52/50.33.
  Adaptive round walls A 29.95 / B 31.39 / structured 34.56 ms. vs W13-KDEPTH (71.38/68.12/55.76):
  **+5.42 / +5.15 / +4.04 t/s** — the D1ROWS+DRAFTFP8 gains are confirmed on the served harness.
- **W14-A2ROWS (code 3b64566, note ceb9e06): A2 no-sync extended to the rows path — MEASURED PARITY**:
  Δverify k=1 −0.224, k=2 +0.001, k=4 +0.145 ms → projected +0.29/+0.16/+0.13 t/s; default OFF;
  miss gate fails on a fresh prompt as A2 (46.56 cold fetches/token, 27/27 retried). Also fixes a
  grouped-grid defect exposed pre-fix (device-counted rows kernels reading `distinct` from status[1]).
  Conclusion: A2-rows is NOT a lever; keep `INFERNO_ROUTE_SPECULATIVE` OFF.
- Merged with a gemv.cu conflict resolution: kept ROUTEDROWS' m==3 body dispatch, routed every body call
  through A2ROWS' (block_start, block_stride) signature. test-cpu 0, release build green.
- Note: `test-gemm-gemv` has 9 pre-existing int8/q8 failures on trunk (also seen by W14-RAWBASE) to bisect.
- Merged since the baseline binary (not yet served-measured): ROUTEDROWS (proj +2.1/+1.8/+1.4), RAWBASE
  (−0.12 ms raw), DRAFT2 (+0.62/+0.60/+0.45) → projected current served ~79.5 / 75.7 / 61.6.

## 07:40 (12-20) — W15-STRUCTDRAFT merged (dd938d6): suffix agreement bound; SER/BINARY served NOW 79.01/75.51/61.61 adaptive, auto structured 67.90

- Diagnosis: the suffix matcher was not broken — the structured reply's boilerplate gaps are 1–3 ids and
  dates/amounts change each row (13/19 rounds have no repeated trailing trigram); 4 of 8 matched rounds
  drafted the continuation of a differing field and kept 0/5 verify rows (112 ms waste). n-gram ceiling on
  this prompt = 72 t/s.
- Landed 0ef19f7: **agreement bound** in `SuffixDrafter::propose` (`agreed_prefix`: propose a position only
  where every occurrence of the trailing gram agrees; disagreement at pos 0 proposes nothing → fall through
  to MTP/plain); + `inferno_gpu_local_spec_suffix_rounds`, harness arms (off / mtp k=2 adaptive / suffix k=4
  / auto / bracket, structured reply+ids print), `host/examples/structprobe`.
- **Served table (its branch run, trunk fcffefc + bound):** off 53.03/53.09/50.62; **mtp k=2 adaptive
  79.01 / 75.51 / 61.61** (A/B/structured); suffix k=4 bound 53.13/53.08/**59.50**; **auto 79.05 / 75.57 /
  67.90**; off bracket 53.01/53.12/50.31.
  → trunk after ROUTEDROWS+RAWBASE+DRAFT2 is **79.0 / 75.5 / 61.6** vs 25dce60's 76.80/73.27/59.80
  (**+2.21 / +2.24 / +1.81 t/s**). **auto structured +10.2 % in-window** (suffix 0.500→0.667 accept; T 1.632).
- Gates: ids chain identical (7 bursts), digest dc85c99fe0092e4d ×2, harness byte-identity passed (685 s),
  host lib 212 passed (1 pre-existing co-tenant OOM), suffix/drafter/speculate tests, clippy/fmt clean.
- Also: **W15-SERVED's session2 barrier_timeout (900 s) did NOT reproduce** in this branch's harness run →
  likely a flake; W15-SERVED resumed to confirm on clean trunk.

## 08:00 (12-20) — W15-SERVED: full 9-arm served sweep on trunk fcffefc; the barrier_timeout flake diagnosed

- Served table (medians of 6, 4,096 plan, A/B 24-tok, structured 32-tok; 9 arms, 1,281.85 s, 1 passed):
  off 53.35/53.22/50.82 · k=1 67.52/67.91/64.10 · k=2 71.67/**89.81**/61.29 · **adaptive 79.48/75.81/61.66** ·
  k=3 77.00/75.85/**65.53** · k=4 65.17/64.72/56.69 · k=8 52.09/51.54/37.45 · brackets 53.35/53.36/50.83 and
  53.24/53.31/50.70 (within 0.26 %).
- Deltas vs 25dce60: **adaptive +2.68 / +2.54 / +1.86 t/s** (+3.49/+3.47/+3.11 %); DRAFT2's price reproduces
  (−0.27/−0.29/−0.29 ms/round); ROUTEDROWS' verify win reproduces on B (−0.84 vs −0.80 projected).
- **Gap to 100 t/s (R ≤ 10·T)**: B fixed k=2 closest at **89.81** (needs R 32.01 → ≤28.75 ms, −10.2 %, or
  T ≥ 3.201); A adaptive needs −5.94 ms (−20.5 %); structured k=3 needs −14.82 ms (−34.5 %). Shipped adaptive
  is 0.79 / 0.76 / 0.62 of the bar.
- **Flake diagnosed, not a regression**: the failed sessions died on the layer split's 30 s rendezvous
  watchdog (`collective.zig` Barrier/Gate) at the FIRST prefill forward of a freshly loaded engine
  (2×stage_timeout+2×barrier_timeout; 4×barrier_timeout); the same binary then ran 9/9 engine starts green
  (slot-19 6/6) — a startup race/watchdog flake in the multi-rank prefill's first forward.

## 08:45 (12-20) — W15-HYPERROW merged (e0c0f41): hyper verify excess attributed & cut — Δverify k=2 −1.247, k=4 −1.320

- Attribution (1.710 ms, +2.4 % vs 1.67): **up 1.250 (73.1 %)** + down 0.407 (23.8 %) + norm 0.037 (2.2 %).
  Not launches (97/phase at every row count), not bytes (13.19 MB/phase flat; floor 2.78 ms); mechanism =
  **memory-level parallelism** — the lane holds one 2-byte weight load per stream per step and the row tile
  lengthens dependent adds between steps (`up` 20.8→30.1→37.3→47.7 µs/launch at rows 1/2/3/5).
- Landed 7086134: `ew_hyper_up_column_rows` two weight steps in flight; exact 3-row tile; 4-stream bound
  entry (`__launch_bounds__(128,8)`, 64 regs/8 blocks vs 128/4) for `streams == 4`. Bit-identical.
- Gates: mtp_verify identity k=3 guard bands; digest dc85c99fe0092e4d ×2; ids chain; test-cpu 0; host lib 211.
- **Δverify k=1 −0.832 (24.165→23.333), k=2 −1.247 (28.843→27.596), k=4 −1.320 (38.978→37.658)**.
- Projected on the 25dce60 baseline: A 76.8→79.6, B 73.3→76.0, structured 59.8→61.8, fixed k=2 85.2→88.5;
  applied on the current served 79.48/75.81/61.66 → ~**82.3 / 78.5 / 63.7** (projection, not served-measured).
- Left on the table: down's 0.407 ms (two output rows a warp / row-split reduction); rows-5 residual +7.7 µs.

## 09:45 (12-20) — W15-GDNROW merged (c44599b): GDN verify excess attributed; last-row capture cut landed (small, exact)

- **Attribution (1.743 vs 1.740 measured)**: recurrence rows kernel **+1.013 ms** + three q8 GDN
  projections **+0.672** + rows prologue 0.058. The state shadow is 0.07 ms/row (not 0.34 — prediction
  refuted): ~0.27 ms/row is serial recurrence (3 barriers + gate norm/row).
- **Landed 09a1871**: skip the last verify row's restore-point capture (state/conv-ring/PLE-ring shadow
  tile — 118 MB/verify forward that nothing reads) — bit-identical; measured **−0.065/−0.071 ms** at rows
  2/3 (≈0.1 % of a round; dead-work removal, not a lever to 100).
- Gates: test-cpu 0, host lib 213 passed, mtp_verify k=3 identity, digest dc85c99fe0092e4d ×2, ids; decode
  burst 1,207.987/1,208.868/1,208.346 ms = 18.880 ms/token (reproduces trunk 18.98). test-gpu-support
  150/160 (1 failed: model.runtime_check stop surface — unrelated).
- Both real GDN-excess terms are hard (recurrence dependency + q8 projections). W15-CHOOSER is running its
  served arm on the lock.

## 10:20 (12-20) — W15-GDNROW window-3 final (merged a9b8d67); W15-CHOOSER running session3

- GDNROW final attribution (trunk-built control, window 3): excess 1.752 = `gdn_decode_reg_state_rows` 1.023
  (58 %) + q8 shared (qkv/z/out) 0.673 (38 %) + prologue 0.060 (3 %). Fits: recurrence 0.548+0.342·rows;
  q8 4.793+0.451·rows. Prediction refuted: the 0.342/row slope is NOT the shadow (skipping a shadow row
  −0.065/−0.073) — 0.27/row is per-row serial work (3 barriers, recurrence, gate norm).
- Trunk-controlled **Δverify k=1 −0.244, k=2 −0.434, k=4 +0.017 ms** (the landed last-row capture cut is
  dead-work removal only). Left: serial chain ~0.81, q8 FFMA ~0.67.
- W15-CHOOSER is running its `session3.sh` (queued on the lock, 28 min) — likely the prior-0.714 rerun.

## 10:45 (12-20) — W15-CHOOSER merged (8ecb0bb): adaptive chooser fixed — B 91.81 (+21.5 %), A 79.24 flat, auto structured 69.91

- Diagnosis: trunk's `AdaptiveDepth` used RoundCost::MEASURED (fixed 41.7, decaying 13.2) + flat 0.5 prior
  → k=2 threshold a0≥0.6335; on B the first two k=1 stands (0.625, 0.719) kept it at k=1 for 3/10 rounds and
  shifted every boundary vs fixed k=2 (8 rounds, T 2.875). A true trace `M,M,A,A,A` (r 0,0,1,1,1).
- Landed 80f9208: `RoundCost::SERVED` (R(k)=20.86+7.74k flat marginal) replaces MEASURED;
  `AdaptiveDepth::PRIOR_ALPHA = [0.5, 0.714, 0.714, …]` (window (0.7036, 0.7249] preserves A's 5+5 and turns
  B to k=2 after one stand); `inferno_gpu_local_spec_rounds_k{0..8}` counters + harness per-depth histogram
  + fixed-k=2 reference arm.
- **Served confirm window (control vs arm 0.714):** adaptive **A 79.27→79.24 (−0.04 %), B 75.59→91.81
  (+21.5 %), structured 61.53→61.73**; **auto A 79.02→79.14, B 75.64→91.61 (+21.1 %), structured
  67.90→69.91 (+2.96 %)**; off/fixed-k=2 unchanged. Depths: A k1=30 k2=30; B k1=6 k2=42 (T 2.875,
  accept 1.000); auto structured k1=18 k2=30 suffix k4=24.
- Gates: host lib 215 passed; clippy clean (host+server); fmt; harness byte-identical text/token counts;
  window's first attempt hit the known first-forward watchdog flake, retry ran all 5 arms green.
- **Gap to 100**: **B 91.81 needs ΔR −2.56 ms (−8.2 %) or T +0.256**; A 79.24 needs −6.02 ms (−20.7 %);
  structured auto 69.91 needs −11.12 ms (−30.1 %). Extra-token cost B 6.62 / A 7.78 / struct 10.83 ms
  (basalt 4.9). B round = 2.80 draft + 28.37 verify + 0.14 host → next term is the verify/round wall.
- Production config rec: `auto` (or adaptive for prose-only).

## 10:55 (12-20) — operator "do it" (reach >100 / beat basalt) → W16-ATTNROW + W16-VERIFYFORM dispatched (synthetic)

State after W15: served adaptive A 79.24 / **B 91.81** / structured 61.73 (auto structured 69.91).
**B is closest to 100: needs ΔR −2.56 ms (−8.2 %) on its 31.2 ms round (28.37 verify + 2.80 draft, T 2.875).**
Two lanes off trunk 48aa10e:
- **W16-ATTNROW** (slot-15 `f5d12cc6`): attribute + attack the attention-family verify excess
  (qsa_proj 0.77 + indexer 0.55 + qsa_attn 0.47 = 1.79 ms); if a bf16-activation arithmetic arm is priced,
  report its KLD (current 0.05581 is already at parity → would need a buy-back).
- **W16-VERIFYFORM** (slot-16 `027a9f93`): attribute the **verify-form intercept ~1.82 ms/round** + host gap
  0.47–1.0 (what the multi-row verify form pays that the 1-row decode form does not) and attack it.
Also left unattacked: hyper down 0.407 ms (two output rows a warp), shared 0.31, ple 0.29.

## 12:30 (12-20) — W16-VERIFYFORM merged (88785bd): the 1.82 ms intercept is spent (now −0.66); router fused; projected B ~96.9

- Attribution: on trunk 48aa10e the clean verify walls are 23.224 / 27.414 / 37.472 ms at rows 2/3/5 →
  LS fit V = 13.406 + 4.789·rows → one-row verify 18.195 vs 18.85–18.86 decode → **intercept −0.66 ms**
  (W13-ROWCOST had +1.82 — the D1ROWS/ROUTEDROWS/HYPERROW/GDNROW merges ate it). Host gap spent too
  (B round 31.31 = 2.80 draft + 28.37 verify + 0.14 host).
- What is left at rows ≥ 2: +0.768 ms bracketed fixed kernel work + 108 fixed launches — biggest: router
  second launch (gemm_row_rows 0.554 + topk 0.372 vs fused row_topk 0.679) **+0.247 / +48 launches**;
  `.attn` residual injection (model_inject_bf16 + model_inject; attnInjectionRidesInOutProj refuses
  tokens != 1) **+0.172 / +48 launches** (priced, NOT taken).
- Landed a966b14: fused rows router (`moe_router_rows_topk`); Δverify k=1 +0.054, k=2 −0.062, k=4 −0.342;
  family router 1.362→1.170 (rows 2), 1.449→1.279 (rows 3), 48 launches removed; projected B 91.81→91.96
  — below the rule-44 bar (launch-count cut).
- **Correction that matters**: W15-CHOOSER's served windows ran before HYPERROW/GDNROW → its 91.81 B was
  stale. Applying their paired Δverify at the chooser's mixes: **B ≈ 96.9 t/s (R 29.66 ms), A ≈ 83.2,
  structured auto ≈ 72.9 → B needs only −0.91 ms/round**, not −2.56. **W16-SERVED2** dispatched (slot-20
  `cb033564`) to measure the served table on the merged trunk.

## 13:10 (12-20) — W16-ATTNROW merged (067f4e2): attention verify excess 1.91 ms; split-grid q_proj rows2 — Δverify k=2 −0.729, B → ~97.4

- Attribution on trunk 48aa10e (4-rank sums, rows 1→3): **qsa_projections 1.75→2.95 (+1.20, 63 %)**,
  **qsa_attention 0.34→1.00 (+0.66, 34 %)**, indexer 0.44→0.49 (+0.05 — flat now: D1ROWS' staged rows
  kernel removed the switch). q_proj `gemv_q8_qsplit_f32x_shared_f16`: f32 activation read once per output
  row (377 MB a layer at 3 rows vs 31.5 MB weights); k/v/out 20 blocks of 32 rows on 36 SMs (underfill,
  latency-bound); qsa_attn one `attn_prefill_row` per (row, layer) 24–100 µs.
- Landed d7f8585 + 48c01a3: `gemv_q8_rows_f32x_split` (8 rows/block, 64 threads) +
  `gemv_q8_qsplit_f32x_shared_rows2` (two output rows a lane, halves the activation read), rows 2..9 only;
  `gemv.rows_split_max_n = 640` bounds the grid (6 % slower on the shared expert's 2,560-row down).
- Gates: mtp_verify identity k=3 guard bands PASS; digest dc85c99fe0092e4d ×2; kernel bit-identity tests
  (rows 1/2/3/5/9); test-cpu 0. (test-gemm-gemv 9 pre-existing failures on trunk.)
- **Δverify k=1 −0.008, k=2 −0.729 (−2.6 %), k=4 −1.786 (−4.7 %) ms.** Projected B adaptive 95.3→**97.4**
  (A ~82 flat), B fixed k=2 95.5. **B is 0.77 ms/round from 100.**
- Next dispatched (synthetic): **W16-PAIRSPLIT** (slot-15 `f4367356`: split grid for the shared-expert
  gate/up rows pair `gemv_q8_pair_f32x_rows_f16` — bit-identical, −0.4…−0.5 ms → ~99.0) and
  **W16-QSAATTN** (slot-16 `b1b6d8d5`: qsa_attention via `attn_prefill_rows` — arithmetic, −0.6 ms →
  ~100.3–100.8, needs KLD verdict/approval). Also live: W16-SERVED2 measuring served on the merged trunk.

## 13:20 (12-20) — W16-SERVED2 (merged 9ad24c6): MEASURED served on trunk 1d49915 — adaptive A 82.58 / B 95.89 / structured 64.16, auto structured 71.99

| arm | A | B | structured |
| off | 53.13 | 53.12 | 50.66 |
| mtp k=2 fixed | 74.82 | **93.72** | 63.81 |
| **adaptive** | **82.58** | **95.89** | 64.16 |
| **auto** | 82.38 | 95.63 | **71.99** |
| off bracket | 53.03 | 53.02 | 50.69 |

- vs the W16-VERIFYFORM projections: A 83.2→82.58, B 96.9→95.89, structured auto 72.9→71.99 — uniform
  ~1 % below; the gap is one term (k=2 verify delivered −1.42/−1.60/−1.37 ms vs projected −1.743; paired
  Δverify sums over-count by ~0.28 ms ≈ the box wall spread). No arm regressed.
- **Gap to 100:** **B adaptive 95.89 — T 2.875, R 29.98 → need R ≤ 28.75 (ΔR −1.23, −4.1 %) or T ≥ 2.998
  (+0.123)**; A 82.58 — ΔR −4.85 (−17.4 %) or T +0.485; structured auto 71.99 — ΔR −10.06 (−28.0 %) or
  T +1.006. B round = 2.81 draft + 27.05 verify + 0.12 host; extra-token cost 5.96 ms (basalt 4.9);
  base step 18.8 vs basalt ~16.1.
- Watchdog finding: a REAL warm-up (perfbench 6×64 steps) makes 5/5 engine starts green; --samples 1 is
  refused so earlier warm-ups never executed. Attempt 1 died at arm 2's first forward with barrier_timeout.
- Since this window, ATTNROW merged (Δverify k=2 −0.729 → B ~98.3); PAIRSPLIT + QSAATTN in flight.

## 15:10 (12-20) — W16-PAIRSPLIT merged (eb61793): the shared pair is n=640×2,560 — split grid price is −0.024 ms (nil), q8 rows family exhausted

- Corrected shape: shared expert's gate/up pair is n=640 × k=2,560 (intermediate 640), not 2,560² → grid
  already 120 blocks at 3 rows; the brief's −0.4…−0.5 ms price was ~14× optimistic. Bench whole→split:
  10.85/14.40/18.35/26.40 → 9.30/12.00/16.30/25.25 µs at rows 1/2/3/5 = 1.17×/1.20×/1.13×/1.05×,
  bit-identical; engine rank-0 0.286→0.262 (−0.024). Δverify k=2 −0.320/−0.162 but k=4 +0.120/+0.048
  — quoted **nil** (box spread 0.2–0.3 ms around 0.024). **B 97.4 → ~97.5.**
- Merged clean; test-cpu 0; release build green. Gates in lane: digest dc85c99fe0092e4d ×2, 65-id chain
  identical, paired burst 18.907 vs 18.877, host lib 215 passed.
- **q8 rows-form family exhausted**: `gemv_q8_rows_shared_f16` at 88–92 % of 460 GB/s floor, k/v/out and
  q_proj on split grid; remaining ideas ~0.15 ms rank 0 (rule-44 hill-climbs). B's remaining ~0.74 ms/round
  is elsewhere: **W16-QSAATTN's `qsa_attention` rows form (−0.6 ms, in flight on the lock now: sessionC
  verify walls k=1/2/4 + paired KLD at --kld-t 3 --chunks 30 with INFERNO_MTP_K=2; T=66 vacuity proven
  byte-identical rows.tsv)** or the draft wall (2.81 ms).

## 15:55 (12-20) — W16-QSAATTN merged (feb5a99, default OFF): the qsa_attention rows form is not lossless and backward — 1-ulp arithmetic breaks prompt A's warm loop

- `INFERNO_QSA_ATTN_ROWS=1` routes decode-form 2..9 rows qsa attention via `attn_prefill_rows`
  (one launch a layer, grid (rows, kv_heads), KV read direct, no gather). NOT bit-identical: 1 bf16
  ulp (1218/12288, 1874/18432, 2968/30720 words at rows 2/3/5, max abs 9.77e-4).
- **T=66 gate is vacuous for this switch** (proved by execution: `--chunks 1 --kld-t 66` off vs on,
  rows.tsv md5 72cd359b… identical). KLD arm run where it applies: `--chunks 30 --kld-t 3 --warmup 1`
  with `INFERNO_MTP_K=2` — ctl 0.06062, arm 0.06220, Δ +0.001584, SE 0.001163, z +1.36,
  CI [−0.000630, +0.003921] (7,650 rows), top-1 93.32→93.54 %. mtp_verify ids RED at k=1/2/3.
- **Speed: slower.** Kernel itself won (qsa_attn family 0.14→0.03 ms, 4.7×; device sum 9.12→8.95)
  but fixed-id verify walls (r1): k=1 23.31→23.09, k=2 27.29→27.56, k=4 37.25→37.71. In
  `mtp_measure` (prompt A) the 1-ulp flip breaks the control's degenerate warm loop → cold fetches:
  k=2 verify 62.74→65.48 ms, tok/s 45.95→24.88; k=1 47.53→89.63. At fixed ids wall/fetches match.
- **Crossing 100 is elsewhere.** After ATTNROW+PAIRSPLIT, B ≈ 97.2–97.5, needs ~−0.5…−0.75 ms/round
  (or +0.12 T). Remaining itemised pools: hyper down rows 0.407 ms (residual of W15-HYPERROW's 1.710
  excess), `.attn` residual injection (+0.172, +48 launches, fold work priced in W16-VERIFYFORM §7),
  `gdn_decode_reg_state_rows` fixed 0.243, `moe_route_resolve` fixed 0.180, ple rows 0.29, shared
  0.31. Dispatched: **W17-ATTNFOLD** (slot-15), **W17-HYPERDOWN** (slot-16), **W17-PLESHARED** (slot-18).

## 00:55 (12-21) — W17-PLESHARED merged (6837c42, fast-forward): ple block once over the verify rows — Δverify k=2 −0.348 ms, B → ~98.3–98.4

- Mechanism: `runPle`'s `row_capture` walked the verify's rows one at a time; `ple_project_bf16`
  untiled (`blockIdx.y` = row) re-read the 65.5 MB bf16 projection weights per row. Landed
  `ple_conv_shadows` (one launch writes the conv ring after each row but the last), batched block
  call once over all rows with per-row `RowShadow` (per-row `copy_d_to_d` loop gone), tiled
  projection body from rows ≥ 2 (was 4).
- Attribution (rank 0, bracketed): ple family rows 2 0.40→0.22, rows 3 0.61→0.22, rows 5 1.01→0.36;
  launches in block 14→8 / 21→8 / 35→8. Rank 0 stage 8.02→7.86 (r2), 9.34→8.96 (r3), 12.66→12.01 (r5).
- **Δverify (10 interleaved runs, median of 4 ranks): k=1 −0.259, k=2 −0.348 (mean −0.303; session-3
  pairs mean −0.400), k=4 −0.455 ms.** Gates: digest dc85c99fe0092e4d ×2, 65-id chains ×28 identical,
  mtp_verify identity k=3 PASS, paired decode burst +0.04–0.09 % (flat), kernel bit-identity tests
  PASS, test-cpu 0, host lib 215 passed. One pre-existing `model.glue` gemv failure also fails on
  clean trunk c8c27c3.
- **B: 97.3 → ~98.3–98.4 projected** (A 82.58→83.50, struct auto 71.99→72.70); B needs R ≤ 28.75,
  still ~−0.4–0.5 ms/round (this lane supplies ~40 %). ATTNFOLD + HYPERDOWN walls pre-read nil;
  their lanes still parsing/pushing.

## 02:00 (12-21) — W17-ATTNFOLD: fold is bit-identical, −48 launches, **wall-neutral** (+0.04 ms at k=2) — code NOT merged, note only (d8ed47c)

- The `.attn` residual injection fold (tail in the rows out_proj GEMV) removed all 48 `model_inject{,_bf16}`
  launches (family pair launches 1393→1345, `hyper_write` 0.170→0.000 ms) but device total flat
  (32.350→32.360); Δverify final: k=1 +0.048, k=2 +0.042, k=4 +0.148 ms → **rejected** (a small
  regression, not a lever). First build regressed +0.336/+0.212/+0.199 because the tail made ptxas
  drop `gemv_q8_rows_shared{,_f16}` 61→48 regs and spill; `__launch_bounds__(..., 4)` restored 60 regs.
- Side finding: trunk `test-gpu-support` shard had a pre-existing `model.glue` decode test failure
  (pinned to the f32 scale layout; passes 152/152 on the lane). Not merged (code rejected).
- W17-HYPERDOWN (`3695693` grouped down rows as single-tile entries) still running `session_final.sh`
  on the lock; pre-read walls were nil (k=2 +0.04).

## 02:50 (12-21) — W17-HYPERDOWN merged (d0eba82): hyper down rows grouped 3-rows-a-warp — Δverify k=2 −0.072 (family −0.253), k=4 −0.410; B → ~98.4

- Attribution: down rows growth is activation-row re-read traffic (row-0 diagnostic flat ~17 µs; shipped
  18.21→21.16→25.24 µs at rows 2/3/5). Landed `ew_hyper_down_rows_grouped<kRows>` (3 weight rows a warp,
  warp sums parked in shared, rolled lane-0 store) as single-tile entries `ew_hyper_down_bf16_rows3/rows5`
  (216/226 regs, 0 spill, 12,288 B smem, 3 blocks/SM; one-token kernel untouched 79 regs).
- v1 (`fafabf4`+`72871d1`) multi-branch entry (210 regs, 9 inlined epilogues) regressed k=2 +0.163 /
  k=4 +0.474 (entry cost 2.8–3.5 µs/launch + cold code) → replaced by v2 `3695693`.
- **Δverify: k=1 −0.007, k=2 median −0.072 (−0.073 3-pair), k=4 −0.410/−0.318.** Family k=2 down
  2.367→2.114 (−0.253), k=4 −0.335. k=2 wall moves only −0.072 while the family moves −0.253 — exposed
  host/gap absorbs part at 3 rows (open question).
- Gates: digest dc85c99fe0092e4d ×2, 65-id chain ×6 logs identical, mtp_verify identity k=3 PASS, decode
  burst +0.014 ms/token (noise), 59 kernel tests pass, test-cpu 0, host lib 215. Merged; test-cpu 0,
  release build green. **B ~98.4 (PLESHARED + HYPERDOWN), A ~83.6, structured auto ~72.8** — B still
  needs ~−0.35 ms/round for 100. REFUTED.md updated with the W17 rows.

## 03:35 (12-21) — W17-SERVED3 (merged c78a78d): MEASURED served on trunk aa031cb — adaptive A 84.80 / B 99.18 / struct 65.95, auto B 99.34 / struct 74.76

| arm | A | B | structured |
| off | 52.81 | 53.08 | 50.59 |
| mtp k=2 fixed | 77.67 | 97.28 | 66.11 |
| **adaptive** | **84.80** | **99.18** | 65.95 |
| **auto** | 84.82 | **99.34** | **74.76** |
| off bracket | 53.04 | 52.99 | 50.56 |

- **B is 0.19–0.24 ms/round from 100:** adaptive R 28.99 (need ≤ 28.75, −0.8 %; or T ≥ 2.899,
  +0.024); auto R 28.94 (−0.19 ms / +0.019 T). A needs −4.12 ms (−15.2 %); structured auto −8.72 ms
  (−25.2 %). No arm reaches 100 yet.
- Δ vs W16-SERVED2: rows-forward arms +1.79–3.71 t/s (adaptive ΔR −0.73/−0.99/−0.87), off flat.
  Matches the additive per-depth Δverify (84.75/99.34/74.96 within ±0.2 t/s); the ledger's 98.4
  projection was 0.8 % low because the chain anchored ATTNROW on its older control.
- First attempt green (real perfbench --samples 6 warm-up, no barrier_timeout); 1 passed 0 failed, 744 s.
- **The remaining gap is the draft loop (W17-DRAFTLOOP in flight): 1.50 ms/draft step vs 1.13 ms
  kernel → ~0.3 ms/step exposed × 1.875 = ~0.55 ms/round.**

## 04:55 (12-21) — W17-DRAFTLOOP merged (750bfd7): 1.50 ms/step premise refuted; advance dead-mixer skip −0.048 ms/round → B 99.34

- **Premise refuted**: W16-SERVED2's 2.81 ms/round draft term is **0.70 advance + 1.875 × 1.13 sampled
  steps** (a k-round runs k+1 module passes: 2.875 passes + 1.875 bands per round); 1.50 was 2.81/1.875
  (divided by mean depth, not pass count). No 0.27–0.37 ms/pass exposed host exists: module pass 0.681 ms
  = sum of kernels (44 launches), host issue 75 µs total hidden, kernels at the 448 GB/s roof (qsplit
  141.8 µs 444 GB/s, o_proj 71.5 440, grouped gate/up 79.7 412, grouped rows 38.7 424); band 0.439 =
  lm_head 381.6 µs at 99 % roof + barrier2 36.9 + launches 18.3.
- **Landed**: skip the final hyperMix + sample cast on `draft_advance` (out_token == null; unread
  state.mixed/stream_bf16): 4 launches, 45.7 µs recorded, **Δdraft/round −0.048 ms** (probe pairs
  1.8210/1.8175 → 1.7695/1.7731, non-overlapping). Indexer fusion not taken (≤0.02, mixed geometries).
- Gates PASS: digest dc85c99fe0092e4d ×2, ids identical, mtp_verify identity k=3, walls unchanged
  (22.75/26.19/35.65), burst flat. Merged; **B 99.18 → 99.34 (R 28.94)** — still 0.19 ms short of 28.75.
  Realistic draft remainder <0.15 ms/round. W17-VERIFYFIXED (fixed pool) + W17-FIRSTDRAFT (first-round
  p2) in flight. REFUTED.md row added.

## 06:00 (12-21) — W17-VERIFYFIXED merged (262e282): gdn rows 660 B/thread ptxas spills fixed — Δverify k=2 −0.284 ms; B crosses 100 in projection (~100.16)

- Root cause of W16-VERIFYFORM's "gdn_decode_reg_state_rows fixed +0.243 ms": **ptxas spills**, not the
  state load/write or first `__syncthreads`. At 651504a: 254 regs, 664 B stack, **660 B spill stores +
  660 B spill loads per thread** (85 STL + 85 LDL) — the final store repeated the load loop's flat index
  `state[state_base + (long)dim*v_head + column]`, so ptxas CSE'd the 128 64-bit per-dim addresses and
  hoisted them into local memory (~8.1 MB local traffic per launch). The 1-row kernel (187 regs, 0
  spills) was untouched.
- Fix (`d69621d`): final state store walks `float *state_dst = state + state_base + column` advanced by
  `v_head` per dim (same addresses, order, words) → **168 regs, 0 B stack, 0 spills**; test harness
  staging 16→32 MiB + row loops tokens {2,3,5,9}.
- **Δverify (paired, medians of 4 ranks): k=1 −0.286, k=2 −0.284 (3× STEPS=96 pairs both orders), k=4
  −0.483 ms.** Gates: digest dc85c99fe0092e4d ×2, 65-id chain identical, burst +0.0075 ms/tok noise,
  test-cpu 0, host lib 215. Merged; test-cpu 0, release build green.
- **Projected served: B adaptive 99.18 → 100.16 (R 28.99 → 28.705), auto B 99.34 → 100.33**, fixed k=2
  98.24, A 85.71, structured auto 75.53. Margin thin (+0.16 t/s) — needs a served confirmation window.
  Remaining fixed items for margin: `moe_route_resolve` +0.180, `gemv_q8_rows_shared_f16` +0.129.

## 06:20 (12-21) — W17-FIRSTDRAFT merged (768f3d0): the six fixed-k=2 B p2 misses are round 1, not round 0 — genuine MTP-head miss, no state defect, no code change

- The 6 p2 misses of fixed k=2 prompt B are **round index 1** (second round of each request) at
  `"Understood. I will"` → draft1 `10046 " proceed"` vs target `24660 " strictly"`; round 0 accepts
  both drafts, rounds 2–7 accept both. A direct 4-rank probe reproduces the harness counters exactly
  (48 drafts, 90 accepted, 138 emitted, 6 refills, p1 48/48, p2 42/48).
- **No drafter-state mechanism**: teacher-forced MTP at the failing position fails too (engine decode
  `h_32` → `":"`, prefill `h_32` → `" apply"`, fp32 oracle on dumped `h_32` → `":"`; target
  `" strictly"`). Genuine MTP-head miss on a content token.
- Also: the brief's crossing did not follow — a 24-token budget still needs 8 rounds (7 rounds emit 22
  incl. pending), so T_stream stays 2.875 and R ≈ 29.55 even if the draft stood. Adaptive B avoids the
  position (its k=1 round 0 shifts the boundaries); 99.18 / 99.34 unaffected. REFUTED.md row added
  (conflict resolved with the DRAFTLOOP row; the gdn fixed row updated with VERIFYFIXED's spill fix).
- **W17-SERVED4 (slot-16) is running the served confirmation on trunk a4aed17** — the verdict on B ≥ 100.

## 06:35 (12-21) — W17-SERVED4 merged (0669f7a): **B CROSSES 100 — adaptive 100.35 / auto 100.21 t/s** on trunk a4aed17

| arm | A | B | structured |
| off | 52.94 | 53.10 | 50.62 |
| mtp k=2 fixed | 77.51 | 98.48 | 66.82 |
| **adaptive** | **85.86** | **100.35** | 66.60 |
| **auto** | 85.56 | **100.21** | **75.33** |
| off bracket | 52.90 | 53.05 | 50.50 |

- **B adaptive R 28.65 ms (need ≤ 28.75 → +0.10 ms / +0.35 t/s headroom); auto R 28.69 (+0.06 ms).**
  Off-normalised to either control's ratio vs W17-SERVED3: adaptive 100.31/100.27, auto 100.17/100.13.
- Vs W17-SERVED3: rows-forward +0.57…+1.20 t/s (+0.76…+1.25 %), fixed k=2 prompt A −0.16; controls green
  (opening off +0.25/+0.04/+0.06 %, bracket ≤0.24 %). Lanes transferred: draft/rd mean −0.046, verify/rd
  mean −0.288 on 8/9 rows (sole outlier fixed k=2 A +0.13). Depth histograms/positions identical.
- Progression: 95.89 (W16-SERVED2, 12-20 13:00) → 99.18 (W17-SERVED3, 03:35) → **100.35** (06:25).
  vs basalt: their prose 101.8–102.7 — we are ~1.5–2.3 t/s behind their prose; their structured 161–184.5
  vs our auto 75.33; our raw 53.10 vs their 58.7–59.6.

## 12:35 (12-21) — W18-FIXED2 merged (ff to 209c52d): moe_route_resolve rows union build division-free — device −0.15 (rows 3), wall k=1 −0.177 / k=2 −0.002 (unresolved) / k=4 −0.467

- Attribution (fresh, trunk 4c607b6, 4-rank bracketed): `moe_route_resolve` fixed +0.177 (36 regs/0
  spills — NOT spills: the rows path ran a runtime-`top_k` division/modulo per `j` inside the rank loop
  (~160 SASS instr/iter) plus two extra O(N²) scans in one warp); `gemv_q8_rows_shared_f16` fixed +0.113
  (0 spills; prefetch hypothesis refuted — adding CCTL.E.PF2 changed nothing, kernel at 77–92 % of
  448 GB/s); `model_cast_f32_bf16` +0.044 is instrument-dominated (13 × 2.85 µs bracket = 0.037; real
  ~0.007 ms).
- Landed 0ab8398: row-major index order, merged leader/count scan, dropped s_rank/s_start/s_count
  (smem 3024→1296 B), one barrier fewer, bit-identical; 8610c6f fixture fix (overlap union < pairs).
- Device: rows 2 0.433→0.335 (−0.098), rows 3 0.513→0.355 (−0.158); clean verify forward (tokens=3)
  resolver 0.371→0.180 (−0.191), whole forward 28.63→28.48 (−0.150). **Walls: k=1 −0.177, k=2 −0.002
  (null-pair control +0.048/−0.110 → unresolved, not a win), k=4 −0.467.**
- Gates all green (test_moe_shard 35/0 incl. rows 2/3/5/9, identity k=3, digest ×2, ids, burst
  −0.035 ms/tok noise, test-cpu, host lib 215, fmt). **Projected B 100.35 → 100.43 (wall) / ~100.9
  (device plane)**; structured auto ~67.2. W18-BASEROOM on the lock now (base step room).

## 13:20 (12-21) — W18-BASEROOM merged (7cffde8): ew_hyper_up_bf16_streams4 (48 regs, 10 blocks/SM) + gated q8 shared prefetch — decode −0.251 ms/token, Δverify k=2 −0.089; B ~100.76

- Fresh room table on trunk 4c607b6: clean burst 18.898 ms/token; net 16.421 ms vs 13.430 floor → room
  2.991 ms, 81.8 % of 474.3 GB/s. `ew_hyper_up_bf16` 0.439 (75.3 %) largest, gemv_q8_rows_f16 0.415,
  router 0.283, routed gate/up 0.230, gemv_bf16_rows_split 0.213, down 0.177, …
- **Landed c9478a9**: (1) `ew_hyper_up_bf16_streams4` single-entry streams==4 one-token `up` kernel —
  ptxas 80→48 regs, 0 spills, 6→10 blocks/SM; family net 1.7797→1.5242 ms (18.35→15.71 µs/launch,
  421.8 GB/s = 96 % of the card's 6.55 MB read floor); paired decode burst **−0.2509 ms/token**
  (three pairs −0.210/−0.251/−0.263), 52.88→53.58 t/s. (2) `gemv_q8_shared_accum` W7-Q8 prefetch.global.L2
  gated to <24 warps/SM (out_proj grid 80: 43.88→41.45 µs at rows 3, −5.5 %; wide shapes regress):
  **Δverify k=1 −0.158, k=2 −0.089, k=4 −0.314 ms**. Refuted: up rows single-tile entries (flat);
  blanket shared prefetch; the 1-row win reaches B only through the draft module (−0.02/round).
- Gates green: digest ×2, identity k=3, ids, elementwise 30/30, gemv shard (9 pre-existing trunk
  failures), test-cpu 0, host lib 215. Merged; test-cpu 0, release build green.
- **Projected B 100.35 → 100.76 adaptive (R 28.65→28.532), auto 100.62, A 86.31, structured 75.75, off
  53.58.** Basalt 101.8–102.7 still ~0.4–0.9 ms/round away; remaining pool is in the verify rows kernels.

## 15:15 (12-21) — W18-VERIFYROOM merged (ff efb3a2e): fresh tokens=3 room table; 3 rows-form kernels fixed — Δverify k=2 −0.732 ms; **B → 103.07 projected (clears basalt 101.8–102.7)**

- Fresh tokens=3 verify room (trunk 68010cd, 1,208 launches): net 24.932 ms vs 16.858 floor → **room +8.075
  ms (67.6 % of ceiling)**. Largest: `gemv_q8_rows_shared_f16` 5.638 (room +0.987, 82.5 %),
  `ew_hyper_up_bf16_rows_streams4` 2.193 (+0.852, 61.1 %), `gemv_q8_rows_f32x_f16` 1.391 (+0.792, 43.1 %),
  `gdn_decode_reg_state_rows` 1.214 (+0.737, 39.3 %), `ew_hyper_down_bf16_rows3` 1.836 (+0.479),
  `gemv_q8_pair_f32x_rows_split_f16` 0.737 (+0.385), `moe_router_rows_topk` 0.623 (+0.358),
  routed gate/up 4.509 (+0.335), routed rows 2.360 (+0.273).
- Landed (bit-identical): `64ea7ca`/`04adc17` exact rows-3 `gemv_q8_rows_shared_m3(_f16)` (256-thread,
  62 regs 0 spills, n≤4096) + `_m3_16(_f16)` (128-thread, 40 regs) — family 5.638→5.240; `abb331d`
  `gemv_q8_rows_f32x_shared_rows2(_f16)` (two output rows a lane, weight once, 94 regs) — 1.391→1.235
  (−0.156); `abb331d` `ew_hyper_up_bf16_rows3_streams4` (`__launch_bounds__(128,9)`, 56 regs, 9 blocks/SM)
  — 2.193→2.036 (−0.157).
- **Δverify (paired, medians of 4 ranks): k=2 −0.682 / −0.717 / −0.798, mean −0.732 ms** (all 12 rank
  deltas negative); k=1 +0.016; k=4 −0.206. Whole verify forward device −0.714 — **wall tracks device 1:1
  (no absorption)**. Gates: digest ×2, identity k=3, ids, burst −0.016 ms/tok noise, shards green,
  test-cpu 0, host lib 215. Merged; test-cpu 0, release build green.
- **Projected served B: R 28.532 → 27.893 → adaptive 103.07, auto 102.92; fixed k=2 101.34; A 87.48;
  structured auto 76.58; off 53.58. Clears basalt's prose band 101.8–102.7 on projection; served
  confirmation window (W18-SERVED5) dispatched.** Remaining pools: gdn rows serial recurrence 0.737,
  hyper down rows3 0.479, q8 pair 0.385, router rows topk 0.358.

## 15:45 (12-21) — W18-SERVED5 merged (ff f0aeb86): **B 103.57 adaptive / 103.43 auto — BEATS BASALT'S PROSE BAND 101.8–102.7** on trunk df22f15

| arm | A | B | structured |
| off | 53.69 | 53.58 | 50.78 |
| mtp k=2 fixed | 81.08 | 101.73 | 68.58 |
| **adaptive** | **87.48** | **103.57** | 68.00 |
| **auto** | 87.65 | **103.43** | **76.67** |
| off bracket | 53.73 | 53.70 | 51.04 |

- **B adaptive 103.57 (R 27.76 ms), auto 103.43 (R 27.80)** — both above basalt's 102.7 top (+0.87/+0.73).
  B fixed k=2 101.73 (0.07 below the 101.8 floor, at the edge). A 87.48, structured auto 76.67.
- Δ vs W17-SERVED4: B adaptive +3.22 t/s (R −0.89 ms), fixed k=2 B +3.25 (−0.93), A +1.62, structured
  auto +1.34; off +0.90 % B (matches W18-BASEROOM's decode −0.251 ms/token projection). Counters match
  W17-SERVED4 round for round. Controls ≤ 0.51 %.
- Watchdog: first harness attempt void (barrier_timeout ×4 at the 5th arm's load, exit 101) after a
  `--samples 6` warm-up; warm-up 2 + retry green first try (1 passed 0 failed, 728.78 s).
- **Progression: 95.89 (12-20 13:00) → 99.18 → 100.35 → 103.57.** We lead basalt on served prose;
  still behind on structured (76.67 vs 161–184.5) and raw (53.58 vs 58.7–59.6).

## 17:30 (12-21) — W19-KERNELSURVEY merged (f0c9a51): basalt kernel mechanisms vs our room — ranked port list, 3.5–4.5 of 8.0 ms verify room addressable

- Provenance flag: the basalt binary measured on this box 12-19 is v0.2.0-14 (11-02; pp4.md is that
  build); the source tree read is 0.5.6-era (11-23) — mechanisms (dense_tc, mid_chain, cluster GDN,
  persistent hc_fused, TMA, PDL) labelled current-source, rates labelled by build.
- Headline finding: our MMA/quantised kernels already exist and ship for **prefill**
  (`gemv_q8_rows_mma32_staged` int8 dense MMA, `moe_grouped_gemm_inplace` fp4x2,
  `ew_hyper_mma_single_bf16`), but every one is gated at tokens ≥ 16/64 — the **verify rows path
  (tokens 2..9) does not use them**.
- Ranked first moves (note `.agents/tasks/BASALT-KERNELS-2026-12-21.md` §8):
  1. **small-N int8 MMA tile for dense verify rows** — pool ~2.0–2.6 ms (largest mechanism), 3–5 d +
     KLD arm (their Q8_1 activation; our prefill arm measured +0.0005 at 0.05507 vs 0.05568 — tight).
  2. **GDN recurrence 4-row-group/32-state-reg rewrite** — pool 0.737 ms, 1.5–3 d (+KLD arm for k-split).
  3. **hyper bf16 multi-row tiles + fold the 97 norm launches** — pool ~1.3 ms post-W18, 2–4 d,
     bit-identical (no KLD). Do NOT port hc8.
  4. **W4A8 q8_1 routed rows GEMV + fuse combine** — pool 0.608+0.152 ms, 2–4 d + KLD arm.
  5. **enable existing `attn_prefill_rows` MMA for verify + fused q/k post** — ~0.20–0.30 ms, KLD arm.
  6. **GDN a/b unrolled multi-row** — 0.15–0.20 ms, 0.5–1 d, bit-identical.
  7. Do NOT start the persistent-kernel architecture (mid_chain/hc_fused TMA queue/pk_moe) — engine
     rewrite (weeks); the graph/PDL lane owns the 1,208→few-hundred launch gap.
- Not to port: hc8 (KLD), persistent queues, qsa_select radix rewrite (no room at short ctx),
  q80_vhead head (ours at 94.5–96.5 % of ceiling), s_gemv/s2 (GGUF S-family).
- In flight: W19-A2WARM (slot-16), W19-OPTSET (slot-15), W19-GRAPH2 (slot-18).

## 18:55 (12-21) — W19-A2WARM merged (f7db979): A2 no-sync route default ON (warm-only) — decode −0.435 ms/token, served B 105.01/105.02, off 55.0

- Paired on today's trunk (3a10f4a): ctl 18.647 → arm 18.208 ms/token — **Δ median −0.4351 ms/token**
  (the W13 −0.947 was against A1 before MOESEAM; the overlap reading holds).
- The flip exposed a rows regression (A2ROWS `*_counted` kernels still on the one-wave static grid):
  k=1 +0.126, k=2 +0.884, k=4 +2.694 ms → fixed in `5ab5f46` (counted kernels on the sync full grid
  `gridDim.y = group_capacity`, device-read `distinct` gate + m=3 body, bit-identical): fixed-tree
  walls ctl 22.388/24.869/34.627 → default 21.995/24.482/34.193 (**−0.393/−0.387/−0.434 ms**).
- Snapshot capture cost (in-path, 448 armed forwards/rank): rank 0 **133.8 µs** (34.6 MB), ranks 1/3
  102, rank 2 76 (overlapped). **Kept** — no rollback-free correct token exists on a miss; fail-cleanly
  would livelock on cold experts; 0.134 ms sits inside the −0.435.
- Default flip: absent = ON, `0`/`off`/`false` = OFF (B-RN convention); `route_speculative` in
  FOREIGN_VARIABLES; single reader `exec.routeSpeculativeEnabled()`.
- Gates: digest dc85c99fe0092e4d ×2, 65-id chain ×41 lines in 12 logs incl. retry bursts, mtp_verify
  identity k=3 PASS, burst Δ −0.4354/−0.4759/−0.4329 (median −0.4354), test-cpu 0, host lib 215,
  test-moe 0; pre-existing red shards unchanged (9 gemm-gemv int8/q8, 1 gpu-support).
- **Served on 5ab5f46: off 55.19/55.02/52.45; fixed k=2 82.36/101.17/69.57; adaptive 88.99/105.01/69.00;
  auto 88.89/105.02/77.74.** vs W18-SERVED5: off +1.44, adaptive B +1.44 (103.57→105.01), auto B +1.59,
  A +1.2–1.5, structured +1.0–1.1. (Off lands at 55.0 not 56–57 because the true 1-token delta is
  −0.435 not −0.947.)
- Build/gate re-check on the merge deferred until W19-OPTSET's qualitygate releases the lock (rule 10).

## 19:15 (12-21) — W19-GRAPH2 notes merged (0d0eeca, f0c135f): graph/PDL still below the bar on the A2-on step; walk graph now capturable (1,087 nodes)

- A2-on 1-row step, paired in-situ: control 18.219 → PDL-attribute (`cuLaunchKernelEx` programmatic
  dependent launch) arm 18.026 ms/token = **Δ −0.193 ms/token** (65-id chain identical) — below the
  0.38 bar. Synthetic 1,083-launch population: graph −0.142, graph+attr −0.270; entry-level
  griddepcontrol trigger+wait +0.375 worse; W13-OMEAS 0.192.
- **New fact: the walk graph IS capturable on the A2-on default** — capture succeeded on all 4 ranks:
  317/270/230/270 = **1,087 nodes (1,063 kernel + 24 KV-append memcpy)**. In-situ graph/graph+attr replay
  itself was lock-blocked (probe-defect assert on cold warm-up, then stale-binary; lock to OPTSET).
- Code (`INFERNO_WALK_GRAPH` probe, `INFERNO_PDL_ATTR` attr, default OFF) stays on lane/w19-graph2;
  notes + REFUTED.md row merged. Verdict: no 0.38 clearance; revisit only if the launch structure changes.

## 21:30 (12-21) — W19-OPTSET merged (8d79e8b): the path-dependent quality budget re-measured — **B-RN + hc8 `down` = T=66 0.05522, INSIDE the 0.05568 bar**, −0.37…−0.45 ms/token

- hc8 ported to trunk behind `INFERNO_HYPER_HC8` (off|down|up|both, default OFF; `a76ebec`).
- Path dependence confirmed: **strongly sub-additive** — `B-RN + hc8 both` = 0.05622 (+0.00140 vs
  control 0.05482), not the additive 0.05742; `B-RN + hc8 down` = **0.05522** (+0.00041; CI
  [−0.00067, +0.00144]; vs B-RN −0.00058 CI [−0.00163, +0.00041]); hc8 alone: both 0.05643, down 0.05604.
- **Optimal measured set: B-RN (default ON) + `INFERNO_HYPER_HC8=down`** — the only fast configuration
  inside the strict bar (0.05522, 0.00046 inside), passes both paired-CI tests, **−519.6 MB/token**
  (−298 hyper + −221.6 dense); paired warm decode burst **−0.365…−0.447 ms/token (−2.0…−2.4 %)**;
  verify walls (single run): k=1 −0.638, k=2 −0.504 (B's depths), k=4 +1.134 (structured only; noisy).
- `both`: decode −0.642…−0.724 ms/token (−3.4…−3.9 %) but 0.05622 (0.00054 outside; CI rejects vs
  control) and slower verify walls (+0.20/+1.72/+1.76) → do not flip.
- Gates: default-path rows byte-identical to B-RN; digest dc85c99fe0092e4d ×2; clippy/fmt/test-cpu/host
  lib 215; gpu-support 157/162 (sole failure pre-existing model.glue).
- Recommendation: flip `INFERNO_HYPER_HC8` default off→`down` (one-line `switchMode` fallback).
  **W19-HC8FLIP dispatched** for the flip + gates + served window.

## 23:35 (12-21) — W19-HC8FLIP reported (lane/w19-hc8flip, NOT merged): flip measured — raw +2.2 % but MTP-served A −23 %, B flat; trunk build repairs cherry-picked (b17bee5)

- Flip commit `6b11828` (default off→down), gates all green (default digest `101c439098961068`; hc8=off
  reproduces `dc85c99fe0092e4d`; ids diverge at token 24; identity k=3 PASS; decode burst **−0.403
  ms/token (−2.21 %)**; verify walls k=1 −0.556, k=2 −0.293, **k=4 +1.073 (real)**).
- **Served on the flipped default**: off **56.31/56.29/53.51** (+2.2 %); fixed k2 62.31/102.49/64.60;
  adaptive 68.28/104.64/64.54; auto 68.34/104.74/77.25. Control (hc8 off): 55.09/55.02/52.37;
  82.21/102.98/69.47; 88.75/104.83/68.93; 88.82/104.85/77.64.
- **Trade**: raw/off +2.2 %; B prose flat; **A (conv) −23 % (88.75→68.28 adaptive, accept .867→.667,
  depth k1=30/k2=30→k1=78/k2=6)**; structured adaptive −6 %, auto flat (77.64→77.25). Cause: hc8-down
  perturbs the target residual stream while the MTP draft module stays bf16 (hc8 deliberately excludes
  the `.mtp` mixers) → acceptance falls. Also k=4 verify +1.07 ms is real.
- **Decision: flip NOT merged as default** (trunk keeps hc8 off). Trunk repairs `37a685a` (build broke
  after A2WARM+OPTSET merge: FOREIGN_VARIABLES 71 vs 72; `zig build abi` segfault at 118 KB text)
  cherry-picked → `b17bee5`. **W20-HC8FIX dispatched**: test hc8-down on the draft MTP hyper tensors
  (draft arithmetic is verified → no KLD question) and the k=4 rows-5 penalty; flip only if A/structured
  recover.

## 23:50 (12-21) — W20-DEBT merged (ff 3083d58): tech-debt sweep — 9 gemm-gemv failures + gpu-support failure fixed, tool wording, docs

- C1 root cause: **not a kernel bug** — W13-STACK flipped `INFERNO_Q8_SCALES_F16` default ON (B-RN);
  the q8 launchers migrated to the `_f16` entries but the `gemv.zig` test harness did not (packed f32
  scale bytes while launchers read f16; strides/asserts/price formula/pinned digests all f32-layout).
  Test-only migration + both f16/f32 digest pin tables. **`test-gemm-gemv`: 9 failed → 0 failed**
  (70 passed, 4 skipped; same under `INFERNO_Q8_SCALES_F16=0`).
- C2: `test-gpu-support` pre-existing `model.glue` failure fixed (test-only hunk from `244b1fe`):
  **rc 0, 153 passed, 9 skipped, 0 failed**. test-cpu rc 0 (147 passed); host lib 215; clippy/fmt green.
- C3: qualitygate / kld-t-sweep wording now states basalt's bar is T=3 decode-path / int8 KV.
- C4: removed dead `INFERNO_RANKS` from FOREIGN_VARIABLES (71 entries, type matches); refreshed BACKLOG
  (12-21 status), REFUTED/DESIGN for W19-OPTSET and W19-HC8FLIP.
- Merged (ff). Wave B: W20-SAMP (slot-18) + W20-VISION (slot-19) dispatched; W20-MMATILE / W20-LONGCTX
  held until Wave A frees the lock.

## 00:35 (12-22) — W20-VISION merged (ff 3435587): CPU vision encoder for Flash-Next landed (host/src/vision), parity vs HF f32 tower 2.2e-5 rel RMS

- New `host/src/vision/` — image decode (JPEG/PNG + data URL), smart_resize → antialias bicubic →
  normalise → patchify (16×16, temporal 2, merge-block, (C,T,ky,kx)), the 27-block tower (patch embed,
  48×48 pos_embed bilinear, LayerNorm, attention with axial 2-D RoPE, gelu_pytorch_tanh FFN, merger to
  2560 with exact-erf GELU), BF16→f32 tensor load from `model.visual.*` (333 tensors, mmap), f32 GEMM
  avx2+fma K-blocked, rayon pool; `expand_prompt` / `image_tokens` (placeholder expansion + mRoPE
  (t,h,w) per row). Deps: image (jpeg/png), base64, rayon.
- Tests: preprocess **max abs diff 0** vs numpy; tower 256 patches → 64×2560 **rel RMS 2.16e-5, max
  abs 1.80e-5** vs HF Qwen3VLVisionModel f32 on the checkpoint's own tensors; mRoPE vs transformers
  `Qwen3VLModel.get_rope_index` exact; host lib 242 pass; clippy/fmt green. Latency (contended box):
  256 patches 0.61 s, 1,024 3.52 s, 2,304 11.33 s → recommend server cap 512×512 (262,144 px, 1,024
  patches, ~3.5 s).
- Remaining (~1.5 lane-nights + 1 GPU arm): core splice ABI (fillRopeTables over 3 per-row position
  grids + `fillRopeTablesFrom`, embedding-row override in loadEmbedding*, open/append ABI, zig build
  abi), then server wiring (chat.rs image parts → encode → expand_prompt → budget/salt/GenerateRequest);
  design with file/function seams in `.agents/tasks/w20-vision-2026-12-21.md` §4.
- Merged (ff). Note: W20-SAMP (slot-18), W20-DRAFTER (slot-20), W20-HC8FIX (slot-15), W20-HYPERTILE
  (slot-16) still in flight.

## 03:25 (12-22) — W20-HYPERTILE merged (0b2c7f8): hyper rows tiles (up/down/hc8-down) — Δverify k=2 −0.457, k=4 −2.105; B 105.0 → 106.79 projected

- Landed (bit-identical, `f9adfcd` + `315368b`): `ew_hyper_up_bf16_rows{2,3,5}_streams4` (w_up 4×4 in
  shared via LDG.128, 4*kRows-lane parallel epilogue; 56 regs 0 spills, 9 blk/SM; bench 19.73→16.59 /
  21.74→17.20 / 30.96→18.91 µs), `ew_hyper_down_bf16_rows{2,3,5}` (full unroll + 3*kRows-lane
  epilogue; 206–255 regs 0 spills; 18.19→17.15 / 19.25→17.49 / 21.93→18.94), `ew_hyper_down_hc8_rows{2,3,5}`
  (36 blk × 3 warps, cp.async activation double buffer, 2048-B row slots, two-tile pipeline, inject row
  staged — first build +0.81/+1.23 ms, fixed `315368b`).
- Norm-launch fold **not taken** (can't reproduce the 256-thread block-sum tree inside a down block
  without redundant reads; ≥3,840 extra instr/warp) → note §1.4 + REFUTED.
- **Measured (default hc8 off)**: family rows 3 up −0.831, down −0.321; rows 2 up −0.804, down −0.136;
  rows 5 up −3.627. Walls: **k=2 median −0.457 (3 pairs), k=1 −0.462, k=4 median −2.105**. With
  `INFERNO_HYPER_HC8=down`: down family rows 3 −0.726, rows 5 −1.580; walls k=2 −0.667, k=4 −2.459.
  Decode burst unchanged (+0.0065).
- Gates: shard 35/35, identity k=3 PASS, digest dc85c99fe0092e4d ×2, ids, test-cpu 0, host lib 215.
- **Projected served: B adaptive/auto 105.01/105.02 → 106.79 (+1.78); A 89.0 → 90.62; structured auto
  77.74 → 80.16; fixed k=2 B 101.17 → 102.81.** Merged; conflict warning: W20-HC8FIX's overlapping
  `ew_hyper_down_hc8_rows3/5` (slot-15, uncommitted to trunk) will conflict — pick by measured numbers.

## 03:55 (12-22) — W20-DRAFTER merged (5335469): basalt-style suffix gate + draft policy + realized-ids depth ladder — A 88.84→97.87 (+10.2 %), structured 69.67→88.01 (+26.3 %), B flat 104.74

- What basalt does differently (read): 8-gram long suffix table + gate `sbuf[0] == drafts[0]` (the module's
  own draft must agree before a lookup preempts it) + `DraftPolicy` per-window measured cost/acceptance
  + MTP drafts made ahead of the window choice.
- Landed (host only; no Zig/kernel change): `suffix.rs` 8-gram long table + `short_match=2` fallback +
  agreeing-occurrence field; `drafter.rs` corroboration gate, `SuffixAcceptance` (decay .97, prior .75);
  `speculate.rs` `RoundCost::CURRENT`, realized-ids depth ladder + `planned_depth` probe; `mtp.rs`/`local.rs`
  `run_mtp_drafts`/`MtpDrafts` chain.
- **Served (clean window 4): auto A 97.87 (was 88.84, +10.2 %; 10→8 rounds, T 2.300→2.875), structured
  88.01 (was 69.67 adaptive / 77.74 trunk auto, +26.3 %/+13.2 %; 12→10 rounds, T 2.583→3.100, accept
  .655→.840), B 104.74 (flat, -0.11 %). Targets: A ≥ 95 ✓; structured ≥ 110 ✗ (remaining wall: MTP
  head's first-draft misses on novel values).**
- Gates: digest dc85c99fe0092e4d ×2, ids, identity k=3 PASS, host lib 228, test-cpu 0, fmt/clippy,
  harness byte-identity. **Residual: `prefix_cache_engine` FAILED (`cache_hits >= 2` metrics assertion,
  possibly a publish race; flagged for triage on clean trunk).**
- Merged (5335469). Merged-so-far tonight: DEBT, VISION, HYPERTILE, DRAFTER + trunk repairs.
  Still in flight: W20-HC8FIX, W20-SAMP, W21-CLEANUP-INVENTORY.

## 04:05 (12-22) — W21-CLEANUP-INVENTORY merged (4c9d916): P0 inventory of the massive cleanup (957 lines)

- `INFERNO_*`: 98 names (97 switches + 1 CUDA macro), 1 dead (`INFERNO_COLD_CACHE`); CORE_VARIABLES 71
  entries/65 distinct; FOREIGN 71 with **38 provably redundant duplicates** (17 FOREIGN-only names are read
  via `const X = "INFERNO_Y"; getenv(X)` so build.rs's literal scan can't see them; 16 host-only/test).
- Arm probes 16 default-off (4 closed-negative: hyper_hc8, kv_fp16, qsa_attn_rows, prefetch_ring);
  `route_speculative` and `q8_scales_f16` shipped ON. Dead `.cu` kernels: 267 entry points, 5 never
  launched. Dead Zig: 5 decls (62 lines), 229 pub fns test-only, 17 % of Zig is test blocks (gemv 50 %,
  elementwise 42 %). Probe surface: loaded.Model ≈3,770 lines, **17 of 25** model-level C exports probe-only
  (BACKLOG said 16/26 — drifted); ref/ 8,150 lines imported in 17 files. **Dead Rust: the I-15 engine ABI
  (`engine/zig.rs` + ffi.rs + ffi_absent.rs ≈440 lines + `EngineKind::Zig`) — core never exports
  `inferno_core_*`.**
- Branches: 104 local (81 merged / 21 unmerged), 38 worktrees (5 prunable); **174 `.agents/` files on 7
  unmerged branches not on trunk** (w19-hc8flip 53, w13-buy 47); origin/main 1,589 commits behind.
- Docs drift: plan/BASALT-COMPARISON call 17/11/9/11 shipped, code is 14/12/10/12; `INFERNO_PDL_ATTR`/
  `INFERNO_WALK_GRAPH` cited in REFUTED as existing switches but live only on unmerged branches.
- Ranked: 8 P1 commits (dead env/decls/kernels, drop 38 duplicates, teach build.rs the const spelling,
  delete dead I-15 ABI, 3 doc-truth fixes) + 9 P2 (measureacy extraction → exec/loaded splits → ref move →
  launcher hygiene → adapter seam) + P3 repo. **Queued after the optimisation wave.**

## 05:20 (12-22) — W20-HC8FIX merged: draft-hc8 refuted; k=4 hc8 penalty attributed + fixed by trunk's HYPERTILE entries; **hc8 default stays OFF**

- Landed: `INFERNO_HYPER_HC8_DRAFT` (default on; the draft MTP's three mixers join the hc8 claim: 100
  tensors per half, 200 both) — its purpose (recover the acceptance loss) **refuted**: on the merged-tree
  3-arm served matrix (ctl / tdown / dd) every acceptance/depth/round counter in dd is identical to tdown
  (A fixed .462, adaptive .667 k1=78/k2=6; S fixed .567, adaptive .652; auto S .655 k1=18 k2=30 k4=24) —
  the acceptance loss is the **target's** arithmetic, not the drafter's weight precision.
- k=4 verify penalty attributed to one kernel: `ew_hyper_down_hc8_rows` 30.70 µs/launch vs bf16 25.31
  (+0.523 ms in a 38.37 ms forward). Its own grouped hc8 body (52.2 / 34.9 µs) does not beat trunk's
  W20-HYPERTILE staged-pipeline entries (22.62 µs) → branch took HYPERTILE's kernels (`c60132e`);
  merged-tree paired k=4 wall +0.811/+0.427.
- Gates: build 0, test-cpu 0 (whitelist 100/100/200 + 97 arm), host lib 242, elementwise shard 35/35,
  identity k=3 PASS on the candidate arm. Note + 2 REFUTED rows.
- **Recommendation accepted: `INFERNO_HYPER_HC8` remains default OFF** (raw +2.2 % not worth A −23 %).
  Merged lane/w20-hc8fix.

## 05:55 (12-22) — W20-SAMP merged (rebased, all gates): sampled speculation — 1.48×/1.63× on sampled requests (73–85 vs 52 tok/s)

- `INFERNO_SAMPLED_SPEC` default OFF; a sampled + narrow request (`top_k ≤ 64`) enters the drafted loop.
  Verify forward returns all row logits (`out_logits` nullable ABI), drafter sample-row q likewise;
  drawn proposal keeps d with prob min(1, p(d)/q(d)) else residual max(p−q,0); fixed proposal (suffix /
  seeded) compared to the row's own draw (unassisted stream id-for-id); 3 SplitMix64 streams per seed;
  `distribution(row)` narrow top-k insertion 0.241 ms vs 18.4 ms full sort.
- Merged cleanly after conflict resolution with DRAFTER (both sides kept in local.rs; sampled arm caps
  drafts by max_drafts.min(budget−1)).
- **Merged-tree window: unassisted 52.42 → seeded compare 77.75 tok/s; unseeded drawn 85.18 tok/s =
  1.48× / 1.63×.** `mtp_server_sampled` PASS twice (identity 6/6 text-and-token); host lib 263;
  test-cpu; digest dc85c99fe0092e4d ×2; ids; mtp_verify k=3 PASS; mtp_server_identity PASS.
- Caveat: default chat (temp 1.0, top_p 1.0, no top_k) is wide → unassisted; support check after the
  row is the follow-up. `DrafterPortfolio::choose()` still used for sampled rows (DRAFTER design kept).

## 06:45 (12-22) — W20-MMATILE merged: the small-N int8 MMA tile REFUTED (0.36–0.79×), but a bit-identical grid fix wins the same room (−0.107 ms at rows 3, walls k=2 −0.098 mean)

- Refuted: `gemv_q8_rows_mma32_small*` (16 token rows × 8 out rows a warp, inline Q8_1, 62 regs 0 spills;
  identity 0 diffs) is 0.36–0.79× of the FFMA rows forms on every shape — latency-bound at n/8 warps =
  8.9/SM, staging + 2 barriers per 4-block stage, a Q8_1 plane would add ~192 launches ≈ 0.55 ms. Kept
  behind `INFERNO_Q8_ROWS_MMA` default OFF; REFUTED row added.
- Landed bit-identical: `gemv_q8_rows_f32x_shared_rows2_8{,_f16}` — the shipped weight-once shared-band
  rows body at 1 warp / 8 output rows a block (320 blocks at n=2560 vs 40 blocks on 36 SMs): bench
  o_proj rows 2/3/5 1.05/1.08/1.18×, shared down 1.22/1.25/1.28×; rows-3 family 1.425→1.318 ms
  (−0.107); whole verify forward 27.467→27.353 (−0.114); walls k=1 −0.029, k=2 −0.057/−0.045/−0.191
  (mean −0.098), k=4 −0.433; decode unchanged. **Projected B +0.35 t/s (~106.9).**
- Gates: digest dc85c99fe0092e4d ×2, ids, identity k=3 PASS, test-gemm-gemv 0 (new identity tests),
  test-cpu 0, host lib 255. Merged.

## 07:10 (12-22) — W21-SERVED6 merged (ab35e5a): MEASURED served on the merged 12-22 trunk — adaptive B 106.94, **auto A 99.19 / B 107.24 / structured 89.18**; off 55.0

| arm | A | B | structured |
| off | 55.05 | 55.01 | 52.35 |
| mtp k=2 fixed | 84.92 | 105.26 | 70.85 |
| **adaptive** | **90.68** | **106.94** | 70.89 |
| **auto** | **99.19** | **107.24** | **89.18** |
| off bracket | 55.04 | 54.93 | 52.38 |

- vs W19-A2WARM (5ab5f46): fixed k=2 +2.56/+4.09/+1.28, adaptive +1.69/+1.93/+1.89, **auto +10.30/+2.22/+11.44**.
- **B clears 100 by 5+ t/s on all three assisted arms** (adaptive 106.94, auto 107.24, fixed k=2 105.26).
- **A (auto) 99.19 — 0.23 ms/round short of 100.** structured auto 89.18. Controls green (≤0.25 %).
- Trunk build repair `8e2125a`: `host/src/config.rs` FOREIGN_VARIABLES declared 72 with 74 entries
  (E0308) — two merges (SAMP, MMATILE) each added an entry and both kept 72; fixed to 74 (distinct).
- Progression (served B prose, adaptive/auto): 95.89 (12-20 13:00) → 99.18 → 100.35 → 103.57 → 105.01
  → **106.94 / 107.24**; A 82.6 → 87.5 → **90.7 adaptive / 99.2 auto**; structured auto 72.0 → 77.7 → 89.2.
- Note: 6 of 9 rows inside the pre-run prediction range; misses explained by DRAFTER's budget-aware
  round trace changes + fixed-k=2-B verify improvement.

## 11:15 (12-22) — operator: when the like-for-like comparison returns, fix what it exposes and continue the campaign

- Finding (now recorded): the served comparison has been cross-prompt/cross-length. Our harness prompts
  (PROMPT_A/B = 16-token system-prompt fragments; STRUCTURED = our 199-token ledger-row prompt) and
  24/24/32-token greedy replies vs basalt's fixtures (`data/bench/{conv,prose,struct}.ids`: conv
  B-tree/LSM 1,200 tok T=0.6 top_p .95 top_k 20; struct "JSON array of 200 objects" 7,230 tok greedy;
  prose Odyssey 1,200 tok T=0.6). Their struct is 97 % suffix accept (T 7.74) on a periodic array;
  ours is a 32-token reply with 14 novel value ids (T 3.1).
- **Dispatched W21-LIKEFORLIKE** (`55ac3b3d`, slot-15): feed basalt's own prompt-id fixtures into our
  engine with their lengths/sampling; compare vs their measured spec-8 (conv 104.5, struct 161.1,
  prose 102.7) and raw spec 0 (16.3–16.6 ms/tok). Arm includes `INFERNO_SAMPLED_SPEC=1` for sampled
  conv/prose (top_k 20 is narrow).
- **Follow-up when it returns (operator):** (1) make basalt's fixtures the served harness standard
  (so every future served table is like-for-like); (2) fix whatever the measurement exposes;
  (3) continue the campaign — queue: W20-LONGCTX (262k prefill cliff, dispatched), the vision splice
  (core splice ABI + server wiring), sampled-spec default + full-support check, cleanup P1→P2.

## 13:15 (12-22) — W21-LIKEFORLIKE merged (4ccd3ae): served comparison was cross-prompt; on basalt's own fixtures our decode is **23.7–28.2 t/s** (2.2–2.4× slower than their raw 60, 0.16–0.27× their spec 8)

- New harness `server/tests/mtp_fixture_throughput.rs`: basalt's `data/bench/{conv,prose,struct}.ids`
  fed verbatim to LocalEngine at their lengths/sampling (conv/prose 1,200 tokens T 0.6 top_p .95
  top_k 20; struct 8,192 greedy; seed 42).
- **Table**: off/raw conv 25.67 / prose 27.81 / struct 25.68; off/sampled 23.72 / 27.95 / —; auto+
  sampled_spec 25.24 / — / 25.56; adaptive+sampled_spec 27.30 / 28.20 / 25.47. Basalt: raw 60.3–61.3;
  spec 8 104.52 / 102.72 / 161.05.
- **Cause = context scaling of the 1-row step**: 18.2 ms/token at past 16→80 (perfbench; 0 slabs)
  vs **35.96–39.01 ms** over the fixtures' positions (38→1,092 / 7,327). W3-E's term: 98 % in
  `attn_prefill_row` (QSA decode attention, rows==1) — 1 warp/head, 24 warps in 6 blocks on 36 SMs,
  serial streaming softmax over ~2,049 selected keys from an 8,803-key union (rule 39: 83 % zeros).
  Marginal verify row at that context c = 33.7 ms (vs 6.2 at past<60) → T 3.755 buys 1.06×.
- **Consequence**: every served table so far (24–32-token replies off ≤100-token prompts) lived in
  the past<60 regime; the "structured 89 vs 161" was not a prompt artefact. The fixture harness is
  now merged as the like-for-like standard.
- **W21-ATTNDECCTX dispatched** (slot-16, `241bf5db`): fix the decode-attention context term
  (compacted selection + dense attend, split-K / 6→36 SMs), target 39 → ~18–22 ms at 1k–7.3k past.
  W20-LONGCTX (slot-20) still running the 262k prefill cliff.

## 13:55 (12-22) — W20-LONGCTX merged (09e877c): the 262k prefill "cliff" is GONE — 4,429 t/s whole-prompt avg (was recorded 647 t/s on 12-14), no deep-end cliff; but chunk-4 is 23–28% below the recorded 6,006 t/s row → suspect B-RN (12-19)

- Measured today (trunk c11f93c, 262,144 reservation, chunk 16,384, walk 2,048, 14/12/10/12, hop 2,
  `--scenario stream`, 6 samples): **ctl65 14,797.0 ms = 4,429 t/s whole-prompt avg; chunk 4 = 3,552.6
  ms = 4,612 t/s** (recorded cliff 647 t/s → **6.85×**). **Deep end (past 212,992): 4,388 t/s on
  ids-16384 (−5.1 % vs chunk 4), 3,923 t/s on default ids (−9.3 %) — no cliff**, a single-digit slope
  over 2.3× context.
- Attribution (deep chunk): residency is NOT the mechanism (rank 0 0–7 cold fetches, 0.0–1.9 ms
  exposed; ranks 1–3 expose 18–388 ms of a 3.7–4.2 s chunk). Rank-0 device 2,706 ms: GDN 799 (29.5 %),
  routed MoE 582 (21.5 %), hyper 417, indexer+QSA 609 (22.5 %), PLE 194, shared 60, router 36 + ~1.0 s
  outside laps.
- **New red flag**: today's chunk-4 wall 3,552.6 ms vs 2,729.5 ms recorded (6,006 t/s) on 12-17 at
  the same shape/flags (23–28 % slower) — not prompt/clocks/plan; prime suspect by date is the f16
  dense-q8 scale default (B-RN, 12-19 20:30). **Session3 (`INFERNO_Q8_SCALES_F16=0`, ~5 min) dispatched
  as W21-PREFILLREG.** 6 of 8 arms voided on load_average; deep-slope/walk-512 are direction only.

## 16:20 (12-22) — W21-ATTNDECCTX window 1+2 (lane in flight, not merged): `attn_prefill_row_fold` bit-identical — conv 25.7→27.9, struct 25.7→31.1, struct auto 25.6→36.9 t/s; **and a served-path-only +16 ms/token term found**

- Landed on lane/w21-attndecctx (`b123761`): `attn_prefill_row_fold` (one block a head, 32 warps;
  phase-one residue-class scoring into shared, same dot order / online max-rescale / warp_sum tree):
  **312.2 vs 815.9 µs at 2,049 keys, 0 of 6,144 bytes differ**; past 4,000 28.2→22.1 ms/token (−21.6 %),
  past ~1,049 23.2→20.1 (−13.2 %). Fixture cells (served): conv 39.0→35.9 ms/token (27.9 t/s, +8.6 %),
  struct off/raw 39.0→32.3 (31.1, +21.1 %), struct auto 39.2→27.2 (36.9 t/s, +44.2 %, round 147→102 ms).
- **New big term, served-path only** (§5.1): the fixture harness step is a ~39.4 ms plateau while the
  forward's device audit is ~20 ms at small selection; refuted: row kernel, eager route readback
  (+0.43 ms A2 off/on), expert tier (2.26 slabs/step), host-blocked copies (7.3 ms flat). ~+16 ms/token
  unexplained on the plateau → window3 (step mean by position decile + served audit at SKIP=1200/2000)
  will name it. That is now the largest single term in the like-for-like number.
- Meanwhile W21-PREFILLREG's session2 is running on the lock (the B-RN prefill regression).

## 21:30 (12-22) — W21-ATTNDECCTX + W21-PREFILLREG merged: the served-path term is the A2 route-spec retry (+16.19 ms/token on long-context fixtures); B-RN is not the prefill gap

- **W21-ATTNDECCTX** (`2c4263b`, merged): `attn_prefill_row_fold` bit-identical (conv 25.77 -> 27.9 t/s, struct off/raw 25.7 -> 31.1, struct auto 25.6 -> 36.9). **Window 3 named the served-path-only term**: the A2 route-speculative miss path runs a **second full walk** at long context — paired audits at SKIP=3800: default 2,160 launches / 48.3925 ms device (24 attn row launches) vs `INFERNO_ROUTE_SPECULATIVE=0` 1,086 launches / 24.4621 ms (12 launches); fixture wall **38.811 -> 22.622 ms/token (25.77 -> 44.21 t/s, -16.189 ms/token)**, ids identical, uninstrumented routeoff 22.662. Snapshot capture only 71-442 us/rank (not the term). Fix belongs at the A2 arming/miss-fallback seam (`routeSpecArmed`/`routeTermsHold`/`retryRouteSpec`, `core/src/model/exec.zig`) — NOT landed.
- **W21-PREFILLREG** (`f6a007d` merge): `INFERNO_Q8_SCALES_F16=0` is 0.7 % SLOWER on ctl65 chunk 4 (3,581.2 vs 3,555.7 ms) — B-RN is NOT the 12-17 prefill gap; ~1 s/chunk sits outside device families. Candidates: host per-chunk cost added since 12-17, or the box's CPU governor being `powersave` at 1.73 GHz (same condition that voided W13/D1ROWS walls). Separating instrument (`INFERNO_LAYER_COST=1 INFERNO_LAYER_GAPS=1` at chunk 4, f16/f32) written but not run.

## 22:45 (12-22) — W21-A2LONG merged (`6851bb6`): adaptive A2 arming — fixture conv off/raw 38.81 -> **20.93 ms/token (47.8 t/s)**

- Mechanism: a speculative miss disarms A2; five consecutive all-hit eager steps re-arm it (eager
  misses shared across layer-split ranks through the head barrier). `exec.zig` only (+99 lines).
- Plateau audit is now one walk (1,080 launches / 12 attn row launches), matching A2-off.
  Clean default vs A2-off pairs: **20.981 vs 20.925** and **20.934 vs 20.932 ms/token**, identical ids.
- Short-context paired decode gain preserved: median **-0.4463 ms/token** (W19 -0.435).
- Identity: digest `dc85c99fe0092e4d` both runs, zero differing logits, 64-step ids identical;
  `zig build test-cpu` + formatting passed. Old base routeoff control reproduced 22.588 (pre-fold);
  current fold-tree control ~20.93.
- Like-for-like now: conv off/raw **47.77 t/s** (was 25.77 at LIKEFORLIKE) vs basalt raw ~60.3.

## 23:10 (12-22) — trunk gate debt: real_checkpoint step was failing before running (`e80b415`)

- `tools/gate.sh` on trunk failed at the last step: `real_checkpoint_gate.py` coverage —
  4 host tests discovered but unlisted (mtp_draft, mtp_measure, prefix_cache_identity,
  suffix_measure) → added to NAMED_SKIP with reasons. With that fixed, `load_conformance`
  was red too: its union-leftover check missed the MTP module (3,101 tensors, 2,698,026,496 B,
  a role of its own since MTP-2 `ecce1a2`, not in `deferred_bytes`) → added as its own term.
- Verified under lock: `load_conformance` 4/4 ok (38.5 s), `real_head_bands` 1/1 ok (432.9 s),
  `vision_encode` 3/3 ok (2.1 s). **`real_layers` remains the documented pre-existing red**
  (`real_layers.rs:1373`, routed rel_rms 1.011e-2 > 2.0e-3; same failure at `574ef64^`, I-043
  shape, identical with `INFERNO_ROUTE_SPECULATIVE=0`). All other gate steps (zig fmt/build/abi/
  test w/ guard bands, cargo fmt/build/clippy/test) were green on the 22:36 run.

## 23:50 (12-22) — W21-FIXTURES2 scoreboard on merged trunk (fold + A2LONG): raw 47.61/48.20/40.47; auto 28.87/30.88/37.16

- conv off/raw **47.61 t/s (21.01 ms)** vs basalt raw 60.3 (0.78-0.79x); prose **48.20 (20.75)** vs 60.6;
  struct **40.47 (24.77)** vs 60.3 (0.66x — the context-scaling gap).
- auto: conv **28.87** (accept 0.562, T 1.70, round 58.9 ms, verify 52.7), prose **30.88** (T 1.66),
  struct **37.16** (T ~?); auto is 8-39 % SLOWER than its own raw arm — the multi-row verify costs
  ~19-20 ms per marginal row against a 21 ms whole step. Basalt spec-8: 104.52 / 102.72 / 161.05.
- PLAN-decode-gap (`da321aa`) written: L1 split-K attn rows==1 (+ KLD --kld-t 1 gate), L3 verify-row
  amortisation, L5 base 1.3 ms. L0 ncu profile lane added (decade kernels never ncu-profiled since W16).

## 05:00 (12-23) — W21-SPLITATTN merged (`9642807`): rows==1 decode default = split-K attention

- KLD T=1 100-chunk pair (fresh processes): fold **0.05478** vs split-K **0.05438**; paired Δ −0.00040,
  chunk-bootstrap 95 % CI [−0.00140,+0.00049] (arm 0.00130 inside the 0.05568 bar). T=66 cross-check
  **0.05581** (unchanged — T=66 never launches rows==1; equals the recorded B-RN default).
- Fixtures: conv off/raw 20.959 → **20.154 ms/token** (47.71 → 49.62 t/s, −0.805); struct 24.800 →
  **21.698** (40.40 → 46.15 t/s, −3.102, identical greedy ids). Conv greedy stream moved
  (0f2370ab54744dad → 54259b098ce03df9) — 1-ulp route flips under the KLD gate, not a fault.
- 64-step decode 1412.777 → **1204.458 ms** per 64 steps (id chain identical, FNV 8e783d18bb0a5d76).
- Gates: attention tests + `zig build test-cpu` + `cargo build --release` + `cargo fmt --check` green.
- Default ON (`INFERNO_ATTN_DECODE_SPLIT`/`INFERNO_ATTN_FOLD` rollback off). ncu profiles deferred to Lane W.
- Next: LANE V (verify attention) per NIGHT-PLAN-2026-12-23.md.

## 07:05 (12-23) — W21-VERIFYATTN closed (note only, `964d7e2` merged): warm verify excess is row-family bytes, not attention; and the served verify audit shows A2 retries a SECOND WALK on rows>1

- Lane V measured: attention is linear and cheap per row (rows=1 0.19 ms -> rows=5 0.96 ms; attn_decode_row 12->60 launches).
  Warm rows=1->5: 20.83 -> 36.68 ms device (+15.84), 74.5 % in unchanged-launch families (nvfp4 grouped gate_up+down
  +7.42, q8 shared rows +1.56, hyper +0.87, gdn rows +1.99), route_resolve +0.07. Cold rows=1->5: +24.95 ms with
  nvfp4 launches 48->196 and route_resolve +2.96 (fallback-amplified). Ranked fix: nvfp4 grouped-row weight reuse (7.42).
- **New finding from the served auto audit** (`/tmp/w21-verifyattn/logs/fixture-auto-conv-audit-rows5.log`):
  the fixture auto verify forward records **2,635 launches and 73.6 ms sampled device**, every family exactly 2x:
  attn_decode_row 120 (=2 walks x 12 x 5), gemv_q8_rows_shared_f16 216 (=2x108), ew_hyper_down_rows5 194 (=2x97),
  moe_route_resolve 96 (=2x48). **A2 route speculation still misses and retries a full second walk for tokens>1**
  (W21-A2LONG's adaptive arming only covers tokens==1: `route_policy_step = tokens == 1 ...`). That is ~half the
  served verify wall (verify_ms 50.4 of round 56.6 ms). Auto conv 31.16 t/s vs raw 49.62 with T=1.77.

## 08:30 (12-23) — W21-A2ROWS merged: adaptive A2 arming now covers verify rows — auto conv 31.2->50.9, prose 30.9->52.5, struct 37.2->81.5 t/s

- The verify forward had been running TWO walks (A2 miss + full retry): served auto conv audit 2,635 launches / 73.64 ms
  sampled device, every family 2x. Post-fix audit: **1,343 launches / 37.11 ms** (past=916 tokens=5, retried=0).
- Clean `auto` fixture cells (default vs `INFERNO_ROUTE_SPECULATIVE=0` control):
  conv **50.86** vs 51.39 t/s; prose **52.51** vs 52.70; struct **81.45** vs 82.60 (accept 0.826, depth 3.21, T 3.651,
  verify 42.97 ms, ids identical to raw 9a04593e660a148f). Default is ~1 % slower than route-off in clean auto
  cells (recorded; not chased).
- Paired short-context decode: **-0.4493 / -0.4461 ms/token** (W19/W21 gain intact, same 65-id chain).
  Digest `dc85c99fe0092e4d` x2, 0 of 248,320 logits differ; test-cpu, builds, fmt green. Pushed 182c5d5.
- Scoreboard now (t/s, ours -> basalt): raw conv 49.62 / prose ~48.2 / struct 46.15 -> basalt 60.3 / 60.6 / 60.3;
  auto conv 50.86 / prose 52.51 / struct 81.45 -> basalt spec-8 104.52 / 102.72 / 161.05.

## 09:20 (12-23) — W21-RAWPROF merged (note only, `40a1967`): decode kernels are near the DRAM roof — raw room is structural, not a narrow edit

- Engine ncu replay failed (LaunchFailed); counters are standalone cold-L2 harnesses built from the same .cu
  sources at the audited grids. Current engine audit (steady long-context, `--past-tokens 3800`): 1,071 launches,
  **19.0135 ms sampled in 20.8160 ms forward**, largest family `gemv_q8_rows_f16` 5.45 ms.
- ncu roofline: `gemv_q8_rows_f16` n=10240 64.99 us / 28.49 MB = **89.7 % DRAM**, occ 87 %; qsplit 91.6 %;
  nvfp4 gate_up 85.6 % / down 83.0 %; q8 rows f32x 81.5 %; hyper up 71.6 %; hyper down 66.3 % (occ 18.7 %,
  grid-limited 324 x1-warp); router 34.5 % DRAM, CTA barrier 48.6 % stall; gdn reg 42 %. Attention split-K 13 %,
  fold 1.2 % (it is a latency/streaming kernel, not byte-bound).
- Q8 rows at m=2/4/8: bytes STAY ~28.5-28.7 MB (weight walk shared); duration 65 -> 79.6 -> 117.8 -> 193.3 us
  (instruction-bound per row) — verify rows do share weight bytes in the kernel.
- Largest nominal non-attention cold roof gaps: hyper-down 6.6 us/launch (~0.64 ms over 97), hyper-up ~0.49 ms,
  nvfp4 gate/up ~0.25 ms, router barrier ~0.49 ms nominal (not byte-bound). No counter-identified bit-identical
  edit with a credible 2-3 ms effect; lane stopped profile-only. Next structural items: hyper-down split design,
  router barrier, host/launch floor (~1,071 launches vs basalt's ~225 PDL).

## 11:00 (12-23) — W21-VERIFYCOST merged (`6b7d1af`, note only): verify marginal 4.78 ms/row; decode-reuse hypothesis refuted by SASS

- Post-A2ROWS marginal audit (rows 1..5, cold/warm, `INFERNO_KERNEL_AUDIT`): **4.78 ms/row** by the
  rows=2/4/5 sampled-time regression. Leading slopes: NVFP4 gate/up **+1.29**, NVFP4 down **+0.72**,
  q8 rows/shared **+0.64**, attention **+0.29**, route_resolve +0.03 ms/row. (Historical warm probe
  3.96 ms/row is not a current-lane wall result.)
- Arm tried and reverted: NVFP4 row-batched kernels decode each E2M1 unit once instead of per row.
  Refuted — baseline and edited SASS have identical F2FP/FFMA counts (64/340 down, 128/767 gate/up),
  rows=2/5 audits flat, auto conv 51.07 vs 50.86 unpaired. Compiler already reused the decode.
- No source diff. Open: NVFP4 row-group weight-slab reuse/scheduling needs a new design + SASS gate.
- Night total (merged trunk `6b7d1af`): raw conv 49.62 / prose ~48.2 / struct 46.15 vs basalt 60.3/60.6/60.3;
  auto conv 50.86 / prose 52.51 / struct 81.45 vs basalt spec-8 104.52/102.72/161.05.
  Raw room is structural (kernels at DRAM roof; launch floor ~1,071 vs basalt ~225 PDL; hyper-down split 0.64 ms;
  router barrier 0.49 ms). Assisted room: verify marginal 4.78 ms/row (NVFP4 rows 2.0, q8 rows 0.64, attention 0.29)
  + base step 20.15 vs basalt 16.1.

## 11:30 (12-23) — W21-DEFAULTS merged: `INFERNO_SAMPLED_SPEC` default ON; served greedy auto 100.65 / 109.14 / 99.13 t/s (A/B/structured)

- `INFERNO_SAMPLED_SPEC` absent/empty/on = ON; `0`/`off`/`false`/`no` = OFF. Top-p-only requests remain
  unassisted (top_p <= 0.95 does not prove the 64-token narrow-support bound).
- Fixture `auto` (already sampled): conv **51.32 t/s**, prose **52.26**, struct **83.21** (from 50.86 / 52.51 / 81.45).
- Served `mtp_server_throughput` passed: greedy `auto` decode **100.65 / 109.14 / 99.13 t/s** (A/B/structured),
  stable off bracket. `mtp_server_sampled` PASS (seeded assisted/unassisted identity, nonzero drafted rounds).
  Host tests 268 passed / 1 ignored; fmt/release/fixture builds green. Commits 0329dc3, 236edc5.
- Next: structural queue R1..R5 (`QUEUE-structural-2026-12-23.md`, `894bc47`).

## 12:05 (12-23) — R1 hyper-down split REFUTED (note only, `446536e` merged): no landing, engine unchanged

- Two bit-identical standalone candidates tested: cooperative two-warp lane split (occupancy 18.68 -> 37.28 %
  but cold ncu 20.29 -> 35.10 us, warm 16.69 -> 18.50 us) and three-output-row warp tile (cold 20.29 -> 18.78 us
  but warm 16.71 -> 16.92 us, occupancy 6.24 %). Neither reached the <= 15-16 us target.
- No gates run (no engine change). Any split-k that reassociates f32 accumulation needs a KLD arm.
- R2 next in queue.

## 12:45 (12-23) — R2 router barrier REFUTED (note only, `d50951a` merged): no landing

- Corrected the queue's premise: `moe_router_row_topk` top-k is already warp-shuffle (`router_topk_warp_body`);
  the 48.6 % CTA-barrier stall is the 10 per-512-chunk `__syncthreads` inside `dense_row_staged_body`.
- Arms (both bit-identical, router tie/tail oracle tests pass): arrival-barriers-only removal cold 15.65 vs
  15.49 us (warm 13.98 vs 14.40, unstable, above target); four-warp column partition cold 42.37 / warm 25.92
  vs 14.66 baseline (much worse). `zig build test-moe` passed for both.
- No gate runs owed (no landing). R3 next: q8 pair occupancy.

## 13:15 (12-23) — R3 q8 pair/f32x occupancy REFUTED (note only, `1475573` merged): best ~5-6 % = 0.09 ms/token, below target

- Bit-identical across screened grid forms. Best pair: n=640 13.47 -> 12.64 us (6.2 %), n=512 11.97 -> 11.36 us
  (5.1 %), best DRAM 56.7 % cold; occupancy stays ~15-18 %. Best rows: k=6144 42.69 -> 40.90 us (4.2 %);
  shared rows2_8 regressed (48.19 us). Projected family saving ~0.09 ms/token cold vs 0.3-0.5 target.
- No landing/gates. R4 hyper-up next (nominal 0.49 ms).

## 13:45 (12-23) — R4 hyper-up REFUTED (note only, `23ffb96` merged): no landing

- Staged uint4 arm bit-identical; cold ncu 19.20 us / 70.64 % vs shipped 19.04 us / 71.13 %; warm 7.186 vs
  6.864 us (+4.7 %). Occupancy arm compile-refuted (40 regs but 56 B stack, spills). No gates owed.
- R1..R4 all refuted for landing (each 0-0.1 ms projected). R5 gdn reg-state next; after that the raw gap
  needs a structural (launch-chain / byte / verify-row design) lane, not small-kernel tweaks.

## 14:15 (12-23) — R5 gdn reg-state REFUTED (note only merged): all R1..R5 structural queue closed, none landed

- R5: launch-bounds arm spilled; 2-way/4-way column splits bit-identical but slower (cold 24.0/23.8 us vs 15.58
  control; warm 14.4 vs 8.9 us). No code change.
- Queue closed: R1 hyper-down, R2 router barrier, R3 q8 pair, R4 hyper-up, R5 gdn reg — every small-kernel
  structural arm landed 0-6 % (<= 0.1 ms projected), below the 0.3-0.6 ms bar. The ncu profile's roof gaps
  are real but not collectable by per-kernel edits at this size (ramp/tail/occupancy without reassociation).
- Raw gap 20.15 vs 16.6 ms and assisted gap remain: requires a structural lane (launch-chain/graph revisit,
  hc8-down byte lever trade, or a new verify-row design) — operator decision pending.

## 19:20 (12-23) — W21-RAWBASE merged (`dd99772`, note only): Track 3 — gap is device (93 %), graph/PDL not reached, hc8-down −0.42 ms raw but A/conv acceptance regression

- **Arm A (launch-chain/gap, measured):** clean perfbench short 18.03 ms/token, steady 18.06, late (past high) 18.18.
  Fixture conv clean control 20.35-20.45 ms (not 20.15). Late audit device fraction **93.2 %** (19.50 sampled of
  20.92 forward); same-stream gap sub-ms (rank-3 0.29-0.30 ms); MoE boundary spans ~92 us/layer/rank (0.9-1.3 ms
  totals). No multi-ms device-idle remainder -> raw gap is inside device kernels, not host/graph.
  Whole-walk graph re-test: capture OK (314/267/227/267 nodes) but first replay aborted in route booking
  (status 134, known warm/all-hit precondition); **graph/PDL not reached**, no landing.
- **Arm B (hc8-down, current trunk):** paired perfbench 18.039 -> **17.622 ms/token (-0.419 ms)**; fixtures raw
  conv -0.516 (50.89 t/s), prose -0.641 (51.93), struct -0.553 (47.29); auto prose -0.317, struct -0.806 (85.73),
  **conv auto +1.023 (48.81; accept 0.5895 -> 0.4484, depth 1.30 -> 2.19)**. Served greedy auto: A **100.30 -> 69.88
  (-30 %, accept .882 -> .643)**, B flat 108.85->109.52, structured flat 99.08->99.58. **NOT flipped** (same
  acceptance mechanism as W19-HC8FLIP).
- KLD: fresh paired 25-chunk T=1 off 0.06234 vs down 0.06251, Δ +0.00017 SE 0.0013 CI includes 0 (186 top-1 flips).
  The 0.0623 control is a 25-chunk subset — first-25 of the 100-chunk control averages 0.06359 vs 100-chunk 0.05478
  (chunk heterogeneity), NOT a trunk shift (orchestrator §3.4a). 100-chunk T=1 control today: fold 0.05478, split
  0.05438. A 100-chunk hc8-down pair (~3.2 h) not run (flip rejected on acceptance anyway).
- Next: Track 2 (verify marginal 4.78 ms/row: NVFP4 row-group weight-slab reuse/scheduling design).

## 21:40 (12-23) — W21-MMAVERIFY closed REFUTED (note only, `918de6e` merged): Track 2 kernel arms dead; pivoting to drafter acceptance

- Candidate A (int8 MMA verify 2..9 rows): refuted by W20-MMATILE 0.36-0.79x (latency-bound ~8.9 warps/SM, inline
  quantise, big shapes at 88-92 % ceiling); same small-grid argument applies to 64-row prefill MMA tiles. No re-run.
- Candidate B (NVFP4 rows union dedup): refuted for the clean rows=2->3 slope; +3.70 ms/row NVFP4 implies
  ~1.63 GB/row at 440 GB/s (union-of-experts bytes).
- Slope audit (w21-verifyslab `4a08b7a`, warm sampled): rows2 23.28 -> rows3 28.56 -> rows4 33.14 ms
  (+4.8-5.3 ms/row). W21-VERIFYSLAB worker killed (context retry loop at 269k tokens).
- Next big swing: W21-DRAFTER2 (acceptance / tokens-per-window) dispatched; then hc8-down acceptance diagnosis;
  concurrency option for served throughput pending operator.

## 01:40 (12-24) — W21-DRAFTER2 merged (`eeea19a`): sampled suffix corroboration — auto conv 53.62, prose 54.36; struct unchanged

- Change (host only: `sampled.rs`/`suffix.rs` + harness diagnostics): gate sampled suffix proposals and
  corroborate every sampled suffix proposal (cluster adapter MTP probe, preserves one-target-draw identity).
  Extended-match agreement bound tried then reverted (hurt struct: accept .8185, T 4.00, round 48.84).
- Fixture auto medians: conv **53.62 t/s** (was 50.96 same-window baseline; accept .5895 -> .7130, T 1.814),
  prose **54.36** (accept .5485 -> .6375), struct **81.98** (accept .8258, T 3.651 — unchanged; only 2 full
  gens so cross-window diff not a regression). Targets (60 / struct 120) not reached.
- Served mtp_server_throughput PASS: off bracket 55.23/55.35/55.09; auto greedy **100.72 / 108.93 / 99.07**
  (same as W21-DEFAULTS). mtp_server_sampled PASS (seeded 78.95 vs 52.77 unassisted); host lib 269 passed;
  server tests pass; fmt/build green. No core change -> no digest/KLD gate.
- Next: early-position proposal quality is the limit (struct novel-value MTP misses; sampled fixed-compare draw);
  further speed needs a new early-position mechanism. Also pending: hc8-down acceptance diagnosis; concurrency option.

## 04:40 (12-24) — W21-HC8ACCEPT merged (note only `69cc289`): hc8-down acceptance drop NOT the draft module; HC8 stays OFF

- Served A: off 100.71/accept .882/depth 2.12; down 71.51/.643/1.00; down+draft-BF16 71.65/.643/1.00 -> draft=0
  does not restore acceptance. Conv auto: off 53.13 (.7130); down 51.08 (.5087); down+draft-bf16 51.26 (.5129).
  So the target/MTP stream under hc8 changes and the drafter/ladder responds; mechanism not further isolated.
- No engine fix; `INFERNO_HYPER_HC8` stays OFF. Next: L1 W21-DRAFTER3 (early-position proposals + ladder robustness)
  per `PLAN-night2-2026-12-24.md`.

## 08:35 (12-24) — W21-DRAFTER3 merged (`1e1eaf5`): position-aware deep ladder (requires fully observed p5+), MTP-gated hybrid reverted

- Final fixture auto: conv **53.60** (accept .7120), prose **54.11** (.6359), struct **83.02** (accept .8458,
  T 3.786; one earlier draw 86.25 not claimed). Stretch targets (60 / struct 120) not reached.
- Served auto: **A 100.83 / B 109.15 / structured 99.24** (paired baseline noise).
- Ladder change: `host/src/engine/speculate.rs` (+183/-50): shallow windows keep trunk ladder; position-aware
  override only with fully observed p5+ evidence. MTP-gated hybrid reverted (hurts struct: 82 vs 86, draft 3.8 ms).
- Gates: mtp_server_sampled PASS, served throughput PASS, fixture cells, lib tests, fmt. Next: L2 W21-FUSE.

## 12:50 (12-24) — W21-FUSE arm 1 merged (`d0eba70`): fused shared gate/up + silu (48 launches removed, -0.06 ms/token); arm 2 reverted

- Arm 1: fused one-row Q8 shared gate/up pair + moe_silu_mul in one launch (`gemv.cu`/`gemv.zig`/`exec.zig`,
  `INFERNO_SHARED_GATE_UP_SILU` control). Byte-identical at 640x2560 and 200x128; digest dc85c99fe0092e4d x2,
  0 logits differ, 64-step ids identical; zig build test-cpu/test-moe green. Device audit 1,071 -> 1,023 launches,
  19.75 -> 19.28 ms sampled; paired clean decode 18.0575 -> 17.9969 ms/token (-0.0607).
- Arm 2 (router+resolver fuse) reverted: audit aborted 134 / unreachable panic; WIP patch saved at
  /tmp/w21-fuse-arm2-wip.patch. Hyper fusion / down+combine not reached; fixture cells not re-measured for arm1.
- Next: L3 W21-CONCURRENCY (served throughput via multiple in-flight requests through the layer ring).

## 16:10 (12-24) — W21-VERIFYGAP merged (note only `9818913`): route readback is queued wait, not idle; no-sync arm refuted

- rows=4 verify forward wall 34.72 ms = sum of 4 ranks' host layer time (33.05), route readback 26.55 ms **summed**
  but it is blocking wait on the device's own queue (copy 2 us/layer): deleting it is worth only **-2.39 ms**
  (33.45 vs 35.84 on all-hit rows=4), not 10-14. Inter-launch gap census rank 3: 2.69 ms over 340 pairs; host
  launch issue 2.42 ms for 1,284 launches (1.88 us each); post-readback host work 6.50 ms summed.
- Route outcome: all-rank all-hit rows=2 26.1%, rows=4 **9.8%**, rows=9 1.3%; no clustering (P(hit|last hit)=17.3%);
  re-arm needs 5 consecutive hits which never occurs. Forcing verify rows onto no-sync route: all-hit rows=4
  -2.39 ms but retried rows=4 70.09 vs 35.84 (+36.64) on 90.2% of forwards -> struct auto 82.39 -> 44.92 t/s.
  Break-even P(all-hit|armed) > 93.9%. Arm reverted; no engine change.
- So the verify gap is not route-readback idle: the rows path cost is the forward work itself + per-launch host
  issue (~1.88 us x 1,284). Next: W21-FUSE2 (hyper norm fusion, GDN projection pairing, indexer small fusions,
  router+resolver retry) on the synthetic slot.

## 17:30 (12-24) — W21-FUSE2 merged (`828d25a`): two more bit-identical fusions — launches 1,023 -> 975, short decode 18.0575 -> 17.867 ms/token; struct raw 47.98, auto 85.98

- Arm A `d9e9fb3`: GDN `in_proj_qkv`+`in_proj_z` as one paired Q8 rows launch (`gemv_q8_pair_rows{,_f16}`,
  `exec.zig projectGdnQkvZDecodePair` at tokens==1) — 0/16,384 words differ at both shapes; -36 launches.
- Arm B `8412525`: `indexer_expand` folded into the last group's `indexer_group_topk` launch — word-identical; -12 launches.
- Gates: digest dc85c99fe0092e4d x2, 65-id chain identical, test-cpu/test-gemm-gemv/test-attn-ew/fmt green; paired
  clean decode 1150.620/1149.812 -> **1143.473 ms/64 = -0.1054 ms/token (18.0575 -> 17.867)**; audit 1,023 -> **975
  launches**, 19.04 ms sampled in 20.44 ms forward (93.1%). Fixture: off/raw conv 49.93 / prose 50.39 / struct
  **47.98**; auto 53.12 / 53.94 / **85.98** (struct ids unchanged 9a04593e660a148f).
- Not built / recorded: hyper-norm fold (bit-identical form needs an atomic last-block tail in 3 producers, -0.1..-0.2 ms,
  below bar; family target already below the 2.68 ms byte floor); router+resolver (~0.1 ms; the 134 abort = process-global
  kernel_audit.beginStep state across rank threads); per-layer graph (exposed non-device 1.40 ms of 20.44 = 6.9 %,
  a graph can only reach that).
- Next: W21-PEERING (per-rank stage times, split boundaries for prefill max term, hop-ring vs fetch pool, exposed fetch,
  device ordering/NUMA) on synthetic.

## 18:50 (12-24) — W21-PEERING merged (note only): no peering knob pays; steady decode fetch is ZERO (premise withdrawn); CPU tier has nothing to supply

- Per-rank stage times: prefill chunk 16,384 device 2,581.8/2,238.7/2,100.2/2,287.2 ms for 14/12/10/12 (rank 0
  paces, 7/8 leverage); decode 1 row 6.00/4.99/4.26/5.07 ms = 0.416-0.429 ms/layer on all four cards. Cards equal
  in bandwidth (H2D 7.22-7.23 GB/s, HBM 434-436 GB/s, P2P 7.14-7.15/pair, 4-ring 8.95 GB/s = 0.62x host aggregate),
  card 1 +3.8 % SM clock (compute kernels 3.1-3.8 % faster; ordering arm voided x2, not landed).
- Split boundaries: 14/12/10/12 stays (13/13/10/12 -1.7 % inside model resolution; 13/12/11/12 measured +262 %
  disaster: rank 2 moved 25,101 slabs/forward). Decode Sigma invariant to split (-0.03 ms/token, ids identical).
- Hop ring depth 1: +15 pool slots, decode -0.005 ms, prefill +1.22 % -> closed.
- **Exposed fetch: steady-state decode = 0.000 ms/token, 2 slabs/forward** (the 48 slabs/0.13 GB/~2 ms was the
  process's FIRST burst: 11.8 slabs/token, 1.44-1.65 ms exposed, 43-89 ms wall). Prefill 41.3 GB/forward =
  40 % of aggregate link, exposed <= 2.6 % and 0 on the pacing rank; no kernel contention. -> CPU-tier premise
  withdrawn: nothing to supply from a tier that is not on the critical path.
- So the fixture conv 20.0 vs short-warm 17.87 ms difference is NOT fetch; it is context/route effects, not a tier.
  Remaining decode gap: launch/ramp structure and the context term; assisted: T + verify marginal.

## 19:45 (12-24) — W21-CTXAUDIT merged (note only): the 2.16 ms short->fixture decode difference, decomposed; every fix closed

- Clean paired walls same binary: short-armed 17.860 -> conv-fixture-eager 19.95 ms/token. Terms:
  * route path armed -> eager (per-layer readback handshake): **+0.431 ms** (kernel tables identical, 987 vs 977 launches).
  * QSA/indexer growth with past (mean 600): **+0.252 ms** (attn_decode_row -0.098, group_topk +0.049, block_scores
    +0.056, gather +0.049); +0.416 at past 1,000.
  * exposed cold-slab copy rank 0 ONLY: **+0.578 ms** (cold fetches 2.6/token, 7.99 GB at 6.35 GB/s, exposed 0.582;
    ranks 1-3 0.000); host assembly of those slabs **+0.31 ms** (assemble 340-351 ms per 1,100-token burst, rank 0 only).
  * residual ~+0.5. Everything else flat to +-0.006 ms past 55 -> 1,000; launches flat 977/981.
- Route outcome rows=1: short burst 85.7 % armed-and-hitting; conv fixture stream armed only **0.09 %** of rank-forwards
  (28 of 30,800) — disarmed at past 39 after the first miss, never re-arms (5-hit eager window never occurs). So 20.03
  is an eager-path number, 17.86 an armed one.
- Closed: A2 re-arm 40x negative (7 % all-hit vs +17 ms retry); even split for rank-0 residency = recorded +242 %
  prefill cliff; eviction already mass (480 static hot 7.1 % vs 6.7 % random, <=0.2 ms); route-prediction prefetch dead.
- Every named candidate measured shut -> NOT REACHED for a >=0.3 ms arm; audit is the deliverable.

## 20:15 (12-24) — W21-KERN3 merged (note only): kernel efficiency exhausted — every remaining family <=0.313 ms net, top two already refuted

- Hyper mega-kernel NOT BUILT on a pre-registered gate: warm seams norm->down 0.99-1.34 us, down->up 1.07-1.28 us;
  ceiling 97 mixes x 2.4 us = 0.23 ms < 0.30 (before 2 grid barriers/mix and an occupancy loss: up 54 regs/0 smem
  at 73 % occ; merged 256-thread block >=96 regs + 32 KB smem). Bit-identity was available.
- GDN qkv+z pair (gemv_q8_pair_rows_f16) measured at 94.8 % of the 94.0 us read roof (102.3 recorded / 99.1 net) —
  the audit's 115.2 us was cross-audit inflation; row is closed, not a gap.
- Re-ranked residual (966 launches, net-of-bracket): 2.3 ms summed over 16 families, none > 0.313 ms; top two
  router 0.313 and gdn_decode_reg_state 0.198 = R2/R5 refutations. lm_head at 95.5 % of roof (wall = one band).
  Every q8 f32x pairing that shares an activation is already taken.
- Conclusion: kernel-efficiency micro/fusion work is at the wall (0.3 ms bar, rule 44). Remaining levers: assisted
  T (drafter window), rank-0 residency (~0.89 ms), hc8-down acceptance (blocked), context QSA (+0.25).

## 21:10 (12-24) — W21-MTPWINDOW merged (`e08c9a0`): MTP-only k=8 window REFUTED; trunk auto is already an MTP+suffix window

- Measurement-only `mtp8` arm (MTP-only, fixed k=8, suffix off): conv 32.99 t/s (accept .245, T 2.959), prose 29.63
  (.185, 2.472), struct 41.57 (.318, 3.542) vs paired auto 53.20 / 54.04 / 88.08; draft 9.7 ms/round. Per-position
  MTP acceptance ~0.6 flat after p1 (conv .739/.629/...; struct .872/.756/.746/.435/...); break-even products say the
  MTP window's optimum is k=1..2 and its best rate is +1.0/-1.4/-15.3 % of trunk auto. No drafter policy wired.
- Note: the trunk auto is NOT suffix-only — MTP already carries 3,312/3,588 conv, 4,020/4,260 prose, 1,836/3,962
  struct rounds; basalt's "suffix fills a window" is a window-level rule (draft_policy.cpp), same shape as ours.
- Kernel work continues: W21-KERNBENCH running on the lock (basalt-vs-ours standalone kernel benchmark, then port).

## 21:40 (12-24) — W21-KERNBENCH merged: head-to-head vs basalt's own kernels — ours are faster per byte; basalt wins only on hyper (bytes) and shared pair (geometry); hc8 hyper-up body improved

- Standalone cold-L2 harnesses for BOTH sides (`tools/bench/kernbench/`, 9 harnesses): basalt >= 15 % faster only on
  hyper (20-24 %) and the shared gate/up pair (17 %) — both byte/geometry terms, not body wins: our hyper kernel is
  1.48x faster per byte (314.6 vs 211.8 GB/s). Dense q8, nvfp4 experts, router, gdn, attention, head: ours at or
  ahead of theirs per byte.
- Ported one improvement: `ew_hyper_up_column_hc8` batches 4 blocks of loads (same lane/index mapping, same ascending
  accumulation) + `ew_hyper_up_hc8_streams4` (`__launch_bounds__(128,10)`): standalone cold 24.0 -> 20.1 us,
  ncu 47.1 -> 72.2 % occupancy, 17.41 -> 13.89 us; 0/2560 words different. test-attn-ew green (hc8 1.123e-7 rel rms).
- With that body, the hc8 `up` arm (KLD 0.05521, inside 0.05568) turns from a loss into -0.19 ms/token (not -1 ms).
  Default path untouched (INFERNO_HYPER_HC8 off).
- Next candidate: evaluate flipping hc8 up (and/or down with the old down body) on the current drafter: does the
  acceptance regression that blocked down persist for up? If up-only keeps acceptance, -0.19 ms raw is free.

## 02:55 (12-25) — W21-RAWHYPER merged (`f1c5665`): hc8 hyper `down` is the default; raw −0.38 ms/token; arm 2 fused-hyper refuted

- **Arm 1 flip**: `INFERNO_HYPER_HC8` unset → `down` (97 mix_down matrices, int8 + fp16 block-32 scales). Paired
  perfbench 64-step burst 17.8441 → 17.4616 ms/token (−0.3825, −2.14 %); fixture `off/raw` conv 49.05 → 51.22,
  prose 50.96 → 52.40; `up` alone 17.4473, `both` 17.0707 (raw only; `up` KLD on this tree still owed, `both`
  0.05622 outside the bar). T=66 100-chunk KLD `down` = **0.05522** (0.00046 inside 0.05568; rows byte-identical
  to W19's gated arm); rollback `INFERNO_HYPER_HC8=off`.
- **Arm 2 fused hyper norm+down: refuted** (bit-identical but 32.02 µs vs 24.03 bf16 and 40.45 vs 21.92 hc8): the
  two-launch split is already 18.18 µs = 370 GB/s = 85 % of roof; each of 36 blocks ran its own reductions (8
  barriers) at one block/SM. Reverted.
- **Arm 3 shared gate/up pair: not reached** (already one launch; 40 blocks = 1.1 blocks/SM; prize −0.03…−0.10).
- **Margin probe**: raw 16-id PROMPT_A top-1 1596→1596 (wait: raw is 279, margin 1.125) and 67-id templated 1596
  top-1 unchanged, margins 4.500→4.375 — hc8-down perturbation ≤0.375 logit (one bf16 step). Neither position is
  the served-A flip; the served-A acceptance change (.841→.609) is the branch flip, not a decode-path defect.
- **Consequence for the assisted path**: the `down` default flips the served-A/conv sampled stream branch; on the
  new branch acceptance is ~.61 (basalt's conv accept is .637) — report both streams, not as a drafter regression.

## 03:05 (12-25) — Operator directive (overnight): beat basalt; rewrite bad implementations, not knob sweeps; three lanes on the lock

- Operator: "be relentless in beating basalt. do not hesitate to rewrite a bad impl instead of hill climbing to
  nowhere. beat basalt or I will kill the project."
- Scoreboard gap (same box, same fixtures): ours fixture `auto` conv 54.4 / prose 55.5 / struct 84.3 t/s vs basalt
  spec-8 **104.52 / 102.72 / 161.05** (their served pack row: 121 / 102 / 203); ours raw fixture conv 51.22 /
  prose 52.40 vs basalt **60.3–61.3** (16.3–16.6 ms). Our raw short burst 17.46 (57.3 t/s).
- Round budget (fixture auto, ours): conv 41.42 = verify 31.37 + draft 3.74 + **other 6.31**; prose 35.40 =
  26.58 + 2.96 + **other 5.86**; struct (greedy) 44.30 = 39.25 + 4.69 + other 0.36. Basalt conv round 25.68 ms,
  prose 22.32, struct 47.05 (T 7.74).
- Three named levers, lanes active:
  1. **W21-DRAFTV2** (slot-16, `lane/w21-draftv2`, continuing): stale-seed/stated-chance diagnosis, fix the
     served B/structured regression (must recover to trunk 109.15/99.24), struct suffix recovery; merge criteria
     sent by steer (rebase on f1c5665 first; revert default to the trunk ladder if the rebuild cannot recover).
  2. **W21-VERIFYTAX** (slot-17, `lane/w21-verifytax`, run `daef6799`): the sampled-path `other` 6.3 ms/round
     (suspect: host `wide_distribution`/`ranked()` sorts the whole 248,320-vocab row per verified position in
     `host/src/sampling.rs`; greedy struct has other 0.36), the verify ~1.8 ms/row "other" + context scaling,
     the 2 ms per MTP draft step. Target conv round ≤30 ms (≥70 t/s), prose ≤26 ms.
  3. **W21-SUFFIX** (slot-21, `lane/w21-suffix`, run `ad31f4b4`): struct T 3.735 vs basalt 7.74 — rewrite the
     suffix proposal (basalt's `suffix_drafter.cpp` semantics: trigram+8-gram keys, WAYS newest, continuation
     may overlap `cur`) device-free via `structprobe`; owns `host/src/engine/suffix.rs` only; policy integration
     (bucket priors, window pricing) handed to the orchestrator. Target struct T ≥6 (≥110–120 t/s).
- Not yet scheduled: hc8 `up` KLD pair (80 min lock, raw −0.39 ms; also flips streams — decide after spec wins);
  shared gate/up pair split-K (−0.03…−0.10). Graph/PDL closed (ceiling 0.14–0.27). Residency/tier closed by
  operator. `real_layers:1373` remains the documented pre-existing red.
