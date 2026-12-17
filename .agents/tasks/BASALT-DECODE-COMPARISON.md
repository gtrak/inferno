# Basalt vs ours — DECODE, both sides measured (the decode twin of `BASALT-COMPARISON.md`)

Compiled 2026-12-17 (after the decode campaign's wave 1: tree `3419c6c`; wave-2 lanes in flight).

## Provenance (checkable, not remembered)

| number | source |
|---|---|
| **theirs, end to end** | `/home/gary/opt/basalt/pp4.md` (their lab notebook; 2026-11-02/03 entries) — `basalt-bench -t conv,struct,prose -r 2 --seed 42`, 4× RTX 5060 Ti at 180 W, cut 8,20,34, chunk 12288, `--spec 8` on |
| theirs, notes | `/home/gary/opt/basalt/git/docs/changelog/0.3.0.md` (spec on/off), `docs/models/qwen38-flash-next.md` (`--spec 8`, `--suffix-draft` default 3) |
| **ours** | measured on this box 2026-12-17: `DECODE-CAMPAIGN-2026-12-17.md`, `NIGHT-LEDGER-2026-12-17.md`, notes `decode-route-audit`, `decode-relay`, `hyper-decode`, `k1-routed-expert-gemv`, `k2-dense-q8-gemv`, `k4-decode-residual`, `mtp-acceptance` |
| ours, command | `perfbench --scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1` (16-id prompt, layer split 14/12/10/12, walk 2,048) |

## What basalt's decode is (pp4.md, measured)

**End to end, `--spec 8`** (their own numbers; prose is the honest single-stream case):

| fixture | t/s | accept % | T = tokens/window | GPU work/window | window |
|---|---:|---:|---:|---:|---:|
| **prose** | **102 ± 3** | 63.7 | 2.33 | 22.66 ms | 24.56 ms |
| **conv** | **113 ± 0** | 67.8 | 2.57 | 23.55 ms | 25.52 ms |
| **struct** | **192 ± 1** | 98.0 | 7.78 | 37.92 ms | 42.35 ms |

`pp4.md` explicitly **retracts the 167.8 t/s figure** ("does not reproduce and no command for it is
known"); "real-world decode is ~100 t/s and bench prose is 102 — they agree". (The operator's
105 prose / 150 structured is the same ballpark as 102 / 192.)

**The window model** (`--decode-timing`, fitted on the three fixtures, residual < 0.3 ms):

```
gpu_ms = 16.14 (fixed) + 2.80 × T      T = tokens per verify window = 1 + accepted drafts
```

- **Fixed term 16.14 ms** (71 % of a prose window, 43 % of a struct window) — pure GPU work (it
  refutes their earlier "CPU misses" reading: CPU expert pool inside verify is **0.68 ms = 3 %**,
  PCIe **0.00 ms**; the drafter is ~1.5 ms outside the verify window).
- **Per-token term 2.80 ms** per verified row: 1000/2.80 = 357 t/s ceiling if the fixed term vanished.
- **Stages are 92 % serialized** (cut 8,20,34: GPU work st0 3.78, st1 5.25, st2 6.16, st3 7.45 =
  22.64 ms vs window 24.54 ms; ideal overlap = max 7.45 → 3.29× decode, not landed as of these notes).
- **Per-stage fixed / per-token** (ms): st0 2.58 / 0.518 (8 layers, 81.2 % resident), st1 7.21 / 0.268
  (12, 84.4 %), st2 8.48 / 0.303 (14, 71.3 %), st3 9.21 / 0.254 (14, 67.8 %). Fixed cost tracks
  **miss rate**, not layer count.
- **Bandwidth floor**: 22.68 ms/window = 0.47 ms/layer, ~10.2 GB/window at 448 GB/s ≈ **4.4 GB/token
  ≈ 7× the dense weights**. Families measured at stage 0 (8 layers): MoE expert reads 1.06 ms,
  62 MB at **466 GB/s = 104 % of peak — saturated**; projections 0.75 ms, 344 GB/s (77 %);
  hyper-connections 0.74 ms, 153 GB/s (**34 %**) → "the entire remaining kernel opportunity, ~2–3 %".
- **Width is at its optimum**: model t/s by T (prose, 0.72 per-row): 79 / 91 / 95.5 / 95.6 / 93 / 86
  for T = 2/3/4/5/6/8; measured T = 2.9 prose (draft-rule bound), 7.9 struct (cap-bound at
  `kVerifyMaxT = 8`). Raising the cap helps struct only.
- **Stage count is invariant** (3 stages 22.64, 4 stages 22.68 ms GPU work).
- **Single card**: 30 t/s (73.7 ms/window = 30.05 ms CPU + 59.7 ms GPU); the 4-way split's win is
  killing the CPU term (30 → 0.7 ms), not the GPU work.
- **Cuts**: 8,20,34 = 113/192/102; 12,24,36 = 105/190/98; 11,25,36 = 114/190/100.
- **Spec on vs off** (0.3.0 changelog, older build): code 82.6 vs 62.2 plain, conv 78.1 vs 64.7,
  prose 69.6 vs 65.2 → drafting buys ~1.1–1.3× on prose, more on code.

## Ours, same axes (2026-12-17)

**Now, no speculation** (`3419c6c`): **25.04 ms/token = 39.93 t/s** — median 1,602.848 ms over 64
steps (p10 1,601.052 / p90 1,629.118); per-rank 6.84 / 12.51 / 17.36 / 23.09 ms/token (serial sum —
decode is a chain, so every rank's cut pays 1:1) + 1.96 ms/token off-timer (tail `lm_head`).

Campaign baseline (same day, morning, tree `0a22768`): 32.503 ms/token = 30.77 t/s → wave 1
(−22.9 %, +29.8 % t/s): K1 routed-expert GEMV 1.89× (staged activation), K3 hyper decode 1.42×,
K4 router GEMM 3.37× (staged cooperative), R1 teardown fill / stderr / relay.

| quantity | ours (now) | notes |
|---|---:|---|
| step | **25.04 ms/token** | `--scenario decode`, 64 steps, median |
| per-rank stage | 6.84 / 12.51 / 17.36 / 23.09 | 14/12/10/12 layers, per-rank increments 6.84 / 5.67 / 4.85 / 5.73 |
| off-timer (tail) | 1.96 ms/token | `lm_head` 636.7 MB at **337 GB/s** (474.3 read ceiling) + argmax, measured 1.893 ms drain |
| device per layer | ~0.48 ms/layer | 23.09 ms ÷ 48 layers (route audit: device span 562 / 532 / 537 / 540 µs per layer) |
| dense Q8 family | **7.99 ms/token = 31.9 %** | 3,273.5 MB / 240 launches at **409.7 GB/s = 86.4 %** of the 474.3 GB/s read ceiling (K2) |
| routed-expert GEMV | 1.136 ms on rank 0 (was 2.149) | 340–343 GB/s after K1 (was 175–176), 85 % of its stream ceiling |
| hyper decode | 1.198 ms on rank 0 (was 1.702) | up 404 GB/s, down 410 GB/s after K3 (floor 435) |
| router GEMM | 9.4 µs/launch (was 31.7) | K4 staged cooperative, 3.37× |
| correct reading of "route readback" | **host hidden** | `decode-route-audit`: sync 389 µs/layer < device span 562 µs/layer; the 12-16 note's 18 ms/55 % term was a misread |
| weights/token | ~4.8–5.0 GB | dense 3.27 GB + routed experts 1.33 GB + hyper/PLE/etc. (vs basalt's ~4.4 GB/token measured over a window) |
| **MTP (measured, off by default)** | **α̂ 0.914 (A) / 0.606 (B)** | teacher-forced k=1, 256 positions; Wilson lower 0.873 / 0.545; **U(2) = 17.0**; **C_draft 2.1 ms** |
| MTP at today's 25.04 baseline | k=3: 3.51 tok/round (A) / 2.20 (B) | round ≈ 25.04 + 3·(2.1 + 2.4) = 38.5 ms → ~91 t/s (A) / ~57 t/s (B) |

## Side by side

| | basalt prose (`--spec 8`) | basalt struct | ours now (no spec) | ours + MTP k=3, prompt A | ours + MTP k=3, prompt B |
|---|---:|---:|---:|---:|---:|
| t/s | 102 | 192 | **39.93** | ~91 | ~57 |
| ms per token | 10.5 | 5.44 | **25.04** | 11.0 | 17.5 |
| tokens per window / round | 2.33 | 7.78 | 1 | 3.51 | 2.20 |
| ms per window / round | 24.56 (GPU 22.66) | 42.35 (GPU 37.92) | 25.04 | 38.5 | 38.5 |
| GPU ms per layer | 0.472 | 0.79 | **0.48** | 0.48 | 0.48 |
| per-draft acceptance | 63.7 % | 98.0 % | — | 91.4 % (A) | 60.6 % (B) |

**KV condition note (asked 2026-12-17):** basalt's 0.05568 is measured under their gate condition
(100 chunks, T=3 decode path, **int8 KV**); their production default is **fp16 KV**
(`docs/precision/qwen38-flash-next.md`: "KV cache | fp16 (default), int8 (fp16 scale per 64)").
Their own paired ablation puts **int8 KV against fp16 KV at +0.0000 [−0.0010, +0.0010] (lossless)**
— so their fp16 production config equals the 0.05568 bar within ±0.001 and no separate fp16 number
is owed. Read 0.05482 vs 0.05568 as parity inside that CI.
| fixed / per-token | 16.14 / 2.80 ms | 16.14 / 2.80 | 25.04 / — | 25.04 / 4.5 (draft+row) | same |
| read ceiling used | 448 GB/s (their bench) | — | 474.3 GB/s (our `hbm_read_ceiling.cu`) | | |
| bytes per token | 4.4 GB ≈ 7× dense | | ~4.8–5.0 GB | | |

**The headline comparison**: our per-layer GPU work is now **level with theirs** (0.48 vs 0.47
ms/layer). We are behind on *tokens per weight pass*: they verify 2.33–7.78 tokens per window with
`--spec 8`, we emit 1 token per 25 ms step. Their acceptance on prose (63.7 %) is our prompt B
(0.606); our prompt A (0.914) is a high-acceptance fixture like their conv/struct.

## What remains, priced

1. **Wave 2 (in flight, 5 lanes)**: indexer path 51 GB/s; `gdn_decode` 223 GB/s (48 blocks / 36 SM
   wave); routed-expert next (gate/up+silu fusion, combine 13 GB/s, convert, topk); the tail 1.96 ms
   off-timer (`lm_head` 337 → 474 GB/s = −0.48 ms); the 0.85 ms/token exposed host gap after the
   per-layer route readback. Expected: 25.04 → ~20–22.5 ms/token = 44–50 t/s raw.
2. **MTP wiring** (measured inputs: α̂, U(2)=17, C_draft 2.1): decode-form verify for `tokens = k+1`,
   the draft layer on rank 3 (its 2.52 GB FP8 experts resident — the 6.1 ms cold-expert term),
   KV rollback, byte-identical tokens gate. At 21 ms step, k=3: A → ~105 / B → ~60 t/s; k=4 (A) →
   ~110. Beyond that, **suffix/n-gram drafting** (their `--suffix-draft` default 3) is the other
   free multiplier for structured output.
3. **Our per-token marginal cost is 4.5 ms vs their 2.80 ms** (`C_draft` 2.1 + extra verify row
   ~2.4): the draft's `lm_head` read (73 % of a draft pass) is the term — a Q8/FP8-packed head, or
   a cheaper draft head path, is the lever that closes it.
4. **Long-context decode**: at 4 k history our step was +22.4 ms/token (attention + indexer over
   the history; MoE unchanged); with MTP it is paid per verified row. This is the number that makes
   long-conversation decode slow, and their `--kv int8` halves KV bytes (quality +0.0000 in their
   paired measurement).
5. **Their remaining kernel headroom is ~2–3 %** (hyper-connections at 34 % of peak only); ours
   after wave 2 will be the same story — the rest is tokens/round and long-context terms.

## Caveats (measurement discipline)

- Their numbers are `--spec 8` (drafting on) at 180 W on 4 cards; ours today are **no speculation**
  and (for the decode burst) at the box's normal clocks. Compare like with like: 102 prose is a
  *speculated* number; our post-MTP projection is the comparable one.
- Their fixtures (prose/conv/struct prompts) are not our A/B prompts: acceptance differs by prompt
  (our A 0.914 vs B 0.606) — quote both.
- `426`/`427 GB/s` in `THEORY.md` is a copy (read+write) rate; the read-only ceiling measured by
  `tools/bench/hbm_read_ceiling.cu` is **474.3 GB/s** — basalt's 448 GB/s is in the same family.
- Their pp4 notes contain retracted figures (167.8 t/s; "fixed = CPU misses"; "MoE 13 % of peak");
  the entries quoted here are the corrected ones (2026-11-02/03 "the window IS the GPU work").
