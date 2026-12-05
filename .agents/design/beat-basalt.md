# What "beat basalt" actually requires — the arithmetic, before the night starts

**User mandate (2026-12-04):** *"you need to beat basalt on perf and keep quality. do whatever it takes."*

So: state the targets as numbers, say which are reachable tonight and which are not, and hold the quality line.

## The targets
| metric | basalt (reproducible) | ours now | ratio |
|---|---:|---:|---:|
| decode | **~100 t/s real-world** (113 / 192 / 102 on conv/struct/prose; 167.8 retracted by their own notebook) | **14.1 t/s** (70.726 ms/token) | 7.1× |
| prefill | **1,755 t/s** @16,384 chunk (tier arm) | **127.8 t/s** @4,096 | 13.7× |

## Prefill: reachable, and fast
Our design's asymptote right now is **144 t/s** (`ms/token = 3,593/chunk + 6.95`). The floor is **4.89 ms/token of per-token head GEMM + stream barrier** — 1,024 head GEMMs and 1,024 barriers per chunk.

| step | per-token floor | t/s @4,096 | t/s @16k |
|---|---:|---:|---:|
| today | 6.95 ms | 127.8 | — |
| **kill the per-token barrier** (I-125, running) | ~2.1 ms | **~485** | — |
| **+ chunk cap lifted to 16k** (arena aliasing + PLE streams) | ~2.1 | — | **~1,400** |
| + MoE-lap dead time recovered | ~1.4 | — | **~2,000** |

**1,755 t/s is the design's own wire limit** at a 16k chunk: 68 GB of experts ÷ 7.11 GB/s = 9.56 s, and 16,384 ÷ 9.56 s = 1,714 t/s. Their 1,755 is the same number on a 6.2 GB/s link with 56 GiB. **So prefill is winnable, and it is winnable by chasing the per-token floor to ~0.6 ms.**

## Decode: **not** winnable tonight, and the reason is bytes, not code
Decode's floor is bytes/token ÷ 427 GB/s:

```
ours   3.74 GB/token  → 8.76 ms  → 114 t/s ceiling  (and our kernels run at 21 % of it, so ~14-30 t/s today)
theirs ~2.9 GB/token  → 6.8 ms   → 147 t/s ceiling  (they run at ~68 % → ~100 t/s)
```

**Our per-token bytes are the same order as theirs, and our efficiency is 21 % vs their 68 %.** Closing that needs both fewer bytes and better kernels:
- **kernels**: 42.27 ms at 21 % of the byte roofline → at 50 % it is 17.6 ms → 57 t/s. That is a kernel-efficiency campaign (expert GEMV 42 %→, hyper, router+shared), achievable over days, not hours.
- **bytes**: HC8 (approved) halves hyper-connections, 1.32 GB → 0.66 GB. That is the only approved byte reduction left; dense is FP8 and experts are already 4-bit.
- **dense**: theirs is 1.5 GiB vs our 3.55 GB. **That difference is a quantisation decision — Q6_K-ish dense at 6.56 b/param — which is a quality trade nobody has approved, and the mandate says keep quality.** So it stays refused unless the user says otherwise.

**Honest conclusion: ~100 t/s decode needs (a) kernels to ~50 % of the byte roofline AND (b) fewer dense bytes than FP8.** (a) is days of work; (b) is a decision. Neither happens tonight, and claiming otherwise would be the kind of number this project has learned not to trust.

## So tonight, in order
1. **I-125 (running)** — kill the per-token barrier. ~3.8× on prefill.
2. **I-126** — lift the chunk cap (arena aliasing with the five intervals fixed + PLE's seven streams collapsed). ~1.5–1.7× more.
3. **I-127** — make the dequant-prefill kernel the default by fixing `real_layers` rel_rms 1.436e-3 vs 1.0e-3 (a 4-chip error smells like bf16 accumulation, not a trade).
4. **I-128** — HC8 (approved) for decode bytes: 1.32 GB → 0.66 GB of hyper-connections per token.
5. **I-120** — widen the decode hiding window (est. −2 to −4 ms of 19 exposed).

**Expected by morning: prefill ~400–500 t/s (3–4×), and a measured path to 1,400–2,000. Decode: HC8 landed and the window measured, but not 100 t/s — that needs the two items above, and one of them is your call.**
