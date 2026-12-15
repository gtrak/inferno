# NIGHT QUEUE — dispatched sequentially, one GPU lane at a time

**Lesson from tonight:** three lanes on one GPU cost more than they gained (co-tenancy voids: `step3-narrow`,
`devwall-fp4x2-4k-bf16`, `warm-w1024-d2` ×2) and each cold worktree build is 5-15 min. So this queue runs **one
GPU lane at a time**, and a lane only starts when the previous one has released the lock.

## Queue, in order

| # | lane | why it is here | expected | state |
|---:|---|---|---|---|
| 1 | **expert-blob prefetch ring** | the one mechanism basalt has that we lack; 262 k is supply-bound (rank 2: **1.52 s of a 1.94 s slice is waiting**) | **646 → 1,500-1,900 t/s at 262 k** if the stall is supply — 2.3-3× | **running** (`69199740`) |
| 2 | **ring follow-ups, per the outcome branch** | operator decision: **prefill first**, and every prefill lever in this queue is decode-neutral or decode-positive by construction (ring = depth, walk = prefill-only, dense/fp4x2 = fewer flops/token, state/KV = more room). See "What is next based on the outcome" in `BACKLOG.md`. | branch A/B/C/D decides: recompute work (fp4x2 fused, hyper) if supply stops pacing; walk-512@262k plus the state carve if the knee still bites; **bulk sequential streaming (`stream_all_min`)** if depth turns out not to matter | next |
| 3 | **walk 512 at 262 k context** | cheap route to the same slabs: frees the arena **and** shrinks the per-slice working set the ~4,200-slab knee is measured on. At 16 k it cost 11 % for +144 slabs; at 262 k the pool is *below* the knee so it could pay. | 646 → 1,000-1,500 t/s if the knee is walk-sensitive | after the ring branch |
| 4 | **state decomposition at 262 k** | 1.38 GB/rank, never decomposed, now the largest reducible consumer with KV fixed at fp16 | names the next lever; possibly 200-400 slabs back | after 3 |
| 4b | **fp8-KV KLD — measured, NOT shipped** | operator is curious, and the arithmetic says it is marginal: fp8 would free 0.80 GiB/card ≈ 280 slabs (646 → ~1,900 at 262 k) but our KLD margin is only **0.00053**. Implement fp8 KV **behind a flag with fp16 as the default**, then run the KLD arm at `--kld-t 512` (810 s, bar 0.05568, baseline 0.05493) and, if the flag is cheap to run at long context, at 262 k as well. **Default does not move regardless of outcome.** | the number itself: delta < 0.0001 → the option is real and cheap; delta ≥ margin → fp8 KV is dead and we stop wondering | after 3 |
| 5 | **q8 panic fix** | the basalt-parity instrument must actually run | enables an int8-parity claim | if time |

## Honest expectations for the morning

- **Big (2-3×, at 262 k):** the prefetch ring. This is the only identified lever of that size, and it is a real build
  (new fetch path, depth policy), so it may land as "ring behind a flag, byte-identical, depth curve measured, 262 k
  arm partial" rather than a finished number.
- **Medium (1.5-2×):** walk 512 at 262 k, *if* the knee is walk-sensitive — cheap to find out.
- **Small but real:** dense `int8x32` (−12.6 % on GDN dense, landed), the state carve.
- **Prefill first** by operator decision; decode gets **one baseline run** only, so that "decode-neutral by design" can be checked
  rather than asserted. Prefill runs layer-split, decode runs TP4 — the switch is what must not be broken by prefill tuning.
- **Unlikely tonight: 5,500.** That needs the 262 k plateau closed *and* the 16 k path improved; closing the plateau
  is the prerequisite, and it is what this queue is aimed at.

## What to read first in the morning

1. `.agents/tasks/BACKLOG.md` — campaign position, every closed item, every deferred one with its trigger.
2. This file's status column, updated as lanes land.
3. `DESIGN-expert-prefetch-ring.md` — the mechanism, with our numbers and basalt's source side by side.
4. The 262 k number: it is the only prefill figure comparable to basalt's 5,500.

## Rules that held tonight and hold now

Byte-identity over everything; KLD only where activation arithmetic changes; no tolerance instead of identity;
`buff/cache` quoted with any wall; 6 samples and warm-up 12 for anything quotable; perfbench voided runs are
re-run alone, never quoted; and **no number measured on a non-reproducible forward** — the rule that found the
nondeterminism bug.

## QUEUE 2026-12-15 (night of the component push) — the ledger is the plan

Target: **5,500 t/s** (2,979 ms per 16,384-token chunk = 182 µs/token). The arithmetic that reaches it, from
`DEVICE-REGIONS.md` §1 and the makespan model:

```
now                                        wall 7,459 ms  Σ 15,756  max 5,841  fill 3,520  = 2,196 t/s
components at their per-layer rate         wall ~3,688    Σ  7,808  max ~2,894             = 4,443 t/s
  + even split (max = Σ/4 = 1,952)         wall ~3,123    fill ~1,171                         = 5,246 t/s
  + fill 0.60 -> 0.50 of max               wall ~2,928                                              = 5,595
  (if our Σ beats theirs by 1.15x)         wall ~2,686                                              = 6,100
```

Order of work — components first, the balance term second, and **do not tune the walk until the components land**:

| # | item | state | committed / lane |
|---|---|---|---|
| 1 | hyper read geometry fold (byte-identical, bench −16.2 %) | **done** | `9caf52b`, `29b60c2`; wall 7,459.127 vs 7,713.065 = −3.29 % |
| 2 | GDN tensor-pipe scan (`INFERNO_GDN_MMA=tensor`, −32.9 %, KLD +0.00001) | **done, wall arm in flight** | `e06e03b`, `3119581`; control 7,458.987 ms |
| 3 | hyper single-term bf16 + M=32 (bench 4.524 vs 6.412 = −29.5 %), KLD arm owed | **in flight** | lane `7b92f6e2` |
| 4 | **indexer** — 2,189.7 Σ, 2.02×, **the context-linear term** (7.28× 16k→262k); tensor-core block score (their `qsa_block_scores_tc` 3×TF32) or one-lane-per-dot | **in flight** | lane `18dd3862` |
| 5 | **the split / fill** — 47 % of the wall is rank 0's 5,841 vs Σ/4 3,939; re-derive the capacity law in today's regime (`exposed 0`) | **in flight** | lane `413041dd` |
| 6 | **QSA projections** — 1,213.7 Σ, 2.99×, `gemv_q8_rows_mma32_staged_f32x` 2,448 launches × 285 µs | next | — |
| 7 | **router** — 305.2 Σ, 6.37× per layer | next | — |
| 8 | **MoE launches** — 3 kernels × 5,189 launches = 51 % of all 30,297; quantize 63 µs each; 11.3 µs per-launch remainder | next | — |

**Two columns to sort by**: total ms (what the component lanes target) and **launches** (where the fixed cost and
the fusion opportunity live — `moe_quantize_gathered_f32` 5,189 × 63 µs, `indexer_block_scores` 768 × 2.3 ms,
`gdn_prefill` 144 × 10.96 ms, `ew_hyper_mma_bf16` 388 × 7.59 ms).

**Standing discipline for every lane**: one engine at a time through `tools/gpu-lock.sh`, blocking; `timeout` on
everything; kill by exact pid from `pgrep -af` (never `pkill -f`); never build during an arm; byte-identity for a
pure move, KLD ≤ 0.05568 for anything that changes arithmetic (control 0.05493 / 92.20 % / 0.00679); a written
prediction before every arm; `buff/cache` and load average beside any wall; a voided arm reported with its code.

## RESULT 2026-12-15 05:25 — the component push, as far as it got

| arm | wall | delta | gate |
|---|---:|---:|---|
| night's start (before the components) | 7,713.065 ms | — | — |
| + hyper read geometry folded (`9caf52b`, `29b60c2`) | 7,459.127 ms | −3.29 % | byte-identical `5615d2b8a42c59f4` |
| + **GDN scan on the tensor pipe** (`e06e03b`,`3119581`,`4297982`,`4879dfb`,`c2532c1`,`affee0c`) | 7,190.918 ms | −3.59 % | KLD 0.05490 → 0.05491 |
| + **indexer block scores on the bf16 tensor pipe** (`a2813af`,`3589c28`,`d2a8181`,`d3fafa9`) | **6,296.675 ms** | **−3.8 %** at 262k | **KLD 0.05491 → 0.05491 (Δ 0.00000)** |
| **shipped default now** (`outcome=reported`, p10 6,296.1 / p90 6,298.0) | **6,296.675 ms = 2,602 t/s** | **−18.4 % from the night's start** | gate: only the pre-existing `real_layers` red |

Numbers behind the last row: `indexer_block_scores` rank 0 at 262k context 196.398 → 8.063 ms (24.4×);
at 16k 106.681 → 5.855 ms (18.2×); isolated 25.07× / 21.02× (76 % of the 55.73 TF MMA rate); key traffic
1.07 GB → 16.8 MB a launch; the wall at 262k −899.3 ms (−12.5 %), at 16k −181.9 ms (−2.8 %) — the
context-linear term is gone.  GDN: scan 44.452 → 29.812 ms (−32.9 %); engine-scale 1,581.4 → 1,065.0
(−32.65 %); the tensor form serves only the checkpoint geometry (`16×128 / 48×128`), FFMA serves the rest
(the tiny fixture's 2×16 / 6×16 was the shape-gate defect).

**Held, not adopted**: hyper single-term + M=32 (bench 4.305 vs 6.440 ms = −33.2 %, KLD **0.05564**,
0.00004 inside the bar, spends 0.00074 of the 0.00078 margin).  A decode arm is owed with the indexer flip
(`attentionBlockLoaded` also serves a 1-token step; estimated ~88 vs ~265 µs a layer, unmeasured).

**Rejected**: even split `12,24,36` (rank 2 cold: 18,204 fetches, 50.3 GB, 3.06 s exposed; the law is one
slice's distinct selections vs pool — 4,799 vs 3,680); `17,28,37` is `balanced` in another spelling;
`14,12,10,12` priced only (wall 6,400–6,900 if a 5 % excess is affordable).

**Next by the ledger**: `indexer_group_topk` is now 2× the block scores (48.7 vs 23.85 ms at 262k);
QSA projections 2.99× (1,213.7 Σ) and GDN projections 2,131.3 Σ (the same `gemv_q8_rows_mma32_staged*`
kernel at 26.8 TF = 49.4 % of its instruction rate); router 6.37×; MoE launches (3 × 5,189 = 51 % of all
30,297, quantize 63 µs each, 11.3 µs per-launch remainder).

## 06:45 — projections landed, top-k not yet

**+ projections `q8HeadPlane` (default since `b1a5c92`, code `4f69de5`, numbers `39b478e`)**: the `q_proj`
head loop re-quantised the same 4,096×2,560 activation plane per head (2,448 quantiser launches, 401.66 ms Σ)
→ quantise once, 48 head launches read it (192 launches, 41.52 ms). **Wall 6,293.802 → 6,097.499 ms
(−3.12 %), byte-identical.** QSA projections Σ 994.24 → 603.06 (20.71 → 12.56 ms/card-layer vs basalt's
9.25 = 2.24× → **1.36×**). Roofline: 3.152e9 instructions, 40 % issue, L1/TEX 72 %, L2 70.5 %, tensor
21.3 %; **53 % of the stream is the per-32-block scale fold, 3.3 % MMA**; −25 % bytes buys 1.6 %,
−50 % costs 12 %, `nomma` 1.5 %, occupancy at its ceiling — the limiter is instruction/wavefront pressure.

**`indexer_group_topk` (`72a052a`, `75f1c24`): not a win.** Shipped 142.1 µs a launch = 4 digits 65.0 +
512-key bitonic sort 59.2 + merge 12.1. A **register sort is exact and 7.6 µs vs 59.2** (45 stages, zero
barriers, 0 of 131,072 keys differ), but the compact 11-bit select needs 128 regs → 1 CTA/SM → 1 warp
sorting per SM → **1.00× (142.33 vs 142.07)** and its **ids are wrong** (34,175 of 131,072 differ). Next is
structural: 8 keys a lane over two warps (<64 regs), then the append-rank fix, then the ids-exact pair
(~40 µs a launch, ≈3.5×, if both hold). Nothing wired to the engine.

**Wall now: 6,097.499 ms = 2,687 t/s.**

## 09:05 — the router landed; wall 5,997.545 ms = 2,732 t/s

**+ router on the bf16 tensor tile (default since `bdee801`, numbers `6fe9ba3`)**: `moe_dense_f32_gemm`
(1.4856 ms = 7.23 TF = 31 % of the f32 FFMA peak) → `moe_router_logits` (0.3453 ms = 31.1 TF = 94.5 % of
the bf16 probe peak) + cast 0.1383 + top-k 0.1236. Engine: router 6.35 → **2.42 ms/layer** (**6.37× →
2.42×** vs basalt), Σ 304.4 → **116.1 ms**, wall **6,096.488 → 5,997.545 ms (−98.9 ms, −1.62 %)**.
**KLD 0.05491 → 0.05456** (margin 0.00077 → 0.00112; top-1 92.35 → 92.22 %, ln(PPL/base) 0.00474 →
0.00434). Decode keeps the one-row kernel — no decode arm owed. `INFERNO_ROUTER_HMMA=0` escape hatch.

**Closed 08:00–09:00:**
- **the balance term**: `14,26,36` (= 14/12/10/12) **+54.46 %** (9,415.820 vs 6,096.050 ms) — rank 2 cold,
  12,728 fetches, 35.2 GB, 2,327.7 ms exposed; **the cliff is between 0.92 and 0.98 of selection-ratio to
  pool** (0.35/0.87/0.92/0.98 → 0/603/778/12,728). `17/11/9/11` is the residency optimum for contiguous
  splits; a layer shuffle cannot lower the max rank (`.agents/tasks/split-14-12-10-12.md`).
- **GDN projections** at their floor: 48.07 TF = 21.9 % of the 219.37 TF int8 rung, MIO 34 %, fold+convert
  57.3 % of the stream, tile variants +0.2 %…+20.8 %, the one ≥1.5× route (fold-free accumulation) prices
  1.25–1.35× with a KLD arm owed — not built (`dd8a3b3`).
- **MoE launches**: the per-launch tail is 3.64 µs (1.06×) — the brief's premise refuted; the term is the
  **10× gathered quantise** (745.7 µs vs 140.3 µs for the same rows); **(b)** (index the pair by token row)
  refuted (+10.2 %, L1 sectors +59 %, tag 70.5 → 83.9 %); **(a)** built behind `INFERNO_MOE_TOKEN_FRAG` on
  `lane-moe-launches`, scale-index fix at `51c158d`, **unconfirmed** (`zig build test-moe` not yet re-run).

**Wall ladder tonight: 7,713.065 → 7,459.127 → 7,190.918 → 6,296.675 → 6,097.499 → 5,997.545 ms
(2,117 → 2,732 t/s, −22.2 %).** KLD 0.05490 → 0.05456 (margin 0.00078 → 0.00112).

## 10:20 — two arms stand green on their own gates but are HELD (defaults reverted)

**Router bf16 tile (`INFERNO_ROUTER_HMMA=1`, code `574ef64`/`bdee801`, numbers `6fe9ba3`)**: KLD 0.05491 →
0.05456, wall 6,096.488 → 5,997.545 ms (−98.9 ms, −1.62 %), router 6.37× → 2.42× per layer — **but with
it on `real_layers` fails `RouteDisagreement`** (`loaded.zig:6868`: the bf16 logits pick a different top-10
on some rows than the f32 oracle the test compares against), before the ledger's pre-existing tier red.
Default reverted to ffma (`362d8a1`). **To unblock: the oracle rounds its activation to bf16 the way the
device does** (the lane's own bench says 3,674 of 4,096 rows disagree in top-10 on random data — it knows).

**MoE token-major fragment (`INFERNO_MOE_TOKEN_FRAG=1`, `lane-moe-launches` merged, `96eb0b8`)**: test-moe
identity 0 of 51,200, wall 6,097.563 → 5,987.390 ms (−110.2 ms, −1.81 %), 10× gathered-quantise
redundancy removed — **but with it on `real_head_bands` (chunk 1,024) panics `reached unreachable code`**
(the 16,384-token arm is green; the 1,024 path is not). Default kept off; arena-size test constants updated
for the token-fragment buffers (+65,536 B at 16,384; state +4,096 at 448). **To unblock: find the 1,024
panic in the token-fragment path** (`prepareTokenFragment` / `moe_gather_frag` / `tokenRows` sizing).

**Shipped wall (defaults off): 6,097.499 ms = 2,687 t/s**, gate green except the pre-existing
`real_layers` tier red. With both held arms turned on the wall would be ~5,887 ms ≈ 2,783 t/s.
## 12:30 — the router bf16 tile is SHIPPED as the default (its blocker was the oracle)

The 10:20 block's router paragraph is closed. `RouteDisagreement` was never a kernel finding: the
oracle multiplied the whole f32 residual while the tile rounds its activation once, so it named the
device's chosen precision as a bug. `ref/moe.zig` now carries `RouterOperand` (`f32` | `bf16`),
`exec.Model.routerRunsBf16` is the one predicate both sides ask, and `loaded.Model.routerOperand`
threads it into every oracle route (`routerOracle`, `measureMoEDetails`, `selectedUnion`,
`ref/layer.forward`). `.f32` is what every fixture/f32 gate still passes, so nothing else moved.

| `real_layers`, layer 0, 5 tokens | ffma (`INFERNO_ROUTER_HMMA=0`) | bf16 tile (default) |
|---|---:|---:|
| `RouteDisagreement` | pass | **pass** |
| router logits rel_rms (`runMoeRouted`) | 8.012e-7 | 2.533e-6 |
| layer total rel_rms | 4.449e-3 | 4.462e-3 |
| routed per token (token 0 / token 3) | 1.011e-2 / 8.229e-3 | 1.011e-2 / 8.228e-3 |
| first failure | `:1373` tier red | `:1373` tier red |

The bf16 rounding moves the logits 2.5e-6 and **no expert** on this data, so the arm's cost is
unchanged: **KLD 0.05491 → 0.05456** (margin 0.00077 → 0.00112), wall **6,096.488 → 5,997.545 ms**
(−98.9 ms, −1.62 %, 2,687 → 2,732 t/s), router **6.37× → 2.42×** per layer. Numbers and the gate line:
`.agents/tasks/router-hmma.md` §7.

**Gate (default on):** every step green except the pre-existing `real_layers` tier red at `:1373`
(1.011e-2 > 2.0e-3). `real_head_bands` (82.4 s) and `load_conformance` (38.4 s) pass with the bf16
router on. Gate wall 729.7 s, `buff/cache` 53 GB, load 2.24 before the run.

**Still held: the MoE token-major fragment.** `real_head_bands` at chunk 1,024 panics
`reached unreachable code` with `INFERNO_MOE_TOKEN_FRAG=1`; default stays off until the 1,024 path is
fixed (`prepareTokenFragment` / `moe_gather_frag` / `tokenRows` sizing). The `kernels/moe.zig` lines in
the banked WIP `8c8c4b7` were only the `forward_route` operand argument, not that lane's work.

**Shipped wall: 5,997.545 ms = 2,732 t/s.** With the token fragment on it would be ~5,887 ms ≈ 2,783 t/s.

## 12:30 — the MoE token fragment is the shipped default (the 1,024 panic fixed)

**The panic was a shape, not the chunk.** `prepareTokenFragment` asserts `tokens % moe.mma_rows == 0` because the
token-major plane is addressed in 16-row MMA tiles, and `real_head_bands` runs a **66-token** forward (the 66-row
logits window) before its 512-token one. 66 % 16 = 2, so the assert trapped (`reached unreachable code`) right
after `loaded: tier addresses`, before any product. The same forward traps at every chunk — the 16,384-token arms
were green only because every slice they run is 4,096 tokens — so the brief's "1,024 path" was the fixture's
chunk, and the chunk had nothing to do with it. `launchGatherFragment`'s `source_rows % mma_rows` assert was the
second trap on the same path.

A ragged slice is an ordinary shape, not a fixture shape: a prompt's last chunk is ragged whenever its length is
not a multiple of 16. So `moeRoutedSlab` takes the token-major plane only for `tokens % 16 == 0` and sends a
ragged slice down the per-entry gathered quantise — the arithmetic the arm replaced, unchanged — rather than
rounding the once-a-slice pass over `stream_in` rows the forward never wrote (the two-term quantiser's residual
path asserts on the magnitude it would find there). `07320a3`, default flipped to on
(`INFERNO_MOE_TOKEN_FRAG=0` is the A/B arm).

**Wall, `tools/longwall.sh` (chunk 16,384 / walk 4,096 = 4 slices / context 262,144 / past 49,152), 6 samples +
12 warm-ups, whole box locked, `buff/cache` 59.7 GB:**

| arm | median | p10 | p90 | t/s |
|---|---:|---:|---:|---:|
| control (`INFERNO_MOE_TOKEN_FRAG=0`) | **6,096.634 ms** | 6,096.120 | 6,098.056 | 2,687 |
| on (shipped default) | **5,986.626 ms** | 5,986.186 | 6,002.444 | 2,737 |

**−110.008 ms = −1.80 %**, bands disjoint (on's p90 is 94 ms below the control's p10). The control reproduces the
recorded 6,097.499 ms to 0.9 ms, so this is the same shape and the same tree as the recorded arm. One arm was
thrown away first: `fragon1` voided on `fingerprint-changed: load_average.one 1.670 -> 2.180` — another lane's
process, not this one; its log is in `/tmp/longwall-fragon1.log` and it is not quoted.

**Gate (`tools/gate.sh` under `tools/gpu-lock.sh`, guard bands on, 791 s): green except the pre-existing
`real_layers` red.** `zig fmt`, both core builds, `abi`, `zig build test` (135/135 cpu, 134/137 gpu-support with
3 named skips), `cargo fmt`/`build`/`clippy`/`test --workspace --release`, `load_conformance` 4/4,
**`real_head_bands` pass (81 s, with the arm ON at chunk 1,024 — the arm that used to panic)**, `test-moe` 0 of
51,200 words differing in the fragment-identity test. `real_layers` still fails at `real_layers.rs:1373` with
"the routed product read the wrong expert's bytes (rel_rms 1.011e-2 > 2.0e-3)", the same pre-existing tier red
`router-hmma.md` records — unchanged by this patch, and the gate aborts there before its probe/drift steps, which
is how it already read at 10:20.

**Shipped wall is now 5,986.626 ms = 2,737 t/s** (was 6,097.499 = 2,687).


## 13:20 — both arms merged and shipped; wall 5,896.945 ms = 2,779 t/s

`lane-moe-frag-default` merged (`b5a3ce2`): the ragged-slice fallback (`tokens % mma_rows != 0` →
per-entry quantise, the 66-token logits window was the trap, not the 1,024 chunk) + default on.
Gate on the merged tree (`tools/gate.sh`, 900 s): green except the pre-existing `real_layers.rs:1373`
red (rel_rms 1.011e-2, red before both arms). Confirmation wall, both defaults on, walk 4,096, 6 samples:

```
forward: median 5,896.945 ms  (p10 5,895.960 / p90 5,906.381)   outcome=reported   2,779 t/s
```

Ladder tonight: 7,713.065 → 7,459.127 (hyper geometry) → 7,190.918 (GDN tensor) → 6,296.675 (indexer
tensor) → 6,097.499 (projection head plane) → 5,997.545 (router bf16) → **5,896.945 ms (MoE token
fragment) = 2,117 → 2,779 t/s, −23.5 %**; KLD 0.05490 → 0.05456 (margin 0.00078 → 0.00112).

## 14:50 — the walk depth: **walk 2,048 (N=8) is the optimum, −12.08 %**; the model holds to N=8 and fails past it

Same shipped shape throughout (chunk 16,384, context 262,144, past 49,152, `17/11/9/11`,
`INFERNO_EVICT_POLICY=mass`, `INFERNO_LAYER_COST=1`, 6 samples + 12 warm-up). Three arms plus a
control re-run on the same binary, one engine at a time through `tools/gpu-lock.sh`.
Full numbers: `.agents/tasks/walk-depth-2026-12-15.md`.

| N | walk | wall median | p10 / p90 | t/s | vs shipped 5,465.994 | Σ compute | max (r0) | readback Σ |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 4 | 4,096 | 5,462.556 | 5,461.592 / 5,469.127 | 2,997 | — (control, −0.06 %) | 10,271.5 | 3,646.6 | 6,422.3 |
| **8** | **2,048** | **4,805.787** | 4,805.362 / 4,806.145 | **3,409** | **−12.08 %** | 10,946.3 | 3,762.9 | 6,961.5 |
| 16 | 1,024 | 4,993.635 | 4,991.314 / 4,996.810 | 3,281 | −8.64 % | 13,216.8 | 4,304.2 | 8,401.7 |

Per rank (compute / hop wait ms, cold fetches):

```
N=4   r0 3,646.6 /   70.6  45   r1 2,335.7 / 1,892.7 241   r2 1,935.0 / 2,799.6   0   r3 2,354.2 / 2,990.8 184
N=8   r0 3,762.9 /   82.6  37   r1 2,510.4 / 1,565.2  96   r2 2,144.2 / 2,213.0   0   r3 2,528.7 / 2,160.4  89
N=16  r0 4,304.2 /   88.8  35   r1 3,109.9 / 1,392.3  72   r2 2,742.4 / 1,936.5   0   r3 3,060.2 / 1,819.5  40
```

Arena **1,738,166,272 / 919,597,056 / 510,312,448 B** (401,408 B/token); pool slabs r0..r3
**3,177/3,716/4,011/3,453 → 3,473/4,011/4,307/3,748 → 3,620/4,160/4,455/3,896** (+296 then +443
slabs every rank per halving); cold fetches **470 → 222 → 147** at ≤0.9 ms exposed and 0.51 GB
through the wall rank — the fetch was already ~0 exposed at N=4, so residency bought nothing here.

**Two conclusions.**

1. **The makespan model `wall = Σ/N + (N−1)/N·max` holds to N=8 and fails past it.** With each arm's
   own terms it is accurate to 3 % (+159.7 / +145.0 / +132.3 ms residual), but the terms are
   functions of N: from N=4 to N=8 depth alone is worth −828.2 ms and Σ growth (+674.8, i.e. 84.4
   under the averaging term) plus rank 0's growth (116.3 × 7/8 = 101.8) give back 171 → measured
   −656.8. From N=8 to N=16 depth alone is worth −449.0 ms and Σ growth (+2,270.5 → 141.9) plus max
   growth (541.3 × 15/16 = 507.5) turn it into **+187.8 ms — a loss.** The engine is now priced by
   `max`, and 63 % of every rank's compute is the **MoE route readback**, a per-slice host round
   trip with ~1.7 ms fixed + 7.8 µs/row (33.7 → 17.7 → 10.5 ms a copy at 4,096/2,048/1,024 rows),
   so Σ_readback rises 6,422 → 6,962 → 8,402 ms as slices double.
2. **Walk 2,048 is the optimum on today's tree at −12.08 %** (4,805.787 ms, 3,409 t/s), and walk
   1,024 is +3.9 % behind it on every rank's compute.

**The walk is an env knob in the standard arm, not a code default.** `walk = INFERNO_MICRO_BATCH`
and `microBatchRequest` (`core/src/weights/shard.zig`) returns **0 when unset, so the walk is the
chunk (N=1)**; `tools/longwall.sh` does not set it and every quotable wall passes it explicitly.
"Shipping" walk 2,048 therefore means updating the standard arm command in this file and in
`BACKLOG.md`/`DEVICE-REGIONS.md` where 4,096 is pinned as the shape — no source change, and nothing
was flipped by this lane.

**Not done, and next:** the 232k curve at walk 2,048 (the old-tree figure at walk 4,096 was
1,413 t/s) — skipped because the GDN lane held the lock with `gdn-prep2`. After that, the walk
should be re-asked once the readback is pipelined: with its fixed part removed the same arithmetic
puts the three walks at 5,134 / 4,523 / 4,478 ms, i.e. the knee moves back toward N=16.
