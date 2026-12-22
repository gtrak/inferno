# DESIGN — why inferno stays a simple host-issued launch chain (the "why not" register)

**Status:** design record. No code owed. Written 2026-12-21 on trunk after W19-A2WARM (A2 default ON)
and W18-SERVED5 + the A2 served window.
**Audience:** whoever next proposes a graph / PDL / persistent-kernel / relay / TP rewrite — read this
first, then either cite a changed trigger from §5 or measure the thing afresh.

---

## 0. The result this document defends

With a deliberately simple architecture — one host-issued launch chain per forward, shape-specialised
CUDA kernels, no persistent kernels, no CUDA graph, no TMA, no PDL — we now serve **above basalt's
served prose band** and are within ~1.5–2 ms/token of their raw step:

| | ours (12-21) | basalt (same box, 12-19) |
|---|---:|---:|
| served prose (our B) | **105.02** auto / 105.01 adaptive | 101.8–102.7 |
| served structured | **77.74** auto | 161–184.5 |
| served conv (our A) | **88.99** adaptive | 104.5–121 |
| raw (spec 0) | **55.0** (18.2 ms/token) | 58.7–59.6 served split (16.78–17.03 ms); expert tier 60.4–60.9 |
| prefill, per 16k chunk | **6,006 t/s** (2,728 ms) | served-log interval 4,800–6,144 t/s (IND-1) |
| prefill, whole-prompt avg | **5,127 t/s** at 65.5k | 4,116 median over 310 fresh reads ≥90k |

The remaining decode gaps are not architecture-shaped: structured is drafter acceptance (T 2.58 vs
7.74), raw is ~0.4 ms bytes + ~1 ms launch/gap + ~2.5 ms fragmented in-kernel room (§4 of the
kernel survey), conv is acceptance (T 2.30 vs 3.50).

---

## 1. What our step actually spends (the budget every proposal is priced against)

1-row decode step after A2 (18.21–18.22 ms/token, W19-A2WARM + W18-BASEROOM):

| term | ms | source |
|---|---:|---|
| byte floor (6,369.7 MB @ 474.3 GB/s measured ceiling) | 13.43 | W14-RAWBASE §0 |
| in-kernel room (net 16.42 pre-BASEROOM → ~16.17; 81.8 → ~83 % of ceiling) | ~2.7 | W18-BASEROOM §2 |
| inter-launch gaps (0.652 ms in 900 sub-2 µs transitions + route-readback seam ~0.50 pre-A2 + small seams) | ~1.0 post-A2 (1.49 pre) | W14-RAWBASE §0, A2 |
| host / other | ~0.2–0.4 post-A2 (was ~1.0) | W19-A2WARM |

Tensors=3 verify (B's round): net 24.93 ms against 16.86 floor (67.6 %), 1,208 launches, room +8.08
ms — **fragmented across ten families, largest single family `gemv_q8_rows_shared_f16` ~+0.6 ms**
(W18-VERIFYROOM §2). Nothing there is an architecture-sized hole.

The host runs ahead of the device (W2-E: host 100+ µs ahead per layer; A2 removed the last per-layer
syncs — one end-of-step D2H remains). That is why launch-side mechanisms do not pay: **our step is
device-bound, not launch- or host-bound.**

---

## 2. The rejected mechanisms and their *measured* ceilings

Rule 44 bar: a term is worth building at ~0.38 ms (10 % of the base gap the campaign was launched
against). Everything below was measured on this box against our own tree, not inferred.

### 2.1 CUDA graph capture + replay (and PDL attribute) — closed

| probe | result |
|---|---|
| W13-OMEAS device-bound population (4096×1) | graph saves **+187 ns/node** device turnaround → 0.192 ms/token over 1,027 launches (+28 at 16k×1, +38 at 512×256) |
| W13-RELAY S0a | 460 ns/node device time in a warm 1,661-node graph; host replay 3 µs → ceiling ~0.70 ms, withdrawn; S0c two-stream capture FORK OK |
| W19-GRAPH2 synthetic 1,083-launch population | graph **−0.142** ms, graph+PDL attr **−0.270** ms; entry-level `griddepcontrol` trigger+wait **+0.375 ms worse** |
| W19-GRAPH2 in-situ, A2-on 1-row step | control 18.219 → PDL-attribute arm 18.026 = **Δ −0.193 ms/token** (65-id chain identical) |
| W19-GRAPH2 capture of the real walk | **now capturable**: 317/270/230/270 = 1,087 nodes (1,063 kernel + 24 KV-append memcpy) on all four ranks |

Verdict: **below the 0.38 ms bar by 2×**. In-situ graph/graph+attr replay was lock-blocked; the
synthetic pair and the in-situ attr arm bracket it. The capability exists (capture works on the A2
default) — keep it in the toolbox, do not build on it.

Why it cannot pay more: a graph removes host issue (1,716 ns/launch × 1,083 ≈ 1.9 ms — **already
hidden**, host ahead) and per-node device turnaround (~190 ns/node → 0.19 ms). Our remaining gaps are
(a) 0.652 ms of sub-2 µs transitions whose largest part is not driver turnaround and (b) real kernel
work at 82–95 % of the byte roofline. The biggest seam a graph could ride on (the 0.50 ms route
readback) was removed by A2 — warm — not by the graph.

### 2.2 Persistent kernels + TMA + mbarriers + PDL scopes (basalt's `mid_chain` / `hc_fused` / `pk_moe`) — deferred, not justified

What it would require of us (why it is "weeks", not a kernel change):
1. Execution model: replace the host-issued DAG (1,083–1,208 launches per step, stream-ordered) with
   device-resident one-CTA-per-SM work-queue kernels. Every producer→consumer edge (route table →
   grouped GEMV, MoE combine → residual, GDN serial state chain, KV append, PLE ring) must then be
   enforced in-kernel with mbarriers/fences/atomics — a race is a silent wrong token, not a compile
   error.
2. Dynamic shapes: tokens 1..9, per-token union of experts (top-10 × rows deduped), variable work
   counts and load imbalance (busiest SM sets the step). Today's best kernels are shape-specialised
   (exact rows-3 entries, split grids, `__launch_bounds__` occupancy tuned per shape, rule 37's
   2-block tensor-pipe budget) — every specialisation hardens the persistent queue.
3. Resources/toolchain: registers/smem held for the whole loop, TMA tensor maps built host-side per
   buffer and plumbed through the Zig launcher/plan, mbarrier rings, PDL trigger placement inside
   kernels (W19-GRAPH2 showed the entry-level trigger *costs* +0.375 ms if not placed after the loads).
4. Instruments/gates: `INFERNO_LAYER_GAPS`, `INFERNO_KERNEL_AUDIT`, `event_bracket` all assume
   per-kernel launches; bit-identity tests and KLD arms are per kernel; the plan/exec layer must move
   from "compute args on host, launch" to "write a device descriptor, launch once".
5. **Payoff bound (the decisive fact):** persistent kernels buy launch count and handoff latency, not
   bytes. Our measured launch/gap budget is ~1.0 ms/token post-A2 (0.652 ms transitions + small
   seams). A complete rewrite therefore tops out around **~1–1.5 ms/token** (raw 18.2 → ~17, B 105 →
   ~107) before counting rewrite risk — while the *ordinary* kernel work itemised in
   `BASALT-KERNELS-2026-12-21.md` (§8: small-N int8 MMA dense verify tile 2.0–2.6 ms, GDN 4-row-group
   0.74 ms, hyper bf16 re-tile + norm fold ~1.3 ms, W4A8 rows + combine 0.76 ms) addresses **3.5–4.5
   ms of the 8.0 ms verify room** with no architecture change.

Why basalt's architecture needs it and ours does not: their decode window is **host/ring-latency
bound** — `verify 15.58 = GPU-reach wait 12.19 + per-layer host 1.74 + stage 0.62` (W13-BMEAS; 12.2
ms of a 16.4 ms window is the main card waiting for the host/ring). Their persistent kernels + 225
PDL-aware launches per captured window exist to collapse that handoff latency. Our step has no such
term: the host is ahead, the device is ~83 % of the byte roofline.

Revisit trigger (§5): a post-wins gap census that still shows ≥0.5 ms of launch/handoff idle, or a
chain where a PDL-aware kernel (trigger placed after the loads, prefetch before the wait) is shown to
overlap real memory latency — a **day-scale single-chain probe**, not a rewrite.

### 2.3 PDL-aware kernels (alone) — untried, cheap to probe

We measured only the launch attribute (`CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`) with
kernels unmodified: −0.193 ms in situ. Our kernels do not call
`cudaTriggerProgrammaticLaunchCompletion` early (basalt's `gdn_ab_multi_unrolled` loads its weights
before `pdl_wait`). A one-chain probe is the cheapest way to know if early triggers overlap anything
real on our chains; it is not a rewrite.

### 2.4 Relay, two-stream capture (W13-RELAY) — closed

Token-boundary relay 0.136 ms/token (range 0.129–0.182); hop 0.014–0.027 ms; the 0.70 ms ceiling and
the 1.26 ms relay figure were withdrawn. S0c two-stream capture FORK OK (a graph could hold the
attention module's stream — capability only).

### 2.5 TP4 + EP4 (W12-TP4-INVEST) — shelved

14.5 ms/token (1.4×, not 4×): 96 collectives × 27.8 µs = 2.67 ms, EP critical path +0.48 ms, bytes
6.29 ms. Layer split (per-rank layer ownership) stays.

### 2.6 Kernel fusion folds below the bar (W17-ATTNFOLD, W18-FIXED2, W18-BASEROOM)

- `.attn` residual injection fold: removes all 48 `model_inject{,_bf16}` launches, bit-identical —
  but wall-neutral/slightly slower (k=1 +0.048, k=2 +0.042, k=4 +0.148) after ptxas dropped the shared
  `gemv_q8_rows_shared` 61→48 regs and spilled (fixed with `__launch_bounds__`, 60 regs); residual is the
  tail still carried by `in_proj_qkv`/`in_proj_z`. Rejected; note-only merged.
- `model_cast_f32_bf16` fixed 0.044 ms is instrument-dominated (13 × 2.85 µs bracket = 0.037; real
  ≈0.007). Closed.
- `gemv_q8_rows_shared_f16` L2 prefetch hint: refuted (5.975 → 5.974 µs); the kernel is at 77–92 %
  of 448 GB/s. Closed.
- W17-HYPERDOWN v1 multi-branch entry (210 regs, nine inlined epilogues) regressed +0.163/+0.474 →
  replaced by single-tile entries; lesson: no multi-branch entries in hot kernels.

### 2.7 Arithmetic / model-choice items that were rejected or are open (not architecture)

- `INFERNO_QSA_ATTN_ROWS` (qsa attention rows form): 1-ulp, KLD CI ±, but breaks prompt A's warm loop
  (tok/s 45.9→24.9). Default OFF; revivable only as a bit-identical rows attention.
- A2 cold (miss gate 42.27 cold fetches/token, 64/64 retries): accepted **warm-only** by operator 12-21;
  default ON now; retry snapshot capture kept (rank 0 133.8 µs — no rollback-free correct token exists
  on a miss; dropping it would livelock on cold experts).
- hc8: standalone +0.001613 KLD (full, CI [+0.00076, +0.00245]) / +0.001225 down-only on the f32-dense
  stack. **W19-OPTSET measured the joint budget: with B-RN default ON, B-RN + hc8 `down` = 0.05522
  (+0.00041 vs 0.05482 control, CI [−0.00067,+0.00144]) — 0.00046 inside the 0.05568 bar; B-RN + hc8
  `both` = 0.05622 outside (CI rejects vs control) and slower verify rows 2/3/5.** W19-HC8FLIP served
  the flip: raw/off +2.2 %, B prose flat, **A conv −23 % (88.75→68.28 adaptive, acceptance .867→.667)**, 
  structured adaptive −6 %, verify k=4 +1.07 ms real — hc8-down perturbs the target residual while the
  bf16 MTP draft module stays bf16. **Flip NOT merged; trunk keeps hc8 off** (W20-HC8FIX tests hc8 on the
  draft MTP tensors). Also the **anchor question** (operator decision):
  basalt's default HF pack is DQ6_K at 0.0624 KLD (~9 % faster prose); 0.05568 is their DQ8 bench/served
  pack (IND-1 §). The T=66-prefill/bf16-KV vs their T=3-decode/int8-KV condition difference is ≤ ±0.001
  by their own paired ablations.
- KV bf16 (default) vs fp16/int8: stayed bf16; revisit if long-context serving is the target.
- Single-model engine (no adapter seam): revisit before model #2 (design debt: descriptor-driven plan +
  generic layer walk + per-kind kernel dispatch; near-relative model = days, new family = weeks).

---

## 3. Why the simple architecture is this close (the positive story)

1. **Bytes first.** Every family was priced as bytes / 474.3 GB/s; the heavy kernels sit at 82–96 % of
   the ceiling after shape work (`gemv_q8_rows_shared_m3`, `gemv_nvfp4_*_rows`, `ew_hyper_up_*_streams4`,
   `gemv_q8_shared_accum`). The 2.7 ms of remaining room is fragmented, not structural.
2. **Shape-specialised small kernels with spill/occupancy discipline** — exact rows-3 entries,
   `__launch_bounds__` (the `gdn_decode_reg_state_rows` 660 B/thread spill fix = −0.284 ms; the
   `ew_hyper_up_bf16_streams4` 80→48 regs = −0.251 ms/token), split grids bounded by `rows_split_max_n`.
3. **Per-layer decisions from 48 measured rows** — layer split/placement, residency budget, (open:
   per-layer precision) — the granularity thesis basalt's seam does not express.
4. **Warm-only assumptions** (operator, 12-21) — A2 default ON: −0.435 ms/token, no per-layer syncs.
5. **Speculative decoding built on the same simple chain** — MTP module draft, adaptive depth,
   suffix drafter for structured.

---

## 4. Decision register (one line each)

| mechanism | status | measured ceiling | trigger to revisit |
|---|---|---|---|
| CUDA graph (+PDL attr) | **closed**; capability kept (walk graph capturable, 1,087 nodes) | −0.193 in situ; synthetic −0.142/−0.270; W13 0.192 | host/ring latency exposed ≥0.38 ms, or step becomes host-bound |
| PDL-aware kernels (early trigger) | untried, cheap probe | launch attr alone −0.193; entry trigger +0.375 worse | a chain where prefetch-before-wait overlaps real latency |
| persistent kernels / TMA / mbarrier queues | **deferred** | bounded ~1–1.5 ms by gap census; ordinary kernel room 3.5–4.5 ms is larger | post-wins gap census ≥0.5 ms of launch/handoff idle |
| relay / two-stream capture | closed | relay 0.136 ms | — |
| TP4 + EP4 | shelved | 14.5 ms/token (1.4×) | — |
| kernel fusion folds (<0.38 each) | measured & rejected (ATTNFOLD, FIXED2, BASEROOM prefetch) | +0.04 / refuted | never (below bar) |
| qsa attention rows form | default OFF | 1-ulp, breaks warm loop | bit-identical rows attention |
| A2 cold-miss handling | warm-only default ON | −0.435 ms/token warm | cold serving target |
| hc8 / quality frontier | **measured — W19-OPTSET: B-RN + hc8 `down` = 0.05522 inside the bar; W19-HC8FLIP served it and did not merge (A −23 % via draft acceptance); trunk keeps hc8 OFF** | +0.0012–0.0016 KLD standalone; path-dependent with B-RN | W20-HC8FIX: hc8 on the draft MTP tensors / rows-5 penalty; anchor decision |
| KV fp16/int8 | closed (bf16) | — | long-context target |
| model adapter seam | deferred | — | before model #2 |

---

## 5. Revisit triggers (what would reopen a closed row)

1. A fresh gap census on the then-current tree showing **≥ 0.38 ms** in the mechanism's term (rule 44
   is re-priced against the current gap, not the 12-20 gap).
2. The step becoming **host/ring-bound** (e.g. host term > 1 ms) — graphs/PDL/persistent kernels pay
   only there.
3. Device time reaching the byte floor (> 92–95 % of 474.3 GB/s): the remaining time is then launch or
   handoff, not bytes.
4. A measured single-chain PDL probe showing real overlap.
5. A new target regime (long context, concurrency, cold serving, a second model).

## 6. Sources

W14-RAWBASE (`w14-rawbase-2026-12-20.md`) · W18-BASEROOM · W18-VERIFYROOM · W16-VERIFYFORM ·
W17-VERIFYFIXED · W17-HYPERDOWN · W17-ATTNFOLD · W18-FIXED2 · W19-A2WARM · W19-GRAPH2 ·
W19-KERNELSURVEY (`BASALT-KERNELS-2026-12-21.md`) · W13-OMEAS · W13-RELAY · W13-GAP-CENSUS ·
W13-A2 · W14-A2ROWS · W12-TP4-INVEST · W18-SERVED5 · W13-BMEAS · INDEPENDENT-COMPARE-2026-12-17 ·
COMPONENT-VS-BASALT-2026-12-19 · `REFUTED.md`.
