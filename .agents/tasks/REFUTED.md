# REFUTED — the negative-results register (why an arm did not pay)

One row per rejected, nil, or blocked mechanism: what was tried, what it was expected to buy,
what it measured, **the mechanism-level reason**, and whether it is closed or revivable.
Every row points at the lane note that carries the numbers. If you are about to build something
in this list, read its row first — and if you refute something new, add it here in the same commit
as the note.

Notation: Δverify = ctl→arm on `mtp_verify`; ΔR = ms/round on the served prompt; KLD = T=66
100-chunk `qualitygate` unless stated; "nil" = inside the box's ±0.2–0.3 ms wall spread.

## Quality / arithmetic (KLD arms)

| arm | expected | measured | why (mechanism) | status | note |
|---|---|---|---|---|---|
| hc8 per-32 full (W11-HC8) | cheaper hyper, ≤ bar | T=1 +0.002009, T=66 0.05643 (+0.001613) | error is in the **operands**, not the mirror (mirror exonerated by W11-HC8's T=1 vs T=66) | closed — no dense buy-back with net-positive bytes affords hc8/32 | `w11-hc8-2026-12-18.md`, `w13-buy-2026-12-19.md` |
| hc8 down-only / up-only (W12-BUYBACK) | recover hc8 within bar | down 0.05604 (+0.00122, 0.00036 over); up 0.05695 (+0.00213) | up-only costs more than full; down-only still outside the bar | closed | `w12-buyback-2026-12-18.md` |
| hc8-both + two-term everywhere (W13-HC8TWO) | basalt's two-term pays for hc8 | 0.05667 — worse than hc8-both | two-term costs ~0 ms in decode and does not reduce the KLD; the "two-term buys hc8" hypothesis is refuted | closed | `w13-hc8two-2026-12-19.md` |
| dense per-16 f16 scales, old W11-Q8S arm | cheaper dense | T=66 0.05609 (+0.00127) | the cost was a **coherent** block rescale (k=0.0250/E = 745× dense incoherent): codes rounded against the f32 grid while the stored scale narrowed to f16 | superseded by **B-RN** (round codes against the stored f16 scale; accepted at parity under the CI rule) | `w13-buy-2026-12-19.md` |
| dense per-16 f16 as built (after B-RN correction) | byte-neutral lever | net **+0.00086** cost (coherent +0.00127 − 0.00041) | no net-positive-byte dense buy-back left | closed | `w13-buy-2026-12-19.md` |
| 1-block +1 ulp / 7-mantissa placebos (W13-PLACEBO) | find the KLD floor | P1 +0.00032 (0.05514), P2 +0.00076 (0.05558) | **no hard floor**: BF16 activation rounding saturates (~+0.001447 common mode across 5 arms); T=66 carries irreducible chunk noise SE ≈ 0.00041 | closed — use the paired noise-aware CI rule for all future KLD arms | `w13-placebo-2026-12-19.md` |
| KV fp16 | — | — | verdict: stay bf16; env-gated default off | closed | `NIGHT-LEDGER` 12-18 |
| TP4 + EP4 (W12-TP4-INVEST) | 4× | ≈14.5 ms/token (1.4× not 4×) | topology/comm; shelved until a layer-split win | shelved | `w12-tp4-*` / ledger |

## Verify / rows-form kernels (the W16–W17 campaign against B's −1.23 ms)

| arm | expected | measured | why (mechanism) | status | note |
|---|---|---|---|---|---|
| split grid for the shared expert's gate/up pair (W16-PAIRSPLIT) | −0.4…−0.5 ms | engine rank-0 −0.024 ms; wall nil | the pair is **n=640 × k=2,560** (not 2,560²): 120 blocks at 3 rows, no 1.7× underfill; kernel itself wins 1.13–1.20× | merged (harmless), nil; weight-once band refuted at this shape (25.4 vs 18.35 µs) | `w16-pairsplit-2026-12-20.md` |
| qsa_attention via `attn_prefill_rows` (W16-QSAATTN, `INFERNO_QSA_ATTN_ROWS`, default OFF) | −0.6 ms | kernel 4.7× (0.14→0.03 ms), but fixed-id walls flat/slower; `mtp_measure` k=2 tok/s 45.95→24.88 | **1-ulp arithmetic** (fp16 P tile + MMA order + tiled softmax): flips ids, which breaks prompt A's degenerate warm loop → cold fetches. KLD at `--kld-t 3` Δ+0.001584 (CI [−0.00063, +0.00392]); `mtp_verify` ids RED k=1/2/3 | closed (default OFF); revivable only as a **bit-identical** rows attention | `w16-qsaattn-2026-12-20.md` |
| `.attn` residual injection fold (W17-ATTNFOLD) | −0.17 ms, −48 launches | launches 1393→1345, `hyper_write` 0.170→0.000 ms; Δverify k=1 +0.048, k=2 +0.042, k=4 +0.148 | **ptxas spill**: adding the tail dropped `gemv_q8_rows_shared{,_f16}` 61→48 regs and spilled 12/8 B in the accumulation loop; `__launch_bounds__(…,4)` restored 60 regs/0 spills; residual +0.04 is the tail still carried by `in_proj_qkv`/`in_proj_z` | rejected (note merged, code not) | `w17-attnfold-2026-12-20.md` |
| `gemv_bf16_rows` grid 3→12 blocks (W14-RAWBASE) | −0.11…−0.16 ms | flat in situ: 7.00→6.91 µs/launch (−0.003 ms/token) | kernel is per-warp load-latency bound at 70 GB/s (24 warps, each a 40-iteration k-strided chain), not block-starved | closed — attribution withdrawn | `w14-rawbase-2026-12-20.md` |
| `.attn` residual injection priced-not-taken (W16-VERIFYFORM §7) | −0.17 ms | see ATTNFOLD | below rule-44 alone; then tried and lost | superseded by W17-ATTNFOLD | `w16-verifyform-2026-12-20.md` |
| A2 no-sync device route (`INFERNO_ROUTE_SPECULATIVE`, default OFF) | −0.9473 ms | warm-resident only; **miss gate FAILS: 42.27 cold fetches/token** on fresh prompts | a miss falls back to an eager route + rollback (20–29 ms a round); warm-only | default OFF; revivable if miss rate is engineered down | `w13-a2-2026-12-19.md` |
| A2 extended to rows (W14-A2ROWS) | — | parity (Δverify k=1 −0.224, k=2 +0.001, k=4 +0.145); miss gate 46.56 cold fetches/token | same as A2 | default OFF | `w14-a2rows-2026-12-20.md` |
| GDN rows shadow / last-row restore (W15-GDNROW) | shadow 0.07 ms/row | prediction refuted: ~0.27 ms/row is **serial recurrence** (3 barriers + gate norm/row); landed only the last-row restore-capture cut (−0.244/−0.434/+0.017) | the recurrence is the floor, not the capture | landed (partial) | `w15-gdnrow-2026-12-20.md` |
| shared band for the rows form; rows-a-lane on small n (W16-ATTNROW) | — | worse at every row count; 10 blocks | refuted arms kept as negative evidence | closed | `w16-attnrow-2026-12-20.md` |
| hyper `down` rows (W17-HYPERDOWN) | 0.407 ms | family k=2 −0.253 (24.4→21.8 µs/launch), k=4 −0.335; **wall k=2 only −0.072**, k=4 −0.410/−0.318 | row growth is **activation-row re-read** (row-0 diagnostic flat ~17 µs); grouped 3-rows-a-warp fixes the kernel, but at k=2 exposed host/gap absorbs part of it (unresolved). v1 multi-branch entry (210 regs, 9 inlined epilogues) regressed +0.163/+0.474 (2.8–3.5 µs/launch entry cost + cold code) → v2 single-tile entries rows3/rows5 | merged (small win); stops at rule 44 (~0.2 ms addressable) | `w17-hyperdown-2026-12-20.md` |
| `moe_route_resolve` rows union build (W18-FIXED2) | fixed +0.180 ms (48 launches) | family rows 2 0.433→0.335 (−0.098), rows 3 0.513→0.355 (−0.158); clean verify forward tokens=3: resolver 0.371→0.180 (**−0.191**; 4.88→0.90 µs/launch net), whole device −0.150; Δverify k=1 **−0.177**, k=2 **−0.002**, k=4 **−0.467** (pair means) | fixed cost was the per-`j` runtime `top_k` division/modulo inside the rank loop + two more O(N²) scans in one warp. Row-major pairs give `(token,slot)` order = index order: rank predicate `other < id || (other == id && j < i)`, leader/count merged into the same scan, `s_rank`/`s_start`/`s_count` removed (smem 3024→1296 B), one barrier fewer; 36 regs 0 spills. Bit-identical | **fixed, merged** (`0ab8398`, test `8610c6f`); B 100.35→100.43 measured wall-pair plane, ~100.9 on the clean-verify device plane; k=2 wall unresolved (null-pair spread ±0.16 ms vs −0.150 device) | `w18-fixed2-2026-12-20.md` |
| `gemv_q8_rows_shared_f16` L2 prefetch hint (W18-FIXED2) | fixed +0.113 ms (108 launches); hint expected ~5–10 % | family rows 3: 5.975→5.974 (**−0.001 ms**); qsplit shared 1.056→1.049; ptxas 61 regs 0 spills unchanged; shared-band bit-identity 10/10 PASS | the shared-band kernel lacks the 1-row kernel's two `CCTL.E.PF2` hints, but adding them changes nothing: the kernel is at ~411 GB/s at rows 1 (92 % of 448) / ~344 at rows 3 (77 %), not L2-latency bound. The +1.19 µs/launch intercept is the 9-accumulator guard/register shape (61 vs 38 regs); only single-entry per-row specialisation remains, ceiling the +0.113 fixed item | refuted (hint reverted) | `w18-fixed2-2026-12-20.md` §5 |
| `model_cast_f32_bf16` fixed +0.044 (W16-VERIFYFORM §2 / W18-FIXED2) | — | 13 launches at rows 2/3: 0.046 / 0.044 ms bracketed (rows 1: 0.004, 1 launch) | 13 × 2.85 µs event bracket = 0.037 ms of the 0.044; kernel 26 regs 0 spills, ~0.6–0.7 µs/launch → real device ~0.007 ms (0.02 % of the wall) | closed — instrument-dominated, not addressable | `w18-fixed2-2026-12-20.md` §1 |

## Raw decode / launches / graph

| arm | expected | measured | why (mechanism) | status | note |
|---|---|---|---|---|---|
| relay / captured graph (W13-RELAY) | −0.70 ms ceiling | relay 0.136 ms; graph S0a host-bound; arena +0.007 ms | the ceiling was withdrawn; two-stream capture FORK OK only | not built | `w13-relay-*` |
| dense Q8 GEMV family (K2) | 1.25× | 7.99 ms/token = 31.9 %, **86.4 % of the 474.3 GB/s read ceiling** | the ceiling bounds any bit-identical change; 1.25× withdrawn | closed | ledger 13:45 |
| GDN stage-D fusion | 0.974× (negative) | — | — | closed | ledger 05:00 |
| MoE store hint | — | 1.0069× (< 1.03 bar) | refuted | closed | ledger 05:00 |
| K2's banked Q8 arms re-tested (W4-C) | — | both re-refuted | — | closed | ledger 20:20 |
| graph / relay ceiling | 0.70 ms | withdrawn | — | closed | ledger |

## Speculation / chooser / drafter

| arm | expected | measured | why (mechanism) | status | note |
|---|---|---|---|---|---|
| fixed k=4 / k=8 (W13-SPEC, W15-SERVED) | — | k=8 52.09/51.54/37.45 t/s; k=4 65.17/64.72/56.69 | acceptance falls faster than T rises; extra row costs 4.79 ms | closed | `w13-spec-2026-12-19.md`, `w15-served-2026-12-20.md` |
| adaptive depth recalibration (W13-KDEPTH) | deeper | would make it **shallower** — no retune | cost model already at the measured frontier | closed | `w13-kdepth-2026-12-19.md` |
| structured suffix drafter (W15-STRUCTDRAFT) | +10 % | auto structured 67.90; n-gram ceiling ~72 t/s on this prompt | the prompt's boilerplate gaps are 1–3 ids and dates/amounts change per row (13/19 rounds no repeated trailing trigram); agreement bound in `SuffixDrafter::propose` | landed (bound); structured vs basalt (161–184) needs a better drafter | `w15-structdraft-2026-12-20.md` |
| `.attn` injection fold re-priced at rows≥2 | — | — | — | — | — |
| `moe_route_resolve` fixed 0.180 (W16-VERIFYFORM) | — | **fixed by W18-FIXED2** (see Verify table) | — | superseded | `w18-fixed2-2026-12-20.md` |
| `gdn_decode_reg_state_rows` fixed 0.243 (W17-VERIFYFIXED) | 0.243 ms fixed | **solved: Δverify k=2 −0.284 ms** (k=1 −0.286, k=4 −0.483) | the fixed cost was **ptxas spills**: 254 regs, 660 B spill stores + 660 B loads/thread (final store repeated the load index → CSE'd 128 64-bit addresses hoisted to local memory). Walking `state_dst` by `v_head` → 168 regs, 0 spills | merged (`262e282`); B crosses 100 in projection (100.16) | `w17-verifyfixed-2026-12-20.md` |
| first-forward `barrier_timeout` (W15-SERVED) | — | startup race; **not** a regression | a real warm-up (perfbench 6×64 steps; `--samples 1` is refused) makes 5/5 starts green | instrument note | `w15-served-2026-12-20.md`, `w16-served2-2026-12-20.md` §4 |
| W16-VERIFYFORM projections vs served | — | projected −1.743, delivered −1.42/−1.60/−1.37 (84 %) | paired Δverify sums over-count ~0.28 ms ≈ box spread; use served windows for go/no-go | calibration note | `w16-served2-2026-12-20.md` §2.4 |
| draft-loop exposed overhead 0.27-0.37 ms/step (W17-DRAFTLOOP) | −0.55 ms/round | **refuted by attribution**: `D(k) = 0.70 + 1.13k` ms; B's 2.81 ms/round = 0.70 advance + 1.875 x 1.13 sampled steps (2.875 module passes), and 1.50 ms/step was `2.81/1.875`. Module 0.681 ms = sum of 44 kernel times (no gaps); host issue 75 us total, hidden; qsplit/o_proj/grouped MoE already 412-444 GB/s at the 448 ceiling; band 0.439 = lm_head 0.382 at 99 % roof + 0.058 overhead | closed — landed only the advance's dead final mixer+cast (−0.048 ms/round measured by probe); largest remaining bit-identical pool <0.15 ms/round, no 0.38 item; B 99.18 -> 99.34, does not cross 100 | `w17-draftloop-2026-12-20.md` |
| "first round after prefill fails its second draft for a drafter-state reason" (W17-FIRSTDRAFT) | −0.24 ms/round or +0.024 T via six first-round p2 stands | **round 0 accepts both drafts**; the six fixed k=2 B p2 misses are **round 1** (`" will"` → draft `" proceed"`, target `" strictly"`). Teacher-forced MTP with the true target `h_32` also fails: engine decode `h_32` → `":"`, engine prefill `h_32` → `" apply"`, fp32 oracle on the dumped prefill `h_32` → `":"` | genuine MTP-head miss on a content token, no state defect; and the 24-token budget still needs 8 rounds so `T_stream` stays 2.875 even if the draft stood | closed — no code change | `w17-firstdraft-2026-12-20.md` |
