# W17-DRAFTLOOP attribution (trunk aa031cb, 2026-12-21 03:27–03:50 UTC)

Evidence: `prediction.md` (written before the lock), `measure1b.sh`, clean
`mtp_measure` / `mtp_draft` logs (`b_k1.txt`, `b_k2.txt`, `a_k1.txt`, `a_k2.txt`,
`b_ad.txt`, `draft_b_k1.txt`), `audit.txt` + `audit_b_k2.log.gz` (temporary
`kernel_audit.beginStep(1)/endStep(1)` bracket around the tail module in
`loaded.draftStep`, source reverted after the build; `audit.patch` in this
directory).

## 0. The brief's 1.50 ms/step is a division error

W16-SERVED2's `draft/rd 2.81 ms` is a **round** containing `k + 1` module
passes: one `draft_advance` (module only, no band) plus `k` sampled
`draft_step`s (module + band). B adaptive's trace is 1 k=1 + 7 k=2 rounds in 8,
i.e. mean depth 1.875 and **2.875 module passes + 1.875 bands a round**.

The standalone step is **1.12 ms** (`mtp_draft`, prompt B: module timer 0.18 +
band timer 0.93 = 1.11; the timers split differently than W14-DRAFT2's
0.40 + 0.74 because the module host path is now far shorter than its GPU work,
so the band's start-of-band stream sync holds the module's GPU remainder).
With module GPU `g = 0.681 ms` and band `b = 0.439 ms`:

* advance wall = `g + upload` = **0.70 ms**;
* sampled step wall = `g + b` = **1.13 ms**;
* a k-draft round = `0.70 + 1.13 k` ms -> k=1 1.83, k=2 2.96;
* B adaptive = `0.70 + 1.875 x 1.13 = 2.82 ms/round` (measured 2.81).

`2.81 / 1.875 = 1.50` divided by the mean depth instead of the pass count
(2.875) / did not split out the 0.70 ms advance. **There is no 0.27–0.37 ms
per-pass exposed overhead.** The whole-round host residual is ~0.12 ms/round
(W16-SERVED2's `R - draft - verify`), and inside the step the host is entirely
hidden behind the module GPU.

## 1. Current measurements

`mtp_measure`, prompt B/A, `INFERNO_MTP_BURST=64 INFERNO_MTP_WARM=32`, fresh
process per arm, clean trunk binary (sha256 `8d6efbba…`):

| run | rounds | passes/rd | draft/rd | Δ (k2-k1) | advance (2D1-D2) | per-pass step | verify/rd |
|---|---:|---:|---:|---:|---:|---:|---:|
| B k=1 | 36 | 2 | 1.94 ms | — | — | — | 171.1 (fetch-inflated) |
| B k=2 | 28 | 3 | 3.16 ms | 1.22 | 0.72 | 1.22 | 149.0 (fetch-inflated) |
| A k=1 | 37 | 2 | 1.89 ms | — | — | — | 44.4 |
| A k=2 | 21 | 3 | 3.00 ms | 1.11 | 0.78 | 1.11 | 107.6 (fetch-inflated) |
| B adaptive (`SERVED`, max2) | 36 | 2 | 1.91 ms | — | — | — | 149.3 |

`mtp_measure`'s verify/round and round wall are **not quotable**: the 64-token
walk re-fetches cold experts from mmap (W13-DRAFTFP8 §4 trap), so the verify
medians are 100–170 ms and round walls 104–165 ms; only the draft term (whose
module has all 512 experts resident) is insulated. Prompt B at 64 tokens also
has draft acceptance 0.75/0.71 (13 refills in 28 rounds), so the adaptive arm
locks at k=1 (`alpha1` trained down during warm-up and untested at k=1); fixed
k=1/k=2 is the valid proxy.

`mtp_draft` prompt B k=1/k=2: **step median 1.12 ms** (tail rank timer:
module 0.18 + band 0.93; peers print band 1.12). Total reproduces W14-DRAFT2's
1.13 within 0.01 ms.

## 2. Module GPU pass: 0.681 ms, 44 launches, sum of kernels = wall

The audit recorded **44 launches, 100 % coverage**, 0.7623 ms device-event sum.
Each launch's event pair adds ~1.85 us (calibrated against the clean module
g = step 1.12 - band 0.439 = 0.681 ms; 44 x 1.85 us = 81 us -> 0.681 ms). There
are **no inter-kernel gaps**: true kernel sum (0.681) equals the module wall
(0.681). Host launch issue is only **75 us** for the whole pass (1718 ns a
launch, `kernel_audit_host`), fully hidden; the module timer (0.18 ms) holds the
two blocking uploads (`embedding_rows`, `positions`) and issue, and ends long
before the GPU.

Per-launch true times (recorded - 1.85 us; order = `audit.txt`):

| phase / launch | grid | true us | bytes MB | GB/s | floor us (448 GB/s) |
|---|---|---:|---:|---:|---:|
| **front** `moe_convert_f32` | 10 | 1.7 | 0.04 | — | — |
| `ew_rmsnorm_grouped` (embed) | 1 | 5.0 | 0.04 | — | — |
| `moe_dense_f32_gemm_row_staged` fc_embedding | 320 | 36.1 | 13.1 | 363 | 29.2 |
| `ew_rmsnorm_grouped` (hidden) | 1 | 4.5 | 0.08 | — | — |
| `moe_dense_f32_gemm_row_rows` fc_hidden (4 streams) | 320 | 42.8 | 13.1 | 306 | 29.2 |
| `model_inject` | 40 | 0.1 | 0.02 | — | — |
| **attention phase** hyper attn norm | 4 | 3.3 | 0.04 | — | — |
| hyper attn down | 324 | 29.1* | 6.55 | 225* | 14.6 |
| hyper attn up | 640 | 24.1* | 6.55 | 272* | 14.6 |
| **`ple_project_bf16_qsplit` q_proj** | 1536 | **141.8** | 62.9 | **444** | 140.4 |
| `moe_dense_f32_gemm_row_staged` k_proj | 64 | 8.2 | 2.62 | 320 | 5.9 |
| `…_staged` v_proj | 64 | 9.4 | 2.62 | 279 | 5.9 |
| `ew_rmsnorm_grouped_pair` | 26 | 2.9 | 0.03 | — | — |
| `model_cast_f32_bf16` (v cast) | 2 | 1.2 | 0.01 | — | — |
| `rope_apply_rotary_pair` | 4 | 2.3 | 0.02 | — | — |
| `indexer_project_staged` | 80 | 10.5 | 2.62 | 250 | 5.9 |
| `indexer_norm_rope_q_append_key` | 1x5 | 1.7 | 0.01 | — | — |
| `indexer_pool_blocks` | 1 | 3.9 | — | — | — |
| `indexer_block_scores_tc` | 1 | 1.9 | — | — | — |
| `indexer_group_topk` | 1 | 5.9 | — | — | — |
| `indexer_expand` | 1 | 1.7 | — | — | — |
| `model_gather_key_value_bf16` | 88 | 2.3 | 0.18 | — | — |
| `attn_prefill_row` | 6 | **18.1** | 0.18 | — | — |
| `model_sigmoid_mul_bf16` | 24 | 1.6 | 0.02 | — | — |
| **`ple_project_bf16_rows` o_proj** | 320 | **71.5** | 31.5 | **440** | 70.3 |
| **MoE phase** hyper mlp norm | 4 | 1.7 | 0.04 | — | — |
| hyper mlp down | 324 | 16.1 | 6.55 | 407 | 14.6 |
| hyper mlp up | 640 | 18.1 | 6.55 | 362 | 14.6 |
| `moe_router_row_topk` | 64 | 12.0 | 2.62 | 218 | 5.9 |
| `…_staged` shared gate | 80 | 10.0 | 3.28 | 328 | 7.3 |
| `…_staged` shared up | 80 | 10.0 | 3.28 | 328 | 7.3 |
| `moe_silu_mul` | 3 | 1.7 | 0.002 | — | — |
| `…_row_rows` shared down | 320 | 12.0 | 3.28 | 273 | 7.3 |
| `model_cast_f32_bf16` x_bf16 | 10 | 1.7 | 0.02 | — | — |
| `gemv_fp8_blockwise_route_resolve` | 1 | 1.7 | 0.01 | — | — |
| **`gemv_fp8_blockwise_grouped_gate_up_rows`** | 10x10 | **79.7** | 32.8 | **412** | 73.2 |
| **`gemv_fp8_blockwise_grouped_rows`** | 20x10 | **38.7** | 16.4 | **424** | 36.6 |
| `model_moe_combine` | 1x10 | 3.9 | 0.02 | — | — |
| `model_inject` | 40 | 1.7 | 0.02 | — | — |
| **mixer/cast** hyper mixer norm | 4 | 2.3 | 0.04 | — | — |
| hyper mixer down | 320 | 16.1 | 6.55 | 407 | 14.6 |
| hyper mixer up | 640 | 18.1 | 6.55 | 362 | 14.6 |
| `model_cast_f32_bf16` sample | 10 | 1.7 | 0.02 | — | — |

`*` the first hyperMix (attn) in the audited pass ran slow (down 29.1, up 24.1;
later blocks 16.1 / 18.1). Phase sums with the 29.1/24.1 first block: front
90.2 us, attention phase 341.2 us, MoE phase 209.2 us, mixer/cast 40.0 us =
**680.7 us**. Earlier W14-DRAFT2 spans (after DRAFT2) were front 90.6, attention
~341, MoE 214, mixer 41 — the same decomposition to 1 %.

**Reading**: the four bandwidth-heavy projection/MoE kernels are already at
**412–444 GB/s** (96–99 % of the measured 448 GB/s read ceiling and 97–104 % of
the 427 probe floor): qsplit 141.8 us, o_proj 71.5, grouped gate/up 79.7,
grouped rows 38.7 = 331.7 us of the 680.7. The remaining 349 us is:
hyperMix 3 x ~43 us = ~130 us (39.3 MB; the up kernel runs 362 GB/s, down
407; W10-BASE-GAP measured the in-situ floor gap 4-5 us a launch vs isolated),
staged/row dense BF16 128 us (41.3 MB; fc_hidden 306 GB/s, small shapes
250-330), indexer cluster 25.5 us (6 launches for 2.62 MB, 4 of them grid
1x1x1), attention cluster 28.5 us (attn_prefill_row 18.1 + gather 2.3 +
rope/norm/cast/sigmoid), router 12.0 us (2.62 MB), misc fixed ~25 us.

## 3. Band: 0.439 ms a sampled step (code unchanged since W14-DRAFT2)

From the clean step minus module (1.12 - 0.681 = 0.439 ms); W14-DRAFT2's
host-lap decomposition of the same code (unchanged since `25dce60`):
`argmax_dl` (lm_head q8 band GEMV + argmax + 2 D2H) **381.6 us at 99 % of the
memory roofline** (159.2 MB a rank at 418 GB/s), barrier2 36.9 us, head+argmax
launch issue 18.3 us, barrier1 2.3 us, reduce 0.1 us. Only ~58 us a band
(0.11 ms/round at 1.875 bands) is not the head read itself.

## 4. Candidate prices (bit-identical)

| candidate | estimated true saving | ΔR/round (B, 2.875 passes / 1.875 bands) |
|---|---:|---:|
| **landed**: advance's dead final mixer + sample cast (3 hyperMix kernels + cast; `out_token == null` never reads `state.mixed`/`stream_bf16`) | 38-48 us/advance | **0.048 ms** (probe measured: ctl 1.8210/1.8175 vs arm 1.7695/1.7731 ms, Δ −0.0515/−0.0444) |
| indexer 4 one-block launches fused (pool 3.9 + block_scores 1.9 + group_topk 5.9 + expand 1.7; plus project untouched) | ≤10-15 us/pass | 0.03-0.04 ms |
| hyper up in-situ 18.1 vs 16.2 isolated (3 calls) | ≤6 us/pass | ≤0.017 ms |
| fc_hidden row-rows 42.8 vs fc_embedding staged 36.1 (same 13.1 MB) | ~5-7 us/pass | ~0.015-0.02 ms |
| band barrier2 + launch issue (the lm_head read is at floor) | ≤58 us/band | ≤0.11 ms (barrier2 realistic half ~0.04) |
| blocking uploads (embed 5-7 us + positions 8-10 us a pass) | ≤15 us/pass, mostly hidden | ≤0.04 ms |
| unroll/ILP of `ple_project_bf16_qsplit` / o_proj | **0** — 444/440 GB/s already at 448 ceiling | 0 |

**No single bit-identical item clears ~0.38 ms/round.** The only two clean
single items are the advance dead-mixer skip (~0.038-0.048 ms/round; landed,
measured -0.048 ms/round by the isolated advance+step probe) and the band's
non-head ~0.04-0.05 realistic; the rest are sub-0.02 ms kernel micro-gains
(rule 44 hill-climbs). The whole draft term's excess over pure roofline is
148 us/pass module + 58 us/band; the big projections are already at floor, so
the separable excess is fixed small-kernel cost and hyperMix launch ramps, not
a 0.38 ms term. Projected B: brief's 98.4 -> 98.56; the trunk served window's
99.18 t/s (R 28.99 ms) -> 99.34 t/s (R 28.94 ms); still 0.19 ms/round short of
28.75. Does not cross 100.


## 5. Landed (advance dead-mixer skip) and probe

Code: `exec.Model.draftStep(token, sample_row)`; `loaded.draftStep` passes
`out_token != null`; the final `launchHyperMixBf16` + `model_cast_f32_bf16` are
inside `if (sample_row)`. On the advance `sample_row == false`, the mixer's
`state.mixed` / `state.stream_bf16` outputs are overwritten by the next chained
step's embedding upload before any read; the draft KV row and `scratch.h` copy
are still written.

Probe (`host/tests/mtp_draft.rs` temporary `INFERNO_MTP_PROBE=1` patch, saved as
`probe.patch`, reverted before commit; two interleaved ctl/arm pairs at prompt A
k=1, n=23 counted positions each, one `draft_advance` + one `draft_step` from a
drained stream):

| pair | ctl median | arm median | Δ | ctl min..max | arm min..max |
|---:|---:|---:|---:|---|---|
| 1 | 1.8210 ms | 1.7695 ms | **−0.0515** | 1.7966..1.8481 | 1.7545..1.7958 |
| 2 | 1.8175 ms | 1.7731 ms | **−0.0444** | 1.8022..1.8328 | 1.7507..1.7927 |

Every arm sample is below every control sample. One advance per round at every
depth → **ΔR = −0.048 ms/round**. On the trunk served window B adaptive
99.18 t/s (R 28.99) → **99.34 t/s (R 28.94)**; on the brief's 98.4 projection →
98.56; still short of 100.
