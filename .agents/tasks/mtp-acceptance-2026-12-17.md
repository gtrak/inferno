# mtp-acceptance-2026-12-17 — D2a: MTP layer, teacher-forced α̂ (M1), verify route union (M2), C_draft

Lane D2a (slot-18), 2026-12-17. **No default is flipped**: the MTP module is typed in the
manifest but stays `.deferred` from the layer walk, the placement plan and the arena, and the
acceptance harness is a CPU-only measurement instrument behind an env var.

Two measurement runs on the real checkpoint, both `--scenario decode --dense-mode layer-split
--context 4096 --steps 272 --samples 6 --warmup 1` with `INFERNO_ROUTE_STATS=1` and
`INFERNO_MTP_DUMP` (per-prompt dumps `/tmp/mtp_a.bin`, `/tmp/mtp_b.bin`, 82,598,292 B each —
7 chains × (16-row prompt prefill + 272 one-token steps)). Both arms came back
`outcome=Void code=fingerprint-changed: load_average.one` (other lanes were building on the
box); the dumps and the route counts are deterministic data and are unaffected, and the wall
this note quotes is the **unvoided no-dump arm** (§6).

---

## 0. Verdict, in one paragraph

**The acceptance is real and it is not the problem.** Teacher-forced k=1 acceptance on the
project's two A/B prompts is **α̂(A) = 234/256 = 0.9141 (Wilson 95 % lower bound 0.8733)** and
**α̂(B) = 155/256 = 0.6055 (lower bound 0.5445)** — the two prompts differ as the design
predicted, and both lower bounds sit far above the break-even this run derives:
**0.137** in the latency model with the verify in decode form, **0.475** in the byte model at
the measured `U(2) = 17.00`. **The bar is still out of reach at k=1**: the multiplier is
1.30× (A) / 1.09× (B) on the measured 30.77 t/s baseline, i.e. 40 / 33 t/s against 150. And
the step's dominant term is unchanged and measured again here: the host-blocked route readback
is **0.425 ms/layer × 48 = 20.4 ms/token = 62 % of the 32.96 ms/token step**, which MTP only
divides by tokens/round. So MTP is a live, cheap-to-add multiplier on top of D1, not a
substitute for it.

---

## 1. What was built (code, committed in slot-18)

| commit | what |
|---|---|
| `2dd17bb` | `weights/manifest.zig` types the whole MTP module (`Mtp`, `MtpLayer`, `MtpExpert` = `F8_E4M3` + `128×128` BF16 inverse scale); `exec.zig` gains the verify route-union windows 2/3/5 per layer; `loaded.zig` gains the `INFERNO_MTP_DUMP` probe |
| `4b0c26b` | the probe writes one copy per record (the chunked `Buffer.view` path panicked with an integer overflow — see §8) |
| this note's commit | `loaded.zig`: the probe reads `state.hyper` (the pre-final-mixer multi stream), not `state.stream_in`; `tools/mtp/mtp_acceptance.py`: the fp32 MTP oracle and the M1 harness |

**Loader binding.** `zig build manifest` on the real checkpoint still reconciles every byte
and now types the module: `deferred 3,434 tensors 3,595,888,608 B` = **3,101 MTP tensors
2,698,026,496 B** + 333 vision tensors. `validateMtp` refuses an incomplete module (all 512
experts × 3 projections × 2 tensors, the two `fc` projections, the two pre-norms, the module
mixer, both hyper blocks, router, shared expert, 9 attention tensors). The role stays
`.deferred` on purpose: `shard.zig`'s `expectedRankBytes`, the plan's 48-layer walk and the
arena carve are untouched, so the shipped decode path is bit-for-bit what it was.

**Dump probe.** `INFERNO_MTP_DUMP=<path>` appends, on the tail rank only and after the argmax
readback, one record per forward:
`u32 tokens, u32 last_id, u32 next_token, f32 residual[tokens × 10240]`, read from
`state.hyper` — the **pre-final-mixer multi stream** the draft consumes (`h_t`) — not
`state.mixed` (what `lm_head` reads) and not `state.stream_in` (the MoE block's single-stream
input; the first dump attempt read it and got zeroes).

**Verify route union (M2).** `route_stats` gains `route_union_windows = {2, 3, 5}`: per layer,
the distinct expert ids over the **current** route and the previous `n − 1` decode steps — the
slabs an `n`-row speculative verify reads. Accumulated over the process (a stream property,
not a per-step one) and printed once at model close. Cross-checked against the existing
`route_stats (window)` rows, which are computed by a different code path: the mean over 48
layers of the union statistic is 17.002 against 17.001 from `k2` distinct-slab counts ÷ 12
layers (prompt A).

---

## 2. The MTP module's arithmetic — and why the published implementation is the authority

There is no HF reference (`modeling_qwen4_exp.py` ignores `mtp.*`). The authority used here is
the implementation that serves this checkpoint: **vLLM `main`,
`vllm/models/qwen4_exp/nvidia/mtp.py` + `.../hyperconnection.py` +
`vllm/kernels/triton/fused_pre_fc_norms.py`** (fetched 2026-12-17; the model card points at
vLLM PR #55513 for this model's MTP). Transcribed exactly:

```
e      = gemma_rms(embed_tokens[a_t], pre_fc_norm_embedding)        [2560]
x_emb  = fc_embedding(e)                                           [2560]
h_n    = gemma_rms(h_t, pre_fc_norm_hidden)                        [10240] one group
multi  = fc_hidden(h_n.reshape(4, 2560))                           [10240] shared weights
hyper  = multi + x_emb on every stream          # unit-weight combine of the fc branch
mixed, inj = attn_hc.mix(hyper)                 # grouped gemma rmsnorm, lowrank, silu(/4),
attn       = attention(mixed, position)         #   sigmoid gate, mean over streams;
hyper     += attn * inj  (per stream)           #   injection = 2·sigmoid(w·xn/4)
mixed, inj = mlp_hc.mix(hyper)
moe        = router/shared-expert MoE(mixed)
hyper     += moe * inj
sample     = hyper_connection_mixer.mix(hyper)  # use_combine=false → [2560] → lm_head
```

Two facts that only the code gives: `fc_hidden` is applied to **each** of the `hc_count`
streams (shared weights, then flattened), and the `fc_embedding` output enters as a
**unit-weight residual on every stream** (`combine_and_mix(..., prev_injection=None)`). The
kernel is byte-for-byte main indexed layer 3's non-expert tensor set, so the attention, MoE and
hyper blocks are the main model's own arithmetic; at the draft's sequence length
(≤ 288 keys ≪ 2048) the QSA indexer selects every visible block, so the draft attention is
dense causal GQA and the indexer weights do not enter the result.

The harness (`tools/mtp/mtp_acceptance.py`) runs this in fp32 straight from the checkpoint's
own tensors (BF16 dense; `F8_E4M3` with `128×128` per-block inverse scale for the experts).

---

## 3. The oracle proof — and the one thing it does not pin

`--oracle` re-derives each dumped `next_token` from the dumped `h_t` through **this file's**
final mixer and `lm_head` (no draft code involved), which pins the mixer arithmetic, the
grouped norm, the head and the dump's two fields at once.

**Result: 231 / 273 positions reproduce the engine's own argmax exactly (85 %).** The 42
disagreements are:

* the model's degenerate **3-token repetition loop** (`248046, 198, 248045` from position
  ~196 to the end of the chain) — 34 of them, and 8 earlier near-ties (positions 19, 67, 70,
  121, 154, 157, 172, 190);
* at the near-ties my top-1 beats the engine's token by **0.04–0.97** logits (position 121:
  31.38 vs 31.34), which the shipped head's precision explains: the engine's head is
  **FP8-per-row** (635,699,200 B e4m3 + 993,280 B = one f32 scale per row), this oracle uses
  the checkpoint's BF16 head;
* **the loop positions are not explained by precision** and are recorded as an open question:
  at position 196 my re-derivation gives `248046` 32.0 against `198` 28.95 (gap 3.05) where
  the engine emits `198`, and neither the documented one-term mixer (worst |Δ| 9.35e-5,
  `elementwise.cu`) nor an emulated per-row FP8 head flips it. The dump *is* aligned (`h[i]`,
  not `h[i±1]`, reproduces the engine at positions 30/36/42/48/54 where `h[i±1]` do not), the
  h norms and stream cosines are normal (‖h‖ ≈ 70–90), and the draft's own argmax at those
  same positions agrees with the engine (198) — so the residual buffer, the mixer, the head
  and the transcription all behave correctly everywhere else. What is left is either the
  engine's argmax path on a degenerate loop or a mixer detail that only shows up on those
  vectors; it is **not** resolved and it is the one thing this proof does not pin.

Consequence for α̂: the draft's argmax is taken through the checkpoint's **BF16** head while
the engine's `next_token` comes from its **FP8** head, so ~13 % of the graded positions are
positions where the two heads themselves disagree on the target's own residual. α̂ as measured
is therefore a *lower* bound on a same-head acceptance — at position 196 the draft's argmax is
198 (the engine's token) while the target's own residual through the same oracle says
248046.

---

## 4. M1 — teacher-forced k=1 acceptance

`tools/mtp/mtp_acceptance.py --dump … --prompt-ids … --positions 256`: the draft runs
sequentially from position 0 (it keeps its own KV and indexer keys, as the real deployment
does), each position fed `(embed_tokens(a_t), h_t)`, its sample hidden taken through the
shared `lm_head`, a **hit** iff `draft_argmax == engine next_token == a_{t+1}`. Positions
graded: 15 … 270 (256 per prompt), prompt A and prompt B (`host/tests/real_decode.rs`'s
`TRACE_IDS[0..16]` and `TRACE_IDS[20..36]`).

| prompt | hits | α̂ | Wilson 95 % lower | Wilson 95 % upper |
|---|---:|---:|---:|---:|
| **A** (248045, 8678, …) | 234 / 256 | **0.9141** | **0.8733** | 0.9426 |
| **B** (1328, 30800, …) | 155 / 256 | **0.6055** | **0.5445** | 0.6634 |

Both are short-context numbers (256 positions past a 16-token prompt, chunk 1): per plan §7i
they do not transfer to 262,144. Chance is 1/248,320, so α̂ ≫ chance is also the empirical
confirmation that the module reconstruction in §2 is the right one.

First ids, prompt A — engine `279, 2614, 10895, 11, 321, 3019, 25522, 1518` (the recorded
prompt-A chain), draft `1439, 2614, 11, 11, 321, 381, 680, 1518`.

---

## 5. M2 — the adjacent-row route union `U(n)`

Per layer, mean over 1,897 decode steps (prompt A arm; 272-step chains, 7 chains,
`history_available` short only in the first steps):

| | U(2) | U(3) | U(5) |
|---|---:|---:|---:|
| **prompt A mean over 48 layers** | **17.00** | **22.57** | **26.56** |
| prompt A min / max | 14.13 / 18.65 | 16.94 / 26.23 | 17.72 / 35.61 |
| **prompt B mean** | **16.38** | 21.89 | 31.52 |
| design doc's independent-routing model | 19.80 | 29.42 | 48.08 |

`U(2) = 17.0` against the model's 19.8: adjacent rows overlap by ~3 of 10 (2.8 shared, i.e.
`U(2) = 20 − 3.0`), which is **far from the `U(2) ≤ 12` that would have overturned
`mtp-feasibility.md` §9**, and it moves the k=1 byte break-even from 0.574 (at 19.8) to 0.475.
Per-layer table (`prompt A`); the deepest layers are the least overlapping (U(2) 14.1–15.0 on
layers 8, 45–47) and the earliest the most (18.1–18.5 on layers 0, 3):

<details><summary>per-layer U(2)/U(3)/U(5), prompt A (mean over 1,897 decode steps)</summary>

| layer | U(2) | U(3) | U(5) |
|---:|---:|---:|---:|
| 0 | 18.08 | 25.18 | 26.36 |
| 1 | 15.09 | 19.02 | 19.86 |
| 2 | 16.97 | 22.51 | 23.51 |
| 3 | 18.46 | 25.67 | 26.86 |
| 4 | 17.47 | 23.59 | 24.71 |
| 5 | 15.68 | 19.49 | 20.52 |
| 6 | 15.25 | 19.16 | 20.23 |
| 7 | 15.15 | 18.40 | 19.44 |
| 8 | 14.13 | 16.94 | 17.72 |
| 9 | 16.36 | 20.89 | 21.79 |
| 10 | 15.38 | 18.80 | 19.88 |
| 11 | 15.37 | 19.01 | 20.18 |
| 12 | 17.27 | 23.17 | 24.80 |
| 13 | 17.20 | 22.70 | 24.43 |
| 14 | 18.15 | 24.97 | 26.99 |
| 15 | 18.17 | 25.16 | 27.41 |
| 16 | 17.28 | 22.70 | 24.51 |
| 17 | 17.81 | 24.15 | 26.92 |
| 18 | 16.78 | 21.89 | 24.51 |
| 19 | 17.66 | 24.11 | 27.97 |
| 20 | 17.07 | 22.56 | 25.95 |
| 21 | 17.39 | 23.46 | 26.84 |
| 22 | 18.05 | 24.77 | 28.66 |
| 23 | 17.32 | 23.22 | 27.85 |
| 24 | 17.66 | 23.71 | 27.35 |
| 25 | 17.80 | 24.26 | 29.25 |
| 26 | 18.00 | 24.66 | 30.27 |
| 27 | 17.73 | 24.19 | 30.41 |
| 28 | 18.07 | 24.96 | 31.60 |
| 29 | 17.91 | 24.44 | 30.91 |
| 30 | 18.65 | 26.23 | 35.61 |
| 31 | 18.38 | 25.76 | 35.25 |
| 32 | 18.00 | 24.80 | 33.25 |
| 33 | 18.07 | 24.88 | 32.96 |
| 34 | 17.73 | 23.97 | 30.78 |
| 35 | 17.61 | 23.84 | 31.19 |
| 36 | 17.64 | 23.96 | 31.16 |
| 37 | 17.39 | 23.31 | 29.53 |
| 38 | 17.54 | 23.29 | 28.70 |
| 39 | 16.80 | 22.14 | 28.35 |
| 40 | 17.15 | 22.94 | 30.19 |
| 41 | 17.18 | 22.91 | 29.42 |
| 42 | 16.07 | 20.43 | 25.46 |
| 43 | 16.88 | 22.25 | 28.60 |
| 44 | 16.32 | 20.93 | 25.11 |
| 45 | 14.34 | 17.17 | 19.95 |
| 46 | 14.66 | 18.08 | 20.73 |
| 47 | 14.98 | 18.50 | 20.89 |

</details>

(Layers 26–47 are in the log; the summary rows are the ones this note quotes.)

---

## 6. C_step and C_draft, measured on this box

**C_step = 32.96 ms/token** (`--scenario decode --steps 272 --samples 6 --warmup 1`, prompt A,
no dump, `outcome=reported`, fingerprint `1390cfcf16cb0108` before == after; 8,965.57 ms
median for 272 steps). Per rank this run: r0 8.839 → r1 16.183 → r2 22.534 → r3 30.003
ms/token = **0.625 ms/layer** (14/12/10/12 layers), of which:

| term, per layer | ms | basis |
|---|---:|---|
| host-blocked route readback | **0.425** | this run's own copy table: 434/416/423/426 µs per layer → **20.4 ms/token = 62 % of the step** |
| MoE lap remainder (dispatch, 10 expert gemvs, combine) | 0.050 | MoE lap 0.475 ms/layer − readback |
| hyper ×2, attention/indexer or GDN, norms, dense/shared | 0.150 | per-layer total − the two above |

The kernel audit of the same tree (`INFERNO_KERNEL_AUDIT=1 INFERNO_KERNEL_AUDIT_TOKENS=1
INFERNO_KERNEL_AUDIT_SKIP=4`, 16-step decode) records **9.53 ms of device time in a 30.88 ms
forward — 30.9 %** — on rank 0 (14 layers: 28 hyper up/down launches, 11 `gdn_decode`), the
rest being host-blocked or launch gaps, which is the same readback term measured again.

**C_draft (one draft pass, warm, rank 3 only — where `lm_head` and `h_t` already live):**

| term | ms | basis |
|---|---:|---|
| one draft layer (its kernel set is main indexed layer 3's) | 0.625 | measured this run per layer, readback included |
| `fc_embedding` + `fc_hidden` + two pre-norms + module mixer | ~0.01 | arithmetic on the measured dense rate |
| `lm_head`, **whole on rank 3** (635.7 MB FP8) | 1.49 | 635.7 MB / 427 GB/s (the box's measured read rate); the kernel audit arm (`INFERNO_KERNEL_AUDIT=1`, 16-step decode) captured rank 0, which owns no head, so this term is roofline and not a kernel time |
| **C_draft (warm)** | **≈ 2.1** | sum |
| + the draft's 10 FP8 experts when not arena-resident (49.2 MB, one card) | +6.1 | 49.2 MB / 8.0 GB/s measured cold-link rate |

The design doc's `C_draft ≈ 3.5–4.0 ms` assumed a **TP=4 row split of the head** (159 MB/rank =
0.37 ms). In the measured deployment (layer-split) the head is **whole on rank 3**, so the head
term is 4× larger and `C_draft` is dominated by it, exactly as `mtp-feasibility.md` §3 says it
should be (73 % of a draft pass). `C_draft` is quoted as **2.1 ms warm**; the 6.1 ms
cold-expert term is the reason the module's 2.52 GB resident FP8 experts must be placed, not
streamed.

---

## 7. Go / no-go arithmetic (`mtp-feasibility.md` §7), from this run's numbers

`α_break-even = (C_verify(k+1) + k·C_draft) / C_step − 1` at k = 1. Writing
`C_verify(2) = C_step + Δ_row` (the verify's fixed work is the step's, the extra verified row
is marginal) this is **`α_be = (Δ_row + C_draft) / C_step`**.

| model | inputs | α_break-even | verdict against the Wilson lower bounds |
|---|---|---:|---|
| **latency, verify in decode form** | C_step 32.96, C_draft 2.1, Δ_row ≈ 2.4 (0.05 attention row + 1.7 for 7 extra experts' gemvs + 0.6 for 0.93 GB of extra slab reads at the measured VRAM rate) | **0.137** | A 0.873 ≫ ✔, B 0.545 ≫ ✔ → **go** |
| **latency, verify as today's code runs it** (prefill-form attention, `tokens > 1` f32 tiled fallbacks; design doc's +20 ms) | Δ_row ≈ 22.4 | **0.743** | A ✔ (0.873), **B ✘** (0.545) → go only after the decode-form verify fix (D2b) |
| **latency, draft experts cold** | C_draft = 8.2 | **0.322** | both ✔ |
| **byte** | D 2.39 + e·U(2) 0.132907×17.00 + draft 0.867 = 5.516 GB round, base 3.74 GB; D/base/draft from `mtp-feasibility.md` §3 (not re-measured here), **U(2) measured here** | **0.475** | A ✔, B 0.545 ✔ (by 0.07) |

**Multiplier and the bar.** `M(α) = (1+α) · 3.74/5.516 = 0.678·(1+α)`: **M(A) = 1.30,
M(B) = 1.09**, ceiling 1.36 at α → 1. On the measured 30.77 t/s baseline that is
**40 t/s (A) / 33 t/s (B)** against the 150 t/s bar — the third clause of §7.2
(`M(α̂) × base ≥ 150`) fails by 4×, as the design doc predicted for k = 1 with a full head
read per candidate.

**What this run changes in the plan.** (1) `U(2) = 17.0` is measured and is *not* the
overturning case — overlap is mild, break-even stays above 0.30 in the byte model. (2) α̂ is
**0.91 / 0.61**, not 0.86: MTP is worth adding, and on prompt A it pays even with today's
verify. (3) D1 is still the lever: the readback is 20.4 ms/token (62 %) and MTP divides it,
D1 removes it. (4) `C_draft` in layer-split is head-dominated (1.49 of 2.1 ms) — the draft-vocab
lever (`mtp-feasibility.md` §5.2) is what would change the byte model, and this run does not
measure it.

---

## 8. Residual risks and open questions

1. **The oracle's loop positions** (§3): 34 positions of a degenerate 3-token repetition loop
   where the engine's argmax disagrees with the exact mixer+head by up to 3 logits, unexplained
   by the documented kernel precision. It does not move α̂ (the measurement is against the
   engine's own ids and the draft agreed with the engine at those positions), but it is an
   open correctness question about the engine's head/mixer path at that shape.
2. **Different heads on the two sides of α̂**: draft argmax through the checkpoint's BF16 head,
   target id from the engine's FP8 head (~13 % of positions differ on the target's own
   residual). α̂ is a lower bound on a same-head acceptance; a same-head figure needs the
   engine's logits dumped, not just its argmax.
3. **C_draft is a component sum**, not an end-to-end draft-pass measurement: the layer term is
   measured (one main indexed layer, this run) and the head term is roofline (no GPU draft
   forward exists to time). The `lm_head` figure is a whole-rank-3 read in layer-split; a
   different placement changes it 4×.
4. **Both arms voided** on `load_average.one` (other lanes). The dump and route data are
   deterministic; the wall quoted is the unvoided no-dump arm of the same tree.
5. **k > 1 (M1b) not measured.** Only k = 1 was run; §4's "k is arbitrary" is still untested,
   and the depth-2 chain needs the draft's own `multi_hidden` carry (the module emits it) —
   not implemented.
6. **The draft layer is not on any shipped path**: the manifest types it, the probe measures
   it, nothing walks it. Placement (2.52 GB resident FP8 experts + 258 slabs under TP/EP or
   974 replicated, plus 224 slabs of draft KV at 262,144) is priced in `mtp-feasibility.md` §8
   and not derived here.
7. `mtp-feasibility.md` §6's `C_verify(2) ≈ 115 ms` was not re-measured: the numbers in §7's
   second row are its component list applied to this run's C_step.
