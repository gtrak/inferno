# I-058 — MTP speculative decoding: the shape the tensor census implies

Supersedes the *implementation shape* of `.agents/tasks/issue-058-mtp-speculative-decoding.md`; that
file's scope, sequencing decision and acceptance gates stay valid and are restated here so this is the
single authority. The census behind every number is `.agents/design/mtp-feasibility.md` (I-058a).

## Status: blocked on a measurement, not on a build

The original gate was "do not start until base speed plateaus". The census adds a second, harder gate:
**acceptance is unknown and the k=1 ceiling in the byte model is 1.27×**, below the ~1.6× the bar needs.
Building the module before measuring `α̂` risks a day of kernel-adjacent work for a multiplier that
arithmetic says may not exist. So:

1. **Run M1 + M2 from the design doc §7** (one GPU decode run, no new kernels, no new bindings):
   teacher-forced k=1 acceptance on the two A/B prompts, and the adjacent-row route union `U(2)`.
2. **Go/no-go by the doc's criterion**, computed from that run's own measured costs.
3. Then build, in the order below.

## Non-negotiable shape (the census decides these, not preference)

- **The draft is a module, not layer 49.** Its tensors are a *clone* of an indexed main layer
  (141,769,216 B, name-for-name), but it has its own KV, its own indexer, its own expert set and no GDN
  state. It must not enter `layer_count`/`full_attention_layers`/`gdn_layers` in `mem/placement.zig` —
  those constants are the plan's identity (48/12/36) and `shard.zig`'s plan tests pin them.
- **K is a config value; k=1 is the shipped default; 0 means off.** `INFERNO_MTP_K` (0 default) is one
  name for one decision, read once at open, like every other switch in `exec.zig`. The vendor's own
  serving example is `num_speculative_tokens: 1`; the depth ceiling per k is in the design doc §5.2.
- **Verify must use decode-style attention.** Today `exec.zig:2365` sets
  `recurrent_form = tokens == 1 and past > 0`, so a 2-row verify silently takes the *prefill* attention
  form and the greedy-equivalence gate cannot pass. The gate becomes `past > 0 and tokens <= k_max + 1`.
- **Sampling and the accept decision stay on the GPU.** The draft proposes by running the *shared*
  row-split `lm_head` and reducing to a token id on device; the id (not a logits vector) is the only
  thing that may cross to the host, and the accept test is `draft_id == verify_argmax` computed where the
  verify's argmax already is. The known costs that make this mandatory are measured: a route readback is
  **540–630 µs/layer**, and after the kernels (42.27 ms) and the exposed fetch (17.5 ms) the residual
  non-kernel time in the 77.5 ms step is **17.7 ms** (I-096's components, subtracted).
- **No draft vocabulary, no second parser, no new kernels.** A restricted draft vocab cuts the draft pass
  from 867 MB to 314 MB/token (design doc §5.2) but it changes what the draft may propose — a product
  decision, not a lane's. The layer already has kernels: attention/indexer, hyper×2, router, shared
  expert, the FP8 128×128 expert GEMV (`gemv.zig:872`, `quant.zig:228`), `fc` as two BF16 GEMVs.

## Scope, in build order

1. **Bind the module.** New `manifest.Role`s (or a `DraftModule` record) for the 3,101 tensors; promote
   `mtp.` out of `deferred_prefixes` (`manifest.zig:52`) while keeping `model.visual.` deferred and
   keeping `deferred_bytes` honest. Two seams already exist and should be *reused, not rewritten*:
   `fillFinalMixer` for `mtp.hyper_connection_mixer` (same three tensors, no `block_inject_weight` —
   into a second `FinalMixer`) and the FP8 128×128 blockwise decoder for the experts. The tensors live in
   **three** files — 9 in `model-00009`, 20 in `model-00010`, and all 3,072 expert tensors in
   `model-fp8-mtp-ple.safetensors`, the 53.7 GB file the n-gram table is already read from — so the binder
   must span files the way the n-gram table's reader does.
   Weight budget per rank: **713,848,704 B** (dense TP=4 + experts EP=4) = 258 shipped slabs, versus
   **2,698,026,496 B** replicated = 974 slabs.
2. **Carry its state in the plan, as its own term.** The arena grows by one indexed-attention layer:
   KV **8,388,608 B** + indexer **1,310,720 B** at 4,096, and **536,870,912 + 83,886,080 B** at 262,144.
   Add them as their own terms — KV beside `placement.kvBytesPerRank`, the indexer inside
   `stateBytesPerRank` — rather than folded into a constant, so `State.bind`'s **carve equality assert**
   keeps holding at both contexts. The assert is the guard: a term that is not in the formula is a
   refused load, not a silent overrun. No new mRoPE tables (same `rope_theta`, same rotary width) and no GDN state.
3. **The draft pass** (`tokens == 1`): `gather(embed_tokens, candidate) → 2 pre-norms → fc_embedding +
   fc_hidden → module mixer → 1 layer (hyper → attention+indexer → hyper → router → 10 of 512 FP8
   experts + shared) → target lm_head → id`. Estimated **3.5–4.0 ms**: 0.54–0.63 ms readback (measured
   unit rate), 1.54 ms cold experts at EP=4 (measured 8.0 GB/s × 12.29 MB/rank), ~1.11 ms kernels
   (measured per-launch × layer mix), 0.37 ms head read (inferred at roofline).
4. **The verify pass** — decode-form, `k+1` rows, and two code-shape fixes that are worth **19.9 ms** per
   verify by themselves (both measured per-launch, design doc §6):
   - extend the `tokens == 1` gate on `denseF32Row` (`exec.zig:3857, 3914, 5536`) to `tokens <= k_max + 1`.
     `moe_dense_f32_gemm_row` keeps each output column's accumulation order, so this is byte-identical
     per row (I-065 audit) — it is a scope choice, not a numerical one; falling back to the 64-row tiled
     kernel costs +264 µs × 48 = **+12.7 ms** per verify.
   - keep `recurrent_form` decode-form for `tokens <= k_max + 1` (else attention changes form *and* the
     ids gate breaks).
   - the per-layer route upload at `tokens > 1` (`exec.zig:4578`) stays on the path; do not remove it.
5. **Rollback and snapshot.** KV, indexer key/pooled key and the hyper-stream state must return to the
   no-speculation state after a rejection — `model/snapshot.zig`'s copy/restore, not a second path. Note
   the standing landmine: GDN state updates in place, and the draft module has no GDN layer, so only the
   48-layer model's state needs the snapshot (113 MB/seq per the plan).
6. **Report** accepted-length distribution and tok/s against the measured M=1 baseline, and both models'
   multipliers (byte and latency) at the measured `α̂`.

## Acceptance

1. **Output unchanged, bit-identical**: greedy with speculation == greedy without, on the two A/B
   prompts (`279, 2614, 10895, 11, 321, 3019, 25522, 1518`) and the 16 exact tiny-path ids. A difference
   is a bug, not a band.
2. **Rollback proven**: after a rejected draft, position and KV/indexer state equal a no-speculation run
   at the same point — bit-identical (bookkeeping, not arithmetic).
3. **`α̂` reported per prompt with a Wilson 95 % interval**, at the shipped FP8-dense default, labelled
   short-context, alongside the `α_break-even` computed from the same run's `C_step`, `C_draft`,
   `C_verify` and `U(2)`. **No acceptance target may be asserted in this issue** — the criterion is the
   measured break-even.
4. **Arena**: `State.bind`'s carve equality holds at **4,096 and 262,144**, and the plan's byte accounting
   reproduces the allocations byte for byte at both (the I-083/I-084 no-carve-arena method).
5. **Launches and host time do not regress**: verify's launch count and exposed host time against the
   77.500 ms baseline and today's 2,382 launches/token.
6. Gates green with guard bands **on** (the final run, not the fast one); no existing test weakened; no
   gate re-pointed at a step `tools/gate.sh` does not run.

## Rules

- FP8 dense stays the default; do not change the switch or the whitelist as part of this issue.
- One forward only: the draft pass is `exec.Model`'s layer kernels plus a new entry point — not a second
  graph executor. If the draft pass needs a private copy of a kernel sequence, that is evidence the main
  path should be factored instead.
- Do not load, run or benchmark the MTP head outside a lane that has run M1 first.
- Measure with a quiet box: no other benchmark lane concurrently (the campaign's own rule), and a
  measurement that cannot be paired gets reported as void, not quoted.
