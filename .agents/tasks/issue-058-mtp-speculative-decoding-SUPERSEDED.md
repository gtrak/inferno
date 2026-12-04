# I-058 — the checkpoint SHIPS a speculative draft head (3,101 MTP tensors). Use it.

> **SUPERSEDED (stage 67).** Kept for the discovery record — the container section list and the 3,101-tensor count are accurate. Its cost model is not: it
> argued from MTP's *resident* bytes. The corrected per-token arithmetic is in `.agents/design/mtp-feasibility.md` (draft pass **867.0 MB**, **73.4 % of it the
> second read of the shared `lm_head`**, k=1 ceiling **1.27x**, 314.3 MB with a restricted 32k draft vocabulary) and the implementation shape is in
> `.agents/tasks/issue-058-mtp.md`. Note it also records that the competitor's container carries a `mtp/draft_vocab` section and **ours does not**.

## What was discovered (while answering "is basalt the competitor?")
Inspecting the competitor engine's container (`BASALTMF`, 132,367,747,589 B) listed a section we had never looked for:
`mtp/dense`, `mtp/experts`, `mtp/draft_vocab`. So the **checkpoint itself carries a multi-token-prediction head** —
and ours does too:

```
our checkpoint: 299,545 tensors total, 3,101 of them MTP
mtp.fc_embedding.weight            mtp.fc_hidden.weight
mtp.pre_fc_norm_embedding          mtp.pre_fc_norm_hidden
mtp.hyper_connection_mixer.*       mtp.layers.0.*  (attention, hyper-connections, 512 experts)
```

That is a **one-layer EAGLE/MTP-style draft head with its own MoE**, shipped inside the weights we already load. It has
been sitting in the checkpoint through every stage of this campaign while the plan recorded "speculation is the primary
decode lever" as a *future* item with an assumed draft model.

## Why this is now the highest-value decode lever
At M=1 decode the dominant term is the **dense weight read per token** — 8.62 GB replicated = **20.2 ms/token** at
427 GB/s (measured HBM), against a 3.1 ms/token expert floor. Speculative decoding divides that per-token cost by the
accepted length:

| accepted length | dense read per emitted token | note |
|---|---:|---|
| 1 (no speculation) | 20.2 ms | today |
| 2 | 10.1 ms | |
| 3 | 6.7 ms | |

The draft costs one transformer layer plus its MoE per step, not 48. So the payoff is large and does **not** require
the FP8 dense quality trade (I-057) — which makes it strictly preferable to reach for first: same weights we ship,
no precision reduction, no new artifact.

## SEQUENCING DECISION (user, 2026-12-01): NOT YET — base inference first, MTP after
"I want MTP, sure, but I think we get cleaner signal by making inference as fast as possible without it, then
enabling it." Correct on experimental grounds: MTP changes *both* the cost structure (divides the per-token dense read
by the accepted length) *and* the dynamics (acceptance rate is workload- and context-dependent), so enabling it early
would make every later attribution ambiguous — a tok/s change could be the pool, the launch batching, or the
acceptance rate, and the three are not separable after the fact.

**Gate: this issue does not start until the base-speed milestone below is met and plateaued.** Until then, no lane may
load, run, or benchmark the MTP head. The reason is recorded so that "we found the draft head" does not quietly become
"we turned it on".

## Scope
1. **Load and run the MTP head** as a draft: `mtp.*` is a separate tensor group with its own index entry; the loader
   must bind it as a distinct module (not silently ignored, and not mixed into the 48-layer walk).
2. **Speculative loop**: draft k tokens, verify with the target in one forward (the sequence already accepts a chunk —
   a step is a chunk of 1, so a verify is a chunk of k+1), accept the longest correct prefix, roll back the KV/recurrent
   state. Stage 25's machinery already supports "a step is a chunk of one", so verification is the same forward with a
   larger chunk; rollback must reuse `snapshot`/reset rather than inventing a second path.
3. **Acceptance measured, not assumed**: report accepted length distribution, and tok/s against the M=1 baseline.

## Acceptance
1. **Output unchanged**: greedy with speculation must produce the same ids as greedy without it (speculation is
   lossless for greedy; a difference is a bug). The 16 exact tiny-path ids and prompt A/B 279/660 stay.
2. **Accepted length reported** on real text (both prompts), and the tok/s delta against the measured M=1 baseline.
3. Rollback proven: after a rejected draft, the sequence's position and KV state must equal a no-speculation run at the
   same point (a bit-identical check, not a band — this is bookkeeping, not arithmetic).
4. Gates green; no existing test weakened.

## Do not
Do not use a separate draft model, a prompt-lookup draft, or a reduced-vocabulary draft first — the shipped head is the
one to measure. Do not trade quality: greedy ids must be identical. Do not start before the M=1 baseline exists
(lane P step 0), because without it there is no delta to report.
