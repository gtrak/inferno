# MTP head: intended use and how basalt designed its drafter (2026-12-24)

Sources: our checkpoint config (`~/models/qwen38-flash-next-nvfp4/config.json`), basalt tree
`/home/gary/opt/basalt/git` (`src/spec/draft_policy.cpp`, `controller.cpp`, `suffix_drafter.cpp`,
`src/models/qwen4exp/decode/mtp/{draft,conditional,head,forward}.cpp`, `decode/verify/*`,
`docs/changelog/{0.2.0,0.3.0,0.4.0,0.5.5,0.5.6}.md`, `docs/design/batching.md`), our own
`w6-mtp*`, `w21-mtpwindow`, `w20-drafter`, `w20-samp` notes.

## 1. What the MTP head is and how it is intended to be used

Qwen3.8-Flash-Next's `text_config.mtp`: **one decoder layer, full attention, hybrid, shared
embeddings** (`mtp_use_dedicated_embeddings: false`, `rope_theta 1e7`, `num_hidden_layers 1`,
`mtp_use_hidden_state_from_layer: null`). It is the DeepSeek-V3 / Qwen3-Next multi-token-prediction
module: a small extra layer, trained jointly with the target on next-token prediction at future
offsets, that takes the target's **final hidden state** (for Flash-Next the pre-final-mixer hyper
streams, `state.hyper`) plus the token embedding of token t and predicts token t+1; its output
hidden plus the embedding of the predicted token are fed back to predict t+2, and so on.

It is therefore **a chained, small, autoregressive drafter with its own distribution per step**:

1. run the MTP layer once at the pending position -> draft 1 + **its probability p1** (softmax mass
   the head assigns to the chosen token; for a sampled request that is the proposal's q);
2. feed its hidden + draft-1 embedding -> draft 2 + p2; ... up to k;
3. stop when the cumulative probability product drops below a threshold (deeper drafts are
   almost surely rejected and cost verify bytes);
4. verify all drafts in **one** target forward (argmax equality for greedy; exact speculative
   sampling min(1, p/q) + residual for sampled) and roll back rejected rows;
5. **choose k from the drafter's own probabilities and the measured window cost**: expected tokens
   `E(t) = 1 + sum_i prod_{j<=i} p_j` maximised over `E(t)/cost(t)`. The probabilities are a signal,
   not a promise: they must be calibrated against realised acceptance (bins) before they drive the
   window size. (Qwen's MTP head is not a suffix; it is a model. A suffix/lookup drafter is a
   separate, cheap source that should **compete as a whole window** on the same E/cost metric, not be
   mixed per position by hand-written gates.)

## 2. How basalt landed on its design (from their tree)

Basalt arrived at a **cost-model + calibrated-probability controller** around the pack's drafter,
fed by measured per-window inheritance:

- **MTP chain (`decode/mtp/draft.cpp`, `conditional.cpp`, `head.cpp`)**: `MtpDrafter::draft_rows`
  runs the draft head as a **conditional CUDA graph** — step 0 unconditional, later steps guarded by
  device conditional nodes (`cudaGraphConditionalHandleCreate`, `cudaGraphNodeTypeConditional`); the
  device compares the step probability against the window's `cum_th`/`host_th` and **skips further
  steps in-graph** (`draft_keep`), so no host round trip per draft step. Each step writes the draft
  id and `probs[j]` to pinned host memory; the host reads only the drafts that actually arrived.
- **Window policy (`spec/draft_policy.cpp`)**: `DraftPolicy` keeps
  - `chance[i]` = per-position stated probability from the drafter, mapped through **calibrated
    probability bins** (`kChanceEdge {0.3,0.5,0.7,0.8,0.9,0.95,0.98,0.995}`, decay .98, prior n 10);
    `chance_rate` = observed acceptance in that bin; expected tokens `drafter_tokens = 1 + Σ∏chance_rate`;
  - `cost_ms(t)` = `scale × base(t)` with an EMA of the **measured round ms per window size** (kCostAlpha
    0.1, scale α 0.2), interpolated/extrapolated between measured sizes, a prior shape `kShape` (=1.0,
    1.35, 1.7 … 6.4) for unmeasured, staleness 64 rounds so one dear measurement does not veto a size
    forever, and **probes** (`kProbes=3`, joint chance ≥0.85) that force an unmeasured size to be tried;
  - `choose_window` = **argmax_t E(t)/cost(t)**; `observe_window` updates the chance bins and the cost EMA
    after every round; `observe` also pulls the prior toward the deepest observed acceptance when a
    window was fully accepted (otherwise deeper positions never acquire a probability);
  - an earlier simpler `Controller` (same file family: `CostModel::step_ms` with `dense_ratio[n]`,
    `distinct_ratio[n]` = expert-union growth U(n), CPU-miss cost, draft ms; prior MTP p 0.86,
    lookup q {0.35,0.6,0.8,0.92}) confirms the same principle: E/cost argmax, margin, EMA observe.
- **Prompt lookup (`spec/suffix_drafter.cpp`)**: simple hash of the last 3 tokens + a long-order slot,
  4-way history, longest match (min 3), continuation copied; match length → bucket, acceptance
  `lookup_rate(match)` from priors {0.75,0.88,0.93,0.96} + observed decay. `DraftPolicy::lookup_over`:
  the lookup window is only taken when its E/cost beats the MTP window by a margin; a lookup of the
  full `lookup_k` is probed when its joint chance is ≥0.85 and its size is unmeasured.
  Changelog 0.5.6: "a window takes tokens copied from an earlier repeat of the context (at least 3
  tokens) when the draft policy expects more from them than the MTP drafts".
- **Verify/window plumbing (`decode/verify/*`, `docs/design/batching.md`)**: the window of 1+k rows is
  the native unit (same row-tagged kernels for decode, verify and multi-slot batch); solid sampling
  rule ("a drawn draft keeps it by min(1,p/q), else draws the residual"); per-row-count CUDA graphs;
  every round's measured wall feeds the policy back.
- **How the design evolved (changelog)**: 0.2.0 "cheaper draft-head scan, draft head starts with its
  final mixer read, proxy draft head keeps its rescore"; 0.3.0 drafting default on (windows of 3);
  0.4.0 windows up to 16 rows + prompt lookup beside the drafter + exact speculative sampling,
  "block drafter's block widens after windows whose drafts were all kept"; 0.5.6 lookup windows compete
  with MTP on the draft-policy expectation, drafts batched, `--parallel` slots share a window.
  In short: start with the model drafter + verify; measure window cost and acceptance per size;
  replace hand-tuned growth rules with calibrated probability × measured cost; add the lookup as a
  competitor under the same metric.

## 3. What of ours is worth keeping

**Keep (plumbing/math, not decisions):**
- the core MTP draft module plumbing (`run_mtp_drafts`, `MtpDrafts`, `seed_draft`/`draft_step`,
  `draft_advance`) and its placement/state;
- the verify rows path (`run_drafted_round`, verify rows, snapshot/rollback) and the
  sampled-speculation math (`min(1,p/q)` + residual, drawn/fixed proposals, `mtp_server_sampled`
  identity);
- the suffix table implementation (`suffix.rs`) as a lookup source;
- the per-round counters (round/verify/draft ms, positions tested/accepted) — they are the feedback
  a cost model needs.

**Throw out (the decision layer):** `DrafterPortfolio` heuristics — single decayed `SuffixAcceptance`,
per-prompt `LadderMemory` realized-ids tables, the hand-written k=3 probe, corroboration gating of
suffix proposals by the MTP probe, `AdaptiveDepth` decay ladders, fixed depth priors, and the
`drawn: !greedy && !seed_given` split deciding the acceptance rule. They are ad hoc substitutes for
the one quantity that matters: **the drafter's own per-position probability, calibrated, against the
measured cost of a window of that size**.

**Missing piece in our code:** `MtpDrafts` returns ids only (`drafts: Vec<u32>`) — the MTP head's
logits/probabilities are discarded at `draft_step`/`draft_advance`. Returning the chosen token's
probability per step (host or device) is the prerequisite for everything above and should be small.

## 4. Proposed rebuild (basalt-shaped, simple)

1. **Expose `p_j` from the MTP draft chain** (`MtpDrafts.probs`, from the head's row at the chosen
   draft token; also the chain's conditional stop if the draft head's kernel can test the product).
2. **One policy object** (replace `DrafterPortfolio`'s decision half):
   - per-position probability → calibrated acceptance bins (start with simple frequency bins +
     small prior; decay);
   - measured window cost per depth from the round counters' `verify_ns + draft_ns` (EMA per depth,
     current scale, interpolation, prior shape);
   - choice = argmax over MTP depth t of `E(t)/cost(t)`, plus the lookup option from the suffix
     match length via match-length buckets, taken only if it beats by a margin; probe unmeasured
     depths when joint probability is high;
   - observe after each round (bins + cost) — no per-prompt memory, no decay ladder, no fixed k=3 probe.
3. **Acceptance rule by request**: greedy → argmax equality; sampled unseeded → drawn min(1,p/q) +
   residual; sampled seeded → compare (fixed) as today (our seeded fixture acceptance .71 is already
   above basalt's .64 — rule-bound, not drafter-bound).
4. Gates as usual: `mtp_server_sampled` identity, served A/B/structured, fixtures conv/prose/struct
   auto (T/accept/depth/p1..p8), off/raw controls; host-side only initially.
