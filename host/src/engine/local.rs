//! [`LocalEngine`]: the real checkpoint behind the [`Engine`] trait, in this
//! process, over four rank worker threads (SRV-1).
//!
//! **The shape.** One engine thread owns the checkpoint's plan, devices and
//! models; four dedicated rank workers — one per rank — each drive that rank's
//! [`LoadedModel`] with the layer split's own sequence ABI
//! ([`LoadedModel::sequence`], `Sequence::{step, step_logits, close}`). The
//! engine thread serves requests from a FIFO queue one at a time: it is the
//! decode loop, holding the sampler, the stop surface and the request's sink,
//! and it calls the four ranks in lockstep for every collective operation
//! (`open` = the prompt's chunked prefill; `step` = one token).
//!
//! Why the ranks are called in lockstep and not one at a time: a layer split
//! holds a quarter of `lm_head` on every rank, so the head phase is a banded
//! rendezvous — `exec.zig`'s `forwardHeadBandSplit` waits on a barrier for all
//! four stages once per forward, and asks all four for the peer bands when the
//! caller asked for a full logits row. A single rank calling `step` alone
//! would wait forever; this is the same wiring `host/tests/mtp_verify.rs` and
//! perfbench's `four_rank_decode_burst` use, kept alive between requests
//! instead of being spawned per forward.
//!
//! **What crosses per token.** Greedy needs nothing: the tail rank's
//! `StepReport::next_token` is the device argmax of the four gathered bands
//! (`reduceHeadBandPairs` is the whole-vocabulary maximum, ties to the lower
//! id, the same order as `sampler::argmax`), so the driver emits it and
//! broadcasts it as the next step's token. A sampled request asks for the full
//! row (`Sequence::step_logits`, which sets the head's gather on every rank)
//! and the tail's row — the only one of the four the driver reads — is
//! sampled with [`crate::sampling::Sampler`].
//!
//! **Warm-up.** Before the engine reports ready it runs one short sequence
//! ([`warm_up`]): a prefill of the configured warm-up prompt and a few decode
//! steps, then the sequence is closed. The pools start empty, so whatever
//! sequence comes first pays for the expert fetches its example touches; doing
//! that at boot, while `/healthz` is still 503, is the difference between a
//! 7.0 s first-turn TTFT and a 0.7 s one (SRV-1's smoke). `None` in
//! [`LocalConfig::warmup`] turns it off.
//!
//! **Who owns which lifetime.** `LoadedModel` is `!Send` on purpose: the core's
//! CUDA context is one thread's at a time. So each rank's model is created on
//! the engine thread, handed to its own worker as a [`RankModel`] pointer that
//! stays valid because the `Vec` is never reallocated after the workers start,
//! and dropped only after [`RankCluster`]'s `Drop` has joined every worker.
//! The rank workers hold no references to anything else.
//!
//! **Failure.** Every command the driver sends gets exactly one reply, even
//! when the rank refused it, so an early failure cannot desynchronise the
//! four channels. A rank that answers `Failed` fails that one request (the
//! sequence is closed and the next request opens a new one).
//!
//! A rank that stops answering is a **lost cluster**. Its worker is detected
//! two ways, both inside [`await_reply`]: a worker that has died (or never got
//! the command) drops its reply channel, so the receive answers `Disconnected`
//! at once; a worker that is alive but wedged in a driver call answers nothing
//! and the receive times out after [`OP_TIMEOUT`] (300 s — the core's own stage
//! rendezvous already refuses a silent peer at 30 s, so a dead peer normally
//! surfaces as a rank error long before this). Both are the same state: the
//! model is in an unknown state and no later request can be served.
//!
//! What the lost-cluster path does, in one place ([`poison`]): the running
//! request gets an error token, **every request still queued gets one too**
//! (so a client never waits out its own `request_timeout_ms` for a slot that
//! will never open), the slot is freed, the engine turns permanently not-ready
//! (`/healthz` 503 with the reason), every later `submit` is refused with
//! `NotInitialised`, and the cluster is leaked rather than dropped — a worker
//! that is gone or wedged may still be inside a driver call on the models it
//! owns. Nothing in that path waits longer than [`OP_TIMEOUT`]: the engine
//! thread exits after draining the queue, and `shutdown` joins it immediately.
//!
//! **The prefix cache (SRV-5).** The driver holds the [`PrefixCache`] — the
//! block-hash radix, the parking store and the checkpoint ladder — and the four
//! ranks own the device half: `Sequence::{kv_export, kv_import}` and the
//! checkpoint handle table. One request's prompt is served as:
//!
//! ```text
//! cache off    Open(prompt)                                       -- exactly as before
//! cache on     cold:  Open/Append the head in ladder-stop splits, capture a
//!                     checkpoint at each stop, then Append the 2,048 tail
//!              hit:   Open(prompt[..1]), kv_import the blocks below the
//!                     restore point, restore_checkpoint, Append the gap, then
//!                     the tail
//! every turn   Park (kv_export) the prompt's whole blocks, pin the session,
//!              Close
//! ```
//!
//! The tail chunk is the identity contract (D3): a prompt's last row is
//! computed in a `prefill_tail_tokens`-wide forward on both paths, so the
//! cached continuation is the cold continuation id for id. `Open` and `Append`
//! are the core's one `prefillIds` loop either way.
//!
//! **The drafted decode loop (SRV-6).** Behind `[speculation]` (default off)
//! a greedy request's decode runs speculative rounds: [`run_drafted_round`]
//! over the four ranks as its device ([`ClusterRounds`]) — one `Round` command
//! a suffix or plain round, one `MtpDrafts` command the module's draft chain and
//! its verify — and the round's `1..=k + 1` accepted ids are streamed one
//! [`EngineToken`] each, so the transport emits one SSE delta a token and never
//! one a round. The portfolio (`DrafterPortfolio`) holds the history, the
//! drafter choice and the request's rolling acceptance for an adaptive depth;
//! the seed is the prompt's last row.
//!
//! **Sampled requests** (W20-SAMP) run the same loop with the target's per-row
//! distributions as the rule (`engine::sampled`): the verify hands back each
//! verified row's logits (the core's nullable `out_logits` on the verify and on
//! the draft step), the sampler's narrow [`crate::sampling::Distribution`] is
//! the target's `p` and the drafter's `q`, and the round keeps a drawn draft
//! with probability `min(1, p/q)` or draws the residual `max(p − q, 0)`. That
//! is behind [`SAMPLED_SPEC_VARIABLE`] (`INFERNO_SAMPLED_SPEC`, **default
//! on**) and only for a narrow mode; a request that fixed its own seed keeps
//! the comparing rule instead (`engine::sampled`'s module doc), whose stream is
//! the unassisted one id for id.
//!
//! The refusals are the request's own properties ([`speculation_refusal`]): a
//! sampled request without the switch, a wide sampled mode, and a prompt that
//! prefilled in more than one forward (the draft module's KV fill and the seed
//! read the prompt's hidden rows, which only the last forward leaves in
//! `state.hyper`). One more cost is the draft module's KV fill over the prompt
//! — a draft step a prompt row, published as
//! `inferno_gpu_local_spec_draft_prefill_ns` and paid in TTFT.
//!
//! **The core's row bound comes from the configuration.** `INFERNO_MTP_K` is
//! what the core's plan and `exec.Model` read to place the draft module and to
//! admit a `k + 1`-row verify, and there is no ABI for it: [`open_cluster`]
//! writes the depth `[speculation]` asks for before it opens the plan, and `0`
//! (the default) is the unassisted plan and forward, byte for byte.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::cache::block::ModelIdentity;
use crate::cache::{
    BlockPayload, CacheBudget, CacheConfig, CacheShape, HitPlan, PrefixCache, RowBytes,
};
use crate::engine::drafter::{
    Corroboration, DraftedRound, DrafterKind, DrafterPortfolio, LadderMemory, MtpSeed, RoundDevice,
    SpeculationConfig, run_drafted_round_budget,
};
use crate::engine::loaded::{BlockBytes, Checkpoint, OpenReport, Sequence, StepReport};
use crate::engine::mtp::{MTP_K_MAX, MtpDrafts, RoundError, RoundOutcome};
use crate::engine::sampled::{DraftStepRows, RoundRows, SampledDevice, run_sampled_round};
use crate::engine::suffix::SuffixLookup;
use crate::engine::{
    Engine, EngineError, EngineToken, GenerateRequest, TOKEN_FLAG_ERROR, TOKEN_FLAG_FINAL,
    TOKEN_FLAG_FIRST, TokenSink,
};
use crate::load::pipeline::{LoadOptions, load_with};
use crate::load::{DeviceSession, LoadedModel, Session};
use crate::sampling::{Mode, Refusal, Sampler};
use crate::stop::StopMatcher;
use crate::tokenizer::Tokenizer;

/// The environment variable that opts in to the 52 GB copy into the four cards.
///
/// The same guard every real-checkpoint command in this tree has: a server
/// started with the default `engine = local` must not map 132 GB and fill four
/// cards because somebody ran it, so the load is refused until the operator
/// sets this to `1`.
const SHARD_LOAD_VARIABLE: &str = "INFERNO_SHARD_LOAD";

/// The core's decode-form row bound and draft-module switch: read by the plan
/// and by `exec.Model` (`core/src/mem/placement.zig`, `core/src/model/exec.zig`).
/// The engine writes its configuration's depth here before it opens the plan.
const CORE_ROW_BOUND_VARIABLE: &str = "INFERNO_MTP_K";

/// How many ranks the layer split plans for: the four cards, one model each.
const RANKS: usize = 4;

/// How long one collective call may take before the cluster is declared lost.
///
/// The core's own stage rendezvous refuses a peer that never publishes at 30 s,
/// so a dead peer surfaces as a rank error long before this; this is the
/// backstop for a worker that is gone without a reply (a panic drops its
/// channel, which answers at once) or wedged in a driver call. Like
/// perfbench's own bound, a deadlock must cost minutes, not a hang.
const OP_TIMEOUT: Duration = Duration::from_secs(300);

/// The code an [`EngineToken`] carries in its `id` when the request failed.
///
/// The transport turns an error token into a 500 naming the code; the detail is
/// logged by this module on the way out.
const ERROR_CODE: u32 = 1;

/// Everything [`LocalEngine`] needs to load and serve one checkpoint.
pub struct LocalConfig {
    /// Directory holding the checkpoint (and its tokenizer).
    pub model_path: PathBuf,
    /// Context the plan sizes the KV and recurrent state for. A sequence can
    /// hold this many rows and no more; the transport's `max_context` is the
    /// same number.
    pub context_tokens: u32,
    /// The checkpoint's tokenizer: its EOS id ends a run, and its incremental
    /// decode is what the stop strings are matched on.
    pub tokenizer: Arc<Tokenizer>,
    /// The warm-up to run after the load and before [`Engine::ready`]. `None`
    /// skips it (configuration `[warmup] enabled = false`).
    pub warmup: Option<Warmup>,
    /// The prefix cache's configuration (`[cache]`). A `host_bytes` of zero —
    /// the default — is the cache switched off, and the prompt path is then
    /// byte for byte the one before it.
    pub cache: CacheConfig,
    /// The drafted decode loop (`[speculation]`). Speculation off — the default
    /// — leaves the core's row bound at 0 and the decode loop as it was.
    pub speculation: SpeculationConfig,
}

/// The startup warm-up: one short prefill and a few decode steps, run after
/// the load and before the engine reports ready.
///
/// The reason it exists is the expert pool. A rank's pool starts empty, so the
/// first sequence's example is the one that fetches its hot experts from the
/// checkpoint: SRV-1's smoke measured a **7.0 s** first-request TTFT against
/// **0.69 s** for the same request warm. That cost belongs at boot, where
/// `/healthz` is 503, not on the operator's first turn.
///
/// The pass is one sequence: the prompt's prefill and `decode_steps` decode
/// steps, each fed the argmax the previous row produced, then the sequence is
/// closed. It emits no token, moves no request counter and is not visible to
/// the queue: it is a warm-up, not a request.
pub struct Warmup {
    /// Token ids of the warm-up prompt.
    pub prompt_tokens: Vec<u32>,
    /// Decode steps after the warm-up prefill (`0` warms the prefill alone).
    pub decode_steps: u32,
}

/// The engine as the control plane sees it.
///
/// The real work runs on a dedicated thread ([`engine_thread`]); this handle is
/// the queue, the cancellation flags and the state machine the `Engine` methods
/// read.
pub struct LocalEngine {
    inner: Arc<Inner>,
    version: String,
}

impl LocalEngine {
    /// Starts the engine: the checkpoint loads on the engine thread, so this
    /// returns before the four cards are filled and [`Engine::ready`] is false
    /// until the load and the four rank workers are up.
    ///
    /// Refuses — synchronously, before any device is opened — when
    /// `INFERNO_SHARD_LOAD` is not `1`.
    pub fn start(config: LocalConfig) -> Result<Arc<Self>, EngineError> {
        if std::env::var(SHARD_LOAD_VARIABLE).as_deref() != Ok("1") {
            return Err(EngineError::Failed(format!(
                "the local engine copies the checkpoint into four cards: set \
                 {SHARD_LOAD_VARIABLE}=1 to opt in"
            )));
        }
        if config.context_tokens == 0 {
            return Err(EngineError::Failed(
                "max_context must be at least one token".to_owned(),
            ));
        }
        config
            .speculation
            .validate()
            .map_err(|error| EngineError::Failed(format!("speculation: {error}")))?;
        if let Some(warmup) = config.warmup.as_ref() {
            if warmup.prompt_tokens.is_empty() {
                return Err(EngineError::Failed(
                    "the warm-up prompt must hold at least one token".to_owned(),
                ));
            }
            // The pass is one sequence: the prompt's rows and one row per step.
            let rows = warmup.prompt_tokens.len() as u64 + u64::from(warmup.decode_steps);
            if rows > u64::from(config.context_tokens) {
                return Err(EngineError::Failed(format!(
                    "the warm-up needs {rows} rows of the {} token context",
                    config.context_tokens
                )));
            }
        }
        let inner = Arc::new(Inner::new(config));
        let template = Arc::clone(&inner);
        let thread = std::thread::Builder::new()
            .name("inferno-engine".to_owned())
            .spawn(move || engine_thread(template))
            .map_err(|error| {
                EngineError::Failed(format!("cannot start the engine thread: {error}"))
            })?;
        *inner.lock_thread() = Some(thread);
        Ok(Arc::new(Self {
            inner,
            version: format!("inferno-local {}", env!("CARGO_PKG_VERSION")),
        }))
    }
}

impl Drop for LocalEngine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl Engine for LocalEngine {
    fn version(&self) -> String {
        self.version.clone()
    }

    fn submit(&self, req_id: u64, request: GenerateRequest) -> Result<(), EngineError> {
        let mut state = self.inner.lock_state();
        // Not ready — still loading, permanently failed, or already shut down —
        // is the 503 the transport maps `NotInitialised` to; `/healthz` carries
        // the reason ([`Engine::not_ready_reason`]).
        if !matches!(state.phase, Phase::Ready) || state.stop {
            return Err(EngineError::NotInitialised);
        }
        state.queue.push_back(Queued { req_id, request });
        self.inner.wake.notify_one();
        Ok(())
    }

    fn cancel(&self, req_id: u64) -> Result<(), EngineError> {
        let mut state = self.inner.lock_state();
        // A request waiting in the queue never reaches the device: dropping it
        // from the queue frees its slot's place at once.
        if let Some(index) = state
            .queue
            .iter()
            .position(|queued| queued.req_id == req_id)
        {
            state.queue.remove(index);
            self.inner
                .stats
                .requests_cancelled
                .fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        // A running request is flagged; the decode loop reads the flag between
        // steps (a step cannot be interrupted inside the core) and closes the
        // sequence as soon as it returns.
        if let Some(running) = state.running.as_ref()
            && running.req_id == req_id
        {
            running.cancel.store(true, Ordering::Release);
            return Ok(());
        }
        Err(EngineError::UnknownRequest(req_id))
    }

    fn metrics_json(&self) -> String {
        let (queue_depth, slot_busy) = match self.inner.state.lock() {
            Ok(state) => (state.queue.len() as u64, u64::from(state.running.is_some())),
            Err(poisoned) => {
                let state = poisoned.into_inner();
                (state.queue.len() as u64, u64::from(state.running.is_some()))
            }
        };
        let stats = &self.inner.stats;
        let cache = &stats.cache;
        let spec = &stats.speculation;
        let spec_rounds = spec.rounds.load(Ordering::Relaxed);
        let spec_drafts = spec.drafts.load(Ordering::Relaxed);
        let spec_accepted = spec.accepted.load(Ordering::Relaxed);
        let spec_emitted = spec.emitted.load(Ordering::Relaxed);
        let spec_refills = spec.refills.load(Ordering::Relaxed);
        let spec_refill_ns = spec.refill_ns.load(Ordering::Relaxed);
        let mut document = serde_json::json!({
            "inferno_gpu_local_tokens_generated":
                stats.tokens_generated.load(Ordering::Relaxed),
            "inferno_gpu_local_requests_completed":
                stats.requests_completed.load(Ordering::Relaxed),
            "inferno_gpu_local_requests_cancelled":
                stats.requests_cancelled.load(Ordering::Relaxed),
            "inferno_gpu_local_prefill_tokens":
                stats.prefill_tokens.load(Ordering::Relaxed),
            "inferno_gpu_local_decode_steps":
                stats.decode_steps.load(Ordering::Relaxed),
            "inferno_gpu_local_warmup_ms": stats.warmup_ms.load(Ordering::Relaxed),
            "inferno_gpu_local_queue_depth": queue_depth,
            "inferno_gpu_local_slot_busy": slot_busy,
            "inferno_gpu_local_ready": u64::from(self.ready()),
            "inferno_gpu_local_cache_hits": cache.hits.load(Ordering::Relaxed),
            "inferno_gpu_local_cache_misses": cache.misses.load(Ordering::Relaxed),
            "inferno_gpu_local_cache_cached_tokens":
                cache.cached_tokens.load(Ordering::Relaxed),
            "inferno_gpu_local_cache_restore_ns": cache.restore_ns.load(Ordering::Relaxed),
            "inferno_gpu_local_cache_imported_blocks":
                cache.imported_blocks.load(Ordering::Relaxed),
            "inferno_gpu_local_cache_banked_blocks":
                cache.banked_blocks.load(Ordering::Relaxed),
            "inferno_gpu_local_cache_parked_bytes":
                cache.parked_bytes.load(Ordering::Relaxed),
            "inferno_gpu_local_cache_parked_blocks":
                cache.parked_blocks.load(Ordering::Relaxed),
            "inferno_gpu_local_cache_evictions": cache.evictions.load(Ordering::Relaxed),
            "inferno_gpu_local_cache_sessions": cache.sessions.load(Ordering::Relaxed),
            "inferno_gpu_local_cache_ladder": cache.ladder.load(Ordering::Relaxed),
            "inferno_gpu_local_spec_rounds": spec_rounds,
            "inferno_gpu_local_spec_suffix_rounds":
                spec.suffix_rounds.load(Ordering::Relaxed),
            "inferno_gpu_local_spec_drafts": spec_drafts,
            "inferno_gpu_local_spec_accepted": spec_accepted,
            "inferno_gpu_local_spec_emitted": spec_emitted,
            "inferno_gpu_local_spec_refills": spec_refills,
            "inferno_gpu_local_spec_refill_ns": spec_refill_ns,
            "inferno_gpu_local_spec_draft_ns": spec.draft_ns.load(Ordering::Relaxed),
            "inferno_gpu_local_spec_verify_ns": spec.verify_ns.load(Ordering::Relaxed),
            "inferno_gpu_local_spec_draft_prefill_ns":
                spec.draft_prefill_ns.load(Ordering::Relaxed),
            // The ratios an operator reads, from the sums above: acceptance is
            // the share of proposed drafts the target agreed with, tokens per
            // round is the emitted ids a round, depth is the mean drafts a
            // round ran at and the refill is the mean rollback wall of a
            // rejected round.
            "inferno_gpu_local_spec_acceptance": ratio(spec_accepted, spec_drafts),
            "inferno_gpu_local_spec_tokens_per_round": ratio(spec_emitted, spec_rounds),
            "inferno_gpu_local_spec_depth":
                ratio(spec.depth.load(Ordering::Relaxed), spec_rounds),
            "inferno_gpu_local_spec_refill_ms": ratio(spec_refill_ns, spec_refills) / 1e6,
        });
        {
            let fields = document.as_object_mut().expect("the metrics are an object");
            for (name, value) in [
                (
                    "lookup_primary",
                    spec.lookup_primary.load(Ordering::Relaxed),
                ),
                ("lookup_long", spec.lookup_long.load(Ordering::Relaxed)),
                ("lookup_short", spec.lookup_short.load(Ordering::Relaxed)),
                ("lookup_miss", spec.lookup_miss.load(Ordering::Relaxed)),
                (
                    "lookup_agreement",
                    spec.lookup_agreement.load(Ordering::Relaxed),
                ),
                ("gate_passed", spec.gate_passed.load(Ordering::Relaxed)),
                ("gate_refused", spec.gate_refused.load(Ordering::Relaxed)),
                (
                    "sampled_compare_rounds",
                    spec.sampled_compare_rounds.load(Ordering::Relaxed),
                ),
                (
                    "sampled_drawn_rounds",
                    spec.sampled_drawn_rounds.load(Ordering::Relaxed),
                ),
                ("residuals", spec.residuals.load(Ordering::Relaxed)),
            ] {
                fields.insert(
                    format!("inferno_gpu_local_spec_{name}"),
                    serde_json::json!(value),
                );
            }
            for index in 0..MTP_K_MAX {
                fields.insert(
                    format!("inferno_gpu_local_spec_pos{}_tested", index + 1),
                    serde_json::json!(spec.position_tested[index].load(Ordering::Relaxed)),
                );
                fields.insert(
                    format!("inferno_gpu_local_spec_pos{}_accepted", index + 1),
                    serde_json::json!(spec.position_accepted[index].load(Ordering::Relaxed)),
                );
            }
            for (name, tested, accepted) in [
                (
                    "suffix",
                    &spec.position_suffix_tested,
                    &spec.position_suffix_accepted,
                ),
                (
                    "mtp",
                    &spec.position_mtp_tested,
                    &spec.position_mtp_accepted,
                ),
                (
                    "compare",
                    &spec.position_compare_tested,
                    &spec.position_compare_accepted,
                ),
                (
                    "drawn",
                    &spec.position_drawn_tested,
                    &spec.position_drawn_accepted,
                ),
            ] {
                for index in 0..MTP_K_MAX {
                    fields.insert(
                        format!("inferno_gpu_local_spec_pos{}_{name}_tested", index + 1),
                        serde_json::json!(tested[index].load(Ordering::Relaxed)),
                    );
                    fields.insert(
                        format!("inferno_gpu_local_spec_pos{}_{name}_accepted", index + 1),
                        serde_json::json!(accepted[index].load(Ordering::Relaxed)),
                    );
                }
            }
            for index in 0..MTP_K_MAX {
                fields.insert(
                    format!("inferno_gpu_local_spec_pos{}_residual", index + 1),
                    serde_json::json!(spec.position_residual[index].load(Ordering::Relaxed)),
                );
            }
            for (depth, counter) in spec.rounds_at_depth.iter().enumerate() {
                fields.insert(
                    format!("inferno_gpu_local_spec_rounds_k{depth}"),
                    serde_json::json!(counter.load(Ordering::Relaxed)),
                );
            }
        }
        document.to_string()
    }

    fn ready(&self) -> bool {
        matches!(self.inner.lock_state().phase, Phase::Ready)
    }

    fn not_ready_reason(&self) -> Option<String> {
        let state = self.inner.lock_state();
        match &state.phase {
            Phase::Loading => Some("the checkpoint is loading".to_owned()),
            Phase::Failed(message) => Some(message.clone()),
            Phase::Stopped => Some("the engine is shut down".to_owned()),
            Phase::Ready if state.stop => Some("the engine is shutting down".to_owned()),
            Phase::Ready => None,
        }
    }

    /// The prefix cache's admission question, asked before a permit is taken.
    ///
    /// A request that names a session is refused when the blocks its prompt
    /// would pin cannot fit `cache_host_bytes`, with the budget in the detail.
    /// A request without a session pins nothing and is always admitted: its
    /// blocks are the cache's own attempt, which evicts rather than refuses.
    fn admit_request(&self, prompt_tokens: u32, session: Option<&str>) -> Result<(), String> {
        if session.is_none() {
            return Ok(());
        }
        let budget = self
            .inner
            .cache_budget
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match budget.as_ref() {
            Some(budget) => budget
                .refusal(prompt_tokens)
                .map_err(|refusal| refusal.to_string()),
            None => Ok(()),
        }
    }

    fn shutdown(&self) {
        {
            let mut state = self.inner.lock_state();
            state.stop = true;
            self.inner.wake.notify_all();
        }
        let Some(thread) = self.inner.lock_thread().take() else {
            return;
        };
        // Still loading: the copy cannot be interrupted inside the core, and the
        // process is going away, so let the loader finish (or die with the
        // process) rather than holding the shutdown for a whole load.
        if !matches!(self.inner.lock_state().phase, Phase::Loading) {
            let _ = thread.join();
        }
    }
}

/// Where the engine is in its life.
enum Phase {
    /// The checkpoint is being loaded and the rank workers started.
    Loading,
    /// Four rank workers are up and the queue is served.
    Ready,
    /// The load failed or a rank worker was lost; `ready()` is false for good.
    Failed(String),
    /// The engine thread has exited.
    Stopped,
}

/// One request waiting for the slot.
struct Queued {
    req_id: u64,
    request: GenerateRequest,
}

/// The one request the slot is serving.
struct Running {
    req_id: u64,
    /// Set by [`Engine::cancel`]; read by the decode loop between steps.
    cancel: Arc<AtomicBool>,
}

/// The queue, the running request and the life state, under one lock.
struct State {
    phase: Phase,
    queue: VecDeque<Queued>,
    running: Option<Running>,
    /// Set by [`Engine::shutdown`]; the engine thread exits after the request
    /// it is serving, if any.
    stop: bool,
}

/// The engine's own counters, exported through `metrics_json`.
struct Stats {
    tokens_generated: AtomicU64,
    requests_completed: AtomicU64,
    requests_cancelled: AtomicU64,
    prefill_tokens: AtomicU64,
    decode_steps: AtomicU64,
    /// Wall time of the startup warm-up, in whole milliseconds (`0` when the
    /// configuration turned it off).
    warmup_ms: AtomicU64,
    /// The prefix cache's counters, copied out of the cache after every request
    /// so a scrape reads one consistent snapshot (`inferno_gpu_local_cache_*`).
    cache: CacheCounters,
    /// The drafted decode loop's counters (`inferno_gpu_local_spec_*`).
    speculation: SpecCounters,
}

/// The drafted decode loop's published counters.
///
/// The sums are the facts; the ratios an operator reads (`acceptance`,
/// `tokens_per_round`, the mean depth, the mean refill) are computed from them
/// in `metrics_json`, so a scrape cannot see a mean of two different windows.
#[derive(Default)]
struct SpecCounters {
    /// Rounds the loop ran (a plain arm's one-row forward is a round too).
    rounds: AtomicU64,
    /// Drafts the rounds proposed.
    drafts: AtomicU64,
    /// Drafts the target's own rows agreed with.
    accepted: AtomicU64,
    /// Ids the rounds emitted: a round's accepted drafts plus the target's own
    /// id for the first position the drafts did not cover.
    emitted: AtomicU64,
    /// Drafts a round ran at, summed over the rounds: the mean depth is
    /// `depth / rounds`.
    depth: AtomicU64,
    /// Rounds a draft did not stand in: what a refill paid for.
    refills: AtomicU64,
    /// Wall of the reject-free rollback (`restore_row`) over those rounds.
    refill_ns: AtomicU64,
    /// Wall of the MTP chain's draft steps (module pass and band rendezvous).
    draft_ns: AtomicU64,
    /// Wall of the verify forwards (the plain arm's one row included).
    verify_ns: AtomicU64,
    /// Wall of the draft module's KV fill over the prompts.
    draft_prefill_ns: AtomicU64,
    /// Rounds the suffix drafter proposed the drafts for (the rest ran the
    /// module or a plain step): the served counterpart of the offline
    /// evaluator's matched-round count.
    suffix_rounds: AtomicU64,
    /// Rounds that ran at each draft depth, indexed by `drafts.len()` (`0` is a
    /// plain one-row step, `1..=MTP_K_MAX` a drafted round): the served
    /// counterpart of the per-forward log's row-count sequence, and the direct
    /// check of which depth the adaptive rule picked on each prompt.
    rounds_at_depth: [AtomicU64; MTP_K_MAX + 1],
    /// Rounds that reached draft position `i` (every draft before it stood).
    position_tested: [AtomicU64; MTP_K_MAX],
    /// Rounds where draft position `i` itself stood.
    position_accepted: [AtomicU64; MTP_K_MAX],
    /// Suffix lookup outcomes, one per round that attempted the lookup.
    lookup_primary: AtomicU64,
    lookup_long: AtomicU64,
    lookup_short: AtomicU64,
    lookup_miss: AtomicU64,
    lookup_agreement: AtomicU64,
    /// Greedy single-occurrence corroboration outcomes.
    gate_passed: AtomicU64,
    gate_refused: AtomicU64,
    /// Sampled rounds by proposal rule; residuals are first rejections in a
    /// drawn round, where the target residual supplied the emitted id.
    sampled_compare_rounds: AtomicU64,
    sampled_drawn_rounds: AtomicU64,
    residuals: AtomicU64,
    /// Acceptance by drafter and by sampled proposal rule.
    position_suffix_tested: [AtomicU64; MTP_K_MAX],
    position_suffix_accepted: [AtomicU64; MTP_K_MAX],
    position_mtp_tested: [AtomicU64; MTP_K_MAX],
    position_mtp_accepted: [AtomicU64; MTP_K_MAX],
    position_compare_tested: [AtomicU64; MTP_K_MAX],
    position_compare_accepted: [AtomicU64; MTP_K_MAX],
    position_drawn_tested: [AtomicU64; MTP_K_MAX],
    position_drawn_accepted: [AtomicU64; MTP_K_MAX],
    position_residual: [AtomicU64; MTP_K_MAX],
}

impl SpecCounters {
    /// Counts one round: the ids it proposed and kept, the depth it ran at and
    /// the walls of its halves.
    fn record(&self, round: &DraftedRound) {
        let drafted = round.verify.as_ref().map_or(0, |verify| verify.drafted);
        let verify_ns = round
            .verify
            .as_ref()
            .map_or(round.step_ns, |verify| verify.verify_ns);
        let refill_ns = round.verify.as_ref().map_or(0, |verify| verify.refill_ns);
        let draft_ns = round
            .mtp
            .as_ref()
            .map_or(0, |mtp| {
                mtp.draft_ns
                    .iter()
                    .chain(mtp.band_ns.iter())
                    .fold(0u64, |sum, nanos| sum.saturating_add(*nanos))
            })
            .saturating_add(round.probe_ns);
        let depth = u64::try_from(round.drafts.len()).unwrap_or(0);
        let count = |value: usize| u64::try_from(value).unwrap_or(0);
        let stood = count(usize::try_from(drafted).unwrap_or(usize::MAX));
        for index in 0..round.drafts.len().min(MTP_K_MAX) {
            if index as u64 > stood {
                break;
            }
            self.position_tested[index].fetch_add(1, Ordering::Relaxed);
            let accepted = (index as u64) < stood;
            if accepted {
                self.position_accepted[index].fetch_add(1, Ordering::Relaxed);
            }
            let by_kind = match round.kind {
                DrafterKind::Suffix => {
                    (&self.position_suffix_tested, &self.position_suffix_accepted)
                }
                DrafterKind::Mtp => (&self.position_mtp_tested, &self.position_mtp_accepted),
                DrafterKind::Plain => continue,
            };
            by_kind.0[index].fetch_add(1, Ordering::Relaxed);
            if accepted {
                by_kind.1[index].fetch_add(1, Ordering::Relaxed);
            }
            if let Some(sampled) = round.diag.sampled {
                let (tested, accepted_by_rule) = if sampled.drawn {
                    (&self.position_drawn_tested, &self.position_drawn_accepted)
                } else {
                    (
                        &self.position_compare_tested,
                        &self.position_compare_accepted,
                    )
                };
                tested[index].fetch_add(1, Ordering::Relaxed);
                if accepted {
                    accepted_by_rule[index].fetch_add(1, Ordering::Relaxed);
                }
                if sampled.residual && index as u64 == stood {
                    self.position_residual[index].fetch_add(1, Ordering::Relaxed);
                    self.residuals.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        match round.diag.suffix {
            SuffixLookup::Primary { long_only: false } => {
                self.lookup_primary.fetch_add(1, Ordering::Relaxed);
            }
            SuffixLookup::Primary { long_only: true } => {
                self.lookup_long.fetch_add(1, Ordering::Relaxed);
            }
            SuffixLookup::Short => {
                self.lookup_short.fetch_add(1, Ordering::Relaxed);
            }
            SuffixLookup::Miss => {
                self.lookup_miss.fetch_add(1, Ordering::Relaxed);
            }
            SuffixLookup::Agreement { .. } => {
                self.lookup_agreement.fetch_add(1, Ordering::Relaxed);
            }
            SuffixLookup::NotAttempted => {}
        }
        match round.diag.gate {
            Corroboration::Passed => {
                self.gate_passed.fetch_add(1, Ordering::Relaxed);
            }
            Corroboration::Refused => {
                self.gate_refused.fetch_add(1, Ordering::Relaxed);
            }
            Corroboration::NotAttempted => {}
        }
        match round.diag.sampled {
            Some(sampled) if sampled.drawn => {
                self.sampled_drawn_rounds.fetch_add(1, Ordering::Relaxed);
            }
            Some(_) => {
                self.sampled_compare_rounds.fetch_add(1, Ordering::Relaxed);
            }
            None => {}
        }
        if round.kind == DrafterKind::Suffix {
            self.suffix_rounds.fetch_add(1, Ordering::Relaxed);
        }
        self.rounds_at_depth[round.drafts.len().min(MTP_K_MAX)].fetch_add(1, Ordering::Relaxed);
        self.rounds.fetch_add(1, Ordering::Relaxed);
        self.drafts.fetch_add(depth, Ordering::Relaxed);
        self.accepted
            .fetch_add(u64::from(drafted), Ordering::Relaxed);
        self.emitted
            .fetch_add(count(round.emitted.len()), Ordering::Relaxed);
        self.depth.fetch_add(depth, Ordering::Relaxed);
        self.verify_ns.fetch_add(verify_ns, Ordering::Relaxed);
        self.draft_ns.fetch_add(draft_ns, Ordering::Relaxed);
        if refill_ns > 0 {
            self.refills.fetch_add(1, Ordering::Relaxed);
            self.refill_ns.fetch_add(refill_ns, Ordering::Relaxed);
        }
    }
}

/// A sum over a count, or `0.0` before the first count: the ratio form the
/// speculation metrics publish (`acceptance`, `tokens_per_round`, mean depth).
fn ratio(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

/// The prefix cache's published counters.
#[derive(Default)]
struct CacheCounters {
    hits: AtomicU64,
    misses: AtomicU64,
    cached_tokens: AtomicU64,
    restore_ns: AtomicU64,
    imported_blocks: AtomicU64,
    banked_blocks: AtomicU64,
    parked_bytes: AtomicU64,
    parked_blocks: AtomicU64,
    evictions: AtomicU64,
    sessions: AtomicU64,
    ladder: AtomicU64,
}

impl Stats {
    fn new() -> Self {
        Self {
            tokens_generated: AtomicU64::new(0),
            requests_completed: AtomicU64::new(0),
            requests_cancelled: AtomicU64::new(0),
            prefill_tokens: AtomicU64::new(0),
            decode_steps: AtomicU64::new(0),
            warmup_ms: AtomicU64::new(0),
            cache: CacheCounters::default(),
            speculation: SpecCounters::default(),
        }
    }
}

/// Copies the cache's counters into the published ones: the engine thread is
/// the only writer, the transport reads them under no lock.
fn publish_cache_stats(inner: &Inner, cache: Option<&PrefixCache>) {
    let counters = &inner.stats.cache;
    let snapshot = cache.map(PrefixCache::snapshot).unwrap_or_default();
    for (counter, value) in [
        (&counters.hits, snapshot.hits),
        (&counters.misses, snapshot.misses),
        (&counters.cached_tokens, snapshot.cached_tokens),
        (&counters.restore_ns, snapshot.restore_ns),
        (&counters.imported_blocks, snapshot.imported_blocks),
        (&counters.banked_blocks, snapshot.banked_blocks),
        (&counters.parked_bytes, snapshot.parked_bytes),
        (&counters.parked_blocks, snapshot.parked_blocks),
        (&counters.evictions, snapshot.evictions),
        (&counters.sessions, snapshot.sessions),
        (&counters.ladder, snapshot.ladder_captured),
    ] {
        counter.store(value, Ordering::Relaxed);
    }
}

/// `INFERNO_SAMPLED_SPEC`: whether a sampled request may run the drafted loop
/// (W20-SAMP, production default since W21-DEFAULTS). Absent, empty or any
/// value other than an explicit off value turns it on; `0`, `off`, `false` and
/// `no` turn it off. Read once at engine start, like `INFERNO_MTP_K`.
const SAMPLED_SPEC_VARIABLE: &str = "INFERNO_SAMPLED_SPEC";

/// The value half of the default-on sampled-spec switch.
fn sampled_spec_value(value: Option<&str>) -> bool {
    let value = value.map(|value| value.trim().to_ascii_lowercase());
    !matches!(value.as_deref(), Some("0" | "off" | "false" | "no"))
}

/// Whether the sampled drafted loop is switched on in this process.
fn sampled_spec_enabled() -> bool {
    sampled_spec_value(std::env::var(SAMPLED_SPEC_VARIABLE).ok().as_deref())
}

/// Everything the engine handle and the engine thread share.
struct Inner {
    config: LocalConfig,
    /// `INFERNO_SAMPLED_SPEC`, read once at start: whether a sampled, narrow
    /// request may run drafted rounds (`speculation_refusal`).
    sampled_spec: bool,
    state: Mutex<State>,
    wake: Condvar,
    stats: Stats,
    thread: Mutex<Option<JoinHandle<()>>>,
    /// The cache's admission numbers, published once the core has answered
    /// them: the transport asks [`Engine::admit_request`] before it takes a
    /// permit, and that question needs the core's block bytes.
    cache_budget: Mutex<Option<CacheBudget>>,
    /// The prompt-scoped realized-ids table the depth ladder carries from one
    /// request of a prompt to its next (`LadderMemory`).
    ladder: Arc<LadderMemory>,
}

impl Inner {
    fn new(config: LocalConfig) -> Self {
        Self {
            config,
            sampled_spec: sampled_spec_enabled(),
            state: Mutex::new(State {
                phase: Phase::Loading,
                queue: VecDeque::new(),
                running: None,
                stop: false,
            }),
            wake: Condvar::new(),
            stats: Stats::new(),
            thread: Mutex::new(None),
            cache_budget: Mutex::new(None),
            ladder: Arc::new(LadderMemory::new()),
        }
    }

    /// The state lock. A panic while the state was locked cannot corrupt the
    /// queue's invariants (every method takes and releases it in one step), so
    /// the poison is recovered rather than propagated.
    fn lock_state(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn lock_thread(&self) -> MutexGuard<'_, Option<JoinHandle<()>>> {
        self.thread
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Moves the engine to `phase`, waking any waiter.
    fn set_phase(&self, phase: Phase) {
        self.lock_state().phase = phase;
        self.wake.notify_all();
    }

    /// Waits for the request the slot should serve next, or `None` on shutdown.
    fn next_request(&self) -> Option<(u64, GenerateRequest, Arc<AtomicBool>)> {
        let mut state = self.lock_state();
        loop {
            if let Some(queued) = state.queue.pop_front() {
                let cancel = Arc::new(AtomicBool::new(false));
                state.running = Some(Running {
                    req_id: queued.req_id,
                    cancel: Arc::clone(&cancel),
                });
                return Some((queued.req_id, queued.request, cancel));
            }
            if state.stop {
                return None;
            }
            state = match self.wake.wait(state) {
                Ok(state) => state,
                Err(poisoned) => poisoned.into_inner(),
            };
        }
    }

    /// Frees the slot after a request ended.
    fn finish_request(&self) {
        self.lock_state().running = None;
    }
}

/// The engine thread: load the checkpoint, then serve the queue in FIFO order.
fn engine_thread(inner: Arc<Inner>) {
    let cluster = match open_cluster(&inner.config) {
        Ok(cluster) => cluster,
        Err(message) => {
            tracing::error!(%message, "the local engine failed to load");
            inner.set_phase(Phase::Failed(message));
            // Nothing to serve: wait for `shutdown`, then exit.
            let mut state = inner.lock_state();
            while !state.stop {
                state = match inner.wake.wait(state) {
                    Ok(state) => state,
                    Err(poisoned) => poisoned.into_inner(),
                };
            }
            state.phase = Phase::Stopped;
            return;
        }
    };
    // The prefix cache, built from the core's own answers: the block bytes and
    // the checkpoint reserve are the core's to state, and a deployment that
    // reserved no checkpoint sets cannot cache a prefix at all (the recurrence
    // has nowhere to be restored from), so it is refused here rather than
    // discovered at the first hit.
    let mut cache = match build_cache(&cluster, &inner.config) {
        Ok(cache) => cache,
        Err(message) => {
            tracing::error!(%message, "the local engine's prefix cache is refused");
            halt_failed(&inner, cluster, ServeFailure::request(message));
            return;
        }
    };
    inner
        .cache_budget
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone_from(&cache.as_ref().map(PrefixCache::budget));
    publish_cache_stats(&inner, cache.as_ref());
    // The warm-up runs before `Ready`, so `/healthz` (and `/readyz`) answer 503
    // with `not_ready_reason` while the pools are cold. A warm-up that cannot
    // run means the engine cannot serve: the failure is kept as the reason.
    match warm_up(&cluster, inner.config.warmup.as_ref()) {
        Ok(millis) => {
            inner.stats.warmup_ms.store(millis, Ordering::Relaxed);
        }
        Err(failure) => {
            tracing::error!(
                message = %failure.message,
                lost = failure.lost,
                "the local engine's warm-up failed"
            );
            halt_failed(&inner, cluster, failure);
            return;
        }
    }
    inner.set_phase(Phase::Ready);
    tracing::info!(
        context_tokens = inner.config.context_tokens,
        ranks = cluster.parties(),
        warmup_ms = inner.stats.warmup_ms.load(Ordering::Relaxed),
        cache = cache.is_some(),
        "the local engine is ready"
    );
    let mut poisoned = false;
    while let Some((req_id, request, cancel)) = inner.next_request() {
        // A client that went away while the request was queued costs no device
        // work: its channel is closed and it never held the slot.
        if request.sink.is_closed() || cancel.load(Ordering::Acquire) {
            inner
                .stats
                .requests_cancelled
                .fetch_add(1, Ordering::Relaxed);
            inner.finish_request();
            continue;
        }
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            serve_request(&cluster, &inner, &mut cache, request, &cancel)
        })) {
            Ok(Ok(outcome)) => {
                match outcome {
                    ServeOutcome::Completed(_) => {
                        inner
                            .stats
                            .requests_completed
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    ServeOutcome::Cancelled | ServeOutcome::ClientGone => {
                        inner
                            .stats
                            .requests_cancelled
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }
                tracing::debug!(req_id, ?outcome, "request finished");
            }
            Ok(Err(failure)) => {
                tracing::error!(
                    req_id,
                    message = %failure.message,
                    lost = failure.lost,
                    "the local engine failed a request"
                );
                inner
                    .stats
                    .requests_cancelled
                    .fetch_add(1, Ordering::Relaxed);
                if failure.lost {
                    // A rank is gone or wedged: the model state is unknown and
                    // no later request can be served. Every queued request is
                    // failed too, and `/healthz` turns red.
                    poisoned = true;
                    poison(&inner, failure.message);
                }
            }
            Err(_) => {
                // A panic in this thread leaves the four ranks mid-protocol: the
                // cluster is lost, and the engine is not ready again.
                poisoned = true;
                poison(
                    &inner,
                    "the engine thread panicked while serving a request".to_owned(),
                );
            }
        }
        publish_cache_stats(&inner, cache.as_ref());
        inner.finish_request();
        if poisoned {
            break;
        }
    }

    if poisoned {
        // A live worker may still be inside a driver call on the models this
        // cluster owns: dropping them would be undefined behaviour, and joining
        // a wedged worker would hold the shutdown open. The process is exiting,
        // so the whole cluster is leaked deliberately; the phase keeps the
        // failure that poisoned it.
        tracing::error!("the local engine cluster is lost; leaking it instead of dropping it");
        std::mem::forget(cluster);
    } else {
        // `RankCluster::drop` stops the four workers, joins them and then drops
        // the models, the device sessions and the plan in that order.
        drop(cluster);
        inner.set_phase(Phase::Stopped);
    }
}

/// Runs the configured warm-up pass and answers its wall time in milliseconds.
///
/// `None` is the warm-up turned off (`0`), not a failure. Every path that
/// opened a sequence closes it, so a warm-up that fails half way still leaves
/// the four ranks with no sequence open — the same rule [`serve_request`]
/// follows.
fn warm_up(cluster: &RankCluster, warmup: Option<&Warmup>) -> Result<u64, ServeFailure> {
    let Some(warmup) = warmup else {
        return Ok(0);
    };
    let started = Instant::now();
    let prompt: Arc<[u32]> = Arc::from(warmup.prompt_tokens.clone());
    let outcome = warm_up_sequence(cluster, prompt, warmup.decode_steps);
    match (outcome, close_on_ranks(cluster)) {
        (Ok(()), Ok(())) => {}
        (Ok(()), Err(lost)) => return Err(lost),
        (Err(failure), Ok(())) => return Err(failure),
        (Err(mut failure), Err(lost)) => {
            failure.message = format!("{}; then {}", failure.message, lost.message);
            failure.lost |= lost.lost;
            return Err(failure);
        }
    }
    let elapsed = started.elapsed();
    let millis = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
    tracing::info!(
        ms = elapsed.as_secs_f64() * 1000.0,
        prompt_tokens = warmup.prompt_tokens.len(),
        decode_steps = warmup.decode_steps,
        "the local engine warm-up finished"
    );
    Ok(millis)
}

/// The warm-up's device work: the prompt's prefill and `steps` decode steps,
/// each fed the argmax of the row the previous one produced.
fn warm_up_sequence(
    cluster: &RankCluster,
    prompt: Arc<[u32]>,
    steps: u32,
) -> Result<(), ServeFailure> {
    let mut token = open_on_ranks(cluster, prompt, false)?.next_token;
    for _ in 0..steps {
        token = step_on_ranks(cluster, token, false)?.next_token;
    }
    Ok(())
}

/// Fails the engine's state ([`poison`]) and holds the engine thread until
/// `shutdown`.
///
/// Used when the engine cannot start serving at all (the warm-up failed): the
/// phase keeps the failure and is only overwritten by `Stopped` once a shutdown
/// asks for it, so `/healthz` answers with the reason rather than with "the
/// engine is shut down". A `lost` cluster is leaked rather than dropped — a
/// worker that is gone may still be inside a driver call on the models it owns,
/// and joining a wedged one would hold the shutdown open — while a cluster that
/// merely refused the warm-up is dropped normally.
fn halt_failed(inner: &Inner, cluster: RankCluster, failure: ServeFailure) {
    poison(inner, failure.message);
    if failure.lost {
        tracing::error!("the local engine cluster is lost; leaking it instead of dropping it");
        std::mem::forget(cluster);
    } else {
        drop(cluster);
    }
    let mut state = inner.lock_state();
    while !state.stop {
        state = match inner.wake.wait(state) {
            Ok(state) => state,
            Err(poisoned) => poisoned.into_inner(),
        };
    }
    state.phase = Phase::Stopped;
}

/// Opens the checkpoint over the four ranks and starts their worker threads.
fn open_cluster(config: &LocalConfig) -> Result<RankCluster, String> {
    // **The core's decode-form row bound is read from the environment**, by the
    // plan (`core/src/mem/placement.zig` `mtpKRequested`, which places the draft
    // module and sizes its KV and indexer) and by `exec.Model.initLoaded` (which
    // binds it and sets `mtp_rows_max`), and there is no ABI for it. So the
    // configuration is the authority: the engine writes the depth its own
    // `[speculation]` section asks for before opening the plan, and `0` (the
    // default) is the shipped unassisted plan and forward, byte for byte.
    //
    // SAFETY: this runs on the engine thread before the four rank workers exist
    // and before the plan is opened, so nothing in this process is reading the
    // variable concurrently; the value is written once and never changes for
    // this engine's life.
    let row_bound = config.speculation.row_bound();
    unsafe { std::env::set_var(CORE_ROW_BOUND_VARIABLE, row_bound.to_string()) };
    tracing::info!(
        row_bound,
        enabled = config.speculation.enabled,
        drafter = ?config.speculation.drafter,
        k = config.speculation.k,
        adaptive = config.speculation.adaptive,
        "the speculative decode loop's row bound"
    );
    let mut plan = Session::open(&config.model_path, config.context_tokens)
        .map_err(|error| format!("the checkpoint plan is refused: {error}"))?;
    if plan.rank_count() as usize != RANKS {
        return Err(format!(
            "the layer split plans for {} ranks, this engine needs {RANKS}",
            plan.rank_count()
        ));
    }
    let mut devices: Vec<DeviceSession> = (0..plan.rank_count())
        .map(DeviceSession::open)
        .collect::<Result<_, _>>()
        .map_err(|error| format!("a device session is refused: {error}"))?;
    let options = LoadOptions::layer_split(config.context_tokens);
    let load = load_with(&mut plan, &config.model_path, &options, &mut devices)
        .map_err(|error| format!("the checkpoint load failed: {error}"))?;
    let mut models: Vec<LoadedModel> = Vec::with_capacity(RANKS);
    for (rank, device) in devices.iter_mut().enumerate() {
        let copies = load
            .ranks
            .get(rank)
            .ok_or_else(|| format!("rank {rank} was not loaded"))?
            .copies
            .clone();
        models.push(
            LoadedModel::open(&plan, device, rank as u32, &copies)
                .map_err(|error| format!("rank {rank} did not bind: {error}"))?,
        );
    }
    // The head gather's and the residual hop's rendezvous wait for all four, so
    // the join is what makes the split reachable at all.
    LoadedModel::connect_cluster(&mut models)
        .map_err(|error| format!("the four ranks did not join: {error}"))?;
    tracing::info!(
        bytes = load.bytes_total,
        elapsed_s = load.elapsed_ns as f64 / 1e9,
        "the checkpoint is loaded on four ranks"
    );

    let mut commands: Vec<Sender<RankCommand>> = Vec::with_capacity(RANKS);
    let mut replies: Vec<Receiver<RankReply>> = Vec::with_capacity(RANKS);
    let mut workers: Vec<JoinHandle<()>> = Vec::with_capacity(RANKS);
    let tail = RANKS - 1;
    for (rank, model) in models.iter_mut().enumerate() {
        // The borrow becomes the raw pointer here, before the closure: a closure
        // that touched `model` would capture `&mut LoadedModel`, which is `!Send`.
        let lent = RankModel(model);
        let (command_sender, command_receiver) = channel::<RankCommand>();
        let (reply_sender, reply_receiver) = channel::<RankReply>();
        let worker = match std::thread::Builder::new()
            .name(format!("inferno-rank-{rank}"))
            .spawn(move || {
                rank_main(
                    lent,
                    rank as u32,
                    rank == tail,
                    command_receiver,
                    reply_sender,
                )
            }) {
            Ok(worker) => worker,
            Err(error) => {
                // The workers already started hold raw pointers into `models`,
                // which is about to be dropped: stop them (dropping the senders
                // ends their `recv`) and join them first.
                drop(commands);
                for worker in workers.drain(..) {
                    let _ = worker.join();
                }
                return Err(format!("rank {rank}'s worker did not start: {error}"));
            }
        };
        commands.push(command_sender);
        replies.push(reply_receiver);
        workers.push(worker);
    }
    Ok(RankCluster {
        commands,
        replies,
        workers,
        models,
        devices,
        plan,
        files: load.files,
        bytes_total: load.bytes_total,
    })
}

/// Builds the prefix cache from the core's own answers, or `None` when the
/// configuration switched it off.
///
/// Every refusal is named, and each one is a configuration that could not
/// serve a hit:
///
/// * the ranks disagree on a block's row width (a split whose ranks hold
///   different indexed-layer scopes cannot be parked as one block);
/// * the deployment reserved no block checkpoints (`INFERNO_CHECKPOINTS`), so a
///   hit would have no recurrence to restore from;
/// * `prefill_tail_tokens` is wider than the plan's chunk bound, which would
///   split the pinned tail into two forwards and break the identity contract;
/// * `cache_device_bytes` cannot be paid for by the aggregate context budget
///   (`store::aggregate_fits`).
fn build_cache(cluster: &RankCluster, config: &LocalConfig) -> Result<Option<PrefixCache>, String> {
    let settings = &config.cache;
    if !settings.is_enabled() {
        return Ok(None);
    }
    if settings.block_tokens == 0 {
        return Err("cache block_tokens must be at least 1".to_owned());
    }
    let shapes = probe_shape(cluster, settings.block_tokens)?;
    let first = shapes
        .first()
        .copied()
        .ok_or_else(|| "no rank answered the shape probe".to_owned())?;
    for (rank, shape) in shapes.iter().enumerate() {
        if shape.block.block_tokens != settings.block_tokens {
            return Err(format!(
                "rank {rank} answered {}-token blocks, the configuration asks for {}",
                shape.block.block_tokens, settings.block_tokens
            ));
        }
        if shape.block.bytes_per_token != first.block.bytes_per_token
            || shape.block.block_bytes != first.block.block_bytes
        {
            return Err(format!(
                "rank {rank} holds {} B a token and the others {}: a parked block is one \
                 buffer per rank and the four must agree",
                shape.block.bytes_per_token, first.block.bytes_per_token
            ));
        }
        if shape.block.rows_ratio == 0
            || !settings.block_tokens.is_multiple_of(shape.block.rows_ratio)
        {
            return Err(format!(
                "block_tokens {} is not a multiple of the core's {} row ratio: an export \
                 that splits a pooled indexer row is refused",
                settings.block_tokens, shape.block.rows_ratio
            ));
        }
    }
    let checkpoints = shapes
        .iter()
        .map(|shape| shape.checkpoints)
        .min()
        .unwrap_or(0);
    if checkpoints == 0 {
        return Err(
            "the prefix cache needs block checkpoints and this deployment reserved none: set \
             INFERNO_CHECKPOINTS=N (1..=8) in the environment before starting, which reserves N \
             shadow sets a rank in the plan"
                .to_owned(),
        );
    }
    let chunk_max = first.chunk_max;
    if chunk_max == 0 {
        return Err("the plan states no chunk bound, so no prefill can be pinned".to_owned());
    }
    // **The pin's effective width is the chunk bound.** A tail wider than
    // `chunk_tokens_max` is walked in chunk-bound pieces anyway, and the width
    // the prompt's last row is computed in is `min(prefill_tail_tokens,
    // chunk_max)` — the shipped 24 k plan derives a 1,024-token chunk (the
    // measured throughput optimum), so that is the pinned width there. The tail
    // slice starts at the same place on the cold and the cached path either
    // way, which is what the identity contract needs.
    let tail = settings.prefill_tail_tokens.min(chunk_max);
    if tail != settings.prefill_tail_tokens {
        tracing::info!(
            configured = settings.prefill_tail_tokens,
            effective = tail,
            chunk_max,
            "the pinned tail is the plan's chunk bound"
        );
    }
    let rows = RowBytes {
        per_token: shapes.iter().map(|s| s.block.bytes_per_token).collect(),
        per_block: shapes.iter().map(|s| s.block.block_bytes).collect(),
        rows_ratio: first.block.rows_ratio,
    };
    let identity = ModelIdentity {
        path: config.model_path.display().to_string(),
        files: cluster.files,
        bytes_total: cluster.bytes_total,
        chunk_tokens: chunk_max,
        block_tokens: settings.block_tokens,
        bytes_per_token: rows.per_token.clone(),
    };
    let shape = CacheShape {
        rows,
        chunk_tokens: chunk_max,
        context_tokens: config.context_tokens,
        checkpoints,
    };
    let effective = CacheConfig {
        prefill_tail_tokens: tail,
        ..settings.clone()
    };
    let cache = PrefixCache::new(effective, identity, shape);
    // The aggregate rule: a cache-resident block is deducted from the same
    // context budget the slots are. One slot of `context_tokens` already uses
    // it, so a device budget is refused until P2 partitions the carve.
    let slot_context = u64::from(config.context_tokens);
    let cacheable = cache.rows().per_token.iter().sum::<u64>().max(1);
    let shared_tokens = settings.device_bytes / cacheable;
    if !crate::cache::aggregate_fits(slot_context, shared_tokens, slot_context) {
        return Err(format!(
            "cache_device_bytes {} cannot be paid for: a cache-resident block is deducted from \
             the aggregate context budget (sum(slot_context) + cached_tokens*7104/7620 <= \
             aggregate_context_tokens), and one {}-token slot already uses all of it",
            settings.device_bytes, config.context_tokens
        ));
    }
    tracing::info!(
        block_tokens = settings.block_tokens,
        prefill_tail_tokens = settings.prefill_tail_tokens,
        prefix_checkpoint_tokens = settings.prefix_checkpoint_tokens,
        cache_host_bytes = settings.host_bytes,
        checkpoints,
        bytes_per_token = cacheable,
        ladder = checkpoints,
        "the prefix cache is on"
    );
    Ok(Some(cache))
}

/// One rank's model, handed to that rank's worker thread.
///
/// `LoadedModel` is `!Send` because the core's CUDA context is one thread's at
/// a time; this wrapper is the claim that the pointer has exactly one thread
/// and stays valid for as long as that thread uses it.
struct RankModel(*mut LoadedModel);

// SAFETY: exactly one worker thread owns each rank's model for the cluster's
// whole life; the `Vec<LoadedModel>` the pointer names is never reallocated
// after the workers start, and `RankCluster::drop` joins every worker before
// dropping it (the poisoned path leaks the whole cluster instead). The core
// re-establishes the rank's CUDA context on every call.
unsafe impl Send for RankModel {}

/// One collective operation the engine thread asks every rank to perform.
///
/// `Clone` because the driver broadcasts the same command to all four ranks —
/// the layer split's rendezvous requires the stages to be called symmetrically.
#[derive(Debug, Clone)]
enum RankCommand {
    /// Open the rank's sequence over `prompt` (the prompt's chunked prefill).
    /// `gather` asks for the full logits row, which every stage takes part in.
    Open { prompt: Arc<[u32]>, gather: bool },
    /// Append `ids` at the sequence's position through the same prefill loop
    /// the open runs: a suffix, the tail chunk, or a ladder-stop slice of one.
    Append { ids: Arc<[u32]>, gather: bool },
    /// Append `token` at the sequence's position and produce its row.
    Step { token: u32, gather: bool },
    /// Copy rows `[first, first+count)` of the indexed layers' KV and indexer
    /// caches into host bytes: the parked block.
    ///
    /// `rank_bytes` is the core's own `BlockBytes::block_bytes` for those rows,
    /// one entry per rank: the command is broadcast unchanged to all four, and
    /// a split's ranks need not answer the same number. The buffer is that
    /// size exactly — the core refuses anything else — and the driver passes it
    /// rather than deriving one, because a sequence is open and the model's
    /// `block_bytes` is behind the borrow it holds.
    Park {
        first: u32,
        count: u32,
        rank_bytes: Arc<Vec<u64>>,
    },
    /// The mirror: write host bytes into rows `[first, first+count)`. The
    /// whole parked block travels — one buffer per rank — and each worker picks
    /// its own, because a layer split's ranks need not hold the same row count.
    Import {
        first: u32,
        count: u32,
        bytes: BlockPayload,
    },
    /// Capture this sequence's recurrence into ladder slot `slot`: release
    /// whatever the slot held, take a reserved set and capture at the current
    /// position.
    CaptureCheckpoint { slot: usize },
    /// Restore ladder slot `slot` into the sequence and rewind its position.
    RestoreCheckpoint { slot: usize },
    /// Ask the core for the block-bytes answer at `block_tokens`, the
    /// checkpoint reserve and the plan's chunk bound. Only legal with no
    /// sequence open: it is the driver's startup probe.
    Shape { block_tokens: u32 },
    /// One drafted round's verify half: `[pending, drafts..]` through
    /// [`crate::engine::mtp::run_round`], the accept rule and the reject-free
    /// rollback included. An empty `drafts` is the plain one-row round.
    Round { pending: u32, drafts: Arc<[u32]> },
    /// One sampled round's verify: `[pending, drafts..]` through
    /// [`crate::engine::mtp::run_round_rows`] — the target's per-row ids and
    /// logits, no accept rule and no rollback (the sampled policy owns both).
    RoundRows { pending: u32, drafts: Arc<[u32]> },
    /// The sampled round's rollback: the state after row `row` of the last
    /// verify ([`Sequence::restore_row`]).
    RestoreRow { row: u32 },
    /// Point the draft module at the round's seed row and draft position
    /// ([`Sequence::seed_draft`]).
    DraftSeed { hidden_row: u32, position: u32 },
    /// One draft step of a sampled chain: the module pass and (unless
    /// `advance`, the round's first step) the banded head, with the drafter's
    /// sample row on the host when `gather` is set.
    DraftRows {
        token: u32,
        advance: bool,
        gather: bool,
    },
    /// The MTP module's `k` drafts from a seed, without the verify
    /// ([`crate::engine::mtp::run_mtp_drafts`]): the portfolio chooses between
    /// these drafts and a suffix proposal before verifying.
    MtpDrafts {
        pending: u32,
        last_row: u32,
        last_token: u32,
        last_position: u32,
        k: u32,
    },
    /// Fill the draft module's KV over the prompt, teacher-forced, one draft
    /// step a prompt row ([`crate::engine::mtp::draft_prefill`]).
    DraftPrefill { prompt: Arc<[u32]> },
    /// Close the open sequence; the rank is ready for the next request.
    Close,
    /// Stop the worker.
    Shutdown,
}

/// One rank's answer to one command. Every command gets exactly one.
#[derive(Debug)]
enum RankReply {
    /// A prefill finished — the prompt's open or an appended suffix. Only the
    /// tail rank's `next_token` is the model's argmax; a peer's is 0, and only
    /// the tail sends `logits`.
    Prefilled {
        rank: u32,
        position: u32,
        /// Forwards this prefill command took (`OpenReport::chunks`): one means
        /// the whole command ran in a single forward.
        chunks: u32,
        next_token: u32,
        all_finite: bool,
        logits: Option<Vec<f32>>,
    },
    /// One token was appended. Only the tail's `next_token` and `logits` are
    /// the model's.
    Stepped {
        rank: u32,
        position: u32,
        next_token: u32,
        all_finite: bool,
        logits: Option<Vec<f32>>,
    },
    /// A block's parked bytes, this rank's share.
    Parked { rank: u32, bytes: Vec<u8> },
    /// The import wrote its rows.
    Imported,
    /// A checkpoint was captured: the position it assumes and the bytes one
    /// set costs on this rank.
    Captured {
        rank: u32,
        position: u32,
        bytes: u64,
    },
    /// A checkpoint was restored and the sequence rewound to `position`.
    Restored { rank: u32, position: u32 },
    /// The startup probe's answer.
    Shape {
        rank: u32,
        block: BlockBytes,
        checkpoints: u32,
        /// The widest forward the plan runs (`PrefillLimits::chunk_tokens_max`):
        /// the chunk bound the cache's namespace carries.
        chunk_max: u32,
    },
    /// A drafted round's verify half: the round's outcome and the position the
    /// sequence holds after its rollback.
    Rounded {
        rank: u32,
        outcome: RoundOutcome,
        position: u32,
    },
    /// The MTP module's draft chain alone: its `k` drafts from the seed.
    MtpDrafted { rank: u32, drafts: MtpDrafts },
    /// A sampled round's verify: every verified row's greedy id, the target
    /// rows (the tail's alone), and the forward's wall.
    RoundedRows {
        rank: u32,
        verified: Vec<u32>,
        rows: Vec<Vec<f32>>,
        position: u32,
        verify_ns: u64,
        all_finite: bool,
    },
    /// The rollback to row `row` of the last verify: the position it left and
    /// the copy's wall.
    RowRestored {
        rank: u32,
        position: u32,
        elapsed_ns: u64,
    },
    /// The draft module was seeded for a sampled chain.
    DraftSeeded { rank: u32 },
    /// One sampled draft step: the reduced greedy id, the drafter's sample row
    /// (the tail's alone) and the step's two walls.
    DraftRowed {
        rank: u32,
        greedy: u32,
        rows: Vec<Vec<f32>>,
        draft_ns: u64,
        band_ns: u64,
    },
    /// The draft module's KV was filled over the prompt.
    DraftPrefilled {
        rank: u32,
        steps: u32,
        elapsed_ns: u64,
    },
    /// The sequence is closed.
    Closed,
    /// The rank refused the command; it is still alive and waiting for the
    /// next one (a `Close` after a failed `Open` is answered normally).
    Failed { rank: u32, message: String },
}

/// The four rank workers together with the models they drive.
///
/// Field order is the drop order: the workers are joined in [`Drop`], then the
/// models close, then the device sessions, then the plan the models were bound
/// against.
struct RankCluster {
    commands: Vec<Sender<RankCommand>>,
    replies: Vec<Receiver<RankReply>>,
    workers: Vec<JoinHandle<()>>,
    /// The models the workers drive. Owned here (not read) so that their
    /// addresses stay valid and their drop order is this struct's field order.
    #[allow(dead_code)]
    models: Vec<LoadedModel>,
    /// The device sessions the models were loaded into; dropped after them.
    #[allow(dead_code)]
    devices: Vec<DeviceSession>,
    /// The plan both were opened over; dropped last.
    #[allow(dead_code)]
    plan: Session,
    /// Weight files the checkpoint has, and the bytes loaded: two terms of the
    /// prefix cache's namespace ([`ModelIdentity`]).
    files: usize,
    bytes_total: u64,
}

impl RankCluster {
    fn parties(&self) -> usize {
        self.commands.len()
    }

    /// The rank that owns `lm_head` and the final mixer: the last stage.
    fn tail(&self) -> usize {
        self.parties() - 1
    }

    /// Sends `command` to every rank. A peer whose worker is gone answers the
    /// receive with a disconnect, so a send failure is not an error here.
    fn broadcast(&self, command: RankCommand) {
        for sender in &self.commands {
            let _ = sender.send(command.clone());
        }
    }
}

impl Drop for RankCluster {
    fn drop(&mut self) {
        for sender in &self.commands {
            let _ = sender.send(RankCommand::Shutdown);
        }
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

/// One rank's open sequence and the state that belongs to it.
///
/// The sequence borrows the model mutably for as long as it is open, which is
/// what makes "a second `Open`" a compile-time impossibility for this worker's
/// own code and a refusal (by code, from the core) for everything else.
struct OpenRank<'m> {
    sequence: Sequence<'m>,
    /// The logits row, when the request samples: sized from the prompt's own
    /// row, which is the model's vocabulary, so no second source for it.
    row: Vec<f32>,
}

/// The ladder's checkpoint handles, one per reserved shadow set.
///
/// **They outlive the sequence that captured them** — that is the whole point
/// of a block checkpoint (a hit restores the previous request's state into a
/// new sequence) — so they are this worker's, not an open sequence's: a `Close`
/// must not drop them, and the first version of this did, which showed up as
/// "ladder slot 0 holds no checkpoint" on the hit path and nowhere before it.
type Ladder = Vec<Option<Checkpoint>>;

/// One rank's worker thread: it owns that rank's model and answers every
/// command with exactly one reply.
///
/// The sequence is open from `Open` to `Close`; `Append`, `Step`, `Park`,
/// `Import` and the checkpoint commands all act on the open sequence, and the
/// driver closes it on every exit path.
fn rank_main(
    model: RankModel,
    rank: u32,
    tail: bool,
    commands: Receiver<RankCommand>,
    replies: Sender<RankReply>,
) {
    let RankModel(pointer) = model;
    let mut open: Option<OpenRank<'_>> = None;
    let mut ladder: Ladder = Vec::new();
    while let Ok(command) = commands.recv() {
        if matches!(command, RankCommand::Shutdown) {
            return;
        }
        let reply = answer_command(pointer, &mut open, &mut ladder, rank, tail, command);
        if replies.send(reply).is_err() {
            return;
        }
    }
    // The driver's channel closed: the sequence, if one is open, drops with
    // `open` and closes itself.
}

/// The model behind the worker's pointer, borrowed mutably.
///
/// **Only legal when no sequence is open**: an open sequence already holds a
/// mutable borrow of this model, and the core would refuse a second one by
/// code (`sequence_open`). Every caller checks `open.is_none()` first.
///
/// SAFETY: `RankModel`'s invariant — one thread, one model, alive until
/// `RankCluster::drop` has joined this worker.
fn model_of<'m>(pointer: *mut LoadedModel) -> &'m mut LoadedModel {
    unsafe { &mut *pointer }
}

/// One command, one reply. Split out of [`rank_main`] so the worker's loop is
/// the channel and nothing else.
fn answer_command(
    pointer: *mut LoadedModel,
    open: &mut Option<OpenRank<'_>>,
    ladder: &mut Ladder,
    rank: u32,
    tail: bool,
    command: RankCommand,
) -> RankReply {
    match command {
        RankCommand::Open { prompt, gather } => {
            if open.is_some() {
                return RankReply::Failed {
                    rank,
                    message: "out of protocol: a sequence is already open".to_owned(),
                };
            }
            let model = model_of(pointer);
            match model.sequence(&prompt) {
                Ok(sequence) => {
                    let row = if gather {
                        vec![0.0; sequence.prompt_logits().len()]
                    } else {
                        Vec::new()
                    };
                    let reply = prefill_reply(
                        rank,
                        tail,
                        gather,
                        sequence.open_report(),
                        Some(sequence.prompt_logits()),
                    );
                    *open = Some(OpenRank { sequence, row });
                    reply
                }
                Err(error) => RankReply::Failed {
                    rank,
                    message: format!("the prompt prefill was refused: {error}"),
                },
            }
        }
        RankCommand::Append { ids, gather } => {
            let Some(state) = open.as_mut() else {
                return RankReply::Failed {
                    rank,
                    message: "an append arrived with no sequence open".to_owned(),
                };
            };
            let vocab = state.sequence.prompt_logits().len();
            if gather && state.row.len() < vocab {
                state.row.resize(vocab, 0.0);
            }
            let appended = if gather {
                state.sequence.append_logits(&ids, &mut state.row)
            } else {
                state.sequence.append(&ids)
            };
            match appended {
                Ok(report) => {
                    let logits = (tail && gather).then(|| state.row.clone());
                    prefill_reply(rank, tail, gather, report, logits.as_deref())
                }
                Err(error) => RankReply::Failed {
                    rank,
                    message: format!("the suffix prefill was refused: {error}"),
                },
            }
        }
        RankCommand::Step { token, gather } => {
            let Some(state) = open.as_mut() else {
                return RankReply::Failed {
                    rank,
                    message: "a step arrived with no sequence open".to_owned(),
                };
            };
            let vocab = state.sequence.prompt_logits().len();
            if gather && state.row.len() < vocab {
                state.row.resize(vocab, 0.0);
            }
            match step_once(
                rank,
                tail,
                &mut state.sequence,
                token,
                gather,
                &mut state.row,
            ) {
                Ok(reply) => reply,
                Err(message) => RankReply::Failed { rank, message },
            }
        }
        RankCommand::Park {
            first,
            count,
            rank_bytes,
        } => {
            let Some(state) = open.as_mut() else {
                return RankReply::Failed {
                    rank,
                    message: "a park arrived with no sequence open".to_owned(),
                };
            };
            let bytes = rank_bytes.get(rank as usize).copied().unwrap_or(0);
            let Ok(size) = usize::try_from(bytes) else {
                return RankReply::Failed {
                    rank,
                    message: format!("a block of {bytes} bytes does not fit this machine"),
                };
            };
            let mut host = vec![0u8; size];
            match state.sequence.kv_export(first, count, &mut host) {
                Ok(()) => RankReply::Parked { rank, bytes: host },
                Err(error) => RankReply::Failed {
                    rank,
                    message: format!("the KV export was refused: {error}"),
                },
            }
        }
        RankCommand::Import {
            first,
            count,
            bytes,
        } => {
            let Some(state) = open.as_mut() else {
                return RankReply::Failed {
                    rank,
                    message: "an import arrived with no sequence open".to_owned(),
                };
            };
            let Some(rows) = bytes.ranks.get(rank as usize) else {
                return RankReply::Failed {
                    rank,
                    message: "the parked block holds no buffer for this rank".to_owned(),
                };
            };
            match state.sequence.kv_import(first, count, rows) {
                Ok(()) => RankReply::Imported,
                Err(error) => RankReply::Failed {
                    rank,
                    message: format!("the KV import was refused: {error}"),
                },
            }
        }
        RankCommand::CaptureCheckpoint { slot } => {
            let Some(state) = open.as_mut() else {
                return RankReply::Failed {
                    rank,
                    message: "a checkpoint capture arrived with no sequence open".to_owned(),
                };
            };
            let sequence = &mut state.sequence;
            while ladder.len() <= slot {
                ladder.push(None);
            }
            // Releasing first returns the set to the model's reserve, which is
            // what lets this capture take one: a capture never allocates.
            ladder[slot] = None;
            let handle = match sequence.checkpoint() {
                Ok(handle) => handle,
                Err(error) => {
                    return RankReply::Failed {
                        rank,
                        message: format!("the checkpoint could not be issued: {error}"),
                    };
                }
            };
            match sequence.capture_checkpoint(&handle) {
                Ok(report) => {
                    ladder[slot] = Some(handle);
                    RankReply::Captured {
                        rank,
                        position: report.position,
                        bytes: report.bytes,
                    }
                }
                Err(error) => RankReply::Failed {
                    rank,
                    message: format!("the checkpoint capture was refused: {error}"),
                },
            }
        }
        RankCommand::RestoreCheckpoint { slot } => {
            let Some(state) = open.as_mut() else {
                return RankReply::Failed {
                    rank,
                    message: "a checkpoint restore arrived with no sequence open".to_owned(),
                };
            };
            let sequence = &mut state.sequence;
            let Some(handle) = ladder.get(slot).and_then(Option::as_ref) else {
                return RankReply::Failed {
                    rank,
                    message: format!("ladder slot {slot} holds no checkpoint"),
                };
            };
            match sequence.restore_checkpoint(handle) {
                Ok(report) => RankReply::Restored {
                    rank,
                    position: report.position,
                },
                Err(error) => RankReply::Failed {
                    rank,
                    message: format!("the checkpoint restore was refused: {error}"),
                },
            }
        }
        RankCommand::Shape { block_tokens } => {
            if open.is_some() {
                return RankReply::Failed {
                    rank,
                    message: "out of protocol: a shape probe with a sequence open".to_owned(),
                };
            }
            let model = model_of(pointer);
            match model.block_bytes(block_tokens) {
                Ok(block) => RankReply::Shape {
                    rank,
                    block,
                    checkpoints: model.checkpoints().unwrap_or(0),
                    chunk_max: model
                        .prefill_limits()
                        .map(|l| l.chunk_tokens_max)
                        .unwrap_or(0),
                },
                Err(error) => RankReply::Failed {
                    rank,
                    message: format!("the block-bytes answer was refused: {error}"),
                },
            }
        }
        RankCommand::Round { pending, drafts } => {
            let Some(state) = open.as_mut() else {
                return RankReply::Failed {
                    rank,
                    message: "a speculative round arrived with no sequence open".to_owned(),
                };
            };
            match crate::engine::mtp::run_round(&mut state.sequence, pending, &drafts) {
                Ok(outcome) => RankReply::Rounded {
                    rank,
                    outcome,
                    position: state.sequence.position(),
                },
                Err(error) => RankReply::Failed {
                    rank,
                    message: format!("the speculative round was refused: {error}"),
                },
            }
        }
        RankCommand::RoundRows { pending, drafts } => {
            let Some(state) = open.as_mut() else {
                return RankReply::Failed {
                    rank,
                    message: "a sampled round arrived with no sequence open".to_owned(),
                };
            };
            match crate::engine::mtp::run_round_rows(&mut state.sequence, pending, &drafts) {
                Ok(rows) => RankReply::RoundedRows {
                    rank,
                    verified: rows.verified,
                    rows: if tail { rows.rows } else { Vec::new() },
                    position: state.sequence.position(),
                    verify_ns: rows.verify_ns,
                    all_finite: rows.all_finite,
                },
                Err(error) => RankReply::Failed {
                    rank,
                    message: format!("the sampled round was refused: {error}"),
                },
            }
        }
        RankCommand::RestoreRow { row } => {
            let Some(state) = open.as_mut() else {
                return RankReply::Failed {
                    rank,
                    message: "a row restore arrived with no sequence open".to_owned(),
                };
            };
            let started = Instant::now();
            match state.sequence.restore_row(row) {
                Ok(()) => RankReply::RowRestored {
                    rank,
                    position: state.sequence.position(),
                    elapsed_ns: u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                },
                Err(error) => RankReply::Failed {
                    rank,
                    message: format!("the row restore was refused: {error}"),
                },
            }
        }
        RankCommand::DraftSeed {
            hidden_row,
            position,
        } => {
            let Some(state) = open.as_mut() else {
                return RankReply::Failed {
                    rank,
                    message: "a draft seed arrived with no sequence open".to_owned(),
                };
            };
            match state.sequence.seed_draft(hidden_row, position) {
                Ok(()) => RankReply::DraftSeeded { rank },
                Err(error) => RankReply::Failed {
                    rank,
                    message: format!("the draft seed was refused: {error}"),
                },
            }
        }
        RankCommand::DraftRows {
            token,
            advance,
            gather,
        } => {
            let Some(state) = open.as_mut() else {
                return RankReply::Failed {
                    rank,
                    message: "a draft row step arrived with no sequence open".to_owned(),
                };
            };
            if advance {
                match state.sequence.draft_advance(token) {
                    Ok(report) => RankReply::DraftRowed {
                        rank,
                        greedy: 0,
                        rows: Vec::new(),
                        draft_ns: report.draft_ns,
                        band_ns: report.band_ns,
                    },
                    Err(error) => RankReply::Failed {
                        rank,
                        message: format!("the draft advance was refused: {error}"),
                    },
                }
            } else {
                let step = if gather {
                    state
                        .sequence
                        .draft_step_logits(token)
                        .map(|(greedy, logits, report)| (greedy, vec![logits], report))
                } else {
                    state
                        .sequence
                        .draft_step(token)
                        .map(|(greedy, report)| (greedy, Vec::new(), report))
                };
                match step {
                    Ok((greedy, rows, report)) => RankReply::DraftRowed {
                        rank,
                        greedy,
                        rows: if tail { rows } else { Vec::new() },
                        draft_ns: report.draft_ns,
                        band_ns: report.band_ns,
                    },
                    Err(error) => RankReply::Failed {
                        rank,
                        message: format!("the draft row step was refused: {error}"),
                    },
                }
            }
        }
        RankCommand::MtpDrafts {
            pending,
            last_row,
            last_token,
            last_position,
            k,
        } => {
            let Some(state) = open.as_mut() else {
                return RankReply::Failed {
                    rank,
                    message: "an MTP draft chain arrived with no sequence open".to_owned(),
                };
            };
            let Ok(depth) = usize::try_from(k) else {
                return RankReply::Failed {
                    rank,
                    message: format!("an MTP chain of {k} drafts does not fit this machine"),
                };
            };
            match crate::engine::mtp::run_mtp_drafts(
                &mut state.sequence,
                pending,
                last_row,
                last_token,
                last_position,
                depth,
            ) {
                Ok(drafts) => RankReply::MtpDrafted { rank, drafts },
                Err(error) => RankReply::Failed {
                    rank,
                    message: format!("the MTP draft chain was refused: {error}"),
                },
            }
        }
        RankCommand::DraftPrefill { prompt } => {
            let Some(state) = open.as_mut() else {
                return RankReply::Failed {
                    rank,
                    message: "a draft prefill arrived with no sequence open".to_owned(),
                };
            };
            let started = Instant::now();
            match crate::engine::mtp::draft_prefill(&mut state.sequence, &prompt) {
                Ok(ids) => RankReply::DraftPrefilled {
                    rank,
                    steps: u32::try_from(ids.len()).unwrap_or(u32::MAX),
                    elapsed_ns: u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                },
                Err(error) => RankReply::Failed {
                    rank,
                    message: format!("the draft prefill was refused: {error}"),
                },
            }
        }
        RankCommand::Close => {
            if let Some(state) = open.take() {
                state.sequence.close();
            }
            RankReply::Closed
        }
        RankCommand::Shutdown => RankReply::Closed,
    }
}

/// The reply a prefill (an open or an append) makes.
fn prefill_reply(
    rank: u32,
    tail: bool,
    gather: bool,
    report: OpenReport,
    logits: Option<&[f32]>,
) -> RankReply {
    RankReply::Prefilled {
        rank,
        position: report.position,
        chunks: report.chunks,
        next_token: report.next_token,
        all_finite: report.all_finite == 1,
        logits: (tail && gather).then(|| logits.unwrap_or(&[]).to_vec()),
    }
}

/// Appends one token and answers it; `row` must hold the vocabulary when
/// `gather` is set.
fn step_once(
    rank: u32,
    tail: bool,
    sequence: &mut Sequence<'_>,
    token: u32,
    gather: bool,
    row: &mut [f32],
) -> Result<RankReply, String> {
    let report: StepReport = if gather {
        sequence
            .step_logits(token, row)
            .map_err(|error| format!("the step was refused: {error}"))?
    } else {
        sequence
            .step(token)
            .map_err(|error| format!("the step was refused: {error}"))?
    };
    Ok(RankReply::Stepped {
        rank,
        position: report.next_position,
        next_token: report.next_token,
        all_finite: report.all_finite == 1,
        logits: (tail && gather).then(|| row.to_vec()),
    })
}

/// What one request's prefill answered.
struct OpenAnswer {
    /// The prompt's length: the sequence's first free KV row.
    position: u32,
    /// The device argmax of the prompt's last row (the tail rank's).
    next_token: u32,
    /// The prompt's last logits row, when the request samples.
    logits: Option<Vec<f32>>,
    /// Forwards the last prefill command took (`OpenReport::chunks`).
    chunks: u32,
    /// Prompt rows the last prefill command carried: equal to the prompt's
    /// length only when the prompt prefilled in that one command.
    prefilled_rows: u32,
}

/// What one decode step answered.
struct StepAnswer {
    /// The row after the appended token: the next token's position.
    position: u32,
    /// The device argmax of the appended token's row (the tail rank's).
    next_token: u32,
    /// The row's logits, when the request samples.
    logits: Option<Vec<f32>>,
}

/// Why one request failed, and whether the cluster survived it.
struct ServeFailure {
    message: String,
    /// True when a rank stopped answering (timeout or a dead worker): the
    /// cluster must not be used again.
    lost: bool,
}

impl ServeFailure {
    fn request(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            lost: false,
        }
    }

    fn lost(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            lost: true,
        }
    }
}

/// How one request ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ServeOutcome {
    /// The run ended for a named reason (see [`TokenEnd`]).
    Completed(TokenEnd),
    /// The request was cancelled in the engine.
    Cancelled,
    /// The token channel's receiver was dropped: the client went away.
    ClientGone,
}

/// Serves one request: prefill, decode, stop, close.
///
/// One request at a time holds the slot; the sequence is closed on every exit
/// path so the next request starts from a clean model.
fn serve_request(
    cluster: &RankCluster,
    inner: &Inner,
    cache: &mut Option<PrefixCache>,
    mut request: GenerateRequest,
    cancel: &AtomicBool,
) -> Result<ServeOutcome, ServeFailure> {
    let sink = request.sink.clone();
    if request.max_tokens == 0 {
        // No token can be emitted, so no prefill is worth a device step.
        return Ok(ServeOutcome::Completed(TokenEnd::Budget));
    }
    let mode = mode_of(&request);
    // The sampler validates the mode and the seed before the device is touched:
    // a request with an invalid parameter costs no prefill and no slot.
    let mut sampler = match Sampler::new(mode, request.seed) {
        Ok(sampler) => sampler,
        Err(refusal) => {
            let failure = ServeFailure::request(format!(
                "the sampler refused the request's parameters: {refusal}"
            ));
            let _ = emit_error(&sink, &failure.message);
            return Err(failure);
        }
    };
    let prompt: Arc<[u32]> = Arc::from(std::mem::take(&mut request.prompt_tokens));
    inner
        .stats
        .prefill_tokens
        .fetch_add(prompt.len() as u64, Ordering::Relaxed);
    // The cache's decision, taken before a device step: which blocks it holds,
    // the boundary (clamped outside the pinned tail) and the checkpoint to
    // restore from.
    let plan = plan_request(cache, &request, &prompt);
    // From here the four ranks are inside a sequence and are closed whatever
    // happens, so the slot is free for the next request.
    let outcome = run_open_sequence(
        cluster,
        inner,
        cache,
        Turn {
            request: &request,
            cancel,
            sink: &sink,
            sampler: &mut sampler,
            prompt,
            plan: plan.as_ref(),
        },
    );
    // The rows are in the arena now and nowhere else: bank the prompt's blocks
    // and pin the session before the sequence closes. A banking failure is a
    // cache fault, not a request fault: the answer has already been produced,
    // so it is logged and the request's outcome stands.
    if outcome.is_ok()
        && let Some(plan) = plan.as_ref()
        && let Some(state) = cache.as_mut()
        && let Err(bank) = bank_prompt(cluster, state, plan)
    {
        tracing::warn!(message = %bank.message, "the prefix cache could not bank the turn");
    }
    match (outcome, close_on_ranks(cluster)) {
        (Ok(outcome), Ok(())) => Ok(outcome),
        (Ok(_), Err(lost)) => Err(lost),
        (Err(failure), Ok(())) => Err(failure),
        (Err(mut failure), Err(lost)) => {
            failure.message = format!("{}; then {}", failure.message, lost.message);
            failure.lost |= lost.lost;
            Err(failure)
        }
    }
}

/// One request's frame: what the body of a generation needs from the driver.
struct Turn<'a> {
    request: &'a GenerateRequest,
    cancel: &'a AtomicBool,
    sink: &'a TokenSink,
    sampler: &'a mut Sampler,
    prompt: Arc<[u32]>,
    plan: Option<&'a RequestCachePlan>,
}

/// The body of one request's generation, between the open and the close.
fn run_open_sequence(
    cluster: &RankCluster,
    inner: &Inner,
    cache: &mut Option<PrefixCache>,
    turn: Turn<'_>,
) -> Result<ServeOutcome, ServeFailure> {
    let Turn {
        request,
        cancel,
        sink,
        sampler,
        prompt,
        plan,
    } = turn;
    let mode = mode_of(request);
    let gather = !mode.is_greedy();
    let opened = match open_with_cache(cluster, cache, &prompt, plan, gather) {
        Ok(opened) => opened,
        Err(failure) => {
            let _ = emit_error(sink, &failure.message);
            return Err(failure);
        }
    };
    // `usage.cached_tokens`: the tokens the cache served without a forward.
    let cached_tokens = plan.map_or(0, |plan| plan.hit.cached_tokens);
    let mut position = opened.position;
    let mut pending = match next_token(mode, sampler, opened.next_token, opened.logits.as_deref()) {
        Ok(token) => token,
        Err(refusal) => {
            let failure = ServeFailure::request(format!("the sampler refused a row: {refusal}"));
            let _ = emit_error(sink, &failure.message);
            return Err(failure);
        }
    };
    // The drafted decode loop, when this request runs one. A request it cannot
    // serve (a sampled one, or a prompt that prefilled in more than one
    // forward) runs the unassisted loop below and says why in the log.
    let mut drafted =
        match start_drafted(cluster, inner, mode, request.seed_given, &prompt, &opened) {
            Ok(drafted) => drafted,
            Err(failure) => {
                let _ = emit_error(sink, &failure.message);
                return Err(failure);
            }
        };
    let mut policy = StopPolicy::new(request, Arc::clone(&inner.config.tokenizer));
    let mut first = true;
    // The ids the loop has still to stream, each with the row it occupies. The
    // unassisted loop queues one at a time; a drafted round queues the `1..=k + 1`
    // ids its verify accepted, one `EngineToken` each, so the transport sees one
    // SSE delta a token and never one a round.
    let mut queued: VecDeque<(u32, u32)> = VecDeque::new();
    queued.push_back((pending, position));
    loop {
        while let Some((token, at)) = queued.pop_front() {
            let end = policy.absorb(token, at, inner.config.context_tokens);
            let last = end != TokenEnd::Continue;
            let mut flags = 0_u32;
            if first {
                flags |= TOKEN_FLAG_FIRST;
            }
            if last {
                flags |= TOKEN_FLAG_FINAL;
            }
            inner.stats.tokens_generated.fetch_add(1, Ordering::Relaxed);
            // The first token carries the request's cached-token count: it is what
            // the transport reports as `usage.cached_tokens`.
            let cached = if first { cached_tokens } else { 0 };
            if sink
                .blocking_send(EngineToken {
                    id: token,
                    flags,
                    cached_tokens: cached,
                })
                .is_err()
            {
                // The consumer is gone: the request is over and the caller's
                // `close_on_ranks` frees the slot.
                return Ok(ServeOutcome::ClientGone);
            }
            if last {
                return Ok(ServeOutcome::Completed(end));
            }
            if cancel.load(Ordering::Acquire) {
                return Ok(ServeOutcome::Cancelled);
            }
            first = false;
        }
        match drafted.as_mut() {
            Some(loop_state) => {
                // One drafted round from `pending`, which occupies row
                // `position`. The round's ids are the rows after it.
                let start = position;
                let room = inner.config.context_tokens.saturating_sub(start);
                let max_drafts = usize::try_from(room.saturating_sub(1)).unwrap_or(0);
                let budget = policy.remaining();
                let round = match if loop_state.sampled {
                    // The sampled round's drafts honour the same remaining-token
                    // budget the greedy loop's `run_drafted_round_budget` caps
                    // them with: the round that crosses the end of the stream
                    // verifies only the ids it emits.
                    run_sampled_round(
                        &mut loop_state.device,
                        &mut loop_state.portfolio,
                        sampler,
                        loop_state.drawn,
                        pending,
                        &mut loop_state.seed,
                        max_drafts.min(budget.saturating_sub(1)),
                    )
                } else {
                    run_drafted_round_budget(
                        &mut loop_state.device,
                        &mut loop_state.portfolio,
                        pending,
                        &mut loop_state.seed,
                        max_drafts,
                        budget,
                    )
                } {
                    Ok(round) => round,
                    Err(error) => {
                        let failure = loop_state.device.take_failure().unwrap_or_else(|| {
                            ServeFailure::request(format!("the speculative round failed: {error}"))
                        });
                        let _ = emit_error(sink, &failure.message);
                        return Err(failure);
                    }
                };
                if !round.all_finite {
                    let failure = ServeFailure::request(
                        "a speculative round was not finite on every rank".to_owned(),
                    );
                    let _ = emit_error(sink, &failure.message);
                    return Err(failure);
                }
                inner.stats.decode_steps.fetch_add(1, Ordering::Relaxed);
                tracing::debug!(
                    pending,
                    kind = ?round.kind,
                    drafts = ?round.drafts,
                    emitted = ?round.emitted,
                    drafted = round.verify.as_ref().map(|verify| verify.drafted),
                    matched = round.matched,
                    probe_ns = round.probe_ns,
                    "spec round"
                );
                inner.stats.speculation.record(&round);
                position = RoundDevice::position(&loop_state.device);
                for (offset, id) in round.emitted.iter().enumerate() {
                    let at = start + 1 + u32::try_from(offset).unwrap_or(0);
                    queued.push_back((*id, at));
                }
                pending = *round.emitted.last().expect("a round emits an id");
            }
            None => {
                let answer = match step_on_ranks(cluster, pending, gather) {
                    Ok(answer) => answer,
                    Err(failure) => {
                        let _ = emit_error(sink, &failure.message);
                        return Err(failure);
                    }
                };
                inner.stats.decode_steps.fetch_add(1, Ordering::Relaxed);
                position = answer.position;
                if cancel.load(Ordering::Acquire) {
                    return Ok(ServeOutcome::Cancelled);
                }
                pending =
                    match next_token(mode, sampler, answer.next_token, answer.logits.as_deref()) {
                        Ok(token) => token,
                        Err(refusal) => {
                            let failure = ServeFailure::request(format!(
                                "the sampler refused a row: {refusal}"
                            ));
                            let _ = emit_error(sink, &failure.message);
                            return Err(failure);
                        }
                    };
                queued.push_back((pending, position));
            }
        }
    }
}

/// The drafted decode loop's state for one request: the portfolio (which
/// drafter, at which depth, over which history), the MTP seed and the four
/// ranks as the round's device.
///
/// The seed is `Some` because this loop only runs over a prompt that prefilled
/// in one forward ([`speculation_refusal`]): the prompt's last row is the last
/// forward's, so `MtpSeed::after_prefill` names a row that exists. (A chunked
/// prefill is the case W9-SUFFIX2's `Option<MtpSeed>` and
/// `RoundError::MtpSeedUnavailable` exist for.)
struct Drafted<'a> {
    portfolio: DrafterPortfolio,
    seed: Option<MtpSeed>,
    device: ClusterRounds<'a>,
    /// True when this request samples: its round's rule is the target's
    /// per-row distributions (`engine::sampled`) rather than its argmax.
    sampled: bool,
    /// True when a sampled round draws the MTP drafter's proposals from the
    /// drafter's own distribution and accepts them with `min(1, p/q)`. False
    /// when the request fixed its seed: that stream must stay the unassisted
    /// one, which is the comparing rule's (`engine::sampled`'s module doc).
    drawn: bool,
}

/// The four ranks as a drafted round's device ([`RoundDevice`]): one command
/// broadcast to every rank, the tail's answer taken as the round's own, and the
/// peers checked to have accepted the same ids.
struct ClusterRounds<'a> {
    cluster: &'a RankCluster,
    /// The sequence's position after the last round, as the tail answered it.
    position: u32,
    /// The cluster's failure from the last round, when the round failed for the
    /// cluster's reason rather than the accept rule's: the round itself only
    /// knows [`RoundError::Cluster`], and the engine needs the cluster's own
    /// failure — whether the cluster survived it decides a poisoned engine.
    failure: Option<ServeFailure>,
}

impl ClusterRounds<'_> {
    /// The cluster's failure from the last round, if it had one.
    fn take_failure(&mut self) -> Option<ServeFailure> {
        self.failure.take()
    }
}

impl RoundDevice for ClusterRounds<'_> {
    fn verify_round(&mut self, pending: u32, drafts: &[u32]) -> Result<RoundOutcome, RoundError> {
        match round_on_ranks(self.cluster, pending, drafts) {
            Ok((outcome, position)) => {
                self.position = position;
                Ok(outcome)
            }
            Err(failure) => {
                let message = failure.message.clone();
                self.failure = Some(failure);
                Err(RoundError::Cluster(message))
            }
        }
    }

    fn mtp_drafts(
        &mut self,
        pending: u32,
        seed: MtpSeed,
        k: usize,
    ) -> Result<MtpDrafts, RoundError> {
        match mtp_drafts_on_ranks(self.cluster, pending, seed, k) {
            Ok(drafts) => Ok(drafts),
            Err(failure) => {
                let message = failure.message.clone();
                self.failure = Some(failure);
                Err(RoundError::Cluster(message))
            }
        }
    }

    fn position(&self) -> u32 {
        self.position
    }
}

impl SampledDevice for ClusterRounds<'_> {
    fn mtp_drafts(
        &mut self,
        pending: u32,
        seed: MtpSeed,
        k: usize,
    ) -> Result<MtpDrafts, RoundError> {
        RoundDevice::mtp_drafts(self, pending, seed, k)
    }

    fn verify_rows(&mut self, pending: u32, drafts: &[u32]) -> Result<RoundRows, RoundError> {
        match round_rows_on_ranks(self.cluster, pending, drafts) {
            Ok((rows, position)) => {
                self.position = position;
                Ok(rows)
            }
            Err(failure) => {
                let message = failure.message.clone();
                self.failure = Some(failure);
                Err(RoundError::Cluster(message))
            }
        }
    }

    fn restore_row(&mut self, row: u32) -> Result<u64, RoundError> {
        match restore_row_on_ranks(self.cluster, row) {
            Ok((position, elapsed_ns)) => {
                // The restore rewinds the sequence to the verify's start plus
                // `row + 1`; the mirror moves with the tail's answer, because
                // the round's next seed is read off it.
                self.position = position;
                Ok(elapsed_ns)
            }
            Err(failure) => {
                let message = failure.message.clone();
                self.failure = Some(failure);
                Err(RoundError::Cluster(message))
            }
        }
    }

    fn seed_draft(&mut self, seed: MtpSeed) -> Result<(), RoundError> {
        match draft_seed_on_ranks(self.cluster, seed) {
            Ok(()) => Ok(()),
            Err(failure) => {
                let message = failure.message.clone();
                self.failure = Some(failure);
                Err(RoundError::Cluster(message))
            }
        }
    }

    fn draft_advance(&mut self, token: u32) -> Result<(u64, u64), RoundError> {
        match draft_rows_on_ranks(self.cluster, token, true, false) {
            Ok(step) => Ok((step.draft_ns, step.band_ns)),
            Err(failure) => {
                let message = failure.message.clone();
                self.failure = Some(failure);
                Err(RoundError::Cluster(message))
            }
        }
    }

    fn draft_step_rows(&mut self, token: u32, gather: bool) -> Result<DraftStepRows, RoundError> {
        match draft_rows_on_ranks(self.cluster, token, false, gather) {
            Ok(step) => Ok(step),
            Err(failure) => {
                let message = failure.message.clone();
                self.failure = Some(failure);
                Err(RoundError::Cluster(message))
            }
        }
    }

    fn position(&self) -> u32 {
        self.position
    }
}

/// Why a request cannot run drafted rounds, or `None` when it runs them.
///
/// Three refusals, each a property of the request and none a failure:
///
/// * a **sampled** request runs unassisted unless [`SAMPLED_SPEC_VARIABLE`]
///   switched the sampled round on — the greedy rule
///   (`engine::speculate::Round`) is a function of the argmax, and a sampled
///   request's is of a distribution, so it needs `engine::sampled` and the
///   target's per-row rows;
/// * a sampled request whose mode is **wide** runs unassisted whatever the
///   switch says: a sampled round compares the target's distribution `p`
///   against the drafter's `q` over a narrow support
///   (`Mode::narrow`, at most [`crate::sampling::SAMPLED_NARROW_MAX`] tokens),
///   and without a `top_k` inside that bound the support is the whole
///   vocabulary;
/// * a prompt that prefilled in more than one forward runs unassisted: the
///   draft module's KV fill and the round's seed read the prompt's hidden rows,
///   which only the last forward leaves in `state.hyper`.
fn speculation_refusal(
    mode: Mode,
    opened: &OpenAnswer,
    prompt_len: usize,
    enabled: bool,
    sampled_spec: bool,
) -> Option<&'static str> {
    if !enabled {
        return Some("speculation is off");
    }
    if !mode.is_greedy() {
        if !sampled_spec {
            return Some("a sampled request runs unassisted");
        }
        if !mode.narrow() {
            return Some("a wide sampled list runs unassisted");
        }
    }
    if opened.chunks != 1 || opened.prefilled_rows as usize != prompt_len {
        return Some("the prompt prefilled in more than one forward");
    }
    None
}

/// Starts the drafted decode loop for one request, or answers `None` (with the
/// reason in the log) when this request cannot run one and is served by the
/// unassisted loop.
///
/// The draft module's KV is empty at a sequence's open and is not part of the
/// target's prefill, so a deployment whose portfolio can choose the module
/// fills it teacher-forced over the prompt before the first round
/// ([`crate::engine::mtp::draft_prefill`]) — the cost is published as
/// `inferno_gpu_local_spec_draft_prefill_ns` and is paid in TTFT.
fn start_drafted<'a>(
    cluster: &'a RankCluster,
    inner: &'a Inner,
    mode: Mode,
    seed_given: bool,
    prompt: &Arc<[u32]>,
    opened: &OpenAnswer,
) -> Result<Option<Drafted<'a>>, ServeFailure> {
    let settings = inner.config.speculation;
    if let Some(reason) = speculation_refusal(
        mode,
        opened,
        prompt.len(),
        settings.enabled,
        inner.sampled_spec,
    ) {
        if settings.enabled {
            tracing::info!(
                reason,
                prompt_tokens = prompt.len(),
                "the request runs unassisted"
            );
        }
        return Ok(None);
    }
    // The draft module's KV is filled only when the portfolio can choose the
    // module: `mtp_draft_k` is the depth its fallback chains (`mtp_k` is the
    // core's row bound and may be non-zero for a suffix-only deployment).
    if settings.portfolio().mtp_draft_k > 0 {
        let nanos = draft_prefill_on_ranks(cluster, prompt)?;
        inner
            .stats
            .speculation
            .draft_prefill_ns
            .fetch_add(nanos, Ordering::Relaxed);
    }
    let config = settings.portfolio();
    let mut portfolio = if settings.adaptive {
        DrafterPortfolio::with_adaptive_memory(
            config,
            Arc::clone(&inner.ladder),
            prompt_hash(prompt),
        )
    } else {
        DrafterPortfolio::new(config)
    };
    // The history starts as the prompt: a round's suffix match is against the
    // ids the sequence holds, and the sequence's position is the prompt's.
    portfolio.push_all(prompt);
    Ok(Some(Drafted {
        portfolio,
        seed: Some(MtpSeed::after_prefill(prompt)),
        device: ClusterRounds {
            cluster,
            position: opened.position,
            failure: None,
        },
        // A sampled request admitted here is narrow and the switch is on
        // (`speculation_refusal`); a request that fixed its seed keeps the
        // comparing rule, whose stream is the unassisted one id for id.
        sampled: !mode.is_greedy(),
        drawn: !mode.is_greedy() && !seed_given,
    }))
}

/// The token hash that scopes the engine's ladder memory to one prompt: a
/// FNV-1a over the prompt's ids seeded with its length. Two requests of the
/// same prompt hash the same; a different prompt does not.
fn prompt_hash(prompt: &[u32]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325 ^ (prompt.len() as u64);
    for id in prompt {
        hash = (hash ^ u64::from(*id)).wrapping_mul(0x100_0000_01b3);
    }
    hash.max(1)
}

/// The next token: the device argmax on the greedy path, the host sampler on
/// the row otherwise.
fn next_token(
    mode: Mode,
    sampler: &mut Sampler,
    device_argmax: u32,
    row: Option<&[f32]>,
) -> Result<u32, Refusal> {
    if mode.is_greedy() {
        return Ok(device_argmax);
    }
    let row = row.ok_or(Refusal::EmptyLogits)?;
    sampler.sample(row)
}

/// The sampling mode a request asks for.
///
/// One rule, owned by [`Mode::composed`]: `temperature = 0` is greedy whatever
/// else is set, and above zero `top_k`, `top_p` and `min_p` compose in that
/// order rather than one of them winning. A request that sets no truncation at
/// all is temperature alone.
fn mode_of(request: &GenerateRequest) -> Mode {
    Mode::composed(
        request.temperature,
        request.top_k,
        request.top_p,
        request.min_p,
    )
}

/// Why a produced token ended (or did not end) a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenEnd {
    /// Another token may follow.
    Continue,
    /// The token is the tokenizer's EOS or one of the request's stop ids.
    StopId,
    /// A stop string completed in the decoded text.
    StopString,
    /// The run produced `max_tokens` ids.
    Budget,
    /// The sequence has no KV row left in the plan's context.
    ContextLimit,
}

/// The end-of-run policy of one request: the token budget, the stop ids and the
/// decoded-text stop strings. One call per produced token answers whether that
/// token ends the run.
///
/// The precedence is `engine::generate`'s: a stop id first (the token that is
/// both EOS and the budget's last reports the id), then a stop string, then
/// the budget, then the context limit.
struct StopPolicy {
    max_tokens: u32,
    stop_token_ids: Vec<u32>,
    eos_token_id: Option<u32>,
    tokenizer: Arc<Tokenizer>,
    matcher: StopMatcher,
    /// Every id produced so far, in order: what the stop string is matched on.
    generated: Vec<u32>,
    /// Bytes of `tokenizer.decode(&generated)` already fed to the matcher.
    emitted_bytes: usize,
}

impl StopPolicy {
    fn new(request: &GenerateRequest, tokenizer: Arc<Tokenizer>) -> Self {
        let eos_token_id = tokenizer.eos_token_id();
        Self {
            max_tokens: request.max_tokens,
            stop_token_ids: request.stop_token_ids.clone(),
            eos_token_id,
            tokenizer,
            matcher: StopMatcher::new(request.stop_strings.clone()),
            generated: Vec::new(),
            emitted_bytes: 0,
        }
    }

    /// Takes the produced token and says whether the run ends with it.
    ///
    /// `position` is the sequence's row count before this token is appended, so
    /// `position >= context_tokens` is "there is no row for the next step".
    fn absorb(&mut self, token: u32, position: u32, context_tokens: u32) -> TokenEnd {
        self.generated.push(token);
        if self.stop_token_ids.contains(&token) || self.eos_token_id == Some(token) {
            return TokenEnd::StopId;
        }
        // Only decoded when there is a stop string to match: the transport
        // decodes the emitted ids for the client, and the engine does not need
        // the text for anything else.
        if !self.matcher.is_empty() {
            let delta = self
                .tokenizer
                .decode_delta(&self.generated, &mut self.emitted_bytes);
            if !delta.is_empty() && self.matcher.feed(&delta).1 {
                return TokenEnd::StopString;
            }
        }
        if self.generated.len() >= self.max_tokens as usize {
            return TokenEnd::Budget;
        }
        if position >= context_tokens {
            return TokenEnd::ContextLimit;
        }
        TokenEnd::Continue
    }

    /// The ids the request may still emit: `max_tokens` less the ones already
    /// produced. A drafted round caps its drafts at `remaining - 1` so the last
    /// round verifies only what the stream carries.
    fn remaining(&self) -> usize {
        (self.max_tokens as usize).saturating_sub(self.generated.len())
    }
}

/// Pushes an error token so the transport fails the request by name.
fn emit_error(sink: &TokenSink, message: &str) -> Result<(), ()> {
    tracing::error!(%message, "the request failed in the engine");
    sink.blocking_send(EngineToken {
        id: ERROR_CODE,
        flags: TOKEN_FLAG_ERROR | TOKEN_FLAG_FINAL,
        cached_tokens: 0,
    })
    .map_err(|_| ())
}

/// One reply from one rank, or why the cluster is lost.
fn receive_reply(cluster: &RankCluster, rank: usize) -> Result<RankReply, ServeFailure> {
    await_reply(&cluster.replies[rank], rank)
}

/// Waits for `rank`'s answer on its own reply channel.
///
/// **This is the seam a dead rank worker is seen at.** A worker that has died
/// drops its reply sender, so the receive answers [`RecvTimeoutError::Disconnected`]
/// at once — no timeout is waited out. A worker that is alive but wedged in a
/// driver call answers nothing and costs [`OP_TIMEOUT`]. Both are
/// [`ServeFailure::lost`]: the caller fails the running request, [`poison`]
/// fails everything queued behind it and turns the engine not-ready.
fn await_reply(replies: &Receiver<RankReply>, rank: usize) -> Result<RankReply, ServeFailure> {
    match replies.recv_timeout(OP_TIMEOUT) {
        Ok(reply) => Ok(reply),
        Err(RecvTimeoutError::Timeout) => Err(ServeFailure::lost(format!(
            "rank {rank} did not answer within {} s",
            OP_TIMEOUT.as_secs()
        ))),
        Err(RecvTimeoutError::Disconnected) => {
            Err(ServeFailure::lost(format!("rank {rank}'s worker stopped")))
        }
    }
}

/// Fails everything still waiting for the slot and turns the engine permanently
/// not-ready, naming `message` as the reason.
///
/// Called when the cluster is lost — a rank worker stopped answering, or the
/// engine thread panicked mid-protocol. The model state is unknown, so no later
/// request can be served: a request left in the queue would otherwise wait for
/// a slot that will never open, and the transport would only find out at its
/// own `request_timeout_ms`. Both halves of the contract live here so there is
/// one place to read: every queued request's sink gets an error token, the slot
/// is freed, the phase is `Failed` (`/healthz` 503 with `message`), and a later
/// [`Engine::submit`] is refused with `NotInitialised`.
fn poison(inner: &Inner, message: String) {
    let waiting: Vec<Queued> = {
        let mut state = inner.lock_state();
        state.running = None;
        state.phase = Phase::Failed(message.clone());
        state.queue.drain(..).collect()
    };
    inner.wake.notify_all();
    // Outside the lock: each `emit_error` writes into that request's sink.
    for queued in &waiting {
        let _ = emit_error(&queued.request.sink, &message);
    }
}

/// Opens the sequence on all four ranks and returns the tail's answer.
fn open_on_ranks(
    cluster: &RankCluster,
    prompt: Arc<[u32]>,
    gather: bool,
) -> Result<OpenAnswer, ServeFailure> {
    prefill_command(cluster, RankCommand::Open { prompt, gather }, gather)
}

/// One prefill command (`Open` or `Append`) on all four ranks, answered by the
/// tail's row.
///
/// Every rank's reply is consumed before a refusal is returned, so an early
/// failure cannot leave a peer's channel a reply behind.
fn prefill_command(
    cluster: &RankCluster,
    command: RankCommand,
    gather: bool,
) -> Result<OpenAnswer, ServeFailure> {
    // The rows this command carries: `Open` a whole prompt, `Append` a suffix.
    let prefilled_rows = match &command {
        RankCommand::Open { prompt, .. } => prompt.len(),
        RankCommand::Append { ids, .. } => ids.len(),
        _ => 0,
    };
    cluster.broadcast(command);
    let tail = cluster.tail();
    let mut answer: Option<OpenAnswer> = None;
    let mut refused: Option<String> = None;
    for rank in 0..cluster.parties() {
        match receive_reply(cluster, rank)? {
            RankReply::Prefilled {
                rank: from,
                position,
                chunks,
                next_token,
                all_finite,
                logits,
            } => {
                if from as usize != rank {
                    return Err(ServeFailure::lost(format!(
                        "rank {rank} answered as rank {from}"
                    )));
                }
                if !all_finite {
                    refused.get_or_insert(format!("rank {rank}'s prefill was not finite"));
                }
                if rank == tail {
                    answer = Some(OpenAnswer {
                        position,
                        next_token,
                        logits,
                        chunks,
                        prefilled_rows: u32::try_from(prefilled_rows).unwrap_or(0),
                    });
                }
            }
            RankReply::Failed {
                rank: from,
                message,
            } => {
                refused.get_or_insert(format!("rank {from}: {message}"));
            }
            other => {
                return Err(ServeFailure::lost(format!(
                    "rank {rank} answered a prefill with {other:?}"
                )));
            }
        }
    }
    if let Some(message) = refused {
        return Err(ServeFailure::request(message));
    }
    let Some(answer) = answer else {
        return Err(ServeFailure::lost(
            "the tail rank answered no prefill".to_owned(),
        ));
    };
    if gather && answer.logits.is_none() {
        return Err(ServeFailure::lost(
            "the tail rank sent no logits row for a sampling request".to_owned(),
        ));
    }
    Ok(answer)
}

/// Sends one command to every rank and answers every rank's reply, in rank
/// order.
///
/// The collective that is not a prefill: a park, an import, a checkpoint
/// capture, restore or release, the shape probe and the close all answer one
/// reply per rank and no rank's answer is a row. A rank that answered as
/// another rank is a lost cluster; a refusal is returned to the caller, which
/// decides whether it fails the request (`refusal_of`).
fn collective(cluster: &RankCluster, command: RankCommand) -> Result<Vec<RankReply>, ServeFailure> {
    cluster.broadcast(command);
    let mut replies: Vec<RankReply> = Vec::with_capacity(cluster.parties());
    for rank in 0..cluster.parties() {
        let reply = receive_reply(cluster, rank)?;
        if let RankReply::Failed { rank: from, .. } = &reply
            && *from as usize != rank
        {
            return Err(ServeFailure::lost(format!(
                "rank {rank} answered as rank {from}"
            )));
        }
        replies.push(reply);
    }
    Ok(replies)
}

/// The first refusal among `replies`, as the message a request fails with.
fn refusal_of(replies: &[RankReply]) -> Option<String> {
    let mut message: Option<String> = None;
    for reply in replies {
        if let RankReply::Failed {
            rank,
            message: text,
        } = reply
        {
            message.get_or_insert(format!("rank {rank}: {text}"));
        }
    }
    message
}

/// Exports rows `[first, first+count)` on every rank into one parked block.
///
/// The block's bytes are the four ranks' buffers, each exactly the size the
/// core answered at startup.
fn park_on_ranks(
    cluster: &RankCluster,
    first: u32,
    count: u32,
    rank_bytes: &Arc<Vec<u64>>,
) -> Result<BlockPayload, ServeFailure> {
    let replies = collective(
        cluster,
        RankCommand::Park {
            first,
            count,
            rank_bytes: Arc::clone(rank_bytes),
        },
    )?;
    if let Some(message) = refusal_of(&replies) {
        return Err(ServeFailure::request(message));
    }
    let mut ranks: Vec<Arc<Vec<u8>>> = Vec::with_capacity(cluster.parties());
    for (rank, reply) in replies.into_iter().enumerate() {
        match reply {
            RankReply::Parked { rank: from, bytes } => {
                if from as usize != rank {
                    return Err(ServeFailure::lost(format!(
                        "rank {rank} answered as rank {from}"
                    )));
                }
                ranks.push(Arc::new(bytes));
            }
            other => {
                return Err(ServeFailure::lost(format!(
                    "rank {rank} answered a park with {other:?}"
                )));
            }
        }
    }
    Ok(BlockPayload { ranks })
}

/// Writes one parked block's bytes back into rows `[first, first+count)` on
/// every rank: the import half of a hit.
fn import_on_ranks(
    cluster: &RankCluster,
    first: u32,
    count: u32,
    payload: &BlockPayload,
) -> Result<(), ServeFailure> {
    if payload.ranks.len() != cluster.parties() {
        return Err(ServeFailure::request(format!(
            "a parked block holds {} rank buffers, the cluster has {}",
            payload.ranks.len(),
            cluster.parties()
        )));
    }
    // A layer split's ranks may hold different numbers of rows, so the command
    // carries every rank's buffer and each worker picks its own.
    let replies = collective(
        cluster,
        RankCommand::Import {
            first,
            count,
            bytes: payload.clone(),
        },
    )?;
    if let Some(message) = refusal_of(&replies) {
        return Err(ServeFailure::request(message));
    }
    for (rank, reply) in replies.into_iter().enumerate() {
        if !matches!(reply, RankReply::Imported) {
            return Err(ServeFailure::lost(format!(
                "rank {rank} answered an import with {reply:?}"
            )));
        }
    }
    Ok(())
}

/// Captures the recurrence into ladder slot `slot` on every rank and answers
/// the position the four agree on.
fn capture_checkpoint_on_ranks(cluster: &RankCluster, slot: u32) -> Result<u32, ServeFailure> {
    let replies = collective(
        cluster,
        RankCommand::CaptureCheckpoint {
            slot: slot as usize,
        },
    )?;
    if let Some(message) = refusal_of(&replies) {
        return Err(ServeFailure::request(message));
    }
    let mut position: Option<u32> = None;
    for (rank, reply) in replies.into_iter().enumerate() {
        match reply {
            RankReply::Captured {
                rank: from,
                position: at,
                bytes,
            } => {
                if from as usize != rank {
                    return Err(ServeFailure::lost(format!(
                        "rank {rank} answered as rank {from}"
                    )));
                }
                tracing::debug!(
                    rank,
                    slot,
                    position = at,
                    bytes,
                    "a block checkpoint was captured"
                );
                match position {
                    Some(seen) if seen != at => {
                        return Err(ServeFailure::lost(format!(
                            "rank {rank} captured a checkpoint at {at}, the others at {seen}"
                        )));
                    }
                    _ => position = Some(at),
                }
            }
            other => {
                return Err(ServeFailure::lost(format!(
                    "rank {rank} answered a capture with {other:?}"
                )));
            }
        }
    }
    position.ok_or_else(|| ServeFailure::lost("no rank captured a checkpoint".to_owned()))
}

/// Restores ladder slot `slot` into every rank's sequence. **The import must
/// have run first**: the core refuses a restore past the rows the sequence has
/// written or imported.
fn restore_checkpoint_on_ranks(cluster: &RankCluster, slot: u32) -> Result<u32, ServeFailure> {
    let replies = collective(
        cluster,
        RankCommand::RestoreCheckpoint {
            slot: slot as usize,
        },
    )?;
    if let Some(message) = refusal_of(&replies) {
        return Err(ServeFailure::request(message));
    }
    let mut position: Option<u32> = None;
    for (rank, reply) in replies.into_iter().enumerate() {
        match reply {
            RankReply::Restored {
                rank: from,
                position: at,
            } => {
                if from as usize != rank {
                    return Err(ServeFailure::lost(format!(
                        "rank {rank} answered as rank {from}"
                    )));
                }
                position = Some(at);
            }
            other => {
                return Err(ServeFailure::lost(format!(
                    "rank {rank} answered a restore with {other:?}"
                )));
            }
        }
    }
    position.ok_or_else(|| ServeFailure::lost("no rank restored a checkpoint".to_owned()))
}

/// What one rank answered about the cache's shape: the block bytes, the
/// checkpoint reserve and the plan's chunk bound.
#[derive(Clone, Copy, Debug)]
struct RankShape {
    block: BlockBytes,
    checkpoints: u32,
    chunk_max: u32,
}

/// Asks the four ranks for the block-bytes answer, the checkpoint reserve and
/// the chunk bound. Runs at startup, before any sequence opens.
fn probe_shape(cluster: &RankCluster, block_tokens: u32) -> Result<Vec<RankShape>, String> {
    let replies = collective(cluster, RankCommand::Shape { block_tokens })
        .map_err(|failure| failure.message)?;
    if let Some(message) = refusal_of(&replies) {
        return Err(message);
    }
    let mut shapes: Vec<RankShape> = Vec::with_capacity(cluster.parties());
    for reply in replies {
        match reply {
            RankReply::Shape {
                rank,
                block,
                checkpoints,
                chunk_max,
            } => {
                if rank as usize != shapes.len() {
                    return Err(format!("rank {} answered as rank {rank}", shapes.len()));
                }
                shapes.push(RankShape {
                    block,
                    checkpoints,
                    chunk_max,
                });
            }
            other => return Err(format!("a rank answered the shape probe with {other:?}")),
        }
    }
    Ok(shapes)
}

/// What the prefix cache decided for one request, and what the driver needs to
/// finish it: the namespace, the session and the plan.
struct RequestCachePlan {
    /// The namespace salt: the client's `cache_key` and, when P4 lands, the
    /// request's image content hashes.
    salt: String,
    /// The session the request claims, kept for the pins at the turn's end.
    session: Option<String>,
    /// The cache's decision: the chain, the hit boundary, the restore point
    /// and the blocks to import.
    hit: HitPlan,
}

/// The namespace salt: `cache_key` verbatim. The image hashes join it when the
/// vision path does (P4).
fn cache_salt(request: &GenerateRequest) -> String {
    request.cache_key.clone().unwrap_or_default()
}

/// The cache's per-request decision, taken on the engine thread before any
/// device work.
fn plan_request(
    cache: &mut Option<PrefixCache>,
    request: &GenerateRequest,
    prompt: &[u32],
) -> Option<RequestCachePlan> {
    let cache = cache.as_mut()?;
    let salt = cache_salt(request);
    let hit = cache.plan(prompt.len() as u32, prompt, &salt);
    Some(RequestCachePlan {
        salt,
        session: request.session_id.clone(),
        hit,
    })
}

/// The head of a prefill: walks `prompt[from..to]` on the four ranks, one
/// ladder stop at a time, capturing a checkpoint at every stop the ladder has
/// a slot for.
///
/// `opening` is true when the walk's first forward is the sequence's `Open`
/// (a cold prompt) and false when the sequence is already open (the gap above
/// a restored checkpoint). The last forward's answer is returned; a walk of no
/// tokens returns `None`.
fn walk_prompt(
    cluster: &RankCluster,
    cache: &mut PrefixCache,
    prompt: &Arc<[u32]>,
    from: u32,
    to: u32,
    opening: bool,
) -> Result<Option<OpenAnswer>, ServeFailure> {
    let step = cache.config().prefix_checkpoint_tokens.max(1);
    let mut position = from;
    let mut first = opening;
    let mut answer: Option<OpenAnswer> = None;
    while position < to {
        // The next ladder stop after the position, capped at the head's end: a
        // forward never crosses a stop it could have captured at.
        let stop = ((position / step) + 1) * step;
        let end = stop.min(to);
        let ids: Arc<[u32]> = Arc::from(&prompt[position as usize..end as usize]);
        let command = if first {
            RankCommand::Open {
                prompt: ids,
                gather: false,
            }
        } else {
            RankCommand::Append { ids, gather: false }
        };
        first = false;
        answer = Some(prefill_command(cluster, command, false)?);
        position = end;
        if position.is_multiple_of(step)
            && let Some(slot) = cache.ladder_slot_for_capture(position)
        {
            let captured = capture_checkpoint_on_ranks(cluster, slot)?;
            cache.ladder_commit(slot, captured);
        }
    }
    Ok(answer)
}

/// Prefills the prompt on the four ranks: the cache's hit path, the cold path
/// with its ladder stops, and the pinned tail chunk on both.
///
/// **The tail is the identity contract.** With the cache on, the prompt's last
/// `prefill_tail_tokens` tokens are always one chunk of exactly that width, on
/// the cold and the cached path alike, so the prompt's last row is computed in
/// the same forward form either way. With the cache off the prompt is one
/// `Open` of the whole thing, byte for byte the path before the cache.
fn open_with_cache(
    cluster: &RankCluster,
    cache: &mut Option<PrefixCache>,
    prompt: &Arc<[u32]>,
    plan: Option<&RequestCachePlan>,
    gather: bool,
) -> Result<OpenAnswer, ServeFailure> {
    let Some(state) = cache.as_mut() else {
        return open_on_ranks(cluster, Arc::clone(prompt), gather);
    };
    let settings = state.config().clone();
    let n = prompt.len() as u32;
    let tail = settings.prefill_tail_tokens.min(n);
    let head_end = n - tail;

    // The head: [0, head_end), from the cache or cold.
    let mut answer: Option<OpenAnswer> = None;
    if head_end > 0 {
        match plan.and_then(|plan| plan.hit.restore.map(|at| (plan, at))) {
            Some((plan, restore)) => {
                let started = Instant::now();
                // The cheapest open there is: one row, and it is what reserves
                // the checkpoint sets before the expert tier opens.
                prefill_command(
                    cluster,
                    RankCommand::Open {
                        prompt: Arc::from(&prompt[..1]),
                        gather: false,
                    },
                    false,
                )?;
                for span in &plan.hit.import {
                    let payload = state.payload(&span.id).ok_or_else(|| {
                        ServeFailure::request(format!(
                            "the cache lost block {} before it could be imported",
                            span.id.hex()
                        ))
                    })?;
                    import_on_ranks(cluster, span.start, span.len, payload)?;
                }
                let restored = restore_checkpoint_on_ranks(cluster, restore.slot)?;
                if restored != restore.position {
                    return Err(ServeFailure::lost(format!(
                        "the restore put the sequence at {restored}, the ladder says {}",
                        restore.position
                    )));
                }
                let nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                state.observe_restore(nanos, plan.hit.import.len() as u64);
                answer = walk_prompt(cluster, state, prompt, restore.position, head_end, false)?;
            }
            None => {
                answer = walk_prompt(cluster, state, prompt, 0, head_end, true)?;
            }
        }
    }

    // The pinned tail: exactly `tail` rows in one chunk.
    if tail > 0 {
        answer = Some(if head_end == 0 {
            prefill_command(
                cluster,
                RankCommand::Open {
                    prompt: Arc::clone(prompt),
                    gather,
                },
                gather,
            )?
        } else {
            prefill_command(
                cluster,
                RankCommand::Append {
                    ids: Arc::from(&prompt[head_end as usize..]),
                    gather,
                },
                gather,
            )?
        });
    }
    answer.ok_or_else(|| ServeFailure::request("the prompt prefilled no tokens".to_owned()))
}

/// Banks a finished prompt's blocks and pins its session, before the sequence
/// closes: the rows are in the arena now and nowhere else.
///
/// Only the **bankable** chain goes in — the whole blocks below the pinned tail
/// ([`crate::cache::PrefixCache::bankable_tokens`]) — and only the blocks the
/// cache does not already hold are exported.
fn bank_prompt(
    cluster: &RankCluster,
    cache: &mut PrefixCache,
    plan: &RequestCachePlan,
) -> Result<(), ServeFailure> {
    let rank_bytes = Arc::new(cache.rows().per_block.clone());
    let mut parent = cache.hasher(&plan.salt).root();
    for span in &plan.hit.chain {
        if cache.payload(&span.id).is_none() {
            let payload = park_on_ranks(cluster, span.start, span.len, &rank_bytes)?;
            if let Err(refusal) = cache.put_block(parent, span, payload) {
                // The chain cannot be held past here: the budget is full of
                // pinned blocks, so this block and the rest of the chain go.
                tracing::warn!(
                    %refusal,
                    block = %span.id.hex(),
                    "the prefix cache refused a block"
                );
                break;
            }
        }
        parent = span.id;
    }
    if let Some(session) = plan.session.as_deref() {
        cache.pin_session(session, &plan.hit.chain);
    }
    Ok(())
}

/// Steps one token on all four ranks and returns the tail's answer.
fn step_on_ranks(
    cluster: &RankCluster,
    token: u32,
    gather: bool,
) -> Result<StepAnswer, ServeFailure> {
    cluster.broadcast(RankCommand::Step { token, gather });
    let tail = cluster.tail();
    let mut answer: Option<StepAnswer> = None;
    let mut refused: Option<String> = None;
    for rank in 0..cluster.parties() {
        match receive_reply(cluster, rank)? {
            RankReply::Stepped {
                rank: from,
                position,
                next_token,
                all_finite,
                logits,
            } => {
                if from as usize != rank {
                    return Err(ServeFailure::lost(format!(
                        "rank {rank} answered as rank {from}"
                    )));
                }
                if !all_finite {
                    refused.get_or_insert(format!("rank {rank}'s step was not finite"));
                }
                if rank == tail {
                    answer = Some(StepAnswer {
                        position,
                        next_token,
                        logits,
                    });
                }
            }
            RankReply::Failed {
                rank: from,
                message,
            } => {
                refused.get_or_insert(format!("rank {from}: {message}"));
            }
            other => {
                return Err(ServeFailure::lost(format!(
                    "rank {rank} answered a step with {other:?}"
                )));
            }
        }
    }
    if let Some(message) = refused {
        return Err(ServeFailure::request(message));
    }
    let Some(answer) = answer else {
        return Err(ServeFailure::lost(
            "the tail rank answered no step".to_owned(),
        ));
    };
    if gather && answer.logits.is_none() {
        return Err(ServeFailure::lost(
            "the tail rank sent no logits row for a sampling step".to_owned(),
        ));
    }
    Ok(answer)
}

/// One drafted round's verify half on all four ranks: every rank runs
/// `mtp::run_round` over its own sequence, so every rank holds the same ids;
/// the tail's answer is the round's and the peers must agree with it (a
/// disagreement is a divergent sequence, which is a lost cluster).
fn round_on_ranks(
    cluster: &RankCluster,
    pending: u32,
    drafts: &[u32],
) -> Result<(RoundOutcome, u32), ServeFailure> {
    cluster.broadcast(RankCommand::Round {
        pending,
        drafts: Arc::from(drafts),
    });
    let tail = cluster.tail();
    let mut answers: Vec<Option<(u32, RoundOutcome)>> = vec![None; cluster.parties()];
    let mut refused: Option<String> = None;
    for (rank, slot) in answers.iter_mut().enumerate() {
        match receive_reply(cluster, rank)? {
            RankReply::Rounded {
                rank: from,
                outcome,
                position,
            } => {
                if from as usize != rank {
                    return Err(ServeFailure::lost(format!(
                        "rank {rank} answered as rank {from}"
                    )));
                }
                if !outcome.all_finite {
                    refused.get_or_insert(format!("rank {rank}'s round was not finite"));
                }
                *slot = Some((position, outcome));
            }
            RankReply::Failed {
                rank: from,
                message,
            } => {
                refused.get_or_insert(format!("rank {from}: {message}"));
            }
            other => {
                return Err(ServeFailure::lost(format!(
                    "rank {rank} answered a speculative round with {other:?}"
                )));
            }
        }
    }
    if let Some(message) = refused {
        return Err(ServeFailure::request(message));
    }
    let Some(Some((position, outcome))) = answers.get(tail).cloned() else {
        return Err(ServeFailure::lost(
            "the tail rank answered no speculative round".to_owned(),
        ));
    };
    for (rank, answer) in answers.iter().enumerate() {
        let Some((_, peer)) = answer else {
            return Err(ServeFailure::lost(format!(
                "rank {rank} answered no speculative round"
            )));
        };
        if peer.emitted != outcome.emitted || peer.drafted != outcome.drafted {
            return Err(ServeFailure::lost(format!(
                "rank {rank} accepted {} drafts of {} ids, the tail {} of {}: the ranks' \
                 sequences disagree",
                peer.drafted,
                peer.emitted.len(),
                outcome.drafted,
                outcome.emitted.len()
            )));
        }
    }
    Ok((outcome, position))
}

/// One sampled round's verify on all four ranks: every rank runs the verify
/// with the target rows gathered, and the tail's rows are the round's (the
/// peers hold the same bytes after the banded head's gather and send none).
///
/// No accept rule runs here: the sampled policy on the engine thread owns it,
/// and asks for [`restore_row_on_ranks`] when a draft did not stand.
fn round_rows_on_ranks(
    cluster: &RankCluster,
    pending: u32,
    drafts: &[u32],
) -> Result<(RoundRows, u32), ServeFailure> {
    cluster.broadcast(RankCommand::RoundRows {
        pending,
        drafts: Arc::from(drafts),
    });
    let tail = cluster.tail();
    let mut answers: Vec<Option<SampledVerifyReply>> =
        (0..cluster.parties()).map(|_| None).collect();
    let mut refused: Option<String> = None;
    for (rank, slot) in answers.iter_mut().enumerate() {
        match receive_reply(cluster, rank)? {
            RankReply::RoundedRows {
                rank: from,
                verified,
                rows,
                position,
                verify_ns,
                all_finite,
            } => {
                if from as usize != rank {
                    return Err(ServeFailure::lost(format!(
                        "rank {rank} answered as rank {from}"
                    )));
                }
                if !all_finite {
                    refused.get_or_insert(format!("rank {rank}'s round was not finite"));
                }
                *slot = Some(SampledVerifyReply {
                    position,
                    verified,
                    rows,
                    verify_ns,
                    all_finite,
                });
            }
            RankReply::Failed {
                rank: from,
                message,
            } => {
                refused.get_or_insert(format!("rank {from}: {message}"));
            }
            other => {
                return Err(ServeFailure::lost(format!(
                    "rank {rank} answered a sampled round with {other:?}"
                )));
            }
        }
    }
    if let Some(message) = refused {
        return Err(ServeFailure::request(message));
    }
    let Some(tail_reply) = answers.get_mut(tail).and_then(Option::take) else {
        return Err(ServeFailure::lost(
            "the tail rank answered no sampled round".to_owned(),
        ));
    };
    for (rank, answer) in answers.iter().enumerate() {
        // The tail's reply is this round's own (it was taken above): the peers
        // are the other three.
        if rank == tail {
            continue;
        }
        let Some(peer) = answer else {
            return Err(ServeFailure::lost(format!(
                "rank {rank} answered no sampled round"
            )));
        };
        if peer.verified != tail_reply.verified {
            return Err(ServeFailure::lost(format!(
                "rank {rank} verified {} ids, the tail {}: the ranks' sequences disagree",
                peer.verified.len(),
                tail_reply.verified.len()
            )));
        }
    }
    assert_eq!(tail_reply.rows.len(), drafts.len() + 1);
    Ok((
        RoundRows {
            pending,
            verified: tail_reply.verified,
            rows: tail_reply.rows,
            verify_ns: tail_reply.verify_ns,
            all_finite: tail_reply.all_finite,
        },
        tail_reply.position,
    ))
}

/// One rank's answer to [`RankCommand::RoundRows`], collected before the
/// agreement check and the tail's rows are taken.
struct SampledVerifyReply {
    position: u32,
    verified: Vec<u32>,
    rows: Vec<Vec<f32>>,
    verify_ns: u64,
    all_finite: bool,
}

/// One rank's answer to [`RankCommand::DraftRows`].
struct SampledDraftReply {
    greedy: u32,
    rows: Vec<Vec<f32>>,
    draft_ns: u64,
    band_ns: u64,
}

/// The sampled round's rollback on all four ranks; answers the position the
/// sequence holds after it and the tail's wall.
fn restore_row_on_ranks(cluster: &RankCluster, row: u32) -> Result<(u32, u64), ServeFailure> {
    cluster.broadcast(RankCommand::RestoreRow { row });
    let tail = cluster.tail();
    let mut answers: Vec<Option<(u32, u64)>> = vec![None; cluster.parties()];
    let mut refused: Option<String> = None;
    for (rank, slot) in answers.iter_mut().enumerate() {
        match receive_reply(cluster, rank)? {
            RankReply::RowRestored {
                rank: from,
                position,
                elapsed_ns,
            } => {
                if from as usize != rank {
                    return Err(ServeFailure::lost(format!(
                        "rank {rank} answered as rank {from}"
                    )));
                }
                *slot = Some((position, elapsed_ns));
            }
            RankReply::Failed {
                rank: from,
                message,
            } => {
                refused.get_or_insert(format!("rank {from}: {message}"));
            }
            other => {
                return Err(ServeFailure::lost(format!(
                    "rank {rank} answered a row restore with {other:?}"
                )));
            }
        }
    }
    if let Some(message) = refused {
        return Err(ServeFailure::request(message));
    }
    let Some(Some((tail_position, elapsed_ns))) = answers.get(tail).copied() else {
        return Err(ServeFailure::lost(
            "the tail rank answered no row restore".to_owned(),
        ));
    };
    for (rank, answer) in answers.iter().enumerate() {
        let Some((position, _)) = answer else {
            return Err(ServeFailure::lost(format!(
                "rank {rank} answered no row restore"
            )));
        };
        if *position != tail_position {
            return Err(ServeFailure::lost(format!(
                "rank {rank} restored to row {position}, the tail to {tail_position}: the \
                 ranks' sequences disagree"
            )));
        }
    }
    Ok((tail_position, elapsed_ns))
}

/// Points the draft module at the round's seed on all four ranks.
fn draft_seed_on_ranks(cluster: &RankCluster, seed: MtpSeed) -> Result<(), ServeFailure> {
    cluster.broadcast(RankCommand::DraftSeed {
        hidden_row: seed.last_row,
        position: seed.last_position,
    });
    let mut refused: Option<String> = None;
    for rank in 0..cluster.parties() {
        match receive_reply(cluster, rank)? {
            RankReply::DraftSeeded { rank: from } => {
                if from as usize != rank {
                    return Err(ServeFailure::lost(format!(
                        "rank {rank} answered as rank {from}"
                    )));
                }
            }
            RankReply::Failed {
                rank: from,
                message,
            } => {
                refused.get_or_insert(format!("rank {from}: {message}"));
            }
            other => {
                return Err(ServeFailure::lost(format!(
                    "rank {rank} answered a draft seed with {other:?}"
                )));
            }
        }
    }
    if let Some(message) = refused {
        return Err(ServeFailure::request(message));
    }
    Ok(())
}

/// One sampled draft step on all four ranks: the module pass (and the banded
/// head unless `advance`), with the tail's sample row coming back to the
/// engine. The peers' greedy ids must agree with the tail's.
fn draft_rows_on_ranks(
    cluster: &RankCluster,
    token: u32,
    advance: bool,
    gather: bool,
) -> Result<DraftStepRows, ServeFailure> {
    cluster.broadcast(RankCommand::DraftRows {
        token,
        advance,
        gather,
    });
    let tail = cluster.tail();
    let mut answers: Vec<Option<SampledDraftReply>> =
        (0..cluster.parties()).map(|_| None).collect();
    let mut refused: Option<String> = None;
    for (rank, slot) in answers.iter_mut().enumerate() {
        match receive_reply(cluster, rank)? {
            RankReply::DraftRowed {
                rank: from,
                greedy,
                rows,
                draft_ns,
                band_ns,
            } => {
                if from as usize != rank {
                    return Err(ServeFailure::lost(format!(
                        "rank {rank} answered as rank {from}"
                    )));
                }
                *slot = Some(SampledDraftReply {
                    greedy,
                    rows,
                    draft_ns,
                    band_ns,
                });
            }
            RankReply::Failed {
                rank: from,
                message,
            } => {
                refused.get_or_insert(format!("rank {from}: {message}"));
            }
            other => {
                return Err(ServeFailure::lost(format!(
                    "rank {rank} answered a draft row step with {other:?}"
                )));
            }
        }
    }
    if let Some(message) = refused {
        return Err(ServeFailure::request(message));
    }
    let Some(tail_reply) = answers.get_mut(tail).and_then(Option::take) else {
        return Err(ServeFailure::lost(
            "the tail rank answered no draft row step".to_owned(),
        ));
    };
    for (rank, answer) in answers.iter().enumerate() {
        // The tail's reply is this step's own (it was taken above): the peers
        // are the other three.
        if rank == tail {
            continue;
        }
        let Some(peer) = answer else {
            return Err(ServeFailure::lost(format!(
                "rank {rank} answered no draft row step"
            )));
        };
        if peer.greedy != tail_reply.greedy {
            return Err(ServeFailure::lost(format!(
                "rank {rank} reduced draft id {}, the tail {}: the ranks' sequences disagree",
                peer.greedy, tail_reply.greedy
            )));
        }
    }
    // The advance samples nothing and a comparing round asks for no row; a
    // drawn round's step carries exactly one.
    assert!(!advance || tail_reply.rows.is_empty());
    assert!(advance || !gather || tail_reply.rows.len() == 1);
    assert!(gather || tail_reply.rows.is_empty());
    Ok(DraftStepRows {
        greedy: tail_reply.greedy,
        logits: tail_reply.rows.into_iter().next().unwrap_or_default(),
        draft_ns: tail_reply.draft_ns,
        band_ns: tail_reply.band_ns,
    })
}

/// One MTP draft chain on all four ranks (a four-rank band rendezvous a step),
/// with no verify. The tail's drafts are the chain's; the peers' must have
/// proposed the same ids.
fn mtp_drafts_on_ranks(
    cluster: &RankCluster,
    pending: u32,
    seed: MtpSeed,
    k: usize,
) -> Result<MtpDrafts, ServeFailure> {
    let depth = u32::try_from(k).map_err(|_| ServeFailure::request("an MTP depth".to_owned()))?;
    cluster.broadcast(RankCommand::MtpDrafts {
        pending,
        last_row: seed.last_row,
        last_token: seed.last_token,
        last_position: seed.last_position,
        k: depth,
    });
    let tail = cluster.tail();
    let mut answers: Vec<Option<MtpDrafts>> = vec![None; cluster.parties()];
    let mut refused: Option<String> = None;
    for (rank, slot) in answers.iter_mut().enumerate() {
        match receive_reply(cluster, rank)? {
            RankReply::MtpDrafted { rank: from, drafts } => {
                if from as usize != rank {
                    return Err(ServeFailure::lost(format!(
                        "rank {rank} answered as rank {from}"
                    )));
                }
                *slot = Some(drafts);
            }
            RankReply::Failed {
                rank: from,
                message,
            } => {
                refused.get_or_insert(format!("rank {from}: {message}"));
            }
            other => {
                return Err(ServeFailure::lost(format!(
                    "rank {rank} answered an MTP draft chain with {other:?}"
                )));
            }
        }
    }
    if let Some(message) = refused {
        return Err(ServeFailure::request(message));
    }
    let Some(Some(drafts)) = answers.get(tail).cloned() else {
        return Err(ServeFailure::lost(
            "the tail rank answered no MTP draft chain".to_owned(),
        ));
    };
    for (rank, answer) in answers.iter().enumerate() {
        let Some(peer) = answer else {
            return Err(ServeFailure::lost(format!(
                "rank {rank} answered no MTP draft chain"
            )));
        };
        if peer.drafts != drafts.drafts {
            return Err(ServeFailure::lost(format!(
                "rank {rank} proposed {} drafts, the tail {}: the ranks' sequences disagree",
                peer.drafts.len(),
                drafts.drafts.len()
            )));
        }
    }
    Ok(drafts)
}

/// Fills the draft module's KV over the prompt on all four ranks and answers
/// the wall time, in nanoseconds. One draft step a prompt row: the module is
/// not part of the target's prefill, so its cache starts empty and is filled
/// teacher-forced (`mtp::draft_prefill`).
fn draft_prefill_on_ranks(cluster: &RankCluster, prompt: &Arc<[u32]>) -> Result<u64, ServeFailure> {
    let replies = collective(
        cluster,
        RankCommand::DraftPrefill {
            prompt: Arc::clone(prompt),
        },
    )?;
    if let Some(message) = refusal_of(&replies) {
        return Err(ServeFailure::request(message));
    }
    let mut elapsed: Option<u64> = None;
    for (rank, reply) in replies.into_iter().enumerate() {
        match reply {
            RankReply::DraftPrefilled {
                rank: from,
                steps,
                elapsed_ns,
            } => {
                if from as usize != rank {
                    return Err(ServeFailure::lost(format!(
                        "rank {rank} answered as rank {from}"
                    )));
                }
                tracing::debug!(rank, steps, elapsed_ns, "the draft module's KV is filled");
                elapsed = Some(elapsed_ns);
            }
            other => {
                return Err(ServeFailure::lost(format!(
                    "rank {rank} answered a draft prefill with {other:?}"
                )));
            }
        }
    }
    elapsed.ok_or_else(|| ServeFailure::lost("no rank answered a draft prefill".to_owned()))
}

/// Closes the sequence on all four ranks.
fn close_on_ranks(cluster: &RankCluster) -> Result<(), ServeFailure> {
    cluster.broadcast(RankCommand::Close);
    for rank in 0..cluster.parties() {
        match receive_reply(cluster, rank)? {
            RankReply::Closed => {}
            other => {
                return Err(ServeFailure::lost(format!(
                    "rank {rank} answered a close with {other:?}"
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The committed byte-level fixture: one token per byte, so the ids in
    /// these tests are their own text.
    fn fixture() -> Arc<Tokenizer> {
        Arc::new(
            Tokenizer::from_model_directory("tests/fixtures/model")
                .expect("the fixture tokenizer is committed"),
        )
    }

    /// A request with no sink consumer to speak of; only its fields are read.
    fn base_request() -> GenerateRequest {
        let (sink, _receiver) = tokio::sync::mpsc::channel(4);
        GenerateRequest {
            prompt_tokens: vec![1, 2, 3],
            max_tokens: 8,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: 0,
            seed_given: false,
            stop_token_ids: Vec::new(),
            stop_strings: Vec::new(),
            stream: false,
            priority: 0,
            session_id: None,
            cache_key: None,
            sink,
        }
    }

    /// A request's four knobs reach the sampler composed: greedy outranks them
    /// all, and above zero the truncations are carried together rather than one
    /// of them winning (the defect SRV-4 closed). The composition itself — which
    /// prefix each threshold asks for — is `sampling.rs`'s test.
    #[test]
    fn a_requests_knobs_compose_and_greedy_outranks_them() {
        let mut request = base_request();
        request.temperature = 0.0;
        request.top_k = 4;
        request.top_p = 0.9;
        request.min_p = 0.1;
        assert_eq!(mode_of(&request), Mode::greedy());
        assert!(mode_of(&request).is_greedy());

        // Above zero all three survive together.
        request.temperature = 0.8;
        let all = mode_of(&request);
        assert!(!all.is_greedy());
        assert_eq!(all, Mode::composed(0.8, 4, 0.9, 0.1));
        assert_ne!(
            all,
            Mode::top_k(0.8, 4),
            "top_k must not hide top_p or min_p"
        );
        assert_ne!(all, Mode::top_p(0.8, 0.9));
        assert_ne!(all, Mode::min_p(0.8, 0.1));

        // Each knob on its own is its own mode, and none is temperature alone.
        request.top_k = 0;
        request.min_p = 0.0;
        assert_eq!(mode_of(&request), Mode::top_p(0.8, 0.9));
        request.top_p = 1.0;
        request.min_p = 0.1;
        assert_eq!(mode_of(&request), Mode::min_p(0.8, 0.1));
        request.min_p = 0.0;
        assert_eq!(mode_of(&request), Mode::temperature(0.8));
        request.top_k = 4;
        assert_eq!(mode_of(&request), Mode::top_k(0.8, 4));
    }

    #[test]
    fn a_never_set_stop_policy_binds_flags_eos_budget_and_context() {
        let tokenizer = fixture();
        // Stop ids win over the budget on the same token.
        let mut request = base_request();
        request.max_tokens = 2;
        request.stop_token_ids = vec![u32::from(b'B')];
        let mut policy = StopPolicy::new(&request, Arc::clone(&tokenizer));
        assert_eq!(policy.absorb(u32::from(b'A'), 3, 64), TokenEnd::Continue);
        assert_eq!(policy.absorb(u32::from(b'B'), 4, 64), TokenEnd::StopId);

        // The tokenizer's own EOS stops even when the request names no ids.
        let mut request = base_request();
        request.max_tokens = 8;
        let mut policy = StopPolicy::new(&request, Arc::clone(&tokenizer));
        assert_eq!(policy.absorb(65, 3, 64), TokenEnd::Continue);
        assert_eq!(policy.absorb(256, 4, 64), TokenEnd::StopId);

        // The budget is named on its own last permitted token.
        let mut request = base_request();
        request.max_tokens = 2;
        let mut policy = StopPolicy::new(&request, Arc::clone(&tokenizer));
        assert_eq!(policy.absorb(65, 3, 64), TokenEnd::Continue);
        assert_eq!(policy.absorb(66, 4, 64), TokenEnd::Budget);

        // A full context is a named stop, not an error, and outranks nothing.
        let mut request = base_request();
        request.max_tokens = 8;
        let mut policy = StopPolicy::new(&request, Arc::clone(&tokenizer));
        assert_eq!(policy.absorb(65, 3, 4), TokenEnd::Continue);
        assert_eq!(policy.absorb(66, 4, 4), TokenEnd::ContextLimit);
    }

    #[test]
    fn a_stop_string_is_matched_on_the_decoded_text() {
        let tokenizer = fixture();
        let mut request = base_request();
        request.max_tokens = 32;
        request.stop_strings = vec!["STOP".to_owned()];
        let mut policy = StopPolicy::new(&request, Arc::clone(&tokenizer));
        let text = b"hi STOP tail";
        let mut ended = TokenEnd::Continue;
        let mut consumed = 0;
        for (index, byte) in text.iter().enumerate() {
            ended = policy.absorb(u32::from(*byte), 3 + index as u32, 64);
            consumed = index + 1;
            if ended != TokenEnd::Continue {
                break;
            }
        }
        assert_eq!(ended, TokenEnd::StopString);
        assert_eq!(
            consumed,
            b"hi STOP".len(),
            "the stop string must fire on the token that completes it"
        );
    }

    #[test]
    fn a_token_past_the_context_is_named_rather_than_stepped() {
        let tokenizer = fixture();
        let request = base_request();
        let mut policy = StopPolicy::new(&request, Arc::clone(&tokenizer));
        // Position equals the context: there is no row for the next step, so
        // the token just produced is the last one.
        assert_eq!(policy.absorb(65, 64, 64), TokenEnd::ContextLimit);
    }

    /// A request whose sink this test keeps the reader of, so a test can read
    /// what the engine wrote into it.
    fn request_with_sink() -> (GenerateRequest, tokio::sync::mpsc::Receiver<EngineToken>) {
        let (sink, receiver) = tokio::sync::mpsc::channel(4);
        let mut request = base_request();
        request.sink = sink;
        (request, receiver)
    }

    /// An engine handle over `inner`, for the tests that drive the queue and the
    /// readiness state without a checkpoint.
    fn handle(inner: &Arc<Inner>) -> LocalEngine {
        LocalEngine {
            inner: Arc::clone(inner),
            version: format!("inferno-local {}", env!("CARGO_PKG_VERSION")),
        }
    }

    /// **A dead rank worker is seen at once.** The worker owns the reply
    /// sender, so its death (or a panic, which unwinds and drops the sender)
    /// closes the channel; the receive answers `Disconnected` immediately rather
    /// than waiting out [`OP_TIMEOUT`], and the failure is a lost cluster named
    /// by rank.
    #[test]
    fn a_stopped_rank_worker_is_a_lost_cluster_at_once() {
        let (sender, receiver) = channel::<RankReply>();
        drop(sender);
        let started = Instant::now();
        let failure = await_reply(&receiver, 2).expect_err("a dead worker cannot answer");
        assert!(
            failure.lost,
            "a dead worker is a lost cluster: {}",
            failure.message
        );
        assert!(
            failure.message.contains("rank 2") && failure.message.contains("stopped"),
            "the failure must name the rank and the cause: {}",
            failure.message
        );
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "a closed channel must answer at once, not wait out {OP_TIMEOUT:?}"
        );
    }

    /// **The lost-cluster path, in one place.** A rank worker dying must fail
    /// the request holding the slot, fail every request queued behind it (a
    /// client must not wait out its own timeout for a slot that will never
    /// open), free the slot, turn `/healthz` red with the reason, and refuse
    /// every later submit.
    #[test]
    fn a_lost_cluster_fails_the_queue_frees_the_slot_and_turns_not_ready() {
        let inner = Arc::new(Inner::new(LocalConfig {
            model_path: PathBuf::from("/nonexistent"),
            context_tokens: 64,
            tokenizer: fixture(),
            warmup: None,
            cache: CacheConfig::default(),
            speculation: SpeculationConfig::default(),
        }));
        inner.set_phase(Phase::Ready);
        let engine = handle(&inner);

        // One request takes the slot and two wait behind it.
        let (running, mut running_receiver) = request_with_sink();
        let (queued_a, mut queued_a_receiver) = request_with_sink();
        let (queued_b, mut queued_b_receiver) = request_with_sink();
        engine.submit(1, running).expect("the engine is ready");
        engine.submit(2, queued_a).expect("the engine is ready");
        engine.submit(3, queued_b).expect("the engine is ready");
        let (taking, held, _cancel) = inner.next_request().expect("a request is queued");
        assert_eq!(taking, 1, "the queue is FIFO");

        // Rank 1's worker stops answering mid-request: its reply channel closes.
        // (The engine thread's own call path fails the request that held the
        // slot before poisoning — dropping `held` here is that half.)
        drop(held);
        let (rank_sender, rank_receiver) = channel::<RankReply>();
        drop(rank_sender);
        let lost = await_reply(&rank_receiver, 1).expect_err("the dead rank answers nothing");
        let reason = lost.message.clone();
        assert!(lost.lost, "{reason}");
        poison(&inner, lost.message);

        // The queued requests are each told, at once, with an error token that
        // is also final.
        for (req_id, receiver) in [(2, &mut queued_a_receiver), (3, &mut queued_b_receiver)] {
            let token = receiver
                .try_recv()
                .unwrap_or_else(|error| panic!("request {req_id} got no error token: {error}"));
            assert!(token.is_error(), "request {req_id}: {token:?}");
            assert!(token.is_final(), "request {req_id}: {token:?}");
            assert!(
                receiver.try_recv().is_err(),
                "request {req_id} must get one error token and then see the sink closed"
            );
        }
        // The request that held the slot was failed by its own call path; its
        // sink is closed with the failure too.
        assert!(
            running_receiver.try_recv().is_err(),
            "the running request's sink must be gone with the failure"
        );

        // `/healthz` is red with the failure as its reason, the slot and the
        // queue are empty, and no later request is accepted.
        assert!(!engine.ready());
        assert_eq!(engine.not_ready_reason().as_deref(), Some(reason.as_str()));
        assert!(
            reason.contains("rank") && reason.contains("stopped"),
            "{reason}"
        );
        let metrics: serde_json::Value =
            serde_json::from_str(&engine.metrics_json()).expect("metrics are JSON");
        assert_eq!(metrics["inferno_gpu_local_slot_busy"], 0);
        assert_eq!(metrics["inferno_gpu_local_queue_depth"], 0);
        assert_eq!(metrics["inferno_gpu_local_ready"], 0);
        let (late, _late_receiver) = request_with_sink();
        assert_eq!(
            engine.submit(4, late),
            Err(EngineError::NotInitialised),
            "a lost cluster accepts no request"
        );
    }

    /// An `OpenAnswer` for the refusal test: a prompt of `rows` rows prefilled
    /// in `chunks` forwards.
    fn open_answer(chunks: u32, rows: u32) -> OpenAnswer {
        OpenAnswer {
            position: 16,
            next_token: 279,
            logits: None,
            chunks,
            prefilled_rows: rows,
        }
    }

    #[test]
    fn sampled_spec_defaults_on_and_only_explicit_off_values_disable_it() {
        for value in [
            None,
            Some(""),
            Some(" "),
            Some("1"),
            Some("on"),
            Some("yes"),
        ] {
            assert!(
                sampled_spec_value(value),
                "{value:?} must enable sampled spec"
            );
        }
        for value in ["0", "off", "false", "no", " OFF "] {
            assert!(
                !sampled_spec_value(Some(value)),
                "{value:?} must disable sampled spec"
            );
        }
    }

    /// **The drafted loop's refusals**: a greedy request's rule is the argmax
    /// and a sampled one's is a distribution, the sampled round's support is a
    /// narrow list, and the prompt's rows must be the last forward's — the
    /// configuration's switch is the first answer and the sampled switch the
    /// second.
    #[test]
    fn a_request_is_speculated_only_when_it_is_greedy_and_prefilled_in_one_forward() {
        let one_forward = open_answer(1, 16);
        assert_eq!(
            speculation_refusal(Mode::greedy(), &one_forward, 16, true, false),
            None,
            "a greedy request over a one-forward prompt runs drafted rounds"
        );
        assert_eq!(
            speculation_refusal(Mode::greedy(), &one_forward, 16, false, false),
            Some("speculation is off"),
            "the default configuration runs the decode loop it always ran"
        );
        assert_eq!(
            speculation_refusal(Mode::temperature(0.8), &one_forward, 16, true, false),
            Some("a sampled request runs unassisted"),
            "without the sampled switch a sampled request runs the unassisted loop"
        );
        // With `INFERNO_SAMPLED_SPEC` on: a narrow sampled mode runs drafted
        // rounds, a wide one does not — its support is the whole vocabulary.
        let narrow = Mode::top_k(0.8, 20);
        assert_eq!(
            speculation_refusal(narrow, &one_forward, 16, true, true),
            None,
            "a narrow sampled mode runs drafted rounds with the sampled switch on"
        );
        assert_eq!(
            speculation_refusal(Mode::temperature(0.8), &one_forward, 16, true, true),
            Some("a wide sampled list runs unassisted"),
            "a temperature-only mode has the whole vocabulary as its support"
        );
        assert_eq!(
            speculation_refusal(Mode::top_p(0.8, 0.95), &one_forward, 16, true, true),
            Some("a wide sampled list runs unassisted"),
            "a nucleus cut is not a proven bound on the kept set"
        );
        assert_eq!(
            speculation_refusal(
                Mode::top_k(0.8, crate::sampling::SAMPLED_NARROW_MAX + 1),
                &one_forward,
                16,
                true,
                true
            ),
            Some("a wide sampled list runs unassisted"),
            "a top_k past the bound is wide"
        );
        assert_eq!(
            speculation_refusal(
                Mode::top_k(0.8, crate::sampling::SAMPLED_NARROW_MAX),
                &one_forward,
                16,
                true,
                true
            ),
            None,
            "top_k at the bound is still narrow"
        );
        // A prompt that took two forwards: only the last one's rows are in the
        // hidden state the seed and the draft KV fill read.
        assert_eq!(
            speculation_refusal(Mode::greedy(), &open_answer(2, 16), 16, true, false),
            Some("the prompt prefilled in more than one forward")
        );
        assert_eq!(
            speculation_refusal(narrow, &open_answer(2, 16), 16, true, true),
            Some("the prompt prefilled in more than one forward"),
            "a sampled request is refused by the same chunk rule"
        );
        // A single forward of a suffix (the prefix cache's pinned tail): the
        // forward holds the tail's rows, not the prompt's.
        assert_eq!(
            speculation_refusal(Mode::greedy(), &open_answer(1, 2_048), 50_000, true, false),
            Some("the prompt prefilled in more than one forward")
        );
    }

    /// **The speculation metrics**: every ratio is the sums', a fresh engine
    /// publishes zeros rather than a NaN, and a round's ids, drafts, accepted
    /// drafts, depth and refill are all counted.
    #[test]
    fn the_speculation_metrics_publish_the_rounds_sums_and_their_ratios() {
        let inner = Arc::new(Inner::new(LocalConfig {
            model_path: PathBuf::from("/nonexistent"),
            context_tokens: 64,
            tokenizer: fixture(),
            warmup: None,
            cache: CacheConfig::default(),
            speculation: SpeculationConfig::default(),
        }));
        let engine = handle(&inner);
        let metrics = |engine: &LocalEngine| -> serde_json::Value {
            serde_json::from_str(&engine.metrics_json()).expect("metrics are JSON")
        };
        let empty = metrics(&engine);
        assert_eq!(empty["inferno_gpu_local_spec_rounds"], 0);
        for key in [
            "inferno_gpu_local_spec_acceptance",
            "inferno_gpu_local_spec_tokens_per_round",
            "inferno_gpu_local_spec_depth",
            "inferno_gpu_local_spec_refill_ms",
        ] {
            assert_eq!(
                empty[key].as_f64(),
                Some(0.0),
                "{key} before any round must be zero and not a NaN: {empty}"
            );
        }
        // One round: three drafts proposed, two stood, the target's own id for
        // the third position emitted, one refill of 0.2 ms.
        inner.stats.speculation.record(&DraftedRound {
            kind: crate::engine::drafter::DrafterKind::Suffix,
            emitted: vec![11, 12, 13],
            drafts: vec![12, 13, 14],
            matched: 4,
            verify: Some(RoundOutcome {
                pending: 11,
                emitted: vec![11, 12, 13],
                drafted: 2,
                verified: vec![12, 13, 99],
                verify_ns: 1_000_000,
                refill_ns: 200_000,
                rejected: 1,
                all_finite: true,
            }),
            mtp: None,
            probe_ns: 0,
            step_ns: 0,
            all_finite: true,
            diag: Default::default(),
        });
        // A second round with no draft at all: the plain arm, one id.
        inner.stats.speculation.record(&DraftedRound {
            kind: crate::engine::drafter::DrafterKind::Plain,
            emitted: vec![42],
            drafts: Vec::new(),
            matched: 0,
            verify: None,
            mtp: None,
            probe_ns: 0,
            step_ns: 500_000,
            all_finite: true,
            diag: Default::default(),
        });
        let after = metrics(&engine);
        assert_eq!(after["inferno_gpu_local_spec_rounds"], 2);
        assert_eq!(
            after["inferno_gpu_local_spec_rounds_k3"], 1,
            "the three-draft round is the k3 bin"
        );
        assert_eq!(
            after["inferno_gpu_local_spec_rounds_k0"], 1,
            "the plain step is the k0 bin"
        );
        assert_eq!(after["inferno_gpu_local_spec_drafts"], 3);
        assert_eq!(after["inferno_gpu_local_spec_accepted"], 2);
        assert_eq!(after["inferno_gpu_local_spec_emitted"], 4);
        assert_eq!(after["inferno_gpu_local_spec_refills"], 1);
        assert_eq!(after["inferno_gpu_local_spec_refill_ns"], 200_000);
        assert_eq!(after["inferno_gpu_local_spec_verify_ns"], 1_500_000);
        assert_eq!(
            after["inferno_gpu_local_spec_acceptance"]
                .as_f64()
                .expect("a ratio"),
            2.0 / 3.0
        );
        assert_eq!(
            after["inferno_gpu_local_spec_tokens_per_round"]
                .as_f64()
                .expect("a ratio"),
            2.0,
            "four ids over two rounds"
        );
        assert_eq!(
            after["inferno_gpu_local_spec_depth"]
                .as_f64()
                .expect("a ratio"),
            1.5,
            "three drafts over two rounds"
        );
        assert_eq!(
            after["inferno_gpu_local_spec_refill_ms"]
                .as_f64()
                .expect("a ratio"),
            0.2,
            "one refill of 200 us"
        );
    }

    /// **Acceptance by draft position**: a position is tested only by a round
    /// that reached it (every earlier draft stood), and accepted only when the
    /// target agreed with that position itself.
    #[test]
    fn the_speculation_metrics_count_reach_and_agreement_by_position() {
        let inner = Arc::new(Inner::new(LocalConfig {
            model_path: PathBuf::from("/nonexistent"),
            context_tokens: 64,
            tokenizer: fixture(),
            warmup: None,
            cache: CacheConfig::default(),
            speculation: SpeculationConfig::default(),
        }));
        let engine = handle(&inner);
        let round = |drafts: Vec<u32>, drafted: u32| DraftedRound {
            kind: crate::engine::drafter::DrafterKind::Mtp,
            emitted: vec![1; drafted as usize + 1],
            drafts,
            matched: 0,
            verify: Some(RoundOutcome {
                pending: 0,
                emitted: vec![1; drafted as usize + 1],
                drafted,
                verified: Vec::new(),
                verify_ns: 0,
                refill_ns: 0,
                rejected: 0,
                all_finite: true,
            }),
            mtp: None,
            probe_ns: 0,
            step_ns: 0,
            all_finite: true,
            diag: Default::default(),
        };
        // Three drafts, two stood: positions 1 and 2 agreed, position 3 was
        // reached and missed.
        inner.stats.speculation.record(&round(vec![12, 13, 14], 2));
        // Four drafts, none stood: position 1 missed; positions 2..4 were not
        // reached and are not evidence against themselves.
        inner.stats.speculation.record(&round(vec![5, 6, 7, 8], 0));
        // Eight drafts, all stood: every position is tested and accepted.
        inner.stats.speculation.record(&round((1..=8).collect(), 8));
        let after: serde_json::Value =
            serde_json::from_str(&engine.metrics_json()).expect("metrics are JSON");
        let tested = |position: usize| -> u64 {
            after[format!("inferno_gpu_local_spec_pos{position}_tested")]
                .as_u64()
                .expect("a tested count")
        };
        let accepted = |position: usize| -> u64 {
            after[format!("inferno_gpu_local_spec_pos{position}_accepted")]
                .as_u64()
                .expect("an accepted count")
        };
        let expected = [
            (3, 2),
            (2, 2),
            (2, 1),
            (1, 1),
            (1, 1),
            (1, 1),
            (1, 1),
            (1, 1),
        ];
        for (position, (wanted_tested, wanted_accepted)) in expected.into_iter().enumerate() {
            let position = position + 1;
            assert_eq!(
                tested(position),
                wanted_tested,
                "position {position} tested"
            );
            assert_eq!(
                accepted(position),
                wanted_accepted,
                "position {position} accepted"
            );
        }
        assert_eq!(after["inferno_gpu_local_spec_rounds"], 3);
        assert_eq!(after["inferno_gpu_local_spec_rounds_k3"], 1);
        assert_eq!(after["inferno_gpu_local_spec_rounds_k4"], 1);
        assert_eq!(after["inferno_gpu_local_spec_rounds_k8"], 1);
        assert_eq!(after["inferno_gpu_local_spec_drafts"], 15);
        assert_eq!(after["inferno_gpu_local_spec_accepted"], 10);
    }

    #[test]
    fn the_version_names_the_local_engine() {
        // `submit` on an unstarted handle is never reachable: `start` is the
        // only constructor and it refuses without the guard. The version string
        // is the one an operator sees on `/healthz`, so it is pinned.
        let inner = Arc::new(Inner::new(LocalConfig {
            model_path: PathBuf::from("/nonexistent"),
            context_tokens: 64,
            tokenizer: fixture(),
            warmup: None,
            cache: CacheConfig::default(),
            speculation: SpeculationConfig::default(),
        }));
        let engine = LocalEngine {
            inner,
            version: format!("inferno-local {}", env!("CARGO_PKG_VERSION")),
        };
        assert!(engine.version().starts_with("inferno-local "));
        assert!(!engine.ready(), "an unloaded engine is not ready");
        assert_eq!(
            engine.not_ready_reason().as_deref(),
            Some("the checkpoint is loading")
        );
    }
}
