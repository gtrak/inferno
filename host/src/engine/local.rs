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
//! **Seams left for the next lanes.** The driver's decode loop calls exactly
//! one collective step ([`step_on_ranks`]) and its open path calls exactly one
//! collective open ([`open_on_ranks`]):
//!
//! * **MTP**: a speculative round replaces the `step` call with a `Verify`
//!   command (a `k + 1`-row forward through `Sequence::verify`) and
//!   [`crate::engine::mtp::run_round`] over the tail's rows, behind
//!   `INFERNO_MTP_K` (default 0). `RankCommand` is an enum and the inner loop
//!   of [`serve_sequence`] is where a `Verify` arm goes.
//! * **Prefix cache**: a future `PrefixCache` in Rust over
//!   `Sequence::{snapshot, restore}` replaces `open_on_ranks`'s "prefill the
//!   whole prompt" with "restore the cached prefix and prefill the suffix"; the
//!   per-request sequence is opened and closed in [`serve_sequence`] and
//!   nothing else in this module assumes where the prompt begins.
//!
//! Neither is built here.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::engine::loaded::{OpenReport, Sequence, StepReport};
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
        let document = serde_json::json!({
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
        });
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
        }
    }
}

/// Everything the engine handle and the engine thread share.
struct Inner {
    config: LocalConfig,
    state: Mutex<State>,
    wake: Condvar,
    stats: Stats,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Inner {
    fn new(config: LocalConfig) -> Self {
        Self {
            config,
            state: Mutex::new(State {
                phase: Phase::Loading,
                queue: VecDeque::new(),
                running: None,
                stop: false,
            }),
            wake: Condvar::new(),
            stats: Stats::new(),
            thread: Mutex::new(None),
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
            serve_request(&cluster, &inner, request, &cancel)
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
    })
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
    /// Append `token` at the sequence's position and produce its row.
    Step { token: u32, gather: bool },
    /// Close the open sequence; the rank is ready for the next request.
    Close,
    /// Stop the worker.
    Shutdown,
}

/// One rank's answer to one command. Every command gets exactly one.
#[derive(Debug)]
enum RankReply {
    /// The prompt's prefill finished. Only the tail rank's `next_token` is the
    /// model's argmax; a peer's is 0, and only the tail sends `logits`.
    Opened {
        rank: u32,
        position: u32,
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

/// One rank's worker thread: open a sequence on `Open`, step it on `Step`,
/// close it on `Close`, stop on `Shutdown`.
fn rank_main(
    model: RankModel,
    rank: u32,
    tail: bool,
    commands: Receiver<RankCommand>,
    replies: Sender<RankReply>,
) {
    let RankModel(model) = model;
    // SAFETY: `RankModel`'s invariant — one thread, one model, alive until
    // `RankCluster::drop` has joined this worker.
    let model: &mut LoadedModel = unsafe { &mut *model };
    loop {
        match commands.recv() {
            Ok(RankCommand::Open { prompt, gather }) => {
                if !serve_sequence(model, rank, tail, &prompt, gather, &commands, &replies) {
                    return;
                }
            }
            Ok(RankCommand::Shutdown) | Err(_) => return,
            // Out of protocol: a `Step` or `Close` with no request open. One
            // reply per command keeps the driver's channel in step.
            Ok(other) => {
                let message = format!("out of protocol with no open sequence: {other:?}");
                let _ = replies.send(RankReply::Failed { rank, message });
            }
        }
    }
}

/// Serves one request's sequence on one rank, from `Open` to `Close`.
///
/// Returns `false` when the worker should stop (shutdown, or the driver's
/// channel closed), `true` when the sequence is closed and the rank is ready
/// for the next request. Every command receives exactly one reply, including
/// the ones this rank refused.
fn serve_sequence(
    model: &mut LoadedModel,
    rank: u32,
    tail: bool,
    prompt: &[u32],
    gather: bool,
    commands: &Receiver<RankCommand>,
    replies: &Sender<RankReply>,
) -> bool {
    let mut sequence = match model.sequence(prompt) {
        Ok(sequence) => Some(sequence),
        Err(error) => {
            let message = format!("the prompt prefill was refused: {error}");
            if replies.send(RankReply::Failed { rank, message }).is_err() {
                return false;
            }
            None
        }
    };
    // The full logits row, when the request samples: sized from the prompt's
    // own row, which is the model's vocabulary, so no second source for it.
    let mut row: Vec<f32> = if gather {
        vec![
            0.0;
            sequence
                .as_ref()
                .map_or(0, |open| open.prompt_logits().len())
        ]
    } else {
        Vec::new()
    };
    if let Some(open) = sequence.as_ref() {
        let reply = opened_reply(rank, tail, gather, open);
        if replies.send(reply).is_err() {
            return false;
        }
    }
    loop {
        match commands.recv() {
            Ok(RankCommand::Step {
                token,
                gather: step_gather,
            }) => {
                let reply = match sequence.as_mut() {
                    None => RankReply::Failed {
                        rank,
                        message: "a step arrived with no sequence open".to_owned(),
                    },
                    Some(open) => {
                        if step_gather && row.len() < open.prompt_logits().len() {
                            row.resize(open.prompt_logits().len(), 0.0);
                        }
                        match step_once(rank, tail, open, token, step_gather, &mut row) {
                            Ok(reply) => reply,
                            Err(message) => RankReply::Failed { rank, message },
                        }
                    }
                };
                if replies.send(reply).is_err() {
                    return false;
                }
            }
            Ok(RankCommand::Close) => {
                if let Some(open) = sequence.take() {
                    open.close();
                }
                let _ = replies.send(RankReply::Closed);
                return true;
            }
            Ok(RankCommand::Shutdown) | Err(_) => {
                if let Some(open) = sequence.take() {
                    open.close();
                }
                return false;
            }
            Ok(RankCommand::Open { .. }) => {
                let message = "out of protocol: a sequence is already open".to_owned();
                if replies.send(RankReply::Failed { rank, message }).is_err() {
                    return false;
                }
            }
        }
    }
}

/// The reply an open makes.
fn opened_reply(rank: u32, tail: bool, gather: bool, open: &Sequence<'_>) -> RankReply {
    let report: OpenReport = open.open_report();
    RankReply::Opened {
        rank,
        position: report.position,
        next_token: report.next_token,
        all_finite: report.all_finite == 1,
        logits: (tail && gather).then(|| open.prompt_logits().to_vec()),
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
    // From here the four ranks are inside a sequence and are closed whatever
    // happens, so the slot is free for the next request.
    let outcome = run_open_sequence(
        cluster,
        inner,
        &request,
        cancel,
        &sink,
        &mut sampler,
        prompt,
    );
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

/// The body of one request's generation, between the open and the close.
fn run_open_sequence(
    cluster: &RankCluster,
    inner: &Inner,
    request: &GenerateRequest,
    cancel: &AtomicBool,
    sink: &TokenSink,
    sampler: &mut Sampler,
    prompt: Arc<[u32]>,
) -> Result<ServeOutcome, ServeFailure> {
    let mode = mode_of(request);
    let gather = !mode.is_greedy();
    let opened = match open_on_ranks(cluster, prompt, gather) {
        Ok(opened) => opened,
        Err(failure) => {
            let _ = emit_error(sink, &failure.message);
            return Err(failure);
        }
    };
    let mut position = opened.position;
    let mut token = match next_token(mode, sampler, opened.next_token, opened.logits.as_deref()) {
        Ok(token) => token,
        Err(refusal) => {
            let failure = ServeFailure::request(format!("the sampler refused a row: {refusal}"));
            let _ = emit_error(sink, &failure.message);
            return Err(failure);
        }
    };
    let mut policy = StopPolicy::new(request, Arc::clone(&inner.config.tokenizer));
    let mut first = true;
    loop {
        let end = policy.absorb(token, position, inner.config.context_tokens);
        let last = end != TokenEnd::Continue;
        let mut flags = 0_u32;
        if first {
            flags |= TOKEN_FLAG_FIRST;
        }
        if last {
            flags |= TOKEN_FLAG_FINAL;
        }
        inner.stats.tokens_generated.fetch_add(1, Ordering::Relaxed);
        if sink
            .blocking_send(EngineToken { id: token, flags })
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
        let answer = match step_on_ranks(cluster, token, gather) {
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
        token = match next_token(mode, sampler, answer.next_token, answer.logits.as_deref()) {
            Ok(token) => token,
            Err(refusal) => {
                let failure =
                    ServeFailure::request(format!("the sampler refused a row: {refusal}"));
                let _ = emit_error(sink, &failure.message);
                return Err(failure);
            }
        };
    }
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
}

/// Pushes an error token so the transport fails the request by name.
fn emit_error(sink: &TokenSink, message: &str) -> Result<(), ()> {
    tracing::error!(%message, "the request failed in the engine");
    sink.blocking_send(EngineToken {
        id: ERROR_CODE,
        flags: TOKEN_FLAG_ERROR | TOKEN_FLAG_FINAL,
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
    cluster.broadcast(RankCommand::Open { prompt, gather });
    let tail = cluster.tail();
    let mut answer: Option<OpenAnswer> = None;
    let mut refused: Option<String> = None;
    for rank in 0..cluster.parties() {
        match receive_reply(cluster, rank)? {
            RankReply::Opened {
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
                    refused.get_or_insert(format!("rank {rank}'s prefill was not finite"));
                }
                if rank == tail {
                    answer = Some(OpenAnswer {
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
            stop_token_ids: Vec::new(),
            stop_strings: Vec::new(),
            stream: false,
            priority: 0,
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
