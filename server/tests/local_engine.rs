//! [`LocalEngine`] on the real checkpoint (SRV-1): the greedy chain, the slot,
//! cancellation, the stop surface and the sampler.
//!
//! **What it asserts, on prompt A (the published trace's first sixteen ids):**
//!
//! 1. the greedy run's ids are the recorded chain `279, 2614, 10895, 11, 321,
//!    3019, 25522, 1518` — the same chain `host/tests/real_ep.rs` records for
//!    the replica plan, and the layer split's head is bit-identical to the
//!    replica's (`host/tests/real_layer_split.rs` asserts the window bytes);
//! 2. the flags: `TOKEN_FLAG_FIRST` on the first token, `TOKEN_FLAG_FINAL` on
//!    the last, never `TOKEN_FLAG_ERROR`;
//! 3. a second request after the first gets the same ids — the slot was freed
//!    and the sequence reopened;
//! 4. a stop string ends the run on the token that completes it;
//! 5. a cancel mid-stream ends the stream with no final token, and the request
//!    after it still yields the recorded chain: cancelling freed the slot;
//! 6. a sampled run replays for the same seed and differs for another one;
//! 7. the engine's own counters move (tokens, completed, cancelled).
//!
//! **Cost and guard.** Four ranks are loaded from the 132 GB checkpoint
//! (layer split 14/12/10/12) at a 4,096-token context, which copies 52 GB into
//! four cards. Behind `INFERNO_SHARD_LOAD=1` and `INFERNO_MODEL_DIR`, like the
//! other real-checkpoint tests, and it must run alone under `tools/gpu-lock.sh`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use inferno_server::engine::{
    Engine, EngineToken, GenerateRequest, LocalConfig, LocalEngine, TOKEN_CHANNEL_DEPTH, Warmup,
};
use inferno_server::tokenizer::Tokenizer;
use tokio::sync::mpsc::error::TryRecvError;
use tokio::sync::mpsc::{Receiver, channel};

/// Context the plan is made for: the same 4,096 the real decode tests use.
const CONTEXT_TOKENS: u32 = 4_096;

/// The context the server advertises, and the plan the long-context test makes:
/// the checkpoint's own 262,144 tokens.
const LONG_CONTEXT_TOKENS: u32 = 262_144;

/// Prompt A: the published trace's first sixteen ids.
const PROMPT_A: [u32; 16] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
];

/// Prompt A's recorded greedy continuation (eight ids, `host/tests/real_ep.rs`).
const EXPECTED: [u32; 8] = [279, 2614, 10895, 11, 321, 3019, 25522, 1518];

fn shard_load_enabled() -> bool {
    std::env::var("INFERNO_SHARD_LOAD").is_ok_and(|value| value == "1")
}

fn checkpoint() -> Option<PathBuf> {
    match std::env::var("INFERNO_MODEL_DIR") {
        Ok(directory) => Some(PathBuf::from(directory)),
        Err(_) => {
            eprintln!("SKIP: set INFERNO_MODEL_DIR to the checkpoint");
            None
        }
    }
}

/// One request's knobs, with the greedy defaults.
struct RequestSpec {
    prompt: Vec<u32>,
    max_tokens: u32,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
    seed: u64,
    stop_token_ids: Vec<u32>,
    stop_strings: Vec<String>,
}

impl RequestSpec {
    fn greedy(prompt: &[u32], max_tokens: u32, stop_token_ids: Vec<u32>) -> Self {
        Self {
            prompt: prompt.to_vec(),
            max_tokens,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 0,
            stop_token_ids,
            stop_strings: Vec::new(),
        }
    }

    fn into_request(self) -> (GenerateRequest, Receiver<EngineToken>) {
        let (sink, receiver) = channel(TOKEN_CHANNEL_DEPTH);
        (
            GenerateRequest {
                prompt_tokens: self.prompt,
                max_tokens: self.max_tokens,
                temperature: self.temperature,
                top_p: self.top_p,
                top_k: self.top_k,
                min_p: self.min_p,
                seed: self.seed,
                seed_given: false,
                stop_token_ids: self.stop_token_ids,
                stop_strings: self.stop_strings,
                stream: false,
                priority: 0,
                session_id: None,
                cache_key: None,
                sink,
            },
            receiver,
        )
    }
}

/// Drains a request's tokens until a final/error token arrives or the channel
/// closes, with a wall-clock bound so a stuck engine fails the test instead of
/// hanging it.
fn drain(receiver: &mut Receiver<EngineToken>, bound: Duration) -> Vec<EngineToken> {
    let deadline = Instant::now() + bound;
    let mut tokens: Vec<EngineToken> = Vec::new();
    loop {
        match receiver.try_recv() {
            Ok(token) => {
                let last = token.is_final() || token.is_error();
                tokens.push(token);
                if last {
                    return tokens;
                }
            }
            Err(TryRecvError::Empty) => {
                assert!(
                    Instant::now() < deadline,
                    "the engine emitted no end within {bound:?}; {} tokens so far: {:?}",
                    tokens.len(),
                    tokens.iter().map(|token| token.id).collect::<Vec<_>>()
                );
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(TryRecvError::Disconnected) => return tokens,
        }
    }
}

/// Submits one request and drains it to its end.
fn run(
    engine: &Arc<LocalEngine>,
    req_id: u64,
    spec: RequestSpec,
    bound: Duration,
) -> Vec<EngineToken> {
    let (request, mut receiver) = spec.into_request();
    engine
        .submit(req_id, request)
        .expect("the engine accepts the request");
    drain(&mut receiver, bound)
}

/// The ids of a finished run, checking no token is an error.
fn ids_of(tokens: &[EngineToken]) -> Vec<u32> {
    assert!(
        tokens.iter().all(|token| !token.is_error()),
        "an error token arrived: {tokens:?}"
    );
    tokens.iter().map(|token| token.id).collect()
}

#[test]
fn the_local_engine_serves_the_recorded_greedy_chain_frees_its_slot_and_samples_repeatably() {
    if !shard_load_enabled() {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1 to copy the ~52 GB the four ranks read");
        return;
    }
    // The engine logs a refused request through `tracing`; without a subscriber
    // the failure's message would be dropped and the test would see only the
    // error token's code.
    let _subscriber = tracing_subscriber::fmt()
        .with_env_filter("inferno_host=info")
        .with_writer(std::io::stderr)
        .try_init();
    let Some(directory) = checkpoint() else {
        return;
    };
    let tokenizer = Arc::new(
        Tokenizer::from_model_directory(&directory).expect("the checkpoint's tokenizer loads"),
    );
    let eos = tokenizer.eos_token_id();
    let engine = LocalEngine::start(LocalConfig {
        model_path: directory.clone(),
        context_tokens: CONTEXT_TOKENS,
        tokenizer: Arc::clone(&tokenizer),
        // The warm-up is on, as the server ships it: this test is also the
        // real-checkpoint proof that the pass runs and that the first request
        // after it still gets the recorded chain.
        warmup: Some(Warmup {
            prompt_tokens: PROMPT_A.to_vec(),
            decode_steps: 4,
        }),
        // The prefix cache is off in these tests: the chains they pin are the
        // pre-cache prompt path's, byte for byte.
        cache: inferno_server::cache::CacheConfig::default(),
        speculation: inferno_server::engine::drafter::SpeculationConfig::default(),
    })
    .expect("the local engine starts");

    // `/healthz` is 503 until the load and the four rank workers are up.
    assert!(
        !engine.ready(),
        "the engine must not report ready before it has loaded"
    );
    assert!(
        engine.not_ready_reason().is_some(),
        "a loading engine names its reason"
    );
    let started = Instant::now();
    while !engine.ready() {
        assert!(
            started.elapsed() < Duration::from_secs(600),
            "the engine did not load within 600 s: {:?}",
            engine.not_ready_reason()
        );
        std::thread::sleep(Duration::from_millis(200));
    }
    eprintln!(
        "local engine ready after {:.1} s",
        started.elapsed().as_secs_f64()
    );
    assert_eq!(engine.not_ready_reason(), None);

    // 1 and 2: the recorded greedy chain and its flags.
    let stop_ids: Vec<u32> = eos.into_iter().collect();
    let tokens = run(
        &engine,
        1,
        RequestSpec::greedy(&PROMPT_A, EXPECTED.len() as u32, stop_ids.clone()),
        Duration::from_secs(600),
    );
    assert_eq!(
        ids_of(&tokens),
        EXPECTED,
        "the greedy chain is not the recorded one"
    );
    assert!(
        tokens[0].is_first(),
        "the first token must carry TOKEN_FLAG_FIRST"
    );
    assert!(
        tokens
            .last()
            .is_some_and(inferno_server::engine::EngineToken::is_final),
        "the last token must carry TOKEN_FLAG_FINAL"
    );
    assert!(
        tokens[1..].iter().all(|token| !token.is_first()),
        "only the first token carries TOKEN_FLAG_FIRST"
    );
    eprintln!("greedy chain: {:?}", ids_of(&tokens));

    // 3: the slot was freed — a second request gets the same chain.
    let second = run(
        &engine,
        2,
        RequestSpec::greedy(&PROMPT_A, EXPECTED.len() as u32, stop_ids.clone()),
        Duration::from_secs(600),
    );
    assert_eq!(
        ids_of(&second),
        EXPECTED,
        "the request after the first did not reproduce the greedy chain"
    );

    // 4: a stop string ends the run on the token that completes it.
    let stop = tokenizer.decode(&EXPECTED[..3]);
    let completes_at = (1..=EXPECTED.len())
        .find(|count| tokenizer.decode(&EXPECTED[..*count]).contains(&stop))
        .expect("the stop string is a prefix of the decoded chain");
    assert!(
        completes_at >= 2,
        "the stop string completed on the first token, which tests nothing: {stop:?}"
    );
    let mut spec = RequestSpec::greedy(&PROMPT_A, EXPECTED.len() as u32, stop_ids.clone());
    spec.stop_strings = vec![stop.clone()];
    let stopped = run(&engine, 3, spec, Duration::from_secs(600));
    assert_eq!(
        ids_of(&stopped),
        EXPECTED[..completes_at],
        "the stop string did not end the run on the token that completes it"
    );
    assert!(
        stopped
            .last()
            .is_some_and(inferno_server::engine::EngineToken::is_final),
        "the token that completes a stop string is the run's last"
    );
    eprintln!(
        "stop string {stop:?} ended the run after {} token(s)",
        stopped.len()
    );

    // 5: a cancel mid-stream frees the slot for the next request.
    let long = RequestSpec::greedy(&PROMPT_A, 32, stop_ids.clone());
    let (request, mut receiver) = long.into_request();
    engine
        .submit(4, request)
        .expect("the engine accepts the request");
    let first = loop {
        match receiver.try_recv() {
            Ok(token) => break token,
            Err(TryRecvError::Empty) => std::thread::sleep(Duration::from_millis(5)),
            Err(TryRecvError::Disconnected) => panic!("the stream closed before a first token"),
        }
    };
    assert!(first.is_first(), "the first token is the FIRST token");
    engine.cancel(4).expect("the running request is known");
    let rest = drain(&mut receiver, Duration::from_secs(120));
    assert!(
        rest.iter()
            .all(|token| !token.is_final() && !token.is_error()),
        "a cancelled run must not emit a final or error token: {rest:?}"
    );
    assert!(
        rest.len() < 31,
        "the cancelled run was not cut short: {} token(s) after the first",
        rest.len()
    );
    let after_cancel = run(
        &engine,
        5,
        RequestSpec::greedy(&PROMPT_A, EXPECTED.len() as u32, stop_ids.clone()),
        Duration::from_secs(600),
    );
    assert_eq!(
        ids_of(&after_cancel),
        EXPECTED,
        "the request after a cancel did not reproduce the greedy chain: the slot was not freed"
    );
    assert_eq!(
        engine.cancel(4),
        Err(inferno_server::engine::EngineError::UnknownRequest(4)),
        "a cancelled request is no longer known to the engine"
    );

    // 6: a sampled run replays for the same seed and differs for another one.
    let sampled = |seed: u64| RequestSpec {
        prompt: PROMPT_A.to_vec(),
        max_tokens: 8,
        temperature: 4.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        seed,
        stop_token_ids: stop_ids.clone(),
        stop_strings: Vec::new(),
    };
    let first_draw = ids_of(&run(&engine, 6, sampled(7), Duration::from_secs(600)));
    let replay = ids_of(&run(&engine, 7, sampled(7), Duration::from_secs(600)));
    let other = ids_of(&run(&engine, 8, sampled(8), Duration::from_secs(600)));
    assert_eq!(first_draw, replay, "the same seed must replay the same ids");
    assert_ne!(
        first_draw, other,
        "seeds 7 and 8 produced the same ids: {first_draw:?}"
    );
    eprintln!("sampled seed 7: {first_draw:?}; seed 8: {other:?}");

    // 7: the engine's own counters moved.
    let stats: serde_json::Value =
        serde_json::from_str(&engine.metrics_json()).expect("the metrics document is JSON");
    assert!(
        stats["inferno_gpu_local_tokens_generated"]
            .as_u64()
            .is_some_and(|count| count >= 20),
        "the token counter did not move: {stats}"
    );
    assert_eq!(
        stats["inferno_gpu_local_requests_cancelled"].as_u64(),
        Some(1),
        "one request was cancelled: {stats}"
    );
    assert!(
        stats["inferno_gpu_local_decode_steps"]
            .as_u64()
            .is_some_and(|steps| steps > 0),
        "the decode counter did not move: {stats}"
    );
    assert_eq!(stats["inferno_gpu_local_ready"].as_u64(), Some(1));
    // The slot is freed after the last token is emitted, not with it: the
    // engine closes the four ranks' sequences first. Poll rather than race it.
    let freed = Instant::now();
    loop {
        let stats: serde_json::Value =
            serde_json::from_str(&engine.metrics_json()).expect("the metrics document is JSON");
        if stats["inferno_gpu_local_slot_busy"].as_u64() == Some(0)
            && stats["inferno_gpu_local_queue_depth"].as_u64() == Some(0)
        {
            break;
        }
        assert!(
            freed.elapsed() < Duration::from_secs(60),
            "the slot was not freed after the last request: {stats}"
        );
        std::thread::sleep(Duration::from_millis(20));
    }

    engine.shutdown();
    assert!(!engine.ready(), "a shut-down engine is not ready");
    assert_eq!(
        engine.not_ready_reason().as_deref(),
        Some("the engine is shut down")
    );
}

/// Bytes as GiB, for the plan's memory lines.
fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

/// **The 262,144-token plan**: the context the server advertises, on the real
/// checkpoint, with a short generation.
///
/// `#[ignore]`d on purpose. It needs the four cards to itself and a second
/// load, and `cargo test` runs this file's tests in parallel, so it must not run
/// beside the 4,096-token test above. Run it alone, under the box lock:
///
/// ```text
/// tools/gpu-lock.sh env INFERNO_SHARD_LOAD=1 \
///     INFERNO_MODEL_DIR=$HOME/models/qwen38-flash-next-nvfp4 \
///     cargo test --release -p inferno-server --test local_engine \
///     -- --ignored --exact \
///     the_262144_token_plan_loads_and_generates_the_recorded_chain --nocapture
/// ```
///
/// **What it records.** One plan pass over the four cards prints each rank's KV,
/// recurrent state, arena, resident bytes and hot/cold slab split at 262,144 —
/// the memory the advertised context costs — before the engine loads. Then the
/// engine reaches ready at that plan and greedy prompt A must give the recorded
/// chain: the plan sizes state and KV, it changes no arithmetic, so the ids are
/// the same ones 4,096 gives.
#[test]
#[ignore = "needs the four cards to itself: run with --ignored --exact <name>"]
fn the_262144_token_plan_loads_and_generates_the_recorded_chain() {
    use inferno_host::load::{DenseMode, DeviceSession, Session};

    if !shard_load_enabled() {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1 to copy the ~52 GB the four ranks read");
        return;
    }
    let _subscriber = tracing_subscriber::fmt()
        .with_env_filter("inferno_host=info")
        .with_writer(std::io::stderr)
        .try_init();
    let Some(directory) = checkpoint() else {
        return;
    };

    // The plan's own numbers, from one plan pass over the same four cards the
    // engine is about to load on. Nothing is copied: `plan` only sizes.
    {
        let mut session =
            Session::open(&directory, LONG_CONTEXT_TOKENS).expect("the 262,144 plan opens");
        let devices: Vec<DeviceSession> = (0..session.rank_count())
            .map(DeviceSession::open)
            .collect::<Result<_, _>>()
            .expect("the four cards open");
        let measured: Vec<u64> = devices
            .iter()
            .map(DeviceSession::free_vram)
            .collect::<Result<_, _>>()
            .expect("free VRAM is measurable");
        session
            .plan(&measured, DenseMode::LayerSplit)
            .expect("the 262,144-token plan fits the four cards");
        for rank in 0..session.rank_count() {
            let record = session.rank_plan(rank).expect("a rank writes its plan");
            eprintln!(
                "plan at {LONG_CONTEXT_TOKENS}: rank {rank}: kv {:.3} GiB, state {:.3} GiB, \
                 arena {:.3} GiB, resident {:.3} GiB, fixed {:.3} GiB, hot {} slabs, cold {} of \
                 {} slabs, free at plan {:.3} GiB, headroom {:.3} GiB",
                gib(record.kv_bytes),
                gib(record.state_bytes),
                gib(record.arena_bytes),
                gib(record.resident_bytes),
                gib(record.fixed_bytes),
                record.hot_slabs,
                record.cold_slabs,
                record.slab_count,
                gib(measured[rank as usize]),
                gib(record.headroom_bytes),
            );
        }
    }

    let tokenizer = Arc::new(
        Tokenizer::from_model_directory(&directory).expect("the checkpoint's tokenizer loads"),
    );
    let stop_ids: Vec<u32> = tokenizer.eos_token_id().into_iter().collect();
    let engine = LocalEngine::start(LocalConfig {
        model_path: directory.clone(),
        context_tokens: LONG_CONTEXT_TOKENS,
        tokenizer: Arc::clone(&tokenizer),
        warmup: Some(Warmup {
            prompt_tokens: PROMPT_A.to_vec(),
            decode_steps: 4,
        }),
        // The prefix cache is off in these tests: the chains they pin are the
        // pre-cache prompt path's, byte for byte.
        cache: inferno_server::cache::CacheConfig::default(),
        speculation: inferno_server::engine::drafter::SpeculationConfig::default(),
    })
    .expect("the local engine starts at the 262,144-token plan");
    assert!(
        !engine.ready(),
        "the engine must not report ready before it has loaded"
    );
    let started = Instant::now();
    while !engine.ready() {
        assert!(
            started.elapsed() < Duration::from_secs(1200),
            "the 262,144-token plan did not load within 1200 s: {:?}",
            engine.not_ready_reason()
        );
        std::thread::sleep(Duration::from_millis(500));
    }
    eprintln!(
        "local engine ready at the {LONG_CONTEXT_TOKENS}-token plan after {:.1} s",
        started.elapsed().as_secs_f64()
    );
    let stats: serde_json::Value =
        serde_json::from_str(&engine.metrics_json()).expect("the metrics document is JSON");
    eprintln!(
        "warm-up at {LONG_CONTEXT_TOKENS}: {} ms",
        stats["inferno_gpu_local_warmup_ms"]
    );

    let tokens = run(
        &engine,
        1,
        RequestSpec::greedy(&PROMPT_A, EXPECTED.len() as u32, stop_ids),
        Duration::from_secs(1200),
    );
    assert_eq!(
        ids_of(&tokens),
        EXPECTED,
        "the 262,144-token plan changed the greedy chain"
    );
    eprintln!(
        "greedy chain at {LONG_CONTEXT_TOKENS}: {:?}",
        ids_of(&tokens)
    );

    engine.shutdown();
}
