//! **The prefix cache through the engine** (SRV-5): the hit path `local.rs`
//! wires, on the real checkpoint, four ranks.
//!
//! `host/tests/prefix_cache_identity.rs` holds the identity contract on the
//! cache's own API — the ids and the `state_digest` of a parked-and-reopened
//! prompt against the cold run's. This gate is the other half: the **engine**'s
//! path through it, where the prompt reaches the four rank workers as commands
//! and the answer reaches the client as tokens:
//!
//! 1. a request for a 4,096-token prompt with a `session_id` is admitted, runs
//!    cold (`cached_tokens = 0`), banks its blocks and pins the session;
//! 2. **the same prompt again** — same `session_id`, or a different one, or
//!    none at all — is a **hit**: `cached_tokens` is the restore point (2,048)
//!    and the greedy ids are the cold run's, id for id;
//! 3. a third request with the same prompt still hits, so the import did not
//!    consume the parked block;
//! 4. a session whose blocks cannot fit `cache_host_bytes` is **refused before
//!    a permit is taken**, with the budget in the message;
//! 5. the engine's cache counters move (hits, cached tokens, parked bytes).
//!
//! The ladder is spaced at the block size here (2,048) so that the 2,048-token
//! boundary has a rung at it; the plan holds eight checkpoint sets, which is
//! the core's ceiling (`INFERNO_CHECKPOINTS=8`).
//!
//! **Cost and guard.** Four ranks from the 132 GB checkpoint at a 4,096-token
//! context (52 GB copied into four cards): behind `INFERNO_SHARD_LOAD=1` and
//! `INFERNO_MODEL_DIR`, run alone under `tools/gpu-lock.sh`:
//!
//! ```text
//! INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 \
//!   INFERNO_CHECKPOINTS=8 cargo test --release -p inferno-server --test prefix_cache_engine -- --nocapture
//! ```

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use inferno_server::cache::CacheConfig;
use inferno_server::engine::{
    Engine, EngineToken, GenerateRequest, LocalConfig, LocalEngine, TOKEN_CHANNEL_DEPTH, Warmup,
};
use inferno_server::tokenizer::Tokenizer;
use tokio::sync::mpsc::channel;
use tokio::sync::mpsc::error::TryRecvError;

/// The plan's context: 4,096 tokens, the same the decode tests use.
const CONTEXT_TOKENS: u32 = 4_096;

/// Tokens one cached block covers, and the ladder's spacing: the same, so the
/// 2,048-token hit boundary has a rung of the ladder at it.
const BLOCK_TOKENS: u32 = 2_048;

/// The pinned tail's configured width (`prefill_tail_tokens`).
const TAIL_TOKENS: u32 = 2_048;

/// The checkpoint sets the plan must hold: the core's ceiling.
const CHECKPOINTS: u32 = 8;

/// The prompt: 4,096 ids, so the hit clamp `whole_blocks(4,096 − tail)` leaves
/// one whole block (2,048 tokens) below the pinned tail.
const PROMPT_TOKENS: usize = 4_096;

/// Greedy steps requested per arm.
const STEPS: u32 = 8;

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

/// The gate's prompt: 4,096 real token ids, the same deterministic walk the
/// identity gate uses.
fn prompt_ids() -> Vec<u32> {
    (0..PROMPT_TOKENS)
        .map(|index| {
            let value = (index as u64).wrapping_mul(7_919) + 24_805;
            (value % 200_000) as u32
        })
        .collect()
}

/// Runs one greedy request and answers its tokens.
fn run(
    engine: &Arc<LocalEngine>,
    req_id: u64,
    prompt: &[u32],
    session_id: Option<&str>,
    max_tokens: u32,
) -> Vec<EngineToken> {
    let (sink, mut receiver) = channel(TOKEN_CHANNEL_DEPTH);
    let request = GenerateRequest {
        prompt_tokens: prompt.to_vec(),
        max_tokens,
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
        session_id: session_id.map(str::to_owned),
        cache_key: None,
        sink,
    };
    engine
        .submit(req_id, request)
        .expect("the engine is ready and admits the request");
    let deadline = Instant::now() + Duration::from_secs(600);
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
                    "request {req_id} emitted no end within 600 s; {} tokens so far",
                    tokens.len()
                );
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(TryRecvError::Disconnected) => return tokens,
        }
    }
}

/// The ids of a finished run, asserting it did not fail.
fn ids_of(tokens: &[EngineToken]) -> Vec<u32> {
    assert!(
        tokens.iter().all(|token| !token.is_error()),
        "the engine failed the request"
    );
    tokens.iter().map(|token| token.id).collect()
}

#[test]
fn a_cached_prompt_reopens_through_the_engine_with_the_cold_runs_ids() {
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
    // The plan holds the checkpoint sets the ladder needs, and the engine does
    // not set this for the operator: `INFERNO_CHECKPOINTS` is the core's.
    if std::env::var("INFERNO_CHECKPOINTS").is_err() {
        // SAFETY: no thread has started in this test binary yet.
        unsafe { std::env::set_var("INFERNO_CHECKPOINTS", CHECKPOINTS.to_string()) };
    }
    let tokenizer = Arc::new(
        Tokenizer::from_model_directory(&directory).expect("the checkpoint's tokenizer loads"),
    );

    // Three blocks' worth of parked KV — enough for the prompt's one bankable
    // block plus slack — and the ladder at the block size.
    let block_bytes = 14_548_992u64 * 4;
    let engine = LocalEngine::start(LocalConfig {
        model_path: directory.clone(),
        context_tokens: CONTEXT_TOKENS,
        tokenizer: Arc::clone(&tokenizer),
        warmup: Some(Warmup {
            prompt_tokens: vec![248_045, 8_678, 198, 24_342],
            decode_steps: 2,
        }),
        cache: CacheConfig {
            block_tokens: BLOCK_TOKENS,
            prefill_tail_tokens: TAIL_TOKENS,
            prefix_checkpoint_tokens: BLOCK_TOKENS,
            host_bytes: block_bytes * 3,
            device_bytes: 0,
        },
        speculation: inferno_server::engine::drafter::SpeculationConfig::default(),
    })
    .expect("the local engine starts");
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
        "local engine (prefix cache on) ready after {:.1} s",
        started.elapsed().as_secs_f64()
    );

    let prompt = prompt_ids();

    // A session bigger than the whole parked budget is refused before a permit
    // is taken, with the budget in the message.
    let too_long = vec![7u32; 16_000];
    let refusal = engine
        .admit_request(too_long.len() as u32, Some("big"))
        .expect_err("16,000 tokens cannot fit 3 parked blocks");
    assert!(refusal.contains("cache_host_bytes"), "{refusal}");
    assert!(
        refusal.contains(&(block_bytes * 3).to_string()),
        "{refusal}"
    );
    assert!(
        engine
            .admit_request(prompt.len() as u32, Some("conv"))
            .is_ok(),
        "a 4,096-token session fits three parked blocks"
    );
    assert!(
        engine.admit_request(16_000, None).is_ok(),
        "a stateless request pins nothing and is always admitted"
    );

    // 1: the cold run. It banks the prompt's block and pins the session, so
    // `cached_tokens` is 0 and the state digest chain starts here.
    let cold_started = Instant::now();
    let cold = run(&engine, 1, &prompt, Some("conv"), STEPS);
    let cold_ms = cold_started.elapsed().as_secs_f64() * 1000.0;
    let cold_ids = ids_of(&cold);
    assert_eq!(
        0, cold[0].cached_tokens,
        "a cold prompt is served by no cache"
    );
    eprintln!("cold: {cold_ms:.0} ms, ids {:?}", cold_ids);

    // 2: the same prompt again, same session — a hit at 2,048.
    let hit_started = Instant::now();
    let hit = run(&engine, 2, &prompt, Some("conv"), STEPS);
    let hit_ms = hit_started.elapsed().as_secs_f64() * 1000.0;
    let hit_ids = ids_of(&hit);
    eprintln!(
        "hit:  {hit_ms:.0} ms, cached_tokens {}, ids {:?}",
        hit[0].cached_tokens, hit_ids
    );
    assert_eq!(
        BLOCK_TOKENS, hit[0].cached_tokens,
        "the hit serves the block below the pinned tail"
    );
    assert_eq!(
        cold_ids, hit_ids,
        "the cached continuation is the cold one, id for id"
    );

    // 3: a stateless request for the same prompt still hits: the content is the
    // key, and the import did not consume the parked block.
    let again = run(&engine, 3, &prompt, None, STEPS);
    assert_eq!(
        BLOCK_TOKENS, again[0].cached_tokens,
        "the shared head is shared without a session"
    );
    assert_eq!(cold_ids, ids_of(&again));

    // 5: the counters moved, and the parked bytes are the core's own answer.
    let metrics: serde_json::Value =
        serde_json::from_str(&engine.metrics_json()).expect("metrics are JSON");
    assert!(
        metrics["inferno_gpu_local_cache_hits"]
            .as_u64()
            .unwrap_or(0)
            >= 2
    );
    assert_eq!(
        metrics["inferno_gpu_local_cache_cached_tokens"],
        serde_json::json!(u64::from(BLOCK_TOKENS) * 2),
        "two hits at 2,048 tokens"
    );
    assert_eq!(
        metrics["inferno_gpu_local_cache_parked_bytes"],
        serde_json::json!(block_bytes),
        "one banked block, the core's 58,195,968 B across the ranks"
    );
    eprintln!("cache metrics: {metrics}");
}
