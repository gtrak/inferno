//! **The prefix cache's TTFT arm** (`PLAN-production-server` §4 gate 4): a
//! 50 k-token prompt served cold against the same prompt served from a hit.
//!
//! # The prediction, written before the arm
//!
//! * **cold**: 50,000 tokens through the plan's 1,024-token chunk. The ledger's
//!   warm 4-rank prefill is ~5,000 tok/s at 16 k chunks and slower at 2 k, so
//!   the prediction is **8–12 s** (the plan's figure was 8.3 s at 6,000 t/s).
//! * **hit**: the deepest ladder rung at or below the boundary
//!   (`min(boundary, N − tail)`, rounded to whole blocks), then the re-prefill
//!   from that rung plus the pinned tail. With `prefix_checkpoint_tokens` at
//!   its shipped 8,192 and a ladder of 8, a 50 k prompt's rungs are 8,192 …
//!   40,960, so the hit restores 40,960 and re-prefills 7,168 + the tail:
//!   **≤ 2.0 s**, i.e. **≥ 4× faster TTFT**, with `cached_tokens` = 40,960.
//! * The prediction is falsifiable: a hit that is not at least 3× faster means
//!   the ladder or the clamp is wrong, not that the cache is slow.
//!
//! # What is measured
//!
//! `submit → first token` (the engine's own TTFT definition), one warm-up, six
//! samples an arm, `cached_tokens` reported **beside every number** (rule 15:
//! a cached prefix is never quoted as a throughput).
//!
//! The cold arm is six *different* prompts, so nothing can hit; the hit arm is
//! one prompt run once cold and then six times. Run alone under
//! `tools/gpu-lock.sh` with `INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=…` and
//! `INFERNO_CHECKPOINTS=8`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use inferno_server::cache::CacheConfig;
use inferno_server::engine::{
    Engine, GenerateRequest, LocalConfig, LocalEngine, TOKEN_CHANNEL_DEPTH, Warmup,
};
use inferno_server::tokenizer::Tokenizer;
use tokio::sync::mpsc::channel;
use tokio::sync::mpsc::error::TryRecvError;

/// The plan's context: 65,536 tokens, so a 50,000-token prompt fits with room.
const CONTEXT_TOKENS: u32 = 65_536;

/// The shared head's ladder spacing: the shipped default.
const LADDER_STEP: u32 = 8_192;

/// The checkpoint sets the plan must hold: the core's ceiling.
const CHECKPOINTS: u32 = 8;

/// Tokens one cached block covers.
const BLOCK_TOKENS: u32 = 2_048;

/// The prompt length the arm names.
const PROMPT_TOKENS: usize = 50_000;

/// How many samples an arm (rule 11: 6 samples + at least 1 warm-up).
const SAMPLES: usize = 6;

/// Tokens one generated token costs; one token is enough to mark the TTFT.
const STEPS: u32 = 3;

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

/// A 50,000-token prompt in the namespace `salt`: a different `salt` changes
/// its first block, so no two salts can hit each other's cache entry.
fn prompt_ids(salt: u64) -> Vec<u32> {
    (0..PROMPT_TOKENS)
        .map(|index| {
            let value = (index as u64)
                .wrapping_mul(7_919)
                .wrapping_add(24_805)
                .wrapping_add(salt.wrapping_mul(1_043));
            (value % 200_000) as u32
        })
        .collect()
}

/// The median of a non-empty slice.
fn median(samples: &[f64]) -> f64 {
    assert!(!samples.is_empty(), "a median of nothing is not a number");
    let mut sorted = samples.to_vec();
    sorted.sort_by(|left, right| left.partial_cmp(right).expect("finite samples"));
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[middle]
    } else {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    }
}

/// One request: the TTFT in milliseconds and the cached tokens the engine
/// reported on the first token.
fn run(
    engine: &Arc<LocalEngine>,
    req_id: u64,
    prompt: &[u32],
    cache_key: Option<&str>,
    session_id: Option<&str>,
) -> (f64, u32) {
    let (sink, mut receiver) = channel(TOKEN_CHANNEL_DEPTH);
    let request = GenerateRequest {
        prompt_tokens: prompt.to_vec(),
        max_tokens: STEPS,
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
        cache_key: cache_key.map(str::to_owned),
        sink,
    };
    let submitted = Instant::now();
    engine
        .submit(req_id, request)
        .expect("the engine is ready and admits the request");
    let mut ttft_ms: Option<f64> = None;
    let mut cached = 0u32;
    let deadline = Instant::now() + Duration::from_secs(900);
    loop {
        match receiver.try_recv() {
            Ok(token) => {
                assert!(!token.is_error(), "the engine failed the request");
                if ttft_ms.is_none() {
                    ttft_ms = Some(submitted.elapsed().as_secs_f64() * 1000.0);
                    cached = token.cached_tokens;
                }
                if token.is_final() {
                    break;
                }
            }
            Err(TryRecvError::Empty) => {
                assert!(
                    Instant::now() < deadline,
                    "request {req_id} emitted no end within 900 s"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(TryRecvError::Disconnected) => break,
        }
    }
    (ttft_ms.expect("at least one token"), cached)
}

#[test]
fn a_50k_prompt_served_from_a_hit_is_at_least_three_times_faster_than_cold() {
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
    if std::env::var("INFERNO_CHECKPOINTS").is_err() {
        // SAFETY: no thread has started in this test binary yet.
        unsafe { std::env::set_var("INFERNO_CHECKPOINTS", CHECKPOINTS.to_string()) };
    }
    let tokenizer = Arc::new(
        Tokenizer::from_model_directory(&directory).expect("the checkpoint's tokenizer loads"),
    );
    // Parked budget: 24 blocks = 1.34 GB of host RAM, which is what a 50 k
    // prompt's bankable chain (23 whole blocks) needs.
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
            // The plan's chunk bound is what pins the tail (taken at startup),
            // so the configured 2,048 is the effective width's ceiling.
            prefill_tail_tokens: 2_048,
            prefix_checkpoint_tokens: LADDER_STEP,
            host_bytes: block_bytes * 24,
            device_bytes: 0,
        },
        speculation: inferno_server::engine::drafter::SpeculationConfig::default(),
    })
    .expect("the local engine starts");
    let started = Instant::now();
    while !engine.ready() {
        assert!(
            started.elapsed() < Duration::from_secs(900),
            "the engine did not load within 900 s: {:?}",
            engine.not_ready_reason()
        );
        std::thread::sleep(Duration::from_millis(200));
    }
    eprintln!(
        "prefix cache TTFT arm: context {CONTEXT_TOKENS}, chunk bound from the plan, ladder step \
         {LADDER_STEP}, prompt {PROMPT_TOKENS}, ready after {:.1} s",
        started.elapsed().as_secs_f64()
    );

    // One warm-up: a short prompt so the pools and clocks are warm before any
    // sample, and a different namespace so it banks nothing the arms use.
    let warm = prompt_ids(9_999);
    let (warm_ms, warm_cached) = run(&engine, 1, &warm, Some("warm"), None);
    eprintln!("warm-up: {warm_ms:.0} ms, cached_tokens {warm_cached}");

    // The cold arm: six different prompts, so nothing can hit.
    let mut cold: Vec<(f64, u32)> = Vec::with_capacity(SAMPLES);
    for sample in 0..SAMPLES {
        let prompt = prompt_ids(sample as u64 + 1);
        let (ms, cached) = run(&engine, 10 + sample as u64, &prompt, None, None);
        eprintln!("cold sample {sample}: {ms:.0} ms, cached_tokens {cached}");
        cold.push((ms, cached));
    }

    // The hit arm: one prompt, run once to bank it, then six hits.
    let prompt = prompt_ids(100);
    let (bank_ms, bank_cached) = run(&engine, 100, &prompt, None, Some("conv"));
    eprintln!("hit arm's bank run: {bank_ms:.0} ms, cached_tokens {bank_cached}");
    let mut hits: Vec<(f64, u32)> = Vec::with_capacity(SAMPLES);
    for sample in 0..SAMPLES {
        let (ms, cached) = run(&engine, 200 + sample as u64, &prompt, None, Some("conv"));
        eprintln!("hit sample {sample}: {ms:.0} ms, cached_tokens {cached}");
        hits.push((ms, cached));
    }

    let cold_ms: Vec<f64> = cold.iter().map(|(ms, _)| *ms).collect();
    let hit_ms: Vec<f64> = hits.iter().map(|(ms, _)| *ms).collect();
    let cached: Vec<u32> = hits.iter().map(|(_, cached)| *cached).collect();
    let cold_median = median(&cold_ms);
    let hit_median = median(&hit_ms);
    let cached_median = median(
        &cached
            .iter()
            .map(|value| f64::from(*value))
            .collect::<Vec<_>>(),
    );
    eprintln!(
        "RESULT: cold median {cold_median:.0} ms (cached_tokens {}); hit median {hit_median:.0} ms \
         (cached_tokens {cached_median:.0}); ratio {:.2}x",
        cold.iter().map(|(_, c)| *c).max().unwrap_or(0),
        cold_median / hit_median.max(0.001)
    );

    // The prediction, and the controls that make it a test rather than a diary.
    assert!(
        cold.iter().all(|(_, cached)| *cached == 0),
        "a cold arm that hit the cache is not a cold arm: {cold:?}"
    );
    assert!(
        cached.iter().all(|value| *value > 0),
        "a hit arm with no cached tokens is not a hit arm: {hits:?}"
    );
    assert!(
        cold_median / hit_median.max(0.001) >= 3.0,
        "the hit is {:.2}x faster than cold ({hit_median:.0} ms against {cold_median:.0} ms): \
         the prediction was >= 3x",
        cold_median / hit_median.max(0.001)
    );
}
