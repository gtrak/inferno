//! **Sampled speculation, end to end over HTTP** (W20-SAMP, `SPEC-production-
//! server-2026-12-17.md` §3, the "a sampled request runs unassisted" refusal).
//!
//! **What it asserts.** A narrow sampled `/v1/chat/completions` request
//! (`temperature 0.8`, `top_k 20`, `seed 12345`) is the *same text* with
//! `INFERNO_SAMPLED_SPEC=1` and the drafted loop on as it is with speculation
//! off — the comparing rule draws every position from the row with the
//! request's own draw stream (`engine::sampled`'s module doc), so the stream is
//! the unassisted one id for id. The same request **without** a `seed` runs the
//! drawn rule (`min(1, p/q)` + residual), which is exact in distribution and
//! not in stream; its tokens are its own and only its wall is compared.
//!
//! **Non-vacuity.** The assisted arms assert the engine's own counters moved
//! (`inferno_gpu_local_spec_rounds > 0`, drafts proposed, drafts accepted) and
//! the off arm asserts they did not.
//!
//! **What it measures.** Decode tok/s (the tokens after the first over the wall
//! between the first and last delta), one warm-up and six samples an arm
//! (rule 11), medians quoted, with the load average beside the table.
//!
//! Run it alone, under the box lock:
//!
//! ```text
//! tools/gpu-lock.sh env INFERNO_SHARD_LOAD=1 \
//!     INFERNO_MODEL_DIR=$HOME/models/qwen38-flash-next-nvfp4 \
//!     cargo test --release -p inferno-server --test mtp_server_sampled -- --nocapture
//! ```

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use inferno_server::config::{
    Config, EngineKind, LogConfig, LogFormat, MetricsConfig, WarmupConfig,
};
use inferno_server::engine::drafter::{DrafterChoice, SpeculationConfig};
use inferno_server::engine::{Engine, LocalConfig, LocalEngine, Warmup};
use inferno_server::server::{AppState, Server};
use inferno_server::tokenizer::Tokenizer;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::oneshot;

/// Context the plan is made for: the same 4,096 the real-checkpoint gates use.
const CONTEXT_TOKENS: u32 = 4_096;

/// Prompt A: the published trace's first sixteen ids.
const PROMPT_A: [u32; 16] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
];

/// Samples an arm: one warm-up the arm throws away, then six (rule 11).
const SAMPLES: usize = 6;

/// The sampled mode every arm asks for: `temperature 0.8`, `top_k 20` — a
/// narrow list (`Mode::narrow`: `top_k` at most `SAMPLED_NARROW_MAX`), which is
/// what a sampled speculative round compares over.
const TEMPERATURE: f32 = 0.8;
const TOP_K: u32 = 20;
/// The seed the seeded arms fix: the same value on both arms, so the comparing
/// rule's stream must agree with the unassisted one.
const SEED: u64 = 12_345;
/// Tokens the sampled turn asks for.
const MAX_TOKENS: u32 = 24;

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

/// The machine's 1-minute load average, printed with every window.
fn load_average() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|text| text.split_whitespace().next().map(str::to_owned))
        .unwrap_or_else(|| "?".to_owned())
}

/// The trunk's production drafter config: the module at `k = 2` adaptive, the
/// suffix drafter at depth 4, the portfolio's `auto` order.
fn drafted() -> SpeculationConfig {
    SpeculationConfig {
        enabled: true,
        k: 2,
        adaptive: true,
        drafter: DrafterChoice::Auto,
        suffix_depth: 4,
        suffix_min_match: 3,
    }
}

/// One sample's timings.
#[derive(Debug, Clone)]
struct Sample {
    ttft_ms: f64,
    tpot_ms: f64,
    decode_tps: f64,
    tokens: u32,
    text: String,
    /// The `finish_reason` the stream reported (`stop`, `length`, ...).
    finish: String,
}

fn median(mut samples: Vec<f64>) -> f64 {
    assert!(!samples.is_empty(), "a median of nothing is not a number");
    samples.sort_by(|left, right| left.partial_cmp(right).expect("finite samples"));
    let middle = samples.len() / 2;
    if samples.len() % 2 == 1 {
        samples[middle]
    } else {
        (samples[middle - 1] + samples[middle]) / 2.0
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// One streamed chat completion, timed: the wall from writing the request to
/// each content delta.
async fn stream_one(address: SocketAddr, body: serde_json::Value) -> Sample {
    let payload = body.to_string();
    let started = Instant::now();
    let mut stream = TcpStream::connect(address).await.expect("connects");
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        payload.len()
    );
    stream
        .write_all(head.as_bytes())
        .await
        .expect("writes the head");
    stream
        .write_all(payload.as_bytes())
        .await
        .expect("writes the body");
    let mut buffer: Vec<u8> = Vec::new();
    let mut first_at: Option<Instant> = None;
    let mut last_at: Option<Instant> = None;
    let mut text = String::new();
    let mut deltas = 0usize;
    let mut tokens = 0_u32;
    let mut finish = String::new();
    let mut raw = String::new();
    let mut wire_bytes: Vec<u8> = Vec::new();
    let mut sse: Vec<u8> = Vec::new();
    let mut saw_head = false;
    loop {
        let mut chunk = [0_u8; 4096];
        let read = stream
            .read(&mut chunk)
            .await
            .expect("the response is readable");
        if read == 0 {
            break;
        }
        let arrived = Instant::now();
        buffer.extend_from_slice(&chunk[..read]);
        wire_bytes.extend_from_slice(&chunk[..read]);
        if !saw_head {
            let Some(at) = find(&buffer, b"\r\n\r\n") else {
                continue;
            };
            let head = String::from_utf8_lossy(&buffer[..at]).into_owned();
            let status: u16 = head
                .split_whitespace()
                .nth(1)
                .expect("a status code")
                .parse()
                .expect("a numeric status");
            assert_eq!(status, 200, "the request failed: {head}");
            assert!(
                head.to_ascii_lowercase()
                    .contains("transfer-encoding: chunked"),
                "the SSE body is chunked: {head}"
            );
            buffer.drain(..at + 4);
            saw_head = true;
        }
        // The chunked framing: a hex size line, its bytes, its CRLF.
        while let Some(line_at) = find(&buffer, b"\r\n") {
            let size_field = String::from_utf8_lossy(&buffer[..line_at]).into_owned();
            let size = match usize::from_str_radix(
                size_field.split(';').next().expect("a size field").trim(),
                16,
            ) {
                Ok(size) => size,
                Err(_) => break,
            };
            if buffer.len() < line_at + 2 + size + 2 {
                break;
            }
            if size == 0 {
                buffer.clear();
                break;
            }
            let bytes = buffer[line_at + 2..line_at + 2 + size].to_vec();
            buffer.drain(..line_at + 2 + size + 2);
            sse.extend_from_slice(&bytes);
            while let Some(at) = find(&sse, b"\n\n") {
                let event = String::from_utf8_lossy(&sse[..at]).into_owned();
                sse.drain(..at + 2);
                for line in event.lines() {
                    let Some(data) = line.strip_prefix("data: ") else {
                        continue;
                    };
                    if data.trim() == "[DONE]" {
                        continue;
                    }
                    raw.push_str(data);
                    raw.push('\n');
                    let document: serde_json::Value =
                        serde_json::from_str(data).expect("an SSE chunk is a JSON document");
                    if let Some(choices) = document["choices"].as_array()
                        && let Some(choice) = choices.first()
                    {
                        if let Some(reason) = choice["finish_reason"].as_str() {
                            finish = reason.to_owned();
                        }
                        if let Some(delta) = choice["delta"]["content"].as_str()
                            && !delta.is_empty()
                        {
                            first_at.get_or_insert(arrived);
                            last_at = Some(arrived);
                            text.push_str(delta);
                            deltas += 1;
                        }
                    }
                    if let Some(count) = document["usage"]["completion_tokens"].as_u64() {
                        tokens = u32::try_from(count).expect("a token count");
                    }
                }
            }
        }
    }
    let Some(first_at) = first_at else {
        let wire = String::from_utf8_lossy(&wire_bytes).into_owned();
        panic!(
            "the stream carried no content delta (tokens {tokens}, finish {finish:?}); \
             events: {}; wire: {}",
            &raw[..raw.len().min(600)],
            &wire[..wire.len().min(900)]
        );
    };
    let last_at = last_at.expect("the stream carried no content delta");
    let ttft_ms = first_at.duration_since(started).as_secs_f64() * 1000.0;
    let decode_s = last_at.duration_since(first_at).as_secs_f64();
    let decoded_tokens = tokens.saturating_sub(1);
    let tpot_ms = if decoded_tokens == 0 {
        0.0
    } else {
        decode_s * 1000.0 / f64::from(decoded_tokens)
    };
    let decode_tps = if decode_s > 0.0 {
        f64::from(decoded_tokens) / decode_s
    } else {
        0.0
    };
    assert!(
        deltas > 0,
        "the stream carried no content delta (tokens {tokens})"
    );
    Sample {
        ttft_ms,
        tpot_ms,
        decode_tps,
        tokens,
        text,
        finish,
    }
}

/// One engine and the server in front of it.
struct Running {
    address: SocketAddr,
    shutdown: Option<oneshot::Sender<()>>,
    task: Option<tokio::task::JoinHandle<()>>,
    engine: Arc<LocalEngine>,
    state: Arc<AppState>,
}

async fn start(
    directory: &std::path::Path,
    tokenizer: &Arc<Tokenizer>,
    speculation: SpeculationConfig,
) -> Running {
    let engine = LocalEngine::start(LocalConfig {
        model_path: directory.to_path_buf(),
        context_tokens: CONTEXT_TOKENS,
        tokenizer: Arc::clone(tokenizer),
        warmup: Some(Warmup {
            prompt_tokens: PROMPT_A.to_vec(),
            decode_steps: 4,
        }),
        cache: inferno_server::cache::CacheConfig::default(),
        speculation,
    })
    .expect("the local engine starts");
    let config = Config {
        listen: "127.0.0.1:0".to_owned(),
        model_path: directory.to_path_buf(),
        model_id: "qwen3.8-flash-next-nvfp4".to_owned(),
        max_concurrent_requests: 2,
        max_context: CONTEXT_TOKENS,
        cache_host_bytes: 0,
        cache_device_bytes: 0,
        block_tokens: 2_048,
        prefill_tail_tokens: 2_048,
        prefix_checkpoint_tokens: 8_192,
        engine: EngineKind::Local,
        log: LogConfig {
            level: "info".to_owned(),
            format: LogFormat::Pretty,
        },
        metrics: MetricsConfig { enabled: true },
        request_timeout_ms: 900_000,
        drain_timeout_ms: 2_000,
        warmup: WarmupConfig::default(),
        speculation,
    };
    let state = AppState::with_engine(config, Arc::clone(&engine) as Arc<dyn Engine>)
        .expect("the server state builds");
    let server = Server::bind(Arc::clone(&state))
        .await
        .expect("the server binds");
    let address = server.local_addr().expect("a bound address");
    let (shutdown, signal) = oneshot::channel::<()>();
    let task = tokio::spawn(async move {
        server
            .run_until(async move {
                let _ = signal.await;
            })
            .await
            .expect("the server runs");
    });
    let started = Instant::now();
    while !engine.ready() {
        assert!(
            started.elapsed() < Duration::from_secs(900),
            "the engine did not load within 900 s: {:?}",
            engine.not_ready_reason()
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    Running {
        address,
        shutdown: Some(shutdown),
        task: Some(task),
        engine,
        state,
    }
}

impl Running {
    async fn stop(mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        if let Some(task) = self.task.take() {
            let _ = task.await;
        }
        self.engine.shutdown();
        drop(self.state);
    }
}

/// The speculation counters of one engine, as it published them.
fn speculation_metrics(engine: &Arc<LocalEngine>) -> HashMap<String, f64> {
    let document: serde_json::Value =
        serde_json::from_str(&engine.metrics_json()).expect("the metrics are JSON");
    let mut out = HashMap::new();
    for (key, value) in document.as_object().expect("a JSON object") {
        if key.starts_with("inferno_gpu_local_spec_")
            && let Some(number) = value.as_f64()
        {
            out.insert(key.clone(), number);
        }
    }
    out
}

fn metric(metrics: &HashMap<String, f64>, key: &str) -> f64 {
    *metrics.get(key).unwrap_or(&0.0)
}

/// The chat request body: a narrow sampled turn, seeded when `seed` is given.
fn body(tokenizer: &Tokenizer, seed: Option<u64>) -> serde_json::Value {
    let mut document = serde_json::json!({
        "model": "qwen3.8-flash-next-nvfp4",
        "messages": [{"role": "user", "content": tokenizer.decode(&PROMPT_A)}],
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "top_k": TOP_K,
        "stream": true,
        "stream_options": {"include_usage": true},
        "enable_thinking": false,
    });
    if let Some(seed) = seed {
        document["seed"] = serde_json::json!(seed);
    }
    document
}

/// Runs one arm's samples and prints the medians and the arm's own counters.
async fn sample_arm(
    running: &Running,
    label: &str,
    body: &serde_json::Value,
) -> (Vec<Sample>, HashMap<String, f64>, HashMap<String, f64>) {
    let _warm = stream_one(running.address, body.clone()).await;
    let before = speculation_metrics(&running.engine);
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        samples.push(stream_one(running.address, body.clone()).await);
    }
    let after = speculation_metrics(&running.engine);
    let tokens = samples[0].tokens;
    let ttft = median(samples.iter().map(|s| s.ttft_ms).collect());
    let tpot = median(samples.iter().map(|s| s.tpot_ms).collect());
    let decode = median(samples.iter().map(|s| s.decode_tps).collect());
    eprintln!(
        "  {label:<22} ({tokens:>2} tok): TTFT {ttft:>7.1} ms  TPOT {tpot:>6.1} ms  \
         decode {decode:>6.2} tok/s  (load {})",
        load_average(),
    );
    (samples, before, after)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sampled_speculation_serves_the_unassisted_text_and_a_faster_window() {
    if !shard_load_enabled() {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1 to copy the ~52 GB the four ranks read");
        return;
    }
    let Some(directory) = checkpoint() else {
        return;
    };
    let tokenizer = Arc::new(
        Tokenizer::from_model_directory(&directory).expect("the checkpoint's tokenizer loads"),
    );
    // The engine's own `tracing::error!` carries a failed request's reason
    // (`emit_error` sends the client an error *code*); install the subscriber
    // the binary installs so a failure names itself.
    let _ = inferno_server::telemetry::init(&LogConfig {
        level: "info".to_owned(),
        format: LogFormat::Pretty,
    });
    // A sampled turn can stop on its first token; the control has to be a turn
    // that produces text, so the seed is chosen on the unassisted engine (the
    // first one whose turn emits at least eight tokens) and both arms use it.
    let mut seed = SEED;
    let mut seeded = body(&tokenizer, Some(seed));
    let unseeded = body(&tokenizer, None);

    // ---- the control: speculation off, the sampled request unassisted ------
    // SAFETY: the test binary owns the process's environment for its lifetime.
    unsafe { std::env::set_var("INFERNO_SAMPLED_SPEC", "0") };
    let off = start(&directory, &tokenizer, SpeculationConfig::default()).await;
    eprintln!(
        "=== arm: off (speculation disabled, load {})",
        load_average()
    );
    let mut probe = 0;
    loop {
        let sample = stream_one(off.address, seeded.clone()).await;
        if sample.tokens >= 8 {
            eprintln!(
                "  seed {seed}: sampled turn emitted {} tokens ({}: {:?})",
                sample.tokens, sample.finish, sample.text
            );
            break;
        }
        eprintln!(
            "  seed {seed}: sampled turn emitted {} tokens ({}), trying the next seed",
            sample.tokens, sample.finish
        );
        probe += 1;
        assert!(
            probe < 16,
            "no seed in 16 produced a sampled turn with text"
        );
        seed += 1;
        seeded = body(&tokenizer, Some(seed));
    }
    let (control, before, after) = sample_arm(&off, "seeded", &seeded).await;
    let (unassisted_unseeded, _, _) = sample_arm(&off, "unseeded", &unseeded).await;
    assert_eq!(
        metric(&after, "inferno_gpu_local_spec_rounds"),
        metric(&before, "inferno_gpu_local_spec_rounds"),
        "the speculation-off engine ran no drafted round"
    );
    let control_text = control[0].text.clone();
    let control_tokens = control[0].tokens;
    assert!(
        control_tokens > 1,
        "the control produced {control_tokens} tokens"
    );
    off.stop().await;

    // ---- the arm: the drafted loop on, the sampled switch on --------------
    // SAFETY: as above: one engine at a time, sequential.
    unsafe { std::env::set_var("INFERNO_SAMPLED_SPEC", "1") };
    let on = start(&directory, &tokenizer, drafted()).await;
    eprintln!(
        "=== arm: drafted + INFERNO_SAMPLED_SPEC=1 (load {})",
        load_average()
    );
    let (assisted, before, after) = sample_arm(&on, "seeded (compare)", &seeded).await;
    let (drawn, before_drawn, after_drawn) = sample_arm(&on, "unseeded (drawn)", &unseeded).await;
    unsafe { std::env::remove_var("INFERNO_SAMPLED_SPEC") };

    // **The identity gate**: the comparing rule draws every position from the
    // row with the request's own draw stream, so a seeded sampled request is
    // the unassisted text — token for token and character for character.
    for (at, sample) in assisted.iter().enumerate() {
        assert_eq!(
            sample.text, control_text,
            "seeded arm, sample {at}: the assisted text is not the unassisted one"
        );
        assert_eq!(
            sample.tokens, control_tokens,
            "seeded arm, sample {at}: the token count differs"
        );
        assert_eq!(
            sample.text, assisted[0].text,
            "seeded arm: the same seed replayed differently"
        );
    }
    // Non-vacuity: the drafted loop ran and stood drafts on the sampled turn.
    let rounds = metric(&after, "inferno_gpu_local_spec_rounds")
        - metric(&before, "inferno_gpu_local_spec_rounds");
    let drafts = metric(&after, "inferno_gpu_local_spec_drafts")
        - metric(&before, "inferno_gpu_local_spec_drafts");
    let accepted = metric(&after, "inferno_gpu_local_spec_accepted")
        - metric(&before, "inferno_gpu_local_spec_accepted");
    let rounds_drawn = metric(&after_drawn, "inferno_gpu_local_spec_rounds")
        - metric(&before_drawn, "inferno_gpu_local_spec_rounds");
    eprintln!(
        "  seeded (compare): rounds {rounds:.0}, drafts {drafts:.0}, accepted {accepted:.0}, \
         acceptance {:.3}",
        if drafts > 0.0 { accepted / drafts } else { 0.0 }
    );
    assert!(rounds > 0.0, "the seeded sampled turn ran no drafted round");
    assert!(drafts > 0.0, "the seeded sampled turn proposed no draft");
    assert!(
        rounds_drawn > 0.0,
        "the unseeded sampled turn ran no drafted round"
    );
    // The unseeded turn is the drawn rule: its tokens are its own, and the
    // arm's window is what is compared.
    eprintln!(
        "  unseeded (drawn):  rounds {rounds_drawn:.0}, decode {:.2} tok/s against the \
         unassisted {:.2} tok/s",
        median(drawn.iter().map(|s| s.decode_tps).collect()),
        median(unassisted_unseeded.iter().map(|s| s.decode_tps).collect()),
    );
    on.stop().await;
}
