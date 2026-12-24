//! **The drafted decode loop's end-to-end measurement over HTTP** (SRV-6,
//! `PLAN-production-server-2026-12-18.md` §6): the speculation-off control
//! against the trunk's production config (`mtp k=2 adaptive`), the suffix
//! drafter alone at k=4, and the portfolio's `auto` order (suffix → MTP → plain),
//! on prompt A, prompt B and the structured (repeated-JSON) prompt.
//!
//! W15-CHOOSER (`lane/w15-chooser`) owns this window: it prices the served
//! depth rule — the measured chain prior and the served round cost — against
//! the trunk chooser in one paired window (`off`, fixed `mtp k=2` as the B
//! reference, `mtp k=2 adaptive`, `auto`, `off (bracket)`), and prints the
//! per-depth round histogram (`rounds_k1`..`rounds_k8`) so the depth each
//! chooser picked is read directly rather than inferred
//! (`.agents/tasks/w15-chooser-2026-12-20.md`).
//!
//! **What it measures.** One streamed greedy `/v1/chat/completions` per sample:
//! `TTFT` is the wall from the request being written to the first content
//! delta, `TPOT` is the mean gap between the deltas after it (the decode phase
//! divided by the tokens it produced), and `tok/s` is the decode phase's rate.
//! The end-to-end rate including the TTFT is reported beside it. Six samples
//! and one warm-up an arm and prompt, medians quoted (rule 11).
//!
//! **The per-prompt counters are the timed samples' own.** The engine's
//! speculation counters are snapshotted after the discarded warm-up request and
//! again after the six timed samples, so the delta is steady state: rounds,
//! drafts, accepted, emitted, mean depth, refills, draft/verify walls, and the
//! conditional acceptance of each draft position (`pos1`..`pos8` tested and
//! accepted). The position counters are what separate the chain's per-position
//! acceptance from the aggregate acceptance and let `T(k) = 1 + sum prod p_i`
//! be checked against the measured ids a round emitted.
//!
//! **What it gates.** Every arm is greedy on the same prompt, so every arm's
//! text must equal the control's, byte for byte, and its token count must
//! match: the measurement cannot be quoting a stream that diverged. The arm's
//! own speculation counters (rounds, acceptance, ids a round, mean depth,
//! refill, draft and verify walls, the draft prefill) are printed beside the
//! times, and the relative host load and the wall are printed with every table
//! so a reader can tell a quiet window from a contended one: **a window's
//! ratios are quotable and its absolute rate is not** (rule 16).
//!
//! Run it alone, under the box lock:
//!
//! ```text
//! tools/gpu-lock.sh env INFERNO_SHARD_LOAD=1 \
//!     INFERNO_MODEL_DIR=$HOME/models/qwen38-flash-next-nvfp4 \
//!     cargo test --release -p inferno-server --test mtp_server_throughput -- --nocapture
//! ```

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use inferno_server::config::{
    Config, EngineKind, LogConfig, LogFormat, MetricsConfig, WarmupConfig,
};
use inferno_server::engine::drafter::{DrafterChoice, MAX_DRAFTS, SpeculationConfig};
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

/// Prompt B: ids 20..36 of the same trace.
const PROMPT_B: [u32; 16] = [
    1328, 30800, 11, 2814, 47675, 25605, 11, 321, 60445, 55404, 11, 27224, 11, 321, 30246, 303,
];

/// The structured prompt: repeated JSON records, which is the suffix drafter's
/// target.
const STRUCTURED: &str = "Record each ledger row as one JSON object with exactly these keys: \
\"date\", \"vendor\", \"amount\", \"currency\", \"status\". Already recorded:\n\
{\"date\":\"2024-01-15\",\"vendor\":\"Acme Corp\",\"amount\":1200.00,\"currency\":\"EUR\",\"status\":\"open\"}\n\
{\"date\":\"2024-01-16\",\"vendor\":\"Globex Ltd\",\"amount\":840.50,\"currency\":\"EUR\",\"status\":\"open\"}\n\
{\"date\":\"2024-01-17\",\"vendor\":\"Initech GmbH\",\"amount\":2310.75,\"currency\":\"EUR\",\"status\":\"open\"}\n\
Record row 4: 2024-01-18, Contoso Inc, 1550.25. Answer with the JSON object and nothing else.";

/// Samples an arm: one warm-up the arm throws away, then six (rule 11).
const SAMPLES: usize = 6;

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

/// The arm's drafter config: what the window prices.
///
/// * `off` — the speculation-off control.
/// * `mtp k=2` (fixed) — the fixed-depth reference: prompt B's best fixed arm
///   and the depth the served rule has to reach there.
/// * `mtp k=2 adaptive` — the depth-2 reference (the served rule of
///   W15-CHOOSER with its max depth 2): the paired control for the policy the
///   `auto` arm runs beyond depth 2.
/// * `auto` — the production portfolio (`SpeculationConfig::default()` with
///   speculation on): the suffix drafter with its corroboration gate and
///   window policy, else the module at its adaptive depth (the realized-ids
///   ladder may run up to `k`), else a plain step.
fn auto() -> SpeculationConfig {
    SpeculationConfig {
        enabled: true,
        k: 8,
        adaptive: true,
        drafter: DrafterChoice::Auto,
        suffix_depth: 8,
        suffix_min_match: 3,
    }
}

/// The arms this window runs: `INFERNO_SERVER_ARMS` is a comma-separated list of
/// labels (default: every arm), so a lane can price one pair of arms instead of
/// the full matrix. A label the harness does not have is refused rather than
/// silently skipped: an empty window would read like a measured one.
fn selected_arms() -> Vec<(&'static str, SpeculationConfig)> {
    let all = arms();
    let Ok(wanted) = std::env::var("INFERNO_SERVER_ARMS") else {
        return all;
    };
    let labels: Vec<&str> = wanted
        .split(',')
        .map(str::trim)
        .filter(|label| !label.is_empty())
        .collect();
    let picked: Vec<(&'static str, SpeculationConfig)> = all
        .into_iter()
        .filter(|(label, _)| labels.contains(label))
        .collect();
    assert_eq!(
        picked.len(),
        labels.len(),
        "INFERNO_SERVER_ARMS names an arm this harness does not have: {wanted}"
    );
    picked
}

fn arms() -> Vec<(&'static str, SpeculationConfig)> {
    let fixed = SpeculationConfig {
        enabled: true,
        k: 2,
        adaptive: false,
        drafter: DrafterChoice::Mtp,
        suffix_depth: 4,
        suffix_min_match: 3,
    };
    let adaptive = SpeculationConfig {
        enabled: true,
        k: 2,
        adaptive: true,
        drafter: DrafterChoice::Mtp,
        suffix_depth: 4,
        suffix_min_match: 3,
    };
    vec![
        ("off", SpeculationConfig::default()),
        ("mtp k=2", fixed),
        ("mtp k=2 adaptive", adaptive),
        ("auto", auto()),
        ("off (bracket)", SpeculationConfig::default()),
    ]
}

/// One prompt of the sweep: its name, the chat turn and the token budget.
struct Prompt {
    name: &'static str,
    content: String,
    max_tokens: u32,
}

fn prompts(tokenizer: &Tokenizer) -> Vec<Prompt> {
    vec![
        Prompt {
            name: "A",
            content: tokenizer.decode(&PROMPT_A),
            max_tokens: 24,
        },
        Prompt {
            name: "B",
            content: tokenizer.decode(&PROMPT_B),
            max_tokens: 24,
        },
        Prompt {
            name: "structured",
            content: STRUCTURED.to_owned(),
            max_tokens: 32,
        },
    ]
}

/// The prompts this window runs: `INFERNO_SERVER_PROMPTS` is a comma-separated
/// list of prompt names (default: all three).
fn selected_prompts(tokenizer: &Tokenizer) -> Vec<Prompt> {
    let all = prompts(tokenizer);
    let Ok(wanted) = std::env::var("INFERNO_SERVER_PROMPTS") else {
        return all;
    };
    let names: Vec<&str> = wanted
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .collect();
    let picked: Vec<Prompt> = all
        .into_iter()
        .filter(|prompt| names.contains(&prompt.name))
        .collect();
    assert_eq!(
        picked.len(),
        names.len(),
        "INFERNO_SERVER_PROMPTS names a prompt this harness does not have: {wanted}"
    );
    picked
}

/// One sample's timings.
#[derive(Debug, Clone)]
struct Sample {
    /// Request written to the first content delta.
    ttft_ms: f64,
    /// Mean gap between the deltas after the first.
    tpot_ms: f64,
    /// The decode phase's token rate (the tokens after the first, over the wall
    /// between the first and the last delta).
    decode_tps: f64,
    /// Tokens the stream reported.
    tokens: u32,
    /// The text the deltas carried.
    text: String,
}

/// The median of a slice of finite samples.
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

/// A buffered reader over one connection's bytes, so the chunked body can be
/// walked as it arrives (the timestamps have to be the instant each event
/// landed, not the end of the response).
struct Wire<'a> {
    stream: &'a mut TcpStream,
    buffer: Vec<u8>,
}

impl Wire<'_> {
    /// Reads more bytes into the buffer; false at the end of the stream.
    async fn fill(&mut self) -> bool {
        let mut chunk = [0_u8; 4096];
        let read = self
            .stream
            .read(&mut chunk)
            .await
            .expect("the response is readable");
        if read == 0 {
            return false;
        }
        self.buffer.extend_from_slice(&chunk[..read]);
        true
    }

    /// Takes bytes up to `needle` off the buffer, or `None` if it has not
    /// arrived yet.
    async fn take_until(&mut self, needle: &[u8]) -> Option<Vec<u8>> {
        loop {
            if let Some(at) = find(&self.buffer, needle) {
                let taken = self.buffer[..at].to_vec();
                self.buffer.drain(..at + needle.len());
                return Some(taken);
            }
            if !self.fill().await {
                return None;
            }
        }
    }

    /// Takes exactly `count` bytes off the buffer.
    async fn take_exactly(&mut self, count: usize) -> Vec<u8> {
        while self.buffer.len() < count {
            assert!(self.fill().await, "the body ended before its chunk did");
        }
        let taken = self.buffer[..count].to_vec();
        self.buffer.drain(..count);
        taken
    }
}

/// Offset of `needle` in `haystack`.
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
    let mut wire = Wire {
        stream: &mut stream,
        buffer: Vec::new(),
    };
    let head = wire
        .take_until(b"\r\n\r\n")
        .await
        .expect("the response head arrives");
    let head = String::from_utf8_lossy(&head).into_owned();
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

    let mut sse: Vec<u8> = Vec::new();
    let mut first_at: Option<Instant> = None;
    let mut last_at: Option<Instant> = None;
    let mut text = String::new();
    let mut deltas = 0usize;
    let mut tokens = 0_u32;
    loop {
        // One chunk: its size line, its bytes, its CRLF.
        let Some(size_line) = wire.take_until(b"\r\n").await else {
            break;
        };
        let size_field = String::from_utf8_lossy(&size_line);
        let size = usize::from_str_radix(
            size_field.split(';').next().expect("a size field").trim(),
            16,
        )
        .expect("a hex chunk size");
        if size == 0 {
            break;
        }
        let bytes = wire.take_exactly(size).await;
        let _ = wire.take_exactly(2).await;
        let arrived = Instant::now();
        sse.extend_from_slice(&bytes);
        // Every complete event the chunk completed is stamped with this read.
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
                let document: serde_json::Value =
                    serde_json::from_str(data).expect("an SSE chunk is a JSON document");
                if let Some(choices) = document["choices"].as_array()
                    && let Some(choice) = choices.first()
                    && let Some(delta) = choice["delta"]["content"].as_str()
                    && !delta.is_empty()
                {
                    first_at.get_or_insert(arrived);
                    last_at = Some(arrived);
                    text.push_str(delta);
                    deltas += 1;
                }
                if let Some(count) = document["usage"]["completion_tokens"].as_u64() {
                    tokens = u32::try_from(count).expect("a token count");
                }
            }
        }
    }
    let first_at = first_at.expect("the stream carried no content delta");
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
    }
}

/// The server state's handle for one arm's engine.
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
            level: "warn".to_owned(),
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

/// The speculation counters of one arm, as the engine published them.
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

/// One speculation counter, or zero before the engine has published it.
fn metric(metrics: &HashMap<String, f64>, key: &str) -> f64 {
    *metrics.get(key).unwrap_or(&0.0)
}

/// One counter's change between two snapshots: the timed samples' own count,
/// with the discarded warm-up request removed.
fn metric_delta(after: &HashMap<String, f64>, before: &HashMap<String, f64>, key: &str) -> f64 {
    metric(after, key) - metric(before, key)
}

/// A draft-position counter's key (`pos1`..`pos8`), tested or accepted.
fn position_key(position: usize, kind: &str) -> String {
    format!("inferno_gpu_local_spec_pos{position}_{kind}")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_drafted_arms_serve_the_control_text_and_the_window_reports_their_walls() {
    if !shard_load_enabled() {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1 to copy the ~52 GB the four ranks read");
        return;
    }
    let Some(directory) = checkpoint() else {
        return;
    };
    // `INFERNO_TEST_LOG=debug` turns the engine's per-round telemetry on for a
    // diagnostic window (`tracing::debug!` in `serve_request`'s drafted loop);
    // unset keeps the harness quiet at `warn`.
    let _ = inferno_server::telemetry::init(&LogConfig {
        level: std::env::var("INFERNO_TEST_LOG").unwrap_or_else(|_| "warn".to_owned()),
        format: LogFormat::Pretty,
    });
    let tokenizer = Arc::new(
        Tokenizer::from_model_directory(&directory).expect("the checkpoint's tokenizer loads"),
    );
    let prompts = selected_prompts(&tokenizer);
    let table = selected_arms();
    // The control's answer per prompt (its text and its token count): every
    // arm must reproduce both.
    let mut control: HashMap<&'static str, (String, u32)> = HashMap::new();

    for (label, speculation) in table {
        let running = start(&directory, &tokenizer, speculation).await;
        eprintln!(
            "=== arm: {label} (load {}) ready at {:.1} s",
            load_average(),
            Instant::now().elapsed().as_secs_f64()
        );
        for prompt in &prompts {
            let body = serde_json::json!({
                "model": "qwen3.8-flash-next-nvfp4",
                "messages": [{"role": "user", "content": prompt.content}],
                "max_tokens": prompt.max_tokens,
                "temperature": 0.0,
                "stream": true,
                "stream_options": {"include_usage": true},
                "enable_thinking": false,
            });
            // One warm-up the arm throws away: a short burst is dominated by
            // the expert pool's cold fetches.
            let warm = stream_one(running.address, body.clone()).await;
            if speculation.enabled {
                assert!(
                    !warm.text.is_empty(),
                    "{label} / {}: the warm-up produced no text",
                    prompt.name
                );
            }
            // The timed samples' own counters: the warm-up above is excluded.
            let before_samples = speculation_metrics(&running.engine);
            let mut samples: Vec<Sample> = Vec::with_capacity(SAMPLES);
            for _ in 0..SAMPLES {
                let sample = stream_one(running.address, body.clone()).await;
                match control.get(prompt.name) {
                    Some((text, tokens)) => {
                        assert_eq!(
                            &sample.text, text,
                            "{label} / {}: the arm's text is not the control's",
                            prompt.name
                        );
                        assert_eq!(
                            sample.tokens, *tokens,
                            "{label} / {}: the arm's token count differs",
                            prompt.name
                        );
                    }
                    None => {
                        // The exact stream every other arm must reproduce: the
                        // offline suffix/loop evaluators run over these ids.
                        let ids = tokenizer
                            .encode(&sample.text)
                            .expect("the control text re-encodes");
                        eprintln!("  control {} text: {:?}", prompt.name, sample.text);
                        eprintln!(
                            "  control {} ids ({}): {}",
                            prompt.name,
                            ids.len(),
                            ids.iter()
                                .map(u32::to_string)
                                .collect::<Vec<String>>()
                                .join(",")
                        );
                        control.insert(prompt.name, (sample.text.clone(), sample.tokens));
                    }
                }
                samples.push(sample);
            }
            let after_samples = speculation_metrics(&running.engine);
            let tokens = samples[0].tokens;
            let ttft = median(samples.iter().map(|s| s.ttft_ms).collect());
            let tpot = median(samples.iter().map(|s| s.tpot_ms).collect());
            let decode = median(samples.iter().map(|s| s.decode_tps).collect());
            eprintln!(
                "  {label:<17} {:>10} ({tokens:>2} tok): TTFT {ttft:>7.1} ms  TPOT {tpot:>6.1} ms  \
                 decode {decode:>6.2} tok/s  (load {})",
                prompt.name,
                load_average(),
            );
            let rounds = metric_delta(
                &after_samples,
                &before_samples,
                "inferno_gpu_local_spec_rounds",
            );
            if rounds > 0.0 {
                let drafts = metric_delta(
                    &after_samples,
                    &before_samples,
                    "inferno_gpu_local_spec_drafts",
                );
                let accepted = metric_delta(
                    &after_samples,
                    &before_samples,
                    "inferno_gpu_local_spec_accepted",
                );
                let emitted = metric_delta(
                    &after_samples,
                    &before_samples,
                    "inferno_gpu_local_spec_emitted",
                );
                // The published depth is already a mean over all rounds, not a
                // sum: differencing it cannot give the timed samples' mean, so
                // the mean drafts a round is the drafts total over the round
                // count (the same ratio the engine publishes arm-wide).
                let depth = drafts / rounds;
                let refills = metric_delta(
                    &after_samples,
                    &before_samples,
                    "inferno_gpu_local_spec_refills",
                );
                let refill_ms = metric_delta(
                    &after_samples,
                    &before_samples,
                    "inferno_gpu_local_spec_refill_ns",
                ) / 1e6;
                let draft_ms = metric_delta(
                    &after_samples,
                    &before_samples,
                    "inferno_gpu_local_spec_draft_ns",
                ) / 1e6;
                let verify_ms = metric_delta(
                    &after_samples,
                    &before_samples,
                    "inferno_gpu_local_spec_verify_ns",
                ) / 1e6;
                let prefill_ms = metric_delta(
                    &after_samples,
                    &before_samples,
                    "inferno_gpu_local_spec_draft_prefill_ns",
                ) / 1e6;
                let suffix_rounds = metric_delta(
                    &after_samples,
                    &before_samples,
                    "inferno_gpu_local_spec_suffix_rounds",
                );
                // The per-depth round histogram: which depth the chooser picked
                // on every round of this prompt's timed samples.
                let mut depths = String::new();
                for depth in 1..=MAX_DRAFTS {
                    let count = metric_delta(
                        &after_samples,
                        &before_samples,
                        &format!("inferno_gpu_local_spec_rounds_k{depth}"),
                    );
                    if count > 0.0 {
                        depths.push_str(&format!(" k{depth}={count:.0}"));
                    }
                }
                let plain_rounds = metric_delta(
                    &after_samples,
                    &before_samples,
                    "inferno_gpu_local_spec_rounds_k0",
                );
                if plain_rounds > 0.0 {
                    depths.push_str(&format!(" k0={plain_rounds:.0}"));
                }
                let rounds_per_request = rounds / SAMPLES as f64;
                let streamed_tokens = f64::from(tokens.saturating_sub(1));
                let t_stream = streamed_tokens / rounds_per_request;
                let t_count = emitted / rounds;
                let round_ms = tpot * t_stream;
                let mut positions = String::new();
                let mut chain = 0.0;
                let mut reach = 1.0;
                for position in 1..=MAX_DRAFTS {
                    let tested = metric_delta(
                        &after_samples,
                        &before_samples,
                        &position_key(position, "tested"),
                    );
                    let agreed = metric_delta(
                        &after_samples,
                        &before_samples,
                        &position_key(position, "accepted"),
                    );
                    if tested > 0.0 {
                        let p = agreed / tested;
                        positions.push_str(&format!(" p{position}={agreed:.0}/{tested:.0}={p:.3}"));
                        reach *= p;
                        chain += reach;
                    }
                }
                eprintln!(
                    "  {label} {} timed counters: rounds {rounds:.0} ({rounds_per_request:.2}/req), \
                     drafts {drafts:.0}, accepted {accepted:.0}, emitted {emitted:.0}, \
                     accept {:.3}, depth {:.2}, T_stream {t_stream:.3}, T_count {t_count:.3}, \
                     T_model {:.3}, round {round_ms:.2} ms, draft/rd {:.2} ms, verify/rd {:.2} ms, \
                     refills {refills:.0} ({:.3} ms), draft prefill {prefill_ms:.1} ms, \
                     suffix rounds {suffix_rounds:.0}/{rounds:.0}; depth rounds{depths}; \
                     positions{positions}",
                    prompt.name,
                    if drafts > 0.0 { accepted / drafts } else { 0.0 },
                    depth,
                    1.0 + chain,
                    draft_ms / rounds,
                    verify_ms / rounds,
                    if refills > 0.0 {
                        refill_ms / refills
                    } else {
                        0.0
                    },
                );
            }
        }
        let metrics = speculation_metrics(&running.engine);
        if !metrics.is_empty() {
            eprintln!(
                "  {label} counters: rounds {:.0}, drafts {:.0}, accepted {:.0}, emitted {:.0}, \
                 acceptance {:.3}, ids/round {:.2}, depth {:.2}, refills {:.0} ({:.3} ms), \
                 verify {:.1} ms, draft {:.1} ms, draft prefill {:.1} ms",
                metrics["inferno_gpu_local_spec_rounds"],
                metrics["inferno_gpu_local_spec_drafts"],
                metrics["inferno_gpu_local_spec_accepted"],
                metrics["inferno_gpu_local_spec_emitted"],
                metrics["inferno_gpu_local_spec_acceptance"],
                metrics["inferno_gpu_local_spec_tokens_per_round"],
                metrics["inferno_gpu_local_spec_depth"],
                metrics["inferno_gpu_local_spec_refills"],
                metrics["inferno_gpu_local_spec_refill_ms"],
                metrics["inferno_gpu_local_spec_verify_ns"] / 1e6,
                metrics["inferno_gpu_local_spec_draft_ns"] / 1e6,
                metrics["inferno_gpu_local_spec_draft_prefill_ns"] / 1e6,
            );
        }
        running.stop().await;
    }
    eprintln!(
        "window closed (load {}); a window's ratios are quotable and its absolute rate is not \
         (rule 16)",
        load_average()
    );
}
