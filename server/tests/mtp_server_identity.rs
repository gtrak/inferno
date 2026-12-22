//! **The drafted decode loop's identity gate, driven through the server**
//! (SRV-6, `PLAN-production-server-2026-12-18.md` §6 gate 2).
//!
//! **What it asserts.** A greedy `/v1/chat/completions` stream with speculation
//! on (`[speculation] enabled = true, k = 2, adaptive = true, drafter = auto,
//! suffix_depth = 4`) is the unassisted stream **id for id**, on prompt A,
//! prompt B and a structured (repeated-JSON) prompt:
//!
//! * at the engine boundary — the [`EngineToken`] ids of the two arms are
//!   equal, token for token, and every token arrives as its own `EngineToken`
//!   (`FIRST` on the first, `FINAL` on the last, never `ERROR`);
//! * over HTTP — the SSE text, the content delta count and
//!   `usage.completion_tokens` are equal, and the delta count is exactly the
//!   number of emitted tokens that decode to text: **per-token emission, not
//!   one delta a round**;
//! * on the published trace's raw prompt A the assisted chain is the recorded
//!   `279, 2614, 10895, 11, 321, 3019, 25522, 1518`.
//!
//! **Non-vacuity.** An assisted stream that equals the control because the
//! engine silently ran unassisted would pass every equality above, so the arm
//! with speculation on also asserts that the engine's own counters moved:
//! `inferno_gpu_local_spec_rounds > 0`, drafts were proposed and accepted, and
//! the prompt's draft KV was filled (`spec_draft_prefill_ns > 0`). The arm with
//! speculation off asserts `spec_rounds == 0` — the default configuration is the
//! decode loop it always was.
//!
//! **Cost.** Two engines, loaded one after the other from the 132 GB
//! checkpoint (layer split, 4,096-token context, 52 GB into four cards each).
//! Behind `INFERNO_SHARD_LOAD=1` and `INFERNO_MODEL_DIR`, and it must run alone
//! under `tools/gpu-lock.sh`:
//!
//! ```text
//! tools/gpu-lock.sh env INFERNO_SHARD_LOAD=1 \
//!     INFERNO_MODEL_DIR=$HOME/models/qwen38-flash-next-nvfp4 \
//!     cargo test --release -p inferno-server --test mtp_server_identity -- --nocapture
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
use inferno_server::engine::{
    Engine, EngineToken, GenerateRequest, LocalConfig, LocalEngine, TOKEN_CHANNEL_DEPTH, Warmup,
};
use inferno_server::server::{AppState, Server};
use inferno_server::template::{ChatTemplate, RenderContext};
use inferno_server::tokenizer::Tokenizer;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::mpsc::error::TryRecvError;
use tokio::sync::{mpsc, oneshot};

/// Context the plan is made for: the same 4,096 the real-checkpoint gates use.
const CONTEXT_TOKENS: u32 = 4_096;

/// Prompt A: the published trace's first sixteen ids.
const PROMPT_A: [u32; 16] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
];

/// Prompt B: ids 20..36 of the same trace (the prose prompt the MTP gates use).
const PROMPT_B: [u32; 16] = [
    1328, 30800, 11, 2814, 47675, 25605, 11, 321, 60445, 55404, 11, 27224, 11, 321, 30246, 303,
];

/// Prompt A's recorded greedy continuation (`host/tests/real_ep.rs`).
const EXPECTED_A: [u32; 8] = [279, 2614, 10895, 11, 321, 3019, 25522, 1518];

/// The structured prompt: three JSON records with the same keys and a request
/// for the fourth, which is the repetition a suffix drafter exists for.
const STRUCTURED: &str = "Record each ledger row as one JSON object with exactly these keys: \
\"date\", \"vendor\", \"amount\", \"currency\", \"status\". Already recorded:\n\
{\"date\":\"2024-01-15\",\"vendor\":\"Acme Corp\",\"amount\":1200.00,\"currency\":\"EUR\",\"status\":\"open\"}\n\
{\"date\":\"2024-01-16\",\"vendor\":\"Globex Ltd\",\"amount\":840.50,\"currency\":\"EUR\",\"status\":\"open\"}\n\
{\"date\":\"2024-01-17\",\"vendor\":\"Initech GmbH\",\"amount\":2310.75,\"currency\":\"EUR\",\"status\":\"open\"}\n\
Record row 4: 2024-01-18, Contoso Inc, 1550.25. Answer with the JSON object and nothing else.";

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

/// One prompt of the gate: its name, the user turn the chat surface renders,
/// and the ids the engine is driven with directly.
struct Prompt {
    name: &'static str,
    content: String,
    /// Tokenized from the same messages through the checkpoint's own template
    /// and tokenizer, so the direct request is the HTTP request's prompt.
    ids: Vec<u32>,
    max_tokens: u32,
}

/// The three prompts, with their prompt ids taken from the same template and
/// tokenizer the server uses (`api::chat::build_plan`).
fn prompts(directory: &std::path::Path, tokenizer: &Tokenizer) -> Vec<Prompt> {
    let template = ChatTemplate::from_file(directory.join("chat_template.jinja"))
        .expect("the checkpoint's chat template loads");
    let raw = [
        ("A", tokenizer.decode(&PROMPT_A), 24_u32),
        ("B", tokenizer.decode(&PROMPT_B), 24),
        ("structured", STRUCTURED.to_owned(), 32),
    ];
    raw.into_iter()
        .map(|(name, content, max_tokens)| {
            let messages = serde_json::json!([{"role": "user", "content": content}]);
            let text = template
                .render(&RenderContext {
                    messages: &messages,
                    tools: None,
                    add_generation_prompt: true,
                    enable_thinking: Some(false),
                })
                .expect("the chat template renders");
            let ids = tokenizer.encode(&text).expect("the prompt tokenizes");
            Prompt {
                name,
                content,
                ids,
                max_tokens,
            }
        })
        .collect()
}

/// The chat request body for one prompt, greedy, streaming, with usage.
fn chat_body(prompt: &Prompt) -> serde_json::Value {
    serde_json::json!({
        "model": "qwen3.8-flash-next-nvfp4",
        "messages": [{"role": "user", "content": prompt.content}],
        "max_tokens": prompt.max_tokens,
        "temperature": 0.0,
        "stream": true,
        "stream_options": {"include_usage": true},
        "enable_thinking": false,
    })
}

/// One arm's answers.
struct Arm {
    /// Per prompt, in the order of [`prompts`]: the ids the engine emitted and
    /// the SSE stream the chat surface produced from the same prompt.
    prompts: Vec<PromptAnswer>,
    /// The raw trace prompts A and B (no template): the engine's ids.
    raw: Vec<Vec<u32>>,
    /// The engine's own metrics document after the arm's requests.
    metrics: serde_json::Value,
}

struct PromptAnswer {
    /// The `EngineToken` ids of the greedy run.
    ids: Vec<u32>,
    /// The SSE content text.
    text: String,
    /// How many `delta.content` events carried text.
    deltas: usize,
    /// The `usage` block the stream reported.
    usage: serde_json::Value,
    /// The `finish_reason` the stream reported.
    finish: Option<String>,
}

/// The answer of a raw HTTP request.
struct Response {
    status: u16,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

/// A running server plus the handles a test needs to stop it.
struct Harness {
    address: SocketAddr,
    shutdown: Option<oneshot::Sender<()>>,
    task: Option<tokio::task::JoinHandle<()>>,
    state: Arc<AppState>,
    engine: Arc<LocalEngine>,
}

impl Harness {
    /// Starts the server over a fresh [`LocalEngine`] with `speculation`.
    async fn start(
        directory: &std::path::Path,
        tokenizer: &Arc<Tokenizer>,
        speculation: SpeculationConfig,
    ) -> Self {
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
        eprintln!("arm ready after {:.1} s", started.elapsed().as_secs_f64());
        Self {
            address,
            shutdown: Some(shutdown),
            task: Some(task),
            state,
            engine,
        }
    }

    /// Stops the server and the engine, so the four cards are free for the
    /// next arm.
    async fn stop(mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        if let Some(task) = self.task.take() {
            let _ = task.await;
        }
        self.engine.shutdown();
        drop(self.state);
        assert!(!self.engine.ready(), "a shut-down engine is not ready");
    }
}

/// The SSE answer of one chat completion: the text the deltas carried, how
/// many of them carried text, the usage block and the finish reason.
fn parse_sse(response: &Response) -> PromptAnswer {
    assert_eq!(
        response.status,
        200,
        "{}",
        String::from_utf8_lossy(&response.body)
    );
    assert!(
        response
            .headers
            .get("content-type")
            .is_some_and(|value| value.starts_with("text/event-stream")),
        "the chat stream is not an SSE response: {:?}",
        response.headers
    );
    let body = String::from_utf8_lossy(&response.body);
    let mut text = String::new();
    let mut deltas = 0usize;
    let mut usage = serde_json::Value::Null;
    let mut finish: Option<String> = None;
    for line in body.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data.trim() == "[DONE]" {
            break;
        }
        let document: serde_json::Value =
            serde_json::from_str(data).expect("an SSE chunk is a JSON document");
        if let Some(choices) = document["choices"].as_array()
            && let Some(choice) = choices.first()
        {
            if let Some(delta) = choice["delta"]["content"].as_str()
                && !delta.is_empty()
            {
                assert!(
                    choice["delta"]["role"].is_null(),
                    "a text delta must not repeat the role: {document}"
                );
                text.push_str(delta);
                deltas += 1;
            }
            if let Some(reason) = choice["finish_reason"].as_str() {
                finish = Some(reason.to_owned());
            }
        }
        if !document["usage"].is_null() {
            usage = document["usage"].clone();
        }
    }
    PromptAnswer {
        ids: Vec::new(),
        text,
        deltas,
        usage,
        finish,
    }
}

/// One greedy chat completion over HTTP, streaming.
async fn chat_stream(address: SocketAddr, body: serde_json::Value) -> PromptAnswer {
    let response = request(address, "POST", "/v1/chat/completions", Some(body)).await;
    parse_sse(&response)
}

/// The ids a greedy request emits at the engine boundary, with the flags the
/// sink promised: `FIRST` on the first token, `FINAL` on the last, never
/// `ERROR`, and one id a token.
async fn direct(
    engine: &Arc<LocalEngine>,
    req_id: u64,
    prompt: &[u32],
    max_tokens: u32,
) -> Vec<u32> {
    let engine = Arc::clone(engine);
    let prompt = prompt.to_vec();
    tokio::task::spawn_blocking(move || {
        let (sink, mut receiver) = mpsc::channel::<EngineToken>(TOKEN_CHANNEL_DEPTH);
        let request = GenerateRequest {
            prompt_tokens: prompt,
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
            session_id: None,
            cache_key: None,
            sink,
        };
        engine
            .submit(req_id, request)
            .expect("the engine accepts the request");
        let deadline = Instant::now() + Duration::from_secs(900);
        let mut ids: Vec<u32> = Vec::new();
        loop {
            match receiver.try_recv() {
                Ok(token) => {
                    assert!(!token.is_error(), "an error token arrived: {token:?}");
                    if ids.is_empty() {
                        assert!(token.is_first(), "the first token carries FIRST: {token:?}");
                    } else {
                        assert!(
                            !token.is_first(),
                            "only the first token carries FIRST: {token:?}"
                        );
                    }
                    ids.push(token.id);
                    if token.is_final() {
                        break ids;
                    }
                }
                Err(TryRecvError::Empty) => {
                    assert!(
                        Instant::now() < deadline,
                        "the direct request emitted no end: {ids:?}"
                    );
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(TryRecvError::Disconnected) => {
                    panic!("the sink closed with no final token: {ids:?}")
                }
            }
        }
    })
    .await
    .expect("the direct request's thread")
}

/// Runs one arm: the three templated prompts (direct + HTTP) and the two raw
/// trace prompts (direct).
async fn run_arm(
    directory: &std::path::Path,
    tokenizer: &Arc<Tokenizer>,
    prompts: &[Prompt],
    speculation: SpeculationConfig,
    label: &str,
    req_base: u64,
) -> Arm {
    let harness = Harness::start(directory, tokenizer, speculation).await;
    let mut answers: Vec<PromptAnswer> = Vec::with_capacity(prompts.len());
    for (index, prompt) in prompts.iter().enumerate() {
        eprintln!(
            "[{label}] prompt {}: {} tokens",
            prompt.name,
            prompt.ids.len()
        );
        let ids = direct(
            &harness.engine,
            req_base + index as u64,
            &prompt.ids,
            prompt.max_tokens,
        )
        .await;
        let http = chat_stream(harness.address, chat_body(prompt)).await;
        eprintln!(
            "[{label}] prompt {}: {} ids, {} deltas, {:.1} s",
            prompt.name,
            ids.len(),
            http.deltas,
            Instant::now().elapsed().as_secs_f64()
        );
        answers.push(PromptAnswer { ids, ..http });
    }
    // The raw trace prompts: no template, the recorded chain's own ids.
    let mut raw: Vec<Vec<u32>> = Vec::with_capacity(2);
    for (index, prompt) in [&PROMPT_A[..], &PROMPT_B[..]].iter().enumerate() {
        raw.push(
            direct(
                &harness.engine,
                req_base + 100 + index as u64,
                prompt,
                EXPECTED_A.len() as u32,
            )
            .await,
        );
    }
    let metrics: serde_json::Value =
        serde_json::from_str(&harness.engine.metrics_json()).expect("the metrics are JSON");
    harness.stop().await;
    Arm {
        prompts: answers,
        raw,
        metrics,
    }
}

/// The tokenizer's own decode of `ids`, as the transport builds it: one
/// `decode_delta` a token, and how many of those steps produced text.
fn decoded_deltas(tokenizer: &Tokenizer, ids: &[u32]) -> (String, usize) {
    let mut text = String::new();
    let mut emitted = 0usize;
    let mut deltas = 0usize;
    for index in 0..ids.len() {
        let delta = tokenizer.decode_delta(&ids[..=index], &mut emitted);
        if !delta.is_empty() {
            text.push_str(&delta);
            deltas += 1;
        }
    }
    (text, deltas)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_assisted_greedy_chat_stream_is_the_unassisted_stream_id_for_id() {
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
    let tokenizer = Arc::new(
        Tokenizer::from_model_directory(&directory).expect("the checkpoint's tokenizer loads"),
    );
    let prompts = prompts(&directory, &tokenizer);
    let eos: Vec<u32> = tokenizer.eos_token_id().into_iter().collect();

    // The two arms. Off is the default configuration — the decode loop before
    // this change, byte for byte. On is the gate's: k = 2, adaptive, the
    // portfolio's own priority order (suffix, then the module, then plain).
    let off = SpeculationConfig::default();
    let on = SpeculationConfig {
        enabled: true,
        k: 2,
        adaptive: true,
        drafter: DrafterChoice::Auto,
        suffix_depth: 4,
        suffix_min_match: 3,
    };
    let control = run_arm(&directory, &tokenizer, &prompts, off, "off", 1).await;
    let assisted = run_arm(&directory, &tokenizer, &prompts, on, "on", 1_000).await;

    // 1. **The default is the unassisted loop**: no round ran.
    assert_eq!(
        control.metrics["inferno_gpu_local_spec_rounds"], 0,
        "the default configuration ran speculative rounds: {}",
        control.metrics
    );

    // 2. **Non-vacuity**: the assisted arm drafted, accepted and filled the
    //    draft module's KV — an arm that silently ran unassisted would pass
    //    every equality below.
    let rounds = assisted.metrics["inferno_gpu_local_spec_rounds"]
        .as_u64()
        .expect("a round count");
    let emitted = assisted.metrics["inferno_gpu_local_spec_emitted"]
        .as_u64()
        .expect("an emitted count");
    let accepted = assisted.metrics["inferno_gpu_local_spec_accepted"]
        .as_u64()
        .expect("an accepted count");
    eprintln!(
        "assisted arm: {rounds} rounds, {emitted} ids emitted, {accepted} drafts accepted, \
         acceptance {:.3}, {:.2} ids a round, mean depth {:.2}, refills {} at {:.3} ms, \
         draft prefill {:.1} ms, verify {:.1} ms, draft {:.1} ms",
        assisted.metrics["inferno_gpu_local_spec_acceptance"]
            .as_f64()
            .expect("a ratio"),
        assisted.metrics["inferno_gpu_local_spec_tokens_per_round"]
            .as_f64()
            .expect("a ratio"),
        assisted.metrics["inferno_gpu_local_spec_depth"]
            .as_f64()
            .expect("a ratio"),
        assisted.metrics["inferno_gpu_local_spec_refills"],
        assisted.metrics["inferno_gpu_local_spec_refill_ms"]
            .as_f64()
            .expect("a ratio"),
        assisted.metrics["inferno_gpu_local_spec_draft_prefill_ns"]
            .as_f64()
            .expect("nanoseconds")
            / 1e6,
        assisted.metrics["inferno_gpu_local_spec_verify_ns"]
            .as_f64()
            .expect("nanoseconds")
            / 1e6,
        assisted.metrics["inferno_gpu_local_spec_draft_ns"]
            .as_f64()
            .expect("nanoseconds")
            / 1e6,
    );
    assert!(rounds > 0, "the assisted arm ran no drafted round");
    assert!(
        accepted > 0,
        "no draft was ever accepted: the loop was vacuous"
    );
    assert!(
        emitted > rounds,
        "every round emitted one id: no round accepted a draft ({emitted} ids over {rounds} rounds)"
    );
    assert!(
        assisted.metrics["inferno_gpu_local_spec_draft_prefill_ns"]
            .as_u64()
            .expect("nanoseconds")
            > 0,
        "the draft module's KV was never filled over a prompt"
    );
    assert!(
        !assisted.metrics["inferno_gpu_local_spec_acceptance"]
            .as_f64()
            .expect("a ratio")
            .is_nan(),
        "an acceptance of NaN",
    );

    // 3. **The identity, id for id, at the engine boundary**, and the SSE
    //    stream the transport made of the same prompt.
    for (index, prompt) in prompts.iter().enumerate() {
        let control_answer = &control.prompts[index];
        let assisted_answer = &assisted.prompts[index];
        assert_eq!(
            assisted_answer.ids, control_answer.ids,
            "prompt {}: the assisted ids are not the unassisted ids",
            prompt.name
        );
        assert_eq!(
            assisted_answer.text, control_answer.text,
            "prompt {}: the assisted SSE text is not the unassisted text",
            prompt.name
        );
        assert_eq!(
            assisted_answer.deltas, control_answer.deltas,
            "prompt {}: the two arms streamed a different number of deltas",
            prompt.name
        );
        assert_eq!(
            assisted_answer.finish, control_answer.finish,
            "prompt {}: the two arms finished for different reasons",
            prompt.name
        );
        // **Per-token emission.** The transport streams one delta a token that
        // produces text: the delta count is the tokenizer's own count over the
        // emitted ids, never one delta a round.
        let visible: Vec<u32> = control_answer
            .ids
            .iter()
            .take_while(|id| !eos.contains(id))
            .copied()
            .collect();
        let (expected_text, expected_deltas) = decoded_deltas(&tokenizer, &visible);
        assert_eq!(
            assisted_answer.deltas,
            expected_deltas,
            "prompt {}: {} deltas for {} tokens that decode to text ({} tokens emitted): the \
             stream is not one delta a token",
            prompt.name,
            assisted_answer.deltas,
            expected_deltas,
            visible.len()
        );
        assert_eq!(
            assisted_answer.text, expected_text,
            "prompt {}: the streamed text is not the emitted ids' text",
            prompt.name
        );
        assert_eq!(
            assisted_answer.usage["completion_tokens"],
            visible.len() as u64,
            "prompt {}: usage.completion_tokens is not the tokens emitted",
            prompt.name
        );
        assert_eq!(
            assisted_answer.usage, control_answer.usage,
            "prompt {}: the two arms reported different usage",
            prompt.name
        );
        eprintln!(
            "prompt {}: {} tokens, {} deltas, {:.80}",
            prompt.name,
            visible.len(),
            assisted_answer.deltas,
            assisted_answer.text
        );
    }

    // 4. **The recorded greedy chain** on the published trace's raw prompt A
    //    and B: the assisted arm is the chain the other real-checkpoint gates
    //    record, and the two arms agree.
    assert_eq!(
        control.raw[0], EXPECTED_A,
        "the control arm is not the recorded greedy chain of prompt A"
    );
    assert_eq!(
        assisted.raw[0], EXPECTED_A,
        "the assisted arm is not the recorded greedy chain of prompt A"
    );
    assert_eq!(
        assisted.raw[1], control.raw[1],
        "prompt B: the assisted raw ids are not the unassisted ids"
    );
    eprintln!(
        "raw prompt A: {:?}; raw prompt B: {:?}",
        assisted.raw[0], assisted.raw[1]
    );
}

/// Issues one request against `address`, with `Connection: close` so a whole
/// SSE response can be read to its end.
async fn request(
    address: SocketAddr,
    method: &str,
    path: &str,
    body: Option<serde_json::Value>,
) -> Response {
    let mut stream = TcpStream::connect(address).await.expect("connects");
    let payload = body.map(|body| body.to_string()).unwrap_or_default();
    let mut head = format!("{method} {path} HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\n");
    if !payload.is_empty() {
        head.push_str("Content-Type: application/json\r\n");
        head.push_str(&format!("Content-Length: {}\r\n", payload.len()));
    }
    head.push_str("\r\n");
    stream
        .write_all(head.as_bytes())
        .await
        .expect("writes the head");
    if !payload.is_empty() {
        stream
            .write_all(payload.as_bytes())
            .await
            .expect("writes the body");
    }
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .await
        .expect("the response is readable");
    parse_response(&raw)
}

/// Offset of `needle` in `haystack`.
fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// Parses a raw HTTP/1.1 response, de-chunking the body.
fn parse_response(raw: &[u8]) -> Response {
    let separator = find(raw, b"\r\n\r\n").expect("the response has a header block");
    let head = std::str::from_utf8(&raw[..separator]).expect("the head is UTF-8");
    let mut lines = head.split("\r\n");
    let status_line = lines.next().expect("a status line");
    let status = status_line
        .split_whitespace()
        .nth(1)
        .expect("the status code is the second token")
        .parse()
        .expect("the status code is a number");
    let mut headers = HashMap::new();
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_owned());
        }
    }
    let body = &raw[separator + 4..];
    let body = match headers.get("transfer-encoding").map(String::as_str) {
        Some("chunked") => decode_chunked(body),
        _ => body.to_vec(),
    };
    Response {
        status,
        headers,
        body,
    }
}

/// Decodes a chunked body.
fn decode_chunked(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut cursor = 0;
    while cursor < raw.len() {
        let Some(line_end) = find(&raw[cursor..], b"\r\n") else {
            break;
        };
        let size_line = std::str::from_utf8(&raw[cursor..cursor + line_end]).expect("size line");
        let size_field = size_line.split(';').next().expect("size field").trim();
        let size = usize::from_str_radix(size_field, 16).expect("chunk size is hex");
        cursor += line_end + 2;
        if size == 0 {
            break;
        }
        out.extend_from_slice(&raw[cursor..cursor + size]);
        cursor += size + 2;
    }
    out
}
