//! **A like-for-like served decode comparison against basalt's own bench
//! fixtures** (W21-LIKEFORLIKE).
//!
//! **Why this harness exists.** The served tables so far
//! (`mtp_server_throughput.rs`) measure *our* prompts: two 16-token fragments
//! of the published trace and a 32-token ledger-row prompt with 24/24/32-token
//! greedy replies. Basalt's bench (`src/program/bench_main.cpp`, `kDecode[]`)
//! measures three of its own: `conv.ids` (38 ids, 1,200 new tokens, T 0.6),
//! `struct.ids` (98 ids, up to 8,192 new tokens, greedy — 7,230 generated in
//! basalt's runs) and `prose.ids` (19 ids, 1,200 new tokens, T 0.6), all at
//! `top_p 0.95 top_k 20`. Those ids are **already chat-templated** with
//! thinking off and the generation prompt, so this harness feeds them to the
//! engine's prompt tokens **directly**: no tokenizer, no chat template, no
//! HTTP — the same level basalt's bench calls its engine at
//! (`eng.request(keys, max_new, ids, done)`).
//!
//! **What it measures.** The engine's own decode phase, exactly as the
//! transport would serve it: `submit` with `prompt_tokens` = the fixture's
//! ids, then every [`EngineToken`] the sink delivers is stamped as it arrives.
//! `TTFT` is the wall from submitting to the first token; the decode phase is
//! the gap from the first token to the last counted one, and the rate is
//! `(tokens - 1) / gap`. Under a uniform step that is basalt's own number:
//! basalt reports `generated / decode_ms`, where its `decode_ms` pays the
//! first token's step as well, so both reduce to `1 / step`.
//!
//! **What it gates.** Sampled conv/prose run with a fixed seed
//! (`INFERNO_SAMPLED_SEED`, default 42 — basalt's `--seed 42`), so the
//! drafted loop runs the comparing rule and the assisted stream must be the
//! unassisted stream id for id; the harness prints both and reports the
//! comparison. The assisted arms must move the speculation counters and the
//! unassisted arm must not (non-vacuity).
//!
//! Run it alone, under the box lock, after a real `perfbench --samples 6`
//! warm-up:
//!
//! ```text
//! tools/gpu-lock.sh env INFERNO_SHARD_LOAD=1 \
//!     INFERNO_MODEL_DIR=$HOME/models/qwen38-flash-next-nvfp4 \
//!     cargo test --release -p inferno-server --test mtp_fixture_throughput -- --nocapture
//! ```
//!
//! `INFERNO_FIXTURE_DIR` names the directory holding `conv.ids`,
//! `struct.ids` and `prose.ids` (default: basalt's own `data/bench`).
//! `INFERNO_FIXTURE_ARMS` and `INFERNO_FIXTURE_ONLY` narrow the window to a
//! comma-separated arm or fixture list, so a second lock session can run what a
//! cut-off window did not reach.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use inferno_server::engine::drafter::{DrafterChoice, MAX_DRAFTS, SpeculationConfig};
use inferno_server::engine::{
    Engine, GenerateRequest, LocalConfig, LocalEngine, TOKEN_CHANNEL_DEPTH, Warmup,
};
use inferno_server::tokenizer::Tokenizer;
use tokio::sync::mpsc;

/// Context the plan is made for: basalt's own need for the longest fixture is
/// `struct`'s 98 prompt ids + 8,192 max new + 16 = 8,306 (its `kDefaultContext`
/// floor is 8,192), so 8,320 covers every fixture at basalt's lengths.
const CONTEXT_TOKENS: u32 = 8_320;

/// Where basalt keeps the fixture id lines, when the caller does not say.
const DEFAULT_FIXTURE_DIR: &str = "/home/gary/opt/basalt/git/data/bench";

/// The sampling every fixture asks for besides its temperature (basalt's
/// `sampling_keys`): `top_p=0.95 top_k=20` on all three, with the temperature
/// passed only when it is positive.
const TOP_P: f32 = 0.95;
const TOP_K: u32 = 20;

/// The seed both the sampled request and basalt's recorded run fix (`--seed
/// 42`): a request whose seed the client supplied runs the comparing rule, so
/// the assisted stream is the unassisted one.
const DEFAULT_SEED: u64 = 42;

/// Samples an arm: one warm-up the arm throws away, then six (rule 11).
const SAMPLES: usize = 6;

/// Prompt A of the served harness: the engine's own load warm-up.
const PROMPT_A: [u32; 16] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
];

/// One decode fixture from basalt's bench (`kDecode[]`).
#[derive(Clone, Copy)]
struct Fixture {
    /// The name basalt's result rows carry.
    name: &'static str,
    /// The id-line file in the fixture directory.
    file: &'static str,
    /// Basalt's `max_new` for this fixture.
    max_new: u32,
    /// Basalt's temperature: `0.0` is greedy (basalt omits the key, and its
    /// parser defaults to 0).
    temperature: f32,
}

/// The three decode fixtures, in run order: the two 1,200-token fixtures
/// first, the long one last so it runs on an engine the arm has warmed.
const FIXTURES: [Fixture; 3] = [
    Fixture {
        name: "conv",
        file: "conv.ids",
        max_new: 1_200,
        temperature: 0.6,
    },
    Fixture {
        name: "prose",
        file: "prose.ids",
        max_new: 1_200,
        temperature: 0.6,
    },
    Fixture {
        name: "struct",
        file: "struct.ids",
        max_new: 8_192,
        temperature: 0.0,
    },
];

/// A fixture long enough that one generation is the measurement: basalt's
/// `struct` produces 7,230 tokens a run, so the arm repeats it instead of
/// sampling six times.
const LONG_FIXTURE: u32 = 2_000;
/// Full generations the long fixture runs: the first is the arm's warm-up for
/// that prompt, the second is quoted (basalt runs `-r 2`).
const LONG_RUNS: usize = 2;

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

/// The directory holding the fixture id lines, or `None` when it is missing.
fn fixture_dir() -> Option<PathBuf> {
    let directory = std::env::var("INFERNO_FIXTURE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(DEFAULT_FIXTURE_DIR));
    if !directory.is_dir() {
        eprintln!(
            "SKIP: no fixture directory at {} (set INFERNO_FIXTURE_DIR)",
            directory.display()
        );
        return None;
    }
    Some(directory)
}

/// The machine's 1-minute load average, printed with every window.
fn load_average() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|text| text.split_whitespace().next().map(str::to_owned))
        .unwrap_or_else(|| "?".to_owned())
}

/// One fixture's prompt ids, read off its comma-separated line.
fn read_ids(directory: &Path, file: &str) -> Vec<u32> {
    let path = directory.join(file);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
    let ids: Vec<u32> = text
        .split(',')
        .map(str::trim)
        .filter(|field| !field.is_empty())
        .map(|field| {
            field
                .parse::<u32>()
                .unwrap_or_else(|error| panic!("{file}: {field:?} is not a token id: {error}"))
        })
        .collect();
    assert!(!ids.is_empty(), "{} carries no token ids", path.display());
    ids
}

/// The production drafter config: the suffix drafter with its corroboration
/// gate, else the module at its adaptive depth (up to `k`).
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

/// The depth-2 reference: the module at `k = 2` adaptive.
fn adaptive() -> SpeculationConfig {
    SpeculationConfig {
        enabled: true,
        k: 2,
        adaptive: true,
        drafter: DrafterChoice::Mtp,
        suffix_depth: 4,
        suffix_min_match: 3,
    }
}

/// The MTP window at basalt's `--spec 8` with **no suffix drafter** and a
/// fixed depth (W21-MTPWINDOW): the measurement arm for the draft head's own
/// per-position acceptance `p1..p8` and for the cost of a `k = 8` chain. The
/// suffix is off (`suffix_depth 0`), so every round runs the module and every
/// position is reached without a drafter selection between them.
fn mtp_window() -> SpeculationConfig {
    SpeculationConfig {
        enabled: true,
        k: 8,
        adaptive: false,
        drafter: DrafterChoice::Mtp,
        suffix_depth: 0,
        suffix_min_match: 3,
    }
}

/// One arm of the sweep: a label, the drafter config, whether the sampled
/// drafted loop is switched on for it, and whether every fixture is forced
/// greedy (the raw number), and whether the long fixture runs on it.
struct Arm {
    label: &'static str,
    speculation: SpeculationConfig,
    /// `INFERNO_SAMPLED_SPEC=1` for this arm: a sampled request with a narrow
    /// `top_k` may then run the drafted loop. False arms set `0` explicitly so
    /// they remain off controls under the production default-on switch.
    sampled_spec: bool,
    /// Force `temperature 0` on every fixture: the raw decode number.
    raw: bool,
    /// `struct` at basalt's sampling is greedy, so the raw arm and the
    /// basalt-sampling arm are the same request there: run it once.
    long: bool,
}

/// A fixed-depth MTP-only arm: `k` drafts, no suffix drafter, no adaptive
/// depth rule — the depth audit's direct measurement of what one window size
/// earns on a fixture (W21-DRAFTERROOT).
fn mtp_fixed(k: u32) -> SpeculationConfig {
    SpeculationConfig {
        enabled: true,
        k,
        adaptive: false,
        drafter: DrafterChoice::Mtp,
        suffix_depth: 0,
        suffix_min_match: 3,
    }
}

/// The fixed-depth arms `mtp1`..`mtp4`, appended to the table only when
/// `INFERNO_FIXTURE_DEPTH_SWEEP=1`: an ordinary window's arm list is unchanged.
fn depth_sweep_arms() -> Vec<Arm> {
    if !std::env::var("INFERNO_FIXTURE_DEPTH_SWEEP").is_ok_and(|value| value == "1") {
        return Vec::new();
    }
    [1u32, 2, 3, 4]
        .into_iter()
        .map(|k| Arm {
            label: match k {
                1 => "mtp1",
                2 => "mtp2",
                3 => "mtp3",
                _ => "mtp4",
            },
            speculation: mtp_fixed(k),
            sampled_spec: true,
            raw: false,
            long: false,
        })
        .collect()
}

fn arms() -> Vec<Arm> {
    let mut table = vec![
        Arm {
            label: "off/raw",
            speculation: SpeculationConfig::default(),
            sampled_spec: false,
            raw: true,
            long: true,
        },
        Arm {
            label: "off/sampled",
            speculation: SpeculationConfig::default(),
            sampled_spec: false,
            raw: false,
            long: false,
        },
        Arm {
            label: "auto",
            speculation: auto(),
            sampled_spec: true,
            raw: false,
            long: true,
        },
        Arm {
            label: "adaptive",
            speculation: adaptive(),
            sampled_spec: true,
            raw: false,
            long: true,
        },
        Arm {
            label: "mtp8",
            speculation: mtp_window(),
            sampled_spec: true,
            raw: false,
            long: true,
        },
    ];
    table.extend(depth_sweep_arms());
    table
}

/// The arms this window runs: `INFERNO_FIXTURE_ARMS` is a comma-separated list
/// of labels (default: every arm), so a second lock session can run only the
/// arm a cut-off window did not reach.
fn selected_arms() -> Vec<Arm> {
    let all = arms();
    let Ok(wanted) = std::env::var("INFERNO_FIXTURE_ARMS") else {
        return all;
    };
    let labels: Vec<&str> = wanted
        .split(',')
        .map(str::trim)
        .filter(|label| !label.is_empty())
        .collect();
    let picked: Vec<Arm> = all
        .into_iter()
        .filter(|arm| labels.contains(&arm.label))
        .collect();
    assert_eq!(
        picked.len(),
        labels.len(),
        "INFERNO_FIXTURE_ARMS names an arm this harness does not have: {wanted}"
    );
    picked
}

/// The fixtures this window runs: `INFERNO_FIXTURE_ONLY` is a comma-separated
/// fixture list (default: all three), for a short control run.
fn selected_fixtures() -> Vec<Fixture> {
    let all: Vec<Fixture> = FIXTURES.to_vec();
    let Ok(wanted) = std::env::var("INFERNO_FIXTURE_ONLY") else {
        return all;
    };
    let names: Vec<&str> = wanted
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .collect();
    let picked: Vec<Fixture> = all
        .into_iter()
        .filter(|fixture| names.contains(&fixture.name))
        .collect();
    assert_eq!(
        picked.len(),
        names.len(),
        "INFERNO_FIXTURE_ONLY names a fixture this harness does not have: {wanted}"
    );
    picked
}

/// One generation's measurement.
#[derive(Debug, Clone)]
struct Generated {
    /// The ids the request produced, counted the way the transport counts
    /// them: the stop token is not part of the reply.
    ids: Vec<u32>,
    /// Submit to the first token.
    ttft_ms: f64,
    /// First token to the last counted token.
    decode_ms: f64,
    /// `(tokens - 1) / decode_ms` — basalt's `generated / decode_ms` under a
    /// uniform step.
    tps: f64,
    /// Why the request ended (`stop`, `length`, `context`).
    finish: &'static str,
}

impl Generated {
    fn tokens(&self) -> usize {
        self.ids.len()
    }

    fn ms_per_token(&self) -> f64 {
        if self.ids.len() < 2 {
            0.0
        } else {
            self.decode_ms / (self.ids.len() - 1) as f64
        }
    }
}

/// FNV-1a over the produced ids: a stream fingerprint the arms can be
/// compared on without printing thousands of ids.
fn ids_fingerprint(ids: &[u32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for id in ids {
        hash ^= u64::from(*id);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// One request: the fixture's ids go to the engine as prompt tokens, and every
/// token the sink delivers is stamped as it arrives.
async fn generate(
    engine: &Arc<LocalEngine>,
    req_id: u64,
    prompt: &[u32],
    max_tokens: u32,
    temperature: f32,
    stop_token_ids: &[u32],
) -> Generated {
    let (sink, mut receiver) = mpsc::channel(TOKEN_CHANNEL_DEPTH);
    let request = GenerateRequest {
        prompt_tokens: prompt.to_vec(),
        max_tokens,
        temperature,
        top_p: TOP_P,
        top_k: TOP_K,
        min_p: 0.0,
        seed: DEFAULT_SEED,
        seed_given: true,
        stop_token_ids: stop_token_ids.to_vec(),
        stop_strings: Vec::new(),
        stream: true,
        priority: 0,
        session_id: None,
        cache_key: None,
        sink,
    };
    let submitted = Instant::now();
    engine
        .submit(req_id, request)
        .expect("the engine accepts the request");
    let mut ids: Vec<u32> = Vec::with_capacity(max_tokens as usize);
    let mut first_at: Option<Instant> = None;
    let mut last_at: Option<Instant> = None;
    let mut finish = "closed";
    loop {
        let Some(token) = receiver.recv().await else {
            break;
        };
        let now = Instant::now();
        assert!(
            !token.is_error(),
            "the request failed with code {}",
            token.error_code()
        );
        first_at.get_or_insert(now);
        last_at = Some(now);
        if stop_token_ids.contains(&token.id) {
            finish = "stop";
            break;
        }
        ids.push(token.id);
        if token.is_final() {
            // The budget's own last token is part of the reply.
            finish = "length";
            break;
        }
    }
    let first_at = first_at.expect("the engine produced no token");
    let last_at = last_at.expect("the engine produced no token");
    let decode_ms = last_at.duration_since(first_at).as_secs_f64() * 1000.0;
    let counted = ids.len().saturating_sub(1);
    let tps = if counted > 0 && decode_ms > 0.0 {
        counted as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    };
    Generated {
        ids,
        ttft_ms: first_at.duration_since(submitted).as_secs_f64() * 1000.0,
        decode_ms,
        tps,
        finish,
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

fn metric(metrics: &HashMap<String, f64>, key: &str) -> f64 {
    *metrics.get(key).unwrap_or(&0.0)
}

fn metric_delta(after: &HashMap<String, f64>, before: &HashMap<String, f64>, key: &str) -> f64 {
    metric(after, key) - metric(before, key)
}

fn position_key(position: usize, kind: &str) -> String {
    format!("inferno_gpu_local_spec_pos{position}_{kind}")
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

/// Starts one arm's engine (no transport: the fixture ids go straight to
/// `submit`, the level basalt's bench calls its engine at).
async fn start_engine(
    directory: &Path,
    tokenizer: &Arc<Tokenizer>,
    speculation: SpeculationConfig,
) -> Arc<LocalEngine> {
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
    let started = Instant::now();
    while !engine.ready() {
        assert!(
            started.elapsed() < Duration::from_secs(900),
            "the engine did not load within 900 s: {:?}",
            engine.not_ready_reason()
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    engine
}

/// Prints one run's line: what the like-for-like table is built from.
fn print_run(
    label: &str,
    fixture: &Fixture,
    index: usize,
    total: usize,
    run: &Generated,
    warm: bool,
) {
    eprintln!(
        "  FIXTURE arm={label} fixture={} run={index}/{total}{} tokens={} finish={} \
         ttft_ms={:.1} decode_ms={:.1} ms_per_token={:.3} tps={:.2} ids_fnv={:016x} (load {})",
        fixture.name,
        if warm { " (warm-up, discarded)" } else { "" },
        run.tokens(),
        run.finish,
        run.ttft_ms,
        run.decode_ms,
        run.ms_per_token(),
        run.tps,
        ids_fingerprint(&run.ids),
        load_average(),
    );
}

/// Prints the speculation counters of one fixture's timed runs.
///
/// `decode_ms` is the timed runs' own decode wall (the sum over the runs):
/// `decode_ms / rounds` is the measured round wall, the counters are its split.
fn print_counters(
    label: &str,
    fixture: &Fixture,
    requests: f64,
    decode_ms: f64,
    before: &HashMap<String, f64>,
    after: &HashMap<String, f64>,
) {
    let rounds = metric_delta(after, before, "inferno_gpu_local_spec_rounds");
    if rounds <= 0.0 {
        return;
    }
    let drafts = metric_delta(after, before, "inferno_gpu_local_spec_drafts");
    let accepted = metric_delta(after, before, "inferno_gpu_local_spec_accepted");
    let emitted = metric_delta(after, before, "inferno_gpu_local_spec_emitted");
    let refills = metric_delta(after, before, "inferno_gpu_local_spec_refills");
    let draft_ms = metric_delta(after, before, "inferno_gpu_local_spec_draft_ns") / 1e6;
    let verify_ms = metric_delta(after, before, "inferno_gpu_local_spec_verify_ns") / 1e6;
    let suffix_rounds = metric_delta(after, before, "inferno_gpu_local_spec_suffix_rounds");
    let mut depths = String::new();
    for depth in 1..=MAX_DRAFTS {
        let count = metric_delta(
            after,
            before,
            &format!("inferno_gpu_local_spec_rounds_k{depth}"),
        );
        if count > 0.0 {
            depths.push_str(&format!(" k{depth}={count:.0}"));
        }
    }
    let mut positions = String::new();
    for position in 1..=MAX_DRAFTS {
        let tested = metric_delta(after, before, &position_key(position, "tested"));
        let agreed = metric_delta(after, before, &position_key(position, "accepted"));
        if tested > 0.0 {
            positions.push_str(&format!(
                " p{position}={agreed:.0}/{tested:.0}={:.3}",
                agreed / tested
            ));
        }
    }
    eprintln!(
        "  FIXTURE-COUNTERS arm={label} fixture={} rounds={rounds:.0} ({:.2}/req) drafts={drafts:.0} \
         accepted={accepted:.0} emitted={emitted:.0} accept={:.4} depth={:.2} \
         T_count={:.3} round_ms={:.2} draft_ms={:.2} verify_ms={:.2} refills={refills:.0} \
         suffix={suffix_rounds:.0}/{rounds:.0}; depth_rounds{depths}; positions{positions}",
        fixture.name,
        rounds / requests,
        if drafts > 0.0 { accepted / drafts } else { 0.0 },
        drafts / rounds,
        emitted / rounds,
        decode_ms / rounds,
        draft_ms / rounds,
        verify_ms / rounds,
    );
    let lookup = |name: &str| {
        metric_delta(
            after,
            before,
            &format!("inferno_gpu_local_spec_lookup_{name}"),
        )
    };
    let class_positions = |class: &str| {
        let mut out = String::new();
        for position in 1..=MAX_DRAFTS {
            let tested = metric_delta(
                after,
                before,
                &position_key(position, &format!("{class}_tested")),
            );
            let agreed = metric_delta(
                after,
                before,
                &position_key(position, &format!("{class}_accepted")),
            );
            if tested > 0.0 {
                out.push_str(&format!(
                    " p{position}={agreed:.0}/{tested:.0}={:.3}",
                    agreed / tested
                ));
            }
        }
        out
    };
    let mut residual_positions = String::new();
    for position in 1..=MAX_DRAFTS {
        let count = metric_delta(after, before, &position_key(position, "residual"));
        if count > 0.0 {
            residual_positions.push_str(&format!(" p{position}={count:.0}"));
        }
    }
    eprintln!(
        "  FIXTURE-DIAG arm={label} fixture={} primary={:.0} long={:.0} short={:.0} \
         miss={:.0} agreement={:.0} gate_pass={:.0} gate_refuse={:.0} \
         compare_rounds={:.0} drawn_rounds={:.0} residuals={:.0}; \
         suffix_pos{} mtp_pos{} compare_pos{} drawn_pos{} residual_pos{}",
        fixture.name,
        lookup("primary"),
        lookup("long"),
        lookup("short"),
        lookup("miss"),
        lookup("agreement"),
        metric_delta(after, before, "inferno_gpu_local_spec_gate_passed"),
        metric_delta(after, before, "inferno_gpu_local_spec_gate_refused"),
        metric_delta(
            after,
            before,
            "inferno_gpu_local_spec_sampled_compare_rounds"
        ),
        metric_delta(after, before, "inferno_gpu_local_spec_sampled_drawn_rounds"),
        metric_delta(after, before, "inferno_gpu_local_spec_residuals"),
        class_positions("suffix"),
        class_positions("mtp"),
        class_positions("compare"),
        class_positions("drawn"),
        residual_positions,
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_basalt_fixtures_measure_like_for_like() {
    if !shard_load_enabled() {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1 to copy the ~52 GB the four ranks read");
        return;
    }
    let Some(directory) = checkpoint() else {
        return;
    };
    let Some(fixtures_dir) = fixture_dir() else {
        return;
    };
    let _ = inferno_server::telemetry::init(&inferno_server::config::LogConfig {
        level: std::env::var("INFERNO_TEST_LOG").unwrap_or_else(|_| "warn".to_owned()),
        format: inferno_server::config::LogFormat::Pretty,
    });
    let tokenizer = Arc::new(
        Tokenizer::from_model_directory(&directory).expect("the checkpoint's tokenizer loads"),
    );
    let stop_token_ids: Vec<u32> = tokenizer.eos_token_id().into_iter().collect();
    eprintln!(
        "fixtures: {} (stop ids {stop_token_ids:?}, context {CONTEXT_TOKENS}, seed {DEFAULT_SEED}, \
         top_p {TOP_P}, top_k {TOP_K})",
        fixtures_dir.display()
    );
    let fixtures = selected_fixtures();
    let prompts: HashMap<&'static str, Vec<u32>> = fixtures
        .iter()
        .map(|fixture| (fixture.name, read_ids(&fixtures_dir, fixture.file)))
        .collect();
    for fixture in &fixtures {
        eprintln!(
            "  fixture {}: {} ids, max_new {}, temperature {}",
            fixture.name,
            prompts[fixture.name].len(),
            fixture.max_new,
            fixture.temperature
        );
    }

    let mut req_id = 0_u64;
    // The unassisted sampled stream each sampled assisted arm has to
    // reproduce (the comparing rule's identity), per fixture.
    let mut sampled_control: HashMap<&'static str, (usize, u64)> = HashMap::new();
    // Per-arm non-vacuity: rounds the arm ran, summed over its fixtures.
    let mut arm_rounds: HashMap<&'static str, f64> = HashMap::new();

    for arm in selected_arms() {
        // SAFETY: the test binary owns the process's environment and runs one
        // engine at a time, sequentially.
        unsafe {
            if arm.sampled_spec {
                std::env::set_var("INFERNO_SAMPLED_SPEC", "1");
            } else {
                std::env::set_var("INFERNO_SAMPLED_SPEC", "0");
            }
        }
        let engine = start_engine(&directory, &tokenizer, arm.speculation).await;
        eprintln!(
            "=== arm: {} (speculation {}, sampled_spec {}, raw {}, load {})",
            arm.label,
            if arm.speculation.enabled { "on" } else { "off" },
            arm.sampled_spec,
            arm.raw,
            load_average()
        );
        let mut rounds_total = 0.0;
        for fixture in &fixtures {
            let long = fixture.max_new >= LONG_FIXTURE;
            if long && !arm.long {
                eprintln!(
                    "  FIXTURE arm={} fixture={} skipped (greedy at basalt's sampling: the \
                     off/raw arm carries it)",
                    arm.label, fixture.name
                );
                continue;
            }
            let temperature = if arm.raw { 0.0 } else { fixture.temperature };
            let prompt = &prompts[fixture.name];
            let timed = if long { LONG_RUNS } else { SAMPLES };
            // One discarded warm-up per fixture, except the long one, whose
            // first full generation is the arm's warm-up for that prompt.
            if !long {
                req_id += 1;
                let warm = generate(
                    &engine,
                    req_id,
                    prompt,
                    fixture.max_new,
                    temperature,
                    &stop_token_ids,
                )
                .await;
                print_run(arm.label, fixture, 0, timed, &warm, true);
            }
            let before = speculation_metrics(&engine);
            let mut runs: Vec<Generated> = Vec::with_capacity(timed);
            for index in 1..=timed {
                req_id += 1;
                let run = generate(
                    &engine,
                    req_id,
                    prompt,
                    fixture.max_new,
                    temperature,
                    &stop_token_ids,
                )
                .await;
                print_run(arm.label, fixture, index, timed, &run, false);
                runs.push(run);
            }
            let after = speculation_metrics(&engine);
            let requests = runs.len() as f64;
            let decode_ms: f64 = runs.iter().map(|run| run.decode_ms).sum();
            print_counters(arm.label, fixture, requests, decode_ms, &before, &after);
            rounds_total += metric_delta(&after, &before, "inferno_gpu_local_spec_rounds");
            let tokens: Vec<usize> = runs.iter().map(Generated::tokens).collect();
            let tps: Vec<f64> = runs.iter().map(|run| run.tps).collect();
            let steps: Vec<f64> = runs.iter().map(Generated::ms_per_token).collect();
            let ttfts: Vec<f64> = runs.iter().map(|run| run.ttft_ms).collect();
            let fingerprint = ids_fingerprint(&runs.last().expect("a timed run").ids);
            let agree = runs
                .iter()
                .all(|run| ids_fingerprint(&run.ids) == fingerprint);
            eprintln!(
                "  FIXTURE-SUMMARY arm={} fixture={} temperature={temperature} runs={} \
                 tokens={} tps_median={:.2} tps_mean={:.2} ms_per_token_median={:.3} \
                 ttft_ms_median={:.1} streams_agree={agree} ids_fnv={fingerprint:016x} \
                 (load {})",
                arm.label,
                fixture.name,
                requests,
                tokens
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<String>>()
                    .join("/"),
                median(tps.clone()),
                tps.iter().sum::<f64>() / requests,
                median(steps),
                median(ttfts),
                load_average(),
            );
            // The sampled control: the unassisted arm's stream, for the
            // identity the comparing rule promises.
            if !arm.speculation.enabled && !arm.raw && fixture.temperature > 0.0 {
                sampled_control.insert(
                    fixture.name,
                    (runs.last().expect("a timed run").tokens(), fingerprint),
                );
            }
            if arm.speculation.enabled && !arm.raw && fixture.temperature > 0.0 {
                match sampled_control.get(fixture.name) {
                    Some((control_tokens, control_fingerprint)) => eprintln!(
                        "  FIXTURE-IDENTITY arm={} fixture={} assisted {} ids/fnv {fingerprint:016x} \
                         against unassisted {control_tokens} ids/fnv {control_fingerprint:016x}: {}",
                        arm.label,
                        fixture.name,
                        runs.last().expect("a timed run").tokens(),
                        if *control_fingerprint == fingerprint
                            && *control_tokens == runs.last().expect("a timed run").tokens()
                        {
                            "IDENTICAL"
                        } else {
                            "DIFFERENT"
                        }
                    ),
                    None => eprintln!(
                        "  FIXTURE-IDENTITY arm={} fixture={} no sampled control recorded",
                        arm.label, fixture.name
                    ),
                }
            }
        }
        arm_rounds.insert(arm.label, rounds_total);
        engine.shutdown();
        drop(engine);
    }
    // Non-vacuity: the assisted arms ran drafted rounds, the unassisted ones
    // ran none.
    for (label, rounds) in &arm_rounds {
        eprintln!("  FIXTURE-ARM {label}: drafted rounds {rounds:.0}");
        if label.starts_with("off") {
            assert_eq!(
                *rounds, 0.0,
                "{label}: the speculation-off arm ran a drafted round"
            );
        } else {
            assert!(
                *rounds > 0.0,
                "{label}: the assisted arm ran no drafted round"
            );
        }
    }
    eprintln!(
        "window closed (load {}); a window's ratios are quotable and its absolute rate is not \
         (rule 16)",
        load_average()
    );
}
