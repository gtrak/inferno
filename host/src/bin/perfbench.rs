//! `perfbench`: the measurement harness's command line (I-047).
//!
//! It drives one named scenario through the host's public loaded-model ABI,
//! takes `--samples N` (default six), and reports the median, p10 and p90 only
//! when the environment fingerprint held and the watchdog did not fire. The
//! harness itself lives in `inferno_host::perf`; this binary only parses flags
//! and builds the scenario.
//!
//! The scenario is real-checkpoint work. Both `INFERNO_MODEL_DIR` and
//! `INFERNO_SHARD_LOAD=1` are required, exactly as in the other real commands,
//! so a mistyped invocation cannot map 132 GB by accident:
//!
//! ```text
//! INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 INFERNO_SHARD_LOAD=1 \
//!     cargo run --release -p inferno-host --bin perfbench -- \
//!     --scenario forward --samples 6
//! ```
//!
//! The named scenarios are the public loaded-model calls:
//!
//! * `forward` — one `LoadedModel::forward_ids` over `--ids`.
//! * `moe` — one `LoadedModel::run_moe` for `--layer`.
//! * `layer` — one `LoadedModel::run_layer_total` for `--layer`.
//!
//! Each sample resets the model first, outside the timer, so a sample is one
//! independent call rather than the continuation of the previous one.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::{Parser, ValueEnum};
use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DeviceSession, LoadedModel, Session};
use inferno_host::perf::local::LocalEnvironment;
use inferno_host::perf::{
    EXIT_NOT_REPORTED, Harness, MemoryCaps, Outcome, PerfPaths, RunConfig, SampleSource,
};

/// The published trace's first sixteen ids, the prompt the real decode tests
/// use. Keeping the scenario's input fixed is what makes two runs comparable.
const DEFAULT_IDS: [u32; 16] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
];

/// The three public entry points the harness can time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Scenario {
    /// One whole forward over `--ids`.
    Forward,
    /// One routed MoE block for `--layer`.
    Moe,
    /// One composed decoder layer for `--layer`.
    Layer,
}

impl Scenario {
    fn as_str(self) -> &'static str {
        match self {
            Scenario::Forward => "forward",
            Scenario::Moe => "moe",
            Scenario::Layer => "layer",
        }
    }
}

/// The command line.
#[derive(Debug, Parser)]
#[command(
    name = "perfbench",
    about = "Median/p10/p90 of one named scenario, with a fingerprint, watchdog and ledger"
)]
struct Cli {
    /// The named scenario to time.
    #[arg(long, value_enum, default_value_t = Scenario::Forward)]
    scenario: Scenario,
    /// Timed samples; the harness refuses fewer than six.
    #[arg(long, default_value_t = 6, value_name = "N")]
    samples: usize,
    /// Warm-up passes before the before-fingerprint. Not recorded.
    #[arg(long, default_value_t = 1, value_name = "N")]
    warmup: usize,
    /// Layer for `moe` and `layer`.
    #[arg(long, default_value_t = 0)]
    layer: u32,
    /// Rank to drive (rank r drives device r).
    #[arg(long, default_value_t = 0)]
    rank: u32,
    /// Context the plan is sized for.
    #[arg(long, default_value_t = 4096, value_name = "N")]
    context: u32,
    /// Token ids for the scenario, comma separated. Defaults to the published
    /// trace's first sixteen.
    #[arg(long, value_delimiter = ',', value_name = "ID,ID,...")]
    ids: Vec<u32>,
    /// RSS cap in GiB. A breach kills the run.
    #[arg(long, default_value_t = 56.0)]
    rss_cap_gib: f64,
    /// Per-device VRAM cap in GiB. A breach kills the run.
    #[arg(long, default_value_t = 15.5)]
    vram_cap_gib: f64,
    /// Watchdog poll interval in milliseconds.
    #[arg(long, default_value_t = 1000)]
    poll_ms: u64,
    /// Directory for `gpu.lock` and `ledger.jsonl`.
    #[arg(long, default_value = ".agents/perf", value_name = "DIR")]
    perf_dir: PathBuf,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => ExitCode::from(code),
        Err(error) => {
            eprintln!("perfbench: {error}");
            ExitCode::from(EXIT_NOT_REPORTED)
        }
    }
}

fn run(cli: Cli) -> Result<u8, String> {
    let config = RunConfig {
        samples: cli.samples,
        warmup: cli.warmup,
        caps: MemoryCaps {
            rss_bytes: gib_to_bytes(cli.rss_cap_gib, "rss-cap-gib")?,
            vram_bytes: gib_to_bytes(cli.vram_cap_gib, "vram-cap-gib")?,
        },
        poll_interval: Duration::from_millis(cli.poll_ms.max(1)),
        // A cap breach is a kill, not a warning: the watchdog thread writes its
        // killed ledger line and exits before the in-flight sample can continue.
        exit_on_breach: true,
    };
    config.validate().map_err(|error| error.to_string())?;

    let ids = if cli.ids.is_empty() {
        DEFAULT_IDS.to_vec()
    } else {
        cli.ids.clone()
    };
    if cli.scenario != Scenario::Forward && ids.is_empty() {
        return Err("the scenario needs at least one token id".to_owned());
    }

    let environment = LocalEnvironment::discover()?;
    let harness = Harness::new(
        PerfPaths::new(cli.perf_dir.clone()),
        config.clone(),
        Box::new(environment.clone()),
        Arc::new(environment),
    );
    let mut source = CheckpointScenario::new(&cli, ids);
    let report = harness
        .run(&mut source)
        .map_err(|error| error.to_string())?;

    match report.record.outcome {
        Outcome::Reported => {
            let (median, p10, p90) = report
                .timing()
                .ok_or_else(|| "the ledger says reported but carries no median".to_owned())?;
            println!(
                "{}: median {median:.3} ms, p10 {p10:.3} ms, p90 {p90:.3} ms over {} samples",
                report.record.scenario,
                report.record.samples_ms.len()
            );
        }
        outcome => {
            let reason = report
                .record
                .void_reason
                .as_deref()
                .unwrap_or("no reason recorded");
            let code = report.record.code.as_deref().unwrap_or("no-code");
            eprintln!(
                "{}: outcome={outcome:?} code={code}: {reason}",
                report.record.scenario
            );
        }
    }
    println!("ledger: {}", report.ledger_path.display());
    Ok(report.exit_code())
}

/// The real checkpoint, opened once and sampled through the public ABI.
struct CheckpointScenario {
    /// Dropped first: the model borrows the sessions below it.
    model: Option<LoadedModel>,
    devices: Vec<DeviceSession>,
    plan: Option<Session>,
    scenario: Scenario,
    ids: Vec<u32>,
    layer: u32,
    rank: u32,
    context: u32,
}

impl CheckpointScenario {
    fn new(cli: &Cli, ids: Vec<u32>) -> CheckpointScenario {
        CheckpointScenario {
            model: None,
            devices: Vec::new(),
            plan: None,
            scenario: cli.scenario,
            ids,
            layer: cli.layer,
            rank: cli.rank,
            context: cli.context,
        }
    }
}

impl SampleSource for CheckpointScenario {
    fn name(&self) -> &str {
        self.scenario.as_str()
    }

    fn prepare(&mut self) -> Result<(), String> {
        let Some(directory) = checkpoint_directory() else {
            return Err("INFERNO_MODEL_DIR must name a checkpoint directory with \
                 model.safetensors.index.json"
                .to_owned());
        };
        if std::env::var("INFERNO_SHARD_LOAD").as_deref() != Ok("1") {
            return Err(
                "set INFERNO_SHARD_LOAD=1 to copy the ~132 GB checkpoint across four ranks"
                    .to_owned(),
            );
        }
        if self.ids.is_empty() {
            return Err("the scenario needs at least one token id".to_owned());
        }

        let mut plan = Session::open(&directory, self.context)
            .map_err(|error| format!("cannot open the checkpoint plan: {error}"))?;
        let rank_count = plan.rank_count();
        let rank = usize::try_from(self.rank)
            .map_err(|_| format!("rank {} does not fit a usize", self.rank))?;
        if rank >= usize::try_from(rank_count).map_err(|_| "rank count does not fit a usize")? {
            return Err(format!(
                "rank {} is past the {rank_count} ranks the plan opened",
                self.rank
            ));
        }
        let mut devices: Vec<DeviceSession> = (0..rank_count)
            .map(DeviceSession::open)
            .collect::<Result<_, _>>()
            .map_err(|error| format!("cannot open a device session: {error}"))?;
        // The replica plan makes every non-expert tensor whole on the rank the
        // scenario samples, so one rank's forward is the model's forward.
        let load = load_with(
            &mut plan,
            &directory,
            &LoadOptions::replica(self.context),
            &mut devices,
        )
        .map_err(|error| format!("the checkpoint load failed: {error}"))?;
        let copies = load
            .ranks
            .get(rank)
            .ok_or_else(|| format!("rank {} was not loaded", self.rank))?
            .copies
            .clone();
        let model = LoadedModel::open(&plan, &mut devices[rank], self.rank, &copies)
            .map_err(|error| format!("the loaded model did not bind: {error}"))?;

        self.plan = Some(plan);
        self.devices = devices;
        self.model = Some(model);
        Ok(())
    }

    fn release(&mut self) {
        // The same order as the fields: the model borrows the sessions.
        self.model = None;
        self.devices.clear();
        self.plan = None;
    }

    fn sample(&mut self) -> Result<Duration, String> {
        let model = self
            .model
            .as_mut()
            .ok_or_else(|| "prepare was not called".to_owned())?;
        model
            .reset()
            .map_err(|error| format!("the reset failed: {error}"))?;
        let started = Instant::now();
        match self.scenario {
            Scenario::Forward => {
                let report = model
                    .forward_ids(&self.ids)
                    .map_err(|error| format!("forward failed: {error}"))?;
                if report.all_finite != 1 {
                    return Err(format!(
                        "forward was not finite (layer mask {:#x})",
                        report.layer_finite
                    ));
                }
                if report.tokens != self.ids.len() as u32 {
                    return Err(format!(
                        "forward reported {} tokens for {} ids",
                        report.tokens,
                        self.ids.len()
                    ));
                }
            }
            Scenario::Moe => {
                let report = model
                    .run_moe(self.layer, &self.ids)
                    .map_err(|error| format!("MoE block failed: {error}"))?;
                if report.finite & 0xf != 0xf {
                    return Err(format!(
                        "MoE block was not finite (mask {:#x})",
                        report.finite
                    ));
                }
            }
            Scenario::Layer => {
                let report = model
                    .run_layer_total(self.layer, &self.ids)
                    .map_err(|error| format!("layer total failed: {error}"))?;
                if report.finite == 0 {
                    return Err("layer total was not finite".to_owned());
                }
            }
        }
        Ok(started.elapsed())
    }
}

/// GiB as bytes, refusing a value that is not a positive finite number.
fn gib_to_bytes(value: f64, name: &str) -> Result<u64, String> {
    if !value.is_finite() || value <= 0.0 {
        return Err(format!("--{name} must be a positive finite number"));
    }
    let bytes = value * 1024.0 * 1024.0 * 1024.0;
    if bytes > u64::MAX as f64 {
        return Err(format!("--{name} does not fit a u64"));
    }
    Ok(bytes as u64)
}
